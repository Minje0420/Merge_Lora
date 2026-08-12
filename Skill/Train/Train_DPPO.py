"""Canonical DPPO training entry point for the Skill task."""

import argparse
import datetime as dt
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor


SKILL_DIR = Path(__file__).resolve().parents[1]
MAIN_DIR = SKILL_DIR / "Main"
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from action_head import DPPOFineTuningPolicy, DiffusionActionHead  # noqa: E402
from dppo_env import (  # noqa: E402
    CONTROL_DT_SECONDS,
    CONTROL_HZ,
    CONTROL_PROTOCOL,
    CRITIC_CONTEXT_DIM,
    DEFAULT_ACTION_SUBSTEPS,
    DEFAULT_MAX_STEPS,
    EPISODE_DURATION_SECONDS,
    PHYSICS_HZ,
    PolicyConditioner,
    MilestoneTaskReward,
    SkillTaskEnv,
    build_prompt,
    critic_context,
    policy_context,
)


CHECKPOINT_FORMAT_VERSION = 10
REWARD_MODE = "milestone_contact_v3_physical_terminal"
STATE_SCHEMA = "milestone_contact_v2_asymmetric_critic"
EVALUATION_PROTOCOL = "fixed_seed_v2_bc33hz_15s"
DEFAULT_EVAL_SEED_OFFSET = 3_000_000
DEFAULT_GAMMA = 0.99 ** (CONTROL_DT_SECONDS / 0.1)
DEFAULT_GAE_LAMBDA = 0.95 ** (CONTROL_DT_SECONDS / 0.1)
BEST_SCORE_KEYS = (
    "milestones/6_success_rate",
    "milestones/5_lower_rate",
    "milestones/4_align_rate",
    "milestones/3_nav_reached_goal_rate",
    "milestones/2_lift_rate",
    "milestones/1_grasp_rate",
)
DPPO_LOGPROB_MIN = -5.0
DPPO_LOGPROB_MAX = 2.0
DPPO_CLIP_BASE = 1e-3
DPPO_CLIP_RATE = 3.0


class ValueNetwork(nn.Module):
    def __init__(self, input_dim=4096 + CRITIC_CONTEXT_DIM, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hidden):
        return self.net(hidden)


def dppo_log_ratio(new_log_prob_components, old_log_prob_components):
    """Official DPPO log-ratio: clamp each action component, then average."""
    new_log_prob = new_log_prob_components.clamp(
        min=DPPO_LOGPROB_MIN, max=DPPO_LOGPROB_MAX
    ).mean(dim=-1)
    old_log_prob = old_log_prob_components.clamp(
        min=DPPO_LOGPROB_MIN, max=DPPO_LOGPROB_MAX
    ).mean(dim=-1)
    return new_log_prob - old_log_prob


def dppo_policy_clip_coef(denoise_inds, denoising_steps, clip_eps):
    """Official DPPO exponential clip interpolation over denoising steps."""
    if denoising_steps <= 0:
        raise ValueError("denoising_steps must be positive")
    if denoising_steps == 1:
        # The reference expression divides by K - 1. Use the configured PPO
        # clip at the only trainable transition instead of producing NaN.
        return torch.full_like(
            denoise_inds, float(clip_eps), dtype=torch.float32
        )
    progress = denoise_inds.to(dtype=torch.float32) / (denoising_steps - 1)
    numerator = torch.exp(DPPO_CLIP_RATE * progress) - 1.0
    denominator = math.exp(DPPO_CLIP_RATE) - 1.0
    return DPPO_CLIP_BASE + (float(clip_eps) - DPPO_CLIP_BASE) * (
        numerator / denominator
    )


def dppo_bc_regularization_loss(
    dppo_policy,
    base_state,
    current_state,
    denoising_steps,
    min_sampling_std,
    min_logprob_std,
    randn_clip_value,
):
    """Official DPPO BC loss on counterfactual frozen-teacher transitions."""
    if denoising_steps != dppo_policy.ft_denoising_steps:
        raise ValueError("BC denoising steps must match the fine-tuned actor")
    with torch.no_grad():
        teacher_sample = dppo_policy.actor.sample_with_chain(
            base_state,
            sampling_mode=DiffusionActionHead.EXPLORATION_MODE,
            min_sampling_std=min_sampling_std,
            min_logprob_std=min_logprob_std,
            randn_clip_value=randn_clip_value,
        )
        teacher_chain = teacher_sample.chain[:, -(denoising_steps + 1) :]

    batch_size = teacher_chain.shape[0]
    action_dim = teacher_chain.shape[-1]
    x_t = teacher_chain[:, :-1].reshape(-1, action_dim)
    x_prev = teacher_chain[:, 1:].reshape(-1, action_dim)
    timesteps = torch.arange(
        denoising_steps - 1,
        -1,
        -1,
        device=teacher_chain.device,
        dtype=torch.long,
    ).repeat(batch_size)
    repeated_state = current_state.repeat_interleave(denoising_steps, dim=0)
    bc_log_prob_components = dppo_policy.transition_log_prob_components(
        x_t,
        x_prev,
        timesteps,
        repeated_state,
        min_std=min_logprob_std,
    )
    return -bc_log_prob_components.clamp(
        min=DPPO_LOGPROB_MIN, max=DPPO_LOGPROB_MAX
    ).mean()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the canonical Skill DPPO policy from BC weights."
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--rollouts", type=int, default=16)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Fixed at 500: 15 seconds under the canonical 33.33 Hz control rate.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--actor-lr", type=float, default=5e-6)
    parser.add_argument("--conditioner-lr", type=float, default=2e-5)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--gae-lambda", type=float, default=DEFAULT_GAE_LAMBDA)
    parser.add_argument("--clip-eps", type=float, default=0.05)
    parser.add_argument("--value-clip", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--bc-coef", type=float, default=0.20)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--critic-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--critic-batch-size", type=int, default=256)
    parser.add_argument("--ft-denoising-steps", type=int, default=10)
    parser.add_argument("--gamma-denoising", type=float, default=0.99)
    parser.add_argument("--min-sampling-std", type=float, default=0.05)
    parser.add_argument("--min-logprob-std", type=float, default=0.10)
    parser.add_argument("--randn-clip-value", type=float, default=3.0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument(
        "--eval-seed-offset",
        type=int,
        default=DEFAULT_EVAL_SEED_OFFSET,
        help="First seed of the fixed evaluation set used at every checkpoint.",
    )
    parser.add_argument("--early-stop-success-rate", type=float, default=0.80)
    parser.add_argument(
        "--disable-early-stop",
        action="store_true",
        help="Keep every HPO candidate on the same epoch budget.",
    )
    parser.add_argument("--required-dwell", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--target-size", default="5cm")
    parser.add_argument(
        "--run-label",
        "--core-variable",
        dest="run_label",
        default="baseline",
        help="Unique human-readable HPO label used in W&B and log names.",
    )
    parser.add_argument("--session-start")
    parser.add_argument("--wandb", dest="wandb", action="store_true", default=True)
    parser.add_argument("--no-wandb", dest="wandb", action="store_false")
    parser.add_argument("--skip-initial-eval", action="store_true")
    parser.add_argument(
        "--eval-with-exploration",
        action="store_true",
        help=(
            "Ablation only: evaluate with the elevated training exploration "
            "floor. By default evaluation uses the native DDPM noise schedule."
        ),
    )
    parser.add_argument(
        "--enhanced-text-prompt",
        action="store_true",
        help=(
            "Also put state/history in text. The default preserves the exact "
            "five-joint prompt used by the BC checkpoint."
        ),
    )
    parser.set_defaults(
        reward_mode=REWARD_MODE,
        state_schema=STATE_SCHEMA,
        evaluation_protocol=EVALUATION_PROTOCOL,
        control_protocol=CONTROL_PROTOCOL,
        physics_hz=PHYSICS_HZ,
        action_substeps=DEFAULT_ACTION_SUBSTEPS,
        control_hz=CONTROL_HZ,
        episode_seconds=EPISODE_DURATION_SECONDS,
    )
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rate(count, total):
    return float(count / total) if total else 0.0


def wilson_interval(successes, episodes, z=1.959963984540054):
    """Return a binomial Wilson interval without relying on scipy."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    probability = successes / episodes
    denominator = 1.0 + z**2 / episodes
    center = (probability + z**2 / (2.0 * episodes)) / denominator
    radius = (
        z
        * math.sqrt(
            probability * (1.0 - probability) / episodes
            + z**2 / (4.0 * episodes**2)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def summarize_episode_outcomes(summaries):
    """Create comparable milestone, outcome, and diagnostic metrics."""
    if not summaries:
        raise ValueError("at least one episode summary is required")

    episodes = len(summaries)
    grasped = sum(bool(item["stage1_grasped"]) for item in summaries)
    lifted = sum(bool(item["stage2_lifted"]) for item in summaries)
    nav_goal = sum(item["navigation_bin"] >= 7 for item in summaries)
    aligned = sum(bool(item["stage4_aligned"]) for item in summaries)
    lowered = sum(bool(item["stage5_lowered"]) for item in summaries)
    successes = sum(bool(item["success"]) for item in summaries)
    failures = sum(bool(item["failed"]) for item in summaries)
    timeouts = sum(bool(item.get("truncated", False)) for item in summaries)
    successful_steps = [item["steps"] for item in summaries if item["success"]]
    successful_seconds = [
        item.get("elapsed_seconds", item["steps"] * CONTROL_DT_SECONDS)
        for item in summaries
        if item["success"]
    ]
    success_ci_low, success_ci_high = wilson_interval(successes, episodes)

    return {
        "milestones/1_grasp_rate": _rate(grasped, episodes),
        "milestones/2_lift_rate": _rate(lifted, episodes),
        "milestones/3_nav_reached_goal_rate": _rate(nav_goal, episodes),
        "milestones/4_align_rate": _rate(aligned, episodes),
        "milestones/5_lower_rate": _rate(lowered, episodes),
        "milestones/6_success_rate": _rate(successes, episodes),
        "conversions/2_lift_given_grasp": _rate(lifted, grasped),
        "conversions/3_nav_given_lift": _rate(nav_goal, lifted),
        "conversions/4_align_given_nav": _rate(aligned, nav_goal),
        "conversions/5_lower_given_align": _rate(lowered, aligned),
        "conversions/6_success_given_lower": _rate(successes, lowered),
        "outcomes/success_rate": _rate(successes, episodes),
        "outcomes/success_ci95_low": success_ci_low,
        "outcomes/success_ci95_high": success_ci_high,
        "outcomes/floor_failure_rate": _rate(failures, episodes),
        "outcomes/timeout_rate": _rate(timeouts, episodes),
        "diagnostics/physical_contact_rate": float(
            np.mean([item.get("contact", False) for item in summaries])
        ),
        "diagnostics/physical_lift_rate": float(
            np.mean([item.get("lift", False) for item in summaries])
        ),
        "diagnostics/physical_carry_rate": float(
            np.mean([item.get("carry", False) for item in summaries])
        ),
        "diagnostics/plate_contact_rate": float(
            np.mean([item.get("plate_contact", False) for item in summaries])
        ),
        "diagnostics/action_saturation_fraction": float(
            np.mean(
                [item.get("action_saturation_fraction", 0.0) for item in summaries]
            )
        ),
        "metrics/mean_navigation_bin": float(
            np.mean([item["navigation_bin"] for item in summaries])
        ),
        "metrics/mean_placement_dwell": float(
            np.mean([item["placement_dwell"] for item in summaries])
        ),
        "metrics/average_reward": float(
            np.mean([item["reward"] for item in summaries])
        ),
        "metrics/mean_steps": float(np.mean([item["steps"] for item in summaries])),
        "metrics/mean_success_steps": (
            float(np.mean(successful_steps)) if successful_steps else 0.0
        ),
        "metrics/mean_episode_seconds": float(
            np.mean(
                [
                    item.get(
                        "elapsed_seconds",
                        item["steps"] * CONTROL_DT_SECONDS,
                    )
                    for item in summaries
                ]
            )
        ),
        "metrics/mean_success_seconds": (
            float(np.mean(successful_seconds))
            if successful_seconds
            else 0.0
        ),
        "counts/successes": int(successes),
        "counts/floor_failures": int(failures),
        "counts/timeouts": int(timeouts),
    }


def evaluation_score(evaluation):
    """Rank checkpoints by final success, then later-to-earlier milestones."""
    primary = tuple(float(evaluation[key]) for key in BEST_SCORE_KEYS)
    return primary + (
        -float(evaluation["outcomes/floor_failure_rate"]),
        float(evaluation["metrics/average_reward"]),
    )


def compact_evaluation(evaluation):
    if evaluation is None:
        return None
    return {key: value for key, value in evaluation.items() if key != "details"}


def global_best_metadata(payload):
    return {
        "format_version": payload["format_version"],
        "reward_mode": payload["reward_mode"],
        "state_schema": payload["state_schema"],
        "evaluation_protocol": payload["evaluation_protocol"],
        "control_protocol": payload["control_protocol"],
        "best_score_keys": list(payload["best_score_keys"]),
        "evaluation": payload["evaluation"],
        "run_dir": payload["run_dir"],
    }


def should_replace_global_best(candidate, incumbent):
    """Compare compatible global-best metadata without loading model tensors."""
    contract_keys = (
        "format_version",
        "reward_mode",
        "state_schema",
        "evaluation_protocol",
        "control_protocol",
        "best_score_keys",
    )
    if incumbent is None or any(
        incumbent.get(key) != candidate.get(key) for key in contract_keys
    ):
        return True
    incumbent_evaluation = incumbent.get("evaluation")
    candidate_evaluation = candidate.get("evaluation")
    if incumbent_evaluation is None or candidate_evaluation is None:
        return True
    evaluation_contract_keys = (
        "seed_offset",
        "episodes",
        "max_steps",
        "action_substeps",
        "control_hz",
        "episode_seconds",
        "required_dwell",
        "sampling_mode",
    )
    if any(
        incumbent_evaluation.get(key) != candidate_evaluation.get(key)
        for key in evaluation_contract_keys
    ):
        return False
    return evaluation_score(candidate_evaluation) > evaluation_score(
        incumbent_evaluation
    )


def validate_checkpoint_contract(checkpoint, args, compare_training_config=False):
    """Reject checkpoints produced by an incompatible DPPO/reward protocol."""
    if (
        int(args.physics_hz) != PHYSICS_HZ
        or int(args.action_substeps) != DEFAULT_ACTION_SUBSTEPS
        or int(args.max_steps) != DEFAULT_MAX_STEPS
        or not math.isclose(float(args.control_hz), CONTROL_HZ)
        or not math.isclose(
            float(args.episode_seconds), EPISODE_DURATION_SECONDS
        )
    ):
        raise ValueError(
            "Runtime does not satisfy the canonical 33.33 Hz/15 s contract"
        )
    if int(checkpoint.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Checkpoint format must be v{CHECKPOINT_FORMAT_VERSION}; old reward, "
            "sampler, or PPO-loss checkpoints cannot be mixed with this trainer."
        )
    if checkpoint.get("actor_structure") != DPPOFineTuningPolicy.STRUCTURE_NAME:
        raise ValueError("Checkpoint does not use the frozen-base/actor-ft split")
    if int(checkpoint.get("ft_denoising_steps", -1)) != int(
        args.ft_denoising_steps
    ):
        raise ValueError("Checkpoint and runtime disagree on ft_denoising_steps")
    if checkpoint.get("reward_mode") != args.reward_mode:
        raise ValueError("Checkpoint uses a different reward contract")
    if checkpoint.get("state_schema") != args.state_schema:
        raise ValueError("Checkpoint uses a different observation schema")
    if checkpoint.get("evaluation_protocol") != args.evaluation_protocol:
        raise ValueError("Checkpoint uses a different fixed-seed evaluation protocol")
    if checkpoint.get("control_protocol") != args.control_protocol:
        raise ValueError("Checkpoint uses a different environment control protocol")
    if tuple(checkpoint.get("best_score_keys", ())) != BEST_SCORE_KEYS:
        raise ValueError("Checkpoint uses a different best-model selection rule")

    if compare_training_config:
        saved_config = checkpoint.get("config", {})
        contract_keys = (
            "seed",
            "rollouts",
            "max_steps",
            "control_protocol",
            "physics_hz",
            "action_substeps",
            "control_hz",
            "episode_seconds",
            "actor_lr",
            "conditioner_lr",
            "critic_lr",
            "gamma",
            "gae_lambda",
            "clip_eps",
            "value_clip",
            "target_kl",
            "bc_coef",
            "ppo_epochs",
            "critic_epochs",
            "batch_size",
            "critic_batch_size",
            "required_dwell",
            "ft_denoising_steps",
            "gamma_denoising",
            "min_sampling_std",
            "min_logprob_std",
            "randn_clip_value",
            "eval_every",
            "eval_episodes",
            "eval_seed_offset",
            "eval_with_exploration",
            "early_stop_success_rate",
            "disable_early_stop",
            "enhanced_text_prompt",
        )
        mismatches = [
            key
            for key in contract_keys
            if key not in saved_config or saved_config[key] != getattr(args, key)
        ]
        if mismatches:
            raise ValueError(
                "Resume configuration differs for: " + ", ".join(mismatches)
            )


def make_run_dir(args):
    timestamp = args.session_start or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = SKILL_DIR / "saved_weights" / timestamp
    if run_dir.exists():
        raise FileExistsError(f"session directory already exists: {run_dir}")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    (run_dir / "evaluations").mkdir(parents=True, exist_ok=False)
    return run_dir, timestamp


def json_dump(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def append_jsonl(path, payload):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def atomic_torch_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_weight_event(args, run_dir, dppo_policy, payload, tag, global_copy):
    """Save trainer state and the complete frozen-base/actor-ft policy."""
    stem = f"dppo_{tag}"
    policy_stem = f"dppo_policy_{tag}"
    policy_bundle = {
        "format_version": payload["format_version"],
        "actor_structure": payload["actor_structure"],
        "ft_denoising_steps": payload["ft_denoising_steps"],
        "dppo_policy": dppo_policy.state_dict(),
        "conditioner": payload["conditioner"],
        "config": payload["config"],
        "reward_mode": payload["reward_mode"],
        "state_schema": payload["state_schema"],
        "evaluation_protocol": payload["evaluation_protocol"],
        "control_protocol": payload["control_protocol"],
        "evaluation": payload["evaluation"],
        "best_evaluation": payload["best_evaluation"],
        "best_score_keys": payload["best_score_keys"],
        "run_dir": payload["run_dir"],
    }
    atomic_torch_save(payload, run_dir / "checkpoints" / f"{stem}.pt")
    atomic_torch_save(policy_bundle, run_dir / f"{policy_stem}.pt")
    if global_copy:
        global_dir = SKILL_DIR / "saved_weights"
        if tag == "best":
            metadata_path = global_dir / f"{stem}.json"
            incumbent = None
            global_checkpoint = global_dir / f"{stem}.pt"
            global_policy = global_dir / f"{policy_stem}.pt"
            if (
                metadata_path.exists()
                and global_checkpoint.exists()
                and global_policy.exists()
            ):
                try:
                    with metadata_path.open("r", encoding="utf-8") as handle:
                        incumbent = json.load(handle)
                except (OSError, ValueError, TypeError):
                    incumbent = None
            candidate = global_best_metadata(payload)
            if not should_replace_global_best(candidate, incumbent):
                print("[checkpoint] existing global best is better; kept unchanged")
                return
        atomic_torch_save(payload, global_dir / f"{stem}.pt")
        atomic_torch_save(policy_bundle, global_dir / f"{policy_stem}.pt")
        if tag == "best":
            json_dump(metadata_path, candidate)


def load_models(device):
    processor = AutoProcessor.from_pretrained(
        "openvla/openvla-7b", trust_remote_code=True
    )
    vla_model = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        trust_remote_code=True,
    ).to(device)
    vla_model = PeftModel.from_pretrained(
        vla_model,
        str(SKILL_DIR / "saved_weights" / "vla_lora_Skill_BC_best"),
    )
    vla_model.eval()
    for parameter in vla_model.parameters():
        parameter.requires_grad = False

    action_head = DiffusionActionHead(
        input_dim=4096,
        action_dim=6,
        hidden_dim=256,
        num_layers=4,
        num_train_timesteps=100,
    ).to(device=device, dtype=torch.float32)
    action_head.load_state_dict(
        torch.load(
            SKILL_DIR / "saved_weights" / "action_head_Skill_BC_best.pt",
            map_location=device,
            weights_only=True,
        )
    )
    return processor, vla_model, action_head


def encode_observation(processor, vla_model, image, prompt, device):
    raw_inputs = processor(prompt, Image.fromarray(image), return_tensors="pt")
    inputs = {}
    for key, value in raw_inputs.items():
        if torch.is_floating_point(value):
            inputs[key] = value.to(device=device, dtype=torch.bfloat16)
        else:
            inputs[key] = value.to(device)
    dummy_token = torch.tensor([[29871]], dtype=torch.long, device=device)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], dummy_token], dim=1)
    inputs["attention_mask"] = torch.cat(
        [
            inputs["attention_mask"],
            torch.ones(
                (1, 1),
                dtype=inputs["attention_mask"].dtype,
                device=device,
            ),
        ],
        dim=1,
    )
    with torch.no_grad():
        outputs = vla_model(**inputs, output_hidden_states=True)
        return outputs.hidden_states[-1][:, -1, :].to(torch.float32)


def make_prompt(qpos, previous_action, enhanced_text_prompt):
    if not enhanced_text_prompt:
        state = ", ".join(f"{value:.2f}" for value in qpos[:5])
        return (
            "In: What action should the robot take to pick up the red cube "
            f"and move it to the blue plate? State: [{state}]\nOut:"
        )
    return build_prompt(qpos, previous_action=previous_action, include_history=True)


def compute_gae(episode, gamma, gae_lambda, bootstrap_value=0.0):
    gae = 0.0
    next_value = float(bootstrap_value)
    for item in reversed(episode):
        delta = item["reward"] + gamma * next_value - item["value"]
        gae = delta + gamma * gae_lambda * gae
        item["advantage"] = gae
        item["return"] = gae + item["value"]
        next_value = item["value"]


def collect_rollouts(
    args,
    epoch,
    processor,
    vla_model,
    dppo_policy,
    conditioner,
    critic,
    q01,
    q99,
    device,
):
    records = []
    episode_summaries = []
    selected_steps = dppo_policy.ft_denoising_steps

    for rollout_index in range(args.rollouts):
        env_seed = args.seed + epoch * 100_000 + rollout_index
        env = SkillTaskEnv(
            SKILL_DIR / "so101" / "so_arm101.urdf",
            seed=env_seed,
            action_substeps=args.action_substeps,
        )
        reward_model = MilestoneTaskReward(
            required_dwell_steps=args.required_dwell,
        )
        reward_model.reset(env.measurements())
        previous_action = np.zeros(6, dtype=np.float32)
        episode = []
        total_reward = 0.0
        seen_contact = False
        seen_lift = False
        seen_carry = False
        seen_plate = False
        saturated_values = 0
        total_values = 0
        success = False
        failed = False

        for step in range(args.max_steps):
            image, qpos = env.observe()
            pre_measurements = env.measurements()
            prompt = make_prompt(
                qpos, previous_action, args.enhanced_text_prompt
            )
            base_hidden = encode_observation(
                processor, vla_model, image, prompt, device
            )
            context = torch.from_numpy(
                policy_context(
                    qpos,
                    previous_action,
                    q01,
                    q99,
                    reward_model.policy_features(),
                )
            ).unsqueeze(0).to(device)
            hidden = conditioner(base_hidden, context)
            value_context = torch.from_numpy(
                critic_context(
                    qpos,
                    previous_action,
                    q01,
                    q99,
                    reward_model.policy_features(),
                    pre_measurements,
                )
            ).unsqueeze(0).to(device)
            critic_state = torch.cat([base_hidden, value_context], dim=-1)
            with torch.no_grad():
                value = float(critic(critic_state).item())
                sample = dppo_policy.sample_with_chain(
                    base_hidden,
                    hidden,
                    sampling_mode=DiffusionActionHead.EXPLORATION_MODE,
                    min_sampling_std=args.min_sampling_std,
                    min_logprob_std=args.min_logprob_std,
                    randn_clip_value=args.randn_clip_value,
                )

            action_norm_raw = sample.unclipped_action[0]
            saturated_values += int((action_norm_raw.abs() > 1.0).sum().item())
            total_values += action_norm_raw.numel()
            # The sampler clips x_0 before storing it in the PPO chain, so this
            # is exactly the action whose likelihood is optimized.
            action_norm = sample.action[0]
            action = (
                ((action_norm.cpu().numpy() + 1.0) / 2.0) * (q99 - q01)
                + q01
            )
            env.apply_action(action)
            previous_action = action.astype(np.float32)

            reward_result = reward_model.step(
                env.measurements(),
                current_step=step,
                max_steps=args.max_steps,
            )
            total_reward += reward_result.reward
            measurements = reward_result.measurements
            seen_contact |= measurements.gripper_cube_contact
            seen_lift |= measurements.lifted
            seen_carry |= measurements.carried
            seen_plate |= measurements.cube_blue_contact
            success = reward_result.success
            failed = reward_result.failed

            episode.append(
                {
                    "base_state": base_hidden.cpu(),
                    "context": context.cpu(),
                    "critic_state": critic_state.cpu(),
                    "chain": sample.chain[0, -(selected_steps + 1) :].cpu(),
                    "old_log_probs": sample.log_prob_components[
                        0, -selected_steps:
                    ].cpu(),
                    "value": value,
                    "reward": reward_result.reward,
                }
            )
            if success or failed or step == args.max_steps - 1:
                break

        truncated = not success and not failed
        bootstrap_value = 0.0
        if truncated:
            final_image, final_qpos = env.observe()
            final_prompt = make_prompt(
                final_qpos, previous_action, args.enhanced_text_prompt
            )
            final_base_hidden = encode_observation(
                processor, vla_model, final_image, final_prompt, device
            )
            final_measurements = env.measurements()
            final_value_context = torch.from_numpy(
                critic_context(
                    final_qpos,
                    previous_action,
                    q01,
                    q99,
                    reward_model.policy_features(),
                    final_measurements,
                )
            ).unsqueeze(0).to(device)
            with torch.no_grad():
                bootstrap_value = float(
                    critic(
                        torch.cat([final_base_hidden, final_value_context], dim=-1)
                    ).item()
                )
        compute_gae(
            episode,
            args.gamma,
            args.gae_lambda,
            bootstrap_value=bootstrap_value,
        )
        records.extend(episode)
        summary = {
            "seed": env_seed,
            "steps": len(episode),
            "elapsed_seconds": len(episode) * CONTROL_DT_SECONDS,
            "reward": total_reward,
            "contact": seen_contact,
            "lift": seen_lift,
            "carry": seen_carry,
            "plate_contact": seen_plate,
            "success": success,
            "failed": failed,
            "truncated": truncated,
            "stage1_grasped": reward_model.stage1_grasped,
            "stage2_lifted": reward_model.stage2_lifted,
            "navigation_bin": reward_model.highest_nav_bin,
            "stage4_aligned": reward_model.stage4_aligned,
            "stage5_lowered": reward_model.stage5_lowered,
            "placement_dwell": reward_model.placement_dwell,
            "action_saturation_fraction": saturated_values / max(total_values, 1),
            "initial_positions": env.initial_positions,
        }
        episode_summaries.append(summary)
        print(
            f"[train epoch={epoch + 1} episode={rollout_index + 1}/{args.rollouts}] "
            f"reward={total_reward:.3f} steps={len(episode)} "
            f"contact/lift/carry/plate/success="
            f"{int(seen_contact)}/{int(seen_lift)}/{int(seen_carry)}/"
            f"{int(seen_plate)}/{int(success)}"
        )

    return records, episode_summaries


def stack_rollouts(records):
    return {
        "base_states": torch.cat(
            [record["base_state"] for record in records]
        ),
        "contexts": torch.cat([record["context"] for record in records]),
        "critic_states": torch.cat(
            [record["critic_state"] for record in records]
        ),
        "chains": torch.stack([record["chain"] for record in records]),
        "old_log_probs": torch.stack(
            [record["old_log_probs"] for record in records]
        ),
        "old_values": torch.tensor(
            [record["value"] for record in records], dtype=torch.float32
        ),
        "returns": torch.tensor(
            [record["return"] for record in records], dtype=torch.float32
        ),
        "advantages": torch.tensor(
            [record["advantage"] for record in records], dtype=torch.float32
        ),
    }


def update_critic(args, batch, critic, optimizer, device):
    states = batch["critic_states"]
    returns = batch["returns"]
    old_values = batch["old_values"]
    losses = []
    for _ in range(args.critic_epochs):
        permutation = torch.randperm(len(states))
        for start in range(0, len(states), args.critic_batch_size):
            inds = permutation[start : start + args.critic_batch_size]
            state = states[inds].to(device)
            target = returns[inds].to(device)
            old_value = old_values[inds].to(device)
            value = critic(state).squeeze(-1)
            value_clipped = old_value + torch.clamp(
                value - old_value, -args.value_clip, args.value_clip
            )
            loss = 0.5 * torch.maximum(
                (value - target).square(),
                (value_clipped - target).square(),
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def update_actor(
    args,
    batch,
    dppo_policy,
    conditioner,
    optimizer,
    device,
):
    base_states = batch["base_states"]
    contexts = batch["contexts"]
    chains = batch["chains"]
    old_log_probs = batch["old_log_probs"]
    advantages = batch["advantages"]
    advantages = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )
    denoising_steps = old_log_probs.shape[1]
    num_transitions = len(base_states) * denoising_steps
    metrics = {"policy_loss": [], "bc_loss": [], "kl": [], "ratio": [], "clipfrac": []}

    stop_for_kl = False
    for _ in range(args.ppo_epochs):
        permutation = torch.randperm(num_transitions)
        for start in range(0, num_transitions, args.batch_size):
            flat_inds = permutation[start : start + args.batch_size]
            env_inds = torch.div(flat_inds, denoising_steps, rounding_mode="floor")
            denoise_inds = flat_inds % denoising_steps

            base_state = base_states[env_inds].to(device)
            context = contexts[env_inds].to(device)
            state = conditioner(base_state, context)
            x_t = chains[env_inds, denoise_inds].to(device)
            x_prev = chains[env_inds, denoise_inds + 1].to(device)
            old_log_prob = old_log_probs[env_inds, denoise_inds].to(device)
            advantage = advantages[env_inds].to(device)
            timestep = (denoising_steps - denoise_inds - 1).to(device)

            discount = args.gamma_denoising ** (
                denoising_steps - denoise_inds.to(torch.float32) - 1
            )
            advantage = advantage * discount.to(device)
            new_log_prob_components = dppo_policy.transition_log_prob_components(
                x_t,
                x_prev,
                timestep,
                state,
                min_std=args.min_logprob_std,
            )
            log_ratio = dppo_log_ratio(
                new_log_prob_components, old_log_prob
            )
            ratio = log_ratio.exp()

            clip_coef = dppo_policy_clip_coef(
                denoise_inds.to(device), denoising_steps, args.clip_eps
            )
            loss_unclipped = -advantage * ratio
            loss_clipped = -advantage * torch.clamp(
                ratio, 1.0 - clip_coef, 1.0 + clip_coef
            )
            policy_loss = torch.maximum(loss_unclipped, loss_clipped).mean()

            if args.bc_coef > 0.0:
                bc_loss = dppo_bc_regularization_loss(
                    dppo_policy,
                    base_state,
                    state,
                    denoising_steps,
                    args.min_sampling_std,
                    args.min_logprob_std,
                    args.randn_clip_value,
                )
            else:
                bc_loss = policy_loss.new_zeros(())
            loss = policy_loss + args.bc_coef * bc_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dppo_policy.actor_ft.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(conditioner.parameters(), 0.5)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clipfrac = (
                    (ratio - 1.0).abs() > clip_coef
                ).to(torch.float32).mean()
            metrics["policy_loss"].append(float(policy_loss.item()))
            metrics["bc_loss"].append(float(bc_loss.item()))
            metrics["kl"].append(float(approx_kl.item()))
            metrics["ratio"].append(float(ratio.mean().item()))
            metrics["clipfrac"].append(float(clipfrac.item()))
            if approx_kl.item() > args.target_kl:
                stop_for_kl = True
                break
        if stop_for_kl:
            break

    result = {
        key: float(np.mean(values)) for key, values in metrics.items() if values
    }
    # ``kl`` is per reverse-diffusion transition. The chain proxy is the
    # comparable policy-change quantity for the ten selected transitions.
    if "kl" in result:
        result["chain_kl_proxy"] = result["kl"] * denoising_steps
    return result


@torch.no_grad()
def evaluate_policy(
    args,
    processor,
    vla_model,
    dppo_policy,
    conditioner,
    q01,
    q99,
    device,
    episodes,
    seed_offset,
):
    summaries = []
    dppo_policy.eval()
    conditioner.eval()
    sampling_mode = (
        DiffusionActionHead.EXPLORATION_MODE
        if args.eval_with_exploration
        else DiffusionActionHead.DDPM_EVAL_MODE
    )
    for episode_index in range(episodes):
        env_seed = seed_offset + episode_index
        generator = torch.Generator(device=device)
        generator.manual_seed(env_seed)
        env = SkillTaskEnv(
            SKILL_DIR / "so101" / "so_arm101.urdf",
            seed=env_seed,
            action_substeps=args.action_substeps,
        )
        reward_model = MilestoneTaskReward(
            required_dwell_steps=args.required_dwell,
        )
        reward_model.reset(env.measurements())
        previous_action = np.zeros(6, dtype=np.float32)
        total_reward = 0.0
        success = False
        failed = False
        seen_contact = seen_lift = seen_carry = seen_plate = False
        saturated_values = 0
        total_values = 0
        for step in range(args.max_steps):
            image, qpos = env.observe()
            prompt = make_prompt(
                qpos, previous_action, args.enhanced_text_prompt
            )
            base_hidden = encode_observation(
                processor, vla_model, image, prompt, device
            )
            context = torch.from_numpy(
                policy_context(
                    qpos,
                    previous_action,
                    q01,
                    q99,
                    reward_model.policy_features(),
                )
            ).unsqueeze(0).to(device)
            hidden = conditioner(base_hidden, context)
            sample = dppo_policy.sample_with_chain(
                base_hidden,
                hidden,
                sampling_mode=sampling_mode,
                min_sampling_std=args.min_sampling_std,
                min_logprob_std=args.min_logprob_std,
                randn_clip_value=args.randn_clip_value,
                generator=generator,
            )
            raw_action = sample.unclipped_action[0]
            saturated_values += int((raw_action.abs() > 1.0).sum().item())
            total_values += raw_action.numel()
            # Final-action clipping already happened inside the sampler before
            # x_0 was appended to the diffusion chain.
            action_norm = sample.action[0]
            action = (
                ((action_norm.cpu().numpy() + 1.0) / 2.0) * (q99 - q01)
                + q01
            )
            env.apply_action(action)
            previous_action = action.astype(np.float32)
            result = reward_model.step(
                env.measurements(),
                current_step=step,
                max_steps=args.max_steps,
            )
            total_reward += result.reward
            m = result.measurements
            seen_contact |= m.gripper_cube_contact
            seen_lift |= m.lifted
            seen_carry |= m.carried
            seen_plate |= m.cube_blue_contact
            success, failed = result.success, result.failed
            if success or failed:
                break
        truncated = not success and not failed
        summaries.append(
            {
                "seed": env_seed,
                "steps": step + 1,
                "elapsed_seconds": (step + 1) * CONTROL_DT_SECONDS,
                "reward": total_reward,
                "success": success,
                "failed": failed,
                "truncated": truncated,
                "contact": seen_contact,
                "lift": seen_lift,
                "carry": seen_carry,
                "plate_contact": seen_plate,
                "stage1_grasped": reward_model.stage1_grasped,
                "stage2_lifted": reward_model.stage2_lifted,
                "navigation_bin": reward_model.highest_nav_bin,
                "stage4_aligned": reward_model.stage4_aligned,
                "stage5_lowered": reward_model.stage5_lowered,
                "placement_dwell": reward_model.placement_dwell,
                "action_saturation_fraction": saturated_values
                / max(total_values, 1),
                "initial_positions": env.initial_positions,
            }
        )

    metrics = summarize_episode_outcomes(summaries)
    result = {
        "evaluation_protocol": args.evaluation_protocol,
        "control_protocol": args.control_protocol,
        "seed_offset": int(seed_offset),
        "episodes": episodes,
        "max_steps": int(args.max_steps),
        "action_substeps": int(args.action_substeps),
        "control_hz": float(args.control_hz),
        "episode_seconds": float(args.episode_seconds),
        "required_dwell": int(args.required_dwell),
        "sampling_mode": sampling_mode,
        "successes": metrics["counts/successes"],
        "failures": metrics["counts/floor_failures"],
        "timeouts": metrics["counts/timeouts"],
        **metrics,
        "details": summaries,
    }
    print(
        f"[eval mode={sampling_mode}] success={result['successes']}/{episodes} "
        f"({result['milestones/6_success_rate']:.1%}) "
        f"floor/timeout={result['outcomes/floor_failure_rate']:.1%}/"
        f"{result['outcomes/timeout_rate']:.1%} "
        f"grasp/lift/align/lower="
        f"{result['milestones/1_grasp_rate']:.1%}/{result['milestones/2_lift_rate']:.1%}/"
        f"{result['milestones/4_align_rate']:.1%}/{result['milestones/5_lower_rate']:.1%}"
    )
    return result


def checkpoint_payload(
    args,
    epoch,
    dppo_policy,
    conditioner,
    critic,
    actor_optimizer,
    critic_optimizer,
    evaluation,
    run_dir,
    best_evaluation=None,
):
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": epoch,
        "actor_structure": DPPOFineTuningPolicy.STRUCTURE_NAME,
        "ft_denoising_steps": dppo_policy.ft_denoising_steps,
        "dppo_policy": dppo_policy.state_dict(),
        "conditioner": conditioner.state_dict(),
        "critic": critic.state_dict(),
        "actor_optimizer": actor_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict(),
        "evaluation": compact_evaluation(evaluation),
        "best_evaluation": compact_evaluation(best_evaluation),
        "config": vars(args),
        "reward_mode": args.reward_mode,
        "state_schema": args.state_schema,
        "evaluation_protocol": args.evaluation_protocol,
        "control_protocol": args.control_protocol,
        "best_score_keys": BEST_SCORE_KEYS,
        "run_dir": str(run_dir),
    }


def validate_args(args):
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.rollouts != 16:
        raise ValueError("Canonical DPPO uses exactly 16 rollouts per epoch")
    if args.checkpoint_every != 5:
        raise ValueError("Canonical DPPO checkpoints exactly every 5 epochs")
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    learning_rates = (args.actor_lr, args.conditioner_lr, args.critic_lr)
    if any(value <= 0.0 for value in learning_rates):
        raise ValueError("all learning rates must be positive")
    if not 0.0 < args.gamma <= 1.0:
        raise ValueError("--gamma must be in (0, 1]")
    if not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("--gae-lambda must be in [0, 1]")
    if not 0.0 < args.clip_eps <= 1.0:
        raise ValueError("--clip-eps must be in (0, 1]")
    if args.value_clip <= 0.0 or args.target_kl <= 0.0:
        raise ValueError("--value-clip and --target-kl must be positive")
    if args.bc_coef < 0.0:
        raise ValueError("--bc-coef must be non-negative")
    if args.ppo_epochs <= 0 or args.critic_epochs <= 0:
        raise ValueError("PPO and critic epochs must be positive")
    if args.batch_size <= 0 or args.critic_batch_size <= 0:
        raise ValueError("actor and critic batch sizes must be positive")
    if not 1 <= args.ft_denoising_steps <= 100:
        raise ValueError("--ft-denoising-steps must be in [1, 100]")
    if not 0.0 < args.gamma_denoising <= 1.0:
        raise ValueError("--gamma-denoising must be in (0, 1]")
    if args.min_sampling_std <= 0.0:
        raise ValueError("--min-sampling-std must be positive")
    if args.min_logprob_std <= 0.0:
        raise ValueError("--min-logprob-std must be positive")
    if args.randn_clip_value <= 0.0:
        raise ValueError("--randn-clip-value must be positive")
    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    if args.max_steps != DEFAULT_MAX_STEPS:
        raise ValueError(
            f"Canonical 15-second DPPO uses exactly {DEFAULT_MAX_STEPS} steps"
        )
    if args.required_dwell < 1:
        raise ValueError("--required-dwell must be at least 1")
    if args.eval_every <= 0 or args.eval_episodes <= 0:
        raise ValueError("--eval-every and --eval-episodes must be positive")
    if args.eval_seed_offset < 0:
        raise ValueError("--eval-seed-offset must be non-negative")
    if not 0.0 < args.early_stop_success_rate <= 1.0:
        raise ValueError("--early-stop-success-rate must be in (0, 1]")
    if not args.run_label.strip():
        raise ValueError("--run-label must not be empty")


def main():
    args = parse_args()
    validate_args(args)
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_dir, session_timestamp = make_run_dir(args)
    serializable_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    json_dump(run_dir / "config.json", serializable_config)
    print(
        f"[run] DPPO label={args.run_label} session={run_dir} "
        f"control={args.control_hz:.2f}Hz horizon={args.episode_seconds:.1f}s/"
        f"{args.max_steps}steps"
    )

    with (SKILL_DIR / "dataset_stats.json").open("r", encoding="utf-8") as handle:
        stats = json.load(handle)
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)

    processor, vla_model, base_action_head = load_models(device)
    dppo_policy = DPPOFineTuningPolicy(
        base_action_head,
        ft_denoising_steps=args.ft_denoising_steps,
    ).to(device)
    conditioner = PolicyConditioner().to(device=device, dtype=torch.float32)
    critic = ValueNetwork().to(device=device, dtype=torch.float32)
    actor_optimizer = torch.optim.AdamW(
        [
            {"params": dppo_policy.actor_ft.parameters(), "lr": args.actor_lr},
            {"params": conditioner.parameters(), "lr": args.conditioner_lr},
        ],
        weight_decay=1e-4,
    )
    critic_optimizer = torch.optim.AdamW(
        critic.parameters(), lr=args.critic_lr, weight_decay=1e-4
    )

    start_epoch = 0
    resumed_evaluation = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        validate_checkpoint_contract(
            checkpoint,
            args,
            compare_training_config=True,
        )
        dppo_policy.load_state_dict(checkpoint["dppo_policy"])
        conditioner.load_state_dict(checkpoint["conditioner"])
        critic.load_state_dict(checkpoint["critic"])
        actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        resumed_evaluation = checkpoint.get("evaluation")
        if start_epoch >= args.epochs:
            raise ValueError(
                "--epochs is the total target epoch and must exceed the "
                f"resumed epoch ({start_epoch})"
            )

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(
            project="OpenVLA_RL_Finetuning_DPPO",
            name=f"dppo-{args.target_size}-{args.run_label}-{session_timestamp}",
            config=serializable_config,
            dir=str(run_dir),
        )

    # A resumed launch owns a new session directory. Re-evaluate the loaded
    # weights so every session-local best score always has matching local
    # tensors; the shared global-best index preserves cross-session history.
    best_evaluation = None
    latest_evaluation = resumed_evaluation
    initial_target_reached = False
    if not args.skip_initial_eval:
        latest_evaluation = evaluate_policy(
            args,
            processor,
            vla_model,
            dppo_policy,
            conditioner,
            q01,
            q99,
            device,
            episodes=args.eval_episodes,
            seed_offset=args.eval_seed_offset,
        )
        latest_evaluation["epoch"] = start_epoch
        json_dump(
            run_dir / "evaluations" / f"epoch_{start_epoch:04d}.json",
            latest_evaluation,
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    f"eval/{key}": value
                    for key, value in latest_evaluation.items()
                    if isinstance(value, (int, float))
                },
                step=start_epoch,
            )
        if best_evaluation is None or evaluation_score(
            latest_evaluation
        ) > evaluation_score(best_evaluation):
            best_evaluation = compact_evaluation(latest_evaluation)
            initial_payload = checkpoint_payload(
                args,
                start_epoch - 1,
                dppo_policy,
                conditioner,
                critic,
                actor_optimizer,
                critic_optimizer,
                latest_evaluation,
                run_dir,
                best_evaluation=best_evaluation,
            )
            save_weight_event(
                args,
                run_dir,
                dppo_policy,
                initial_payload,
                "best",
                global_copy=not args.eval_with_exploration,
            )
            print(
                "[checkpoint] fixed-eval success="
                f"{best_evaluation['milestones/6_success_rate']:.1%}: best saved"
            )
        initial_target_reached = (
            not args.disable_early_stop
            and latest_evaluation["milestones/6_success_rate"]
            >= args.early_stop_success_rate
        )
        if initial_target_reached:
            initial_payload = checkpoint_payload(
                args,
                start_epoch - 1,
                dppo_policy,
                conditioner,
                critic,
                actor_optimizer,
                critic_optimizer,
                latest_evaluation,
                run_dir,
                best_evaluation=best_evaluation,
            )
            save_weight_event(
                args,
                run_dir,
                dppo_policy,
                initial_payload,
                "early_success",
                global_copy=True,
            )
            print(
                "[early stop] initial fixed-eval success "
                f"{latest_evaluation['milestones/6_success_rate']:.1%} >= "
                f"{args.early_stop_success_rate:.1%}"
            )
    if initial_target_reached:
        if wandb_run is not None:
            wandb_run.finish()
        print(f"[finished] target already reached; run preserved at {run_dir}")
        return
    completed_normally = True
    last_epoch = None

    for epoch in range(start_epoch, args.epochs):
        print(f"\n--- Epoch {epoch + 1}/{args.epochs} ---")
        dppo_policy.eval()
        conditioner.eval()
        critic.eval()
        records, episode_summaries = collect_rollouts(
            args,
            epoch,
            processor,
            vla_model,
            dppo_policy,
            conditioner,
            critic,
            q01,
            q99,
            device,
        )
        batch = stack_rollouts(records)
        critic.train()
        critic_loss = update_critic(
            args, batch, critic, critic_optimizer, device
        )
        dppo_policy.train()
        conditioner.train()
        actor_metrics = update_actor(
            args,
            batch,
            dppo_policy,
            conditioner,
            actor_optimizer,
            device,
        )

        train_outcome_metrics = summarize_episode_outcomes(episode_summaries)
        train_metrics = {
            "epoch": epoch + 1,
            "train_success_rate": float(
                np.mean([item["success"] for item in episode_summaries])
            ),
            "train_contact_rate": float(
                np.mean([item["contact"] for item in episode_summaries])
            ),
            "train_lift_rate": float(
                np.mean([item["lift"] for item in episode_summaries])
            ),
            "train_carry_rate": float(
                np.mean([item["carry"] for item in episode_summaries])
            ),
            "train_plate_contact_rate": float(
                np.mean([item["plate_contact"] for item in episode_summaries])
            ),
            "train_stage1_grasped_rate": float(
                np.mean([item["stage1_grasped"] for item in episode_summaries])
            ),
            "train_stage2_lifted_rate": float(
                np.mean([item["stage2_lifted"] for item in episode_summaries])
            ),
            "train_mean_navigation_bin": float(
                np.mean([item["navigation_bin"] for item in episode_summaries])
            ),
            "train_stage4_aligned_rate": float(
                np.mean(
                    [item["stage4_aligned"] for item in episode_summaries]
                )
            ),
            "train_stage5_lowered_rate": float(
                np.mean(
                    [item["stage5_lowered"] for item in episode_summaries]
                )
            ),
            "train_mean_placement_dwell": float(
                np.mean([item["placement_dwell"] for item in episode_summaries])
            ),
            "train_average_reward": float(
                np.mean([item["reward"] for item in episode_summaries])
            ),
            "action_saturation_fraction": float(
                np.mean(
                    [item["action_saturation_fraction"] for item in episode_summaries]
                )
            ),
            "train_bc_coef": float(args.bc_coef),
            "critic_loss": critic_loss,
            **actor_metrics,
            **{
                f"train/{key}": value
                for key, value in train_outcome_metrics.items()
            },
        }
        append_jsonl(run_dir / "metrics.jsonl", train_metrics)
        if wandb_run is not None:
            wandb_run.log(train_metrics, step=epoch + 1)

        should_eval = (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1
        if should_eval:
            latest_evaluation = evaluate_policy(
                args,
                processor,
                vla_model,
                dppo_policy,
                conditioner,
                q01,
                q99,
                device,
                episodes=args.eval_episodes,
                seed_offset=args.eval_seed_offset,
            )
            latest_evaluation["epoch"] = epoch + 1
            json_dump(
                run_dir / "evaluations" / f"epoch_{epoch + 1:04d}.json",
                latest_evaluation,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        f"eval/{key}": value
                        for key, value in latest_evaluation.items()
                        if isinstance(value, (int, float))
                    },
                    step=epoch + 1,
                )
            if best_evaluation is None or evaluation_score(
                latest_evaluation
            ) > evaluation_score(best_evaluation):
                best_evaluation = compact_evaluation(latest_evaluation)
                best_payload = checkpoint_payload(
                    args,
                    epoch,
                    dppo_policy,
                    conditioner,
                    critic,
                    actor_optimizer,
                    critic_optimizer,
                    latest_evaluation,
                    run_dir,
                    best_evaluation=best_evaluation,
                )
                save_weight_event(
                    args,
                    run_dir,
                    dppo_policy,
                    best_payload,
                    "best",
                    global_copy=not args.eval_with_exploration,
                )
                print(
                    "[checkpoint] fixed-eval success="
                    f"{best_evaluation['milestones/6_success_rate']:.1%}: "
                    "best saved"
                )

        payload = checkpoint_payload(
            args,
            epoch,
            dppo_policy,
            conditioner,
            critic,
            actor_optimizer,
            critic_optimizer,
            latest_evaluation,
            run_dir,
            best_evaluation=best_evaluation,
        )
        # Convention 3: every fifth epoch is preserved in the unique session
        # folder only, so the global directory remains a latest/best index.
        if (epoch + 1) % args.checkpoint_every == 0:
            save_weight_event(
                args,
                run_dir,
                dppo_policy,
                payload,
                f"epoch_{epoch + 1:04d}",
                global_copy=False,
            )

        fixed_success_rate = (
            latest_evaluation["milestones/6_success_rate"] if should_eval else 0.0
        )
        if (
            should_eval
            and not args.disable_early_stop
            and fixed_success_rate >= args.early_stop_success_rate
        ):
            save_weight_event(
                args,
                run_dir,
                dppo_policy,
                payload,
                "early_success",
                global_copy=True,
            )
            print(
                f"[early stop] epoch {epoch + 1}: fixed-eval success "
                f"{fixed_success_rate:.1%} >= {args.early_stop_success_rate:.1%}"
            )
            completed_normally = False
            last_epoch = epoch
            break
        last_epoch = epoch

    if completed_normally and last_epoch is not None:
        final_payload = checkpoint_payload(
            args,
            last_epoch,
            dppo_policy,
            conditioner,
            critic,
            actor_optimizer,
            critic_optimizer,
            latest_evaluation,
            run_dir,
            best_evaluation=best_evaluation,
        )
        save_weight_event(
            args, run_dir, dppo_policy, final_payload, "final", global_copy=True
        )
    if wandb_run is not None:
        wandb_run.finish()
    print(f"[finished] run preserved at {run_dir}")


if __name__ == "__main__":
    main()
