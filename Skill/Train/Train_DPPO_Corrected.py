"""Implementation shared by the canonical Phase 6 experiment entry points."""

import argparse
import datetime as dt
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor


SKILL_DIR = Path(__file__).resolve().parents[1]
MAIN_DIR = SKILL_DIR / "Main"
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from action_head import DPPOFineTuningPolicy, DiffusionActionHead  # noqa: E402
from dppo_env import (  # noqa: E402
    CRITIC_CONTEXT_DIM,
    PolicyConditioner,
    MilestoneTaskReward,
    SkillTaskEnv,
    build_prompt,
    critic_context,
    policy_context,
)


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--rollouts", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--actor-lr", type=float, default=5e-6)
    parser.add_argument("--conditioner-lr", type=float, default=2e-5)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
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
    # [연금 조건 폐지] 정지(stable) 조건이 이미 바운스를 증명하므로, 1스텝만 만족해도 즉시 성공 인정
    parser.add_argument("--required-dwell", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--phase", type=int, default=6)
    parser.add_argument("--exp", type=int, default=18)
    parser.add_argument("--target-size", default="5cm")
    parser.add_argument("--core-variable", default="milestone-contact")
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
        reward_mode="milestone_contact_v2_twojaw",
        state_schema="milestone_contact_v2_asymmetric_critic",
    )
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    stem = f"phase{args.phase}_exp{args.exp}_{tag}"
    policy_stem = f"dppo_policy_Phase{args.phase}_Exp{args.exp}_{tag}"
    policy_bundle = {
        "format_version": payload["format_version"],
        "actor_structure": payload["actor_structure"],
        "ft_denoising_steps": payload["ft_denoising_steps"],
        "dppo_policy": dppo_policy.state_dict(),
        "conditioner": payload["conditioner"],
        "config": payload["config"],
    }
    atomic_torch_save(payload, run_dir / "checkpoints" / f"{stem}.pt")
    atomic_torch_save(policy_bundle, run_dir / f"{policy_stem}.pt")
    if global_copy:
        global_dir = SKILL_DIR / "saved_weights"
        atomic_torch_save(payload, global_dir / f"{stem}.pt")
        atomic_torch_save(policy_bundle, global_dir / f"{policy_stem}.pt")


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
                    "old_log_probs": sample.log_probs[0, -selected_steps:].cpu(),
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
            new_log_prob = dppo_policy.transition_log_prob(
                x_t,
                x_prev,
                timestep,
                state,
                min_std=args.min_logprob_std,
            )
            log_ratio = new_log_prob - old_log_prob
            ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

            progress = denoise_inds.to(device=device, dtype=torch.float32)
            progress /= max(denoising_steps - 1, 1)
            clip_coef = 0.001 + (args.clip_eps - 0.001) * progress
            loss_unclipped = -advantage * ratio
            loss_clipped = -advantage * torch.clamp(
                ratio, 1.0 - clip_coef, 1.0 + clip_coef
            )
            policy_loss = torch.maximum(loss_unclipped, loss_clipped).mean()

            current_mean, _ = dppo_policy.reverse_transition_stats(
                x_t, timestep, state, min_std=args.min_logprob_std
            )
            with torch.no_grad():
                anchor_mean, _ = dppo_policy.actor.reverse_transition_stats(
                    x_t, timestep, base_state, min_std=args.min_logprob_std
                )
            bc_loss = F.mse_loss(current_mean, anchor_mean)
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
        summaries.append(
            {
                "seed": env_seed,
                "steps": step + 1,
                "reward": total_reward,
                "success": success,
                "failed": failed,
                "stage1_grasped": reward_model.stage1_grasped,
                "stage2_lifted": reward_model.stage2_lifted,
                "navigation_bin": reward_model.highest_nav_bin,
                "stage4_aligned": reward_model.stage4_aligned,
                "stage5_lowered": reward_model.stage5_lowered,
                "placement_dwell": reward_model.placement_dwell,
                "initial_positions": env.initial_positions,
            }
        )

    result = {
        "episodes": episodes,
        "sampling_mode": sampling_mode,
        "successes": sum(item["success"] for item in summaries),
        
        # WANDB Grouping: 'milestones/' prefix puts them on the same panel or group
        "milestones/1_grasp_rate": float(np.mean([item["stage1_grasped"] for item in summaries])),
        "milestones/2_lift_rate": float(np.mean([item["stage2_lifted"] for item in summaries])),
        "milestones/3_nav_reached_goal_rate": float(np.mean([item["navigation_bin"] >= 7 for item in summaries])),
        "milestones/4_align_rate": float(np.mean([item["stage4_aligned"] for item in summaries])),
        "milestones/5_lower_rate": float(np.mean([item["stage5_lowered"] for item in summaries])),
        "milestones/6_success_rate": float(np.mean([item["success"] for item in summaries])),
        
        "metrics/mean_navigation_bin": float(np.mean([item["navigation_bin"] for item in summaries])),
        "metrics/mean_placement_dwell": float(np.mean([item["placement_dwell"] for item in summaries])),
        "metrics/average_reward": float(np.mean([item["reward"] for item in summaries])),
        "metrics/failure_rate": float(np.mean([item["failed"] for item in summaries])),
        "details": summaries,
    }
    print(
        f"[eval mode={sampling_mode}] success={result['successes']}/{episodes} "
        f"({result['milestones/6_success_rate']:.1%}) "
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
):
    return {
        "format_version": 6,
        "epoch": epoch,
        "actor_structure": DPPOFineTuningPolicy.STRUCTURE_NAME,
        "ft_denoising_steps": dppo_policy.ft_denoising_steps,
        "dppo_policy": dppo_policy.state_dict(),
        "conditioner": conditioner.state_dict(),
        "critic": critic.state_dict(),
        "actor_optimizer": actor_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict(),
        "evaluation": evaluation,
        "config": vars(args),
        "reward_mode": args.reward_mode,
        "state_schema": args.state_schema,
        "run_dir": str(run_dir),
    }


def main():
    args = parse_args()
    if args.rollouts != 16:
        raise ValueError("Phase 6 experiments use exactly 16 rollouts per epoch")
    if args.checkpoint_every != 5:
        raise ValueError("Phase 6 experiments checkpoint exactly every 5 epochs")
    if args.min_sampling_std <= 0.0:
        raise ValueError("--min-sampling-std must be positive")
    if args.min_logprob_std <= 0.0:
        raise ValueError("--min-logprob-std must be positive")
    if args.randn_clip_value <= 0.0:
        raise ValueError("--randn-clip-value must be positive")
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_dir, session_timestamp = make_run_dir(args)
    serializable_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    json_dump(run_dir / "config.json", serializable_config)
    print(f"[run] Phase {args.phase} Exp {args.exp} session: {run_dir}")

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
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("actor_structure") != DPPOFineTuningPolicy.STRUCTURE_NAME:
            raise ValueError(
                "Refusing to resume a pre-v6 checkpoint without a frozen-base/"
                "actor-ft split. Start this canonical DPPO structure from BC."
            )
        if int(checkpoint.get("ft_denoising_steps", -1)) != args.ft_denoising_steps:
            raise ValueError(
                "Refusing to resume with a different number of fine-tuned "
                "denoising steps."
            )
        if checkpoint.get("reward_mode") != args.reward_mode:
            raise ValueError(
                "Refusing to resume a checkpoint trained with a different "
                "reward/observation scheme. Start from the BC checkpoint."
            )
        if checkpoint.get("state_schema") != args.state_schema:
            raise ValueError(
                "Refusing to resume a checkpoint with a different critic "
                "observation schema. Start from the BC checkpoint."
            )
        dppo_policy.load_state_dict(checkpoint["dppo_policy"])
        conditioner.load_state_dict(checkpoint["conditioner"])
        critic.load_state_dict(checkpoint["critic"])
        actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(
            project=f"OpenVLA_RL_Finetuning_Phase{args.phase}",
            name=(
                f"phase{args.phase}-exp{args.exp}-{args.target_size}-"
                f"{args.core_variable}-{session_timestamp}"
            ),
            config=serializable_config,
            dir=str(run_dir),
        )

    best_peak_reward = -float("inf")
    latest_evaluation = None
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
            seed_offset=1_000_000,
        )
        latest_evaluation["epoch"] = 0
        json_dump(run_dir / "evaluations" / "epoch_0000.json", latest_evaluation)
    completed_normally = True
    last_epoch = None

    for epoch in range(start_epoch, args.epochs):
        # [신규 로직] 18번 실험(Exp18)에 한하여 에포크 구간별 동적 BC 가중치 적용
        if args.exp == 18:
            if epoch < 30:
                args.bc_coef = 0.30
            elif epoch < 60:
                args.bc_coef = 0.20
            elif epoch < 90:
                args.bc_coef = 0.10
            else:
                args.bc_coef = 0.0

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
        }
        append_jsonl(run_dir / "metrics.jsonl", train_metrics)
        if wandb_run is not None:
            wandb_run.log(train_metrics, step=epoch + 1)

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
        )
        # Convention 1: best is the highest epoch-level accumulated reward.
        if train_metrics["train_average_reward"] > best_peak_reward:
            best_peak_reward = train_metrics["train_average_reward"]
            save_weight_event(
                args, run_dir, dppo_policy, payload, "best", global_copy=True
            )
            print(f"[checkpoint] peak reward={best_peak_reward:.3f}: best saved")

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
                seed_offset=1_000_000,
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
        )
        # Convention 3: every fifth epoch is preserved in the unique session
        # folder only, so the global directory remains a latest/best index.
        if (epoch + 1) % args.checkpoint_every == 0:
            save_weight_event(
                args,
                run_dir,
                dppo_policy,
                payload,
                f"ep{epoch + 1}",
                global_copy=False,
            )

        success_count = sum(item["success"] for item in episode_summaries)
        early_stop_count = 12
        if success_count >= early_stop_count:
            save_weight_event(
                args,
                run_dir,
                dppo_policy,
                payload,
                "early_success",
                global_copy=True,
            )
            print(
                f"[early stop] epoch {epoch + 1}: {success_count}/"
                f"{args.rollouts} successes (>= {early_stop_count})"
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
        )
        save_weight_event(
            args, run_dir, dppo_policy, final_payload, "final", global_copy=True
        )
    if wandb_run is not None:
        wandb_run.finish()
    print(f"[finished] run preserved at {run_dir}")


if __name__ == "__main__":
    main()
