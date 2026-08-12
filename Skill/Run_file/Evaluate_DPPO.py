"""Fixed-seed evaluation for canonical DPPO checkpoints."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


SKILL_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = SKILL_DIR / "Train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from Train_DPPO import (  # noqa: E402
    CONTROL_HZ,
    CONTROL_PROTOCOL,
    DEFAULT_ACTION_SUBSTEPS,
    DEFAULT_EVAL_SEED_OFFSET,
    DEFAULT_GAE_LAMBDA,
    DEFAULT_GAMMA,
    DEFAULT_MAX_STEPS,
    EPISODE_DURATION_SECONDS,
    EVALUATION_PROTOCOL,
    PHYSICS_HZ,
    REWARD_MODE,
    STATE_SCHEMA,
    evaluate_policy,
    load_models,
    validate_checkpoint_contract,
)
from action_head import DPPOFineTuningPolicy  # noqa: E402
from dppo_env import PolicyConditioner  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--seed-offset", type=int, default=DEFAULT_EVAL_SEED_OFFSET
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Optional explicit confirmation of the fixed 500-step horizon.",
    )
    parser.add_argument(
        "--eval-with-exploration",
        action="store_true",
        help="Evaluate with the elevated training exploration floor.",
    )
    return parser.parse_args()


def main():
    cli = parse_args()
    if cli.episodes <= 0:
        raise ValueError("--episodes must be positive")
    if cli.seed_offset < 0:
        raise ValueError("--seed-offset must be non-negative")
    if cli.max_steps is not None and cli.max_steps != DEFAULT_MAX_STEPS:
        raise ValueError(
            f"Canonical 15-second evaluation uses {DEFAULT_MAX_STEPS} steps"
        )
    device = torch.device(cli.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(cli.checkpoint, map_location=device, weights_only=False)
    config = dict(checkpoint.get("config", {}))
    if cli.max_steps is not None:
        config["max_steps"] = cli.max_steps
    config.setdefault("max_steps", DEFAULT_MAX_STEPS)
    config.setdefault("gamma", DEFAULT_GAMMA)
    config.setdefault("gae_lambda", DEFAULT_GAE_LAMBDA)
    config.setdefault("control_protocol", CONTROL_PROTOCOL)
    config.setdefault("physics_hz", PHYSICS_HZ)
    config.setdefault("action_substeps", DEFAULT_ACTION_SUBSTEPS)
    config.setdefault("control_hz", CONTROL_HZ)
    config.setdefault("episode_seconds", EPISODE_DURATION_SECONDS)
    config.setdefault("required_dwell", 1)
    config.setdefault("min_sampling_std", 0.05)
    config.setdefault("min_logprob_std", 0.10)
    config.setdefault("randn_clip_value", 3.0)
    config.setdefault("ft_denoising_steps", 10)
    config.setdefault("enhanced_text_prompt", False)
    config.setdefault("reward_mode", REWARD_MODE)
    config.setdefault("state_schema", STATE_SCHEMA)
    config.setdefault("evaluation_protocol", EVALUATION_PROTOCOL)
    config["eval_with_exploration"] = cli.eval_with_exploration
    args = SimpleNamespace(**config)

    with (SKILL_DIR / "dataset_stats.json").open("r", encoding="utf-8") as handle:
        stats = json.load(handle)
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)

    validate_checkpoint_contract(checkpoint, args)
    checkpoint_ft_steps = int(checkpoint["ft_denoising_steps"])
    if checkpoint_ft_steps != int(config["ft_denoising_steps"]):
        raise ValueError("Checkpoint and config disagree on ft_denoising_steps")

    processor, vla_model, base_action_head = load_models(device)
    dppo_policy = DPPOFineTuningPolicy(
        base_action_head,
        ft_denoising_steps=checkpoint_ft_steps,
    ).to(device)
    dppo_policy.load_state_dict(checkpoint["dppo_policy"])
    conditioner = PolicyConditioner().to(device=device, dtype=torch.float32)
    conditioner.load_state_dict(checkpoint["conditioner"])
    result = evaluate_policy(
        args,
        processor,
        vla_model,
        dppo_policy,
        conditioner,
        q01,
        q99,
        device,
        episodes=cli.episodes,
        seed_offset=cli.seed_offset,
    )
    result["checkpoint"] = str(cli.checkpoint.resolve())
    run_dir = Path(checkpoint.get("run_dir", cli.checkpoint.resolve().parent))
    output_dir = run_dir / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"manual_{result['sampling_mode']}_seed{cli.seed_offset}_"
        f"n{cli.episodes}.json"
    )
    temporary = output_path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    temporary.replace(output_path)
    print(f"[saved] {output_path}")


if __name__ == "__main__":
    main()
