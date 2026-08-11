"""Fixed-seed evaluation for corrected DPPO checkpoints."""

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

from Train_DPPO_Corrected import evaluate_policy, load_models  # noqa: E402
from action_head import DPPOFineTuningPolicy  # noqa: E402
from dppo_env import PolicyConditioner  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-offset", type=int, default=3_000_000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--eval-with-exploration",
        action="store_true",
        help="Evaluate with the elevated training exploration floor.",
    )
    return parser.parse_args()


def main():
    cli = parse_args()
    device = torch.device(cli.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(cli.checkpoint, map_location=device, weights_only=False)
    config = dict(checkpoint.get("config", {}))
    if cli.max_steps is not None:
        config["max_steps"] = cli.max_steps
    config.setdefault("max_steps", 150)
    config.setdefault("gamma", 0.99)
    config.setdefault("required_dwell", 10)
    config.setdefault("min_sampling_std", 0.05)
    config.setdefault("min_logprob_std", 0.10)
    config.setdefault("randn_clip_value", 3.0)
    config.setdefault("ft_denoising_steps", 10)
    config.setdefault("enhanced_text_prompt", False)
    config["eval_with_exploration"] = cli.eval_with_exploration
    args = SimpleNamespace(**config)

    with (SKILL_DIR / "dataset_stats.json").open("r", encoding="utf-8") as handle:
        stats = json.load(handle)
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)

    if checkpoint.get("actor_structure") != DPPOFineTuningPolicy.STRUCTURE_NAME:
        raise ValueError(
            "This evaluator requires a v6 frozen-base/actor-ft DPPO checkpoint."
        )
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
    result["seed_offset"] = cli.seed_offset
    output_dir = cli.checkpoint.resolve().parent.parent / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"manual_seed{cli.seed_offset}_n{cli.episodes}.json"
    )
    temporary = output_path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    temporary.replace(output_path)
    print(f"[saved] {output_path}")


if __name__ == "__main__":
    main()
