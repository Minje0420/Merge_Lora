# Skill DPPO: Phase 6 Exp18

`Train/Train_Phase6_Exp18.py` is the canonical entry point for this
two-jaw-contact, milestone-reward experiment. `Train_DPPO_Corrected.py`
contains the shared implementation only; it is not an experiment name or an
output namespace. Legacy Phase scripts and their output files are preserved.

The corrected trainer records the actual reverse-diffusion chain and its
Gaussian transition log-probabilities, applies PPO to the selected final
denoising transitions, uses positive-only contact-gated milestone rewards,
and bootstraps time-limit truncations.
The original five-joint BC text prompt is preserved; gripper state and previous
action enter through a zero-initialized residual conditioner, so the initial
policy is unchanged while PPO can learn the missing state information.
Following the official DPPO actor split, the frozen BC action head handles the
early reverse-diffusion transitions and a trainable copy (`actor_ft`) handles
only the final `--ft-denoising-steps` transitions. The residual conditioner is
also applied only to that trainable branch. Checkpoint format v7 stores both
actors plus the conditioner; any pre-v7 or otherwise incompatible checkpoint
is rejected by the corrected trainer.
The reward's current stage, navigation bin, and stable-placement dwell are
visible to the policy and critic. The critic additionally receives
training-only simulator geometry/contact measurements (asymmetric critic); the
policy does not. A grasp requires fixed-jaw and moving-jaw contact with a
closed gripper. Final placement requires the lowering milestone, loss of the
two-jaw grasp, physical blue-plate contact, linear speed below 0.01 m/s, and
angular speed below 0.10 rad/s. Any simultaneous floor contact is failure,
even at the plate edge. The old potential-reward checkpoints must not be
resumed under this scheme.

Each launch uses a `saved_weights/{session-start}/` unique session directory.
`best` and normal-completion `final` weights are dual-saved both there and in
`saved_weights/`; every fifth-epoch checkpoint stays in the session directory.
Best is selected only after fixed-seed evaluation: final success rate is the
primary key, followed by lower/align/navigation/lift/grasp rates and then
floor-failure rate and reward as tie breakers. A fixed evaluation success rate
of at least 80% saves `early_success` and stops. `final` is written only after
all configured epochs finish normally. Reward, observation, fixed-seed
protocol, and best-selection metadata are validated before resume or manual
evaluation, so incompatible checkpoints are rejected.
The session-local best is always preserved; the shared `saved_weights/` best
index is overwritten only when a compatible candidate has a higher fixed-seed
score. A resumed launch starts a new session-local baseline by evaluating the
loaded tensors again, while the shared best index keeps the best compatible
score across sessions. Exploration-noise ablations never overwrite that shared
canonical best.

## Train

From `/home/kimminje/Merge_Lora/Skill`:

```bash
./Run_file/Run_Phase6_Exp18.sh
```

The launcher exclusively exposes GPU 0 to this process and writes
`logs/phase6_exp18_milestone-contact_{session-start}.log`. It does not inspect,
signal, or modify any other GPU process. W&B uses project
`OpenVLA_RL_Finetuning_Phase6` and a run name beginning
`phase6-exp18-5cm-milestone-contact-`.

For the paired BC-anchor comparison, run
`./Run_file/Run_Phase6_Exp18_19.sh`. It launches Exp18 (`BC=.20`) only on GPU
0 and Exp19 (`BC=.30`) only on GPU 1, with separate timestamped logs and
session folders. The launcher records both PIDs; it does not signal or modify
any pre-existing GPU process.

Training uses separate floors for action exploration (`--min-sampling-std`,
default 0.05) and PPO likelihood evaluation (`--min-logprob-std`, default
0.10), with reverse-process Gaussian noise clipped at 3 standard deviations.
The final normalized action is clipped to `[-1, 1]` inside the last denoising
transition before it is stored in the PPO chain. Therefore the action sent to
the environment is exactly the action used for the old/new likelihood ratio;
the unclipped value is retained only for saturation diagnostics.
Automatic evaluation uses the same 32 fixed seeds beginning at 3,000,000 every
five epochs. It uses the native DDPM schedule by default: random initial noise,
native posterior noise for `t>0`, and zero transition noise at `t=0`. Add
`--eval-with-exploration` only to reproduce the elevated training-noise
ablation. W&B logs each milestone, conditional stage-to-stage conversion,
success/floor-failure/timeout outcomes, the 95% success-rate interval, physical
contact diagnostics, and action saturation separately under `train/` and
`eval/`. The automatic 32-episode result is a training-time screen; the 80%
project target is finally judged by the 100-episode fixed-seed evaluation below.

## Evaluate a checkpoint

```bash
/home/kimminje/miniconda3/envs/env_maniskill_vla/bin/python \
  Run_file/Evaluate_DPPO_Corrected.py \
  saved_weights/<session-start>/checkpoints/phase6_exp18_best.pt --episodes 100
```

The manual evaluation defaults to seeds 3,000,000--3,000,099, so its first 32
episodes exactly contain the automatic evaluation set. It also reads the saved
step limit, dwell, sampler, prompt, and model structure from the checkpoint.
The JSON is written to that run's `evaluations/` directory with the sampling
mode in its filename.
