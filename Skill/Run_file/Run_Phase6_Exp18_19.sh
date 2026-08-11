#!/usr/bin/env bash
set -euo pipefail

skill_dir="/home/kimminje/Merge_Lora/Skill"
python_bin="/home/kimminje/miniconda3/envs/env_maniskill_vla/bin/python"
log_dir="${skill_dir}/logs"
pair_start="$(date +%Y%m%d_%H%M%S_%N)"
session_exp18="$(date +%Y%m%d_%H%M%S_%N)"
session_exp19="$(date +%Y%m%d_%H%M%S_%N)"

mkdir -p "${log_dir}"
cd "${skill_dir}"

nohup env CUDA_VISIBLE_DEVICES=0 \
  "${python_bin}" Train/Train_Phase6_Exp18.py \
  --bc-coef 0.20 \
  --actor-lr 5e-6 --conditioner-lr 2e-5 --critic-lr 3e-4 \
  --ppo-epochs 2 --critic-epochs 3 \
  --core-variable milestone-contact-bc020 \
  --session-start "${session_exp18}" \
  > "${log_dir}/phase6_exp18_bc020_${pair_start}.log" 2>&1 &
pid_exp18=$!

nohup env CUDA_VISIBLE_DEVICES=1 \
  "${python_bin}" Train/Train_Phase6_Exp19.py \
  --bc-coef 0.30 \
  --actor-lr 5e-6 --conditioner-lr 2e-5 --critic-lr 3e-4 \
  --ppo-epochs 2 --critic-epochs 3 \
  --core-variable milestone-contact-bc030 \
  --session-start "${session_exp19}" \
  > "${log_dir}/phase6_exp19_bc030_${pair_start}.log" 2>&1 &
pid_exp19=$!

printf 'phase6_exp18 pid=%s gpu=0 log=%s\n' \
  "${pid_exp18}" "${log_dir}/phase6_exp18_bc020_${pair_start}.log" \
  > "${log_dir}/phase6_exp18_19_${pair_start}.pids"
printf 'phase6_exp19 pid=%s gpu=1 log=%s\n' \
  "${pid_exp19}" "${log_dir}/phase6_exp19_bc030_${pair_start}.log" \
  >> "${log_dir}/phase6_exp18_19_${pair_start}.pids"

printf 'Exp18 PID: %s (GPU 0)\n' "${pid_exp18}"
printf 'Exp19 PID: %s (GPU 1)\n' "${pid_exp19}"
printf 'PID record: %s\n' "${log_dir}/phase6_exp18_19_${pair_start}.pids"
