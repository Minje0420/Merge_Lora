#!/usr/bin/env bash
set -euo pipefail

skill_dir="/home/kimminje/Merge_Lora/Skill"
session_start="$(date +%Y%m%d_%H%M%S)"
core_variable="milestone-contact"
log_dir="${skill_dir}/logs"
log_file="${log_dir}/phase6_exp18_${core_variable}_${session_start}.log"

mkdir -p "${log_dir}"
cd "${skill_dir}"
nohup env CUDA_VISIBLE_DEVICES=0 \
  /home/kimminje/miniconda3/envs/env_maniskill_vla/bin/python \
  Train/Train_Phase6_Exp18.py \
  --session-start "${session_start}" \
  > "${log_file}" 2>&1 &

echo "PID: $!"
echo "Log: ${log_file}"
