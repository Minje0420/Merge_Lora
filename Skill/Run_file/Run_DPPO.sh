#!/usr/bin/env bash
set -euo pipefail

skill_dir="/home/kimminje/Merge_Lora/Skill"
python_bin="/home/kimminje/miniconda3/envs/env_maniskill_vla/bin/python"
log_dir="${skill_dir}/logs"
gpu_id=""
run_label="baseline"
forward_args=()

while (($#)); do
  case "$1" in
    --gpu)
      if (($# < 2)); then
        echo "--gpu requires an index" >&2
        exit 2
      fi
      gpu_id="$2"
      shift 2
      ;;
    --run-label|--core-variable)
      if (($# < 2)); then
        echo "$1 requires a value" >&2
        exit 2
      fi
      run_label="$2"
      forward_args+=("--run-label" "$2")
      shift 2
      ;;
    *)
      forward_args+=("$1")
      shift
      ;;
  esac
done

if [[ -z "${gpu_id}" ]]; then
  echo "usage: $0 --gpu INDEX --run-label LABEL [Train_DPPO.py options]" >&2
  exit 2
fi
if [[ ! "${gpu_id}" =~ ^[0-9]+$ ]]; then
  echo "--gpu must be a non-negative integer" >&2
  exit 2
fi

session_start="$(date +%Y%m%d_%H%M%S_%N)"
safe_label="$(printf '%s' "${run_label}" | tr -cs 'A-Za-z0-9._-' '_')"
log_file="${log_dir}/dppo_${safe_label}_${session_start}.log"
pid_file="${log_file%.log}.pid"

mkdir -p "${log_dir}"
cd "${skill_dir}"
nohup env CUDA_VISIBLE_DEVICES="${gpu_id}" \
  "${python_bin}" Train/Train_DPPO.py \
  --device cuda:0 \
  --session-start "${session_start}" \
  "${forward_args[@]}" \
  > "${log_file}" 2>&1 &
pid=$!
printf '%s\n' "${pid}" > "${pid_file}"

printf 'PID: %s\n' "${pid}"
printf 'GPU: %s\n' "${gpu_id}"
printf 'Log: %s\n' "${log_file}"
printf 'PID file: %s\n' "${pid_file}"
