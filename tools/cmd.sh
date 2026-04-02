#!/usr/bin/env bash
set -euo pipefail

# Single-entry command presets to avoid copy/paste line-break issues.
# Usage:
#   bash tools/cmd.sh list
#   bash tools/cmd.sh train_a10_fast
#   bash tools/cmd.sh train_a10_strong
#   bash tools/cmd.sh eval_cwru_latest
#   bash tools/cmd.sh tail_last_log

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

action="${1:-list}"

list_actions() {
  cat <<'EOF'
Available actions:
  list
  train_a10_fast
  train_a10_strong
  eval_cwru_latest
  tail_last_log
EOF
}

find_latest_ckpt_dir() {
  find experiments/runs -type f -name backbone.pth -printf '%T@ %h\n' | sort -n | tail -n 1 | awk '{print $2}'
}

find_cwru_dir() {
  find datasets/cwru -type f -name signals.npy -printf '%h\n' | head -n 1
}

train_a10_fast() {
  mkdir -p experiments/logs
  local run_name="quick_a10_xlarge_bs640_lr2e3_s42"
  local log_file="experiments/logs/${run_name}.log"
  python experiments/train.py \
    --data_source sound_api_cache \
    --task risk \
    --horizon 10 \
    --cache_dir datasets/sound_api/cache_npz \
    --device cuda --amp \
    --model_scale xlarge --embedding_dim 1024 --head_dropout 0.10 \
    --workers 20 --batch_size 640 --epochs 40 --lr 0.0020 \
    --optimizer adamw --weight_decay 5e-4 \
    --scheduler cosine --min_lr 8e-7 \
    --early_stop_patience 8 --early_stop_min_delta 5e-5 \
    --sound_split_mode leave_one_condition_out \
    --condition_policy xjtu_3cond \
    --calibrate_threshold \
    --seed 42 \
    --run_name "${run_name}" 2>&1 | tee "${log_file}"
}

train_a10_strong() {
  mkdir -p experiments/logs
  local run_name="formal_a10_xlarge_bs768_lr2p2e3_s42"
  local log_file="experiments/logs/${run_name}.log"
  python experiments/train.py \
    --data_source sound_api_cache \
    --task risk \
    --horizon 10 \
    --cache_dir datasets/sound_api/cache_npz \
    --device cuda --amp \
    --model_scale xlarge --embedding_dim 1024 --head_dropout 0.15 \
    --workers 20 --batch_size 768 --epochs 60 --lr 0.0022 \
    --optimizer adamw --weight_decay 7e-4 \
    --scheduler cosine --min_lr 8e-7 \
    --early_stop_patience 12 --early_stop_min_delta 5e-5 \
    --sound_split_mode leave_one_condition_out \
    --condition_policy xjtu_3cond \
    --calibrate_threshold \
    --seed 42 \
    --run_name "${run_name}" 2>&1 | tee "${log_file}"
}

eval_cwru_latest() {
  local ckpt_dir
  local cwru_dir
  ckpt_dir="$(find_latest_ckpt_dir)"
  cwru_dir="$(find_cwru_dir)"
  if [[ -z "${ckpt_dir}" ]]; then
    echo "未找到 checkpoint: experiments/runs/*/checkpoints/backbone.pth"
    exit 1
  fi
  if [[ -z "${cwru_dir}" ]]; then
    echo "未找到 CWRU: datasets/cwru/**/signals.npy"
    exit 1
  fi
  echo "use_ckpt=${ckpt_dir}"
  echo "use_cwru=${cwru_dir}"
  python tools/eval_cross_domain.py --checkpoint_dir "${ckpt_dir}" --cwru_dir "${cwru_dir}" --device cuda --threshold 0.5
  python tools/eval_cross_domain.py --checkpoint_dir "${ckpt_dir}" --cwru_dir "${cwru_dir}" --device cuda --threshold 0.9
  python tools/eval_cross_domain.py --checkpoint_dir "${ckpt_dir}" --cwru_dir "${cwru_dir}" --device cuda --threshold 0.95
}

tail_last_log() {
  local f
  f="$(find experiments/logs -type f -name '*.log' -printf '%T@ %p\n' | sort -n | tail -n 1 | awk '{print $2}')"
  if [[ -z "${f}" ]]; then
    echo "未找到日志文件: experiments/logs/*.log"
    exit 1
  fi
  echo "tailing: ${f}"
  tail -f "${f}"
}

case "${action}" in
  list) list_actions ;;
  train_a10_fast) train_a10_fast ;;
  train_a10_strong) train_a10_strong ;;
  eval_cwru_latest) eval_cwru_latest ;;
  tail_last_log) tail_last_log ;;
  *)
    echo "Unknown action: ${action}"
    list_actions
    exit 2
    ;;
esac

