#!/usr/bin/env bash
# Qwen3-8B | Route4 + Route1 | GRPO
set -euo pipefail

MIXED_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIMA_DIR="$(cd "$MIXED_REPO_ROOT/.." && pwd)"

########################### user-adjustable ###########################
# 3:1 SFT 第 1 个 epoch。优先使用外部指定的 GPU。
export MODEL_PATH="${MODEL_PATH:-$LIMA_DIR/LLaMA-Factory/models/qwen3-8b/dag_s95_spbench32_sft_32k/checkpoint-11}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"

# Route4 200 题、Route1 67 题，选题 seed=42。先用 OmniaRL.prepare_dialogue
# 在题集目录准备首轮用户请求并生成 train.json。文件题按 fs_inputs 初始化。
export TRAIN_FILE="${TRAIN_FILE:-$LIMA_DIR/data/rl/omni_mixed/dag_s200_route1_67_seed42/train.json}"
unset OMNIABENCH_FS_BUNDLE_ROOT

# 改配比或起点时同步更换实验名，避免自动续训旧实验。
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_8b_dag_s95_spbench32_sft_32k_rl_mixed_3to1}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-null}"
export SAVE_FREQ="${SAVE_FREQ:-4}"

# 配比由题集决定。每轮随机打乱，267 题按每批 64 题取 4 批，丢弃尾部 11 题。
# 在终端配置 OMNIARL_USER_* 和 OMNIARL_JUDGE_*，用户模型需与首轮准备时一致。
########################### end user-adjustable #######################

export OMNIARL_LOG_ROOT="${OMNIARL_LOG_ROOT:-$LIMA_DIR/logs/omni_mixed_rl/${EXPERIMENT_NAME}_$(date -u +%Y%m%dT%H%M%SZ)}"
# Keep Hydra's positional overrides together after the common launcher's defaults.
exec bash "$MIXED_REPO_ROOT/run_qwen3_8b.sh" "$@" --config-name=mixed_grpo
