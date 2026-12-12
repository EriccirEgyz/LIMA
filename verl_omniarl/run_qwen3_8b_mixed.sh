#!/usr/bin/env bash
# Whole-task conversational/non-conversational RL; policy settings reuse DAG-S.
set -eo pipefail
MIXED_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TRAIN_FILE="${TRAIN_FILE:-$MIXED_REPO_ROOT/../data/rl/omni_mixed/train.json}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_8b_omni_mixed_grpo}"
export OMNIARL_LOG_ROOT="${OMNIARL_LOG_ROOT:-$MIXED_REPO_ROOT/../logs/omni_mixed_rl/${EXPERIMENT_NAME}_$(date -u +%Y%m%dT%H%M%SZ)}"
exec bash "$MIXED_REPO_ROOT/run_qwen3_8b.sh" --config-name=mixed_grpo "$@"
