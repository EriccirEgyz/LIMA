#!/usr/bin/env bash
# Use the shared dependency environment while explicitly choosing this source tree.
set -eo pipefail
OMNIARL_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OMNIARL_PROJECT_ROOT="$(cd "$OMNIARL_REPO_ROOT/.." && pwd)"
export OMNIARL_REPO_ROOT
export OMNIABENCH_EVALUATION_ROOT="${OMNIABENCH_EVALUATION_ROOT:-$OMNIARL_PROJECT_ROOT/OmniaBench/evaluation}"
RL_ENV_PREFIX="${RL_ENV_PREFIX:-/data/home/chengyushen/envs/gyz_rl}"
if [[ ! -x "$RL_ENV_PREFIX/bin/python" ]]; then
    echo "Missing RL environment: $RL_ENV_PREFIX" >&2
    exit 1
fi
export PATH="$RL_ENV_PREFIX/bin:$PATH"
export CUDA_HOME="$RL_ENV_PREFIX"
export LD_LIBRARY_PATH="$RL_ENV_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$OMNIARL_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMNIARL_CACHE_ROOT="${OMNIARL_CACHE_ROOT:-/data/home/chengyushen/.cache/rl-h200-236/omniarl}"
# Keep Ray's UNIX socket path short enough for Linux's limit.
export OMNIARL_RAY_ROOT="${OMNIARL_RAY_ROOT:-/data/home/chengyushen/.cache/rl-h200-236}"
export TMPDIR="$OMNIARL_CACHE_ROOT/tmp"
export OMNIARL_TRAIN_FILE="${OMNIARL_TRAIN_FILE:-$OMNIARL_PROJECT_ROOT/data/rl/dag_s/train.json}"
OMNIARL_RUN_NAME="${OMNIARL_RUN_NAME:-dag_s_smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
export OMNIARL_LOG_ROOT="${OMNIARL_LOG_ROOT:-$OMNIARL_PROJECT_ROOT/logs/dag_s_rl/$OMNIARL_RUN_NAME}"
export OMNIARL_OUTPUT_ROOT="${OMNIARL_OUTPUT_ROOT:-$OMNIARL_PROJECT_ROOT/results/dag_s_rl/$OMNIARL_RUN_NAME}"
export NGPUS_PER_NODE="${NGPUS_PER_NODE:-1}"
mkdir -p "$TMPDIR" "$OMNIARL_LOG_ROOT"
cd "$OMNIARL_REPO_ROOT"
exec "$RL_ENV_PREFIX/bin/python" -B -m OmniaRL.train "$@"
