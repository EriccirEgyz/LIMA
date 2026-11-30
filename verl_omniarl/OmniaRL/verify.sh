#!/usr/bin/env bash
set -eo pipefail
OMNIARL_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RL_ENV_PREFIX="${RL_ENV_PREFIX:-/data/home/chengyushen/envs/gyz_rl}"
export PYTHONPATH="$OMNIARL_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="$RL_ENV_PREFIX"
export LD_LIBRARY_PATH="$RL_ENV_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="${OMNIARL_CACHE_ROOT:-/data/home/chengyushen/.cache/rl-h200-236/omniarl}/tests"
mkdir -p "$TMPDIR"
cd "$OMNIARL_REPO_ROOT"
exec "$RL_ENV_PREFIX/bin/python" -B -m unittest discover -s OmniaRL/tests -v "$@"
