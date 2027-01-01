#!/usr/bin/env bash
# RL2 only. Run in the activated RL environment.
set -eo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OMNIARL_REPO_ROOT="$PWD" OMNIABENCH_EVALUATION_ROOT="$PWD/../OmniaBench/evaluation"
unset OMNIABENCH_FS_BUNDLE_ROOT
python_bin=python3
if [[ -n "${RL_ENV_PREFIX:-}" ]]; then
    python_bin="$RL_ENV_PREFIX/bin/python"
fi
case "${1:-}" in
    ""|-h|--help)
        cat <<'USAGE'
Usage: bash run_qwen3_8b_rl2.sh ACTION
  build [--download]   Verify RAW_ROOT and reconstruct 86 DAG-S + 140 Route1 tasks in POOL.
  model [--download]   Verify the pinned SFT checkpoint-11 under MODEL_PATH.
  prepare              Freeze first turns in POOL. May call the configured user API.
  verify               Verify all 226 tasks and cached first turns offline.
  config               Show the resolved training configuration without starting training.
  smoke                Run an isolated 16-task, 2-step GPU test.
  train                Start fresh from SFT for 10 epochs, 30 steps, saving every 3 steps.
  resume N             Resume the latest complete formal checkpoint for this run.

Use a dedicated RUN_ID=rl2_... and absolute RUN_ROOT ending in that ID.
Set POOL=$RUN_ROOT/data/dag_s86_route1_140_pass7_1to4 for data commands.
Launch requires RL_CONDA_BASE, RL_ENV_PREFIX, MODEL_PATH, eight GPU IDs in
CUDA_VISIBLE_DEVICES and OMNIARL_{USER,JUDGE}_{BASE_URL,API_KEY}.
USAGE
        [[ $# -gt 0 ]] || exit 2
        ;;
    build|model|prepare|verify) exec "$python_bin" -B -m OmniaRL.rl2_data "$@" ;;
    *) exec "$python_bin" -B -m OmniaRL.rl2 "$@" ;;
esac
