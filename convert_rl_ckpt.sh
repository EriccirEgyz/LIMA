#!/usr/bin/env bash
# Convert verl FSDP/FSDP2 checkpoints to Hugging Face BF16 weights on CPU.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash convert_rl_ckpt.sh [--dry-run] [CHECKPOINT_DIR [OUTPUT_DIR]]

CHECKPOINT_DIR accepts a global_step_N directory or its actor subdirectory.
Default: verl_omniarl/checkpoints/OmniaRL/qwen3_8b_dag_s95_spbench32_sft_32k_rl_dag_s/global_step_6
OUTPUT_DIR defaults to the sibling global_step_N_hf directory.
Relative paths are resolved from the caller's working directory.

--dry-run checks paths, metadata and shard files without loading weights,
          activating Conda or creating output files.
Environment overrides: RL_ENV_PREFIX, RL_CONDA_BASE (same as OmniaRL).
EOF
}

die() { echo "Error: $*" >&2; exit 1; }

dry_run=false
args=()
while (($#)); do
    case "$1" in
        --dry-run) dry_run=true ;;
        -h|--help) usage; exit 0 ;;
        --) shift; args+=("$@"); break ;;
        -*) die "Unknown option: $1 (use --help)" ;;
        *) args+=("$1") ;;
    esac
    shift
done
((${#args[@]} <= 2)) || die "Expected at most CHECKPOINT_DIR and OUTPUT_DIR (use --help)"
for arg in "${args[@]}"; do
    [[ -n "$arg" ]] || die "Paths must not be empty"
done

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_REPO_ROOT="$PROJECT_DIR/verl_omniarl"
RL_ENV_PREFIX="${RL_ENV_PREFIX:-$HOME/envs/gyz_rl}"
RL_CONDA_BASE="${RL_CONDA_BASE:-$HOME/miniconda3}"
CKPT_DIR="${args[0]:-$VERL_REPO_ROOT/checkpoints/OmniaRL/qwen3_8b_dag_s95_spbench32_sft_32k_rl_dag_s/global_step_6}"
[[ -d "$CKPT_DIR" ]] || die "Checkpoint directory not found: $CKPT_DIR"
CKPT_DIR="$(cd "$CKPT_DIR" && pwd -P)"
if [[ -d "$CKPT_DIR/actor" ]]; then
    ACTOR_DIR="$CKPT_DIR/actor"
elif [[ -f "$CKPT_DIR/fsdp_config.json" && -d "$CKPT_DIR/huggingface" ]]; then
    ACTOR_DIR="$CKPT_DIR"
    CKPT_DIR="$(dirname "$ACTOR_DIR")"
else
    die "Expected a checkpoint containing actor/ or an actor directory: $CKPT_DIR"
fi
OUTPUT_DIR="$(realpath -m -- "${args[1]:-${CKPT_DIR}_hf}")"
[[ -x "$RL_ENV_PREFIX/bin/python" ]] || die "Missing RL environment: $RL_ENV_PREFIX"
[[ -r "$RL_CONDA_BASE/etc/profile.d/conda.sh" ]] || die "Missing Conda initialization: $RL_CONDA_BASE"
[[ -f "$VERL_REPO_ROOT/verl/model_merger/__main__.py" ]] || die "Missing model merger: $VERL_REPO_ROOT"
# Resolve environment overrides before changing the working directory.
RL_ENV_PREFIX="$(cd "$RL_ENV_PREFIX" && pwd -P)"
RL_CONDA_BASE="$(cd "$RL_CONDA_BASE" && pwd -P)"

"$RL_ENV_PREFIX/bin/python" -B - "$CKPT_DIR" "$ACTOR_DIR" "$OUTPUT_DIR" <<'PY'
import json
import sys
from pathlib import Path

checkpoint, actor, output = (Path(p).resolve() for p in sys.argv[1:])

def fail(message):
    sys.exit(f"Error: {message}")

for path in (actor / "fsdp_config.json", actor / "huggingface/config.json",
             actor / "huggingface/tokenizer_config.json"):
    if not path.is_file() or path.stat().st_size == 0:
        fail(f"Missing or empty checkpoint metadata: {path}")
try:
    fsdp = json.loads((actor / "fsdp_config.json").read_text())
    model = json.loads((actor / "huggingface/config.json").read_text())
except (OSError, ValueError) as exc:
    fail(f"Cannot read checkpoint metadata: {exc}")
if not isinstance(fsdp, dict) or not isinstance(model, dict):
    fail("FSDP and model metadata must be JSON objects")
world_size = fsdp.get("world_size")
if type(world_size) is not int or world_size < 1:
    fail(f"Invalid FSDP world_size: {world_size!r}")
if fsdp.get("FSDP_version") not in (1, 2):
    fail(f"Unsupported FSDP version: {fsdp.get('FSDP_version')!r}")
expected = {f"model_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size)}
for name in sorted(expected):
    path = actor / name
    if not path.is_file() or path.stat().st_size == 0:
        fail(f"Missing or empty model shard: {path}")
unexpected = {p.name for p in actor.glob("model_world_size_*_rank_*.pt")} - expected
if unexpected:
    fail(f"Unexpected model shards: {sorted(unexpected)}")
if output == checkpoint or checkpoint in output.parents:
    fail("Output must be outside the source checkpoint directory")
if output.exists() and (not output.is_dir() or any(output.iterdir())):
    fail(f"Output must be a new or empty directory: {output}")
print(f"Validated FSDP{fsdp['FSDP_version']}, {world_size} model shards, model_type={model.get('model_type')}")
PY

merge_command=("$RL_ENV_PREFIX/bin/python" -B -m verl.model_merger merge
    --backend fsdp --local_dir "$ACTOR_DIR" --target_dir "$OUTPUT_DIR")
echo "Source: $ACTOR_DIR"
echo "Target: $OUTPUT_DIR"
echo "Source tree: $VERL_REPO_ROOT"
echo "Environment: $RL_ENV_PREFIX"
printf 'Command:'
printf ' %q' "${merge_command[@]}"
printf '\n'
if [[ "$dry_run" == true ]]; then
    echo "Dry run complete; weights were not loaded and no files were written."
    exit 0
fi

# Conda activation hooks may reference unset variables.
set +u
source "$RL_CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$RL_ENV_PREFIX"
set -u
export PYTHONPATH="$VERL_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=""
cd "$VERL_REPO_ROOT"

echo "=== Converting FSDP checkpoint to Hugging Face BF16 format (CPU) ==="
"${merge_command[@]}"
echo "=== Conversion complete: $OUTPUT_DIR ==="
