#!/usr/bin/env bash
# OmniaBench Route2 (Solver) 教师采样。单轮多步，无模拟用户，使用原版 Rubric Judge。
# 从 LIMA 根目录运行，或在 src/traj 下直接使用 bash rollout_solver.sh。
#   bash src/traj/rollout_solver.sh --mode verify           # 1 题 × 1 次
#   bash src/traj/rollout_solver.sh --mode full --dry-run   # 离线检查，不需要密钥
#   bash src/traj/rollout_solver.sh --mode full --resume    # 60 题 × 7 次，首次也可用
#   bash src/traj/rollout_solver.sh --mode smoke            # 3 题 × 2 次
# 可用环境变量覆盖 MODEL、JUDGE_MODEL、BASE_URL、TEMPERATURE、PASS_K、WORKERS、OUT_NAME。
# Judge 默认复用教师接口和密钥。不同接口请同时指定 JUDGE_BASE_URL 和 JUDGE_API_KEY。
# 非交互运行前请设置 AGENT_API_KEY。可指定 OMNIA_PYTHON 和 SOLVER_TASKS。
# 教师沿用评测器每次请求 10000 token 的上限，触及上限时仅提示，不改变评分。
# --dry-run 可不提供密钥。如果已设置密钥，会在本地检查格式，不发请求。
set -euo pipefail

MODE=smoke
RESUME=0
DRY_RUN=0
while (( $# )); do
  case "$1" in
    --mode) MODE="${2:?--mode 需要 verify、smoke 或 full}"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  verify) IDS=1000013; PASS_K=${PASS_K:-1}; WORKERS=1 ;;
  smoke)  IDS=1000013,1000024,1000036; PASS_K=${PASS_K:-2}; WORKERS=${WORKERS:-6} ;;
  full)   IDS=all; PASS_K=${PASS_K:-7}; WORKERS=${WORKERS:-6} ;;
  *) echo "请使用 --mode verify|smoke|full" >&2; exit 2 ;;
esac
if [[ ! $PASS_K =~ ^[1-9][0-9]*$ || ! $WORKERS =~ ^[1-9][0-9]*$ ]]; then
  echo "PASS_K 和 WORKERS 必须是正整数" >&2
  exit 2
fi

BASE_URL=${BASE_URL:-https://api.zcloudapi.cn/v1}
MODEL=${MODEL:-glm-5.3-flash}
JUDGE_MODEL=${JUDGE_MODEL:-deepseek-v4.1-flash-1214}
JUDGE_BASE_URL=${JUDGE_BASE_URL:-$BASE_URL}
TEMPERATURE=${TEMPERATURE:-0.5}
export LIMA_ROLLOUT_PROMPTS=1

LIMA=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
EVAL="$LIMA/OmniaBench/evaluation"
TASKS=${SOLVER_TASKS:-"$EVAL/data/routes/route2.json"}
# 本机的 LIMA 只带评测代码。仅在有唯一一份 One-Eval 缓存时自动使用它。
routes=("$LIMA"/../../../one_eval/One-Eval/cache/external_repos/OmniaBench/*/repo/evaluation/data/routes/route2.json)
venvs=("$EVAL/.venv" "$HOME/envs/gyz_rl")
if (( ${#routes[@]} == 1 )) && [[ -f ${routes[0]} ]]; then
  cache=${routes[0]%/repo/evaluation/data/routes/route2.json}
  venvs+=("$cache/.venv")
  if [[ -z ${SOLVER_TASKS:-} && ! -f $TASKS ]]; then TASKS=${routes[0]}; fi
fi
if [[ ! -f $TASKS ]]; then
  echo "找不到 $TASKS，请用 SOLVER_TASKS 指定官方 route2.json。" >&2
  exit 1
fi
if [[ -z ${OMNIA_PYTHON:-} ]]; then
  for venv in "${venvs[@]}"; do
    for py in "$venv/bin/python" "$venv/Scripts/python.exe"; do
      if [[ -x $py ]]; then OMNIA_PYTHON=$py; break 2; fi
    done
  done
fi
OMNIA_PYTHON=${OMNIA_PYTHON:-python3}

# 更换教师、Judge 或温度时分开保存，避免续跑时混入其他配置。
run_name="${MODE}_glm_pass${PASS_K}"
if [[ $MODEL != glm-5.3-flash ]]; then run_name="${MODE}_${MODEL//\//_}_pass${PASS_K}"; fi
if [[ $TEMPERATURE != 0.5 ]]; then run_name+="_t${TEMPERATURE}"; fi
if [[ $JUDGE_MODEL != deepseek-v4.1-flash-1214 ]]; then run_name+="_judge_${JUDGE_MODEL//\//_}"; fi
OUT_NAME=${OUT_NAME:-$run_name}
if [[ $OUT_NAME == */* || $OUT_NAME == *\\* || $OUT_NAME == . || $OUT_NAME == .. ]]; then
  echo "OUT_NAME 应当是单个目录名" >&2
  exit 2
fi
OUT="$LIMA/data/trajectories/solver/$OUT_NAME"
SAVE="$OUT/solver_passk${PASS_K}.json"
ARGS=(
  --env-name omniabench_non_conversation_rl
  --task-items-path "$TASKS" --global-id-range "$IDS"
  --lang-filter all --prompt-lang auto
  --agent-provider openai --agent-model "$MODEL"
  --agent-api-key AGENT_API_KEY --agent-base-url "$BASE_URL"
  --infer-mode fc --enable-thinking --temperature "$TEMPERATURE"
  --rubric-judge-provider openai --rubric-judge-model "$JUDGE_MODEL"
  --rubric-judge-api-key JUDGE_API_KEY --rubric-judge-base-url "$JUDGE_BASE_URL"
  --thinking-config '{"rubric_judge_enable_thinking": false}'
  --pass-k "$PASS_K" --max-task-workers "$WORKERS"
  --out-dir "$OUT" --save-file-path "$SAVE"
)
if (( RESUME )); then ARGS+=(--resume); fi

if (( ! DRY_RUN )); then
  if (( ! RESUME )) && [[ -e $SAVE || -e ${SAVE%.json}.runs.jsonl || -d ${SAVE%.json}_incremental_shards ]]; then
    echo "已有采样记录。续跑加 --resume，新批次请更换 OUT_NAME。" >&2
    exit 1
  fi
  if [[ -z ${AGENT_API_KEY:-} && -t 0 ]]; then
    IFS= read -r -s -p "API Key: " AGENT_API_KEY
    echo
  fi
  : "${AGENT_API_KEY:?请设置 AGENT_API_KEY，离线检查请用 --dry-run}"
  if [[ ${JUDGE_BASE_URL%/} == "${BASE_URL%/}" ]]; then
    JUDGE_API_KEY=${JUDGE_API_KEY:-$AGENT_API_KEY}
  fi
  : "${JUDGE_API_KEY:?Judge 使用独立接口，请设置 JUDGE_API_KEY}"
  export AGENT_API_KEY JUDGE_API_KEY
fi

# 与实跑共用评测器的参数解析和选题逻辑，避免误用其他路线或不完整题库。
"$OMNIA_PYTHON" -I -B -X utf8 - "$EVAL" "${ARGS[@]}" <<'PY'
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

# 检查经过 PowerShell 和 Git Bash 后 Python 实际收到的值。兼容自定义接口的 Bearer token。
for name in ("AGENT_API_KEY", "JUDGE_API_KEY"):
    key = os.environ.get(name)
    if key and (key == "sk-" or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", key)):
        raise SystemExit(f"{name} 格式异常。请只粘贴密钥，检查空白、换行、控制字符和多余标点。")

root = Path(sys.argv.pop(1))
sys.path.insert(0, str(root / "scripts"))
import run_eval
from result_evaluator import _normalize_rubric_items

args = run_eval.build_parser().parse_args()
for name, url in (("BASE_URL", args.agent_base_url), ("JUDGE_BASE_URL", args.rubric_judge_base_url)):
    endpoint = urlsplit(url)
    if (endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username is not None
            or endpoint.query or endpoint.fragment or any(c.isspace() for c in url)):
        raise SystemExit(f"{name} 应为纯 HTTP(S) 接口地址，请勿粘贴 Markdown 链接或密钥。")

tasks = run_eval._load_task_items(args.task_items_path)
domains = json.loads((root / "data/task_domain_map.json").read_text(encoding="utf-8"))
expected = {int(t["global_id"]) for t in domains if t["route"] == "route2"}
if len(tasks) != len(expected) or {int(t["global_id"]) for t in tasks} != expected:
    raise SystemExit("Solver 题目与 task_domain_map.json 的 Route2 名单不符。")
for task in tasks:
    items = task.get("rubrics") or []
    rubrics = _normalize_rubric_items(items)
    if (not rubrics or len(items) != len(rubrics) or any(not r["text"] for r in rubrics)
            or len({r["tag"] for r in rubrics}) != len(rubrics)):
        raise SystemExit(f"Solver 题目 {task['global_id']} 的 rubric 缺失、无效或有重复项。")
    if task.get("lang") not in ("cn", "en"):
        raise SystemExit(f"Solver 题目 {task['global_id']} 缺少有效语言。")
ids = run_eval._resolve_task_ids(args.task_items_path, global_id_range=args.global_id_range,
                                lang_filter=args.lang_filter)
if not ids or not 0 <= args.temperature <= 2:
    raise SystemExit("未选中任务或温度超出 [0, 2]。")
print(f"Solver 共 {len(ids)} 题 × {args.pass_k} = {len(ids)*args.pass_k} 条（未扣除断点），"
      f"workers={args.max_task_workers}, resume={args.resume}")
print(f"agent={args.agent_model}, temperature={args.temperature}, "
      f"judge={args.rubric_judge_model}, prompt_lang={args.prompt_lang}")
print(f"tasks={Path(args.task_items_path).resolve()}\nout={args.save_file_path}")
PY
if (( DRY_RUN )); then exit 0; fi

# 留下实跑参数和最终统计，不把密钥或 API 错误响应写入日志。
mkdir -p "$OUT" "$LIMA/logs/solver"
if command -v flock >/dev/null 2>&1; then
  exec {lock_fd}<"$OUT"
  flock -n "$lock_fd" || { echo "已有进程在写入 $OUT" >&2; exit 1; }
fi
LOG="$LIMA/logs/solver/rollout_${MODE}_pass${PASS_K}_$(date +%Y%m%d_%H%M%S).log"
printf 'mode=%s agent=%s judge=%s temperature=%s pass_k=%s workers=%s resume=%s\ntasks=%s\nout=%s\n' \
  "$MODE" "$MODEL" "$JUDGE_MODEL" "$TEMPERATURE" "$PASS_K" "$WORKERS" "$RESUME" "$TASKS" "$SAVE" | tee "$LOG"
echo "进度行的 score 是 Rubric 评分，结束后请同时检查 Judge 解析失败数。"
"$OMNIA_PYTHON" -I -B -X utf8 -u - "$EVAL" "${ARGS[@]}" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv.pop(1)) / "scripts"))
import run_eval
from agent import agent_llm_inference as llm

# 仅在本次 Solver 进程内包装请求。原始异常可能含 Authorization 或响应正文。
create_completion = llm._create_chat_completion


def diagnostic_completion(*args, **kwargs):
    try:
        response = create_completion(*args, **kwargs)
    except Exception as exc:
        chain = []
        cause = exc
        while cause is not None and len(chain) < 6:
            label = type(cause).__name__
            # 评测器会把消息中的 BadRequestError 当成不可重试标记。
            if label == "BadRequestError":
                label = "HTTPBadRequest"
            for field in ("status_code", "errno", "winerror"):
                value = getattr(cause, field, None)
                if isinstance(value, int):
                    label += f" {field}={value}"
            if label == "LocalProtocolError" and "illegal header" in str(cause).lower():
                label += " (invalid header)"
            if label == "RemoteProtocolError" and "disconnected" in str(cause).lower():
                label += " (server disconnected)"
            chain.append(label)
            cause = cause.__cause__ or cause.__context__
        # 保留原评测器判定不可重试错误的关键词，绝不拼接原始错误文本。
        markers = ("maximum context length is", "max_context_length",
                   "invalid_request_error", "BadRequestError", "parameter=input_tokens")
        message = str(exc)
        reason = next((tag for tag in markers if tag in message), "")
        summary = " -> ".join(chain)
        raise RuntimeError(f"[Solver API] {summary} {reason}".rstrip()) from None
    if response.choices and response.choices[0].finish_reason == "length":
        print(f"[Solver] {kwargs.get('model')} 返回 finish_reason=length，请检查该次回答是否截断。")
    return response


llm._create_chat_completion = diagnostic_completion
run_eval.main()
PY
"$OMNIA_PYTHON" -I -B -X utf8 "$LIMA/src/traj/summarize_task_passes.py" --input "$SAVE" | tee -a "$LOG"
