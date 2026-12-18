#!/usr/bin/env bash
# ============================================================
# spbench_v1 trajectory rollout 采集入口(教师模型在 env 里跑,采多轮轨迹;smoke/full 同一脚本,参数区分)
#
# 原理:调 OmniaBench 官方 harness 的 SFT env(run_eval.py
#   --env-name omniabench_conversation_sft),教师模型在可执行
#   环境里多轮 tool call,harness 记录 env_trajectory 并跑
#   rubric 评分。Route1 与旧 spbench_v1 的输入、输出目录分开。
#
# 用法:
#   export AGENT_API_KEY=sk-xxx        # yibuapi key(必填)
#   ./src/traj/rollout_spbench.sh --mode verify  # 1 条快速验证(三态 think 检查等)
#   ./src/traj/rollout_spbench.sh --mode smoke   # 3 条冒烟
#   ./src/traj/rollout_spbench.sh --mode full    # 全量 1102 条
#   ./src/traj/rollout_spbench.sh --mode route1 --dry-run  # 离线检查，不写文件
#   ./src/traj/rollout_spbench.sh --mode route1            # 354 题 × 7 次
#   ./src/traj/rollout_spbench.sh --mode route1 --resume   # 仅续此批次
#   首次准备 Route1 输入（从 LIMA 根目录运行）：
#   mkdir -p data/raw
#   python3 src/traj/prepare_tasks.py data/rl/route1/route1_ready.json data/raw/spbench_route1_prepared.json
#
# 可选覆盖:
#   MODEL=deepseek-v4-pro       Agent 模型
#   USER_MODEL=xxx              模拟用户模型，默认跟随 MODEL
#   JUDGE_MODEL=xxx             Rubric Judge 模型，默认跟随 MODEL，独立于 USER_MODEL
#   TEMPERATURE=0.5             agent 采样温度,默认 0.5(harness 默认值)
#   WORKERS=16                  Route1 默认并发 16
#   OMNIA_PYTHON=...            指定解释器，默认优先 evaluation/.venv、再用 ~/envs/gyz_rl
#   PASS_K=7                    每 task 采样次数(Route1 默认 7，其余默认 1)。>1 时产物文件名/分片目录带
#                               _passk{N} 后缀,与 pass_k=1 的产物天然隔离;resume 只在
#                               同 pass_k 内捞历史分片(跨 pass_k 不互认)。与 pass_k=1
#                               的产物合并抽取时,两批 sample_idx 都从 1 编号,需先把
#                               一批重编号(如 +N)再合并,否则同 key 后写覆盖会丢样本
#   OUT_NAME=full_pass7         覆盖保存目录最后一级名(默认 verify/smoke→smoke,
#                               full→full)。如 passk7 想与 pass_k=1 分目录存放时用
# 混合模型示例（从 LIMA 根目录离线检查）：
#   MODEL=glm-5.3-flash USER_MODEL=deepseek-v4.1-flash-1214 JUDGE_MODEL=deepseek-v4.1-flash-1214 \
#     OUT_NAME=glm53_ds41_pass7 ./src/traj/rollout_spbench.sh --mode route1 --dry-run
# 思考设置：Agent 开，User 和 Judge 关。DeepSeek 请求显式传入 thinking.type，
# GLM 的思考模式由服务端默认设置决定。
# ============================================================
set -euo pipefail

MODE="smoke"
RESUME=0
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2;;
    --resume) RESUME=1; shift;;
    --dry-run) DRY_RUN=1; shift;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

BASE_URL="${BASE_URL:-https://yibuapi.com/v1}"
MODEL="${MODEL:-deepseek-v4-pro}"
USER_MODEL="${USER_MODEL:-$MODEL}"
JUDGE_MODEL="${JUDGE_MODEL:-$MODEL}"
TEMPERATURE="${TEMPERATURE:-0.5}"
OUT_NAME="${OUT_NAME:-}"

LIMA=$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/../..")
EVAL=$LIMA/OmniaBench/evaluation
if [[ -z "${OMNIA_PYTHON:-}" ]]; then
  if [[ -x "$EVAL/.venv/bin/python" ]]; then
    OMNIA_PYTHON="$EVAL/.venv/bin/python"
  elif [[ -x "$HOME/envs/gyz_rl/bin/python" ]]; then
    OMNIA_PYTHON="$HOME/envs/gyz_rl/bin/python"
  else
    OMNIA_PYTHON=python3
  fi
fi

EXPERIMENT=spbench_v1
TASKS="$LIMA/data/raw/spbench_v1_0_prepared.json"

case "$MODE" in
  verify)
    GLOBAL_ID_RANGE="1-1"
    WORKERS=1
    OUT_NAME=${OUT_NAME:-smoke}
    ;;
  smoke)
    GLOBAL_ID_RANGE="1-3"
    WORKERS=3
    OUT_NAME=${OUT_NAME:-smoke}
    ;;
  full)
    GLOBAL_ID_RANGE="1-1102"
    WORKERS=16
    OUT_NAME=${OUT_NAME:-full}
    ;;
  route1)
    EXPERIMENT=spbench_route1
    TASKS="$LIMA/data/raw/spbench_route1_prepared.json"
    GLOBAL_ID_RANGE=all
    WORKERS=${WORKERS:-16}
    PASS_K=${PASS_K:-7}
    OUT_NAME=${OUT_NAME:-pass$PASS_K}
    # 使用当前 shell 的网络设置。文件题从 fs_inputs 开始，不读取历史快照。
    unset OMNIABENCH_FS_BUNDLE_ROOT OMNIABENCH_FS_TMP_ROOT
    ;;
  *) echo "MODE 必须是 verify|smoke|full|route1" >&2; exit 1;;
esac
PASS_K=${PASS_K:-1}
if [[ ! "$PASS_K" =~ ^[1-9][0-9]*$ || ! "$WORKERS" =~ ^[1-9][0-9]*$ ]]; then
  echo "PASS_K 和 WORKERS 必须是正整数" >&2
  exit 1
fi
if [[ ! -f "$TASKS" ]]; then
  echo "找不到任务文件 $TASKS，请先按脚本开头的说明准备输入。" >&2
  exit 1
fi
OUT="$LIMA/data/trajectories/$EXPERIMENT/$OUT_NAME"
LOG_DIR="$LIMA/logs/$EXPERIMENT"

cd "$EVAL"
# ---- env-name 选择(run_eval.py ENV_CLS_MAP,四个=两个维度的组合)----
#   conversation_*     多轮对话:UserAgent 模拟用户(persona 驱动),用户发 ###STOP### 终止
#   non_conversation_* 单轮多步:任务描述即开场,无用户模拟,agent 自报 "Task Completed/Failed" 终止
#   *_rl  = base_env 子类:每步 exec checklist 校验函数(check_func 对比 init/final state)算 RL reward
#   *_sft = 独立实现:不算 reward(官方注释:SFT 为省成本不合成校验函数),
#           轨迹质量事后靠 rubric judge 打分过滤
#   四者 MAX_STEPS 均为 200(源码 MAX_STEPS_MAP 为准,argparse help 里 rl=100/30 是过时文案)
#   spbench=多轮 DAG 任务 + 目的是采 SFT 轨迹 → conversation_sft
# run_eval 支持按变量名取 key，不把密钥展开到命令行。
ARGS=(
  --env-name omniabench_conversation_sft
  --task-items-path "$TASKS" --global-id-range "$GLOBAL_ID_RANGE"
  --agent-model "$MODEL" --agent-provider openai
  --agent-api-key AGENT_API_KEY --agent-base-url "$BASE_URL"
  --user-model "$USER_MODEL" --user-provider openai
  --user-api-key AGENT_API_KEY --user-base-url "$BASE_URL"
  --rubric-judge-model "$JUDGE_MODEL" --rubric-judge-provider openai
  --rubric-judge-api-key AGENT_API_KEY --rubric-judge-base-url "$BASE_URL"
  --lang-filter all --prompt-lang auto
  --max-task-workers "$WORKERS" --pass-k "$PASS_K" --temperature "$TEMPERATURE"
  --enable-thinking
  --thinking-config '{"user_enable_thinking": false, "rubric_judge_enable_thinking": false}'
  --out-dir "$OUT"
)
if (( RESUME )); then
  ARGS+=(--resume)
fi

run_spbench() {
  "$OMNIA_PYTHON" -B -u - "$MODE" "$DRY_RUN" "${ARGS[@]}" <<'PY'
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
import run_eval

mode, dry_run = sys.argv[1:3]
del sys.argv[1:3]
args = run_eval.build_parser().parse_args()
if mode == "route1":
    tasks = run_eval._load_task_items(args.task_items_path)
    domain_map = json.loads(Path("data/task_domain_map.json").read_text(encoding="utf-8"))
    expected = {int(t["global_id"]) for t in domain_map if t["route"] == "route1"}
    if (len(tasks) != len(expected) or {int(t["global_id"]) for t in tasks} != expected
            or len({t["env_id"] for t in tasks}) != len(tasks)):
        raise SystemExit("Route1 名单不符或 env_id 重复，请重新准备输入。")
    del tasks

    # 同一题的多个 sample 会并发执行。原生文件目录只按 env_id/task_id 区分，
    # 后一次 reset 会清空前一次的文件。仅为本次 Route1 进程注册独立工作目录。
    class Route1Env(run_eval.OmniaBenchConvSFTEnv):
        def load_env_and_instance(self, env_id, init_config):
            task = self.task_item
            has_files = task.get("fs_inputs") or any(
                tool["function"]["name"].startswith("fs_") for tool in task["env_item"]["tools"]
            )
            if has_files:
                self.workspace = tempfile.TemporaryDirectory(prefix="spbench-route1-")
                task["fs_runtime_bootstrap"] = {"sandbox_root_dir": self.workspace.name}
            super().load_env_and_instance(env_id, init_config)
            if task.get("fs_inputs"):
                fs = self.env_instance._adapter_runtime["fs"]
                if not fs.get("bootstrap_info", {}).get("build_success"):
                    raise RuntimeError(f"文件初始化失败，global_id={task['global_id']}")

    run_eval.ENV_CLS_MAP[args.env_name] = Route1Env

if dry_run == "1":
    ids = run_eval._resolve_task_ids(args.task_items_path, global_id_range=args.global_id_range,
                                    lang_filter=args.lang_filter)
    print(f"[dry-run] {len(ids)} tasks × {args.pass_k} = {len(ids) * args.pass_k} runs "
          f"(总计划，未扣除续跑记录), workers={args.max_task_workers}, resume={args.resume}")
    print(f"agent={args.agent_model}, user={args.user_model}, judge={args.rubric_judge_model}, "
          f"temperature={args.temperature}, agent_thinking={args.enable_thinking}, {args.thinking_config}")
    print(f"tasks={args.task_items_path}\nout={args.out_dir}")
else:
    run_eval.main()
PY
}

if (( DRY_RUN )); then
  run_spbench
  exit 0
fi
: "${AGENT_API_KEY:?请先 export AGENT_API_KEY，离线检查可用 --dry-run}"
mkdir -p "$OUT" "$LOG_DIR"
if [[ "$MODE" == route1 ]]; then
  exec {lock_fd}<"$OUT"
  flock -n "$lock_fd" || { echo "已有进程在写入 $OUT" >&2; exit 1; }
  if (( ! RESUME )) && compgen -G "$OUT/*_incremental_shards" >/dev/null; then
    echo "$OUT 已有采样分片。续跑请加 --resume，新批次请更换 OUT_NAME。" >&2
    exit 1
  fi
fi
LOG="$LOG_DIR/rollout_${MODE}_pass${PASS_K}_$(date +%Y%m%d_%H%M%S).log"
echo "=== $MODE agent=$MODEL user=$USER_MODEL judge=$JUDGE_MODEL temperature=$TEMPERATURE pass_k=$PASS_K → $OUT ==="
echo "log=$LOG"
run_spbench 2>&1 | tee "$LOG"
