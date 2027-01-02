# OmniaRL 的 DAG-S、Route1、Solver 和 Program 训练

本模块基于官方 verl 提交 `d62da4950573d7a4b7ef2362337952e7ab59e78d`（0.6.1），
使用 SGLang、FSDP2 和 GRPO 训练完整的 OmniaBench 工具任务。

## 任务与评分

训练端读取 `OmniaBench/evaluation/data/task_domain_map.json`，按 `global_id` 识别题目。
单轮任务可以连续使用多个工具。DAG-S、Route1 和 Solver 均使用下文的 `rubric_decisions_v2`。
Program 由题目自带的 Verifier 在本地评分。

| 领域 | 数据来源标记 | 公开输入及结束方式 |
| --- | --- | --- |
| DAG-S | `omniabench_dag_s` | 给定任务，执行后回复 `Task Completed` |
| Route1 | `omniabench_dag` | 从已准备的首轮用户消息开始，模拟用户发出 STOP 后结束 |
| Solver | `omniabench_solver` | 给定任务，最后提交具体方案和题目要求的理由 |
| Program | `omniabench_program` | 给定任务，最后只提交题目要求的 JSON 对象 |

Solver 和 Program 复用教师 rollout 的中英文 `lima_rollout_prompt`，无需单独设置
`LIMA_ROLLOUT_PROMPTS`。Solver 的裁判能看到最终回复、实际工具轨迹及初始和最终状态，
按原权重计分。教师满分次数只用于选题，训练时每条新轨迹独立评分。

### Program 的终局奖励

每道 Program 题需要可信的 `verifier_code` 和 `ground_truth_answer`。环境子进程收到
正式提交的最终回复后调用 OmniaBench 的 `evaluate_verifier`。只传入该条回复，沿用原生
答案提取和计分逻辑。即使题目带有 rubrics，也不会调用大模型裁判或用户模拟器。
标准答案和评分代码不进入模型提示词。预检在环境子进程中用标准答案自测，确认可得满分。

| 情况 | 处理 |
| --- | --- |
| 最终回复能提取候选答案 | 直接使用 Verifier 的分数，范围为 0 到 1，保留部分分 |
| 最终回复提取不到答案 | 记 0 分，不查找历史消息、工具参数或环境返回 |
| 已有采样后生成超时、步数或 token 预算耗尽，且无最终提交 | 记 0 分，保留截断原因 |
| Verifier 抛出异常、结果缺失或无效 | 报错停止当前批次，避免把评分故障当作模型失败 |

审计协议为 `program_final_answer_v1`。未提交和无法解析在 `grade` 中分别记录为
`no_final_submission` 和 `no_candidate_answer_json_extracted`。首次生成就超时时没有可训练的
采样 token，仍会报错。环境进程、工具通信和 Verifier 故障也会报错。

### 单独训练和四类混训

Solver 教师采样的最终汇总生成后，从 LIMA 根目录执行以下命令生成单独的题集。
默认保留 7 次采样中满分 1 至 4 次的题目。

```bash
python -B -X utf8 src/select/select_rl_by_difficulty.py --domain solver --train-dir data/rl/solver
```

单独训练时将 `TRAIN_FILE` 指向 `data/rl/solver/train.json` 或 `data/rl/program/train.json`
的绝对路径，设置独立的 `EXPERIMENT_NAME`，使用 `verl_omniarl/run_qwen3_8b_mixed.sh`。
单独训练 Program 且未启用其他领域的验证时，无需裁判和用户服务。Solver 只需裁判服务。
默认 batch 为 64，大于现有 Program 的 9 题和 Solver 全库的 60 题。按长度过滤后的可用题数和 GPU 并行度设置
`TRAIN_BATCH_SIZE` 和 `PPO_MINI_BATCH_SIZE`，前者不能超过可用题数且必须能被后者整除。

四类混训可在教师采样汇总完成后从 LIMA 根目录执行以下命令。示例排除环境存在已知异常的
Program 题 `2000019`，请使用新的输出目录。

```bash
python -B -X utf8 src/select/select_rl_by_difficulty.py \
  --domain dag_s --domain route1 --domain solver --domain program \
  --exclude-global-id 2000019 --split-dir data/rl/omni_mixed/four_domains
```

按下文的混合数据准备步骤将 `conversation.json` 和 `non_conversation.json` 合并为训练文件。
仅 Route1 需要准备用户首句。使用新的训练文件和实验名，原 RL2 入口仍只接受固定的 226 题。

## 运行环境

本机的新仓库是 `LIMA/verl_omniarl/`。原有 `LIMA/verl/`、EnvFactory 复现代码及
`setup_rl_env_h200_236.sh` 保留原样。共享 `gyz_rl` 的依赖，但新入口通过 `PYTHONPATH`
显式选择本仓库，不重新绑定旧环境的 editable 安装。入口会检查实际加载的 `verl.__file__`。

源码随 `EriccirEgyz/LIMA` 仓库一起维护和发布，`verl_omniarl/` 按普通源码目录纳入，
不是 Git submodule。提交和推送请从 `LIMA` 根目录执行。当前开发目录保留的嵌套 `.git`
仅用于本地上游版本对照，不纳入 LIMA 提交，也不影响从 GitHub 克隆后的运行。
上游许可证与 `Notice.txt` 保留在 `verl_omniarl/` 根目录。

## 代码和数据

| 文件 | 职责 |
| --- | --- |
| `tasks.py`, `dataset.py` | 每个完整任务对应一条输入；按该题工具表计算 prompt 长度 |
| `env.py`, `env_worker.py` | 复用原生环境；每条 rollout 使用独立进程、随机种子和临时文件目录 |
| `agent_loop.py` | 经 verl 的当前 SGLang 权重生成；顺序执行工具；保留采样 token 和 loss mask |
| `reward.py` | 按领域返回 Verifier 分数或加权 Rubric 分数，记录评分结果和失败原因 |
| `user_simulator.py`, `prepare_dialogue.py` | 原生用户提示和 STOP 协议；缓存首轮请求，异步生成后续用户回复 |
| `configs/` | 原生 verl 配置扩展；默认只做两次更新的验收任务 |
| `prepare_data.py`, `preflight.py` | 数据版本记录及不调用模型 API 的检查 |
| `check_ray.py`, `tests/` | 工作进程源码选择和离线回归检查 |
| `summarize.py` | 汇总轨迹评分、终止原因及完整 GRPO 组的 reward 差异 |

当前运行时依赖同级 `LIMA/OmniaBench/evaluation/runtime`。
独立部署时用 `OMNIABENCH_EVALUATION_ROOT=/path/to/OmniaBench/evaluation` 指定位置。
已核验的依赖版本和原生运行时文件哈希见 `environment.json`；运行时本身不复制到本模块。

DAG-S 任务来自 `scuuy666/OmniaBench` 数据集提交
`394fa1b5dab8c825ccc8d3f35e493437664425e5` 的 `routes/route4.json`。
原始字节 SHA-256 为 `287fd4b3bedeefbff6c06853323d70684549789f509bfe64ec70ed6ba64ffeee`。
任务文件保存在 `LIMA/OmniaBench/evaluation/data/routes/route4.json`；
RL 输入及来源清单保存在 `LIMA/data/rl/dag_s/{train.json,manifest.json}`。
200 题全部保留，未根据教师成功率筛选，也没有使用教师答案作为 rollout 历史。

## Reward 与交互约定

- RL 裁判协议 `rubric_decisions_v2` 每次请求评判一条轨迹，所有评分项都放在同一个 `items` 数组中。
  每项只需 `tag`、布尔值 `passed` 和非空字符串 `reason`。例如一个只有 G1 的任务
  可以返回 `{"items":[{"tag":"G1","passed":false,"reason":"最终状态中缺少目标记录"}]}`。
- Python 按原始 tag 匹配，按原始顺序输出。类别和分值取自任务 rubric。通过的项得满分，
  未通过的项得 0 分。终局 reward 为 `round(earned_score / total_score, 4)`，另统计全项通过率。
  即使裁判额外输出错误的类别、分值或汇总，程序也只使用它的逐项判断和理由。
  审计保留原始响应、协议名 `judge_protocol` 和成功时的完整分数，兼容旧字段 `summary` 为空字符串。
  相同的逐项判断会产生相同的奖励。提示和重试条件会影响实际采纳的判断，跨协议比较请记录版本。
- 首次全部有效时，每个训练步的裁判请求数为本批非 Program 题数乘以 `rollout.n`。
  默认混合实验每步 64 × 8 = 512 次，40 步共 20,480 次，不含用户模拟、预检、短测及评测。
- 裁判获得任务、初始/最终状态和实际交互证据；policy 的输入不包含 rubrics、源码及隐藏状态。
- 使用原生系统提示、工具 schema 修补、工具参数处理及纯文本终止语义；
  工具名限制在该题公布的工具表内。模型一次输出多个调用时，按输出顺序执行。
- 工具业务错误返回给 policy。无效模型格式、步数和 token 预算耗尽时，Rubric 任务保留实际部分进度并评分。
  不额外加入格式/长度惩罚，KL 使用 actor loss。
- 每条轨迹累计最多 20 次工具执行错误，成功调用不清零：`invalid_action` 表示调用未公布的工具，
  或原生环境判定该动作为无效；`tool_exception` 表示原生环境捕获了执行异常
  （如缺少必填参数、工具执行中抛异常）。同一调用同时带 `error_type` 和 `tool_exception`
  标志也只计一次；该标志本身不能判定异常责任。
  普通 `success=false` 业务返回、合法重复调用、仅有 `dropped_arguments` 不计入。
  前 19 次错误照常反馈给 policy；第 20 次保留错误返回和最终状态，以 `MAX_TOOL_ERRORS`
  截断当前轨迹，同批尚未执行的调用立即停止。Rubric 任务仍按实际进度评分，Program 未提交记 0 分。
  格式解析失败仍以 `MODEL_OUTPUT_ERROR` 立即结束，不使用该工具错误预算。
- 环境进程异常、超时，或裁判重试预算耗尽，会明确报错并停止当前训练批次，
  不生成伪造的零分，也不偷偷丢弃同题组中的部分采样。
- 每个原始 tag 必须恰好出现一次。缺项、重复、未知 tag、非布尔 `passed`、缺失或空白理由
  都会触发重试。程序不会从分值推断裁判的通过判断。
- `v2` 的首次提示和计分规则与 `v1` 相同。解析或逐项校验失败时，下一次请求会在原始提示和证据后
  附上最近一次格式错误、所需项数及原始 tag 清单，要求重新输出完整结果。反馈不含裁判原文，
  不提示哪些项应该通过，也不累积多轮反馈。临时网络或 HTTP 故障会原样重发当前请求。
  `judge_meta.prompt_sha256` 标识首次提示，`attempt_logs` 中每次请求分别记录实际的 `prompt_sha256`
  和本次附加的 `validation_feedback`（首次为空），方便区分请求内容与本次返回的 `validation_error`。
- 无法解析的响应、无效判定与临时 API 故障共用 `attempts` 预算。每条轨迹的终局评分默认最多
  16 次请求（含首次），单次最多 180 秒，请求与退避等待合计最多 2400 秒（40 分钟）。
  总时限不足时，单次请求只使用剩余时间，可能在第 16 次之前结束。
  不可重试的 HTTP 错误立即报错。响应和校验结果写入审计。
- 使用原生 judge 请求参数构造方法和 `temperature=0`，显式指定裁判模型与服务。
  裁判服务的真实行为及评分一致性仍需在付费验收阶段校准。
- 一条任务的多条采样具有相同初始业务状态；每条采样的内存、进程、文件副本独立。
  正常结束和异常退出均清理本次会话资源。

## 先做离线检查

下列命令从 `LIMA/verl_omniarl` 执行。默认复用
`/data/home/chengyushen/envs/gyz_rl`；其他机器可设置 `RL_ENV_PREFIX`。

```bash
bash OmniaRL/verify.sh
```

测试使用真实 Qwen3 tokenizer、原生测试环境，以及 verl 的 reward tensor / GRPO 接口，
模型生成和裁判响应使用可控替身。它们不加载模型权重、不调用付费 API，不执行优化器更新。
可用 `OMNIARL_TEST_MODEL=/path/to/checkpoint` 指定 tokenizer。
可用 `OMNIARL_TEST_DATA=/path/to/train.json` 指定真实环境回归的数据文件，默认读取本工作区的 DAG-S 数据；
设置 `OMNIARL_CACHE_ROOT=/tmp/omniarl-toolerr-tests` 可将离线测试临时文件放入独立位置。

全任务环境和长度检查：

```bash
/data/home/chengyushen/envs/gyz_rl/bin/python -B -m OmniaRL.preflight \
  --tasks ../data/rl/dag_s/train.json \
  --model /path/to/selected/checkpoint \
  --reset-limit -1 \
  --runtime-root /data/home/chengyushen/.cache/rl-h200-236/omniarl/preflight \
  --report ../logs/dag_s_rl/preflight.json
```

本机已使用 `dag_s64_spbench63_sft_32k/checkpoint-26` 的 tokenizer 完成上述 CPU 检查，
这不等于已选择它进行正式 RL 训练。200 题的原生环境初始化及终止均通过，prompt
长度范围为 3,551–9,551 tokens。验收文件位于 `LIMA/logs/dag_s_rl/`。

`check_ray.py` 可另行启动并关闭本次独立的 0 GPU Ray 集群，确认实际工作进程也加载新源码。
该检查需要宿主机允许本地进程通信；不要用沙箱内的服务启动失败判断代码不可用。

## 两次真实更新的验收入口

以下参数需由实验负责人明确选择。当前没有执行真实模型 rollout、付费评分或参数更新。

```bash
export MODEL_PATH=/path/to/selected/sft-checkpoint
export CUDA_VISIBLE_DEVICES=0
export NGPUS_PER_NODE=1
export OMNIARL_JUDGE_MODEL=your-fixed-judge-model
export OMNIARL_JUDGE_BASE_URL=https://your-provider.example/v1
# 在当前 shell 设置 OMNIARL_JUDGE_API_KEY；不要写入配置文件或提交到 Git。
bash OmniaRL/run_dag_s.sh
```

默认是 4 个任务 × 每题 8 条采样、2 次训练更新、学习率 `1e-6`、KL 系数 `0.001`。
这是小规模验收配置，尚未针对本机 GPU 和长轨迹做显存/吞吐调优。
上下文预算为 16,384 prompt + 24,576 response = 40,960，response 包含工具观察；
每题最多 200 个环境步骤、累计 20 次工具执行错误。默认不再单独限制单次生成长度、单条工具返回长度或
assistant 轮数；每次生成最多使用剩余总 token 预算，工具返回完整保留。
如果完整工具观察无法在总 response 预算内放入并继续生成，任务以
`MAX_RESPONSE_TOKENS` 结束，按已执行动作的实际状态评分，不向模型注入部分观察。

`omniarl.max_env_steps=200` 与 OmniaBench 原生 FC 的步骤预算一致：每个完成的工具调用
（包括未知工具、执行异常）计 1 步，提交给环境的文本动作（如 Solver 的最终方案）也计 1 步。
同一条模型回复包含 N 个工具调用时逐个执行、逐个计步；例如已执行 199 步后收到 3 个调用，
只执行第 1 个。初始化、读取快照和清理不计步。达到上限且环境尚未结束时，以
`MAX_ENV_STEPS` 截断，仍按已有状态正常评分；最后一个允许的步骤若使环境正常结束，保留正常结束状态。
轨迹审计与 reward 指标新增 `env_steps`；`tool_calls` 仍单独统计工具调用次数，
`assistant_turns` 和 `num_turns` 不是此预算的计数单位。格式错误仍在提交环境前直接结束轨迹，不增加环境步骤。
对话模式下，每次助手文本及其用户回复共同构成一次环境步骤；初始化首轮用户请求不计步。

旧参数 `omniarl.max_tool_calls` 已替换为 `omniarl.max_env_steps`；自定义启动命令或配置需要同步改名。
新参数必须是正整数，不接受 `null`；旧参数会报错，避免误以为仍按工具调用计数。

`omniarl.max_new_tokens_per_turn`、`omniarl.max_tool_response_tokens` 和
`omniarl.max_assistant_turns` 默认均为 `null`，也可显式设置正整数启用额外限制；
`0`、负数和其他非整数值会报错。例如，在命令行追加
`omniarl.max_new_tokens_per_turn=10000` 可选择与当前独立 OmniaBench FC 相同的
单次生成上限，但这不代表整个训练和评测协议已经对齐。
显式单轮限制耗尽且模型未输出 EOS 时，整条任务以 `MAX_TURN_TOKENS` 结束；
显式工具返回限制只保留前指定数量的内容 tokens，并附截断提示。
`omniarl.max_tool_errors` 默认为 `20`，可设正整数调整；设为 `null` 关闭工具错误次数上限。
这不关闭格式检查、200 个环境步骤上限或总 token 预算。非法值同样在环境启动前报错。

通过命令行覆盖配置，例如 `data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=8`。
增加 `trainer.total_training_steps` 时需保证 `trainer.total_epochs` 足够提供相应批次。
真实验收应检查：有效组内 reward 差异、actor 参数变化、SGLang 使用更新后的权重、
checkpoint 保存/恢复及截断比例。

`free_cache_engine=true` 保持开启，保证此版本的异步 rollout 权重同步。
Ray 使用独立 local 集群和短缓存根目录，脚本不调用全局 `ray stop`。

默认日志为 `LIMA/logs/dag_s_rl/<run>/`。checkpoint 继承 verl 的默认布局：
`LIMA/verl_omniarl/checkpoints/<project_name>/<experiment_name>/global_step_<step>/`。
项目名默认为 `OmniaRL`；公共入口的实验名为 `dag_s_smoke`，Qwen3-8B 脚本默认为
`qwen3_8b_dag_s_grpo_toolerr20`，可用 `EXPERIMENT_NAME` 修改。checkpoint 目录不带启动时间戳，
同一实验名配合默认 `trainer.resume_mode=auto` 查找已有 checkpoint；独立实验使用不同实验名。
如需自定义目录，直接传入 `trainer.default_local_dir=/path/to/checkpoints`。
原先位于 `results/dag_s_rl/` 下的 checkpoint 保留原位，不会自动迁移到新目录。
每条评分轨迹保存到日志目录的 `trajectories/`：

```bash
python -B -m OmniaRL.summarize /path/to/run/trajectories --group-size 8
```

该版本的 verl 要求构造 validation Dataset，配置暂用训练文件满足初始化，
并明确关闭验证。若开启验证，需要另行提供经 SFT 历史和任务/环境来源审查的独立数据。
使用 route4 训练后的 route4 分数只能作为训练内诊断，不作为未见任务泛化成绩。

## 环境步骤、工具错误上限与已有 checkpoint

工具错误上限现已集成到本工作区。Qwen3-8B 脚本默认使用
`qwen3_8b_dag_s_grpo_toolerr20`，checkpoint 写入
`LIMA/verl_omniarl/checkpoints/OmniaRL/qwen3_8b_dag_s_grpo_toolerr20/`。
默认 `trainer.resume_mode=auto` 在该实验目录内查找 checkpoint；原实验目录及 checkpoint 保留。

如需从旧 checkpoint 接着训练，可在启动命令末尾追加
`trainer.resume_mode=resume_path trainer.resume_from_path=/absolute/path/to/global_step_N`
和 `trainer.del_local_ckpt_after_load=false`，并保留新版独立输出目录。
checkpoint 格式不变，恢复后的新 rollout 使用当前配置，默认启用 200 个环境步骤和 20 次错误上限；
若要沿用此前不设工具错误上限的规则，
显式追加 `omniarl.max_tool_errors=null`。需要沿用旧实验输出目录时，可用 `EXPERIMENT_NAME` 指定旧名。

此前独立工作区 `LIMA_tool_error_limit` 仍保留，其中 `verl_omniarl/OmniaRL/` 下的
`SOURCE_BASELINE.json`、`SOURCE_BASELINE.patch` 保存旧版来源；日常运行可以直接使用本目录的启动脚本。

## Qwen3-8B 启动脚本与训练/验证数据

`verl_omniarl/run_qwen3_8b.sh` 按旧 EnvFactory 启动脚本的结构集中列出参数，
再调用上面的公共入口选择新源码和 `gyz_rl`。旧 `LIMA/verl/run_qwen3_8b.sh` 保留原样。

| 参数 | Qwen3-8B 脚本默认值 |
| --- | --- |
| 算法 / 学习率 / KL loss 系数 | GRPO / `1e-6` / `0.001` |
| 任务 batch / PPO mini-batch / 每题采样数 | `64` / `16` / `8` |
| 训练采样温度 / rollout TP | `0.7` / `1` |
| prompt / 总 response 预算 | `16384` / `24576` |
| 环境步骤上限 | `200`；每个工具调用或提交给环境的文本动作各计 1 步 |
| 累计工具执行错误上限 | `20`；成功不清零，第 20 次结束当前轨迹 |
| 单轮生成 / 单条工具返回 / assistant 轮数额外上限 | 均为 `null`，默认关闭 |
| AgentLoop worker 数 / 每 worker 的 episode 并发上限 | `8` / `null`，默认不额外限流 |
| SGLang 显存比例 / actor 参数和优化器 offload | `0.7` / 开启 |
| epochs / 总步数 / 保存间隔 | `10` / 按 epochs 计算 / 每 `1` 步 |
| 验证 | 未指定 `VAL_FILE` 时关闭 |

`omniarl.envs_per_worker` 为可选资源限制：缺省或 `null` 时沿用 verl 的轨迹调度，
正整数才限制每个 worker 同时执行的完整 episode 数；其余轨迹排队。
例如 8 个 worker 配合 `omniarl.envs_per_worker=4`，最多同时执行 32 条 episode。
需要时通过命令行显式启用，可先查看配置：

```bash
bash run_qwen3_8b.sh omniarl.envs_per_worker=4 --cfg job --resolve
```

这些是待做 GPU 验收的起始参数。完整 DAG-S 轨迹需要容纳多次工具调用，
因此没有照搬旧脚本的 response `8192`；旧 batch `256` 大于目前的200题，
会使 `drop_last=True` 的训练 loader 为空。当前200题、batch64时每 epoch 有3个完整批次，
10 epochs 为30次训练迭代；每个 epoch 的8条尾批样本会被丢弃，开启 shuffle 后每轮重排。
该脚本显式覆盖公共 YAML 的“两步验收”上限，按完整 epochs 配置运行。

从 `LIMA/verl_omniarl` 执行，先只检查配置（不需要模型、裁判凭证或 GPU）：

```bash
bash run_qwen3_8b.sh --cfg job --resolve
```

实际运行前设置 `MODEL_PATH`、`CUDA_VISIBLE_DEVICES` 及上述三个 `OMNIARL_JUDGE_*` 环境变量。
GPU 数默认按 `CUDA_VISIBLE_DEVICES` 推导；也可显式设 `NGPUS_PER_NODE`。
初次真实验收仍建议先运行两步：

```bash
bash run_qwen3_8b.sh \
  data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  trainer.total_training_steps=2 trainer.save_freq=1
```

验收后使用 `bash run_qwen3_8b.sh` 运行脚本配置的训练周期。
也可在脚本顶部调整参数，或用最后面的 Hydra 参数覆盖。

当前数据配置如下：

- **训练**：`LIMA/data/rl/dag_s/train.json`，包含200道完整任务、166个 env_id。
  每次在线生成新轨迹并计算 rubric reward，输入不是教师轨迹的单步切片。
- **验证**：尚未划出独立验证集。未指定 `VAL_FILE` 时，`val_files` 仅以训练文件占位，
  `val_before_train=false`、`test_freq=-1`，不会实际执行验证。
- **启用验证**：先准备任务不重叠的两份完整任务 JSON，再同时指定 `TRAIN_FILE` 和 `VAL_FILE`。
  设置后默认训练前验证一次、每5步验证一次，每题生成1条轨迹、温度0，按同一 rubric 评分。
  不要只指定 `VAL_FILE`，却继续使用包含所有200题的训练文件。

```bash
TRAIN_FILE=/path/to/train_split.json VAL_FILE=/path/to/val_split.json \
  bash run_qwen3_8b.sh
```

如需衡量未见环境泛化，划分时按环境分组，必要时结合环境源码/任务来源检查近重复；
还需对照选定初始模型的 SFT 数据。仅从 RL 训练中留出，不能证明该任务或环境在 SFT 中未见。
本次没有自动划分或修改任何任务数据，脚本也不自动完成数据重叠和 SFT 泄漏审查。

## 上游差异

EnvFactory 的工具、管理器和 trace/state reward 未加入这个新仓库。
适配代码位于 `OmniaRL/`。上游代码目前只有一处通用改动：
`verl/workers/rollout/sglang_rollout/async_sglang_server.py` 的生成接口尊重调用方的
`max_new_tokens`，同时受模型上下文和全局 response 上限约束，并避免修改传入的参数字典。
原版会覆盖该参数，无法可靠执行单轮和剩余轨迹预算。该接口已有无 GPU 的回归测试。

无需在共享环境中执行 `pip install -e .`。入口的源码路径检查及 Ray 检查用于防止两个
同名 verl 版本混用；已安装的依赖版本保持不变。

## 完整对话与混合 RL

新入口为 `bash run_qwen3_8b_mixed.sh`，使用 `configs/mixed_grpo.yaml`。
一次 rollout 覆盖完整任务，直到助手提交最终回复、模拟用户发出 `###STOP###` 或预算耗尽。
随后按所属领域计算终局奖励。
STOP 只表示停止交互，不表示任务成功；部分完成仍可获得部分分数。
旧 `run_qwen3_8b.sh` 和 `dag_s_grpo.yaml` 保持原有行为。

### 数据准备

输入必须是包含环境代码及类名、工具表、初始状态和任务目标的完整 OmniaBench 任务 JSON 数组。
Program 需要评分代码和标准答案，其他任务需要 rubrics。仅有任务索引或教师轨迹不能直接使用。用
[`mix_rl_by_task.py --split-dir`](../../src/select/README.md#rl-按完整任务混合)
在生成首句前确定两类任务的题数。默认题集保留 Route4 的 200 题，从 Route1 的 354 题中
按 seed 42 无放回抽取 67 题。两条路线均用于训练，独立评测应排除这两条路线。

准备阶段用原生用户提示、persona 和难度规则生成每题首轮请求，保存为
`initial_user_message`，并保存用户侧的私有初始上下文和哈希。这使同题 GRPO 采样拥有
相同的公开输入。其后的用户回复由每条 rollout 独立、在线生成；不会预生成整段对话，
也不会把教师答案放入 actor 的历史。actor 不读取隐藏任务目标、persona、rubrics 或源码。

从 `LIMA/verl_omniarl` 执行下列准备命令。缺少缓存的首句会调用用户模型 API。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMNIARL_USER_MODEL=your-fixed-user-model
export OMNIARL_USER_BASE_URL=https://your-provider.example/v1
# 在 shell 中设置 OMNIARL_USER_API_KEY，不写入文件。
pool=../data/rl/omni_mixed/dag_s200_route1_67_seed42
/data/home/chengyushen/envs/gyz_rl/bin/python -B -m OmniaRL.prepare_dialogue \
  --input "$pool/conversation.json" \
  --non-conversation-input "$pool/non_conversation.json" \
  --output-dir "$pool"
```

每题成功的首轮请求立即写入 `initial_users.json`，中断后可复用；任务、模型或原生提示发生
变化会拒绝旧缓存。已有 `train.json` 不会被覆盖。最终输出 `train.json` 和含来源哈希的
`manifest.json`；默认保留所有合法输入，不按教师成功率筛题，`--limit` 才会显式限量。
两类输入的 global_id 必须不重复。可用 `--initial-users` 提供事先生成的首轮回复映射
（JSON 对象，键为字符串 global_id，值为原始回复），从而跳过这些题的准备 API 调用。
`--difficulty` 接受原生难度配置；未设置时不额外启用原子难度项。
准备和训练使用相同的用户模型，换模型需要重新准备数据。

### 预算、reward 和异常

| 项目 | 混合入口的初始选择 |
| --- | --- |
| 单次助手生成 | 最多 8,192 tokens，包含 thinking 和工具调用，不含用户/工具回复 |
| 整条 rollout response | 最多 24,576 tokens，合计助手生成、已注入的用户回复、工具返回及模板边界 |
| 初始 prompt | 最多 16,384 tokens；初始用户请求包含在此处 |
| 环境步骤 | 200；每个工具调用或助手对用户的一次文本动作计 1 步 |
| 用户 API | 温度 0，关闭 thinking；不额外指定 max_tokens，沿用原生默认 |
| 用户重试 | 首轮准备和后续每条回复各自最多 16 次请求（含首次），单次最多 180 秒，请求与退避合计最多 2400 秒，每 worker 并发 2 |
| 终局 reward | Program 用 Verifier，其余用原 rubric 的加权通过率，不加格式、长度或对话轮数 bonus |

用户 API 在 rollout worker 中异步执行，工具环境仍是每条轨迹独立的进程；用户等待不占用
工具 RPC 的 60 秒超时预算。原生用户提示与回复解析保持一致，`###STOP###` 仍由原生
conversation 环境判断。用户只接收助手的公开文本，不接收 thinking、工具返回或隐藏状态，
与原生模拟器的信息边界一致。

**格式和工具错误沿用既有 DAG-S 实现**：第一次格式解析失败立即结束该轨迹并评分；
工具错误累计 20 次才截断，成功不清零；普通业务 `success=false` 不计工具执行错误。
因此尚未采用原生 agent 的格式纠错重试路径。8K 耗尽且无 EOS 时，不执行不完整动作，
以 `MAX_TURN_TOKENS` 截断；完整的用户或工具观察无法容纳时，以 `MAX_RESPONSE_TOKENS`
截断，审计保留观察全文，不给 actor 塞入半条观察。Rubric 任务按实际进度评分，Program 未提交记 0 分。

准备阶段生成首轮用户请求和训练时生成后续回复，都按每条回复独立计算上述预算。
获得并发名额后开始计时。空回复、截断回复和临时 API 故障共用请求次数，成功即返回。
用户模拟器与裁判采用相同的指数退避，等待基准为 5、10、20、40、60 秒，之后保持 60 秒，
每次乘以 0.8 到 1.0 的随机系数。若服务端提供有效的 `Retry-After`（秒数或 HTTP 日期），
等待时间至少满足该要求。若剩余时间不足以等待后再试，或遇到不可重试的 HTTP 错误，
立即报错。训练中用户模拟、工具基础设施或裁判最终失败会使当前批次明确报错，
不伪造用户回复、不变成零分、不丢弃个别组内样本。

只对 actor 实际采样的 tokens 设置 loss mask=1；用户和工具观察及新一轮模板前缀均为 0。
历史 assistant tokens 原样保留，不重新编码。除 Program 外均使用 `rubric_decisions_v2`。
对话评分提供完整公开对话（含首轮用户）、实际步骤与状态变化，避免旧摘要的观察截断丢掉用户约束。
非对话评分证据格式保持原样。

### 混合、启动和审计

单轮与多轮在 `train.json` 中的题数决定整体配比。与 DAG-S 一样，verl 在
`data.shuffle=true` 时使用 PyTorch `RandomSampler`，每个 epoch 对整个题集重新打乱，
无放回地取完整批次。各批的两类题数会浮动。每题仍生成 8 条完整轨迹，reward 权重不变。
选题 seed 只决定入选的题目。训练打乱顺序可通过 `data.seed` 指定。

训练加载器保留 `drop_last=True`。当 267 题都通过 prompt 长度检查，batch 为 64 时，
每轮取 4 批共 256 题，丢弃当轮末尾的 11 题。默认 10 个 epoch 共 40 步。
实际可用题数、批次数和尾部题数以启动检查输出为准。若可用题数不足一批，启动检查会报错。

续训沿用 verl 的 `StatefulDataLoader`。本机离线测试中，第一轮中途恢复后的批次顺序一致。
后续轮次中途恢复时，加载器能恢复已完成的批次数，但原生采样器没有保存跨轮的随机数状态，
剩余题目可能与中断前已使用的题目重叠。请勿沿用旧配额采样器的断点。更换题集或采样方式时，
同步更新 `TRAIN_FILE` 和 `EXPERIMENT_NAME`，避免自动续训其他实验。

混合脚本默认从 3:1 SFT 的 `checkpoint-11` 开始，实验名为
`qwen3_8b_dag_s95_spbench32_sft_32k_rl_mixed_3to1`，日志写入 `logs/omni_mixed_rl/`。
实际运行前核对 `MODEL_PATH` 和 `CUDA_VISIBLE_DEVICES`。训练或启用的验证集含 Rubric 任务时，
设置三个 `OMNIARL_JUDGE_*` 环境变量。
包含 Route1 时还需设置三个 `OMNIARL_USER_*` 环境变量。可用独立实验名做两步验收。

```bash
EXPERIMENT_NAME=omni_mixed_3to1_smoke bash run_qwen3_8b_mixed.sh \
  data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  trainer.total_training_steps=2 trainer.save_freq=1
```

可沿用 `preflight` 对混合文件做纯 CPU 检查：它用固定 STOP 测试环境终止，不调用用户 API。
离线测试覆盖多次用户插话、真实 tokenizer/loss mask、工具状态、部分 reward、异常清理、
无放回打乱、丢尾及 StatefulDataLoader 恢复。真实服务的用户行为、judge 一致性、长对话截断率和 GPU
吞吐仍需另行验收。

轨迹新增 `interaction_mode`、`user_turns`（含初始请求与终局 STOP）、`user_tokens`、
`tool_tokens`，以及用户模型的 API 调用数/总 token 数/耗时。`user_tokens` 仅统计实际注入
actor response 的部分（含模板边界）；终局 STOP 只保留在审计，无下一轮生成时不注入。
`user_api_tokens` 则统计在线用户服务的全部请求/响应消耗，首轮准备消耗不在此统计内。
`summarize` 同时输出总体、按交互模式（`by_interaction_mode`）和按领域（`by_domain`）
的 reward、终止原因、token 用量及组内差异。`mean_reward` 覆盖全部已评分轨迹。
`mean_rubric` 和 `mean_verifier` 分别只统计相应的任务。可用 `by_domain.program` 查看
Program 的平均分、未提交数、解析失败数和 Verifier 异常数。训练阶段统一用 `score` 作为奖励。
`rubric_score` 和 `verifier_score` 在不适用的轨迹中填 0 以对齐混合批次的字段，
统计时需按 `is_program` 区分。
用户 API 失败发生在评分前，会抛错而没有 scored 审计，不能将此汇总当作完整基础设施错误率。
