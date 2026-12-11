# OmniaRL: DAG-S + rubric reward

本模块基于官方 verl 提交 `d62da4950573d7a4b7ef2362337952e7ab59e78d`（0.6.1），
使用 SGLang、FSDP2 和 GRPO 训练完整的 OmniaBench DAG-S 工具任务。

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
| `reward.py` | 复用原生 rubric 提示与校验，限并发、限重试，输出终局分数 |
| `configs/` | 原生 verl 配置扩展；默认只做两次更新的验收任务 |
| `prepare_data.py`, `preflight.py` | 数据版本记录及不调用模型 API 的检查 |
| `check_ray.py`, `tests/` | 工作进程源码选择和离线回归检查 |
| `summarize.py` | 汇总轨迹评分、终止原因及完整 GRPO 组的 reward 差异 |

当前运行时依赖同级 `LIMA/OmniaBench/evaluation/runtime`。
独立部署时用 `OMNIABENCH_EVALUATION_ROOT=/path/to/OmniaBench/evaluation` 指定位置。
已核验的依赖版本和原生运行时文件哈希见 `environment.json`；运行时本身不复制到本模块。

任务来自 `scuuy666/OmniaBench` 数据集提交
`394fa1b5dab8c825ccc8d3f35e493437664425e5` 的 `routes/route4.json`。
原始字节 SHA-256 为 `287fd4b3bedeefbff6c06853323d70684549789f509bfe64ec70ed6ba64ffeee`。
任务文件保存在 `LIMA/OmniaBench/evaluation/data/routes/route4.json`；
RL 输入及来源清单保存在 `LIMA/data/rl/dag_s/{train.json,manifest.json}`。
200 题全部保留，未根据教师成功率筛选，也没有使用教师答案作为 rollout 历史。

## Reward 与交互约定

- 每个 rubric 项按原分值二元判定，终局 reward 为 `earned_score / total_score`。
  算术由程序重新计算，沿用原生评分器的小数精度；全项通过率单独统计。
- 裁判获得任务、初始/最终状态和实际交互证据；policy 的输入不包含 rubrics、源码及隐藏状态。
- 使用原生系统提示、工具 schema 修补、工具参数处理及纯文本终止语义；
  工具名限制在该题公布的工具表内。模型一次输出多个调用时，按输出顺序执行。
- 工具业务错误返回给 policy；无效模型格式、步数和 token 预算耗尽保留实际部分进度并评分。
  不额外加入格式/长度惩罚，KL 使用 actor loss。
- 每条轨迹累计最多 20 次工具执行错误，成功调用不清零：`invalid_action` 表示调用未公布的工具，
  或原生环境判定该动作为无效；`tool_exception` 表示原生环境捕获了执行异常
  （如缺少必填参数、工具执行中抛异常）。同一调用同时带 `error_type` 和 `tool_exception`
  标志也只计一次；该标志本身不能判定异常责任。
  普通 `success=false` 业务返回、合法重复调用、仅有 `dropped_arguments` 不计入。
  前 19 次错误照常反馈给 policy；第 20 次保留错误返回和最终状态，以 `MAX_TOOL_ERRORS`
  截断当前轨迹，同批尚未执行的调用立即停止。仍按 rubric 评估实际进度，不强制零分或额外扣分。
  格式解析失败仍以 `MODEL_OUTPUT_ERROR` 立即结束，不使用该工具错误预算。
- 环境进程异常、超时，或裁判重试预算耗尽，会明确报错并停止当前训练批次，
  不生成伪造的零分，也不偷偷丢弃同题组中的部分采样。
- 裁判逐项 `points` 必须匹配原 rubric，缺失 `earned_score` 或分数冲突视为无效，不自动修补。
  无效 JSON/逐项评分与临时 API 故障共用 `attempts` 预算，默认最多 16 次请求（含首次）；
  单次请求上限 120 秒，请求与退避等待合计最多 1200 秒，可能在第 16 次之前结束。
  不可重试的 HTTP 错误立即报错；每次请求保留原提示与证据，响应和校验结果写入审计。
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
（包括未知工具、执行异常）计 1 步，提交给环境的文本动作（当前 DAG-S 的最终回复）也计 1 步。
同一条模型回复包含 N 个工具调用时逐个执行、逐个计步；例如已执行 199 步后收到 3 个调用，
只执行第 1 个。初始化、读取快照和清理不计步。达到上限且环境尚未结束时，以
`MAX_ENV_STEPS` 截断，仍按已有状态正常评分；最后一个允许的步骤若使环境正常结束，保留正常结束状态。
轨迹审计与 reward 指标新增 `env_steps`；`tool_calls` 仍单独统计工具调用次数，
`assistant_turns` 和 `num_turns` 不是此预算的计数单位。格式错误仍在提交环境前直接结束轨迹，不增加环境步骤。
本次仅对齐环境步骤预算，尚未引入多轮用户模拟。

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
| 任务 batch / PPO mini-batch / 每题采样数 | `32` / `8` / `8` |
| 训练采样温度 / rollout TP | `0.7` / `1` |
| prompt / 总 response 预算 | `16384` / `24576` |
| 环境步骤上限 | `200`；每个工具调用或提交给环境的文本动作各计 1 步 |
| 累计工具执行错误上限 | `20`；成功不清零，第 20 次结束当前轨迹 |
| 单轮生成 / 单条工具返回 / assistant 轮数额外上限 | 均为 `null`，默认关闭 |
| AgentLoop worker 数 / 每 worker 的 episode 并发上限 | `8` / `null`，默认不额外限流 |
| SGLang 显存比例 / actor 参数和优化器 offload | `0.6` / 开启 |
| epochs / 总步数 / 保存间隔 | `10` / 按 epochs 计算 / 每 `20` 步 |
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
会使 `drop_last=True` 的训练 loader 为空。当前200题、batch32时每 epoch 有6个完整批次，
10 epochs 为60次训练迭代；每个 epoch 的8条尾批样本会被丢弃，开启 shuffle 后每轮重排。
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
