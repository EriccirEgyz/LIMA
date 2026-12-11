#!/usr/bin/env bash
# Qwen3-8B | OmniaBench DAG-S | rubric reward | GRPO | SGLang | H200
# Reuse gyz_rl through OmniaRL/run_dag_s.sh; launch from any working directory.
set -euo pipefail
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIMA_DIR="$(cd "$PROJECT_DIR/.." && pwd)"

# 目前这样的设置，两卡显存占用会达到110G左右
########################### user-adjustable ###########################
# Set these in your shell or edit them here before training.
# For example: CUDA_VISIBLE_DEVICES=0,1 MODEL_PATH=/path/to/sft-checkpoint
# The initial checkpoint and available GPUs must be selected explicitly.
export MODEL_PATH="${MODEL_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
NNODES=1
NGPUS_PER_NODE="${NGPUS_PER_NODE:-}" # Empty: infer from CUDA_VISIBLE_DEVICES.
INFER_BACKEND=sglang

train_files="${TRAIN_FILE:-${OMNIARL_TRAIN_FILE:-$LIMA_DIR/data/rl/dag_s/train.json}}"
# Empty: validation disabled. A nonempty VAL_FILE enables held-out validation.
# Also set TRAIN_FILE to a disjoint training split; never validate on a subset
# while continuing to train on the original all-200-task train.json.
val_files="${VAL_FILE:-}"

# The old EnvFactory batch of 256 exceeds this 200-task pool.
# Envfactory原版是256 train batch size，推1训4
train_batch_size="${TRAIN_BATCH_SIZE:-64}"
ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-16}"
ppo_micro_batch_size_per_gpu=1
learning_rate=1e-6
kl_loss_coef=0.001
max_prompt_length=16384 # 实测DAG-S的200题最长为9551 tokens，198/200题不超过8192
max_response_length=24576 # 40960-16384 (这里可以考虑下32768-16384)
# Includes all model turns and tool observations.
max_env_steps=200 # Match OmniaBench: each tool call or text action sent to the environment counts once.
max_tool_errors=20 # Cumulative per episode; null disables only this error cap.
# Per-turn generation, tool-observation and assistant-turn caps default to null
# in the YAML. All generated tokens and observations share max_response_length.

rollout_tp=1
rollout_gpu_mem_util=0.7
rollout_n=8
rollout_temperature=0.7
actor_param_offload=True
actor_optimizer_offload=True
ref_param_offload=True
# Dynamic token batches; tune each budget after GPU acceptance.
ppo_max_token_len_per_gpu=40960 # (1x(max_prompt_length + max_response_length))
# Actor update: forward + backward.
log_prob_max_token_len_per_gpu=163840 # (4x(max_prompt_length + max_response_length))
# Forward-only old-policy and reference log probs.
agent_workers=8 # verl原有配置
judge_concurrency=2 # Per reward worker, not a global limit.

total_epochs="${TOTAL_EPOCHS:-10}"
total_training_steps="${TOTAL_TRAINING_STEPS:-null}" # null: derive from epochs.
save_freq="${SAVE_FREQ:-1}"
test_freq="${TEST_FREQ:-5}" # Only used when VAL_FILE is provided.
project_name=OmniaRL
experiment_name="${EXPERIMENT_NAME:-qwen3_8b_dag_s_grpo_toolerr20}"
# Set OMNIARL_JUDGE_MODEL, OMNIARL_JUDGE_BASE_URL, OMNIARL_JUDGE_API_KEY in
# your shell. Do not write credentials here or enable shell tracing (set -x).
########################### end user-adjustable ###########################

if [[ -z "$NGPUS_PER_NODE" ]]; then
    if [[ -n "$CUDA_VISIBLE_DEVICES" ]]; then
        IFS=',' read -r -a visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
        NGPUS_PER_NODE="${#visible_gpus[@]}"
    else
        NGPUS_PER_NODE=8 # For --cfg inspection; training rejects unset GPUs.
    fi
fi
export NGPUS_PER_NODE
export OMNIARL_TRAIN_FILE="$train_files"
export OMNIARL_RUN_NAME="${OMNIARL_RUN_NAME:-${experiment_name}_$(date -u +%Y%m%dT%H%M%SZ)}"

if [[ -n "$val_files" ]]; then
    val_before_train=True
else
    # This verl version still constructs a validation Dataset when disabled.
    val_files="$train_files"
    val_before_train=False
    test_freq=-1
fi

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

DATA=(
    "data.train_files=[\"${train_files}\"]"
    "data.val_files=[\"${val_files}\"]"
    "data.train_batch_size=${train_batch_size}"
    "data.max_prompt_length=${max_prompt_length}"
    "data.max_response_length=${max_response_length}"
    data.return_raw_chat=True
    data.filter_overlong_prompts=True
    data.truncation=error
)

MODEL=(
    "actor_rollout_ref.model.path=\"${MODEL_PATH}\""
    actor_rollout_ref.model.use_fused_kernels=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    "actor_rollout_ref.actor.optim.lr=${learning_rate}"
    # Avoid AdamW foreach temporaries during the optimizer step.
    'actor_rollout_ref.actor.optim.override_optimizer_config={foreach:false}'
    "actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}"
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu}"
    actor_rollout_ref.actor.use_dynamic_bsz=True
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}"
    actor_rollout_ref.actor.use_kl_loss=True
    "actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}"
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    "actor_rollout_ref.actor.fsdp_config.param_offload=${actor_param_offload}"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${actor_optimizer_offload}"
)

ROLLOUT=(
    "actor_rollout_ref.rollout.name=${INFER_BACKEND}"
    actor_rollout_ref.rollout.mode=async
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}"
    "actor_rollout_ref.rollout.n=${rollout_n}"
    "actor_rollout_ref.rollout.temperature=${rollout_temperature}"
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu}"
    "actor_rollout_ref.rollout.agent.num_workers=${agent_workers}"
    actor_rollout_ref.rollout.multi_turn.format=qwen3
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.val_kwargs.temperature=0
    actor_rollout_ref.rollout.val_kwargs.do_sample=False
)

REF=(
    actor_rollout_ref.ref.strategy=fsdp2
    "actor_rollout_ref.ref.fsdp_config.param_offload=${ref_param_offload}"
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu}"
)

ENVIRONMENT_AND_REWARD=(
    "omniarl.max_env_steps=${max_env_steps}"
     "omniarl.max_tool_errors=${max_tool_errors}"
    "custom_reward_function.reward_kwargs.concurrency=${judge_concurrency}"
)

TRAINER=(
    trainer.critic_warmup=0
    'trainer.logger=["console","tensorboard"]'
    "trainer.project_name=${project_name}"
    "trainer.experiment_name=${experiment_name}"
    "trainer.n_gpus_per_node=${NGPUS_PER_NODE}"
    "trainer.nnodes=${NNODES}"
    "trainer.save_freq=${save_freq}"
    "trainer.test_freq=${test_freq}"
    "trainer.val_before_train=${val_before_train}"
    "trainer.total_epochs=${total_epochs}"
    "trainer.total_training_steps=${total_training_steps}"
)

# Keep the native Dataset, AgentLoop and rubric reward extensions from the YAML.
# The common launcher sets gyz_rl, PYTHONPATH, CUDA, Ray cache and log paths.
# Command-line overrides go last, e.g. trainer.total_training_steps=2.
exec bash "$PROJECT_DIR/OmniaRL/run_dag_s.sh" \
    "${ALGORITHM[@]}" "${DATA[@]}" "${MODEL[@]}" "${ACTOR[@]}" \
    "${ROLLOUT[@]}" "${REF[@]}" "${ENVIRONMENT_AND_REWARD[@]}" \
    "${TRAINER[@]}" "$@"
