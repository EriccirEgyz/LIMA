"""Validate the selected source/configuration, then delegate training to upstream verl."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMNIARL_REPO_ROOT", str(REPO_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf


def check_source() -> str:
    import verl

    actual = Path(verl.__file__).resolve()
    expected = REPO_ROOT / "verl" / "__init__.py"
    if actual != expected:
        raise RuntimeError(f"Wrong verl source: {actual}; expected {expected}. Use OmniaRL/run_dag_s.sh")
    return str(actual)


def validate_dialogue(tasks, settings):
    conversation = [t for t in tasks if t.get("interaction_mode") == "conversation"]
    if not conversation:
        return
    from OmniaRL.user_simulator import UserSimulator

    # Constructing this client wrapper validates settings but makes no network request.
    for task in conversation:
        UserSimulator.from_task(task, dict(settings.get("user", {})))


def validate_training(config):
    from transformers import AutoConfig, AutoTokenizer

    from OmniaRL.dataset import DagSDataset
    from OmniaRL.tasks import load_tasks, task_domain

    source = check_source()
    model = config.actor_rollout_ref.model.path
    if not model or not Path(model).is_dir():
        raise ValueError("Set MODEL_PATH to the selected local SFT checkpoint")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Explicitly set CUDA_VISIBLE_DEVICES before starting training")
    if not config.actor_rollout_ref.rollout.free_cache_engine:
        raise ValueError("free_cache_engine must stay true for asynchronous rollout weight synchronization")
    validation_enabled = config.trainer.val_before_train or config.trainer.test_freq > 0
    if validation_enabled:
        if OmegaConf.to_container(config.data.train_files) == OmegaConf.to_container(config.data.val_files):
            raise ValueError("Validation cannot reuse the training task file; provide a separately audited split")
    hf_config = AutoConfig.from_pretrained(model, local_files_only=True)
    context = int(config.data.max_prompt_length) + int(config.data.max_response_length)
    if context > hf_config.max_position_embeddings:
        raise ValueError(f"Configured context {context} exceeds model context {hf_config.max_position_embeddings}")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    dataset = DagSDataset(config.data.train_files, tokenizer, config.data,
                         max_samples=int(config.data.get("train_max_samples", -1)))
    validate_dialogue(dataset.tasks, config.omniarl)
    batch = int(config.data.get("gen_batch_size") or config.data.train_batch_size)
    if batch < 1:
        raise ValueError("Task batch size must be positive")
    if len(dataset) < batch:
        raise ValueError(f"Only {len(dataset)} tasks for batch_size={batch}; drop_last would empty the loader")
    mini_batch = int(config.actor_rollout_ref.actor.ppo_mini_batch_size)
    if batch % mini_batch:
        raise ValueError("Task batch size must be divisible by ppo_mini_batch_size")
    domains = Counter(map(task_domain, dataset.tasks))
    needs_judge = any(domain != "program" for domain in domains)
    if validation_enabled:
        validation_tasks = load_tasks(config.data.val_files)
        validate_dialogue(validation_tasks, config.omniarl)
        needs_judge = needs_judge or any(task_domain(task) != "program" for task in validation_tasks)
    if needs_judge:
        missing = [key for key in ("OMNIARL_JUDGE_MODEL", "OMNIARL_JUDGE_BASE_URL", "OMNIARL_JUDGE_API_KEY")
                   if not os.environ.get(key)]
        if missing:
            raise ValueError(f"Missing explicit judge settings: {', '.join(missing)}")
    conversation = sum(t.get("interaction_mode") == "conversation" for t in dataset.tasks)
    batches, dropped = divmod(len(dataset), batch)
    print(f"Training pool: non_conversation={len(dataset) - conversation}, conversation={conversation}, "
          f"batches per epoch={batches}, tasks dropped per epoch={dropped}", flush=True)
    print(f"Training domains: {dict(domains)}", flush=True)
    print(f"OmniaRL source: {source}; {len(dataset)} tasks; context={context}; "
          f"n={config.actor_rollout_ref.rollout.n}", flush=True)


@hydra.main(config_path="configs", config_name="dag_s_grpo", version_base=None)
def main(config: DictConfig):
    validate_training(config)
    from verl.trainer.main_ppo import run_ppo

    # Upstream passes runtime_env to Ray as a plain dict without resolving it.
    # Resolve here so workers receive real values, not literal ${oc.env:...} strings.
    runtime_env = config.ray_kwargs.ray_init.get("runtime_env")
    if runtime_env is not None:
        OmegaConf.resolve(runtime_env)

    run_ppo(config)


if __name__ == "__main__":
    main()
