"""One complete Omnia task per GRPO prompt; hidden data never enters input_ids."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch.utils.data import Dataset

from OmniaRL.tasks import DATA_SOURCES, load_tasks, prompt_tokens, public_prompt, task_domain, task_fingerprint


class DagSDataset(Dataset):
    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        self.tokenizer = tokenizer
        self.config = config
        self.max_prompt_length = int(config.max_prompt_length)
        self.template_kwargs = dict(config.get("apply_chat_template_kwargs", {}))
        tasks = load_tasks(data_files)
        if max_samples > 0:
            tasks = tasks[:max_samples]
        self.tasks, self.encoded = [], []
        self.filtered_ids = []
        for task in tasks:
            ids = prompt_tokens(tokenizer, task, self.template_kwargs)
            if len(ids) > self.max_prompt_length:
                if config.get("filter_overlong_prompts", False):
                    self.filtered_ids.append(task["global_id"])
                    continue
                raise ValueError(f"Task {task['global_id']}: {len(ids)} prompt tokens > {self.max_prompt_length}")
            self.tasks.append(task)
            self.encoded.append(ids)
        if self.filtered_ids:
            print(f"OmniaRL explicitly filtered overlong task IDs: {self.filtered_ids}", flush=True)
        if not self.tasks:
            raise ValueError("No tasks remain after prompt length validation")

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, index):
        task = deepcopy(self.tasks[index])
        ids = self.encoded[index]
        pad = self.max_prompt_length - len(ids)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("Tokenizer needs a pad_token_id")
        messages, tools = public_prompt(task)
        domain = task_domain(task)
        reward = "verifier_terminal_reward" if domain == "program" else "rubric_terminal_reward"
        return {
            "input_ids": torch.tensor([pad_id] * pad + ids, dtype=torch.long),
            "attention_mask": torch.tensor([0] * pad + [1] * len(ids), dtype=torch.long),
            "position_ids": torch.tensor([0] * pad + list(range(len(ids))), dtype=torch.long),
            "raw_prompt": messages,
            "raw_prompt_ids": list(ids),
            "agent_name": "dag_s_agent",
            "data_source": DATA_SOURCES[domain],
            "reward_model": {"style": "rule", "ground_truth": reward},
            "extra_info": {"index": str(task["global_id"]), "task_sha256": task_fingerprint(task)},
            "index": str(task["global_id"]),
            "omni_task": task,
            "omni_tools": tools,
        }

    def resume_dataset_state(self):
        # Data are immutable and kept in the checkpoint's dataset object.
        return None
