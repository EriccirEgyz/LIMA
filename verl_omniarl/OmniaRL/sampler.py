"""Checkpointable task sampling with exact conversation quotas in each batch."""

from __future__ import annotations

import math
from copy import deepcopy

import torch

from verl.experimental.dataset.sampler import AbstractSampler
from OmniaRL.runtime import digest


class MixedTaskSampler(AbstractSampler):
    def __init__(self, data_source, data_config):
        self.dataset = data_source
        settings = data_config.sampler
        self.batch_size = int(data_config.get("gen_batch_size") or data_config.train_batch_size)
        fraction = float(settings.get("conversation_fraction", 0.5))
        if self.batch_size < 1 or not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("A positive task batch and conversation_fraction in [0, 1] are required")
        exact = self.batch_size * fraction
        if not math.isclose(exact, round(exact), abs_tol=1e-8):
            raise ValueError("batch_size * conversation_fraction must be an integer")
        self.quotas = [self.batch_size - round(exact), round(exact)]
        self.pools = [[], []]
        for index, task in enumerate(data_source.tasks):
            self.pools[int(task.get("interaction_mode") == "conversation")].append(index)
        for pool, quota in zip(self.pools, self.quotas, strict=True):
            if quota and not pool:
                raise ValueError("Requested sampling quota has no tasks; check prepared data and conversation_fraction")
        self.batches = max(math.ceil(len(pool) / quota) for pool, quota in
                           zip(self.pools, self.quotas, strict=True) if quota)
        self.signature = digest({"tasks": [digest(t) for t in data_source.tasks],
                                 "pools": self.pools, "quotas": self.quotas})
        self.generator = torch.Generator().manual_seed(int(data_config.get("seed") or 0))
        self.schedule, self.cursor, self.epoch = [], 0, 0

    def __len__(self):
        return self.batches * self.batch_size

    def _draw(self, pool, count):
        result = []
        while len(result) < count:
            result.extend(pool[i] for i in torch.randperm(len(pool), generator=self.generator).tolist())
        return result[:count]

    def _start_epoch(self):
        draws = [self._draw(pool, quota * self.batches) if quota else []
                 for pool, quota in zip(self.pools, self.quotas, strict=True)]
        self.schedule = []
        for batch in range(self.batches):
            indices = [index for samples, quota in zip(draws, self.quotas, strict=True)
                       for index in samples[batch * quota:(batch + 1) * quota]]
            self.schedule.extend(indices[i] for i in torch.randperm(self.batch_size, generator=self.generator).tolist())
        self.cursor = 0
        self.epoch += 1

    def __iter__(self):
        if self.cursor >= len(self.schedule):
            self._start_epoch()
        while self.cursor < len(self.schedule):
            index = self.schedule[self.cursor]
            self.cursor += 1
            yield index

    def state_dict(self):
        return {"signature": self.signature, "generator": self.generator.get_state().clone(),
                "schedule": list(self.schedule), "cursor": self.cursor, "epoch": self.epoch}

    def load_state_dict(self, state):
        if state["signature"] != self.signature:
            raise ValueError("Cannot resume a sampler with different tasks or mixture quotas")
        schedule = state["schedule"]
        if (not 0 <= state["cursor"] <= len(schedule)
                or (schedule and len(schedule) != len(self))
                or any(not isinstance(i, int) or not 0 <= i < len(self.dataset) for i in schedule)):
            raise ValueError("Invalid mixed sampler checkpoint")
        self.generator.set_state(state["generator"])
        self.schedule, self.cursor, self.epoch = deepcopy(schedule), state["cursor"], state["epoch"]
