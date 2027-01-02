"""Qwen3 tool rollout preserving sampled token IDs and observation loss masks."""

from __future__ import annotations

import asyncio
import json
import time
from copy import deepcopy
from contextlib import AsyncExitStack
from uuid import uuid4
from weakref import WeakKeyDictionary, WeakValueDictionary

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

from OmniaRL.env import AsyncEnvSession
from OmniaRL.tasks import public_prompt, task_domain, task_fingerprint
from OmniaRL.user_simulator import UserSimulator, UserSimulatorError

_LIMITS = WeakKeyDictionary()


class ModelOutputError(ValueError):
    pass


def parse_reply(text: str, think_open: bool = False) -> tuple[str, list[dict]]:
    if think_open or "<think>" in text:
        if "</think>" not in text:
            raise ModelOutputError("Unclosed thinking block")
        text = text.split("</think>", 1)[1]
    calls, content_parts = [], []
    remaining = text
    while "<tool_call>" in remaining:
        before, remaining = remaining.split("<tool_call>", 1)
        if "</tool_call>" in before:
            raise ModelOutputError("Unexpected closing tool tag")
        content_parts.append(before)
        try:
            value, end = json.JSONDecoder().raw_decode(remaining.lstrip())
            remainder = remaining.lstrip()[end:].lstrip()
            if not remainder.startswith("</tool_call>"):
                raise ValueError("Unclosed tool tag")
            remaining = remainder[len("</tool_call>"):]
            name, arguments = value["name"], value.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(name, str) or not name or not isinstance(arguments, dict):
                raise ValueError("Invalid function name/arguments")
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelOutputError("Tool call is not a valid function JSON object") from exc
        calls.append({"name": name, "arguments": arguments})
    if "</tool_call>" in remaining:
        raise ModelOutputError("Unexpected closing tool tag")
    content = "".join(content_parts + [remaining]).strip()
    if not content and not calls:
        raise ModelOutputError("Empty assistant reply")
    return content, calls


def observation_tokens(tokenizer, messages: list[dict], template_kwargs: dict, last_tokens: list[int]) -> list[int]:
    # Render only newly injected observations, never re-encode the sampled assistant tokens.
    anchor = [{"role": "system", "content": ""}]
    prefix = tokenizer.apply_chat_template(anchor, tokenize=False, add_generation_prompt=False, **template_kwargs)
    rendered = tokenizer.apply_chat_template(anchor + messages, tokenize=False, add_generation_prompt=True,
                                             **template_kwargs)
    if not rendered.startswith(prefix):
        raise ValueError("Tokenizer template does not support prefix-stable tool observations")
    separator = "" if tokenizer.decode(last_tokens[-4:]).endswith("\n") else "\n"
    return tokenizer.encode(separator + rendered[len(prefix):], add_special_tokens=False)


def _optional_positive_limit(config, name: str) -> int | None:
    value = config.get(name)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f"omniarl.{name} must be null or a positive integer")
    return value


class DagSAgentLoop(AgentLoopBase):
    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        capacity = _optional_positive_limit(self.config.omniarl, "envs_per_worker")
        if capacity is None:
            return await self._run_episode(sampling_params, kwargs)
        loop = asyncio.get_running_loop()
        # Active and queued calls hold the semaphore. A strong cache would retain its event loop.
        limits = _LIMITS.setdefault(loop, WeakValueDictionary())
        semaphore = limits.setdefault(capacity, asyncio.Semaphore(capacity))
        async with semaphore:
            return await self._run_episode(sampling_params, kwargs)

    async def _run_episode(self, sampling_params: dict, kwargs: dict) -> AgentLoopOutput:
        cfg = self.config.omniarl
        rollout = self.config.actor_rollout_ref.rollout
        template_kwargs = dict(self.config.data.get("apply_chat_template_kwargs", {}))
        task = deepcopy(kwargs["omni_task"])
        domain = task_domain(task)
        conversation = task.get("interaction_mode") == "conversation"
        messages, tools = public_prompt(task)
        initial_ids = self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                                          tokenize=True, **template_kwargs)
        if "raw_prompt_ids" in kwargs and list(kwargs["raw_prompt_ids"]) != initial_ids:
            raise ValueError("Dataset and rollout prompt tokenization disagree")
        if len(initial_ids) > int(rollout.prompt_length):
            raise ValueError("OmniaRL prompt exceeds configured prompt_length")
        anchor = [{"role": "system", "content": ""}]
        prefix = self.tokenizer.apply_chat_template(anchor, tokenize=False, add_generation_prompt=False,
                                                     **template_kwargs)
        generation = self.tokenizer.apply_chat_template(anchor, tokenize=False, add_generation_prompt=True,
                                                         **template_kwargs)
        if not generation.startswith(prefix):
            raise ValueError("Tokenizer generation prefix is not stable")
        assistant_prefix = generation[len(prefix):]
        think_open = assistant_prefix.rfind("<think>") > assistant_prefix.rfind("</think>")
        response_ids, response_mask, logprobs = [], [], []
        want_logprobs = bool(sampling_params.get("logprobs", False))
        context_ids = list(initial_ids)
        max_response = int(rollout.response_length)
        max_context = int(rollout.prompt_length) + max_response
        rollout_id = uuid4().hex
        env_steps = tool_count = tool_errors = assistant_turns = observation_truncations = 0
        user_turns = int(conversation)
        user_tokens = tool_tokens = 0
        simulator = None
        reason, truncated = "MAX_RESPONSE_TOKENS", True
        metrics = {"generate_sequences": 0.0, "tool_calls": 0.0}
        if "max_tool_calls" in cfg:
            raise ValueError("omniarl.max_tool_calls has been replaced by omniarl.max_env_steps")
        max_env_steps = cfg.get("max_env_steps")
        if isinstance(max_env_steps, bool) or not isinstance(max_env_steps, int) or max_env_steps < 1:
            raise ValueError("omniarl.max_env_steps must be a positive integer")
        max_tool_errors = _optional_positive_limit(cfg, "max_tool_errors")
        max_turns = _optional_positive_limit(cfg, "max_assistant_turns")
        max_turn_tokens = _optional_positive_limit(cfg, "max_new_tokens_per_turn")
        max_observation_tokens = _optional_positive_limit(cfg, "max_tool_response_tokens")
        async with AsyncExitStack() as stack:
            env = await stack.enter_async_context(AsyncEnvSession(
                task, str(cfg.runtime_root), int(cfg.env_seed), float(cfg.tool_timeout_seconds)))
            if conversation:
                simulator = await stack.enter_async_context(UserSimulator.from_task(task, dict(cfg.get("user", {}))))
            while max_turns is None or assistant_turns < max_turns:
                if env_steps >= max_env_steps:
                    reason = "MAX_ENV_STEPS"
                    break
                remaining = min(max_response - len(response_ids), max_context - len(context_ids) - 1)
                if remaining <= 0:
                    reason = "MAX_RESPONSE_TOKENS"
                    break
                budget = remaining if max_turn_tokens is None else min(remaining, max_turn_tokens)
                params = {**sampling_params, "max_new_tokens": budget}
                start = time.monotonic()
                try:
                    output = await self.server_manager.generate(request_id=rollout_id, prompt_ids=list(context_ids),
                                                                sampling_params=params)
                except asyncio.TimeoutError:
                    # Only an existing Program trajectory can receive a missing-submission reward.
                    if domain != "program" or not response_ids:
                        raise
                    reason, truncated = "TIMEOUT", True
                    break
                finally:
                    metrics["generate_sequences"] += time.monotonic() - start
                generated = list(output.token_ids)
                if not generated:
                    reason, truncated = "MODEL_OUTPUT_ERROR", False
                    break
                if len(generated) > budget:
                    raise RuntimeError("Rollout server ignored max_new_tokens; apply the documented upstream patch")
                if want_logprobs and (output.log_probs is None or len(output.log_probs) != len(generated)):
                    raise RuntimeError("Missing or misaligned sampled token log probabilities")
                response_ids.extend(generated)
                response_mask.extend([1] * len(generated))
                context_ids.extend(generated)
                if want_logprobs:
                    logprobs.extend(output.log_probs)
                assistant_turns += 1
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
                if len(generated) == budget and generated[-1] != self.tokenizer.eos_token_id:
                    messages.append({"role": "assistant", "content": text})
                    reason = "MAX_RESPONSE_TOKENS" if budget == remaining else "MAX_TURN_TOKENS"
                    break
                try:
                    content, calls = parse_reply(text, think_open=think_open)
                except ModelOutputError:
                    messages.append({"role": "assistant", "content": text})
                    reason, truncated = "MODEL_OUTPUT_ERROR", False
                    break
                assistant = {"role": "assistant", "content": content}
                if calls:
                    assistant["tool_calls"] = [
                        {"id": f"{rollout_id}-{tool_count + index}", "type": "function", "function": call}
                        for index, call in enumerate(calls)
                    ]
                messages.append(assistant)
                observations = []
                if not calls:
                    if conversation:
                        try:
                            reply = await simulator.respond(content)
                        except UserSimulatorError as exc:
                            raise UserSimulatorError(f"Task {task['global_id']}, rollout {rollout_id}: {exc}") from exc
                        result = await env.request("finish", content=content, user_response=reply)
                        user_turns += 1
                        message = {"role": "user", "content": result["observation"]["content"]}
                        messages.append(message)
                        observations.append(message)
                    else:
                        result = await env.request("finish", content=content)
                    env_steps = result["env_steps"]
                    if not conversation or result["terminated"] or result["truncated"]:
                        reason = result["info"].get("termination_reason") or "USER_STOP"
                        truncated = bool(result["truncated"])
                        break
                stop = False
                for index, call in enumerate(calls):
                    if env_steps >= max_env_steps:
                        reason, stop = "MAX_ENV_STEPS", True
                        break
                    start = time.monotonic()
                    result = await env.request("step", **call)
                    env_steps = result["env_steps"]
                    metrics["tool_calls"] += time.monotonic() - start
                    tool_count += 1
                    info = result["info"]
                    # Count execution failures once per call, not business-level failure returns.
                    tool_errors += int(bool(info.get("tool_exception")) or
                                       info.get("error_type") in {"invalid_action", "tool_exception"})
                    observation = str(result["observation"].get("content", ""))
                    message = {"role": "tool", "tool_call_id": assistant["tool_calls"][index]["id"],
                               "name": call["name"], "content": observation}
                    messages.append(message)
                    if max_observation_tokens is not None:
                        observed_tokens = self.tokenizer.encode(observation, add_special_tokens=False)
                        if len(observed_tokens) > max_observation_tokens:
                            observation_truncations += 1
                            observation = self.tokenizer.decode(observed_tokens[:max_observation_tokens])
                            observation += "\n[Tool observation truncated]"
                    observations.append({**message, "content": observation})
                    if max_tool_errors is not None and tool_errors >= max_tool_errors:
                        reason, truncated, stop = "MAX_TOOL_ERRORS", True, True
                        break
                    if result["terminated"] or result["truncated"]:
                        reason = result["info"].get("termination_reason") or "ENV_TERMINATED"
                        truncated, stop = bool(result["truncated"]), True
                        break
                if stop or env_steps >= max_env_steps:
                    if not stop:
                        reason = "MAX_ENV_STEPS"
                    break
                if max_turns is not None and assistant_turns >= max_turns:
                    reason = "MAX_ASSISTANT_TURNS"
                    break
                added = observation_tokens(self.tokenizer, observations, template_kwargs, generated)
                # Actions are already in the training trace; no new action is generated after this cutoff.
                if len(response_ids) + len(added) >= max_response:
                    reason = "MAX_RESPONSE_TOKENS"
                    break
                response_ids.extend(added)
                response_mask.extend([0] * len(added))
                context_ids.extend(added)
                if calls:
                    tool_tokens += len(added)
                else:
                    user_tokens += len(added)
                if want_logprobs:
                    logprobs.extend([0.0] * len(added))
            snapshot = await env.request("snapshot")
        if not response_ids:
            # No model decision exists to train on. This is a generation failure, not a zero-reward sample.
            raise RuntimeError("Rollout produced no sampled tokens")
        evidence = {
            **snapshot, "messages": messages, "task_text": task["task"],
            "domain": domain,
            "lang": task.get("lang", "en"), "global_id": str(task["global_id"]),
            "task_sha256": task_fingerprint(task), "rollout_id": rollout_id,
            "group_uid": str(kwargs.get("uid", "")),
            "termination_reason": reason, "truncated": truncated, "tool_calls": tool_count,
            "tool_errors": tool_errors, "assistant_turns": assistant_turns,
            "observation_truncations": observation_truncations, "env_seed": int(cfg.env_seed),
            "prompt_tokens": len(initial_ids), "response_tokens": len(response_ids),
            "model_tokens": sum(response_mask),
            "interaction_mode": task.get("interaction_mode", "non_conversation"),
            "user_turns": user_turns, "user_tokens": user_tokens, "tool_tokens": tool_tokens,
        }
        if domain != "program":
            evidence["rubrics"] = task["rubrics"]
        if simulator is not None:
            evidence["user_simulator"] = {
                "model": simulator.model, "calls": simulator.calls, "tokens": simulator.tokens,
                "seconds": simulator.seconds,
                "initial_prompt_sha256": task["user_simulator"]["prompt_sha256"],
            }
        return AgentLoopOutput(prompt_ids=initial_ids, response_ids=response_ids, response_mask=response_mask,
                               response_logprobs=logprobs if want_logprobs else None,
                               num_turns=len(messages) - 1, metrics=metrics,
                               extra_fields={"omni_evidence": evidence})
