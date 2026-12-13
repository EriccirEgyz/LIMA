"""Bounded asynchronous user simulation using OmniaBench's native user protocol."""

from __future__ import annotations

import asyncio
import math
import os
import time
from copy import deepcopy
from weakref import WeakKeyDictionary

from OmniaRL.runtime import digest, load_runtime, retry_after_seconds, retry_delay_seconds

_LIMITS = WeakKeyDictionary()


class UserSimulatorError(RuntimeError):
    """Invalid simulation or infrastructure failure, never a zero-reward episode."""


def user_messages(task: dict, difficulty=None) -> list[dict]:
    load_runtime()
    from omniabench_env.utils.user_agent import (
        build_user_difficulty_prompt, normalize_user_difficulty_config, user_system_prompt, user_system_prompt_en,
    )

    template = user_system_prompt_en if task.get("lang") == "en" else user_system_prompt
    system = template.format(
        persona=str(task.get("persona_card_md") or task.get("persona") or "一位说话风格稳定、行为自然的真实用户。"),
        instructions=task["task"],
        difficulty_rules=build_user_difficulty_prompt(normalize_user_difficulty_config(difficulty),
                                                     lang=task.get("lang", "en")),
    )
    return [{"role": "system", "content": system},
            {"role": "user", "content": "[Agent] Hi! How can I help you today?"}]


def parse_user_reply(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise UserSimulatorError("User simulator returned an empty reply")
    load_runtime()
    from omniabench_env.utils.user_agent import UserAgent

    ok, content = UserAgent._parse_response(None, text)
    if not ok or not content:
        raise UserSimulatorError("User simulator reply violates the native protocol")
    return content


def attach_initial_user(task: dict, raw_reply: str, model: str, difficulty=None) -> dict:
    """Freeze only the first user utterance; all subsequent replies remain online."""
    content = parse_user_reply(raw_reply)
    if content == "###STOP###":
        raise UserSimulatorError("The initial user request cannot end the task")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("An explicit user model is required")
    result = deepcopy(task)
    result["interaction_mode"] = "conversation"
    result["initial_user_message"] = content
    messages = user_messages(result, difficulty)
    result["user_simulator"] = {
        "model": model, "difficulty": deepcopy(difficulty),
        "prompt_sha256": digest(messages),
        "initial_messages": messages + [{"role": "assistant", "content": raw_reply}],
    }
    return result


def validate_initial_user(task: dict) -> None:
    prepared = task.get("user_simulator")
    if not isinstance(prepared, dict) or not prepared.get("model"):
        raise ValueError("Conversational tasks require prepared user_simulator metadata")
    messages = prepared.get("initial_messages")
    expected = user_messages(task, prepared.get("difficulty"))
    if (not isinstance(messages, list) or len(messages) != 3 or messages[:2] != expected
            or prepared.get("prompt_sha256") != digest(expected)
            or not isinstance(messages[2], dict) or messages[2].get("role") != "assistant"):
        raise ValueError("Prepared initial user context does not match the task/native user prompt")
    content = parse_user_reply(messages[2].get("content"))
    if content == "###STOP###" or content != task.get("initial_user_message"):
        raise ValueError("Prepared initial user message is invalid or inconsistent")


class UserSimulator:
    def __init__(self, messages: list[dict], config: dict, request=None):
        self.messages = deepcopy(messages)
        self.config = dict(config)
        self.model = self.config.get("model") or os.environ.get("OMNIARL_USER_MODEL")
        self.base_url = self.config.get("base_url") or os.environ.get("OMNIARL_USER_BASE_URL")
        self.api_key = os.environ.get("OMNIARL_USER_API_KEY")
        self.timeout = float(self.config.get("timeout", 120))
        self.total_timeout = float(self.config.get("total_timeout", 1200))
        self.attempts = self.config.get("attempts", 16)
        self.concurrency = self.config.get("concurrency", 2)
        if any(not math.isfinite(v) or v <= 0 for v in (self.timeout, self.total_timeout)):
            raise ValueError("User simulator timeouts must be finite and positive")
        for value in (self.attempts, self.concurrency):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("User simulator attempts/concurrency must be positive integers")
        maximum = self.config.get("max_tokens")
        if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1):
            raise ValueError("User simulator max_tokens must be null or a positive integer")
        if not self.model or (request is None and (not self.base_url or not self.api_key)):
            raise UserSimulatorError("Set OMNIARL_USER_MODEL, OMNIARL_USER_BASE_URL and OMNIARL_USER_API_KEY")
        self.request = request
        self.client = None
        self.calls = self.tokens = 0
        self.seconds = 0.0

    @classmethod
    def from_task(cls, task: dict, config: dict, request=None):
        validate_initial_user(task)
        simulator = cls(task["user_simulator"]["initial_messages"], config, request=request)
        if simulator.model != task["user_simulator"]["model"]:
            raise UserSimulatorError("Runtime user model differs from the prepared initial user model")
        return simulator

    async def __aenter__(self):
        if self.request is None:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url,
                                      timeout=self.timeout, max_retries=0)
        return self

    async def __aexit__(self, *args):
        if self.client is not None:
            await self.client.close()

    async def _request(self, messages):
        if self.request is not None:
            return await self.request(deepcopy(messages))
        load_runtime()
        from agent.agent_llm_inference import _create_chat_completion
        response = await _create_chat_completion(
            self.client, model=self.model, messages=messages,
            temperature=float(self.config.get("temperature", 0)),
            max_tokens=self.config.get("max_tokens"), enable_thinking=False,
        )
        choice = response.choices[0]
        return {"content": choice.message.content or "", "finish_reason": choice.finish_reason,
                "tool_calls": choice.message.tool_calls,
                "total_tokens": response.usage.total_tokens if response.usage else 0}

    async def reply(self, messages: list[dict], *, initial=False) -> tuple[str, str]:
        from openai import APIConnectionError, APIStatusError

        limits = _LIMITS.setdefault(asyncio.get_running_loop(), {})
        semaphore = limits.setdefault(self.concurrency, asyncio.Semaphore(self.concurrency))
        async with semaphore:
            start = time.monotonic()
            calls_before = self.calls
            reason = "attempt limit"
            try:
                for attempt in range(1, self.attempts + 1):
                    remaining = self.total_timeout - (time.monotonic() - start)
                    if remaining <= 0:
                        reason = "total timeout"
                        break
                    retry_after = 0
                    self.calls += 1
                    try:
                        response = await asyncio.wait_for(self._request(messages), min(self.timeout, remaining))
                        self.tokens += int(response.get("total_tokens", 0) or 0)
                        if response.get("finish_reason") in ("length", "content_filter") or response.get("tool_calls"):
                            raise UserSimulatorError("Truncated/non-text user reply")
                        raw = response.get("content")
                        parsed = parse_user_reply(raw)
                        if initial and parsed == "###STOP###":
                            raise UserSimulatorError("Initial reply ended the conversation")
                        return raw, parsed
                    except (TimeoutError, ConnectionError, APIConnectionError, APIStatusError, UserSimulatorError) as exc:
                        reason = type(exc).__name__
                        if isinstance(exc, APIStatusError):
                            status = exc.status_code
                            reason += f" HTTP {status}"
                            if status not in (408, 409, 429) and not 500 <= status < 600:
                                break
                            retry_after = retry_after_seconds(exc.response.headers.get("retry-after"))
                    if attempt == self.attempts:
                        break
                    delay = retry_delay_seconds(attempt, retry_after)
                    if delay >= self.total_timeout - (time.monotonic() - start):
                        reason = f"total timeout leaves no time for retry after {reason}"
                        break
                    await asyncio.sleep(delay)
            finally:
                self.seconds += time.monotonic() - start
        raise UserSimulatorError(f"User simulation failed after {self.calls - calls_before} attempts ({reason}); "
                                 f"model={self.model}, calls={self.calls}")

    async def respond(self, content: str) -> str:
        messages = self.messages + [{"role": "user", "content": "[Agent] " + content}]
        raw, parsed = await self.reply(messages)
        self.messages = messages + [{"role": "assistant", "content": raw}]
        return parsed
