"""Terminal rubric reward with bounded requests and fail-closed judge errors."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import time
from email.utils import mktime_tz, parsedate_tz
from pathlib import Path
from weakref import WeakKeyDictionary

from OmniaRL.runtime import JudgeError, digest, load_runtime, write_json

_LIMITS = WeakKeyDictionary()
_LOG = logging.getLogger(__name__)


def _retry_after_seconds(value) -> float:
    """Accept Retry-After seconds or an HTTP date; ignore malformed headers."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            date = parsedate_tz(value) if value else None
            seconds = mktime_tz(date) - time.time() if date else 0
        except (TypeError, ValueError, OverflowError):
            return 0
    return max(0, seconds) if math.isfinite(seconds) else 0


def judge_messages(evidence: dict) -> list[dict]:
    load_runtime()
    from result_evaluator import (RUBRIC_JUDGE_TEMPLATE, RUBRIC_JUDGE_TEMPLATE_EN,
                                  _build_trajectory_summary, _find_last_assistant_response, _safe_json_dumps)

    template = RUBRIC_JUDGE_TEMPLATE_EN if evidence["lang"] == "en" else RUBRIC_JUDGE_TEMPLATE
    summary = _build_trajectory_summary(evidence)
    if evidence.get("interaction_mode") == "conversation":
        # Preserve the initial user utterance and full public conversation. Native summaries
        # omit step zero and truncate observations, which loses dialogue constraints.
        summary = {
            "public_dialogue": [{key: message[key] for key in ("role", "content", "tool_calls", "tool_call_id", "name")
                                 if key in message} for message in evidence["messages"]
                                if message.get("role") != "system"],
            "steps": evidence["trajectory"],
        }
    return [{"role": "user", "content": template.format(
        task=evidence["task_text"], init_state=_safe_json_dumps(evidence["init_state"]),
        final_state=_safe_json_dumps(evidence["final_state"]),
        final_assistant_response=_find_last_assistant_response(evidence["messages"]),
        trajectory_summary=_safe_json_dumps(summary),
        rubric_items=_safe_json_dumps(evidence["rubrics"]),
    )}]


async def judge_evidence(evidence: dict, request, *, attempts: int = 16, timeout: float = 120,
                         total_timeout: float = 1200) -> dict:
    """Bound requests and backoff after acquiring the worker's concurrency slot.

    Invalid judgements and transient API failures share the same attempt budget.
    request(messages) is injectable for offline tests, never a training CLI fallback.
    """
    load_runtime()
    from openai import APIConnectionError, APIStatusError
    from result_evaluator import _extract_json_obj, _normalize_rubric_eval_obj

    if attempts < 1 or any(not math.isfinite(value) or value <= 0 for value in (timeout, total_timeout)):
        raise ValueError("Judge attempts and finite timeouts must be positive")
    messages = judge_messages(evidence)
    logs, usage_tokens = [], 0
    start = time.monotonic()
    reason = "attempt limit reached"
    for attempt in range(1, attempts + 1):
        remaining = total_timeout - (time.monotonic() - start)
        if remaining <= 0:
            reason = "total timeout reached"
            break
        request_start = time.monotonic()
        retry_after = 0
        try:
            response = await asyncio.wait_for(request(messages), timeout=min(timeout, remaining))
        except (TimeoutError, ConnectionError, APIConnectionError, APIStatusError) as exc:
            status = getattr(exc, "status_code", None)
            headers = getattr(getattr(exc, "response", None), "headers", {})
            logs.append({"attempt": attempt, "error": type(exc).__name__, "http_status": status,
                         "request_id": getattr(exc, "request_id", None) or headers.get("x-request-id"),
                         "elapsed_seconds": time.monotonic() - request_start})
            if isinstance(exc, APIStatusError) and not (status in (408, 409, 429) or 500 <= status < 600):
                reason = f"non-retryable HTTP {status}"
                break
            retry_after = _retry_after_seconds(headers.get("retry-after"))
            if retry_after:
                logs[-1]["retry_after_seconds"] = retry_after
        else:
            text = response["content"]
            usage_tokens += int(response.get("total_tokens", 0) or 0)
            obj = _extract_json_obj(text)
            if obj is None:
                normalized, error = None, "No JSON judgement"
            else:
                normalized, error = _normalize_rubric_eval_obj(obj, evidence["rubrics"])
            logs.append({"attempt": attempt, "content": text, "validation_error": error,
                         "elapsed_seconds": time.monotonic() - request_start})
            if normalized is not None:
                return {**normalized, "judge_meta": {"parse_success": True, "llm_calls": attempt,
                        "total_tokens": usage_tokens, "elapsed_seconds": time.monotonic() - start,
                        "prompt_sha256": digest(messages), "attempt_logs": logs}}
        if attempt == attempts:
            break
        delay = max(retry_after, min(5 * 2 ** (attempt - 1), 60) * random.uniform(0.8, 1.0))
        if delay >= total_timeout - (time.monotonic() - start):
            reason = "total timeout leaves no time for another retry"
            break
        logs[-1]["retry_delay_seconds"] = delay
        _LOG.warning("Judge retry task=%s rollout=%s attempt=%s/%s error=%s HTTP=%s wait=%.1fs",
                     evidence["global_id"], evidence["rollout_id"], attempt, attempts,
                     logs[-1].get("error") or logs[-1].get("validation_error"),
                     logs[-1].get("http_status"), delay)
        await asyncio.sleep(delay)
    last = logs[-1] if logs else {}
    detail = last.get("validation_error") or last.get("error", "no request completed")
    if last.get("http_status") is not None:
        detail += f" (HTTP {last['http_status']})"
    raise JudgeError(f"Judge failed after {len(logs)} attempts ({reason}); task {evidence['global_id']}, "
                     f"rollout {evidence['rollout_id']}; last result: {detail}",
                     attempt_logs=logs)


async def compute_score(data_source, solution_str, ground_truth, extra_info, *, model=None, base_url=None,
                        timeout=120, attempts=16, total_timeout=1200, concurrency=2, max_tokens=8192,
                        audit_dir=None, **kwargs):
    del solution_str, ground_truth, kwargs
    if data_source not in ("omniabench_dag_s", "omniabench_dag"):
        raise ValueError(f"Unexpected reward data source: {data_source}")
    evidence = extra_info.get("omni_evidence")
    if not evidence:
        raise JudgeError("Structured environment evidence is missing")
    required = {"task_text", "rubrics", "init_state", "final_state", "messages", "trajectory", "lang",
                "global_id", "rollout_id", "task_sha256", "termination_reason"}
    if required - evidence.keys():
        raise JudgeError(f"Missing evidence fields: {sorted(required - evidence.keys())}")
    if (data_source == "omniabench_dag") != (evidence.get("interaction_mode") == "conversation"):
        raise JudgeError("Reward data source and interaction mode disagree")
    model = model or os.environ.get("OMNIARL_JUDGE_MODEL")
    base_url = base_url or os.environ.get("OMNIARL_JUDGE_BASE_URL")
    api_key = os.environ.get("OMNIARL_JUDGE_API_KEY")
    if not model or not base_url or not api_key:
        raise JudgeError("Set OMNIARL_JUDGE_MODEL, OMNIARL_JUDGE_BASE_URL and OMNIARL_JUDGE_API_KEY")
    if int(concurrency) < 1:
        raise ValueError("Judge concurrency must be positive")
    from openai import AsyncOpenAI
    load_runtime()
    from agent.agent_llm_inference import _create_chat_completion

    loop = asyncio.get_running_loop()
    limits = _LIMITS.setdefault(loop, {})
    semaphore = limits.setdefault(int(concurrency), asyncio.Semaphore(int(concurrency)))
    audit_path = Path(audit_dir) / f"{evidence['rollout_id']}.json" if audit_dir else None
    try:
        async with semaphore:
            async with AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=float(timeout), max_retries=0) as client:
                async def request(messages):
                    response = await _create_chat_completion(
                        client, model=model, messages=messages, temperature=0.0, max_tokens=int(max_tokens),
                        enable_thinking=False,
                    )
                    return {"content": response.choices[0].message.content or "",
                            "total_tokens": response.usage.total_tokens if response.usage else 0}

                grade = await judge_evidence(evidence, request, attempts=int(attempts), timeout=float(timeout),
                                             total_timeout=float(total_timeout))
    except Exception as exc:
        if audit_path:
            write_json(audit_path, {"status": "judge_error", "evidence": evidence,
                                   "judge_model": model, "error_type": type(exc).__name__,
                                   "error": str(exc) if isinstance(exc, JudgeError) else type(exc).__name__,
                                   "attempt_logs": getattr(exc, "attempt_logs", [])})
        raise
    if audit_path:
        write_json(audit_path, {"status": "scored", "evidence": evidence, "grade": grade, "judge_model": model})
    score = float(grade["avg_result"])
    if not 0 <= score <= 1:
        raise JudgeError("Normalized rubric score outside [0, 1]")
    metrics = {"score": score, "rubric_score": score,
               "full_success": float(all(item["passed"] for item in grade["items"])),
               "judge_calls": grade["judge_meta"]["llm_calls"],
               "judge_tokens": grade["judge_meta"]["total_tokens"],
               "judge_seconds": grade["judge_meta"]["elapsed_seconds"]}
    for key in ("truncated", "tool_calls", "tool_errors", "assistant_turns", "observation_truncations",
                "model_tokens", "prompt_tokens", "response_tokens"):
        metrics[key] = float(evidence[key])
    # Older audit records did not contain this counter; keep them usable without inventing a value.
    if "env_steps" in evidence:
        metrics["env_steps"] = float(evidence["env_steps"])
    metrics["is_conversation"] = float(evidence.get("interaction_mode") == "conversation")
    for key in ("user_turns", "user_tokens", "tool_tokens"):
        if key in evidence:
            metrics[key] = float(evidence[key])
    # verl stacks reward metric keys across the entire mixed batch.
    # Non-conversational episodes make no user API calls, so these values are zero.
    for key in ("calls", "tokens", "seconds"):
        metrics[f"user_api_{key}"] = float(evidence.get("user_simulator", {}).get(key, 0))
    return metrics
