"""Terminal rubric reward with bounded requests and fail-closed judge errors."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from weakref import WeakKeyDictionary

from OmniaRL.runtime import digest, load_runtime, write_json

_LIMITS = WeakKeyDictionary()


class JudgeError(RuntimeError):
    """Invalid infrastructure/judgement; no training reward may be emitted."""

    def __init__(self, message, attempt_logs=None):
        super().__init__(message)
        self.attempt_logs = attempt_logs or []


def judge_messages(evidence: dict) -> list[dict]:
    load_runtime()
    from result_evaluator import (RUBRIC_JUDGE_TEMPLATE, RUBRIC_JUDGE_TEMPLATE_EN,
                                  _build_trajectory_summary, _find_last_assistant_response, _safe_json_dumps)

    template = RUBRIC_JUDGE_TEMPLATE_EN if evidence["lang"] == "en" else RUBRIC_JUDGE_TEMPLATE
    return [{"role": "user", "content": template.format(
        task=evidence["task_text"], init_state=_safe_json_dumps(evidence["init_state"]),
        final_state=_safe_json_dumps(evidence["final_state"]),
        final_assistant_response=_find_last_assistant_response(evidence["messages"]),
        trajectory_summary=_safe_json_dumps(_build_trajectory_summary(evidence)),
        rubric_items=_safe_json_dumps(evidence["rubrics"]),
    )}]


async def judge_evidence(evidence: dict, request, *, attempts: int = 3, timeout: float = 120) -> dict:
    """request(messages) is injectable for offline tests, never a training CLI fallback."""
    load_runtime()
    from result_evaluator import _extract_json_obj, _normalize_rubric_eval_obj

    if attempts < 1 or timeout <= 0:
        raise ValueError("Judge attempts and timeout must be positive")
    messages = judge_messages(evidence)
    logs, usage_tokens = [], 0
    start = time.monotonic()
    for attempt in range(1, attempts + 1):
        try:
            response = await asyncio.wait_for(request(messages), timeout=timeout)
            text = response["content"]
            usage_tokens += int(response.get("total_tokens", 0) or 0)
            obj = _extract_json_obj(text)
            if obj is None:
                normalized, error = None, "No JSON judgement"
            else:
                normalized, error = _normalize_rubric_eval_obj(obj, evidence["rubrics"])
            logs.append({"attempt": attempt, "content": text, "validation_error": error})
            if normalized is not None:
                return {**normalized, "judge_meta": {"parse_success": True, "llm_calls": attempt,
                        "total_tokens": usage_tokens, "elapsed_seconds": time.monotonic() - start,
                        "prompt_sha256": digest(messages), "attempt_logs": logs}}
        except (TimeoutError, ConnectionError) as exc:
            logs.append({"attempt": attempt, "error": type(exc).__name__})
        except Exception as exc:
            # Authentication, configuration and oversized prompts require intervention.
            status = getattr(exc, "status_code", None)
            if status in (400, 401, 403, 404, 422):
                raise JudgeError(f"Judge request rejected (HTTP {status})") from exc
            from openai import APIConnectionError, APIStatusError, APITimeoutError
            if not isinstance(exc, (APIConnectionError, APIStatusError, APITimeoutError)):
                raise
            logs.append({"attempt": attempt, "error": type(exc).__name__, "http_status": status})
        if attempt < attempts:
            await asyncio.sleep(min(2 ** (attempt - 1), 4))
    raise JudgeError(f"Judge failed after {attempts} attempts; task {evidence['global_id']}, "
                     f"rollout {evidence['rollout_id']}; last result: {logs[-1].get('validation_error', logs[-1].get('error'))}",
                     attempt_logs=logs)


async def compute_score(data_source, solution_str, ground_truth, extra_info, *, model=None, base_url=None,
                        timeout=120, attempts=3, concurrency=2, max_tokens=8192, audit_dir=None, **kwargs):
    del solution_str, ground_truth, kwargs
    if data_source != "omniabench_dag_s":
        raise ValueError(f"Unexpected reward data source: {data_source}")
    evidence = extra_info.get("omni_evidence")
    if not evidence:
        raise JudgeError("Structured environment evidence is missing")
    required = {"task_text", "rubrics", "init_state", "final_state", "messages", "trajectory", "lang",
                "global_id", "rollout_id", "task_sha256", "termination_reason"}
    if required - evidence.keys():
        raise JudgeError(f"Missing evidence fields: {sorted(required - evidence.keys())}")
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

                grade = await judge_evidence(evidence, request, attempts=int(attempts), timeout=float(timeout))
    except Exception as exc:
        if audit_path:
            write_json(audit_path, {"status": "judge_error", "evidence": evidence,
                                   "judge_model": model, "error_type": type(exc).__name__,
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
    return metrics
