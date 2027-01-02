"""Terminal Rubric and Program rewards with explicit grading failures."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from pathlib import Path
from weakref import WeakKeyDictionary

from OmniaRL.runtime import JudgeError, digest, load_runtime, retry_after_seconds, retry_delay_seconds, write_json
from OmniaRL.tasks import DATA_SOURCES, task_domain

_LIMITS = WeakKeyDictionary()
_LOG = logging.getLogger(__name__)
_JUDGE_PROTOCOL = "rubric_decisions_v2"
_VERIFIER_PROTOCOL = "program_final_answer_v1"

# Keep the native grading rules, but ask for decisions only. The standalone
# OmniaBench evaluator still uses its original prompt and response schema.
_JUDGE_EN = """You are a strict evaluator of task execution results.
Use the task, initial and final states, final assistant response and trajectory evidence
to make a binary judgement for each entry in rubric_items.

1. Judge only from the evidence. Do not invent facts.
2. If evidence is insufficient, set passed to false and briefly explain what is missing.
3. For colloquial names or aliases, use all available context to judge the intended task.
4. If a criterion has a prerequisite that does not hold, mark that criterion as passed.

Return only a JSON object with an items array, without Markdown. Include every rubric tag
exactly once. Each item must contain only the original tag, a JSON boolean passed (true
if satisfied, false otherwise), and a nonempty reason briefly citing the evidence.
Do not copy weights or categories or calculate scores.
{"items":[{"tag":"G1","passed":false,"reason":"Brief evidence for this decision"}]}"""

_JUDGE_ZH = """你是一名严格的任务执行结果评测员。
结合任务描述、初始状态、最终状态、智能体最后的回复和执行轨迹，逐项判断 rubric_items。

1. 只能依据输入证据判断，不要臆造未出现的信息。
2. 若证据不足，判为不满足，并在 reason 中简短说明缺少的证据。
3. 遇到口语化称呼或别名时，结合全部上下文判断是否完成对应语义的任务。
4. 若评分项有适用前提且该前提不成立，直接判定该项满足。

只输出含 items 数组的 JSON 对象，不要使用 Markdown。原始评分项的每个 tag 必须恰好出现一次。
每项只输出原始 tag、布尔值 passed（满足为 true，不满足为 false）和简述判断依据的非空 reason。
不要抄写权重、类别或计算分数。
{"items":[{"tag":"G1","passed":false,"reason":"简述该项的判断依据"}]}"""

_EVIDENCE = """

# task
{task}

# init_state
{init_state}

# final_state
{final_state}

# final_assistant_response
{final_assistant_response}

# trajectory_summary
{trajectory_summary}

# rubric_items
{rubric_items}
"""


def judge_messages(evidence: dict) -> list[dict]:
    load_runtime()
    from result_evaluator import _build_trajectory_summary, _find_last_assistant_response, _safe_json_dumps

    instructions = _JUDGE_EN if evidence["lang"] == "en" else _JUDGE_ZH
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
    return [{"role": "user", "content": instructions + _EVIDENCE.format(
        task=evidence["task_text"], init_state=_safe_json_dumps(evidence["init_state"]),
        final_state=_safe_json_dumps(evidence["final_state"]),
        final_assistant_response=_find_last_assistant_response(evidence["messages"]),
        trajectory_summary=_safe_json_dumps(summary),
        rubric_items=_safe_json_dumps(evidence["rubrics"]),
    )}]


def _score_decisions(obj: dict | None, rubrics: list[dict], *, lang: str = "en") -> tuple[dict | None, str]:
    """Validate and score in rubric order. Only put trusted rubric tags in error messages."""
    en = lang == "en"
    if obj is None:
        return None, "No JSON judgement" if en else "未能解析出 JSON 对象"
    items = obj.get("items")
    if not isinstance(items, list):
        return None, "missing or invalid items array" if en else "缺少 items 数组或类型有误"

    expected = {r["tag"] for r in rubrics}
    decisions = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            return None, f"items[{index}] must be an object" if en else f"items[{index}] 必须是对象"
        tag = item.get("tag")
        if not isinstance(tag, str) or not tag.strip() or tag not in expected:
            return None, f"missing or unknown items[{index}].tag" if en else f"items[{index}].tag 缺失或不在原表中"
        if tag in decisions:
            return None, f"duplicate tag {tag}" if en else f"重复的 tag {tag}"
        decisions[tag] = item
    if len(decisions) != len(rubrics):
        missing = ", ".join(r["tag"] for r in rubrics if r["tag"] not in decisions)
        return None, f"missing tags {missing}" if en else f"缺少 tag {missing}"

    scored = []
    for rubric in rubrics:
        tag, points = rubric["tag"], rubric["points"]
        item = decisions[tag]
        passed, reason = item.get("passed"), item.get("reason")
        if type(passed) is not bool:
            return None, f"passed is not a boolean for {tag}" if en else f"{tag} 的 passed 必须是布尔值"
        if not isinstance(reason, str) or not reason.strip():
            return None, f"missing or empty reason for {tag}" if en else f"{tag} 的 reason 必须是非空字符串"
        # Never use model-supplied weights, categories, or arithmetic.
        scored.append({"tag": tag, "category": rubric["category"], "points": points,
                       "passed": passed, "earned_score": points if passed else 0, "reason": reason.strip()})

    earned = sum(item["earned_score"] for item in scored)
    total = sum(item["points"] for item in scored)
    return {"earned_score": earned, "total_score": total, "avg_result": round(earned / total, 4),
            "summary": "", "items": scored}, ""


def _validation_feedback(error: str, rubrics: list[dict], lang: str, attempt: int) -> str:
    """Give format guidance without replaying model text or suggesting pass/fail decisions."""
    tags = json.dumps([r["tag"] for r in rubrics], ensure_ascii=False)
    if lang == "en":
        return (f"\n# Format validation failed on attempt {attempt} ({error}).\n"
                f"Return a complete JSON object with {len(rubrics)} entries in items. Use each tag in {tags} once.\n"
                "For each tag include passed (true or false without quotes) and a short nonempty reason. "
                "Base all decisions on the original evidence.")
    return (f"\n# 第 {attempt} 次回复格式校验失败（{error}）。\n"
            f"请重新输出完整 JSON 对象。items 数组应包含 {len(rubrics)} 项，{tags} 中的每个 tag 恰好出现一次。\n"
            "每项填写 tag、布尔值 passed（true 或 false，不加引号）和简短非空的 reason。仍按原始证据判断。")


async def judge_evidence(evidence: dict, request, *, attempts: int = 16, timeout: float = 180,
                         total_timeout: float = 2400) -> dict:
    """Bound requests and backoff after acquiring the worker's concurrency slot.

    Invalid judgements and transient API failures share the same attempt budget.
    request(messages) is injectable for offline tests, never a training CLI fallback.
    """
    load_runtime()
    from openai import APIConnectionError, APIStatusError
    from result_evaluator import _extract_json_obj

    if attempts < 1 or any(not math.isfinite(value) or value <= 0 for value in (timeout, total_timeout)):
        raise ValueError("Judge attempts and finite timeouts must be positive")
    rubrics = evidence["rubrics"]
    if not rubrics or any(type(r["points"]) is not int or r["points"] <= 0 for r in rubrics):
        raise JudgeError("Expected nonempty rubrics with positive integer weights")
    base_messages = judge_messages(evidence)
    messages = base_messages
    prompt_hash = digest(messages)
    feedback = ""
    logs, usage_tokens = [], 0
    start = time.monotonic()
    reason = "attempt limit reached"
    for attempt in range(1, attempts + 1):
        remaining = total_timeout - (time.monotonic() - start)
        if remaining <= 0:
            reason = "total timeout reached"
            break
        request_log = {"attempt": attempt, "prompt_sha256": prompt_hash, "validation_feedback": feedback}
        request_start = time.monotonic()
        retry_after = 0
        try:
            response = await asyncio.wait_for(request(messages), timeout=min(timeout, remaining))
        except (TimeoutError, ConnectionError, APIConnectionError, APIStatusError) as exc:
            status = getattr(exc, "status_code", None)
            headers = getattr(getattr(exc, "response", None), "headers", {})
            logs.append({**request_log, "error": type(exc).__name__, "http_status": status,
                         "request_id": getattr(exc, "request_id", None) or headers.get("x-request-id"),
                         "elapsed_seconds": time.monotonic() - request_start})
            if isinstance(exc, APIStatusError) and not (status in (408, 409, 429) or 500 <= status < 600):
                reason = f"non-retryable HTTP {status}"
                break
            retry_after = retry_after_seconds(headers.get("retry-after"))
            if retry_after:
                logs[-1]["retry_after_seconds"] = retry_after
        else:
            text = response["content"]
            usage_tokens += int(response.get("total_tokens", 0) or 0)
            normalized, error = _score_decisions(_extract_json_obj(text), rubrics, lang=evidence["lang"])
            logs.append({**request_log, "content": text, "validation_error": error,
                         "elapsed_seconds": time.monotonic() - request_start})
            if normalized is not None:
                return {**normalized, "judge_meta": {"parse_success": True, "llm_calls": attempt,
                        "total_tokens": usage_tokens, "elapsed_seconds": time.monotonic() - start,
                        "prompt_sha256": logs[0]["prompt_sha256"], "attempt_logs": logs}}
            if attempt < attempts:
                # Replace the previous hint. A transient transport error reuses the current request unchanged.
                feedback = _validation_feedback(error, rubrics, evidence["lang"], attempt)
                original = base_messages[-1]
                messages = [*base_messages[:-1], {**original, "content": original["content"] + feedback}]
                prompt_hash = digest(messages)
        if attempt == attempts:
            break
        delay = retry_delay_seconds(attempt, retry_after)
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


def program_grade(evidence: dict) -> dict:
    """Distinguish missing/invalid submissions from failures of the trusted task verifier."""
    result = evidence.get("verifier_eval")
    if evidence["truncated"] or evidence["termination_reason"] != "USER_STOP":
        return {"avg_result": 0.0, "submitted": False, "parse_success": False,
                "verify_success": False, "error": "no_final_submission"}
    if not isinstance(result, dict):
        raise JudgeError(f"Program task {evidence['global_id']} has no verifier result after submission")
    if result.get("parse_success") is False and result.get("error") == "no_candidate_answer_json_extracted":
        return {"avg_result": 0.0, "submitted": True, "parse_success": False,
                "verify_success": False, "error": result["error"]}
    score = result.get("score")
    if (result.get("parse_success") is not True or result.get("verify_success") is not True
            or result.get("error") or type(score) not in (int, float) or not 0 <= score <= 1):
        detail = result.get("error") or "invalid verifier result"
        raise JudgeError(f"Program verifier failed for task {evidence['global_id']}: {detail}")
    return {"avg_result": float(score), "submitted": True, "parse_success": True,
            "verify_success": True, "error": None}


async def compute_score(data_source, solution_str, ground_truth, extra_info, *, model=None, base_url=None,
                        timeout=180, attempts=16, total_timeout=2400, concurrency=2, max_tokens=8192,
                        audit_dir=None, **kwargs):
    del solution_str, ground_truth, kwargs
    if data_source not in DATA_SOURCES.values():
        raise ValueError(f"Unexpected reward data source: {data_source}")
    evidence = extra_info.get("omni_evidence")
    if not evidence:
        raise JudgeError("Structured environment evidence is missing")
    required = {"task_text", "init_state", "final_state", "messages", "trajectory", "lang",
                "global_id", "rollout_id", "task_sha256", "termination_reason"}
    required.add("verifier_eval" if data_source == DATA_SOURCES["program"] else "rubrics")
    if required - evidence.keys():
        raise JudgeError(f"Missing evidence fields: {sorted(required - evidence.keys())}")
    conversation = evidence.get("interaction_mode") == "conversation"
    try:
        domain = task_domain(evidence, legacy_evidence="domain" not in evidence)
    except ValueError as exc:
        raise JudgeError(str(exc)) from exc
    if (DATA_SOURCES[domain] != data_source or evidence.get("domain", domain) != domain
            or (domain == "route1") != conversation):
        raise JudgeError("Reward data source, task domain and interaction mode disagree")
    audit_path = Path(audit_dir) / f"{evidence['rollout_id']}.json" if audit_dir else None
    if domain == "program":
        audit = {"evidence": evidence, "verifier_protocol": _VERIFIER_PROTOCOL}
        try:
            grade = program_grade(evidence)
        except JudgeError as exc:
            if audit_path:
                write_json(audit_path, {**audit, "status": "verifier_error", "error": str(exc)})
            raise
        if audit_path:
            write_json(audit_path, {**audit, "status": "scored", "grade": grade})
        return _reward_metrics(evidence, domain, grade)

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
                                   "judge_model": model, "judge_protocol": _JUDGE_PROTOCOL,
                                   "error_type": type(exc).__name__,
                                   "error": str(exc) if isinstance(exc, JudgeError) else type(exc).__name__,
                                   "attempt_logs": getattr(exc, "attempt_logs", [])})
        raise
    if audit_path:
        write_json(audit_path, {"status": "scored", "evidence": evidence, "grade": grade,
                               "judge_model": model, "judge_protocol": _JUDGE_PROTOCOL})
    return _reward_metrics(evidence, domain, grade)


def _reward_metrics(evidence: dict, domain: str, grade: dict) -> dict:
    # verl stacks the same numeric keys across every domain in a mixed batch.
    program = domain == "program"
    score = float(grade["avg_result"])
    if not 0 <= score <= 1:
        raise JudgeError("Normalized reward outside [0, 1]")
    metrics = {"score": score, "rubric_score": 0.0 if program else score,
               "verifier_score": score if program else 0.0, "is_program": float(program),
               "full_success": float(score == 1.0 if program else all(item["passed"] for item in grade["items"])),
               "judge_calls": 0 if program else grade["judge_meta"]["llm_calls"],
               "judge_tokens": 0 if program else grade["judge_meta"]["total_tokens"],
               "judge_seconds": 0.0 if program else grade["judge_meta"]["elapsed_seconds"]}
    for key in ("truncated", "tool_calls", "tool_errors", "assistant_turns", "observation_truncations",
                "model_tokens", "prompt_tokens", "response_tokens"):
        metrics[key] = float(evidence[key])
    # Older audit records did not contain this counter; keep them usable without inventing a value.
    if "env_steps" in evidence:
        metrics["env_steps"] = float(evidence["env_steps"])
    metrics["is_conversation"] = float(domain == "route1")
    metrics["is_solver"] = float(domain == "solver")
    for key in ("user_turns", "user_tokens", "tool_tokens"):
        if key in evidence:
            metrics[key] = float(evidence[key])
    # Non-conversational episodes make no user API calls, so these values are zero.
    for key in ("calls", "tokens", "seconds"):
        metrics[f"user_api_{key}"] = float(evidence.get("user_simulator", {}).get(key, 0))
    return metrics
