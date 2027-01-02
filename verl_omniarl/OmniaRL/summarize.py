"""Summarize audit records, including complete GRPO groups with useful reward variation."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def summarize(paths, group_size):
    rows = [json.loads(path.read_bytes()) for path in paths]
    result = summarize_rows(rows, group_size)
    modes = defaultdict(list)
    domains = defaultdict(list)
    for row in rows:
        evidence = row["evidence"]
        mode = evidence.get("interaction_mode", "non_conversation")
        modes[mode].append(row)
        legacy = "route1" if mode == "conversation" else "dag_s"
        domains[evidence.get("domain", legacy)].append(row)
    result["by_interaction_mode"] = {mode: summarize_rows(items, group_size) for mode, items in modes.items()}
    result["by_domain"] = {domain: summarize_rows(items, group_size) for domain, items in domains.items()}
    return result


def summarize_rows(rows, group_size):
    scored = [row for row in rows if row["status"] == "scored"]
    program = [row["grade"] for row in scored if row["evidence"].get("domain") == "program"]
    rubrics = [row["grade"] for row in scored if row["evidence"].get("domain") != "program"]
    successes = sum(all(item["passed"] for item in grade["items"]) for grade in rubrics)
    successes += sum(grade["avg_result"] == 1.0 for grade in program)
    groups = defaultdict(list)
    for row in scored:
        uid = row["evidence"].get("group_uid")
        if uid:
            groups[uid].append(row["grade"]["avg_result"])
    complete = [scores for scores in groups.values() if len(scores) == group_size]
    return {
        "scored_rollouts": len(scored),
        "judge_errors": sum(row["status"] == "judge_error" for row in rows),
        "verifier_errors": sum(row["status"] == "verifier_error" for row in rows),
        "mean_reward": statistics.mean(row["grade"]["avg_result"] for row in scored) if scored else None,
        "mean_rubric": statistics.mean(g["avg_result"] for g in rubrics) if rubrics else None,
        "mean_verifier": statistics.mean(g["avg_result"] for g in program) if program else None,
        "program_no_submission": sum(not g["submitted"] for g in program),
        "program_parse_errors": sum(g["submitted"] and not g["parse_success"] for g in program),
        "full_success_rate": successes / len(scored) if scored else None,
        "termination_reasons": dict(Counter(row["evidence"]["termination_reason"] for row in scored)),
        "complete_groups": len(complete), "incomplete_groups": len(groups) - len(complete),
        "groups_with_reward_variation": sum(max(scores) > min(scores) for scores in complete),
        "judge_calls": sum(g["judge_meta"]["llm_calls"] for g in rubrics),
        "judge_tokens": sum(g["judge_meta"]["total_tokens"] for g in rubrics),
        "user_api_calls": sum(row["evidence"].get("user_simulator", {}).get("calls", 0) for row in scored),
        "user_api_tokens": sum(row["evidence"].get("user_simulator", {}).get("tokens", 0) for row in scored),
        "mean_tokens": {key: statistics.mean(row["evidence"].get(key, 0) for row in scored) if scored else None
                        for key in ("model_tokens", "user_tokens", "tool_tokens", "response_tokens")},
        "mean_user_turns": statistics.mean(row["evidence"].get("user_turns", 0) for row in scored) if scored else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(summarize(sorted(args.audit_dir.glob("*.json")), args.group_size), indent=2))


if __name__ == "__main__":
    main()
