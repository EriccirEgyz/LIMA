"""Summarize audit records, including complete GRPO groups with useful reward variation."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def summarize(paths, group_size):
    rows = [json.loads(path.read_text()) for path in paths]
    scored = [row for row in rows if row["status"] == "scored"]
    groups = defaultdict(list)
    for row in scored:
        uid = row["evidence"].get("group_uid")
        if uid:
            groups[uid].append(row["grade"]["avg_result"])
    complete = [scores for scores in groups.values() if len(scores) == group_size]
    return {
        "scored_rollouts": len(scored), "judge_errors": len(rows) - len(scored),
        "mean_rubric": statistics.mean(row["grade"]["avg_result"] for row in scored) if scored else None,
        "full_success_rate": statistics.mean(all(i["passed"] for i in row["grade"]["items"])
                                               for row in scored) if scored else None,
        "termination_reasons": dict(Counter(row["evidence"]["termination_reason"] for row in scored)),
        "complete_groups": len(complete), "incomplete_groups": len(groups) - len(complete),
        "groups_with_reward_variation": sum(max(scores) > min(scores) for scores in complete),
        "judge_calls": sum(row["grade"]["judge_meta"]["llm_calls"] for row in scored),
        "judge_tokens": sum(row["grade"]["judge_meta"]["total_tokens"] for row in scored),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(summarize(sorted(args.audit_dir.glob("*.json")), args.group_size), indent=2))


if __name__ == "__main__":
    main()
