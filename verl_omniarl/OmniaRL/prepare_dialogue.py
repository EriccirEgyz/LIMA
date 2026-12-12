"""Prepare whole conversational tasks and freeze first requests before GRPO grouping.

Calls the explicitly configured user API unless --initial-users or the output cache
already supplies each first reply. Never loads the policy or runs training.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from OmniaRL.runtime import digest, write_json
from OmniaRL.tasks import load_tasks, normalize_task, task_fingerprint
from OmniaRL.user_simulator import UserSimulator, attach_initial_user, user_messages


async def prepare(tasks, output_dir: Path, user_config: dict, initial_users=None, difficulty=None):
    initial_users = initial_users or {}
    model = user_config.get("model") or os.environ.get("OMNIARL_USER_MODEL")
    if not model:
        raise ValueError("Set OMNIARL_USER_MODEL or pass --user-model")
    cache_path = output_dir / "initial_users.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if not isinstance(cache, dict):
        raise ValueError("Initial user cache must be a JSON object")
    prepared = []
    # Sequential preparation makes each successful initial reply durable before the next call.
    # Runtime rollouts are asynchronous and have their own bounded concurrency.
    for task in tasks:
        key = str(task["global_id"])
        identity = {"task_sha256": task_fingerprint(task), "model": model,
                    "prompt_sha256": digest(user_messages(task, difficulty))}
        if key in initial_users:
            raw = initial_users[key]
        elif key in cache:
            if any(cache[key].get(k) != v for k, v in identity.items()):
                raise ValueError(f"Initial user cache for task {key} belongs to another task/model/prompt")
            raw = cache[key]["raw_reply"]
        else:
            messages = user_messages(task, difficulty)
            async with UserSimulator(messages, user_config) as simulator:
                raw, _ = await simulator.reply(messages, initial=True)
        result = normalize_task(attach_initial_user(task, raw, model, difficulty))
        cache[key] = {**identity, "raw_reply": raw}
        write_json(cache_path, cache)
        prepared.append(result)
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Complete Omnia DAG tasks, including executable environments")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--non-conversation-input", type=Path, action="append", default=[])
    parser.add_argument("--initial-users", type=Path, help="Optional JSON mapping global_id to a real initial user reply")
    parser.add_argument("--user-model", default=os.environ.get("OMNIARL_USER_MODEL"))
    parser.add_argument("--user-base-url", default=os.environ.get("OMNIARL_USER_BASE_URL"))
    parser.add_argument("--difficulty", type=Path, help="Native Omnia user difficulty JSON configuration")
    parser.add_argument("--limit", type=int, help="Explicitly prepare only the first N conversation tasks")
    args = parser.parse_args()
    tasks = load_tasks(args.input)
    if any(t.get("interaction_mode") == "conversation" for t in tasks):
        raise ValueError("--input must contain source tasks, not already prepared conversational tasks")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        tasks = tasks[:args.limit]
    non_conversation = load_tasks(args.non_conversation_input) if args.non_conversation_input else []
    if any(t.get("interaction_mode") == "conversation" for t in non_conversation):
        raise ValueError("--non-conversation-input contains conversational tasks")
    identifiers = [str(t["global_id"]) for t in tasks + non_conversation]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate task IDs across sources")
    if (args.output_dir / "train.json").exists():
        raise FileExistsError("Use a new output directory; existing train.json is never overwritten")
    initial_users = json.loads(args.initial_users.read_text()) if args.initial_users else {}
    if not isinstance(initial_users, dict):
        raise ValueError("--initial-users must be an object keyed by global_id")
    difficulty = json.loads(args.difficulty.read_text()) if args.difficulty else None
    config = {"model": args.user_model, "base_url": args.user_base_url}
    conversation = asyncio.run(prepare(tasks, args.output_dir, config, initial_users, difficulty))
    combined = conversation + non_conversation
    counts = dict(Counter(t.get("interaction_mode", "non_conversation") for t in combined))
    manifest = {
        "task_count": len(combined), "interaction_counts": counts,
        "selection": "All structurally valid supplied tasks; explicit --limit only; no teacher-success filter",
        "conversation_limit": args.limit, "user_model": args.user_model,
        "validation": "No held-out split is claimed; audit environment/SFT overlap separately.",
        "source_files": [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in [args.input, *args.non_conversation_input]],
        "tasks": [{"global_id": str(t["global_id"]), "task_sha256": task_fingerprint(t),
                   "interaction_mode": t.get("interaction_mode", "non_conversation")} for t in combined],
    }
    write_json(args.output_dir / "train.json", combined)
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"task_count": len(combined), "interaction_counts": counts,
                      "output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
