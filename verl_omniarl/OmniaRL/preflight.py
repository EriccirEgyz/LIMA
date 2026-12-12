"""CPU-only schema, prompt, source and isolated native environment checks."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

from OmniaRL.env import AsyncEnvSession
from OmniaRL.runtime import write_json
from OmniaRL.tasks import load_tasks, prompt_tokens
from OmniaRL.train import check_source


async def inspect_environments(tasks, runtime_root: str, concurrency: int):
    semaphore = asyncio.Semaphore(concurrency)

    async def inspect(task):
        async with semaphore:
            try:
                async with AsyncEnvSession(task, runtime_root, seed=42) as session:
                    before = await session.request("snapshot")
                    # Exercise native conversation termination without calling a user API.
                    response = {"user_response": "###STOP###"} if task.get("interaction_mode") == "conversation" else {}
                    result = await session.request("finish", content="Task Completed", **response)
                    after = await session.request("snapshot")
                    if not result["terminated"] or before["final_state"] != after["final_state"]:
                        raise RuntimeError("Native final-response termination changed environment state")
                return {"global_id": str(task["global_id"]), "ok": True,
                        "interaction_mode": task.get("interaction_mode", "non_conversation")}
            except Exception as exc:
                return {"global_id": str(task["global_id"]), "ok": False,
                        "error": f"{type(exc).__name__}: {exc}"}

    return await asyncio.gather(*(inspect(task) for task in tasks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-prompt-length", type=int, default=16384)
    parser.add_argument("--max-response-length", type=int, default=24576)
    parser.add_argument("--reset-limit", type=int, default=3, help="0 skips native resets; -1 checks all tasks")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    from transformers import AutoConfig, AutoTokenizer

    source = check_source()
    tasks = load_tasks(args.tasks)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model_config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    lengths = [len(prompt_tokens(tokenizer, task, {"enable_thinking": True})) for task in tasks]
    overlong = [{"global_id": str(task["global_id"]), "prompt_tokens": length}
                for task, length in zip(tasks, lengths, strict=True) if length > args.max_prompt_length]
    selected = tasks if args.reset_limit < 0 else tasks[:args.reset_limit]
    checks = asyncio.run(inspect_environments(selected, args.runtime_root, args.concurrency))
    context_ok = args.max_prompt_length + args.max_response_length <= model_config.max_position_embeddings
    report = {
        "verl_source": source, "model": str(Path(args.model).resolve()), "task_count": len(tasks),
        "interaction_counts": dict(Counter(t.get("interaction_mode", "non_conversation") for t in tasks)),
        "env_id_count": len({task["env_id"] for task in tasks}),
        "prompt_tokens": {"min": min(lengths), "median": sorted(lengths)[len(lengths) // 2], "max": max(lengths)},
        "model_context": model_config.max_position_embeddings, "configured_context_ok": context_ok,
        "overlong_tasks": overlong, "environment_checks": checks,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "sglang", "transformers", "flash-attn", "ray", "uvicorn")},
        "paid_api_calls": 0, "model_weights_loaded": False, "optimizer_updates": 0,
    }
    report["ok"] = not overlong and context_ok and all(item["ok"] for item in checks)
    if args.report:
        write_json(args.report, report)
    print(json.dumps({**report, "environment_checks": {"count": len(checks),
                     "failed": [item for item in checks if not item["ok"]]}}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
