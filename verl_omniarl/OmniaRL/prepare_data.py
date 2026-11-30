"""Prepare complete tasks, retaining all tasks regardless of teacher rollout scores."""

import argparse
import hashlib
import json
from pathlib import Path

from OmniaRL.runtime import digest, write_json
from OmniaRL.tasks import load_tasks, task_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--restore-source", type=Path)
    parser.add_argument("--source-url", default="")
    parser.add_argument("--source-revision", default="")
    parser.add_argument("--expected-count", type=int, default=200)
    args = parser.parse_args()
    payload = args.input.read_bytes()
    tasks = load_tasks(args.input)
    if len(tasks) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} tasks, got {len(tasks)}")
    manifest = {
        "source_url": args.source_url, "source_revision": args.source_revision,
        "source_sha256": hashlib.sha256(payload).hexdigest(), "task_count": len(tasks),
        "selection": "All structurally valid source tasks; no teacher-success filtering",
        "validation": "No held-out split is claimed. route4 is training data.",
        "tasks": [{"global_id": str(t["global_id"]), "task_sha256": task_fingerprint(t),
                   "env_id": t["env_id"], "env_class_name": t["env_class_name"],
                   "env_code_sha256": digest(t["env_item"]["env_class_code"])} for t in tasks],
    }
    if args.restore_source:
        if args.restore_source.exists() and args.restore_source.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite a different task source: {args.restore_source}")
        args.restore_source.parent.mkdir(parents=True, exist_ok=True)
        args.restore_source.write_bytes(payload)
    write_json(args.output_dir / "train.json", json.loads(payload))
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
