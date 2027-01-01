"""Rebuild and verify LIMA RL2. Run from verl_omniarl with python -m OmniaRL.rl2_data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from OmniaRL.runtime import digest
from OmniaRL.tasks import load_tasks, normalize_task, task_fingerprint
from OmniaRL.user_simulator import attach_initial_user, user_messages

SELECTION = json.loads(Path(__file__).with_name("rl2_selection.json").read_bytes())
SOURCES = {"route4": ("non_conversation.json", 86), "route1": ("conversation.json", 140)}
FS_TASKS = {672, 685, 686, 694, 698, 700, 704, 706}
USER_MODEL = "deepseek-v4.1-flash"
RL1_CACHE_SHA = "519022bae0d61016d8d9c2c2345305c8ce29ad9ae26cc7ffe334c9900100e3e9"
SFT_REPO = "YizhiGao/Qwen3-8B-DAGS95-SPBench32-SFT-32K"
SFT_REVISION = "14f846d1a9aba148c2ed79b4e01becd209096712"
SFT_SHA = "06c80fa76cfef176eb37c48b2db4474c60a957369f850b0fdf7e12f03ead3d11"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def save_once(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"Refusing to replace a different file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def ensure_file(root, filename, download, *, model=False):
    path = root / filename
    if not path.is_file() and download:
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=SFT_REPO if model else SELECTION["dataset"],
            repo_type="model" if model else "dataset",
            revision=SFT_REVISION if model else SELECTION["revision"],
            filename=filename, local_dir=str(root), token=False,
        )
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Check the cache path or use --download in a new cache.")
    return path


def check_model(root, download=False):
    names = [
        "added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json",
        "merges.txt", "model.safetensors.index.json", "special_tokens_map.json",
        "tokenizer.json", "tokenizer_config.json", "vocab.json",
    ] + [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    files = [ensure_file(root, n, download, model=True) for n in sorted(names)]
    require(sum(p.stat().st_size for p in files) == 16397433724, "SFT checkpoint-11 size mismatch")
    hashes = "".join(f"{sha(p)}  {p.name}\n" for p in files)
    require(hashlib.sha256(hashes.encode()).hexdigest() == SFT_SHA, "Wrong SFT checkpoint-11")
    print("SFT checkpoint-11 verified", SFT_REVISION, flush=True)


def selected_ids(route):
    """Map global_id to [confirmed passes, passes including unknowns]. Never count unknowns as failures."""
    ids = {}
    for bounds, group in SELECTION["sources"][route]["ids_by_pass_interval"].items():
        low, high = map(int, bounds.split("-"))
        require(1 <= low <= high <= 4, f"Invalid RL2 interval {bounds}")
        for gid in group:
            require(gid not in ids, f"Duplicate {route} ID {gid}")
            ids[gid] = (low, high)
    require(len(ids) == SOURCES[route][1], f"Wrong {route} selection size")
    return ids


def build(raw_root, pool, download=False):
    pending = {}
    for route, (name, _) in SOURCES.items():
        spec = SELECTION["sources"][route]
        path = ensure_file(raw_root, f"routes/{route}.json", download)
        require(sha(path) == spec["source_sha256"], f"Wrong pinned source: {path}")
        rows = json.loads(path.read_bytes())
        require(len(rows) == len({int(t["global_id"]) for t in rows}) == spec["available"],
                f"{route} source count or ID mismatch")
        ids = selected_ids(route)
        chosen = [t for t in rows if int(t["global_id"]) in ids]
        require(len(chosen) == len(ids), f"{route} missing selected IDs")
        if route == "route1":
            # Keep fs_inputs, never restore snapshots containing task results.
            for t in chosen:
                if int(t["global_id"]) in FS_TASKS:
                    del t["fs_runtime_bootstrap"]
            require(Counter(t["lang"] for t in chosen) == {"cn": 100, "en": 40}, "Wrong Route1 languages")
        payload = encode(chosen)
        require(hashlib.sha256(payload).hexdigest() == spec["output_sha256"], f"{name} reconstruction failed")
        pending[name] = payload
    for name, payload in pending.items():
        save_once(pool / name, payload)
    save_once(pool / "selection_rl2.json", encode(SELECTION))
    print("RL2 sources verified: 86 DAG-S + 140 Route1", flush=True)


def check_sources(pool):
    for route, (name, _) in SOURCES.items():
        require(sha(pool / name) == SELECTION["sources"][route]["output_sha256"], f"Wrong {name}")
    require(json.loads((pool / "selection_rl2.json").read_bytes()) == SELECTION, "Wrong RL2 selection")


def seed_cache(pool):
    cache = pool / "initial_users.json"
    chat = load_tasks(pool / "conversation.json")
    ids = {str(t["global_id"]) for t in chat}
    if cache.exists():
        require(set(json.loads(cache.read_bytes())) <= ids, "Unexpected IDs in RL2 initial user cache")
        return
    old = os.environ.get("RL1_INITIAL_USERS")
    matching = {}
    if old and Path(old).is_file() and sha(Path(old)) == RL1_CACHE_SHA:
        prior = json.loads(Path(old).read_bytes())
        require(len(ids & prior.keys()) == 25, "Unexpected overlap with RL1")
        for t in chat:
            gid = str(t["global_id"])
            rec = prior.get(gid)
            if not rec or rec.get("model") != USER_MODEL or rec.get("task_sha256") != task_fingerprint(t):
                continue
            if rec.get("prompt_sha256") != digest(user_messages(t)):
                continue
            normalize_task(attach_initial_user(t, rec["raw_reply"], USER_MODEL))
            matching[gid] = rec
    elif old:
        print("RL1 cache missing or not the verified RL1 version. No reuse.", flush=True)
    save_once(pool / "initial_user_provenance.json", encode({"reused_rl1_ids": sorted(matching)}))
    save_once(cache, encode(matching))
    print(f"Reused {len(matching)} first replies. Need {len(ids) - len(matching)} new replies.", flush=True)


def prepare(pool):
    check_sources(pool)
    require(os.environ.get("OMNIARL_USER_MODEL") == USER_MODEL, f"Expected {USER_MODEL}")
    if not (pool / "train.json").exists():
        seed_cache(pool)
        subprocess.run([
            sys.executable, "-B", "-m", "OmniaRL.prepare_dialogue",
            "--input", str(pool / "conversation.json"),
            "--non-conversation-input", str(pool / "non_conversation.json"),
            "--output-dir", str(pool),
        ], check=True)
    verify(pool)


def check_ids(rows):
    require(len(rows) == 226, f"RL2 needs exactly 226 tasks, got {len(rows)}")
    for route, (filename, _) in SOURCES.items():
        mode = filename.removesuffix(".json")
        actual = {int(t["global_id"]) for t in rows if t.get("interaction_mode", "non_conversation") == mode}
        require(actual == set(selected_ids(route)), f"Incorrect {mode} IDs or interaction mode")


def verify(pool):
    """Reconstruct each expected training row, including its frozen first user turn."""
    check_sources(pool)
    train = pool / "train.json"
    check_ids(json.loads(train.read_bytes()))
    tasks = load_tasks(train)
    sources = load_tasks([pool / "conversation.json", pool / "non_conversation.json"])
    manifest = json.loads((pool / "manifest.json").read_bytes())
    cache = json.loads((pool / "initial_users.json").read_bytes())
    require(manifest["user_model"] == USER_MODEL and manifest["task_count"] == 226, "Wrong training manifest")
    hashes = {Path(t["path"]).name: t["sha256"] for t in manifest["source_files"]}
    require(hashes == {name: sha(pool / name) for name, _ in SOURCES.values()}, "Wrong manifest source hashes")
    require(set(cache) == {str(gid) for gid in selected_ids("route1")}, "Wrong cached user IDs")
    for src, t, record in zip(sources, tasks, manifest["tasks"], strict=True):
        gid = str(src["global_id"])
        require(str(t["global_id"]) == gid == str(record["global_id"]), f"Order mismatch at {gid}")
        if gid in cache:
            u = cache[gid]
            require(u["model"] == USER_MODEL and u["task_sha256"] == task_fingerprint(src)
                    and u["prompt_sha256"] == digest(user_messages(src)), f"Stale user reply for {gid}")
            src = normalize_task(attach_initial_user(src, u["raw_reply"], USER_MODEL))
        require(task_fingerprint(src) == task_fingerprint(t) == record["task_sha256"], f"Modified task {gid}")
    print("Verified 226 tasks, 140 frozen first replies. train.json SHA256", sha(train), flush=True)
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "model", "prepare", "verify"))
    parser.add_argument("--download", action="store_true", help="Download missing pinned files (build/model only)")
    args = parser.parse_args()
    if args.download and args.action not in ("build", "model"):
        parser.error("--download only applies to build/model")
    if args.action == "model":
        check_model(Path(os.environ["MODEL_PATH"]), args.download)
        return
    pool = Path(os.environ["POOL"])
    if args.action == "build":
        build(Path(os.environ["RAW_ROOT"]), pool, args.download)
    elif args.action == "prepare":
        prepare(pool)
    else:
        verify(pool)


if __name__ == "__main__":
    main()
