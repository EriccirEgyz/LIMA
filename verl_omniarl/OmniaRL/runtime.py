"""Locate the native OmniaBench runtime without installing another verl."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


def runtime_path() -> Path:
    default = Path(__file__).resolve().parents[2] / "OmniaBench" / "evaluation"
    evaluation = Path(os.environ.get("OMNIABENCH_EVALUATION_ROOT", str(default))).resolve()
    runtime = evaluation / "runtime"
    if not (runtime / "omniabench_env" / "rl_non_conv_env.py").is_file():
        raise FileNotFoundError(f"OmniaBench runtime missing: {runtime}; set OMNIABENCH_EVALUATION_ROOT")
    return runtime


def load_runtime() -> Path:
    runtime = runtime_path()
    for path in (runtime.parent, runtime):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return runtime


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + "\n")
    temporary.replace(path)
