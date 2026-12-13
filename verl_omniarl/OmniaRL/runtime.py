"""Shared OmniaBench runtime, API retry helpers and evidence serialization."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from email.utils import mktime_tz, parsedate_tz
from pathlib import Path


class JudgeError(RuntimeError):
    """Invalid judgement; keep this class importable when Ray transfers errors."""

    def __init__(self, message, attempt_logs=None):
        super().__init__(message)
        self.attempt_logs = attempt_logs or []


def retry_after_seconds(value) -> float:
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


def retry_delay_seconds(attempt: int, retry_after: float) -> float:
    """Back off after a failed request (numbered from 1), respecting the server's minimum wait."""
    backoff = min(5 * 2 ** (attempt - 1), 60) * random.uniform(0.8, 1.0)
    return max(retry_after, backoff)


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


def json_compatible(value):
    """Copy environment evidence into JSON types without truncating nested state.

    Follow native OmniaBench's representations: string keys, sorted sets,
    callable descriptions and repr() for dates/other objects. Preserve the
    existing array/scalar conversions. Reject cycles and key collisions
    instead of silently dropping evidence. Never mutate the live environment.
    """
    active = set()

    def convert(item, path):
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        identity = id(item)
        if identity in active:
            raise ValueError(f"Circular reference at {path}")
        active.add(identity)
        try:
            if isinstance(item, dict):
                result = {}
                for key, child in item.items():
                    name = str(key)
                    if name in result:
                        raise ValueError(f"JSON key collision at {path}[{name!r}]")
                    result[name] = convert(child, f"{path}[{name!r}]")
                return result
            if isinstance(item, (list, tuple, set, frozenset)):
                sequence = sorted(item, key=str) if isinstance(item, (set, frozenset)) else item
                return [convert(child, f"{path}[{index}]") for index, child in enumerate(sequence)]
            if hasattr(item, "tolist") or hasattr(item, "item"):
                return convert(json_default(item), path)
            if callable(item):
                module = str(getattr(item, "__module__", "") or "")
                name = str(getattr(item, "__name__", "") or getattr(item, "__qualname__", "")
                           or type(item).__name__)
                return f"<callable:{module}.{name}>".strip(".")
            return repr(item)
        finally:
            active.remove(identity)

    return convert(value, "$")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_compatible(value), ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)
