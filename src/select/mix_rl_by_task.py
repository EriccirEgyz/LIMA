#!/usr/bin/env python3
"""Mix complete OmniaBench tasks from all four routes before GRPO rollouts."""

import argparse
import ast
import hashlib
import json
import os
import platform
import random
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


DOMAIN_MAP = Path(__file__).resolve().parents[2] / "OmniaBench/evaluation/data/task_domain_map.json"
MODES = {
    "route4": "non_conversation",  # DAG-S
    "route1": "conversation",
    "route2": "non_conversation",  # Solver
    "route3": "non_conversation",  # Program
}


def read_pool(path, *, allow_infinity=False):
    def parse_constant(value):
        # Some Route3 initial states use Infinity for effects without a time limit.
        if allow_infinity and value == "Infinity":
            return float("inf")
        raise ValueError(f"非法 JSON 数值 {value}")

    raw = path.read_bytes()
    try:
        rows = json.loads(raw, parse_constant=parse_constant)
    except ValueError as exc:
        raise ValueError(f"{path} 的 JSON 无效，{exc}") from exc
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} 必须是任务对象组成的 JSON 数组")
    return rows, hashlib.sha256(raw).hexdigest()


def check_exportable(task):
    """Training files are strict JSON, including in dry-run checks."""
    try:
        json.dumps(task, allow_nan=False, ensure_ascii=False)
    except ValueError as exc:
        gid = task["global_id"]
        raise ValueError(f"global_id={gid} 含有非有限数值，无法导出为标准 JSON。"
                         f"请核对源任务或指定 --exclude-global-id {gid}") from exc


def load_routes():
    registry, registry_hash = read_pool(DOMAIN_MAP)
    if any(not row.get("route") or row.get("global_id") is None for row in registry):
        raise ValueError(f"{DOMAIN_MAP} 缺少 route 或 global_id")
    routes = {str(row["global_id"]): row["route"] for row in registry}
    if len(routes) != len(registry):
        raise ValueError(f"{DOMAIN_MAP} 包含重复 global_id")
    return routes, registry_hash


def prepare_program_task(task, where):
    """Supply the metadata missing from the official flat Route3 source."""
    verifier = task.get("verifier_code")
    if not isinstance(verifier, str) or not verifier.strip() or task.get("ground_truth_answer") is None:
        raise ValueError(f"{where} 的 Program 任务缺少 verifier_code 或 ground_truth_answer")
    task = task.copy()
    env = task.get("env_item", {})
    if not (env.get("env_class_name") or task.get("env_class_name")):
        # Match the runtime's last class rule without executing environment code.
        code = env.get("env_class_code", task.get("env_class_code"))
        try:
            classes = [node.name for node in ast.parse(code).body if isinstance(node, ast.ClassDef)]
        except (TypeError, SyntaxError, ValueError) as exc:
            raise ValueError(f"{where} 无法解析 Program 环境代码") from exc
        if not classes:
            raise ValueError(f"{where} 未找到 Program 环境类")
        task["env_class_name"] = classes[-1]
    if not task.get("lang"):
        suffix = str(task["task_id"]).rsplit("_", 1)[-1]
        task["lang"] = suffix if suffix in ("cn", "en") else "en"
    return task


def check_task(task, routes, where):
    """Validate a complete source task and return the row to keep in the pool."""
    gid = str(task.get("global_id"))
    route = routes.get(gid)
    if route not in MODES:
        raise ValueError(f"{where} 的 global_id={gid} 不在官方 Route1–Route4 名单中")
    if task.get("route", route) != route:
        raise ValueError(f"{where} 的 route 与官方 global_id={gid} 不符")
    # prepare_dialogue accepts bare Route1 tasks and marks them only after
    # freezing the first reply. Single-turn sources may carry their explicit mode.
    if "initial_user_message" in task or "user_simulator" in task:
        raise ValueError(f"{where} 请使用准备首句前的原始任务")
    if "interaction_mode" in task and (route == "route1" or task["interaction_mode"] != MODES[route]):
        raise ValueError(f"{where} 请使用准备首句前的原始任务，检查 interaction_mode 和用户模拟字段")
    if (task.get("task_id") is None or task.get("env_id") is None
            or not isinstance(task.get("task"), str) or not task["task"].strip()
            or not isinstance(task.get("init_config"), dict)
            or not isinstance(task.get("rubrics"), list) or not task["rubrics"]):
        raise ValueError(f"{where} 缺少完整任务、初始状态或 rubrics")
    env = task.get("env_item", {})
    if not isinstance(env, dict):
        raise ValueError(f"{where} 的 env_item 必须是对象")
    if route == "route3":
        task = prepare_program_task(task, where)
    tools = env.get("tools", task.get("candidate_tools", task.get("tools")))
    code = env.get("env_class_code", task.get("env_class_code"))
    if (not isinstance(code, str) or not code.strip()
            or not env.get("env_class_name", task.get("env_class_name"))
            or not isinstance(tools, list) or not tools):
        raise ValueError(f"{where} 缺少环境代码、类名或工具表")
    return task


def prepare_mixture(sources, seed, exclude_ids=()):
    routes, registry_hash = load_routes()
    excluded_ids = {str(gid) for gid in exclude_ids}
    groups = {mode: [] for mode in MODES.values()}
    summaries, shortages = [], []
    files, seen = set(), {}
    for filename, count_text in sources:
        path = Path(filename).expanduser().resolve(strict=True)
        if path.suffix != ".json" or not path.is_file():
            raise ValueError(f"来源必须是 .json 文件，收到 {path}")
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in files:
            raise ValueError(f"重复的输入文件（含软链或硬链） {path}")
        files.add(identity)
        try:
            count = int(count_text)
        except ValueError:
            raise ValueError(f"{path} 的题数必须是正整数") from None
        if count < 1:
            raise ValueError(f"{path} 的题数必须是正整数")
        tasks, sha256 = read_pool(path, allow_infinity=True)
        order, excluded = [], []
        for index, task in enumerate(tasks):
            where = f"{path}[{index}]"
            tasks[index] = check_task(task, routes, where)
            gid = str(task["global_id"])
            if gid in seen:
                raise ValueError(f"{where} 与 {seen[gid]} 重复 global_id={gid}")
            seen[gid] = where
            if gid in excluded_ids:
                excluded.append({"source_index": index, "global_id": task["global_id"], "reason": "manual_exclusion"})
            else:
                check_exportable(tasks[index])
                order.append(index)
        if count > len(order):
            shortages.append(f"{path} 请求 {count} 题，可用 {len(order)} 题，缺 {count - len(order)} 题")
            continue

        # Match mix_sft_by_trajectory.py. Quotas take nested prefixes of a
        # separate permutation for each source. Paths never enter the seed.
        random.Random(seed).shuffle(order)
        selected, counts = [], Counter()
        for index in sorted(order[:count]):
            task = tasks[index]
            route = routes[str(task["global_id"])]
            mode = MODES[route]
            selected.append({"source_index": index, "global_id": task["global_id"],
                             "route": route, "mode_index": len(groups[mode])})
            counts[mode] += 1
            groups[mode].append(task)
        summaries.append({"path": str(path), "sha256": sha256, "available_tasks": len(order), "excluded": excluded,
                          "selected_tasks": count, "interaction_counts": dict(counts), "selected": selected})
    if excluded_ids - seen.keys():
        raise ValueError(f"指定排除的 global_id 未出现在源任务中：{sorted(excluded_ids - seen.keys())}")
    if shortages:
        raise ValueError("\n".join(shortages))
    total = sum(map(len, groups.values()))
    for source in summaries:
        source["task_fraction"] = source["selected_tasks"] / total
    report = {
        "format_version": 1, "seed": seed, "python_version": platform.python_version(),
        "sampling": "Per-source Random(seed).shuffle, take prefix, restore input order within each mode",
        "domain_map": {"path": str(DOMAIN_MAP), "sha256": registry_hash},
        "route_modes": MODES, "sources": summaries,
        "total_tasks": total,
        "interaction_counts": {mode: len(tasks) for mode, tasks in groups.items()},
    }
    return groups, report


def output_files(groups, out, split_dir):
    if split_dir is not None:
        root = split_dir.expanduser().absolute()
        files = {root / f"{mode}.json": tasks for mode, tasks in groups.items() if tasks}
        return files, root / "mixture.json"
    path = out.expanduser().absolute()
    # A grouped object cannot be mistaken for a ready-to-train array in which
    # a raw Route1 task would expose its private objective as a public question.
    return {path: groups}, path.with_suffix(".mixture.json")


def write_outputs(files, report_path, report, *, indent=None):
    paths = [*files, report_path]
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(f"拒绝覆盖已有输出（含软链） {path}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with ExitStack() as stack:
            streams = {}
            for path in paths:
                streams[path] = stack.enter_context(path.open("x", encoding="utf-8", newline="\n" if indent else None))
                created.append(path)
            report["outputs"] = []
            for path, value in files.items():
                json.dump(value, streams[path], ensure_ascii=False, allow_nan=False, indent=indent)
                streams[path].write("\n")
                streams[path].flush()
                sha = hashlib.sha256()
                with path.open("rb") as data:
                    for chunk in iter(lambda: data.read(1024 * 1024), b""):
                        sha.update(chunk)
                report["outputs"].append({"path": str(path), "sha256": sha.hexdigest()})
            json.dump(report, streams[report_path], ensure_ascii=False, indent=2)
            streams[report_path].write("\n")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description="按题数混合 OmniaBench 的 DAG-S、Route1、Solver 和 Program 完整 RL 任务")
    parser.add_argument("--source", action="append", nargs=2, required=True, metavar=("TASK_JSON", "COUNT"),
                        help="源任务 JSON、所需题数。可重复，无放回抽样")
    parser.add_argument("--seed", type=int, default=42, help="各来源独立使用的随机种子（默认 42）")
    parser.add_argument("--exclude-global-id", type=int, action="append", default=[],
                        help="抽样前排除指定 ID，可重复。混合已筛选的题集时无需再排除")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="按交互模式分组的混合 JSON，另存 .mixture.json")
    output.add_argument("--split-dir", type=Path, help="按交互模式分别写 JSON，供 OmniaRL.prepare_dialogue 使用")
    parser.add_argument("--dry-run", action="store_true", help="仅校验、抽样和打印统计，不创建目录或文件")
    args = parser.parse_args(argv)
    if not args.dry_run and args.out is None and args.split_dir is None:
        parser.error("请指定 --out 或 --split-dir，或用 --dry-run 预览")
    try:
        if args.out is not None and args.out.suffix != ".json":
            raise ValueError("--out 必须以 .json 结尾")
        groups, report = prepare_mixture(args.source, args.seed, args.exclude_global_id)
        print(f"seed={args.seed}，按完整任务无放回抽样")
        print("来源\t可用\t选中\t题数占比")
        for source in report["sources"]:
            print(f"{source['path']}\t{source['available_tasks']}\t{source['selected_tasks']}"
                  f"\t{source['task_fraction']:.2%}")
        print(f"共 {report['total_tasks']} 题，单轮 {len(groups['non_conversation'])} 题，"
              f"多轮 {len(groups['conversation'])} 题。未生成用户首句。")
        if args.dry_run:
            print("[dry-run] 未写文件。")
        else:
            files, report_path = output_files(groups, args.out, args.split_dir)
            write_outputs(files, report_path, report)
            for path in [*files, report_path]:
                print(f"[写出] {path}")
        return 0
    except (ValueError, OSError) as exc:
        print(f"错误 {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
