#!/usr/bin/env python3
"""按教师 7 次 rollout 的满分次数筛选完整 RL 源任务，保留各来源原序。

在 LIMA 根目录预览或写出第一阶段题集：
    python3 -B src/select/select_rl_by_difficulty.py --dry-run
    python3 -B src/select/select_rl_by_difficulty.py \
        --split-dir data/rl/omni_mixed/dag_s86_route1_140_pass7_1to4

单独预览 Solver 或复现剔除环境异常题后的 Program 题集：
    python3 -B src/select/select_rl_by_difficulty.py --domain solver --dry-run
    python3 -B src/select/select_rl_by_difficulty.py --domain program --exclude-global-id 2000019 --dry-run

用 --train-dir 保存单轮任务数组 train.json 和筛选清单 manifest.json。
可重复传入 --source TASK_JSON PASS7_JSON_OR_DIR 替换默认来源。请提供完整源题库及其配套汇总。
不抽样、不剔除 SFT 已见题、不生成首句。分组文件供 OmniaRL.prepare_dialogue 使用。
"""

import argparse
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path

from mix_rl_by_task import (DOMAIN_MAP, MODES, check_exportable, check_task, load_routes,
                            output_files, read_pool, write_outputs)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "traj"))
from summarize_task_passes import TOL, iter_entries

DATA = Path(__file__).resolve().parents[2] / "data"
DEFAULT_POOLS = {
    "dag_s": (DATA / "rl/dag_s/train.json", DATA / "trajectories/dag_s/full_glm_pass7"),
    "route1": (DATA / "rl/route1/route1_ready.json", DATA / "trajectories/spbench_route1/glm_pass7"),
}
DEFAULT_SOURCES = tuple(DEFAULT_POOLS.values())
RAW_ROUTES = {"solver": "route2", "program": "route3"}
K = 7


def domain_source(domain):
    """Use the same task-file precedence as the Solver and Program launchers."""
    if domain in DEFAULT_POOLS:
        return DEFAULT_POOLS[domain]
    variable = f"{domain.upper()}_TASKS"
    filename = RAW_ROUTES[domain] + ".json"
    tasks = DOMAIN_MAP.parent / "routes" / filename
    override = os.getenv(variable)
    if override:
        tasks = Path(override)
    elif not tasks.is_file():
        cache = DATA.parent / "../../../one_eval/One-Eval/cache/external_repos/OmniaBench"
        matches = list(cache.glob(f"*/repo/evaluation/data/routes/{filename}"))
        if len(matches) != 1:
            raise ValueError(f"无法唯一定位 {filename}，请设置 {variable} 或使用 --source")
        tasks = matches[0]
    return tasks, DATA / "trajectories" / domain / "full_glm_pass7"


def aggregate_path(value):
    path = Path(value).expanduser().resolve(strict=True)
    if path.is_dir():
        # A resumed run may have several sets of shards. Only the aggregate is complete.
        matches = sorted(path.glob("*_passk7.json"))
        if not matches:
            raise ValueError(f"{path} 尚无 *_passk7.json，请等待 rollout 完成并生成最终汇总。不会使用未合并的分片。")
        if len(matches) != 1:
            raise ValueError(f"{path} 下发现 {len(matches)} 份 *_passk7.json，请指定唯一的汇总文件")
        path = matches[0]
    if not path.is_file() or path.suffix != ".json":
        raise ValueError(f"请使用 pass7 汇总 JSON，收到 {path}")
    return path


def task_key(task):
    return str(task["global_id"]), str(task["task_id"])


def sample_score(sample, kind, gid):
    """Use only the route's evaluator. Missing judgements never become fallback zeros."""
    result = sample.get(f"{kind}_eval")
    if sample.get("result_status") != "completed" or not isinstance(result, dict):
        return None
    if kind == "verifier":
        valid = result.get("parse_success") is True and result.get("verify_success") is True
        score = result.get("score")
    else:
        meta = result.get("judge_meta")
        valid = isinstance(meta, dict) and meta.get("parse_success") is True
        score = result.get("avg_result")
    if not valid or score is None:
        return None
    reward = sample.get(f"{kind}_reward")
    if (type(score) not in (float, int) or not 0 <= score <= 1
            or type(reward) not in (float, int) or score != reward):
        raise ValueError(f"global_id={gid} 第 {sample['sample_idx']} 次 {kind} 评分无效或不一致")
    return score


def pass_interval(group, task, route):
    gid, tid = task_key(task)
    kind = "verifier" if route == "route3" else "rubric"
    samples = group["samples"]
    indices = [s["sample_idx"] for s in samples]
    if (group["k"] != K or any(type(i) is not int for i in indices)
            or sorted(indices) != list(range(1, K + 1))):
        raise ValueError(f"global_id={gid} 必须包含编号 1 至 7 的七条独立记录")
    if str(group["task_id"]) != tid or task_key(group["task_info"]) != (gid, tid):
        raise ValueError(f"global_id={gid} 的汇总任务 ID 不一致")

    passed, unknown, scores = [], [], [None] * K
    for sample in samples:
        index = sample["sample_idx"]
        if task_key(sample["task_info"]) != (gid, tid):
            raise ValueError(f"global_id={gid} 第 {index} 次任务 ID 不一致")
        score = sample_score(sample, kind, gid)
        scores[index - 1] = score
        if score is None:
            unknown.append(index)
        elif abs(score - 1.0) < TOL:
            passed.append(index)

    if len(unknown) < K and group["task"] != task["task"]:
        raise ValueError(f"global_id={gid} 的 rollout 与源任务题干不一致")
    if group["pass_k_summary"][f"{kind}_pass_count"] != len(passed):
        raise ValueError(f"global_id={gid} 的逐次 {kind} 满分数与汇总不符")
    return {
        "score_source": kind,
        "sample_scores": scores,
        "pass_count": len(passed),
        "max_possible_passes": len(passed) + len(unknown),
        "pass_sample_indices": sorted(passed),
        "unknown_sample_indices": sorted(unknown),
    }


class HashedReader:
    """Hash the same UTF-8 bytes consumed by the trajectory reader in a single pass."""

    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()

    def read(self, size):
        text = self.stream.read(size)
        self.sha.update(text.encode("utf-8"))
        return text


def read_labels(path, tasks, routes):
    by_id = {str(t["global_id"]): t for t in tasks}
    labels = {}
    # Trajectory snapshots can contain Infinity. Validate scores and exported tasks separately.
    with path.open(encoding="utf-8", newline="") as stream:
        reader = HashedReader(stream)
        for group in iter_entries(reader, chunk_size=8 * 1024 * 1024):
            gid = str(group["task_info"]["global_id"])
            if gid not in by_id or gid in labels:
                raise ValueError(f"{path} 中有多余或重复的 global_id={gid}")
            labels[gid] = pass_interval(group, by_id[gid], routes[gid])
    missing = by_id.keys() - labels.keys()
    if missing:
        raise ValueError(f"{path} 缺少 {len(missing)} 道题的汇总，前五个 ID 为 {sorted(missing)[:5]}")
    return labels, reader.sha.hexdigest()


def prepare_pool(sources, minimum, maximum, exclude_ids=()):
    if not 0 <= minimum <= maximum <= K:
        raise ValueError("需要满足 0 <= min-passes <= max-passes <= 7")
    routes, registry_hash = load_routes()
    excluded_ids = {str(gid) for gid in exclude_ids}
    groups = {mode: [] for mode in MODES.values()}
    seen, summaries = set(), []
    for task_file, rollout_file in sources:
        path = Path(task_file).expanduser().resolve(strict=True)
        aggregate = aggregate_path(rollout_file)
        tasks, task_hash = read_pool(path, allow_infinity=True)
        for i, task in enumerate(tasks):
            tasks[i] = check_task(task, routes, f"{path}[{i}]")
            gid = str(task["global_id"])
            if gid in seen:
                raise ValueError(f"{path}[{i}] 重复 global_id={gid}")
            seen.add(gid)
        labels, rollout_hash = read_labels(aggregate, tasks, routes)
        selected, excluded = [], []
        counts = Counter()
        for i, task in enumerate(tasks):
            gid = str(task["global_id"])
            route = routes[gid]
            mode = MODES[route]
            label = labels[gid]
            low, high = label["pass_count"], label["max_possible_passes"]
            entry = {"source_index": i, "global_id": task["global_id"], "task_id": task["task_id"],
                     "route": route, **label}
            if gid in excluded_ids:
                entry["reason"] = "manual_exclusion"
            elif len(label["unknown_sample_indices"]) == K:
                entry["reason"] = "no_valid_score"
            elif high < minimum or low > maximum:
                entry["reason"] = "outside_range"
            elif low < minimum or high > maximum:
                entry["reason"] = "ambiguous"
            else:
                check_exportable(task)
                entry["mode_index"] = len(groups[mode])
                groups[mode].append(task)
                selected.append(entry)
                counts[mode] += 1
                continue
            excluded.append(entry)
        summaries.append({
            "path": str(path), "sha256": task_hash, "available_tasks": len(tasks),
            "rollout": {"path": str(aggregate), "sha256": rollout_hash},
            "selected_tasks": len(selected), "interaction_counts": dict(counts),
            "selected": selected, "excluded": excluded,
        })
    if excluded_ids - seen:
        raise ValueError(f"指定排除的 global_id 未出现在源任务中：{sorted(excluded_ids - seen)}")
    total = sum(map(len, groups.values()))
    if not total:
        raise ValueError("没有符合条件的任务，未写出文件")
    return groups, {
        "format_version": 1, "total_tasks": total, "sources": summaries,
        "interaction_counts": {mode: len(rows) for mode, rows in groups.items()},
        "domain_map": {"path": str(DOMAIN_MAP), "sha256": registry_hash}, "route_modes": MODES,
        "selection": {"k": K, "min_passes": minimum, "max_passes": maximum,
                      "exclude_global_ids": sorted(excluded_ids),
                      "rule": "Keep non-excluded tasks with valid scores and [full, full + unknown] inside the inclusive range."},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="按教师满分次数筛选 OmniaBench 四类任务，默认使用 DAG-S 和 Route1")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", action="append", nargs=2, metavar=("TASK_JSON", "PASS7_JSON_OR_DIR"),
                        help="完整源任务与配套的七次汇总，可重复")
    inputs.add_argument("--domain", choices=(*DEFAULT_POOLS, *RAW_ROUTES), action="append",
                        help="按项目目录读取指定领域的题库和七次汇总，可重复")
    parser.add_argument("--exclude-global-id", type=int, action="append", default=[],
                        help="额外排除指定 ID，保留逐次得分和排除记录，可重复")
    parser.add_argument("--min-passes", type=int, default=1, help="满分次数下限，含端点，默认 1")
    parser.add_argument("--max-passes", type=int, default=4, help="满分次数上限，含端点，默认 4")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--split-dir", type=Path, help="分开保存两类任务及 mixture.json")
    output.add_argument("--out", type=Path, help="保存分组 JSON 对象及 .mixture.json")
    output.add_argument("--train-dir", type=Path, help="仅限单轮题，保存 train.json 和 manifest.json")
    parser.add_argument("--dry-run", action="store_true", help="只校验并统计，不创建文件")
    args = parser.parse_args(argv)
    if not args.dry_run and not (args.out or args.split_dir or args.train_dir):
        parser.error("请指定 --split-dir、--out 或 --train-dir，或用 --dry-run 预览")
    if args.out and args.out.suffix != ".json":
        parser.error("--out 必须以 .json 结尾")
    try:
        sources = args.source or DEFAULT_SOURCES
        if args.domain:
            sources = [domain_source(name) for name in args.domain]
        groups, report = prepare_pool(sources, args.min_passes, args.max_passes, args.exclude_global_id)
        if args.train_dir and groups["conversation"]:
            raise ValueError("含有未准备首句的多轮题，请使用 --split-dir 分开保存")
        print(f"教师满分 {args.min_passes}–{args.max_passes} 次（共 {K} 次），不确定的评分按上下界判断")
        for src in report["sources"]:
            kept_unknown = sum(bool(x["unknown_sample_indices"]) for x in src["selected"])
            ambiguous = [str(x["global_id"]) for x in src["excluded"]
                         if x["reason"] == "ambiguous" and args.min_passes <= x["pass_count"] <= args.max_passes]
            print(f"{src['path']}  保留 {src['selected_tasks']}/{src['available_tasks']} 题，"
                  f"其中含未知评分 {kept_unknown} 题")
            manual = [str(x["global_id"]) for x in src["excluded"] if x["reason"] == "manual_exclusion"]
            if manual:
                print("  人工排除 global_id=" + ", ".join(manual))
            if ambiguous:
                print("  满分次数可能超出上限，已排除 global_id=" + ", ".join(ambiguous))
        print(f"合计 {report['total_tasks']} 题，单轮 {len(groups['non_conversation'])} 题，"
              f"多轮 {len(groups['conversation'])} 题。未生成用户首句。")
        if args.dry_run:
            print("[dry-run] 未写文件。")
        else:
            if args.train_dir:
                root = args.train_dir.expanduser().absolute()
                files = {root / "train.json": groups["non_conversation"]}
                report_path = root / "manifest.json"
            else:
                files, report_path = output_files(groups, args.out, args.split_dir)
            write_outputs(files, report_path, report, indent=2 if args.train_dir else None)
            for path in [*files, report_path]:
                print(f"[写出] {path}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"筛选失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
