#!/usr/bin/env python3
"""按教师 7 次 rollout 的满分次数筛选完整 RL 源任务，保留各来源原序。

在 LIMA 根目录预览或写出第一阶段题集：
    python3 -B src/select/select_rl_by_difficulty.py --dry-run
    python3 -B src/select/select_rl_by_difficulty.py \
        --split-dir data/rl/omni_mixed/dag_s86_route1_140_pass7_1to4

可重复传入 --source TASK_JSON PASS7_JSON_OR_DIR 替换默认来源。
不抽样、不剔除 SFT 已见题、不生成首句。分组文件供 OmniaRL.prepare_dialogue 使用。
"""

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

from mix_rl_by_task import DOMAIN_MAP, MODES, check_task, output_files, read_pool, write_outputs
from mix_sft_by_trajectory import iter_samples


DATA = Path(__file__).resolve().parents[2] / "data"
DEFAULT_SOURCES = (
    (DATA / "rl/dag_s/train.json", DATA / "trajectories/dag_s/full_glm_pass7"),
    (DATA / "rl/route1/route1_ready.json", DATA / "trajectories/spbench_route1/glm_pass7"),
)
K = 7


def aggregate_path(value):
    path = Path(value).expanduser().resolve(strict=True)
    if path.is_dir():
        # A resumed run may have several sets of shards. Only the aggregate is complete.
        matches = sorted(path.glob("*_passk7.json"))
        if len(matches) != 1:
            raise ValueError(f"{path} 下发现 {len(matches)} 份 *_passk7.json，请指定唯一的汇总文件")
        path = matches[0]
    if not path.is_file() or path.suffix != ".json":
        raise ValueError(f"请使用 pass7 汇总 JSON，收到 {path}")
    return path


def task_key(task):
    return str(task["global_id"]), str(task["task_id"])


def pass_interval(group, task):
    """Missing judgements can be failures or successes. Never use their fallback zeros."""
    gid, tid = task_key(task)
    samples = group["samples"]
    if (group["k"] != K or len(samples) != K
            or sorted(s["sample_idx"] for s in samples) != list(range(1, K + 1))):
        raise ValueError(f"global_id={gid} 必须包含编号 1 至 7 的七条独立记录")
    if str(group["task_id"]) != tid or task_key(group["task_info"]) != (gid, tid):
        raise ValueError(f"global_id={gid} 的汇总任务 ID 不一致")

    passed, unknown = [], []
    for sample in samples:
        index = sample["sample_idx"]
        if task_key(sample["task_info"]) != (gid, tid):
            raise ValueError(f"global_id={gid} 第 {index} 次任务 ID 不一致")
        rubric = sample.get("rubric_eval") or {}
        parsed = (rubric.get("judge_meta") or {}).get("parse_success")
        score = rubric.get("avg_result")
        if sample.get("result_status") != "completed" or parsed is not True or score is None:
            unknown.append(index)
            continue
        if (type(score) not in (float, int) or not 0 <= score <= 1
                or score != sample["rubric_reward"]):
            raise ValueError(f"global_id={gid} 第 {index} 次 rubric 评分无效或不一致")
        if score == 1:
            passed.append(index)

    if len(unknown) < K and group["task"] != task["task"]:
        raise ValueError(f"global_id={gid} 的 rollout 与源任务题干不一致")
    if group["pass_k_summary"]["rubric_pass_count"] != len(passed):
        raise ValueError(f"global_id={gid} 的逐次满分数与汇总不符")
    return {
        "pass_count": len(passed),
        "max_possible_passes": len(passed) + len(unknown),
        "pass_sample_indices": sorted(passed),
        "unknown_sample_indices": sorted(unknown),
    }


def read_labels(path, tasks):
    by_id = {str(t["global_id"]): t for t in tasks}
    labels = {}
    sha = hashlib.sha256()
    # Reuse the streaming array reader. Never retain the full trajectories in the pool.
    for group in iter_samples(path, sha, chunk_size=8 * 1024 * 1024):
        gid = str(group["task_info"]["global_id"])
        if gid not in by_id or gid in labels:
            raise ValueError(f"{path} 中有多余或重复的 global_id={gid}")
        labels[gid] = pass_interval(group, by_id[gid])
    missing = by_id.keys() - labels.keys()
    if missing:
        raise ValueError(f"{path} 缺少 {len(missing)} 道题的汇总，前五个 ID 为 {sorted(missing)[:5]}")
    return labels, sha.hexdigest()


def prepare_pool(sources, minimum, maximum):
    if not 0 <= minimum <= maximum <= K:
        raise ValueError("需要满足 0 <= min-passes <= max-passes <= 7")
    registry, registry_hash = read_pool(DOMAIN_MAP)
    routes = {str(row["global_id"]): row["route"] for row in registry}
    if len(routes) != len(registry):
        raise ValueError(f"{DOMAIN_MAP} 包含重复 global_id")
    groups = {mode: [] for mode in MODES.values()}
    seen, summaries = set(), []
    for task_file, rollout_file in sources:
        path = Path(task_file).expanduser().resolve(strict=True)
        aggregate = aggregate_path(rollout_file)
        tasks, task_hash = read_pool(path)
        for i, task in enumerate(tasks):
            check_task(task, routes, f"{path}[{i}]")
            gid = str(task["global_id"])
            if gid in seen:
                raise ValueError(f"{path}[{i}] 重复 global_id={gid}")
            seen.add(gid)
        labels, rollout_hash = read_labels(aggregate, tasks)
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
            if len(label["unknown_sample_indices"]) == K:
                entry["reason"] = "no_valid_score"
            elif high < minimum or low > maximum:
                entry["reason"] = "outside_range"
            elif low < minimum or high > maximum:
                entry["reason"] = "ambiguous"
            else:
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
    total = sum(map(len, groups.values()))
    if not total:
        raise ValueError("没有符合条件的任务，未写出文件")
    return groups, {
        "format_version": 1, "total_tasks": total, "sources": summaries,
        "interaction_counts": {mode: len(rows) for mode, rows in groups.items()},
        "domain_map": {"path": str(DOMAIN_MAP), "sha256": registry_hash}, "route_modes": MODES,
        "selection": {"k": K, "min_passes": minimum, "max_passes": maximum,
                      "rule": "Keep tasks with valid scores and [full, full + unknown] inside the inclusive range."},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="按教师满分次数筛选 Route4 单轮和 Route1 多轮 RL 源任务")
    parser.add_argument("--source", action="append", nargs=2, metavar=("TASK_JSON", "PASS7_JSON_OR_DIR"),
                        help="源任务与配套的七次汇总，可重复。省略时使用项目中的 DAG-S 和 Route1")
    parser.add_argument("--min-passes", type=int, default=1, help="满分次数下限，含端点，默认 1")
    parser.add_argument("--max-passes", type=int, default=4, help="满分次数上限，含端点，默认 4")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--split-dir", type=Path, help="分开保存两类任务及 mixture.json")
    output.add_argument("--out", type=Path, help="保存分组 JSON 对象及 .mixture.json")
    parser.add_argument("--dry-run", action="store_true", help="只校验并统计，不创建文件")
    args = parser.parse_args(argv)
    if not args.dry_run and not (args.out or args.split_dir):
        parser.error("请指定 --split-dir 或 --out，或用 --dry-run 预览")
    if args.out and args.out.suffix != ".json":
        parser.error("--out 必须以 .json 结尾")
    try:
        groups, report = prepare_pool(args.source or DEFAULT_SOURCES, args.min_passes, args.max_passes)
        print(f"教师满分 {args.min_passes}–{args.max_passes} 次（共 {K} 次），不确定的评分按上下界判断")
        for src in report["sources"]:
            kept_unknown = sum(bool(x["unknown_sample_indices"]) for x in src["selected"])
            ambiguous = [str(x["global_id"]) for x in src["excluded"]
                         if x["reason"] == "ambiguous" and args.min_passes <= x["pass_count"] <= args.max_passes]
            print(f"{src['path']}  保留 {src['selected_tasks']}/{src['available_tasks']} 题，"
                  f"其中含未知评分 {kept_unknown} 题")
            if ambiguous:
                print("  满分次数可能超出上限，已排除 global_id=" + ", ".join(ambiguous))
        print(f"合计 {report['total_tasks']} 题，单轮 {len(groups['non_conversation'])} 题，"
              f"多轮 {len(groups['conversation'])} 题。未生成用户首句。")
        if args.dry_run:
            print("[dry-run] 未写文件。")
        else:
            files, report_path = output_files(groups, args.out, args.split_dir)
            write_outputs(files, report_path, report)
            for path in [*files, report_path]:
                print(f"[写出] {path}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"筛选失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
