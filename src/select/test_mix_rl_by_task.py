"""Offline tests for RL selection and mixing with synthetic tasks and the official ID map."""

import contextlib
import hashlib
import io
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mix_rl_by_task as mix
import select_rl_by_difficulty as difficulty


def task(gid, nested=False):
    tools = [{"type": "function", "function": {"name": "lookup", "description": "查找"}}]
    env = {"env_class_name": "Env", "env_class_code": "class Env:\n    pass\n"}
    row = {"global_id": gid, "env_id": "shared", "task_id": 1, "task": f"查找 {gid}",
           "init_config": {"items": [1, 2]}, "persona": "测试用户", "lang": "cn",
           "rubrics": [{"id": "goal", "section": "task_specific", "points": 1, "text": "结果正确"}]}
    if nested:
        row["env_item"] = dict(env, tools=tools)
    else:
        row.update(env, candidate_tools=tools)
    return row


def program(gid):
    row = task(gid)
    del row["env_class_name"], row["lang"]
    row.update(task_id=f"case_{gid}_en", ground_truth_answer={"ok": True},
               verifier_code="def verify(answer, expected): return float(answer == expected)",
               env_class_code="class Record: pass\nclass ProgramEnv: pass\n")
    return row


def group(row, passes, *, verifier=False, unknown=()):
    info = {key: row[key] for key in ("global_id", "task_id")}
    samples = []
    for i in range(1, 8):
        score = 1.0 if i in passes else 0.0 if i in unknown else 0.75
        sample = {"task_info": info, "sample_idx": i, "result_status": "completed"}
        if verifier:
            sample.update(verifier_eval={"score": score, "parse_success": True, "verify_success": i not in unknown},
                          verifier_reward=score)
        else:
            sample.update(rubric_eval={"avg_result": score, "judge_meta": {"parse_success": i not in unknown}},
                          rubric_reward=score)
        samples.append(sample)
    kind = "verifier" if verifier else "rubric"
    return {"k": 7, "task_info": info, "task_id": row["task_id"], "task": row["task"],
            "samples": samples[::-1], "pass_k_summary": {f"{kind}_pass_count": len(passes)}}


class TaskMixtureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="omniarl-mix-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.single = self.pool("a", [task(gid) for gid in (3000000, 3000002, 3000003, 3000004)])
        self.dialogue = self.pool("b", [task(gid, True) for gid in (2, 19, 22, 24, 27, 38, 41, 44)])
        self.out = self.root / "new/tasks.json"
        self.sources = ["--source", self.single, 3, "--source", self.dialogue, 3]

    def pool(self, name, rows):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return path

    def cli(self, *argv, expected=0, entry=mix.main):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = entry(list(map(str, argv)))
        self.assertEqual(code, expected, errors.getvalue())
        return errors.getvalue() if expected else output.getvalue()

    def test_grouped_output_preserves_tasks_indices_and_checksums(self):
        self.cli(*self.sources, "--out", self.out)
        groups = json.loads(self.out.read_bytes())
        report = json.loads(self.out.with_suffix(".mixture.json").read_bytes())
        self.assertEqual(report["interaction_counts"], {"non_conversation": 3, "conversation": 3})
        self.assertEqual(report["total_tasks"], 6)
        self.assertEqual(report["seed"], 42)
        self.assertEqual(report["outputs"][0]["sha256"], hashlib.sha256(self.out.read_bytes()).hexdigest())
        for entry, mode in zip(report["sources"], ("non_conversation", "conversation")):
            data = Path(entry["path"]).read_bytes()
            self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
            rows = json.loads(data)
            order = list(range(len(rows)))
            random.Random(42).shuffle(order)
            self.assertEqual(groups[mode], [rows[i] for i in sorted(order[:3])])
            for selected in entry["selected"]:
                row = groups[mode][selected["mode_index"]]
                self.assertEqual(row, rows[selected["source_index"]])
                self.assertEqual(row["global_id"], selected["global_id"])
                self.assertEqual(report["route_modes"][selected["route"]], mode)

    def test_split_uses_identical_draws_and_preserves_mode_boundaries(self):
        self.cli(*self.sources, "--out", self.out)
        folder = self.root / "split"
        self.cli(*self.sources, "--split-dir", folder)
        report = json.loads((folder / "mixture.json").read_bytes())
        self.assertEqual(len(report["outputs"]), 2)
        for mode, group in json.loads(self.out.read_bytes()).items():
            self.assertEqual(json.loads((folder / f"{mode}.json").read_bytes()), group)

    def test_single_source_and_full_quota(self):
        folder = self.root / "single"
        self.cli("--source", self.single, 4, "--split-dir", folder)
        self.assertFalse((folder / "conversation.json").exists())
        self.assertEqual(json.loads((folder / "non_conversation.json").read_bytes()),
                         json.loads(self.single.read_bytes()))

    def test_second_source_for_same_mode_has_correct_offsets(self):
        extra = self.pool("extra", [task(48), task(49)])
        groups, report = mix.prepare_mixture([(self.dialogue, 4), (extra, 2), (self.single, 2)], 42)
        self.assertEqual([row["global_id"] for row in groups["conversation"][-2:]], [48, 49])
        self.assertEqual([row["mode_index"] for row in report["sources"][1]["selected"]], [4, 5])
        self.assertEqual([s["task_fraction"] for s in report["sources"]], [0.5, 0.25, 0.25])

    def test_draws_are_nested_and_independent_of_path_and_source_order(self):
        copy = self.pool("renamed", json.loads(self.dialogue.read_bytes()))
        before = random.getstate()
        small, _ = mix.prepare_mixture([(self.dialogue, 3)], 42)
        big, _ = mix.prepare_mixture([(copy, 6), (self.single, 2)], 42)
        again, _ = mix.prepare_mixture([(self.single, 1), (copy, 3)], 42)
        other, _ = mix.prepare_mixture([(copy, 3)], 99)
        self.assertEqual(small["conversation"], again["conversation"])
        self.assertNotEqual(small, other)
        self.assertTrue(all(row in big["conversation"] for row in small["conversation"]))
        self.assertEqual(before, random.getstate())

    def test_dry_run_reports_counts_without_creating_directory(self):
        for args in ([], ["--out", self.out], ["--split-dir", self.out.parent]):
            text = self.cli(*self.sources, *args, "--dry-run")
            self.assertIn("单轮 3 题，多轮 3 题", text)
            self.assertFalse(self.out.parent.exists())

    def test_shortages_are_reported_together_without_outputs(self):
        text = self.cli("--source", self.single, 6, "--source", self.dialogue, 11, "--out", self.out, expected=2)
        self.assertIn("缺 2 题", text)
        self.assertIn("缺 3 题", text)
        self.assertFalse(self.out.parent.exists())

    def test_reject_invalid_count_or_pool(self):
        for count in (0, -1, "2.1"):
            self.assertIn("正整数", self.cli("--source", self.dialogue, count, "--dry-run", expected=2))
        for bad in ({"conversation": []}, [None], [task(2000000)], [task(9999999)],
                    [{"global_id": 2}], [dict(task(2), rubrics=[])], [dict(task(2), env_class_code="")],
                    [dict(task(2), route="route4")], [dict(task(2), interaction_mode="non_conversation")],
                    [dict(task(2), initial_user_message="reply")], [dict(task(2), user_simulator={})]):
            with self.subTest(bad=bad):
                self.cli("--source", self.pool("invalid", bad), 1, "--out", self.out, expected=2)
        self.assertFalse(self.out.parent.exists())

    def test_all_routes_keep_public_and_private_tasks_separate(self):
        solver = dict(task(1000000, True), interaction_mode="non_conversation")
        raw = program(2000000)
        extra = self.pool("extra", [solver, raw])
        groups, report = mix.prepare_mixture([(self.single, 2), (extra, 2), (self.dialogue, 1)], 42)
        self.assertEqual(report["interaction_counts"], {"non_conversation": 4, "conversation": 1})
        self.assertEqual(groups["non_conversation"][-2], solver)
        self.assertEqual(groups["non_conversation"][-1], dict(raw, lang="en", env_class_name="ProgramEnv"))
        self.assertEqual(json.loads(extra.read_bytes()), [solver, raw])
        self.assertEqual([(x["route"], x["mode_index"]) for x in report["sources"][1]["selected"]],
                         [("route2", 2), ("route3", 3)])
        for bad in (dict(raw, verifier_code=""), dict(raw, ground_truth_answer=None),
                    dict(raw, env_class_code="pass"), dict(solver, interaction_mode="conversation")):
            self.cli("--source", self.pool("invalid", [bad]), 1, "--dry-run", expected=2)

    def test_difficulty_uses_route_not_available_score_fields(self):
        solver, prog = task(1000000, True), program(2000000)
        first = group(solver, [7])
        second = group(prog, [1, 2, 4, 6], verifier=True)
        for st, pt in zip(first["samples"], second["samples"]):
            st["verifier_eval"] = {"score": 0}
            pt["rubric_eval"] = {"avg_result": 1}
        tasks = self.pool("tasks", [solver, prog])
        results = self.pool("runs", [second, first])
        groups, report = difficulty.prepare_pool([(tasks, results)], 1, 4)
        self.assertEqual(groups["non_conversation"], [solver, dict(prog, env_class_name="ProgramEnv", lang="en")])
        entries = report["sources"][0]["selected"]
        self.assertEqual([e["score_source"] for e in entries], ["rubric", "verifier"])
        self.assertEqual([e["pass_sample_indices"] for e in entries], [[7], [1, 2, 4, 6]])
        self.assertEqual(entries[0]["sample_scores"], [0.75] * 6 + [1.0])
        self.assertEqual(report["sources"][0]["rollout"]["sha256"], hashlib.sha256(results.read_bytes()).hexdigest())

    def test_unknown_scores_only_keep_unambiguous_tasks(self):
        solver = task(1000000, True)
        prog = program(2000000)
        rows = [prog, solver, program(2000001)]
        runs = [group(prog, [1, 2, 3, 4], verifier=True, unknown=[7]),
                group(solver, [2], unknown=[5]), group(rows[-1], [], verifier=True, unknown=range(1, 8))]
        _, report = difficulty.prepare_pool([(self.pool("tasks", rows), self.pool("runs", runs))], 1, 4)
        source = report["sources"][0]
        self.assertEqual([e["reason"] for e in source["excluded"]], ["ambiguous", "no_valid_score"])
        self.assertEqual(source["selected"][0]["unknown_sample_indices"], [5])
        self.assertIsNone(source["selected"][0]["sample_scores"][4])
        self.assertEqual(source["selected"][0]["max_possible_passes"], 2)

    def test_solver_waits_for_aggregate_and_exports_complete_source_tasks(self):
        solver = task(1000000, True)
        source = self.pool("route2", [solver])
        base = self.root / "trajectories/solver/full_glm_pass7"
        base.mkdir(parents=True)
        (base / "solver_passk7_incremental_shards").mkdir()
        out = self.root / "rl/solver"
        with patch.object(difficulty, "DATA", self.root), patch.dict(os.environ, {"SOLVER_TASKS": str(source)}):
            args = ["--domain", "solver", "--train-dir", out]
            error = self.cli(*args, entry=difficulty.main, expected=2)
            self.assertIn("最终汇总", error)
            self.assertFalse(out.exists())
            (base / "solver_passk7.json").write_text(json.dumps([group(solver, [1, 4])]), encoding="utf-8")
            self.cli(*args, entry=difficulty.main)
        self.assertEqual(json.loads((out / "train.json").read_bytes()), [solver])

    def test_program_never_uses_rubric_or_total_reward_as_fallback(self):
        row = program(2000000)
        run = group(row, [2], verifier=True)
        sample = run["samples"][0]
        sample["total_reward"] = 1
        sample["rubric_eval"] = {"avg_result": 1, "judge_meta": {"parse_success": True}}
        sample["rubric_reward"] = 1
        for invalid in (None, {}, dict(sample["verifier_eval"], parse_success=False)):
            sample["verifier_eval"] = invalid
            label = difficulty.pass_interval(run, row, "route3")
            self.assertEqual(label["pass_sample_indices"], [2])
            self.assertEqual(label["unknown_sample_indices"], [7])

    def test_program_review_exclusions_and_single_turn_export(self):
        keep, omit, outside = map(program, (2000000, 2000019, 2000040))
        outside["init_config"]["duration_remaining"] = float("inf")
        rows = [keep, omit, outside]
        runs = [group(keep, [3], verifier=True), group(omit, [1, 2, 3, 4], verifier=True),
                group(outside, [], verifier=True)]
        runs[-1]["samples"][0]["init_state"] = outside["init_config"]
        tasks = self.pool("tasks", rows)
        results = self.pool("runs_passk7", runs)
        folder = self.root / "train"
        args = ["--source", tasks, results, "--exclude-global-id", 2000019, "--train-dir", folder]
        self.cli(*args, "--dry-run", entry=difficulty.main)
        self.assertFalse(folder.exists())
        self.cli(*args, entry=difficulty.main)
        self.assertEqual(json.loads((folder / "train.json").read_bytes()),
                         [dict(keep, env_class_name="ProgramEnv", lang="en")])
        source = json.loads((folder / "manifest.json").read_bytes())["sources"][0]
        self.assertEqual([e["reason"] for e in source["excluded"]], ["manual_exclusion", "outside_range"])
        self.cli(*args, expected=2, entry=difficulty.main)
        self.cli(*args, "--dry-run", "--min-passes", 0, expected=2, entry=difficulty.main)
        self.cli(*args, "--dry-run", "--exclude-global-id", 123, expected=2, entry=difficulty.main)
        mix_groups, _ = mix.prepare_mixture([(tasks, 1)], 42, exclude_ids=[2000019, 2000040])
        self.assertEqual(mix_groups["non_conversation"], json.loads((folder / "train.json").read_bytes()))

    def test_difficulty_rejects_invalid_scores_metadata_and_unprepared_dialogue(self):
        row = program(2000000)
        for key, bad in (("verifier_reward", 0), ("sample_idx", 1), ("task_info", {"global_id": 1, "task_id": 1})):
            run = group(row, [7], verifier=True)
            run["samples"][0][key] = bad
            with self.assertRaises(ValueError):
                difficulty.pass_interval(run, row, "route3")
        run = group(row, [7], verifier=True)
        run["pass_k_summary"]["verifier_pass_count"] = 0
        with self.assertRaises(ValueError):
            difficulty.pass_interval(run, row, "route3")
        row = task(2, True)
        self.cli("--source", self.pool("tasks", [row]), self.pool("runs", [group(row, [1])]),
                 "--train-dir", self.root / "unsafe", entry=difficulty.main, expected=2)
        self.assertFalse((self.root / "unsafe").exists())

    def test_invalid_json_and_nonfinite_values_fail_during_dry_run(self):
        path = self.root / "bad.json"
        for raw in ("[{", json.dumps([dict(task(2), score=float("nan"))])):
            path.write_text(raw, encoding="utf-8")
            self.assertIn("JSON 无效", self.cli("--source", path, 1, "--dry-run", expected=2))

    def test_reject_duplicate_ids_within_and_across_pools_and_aliases(self):
        repeated = self.pool("repeat", [task(2), task("2")])
        error = self.cli("--source", repeated, 1, "--dry-run", expected=2)
        self.assertIn("重复 global_id", error)
        other = self.pool("overlap", [task("2")])
        error = self.cli(*self.sources, "--source", other, 1, "--dry-run", expected=2)
        self.assertIn("重复 global_id", error)
        alias = self.root / "alias.json"
        try:
            alias.symlink_to(self.single)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows without symlink privileges still supports hard links.
            os.link(self.single, alias)
        self.assertIn("重复的输入文件", self.cli(*self.sources, "--source", alias, 1, "--dry-run", expected=2))

    def test_protect_existing_file_and_dangling_link(self):
        original = self.single.read_bytes()
        self.cli(*self.sources, "--out", self.single, expected=2)
        self.assertEqual(self.single.read_bytes(), original)
        self.out.parent.mkdir()
        link = self.out.with_suffix(".mixture.json")
        target = self.root / "missing"
        try:
            link.symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # A dangling NTFS junction also tests lexists() versus exists().
            from _winapi import CreateJunction
            target.mkdir()
            CreateJunction(str(target), str(link))
            target.rmdir()
        self.cli(*self.sources, "--out", self.out, expected=2)
        self.assertTrue(os.path.lexists(link))
        self.assertFalse(link.exists())
        self.assertFalse(self.out.exists())

    def test_failed_write_cleans_only_new_files(self):
        with patch.object(mix.json, "dump", side_effect=OSError("simulated write failure")):
            self.cli(*self.sources, "--split-dir", self.root, expected=2)
        self.assertEqual(set(self.root.iterdir()), {self.single, self.dialogue})


if __name__ == "__main__":
    unittest.main()
