"""Offline tests for mix_rl_by_task using synthetic tasks and the official ID map."""

import contextlib
import hashlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mix_rl_by_task as mix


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

    def cli(self, *argv, expected=0):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = mix.main(list(map(str, argv)))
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
        for bad in ({"conversation": []}, [None], [task(1000000)], [task(9999999)],
                    [{"global_id": 2}], [dict(task(2), rubrics=[])], [dict(task(2), env_class_code="")],
                    [dict(task(2), route="route4")], [dict(task(2), interaction_mode="non_conversation")],
                    [dict(task(2), initial_user_message="reply")], [dict(task(2), user_simulator={})]):
            with self.subTest(bad=bad):
                self.cli("--source", self.pool("invalid", bad), 1, "--out", self.out, expected=2)
        self.assertFalse(self.out.parent.exists())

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
        alias.symlink_to(self.single)
        self.assertIn("重复的输入文件", self.cli(*self.sources, "--source", alias, 1, "--dry-run", expected=2))

    def test_protect_existing_file_and_dangling_link(self):
        original = self.single.read_bytes()
        self.cli(*self.sources, "--out", self.single, expected=2)
        self.assertEqual(self.single.read_bytes(), original)
        self.out.parent.mkdir()
        link = self.out.with_suffix(".mixture.json")
        link.symlink_to(self.root / "missing")
        self.cli(*self.sources, "--out", self.out, expected=2)
        self.assertTrue(link.is_symlink())
        self.assertFalse(self.out.exists())

    def test_failed_write_cleans_only_new_files(self):
        with patch.object(mix.json, "dump", side_effect=OSError("simulated write failure")):
            self.cli(*self.sources, "--split-dir", self.root, expected=2)
        self.assertEqual(set(self.root.iterdir()), {self.single, self.dialogue})


if __name__ == "__main__":
    unittest.main()
