"""Offline RL2 safeguards. No GPU, API, model or dataset download required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from OmniaRL import rl2, rl2_data as data


def selected_rows():
    return [
        {"global_id": gid, "interaction_mode": name.removesuffix(".json")}
        for route, (name, _) in data.SOURCES.items()
        for gid in data.selected_ids(route)
    ]


class RL2Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "rl2_test"
        self.env = {"RUN_ROOT": str(self.root), "RUN_ID": self.root.name}
        _, self.pool = rl2.settings(self.env)
        self.pool.mkdir(parents=True)
        self.train = self.pool / "train.json"
        self.train.write_bytes(b"frozen")
        self.ckpt = Path(self.env["CKPT_ROOT"])

    def test_selection(self):
        rows = selected_rows()
        data.check_ids(rows)
        self.assertEqual(len(data.selected_ids("route4")), 86)
        chat = data.selected_ids("route1")
        self.assertEqual(len(chat), 140)
        self.assertEqual(sum(lo != hi for lo, hi in chat.values()), 6)
        self.assertFalse({117, 123}.intersection(chat))
        self.assertTrue(data.FS_TASKS.issubset(chat))
        with self.assertRaises(ValueError):
            data.check_ids(rows + rows[:41])  # RL1 count
        rows[1]["global_id"] = rows[0]["global_id"]
        with self.assertRaises(ValueError):
            data.check_ids(rows)
        rows[1]["global_id"] = 3000057  # same size, different set
        with self.assertRaises(ValueError):
            data.check_ids(rows)

    def test_stale_settings(self):
        for key, value in (
            ("TRAIN_FILE", "old/train.json"), ("OMNIARL_TRAIN_FILE", "old/train.json"),
            ("TOTAL_EPOCHS", "14"), ("TOTAL_TRAINING_STEPS", "40"), ("SAVE_FREQ", "4"),
            ("TRAIN_BATCH_SIZE", "8"), ("EXPERIMENT_NAME", "mixed_3to1"),
            ("CKPT_ROOT", "old"), ("OMNIARL_JUDGE_MODEL", "wrong"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                rl2.settings({**self.env, key: value})

    def test_config_and_fresh_run(self):
        self.assertEqual([self.env[k] for k in ("TOTAL_EPOCHS", "TOTAL_TRAINING_STEPS", "SAVE_FREQ")],
                         ["10", "30", "3"])
        self.assertEqual(rl2.launch_args("config", self.env)[-3:], ["--cfg", "job", "--resolve"])
        self.assertFalse(self.ckpt.exists())
        args = rl2.launch_args("train", self.env)
        self.assertIn("trainer.resume_mode=disable", args)
        self.assertIn("data.filter_overlong_prompts=False", args)
        self.assertIn(f"trainer.default_local_dir={self.ckpt}", args)
        with self.assertRaisesRegex(ValueError, "Nonempty"):
            rl2.launch_args("train", self.env)

    def test_resume_checks_identity_step_and_ranks(self):
        rl2.launch_args("train", self.env)
        folder = self.ckpt / "global_step_12"
        actor = folder / "actor"
        actor.mkdir(parents=True)
        (self.ckpt / "latest_checkpointed_iteration.txt").write_text("12")
        (actor / "fsdp_config.json").write_text('{"world_size":8}')
        for step in (0, 4, 9, 30):
            with self.subTest(step=step), self.assertRaises(ValueError):
                rl2.launch_args("resume", self.env, step)
        with self.assertRaisesRegex(ValueError, "data.pt"):
            rl2.launch_args("resume", self.env, 12)
        (folder / "data.pt").write_bytes(b"loader")
        for rank in range(8):
            for kind in ("model", "optim", "extra_state"):
                (actor / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"shard")
        args = rl2.launch_args("resume", self.env, 12)
        self.assertIn(f"trainer.resume_from_path={folder}", args)
        (actor / "optim_world_size_8_rank_7.pt").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "optim_world_size_8_rank_7"):
            rl2.launch_args("resume", self.env, 12)
        self.train.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "frozen"):
            rl2.launch_args("resume", self.env, 12)

    def test_smoke_isolation(self):
        rows = selected_rows()
        for i, row in enumerate(rows):
            row["lang"] = "cn" if i % 2 else "en"
        rl2.smoke_settings(self.env, rows, self.root)
        subset = json.loads(Path(self.env["TRAIN_FILE"]).read_bytes())
        self.assertEqual(len(subset), 16)
        self.assertEqual(sum(t["interaction_mode"] == "conversation" for t in subset), 8)
        self.assertEqual(self.train.read_bytes(), b"frozen")
        self.assertEqual(self.env["TOTAL_TRAINING_STEPS"], "2")
        self.assertNotEqual(self.env["CKPT_ROOT"], str(self.ckpt))

    def test_corrupt_source_rejected_before_user_calls(self):
        (self.pool / "non_conversation.json").write_bytes(b"[]")
        with patch("OmniaRL.rl2_data.subprocess.run") as run, self.assertRaises(ValueError):
            data.prepare(self.pool)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
