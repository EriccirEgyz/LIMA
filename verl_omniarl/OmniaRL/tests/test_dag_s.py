from __future__ import annotations

import asyncio
import gc
import io
import json
import os
import tempfile
import unittest
from copy import deepcopy
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

import numpy as np
import torch
from omegaconf import OmegaConf

from OmniaRL.agent_loop import DagSAgentLoop, ModelOutputError, parse_reply
from OmniaRL.dataset import DagSDataset
from OmniaRL.env import AsyncEnvSession, EnvironmentError
from OmniaRL.reward import JudgeError, judge_evidence, judge_messages
from OmniaRL.runtime import json_compatible, write_json
from OmniaRL.tasks import normalize_task, public_prompt


ENV_CODE = '''
class TestEnvironment:
    def __init__(self):
        self.events = {}
        self.order = []
    def create_event(self, event_id, title):
        self.events[event_id] = title
        self.order.append("create")
        return {"id": event_id}
    def update_event(self, event_id, title):
        if event_id not in self.events:
            raise ValueError("Missing event")
        self.events[event_id] = title
        self.order.append("update")
        return {"updated": event_id}
    def list_events(self):
        return self.events
    def slow_tool(self):
        import time
        time.sleep(30)
    def fs_read(self):
        from pathlib import Path
        return Path(self._adapter_runtime["fs"]["tmp_root"], "seed.txt").read_text()
    def fs_write(self, content):
        from pathlib import Path
        Path(self._adapter_runtime["fs"]["tmp_root"], "seed.txt").write_text(content)
        return "written"
'''


def make_task():
    tools = []
    for name in ("create_event", "update_event", "list_events", "slow_tool"):
        required = ["event_id", "title"] if name in ("create_event", "update_event") else []
        tools.append({"type": "function", "function": {"name": name, "description": name,
                      "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in required},
                                     "required": required}}})
    return {"global_id": 3000000, "task_id": "task0", "env_id": "test-env", "task": "Create then update event e.",
            "init_config": {"events": {}, "order": [], "private_marker": "PRIVATE_STATE_SENTINEL"},
            "env_class_name": "TestEnvironment", "env_class_code": ENV_CODE,
            "environment_introduction": "A calendar.", "constraints_rules": [], "candidate_tools": tools,
            "lang": "en", "rubrics": [
                {"id": "goal", "section": "task_specific", "points": 2, "text": "PRIVATE_RUBRIC_SENTINEL"},
                {"id": "other", "section": "general", "points": 1, "text": "Keep other events intact."}]}


def configuration(runtime_root):
    return OmegaConf.create({
        "data": {"max_prompt_length": 4096, "filter_overlong_prompts": False,
                 "apply_chat_template_kwargs": {"enable_thinking": True}},
        "actor_rollout_ref": {"rollout": {"prompt_length": 4096, "response_length": 1024}},
        "reward_model": {"enable": False, "enable_resource_pool": False},
        "omniarl": {"envs_per_worker": None, "runtime_root": runtime_root, "env_seed": 42,
                    "tool_timeout_seconds": 15, "max_assistant_turns": None, "max_tool_calls": 10,
                    "max_new_tokens_per_turn": None, "max_tool_response_tokens": None},
    })


def response(*calls, final=None):
    body = final if final is not None else "\n".join("<tool_call>" + json.dumps(call) + "</tool_call>" for call in calls)
    return "<think>Plan.</think>\n\n" + body + "<|im_end|>"


CREATE = {"name": "create_event", "arguments": {"event_id": "e", "title": "initial"}}
UPDATE = {"name": "update_event", "arguments": {"event_id": "e", "title": "updated"}}


class FakeServer:
    def __init__(self, tokenizer, replies):
        self.tokenizer, self.replies = tokenizer, list(replies)
        self.generated, self.prompts = [], []

    async def generate(self, request_id, prompt_ids, sampling_params):
        self.prompts.append(list(prompt_ids))
        ids = self.tokenizer.encode(self.replies.pop(0), add_special_tokens=False)
        ids = ids[:sampling_params["max_new_tokens"]]
        self.generated.append(ids)
        return SimpleNamespace(token_ids=ids, log_probs=[-0.25] * len(ids))


class SerializationTests(unittest.TestCase):
    def test_nested_native_types_and_numpy_values_keep_evidence(self):
        stamp = datetime(2026, 12, 2, 7, 0, tzinfo=timezone.utc)
        value = {"dates": [stamp, date(2026, 12, 2)], "members": {"b", "a"}, "empty": set(),
                 "nested": ({("id", 1): Decimal("1.25")},), "array": np.array([[1, 2], [3, 4]]),
                 "count": np.int64(4), "flag": np.bool_(True), "callable": len}
        encoded = json.loads(json.dumps(json_compatible(value)))
        self.assertEqual(encoded, {"dates": [repr(stamp), "datetime.date(2026, 12, 2)"],
                                   "members": ["a", "b"], "empty": [],
                                   "nested": [{"('id', 1)": "Decimal('1.25')"}],
                                   "array": [[1, 2], [3, 4]], "count": 4, "flag": True,
                                   "callable": "<callable:builtins.len>"})
        self.assertIs(value["dates"][0], stamp)
        self.assertIsInstance(value["members"], set)
        self.assertIsInstance(value["array"], np.ndarray)

    def test_deep_state_and_shared_references_are_not_truncated(self):
        value = {"leaf": [True, None, 3.5, "unchanged"]}
        for _ in range(20):
            value = {"nested": value}
        shared = [1, 2]
        self.assertEqual(json_compatible(value), value)
        self.assertEqual(json_compatible([shared, shared]), [[1, 2], [1, 2]])

    def test_cycles_and_colliding_keys_fail_with_location(self):
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(ValueError, r"Circular reference at \$\['state'\]\[0\]"):
            json_compatible({"state": cyclic})
        with self.assertRaisesRegex(ValueError, "JSON key collision"):
            json_compatible({1: "first", "1": "second"})

    def test_worker_reports_task_operation_and_original_error(self):
        from OmniaRL.env_worker import main

        cyclic = []
        cyclic.append(cyclic)
        for serialization_error in (False, True):
            with self.subTest(serialization_error=serialization_error):
                session = SimpleNamespace(snapshot=lambda: {"state": cyclic})
                if not serialization_error:
                    def fail():
                        raise TypeError("specific snapshot failure")
                    session.snapshot = fail
                requests = [{"op": "reset", "task": {"global_id": 123, "env_id": "test-env", "task_id": "task0"},
                             "workspace": "unused", "seed": 42}, {"op": "snapshot"}, {"op": "close"}]
                stdin = io.StringIO("\n".join(json.dumps(request) for request in requests) + "\n")
                stdout, stderr = io.StringIO(), io.StringIO()
                with patch("OmniaRL.env_worker.NativeSession", return_value=session), \
                     patch("sys.stdin", stdin), patch("sys.stdout", stdout), patch("sys.stderr", stderr):
                    main()
                replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
                self.assertEqual(len(replies), 3)
                self.assertTrue(replies[0]["ok"])
                self.assertFalse(replies[1]["ok"])
                self.assertNotIn("result", replies[1])
                error = replies[1]["error"]
                self.assertIn("global_id=123", error)
                self.assertIn("env_id='test-env'", error)
                self.assertIn("operation=snapshot", error)
                expected = "Circular reference" if serialization_error else "TypeError: specific snapshot failure"
                self.assertIn(expected, error)
                self.assertIn(expected, stderr.getvalue())
                self.assertTrue(replies[2]["ok"])


class EnvironmentConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def make_agent(settings, episode):
        agent = object.__new__(DagSAgentLoop)
        agent.config = OmegaConf.create({"omniarl": settings})
        agent._run_episode = episode
        return agent

    async def check_peak(self, settings, expected):
        gate = asyncio.Event()
        active = peak = 0

        async def episode(params, kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await gate.wait()
                await asyncio.sleep(0)
                return kwargs["index"]
            finally:
                active -= 1

        jobs = [asyncio.create_task(self.make_agent(settings, episode).run({}, index=i)) for i in range(16)]
        try:
            await asyncio.sleep(0)
            self.assertEqual(active, expected)
            gc.collect()  # Live calls must keep sharing the optional semaphore.
        finally:
            gate.set()
            results = await asyncio.wait_for(asyncio.gather(*jobs), timeout=5)
        self.assertEqual(results, list(range(16)))
        self.assertEqual((active, peak), (0, expected))

    async def test_missing_and_null_do_not_limit_episodes(self):
        for settings in ({}, {"envs_per_worker": None}):
            with self.subTest(settings=settings):
                await self.check_peak(settings, 16)

    async def test_positive_limit_is_shared_by_distinct_agent_instances(self):
        await self.check_peak({"envs_per_worker": 2}, 2)

    async def test_episode_exception_releases_slot_and_propagates(self):
        gate = asyncio.Event()
        entered = []
        failure = RuntimeError("episode failed")

        async def episode(params, kwargs):
            index = kwargs["index"]
            entered.append(index)
            if index == 0:
                await gate.wait()
                raise failure
            return index

        jobs = [asyncio.create_task(self.make_agent({"envs_per_worker": 1}, episode).run({}, index=i))
                for i in range(2)]
        try:
            await asyncio.sleep(0)
            self.assertEqual(entered, [0])
        finally:
            gate.set()
            results = await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), timeout=5)
        self.assertIs(results[0], failure)
        self.assertEqual(results[1], 1)

    async def test_cancelled_waiter_does_not_consume_a_slot(self):
        for cancel_on_wakeup in (False, True):
            with self.subTest(cancel_on_wakeup=cancel_on_wakeup):
                gate = asyncio.Event()
                entered = []

                async def episode(params, kwargs):
                    index = kwargs["index"]
                    entered.append(index)
                    if index == 0:
                        await gate.wait()
                        if cancel_on_wakeup:
                            asyncio.get_running_loop().call_soon(jobs[1].cancel)
                    return index

                jobs = [asyncio.create_task(self.make_agent({"envs_per_worker": 1}, episode).run({}, index=i))
                        for i in range(3)]
                try:
                    await asyncio.sleep(0)
                    self.assertEqual(entered, [0])
                    if not cancel_on_wakeup:
                        jobs[1].cancel()
                finally:
                    gate.set()
                    results = await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), timeout=5)
                self.assertEqual(entered, [0, 2])
                self.assertIsInstance(results[1], asyncio.CancelledError)
                self.assertEqual((results[0], results[2]), (0, 2))

    async def test_cancelled_episode_holds_slot_until_cleanup_finishes(self):
        running = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_finished = asyncio.Event()
        entered = []

        async def episode(params, kwargs):
            index = kwargs["index"]
            entered.append(index)
            if index == 0:
                running.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup_started.set()
                    await cleanup_finished.wait()
            return index

        jobs = [asyncio.create_task(self.make_agent({"envs_per_worker": 1}, episode).run({}, index=i))
                for i in range(2)]
        try:
            await asyncio.wait_for(running.wait(), timeout=5)
            jobs[0].cancel()
            await asyncio.wait_for(cleanup_started.wait(), timeout=5)
            await asyncio.sleep(0)
            self.assertEqual(entered, [0])
        finally:
            cleanup_finished.set()
            if not jobs[0].cancelling():
                jobs[0].cancel()
            results = await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), timeout=5)
        self.assertIsInstance(results[0], asyncio.CancelledError)
        self.assertEqual(results[1], 1)


class EnvironmentConcurrencyLifecycleTests(unittest.TestCase):
    def test_contended_semaphore_does_not_retain_closed_event_loops(self):
        loop_refs = []

        async def compete():
            loop_refs.append(ref(asyncio.get_running_loop()))

            async def episode(params, kwargs):
                await asyncio.sleep(0)
                return kwargs["index"]

            agents = [EnvironmentConcurrencyTests.make_agent({"envs_per_worker": 1}, episode) for _ in range(3)]
            results = await asyncio.gather(*(agent.run({}, index=i) for i, agent in enumerate(agents)))
            self.assertEqual(results, [0, 1, 2])

        for _ in range(2):
            asyncio.run(compete())
        gc.collect()
        self.assertTrue(all(loop_ref() is None for loop_ref in loop_refs))


class EnvironmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_independent_rollouts_and_ordered_writes(self):
        with tempfile.TemporaryDirectory() as root:
            async with AsyncEnvSession(make_task(), root, timeout=15) as first, \
                       AsyncEnvSession(make_task(), root, timeout=15) as second:
                await first.request("step", **CREATE)
                await first.request("step", **UPDATE)
                state = await first.request("snapshot")
                other = await second.request("snapshot")
                self.assertEqual(state["final_state"]["events"], {"e": "updated"})
                self.assertEqual(state["final_state"]["order"], ["create", "update"])
                self.assertEqual(other["final_state"]["events"], {})
                self.assertEqual(state["init_state"]["events"], {})
            self.assertEqual(list(Path(root).iterdir()), [])

    async def test_tool_error_is_a_model_observation(self):
        with tempfile.TemporaryDirectory() as root:
            async with AsyncEnvSession(make_task(), root, timeout=15) as env:
                result = await env.request("step", **UPDATE)
                self.assertTrue(result["info"]["tool_exception"])
                self.assertFalse(result["terminated"])
                unknown = await env.request("step", name="nonexistent", arguments={})
                self.assertEqual(unknown["info"]["error_type"], "invalid_action")
                await env.request("step", **CREATE)
                self.assertEqual((await env.request("snapshot"))["final_state"]["events"], {"e": "initial"})

    async def test_tool_timeout_fails_and_cleans_workspace(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(EnvironmentError):
                async with AsyncEnvSession(make_task(), root, timeout=15) as env:
                    env.timeout = 0.05
                    await env.request("step", name="slow_tool", arguments={})
            self.assertEqual(list(Path(root).iterdir()), [])

    async def test_filesystem_fixture_is_copied_per_rollout(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "fixture"
            source.mkdir()
            (source / "seed.txt").write_text("original")
            task = make_task()
            task["fs_runtime_bootstrap"] = {"fixture_root_dir": str(source)}
            for name in ("fs_read", "fs_write"):
                task["candidate_tools"].append({"type": "function", "function": {"name": name,
                    "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}}})
            async with AsyncEnvSession(task, str(Path(root) / "episodes"), timeout=15) as first, \
                       AsyncEnvSession(task, str(Path(root) / "episodes"), timeout=15) as second:
                await first.request("step", name="fs_write", arguments={"content": "changed"})
                a = await first.request("step", name="fs_read", arguments={})
                b = await second.request("step", name="fs_read", arguments={})
                self.assertEqual(a["observation"]["content"], "changed")
                self.assertEqual(b["observation"]["content"], "original")
                self.assertEqual((source / "seed.txt").read_text(), "original")


class RealSnapshotTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_tool_mutations_survive_rpc_judge_and_audit(self):
        source = Path(__file__).resolve().parents[3] / "data/rl/dag_s/train.json"
        if not source.is_file():
            self.skipTest("Local DAG-S dataset is required for real environment regression")
        tasks = {item["global_id"]: item for item in json.loads(source.read_text())}
        user_id = next(key for key, user in tasks[3000057]["init_config"]["dashboard_users"].items()
                       if user["role"] in ("ADMIN", "MANAGER", "OPERATOR"))
        cases = [(3000057, "update_booking_status", {"booking_id": "BKG1", "new_status": "CANCELLED",
                                                    "user_id": user_id}),
                 (3000060, "update_user", {"user_id": "user_1", "email": "regression@example.com"}),
                 (3000164, "mark_media_private", {"media_id": "MED005"})]
        for global_id, name, arguments in cases:
            with self.subTest(global_id=global_id), tempfile.TemporaryDirectory() as root:
                task = normalize_task(tasks[global_id])
                async with AsyncEnvSession(task, root, timeout=30) as env:
                    result = await env.request("step", name=name, arguments=arguments)
                    self.assertFalse(result["info"].get("error_type"))
                    self.assertIn("'success': True", result["observation"]["content"])
                    snapshot = await env.request("snapshot")
                    if global_id == 3000164:
                        self.assertEqual(snapshot["final_state"]["_private_media"], ["MED005"])
                        self.assertNotIn("_private_media", snapshot["init_state"])
                        # A later set.add() still works: serialization did not replace the live set.
                        await env.request("step", name=name, arguments={"media_id": "MED006"})
                        self.assertEqual((await env.request("snapshot"))["final_state"]["_private_media"],
                                         ["MED005", "MED006"])
                        marker = "MED005"
                    else:
                        old_logs = snapshot["init_state"]["audit_logs"]
                        new_logs = snapshot["final_state"]["audit_logs"]
                        added = set(new_logs) - set(old_logs)
                        self.assertEqual(len(added), 1)
                        marker = new_logs[added.pop()]["timestamp"]
                        self.assertTrue(marker.startswith("datetime.datetime("))
                    self.assertEqual(snapshot["trajectory"][-1]["action"]["name"], name)
                self.assertEqual(list(Path(root).iterdir()), [])

                evidence = {**snapshot, "task_text": task["task"], "rubrics": task["rubrics"], "lang": task["lang"],
                            "messages": [], "global_id": str(global_id), "rollout_id": "regression"}
                self.assertIn(marker, judge_messages(evidence)[0]["content"])

                async def request(messages):
                    self.assertIn(marker, messages[0]["content"])
                    items = [{**rubric, "passed": True, "earned_score": rubric["points"]}
                             for rubric in evidence["rubrics"]]
                    return {"content": json.dumps({"items": items})}

                grade = await judge_evidence(evidence, request, attempts=1)
                self.assertEqual(grade["avg_result"], 1.0)
                path = Path(root) / "audit.json"
                write_json(path, {"evidence": evidence, "grade": grade})
                self.assertEqual(json.loads(path.read_text())["evidence"], evidence)
                self.assertFalse(path.with_suffix(".json.tmp").exists())


class RewardTests(unittest.IsolatedAsyncioTestCase):
    def evidence(self):
        task = normalize_task(make_task())
        return {"task_text": task["task"], "init_state": {}, "final_state": {}, "messages": [],
                "trajectory": [], "rubrics": task["rubrics"], "lang": "en", "global_id": "0", "rollout_id": "test"}

    async def test_weighted_partial_credit_recomputed_from_items(self):
        evidence = self.evidence()
        async def request(messages):
            self.assertIn("PRIVATE_RUBRIC_SENTINEL", messages[0]["content"])
            items = [{**r, "passed": r["tag"] == "goal", "earned_score": r["points"] if r["tag"] == "goal" else 0}
                     for r in evidence["rubrics"]]
            return {"content": json.dumps({"items": items, "earned_score": 999, "total_score": 999, "avg_result": 1}),
                    "total_tokens": 10}
        grade = await judge_evidence(evidence, request, attempts=1)
        self.assertEqual(grade["avg_result"], 0.6667)
        self.assertEqual(grade["earned_score"], 2)
        self.assertTrue(grade["judge_meta"]["parse_success"])

    async def test_invalid_judgement_is_not_zero_reward(self):
        async def request(messages):
            return {"content": "not valid JSON"}
        with self.assertRaises(JudgeError):
            await judge_evidence(self.evidence(), request, attempts=1)

    async def test_mismatched_rubric_items_rejected(self):
        async def request(messages):
            return {"content": json.dumps({"items": [], "earned_score": 0, "total_score": 3, "avg_result": 0})}
        with self.assertRaises(JudgeError):
            await judge_evidence(self.evidence(), request, attempts=1)

    async def test_judge_timeout_is_not_zero_reward(self):
        async def request(messages):
            await asyncio.sleep(20)
        with self.assertRaises(JudgeError):
            await judge_evidence(self.evidence(), request, attempts=1, timeout=0.01)


class RolloutTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        default = Path(__file__).resolve().parents[3] / "models" / "Qwen3-8B"
        model = Path(os.environ.get("OMNIARL_TEST_MODEL", str(default)))
        if not model.is_dir():
            raise unittest.SkipTest("Set OMNIARL_TEST_MODEL to a local Qwen3 tokenizer")
        cls.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    async def run_loop(self, replies, root, modify=None, task=None):
        config = configuration(root)
        if modify:
            modify(config)
        server = FakeServer(self.tokenizer, replies)
        loop = DagSAgentLoop(SimpleNamespace(config=config), server, self.tokenizer, None)
        output = await loop.run({"logprobs": True},
                                omni_task=normalize_task(make_task() if task is None else task), uid="group")
        return output, server

    async def test_ordered_calls_and_exact_sampled_token_mask(self):
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([response(CREATE), response(UPDATE), response(final="Task Completed")], root)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["final_state"]["events"], {"e": "updated"})
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertFalse(evidence["truncated"])
        kept = [token for token, mask in zip(output.response_ids, output.response_mask, strict=True) if mask]
        self.assertEqual(kept, sum(server.generated, []))
        self.assertIn(0, output.response_mask)
        self.assertEqual(len(output.response_logprobs), len(output.response_ids))
        self.assertEqual(server.prompts[0], output.prompt_ids)
        for token, mask in zip(output.response_logprobs, output.response_mask, strict=True):
            self.assertEqual(token, -0.25 if mask else 0.0)

    async def test_multiple_calls_execute_in_model_order(self):
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([response(CREATE, UPDATE), response(final="Task Completed")], root)
        self.assertEqual(output.extra_fields["omni_evidence"]["final_state"]["order"], ["create", "update"])

    async def test_call_budget_keeps_partial_progress(self):
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([response(CREATE, UPDATE)], root,
                                           lambda cfg: setattr(cfg.omniarl, "max_tool_calls", 1))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["final_state"]["events"], {"e": "initial"})
        self.assertEqual(evidence["tool_calls"], 1)
        self.assertEqual(evidence["termination_reason"], "MAX_TOOL_CALLS")
        self.assertTrue(evidence["truncated"])

    async def test_token_budget_never_executes_incomplete_tool_call(self):
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([response(CREATE)], root,
                                           lambda cfg: setattr(cfg.omniarl, "max_new_tokens_per_turn", 12))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["final_state"]["events"], {})
        self.assertEqual(evidence["tool_calls"], 0)
        self.assertEqual(len(output.response_ids), 12)
        self.assertEqual(evidence["termination_reason"], "MAX_TURN_TOKENS")

    async def test_default_allows_generation_beyond_4096_and_keeps_sampled_tokens(self):
        long_reply = response(CREATE).replace("Plan.", "reason " * 4200, 1)
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([long_reply, response(final="Task Completed")], root,
                lambda cfg: setattr(cfg.actor_rollout_ref.rollout, "response_length", 8192))
        evidence = output.extra_fields["omni_evidence"]
        self.assertGreater(len(server.generated[0]), 4096)
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertFalse(evidence["truncated"])
        self.assertEqual(evidence["final_state"]["events"], {"e": "initial"})
        sampled = [token for token, mask in zip(output.response_ids, output.response_mask, strict=True) if mask]
        self.assertEqual(sampled, sum(server.generated, []))
        self.assertLessEqual(len(output.response_ids), 8192)

    async def test_default_keeps_complete_observation_beyond_4096(self):
        task = make_task()
        value = "record " * 4200 + "OBSERVATION_TAIL_SENTINEL"
        task["init_config"]["events"] = {"existing": value}
        self.assertGreater(len(self.tokenizer.encode(value, add_special_tokens=False)), 4096)
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([
                response({"name": "list_events", "arguments": {}}), response(final="Task Completed")], root,
                lambda cfg: setattr(cfg.actor_rollout_ref.rollout, "response_length", 8192), task=task)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertEqual(evidence["observation_truncations"], 0)
        self.assertIn(value, self.tokenizer.decode(server.prompts[1]))
        observed = [token for token, mask in zip(output.response_ids, output.response_mask, strict=True) if not mask]
        self.assertIn(value, self.tokenizer.decode(observed))
        self.assertNotIn("[Tool observation truncated]", self.tokenizer.decode(observed))
        self.assertTrue(all(prob == 0 for prob, mask in
                            zip(output.response_logprobs, output.response_mask, strict=True) if not mask))
        self.assertLessEqual(len(output.response_ids), 8192)

    async def test_unfitting_observation_stops_without_injecting_a_partial_result(self):
        task = make_task()
        task["init_config"]["events"] = {"existing": "record " * 4200 + "OBSERVATION_TAIL_SENTINEL"}
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([
                response(CREATE, {"name": "list_events", "arguments": {}})], root, task=task)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "MAX_RESPONSE_TOKENS")
        self.assertTrue(evidence["truncated"])
        self.assertEqual(evidence["tool_calls"], 2)
        self.assertEqual(evidence["final_state"]["events"]["e"], "initial")
        self.assertEqual(evidence["observation_truncations"], 0)
        self.assertEqual(len(server.prompts), 1)
        self.assertEqual(output.response_ids, server.generated[0])
        self.assertTrue(all(output.response_mask))
        self.assertLessEqual(len(output.response_ids), 1024)

    async def test_total_budget_never_executes_incomplete_tool_call(self):
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([response(CREATE)], root,
                lambda cfg: setattr(cfg.actor_rollout_ref.rollout, "response_length", 12))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "MAX_RESPONSE_TOKENS")
        self.assertTrue(evidence["truncated"])
        self.assertEqual(evidence["tool_calls"], 0)
        self.assertEqual(evidence["final_state"]["events"], {})
        self.assertEqual(len(output.response_ids), 12)

    async def test_complete_call_at_total_budget_boundary_still_executes(self):
        reply = response(CREATE)
        budget = len(self.tokenizer.encode(reply, add_special_tokens=False))
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([reply], root,
                lambda cfg: setattr(cfg.actor_rollout_ref.rollout, "response_length", budget))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "MAX_RESPONSE_TOKENS")
        self.assertTrue(evidence["truncated"])
        self.assertEqual(evidence["tool_calls"], 1)
        self.assertEqual(evidence["final_state"]["events"], {"e": "initial"})
        self.assertEqual(len(output.response_ids), budget)
        self.assertEqual(output.response_ids[-1], self.tokenizer.eos_token_id)

    async def test_explicit_observation_cap_still_truncates(self):
        task = make_task()
        task["init_config"]["events"] = {"existing": "record " * 4200 + "OBSERVATION_TAIL_SENTINEL"}
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([
                response({"name": "list_events", "arguments": {}}), response(final="Task Completed")], root,
                lambda cfg: setattr(cfg.omniarl, "max_tool_response_tokens", 64), task=task)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertEqual(evidence["observation_truncations"], 1)
        prompt = self.tokenizer.decode(server.prompts[1])
        self.assertIn("[Tool observation truncated]", prompt)
        self.assertNotIn("OBSERVATION_TAIL_SENTINEL", prompt)
        self.assertTrue(any("OBSERVATION_TAIL_SENTINEL" in message.get("content", "")
                            for message in evidence["messages"] if message["role"] == "tool"))

    async def test_explicit_assistant_turn_cap_keeps_completed_action(self):
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([response(CREATE)], root,
                lambda cfg: setattr(cfg.omniarl, "max_assistant_turns", 1))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "MAX_ASSISTANT_TURNS")
        self.assertTrue(evidence["truncated"])
        self.assertEqual(evidence["final_state"]["events"], {"e": "initial"})
        self.assertEqual(evidence["assistant_turns"], 1)
        self.assertEqual(len(server.prompts), 1)

    async def test_invalid_optional_limits_fail_before_environment_start(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("envs_per_worker", "max_new_tokens_per_turn", "max_tool_response_tokens", "max_assistant_turns"):
                for value in (0, -1, 1.5, True, "4096"):
                    with self.subTest(name=name, value=value), patch("OmniaRL.agent_loop.AsyncEnvSession") as env:
                        with self.assertRaisesRegex(ValueError, name):
                            await self.run_loop([response(final="Task Completed")], root,
                                lambda cfg: setattr(cfg.omniarl, name, value))
                        env.assert_not_called()

    async def test_malformed_tool_output_is_model_error(self):
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop(["<think>x</think><tool_call>{bad}</tool_call><|im_end|>"], root)
        self.assertEqual(output.extra_fields["omni_evidence"]["termination_reason"], "MODEL_OUTPUT_ERROR")
        self.assertEqual(output.extra_fields["omni_evidence"]["tool_calls"], 0)

    async def test_dataset_keeps_hidden_state_and_rubrics_out_of_prompt(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "tasks.json"
            path.write_text(json.dumps([make_task()]))
            dataset = DagSDataset([path], self.tokenizer, configuration(root).data)
            row = dataset[0]
            text = self.tokenizer.decode(row["input_ids"].tolist())
            self.assertNotIn("PRIVATE_STATE_SENTINEL", text)
            self.assertNotIn("PRIVATE_RUBRIC_SENTINEL", text)
            self.assertNotIn("class TestEnvironment", text)
            self.assertIn("create_event", text)
            output, _ = await self.run_loop([response(final="Task Completed")], root)
            self.assertEqual(row["raw_prompt_ids"], output.prompt_ids)

    async def test_real_verl_reward_tensor_and_grpo_boundary(self):
        from verl.experimental.agent_loop.agent_loop import AgentLoopWorkerBase, register
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
        from verl.workers.reward_manager.naive import NaiveRewardManager

        class RemoteReward:
            async def remote(self, data):
                evidence = data.non_tensor_batch["tool_extra_fields"][0]["omni_evidence"]
                score = float(evidence["final_state"]["events"].get("e") == "updated")
                return {"reward_score": score, "reward_extra_info": {"score": score}}

        register("dag_s_agent")(DagSAgentLoop)
        outputs = []
        with tempfile.TemporaryDirectory() as root:
            worker = AgentLoopWorkerBase.__new__(AgentLoopWorkerBase)
            worker.config = configuration(root)
            worker.tokenizer, worker.processor = self.tokenizer, None
            worker.reward_router_address = None
            worker.reward_manager_worker = SimpleNamespace(compute_score=RemoteReward())
            for replies in ([response(CREATE, UPDATE), response(final="Task Completed")],
                            [response(final="Task Completed")]):
                worker.server_manager = FakeServer(self.tokenizer, replies)
                outputs.append(await worker._run_agent_loop(
                    {"logprobs": True}, {"step": 0, "sample_index": 0, "rollout_n": 2, "validate": False},
                    agent_name="dag_s_agent", omni_task=normalize_task(make_task()), uid="same-task",
                    data_source="omniabench_dag_s", reward_model={"ground_truth": "rubric"}, extra_info={},
                ))
            batch = worker._postprocess(outputs)
        scores = NaiveRewardManager(self.tokenizer, 0)(batch)
        self.assertEqual(scores.sum(-1).tolist(), [1.0, 0.0])
        advantages, _ = compute_grpo_outcome_advantage(scores, batch.batch["response_mask"], np.array(["g", "g"]))
        mask = batch.batch["response_mask"].bool()
        self.assertTrue(torch.all(advantages[0][mask[0]] > 0))
        self.assertTrue(torch.all(advantages[1][mask[1]] < 0))
        self.assertTrue(torch.all(advantages[~mask] == 0))


class ParserTests(unittest.TestCase):
    def test_unclosed_think_is_not_completion(self):
        with self.assertRaises(ModelOutputError):
            parse_reply("still reasoning", think_open=True)

    def test_unclosed_tool_is_not_completion(self):
        with self.assertRaises(ModelOutputError):
            parse_reply('<tool_call>{"name":"x"}')

    def test_function_arguments_can_be_encoded_json(self):
        _, calls = parse_reply('<tool_call>{"name":"x","arguments":"{\\"a\\":1}"}</tool_call>')
        self.assertEqual(calls, [{"name": "x", "arguments": {"a": 1}}])

    def test_tool_tags_inside_json_strings_are_literal_content(self):
        call = {"name": "save", "arguments": {"text": "Example: <tool_call>value</tool_call>"}}
        _, calls = parse_reply("<tool_call>" + json.dumps(call) + "</tool_call>")
        self.assertEqual(calls, [call])


class ConfigTests(unittest.TestCase):
    def test_composed_config_is_accepted_by_upstream_verl(self):
        from hydra import compose, initialize_config_dir
        from verl.utils.config import omega_conf_to_dataclass, validate_config

        repo = Path(__file__).resolve().parents[2]
        values = {"OMNIARL_REPO_ROOT": str(repo), "OMNIARL_TRAIN_FILE": "/unused/tasks.json",
                  "OMNIARL_LOG_ROOT": "/unused/logs",
                  "OMNIARL_CACHE_ROOT": "/unused/cache", "OMNIARL_RAY_ROOT": "/unused/ray",
                  "OMNIABENCH_EVALUATION_ROOT": "/unused/evaluation", "PYTHONPATH": str(repo),
                  "NGPUS_PER_NODE": "1"}
        with patch.dict(os.environ, values), initialize_config_dir(version_base=None, config_dir=str(repo / "OmniaRL/configs")):
            config = compose(config_name="dag_s_grpo")
            self.assertIsInstance(config.trainer.n_gpus_per_node, int)
            validate_config(config, use_reference_policy=True, use_critic=False)
            self.assertEqual(omega_conf_to_dataclass(config.actor_rollout_ref.rollout).n, 8)
            self.assertTrue(config.actor_rollout_ref.rollout.free_cache_engine)
            self.assertFalse(config.trainer.val_before_train)
            self.assertLess(config.trainer.test_freq, 0)
            self.assertEqual(config.omniarl.max_tool_calls, 200)
            self.assertIsNone(config.omniarl.envs_per_worker)
            limits = ("max_new_tokens_per_turn", "max_tool_response_tokens", "max_assistant_turns")
            for name in limits:
                self.assertIsNone(config.omniarl[name])
            explicit = compose(config_name="dag_s_grpo", overrides=[
                "omniarl.envs_per_worker=2",
                "omniarl.max_new_tokens_per_turn=10000", "omniarl.max_tool_response_tokens=4096",
                "omniarl.max_assistant_turns=100"])
            self.assertEqual(explicit.omniarl.envs_per_worker, 2)
            self.assertEqual([explicit.omniarl[name] for name in limits], [10000, 4096, 100])

    def test_ray_workers_receive_resolved_environment_paths(self):
        from hydra import compose, initialize_config_dir
        from OmniaRL.train import main
        from verl.trainer import main_ppo

        repo = Path(__file__).resolve().parents[2]
        evaluation = repo.parent / "OmniaBench" / "evaluation"
        values = {"OMNIARL_REPO_ROOT": str(repo), "OMNIARL_TRAIN_FILE": "/unused/tasks.json",
                  "OMNIARL_LOG_ROOT": "/unused/logs",
                  "OMNIARL_CACHE_ROOT": "/unused/cache", "OMNIARL_RAY_ROOT": "/unused/ray",
                  "OMNIABENCH_EVALUATION_ROOT": str(evaluation),
                  "PYTHONPATH": str(repo) + os.pathsep + "/unused/extra modules", "NGPUS_PER_NODE": "1"}

        class RayInitCaptured(Exception):
            pass

        with patch.dict(os.environ, values), initialize_config_dir(version_base=None, config_dir=str(repo / "OmniaRL/configs")):
            config = compose(config_name="dag_s_grpo")

            def capture_init(**kwargs):
                env_vars = kwargs["runtime_env"]["env_vars"]
                for key in ("OMNIARL_REPO_ROOT", "OMNIABENCH_EVALUATION_ROOT", "PYTHONPATH"):
                    self.assertEqual(env_vars[key], values[key])
                self.assertEqual(env_vars["PYTHONDONTWRITEBYTECODE"], "1")

                # Apply the exact environment delivered by upstream, as a Ray worker would.
                worker_config = deepcopy(config)
                with patch.dict(os.environ, env_vars):
                    OmegaConf.resolve(worker_config)
                    reward_path = worker_config.custom_reward_function.path
                    agent_path = worker_config.actor_rollout_ref.rollout.agent.agent_loop_config_path
                    self.assertEqual(reward_path, str(repo / "OmniaRL/reward.py"))
                    self.assertEqual(agent_path, str(repo / "OmniaRL/configs/agent_loop.yaml"))
                    self.assertTrue(Path(reward_path).is_file())
                    self.assertTrue(Path(agent_path).is_file())
                raise RayInitCaptured

            # Exercise both real entrypoints, stopping before any Ray process is started.
            with patch("OmniaRL.train.validate_training") as validate, \
                 patch.object(main_ppo.ray, "is_initialized", return_value=False), \
                 patch.object(main_ppo.ray, "init", side_effect=capture_init) as ray_init:
                with self.assertRaises(RayInitCaptured):
                    main.__wrapped__(config)
                validate.assert_called_once_with(config)
                ray_init.assert_called_once()


class RewardHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_reward_loop_uses_structured_evidence_and_writes_audit(self):
        from tensordict import TensorDict
        from verl import DataProto
        from verl.experimental.reward.reward_loop.naive import NaiveRewardLoopManager
        from OmniaRL.reward import compute_score

        task = normalize_task(make_task())
        evidence = {"task_text": task["task"], "init_state": {}, "final_state": {}, "messages": [],
                    "trajectory": [], "rubrics": task["rubrics"], "lang": "en", "global_id": "0",
                    "rollout_id": "hook-test", "task_sha256": "test", "termination_reason": "USER_STOP"}
        for key in ("truncated", "tool_calls", "tool_errors", "assistant_turns", "observation_truncations",
                    "model_tokens", "prompt_tokens", "response_tokens"):
            evidence[key] = 0
        seen = []

        class FakeClient:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=self)
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return None
            async def create(self, **kwargs):
                seen.append(kwargs)
                items = [{**r, "passed": True, "earned_score": r["points"]} for r in task["rubrics"]]
                content = json.dumps({"items": items, "earned_score": 3, "total_score": 3, "avg_result": 1})
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                                       usage=SimpleNamespace(total_tokens=23))

        with tempfile.TemporaryDirectory() as root:
            async def reward_fn(**kwargs):
                return await compute_score(**kwargs, audit_dir=root, attempts=1)
            data = DataProto(batch=TensorDict({"responses": torch.tensor([[1]]),
                                              "attention_mask": torch.tensor([[1, 1]])}, batch_size=1),
                             non_tensor_batch={"data_source": np.array(["omniabench_dag_s"], dtype=object),
                                               "reward_model": np.array([{"ground_truth": "rubric"}], dtype=object),
                                               "extra_info": np.array([{}], dtype=object),
                                               "tool_extra_fields": np.array([{"omni_evidence": evidence}], dtype=object)})
            manager = NaiveRewardLoopManager(OmegaConf.create({}), SimpleNamespace(decode=lambda *a, **k: "ignored"), reward_fn)
            settings = {"OMNIARL_JUDGE_MODEL": "deepseek-offline-test", "OMNIARL_JUDGE_BASE_URL": "http://unused.invalid/v1",
                        "OMNIARL_JUDGE_API_KEY": "offline-test-placeholder"}
            with patch.dict(os.environ, settings), patch("openai.AsyncOpenAI", FakeClient):
                result = await manager.run_single(data)
            self.assertEqual(result["reward_score"], 1.0)
            self.assertEqual(result["reward_extra_info"]["full_success"], 1.0)
            self.assertEqual(seen[0]["extra_body"], {"thinking": {"type": "disabled"}})
            self.assertEqual(seen[0]["temperature"], 0.0)
            audit = json.loads((Path(root) / "hook-test.json").read_text())
            self.assertEqual(audit["status"], "scored")
            self.assertEqual(audit["grade"]["judge_meta"]["total_tokens"], 23)


class SGLangBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_server_honors_turn_budget_and_preserves_input_parameters(self):
        from verl.workers.rollout.sglang_rollout.async_sglang_server import SGLangHttpServer

        class Manager:
            def __init__(self):
                self.request = None
            async def generate_request(self, request, _):
                self.request = request
                yield {"output_ids": [1], "meta_info": {}}

        cls = SGLangHttpServer.__ray_metadata__.modified_class
        server = cls.__new__(cls)
        server.config = SimpleNamespace(response_length=200, max_model_len=500)
        server.tokenizer_manager = Manager()
        params = {"max_new_tokens": 7, "logprobs": False}
        await server.generate(prompt_ids=[1, 2], sampling_params=params, request_id="test")
        self.assertEqual(server.tokenizer_manager.request.sampling_params["max_new_tokens"], 7)
        self.assertEqual(params, {"max_new_tokens": 7, "logprobs": False})
        await server.generate(prompt_ids=[1] * 497, sampling_params=params, request_id="test")
        self.assertEqual(server.tokenizer_manager.request.sampling_params["max_new_tokens"], 2)
        with self.assertRaises(ValueError):
            await server.generate(prompt_ids=[1] * 499, sampling_params=params, request_id="test")


if __name__ == "__main__":
    unittest.main()
