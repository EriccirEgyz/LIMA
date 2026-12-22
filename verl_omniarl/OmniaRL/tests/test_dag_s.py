from __future__ import annotations

import asyncio
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from weakref import ref

import numpy as np
import torch
from omegaconf import OmegaConf

from OmniaRL.agent_loop import DagSAgentLoop, ModelOutputError, parse_reply
from OmniaRL.dataset import DagSDataset
from OmniaRL.env import AsyncEnvSession, EnvironmentError
from OmniaRL.reward import JudgeError, judge_evidence, judge_messages
from OmniaRL.runtime import digest, json_compatible, load_runtime, write_json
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
                    "tool_timeout_seconds": 15, "max_assistant_turns": None, "max_env_steps": 10,
                    "max_tool_errors": 20,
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
                self.assertEqual(state["env_steps"], 2)
                self.assertEqual(other["env_steps"], 0)
                self.assertEqual((await first.request("snapshot"))["env_steps"], 2)
            self.assertEqual(list(Path(root).iterdir()), [])

    async def test_tool_error_is_a_model_observation(self):
        with tempfile.TemporaryDirectory() as root:
            async with AsyncEnvSession(make_task(), root, timeout=15) as env:
                result = await env.request("step", **UPDATE)
                self.assertTrue(result["info"]["tool_exception"])
                self.assertFalse(result["terminated"])
                self.assertEqual(result["env_steps"], 1)
                unknown = await env.request("step", name="nonexistent", arguments={})
                self.assertEqual(unknown["info"]["error_type"], "invalid_action")
                self.assertEqual(unknown["env_steps"], 2)
                created = await env.request("step", **CREATE)
                self.assertEqual(created["env_steps"], 3)
                self.assertEqual((await env.request("snapshot"))["final_state"]["events"], {"e": "initial"})
                finished = await env.request("finish", content="Task Completed")
                self.assertTrue(finished["terminated"])
                self.assertEqual(finished["env_steps"], 4)
                self.assertEqual((await env.request("snapshot"))["env_steps"], 4)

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


class NativeStepBudgetTests(unittest.TestCase):
    def test_native_fc_counts_each_call_and_stops_at_the_step_budget(self):
        load_runtime()
        from agent.task_solve_agent import TaskSolveAgent

        class RecordingEnv:
            def __init__(self):
                self.calls = []
            def step(self, action):
                self.calls.append(deepcopy(action))
                return {"type": "tool", "content": "ok"}, 0.0, False, False, {"action": action}

        calls = [{"id": str(i), "type": "function", "function": call}
                 for i, call in enumerate((CREATE, UPDATE, CREATE))]
        for initial, expected_calls in ((0, 3), (199, 1), (200, 0)):
            with self.subTest(initial=initial):
                env = RecordingEnv()
                agent = TaskSolveAgent(env_name="offline-test", env=env, model="unused", provider="openai",
                                       temperature=0, infer_mode="fc", max_steps=200, enable_thinking=False)
                agent.step_count = initial
                agent._execute_fc_tool_calls({"tool_calls": calls}, max_steps=200)
                self.assertEqual(agent.step_count, initial + expected_calls)
                self.assertEqual([entry["tool_calls"][0] for entry in env.calls], calls[:expected_calls])


class RealSnapshotTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_tool_mutations_survive_rpc_judge_and_audit(self):
        default = Path(__file__).resolve().parents[3] / "data/rl/dag_s/train.json"
        source = Path(os.environ.get("OMNIARL_TEST_DATA", str(default)))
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
                    items = [{"tag": rubric["tag"], "passed": True, "reason": "Verified in snapshot"}
                             for rubric in evidence["rubrics"]]
                    return {"content": json.dumps({"items": items})}

                grade = await judge_evidence(evidence, request, attempts=1)
                self.assertEqual(grade["avg_result"], 1.0)
                path = Path(root) / "audit.json"
                write_json(path, {"evidence": evidence, "grade": grade})
                self.assertEqual(json.loads(path.read_text())["evidence"], evidence)
                self.assertFalse(path.with_suffix(".json.tmp").exists())


class RewardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch("OmniaRL.reward._LOG"))

    def evidence(self):
        task = normalize_task(make_task())
        return {"task_text": task["task"], "init_state": {}, "final_state": {}, "messages": [],
                "trajectory": [], "rubrics": task["rubrics"], "lang": "en", "global_id": "0", "rollout_id": "test"}

    def valid_response(self):
        items = [{"tag": r["tag"], "passed": True, "reason": "Verified"} for r in self.evidence()["rubrics"]]
        return {"content": json.dumps({"items": items}), "total_tokens": 10}

    @staticmethod
    def http_error(status, headers=None):
        import httpx
        from openai import APIStatusError
        response = httpx.Response(status, request=httpx.Request("POST", "http://unused.invalid/v1"),
                                  headers={"x-request-id": "offline-request", **(headers or {})})
        return APIStatusError("offline error", response=response, body=None)

    def test_decision_prompt_keeps_rubrics_and_instructions_in_both_languages(self):
        for lang, rule in (("en", "prerequisite"), ("zh", "前提")):
            with self.subTest(lang=lang):
                evidence = {**self.evidence(), "lang": lang}
                prompt = judge_messages(evidence)[0]["content"]
                instructions, rubrics = prompt.split("# rubric_items\n")
                self.assertEqual(json.loads(rubrics), evidence["rubrics"])
                self.assertIn(rule, instructions)
                self.assertIn("reason", instructions)
                self.assertIn("passed", instructions)
                for field in ("earned_score", "avg_result", "total_score", '"points"', '"category"'):
                    self.assertNotIn(field, instructions)

    async def test_all_decision_combinations_match_native_weighted_scores(self):
        evidence = self.evidence()
        from result_evaluator import _normalize_rubric_eval_obj

        for goal in (True, False):
            for other in (True, False):
                with self.subTest(goal=goal, other=other):
                    decisions = [{"tag": "other", "passed": other, "reason": "Other evidence"},
                                 {"tag": "goal", "passed": goal, "reason": "Goal evidence"}]
                    response = {"content": json.dumps({"items": decisions}), "total_tokens": 10}
                    request = AsyncMock(return_value=response)
                    grade = await judge_evidence(evidence, request, attempts=1)
                    request.assert_awaited_once_with(judge_messages(evidence))
                    self.assertTrue(grade["judge_meta"]["parse_success"])
                    self.assertEqual(grade["judge_meta"]["llm_calls"], 1)
                    self.assertEqual(grade["judge_meta"]["attempt_logs"][0]["validation_error"], "")
                    self.assertEqual(grade["earned_score"], 2 * goal + other)
                    self.assertEqual(grade["avg_result"], round((2 * goal + other) / 3, 4))

                    legacy = [{**r, **d, "earned_score": r["points"] if d["passed"] else 0}
                              for r, d in zip(evidence["rubrics"], reversed(decisions), strict=True)]
                    expected, _ = _normalize_rubric_eval_obj({"items": legacy}, evidence["rubrics"])
                    self.assertEqual({k: v for k, v in grade.items() if k != "judge_meta"}, expected)

    async def test_task_3000043_wrong_t9_weight_never_changes_grade_or_forces_retry(self):
        # The original 14 weights sum to 35. The old judge repeatedly copied T9 as 2 instead of 3.
        tags = [f"G{i}" for i in range(1, 5)] + [f"T{i}" for i in range(1, 11)]
        weights = [3, 2, 2, 3, 3, 2, 3, 3, 2, 3, 2, 2, 3, 2]
        rubrics = [{"tag": tag, "category": "general" if tag.startswith("G") else "task_specific",
                    "points": weight, "text": f"Check {tag}"} for tag, weight in zip(tags, weights, strict=True)]
        evidence = {**self.evidence(), "global_id": "3000043", "rubrics": rubrics}
        original = deepcopy(evidence)
        for passed in (True, False):
            with self.subTest(passed=passed):
                items = [{"tag": tag, "passed": False, "reason": "Insufficient evidence"} for tag in tags]
                items[-2].update(passed=passed, reason="Check dashboard", category="general",
                                 points=2, earned_score=2 if passed else 0)
                text = json.dumps({"items": items, "earned_score": 999, "total_score": 999, "avg_result": 1})
                request = AsyncMock(return_value={"content": text})
                grade = await judge_evidence(evidence, request, attempts=1)
                request.assert_awaited_once()
                self.assertEqual(grade["total_score"], 35)
                self.assertEqual(grade["earned_score"], 3 if passed else 0)
                self.assertEqual(grade["avg_result"], 0.0857 if passed else 0)
                self.assertEqual(grade["items"][-2], {**items[-2], "category": "task_specific",
                                                       "points": 3, "earned_score": 3 if passed else 0})
                self.assertEqual(grade["judge_meta"]["attempt_logs"][0]["content"], text)
                self.assertEqual(evidence, original)

    async def test_invalid_decisions_rejected_even_when_a_score_is_supplied(self):
        for key, invalid in (("passed", [None, "true", "false", 0, 1, [], {}]),
                             ("reason", [None, 1, False, "", " \n", [], {}])):
            for value in invalid + [Ellipsis]:
                with self.subTest(key=key, value=value):
                    obj = json.loads(self.valid_response()["content"])
                    item = obj["items"][0]
                    item["earned_score"] = 2
                    if value is Ellipsis:
                        del item[key]
                    else:
                        item[key] = value
                    request = AsyncMock(return_value={"content": json.dumps(obj)})
                    with self.assertRaisesRegex(JudgeError, key) as caught:
                        await judge_evidence(self.evidence(), request, attempts=1)
                    self.assertEqual(json.loads(caught.exception.attempt_logs[0]["content"]), obj)

    async def test_invalid_source_weights_fail_before_calling_judge(self):
        for weight in (0, -1, True, 1.5):
            with self.subTest(weight=weight):
                evidence = self.evidence()
                evidence["rubrics"][0]["points"] = weight
                request = AsyncMock()
                with self.assertRaises(JudgeError):
                    await judge_evidence(evidence, request)
                request.assert_not_awaited()

    async def test_missing_duplicate_or_unknown_items_are_rejected(self):
        items = json.loads(self.valid_response()["content"])["items"]
        cases = [items[:1], [items[0], items[0]], [*items, items[0]], [items[0], None],
                 [items[0], {"passed": True, "reason": "Missing tag"}]]
        cases.extend([items[0], {**items[1], "tag": tag}] for tag in ("unknown", "", 12, [], None))
        for malformed in cases:
            with self.subTest(items=malformed):
                request = AsyncMock(return_value={"content": json.dumps({"items": malformed})})
                with self.assertRaises(JudgeError):
                    await judge_evidence(self.evidence(), request, attempts=1)
                request.assert_awaited_once()

    async def test_validation_feedback_is_replaced_and_survives_transport_retries(self):
        ambiguous = json.loads(self.valid_response()["content"])
        ambiguous["items"][0]["passed"] = "false"
        request = AsyncMock(side_effect=[{"content": json.dumps({"items": []})}, self.http_error(504),
                                        {"content": json.dumps(ambiguous)}, self.valid_response()])
        evidence = self.evidence()
        with patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock):
            grade = await judge_evidence(evidence, request)
        prompts = [call.args[0] for call in request.await_args_list]
        expected_prompt = judge_messages(evidence)
        self.assertEqual(prompts[0], expected_prompt)
        self.assertEqual(prompts[1], prompts[2])
        logs = grade["judge_meta"]["attempt_logs"]
        self.assertEqual(logs[0]["validation_feedback"], "")
        self.assertEqual(logs[0]["validation_error"], "missing tags goal, other")
        self.assertIn(logs[0]["validation_error"], logs[1]["validation_feedback"])
        self.assertEqual(logs[1]["http_status"], 504)
        self.assertEqual(logs[2]["validation_error"], "passed is not a boolean for goal")
        self.assertIn(logs[2]["validation_error"], logs[3]["validation_feedback"])
        self.assertNotIn(logs[0]["validation_error"], logs[3]["validation_feedback"])
        for prompt, log in zip(prompts, logs, strict=True):
            self.assertEqual(prompt, [{"role": "user", "content": expected_prompt[0]["content"]
                                        + log["validation_feedback"]}])
            self.assertEqual(log["prompt_sha256"], digest(prompt))
        self.assertEqual(grade["judge_meta"]["prompt_sha256"], digest(expected_prompt))
        self.assertEqual(grade["judge_meta"]["llm_calls"], 4)

    async def test_feedback_only_uses_trusted_tags_and_format_errors(self):
        items = json.loads(self.valid_response()["content"])["items"]
        untrusted = "DO_NOT_REPLAY_THIS_MODEL_TEXT"
        cases = [
            (untrusted, "No JSON judgement"),
            ({"items": {}}, "invalid items array"),
            ({"items": items[:1]}, "missing tags other"),
            ({"items": [items[0], items[0]]}, "duplicate tag goal"),
            ({"items": [items[0], None]}, "items[1] must be an object"),
            ({"items": [items[0], {"tag": untrusted}]}, "unknown items[1].tag"),
            ({"items": [items[0], {**items[1], "passed": untrusted}]}, "boolean for other"),
            ({"items": [{**items[0], "reason": "  "}, items[1]]}, "reason for goal"),
        ]
        for invalid, hint in cases:
            with self.subTest(hint=hint), patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock):
                text = invalid if isinstance(invalid, str) else json.dumps(invalid)
                request = AsyncMock(side_effect=[{"content": text}, self.valid_response()])
                grade = await judge_evidence(self.evidence(), request, attempts=2)
                first, second = grade["judge_meta"]["attempt_logs"]
                self.assertEqual(first["content"], text)
                retry_prompt = request.await_args_list[1].args[0][0]["content"]
                self.assertNotIn(untrusted, retry_prompt)
                self.assertIn(hint, second["validation_feedback"])
                self.assertIn('["goal", "other"]', second["validation_feedback"])
                self.assertEqual(grade["avg_result"], 1.0)

    async def test_chinese_feedback_preserves_full_conversation_and_remains_bounded(self):
        evidence = {**self.evidence(), "interaction_mode": "conversation", "lang": "zh",
                    "messages": [{"role": "user", "content": "initial constraint"}]}
        original = judge_messages(evidence)[0]["content"]
        self.assertIn("initial constraint", original)
        request = AsyncMock(return_value={"content": "not JSON"})
        with patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock), \
                self.assertRaisesRegex(JudgeError, "failed after 16 attempts") as caught:
            await judge_evidence(evidence, request)
        logs = caught.exception.attempt_logs
        self.assertEqual(len(logs), 16)
        for call, log in zip(request.await_args_list[1:], logs[1:], strict=True):
            suffix = log["validation_feedback"]
            self.assertEqual(suffix.count("未能解析出 JSON 对象"), 1)
            self.assertIn(f"第 {log['attempt'] - 1} 次回复", suffix)
            self.assertIn("2 项", suffix)
            self.assertEqual(call.args[0][0]["content"], original + suffix)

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

    async def test_three_504s_can_recover_without_changing_evidence(self):
        request = AsyncMock(side_effect=[self.http_error(504) for _ in range(3)] + [self.valid_response()])
        with patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock) as sleep, \
                patch("OmniaRL.runtime.random.uniform", return_value=1):
            grade = await judge_evidence(self.evidence(), request)
        self.assertEqual(grade["avg_result"], 1.0)
        self.assertEqual(grade["judge_meta"]["llm_calls"], 4)
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [5, 10, 20])
        self.assertTrue(all(call == request.await_args_list[0] for call in request.await_args_list))
        log = grade["judge_meta"]["attempt_logs"][0]
        self.assertEqual(log["http_status"], 504)
        self.assertEqual(log["request_id"], "offline-request")
        self.assertGreaterEqual(log["elapsed_seconds"], 0)

    async def test_transient_http_and_connection_errors_are_retried(self):
        import httpx
        from openai import APIConnectionError, APITimeoutError
        http_request = httpx.Request("POST", "http://unused.invalid/v1")
        errors = [self.http_error(status) for status in (408, 409, 429, 500, 502, 503)]
        errors += [TimeoutError(), ConnectionError(), APIConnectionError(request=http_request),
                   APITimeoutError(request=http_request)]
        for error in errors:
            with self.subTest(error=type(error).__name__, status=getattr(error, "status_code", None)), \
                    patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock):
                request = AsyncMock(side_effect=[error, self.valid_response()])
                grade = await judge_evidence(self.evidence(), request)
                self.assertEqual(grade["avg_result"], 1.0)
                self.assertEqual(request.await_count, 2)

    async def test_non_retryable_http_errors_stop_immediately_with_evidence(self):
        for status in (400, 401, 403, 404, 413, 422):
            with self.subTest(status=status), patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock) as sleep:
                request = AsyncMock(side_effect=self.http_error(status))
                with self.assertRaisesRegex(JudgeError, f"non-retryable HTTP {status}") as caught:
                    await judge_evidence(self.evidence(), request)
                request.assert_awaited_once()
                sleep.assert_not_awaited()
                self.assertEqual(caught.exception.attempt_logs[0]["http_status"], status)
                self.assertIn("task 0, rollout test", str(caught.exception))

    async def test_transport_attempts_remain_bounded(self):
        request = AsyncMock(side_effect=self.http_error(504))
        with patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock) as sleep, \
                patch("OmniaRL.runtime.random.uniform", return_value=1):
            with self.assertRaisesRegex(JudgeError, "failed after 16 attempts") as caught:
                await judge_evidence(self.evidence(), request)
        self.assertEqual(request.await_count, 16)
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [5, 10, 20, 40] + [60] * 11)
        self.assertEqual(len(caught.exception.attempt_logs), 16)
        self.assertIn("HTTP 504", str(caught.exception))

    async def test_invalid_judgements_can_recover_on_sixteenth_attempt(self):
        for invalid in ("not JSON", json.dumps({"items": []})):
            with self.subTest(content=invalid):
                bad = {"content": invalid, "total_tokens": 2}
                responses = iter([bad] * 15 + [self.valid_response()])
                clock = SimpleNamespace(now=0)
                async def response(messages):
                    clock.now += 80
                    return next(responses)
                async def sleep(delay):
                    clock.now += delay
                request = AsyncMock(side_effect=response)
                with patch("OmniaRL.reward.time", SimpleNamespace(monotonic=lambda: clock.now)), \
                        patch("OmniaRL.reward.asyncio.sleep", side_effect=sleep), \
                        patch("OmniaRL.reward.asyncio.wait_for", wraps=asyncio.wait_for) as wait_for, \
                        patch("OmniaRL.runtime.random.uniform", return_value=1):
                    grade = await judge_evidence(self.evidence(), request)
                self.assertEqual(request.await_count, 16)
                self.assertEqual([call.kwargs["timeout"] for call in wait_for.await_args_list], [180] * 16)
                self.assertEqual(grade["avg_result"], 1.0)
                self.assertEqual(grade["judge_meta"]["llm_calls"], 16)
                self.assertEqual(grade["judge_meta"]["total_tokens"], 40)
                self.assertEqual(grade["judge_meta"]["elapsed_seconds"], 16 * 80 + 735)
                self.assertEqual(len(grade["judge_meta"]["attempt_logs"]), 16)

    async def test_invalid_judgements_stop_at_configured_attempt_limit(self):
        for attempts in (1, 5, 8, 16):
            with self.subTest(attempts=attempts), \
                    patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock) as sleep:
                request = AsyncMock(return_value={"content": "not JSON"})
                with self.assertRaisesRegex(JudgeError, f"failed after {attempts} attempts") as caught:
                    await judge_evidence(self.evidence(), request, attempts=attempts)
                self.assertEqual(request.await_count, attempts)
                self.assertEqual(sleep.await_count, attempts - 1)
                self.assertEqual(len(caught.exception.attempt_logs), attempts)

    async def test_invalid_and_transport_errors_share_attempt_budget(self):
        bad = {"content": "not JSON"}
        request = AsyncMock(side_effect=[self.http_error(504), bad] * 8 + [self.valid_response()])
        with patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock):
            with self.assertRaisesRegex(JudgeError, "failed after 16 attempts") as caught:
                await judge_evidence(self.evidence(), request)
        self.assertEqual(request.await_count, 16)
        self.assertEqual(len(caught.exception.attempt_logs), 16)
        self.assertEqual(sum("validation_error" in log for log in caught.exception.attempt_logs), 8)
        self.assertEqual(sum(log.get("http_status") == 504 for log in caught.exception.attempt_logs), 8)

    async def test_retry_after_seconds_and_http_dates_are_respected(self):
        clock = SimpleNamespace(time=lambda: 0)
        for header, delay in (("45", 45), ("Thu, 01 Jan 1970 00:00:45 GMT", 45),
                              ("malformed", 5), ("NaN", 5), ("-1", 5)):
            with self.subTest(header=header), patch("OmniaRL.runtime.time", clock), \
                    patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock) as sleep, \
                    patch("OmniaRL.runtime.random.uniform", return_value=1):
                request = AsyncMock(side_effect=[self.http_error(429, {"Retry-After": header}), self.valid_response()])
                grade = await judge_evidence(self.evidence(), request)
                self.assertEqual(grade["avg_result"], 1.0)
                sleep.assert_awaited_once_with(delay)

    async def test_retry_after_cannot_exceed_total_budget(self):
        request = AsyncMock(side_effect=self.http_error(429, {"Retry-After": "2401"}))
        with patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock) as sleep:
            with self.assertRaisesRegex(JudgeError, "total timeout"):
                await judge_evidence(self.evidence(), request)
        request.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_total_budget_includes_requests_and_backoff(self):
        for failure in ("transport", "invalid"):
            with self.subTest(failure=failure):
                clock = SimpleNamespace(now=0)
                async def request(messages):
                    clock.now += 20
                    if failure == "transport":
                        raise TimeoutError()
                    return {"content": "not JSON"}
                async def sleep(delay):
                    clock.now += delay
                with patch("OmniaRL.reward.time", SimpleNamespace(monotonic=lambda: clock.now)), \
                        patch("OmniaRL.reward.asyncio.sleep", side_effect=sleep) as sleeper, \
                        patch("OmniaRL.reward.asyncio.wait_for", wraps=asyncio.wait_for) as wait_for, \
                        patch("OmniaRL.runtime.random.uniform", return_value=1):
                    with self.assertRaisesRegex(JudgeError, "total timeout") as caught:
                        await judge_evidence(self.evidence(), request, total_timeout=50)
                self.assertEqual([call.kwargs["timeout"] for call in wait_for.await_args_list], [50, 25])
                self.assertEqual(clock.now, 45)
                sleeper.assert_awaited_once_with(5)
                self.assertEqual(len(caught.exception.attempt_logs), 2)

    async def test_total_budget_cancels_an_inflight_request(self):
        cancelled = asyncio.Event()
        async def request(messages):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        with self.assertRaisesRegex(JudgeError, "total timeout"):
            await asyncio.wait_for(judge_evidence(self.evidence(), request, total_timeout=0.02),
                                   timeout=1)
        self.assertTrue(cancelled.is_set())

    async def test_cancellation_and_programming_errors_are_not_retried(self):
        for error in (asyncio.CancelledError(), RuntimeError("offline bug")):
            with self.subTest(error=type(error).__name__), \
                    patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock) as sleep:
                request = AsyncMock(side_effect=error)
                with self.assertRaises(type(error)):
                    await judge_evidence(self.evidence(), request)
                request.assert_awaited_once()
                sleep.assert_not_awaited()


class RewardSerializationTests(unittest.TestCase):
    def test_dynamic_reward_error_survives_ray_transport_to_a_fresh_process(self):
        import traceback
        from ray.exceptions import RayTaskError
        from verl.trainer.ppo.reward import get_custom_reward_fn

        repo = Path(__file__).resolve().parents[2]
        config = OmegaConf.create({"custom_reward_function": {
            "path": str(repo / "OmniaRL/reward.py"), "name": "compute_score"}})
        with patch.dict(sys.modules):
            sys.modules.pop("custom_module", None)
            get_custom_reward_fn(config)
            try:
                raise sys.modules["custom_module"].JudgeError("offline HTTP 504", [{"http_status": 504}])
            except RuntimeError as cause:
                error = RayTaskError("compute_score", traceback.format_exc(), cause,
                                     proctitle="offline", pid=1, ip="127.0.0.1")
            payload = error.to_bytes()
        script = '''
import sys
import ray
from ray.exceptions import RayError, RayTaskError
from OmniaRL.runtime import JudgeError
assert "custom_module" not in sys.modules
error = RayError.from_bytes(sys.stdin.buffer.read())
assert isinstance(error, RayTaskError), type(error)
assert isinstance(error.cause, JudgeError), type(error.cause)
assert error.cause.attempt_logs == [{"http_status": 504}]
# The rollout worker wraps the reward worker's error before forwarding it again.
outer = RayTaskError("rollout", "offline traceback", error.as_instanceof_cause(),
                     proctitle="offline", pid=2, ip="127.0.0.1")
decoded = RayError.from_bytes(outer.to_bytes())
assert isinstance(decoded.cause, JudgeError), type(decoded.cause)
assert decoded.cause.attempt_logs == [{"http_status": 504}]
assert "HTTP 504" in str(decoded.cause)
assert not ray.is_initialized()
print("OK")
'''
        result = subprocess.run([sys.executable, "-B", "-c", script], input=payload, capture_output=True,
                                cwd=repo, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout.strip(), b"OK")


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
        self.assertEqual(evidence["env_steps"], 3)
        self.assertEqual(evidence["tool_calls"], 2)
        self.assertEqual(evidence["assistant_turns"], 3)
        kept = [token for token, mask in zip(output.response_ids, output.response_mask, strict=True) if mask]
        self.assertEqual(kept, sum(server.generated, []))
        self.assertIn(0, output.response_mask)
        self.assertEqual(len(output.response_logprobs), len(output.response_ids))
        self.assertEqual(server.prompts[0], output.prompt_ids)
        for token, mask in zip(output.response_logprobs, output.response_mask, strict=True):
            self.assertEqual(token, -0.25 if mask else 0.0)

    async def test_multiple_calls_and_final_text_complete_on_the_last_allowed_step(self):
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([response(CREATE, UPDATE), response(final="Task Completed")], root,
                                           lambda cfg: setattr(cfg.omniarl, "max_env_steps", 3))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["final_state"]["order"], ["create", "update"])
        self.assertEqual(evidence["env_steps"], 3)
        self.assertEqual(evidence["tool_calls"], 2)
        self.assertEqual(evidence["assistant_turns"], 2)
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertFalse(evidence["truncated"])

    async def test_text_only_completion_consumes_one_environment_step(self):
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([response(final="Task Completed")], root,
                                           lambda cfg: setattr(cfg.omniarl, "max_env_steps", 1))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["env_steps"], 1)
        self.assertEqual(evidence["tool_calls"], 0)
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertFalse(evidence["truncated"])

    async def test_environment_step_budget_keeps_partial_progress(self):
        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([response(CREATE, UPDATE)], root,
                                           lambda cfg: setattr(cfg.omniarl, "max_env_steps", 1))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["final_state"]["events"], {"e": "initial"})
        self.assertEqual(evidence["tool_calls"], 1)
        self.assertEqual(evidence["env_steps"], 1)
        self.assertEqual(evidence["termination_reason"], "MAX_ENV_STEPS")
        self.assertTrue(evidence["truncated"])

    async def test_exhausted_step_budget_does_not_generate_a_final_reply(self):
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([response(CREATE, UPDATE), response(final="Must not be generated")],
                root, lambda cfg: setattr(cfg.omniarl, "max_env_steps", 2))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["env_steps"], 2)
        self.assertEqual(evidence["final_state"]["events"], {"e": "updated"})
        self.assertEqual(evidence["termination_reason"], "MAX_ENV_STEPS")
        self.assertTrue(evidence["truncated"])
        self.assertEqual(len(server.prompts), 1)

    async def test_two_hundredth_step_stops_mid_batch_without_dropping_sampled_tokens(self):
        query = {"name": "list_events", "arguments": {}}

        def configure(cfg):
            cfg.omniarl.max_env_steps = 200
            cfg.actor_rollout_ref.rollout.response_length = 32768

        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([
                response(*([query] * 199)), response(CREATE, UPDATE, query), response(final="Must not be generated")],
                root, configure)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["env_steps"], 200)
        self.assertEqual(evidence["tool_calls"], 200)
        self.assertEqual(evidence["tool_errors"], 0)
        self.assertEqual(evidence["final_state"]["events"], {"e": "initial"})
        self.assertEqual(evidence["termination_reason"], "MAX_ENV_STEPS")
        self.assertTrue(evidence["truncated"])
        self.assertEqual(len(server.prompts), 2)
        sampled = [token for token, mask in zip(output.response_ids, output.response_mask, strict=True) if mask]
        self.assertEqual(sampled, sum(server.generated, []))

    async def test_twentieth_tool_error_stops_mid_batch_and_keeps_partial_progress(self):
        invalid = {"name": "unavailable_tool", "arguments": {}}
        failing = {"name": "update_event", "arguments": {"event_id": "missing", "title": "unused"}}
        missing_argument = {"name": "create_event", "arguments": {"event_id": "never_created"}}

        def configure(cfg):
            cfg.omniarl.max_env_steps = 200
            cfg.actor_rollout_ref.rollout.response_length = 32768

        replies = [response(*([invalid] * 9)), response(CREATE), response(*([failing] * 10)),
                   response(missing_argument, UPDATE), response(final="Must not be generated")]
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop(replies, root, configure)
            self.assertEqual(list(Path(root).iterdir()), [])
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["tool_errors"], 20)
        self.assertEqual(evidence["tool_calls"], 21)
        self.assertEqual(evidence["env_steps"], 21)
        self.assertEqual(evidence["assistant_turns"], 4)
        self.assertEqual(evidence["termination_reason"], "MAX_TOOL_ERRORS")
        self.assertTrue(evidence["truncated"])
        self.assertEqual(evidence["final_state"]["events"], {"e": "initial"})
        self.assertEqual(evidence["final_state"]["order"], ["create"])
        actions = [step["action"] for step in evidence["trajectory"] if "action" in step]
        self.assertEqual(len(actions), 21)
        self.assertEqual(actions[-1], missing_argument)
        self.assertEqual(len(server.prompts), 4)
        self.assertIn("not available", self.tokenizer.decode(server.prompts[1]))
        self.assertIn("Missing event", self.tokenizer.decode(server.prompts[3]))
        observed = [message for message in evidence["messages"] if message["role"] == "tool"]
        self.assertEqual(len(observed), 21)
        self.assertIn("TypeError", observed[-1]["content"])
        self.assertIn("title", observed[-1]["content"])
        # Keep the entire sampled action, including the unexecuted call in its final batch.
        sampled = [token for token, mask in zip(output.response_ids, output.response_mask, strict=True) if mask]
        self.assertEqual(sampled, sum(server.generated, []))
        self.assertEqual(len(output.response_logprobs), len(output.response_ids))
        for prob, mask in zip(output.response_logprobs, output.response_mask, strict=True):
            self.assertEqual(prob, -0.25 if mask else 0.0)

    async def test_tool_error_budget_can_be_disabled(self):
        invalid = {"name": "unavailable_tool", "arguments": {}}

        def configure(cfg):
            cfg.omniarl.max_env_steps = 200
            cfg.omniarl.max_tool_errors = None
            cfg.actor_rollout_ref.rollout.response_length = 8192

        with tempfile.TemporaryDirectory() as root:
            output, _ = await self.run_loop([
                response(*([invalid] * 21), CREATE, UPDATE), response(final="Task Completed")], root, configure)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["tool_errors"], 21)
        self.assertEqual(evidence["tool_calls"], 23)
        self.assertEqual(evidence["env_steps"], 24)
        self.assertEqual(evidence["final_state"]["events"], {"e": "updated"})
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertFalse(evidence["truncated"])

    async def test_tool_error_count_is_local_to_each_episode(self):
        invalid = {"name": "unavailable_tool", "arguments": {}}
        with tempfile.TemporaryDirectory() as root:
            config = configuration(root)
            config.omniarl.max_tool_errors = 2
            server = FakeServer(self.tokenizer, [response(invalid), response(final="Task Completed")] * 2)
            loop = DagSAgentLoop(SimpleNamespace(config=config), server, self.tokenizer, None)
            for _ in range(2):
                output = await loop.run({"logprobs": True}, omni_task=normalize_task(make_task()), uid="same-task")
                evidence = output.extra_fields["omni_evidence"]
                self.assertEqual(evidence["tool_errors"], 1)
                self.assertEqual(evidence["env_steps"], 2)
                self.assertEqual(evidence["termination_reason"], "USER_STOP")

    async def test_business_failures_repeats_and_dropped_arguments_do_not_count(self):
        task = make_task()
        task["env_class_code"] += '''
    def business_failure(self):
        return {"success": False, "error": "tool_exception: business failure, not a raised exception"}
'''
        task["candidate_tools"].append({"type": "function", "function": {
            "name": "business_failure", "description": "Return a business failure",
            "parameters": {"type": "object", "properties": {}}}})
        business = {"name": "business_failure", "arguments": {}}
        create_with_extra = deepcopy(CREATE)
        create_with_extra["arguments"]["unknown_argument"] = "ignored by native sanitization"
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([
                response(business, business, create_with_extra, CREATE), response(final="Task Completed")],
                root, lambda cfg: setattr(cfg.omniarl, "max_tool_errors", 1), task=task)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["tool_errors"], 0)
        self.assertEqual(evidence["tool_calls"], 4)
        self.assertEqual(evidence["env_steps"], 5)
        self.assertEqual(evidence["final_state"]["order"], ["create", "create"])
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertIn("business failure", self.tokenizer.decode(server.prompts[1]))

    async def test_environment_failure_is_not_a_tool_error_episode(self):
        with tempfile.TemporaryDirectory() as root, patch("OmniaRL.agent_loop.AsyncEnvSession") as factory:
            session = factory.return_value.__aenter__.return_value
            session.request.side_effect = EnvironmentError("Environment step: TimeoutError")
            with self.assertRaisesRegex(EnvironmentError, "Environment step"):
                await self.run_loop([response(CREATE)], root,
                                    lambda cfg: setattr(cfg.omniarl, "max_tool_errors", 1))
            session.request.assert_awaited_once_with("step", **CREATE)
            factory.return_value.__aexit__.assert_awaited_once()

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
            for name in ("envs_per_worker", "max_tool_errors", "max_new_tokens_per_turn",
                         "max_tool_response_tokens", "max_assistant_turns"):
                for value in (0, -1, 1.5, True, "4096"):
                    with self.subTest(name=name, value=value), patch("OmniaRL.agent_loop.AsyncEnvSession") as env:
                        with self.assertRaisesRegex(ValueError, name):
                            await self.run_loop([response(final="Task Completed")], root,
                                lambda cfg: setattr(cfg.omniarl, name, value))
                        env.assert_not_called()

    async def test_environment_step_budget_requires_a_positive_integer_before_environment_start(self):
        with tempfile.TemporaryDirectory() as root:
            for value in (None, 0, -1, 1.5, True, "200"):
                with self.subTest(value=value), patch("OmniaRL.agent_loop.AsyncEnvSession") as env:
                    with self.assertRaisesRegex(ValueError, "max_env_steps must be a positive integer"):
                        await self.run_loop([response(final="Task Completed")], root,
                                           lambda cfg: setattr(cfg.omniarl, "max_env_steps", value))
                    env.assert_not_called()
            with patch("OmniaRL.agent_loop.AsyncEnvSession") as env:
                with self.assertRaisesRegex(ValueError, "max_env_steps must be a positive integer"):
                    await self.run_loop([response(final="Task Completed")], root,
                                       lambda cfg: cfg.omniarl.pop("max_env_steps"))
                env.assert_not_called()

    async def test_legacy_tool_budget_requires_explicit_configuration_migration(self):
        with tempfile.TemporaryDirectory() as root, patch("OmniaRL.agent_loop.AsyncEnvSession") as env:
            with self.assertRaisesRegex(ValueError, "max_tool_calls has been replaced by omniarl.max_env_steps"):
                await self.run_loop([response(final="Task Completed")], root,
                                   lambda cfg: setattr(cfg.omniarl, "max_tool_calls", 200))
            env.assert_not_called()

    async def test_malformed_tool_output_is_model_error(self):
        with tempfile.TemporaryDirectory() as root:
            output, server = await self.run_loop([
                "<think>x</think><tool_call>{bad}</tool_call><|im_end|>", response(CREATE)], root)
        self.assertEqual(output.extra_fields["omni_evidence"]["termination_reason"], "MODEL_OUTPUT_ERROR")
        self.assertEqual(output.extra_fields["omni_evidence"]["tool_calls"], 0)
        self.assertEqual(output.extra_fields["omni_evidence"]["env_steps"], 0)
        self.assertEqual(output.extra_fields["omni_evidence"]["tool_errors"], 0)
        self.assertEqual(len(server.prompts), 1)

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
                return {"reward_score": score, "reward_extra_info": {
                    "score": score, "termination_reason": evidence["termination_reason"]}}

        register("dag_s_agent")(DagSAgentLoop)
        outputs = []
        with tempfile.TemporaryDirectory() as root:
            worker = AgentLoopWorkerBase.__new__(AgentLoopWorkerBase)
            worker.config = configuration(root)
            worker.config.omniarl.max_tool_errors = 1
            worker.tokenizer, worker.processor = self.tokenizer, None
            worker.reward_router_address = None
            worker.reward_manager_worker = SimpleNamespace(compute_score=RemoteReward())
            for step_budget, replies in ((10, [response(CREATE, UPDATE), response(final="Task Completed")]),
                                        (10, [response(final="Task Completed")]),
                                        (10, [response(CREATE, UPDATE, {"name": "unavailable_tool", "arguments": {}})]),
                                        (2, [response(CREATE, UPDATE)])):
                worker.config.omniarl.max_env_steps = step_budget
                worker.server_manager = FakeServer(self.tokenizer, replies)
                outputs.append(await worker._run_agent_loop(
                    {"logprobs": True}, {"step": 0, "sample_index": 0, "rollout_n": 2, "validate": False},
                    agent_name="dag_s_agent", omni_task=normalize_task(make_task()), uid="same-task",
                    data_source="omniabench_dag_s", reward_model={"ground_truth": "rubric"}, extra_info={},
                ))
            batch = worker._postprocess(outputs)
        scores = NaiveRewardManager(self.tokenizer, 0)(batch)
        self.assertEqual(scores.sum(-1).tolist(), [1.0, 0.0, 1.0, 1.0])
        self.assertEqual(batch.non_tensor_batch["termination_reason"].tolist(),
                         ["USER_STOP", "USER_STOP", "MAX_TOOL_ERRORS", "MAX_ENV_STEPS"])
        advantages, _ = compute_grpo_outcome_advantage(scores, batch.batch["response_mask"], np.array(["g"] * 4))
        mask = batch.batch["response_mask"].bool()
        self.assertTrue(torch.all(advantages[0][mask[0]] > 0))
        self.assertTrue(torch.all(advantages[1][mask[1]] < 0))
        self.assertTrue(torch.all(advantages[2][mask[2]] > 0))
        self.assertTrue(torch.all(advantages[3][mask[3]] > 0))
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
            self.assertEqual(config.custom_reward_function.reward_kwargs.attempts, 16)
            self.assertEqual(config.custom_reward_function.reward_kwargs.timeout, 180)
            self.assertEqual(config.custom_reward_function.reward_kwargs.total_timeout, 2400)
            self.assertEqual(config.omniarl.max_env_steps, 200)
            self.assertNotIn("max_tool_calls", config.omniarl)
            self.assertEqual(config.omniarl.max_tool_errors, 20)
            self.assertIsNone(config.omniarl.envs_per_worker)
            limits = ("max_new_tokens_per_turn", "max_tool_response_tokens", "max_assistant_turns")
            for name in limits:
                self.assertIsNone(config.omniarl[name])
            explicit = compose(config_name="dag_s_grpo", overrides=[
                "omniarl.envs_per_worker=2", "omniarl.max_env_steps=3",
                "omniarl.max_new_tokens_per_turn=10000", "omniarl.max_tool_response_tokens=4096",
                "omniarl.max_assistant_turns=100"])
            self.assertEqual(explicit.omniarl.envs_per_worker, 2)
            self.assertEqual(explicit.omniarl.max_env_steps, 3)
            self.assertEqual([explicit.omniarl[name] for name in limits], [10000, 4096, 100])
            disabled = compose(config_name="dag_s_grpo", overrides=["omniarl.max_tool_errors=null"])
            self.assertIsNone(disabled.omniarl.max_tool_errors)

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
    async def test_actual_reward_loop_uses_structured_evidence_and_writes_success_and_failure_audits(self):
        from tensordict import TensorDict
        from verl import DataProto
        from verl.experimental.reward.reward_loop.naive import NaiveRewardLoopManager
        from OmniaRL.reward import compute_score

        task = normalize_task(make_task())
        evidence = {"task_text": task["task"], "init_state": {}, "final_state": {}, "messages": [],
                    "trajectory": [], "rubrics": task["rubrics"], "lang": "en", "global_id": "0",
                    "rollout_id": "hook-test", "task_sha256": "test", "termination_reason": "MAX_TOOL_ERRORS"}
        for key in ("truncated", "tool_calls", "tool_errors", "assistant_turns", "observation_truncations",
                    "model_tokens", "prompt_tokens", "response_tokens"):
            evidence[key] = 0
        evidence.update(truncated=True, tool_calls=22, tool_errors=20, env_steps=22,
                        final_state={"events": {"e": "updated"}})
        seen, clients = [], []

        class FakeClient:
            def __init__(self, **kwargs):
                clients.append(kwargs)
                self.chat = SimpleNamespace(completions=self)
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return None
            async def create(self, **kwargs):
                seen.append(kwargs)
                items = [{"tag": r["tag"], "passed": True, "reason": "Verified"} for r in task["rubrics"]]
                if len(seen) < 16:
                    if len(seen) % 2:
                        items[0]["passed"] = "true"
                    else:
                        del items[0]["reason"]
                content = json.dumps({"items": items})
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                                       usage=SimpleNamespace(total_tokens=23))

        with tempfile.TemporaryDirectory() as root:
            reward_options = {}
            async def reward_fn(**kwargs):
                return await compute_score(**kwargs, audit_dir=root, **reward_options)
            data = DataProto(batch=TensorDict({"responses": torch.tensor([[1]]),
                                              "attention_mask": torch.tensor([[1, 1]])}, batch_size=1),
                             non_tensor_batch={"data_source": np.array(["omniabench_dag_s"], dtype=object),
                                               "reward_model": np.array([{"ground_truth": "rubric"}], dtype=object),
                                               "extra_info": np.array([{}], dtype=object),
                                               "tool_extra_fields": np.array([{"omni_evidence": evidence}], dtype=object)})
            manager = NaiveRewardLoopManager(OmegaConf.create({}), SimpleNamespace(decode=lambda *a, **k: "ignored"), reward_fn)
            settings = {"OMNIARL_JUDGE_MODEL": "deepseek-offline-test", "OMNIARL_JUDGE_BASE_URL": "http://unused.invalid/v1",
                        "OMNIARL_JUDGE_API_KEY": "offline-test-placeholder"}
            with patch.dict(os.environ, settings), patch("openai.AsyncOpenAI", FakeClient), \
                    patch("OmniaRL.reward.asyncio.sleep", new_callable=AsyncMock), patch("OmniaRL.reward._LOG"):
                result = await manager.run_single(data)
            self.assertEqual(result["reward_score"], 1.0)
            self.assertEqual(result["reward_extra_info"]["full_success"], 1.0)
            self.assertEqual(result["reward_extra_info"]["tool_errors"], 20)
            self.assertEqual(result["reward_extra_info"]["env_steps"], 22)
            self.assertEqual(result["reward_extra_info"]["truncated"], 1.0)
            self.assertEqual(clients[0]["max_retries"], 0)
            self.assertEqual(clients[0]["timeout"], 180)
            self.assertEqual(seen[0]["extra_body"], {"thinking": {"type": "disabled"}})
            self.assertEqual(seen[0]["temperature"], 0.0)
            audit = json.loads((Path(root) / "hook-test.json").read_text())
            self.assertEqual(audit["status"], "scored")
            self.assertEqual(audit["judge_protocol"], "rubric_decisions_v2")
            self.assertEqual(audit["evidence"], evidence)
            self.assertEqual(audit["grade"]["judge_meta"]["total_tokens"], 23 * 16)
            self.assertEqual(audit["grade"]["judge_meta"]["llm_calls"], 16)
            attempts = audit["grade"]["judge_meta"]["attempt_logs"]
            self.assertEqual(len(attempts), 16)
            self.assertEqual([log["prompt_sha256"] for log in attempts], [digest(c["messages"]) for c in seen])
            self.assertIn("passed", attempts[1]["validation_feedback"])
            self.assertIn("reason for goal", attempts[2]["validation_feedback"])
            self.assertEqual(json.loads(attempts[0]["content"])["items"][0]["passed"], "true")
            self.assertNotIn("reason", json.loads(attempts[1]["content"])["items"][0])
            self.assertEqual(attempts[-1]["validation_error"], "")
            self.assertNotIn("earned_score", json.loads(attempts[-1]["content"])["items"][0])
            self.assertEqual(audit["grade"]["items"][0]["earned_score"], 2)

            legacy_evidence = deepcopy(evidence)
            del legacy_evidence["env_steps"]
            with patch.dict(os.environ, settings), patch("openai.AsyncOpenAI", FakeClient):
                legacy = await compute_score("omniabench_dag_s", "ignored", "rubric",
                                             {"omni_evidence": legacy_evidence}, attempts=1)
            self.assertEqual(legacy["score"], 1.0)
            self.assertNotIn("env_steps", legacy)

            with patch.dict(os.environ, settings), patch("openai.AsyncOpenAI", FakeClient), \
                    patch.object(FakeClient, "create", side_effect=RewardTests.http_error(401)) as create:
                with self.assertRaisesRegex(JudgeError, "HTTP 401"):
                    await manager.run_single(data)
                create.assert_awaited_once()
            audit = json.loads((Path(root) / "hook-test.json").read_text())
            self.assertEqual(audit["status"], "judge_error")
            self.assertEqual(audit["judge_protocol"], "rubric_decisions_v2")
            self.assertEqual(audit["evidence"], evidence)
            self.assertEqual(audit["attempt_logs"][0]["http_status"], 401)
            self.assertIn("HTTP 401", audit["error"])
            self.assertNotIn("grade", audit)

            async def stalled_request(**kwargs):
                await asyncio.Event().wait()
            reward_options["total_timeout"] = 0.02
            with patch.dict(os.environ, settings), patch("openai.AsyncOpenAI", FakeClient), \
                    patch.object(FakeClient, "create", side_effect=stalled_request):
                with self.assertRaisesRegex(JudgeError, "total timeout"):
                    await asyncio.wait_for(manager.run_single(data), timeout=1)
            audit = json.loads((Path(root) / "hook-test.json").read_text())
            self.assertEqual(audit["status"], "judge_error")
            self.assertIn("total timeout", audit["error"])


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
