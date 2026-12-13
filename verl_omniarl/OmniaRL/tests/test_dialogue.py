from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import torch
from omegaconf import OmegaConf

from OmniaRL.agent_loop import DagSAgentLoop
from OmniaRL.dataset import DagSDataset
from OmniaRL.env import AsyncEnvSession, EnvironmentError
from OmniaRL.prepare_dialogue import prepare
from OmniaRL.reward import compute_score, judge_messages
from OmniaRL.runtime import write_json
from OmniaRL.sampler import MixedTaskSampler
from OmniaRL.tasks import load_tasks, normalize_task, public_prompt
from OmniaRL.tests import test_dag_s as baseline
from OmniaRL.user_simulator import (
    UserSimulator, UserSimulatorError, attach_initial_user, parse_user_reply, validate_initial_user,
)


def dialogue_task():
    task = baseline.make_task()
    task["task"] += " PRIVATE_GOAL_SENTINEL"
    task["persona"] = "PRIVATE_PERSONA_SENTINEL"
    return normalize_task(attach_initial_user(task, "# Reply: Help me with an event.", "offline-user"))


def user_response(text):
    return {"content": text, "finish_reason": "stop", "tool_calls": None, "total_tokens": 7}


class PreparationTests(unittest.IsolatedAsyncioTestCase):
    def test_private_task_context_stays_out_of_public_prompt(self):
        task = dialogue_task()
        messages, tools = public_prompt(task)
        public = json.dumps([messages, tools])
        self.assertIn(task["initial_user_message"], public)
        for hidden in ("PRIVATE_GOAL_SENTINEL", "PRIVATE_PERSONA_SENTINEL", "PRIVATE_STATE_SENTINEL",
                       "PRIVATE_RUBRIC_SENTINEL", "class TestEnvironment"):
            self.assertNotIn(hidden, public)
        self.assertIn("PRIVATE_GOAL_SENTINEL", task["user_simulator"]["initial_messages"][0]["content"])
        for field in ("task", "initial_user_message"):
            invalid = deepcopy(task)
            invalid[field] += " changed"
            with self.assertRaises(ValueError):
                normalize_task(invalid)

    def test_native_user_parsing_and_invalid_initial_stop(self):
        self.assertEqual(parse_user_reply("# Thought: done\n# Reply: Hello"), "Hello")
        self.assertEqual(parse_user_reply("# Reply: done ###STOP###"), "###STOP###")
        for text in (None, "", "   "):
            with self.assertRaises(UserSimulatorError):
                parse_user_reply(text)
        with self.assertRaises(UserSimulatorError):
            attach_initial_user(baseline.make_task(), "###STOP###", "offline-user")

    async def test_preparation_cache_is_reusable_and_detects_changed_task(self):
        task = normalize_task(baseline.make_task())
        config = {"model": "offline-user"}
        with tempfile.TemporaryDirectory() as root, patch.object(UserSimulator, "reply", new_callable=AsyncMock) as api:
            first = await prepare([task], Path(root), config, {str(task["global_id"]): "Hello"})
            again = await prepare([task], Path(root), config)
            self.assertEqual(first, again)
            api.assert_not_called()
            write_json(Path(root) / "train.json", first)
            self.assertEqual(load_tasks(Path(root) / "train.json"), first)
            task["task"] += " another goal"
            with self.assertRaisesRegex(ValueError, "another task/model/prompt"):
                await prepare([task], Path(root), config)

    async def test_preflight_checks_both_modes_without_api(self):
        from OmniaRL.preflight import inspect_environments

        with tempfile.TemporaryDirectory() as root, patch.object(UserSimulator, "reply", new_callable=AsyncMock) as api:
            checks = await inspect_environments([normalize_task(baseline.make_task()), dialogue_task()], root, 2)
        self.assertTrue(all(row["ok"] for row in checks), checks)
        self.assertEqual({row["interaction_mode"] for row in checks}, {"conversation", "non_conversation"})
        api.assert_not_called()

    def test_training_checks_user_model_and_credentials_before_rollout(self):
        from OmniaRL.train import validate_dialogue

        with patch.dict(os.environ, {"OMNIARL_USER_API_KEY": "offline-placeholder"}, clear=True):
            validate_dialogue([baseline.make_task()], {})
            with self.assertRaises(UserSimulatorError):
                validate_dialogue([dialogue_task()], {})
            settings = {"user": {"model": "offline-user", "base_url": "http://unused.invalid/v1"}}
            validate_dialogue([dialogue_task()], settings)
            settings["user"]["model"] = "different-model"
            with self.assertRaisesRegex(UserSimulatorError, "differs"):
                validate_dialogue([dialogue_task()], settings)


class SimulatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_initial_request_can_recover_on_sixteenth_attempt(self):
        request = AsyncMock(side_effect=[user_response("###STOP###")] * 15 + [user_response("Help me.")])
        simulator = UserSimulator([], {"model": "offline-user"}, request=request)
        with patch("OmniaRL.user_simulator.asyncio.sleep", new_callable=AsyncMock) as sleep, \
                patch("OmniaRL.runtime.random.uniform", return_value=1):
            _, public = await simulator.reply([{"role": "user", "content": "Hello"}], initial=True)
        self.assertEqual(public, "Help me.")
        self.assertEqual(request.await_count, 16)
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [5, 10, 20, 40] + [60] * 11)

    async def test_each_reply_gets_a_fresh_budget_shared_by_transport_and_invalid_replies(self):
        failures = [baseline.RewardTests.http_error(504), user_response("")] * 8
        request = AsyncMock(side_effect=[user_response("First reply")] + failures + [user_response("Too late")])
        simulator = UserSimulator.from_task(dialogue_task(), {"model": "offline-user"}, request=request)
        self.assertEqual(await simulator.respond("First question"), "First reply")
        history = deepcopy(simulator.messages)
        with patch("OmniaRL.user_simulator.asyncio.sleep", new_callable=AsyncMock) as sleep:
            with self.assertRaisesRegex(UserSimulatorError, "16 attempts"):
                await simulator.respond("Second question")
        self.assertEqual(request.await_count, 17)
        self.assertEqual(sleep.await_count, 15)
        self.assertEqual(simulator.messages, history)

    async def test_retry_after_applies_only_to_the_failed_request(self):
        error = baseline.RewardTests.http_error(429, {"Retry-After": "45"})
        request = AsyncMock(side_effect=[error, user_response(""), user_response("Done")])
        simulator = UserSimulator.from_task(dialogue_task(), {"model": "offline-user"}, request=request)
        with patch("OmniaRL.user_simulator.asyncio.sleep", new_callable=AsyncMock) as sleep, \
                patch("OmniaRL.runtime.random.uniform", return_value=1):
            self.assertEqual(await simulator.respond("Hello"), "Done")
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [45, 10])

    async def test_retry_after_and_requests_share_total_timeout(self):
        clock = SimpleNamespace(now=0)

        async def request(messages):
            clock.now += 10
            raise baseline.RewardTests.http_error(429, {"Retry-After": "1100"})

        async def sleep(delay):
            clock.now += delay

        simulator = UserSimulator.from_task(dialogue_task(), {"model": "offline-user"}, request=request)
        with patch("OmniaRL.user_simulator.time", SimpleNamespace(monotonic=lambda: clock.now)), \
                patch("OmniaRL.user_simulator.asyncio.sleep", side_effect=sleep) as sleeper, \
                patch("OmniaRL.user_simulator.asyncio.wait_for", wraps=asyncio.wait_for) as wait_for:
            with self.assertRaisesRegex(UserSimulatorError, "total timeout"):
                await simulator.respond("Hello")
        self.assertEqual([call.args[1] for call in wait_for.await_args_list], [120, 90])
        sleeper.assert_awaited_once_with(1100)
        self.assertEqual(clock.now, 1120)

    async def test_independent_histories_and_commit_only_valid_response(self):
        seen = []
        async def request(messages):
            seen.append(deepcopy(messages))
            return user_response("" if len(seen) == 1 else "# Reply: Change the title.")

        task = dialogue_task()
        first = UserSimulator.from_task(task, {"model": "offline-user"}, request=request)
        other = UserSimulator.from_task(task, {"model": "offline-user"}, request=request)
        with patch("OmniaRL.user_simulator.asyncio.sleep", new_callable=AsyncMock):
            self.assertEqual(await first.respond("What title?"), "Change the title.")
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0][-1], {"role": "user", "content": "[Agent] What title?"})
        self.assertEqual(len(first.messages), 5)
        self.assertEqual(len(other.messages), 3)
        self.assertEqual(first.calls, 2)
        self.assertEqual(first.tokens, 14)
        validate_initial_user(task)

    async def test_invalid_and_truncated_replies_exhaust_shared_attempts(self):
        request = AsyncMock(side_effect=[user_response(""),
            {**user_response("cut off"), "finish_reason": "length"}, user_response(" ")])
        simulator = UserSimulator.from_task(dialogue_task(), {"model": "offline-user", "attempts": 3}, request=request)
        with patch("OmniaRL.user_simulator.asyncio.sleep", new_callable=AsyncMock):
            with self.assertRaises(UserSimulatorError):
                await simulator.respond("Hello")
        self.assertEqual(request.await_count, 3)
        self.assertEqual(len(simulator.messages), 3)

    async def test_non_retryable_http_error_and_retryable_rate_limit(self):
        for status, count in ((401, 1), (429, 3)):
            with self.subTest(status=status):
                request = AsyncMock(side_effect=baseline.RewardTests.http_error(status))
                simulator = UserSimulator.from_task(dialogue_task(), {"model": "offline-user", "attempts": 3}, request=request)
                with patch("OmniaRL.user_simulator.asyncio.sleep", new_callable=AsyncMock):
                    with self.assertRaises(UserSimulatorError):
                        await simulator.respond("Hello")
                self.assertEqual(request.await_count, count)

    async def test_timeout_and_cancellation_do_not_commit_a_reply(self):
        async def slow(messages):
            await asyncio.sleep(10)
        simulator = UserSimulator.from_task(dialogue_task(),
            {"model": "offline-user", "attempts": 1, "timeout": 0.01}, request=slow)
        with self.assertRaises(UserSimulatorError):
            await simulator.respond("Hello")
        self.assertEqual(len(simulator.messages), 3)
        simulator.request = AsyncMock(side_effect=asyncio.CancelledError)
        with self.assertRaises(asyncio.CancelledError):
            await simulator.respond("Hello")
        self.assertEqual(simulator.calls, 2)

    async def test_async_client_uses_native_request_and_closes(self):
        client = SimpleNamespace(close=AsyncMock())
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content="# Reply: Thanks ###STOP###", tool_calls=None), finish_reason="stop")],
            usage=SimpleNamespace(total_tokens=11))
        request = AsyncMock(return_value=completion)
        with patch.dict(os.environ, {"OMNIARL_USER_API_KEY": "offline-placeholder"}), \
                patch("openai.AsyncOpenAI", return_value=client) as constructor, \
                patch("agent.agent_llm_inference._create_chat_completion", request):
            async with UserSimulator.from_task(dialogue_task(),
                    {"model": "offline-user", "base_url": "http://unused.invalid/v1"}) as simulator:
                self.assertEqual(await simulator.respond("Done"), "###STOP###")
                self.assertEqual(simulator.tokens, 11)
        self.assertFalse(request.call_args.kwargs["enable_thinking"])
        self.assertIsNone(request.call_args.kwargs["max_tokens"])
        self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)
        client.close.assert_awaited_once()


class DialogueRolloutTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        baseline.RolloutTests.setUpClass.__func__(cls)

    async def run_loop(self, replies, users, root, modify=None):
        task = dialogue_task()
        cfg = baseline.configuration(root)
        cfg.actor_rollout_ref.rollout.response_length = 4096
        cfg.omniarl.user = {"model": "offline-user"}
        cfg.omniarl.max_new_tokens_per_turn = 8192
        if modify:
            modify(cfg)
        server = baseline.FakeServer(self.tokenizer, replies)
        request = AsyncMock(side_effect=[user_response(u) if isinstance(u, str) else u for u in users])
        simulator = UserSimulator.from_task(task, dict(cfg.omniarl.user), request=request)
        loop = DagSAgentLoop(SimpleNamespace(config=cfg), server, self.tokenizer, None)
        with patch.object(UserSimulator, "from_task", return_value=simulator):
            output = await loop.run({"logprobs": True}, omni_task=task, uid="group")
        return output, server, simulator

    async def test_full_dialogue_preserves_native_state_sampled_tokens_and_masks(self):
        replies = [baseline.response(final="Which event?"), baseline.response(baseline.CREATE),
                   baseline.response(final="Created it."), baseline.response(baseline.UPDATE),
                   baseline.response(final="Updated it.")]
        with tempfile.TemporaryDirectory() as root:
            output, server, simulator = await self.run_loop(replies,
                ["Create event e.", "Change its title to updated.", "###STOP###"], root)
            path = Path(root) / "tasks.json"
            write_json(path, [dialogue_task()])
            dataset = DagSDataset([path], self.tokenizer, baseline.configuration(root).data)
            self.assertEqual(dataset[0]["raw_prompt_ids"], output.prompt_ids)
            self.assertEqual(dataset[0]["data_source"], "omniabench_dag")
            first = dataset[0]
            first["omni_task"]["user_simulator"]["initial_messages"].append({"role": "user", "content": "Changed"})
            self.assertEqual(len(dataset[0]["omni_task"]["user_simulator"]["initial_messages"]), 3)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["final_state"]["events"], {"e": "updated"})
        self.assertEqual((evidence["env_steps"], evidence["tool_calls"], evidence["user_turns"]), (5, 2, 4))
        self.assertEqual(evidence["termination_reason"], "USER_STOP")
        self.assertFalse(evidence["truncated"])
        kept = [token for token, mask in zip(output.response_ids, output.response_mask, strict=True) if mask]
        self.assertEqual(kept, sum(server.generated, []))
        self.assertEqual(evidence["response_tokens"], evidence["model_tokens"] + evidence["user_tokens"] + evidence["tool_tokens"])
        self.assertGreater(evidence["user_tokens"], 0)
        self.assertEqual(output.response_logprobs, [-0.25 if mask else 0 for mask in output.response_mask])
        self.assertIn("Change its title to updated.", self.tokenizer.decode(server.prompts[-1]))
        for prompt in server.prompts:
            for hidden in ("PRIVATE_GOAL_SENTINEL", "PRIVATE_PERSONA_SENTINEL", "PRIVATE_STATE_SENTINEL", "PRIVATE_RUBRIC_SENTINEL"):
                self.assertNotIn(hidden, self.tokenizer.decode(prompt))
        self.assertEqual(simulator.calls, 3)
        self.assertNotIn("Plan.", simulator.messages[-2]["content"])
        self.assertEqual(evidence["messages"][-1], {"role": "user", "content": "###STOP###"})
        self.assertEqual(evidence["trajectory"][0]["observation"]["content"], dialogue_task()["initial_user_message"])
        self.assertTrue(any(step.get("state_diff") for step in evidence["trajectory"][1:]))

    async def test_user_stop_on_last_step_and_non_stop_budget(self):
        for user, reason, truncated in (("###STOP###", "USER_STOP", False), ("Keep going", "MAX_ENV_STEPS", True)):
            with self.subTest(user=user), tempfile.TemporaryDirectory() as root:
                output, server, _ = await self.run_loop([baseline.response(final="Done")], [user], root,
                    lambda cfg: setattr(cfg.omniarl, "max_env_steps", 1))
            evidence = output.extra_fields["omni_evidence"]
            self.assertEqual(evidence["termination_reason"], reason)
            self.assertEqual(evidence["truncated"], truncated)
            self.assertEqual(evidence["env_steps"], 1)
            self.assertEqual(len(server.generated), 1)

    async def test_format_failure_does_not_call_user_or_execute_tools(self):
        with tempfile.TemporaryDirectory() as root:
            output, _, simulator = await self.run_loop(["<think>Plan.</think><tool_call>{broken}<|im_end|>"], [], root)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "MODEL_OUTPUT_ERROR")
        self.assertEqual(evidence["env_steps"], 0)
        self.assertEqual(simulator.calls, 0)

    async def test_tool_error_stops_mid_batch_and_retains_progress(self):
        unknown = {"name": "unavailable", "arguments": {}}
        replies = [baseline.response(baseline.CREATE, unknown, unknown, baseline.UPDATE)]
        with tempfile.TemporaryDirectory() as root:
            output, _, simulator = await self.run_loop(replies, [], root,
                lambda cfg: setattr(cfg.omniarl, "max_tool_errors", 2))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "MAX_TOOL_ERRORS")
        self.assertEqual(evidence["tool_errors"], 2)
        self.assertEqual(evidence["final_state"]["events"], {"e": "initial"})
        self.assertEqual(simulator.calls, 0)

    async def test_8192_token_cap_prevents_executing_truncated_action(self):
        def modify(cfg):
            cfg.actor_rollout_ref.rollout.response_length = 20000
        text = "<think>" + " word" * 9000 + "</think>" + baseline.response(baseline.CREATE)
        with tempfile.TemporaryDirectory() as root:
            output, server, simulator = await self.run_loop([text], [], root, modify)
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(len(server.generated[0]), 8192)
        self.assertEqual(evidence["termination_reason"], "MAX_TURN_TOKENS")
        self.assertEqual(evidence["env_steps"], 0)
        self.assertEqual(simulator.calls, 0)

    async def test_user_response_that_cannot_fit_is_kept_in_evidence_not_partially_injected(self):
        long_user = "More details " * 400 + "USER_TAIL_SENTINEL"
        with tempfile.TemporaryDirectory() as root:
            output, server, _ = await self.run_loop([baseline.response(final="What else?")], [long_user], root,
                lambda cfg: setattr(cfg.actor_rollout_ref.rollout, "response_length", 100))
        evidence = output.extra_fields["omni_evidence"]
        self.assertEqual(evidence["termination_reason"], "MAX_RESPONSE_TOKENS")
        self.assertEqual(evidence["messages"][-1]["content"], long_user)
        self.assertEqual(output.response_ids, server.generated[0])
        self.assertIn("USER_TAIL_SENTINEL", judge_messages(evidence)[0]["content"])
        self.assertIn(dialogue_task()["initial_user_message"], judge_messages(evidence)[0]["content"])

    async def test_simulator_failure_propagates_and_cleans_environment(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(UserSimulatorError):
                await self.run_loop([baseline.response(final="What else?")], [user_response("")], root,
                    lambda cfg: setattr(cfg.omniarl.user, "attempts", 1))
            self.assertEqual(list(Path(root).iterdir()), [])

    async def test_native_conversations_are_isolated_and_require_user_reply(self):
        with tempfile.TemporaryDirectory() as root:
            async with AsyncEnvSession(dialogue_task(), root) as first, AsyncEnvSession(dialogue_task(), root) as second:
                await first.request("step", **baseline.CREATE)
                ongoing = await first.request("finish", content="Created", user_response="Use '# Reply:' as title")
                self.assertFalse(ongoing["terminated"])
                self.assertEqual(ongoing["observation"]["content"], "Use '# Reply:' as title")
                self.assertEqual((await second.request("snapshot"))["final_state"]["events"], {})
                with self.assertRaises(EnvironmentError):
                    await second.request("finish", content="Done")
                self.assertEqual((await second.request("snapshot"))["env_steps"], 0)
                self.assertTrue((await first.request("finish", content="Done", user_response="###STOP###"))["terminated"])

    async def test_rubric_reward_scores_partial_state_independently_of_user_stop(self):
        from OmniaRL.summarize import summarize

        task = dialogue_task()
        items = [{**r, "passed": i == 0, "earned_score": r["points"] if i == 0 else 0}
                 for i, r in enumerate(task["rubrics"])]
        class Client:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=self)
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def create(self, **kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content=json.dumps({"items": items, "avg_result": 0, "earned_score": 2, "total_score": 3})))],
                    usage=SimpleNamespace(total_tokens=23))
        with tempfile.TemporaryDirectory() as root:
            output, _, _ = await self.run_loop([baseline.response(baseline.CREATE), baseline.response(final="Done")],
                                              ["###STOP###"], root)
            evidence = output.extra_fields["omni_evidence"]
            with patch.dict(os.environ, {"OMNIARL_JUDGE_API_KEY": "offline-placeholder"}), patch("openai.AsyncOpenAI", Client):
                result = await compute_score("omniabench_dag", "ignored", "rubric", {"omni_evidence": evidence},
                    model="offline-judge", base_url="http://unused.invalid/v1", attempts=1, audit_dir=root)
            self.assertAlmostEqual(result["score"], 2 / 3, places=3)
            self.assertEqual(result["full_success"], 0)
            self.assertEqual(result["user_tokens"], 0)  # Terminal STOP needs no next actor invocation.
            self.assertEqual(result["user_api_tokens"], 7)
            report = summarize(list(Path(root).glob("*.json")), 1)
            self.assertEqual(report["by_interaction_mode"]["conversation"]["scored_rollouts"], 1)
            self.assertEqual(report["user_api_calls"], 1)

    async def test_mixed_verl_batch_preserves_masks_and_separate_grpo_groups(self):
        from verl.experimental.agent_loop.agent_loop import AgentLoopWorkerBase, register
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
        from verl.workers.reward_manager.naive import NaiveRewardManager

        class RemoteReward:
            async def remote(self, data):
                evidence = data.non_tensor_batch["tool_extra_fields"][0]["omni_evidence"]
                metrics = await compute_score(data.non_tensor_batch["data_source"][0], "ignored", "rubric",
                    {"omni_evidence": evidence}, model="offline-judge", base_url="http://unused.invalid/v1")
                return {"reward_score": metrics["score"], "reward_extra_info": metrics}

        async def grade(evidence, request, **kwargs):
            success = evidence["final_state"]["events"].get("e") == "updated"
            return {"avg_result": float(success), "items": [{"passed": success}],
                    "judge_meta": {"llm_calls": 1, "total_tokens": 0, "elapsed_seconds": 0}}

        def simulator(task, settings):
            request = AsyncMock(side_effect=[user_response("Please complete the event."), user_response("###STOP###")])
            return UserSimulator(task["user_simulator"]["initial_messages"], settings, request=request)

        register("dag_s_agent")(DagSAgentLoop)
        outputs, expected_masks = [], []
        with tempfile.TemporaryDirectory() as root:
            worker = AgentLoopWorkerBase.__new__(AgentLoopWorkerBase)
            worker.config = baseline.configuration(root)
            worker.config.actor_rollout_ref.rollout.response_length = 4096
            worker.config.omniarl.user = {"model": "offline-user"}
            worker.tokenizer, worker.processor = self.tokenizer, None
            worker.reward_router_address = None
            worker.reward_manager_worker = SimpleNamespace(compute_score=RemoteReward())
            for conversation, success in ((True, True), (True, False), (False, True), (False, False)):
                task = dialogue_task() if conversation else normalize_task(baseline.make_task())
                replies = [baseline.response(final="Any details?")] if conversation else []
                if success:
                    replies.append(baseline.response(baseline.CREATE, baseline.UPDATE))
                replies.append(baseline.response(final="Done"))
                worker.server_manager = baseline.FakeServer(self.tokenizer, replies)
                with patch.object(UserSimulator, "from_task", side_effect=simulator), \
                        patch("openai.AsyncOpenAI", return_value=MagicMock()), \
                        patch("OmniaRL.reward.judge_evidence", side_effect=grade), \
                        patch.dict(os.environ, {"OMNIARL_JUDGE_API_KEY": "offline-placeholder"}):
                    outputs.append(await worker._run_agent_loop(
                        {"logprobs": True}, {"step": 0, "sample_index": 0, "rollout_n": 2, "validate": False},
                        agent_name="dag_s_agent", omni_task=task, uid="dialogue" if conversation else "dag_s",
                        data_source="omniabench_dag" if conversation else "omniabench_dag_s",
                        reward_model={"ground_truth": "rubric"}, extra_info={},
                    ))
                expected_masks.append(sum(map(len, worker.server_manager.generated)))
            batch = worker._postprocess(outputs)
        scores = NaiveRewardManager(self.tokenizer, 0)(batch)
        self.assertEqual(scores.sum(-1).tolist(), [1, 0, 1, 0])
        mask = batch.batch["response_mask"].bool()
        self.assertEqual(mask.sum(-1).tolist(), expected_masks)
        self.assertEqual(batch.non_tensor_batch["user_api_calls"].tolist(), [2, 2, 0, 0])
        advantages, _ = compute_grpo_outcome_advantage(scores, batch.batch["response_mask"],
                                                      np.array(["dialogue", "dialogue", "dag_s", "dag_s"]))
        self.assertTrue(torch.all(advantages[~mask] == 0))
        for i in (0, 2):
            self.assertTrue(torch.all(advantages[i][mask[i]] > 0))
            self.assertTrue(torch.all(advantages[i + 1][mask[i + 1]] < 0))


class IndexedTasks:
    def __init__(self, non_conversation=5, conversation=3):
        self.tasks = [{"global_id": i, "interaction_mode": "non_conversation" if i < non_conversation else "conversation"}
                      for i in range(non_conversation + conversation)]
    def __len__(self):
        return len(self.tasks)
    def __getitem__(self, index):
        return index


class SamplerTests(unittest.TestCase):
    def settings(self, fraction=0.5):
        return OmegaConf.create({"train_batch_size": 4, "seed": 42, "sampler": {"conversation_fraction": fraction}})

    def test_exact_batch_quotas_coverage_and_reproducibility(self):
        dataset = IndexedTasks()
        sampler = MixedTaskSampler(dataset, self.settings())
        sequence = list(sampler)
        self.assertEqual(len(sequence), 12)
        self.assertEqual(set(sequence), set(range(len(dataset))))
        self.assertEqual(sequence, list(MixedTaskSampler(dataset, self.settings())))
        for start in range(0, len(sequence), 4):
            self.assertEqual(sum(index >= 5 for index in sequence[start:start + 4]), 2)
        self.assertNotEqual(sequence, list(sampler))

    def test_stateful_dataloader_resume_matches_uninterrupted_next_epoch(self):
        from torchdata.stateful_dataloader import StatefulDataLoader

        dataset = IndexedTasks()
        def loader():
            return StatefulDataLoader(dataset, batch_size=4, sampler=MixedTaskSampler(dataset, self.settings()), num_workers=0)
        first = loader()
        iterator = iter(first)
        next(iterator)
        state = deepcopy(first.state_dict())
        remaining = [batch.tolist() for batch in iterator]
        following = [batch.tolist() for batch in first]
        resumed = loader()
        resumed.load_state_dict(state)
        self.assertEqual([batch.tolist() for batch in resumed], remaining)
        self.assertEqual([batch.tolist() for batch in resumed], following)

    def test_invalid_mixtures_and_changed_resume_are_rejected(self):
        for fraction in (-0.1, 1.1, 0.3):
            with self.assertRaises(ValueError):
                MixedTaskSampler(IndexedTasks(), self.settings(fraction))
        with self.assertRaises(ValueError):
            MixedTaskSampler(IndexedTasks(conversation=0), self.settings())
        original = MixedTaskSampler(IndexedTasks(), self.settings())
        next(iter(original))
        changed = MixedTaskSampler(IndexedTasks(), self.settings(0.25))
        with self.assertRaises(ValueError):
            changed.load_state_dict(original.state_dict())
        self.assertEqual(set(MixedTaskSampler(IndexedTasks(), self.settings(1))), {5, 6, 7})

    def test_mixed_hydra_config_is_loadable_by_verl(self):
        from hydra import compose, initialize_config_dir
        from verl.trainer.main_ppo import create_rl_sampler
        from verl.utils.config import validate_config

        repo = Path(__file__).resolve().parents[2]
        values = {"OMNIARL_REPO_ROOT": str(repo), "OMNIARL_TRAIN_FILE": "/unused/tasks.json",
                  "OMNIARL_LOG_ROOT": "/unused/logs", "OMNIARL_CACHE_ROOT": "/unused/cache",
                  "OMNIARL_RAY_ROOT": "/unused/ray", "OMNIABENCH_EVALUATION_ROOT": "/unused/evaluation",
                  "PYTHONPATH": str(repo), "NGPUS_PER_NODE": "1"}
        with patch.dict(os.environ, values), initialize_config_dir(version_base=None, config_dir=str(repo / "OmniaRL/configs")):
            config = compose(config_name="mixed_grpo")
            validate_config(config, use_reference_policy=True, use_critic=False)
            self.assertEqual(config.omniarl.max_new_tokens_per_turn, 8192)
            self.assertEqual(config.data.max_response_length, 24576)
            self.assertEqual(config.omniarl.max_env_steps, 200)
            self.assertEqual(config.omniarl.max_tool_errors, 20)
            user = config.omniarl.user
            self.assertEqual((user.attempts, user.timeout, user.total_timeout), (16, 120, 1200))
            self.assertIsInstance(create_rl_sampler(config.data, IndexedTasks()), MixedTaskSampler)
            original = compose(config_name="dag_s_grpo")
            self.assertIsNone(original.omniarl.max_new_tokens_per_turn)
            # Hydra requires separate primary files; keep their common training settings equal.
            config.data.sampler = original.data.sampler
            config.omniarl.max_new_tokens_per_turn = None
            del config.omniarl.user
            config.trainer.experiment_name = original.trainer.experiment_name
            self.assertEqual(OmegaConf.to_container(config, resolve=False), OmegaConf.to_container(original, resolve=False))


if __name__ == "__main__":
    unittest.main()
