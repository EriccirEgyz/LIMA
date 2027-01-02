"""Offline checks for Solver and Program in mixed-domain RL."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from OmniaRL.env import AsyncEnvSession, verify_submission
from OmniaRL.preflight import inspect_environments
from OmniaRL.reward import JudgeError, compute_score
from OmniaRL.summarize import summarize
from OmniaRL.tasks import DATA_SOURCES, normalize_task, public_prompt, task_domain, task_fingerprint
from OmniaRL.user_simulator import attach_initial_user


def example(gid=1000000, lang="en"):
    return {
        "global_id": gid, "task_id": "plan", "env_id": "quotes", "lang": lang,
        "task": "Recommend an option and explain the price.",
        "init_config": {"price": 80, "internal": "PRIVATE_STATE"},
        "env_item": {
            "env_class_name": "Quotes",
            "env_class_code": "class Quotes:\n    def get_price(self):\n        return self.price\n",
            "tools": [{"type": "function", "function": {
                "name": "get_price", "description": "Read the price.",
                "parameters": {"type": "object", "properties": {}}}}],
        },
        "rubrics": [{"id": "G1", "section": "general", "points": 2, "text": "PRIVATE_CRITERION"},
                    {"id": "G2", "section": "general", "points": 1, "text": "Explain the recommendation."}],
    }


def program():
    return dict(example(2000000), task="Return the price and name as JSON.",
                ground_truth_answer={"price": 80, "name": "PRIVATE_REFERENCE"},
                verifier_code="""def verify(answer, reference):
    return (0.75 * (answer.get("price") == reference["price"])
            + 0.25 * (answer.get("name") == reference["name"]))
""")


def episode(task, *, reason="USER_STOP", truncated=False, **fields):
    evidence = dict.fromkeys(("tool_calls", "tool_errors", "assistant_turns", "observation_truncations",
                              "model_tokens", "prompt_tokens", "response_tokens", "env_steps",
                              "user_turns", "user_tokens", "tool_tokens"), 0)
    evidence.update(global_id=str(task["global_id"]), task_text=task["task"], task_sha256=task_fingerprint(task),
                    init_state={}, final_state={}, trajectory=[], messages=[], lang=task["lang"],
                    interaction_mode=task.get("interaction_mode", "non_conversation"),
                    domain=task_domain(task), rollout_id=task_domain(task), termination_reason=reason,
                    truncated=truncated)
    evidence.update(fields)
    return evidence


class TaskTests(unittest.TestCase):
    def test_bilingual_teacher_prompt_and_private_fields(self):
        for gid, lang in ((1000000, "cn"), ("1000059", "en")):
            task = normalize_task(example(gid, lang))
            messages, tools = public_prompt(task)
            system = messages[0]["content"]
            self.assertIn("concrete solution" if lang == "en" else "具体方案", system)
            self.assertNotIn("Task Completed", system)
            self.assertEqual(messages[1], {"role": "user", "content": task["task"]})
            self.assertEqual(tools[0]["function"]["name"], "get_price")
            for private in ("PRIVATE_STATE", "PRIVATE_CRITERION", "class Quotes"):
                self.assertNotIn(private, json.dumps([messages, tools]))
            self.assertEqual(task_fingerprint(task), task_fingerprint(normalize_task(task)))

    def test_program_requires_verifier_but_never_uses_rubrics(self):
        for fields in ({"verifier_code": " "}, {"ground_truth_answer": None}, {"interaction_mode": "conversation"}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "Program"):
                normalize_task(dict(program(), **fields))
        task = program()
        del task["rubrics"]
        for lang, rule in (("cn", "JSON 对象"), ("en", "only a JSON object")):
            prepared = normalize_task(dict(task, lang=lang))
            messages, tools = public_prompt(prepared)
            self.assertIn(rule, messages[0]["content"])
            for private in ("Task Completed", "PRIVATE_REFERENCE", "def verify", "PRIVATE_STATE"):
                self.assertNotIn(private, json.dumps([messages, tools]))

    def test_reject_invalid_solver(self):
        with self.assertRaisesRegex(ValueError, "conflicting"):
            normalize_task(dict(example(), route="route4"))
        with self.assertRaisesRegex(ValueError, "non-conversational"):
            normalize_task(dict(example(), interaction_mode="conversation"))
        with self.assertRaisesRegex(ValueError, "rubrics"):
            normalize_task(dict(example(), rubrics=[]))

    def test_four_domain_dataset(self):
        from OmniaRL.dataset import DagSDataset

        class Tokenizer:
            pad_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                return [ord(c) for c in messages[0]["content"]]

        chat = attach_initial_user(example(2), "# Reply: Please check the prices.", "offline-user")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "tasks.json"
            path.write_text(json.dumps([example(3000000), chat, example(), program()]), encoding="utf-8")
            config = SimpleNamespace(max_prompt_length=4096, get={}.get)
            dataset = DagSDataset(path, Tokenizer(), config)
            rows = [dataset[i] for i in range(4)]
        self.assertEqual([r["data_source"] for r in rows],
                         ["omniabench_dag_s", "omniabench_dag", "omniabench_solver", "omniabench_program"])
        self.assertIn("Task Completed", rows[0]["raw_prompt"][0]["content"])
        self.assertEqual(rows[1]["raw_prompt"][1]["content"], chat["initial_user_message"])
        self.assertNotIn("Task Completed", rows[2]["raw_prompt"][0]["content"])
        self.assertEqual(rows[2]["reward_model"], rows[0]["reward_model"])
        self.assertEqual(rows[3]["reward_model"]["ground_truth"], "verifier_terminal_reward")
        self.assertNotIn("PRIVATE_REFERENCE", str(rows[3]["raw_prompt"]))


class ProgramRL(unittest.IsolatedAsyncioTestCase):
    async def score(self, evidence, root=None):
        with patch.dict(os.environ, {"OMNIARL_JUDGE_API_KEY": ""}), \
                patch("openai.AsyncOpenAI", side_effect=AssertionError("Program called a judge")):
            return await compute_score("omniabench_program", '{"price":80}', "unused",
                                       {"omni_evidence": evidence}, audit_dir=root)

    async def test_preflight_and_worker_grade_only_final_submission(self):
        task = normalize_task(program())
        with tempfile.TemporaryDirectory() as root:
            checks = await inspect_environments([task], root, 1)
            self.assertTrue(checks[0]["ok"], checks)
            async with AsyncEnvSession(task, root) as session:
                await session.request("step", name="get_price", arguments={"price": 80})
                before = await session.request("snapshot")
                self.assertIsNone(before["verifier_eval"])
                await session.request("finish", content='{"price":80}')
                after = await session.request("snapshot")
            result = await self.score(episode(task, **after), root)
            self.assertEqual(result["score"], 0.75)
            self.assertEqual(result["verifier_score"], 0.75)
            self.assertEqual(result["full_success"], 0)
            self.assertEqual(result["judge_calls"], 0)
            audit = (Path(root) / "program.json").read_text(encoding="utf-8")
            self.assertNotIn("PRIVATE_REFERENCE", audit)
            self.assertNotIn("def verify", audit)
            self.assertTrue(json.loads(audit)["grade"]["submitted"])

    async def test_no_fallback_to_earlier_answers_tools_or_truncated_tokens(self):
        task = normalize_task(program())
        correct = json.dumps(task["ground_truth_answer"])
        history = [{"role": "assistant", "content": correct, "tool_calls": [
            {"function": {"name": "get_price", "arguments": correct}}]}, {"role": "tool", "content": correct}]
        with tempfile.TemporaryDirectory() as root:
            for reason in ("TIMEOUT", "MAX_RESPONSE_TOKENS", "MAX_ENV_STEPS", "MAX_TOOL_ERRORS", "MODEL_OUTPUT_ERROR"):
                evidence = episode(task, reason=reason, truncated=reason != "MODEL_OUTPUT_ERROR", messages=history,
                                   verifier_eval=None, rollout_id=reason, final_observation=correct)
                self.assertEqual((await self.score(evidence, root))["score"], 0.0)
            invalid = episode(task, verifier_eval=verify_submission(task, "Task Completed"), messages=history)
            self.assertEqual((await self.score(invalid, root))["score"], 0.0)
            report = summarize(Path(root).glob("*.json"), 1)
            self.assertEqual(report["program_no_submission"], 5)
            self.assertEqual(report["program_parse_errors"], 1)
            self.assertEqual(report["verifier_errors"], 0)
            self.assertEqual(report["full_success_rate"], 0)
            self.assertIsNone(report["mean_rubric"])

    async def test_verifier_exception_aborts_and_is_audited(self):
        task = normalize_task(dict(program(), verifier_code="def verify(a, b): raise RuntimeError('broken')"))
        with tempfile.TemporaryDirectory() as root:
            async with AsyncEnvSession(task, root) as session:
                await session.request("finish", content='{"price":80}')
                snapshot = await session.request("snapshot")
            with self.assertRaisesRegex(JudgeError, "broken"):
                await self.score(episode(task, **snapshot), root)
            report = summarize(Path(root).glob("*.json"), 1)
            self.assertEqual(report["verifier_errors"], 1)
            self.assertEqual(report["scored_rollouts"], 0)
            self.assertEqual(report["judge_errors"], 0)
        for result in (None, {}, {"score": float("nan"), "parse_success": True, "verify_success": True}):
            with self.assertRaises(JudgeError):
                await self.score(episode(task, verifier_eval=result))


class SolverRL(unittest.IsolatedAsyncioTestCase):
    async def test_solver_preflight_and_real_tool_step(self):
        task = normalize_task(example())
        answer = "建议选 A，价格为 80 元。"
        with tempfile.TemporaryDirectory() as root:
            checks = await inspect_environments([task], root, 1)
            self.assertTrue(checks[0]["ok"], checks)
            self.assertEqual(checks[0]["domain"], "solver")
            async with AsyncEnvSession(task, root) as session:
                price = await session.request("step", name="get_price", arguments={})
                self.assertEqual(price["observation"]["content"], "80")
                finished = await session.request("finish", content=answer)
                snapshot = await session.request("snapshot")
            self.assertFalse(list(Path(root).iterdir()))
        self.assertTrue(finished["terminated"])
        self.assertEqual(snapshot["env_steps"], 2)
        self.assertEqual(snapshot["trajectory"][-1]["action"]["arguments"]["content"], answer)

    async def test_solver_partial_reward_and_mixed_audit(self):
        answer = "I recommend A at 80."
        raw = json.dumps({"items": [{"tag": "G2", "passed": False, "reason": "No justification."},
                                    {"tag": "G1", "passed": True, "reason": "Correct choice."}]})
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))], usage=None)
        results = []
        with tempfile.TemporaryDirectory() as root, patch("openai.AsyncOpenAI"), \
                patch.dict(os.environ, {"OMNIARL_JUDGE_API_KEY": "offline"}):
            for source in (example(), example(3000000),
                           attach_initial_user(example(2), "# Reply: Prices?", "offline-user")):
                task = normalize_task(source)
                domain = task_domain(task)
                evidence = episode(task, rubrics=task["rubrics"], messages=[{"role": "assistant", "content": answer}])
                with patch("agent.agent_llm_inference._create_chat_completion", new_callable=AsyncMock,
                           return_value=reply) as request:
                    metrics = await compute_score(DATA_SOURCES[domain], "ignored", "rubric",
                                                  {"omni_evidence": evidence}, model="offline",
                                                  base_url="https://unused.invalid", audit_dir=root, attempts=1)
                    prompt = request.await_args.kwargs["messages"][0]["content"]
                    self.assertIn("# final_assistant_response\n" + answer, prompt)
                    self.assertEqual(metrics["score"], 0.6667)
                    self.assertEqual(metrics["judge_calls"], 1)
                    self.assertEqual(metrics["is_solver"], float(domain == "solver"))
                    results.append(metrics)
                    if domain == "solver":
                        missing_domain = {k: v for k, v in evidence.items() if k != "domain"}
                        for invalid in (evidence, missing_domain, dict(missing_domain, global_id=2000000)):
                            with self.assertRaises(JudgeError):
                                await compute_score("omniabench_dag_s", "", "", {"omni_evidence": invalid})
                        request.assert_awaited_once()
            task = normalize_task(program())
            result = verify_submission(task, json.dumps(task["ground_truth_answer"]))
            results.append(await compute_score("omniabench_program", "", "",
                                                {"omni_evidence": episode(task, verifier_eval=result)}, audit_dir=root))
            report = summarize(Path(root).glob("*.json"), 1)
        self.assertTrue(all(r.keys() == results[0].keys() for r in results))
        self.assertEqual(results[-1]["full_success"], 1)
        self.assertEqual(report["mean_rubric"], 0.6667)
        self.assertEqual(report["mean_verifier"], 1.0)
        self.assertAlmostEqual(report["mean_reward"], (3 * 0.6667 + 1) / 4)
        self.assertEqual(report["by_domain"]["solver"]["mean_rubric"], 0.6667)
        self.assertEqual(report["by_interaction_mode"]["non_conversation"]["scored_rollouts"], 3)
        self.assertEqual(report["judge_calls"], 3)
