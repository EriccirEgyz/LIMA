"""Native environment sessions, one subprocess and workspace per rollout."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import signal
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

from OmniaRL.runtime import json_default, load_runtime
from OmniaRL.tasks import normalize_task, task_domain


class EnvironmentError(RuntimeError):
    """An environment infrastructure failure; never convert this into reward zero."""


def verify_submission(task: dict, content: str) -> dict:
    """Run the native verifier inside the episode worker with just the submitted reply."""
    load_runtime()
    from result_evaluator import evaluate_verifier

    result = evaluate_verifier(task, {"messages": [{"role": "assistant", "content": content}]})
    if isinstance(result.get("score"), float) and not math.isfinite(result["score"]):
        result.update(score=None, verify_success=False, error="Non-finite verifier score")
    # The submitted text is already in the trajectory. Keep private grading inputs in the worker.
    return {key: result[key] for key in ("parse_success", "verify_success", "score", "error") if key in result}


class NativeSession:
    """Used only inside an isolated process (or sequential unit tests)."""

    def __init__(self, task: dict, workspace: str, seed: int):
        load_runtime()
        from omniabench_env.rl_non_conv_env import OmniaBenchNonConvRLEnv
        from omniabench_env.rl_conv_env import OmniaBenchConvRLEnv
        from omniabench_env.base_env import OmniaBenchBaseEnv
        from omniabench_env.utils.env_util import _resolve_task_scoped_fs_root

        task = normalize_task(task)
        domain = task_domain(task)
        self.program = domain == "program"
        self.verifier_eval = None
        self.conversation = task.get("interaction_mode") == "conversation"
        self.initial_user_message = task.get("initial_user_message")
        workspace = Path(workspace).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        source_bundle = os.environ.pop("OMNIABENCH_FS_BUNDLE_ROOT", "")
        bootstrap = task.pop("fs_runtime_bootstrap", {}) or {}
        source = None
        if source_bundle:
            source = _resolve_task_scoped_fs_root(source_bundle, str(task["env_id"]), str(task["task_id"]))
        elif bootstrap.get("fixture_root_dir") or bootstrap.get("sandbox_root_dir"):
            source = Path(bootstrap.get("fixture_root_dir") or bootstrap["sandbox_root_dir"])
        os.environ["OMNIABENCH_FS_TMP_ROOT"] = str(workspace)
        # An input bundle is an immutable fixture: native code must only see its private copy.
        if source is not None and source.is_dir():
            destination = _resolve_task_scoped_fs_root(str(workspace), str(task["env_id"]), str(task["task_id"]))
            shutil.copytree(source, destination, dirs_exist_ok=False)
            os.environ["OMNIABENCH_FS_BUNDLE_ROOT"] = str(workspace)
        elif source is not None and not task.get("fs_inputs"):
            raise EnvironmentError(f"Filesystem fixture is unavailable: {source}")

        class BufferedUser:
            # API calls happen asynchronously in the rollout worker, never inside tool RPCs.
            pending = None

            def get_init_reply(self, **kwargs):
                return task["initial_user_message"]

            def user_step(self, agent_response):
                if self.pending is None:
                    raise EnvironmentError("A user reply must be supplied before a conversation step")
                reply, self.pending = self.pending, None
                return reply

            def get_messages(self):
                return []

        conversation = self.conversation
        native_base = OmniaBenchConvRLEnv if conversation else OmniaBenchNonConvRLEnv

        class InlineTaskEnv(native_base):
            def __init__(self):
                if conversation:
                    self.user_agent = BufferedUser()
                    OmniaBenchBaseEnv.__init__(self, mode="train", verbose=False)
                else:
                    super().__init__(mode="train", verbose=False)

            def load_task_items(self):
                return [deepcopy(task)]

            def is_action_terminated(self, action):
                if domain in ("solver", "program"):
                    # Both domains end with an answer instead of the DAG-S completion phrase.
                    return action["name"] == "chat_with_user"
                return super().is_action_terminated(action)

            def calculate_reward(self, *args):
                if not conversation:
                    return super().calculate_reward(*args)
                # Dialogue reward is computed by the terminal rubric hook.
                self.checklist_eval = {"count": 0, "avg_result": 0.0, "items": []}
                return 0.0

        self.env = InlineTaskEnv()
        self.observation, self.info = self.env.reset(seed=seed, task_index=0)
        self.tool_names = {tool["function"]["name"] for tool in self.env.tools}
        self.env_steps = 0

    def _step_result(self, observation, terminated, truncated, info) -> dict:
        # Match native TaskSolveAgent: one completed environment action is one step.
        self.env_steps += 1
        return {"observation": observation, "terminated": terminated, "truncated": truncated,
                "env_steps": self.env_steps,
                "info": {key: info[key] for key in ("error_type", "tool_exception", "dropped_arguments",
                                                    "termination_reason") if key in info}}

    def step(self, name: str, arguments: dict) -> dict:
        call = {"name": name, "arguments": deepcopy(arguments)}
        if name not in self.tool_names:
            observation = {"type": "tool", "content": f"Error: tool {name!r} is not available"}
            self.env._record_step(call, observation, False, 0.0)
            return self._step_result(observation, False, False, {"error_type": "invalid_action"})
        action = {"tool_calls": [{"type": "function", "function": call}]}
        observation, _, terminated, truncated, info = self.env.step(action)
        return self._step_result(observation, terminated, truncated, info)

    def finish(self, content: str, user_response: str | None = None) -> dict:
        if self.conversation:
            # The simulator has already parsed this public reply. Do not parse it twice:
            # a literal '# Reply:' inside the user's message must remain unchanged.
            if not isinstance(user_response, str) or not user_response.strip():
                raise EnvironmentError("A nonempty parsed user reply is required for a conversation step")
            self.env.user_agent.pending = user_response
        elif user_response is not None:
            raise ValueError("A non-conversational task cannot receive a simulated user reply")
        observation, _, terminated, truncated, info = self.env.step({"content": content})
        if self.program and terminated and not truncated and info.get("termination_reason") == "USER_STOP":
            self.verifier_eval = verify_submission(self.env.task_item, content)
        return self._step_result(observation, terminated, truncated, info)

    def snapshot(self) -> dict:
        from omniabench_env.utils.env_util import get_state_info

        # The native judge consumes actions/observations, not a full state copy at every step.
        trajectory = [{k: v for k, v in step.items()
                       if k != "state_snapshot" and (self.conversation or k != "state_diff")}
                      for step in self.env.trajectory]
        if self.conversation and trajectory:
            trajectory[0]["observation"] = {"type": "user", "content": self.initial_user_message}
        snapshot = {"init_state": self.env.init_state, "final_state": get_state_info(self.env.env_instance),
                    "trajectory": trajectory, "env_steps": self.env_steps}
        if self.program:
            snapshot["verifier_eval"] = self.verifier_eval
        return deepcopy(snapshot)


class AsyncEnvSession:
    def __init__(self, task: dict, runtime_root: str, seed: int = 42, timeout: float = 60):
        self.task = task
        self.runtime_root = Path(runtime_root)
        self.seed = seed
        self.timeout = timeout
        self.process = None
        self.temporary = None

    async def __aenter__(self):
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="episode-", dir=self.runtime_root)
        repo = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            self.process = await asyncio.create_subprocess_exec(
                sys.executable, "-B", "-u", "-m", "OmniaRL.env_worker",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=None, cwd=repo, env=env, limit=64 * 1024 * 1024, start_new_session=os.name == "posix",
            )
            await self.request("reset", task=self.task, workspace=self.temporary.name, seed=self.seed)
            return self
        except BaseException:
            await self.close()
            raise

    async def request(self, operation: str, **kwargs):
        async def exchange():
            if self.process is None or self.process.returncode is not None:
                raise EnvironmentError("Environment subprocess exited unexpectedly")
            payload = json.dumps({"op": operation, **kwargs}, default=json_default, ensure_ascii=False)
            self.process.stdin.write((payload + "\n").encode())
            await self.process.stdin.drain()
            line = await self.process.stdout.readline()
            if not line:
                raise EnvironmentError("Environment subprocess returned no response")
            response = json.loads(line)
            if not response.get("ok"):
                raise EnvironmentError(f"Environment {operation} failed: {response.get('error')}")
            return response["result"]

        try:
            return await asyncio.wait_for(exchange(), timeout=self.timeout)
        except (TimeoutError, json.JSONDecodeError, BrokenPipeError, ConnectionResetError, ValueError) as exc:
            raise EnvironmentError(f"Environment {operation}: {type(exc).__name__}") from exc

    async def close(self):
        process = self.process
        try:
            if process is not None and process.returncode is None:
                try:
                    await asyncio.wait_for(self.request("close"), timeout=3)
                    await asyncio.wait_for(process.wait(), timeout=3)
                except (Exception, asyncio.CancelledError):
                    try:
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()
        finally:
            if process is not None and os.name == "posix":
                # Also reap any tool subprocesses left in this episode's private process group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if self.temporary is not None:
                self.temporary.cleanup()
                self.temporary = None

    async def __aexit__(self, *args):
        await self.close()
