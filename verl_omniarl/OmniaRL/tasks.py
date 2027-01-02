"""Task validation and the public prompt shared by preflight and rollout."""

from __future__ import annotations

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from OmniaRL.runtime import digest, load_runtime, runtime_path


DATA_SOURCES = {"dag_s": "omniabench_dag_s", "route1": "omniabench_dag",
                "solver": "omniabench_solver", "program": "omniabench_program"}


@lru_cache(maxsize=1)
def _task_routes(path: Path) -> dict[str, str]:
    rows = json.loads(path.read_bytes())
    routes = {str(row["global_id"]): row["route"] for row in rows}
    if len(routes) != len(rows):
        raise ValueError(f"Duplicate global_id in {path}")
    return routes


def task_domain(task: dict, *, legacy_evidence: bool = False) -> str:
    """Use the selection registry without adding fields to frozen tasks or changing their hashes."""
    gid = str(task["global_id"])
    route = _task_routes(runtime_path().parent / "data/task_domain_map.json").get(gid)
    conversation = task.get("interaction_mode") == "conversation"
    if route is None and legacy_evidence and "route" not in task:
        # Old rubric audits can contain local IDs that predate the route registry.
        return "route1" if conversation else "dag_s"
    if route not in ("route1", "route2", "route3", "route4") or task.get("route", route) != route:
        raise ValueError(f"Task {gid} has an unknown or conflicting OmniaBench route")
    if route in ("route2", "route3"):
        domain = "solver" if route == "route2" else "program"
        if conversation:
            raise ValueError(f"{domain.title()} task {gid} must be non-conversational")
        return domain
    # Raw Route1 inputs are also loaded before prepare_dialogue freezes the first user turn.
    return "route1" if conversation or route == "route1" else "dag_s"


def normalize_task(item: dict) -> dict:
    task = deepcopy(item)
    if not isinstance(task, dict):
        raise ValueError("A task must be an object")
    for key in ("global_id", "task_id", "env_id", "task", "init_config"):
        if key not in task or task[key] is None:
            raise ValueError(f"Task missing {key}")
    if not isinstance(task["task"], str) or not task["task"].strip():
        raise ValueError("Task instruction is empty")
    if not isinstance(task["init_config"], dict):
        raise ValueError("init_config must be an object")
    domain = task_domain(task)
    env = deepcopy(task.get("env_item") or {})
    for key, default in (("environment_introduction", ""), ("constraints_rules", []),
                         ("env_class_code", None), ("env_class_name", None)):
        env.setdefault(key, task.get(key, default))
    env.setdefault("env_id", task["env_id"])
    env.setdefault("tools", task.get("candidate_tools", task.get("tools")))
    if not isinstance(env["env_class_code"], str) or not env["env_class_code"].strip():
        raise ValueError(f"Task {task['global_id']} has no executable environment")
    if not env["env_class_name"]:
        raise ValueError(f"Task {task['global_id']} has no env_class_name")
    tools = env["tools"]
    if not isinstance(tools, list) or not tools:
        raise ValueError(f"Task {task['global_id']} has no tools")
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
            raise ValueError("Expected OpenAI function tool schemas")
        if not tool["function"].get("name"):
            raise ValueError("Tool name is empty")
    names = [tool["function"]["name"] for tool in tools]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate tool names")
    if domain == "program":
        code = task.get("verifier_code")
        if not isinstance(code, str) or not code.strip() or not isinstance(task.get("ground_truth_answer"), dict):
            raise ValueError(f"Program task {task['global_id']} needs verifier_code and a ground_truth_answer object")
    else:
        load_runtime()
        from result_evaluator import _extract_rubric_items, _normalize_rubric_items

        raw_rubrics = _extract_rubric_items(task, {})
        rubrics = _normalize_rubric_items(raw_rubrics)
        if not rubrics or len(rubrics) != len(raw_rubrics):
            raise ValueError(f"Task {task['global_id']} has missing/invalid rubrics")
        if len({r["tag"] for r in rubrics}) != len(rubrics) or any(not r["text"] for r in rubrics):
            raise ValueError("Rubric tags must be unique and criteria nonempty")
        task["rubrics"] = rubrics
    task["env_item"] = env
    task["env_class_name"] = env["env_class_name"]
    task.setdefault("lang", "en")
    mode = task.get("interaction_mode", "non_conversation")
    if mode not in ("non_conversation", "conversation"):
        raise ValueError(f"Unknown interaction_mode: {mode}")
    if mode == "conversation":
        from OmniaRL.user_simulator import validate_initial_user
        validate_initial_user(task)
    return task


def task_fingerprint(task: dict) -> str:
    return digest(task)


def load_tasks(paths) -> list[dict]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    tasks, identifiers = [], set()
    for path in paths:
        value = json.loads(Path(path).read_bytes())
        if not isinstance(value, list):
            raise ValueError(f"Expected JSON array of complete tasks: {path}")
        for raw in value:
            task = normalize_task(raw)
            identifier = str(task["global_id"])
            if identifier in identifiers:
                raise ValueError(f"Duplicate global_id {identifier}")
            identifiers.add(identifier)
            tasks.append(task)
    if not tasks:
        raise ValueError("Task pool is empty")
    return tasks


def public_prompt(task: dict) -> tuple[list[dict], list[dict]]:
    load_runtime()
    from agent.system_prompt_util import (lima_rollout_prompt, non_conversational_system_prompt,
                                         non_conversational_system_prompt_en,
                                         conversational_system_prompt, conversational_system_prompt_en)
    from agent.task_solve_agent import _fix_missing_items_in_tools
    from omniabench_env.base_env import OmniaBenchBaseEnv

    env = task["env_item"]
    introduction = OmniaBenchBaseEnv.construct_env_introduction(None, env)
    conversation = task.get("interaction_mode") == "conversation"
    domain = task_domain(task)
    if conversation:
        system = conversational_system_prompt_en if task.get("lang") == "en" else conversational_system_prompt
    else:
        if domain == "route1":
            raise ValueError("Prepare the Route1 initial user message with OmniaRL.prepare_dialogue first")
        system = non_conversational_system_prompt_en if task.get("lang") == "en" else non_conversational_system_prompt
        if domain in ("solver", "program"):
            system = lima_rollout_prompt(system, task["global_id"], task["lang"])
            if "`Task Completed`" in system:
                raise ValueError(f"No {domain} completion rule for task {task['global_id']}")
    if introduction:
        system += "\n\nThe following is an introduction to the current environment:\n" + introduction
    query = task["initial_user_message"] if conversation else task["task"]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]
    tools = _fix_missing_items_in_tools(deepcopy(env["tools"]))
    return messages, tools


def prompt_tokens(tokenizer, task: dict, template_kwargs: dict) -> list[int]:
    messages, tools = public_prompt(task)
    return tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                         tokenize=True, **template_kwargs)
