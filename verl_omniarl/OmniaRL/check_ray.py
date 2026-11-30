"""Check source and inherited environment inside an isolated CPU-only Ray cluster."""

import argparse
import json
import os
from pathlib import Path

import ray

from OmniaRL.runtime import runtime_path, write_json
from OmniaRL.train import REPO_ROOT, check_source


@ray.remote(num_cpus=1)
def inspect_worker():
    from OmniaRL.train import check_source
    from OmniaRL.runtime import runtime_path
    from OmniaRL.dataset import DagSDataset
    from OmniaRL.agent_loop import DagSAgentLoop

    return {"verl_source": check_source(), "runtime": str(runtime_path()),
            "dataset_class": DagSDataset.__name__, "agent_loop_class": DagSAgentLoop.__name__,
            "driver_environment_inherited": os.environ.get("OMNIARL_WORKER_CHECK") == "cpu-only-check"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ray-root", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    check_source()
    if ray.is_initialized():
        raise RuntimeError("This check must run in a fresh process")
    os.environ["OMNIARL_WORKER_CHECK"] = "cpu-only-check"
    Path(args.ray_root).mkdir(parents=True, exist_ok=True)
    ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False,
             object_store_memory=100 * 1024 * 1024, _temp_dir=args.ray_root,
             runtime_env={"env_vars": {"PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1",
                          "OMNIABENCH_EVALUATION_ROOT": str(runtime_path().parent)}})
    try:
        result = ray.get(inspect_worker.remote(), timeout=90)
        if not result["driver_environment_inherited"]:
            raise RuntimeError("Ray worker did not inherit the driver environment")
        result["ok"] = True
        result["num_gpus"] = 0
        result["paid_api_calls"] = 0
        if args.report:
            write_json(args.report, result)
        print(json.dumps(result, indent=2))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
