"""Guard the exact RL2 schedule before delegating to the existing mixed GRPO launcher."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

from OmniaRL import rl2_data as data
from OmniaRL.rl2_data import require

EPOCHS, BATCH, NGPUS = 10, 64, 8
SAVE_FREQ = 226 // BATCH
STEPS = EPOCHS * SAVE_FREQ
POOL_NAME = "dag_s86_route1_140_pass7_1to4"


def settings(env):
    """Reject stale inherited overrides, including the RL1 pool and save cadence."""
    run = env["RUN_ID"]
    root = Path(env["RUN_ROOT"])
    require(re.fullmatch(r"rl2_[A-Za-z0-9_-]+", run), "Use a dedicated rl2_... RUN_ID")
    require(root.is_absolute() and root.name == run, "RUN_ROOT must be absolute and end in RUN_ID")
    exp = f"qwen3_8b_sft11_mixed_d86_c140_pass7_1to4_{run}"
    pool = root / "data" / POOL_NAME
    expected = {
        "POOL": pool, "TRAIN_FILE": pool / "train.json", "OMNIARL_TRAIN_FILE": pool / "train.json",
        "EXPERIMENT_NAME": exp, "OMNIARL_RUN_NAME": exp, "OMNIARL_LOG_ROOT": root / "logs" / "rl",
        "TENSORBOARD_DIR": root / "tensorboard", "CKPT_ROOT": root / "checkpoints" / "OmniaRL" / exp,
        "OMNIARL_CACHE_ROOT": root / "cache" / "omniarl",
        "NGPUS_PER_NODE": NGPUS, "TRAIN_BATCH_SIZE": BATCH, "PPO_MINI_BATCH_SIZE": 16,
        "TOTAL_EPOCHS": EPOCHS, "TOTAL_TRAINING_STEPS": STEPS, "SAVE_FREQ": SAVE_FREQ,
        "OMNIARL_USER_MODEL": data.USER_MODEL, "OMNIARL_JUDGE_MODEL": data.USER_MODEL,
    }
    for key, value in expected.items():
        require(env.get(key, str(value)) == str(value), f"Conflicting {key}. Expected {value} for RL2")
        env[key] = str(value)
    for key in ("VAL_FILE", "TEST_FREQ", "RAY_ADDRESS", "OMNIABENCH_FS_BUNDLE_ROOT"):
        env.pop(key, None)
    return root, pool


def check_resume(checkpoints, step):
    require(0 < step < STEPS and step % SAVE_FREQ == 0, "Resume from a completed RL2 epoch before step 30")
    latest = (checkpoints / "latest_checkpointed_iteration.txt").read_text().strip()
    require(latest == str(step), "Requested step differs from latest RL2 checkpoint")
    folder = checkpoints / f"global_step_{step}"
    require(folder.resolve().parent == checkpoints.resolve(), "Checkpoint outside this run")
    actor = folder / "actor"
    config = json.loads((actor / "fsdp_config.json").read_bytes())
    require(config["world_size"] == NGPUS, "Unexpected FSDP world size")
    files = [folder / "data.pt"]
    for rank in range(NGPUS):
        for kind in ("model", "optim", "extra_state"):
            files.append(actor / f"{kind}_world_size_{NGPUS}_rank_{rank}.pt")
    for f in files:
        require(f.is_file() and f.stat().st_size > 0, f"Incomplete checkpoint: {f.name}")
    return folder


def smoke_settings(env, tasks, root):
    """Use 8 DAG-S and 8 real conversations. All outputs are isolated."""
    dag = [t for t in tasks if t.get("interaction_mode", "non_conversation") == "non_conversation"]
    chat = []
    for lang in ("cn", "en"):
        choices = [t for t in tasks if t.get("interaction_mode") == "conversation" and t["lang"] == lang]
        choices.sort(key=lambda t: int(t["global_id"]) not in data.FS_TASKS)
        chat.extend(choices[:4])
    subset = [t for pair in zip(dag[:8], chat, strict=True) for t in pair]
    folder = root / "smoke"
    train = folder / "train.json"
    data.save_once(train, data.encode(subset))
    name = env["EXPERIMENT_NAME"] + "_smoke"
    env.update(
        EXPERIMENT_NAME=name, OMNIARL_RUN_NAME=name, TRAIN_FILE=str(train), OMNIARL_TRAIN_FILE=str(train),
        OMNIARL_LOG_ROOT=str(folder / "logs"), TENSORBOARD_DIR=str(folder / "tensorboard"),
        OMNIARL_CACHE_ROOT=str(folder / "cache"), CKPT_ROOT=str(folder / "checkpoints"),
        TRAIN_BATCH_SIZE="8", PPO_MINI_BATCH_SIZE="8", TOTAL_EPOCHS="1", TOTAL_TRAINING_STEPS="2", SAVE_FREQ="2",
    )


def launch_args(action, env, step=None):
    """No free-form Hydra overrides. Bind recovery to this run's frozen data."""
    checkpoints = Path(env["CKPT_ROOT"])
    receipt = checkpoints / "rl2_input.json"
    identity = {
        "experiment": env["EXPERIMENT_NAME"], "train_sha256": data.sha(Path(env["TRAIN_FILE"])),
        "sft_sha256": data.SFT_SHA, "epochs": env["TOTAL_EPOCHS"],
        "steps": env["TOTAL_TRAINING_STEPS"], "save_freq": env["SAVE_FREQ"],
    }
    args = [
        "bash", "run_qwen3_8b_mixed.sh", "data.filter_overlong_prompts=False",
        "trainer.max_actor_ckpt_to_keep=null", f"trainer.default_local_dir={checkpoints}",
    ]
    if action == "resume":
        require(json.loads(receipt.read_bytes()) == identity, "Run, schedule or frozen training data changed")
        folder = check_resume(checkpoints, step)
        args.extend(["trainer.resume_mode=resume_path", f"trainer.resume_from_path={folder}"])
    else:
        args.append("trainer.resume_mode=disable")
        if action == "config":
            args.extend(["--cfg", "job", "--resolve"])
        else:
            checkpoints.mkdir(parents=True, exist_ok=True)
            require(not any(checkpoints.iterdir()), "Nonempty checkpoint directory. Check the run before resuming.")
            # Exclusive creation prevents two fresh jobs from claiming the same run.
            with receipt.open("xb") as f:
                f.write(data.encode(identity))
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["config", "smoke", "train", "resume"])
    parser.add_argument("step", type=int, nargs="?", help="Only for resume, e.g. resume 12")
    opts = parser.parse_args()
    if (opts.action == "resume") != (opts.step is not None):
        parser.error("Only resume requires a single step number")
    env = os.environ.copy()
    root, pool = settings(env)
    devices = [item.strip() for item in env.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    require(len(devices) == len(set(devices)) == NGPUS and all(devices), "Explicitly assign eight distinct GPUs")
    for key in ("RL_ENV_PREFIX", "RL_CONDA_BASE", "MODEL_PATH"):
        require(env.get(key) and Path(env[key]).is_absolute(), f"Set an absolute {key}")
    for role in ("USER", "JUDGE"):
        for suffix in ("BASE_URL", "API_KEY"):
            name = f"OMNIARL_{role}_{suffix}"
            require(env.get(name), f"Missing {name}")
    tasks = data.verify(pool)
    data.check_model(Path(env["MODEL_PATH"]))
    if opts.action == "smoke":
        smoke_settings(env, tasks, root)
    env["OMNIARL_RAY_ROOT"] = tempfile.mkdtemp(prefix="l2r.", dir="/tmp")
    args = launch_args(opts.action, env, opts.step)
    print(f"RL2 {opts.action}: {env['EXPERIMENT_NAME']} epochs={env['TOTAL_EPOCHS']} "
          f"steps={env['TOTAL_TRAINING_STEPS']} save_freq={env['SAVE_FREQ']}", flush=True)
    os.chdir(Path(__file__).resolve().parents[1])
    os.execvpe("bash", args, env)


if __name__ == "__main__":
    main()
