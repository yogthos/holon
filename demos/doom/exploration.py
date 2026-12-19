"""Reproduce EXPLORATION.md using the demo's Jolt runner and local ViZDoom."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASKS = ("health_gathering", "basic", "defend_the_center", "basic_pixels")
COMMON = ("control", "fixed", "selective", "soft", "scene", "progress")
SEEDS = range(1, 6)
FOLLOWUP = range(6, 16)
CONFIRM_ARMS = ("control", "place", "progress", "combined", "full-health")


def arms(task):
    if task == "basic_pixels":
        return COMMON
    extra = ("combined", "full-health") if task == "health_gathering" else ()
    return COMMON + ("place",) + extra


def trials(confirm=False):
    for task in (("health_gathering",) if confirm else TASKS):
        for arm in (CONFIRM_ARMS if confirm else arms(task)):
            for seed in (FOLLOWUP if confirm else SEEDS):
                yield task, arm, seed


def shard(output, trial):
    task, arm, seed = trial
    return output / f"{task}-{arm}-{seed}.json"


def load(path, trial):
    data = json.loads(path.read_text())
    if (data["scenario"], data["arm"], data["seed"]) != trial:
        raise ValueError(f"Wrong trial identity in {path}")
    if ([r["episode"] for r in data["train"]] != list(range(60))
            or [(r["checkpoint"], r["episode"]) for r in data["eval"]]
            != [(c, e) for c in (12, 60) for e in range(10)]):
        raise ValueError(f"Incomplete trial {path}")
    if any(r["bonus"] or r["assisted"] for r in data["eval"]):
        raise ValueError(f"Assisted evaluation in {path}")
    return data


def run(output, trial):
    path = shard(output, trial)
    tmp = path.with_suffix(".partial")
    subprocess.run(["jolt", "-m", "doom.exploration-run", *map(str, trial), str(tmp)],
                   cwd=HERE, check=True)
    load(tmp, trial)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm", action="store_true", help="Independent health follow-up")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    pending = []
    for trial in trials(args.confirm):
        path = shard(output, trial)
        if not path.exists():
            pending.append(trial)
        elif args.resume:
            load(path, trial)
        else:
            parser.error(f"{path} exists. Use a new directory or --resume for the same build.")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run, output, t) for t in pending]
        for job in concurrent.futures.as_completed(jobs):
            job.result()


if __name__ == "__main__":
    main()
