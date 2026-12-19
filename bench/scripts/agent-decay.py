"""Run the standalone non-Doom policy experiment and summarize paired seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RATES = (0, 1, 10)
TASKS = {"t1": 6000, "t2": 3200, "health": 1200, "ammo": 1200, "t5": 700,
         "t6": 1200, "t6b": 1200, "t7": 1800, "t8": 700}
META = ("interval", "task", "budget", "seed", "rate", "blocks")


def jobs():
    yield "gates", 0
    for seed in range(101, 121):
        yield "toys", seed
        yield "priorities", seed
        yield "followup", seed + 20


def trial(job, folder, reuse):
    mode, seed = job
    path = folder / ("gates.json" if mode == "gates" else f"{mode}-{seed}.json")
    if not reuse:
        dest = path.with_suffix(".partial")
        subprocess.run(["jolt", "-A:test", "-m", "holon.agent.decay-report", mode,
                        str(seed), str(dest)], cwd=ROOT, check=True)
        dest.replace(path)
    rows = json.loads(path.read_text())
    if mode == "gates":
        if [r["rate"] for r in rows] != list(RATES) or not all(
                r["blocks"] == 231 and len(r["pass"]) == 9 for r in rows):
            raise ValueError("Incomplete gate report")
        return rows
    interval = 160 if mode == "followup" else 100
    tasks = {(k, v) for k, v in TASKS.items() if interval == 100 or k in ("t1", "t5")}
    tasks.update([("t4", 400), ("t4", 4000)])
    if mode == "priorities":
        tasks = {("priorities", 120)}
    expected = {(task, n, seed, rate) for task, n in tasks for rate in RATES}
    actual = {(r["task"], r["budget"], r["seed"], r["rate"]) for r in rows}
    if expected != actual or len(expected) != len(rows):
        raise ValueError(f"Unpaired results in {path}")
    for r in rows:
        n = r["budget"]
        steps = {"priorities": 12000, "t4": n + 1200}.get(r["task"], 3 * n)
        if r["blocks"] != steps // interval - 1:
            raise ValueError(f"Missed decay boundary in {path}")
        r["interval"] = interval
        if "initial" in r:
            r["change"] = r["late"] - r["initial"]
    return rows


def write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for r in rows:
        for key, value in r.items():
            if key not in META:
                index = r["interval"], r["task"], r["budget"], key
                groups.setdefault(index, {}).setdefault(r["rate"], {})[r["seed"]] = value
    for (interval, task, budget, metric), arms in sorted(groups.items()):
        for rate in RATES:
            seeds = sorted(arms[0])
            if len(seeds) != 20 or seeds != sorted(arms[rate]):
                raise ValueError("Missing pair")
            delta = [arms[rate][s] - arms[0][s] for s in seeds]
            result = dict(interval=interval, task=task, budget=budget, metric=metric,
                          rate=rate, average=round(mean(arms[rate].values()), 7))
            if rate:
                rng = Random(20261219)
                draws = sorted(sum(rng.choices(delta, k=20)) / 20 for _ in range(10000))
                result.update(delta=round(mean(delta), 7), lo=round(draws[250], 7),
                              hi=round(draws[9750], 7))
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="Read completed trials only")
    args = parser.parse_args()
    folder = args.trials.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        gates, *blocks = pool.map(lambda job: trial(job, folder, args.reuse), jobs())
    rows = [r for block in blocks for r in block]
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "seeds.csv", [{**{k: r[k] for k in META}, **r} for r in rows])
    write(args.output / "summary.csv", list(summarize(rows)))
    (args.output / "gates.json").write_text(json.dumps(gates, indent=2) + "\n")
    print(f"{len(rows)} runs and {len(gates)} original gate reports")


if __name__ == "__main__":
    main()
