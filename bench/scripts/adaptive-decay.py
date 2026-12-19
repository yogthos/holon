"""Compare adaptive and fixed schedules. See docs/ADAPTIVE-DECAY.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "bench/results/agent-decay"
BASELINES = {"none": 0, "one": 1, "ten": 10}
ADAPTIVE = ("adaptive", "fast-adaptive")
METHODS = (*BASELINES, "fast-fixed", *ADAPTIVE)
TASKS = {"t1": 6000, "t2": 3200, "health": 1200, "ammo": 1200,
         "t5": 700, "t6": 1200, "t6b": 1200, "t7": 1800, "t8": 700}
FOLLOWUP = ("none", "ten", "fast-adaptive", "strict")
COHORTS = {"original": range(101, 121), "fresh": range(141, 161), "extra": range(161, 181)}


def jobs():
    yield "gates", 0
    yield "gates", 161
    for seed in range(201, 206):
        yield "timing", seed
    for seeds in COHORTS.values():
        for seed in seeds:
            yield "toys", seed
            yield "priorities", seed


def run(job, folder, reuse):
    mode, seed = job
    path = folder / f"{mode}-{seed}.json"
    if not reuse:
        tmp = path.with_suffix(".partial")
        subprocess.run(["jolt", "-A:test", "-m", "holon.agent.adaptive-decay",
                        mode, str(seed), str(tmp)], check=True, cwd=ROOT)
        tmp.replace(path)
    rows = json.loads(path.read_text())
    methods = FOLLOWUP if seed >= 161 else METHODS
    if mode == "gates":
        if [r["method"] for r in rows] != list(methods):
            raise ValueError("Missing gate report")
        saved = {r["rate"]: r for r in json.loads((FIXED / "gates.json").read_text())}
        for r in rows:
            if r["method"] not in BASELINES:
                continue
            old = saved[BASELINES[r["method"]]]
            if any(r[k] != v for k, v in old.items() if k not in ("blocks", "rate")):
                raise ValueError("Original gates changed")
        return rows
    offset = 23 if seed >= 161 else (37 if seed >= 141 else 0)
    cases = [*TASKS.items(), ("t4", 400 + offset), ("t4", 4000 + offset)]
    if mode == "priorities":
        cases = [("priorities", 120)]
    if mode == "timing":
        cases = [("t4", 4000 + shift) for shift in range(50)]
    expected = {(seed, task, n, m) for task, n in cases for m in methods}
    actual = {(r["seed"], r["task"], r["budget"], r["method"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f"Missing or repeated trial in {path}")
    return rows


def validate(rows):
    with (FIXED / "seeds.csv").open() as f:
        previous = {(int(r["seed"]), r["task"], int(r["budget"]), int(r["rate"])): r
                    for r in csv.DictReader(f) if r["interval"] == "100"}
    for r in rows:
        seed, task, n, m = (r[k] for k in ("seed", "task", "budget", "method"))
        if m in BASELINES and seed in COHORTS["original"]:
            old = previous.pop((seed, task, n, BASELINES[m]))
            for k, v in old.items():
                if v and k not in ("interval", "task", "blocks", "change", "rate"):
                    if float(v) != r[k]:
                        raise ValueError(f"Baseline mismatch: {seed} {task} {n} {m} {k}")
        switch = {"priorities": 10000, "t4": n}.get(task)
        events = r["alarms"]
        if m in ADAPTIVE or m == "strict":
            if not len(events) <= r["cuts"] <= 8 * len(events):
                raise ValueError(f"Inconsistent alarm and reduction counts: {r}")
            r["false_alarm"] = int(any(switch is None or t <= switch for t in events))
            if switch:
                delays = [t - switch for t in events if t > switch]
                r["detected"] = int(bool(delays))
                r["delay"] = delays[0] if delays else None
        if task == "t4":
            r["recovered"] = int(r["late"] >= 0.9)
        r["alarms"] = " ".join(map(str, events))
        r["group"] = next((k for k, seeds in COHORTS.items() if seed in seeds), "timing")
    if previous:
        raise ValueError("Not all fixed baselines were checked")


def interval(diffs):
    rng = Random(20261219)
    n = len(diffs)
    samples = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(10000))
    return [round(x, 7) for x in (mean(diffs), samples[250], samples[9750])]


def summarize(rows):
    groups = {}
    for r in rows:
        for k, v in r.items():
            if k not in ("seed", "task", "budget", "method", "alarms", "group") and v is not None:
                key = r["group"], r["task"], r["budget"], k
                groups.setdefault(key, {}).setdefault(r["method"], {})[r["seed"]] = v
    for (group, task, n, metric), arms in sorted(groups.items()):
        for m, data in arms.items():
            seeds = sorted(data)
            if metric != "delay" and seeds != list(COHORTS[group]):
                raise ValueError("Incomplete seed pairs")
            row = dict(group=group, task=task, budget=n, metric=metric, method=m,
                       count=len(data), average=round(mean(data.values()), 7))
            if m in (*ADAPTIVE, "strict") and metric not in ("cuts", "delay", "halvings"):
                refs = ["none", "ten"] if "none" in arms else []
                if m == "strict":
                    refs.append("fast-adaptive")
                for ref in refs:
                    diff = [data[s] - arms[ref][s] for s in seeds]
                    row[f"vs_{ref}"], row[f"lo_{ref}"], row[f"hi_{ref}"] = interval(diff)
            yield row


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse", action="store_true", help="Only summarize completed trials")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        gates, extra, *groups = pool.map(lambda job: run(job, folder, args.reuse), jobs())
    for repeated in extra[:-1]:
        if repeated not in gates:
            raise ValueError("Original checks failed to reproduce")
    gates.append(extra[-1])
    rows = [row for group in groups for row in group]
    validate(rows)
    timing = [r for r in rows if r["group"] == "timing"]
    rows = [r for r in rows if r["group"] != "timing"]
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "timing.csv", timing)
    write(args.output / "seeds.csv", rows)
    write(args.output / "summary.csv", list(summarize(rows)))
    (args.output / "gates.json").write_text(json.dumps(gates, indent=2) + "\n")
    print(f"{len(rows)} runs, {len(timing)} timing checks, {len(gates)} gate reports")


if __name__ == "__main__":
    main()
