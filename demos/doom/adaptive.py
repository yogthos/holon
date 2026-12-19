"""Reproduce the headless comparison in ADAPTIVE.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
import subprocess

from exploration import HERE
from exploration_report import paired, write_csv
from retention import CANDIDATES, read_trial

ARMS = ("none", "fixed", "adaptive")
SEEDS = range(56, 76)


def validate(path, arm, seed):
    t = read_trial(path, arm, seed, selection=True)
    elapsed = 0
    for i, r in enumerate(t["train"]):
        end = elapsed + r["steps"]
        events = [a for a in t["alarms"] if elapsed < a <= end]
        expected = dict(none=0, fixed=int(i >= 12), adaptive=r["suggested"])
        if (r["cuts"] != expected[arm] or r["alarms"] != len(events)
                or r["suggested"] < r["alarms"] or r["assisted"]
                or r["hit"] != (r["score"] >= 450)):
            raise ValueError(f"Bad schedule or episode at {path}, round {i + 1}")
        elapsed = end
    alarms = t["alarms"]
    count = sum(r["suggested"] for r in t["train"])
    if (alarms != sorted(set(alarms)) or any(a < 300 or a % 50 or a > elapsed for a in alarms)
            or not len(alarms) <= count <= 8 * len(alarms)):
        raise ValueError(f"Inconsistent detector history in {path}")
    return t


def trial(folder, key, reuse):
    arm, seed = key
    path = folder / f"{arm}-{seed}.json"
    if reuse:
        return validate(path, arm, seed)
    tmp = path.with_suffix(".partial")
    subprocess.run(["jolt", "-A:adaptive", "-m", "doom.adaptive", arm, str(seed), str(tmp)],
                   cwd=HERE, check=True)
    data = validate(tmp, arm, seed)
    tmp.replace(path)
    return data


def verify_pairs(data, seed):
    base = data["none", seed]
    for arm in ("fixed", "adaptive"):
        t = data[arm, seed]
        first = next((i for i, r in enumerate(t["train"]) if r["cuts"]), 60)
        if t["train"][:first] != base["train"][:first]:
            raise ValueError(f"Diverged before first reduction for {arm} {seed}")
        # The first fixed cut happens after the last decision of round 13.
        if arm == "fixed" and t["train"][12] != dict(base["train"][12], cuts=1):
            raise ValueError(f"Fixed schedule diverged during round 13 for seed {seed}")
        for cp in CANDIDATES:
            if cp <= first and any(t[k][str(cp)] != base[k][str(cp)]
                                   for k in ("validation", "test")):
                raise ValueError(f"Different identical-weight games for {arm} {seed} at {cp}")
    if data["adaptive", seed]["alarms"][:1] != base["alarms"][:1]:
        raise ValueError(f"First shadow alarm differs for seed {seed}")


def metrics(rows):
    return dict(games=len(rows), score=mean(r["score"] for r in rows),
                reached=sum(r["hit"] for r in rows),
                repetitive=sum(r["dominant"] >= .90 for r in rows),
                pickups=mean(r["pickups"] for r in rows),
                places=mean(r["places"] for r in rows))


def shadow(t):
    rows = t["train"]
    windows = {True: [], False: []}
    for i in range(5, len(rows) - 5):
        before = mean(r["score"] for r in rows[i-5:i])
        after = mean(r["score"] for r in rows[i+1:i+6])
        windows[bool(rows[i]["alarms"])].append(after - before)
    result = dict(seed=t["seed"])
    for flag, key in [(True, "alarm"), (False, "quiet")]:
        changes = windows[flag]
        result[key + "_rounds"] = len(changes)
        result[key + "_change"] = mean(changes) if changes else None
    for a, b in zip(CANDIDATES, CANDIDATES[1:]):
        key = f"r{a}_{b}"
        result[key + "_alarms"] = sum(r["alarms"] for r in rows[a:b])
        result[key + "_change"] = (metrics(t["test"][str(b)])["score"]
                                   - metrics(t["test"][str(a)])["score"])
    return result


def report(data, output):
    seeds, summary, episodes, effects, alarms = [], [], [], [], []
    scores = {}
    for seed in SEEDS:
        verify_pairs(data, seed)
        alarms.append(shadow(data["none", seed]))
    for arm in ARMS:
        trials = [data[arm, s] for s in SEEDS]
        for t in trials:
            meta = dict(arm=arm, seed=t["seed"])
            for r in t["train"]:
                episodes.append(dict(**meta, split="train", checkpoint="train", **r))
            for split in ("validation", "test"):
                for cp in CANDIDATES:
                    for r in t[split][str(cp)]:
                        episodes.append(dict(**meta, split=split, **r))
            row = dict(**meta, chosen=t["chosen"],
                       cuts=sum(r["cuts"] for r in t["train"]),
                       first_alarm_round=next((r["episode"] + 1 for r in t["train"]
                                               if r["alarms"]), None),
                       alarm_steps=" ".join(map(str, t["alarms"])))
            for split in ("validation", "test"):
                for cp in CANDIDATES:
                    row[f"{split}_{cp}"] = metrics(t[split][str(cp)])["score"]
            row["test_chosen"] = row[f"test_{t['chosen']}"]
            seeds.append(row)
        for cp in (*CANDIDATES, "chosen"):
            blocks = [t["test"][str(t["chosen"] if cp == "chosen" else cp)] for t in trials]
            scores[arm, cp] = [metrics(block)["score"] for block in blocks]
            summary.append(dict(arm=arm, checkpoint=cp,
                                **metrics([r for block in blocks for r in block])))
    for arm in ARMS:
        for cp, other, ref in [(60, arm, 12), (60, arm, 30), ("chosen", arm, 60)]:
            effects.append(dict(arm=arm, checkpoint=cp, reference=other, reference_cp=ref,
                                **paired(scores[arm, cp], scores[other, ref])))
    for arm, other in [("adaptive", "none"), ("adaptive", "fixed"), ("fixed", "none")]:
        for cp in (*CANDIDATES, "chosen"):
            effects.append(dict(arm=arm, checkpoint=cp, reference=other, reference_cp=cp,
                                **paired(scores[arm, cp], scores[other, cp])))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("seeds", seeds), ("summary", summary), ("episodes", episodes),
                       ("effects", effects), ("shadow", alarms)):
        write_csv(output / f"{name}.csv", rows)
    print(f"{len(data)} trials, {len(episodes)} games")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="Only summarize completed trials")
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    keys = [(arm, seed) for seed in SEEDS for arm in ARMS]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        trials = pool.map(lambda key: trial(folder, key, args.reuse), keys)
        data = dict(zip(keys, trials, strict=True))
    report(data, args.output)


if __name__ == "__main__":
    main()
