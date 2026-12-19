"""Validate a complete screen and write auditable episode and paired results."""
import argparse
import csv
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from exploration import load, shard, trials


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(a, b):
    """Enumerate the five-seed bootstrap, sample the ten-seed follow-up."""
    deltas = [x - y for x, y in zip(a, b, strict=True)]
    n = len(deltas)
    if n <= 5:
        draws = product(deltas, repeat=n)
    else:
        rng = Random(20261217)
        draws = (rng.choices(deltas, k=n) for _ in range(10000))
    samples = sorted(sum(draw) / n for draw in draws)
    return dict(delta=round(mean(deltas), 3), wins=sum(x > 0 for x in deltas),
                lo=round(samples[int(.025 * len(samples))], 3),
                hi=round(samples[int(.975 * len(samples))], 3))


def metrics(rows):
    def avg(k):
        return round(mean(r[k] for r in rows), 4)

    return dict(n=len(rows), score=avg("score"), reached=sum(r["hit"] for r in rows),
                pickups=avg("pickups"), places=avg("places"), scenes=avg("scenes"),
                alerts=sum(r["alerts"] for r in rows),
                recoveries=sum(r["recoveries"] for r in rows),
                repetitive=sum(r["dominant"] >= .9 for r in rows),
                assisted_steps=sum(r["assisted"] for r in rows), bonus=avg("bonus"),
                ms_per_step=round(sum(r["ms"] for r in rows) / sum(r["steps"] for r in rows), 4))


def report(folder, output, confirm=False):
    data = {t: load(shard(folder, t), t) for t in trials(confirm)}
    episodes, summary, seeds = [], [], []
    thresholds = dict(basic=0, health_gathering=450, defend_the_center=2, basic_pixels=0)
    seeds_used = sorted({seed for _, _, seed in data})
    for task in dict.fromkeys(t[0] for t in data):
        variants = list(dict.fromkeys(a for k, a, _ in data if k == task))
        hashes = {d["base-hash"] for t, d in data.items() if t[0] == task}
        if len(hashes) != 1:
            raise ValueError(f"Mixed scenario versions: {task}")
        for arm in variants:
            for seed in seeds_used:
                trial = data[task, arm, seed]
                for r in trial["train"] + trial["eval"]:
                    if r["hit"] != (r["score"] >= thresholds[task]):
                        raise ValueError(f"Threshold mismatch: {task}, {arm}, {seed}")
                    episodes.append(dict(task=task, arm=arm, seed=seed,
                                         checkpoint=r.get("checkpoint", "train"), **{
                                             k: r[k] for k in ("episode", "score", "hit", "steps",
                                                               "dominant", "alerts", "recoveries",
                                                               "pickups", "places", "scenes",
                                                               "assisted", "bonus", "ms")}))
        for phase, key, block in [("training", "train", slice(None)),
                                  ("early", "train", slice(12)),
                                  ("late", "train", slice(-12, None)),
                                  ("probe12", "eval", slice(10)),
                                  ("probe60", "eval", slice(10, None))]:
            scores = {}
            for arm in variants:
                meta = dict(task=task, arm=arm, phase=phase)
                runs = [data[task, arm, s][key][block] for s in seeds_used]
                for s, run in zip(seeds_used, runs):
                    seeds.append(dict(**meta, seed=s, **metrics(run)))
                scores[arm] = [mean(r["score"] for r in run) for run in runs]
                summary.append(dict(**meta, **metrics([r for run in runs for r in run]),
                                    **paired(scores[arm], scores["control"])))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "episodes.csv", episodes)
    write_csv(output / "seeds.csv", seeds)
    write_csv(output / "summary.csv", summary)
    print(len(data), "trials,", len(episodes), "episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    report(args.folder, args.output, args.confirm)
