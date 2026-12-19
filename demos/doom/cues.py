"""Rebuild the chosen players and compare pack cues. See CUES.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess

from exploration import HERE
from exploration_report import paired, write_csv

ARMS = ("normal", "hidden", "mirror", "replay", "rule", "reversed-rule")
SEEDS = range(36, 56)


def selection():
    folder = HERE / "results/retention/selection"
    with (folder / "seeds.csv").open() as f:
        chosen = {int(r["seed"]): int(r["chosen"]) for r in csv.DictReader(f)}
    scores = {seed: {} for seed in SEEDS}
    with (folder / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])
            if r["split"] == "test" and int(r["checkpoint"]) == chosen[seed]:
                scores[seed][int(r["episode"])] = float(r["score"])
    return [(s, chosen[s], [scores[s][i] for i in range(10)]) for s in SEEDS]


def run(folder, job):
    seed, cp, _ = job
    path = folder / f"{seed}.json"
    source = path if path.exists() else path.with_suffix(".partial")
    if source != path:
        subprocess.run(["jolt", "-m", "doom.cues", str(seed), str(cp), str(source)],
                       cwd=HERE, check=True)
    trial = json.loads(source.read_text())
    if (trial["seed"], trial["checkpoint"], trial["original"]) != job:
        raise ValueError(f"Could not reproduce the original scores for {seed}")
    if (set(trial["games"]) != set(ARMS) or len(trial["layouts"]) != 20
            or not all(trial["layouts"])):
        raise ValueError(f"Incomplete trial for {seed}")
    for arm, games in trial["games"].items():
        if [g["episode"] for g in games] != list(range(20)):
            raise ValueError(f"Incomplete games for {seed} {arm}")
        for g in games:
            if not (0 < g["steps"] <= 160 and 0 <= g["score"] <= 640):
                raise ValueError(f"Invalid game for {seed} {arm}")
            if arm == "normal" and not (
                0 <= g["offside"] <= g["visible"] <= g["steps"]
                and all(0 <= g[k] <= g["offside"] for k in ("toward", "reflected"))
            ):
                raise ValueError(f"Invalid direction data for {seed}")
    if source != path:
        source.replace(path)
    return trial


def metrics(games):
    return dict(games=len(games), score=mean(g["score"] for g in games),
                pickups=mean(g["pickups"] for g in games),
                places=mean(g["places"] for g in games),
                reached=sum(g["score"] >= 450 for g in games),
                reached_pct=100 * mean(g["score"] >= 450 for g in games))


def report(trials, output):
    layouts = {tuple(map(tuple, layout)) for t in trials for layout in t["layouts"]}
    if len(layouts) != 20 * len(trials):
        raise ValueError("Repeated pack layouts")
    episodes, seeds, summary, effects, steering = [], [], [], [], []
    for arm in ARMS:
        pooled = []
        for t in trials:
            meta = dict(arm=arm, seed=t["seed"], checkpoint=t["checkpoint"])
            games = t["games"][arm]
            pooled.extend(games)
            seeds.append(dict(**meta, **metrics(games)))
            for g in games:
                episodes.append(dict(**meta, **g))
            if arm == "normal":
                def total(field):
                    return sum(g[field] for g in games)

                n = total("offside")
                steering.append(dict(seed=t["seed"], steps=total("steps"),
                                     visible=total("visible"), offside=n,
                                     toward_pct=100 * total("toward") / n,
                                     reflected_pct=100 * total("reflected") / n))
        summary.append(dict(arm=arm, **metrics(pooled)))
    for a, b in [("normal", "hidden"), ("normal", "mirror"), ("normal", "replay"),
                 ("rule", "reversed-rule")]:
        for metric in ("score", "pickups", "reached_pct", "places"):
            x = [r[metric] for r in seeds if r["arm"] == a]
            y = [r[metric] for r in seeds if r["arm"] == b]
            effects.append(dict(arm=a, reference=b, metric=metric, **paired(x, y)))
    x = [r["toward_pct"] for r in steering]
    y = [r["reflected_pct"] for r in steering]
    effects.append(dict(arm="normal", reference="reflected-history",
                        metric="toward_pct", **paired(x, y)))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("episodes", episodes), ("seeds", seeds), ("summary", summary),
                       ("effects", effects), ("steering", steering)):
        write_csv(output / f"{name}.csv", rows)
    print(f"{len(trials)} players, {len(layouts)} distinct layouts, {len(episodes)} games")
    print(f"Turn toward pack: {mean(x):.3f}% vs {mean(y):.3f}% with mirrored cues")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Reusable trials from this build")
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        trials = list(pool.map(lambda job: run(folder, job), selection()))
    report(trials, args.output)


if __name__ == "__main__":
    main()
