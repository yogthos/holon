"""Repeated futures and short-term recovery learning. See FUTURES.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

import histories as h
from exploration import HERE
from exploration_report import paired, write_csv
from histories import require

NEW = range(96, 116)
SIDES = ("left", "center", "right")
STUDIES = {"test": (h.SEEDS, 7000, 20), "confirm": (NEW, 8000, 10),
           "supreme": (NEW, 9000, 10)}
ARMS = {"test": ("single", "mean", "consistent", "skill"),
        "confirm": ("skill", "mirror", "replay"), "supreme": ("skill", "mirror", "replay")}


def spec_for(g):
    b = h.choice(g, "learned")
    return dict(spawn=g["spawn"], at=b["at"], action=b["action"],
                score=b["outcomes"][b["action"]]["score"])


def run(folder, history, stage, key, seed, spec, reuse):
    path = folder / f"{stage}-{key}.json"
    if not reuse:
        file = folder / f"input-{stage}-{key}.json"
        file.write_text(json.dumps(dict(seed=seed, **spec), allow_nan=False))
        base = (history if seed in h.SEEDS else folder) / f"base-{seed}.json"
        tmp = path.with_suffix(".partial")
        subprocess.run(["jolt", "-A:adaptive", "-m", "doom.futures", stage,
                        str(base), str(file), str(tmp)], cwd=HERE, check=True)
        tmp.replace(path)
    data = json.loads(path.read_text())
    require(data["seed"] == seed, f"Wrong player in {path}")
    return data["games"]


def region(bearing):
    if bearing is None:
        return None
    return "left" if bearing < -.15 else "right" if bearing > .15 else "center"


def observe(counts, path, horizon=8):
    # Include only complete windows. The action at i causes the first
    # possible health change between observations i and i+1.
    last = len(path)
    for i in range(len(path) - 2, -1, -1):
        bearing, health, action = path[i]
        if path[i + 1][1] > health:
            last = i + 1
        side = region(bearing)
        if side and i + horizon < len(path):
            pair = counts[side][action]
            pair[0] += int(last <= i + horizon)
            pair[1] += 1


def empty_counts():
    return {side: [[0, 0] for _ in range(6)] for side in SIDES}


def skill(counts):
    table, rates = {}, []
    for side in SIDES:
        fractions = []
        for action, (recovered, n) in enumerate(counts[side]):
            require(n > 0, f"No observations for {side} move {action}")
            fractions.append(recovered / n)
            rates.append(dict(side=side, move=action, observations=n,
                              recovered=recovered, fraction=recovered / n))
        table[side] = int(np.argmax(fractions))
    return table, rates


def targets(scores, original):
    """A tie in a continuation provides no evidence for either sign."""
    delta = scores - scores[:, [original]]
    avg = scores.mean(axis=0)
    sign = np.sign(avg - avg[original])
    support = ((delta * sign) > 0).sum(axis=0)
    consistent = np.where(support >= 3, avg, avg[original])
    return avg, consistent, support


def decision(g, new, counts):
    b = h.choice(g, "learned")
    path = new["original"]
    require(new["spawn"] == g["spawn"] and new["at"] == b["at"]
            and new["bits"] == b["bits"] and new["action"] == b["action"]
            and len(new["futures"]) == 4 and len(path) == g["steps"]
            and [x[2] for x in path] == [s["action"] for s in g["states"]],
            "Practice game or original moves changed")
    rows = [b["outcomes"]]
    for future in new["futures"]:
        require(len(future) == 6, "Missing alternative")
        for move, result in enumerate(future):
            trail = result["path"]
            require(len(trail) == result["steps"] - b["at"] and trail[0][2] == move
                    and trail[0][:2] == path[b["at"]][:2], "Bad continuation")
            observe(counts, trail)
        rows.append(future)
    scores = np.array([[r["score"] for r in row] for row in rows])
    original = b["action"]
    avg, stable, support = targets(scores, original)
    pick = original if scores[0, original] == scores[0].max() else int(scores[0].argmax())
    delta = scores[:, pick] - scores[:, original]
    meta = dict(seed=g["seed"], episode=g["episode"], spawn=g["spawn"], decision=b["at"] + 1,
                original=original, best_first=pick, gain_first=delta[0], gain_other=mean(delta[1:]),
                wins_other=int(sum(delta[1:] > 0)), losses_other=int(sum(delta[1:] < 0)),
                supported_better=int(sum(stable > avg[original])),
                supported_worse=int(sum(stable < avg[original])))
    log = [dict(seed=g["seed"], episode=g["episode"], move=i, support=int(support[i]),
                **{f"score_{j}": s for j, s in enumerate(scores[:, i])}) for i in range(6)]
    return avg, stable, meta, log


def train(folder, history, pool, reuse):
    review = h.games(history, "review")
    batches = [review[i:i+4] for i in range(0, len(review), 4)]

    def collect(batch):
        seed = batch[0]["seed"]
        key = f"{seed}-{batch[0]['episode'] // 4}"
        return run(folder, history, "train", key, seed,
                   {"games": list(map(spec_for, batch))}, reuse)

    counts, ordinary = empty_counts(), empty_counts()
    means, stable, moments, log = [], [], [], []
    for batch, data in zip(batches, pool.map(collect, batches), strict=True):
        for g, new in zip(batch, data, strict=True):
            avg, filtered, meta, rows = decision(g, new, counts)
            observe(ordinary, new["original"])
            means.append(avg)
            stable.append(filtered)
            moments.append(meta)
            log.extend(rows)
    table, rates = skill(counts)
    _, ordinary_rates = skill(ordinary)
    recovery = [dict(source=source, **r) for source, rows in
                [("continuations", rates), ("original", ordinary_rates)] for r in rows]
    models = {k: h.fit(review, "learned", labels=v) for k, v in
              [("single", None), ("mean", means), ("consistent", stable)]}
    require(models["single"] == json.loads((history / "models.json").read_text())["learned"],
            "Could not reproduce the previous model")
    return dict(table=table, models=models), {"decisions": moments, "scores": log, "recovery": recovery}


def study(folder, history, stage, seed, policy, reuse):
    _, offset, n = STUDIES[stage]
    spawns = [offset + seed + i * 1000003 for i in range(n)]
    spec = dict(spawns=spawns, table=policy["table"])
    if stage == "test":
        spec["models"] = policy["models"]
    result = run(folder, history, stage, seed, seed, spec, reuse)
    require([g["spawn"] for g in result] == spawns, "Wrong evaluation starts")
    return result


def records(stage, seed, games, seen):
    for ep, g in enumerate(games):
        layout = str(g["layout"])
        require(g["layout"] and layout not in seen, "Empty or repeated layout")
        seen.add(layout)
        if stage != "test":
            require(g["source"] == games[(ep + 1) % len(games)]["spawn"], "Tape mismatch")
        require(set(g["variants"]) == set(ARMS[stage]), "Missing test group")
        base = g["base"]
        for arm, row in {"base": base, **g["variants"]}.items():
            require(not row["bonus"] and not row["assisted"] and row["hit"] == (row["score"] >= 450)
                    and 0 < row["steps"] <= 160 and row["score"] <= 640, "Invalid frozen game")
            change = row.get("change")
            if stage == "test" and not change:
                require(all(row[k] == v for k, v in base.items()), "Unchanged run diverged")
            yield dict(study=stage, seed=seed, episode=ep, spawn=g["spawn"], arm=arm,
                       score=row["score"], reached=int(row["hit"]), full=int(row["score"] == 640),
                       steps=row["steps"], pickups=row["pickups"], places=row["places"],
                       first_change=change["at"] + 1 if change else None,
                       delta=row["score"] - base["score"],
                       rescue=int(row["hit"] and not base["hit"]),
                       spoiled=int(base["hit"] and not row["hit"]))


def summarize(data):
    summary, effects = [], []
    for stage, (seeds, _, _) in STUDIES.items():
        scores = {}
        for arm in ("base", *ARMS[stage]):
            rows = [r for r in data if r["study"] == stage and r["arm"] == arm]
            scores[arm] = [mean(r["score"] for r in rows if r["seed"] == s) for s in seeds]
            summary.append(dict(study=stage, arm=arm, games=len(rows), score=mean(scores[arm]),
                                pickups=mean(r["pickups"] for r in rows),
                                **{k: sum(r[k] for r in rows)
                                   for k in ("reached", "full", "rescue", "spoiled")}))
        pairs = [(k, "base") for k in ARMS[stage]]
        if stage == "test":
            pairs += [("mean", "single"), ("consistent", "single")]
        else:
            pairs += [("skill", "mirror"), ("skill", "replay")]
        for arm, ref in pairs:
            effects.append(dict(study=stage, arm=arm, reference=ref,
                                **paired(scores[arm], scores[ref])))
    return summary, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, help="Completed histories.py scratch folder")
    parser.add_argument("folder", type=Path, help="Working directory for trajectories and policies")
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="Rebuild from completed games")
    args = parser.parse_args()
    folder, history = args.folder.resolve(), args.history.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    seen = {str(g["layout"]) for stage in ("review", "calibrate", "test")
            for g in h.games(history, stage)}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        policy, files = train(folder, history, pool, args.reuse)
        path = folder / "policy.json"
        if args.reuse:
            require(json.loads(path.read_text()) == policy, "Policy mismatch")
        else:
            path.write_text(json.dumps(policy, allow_nan=False))
        if not args.reuse:
            list(pool.map(lambda s: h.simulate(folder, "base", s), NEW))
        files["players"] = h.bases(history) + h.bases(folder, NEW)
        episodes = []
        for stage, (seeds, _, _) in STUDIES.items():
            def play(s):
                return study(folder, history, stage, s, policy, args.reuse)
            for seed, games in zip(seeds, pool.map(play, seeds), strict=True):
                episodes.extend(records(stage, seed, games, seen))
        files["games"] = episodes
        files["summary"], files["effects"] = summarize(episodes)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        write_csv(args.output / f"{name}.csv", rows)
    print("learned moves", policy["table"], "evaluation games", len(episodes))


if __name__ == "__main__":
    main()
