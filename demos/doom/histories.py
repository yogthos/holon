"""Train, review, fit and test one-decision alternatives. See HISTORIES.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from statistics import mean

import numpy as np

from exploration import HERE
from exploration_report import paired, write_csv

SEEDS = range(76, 96)
SELECTORS = ("random", "story", "learned")
STAGES = {"calibrate": (4000, 12), "review": (5000, 16), "timing": (5000, 16), "test": (6000, 20)}
# Active inputs + intercept + previous action/start + time + 5 bins per probability.
WIDTH = 627 + 1 + 7 + 10 + 25


def require(condition, message):
    if not condition:
        raise ValueError(message)


def simulate(folder, stage, seed, model=None):
    output = folder / f"{stage}-{seed}.json"
    tmp = output.with_suffix(".partial")
    base = folder / f"base-{seed}.json"
    entry = "doom.history-base" if stage == "base" else "doom.histories"
    args = [str(seed)] if stage == "base" else [stage, str(base)]
    args.append(str(tmp))
    if stage == "timing":
        review = json.loads((folder / f"review-{seed}.json").read_text())["games"]
        positions = folder / f"positions-{seed}.json"
        positions.write_text(json.dumps(timing_positions(review)))
        args.append(str(positions))
    if model:
        args.append(str(folder / model))
    subprocess.run(["jolt", "-A:adaptive", "-m", entry, *args], cwd=HERE, check=True)
    tmp.replace(output)


def bases(folder, seeds=SEEDS):
    result = []
    for seed in seeds:
        d = json.loads((folder / f"base-{seed}.json").read_text())
        v = d["validation"]
        cp = max(zip((12, 30, 60), v, strict=True), key=lambda x: (mean(x[1]), x[0]))[0]
        require(d["seed"] == seed and d["hash"] == "fnv1a32-e3db6126"
                and len(d["train"]) == 60 and all(len(x) == 10 for x in v)
                and d["chosen"] == cp and len(d["critic"]) == 627
                and list(map(len, d["policy"])) == [1881, 1254], f"Invalid base {seed}")
        result.append(dict(seed=seed, chosen=cp, **{f"validation_{c}": mean(x)
                           for c, x in zip((12, 30, 60), v)}))
    return result


def timing_positions(review):
    return [min(g["steps"] - 1, other["choices"]["learned"])
            for g, other in zip(review, review[1:] + review[:1])]


def games(folder, stage):
    offset, count = STAGES[stage]
    result = []
    for seed in SEEDS:
        d = json.loads((folder / f"{stage}-{seed}.json").read_text())
        require(d["stage"] == stage and d["seed"] == seed and len(d["games"]) == count,
                f"Wrong trial {stage} {seed}")
        for i, g in enumerate(d["games"]):
            require(g["spawn"] == offset + seed + 1000003 * i and len(g["layout"]) == 17,
                    f"Incorrect start {stage} {seed} {i}")
            g.update(seed=seed, episode=i)
            if stage != "test":
                choices = g["choices"]
                expected = {"calibrate": {"random"}, "timing": {"timing"}}.get(stage, set(SELECTORS))
                require(set(choices) == expected
                        and sorted(set(choices.values())) == sorted(b["at"] for b in g["branches"]),
                        "Missing or duplicate forks")
                for b in g["branches"]:
                    require(0 <= b["at"] < g["steps"] and len(b["outcomes"]) == 6
                            and b["outcomes"][b["action"]]["steps"] == g["steps"],
                            "Bad decision or outcomes")
            result.append(g)
    return result


def choice(g, selector):
    return next(b for b in g["branches"] if b["at"] == g["choices"][selector])


def matrix(rows):
    x = np.zeros((len(rows), WIDTH))
    for i, row in enumerate(rows):
        x[i, row["bits"]] = 1
    return x


def fit(games, selector=None, *, labels=None):
    rows = [choice(g, selector or "random") for g in games]
    x = matrix(rows)
    scores = (np.array([[r["score"] for r in b["outcomes"]] for b in rows])
              if labels is None else np.asarray(labels))
    require(scores.shape == (len(rows), 6), "Expected six scores per decision")
    y = (np.ptp(scores, axis=1, keepdims=True) if selector is None
         else scores - scores.mean(axis=1, keepdims=True))
    w = np.linalg.solve(x.T @ x + 20 * np.eye(WIDTH), x.T @ y)
    model = {"weights": w.tolist()}
    if selector is not None:
        # Calibrate a fixed decision threshold exclusively on practice states.
        gains = []
        for g in games:
            values = matrix(g["states"]) @ w
            original = [s["action"] for s in g["states"]]
            gains.extend(values.max(axis=1) - values[np.arange(len(original)), original])
        model["threshold"] = max(0.0, float(np.quantile(gains, .97)))
    return model


def check_review(rows, model):
    weights = np.array(model["weights"])
    for g in rows:
        states = g["states"]
        values = (matrix(states) @ weights).ravel()
        choices = g["choices"]
        require(len(states) == g["steps"] and
                np.isclose(values[choices["learned"]], values.max()), "Bad learned choice")
        originals = []
        for b in g["branches"]:
            state = states[b["at"]]
            require(all(b[k] == state[k] for k in ("bits", "action")), "Bad branch state")
            originals.append(b["outcomes"][b["action"]])
        require(all(x == originals[0] for x in originals), "Different original games")


def forks(games, stage):
    for g in games:
        for selector in g["choices"]:
            b = choice(g, selector)
            outcomes = b["outcomes"]
            scores = [o["score"] for o in outcomes]
            original = scores[b["action"]]
            spread = max(scores) - min(scores)
            yield dict(stage=stage, selector=selector, seed=g["seed"], episode=g["episode"],
                       spawn=g["spawn"], decision=b["at"] + 1, action=b["action"],
                       health=b["story"][2], centered=b["story"][1], original=original,
                       spread=spread, large=int(spread >= 100),
                       gain=max(scores) - original, loss=original - min(scores),
                       rescue=int(original < 450 <= max(scores)),
                       spoiled=int(min(scores) < 450 <= original),
                       **{f"{metric}_{i}": o[metric] for metric in ("score", "pickups", "steps")
                          for i, o in enumerate(outcomes)})


def tests(games):
    for g in games:
        base = g["base"]
        require(set(g["variants"]) == set(SELECTORS), "Incomplete test group")
        for arm, row in {"base": base, **g["variants"]}.items():
            change = row.get("change")
            require(not row["bonus"] and not row["assisted"] and row["hit"] == (row["score"] >= 450),
                    "Invalid evaluation")
            if change:
                require(0 <= change["at"] < min(base["steps"], row["steps"])
                        and change["from"] != change["to"], "Bad changed move")
            else:
                require(all(row[k] == v for k, v in base.items()), "Unchanged game mismatch")
            yield dict(seed=g["seed"], episode=g["episode"], spawn=g["spawn"], arm=arm,
                       score=row["score"], reached=int(row["hit"]), steps=row["steps"],
                       pickups=row["pickups"], places=row["places"],
                       decision=change["at"] + 1 if change else None,
                       before=change["from"] if change else None,
                       after=change["to"] if change else None,
                       delta=row["score"] - base["score"],
                       rescue=int(row["hit"] and not base["hit"]),
                       spoiled=int(base["hit"] and not row["hit"]))


def check_timing(review, timing):
    for seed in SEEDS:
        group = [g for g in review if g["seed"] == seed]
        control = [g for g in timing if g["seed"] == seed]
        for g, t, pos in zip(group, control, timing_positions(group), strict=True):
            b = choice(t, "timing")
            original = choice(g, "learned")
            state = g["states"][pos]
            require(g["layout"] == t["layout"] and b["at"] == pos
                    and all(state[k] == b[k] for k in ("action", "bits"))
                    and b["outcomes"][b["action"]] == original["outcomes"][original["action"]],
                    "Unpaired timing control")


def report(output, players, cal, review, test, timing):
    all_games = cal + review + test
    require(len({str(g["layout"]) for g in all_games}) == len(all_games), "Duplicate layout")
    check_timing(review, timing)
    branches = [*forks(cal, "calibrate"), *forks(review, "review"), *forks(timing, "review")]
    episodes = list(tests(test))
    summary, effects = [], []
    for stage, arms in [("calibrate", ["random"]), ("review", [*SELECTORS, "timing"]),
                        ("test", ["base", *SELECTORS])]:
        means = {}
        for arm in arms:
            if stage == "test":
                rows = [r for r in episodes if r["arm"] == arm]
                key = "score"
                detail = dict(changed=sum(r["decision"] is not None for r in rows),
                              reached=sum(r["reached"] for r in rows))
            else:
                rows = [r for r in branches if r["stage"] == stage and r["selector"] == arm]
                key = "spread"
                detail = dict(large=sum(r["large"] for r in rows),
                              mean_gain=mean(r["gain"] for r in rows),
                              mean_loss=mean(r["loss"] for r in rows))
            means[arm] = [mean(r[key] for r in rows if r["seed"] == s) for s in SEEDS]
            summary.append(dict(stage=stage, arm=arm, games=len(rows), metric=key,
                                average=mean(means[arm]), rescue=sum(r["rescue"] for r in rows),
                                spoiled=sum(r["spoiled"] for r in rows), **detail))
        pairs = [("story", "random"), ("learned", "random"), ("learned", "story")]
        if stage == "review":
            pairs.append(("learned", "timing"))
        if stage == "test":
            pairs += [(k, "base") for k in SELECTORS]
        if stage != "calibrate":
            for arm, ref in pairs:
                effects.append(dict(stage=stage, metric=key, arm=arm, reference=ref,
                                    **paired(means[arm], means[ref])))
        for i, player in enumerate(players):
            player.update({f"{stage}_{arm}": means[arm][i] for arm in arms})
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("seeds", players), ("forks", branches), ("test", episodes),
                       ("summary", summary), ("effects", effects)]:
        keys = dict.fromkeys(k for r in rows for k in r)
        write_csv(output / f"{name}.csv", [keys | r for r in rows])
    print(len(cal) * 6 + sum(1 + 5 * len(g["branches"]) for g in review),
          "practice games including alternatives,", len(timing) * 6, "timing checks,", len(episodes), "test games")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="Only check and report a completed run")
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)

    def run(stage, filename=None, model=None):
        if filename:
            path = folder / filename
            if args.reuse:
                require(json.loads(path.read_text()) == model, f"Model mismatch in {path}")
            else:
                path.write_text(json.dumps(model, allow_nan=False))
        if not args.reuse:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(lambda s: simulate(folder, stage, s, filename), SEEDS))

    run("base")
    players = bases(folder)
    run("calibrate")
    cal = games(folder, "calibrate")
    selector = fit(cal)
    run("review", "selector.json", selector)
    review = games(folder, "review")
    check_review(review, selector)
    models = {k: fit(review, k) for k in SELECTORS}
    run("test", "models.json", models)
    run("timing")
    report(args.output, players, cal, review, games(folder, "test"), games(folder, "timing"))


if __name__ == "__main__":
    main()
