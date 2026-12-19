"""Run and summarize the paired health retention study in RETENTION.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean
import subprocess

from exploration import HERE
from exploration_report import metrics, paired, write_csv

INTERVENTIONS = ("slow", "decay", "anchor")
CHECKPOINTS = (0, 3, 12, 30, 60)
CANDIDATES = (12, 30, 60)


def read_trial(path, arm, seed, *, selection=False):
    data = json.loads(path.read_text())
    if ((data["arm"], data["seed"]) != (arm, seed)
            or data["hash"] != "fnv1a32-e3db6126"
            or [r["episode"] for r in data["train"]] != list(range(60))):
        raise ValueError(f"Wrong or incomplete retention trial: {path}")
    if selection or arm == "select":
        probes = [{"checkpoint": cp, "episodes": data[split][str(cp)]}
                  for split in ("validation", "test") for cp in CANDIDATES]
        best = max(CANDIDATES, key=lambda cp: (
            mean(r["score"] for r in data["validation"][str(cp)]), cp))
        if best != data["chosen"]:
            raise ValueError(f"Incorrect validation choice: {path}")
    else:
        probes = data["eval"]
        labels = [(r["checkpoint"], r["softened"]) for r in probes]
        expected = [(cp, False) for cp in CHECKPOINTS]
        if arm in ("control", "place"):
            expected.append((60, True))
        if labels != expected:
            raise ValueError(f"Wrong checkpoints: {path}")
    for cp in probes:
        rows = cp["episodes"]
        if ([r["episode"] for r in rows] != list(range(10))
                or any(r["checkpoint"] != cp["checkpoint"] or r["bonus"]
                       or r["assisted"] or r["hit"] != (r["score"] >= 450)
                       for r in rows)):
            raise ValueError(f"Invalid frozen evaluation: {path}")
    return data


def run(folder, key):
    arm, seed = key
    path = folder / f"{arm}-{seed}.json"
    if path.exists():
        return read_trial(path, arm, seed)
    tmp = path.with_suffix(".partial")
    subprocess.run(["jolt", "-m", "doom.retention", arm, str(seed), str(tmp)],
                   cwd=HERE, check=True)
    data = read_trial(tmp, arm, seed)
    tmp.replace(path)
    return data


def untimed(rows):
    return [{k: v for k, v in r.items() if k != "ms"} for r in rows]


def verify_pairs(data, arms, seeds):
    for seed in seeds:
        ref = data["place", seed]
        for arm in arms:
            rows = data[arm, seed]
            # All policies start from the same weights. Place interventions
            # must also share the exact trajectory through episode 12.
            n = 1 if arm == "control" else 3
            if arm != "control" and untimed(rows["train"][:12]) != untimed(ref["train"][:12]):
                raise ValueError(f"Training diverged before intervention: {arm} {seed}")
            for p, q in zip(rows["eval"][:n], ref["eval"][:n], strict=True):
                if (untimed(p["episodes"]) != untimed(q["episodes"])
                        or p["policy"] != q["policy"]):
                    raise ValueError(f"Probe mismatch: {arm} {seed} {p['checkpoint']}")


def summarize(data, arms, seeds, output):
    verify_pairs(data, arms, seeds)
    by_seed, summary, episodes, effects = [], [], [], []
    scores = {}
    for arm in arms:
        trials = [data[arm, seed] for seed in seeds]
        for t in trials:
            for r in t["train"]:
                episodes.append(dict(arm=arm, seed=t["seed"], checkpoint="train", **r))
        for i, probe in enumerate(trials[0]["eval"]):
            cp = "soft60" if probe["softened"] else str(probe["checkpoint"])
            pooled, policies = [], []
            scores[arm, cp] = []
            for t in trials:
                block = t["eval"][i]
                p = block.get("policy", {})
                rows = block["episodes"]
                result = metrics(rows)
                pooled.extend(rows)
                policies.append(p)
                scores[arm, cp].append(result["score"])
                by_seed.append(dict(arm=arm, seed=t["seed"], checkpoint=cp, **result,
                                    **{k: p.get(k) for k in
                                       ("confidence", "same-choice", "observations", "untied")}))
                for row in rows:
                    episodes.append(dict(arm=arm, seed=t["seed"], **{**row, "checkpoint": cp}))

            def average(key):
                xs = [p[key] for p in policies if p.get(key) is not None]
                return round(mean(xs), 5) if xs else None

            summary.append(dict(arm=arm, checkpoint=cp, **metrics(pooled),
                                confidence=average("confidence"), same_choice=average("same-choice")))

    def compare(a, b):
        effects.append(dict(method=a[0], checkpoint=a[1], reference=b[0],
                            reference_checkpoint=b[1], **paired(scores[a], scores[b])))

    for arm in arms:
        compare((arm, "60"), (arm, "12"))
        compare((arm, "60"), (arm, "0"))
        if arm in INTERVENTIONS:
            compare((arm, "60"), ("place", "60"))
        else:
            compare((arm, "soft60"), (arm, "60"))
            compare((arm, "soft60"), (arm, "0"))

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "episodes.csv", episodes)
    write_csv(output / "seeds.csv", by_seed)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "effects.csv", effects)
    print(len(data), "trials,", len(episodes), "episodes")
    if all(a in arms for a in INTERVENTIONS):
        winner = max(INTERVENTIONS, key=lambda a: mean(scores[a, "60"]))
        if mean(scores[winner, "60"]) > mean(scores["place", "60"]):
            print("Independent follow-up with --confirm", winner)


def summarize_selection(data, output):
    summaries, episodes, choices, effects = [], [], [], []
    scores = {}
    for t in data.values():
        seed = t["seed"]
        for r in t["train"]:
            episodes.append(dict(seed=seed, split="train", checkpoint="train", **r))
        row = dict(seed=seed, chosen=t["chosen"])
        for split in ("validation", "test"):
            for cp in CANDIDATES:
                games = t[split][str(cp)]
                episodes.extend(dict(seed=seed, split=split, **r) for r in games)
                row[f"{split}_{cp}"] = metrics(games)["score"]
        row["test_selected"] = row[f"test_{t['chosen']}"]
        choices.append(row)
    for cp in (*CANDIDATES, "selected"):
        scores[cp] = [r[f"test_{cp}"] for r in choices]
        pooled = [r for t in data.values()
                  for r in t["test"][str(t["chosen"] if cp == "selected" else cp)]]
        summaries.append(dict(checkpoint=cp, **metrics(pooled)))
    for cp in (60, 30):
        ref = scores[cp]
        selected = scores["selected"]
        ties = sum(x == y for x, y in zip(selected, ref, strict=True))
        effects.append(dict(reference=cp, ties=ties, **paired(selected, ref)))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("episodes", episodes), ("seeds", choices),
                       ("summary", summaries), ("effects", effects)):
        write_csv(output / f"{name}.csv", rows)
    print(len(data), "trials,", len(episodes), "episodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Reusable trial files for this build")
    parser.add_argument("output", type=Path, help="Directory for aggregated CSVs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--confirm", choices=(*INTERVENTIONS, "references"))
    mode.add_argument("--select", action="store_true", help="Test checkpoint selection on seeds 36–55")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.select:
        arms, seeds = ("select",), range(36, 56)
    elif args.confirm:
        arms, seeds = ("control", "place"), range(26, 36)
        if args.confirm != "references":
            arms += (args.confirm,)
    else:
        arms, seeds = ("control", "place", *INTERVENTIONS), range(16, 26)
    keys = [(arm, seed) for arm in arms for seed in seeds]
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        data = dict(zip(keys, pool.map(lambda key: run(folder, key), keys), strict=True))
    if args.select:
        summarize_selection(data, args.output)
    else:
        summarize(data, arms, seeds, args.output)


if __name__ == "__main__":
    main()
