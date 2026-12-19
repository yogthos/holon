"""Phase 0. Replay the goal/attention changes without changing the checkout."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

from exploration import HERE, ROOT

OLD = "0f8e427d26f14c89161fbbdcaad06677ce95bf7b"
NEW = "3812bdc7e9b54eb9fa566c0e492be025c9d218ec"
AUDIT = "90a560e6c56069da44da84a9ae23bcd33daf4008"
# The later agent loop imports Q, which was absent in v2. Its parent at the
# audit commit has Q and reproduces v2 on all 300 default health episodes.
CASES = {
    "old-native": (OLD, None, ()),
    "new-native": (NEW, None, ()),
    "old-swap": (OLD, NEW, ("goals",)),
    "new-swap": (NEW, OLD, ("goals",)),
    "pre-first": (AUDIT + "^", None, ()),
    "old-attention-only": (OLD, AUDIT, ("attention",)),
    "old-loop-only": (AUDIT + "^", AUDIT, ("loop",)),
    "old-both": (AUDIT + "^", AUDIT, ("attention", "loop")),
    "old-all": (AUDIT + "^", AUDIT, ("attention", "loop", "goals")),
}


def replay(output, case):
    base, donor, modules = CASES[case]
    dest = output / case / "episodes.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.check_output(
            ["git", "archive", base, "src", "demos/doom/deps.edn", "demos/doom/src",
             "demos/doom/sidecar", "demos/doom/scenarios"], cwd=ROOT)
        subprocess.run(["tar", "-xf", "-", "-C", tmp], input=archive, check=True)
        for name in modules:
            path = f"src/holon/agent/{name}.clj"
            (Path(tmp) / path).write_bytes(subprocess.check_output(
                ["git", "show", f"{donor}:{path}"], cwd=ROOT))
        python = os.environ.get("DOOM_PYTHON", str(HERE / ".venv/bin/python"))
        subprocess.run(["jolt", "-M:run", "trial", "--scenario", "health_gathering",
                        "--policy", "agent", "--seeds", "1,2,3,4,5", "--episodes", "60",
                        "--out", str(dest)], cwd=Path(tmp) / "demos/doom",
                       env={**os.environ, "DOOM_PYTHON": python}, check=True)


def summarize(output):
    rows = []
    for case, (base, donor, modules) in CASES.items():
        path = output / case / "episodes.jsonl"
        trials = [json.loads(line) for line in path.read_text().splitlines()]
        ids = [(r["seed"], r["episode"]) for r in trials]
        if ids != [(s, i) for s in range(1, 6) for i in range(60)]:
            raise ValueError(f"Incomplete history: {path}")
        outcomes = [[r[k] for k in ("reward", "steps", "reached?", "action-counts")]
                    for r in trials]
        digest = hashlib.sha256(json.dumps(outcomes, sort_keys=True).encode()).hexdigest()
        wins = Counter(r["seed"] for r in trials if r["reached?"])
        rows.append([case, base, donor, "+".join(modules),
                     round(statistics.mean(r["reward"] for r in trials), 3),
                     sum(wins.values()), *(wins[s] for s in range(1, 6)), digest])
    with (output / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "base", "donor", "modules", "mean", "reached",
                         "seed1", "seed2", "seed3", "seed4", "seed5", "outcomes_sha256"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    directory = args.output.resolve()
    if not args.summarize_only:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda case: replay(directory, case), CASES))
    summarize(directory)
