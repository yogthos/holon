# Does fast adaptive decay work in Doom?

## Plan before the simulator runs

Use the [fast adaptive detector](../../docs/ADAPTIVE-DECAY.md) unchanged.
Test health gathering with fresh training seeds 56–75. All methods use
the same small bonus for entering new map cells during training and
the same simulator and policy random seeds. No bonus for collecting
or approaching a pack. Train 60 rounds per method and seed.

- **None** keeps all action weights between updates. Run a copy of the
  detector without applying its reductions to the player.
- **Fixed** uses the previous Doom schedule. Reduce action weights by
  10% at the end of each round from round 13 through 60.
- **Adaptive** observes the actual scalar sent to the action learner
  from the first training decision. Compare two 50-decision stretches
  of unusually bad feedback against four prior stretches. On a trigger,
  reduce action weights by 10%, then repeat every 50 decisions while the
  feedback stays poor, up to eight reductions. Carry history across
  training rounds. No detector sees evaluation games or scores.

The fixed schedule has a longer warm-up and runs at round boundaries.
This compares the two actual procedures, including their different
timing. A trigger can occur as early as decision 300.

Use the [retention study](RETENTION.md) checkpoint selection protocol.
Save rounds 12, 30 and 60. Choose the highest average on ten separate
validation games per copy (base seed 2000 + training seed, ties go to
the latest). Then evaluate all three on ten new games each (base seed
1000 + training seed). Freeze learning and turn off all bonuses and
interventions. Score raw survival, count games reaching 450 and games
spending at least 90% of decisions on one action pair.

Primary comparisons are adaptive minus none and adaptive minus fixed
on mean test score at round 60. Also report the chosen copy, scores
at each checkpoint, pickups, map coverage and reduction counts. Use
the paired seed bootstrap from the retention study (10,000 draws,
seed 20261217). All intervals are exploratory.

To check whether alarms anticipate declines, look only at the no-decay
players. For each training round with five complete games on both sides,
compare the mean raw score over the next five rounds with the previous
five, excluding the focal round. Compare rounds with and without alarms
within each player. Also check whether alarms occurred between checkpoints
that lost performance. This is descriptive. There is no scheduled change
in the environment, and we cannot label a particular alarm as correct.

## Reproduction

Use Python 3.10 or later, Jolt on PATH and the demo's
[ViZDoom setup](README.md). The recorded run used Jolt 0.8.35 and
ViZDoom 1.3.3. From the repository root, run the first command to
simulate all 60 trials in separate processes. Adjust `--jobs` to
limit concurrency. The second command rebuilds the report from the
completed JSON files without running the simulator again.

```sh
python3 demos/doom/adaptive.py target/doom-adaptive target/doom-adaptive-report --jobs 4
python3 demos/doom/adaptive.py target/doom-adaptive target/doom-adaptive-report --reuse
```

The runner checks the scenario hash, schedule, validation choice, frozen
games and agreement between methods before the first reduction. The
detector uses a training-only hook in the test classpath. The ordinary
demo and the shared learner have no new settings or dependencies.

See the [results and game records](results/adaptive/README.md).
