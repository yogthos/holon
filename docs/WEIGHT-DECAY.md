# Does the Doom weight decay transfer to other agents?

See the [adaptive follow-up](ADAPTIVE-DECAY.md) for decay triggered by poor outcomes.

## Plan fixed before comparing rates

Run the existing T1–T8 and T6b acceptance checks at their published
budgets and seeds, using the Round 2 report unchanged. Separately, test
seeds 101–120 with the same action RNG seed in all three conditions.
Use the existing tasks' context streams and rewards. Compare no decay,
1% decay and 10% decay of action weights per 100 decisions. The first
100 decisions are exempt. Multiply after the learning update at 200,
300, etc. Count actions, including those awaiting delayed feedback.
Every scheduled boundary in these tasks has an update. Leave traces,
memory, learning rates and the value estimator untouched.

Doom used 10% after each round starting with round 13. These continuous
tasks have no comparable round. A 100-decision interval approximates a
short Doom round. A one-block warm-up lets even the shortest tasks
experience multiple applications. This tests transfer of the idea, not
a literal replay of the Doom schedule.

- Stable tasks train for three times their original budget. Count the
  correct actions actually sampled in the final fifth of the original
  budget and the equally long window ending at triple budget. Compare
  both late performance and change over time. For the maze, score only
  the first decision per trial. Test both priorities in T3 and attention
  on in T6 and T6b. T5 counts choices that reduce uncertainty, including
  when it is already zero. Also check the actual uncertainty level.
- For the T4 rule reversal, train 400 decisions under the old rule and
  1,200 under the new one. Repeat after 4,000 old-rule decisions as a
  stress test. Measure accuracy in the last 200 before, first 200 after,
  and last 200 after the flip, plus mistakes across all 1,200 new-rule
  decisions. Faster relearning at the expense of established skills
  would be a tradeoff.
- Separately test the existing competing-priorities environment with
  Holon's action policy. The original Bayesian arbiter has a different
  forgetting mechanism and no such action weights. Keep its task, 100
  training episodes before and 20 after the switch, and 250 fresh
  greedy evaluations per phase. Use the full candidate features in
  separate 30-bit blocks, one three-action group, learning rate 0.05,
  direct environment reward, no eligibility carryover and temperature 1.
  Report return (higher is better) and fraction of steps with any
  critically low need (lower is better). This is a new policy comparison
  within that environment, separate from the original arbiter results.

Report seed-level data and paired descriptive 95% intervals (10,000
resamples of whole seed pairs, RNG seed 20261219). No selection of
a winning rate or default change. These comparisons are exploratory.

## Follow-up after the first 20 runs

The first results show a large reversal benefit but a cost on T1 and T5.
Check those three tasks on fresh seeds 121–140 with 160 decisions per
block, the Doom time limit. Exempt the first block again. Include both
T4 training lengths. Keep all rates and scoring windows unchanged. This
tests whether the main tradeoff survives a different interval and seeds.
It cannot separate the effects of those two changes.

## Results

**Weight decay helps abandon an obsolete habit. It also weakens useful
habits.** Keep the existing engine default. The strongest case for the
10% setting is adapting to a rule reversal after a lot of practice.

The unchanged [Round 2 checks](../test/holon/agent/round2_toys_report.clj)
passed 9/9 with no decay and 1% decay, and 7/9 at 10%. The misses were
delayed seek/avoid (T1) and uncertainty reduction (T5). These checks use
one seed per task and mostly test final preferences. The larger experiment
below scores what agents actually did, including occasional exploration.

### A familiar rule becomes wrong

One choice used to be correct. Suddenly the other one is correct. The
agent gets 1,200 decisions to adjust. Numbers are averages over 20 runs
using 100-decision blocks.

| Old-rule practice | Decay | Correct just before | First 200 after | Last 200 after | Total mistakes after |
|---|---:|---:|---:|---:|---:|
| 400 | None | 99.4% | 0.7% | 94.9% | 472.5 |
| 400 | 1% | 99.4% | 0.9% | 99.9% | 391.6 |
| 400 | 10% | 99.2% | 23.6% | 99.4% | 167.0 |
| 4,000 | None | 100.0% | 0.08% | 0.08% | 1,199.3 |
| 4,000 | 1% | 99.98% | 0.18% | 55.5% | 1,018.0 |
| 4,000 | 10% | 99.25% | 22.5% | 99.23% | 172.3 |

After long practice, 10% decay prevented an average of 1,027 mistakes
(paired 95% interval 1,008–1,045). In the fresh 160-decision follow-up,
it prevented 972 (958–987). As a descriptive check, 20/20 runs with 10%
decay in each group got at least 90% correct over the final 200 decisions.
The unchanged policy did so in 0/20 in both groups. The 1% policy did so
in 10/20 in the first group and 0/20 in the follow-up. This simulation
cannot tell us whether the agent detected a change. Decay runs on a fixed
schedule regardless of what the agent experiences.

### Stable rules

The table shows the correct action rate near the end of extended training.
For T5, the preferred action reduces uncertainty when any remains.

| Task | None | 1% | 10% |
|---|---:|---:|---:|
| T1 delayed seek/avoid | 90.0% | 90.4% | 75.9% |
| T2 maze first choice | 99.8% | 99.4% | 96.6% |
| T3 prioritize health | 100.0% | 100.0% | 99.7% |
| T3 prioritize ammunition | 100.0% | 100.0% | 99.7% |
| T5 reduce uncertainty | 97.4% | 96.1% | 87.7% |
| T6 attention | 55.4% | 55.3% | 53.3% |
| T6b overlapping distractions | 54.8% | 54.3% | 53.2% |
| T7 teacher feedback | 100.0% | 99.9% | 99.0% |
| T8 remember a cue | 100.0% | 100.0% | 99.1% |

- T1 lost 14.0 percentage points at 10% decay (5.4–22.1). Most of
  that gap existed by the original training budget. The additional
  decline with longer practice was uncertain. The follow-up loss was
  smaller at 2.2 points (−7.5 to +12.1).
- T5 lost 9.7 points (8.9–10.4) and 5.6 points (4.8–6.4) in the
  follow-up. Yet average remaining uncertainty on the 0–1 scale stayed
  below 0.002 in every group. The practical cost was small.
- The T6 and T6b checks ask what the policy prefers when given the
  correct context directly. During actual training the policy received
  an empty input on roughly 67–69% of late decisions, even without
  decay. This additional diagnostic was added after the first pilot.
  Each scored action was checked against the environment's reward.

### Competing priorities

The agent tries to keep three needs satisfied as the effectiveness of
its actions changes. This uses the [A1 environment](ARBITER-DESIGN.md)
with a new action policy. The published Bayesian arbiter is unchanged.

| Decay | Return before | Return after | Critical steps before | Critical steps after |
|---|---:|---:|---:|---:|
| None | 0.3070 | 0.2528 | 0.106% | 0.753% |
| 1% | 0.3070 | 0.2895 | 0.106% | 0.174% |
| 10% | 0.2902 | 0.2957 | 0.355% | 0.263% |

One percent preserved the initial performance and reduced the fraction
of critical steps after the switch by 0.579 percentage points (0.340–0.848).
Ten percent produced the highest mean return after the switch but also
more critical steps before it. A critical step means at least one need
fell below 0.10 on a scale of 0–1.

## Reproduction and data

From the repository root with Jolt 0.8.35 and Python 3.11+ on PATH, run

```sh
python3 bench/scripts/agent-decay.py target/decay-trials target/decay-report --jobs 4
```

Each subprocess uses the test classpath and temporarily wraps the existing
policy functions. The wrappers run only within the report. No production
code, saved weights or Doom configuration changes. The Python driver
uses the standard library and reruns everything unless given `--reuse`
with a complete set of trials. Two full runs gave identical files.

- [Original checks](../bench/results/agent-decay/gates.json) record the
  acceptance thresholds' outcomes and the underlying measurements.
- [Per-run scores](../bench/results/agent-decay/seeds.csv) cover 960 runs.
  The budget counts actions for stable tasks, old-rule decisions for T4
  and episodes for priorities. Blocks count scheduled adjustments even
  for the control. Fractions range from 0 to 1. Empty cells do not apply.
- [Summary](../bench/results/agent-decay/summary.csv) reports averages,
  differences from no decay and paired percentile intervals. Change is
  late minus initial. Negative differences favor decay for mistakes,
  critical steps and remaining uncertainty. Intervals are descriptive
  and unadjusted for multiple comparisons. The two groups use different
  seeds and schedules, so compare rates within each group.
