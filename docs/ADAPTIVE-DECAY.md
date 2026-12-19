# Can feedback tell us when to weaken action preferences?

The [short-term skills study](SHORT-TERM-SKILLS.md) compares fast
adaptive decay with learning the outcomes of each move directly.

## Plan before running the adaptive policies

Compare with the [fixed decay study](WEIGHT-DECAY.md) on the same
non-Doom agent tasks and scores. No changes to the engine. To design
the detector I inspected feedback from seed 101 without decay. In the
priorities task, negative signals are common and get larger after a
switch. In the uncertainty task, negative signals can be frequent
even while the need is nearly satisfied. Counting signs alone can mislead.

Each feedback sample is the scalar sent to the action learner, before
the update. Depending on the task this is a reward, a transformed
reward or a prediction error. Only past samples can trigger decay.
No task name, clock for a rule change, correct answer, test score,
or future feedback is available to the detector.

- For each non-overlapping block of 50 feedback samples, calculate loss
  as the mean of max(0, −signal). Compare two consecutive blocks against
  the same four immediately preceding blocks. Use the latter's mean loss
  as baseline and their mean absolute signal as scale (floor 1e−6).
- Both new blocks must exceed baseline by more than 25% of that scale
  and have at least five negative samples each. On detection, shrink
  all action weights by 10% after the current update. Keep the reference
  fixed. Continue at most eight reductions while loss stays above
  baseline plus 10% of scale. Stop on recovery or the cap and collect
  a fresh history. Leave memory, learning rates, traces and critic alone.
- Primary adaptive rate repeats every 100 feedback samples. Also test
  faster repeats every 50, with a matching fixed 10% control every
  50 samples after a 100-sample warm-up. The three original controls
  use no decay, 1% or 10% every 100 decisions after 100 decisions.
  Feedback arrives every decision except for T1 (three-step delay)
  and T2 (one update every four decisions).
- Run the nine original checks. Compare all six methods on seeds
  101–120 and verify the three original controls against the saved
  scores. Repeat on independent seeds 141–160 with T4 switches delayed
  by 37 decisions (437 and 4,037 old choices) to test timing sensitivity.
  Keep 1,200 new-rule choices. Keep the competing-priorities schedule
  and run all stable tasks in both groups.

Primary outcomes are total mistakes after the long T4 reversal, final
stable-task behavior and competing-priority return after the switch.
Record actual reductions and alarm times. Treat any alarm in stable
training or before a switch as a false alarm for rule-change detection.
Report the last 200 choices separately from the full adaptation cost.
Check whether adaptation saves mistakes relative to no decay and how
much it costs compared with constant decay. No tuning on the second group.

## Additional test after the first two groups

The fast adaptive version recovered but made more mistakes than constant
10% decay, and alarms were common on the uncertainty task and before
the priorities switch. Try one stricter variant on seeds 161–180.
Raise the threshold from 25% to 40% of the reference scale in both
blocks. If both exceed 75%, halve the action weights once at detection.
Otherwise use 10%. Continue with the fast version's 10% repeats and
unchanged stopping rule. The stronger initial reduction and stricter
threshold are tested together. A reduction count no longer represents
a constant dose, so record the number of halvings separately.

Compare against no decay, constant 10% and fast adaptive on all tasks.
Use 423 and 4,023 decisions before the T4 reversals. Check for fewer
stable-task alarms, fewer mistakes on T4 and missed switches in the
priorities task. This is an exploratory test with a separate group of
20 seeds. The first two groups remain unchanged.

## Timing diagnostic

No T4 reversal in the additional group triggered the initial halving.
A switch 23 decisions into a 50-sample block can make that first block
look moderately bad. Check all offsets 0–49 after 4,000 decisions on
each of five further seeds 201–205, using the same four schedules as
the additional group. Record the strength of the first response, total
mistakes and recovery. These are repeated measurements on five seeds,
so use descriptive counts and means only.

## Findings

**Adaptive decay helped the agent abandon a bad habit while preserving
several useful ones. Constant decay adjusted faster after a reversal.**
The fast adaptive version is the best candidate here for more testing.
The detector still makes mistakes, especially on the uncertainty task.
We left all engine and demo defaults unchanged.

All three adaptive versions passed the nine [original checks](AGENT-RESULTS.md).
Both constant 10% schedules passed seven. No decay and constant 1% passed
all nine. The longer tests show important differences the checks miss.

### When yesterday's right answer becomes wrong

The table uses the independent group of 20 agents per method. Each
practiced one rule for 4,037 choices, then had 1,200 choices to relearn.
Recovery means at least 90% correct over the last 200. Reductions count
the entire run, including old-rule training.

| Method | Mean reductions | Mean mistakes after switch | Recovered |
|---|---:|---:|---:|
| No decay | 0 | 1,199 | 0/20 |
| Constant 1% every 100 | 51 | 1,048 | 7/20 |
| Constant 10% every 100 | 51 | 168 | 20/20 |
| Constant 10% every 50 | 102 | 111 | 20/20 |
| Adaptive, repeat every 100 | 6.00 | 562 | 20/20 |
| Adaptive, repeat every 50 | 7.65 | 385 | 20/20 |

Both adaptive versions first triggered 63 decisions after the change
in all 20 runs. They had no earlier alarms on this task. Fast adaptive
saved 815 mistakes versus no decay (paired 95% interval 799–828) but
made 217 more than the original constant 10% schedule (195–239).
It also recovered in all 20 original runs and all 20 additional runs.
This supports eventual recovery under a stark reversal. The agent still
spends hundreds of decisions following its old preference.

### When the rules stay the same

Late correct choices in the same independent group, averaged over
the final scoring window of each task, with three times the standard
training budget. The constant comparison here and below is 10% every
100 decisions.

| Stable task | No decay | Constant | Adaptive | Fast adaptive |
|---|---:|---:|---:|---:|
| T1 delayed feedback | 85.3% | 83.3% | 85.3% | 85.3% |
| T2 maze | 99.9% | 97.1% | 99.9% | 99.9% |
| T3 health priority | 100% | 99.6% | 100% | 100% |
| T3 ammunition priority | 100% | 99.8% | 100% | 100% |
| T5 reduce uncertainty | 97.4% | 88.2% | 94.9% | 94.3% |
| T6 attention | 54.6% | 53.2% | 54.5% | 54.5% |
| T6b overlapping distractions | 54.6% | 52.2% | 54.6% | 54.5% |
| T7 teacher feedback | 99.9% | 98.9% | 99.9% | 99.9% |
| T8 remembered cue | 99.9% | 99.1% | 99.9% | 99.9% |

Both adaptive methods left six of the nine stable cases alone in every
run. Both fired in 17 of 20 uncertainty runs, 5 of 20 T6 runs and 3 of
20 T6b runs. The uncertainty task rewards reducing a quantity that can
already be at zero. Despite the difference in actions, mean remaining
uncertainty stayed below 0.001 on a 0–1 scale with either adaptive
method. The attention results count actual choices, including decisions
where no informative features reached the policy.

### Competing needs

This uses Holon's action learner in the [competing-priorities environment](ARBITER-DESIGN.md).
The original Bayesian learner is separate. Agents juggle three needs
and the actions' effectiveness changes. A critical step means at least
one need fell below 0.10. Each score uses 250 new games per agent
with learning off. Higher return and fewer critical steps are better.

| Independent group | Return before | Return after | Critical before | Critical after |
|---|---:|---:|---:|---:|
| None | 0.3023 | 0.2594 | 0.113% | 0.679% |
| Constant 1% | 0.3022 | 0.2917 | 0.110% | 0.160% |
| Constant 10% | 0.2928 | 0.2930 | 0.196% | 0.208% |
| Adaptive | 0.3018 | 0.2928 | 0.114% | 0.170% |
| Fast adaptive | 0.3019 | 0.2979 | 0.115% | 0.141% |

Fast adaptive improved return after the switch by 0.0385 over no decay
(0.0302–0.0474). Both versions raised alarms before the switch in 15
of 20 runs, and both triggered after it in all 20. A post-switch alarm
can occur by chance. This measure alone cannot prove detection.

### What the stricter version revealed

In the separate additional group, the stricter rule reduced the
number of agents with early alarms on competing needs from 13/20 to
1/20. It also triggered after the switch in only 15/20 versus 19/20 for
fast adaptive. Average return after the change fell from 0.2936 to
0.2822. On T5 it still triggered in 16/20 runs. No agent halved its
weights at the T4 switches in this group.

The timing check explains why. When a switch fell 13–29 decisions
into a block, the first block of losses was large enough to trigger
with the next block but too small for the stronger response. All 85
such runs averaged 380 mistakes. At the other offsets all 165 runs
halved the weights and averaged 193 mistakes. These groups differ in
timing as well as dose. Across all offsets, strict averaged 256 mistakes,
fast adaptive 390 and constant 10% 170. All three recovered in 250/250
cases. The strict setting is sensitive to where a block happens to start.

## Reproduce

From the repository root with Jolt 0.8.35 and Python 3.11+ on PATH, run

```sh
python3 bench/scripts/adaptive-decay.py target/adaptive-trials target/adaptive-report --jobs 4
```

The standard-library driver runs isolated Jolt processes. Each temporarily
wraps policy updates in the test classpath. Use `--reuse` only to summarize
an existing complete set of trials. The driver verifies the original
controls against the prior study. The first two groups each have 1,440
runs and the extra group 960. Timing checks add 1,000 more.

- [Per-run measurements](../bench/results/adaptive-decay/seeds.csv) include
  alarm decision numbers, counts of cuts and any halvings. A zero in
  `detected` means no alarm after a switch. Delay is conditional on
  an alarm. False alarms count runs with at least one early trigger.
- [Summary](../bench/results/adaptive-decay/summary.csv) gives paired mean
  differences from the named reference, with descriptive 95% intervals
  from 10,000 resamples of whole seed pairs (seed 20261219). No multiple
  comparison adjustment. Scores expressed as fractions range from 0 to 1.
- [Original checks](../bench/results/adaptive-decay/gates.json) and
  [timing checks](../bench/results/adaptive-decay/timing.csv) are separate.
  Methods `one` and `ten` use 100-decision intervals. `fast-fixed` uses
  50 feedback samples. `adaptive` and `fast-adaptive` repeat every 100
  and 50 feedback samples respectively while the trigger stays active.
