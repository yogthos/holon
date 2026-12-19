# Doom exploration results

[Protocol and commands](../../EXPLORATION.md) ·
[Health replay](history.csv) · [Screen](summary.csv) ·
[Independent health follow-up](followup/summary.csv)

**Finding.** A small reward for visiting new places during training produced
the strongest follow-up health result. It helped the agent retain more of
its early performance. Repetitive behavior still emerged. Keep this option
experimental and preserve existing defaults.

## Phase 0 · Why health gathering regressed

Replaying the original benchmark (0f8e427) and the current default (3812bdc)
with the same installed simulator reproduced the two different scores.
All rows below use the same five starting seeds and 60 episodes each.

| Code and isolated change | Mean score | Target reached |
|---|---:|---:|
| Original | 466.65 | 142/300 |
| Original with current goal calculation | 354.91 | 47/300 |
| Current | 354.91 | 47/300 |
| Current with original goal calculation | 418.04 | 101/300 |
| Original with the attention changes from 90a560e | 420.43 | 103/300 |
| Parent of 90a560e with that commit's loop and attention changes | 423.55 | 105/300 |

The health need has a target of 100 and a healthy range of 70–100.
Previously, crossing from 70 to 69 changed its penalty from zero to
0.4805, measured against 100. After the continuity fix in 90a560e the
penalty goes from zero to 0.0005, measured against 70. The same correction
makes a pickup just below 70 less rewarding. That changes the signal used
to learn actions and direct attention, even though the simulator still
scores survival the same way.

The change alone is sufficient to reproduce the current sequence of scores,
steps, target flags and action counts on the old base across all 300
episodes. Reversing it on the current base only partially restores the
old performance. Attention and loop changes also alter outcomes under the
old goal calculation. These effects interact. The replay does not assign
additive shares of the loss to separate modules. No correctness fix was
reverted in the working tree.

For loop swaps, the parent of 90a560e supplies the Q module required by that
loop. Its unmodified replay matches the original benchmark. The digest in
[history.csv](history.csv) covers the four outcome fields above, in seed and
episode order, and excludes elapsed time.

## Phases 1 and 2 · What helps the agent gather health?

The primary test uses ten fresh episodes per trained policy after 60 rounds.
Higher simulator scores mean longer survival. The training counts include
exploration. The fresh episodes use the learned policy without extra random
actions, temperature changes or curiosity payments.

| Training method | Training target /300 | Fresh target /50 | Fresh mean | Repetitive /50 |
|---|---:|---:|---:|---:|
| Default | 47 | 6 | 341.12 | 41 |
| Fixed random exploration | 104 | 7 | 339.36 | 50 |
| Selective exploration | 57 | 2 | 319.28 | 40 |
| Selective plus lower confidence | 84 | 9 | 360.24 | 40 |
| New visual scenes | 84 | 13 | 380.24 | 43 |
| Improved predictions | 85 | 15 | 405.28 | 34 |
| New places | 103 | 17 | 420.80 | 25 |
| Selective plus new places | 155 | 17 | 416.96 | 21 |
| Continuous full-health target | 113 | 18 | 420.72 | 40 |

A repetitive episode uses one action pair at least 90% of the time.
That can include a productive strategy such as moving forward while turning.
The actual score remains the deciding measure.

**Escape behavior.** The soft intervention reduced repetitive training
episodes from 220 to 17. During training, 82 of 787 alerts were followed by
a pickup within the recovery window, compared with 4 of 486 in the control.
Alert populations differ by policy. On fresh starts the reduction in
repetitive episodes nearly vanished (40 vs 41). Random exploration alone
also helped much more during training than afterwards.

**Curiosity.** With a first-visit bonus, the average number of distinct
map cells visited during fresh episodes rose from 8.34 to 20.62 and pickups
from 0.86 to 1.98. With a bonus for getting better at predicting scenes,
pickups rose to 2.08. The combined intervention had the most training
successes. It tied the place-only arm on fresh target counts. Both place
and prediction bonuses produced a perfect score on one seed. Removing that
seed substantially changes the estimates. These are leads for replication.

## Independent health follow-up

The follow-up used ten new training seeds and 4,000 episodes including
probes. Each checkpoint was tested on the same 100 evaluation starts
per method. The table shows mean survival scores and counts reaching 450.
Differences are paired by training seed against the default after 60 rounds.

| Method | After 12 | After 60 | Target /100 after 60 | Score difference (95% interval) | Seeds ahead /10 |
|---|---:|---:|---:|---:|---:|
| Default | 414.20 | 332.04 | 10 | — | — |
| New places | 445.56 | 419.00 | 34 | +86.96 (+8.80 to +166.48) | 7 |
| Improved predictions | 410.36 | 347.04 | 15 | +15.00 (−28.40 to +71.04) | 3 |
| New places plus escape | 377.48 | 410.56 | 31 | +78.52 (+10.68 to +150.88) | 5 |
| Full-health target | 407.68 | 401.64 | 32 | +69.60 (+4.36 to +140.28) | 7 |

The place bonus gave the highest observed final mean. The small gaps to the
combined and full-health runs do not establish which is best. Compared with
the control, the place arm visited 27.59 vs 9.83 distinct cells and collected
2.26 vs 0.66 packs per episode. It still repeated one action pair at least
90% of the time in 70/100 episodes. Target attainment fell from 44/100 at
12 rounds to 34/100 at 60, while the default fell from 32 to 10. A useful
next test would evaluate whether an earlier stopping point preserves the
benefit on additional maps. These two checkpoints cannot establish an
optimal stopping time.

Only the training reward used map coordinates for the place arms. Each probe
uses the normal observation interface. A bonus for better predictions alone
had a smaller effect in the follow-up and the interval includes zero. No
single intervention has established a reliable improvement across tasks.
The earlier Linear Q results are online training scores and do not provide
a matched frozen comparison.

## Other scenarios

The 60-episode checkpoint yielded these raw mean scores on 50 fresh episodes
each. Compare within each column because the games score different things.

| Training method | Basic | Defense | Pixel shooting |
|---|---:|---:|---:|
| Default | -7.96 | 5.04 | -196.60 |
| Fixed random exploration | 47.02 | 6.22 | -224.60 |
| Selective exploration | -14.22 | 3.28 | -196.60 |
| Selective plus lower confidence | -22.12 | 4.80 | -196.60 |
| New visual scenes | 38.96 | 3.46 | -170.70 |
| Improved predictions | 37.30 | 4.64 | -245.34 |
| New places | 48.74 | 4.56 | unavailable |

The selective and control defense agents each reached the target 48/50
times, but the selective agent averaged 1.76 fewer points. The pixel
detector never triggered during training. The visual tile sets changed
too frequently to meet the low-change condition, and pixel input excludes
coordinates. The scene bonus improved the mean pixel score on fresh
episodes but reduced the target count from 21 to 16. These experiments
provide no reliable improvement to pixel shooting.

## Checks and limits

- The 145 screen trials include 8,700 training and 2,900 probe episodes.
  All 1,200 control training episodes match the earlier plain demo runs on
  raw score, step count and target flag. All probes run on separate games
  and verify frozen policy and critic weights. Within-episode context is
  still active. Each task trains its own agent.
- The baseline is 3812bdc plus the experiment modules. The checkout also
  received a separate sizing CLI change during the study. That module is
  outside the trial dependency path. The follow-up ran from a source archive
  of 3812bdc with the same experiment modules.
- Local execution used Jolt 0.8.34 with the demo's own dependency file,
  Python 3.12.13 for the sidecar, ViZDoom 1.3.3 and macOS arm64. The batch
  and reporting scripts use the Python standard library. Parallel timings
  include contention and are provided for context.

- The demo test suite including ViZDoom integration passed 100 tests and
  3,713 assertions. Separate sequential reruns of the control and place arms
  on health seed 8 reproduced all 80 episode records per arm exactly apart
  from timing. Mean training times per decision in these two isolated runs
  were 0.93 ms and 0.90 ms respectively, including simulator and resets.
  This spot check does not establish a speed difference.
