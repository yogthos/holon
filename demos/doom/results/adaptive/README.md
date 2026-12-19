# Feedback-triggered decay in Doom health gathering

**Fixed decay worked best on this map.** After 60 practice rounds,
the adaptive player scored about the same as the player with no decay.
Both often repeated one combination of turning and moving for nearly
the whole game. The fixed schedule largely prevented that behavior.

[Protocol and reproduction](../../ADAPTIVE.md) · [Earlier retention study](../retention/README.md)

## How long did the players survive?

Higher scores mean longer survival. A player who lasts the full game gets
640 points. The scenario sets a target of 450 for the mean score. We also
count how many individual games reach 450. Each row covers 20 trained
players with ten test games each.

| Copy | Decay | Mean score | Games ≥450 | Repetitive games | Pickups per game | Map cells per game |
|---|---|---:|---:|---:|---:|---:|
| Round 60 | None | 413.46 | 69/200 | 162/200 | 2.13 | 22.55 |
| Round 60 | Adaptive | 407.68 | 67/200 | 155/200 | 2.14 | 21.63 |
| Round 60 | Fixed | 510.88 | 126/200 | 1/200 | 3.46 | 42.67 |
| Validation choice | None | 425.30 | 76/200 | 160/200 | 2.29 | 23.90 |
| Validation choice | Adaptive | 416.36 | 73/200 | 153/200 | 2.24 | 22.86 |
| Validation choice | Fixed | 553.04 | 150/200 | 11/200 | 4.20 | 52.22 |

Each method got the same reward for visiting new places during practice.
Tests used the raw game score with learning, bonuses and interventions off.
A game counts as repetitive if at least 90% of decisions used the same
turn and movement combination. A repeated action can sometimes work.
Survival score is the primary measure.

At round 60, adaptive beat no decay in four matched runs, tied in 12
and lost in four. The mean difference was −5.78 points (95% interval
−58.16 to +41.16). Individual results varied widely. With seed 70,
adaptive improved the score from 393.2 to 640. With seed 73 it fell
from 640 to 284. Adaptive lost to fixed in 15 of 20 runs, averaging
103.20 points less (adaptive minus fixed, −177.04 to −24.84).

Keeping the copy that scored highest on separate validation games
improved fixed decay by 42.16 points on average (+13.96 to +73.76).
It picked round 12 twice, round 30 seven times and round 60 eleven times.
Adaptive still trailed fixed by 136.68 points (−196.52 to −74.00).
For this scenario, use fixed decay and keep the validation winner.

## Did the detector notice trouble?

The adaptive rule looks for worsening feedback. It made 50 reductions
across 20 players, compared with 960 on the fixed schedule. The median
adaptive player got just one reduction. Four players had no alarm. Among
the 16 who did, the median first alarm came in round 25. By round 12,
137 of 200 adaptive test games already met the repetition criterion.

For a separate check, the detector watched players with no decay without
changing their actions. Across 40 intervals between successive saved
copies, 11 ended with a lower test score. Only four of those intervals
contained an alarm. Alarms also occurred in 14 of the 29 intervals where
the score held steady or improved.

There was some evidence of short-term trouble around alarms. Fourteen
players had both alarm and quiet rounds with five complete practice games
on each side. Comparing the five games after with the five before,
their scores fell by 13.0 points around alarm rounds and rose by 6.0
around quiet rounds, averaging within each player first. The windows
overlap. An alarm could follow a decline already underway.

These checks suggest that watching for worsening feedback misses persistent
habits. The schedules differ in timing and number of reductions, so this
comparison cannot separate those effects. It covers fresh starts on one
map. The demo defaults are unchanged.

## Records

The 7,200 games comprise 3,600 training, 1,800 validation and 1,800 test
games. The validation choice reuses the chosen copy's test games. All
intervals are exploratory paired bootstrap intervals over 20 training
seeds, with 10,000 resamples. Games from one player share its training.

- [Summary](summary.csv) includes rounds 12, 30 and 60 and the validation choice.
- [Differences](effects.csv) subtract the reference column's mean score.
  Wins count strictly positive differences across matched seeds.
- [Runs](seeds.csv) lists the chosen round, applied reductions, first
  alarm round and alarm times in training decisions.
- [Detector check](shadow.csv) uses only players with no decay. Empty
  changes indicate that there were no eligible rounds of that type.
- [Games](episodes.csv) uses zero-based episode numbers. Training
  `alarms` start a sequence of `suggested` reductions. Only `cuts`
  change weights. The older stalled-action monitor records `alerts`
  separately and never intervenes here.
