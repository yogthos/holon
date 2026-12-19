# Why continued training can hurt health gathering

[Study design and commands](../../RETENTION.md) · [Earlier experiments](../exploration/README.md)

**The player can get stuck doing one thing.** In the independent check, the
default agent reached 450 points in 37 out of 100 games after 12 practice
rounds. After 60 practice rounds, it reached that score only 25 times.
In 78 games it spent at least 90% of its decisions repeating the same
combination of turning and moving.

## Can we recover useful behavior without more practice?

We replayed each final agent with its learned action preferences reduced
to a quarter of their strength. It still ranked the same choices first
in any given situation, but sampled alternatives more often. This changed
the moves it made and hence the situations it encountered.

| Agent after 60 rounds | Initial | Initial, softened | Independent | Independent, softened |
|---|---:|---:|---:|---:|
| Default | 396.84 | 480.64 | 369.72 | 404.16 |
| Bonus for visiting new places | 407.08 | 480.64 | 363.00 | 418.24 |
| Untrained reference | 387.04 | — | 379.84 | — |

Softening the default agent improved its average score in 8 of 10
independent runs. With the location bonus it helped in 9 of 10. Both
went to zero games meeting the repetition criterion. This suggests
overconfidence explains part of the decline. The independent results
for the softened agents are also consistent with chance-level play
when compared with the untrained reference. We cannot tell from this
test alone how much useful knowledge remained.

## Can we prevent the problem while training?

All three changes start after round 12 and use the same location bonus
during training. They share exactly the same first 12 practice rounds
for a given seed. The bonus is switched off during every evaluation.

| Training method | First group at 60 | Games reaching 450 out of 100 |
|---|---:|---:|
| Location bonus alone | 407.08 | 31 |
| Learn ten times more slowly | 379.60 | 22 |
| Pull 10% back toward the round-12 preferences each round | 398.20 | 30 |
| Reduce preferences by 10% each round (weight decay) | **533.44** | **68** |

The timing of the decline varied. With the bonus alone the initial group
averaged 461.60 after 3 rounds, 371.16 after 12 and 407.08 after 60.
Protecting the round-12 behavior can preserve a bad habit. In the
independent group the score fell from 382.68 at round 12 to 363.00 at
round 60. A fixed early stopping point looks unreliable.

## Does weight decay hold up on new runs?

We picked the strongest method on seeds 16–25 and tested it separately
on seeds 26–35. Each row below uses the same 100 test starts across
ten separately trained agents. A higher game score means longer survival.

| Independent check at 60 | Mean score | Reached 450 | Repetitive games | Packs per game | Map cells per game |
|---|---:|---:|---:|---:|---:|
| Untrained reference | 379.84 | 18 | 0 | 1.19 | 20.36 |
| Default | 369.72 | 25 | 78 | 1.07 | 10.50 |
| Location bonus | 363.00 | 19 | 80 | 1.30 | 16.10 |
| Location bonus with weight decay | **492.24** | **54** | **10** | **3.12** | **38.80** |

Weight decay beat the location bonus alone on 8 of 10 independent runs.
The gain was 129.24 points on average. A paired 95% bootstrap interval
ranged from −4.76 to +239.52, so there is considerable uncertainty,
including the possibility of no average benefit. The initial gain was
126.36 points (+39.68 to +213.52). These are separate comparisons.

On a fixed sample of situations the favorite action's average probability
fell from 91% with the bonus alone to 60% with decay. Even with decay,
an agent typically ranked the same action first in 93% of situations
with a unique favorite. It tried alternatives more often. A useful
movement habit could explain this result without learning to spot
health packs.

**Some agents still got worse.** With decay the independent group reached
the target 70 times at round 30 and 54 times at round 60. Seed 31 fell
from 640.0 to 351.2 with no repetitive games at the end. Seed 33 fell
from 620.4 to 303.2 with eight repetitive games. Repetition alone would
miss the first failure.

## Keeping an earlier copy when training goes badly

On 20 more training runs (seeds 36–55), we saved the agent at rounds 12,
30 and 60. All runs used the location bonus and weight decay after round 12.
Each copy played ten extra games. We chose the one with the highest mean
score, then used ten different games per run to measure the result.
The choice never used these final scores.

| Copy used | Mean test score | Reached 450 | Repetitive games |
|---|---:|---:|---:|
| Round 12 | 416.74 | 69/200 | 91 |
| Round 30 | 494.20 | 115/200 | 9 |
| Round 60 | 534.24 | 138/200 | 12 |
| Chosen using the extra games | **584.68** | **171/200** | **0** |

The extra games selected round 12 three times, round 30 eight times and
round 60 nine times. Compared with always using the last copy, this
improved ten runs, tied nine and hurt one. The mean gain was 50.44 points
(paired 95% interval +15.28 to +96.26). Compared with round 30, it
gained 90.48 points (+38.54 to +145.68). For example, on seed 37 the
round-30 copy scored 640 on the test games. Further training reduced it
to 322.4. The extra games identified the stronger copy before testing.

**Recommendation.** Keep several copies and use separate games to decide
which to play. Budget 30 extra games per run for selection. Weight decay
helps limit repetition, and keeping earlier copies can catch other losses.
These experiments use fresh starts on one map. They do not establish
performance on other maps or in combat. The demo defaults are unchanged.

## Data

The 100 training runs used 11,600 games including training, validation
and tests. The selected row reuses existing test games. Uncertainty
intervals resample paired runs, since games from one trained agent share
the same learned behavior. Treat the comparisons as exploratory. See the
[protocol](../../RETENTION.md) for sampling, timing and file conventions.

| Study | Pooled scores | Paired differences | Individual runs | All games |
|---|---|---|---|---|
| Initial | [Summary](summary.csv) | [Effects](effects.csv) | [Seeds](seeds.csv) | [Episodes](episodes.csv) |
| Independent | [Summary](followup/summary.csv) | [Effects](followup/effects.csv) | [Seeds](followup/seeds.csv) | [Episodes](followup/episodes.csv) |
| Choosing a copy | [Summary](selection/summary.csv) | [Effects](selection/effects.csv) | [Seeds](selection/seeds.csv) | [Episodes](selection/episodes.csv) |
