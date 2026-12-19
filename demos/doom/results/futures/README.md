# Repeated futures and learning to steer in Doom

**The short-term steering policy transferred to a second map.** On
Health Gathering Supreme, full survival went from 17/200 to 158/200.
Replaying the steering player's moves from a different layout also
gave 17/200. All 20 new players improved their mean survival score
with the steering policy. No training used the second map.

The original idea of teaching one correction from several possible
endings produced no clear survival gain. Each outcome depended heavily
on what the player did afterward. We switched to learning which moves
were followed by health recovery in the next eight decisions. Evaluation
still rewards survival. [Study design and reproduction](../../FUTURES.md)

## Did repeated futures improve the one-move correction?

Each method played the same 400 new starts with the 20 original players.
The one-move models share the same training decisions, model class
and opportunity to change at most one decision. Only the training
targets differ. Full survival means finishing all 160 decisions alive for 640 points.
A player that dies during decision 160 still incurs a death penalty. The 450-point marker is less demanding.

| Player | Mean score | Reached 450 | Full survival |
|---|---:|---:|---:|
| Original fixed decay and checkpoint selection | 603.90 | 365 | 334 |
| Learn from one ending | 605.82 | 364 | 342 |
| Learn from the mean of five endings | 598.21 | 358 | 325 |
| Require consistent evidence in five endings | 602.38 | 357 | 334 |
| Steer from short-term recovery | 640.00 | 400 | 400 |

The steering policy changes the inputs used for learning, the objective
and how often it can act. Its gain cannot be attributed to averaging
over more futures.

Compared with the original player, averaging five endings changed mean
score by −5.69 points (paired 95% interval −13.56 to +2.40). Requiring
consistency changed it by −1.52 (−8.15 to +5.73). The steering policy
improved the mean by 36.10 (+24.47 to +48.74) and achieved full survival
in all 66 games in which the original player died.

## Why a great ending can teach a bad lesson

We revisited the [320 decisions selected in the previous study](../histories/README.md).
For 49 decisions, one alternative beat the original move on the first
replay. Take the best such move, breaking ties by action index. Its average
advantage was 223.0 points. When we tried the same move with four new
sequences of subsequent decisions, that advantage fell to 11.8 points.
Only **two of the 49** won at least three of those four comparisons.
Nineteen did not win any. Selecting the best of six outcomes naturally
favors lucky results. The extra futures measure how well those choices
hold up once we stop selecting on that luck.

Recall player 80, practice game 5. Going straight on decision 9 turned
a 284 into a 640. Across four new continuations, straight won once,
lost once and tied twice. Even at the same moment, that particular
change did not qualify as a consistent improvement.

Across the six moves, only 16 of 320 decisions had any alternative with
a positive mean advantage and three or more wins out of five. In 278
cases neither an improvement nor a penalty qualified. The consistent
model had very few examples that distinguished between moves. The cap
of 640 masks differences between successful paths.

## Learning from the next eight decisions

We grouped actions by the direction of the visible health target,
counting how often health rose in the following eight decisions. The
player already gets object labels and directions from the Doom adapter.
We supplied the health signal and time window. The data selected one
of six possible moves for each direction.

| Target | Left | Left + forward | No input | Forward | Right | Right + forward |
|---|---:|---:|---:|---:|---:|---:|
| Left | 27.9% | **31.6%** | 20.0% | 26.3% | 16.9% | 21.4% |
| Center | 25.9% | 36.1% | 30.1% | **44.3%** | 25.5% | 35.6% |
| Right | 15.7% | 20.8% | 17.4% | 22.6% | 25.9% | **31.6%** |

These are overlapping windows from related paths. They measure
associations, not the causal benefit of pressing a button. The test
games below check the effect of using the resulting policy.

The 914,232 windows from the extra continuations and the 41,824 windows
from just the 320 original practice games produced **the same three
choices**. This second fit was a follow-up check. It suggests a much
cheaper route to the same behavior in this population. Both versions
match the earlier [hand-written rule](../cues/README.md) while a pack
is visible. Neither used that rule as a teacher. When there is no visible
target, the original trained player chooses the action.

## Did the player need to see the current game?

We froze the table and gave it to 20 newly trained players on fresh
starts. The reversed condition swaps left and right for the table.
The replay condition takes the steering player's sequence of moves from
a different start and plays it without responding to the current view.

| Map and player | Mean survival score | Reached 450 | Full survival |
|---|---:|---:|---:|
| Standard, original | 571.68 | 160/200 | 144/200 |
| Standard, steering | 640.00 | 200/200 | 200/200 |
| Standard, directions reversed | 414.30 | 67/200 | 35/200 |
| Standard, moves replayed | 614.28 | 184/200 | 178/200 |
| Supreme, original | 352.41 | 34/200 | 17/200 |
| Supreme, steering | 592.37 | 174/200 | 158/200 |
| Supreme, directions reversed | 320.84 | 12/200 | 5/200 |
| Supreme, moves replayed | 365.95 | 41/200 | 17/200 |

On the standard map, replaying movement helped substantially. Responding
to the current view added another 25.72 points (+17.40 to +34.16) over
replay. On Supreme, the same comparison favored live steering by 226.43
points (+203.22 to +249.61). The improvement over the original player
was 239.97 points (+218.48 to +262.00). Wrong directions were costly
on both maps. These checks support genuine dependence on the current
direction cue.

The player gets the visible pack direction from structured simulator
labels. This experiment tests learning what to do with that information.
It does not demonstrate recognition from raw pixels, general planning,
or transfer outside these two scenarios. The test stops at 160 decisions,
earlier than the simulator's own timeout. The observed 600/600 across
the two standard-map groups is no guarantee of perfect future play.
The experiment leaves the demo and shared learner defaults unchanged.

## Records

- [Per-decision results](decisions.csv) and [all moves across five futures](scores.csv).
  The column `score_0` is the original continuation. Columns `score_1`
  through `score_4` use the new streams.
  Support counts strict differences agreeing with the mean difference's sign.
- [Recovery counts by cue and action](recovery.csv). Moves 0 and 1 turn
  left, 2 and 3 do not turn, 4 and 5 turn right. Odd IDs move forward.
- [Selected players](players.csv) and [all evaluation games](games.csv).
  Episodes are zero-based. Decision fields are one-based. The first change
  is recorded for the initial test, including the first of potentially
  many steering changes. Rescue and spoiled count crossings of 450.
- [Summary](summary.csv) and [paired differences](effects.csv). The test
  uses 400 starts and five methods. Each confirmation uses 200 starts
  and four methods. Intervals are exploratory and conditional on the
  fitted policies. Each comparison uses paired player means. No game
  in any evaluation updates the model or uses future information to play.
