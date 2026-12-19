# What did the alternative histories teach the player?

**Keep the fixed-decay player chosen by validation.** Reviewing six
possible endings exposed decisions that mattered. None of the three
ways of learning from them reliably improved survival on new starts.

## How well did the players do without retries?

We compared the same 20 players on the same 400 fresh starts. The three
trained variants could change one decision, using only the current and
past inputs. The unchanged player already survived the whole game often.
The 450-point threshold is a secondary measure. A full game earns 640.

| How practice moments were selected | Mean score | Games reaching 450 | Changed move | Rescued | Spoiled |
|---|---:|---:|---:|---:|---:|
| Unchanged player | 604.85 | 359/400 | 0 | — | — |
| Random | 603.54 | 363/400 | 278 | 16 | 12 |
| Low health and pack location | 602.90 | 357/400 | 320 | 14 | 16 |
| Learned from earlier replays | 597.84 | 354/400 | 266 | 8 | 13 |

A rescue crossed 450 from below. A spoiled game crossed it from above
or exactly 450. Random review produced four extra games reaching 450,
but lost 1.31 points on average (95% interval −10.71 to +6.70).
The low-health approach lost 1.95 (−10.04 to +5.80). Learned selection
lost 7.01 (−15.41 to +0.53) and trailed random by 5.70 (−14.98 to +3.71).
All intervals resample the 20 matched players and hold the fitted models
fixed. The previous study used different players and test games, so its
75% rate is not a paired comparison with these results.

The learned approach changed a move in 266 games. Scores went up in
10, down in 26 and stayed the same in 230 of those games. In player 86's
14th test game, switching from turning left to turning right while moving
forward on decision 14 turned a 284 into a 640. In player 77's seventh
test game, going straight instead of turning right on decision 12 turned
a 640 into a 284. These are two extreme examples.

## One game with two very different moments

Player 80, practice game 5, took a right turn while moving forward at
decision 9. It had 84 health. It collected nothing and scored 284.
At decision 91, it had four health and a pack appeared in the middle
distance straight ahead. That was the moment our low-health rule chose.
Trying every available move there gave exactly the same result.

The learned selector chose decision 9. Going straight forward just once
there gave the player four pickups and the full 640 points. Moving
forward while turning left also led to 640, with five pickups. The player
made its own choices for the remainder of each retry. We can say that
an earlier decision changed this outcome. We cannot tell whether a
different sequence of several moves late in the game would also work.

## How often could one decision matter?

In 240 calibration games we revisited one randomly sampled decision per
game. In 183, all six moves gave identical scores. In 53, the gap between
best and worst was at least 100 points. In 19 games an alternative could
bring the player up to 450. In 12 it could bring the player below 450.

For the next 320 practice games we gave each method the same original
game and the same six moves at its chosen decision. The low-health rule
picked decision 100 on average. The learned selector picked decision 14.
These are practice results with access to the endings of all six retries.

| Choice of moment | Mean score spread | Spread ≥100 | Possible rescues | Possible losses |
|---|---:|---:|---:|---:|
| Low health and visible pack prioritized | 26.80 | 42 | 8 | 16 |
| Random | 49.61 | 70 | 22 | 19 |
| Learned | 101.56 | 129 | 32 | 61 |
| Timing borrowed from another game | 103.03 | 133 | 31 | 66 |

The learned selector beat random selection by 51.95 points of spread
(+39.11 to +65.41). But taking the decision number from another game of
the same player worked just as well within uncertainty. The difference
was −1.46 points (−16.45 to +12.68). Both selected decision 14 on
average and decision 9 at the median. Only 18 of 320 positions coincided.
This extra comparison was motivated by the early results. We have no
clear evidence here that reading the scene improved on picking early.

A useful next question is whether a move helps repeatedly. Replay the
same choice with several different continuations, and learn only when
the advantage survives the variation. A single lucky route can currently
teach a large preference even if it seldom works again.

## Records and limits

[Protocol, code entry point and commands](../../HISTORIES.md).
The study used 1,200 base training games, 600 validation games, 1,440
calibration games, 5,090 review games, 1,920 extra timing checks and
1,600 final games. That gives 11,850 simulated games counting replays.
The 960 distinct calibration, review and test starts have no duplicate
pack layouts. Practice methods share the original game and any identical
branches. Only the learned selector uses the 240 calibration examples.

Each alternative gets one continuation with the same random stream.
A different movement can change what happens much later. A large spread
can reflect sensitivity to the path and luck with future pickups, even
if the player cannot tell which action is best. Each policy could alter
at most one decision. Longer plans and generalization across maps remain
untested. The demo and shared learning engine are unchanged.

- [Practice decisions](forks.csv) lists the alternatives and actual
  original action. Decision numbers start at one. Episode indices start
  at zero. The centered field codes near, middle, other centered and
  no centered target as 0, 1, 2 and 3. The protocol gives the action map.
- [Fresh games](test.csv) records each change and its outcome relative
  to the unchanged player. Blank decision fields indicate no change.
- [Players](seeds.csv) gives validation choices, practice spreads and test scores.
- [Summary](summary.csv) and [paired differences](effects.csv) give the
  aggregate results. Differences subtract the reference. Wins count
  strictly positive differences in paired player means.
