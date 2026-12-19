# Can revisiting a decision teach a Doom player to survive?

## Experiment design

The [previous comparison](results/adaptive/README.md) favored fixed decay
and validation selection. In 43 of its 50 below-target games the chosen
player did not repeat one action pair for 90% of the game. In exploratory
replays a single change could help or hurt even with a pack near the
center of the view. We want to learn when a different action would help.

Use new player seeds 76–95. Reuse the previous 60-round training procedure,
including the practice bonus for visiting new places and 10% fixed decay
after rounds 13–60. Select among rounds 12, 30 and 60 using ten validation
games per copy and the latest copy in a tie. Freeze these 20 players.
No further exploration bonuses or updates to the base player.

### Phase 0 — measure consequences

Start with 12 calibration games per player. Pick a decision by a seeded
pseudorandom index within the completed game. Run all six turn and move
combinations there. The original action reuses the original game. For
each alternative, replay from the start with the same simulator seed and
player random draws. Check the layout, observations, encoded inputs and
moves up to the decision. Change the move once, then let the same player
finish. Record raw survival score, steps and pickups.

Measure the best minus worst final score. Call a spread of at least
100 points large, roughly one extra pickup's worth of survival on this
map. Track improvements and damage relative to the original, including
crossings of 450 in both directions. The best possible replay uses
hindsight. It is an opportunity estimate, never a playable score.

### Phases 1 and 2 — learn from practice

Use the same 16 new review games per player for three selectors. Each
receives six outcomes at one decision per game. Reuse identical branches.

* **Story** asks where the player was vulnerable with a pack in view.
  Prefer health at or below 28, then a near centered pack, mid centered,
  any centered, then other. Break ties by lower health, then earlier time.
* **Random** uses the phase 0 sampling procedure for an equal-budget control.
* **Learned** fits a linear predictor of score spread on calibration
  examples. Revisit the decision with highest predicted spread in each
  review game. The predictor gets the player's existing active input
  indices, previous action, elapsed decision bucket and binned action
  probabilities. It gets no game-specific rule, object names, score,
  future observations or access to the other selectors. The underlying
  player still has Doom's usual structured observations. The learned
  selector has the additional calibration cost.

For each selector separately, pool the 320 reviewed decisions across
players. Fit six linear predictions from the same sparse inputs to the
score of each action minus the six-action mean at that moment. Both
models use ridge regression with penalty 20. This shrinks noisy estimates
toward zero. No model receives a training seed or future game ID.

Use the predicted advantage of the best move over the player's sampled
move. Set a separate threshold per model at the 97th percentile of this
advantage across the original practice decisions, with a minimum of zero.
Act on the first strict exceedance per game and then leave the player
alone. This limits changes to the kind of single decision we practiced.
The story rule only chooses training examples. All three policies use
the same inference procedure.

### Evaluation

Test each frozen player and its three learned policies on 20 fresh
starts. No retries, search, teacher or feedback updates during testing.
Each test uses only information available at the time of the action.
The replay checks run after the games to verify pairing. Compare mean
raw score with the unchanged player, and learned selection with random
selection on both review spread and test score. Report 450 crossings
and intervals from 10,000 paired bootstrap draws over player seeds.
Intervals are exploratory and conditional on these shared fitted models.

Training uses the original seed. Validation adds 2000, calibration 4000,
review 5000 and test 6000. Each game adds 1000003 times the zero-based
game index. After validation, restart the player and random stream for
each game so a longer game cannot change the next one. These tests
measure new starts for the same players on one map. No claims about
other tasks or unfamiliar players.

## Reproduction

Use the [Doom setup](README.md) with Python 3.10 or later and NumPy in
the same virtual environment. The recorded run used Jolt 0.8.35,
ViZDoom 1.3.3 and NumPy 2.5.5. From the repository root, use the first
command to run the full study. The second verifies completed files and
rebuilds the reports without playing any games.

```sh
demos/doom/.venv/bin/python demos/doom/histories.py target/histories target/histories-report --jobs 4
demos/doom/.venv/bin/python demos/doom/histories.py target/histories target/histories-report --reuse
```

The first directory contains selected players, per-game traces of active
inputs during review, the spread predictor in `selector.json` and three
policies in `models.json`. Each stage finishes before fitting the next
model. Reuse checks fitted parameters on the same installation. The
script verifies separate layouts across calibration, review and test,
and checks that the learned selector chose a maximum of the predictor
on each review game. No new production dependencies or defaults.

### Encoding

The model uses the same 627 binary inputs as the player, plus a constant,
the previous move (six choices plus start), the decision index divided
into blocks of 20 and the five individual turn and motion probabilities
in bins of width 0.2. The two extra numerical blocks have 10 and 25
positions respectively. These 670 inputs go into a linear model. Both
the spread predictor and the action model minimize squared prediction
error plus 20 times the sum of squared coefficients. Random review uses
`((48271 * spawn) % 2147483647) % game_length` as a zero-based position.

The [results](results/histories/README.md) include the individual game
records. Actions 0 and 1 turn left, 2 and 3 face straight, 4 and 5 turn
right. Odd actions move forward and even actions give no forward input.

## Additional timing check

After the first five players' review games, the learned selector looked
much earlier than the story rule. Earlier decisions leave more time for
trajectories to diverge. For a diagnostic control, assign each review
game the decision index picked by the learned selector in the next game
of the same player, wrapping the last to the first. Clip to the last
valid move if needed. Re-run the six actions at this transferred time.
Check the same starting layout, original decision and outcome before
comparing spread with the learned selector. This post hoc check has no
role in fitting the policies or choosing test games.
