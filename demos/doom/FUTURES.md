# Does an action help across different possible futures?

## First experiment

Use the 320 decision points chosen by the learned selector in the
[alternative histories study](HISTORIES.md). Reuse its six original
endings. For each decision, run each of the six moves four more times.
Change the player's random stream only on the step **after** the chosen
move. Within one continuation all six moves get the same random stream.
The simulator start stays unchanged. Reproduce each original score,
action and input features, and check each trajectory up to the fork.

Compare three ways to teach one correction per game, using the same
inputs, ridge penalty, and 97th percentile threshold calibration as before.

* Single uses the original one ending per move.
* Mean uses the average of all five endings per move.
* Consistent compares each move to the original within each of the
  five futures. Keep its mean advantage or disadvantage only when at
  least three comparisons strictly support its sign. All other moves
  receive the original move's mean. If there are no consistent differences,
  predict no preference at this point.

Measure how often the best move in the first ending still helps on the
other four. Break ties in favor of the original move, then the lowest
index. Compare each trained policy to the original frozen player on
20 fresh layouts per player, seeds 76–95, base 7000 + seed. No assisted
play, additional learning, new sampling or search in the test game.

## Second hypothesis

Most first endings reach the time limit, leaving little evidence to
distinguish good moves. The replays also contain hundreds of thousands
of examples of what happened in the next few seconds. Test whether
those can teach a reusable skill, even if the final score cannot.

In each of the four sets of new continuations, use the recorded sequences
starting at the fork. For every decision with a full eight decisions of
follow-up, record whether health rose at least once over the next eight
steps. Include all subsequent sampled moves, not just the forced first
one. Group by the visible health target's direction from the ordinary
adapter (left, center or right) and actual move. For each direction,
choose the move with the highest observed frequency of subsequent
recovery. Leave the base player in control when no target is visible.
The mapping is fitted from the player's own play. We supply the target
category, time window and health improvement signal. It never sees a
scripted player. This is observational learning and can inherit biases
from the behavior in the recordings.

Use raw survival on the same 400 fresh games as the primary measure.
Compare with the unchanged player. If promising, check fresh players
and starts, deliberately reverse the directions, and test transfer to a
different map. If it falls short, diagnose before choosing the next test.
Keep confirmation data separate. Score 450 is a useful secondary marker
on this map. Use paired 95% bootstrap intervals over players throughout.

### Confirmation plan

The first 1,056 training continuations suggested a direction-dependent
skill. Set aside 20 new independently trained players (96–115) for a
paired confirmation. For each one, test ten unseen starts per map,
using base 8000 + seed on the standard arena and 9000 + seed on
ViZDoom's health_gathering_supreme map. Keep the trained skill frozen
and use the same 160-decision cap and raw survival score on both.
Every game index adds 1000003 to the base.

* Compare the newly selected fixed-decay player with the same player
  using the learned table whenever an appropriate cue is present.
* Reverse left and right for the table only. Keep the player's own
  fallback action whenever there is no cue.
* Record the normal skill's actions. Play the next layout's action tape
  without reacting to the current view, wrapping games and cycling short
  tapes as in the earlier cue study. This preserves familiar movement
  patterns while removing their alignment to what the agent sees.

Select no policies using the confirmation results. Report both maps
including unfavorable results. We want a repeatable raw survival
improvement and evidence that responding to cues matters. A rise in
pickup count alone is insufficient.

### Is replay necessary to learn the table?

After the first 164 review games produced the same three moves with
and without extra continuations, add a descriptive check on all 320.
Fit the identical eight-decision statistic using only the original
unassisted games. Compare all three entries with the table from the
repeated futures. If the entries match, the policies are identical at
every possible input and the same evaluation applies to both. This
check does not address how to acquire the base player, how few games
would suffice or what would happen with another population.

## Running the study

Use the [Doom setup](README.md) and the [histories](HISTORIES.md)
working directory, including selected players, fitted models and
original review traces. The first command below creates it if needed.
Run from the repository root with Jolt on PATH. The recorded study
used Jolt 0.8.35, ViZDoom 1.3.3 and NumPy 2.5.5.

```sh
demos/doom/.venv/bin/python demos/doom/histories.py target/histories target/history-report --jobs 4
demos/doom/.venv/bin/python demos/doom/futures.py target/histories target/futures target/futures-report --jobs 4
```

The second command writes the learned policies and trajectories into
`target/futures`. Use `--reuse` on that command to verify the saved policy
against a refit on the same installation and regenerate the report from
completed games. The optional experiment uses only the test classpath.
No simulator or default agent settings change.

* The original player draws from its usual sequence until the chosen
  action. Continuation k (1 to 4) resets the policy generator to the
  game seed plus 100000000 times k immediately before the next draw.
* Each health observation is the reading before the corresponding move.
  A gain is any increase between consecutive readings. An eight-step
  window requires nine readings. Ignore missing targets. Normalized
  bearings below −0.15 and above +0.15 indicate left and right. The
  rest are centered. Ties in the frequency table favor lower move IDs.
* The standard map check uses the initial pack coordinates. The Supreme
  check uses all initial object names and coordinates because that map
  has custom packs, poison and varying player starts. These coordinates
  are only used for validation. The behavior uses visible labels.
* Separate model selection, practice and test games use distinct seed
  ranges. The 95% intervals use 10,000 resamples of paired player means
  with seed 20261217. They describe sampling uncertainty conditional
  on this training set and these fitted policies.

See [results and game-level records](results/futures/README.md).
