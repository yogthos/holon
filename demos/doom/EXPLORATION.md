# Exploration experiments, phases 0–2

## Protocol fixed before comparing interventions

Phase 0 replays the old and current default, then exchanges the goal calculation
between source archives. Compare the simulator reward, steps and target flag
episode by episode. Keep the continuous distance-to-range fix and all official
scenarios unchanged in the experiment. No default changes based on this screen.

Use identical starting seeds 1–5 per arm, 60 online training episodes each.
Primary task is health_gathering. Check basic and defend_the_center for side
effects, and basic_pixels as a stress test. Each checkpoint after 12 and 60
episodes gets 10 evaluation episodes on fresh starts (seed 1000 + training
seed, same schedule at both checkpoints). Evaluate copied policy and critic
weights without training updates, exploration interventions or curiosity reward.
Use fresh episode context. Keep raw simulator scores separate from all bonuses.

- Control runs the default policy. Fixed exploration samples uniformly with
  probability 0.10 per action group throughout training.
- Selective exploration uses 0.35 for 12 decisions after 16 steps with a
  dominant repeated action pair (at least 14), no pickup/hit/kill and little
  change in the player's position or visual scene. The soft variant also
  raises policy temperature from 1 to 4 during the escape. Clear on success
  and at episode boundaries. Track natural recoveries under every arm.
- Curiosity trials add a maximum of 2 internal reward units per step, separately
  for first visits to coarse visual scenes, first visits to 64-unit map cells,
  or improved prediction of the next scene given scene and action. Exclude
  clocks, rewards and health counters. First-visit sets reset each episode.
  Progress uses a running outcome frequency predictor, positive change between
  adjacent four-observation blocks of pre-update accuracy (probability assigned
  to actual outcome), diminishing with experience. Skip terminal transitions.
  Map cells use simulator player coordinates only as training feedback, so omit
  this arm for pixels. Also test combined selective exploration and place reward
  on health, where the player can roam freely.
- As a phase 0 diagnostic on health only, target full health continuously
  (range 100–100) using the corrected formula.

Primary outcome is average raw health reward on the final held-out probes,
paired by training seed. Also report target rates, first/last 12 training
episodes, repeated behavior, recovery, unique places, pickups, elapsed time and
seed variability. Compare with fixed exploration and check for combat losses.
Treat effects as exploratory given five independent runs and multiple arms.
Probe seeds vary starts in the same maps. No claim about unseen maps.

## Independent follow-up decided after the first health results

One seed contributed a perfect final probe score to both the place and
prediction-progress arms. To check sensitivity, repeat those two arms and the
control on health with seeds 6–15 and probe seeds 1006–1015. Keep training,
checkpoint selection and metrics unchanged. Report separately from the
screen, with a paired seed bootstrap (10,000 resamples, seed 20261217).

After the combined and full-health arms finished in the screen, both also
scored near the top. Include them as secondary follow-up comparisons on the
same ten training seeds. This extension was chosen before either arm ran on
those seeds. Two follow-up control shards (6 and 7) had already completed.

## Reproduction

Use a Jolt installation, Python 3.11+ and the ViZDoom setup in
[README.md](README.md). Run these commands from the project root. The
history replay also needs local Git history at the commits listed
in [history.csv](results/exploration/history.csv) and an absolute
`DOOM_PYTHON` if overriding the demo virtual environment.

```sh
python3 demos/doom/replay_health.py target/health-replay
python3 demos/doom/exploration.py target/exploration --jobs 4
python3 demos/doom/exploration.py target/exploration --jobs 4 --confirm
python3 demos/doom/exploration_report.py target/exploration target/report
python3 demos/doom/exploration_report.py target/exploration target/report/followup --confirm
```

For a short check from `demos/doom`, run one seed (60 training episodes,
20 probes). The filename can be any new path.

```sh
jolt -m doom.exploration-run health_gathering place 1 ../../target/one/place.json
```

Use `--resume` only for the same version and protocol. The batch runner
validates each result and writes it atomically. Evaluation starts a separate
game process with the base scenario's initial policy settings and no bonus.
The full-health diagnostic keeps its modified need. Each probe starts fresh
attention and credit state, with the normal within-episode temporal context.
The runner checks that every copied policy and critic weight is unchanged
after all ten episodes. No evaluation experience flows back to training.

## Interpreting the files

- `episodes.csv` contains the underlying raw scores, hit flags and diagnostics.
  Episodes use zero-based indices. The checkpoint column distinguishes
  training from the two sets of held-out episodes.
- `seeds.csv` gives one row per seed and reporting period. `summary.csv` pools
  five seeds for the screen and ten for the independent follow-up.
  `early` and `late` are subsets of training, never additional trials.
- `score` is the mean raw simulator reward. `reached` counts episodes meeting
  the scenario target (health 450, defense 2, either basic scenario 0).
  `delta` is the score difference from control. `wins` counts strictly positive
  paired differences. `lo` and `hi` are 2.5% and 97.5% bootstrap percentiles
  over training seeds, enumerated for the five-seed screen and sampled in
  the follow-up. Intervals are descriptive and have no multiple-test correction.
- `dominant` is the most common joint action's share of decisions in an
  episode. `repetitive` counts episodes where that share is at least 90%.
  Counts of `recoveries` include alerts followed by a health pickup, hit or
  kill within 12 decisions. An episode can end before that window closes.
  `assisted_steps` counts selective interventions only. Fixed exploration is
  enabled throughout training. `bonus` is mean cumulative curiosity reward
  per episode in the summaries.
- `places` and `scenes` count distinct cells and item sets visited per episode,
  excluding terminal frames. Coordinates come from the existing DoomPlayer
  object in the structured sidecar. The pixel scenario lacks this data,
  so places is zero there. Places do not become policy inputs.
- Episode time includes the simulator and reset, excluding setup, checkpoint
  copies and reporting. Parallel execution makes these times unsuitable for
  a standalone latency comparison.
