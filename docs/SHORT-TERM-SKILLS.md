# Do short-term outcomes teach useful actions outside Doom?

**Yes, when the agent can see a useful clue and work out when the
consequence arrives.** The most consistent gain came when a once-good
move became a bad one. After 4,000 steps of practice the original agent
stuck with the old rule for almost the entire test. The new one made
118 mistakes in the next 1,200 decisions, compared with 408 for
[fast adaptive decay](ADAPTIVE-DECAY.md) and 1,199 for the original.

This is an opt-in alternative for experiments. No default changed.
It learns a small table of what tends to follow each move in a given
situation. The experimenter still supplies the cues, available actions
and measurable outcomes. A change in priorities can reuse several
tables immediately. When the world changes, the tables need new evidence.

## What the learner does

Consider two moves that refill different supplies. If the agent chooses
ammo and then corrects itself by getting health, health goes up shortly
after **both** moves. An eight-move window can reward the mistake.
Looking at the strongest association during normal play can also latch
onto a pattern the agent created by its own choices.

So we let it try random moves for 128 decisions and look for the delay
at which the moves have most clearly different consequences. We then fix
that delay and keep learning which move works. In all 20 fresh runs it
chose three steps for both delayed tasks and zero for health and ammo.
This only models one common delay per table. It measures associations
and can still give the wrong move credit.

## Results on the other agent experiments

Each column uses the same 20 fresh seeds (321–340). Percentages are
correct decisions late in training, including exploration. Higher is
better. These are the [sampled behavior checks](WEIGHT-DECAY.md),
separate from the project's [original policy probes](AGENT-RESULTS.md).

| Task | Original | Fast decay | Immediate | Strongest delay | Fixed after exploration |
|---|---:|---:|---:|---:|---:|
| T1 delayed feedback | 84.6% | 86.2% | 70.3% | 98.7% | 98.7% |
| T2 maze, first choice | 99.9% | 99.9% | 50.4% | 99.1% | 99.1% |
| T3 health | 100% | 100% | 99.1% | 0.8% | 99.1% |
| T3 ammo | 100% | 100% | 99.3% | 0.9% | 99.3% |
| T5 reduce uncertainty | 97.0% | 93.4% | 98.9% | 98.9% | 98.9% |
| T6 attention | 54.5% | 54.4% | 54.2% | 54.2% | 54.1% |
| T6b attention | 55.1% | 55.1% | 54.8% | 54.8% | 53.9% |
| T7 teacher feedback | 99.9% | 99.9% | 99.1% | 99.1% | 99.1% |
| T8 remembered cue | 99.9% | 99.9% | 99.3% | 99.3% | 99.3% |

On T1 the estimated improvement over the original was 14.0 percentage
points (paired 95% interval 7.1 to 21.2). T5 actual uncertainty was
already close to zero, 0.00030 for the original and 0.00011 after
calibration. On both attention tasks the calibrated learner got **no
active input** about 68% of the time. Changing how it learns from a
cue did little when the cue was missing. Continued exploration costs
roughly one point on several tasks the original already solved.

### T4 changes the winning move

Mean mistakes over 1,200 decisions after the switch. Lower is better.

| Earlier practice | Original | Fast decay | Immediate | Strongest delay | Fixed after exploration |
|---|---:|---:|---:|---:|---:|
| 400 | 456.5 | 244.5 | 75.2 | 35.0 | 114.3 |
| 4,000 | 1,199.3 | 408.5 | 109.1 | 33.8 | 118.5 |

Before the long-practice switch the calibrated agent was 98.8% correct.
It made 290 fewer mistakes than fast decay (paired interval 277–302)
and finished at 99.3% correct. The strongest-delay variant recovers
even faster here but almost always chooses the wrong supply in T3.
Immediate scoring alone also recovers quickly. The comparison changes
the learning rule, memory and exploration together. It cannot attribute
the recovery gain to delay calibration alone.

### When priorities compete

In a separate T3 check, each agent tried 128 random moves and recorded
whether health and ammo individually rose above the starting level of
20. We then changed the supplied weights from (10, 0.1) to (0.1, 10)
and back. All 20 frozen agents chose health, ammo, health. This simple
world has deterministic outcomes. The experiment supplies the goals.

The harder benchmark changes which moves are reliable in each context.
The table shows mean reward per episode (higher is better) and time
with any need below 10% (lower is better), across 20 players.

| Method | Reward before | Reward after | Critical time after |
|---|---:|---:|---:|
| Original | 0.3082 | 0.2395 | 1.349% |
| Fast decay | 0.3082 | 0.2944 | 0.126% |
| Fixed after exploration | 0.3035 | 0.3031 | 0.070% |
| Separate outcome tables | 0.3157 | 0.3026 | 0.278% |
| Existing Bayesian arbiter | 0.3011 | 0.2997 | 0.269% |

The calibrated single table used the same 90 inputs and reward as the
original. It gained 0.0088 over fast decay after the change (paired
interval 0.0053 to 0.0123). The separate tables got more specific
feedback and a supplied urgency rule. Each used only the context to
predict whether a particular level increased on that step. The agent
weighted these three predictions by each shortfall from full, used 2%
exploration during training, and required four observations per move
with a memory of 32. The estimated difference from the Bayesian arbiter
was +0.0028 (interval −0.0142 to +0.0162). No clear winner there.

## Doom transfer

The generic event learner reproduced all 18 observation counts and
recovery rates from the [320 recorded health games](../demos/doom/FUTURES.md)
to within rounding error. It picked the same three steering moves.
This checks the implementation on old data. The combat tests below
use new games.

A combat cue is the enemy sector supplied by the adapter, or the most
salient tile's column in the tile-only version. There are six turn and
fire combinations. Count a hit or kill as a positive event. After a
terminal move we pad the event window with seven zeros so a final hit
counts. The timing model only uses observed delays. Leave the frozen
player in charge for unseen or flat cues, or when any action for a cue
lacks the required samples. All evaluation runs disable teacher help
and bonuses. Verify matching play up to the first changed move.

**Individual players struggled.** Each had 12 training games, then
10 fresh starts for each of ten players. The table reports games
reaching the scenario score target, zero for Basic and two for defense.

| Scenario | Original /100 | Eight-step skill /100 | Games with a changed move |
|---|---:|---:|---:|
| Basic | 57 | 48 | 74 |
| Defense | 70 | 31 | 100 |
| Pixel tiles | 42 | 21 | 99 |
| Random projection | 24 | 17 | 65 |
| Convolution | 32 | 32 | 0 |
| No pooling | 42 | 42 | 0 |

The last two encoders produced no usable direction in training. We
continued with the other four. Pool the training evidence from players
341–350, then test with independently trained players 351–360. Use either
the eight-step event statistic or the timing estimator calibrated on
the whole pool (ordinary play, minimum four per action, two zero prior
samples, no memory cap). Both receive the same hit or kill signal.
All four timing fits selected one decision of delay.

| Fresh starts | Original /100 | Pooled event /100 | Pooled timing /100 |
|---|---:|---:|---:|
| Basic | 53 | 75 | 71 |
| Defense | 80 | 100 | 100 |
| Pixel tiles | 44 | 47 | 47 |
| Random projection | 46 | 0 | 44 |

The random projection supplied only a center cue. The event rule
learned to stand still without firing, a failure that took the mean
score from −170 to −300. Timing mostly avoided that loss. These
results give no evidence of reliable aiming from pixels alone.

## Combat confirmation plan

Pooling 120 games improved Basic and Defend the Center on new players.
Test whether those results depend on the particular recordings, and
whether the agent actually uses direction. Fit three new, independent
pools per scenario (players 361–370, 371–380, 381–390). For each fit,
evaluate 10 fresh players (391–400, 401–410, 411–420 respectively)
on 10 starts each. Compare the frozen player, the pooled eight-step
event rule, the pooled timing rule and a control for the timing rule.
When given a direction the control draws a random sector uniformly
and plays that sector's learned move. When no direction is available
it leaves the player alone. It uses a separate random stream. Compare
mean raw scores per pool and report all fits, including failures.

### Results with independent training sets

Each row covers 100 new starts. Every cell gives the **mean raw score**
followed by the **number of games reaching the scenario target** in
parentheses. Higher is better on both measures.

| Scenario and training players | Original | Pooled event | Pooled timing | Timing with scrambled directions |
|---|---:|---:|---:|---:|
| Basic 361–370 | −1.73 (71) | 3.55 (77) | 55.56 (95) | −101.58 (50) |
| Basic 371–380 | −7.53 (72) | 58.52 (98) | 2.57 (74) | −186.76 (42) |
| Basic 381–390 | −54.04 (68) | 31.51 (80) | 31.51 (80) | −136.34 (50) |
| Defense 361–370 | 2.63 (73) | 6.98 (100) | 6.98 (100) | 1.14 (37) |
| Defense 371–380 | 2.83 (73) | 6.83 (94) | 6.83 (94) | 0.88 (30) |
| Defense 381–390 | 2.99 (86) | 6.86 (95) | 6.86 (95) | 1.07 (36) |

The clearest result is defense. All three fits learned the same rule
under both methods. Turn toward the enemy while firing and fire straight
when centered. Scrambling leaves firing in place and removes reliable
direction. The timing model reached the target 289/300 times with
direction, 103/300 with scrambling and 232/300 with the original
player. In Basic those counts were 249, 142 and 211. In Basic the
models disagree about what to do in the center. There is no consistent
advantage to timing over pooling alone in combat. The comparison also
gives pooled players access to more training games. The intervals in
the combat data resample players within a fit. There are only three
independent confirmation fits per scenario.

## Using the shared learner

The [implementation](../src/holon/agent/skill.clj) has no Doom or
benchmark dependencies. Give it integer cue IDs, an action index and a
number after every step. The action can represent a combination, such
as a turn and a trigger press. Use one table per outcome. Choose the
best action or keep your current controller when `recommend` returns
`nil`. Use `arbitrate` for several outcomes with compatible scales.

```clojure
(require '[holon.agent.skill :as skill])

(def health (skill/make-skill 3 2 {:mode :event :horizon 1}))
(def ammo (skill/make-skill 3 2 {:mode :event :horizon 1}))

;; One cue, two observed actions, separate measurements.
(skill/observe! health [0] 0 1)
(skill/observe! ammo   [0] 0 0)
(skill/observe! health [0] 1 0)
(skill/observe! ammo   [0] 1 1)
(skill/arbitrate [[health 10.0] [ammo 0.1]] [0] 0.0) ; [1.0 0.0]
(skill/arbitrate [[health 0.1] [ammo 10.0]] [0] 0.0) ; [0.0 1.0]
```

Use `:mode :lags` for signed feedback. After exploratory moves, keep
the result of `(skill/calibrate model)` for subsequent calls. It shares
the training data with the original model. Use zero for silence and
an empty cue list when nothing is visible. End each episode with
`skill/end-episode!` to discard incomplete windows. A model mutates
during training and should have one owner. Storage grows with cue
count × action count × number of tracked delays.

## Reproduction and data

The checked-in results use the agent and Doom defaults at commit
`6ca3c0a`. Use that revision to reproduce the original comparison.
Later changes on main to attention and learning rates can change the
baseline and the trajectories used to train each skill.

Use Jolt 0.8.35 on PATH and Python 3. The full run also uses the
[Doom setup](../demos/doom/README.md) and ViZDoom 1.3.3. Run from
the repository root. Each agent comparison gets an isolated Jolt
process because the test harness temporarily replaces policy functions.

```sh
python3 bench/scripts/agent-skills.py target/skills target/skills-report --no-doom
python3 bench/scripts/agent-skills.py target/skills target/skills-report --jobs 4
jolt -M:test
jolt -M:bench-test
(cd demos/doom && DOOM_PYTHON="$PWD/.venv/bin/python" jolt -M:test)
```

The second command includes the first study. To verify the earlier
health results as well, add `--health target/futures` to the full run
after generating the [training recordings](../demos/doom/FUTURES.md).
Add `--reuse` to rebuild reports from existing JSON files. The runner
checks expected tasks, players, rates, score targets and assistance.
Combat starts use 12000, 18000 or 27000 plus player seed and 1000003
times the zero-based game index for individual, transfer and confirmation
evaluations respectively.

- [Per-player scores](../bench/results/agent-skills/seeds.csv),
  [means](../bench/results/agent-skills/summary.csv) and
  [paired differences](../bench/results/agent-skills/effects.csv).
  Differences are method minus reference. A negative difference in
  mistakes or critical time favors the method.
- [Frozen goal changes](../bench/results/agent-skills/switches.csv)
  and [health replay](../bench/results/agent-skills/health.csv).
- [Combat outcomes](../bench/results/agent-skills/combat.csv),
  [fitted moves](../bench/results/agent-skills/combat-policies.csv)
  and [paired games](../bench/results/agent-skills/combat-games.csv).
  A game appears once per comparison with its matched original.
  Move IDs 0–5 pair left, still and right with fire off then on.

## Original non-Doom comparison protocol

Run the [decay study](WEIGHT-DECAY.md) sampled behavior protocol, unchanged
budgets, on new player seeds 301–320. Use the same initial contexts and
random draws for each method. Compare the existing policy, fast adaptive
decay and three standalone skill policies. All skills explore uniformly
2% of the time during training. They fall back to uniform choices until
each action has four examples for a cue. All active input bits are cues.
No learner gets the correct move, switch time or task ID.

* Event estimates how often any positive feedback occurred within eight
  decisions starting with the current one. It uses all complete windows.
  This transfers the Doom recovery statistic directly.
* Now estimates immediate signed outcomes. It maintains a running mean
  per cue and action, then uses a 1/32 update after 32 examples. Two
  zero-valued prior observations moderate sparse estimates.
* Lags uses the same signed estimator separately for delays 0 through 7.
  It averages eligible cue tables at each delay and selects the delay
  with the largest difference between best and worst predicted actions.
  Ties favor earlier delays.

For the loop tasks use the existing intrinsic goal reward plus external
reward and feedback. The standalone tasks use the existing reward or
teacher update, with zero during silence. Clear unfinished windows
between maze trials and priority episodes. The base policy continues
to use its own normal learning rule. Each skill replaces the usual
action selection and learning rule for the duration of the run.

Compare stable accuracy in the final fifth of the usual training budget
and the equally long window ending at three times that budget. Check
actual uncertainty in T5. On T4 compare total errors across the 1,200
choices after a reversal following 400 or 4,000 steps. For competing
priorities train for 100 episodes before the change and 20 after. Use
250 fresh greedy episodes at each point and report return and time
with any need critically low. Use paired exploratory 95% bootstrap
intervals over players, 10,000 draws with seed 20261219.

### What failed in the first 20 runs

The direct eight-step event transfer got just 14.0% on health and
14.9% on ammo. It got 50.3% on the maze because a four-step trial
ends before even one complete eight-step window. On the long reversal
it did well, with 66 mistakes on average. Its competing-priorities
score after the change was −0.228, compared with +0.261 for the
original. Switching to signed outcomes at several delays rescued the
maze (99.2%) but still failed health (0.9%) and ammo (1.1%).

## Follow-up after the first 20 players

Choosing the strongest delay throughout play often gives the wrong
move credit in T3. Try learning the timing during 128 uniform exploratory
choices, before the policy starts favoring particular moves. At each
delay, sum across cues the squared difference between highest and lowest
action estimates times the count for the least-sampled action. Ignore
cues with fewer than four examples for any move. Fix the earliest delay
scoring at least half the largest sum. With no evidence use delay zero.
Continue updating action estimates. The 128 moves count toward the
same budget. On fresh seeds 321–340 compare this variant with Now, Lags,
the original actor and fast adaptive decay. No task-specific delay hints.
