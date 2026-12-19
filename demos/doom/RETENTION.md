# Retaining health gathering behavior during training

## Protocol set before the new runs

Use the existing health_gathering task and 10 fresh training seeds 16–25.
Train for 60 rounds. Freeze policy and critic at 0, 3, 12, 30 and 60.
Each checkpoint plays the same ten new starts per seed (1016–1025 as
base seeds with the usual episode offsets). The probes never pay bonuses,
never update weights and never supply experience to training. The zero
checkpoint measures untrained random behavior. Keeping the 12-round
checkpoint is the early stopping baseline. These are new starts on the
same map, with no claims about other games.

1. **Default** reproduces unassisted learning.
2. **Place** pays two internal reward units per new 64-unit cell during
   training, matching the previous location experiment.
3. **Slow** uses place and reduces the policy learning rate tenfold after
   round 12. The critic continues at its original rate.
4. **Decay** uses place and multiplies policy weights by 0.90 after each
   subsequent training round, starting with round 13.
5. **Anchor** uses place and draws the policy weights 10% back toward
   their round-12 values after each subsequent round.

For the first two arms only, repeat the final evaluation with all action
weights multiplied by 0.25 on a copy. This preserves rankings but softens
certainty. A rebound would suggest that overconfidence contributes to the
drop. Include the untrained comparison because softer choices can help
simply by acting more randomly.

On the same fixed sample of observations from the untrained probes, measure
how much probability the highest-probability joint action receives on
average, and how often the same action pair ranks first (omit ties).
Track actual repetition, pickups and map coverage as well as raw game scores.

Primary comparisons are the change in mean held-out score between 12 and
60, and each intervention vs place at 60, paired by training seed. Count
rounds reaching 450, report each seed and paired 95% bootstrap intervals
(10,000 resamples, seed 20261217). These are exploratory comparisons.
If any intervention beats place on mean final score, check the strongest
on ten further new training seeds 26–35 against place, including the same
early stopping check. Keep default behavior unchanged.

## Additional replication of the confidence check

After observing the default agent improve under the quarter-strength
evaluation on seeds 16–25, include the default in the independent check
alongside place. Run these two reference methods on 26–35 regardless of
the training intervention results, with identical measurements. This extra
comparison was decided before any 26–35 results. The training intervention
selection rule above is unchanged.

## How the measurements work

The normal policy samples a turn and a move independently. In a fixed
situation the probability of its most likely action pair is the product of
the largest probabilities from each group. An untrained policy has six
equally likely pairs, giving a maximum of 1/6. The probe samples the
agent's input features every eighth decision in the untrained games.
It checks every subsequent policy on that same sample without taking
actions or changing the model. This separates changes in confidence from
changes in the situations encountered by different players.

The most common preferred pair can remain constant while its probability
rises. A player that prefers forward motion 51% of the time still tries
alternatives often. One at 99.9% almost never does. A separate replay uses a
copy of the final policy with its weights divided by four. Every action keeps
its original rank for a given input, but the top choice has less influence.
This is equivalent to raising the sampling temperature from 1 to 4.
The critic and training history stay fixed. The replay still samples actions,
so it can visit different states. A benefit indicates that excessive
certainty contributes to the failure. It cannot prove which skills were
retained or whether the agent learned to navigate using visual cues.

For the training interventions, only the policy weights or its learning
rate change. Continuously pulling weights toward zero (decay) is different
from shrinking them once at evaluation. Anchoring pulls weights toward the
round-12 snapshot, whether it was a good or bad policy. No method gets to
choose a checkpoint after inspecting test scores.

## Files and conventions

- `summary.csv` pools frozen episodes. Checkpoint 0 is untrained and
  `soft60` is the extra final replay. Each row uses 100 rounds. Mean
  confidence and the share of the most frequent first choice are computed
  per training seed before averaging. Tied action rankings have no unique
  preferred pair. The extra replay does not collect a second feature sample.
- `seeds.csv` records the same measurements per trained model, including
  sample counts. `effects.csv` uses the score at the indicated checkpoint
  minus the reference. Wins count strictly positive differences out of ten.
  Percentile intervals resample whole pairs of training seeds. They are
  descriptive, with no correction for multiple comparisons.
- `episodes.csv` holds every training and evaluation episode. Scores use
  raw simulator rewards. The 450-point target corresponds to surviving
  long enough to collect health packs. See [the exploration protocol](EXPLORATION.md)
  for timing and behavior fields. Parallel timings include contention.
- The held-out rounds test new starts on the same map. Each probe starts
  from copied weights, verifies those weights after evaluation, and retains
  normal episode-local sensory memory. No probe supplies training examples.
  All arms use the same seeds. The analysis checks that round-zero probes
  match and that all place variants are identical through round 12.

## Reproduce the study

Set up Jolt and ViZDoom as described in the [demo README](README.md).
Run these commands from the repository root with Python 3.11 or later.
The Python driver uses only the standard library. It runs headlessly and
checks each trial before reusing its JSON file. Use a new trial directory
to rerun after a code or environment change.

```sh
python3 demos/doom/retention.py target/retention target/retention-report --jobs 4
python3 demos/doom/retention.py target/retention target/retention-report/followup --jobs 4 --confirm decay
```

The first command selects a method using seeds 16–25. The second tests
the selected method from the [recorded run](results/retention/README.md)
on seeds 26–35. To repeat the selection procedure from scratch, use the
method printed by the first command, or `--confirm references` if none
beats place. Reduce `--jobs` to limit concurrent simulator processes.
For just one trial, run `jolt -m doom.retention decay 16 ../../target/retention/decay-16.json`
from `demos/doom`. This overwrites that single trial file.

## Additional experiment on keeping a good checkpoint

After seeing the losses from round 30 to 60 in the follow-up, test a
separate safeguard on fresh training seeds 36–55. Use the same location
bonus and weight decay. Save copies after 12, 30 and 60 rounds. Score
each copy on ten validation games with base seed 2000 + training seed.
Keep the copy with the highest average, preferring the latest in a tie.
Only after that decision, run the three copies on ten different test
games with base seed 1000 + training seed. No training bonuses, updates
or validation scores enter those games.

The primary comparison is the selected copy's test score against always
using the last one. Also compare with always using round 30, report target
counts, and count improved, tied and worse seeds. Use the same paired
interval method as above. This tests an extra safeguard at deployment.
It cannot prevent a particular training update from making the agent worse.

Run the selection experiment from the repository root.

```sh
python3 demos/doom/retention.py target/retention target/retention-report/selection --jobs 4 --select
```

The selection report records the validation and test scores for each
candidate in `seeds.csv`. The `selected` row of `summary.csv` reuses
the test games of the chosen copy for each run. It adds no games.
In `effects.csv`, the difference is the selected score minus the fixed
checkpoint's score. In `episodes.csv`, the split identifies training,
validation and test games. Model copies live in memory for the experiment.
Only measurements and the chosen round are stored on disk.
