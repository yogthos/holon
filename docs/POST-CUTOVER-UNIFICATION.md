# Post-cutover unification and loop-retirement evaluation (`holon-qdz.10`)

Status: **evaluated, with unified posterior distillation target; no loop is
retired**. The single runtime path from Stage 5b and its defaults are unchanged.
The ablation was run again after the loops were found missing in it, and the
results of the first run are withdrawn.

## Changes

- `holon.agent.inference-policy/distill-target` is now a public shared helper
  that derives `:action-probs`/`:probs`, margin and fallback uncertainty from
  the unified policy posterior selection (not just a standalone EFE map).
- Quiet consolidation builds its target from each realized `ctx :selection`
  (the log-linear posterior over EFE, habitual, arbiter, skill and extra/TM
  proposals), if what it chose is what was done. Per-tick `standard-learn`
  advances only the habitual step; ex-post distillation uses
  `consolidation/distill-trajectory` after outcome checks.
  `inference-policy/policy-step` retains the shared offline target helper.
  Distillation remains gated by `:habitual-distill-rate` and the
  `:habitual-distill-min-*` / `:habitual-distill-max-*` thresholds.

## Empirical retirement protocol

Runner:

```sh
jolt -A:bench -m holon.bench.retirement-ablation
```

Canonical artifact:
`bench/results/retirement-ablation/summary.edn` (SHA-256
`014202329dd753357a19bd407c6437a26b76c0720d210890e8f7a0406a45c1cd`;
latency fields host-specific). Protocol: held-out seeds `[31 32 33 34 35]`,
twenty episodes per seed, deterministic offline pure-Jolt scenarios `:basic`,
`:health_gathering`, `:defend_the_center`, `:wide_multiroom` and
`:multi_room_sparse` (offline stand-ins, not ViZDoom). Paired-seed bootstrap
95% intervals (10,000 resamples, seed 20261217) compare `:hierarchical` minus
each retirement/ablation arm; all capacity-cap checks are true and latency is
within budget.

The base `:hierarchical` has the TD habit, an arbiter, a skill and the quiet
consolidation. A runtime has the last three only if its config asks for them.
With its default gates the consolidation distilled none of the 1039 choices that
it looked at in the base.

Arms: `:frozen-hierarchical` (learns nothing), `:random-exploration`,
`:no-habit-prior` (`:log-habitual-weight 0.0` + zero warmup), `:no-arbiter` and
`:no-skill-loop` (the loop is not set up), `:no-skill-influence`
(`:log-skill-weight 0.0`, the skill still learns), and `:posterior-distill`
(`:habitual-distill-rate 0.5` with open gates, so that the habit learns choices
beside rewards). `each-arm-changes-what-runs` counts which loops learn and which
have a say in each arm, and fails if an arm runs what the base runs.

The first run was recorded with other scenarios and a runtime that distilled at
every step. The scenarios were then rebuilt without arbiter and skill, and
distillation moved into the quiet consolidation, which they did not have. When
this was noticed, `:no-arbiter`, `:no-skill-influence` and `:posterior-distill`
ran the same as the base, and `:no-skill-loop` did not start. The first run also
had two episodes per seed. In so short a run the skill has a say in 8 of 132
decisions, in twenty episodes in 196 of 1259.

It was recorded again after shocks were found to be handled twice, at the step
and once more with the next one. The base then threw away steps that had nothing
to do with the shock: it looked at 813 choices. In `:wide_multiroom` that cost it
reward with two of the five seeds, 0.630 instead of 0.913. The arms without an
arbiter, with distillation or without learning did not lose as much, so they
seemed to be better.

## Results (hierarchical minus arm; positive means the full path wins)

| Arm | Aggregate mean [95% CI] | `:wide_multiroom` | `:multi_room_sparse` |
|---|---:|---:|---:|
| `:no-habit-prior` | +0.023 [+0.013, +0.034] | +0.113 [+0.064, +0.162] | +0.004 [+0.000, +0.008] |
| `:no-arbiter` | -0.002 [-0.005, -0.000] | -0.007 [-0.012, -0.001] | 0 |
| `:no-skill-influence` | +0.006 [+0.000, +0.012] | +0.030 [+0.000, +0.061] | 0 |
| `:no-skill-loop` | +0.006 [+0.000, +0.012] | +0.030 [+0.000, +0.061] | 0 |
| `:posterior-distill` | +0.000 [+0.000, +0.001] | +0.002 [+0.000, +0.004] | 0 |
| `:frozen-hierarchical` | -0.001 [-0.003, -0.000] | -0.007 [-0.014, -0.001] | 0 |
| `:random-exploration` | +0.504 [+0.467, +0.531] | +1.049 [+1.025, +1.074] | +0.717 [+0.674, +0.761] |

In all scenarios but `:wide_multiroom` every arm but `:random-exploration`
reaches the goal in each episode, and with no seed is it more than 0.02 from the
base. The planner solves them with the model it starts with, so they tell next to
nothing about the loops.

In `:wide_multiroom` the seeds 32 and 34 tell the arms apart most. With them the
base gets 0.913, 0.928 without the arbiter, 0.908 if it distills, 0.727 without
the habit prior and 0.837 without the skill. An agent that learns nothing gets
0.930. With the other three seeds the base gets 0.929, 0.865 without the habit
prior, and between 0.929 and 0.930 in the other arms.

What this does not show:

- The five seeds are not five independent runs. In `:wide_multiroom` the seeds
  31, 33 and 35 give the same reward, and so do 32 and 34. Nearly all that is
  said of the loops here comes from these two runs, and the intervals are
  narrower than that warrants.
- Each contrast is measured beside the other loops. What the habit or the skill
  is worth without the arbiter, and how the planner does without all three, was
  not measured.
- No arm has a habit that learns from distilled choices alone. Whether they
  teach as well as rewards was not measured.
- There is no arm without curiosity or without credit composition, and no
  scenario sets them up.

## Retained competing streams

- **Habitual TD + policy prior:** both retained. The habit keeps what it learned
  from rewards and from distilled choices apart. With both it did as well as with
  rewards alone. The reward side stays as long as distilled choices alone are not
  shown to teach as well. Distillation remains opt-in. Without the habit prior
  the agent gets less reward in both of the runs that count.
- **Arbiter:** retained until it is decided on, not for its results: it made no
  difference or cost a little reward.
- **Skill:** retained as short-term event/lags action-outcome tables feeding the
  unified posterior. It helped a little in one of the two runs. Leaving it out
  does the same as giving it no weight.
- **Curiosity:** retained. The unified inference engine now owns state
  emission novelty, `:novelty-mass`, and precision/attention maps, while
  curiosity remains a distinct decayed/progress-gated exploration reward that
  feeds credit. It is no input of EFE: the runtime plans without a bonus, and
  what makes it explore there is parameter novelty and information gain.
  A Doom-scale retirement protocol is required before removing it.
- **Credit composition:** retained as the single scalar reward-composition
  channel over env reward, feedback, drive reduction, curiosity and
  prediction error feeding habitual/arbiter/attention learning. Replacing it
  would change all learner defaults and requires a larger reviewed protocol;
  it is a distinct shared credit layer, not a duplicate world model.
- **TM/scope/lattice factors:** retained as feature/state/prediction
  substrates; TM motor counterfactual scoring is already an opt-in proposal
  slot (`:tm-motor-proposal?`) through the unified posterior, and exact
  conjugate filters/semi-Markov factors remain the strongest calibrated
  components. No duplicate model-free world model was found superseded by
  inference without empirical loss.

## Verification

- Unit tests cover the shared `distill-target` (probabilities/margin/
  uncertainty fallbacks) and runtime distillation against the unified policy
  selection (`inference-policy-test`, `architecture-n4o-s2-test`).
- Benchmark tests cover deterministic retirement ablations, what runs in each
  arm and the canonical recorded artifact (`retirement-ablation-test`).
- C0 and accepted Stage 4/5a artifacts are unchanged; clean-archive
  verification is recorded in `docs/QUALITY-BASELINE-REVIEW.md`.
