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
`eabad17f9f87a78670dd776dd2445eb87709c204cfb2e25bf81df6397695daa7`;
latency fields host-specific). Protocol: held-out seeds `[31 32 33 34 35]`,
twenty episodes per seed, deterministic offline pure-Jolt scenarios `:basic`,
`:health_gathering`, `:defend_the_center`, `:wide_multiroom` and
`:multi_room_sparse` (offline stand-ins, not ViZDoom). Paired-seed bootstrap
95% intervals (10,000 resamples, seed 20261217) compare `:hierarchical` minus
each retirement/ablation arm; all capacity-cap checks are true and latency is
within budget.

The base `:hierarchical` has the TD habit, an arbiter, a skill and the quiet
consolidation. A runtime has the last three only if its config asks for them.
With its default gates the consolidation distilled none of the 609 choices that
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
had two episodes per seed. In so short a run the skill has a say in 2 of 161
decisions, in twenty episodes in 867 of 1984.

## Results (hierarchical minus arm; positive means the full path wins)

| Arm | Aggregate mean [95% CI] | `:wide_multiroom` | `:multi_room_sparse` |
|---|---:|---:|---:|
| `:no-habit-prior` | +0.005 [-0.013, +0.023] | +0.058 [-0.055, +0.172] | -0.035 [-0.058, -0.012] |
| `:no-arbiter` | -0.136 [-0.174, -0.097] | -0.565 [-0.682, -0.448] | -0.113 [-0.189, -0.038] |
| `:no-skill-influence` | +0.025 [+0.020, +0.030] | +0.165 [+0.164, +0.166] | -0.038 [-0.064, -0.013] |
| `:no-skill-loop` | +0.025 [+0.020, +0.030] | +0.165 [+0.164, +0.166] | -0.038 [-0.064, -0.013] |
| `:posterior-distill` | -0.068 [-0.083, -0.053] | -0.225 [-0.226, -0.224] | -0.113 [-0.189, -0.038] |
| `:frozen-hierarchical` | -0.025 [-0.062, +0.012] | -0.012 [-0.122, +0.097] | -0.113 [-0.189, -0.038] |
| `:random-exploration` | +0.376 [+0.142, +0.610] | +0.106 [-0.401, +0.558] | +0.371 [-0.076, +0.817] |

In the other three scenarios every arm but `:random-exploration` gets the same
reward as the base and reaches the goal in each episode. The planner solves them
with the model it starts with, so they tell nothing about the loops.

What this does not show:

- The five seeds are not five independent runs. All arms but
  `:random-exploration` get at most two different rewards from them in each
  scenario, so the intervals are narrower than that warrants.
- Each contrast is measured beside the other loops. What the habit or the skill
  is worth without the arbiter, and how the planner does without all three, was
  not measured.
- No arm has a habit that learns from distilled choices alone. Whether they
  teach as well as rewards was not measured.
- There is no arm without curiosity or without credit composition, and no
  scenario sets them up.

## Retained competing streams

- **Habitual TD + policy prior:** both retained. The habit keeps what it learned
  from rewards and from distilled choices apart. It did better with both than
  with rewards alone; the reward side stays as long as distilled choices alone
  are not shown to teach as well. Distillation remains opt-in.
- **Arbiter:** retained until it is decided on, not for its results: without it
  the agent got more reward in both multi-room scenarios.
- **Skill:** retained as short-term event/lags action-outcome tables feeding the
  unified posterior. It helped in `:wide_multiroom` and harmed in
  `:multi_room_sparse`. Leaving it out does the same as giving it no weight.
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
