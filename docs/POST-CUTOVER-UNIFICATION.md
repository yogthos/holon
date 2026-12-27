# Post-cutover unification and loop-retirement evaluation (`holon-qdz.10`)

Status: **evaluated, with unified posterior distillation target and explicit
retention decisions**. The single runtime path from Stage 5b is unchanged;
no default behavior or accepted artifact changed.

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
`24d38279b9c457437f0c0f97cf6048c85b54e8d3b4b0ff96caa1ed3a4df80011`;
latency fields host-specific). Protocol: held-out seeds `[31 32 33 34 35]`,
two episodes per seed, deterministic offline pure-Jolt scenarios `:basic`,
`:health_gathering`, `:defend_the_center`, `:wide_multiroom` and
`:multi_room_sparse` (offline stand-ins, not ViZDoom). Paired-seed bootstrap
95% intervals (10,000 resamples, seed 20261217) compare `:hierarchical` minus
each retirement/ablation arm; all capacity-cap checks are true and latency is
within budget.

Arms: `:hierarchical`, `:frozen-hierarchical`, `:random-exploration`,
`:no-habit-prior` (`:log-habitual-weight 0.0` + zero warmup), `:no-arbiter`
(`:log-arbiter-precision 0.0`), `:no-skill-influence`
(`:log-skill-weight 0.0`), `:no-skill-loop` (`{:skill nil}` removing the skill
loop), and `:posterior-distill` (`:habitual-distill-rate 0.5` with the
posterior target above).

## Results (hierarchical minus arm; positive means the full path wins)

| Arm | Aggregate mean [95% CI] | Per-scenario drivers | Decision |
|---|---:|---|---|
| `:no-habit-prior` | +0.611 [+0.543, +0.680] | health +2.550, wide +0.356, defend +0.101 | Retain habitual prior/TD loop; removing it is clearly worse. |
| `:no-arbiter` | +0.095 [+0.089, +0.101] | health +0.510, wide +0.012, basic -0.048 | Retain arbiter proposal; full path wins aggregate. |
| `:no-skill-influence` | +0.163 [+0.122, +0.203] | wide +0.814 | Retain skill proposal; removing its influence loses on wide. |
| `:no-skill-loop` | +0.163 [+0.122, +0.203] | wide +0.814 (identical to zero influence) | Retain skill loop; removing the whole loop gives no extra gain over zeroing influence. |
| `:posterior-distill` | +0.0064 [+0.0048, +0.0080] | wide +0.032, defend ~0, others 0 | Keep posterior distillation opt-in; TD habitual remains slightly better on this cohort, so it is not promoted to default. |
| `:frozen-hierarchical` | 0.000 [0.000, 0.000] | tie on all short-horizon scenarios | Frozen control ties on these short tasks; learning remains enabled by default per single-path contract. |
| `:random-exploration` | +0.335 [+0.119, +0.550] | health +0.510, wide +0.670, basic +0.304 | Full path beats random control. |

The `:no-skill-influence`/`:no-skill-loop` equality confirms the skill
influence gate is exact; keeping the loop is justified because it carries
short-term episodic outcome tables and telemetry independent of the inference
emission/action-model factors.

## Retained competing streams (explicit justification)

- **Habitual TD + policy prior:** both retained; the posterior-distilled policy
  path is unified via `inference-policy/distill-target` and remains opt-in.
  TD did not lose to posterior distillation in the ablation, and the habit
  prior is the strongest single driver in every benchmark cohort.
- **Arbiter:** retained as the calibrated Bayesian payoff/precision proposal;
  removing it reduces reward on health/wide and aggregate.
- **Skill:** retained as short-term event/lags action-outcome tables feeding
  the unified posterior; removing its influence or loop loses on wide.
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
- Benchmark tests cover deterministic retirement ablations and the canonical
  recorded artifact (`retirement-ablation-test`).
- C0 and accepted Stage 4/5a artifacts are unchanged; clean-archive
  verification is recorded in `docs/QUALITY-BASELINE-REVIEW.md`.
