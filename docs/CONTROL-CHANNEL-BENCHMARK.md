# Option-conditioned control channel benchmark (`holon-qdz.3`, Stage 2)

Perception/control separation and planning benchmark, deterministic over ten
fixed seeds with paired-seed bootstrap (`holon.bench.spatial-eval/paired-ci`,
10,000 resamples, seed 20261217). Run:

```sh
jolt -A:bench -m holon.bench.control
```

The runner writes canonical `bench/results/control/summary.edn`; tests in
`bench/test/holon/bench/control_test.clj` verify determinism, scenario
properties, ablation ordering and bootstrap contrasts.

## Mechanisms

- **Separate channels (`holon.agent.inference-control`):**
  `perceptual-prior` builds empirical child probabilities `G_l(c|p)` from
  parent partition membership and child empirical counts. `subgoal-seed`
  produces control goal potential `V0`: stay uses `G_l(c|p)`, reach p->p'
  blends `target-weight*G_l(c|p') + portal-weight*P_portal(c|p,p')`.
  `diffuse-subgoal` reuses
  `holon.agent.graph/diffuse-potential` for bounded Bellman-max backward
  diffusion over empirical transition rows. G is invariant to control options
  and weights; V0 never enters the perceptual coupling matrix.
- **Control precision:** `control-precision` computes
  `Pi_ctrl = Pi*(1-u_plan)*g_safe`; `g_safe` combines the existing canonical
  top-down safety gate (floor-proximity, urgency, surprise, drive with optional
  reach escape floor) with shock attenuation and a negative recovery-velocity
  penalty. Hard floor/urgency/surprise vetoes zero precision for stay and
  reach alike, while the reach escape floor preserves escape reach under high
  drive when hard gates are clear.
- **Soft q and option rollout:** `hierarchy_option_planning/option-rollout`
  accepts optional `:inferred-belief` (a map from level basin to mass) and
  weights expected option scores across inferred basins; one-hot belief is
  bit-compatible with legacy rollout, and `efe/rollout` accepts soft
  `:state-belief` with `:state-prior`/`:state-prior-precision` from
  `efe-goal-opts` plus anti-dwell/sojourn options.
- **Unified policy posterior (`holon.agent.inference-policy`):** one
  `decision_fusion` log-linear step combines habitual warmup prior, EFE,
  arbiter raw precision relative to `prior-var` (Thompson `:scores` preferred,
  never mean-normalized), spread-scaled skill scores and counterfactual
  temporal-memory scores (`score-action-sdrs`, pred-denominator). Confident
  posteriors distill into habitual weights; `tm-close` sends the chosen action
  SDR and apical prediction to `tm/depolarize-step`.

## Recorded results (`bench/results/control/summary.edn`)

Each trial scores `(max-steps - steps)/max-steps` on success, else 0. New
inference always succeeds; placebos isolate goal projection (`shuffled-G`,
wrong target potential), control precision (`clamped-Pi`, Pi=0), legacy EFE
(horizon 2, one-hot belief), current-hierarchy-style EFE (horizon 2 with
sojourn/duration defaults) and deterministic random exploration. Anti-dwell
options are supplied with zero drive in these goal-gradient scenarios; the
integration tests cover non-zero anti-dwell/sojourn terms.

| Scenario | Arm | Mean score | Success | Mean steps |
|---|---|---:|---:|---:|
| sticky-trap (target 6, sticky state 2) | new inference | 0.8375 | 1.0 | 6.5 |
| | legacy / current hierarchy / shuffled-G / clamped-Pi | 0.0000 | 0.0 | 40.0 |
| | random exploration | 0.4775 | 1.0 | 20.9 |
| wide-navigation (diameter 9 > horizon 2) | new inference | 0.7750 | 1.0 | 9.0 |
| | legacy / current hierarchy / shuffled-G / clamped-Pi | 0.0000 | 0.0 | 40.0 |
| | random exploration | 0.5375 | 1.0 | 18.5 |
| delayed-cue (targets 3/4) | new inference | 0.8833 | 1.0 | 3.5 |
| | legacy / current hierarchy / shuffled-G / clamped-Pi | 0.0000 | 0.0 | 30.0 |
| | random exploration | 0.7233 | 1.0 | 8.3 |

Paired-seed bootstrap (new inference minus comparator) 95% CI lower bounds
are positive in every scenario: sticky-trap +0.8375 [0.830, 0.845] vs
legacy/current/shuffled/clamped and +0.360 [0.298, 0.430] vs random;
wide-navigation +0.775 [0.775, 0.775] and +0.2375 [0.230, 0.245];
delayed-cue +0.8833 [0.873, 0.893] and +0.160 [0.150, 0.167].
