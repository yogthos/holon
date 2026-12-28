# Inference-mode ablation matrix and promotion gate (`holon-qdz.6`, Stage 5a)

Status: **pre-registered evaluation complete — gate decision `:promote`**
(to Stage 5b single-path cutover only; no runtime defaults changed in
Stage 5a). Pre-registration criteria and protocol are in
[S5A-PREREGISTRATION.md](S5A-PREREGISTRATION.md); canonical artifact is
`bench/results/inference-promotion/summary.edn`.

**Post-cutover note (Stage 5b, `holon-qdz.7`):** the gate passed and Stage 5b
promoted the unified hierarchical active-inference engine to the single runtime
path, removing `:inference-mode`, legacy comparator modes and the Stage 5a
promotion runner. The artifact above is frozen historical evidence guarded by
`holon.bench.inference-promotion-test`; current single-path ablation runs use
`holon.bench.hierarchical-inference`
(`bench/results/hierarchical-inference-single-path/summary.edn`). The legacy
arm descriptions below are retained only as the historical pre-cutover
protocol.

## Protocol (historical pre-cutover)

- Runner (retired in Stage 5b): `jolt -A:bench -m holon.bench.inference-promotion`.
- Held-out seeds `[21 22 23 24 25 26 27 28]`, two episodes/seed; deterministic
  pure-Jolt offline Doom-shaped (`:basic`, `:health_gathering`,
  `:defend_the_center`) and sparse-reward multi-room (`:wide_multiroom`,
  `:multi_room_sparse`) tasks. The external ViZDoom sidecar is not invoked or
  claimed; these are offline task stand-ins with the Doom scenario ids,
  needs and action groups, not simulator results.
- 15 pre-cutover arms: hierarchical, legacy hierarchy (top-down-only path),
  legacy noskill, legacy scope-soft, frozen hierarchical, random exploration,
  and
  nested ablations fixed-G (`:ablate {:learn-coupling? false}`), fixed-Pi
  (`:ablate {:precision? false}`), top-down-only (`:ablate {:tree-bp? false}`),
  no-emission (`:ablate {:emission? false}`), no-habit-prior
  (`:hinf {:combine {:log-habitual-weight 0.0 :log-habitual-warmup 0.0}}`),
  no-F-growth (`:ablate {:free-energy-growth? false}`), shuffled-coupling
  (`:ablate {:shuffle-coupling? true}`), zero-Pi (`:ablate {:control? false}`),
  no-coupling (`:ablate {:coupling? false}`).
- Metrics: paired-seed bootstrap 95% CIs (10,000 resamples, seed 20261217),
  `holon.sweep` summaries, per-arm latency/state bytes, capacity indicators
  and cap checks, learning diagnostics, per-seed means.

## Gate checks (all passed)

| Check | Result |
|---|---|
| All scenarios non-inferior (CI lower >= -0.05) vs legacy-hierarchy and legacy-noskill | **true** |
| Credible held-out gain (positive CI lower on >=1 scenario or aggregate) | **true** |
| Capacity caps respected; zero hierarchical pressure/saturation | **true** |
| Latency <= 1.5x legacy-hierarchy and <= 25 ms per scenario | **true** |
| Timeout/progress: success-rate not below legacy; steps <= legacy + 2.0 | **true** |
| Decision | **`:promote`** (Stage 5b cutover only; defaults unchanged) |

Mean reward by scenario / arm (selected; full table in artifact):

| Scenario | hierarchical | legacy-hierarchy | legacy-noskill | legacy-scope-soft | random-exploration | no-habit-prior |
|---|---:|---:|---:|---:|---:|---:|
| basic | 0.335 | 0.180 | 0.180 | -0.200 | -0.050 | 0.315 |
| health_gathering | 2.350 | -0.200 | -0.200 | 1.840 | 1.840 | -0.200 |
| defend_the_center | 0.006 | -0.120 | -0.120 | -0.120 | -0.610 | -0.120 |
| wide_multiroom | 0.895 | 0.605 | 0.605 | 0.610 | 0.228 | 0.595 |
| multi_room_sparse | 0.340 | 0.335 | 0.335 | 0.335 | 0.350 | 0.340 |

Paired-seed contrasts (hierarchical minus legacy-hierarchy; legacy-noskill
identical in this matrix):

| Scenario | Mean [95% CI] |
|---|---|
| basic | +0.155 [+0.075, +0.245] |
| health_gathering | +2.550 [+2.550, +2.550] |
| defend_the_center | +0.126 [0.000, +0.316] |
| wide_multiroom | +0.290 [+0.103, +0.478] |
| multi_room_sparse | +0.005 [+0.001, +0.009] |
| aggregate across scenarios | +0.625 [+0.591, +0.654] |

Latency (mean ms/step, host-specific) and capacity: hierarchical 6.25 / 5.38
/ 6.07 / 3.48 / 2.80 ms vs legacy-hierarchy 4.99 / 4.86 / 5.37 / 2.58 / 2.35
ms across basic / health / defend / wide / sparse (ratios 1.11–1.35, all
within the 1.5x and 25 ms gates); state bytes are recorded per arm and all
capacity-cap checks are true with zero pressure/saturation flags.

## Ablation matrix contrasts (hierarchical minus ablation, aggregate)

| Ablation | Mean [95% CI] | Interpretation |
|---|---|---|
| `:fixed-G` | 0.000 [0.000, 0.000] | Learned vs fixed `G_l` tie on these short tasks |
| `:fixed-Pi` | 0.000 [0.000, 0.000] | Fixed vs learned `Pi_l` tie |
| `:top-down-only` | 0.000 [0.000, 0.000] | Exact tree BP vs top-down-only tie for decisions |
| `:no-emission` | 0.000 [0.000, 0.000] | Bernoulli emission vs scope-soft/no-emission tie |
| `:no-habit-prior` | +0.599 [+0.540, +0.664] | Unified log-linear policy/habit prior contributes the credible gain |
| `:no-F-growth` | 0.000 [0.000, 0.000] | F-driven growth routing active; no level-2 spawn difference in short episodes |
| `:shuffled-coupling` | 0.000 [0.000, 0.000] | Shuffled-coupling placebo ties on these tasks |
| `:zero-Pi` | -0.002 [-0.004, -0.0005] | Zero control-precision placebo slightly worse (wide/sparse) |
| `:no-coupling` | 0.000 [0.000, 0.000] | Uniform-coupling ablation tie |

Per-scenario ablation contrasts and intervals are recorded in the artifact
(`:gate :ablation-contrasts`) along with aggregate ablation
`:gate :aggregate-ablation-contrasts`.

## Implementation verification and limitations

- Exact tree BP is verified against brute-force enumeration over multi-level
  chains (`inference-test`), F_reg precision gradients/signs and backtracking
  monotone checks (`inference-test`), sparse Bernoulli emission likelihoods
  and novelty (`emission-test`), Gamma-Poisson sojourn hazards and Dirichlet
  exit rows (`inference-perception-test`), separated `G_l`/`V0`/bounded
  Bellman diffusion/Pi-control (`inference-control-test`), unified log-linear
  policy posterior/habitual distillation (`inference-policy-test`), online
  learning/shock transfer (`inference-learning-test`), and hierarchical
  runtime wiring, caps, EDN snapshots, telemetry and the ablation switches
  (`hierarchical-inference-test`; Stage 5b updated these tests to the
  single-path log-linear runtime).
- Ablations tie the full hierarchical arm on these short offline tasks
  because the action decisions are dominated by the shared log-linear policy
  posterior and pretrained action model; the habit-prior ablation is the
  measurable driver. This is reported honestly rather than hidden. The
  F-growth routing switch is verified directly by the residual-window test
  (tree free energy populates the hierarchy spawn window only when enabled),
  while the benchmark scenarios are short enough that level-2 spawning does
  not occur under the common `max-levels 2` task config.
- The chances in these scenarios came from a generator that hardly moved from
  one step to the next. So with a given seed the passage of
  `:multi_room_sparse` that should stick in one of four tries stuck always or
  never, a wrong shot hurt always or never, and the random control repeated one
  action. The Stage 4 record was made with the same generator. Both are frozen
  as they were. The single-path records are drawn from `holon.rng` since, and
  only those tell how the arms compare with real chances.
- No defaults changed in Stage 5a. The gate authorized Stage 5b
  (`holon-qdz.7`) to perform single-path promotion and legacy-seam removal,
  preserving the documented intentional control/safety/approximation modules;
  that cutover landed the single runtime path and removed the legacy seams
  described in README and `SENSORIMOTOR-ARCHITECTURE.md`.
