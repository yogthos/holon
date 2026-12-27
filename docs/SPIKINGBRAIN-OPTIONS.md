# SpikingBrain-inspired options and negative results

These engine options are opt-in and default-off. With no option enabled the
accepted C0/v5/v5-post-remediation/tuning-r1/rfn/hierarchy artifacts and
default configs remain byte-identical.

## Options

- **GLA branch normalization and non-negative q/k** (`holon.memory.gla`):
  `:branch-norm true` separates RMS-normalized linear-attention and SWA
  branches with learnable `:norm-gla-g`/`:norm-swa-g` gains; `:qk-activation`
  `:none` (default), `:relu`, or `:sigmoid` applies to linear-attention q/k.
- **Tied write/forget gate** (`holon.memory.gla`): `:gate-mode :tied` uses
  bounded k with `g = 1 - k`, drops `Wg/bg/Wr/br`, and supports
  `:tied-gate-activation :sigmoid`/`:relu`.
- **Learnable SWA sinks** (`holon.memory.gla`): `:swa-sinks 0-4` adds
  always-attendable learnable key/value slots to the sliding-window softmax
  and value accumulation (requires `:swa-window > 0`).
- **Shared + top-1 routing** (`holon.controller`, `holon.model.hybrid`):
  `:routing-mode :shared-top1` keeps one shared/generalist expert active plus
  one top-1 specialist with deterministic ascending-id tie-breaking and
  active/specialist metrics.
- **Scale-preserving upcycling/growth** (`holon.growth`,
  `holon.scope.runtime`, `holon.model.unified`): `:growth-mode
  :scale-preserving` clones the centroids that know the pattern; copies of
  experts are rescaled by `alpha = (S + k/N)^(-1/3)`; default `:fresh` growth is
  unchanged. See `docs/UPCYCLING.md`.
- **Adaptive-threshold sparse encoder** (`holon.encoders.adaptive`): opt-in
  drift-tolerant encoder over `adaptive-threshold` with deterministic rate
  regulation, sparse counts/bit output, reconstruction bounds and diagnostics.
  See `docs/ADAPTIVE-ENCODER.md`.
- **Feature providers** (`holon.features.providers`, hybrid/unified/runtime):
  `:feature-providers` can supply sparse adaptive-encoded continuous features
  or GLA hidden-output features to apical/scope/sensorimotor feature paths.
  See `docs/FEATURE-PROVIDERS.md`.

## Negative results and limitations

- **No CPU/GPU speedup from expanded spikes.** Synchronous CPU/GPU hardware
  does not gain from deeper bit-plane expansion without packed low-bit kernels
  (SpikingBrain A.6/B.2/C); the adaptive encoder is a standalone opt-in path
  and does not change GLA inner loops.
- **Random-noise upcycling fails as a default.** SpikingBrain Section 6 found
  partial random initialization did not improve expert diversity; the growth
  path clones deterministic weights and uses the SpikingBrain scale rule
  instead of random noise symmetry breaking.
- **Linear attention is not exact-recall memory.** Per SpikingBrain Table 12,
  fixed-state linear attention fails exact long-horizon recall; GLA remains
  one compressed-memory expert alongside TM, local SWA, delta memory and the
  explicit scope/lattice hierarchy, never the sole long-horizon memory.
- **Opt-in feature cost.** GLA hidden feature providers call forward inference
  for their token prefix; use them only where the extra compute is acceptable.
