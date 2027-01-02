# Holon

Holon is a sparse predictive lattice of interacting models, written in Jolt. It is an attempt at an alternative to the monolithic Transformer LLM: many small models feed each other, and sparse local learning does most of the work inside them.

The design notes live in [docs/PROPOSAL.md](docs/PROPOSAL.md). The test suite covers everything listed below.

## What is in the repo

### Storage and basics

- `holon.store`: the `ModelStore` protocol, an in-memory store, a deterministic binary file store, and packed little-endian double arrays, following the reference news-model binary store pattern.
- `holon.store.sqlite`: a live SQLite host using `model_parts` and `model_nodes` with WAL and one transaction per write, following newsroom's world-model store.
- `holon.rng`, `holon.sdr`: SplitMix64 PRNG and sparse distributed representations.

### Sequence memory

- `holon.encoders`: scalar encoder (a sliding window of `w` contiguous bits) and date-time encoder (weekday block, time-of-day scalar, weekend flag).
- `holon.columns.spatial-pooler`: proximal feed-forward spatial pooler ported from comportex (topography, global/local k-WTA inhibition, overlapping boosting/duty-cycle homeostasis, proximal permanence learning, growth/punish options, checkpointing). Uses native posting-list overlap and global top-k inhibition kernels; optional `:spatial-pooler` wiring in hybrid/unified projects the base symbol SDR through the learned pooler while default random-SDR paths stay unchanged. One proximal segment per column, no distal learning, and inert `:learn-threshold`/`:perm-stable-inc` compatibility options are validated/documented; for hybrid wiring choose `:activation-level` so `column-count * activation-level` reaches the TM activation threshold (6), e.g. 64 columns at 0.2 or 128 at 0.1 (default 0.02 gives only ~3 active columns at 128). Tests cover the adapted comportex spatial-pooling acceptance suite, determinism, checkpoint save/load and malformed checkpoint validation, inert-option validation, end-to-end SP-wired hybrid sequence learning, and a 1000-column/635-bit bench (~1.3 ms/step here).
- `holon.columns.temporal-memory`, `holon.columns.connections`: `ApicalTiebreakPairMemory` and `ApicalTiebreakSequenceMemory` ported from htmresearch, with cell-death fault injection. Connections are flat primitive arrays with presynaptic posting lists; overlap computation and index scans run as `jolt.native` regions. The hybrid/unified leader can feed an apical context SDR from past tokens or previous scope state (`:apical-input-size`, `:apical-source`; default off) to break basal ambiguity; see [UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md).
- `holon.columns.checkpoint`: save and restore a temporal memory through a `ModelStore` row, continuing bit-exact.
- `holon.readout`: online softmax classifier over sparse inputs (Cui, Ahmad and Hawkins 2016, eqs. 3.6-3.8). Tested on next-symbol prediction from temporal-memory predictions.

The temporal-memory tests port every shared case from `sequence_memory_test_base.py` (B1, B3-B9, B11, H1-H5, H9, H10), the apical-tiebreak pair tests, and benchmark tests for online learning, rule-switch recovery, branching predictions, and cell-death drop and recovery. The 40% cell-death test uses a narrow-margin configuration (30 synapses against threshold 25), so it asserts a sharp drop in next-step prediction hits followed by recovery as the remaining cells relearn; the benchmark-stream test checks a 60% drop and recovery. With the benchmark parameters (sample 40, threshold 15) the 60% kill still leaves a hit fraction around 0.74, so tolerance depends on redundancy margin rather than being a fixed property of the port. Max-synapses-per-segment, zero-permanence synapse destruction and slot reuse, tie-breaking, and kill-cells replacement are covered directly.

### Compressed memory and experts

- `holon.spiking`: SpikingBrain adaptive-threshold spiking, binary/ternary/bidirectional-bitwise/two's-complement spike coding, and event-driven `spike-accumulate` that matches dense linear layers while skipping zero spikes.
- `holon.memory.delta`: gated delta-rule compressed associative memory with constant-size state, local test-time writes, and decay.
- `holon.memory.gla`: a tiny trainable Gated Linear Attention block with causal depthwise convolution (kernel 3), q/k/v/state-gate projections, gated matrix state, selective decay per key and value dimension, SiLU output gate, output RMSNorm and readout. Forward, backward and AdamW (decoupled weight decay on weight matrices only) are hand-written; gradients are checked against finite differences for every parameter. It also has `next-probs`, `score-stream` for whole-passage scoring without chunk resets, and a spiking-coded readout path (`spiking-readout`) checked against dense logits. Opt-in GPU training and resident GPU sessions are documented in [GLA-GPU.md](docs/GLA-GPU.md).
- `holon.experts.blend`: evidence-weighted online pooling of expert distributions in log space, with discount and tempering. Noise experts shrink to zero weight.
- `holon.model.hybrid`: the vertical slice. It wires the temporal-memory plus readout expert, the delta-memory expert, and optionally a pretrained GLA expert through the blend pool. On context-dependent sequences the pool shifts weight to temporal memory and the hybrid beats the delta expert alone. An optional `:controller` restricts the active expert set per token by pool weight, uncertainty and cost; with budget 1 it keeps only the best expert and matches its accuracy. Pool options `:pool-temper`/`:pool-discount` and optional TM apical context (`:apical-input-size`/`:apical-source`) are threaded through `hybrid-opts` and inherited by unified; defaults keep the previous behavior.

### Lattice and evaluation

- `holon.lattice.model`: a lattice of interacting dynamic-GLM nodes with self, parent and neighbour sources, fast and slow histories, online EM with forgetting under Gamma priors (default prior shares use a sparse hierarchical prior: `:mu 0.8`, `:self-same 0.6`, `:parent-same 0.05`, `:neighbor-same 0.03` with matching cross shares, `:prior-weight 0.5`; posterior-predictive learning defaults: no L1 penalty `:alpha-l1 0.0` (opt-in > 0 for Laplace sparsity), total prior normalization `:prior-normalize :total` (opt-in `:kind`), constant-rate dispersion `:disp-update :constant-rate` / `:disp-rate 0.02` with raw-unit floor via `observe! {:unit u}` (opt-in `:adaptive-rate` with `:disp-min`/`:disp-max` clamps); `restructure` and `holon.lattice.store` preserve `:unit`), bottom-up child composition with a learned `kappa` and loss-weighted blending (sparse mode updates active/observed nodes plus descendants with zero observations for absent children, matching dense child sums and `predict-rates`), emergent parent features, projection below criticality, Monte Carlo forecasts through `augur.math` defaulting to the posterior-predictive sampler (`:forecast-mode :posterior-nb`: posterior parameter draws `:param-uncertainty`, persistent volume-faded `:shock`, `:level-noise`, coherent `:bottom-up` kinds, fixed chunk RNG streams, period totals `:samples?` and per-bin `:paths?`), with `:forecast-mode :per-channel` opting into a per-bin sampler and outcome-driven online calibration (per-node/channel quasi-Poisson dispersion, fractional-observation zero-inflated Gamma exceedance calibration, and 10/90 log-residual quantile coverage bounds targeting nominal 80%; integer channels draw negative binomial/dispersion-scaled Poisson, `:coverage? true` and `:calib? true` defaults, calibration reads outcomes and the projected pre-update issued point rate only, never forecast samples), and per-node/channel dispersion-standardized residual CUSUM change detection with a timestamped regime flag and temporarily faster baseline level adaptation (defaults `:level-discount 0.96`, `:cusum-enabled true`, `:cusum-k 0.5`, `:cusum-h 4.5`, `:cusum-disp-power 1.0`, `:cusum-forget 0.98` so excitation learning is untouched, `:cusum-level-discount 0.3`; adaptive strength decays back to zero; disable with `:cusum-enabled false`; see [docs/UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md)). Channel names (`:channel-names`) are optional config; when omitted, forecast shock spread lookup uses generic `:chN` names. It is a generic model for arbitrary channels and scopes.
- `holon.lattice.ledger`: write-only forecast ledger with Brier and log-loss scoring and calibration bins.
- `holon.lattice.calibrate`: online logistic recalibration in log-odds space, tested on overconfident synthetic forecasts.
- `holon.lattice.routing`: controller-driven active-node selection for lattice models.
- `holon.columns.metrics`: temporal-memory burst rate and predicted-active fraction, tested as a channel feeding a lattice node.
- `holon.scope.discover`: online two-level scope discovery over SDRs with allocate-on-novelty and centroid smoothing. `scope->structure` turns discovered scopes into a lattice structure with coarse parents and fine children.
- `holon.scope.runtime`: streaming glue that creates lattice nodes as scopes are discovered. Coarse nodes are parents of fine nodes and both see the event's channel vector.
- `holon.model.unified`: one token stream tying token prediction, scope discovery and lattice nodes together. Each token runs the hybrid predictor (with optional controller active-set), creates any new scope nodes, and feeds the token's surprise to its scope node and coarse parent. Mixture temperature for the next token comes from emergent disagreement, the current token's normalized outcome surprise and growth; forecast values are not read back as state, though resolving a pending forecast against its later outcome can produce a coverage/miss score that feeds controller growth (see [docs/UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md) for the D1 ablation). Smoke runs are in [docs/UNIFIED-RESULTS.md](docs/UNIFIED-RESULTS.md).
- `holon.controller`: active-set routing by relevance, uncertainty and cost, plus uncertainty-scaled internal sweeps and a persistent-surprise growth policy with a budget. It drives hybrid expert selection and lattice active-node routing.
- `holon.eval.suite`: nested and placebo evaluation over the forecast ledger. A candidate link is compared with the same model without it and with the same model using a time-shifted placebo input. The link passes only if its nested gain exceeds `1e-4` Brier and beats the placebo gain by more than `1e-4`.

The spatial-pooler tests adapt comportex's distributed-activation, duty-cycle/boost, connected-synapse, inhibition-cap and LSH similarity checks, plus topography/inhibition/homeostasis helpers, determinism, checkpoint round-trip and the throughput bench. The lattice tests cover planted neighbour-weight recovery, non-causal shifted copies getting much less weight, noise-neighbour cost, parent context improving a child's forecasts, base-rate shifts, residual CUSUM shift detection and faster recovery over fixed forgetting, stationary non-regression and alarm decay, bottom-up children learning `kappa` from observed child sums, emergent features existing only at parents, forecast determinism and validation, multi-channel and three-scale models, code/unit ordering independent of `:level`, dynamic parent-child linking, sparse active-node updates, ledger and calibrator invariants, scope caps, controller routing and growth, and nested/placebo pass cases across 12 seeds plus a swapped-link failure case. `holon.model.unified` wires controller growth, active-node routing, Monte Carlo lattice forecasts, emergent features, forecast-ledger scoring, online calibration, TM burst-rate channels and sparse lattice updates into the streaming loop; calibration, emergent disagreement and outcome-surprise temperature feedback change the issued token distribution; forecast values are not read back as state, only coverage/miss resolution scores can feed growth.

### Sensorimotor loop, agent modules and hierarchy

- `holon.sensory`, `holon.sensorimotor.runtime` and `holon.columns.*`: canonical
  sensory observations, the closed-loop runtime and the shared temporal/spatial
  memory stack; see [SENSORIMOTOR-ARCHITECTURE.md](docs/SENSORIMOTOR-ARCHITECTURE.md).
- `holon.agent.*`: needs/drives, grounding, agenda, ECAN attention,
  curiosity, short-term skills, habitual/arbiter/decision fusion, the online
  loop and validation helpers.
- `holon.agent.hierarchy*`: opt-in event-driven multi-timescale hierarchy over
  sparse semi-Markov options, top-down EFE priors, emergent level spawning,
  interrupts and hindsight relabeling; see
  [HIERARCHICAL-PLANNING.md](docs/HIERARCHICAL-PLANNING.md). Hierarchy remains
  default-off.
- `holon.agent.grounding` / `holon.region.belief` / `holon.agent.efe` support
  opt-in factored observation modalities (`holon-qdz.9`): per-need
  loss/stable/gain and per-event binary/count modalities, independent
  conjugate likelihood tables, additive precision-weighted EFE terms and
  dynamic per-depth preference providers, with the legacy flat schema still
  the default.
- `holon.agent.inference`, `holon.agent.emission` and
  `holon.agent.inference-perception`: opt-in exact tree-BP active-inference
  kernel, sparse factorized Bernoulli emissions, Level-0 action-model
  transition priors, Gamma-Poisson semi-Markov hazard/sojourn Level1+ priors,
  metastable coupling-count seeding and the synthetic perception benchmark
  ([docs/PERCEPTION-BENCHMARK.md](docs/PERCEPTION-BENCHMARK.md)).
- `holon.agent.inference-control` / `holon.agent.inference-policy`: opt-in
  separated perceptual prior G_l and control goal V0 projection, bounded
  Bellman-max goal diffusion, Pi_ctrl threat gates, soft-q option rollout and
  unified log-linear policy posterior with habitual distillation and TM motor
  closure ([docs/CONTROL-CHANNEL-BENCHMARK.md](docs/CONTROL-CHANNEL-BENCHMARK.md)).
- `holon.agent.inference-learning`: online coupling-count/precision learning
  with innovation-weighted forgetting, partition seeding/split-merge transfer,
  CUSUM shock/damage safety attenuation and free-energy-driven hierarchy
  growth ([docs/INFERENCE-LEARNING-BENCHMARK.md](docs/INFERENCE-LEARNING-BENCHMARK.md)).
- `holon.sensorimotor.runtime` unified hierarchical active-inference path
  (single runtime path since Stage 5b cutover): emission + exact tree-BP
  inference + control-channel wiring with sparse emission/coupling caps,
  unified log-linear policy refinement, always-present `:inference` state/EDN
  block, derived telemetry (`F_t`, per-level `Pi_l`, novelty mass, sweeps,
  convergence, policy complexity), shock/damage gating and held-out
  `holon.sweep` evaluation; current single-path sweep artifact is
  `bench/results/hierarchical-inference-single-path/summary.edn`
  ([docs/HIERARCHICAL-INFERENCE-MODE.md](docs/HIERARCHICAL-INFERENCE-MODE.md),
  [docs/CUTOVER-CLEANUP-MAP.md](docs/CUTOVER-CLEANUP-MAP.md)); post-cutover
  retirement ablation evidence and loop retention decisions are in
  [docs/POST-CUTOVER-UNIFICATION.md](docs/POST-CUTOVER-UNIFICATION.md).
- `holon.bench.hierarchical-inference`: single-path held-out paired-seed
  ablation matrix and diagnostics over Doom-shaped and multi-room scenarios.
  The pre-cutover Stage 4/5a artifacts and gate evidence
  (`bench/results/hierarchical-inference/summary.edn`,
  `bench/results/inference-promotion/summary.edn`) remain frozen historical
  records ([docs/S5A-PREREGISTRATION.md](docs/S5A-PREREGISTRATION.md),
  [docs/INFERENCE-PROMOTION-GATE.md](docs/INFERENCE-PROMOTION-GATE.md)).

The `holon-eow` architecture-seam batch (`eow.1`–`.17`) fixes scope/grounding
and HTM wiring, grounded action-model normalization/active-state indices and
prepared-cache lifecycle, continuous skill proposals and confidence-gated
decision fusion, soft/replacing habitual traces with bootstrapped arbiter TD
and persistent RNG state, action-conditioned TM learning/apical thresholds,
visual change thresholds and SP synapse caps, metastable spectral
normalization and containment-overlap splits, spawned-level evidence seeding
without fabricated outcomes or collapsed durations, same-tick interrupt
guarding and pre-decision fresh-episode initialization, deferred
scope-grounded transitions and aligned hierarchy/curiosity/attention timing,
healthy-range grounding outcome utilities and span-normalized outcome encoding,
scope-soft registry mapping (removed in Stage 5b cutover) and span-scaled need shaping, disjoint apical goal
codes and full-block level bands, terminal Level2+ basin/sojourn bubbling and
resync goal retirement, best-vs-second planning margins, TM segment-cap
telemetry, phase-channel evidence parity, Procrustes-aligned spatial sleep
consolidation with corrected skip-mask iteration, unclipped current-step
policy importance increments, cooldown pruning and active-only perceptual
lattice loss. Verified default changes are documented in
`SENSORIMOTOR-ARCHITECTURE.md`, `HIERARCHICAL-PLANNING.md`, and the agent/
hierarchy sections, including visual `:change-threshold 0.01`, SP initial
synapse caps, apical thresholds 3/2, habitual
soft trace-cut/replacing traces, arbiter TD bootstrapping, skill/decision
confidence semantics, grounding outcome utilities, need-move
scaling (scope-soft belief later removed in Stage 5b), attention current-focus runtime mode, spawned priors/outcome
transfer, stride/block-width apical goal codes, policy importance weighting,
margin/evidence/telemetry parity and agenda/curiosity/loop fixes. Accepted
v5/v5-post-remediation/tuning-r1/rfn/hierarchy artifacts and C0 hashes remain
unchanged; `spatial.online` skip-mask/Procrustes fixes were explicitly
requested for `.15` and are limited to that source and test pair. Provenance
and clean-archive results are in
[QUALITY-BASELINE-REVIEW.md](docs/QUALITY-BASELINE-REVIEW.md).

The `holon-n4o` Friston active-inference batch (Stages 1-5) adds only
opt-in, default-off mechanisms and keeps default linear decisions, rollout
terms, attention state, feature width and C0/v5/rfn/hierarchy artifacts
unchanged:

- **Stage 1 (anti-dwell, sojourn cost, signed recovery velocity, escape
  floor):** opt-in `:sojourn-cost-weight` (grounding `outcome-utilities` /
  `preferences-from-needs`, threaded from runtime and hierarchy preference
  config) subtracts `w` times post-move total drive across all needs (other
  needs held at current values, span-scaled `h2`) from every need outcome bin
  so lingering unhealthy stable outcomes stay costly and multi-need healing
  outranks neutral/event outcomes. `goals/drive-features`
  adds raw signed span-normalized `:velocity` plus drive-oriented
  `:recovery-velocity` (`drive-block-descriptors {:signed-velocity? true}`
  appends a centered opt-in lane). EFE `efe_extensions/anti-dwell-plan` adds
  `term = anti-dwell-weight*d*p_stay - settle-weight*(1-d)*p_stay` with
  `p_stay = dot(b,b_next)`, `d = drive/(drive+anti-dwell-scale)`; runtime
  config keys `:anti-dwell-weight`, `:anti-dwell-scale`, `:settle-weight`
  forward `:anti-dwell-drive` from total drive, and hierarchy config forwards
  the same keys; runtime make-runtime also accepts top-level `:anti-dwell-*`/
  `:settle-weight` and `:habitual-distill-*` keys. Terms/traces omit
  `:anti-dwell` entirely when weights are zero. `:top-down :escape-drive-floor` (0..1) only relaxes the drive gate for
  `:reach` options via `max(drive-gate, e*(1-recovery))`; floor-proximity,
  urgency and surprise vetoes stay hard, and option kind is persisted across
  top-down refresh/projection.
- **Stage 2 (precision-weighted fusion and habitual distillation):**
  `habitual/arbiter-proposal` preserves posterior `:precisions` alongside
  means/vars/sds. `decision/combine-proposals` uses the unified log-linear
  posterior (the former linear mixture was removed in the Stage 5b cutover):
  it normalizes every proposal first (bare maps/vectors,
  `:scores`/`:means`/`:values`/`:probs`, including arbiter and skill) and
  combines the habitual prior, EFE likelihood, the vote of an arbiter (how far
  its `:means` are above their average, over the spread it sees: the root of the
  variance that is left plus the one before it learned) and skill/extra spread in
  log space with
  explicit keys `:log-habitual-weight`, `:log-habitual-warmup`,
  `:log-efe-precision`, `:log-efe-temperature`,
  `:log-arbiter-precision`, `:log-skill-weight`, `:log-prob-floor`,
  `:log-extra-weights`, using EFE `:scores` (`-total-efe`, higher better)
  scaled by the EFE precision and reporting
  `KL(combined || habitual)` as `:policy-complexity` (also in telemetry).
  `:extra-proposals` slots pass through `decide`/combination;
  `habitual/distill` performs a clipped sparse policy update toward confident
  unified policy posteriors gated by confidence/margin/uncertainty, with the clipped
  delta divided by `max(1, distinct active phi count)` per feature so total
  Q movement stays bounded by `:max-delta` at any SDR width; enabled by
  `:habitual-distill-rate` (default 0) with runtime `:habitual-distill-*`
  thresholds; `ctx5` threads decision selection and EFE posterior.
- **Stage 3 (dynamic stable value and smooth portal potential):** sojourn cost
  above makes elevated-drive stable outcomes negative; hierarchy
  `:top-down :portal-diffusion-steps` (default 0) and
  `:portal-diffusion-decay` (default 0.85) backward-diffuse portal/target
  potential over empirical transition rows using Bellman max backup
  `V_{k+1}(s)=max(V0(s), decay*sum_t P(t|s)V_k(t))`
  (level 1 uses primitive partitioner counts; level 2+ uses child-level
  semi-Markov basin counts), keeping sparse `V` bounded by `max V0` so
  self-looping portals/targets cannot inflate geometrically. Diffused sparse
  `V` is cached in the top-down map; refresh does no graph traversal. Steps 0
  preserves the flat potential.
- **Stage 4 (counterfactual TM motor loop):** read-only
  `temporal-memory/score-action-sdrs` computes apical goal-depolarized cells
  once and per-action apical overlap divided by `max(1, |predicted|)` using
  `conn/activity` and merged action context (full predicted match scores 1.0
  regardless of apical set size; extra predictions dilute score), without
  learning, RNG use or generation mutation. Runtime `:tm-motor-proposal?`
  (default false) precomputes action SDRs from the action space and feeds a
  generic `:tm-motor` proposal slot through the unified log-linear
  `decide`/combination path with `:tm-motor-weight` (default 0.1), exposing
  telemetry; it merges `:tm-motor` into `:log-extra-weights`.
- **Stage 5 (attention precision helpers):** `attention/kl-surprise` and
  `precision-gain` compute pure pre/post KL surprise and bounded gain
  `(0.1+0.9p)*(1+(1-exp(-s)))`; `precision-salience-map` scales observed
  salience while STI stays conserved because wages are fund-paid. Since the
  Stage 5b cutover these helpers serve the unified inference-derived
  precision/surprise attention maps (`:precision-salience?` from
  `hierarchical-inference-control/attention-maps`); the scalar
  `holon.sensorimotor.precision-attention` module and runtime
  `:precision-gain?` path were removed, and learning-rate gain comes from
  inference `Pi_ctrl`/novelty mass via `:inference-gain?`.

Evaluation plan: use paired-seed `holon.sweep/run-sweep` +
`holon.sweep/summarize-sweep` comparisons with baseline/off, feature-on and
random-exploration placebo configs (analogous to `holon.eval.suite/nested-placebo`
for lattice bins) and report the primary metric with paired bootstrap CIs;
the Stage 5 tests include a paired-seed on/off/placebo sweep summary check.
The Stage 5b single-path cutover uses the same sweep harness for single-path
ablation arms; the full clean-archive verification is recorded in
[QUALITY-BASELINE-REVIEW.md](docs/QUALITY-BASELINE-REVIEW.md).

The `holon-33c` review follow-up fixes telemetry progress noise/capacity/deep
pooling diagnostics and sweep edge handling, terminal hierarchy stepping after
deferred grounding, stable curiosity `state-fn` full post-scope context,
perceptual lattice observed-child prediction and activity-share
`predict-rates`, polar-frame rank-deficient tolerance/Gram-Schmidt completion,
multi-need total-drive sojourn cost with top-level anti-dwell/distill runtime
forwarding, normalized log-linear proposals/absolute arbiter precision,
per-feature-count habitual distillation, Bellman max portal potential backup,
TM predicted-cell score normalization/custom combine weights, and precision
learning-rate scaling with per-block channel precision/surprise. Engine defaults, accepted v5/tuning-r1/rfn/hierarchy/spatial-s1b2 artifacts and C0
hashes remain unchanged; verification and child commit series are recorded in
[QUALITY-BASELINE-REVIEW.md](docs/QUALITY-BASELINE-REVIEW.md).

## Real-text LM runs

The byte-level LM runner, baselines, ablation/mutation scripts and all benchmark
commands are documented in [bench/README.md](bench/README.md). [LM-RESULTS.md](docs/LM-RESULTS.md)
has the small/large real-text numbers and validation-set caveats.

`scripts/bnm-ab/` holds the reproducible `bnm.model` A/B harness (Stage 0
contract sanity, 12-world Stage 1a planted hierarchical results with CRPS, and
Stage 1b bounded GDELT early subset one-step comparison, plus the Stage 3
real-data driver); tables, gaps and the go/no-go recommendation are in
[BNM-AB-RESULTS.md](docs/BNM-AB-RESULTS.md). The bnm checkout is read-only for
the harness and untouched.

## Tests

```sh
jolt -M:test
# or
jolt test
jolt bench-test
jolt test-all
```

### Quality checks (opt-in, not in the normal test loop)

Code-quality metrics use [`jolt-metrics`](https://github.com/jlt-commons/jolt-metrics)
v0.9.0 (pinned in the opt-in `:metrics` / `:quality` aliases and tasks). They are
**not** part of `jolt -M:test`, `jolt test-all`, `jolt bench-test`, or the demo
tests because of runtime; run them at major feature completion or periodically.

```sh
jolt quality            # deterministic gate vs quality/metrics-baseline.edn; writes target/metrics/
jolt metrics-report     # full reports (git churn/history + abstractions) to target/metrics/
jolt metrics-report --fast   # same, skipping git history and abstractions
jolt metrics-baseline   # explicit baseline refresh; prints fixed/improved/worse/new
jolt -M:quality selftest     # synthetic gate/runner unit tests
```

`target/metrics/` (gitignored) receives `report.md`, `report.json`,
`report.html`, `report.edn`, and `quality-summary.edn`. `.jolt-metrics.edn`
covers all tracked Clojure source at the repo root with explicit test paths
and keeps the tool's default thresholds and linters.

The gate compares the current static analysis against
`quality/metrics-baseline.edn` and exits non-zero on: any new or worse
refactoring-queue entry; any new or worse warning/error lint (line-shift-
insensitive `[path rule level message]` multiset counts; info-level lints are
reported only); any new duplicate function family (line/distance/endpoint-
order independent); any duplicate top-level definition in a file (ignoring
`declare` and `defmethod` dispatch entries); any analyzer error/unreadable
file; or a baseline
tool-version/config-SHA-256/analyze-dir/schema mismatch. Abstractions, cleanup,
hotspots, and summary deltas are informational. Update the baseline only
intentionally via `jolt metrics-baseline` on a reviewed clean commit and commit
the result for review; the gate never rewrites it. Use `#_:jolt-metrics/ignore`
markers (or the documented rule-specific form) for justified exceptions. The
baseline (schema version 2) stores the pinned tool tag/sha, config SHA-256,
analyze-dir, summary, queue entries, lint multiset, and canonical duplicate
family list; its compact canonical EDN is deterministic. See
`docs/HELPER-REUSE-CHECKLIST.md` for the helper-reuse and before/after metrics
workflow, and `docs/OWNERSHIP-SERIALIZATION-CONTRACTS.md` for array ownership
and persistence boundaries.

## Still to do

- Run more seeds and longer budgets at the 1 MB / 12k-parameter setting, then full-corpus training instead of slices.
- Close the remaining Mamba-lite gap on enwik8, which is about 0.06 bpb at the larger setting and 0.18 bpb at the smaller one.
- Evaluate the unified loop at realistic scale against the capability tests; the current runs are synthetic smoke tests.

## Sources and licenses

The ports keep their origins in namespace docstrings; see `THIRD_PARTY_NOTICES.md`. htmresearch/NuPIC is AGPL-3.0; SpikingBrain uses its own upstream license.

Layout rule: everything under `src/` is the general Holon engine and its pluggable modules. Benchmarks live in `bench/` (separate source root, `-A:bench`), project demos live in `demos/`, and the bnm A/B harness stays in `scripts/bnm-ab/` until Stage 3 wraps up. `src/` must not require `holon.bench`, reference project-specific namespaces, or contain project names; `holon.layout-test` enforces this.
