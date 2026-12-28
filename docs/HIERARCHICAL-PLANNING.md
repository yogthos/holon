# Hierarchical planning contract (holon-e7h)

Status: implemented and clean-verified for `holon-e7h.1`–`e7h.9`
(2026-12-20). `e7h.1` design contract `9c5b362`; `e7h.2` sparse semi-Markov
`02535d6`/`5c3e2f0` plus review-4 `sf8.1`/`sf8.2` fixes `8d3ce37`/`99bacf3`;
`e7h.3` metastable partitioner `915f60b`; `e7h.4` duration-aware EFE + top-down
state prior `c32ec7c`; `e7h.5` coordinator/event clock/opt-in runtime stage
`e6a64b8`; `e7h.6` spawning/consolidation transfer/interrupts/hindsight
`e4f900b`; `e7h.7` goal SDR blocks/TM apical/habitual/agenda/attention
`87a1347`; `e7h.8` final docs/baseline refresh immediately following
`87a1347`; `e7h.9` opt-in Doom adapter (`0e8702c`), pre-registered separate
evaluation (`c4cc21d`, report fix `dc51df4`, artifacts `ee3f22a`, see §8).
Hierarchy is opt-in/default-off at the runtime `:hierarchy` config flag; when
absent/false/disabled there are no extra state keys, descriptor blocks, stages
or telemetry, and C0 artifacts stay byte-identical. Clean-archive verification
at `87a1347` with the refreshed baseline passed engine **817 tests / 202,806
assertions**, bench **42 / 2,832**, Doom unit **88 / 3,672**, Doom
full+sidecar **98 / 3,714**, quality selftest **15 / 76**, quality gate PASS
with zero queue/lint/duplicate deltas, and C0 PASS 20/20 with
`summary.edn`/`rows.edn`/`calibration.edn` byte-identical.

Review-5 (`holon-907`) hardening landed on top of the e7h contract at
`5f2ba10` (`907.1`), `db5cbcb` (`907.2`), `a426d25` (`907.3`),
`e02b067` (`907.4`), `34b66b4` (`907.5`), `9c49dd6` (`907.6`),
`470a467` (`907.7`), `6039e81` (`907.8`), and `5dcb956` (`907.10`);
review-5 final docs/baseline/verification is `907.9` (see §7 review-5 batch).
Hierarchy remains opt-in/default-off and accepted artifacts remain untouched.
Architecture-seam follow-up `holon-eow.7`/`.8`/`.10`–`.14`/`.17` adds spectral
embedding row-normalization, spawned-level evidence seeding (real proportional
outcome evidence, unseeded duration priors), same-tick interrupt guarding,
pre-decision fresh-episode initialization, grounding outcome
utilities/range-normalized encoding, agenda/runtime attention/curiosity/loop
fixes, active-state action-model normalization/indexing, deferred
scope-grounded transitions and hierarchy timing, stride/block-width apical goal
codes, terminal Level2+ basin/sojourn bubbling, resync goal retirement,
best-vs-second option margins and containment-overlap split classification;
see `SENSORIMOTOR-ARCHITECTURE.md` and `README.md`.

## 1. Goals, non-goals and integration invariants

`holon-e7h` adds an emergent, event-driven, multi-timescale hierarchy of
uniform Bayesian `DecisionLevel`s on top of the existing Holon sensorimotor
substrate. It is opt-in/default-off as a rollout flag, but when enabled it is
part of the one unified loop, not a separate planning vertical, side module or
parallel state stack.

**Integration invariants (non-negotiable):**

1. **One substrate, one loop.** Hierarchy shares the runtime's canonical
   sensory observation, feature-space/action-space descriptors, grounding
   registry and outcome schema, EFE/decision combination, credit, agenda,
   attention, curiosity, spatial/region/belief state, TM/HTM and habitual
   Q(lambda) state. It is stored in the runtime state and participates in
   `snapshot`/`restore`/`reset`, validation and `telemetry` exactly like the
   other integrated runtime blocks.
2. **Bias, not override.** A higher level never selects or dispatches a
   primitive action and never locks the actuator. It sends downward (a) a
   precision-weighted state-prior potential `V_top` over lower-level grounded
   states/portals and (b) a bounded goal/option SDR context. The lower level
   still runs its normal `decision/decide` stack over the shared action space
   each primitive tick (EFE + habitual + arbiter + skill), and remains free to
   choose any primitive action.
3. **Local urgency wins, then bias resumes.** Top-down precision is smoothly
   attenuated by local homeostatic urgency, floor proximity, critical drive
   and surprise (reusing the same drive-feature semantics as the existing
   curiosity critical-drive gate). Severe local threat drives the gate toward
   zero so local survival/reflex preferences win; as the threat clears the
   gate recovers smoothly and the persisted higher-level option/goal resumes
   biasing choices. There is no hard mode switch.
4. **Experience improves every layer.** Bayesian layers learn from
   experience (grounding/region/action-model updates continue under top-down
   bias; sparse semi-Markov transition/outcome counts, Gamma-Poisson
   durations, portals, consolidation/spawning and hindsight relabeling update
   higher levels; lower outcomes/credit bubble upward). HTM/TM and habitual
   layers learn option/goal-conditioned predictions and routes (goal SDRs in
   TM apical context and in the habitual joint SDR; Q(lambda) persists across
   ticks and episodes). Earlier experience must measurably improve later
   planning/action in **both** the Bayesian direction and the
   HTM/TMEM/habitual direction, with stable option/basin IDs across
   birth/split/merge.
5. **Bounded, deterministic, EDN-safe.** State, option degree, basins, event
   queue, log and memory are bounded by config. Updates are deterministic with
   stable tie-breaks and no hidden atoms: snapshot/restore/reset and replays
   are bit-identical; no RNG drift is introduced into default runs.
6. **Domain-generic.** `src/holon` contains no adapter/use-case tokens or
   environment-state keywords; `spawn` refers only to generic hierarchy
   abstraction-level spawning, never an environment state. Adapter mapping
   and evaluation stay outside the engine under `demos/`. Accepted
   v5/v5-post-remediation/tuning-r1 artifacts and parked S1b-2 files remain
   untouched; no defaults change.

**Non-goals:** fixed tick-rate sub-controllers, hand-authored environment
geometry concepts in the engine, hard hierarchical policies that call
primitive actions directly, replacing the existing grounding/region action
model or habitual actor, or adapter-specific tuning/adoption in this epic.

## 2. Research validation, caveats and chosen defaults

### 2.1 Options, SMDPs, interruption and duration

- Sutton, Precup & Singh (1999), *Between MDPs and semi-MDPs: A Framework for
  Temporal Abstraction in Reinforcement Learning*, Artificial Intelligence
  112:181-211, <https://doi.org/10.1016/S0004-3702(99)00052-1>. Formalizes
  options `(I, pi, beta)`, semi-Markov transitions over variable duration
  `tau`, duration discount `gamma^tau`, timeouts, interruptible options
  (terminate when `Q(s,o) < V(s)`), and intra-option learning. This validates
  the event-driven call-and-return hierarchy and the interrupt/termination
  rules here.
- Abel, Winder, desJardins & Littman (2019), *The Expected-Length Model of
  Options*, IJCAI 2019, <https://www.ijcai.org/proceedings/2019/270>
  (<https://www.ijcai.org/proceedings/2019/0270.pdf>). Models expected duration
  explicitly and shows duration-aware option models retain much of the
  multi-time model benefit with compact statistics. Supports our per-(basin,
  option) Gamma-Poisson duration node and duration-weighted EFE.
- Harutyunyan, Vrancx, Hamel, Nowé & Precup (2019), *Per-Decision Option
  Discounting*, ICML 2019, PMLR 97:3130-3139,
  <http://proceedings.mlr.press/v97/harutyunyan19a.html>. Validates
  duration-aware discounting per option decision instead of treating every
  option as one primitive step.
- Bacon, Precup (2015), *Learning and Planning with Timing Information in
  Markov Decision Processes* (option duration models),
  <https://pierrelucbacon.com/bacon-2015-odm-rldm2015.pdf>; Bacon, Harb &
  Precup (2017), *The Option-Critic Architecture*, AAAI 2017,
  <https://arxiv.org/abs/1609.05140>. Option durations are learned as compact
  predictive statistics alongside option policies/termination; supports
  treating duration as a first-class per-option node rather than a constant.

**Duration-discount choice.** For option/action duration `tau >= 1`, planning
uses duration-weighted continuation discount `E[gamma^tau]` (exact for the
Gamma-Poisson predictive node in §4.4), not `gamma^E[tau]`. This is chosen
because `gamma^tau` is convex in `tau` for `0 < gamma < 1`, so Jensen's
inequality gives `gamma^E[tau] <= E[gamma^tau]`: using the mean alone
systematically underestimates continuation value (and therefore over-penalizes
long/variable options). `gamma^E[tau]` remains available as an explicit documented
approximation mode (`:duration-discount-mode :mean`) and is the deterministic
fallback when only a scalar expected duration is supplied. With deterministic
duration `tau`, both modes equal `gamma^tau`; absent duration defaults to
`tau = 1` and reproduces the existing EFE behavior. Duration-scaled option cost
is `cost * E[tau]` by default (`:duration-cost-mode :mean`, configurable
`none`/`mean`; with `tau = 1` cost is unchanged). The two biases/choices are
exposed in EFE terms telemetry and tested.
- Expected length model caveat: expected-duration models are an approximation
  to the full multi-time model; deterministic scalar durations are exact, but
  posterior variance and tail risk are handled through the Gamma-Poisson
  predictive variance and conservative interrupt upper bound (`mu + 2 sigma`,
  §4.4), not hidden in the mean.

### 2.2 Metastable state and option discovery

- Lakshminarayanan, Krishnamurthy, Kumar & Ravindran (2016), *Option
  Discovery in Hierarchical Reinforcement Learning using Spatio-Temporal
  Clustering*, <https://arxiv.org/abs/1605.05359>. Uses PCCA+ spectral
  clustering on empirical transition data to identify metastable regions and
  derive inter-region options/connectivity. Validates partitioning empirical
  transition graphs into basins rather than fixed tick rates or domain labels.
- Machado, Bellemare & Bowling (2017), *A Laplacian Framework for Option
  Discovery in Reinforcement Learning*, ICML 2017, PMLR 70:2295-2304,
  <https://proceedings.mlr.press/v70/machado17a.html>
  (<https://arxiv.org/abs/1703.00956>). Validates spectral graph/Laplacian
  options across timescales (eigenpurposes).
- Nitskansky, Clein & Raveh (2025), *Building multiscale Markov state models
  by systematic mapping of temporal communities*, Bioinformatics,
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC12797069/> (PMC12797069).
  Validates nested multiscale Markov state models at increasing lag/
  timescales, supporting recursive basin hierarchies and consolidation at
  longer lag.
- Xu, Yang & Li (2018), *Constructing Temporally Extended Actions through
  Incremental Community Detection*, Computational Intelligence and
  Neuroscience 2018:2085721, <https://pmc.ncbi.nlm.nih.gov/articles/PMC5937602/>
  (doi:10.1155/2018/2085721). Validates online/incremental revision of
  community-derived options as new states/transitions arrive. Caveat: the
  paper's sampled graph is unweighted/undirected; our engine uses weighted
  empirical transition counts, deterministic symmetrization and hysteresis.

**Caveats and chosen handling.** PCCA+ assumes reversible chains/detailed
balance; empirical action-marginal transition counts need not be reversible.
We therefore build an action-marginal weighted graph, prune low-count edges,
compute the stationary distribution, stationary-weighted symmetrize the
transition matrix (or symmetric normalized Laplacian) before spectral
analysis, and handle isolated/disconnected states explicitly: multiple weak
components contribute strong inter-component timescale separation (near-unit
component modes are skipped when measuring the reported spectral gap, so a
disconnected graph never collapses the gap to zero). Cluster count is
chosen from eigenvalue/implied-timescale gaps `t_i = -tau / ln |lambda_i|`
(configurable `:min-timescale-separation`, default `1.5`), not a fixed `k`.
The existing `holon.spatial` spectral helpers are A5/affinity-layout-specific
(and cache private tables); we factor/share a generic deterministic graph
spectral helper rather than forcing reuse or copy-pasting spectral code. The
state graph is small/bounded per level (`:max-basins`, default 8 initially
scanned to `:max-clusters 8`/level; see §5), and all eigen/clustering work runs
only on the slow consolidation cadence.

### 2.3 Time abstraction, event clock and spawning

- The options/SMDP literature above validates call-and-return temporally
  extended actions and intra-option learning. Higher levels do not run per
  primitive frame: a level `l+1` ticks only on a boundary crossing between
  level-`l` basins, subgoal/option completion, surprise/CUSUM shock or an
  interrupt/timeout. Dormant levels perform no planning/update work and only
  expose cheap counters/telemetry.
- Spawn criteria are all domain-agnostic and evaluated only on the slow
  consolidation cadence with hysteresis/min-evidence/max-levels:
  (a) shortest-path graph diameter of the current top level regularly exceeds
  its EFE horizon; (b) the metastable partition yields genuine timescale
  separation (spectral gap, high internal dwell ratio and sparse boundary
  flux); (c) homeostatic drives or critic/TD residuals show sustained
  unresolved error over a window longer than the level horizon. Flat
  bandit/reactive/complete graphs have no metastable gap or diameter
  pressure and must not spawn a level.

### 2.4 Top-down precision-weighted control

- Pezzulo, Rigoli & Friston (2018), *Hierarchical Active Inference: A Theory
  of Motivated Control*, Trends in Cognitive Sciences 22(4):294-306,
  <https://doi.org/10.1016/j.tics.2018.01.009>
  (<https://pmc.ncbi.nlm.nih.gov/articles/PMC5870049/>). Validates
  precision-weighted top-down goal priors modulated by motivational urgency
  and local context.
- de Tinguy, Van de Maele, Verbelen & Dhoedt (2024), *Spatial and Temporal
  Hierarchy for Autonomous Navigation Using Active Inference in Minigrid
  Environment*, Entropy 26(1):83,
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC11154534/>
  (doi:10.3390/e26010083). Validates nested spatial/temporal active-inference
  hierarchy where higher levels plan over coarse temporal/spatial scales and
  bias lower-level motion planning rather than commanding actuators directly.
- Rangarajan et al. (2026), *Hierarchical Active Inference using Successor
  Representations*, <https://arxiv.org/abs/2604.15679>. Validates hierarchical
  active inference with learned macro states/actions and successor-style
  abstraction; supports our emergent macro-level EFE and shared active
  inference stack.

**Chosen term, sign and units.** EFE is an energy to minimize (in nats).
Given lower-level next-state belief `b_next(s')` and a non-negative
precision `pi_top` (dimensionless nats/nat scale, default `1.0` when enabled),
we add the top-down state-prior term

```
E_top = -pi_top * sum_{s'} b_next(s') * V_top(s')        [nats]
```

to `total-efe` alongside pragmatic-cost, risk/ambiguity, info-gain,
parameter-novelty and action cost. `V_top(s')` is a log-preference /
goal potential in nats where **higher means more preferred** (for example the
positive potential on target basin/portal states in §6.2); hence the negative
sign reduces EFE for states with higher `V_top`. `pi_top >= 0` scales trust in
the higher-level prior; `pi_top = 0` is exactly neutral. The term is added at
each EFE step using that step's `b_next`; when options are omitted the return
map/scores are unchanged.

**Smooth attenuation (no hard switch).** The runtime/coordinator computes
`pi_eff = pi_top * gate(local)` where `gate` is a product of smooth factors in
`[0,1]` from existing `goals/drive-features` and surprise:
`total-drive` smoothstep falloff to zero at `:critical-drive` (default 0.75,
same survival semantics as curiosity), `floor-proximity` smoothstep falloff
over the bounded floor-penalty range, `max urgency` smoothstep falloff over
`:urgency-scale` (default 1.0), and `exp(-surprise / :surprise-scale)` for
local surprise/uncertainty. Details and defaults are in §4.5. A high-precision
local threat lowers `pi_eff` smoothly toward zero; local EFE preferences/
interoceptive terms and habitual/reflex proposals then dominate selection.
When threat clears, `gate` rises smoothly and the persisted option/`V_top`
bias resumes. The lower level's own action selection is never replaced.

### 2.5 Hindsight relabeling

- Levy, Konidaris, Platt & Saenko (2019), *Learning Multi-Level Hierarchies
  with Hindsight*, ICLR 2019, <https://arxiv.org/abs/1712.00948>. Validates
  relabeling failed intended subgoals with achieved states/goals at multiple
  hierarchy levels.
- Gürtler, Büchler & Martius (2021), *Hierarchical Reinforcement Learning with
  Timed Subgoals*, NeurIPS 2021, <https://arxiv.org/abs/2112.03100>
  (<https://neurips.cc/virtual/2021/poster/27318>). Validates timed subgoal
  representations and hindsight relabeling of achieved states.

**Stationarity caveat and chosen count semantics.** Hindsight action
relabeling treats the achieved subgoal as if it had been the intended action;
that is off-policy with respect to the behavior option and can distort
transition counts if conflated with the intended option's experience. We keep
the two roles distinct:

- The intended option `reach(v)` always receives the observed transition
  `(source -> observed exit basin w)`, the shared grounding outcome bin and
  observed duration; when `w != v` we also increment an explicit failure/
  damage statistic (`:failure-count`, drive-delta/damage sum) for that
  `(source, reach(v))` row so intended failure/damage is never lost or
  relabeled away. This is the primary model update for the actually executed
  option.
- If `w != v`, a separate hindsight relabel update is applied to option
  `reach(w)` (achieved basin as action) with the same transition exit
  `source -> w`, outcome and duration, scaled by configurable
  `:hindsight-weight` (default `1.0`, `0` disables). Each `(source, option)`
  row is updated at most once per termination; because `v != w` the two rows
  are distinct, so there is no double count within one row. If `v == w` no
  relabel update happens. Portal counts are updated for the intended crossing
  and relabeled target row consistently. The alternative interpretation
  (only intended actual counts, hindsight used solely for lower-level goal
  relabeling) is available by setting `:hindsight-weight 0`; tests document
  and cover the chosen default. Telemetry reports intended failures and
  relabel counts separately.

## 3. Concrete data structures

All maps are EDN-safe plain maps/vectors/scalars (no atoms, closures or
mutable arrays in hierarchy state). Optional config blocks are default-off;
when the `:hierarchy` runtime config key is absent or `nil`/false the runtime
and engine output/snapshots remain byte-identical to baseline.

### 3.1 Shared IDs and option records (`holon.agent.hierarchy` / `semimarkov`)

- **State/basin ID:** opaque EDN value (typically keyword/string) sourced from
  the grounding registry or the metastable partitioner. State IDs are never
  interpreted for domain meaning.
- **Option ID:** stable EDN vector with explicit kind/source/target:
  - stay: `[:option :stay source-basin-id]`
  - reach: `[:option :reach source-basin-id target-basin-id]`
  Option records are
  `{:id option-id :kind :stay|:reach :source src :target tgt :local-index i}`.
  IDs are deterministic from basin IDs and survive birth/split/merge via
  grounding transfer descriptors (`:survivor-id`, `:new-ids`, `:retired-ids`,
  option remaps) rather than renumbering.
- **Goal/option SDR IDs:** coordinator owns bounded stable feature IDs per
  level/option/basin (`:goal-id-registry {:id->slot ... :next-slot n
  :archived ...}` with `:goal-block-width` slots, default 64 per level). New
  IDs allocate the next unused slot; merge/transfer preserves survivor slots,
  archived IDs are retained for mapping and never reused; snapshot/restore
  preserves the table. When the slot budget is full new births keep the
  existing mapping and encode with the deterministic bounded hash projection
  `slot = (stable-hash id) mod width` (bounded, no unbounded growth). SDR
  encoding of an option ID uses `:goal-active-bits` (default 4) active bits
  strided by that width starting at `slot * active-bits` (so 16 disjoint 4-bit
  codes tile a 64-bit block and adjacent slots never overlap).

### 3.2 Sparse Semi-Markov option model (`holon.agent.semimarkov`)

Namespace `holon.agent.semimarkov` implements a generic sparse option-indexed
model reused by every `DecisionLevel` (level 0 maps primitive actions into the
same transition/outcome/duration semantics via the shared grounding action
model; levels `>= 1` use relational options). Sparse rows keyed by external
IDs keep storage proportional to visited `(state, option)` pairs rather than
dense `A*S*S` tensors. The model stores only the outcome count and references
the shared grounding outcome schema's outcome indices (no parallel outcome
concept; `DecisionLevel` carries the shared schema map).

```
{:schema-version 1
 :type :semi-markov-model
 :max-degree 8                       ; local option cap (stay + reach)
 :prior 1.0                          ; symmetric Dirichlet prior
 :forget 0.99                        ; row/portal/duration forgetting factor
 :outcomes O                         ; = (:size shared-outcome-schema)
 :options {option-id {:id .. :kind .. :source .. :target .. :local-index ..}}
 :state-options {basin-id [option-id ...]}  ; sorted stay, reach by target
 :transition-counts {[state-id option-id] {next-basin-id count}}
 :outcome-counts {[state-id option-id] {outcome-index count}}
 :failure-counts {[state-id option-id] count}       ; intended failures
 :damage-totals {[state-id option-id] double}       ; drive-delta/damage sum
 :portals {[source-basin target-basin] {exit-microstate-id count}}
 :durations {[state-id option-id]
             {:shape a :rate b
              :prior-shape a0 :prior-rate b0
              :observations n}}
 :observations N}
```

- **Local options:** `set-local-options` derives `stay(src)` + `reach(src ->
  adj)` for each adjacent basin in the current basin adjacency, sorted
  deterministically (stay first, then target IDs by canonical `pr-str`),
  capped at `:max-degree` total options (stay counts toward the cap).
  Validation rejects unknown basin/option IDs, out-of-range outcome indices,
  non-finite counts/durations, `tau < 1`, negative precision/weights, and
  malformed schemas.
- **Row failure/damage decay (`sf8.1`):** `observe-option` decays existing
  `:failure-counts`/`:damage-totals` for the observed `(state, option)` row by
  `:forget` alongside transition/outcome/duration rows (zero-factor drops
  rows; `record-failure` decays then increments), so an early failure does not
  stay frozen across many successes.
- **Deterministic merge (`sf8.2`):** `merge-models` unions each state's local
  options (stay first, canonical reach targets), caps total degree to
  `:max-degree`, reindexes `:local-index` contiguously 0..n-1, and prunes
  removed option records, all row maps and portals for removed reach targets;
  retained rows merge additively/conjugately and the result validates,
  round-trips EDN and is commutative for compatible models.
- **Dirichlet math:** share conjugate semantics/helpers with
  `holon.region.belief` (extract/reuse generic Dirichlet prior/forget/merge
  math rather than copy-pasting). Predictive
  `P(s'|s,o) = (prior + count(s',s,o)) / (prior*K + sum count)` over active
  sparse keys plus prior mass (unknown target states have prior mass; query
  returns sparse map normalized over declared basin set or stored keys as
  documented), analogously outcomes over `O`. Forgetting scales counts by
  `:forget` toward zero; `shock-discount row/state/option` applies a shock
  factor to the targeted row(s); combine/merge transfers counts/key hooks
  with `grounding/merge-states`-style folding.
- **Portals:** `P(u->v)` is a sparse count distribution over exit microstate
  IDs (the last microstate in source basin `u` before crossing into basin
  `v`); updates increment that key; normalize to a probability vector over
  exit microstates, forgetting/shock scales counts, merge sums keys. Query
  returns `{:support [[micro weight] ...] :total n :probs {micro p}}` (or
  vector over target) as documented and tested for sums=1.
- **Gamma-Poisson sojourn:** per `(state, option)` posterior over Poisson rate
  `lambda` for excess duration `k = tau - 1 >= 0`, with Gamma prior
  `(shape a0, rate b0)`; default prior `:prior-shape 1.0 :prior-rate 1.0`.
  `update(tau)` is O(1): `k = tau - 1`; `shape += k`, `rate += 1`,
  `observations += 1`. Posterior mean/variance of `k`: `a/b`, `a(b+1)/b^2`;
  hence sojourn `tau = 1 + k` posterior predictive mean `1 + a/b` and variance
  `a(b+1)/b^2`. Posterior predictive for next `tau` is shifted
  negative-binomial (NB with `p = b/(b+1)`, `r = a` plus 1). Conservative
  upper bound is `ceil(mu + 2 sigma)` (or configurable quantile, clamped
  `>= 1`). Exact duration discount:
  `E[gamma^tau] = gamma * (b / (b + 1 - gamma))^a` for `0 <= gamma < 1`
  (`gamma=1 -> 1`, `gamma=0 -> 0`); `gamma^E[tau]` is the documented mean
  approximation mode. Forgetting scales sufficient statistics toward the
  prior: `a' = a0 + rho*(a-a0)`, `b' = b0 + rho*(b-b0)`; shock uses the same
  operation with shock factor; merging independent posteriors combines
  `a = a1 + a2 - a0`, `b = b1 + b2 - b0` (plus observations), matching
  conjugate sufficiency. Invalid `tau < 1`, zero/negative rate, etc. throw
  deterministic errors.
- Model snapshot/restore validates schema version, `:outcomes`, shape/rate
  bounds; returns EDN-safe maps (no hidden caches).

### 3.3 Metastable partitioner (`holon.agent.metastable` + generic graph helper)

Namespace `holon.agent.metastable` (using a new generic deterministic graph/
spectral helper, e.g. `holon.agent.graph`, factored to avoid duplicating
A5/layout spectral code; not forcing `holon.spatial` reuse) produces:

```
{:schema-version 1
 :type :partition
 :micro->basin {micro-id basin-id}
 :basin->micros {basin-id [micro-id ...]}       ; sorted canonical
 :basins {basin-id {:id .. :members [...] :size n :confidence double}}
 :adjacency {basin-id #{basin-id ...}}          ; undirected neighbor set
 :portals {[source-basin target-basin] {exit-micro-id count}}
 :metrics {:spectral-gap double
           :eigenvalues [...]
           :implied-timescales [...]
           :internal-dwell-ratio double
           :boundary-flux double
           :timescale-separation double
           :micro-diameter n
           :basin-diameter n
           :n-micro n
           :n-basins k}
 :status :partition | :no-partition | :flat
 :canonical-order [micro-ids ...]}
```

- **Graph construction:** from the level's grounded transition model counts,
  marginalize actions into weighted `P(s->s')`; prune edges below
  `:min-edge-count` (default 1), normalize rows, compute stationary
  distribution by deterministic power iteration (default tolerance `1e-9`,
  max iterations 1000; isolated states handled with self/zero handling),
  stationary-weighted symmetrize and build symmetric normalized
  Laplacian/transition matrix for deterministic Jacobi/power eigen-solve.
  Disconnected components/isolated states are handled explicitly (no division
  by zero; weak components are clustered per component, their near-unit modes
  are accounted for in `:spectral-gap`, and multiple components report strong
  timescale separation; singleton basins or `:no-partition` for
  flat/degenerate graphs).
- **Cluster count selection:** compute top eigenvalues and implied timescales
  `t_i = -tau / ln |lambda_i|` (`tau` configurable lift/lag, default `1`);
  select `k` from `:min-clusters 2`..`:max-clusters 8` where the gap between
  adjacent implied timescales (or spectral gap ratio) exceeds
  `:min-timescale-separation` (default `1.5`) and clusters satisfy
  `:min-basin-size`/`:min-total-count`; if no gap, return `:flat`/
  `:no-partition` with metrics (flat bandit/complete/reactive graph must not
  produce spurious basins). Embedding undoes the stationary `sqrt(pi)` scaling
  of normalized symmetric eigenvectors and row-normalizes each state point to
  unit norm (Ng-Jordan-Weiss-style row normalization) before deterministic
  stable-order k-means (`:kmeans-max-iter 50`, deterministic farthest-first
  initialization seeded by lexicographically smallest microstate; ties by
  canonical micro ID; optional seeded tie-break only configurable, default no
  RNG), so clusters follow connectivity rather than visit frequency.
- **Metrics:** internal dwell ratio = fraction of stationary-weighted
  transition mass staying inside basins; boundary flux = crossing mass;
  timescale separation from spectral gap/dwell vs flux; graph diameter via
  deterministic BFS over the micro graph and basin adjacency graph (for spawn
  criterion). `:status` is `:flat` when the graph/evidence is complete/flat.
- **Portals:** from the observed transition stream, `update-portals` records
  `last-microstate -> target-basin` crossings to fill portal counts keyed by
  source/target basin; `portal-probs` normalizes. Portal transfer maps merge
  counts additively when distinct old sources/targets collapse onto the same
  new basin pair (exit micro keys preserved, split routes copied). Portals are
  also available via semimarkov model hooks and combine/forget/shock/merge.
- **Consolidation cadence/hysteresis:** explicit `:consolidation-interval`
  (default 64 primitive ticks), `:min-evidence-observations` (default 20),
  `:partition-hysteresis` (default 2 consecutive cadences / overlap
  threshold `:min-overlap 0.5`). No partitioning per frame. Split/merge
  detection compares new partition to previous by member containment overlap
  `|A∩B|/min(|A|,|B|)` (not symmetric Jaccard, so 3-way and asymmetric splits
  stay splits) with hysteresis; births/splits/merges route through
  `holon.agent.grounding`
  registry semantics (`ensure-state` bounded by `max-active`, `archive-state`,
  `merge-states` folding). The partitioner separates the active basin cap
  (`:max-basins`) from cumulative ID allocation capacity (default bounded
  headroom; optional `:max-basin-ids` sets a true hard ID bound and rejects
  with `:registry-capacity`), preserving unchanged learned basin IDs across
  many splits/merges and snapshot/restore. It emits transfer descriptors
  `{:kind :birth|:split|:merge :retired-ids [...] :survivor-id ..
  :new-ids [...] :micro->basin ... :counts-transfer .. :portal-transfer ..
  :duration-transfer .. :option-remap ..}` consumed by the coordinator's
  semi-Markov model without resetting unaffected counts. Partition/transfer
  maps are EDN-safe and snapshot-safe.

### 3.4 DecisionLevel and coordinator (`holon.agent.hierarchy`)

Every level is a uniform `DecisionLevel` map in the coordinator's `:levels`
vector (index = level); level 0 is the primitive sensorimotor level bound to
the runtime's shared grounding registry/outcome schema/action-space/decision
stack, with primitive actions represented as its options (no relational basin
options beyond identity mapping); levels `>= 1` are relational basin levels.

```
DecisionLevel {:schema-version 1
 :level l
 :kind :primitive | :relational
 :outcome-schema <shared grounding schema map>   ; same object/indices
 :registry <grounding registry map>              ; level l microstate IDs
 :basin-map <partition map or identity for l=0>
 :semimarkov <sparse semi-markov model>          ; l>=1 options; l=0 action rows
 :options [option records ...]                   ; local relational options (l>=1)
 :current {:basin basin-id :micro micro-id
           :option option-id :target basin-id
           :sojourn-start-tick t :sojourn 0
           :start-micro micro-id :last-micro micro-id
           :accum {:reward double :need-deltas {...} :events [] :damage double}}
 :confidence {:alternatives n                    ; options the chosen one was compared with
              :efe-margin double :planning-uncertainty double
              :visits n :efe-confidence double}
 :consolidation {:last-tick t :next-due t :evidence-count n
                 :partition-history [...bounded...] :pending-transfer nil}
 :stats {:ticks n :boundary-crossings n :interrupts n :relabels n
         :spawn-events n :top-down-applied n}
 :cache {:efe nil}}  ; optional non-authoritative EFE margin/telemetry cache

Coordinator {:schema-version 1
 :type :hierarchy-coordinator
 :config <validated merged defaults>
 :levels [DecisionLevel l=0 ... l=L]
 :clock {:tick 0 :event-clock 0 :last-event-tick 0}
 :events []                         ; bounded pending event queue (deterministic)
 :active {:top-level l :level l :basin .. :option .. :target ..}
 :top-down {:source-level l :target-level l-1
            :option option-id :target-basin basin-id
            :V {micro-id potential} :precision-raw double
            :precision-effective double
            :attenuation {:total-drive .. :floor-proximity .. :urgency ..
                          :surprise .. :gate double}
            :portal {micro-id prob} :updated-tick t}
 :goal-ids {:id->slot {..} :slot->id {..} :next-slot n :archived {..}
            :width w :active-bits k}
 :goal-sdrs {level [bits ...]}      ; active option SDR per level (bounded)
 :shock {:cusum-state .. :shock-count n :last-shock-tick t}
 :consolidation {:next-due-tick t :interval n :last-result ...}
 :spawn {:evidence-window [...] :candidates ... :rejected ...}
 :stats {:spawns n :splits n :merges n :interrupts n :relabels n
         :dormant-ticks {level n} :events-processed n}
 :telemetry {...}}                 ; derived/updated summary block (read-only view)
```

**Config defaults (all validated, merged over defaults):**

```
{:enabled? true (presence of :hierarchy block enables; default runtime off)
 :max-levels 4
 :max-degree 8
 :max-basins 8
 :min-basin-size 2
 :min-clusters 2 :max-clusters 8
 :min-timescale-separation 1.5
 :min-dwell-ratio 0.75 :max-boundary-flux 0.25
 :min-edge-count 1 :likelihood-tau 1
 :prior 1.0 :forget 0.99
 :duration-prior {:shape 1.0 :rate 1.0}
 :duration-discount-mode :expected   ; :expected | :mean
 :duration-cost-mode :mean           ; :mean | :none
 :consolidation-interval 64
 :min-evidence-observations 20
 :partition-hysteresis {:cadences 2 :min-overlap 0.5}
 :spawn-min-evidence 20 :spawn-max-levels 4
 :interrupt-quantile 2.0             ; mu + 2 sigma
 :hindsight-weight 1.0
 :top-down {:base-precision 1.0
            :target-weight 1.0
            :portal-weight 0.5
            :critical-drive 0.75
            :floor-cap 1.0
            :urgency-scale 1.0
            :surprise-scale 1.0
            :margin-scale 1.0
            :confidence-mode :margin-visits}
 :goal-block-width 64
 :goal-active-bits 4
 :max-events 128
 :event-log-max 256}
```

Exact config keys used by `e7h.2`–`e7h.7` may be split across module option maps
as long as defaults/validation/semantics match this table and defaults remain
off at the runtime rollout flag. Config validation rejects malformed types,
negative/non-finite values, invalid `max-degree`/`max-levels`, and invalid
discount/cost modes.

## 4. EFE extensions (`holon.agent.efe`, `e7h.4`)

Backwards-compatible opts; when new opts are absent, existing return maps,
scores, keys and behavior are byte-identical (no extra keys, no RNG drift).

### 4.1 Duration-aware planning

New optional EFE opts:
- `:action-durations` (per action/option): scalar `tau >= 1`, map
  action->tau, or map action->duration metadata map
  `{:mean .. :variance .. :shape .. :rate .. :prior-shape .. :prior-rate}`
  (Gamma-Poisson node metadata). Validate finite/tau >= 1.
- `:duration-discount-mode` `:expected` (default when metadata/rates present)
  or `:mean`; `:duration-cost-mode` `:mean` (default) or `:none`;
  `:duration-cost-weight` default 1.0.
- `:continuation-discount` per-step computed: deterministic/mean duration ->
  `gamma^tau`; Gamma metadata/`:expected` -> exact
  `gamma * (b/(b+1-gamma))^a`; `:mean` mode -> `gamma^(1+a/b)`. Absent
  duration = 1 -> continuation discount `gamma` (existing behavior).
- Action/drive cost term becomes `(* cost-weight duration-cost)` where
  `duration-cost = cost * (tau_effective)` for `:mean` cost mode (`tau=1`
  unchanged); expose `:terms :expected-duration :duration-discount
  :duration-cost` when duration opts are present (omit when absent for
  byte-parity). Rollout beam accumulates `total += discount-product *
  step-total-efe` and updates `discount-product *= duration-discount` (instead
  of naive `gamma^depth`); `horizon`/`beam-width` remain option-step counts;
  traces include per-step `:duration`/`:duration-discount`; `:evaluated-steps`
  deterministic/tie-broken as before.

### 4.2 Precision-weighted top-down state prior

New optional EFE opts:
- `:state-prior`: map state-index->potential or sequential vector `V_top` of
  length `S` (missing/non-listed states default 0), finite numbers; positive
  = preferred. `:state-prior-precision` `pi_top >= 0` finite (required if
  prior given; default 0 if absent); optional `:state-prior-map-fn`? (not
  needed; helper computes V from portal/target).
- Term at each step: `b_next` is the post-action next-state belief; `top-down =
  -pi_top * sum_{s'} b_next(s') * V_top(s')`. Add to `total-efe` (and
  `:terms :top-down` plus optionally `:terms :state-prior-scalar =
  dot(b_next,V_top)`), not to latent risk/ambiguity decomposition; expose in
  step/rollout terms/traces and total-efe; no double count with outcome
  preferences. Attenuation is caller-supplied precision (`pi_eff` computed by
  coordinator/goals helper) or helper `attenuate-top-down-precision` in
  `holon.agent.hierarchy`/goals.
- Validation rejects negative/non-finite precision, wrong-length vector,
  non-finite potentials; zero precision adds exactly 0 and leaves scores
  unchanged; omitted option leaves output unchanged.

### 4.3 Sign/units check

`V_top` in nats (log-preference utility where higher preferred), `b_next`
probability simplex, `pi_top` dimensionless precision. EFE terms remain in
nats; positive pragmatic-cost/risk/cost/intrinsic-penalty increase EFE (worse)
and info-gain/positive potential reduce EFE (better). `top-down` reduces EFE
for preferred states; no sign flip/double counting.

### 4.4 Gamma-Poisson helpers (`semimarkov`)

Expose public helpers: `duration-node` constructor, `update-duration`,
`forget-duration`, `shock-duration`, `merge-durations`, `duration-mean`,
`duration-variance`, `duration-predictive-mean`, `duration-predictive-variance`,
`duration-upper-bound` (`ceil(mu + quantile*sigma)`, default quantile 2.0),
`duration-discount` (`E[gamma^tau]` exact shifted NB / deterministic mode),
`duration-cost`. Analytic tests cover exact formulas across updates, forgetting
and merging.

### 4.5 Attenuation helper

`attenuate-top-down-precision` consumes `:precision-raw pi_top` plus local
`drive-features` (or explicit urgency/floor-proximity/total-drive maps) and
surprise:
```
smoothstep(x) = x<=0 -> 1, x>=1 -> 0?  (smooth factor = 1 - smoothstep01(x))
gate = (1 - s(total-drive / critical-drive))
     * (1 - s(max floor-proximity / floor-cap))
     * (1 - s(max urgency / urgency-scale))
     * exp(-surprise / surprise-scale)
pi_eff = max(0, pi_top) * gate
```
with `s(x)=clamp01(x)^2*(3-2*clamp01(x))` (smoothstep), defaults in §3.4.
Return `{:precision pi_eff :gate gate :components {...} :raw pi_top}`.
At critical drive / extreme floor proximity / large urgency gate→0 smoothly;
as inputs fall gate→1. Caller/coordinator applies selected-option confidence
factor separately (`:margin-visits` default: `m/(m+margin-scale) *
visits/(visits+1)`, clamped `[0,1]`).

## 5. Stage placement, event clock and runtime integration (`e7h.5`–`e7h.7`)

Runtime config opt-in:
```
{:hierarchy {:enabled? true ...config defaults...}}
```
When absent/nil/false: no hierarchy state block, no hierarchy stage, no goal
blocks added to descriptor/feature space, decision/EFE/TM/habitual calls are
identical to current runtime, telemetry unchanged; existing runtime tests and
C0 remain byte-identical.

When enabled, hierarchy is part of the single loop:

1. `make-runtime`: validate hierarchy config; build optional goal block
   descriptor(s) into the shared feature-space/HTM apical width contract
   (descriptor blocks e.g. `:goal/level-0`… up to configured levels, modality
   `:goal`, width `:goal-block-width`; feature-space adds matching blocks if
   using observation feature space; no domain tokens); initialize
   coordinator with level 0 bound to runtime's grounding registry/outcome
   schema/shared action-space and action-model options, plus no higher
   levels until spawn criteria fire; initialize stable goal ID registry,
   event clock and empty top-down signal. State includes `:hierarchy`
   coordinator map, validated by `sm/validate-state` (optional integrated key
   when present, schema-version check, deterministic errors). Snapshot/restore
   clone it via `arrays/clone-value`; reset rebuilds from config; `:validate?`
   debug flag gates full validation exactly as `holon-7cl.11`.
2. Existing stage order remains: perceive/fuse -> SP -> TM `activate-step`
   (uses previous apical input stored in TM) -> scope -> regions/belief ->
   decision -> act -> learn -> grounding update -> **hierarchy stage** ->
   efference-copy (TM `depolarize-step`) -> telemetry. The hierarchy stage
   runs before `:efference-copy` so any boundary/option change this tick feeds
   the updated goal SDR into TM depolarization and the next decision; the
   selected primitive action does not change the TM/efference order
   (`holon-7cl.1`).
3. **Decision integration (bias-not-override):** the hierarchy stage stores
   the top-down signal for the next tick in `:hierarchy :top-down`; runtime
   `standard-decision` reads it and merges into EFE opts
   `:state-prior` (sparse potential over the lower-level action-model state
   indices mapped via grounding registry) and
   `:state-prior-precision` = `precision-effective` (raw precision *
   selected-option confidence * local attenuation gate computed from current
   `drive-features`/urgency/floor-proximity/surprise). Available goal/option
   SDR bits are exposed in `ctx` and included by `standard-joint-sdr` in a
   `:goal`/`:goal*` modality block via the shared descriptor; the lower-level
   `decision/decide` still combines EFE + habitual + arbiter + skill over
   candidate primitive actions in the shared action space. No coordinator
   code ever returns or injects a primitive action in place of the decision.
4. **TM apical/goal context:** runtime `:efference-copy` standard
   collaborator passes `:apical-input` = active goal/option SDR bits (each
   option code uses `goal-active-bits` bits strided by active-bits in the goal
   block; mapped to the configured TM `:apical-input-size` with per-level
   offsets of the full `goal-block-width` modulo apical width, empty when no
   active goal or hierarchy off) to `tm/depolarize-step` alongside selected
   action SDR. TM uses dedicated `:apical-activation-threshold` (default 3)
   and `:apical-min-threshold` (default 2) separate from basal thresholds so
   4-bit option encodings can match/activate apical segments; older params
   without those keys fall back to basal thresholds. Next tick's
   `activate-step` uses the stored `:prev-apical-input` for apical
   tiebreak/context; tests verify apical goal context changes prediction/
   winner cells on ambiguous cues without an action-lag regression.
5. **Habitual Q(lambda):** goal/option block is part of the habitual
   `joint-sdr` phi (via shared descriptor feature indices), so existing
   `habitual/learn` Q(lambda) updates option-conditioned weights/traces each
   tick; persistence/checkpoint/episode behavior unchanged. Existing
   `decision/combine-proposals` shifts from deliberative EFE to habitual fast
   weights as the habitual prior warms up and gets sharper; the entropy of the
   plan does not weigh in; no silent default changes for non-hierarchy runs.
   Telemetry exposes habitual confidence/proposal and active goal SDR.
6. **Agenda/attention/curiosity/credit:** top-level goal/option concern can
   enter the existing agenda as a candidate (`:id :hierarchy/goal` or
   `[:option option-id]` with score/confidence/magnitude from level EFE
   margin or unresolved drive residual), participates in agenda focus and
   focus gating via goal block matching, and attention may include goal
   option bits; hierarchy uses the same credited reward/drive-delta/outcome
   schema/curiosity uncertainty/parameter novelty primitives (no parallel
   credit/motivation stack). Telemetry reports hierarchy channels alongside
   existing credit channels.
7. **Event clock and boundaries:** hierarchy stage increments primitive tick;
   detects boundary crossing from grounded transition/region state changes
   (`grounding` registry state IDs, pending transition `state`/
   `next-state`/region transitions, `state-id`/`next-state-id` hooks) and
   maps through current basin mapping. Only on boundary crossing, option/
   subgoal completion, terminal, shock or interrupt does the coordinator
   process events bottom-up, bubble crossings upward deterministically (one
   runtime step can process multiple levels; bounded `:max-events`), tick the
   higher level, aggregate sojourn reward/outcome/deltas, update semi-Markov
   transition/outcome/portal/duration counts, select a new option via
   duration-aware EFE on higher level, and compute the new top-down
   potential/precision. Dormant levels do no EFE/update work per frame; tests
   assert near-zero per-tick work/counters. Level-0 actions remain the
   primitive shared action space; level `l>0` options are only stay/reach
   relational options over level `l-1` basins, degree <= `:max-degree`.
8. **Option selection/top-down projection:** at level `l`, given current
   basin `u` and selected option `reach(v)` (or stay), construct `V_top` over
   level `l-1` microstates as
   `target-weight * 1[basin(micro)=v] + portal-weight * P_portal(u->v)(micro)`
   (sparse, normalized portal probabilities; units nats utility); raw
   precision = `base-precision * confidence-factor(level EFE margin/visits)`;
   effective precision = raw * local attenuation gate (computed from current
   drive-features at runtime and refreshed every step, so threat response is
   immediate even while option persists). Top-down signal persists between
   events and updates as the option changes. Level `l` semi-Markov EFE uses
   the shared EFE duration/top-down extensions with outcome utilities from
   shared grounding needs/outcome schema and parameter novelty from sparse
   option rows; option choices remain deterministic with stable tie-break.
9. **Termination/interrupts/hindsight/consolidation (`e7h.6`):** reach(v)
   terminates on entering basin v (success) or on interrupt; stay terminates
   on any boundary crossing or interrupt. Timeout interrupt when elapsed
   sojourn exceeds duration node upper bound `mu + 2 sigma` (or configurable
   quantile); shock interrupt when shared lower-level region/belief CUSUM or
   drive/TD residual detector flags a generic shock (reuse existing shock
   state/hook rather than duplicate detector). On interrupt, record intended
   failed transition/outcome/duration + failure/damage stats, terminate,
   replan; bounded retry/no infinite loop (stay/replan forced, cooldown). On
   termination with unexpected exit basin `w != v`, apply the intended update
   and hindsight relabel semantics of §2.5; portals recorded from last
   microstate before crossing. Consolidation runs only every
   `:consolidation-interval` ticks (or explicit trigger), repartitions current
   top level, evaluates spawn criteria (diameter > horizon, metastable
   timescale separation, sustained unresolved drive/critic residual) with
   min-evidence/hysteresis/max-levels, transfers counts/portals/durations/
   options via grounding transfer descriptors, and emits telemetry. Spawned
   level is uniform DecisionLevel; flat bandit/reactive graphs produce no
   spawn.
10. **Telemetry:** derived from current state snapshot (no parallel counters),
    nested `:hierarchy` summary in `telemetry` includes enabled/level count,
    active basins/options per level, goal SDR bits, top-down V support/
    precision raw/effective/attenuation components, dormant tick counts,
    event/clock counts, EFE margin/confidence, spawns/splits/merges/
    interrupts/relabels/consolidations, failures/damage, goal ID registry
    capacity, and habitual confidence/proposal info when enabled. Default-off
    telemetry remains unchanged.

## 6. Validation, snapshot and invariants

- `sm/validate-state` adds an optional `:hierarchy` integrated-state check
  (schema-version 1, coordinator/DecisionLevel/model/partition/duration/
  portal invariants, bounded sizes, finite numbers, stable IDs); only checked
  when present. Runtime `:validate?` debug flag (alias `:validate-state?`,
  default false) continues to gate full validation as `holon-7cl.11`;
  cheap observation/contract checks always run. Invalid hierarchy configs or
  collaborator results throw deterministic `:error :invalid-hierarchy` /
  `:invalid-semimarkov` / `:invalid-metastable` / `:invalid-efe-input` data.
- Snapshot/restore: all hierarchy maps are pure EDN-safe values; coordinator
  state lives in runtime state and is deep-cloned by existing snapshot/restore
  (`arrays/clone-value` covers plain maps/vectors; no mutable arrays/atoms/
  caches in hierarchy state). Graph/spectral computation uses pure functions
  with deterministic seeds/tie-breaks; no RNG state is added/changed by
  hierarchy, so snapshot/restore/reset/replay equality includes hierarchy.
- Reset: rebuilds fresh coordinator/levels from preserved config, fresh goal
  ID registry/event queue/top-down signals and keeps deterministic behavior.
- Default-off: runtime with no `:hierarchy` config has no hierarchy state key,
  no new descriptor blocks/features, no extra stages/calls/telemetry and
  identical old snapshots/behavior; engine defaults untouched. C0 and
  accepted Doom artifacts remain byte-identical.

### 6.1 Implementation map and evidence

- **Coordinator and levels:** `holon.agent.hierarchy` is the facade;
  `hierarchy-levels` builds uniform primitive/relational `DecisionLevel`s with
  shared outcome schema, registry, identity/partition basin maps and sparse
  semi-Markov model; `hierarchy-model` holds shared basin/option indexing;
  `hierarchy-planner` and `hierarchy-option-planning` score/select relational
  stay/reach options through a duration-aware option-aware EFE rollout over
  sparse state-dependent per-(basin, option) rows (transitions, outcomes,
  durations, failure/damage and parameter novelty). Continuation planning
  visits each reachable basin with that basin's own local options and
  keeps root candidate indices mapped to the current basin's option list,
  without a dense A*S*S action model or dummy continuation self/zero rows;
  `efe-math` shares predictive step math with the dense EFE rollout path.
  `hierarchy-risk` adds bounded posterior failure-rate and normalized
  expected-damage risk penalties (`:failure-risk-weight`,
  `:damage-risk-weight`, default 1, zero disables) to step EFE totals/terms
  and selection/telemetry metadata; top-down state priors align to basin
  state indices.
- **Event clock/sojourn:** `hierarchy-stage` accumulates primitive reward,
  need-deltas, events and damage per level, bubbles lower-level sojourn
  summaries on boundary crossings and interrupts only (higher levels are not
  touched on routine frames), records option-termination events with elapsed
  primitive tick duration, encoded shared-schema outcome, portal exit
  microstate and failure/relabel metadata, and keeps bounded deterministic
  event logs/clock counters.
  Dormant ticks are counted without planning/update work. Terminal frames
  reset episode-transient level current/confidence/cache/active/top-down
  state while preserving learned semi-Markov models/options/durations/
  portals/counters/goal IDs/config. Runtime prepares the fresh episode levels
  before the first decision of the new episode so step 0 receives a top-down
  prior, and the first pipeline step records only the fresh-state transition
  in the partitioner (never a stale cross-episode edge, phantom boundary
  crossing or portal update); direct stage episode-start frames likewise
  reinitialize levels top-down without a stale edge, and runtime clears
  grounding `:current-id` on terminal soft reset. Multi-level boundaries
  and interrupts cascade top-down (update all affected levels, replan from
  the highest affected parent down with fresh top-down priors) while
  selection preserves the highest active top-level/option.
- **Consolidation/spawning/interrupts/hindsight:** `hierarchy-consolidation`
  maintains the sustained-residual evidence window and archive-retired-goal
  helpers. It evaluates
  spawn only on the slow consolidation cadence (sustained residual window,
  transition evidence count, graph diameter > level horizon, timescale/dwell/
  flux partition, hysteresis cadences, max-levels/spawn-max-levels caps), seeds
  spawned levels with aggregated stay/reach transition counts, real lower
  outcome counts distributed proportionally by mapped transition targets (no
  fabricated uniform rows), duration nodes left at the configured prior
  (unseeded) and observations consistent with transition mass so selection
  leaves fallback and does not tie/stay-lock, plus portal exits, and
  repartitions top levels; terminal episode close maps and bubbles basin and
  sojourn summaries level-by-level so Level2+ target reaches score success;
  resync archives retired Level2+ option goals and clears stale goal SDRs; `hierarchy-transfer` routes counts, outcomes,
  failures/damage, durations, portals and options through metastable split/
  merge/birth descriptors preserving unaffected rows and stable survivor IDs.
  The visit under way goes on in the repartitioned level: its start tick, what
  was accumulated, and the option with its confidence if that leads from the
  basin the agent is in now. A spawned level counts its first visit from when
  the agent came to the basin below.
  `hierarchy-interrupts` advances the shared two-sided CUSUM detector from
  explicit shock flags/residuals (runtime also detects new region-shock state),
  checks the Gamma-Poisson duration upper bound, records failed self-transition/
  outcome/duration and failure/damage stats on interrupts, skips interrupt
  checks for options selected on the current tick (elapsed sojourn 0),
  replans once, and
  applies separate weighted hindsight relabeling to the achieved-basin option
  with intended failure stats kept distinct. Failed option/boundary updates
  decay each row once (shared `semimarkov-failure` helper), timeouts apply
  only to reach options, and `ensure-reach-option` skips new targets at
  max-degree instead of evicting learned options. Level1 repartitioning clears
  stale level/coordinator top-down/EFE caches, refreshes active metadata,
  and `hierarchy-sync` resyncs Level2+ partitions/models/options/portals/
  adjacency/current micros via transfer maps (new split basins map into
  existing parent basins, merged basins prune retired IDs, additive portal
  merge and exit remapping, idempotent repeated sync). The metastable
  partitioner separates active `:max-basins` from bounded cumulative ID
  capacity (optional `:max-basin-ids` hard bound with `:registry-capacity`
  rejection), sums portal-transfer counts additively, and computes
  disconnected-component spectral gap/timescale separation so disconnected
  weak components can spawn.
- **Runtime/TM/habitual/agenda/attention:** `hierarchy-runtime` owns the opt-in
  config block and collaborator attachment, merges top-down EFE opts with
  current drive/surprise attenuation in `standard-decision`, maps runtime
  shock/residual signals (including persistent region channel-calibration
  shock transitions), passes coordinator config to top-down EFE opts so
  decision precision matches coordinator attenuation/telemetry, and falls
  back to the level0 outcome schema for needs-derived preferences when
  runtime grounding is absent; attaches hierarchy/habitual telemetry. When
  enabled, `make-runtime` appends per-level `:goal/level-0`…
  `:goal/level-<max-levels>` blocks (width `:goal-block-width`, modality
  `:goal`) to shared descriptor and observation feature space, widens initial
  habitual/arbiter feature widths, and indexes active option SDRs into
  joint SDR/phi so Q(lambda) learns option-conditioned features. Efference copy
  maps active goal SDR bits into the configured TM `:apical-input-size` before
  `tm/depolarize-step` without changing the closed-loop stage order. Agenda
  adds a `:hierarchy/goal` concern (confidence/margin/residual fields) through
  the existing agenda-candidates path; attention receives goal/option salience
  items and focus gating matches goal blocks. Goal ID slots are stable across
  snapshot/restore and option birth/split/merge (retired slots archived, never
  reused; overflow uses bounded stable-hash projection).
- **Validation/snapshot:** `hierarchy-validation` is dependency-light
  (config defaults/validation, coordinator/DecisionLevel/model/partition/
  duration/portal/event/goal/CUSUM-shock invariants); `holon.sensorimotor/
  validate-state` checks optional `:hierarchy`. Runtime snapshot/restore uses
  existing deep cloning; reset rebuilds a fresh coordinator from preserved
  config. All hierarchy state is EDN-safe with bounded logs/option degree/
  windows.

## 7. TDD test matrix for subsequent tasks

Every child writes failing tests first, uses synthetic generic graph/environments
(no Doom tokens), tests validation/default-off/EDN snapshot parity, and adds
integration tests for the user integration requirements. No unconditional
wall-clock assertions; any perf probes stay opt-in (`HOLON_PERF_ASSERT=1`).

### `e7h.2` semimarkov model
Status: module landed at `02535d6` (design doc `9c5b362`), quality-cleaned in
`5c3e2f0`, and hardened by review-4 `sf8.1`/`sf8.2` (`8d3ce37`, `99bacf3`);
verified in the review-4 clean archive before resuming `e7h.3`.
- construction/validation: schema, indices, outcome O, prior/forget bounds,
  invalid option/state/outcome/tau/precision rejected deterministically.
- sparse bounded storage: only visited `(state, option)` rows/portal keys;
  degree cap/stable local option ordering; no dense `A*S*S` allocation.
- Dirichlet transition/outcome predictive math against analytic counts/prior,
  prior/unseen targets, row-scoped forget and shock discount, combine/merge.
- portal update/normalization/forgetting/shock/merge/query sums=1 and sparse
  exit microstates.
- Gamma-Poisson analytic posterior/predictive mean/variance across updates,
  shifting `tau>=1`, forgetting/merge/shock, upper bound `mu+2sigma`, exact
  `E[gamma^tau]` vs mean approximation.
- snapshot/restore EDN roundtrip, schema validation, invalid roundtrip errors;
  no wall-clock assertions.


### Review-4 foundation notes (`holon-sf8`)

- Semi-Markov row failure/damage decay and capped/reindexed/pruned merge
  semantics above are now part of the model contract consumed by `e7h.3+`.
- EFE continuation beam strips root `:intrinsic-bonus` so depth>0 relies on
  model information gain/parameter novelty; hierarchy duration/top-down EFE
  extensions must preserve that root-only intrinsic anchoring.
- Habitual sparse weights update only traced entries in O(|traces|) with
  untouched rows shared and validation at `habitual/validate`/`snapshot`/
  `restore`; hierarchy goal-conditioned Q usage persists validated snapshots.
- Runtime terminal soft reset clears `:prev-need-values {}`; agenda floor
  expiry covers active/pending and stale survival-gated curiosity resolves
  with cooldown, so hierarchy concerns cannot park active at zero score.

### `e7h.3` metastable partitioner / graph helper
Status: implemented at `915f60b`; clean-verified in the e7h.8 archive.
- synthetic two-room/doorway bottleneck -> 2+ stable basins with clear
  spectral separation, portal distributions over exit microstates, sums=1.
- nested corridor graph -> multi-cluster hierarchy and cluster-count selection
  from implied-timescale gap (`t_i=-tau/ln|lambda_i|`).
- flat bandit/complete/reactive graph -> `:flat`/no spurious partition or
  spawn signal; disconnected/isolated states and noisy/missing edges handled.
- deterministic repeated runs/stable canonical IDs and tie-breaks; no hidden
  RNG/atoms.
- split/merge hysteresis across consolidation cadence; grounding registry
  birth/split/merge bounds and transfer descriptors for counts/portals/
  durations; snapshot parity.

### `e7h.4` EFE extensions
Status: implemented at `c32ec7c`; clean-verified in the e7h.8 archive.
- absent new options: byte-for-byte/behavioral parity with baseline outputs;
  duration=1 parity; top-down zero precision neutral.
- deterministic/mean duration: closed-form discount/value/cost; Gamma nodes
  exact `E[gamma^tau]`; longer durations reduce continuation discount and
  increase duration-scaled cost; beam/rollout deterministic and horizon still
  meaningful.
- top-down prior shifts selection toward high-potential target states;
  sign/units test positive potential reduces EFE; attenuated precision lets
  local threat preference override and recovers when threat clears; zero
  action cost does not kill intrinsic term (coordinate 7cl.8).
- invalid/negative precision/duration errors; step/rollout term telemetry
  includes duration/top-down keys only when supplied.

### `e7h.5` coordinator, event clock, runtime integration
Status: implemented at `e6a64b8`; clean-verified in the e7h.8 archive (includes
metastable observe-transition cadence consolidation bug fix).
- synthetic generic two-room/corridor grid adapter (no Doom tokens): level-1
  basin discovery/option steering over >horizon paths; higher level dormant
  until boundary crossing, event cause telemetry, multi-crossing bubbling in
  one step bounded/deterministic.
- bias-not-override: higher-level selected option projects sparse top-down
  V_top/precision into lower EFE (and goal SDR into habitual joint features);
  lower decision still selects primitive action over shared action space;
  no collaborator returns/injects primitive actions on hierarchy's behalf.
- local override/resume: high local urgency/floor-proximity/critical-drive or
  surprise smoothly lowers effective precision (gate→0), local threat
  preference chooses safety action, then after threat clears gate recovers and
  higher-level bias resumes; no hard mode switch.
- sojourn aggregation/update: boundary crossing/option termination updates
  semi-Markov transition/outcome/duration/portal counts with shared grounding
  outcome schema; lower-level Bayesian action beliefs/grounding/regions keep
  updating under top-down bias and outcomes bubble up.
- runtime snapshot/restore/reset determinism including hierarchy, event queue,
  top-down signal, goal IDs; `:validate?` validation path; default-off runtime
  regression (no extra state/behavior).

### `e7h.6` spawning, consolidation, interrupts, hindsight
Status: implemented at `e4f900b`; clean-verified in the e7h.8 archive.
- emergent multi-level spawn on synthetic two-room/corridor graph: diameter >
  horizon + timescale separation + sustained unresolved drive/critic residual;
  spawned level uniform and shares schema/descriptors; flat bandit/reactive
  no spawn; min-evidence/hysteresis/max-levels prevent thrash.
- timeout interrupt at `mu+2sigma` on blocked/locked corridor; CUSUM shock
  interrupt on regime shock; failed self-transition/damage recorded; replan
  bounded (no infinite loop); alternative route found.
- hindsight relabeling: intended reach(v) ending at w records intended
  transition/outcome/duration + failure/damage; separate relabeled reach(w)
  counts update once per row (no double count); later planning reflects
  achieved connectivity; single exploratory pass maps connectivity graph;
  stationarity caveat tests intended vs relabeled stats distinct.
- consolidation splits/merges with grounding transfer preserving counts/
  portals/durations/options/stability; telemetry spawns/interrupts/relabels/
  consolidations; snapshot roundtrip.

### `e7h.7` apical TM, goal-conditioned habitual, attention/agenda
Status: implemented at `87a1347`; clean-verified in the e7h.8 archive.
- goal/option descriptor block stability/bounds/goal ID registry across
  birth/split/merge; sparse SDR encoding, snapshot/restore parity; default-off
  descriptor unchanged.
- TM apical input: active goal/option SDR changes predicted/winner cells on
  ambiguous cues; no action-lag regression (holon-7cl.1 order preserved);
  TM learning persists across identical cues with different goals.
- goal-conditioned habitual: option block in joint SDR; repeated
  option-conditioned routes compile into Q(lambda) weights; proposal/decision
  shifts from EFE to habitual as the habitual prior gets sharper; weights
  reuse existing combine; snapshot/episode
  persistence; experience improves future actions in both Bayesian EFE and
  habitual channels.
- attention/agenda: top-level option/goal concern ranks/focuses and focus
  gating applies consistently via goal block; telemetry includes active
  option/goal SDR/habitual confidence; credit/curiosity/agenda shared, no
  duplicate stack.

### `e7h.8` final docs/verification
Status: final docs and refreshed quality baseline committed immediately after
`87a1347`; clean-archive verification at `87a1347` with the refreshed baseline
passed (engine 817/202,806; bench 42/2,832; Doom unit 88/3,672; Doom full
98/3,714; quality selftest 15/76; quality gate PASS zero deltas; C0 PASS 20/20
with byte-identical summary/rows/calibration artifacts).
- update this document status/contract/evidence, architecture contract,
  quality baseline review; deduplicate shared helpers; quality gate zero
  deltas; clean-archive verification of engine, bench, Doom unit/full,
  quality selftest/gate, C0 PASS byte-identical artifacts; default-off
  hierarchy preserves prior behavior and opt-in synthetic hierarchy tests
  pass; accepted artifacts/parked S1b-2 untouched; bead evidence/commits.

## 7. Review-5 batch (`holon-907`): planning/runtime hardening

This batch closes the review-5 findings without changing engine defaults,
domain-generic layout or accepted v5/v5-post-remediation/tuning-r1/S1b-2
artifacts. Hierarchy remains opt-in/default-off.

- **Multi-hop option-aware planning & risk (`907.1` `5f2ba10`, `907.2`
  `db5cbcb`):** `hierarchy-option-planning` replaces the dense source-only
  option-action model with sparse state-dependent per-(basin, option) rows;
  continuation planning evaluates each reachable basin's own local options
  with real transitions/outcomes/durations/portals/novelty, no dummy
  continuation rows/dense A*S*S tensor, and preserves root index mapping.
  `hierarchy-model` shares basin/option indexing, `efe-math` shares EFE
  predictive step math (`step-efe-predictive`) with default dense rollout
  unchanged, and `hierarchy-risk` adds bounded failure/damage risk penalties
  with configurable weights and EFE selection/telemetry exposure.
- **Terminal episode reset (`907.3` `a426d25`):** terminal frames reset
  transient level current/confidence/cache/active/top-down/goal-SDR state
  while preserving learned models/options/durations/portals/counters/goal
  IDs/config; fresh episode frames initialize levels from the new state
  without phantom partitioner/boundary/portal transitions, runtime clears
  grounding `:current-id`, and prev-state fallback prefers fresh observations.
- **Runtime wiring (`907.4` `e02b067`):** persistent region
  channel-calibration shock transitions feed hierarchy shock/CUSUM/interrupts;
  the former runtime `decision-opts`/`merge-decision-opts` helpers copied
  coordinator top-down attenuation into EFE options (removed in the Stage 5b
  cutover; the hierarchy planner's persisted top-down potential/refresh remains
  for internal option planning, while runtime decisions consume the unified
  control channel's `Pi_ctrl` state prior); `prefs-for` falls back to the
  level0 outcome schema for needs-derived preferences when grounding is
  absent.
- **Top-down cascade & active level (`907.5` `34b66b4`):** boundary and
  interrupt replans update affected levels then select descending from the
  highest affected parent so lower levels observe fresh top-down priors;
  selection preserves the highest active top-level/option and keeps
  telemetry/agenda/attention stable while higher levels are active.
- **Partition sync (`907.6` `9c49dd6`):** Level1 split/merge clears stale
  cache/top-down references and `hierarchy-sync` projects Level2+ mappings,
  transfers sparse models with explicit basin maps, remaps portal exits,
  preserves valid current options/goal slots, validates and is idempotent on
  repeated identical sync.
- **Interrupt edge fixes (`907.7` `470a467`):** `semimarkov-failure`
  applies a single row decay for failed option/boundary updates (standalone
  `record-failure`/`observe-option` semantics unchanged); duration timeouts
  apply only to reach options; max-degree unexpected exits skip new targets
  rather than evicting learned options.
- **Metastable edge fixes (`907.8` `6039e81`):** partitioner active cap
  (`:max-basins`) separated from bounded cumulative registry capacity
  (optional `:max-basin-ids` hard bound); additive portal transfer sums on
  merged pairs with exit keys preserved; disconnected weak components report
  positive spectral gap and strong timescale separation and can spawn.
- **Domain-neutrality scrub & guard (`907.10` `5dcb956`):** engine source
  comments/docstrings, hierarchy/sensorimotor docs and tests use generic
  reward/need/episode/terminal/fresh-episode terminology; layout guard rejects
  game/adapter tokens, env-state keywords and death/spawn-frame phrases while
  allowing generic region `:death`, hierarchy `:spawn` and system
  health-assessment terminology.
- **Tests and verification:** `hierarchy-planner-test`,
  `hierarchy-interrupts-test`, expanded `hierarchy-test`/
  `hierarchy-consolidation-test`/`metastable-test`/`runtime-test` and layout
  guard tests; clean-archive verification at source commit `6a81642` with
  refreshed baseline (`3f97452e...`): engine **843 / 203,140**, bench
  **42 / 2,832**, Doom unit **88 / 3,672**, Doom full+sidecar **98 / 3,714**,
  quality selftest **15 / 76**, clean quality gate PASS zero deltas, C0 PASS
  20/20 with `summary.edn`/`rows.edn`/`calibration.edn` byte-identical
  (`e13be9b2...`, `57600413...`, `f496e54e...`); provenance in
  `QUALITY-BASELINE-REVIEW.md`.

## 8. Review-6 batch (`holon-9vq`): hierarchy model preservation, costs, terminal learning, lifecycle

This batch closes the review-6 hierarchy findings without changing engine
defaults, domain-generic layout or accepted v5/v5-post-remediation/tuning-r1/
rfn/S1b-2 artifacts. Hierarchy remains opt-in/default-off.

- **Transfer/sync model preservation + single portal remap (`9vq.1`,
  `25fe2ad`):** `transferred-level-model` returns the old sparse model only
  when both `:micro->basin` and `:adjacency` match; membership shifts between
  existing basin IDs now run `transfer-model` instead of wiping counts/
  outcomes/durations/failures/damage to a fresh base model. In
  `hierarchy-sync`, higher-level portals are remapped once with lower-transfer
  when transferred from old-model portal rows; when old-model portals are
  empty, the already-projected base-model portals from the new partition are
  kept without a second exit remap.
- **Option costs read planning context (`9vq.2`, `485289b`):**
  `option-step-opts` unwraps `(:ctx ctx)` before `option-cost`, so `:costs`
  map/vector/scalar supplied by callers actually enter root/continuation EFE
  terms and option selection instead of always evaluating to zero.
- **Terminal learning, confidence preservation and terminal state (`9vq.3`,
  `f568ad3`):** terminal ticks accumulate final reward/need-deltas/events/
  damage, close active relational options into the sparse Semi-Markov model
  with outcome/duration/failure/damage (positive terminal damage records
  failure against the active option via the single-decay failed-option path),
  record a terminal termination event, then reset transient episode state.
  `:confidence`/`:visits` are preserved across episode boundaries so top-down
  precision matures across episodes. Runtime grounding `:last-grounded` keeps
  external `:state-id`/`:next-state-id`; `hierarchy-runtime/next-external-id`
  falls back to those after terminal `:current-id` clearing instead of
  `prev-external-id`. Fresh episode frames still skip phantom partitioner/
  boundary/portal transitions.
- **Goal-SDR sync on repartition (`9vq.4`, `79180d7`):** after option goal
  archiving in Level1 transfer and top-level repartition acceptance, the
  repartitioned level's `:goal-sdrs` block is refreshed from its current
  valid option (or cleared), so retired option bits stop broadcasting to TM
  apical input and goal feature blocks.
- **Cumulative registry capacity (`9vq.5`, `7657b48`):**
  `grounding/registry-capacity` shares cumulative basin-ID capacity
  (`:max-basin-ids` or max(4096, 64×`:max-basins`) headroom) between the
  metastable partitioner and all relational levels (including spawned/
  resynced levels), while active basins remain capped by `:max-basins`.
- **Chained initialization from Level1 (`9vq.6`, `01e8e57`):** when Level1
  starts from `:basin nil`, affected uninitialized higher levels initialize in
  a mapped chain and select top-down from the highest affected level so parent
  top-down priors apply immediately; already-initialized higher levels are not
  reset.
- **Tests and verification:** added/updated tests in `hierarchy-planner-test`,
  `hierarchy-consolidation-test`, `hierarchy-test`, `sensorimotor.runtime-test`
  covering membership-shift model preservation, single portal remap, option
  costs, terminal outcome/damage/sojourn learning, confidence/visits
  preservation, terminal external state, goal-SDR refresh, cumulative registry
  capacity and chained initialization. Clean-archive verification at source
  `d0a7adc` with refreshed baseline (`6b78f5b7...`): engine **848 / 203,186**,
  bench **42 / 2,832**, Doom unit **93 / 3,783**, Doom full+sidecar
  **103 / 3,825**, quality selftest **15 / 76**, quality gate PASS zero
  deltas, C0 PASS 20/20 with summary/rows/calibration byte-identical; accepted
  v5/v5-post-remediation/tuning-r1/rfn/hierarchy artifacts and parked S1b-2
  files untouched. Provenance is recorded in `QUALITY-BASELINE-REVIEW.md`.

## 9. Opt-in Doom adapter and separate evaluation (`holon-e7h.9`)

`e7h.9` stays entirely under `demos/doom`; engine code remains domain-generic
and default-off parity is unchanged.

- **Adapter (`0e8702c`):** `doom.hierarchy` wraps `doom.sensorimotor` runtime
  options with the fixed pre-registered config `{:enabled? true
  :min-basin-size 1}` merged over engine defaults, rebuilds TM with apical
  width 16 (goal block active bits 4 x max-levels 4) so goal SDRs enter TM
  apical context, and adds an opt-in episode-reset wrapper for a persistent
  runtime per scenario/seed (terminal soft reset preserves learned state;
  sidecar resets on the next episode first step). Default sensorimotor
  runtime/descriptor/telemetry and C0 parity are unchanged. Optional
  `:episode-reset?` and hierarchy config are adapter options only.
- **Evaluation protocol/runner (`c4cc21d`, report fix `dc51df4`, latency
  re-measure `ad6d6dd`):**
  `HIERARCHY-PREREGISTRATION.md` fixed before the controlled run; separate
  `:hierarchy` CLI (`doom.hierarchy-eval`/aggregate/report namespaces) runs
  shards/aggregate/latency, pools hierarchy diagnostics (levels, basins,
  options, spawn criteria/reasons, interrupts/causes, relabels, failures/
  damage, sojourn/durations/precision/confidence, habitual confidence/
  selectivity/agreement), compares paired seeds against frozen v5 controls
  and never modifies accepted artifacts. Committed artifacts are under
  `demos/doom/results/hierarchy/` (`ee3f22a`): 900 episodes (seeds 1-5 x 60 x
  basic/health_gathering/defend_the_center), source/shard commit `c4cc21d`.
- **Honest outcome:** level 1 emerged with 2 basins/4 relational options in
  5/5 health and defend seeds and 1/5 basic seeds (other basic seeds stayed
  single-state `:combat`); maximum level count 2 (no level-2 spawn; criteria
  rejected on diameter-within-horizon/evidence/residual); interrupts and
  timeouts occurred, relabels 0 (no unexpected-basin exits), precision and
  habitual confidence/selectivity reported; arm trails all frozen v5 controls
  on all scenarios, latency recorded, no tuning/adoption/default changes.
  Aggregate reproduction from clean archive `ee3f22a` is byte-identical; all
  15 committed shards also re-ran byte-identically in the clean archive.
  Details in `docs/DOOM-RESULTS.md` and `QUALITY-BASELINE-REVIEW.md`.

## 11. Active-inference hierarchy extensions (`holon-n4o`)

All hierarchy extensions are opt-in/default-off and keep the flat step-0
top-down projection, default preferences, and accepted artifacts unchanged.

- **Portal/potential diffusion:** `holon.agent.graph/diffuse-potential`
  backward-diffuses sparse potential over normalized transition `:rows` with
  Bellman max backup `V_{k+1}(s) = max(V0(s), decay * sum_t P(t|s) * V_k(t))`
  (bounded by `max V0`, so self-looping portals/targets cannot inflate
  geometrically; a state may have a row for each action, then the best of them
  counts), deterministic state ordering and validation (`:steps`
  non-negative integer, `:decay` in [0,1]); `steps=0` returns the input
  potential unchanged. `:top-down :portal-diffusion-steps` (default 0) and
  `:portal-diffusion-decay` (default 0.85) are validated by
  `hierarchy-validation`. `hierarchy-portal/graph-rows` builds one row per
  action from the action model at Level 1 (the partitioner counts, which do not
  tell actions apart, serve only a coordinator without one) and one per option
  from the child-level semi-Markov counts (`inference-control/empirical-rows`)
  for Level 2+, so Level2+ diffusion has edges over its child basins. The resulting sparse `V` is
  stored in the top-down map and `refresh-top-down`/`project-for-level` only
  re-index/re-attenuate it (no per-tick graph traversal).
- **Hierarchy preference/option EFE options:** grounding `:sojourn-cost-weight`
  subtracts `w` times multi-need post-move total drive (other needs held at
  current values, span-scaled `h2`) from every need outcome bin and is threaded
  through `hierarchy-runtime/prefs-for`; hierarchy config
  `:anti-dwell-weight`, `:anti-dwell-scale`, `:settle-weight` forward to option
  planning with `:anti-dwell-drive` from total drive; `:top-down
  :escape-drive-floor` preserves reach escape precision across refresh with
  persisted option `:kind` while keeping floor/urgency/surprise vetoes hard.
  Runtime make-runtime also forwards top-level `:anti-dwell-*`/`:settle-weight`
  and `:habitual-distill-*` keys into the merged config.
- **Evaluation plan:** on/off/random-exploration-placebo paired-seed sweeps
  use `holon.sweep/run-sweep` + `summarize-sweep` (see Stage 5 test and
  `SENSORIMOTOR-ARCHITECTURE.md`); existing accepted `hierarchy`/v5/C0
  artifacts are not regenerated or modified.
- **Review follow-up (`holon-33c`):** `.13` replaces additive Neumann portal
  diffusion with the Bellman max backup above; `.10` uses multi-need total
  drive for sojourn preference shaping and forwards top-level runtime
  anti-dwell/distill keys; `.4` closes deferred-grounding pending and current
  terminal hierarchy transitions in order. Post-active-inference cleanup
  `holon-k9t.2` forwards pending shock/residual fields, strips current-step
  shock keys/uses prior regions in pending hierarchy contexts, and gates
  current hierarchy execution on `defer-active?`. Defaults and accepted
  hierarchy/C0 artifacts remain unchanged.

## 10. Research references (URLs)

1. Sutton, Precup, Singh (1999). *Between MDPs and semi-MDPs: A Framework for
   Temporal Abstraction in Reinforcement Learning*. Artificial Intelligence
   112:181-211. <https://doi.org/10.1016/S0004-3702(99)00052-1>
2. Abel, Winder, desJardins, Littman (2019). *The Expected-Length Model of
   Options*. IJCAI 2019. <https://www.ijcai.org/proceedings/2019/270>
3. Harutyunyan, Vrancx, Hamel, Nowé, Precup (2019). *Per-Decision Option
   Discounting*. ICML 2019, PMLR 97. <http://proceedings.mlr.press/v97/harutyunyan19a.html>
4. Bacon, Precup (2015). *Learning and Planning with Timing Information in
   Markov Decision Processes*.
   <https://pierrelucbacon.com/bacon-2015-odm-rldm2015.pdf>; Bacon, Harb,
   Precup (2017). *The Option-Critic Architecture*. AAAI 2017.
   <https://arxiv.org/abs/1609.05140>
5. Lakshminarayanan, Krishnamurthy, Kumar, Ravindran (2016). *Option
   Discovery in Hierarchical Reinforcement Learning using Spatio-Temporal
   Clustering*. <https://arxiv.org/abs/1605.05359>
6. Machado, Bellemare, Bowling (2017). *A Laplacian Framework for Option
   Discovery in Reinforcement Learning*. ICML 2017, PMLR 70.
   <https://proceedings.mlr.press/v70/machado17a.html>
7. Nitskansky, Clein, Raveh (2025). *Building multiscale Markov state models
   by systematic mapping of temporal communities*. Bioinformatics.
   <https://pmc.ncbi.nlm.nih.gov/articles/PMC12797069/>
8. Xu, Yang, Li (2018). *Constructing Temporally Extended Actions through
   Incremental Community Detection*. Computational Intelligence and
   Neuroscience 2018:2085721. <https://pmc.ncbi.nlm.nih.gov/articles/PMC5937602/>
9. Pezzulo, Rigoli, Friston (2018). *Hierarchical Active Inference: A Theory
   of Motivated Control*. Trends in Cognitive Sciences 22(4):294-306.
   <https://doi.org/10.1016/j.tics.2018.01.009>
10. de Tinguy, Van de Maele, Verbelen, Dhoedt (2024). *Spatial and Temporal
    Hierarchy for Autonomous Navigation Using Active Inference in Minigrid
    Environment*. Entropy 26(1):83.
    <https://pmc.ncbi.nlm.nih.gov/articles/PMC11154534/>
11. Rangarajan et al. (2026). *Hierarchical Active Inference using Successor
    Representations*. <https://arxiv.org/abs/2604.15679>
12. Levy, Konidaris, Platt, Saenko (2019). *Learning Multi-Level Hierarchies
    with Hindsight*. ICLR 2019. <https://arxiv.org/abs/1712.00948>
13. Gürtler, Büchler, Martius (2021). *Hierarchical Reinforcement Learning
    with Timed Subgoals*. NeurIPS 2021. <https://arxiv.org/abs/2112.03100>
