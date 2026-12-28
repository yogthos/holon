# Unified sensorimotor architecture contract

Status: design guardrail for `holon-d50` (sensory layer), `holon-bwo`
(action-conditioned TM/HTM safety), `holon-hmf` (lattice/scope/unified/region
glue), `holon-tu2` (action-conditioned beliefs + recursive EFE), `holon-rfn`
(unified integration), and `holon-xlq` (contract + synthetic vertical slice).
Default-off: no existing engine defaults change. Doom tuning remains out of
scope; `tuning-r1` remains a pre-fix baseline only and Doom mapping/wiring
stays under `demos/doom` (`holon-rfn` and the opt-in hierarchy adapter/
evaluation in `holon-e7h.9`).

## 1. One shared representation

All layers consume the same descriptors and validated SDR pipeline rather
than layer-local feature maps or re-encodings.

- **Feature/block descriptor** (`holon.sensorimotor/feature-space-descriptor`):
  ordered disjoint blocks with `:id :kind (:bits|:scalar) :width :modality
  :offset`, total width `:n`, canonical `:block-order`, `:modalities` and
  `:modality-masks` bitsets over block positions. `observation-feature-descriptor`
  and `features-space->descriptor` convert canonical sensory observations and
  `holon.agent.features/make-space` spaces into the same descriptor shape.
  `holon.sensory/observation->feature-blocks` feeds `features/make-space`;
  `observation->features` validates/offsets SDR/scalar blocks with
  `features/encode-bits` / `encode-scalar` / `union`.
- **Action-space descriptor** (`holon.sensorimotor/action-space`): ordered
  action groups `{:id :actions :offset}` with total width `:n`; deterministic
  efference-copy SDR via `encode-action-sdr` (one disjoint multi-bit block
  per action, default 12 bits/action) and `decode-action-sdr`. Policy, Q actor, arbiter,
  habitual actor and TM action conditioning must use these indices/bits, not
  ad-hoc action one-hots.
- **SDR pipe** (`holon.sdr`): sorted, deduplicated, bounds-validated
  long-arrays everywhere (sensory blocks, SP active columns, TM active/winner/
  context, region/codespace observations, belief/EFE features, RL traces).
- **Observation schema v1** (`holon.sensorimotor/encode-observation`,
  `validate-observation`): wraps a canonical `holon.sensory` observation
  (blocks/SDRs/scalars/events/metadata/modality masks) plus
  `:previous-action` efference copy (`{:actions :sdr :width}`),
  `:needs`/`:drives` finite scalar maps, `:attention` focus map and optional
  `goals/drive-features` (`:needs`, `:drives`, `:total-drive`,
  `:log-preference`) used for drive blocks/decision prefs.
- **State schema v1** (`holon.sensorimotor/validate-state`): required
  whole-loop keys `:schema-version :step :observation :htm :regions :beliefs
  :decision :habitual :attention :credit :telemetry`, plus validated optional
  integration blocks `:need-values :drive-features :agenda :curiosity
  :curiosity-bonus :grounding :skill :credit-channels :credit-reward
  :hierarchy`. Each key is owned by exactly one stage below; integrated blocks
  are schema checked when present and are included in snapshot/restore/reset.
  The `:inference` block is created by every runtime (single path since the
  Stage 5b cutover; there is no `:inference-mode` switch or legacy decision
  path). Hierarchy-enabled goal-block widening is unchanged. See
  [HIERARCHICAL-INFERENCE-MODE.md](HIERARCHICAL-INFERENCE-MODE.md) for the
  emission/tree-BP/control-channel wiring, sparse caps, telemetry fields and
  held-out evaluation. The former scope-soft belief, scalar precision-attention
  module/`:precision-gain?`, heuristic runtime top-down merge opts and linear
  proposal-combination path were removed; `goals/attenuate-top-down-precision`
  remains the canonical safety gate inside `inference-control/control-precision`.

## 2. Closed-loop step path and state ownership

The canonical stage order is `holon.sensorimotor/closed-loop-stages`:

1. **Perceive** — adapter/sensory layer (`holon.sensory`): raw modality input ->
   canonical observation blocks/scalars/events/metadata/modality masks. Each
   adapter owns its state (`open`/`reset`/`close`), no hidden atoms in the
   loop path.
2. **Fuse** — `holon.sensory/make-pipeline` + `fuse-context` +
   `holon.sensorimotor/encode-observation`: sensor observations fused with
   previous-action efference copy, need/drive scalars, attention mask/focus
   and shared descriptors. One fused observation per step.
3. **Retinotopic SP** — spatial pooler over the shared feature blocks
   (active columns/minicolumn SDR, homeostatic/boost state) owns SP state; no
   duplicate sensory re-encoding.
4. **Action-conditioned TM** — `(sensory_t, previous_action_t) ->
   sensory_{t+1}` via action-conditioned basal context/pair memory; owns TM
   cells/segments/synapses, active/winner/context/predicted SDRs, surprise.
   Efference copy from stage 2 feeds the next step's prediction context.
5. **Region/codespace observation update** — mutually-exclusive/perceptual
   observation mask (observed vs inactive siblings, no zero-fill of
   unobserved regions) updates region discovery/codespace/state; owns region
   identities, codespace mapping, observation masks and split counters.
6. **Action-conditioned belief update** — per-region transition/outcome
   likelihoods `P(s',o|s,a)` with exponential forgetting and CUSUM/discounting
   of shock flags; owns stationary counts/beliefs and diagnostics.
7. **Decision** — recursive EFE rollout (2-5 steps, preference/goals +
   info-gain + risk/cost) plus habitual actor/Q/arbiter/skill proposals through
   the unified inference-policy log-linear posterior, selecting one shared
   action-space action. Every candidate is a real scored option; no
   inert/always-empty candidate maps. Owns decision head, rollout traces,
   arbiter state. Optional episodic retrieval runs after scope and before
   hierarchical inference. The host owns the episodic store handle; the runtime
   owns only a bounded pure-EDN working context with normalized transition,
   emission, outcome, portal, duration and risk overlays. Recalled evidence is
   pooled by pre-update log score rather than added to hot counts. After a
   negative gain the next inference is made once more without it, and the pass
   that explains the present better is kept. TTL/regime eviction rebuilds
   overlays from the remaining entries, leaving no residue or live store
   handles in snapshots.
8. **Act** — environment step using the selected action-space action; returns
   next raw observation + env reward + terminal flag.
9. **Learn** — one composed learning reward/drive-delta/terminal-loss update
   through normalized RL updates (value/Q/policy scaled by `max(1,|phi|)`),
   clipped importance traces, belief/region updates, credit/attention
   (magnitude/salience sign split; policy/value carry sign) and modulators.
10. **Hierarchy (optional stage)** — runtime `:hierarchy` runs after learn
    and before efference copy when enabled. It advances the event-driven
    coordinator (level-1 primitive sojourn/update, boundary bubbling to higher
    levels, shared-CUSUM shock/timeout interrupts, slow-cadence spawn/
    consolidation and hindsight relabeling), returns the updated coordinator
    in runtime state, and exposes option/goal SDRs, agenda concern and
    telemetry. It never selects or injects a primitive action; the next
    decision runs the unified hierarchical active-inference update first
    (exact tree BP over grounded states/hierarchy basins, control-channel
    `G_l`/`V0`/Bellman-diffused `Pi_ctrl` state prior and `g_safe` gates),
    while the log-linear EFE/habitual/arbiter/skill posterior chooses the
    action. TM apical input for this step uses the updated goal/option SDR
    bits.
11. **Efference copy** — runtime `:efference-copy` runs after learn/hierarchy
    and calls `tm/depolarize-step` with the selected action SDR (and, when
    hierarchy is enabled, active goal/option SDR bits mapped into the
    configured TM apical input range) so the next tick's prediction is
    conditioned on the action actually taken and current intent; the selected
    action vector is also stored as `:prev-action` for the next tick's
    `tm/activate-step` context. Episode-transient attention/belief/rollout
    state resets at episode boundaries.

Every stage consumes the documented output of the previous stage and produces
the documented input to the next. Deterministic checkpoint/snapshot/restore
must cover the whole loop including adapter instances, SP/TM/region/belief/
decision state, hierarchy coordinator, RNG, efference copy and attention/
credit.

## 3. Integration invariants and tests

Per-layer unit tests are necessary but not sufficient; the synthetic
non-Doom vertical slice must prove:

- full perceive -> adapter blocks -> fuse -> SP -> action-conditioned TM ->
  region/codespace observation -> belief update -> EFE/habitual decision ->
  one action -> env step -> learn -> checkpoint/replay;
- recording tests show every enabled stage is invoked and changes state
  (no inert stubs, always-empty candidate lists or hidden atoms in the active
  path);
- action-shifted inputs reduce TM bursts when action conditioning is enabled
  (efference copy actually affects predictions);
- EFE scores respond to drives/preferences, outcomes and info-gain, and
  candidate selection changes with them;
- attention pays magnitude/salience for both threats/opportunities while
  preference/policy/Q carries valence sign (k1z);
- normalized RL updates stay bounded on dense SDRs and clipped importance
  traces stay bounded on long episodes (yw9);
- region/belief updates only observed/mutually-exclusive states (no sibling
  zero-fill), belief forgetting/CUSUM shock discounting work, decision heads
  update;
- telemetry/diagnostics derive from the same state snapshot rather than
  parallel counters.

Current progress: `holon-d50` implements stages 1-2 (pluggable sensory
adapters, canonical observations, pipeline/context fusion, shared descriptors/
feature integration, validated displacement hints). `holon-xlq` has landed the
shared descriptor/schema interfaces and contract tests
(`holon.sensorimotor-test`). `holon-bwo` adds the stage-4 action-conditioned
TM/efference-copy slice: sequence memory (`compute-action` / `compute-action`
opts `:action-sdr` with `:action-input-size`) and pair memory
(`compute-pair-action`) condition basal context on action bits appended at
`:sensory-basal-input-size`, with action bits preferentially connected for new
segments; `:prev-action-input` is part of TM state/checkpoint. It also lands
TM safety defaults (nonzero predicted-segment decrement, bounded synapses per
segment, per-cell LRU segment cap/recycling via connections recency), the
grow-one out-of-range candidate bounds fix, and gentle SP homeostatic/grow
defaults. `holon-hmf` adds the lattice/scope/unified/region/arbiter/spatial
glue fixes:
- `holon.lattice.model/observe!` accepts `:observation-mode :perceptual`
  (default `:calendar` keeps zero-fill calendar sum semantics): only nodes
  present in `obs` learn/advance/refresh, while unobserved descendants stay
  prediction context for parent bottom-up blending without zero observations.
  `holon.scope.runtime/observe-model!` uses perceptual mode and forwards
  optional `:action` to action-conditioned updates.
- `holon.model.unified` feeds spatial-pooler active columns to scope discovery
  when `:spatial-pooler` is enabled (raw symbol SDRs otherwise), and lattice
  forecasts default to 64 Monte Carlo draws per controller sweep
  (`:forecast-sims-per-sweep`, configurable positive integer) instead of 8
  draws that collapsed 10/90 sample bounds to min/max.
- `holon.region.belief` adds exponential forgetting (`update-node` 3-arity,
  `forget-node`) and `shock-discount`; `holon.region.state` applies them with
  defaults `:belief-forget 0.99` and `:belief-shock-discount 0.25` (explicit
  `1.0` restores the additive v1 contract for a state) and discounts the
  posterior when calibration CUSUM flags `:shock`. Per-region decision heads
  now receive real online option-value updates from active-region belief
  evidence and explicit action/outcome records (`decision/observe-values`);
  empty batches remain unchanged for C0 empty-commit compatibility. Split
  counters clear the newly split survivor id after a split.
- `holon.lattice.model` adds action-conditioned transition groundwork:
  `:action-count` (default 0 off), per-node/channel learned multiplicative
  action effects updated via `observe!` `:action`, `action-multiplier`,
  `action-transition`, `policy-transition` and `counterfactual-transitions`;
  one-step `forecast` accepts `:action`. Action arrays round-trip through
  `holon.lattice.store`.
- `holon.agent.arbiter` lazily decays stale posterior means with precision
  forgetting (`mu_dt = mu*gamma^dt*v_dt/v`) consistently in
  `observe`/`select`/`candidate-state`.
- `holon.spatial.online/step` uses copy-on-write arrays: unmodified buffers
  (including the full occupancy buffer) are shared with the immutable input
  state and copied only on birth/position/address mutations; semantics and
  snapshot/replay equivalence are unchanged.

`holon-tu2` adds the action-conditioned latent belief and recursive EFE layer
(default-off/opt-in, generic, EDN-safe):
- `holon.region.belief` adds `make-action-model`, `action-model-update`
  (exponential `:forget` before adding transition/outcome counts),
  `forget-action-model`, `shock-discount-action-model`, `combine-action-models`,
  `transition-probs`/`P(s'|s,a)`, `outcome-probs`/`P(o|s,a)`,
  `action-transition-matrix` and `action-outcome-likelihood`. `region.state`
  `make-state` accepts an optional `:action-model` descriptor (absent when
  default-off), updates it from committed `:action-transition` events,
  applies channel CUSUM shock discounting and round-trips it through
  `region.checkpoint`; invalid events fail deterministically without
  inventing state.
- `holon.agent.efe` implements recursive 2-5 step Expected Free Energy
  rollouts over candidate actions with `step-efe`, `rollout`, `select-action`,
  `counterfactual-scores`. Immediate terms report the frozen
  latent-state decomposition (`risk = KL(Q(o)||P_g(o))`,
  `ambiguity = E_{Q(s)}[H(P(o|s))]`, `info-gain = I(s;o)`,
  `pragmatic-cost = -E_Q[ln P_g(o)]`, `EFE = risk + ambiguity =
  pragmatic-cost - info-gain` plus additive action costs and discount
  `gamma`), traces for every rollout step, entropy-based planning uncertainty
  and deterministic lowest-action tie break. In a sweep, what is left to learn
  about a row gets less with every try of it on the way, see
  `holon.agent.efe-sweep`. Insufficient-evidence models
  (or `:fallback? true`) report `method = :posterior-payoff` and
  `:fallback? true` with finite posterior expected-utility scores instead of
  claiming info gain. Explicit `:action-space` returns one shared
  action-vector/efference-copy SDR.
- `holon.agent.decision` exposes `select-action`, `counterfactual-scores`,
  `plan`, `apply-efe`, `combine-proposals`, `score-probabilities` and
  `decide`. Decision heads store the full rollout under `:efe`, refresh
  confidence and option values from real scored candidates (archived heads
  unchanged); `combine-proposals` normalizes EFE, habitual, arbiter and skill
  proposal scores over all candidate actions through the unified log-linear
  precision-weighted posterior (`:combination-mode :log-linear` is the only
  path since Stage 5b; the former linear `:weights-high`/`:weights-low` and
  `:planning-uncertainty-threshold` mixture was removed). `:log-efe-precision`
  over `:log-efe-temperature` scales the EFE log-likelihood. The entropy of the
  plan does not discount it: how sure the planner is already shows in the
  differences between its EFE values. Habitual warmup, absolute-precision
  arbiter and skill/extra terms are configured with `:log-*` keys and
  `KL(combined||habitual)` is
  `:policy-complexity`. Canonical selection defaults to
  `:selection-mode :sample`, drawing once from the final EFE-plus-habit
  posterior with persistent RNG state. Explicit `:selection-mode :argmax`
  remains available for deterministic evaluation. Habitual epsilon is not a
  separate exploration channel; the runtime persists the policy stream under
  `:decision :action-rng-state` so snapshots/replay stay deterministic. With
  `:action-space` returns one shared action-space action. No candidate list is
  ever always-empty.
- `holon.agent.habitual` adds an EDN-safe recursive actor-critic over sparse
  joint SDRs (`joint-sdr` over the shared feature-space descriptor blocks,
  `propose`, `learn`, `arbiter-proposal`), and `decision/decide` composes it
  with EFE and the Bayesian arbiter through the unified log-linear posterior
  above. Where the agent knows its place on the map, the habit goes by that
  place, the strongest need and the goals instead of the joint SDR
  (`habit-features` in the runtime), because the joint SDR is much the same for
  two places that look the same. Arbiter and skill keep the joint SDR.
  On a thing that is new to the map, but for the first of all, the habit goes by
  nothing and learns nothing until the agent has left that thing and the map
  keeps a name for it. Until then its name is only that of the next new thing.
  `decide` calls `habitual/propose` with `:explore? true` by default (effective
  only when the habitual `:epsilon` is positive), returns the advanced
  `:habitual-state`, and the runtime writes that `:rng-state` back each step
  so epsilon exploration advances deterministically instead of repeating
  draws; pass `:habitual-explore? false` to opt out.

`holon-o0r` adds `holon.agent.agenda`: deterministic ranked priority agenda
with decay, aging, TTL/floor expiry reasons, bounded capacity, hysteresis/
cooldown preemption, resolution evidence and EDN-safe snapshot/replay; tests
cover multi-need promotion, critical preemption, aging/expiry and strong
curiosity competing after resolution. `holon-lt7` adds explicit homeostatic
`goals/drive-features`/`drive-block-descriptors` (normalized value, deficit,
drive, urgency, bounded smooth zero-inside floor proximity; total drive and
log-preference) and deterministic default-off `holon.agent.curiosity`
(count/UCB novelty, learning-progress EMA resisting noisy-TV, uncertainty
hook, critical-drive survival gate); tests cover decay, noise, gating and
shared-agenda cooperation. `holon-8t8` adds `holon.agent.grounding`: dynamic
external scope/region ID registry with bounded state-index allocation,
archive/merge row combination, unseen prior/nearest fallback, per-need
discretized outcome schema + event categories, gesture/log-preference-derived
preferences and grounded action-model transition learning; tests cover
birth/archive/merge, dynamic needs flipping EFE choices, unseen/checkpoint
EDN safety. The unified runtime wires all of these into one loop: drive
features populate observation blocks/agenda/EFE preferences; agenda ranks need
concerns and curiosity for attention focus; curiosity novelty/learning-progress
enters credit as a separate channel, gated below critical total drive, and is
no input of EFE, which explores by parameter novelty and information gain
alone; grounded outcome preferences/state registry
drive EFE and action-model transitions; skill tables observe shared cues/action
indices and enter decision combination as a scored proposal; env reward,
drive reduction, feedback and curiosity are logged as separate credit channels
and composed once through credit before the habitual/policy value loop
(`credit-reward` in state/telemetry). The Doom adapter (`doom.sensorimotor`)
and separate rfn evaluation protocol live under `demos/doom` and only supply
sensory/env/config collaborators; the controlled first run is recorded in
`demos/doom/RFN-PREREGISTRATION.md` and `demos/doom/results/rfn/` (honestly
non-adopted against frozen v5 baselines).

`holon-g4a` upgrades `holon.agent.habitual` to normalized sparse Q(lambda)
with eligibility traces (trace-cap/prune bounded), optional deterministic
epsilon exploration via EDN-safe LCG state, and removes the unused critic;
shared action-space now supports multi-group joint actions via mixed-radix
`joint-action-count`/`decode-joint-action`, honored by EFE and decision
combination action-vector/SDR output.

`holon-e8c` fixes Bayesian planning details: action-model updates decay only
visited (action,state) Dirichlet rows; state shocks discount targeted rows via
per-region last-transition tracking instead of corrupting the whole model;
decision heads separate `:channel-values` surprise evidence from growable
per-action `:option-values` (option indices >=2 retained); EFE adds closed-form
Dirichlet parameter-novelty, precomputes matrices once per rollout and uses
configurable beam width (default 4) with bounded evaluated-step counts; and
proposal combination uses temperature-scaled softmax instead of min-max noise
amplification.

`holon-9zx` updates action/TM/sensory efficacy: shared action-space SDRs use
disjoint multi-bit blocks per action (default 12 bits/action, configurable),
TM `split-growth-candidates` keeps apical growth bits in apical context
instead of misclassifying high indices as action bits, and the visual adapter
splits arbitrary input channels into generic `channel-<c>-mean/contrast/change`
blocks plus optional luminance `:tile-*` blocks (`:luminance-channels`
configurable; no color-opponent or semantic rules) and encodes tile scalars
with overlapping sliding-window multi-bit codes (`:active-bits`, default
min(2, buckets-1)); tests cover wrong-action gating/preservation, apical
boundaries and channel/overlap decode. (TM basal defaults threshold 13/sample
20 are unchanged and validated against multi-bit action blocks.)

`holon-eow.8` fixes supporting-module seams: agenda election/ranking excludes
`:deferred` and `:blocked` concerns so they stay protected from floor expiry
but cannot preempt or re-elect; runtime ECAN attention receives canonical
visual tile block ids and live region ids as items (salience/novelty), and
agenda focus unions active agenda concern ids with ECAN `prev-focus` instead
of replacing it; curiosity prediction-error EMA initializes unseen keys from
the new key's own first error (no fake progress from the previous key's
error), `intrinsic-bonus` drops the dead decay-zero term, and runtime
curiosity keys prefer explicit/config keys then grounded `:state-fn` ids then
env state ids/current grounding id, falling back to a stable canonical
observation-block digest instead of collapsing to `:default`; and
`agent.loop/step!` terminal reset merges reset-observation need-values over
preserved initial values instead of depleted `values-before`, preventing
need leakage across episodes.

`holon-eow.17` fixes final review seams: metastable split transfer descriptors
use containment overlap `|A∩B|/min(|A|,|B|)` instead of symmetric Jaccard so
clean 3-way and asymmetric 2-way splits stay splits rather than becoming
births; policy epsilon importance weighting leaves the current-step
`pi(a*)/b(a*)` increment unclipped while carried eligibility traces (and lazy
rho history) use `min(1, rho)`, preserving zero drift under constant advantage
and the `1/(1-eps)` bound; agenda prunes expired cooldown entries each tick;
and perceptual lattice observation recomputes `lam-ch`/`chsum` from active
observed children only before loss-child tracking, matching `obs-ch`.

`holon-eow.16` fixes planning/telemetry parity: EFE rollout and
hierarchy option-rollout margins are best-vs-second-best EFE (zero for <2
candidates) rather than max-min, so two tied top options cannot look
high-confidence because a poor third option exists; `temporal-memory-snapshot`
passes TM `:max-segments-per-cell` to `connection-summary` so segment-cap
boundedness and per-cell saturation indicators are populated; and the
`region.state` slow scalar phase-channels path restricts decision evidence to
active regions (or all regions when no active set is present), matching the
fast path (follow-up `759951c`).

`holon-eow.15` (explicitly requested parked-path fix) touches only
`src/holon/spatial/online.clj` and `test/holon/spatial_online_test.clj`:
`rebuild-skip-masks` uses an explicit `range` from `(inc i)` to `n` (no
diagonal self bits and symmetric off-diagonal masks) and `consolidate` aligns
batch spectral unit targets to current online positions with a deterministic
3x3 Procrustes/Kabsch polar frame (orthogonal including sign/reflection) before
anchor blending, so rings/tori and degenerate-eigen rewiring do not drag
points across the sphere. Parked `spatial-s1b2` result artifacts and other
parked files are untouched.

`holon-eow.14` removes top-down apical goal collisions: goal slots encode
`:goal-active-bits` contiguous bits starting at `slot * active-bits` (16
disjoint 4-bit codes in 64-bit width), so Option 1/2 can no longer match or
activate Option 0; hierarchy level apical offsets use the full goal block
width (`level * goal-block-width` modulo configured TM apical width), keeping
level bands disjoint when the apical range holds them.

`holon-eow.13` fixes emergent hierarchy evidence/closure: spawned levels keep
duration nodes at the configured uninformative prior instead of collapsing
them with lower-level transition totals, and transfer real lower-level outcome
counts proportionally by mapped transition targets (no fabricated uniform
outcome rows), preserving novelty and reach selection; terminal episode close
maps and bubbles basin state and accumulated sojourn summaries level-by-level
so Level2+ target reaches score success and sojourn/outcome evidence accrues;
hierarchy resync archives retired Level2+ option goals and clears stale
goal-SDR blocks when no option is current.

`holon-eow.12` fixed soft scope grounding and arbiter hot paths (the
`:scope-soft` runtime belief was removed in Stage 5b): `:scope-soft`
formerly mapped top-k centroid ids through grounding registry state indices
and computed similarities from pre-observe centroids; need-move shaping scales
displacement by need span so 0-100 need utilities are not drowned by
novelty/cost; `arbiter/value-estimates` and runtime arbiter observation call
directly (no per-step `requiring-resolve`), with scratch-buffer feature stats
and full non-adjacent duplicate rejection.

`holon-eow.11` makes default scope-grounded transitions close on the next
observation (`:grounding-pending` carries step-t transition data until the
next observed state resolves real `s_t -> s_{t+1}` rather than self-loops);
hierarchy prepares episodes after scope/regions with `:scope-fine-id`
fallback so terminal/post-reset step 0 receives a top-down prior; curiosity
keys are computed after scope and use the fine scope id; runtime
`:efference-copy` standard attention uses `:reward-focus-mode :current` so
ECAN reward/goal associations credit step-t focus while `agent/loop` keeps
its `:prior` default.

`holon-eow.10` syncs action-model active-state indices: transition rows
normalize over the effective active-state partition (declared active union
allocated/counting states, denominator over active/unseen) with novelty prior
mass, `action-model-update` unions state and next-state indices and resets
prepared EFE cache only on active-set change, and runtime syncs the grounding
registry indices and reattaches prepared-cache metadata across clone/
snapshot/restore.

`holon-eow.8` fixes supporting-module seams: agenda election/ranking excludes

`holon-eow.7` fixes metastable/hierarchy/grounding seams:
`metastable-discovery` undoes stationary `sqrt(pi)` weighting and
row-normalizes normalized symmetric eigenvector coordinates (Ng-Jordan-Weiss)
before k-means so room connectivity clusters survive skewed visit frequency;
spawned levels seed stay/reach transition counts and real lower-level outcome
evidence (refined in `holon-eow.13` to leave duration nodes at prior and map
outcomes proportionally instead of uniform rows) so a new level leaves
fallback and selects meaningful reach options instead of tying at zero and
locking onto stay; interrupt checks skip options selected on the current tick
(elapsed sojourn 0); fresh-episode initialization runs before the first
runtime decision so step 0 gets a top-down prior and the partitioner records
the fresh-state transition without a stale cross-episode edge; and grounding
outcome utilities score span-normalized setpoint shaping inside healthy
zero-drive ranges (health loss negative, gain positive), support configurable
`:event-utilities`/`:event-preferences` (threaded through grounding config),
while `encode-outcome` ranks changed needs by range-span-normalized delta.
The existing grounding test's healthy-range EFE expectation now prefers gain
over loss, as intended by the utility fix.

`holon-eow.6` adds safety fixes for sensory/SP seams: visual change blocks
emit no bits at or below `:change-threshold` (default 0.01) so static tiles
stay quiet instead of flooding bucket-0 bits; SP initial proximal synapses cap
at `min(max-synapse-count, round(ff-init-frac * potential-pool-size))` for
both global and local potential radii (a 4096-bit input at max 300 no longer
starts with 1024 synapses); and `sensory/observation->flat-sdr` computes
offsets from cumulative block widths so multi-block flat SDRs are disjoint.
Basal TM defaults remain unchanged.

`holon-eow.5` fixes action-conditioned basal learning and apical goals:
a basal segment has a context part and an action part, as in htmresearch's
`SingleLayerLocationMemory`. Each part has its own sample and must reach the
threshold on its own (the action part's threshold is capped at the size of the
action code), so neither a shared action nor a shared context is enough. Taking
Action B in the same sensory room allocates a separate cell/prediction instead
of mutating Action A's segment. TM adds dedicated `:apical-activation-threshold` (default 3) and
`:apical-min-threshold` (default 2) separate from basal defaults so sparse
4-bit hierarchy option encodings can match and activate apical segments;
legacy params/checkpoints missing those keys fall back to the basal
thresholds. `efference-apical-input` maps each level's goal SDR bits with a
per-level offset of the full goal block width (`level * goal-block-width`
modulo apical width via `hierarchy-goals/level-apical-bits`, updated in
`holon-eow.14` together with stride-`active-bits` slot codes) so levels remain
distinct. Checkpoints validate and preserve the optional new integer params.

`holon-eow.4` fixes credit-assignment seams: habitual learning defaults to a
bounded replacing trace with soft trace-cut on suboptimal EFE/arbiter
overrides (`:trace-cut-mode :soft`, `:trace-update-mode :replace`,
`:trace-max 1.0`; `:accumulate`/`:watkins` remain opt-in),
the arbiter trains on bootstrapped TD targets by default
(`:arbiter-bootstrap? false` opt-out, `:arbiter-gamma`,
`:arbiter-features-fn`), and habitual RNG state persists across steps.

`holon-eow.3` fixes decision/exploration seams: skill proposals pass raw
spread-scaled continuous weighted scores (flattened for tiny spread or below
sample minimums) instead of argmax one-hot log-probs; combine-proposals
formerly gated EFE weight on planning confidence (`:weights-high`/`:weights-low`,
superseded in the Stage 5b single-path cutover by continuous log-linear
precision weighting); sampled action selection is opt-in with persistent
`:action-rng-state`; and habitual RNG writeback is controlled by
`:habitual-explore?` (default enabled, false opt-out).

`holon-eow.2` fixes grounded action-model prior dilution: transition rows
normalize over currently allocated active state indices with an explicit
novelty-prior allowance for unallocated states, and EFE prepared models cache
on model metadata with incremental row refresh instead of rebuilding dense
`A*S*S` matrices each tick. Prepared-model timing assertions are opt-in under
`HOLON_PERF_ASSERT`.

`holon-eow.1` fixes runtime/scope/grounding/HTM wiring: scope path and
fine/coarse IDs/similarities reach runtime grounding/decision context with
fine-scope fallback when no explicit grounding `:state-fn` is supplied (explicit
hooks keep precedence), default HTM bits use sparse winner cells folded into
the descriptor width, default region events emit observations so columns and
regions form without custom hooks while default region bits read live regions,
and the former opt-in `:state-belief-mode :scope-soft` passed a top-k scope
similarity vector into EFE (removed in the Stage 5b cutover; the exact
hierarchical tree-BP belief state is the only belief path).

`holon.sensorimotor.runtime` is the generic closed-loop runtime wrapper over
the schema-v1 state so Doom wiring only supplies sensory mapping, env
actions/rewards/needs and configuration. `make-runtime` takes `:adapters` (or
`:pipeline`), `:env` callbacks (`:initial`, `:observe`, `:step`), shared
action/feature descriptors, initial stage states and optional `:collaborators`
overrides over `standard-collaborators`. `step` and `advance` run every stage
in contract order with one state owner per stage and validate the resulting
state; `snapshot`/`restore` copy the whole loop deterministically (adapters,
env, SP/TM/scope/region/belief/decision/habitual/arbiter/attention/credit/RNG);
`reset` rebuilds a fresh episode from the preserved configuration; `telemetry`
is derived from the current state snapshot with optional collaborator
extension. Optional `:needs`/`:agenda`/`:curiosity`/`:grounding`/`:skill`
config blocks activate the unified integration state (all default-off) and
`telemetry` reports `:agenda-active`, `:agenda-focus`, `:curiosity-bonus`,
`:total-drive`, `:credit-channels`, `:credit-reward` and `:skill-proposal`. Standard collaborators reuse the generic engine components
(`sp/step!`, action-conditioned `tm/compute-action`, `scope.runtime/observe!`,
region state commit/action model, `agent.decision/decide`,
`habitual/learn`, `credit/compose`, `attention/cycle`) with config hooks for
joint feature blocks, region/scope observation mapping and decision/learn
options. `holon.sensorimotor.runtime-test` exercises the wrapper with a
synthetic non-Doom environment: step/advance determinism, stage state changes,
collaborator and telemetry overrides, whole-loop snapshot/restore equality,
reset isolation, invalid configuration errors, and the unified integration
loop (critical need concern overrides curiosity while novelty remains visible in
attention and gated out of EFE, need/curiosity promotion after resolution,
grounded room binding and outcome prefs, skill proposals in decision, and
noisy-TV decay/resistance with logged credit channels).

The executable synthetic non-Doom vertical slice now runs
perceive -> sensory pipeline/fuse -> shared feature-space descriptor/columns
-> action-conditioned TM with shared action-space efference-copy SDRs -> TM
checkpoint/restore/replay
(`holon.sensorimotor-test/xlq-action-conditioned-tm-slice-perceive-fuse-tm-checkpoint`),
and a second slice test
(`holon.sensorimotor-test/xlq-sp-region-belief-decision-slice`) covers SP
active-column activation over fused feature blocks, perceptual scope/lattice
observation with action-conditioned transition/forecast and snapshot restore,
region observation with belief forgetting/shock discounting, decision-head
updates, and region-state checkpoint restore. A third full closed-loop slice
(`holon.sensorimotor-test/xlq-full-closed-loop-efe-habitual-slice-snapshot-restore-reset`)
runs the complete stage order: sensory pipeline/fuse -> SP -> action-
conditioned TM with efference copy -> perceptual scope/lattice with action-
conditioned transitions -> region action-conditioned belief update from
pending env transitions -> EFE rollout + habitual actor-critic + Bayesian
arbiter over a joint HTM/region/drive descriptor -> one shared action-space
action -> env step/reward/drive delta -> normalized habitual RL, credit and
attention updates -> telemetry derived from the same state snapshot. It
exercises EFE preference reversal, snapshot/restore continuation equality
(`holon.sensorimotor/snapshot-state`/`restore-state`, with object-array
deep-copy isolation in `holon.arrays/clone-value`) and deterministic episode
reset replay. `holon-xlq` now has the generic runtime wrapper and synthetic tests in
`holon.sensorimotor.runtime-test`; `holon-rfn` adds the `doom.sensorimotor`
adapter plus `doom.rfn-eval` shards/aggregation/latency protocol, frozen v5
comparison and the separate `results/rfn/` artifacts with Doom mapping kept
outside `src/holon`. Contract
fields or stage APIs that conflict with implementations must be updated in
this document and the relevant beads before building disconnected pieces.


## Review-2 batch (`holon-7cl`): closed-loop timing, integration fixes and perf

This batch aligns the opt-in closed-loop runtime and agent components without
changing engine defaults or accepted Doom tuning/adoption artifacts. All
changes remain generic under `src/holon`; Doom mapping stays in `demos/doom`.

- **TM action timing and efference copy** (`7cl.1`): `temporal-memory` exposes
  separable `activate-step` (context uses the explicit previous action) and
  `depolarize-step` (selected current action conditions next prediction).
  Legacy `compute-action` combined semantics remain available. The runtime
  standard collaborators run TM `activate-step` pre-decision, decision picks
  one action, learn updates credit/habitual/attention/regions, and the new
  `:efference-copy` collaborator runs `depolarize-step` post-decision/post-learn.
  `:prev-action` stores the selected action vector for the next tick.
- **Deferred habitual TD** (`7cl.2`): the runtime defers the habitual TD
  update one tick through `:habitual-pending`
  (`{:phi :action :reward :greedy-action :eta-scale}`) so bootstrapping uses
  what the habit goes by in the next step. Terminal steps flush immediately, and
  so do explicit `:next-phi` overrides while the habit goes by the joint SDR;
  `habitual/learn` accepts an opts map and clears traces on terminal
  transitions. Default trace handling is soft decay
  (`:trace-cut-mode :soft`, decay 0.5) on strictly suboptimal selections so
  EFE/arbiter overrides do not wipe all other-action traces; callers of
  `habitual/learn` opt in to the legacy wipe with `:trace-cut-mode :watkins`.
  Eligibility traces default to bounded replacing updates
  (`:trace-update-mode :replace` with `:trace-max 1.0`) so static visual
  background features cannot accumulate unbounded traces; `:accumulate` with
  a configurable/nil `:trace-max` restores legacy accumulation. Both settings
  are options of `make-habitual` and stay with the learner. A trace is one for
  each feature that is active now. The features of one step share every
  learning step evenly, however many they are (`:trace-shares`).
- **Arbiter, drive reduction and attention goals** (`7cl.3`): runtime keeps
  the arbiter in runtime state across snapshots. It votes by its posterior means,
  so it draws nothing in a decision, whatever `:explore` says. Runtime trains it
  on bootstrapped
  TD targets by default (`:arbiter-bootstrap? true`, opt out with false for
  the legacy raw 1-step credited reward). Deferred updates use
  `:habitual-pending` and `arbiter/td-target` (reward + `:arbiter-gamma`, default
  0.95, times max greedy posterior value at next features; terminal steps and
  explicit `:next-phi` flush immediately). `:arbiter-features-fn` optionally
  maps `{:ctx :action :phi :features}` to the sparse candidate feature
  representation used consistently by proposal selection and observation.
  Runtime derives homeostatic drive reduction via `goals/goal-reward` when env
  omits it and derives per-need outcome goals for attention
  (`:outcome-goals-fn`, env override, or nil fallback).
- **Agenda** (`7cl.4`): waiting age (`:age-base-tick`) accumulates across
  recurring candidate refresh and resets only on new/reopened entries or
  status/kind changes, while `:updated-tick` tracks refresh activity for TTL
  and stale decay; cooldowns are keyed per candidate id; capacity bounds all
  statuses while retaining the active concern; transition logs keep the latest
  128 events once without duplicate expiry appends.
- **Grounding** (`7cl.5`): outcome encoding maps changed needs by largest
  range-span-normalized delta (ties by schema need order), then matching event
  category, then stable bin; outcome utilities score span-normalized setpoint
  shaping inside healthy zero-drive ranges and support configurable
  `:event-utilities`/`:event-preferences`; `ensure-state` bounds `:next-index`
  by registry/model capacity; `merge-states` collapses retired transition
  rows/columns and outcome rows; runtime EFE uses the grounded registry state
  index.
- **Curiosity, drive features and focus gating** (`7cl.6`): missing
  `:curiosity-key` prefers grounded `:state-fn` ids then env state ids/current
  grounding id and a stable canonical observation-block digest fallback;
  curiosity
  key memory is bounded via `:max-keys`/`:key-order`; missing prediction error
  defaults to post-step TM burst fraction; drive lanes use graded width-4
  threshold blocks via `goals/drive-lane-bits`; urgency compares separate
  `:prev-need-values`; runtime focus gating filters sensory features by
  attention/agenda focus with `:focus-gate-fn`/`:sensory-focus-fn`/
  `:focus-gating?`, and focused need ids map to `drive-<need>-*`/related
  blocks so agenda focus is active without env block ids.
- **Skills** (`7cl.7`): `skill/end-episode!` flushes pending event windows at
  terminal boundaries (positive if any suffix signal is positive) and clears
  pending; runtime default `:reward` skill weight is `1.0`
  (`:default-reward-weight`, fallback `:default-outcome-weight` 0.0), plus
  drive/curiosity/agenda weights.
- **EFE and region shock keying** (`7cl.8`): `:intrinsic-weight` (default 1.0,
  validated non-negative finite) independently weights intrinsic bonus from
  action `:cost-weight` in total EFE/rollout/step calculations; runtime keeps
  `:region-id` in action-transition records so per-region shock lookup rows
  stay keyed correctly.
- **TM action/sensory synapse budget** (`7cl.9`): new segments with multi-group
  action SDRs split the synapse budget between action and sensory growth
  candidates so wide action blocks cannot consume sample-size and leave
  segments without sensory context.
- **Decision/region/SP alignment** (`7cl.10`): absent proposals contribute zero
  weight and effective proposal weights normalize to sum to one; region head
  confidence and `combine-heads` support arbitrary option slot counts; SP
  decode defaults missing legacy `:seg-last-used`/`:stamp`/`:syn-free-head`/
  `:mask` arrays while rebuilding missing segment link arrays.
- **Performance/alignment** (`7cl.11`): runtime `:validate?` debug flag (alias
  `:validate-state?`, default false) gates per-tick full `sm/validate-state`
  on step/snapshot/restore while keeping cheap observation contract checks;
  runtime reuses canonical pipeline observations/features through
  `:sensory-validated?` and `sensory/observation->features` `:validated?` fast
  paths. Connections add an intrusive segment free list
  (`:seg-free-head` linked through free slots' `seg-head`) and per-cell
  doubly linked segment lists (`:cell-seg-head`, `:seg-cell-prev`,
  `:seg-cell-next`) for O(1) slot reuse/unlink and flat per-cell LRU pruning;
  new arrays round-trip through TM/SP checkpoints and snapshot/restore, with
  legacy decode rebuilding them. Wall-clock assertions remain opt-in under
  `HOLON_PERF_ASSERT=1`.


## Review-3 batch (`holon-770`): aging, sparse habitual, safety and reset fixes

This batch fixes the third review findings and edge cases without changing
engine defaults, domain-generic layout or accepted Doom artifacts.

- **Agenda aging** (`770.1`): only `:pending` waiting concerns accrue aging
  lift; active concerns contribute zero aging and keep/reset their waiting
  age at the current tick while active, and active -> pending demotion starts
  a fresh waiting baseline. Urgent pending challengers can preempt past
  hysteresis instead of active-incumbent lock-in; pending recurring concerns
  preserve waiting age across candidate refresh and expire/cooldown semantics
  remain intact.
- **Sparse habitual learner** (`770.2`): `habitual/learn` updates EDN-safe
  sparse weight/trace maps directly with Watkins Q(lambda) semantics (decay,
  strict suboptimal cut, ties preserved, terminal trace clear, trace
  cap/prune, normalized eta) instead of allocating and scanning dense
  `actions*n-inputs` buffers and converting through `q` tables each call.
  `max-sparse-action-value` starts from action 0 so all-negative Q scores
  retain their true maximum for cut checks and TD next-max targets. Public
  propose/action-values remain read-only; snapshot/restore stays EDN-safe;
  an opt-in perf hook is available under `HOLON_PERF_ASSERT=1`.
- **Focus gating safety** (`770.3`): focus gating is opt-in (default
  pass-through unless `:focus-gating? true` or a custom `:focus-gate-fn`);
  explicit opt-in gating matches only full block ids or namespace prefixes,
  while agenda need concerns never filter unrelated sensory or drive blocks.
  Custom focus-gate hooks are honored and default
  attention focus does not black out sensory features.
- **Curiosity activation timing** (`770.4`): runtime computes the TM burst
  fallback at activation time from `htm` after `activate-step` (prior
  prediction vs active cells for the current observation), stores pending
  `:curiosity-context` key/action, and attributes the fallback error for o_t
  once to the previous step's state-action pair. First tick and post-reset
  ticks skip fallback attribution; explicit env `:prediction-error` keeps
  current-tick key semantics and `:credit-channels :prediction-error` matches
  the resolved error.
- **Soft episode reset** (`770.5`): env steps that end an episode call `tm/reset`
  (clears active/winner/predicted/prev-action/prev-apical activity while
  preserving learned connections/RNG), `attention/reset-episode!` (clears
  prev-focus/observed salience while keeping learned salience/associations),
  clear `:prev-action`, `:habitual-pending` and `:curiosity-context`, and
  clear `:prev-need-values` to `{}` at terminal boundaries (review-4) so the
  episode-start frame never computes urgency against terminal-frame need
  values.
  Learned TM connections, habitual weights, attention associations,
  regions/beliefs and grounding persist; full `runtime/reset` still rebuilds
  fresh state.
- **Grounded state resolution** (`770.6`): `standard-decision` resolves the
  current grounded state index before planning from current observation/ctx
  via grounding `:state-fn` (with env-observation `:state-id` and prior
  `:current-id` fallbacks), passes it to EFE `:state`, and returns the
  resolved registry/current-id into `update-grounding` so step 0, changing
  states and post-soft-reset episodes plan from the current state. Grounding
  disabled behavior keeps the env decision-state fallback.
- **Edge fixes** (`770.7`): grounding `merge-states` short-circuits self-merge
  (same survivor/retired index) without archiving; curiosity `touch-and-bound`
  uses a no-rebuild fast path while within `:max-keys` with LRU ordering and
  bounded eviction when over capacity; `spatial-pooler/decode-sp` validates a
  present `:seg-last-used` array length while still defaulting missing legacy
  arrays.
- **Docs and quality cleanup** (`770.8`): shared conjugate helpers moved from
  `agent.conjugate` into `holon.canonical` so region code no longer imports
  `holon.agent`; semi-Markov validation/duration helpers split into dedicated
  namespaces and grounding/curiosity/habitual helpers kept under queue
  thresholds without baselining new entries or duplicate families. Habitual
  sparse state validation rejects non-integer action/feature indices before
  coercion. The quality baseline was refreshed from the clean archive and the
  full clean-archive verification suite passed.

## Review-4 batch (`holon-sf8`): semimarkov, lifecycle, EFE and sparse fixes

This batch closes the fourth review findings without changing engine
defaults, domain-generic layout or accepted Doom artifacts.

- **Semi-Markov observe decay** (`sf8.1`): `semimarkov/observe-option` decays
  existing `:failure-counts` (drop at/below zero) and `:damage-totals` (drop at
  zero) for the observed `(state, option)` with `:forget` alongside
  transitions/outcomes/durations; `record-failure` remains the only incrementer
  and `forget-row`/shock/`forget-model` decay paths stay consistent.
- **Semi-Markov merge normalization** (`sf8.2`): `merge-models` unions each
  state's options deterministically (stay first, canonical reach targets),
  caps to `:max-degree`, reindexes `:local-index` 0..n-1, and prunes removed
  option records/rows plus portals for removed reach targets; retained counts,
  durations and observations merge additively/conjugately, result validates,
  and snapshots stay EDN-safe/commutative for compatible models.
- **Agenda/curiosity lifecycle** (`sf8.3`): agenda floor expiry applies to
  both `:pending` and `:active` entries below floor with `:below-floor`
  reason while `:deferred`/`:blocked` stay protected; runtime `next-agenda`
  resolves active/pending `:curiosity` when its bonus becomes non-positive
  (e.g. survival-gated to zero) so challengers promote immediately and
  curiosity reopens after cooldown when the bonus returns.
- **Terminal urgency** (`sf8.4`): terminal soft reset stores
  `:prev-need-values {}` instead of terminal/episode-start values; the
  episode-start frame has zero urgency and later non-terminal ticks store
  observed values and compute urgency normally.
- **EFE continuation bonus** (`sf8.5`): `beam-best-continuation` strips
  `:intrinsic-bonus` from continuation options so root action-keyed curiosity
  bonus applies only at depth zero; deeper steps use model state-dependent
  info-gain/parameter novelty, with beam result/ordering helpers kept under
  quality thresholds.
- **Incremental habitual weights** (`sf8.6`): `habitual/learn` updates only
  traced action/feature weight entries in O(|traces|) with inline `1e-15`
  zero-pruning and shared untouched action rows instead of normalizing/pruning
  the entire sparse maps each tick. Full sparse-map validation/coercion moves
  to public `habitual/validate`/`snapshot`/`restore` boundaries; Watkins/TD,
  all-negative max, tie/cut, trace cap/prune and EDN snapshots are preserved.
  Wall-clock/no-full-scan checks remain opt-in under `HOLON_PERF_ASSERT=1`.

Hierarchy work was paused after the `holon-e7h.1` design doc and `holon-e7h.2`
semi-Markov module commits landed before the review-3 sequencing gate; the
updated review-4 gate resumes `holon-e7h` after `holon-sf8` is clean-verified.


## Friston active-inference batch (`holon-n4o` Stages 1-5)

At the time of the `holon-n4o` batch all mechanisms were opt-in/default-off;
the Stage 5b cutover later made the hierarchical engine and log-linear
decision path the single runtime path. Anti-dwell/settle terms, escape-floor
safety, Bellman portal diffusion, risk penalties, exact conjugate filters,
Gamma-Poisson semi-Markov timing, CUSUM `g_safe`, sparse caps and EDN purity
remain preserved intentional mechanisms. Accepted C0 hashes and
v5/Doom/hierarchy artifacts remain unchanged.

- **Sojourn cost and signed recovery velocity (Stage 1/3):**
  `grounding/outcome-utilities` with `:sojourn-cost-weight w` scores a need
  bin at `h2 = h + bin*threshold*span` as
  `U_move(need,h) - w*total_drive(post-values)`, where post-values shifts the
  binned need to `h2` and holds other needs at current values, so every need
  outcome bin carries ongoing total-drive cost and multi-need healing outranks
  healthy-neutral/event outcomes; runtime `:grounding` and hierarchy
  `:grounding` preference configs thread the option. Raw
  `goals/drive-features :velocity = clamp((h-prev)/span,-1,1)` is paired with
  drive-oriented `:recovery-velocity` (positive when drive falls, including
  needs where higher values are worse); `drive-block-descriptors` appends a
  centered `:signed-velocity` lane only with `:signed-velocity? true`.
- **Anti-dwell / settle terms (Stage 1):**
  `efe_extensions/anti-dwell-plan` computes `p_stay=dot(b,b_next)`,
  `d=anti-dwell-drive/(anti-dwell-drive+anti-dwell-scale)` and
  `term=anti-dwell-weight*d*p_stay - settle-weight*(1-d)*p_stay`; positive terms
  penalize self-transitions under unresolved high drive and negative settle
  terms reward stable stays at low drive. Terms are merged only when weights
  are non-zero (`:anti-dwell` key omitted otherwise). Runtime config keys
  `:anti-dwell-weight`, `:anti-dwell-scale`, `:settle-weight` forward
  `:anti-dwell-drive` from `:total-drive`; hierarchy config forwards the same
  keys into option planning, and runtime make-runtime forwards top-level
  `:anti-dwell-*`/`:settle-weight`/`:habitual-distill-*` keys into its merged
  config.
- **Escape drive floor (Stage 1):**
  `:top-down :escape-drive-floor e` for `:option-kind :reach` replaces only
  the drive gate with `max(drive-gate, e*(1-recovery))` where recovery is
  `smoothstep(clamp(oriented velocity,0,1))`; floor-proximity, urgency and
  surprise gates remain hard vetoes. `hierarchy-planner` persists `:kind`
  through projection/refresh and `project-for-level` re-applies the floor
  without re-crushing reach options.
- **Precision-weighted habit/EFE fusion (Stage 2):**
  `habitual/arbiter-proposal` carries posterior `:precisions`;
  `decision/combine-proposals` normalizes every proposal first (bare
  maps/vectors, `:scores`/`:means`/`:values`/`:probs` including arbiter and
  skill) and uses explicit keys `:log-habitual-weight` (ramped by
  `:log-habitual-warmup` over `:habitual-step`), `:log-efe-precision`,
  `:log-efe-temperature`, `:log-arbiter-precision` on the vote of an arbiter
  `(m_a - average m) / sqrt(v_a + v_prior)` with its posterior `:means` (Thompson
  `:scores` only where there are none), so that a constant on all rewards changes
  nothing, chance counts less the surer it is, and the vote is never more than
  the lead in units of the prior spread, `:log-skill-weight` and
  `:log-extra-weights` centered
  spreads, and `:log-prob-floor`; one softmax over logits gives combined
  probabilities, and `KL(combined||habitual)` with floor is
  `:policy-complexity`. The Stage 5b cutover removed the former linear
  mixture and `:weights-high`/`:weights-low` paths, making this log-linear
  posterior the single combination path; generic `:extra-proposals` slots flow
  through `decide`/combination. `habitual/distill` applies a pure
  clipped sparse update `delta_a = rate*(target_a - policy_a)` clipped to
  `:max-delta` total per action and divided by
  `max(1, distinct active phi count)` per active feature, gated by
  `:min-confidence`, `:min-margin`, `:max-uncertainty` and `:max-delta`. It
  writes `:choice-weights` and leaves the Q values in `:weights`, which reward
  alone teaches; a proposal goes by the sum of both. The runtime distills in the
  quiet consolidation only, with a `:habitual-distill-rate` of 0.15 if none is
  given, and `ctx5` includes `:selection` and `:efe` so distillation tracks
  high-confidence EFE posteriors.
- **Read-only TM motor scoring (Stage 4):**
  `temporal-memory/score-action-sdrs` computes apical goal-depolarized cells
  once from the apical input and basal predicted cells per candidate action
  SDR using `merge-basal-context` and `conn/activity`; score is
  `overlap / max(1, |predicted|)` against apical cells, so a full predicted
  match scores 1.0 regardless of apical set size and broad noisy predictions
  are penalized. It performs no learning/RNG/generation mutation. Runtime
  `:tm-motor-proposal?` (default false) precomputes action-space SDRs and feeds
  `:extra-proposals {:tm-motor ...}` with `:tm-motor-weight` (default 0.1),
  stored in decision state and telemetry only when active; `tm-combine-config`
  merges `:tm-motor` into `:log-extra-weights` on the unified log-linear path.
- **Attention precision helpers (Stage 5, retained for unified inference):**
  `attention/kl-surprise` is pure normalized `KL(post||pre)` with a 1e-12
  floor; `precision-gain = (0.1+0.9*precision)*(1+(1-exp(-surprise)))` is
  bounded in [0.1,2]. `:precision-salience?` maps per-channel precision and
  pre/post KL surprise to sensory blocks, scaling observed salience while STI
  stays conserved because wages are fund-paid. In the single-path runtime the
  attention maps come from inference `Pi_ctrl` and novelty mass; the former
  scalar `holon.sensorimotor.precision-attention` module and runtime
  `:precision-gain?` bypass/EFE-risk/learning-rate seam were removed in
  Stage 5b. Learning-rate gain is available via the `:inference-gain?` option
  using `hierarchical-inference-control/gain-factor`.
- **Evaluation plan:** paired-seed comparisons use `holon.sweep/run-sweep` and
  `summarize-sweep` with baseline/off, feature-on and random-exploration
  placebo configs, reporting primary metric means with paired bootstrap CIs
  (the Stage 5 suite exercises on/off/placebo sweep summaries; Doom/MDP
  at-scale arms remain separate pre-registered evaluations).

Review follow-up `holon-33c` fixes seam findings across these mechanisms and
the earlier stack:
- telemetry progress diagnostics pool within-block noise (`:noise` source and
  finite reward filtering), capacity indicators guard spatial-pooler/RL
  heads, multi-seed pooling deep-pools nested snapshots, and sweep per-seed
  means/summary/report edge handling ignores missing seeds/NaN/nil kinds;
- runtime hierarchy runs closed pending then terminal current contexts after a
  deferred grounding tick, and `stable-curiosity-key` passes full post-scope
  ctx to custom grounding `state-fn`;
- perceptual lattice observed-parent blending uses only currently observed
  children and `predict-rates` weights children by per-edge co-observation
  share; polar frame
  scales tolerance from largest singular value and Gram-Schmidt completes
  rank-deficient frames;
- `grounding/outcome-utilities` uses multi-need post-move total drive for
  sojourn cost; runtime forwards top-level anti-dwell/distill config; graph
  diffusion and hierarchy portal diffusion use Bellman max backup; precision-gain
  scales learning rates not reward, with per-block channel precision/surprise;
  log-linear fusion reads normalized proposals (an arbiter's `:means` before its
  Thompson `:scores`), habitual distill divides by active `phi`
  count, TM action scores divide by predicted cells and preserve custom combine
  weights, and `make-policy` documents the unclipped current-step rho.

Post-active-inference cleanup `holon-k9t` tightens these seams:
- `.1` adds per-edge `:child-coobs` on lattice parents (extended by
  `link-child!`/`add-node`, persisted by `lattice.store`) and carries normalized
  child weights through `predict-rates`, posterior-NB/multistep forecasts and
  weighted rate/pnb kernels so shared children are weighted per edge, all-same
  child activity sums correctly, and coarse forecasts reconcile to active child
  shares.
- `.2` forwards saved shock/residual fields through pending deferred-grounding
  env results, strips current-step shock keys and uses prior regions in pending
  hierarchy contexts, gates current hierarchy execution on `defer-active?`, and
  keeps terminal close single-fire.
- `.3` copies `:skip-masks` before `spatial.online/change-hints` rebuilds them
  and leaves frozen maps hint-only without mutating caller masks.
- `.4` forwards `:basal-growth`/`:apical-growth` independently in
  `compute-pair-action`, preserving nil defaults.

## Hierarchy epic (`holon-e7h`): opt-in event-driven multi-timescale integration

Children `e7h.2`–`e7h.8` add the generic hierarchy as an opt-in, default-off
block of the same closed loop (no parallel planner/state stack, no engine
default or Doom artifact changes):

- **Shared substrate:** coordinator/levels reuse the runtime's grounding
  registry/outcome schema, shared action-space and feature-space/descriptor,
  EFE duration/top-down extensions, credit/reward/drive-delta inputs, agenda,
  attention, TM apical input and habitual joint SDR. Hierarchy state is
  validated optionally by `sm/validate-state`, deep-cloned by snapshot/restore,
  rebuilt fresh by reset and included in telemetry.
- **Event-driven clock:** level 1 aggregates primitive reward/need-deltas/
  events/damage over a sojourn; higher levels are dormant until lower boundary
  crossings bubble upward in one deterministic step, with bounded event queue
  and event clock. Option termination records elapsed duration, shared-schema
  outcome, portals and relabel/failure metadata; higher-level summaries bubble
  with lower-level sojourn aggregation.
- **Top-down bias, not override:** selected relational options project a
  sparse precision-weighted state-prior `V_top` (target basin + portal exits)
  into lower EFE via the shared decision stack. Precision is scaled by EFE
  margin/visit confidence and smoothly attenuated by local drive/urgency/floor
  proximity/surprise; local threat can veto the bias and recovery resumes when
  it clears. The lower EFE/habitual/arbiter/skill decision remains in control.
- **Emergent levels/consolidation:** slow-cadence spawn evaluates sustained
  residual evidence window, transition evidence, graph diameter > horizon,
  metastable timescale/dwell/flux partition, hysteresis cadences and max-level
  caps; flat bandit/reactive graphs do not spawn. Spawned levels receive
  aggregated portal/transition transfer and uniform DecisionLevel fields;
  top-level repartitions and level-1 partition changes route counts, outcomes,
  durations, failures/damage, portals and options through metastable transfer
  descriptors preserving unaffected rows/IDs. Duration-bound timeout and shared
  CUSUM shock interrupts record failed self-transition/failure/damage and replan
  once; unexpected reach exits apply separate weighted hindsight relabeling to
  the achieved-basin option.
- **Non-Bayesian/reflexive coupling:** enabled hierarchy adds per-level goal
  blocks to shared descriptor/feature space (default-off descriptor unchanged),
  feeds active option/goal SDR bits into TM apical input before efference copy,
  includes goal blocks in habitual `phi` so Q(lambda) learns option-conditioned
  reflexes, adds `:hierarchy/goal` to agenda/attention with goal-block focus
  matching, and telemetry exposes goal SDRs/active option/habitual confidence
  and proposal.
- **Clean-archive verification:** at source commit `87a1347` with the refreshed
  baseline, engine **817 / 202,806**, bench **42 / 2,832**, Doom unit
  **88 / 3,672**, Doom full+sidecar **98 / 3,714**, quality selftest
  **15 / 76**, quality gate PASS zero deltas, C0 PASS 20/20 byte-identical
  (`summary.edn` `e13be9b2...`, `rows.edn` `57600413...`, `calibration.edn`
  `f496e54e...`). `holon-e7h.9` (opt-in Doom adapter/eval) remains deferred.


## Review-5 batch (`holon-907`): hierarchy planning/runtime hardening

Without changing engine defaults, domain-generic layout or accepted
v5/v5-post-remediation/tuning-r1/S1b-2 artifacts:

- **Option-aware multi-hop planning & risk (`907.1`/`.2`):** relational
  options plan over sparse state-dependent (basin, option) rows using each
  continuation basin's own stay/reach options, real transition/outcome/
  duration statistics, portals/top-down prior and per-row parameter novelty;
  root candidate indices map directly to current-basin options without dense
  A*S*S rows. Failure/damage risk penalties use bounded posterior failure rate
  and normalized expected damage per attempt with configurable weights.
- **Terminal episode reset & fresh episode start (`907.3`):** terminal frames
  clear transient hierarchy level current/confidence/cache/active/top-down/
  goal-SDR state while preserving learned semi-Markov models, options,
  durations, portals, counters, goal IDs and config. The next episode's first
  frame initializes levels from the new external state without phantom
  partitioner/boundary/portal transitions; runtime terminal soft reset clears
  grounding `:current-id` so fresh observations resolve state.
- **Runtime wiring (`907.4`):** persistent region calibration shock regimes
  propagate to hierarchy shock/CUSUM/interrupts; decision top-down EFE opts
  use coordinator config for attenuation matching coordinator/telemetry
  precision; needs-derived hierarchy preferences fall back to the level0
  outcome schema when runtime grounding is absent.
- **Top-down cascade & active level (`907.5`):** boundary/interrupt updates
  cascade top-down (higher affected parent selects before lower levels) and
  active top-level/option metadata preserves the highest active level for
  stable agenda/attention/telemetry.
- **Partition sync, interrupts, metastable edges (`907.6`–`.8`):** Level1
  split/merge clears stale top-down/EFE caches and resyncs Level2+ mappings/
  models/options/portals/currents idempotently; failed interrupt/boundary
  stats decay once; timeouts apply only to reach options; max-degree unexpected
  exits skip new targets instead of evicting learned options; partitioner
  cumulative ID capacity is separated from active `:max-basins` (optional
  `:max-basin-ids` hard bound); portal transfers sum additively; disconnected
  weak components have positive spectral gap/strong timescale separation and
  can spawn.
- **Domain-neutrality guard (`907.10`):** engine source and tests use generic
  episode-start/terminal/need wording; layout scan rejects game/adapter tokens,
  env-state keywords and death/spawn-frame phrases while allowing generic
  region `:death`, hierarchy `:spawn` and system health-assessment terms.
- **Final verification:** clean-archive verification at source commit
  `6a81642` with refreshed baseline (`3f97452e...`): engine **843 / 203,140**,
  bench **42 / 2,832**, Doom unit **88 / 3,672**, Doom full+sidecar
  **98 / 3,714**, quality selftest **15 / 76**, clean quality gate PASS zero
  deltas, C0 PASS 20/20 byte-identical (`e13be9b2...`, `57600413...`,
  `f496e54e...`). See `QUALITY-BASELINE-REVIEW.md` and
  `HIERARCHICAL-PLANNING.md` §7 for provenance.

## Review-6 batch (`holon-9vq`): hierarchy transfer/cost/terminal/goal-SDR/lifecycle

Without changing engine defaults, domain-generic layout or accepted
v5/v5-post-remediation/tuning-r1/rfn/S1b-2 artifacts:

- **Transfer/sync preservation & portal remap (`9vq.1`):** hierarchy level
  transfer preserves/transfers learned Semi-Markov rows when membership shifts
  between existing basin IDs (old model returned unchanged only when both
  `:micro->basin` and `:adjacency` match); sync remaps higher-level portals
  exactly once even when old-model portals were empty and partition-projected
  portals were already remapped by lower-transfer.
- **Planning option costs (`9vq.2`):** hierarchy option EFE unwraps the
  planning context before reading `:costs`, so map/vector/scalar costs affect
  root and continuation scoring/selection.
- **Terminal learning & confidence (`9vq.3`):** terminal frames accumulate
  final reward/need-deltas/events/damage, close active relational options into
  semi-Markov transitions/outcomes/durations/failure/damage before transient
  reset, preserve `:confidence`/`:visits` across episodes, and record terminal
  `:last-grounded` external state IDs so `next-external-id` does not fall back
  to the previous state after terminal `:current-id` clearing.
- **Goal-SDR sync (`9vq.4`):** repartition option archiving refreshes/clears
  `:goal-sdrs` for the repartitioned level from its current valid option.
- **Cumulative registry capacity & init chain (`9vq.5`/`.6`):** shared
  `grounding/registry-capacity` gives relational level registries cumulative
  ID headroom (or explicit `:max-basin-ids` bound) while active basins stay
  capped; initializing Level1 from nil chains through uninitialized higher
  levels and selects top-down without resetting already-initialized levels.
- **Verification (`d0a7adc`):** clean-archive engine **848 / 203,186**, bench
  **42 / 2,832**, Doom unit **93 / 3,783**, Doom full+sidecar **103 / 3,825**,
  quality selftest **15 / 76**, quality gate PASS zero deltas against refreshed
  baseline (`6b78f5b7...`), C0 PASS 20/20 with summary/rows/calibration
  byte-identical; accepted artifacts and parked S1b-2 untouched. Provenance in
  `QUALITY-BASELINE-REVIEW.md`.

## `holon-e7h.9` opt-in hierarchy Doom adapter and separate evaluation

All Doom mapping/config stays under `demos/doom`; engine defaults and
domain-generic layout are unchanged. `doom.hierarchy` (adapter `0e8702c`)
opts the unified runtime into the hierarchy stage with the pre-registered
config `{:enabled? true :min-basin-size 1}`, rebuilds TM with apical width 16
for goal-block SDR context and, when `:episode-reset? true`, wraps the Doom
env so one persistent runtime runs across episodes with terminal soft reset
and sidecar reset on the next episode's first step; default-off
`doom.sensorimotor` runs are unchanged. `doom.hierarchy-eval`/aggregate/
report (`c4cc21d`, report fix `dc51df4`) implement the separate protocol in
`demos/doom/HIERARCHY-PREREGISTRATION.md` and committed artifacts under
`demos/doom/results/hierarchy/` (`ee3f22a`) with shards, summary,
diagnostics, episode JSONL, provenance, latency and report. Honest outcome:
level-1 basins/options emerged in 5/5 health and defend seeds and 1/5 basic
seeds, no level-2 spawn (criteria rejected), interrupts/timeouts occurred,
relabels 0, precision/habitual confidence/selectivity reported; the arm
trails all frozen v5 controls on all scenarios, no tuning/adoption/default
changes, accepted v5/v5-post-remediation/tuning-r1/rfn and S1b-2 untouched.
Quality baseline refreshed from clean archive `ee3f22a` with provenance in
`QUALITY-BASELINE-REVIEW.md`; aggregate reproduction is byte-identical and
all 15 committed shards re-ran byte-identically in the clean archive.

## Factored observation modalities (`holon-qdz.9`, Stage 0.5)

Opt-in observation modality factoring sits under grounding, the region action
model and EFE; the frozen flat schema remains the default and C0/accepted
artifacts are unchanged.

- **Factored schema (`holon.agent.grounding`):**
  `(make-outcome-schema needs events {:factored? true ...})` returns schema v2
  with `:mode :factored` and independent named modalities: one
  `:categorical` loss/stable/gain modality per need (`:need/<id>`) and one
  `:binary` or `:count` modality per event (`:event/<id>`, count specs
  `{:id :x :type :count :max-count n}`). `encode-outcome` returns
  `{modality-id outcome-index}` covering every modality, so simultaneous
  events (for example hit+kill) and gain+loss need changes are not
  winner-take-all; event collections encode presence and event maps encode
  counts. Legacy calls without `:factored?` still return schema v1 with flat
  entries/size and scalar encode results. `outcome-utilities` and
  `preferences-from-needs` return per-modality vectors in factored mode and
  legacy vectors otherwise; `log-preferences` converts either form for EFE.
  Optional per-modality precision weights can be set by `:modality-weights`.
- **Action model v2 (`holon.region.belief` / `belief-action-model`):** shared
  transition Dirichlet counts are unchanged. Factored models keep one dense
  conjugate Dirichlet count table per modality (`:modality-counts`), accept
  factored observation maps in `action-model-update` and expose
  `outcome-probs`, `action-outcome-likelihood`, `modality-outcome-probs`,
  `modality-row-alphas`, `factored-outcome-likelihood` and state-merge/shock/
  forget/combine support per modality. Legacy v1 maps, counters and APIs are
  bit-compatible; factored models are EDN-safe and validated by
  `validate-action-model`.
- **Additive EFE (`holon.agent.efe-math` / `holon.agent.efe`):** for factored
  models EFE computes per-modality expected utility, pragmatic cost, risk,
  ambiguity, entropy, state information gain and Dirichlet parameter novelty
  and sums them additively. Those of what is wished for count by
  `:modality-weights` (or modality `:precision`, default 1.0); what an outcome
  tells about the state and what is left to learn do not. A modality tells what
  those before it have not told (`told-by`), so all together never tell more than
  there is to know. Aggregate identities remain `pragmatic = kl + entropy`,
  `efe = pragmatic - info-gain`, with weights of 1.0 also
  `efe = risk + ambiguity`, and `total-efe = efe + cost - parameter-novelty`;
  per-modality detail is exposed in `:modality-terms`. `prepare-model` caches
  per-modality likelihood and novelty rows and refreshes only touched rows.
- **Dynamic preferences:** EFE accepts static per-modality preference maps and
  dynamic providers (`:preferences-fn` for a full map or `:modality-preferences-fns`
  keyed by modality id). Providers receive
  `{:depth :action :state-belief :next-state-belief :horizon :gamma}` at the
  root and every continuation depth, so need/event preferences are evaluated
  over trajectory depth/state rather than frozen at step 0. Runtime grounding
  preferences flow through `log-preferences`, allowing factored schemas with a
  matching factored action model to use the same decision path.

## Hierarchical active-inference promotion and single-path cutover (`holon-qdz.1`–`.7`)

Stages 0–5a built and evaluated the unified hierarchical active-inference
engine, and Stage 5b (`.7`) promoted it to the single runtime path after the
pre-registered Stage 5a gate passed (`:promote`; legacy comparators removed):

- **Single runtime path:** `holon.sensorimotor.runtime/make-runtime` always
  constructs the `:inference` state block and runs the hierarchical engine
  before every decision. The former `:inference-mode` (`:legacy`/`:hierarchical`)
  branch is gone. Runtime EFE consumes the exact tree-BP `state-belief` and
  control-channel `state-prior`/`state-prior-precision`; decisions use the
  unified inference-policy log-linear posterior only (linear combination
  removed).
- **Removed legacy seams:** runtime scope-soft centroid belief helpers and
  `:state-belief-mode` option; `src/holon/sensorimotor/precision_attention.clj`
  and `:precision-gain?` resolution/gating path; hierarchy-runtime heuristic
  top-down merge opts (`decision-opts`/`merge-decision-opts`),
  `attention-salience`, and `hierarchy/top-down-efe-opts`; linear
  `combine-proposals` path, `:weights-high`/`:weights-low` and
  `planning-uncertainty-threshold` options; pre-cutover benchmark legacy mode
  branches and the Stage 5a promotion runner (its artifact remains frozen).
- **Retained intentional modules:** `goals/attenuate-top-down-precision` (the
  canonical drive/floor/urgency/surprise/escape safety gate used by
  `inference-control/control-precision`); Bellman-max diffusion (`graph` and
  control channel); anti-dwell/settle and sojourn/escape shaping
  (`efe_extensions`/`grounding`/`goals`); hierarchy failure/damage risk
  penalties; deterministic greedy/beam EFE and option search; CUSUM `g_safe`
  shock/damage attenuation; exact conjugate region filters; Gamma-Poisson
  semi-Markov timing; sparse emission/coupling caps and EDN purity; hierarchy
  planner's persisted top-down potential/refresh for the hierarchy stage's own
  option planning; opt-in `:tm-motor-proposal?`, `:inference-gain?`,
  `:anti-dwell-*`, `:settle-weight`, `:habitual-distill-*` and nested
  `:hierarchical-inference :ablate` switches. In the `holon-qdz.10` retirement
  ablation (`bench/results/retirement-ablation/summary.edn`) only one of five
  scenarios, with two of five seeds, told the loops apart by more than 0.02.
  There the agent got more reward without the arbiter, and more if the habit
  learned distilled choices beside rewards, and less without the habit prior or
  the skill proposal.
  A habit that learns from distilled choices alone was not measured. The loops
  are retained for now, and runtime distillation targets the unified policy
  posterior. See
  [POST-CUTOVER-UNIFICATION.md](POST-CUTOVER-UNIFICATION.md).
- **Snapshots/telemetry/tests:** `:inference` is a required-by-runtime
  validated state block carried through snapshot/restore/reset and EDN;
  telemetry exposes `:inference` and top-level `:policy-complexity`; tests were
  updated to assert the single log-linear path and removal of legacy seams.
  C0 summary/rows/calibration hashes and accepted pre-cutover Stage 4/5a
  artifacts remain unchanged; quality baseline provenance is recorded in
  `docs/QUALITY-BASELINE-REVIEW.md`, and the post-cutover cleanup audit map is
  in [CUTOVER-CLEANUP-MAP.md](CUTOVER-CLEANUP-MAP.md).


Post-audit runtime/math cleanup (`holon-51n`) also fixes: refined decisions
keep action-vector/SDR consistent with the refined action and forward
action-space/TM extra weights; arbiter precision normalizes by active feature
count/prior variance; deferred pending shock captures env-observation and
region-calibration sources; calendar lattice weights are unweighted and store
format 3 remains backward-compatible with format-2 blobs; factored grounding
options are forwarded by runtime while unsupported hierarchy/semimarkov
consumers reject explicitly; spatial frozen mask rebuilds are copy-on-write;
and the inference-learning benchmark records calibrated free-energy excess
growth. Intentional control/safety tradeoffs (top-down attenuation gates,
CUSUM/shock safety, empirical control rows, active-option timing, learned
`G_l` weighting) remain intact.
