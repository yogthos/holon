# Hierarchical active-inference runtime integration

Status: **single promoted runtime path since Stage 5b (`holon-qdz.7`)**.
Stages 4/5a originally introduced this engine as opt-in (`:inference-mode
:hierarchical`) and evaluated it against legacy comparators; the pre-registered
Stage 5a gate passed (`:promote`). Stage 5b then removed `:inference-mode` and
the legacy seams, so every `holon.sensorimotor.runtime` now constructs the
`:inference` state and runs this engine. The pre-cutover Stage 4/5a artifacts
below remain frozen historical evidence.

```clojure
{:hierarchical-inference {...}   ; optional nested overrides
 :hierarchy {...}}                ; optional event-driven hierarchy stage
```

There is no runtime path without inference and no linear decision path.

## Runtime wiring

Namespaces:

- `holon.agent.hierarchical-inference-model`: config validation, chain/model
  sync, sparse emission/coupling caps, Level-0/Level-1+ log potentials and
  novelty mass.
- `holon.agent.hierarchical-inference-control`: separated control channel
  (active option lookup, perceptual prior `G_l`, `V0` subgoal seed from
  `inference-control`, bounded Bellman-max diffusion over action-model rows,
  `Pi_ctrl` state-prior projection), inference-derived attention maps, learning
  gain and the log-linear policy combine config.
- `holon.agent.hierarchical-inference`: per-step orchestration, post-step
  shock/damage pending signals and inference telemetry summary.
- `holon.agent.hierarchy-runtime`: runtime wiring helpers (`attach-inference`,
  `finalize-inference`, `decision-efe-opts`, `refine-decision`,
  `attention-opts`, `learning-gain`, `telemetry-extras`) plus optional
  hierarchy coordinator/telemetry integration.

On each decision tick:

1. **Perception (`inference-model`)** — `emission` sparse Bernoulli model
   scores the shared sparse feature SDR bits for grounded state IDs; Level-0
   `log psi_0` combines emission likelihood, the action-model transition prior
   (`prev-q` from the previous tree-BP marginal, previous action) and exact
   conjugate region channel predictive probabilities (previous runtime region
   channel nodes, discrete outcomes only). Level `l>=1` `log psi_l` uses exact
   `inference-perception/semimarkov-log-prior` Gamma-Poisson sojourn hazards
   and Dirichlet exit rows from the hierarchy level semi-Markov model. An
   episode begins with the agent being put somewhere, so its first inference
   has none of these priors: `post-step` drops the last marginals when the
   episode has ended.
2. **Inference (`inference-learning/observe-step`)** — exact single-pass tree
   BP over the level chain, sparse coupling counts `N_l` updated from pairwise
   joints with innovation weighting/forgetting and resynchronized `log G_l`,
   bounded precision sweeps (`Pi_l`), and CUSUM/shock control-precision safety
   using pending environment damage/shock signals.
3. **Emission update** — sparse `c_{s,j}` counts updated from Level-0
   responsibilities with forgetting/pruning and caps; novelty mass comes from
   the pre-update emission likelihoods with a virtual novelty state.
4. **Control channel** — active hierarchy option gives `G_l(c|p)` from
   learned coupling counts and partition membership. It is that of the highest
   level that chose among several options: one that nothing was compared with is
   no goal, and without a goal the decision has no state prior. `V0` from
   `inference-control/subgoal-seed`, diffused over action-model empirical
   transition rows with bounded Bellman-max backup; `Pi_ctrl` from
   `control-precision` (per-level `Pi_l`, planning uncertainty, floor/drive/
   urgency/surprise safety gates via `goals/attenuate-top-down-precision`,
   shock attenuation and negative-recovery-velocity velocity gates). The
   hierarchical planner's persisted `:top-down` potential/refresh remains
   internal to the hierarchy stage's own option planning; runtime decisions no
   longer use the removed heuristic `hierarchy-runtime/decision-opts` merge.
5. **Decision** — soft inferred `q_0` tree-BP belief is the only state-belief
   path (scope-soft centroid helpers removed); the control channel provides
   `:state-prior`/`:state-prior-precision`; the unified `inference-policy`
   log-linear posterior (habitual warmup prior, EFE likelihood, arbiter raw
   precision relative to `prior-var`, spread-scaled skill, counterfactual TM)
   is the only combination path (linear `:weights-high`/`:weights-low` removed)
   and exposes `:policy-complexity`. Attention maps use inference `Pi_ctrl`
   precision and novelty mass via `precision-salience?` (the scalar
   `holon.sensorimotor.precision-attention` module and `:precision-gain?` path
   were removed); optional learning-rate gain uses
   `hierarchical-inference-control/gain-factor` under `:inference-gain?`.
6. **Preserved components** — `goals/attenuate-top-down-precision` as the
   canonical safety gate; Bellman-max diffusion; anti-dwell/settle and
   sojourn/escape shaping; hierarchy failure/damage risk penalties;
   deterministic greedy/min-continuation EFE and option search; CUSUM `g_safe`
   shock/damage attenuation; exact conjugate region filters; Gamma-Poisson
   semi-Markov timing; sparse caps and EDN purity; habitual/arbiter/credit/
   agenda and existing hierarchy/meta-stable/transfer mechanics.

## Unified architecture and math

The promoted engine is one active-inference loop over a factorized generative
model and a single precision-weighted policy posterior:

- **Hierarchical latent chain.** Variables `c_l` run from grounded states
  `l=0` through the active hierarchy basins `l>=1`. Unary log potentials
  `psi_l(c_l)` combine sparse Bernoulli emission likelihoods, Level-0
  action-model transition/region-channel predictive factors, and Gamma-Poisson
  semi-Markov sojourn hazards plus Dirichlet exit rows at higher levels.
  Pairwise conditionals are tempered empirical coupling priors
  `log Gtilde_l(c|p,Pi_l) = Pi_l log G_l(c|p) - log Z_l(p,Pi_l)`, where
  `N_l(p,c)` counts update from pairwise joints with forgetting, pruning and
  `log G_l` resynchronization. Exact single-pass upward/downward sum-product
  tree BP returns normalized marginals, parent-child joints, log partition/free
  energy `F_t`, and bounded precision-sweep gradients (`Pi_l` in
  `[min-pi,max-pi]`).
- **Sparse emission and novelty.** For each grounded state `s`, active SDR bit
  counts `c_{s,j}` give predictive rates
  `p_{s,j}=(alpha0+c_{s,j})/(alpha0+beta0+n_s)` and a sparse log-likelihood
  `Z_s + sum_{j in x} log(p_{s,j}/(1-p_{s,j}))`; a virtual prior-rate novelty
  state produces `:novelty-mass`. Counts prune below thresholds and obey
  `:emission :max-bits-per-state`/`:max-observe-bits` caps.
- **Control channel.** The active hierarchy option defines `G_l(c|p)` and a
  subgoal seed `V0` (stay uses `G_l`; reach blends target prior and empirical
  portal exit probabilities). `V0` diffuses backward with bounded Bellman-max
  backup over action-model transition rows, by the best action of each state:
  `V_{k+1}(s) = max(V0(s), decay * max_a sum_t P(t|s,a) V_k(t))`. Control precision is
  `Pi_ctrl = Pi_l (1-u_plan) g_safe`, where `g_safe` combines shock attenuation,
  negative-recovery-velocity penalty, and the canonical
  `goals/attenuate-top-down-precision` drive/floor/urgency/surprise/escape gate.
  `u_plan` says how much better the best option is than the second best. With
  one option there is no second and nothing is known of that, so the level gives
  no goal and the next one below that had a choice does.
  The resulting sparse state prior and precision enter EFE.
- **Decision/policy posterior.** EFE supplies scored actions (`-total-efe`,
  higher better) over recursive rollout with anti-dwell/settle and risk terms.
  The log-linear policy fuses EFE likelihood, habitual warmup prior,
  center-precision-weighted arbiter scores, spread-scaled skill, counterfactual
  TM and generic extra proposals: logits are summed centered log terms, one
  softmax gives action probabilities, and `KL(combined||habitual)` is
  `:policy-complexity`. Canonical sampling uses persistent `:action-rng-state`;
  explicit `:selection-mode :argmax` remains an evaluation option.
- **Episodic working context.** Optional retrieval runs after scope and before
  hierarchical inference. What it recalls counts as far as it is trusted
  (`:weight-scale`, from 0 to 1), once in each place: in the view of the action
  model that the temporal prior and the planner use, and in the emissions, ways
  out, transition rows, durations and risks that the inference pools itself.
  Without any trust all is as if nothing had been recalled. It counts for what
  is decided only: the inference learns from what was sensed, and its next step
  follows upon that.
  What is recalled of a place without a state goes to the states of the action
  model that are not used yet, which stand for all that is unknown. A model with
  every state in use has none. Then that part is shared out by the learned row
  (`transition-view-row`): a careful fallback that is not complete, as the row no
  longer says that part of it is open. Phase 0 leaves that as it is. An open mass
  that is kept at any capacity needs an entry of its own in the row, which is for
  the engine on frames and places.
  Host-owned stores never enter snapshots. Bounded
  pure-EDN working entries hydrate normalized predictive overlays, which are
  weighted by pre-update expert log score and evicted on TTL/regime changes
  without leaving stale overlay state. When they made a prediction worse, the
  next step is inferred twice from the same beliefs, with and without them, and
  the pass with the lower free energy is kept. The other one leaves nothing
  behind, and there is never more than one such rerun in a step.
- **Preserved control/safety/approximation modules** are separated from the
  removed ad hoc seams by `docs/CUTOVER-CLEANUP-MAP.md`: canonical safety gate,
  Bellman portal/control diffusion, anti-dwell/settle/sojourn shaping, risk
  penalties, deterministic greedy/beam EFE/option search, CUSUM `g_safe`,
  exact conjugate filters, Gamma-Poisson semi-Markov timing, sparse caps and
  EDN purity.

### Sparse caps and bounded latency

`:hierarchical-inference` defaults bound every per-tick loop:

- emission: `:emission :max-bits-per-state` (256), active observation bits
  `:max-observe-bits` (64), sparse count pruning/support thresholds;
- coupling: `:max-coupling-entries` (256) global sparse `N_l(p,c)` cap with
  log-G resynchronization after pruning; chain edges follow hierarchy levels;
- precision: `:learner :precision-sweeps` (1) and `:max-sweeps` (<=8),
  `Pi_l` in `[min-pi, max-pi]` (default `[0.05, 5.0]`);
- control: `:diffusion-steps` (8, <=64), `:diffusion-decay` (0.85).

`:hierarchical-inference` nested ablation switches (`:ablate`) are real config
paths: `:emission?`, `:coupling?`, `:precision?`, `:goal?`,
`:shuffle-goal?`, `:control?`, `:learn-coupling?`, `:tree-bp?`,
`:shuffle-coupling?`, `:free-energy-growth?`, plus `:learn? false` for frozen
inference controls. Optional runtime features (`:tm-motor-proposal?`,
`:inference-gain?`, `:anti-dwell-*`, `:settle-weight`, `:habitual-distill-*`)
remain opt-in.

### State, snapshots and telemetry

Every runtime has the validated `:inference` integrated state block
(`holon.sensorimotor/validate-state`), carried through snapshot/restore/reset
and EDN round-trips. `holon.sensorimotor.runtime/derive-telemetry` exposes
`:inference`:

- `:free-energy` / `:tree-free-energy` (`F_t`), `:precisions` /
  `:per-level-precision` (`Pi_l`), `:novelty-mass`;
- `:outer-sweeps`, `:converged?`, `:stalled?`, `:gradient-norm`;
- `:shock?`, `:shock-sources`, `:pi-control`, `:g-safe`;
- `:coupling-entries`, `:emission-bits`, `:active-level`, `:goal-support`,
  `:state-belief`.

`:policy-complexity` is exposed top-level and inside `:inference`.

## Held-out sweep evaluation

### Current single-path ablation runner

```sh
jolt -A:bench -m holon.bench.hierarchical-inference
```

The current runner writes canonical
`bench/results/hierarchical-inference-single-path/summary.edn`. Latency fields
are host-specific. All others repeat from run to run, which
`bench/test/holon/bench/hierarchical_inference_test.clj` verifies on a smaller
sweep. No test compares the recorded values with what the code gives now: record
them again after a change of behavior. Default protocol:
held-out seeds `[11 12 13 14 15]`, two episodes/seed, deterministic pure-Jolt
scenarios `:basic`, `:health_gathering`, `:defend_the_center`,
`:wide_multiroom` and `:multi_room_sparse`. **These are offline Doom-shaped
task stand-ins; the external ViZDoom sidecar is not invoked and these are not
ViZDoom simulator results.** Current arms: `:hierarchical`,
`:frozen-hierarchical` (`:learn? false`), `:random-exploration`, and nested
ablations `:fixed-G`, `:fixed-Pi`, `:top-down-only`, `:no-emission`,
`:no-habit-prior`, `:no-F-growth`, `:shuffled-coupling`, `:zero-Pi`,
`:no-coupling`, `:shuffled-goal`. No legacy inference-mode comparator arms
remain runnable.

Recorded canonical artifact:
`bench/results/hierarchical-inference-single-path/summary.edn` (SHA-256
`462b68eec7abe0f0a3afce509ea65df67ab0224e860b4a97899bffd18c1ea681`), written by
the command above. All numbers of this section are read from it. Mean reward /
success rate:

| Scenario | hierarchical | frozen | random | no-habit-prior | shuffled-goal |
|---|---:|---:|---:|---:|---:|
| basic | 0.965 / 1.00 | 0.965 / 1.00 | 0.588 / 0.70 | 0.965 / 1.00 | 0.965 / 1.00 |
| health_gathering | 0.990 / 1.00 | 0.990 / 1.00 | 0.950 / 1.00 | 0.990 / 1.00 | 0.990 / 1.00 |
| defend_the_center | 0.977 / 1.00 | 0.977 / 1.00 | 0.715 / 0.90 | 0.977 / 1.00 | 0.977 / 1.00 |
| wide_multiroom | 0.930 / 1.00 | 0.930 / 1.00 | -0.090 / 0.10 | 0.930 / 1.00 | 0.702 / 0.80 |
| multi_room_sparse | 0.956 / 1.00 | 0.956 / 1.00 | 0.232 / 0.40 | 0.956 / 1.00 | 0.956 / 1.00 |

Paired-seed hierarchical minus random-exploration contrasts: basic
`+0.377 [0.019, 0.833]`, health_gathering `+0.040 [0.022, 0.054]`,
defend_the_center `+0.262 [0.065, 0.470]`, wide_multiroom
`+1.020 [0.800, 1.130]`, multi_room_sparse `+0.724 [0.360, 1.080]`.
On wide_multiroom `shuffled-goal` is behind the full arm
(`+0.228 [0.000, 0.456]`): with a wrong goal two of the ten episodes do not get
there. All other ablations get the same reward as the full arm from every seed,
`zero-Pi` too: the right goal does no good in these scenarios. All capacity-cap
checks (`coupling-entries`, `emission-bits`, `outer-sweeps`) are true.
Hierarchical mean step latency is 3.50-11.38 ms across scenarios, within the
25 ms budget, and 3.97-6.42 ms with frozen inference, on a machine that was busy
with other work. The highest is that of basic with the full arm, which runs first
and includes the warm-up of the process.

### Limitations

- All benchmark scenarios are deterministic offline pure-Jolt stand-ins shaped
  like Doom/multi-room tasks; no ViZDoom simulator runs or external sidecar
  validation are claimed here.
- The five seeds are not five independent runs. All arms but
  `:random-exploration` get at most two different rewards from them on basic and
  wide_multiroom, and one on health_gathering, as the seed does little more there
  than set the start of an episode. The intervals count each seed as a run of its
  own and are narrower than that warrants.
- Short horizons make several mechanism ablations tie the full arm; the
  multi-level chain and F-growth routing are exercised by focused unit tests
  rather than long-horizon benchmark separation.
- Exact tree BP is exact on the active level chain; it does not replace
  general loopy graphical inference. Sparse caps intentionally trade exact
  full-table counts for bounded memory/latency.
- `:inference-gain?`, `:tm-motor-proposal?`, `:hierarchical-inference
  :ablate` and habitual-distillation rate thresholds remain opt-in controls;
  default behavior is the ablation-free single path. The `holon-qdz.10`
  retirement ablation (`bench/results/retirement-ablation/summary.edn`) retires
  no loop, but says little of what each is worth: only wide_multiroom tells the
  arms apart by more than 0.02, and only with two of the five seeds. With those
  the arbiter cost reward, the habit prior and the skill helped, and TD learning
  with posterior distillation beside it did better than TD learning alone.
  Distillation alone was not measured.
  Runtime distillation targets the unified policy posterior. Curiosity/credit
  and TM/scope/lattice factors are explicitly justified retained streams; see
  [POST-CUTOVER-UNIFICATION.md](POST-CUTOVER-UNIFICATION.md).

### Frozen pre-cutover Stage 4/5a evidence

The Stage 4 (`bench/results/hierarchical-inference/summary.edn`) and Stage 5a
(`bench/results/inference-promotion/summary.edn`) artifacts were produced
before the cutover with the then-available `:legacy` comparator modes. They
are retained unchanged as historical gate evidence and are guarded by
`holon.bench.hierarchical-inference-test` and
`holon.bench.inference-promotion-test`; the Stage 5a runner was retired with
the legacy modes. See
[INFERENCE-PROMOTION-GATE.md](INFERENCE-PROMOTION-GATE.md) and
[S5A-PREREGISTRATION.md](S5A-PREREGISTRATION.md) for the pre-registered
protocol, gate decision `:promote`, contrasts and limitations.

Pre-cutover Stage 4 recorded mean reward / success rate
(`bench/results/hierarchical-inference/summary.edn`, historical; the scenarios
have been rebuilt since, so do not compare it with the table above):

| Scenario | hierarchical | legacy-hierarchy | legacy-noskill | frozen-hierarchical | random-control |
|---|---:|---:|---:|---:|---:|
| basic | 0.044 / 0.60 | -0.038 / 0.30 | -0.038 / 0.30 | 0.044 / 0.60 | -0.050 / 0.50 |
| health_gathering | 2.350 / 0.50 | -0.200 / 0.00 | -0.200 / 0.00 | 2.350 / 0.50 | 1.840 / 1.00 |
| defend_the_center | 0.599 / 0.20 | -0.912 / 0.00 | -0.912 / 0.00 | 0.599 / 0.20 | -0.610 / 0.30 |
| wide_multiroom | 0.898 / 1.00 | 0.658 / 0.80 | 0.658 / 0.80 | 0.898 / 1.00 | 0.228 / 0.40 |

Paired-seed hierarchical minus legacy-hierarchy reward contrasts in that
artifact: health_gathering `+2.550 [2.550, 2.550]`, defend_the_center
`+1.511 [0.000, 4.331]`, wide_multiroom `+0.240 [0.040, 0.440]`, basic
`+0.082 [-0.042, 0.230]`. Capacity checks were all true with zero
pressure/saturation flags and latency stayed within the 25 ms budget.


## Post-audit defect fixes (`holon-51n`)

- **Level 0 state/emission allocation:** emission nodes are keyed by allocated
  slot index; unallocated slots are masked from Level-0 psi and novelty mass,
  emission updates touch only active slots, novelty mass applies
  `emission/sdr-precision`, and external-id binding preserves slot coupling
  counts.
- **Perception/control seams:** Level-0 channel potentials use current-tick
  regions and state-specific region channel nodes; Level-1 temporal priors
  condition hazards and exits on the active hierarchy option; observation-bit
  caps project across all feature blocks instead of chopping high-offset
  blocks; attention maps are computed per sensory block from predictive support
  and novelty.
- **Learning/control:** uncertainty maps to the surprise veto in control
  precision and learner step data; coupling-count decay is scaled per parent
  by responsibility so unvisited rows persist; free-energy spawn residuals are
  calibrated as excess over a running baseline; control diffusion uses sparse
  empirical transition rows; hierarchy option planning receives inferred `q_l`
  by basin ID, together with the top-down prior of the parent. If the partition
  has changed since the inference, each microstate takes its part of the mass
  along to the basin it is in now. The next inference of the episode starts from
  it in the same way.
- **Boundaries:** runtime forwards `:factored?`/`:modality-weights` when
  building a default outcome schema; hierarchy and semimarkov explicitly reject
  factored schemas that only support flat outcome indices; lattice store format
  3 loads legacy format-2 blobs without `:child-coobs` by zero-initializing
  them; calendar lattice mode ignores child co-observation weights; frozen
  spatial maps rebuild skip masks on a copy.
