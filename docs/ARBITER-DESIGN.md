# Bayesian priority arbiter design and A1 pre-registration

Status: A1 frozen pre-registration (2026-12-18), committed docs-only before any
arbiter code or run. This document is generic engine/bench design; no Doom
files, existing defaults, or S1b-2 spatial work were changed by A1 (S1b-2
later landed as a stopped preflight baseline under the 2026-12-19 scope-change
amendment). A1 has no
adoption/default change: PASS proceeds to Doom v5 pre-registration; FAIL
requires root-cause before any rerun, and any mechanism/value change requires
an amendment before rerun.

Motivation and literature context are in the priority-arbitration research
brief (`~/.cache/holon-research/priority-arbitration-research.md`); the
architecture addendum (section 8) motivates the design-only region lifecycle
appendix at the end of this document.

## A1 pre-registration (frozen)

### 1. Generic engine module (`holon.agent.arbiter`)

New namespace `holon.agent.arbiter` (`src/holon/agent/arbiter.clj`) with tests
in `holon.agent.arbiter-test` registered in `test/holon/test_runner.clj`.
Opt-in only; no existing default path or engine default changes; no domain
tokens.

Mechanism: per-candidate diagonal Gaussian Bayesian linear payoff model over
sparse binary features. Feature indices lie in `[0, :feature-width)`; active
features have weight 1 (sparse binary vector). Each active candidate `id` has
mean vector `mu` and variance vector `v` of length `W = :feature-width`.

`make-arbiter` options and frozen defaults:

| option | frozen value/default |
|---|---|
| `:feature-width` | `W` (required positive integer) |
| `:prior-var` | `0.01` (positive and finite; applies per feature; initial `mu_j = 0`, `v_j = prior-var`) |
| `:sigma2` | `0.02` (positive observation noise variance) |
| `:forget` | `0.999` (variance inflation factor in `(0,1]`) |
| `:explore` | `:thompson` (alternative `:greedy`) |
| `:tau` | `1.0` (non-negative Thompson temperature) |
| `:seed` | RNG seed passed to `holon.rng/make-rng` (runner passes `seed+1000`; if omitted default `20261219`) |

Candidate IDs are arbitrary stable comparable values; there is no fixed `K`.
Tie-breaking uses deterministic lowest-ID order: numbers compare numerically,
other values compare by `pr-str` (toy uses integer IDs 0, 1, 2).

Operations:

- `select [arb features-by-id]`: evaluate all active candidates (every active
  candidate must have an entry in `features-by-id`; entries map candidate id to
  a sparse collection of distinct feature indices in `[0,W)`). For candidate
  with active features `S`:
  - posterior mean `m = sum_{j in S} mu_j`
  - predictive variance `pv = sum_{j in S} v_j`
  - `:thompson` score `= m + tau * sqrt(max(pv, 1e-12)) * z`, where
    `z ~ N(0,1)` drawn via Box-Muller from the arbiter's separate RNG stream
    (two `holon.rng/next-double!` draws per active candidate, active
    candidates processed in deterministic lowest-ID order)
  - `:greedy` score `= m` (no RNG draw/advance)
  Choose max score; ties choose lowest candidate ID. Return `[arb' info]`
  where info contains `:chosen id`, `:means {id m}`, `:vars {id pv}`,
  `:sds {id sqrt(pv)}`, `:precisions {id (/ 1.0 (+ pv 1e-12))}`,
  `:scores {id score}`. No state update except RNG advance (Thompson only).
- `observe [arb id active-features y]`: `id` must be active. If
  `forget != 1.0`, first inflate ALL `W` variances of that candidate:
  `v_j <- v_j / forget` (means unchanged). Compute
  `err = y - m` with `m = sum_{j in active} mu_j`,
  `denom = sigma2 + sum_{j in active} v_j`. For each active `j`:
  `mu_j <- mu_j + (v_j / denom) * err`; `v_j <- v_j - (v_j * v_j) / denom`.
  Inactive features keep their (possibly inflated) values. Other candidates
  are unchanged. Return `arb'`.
- Dynamic candidates (`no fixed K`):
  - `add-candidate [arb id]`: error if `id` is currently active. If `id` is
    archived, restore its retained posterior state exactly; otherwise create a
    fresh state with `mu_j = 0`, `v_j = prior-var`. Stable IDs never reused for
    new candidates is a caller contract; re-adding an archived ID restores
    retained state.
  - `retire-candidate [arb id]` / option `{:drop? true}`: error if `id` is not
    active. Default archives state under the same `id`; `{:drop? true}`
    discards it. Retired IDs remain in archive until dropped or re-added.
  - `active-candidates [arb]`: inspect active IDs (deterministic lowest-ID
    order). Candidate/archived-state inspection helpers are optional and
    should not mutate state.
- Tests (written and observed failing before implementation):
  add/retire/identity/state-retention/drop/no-fixed-K (e.g. 6+ candidates);
  exact `select`/`observe` math; forgetting variance inflation; Thompson
  sampling exploration frequencies and zero-variance/separation determinism;
  greedy tie-break; precision/uncertainty outputs; determinism given seed;
  validation/error cases (bad options, missing features, out-of-range indices,
  duplicate/inactive operations).

### 2. Competing-priorities toy (`holon.bench.arbiter-a1`)

New namespace `holon.bench.arbiter-a1`
(`bench/src/holon/bench/arbiter_a1.clj`), tests
`holon.bench.arbiter-a1-test` registered in
`bench/test/holon/bench/test_runner.clj`. Generic; no domain tokens. Results
under `bench/results/arbiter-a1/`.

Environment (no termination):

- Three needs `h_i in [0,1]`, `i=0,1,2`. Each episode starts with independent
  `h_i = 0.55 + 0.20 * U(0,1)` drawn from the environment RNG (i=0,1,2 order).
- 100 steps per episode. Each step:
  1. sample context `c` uniformly from `{0,1,2,3}` from env RNG
     (`next-int! r 4`);
  2. decay all needs by `0.05`, clamped `>= 0` (`hd = max(0, h-0.05)`);
  3. choose action `a in {0,1,2}`;
  4. draw one uniform env RNG value per step consumed regardless of action
     (common random numbers); success is Bernoulli with probability
     `P[c][a]` using that draw;
  5. on success `h_a <- min(1, h_a + 0.5)`; otherwise unchanged;
  6. step reward `y = D(h_before) - D(h_after)` where
     `D(h) = sum_i (1 - h_i)^2`, `h_before` is the pre-step need vector and
     `h_after` is the post-decay/post-success vector;
  7. episode return is `sum_t y_t`; secondary metric: critical-step fraction
     = fraction of steps where any `h_i < 0.10` after the step (post-success).

Phase matrices:

- `P1` rows `c=0..3`, columns `a=0..2`:
  `[[0.95,0.50,0.10],[0.10,0.95,0.50],[0.50,0.10,0.95],[0.50,0.95,0.10]]`
- `P2` = `P1` with actions 0 and 2 swapped in every row:
  `[[0.10,0.50,0.95],[0.50,0.95,0.10],[0.95,0.10,0.50],[0.10,0.95,0.50]]`

Context bits for singleton features: `s1 = (c >= 2 ? 1 : 0)`, `s2 = c mod 2`.

Training/protocol per seed `seed in {1,2,3,4,5}`:

- 120 training episodes = 12,000 steps. Episodes 0..99 use `P1`; episodes
  100..119 use `P2`.
- Training env RNG seed = `seed` (continuous across all training episodes).
  Arbiter RNG seed = `seed + 1000`.
- Each training step passes the chosen candidate's features computed from the
  pre-step `h` (`h_before`) and context `c` and realized `y` to `observe`.
- Pre-change evaluation follows episode 99 before any `P2` training: 250 fresh
  evaluation episodes on `P1` with separate eval env RNG seed `seed + 10000`;
  no updates. Then resume training on `P2` episodes 100..119 with continuous
  training env RNG state (pre-eval RNG state does not touch training).
- Post-change evaluation follows episode 119: 250 fresh episodes on `P2` with
  eval env RNG seed `seed + 20000`; no updates.
- Evaluation action selection is greedy posterior mean (no exploration RNG
  draw) for all arbiter arms; fixed/oracle arms use their own deterministic
  rules (ties lowest action index `a`).

Sparse binary candidate feature sets for candidate/action `a` (using pre-step
`h` and context `c`; `b = min(4, floor(5 * h_a))`):

- Full `W=30`: `0` bias; `1..5` own-need bucket one-hot (`1+b`); `6..9`
  context one-hot (`6+c`); `10..29` bucket x context (`10 + 4*b + c`).
- `no-conjunction` `W=8`: `0` bias; `1..5` bucket (`1+b`); `6` active iff
  `s1=1`; `7` active iff `s2=1`.
- `no-context` `W=6`: `0` bias; `1..5` bucket (`1+b`).
- `no-need` `W=5`: `0` bias; `1+c` context one-hot.

Arms (all 5 seeds, all reported):

| arm | frozen definition |
|---|---|
| `bayes-arbiter` (A) | full `W=30`; `:thompson`; `tau=1.0`; `forget=0.999`; `prior-var=0.01`; `sigma2=0.02` |
| `bayes-no-forget` (B) | full `W=30`; `:thompson`; `forget=1.0`; other defaults |
| `bayes-greedy` (C) | full `W=30`; `:greedy`; `forget=0.999`; other defaults |
| `bayes-no-conjunction` (D) | `W=8`; `:thompson`; `forget=0.999`; other defaults |
| `bayes-no-context` (E) | `W=6`; `:thompson`; `forget=0.999`; other defaults |
| `bayes-no-need` (F) | `W=5`; `:thompson`; `forget=0.999`; other defaults |
| `fixed-headroom-avg` (G) | static, no learning, context-blind: `hd=max(0,h-0.05)`; for each `a`, `hs=hd` with `hs_a=min(1,hd_a+0.5)`; `value_a = D(h) - (0.5*D(hs) + 0.5*D(hd))`; argmax tie lowest `a` |
| `fixed-urgency` (H) | `argmin_a h_a`, tie lowest `a` |
| `myopic-oracle` (I) | reference (not learned): uses true `P` of current phase; `value_a = D(h) - (P[c][a]*D(hs) + (1-P[c][a])*D(hd))`; argmax tie lowest `a` |

All arms are run with the same episode initial distribution, training env RNG
streams, and evaluation env RNG seeds; per-episode training returns (120) and
10-episode block means (12 blocks over episodes 0..119) are recorded for every
arm/seed (including static/oracle arms for reporting).

Metrics and artifacts:

- Per-seed pre-change and post-change evaluation: mean episode return
  (primary at each phase), and critical-step fraction over 250x100 steps.
- Per-seed training returns (120 episodes) and 10-episode block means (12
  blocks), plus training critical-step fraction for reporting.
- Paired-seed bootstrap over 5 paired per-seed differences: 10,000 resamples,
  RNG seed `20261217`, percentile 95% CI (2.5/97.5 quantiles), mean and
  per-seed differences.
- `bench/results/arbiter-a1/summary.edn` plus per-arm-per-seed shards
  containing all metrics, contrasts/CIs, gates, arm configs, seed/data
  provenance and timing; timing fields are excluded from same-seed numeric
  reproduction checks.
- Latency measurement (pre-specified): standalone warmup 1000 iterations then
  2000 timed iterations on `bayes-arbiter` full `W=30`, 3 active candidates
  ids `0,1,2`, arbiter seed `20261217`; iteration uses context `c=1`, pre-step
  features for `h=[0.8,0.4,0.2]` (`{0 [0 5 7 27], 1 [0 3 7 19],
  2 [0 2 7 15]}`), calls `select` then `observe` on chosen id with its
  features and `y=0.05`; report median/mean/p99 ms. Target median `<=0.1 ms`,
  p99 `<=0.5 ms`; rerun standalone if host noise; root-cause if exceeded.
- Runner command documented in results doc; same-seed rerun must reproduce
  numeric artifacts exactly excluding timing fields.

### 3. Gates (all required for A1 PASS; no relaxation)

- **G1 naive-blending/context:** pre-change `P1` mean eval return
  `bayes-arbiter - fixed-headroom-avg` CI lower `> 0` AND
  `bayes-arbiter - bayes-no-context` CI lower `> 0`.
- **G2 signal combinations:** pre-change `P1` mean return
  `bayes-arbiter - bayes-no-conjunction` CI lower `> 0`.
- **G3 nonstationary re-prioritization + forgetting:** post-change `P2` mean
  return `bayes-arbiter - bayes-no-forget` CI lower `> 0`; pre-change `P1`
  mean return `bayes-arbiter - bayes-no-forget` CI lower `> -0.02`
  (non-inferiority delta 0.02); post-change `P2` mean return
  `bayes-arbiter - fixed-headroom-avg` CI lower `> 0`.
- **G4 exploration/posterior sampling:** post-change `P2` mean return
  `bayes-arbiter - bayes-greedy` CI lower `> 0` (report pre-change too).
- **G5 operational:** frozen pre-registration docs commit before code;
  tests-first (failing tests added before implementation); engine + bench +
  demo suites green; engine generic/no domain tokens; existing defaults/off
  paths bit-identical; dynamic-candidate unit tests pass; deterministic
  same-seed rerun reproduces numeric artifacts (timing excluded); latency
  target median `<=0.1 ms`, p99 `<=0.5 ms` standalone with warmup; no
  Doom/scenario files touched.

A1 has no adoption or default change. PASS proceeds to Doom v5
pre-registration; FAIL requires root-cause before any rerun.

### 4. Commit and reporting sequence

1. `docs/ARBITER-DESIGN.md` frozen A1 pre-registration + region lifecycle
   appendix (docs only), push.
2. Failing tests commit(s) for `holon.agent.arbiter` + `holon.bench.arbiter-a1`
   including test-runner registrations, push.
3. Implementation + bench harness/runner, push.
4. Artifacts under `bench/results/arbiter-a1/` + `docs/ARBITER-RESULTS.md`
   report (tables, per-seed curves, CIs, gates pass/fail, latency, region
   lifecycle appendix status), push.

S1b-2 changes were not part of A1 and were landed later as the stopped
preflight baseline `04333ce` under the 2026-12-19 scope-change amendment.

## Appendix: Region<->Bayesian decision-node lifecycle (design only; not implemented in A1; to fold into S1c amendment)

This appendix is design-only and is not implemented by A1. It records the
lifecycle contract to fold into the S1c amendment before any S1c
implementation or dynamic region/decision-node testbed. It complements, and
does not replace, the S1c column/region identity/output contract.

- **Stable IDs and epochs:** column IDs and region IDs are never reused,
  allocated monotonically at birth, and remain stable across layout/address
  churn and local-model training. Region-map and output epochs are versioned;
  attach/transfer/retire and consumer updates happen only at committed epochs.
  Checkpoints/restores validate exact IDs/epochs or fail deterministically.
- **Region birth and event stream:** the region lifecycle publishes a
  deterministic region event stream (birth/split/merge/death, code-space
  ownership changes, output placement changes). On region birth, the
  lifecycle creates/attaches a Bayesian lattice node for that region via the
  event stream (same lifecycle as `add-node`/`link-child!`), with parent/child
  source links derived from provenance and neighbor/affinity links derived
  from the region affinity graph; initialization is deterministic and
  reproducible.
- **Split/merge/death transfer/retire:** split and merge specify explicit
  weight/state transfer rules for both predictive lattice nodes and decision
  heads: surviving/child/sibling identities, which node inherits sufficient
  statistics/decision weights, copies/resets for new children, and archiving
  of retired nodes. Death retires nodes with retained state or explicit
  archival; IDs are never silently reused. Transfer/retire events are recorded
  with provenance and checkpointed.
- **Provenance and affinity interface:** Bayesian nodes receive provenance
  parent/child links (from the column/region provenance DAG, with recurrent
  cycles explicit) plus affinity/neighbor links from the region connectivity
  graph. Region outputs expose calibrated likelihood/evidence and uncertainty
  signals to decision heads; evaluation names (e.g. heading/vision/homeostatic/
  task) are references only, never construction rules.
- **Region-output code-space ownership/collisions:** each region owns a
  defined slice of the region-output code space with a versioned allocator;
  allocation, reallocation, retirement and collisions are recorded and bump
  the output epoch; a collision/reallocation cannot silently overwrite another
  region's slice. Placement uses the normalized affinity-weighted centroid
  (dispersed regions use deterministic medoid cell, tie lowest unsigned cell
  id) with the unique-address rule and deterministic region-ID tie-break;
  placement updates commit only at region-map epochs.
- **Downstream consumer epochs:** policy/critic/decision heads and downstream
  regions update only at committed region-map/output epochs, never mid-
  repartition or mid-address-move; consumer state carries remap-aware
  history/bounds.
- **Checkpointing:** checkpoints include region records/IDs/epochs, code-space
  allocator, provenance links, affinity-neighbor links, remap events, Bayesian
  lattice node state, and decision-head state; restoration reproduces the
  exact epoch or applies an explicit versioned remap, with silent mismatch an
  error.
- **Decision heads vs predictive count nodes:** decision-head state
  (action-conditioned payoff/goal values, prior preferences/precision,
  posterior over goals/controllers/options, evidence/EFE terms) is stored
  separately from predictive count-channel lattice nodes (different
  likelihood/update semantics), but both share node lifecycle, stable IDs,
  epochs, event-stream registration/transfer/retirement, and checkpoint
  machinery. Predictive nodes are not forced into action-value heads.
- **Direct affinity-community reference parity:** a direct affinity-community
  reference implementation (clustering columns/regions on the affinity graph
  directly and running the same generic local model/decision interface) is
  evaluated alongside the spatial map path so region/decision benefits are
  separated from spatial-embedding benefits and contract behavior is parity-
  checked.
- **No hand-assigned Doom regions:** Doom region/channel names are evaluation
  references only; no hand-assigned Doom regions, anchors, or ontologies may
  be used as construction rules for learned regions/decision nodes.


## Post-A1 implementation note: lazy posterior-mean decay (`holon-hmf`)

The A1 text above describes variance inflation per observation. The
implemented sparse arbiter (`holon.agent.arbiter`, c1t.6) uses lazy exact
closed-form forgetting and `holon-hmf` corrects the stale-mean defect so
posterior means decay consistently with precision forgetting. For a feature
untouched for `dt` clock steps, precision interpolates as
`tau_dt = gamma^dt*tau + (1-gamma^dt)/prior` (`v_dt = 1/tau_dt`), while
information `eta = mu*tau` fades by `gamma^dt`, giving
`mu_dt = mu*gamma^dt*tau/tau_dt = mu*gamma^dt*v_dt/v` (prior mean 0).
`candidate-state`, greedy `select` means, and touched-feature updates in
`observe` all use the same formula; archived candidates stay frozen at
retirement and reactivation resumes the clock local time. Variance inflation
tests and differential parity against the dense reference remain in
`holon.agent.arbiter-test`.
