# Inspectability, telemetry, reports and size sweeps

Generic, domain-free telemetry lives in `src/holon/telemetry.clj` and
`src/holon/sweep.clj`; the self-contained HTML/SVG report is in
`src/holon/telemetry/report.clj`. Doom adapter helpers are in
`demos/doom/src/doom/telemetry.clj` and `demos/doom/src/doom/size_sweep.clj`;
synthetic sequence/association sweeps are in
`bench/src/holon/bench/size_sweep.clj`.

## Default-off guarantees

All telemetry is opt-in and read-only:

- Snapshot functions never mutate the objects they inspect and never consume
  RNG state. No engine default path calls them.
- `doom.agent/make-agent` accepts optional `:tm-state` and `:tm-size`; without
  those options the feature space (627 bits), TM configuration (64 columns x
  4 cells = 256 cells), context SDR and behavior are unchanged.
- `doom.run/run-agent` accepts optional `:telemetry-fn`; when omitted no
  callback is registered, no telemetry work or timing calls happen.
- `doom.effectiveness-v5` accepts optional `:telemetry-fn` / CLI
  `--telemetry-out` and/or `--telemetry-jsonl` for both `arm` and `curve-arm`;
  either flag alone activates telemetry and requested outputs are written.
  Default v5 artifacts and code paths are unchanged when flags are absent.
- Tests verify schema/values, read-only/no-mutation, deterministic repeats,
  event-stream round-trips, capacity semantics, health rejection, report
  rendering and bit-identical agent state/actions/rewards when snapshots are
  taken between steps vs off. `holon.layout-test` keeps `src/holon`
  domain-free.

## Schema (version 1)

Every snapshot has `:schema-version 1` and a `:kind` tag. Primitive arrays are
summarized to numbers/vectors, so snapshots are EDN- and JSON-safe.

| Snapshot / function | Kind | Main content |
|---|---|---|
| `tel/connection-summary` | `:connections` | segment/synapse capacities, live counts, free-slot reuse, posting-list heads, per-cell/per-segment counts, permanence histogram/connected fraction; `:segment-cap-bounded?` / `:synapse-cap-bounded?`; unbounded caps report `nil` max/saturated/saturation-rate instead of vacuous zero |
| `tel/temporal-activity`, `tel/temporal-memory-snapshot` | `:temporal-memory` | active/winner/predicted/predicted-active cells, burst/prediction/misprediction rates, active/matching segments, column-load entropy, dead/unused cells, basal/apical connections, `:state-bytes` |
| `tel/temporal-step-telemetry`, `tel/temporal-aggregate` | `:temporal-memory-step` / `-aggregate` | per-step TM record and aggregate stats over steps |
| `tel/spatial-pooler-snapshot` | `:spatial-pooler` | columns/input/activation level/target, boosts, active/overlap duty cycles + histograms, never-active/stalled/always-active counts (`:never-active` are the columns that never won, nil without `:settle-wins`, as the pooler does not count wins then), proximal connections and synapse-cap columns, `:state-bytes` |
| `tel/spatial-step-telemetry`, `tel/spatial-aggregate` | `:spatial-pooler-step` / `-aggregate` | per-step active columns/fraction, overlap/boost stats, entropy, overlapping-columns demand, `:selection-pressure` = max(0, overlapping-target)/target, `:selection-saturated?` only when demand exceeds target slots, missing-else aggregates |
| `tel/policy-snapshot` | `:policy` | group trace entries, cap hits, trace occupancy, weight summary, hyperparameters, advantage flags |
| `tel/value-snapshot` | `:value` | critic weights, trace count/occupancy/norm, visit scaling |
| `tel/q-snapshot` | `:q-actor` | per-group trace entries/cap/occupancy/cap hits, dense weight summary |
| `tel/attention-snapshot` | `:attention` | focus, item count, STI/LTI/salience/learned/observed/novelty stats, links/associations |
| `tel/arbiter-snapshot` | `:arbiter` | active/archived ids, feature width/clock/explore/tau/forget, per-candidate mu/var/precision vectors + summaries |
| `tel/agent-snapshot` | `:agent` | step, feature width, needs/values/rewards, nested policy/critic/q/attention/modulators/credit/arbiter |
| `tel/agent-step-telemetry`, `tel/agent-aggregate` | `:agent-step` / `-aggregate` | actions, probability action entropy/confidence, focus/phi counts, reward/goal/env/feedback, delta/advantage/v-s, credit/critic/group stats |
| `tel/region-state-snapshot` | `:state-snapshot` | structural counts, epochs, codespace slots/owners/tombstones, state bytes |
| `tel/lattice-model-snapshot` | `:lattice-model` | node/order counts, channels, decays, bottom-up set, unit, state bytes |
| `tel/gla-model-snapshot` | `:gla-model` | dimensions, parameter array sizes/count, step, state bytes |
| `tel/capacity-indicators` | `:capacity-indicators` | informational under-capacity (pressure/fault) and over-capacity (headroom) flags |
| `tel/health-assessment`, `tel/healthy-snapshots?` | `:health-assessment` | reject unhealthy pressure/dead/bounded-saturation/trace-pressure snapshots; empty snapshot collections are unhealthy (no vacuous pass) |

Numeric summaries (`tel/summary-stats`) use nearest-rank quantiles:
`rank = ceil(p*n)` clamped to `1..n` (so p99 is the maximum for n <= 100;
`p50` of two samples is the lower value and `p99` is the upper value).
`:n :min :max :mean :sd :p50 :p90 :p99` are returned. Histograms, binary and
distribution entropy, array payload bytes, and `timed` are also provided.

### Capacity indicator semantics

Definitions are deliberately split between pressure (too small/faulty) and
headroom (oversized), are not constant, and are informational rather than
automatic tuning gates:

- **SP**: `:under-capacity?` is pressure/misconfiguration — columns at the
  configured synapse cap, or >= 20% always-active columns. `:over-capacity?`
  is unused headroom — `max(never-active, stalled) >= 50%` of columns (the
  never-active ones have the lowest duty cycles, so they are stalled if any
  column is, and 25% inactive is not double-counted into half). SP per-step
  `:selection-saturated?` means
  `overlapping-columns > target slots` (excess demand), not merely selecting
  the target number of columns. With a pooler for each sense
  (`holon.columns.sensory-regions`) the snapshot has theirs under `:senses`.
  The counts are then added, a flag is set if it is for any sense, and
  `:senses` has the indicators of each.
- **TM**: `:under-capacity?` is real pressure/fault — bounded cap saturation
  (only when a cap is actually configured; unbounded caps report nil), dead
  fraction >= 25%, or burst rate >= 50% *with less than 50% unused headroom*.
  High burst with mostly unused cells is reported as a prediction/learning
  issue, not undersized capacity. `:over-capacity?` means unused fraction
  >= 50% (headroom).
- **RL traces**: `:under-capacity?` is near-full (>= 80%) or cap-hit groups;
  `:over-capacity?` is mostly empty (< 10% occupancy); q/value flags are only
  evaluated when that layer's snapshot is present (absent qa/value never
  creates phantom headroom), and value cap-hit groups are not invented.
- `tel/health-assessment` rejects under-capacity/pressure flags (reasons
  `:spatial-under-capacity`, `:temporal-memory-under-capacity`,
  `:policy-under-capacity`, `:q-under-capacity`, `:value-under-capacity`) and
  treats over-capacity headroom as acceptable. Sweep health checks use
  `tel/healthy-snapshots?` over every seed's snapshots, so unhealthy or
  missing snapshots are rejected rather than passing vacuously.

### Learning-health diagnostics

`tel/learning-diagnostics` (schema/version 1, kind `:learning-diagnostics`) is
generic, read-only, default-off and deterministic. It accepts Doom
agent-episode-telemetry records, Doom size-sweep `episode-summaries`, v5
episode telemetry records, or generic rows with `:reward` plus optional
flat/nested telemetry fields. Multi-seed rows with repeated `:episode` indices
are pooled by episode index before analysis (`tel/pool-episode-rows` averages
numeric metrics per episode index; `:pooling` records input/used row counts and
`:mode :episode-index-average`). This prevents seed resets from being read as a
single timeline for progress blocks, capacity windows or noise; sweep
per-config entries pool their per-seed episode rows explicitly, while
per-trial Doom sweep records keep per-seed diagnostics. The result is
EDN/JSON-safe and never mutates inputs or reads RNG state.

Progress (`:progress`): status is `:insufficient-data`, `:improving`,
`:plateaued` or `:peaked-declining`. Config defaults:
`:min-episodes 6`, `:block-size 3`, `:window 6`, `:patience 1`,
`:min-delta 0.0`, `:noise-k 1.0`.

- Reward series keeps finite numeric episode rewards (NaN/Inf excluded);
  rolling means use the last `:window` finite rewards; block means use
  consecutive full blocks of `:block-size`.
- Noise context: pooled within-block standard deviation
  `within-sd = sqrt(SS_within / (nblocks * (block-size - 1)))`, giving
  `noise = within-sd * sqrt(2/block-size)` (so clean slopes do not inflate
  their own threshold). An explicit non-negative finite `:noise` option
  overrides this (`:noise-source :explicit` vs `:within-block`); effective
  threshold = `max(:min-delta, :noise-k * noise)`. Descriptive `:block-sd`,
  `:reward-sd`, `:within-sd` and `:within-se` are also reported.
- With fewer than `:min-episodes` rewards or fewer than `patience + 1` blocks,
  status is `:insufficient-data` (`:reason :too-few-episodes-or-blocks`).
- `:improving`: the last `:patience` block-to-block differences are all above
  `+threshold`.
- `:peaked-declining`: the last `:patience` block differences are all below
  `-threshold` and an earlier block peak exceeds the last block by more than
  `threshold` (`:peak-gap`).
- `:plateaued`: otherwise (block differences within noise threshold).
- Output includes `:block-means`, `:blocks`, `:block-diffs`, `:rolling-means`,
  `:recent-mean`, `:prior-mean`, `:delta`, `:reward-sd`, `:block-sd`,
  `:within-sd`, `:within-se`, `:noise`, `:noise-source`, `:threshold`,
  `:peak-gap` and `:reason`.

Capacity (`:capacity`): status is `:insufficient-data`, `:headroom`,
`:pressure` or `:saturated`, derived from per-episode capacity observations
using `capacity-indicators` semantics (snapshots map, precomputed
`:indicators`, or flat fields such as Doom size-sweep `:tm-*` and
policy/critic trace fields). Additional observations can be supplied with
`:capacity-observations`. Config defaults: `:capacity-window 10`,
`:min-capacity-observations 2`, `:capacity-rate-threshold 0.5`.

- Only the most recent `:capacity-window` observations are evaluated (sustained
  over the recent window, not the last snapshot).
- `:saturation-rate` = fraction with any layer hard saturation (TM bounded cap
  saturation, SP columns at synapse cap, RL cap hits or >= 95% occupancy).
- `:pressure-rate` = fraction with any layer `under-capacity?` (includes
  pressure and saturation); `:headroom-rate` = fraction with any layer
  `over-capacity?`.
- Status: `:insufficient-data` if observations < min; `:saturated` if
  saturation-rate >= threshold; `:pressure` if pressure-rate >= threshold;
  otherwise `:headroom`.
- Output includes per-layer under/over/saturation rates, reasons keywords,
  rates and per-observation series (`:pressure`, `:saturated`, `:headroom`).

Learning-signal `:series` includes reward, rolling-reward,
prediction-accuracy, burst-rate, action-entropy, trace-occupancy, trace-norm
and TM used-fraction (utilization), plus policy/critic/Q trace occupancy when
available. Missing fields are `nil` entries, not fabricated values.

Informational `:recommendation` (`:action`, `:reasons`, `:informational? true`;
never auto-adjusts defaults), evaluated in this order:

| Condition | Action |
|---|---|
| progress `:peaked-declining` | `:reduce-or-regularize` |
| capacity `:saturated` or `:pressure` | `:increase-capacity` |
| progress `:insufficient-data`, or `:plateaued` with capacity `:insufficient-data` | `:collect-more-episodes` |
| progress `:improving` | `:continue-training` |
| progress `:plateaued` with capacity `:headroom` | `:change-representation-or-learning-params` |
| fallback | `:collect-more-episodes` |

Report integration: when a run carries `:learning-diagnostics`, the HTML
report appends a "Learning health diagnostics" table (progress/capacity
statuses, recommendation, reasons, threshold/noise, pressure/saturation/
headroom rates) and self-contained SVG trend charts for reward+rolling,
utilization (TM used fraction), prediction accuracy, burst rate and trace
occupancy (charts render only for available numeric series). Reports without
diagnostics are byte-for-byte unchanged. Diagnostics are included in Doom
size-sweep summaries/runs/telemetry trial records, the default example report
and the v5 aggregation report (episode rewards with capacity observations
from per-shard telemetry summaries); pdt shard results are unchanged.

### Event streams and aggregates

- `tel/write-edn-lines!` / `tel/read-edn-lines` write/read one EDN map per line.
- `tel/write-jsonl!` / `tel/read-jsonl` write/read one JSON object per line
  (`json-safe` converts keyword keys/values and non-keyword map keys such as
  Doom action-count `[group action]` keys to strings; raw primitive arrays are
  never emitted).
- `tel/aggregate-records` groups heterogeneous records by `:kind` and builds
  spatial/temporal/agent aggregates.

### Doom adapter telemetry

`doom.telemetry` provides:

- `linear-q-snapshot`: dense linear-Q heads (weights stats, trace
  nonzero count/occupancy/norm/max).
- `modular-learner-snapshot`: v5 modular learner (per-module linear-Q,
  aggregate trace occupancy/norm, exploration schedule, arbiter snapshot).
  `compact-learner-snapshot` is the reduced event-stream form.
- `step-telemetry-record`: real `:agent-step` schema records from loop
  probabilities/actions/reward with scenario/seed/episode/step and decision
  timing (`:decision-ms`); action entropy/confidence come from the actual
  probability vectors, not single-step action counts.
- `agent-episode-telemetry`: default Doom agent episode record with
  policy/value/attention/agent snapshots, TM context snapshot from the
  `tm-state` atom, capacity indicators, config, action entropy and memory
  breakdown: `:tm-state-bytes` (TM arrays), `:agent-state-bytes`
  (`tel/array-bytes` of agent state minus env, including policy/critic/trace
  arrays that scale with feature width), `:total-state-bytes` = sum, and
  `:state-bytes` = total, plus `:state-bytes-breakdown`.
- `run-agent-telemetry`: opt-in wrapper over `doom.run/run-agent` collecting
  chronological `:records` with real `:agent-step` and `:episode-telemetry`
  events.
- `write-telemetry-artifacts!`: writes EDN line stream + JSONL file.
- `example-run-entry`, `write-agent-example!`, CLI `example`: produce a
  complete example (events, `run.edn` with `:kind :run-entry`, non-nil
  snapshots/indicators/config/state-bytes and per-decision latency vector,
  and `report.html`).
- `v5-telemetry-shard-summary`, `aggregate-v5-telemetry`, `v5-report-runs`,
  `write-v5-telemetry-report!`, CLI `v5-aggregate`: committed producer for
  v5 `telemetry-summary.edn/jsonl` and `report.html` from raw `-tel.edn`
  streams.
- `render-report` / CLI `report`: writes self-contained HTML/SVG reports;
  `build-run-entry` sets `:kind :run-entry` so `--files` CLI loading works.

## Visualization/report workflow

`holon.telemetry.report/html-report` takes
`{:title :runs [{:label :scenario :seed :summary :episodes :snapshots
:indicators :latency-ms :state-bytes :config}] :notes}` and emits one HTML
document with inline CSS/SVG and no external/network references:

- run summary table: mean reward, reached/n (falls back to `:episodes` when
  `:n` is absent), state bytes (`-` when absent), latency p50/p99 (nearest-rank
  quantiles; accepts a latency sequence or `{:p50 :p99}` stats map), SP/TM
  under/over flags, grid (`columns x cells-per-column` for TM or `N cols` for
  SP);
- learning-curve polyline charts (reward and reached over episodes) with
  symmetric constant-y scaling;
- utilization charts: SP active-duty histogram (one for each sense that has a
  pooler of its own), TM basal permanence histogram,
  trace occupancy bars (policy/critic/Q/agent), per-module Q occupancy
  (`q-occupancy-bars` supports top-level groups with direct or nested
  `[:traces :occupancy]` and modular `:modules` maps), arbiter summary;
- size/config comparison table with capacity indicators.

Example artifacts (default agent, 2 episodes on `basic`, seed 1) are committed
under `demos/doom/results/telemetry-example/` and are produced by the committed
CLI:

```sh
cd demos/doom
DOOM_PYTHON=<venv>/bin/python jolt -M:doom -m doom.telemetry example \
  --scenario basic --seed 1 --episodes 2 --out-dir results/telemetry-example
```

This writes `default-agent-basic-seed1.edn`/`.jsonl` (real agent-step records
with non-zero probability entropy and episode-telemetry records),
`run.edn` (summary reached 2/2, snapshots, indicators, total state bytes,
config, decision latency), and `report.html` with utilization/trace charts.

Commands:

```sh
# engine and bench checks
jolt -M:test
jolt -M:bench-test
cd demos/doom && env -u DOOM_PYTHON jolt -M:test

# render any runs.edn to HTML
cd demos/doom
jolt -M:doom -m doom.telemetry report --runs results/size-sweep/basic/runs.edn \
  --out results/size-sweep/basic/report.html --title "Doom size sweep"

# v5 arm/curve telemetry streams (either flag activates telemetry; default-off)
DOOM_PYTHON=... jolt -M:doom -m doom.effectiveness-v5 arm --scenario basic \
  --arm arbiter-needs-env --seed 1 --episodes 60 --out shard.edn \
  --telemetry-out telemetry.edn --telemetry-jsonl telemetry.jsonl
DOOM_PYTHON=... jolt -M:doom -m doom.effectiveness-v5 curve-arm \
  --scenario defend_the_center --arm arbiter-needs-env --seed 1 --episodes 200 \
  --out curve.edn --telemetry-jsonl curve-telemetry.jsonl

# aggregate raw per-shard v5 telemetry into summary + report (committed code)
cd demos/doom
jolt -M:doom -m doom.telemetry v5-aggregate --raw-dir <raw-dir> \
  --results-dir results/effectiveness-v5-post-remediation
```

`demos/doom/results/effectiveness-v5-post-remediation/provenance.edn` records
the full raw-stream + aggregation commands and confirms report/summary
reproducibility.

## Size sweep tooling and results

Generic runner (`holon.sweep`): `grid-configs`, `run-sweep`,
`summarize-sweep`, `select-smallest-tied`, `capacity-recommendation`,
`sweep->report-runs`. `run-sweep` accepts `:configs` or `:grid` plus a
`:run-fn [config seed]`. `summarize-sweep` compares healthy configs against
the baseline with paired-seed bootstrap intervals, reports `:best-config` and
`:selection-reference`: if the baseline is healthy and no healthy config is
significantly superior, the baseline is the selection reference; if a config
is significantly superior or the baseline is unhealthy, the best healthy
config is the reference. Candidates non-inferior to the reference are ranked
by size and the smallest is recommended. Mean/sd ignore non-numeric and
non-finite metric values (configs may omit metric keys and NaN/Inf cannot
poison summaries); per-seed means are nil when a seed has no finite primary
observations and paired comparisons use only common finite seeds; omitted
`:seeds` derive deterministically from result `:seed` values, and empty paired
seed sets fail non-inferiority instead of reporting a bogus `[0,0]` CI.
`:healthy-fn` (config) or `:entry-healthy-fn` (summary entry with full
per-seed snapshots) gates eligibility. `sweep->report-runs` passes per-config
latency stats into run entries, keys fallback telemetry snapshots by
`(or (:kind tele) :temporal-memory)` (explicit nil kind uses the default), and
reports accept latency sequences or stats maps.

### Synthetic sequence and association tasks

`bench/src/holon/bench/size_sweep.clj` runs:

- **Sequence capacity task (discriminating)** — fixed 64-column context
  encoding, 20 deterministic 5-column contexts, one shared 5-column mid symbol,
  15 epochs of `[context, mid, context]`. Evaluation after `[context, mid]`
  measures prediction precision = fraction of next-step predicted columns
  belonging to the context (plus full-hit rate). Task/features/contexts and
  seeds/budget are fixed; only cells-per-column changes.
- **Association pattern-separation smoke (not a sizing claim)** — fixed small
  task of 8 random 16-of-128 inputs, 6 epochs, SP activation 0.2 with synapse
  cap 64 (> initial 32 synapses, so columns have headroom). This checks
  distinct patterns/collisions/entropy and is labelled smoke only; it is not
  used to choose SP size.

```sh
jolt -M:bench -m holon.bench.size-sweep --out-dir bench/results/size-sweep \
  --seeds 1,2,3 --epochs 15
```

Findings (3 seeds):

| Sequence config (columns x cells, total) | Precision mean ± sd | Healthy | Recommendation |
|---|---:|---|---|
| 64x4 (256) | 0.0994 ± 0.0011 | true | |
| 64x8 (512) | 0.1447 ± 0.0053 | true | |
| 64x16 (1024) | 0.3060 ± 0.0082 | true | |
| 64x32 (2048) | **0.3580 ± 0.0175** | true | **selected** (best; smaller configs significantly worse, `selection-reference :best`) |

Association smoke (32/64/128 columns, fixed synapse headroom): all three
produced 8/8 distinct patterns, collision rate 0.0, entropy 2.079 nats, 0
stalled columns, all healthy; 32 columns is tied/smaller but this is explicitly
smoke coverage, not evidence for sizing. Of 32 columns 6-7 were never active,
of 64 columns 9-14, and of 128 columns 24-29. The committed outputs say 0, as
that count was always 0 when they were written. Committed outputs:
`bench/results/size-sweep/{synthetic-summary.edn,sequence-sweep.edn,association-sweep.edn}`.

### Doom TM size sweep

`doom.size-sweep` sweeps TM columns x cells per column on the default Doom
agent path via optional `:tm-size` (fixed item/scalar/event blocks, scenario
config, seeds and 12-episode budget; only TM context block width and feature
block grow). Committed outputs under
`demos/doom/results/size-sweep/{basic,defend_the_center}/` (`summary.edn`,
`sweep.edn`, `runs.edn`, `telemetry.edn/jsonl` including persisted
per-episode summaries, `report.html`).

```sh
cd demos/doom
DOOM_PYTHON=<venv>/bin/python jolt -M:doom -m doom.size-sweep \
  --scenarios basic,defend_the_center --seeds 1,2,3 --episodes 12 \
  --out-dir results/size-sweep
```

Results (default agent, 3 seeds x 12 episodes; mean reward; baseline =
64x4 = 256 cells at 627 feature width; state bytes = TM + agent total;
latency is per-12-episode trial p50/p99 from nearest-rank stats):

| Config (columns x cells, total) | basic mean | basic bytes | basic TM used/unused | basic burst / pred acc | basic trial ms p50/p99 | defend mean | defend bytes | defend TM used/unused | defend burst / pred acc | defend trial ms p50/p99 |
|---|---:|---:|---|---|---:|---:|---:|---|---|---:|
| 64x4 (256, baseline) | **-23.58** | 124,909 | 35.4 / 220.6 | 0.372 / 0.430 | 556.9 / 608.8 | **3.03** | 125,824 | 53.3 / 202.8 | 0.025 / 0.920 | 1755.6 / 1962.5 |
| 64x8 (512) | -29.69 | 146,381 | 41.0 / 471.0 | 0.422 / 0.286 | 555.1 / 623.3 | 2.19 | 145,880 | 59.0 / 453.0 | 0.035 / 0.818 | 1571.8 / 1589.2 |
| 128x4 (512) | -41.28 | 146,045 | 38.0 / 474.0 | 0.394 / 0.427 | 515.0 / 577.5 | 1.92 | 146,392 | 55.3 / 456.7 | 0.048 / 0.856 | 1433.7 / 1569.9 |
| 128x8 (1024) | -26.17 | 187,016 | 43.1 / 980.9 | 0.393 / 0.310 | 579.9 / 582.5 | 2.22 | 188,275 | 55.8 / 968.2 | 0.057 / 0.748 | 1675.7 / 1912.0 |
| 256x4 (1024) | -87.25 | 186,683 | 43.9 / 980.1 | 0.391 / 0.471 | 600.3 / 782.4 | 1.94 | 189,624 | 70.2 / 953.8 | 0.076 / 0.779 | 1544.7 / 1740.4 |
| 256x8 (2048) | -13.19 | 269,600 | 48.1 / 1999.9 | 0.437 / 0.258 | 608.0 / 664.1 | 2.81 | 298,629 | 82.9 / 1965.1 | 0.061 / 0.704 | 1843.4 / 1878.0 |

All configs are healthy (no dead cells, no bounded saturation, high-burst +
headroom is not capacity pressure; over-capacity/headroom is reported
separately). Learning-health diagnostics pool the 36 raw episode summaries per
config (3 seeds x 12 episodes) by episode index to 12 aligned episode means
(and 12 aligned capacity observations): on basic all configs report **progress
:plateaued**, **capacity :headroom**, recommendation
**:change-representation-or-learning-params**; on defend 128x4, 256x4 and
256x8 report **:improving / :headroom / :continue-training** while 64x4, 64x8
and 128x8 report **:plateaued / :headroom /
:change-representation-or-learning-params**. The reports render
reward/utilization/accuracy/burst/trace trends for each pooled config. On basic, 256x8 has the highest numerical mean (-13.19 vs -23.58)
but is not significantly superior to 64x4 under the paired-seed bootstrap;
because the baseline is healthy and no config is significantly superior, the
baseline remains the selection reference and the smallest tied healthy config
is 64x4. On defend, every larger config has a lower mean than 64x4. Total
state bytes grow with TM size (124.9 KB at 64x4 to 269.6/298.6 KB at 256x8)
and show the memory cost of wider grids. These findings are limited to the
**3-seed x 12-episode default-agent sweep on basic/defend_the_center**; they
do not support changing defaults, and a broader sweep should wait until after
these telemetry fixes are reviewed. Accepted defaults remain unchanged.

## Environment

Example/verification commands used a Python 3.11 + ViZDoom 1.3.3 sidecar
(`DOOM_PYTHON`). Reports and telemetry do not require the sidecar to render.
