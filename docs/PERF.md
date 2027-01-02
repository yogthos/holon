# Round 4 performance results

These are in-process timings in microseconds (min of N runs after warmup) on the
same machine and seeds as the review probes. Median times are noisy under machine
load; use the minimum for comparisons. The baseline is commit `3953184`; each
section lists the commit that made the change.

The full profile and unified/TM sub-stage rows are available in-repo:

```sh
jolt -A:bench -m holon.bench.perf
```

The in-repo bench uses fixed seeds, warmup and the minimum of N runs and prints
min/median per row. Native regions are JIT-compiled in dev and C-compiled by
`jolt build`. The checkpoint FFI path uses the little-endian native order and
falls back to the original ByteBuffer packing on a big-endian host.

## Targets

| Area | Goal | Result |
|---|---:|---:|
| TM seq compute learn=false 2048x32 | <= 60 us | 33 us |
| TM seq compute learn=false 128x8 | <= 15 us | 7 us |
| GLA train-step 12/12/12 T=32 | <= 850 us | 493-526 us |
| GLA train-step 24/16/16 T=48 | <= 2 ms | 1.00-1.03 ms |
| GLA stream-advance (base) | <= 10 us | 9 us |
| GLA combined FFN+SWA train-step vs pure Jolt (small/large) | >= 4x | 5.87x / 6.21x |
| readout predict / observe | <= 15 / <= 30 us | 7 / 14 us |
| metrics/burst-rate 2048x32 | <= 5 us | 2 us |
| scope/observe! (warm, 336 centroids) | <= 10 us | 9 us |
| checkpoint encode / decode | <= 2 ms | 1.31-1.40 / 1.65-1.75 ms |
| lat/link-child! idempotent | < 5 us | < 1 us (timer resolution) |

## Before / after by commit

All times are min microseconds unless marked ms.

### PERF-1 (`8742ff9`) idempotent lattice links

| Row | Before | After |
|---|---:|---:|
| lat/link-child! idempotent | 801 | 0 (timer floor) |
| srt/prepare! | 852 | 49-50 |
| unified step! vocab=256 | 2230 | 1463 |

### PERF-2 (`653a640`) delta one-hot fast path

| Row | Before | After |
|---|---:|---:|
| delta/read V=256 one-hot | 314 | 3 |
| delta/observe! V=256 one-hot | 319 | 2 |
| hybrid step-token vocab=256 | 931 | 364 |

### PERF-3 (`7a86a92`) TM inference skips learning candidates

| Row | Before | After |
|---|---:|---:|
| TM seq infer 2048x32 | 456 | 33 |
| TM seq infer 128x8 | 48 | 7 |
| TM seq learn 2048x32 | 252 | 180-199 |
| TM seq learn 128x8 | 68 | 43 |
| TM pair compute-pair 32x4 | 243 | 108 |

Inference leaves connections and RNG untouched and returns correctly predicted
cells as winners; learning candidates are not scanned, so a burst produces no
winner cells. This is an intentional inference change from the old code, which
advanced the RNG and populated winner cells on learn?=false; mixed
learn?=false then learn?=true sequences therefore diverge from old seeds.
Dead-cell scans use the sorted dead array; the hot connection helpers
(map/filter/choose/cells-with-fewest/live-cells-in-columns) are primitive-array
loops or native regions and accept unsorted cell inputs.

### PERF-4 (`f47f789`) native GLA kernels

| Row | Before | After |
|---|---:|---:|
| GLA forward 12/12/12 T=32 | 1461 | 236-237 |
| GLA backward 12/12/12 T=32 | 1820 | 207-208 |
| GLA train-step 12/12/12 T=32 | 3507 | 493-499 |
| GLA forward 24/16/16 T=48 | 3098 | 429-432 |
| GLA backward 24/16/16 T=48 | 4308 | 489-497 |
| GLA train-step 24/16/16 T=48 | 7745 | 997-1021 |
| GLA stream-advance | 41 | 9 |

Forward, backward, stream advance and Adam run in `jolt.native` regions over
packed flat buffers with specialized dimensions. Forward leaves the softmax
and cross-entropy loss to a separate region so generic fallback variants keep
the NaN propagation semantics; stream advance passes `E`/`Wo` directly and
packs the smaller parameters fresh on every call (no cached packed params in
the state). For valid finite inputs and in-range tokens, outputs match the
previous Clojure implementation within 1e-12; NaN/Inf edge propagation matches
the old semantics and invalid tokens or targets now raise ex-info. Probe15's
six gradient mutants still produce mismatches; the reference-value test in
`gla_test.clj` pins forward, backward and stream numbers.

### Round 5 GLA upgrades: SwiGLU FFN + causal SWA (`1462933`, `16c1dcc` + final native rewrite)

The final combined GLA kernels (SwiGLU FFN `:d-ff` plus causal sliding-window
attention `:swa-window`) are compared against the pure-Jolt reference path in
`holon.memory.gla.pure` (plain Clojure loops, no `jolt.native` regions).
Timings are minimum microseconds from `jolt -A:bench -m holon.bench.perf`.

| Row | Pure Jolt | Native | Speedup |
|---|---:|---:|---:|
| combined forward 12/12/12 dff24 W16 T=32 | 1894 | 371 | 5.1x |
| combined backward 12/12/12 dff24 W16 T=32 | 5365 | 878 | 6.1x |
| combined train-step 12/12/12 dff24 W16 T=32 | 7691 | 1310 | 5.87x |
| combined forward 24/16/16 dff32 W32 T=48 | 4437 | 812 | 5.5x |
| combined backward 24/16/16 dff32 W32 T=48 | 26155 | 3981 | 6.6x |
| combined train-step 24/16/16 dff32 W32 T=48 | 31031 | 4994 | 6.21x |
| combined stream-advance 12/12/12 dff24 W16 | - | 16 | - |

Native and pure-Jolt forward, backward and one train-step match to 0.0
(max absolute difference across activations, gradients and updated params)
for all FFN/SWA on/off combinations; see `pure-jolt-reference-matches-native-ffn-and-swa`
in `gla_test.clj`. Native train-step is 5.87x (small) and 6.21x (large) faster
than the pure-Jolt baseline. The base disabled path stays at 247/220/526 us
(forward/backward/train-step, T=32) and 9 us stream-advance.

`jolt -A:bench bench/scripts/gla-mutants.clj` mutates FFN/SWA terms and runs the
finite-difference gradient check on 194 parameters: unmodified 0 mismatches;
drop b_lag 76, flip q/k dot 76, drop softmax normalization 76, drop window
cutoff 76, drop SWA conv-input term 40, drop FFN SiLU gate 155 and drop FFN
residual 143 mismatches.

### PERF-5 (`e1d3863`) native readout, pool and mixture helpers

| Row | Before | After |
|---|---:|---:|
| readout/predict 256x12 | 55 | 7 |
| readout/observe! 256x12 | 121 | 14 |
| blend/pool-probs 3x256 | 12 | 2 |
| blend/observe! 3x256 | 13 | 2 |
| hybrid step-token vocab=256 | 931 | 102-114 |
| hybrid step-token vocab=256 + GLA | 933 | 103-121 |
| unified step! vocab=256 | 2230 | 481 |

readout, softmax, pooling, hybrid mixture helpers and selected-mix are native.
Outputs match the old implementation exactly (max diff 0.0) for valid finite
in-range inputs; non-finite blend weights/probabilities and hybrid helper edges
preserve the old NaN/Inf propagation.

### PERF-6 (`b3af6a0`) scope, metrics, checkpoint and lattice loops

| Row | Before | After |
|---|---:|---:|
| metrics/burst-rate 2048x32 | 89 | 2 |
| metrics/burst-rate 128x8 | 8 | 0-1 |
| scope/observe! warm scope | 47 | 9 |
| srt/prepare! | 49 (after PERF-1) | 11 |
| lat/observe! sparse [fine coarse] | 23 | 14-18 |
| lat/emergent-features [coarse] | 27 | 10-17 |
| lat/forecast sims=16 [fine] | 23 | 13-20 |
| routing/active-nodes ids | 23 | 10-14 |
| checkpoint encode-tm 2048x32 | 18.1 ms | 1.31-1.43 ms |
| checkpoint decode-tm 2048x32 | 16.3 ms | 1.65-1.75 ms |
| unified step! vocab=256 | 2230 | 467 |

Burst-rate computes active/predicted column sets in a native kernel,
independent of cell array order. Scope keeps a bit-major flat centroid buffer
for native similarity/update while keeping the `:centroids` vector in sync and
grows its similarity scratch when NaN alphas allow count beyond the cap.
Checkpoint packing writes directly through a byte-array pointer with native
long/double conversion; the on-disk format and bit-exact round-trip are
unchanged, empty long arrays encode cleanly, and typed decode has a ByteBuffer
fallback on big-endian hosts. Lattice sparse paths select requested nodes by
index instead of scanning every node.

## Notes

- `jolt.native` regions keep results equal on valid finite inputs; no Clojure
  collections cross into a native body, and arrays are borrowed or returned
  fresh as appropriate.
- `store/encode-arrays` and `store/decode-arrays` keep the `HLN1` blob format;
  malformed blobs are still rejected with ex-info, and the entry-count bound
  now uses the true 8-byte minimum header so empty arrays with short names
  decode. Integer fields decoded by `decode-arrays-typed` truncate fractional
  doubles toward zero, map NaN to 0, and raise IllegalArgumentException outside
  the fixnum range on the native path; checkpoint data is always exact and in
  range.
- The delta one-hot fast path is equivalent to the dense rule for finite state
  entries and finite beta; beta=+Inf falls back to the dense update, and
  non-finite state entries are not scanned by the fast read path.
- The combined GLA kernels use `holon.memory.gla.pure` as the equality and
  performance baseline; `bench/scripts/gla-mutants.clj` mutates FFN/SWA backward
  terms and checks that finite-difference gradient checks catch each mutant.
- TM learn?=false inference no longer consumes RNG or populates learning winner
  cells (winner cells are the correctly predicted cells, empty on bursts); old
  seeds for mixed inference/learning sequences are not reproduced. Sparse
  lattice paths do not mutate state beyond what the previous code did.

### Stage 2 B/C lattice calibration overhead

Measured with `jolt -A:bench -m holon.bench.perf` after Stage 2 B/C
(defaults; min microseconds, machine under light load):

| Row | PERF-6 reference | Stage 2 C |
|---|---:|---:|
| lat/observe! sparse [fine coarse] | 14-18 | 31-34 |
| lat/predict-rates ids=[fine coarse] | 7 | 7 |
| lat/emergent-features [coarse] | 10-17 | 15-16 |
| lat/forecast sims=16 [fine] | 13-20 | 24-25 |
| unified step! vocab=256 | 467-481 | 481-523 (min 481) |

`observe!` now needs the projected one-step rate for calibration/CUSUM.
`fill-issued!` computes the projected/blended rate directly into each node's
`:calib-pred` in children-before-parents order without copying projection
arrays or building a result map, so observe does not run a second
`predict-rates` map pass; the multi-node projection test pins bit-identical
issued rates for dense and sparse active updates. Coverage-histogram and
exceedance-table decays are lazy (O(1) per observe/channel), and the
exceedance table is updated only for fractional channels. The remaining
sparse-observe increase is the per-step calibration math (dispersion,
exceedance raw-p, residual histogram) plus projected-rate computation; the
forecast row increase is the residual-quantile lookup and calibrated sampling.
`lat/forecast` samples, `predict-rates` and the unified step bench do not show
a material regression.


### Stage 2 D2 scale check (~7.5k node lattice)

From `scripts/bnm-ab/run.sh stage2d-live` (synthetic 7533-node
`bnm.structure/build`, six channels, two history scales, source arrays;
min/median over runs after warmup; timings vary by machine):

| Row | Result |
|---|---:|
| structure build | ~0.5 s |
| holon create | ~1.4 s |
| model node arrays | 208 MB |
| lat/observe! sparse, 64 active (closure 64) | 5.92 / 6.22 ms |
| lat/observe! sparse, realistic active 71 ids incl world (closure 4550) | 602 / 627 ms |
| lat/observe! dense all 7533 nodes | 714 / 752 ms |

Sparse observation skips inactive nodes (64-active closure does not scan the
other ~7466 nodes), while the `world` hierarchy closure keeps most heavy
leaf nodes active in the realistic case. Per-node observe cost at six
channels and up to six neighbours is ~200 us (mostly online EM source
updates and projected-rate/refresh math); driver and scale cleanup is
queued for Stage 2 D4.

## Perf Round 2: lattice / forecast / scale optimization

Method: `jolt -A:bench -m holon.bench.perf` and the new reproducible scale
bench `jolt -A:bench -m holon.bench.lattice` (7,533-node synthetic hierarchy
matching the Stage 2 D2 fixture; 198 MB node arrays including 256-bin
coverage histograms; plus the 265-node Stage 1b structure). Timings are
min/median microseconds on fixed seeds after warmup. The host load varied
widely during this round (load averages ~3 to ~59), so absolute minima are
noisy; the before/after comparison below pairs the recorded Stage 2 D2
baseline with the final run. The quiet-host interleaved old-vs-new run
(clean git-archive copies of 8e89e6a and 386fb92, same session, load ~5)
is the authoritative comparison; it is reproducible with
`bench/scripts/compare-trees.sh 8e89e6a 386fb92 3` (exports both revisions
with git archive, runs interleaved `holon.bench.perf` pairs and one
`holon.bench.lattice` pass each, prints side-by-side min tables, and copies
the scale bench into an old revision that predates it).

### Microbench (min us, `holon.bench.perf`)

| Row | Stage 2 D2 baseline | Perf Round 2 | Target | Result |
|---|---:|---:|---:|---|
| `lat/observe!` sparse `:active [fine coarse]` | 31-33 | 41-42* | <=18-20 | regression at small active sets: quiet interleaved old 29-31 vs new 41-44 (median 30 vs 42), ~40% slower at 2 active nodes; target not met; Perf Round 2b open |
| `lat/forecast` sims=16 `[fine]` | 26-27 | 12-13 | <=16-18 | met (~2x; quiet old 24-25 vs new 12) |
| `lat/predict-rates` ids=`[fine coarse]` | 7-8 | 6-7 | no regression | met |
| `lat/emergent-features` `[coarse]` | 15-17 | 15-16 | no regression | met |
| unified step! vocab=256 | 508 min (PERF-6 467-481) | 400-442 | <=450 min, no regression vs 467 | met in quiet interleaved runs (old 429-462 vs new 400-442, ~5-7% faster; 387 one-off not reproduced) |
| unified step! vocab=6 | 264 | 218-225 | no regression | met (~11% faster; quiet old 249-254) |

\* Corrected after review. In quiet interleaved runs (load ~5) at 2 active
nodes the new code is slower in every pair (old 29-31 us, median 30; new
41-44 us, median 42), a stable ~40% regression also seen under load. The
earlier "normalized ~14-18" and 2.3-2.6x claims came from an unequal-load
one-off on a different closure and are withdrawn. The fixed per-call cost
dominates at small active sets: validation, closure expansion, packing, and
five native dispatches per active node. Perf Round 2b batches the per-node
kernels into one native call per `observe!` and caches unchanged active
sets; acceptance is interleaved new-vs-old at 2 active nodes <= old 29 us,
bit-exact, with the 64-active and full-closure rows not regressing.

### Scale bench (`holon.bench.lattice`, min / median ms or us)

| Row | Stage 2 D2 baseline | Perf Round 2 | Target |
|---|---:|---:|---:|
| 7,533-node `lat/create` (cold) | 1,113 ms (quiet old) | 319-321 ms | <=600-800 ms met (3.5x) |
| dense observe 7,533 nodes | 619 ms (quiet old) | 160-161 ms | <=250-350 ms met (3.9x) |
| sparse observe 64 active (closure 64) | 4.93 ms (quiet old) | 1.19-1.21 ms | faster (4.1x) |
| sparse observe 71 active incl world (synthetic closure 7,533 = all nodes) | 534 ms (quiet old) | 178-179 ms | <=200-300 ms (3.0x; full-closure row, same reachability as dense) |
| `lat/restructure` / pool drop 10 dyads | 1,333 ms (quiet old) | 338-340 ms | <=1,000 ms met (3.9x) |
| 7,533-node horizon 13, sims 16 (all nodes) | 26,272 ms (quiet old) | 2,860-2,878 ms | faster (9.2x) |
| Stage 1b 265-node horizon 1, sims 64 | 35.9 ms (quiet old) | 26.2-27.1 ms | met (~25-27% faster; earlier apparent regression was host load) |
| Stage 1b 265-node horizon 13, sims 64 | 6,014 ms (quiet old) | 601-609 ms | faster (10x) |
| horizon 13 per-step / horizon 1 ratio | 12.9x (quiet old) | 1.73-1.77x | <=2.0x met |

Memory: 7,533 nodes / 197.9 MB arrays (unchanged model schema; the 6x256
residual histograms are ~92 MB of that). Scratch buffers are per-model and
single-owner mutable: flat `h-flat`/`ybar-flat`/`lam-flat`/`calib-flat`/
`rates-flat`, active-set seen/stack/buffers, PAV scratch (`sy`/`sw`/`st`),
and `pi`/`cd` parameter arrays. Native-region pure references and bit-exact
tests live in `src/holon/lattice/kernels.clj` and
`test/holon/lattice/kernels_test.clj` (10 tests / 4649 assertions at this
point, plus the existing 42 model tests).

The "realistic active 71 incl world" row is a full-closure sparse observe:
in the synthetic hierarchy the world node reaches all 7,533 nodes, so its
closure equals the whole model (the live Stage 2 D2 fixture's closure is
4,550). The bench now prints the measured closure count in the row label so
it cannot drift from the fixture's reachability.

Full-run projection from the scale rows: 2,400 bins of dense observe per
model is ~405 s (~6.8 min) and realistic sparse ~450 s (~7.5 min), both inside
the 15-20 min/model target before forecast/restructure overhead. The Stage 3
backtest still needs its actual timed run (origin forecasts and 13-bin
period work are accounted separately); this round only establishes that the
per-bin observe cost is no longer the bottleneck. The live Stage 2 D2 fixture
(7,530 nodes, 6 channels) after this round: create 404 ms, dense 175.5 ms,
sparse 64-active 1.42 ms median, realistic world closure 188 ms median
(total parity+scale driver 4.6 s).

### Profile and implementation notes

- Observe dense/sparse: native kernels replace per-node/per-source nested
  Clojure loops for own-rate, projection/blend, fill-issued, online EM
  learning, CUSUM residuals, per-node calibration/dispersion, and refresh.
  Sparse observe fuses predict-issued per node (own-rate + blend + projected
  issued rate + `calib-flat`/`lam-flat` update) and reuses the scratch
  `rho-c`/`level-c`/`obs` buffers. Dense observe is ~3.8x faster; the
  realistic closure is ~2.8x faster.
- Sparse closure expansion/descendant order and pack-flats remain Clojure;
  `sort-idxs-by-rank!` is native. Main remaining sparse cost is fixed
  setup/dispatch for 6 active nodes (validation, closure, packing, five
  kernel dispatches per active node, coverage `log1p` histogram updates).
  At small active sets this fixed per-call cost is a regression; next
  candidate is batching the per-node kernels into one native call per
  `observe!` (packed flat arrays) to cut per-call overhead without changing
  model semantics.
- Multi-step forecast: fast path (zero shock/level noise) precomputes
  per-node projected mu/growth/effective-alpha once, uses a native batched
  rate step, native draw step with exact augur RNG/PAV calibration,
  native history update and output accumulation into a flat totals buffer.
  This cuts Stage 1b horizon-13 from 6.6 s to 0.63 s (10.5x) and the 7.5k
  horizon-13 run from 28.8 s to 3.16 s (9.1x); per-step overhead is now
  1.49x horizon 1. The remaining cost is the RNG/sampler itself (gamma,
  negative binomial, dispersion-scaled Poisson) and per-channel stats.
- One-step forecast: native histogram quantile bounds (`hist-bounds!`) and
  native calibrated exceedance (`calibrated-p!`) replace per-call Clojure
  vector/isotonic allocations; non-`:samples?` forecasts reuse one draw
  buffer and skip the unused sample sort. Remaining cost is projection map
  construction and sampler.
- Create/restructure: `sort-order` now uses a min-heap Kahn pass instead of
  O(n^2) scanning; `fill-prior!` hoists source-kind shares out of the
  per-channel loops and avoids per-node HashSet/string allocation;
  `refresh!` hoists config lookups out of the per-node kernel calls;
  `restructure` learns the pool once, builds without the redundant initial
  refresh, and copies whole source blocks when the source list is unchanged.
  Also fixes a pre-existing typo where restructure carried `:cal-pred`
  instead of `:calib-pred` (now preserved and covered by a test).
- Determinism/equality: every native kernel has a pure reference compared
  bit-exact (`kernels_test.clj`: own-rate, blend, fill-issued, refresh,
  learn, CUSUM, sort, rate-node, batched/precomputed rate steps, draw
  samplers, fast draw step, history/totals batches, hist bounds, calibrated
  p, fused predict-issued, calibration/dispersion); model/forecast tests add
  bit-deterministic and read-only forecast checks and restructure carry.

### Acceptance verification (Perf Round 2)

- Full suite: 216 tests / 17,925 assertions, 0 failures/errors.
  `holon.lattice.kernels-test` 10 tests / 4,649 assertions; model tests
  42 / 519; store tests 3 / 39; adapter tests 5 / 65.
- Stage 2 D2 live parity exact; Stage 2 D3 eval parity 480 rows + all 4
  spread modes + track/record parity; adapter tests 5/65 green.
- Stage 1b raw and normalized reruns are byte-identical to the committed
  result EDN hashes (`c2350182...` raw, `1aefe3df...` normalized); Stage 1a
  multiworld with reference matches the committed result hash
  (`38b4eb62...`) — no metric change from Perf Round 2.
- Probes 14-29 rerun log (exact status):
  - probe14: exit 0 under a 1500 s timeout (6,000-step pair/sequence
    stress + checkpoint lockstep; "total invariant problems recorded: 0").
  - probe15: exit 0 under a 900 s timeout; unmodified GLA has 0 gradient
    mismatches and all six mutants are caught (drop_dot/no_dv/sign_flip 95
    mismatches, drms_no_inv_r 2, carry_no_rgate/no_carry 65).
  - probe16: exit 0; planted-link / noise-neighbour / self-excitation
    outputs match the recorded numbers.
  - probe17: the old review script failed at section K because it called
    `conn/segments-for-cell`, removed in e76efae (not a handle regression);
    the reviewer fixed the probe and it exits 0 from a clean archive, and
    probe17_trimmed/probe17b also exit 0.
  - probes 18, 19, 20, 21, 22: exit 0.
  - probe23: exits 124 on the old review script in section 2 because it
    reuses a stale hybrid/TM handle after in-place TM mutation; the TM now
    fails fast on stale handles (test added) and the reviewer rewrote
    probe23 to thread returned hybrids.
  - probes 24, 25: exit 0. probe26: original review draft has a reader
    syntax error (superseded); probe26b exits 0.
  - probes 27, 28, 29: exit 0.
- Bench scripts committed: `bench/src/holon/bench/perf.clj`,
  `bench/src/holon/bench/lattice.clj`.

## Phase 4 C1: forecast simulation parallelism

The posterior negative-binomial forecast simulates independent paths over a fixed
eight deterministic chunks (each chunk owns its RNG stream from `seed` and chunk id,
its own scratch arrays, and writes disjoint simulation columns of `:totals`/`:paths`).
`holon.lattice.parallel` adds a lazy bounded shared pool (`max-pool-size` 8 daemon
threads reused across calls; idle threads kept 60s):

- Worker policy: option `:workers N` > model config `:workers` > `JOLT_WORKERS` env
  (positive integer) > available processors; capped by non-empty chunks and the pool
  bound. `:workers 1` runs chunks inline serial. Work below 100,000 node-bin-sims runs
  inline even when more workers are requested. Calls already executing inside a pool
  worker (or bound as a worker) run inline to avoid nested oversubscription.
- Chunks are grouped into at most `workers` tasks per call; per-chunk scratch arrays
  (histories, path state, factors, shocks) are allocated once per chunk and reused
  across its simulations instead of once per simulation; values copied/reset are
  identical, so outputs stay bit-identical for any worker count.
- Tests (`holon.lattice.parallel-test`): worker resolution/env/caps, bit-identical
  forecasts for workers 1/default/2/3/8/20 and 10,000-sim multi-kind models (with
  samples and paths), config override/precedence and invalid values, small-job inline
  with zero pool threads, bounded pool reuse/thread counts, and nested-worker guard.
- Bench (`jolt -M:bench -m holon.bench.lattice`, 7,533 nodes, horizon 13, sims 16,
  Apple Silicon 10 logical cores, 2026-12-18):
  - pre-C1 `lat/forecast` row (~2.9 s) was already parallel: the old code ran
    each chunk with `clojure.core/future`, which in Jolt forks a thread per
    future (8 fresh threads per call). It was not a serial time.
  - `workers 1`: min 7656 ms, median 7687 ms — first true serial measurement,
    7.4 s, so it is not a regression against the old future-parallel row;
  - `workers 8`: min 1765 ms, median 1789 ms -> **4.30x** vs workers 1;
  - default workers: min 1746 ms, median 1771 ms -> **4.34x** vs workers 1,
    and about 1.6x faster than the old future-parallel ~2.9 s row, with no
    per-call thread churn and bounded reusable workers.
- Saturated-pool concurrency: when all supported workers are busy in another
  call, `run-chunks` catches `RejectedExecutionException` around submission
  and runs that chunk group inline on the submitting thread instead of
  throwing; chunk outputs remain disjoint and bit-identical. Task exceptions
  unwrap from `ExecutionException`. Tests cover two concurrent run-chunks
  calls over a saturated pool, two concurrent above-threshold forecasts
  matching workers 1 bit-for-bit, and unwrapped chunk exception propagation.
- Full engine suite: 272 tests / 19,109 assertions green; bnm-compat 11 tests / 175
  assertions green (forecast outputs unchanged); bench test suite green.


## Phase-1 GLA GPU train-step comparison (Task 9)

Runtime `v0.8.37-346-gc35ce6365`; device Apple M1 Max for both Metal and
hardware Vulkan. Workloads use vocab 256, d-in 24, d-k/d-v 16, d-ff 32,
SWA window 32, model seed 1, token seed 3, and T=48 or T=256. Multi-step is
four public train calls. The commands were run serially with no other
benchmark load:

```sh
JOLT_GPU=metal jolt -A:bench -m holon.bench.gla-gpu --warmup 4 --runs 15
JOLT_GPU=vulkan jolt -A:bench -m holon.bench.gla-gpu --warmup 4 --runs 15
```

All times are microseconds. `N cold` and `G cold` are the first public call
for that operation; warmed min/median use interleaved native/GPU iterations.
The GPU rows are phase-1 `:gpu-boundary` calls, including parameter and
optimizer upload, buffer allocation, dispatch, public synchronization, CPU
download, and result materialization. Speedup is native time / GPU time.

### Historical 49-dispatch Metal

| T | Operation | N cold | G cold | N min | N median | G min | G median | Min speedup | Median speedup |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | forward | 369176 | 696220 | 927 | 952 | 4774 | 6275 | 0.194x | 0.152x |
| 48 | backward | 925496 | 35351 | 3919 | 4067 | 8887 | 9395 | 0.441x | 0.433x |
| 48 | train-step | 5075 | 8529 | 4687 | 4868 | 7560 | 8007 | 0.620x | 0.608x |
| 48 | multi-step | 19487 | 38914 | 19175 | 19618 | 33658 | 37252 | 0.570x | 0.527x |
| 256 | forward | 359335 | 12689 | 5112 | 5358 | 7994 | 9559 | 0.639x | 0.561x |
| 256 | backward | 920578 | 27107 | 27399 | 27813 | 18096 | 21677 | 1.514x | 1.283x |
| 256 | train-step | 32183 | 17793 | 31817 | 32377 | 13614 | 17008 | **2.337x** | **1.904x** |
| 256 | multi-step | 130665 | 67974 | 128606 | 129678 | 54121 | 59250 | 2.376x | 2.189x |

Metal passes the 1.20x release gate on combined T=256 train-step in both
minimum and median. T=48 remains native-faster.

### Historical 49-dispatch hardware Vulkan

| T | Operation | N cold | G cold | N min | N median | G min | G median | Min speedup | Median speedup |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | forward | 356677 | 705142 | 915 | 932 | 6271 | 6579 | 0.146x | 0.142x |
| 48 | backward | 861155 | 53730 | 3916 | 3958 | 15629 | 16164 | 0.251x | 0.245x |
| 48 | train-step | 4903 | 18773 | 4752 | 4826 | 15620 | 15931 | 0.304x | 0.303x |
| 48 | multi-step | 19681 | 64342 | 18671 | 19051 | 62681 | 63909 | 0.298x | 0.298x |
| 256 | forward | 347989 | 17028 | 5096 | 5197 | 10455 | 11385 | 0.487x | 0.456x |
| 256 | backward | 882107 | 39159 | 27176 | 27467 | 28954 | 32055 | 0.939x | 0.857x |
| 256 | train-step | 33198 | 31344 | 31451 | 32533 | 26853 | 27191 | **1.171x** | **1.196x** |
| 256 | multi-step | 132456 | 117434 | 128902 | 129552 | 112777 | 115926 | 1.143x | 1.118x |

Vulkan does not satisfy the 1.20x gate on this final full run. Repeated
isolated T=256 comparisons crossed 1.20x in some runs and fell below it in
others, so release readiness is not claimed and the Vulkan gate remains open.
The measured Apple M1 Max Vulkan device is hardware, not a software fallback.

### Historical 49-dispatch boundary cost profiles

These are separately instrumented warmed train-step calls from the same final
benchmark. Recording rows measure host command construction; submission/wait
includes GPU execution and synchronization. Download is read overhead after
excluding submission/wait (timer resolution rounds it to zero here). These
profiles are diagnostic and are not added to the warmed timings.

| Backend | T | Dispatches | Pack | Buffer alloc + upload | Forward record | Backward record | Submit + wait | Download | CPU materialization |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Metal | 48 | 49 | 52 | 862 | 566 | 1385 | 3885 | 0 | 320 |
| Metal | 256 | 49 | 49 | 2308 | 606 | 1091 | 7034 | 0 | 315 |
| Vulkan | 48 | 49 | 44 | 1186 | 553 | 1095 | 11507 | 0 | 301 |
| Vulkan | 256 | 49 | 49 | 3268 | 666 | 1240 | 20870 | 0 | 303 |

Optimizations retained at that stage included whole-train dispatch batching, packed forward
and backward scratch buffers, one packed Adam kernel with a decay mask,
parallel recurrent state/readout and reverse-partial reductions, fused
projection and bias work, and reuse of forward FFN/SWA scratch during full
train. Custom output, FFN-backward, packed-state, and embedding/convolution
rewrites were measured and discarded when they regressed. Native implementation
files were not changed; paired native times stayed within observed run noise.

Correctness for these measurements: Metal and Vulkan each pass the complete
`holon.memory.gla-gpu-test` suite (19 tests, 142340 assertions) and the GLA
benchmark schema/batching suite (5 tests, 610 assertions). The schema includes
`gpu-batching-does-not-change-results`, which compares batched and immediate
submission and verifies submission errors propagate without a native retry.


### Follow-up dispatch-reduction experiment

The next experiment targeted the 49 operations in the original profile. Four
safe fusions reduced it to 45: final RMS reciprocal, SiLU/SWA copy, and three
FFN bias reductions collapsed into one kernel. Combining base+SWA weight and
input gradients then reduced it to 43. These preserved public operation order,
CPU results, and packed owner/view discipline. Separate SWA-lag and
convolution-bias fusions were rejected by Jolt's alias checks; a combined
three-axis base+SWA projection kernel hit the native region's local-loop
analysis limit and was discarded.

The full original benchmark was run after each measured stage with
`--warmup 4 --runs 15`. Metal/Vulkan train-step results at T=256:

| Dispatches | Metal min / median | Vulkan min / median | Gate result |
|---:|---:|---:|---|
| 45 | 2.364x / 1.859x | 1.189x / 1.194x | Vulkan misses both |
| 43 | 2.451x / 1.829x | 1.191x / 1.206x | Vulkan minimum still below 1.20x |

The final 43-dispatch Vulkan profile was native 31451/32165 us and GPU
26415/26678 us (minimum/median). Its instrumented submit+wait was 20750 us.
Median exceeds 1.20x, but the release rule requires both minimum and median,
so the gate remains open. No isolated passing run is used to claim success.
The final native focused suite passed 50 tests / 3879 assertions and each GPU
suite passed 19 tests / 142340 assertions.


### Additional bias-fusion experiment (discarded)

A subsequent attempt combined output bias with the FFN bias kernel, reducing
43 to 42 dispatches while preserving the required final `bias-grad!` failure
injection path. It passed the full Metal and Vulkan GPU suites but regressed
the full T=256 benchmark: Metal 2.063x/1.723x and Vulkan 1.140x/1.106x
(minimum/median). The larger output-vocabulary grid cost more than the saved
submission. The change was reverted completely. The retained implementation
remains the 43-dispatch version at Vulkan 1.191x/1.206x; its minimum gate is
still unmet. A separate 29-buffer projection combination was also rejected by
Jolt's duplicate-output alias rule and was not retained.


### Host conversion/materialization investigation

The host cost center was measured separately. A double-to-float parameter array
conversion costs 111 us (15760 elements); a 4096-element float-to-double
conversion costs 31 us, and per-call overhead for small parameter arrays is
below timer resolution. Jolt native regions and `defnative` reject `^floats`
parameters, so a safe native-region conversion cannot be added for the GPU's
float arrays. The existing typed Clojure conversion loops were retained; no
pointer bit-casts or public ownership changes were introduced.

A full benchmark after this investigation passed Metal T=256 at 2.381x/1.823x
and missed Vulkan at 1.184x/1.163x (minimum/median). The implementation is
unchanged from the retained 43-dispatch version. The Vulkan gate remains open.


### Structural timestep-fusion experiment (blocked)

A 26-buffer `post-forward!` kernel was implemented to compute recurrent readout,
full SWA scoring/value accumulation, residual/gate, complete FFN, RMSNorm, and
the reciprocal in one operation per timestep. It used grouped parameters to
stay within function and kernel buffer limits and was enabled only for the
combined FFN+SWA, non-branch-normalized architecture. A score-width naming
collision was fixed, after which the four-token correctness test did not
complete native-region compilation after more than seven minutes. The process
was stopped and the experiment was reverted. No valid correctness or timing
result was available. The retained 43-dispatch implementation and its open
Vulkan minimum gate are unchanged.


### Retained 43-dispatch full benchmark rows

These are the complete retained-run rows from `task-9-metal-dispatch.edn` and
`task-9-vulkan-dispatch.edn`, using the same command, workloads, and timing
conventions shown above. The earlier 49-dispatch tables are historical, not the
retained implementation. All values are microseconds; speedup is native/GPU.

#### Retained Metal

| T | Operation | N cold | G cold | N min | N median | G min | G median | Min speedup | Median speedup |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | forward | 366465 | 797870 | 916 | 970 | 4934 | 7032 | 0.186x | 0.138x |
| 48 | backward | 909436 | 34296 | 3934 | 4055 | 8430 | 8993 | 0.467x | 0.451x |
| 48 | train-step | 5068 | 9806 | 4805 | 4936 | 7601 | 8047 | 0.632x | 0.613x |
| 48 | multi-step | 19662 | 37588 | 19083 | 19405 | 33807 | 37243 | 0.564x | 0.521x |
| 256 | forward | 353670 | 12096 | 5196 | 5365 | 7941 | 9436 | 0.654x | 0.569x |
| 256 | backward | 926079 | 20337 | 27466 | 27751 | 19080 | 21756 | 1.440x | 1.276x |
| 256 | train-step | 32522 | 18586 | 31973 | 32496 | 13047 | 17767 | **2.451x** | **1.829x** |
| 256 | multi-step | 129059 | 60113 | 128387 | 129492 | 53356 | 59180 | 2.406x | 2.188x |

The retained Metal implementation passes the 1.20x gate on combined T=256
train-step in both minimum and median.

#### Retained hardware Vulkan

| T | Operation | N cold | G cold | N min | N median | G min | G median | Min speedup | Median speedup |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | forward | 358740 | 803261 | 906 | 935 | 6091 | 6550 | 0.149x | 0.143x |
| 48 | backward | 863966 | 56219 | 3874 | 3947 | 14898 | 15692 | 0.260x | 0.252x |
| 48 | train-step | 4946 | 17869 | 4739 | 4901 | 15473 | 15931 | 0.306x | 0.308x |
| 48 | multi-step | 19125 | 62888 | 18846 | 19196 | 62239 | 63189 | 0.303x | 0.304x |
| 256 | forward | 346725 | 18064 | 5095 | 5311 | 10322 | 10830 | 0.494x | 0.490x |
| 256 | backward | 877877 | 36846 | 27291 | 27647 | 27607 | 30530 | 0.989x | 0.906x |
| 256 | train-step | 32583 | 26582 | 31451 | 32165 | 26415 | 26678 | **1.191x** | **1.206x** |
| 256 | multi-step | 127919 | 110899 | 126330 | 127917 | 109640 | 112127 | 1.152x | 1.141x |

The retained Vulkan best-effort result still misses the minimum 1.20x gate,
even though median exceeds it. The gate remains open.

#### Retained 43-dispatch boundary cost profile

| Backend | T | Dispatches | Pack | Buffer alloc + upload | Forward record | Backward record | Submit + wait | Download | CPU materialization |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Metal | 48 | 43 | 47 | 888 | 586 | 1080 | 3961 | 0 | 314 |
| Metal | 256 | 43 | 51 | 2273 | 602 | 1054 | 7350 | 0 | 624 |
| Vulkan | 48 | 43 | 50 | 1174 | 560 | 1081 | 11293 | 0 | 310 |
| Vulkan | 256 | 43 | 48 | 2772 | 601 | 1353 | 20750 | 0 | 314 |


## GPU-resident GLA training sessions (Task 10)

`holon.memory.gla.gpu.session` provides an explicitly closeable session for
repeated training and evaluation. Opening uploads model and Adam state and
allocates reusable model, activation, gradient, token, and scratch buffers.
Inside a GPU session those buffers are authoritative: edits to the old CPU model
arrays are intentionally invisible until `sync-in!`. `materialize` returns an
independent snapshot with the usual double-array `:params` and `:opt` structure.
Larger token sequences grow the operation arenas without changing model state.
`close!` and `java.io.Closeable.close` are idempotent, `with-open` releases all
owners on exceptional exits, and closed sessions reject work. A native fallback
session owns an isolated CPU snapshot and implements the same API. GPU execution
errors propagate without a native retry.

```clojure
(require '[holon.memory.gla.gpu.session :as session])

(with-open [s (session/open model {:max-seq-len 256})]
  (session/train-step! s tokens {:lr 0.01 :weight-decay 0.01})
  (session/evaluate s [tokens])
  (session/sync-in! s model)       ; only when external CPU edits are intended
  (session/materialize s))         ; current independent CPU snapshot
```

The benchmark backend `:gpu-resident` adds resident rows for `:train-step` and
`:multi-step` alongside the native and phase-1 `:gpu-boundary` rows. Use
`--resident` with `holon.bench.gla-gpu`. Warm resident samples include token
upload, dispatch, synchronization, and metric download. Session open, parameter
and optimizer materialization, and `sync-in!` are reported separately as
`:open-us`, `:synchronization {:materialize-us ... :sync-in-us ...}`; they are
not hidden inside the steady-state train timings. `:phase1-speedup` and
`:phase1-median-speedup` compare directly with phase 1.

### Resident-session measurements

The public session API is retained because resident execution provides an
additional benefit over phase 1. Measurements use `--resident --warmup 4 --runs
15`, with session open, materialization, and sync-in reported separately.

| Backend | Workload | Phase-1 min / median (us) | Resident min / median (us) | Phase-1 min / median speedup |
|---|---|---:|---:|---:|
| Metal | T=48 train-step | 8929 / 11276 | 6370 / 7519 | 1.402x / 1.500x |
| Metal | T=256 train-step | 14126 / 15782 | 10263 / 12040 | 1.376x / 1.311x |
| Metal | T=48 multi-step | 37816 / 40957 | 28678 / 31384 | 1.319x / 1.305x |
| Metal | T=256 multi-step | 60788 / 64960 | 42961 / 48121 | 1.415x / 1.350x |

Metal synchronization timings were sub-millisecond to roughly 1 ms for
materialization and sync-in; session open is reported separately in each row.
The native baseline remained between about 5.3 ms and 6.9 ms at T=48 and 33.0 ms
and 40.9 ms at T=256 for the train-step operation.

An isolated Vulkan T=48 train-step completed with phase-1 time 16546 us and
resident time 14236 us, a 1.162x improvement. Vulkan is best effort: its T=256
comparison repeatedly stalled in MoltenVK `vkWaitForFences` and was stopped,
with a later isolated run showing the same driver issue rather than useful
performance evidence. The T=256 Vulkan result is therefore not used to justify
the API. The session tests themselves pass with 2851 assertions on each backend,
including idempotent close, exceptional cleanup, capacity growth, and no native
retry after execution errors.

## Built GPU binary verification (Task 11)

`test/fixtures/gla_gpu_app` builds a closed-world smoke binary with local Holon
source paths. The first build exposed closed-world omission of `jolt.gpu`,
matrix, and backprop namespaces. Making those APIs explicit build roots retained
GPU support; `jolt build --jit` was not needed because the statically known
regions compile to C.

The binary runs base and combined train steps and a resident session, checks
native/GPU loss and accuracy within `1e-4 + 5e-3*abs(native)`, reports the
requested/actual backend and device, and exits nonzero on unexpected fallback or
non-double model arrays. Both commands completed successfully:

```sh
HOLON_GPU_TEST=1 JOLT_GPU=metal ./target/gla-gpu-smoke
HOLON_GPU_TEST=1 JOLT_GPU=vulkan ./target/gla-gpu-smoke
```

Metal and Vulkan both reported base loss `1.6094269752502441`, combined loss
`1.8572200536727905`, accuracy `0.0`, and resident loss `1.8572200536727905`.
The reported device was Apple M1 Max on each backend. Generated binaries are
removed after recording the verification results.

### Performance variability during built-binary verification

The original Task 9 retained full run remains the accepted Metal gate result:
2.451x minimum and 1.829x median. During Task 11's later repeated benchmark,
Metal T=256 train-step produced 1.297x minimum / 0.024x median in one full run
and 1.391x minimum / 0.040x median in another. These later medians are affected
by large submit/wait outliers and do not satisfy the gate. Vulkan produced
1.134x minimum / 1.143x median in the later comparison.

The user accepted the earlier gate evidence with the current variability
documented explicitly. No new performance claim is made from the anomalous
later runs. Built-binary correctness, mutant probes, and all GPU session tests
pass on both backends.
