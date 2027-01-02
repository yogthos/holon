# Holon benchmarks

Benchmarks live in their own source root so `src/` stays the general engine.
Namespaces are unchanged (`holon.bench.*`); run them with `-A:bench`.
Engine tests use the synthetic generators in `bench/src` via the `:test`
alias, and the benchmark tests run with `-A:bench-test`.

```sh
jolt -A:bench -m holon.bench.perf      # in-repo performance microbench
jolt -A:bench -m holon.bench.lattice   # 7.5k-node lattice scale bench
jolt -A:bench -m holon.bench.lm        # real-text byte LM baseline
jolt -A:bench -m holon.bench.gla-gpu   # paired native/phase-1 GPU GLA timings
JOLT_GPU=metal jolt -A:bench -m holon.bench.gla-gpu
JOLT_GPU=vulkan jolt -A:bench -m holon.bench.gla-gpu
jolt -A:bench -m holon.bench.perception # hierarchical perception benchmark
jolt -A:bench -m holon.bench.control    # control-channel / policy-loop benchmark
jolt -A:bench -m holon.bench.inference-learning # online learning / shock / growth benchmark
jolt -A:bench -m holon.bench.hierarchical-inference # single-path hierarchical active-inference ablation sweep
jolt -A:bench -m holon.bench.retirement-ablation # post-cutover competing-loop retirement ablations
jolt -M:bench-test                     # benchmark tests (holon.bench.lm-test)
jolt test                              # engine suite
jolt bench-test                        # benchmark suite
jolt test-all                          # both suites
```

Contents:

- `bench/src/holon/bench/`: `perf`, `lattice`, `lm`, `lm_suite`, `baselines`,
  `hawkes`, `sequences`, `unified`, `perception` (`holon-qdz.2`;
  `docs/PERCEPTION-BENCHMARK.md`, `bench/results/perception/`) and `control`
  (`holon-qdz.3`; `docs/CONTROL-CHANNEL-BENCHMARK.md`,
  `bench/results/control/`), `inference_learning` (`holon-qdz.4`;
  `docs/INFERENCE-LEARNING-BENCHMARK.md`,
  `bench/results/inference-learning/`), `hierarchical_inference`
  (`holon-qdz.5`; single-path since `holon-qdz.7`;
  `docs/HIERARCHICAL-INFERENCE-MODE.md`;
  `bench/results/hierarchical-inference-single-path/summary.edn` for the
  current recorded single-path ablation run), `retirement_ablation`
  (`holon-qdz.10`; `docs/POST-CUTOVER-UNIFICATION.md`,
  `bench/results/retirement-ablation/`).
  Pre-cutover Stage 4/5a artifacts remain frozen at
  `bench/results/hierarchical-inference/` and
  `bench/results/inference-promotion/` (`holon-qdz.6`,
  `docs/INFERENCE-PROMOTION-GATE.md`); the Stage 5a promotion runner was
  retired with the legacy comparator modes in Stage 5b.
- `bench/test/holon/bench/lm_test.clj` and `bench/test/holon/bench/test_runner.clj`.
- `bench/scripts/`: LM data fetch, `run-lm-bench.sh`, FFN/SWA ablation
  (`gla-ablation.clj`), mutation probe (`gla-mutants.clj`), lattice regime
  sweep and pool temper sweep.
- `baselines_torch.py`: matched-parameter Transformer and Mamba-lite
  baselines (external PyTorch oracle via `uv`, not part of the Jolt runtime).

`holon.bench.hawkes` and `holon.bench.baselines` are synthetic coupled
multi-channel Hawkes worlds and an online bigram baseline; `holon.bench.sequences`
is the high-order noisy sequence stream from `sequence_simulations.py`;
`holon.bench.lm` is the byte-level LM runner.

`holon.bench.gla-gpu` prints EDN rows for forward, backward, train-step, and
four-step training at combined FFN+SWA `T=48` and `T=256`. With no `JOLT_GPU`
setting it runs native only. `--workload combined-t48`, `--warmup N`, `--runs N`,
`--multi-steps N`, and `--no-interleave` override the defaults. Cold first-use
and warmed minimum/median timings include public synchronization, all phase-1
CPU/GPU transfers, buffer allocation, and result materialization.

## Real-text LM runs

For small real-text runs, fetch the slices with `bench/scripts/fetch-lm-data.sh`
(writes `data/` in the repo root), then run `jolt -A:bench -m holon.bench.lm`,
or `bench/scripts/run-lm-bench.sh small|large|long` for the scripted comparisons
including the torch baselines via `uv run --with torch`.
`jolt -A:bench bench/scripts/gla-ablation.clj` runs the FFN/SWA ablation and
matched-parameter controls, `jolt -A:bench bench/scripts/gla-mutants.clj` runs
the finite-difference mutation probe for the FFN/SWA kernels, and
`jolt -A:bench bench/scripts/pool-temper-sweep.clj` reproduces the pool temper
sweep. `docs/LM-RESULTS.md` describes the splits and validation-set caveats.

`holon.bench.lm` is the byte-level LM runner and `holon.bench.baselines` is the
Jolt bigram baseline. Hybrid/unified pool options `:pool-temper` (default 1.0)
and `:pool-discount` (default 0.995) are threaded into `blend/make-pool`; the
temper sweep in `docs/UNIFIED-RESULTS.md` kept 1.0 because lower temper raised
mixture excess loss/Brier and only damped a transient lucky-streak noise peak.
`bench/baselines_torch.py` has matched-parameter Transformer and Mamba-lite
baselines; it runs under PyTorch via `uv` as an external reference oracle and
is not part of the Jolt runtime.

See `scripts/bnm-ab/` for the reproducible `bnm.model` A/B harness (kept in
place until Stage 3 finishes). `docs/LM-RESULTS.md` has the full numbers and
caveats; `docs/PERF.md` has the performance baseline and Perf Round 2 results.
