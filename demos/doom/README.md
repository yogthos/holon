# Holon Doom demo

Realtime ViZDoom demo for the generic Holon agent layers (`holon.agent.*`).
All Doom/ViZDoom classification, geometry, action mapping, baselines and
scenario configuration live in this directory; the engine under `src/holon`
stays domain-free.

## Layout

- `sidecar/doom_env.py`: line-delimited JSON sidecar around ViZDoom. Handles
  sync PLAYER training and ASYNC_PLAYER realtime smoke, episode seeding,
  labels/objects/game variables, and 160x120 GRAY8 frames downsampled to an
  8x6 tile grid when `pixels` is requested.
- `src/doom/classify.clj`: data-driven entity table, class x sector x
  distance item SDRs, geometry, scalar channels, need values, event deltas,
  episode phase.
- `src/doom/pixels.clj`: D4 tile saliency (center-surround contrast, motion,
  edge energy), class labels, goal weighting, attended-tile SDR items, and
  label-overlap metrics for attention evaluation.
- `src/doom/actions.clj`: action groups and mapping to ViZDoom buttons.
- `src/doom/agent.clj`: adapter feature space (627 bits: items 256, scalar
  bearing/health/ammo/threat/proximity blocks, events 32, TM context 256),
  attention focus, needs and scenario wiring into `holon.agent.loop`.
- `src/doom/baselines.clj`: random, scripted utility bot, linear Q(lambda)
  on the same encoded features.
- `src/doom/env.clj`: sidecar Env implementation plus an in-Jolt toy Env
  used by unit tests (no ViZDoom required).
- `src/doom/run.clj`: trial/baseline/ablation/trace runner, latency
  breakdown measurement, async smoke CLI.
- `src/doom/hierarchy.clj`: opt-in hierarchy adapter (fixed pre-registered
  config, goal-block apical TM width, persistent episode-reset wrapper) and
  read-only hierarchy/habitual diagnostics extraction.
- `src/doom/hierarchy_eval*.clj`, `src/doom/hierarchy_aggregate.clj`,
  `src/doom/hierarchy_report.clj`: separate pre-registered hierarchy arm
  shard/aggregate/latency runner and pooled diagnostics/report; protocol in
  `HIERARCHY-PREREGISTRATION.md`, artifacts in `results/hierarchy/`.
- `src/doom/learning_eval.clj`, `src/doom/learning_aggregate.clj`,
  `src/doom/learning_report.clj`, `src/doom/learning_common.clj`: separate
  post-review-6 matched flat/hierarchy learning protocol runner and report
  (`LEARNING-R2-PREREGISTRATION.md`, artifacts in `results/learning-r2/`).
- `src/doom/model_sweep*.clj`: bounded model-size variant profiles and
  shard/aggregate/latency runner for the model-size sweep and diagnosis-r1
  protocols (`MODEL-SIZE-SWEEP-PREREGISTRATION.md`,
  `DIAGNOSIS-R1-PREREGISTRATION.md`, artifacts under
  `results/model-size-sweep/` and `results/diagnosis-r1/`).
- `src/doom/senses.clj`, `sidecar/doom_senses.py`: Doom as raw senses for the
  generic runtime: the picture, both ears, own turning, pain and health. No
  labels, objects, positions or compass angle. Kills and rewards are kept apart
  for scoring and never reach the agent. The other adapters here still use
  labels and hand-made summaries (issue 39).
- `src/doom/scenarios.clj`: scenario loader, content-hash, defaults.
- `scenarios/*.edn`: pre-registered scenarios and thresholds
  (`PREREGISTRATION.md`).
- `test/`: unit tests (classification fixtures, action round trips, pixel
  saliency, feature width/TM cache, reward signs, checkpoint resume, pure
  full-width latency budget) and sidecar-gated integration tests.
- `fixtures/`: recorded sidecar states (labels/objects/vars and tile grids)
  used by the offline unit tests.
- `results/`: official JSONL logs, traces, ablations, latency and async
  smoke output (summary in `../../docs/DOOM-RESULTS.md`).

## Setup

Requires Jolt and Python 3 with ViZDoom (`vizdoom==1.3.3` is what the
committed results use). The repo does not vendor ViZDoom.

```bash
cd demos/doom
python3.11 -m venv .venv
.venv/bin/pip install vizdoom==1.3.3
export DOOM_PYTHON="$PWD/.venv/bin/python"   # or rely on .venv auto-detection
```

The sidecar defaults to `DOOM_PYTHON`, `.venv/bin/python`, or `python3`, and
`DOOM_SIDECAR` or the adjacent `sidecar/doom_env.py`.

## Tests

From `demos/doom`:

```bash
jolt -M:test                 # unit tests; integration tests auto-skip without DOOM_PYTHON
DOOM_PYTHON=... jolt -M:test # unit + sidecar integration (latency/async)
```

Unit tests do not require ViZDoom: they use recorded fixtures and the in-Jolt
toy environment. Sidecar integration tests include seeded pairing, a
scripted basic episode, alias-free async smoke and the end-to-end latency
budget. Run latency measurements and the sidecar latency test on a quiet host:
under heavy external load the median still meets the 2 ms budget but the
p99 5 ms budget can be exceeded.

## Running experiments

All commands run from `demos/doom` with `DOOM_PYTHON` set:

```bash
# one policy on a scenario, with optional JSONL outputs
jolt -M:run trial --scenario basic --policy agent --seeds 1,2,3,4,5 \
  --episodes 12 --out results/trial.jsonl --summary-out results/trial.edn

# all baseline + agent trials on the structured scenarios
jolt -M:run all --seeds 1,2,3,4,5 \
  --policies random,scripted,linear-q,agent \
  --out results/trials.jsonl --summary-out results/summary.edn

# D4 pixel-only basic (labels/objects off, 8x6 gray tiles)
jolt -M:run all --scenario basic_pixels --seeds 1,2,3,4,5 \
  --policies random,linear-q,agent --out results/d4.jsonl

# ablations (attention/TM off, needs/env/teacher-only)
jolt -M:run ablate --seeds 1,2,3,4,5 \
  --ablations default,attention-off,tm-off,needs-only,env-only,teacher-only \
  --out results/ablations.jsonl --summary-out results/ablations_summary.edn

# drive/attention/action traces (every 10 decisions)
jolt -M:run trace --seeds 1,2,3,4,5 --trace-every 10 --out results/traces.jsonl

# latency at several frame-skips with breakdown
jolt -M:run latency --scenario defend_the_center --steps 1200 \
  --frame-skips 2,4,8 --out results/latency.txt

# async realtime smoke (ASYNC_PLAYER, 40 decisions, play log included)
jolt -M:run async-smoke --scenario basic --steps 40 --out results/async-smoke.txt

# attention relevance from traces
jolt -m doom.attention-eval --budget=6 results/traces.jsonl

# separate unified sensorimotor runtime arm evaluation (RFN-PREREGISTRATION.md)
jolt -M:rfn shard --scenario basic --seed 1 --episodes 60 --out results/rfn/shards/basic-seed1.edn
jolt -M:rfn aggregate --shards-dir results/rfn/shards --out-dir results/rfn
jolt -M:rfn latency --scenario defend_the_center --seed 1 --decisions 200

# separate opt-in hierarchy arm evaluation (HIERARCHY-PREREGISTRATION.md)
jolt -M:hierarchy shard --scenario basic --seed 1 --episodes 60 --out results/hierarchy/shards/basic-seed1.edn
jolt -M:hierarchy aggregate --shards-dir results/hierarchy/shards --out-dir results/hierarchy
jolt -M:hierarchy latency --scenario defend_the_center --seed 1 --decisions 200

# separate post-review-6 matched flat/hierarchy learning evaluation (LEARNING-R2-PREREGISTRATION.md)
jolt -M:learning shard --arm sensorimotor-flat --scenario basic --seed 1 --episodes 60 --out results/learning-r2/shards/sensorimotor-flat-basic-seed1.edn
jolt -M:learning aggregate --shards-dir results/learning-r2/shards --out-dir results/learning-r2 --commit <code-commit> --shard-commit <code-commit>

# separate model-size sweep / diagnosis-r1 variants (MODEL-SIZE-SWEEP-PREREGISTRATION.md, DIAGNOSIS-R1-PREREGISTRATION.md)
jolt -M:sweep shard --variant medium --arm flat --scenario basic --seed 1 --episodes 24 --out results/model-size-sweep/shards/medium-flat-basic-seed1.edn
jolt -M:sweep aggregate --shards-dir results/model-size-sweep/shards --out-dir results/model-size-sweep --commit <code-commit> --shard-commit <code-commit> --seeds 1,2,3 --episodes 24 --phase screening
jolt -M:sweep latency --variants medium,noskill --arms flat --scenario defend_the_center --seed 1 --decisions 200 --out results/diagnosis-r1/validation/latency.edn
```

## Scenario summary

See `PREREGISTRATION.md` for thresholds, learning rates, seeds and metric
definitions. Results and honest limitations are in `../../docs/DOOM-RESULTS.md`.
