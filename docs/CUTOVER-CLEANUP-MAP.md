# Post-cutover cleanup map (`holon-qdz.11`)

This is about the cutover to one inference path. What the cutover to one core on
frames and places deletes, and who has to move first, is in the
[second part](#cutover-to-the-core-on-frames-and-places).

Audit date: 2026-12-21, after the Stage 5b single-path promotion
(`holon-qdz.7`) and before the final Stage 6 provenance pass. Scope: `src/`,
`demos/`, `bench/src`, tests and docs. The goal is one canonical implementation
per active mechanism, no stale mode switches or dead runtime options, and no
new quality/duplicate/lint deltas.

## Removed legacy seams and dead code

| Area | Removed / migrated | Replacement or rationale |
|---|---|---|
| Runtime mode | `:inference-mode` (`:legacy`/`:hierarchical`), `hierarchical-inference-config/modes`, `inference-mode`, legacy runtime branch, mode validation | Every runtime builds the `:inference` state and runs the unified hierarchical engine before decisions. |
| State belief | Runtime scope-soft centroid helpers (`scope-candidates`, `top-k-similarities`, `scope-soft-belief`, `decision-state-belief`) and `:state-belief-mode` | Exact tree-BP `q_0` belief is the only state-belief path; perception benchmark's `:scope-soft` centroid baseline is an external benchmark comparator, not a runtime seam. |
| Precision attention | `src/holon/sensorimotor/precision_attention.clj`, runtime `:precision-gain?` resolution/gating path and scalar precision-attention helpers | Inference control `Pi_ctrl`/novelty mass generate attention maps through the retained `attention/precision-salience-map` API; optional learning-rate modulation uses `:inference-gain?` and `hierarchical-inference-control/gain-factor`. |
| Top-down runtime seam | `hierarchy-runtime/decision-opts`, `merge-decision-opts`, `attention-salience`, `hierarchy/top-down-efe-opts` and the old `decision-efe-opts` grounding argument | Runtime EFE consumes the control channel's `:state-prior`/`:state-prior-precision`; `goals/attenuate-top-down-precision` remains the canonical safety gate inside `inference-control/control-precision`. The hierarchy planner's persisted top-down potential/refresh remains internal hierarchy-stage option planning. |
| Decision combination | `combine-linear`, linear weight/conversion helpers, `:weights-high`, `:weights-low`, `:planning-uncertainty-threshold`, `:combination-mode :linear` | Unified log-linear `decision/combine-proposals` is the only path; `:log-*` options, selection-mode sampling and `:policy-complexity` remain. |
| Benchmarks | Legacy benchmark arms, legacy scenario configuration branches, Stage 5a `bench/src/holon/bench/inference_promotion.clj` runner and its live-run test | `holon.bench.hierarchical-inference` runs the single-path ablation matrix with all Stage 5a `:ablate` arms (`:fixed-G`, `:fixed-Pi`, `:top-down-only`, `:no-emission`, `:no-habit-prior`, `:no-F-growth`, `:shuffled-coupling`, `:zero-Pi`, `:no-coupling`, `:shuffled-goal`) plus frozen/random controls. Pre-cutover Stage 4/5a artifacts remain frozen and are guarded by artifact-roundtrip tests. |
| Doom config | `:combine {:planning-uncertainty-threshold 0.35}` in `doom.sensorimotor`; `:weights-high`/`:weights-low` model-sweep diagnosis variants | Migrated to empty/default log-linear combine and `:log-*` keys; `DOOM` unit tests and historical protocol notes updated. |
| Dead inference config | Hierarchical-inference `:max-states` and `:max-basins` (validated but never read) | Removed from defaults and validation; state/basin bounds remain owned by grounding/hierarchy config. |
| Dead helpers | `emission/validate-option`, `arbiter/forget-dt`/`forget-var`, `grounding/valid-modality-weight?`/`merge-region-maps`, `hierarchy-sync/invalid!`, `agenda/top-concern`, `semimarkov/shock-discount-portal`, `preference/drive->log-preference` | Removed after static cleanup and test verification; no callers or documented API remained. |

## Preserved intentional mechanisms

- `goals/attenuate-top-down-precision`: canonical drive/floor/urgency/surprise/
  escape safety gate used by `inference-control/control-precision`.
- Bellman-max diffusion (`holon.agent.graph/diffuse-potential`) for portal and
  control-channel subgoal potentials.
- Anti-dwell/settle and sojourn/escape shaping (`holon.agent.efe-extensions`,
  `grounding/outcome-utilities`, `hierarchy-planner`).
- Hierarchy failure/damage risk penalties (`hierarchy-risk`), deterministic
  greedy/min-continuation EFE and option search, CUSUM `g_safe` shock/damage
  attenuation, exact conjugate region filters, Gamma-Poisson semi-Markov
  timing, sparse emission/coupling caps and EDN purity.
- `hand`/`arbiter`/`skill`/`curiosity`/`agenda`/TM/region channels: still
  active in the single runtime path; retiring competing objective streams is
  the separate empirical post-cutover task `holon-qdz.10`, not a dead-code
  deletion.
- Pure/native parity kernels (policy, lattice, spatial, GLA, columns) and
  benchmark/perception baseline helpers are intentional dual implementations
  documented in `docs/DUPLICATION-NOTES.md`; the only remaining `unused-public`
  cleanup entries are the slot-indexed policy pure twins kept for parity.
- Frozen accepted artifacts and pre-cutover protocol docs: `bench/results/`,
  `demos/doom/results/`, `demos/doom/fixtures/`, parked `spatial-s1b2` files,
  Stage 4/5a summaries and their historical gate/preregistration docs remain
  unchanged.

## Quality before/after (clean static profile, jolt-metrics v0.9.0)

Before (reviewed baseline from clean archive `2733f46`):

- files=407, functions=7117, loc=135092, queue=926 (331 critical / 595
  warning), lints=91, duplicate families=128, duplicate-top-level-defs=0.

After `holon-qdz.11` cleanup (verified from clean archive `1e2d5cf`; engine
1029 tests / 206,285 assertions, bench 55 / 3,702, Doom unit 109 / 3,971
(sidecar skipped, not claimed), C0 PASS 20/20 with summary/rows/calibration
hashes unchanged and quality selftest 15 / 76):

- files=407, functions=7108, loc=135005, queue=925 (331 critical / 594
  warning), lints=91, duplicate families=128, duplicate-top-level-defs=0.
- Queue delta vs baseline: fixed=1, improved=0, worse=0, new=0. Lint delta:
  new-or-worse warning/error=0, new-info=0. Duplicate-family delta: new=0,
  fixed=0, unchanged=128.
- The quality gate passes with zero new/worse entries; the baseline refresh
  for the final Stage 6 commit and clean-archive verification are recorded in
  `docs/QUALITY-BASELINE-REVIEW.md`.

# Cutover to the core on frames and places

Audit of 2026-12-27 at `102013d`. `holon.columns.frames` takes the place of the
old columns core. `test/holon/columns/cutover_test.clj` tells who may still use
the old one. Its list of who did at `d0bd30a` is held by a digest. Whoever is
off the old core is entered under `moved`, and the test fails for anybody new,
for anybody who comes back, and for anybody who is off it and not entered. The
list also has who uses `region/state` and the belief model by numbered states,
`region/belief_action_model` with `region/belief` that hands it on. Those are not
told of here.

## Who still uses the old core

```
sensorimotor.runtime -> models, atlas, agent.frame-plan
bench.learning       -> models (only the empty map that the agent starts with)
bench.objects        -> models, voting

atlas, voting        -> models -> relations
agent.frame-plan     -> likeness
frame-tracker        -> displacement, evidence, parts, likeness,
                        frame-column, location-column
frame-column         -> column-pooler, location-column -> location-module
```

Nothing in production uses `frame-tracker`, so what only it uses is held by
tests and scripts alone. Doom has no map of either kind, it plans with numbered
states. Of what stays, the old core uses `looks`, `temporal-memory`,
`connections`, `rng`, `free-energy` and `agent.graph`, and all of those have
other users.

## Remove

A file goes once nobody is left for it in `legacy-dependents`. The tasks are
those of the frame-core cleanup plan. By `fixplan.md`, which came after it,
`sensorimotor.runtime` is not moved off the old core. It stays as the old side of
the comparison, and goes in Phase 6 with all that it alone still uses.

| File | Lines | Who has to move first | Goes with |
|---|---|---|---|
| `src/holon/columns/models.clj` | 813 | `sensorimotor.runtime`, `bench.learning` (Task 10), `bench.objects` (Task 11) | Task 12 |
| `src/holon/columns/atlas.clj` | 72 | `sensorimotor.runtime` (Task 10) | Task 12 |
| `src/holon/columns/voting.clj` | 114 | `bench.objects` (Task 11) | Task 12 |
| `src/holon/columns/relations.clj` | 110 | nobody besides `models` | Task 12, with `models` |
| `src/holon/columns/frame_tracker.clj` | 1,818 | `frame_plan_test`, `bench.learning_test` (Task 9) | Task 12 |
| `displacement.clj`, `parts.clj`, `evidence.clj`, there as well | 855, 175, 62 | nobody besides `frame_tracker` | Task 12, after `frame_tracker` |
| `location_module.clj`, `location_column.clj`, `column_pooler.clj`, `frame_column.clj`, there as well | 321, 225, 233, 76 | nobody besides `frame_tracker` | Task 12, after `frame_tracker` |
| `src/holon/columns/likeness.clj` | 29 | `frame_tracker` (Task 12), `frame_plan` (Task 10) | Task 12, whose list does not name it yet |
| `src/holon/agent/frame_plan.clj` | 309 | `sensorimotor.runtime` (Task 10) | PG-2 step 6, in Task 10 |

That are 4,874 lines in the 12 files that Task 12 names, and 338 in the other
two. The 4,764 of the plan leave out `relations.clj`.

Their tests go with them, 2,426 lines in 18 files, and 440 of `likeness_test`
and `frame_plan_test`. The 1,382 of the plan are nine of those files.

| Tests in `test/holon/columns` | Lines | What has to be kept of them first |
|---|---|---|
| `models_test`, `atlas_test`, `relations_test`, `things_test`, `voting_test` | 148, 41, 58, 55, 18 | what `voting_test` asks for is asked of the new voting (Task 11) |
| `links_test` | 94 | its worlds, which `frames_test` and `chances_test` use (Task 8) |
| `frame_tracker_test`, `oriented_map_test` | 414, 124 | the worlds that `frame_plan_test` takes from them (Task 9) |
| `frame_route_test`, `nested_frames_test`, `states_test` | 46, 438, 98 | nothing, unless Task 9 wants one of their worlds |
| `displacement_test`, `evidence_test`, `parts_test`, `location_module_test`, `location_column_test`, `column_pooler_test`, `frame_column_test` | 224, 38, 59, 98, 114, 255, 104 | nothing. `free_energy_test` holds the fast count in `parts` against the slow one, and that line goes as well |

With the files go their entries in `THIRD_PARTY_NOTICES.md` (Task 14).

## Consolidate

What stays and has to be moved to the new core:

- the tests of `sensorimotor.runtime`: what they ask is asked of
  `sensorimotor.frame-runtime`, which takes its place, or goes with what it is
  about. The design of that is in
  `docs/superpowers/specs/2026-12-27-runtime-on-places-map.md`.
- of `agent.grounding`, `encode-observation-outcome` and
  `preferences-from-needs`, which the benches go on using.
- `test/holon/sensorimotor/cutover_transitions.clj`, `cutover_folding.clj`,
  `cutover_goals.clj`, `cutover_places.clj` and
  `test/holon/agent/cutover_planning.clj`: the cases stay, their paths through
  the old model go (PG-2, Task 10).
- of `columns.sensory-regions`, 85 lines that the plan removes in Phase 6 as each
  column gets a pooler of its own: that a small sense is not drowned by a big one.
  `sensory_regions_test` asks that, and it has to be asked of the column.
- `bench.learning` with its option `:frames?` (Task 10), `bench.objects` with
  its only engine, `"models"` (Task 11).
- `frames_test` and `chances_test`, which take their worlds from `links_test`
  and so load the old core (Task 8).
- `dev/measure`: every kind of `run.sh` but `v`, three of the lines with `v` in
  `all.jobs`, and the 29 scripts that the guard names. What measures the old
  core only goes in Task 12, with the memory of it in `saved/signm72.edn`. The
  rest is pointed at the new one in Task 14.

Not for deletion yet: `hierarchy*`, `hierarchical_inference*`, `metastable*`,
`semimarkov*`, `state_discovery` and `context_split`, 8,583 lines in 30 files.
What takes their place is told in
`docs/superpowers/specs/2026-12-27-hierarchy-on-places-design.md` (PG-2 steps 5
and 6), but no task of the plan deletes them so far.

## Preserve for parity

The pairs that are written twice on purpose are in `docs/DUPLICATION-NOTES.md`.
None of them is in the old core. The model of numbered states, `region.belief`
with `region.belief_action_model`, and the planner over it, `agent.efe` with
`efe_sweep`, are no longer the runtime's after Task 10. They stay as libraries
as long as a benchmark uses them by itself.

## Preserve as frozen

What is listed as frozen in the first part and in `docs/DUPLICATION-NOTES.md`.

## Numbers before

Clean archive of `102013d`, `jolt quality` and `jolt metrics-report`:

- files=580, functions=9,994, loc=172,935, queue=1,271 (368 critical / 903
  warning), lints=98, duplicate families=156, duplicate-top-level-defs=0,
  abstraction candidates=50. The full report counts the same as the fast one.
- `runtime.clj` is the only hotspot, changed 126 times. `step*` is at
  cyclomatic complexity 185 and cognitive 180 on 553 lines, `make-runtime` at
  62 and 63 on 188.

| Part | Files | Lines | Queue | Critical | Duplicate families |
|---|---|---|---|---|---|
| the 12 sources that Task 12 names | 12 | 4,874 | 83 | 22 | 2 |
| `likeness`, `frame_plan` | 2 | 338 | 5 | 0 | 0 |
| tests of the 12 | 18 | 2,426 | 0 | 0 | 0 |
| hierarchy and inference on numbered states | 30 | 8,583 | 33 | 0 | 8 |
| `sensorimotor/runtime.clj` | 1 | 2,587 | 26 | 6 | 0 |
| the new core | 10 | 3,912 | 79 | 3 | 2 |

`jolt quality` fails here. `quality/metrics-baseline.edn` is of `14428af`, 170
files ago, and against it 155 entries of the queue are worse and 353 new, 7
fixed and 1 improved. There are 30 new duplicate families, 2 are gone, and 3
lints are new or worse. So until the baseline is refreshed (Task 14, after a
review) a change is to be held against the numbers above, not against the exit
code. The baseline was not refreshed for this audit.
