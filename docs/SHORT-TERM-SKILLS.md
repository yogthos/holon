# Short-term skill learner

`holon.agent.skill` is an opt-in, domain-generic table learner for short-term
action outcomes over sparse discrete cues. One learner tracks one measurable
outcome. It complements (rather than replaces) temporal memory, EFE planning,
the normalized habitual actor-critic and the priority agenda: it provides a
fast cue-action-outcome association memory for contexts with delayed or
changing feedback.

This module is extracted from [PR #1](https://github.com/yogthos/holon/pull/1)
by isaksky. The PR's Doom/agent experiment wrappers, Python scripts, raw CSV
results and historical study documents stay in that research branch; its
numbers were produced at commit `6ca3c0a` before the current engine changes
and are not current benchmarks. The engine module is generic, default-off,
and makes no changes to existing learning paths.

## API

```clojure
(require '[holon.agent.skill :as skill])

(def health (skill/make-skill 3 2 {:mode :event :horizon 1}))
(def ammo   (skill/make-skill 3 2 {:mode :event :horizon 1}))

;; One cue, two observed actions, separate outcome measurements.
(skill/observe! health [0] 0 1)
(skill/observe! ammo   [0] 0 0)
(skill/observe! health [0] 1 0)
(skill/observe! ammo   [0] 1 1)

;; Changing priorities reweight existing tables without retraining.
(skill/arbitrate [[health 10.0] [ammo 0.1]] [0] 0.0) ; [1.0 0.0]
(skill/arbitrate [[health 0.1] [ammo 10.0]] [0] 0.0) ; [0.0 1.0]
```

- `(make-skill width actions opts)` builds a table for integer cue IDs in
  `[0,width)` and actions in `[0,actions)`. Options:
  - `:mode :event` (default): after a complete `:horizon`-step window, records
    whether any observed signal in the window was positive. Missing steps use
    signal `0`; `end-episode!` drops incomplete windows.
  - `:mode :lags`: records the signed signal at each delay `0..horizon-1`
    against the cue/action that occurred at that delay (moving window).
  - `:memory` caps effective sample count for a moving average (forgetting).
  - `:prior` shrinks low-count action means toward zero (`n/(n+prior)`).
  - `:minimum` requires this many samples for every action before a cue
    contributes a prediction.
  - `:horizon` positive integer; `:delay` optional fixed delay (0..lags-1).
- `(observe! skill cues action signal)` advances one step; `cues` is a
  sequence/long-array of active cue bits (sparse SDR or feature indices), no
  cues advances time. Training mutates the learner (one owner).
- `(end-episode! skill)` drops incomplete windows at a terminal boundary.
- `(predict skill cues)` averages eligible cue tables and returns the delay
  with the largest action contrast (`{:lag :scores :spread}`), or `nil` when
  no cue has enough examples for every action.
- `(recommend skill cues)` returns the lowest-index best action, or `nil` for
  unseen/flat evidence.
- `(calibrate skill)` (for `:lags`) picks a delay after exploratory play by
  pooling squared action contrasts weighted by least-sampled action; prefers
  earliest delay at half peak evidence; no evidence falls back to immediate
  feedback. Returns a skill sharing the training arrays with fixed `:delay`.
- `(probabilities skill cues epsilon)` returns the action distribution with
  uniform fallback for unseen/flat cues and epsilon exploration.
- `(arbitrate [[skill weight] ...] cues epsilon)` combines compatible outcome
  tables by nonnegative priority weights. Changing need priorities reweights
  predictions immediately without retraining. Unavailable predictions
  contribute no preference.
- `(sample probs rng)` draws one action using the supplied holon RNG.
- `(snapshot skill)` / `(restore snap)` give an independent EDN-safe copy of
  counts, means, pending windows and delay for checkpointing/replay.

## Properties and limits

- Deterministic for fixed seeds/inputs; EDN-safe snapshots; no external
  dependencies; no Doom/scenario tokens.
- `predict` uses one calibrated/common delay per table; it measures
  associations (not causal attributions) and assumes caller-supplied signals
  are meaningful outcome measurements.
- Storage grows as `width * actions * lags` plus pending horizon; sparse cues
  are averaged within the table.
- The learner is not wired into the default agent or sensorimotor loop yet.
  Planned integration (`holon-x19` / `holon-g4a` / `holon-o0r` / `holon-8t8`)
  consumes shared feature-space cue indices, shared action-space composite
  indices, grounded drive-reduction/event outcome channels, and priority-agenda
  weights, and exposes it as a fast skill proposal alongside EFE/habitual/
  arbiter proposals with snapshot/restore/telemetry.
