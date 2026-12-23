(ns holon.agent.metastable
  "Deterministic generic metastable-basin partitioner and consolidation
  lifecycle facade over metastable-discovery and metastable-consolidation:
  spectral partition discovery, portal distributions, slow-cadence
  hysteresis, grounding registry birth/split/merge transfers and EDN-safe
  snapshots."
  (:require [holon.agent.metastable-consolidation :as cons]
            [holon.agent.metastable-discovery :as disc]))

(def schema-version disc/schema-version)
(def defaults disc/defaults)
(def discover-partition disc/discover-partition)
(def validate-partition disc/validate-partition)
(def update-portals disc/update-portals)
(def portal-probs disc/portal-probs)
(def transfer-descriptors cons/transfer-descriptors)
(def make-partitioner cons/make-partitioner)
(def consolidate cons/consolidate)
(def maybe-consolidate cons/maybe-consolidate)
(def observe-transition cons/observe-transition)
(def rename-micros cons/rename-micros)
(def validate-partitioner cons/validate-partitioner)
(def snapshot cons/snapshot)
(def restore cons/restore)
