(ns holon.agent.hierarchy
  "Generic event-driven multi-timescale hierarchy coordinator facade: uniform
  DecisionLevels, relational options, boundary event clock, sojourn
  aggregation, semi-Markov updates, top-down state-prior projection and
  bounded goal-ID SDR context."
  (:require [clojure.edn :as edn]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy-consolidation :as consolidation]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-stage :as stage]
            [holon.agent.hierarchy-telemetry :as htelemetry]
            [holon.agent.hierarchy-validation :as hv]
            [holon.agent.metastable :as metastable]
            [holon.sensorimotor :as sm-rt]))

(set! *unchecked-math* true)

(def schema-version hv/schema-version)
(def defaults hv/defaults)
(def merge-config hv/merge-config)
(def check-config hv/check-config)
(def validate-coordinator hv/validate-coordinator)
(def telemetry-summary htelemetry/telemetry-summary)
(def step stage/step)
(def prepare-episode stage/prepare-episode)
(def make-relational-level levels/make-relational-level)
(def identity-basin-map levels/identity-basin-map)

(defn invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-hierarchy} data))))

(defn- empty-clock []
  {:tick 0 :event-clock 0 :last-event-tick 0})

(defn- empty-active []
  {:top-level 0 :level 0 :basin nil :option nil :target nil})

(defn- empty-topdown []
  {:source-level nil :target-level nil :option nil :target-basin nil
   :V {} :portal {} :precision-raw 0.0 :precision-effective 0.0
   :attenuation {:total-drive 0.0 :floor-proximity 0.0 :urgency 0.0
                 :surprise 0.0 :gate 0.0}
   :updated-tick nil})

(defn- empty-shock []
  {:cusum-state 0.0 :shock-count 0 :last-shock-tick nil
   :detector {:cp 0.0 :cn 0.0 :n 0 :alarms [] :last-alarm nil}})

(defn- empty-coordinator-stats []
  {:spawns 0 :splits 0 :merges 0 :interrupts 0 :relabels 0
   :consolidations 0 :dormant-ticks {0 0} :events-processed 0
   :boundary-crossings 0})

(defn- resolve-actions [opts]
  (let [am (:action-model opts)
        aspace (:action-space opts)]
    (long (or (:actions opts) (:actions am)
              (when aspace (sm-rt/joint-action-count aspace)) 1))))

(defn- coordinator-map [cfg l0 interval part]
  {:schema-version schema-version :type :hierarchy-coordinator
   :config cfg :levels [l0] :clock (empty-clock) :events []
   :active (empty-active) :top-down (empty-topdown)
   :episode (levels/empty-episode) :goal-ids (goals/empty-registry (:goal-block-width cfg 64)
                                   (:goal-active-bits cfg 4))
   :goal-sdrs {} :shock (empty-shock)
   :consolidation {:next-due-tick interval :interval interval
                   :partitioner part :last-result nil
                   :last-consolidation nil}
   :spawn {:evidence-window [] :candidates [] :rejected []
           :pending-candidate nil :pending-count 0 :last-result nil}
   :stats (empty-coordinator-stats) :telemetry {}})

(defn make-coordinator
  "Create an opt-in hierarchy coordinator bound to the shared runtime
  grounding registry/outcome schema/action space."
  [opts]
  (let [cfg (merge-config (:config opts))
        _ (check-config cfg)
        schema (or (:outcome-schema opts)
                   (grounding/make-outcome-schema
                    (vec (or (:needs opts) [])) []))
        registry (or (:registry opts)
                     (grounding/make-state-registry
                      {:max-active (long (:max-basins cfg 8))}))
        l0 (levels/level0 {:outcome-schema schema :registry registry
                           :actions (resolve-actions opts)} cfg)
        interval (long (:consolidation-interval cfg 64))
        part (metastable/make-partitioner (levels/metastable-opts cfg))]
    (validate-coordinator
     (coordinator-map cfg l0 interval part))))

(defn- check-attach-capacity! [coord]
  (let [idx (count (:levels coord))
        max-levels (long (get-in coord [:config :max-levels] 4))]
    (when (> idx max-levels)
      (invalid! "max-levels exceeded"
                {:reason :max-levels :levels idx :max-levels max-levels}))))

(defn attach-partition
  "Explicitly attach a validated metastable partition as the next relational
  DecisionLevel (used by emergent consolidation and deterministic tests)."
  ([coord partition] (attach-partition coord partition {}))
  ([coord partition opts]
   (validate-coordinator coord)
   (check-attach-capacity! coord)
   (let [idx (count (:levels coord))
         lvl (levels/make-relational-level
              idx partition
              (merge {:config (:config coord)
                      :outcome-schema
                      (get-in coord [:levels 0 :outcome-schema])
                      :registry (get-in coord [:consolidation :registry])
                      :since (get-in coord [:clock :tick] 0)}
                     opts))]
     (validate-coordinator
      (-> coord
          (assoc :levels (conj (:levels coord) lvl))
          (update-in [:stats :dormant-ticks] assoc idx 0)
          (update-in [:stats :spawns] (fnil inc 0)))))))

(defn consolidate
  "Explicit slow-cadence consolidation trigger (optionally with step-data)."
  ([coord] (consolidation/consolidate-now coord {}))
  ([coord step-data] (consolidation/consolidate-now coord step-data)))

(defn snapshot
  "Validated EDN-safe snapshot of hierarchy coordinator state."
  [coord]
  (-> (validate-coordinator coord) pr-str edn/read-string))

(defn restore
  "Validate and return a restored hierarchy coordinator snapshot."
  [snap]
  (validate-coordinator snap))
