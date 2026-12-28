(ns holon.bench.hierarchical-inference-engine
  "Dynamic engine entry-point resolver for the benchmark runner. Benchmarks
  are an external consumer of the engine, so resolving engine entry points
  at runtime keeps the engine call graph independent of benchmark code."
  (:require [clojure.java.io :as io]))

(set! *unchecked-math* true)

(def ^:private symbol-table
  {:make-action-model 'holon.region.belief/make-action-model
   :add-candidate 'holon.agent.arbiter/add-candidate
   :make-arbiter 'holon.agent.arbiter/make-arbiter
   :make-attention 'holon.agent.attention/make-attention
   :make-credit 'holon.agent.credit/make-credit
   :make-space 'holon.agent.features/make-space
   :drive-block-descriptors 'holon.agent.goals/drive-block-descriptors
   :ensure-state 'holon.agent.grounding/ensure-state
   :make-outcome-schema 'holon.agent.grounding/make-outcome-schema
   :make-state-registry 'holon.agent.grounding/make-state-registry
   :encode-outcome 'holon.agent.grounding/encode-outcome
   :make-habitual 'holon.agent.habitual/make-habitual
   :pipeline-observe 'holon.sensory/pipeline-observe
   :make-pipeline 'holon.sensory/make-pipeline
   :observation->feature-blocks 'holon.sensory/observation->feature-blocks
   :observation->features 'holon.sensory/observation->features
   :visual-adapter 'holon.sensory.visual/adapter
   :feature-space-descriptor 'holon.sensorimotor/feature-space-descriptor
   :action-space 'holon.sensorimotor/action-space
   :encode-observation 'holon.sensorimotor/encode-observation
   :joint-action-count 'holon.sensorimotor/joint-action-count
   :decode-joint-action 'holon.sensorimotor/decode-joint-action
   :encode-action-sdr 'holon.sensorimotor/encode-action-sdr
   :make-sp 'holon.columns.spatial-pooler/make-sp
   :sequence-memory 'holon.columns.temporal-memory/sequence-memory
   :make-state 'holon.region.state/make-state
   :make-scope-runtime 'holon.scope.runtime/make-runtime
   :make-head 'holon.region.decision/make-head
   :effective-layout 'holon.agent.hierarchy-runtime/effective-layout
   :make-runtime 'holon.sensorimotor.runtime/make-runtime
   :step 'holon.sensorimotor.runtime/step
   :make-rng 'holon.rng/make-rng
   :next-double! 'holon.rng/next-double!
   :run-sweep 'holon.sweep/run-sweep
   :summarize-sweep 'holon.sweep/summarize-sweep
   :array-bytes 'holon.telemetry/array-bytes
   :summary-stats 'holon.telemetry/summary-stats
   :capacity-indicators 'holon.telemetry/capacity-indicators
   :spatial-pooler-snapshot 'holon.telemetry/spatial-pooler-snapshot
   :temporal-memory-snapshot 'holon.telemetry/temporal-memory-snapshot
   :attention-snapshot 'holon.telemetry/attention-snapshot
   :credit-snapshot 'holon.telemetry/credit-snapshot
   :arbiter-snapshot 'holon.telemetry/arbiter-snapshot
   :learning-diagnostics 'holon.telemetry/learning-diagnostics
   :paired-ci 'holon.bench.spatial-eval/paired-ci
   :canonical-edn 'holon.canonical/canonical-edn})

(def ^:private resolved
  (delay (into {} (for [[k sym] symbol-table]
                    [k (requiring-resolve sym)]))))

(defn call
  "Resolve and invoke engine entry point `k` with `args`."
  [k & args]
  (apply (get @resolved k) args))

(defn write-canonical! [path value]
  (io/make-parents path)
  (spit path (str (call :canonical-edn value) "\n")))
