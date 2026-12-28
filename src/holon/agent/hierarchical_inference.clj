(ns holon.agent.hierarchical-inference
  "Runtime integration for the unified hierarchical active-inference engine.

  Owns the :inference runtime state block orchestration: per-step observation
  updates (a sparse emission model over the shared feature space plus tree-BP
  learning over grounded states/hierarchy basins), bounded sparse caps,
  control-channel decision overrides and inference telemetry. This is the
  single runtime inference path."
  (:require [holon.agent.hierarchical-inference-control :as hcontrol]
            [holon.agent.hierarchical-inference-model :as hmodel]
            [holon.agent.inference :as inf]
            [holon.agent.inference-learning :as learn]
            [holon.agent.state-discovery :as state-discovery]
            [holon.agent.working-context :as wc]))

(set! *unchecked-math* true)

(def schema-version hmodel/schema-version)
(def defaults hmodel/defaults)
(def normalize-config hmodel/normalize-config)
(def make-state hmodel/make-state)
(def validate-state hmodel/validate-state)
(def combine-config hcontrol/combine-config)
(def attention-maps hcontrol/attention-maps)
(def gain-factor hcontrol/gain-factor)

(defn- active-level-pi [active model]
  (if active
    (double (or (get (vec (:precisions model)) (dec (long (:level active))))
                1.0))
    1.0))

(defn- signal-value [inf ctx k]
  (or (get (:pending-signals inf) k)
      (get ctx k)
      (get (:env-observation ctx) k)))

(defn- base-step-data [inf ctx]
  (let [cur (hmodel/observation-state-id ctx)
        prev (:last-observed-state inf)
        unc (double (or (get-in ctx [:env-observation :uncertainty])
                        (:uncertainty ctx) 0.0))]
    {:state-changed? (and (some? prev) (not= prev cur))
     :prev-state prev :state cur
     :shock? (boolean (signal-value inf ctx :shock?))
     :damage (double (or (signal-value inf ctx :damage) 0.0))
     :regions (:regions ctx) :hierarchy (:hierarchy ctx)
     :drive-features (:drive-features ctx)
     :uncertainty unc
     :surprise (double (or (signal-value inf ctx :surprise) unc))
     :floor-proximity (:floor-proximity ctx)}))

(defn- step-data [inf ctx active {:keys [log-psi pi-base]}]
  (let [base (assoc (base-step-data inf ctx)
                    :log-psi log-psi
                    :drive-residual (signal-value inf ctx :drive-residual)
                    :critic-residual (signal-value inf ctx :critic-residual)
                    :td-residual (signal-value inf ctx :td-residual)
                    :option-kind (when active (:kind active))
                    :pi (double pi-base)
                    :u-plan (max 0.0 (min 1.0
                                           (double (or (:planning-uncertainty active)
                                                       0.0))))
                    :config (merge (or (:config (:hierarchy ctx))
                                       (:hierarchy (:config ctx)) {})
                                   (get-in inf [:config :control])))
        sr (signal-value inf ctx :shock-residual)]
    (cond-> base
      (some? sr) (assoc :shock-residual sr))))

(defn- caps-post [{:keys [learner result log-psi metrics cfg]}]
  (let [model (:model learner)
        capped (hmodel/cap-model model cfg)]
    (if (= capped model)
      [learner result metrics]
      (let [result2 (inf/tree-bp capped log-psi)]
        [(-> learner (assoc :model capped :last-result result2))
         result2 (assoc metrics :tree-free-energy (:free-energy result2)
                        :precision (:precisions capped))]))))

(defn- run-learner [synced ctx log-psi active]
  (let [model (get-in synced [:learner :model])
        data (step-data synced ctx active
                        {:log-psi log-psi :pi-base (active-level-pi active model)})
        {:keys [learner result metrics]} (learn/observe-step (:learner synced) data)]
    (caps-post {:learner learner :result result :log-psi log-psi
                :metrics metrics :cfg (:config synced)})))

(defn- final-metrics [metrics model result novelty]
  (assoc metrics :tree-free-energy (:free-energy result)
         :precision (:precisions model) :novelty-mass (double novelty)))

(defn- apply-bp-ablation [learner result log-psi cfg]
  (if (get-in cfg [:ablate :tree-bp?] true)
    [learner result]
    (let [approx (assoc result :marginals
                        (hmodel/top-down-marginals (:model learner) log-psi))]
      [(assoc learner :last-result approx) approx])))

(defn- assemble-state
  [{:keys [synced learner emission metrics decision ctx]}]
  (assoc synced
         :learner learner :emission emission
         :timestep (inc (long (:timestep synced 0)))
         :last-observed-state (hmodel/observation-state-id ctx)
         :pending-signals nil :last-metrics metrics
         :last-decision decision))

(declare discover-alias)

(defn- complete-step
  [{:keys [synced cfg bits active learner1 result believed metrics0 ctx]}]
  (let [nov (hmodel/novelty-mass synced cfg bits)
        metrics (final-metrics metrics0 (:model learner1) result nov)
        emission (hmodel/update-emission synced cfg bits result)
        decide (fn [ctx result]
                 (hcontrol/build-decision
                  {:ctx ctx :inf synced :active active :metrics metrics
                   :state-belief (mapv double (first (:marginals result)))}))
        decision (decide ctx believed)
        unaided (if (identical? result believed)
                  decision
                  (decide (wc/without-recall ctx) result))
        state0 (assemble-state {:synced synced :learner learner1
                                :emission emission :metrics metrics
                                :decision decision :ctx ctx})
        attn (hcontrol/attention-maps state0 ctx)
        state (discover-alias (assoc state0 :last-attention attn) ctx)]
    {:state state :decision decision :unaided unaided :metrics metrics :attention attn
     :free-energy (:free-energy believed)}))

(defn- discover-alias [inf-state ctx]
  (let [packet (:observation-packet ctx)
        parent-id (hmodel/observation-state-id ctx)
        discovery (or (:state-discovery inf-state) (state-discovery/make-state))
        ;; a proposal concerns only the observation that raised it
        inf-state (dissoc inf-state :alias-proposal)]
    (if (and parent-id (seq (:context-bits packet))
             (number? (:burst-rate packet)))
      (let [{discovery-state :state proposal :proposal}
            (state-discovery/consider-alias
             discovery {:parent-id parent-id
                        :context-bits (:context-bits packet)
                        :burst-rate (:burst-rate packet)})]
        (cond-> (assoc inf-state :state-discovery discovery-state)
          proposal (assoc :alias-proposal proposal)))
      inf-state)))

(defn- with-recall
  "The result of the inference if what was recalled counts as well. `learner` has
  learned from what was sensed."
  [synced learner ctx bits]
  (let [cfg (:config synced)
        log-psi (hmodel/build-log-psi synced cfg ctx bits)]
    (second (apply-bp-ablation learner (inf/tree-bp (:model learner) log-psi) log-psi cfg))))

(defn step
  "Run one hierarchical-inference observation/update step before the runtime
  decision. Returns {:state updated-state :decision control-overrides
  :unaided those if nothing had been recalled
  :metrics step-metrics :free-energy that of the belief of the decision}. The
  models learn from what was sensed, and the next step follows upon that. What
  was recalled counts for the decision only."
  [inf ctx]
  (let [synced (hmodel/sync-state inf ctx)
        cfg (:config synced)
        bits (or (get-in ctx [:observation-packet :emission-bits])
                 (hmodel/observe-bits synced ctx))
        log-psi (hmodel/build-log-psi synced cfg (wc/without-recall ctx) bits)
        active (hcontrol/active-option (:hierarchy ctx))
        [learner1a result1 metrics0] (run-learner synced ctx log-psi active)
        [learner1 result] (apply-bp-ablation learner1a result1 log-psi cfg)
        believed (if (seq (wc/trusted-overlays (:working-context ctx)))
                   (with-recall synced learner1 ctx bits)
                   result)]
    (complete-step {:synced synced :cfg cfg :bits bits :active active
                    :learner1 learner1 :result result :believed believed
                    :metrics0 metrics0 :ctx ctx})))

(defn post-step
  "Record environment shock/damage signals from the completed transition for
  the next inference step. When the episode has ended nothing follows upon it:
  what was signalled, observed and believed last is forgotten."
  [inf env-result ended?]
  (cond
    (nil? inf) nil
    ended? (-> (assoc inf :pending-signals nil :last-observed-state nil)
               (assoc-in [:learner :last-result] nil))
    :else
    (assoc inf :pending-signals
           {:shock? (boolean (or (:shock? env-result) (:shock env-result)))
            :shock-residual (:shock-residual env-result)
            :damage (double (or (:damage env-result) 0.0))
            :drive-residual (:drive-residual env-result)
            :critic-residual (:critic-residual env-result)
            :td-residual (:td-residual env-result)})))

(defn- telemetry-core [m model]
  (let [pis (vec (or (:precision m) (:precisions model) []))]
    {:free-energy (double (or (:tree-free-energy m) 0.0))
     :tree-free-energy (double (or (:tree-free-energy m) 0.0))
     :precisions pis :per-level-precision pis
     :novelty-mass (double (or (:novelty-mass m) 0.0))
     :outer-sweeps (long (or (:outer-sweeps m) 0))
     :converged? (boolean (:converged? m))
     :stalled? (boolean (:stalled? m))
     :gradient-norm (double (or (:gradient-norm m) 0.0))
     :shock? (boolean (:shock? m))
     :shock-sources (vec (:shock-sources m))
     :pi-control (double (or (:pi-control m) 0.0))
     :g-safe (double (or (:g-safe m) 0.0))}))

(defn- telemetry-size [inf decision]
  (let [model (get-in inf [:learner :model])
        counts (or (:coupling-counts model) [])
        em-counts (get-in inf [:emission :states] {})]
    {:coupling-entries (reduce + 0 (map count counts))
     :emission-bits (reduce + 0 (for [[_ node] em-counts]
                                  (count (:counts node))))
     :active-level (get-in decision [:active-option :level])
     :goal-support (count (:goal-potential decision {}))
     :state-belief (vec (or (:state-belief decision) []))}))

(defn telemetry-summary
  "Compact inference telemetry derived from the :inference state block."
  ([inf] (telemetry-summary inf nil))
  ([inf policy-complexity]
   (let [m (or (:last-metrics inf) {})
         model (get-in inf [:learner :model])
         d (:last-decision inf)
         att (:last-attention inf)
         base (merge (telemetry-core m model) (telemetry-size inf d)
                     {:attention-precision (:precision att {})
                      :attention-surprise (:surprise att {})})]
     (cond-> base
       (some? policy-complexity)
       (assoc :policy-complexity (double policy-complexity))))))
