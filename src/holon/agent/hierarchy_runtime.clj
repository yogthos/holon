(ns holon.agent.hierarchy-runtime
  "Runtime integration helpers for the hierarchy stage and unified
  hierarchical active-inference engine: config block creation, inference
  state wiring, decision/attention/telemetry adapters and hierarchy
  step-data projection."
  (:require [clojure.string :as str]
            [holon.agent.efe-extensions :as ext]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchical-inference :as hinf]
            [holon.agent.hierarchical-inference-model :as hmodel]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-telemetry :as htelemetry]
            [holon.agent.hierarchy-validation :as hv]
            [holon.agent.metastable :as metastable]
            [holon.agent.spacetime :as spacetime]
            [holon.agent.working-context :as working-context]
            [holon.sensorimotor :as sm]))

(set! *unchecked-math* true)

(defn enabled-block [opts ecfg]
  (let [h (or (:hierarchy opts) (:hierarchy ecfg))]
    (hv/hierarchy-block h)))

(defn make-coordinator
  [{:keys [opts ecfg grounding regions beliefs aspace needs]}]
  (when-let [hcfg (enabled-block opts ecfg)]
    (let [am (or (:action-model regions)
                 (get-in beliefs [:action-model]))]
      (h/make-coordinator
       {:config hcfg
        :outcome-schema (get-in grounding [:outcome-schema])
        :registry (:registry grounding)
        :actions (:actions am)
        :action-model am
        :action-space aspace
        :needs needs}))))

(defn anti-dwell-opts
  "Anti-dwell/settle options from hierarchy/router config and current drive."
  [config ctx]
  (let [drive (or (:anti-dwell-drive config)
                  (:total-drive ctx)
                  (get-in ctx [:drive-features :total-drive])
                  0.0)]
    (ext/anti-dwell-config-opts config drive)))

(defn- outcome-schema-of [state ctx]
  (or (get-in ctx [:grounding :outcome-schema])
      (get-in state [:levels 0 :outcome-schema])))

(defn prefs-for
  "Resolve log-preferences for hierarchy planning from config preferences or
  grounded needs; supports both flat vectors and factored modality maps."
  [state ctx]
  (let [cfg (:config ctx)
        gcfg (:grounding cfg)
        schema (outcome-schema-of state ctx)
        needs (or (:needs cfg) (:needs-config cfg))
        nv (:next-need-values ctx)]
    (cond
      (:preferences-fn cfg) ((:preferences-fn cfg) ctx)
      (:preferences cfg) (:preferences cfg)
      (and needs schema (seq nv))
      (let [opts (assoc (select-keys gcfg
                                     [:event-utilities :event-preferences
                                      :sojourn-cost-weight])
                        :outcome-sizes (get-in ctx [:grounding :outcome-sizes])
                        :beta (double (:beta gcfg 1.0)))
            p (grounding/preferences-from-needs
               schema (vec needs) nv opts)]
        (grounding/log-preferences p))
      :else nil)))

(defn- live-id
  "The name of the state that holds the evidence for id now."
  [ctx id]
  (if-let [registry (get-in ctx [:grounding :registry])]
    (grounding/canonical-id registry id)
    id))

(defn- prev-external-id* [ctx]
  (let [runtime (:runtime ctx)
        eo (:env-observation ctx)
        state-fn (get-in ctx [:config :grounding :state-fn])]
    (or (:prev-state-id ctx)
        (get-in (:env-result ctx) [:prev-state-id])
        (get-in (:env-result ctx) [:transition :state-id])
        (when state-fn (state-fn ctx))
        (get-in (:env-result ctx) [:transition :state])
        (:state-id eo) (:decision-state eo)
        (:scope-fine-id ctx)
        (:current-id (:grounding runtime)))))

(defn- prev-external-id [ctx] (live-id ctx (prev-external-id* ctx)))

(defn- next-external-id* [ctx]
  (let [grounding' (:grounding ctx)
        next-fn (get-in ctx [:config :grounding :next-state-fn])]
    (or (:next-state-id ctx)
        (get-in (:env-result ctx) [:next-state-id])
        (get-in (:env-result ctx) [:transition :next-state-id])
        (when next-fn (next-fn ctx))
        (get-in (:env-result ctx) [:transition :next-state])
        ;; nobody saw where a time limit left the agent
        (when-not (:truncated? ctx)
          (or (:current-id grounding')
              (get-in grounding' [:last-grounded :next-state-id])
              (get-in grounding' [:last-grounded :state-id])
              (prev-external-id* ctx))))))

(defn- next-external-id [ctx] (live-id ctx (next-external-id* ctx)))

(defn- step-deltas [ctx]
  (or (:need-deltas (:env-result ctx))
      (:need-deltas ctx)
      {}))

(defn- region-shock-now? [ctx]
  (let [now (:channel-calibration (:regions ctx) {})
        prev (get-in ctx [:runtime :regions :channel-calibration] {})]
    (boolean (some (fn [[k cal]]
                     (and (= :shock (:regime cal))
                          (not= cal (get prev k))))
                   now))))

(defn step-signals
  "What was out of the ordinary in the step of `ctx`: whether there was a shock,
  and the residuals, each from the result of the action, else from what the
  agent made of the step, else from the look. The shock of a region belongs to
  the step in which it learned of it, so `ctx` has to be from after that."
  [ctx]
  (let [{result :env-result look :env-observation} ctx]
    (into {:shock? (boolean (or (some #(or (true? (:shock? %)) (true? (:shock %)))
                                      [result look])
                                (region-shock-now? ctx)))}
          (for [k [:shock-residual :drive-residual :critic-residual :td-residual]]
            [k (some k [result ctx look])]))))

(defn shock-step
  "The step whose shock is to be handled now, or nil: `step` itself, or the one before if
  it only shows now. `handled` is the last one that was. What the inference and the
  coordinator tell of a step may come a step late, so each shock could be told twice."
  [{:keys [open-step? hierarchy] :as ctx} step handled]
  (let [sources (set (get-in ctx [:inference :last-metrics :shock-sources]))
        told (get-in ctx [:runtime :inference :pending-signals])
        before (dec (long step))
        ;; a residual or a damage that was told of the last step is seen in this one
        late-alarm? (some? (:shock-residual told))
        late-damage? (pos? (double (:damage told 0.0)))
        counted (fn [h] (long (get-in h [:shock :shock-count] 0)))
        ;; while steps stay open the coordinator is told of the one before
        closes-handled? (and (get-in ctx [:runtime :grounding-pending]) (= before handled))
        coordinator? (< (+ (counted (get-in ctx [:runtime :hierarchy])) (if closes-handled? 1 0))
                        (counted hierarchy))]
    (cond
      (or (:shock? (step-signals ctx))
          (and (sources :cusum) (not late-alarm?))
          (and (sources :damage) (not late-damage?))
          (and coordinator? (not open-step?)))
      step
      (and (or (sources :cusum) (sources :damage) coordinator?) (not= before handled))
      before)))

(defn- fresh-observation-id [ctx]
  (or (hmodel/observation-state-id ctx)
      (prev-external-id ctx)))

(defn prepare-episode
  "Prepare a freshly reset hierarchy coordinator for step 0 of a new episode
  before the runtime decision so the first decision sees a top-down prior."
  [state ctx]
  (when state
    (let [fresh (fresh-observation-id ctx)]
      (if (and (get-in state [:episode :just-reset?]) (some? fresh))
        (h/prepare-episode
         state
         {:prev-state-id fresh :next-state-id fresh
          :tick (inc (long (get-in state [:clock :tick] 0)))
          :drive-features (:drive-features ctx)
          :uncertainty
          (double (or (get-in ctx [:env-observation :uncertainty]) 0.0))
          :preferences (prefs-for state
                                  (assoc ctx :next-need-values
                                         (:need-values ctx)))
          :grounding (:grounding ctx)
          :action-model (hmodel/action-model-of ctx)
          :outcome-schema (outcome-schema-of state ctx)})
        state))))

(defn- inference-free-energy [ctx]
  (when (get-in ctx [:config :hierarchical-inference
                     :ablate :free-energy-growth?] true)
    (let [f (get-in ctx [:inference :last-metrics :tree-free-energy])]
      (when (number? f) f))))

(defn- inferred
  "What the agent believes at each level the inference knows, and the partitions
  whose basins that is about. The hierarchy may have found others since."
  [{inf :inference}]
  (when inf
    {:inferred-beliefs (hmodel/beliefs inf)
     :inferred-partitions (:partitions inf)}))

(defn- step-preference-providers [state ctx]
  (let [cfg (:config ctx)
        direct (:efe-preferences-fn cfg)
        premap (:modality-preferences-fns cfg)
        pref-fn (:preferences-fn cfg)]
    (cond-> {}
      (fn? direct) (assoc :preferences-fn direct)
      (and (nil? direct) (fn? pref-fn))
      (assoc :preferences-fn (fn [ectx] (prefs-for state (merge ctx ectx))))
      (map? premap) (assoc :modality-preferences-fns premap))))

(defn- step-base-data [state ctx]
  (merge
   {:prev-state-id (prev-external-id ctx)
    :next-state-id (next-external-id ctx)
    :reward (double (:reward ctx 0.0))
    :need-deltas (step-deltas ctx)
    :events (:events (:env-result ctx))
    :action (:action ctx)
    :drive-features (:drive-features ctx)
    :uncertainty
    (double (or (get-in ctx [:env-observation :uncertainty]) 0.0))
    :damage (double (or (:damage (:env-result ctx)) 0.0))
    :terminal? (boolean (:terminal? ctx))
    :preferences (prefs-for state ctx)
    :grounding (:grounding ctx)
    :beliefs (:beliefs ctx)
    :action-model (hmodel/action-model-of ctx)
    :learn? (get-in ctx [:config :learn?] true)
    ;; a frozen agent recalls but does not add to its memory
    :episodic-store (when (get-in ctx [:config :learn?] true)
                      (get-in ctx [:config :episodic-store]))
    :named-by (long (or (:named-by ctx) 0))
    ;; the coordinator has a clock of its own
    :tick-offset (- (long (or (:memory-tick ctx) 0))
                    (inc (long (get-in state [:clock :tick] 0))))
    ;; memories are compared with what is sensed, not with its pooled code
    :active-columns (or (get-in ctx [:sensed :active-columns])
                        (:features ctx) (:spatial-columns ctx))
    :interoceptive-bits (:interoceptive-bits ctx)
    :spacetime-frame (:spacetime-frame ctx)
    :outcome-schema (outcome-schema-of state ctx)}
   (step-preference-providers state ctx)))

(defn step-coordinator [state ctx]
  (let [fe (inference-free-energy ctx)
        sd (merge (step-base-data state ctx)
                  (inferred ctx)
                  (step-signals ctx)
                  (when (some? fe) {:tree-free-energy fe}))]
    (h/step state sd)))

(defn collab [collab0 opts ecfg]
  (if (enabled-block opts ecfg)
    (assoc collab0
           :hierarchy (fn [state ctx] (step-coordinator state ctx)))
    collab0))

(defn- result-state [x]
  (cond
    (map? x) x
    (and (sequential? x) (= 2 (count x))) (first x)
    :else (throw (ex-info "hierarchy collaborator returned invalid state"
                          {:error :invalid-runtime :result x}))))

(defn restore-learned
  "The hierarchy after a step, with what it learned put back as it was."
  [after before]
  (if (or (nil? after) (not= (count (:levels after)) (count (:levels before))))
    before
    (-> after
        (assoc :spawn (:spawn before))
        (assoc :levels
               (mapv (fn [level level0]
                       (merge level
                              (select-keys level0 [:registry :basin-map :semimarkov
                                                   :options :consolidation])))
                     (:levels after) (:levels before))))))

(defn run-stage [runtime ctx collab]
  (when-let [state (:hierarchy runtime)]
    (let [h-fn (:hierarchy collab)]
      (when-not (fn? h-fn)
        (throw (ex-info "runtime collaborator missing or not a function"
                        {:error :invalid-runtime :collaborator :hierarchy})))
      (result-state
       (h-fn (cond-> state
               (get-in state [:consolidation :partitioner])
               (update-in [:consolidation :partitioner]
                          metastable/rename-micros (partial live-id ctx)))
             ctx)))))

(defn goal-block-id [level]
  (keyword "goal" (str "level-" (long level))))

(defn goal-block-descriptors [hcfg]
  (let [cfg (hv/check-config (hv/merge-config hcfg))
        width (long (:goal-block-width cfg 64))]
    (vec (for [l (range 0 (inc (long (:max-levels cfg 4))))]
           {:id (goal-block-id l) :kind :bits :width width
            :modality :goal}))))

(defn- descriptor-block-list [descriptor]
  (vec (for [b (sort-by :offset (vals (:blocks descriptor)))]
         {:id (:id b) :kind (or (:kind b) :bits) :width (:width b)
          :modality (or (:modality b) :unspecified)})))

(defn augment-descriptor [descriptor hcfg]
  (if (nil? hcfg)
    descriptor
    (let [existing (set (keys (:blocks descriptor)))
          extra (remove #(contains? existing (:id %))
                        (goal-block-descriptors hcfg))]
      (if (empty? extra)
        descriptor
        (sm/feature-space-descriptor
         (vec (concat (descriptor-block-list descriptor) extra)))))))

(defn- space-end-offset [space]
  (long (or (:offset space)
            (reduce max 0
                    (map #(+ (long (:offset % 0)) (long (:width % 0)))
                         (vals (:blocks space {})))))))

(defn- append-space-blocks [blocks off extra]
  (loop [bs blocks o (long off) xs (seq extra)]
    (if-let [b (first xs)]
      (recur (assoc bs (:id b) (assoc b :offset o))
             (+ o (long (:width b))) (next xs))
      [bs o])))

(defn augment-space [space hcfg]
  (if (or (nil? space) (nil? hcfg))
    space
    (let [existing (:blocks space)
          extra (remove #(contains? existing (:id %))
                        (goal-block-descriptors hcfg))]
      (if (empty? extra)
        space
        (let [[blocks' off'] (append-space-blocks existing
                                                   (space-end-offset space)
                                                   extra)]
          (assoc space :blocks blocks' :offset off' :n off'))))))

(defn effective-layout [opts descriptor space]
  (if-let [hcfg (enabled-block opts (:config opts))]
    (let [cfg (hv/check-config (hv/merge-config hcfg))]
      {:descriptor (augment-descriptor descriptor cfg)
       :space (augment-space space cfg)})
    {:descriptor descriptor :space space}))

(defn widen-habitual [habitual descriptor]
  (if (and habitual descriptor
           (> (long (:n descriptor 0)) (long (:n-inputs habitual 0))))
    (assoc habitual :n-inputs (long (:n descriptor)))
    habitual))

(defn widen-arbiter [arbiter descriptor]
  (cond-> arbiter
    (and arbiter descriptor
         (> (long (:n descriptor 0)) (long (:feature-width arbiter 0))))
    (assoc :feature-width (long (:n descriptor)))))

(defn- goal-level [bid]
  (let [nm (name bid)]
    (when (str/starts-with? nm "level-")
      (parse-long (subs nm 6)))))

(defn goal-block-bits [hierarchy bid width]
  (let [lvl (goal-level bid)
        bits (if (some? lvl)
               (get (:goal-sdrs hierarchy) lvl [])
               [])
        w (long width)]
    (vec (filter #(and (>= (long %) 0) (< (long %) w))
                 (map long bits)))))

(defn active-option-info [hierarchy]
  (let [levels (:levels hierarchy [])
        idx (long (or (:top-level (:active hierarchy)) 0))
        level (get levels idx)
        option (get-in level [:current :option])]
    (when option
      {:level idx :option option
       :target (get-in level [:current :target])
       :basin (get-in level [:current :basin])
       :margin (double (get-in level [:confidence :efe-margin] 0.0))
       :confidence (double (get-in level [:confidence :efe-confidence] 0.0))
       :visits (long (get-in level [:confidence :visits] 0))})))

(defn agenda-concern [{:keys [drive-features runtime]}]
  (when-let [hierarchy (:hierarchy runtime)]
    (when-let [{:keys [level option target margin confidence]}
               (active-option-info hierarchy)]
      (let [residual (double (or (:total-drive drive-features) 0.0))]
        {:id :hierarchy/goal :kind :hierarchy
         :level level :option option :target target
         :goal-block (goal-block-id level)
         :drive (max 0.0 confidence)
         :magnitude (max 0.0 margin residual)
         :confidence confidence :margin margin :residual residual
         :surprise 0.0 :curiosity 0.0 :cost 0.0}))))

(defn- agenda-candidate-wrapper [base]
  (fn [args]
    (let [user (when base (base args))
          hc (agenda-concern args)]
      (cond-> (or user {})
        hc (assoc (:id hc) hc)))))

(defn augment-config [cfg]
  (if (enabled-block cfg (:config cfg))
    (assoc cfg :agenda-candidates-fn
           (agenda-candidate-wrapper (:agenda-candidates-fn cfg)))
    cfg))

(defn- apical-bits [hierarchy apical-size ctx]
  (let [w (max 0 (long apical-size))]
    (if (pos? w)
      (let [reg (:goal-ids hierarchy {})
            goal-bits (mapcat (fn [[lvl bits]]
                                (goals/level-apical-bits reg lvl bits w))
                              (:goal-sdrs hierarchy {}))
            layout (or (:spatial-layout ctx)
                       (get-in ctx [:runtime :spatial-layout]))
            state-id (hmodel/observation-state-id ctx)
            level (get-in hierarchy [:active :top-level] 0)
            max-levels (get-in hierarchy [:config :max-levels] 0)
            where-bits (when (and layout state-id)
                         (spacetime/where-apical-bits
                          {:level level :layout layout :state-id state-id
                           :registry reg :max-levels max-levels :apical-size w}))
            recall-bits (get-in ctx [:working-context :recall-bits])
            recall-bits (when (seq recall-bits)
                          (goals/recall-apical-bits reg max-levels recall-bits w))]
        (vec (sort (distinct (concat goal-bits where-bits recall-bits)))))
      [])))

(defn efference-apical-input [tm-state ctx]
  (long-array
   (if-let [hierarchy (:hierarchy ctx)]
     (apical-bits hierarchy
                  (get-in tm-state [:params :apical-input-size] 0) ctx)
     [])))

(defn- habitual-summary [state]
  (let [dec (:decision state)
        sel (:selection dec)
        prop (or (:habitual-proposal dec) (:habitual dec))
        confidence (double (or (get-in sel [:weights :habitual]) 0.0))]
    {:habitual-step (long (get-in state [:habitual :step] 0))
     :habitual-confidence confidence
     :habitual-proposal (when (map? prop)
                          (select-keys prop [:action :greedy-action :scores]))
     :habitual-weight confidence
     :planning-uncertainty (:planning-uncertainty sel)
     :planning-mode (:planning-mode sel)}))

(defn attach-telemetry [tel state]
  (if-let [h (:hierarchy state)]
    (let [habit (habitual-summary state)
          htel (merge (htelemetry/telemetry-summary h) habit
                      {:habitual {:confidence (:habitual-confidence habit)
                                  :proposal (:habitual-proposal habit)
                                  :step (:habitual-step habit)
                                  :weight (:habitual-weight habit)
                                  :planning-uncertainty
                                  (:planning-uncertainty habit)
                                  :planning-mode (:planning-mode habit)}})]
      (-> tel
          (assoc :hierarchy htel)
          (assoc :habitual-confidence (:habitual-confidence habit)
                 :habitual-proposal (:habitual-proposal habit))))
    tel))

(def observation-state-id hmodel/observation-state-id)

(defn make-inference-state
  [{:keys [config space grounding regions beliefs hierarchy descriptor]}]
  (hinf/make-state
   {:runtime-config config
    :action-model (or (:action-model regions)
                      (get-in beliefs [:action-model]))
    :width (:n space) :registry (:registry grounding)
    :hierarchy hierarchy :descriptor descriptor :space space}))

(defn- infer
  "[result passes] of the inference step for `ctx`. If what was recalled made
  the last prediction worse, the present is inferred once more without it, from
  the same beliefs, and what explains it better is kept. Nothing remains of the
  other, so what is sensed counts only once. Both learn the same, what is
  decided by differs."
  [inf ctx]
  (let [res (hinf/step inf ctx)
        {:keys [rerun? overlays]} (:working-context ctx)]
    (if (and rerun? (seq overlays))
      (let [without (hinf/step inf (working-context/without-recall ctx))
            energy (comp double :free-energy)]
        [(if (< (energy res) (energy without)) res without) 2])
      [res 1])))

(defn attach-inference
  "Run the hierarchical-inference observation update before the decision and
  attach the updated state/decision overrides to ctx. `:rerun?` of the working
  context asks for a second pass without what was recalled. It holds for this
  step only, and `:passes` then tells how many were made."
  [ctx runtime]
  (let [inf (:inference runtime)
        [res passes] (if inf (infer inf ctx) [nil 0])
        inf' (or (:state res) inf)
        action-model (:action-model inf')]
    (cond-> (assoc ctx :inference inf')
      res (assoc :inference-decision (:decision res)
                 :unaided-inference-decision (:unaided res))
      action-model (assoc-in [:beliefs :action-model] action-model)
      action-model (assoc-in [:regions :action-model] action-model)
      (:alias-proposal inf') (assoc :alias-proposal (:alias-proposal inf'))
      (get-in ctx [:working-context :rerun?])
      (update :working-context assoc :rerun? false :passes passes))))

(defn unaided
  "`ctx` of `attach-inference` as if nothing had been recalled in this step."
  [ctx]
  (let [ctx (working-context/without-recall ctx)]
    (cond-> ctx
      (:inference-decision ctx)
      (assoc :inference-decision (:unaided-inference-decision ctx)))))

(defn finalize-inference [inf env-result ended?]
  (when inf
    (hinf/post-step inf env-result ended?)))

(defn- sample-combine-mode? [combine-cfg]
  (or (= :sample (:selection-mode combine-cfg))
      (= :sample (:action-selection-mode combine-cfg))
      (true? (:sample-action? combine-cfg))))

(defn decision-combine-config [config ctx]
  (let [combine-cfg (hinf/combine-config config (:inference ctx))]
    (if (sample-combine-mode? combine-cfg)
      (assoc combine-cfg :rng-state
             (long (or (get-in ctx [:decision :action-rng-state])
                       (:rng-state combine-cfg) (:seed combine-cfg)
                       (:seed config) 42)))
      combine-cfg)))

(defn decision-efe-opts [config ctx base-opts]
  (let [d (:inference-decision ctx)
        sp (:state-prior d)
        ad (anti-dwell-opts config ctx)]
    (cond-> (merge base-opts ad)
      (seq sp)
      (assoc :state-prior sp
             :state-prior-precision
             (double (or (:state-prior-precision d) 0.0)))
      (seq (:costs d))
      (assoc :root-costs (:costs d))
      (seq (:action-durations d))
      (assoc :root-action-durations (:action-durations d))
      (seq (:intrinsic-bonus d))
      (assoc :intrinsic-bonus (:intrinsic-bonus d)))))

(defn learning-gain [config ctx]
  (let [enabled? (if (contains? config :inference-gain?)
                   (boolean (:inference-gain? config))
                   true)]
    (if enabled?
      (hinf/gain-factor (:inference ctx))
      1.0)))

(defn telemetry-extras
  "Inference telemetry block and top-level policy complexity."
  [state]
  (let [sel (get-in state [:decision :selection])
        inf (:inference state)
        base (cond-> {}
               (and inf (:policy-complexity sel))
               (assoc :policy-complexity (double (:policy-complexity sel))))]
    (if inf
      (assoc base :inference
             (hinf/telemetry-summary inf (:policy-complexity sel)))
      base)))
