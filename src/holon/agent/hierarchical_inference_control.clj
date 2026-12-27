(ns holon.agent.hierarchical-inference-control
  "Separated control channel for runtime hierarchical inference: parent option
  lookup, perceptual prior G_l from learned coupling counts, subgoal seed V0,
  bounded Bellman-max diffusion over action-model transition rows, Pi_ctrl
  state-prior projection, inference-derived attention/learning gain and the
  unified log-linear policy combine config."
  (:require [holon.agent.grounding :as grounding]
            [holon.agent.hierarchical-inference-model :as hmodel]
            [holon.agent.hierarchical-inference-observation :as hobs]
            [holon.agent.inference-control :as ctrl]
            [holon.agent.semimarkov :as sm]
            [holon.agent.working-context :as wc]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(defn- level-option-info [idx levels]
  (let [lvl (nth levels idx)
        cur (:current lvl)
        confidence (:confidence lvl)
        opt (get-in lvl [:semimarkov :options (:option cur)])
        kind (or (:kind opt) (:kind cur))
        target (or (:target opt) (:target cur) (:basin cur))]
    (when (and (:basin cur) (#{:stay :reach} kind)
               (or (= kind :stay) (some? target))
               (pos? (long (:alternatives confidence 0))))
      {:level idx :level-map lvl :basin (:basin cur) :kind kind
       :target target
       :planning-uncertainty (double (:planning-uncertainty confidence))})))

(defn active-option
  "The option of the highest level that gives a goal, if there is one. Only the
  best of several is a goal: one that was compared with nothing may be as bad as
  any, so the level has nothing to say of where to go."
  [hierarchy]
  (when hierarchy
    (let [levels (:levels hierarchy [])
          top (long (or (get-in hierarchy [:active :top-level]) 0))
          lower (sort > (range 1 (count levels)))
          idxs (distinct (if (and (pos? top) (< top (count levels)))
                           (cons top lower) lower))]
      (some #(level-option-info % levels) idxs))))

(defn- shuffle-G [G]
  (let [ks (vec (sort-by canon/canonical-key (keys G)))
        vals (mapv #(get G %) ks)]
    (if (> (count ks) 1)
      (zipmap ks (concat (rest vals) [(first vals)]))
      G)))

(defn- count-entry [{:keys [counts pidx pm]} ci cid]
  (let [pid (get pm cid)
        pi (get pidx pid)]
    (when (and (some? pid) (some? pi))
      (let [v (double (get counts [pi ci] 0.0))]
        (when (pos? v) [cid v])))))

(defn- perceptual-counts [inf model l]
  (let [child-ids (nth (:level-ids inf) l)
        parent-ids (nth (:level-ids inf) (inc l))
        ctx {:counts (get-in model [:coupling-counts l] {})
             :pm (hmodel/edge-parent-map (:partitions inf) l child-ids)
             :pidx (hmodel/index-map parent-ids)}]
    (into {} (keep-indexed #(count-entry ctx %1 %2) child-ids))))

(defn- pooled-portal-probs
  "Where the way out to the target is, if anything was recalled of that. An
  agent that never went there itself has only this to go by, as far as it
  trusts it."
  [ctx active]
  (let [source (:basin active)
        target (:target active)
        model (get-in active [:level-map :semimarkov])
        context (:working-context ctx)
        episodic (get-in (wc/trusted-overlays context) [:portals [source target]])]
    (when episodic
      (let [trust (wc/trust context)
            {:keys [probs total]} (sm/portal-distribution model source target)
            pooled (wc/hydrate-distribution
                    {:param-probs probs :ep-probs episodic :n-hot total
                     :weight-scale trust})]
        (if (seq probs) pooled (update-vals pooled #(* trust (double %))))))))

(defn- subgoal-potential [ctx inf cfg active model]
  (let [k (long (:level active))
        part (nth (:partitions inf) k)
        counts (perceptual-counts inf model (dec k))
        G0 (ctrl/perceptual-prior part counts)
        G (if (get-in cfg [:ablate :shuffle-goal?]) (shuffle-G G0) G0)
        opts (select-keys (:control cfg) [:target-weight :portal-weight])
        opts (if-let [portals (and (= :reach (:kind active))
                                   (pooled-portal-probs ctx active))]
               (assoc opts :portal-probs portals)
               opts)]
    (when (contains? G (:basin active))
      (ctrl/subgoal-seed (:level-map active)
                         {:kind (:kind active) :target (:target active)}
                         G opts))))

(defn- distribute-basin [acc bid w {:keys [b2m G]}]
  (let [ms (get b2m bid [])]
    (if (empty? ms)
      acc
      (let [row (get G bid)]
        (if (seq row)
          (reduce (fn [a m]
                    (update a m (fnil + 0.0)
                            (* (double w) (double (get row m 0.0)))))
                  acc ms)
          (let [share (/ (double w) (double (count ms)))]
            (reduce (fn [a m] (update a m (fnil + 0.0) share)) acc ms)))))))

(defn- flatten-potential [{:keys [inf model hierarchy level-index V0]}]
  (loop [idx (dec (long level-index)) pot V0]
    (if (zero? idx)
      pot
      (let [part (get-in hierarchy [:levels idx :basin-map])
            b2m (:basin->micros part {})
            counts (perceptual-counts inf model (dec idx))
            G (if (map? (:basin->micros part))
                (ctrl/perceptual-prior part counts) {})]
        (recur (dec idx)
               (reduce-kv #(distribute-basin %1 %2 %3 {:b2m b2m :G G})
                          {} pot))))))

(defn- potential->indices [state-ids V]
  (let [idx (hmodel/index-map state-ids)]
    (reduce-kv (fn [acc sid w]
                 (if-let [i (get idx sid)]
                   (update acc (long i) (fnil + 0.0) (double w))
                   acc))
               {} V)))

(defn- empirical-row [am ^long i ctx]
  (let [{:keys [S A active]} ctx
        S (long S) A (long A)
        counts (:transition-counts am)]
    (reduce
     (fn [m a]
       (let [base (* (+ (* (long a) S) i) S)]
         (reduce (fn [m2 j]
                   (let [v (double (get counts (+ base j) 0.0))]
                     (if (and (pos? v)
                              (or (nil? active) (contains? active j)))
                       (assoc m2 j (+ (get m2 j 0.0) v))
                       m2)))
                 m (range S))))
     {} (range A))))

(defn- transition-rows [am states]
  (let [S (long (or (:states am) states))
        A (long (or (:actions am) 1))
        n (long states)
        active (when (contains? am :active-state-indices)
                 (set (map long (:active-state-indices am))))
        ctx {:S S :A A :active active}]
    (into {}
          (for [i (range n)]
            (let [row (empirical-row am i ctx)
                  total (reduce + 0.0 (vals row))]
              [i (if (pos? total)
                   (into {} (for [[j v] row] [j (/ (double v) total)]))
                   {i 1.0})])))))

(defn- transition-evidence
  ([am state-ids state action]
   (transition-evidence am state-ids state action (hmodel/index-map state-ids)))
  ([am state-ids state action index]
   (let [sidx (get index state)
         S (long (:states am))]
     (if (and sidx (integer? action))
       (let [base (* (+ (* (long action) S) (long sidx)) S)
             counts (vec (for [next-state state-ids
                               :let [j (get index next-state)]]
                           (double (get (:transition-counts am) (+ base j) 0.0))))
             hot (reduce + 0.0 counts)]
         {:param-probs (into {} (map vector state-ids counts))
          :n-hot hot})
       {:param-probs {} :n-hot 0.0}))))

(defn- episodic-transition-evidence [ctx state]
  (reduce (fn [acc [[s _] row]]
            (if (= s state)
              (update acc :ep-probs #(merge-with + (or % {}) row))
              acc))
          {:ep-probs {}}
          (:transitions (wc/trusted-overlays (:working-context ctx)) {})))

(defn transition-rows-with-context
  "Normalized empirical transition rows with count-safe context pooling, as far
  as the context is trusted. A state that nothing is known of leads to itself."
  [am state-ids ctx]
  (let [actions (long (or (:actions am) 1))
        index (hmodel/index-map state-ids)]
    (into {}
          (for [i (range (count state-ids))
                :let [state (nth state-ids i)
                      evidence (reduce (fn [acc action]
                                         (let [e (transition-evidence am state-ids state action index)]
                                           (-> acc
                                               (update :param-probs
                                                       #(merge-with + (or % {})
                                                                    (:param-probs e)))
                                               (update :n-hot + (:n-hot e)))))
                                       {:param-probs {} :n-hot 0.0}
                                       (range actions))
                      evidence (cond-> evidence
                                 (zero? (double (:n-hot evidence)))
                                 (assoc :param-probs {state 1.0}))
                      episodic (episodic-transition-evidence ctx state)
                      pooled (wc/hydrate-distribution
                              (merge evidence episodic
                                     {:weight-scale (wc/trust (:working-context ctx))}))
                      row (into {}
                                (keep (fn [[next-state p]]
                                        (when-let [j (get index next-state)]
                                          [j (double p)])))
                                pooled)]]
            [i (if (seq row) row {i 1.0})]))))

(defn- risk-penalty [risk]
  (let [observations (max 1.0 (double (:observations risk 0.0)))]
    (+ (/ (double (:failures risk 0.0)) observations)
       (/ (double (:damage risk 0.0)) observations))))

(defn- context-hot-evidence [ctx state action]
  (let [model (hmodel/action-model-of ctx)
        registry (get-in ctx [:grounding :registry])]
    (if-not model
      0.0
      (let [state-ids (mapv (fn [i] (grounding/slot-name registry i))
                            (range (long (:states model))))]
        (:n-hot (transition-evidence model state-ids state action))))))

(defn context-efe-options
  "Duration and risk terms for one external state/action row, as far as what
  was recalled of them is trusted."
  [ctx state action]
  (let [context (:working-context ctx)
        overlays (wc/trusted-overlays context)
        duration (get-in overlays [:durations [state action]])
        risk (get-in overlays [:risks [state action]])
        w (* (wc/trust context)
             (wc/context-weight (context-hot-evidence ctx state action) 1.0))]
    (cond-> {}
      duration (assoc :action-durations
                      {action {:mean (+ 1.0 (* w (- (double (:mean duration)) 1.0)))}})
      risk (assoc :costs {action (* w (risk-penalty risk))}))))

(defn- context-action-options
  "What was recalled of each action that was taken here. One of which nobody
  knows what it was is none to choose from."
  [ctx]
  (let [state (hmodel/observation-state-id ctx)
        overlays (wc/trusted-overlays (:working-context ctx))
        actions (distinct (for [table [:durations :risks]
                                [[s action] _] (get overlays table {})
                                :when (and (= s state) (not= :unknown action))]
                            action))]
    (reduce (fn [opts action]
              (let [o (context-efe-options ctx state action)]
                (cond-> opts
                  (:action-durations o)
                  (update :action-durations merge (:action-durations o))
                  (:costs o)
                  (update :costs merge (:costs o)))))
            {} actions)))

(defn- goal-state-prior [ctx inf active]
  (let [cfg (:config inf)
        model (get-in inf [:learner :model])
        am (hmodel/action-model-of ctx)
        V0 (when am (subgoal-potential ctx inf cfg active model))]
    (when (and V0 (seq V0))
      (let [Vmicro (flatten-potential
                    {:inf inf :model model :hierarchy (:hierarchy ctx)
                     :level-index (:level active) :V0 V0})
            Vidx (potential->indices (:state-ids inf) Vmicro)
            rows (transition-rows-with-context am (:state-ids inf) ctx)]
        (when (seq Vidx)
          (ctrl/diffuse-subgoal
           Vidx rows
           {:steps (long (:diffusion-steps cfg))
            :decay (double (:diffusion-decay cfg))}))))))

(defn build-decision
  "Build inference-decision overrides consumed by the runtime decision step."
  [{:keys [ctx inf active state-belief metrics]}]
  (let [cfg (:config inf)
        control? (get-in cfg [:ablate :control?])
        goal? (get-in cfg [:ablate :goal?])
        pi-ctrl (if control? (double (:pi-control metrics 0.0)) 0.0)
        V (when (and goal? active) (goal-state-prior ctx inf active))
        goal (when (seq V) (ctrl/efe-goal-opts V pi-ctrl {}))]
    (merge
     {:state-belief state-belief
      :state-prior (or (:state-prior goal) {})
      :state-prior-precision (if (and goal control?)
                               (double (:state-prior-precision goal)) 0.0)
      :goal-potential (or V {})
      :pi-control pi-ctrl
      :active-option (when active
                       (select-keys active [:level :basin :kind :target]))}
     (context-action-options ctx))))

(def ^:private runtime-combine-keys
  [:log-habitual-weight :log-habitual-warmup :log-efe-precision
   :log-efe-temperature :log-arbiter-precision
   :log-skill-weight :log-prob-floor :log-extra-weights
   :proposal-temperature :selection-mode :action-selection-mode
   :sample-action? :rng-state :seed])

(defn combine-config
  "Log-linear unified policy combine config: inference defaults merged with
  relevant runtime :combine overrides (including sample selection settings)."
  [runtime-cfg inf]
  (let [base (or (get-in inf [:config :combine]) (:combine hmodel/defaults))
        rc (:combine runtime-cfg)
        over (select-keys rc runtime-combine-keys)]
    (assoc (merge base over) :combination-mode :log-linear)))

(def attention-maps hobs/attention-maps)

(defn gain-factor [inf]
  (let [m (:last-metrics inf)
        pi (max 0.1 (min 1.0 (double (or (:pi-control m) 1.0))))
        nov (max 0.0 (double (or (:novelty-mass m) 0.0)))]
    (max 0.1 (min 2.0 (* pi (+ 1.0 (* 0.5 (Math/sqrt nov))))))))
