(ns holon.agent.working-context
  "Pure bounded EDN working context rebuilt from retrieved episodes. Overlay
  tables contain episode evidence only; live models are updated separately."
  (:require [holon.canonical :as canon]
            [holon.experts.blend :as blend]
            [holon.free-energy :as fe]
            [holon.region.belief :as belief]
            [holon.store :as store]))

(set! *unchecked-math* true)

(def default-capacity 32)

(defn- weight [entry]
  (double (max 1 (long (:repeat-count entry 1)))))

(defn- add-count [m k w]
  (assoc m k (+ (double (get m k 0.0)) (double w))))

(defn- action-key [entry]
  [(:state-id entry) (:action-or-option entry)])

(defn- next-state
  "Where the episode led to, or nil if that was not recorded."
  [entry]
  (or (get-in entry [:payload :to-micro])
      (get-in entry [:payload :next-state-id])))

(defn- accumulate-entry [tables entry]
  (let [w (weight entry)
        state (:state-id entry)
        akey (action-key entry)
        outcome (:outcome entry)
        next-state (next-state entry)
        exit (get-in entry [:payload :portal-exit])
        target (or (get-in entry [:payload :to-basin]) next-state)]
    (cond-> tables
      (and state (seq (:cue-sdr entry)))
      (update :emissions
              (fn [m]
                (let [m (assoc-in (or m {}) [state :observations]
                                  (+ w (double (get-in m [state :observations] 0.0))))]
                  (reduce (fn [m bit]
                            (update-in m [state :cue-counts] #(add-count (or % {}) bit w)))
                          m (:cue-sdr entry)))))

      (and state (some? (:action-or-option entry)) (some? next-state))
      (update :transitions
              (fn [m] (update (or m {}) akey #(add-count (or % {}) next-state w))))

      (and state (some? (:action-or-option entry)) (some? outcome))
      (update :outcomes
              (fn [m] (update (or m {}) akey #(add-count (or % {}) outcome w))))

      (and state exit target)
      (update :portals
              (fn [m] (update (or m {}) [state target] #(add-count (or % {}) exit w))))

      (and state (some? (:action-or-option entry)))
      (update :durations
              (fn [m]
                (let [m (or m {})
                      ;; a repeated episode holds the sum already
                      total (double (:duration entry 1.0))
                      old (get m akey {})
                      total' (+ total (double (:total-duration old 0.0)))
                      observations (+ w (double (:observations old 0.0)))]
                  (assoc m akey {:total-duration total'
                                 :observations observations
                                 :mean (/ total' observations)}))))

      (and state (some? (:action-or-option entry)))
      (update :risks
              (fn [m]
                (let [m (or m {})]
                  (-> m
                      (update-in [akey :observations] #(+ w (double (or % 0.0))))
                      (update-in [akey :failures]
                                 #(+ (if (:failure? entry) w 0.0) (double (or % 0.0))))
                      (update-in [akey :damage]
                                 #(+ (double (:damage entry 0.0))
                                     (double (or % 0.0)))))))))))

(defn rebuild-overlay
  "Rebuild all episodic overlays from at most 32 entries. No store handle,
  arrays, atoms, functions, or host resources are retained in the result."
  ([entries] (rebuild-overlay entries {}))
  ([entries {:keys [capacity blend-log-weights]
             :or {capacity default-capacity blend-log-weights [0.0 0.0]}}]
   (let [capacity (long capacity)
         entries (mapv #(assoc % :provenance :recalled)
                       (take capacity entries))
         tables (reduce accumulate-entry {} entries)
         overlays (into {}
                        (keep (fn [[k v]] (when (seq v) [k v])))
                        tables)]
     {:entries entries
      :overlays overlays
      :recall-bits (vec (take 64 (sort (distinct (mapcat :cue-sdr entries)))))
      :blend-log-weights (vec blend-log-weights)
      :counters {:capacity capacity :entries (count entries)
                 :loaded (count entries)}})))

(defn canonical-context [context]
  (canon/canonical-edn context))


(defn context-eligible? [context request]
  (boolean
   (or (nil? (:regime-epoch request))
       (= (:regime-epoch context) (:regime-epoch request)))))

(defn context-weight
  "Bounded episodic shrinkage weight kappa/(kappa+n-hot), kappa in [1,2]."
  [n-hot kappa]
  (let [n (max 0.0 (double n-hot))
        k (min 2.0 (max 1.0 (double kappa)))]
    (/ k (+ k n))))

(defn blend-context-scale
  "Return context-expert mixture share scaled to [0,1] from two log weights."
  [log-weights]
  (let [share (double (second (fe/belief (take 2 (concat log-weights [0.0 0.0])))))]
    (min 1.0 (max 0.0 (* 2.0 share)))))

(defn trust
  "How far what was recalled is trusted, from 0 to 1. That follows from how well
  it did before."
  [context]
  (double (:weight-scale context 1.0)))

(defn trusted-overlays
  "What was recalled, or nothing if it is not trusted at all."
  [context]
  (when (pos? (trust context)) (:overlays context)))

(defn- normalized [probs]
  (let [entries (sort-by (comp canon/canonical-key first)
                         (keep (fn [[k v]]
                                 (when (pos? (double v)) [k (double v)]))
                               probs))
        total (reduce + 0.0 (map second entries))]
    (if (pos? total)
      (into {} (for [[k v] entries] [k (/ v total)]))
      {})))

(defn hydrate-distribution
  "Pool normalized parametric and episodic distributions without adding counts."
  [{:keys [param-probs ep-probs n-hot weight-scale] :or {weight-scale 1.0}}]
  (let [param (normalized param-probs)
        episodic (normalized ep-probs)]
    (if (empty? episodic)
      param
      (let [w (* (double weight-scale) (context-weight n-hot 1.0))
            keys' (distinct (concat (keys param) (keys episodic)))]
        (normalized
         (into {}
               (for [k keys']
                 [k (+ (* (- 1.0 w) (double (get param k 0.0)))
                       (* w (double (get episodic k 0.0))))])))))))

(defn make-prequential-pool [log-weights]
  {:log-weights (vec log-weights)})

(defn score-prequential
  "Score parametric and parametric+context experts using their pre-outcome
  probabilities. The outcome counts by its `weight`, 1.0 if none is given. All
  persistent values are pure EDN; blend arrays are local."
  ([pool expert-probs outcome] (score-prequential pool expert-probs outcome 1.0))
  ([{:keys [log-weights]} expert-probs outcome weight]
   (let [weight (double weight)
         pool (blend/make-pool
               (count log-weights)
               {:initial-log-weights (double-array log-weights) :temper weight})
         experts (mapv #(double-array %) expert-probs)
         mixture (blend/observe! pool experts (long outcome))
         scores (mapv #(* weight (blend/log-score % (long outcome))) experts)]
     {:mixture (vec mixture)
      :log-weights (vec (:log-weights pool))
      :expert-log-scores scores})))

(defn score-parts
  "Score the experts by all `parts` of what came, as {:expert-probs :outcome
  :weight}. Each part was predicted by itself, so their log scores add up."
  [{:keys [log-weights]} parts]
  (reduce (fn [total {:keys [expert-probs outcome weight]}]
            (let [scored (score-prequential total expert-probs outcome weight)]
              {:log-weights (:log-weights scored)
               :expert-log-scores (mapv + (:expert-log-scores total)
                                        (:expert-log-scores scored))}))
          {:log-weights (vec log-weights)
           :expert-log-scores (vec (repeat (count log-weights) 0.0))}
          parts))

(def context-view-keys
  [:context-transition-probs :context-outcome-probs
   :context-modality-outcome-probs])

(defn strip-context-view [model]
  (if (and model (some #(contains? model %) context-view-keys))
    (belief/reset-prepared-cache (apply dissoc model context-view-keys))
    model))

(defn transitions-counted
  "How often `action` was seen to lead anywhere from the state in slot `state`."
  ^double [model state action]
  (let [S (long (:states model)) base (* (+ (* (long action) S) (long state)) S)]
    (reduce + 0.0 (for [t (range S)] (double (get (:transition-counts model) (+ base (long t)) 0.0))))))

(defn transition-part
  "What was recalled of where `action` leads from `state`, beside what was learned,
  as a part for `score-parts` now that it led to `came`. `names` has the state of
  every slot, nil for one not in use. All that has no slot is one and the same,
  somewhere new. nil if nothing was recalled about it."
  [model names context [state action :as place] came]
  (let [recalled (get-in context [:overlays :transitions place])
        slot (into {} (keep-indexed (fn [i id] (when (some? id) [id i]))) names)
        where (fn [id] (if (contains? slot id) id ::new))]
    (when (and (seq recalled) (contains? slot state) (some? came))
      (let [learned (belief/transition-probs (strip-context-view model) action (slot state))
            total (fn [m id p] (update m (where id) (fnil + 0.0) (double p)))
            param (reduce-kv (fn [m i p] (total m (nth names i nil) p)) {::new 0.0} (vec learned))
            pooled (hydrate-distribution {:param-probs param :ep-probs (reduce-kv total {} recalled)
                                          :n-hot (transitions-counted model (slot state) action)})
            order (vec (keys param))]
        {:weight 1.0 :outcome (.indexOf order (where came))
         :expert-probs [(mapv param order) (mapv #(get pooled % 0.0) order)]}))))

(defn context-gain [{:keys [expert-log-scores]}]
  (- (double (second expert-log-scores)) (double (first expert-log-scores))))

(defn update-recall-stats!
  "Increment recall/salience only when context improves pre-update log score."
  [episodic-store entries scored tick]
  (let [gain (context-gain scored)]
    (when (and episodic-store (pos? gain))
      (store/update-episode-stats!
       episodic-store
       (vec (for [entry entries]
              {:ep-id (:ep-id entry) :recall-delta 1
               :salience (+ (double (:salience entry 0.0)) gain)
               :last-recalled-tick (long tick)}))))
    gain))


(defn- transition-view-row
  "Where `action` leads from `state`, as learned and recalled together. What was
  recalled of a place that has no state goes to the states not used yet, as all
  that is not known.

  Is there none, that part is shared out by what was learned. That is careful,
  but not complete: the row does not tell any more that some of it leads to
  something it has no state for. Only a row with an entry of its own for that
  could, and this one has none."
  [model state-ids state action context]
  (let [S (long (:states model))
        sidx (get (zipmap state-ids (range)) state)
        param (when sidx
                (zipmap state-ids (belief/transition-probs model action sidx)))
        ep (get-in context [:overlays :transitions [state action]])]
    (when (and param (seq ep))
      (let [pooled (hydrate-distribution
                    {:param-probs param :ep-probs ep :n-hot (transitions-counted model sidx action)
                     :weight-scale (trust context)})
            unmapped (reduce + 0.0 (vals (apply dissoc pooled state-ids)))
            used (set (or (:active-state-indices model) (range S)))
            unused (keep-indexed (fn [i id] (when-not (used i) id)) state-ids)
            instead (if (seq unused) (zipmap unused (repeat (/ 1.0 (count unused)))) param)]
        (when (seq pooled)
          (mapv #(+ (double (get pooled % 0.0)) (* unmapped (double (get instead % 0.0))))
                state-ids))))))

(defn check-recalled
  "The `recalled` counts of outcomes, for a model that has `n` of them. One that
  it does not have was written under another schema. There the others mean
  something else too, so nothing that is recalled can be told then."
  [recalled n where]
  (when-let [unknown (seq (remove #(and (integer? %) (< -1 (long %) (long n)))
                                  (keys recalled)))]
    (throw (ex-info "recalled episodes were written under another outcome schema"
                    (assoc where :outcomes n :recalled (vec unknown)))))
  recalled)

(defn- outcome-view-row [model state-ids state action context]
  (let [S (long (:states model))
        O (long (:outcomes model))
        sidx (get (zipmap state-ids (range)) state)
        base (when sidx (* (+ (* (long action) S) (long sidx)) O))
        counts (when base
                 (mapv #(double (get (:outcome-counts model) (+ base %) 0.0))
                       (range O)))
        param (when base
                (zipmap (range O) (belief/outcome-probs model action sidx)))
        ep (check-recalled (get-in context [:overlays :outcomes [state action]])
                           O {:state state :action action})]
    (when (and param (seq ep))
      (let [n-hot (reduce + 0.0 counts)
            pooled (hydrate-distribution
                    {:param-probs param :ep-probs ep :n-hot n-hot :weight-scale (trust context)})]
        (when (seq pooled)
          (mapv #(double (get pooled % 0.0)) (range O)))))))

(defn episodic-modality-probs
  "What was recalled of one modality, as counts of its `n` outcomes. An episode may
  say nothing of it. One whose outcome has no parts was written under another
  schema, see `check-recalled`."
  [ep modality n where]
  (-> (reduce-kv (fn [m outcome count]
                   (let [o (if (map? outcome) (get outcome modality) outcome)]
                     (cond
                       (not (map? outcome)) (update m [:flat outcome] (fnil + 0.0) count)
                       (some? o) (update m o (fnil + 0.0) (double count))
                       :else m)))
                 {} ep)
      (check-recalled n (assoc where :modality modality))))

(defn- modality-view-row [model state-ids state action modality context]
  (let [S (long (:states model))
        m (first (filter #(= modality (:id %)) (:modalities model)))
        K (long (:K m))
        sidx (get (zipmap state-ids (range)) state)
        base (when sidx (* (+ (* (long action) S) (long sidx)) K))
        counts (get-in model [:modality-counts modality])
        param-counts (when base
                       (mapv #(double (get counts (+ base %) 0.0)) (range K)))
        param (when base
                (zipmap (range K)
                        (get (belief/outcome-probs model action sidx) modality)))
        ep (episodic-modality-probs
            (get-in context [:overlays :outcomes [state action]] {}) modality
            K {:state state :action action})]
    (when (and param (seq ep))
      (let [n-hot (reduce + 0.0 param-counts)
            pooled (hydrate-distribution
                    {:param-probs param :ep-probs ep :n-hot n-hot :weight-scale (trust context)})]
        (when (seq pooled)
          (mapv #(double (get pooled % 0.0)) (range K)))))))

(defn- context-view-rows [model state-ids context]
  (let [factored? (belief/factored-action-model? model)
        actions (long (:actions model))]
    (reduce
     (fn [view [state action]]
       (let [transition (transition-view-row model state-ids state action context)]
         (cond-> view
           transition (assoc-in [:context-transition-probs [action
                                                             (long (get (zipmap state-ids (range)) state))]]
                                transition)
           (and (not factored?)
                (outcome-view-row model state-ids state action context))
           (assoc-in [:context-outcome-probs [action
                                              (long (get (zipmap state-ids (range)) state))]]
                     (outcome-view-row model state-ids state action context))
           factored?
           (as-> view
               (reduce (fn [v modality]
                         (if-let [row (modality-view-row
                                       model state-ids state action modality context)]
                           (assoc-in v [:context-modality-outcome-probs
                                        modality
                                        [action (long (get (zipmap state-ids (range)) state))]] row)
                           v))
                       view (map :id (:modalities model)))))))
     {} (for [state state-ids action (range actions)] [state action]))))

(defn contextual-action-model
  "Build a transient action-model view whose transition/outcome probabilities
  are normalized parametric+context pools. Prepared matrices are invalidated."
  [model state-ids context]
  (if-not (and model (seq (trusted-overlays context)))
    model
    (belief/reset-prepared-cache
     (merge model (context-view-rows model state-ids context)))))

(defn without-recall
  "`ctx` as if nothing had been recalled: without overlays and cues of episodes,
  and with action models that know only what the agent has learned."
  [ctx]
  (reduce (fn [ctx owner]
            (if (get-in ctx [owner :action-model])
              (update-in ctx [owner :action-model] strip-context-view)
              ctx))
          (update ctx :working-context dissoc :overlays :recall-bits)
          [:beliefs :regions]))
