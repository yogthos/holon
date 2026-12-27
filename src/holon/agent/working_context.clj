(ns holon.agent.working-context
  "Pure bounded EDN working context rebuilt from retrieved episodes. Overlay
  tables contain episode evidence only; live models are updated separately."
  (:require [holon.canonical :as canon]
            [holon.columns.frames :as frames]
            [holon.columns.looks :as looks]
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


(defn- transition-view-row [model state-ids state action context]
  (let [S (long (:states model))
        sidx (get (zipmap state-ids (range)) state)
        base (when sidx (* (+ (* (long action) S) (long sidx)) S))
        counts (when base
                 (mapv #(double (get (:transition-counts model) (+ base %) 0.0))
                       (range S)))
        param (when base
                (zipmap state-ids (belief/transition-probs model action sidx)))
        ep (get-in context [:overlays :transitions [state action]])]
    (when (and param (seq ep))
      (let [n-hot (reduce + 0.0 counts)
            pooled (hydrate-distribution
                    {:param-probs param :ep-probs ep :n-hot n-hot :weight-scale (:weight-scale context 1.0)})]
        (when (seq pooled)
          (mapv #(double (get pooled % 0.0)) state-ids))))))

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
        ep (get-in context [:overlays :outcomes [state action]])]
    (when (and param (seq ep))
      (let [n-hot (reduce + 0.0 counts)
            pooled (hydrate-distribution
                    {:param-probs param :ep-probs ep :n-hot n-hot :weight-scale (:weight-scale context 1.0)})]
        (when (seq pooled)
          (mapv #(double (get pooled % 0.0)) (range O)))))))

(defn- modality-ep-probs [ep modality]
  (reduce-kv (fn [m outcome count]
               (if (map? outcome)
                 (if-let [o (get outcome modality)]
                   (update m o #(+ (double count) (double (or % 0.0))))
                   m)
                 m))
             {} ep))

(defn episodic-modality-probs
  "Extract one modality's categorical counts from factored episodic outcomes."
  [ep modality]
  (modality-ep-probs ep modality))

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
        ep (modality-ep-probs
            (get-in context [:overlays :outcomes [state action]] {}) modality)]
    (when (and param (seq ep))
      (let [n-hot (reduce + 0.0 param-counts)
            pooled (hydrate-distribution
                    {:param-probs param :ep-probs ep :n-hot n-hot :weight-scale (:weight-scale context 1.0)})]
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
  (if-not (and model (seq (:overlays context)))
    model
    (belief/reset-prepared-cache
     (merge model (context-view-rows model state-ids context)))))

(def context-view-keys
  [:context-transition-probs :context-outcome-probs
   :context-modality-outcome-probs])

(defn strip-context-view [model]
  (if (and model (some #(contains? model %) context-view-keys))
    (belief/reset-prepared-cache (apply dissoc model context-view-keys))
    model))

(defn without-recall
  "`ctx` as if nothing had been recalled: without overlays, and with action
  models that know only what the agent has learned."
  [ctx]
  (reduce (fn [ctx owner]
            (if (get-in ctx [owner :action-model])
              (update-in ctx [owner :action-model] strip-context-view)
              ctx))
          (update ctx :working-context dissoc :overlays)
          [:beliefs :regions]))

;; ------------------------------------------------- for the steps ahead in thought

(defn- place-name?
  "Whether it is formed as `frames/place-ref` calls places: [frame place], each by a
  moment, a place where the agent never was by a moment and the way from there."
  [name]
  (and (vector? name) (= 2 (count name))
       (let [[frame place] name
             [moment way] (if (vector? place) place [place []])]
         (and (integer? frame) (integer? moment) (vector? way)))))

(defn- known? "Whether it was told and is known." [told]
  (and (some? told) (not= :unknown told)))

(defn- as-looks
  "What all senses told, {:shows {sense sensed} :agent {sense sensed}}, as the looks that
  `state` knows, {sense look}. `:unknown` if a sense is missing or told what is none of
  them, nil if nothing was told."
  [{:keys [senses]} {:keys [shows agent]}]
  (when-let [told (seq (merge shows agent))]
    (let [found (into {} (for [[sense sensed] told]
                           [sense (if-let [known (senses sense)]
                                    (looks/recognize known sensed)
                                    :new)]))]
      (if (and (= (count found) (count senses)) (not-any? #{:new} (vals found)))
        found
        :unknown))))

(defn- as-known
  "What an episode tells, by what `state` knows now: that `signal` led `:from` a place `:to`
  one, and which looks were sensed `:before` and `:after` it. What is not known any more is
  `:unknown`, what was not told is nil. The :moment of the step tells the places. The names
  that they got then go by what was believed then, so they count only without a moment.
  Nothing else reads what was stored."
  [{:keys [moments] :as state} {:keys [ep-id state-id action-or-option payload] :as entry}]
  (let [{:keys [moment before]} payload
        next-id (next-state entry)
        place (fn [name moment]
                (cond moment (or (frames/place-ref state moment) :unknown)
                      (place-name? name) (or (frames/place-ref state name) :unknown)
                      (some? name) :unknown))
        from (place state-id (when moment (dec (long moment))))
        to (place next-id moment)]
    {:ep-id ep-id :weight (weight entry) :signal action-or-option
     :from from :to to :names [[state-id from] [next-id to]]
     :before (as-looks state before) :after (as-looks state payload)
     :this-visit? (boolean (and moment (known? to) (<= (count moments) (long moment))))}))

(defn- sensed-last
  "What all senses told last at each place, and of the `:agent`, {place [looks #{ep-id}]}.
  The rows are in the order in which it was lived."
  [rows]
  (into {} (for [{:keys [from before to after ep-id]} rows
                 [what looks] [[from before] [:agent before] [to after] [:agent after]]
                 :when (and (known? what) looks)]
             [what [looks #{ep-id}]])))

(defn- unknown-places "The names that are not known any more, {name #{ep-id}}." [rows]
  (reduce (fn [unknown [name id]] (update unknown name (fnil conj #{}) id)) {}
          (for [{:keys [names ep-id]} rows [name place] names :when (= :unknown place)]
            [name ep-id])))

(defn hydrate-generative
  "What the episodes of a working context tell for the steps ahead in thought, by the
  names (`frames/place-ref`) and looks that a `state` of `holon.columns.frames` has now:

  :place-priors     {place p}, how likely the agent is at the places they are of, which
                    for a step is where it began
  :feature-overlay  {:places {place {sense look}} :agent {sense look}}, what places
                    showed when that was last sensed, and what the agent did
  :link-priors      {[from {sense look} signal to] p}, where a signal led `from` a place
                    while all senses told that
  :trust            how much all of it counts, by the blend weights
  :provenance       from which episodes each of these is, {.. #{ep-id}}, and which are
                    left out: :unknown-places, {name #{ep-id}}, is what they called by a
                    name that is not known any more, in :unknown-looks something was
                    sensed that is not, and :this-visit is not over, so the belief has
                    all of that already

  What came so often of n times is as likely as if it had been n + 1 times, and the rest
  is left open. An episode tells in its :payload what was sensed and when, {:moment m
  :before {:shows {sense sensed} :agent {sense sensed}} :to-micro place :shows .. :agent
  ..}. It has to be of the agent whose state it is, as another one's moments are some here
  as well. That agent has learned from it when it was lived, so nothing is learned here."
  [{:keys [its-own] :as state} {:keys [entries blend-log-weights]}]
  (let [all (mapv #(as-known state %) (sort-by (juxt :end-tick (comp str :ep-id)) entries))
        told (remove :this-visit? all)
        ids (fn [rows] (into #{} (map :ep-id) rows))
        total (fn [rows] (double (reduce + 0.0 (map :weight rows))))
        share (fn [rows of] (* (total rows) (double (context-weight (total of) 1.0))))
        by (fn [f rows] (dissoc (group-by f rows) nil :unknown))
        places (by :from told)
        given (by (fn [{:keys [from before signal to]}]
                    (when (and (known? from) (known? before) (some? signal) (some? to))
                      [from before signal]))
                  told)
        links (into {} (for [[link rows] given [to led] (by :to rows)]
                         [(conj link to) [led rows]]))
        {[had had-ids] :agent :as sensed} (sensed-last told)
        shown (into {} (filter (comp known? first val)) (dissoc sensed :agent))
        had (if (known? had) (select-keys had its-own) {})]
    {:place-priors (update-vals places #(share % (filter :from told)))
     :feature-overlay {:places (update-vals shown (fn [[looks]] (reduce dissoc looks its-own)))
                       :agent had}
     :link-priors (update-vals links (partial apply share))
     :trust (blend-context-scale blend-log-weights)
     :provenance {:place-priors (update-vals places ids)
                  :feature-overlay {:places (update-vals shown second)
                                    :agent (if (seq had) had-ids #{})}
                  :link-priors (update-vals links (comp ids first))
                  :unknown-places (unknown-places told)
                  :unknown-looks (ids (filter #(some #{:unknown} [(:before %) (:after %)]) told))
                  :this-visit (ids (filter :this-visit? all))}}))

(defn hydrate-belief
  "The `belief` where the agent is (`frames/place-belief`) with what `hydrate-generative`
  gave, for `frames/generative-step` to go on from. So much of it as is trusted goes by the
  places and links that are `:recalled`, and there a hypothesis is the likelier the more
  often what is recalled began at its place. The rest is as it was, and so is what has no
  place. What the agent did then is not taken over, as it senses that itself. This is for
  the belief that a plan starts from, not for one that has been through it already."
  [belief {:keys [trust place-priors feature-overlay link-priors]}]
  (let [trust (double (or trust 0.0)) places (:places feature-overlay)
        sum (fn [ps] (double (reduce + 0.0 ps)))
        open (- 1.0 (sum (vals place-priors)))
        recalled (when (some seq [places link-priors])
                   {:recalled {:places places :links link-priors}})
        {somewhere true nowhere false} (group-by (comp some? :place) belief)
        likely (for [{:keys [place] :as hypothesis} somewhere]
                 (-> (merge hypothesis recalled)
                     (update :weight * (+ open (double (get place-priors place 0.0))))))
        [was now] (map #(sum (map :weight %)) [somewhere likely])
        weighed (fn [scale hypotheses]
                  (filter (comp pos? :weight) (map #(update % :weight * scale) hypotheses)))]
    (if (or (zero? trust) (zero? now) (and (empty? place-priors) (nil? recalled)))
      belief
      (vec (concat (weighed (- 1.0 trust) somewhere)
                   (weighed (/ (* trust was) now) likely)
                   nowhere)))))
