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

(defn- context-share
  "The share of the context expert in the mixture, from two log weights."
  [log-weights]
  (double (second (fe/belief (take 2 (concat log-weights [0.0 0.0]))))))

(defn blend-context-scale
  "Return context-expert mixture share scaled to [0,1] from two log weights."
  [log-weights]
  (min 1.0 (max 0.0 (* 2.0 (context-share log-weights)))))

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
                    {:param-probs param :ep-probs ep :n-hot n-hot :weight-scale (trust context)})]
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
                    {:param-probs param :ep-probs ep :n-hot n-hot :weight-scale (trust context)})]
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

(defn- known? "Whether what an episode tells is known now." [told]
  (not= :unknown told))

(defn- as-looks
  "What all senses told, {:shows {sense sensed} :agent {sense sensed}}, as the looks that
  `state` knows, {sense look}. Nil if a sense is missing or told what is none of them."
  [{:keys [senses]} {:keys [shows agent]}]
  (let [found (into {} (for [[sense sensed] (merge shows agent)]
                         [sense (if-let [known (senses sense)]
                                  (looks/recognize known sensed)
                                  :new)]))]
    (when (and (= (count found) (count senses)) (not-any? #{:new} (vals found)))
      found)))

(defn- likeliest "The likeliest reading of what the agent has lived, nil if that is nothing."
  [state]
  (when-let [readings (seq (filter :reading (frames/place-belief state)))]
    (:reading (apply max-key :weight readings))))

(defn- steps-of
  "What `state` knows now of the steps at some moments by a reading (`frames/steps`), as a
  function of the moments. Without a reading nothing was lived."
  [state reading]
  (if reading (partial frames/steps state reading) (constantly nil)))

(defn- as-kept
  "What the :payload of a row tells of the step at a moment whose raw entry is gone, in the
  form of `frames/steps`. Nothing tells what the signal is called."
  [state reading moment {:keys [before] :as payload}]
  (let [sensed-at (fn [moment sensed]
                    (when-let [place (and reading (frames/place-ref state reading moment))]
                      [place (as-looks state sensed)]))
        [from shown] (sensed-at (dec (long moment)) before)
        [to shows] (sensed-at moment payload)]
    {:from from :shown shown :to to :shows shows}))

(defn- as-known
  "What each of some episodes tells, by what `state` knows now by a reading: that a `:signal`
  led `:from` a place `:to` one, and which looks were sensed `:before` and `:after` it. What a
  place or a signal was called then went by what was believed then, so the :moment of the step
  tells what they are now (`steps-of`), or what was sensed if its raw entry is gone
  (`as-kept`). What is not known is `:unknown`. Nothing else reads what was stored."
  [{:keys [moments] :as state} reading entries]
  (let [moment-of (fn [{:keys [level payload]}]
                    ;; what took more than one step is not told by one
                    (when (zero? (long (or level 0))) (:moment payload)))
        steps (into {} (map (juxt :moment identity))
                    ((steps-of state reading) (keep moment-of entries)))]
    (for [{:keys [ep-id action-or-option payload] :as entry} entries
          :let [moment (moment-of entry)
                step (steps moment)
                told (cond (nil? moment) nil
                           (nil? step) (as-kept state reading moment payload)
                           ;; else the row is not of that step, or that is not known
                           (and (:from step) (= (:given step) action-or-option)) step)
                [signal from to before after] (map #(or (get told %) :unknown)
                                                   [:signal :from :to :shown :shows])]]
      {:ep-id ep-id :weight (weight entry) :signal signal :from from :to to
       :before before :after after
       :this-visit? (and (known? to) (<= (count moments) (long moment)))})))

(defn- seen-last
  "What was sensed at some places when the agent was at each for the last time before the
  moment `now`, {place {:moment :looks}}. It goes back through the log (`steps-of`), twice as
  far each time, until all are found."
  [steps places now]
  (loop [open (set places) found {} till (long now) n 32]
    (if (or (empty? open) (<= till 1))
      found
      (let [start (max 1 (- till n))
            there (into {} (mapcat (fn [{:keys [moment from shown to shows]}]
                                     [[from {:moment (dec (long moment)) :looks shown}]
                                      [to {:moment moment :looks shows}]]))
                        (steps (range start till)))
            there (select-keys there open)]
        (recur (reduce disj open (keys there)) (into found there) start (* 2 n))))))

(defn hydrate-generative
  "What the episodes of a working context tell for the steps ahead in thought, by the
  names (`frames/place-ref`) and looks that a `state` of `holon.columns.frames` has now.
  There may be several ways to explain what was lived, and by each the agent may have been
  elsewhere then. So it is told by a `:reading` of the `frames/place-belief`, the likeliest
  if none is given, and is the same by all readings of one way:

  :place-priors     {place p}, how likely the agent is at the places they are of, which
                    for a step is where it began
  :feature-overlay  {:places {place {sense look}} :agent {sense look}}, what the places
                    where a step began or ended showed when the agent was there for the
                    last time before this visit, by the log and not by the episodes, as
                    not each step is one, and what the agent did in the last episode
  :link-priors      {[from {sense look} signal to] p}, where a signal led `from` a place
                    while all senses told that. It is called as in the frame of that place
  :trust            how much all of it counts, which is its share of the blend: one half
                    as long as nothing tells whether it foretells better than the rest
  :provenance       from which episodes each of these is, {.. #{ep-id}}, or for what a
                    place showed when that was, {place moment}. And which episodes are
                    left out: of :unknown-places, :unknown-looks and :unknown-signals
                    that is not known any more, and :this-visit is not over, so the
                    belief has all of that already

  What came so often of n times is as likely as if it had been n + 1 times, and the rest
  is left open. An episode tells in its :payload when the step came and what was sensed,
  {:moment m :before {:shows {sense sensed} :agent {sense sensed}} :shows .. :agent ..}. It
  has to be of the agent whose state it is, as another one's moments are some here as well.
  That agent has learned from it when it was lived, so nothing is learned here."
  ([state context]
   (let [state (frames/in-thought state)]
     (hydrate-generative state (likeliest state) context)))
  ([{:keys [moments] :as state} reading {:keys [entries blend-log-weights]}]
   (let [state (frames/in-thought state)
         own (when reading (frames/own-senses state reading))
         all (as-known state reading (sort-by (juxt :end-tick (comp str :ep-id)) entries))
         told (remove :this-visit? all)
         ids (fn [rows] (into #{} (map :ep-id) rows))
         unknown (fn [& ks] (ids (remove #(every? known? (map % ks)) told)))
         total (fn [rows] (double (reduce + 0.0 (map :weight rows))))
         share (fn [rows of] (* (total rows) (double (context-weight (total of) 1.0))))
         by (fn [f rows] (dissoc (group-by f rows) :unknown))
         places (by :from told)
         given (by (fn [{:keys [from before signal]}]
                     (if (every? known? [from before signal]) [from before signal] :unknown))
                   told)
         links (into {} (for [[link rows] given [to led] (by :to rows)]
                          [(conj link to) [led rows]]))
         there (into #{} (comp (mapcat (juxt :from :to)) (filter known?)) told)
         shown (seen-last (steps-of state reading) there (count moments))
         {had :after :keys [ep-id]} (last told)
         had (if (known? had) (select-keys had own) {})]
     {:place-priors (update-vals places #(share % told))
      :feature-overlay {:places (update-vals shown #(reduce dissoc (:looks %) own))
                        :agent had}
      :link-priors (update-vals links (partial apply share))
      :trust (context-share blend-log-weights)
      :provenance {:place-priors (update-vals places ids)
                   :feature-overlay {:places (update-vals shown :moment)
                                     :agent (if (seq had) #{ep-id} #{})}
                   :link-priors (update-vals links (comp ids first))
                   :unknown-places (unknown :from :to)
                   :unknown-looks (unknown :before :after)
                   :unknown-signals (unknown :signal)
                   :this-visit (ids (filter :this-visit? all))}})))

(defn- as-recalled
  "The hypotheses of one way with what is recalled by it, together as likely as they were."
  [hypotheses {:keys [trust place-priors feature-overlay link-priors]}]
  (let [trust (double (or trust 0.0)) places (:places feature-overlay)
        sum (fn [ps] (double (reduce + 0.0 ps)))
        open (- 1.0 (sum (vals place-priors)))
        recalled (when (some seq [places link-priors])
                   {:recalled {:places places :links link-priors}})
        likely (for [{:keys [place] :as hypothesis} hypotheses]
                 (-> (merge hypothesis recalled)
                     (update :weight * (+ open (double (get place-priors place 0.0))))))
        [was now] (map #(sum (map :weight %)) [hypotheses likely])
        weighed (fn [scale hypotheses]
                  (filter (comp pos? :weight) (map #(update % :weight * scale) hypotheses)))]
    (if (or (zero? trust) (zero? now) (and (empty? place-priors) (nil? recalled)))
      hypotheses
      (concat (weighed (- 1.0 trust) hypotheses) (weighed (/ (* trust was) now) likely)))))

(defn hydrate-belief
  "The `belief` where the agent is (`frames/place-belief`) with what is recalled, for
  `frames/generative-step` to go on from. `hydrate` tells by a `:reading` what that is, as
  #(hydrate-generative state % context) does, with a state that is `frames/in-thought`. It is
  asked once for each way to explain what was lived, so each recalls by its own names. And
  each stays as likely as it was, as what is recalled is no proof of any.

  So much of it as is trusted goes by the places and links that are `:recalled`, and there a
  hypothesis is the likelier the more often what is recalled began at its place. The rest is
  as it was, and so is what has no place. What the agent did then is not taken over, as it
  senses that itself. This is for the belief that a plan starts from, not for one that has
  been through it already."
  [belief hydrate]
  (let [{somewhere true nowhere false} (group-by (comp some? :place) belief)
        ways (vals (group-by #(nth (:reading %) 2) somewhere))
        with (mapv #(as-recalled % (hydrate (:reading (first %)))) ways)]
    (if (every? true? (map identical? ways with))
      belief
      (-> [] (into cat with) (into nowhere)))))
