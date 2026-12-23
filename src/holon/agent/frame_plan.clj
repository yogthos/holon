(ns holon.agent.frame-plan
  "Looks ahead on the map of the current reference frame.

  The state table of the action model only knows places the agent acted in,
  action by action. The map knows where every action leads, also where it was
  never tried. So the map predicts what comes next, and what was experienced
  wherever something looked the same says what it will do to the agent. Both go
  into the same expected free energy as any other prediction: risk and
  ambiguity under the current needs, less what there is to learn.

  Values are found by sweeping backwards over the map (Paul et al. 2023,
  arXiv:2307.00504), which costs places x actions per sweep. Places off the
  map count as an average place that nothing is known about, so that going to
  look is worth something, and more so if nothing better is known.

  What a sensation leads to is counted per look, not per place. That applies
  at once to a new place that looks the same, and it is wrong where the same
  look leads to different things.

  Limits: preferences stay as they are now during the whole look-ahead, and a
  place is expected to do the same on every visit."
  (:require [holon.agent.efe-math :as efe-math]))

(set! *unchecked-math* true)

(def defaults
  {:looks 512        ; how many kinds of sensation to keep outcomes for
   :fit 0.8          ; overlap that makes two sensations the same kind
   :prior-strength 1.0
   :sweeps 200 :tolerance 1.0e-6})

(defn make-outcomes
  ([] (make-outcomes {}))
  ([opts] {:config (merge defaults opts) :looks {}}))

(defn- look-of
  "The known look that is most like `sensed`, or nil."
  [{:keys [looks config]} sensed]
  (if (contains? looks sensed)
    sensed
    (let [now (set sensed)
          shared (fn [look] (count (filter now look)))
          best (when (seq looks) (apply max-key shared (keys looks)))]
      (when (and best (seq sensed)
                 (<= (* (double (:fit config)) (max (count best) (count sensed)))
                     (shared best)))
        best))))

(defn- modality-outcomes
  "An outcome as {modality index}. A flat one has a single modality."
  [outcome]
  (if (map? outcome) outcome {:flat outcome}))

(defn observe
  "An action led to `sensed` with `outcome`, as the action model counts it."
  [{:keys [looks config] :as state} sensed outcome]
  (if (or (nil? outcome) (empty? sensed))
    state
    (let [sensed (vec sensed)
          look (or (look-of state sensed) sensed)
          total (fn [[_ {:keys [visits]}]] visits)
          looks (if (and (not (contains? looks look)) (<= (long (:looks config)) (count looks)))
                  (dissoc looks (key (apply min-key total looks)))
                  looks)]
      (assoc state :looks
             (reduce-kv (fn [ls modality o] (update-in ls [look :counts modality o] (fnil inc 0)))
                        (update-in looks [look :visits] (fnil inc 0))
                        (modality-outcomes outcome))))))

(defn- modality-sizes [model]
  (if (= :factored (:mode model))
    (into {} (map (juxt :id (comp long :K))) (:modalities model))
    {:flat (long (:outcomes model))}))

(defn- general-outcomes
  "What to expect of something never met: the average over all looks. Every
  look counts once, however often it was seen."
  [{:keys [looks]} modality size]
  (let [rows (keep #(get-in % [:counts modality]) (vals looks))
        start (vec (repeat size (/ 1.0 (double size))))
        sum (reduce (fn [acc row]
                      (let [n (double (reduce + 0 (vals row)))]
                        (reduce-kv (fn [acc o c] (update acc o + (/ (double c) n))) acc row)))
                    start rows)]
    (mapv #(/ (double %) (inc (count rows))) sum)))

(defn- step-options [opts]
  (select-keys opts [:beta :risk-weight :info-gain-weight :parameter-novelty-weight
                     :transition-novelty-weight :modality-weights :cost-weight :costs
                     :intrinsic-weight :intrinsic-bonus :gamma :horizon :min-observations]))

(defn- predictor
  "A function from counts per modality to the expected free energy step of
  arriving at a place with them."
  [state model prefs]
  (let [sizes (modality-sizes model)
        strength (double (get-in state [:config :prior-strength]))
        general (into {} (map (fn [[m k]] [m (general-outcomes state m k)])) sizes)
        alphas (fn [counts m]
                 (into [] (map-indexed (fn [o p] (+ (* strength (double p))
                                                    (double (get-in counts [m o] 0)))))
                       (general m)))
        normal (fn [xs] (let [t (reduce + 0.0 xs)] (mapv #(/ (double %) t) xs)))]
    (fn [counts opts]
      (let [rows (into {} (map (fn [m] [m (alphas counts m)])) (keys sizes))
            probs (update-vals rows normal)
            novelty (update-vals rows efe-math/dirichlet-novelty)
            base {:states 1 :state-index 0 :next-state-belief [1.0]
                  :action (:action opts 0)}]
        (if (contains? sizes :flat)
          (efe-math/step-efe-predictive
           (assoc base :outcomes (:flat sizes) :outcome-probs (:flat probs)
                  :parameter-novelty (:flat novelty))
           prefs opts)
          (efe-math/step-efe-factored-predictive
           (assoc base :modalities (:modalities model)
                  :modality-outcome-probs probs :modality-parameter-novelty novelty)
           prefs opts))))))

(defn- total ^double [step] (double (get-in step [:terms :total-efe])))

(defn- sweep
  "Expected free energy still to come at every place, acting as well as
  possible. `cost` is that of arriving, `:unmapped` included."
  [places cost ^double elsewhere ^double gamma {:keys [sweeps tolerance]}]
  (loop [i 0 value (assoc (update-vals places (constantly elsewhere)) :unmapped elsewhere)]
    (let [value' (reduce-kv
                  (fn [acc k {:keys [next]}]
                    (if (empty? next)
                      acc
                      (assoc acc k (reduce (fn [best to]
                                             (min (double best)
                                                  (+ (double (cost to))
                                                     (* gamma (double (value to))))))
                                           Double/POSITIVE_INFINITY (vals next)))))
                  value places)
          change (reduce-kv (fn [m k v] (max (double m) (Math/abs (- (double v) (double (value k))))))
                            0.0 value')]
      (if (or (< change (double tolerance)) (<= (long sweeps) (inc i)))
        value'
        (recur (inc i) value')))))

(defn outlook
  "For every action of `chart` (see `frame-tracker/chart`) what it leads to,
  as `:actions` {action {:step expected-free-energy-step :ahead value}}, and as
  `:here` the value of staying. `action-index` turns an action into its number
  in `model`. nil without a chart, or if preferences change on the way.

  If the agent may be at several places, `:step` is that of the likeliest, and
  `:ahead` makes the sum right for the average over all of them. That does not
  credit an action with telling the places apart."
  [state {:keys [here places] :as chart} model opts action-index]
  (let [likeliest (when chart (key (apply max-key val here)))]
    (when (and chart (seq (:next (places likeliest)))
               (not (efe-math/dynamic-preferences? opts)))
      (let [prefs (:preferences opts)
            opts (step-options opts)
            ;; what an action itself costs belongs to the action, not the place
            plain (dissoc opts :costs :intrinsic-bonus)
            predict (predictor state model prefs)
            counts-of (memoize (fn [sensed] (get-in state [:looks (look-of state sensed) :counts])))
            arriving (memoize (fn [counts] (total (predict counts plain))))
            cost (assoc (update-vals places #(arriving (counts-of (:sensed %))))
                        :unmapped (arriving nil))
            gamma (double (or (:gamma opts) efe-math/default-gamma))
            ;; once nothing is left to learn, off the map is as anywhere
            average (total (predict nil (merge plain efe-math/no-parameter-learning)))
            elsewhere (/ average (- 1.0 (min gamma 0.999)))
            value (sweep places cost elsewhere gamma (:config state))
            expect (fn [f] (reduce-kv (fn [acc k p] (+ (double acc) (* (double p) (double (f k)))))
                                      0.0 here))]
        {:here (expect value)
         :actions
         (into {}
               (map (fn [[action to]]
                      (let [a (action-index action)
                            rest-of (fn [k]
                                      (let [to (get-in places [k :next action])]
                                        (+ (double (value to))
                                           (/ (- (double (cost to))
                                                 (double (cost (get-in places [likeliest :next action]))))
                                              gamma))))]
                        [a {:step (predict (when-not (= :unmapped to) (counts-of (:sensed (places to))))
                                           (assoc opts :action a))
                            :ahead (expect rest-of)}])))
               (:next (places likeliest)))}))))
