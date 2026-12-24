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
  map count as an average place that nothing is known about. Going to look is
  worth what it teaches: what is there, and what it does to the agent.

  What a sensation leads to is counted per look, not per place. That applies
  at once to a new place that looks the same, and it is wrong where the same
  look leads to different things. Looks that are only alike are taken for one
  as long as they lead to the same.

  Limits: preferences stay as they are now during the whole look-ahead, and a
  place is expected to do the same on every visit."
  (:require [holon.agent.distill :as distill]
            [holon.agent.efe-math :as efe-math]
            [holon.columns.likeness :as likeness]))

(set! *unchecked-math* true)

(def defaults
  {:looks 512        ; how many kinds of sensation to keep outcomes for
   :fit 0.8          ; overlap that makes two sensations the same kind
   :prior-strength 1.0
   :unsure-steps 4   ; steps planned on what the agent will know by then
   :sweeps 200 :tolerance 1.0e-6})

(defn make-outcomes
  ([] (make-outcomes {}))
  ([opts] {:config (merge defaults opts) :looks {}}))

(defn- look-of
  "The known look that is most like `sensed`, or nil."
  [{:keys [looks config]} sensed]
  (if (contains? looks sensed)
    sensed
    (when (and (seq looks) (seq sensed))
      (let [telling (likeness/weights (update-vals looks :visits))
            alike (fn [look] (min (likeness/share telling look sensed)
                                  (likeness/share telling sensed look)))
            best (apply max-key alike (keys looks))]
        (when (<= (double (:fit config)) (double (alike best))) best)))))

(defn- modality-outcomes
  "An outcome as {modality index}. A flat one has a single modality."
  [outcome]
  (if (map? outcome) outcome {:flat outcome}))

(defn- same-kind?
  "Whether `outcome` is better explained as one more of what `counts` tells
  than as something else."
  [counts outcome]
  (>= 0.0 (double (reduce-kv (fn [acc modality o]
                               (let [known (get counts modality {})
                                     kinds (inc (long (reduce max (long o) (keys known))))]
                                 (+ (double acc) (distill/apart known {o 1} kinds))))
                             0.0 outcome))))

(defn observe
  "An action led to `sensed` with `outcome`, as the action model counts it."
  [{:keys [looks config] :as state} sensed outcome]
  (if (or (nil? outcome) (empty? sensed))
    state
    (let [sensed (vec sensed)
          outcome (modality-outcomes outcome)
          alike (look-of state sensed)
          look (if (and alike (or (= alike sensed) (same-kind? (:counts (looks alike)) outcome)))
                 alike
                 sensed)
          total (fn [[_ {:keys [visits]}]] visits)
          looks (if (and (not (contains? looks look)) (<= (long (:looks config)) (count looks)))
                  (dissoc looks (key (apply min-key total looks)))
                  looks)]
      (assoc state :looks
             (reduce-kv (fn [ls modality o] (update-in ls [look :counts modality o] (fnil inc 0)))
                        (update-in looks [look :visits] (fnil inc 0))
                        outcome)))))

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
  possible. `cost` is that of arriving, `:unmapped` included.

  Without `firm`, every wall is taken for one. With it, the result of that, a
  plan may try one wall that is in doubt, and all others are walls. What there
  is to learn from trying is learned once: a plan that could try again and
  again would expect to learn it each time."
  [places cost ^double elsewhere ^double gamma firm {:keys [sweeps tolerance]}]
  (loop [i 0 value (assoc (update-vals places (constantly elsewhere)) :unmapped elsewhere)]
    (let [worth (fn ^double [value to] (+ (double (cost to)) (* gamma (double (value to)))))
          ;; A step never taken may lead off the map. That is part of what a
          ;; place is worth, but not of `split`: there it would count as finding
          ;; out where the agent is, with every such step anew
          untried-worth (fn ^double [value to p]
                          (let [p (double (or p 0.0))]
                            (if (zero? p) (worth value to)
                                (+ (* (- 1.0 p) (double (worth value to))) (* p (double (worth value :unmapped)))))))
          value' (reduce-kv
                  (fn [acc k {:keys [next perhaps untried]}]
                    (if (empty? next)
                      acc
                      (assoc acc k (reduce-kv (fn [best a to]
                                                (let [[other p] (when firm (get perhaps a))]
                                                  (min (double best) (double (untried-worth value to (get untried a)))
                                                       (if other
                                                         (+ (* (- 1.0 (double p)) (double (worth firm to)))
                                                            (* (double p) (double (worth firm other))))
                                                         Double/POSITIVE_INFINITY))))
                                              Double/POSITIVE_INFINITY next))))
                  value places)
          change (reduce-kv (fn [m k v] (max (double m) (Math/abs (- (double v) (double (value k))))))
                            0.0 value')]
      (if (or (< change (double tolerance)) (<= (long sweeps) (inc i)))
        value'
        (recur (inc i) value')))))

(defn- entropy ^double [ps]
  (- (double (reduce + 0.0 (map (fn [p] (let [p (double p)] (if (pos? p) (* p (Math/log p)) 0.0))) ps)))))

(defn- mass ^double [belief] (double (reduce + 0.0 (vals belief))))

(defn- split
  "Where `action` leads from the places of `belief`, grouped by what will be
  sensed there, as {look {place probability}}. An action that leads nowhere
  shows what is sensed `now`, whatever the map says of the place."
  [{:keys [places look-at firm]} belief now action]
  (let [add (fn [m k to p]
              (if (pos? (double p))
                (let [look (cond (= k to) now (= :unmapped to) to :else (look-at to))]
                  (update-in m [look to] (fnil + 0.0) p))
                m))]
    (reduce-kv (fn [m k p]
                 (let [{:keys [next perhaps]} (places k)
                       [other doubt] (when firm (get perhaps action))
                       doubt (double (or doubt 0.0))]
                   (-> m
                       (add k (get next action k) (* (double p) (- 1.0 doubt)))
                       (add k other (* (double p) doubt)))))
               {} belief)))

(declare still-to-come)

(defn- acting
  "Expected free energy of `action` and all that follows, for an agent that is
  at one of the places of `belief`. What it senses tells some of them apart,
  and later steps can depend on what was told by then. So knowing where it is
  counts for as much as it changes what the agent does. While it learns, it is
  worth something by itself: what is sensed can only go on the map once the
  place is known. An agent that does not learn would only go to look at what
  makes no difference."
  ^double [{:keys [cost gamma info-weight] :as plan} belief now action ^long steps]
  (let [groups (split plan belief now action)
        total (mass belief)
        ;; one wall in doubt is tried in a plan, see `sweep`
        plan (if (and (:firm plan) (some #(get-in plan [:places % :perhaps action]) (keys belief)))
               (assoc plan :value (:firm plan) :firm nil)
               plan)]
    (reduce (fn [acc [look group]]
              (let [p (/ (mass group) total)]
                (+ (double acc)
                   (/ (double (reduce-kv (fn [a to q] (+ (double a) (* (double q) (double (cost to))))) 0.0 group)) total)
                   (* (double info-weight) p (Math/log p))
                   (* (double gamma) p (double (still-to-come plan group look (dec steps)))))))
            0.0 groups)))

(defn- still-to-come
  "The same for the best action. After `steps` more, or once it is settled
  where the agent is, every place counts by what the map says of it."
  ^double [{:keys [value actions] :as plan} belief now ^long steps]
  (if (or (< steps 1) (= 1 (count belief)))
    (/ (double (reduce-kv (fn [a k p] (+ (double a) (* (double p) (double (value k))))) 0.0 belief)) (mass belief))
    (double (reduce min (map #(acting plan belief now % steps) actions)))))

(defn- with-connected
  "The places of a chart, and those that are there once a frame connected to
  one of them was led on, as a door that was opened. Such a place has the key
  [place thing at]. A plan may lead one of these frames after the other, and
  takes the last one it led to stay as it is, so there are as many more
  places as those frames have, and not as there are ways to combine them."
  [places]
  (let [things (reduce (fn [m {{:keys [thing now at]} :stands}] (if thing (update m thing (fnil into (sorted-set)) (remove #{now}) (keys at)) m))
                       {} (vals places))
        led (fn [k {:keys [thing at]} from by size now]
              (let [to (mod (+ (long from) (long by)) (long size))]
                (cond (= to now) k (contains? at to) [k thing to] :else :unmapped)))
        on (fn [next k {:keys [thing now leads size] :as stands} from]
             (reduce-kv (fn [m action by] (assoc m action (led k stands from by size now))) next (if thing leads {})))]
    (if (empty? things)
      places
      (into (reduce-kv (fn [m k {:keys [stands]}] (cond-> m stands (update-in [k :next] on k stands (:now stands)))) places places)
            (for [[thing ats] things at ats [k {:keys [stands] :as place}] places
                  :let [mine? (= thing (:thing stands)) known (get-in stands [:at at])
                        there (fn [to] (if (= :unmapped to) to [to thing at]))]
                  :when (or known (not mine?))]
              [[k thing at]
               (if mine?
                 (assoc place :sensed (:sensed known) :next (on (update-vals (:next known) there) k stands at)
                        :perhaps (update-vals (:perhaps known) (fn [[to p]] [(there to) p])))
                 (-> (update place :next #(on (update-vals % there) k stands (:now stands)))
                     (update :perhaps update-vals (fn [[to p]] [(there to) p]))))])))))

(defn outlook
  "For every action of `chart` (see `frame-tracker/chart`) what it leads to,
  as `:actions` {action {:step expected-free-energy-step :ahead value}}, and as
  `:here` the value of staying. `action-index` turns an action into its number
  in `model`. nil without a chart, or if preferences change on the way.

  If the agent may be at several places, `:step` is that of the likeliest, and
  `:ahead` makes the sum right for all of them together (see `acting`)."
  [state {:keys [here places] :as chart} model opts action-index]
  (let [places (some-> places with-connected)
        likeliest (when chart (key (apply max-key val here)))]
    (when (and chart (seq (:next (places likeliest)))
               (not (efe-math/dynamic-preferences? opts)))
      (let [prefs (:preferences opts)
            opts (step-options opts)
            ;; what an action itself costs belongs to the action, not the place
            plain (dissoc opts :costs :intrinsic-bonus)
            predict (predictor state model prefs)
            counts-of (memoize (fn [sensed] (get-in state [:looks (look-of state sensed) :counts])))
            arriving (memoize (fn [counts] (total (predict counts plain))))
            look-at (memoize (fn [k] (let [sensed (:sensed (places k))] (or (look-of state sensed) sensed))))
            ;; Going where the map ends teaches what is there: as much as one
            ;; does not know what a place will look like. That is novelty of
            ;; the map, as there is novelty of outcomes.
            unseen (let [looks (conj (vals (frequencies (map look-at (keys places)))) 1)
                         n (double (reduce + looks))]
                     (* (double (or (:parameter-novelty-weight opts) 1.0))
                        (entropy (map #(/ (double %) n) looks))))
            met (assoc (update-vals places #(arriving (counts-of (:sensed %))))
                       :unmapped (arriving nil))
            cost (update met :unmapped #(- (double %) unseen))
            gamma (double (or (:gamma opts) efe-math/default-gamma))
            ;; once nothing is left to learn, off the map is as anywhere
            average (total (predict nil (merge plain efe-math/no-parameter-learning)))
            elsewhere (/ average (- 1.0 (min gamma 0.999)))
            firm (sweep places cost elsewhere gamma nil (:config state))
            value (sweep places cost elsewhere gamma firm (:config state))
            here (into {} (filter (comp pos? val)) here)
            actions (keys (:next (places likeliest)))
            plan {:places places :cost cost :value value :firm firm :gamma gamma :actions actions
                  :look-at look-at
                  :info-weight (if (zero? (double (or (:parameter-novelty-weight opts) 1.0)))
                                 0.0
                                 (double (or (:info-gain-weight opts) 1.0)))}
            now (if-let [sensed (:sensed chart)] (or (look-of state sensed) sensed) (look-at likeliest))
            steps (long (:unsure-steps (:config state)))]
        {:here (still-to-come plan here now 0)
         :actions
         (into {}
               (map (fn [[action to]]
                      (let [a (action-index action)]
                        [a {:step (predict (when-not (= :unmapped to) (counts-of (:sensed (places to))))
                                           (assoc opts :action a))
                            :ahead (/ (- (acting plan here now action steps) (double (met to))) gamma)}])))
               (:next (places likeliest)))}))))
