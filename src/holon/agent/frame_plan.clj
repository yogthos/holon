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
  place is expected to do the same on every visit. What it teaches gets less."
  (:require [holon.agent.distill :as distill]
            [holon.agent.efe-math :as efe-math]
            [holon.columns.likeness :as likeness]
            [holon.free-energy :as fe]))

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
                     :transition-novelty-weight :modality-weights :cost-weight :costs :root-costs
                     :intrinsic-weight :intrinsic-bonus :gamma :horizon :min-observations]))

(defn- concentrations
  "A function from counts per modality to what is held of the outcomes at a place
  with them, as {modality row}."
  [state model]
  (let [sizes (modality-sizes model)
        strength (double (get-in state [:config :prior-strength]))
        general (into {} (map (fn [[m k]] [m (general-outcomes state m k)])) sizes)
        alphas (fn [counts m]
                 (into [] (map-indexed (fn [o p] (+ (* strength (double p))
                                                    (double (get-in counts [m o] 0)))))
                       (general m)))]
    (fn [counts] (into {} (map (fn [m] [m (alphas counts m)])) (keys sizes)))))

(defn- predictor
  "A function from counts per modality to the expected free energy step of
  arriving at a place with them."
  [rows-of model prefs]
  (let [sizes (modality-sizes model)
        normal (fn [xs] (let [t (reduce + 0.0 xs)] (mapv #(/ (double %) t) xs)))]
    (fn [counts opts]
      (let [rows (rows-of counts)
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

(defn- sweep-once
  "Expected free energy still to come at every place, acting as well as
  possible, after `k` lessons. `cost` is that of arriving, `:unmapped` included,
  and `price` that of each action, wherever it is taken. `fewer` is the result
  for one lesson more, nil if that is all a plan may count. `firm` is a pair of
  such results or nil, see `sweep`."
  [{:keys [places cost teaches price elsewhere gamma]} k fewer firm {:keys [sweeps tolerance]}]
  (loop [i 0 value (or fewer (assoc (update-vals places (constantly elsewhere)) :unmapped elsewhere))]
    (let [gamma (double gamma)
          ;; what arriving teaches is learned now, or left to be learned later
          worth (fn worth
                  (^double [values to] (worth values to to))
                  (^double [[value fewer] to as]
                   (let [idle (+ (double (cost to)) (* gamma (double (value to))))]
                     (if fewer
                       (min idle (+ (- (double (cost to)) (double (get-in teaches [as k])))
                                    (* gamma (double (fewer to)))))
                       idle))))
          values [value fewer]
          ;; a step never taken may lead off the map, see also `split`
          untried-worth (fn ^double [to p]
                          (let [p (double (or p 0.0))]
                            (if (zero? p) (worth values to)
                                (+ (* (- 1.0 p) (double (worth values to)))
                                   (* p (double (worth values :unmapped ::untried)))))))
          value' (reduce-kv
                  (fn [acc k {:keys [next perhaps untried]}]
                    (if (empty? next)
                      acc
                      (assoc acc k (reduce-kv (fn [best a to]
                                                (let [[other p] (when firm (get perhaps a))]
                                                  (min (double best)
                                                       (+ (double (price a))
                                                          (min (double (untried-worth to (get untried a)))
                                                               (if other
                                                                 (+ (* (- 1.0 (double p)) (double (worth firm to)))
                                                                    (* (double p) (double (worth firm other))))
                                                                 Double/POSITIVE_INFINITY))))))
                                              Double/POSITIVE_INFINITY next))))
                  value places)
          change (reduce-kv (fn [m k v] (max (double m) (Math/abs (- (double v) (double (value k))))))
                            0.0 value')]
      (if (or (< change (double tolerance)) (<= (long sweeps) (inc i)))
        value'
        (recur (inc i) value')))))

(defn- sweep
  "Expected free energy still to come at every place, acting as well as possible,
  by how many lessons were counted before. What there is to learn gets less with
  every try, so a plan counts the first lesson of one place, the second one of the
  next, and so on, as if they were tries of the same. It has as many as `teaches`
  tells, and may leave out those that are not worth it.

  Without `firm`, every wall is taken for one. With it, the result of that, a
  plan may try one wall that is in doubt, and all others are walls. What there
  is to learn from trying is learned once: a plan that could try again and
  again would expect to learn it each time."
  [{:keys [tries] :as graph} firm config]
  (loop [k (long tries) values ()]
    (let [values (conj values (sweep-once graph k (first values)
                                          (when firm [(nth firm k) (nth firm (inc k) nil)]) config))]
      (if (zero? k) (vec values) (recur (dec k) values)))))

(defn- mass ^double [belief] (double (reduce + 0.0 (vals belief))))

(defn- split
  "Where `action` leads from the places of `belief`, grouped by what will be
  sensed there, as {look {place probability}}. An action that leads nowhere
  shows what is sensed `now`, whatever the map says of the place. As in
  `sweep`, a step never taken may lead off the map: that is under `::untried`,
  as it does not tell where the agent is. Walls are walls, or `doubted?`."
  [{:keys [places look-at]} belief now action doubted?]
  (let [add (fn [m k to p]
              (if (pos? (double p))
                (let [look (cond (= k to) now (= :unmapped to) to :else (look-at to))]
                  (update-in m [look to] (fnil + 0.0) p))
                m))]
    (reduce-kv (fn [m k p]
                 (let [{:keys [next perhaps untried]} (places k)
                       new (double (get untried action 0.0))
                       m (if (pos? new) (update-in m [::untried :unmapped] (fnil + 0.0) (* (double p) new)) m)
                       p (* (double p) (- 1.0 new))
                       [other doubt] (when doubted? (get perhaps action))
                       doubt (double (or doubt 0.0))]
                   (-> m
                       (add k (get next action k) (* (double p) (- 1.0 doubt)))
                       (add k other (* (double p) doubt)))))
               {} belief)))

(declare still-to-come)

(defn- summed
  "A step and what follows it, given as `acting` does."
  ^double [{:keys [gamma]} [step later]]
  (+ (double step) (* (double gamma) (double later))))

(defn- weighed
  "The sum of `f` over the places of `belief`, each by its probability."
  ^double [f belief]
  (double (reduce-kv (fn [a k p] (+ (double a) (* (double p) (double (f k))))) 0.0 belief)))

(defn- with-group
  "`sums`, a [step later] for each number of lessons counted before, with what it
  comes to if `look` is sensed after an action, at one of the places of `group`.
  `told` is how much of the `total` tells where the agent is. What arriving there
  teaches is learned then, or left to be learned later."
  [{:keys [cost teaches info-weight] :as plan} {:keys [total told steps]} sums [look group]]
  (let [p (/ (mass group) (double total))
        arriving (/ (weighed cost group) (double total))
        tells (if (= ::untried look) 0.0 (* (double info-weight) p (Math/log (/ (mass group) (double told)))))
        lesson (fn [k] (/ (weighed #(get-in teaches [(if (= ::untried look) look %) k]) group) (double total)))
        later (still-to-come plan group look steps)
        with (fn [[step ahead] taught onward]
               [(+ (double step) (- arriving (double taught)) tells) (+ (double ahead) (* p (double onward)))])]
    (into []
          (map-indexed (fn [k sum]
                         (let [idle (with sum 0.0 (nth later k)) fewer (nth later (inc (long k)) nil)]
                           (if fewer
                             (min-key (partial summed plan) idle (with sum (lesson k) fewer))
                             idle))))
          sums)))

(defn- acting
  "Expected free energy of `action`, but for its own price, and of all that
  follows, not discounted yet, as [step later], for an agent that is at one of
  the places of `belief`. There is one for each number of lessons counted before,
  as in `sweep`. What it senses tells some of them apart, and later
  steps can depend on what was told by then. So knowing where it is counts for
  as much as it changes what the agent does. While it learns, it is worth
  something by itself: what is sensed can only go on the map once the place is
  known. An agent that does not learn would only go to look at what makes no
  difference."
  [{:keys [places value firm] :as plan} belief now action ^long steps]
  (let [total (mass belief)
        by (fn [plan doubted?]
             (let [groups (split plan belief now action doubted?) told (- total (mass (::untried groups)))]
               (reduce (partial with-group plan {:total total :told told :steps (dec steps)})
                       (vec (repeat (count value) [0.0 0.0])) groups)))
        walls (by plan false)]
    ;; one wall in doubt may be tried in a plan, and does not have to be, as in
    ;; `sweep`
    (if (and firm (some #(get-in places [% :perhaps action]) (keys belief)))
      (mapv (partial min-key (partial summed plan)) (by (assoc plan :value firm :firm nil) true) walls)
      walls)))

(defn- still-to-come
  "What the best action comes to, its price included. After `steps` more, or
  once it is settled where the agent is, every place counts by what the map
  says of it. As in `sweep`, by how many lessons were counted before."
  [{:keys [value price actions] :as plan} belief now ^long steps]
  (if (or (< steps 1) (= 1 (count belief)))
    (mapv #(/ (weighed % belief) (mass belief)) value)
    (apply mapv min (map (fn [action] (mapv #(+ (double (price action)) (summed plan %)) (acting plan belief now action steps)))
                         actions))))

(defn- lessons-at
  "What arriving at every place teaches at the first try, at the second, and so on,
  with `rows` of outcomes there and `unknown` where nothing is known. Going where
  the map ends teaches what is there, too: as much as one does not know what a place
  will look like. That is novelty of the map, as there is novelty of outcomes. A
  step that was taken once is known, a place off the map is always another one."
  [places rows unknown look-at curious]
  (let [lessons (memoize (fn [rows] (mapv #(* (double curious) (double %))
                                          (apply mapv + (map efe-math/dirichlet-lessons (vals rows))))))
        looks (conj (vals (frequencies (map look-at (keys places)))) 1)
        n (double (reduce + looks))
        unseen (* (double curious) (fe/entropy (map #(/ (double %) n) looks)))]
    (assoc (update-vals places (comp lessons rows))
           :unmapped (mapv #(+ unseen (double %)) (lessons unknown))
           ::untried (update (lessons unknown) 0 + unseen))))

(defn outlook
  "For every action of `chart` (see `frame-tracker/chart`) what it leads to,
  as `:actions` {action {:step expected-free-energy-step :ahead value}}, and as
  `:here` the value of staying. `action-index` turns an action into its number
  in `model`. nil without a chart, or if preferences change on the way.

  `:ahead` is not discounted yet. If the agent may be at several places,
  `:step` is that of the likeliest. What makes it right for all of them
  together, and what is learned about the map on the way, is its `:map-term`
  (see `acting`)."
  [state {:keys [here places] :as chart} model opts action-index]
  (let [likeliest (when chart (key (apply max-key val here)))]
    (when (and chart (seq (:next (places likeliest)))
               (not (efe-math/dynamic-preferences? opts)))
      (let [prefs (:preferences opts)
            opts (step-options opts)
            ;; what an action itself costs belongs to the action, not the place
            plain (dissoc opts :costs :intrinsic-bonus)
            price (into {} (map (juxt identity #(efe-math/action-price opts (action-index %))))
                        (into #{} (mapcat (comp keys :next)) (vals places)))
            look-at (memoize (fn [k] (let [sensed (:sensed (places k))] (or (look-of state sensed) sensed))))
            counts-of (memoize (fn [sensed] (get-in state [:looks (look-of state sensed) :counts])))
            rows-of (concentrations state model)
            predict (predictor rows-of model prefs)
            curious (double (or (:parameter-novelty-weight opts) efe-math/default-parameter-novelty-weight))
            arriving (memoize (fn [counts] (total (predict counts (merge plain efe-math/no-parameter-learning)))))
            cost (assoc (update-vals places #(arriving (counts-of (:sensed %))))
                        :unmapped (arriving nil))
            teaches (when-not (zero? curious)
                      (lessons-at places (comp rows-of counts-of :sensed) (rows-of nil) look-at curious))
            gamma (double (or (:gamma opts) efe-math/default-gamma))
            ;; once nothing is left to learn, off the map is as anywhere, and
            ;; one has to act there too
            elsewhere (/ (+ (double (cost :unmapped)) (double (reduce min (vals price)))) (- 1.0 (min gamma 0.999)))
            graph {:places places :cost cost :teaches teaches :tries (if teaches efe-math/most-lessons 0)
                   :price price :elsewhere elsewhere :gamma gamma}
            firm (sweep graph nil (:config state))
            value (sweep graph firm (:config state))
            here (into {} (filter (comp pos? val)) here)
            actions (keys (:next (places likeliest)))
            plan {:places places :cost cost :teaches teaches :price price :value value :firm firm :gamma gamma :actions actions
                  :look-at look-at
                  :info-weight (if (zero? curious)
                                 0.0
                                 (double (or (:info-gain-weight opts) 1.0)))}
            now (if-let [sensed (:sensed chart)] (or (look-of state sensed) sensed) (look-at likeliest))
            steps (long (:unsure-steps (:config state)))]
        {:here (first (still-to-come plan here now 0))
         :actions
         (into {}
               (map (fn [[action to]]
                      (let [a (action-index action)
                            [step later] (first (acting plan here now action steps))
                            counts (when-not (= :unmapped to) (counts-of (:sensed (places to))))
                            on-the-map (- (double step) (total (predict counts plain)))]
                        [a {:step (-> (predict counts
                                               (efe-math/root-options (assoc opts :action a) a))
                                      (assoc-in [:terms :map-term] on-the-map)
                                      (update-in [:terms :total-efe] + on-the-map))
                            :ahead later}])))
               (:next (places likeliest)))}))))
