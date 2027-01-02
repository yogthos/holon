(ns holon.controller
  "A small active-set controller: chooses which experts/nodes run, how many
  internal recurrent sweeps to spend on a hard token, and when persistent
  surprise should allocate new structure (burst growth), all under a compute
  budget.

  A candidate (an expert or a lattice node) carries:
    :id
    :weight       evidence / track record (e.g. a log-score or pool weight)
    :uncertainty  0..1 (predictive uncertainty or expected information gain)
    :cost         0..1 relative compute cost (default 0)
    :code         optional SDR; if a context SDR is passed, its relevance is
                  the overlap with the context (otherwise :relevance, default 1)

  utility = weight * relevance + uncertainty-weight * uncertainty
            - cost-weight * cost

  Selection takes the best candidates above the weight floor up to the active
  set budget. Sweeps scale with uncertainty between 1 and :max-sweeps. The
  growth policy counts consecutive high-surprise steps; after :growth-streak
  of them it recommends allocating structure, if budget remains."
  (:require [holon.mdl :as mdl]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(def defaults
  {:max-experts 4
   :uncertainty-weight 0.35
   :cost-weight 0.25
   :min-utility -1e9
   :max-sweeps 3
   :sweep-threshold 0.35
   :surprise-threshold 0.75
   :growth-streak 3
   :growth-budget 1})

(def ^:private routing-modes #{:symmetric :shared-top1})

(defn make-controller
  ([] (make-controller {}))
  ([overrides]
   (let [c (merge defaults overrides
                  {:surprise-streak 0 :growths 0 :steps 0})]
     (when-not (contains? routing-modes (or (:routing-mode c) :symmetric))
       (throw (ex-info "routing-mode must be :symmetric or :shared-top1"
                       {:routing-mode (:routing-mode c)})))
     c)))

(defn- relevance ^double [candidate context]
  (if (and context (:code candidate))
    (let [a ^longs (:code candidate)
          b ^longs context
          denom (max 1 (max (alength a) (alength b)))]
      (/ (double (sdr/overlap a b)) (double denom)))
    (double (or (:relevance candidate) 1.0))))

(defn utility
  "Utility of one candidate under `controller` for `context` (optional SDR)."
  ^double [{:keys [uncertainty-weight cost-weight]} candidate context]
  (+ (* (double (or (:weight candidate) 0.0)) (relevance candidate context))
     (* (double uncertainty-weight) (double (or (:uncertainty candidate) 0.0)))
     (- (* (double cost-weight) (double (or (:cost candidate) 0.0))))))

(defn- shared-candidate [controller candidates available]
  (let [flagged (sort-by :id (filter :shared? candidates))
        flagged-avail (sort-by :id (filter :shared? available))
        wanted (:shared-id controller)
        ordered (sort-by :id available)]
    (cond
      (seq flagged-avail) (first flagged-avail)
      (seq flagged) nil
      (some? wanted) (first (filter #(= wanted (:id %)) ordered))
      :else (first ordered))))

(defn- rank-utilities [scored]
  (sort (fn [[id1 u1] [id2 u2]]
          (let [c (compare (double u2) (double u1))]
            (if (zero? c) (compare id1 id2) c)))
        scored))

(defn- select-shared-top1 [controller candidates context]
  (let [min-u (double (or (:min-utility controller) -1e9))
        available (vec (filter #(not= false (:available? %)) candidates))
        scored (mapv (fn [c] [(:id c) (utility controller c context)]) available)
        shared (shared-candidate controller candidates available)
        shared-id (when shared (:id shared))
        ranked (rank-utilities
                (filter (fn [[id u]] (and (not= id shared-id)
                                           (>= (double u) min-u)))
                        scored))
        specialist-id (when (seq ranked) (first (first ranked)))
        selected (cond-> (if (some? shared-id) [shared-id] [])
                   (some? specialist-id) (conj specialist-id))]
    {:selected selected
     :utilities (into {} scored)
     :routing-mode :shared-top1
     :shared shared-id
     :specialist specialist-id
     :active-count (count selected)}))

(defn select-experts
  "Choose up to :max-experts candidates by utility, skipping unavailable
  candidates (`:available? false`) and those below :min-utility. Returns
  {:selected [ids...] :utilities {id utility}}.

  With :routing-mode :shared-top1, the active set is one shared/generalist
  expert (candidate with :shared? true, else controller :shared-id, else the
  lowest-id available candidate) plus the single highest-utility available
  specialist above :min-utility. Ties are broken by ascending id. The shared
  candidate runs even below :min-utility, :max-experts is ignored, and the
  result also carries :routing-mode, :shared, :specialist and :active-count."
  [{:keys [max-experts min-utility] :as controller} candidates context]
  (if (= :shared-top1 (or (:routing-mode controller) :symmetric))
    (select-shared-top1 controller candidates context)
    (let [scored (->> candidates
                      (filter #(not= false (:available? %)))
                      (map (fn [c] [(:id c) (utility controller c context)]))
                      (filter (fn [[_ u]] (>= (double u) (double min-utility))))
                      (sort-by (fn [[_ u]] (- (double u))))
                      vec)
          selected (vec (take (long max-experts) (map first scored)))]
      {:selected selected
       :utilities (into {} scored)})))

(defn allocate-sweeps
  "Number of internal sweeps for a token: 1 when uncertainty is at or below
  :sweep-threshold, otherwise scales up to :max-sweeps over uncertainty
  rescaled to (threshold, 1]: crossing the threshold grants a second sweep
  immediately and the bands split (threshold, 1] into (max-sweeps - 1)
  equal parts by ceil, extra = ceil((max-sweeps - 1) * (u - threshold) /
  (1 - threshold)), clamped to [1, max-sweeps]. Threshold is clamped to
  [0, 1] and uncertainty to [0, 1]; threshold 1 yields 1 sweep for every
  uncertainty. max-sweeps 2 therefore yields 2 sweeps for every uncertainty
  above the threshold."
  ^long [{:keys [max-sweeps sweep-threshold]} uncertainty]
  (let [u (Math/min 1.0 (Math/max 0.0 (double (or uncertainty 0.0))))
        ms (long max-sweeps)
        t (Math/min 1.0 (Math/max 0.0 (double (or sweep-threshold 0.0))))]
    (if (or (<= ms 1) (<= u t))
      1
      (let [span (- ms 1)
            scaled (/ (- u t) (- 1.0 t))
            ;; tolerance keeps exact band boundaries (e.g. 0.8 for
            ;; max-sweeps 4, threshold 0.4) in the lower band despite
            ;; floating-point rounding above the integer.
            extra (max 1 (min span (long (Math/ceil (- (* (double span) scaled) 1e-12)))))]
        (max 1 (min ms (+ 1 extra)))))))

(defn note-surprise!
  "Record one step's surprise: a high-surprise step extends the streak, a low
  one resets it. Returns controller'."
  [{:keys [surprise-threshold] :as controller} surprise]
  (let [high? (> (double (or surprise 0.0)) (double surprise-threshold))]
    (-> controller
        (update :steps inc)
        (assoc :surprise-streak (if high? (inc (long (:surprise-streak controller))) 0)))))

(defn mdl-should-grow?
  "KT-MDL growth/split gate (E.19): true when growth budget remains and
  splitting the discrete `symbols` stream (alphabet size `K`) yields positive
  Krichevsky-Trofimov net compression gain. Resistant to stationary high-entropy
  noise where raw surprise streaks fire falsely."
  ([controller symbols K] (mdl-should-grow? controller symbols K {}))
  ([{:keys [growths growth-budget]} symbols K opts]
   (and (< (long growths) (long growth-budget))
        (mdl/kt-mdl-should-grow? symbols K opts))))

(defn- infer-alphabet ^long [syms]
  (inc (long (reduce max 0 (map long syms)))))

(defn- should-grow-streak? [{:keys [growth-streak growth-budget] :as controller}]
  (and (>= (long (:surprise-streak controller)) (long growth-streak))
       (< (long (:growths controller)) (long growth-budget))))

(defn should-grow?
  "Input-adaptive growth gate:
  - 1-arity `[controller]`: true when scalar surprise streak has reached
    `:growth-streak` and growth budget remains.
  - 2-arity `[controller input]`: inspects `input` and chooses automatically:
      * `{:symbols seq :K int :opts map}` or sequential integer symbols ->
        routes to E.19 KT-MDL (`mdl-should-grow?`) to suppress false growth on
        stationary noisy streams.
      * numeric scalar surprise or `{:surprise x}` -> notes surprise and
        evaluates the O(1) scalar surprise-streak gate."
  ([controller] (should-grow-streak? controller))
  ([controller input]
   (cond
     (and (map? input) (contains? input :symbols))
     (let [syms (:symbols input)]
       (mdl-should-grow? controller syms (long (or (:K input) (infer-alphabet syms)))
                         (or (:opts input) {})))

     (sequential? input)
     (and (boolean (seq input))
          (mdl-should-grow? controller input (infer-alphabet input) {}))

     (and (map? input) (contains? input :surprise))
     (should-grow-streak? (note-surprise! controller (:surprise input)))

     (number? input)
     (should-grow-streak? (note-surprise! controller input))

     :else (should-grow-streak? controller))))

(defn grow!
  "Consume one growth budget unit and reset the surprise streak. Does nothing
  once the growth budget is exhausted."
  [{:keys [growths growth-budget] :as controller}]
  (if (< (long growths) (long growth-budget))
    (-> controller
        (update :growths inc)
        (assoc :surprise-streak 0))
    controller))
