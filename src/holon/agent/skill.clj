(ns holon.agent.skill
  "Short-term outcomes for sparse cues and discrete actions. One learner per
  outcome of interest. Training mutates the learner; prediction and snapshot
  are read-only. Opt-in and domain-generic: callers supply cue IDs, action
  indices and outcome signals. See docs/SHORT-TERM-SKILLS.md."
  (:require [holon.rng :as rng]))

(def schema-version 1)

(defn- finite?
  [x]
  (and (number? x)
       (let [d (double x)]
         (and (= d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn- valid-positive-ints? [xs]
  (every? #(and (integer? %) (pos? (long %))) xs))

(defn- valid-memory? [m]
  (or (nil? m) (and (integer? m) (pos? (long m)))))

(defn- valid-params? [{:keys [width actions mode horizon memory prior minimum]}]
  (and (valid-positive-ints? [width actions horizon minimum])
       (#{:event :lags} mode)
       (>= (long actions) 2)
       (finite? prior) (>= (double prior) 0.0)
       (valid-memory? memory)))

(defn- validate-skill!
  [{:keys [width actions mode prior delay lags] :as cfg}]
  (when-not (valid-params? cfg)
    (throw (ex-info "Invalid skill parameters"
                    {:width width :actions actions :mode mode})))
  (when-not (or (nil? delay) (and (integer? delay) (<= 0 (long delay) (dec (long lags)))))
    (throw (ex-info "Invalid skill delay" {:delay delay :lags lags}))))

(defn make-skill
  "Create a table for integer cues in [0,width) and actions in [0,actions).
  :event measures any positive outcome over a complete window. :lags
  estimates signed outcomes separately at each delay. Optional :memory caps
  the effective sample count for moving averages. :prior shrinks estimates
  toward zero for rarely tried actions. :minimum is the per-action sample
  count required before a cue contributes a prediction."
  [width actions opts]
  (let [opts (merge {:mode :event :horizon 8 :prior 0.0 :minimum 1} opts)
        lags (if (= :event (:mode opts)) 1 (long (:horizon opts)))
        cfg (assoc opts :width width :actions actions :lags lags
                   :n (* (long width) (long actions) lags))]
    (validate-skill! cfg)
    (cond-> {:schema-version schema-version
             :kind :short-term-skill
             :width (long width) :actions (long actions) :mode (:mode cfg)
             :horizon (long (:horizon cfg)) :lags lags
             :memory (:memory cfg) :prior (double (:prior cfg))
             :minimum (long (:minimum cfg))
             :counts (long-array (:n cfg)) :means (double-array (:n cfg))
             :pending (atom [])}
      (some? (:delay cfg)) (assoc :delay (long (:delay cfg))))))

(defn- inputs [skill cues]
  (let [bits (vec (distinct (vec cues)))]
    (when-not (every? #(and (integer? %) (<= 0 (long %)) (< (long %) (:width skill))) bits)
      (throw (ex-info "Cue outside skill table" {:cues bits})))
    bits))

(defn end-episode!
  "Drop incomplete windows. Preserve all completed evidence."
  [skill]
  (reset! (:pending skill) [])
  skill)

(defn- add! [skill [bits action lag value]]
  (let [{:keys [actions lags memory counts means]} skill]
    (doseq [bit bits]
      (let [i (+ (* (+ (* (long bit) (long actions)) (long action)) (long lags)) (long lag))
            n (inc (aget ^longs counts i))
            m (aget ^doubles means i)
            denom (if memory (min n (long memory)) n)]
        (aset ^longs counts i n)
        (aset ^doubles means i (+ m (/ (- (double value) m) (double denom))))))))

(defn- event-window [skill recent]
  (let [[bits move] (first recent)]
    (add! skill [bits move 0 (if (some #(pos? (double (nth % 2))) recent) 1.0 0.0)])))

(defn observe!
  "Call once per decision, with cues from before the move, the actual
  action and the signal received immediately after it. Use 0 for silence.
  Empty cues still advance time. Call end-episode! after the terminal step."
  [skill cues action signal]
  (let [{:keys [mode horizon actions pending]} skill]
    (when-not (and (integer? action) (<= 0 (long action)) (< (long action) (long actions))
                   (finite? signal))
      (throw (ex-info "Invalid move or signal" {:action action :signal signal})))
    (let [recent (conj @pending [(inputs skill cues) (long action) (double signal)])
          n (count recent)]
      (if (= mode :event)
        (when (= n (long horizon)) (event-window skill recent))
        (dotimes [lag n]
          (let [[bits move] (nth recent (- n lag 1))]
            (add! skill [bits move lag signal]))))
      (reset! pending (if (= n (long horizon)) (into [] (rest recent)) recent))))
  skill)

(defn- cue-eligible? [skill counts offset]
  (let [{:keys [actions lags minimum]} skill]
    (every? #(>= (aget counts (+ offset (* (long %) lags))) minimum)
            (range actions))))

(defn- accumulate-cue! [skill sums offset]
  (let [{:keys [actions lags prior ^longs counts ^doubles means]} skill]
    (dotimes [a actions]
      (let [idx (+ offset (* a lags))
            n (aget counts idx)
            est (* (aget means idx) (/ (double n) (+ (double n) prior)))]
        (aset ^doubles sums a (+ (aget ^doubles sums a) est))))))

(defn- best-estimate [best est]
  (if (and est (or (nil? best)
                   (> (double (:spread est)) (double (:spread best)))))
    est best))

(defn- lag-estimates [skill bits lag]
  (let [actions (long (:actions skill))
        lags (long (:lags skill))
        ^longs counts (:counts skill)
        [used sums]
        (reduce (fn [[used sums] bit]
                  (let [offset (+ (* (long bit) actions lags) lag)]
                    (if (cue-eligible? skill counts offset)
                      (do (accumulate-cue! skill sums offset)
                          [(inc used) sums])
                      [used sums])))
                [0 (double-array actions)] bits)]
    (when (pos? used)
      (let [scores (mapv #(/ (aget sums %) (double used)) (range actions))]
        {:lag lag
         :scores scores
         :spread (- (apply max scores) (apply min scores))}))))

(defn- best-lag-estimate [skill bits lo hi]
  (loop [lag lo best nil]
    (if (>= lag hi)
      best
      (recur (inc lag)
             (best-estimate best (lag-estimates skill bits lag))))))

(defn predict
  "Average eligible active cue tables at each eligible delay. Select the
  delay with the largest best-to-worst difference, preferring earlier ties.
  Returns nil when no cue has enough examples for every action."
  [skill cues]
  (let [bits (inputs skill cues)
        lags (long (:lags skill))
        delay (:delay skill)
        lo (if (nil? delay) 0 (long delay))
        hi (if (nil? delay) lags (inc lo))]
    (when (< lo hi)
      (best-lag-estimate skill bits lo hi))))

(defn calibrate
  "After exploratory play, fix the delay for future predictions. Pool
  squared action contrasts over cues, weighted by the least sampled
  action. Prefer the earliest delay with at least half the peak evidence.
  No evidence falls back to immediate feedback. Shares the training arrays."
  [skill]
  (let [{:keys [actions width counts lags mode]} skill]
    (when-not (= mode :lags)
      (throw (ex-info "Delay calibration requires signed outcomes" {})))
    (let [evidence
          (mapv (fn [lag]
                  (let [probe (assoc skill :delay lag)]
                    (reduce + 0.0
                            (for [bit (range width)
                                  :let [spread (:spread (predict probe [bit]))]
                                  :when spread]
                              (let [base (+ lag (* bit actions lags))
                                    n (apply min (for [a (range actions)]
                                                   (aget ^longs counts (+ base (* a lags)))))]
                                (* n spread spread))))))
                (range lags))
          peak (apply max evidence)
          cutoff (* 0.5 peak)]
      (assoc skill :delay (long (or (first (keep-indexed #(when (>= %2 cutoff) %1) evidence)) 0))))))

(defn recommend
  "Return the lowest-index best action, or nil for missing or flat evidence."
  [skill cues]
  (let [{:keys [spread scores]} (predict skill cues)]
    (when (and spread (pos? (double spread)))
      (first (keep-indexed #(when (= %2 (apply max scores)) %1) scores)))))

(defn- distribution [scores epsilon]
  (when-not (and (finite? epsilon) (<= 0.0 (double epsilon) 1.0))
    (throw (ex-info "Invalid exploration rate" {:epsilon epsilon})))
  (let [actions (count scores)
        high (apply max scores)
        n (count (filter #(= % high) scores))]
    (mapv #(+ (/ (double epsilon) actions)
              (if (= high %) (/ (- 1.0 (double epsilon)) n) 0.0)) scores)))

(defn probabilities
  "Uniform fallback for unseen cues and tied winners. Mix in exploration."
  [{:keys [actions] :as skill} cues epsilon]
  (distribution (or (:scores (predict skill cues)) (vec (repeat (long actions) 0.0))) epsilon))

(defn arbitrate
  "Choose among moves using current priorities and learned outcomes.
  Provide [skill weight] pairs with compatible action IDs, cue IDs and
  outcome scales. Unavailable predictions contribute no preference.
  Changing priorities does not require retraining."
  [weighted cues epsilon]
  (let [n (:actions (ffirst weighted))]
    (when-not (and n (every? (fn [[model weight]]
                               (and (= n (:actions model)) (finite? weight)
                                    (not (neg? (double weight)))))
                             weighted))
      (throw (ex-info "Expected compatible skills and nonnegative priorities" {})))
    (distribution
     (reduce (fn [scores [model weight]]
               (if-let [values (:scores (predict model cues))]
                 (mapv #(+ %1 (* (double weight) %2)) scores values)
                 scores))
             (vec (repeat (long n) 0.0)) weighted)
     epsilon)))

(defn sample
  "Draw one action from probabilities using one uniform draw."
  [probs random]
  (let [u (rng/next-double! random)]
    (loop [i 0 acc 0.0]
      (let [v (+ acc (double (nth probs i)))]
        (if (or (< u v) (= i (dec (count probs)))) i (recur (inc i) v))))))

(defn snapshot
  "Return an independent EDN-safe snapshot of a skill learner. Primitive
  arrays are converted to vectors and pending windows are copied."
  [skill]
  {:schema-version schema-version
   :kind :short-term-skill
   :width (long (:width skill))
   :actions (long (:actions skill))
   :mode (:mode skill)
   :horizon (long (:horizon skill))
   :lags (long (:lags skill))
   :memory (:memory skill)
   :prior (double (:prior skill))
   :minimum (long (:minimum skill))
   :delay (:delay skill)
   :counts (vec (:counts skill))
   :means (vec (:means skill))
   :pending (vec @(:pending skill))})

(defn- check-snapshot! [snap]
  (when-not (and (map? snap) (= schema-version (:schema-version snap))
                 (= :short-term-skill (:kind snap)))
    (throw (ex-info "Invalid skill snapshot" {:snapshot snap}))))

(defn- check-tables! [snap n]
  (let [counts (:counts snap) means (:means snap)]
    (when-not (and (sequential? counts) (= n (count counts))
                   (every? #(and (integer? %) (<= 0 (long %))) counts)
                   (sequential? means) (= n (count means))
                   (every? finite? means))
      (throw (ex-info "Invalid skill snapshot tables"
                      {:expected n :counts (count counts) :means (count means)})))))

(defn- valid-pending-row? [row]
  (and (sequential? row) (= 3 (count row))
       (sequential? (first row)) (every? integer? (first row))
       (integer? (second row)) (finite? (nth row 2))))

(defn- check-pending! [pts]
  (when-not (and (sequential? pts) (every? valid-pending-row? pts))
    (throw (ex-info "Invalid skill snapshot pending windows" {}))))

(defn- restore-pending [pts]
  (atom (mapv (fn [[bits action signal]]
                [(mapv long bits) (long action) (double signal)])
              pts)))

(defn restore
  "Rebuild an independent skill learner from `snapshot` output, validating
  shape and finite values and copying arrays/pending windows."
  [snap]
  (check-snapshot! snap)
  (let [skill (make-skill (:width snap) (:actions snap)
                          (select-keys snap [:mode :horizon :memory :prior
                                             :minimum :delay]))
        n (* (long (:width skill)) (long (:actions skill)) (long (:lags skill)))]
    (check-tables! snap n)
    (check-pending! (:pending snap))
    (assoc skill
           :counts (long-array (map long (:counts snap)))
           :means (double-array (map double (:means snap)))
           :pending (restore-pending (:pending snap)))))
