(ns holon.agent.skill
  "Short-term outcomes for sparse cues and discrete actions. One learner per
  outcome of interest. Training mutates the learner. Prediction is read-only."
  (:require [holon.rng :as rng]))

(defn make-skill
  "Create a table for integer cues in [0,width) and actions in [0,actions).
  :event measures any positive outcome over a complete window. :lags
  estimates signed outcomes separately at each delay. Optional :memory
  caps the effective sample count for moving averages. :prior shrinks
  estimates toward zero for rarely tried actions."
  [width actions {:keys [mode horizon memory prior minimum]
                  :or {mode :event horizon 8 prior 0.0 minimum 1}}]
  (when-not (and (every? #(and (integer? %) (pos? %)) [width actions horizon minimum])
                 (#{:event :lags} mode) (>= actions 2)
                 (number? prior) (Double/isFinite (double prior)) (>= prior 0)
                 (or (nil? memory) (and (integer? memory) (pos? memory))))
    (throw (ex-info "Invalid skill parameters" {:width width :actions actions :mode mode})))
  (let [lags (if (= mode :event) 1 horizon)
        n (* width actions lags)]
    {:width width :actions actions :mode mode :horizon horizon :lags lags
     :memory memory :prior prior :minimum minimum
     :counts (long-array n) :means (double-array n) :pending (atom [])}))

(defn- inputs [skill cues]
  (let [bits (vec (distinct (vec cues)))]
    (when-not (every? #(and (integer? %) (<= 0 %) (< % (:width skill))) bits)
      (throw (ex-info "Cue outside skill table" {:cues bits})))
    bits))

(defn end-episode!
  "Drop incomplete windows. Preserve all completed evidence."
  [skill]
  (reset! (:pending skill) [])
  skill)

(defn- add! [{:keys [actions lags memory counts means]} bits action lag value]
  (doseq [bit bits]
    (let [i (+ (* (+ (* bit actions) action) lags) lag)
          n (inc (aget ^longs counts i))
          m (aget ^doubles means i)]
      (aset ^longs counts i n)
      (aset ^doubles means i (+ m (/ (- (double value) m) (if memory (min n memory) n)))))))

(defn observe!
  "Call once per decision, with cues from before the move, the actual
  action and the signal received immediately after it. Use 0 for silence.
  Empty cues still advance time. Call end-episode! after the terminal step."
  [{:keys [mode horizon actions pending] :as skill} cues action signal]
  (when-not (and (integer? action) (<= 0 action) (< action actions)
                 (number? signal) (Double/isFinite (double signal)))
    (throw (ex-info "Invalid move or signal" {:action action :signal signal})))
  (let [recent (conj @pending [(inputs skill cues) action signal])
        n (count recent)]
    (if (= mode :event)
      (when (= n horizon)
        (let [[bits move] (first recent)]
          (add! skill bits move 0 (if (some #(pos? (nth % 2)) recent) 1.0 0.0))))
      (dotimes [lag n]
        (let [[bits move] (nth recent (- n lag 1))]
          (add! skill bits move lag signal))))
    (reset! pending (if (= n horizon) (into [] (rest recent)) recent)))
  skill)

(defn predict
  "Average eligible active cue tables at each delay. Select the delay
  with the largest best-to-worst difference, preferring earlier ties.
  Returns nil when no cue has enough examples for every action."
  [{:keys [actions lags counts means minimum prior delay] :as skill} cues]
  (let [bits (inputs skill cues)]
    (loop [lag (or delay 0) best nil]
      (if (= lag (if delay (inc delay) lags))
        best
        (let [sums (double-array actions)
              used (reduce
                    (fn [n bit]
                      (let [offset (+ (* bit actions lags) lag)]
                        (if (every? #(>= (aget ^longs counts (+ offset (* % lags))) minimum)
                                    (range actions))
                          (do
                            (dotimes [a actions]
                              (let [i (+ offset (* a lags))
                                    count-a (aget ^longs counts i)
                                    estimate (* (aget ^doubles means i)
                                                (/ (double count-a) (+ count-a prior)))]
                                (aset sums a (+ (aget sums a) estimate))))
                            (inc n))
                          n)))
                    0 bits)]
          (if (zero? used)
            (recur (inc lag) best)
            (let [scores (mapv #(/ % used) (vec sums))
                  spread (- (apply max scores) (apply min scores))]
              (recur (inc lag)
                     (if (or (nil? best) (> spread (:spread best)))
                       {:lag lag :scores scores :spread spread}
                       best)))))))))

(defn calibrate
  "After exploratory play, fix the delay for future predictions. Pool
  squared action contrasts over cues, weighted by the least sampled
  action. Prefer the earliest delay with at least half the peak evidence.
  No evidence falls back to immediate feedback. Shares the training arrays."
  [{:keys [actions width counts lags mode] :as skill}]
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
        cutoff (* 0.5 (apply max evidence))]
    (assoc skill :delay (first (keep-indexed #(when (>= %2 cutoff) %1) evidence)))))

(defn recommend
  "Return the lowest-index best action, or nil for missing or flat evidence."
  [skill cues]
  (let [{:keys [spread scores]} (predict skill cues)]
    (when (and spread (pos? spread))
      (first (keep-indexed #(when (= %2 (apply max scores)) %1) scores)))))

(defn- distribution [scores epsilon]
  (when-not (and (number? epsilon) (Double/isFinite (double epsilon)) (<= 0.0 epsilon 1.0))
    (throw (ex-info "Invalid exploration rate" {:epsilon epsilon})))
  (let [actions (count scores)
        high (apply max scores)
        n (count (filter #(= % high) scores))]
    (mapv #(+ (/ (double epsilon) actions)
              (if (= high %) (/ (- 1.0 epsilon) n) 0.0)) scores)))

(defn probabilities
  "Uniform fallback for unseen cues and tied winners. Mix in exploration."
  [{:keys [actions] :as skill} cues epsilon]
  (distribution (or (:scores (predict skill cues)) (vec (repeat actions 0.0))) epsilon))

(defn arbitrate
  "Choose among moves using current priorities and learned outcomes.
  Provide [skill weight] pairs with compatible action IDs, cue IDs and
  outcome scales. Unavailable predictions contribute no preference.
  Changing priorities does not require retraining."
  [weighted cues epsilon]
  (let [n (:actions (ffirst weighted))]
    (when-not (and n (every? (fn [[model weight]]
                               (and (= n (:actions model)) (number? weight)
                                    (Double/isFinite (double weight)) (not (neg? weight))))
                             weighted))
      (throw (ex-info "Expected compatible skills and nonnegative priorities" {})))
    (distribution
      (reduce (fn [scores [model weight]]
                (if-let [values (:scores (predict model cues))]
                  (mapv #(+ %1 (* weight %2)) scores values)
                  scores))
              (vec (repeat n 0.0)) weighted)
      epsilon)))

(defn sample
  "Draw one action from probabilities using one uniform draw."
  [probs random]
  (let [u (rng/next-double! random)]
    (loop [i 0 acc 0.0]
      (let [v (+ acc (nth probs i))]
        (if (or (< u v) (= i (dec (count probs)))) i (recur (inc i) v))))))
