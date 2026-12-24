(ns holon.agent.preference
  "Expected utility and epistemic value (state information gain) of a
  predicted observation distribution under a preference. Expected utility
  and the mutual-information form of information gain follow pymdp
  legacy/control.py (calc_expected_utility, calc_states_info_gain, MIT)."
  (:require [holon.free-energy :as fe]))

(set! *unchecked-math* true)

(defn log-softmax
  "The log preferences as an array of log probabilities."
  ^doubles [scores] (double-array (fe/log-belief scores)))

(defn expected-utility
  "Expected utility sum_o q[o] * log softmax(C)[o] for one predicted
  observation distribution `q` and log-preference vector `c`."
  ^double [q c]
  (let [q (vec q)
        lp (log-softmax c)]
    (when (not= (count q) (alength lp))
      (throw (ex-info "prediction and preference lengths differ"
                      {:prediction (count q) :preference (alength lp)})))
    (loop [i 0 acc 0.0]
      (if (< i (count q))
        (recur (inc i) (+ acc (* (double (nth q i)) (aget lp i))))
        acc))))

(defn expected-utility-over-time
  "Sum of expected utility over predicted-observation vectors `qos`.
  `c` is either one log-preference vector reused for every step or a
  matching sequence of log-preference vectors."
  ^double [qos c]
  (let [qos (vec qos)
        n (count qos)
        cs (if (and (seq c) (number? (first c)))
             (repeat n c)
             c)
        cs (vec cs)]
    (when (not= n (count cs))
      (throw (ex-info "preference-step count differs from prediction count"
                      {:predictions n :preferences (count cs)})))
    (reduce + 0.0 (map expected-utility qos cs))))

(defn- check-info-gain-shapes! [rows qs]
  (let [ns (count qs)
        no (count (first rows))]
    (when (or (not= ns (count rows)) (zero? ns))
      (throw (ex-info "likelihood and state belief shapes differ"
                      {:rows (count rows) :states ns})))
    (doseq [row rows]
      (when (not= no (count row))
        (throw (ex-info "likelihood row lengths differ"
                        {:expected no :actual (count row)}))))
    no))

(defn- outcome-mixture [rows qs no]
  (let [qo (double-array no)
        ns (count qs)]
    (dotimes [s ns]
      (let [ps (double (nth qs s))
            row (nth rows s)]
        (when (pos? ps)
          (dotimes [o no]
            (aset qo o (+ (aget qo o) (* ps (double (nth row o)))))))))
    (vec qo)))

(defn- conditional-entropy [rows qs]
  (loop [s 0 acc 0.0]
    (if (< s (count qs))
      (let [ps (double (nth qs s))]
        (recur (inc s)
               (if (pos? ps)
                 (+ acc (* ps (fe/entropy (nth rows s))))
                 acc)))
      acc)))

(defn info-gain
  "Expected information gain in nats about hidden states `qs` from
  likelihood rows (zero for certain/uninformative beliefs)."
  ^double [likelihood qs]
  (let [rows (vec likelihood)
        qs (vec qs)
        no (check-info-gain-shapes! rows qs)
        ho (fe/entropy (outcome-mixture rows qs no))
        hcond (conditional-entropy rows qs)
        mi (- ho hcond)]
    (if (< mi 0.0) 0.0 mi)))

