(ns holon.lattice.calibrate
  "Online probability calibration for binary forecasts: a two-parameter
  logistic recalibration in log-odds space,

      logit(q) = a * logit(p) + b,

  updated by online gradient descent on log loss as outcomes arrive. a = 1,
  b = 0 is the identity (no calibration); a < 1 softens overconfident
  probabilities, a > 1 sharpens underconfident ones, b shifts bias. The
  calibrator only reads forecast probabilities and binary outcomes."
  (:require [augur.math :as m]
            [holon.lattice.conformal :as conf])
  (:refer-clojure :exclude [update]))

(set! *unchecked-math* true)

(def ^:private eps 1e-9)

(defn make-calibrator
  ([] (make-calibrator {}))
  ([{:keys [a b learning-rate] :or {a 1.0 b 0.0 learning-rate 0.02}}]
   {:a (double a) :b (double b) :lr (double learning-rate) :updates 0}))

(defn- sigmoid ^double [^double x]
  (if (>= x 0.0)
    (/ 1.0 (+ 1.0 (Math/exp (- x))))
    (let [e (Math/exp x)] (/ e (+ 1.0 e)))))

(defn logit ^double [^double p]
  (let [p (max eps (min (- 1.0 eps) p))]
    (Math/log (/ p (- 1.0 p)))))

(defn calibrate
  "Calibrated probability for raw probability `p` under the current mapping."
  ^double [{:keys [^double a ^double b]} ^double p]
  (sigmoid (+ (* a (logit p)) b)))

(defn observe!
  "Update a, b after seeing binary outcome `y` for raw probability `p`.
  Gradient of log loss wrt z = a*logit(p)+b is (q - y), so
  a <- a - lr*(q-y)*logit(p), b <- b - lr*(q-y)."
  [{:keys [^double a ^double b ^double lr] :as cal} ^double p ^long y]
  (let [z (logit p)
        q (sigmoid (+ (* a z) b))
        err (- q (double y))
        ;; keep the slope positive so recalibration never inverts the ranking
        ;; of forecasts (a negative slope maps high p to low q)
        a' (max 0.05 (min 10.0 (- a (* lr err z))))
        b' (max -20.0 (min 20.0 (- b (* lr err))))]
    (assoc cal
           :a a'
           :b b'
           :updates (inc (long (:updates cal))))))

(defn brier
  "Mean Brier score of forecasts (vector of [p y] pairs), optionally
  calibrated with `cal`."
  ([pairs] (brier pairs nil))
  ([pairs cal]
   (let [n (count pairs)]
     (if (zero? n)
       0.0
       (/ (reduce + (for [[p y] pairs]
                      (let [q (if cal (calibrate cal p) p)
                            d (- q (double y))]
                        (* d d))))
          (double n))))))


;; --- forecast spread and probability calibration (reference parity) -------------------------

(def forget
  "Discount applied to old counts each time a batch of outcomes is learned
  (one batch per forecast round: per year or quarter in a backtest)."
  0.9)

(def probability
  "Options for augur.calibrate escalation-probability recalibration, keyed
  [channel stratum] (at most 12 keys)."
  {:edges [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 1.0]
   :shrink 10.0
   :forget forget
   :max-keys 12})

(def ^:private z90
  "The 0.9 quantile of the standard normal: an 80% range is 2 z90 sd wide."
  1.2815515655446004)

(def spread-shrink
  "Pseudo-forecasts whose errors match their spread, each key starts with."
  10.0)

(def spread-limits [0.5 5.0])

(defn spread-factor
  "How much to widen forecasts for `key` under `spread`: the root of the
  ratio of squared log errors to the simulations' log variance."
  ^double [spread key]
  (if-let [{:keys [e2 v n]} (get spread key)]
    (let [vbar (/ (double v) (max (double n) 1e-9))
          k (Math/sqrt (/ (+ (double e2) (* spread-shrink vbar))
                           (max 1e-12 (+ (double v) (* spread-shrink vbar)))))]
      (min (second spread-limits) (max (first spread-limits) k)))
    1.0))

(defn spread-factors
  "{:lo :hi :shift} skewed spread calibration for `key` under `spread`."
  [spread key]
  (if-let [{:keys [e2-up v-up n-up e2-lo v-lo n-lo v n]} (get spread key)]
    (if (nil? n-up)
      (let [k (spread-factor spread key)] {:lo k :hi k :shift 0.0})
      (let [vbar (/ (double v) (max (double n) 1e-9))
            half (* 0.5 spread-shrink vbar)
            side (fn [^double e2 ^double vv]
                   (min (second spread-limits)
                        (max (first spread-limits)
                             (Math/sqrt (/ (+ e2 half) (max 1e-12 (+ vv half)))))))
            klo (side (double e2-lo) (double v-lo))
            khi (side (double e2-up) (double v-up))
            below (/ (+ (double n-lo) (* 0.5 spread-shrink))
                     (+ (double n) spread-shrink))
            z (m/normal-quantile (min 0.99 (max 0.01 below)))]
        {:lo klo :hi khi
         :shift (* -1.0 (double z) (Math/sqrt vbar) (if (pos? z) klo khi))}))
    {:lo 1.0 :hi 1.0 :shift 0.0}))

(defn learn-spread
  "`spread` updated with resolved forecast rows (with :level :channel
  :stratum :q10 :q50 :q90 :actual), errors taken against the median and kept
  by side."
  [spread rows]
  (let [shock? (fn [k] (and (vector? k) (= :shock (first k))))
        decayed (into {} (for [[k s] spread]
                           [k (if (shock? k)
                                s
                                (update-vals s #(* forget (double %))))]))]
    (reduce (fn [acc {:keys [level channel stratum q10 q50 q90 actual]}]
              (let [lo (Math/log1p (max 0.0 (double q10)))
                    hi (Math/log1p (max 0.0 (double q90)))]
                (if (> hi lo)
                  (let [key [level channel stratum]
                        {klo :lo khi :hi} (spread-factors spread key)
                        sd (/ (- hi lo) (* z90 (+ (double klo) (double khi))))
                        e (- (Math/log1p (max 0.0 (double actual)))
                             (Math/log1p (max 0.0 (double q50))))
                        up? (pos? e)]
                    (assoc acc key
                           (merge-with +
                                       (merge {:e2 0.0 :v 0.0 :n 0.0
                                               :e2-up 0.0 :v-up 0.0 :n-up 0.0
                                               :e2-lo 0.0 :v-lo 0.0 :n-lo 0.0}
                                              (get acc key))
                                       {:e2 (* e e) :v (* sd sd) :n 1.0}
                                       (if up?
                                         {:e2-up (* e e) :v-up (* sd sd) :n-up 1.0}
                                         {:e2-lo (* e e) :v-lo (* sd sd) :n-lo 1.0}))))
                  acc)))
            decayed rows)))

(defn widen
  "Sorted sample `xs` (double array) with log1p spread around its median
  scaled by `k`, then rescaled to its original mean, floored at zero."
  ^doubles [k ^doubles xs]
  (let [n (alength xs)
        out (double-array n)]
    (when (pos? n)
      (let [med (Math/log1p (max 0.0 (m/quantile xs 0.5)))]
        (dotimes [i n]
          (let [d (- (Math/log1p (max 0.0 (aget xs i))) med)]
            (aset out i (max 0.0 (Math/expm1 (+ med (* (double k) d)))))))
        (let [before (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget xs i))) s))
              after (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget out i))) s))]
          (when (pos? after)
            (let [f (/ before after)]
              (dotimes [i n] (aset out i (* f (aget out i)))))))))
    out))

(defn widen-skewed
  "Sorted sample `xs` recalibrated by `spread-factors` (:lo :hi :shift) in
  log1p units, floored at zero. Not used by default forecasts."
  ^doubles [{:keys [lo hi shift]} ^doubles xs]
  (let [n (alength xs)
        out (double-array n)]
    (when (pos? n)
      (let [med (Math/log1p (max 0.0 (m/quantile xs 0.5)))]
        (dotimes [i n]
          (let [d (- (Math/log1p (max 0.0 (aget xs i))) med)]
            (aset out i (max 0.0 (Math/expm1 (+ med (double shift)
                                                (* (if (pos? d) (double hi) (double lo)) d)))))))))
    out))

(defn widen-sides
  "Sorted sample `xs` with each side of its median stretched in log1p units
  by its own factor from `spread-factors`, rescaled to its original mean."
  ^doubles [{:keys [lo hi]} ^doubles xs]
  (let [n (alength xs)
        out (double-array n)]
    (when (pos? n)
      (let [med (Math/log1p (max 0.0 (m/quantile xs 0.5)))]
        (dotimes [i n]
          (let [d (- (Math/log1p (max 0.0 (aget xs i))) med)]
            (aset out i (max 0.0 (Math/expm1 (+ med (* (if (pos? d) (double hi) (double lo)) d)))))))
        (let [before (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget xs i))) s))
              after (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget out i))) s))]
          (when (pos? after)
            (let [f (/ before after)]
              (dotimes [i n] (aset out i (* f (aget out i)))))))))
    out))

(def coverage-shrink
  "Pseudo-forecasts at target coverage each period's evidence is shrunk with."
  20.0)

(defn coverage-factor
  "The widening factor for `key` under `cov` (learned by `learn-coverage`)."
  ^double [cov key]
  (double (get-in cov [key :k] 1.0)))

(defn learn-coverage
  "`cov` updated with a period's resolved rows (:level :channel :stratum
  :q10 :q90 :actual): each key's factor moves by a damped step toward 80%
  coverage."
  [cov rows]
  (reduce (fn [cov [key rs]]
            (let [n (count rs)
                  inside (count (filter (fn [{:keys [q10 q90 actual]}]
                                          (<= (double q10) (double actual) (double q90))) rs))
                  c (/ (+ inside (* 0.8 coverage-shrink)) (+ n coverage-shrink))
                  c (min 0.99 (max 0.2 c))
                  step (Math/sqrt (/ 1.2815515655446004 (m/normal-quantile (/ (+ 1.0 c) 2.0))))
                  k (* (coverage-factor cov key) step)]
              (assoc-in cov [key :k] (min (second spread-limits) (max (first spread-limits) k)))))
          cov
          (group-by (juxt :level :channel :stratum)
                    (filter #(> (double (:q90 %)) (double (:q10 %))) rows))))

(defn side-factors
  "{:lo :hi} widening factors below/above the median for `key` under `cov`."
  [cov key]
  {:lo (double (get-in cov [key :lo] 1.0))
   :hi (double (get-in cov [key :hi] 1.0))})

(defn learn-coverage-sides
  "`cov` updated with a period's resolved rows, each tail's factor moved by
  z(0.9)/z(1-t), damped, t its tail's share."
  [cov rows]
  (let [step (fn [n out]
               (let [t (min 0.4 (max 0.005 (/ (+ out (* 0.1 coverage-shrink)) (+ n coverage-shrink))))]
                 (Math/sqrt (/ 1.2815515655446004 (m/normal-quantile (- 1.0 t))))))
        clamp (fn [x] (min (second spread-limits) (max (first spread-limits) x)))]
    (reduce (fn [cov [key rs]]
              (let [n (count rs)
                    below (count (filter #(< (double (:actual %)) (double (:q10 %))) rs))
                    above (count (filter #(> (double (:actual %)) (double (:q90 %))) rs))
                    {:keys [lo hi]} (side-factors cov key)]
                (assoc cov key {:lo (clamp (* lo (step n below)))
                                :hi (clamp (* hi (step n above)))})))
            cov
            (group-by (juxt :level :channel :stratum)
                      (filter #(> (double (:q90 %)) (double (:q10 %))) rows)))))

(defn widen-by
  "Sorted sample recalibrated for `key` under `spread`, per `mode`:
  default (nil, :default, or :conformal-aci) uses Adaptive Conformal Inference;
  also supports :conformal, :conformal-rolling, :coverage, :coverage-sides,
  :sides, and :spread (legacy log-error learning)."
  ^doubles [mode spread key ^doubles xs]
  (case mode
    :coverage (widen (coverage-factor spread key) xs)
    :coverage-sides (widen-sides (side-factors spread key) xs)
    :sides (widen-sides (spread-factors spread key) xs)
    :spread (widen (spread-factor spread key) xs)
    (conf/widen-conformal (conf/conformal-log-margin spread key) xs)))

(def shock-rate
  "How far the shock's log-sd moves per unit of tail asymmetry in a period."
  0.5)

(def shock-limit 1.5)

(defn shock-scale
  "The forecast shock's log-sd for `level` and `channel` under `spread`,
  `default` until it has learned."
  ^double [spread level channel default]
  (double (get-in spread [[:shock level channel] :sd] default)))

(defn shock-learning
  "Options `learn-by` learns the shock size with under `config`: only when
  :shock :learn is set."
  [config]
  (when (get-in config [:shock :learn])
    {:shock-sd (get-in config [:shock :sd])}))

(defn learn-shock
  "`spread` updated with a period's resolved rows: each level and channel's
  shock moves by the share above the range less the share below."
  [spread rows default]
  (reduce (fn [spread [[level ch] rs]]
            (let [n (count rs)
                  share (fn [k] (/ (+ k (* 0.1 coverage-shrink)) (+ n coverage-shrink)))
                  below (share (count (filter #(< (double (:actual %)) (double (:q10 %))) rs)))
                  above (share (count (filter #(> (double (:actual %)) (double (:q90 %))) rs)))
                  sd (+ (shock-scale spread level ch default) (* shock-rate (- above below)))]
              (assoc spread [:shock level ch] {:sd (min shock-limit (max 0.0 sd))})))
          spread
          (group-by (juxt :level :channel)
                    (filter #(> (double (:q90 %)) (double (:q10 %))) rows))))

(defn learn-by
  "`spread` updated with resolved forecast rows as `mode` learns (defaulting
  to :conformal-aci); with a configured learned shock, the shock size as well."
  ([mode spread rows] (learn-by mode spread rows nil))
  ([mode spread rows {:keys [shock-sd] :as opts}]
   (let [copts (dissoc opts :shock-sd)]
     (cond-> (case mode
               :coverage (learn-coverage spread rows)
               :coverage-sides (learn-coverage-sides spread rows)
               :spread (learn-spread spread rows)
               :sides (learn-spread spread rows)
               :conformal (conf/learn-conformal spread rows (merge {:mode :split} copts))
               :conformal-rolling (conf/learn-conformal spread rows (merge {:mode :rolling} copts))
               (conf/learn-conformal spread rows (merge {:mode :aci} copts)))
       shock-sd (learn-shock rows shock-sd)))))
