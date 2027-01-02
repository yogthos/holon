(ns holon.lattice.conformal
  "Opt-in conformal interval calibration (E.8 Vovk-Gammerman-Shafer 1999-2005,
  with rolling-window and Adaptive Conformal Inference (ACI) variants for
  nonstationary streams; issue #181).

  Provides:
  - `conformal-quantile`: exact finite-sample order statistic
    k = clamp(ceil((1 - alpha) * (n + 1)), 1, n).
  - `make-conformal` / `conformal-interval` / `conformal-observe` /
    `conformal-step`: online split, rolling, or ACI calibrators supporting both
    residual scores |y - y_hat| and conformalized quantile scores (CQR)
    max(lo - y, y - hi).
  - `learn-conformal` / `conformal-margin` / `widen-conformal`: batch-period
    calibration and sample widening compatible with `holon.lattice.calibrate`
    (`learn-by` / `widen-by` modes :conformal, :conformal-rolling, :conformal-aci)."
  (:require [augur.math :as m]))

(set! *unchecked-math* true)

(def ^:private valid-modes #{:split :rolling :aci})

(defn conformal-quantile
  "Finite-sample conformal quantile of nonconformity scores `scores` at
  miscoverage level `alpha` in (0, 1):
    k = clamp(ceil((1 - alpha) * (n + 1)), 1, n), returning s_(k).
  Returns 0.0 for empty scores."
  ^double [scores ^double alpha]
  (let [n (count scores)]
    (if (zero? n)
      0.0
      (let [arr (double-array (map double scores))
            _ (java.util.Arrays/sort arr)
            a (min 0.999999 (max 1e-6 alpha))
            k (max 1 (min n (long (Math/ceil (* (- 1.0 a) (double (inc n)))))))]
        (aget arr (dec k))))))

(defn make-conformal
  "Create a conformal interval calibrator.
  Options:
    :mode     :aci (default, Adaptive Conformal Inference), :rolling, or :split
    :alpha    target miscoverage in (0, 1) (default 0.2 -> 80% coverage)
    :window   max calibration buffer size (default 80)
    :gamma    ACI learning rate on alpha_t (default 0.05)
    :log1p?   operate in log1p space for non-negative counts (default false)"
  ([] (make-conformal {}))
  ([{:keys [mode alpha window gamma log1p?]
     :or {mode :aci alpha 0.2 window 80 gamma 0.05 log1p? false}}]
   (when-not (contains? valid-modes mode)
     (throw (ex-info "conformal :mode must be :split, :rolling, or :aci" {:mode mode})))
   (let [a (double alpha)]
     (when-not (< 0.0 a 1.0)
       (throw (ex-info "conformal :alpha must be in (0, 1)" {:alpha alpha})))
     {:mode mode
      :alpha a
      :alpha-t a
      :window (max 1 (long window))
      :gamma (max 0.0 (double gamma))
      :log1p? (boolean log1p?)
      :scores []
      :n 0})))

(defn- transform ^double [log1p? ^double x]
  (if log1p? (Math/log1p (max 0.0 x)) x))

(defn- inv-transform ^double [log1p? ^double z]
  (if log1p? (max 0.0 (Math/expm1 z)) z))

(defn conformal-margin
  "Current conformal margin q_hat (in transformed space if :log1p? is true)."
  ^double [{:keys [mode alpha alpha-t scores]}]
  (if (empty? scores)
    0.0
    (conformal-quantile scores (double (if (= mode :aci) alpha-t alpha)))))

(defn conformal-interval
  "Compute a conformalized prediction interval [lo hi] around either a point
  prediction `y-hat` (2-arity) or a base quantile interval `[base-lo base-hi]`
  (3-arity, CQR)."
  ([cal y-hat]
   (let [lp? (:log1p? cal)
         c (transform lp? (double y-hat))
         q (max 0.0 (conformal-margin cal))]
     [(inv-transform lp? (- c q))
      (inv-transform lp? (+ c q))]))
  ([cal base-lo base-hi]
   (let [lp? (:log1p? cal)
         lo0 (transform lp? (double base-lo))
         hi0 (transform lp? (double base-hi))
         q (conformal-margin cal)
         lo1 (- lo0 q)
         hi1 (+ hi0 q)
         [lo2 hi2] (if (<= lo1 hi1) [lo1 hi1] (let [mid (* 0.5 (+ lo1 hi1))] [mid mid]))]
     [(inv-transform lp? lo2)
      (inv-transform lp? hi2)])))

(defn- push-score [cal ^double s]
  (let [w (long (:window cal))
        sc (:scores cal)]
    (case (:mode cal)
      :split (if (< (count sc) w) (conj sc s) sc)
      (let [v (conj sc s)
            n (count v)]
        (if (> n w) (subvec v (- n w)) v)))))

(defn- next-alpha ^double [cal covered?]
  (if (= :aci (:mode cal))
    (let [err (if covered? 0.0 1.0)
          a' (+ (double (:alpha-t cal))
                (* (double (:gamma cal)) (- (double (:alpha cal)) err)))]
      (min 0.95 (max 0.005 a')))
    (double (:alpha-t cal))))

(defn- record-score [cal ^double s covered?]
  (assoc cal
         :scores (push-score cal s)
         :alpha-t (next-alpha cal covered?)
         :n (inc (long (:n cal)))))

(defn conformal-observe
  "Update conformal calibrator after observing realized outcome `y` against
  either point prediction `y-hat` (3-arity) or base bounds `base-lo` `base-hi`
  (4-arity, CQR)."
  ([cal y-hat y]
   (let [lp? (:log1p? cal)
         [ilo ihi] (conformal-interval cal y-hat)
         s (Math/abs (- (transform lp? (double y)) (transform lp? (double y-hat))))]
     (record-score cal s (<= (double ilo) (double y) (double ihi)))))
  ([cal base-lo base-hi y]
   (let [lp? (:log1p? cal)
         [ilo ihi] (conformal-interval cal base-lo base-hi)
         ly (transform lp? (double y))
         s (max (- (transform lp? (double base-lo)) ly)
                (- ly (transform lp? (double base-hi))))]
     (record-score cal s (<= (double ilo) (double y) (double ihi))))))

(defn conformal-step
  "Predict before update: returns [cal' {:lo :hi :margin :covered? :alpha-t}]."
  ([cal y-hat y]
   (let [[lo hi] (conformal-interval cal y-hat)
         q (conformal-margin cal)
         cov? (<= (double lo) (double y) (double hi))]
     [(conformal-observe cal y-hat y)
      {:lo lo :hi hi :margin q :covered? cov? :alpha-t (:alpha-t cal)}]))
  ([cal base-lo base-hi y]
   (let [[lo hi] (conformal-interval cal base-lo base-hi)
         q (conformal-margin cal)
         cov? (<= (double lo) (double y) (double hi))]
     [(conformal-observe cal base-lo base-hi y)
      {:lo lo :hi hi :margin q :covered? cov? :alpha-t (:alpha-t cal)}])))

;; --- lattice.calibrate integration (log1p CQR per [level channel stratum]) --

(defn learn-conformal
  "Update a per-key conformal state map `conf` with resolved forecast rows
  ({:level :channel :stratum :q10 :q90 :actual}), using CQR in log1p space."
  ([conf rows] (learn-conformal conf rows {}))
  ([conf rows opts]
   (reduce (fn [acc {:keys [level channel stratum q10 q90 actual]}]
             (if (and (some? q10) (some? q90) (some? actual))
               (let [k [level channel stratum]
                     st (or (get acc k)
                            (make-conformal (merge {:mode :aci :alpha 0.2 :window 80 :log1p? true}
                                                   opts)))]
                 (assoc acc k (conformal-observe st q10 q90 actual)))
               acc))
           (or conf {})
           rows)))

(defn conformal-log-margin
  "Learned log1p CQR margin for `key` under `conf`, or 0.0 before learning."
  ^double [conf key]
  (if-let [st (get conf key)]
    (conformal-margin st)
    0.0))

(defn- scaled-log-point ^double [{:keys [^double l50 slo shi ^double q-hat ^long n]} ^double lx ^long i]
  (let [d (- lx l50)]
    (cond
      (neg? d) (if slo (+ l50 (* (double slo) d)) (min l50 (- lx q-hat)))
      (pos? d) (if shi (+ l50 (* (double shi) d)) (max l50 (+ lx q-hat)))
      (= n 1) l50
      :else (+ l50 (* 2.0 (- (/ (double i) (double (dec n))) 0.5) (max 0.0 q-hat))))))

(defn- apply-conformal-scale! [^doubles out ^doubles xs ^double q-hat]
  (let [n (alength xs)
        l10 (Math/log1p (max 0.0 (m/quantile xs 0.1)))
        l50 (Math/log1p (max 0.0 (m/quantile xs 0.5)))
        l90 (Math/log1p (max 0.0 (m/quantile xs 0.9)))
        hlo (- l50 l10)
        hhi (- l90 l50)
        ctx {:l50 l50 :q-hat q-hat :n n
             :slo (when (> hlo 1e-6) (max 0.05 (/ (+ hlo q-hat) hlo)))
             :shi (when (> hhi 1e-6) (max 0.05 (/ (+ hhi q-hat) hhi)))}]
    (dotimes [i n]
      (let [lz (scaled-log-point ctx (Math/log1p (max 0.0 (aget xs i))) i)]
        (aset out i (max 0.0 (Math/expm1 lz)))))
    (java.util.Arrays/sort out)))

(defn widen-conformal
  "Recalibrate sorted sample `xs` (double-array) in log1p space so its 10/90
  quantiles expand/contract by the conformal CQR margin `q-hat`, keeping sample
  monotonicity and non-negativity."
  ^doubles [^double q-hat ^doubles xs]
  (let [n (alength xs)
        out (double-array n)]
    (when (pos? n)
      (if (zero? q-hat)
        (System/arraycopy xs 0 out 0 n)
        (apply-conformal-scale! out xs q-hat)))
    out))
