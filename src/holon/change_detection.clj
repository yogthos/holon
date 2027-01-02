(ns holon.change-detection
  "Opt-in nonparametric regime-change and disorder detectors for residual and
  forecast-ledger streams (issue #181):

  - E.22 Stefanyuk (1986): direct density-ratio estimation r(x) = g(x)/f(x)
    from the Fredholm integral equation of the first kind via Tikhonov-
    regularized least squares on pooled empirical quantile knots, plus the
    symmetric disorder score D(F, G) = 0.5*(E_G[log r_{G/F}] + E_F[log r_{F/G}]).
    Catches variance, dispersion, and bimodal shifts with zero mean shift.
  - E.20 Darkhovsky (1976): O(n log n) nonparametric change-point rank
    U-statistic (Pettitt sign-sum) with exact midrank tie handling, in
    location, scale (|x - median|), or combined modes. Robust to heavy tails
    and outliers."
  (:require [holon.canonical :as canon]))

(set! *unchecked-math* true)

(defn- check-finite! [label v]
  (when-not (and (number? v) (canon/finite-number? v))
    (throw (ex-info (str label " must be finite") {:label label :value v})))
  (double v))

(defn- as-doubles ^doubles [xs]
  (let [^doubles arr (if (instance? (Class/forName "[D") xs)
                       xs
                       (double-array (map double xs)))
        n (alength arr)]
    (dotimes [i n]
      (let [v (aget arr i)]
        (when-not (canon/finite-number? v)
          (throw (ex-info "change-detection sample must contain only finite values"
                          {:index i :value v})))))
    arr))

;; --- E.22 Stefanyuk (1986) linear solver & density-ratio estimation ---------

(defn- cholesky-entry ^double [{:keys [^doubles M ^doubles L ^long K]} ^long i ^long j]
  (let [ra (* i K) rb (* j K)]
    (loop [k 0 acc (aget M (+ ra j))]
      (if (< k j)
        (recur (inc k) (- acc (* (aget L (+ ra k)) (aget L (+ rb k)))))
        acc))))

(defn- cholesky-row! [{:keys [^doubles L ^long K] :as ctx} ^long i]
  (let [row (* i K)]
    (dotimes [j (inc i)]
      (let [v (cholesky-entry ctx i j)]
        (aset L (+ row j)
              (if (= i j)
                (Math/sqrt (max 1e-15 v))
                (/ v (aget L (+ (* j K) j)))))))))

(defn- cholesky-factor ^doubles [^doubles M ^long K]
  (let [L (double-array (* K K))
        ctx {:M M :L L :K K}]
    (dotimes [i K] (cholesky-row! ctx i))
    L))

(defn- forward-sub ^doubles [^doubles L ^doubles b ^long K]
  (let [y (double-array K)]
    (dotimes [i K]
      (let [row (* i K)
            s (loop [k 0 acc 0.0]
                (if (< k i) (recur (inc k) (+ acc (* (aget L (+ row k)) (aget y k)))) acc))]
        (aset y i (/ (- (aget b i) s) (aget L (+ row i))))))
    y))

(defn- backward-sub ^doubles [^doubles L ^doubles y ^long K]
  (let [x (double-array K)]
    (dotimes [step K]
      (let [i (- (dec K) step)
            s (loop [k (inc i) acc 0.0]
                (if (< k K)
                  (recur (inc k) (+ acc (* (aget L (+ (* k K) i)) (aget x k))))
                  acc))]
        (aset x i (/ (- (aget y i) s) (aget L (+ (* i K) i))))))
    x))

(defn- cholesky-solve ^doubles [^doubles M ^doubles b ^long K]
  (let [L (cholesky-factor M K)]
    (backward-sub L (forward-sub L b K) K)))

(defn- dedup-increasing ^doubles [^doubles raw ^long n]
  (let [out (double-array n)
        cnt (loop [j 0 c 0]
              (if (< j n)
                (let [v (aget raw j)]
                  (if (or (zero? c) (> v (aget out (dec c))))
                    (do (aset out c v) (recur (inc j) (inc c)))
                    (recur (inc j) c)))
                c))]
    (if (= cnt n) out (java.util.Arrays/copyOf out (int cnt)))))

(defn- pooled-knots ^doubles [^doubles xs ^doubles ys ^long K-req]
  (let [nx (alength xs)
        ny (alength ys)
        tot (+ nx ny)
        pooled (double-array tot)
        raw (double-array K-req)]
    (System/arraycopy xs 0 pooled 0 nx)
    (System/arraycopy ys 0 pooled nx ny)
    (java.util.Arrays/sort pooled)
    (dotimes [j K-req]
      (let [idx (min (dec tot)
                     (long (Math/floor (/ (* (double (inc j)) (double (dec tot)))
                                          (double K-req)))))]
        (aset raw j (aget pooled idx))))
    (dedup-increasing raw K-req)))

(defn- bin-masses ^doubles [^doubles arr ^doubles knots]
  (let [K (alength knots)
        n (alength arr)
        inv-n (/ 1.0 (double n))
        p (double-array K)]
    (dotimes [i n]
      (let [pos (java.util.Arrays/binarySearch knots (aget arr i))
            k (min (dec K) (if (neg? pos) (- (- pos) 1) pos))]
        (aset p k (+ (aget p k) inv-n))))
    p))

(defn- add-d1-penalty! [^doubles M ^long K ^double alpha]
  (when (> K 1)
    (dotimes [i (dec K)]
      (let [ii (+ (* i K) i)
            ip (+ (* i K) (inc i))
            pi (+ (* (inc i) K) i)
            pp (+ (* (inc i) K) (inc i))]
        (aset M ii (+ (aget M ii) alpha))
        (aset M pp (+ (aget M pp) alpha))
        (aset M ip (- (aget M ip) alpha))
        (aset M pi (- (aget M pi) alpha))))))

(defn- add-d2-block! [^doubles M ^long K ^long i ^double alpha]
  (let [cs (double-array [1.0 -2.0 1.0])]
    (dotimes [a 3]
      (let [row (* (+ i a) K) ca (aget cs a)]
        (dotimes [b 3]
          (let [pos (+ row i b)]
            (aset M pos (+ (aget M pos) (* alpha ca (aget cs b))))))))))

(defn- add-d2-penalty! [^doubles M ^long K ^double alpha]
  (when (> K 2)
    (dotimes [i (- K 2)]
      (add-d2-block! M K i alpha))))

(defn- cumsum-array ^doubles [^doubles q]
  (let [K (alength q)
        G (double-array K)]
    (loop [j 0 acc 0.0]
      (when (< j K)
        (let [s (+ acc (aget q j))]
          (aset G j s)
          (recur (inc j) s))))
    G))

(defn- fill-normal-row! [^doubles M ^doubles rhs ^doubles p ^doubles G]
  (let [K (alength p)]
    (dotimes [a K]
      (let [pa (aget p a)
            sg (loop [j a acc 0.0]
                 (if (< j K) (recur (inc j) (+ acc (aget G j))) acc))]
        (aset rhs a (* pa sg))
        (dotimes [b K]
          (aset M (+ (* a K) b) (* (double (- K (max a b))) pa (aget p b))))))))

(defn- normalize-ratio! ^doubles [^doubles r ^doubles p ^double r-floor]
  (let [K (alength p)]
    (dotimes [i K]
      (when (< (aget r i) r-floor) (aset r i r-floor)))
    (let [norm (loop [i 0 s 0.0]
                 (if (< i K) (recur (inc i) (+ s (* (aget p i) (aget r i)))) s))]
      (when (> norm 1e-12)
        (dotimes [i K] (aset r i (/ (aget r i) norm)))))
    r))

(defn- solve-ratio ^doubles [^doubles p ^doubles q {:keys [alpha eps r-floor]}]
  (let [K (alength p)
        M (double-array (* K K))
        rhs (double-array K)
        a (double alpha)
        e (double eps)]
    (fill-normal-row! M rhs p (cumsum-array q))
    (add-d1-penalty! M K a)
    (add-d2-penalty! M K a)
    (dotimes [i K] (let [pos (+ (* i K) i)] (aset M pos (+ (aget M pos) e))))
    (normalize-ratio! (cholesky-solve M rhs K) p (double r-floor))))

(def ^:private stefanyuk-defaults
  {:K 12 :alpha 0.005 :eps 1e-6 :r-floor 1e-3})

(defn stefanyuk-ratio
  "Estimate the density ratio r(x) = g(x) / f(x) directly from reference sample
  `ref` (F) and test sample `test` (G) via Stefanyuk's (1986) Tikhonov-
  regularized Fredholm normal equations on K pooled empirical quantile knots.
  Returns {:knots double-array :p double-array :q double-array :r double-array}."
  ([ref test] (stefanyuk-ratio ref test {}))
  ([ref test opts]
   (let [cfg (merge stefanyuk-defaults opts)
         xs (as-doubles ref)
         ys (as-doubles test)
         K (max 2 (long (:K cfg)))]
     (when (or (zero? (alength xs)) (zero? (alength ys)))
       (throw (ex-info "stefanyuk-ratio requires non-empty samples"
                       {:n-ref (alength xs) :n-test (alength ys)})))
     (let [knots (pooled-knots xs ys K)
           p (bin-masses xs knots)
           q (bin-masses ys knots)
           r (if (<= (alength knots) 1) (double-array [1.0]) (solve-ratio p q cfg))]
       {:knots knots :p p :q q :r r}))))

(defn- expected-log-ratio ^double [^doubles masses ^doubles r ^double r-floor]
  (let [K (alength masses)]
    (loop [k 0 acc 0.0]
      (if (< k K)
        (recur (inc k) (+ acc (* (aget masses k)
                                 (Math/log (max r-floor (aget r k))))))
        acc))))

(defn- disorder-on-knots ^double [^doubles xs ^doubles ys ^doubles knots cfg]
  (let [p (bin-masses xs knots)
        q (bin-masses ys knots)
        rf (double (:r-floor cfg))
        r-gf (solve-ratio p q cfg)
        r-fg (solve-ratio q p cfg)]
    (max 0.0 (* 0.5 (+ (expected-log-ratio q r-gf rf)
                       (expected-log-ratio p r-fg rf))))))

(defn stefanyuk-disorder
  "Symmetric Stefanyuk disorder score:
    D(F, G) = 0.5 * (E_G[log r_{G/F}(Y)] + E_F[log r_{F/G}(X)]) >= 0."
  (^double [ref test] (stefanyuk-disorder ref test {}))
  (^double [ref test opts]
   (let [cfg (merge stefanyuk-defaults opts)
         xs (as-doubles ref)
         ys (as-doubles test)]
     (if (or (zero? (alength xs)) (zero? (alength ys)))
       0.0
       (let [knots (pooled-knots xs ys (max 2 (long (:K cfg))))]
         (if (<= (alength knots) 1)
           0.0
           (disorder-on-knots xs ys knots cfg)))))))

(defn make-stefanyuk-detector
  "Create a sliding two-window Stefanyuk disorder detector. Evaluates every
  `stride` observations once 2*`window` points are buffered. Options: :window
  (50), :stride (10), :threshold (0.28), :K (12), :alpha (0.005), :eps (1e-6),
  :r-floor (1e-3)."
  ([] (make-stefanyuk-detector {}))
  ([{:keys [window stride threshold K alpha eps r-floor]
     :or {window 50 stride 10 threshold 0.28 K 12 alpha 0.005 eps 1e-6 r-floor 1e-3}}]
   (let [th (check-finite! "stefanyuk :threshold" threshold)
         a (check-finite! "stefanyuk :alpha" alpha)
         e (check-finite! "stefanyuk :eps" eps)
         rf (check-finite! "stefanyuk :r-floor" r-floor)]
     (when (or (neg? th) (not (pos? a)) (not (pos? e)) (not (pos? rf)))
       (throw (ex-info "stefanyuk detector hyperparameters must be valid"
                       {:threshold th :alpha a :eps e :r-floor rf})))
     {:type :stefanyuk
      :window (max 4 (long window))
      :stride (max 1 (long stride))
      :threshold th
      :K (max 2 (long K))
      :alpha a
      :eps e
      :r-floor rf
      :buf [] :n 0 :disorder 0.0 :alarms [] :last-alarm nil})))

(defn- ring-push [buf x cap]
  (let [v (conj (vec buf) (double x))
        n (count v)
        c (long cap)]
    (if (> n c) (subvec v (- n c)) v)))

(defn- stefanyuk-check [st buf' n']
  (let [w (long (:window st))
        d (stefanyuk-disorder (double-array (subvec buf' 0 w))
                              (double-array (subvec buf' w (* 2 w)))
                              st)
        fired? (>= d (double (:threshold st)))]
    (assoc st :buf buf' :n n' :disorder d
           :last-alarm (when fired? :disorder)
           :alarms (if fired?
                     (conj (vec (:alarms st)) {:event n' :kind :disorder :score d})
                     (:alarms st)))))

(defn- advance-window [st {:keys [label cap check-fn]} x]
  (let [v (check-finite! label x)
        buf' (ring-push (:buf st) v cap)
        n' (inc (long (:n st)))]
    (if (and (= (count buf') (long cap))
             (zero? (mod (- n' (long cap)) (long (:stride st)))))
      (check-fn st buf' n')
      (assoc st :buf buf' :n n' :last-alarm nil))))

(defn stefanyuk-step
  "Advance a sliding two-window Stefanyuk detector by one finite scalar value.
  Clears :last-alarm on non-alarm steps; sets :last-alarm :disorder when D >= threshold."
  [st x]
  (advance-window st {:label "stefanyuk value" :cap (* 2 (long (:window st)))
                      :check-fn stefanyuk-check} x))

;; --- E.20 Darkhovsky (1976) nonparametric rank U-statistic (Pettitt) --------

(defn- tie-end ^long [^doubles xs idx ^long i ^long n]
  (let [v (aget xs (long (nth idx i)))]
    (loop [k (inc i)]
      (if (and (< k n) (== (aget xs (long (nth idx k))) v))
        (recur (inc k))
        k))))

(defn- assign-midrank! [^doubles ranks idx ^long i ^long j]
  (let [mr (* 0.5 (+ (double (inc i)) (double j)))]
    (loop [k i]
      (when (< k j)
        (aset ranks (long (nth idx k)) mr)
        (recur (inc k))))))

(defn- midranks ^doubles [^doubles xs]
  (let [n (alength xs)
        idx (vec (sort-by (fn [^long i] (aget xs i)) (range n)))
        ranks (double-array n)]
    (loop [i 0]
      (when (< i n)
        (let [j (tie-end xs idx i n)]
          (assign-midrank! ranks idx i j)
          (recur j))))
    ranks))

(defn- max-rank-u [^doubles ranks ^long n]
  (let [np1 (double (inc n))]
    (loop [i 0 prefix 0.0 best-t 1 best-signed 0.0 best-u -1.0]
      (if (< i (dec n))
        (let [t (inc i)
              p' (+ prefix (aget ranks i))
              u-signed (- (* (double t) np1) (* 2.0 p'))
              u (Math/abs u-signed)]
          (if (> u best-u)
            (recur (inc i) p' t u-signed u)
            (recur (inc i) p' best-t best-signed best-u)))
        [best-t best-signed best-u]))))

(defn darkhovsky-scan
  "Exact O(n log n) Darkhovsky (1976) / Pettitt rank U-statistic scan over `xs`:
    U(t) = t * (n + 1) - 2 * sum_{i <= t} R_i  (exact midranks for ties).
  Returns {:tau 1-based-split :u-signed U(tau) :u-max |U(tau)| :p-approx p :z-stat z}."
  [xs]
  (let [arr (as-doubles xs)
        n (alength arr)]
    (if (< n 4)
      {:tau 0 :u-signed 0.0 :u-max 0.0 :p-approx 1.0 :z-stat 0.0}
      (let [[best-t best-signed best-u] (max-rank-u (midranks arr) n)
            dn (double n)
            denom (+ (* dn dn dn) (* dn dn))]
        {:tau best-t :u-signed best-signed :u-max best-u
         :p-approx (min 1.0 (* 2.0 (Math/exp (/ (* -6.0 best-u best-u) denom))))
         :z-stat (/ best-u (Math/sqrt (/ denom 6.0)))}))))

(defn darkhovsky-scale-scan
  "Darkhovsky rank U-statistic applied to centered absolute deviations
  |x_i - median(x)| to detect zero-mean variance/dispersion shifts."
  [xs]
  (let [arr (as-doubles xs)
        n (alength arr)]
    (if (< n 4)
      {:tau 0 :u-signed 0.0 :u-max 0.0 :p-approx 1.0 :z-stat 0.0}
      (let [sorted (java.util.Arrays/copyOf arr n)
            _ (java.util.Arrays/sort sorted)
            med (if (odd? n)
                  (aget sorted (quot n 2))
                  (* 0.5 (+ (aget sorted (dec (quot n 2)))
                            (aget sorted (quot n 2)))))
            devs (double-array n)]
        (dotimes [i n] (aset devs i (Math/abs (- (aget arr i) med))))
        (darkhovsky-scan devs)))))

(defn make-darkhovsky-detector
  "Create a sliding-window Darkhovsky change-point detector.
  Options: :window (100), :stride (10), :p-threshold (0.005),
  :mode (:location | :scale | :both, default :location)."
  ([] (make-darkhovsky-detector {}))
  ([{:keys [window stride p-threshold mode]
     :or {window 100 stride 10 p-threshold 0.005 mode :location}}]
   (when-not (contains? #{:location :scale :both} mode)
     (throw (ex-info "darkhovsky :mode must be :location, :scale, or :both" {:mode mode})))
   (let [pth (check-finite! "darkhovsky :p-threshold" p-threshold)]
     (when-not (and (pos? pth) (<= pth 1.0))
       (throw (ex-info "darkhovsky :p-threshold must be in (0, 1]" {:p-threshold p-threshold})))
     {:type :darkhovsky
      :window (max 8 (long window))
      :stride (max 1 (long stride))
      :p-threshold pth
      :mode mode
      :buf [] :n 0 :tau nil :p-approx 1.0 :z-stat 0.0 :alarms [] :last-alarm nil})))

(defn- eval-darkhovsky-mode [mode ^doubles arr ^double p-th]
  (case mode
    :location
    (let [r (darkhovsky-scan arr)]
      (assoc r :fired? (<= (double (:p-approx r)) p-th) :kind :location))
    :scale
    (let [r (darkhovsky-scale-scan arr)]
      (assoc r :fired? (<= (double (:p-approx r)) p-th) :kind :scale))
    :both
    (let [half (* 0.5 p-th)
          r1 (darkhovsky-scan arr)
          r2 (darkhovsky-scale-scan arr)
          f1 (<= (double (:p-approx r1)) half)
          f2 (<= (double (:p-approx r2)) half)]
      (if (<= (double (:p-approx r1)) (double (:p-approx r2)))
        (assoc r1 :fired? (or f1 f2) :kind (if f1 :location :scale))
        (assoc r2 :fired? (or f1 f2) :kind (if f2 :scale :location))))))

(defn- darkhovsky-check [st buf' n']
  (let [w (long (:window st))
        {:keys [tau p-approx z-stat fired? kind]}
        (eval-darkhovsky-mode (:mode st) (double-array buf') (double (:p-threshold st)))
        abs-tau (+ (- n' w) (long tau))]
    (assoc st :buf buf' :n n' :tau abs-tau :p-approx p-approx :z-stat z-stat
           :last-alarm (when fired? kind)
           :alarms (if fired?
                     (conj (vec (:alarms st))
                           {:event n' :kind kind :tau abs-tau :p-approx p-approx :z-stat z-stat})
                     (:alarms st)))))

(defn darkhovsky-step
  "Advance a sliding-window Darkhovsky detector by one finite scalar value."
  [st x]
  (advance-window st {:label "darkhovsky value" :cap (long (:window st))
                      :check-fn darkhovsky-check} x))

;; --- Input-adaptive auto-selector (CUSUM / E.20 Darkhovsky / E.22 Stefanyuk)

(defn- sorted-median ^double [^doubles sorted]
  (let [n (alength sorted) mid (quot n 2)]
    (if (odd? n)
      (aget sorted mid)
      (* 0.5 (+ (aget sorted (dec mid)) (aget sorted mid))))))

(defn- window-moments [^doubles xs]
  (let [n (alength xs)
        dn (double n)
        mean (/ (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget xs i))) s)) dn)]
    (loop [i 0 s2 0.0 s3 0.0 s4 0.0]
      (if (< i n)
        (let [d (- (aget xs i) mean) d2 (* d d)]
          (recur (inc i) (+ s2 d2) (+ s3 (* d2 d)) (+ s4 (* d2 d2))))
        {:m2 (/ s2 dn) :m3 (/ s3 dn) :m4 (/ s4 dn)}))))

(defn- robust-mad-outliers [^doubles arr ^double med]
  (let [n (alength arr)
        devs (double-array n)]
    (dotimes [i n] (aset devs i (Math/abs (- (aget arr i) med))))
    (java.util.Arrays/sort devs)
    (let [mad (max 1e-9 (* 1.4826 (sorted-median devs)))
          out (loop [i 0 c 0]
                (if (< i n)
                  (recur (inc i) (if (> (aget devs i) (* 3.5 mad)) (inc c) c))
                  c))]
      [mad (/ (double out) (double (max 1 n)))])))

(defn window-stats
  "Robust location/scale and tail/shape diagnostics on sample `xs`:
  {:med :mad :out-frac :kurt :sarle} where :out-frac is the fraction of points
  beyond 3.5*MAD, :kurt is sample excess kurtosis, and :sarle is Sarle's
  bimodality coefficient (skew^2 + 1) / (kurt + 3)."
  [xs]
  (let [arr (as-doubles xs)
        n (alength arr)]
    (when (zero? n)
      (throw (ex-info "window-stats requires a non-empty sample" {:n 0})))
    (let [sorted (java.util.Arrays/copyOf arr n)
          _ (java.util.Arrays/sort sorted)
          med (sorted-median sorted)
          [mad out-frac] (robust-mad-outliers arr med)
          {:keys [^double m2 ^double m3 ^double m4]} (window-moments arr)
          sd (Math/sqrt (max 1e-18 m2))
          skew (/ m3 (max 1e-18 (* sd sd sd)))
          kurt (- (/ m4 (max 1e-18 (* m2 m2))) 3.0)]
      {:med med :mad mad :out-frac out-frac :kurt kurt
       :sarle (/ (+ (* skew skew) 1.0) (max 1e-9 (+ kurt 3.0)))})))

(defn classify-stream
  "Classify a stream from reference window `ref` and optional test window `tst`
  to select the best change detector:
  - :heavy-tail -> :darkhovsky (high outlier rate or heavy kurtosis)
  - :shape      -> :stefanyuk (unimodal-to-bimodal shape shift in Sarle b)
  - :clean      -> :cusum (fast sub-Gaussian mean detection + scale guard)."
  ([ref] (classify-stream ref nil))
  ([ref tst]
   (let [rs (window-stats ref)
         ts (when (seq tst) (window-stats tst))
         heavy? (or (> (double (:out-frac rs)) 0.015) (> (double (:kurt rs)) 1.4))
         shape? (and ts (not heavy?)
                     (>= (double (:sarle ts)) 0.48)
                     (> (- (double (:sarle ts)) (double (:sarle rs))) 0.08))
         regime (cond heavy? :heavy-tail shape? :shape :else :clean)
         detector (case regime :heavy-tail :darkhovsky :shape :stefanyuk :cusum)]
     {:regime regime :detector detector :ref-stats rs :tst-stats ts})))

(defn- pure-cusum-step [c ^double x ^double k ^double h]
  (let [cp (max 0.0 (+ (double (:cp c)) (- x k)))
        cn (max 0.0 (+ (double (:cn c)) (- (- x) k)))
        alarm (cond (>= cp h) :upper (>= cn h) :lower :else nil)]
    {:cp (if alarm 0.0 cp) :cn (if alarm 0.0 cn) :last-alarm alarm}))

(def ^:private empty-cusum {:cp 0.0 :cn 0.0 :last-alarm nil})

(defn make-auto-detector
  "Create an input-adaptive change-point detector that automatically selects
  CUSUM, E.20 Darkhovsky, or E.22 Stefanyuk from empirical stream statistics:
  - Warmup (n < 2*window): optional immediate CUSUM (:warmup-cusum?, default
    true for instant shock safety; set false for window-only calibration).
  - Heavy-tailed/outlier streams: disables CUSUM and routes to Darkhovsky :both.
  - Shape/bimodal shifts: routes to Stefanyuk density-ratio disorder.
  - Clean sub-Gaussian streams: runs fast standardized CUSUM + periodic
    Darkhovsky-scale dispersion guard."
  ([] (make-auto-detector {}))
  ([{:keys [window stride p-threshold stef-threshold knots alpha warmup-cusum?
            cusum-k cusum-h]
     :or {window 50 stride 10 p-threshold 0.005 stef-threshold 0.24
          knots 12 alpha 0.002 warmup-cusum? true cusum-k 0.6 cusum-h 7.5}}]
   (let [pth (check-finite! "auto :p-threshold" p-threshold)
         sth (check-finite! "auto :stef-threshold" stef-threshold)
         a (check-finite! "auto :alpha" alpha)
         ck (check-finite! "auto :cusum-k" cusum-k)
         ch (check-finite! "auto :cusum-h" cusum-h)]
     (when-not (and (pos? pth) (<= pth 1.0) (not (neg? sth)) (pos? a) (not (neg? ck)) (pos? ch))
       (throw (ex-info "auto-detector hyperparameters must be valid"
                       {:p-threshold pth :stef-threshold sth :alpha a :cusum-k ck :cusum-h ch})))
     {:type :auto
      :window (max 12 (long window))
      :stride (max 1 (long stride))
      :p-threshold pth
      :stef-threshold sth
      :knots (max 4 (long knots))
      :alpha a
      :warmup-cusum? (boolean warmup-cusum?)
      :cusum-k ck
      :cusum-h ch
      :buf [] :n 0 :cusum empty-cusum :heavy-ema 0.0
      :ref-stats nil :active-regime :warmup :active-detector :warmup
      :alarms [] :last-alarm nil})))

(defn- record-auto-alarm [st buf' n' {:keys [kind detector]}]
  (let [al (when kind {:event n' :kind kind :detector detector :regime (:active-regime st)})]
    (assoc st :buf buf' :n n' :active-detector detector :last-alarm kind
           :alarms (if al (conj (vec (:alarms st)) al) (:alarms st)))))

(defn- refresh-auto-regime [st buf']
  (let [w (long (:window st))
        ref (double-array (subvec buf' 0 w))
        tst (double-array (subvec buf' w (* 2 w)))
        {:keys [regime ref-stats]} (classify-stream ref tst)
        now-heavy? (= :heavy-tail regime)
        ema (+ (* 0.85 (double (:heavy-ema st))) (if now-heavy? 0.15 0.0))
        regime' (if (or now-heavy? (> ema 0.06)) :heavy-tail regime)
        reset-cusum? (= :warmup (:active-regime st))]
    (cond-> (assoc st :ref-stats ref-stats :heavy-ema ema :active-regime regime')
      reset-cusum? (assoc :cusum empty-cusum))))

(defn- auto-warmup-step [st buf' n' ^double v]
  (if (:warmup-cusum? st)
    (let [c' (pure-cusum-step (:cusum st) v 0.5 5.0)]
      (record-auto-alarm (assoc st :cusum c' :active-regime :warmup)
                         buf' n' {:kind (:last-alarm c') :detector :cusum}))
    (assoc st :buf buf' :n n' :active-regime :warmup :active-detector :warmup :last-alarm nil)))

(defn- auto-heavy-step [st buf' n' check-win?]
  (let [st0 (assoc st :cusum empty-cusum)]
    (if-not check-win?
      (record-auto-alarm st0 buf' n' {:kind nil :detector :darkhovsky})
      (let [{:keys [fired? kind]} (eval-darkhovsky-mode :both (double-array buf') (double (:p-threshold st0)))]
        (record-auto-alarm st0 buf' n' {:kind (when fired? kind) :detector :darkhovsky})))))

(defn- auto-shape-step [st buf' n' check-win?]
  (let [st0 (assoc st :cusum empty-cusum)]
    (if-not check-win?
      (record-auto-alarm st0 buf' n' {:kind nil :detector :stefanyuk})
      (let [w (long (:window st0))
            d (stefanyuk-disorder (double-array (subvec buf' 0 w))
                                  (double-array (subvec buf' w (* 2 w)))
                                  (assoc st0 :K (:knots st0)))
            fired? (>= d (double (:stef-threshold st0)))]
        (record-auto-alarm st0 buf' n' {:kind (when fired? :disorder) :detector :stefanyuk})))))

(defn- auto-clean-step [st {:keys [buf' n' v check-win?]}]
  (let [rs (:ref-stats st)
        z (/ (- (double v) (double (:med rs))) (double (:mad rs)))
        zc (max -3.5 (min 3.5 z))
        c' (pure-cusum-step (:cusum st) zc (double (:cusum-k st)) (double (:cusum-h st)))
        scale-p (* 0.4 (double (:p-threshold st)))
        sc? (and check-win? (<= (double (:p-approx (darkhovsky-scale-scan (double-array buf')))) scale-p))
        c-alarm (:last-alarm c')
        kind (or c-alarm (when sc? :scale))
        det (if c-alarm :cusum (if sc? :darkhovsky-scale :cusum))]
    (record-auto-alarm (assoc st :cusum (if kind empty-cusum c')) buf' n' {:kind kind :detector det})))

(defn auto-step
  "Advance an input-adaptive auto change detector by one finite scalar value."
  [st x]
  (let [v (check-finite! "auto-detector value" x)
        cap (* 2 (long (:window st)))
        buf' (ring-push (:buf st) v cap)
        n' (inc (long (:n st)))
        check-win? (and (= (count buf') cap)
                        (zero? (mod (- n' cap) (long (:stride st)))))]
    (if (< n' cap)
      (auto-warmup-step st buf' n' v)
      (let [st1 (if (or check-win? (nil? (:ref-stats st))) (refresh-auto-regime st buf') st)]
        (case (:active-regime st1)
          :heavy-tail (auto-heavy-step st1 buf' n' check-win?)
          :shape (auto-shape-step st1 buf' n' check-win?)
          (auto-clean-step st1 {:buf' buf' :n' n' :v v :check-win? check-win?}))))))
