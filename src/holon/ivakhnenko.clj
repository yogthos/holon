(ns holon.ivakhnenko
  "Opt-in predictive filtering, nonstationary cycle forecasting, attribute
  selection, and offline GMDH polynomial discovery from A. G. Ivakhnenko &
  V. G. Lapa (1965, 'Cybernetic Predicting Devices') and Ivakhnenko (1968,
  GMDH; issue #181 E.3):

  - Ch. 2: Brown's double exponential smoothing (linear-trend extrapolator).
  - Ch. 3: Combined method for nonstationary cycles (Farmer characteristic
    components + online ridge re-estimation of mode coefficients c_k as each
    prefix observation arrives, eqs. 146-151).
  - Ch. 4: Attribute usefulness criteria — Distinguished Disputes (D_p) and
    Resolving Power (R) — to prune noisy sensory channels before prototype or
    `holon.readout` SDR classification.
  - E.3 (1968): Deep polynomial GMDH with internal ridge fit and external
    validation selection / early stopping for offline interaction discovery."
  (:require [holon.agent.graph :as graph]))

(set! *unchecked-math* true)

;; --- shared small dense linear solver (partial pivoting) --------------------

(defn- pivot-row ^long [^doubles M ^long n ^long k]
  (loop [i (inc k) best k bv (Math/abs (aget M (+ (* k n) k)))]
    (if (< i n)
      (let [v (Math/abs (aget M (+ (* i n) k)))]
        (if (> v bv) (recur (inc i) i v) (recur (inc i) best bv)))
      best)))

(defn- swap-rows! [{:keys [^doubles M ^doubles rhs ^long n]} ^long r1 ^long r2]
  (when (not= r1 r2)
    (dotimes [j n]
      (let [p1 (+ (* r1 n) j) p2 (+ (* r2 n) j) tmp (aget M p1)]
        (aset M p1 (aget M p2))
        (aset M p2 tmp)))
    (let [tmp (aget rhs r1)]
      (aset rhs r1 (aget rhs r2))
      (aset rhs r2 tmp))))

(defn- elim-row! [{:keys [^doubles M ^doubles rhs ^long n]} ^long k ^long i ^double diag]
  (let [f (/ (aget M (+ (* i n) k)) diag)]
    (dotimes [d (- n k)]
      (let [j (+ k d) idx (+ (* i n) j)]
        (aset M idx (- (aget M idx) (* f (aget M (+ (* k n) j)))))))
    (aset rhs i (- (aget rhs i) (* f (aget rhs k))))))

(defn- eliminate-below! [{:keys [^doubles M ^long n] :as sys} ^long k]
  (let [diag (aget M (+ (* k n) k))]
    (when (> (Math/abs diag) 1e-14)
      (loop [i (inc k)]
        (when (< i n)
          (elim-row! sys k i diag)
          (recur (inc i)))))))

(defn- back-substitute ^doubles [{:keys [^doubles M ^doubles rhs ^long n]}]
  (let [x (double-array n)]
    (dotimes [step n]
      (let [i (- (dec n) step)
            diag (aget M (+ (* i n) i))
            row (* i n)
            s (loop [j (inc i) acc 0.0]
                (if (< j n)
                  (recur (inc j) (+ acc (* (aget M (+ row j)) (aget x j))))
                  acc))]
        (aset x i (if (> (Math/abs diag) 1e-14) (/ (- (aget rhs i) s) diag) 0.0))))
    x))

(defn- solve-linear ^doubles [^doubles A ^doubles b ^long n]
  (let [sys {:M (java.util.Arrays/copyOf A (* n n))
             :rhs (java.util.Arrays/copyOf b n)
             :n n}]
    (dotimes [k n]
      (swap-rows! sys k (pivot-row (:M sys) n k))
      (eliminate-below! sys k))
    (back-substitute sys)))

(defn- as-doubles ^doubles [xs]
  (if (instance? (Class/forName "[D") xs) xs (double-array (map double xs))))

;; --- Ch. 2: Brown's double exponential smoothing ----------------------------

(defn make-brown-filter
  "Create a Brown double-exponential trend filter (Ch. 2 pp. 88-97).
  Options: :alpha smoothing rate in (0, 1) (default 0.25), :non-negative? (default false)."
  ([] (make-brown-filter {}))
  ([{:keys [alpha non-negative?] :or {alpha 0.25 non-negative? false}}]
   (let [a (double alpha)]
     (when-not (< 0.0 a 1.0)
       (throw (ex-info "brown filter :alpha must be in (0, 1)" {:alpha alpha})))
     {:alpha a :non-negative? (boolean non-negative?) :s1 nil :s2 nil :n 0})))

(defn brown-step
  "Update a Brown double-exponential filter with observation `y`."
  [{:keys [alpha s1 s2 n] :as st} y]
  (let [y (double y)
        a (double alpha)
        s1' (if (nil? s1) y (+ (* a y) (* (- 1.0 a) (double s1))))
        s2' (if (nil? s2) y (+ (* a s1') (* (- 1.0 a) (double s2))))]
    (assoc st :s1 s1' :s2 s2' :n (inc (long n)))))

(defn brown-forecast
  "Forecast `horizon` steps ahead using Brown's level a = 2*S1 - S2 and
  slope b = (alpha/(1-alpha))*(S1 - S2)."
  (^double [st] (brown-forecast st 1))
  (^double [{:keys [alpha s1 s2 non-negative?]} horizon]
   (if (nil? s1)
     0.0
     (let [a (double alpha)
           level (- (* 2.0 (double s1)) (double s2))
           slope (* (/ a (- 1.0 a)) (- (double s1) (double s2)))
           raw (+ level (* (double horizon) slope))]
       (if non-negative? (max 0.0 raw) raw)))))

;; --- Ch. 3: Combined method (characteristic components + online c_k) --------

(defn- cycle-mean ^doubles [cycles ^long N]
  (let [inv-m (/ 1.0 (double (count cycles)))
        out (double-array N)]
    (doseq [^doubles c cycles]
      (dotimes [j N] (aset out j (+ (aget out j) (* inv-m (aget c j))))))
    out))

(defn- centered-cycles [cycles ^doubles mu ^long N]
  (mapv (fn [^doubles c]
          (let [d (double-array N)]
            (dotimes [j N] (aset d j (- (aget c j) (aget mu j))))
            d))
        cycles))

(defn- sample-cov-entry ^double [centered ^long i ^long j ^double inv-m]
  (* inv-m (reduce + 0.0 (map #(* (aget ^doubles % i) (aget ^doubles % j)) centered))))

(defn- validate-matrix [caller rows]
  (when (empty? rows)
    (throw (ex-info (str caller " requires non-empty input") {})))
  (let [arrs (mapv as-doubles rows)
        d (alength ^doubles (first arrs))]
    (when-not (pos? d)
      (throw (ex-info (str caller " requires positive row width") {:width d})))
    (doseq [[^long idx ^doubles row] (map-indexed vector arrs)]
      (when-not (= d (alength row))
        (throw (ex-info (str caller " row width mismatch")
                        {:index idx :expected d :got (alength row)}))))
    [arrs d]))

(defn fit-characteristic-components
  "Fit Farmer / Ivakhnenko Ch. 3 centered characteristic components (top-K
  principal eigenmodes of historical cycles of equal length N)."
  ([cycles] (fit-characteristic-components cycles 2))
  ([cycles K]
   (let [[arrs N] (validate-matrix "fit-characteristic-components" cycles)
         K (min N (max 1 (long K)))
         mu (cycle-mean arrs N)
         centered (centered-cycles arrs mu N)
         inv-m (/ 1.0 (double (count arrs)))
         cov (vec (for [i (range N)]
                    (vec (for [j (range N)] (sample-cov-entry centered i j inv-m)))))
         eig (graph/symmetric-eigen cov)]
     {:mean mu
      :components (mapv double-array (take K (:vectors eig)))
      :values (vec (take K (:values eig)))
      :length N
      :k K})))

(defn- prefix-gram-and-rhs [components ^doubles dev-obs ^long n ^double reg]
  (let [K (count components)
        G (double-array (* K K))
        rhs (double-array K)
        ip (fn [^doubles a ^doubles b]
             (reduce + 0.0 (map #(* (aget a (long %)) (aget b (long %))) (range n))))]
    (dotimes [a K]
      (let [^doubles fa (nth components a)]
        (aset rhs a (ip fa dev-obs))
        (dotimes [b K]
          (aset G (+ (* a K) b) (+ (ip fa (nth components b)) (if (= a b) reg 0.0))))))
    [G rhs]))

(defn combined-predict
  "Ivakhnenko Ch. 3 combined prediction (eqs. 146-151): given a fitted
  characteristic-components model and an observed prefix `prefix-obs` of length
  n <= N, solve for mode weights c_k with ridge `reg` and return the predicted
  full-cycle double-array (length N)."
  (^doubles [model prefix-obs] (combined-predict model prefix-obs {}))
  (^doubles [{:keys [^doubles mean components ^long length ^long k]} prefix-obs
             {:keys [reg non-negative?] :or {reg 0.25 non-negative? false}}]
   (let [reg (double reg)]
     (when (neg? reg)
       (throw (ex-info "combined-predict :reg must be non-negative" {:reg reg})))
     (let [obs (as-doubles prefix-obs)
           n (min length (alength obs))
           dev (double-array n)
           _ (dotimes [j n] (aset dev j (- (aget obs j) (aget mean j))))
           [G rhs] (prefix-gram-and-rhs components dev n reg)
           coeffs (solve-linear G rhs k)
           out (double-array length)]
       (dotimes [j length]
         (let [delta (loop [m 0 s 0.0]
                       (if (< m k)
                         (recur (inc m) (+ s (* (aget coeffs m) (aget ^doubles (nth components m) j))))
                         s))
               v (+ (aget mean j) delta)]
           (aset out j (if non-negative? (max 0.0 v) v))))
       out))))

;; --- Ch. 4: Distinguished Disputes (D_p) & Resolving Power (R) --------------

(defn- class-mean-var [xs ^long n-feat]
  (let [n (double (max 1 (count xs)))
        mu (double-array n-feat)
        va (double-array n-feat)]
    (doseq [^doubles x xs]
      (dotimes [f n-feat] (aset mu f (+ (aget mu f) (/ (aget x f) n)))))
    (doseq [^doubles x xs]
      (dotimes [f n-feat]
        (let [d (- (aget x f) (aget mu f))]
          (aset va f (+ (aget va f) (/ (* d d) n))))))
    {:mean mu :var va}))

(defn- class-stats [X Y ^long n-classes]
  (when-not (pos? n-classes)
    (throw (ex-info "n-classes must be positive" {:n-classes n-classes})))
  (let [[arrs n-feat] (validate-matrix "class-stats" X)
        ys (vec Y)]
    (when-not (= (count arrs) (count ys))
      (throw (ex-info "X and Y must have matching lengths"
                      {:x (count arrs) :y (count ys)})))
    (let [by-c (group-by second (map vector arrs ys))]
      {:n-feat n-feat
       :stats (mapv #(class-mean-var (map first (get by-c %)) n-feat) (range n-classes))})))

(defn- pair-separated? [s1 s2 ^long f ^double sep-thresh]
  (let [m1 (aget ^doubles (:mean s1) f)
        m2 (aget ^doubles (:mean s2) f)
        v1 (aget ^doubles (:var s1) f)
        v2 (aget ^doubles (:var s2) f)]
    (>= (/ (Math/abs (- m1 m2)) (Math/sqrt (+ v1 v2 1e-9))) sep-thresh)))

(defn- feature-disputes [stats ^long n-classes ^long f ^double sep-thresh]
  (let [pairs (for [c1 (range n-classes) c2 (range (inc c1) n-classes)] [c1 c2])
        hits (count (filter (fn [[c1 c2]]
                              (pair-separated? (nth stats c1) (nth stats c2) f sep-thresh))
                            pairs))]
    (/ (double hits) (max 1.0 (double (count pairs))))))

(defn distinguished-disputes
  "Ivakhnenko Ch. 4 D_p criterion (pp. 187, 210): rank features by the fraction
  of distinct class pairs whose poles are separated by at least `sep-threshold`
  pooled standard deviations (default 0.75). Returns descending vector of
  {:feature idx :dp score}."
  ([X Y n-classes] (distinguished-disputes X Y n-classes {}))
  ([X Y n-classes {:keys [sep-threshold] :or {sep-threshold 0.75}}]
   (let [nc (long n-classes)
         {:keys [n-feat stats]} (class-stats X Y nc)
         th (double sep-threshold)]
     (->> (range n-feat)
          (map (fn [f] {:feature f :dp (feature-disputes stats nc f th)}))
          (sort-by (fn [{:keys [feature dp]}] [(- (double dp)) feature]))
          vec))))

(defn- pole-l1-distance ^double [^doubles p1 ^doubles p2 feats]
  (reduce + 0.0 (map #(Math/abs (- (aget p1 (long %)) (aget p2 (long %)))) feats)))

(defn resolving-power
  "Ivakhnenko Ch. 4 Resolving Power R(S) (pp. 217-220): minimum L1 separation
  between any two class poles over feature index subset `feats`."
  ^double [poles feats]
  (let [C (count poles)
        dists (for [i (range C) j (range (inc i) C)]
                (pole-l1-distance (nth poles i) (nth poles j) feats))]
    (if (seq dists) (double (reduce min dists)) 0.0)))

(defn select-by-resolving-power
  "Forward greedy selection of `k-select` features maximizing Ivakhnenko's
  Resolving Power R(S) across class poles. Returns {:selected :resolving-power :poles}."
  [X Y n-classes k-select]
  (let [{:keys [n-feat stats]} (class-stats X Y (long n-classes))
        poles (mapv :mean stats)
        k (min (long n-feat) (max 1 (long k-select)))]
    (loop [chosen [] remaining (vec (range n-feat))]
      (if (or (>= (count chosen) k) (empty? remaining))
        {:selected chosen :resolving-power (resolving-power poles chosen) :poles poles}
        (let [best (apply max-key #(resolving-power poles (conj chosen %)) remaining)]
          (recur (conj chosen best) (vec (remove #{best} remaining))))))))

;; --- E.3 (1968): Deep polynomial GMDH (offline interaction discovery) -------

(defn- pair-features! [^doubles phi ^double u ^double v]
  (aset phi 0 1.0) (aset phi 1 u) (aset phi 2 v)
  (aset phi 3 (* u u)) (aset phi 4 (* v v)) (aset phi 5 (* u v)))

(defn- eval-pair ^double [^doubles c ^double u ^double v]
  (+ (aget c 0) (* (aget c 1) u) (* (aget c 2) v)
     (* (aget c 3) u u) (* (aget c 4) v v) (* (aget c 5) u v)))

(defn- accumulate-pair! [^doubles G ^doubles rhs ^doubles phi ^double y]
  (dotimes [a 6]
    (let [pa (aget phi a)]
      (aset rhs a (+ (aget rhs a) (* pa y)))
      (dotimes [b 6]
        (let [pos (+ (* a 6) b)]
          (aset G pos (+ (aget G pos) (* pa (aget phi b)))))))))

(defn- fit-pair-neuron ^doubles [{:keys [X y]} ^long ui ^long vi ^double lam]
  (let [G (double-array 36)
        rhs (double-array 6)
        phi (double-array 6)]
    (dotimes [i (count X)]
      (let [^doubles row (nth X i)]
        (pair-features! phi (aget row ui) (aget row vi))
        (accumulate-pair! G rhs phi (double (nth y i)))))
    (dotimes [a 6] (let [p (+ (* a 6) a)] (aset G p (+ (aget G p) lam))))
    (solve-linear G rhs 6)))

(defn- val-rmse ^double [{:keys [X y]} ^long ui ^long vi ^doubles c]
  (let [se (reduce + 0.0
                   (map (fn [^doubles row tgt]
                          (let [e (- (eval-pair c (aget row ui) (aget row vi)) (double tgt))]
                            (* e e)))
                        X y))]
    (Math/sqrt (/ se (double (max 1 (count X)))))))

(defn- transform-layer [X neurons]
  (mapv (fn [^doubles row]
          (double-array (map (fn [{:keys [i j c]}]
                               (eval-pair c (aget row (long i)) (aget row (long j))))
                             neurons)))
        X))

(defn- fit-gmdh-layer [split-a split-b {:keys [top-k lambda]}]
  (let [d (alength ^doubles (first (:X split-a)))
        lam (double lambda)
        cands (for [i (range d) j (range (inc i) d)
                    :let [c (fit-pair-neuron split-a i j lam)
                          rmse (val-rmse split-b i j c)]]
                {:i i :j j :c c :rmse rmse})]
    (vec (take (long top-k) (sort-by :rmse cands)))))

(defn- gmdh-advance [{:keys [curA curB layers prev-best]} cfg ^long l]
  (let [ranked (fit-gmdh-layer curA curB cfg)
        best (if (seq ranked) (double (:rmse (first ranked))) (double prev-best))
        min-imp (double (:min-improve cfg))
        keep? (if (zero? l)
                (boolean (seq ranked))
                (< best (* (- 1.0 min-imp) (double prev-best))))]
    (when keep?
      {:curA (update curA :X transform-layer ranked)
       :curB (update curB :X transform-layer ranked)
       :layers (conj layers ranked)
       :prev-best best})))

(defn gmdh-fit
  "Fit an Ivakhnenko (1968) deep polynomial GMDH network (E.3): pairwise
  quadratic neurons trained by ridge regression on internal split `train`
  `{:X :y}` and selected by external validation RMSE on `val` `{:X :y}`,
  stopping automatically when relative external RMSE improvement drops below
  :min-improve. Options: :layers (3), :top-k (6), :lambda (1e-2),
  :min-improve (0.05)."
  ([train val] (gmdh-fit train val {}))
  ([train val opts]
   (let [cfg (merge {:layers 3 :top-k 6 :lambda 1e-2 :min-improve 0.05} opts)
         [trX d-tr] (validate-matrix "gmdh-fit train" (:X train))
         [vaX d-va] (validate-matrix "gmdh-fit val" (:X val))
         trY (vec (:y train))
         vaY (vec (:y val))]
     (when-not (and (= d-tr d-va) (>= d-tr 2))
       (throw (ex-info "gmdh-fit requires matching feature width >= 2"
                       {:train-dim d-tr :val-dim d-va})))
     (when-not (and (= (count trX) (count trY)) (= (count vaX) (count vaY)))
       (throw (ex-info "gmdh-fit X and y lengths must match"
                       {:train-x (count trX) :train-y (count trY)
                        :val-x (count vaX) :val-y (count vaY)})))
     (when-not (and (pos? (long (:top-k cfg))) (not (neg? (double (:lambda cfg)))))
       (throw (ex-info "gmdh-fit requires positive :top-k and non-negative :lambda" cfg)))
     (let [init {:curA {:X trX :y trY}
                 :curB {:X vaX :y vaY}
                 :layers []
                 :prev-best Double/POSITIVE_INFINITY}]
       (loop [l 0 st init]
         (if (>= l (long (:layers cfg)))
           {:layers (:layers st) :best-rmse (:prev-best st)}
           (if-let [st' (gmdh-advance st cfg l)]
             (recur (inc l) st')
             {:layers (:layers st) :best-rmse (:prev-best st)})))))))

(defn gmdh-predict
  "Predict scalar output for feature vector `x` from a fitted GMDH model."
  ^double [{:keys [layers]} x]
  (when (empty? layers)
    (throw (ex-info "gmdh-predict requires a fitted model with at least one layer" {})))
  (let [out (reduce (fn [^doubles row neurons]
                      (double-array (map (fn [{:keys [i j c]}]
                                           (eval-pair c (aget row (long i)) (aget row (long j))))
                                         neurons)))
                    (as-doubles x) layers)]
    (aget ^doubles out 0)))

;; --- Input-adaptive forecaster (Combined / Brown / Single EMA) --------------

(defn- linear-trend-params [^doubles xs]
  (let [n (alength xs)
        dn (double n)
        mx (* 0.5 (double (dec n)))
        my (/ (areduce xs i s 0.0 (+ s (aget xs i))) dn)]
    (loop [i 0 xx 0.0 xy 0.0]
      (if (< i n)
        (let [dx (- (double i) mx)]
          (recur (inc i) (+ xx (* dx dx)) (+ xy (* dx (- (aget xs i) my)))))
        [mx my (/ xy (max 1e-12 xx))]))))

(defn- trend-snr ^double [^doubles xs]
  (let [n (alength xs)]
    (if (< n 4)
      0.0
      (let [dn (double n)
            [^double mx ^double my ^double slope] (linear-trend-params xs)
            rss (areduce xs i s 0.0
                         (let [e (- (aget xs i) (+ my (* slope (- (double i) mx))))]
                           (+ s (* e e))))
            resid-sd (Math/sqrt (/ rss (max 1.0 (- dn 2.0))))]
        (/ (* (Math/abs slope) dn) (max 1e-9 resid-sd))))))

(defn- single-ema-forecast ^double [^doubles xs ^double alpha]
  (let [c (- 1.0 alpha)]
    (reduce (fn [^double s ^double x] (+ (* alpha x) (* c s)))
            (aget xs 0) (rest (seq xs)))))

(defn auto-forecast
  "Input-adaptive Ivakhnenko forecaster:
  - Map with `:cycles` and `:prefix` -> routes to Ch. 3 Combined Method
    (returns {:method :combined :forecast double-array :model ...}).
  - 1D numeric series (or `{:series xs :horizon h :alpha a}`) -> measures
    linear trend-to-noise ratio; uses Ch. 2 Brown's Double Exponential
    Smoothing when trend is present (:method :brown), else single EMA
    (:method :ema)."
  ([input] (auto-forecast input {}))
  ([input opts]
   (if (and (map? input) (contains? input :cycles))
     (let [k (long (or (:K input) (:K opts) 3))
           model (fit-characteristic-components (:cycles input) k)]
       {:method :combined :forecast (combined-predict model (:prefix input)) :model model})
     (let [cfg (if (map? input) (merge opts input) (assoc opts :series input))
           xs (as-doubles (:series cfg))
           h (max 1 (long (:horizon cfg 1)))
           a (double (:alpha cfg 0.25))]
       (when (zero? (alength xs))
         (throw (ex-info "auto-forecast requires a non-empty :series" {})))
       (when-not (< 0.0 a 1.0)
         (throw (ex-info "auto-forecast :alpha must be in (0, 1)" {:alpha a})))
       (let [snr (trend-snr xs)]
         (if (> snr 1.5)
           {:method :brown :forecast (brown-forecast (reduce brown-step (make-brown-filter {:alpha a}) (vec xs)) h)
            :trend-snr snr}
           {:method :ema :forecast (single-ema-forecast xs a) :trend-snr snr}))))))
