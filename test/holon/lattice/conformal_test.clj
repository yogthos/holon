(ns holon.lattice.conformal-test
  (:require [augur.math :as am]
            [clojure.test :refer [deftest is testing]]
            [holon.lattice.calibrate :as lcal]
            [holon.lattice.conformal :as conf]
            [holon.lattice.model :as lm]
            [holon.rng :as rng]))

(defn- rand-normal ^double [r]
  (let [u1 (max 1e-12 (rng/next-double! r))
        u2 (rng/next-double! r)]
    (* (Math/sqrt (* -2.0 (Math/log u1)))
       (Math/cos (* 2.0 Math/PI u2)))))

(defn- rand-gamma ^double [r ^double shape]
  (if (< shape 1.0)
    (* (rand-gamma r (+ shape 1.0))
       (Math/pow (max 1e-15 (rng/next-double! r)) (/ 1.0 shape)))
    (let [d (- shape (/ 1.0 3.0))
          c (/ 1.0 (Math/sqrt (* 9.0 d)))]
      (loop []
        (let [x (rand-normal r)
              v0 (+ 1.0 (* c x))]
          (if (<= v0 0.0)
            (recur)
            (let [v (* v0 v0 v0)
                  u (max 1e-15 (rng/next-double! r))]
              (if (or (< u (- 1.0 (* 0.0331 x x x x)))
                      (< (Math/log u) (+ (* 0.5 x x) (* d (+ 1.0 (- v) (Math/log v))))))
                (* d v)
                (recur)))))))))

(defn- rand-student-t ^double [r ^double df]
  (let [z (rand-normal r)
        chi2 (* 2.0 (rand-gamma r (* 0.5 df)))]
    (/ z (Math/sqrt (/ chi2 df)))))

(defn- rand-poisson ^long [r ^double lam]
  (let [L (Math/exp (- lam))]
    (loop [k 0 p 1.0]
      (let [p2 (* p (rng/next-double! r))]
        (if (<= p2 L) k (recur (inc k) p2))))))

(defn- rand-nb ^long [r ^double mean ^double disp]
  (if (<= disp 1.0001)
    (rand-poisson r mean)
    (let [shape (/ mean (- disp 1.0))
          scale (- disp 1.0)]
      (rand-poisson r (* (rand-gamma r shape) scale)))))

(defn- winkler-score ^double [^double lo ^double hi ^double y ^double alpha]
  (let [w (- hi lo)]
    (cond
      (< y lo) (+ w (* (/ 2.0 alpha) (- lo y)))
      (> y hi) (+ w (* (/ 2.0 alpha) (- y hi)))
      :else w)))

(deftest finite-sample-conformal-quantile-and-coverage
  (testing "exact finite-sample order statistic ceil((1 - alpha) * (n + 1)) clamped to [1, n]"
    (is (== 9.0 (conf/conformal-quantile [1 2 3 4 5 6 7 8 9 10] 0.2))) ; ceil(0.8*11)=9 -> 9.0
    (is (== 10.0 (conf/conformal-quantile [1 2 3 4 5 6 7 8 9 10] 0.05))) ; ceil(0.95*11)=11 -> clamped 10
    (is (== 0.0 (conf/conformal-quantile [] 0.2))))
  (testing "split conformal achieves finite-sample marginal coverage >= 1 - alpha on heavy-tailed exchangeable draws"
    (let [r (rng/make-rng 1001)
          alpha 0.1
          cal0 (reduce (fn [c _] (conf/conformal-observe c 0.0 (rand-student-t r 2.5)))
                       (conf/make-conformal {:mode :split :alpha alpha :window 100})
                       (range 100))
          [lo hi] (conf/conformal-interval cal0 0.0)
          hits (count (filter #(<= lo (double %) hi)
                              (repeatedly 1000 #(rand-student-t r 2.5))))
          cov (/ (double hits) 1000.0)]
      (is (>= cov 0.87) (str "expected ~>=0.90 coverage, got " cov))
      (is (<= cov 0.94) (str "expected tight coverage around 0.90, got " cov)))))

(deftest calibrate-widen-by-conformal-modes-preserve-sample-invariants
  (testing "default nil/:default/:conformal-aci modes use ACI conformal and shift q10/q90 accurately"
    (let [r (rng/make-rng 2002)
          raw (double-array (sort (repeatedly 200 #(max 0.0 (Math/expm1 (+ 2.5 (* 0.4 (rand-normal r))))))))
          q10 (am/quantile raw 0.1)
          q50 (am/quantile raw 0.5)
          q90 (am/quantile raw 0.9)
          ;; Feed a batch of wide outcomes so conformal margin > 0
          rows (for [i (range 40)]
                 {:level :l :channel :c :stratum :s
                  :q10 q10 :q50 q50 :q90 q90
                  :actual (max 0.0 (Math/expm1 (+ 2.5 (* 1.1 (if (even? i) 1.0 -1.0)))))})
          conf-state (lcal/learn-by nil {} rows)
          widened (lcal/widen-by nil conf-state [:l :c :s] raw)
          w10 (am/quantile widened 0.1)
          w90 (am/quantile widened 0.9)]
      (is (= :aci (get-in conf-state [[:l :c :s] :mode])))
      (is (= (alength raw) (alength widened)))
      (is (every? #(>= (double %) 0.0) (vec widened)))
      (is (<= w10 q10))
      (is (>= w90 q90))
      ;; Explicit legacy spread mode still available
      (let [sp-state (lcal/learn-by :spread {} rows)
            sp-xs (lcal/widen-by :spread sp-state [:l :c :s] raw)]
        (is (= (alength raw) (alength sp-xs)))))))

(deftest paired-ablation-heavy-tail-and-regime-jump-vs-lattice-calibrate
  (testing "Rolling and ACI conformal beat Holon's learn-spread/learn-coverage on heavy-tailed and regime-jumping streams"
    (let [alpha 0.2
          run-scenario
          (fn [scenario]
            (let [runs
                  (for [seed (range 1 16)
                        :let [r (rng/make-rng (+ 4000 seed))
                              st-cov (atom {})
                              st-spread (atom {})
                              st-aci (atom (conf/make-conformal {:mode :aci :alpha alpha :window 80 :gamma 0.05 :log1p? true}))
                              acc (atom {:cov [0.0 0.0] :spread [0.0 0.0] :aci [0.0 0.0]})
                              batch (atom [])]]
                    (do
                      (dotimes [t 320]
                        (let [mu 2.5
                              samp (double-array (sort (repeatedly 100 #(max 0.0 (Math/expm1 (+ mu (* 0.4 (rand-normal r))))))))
                              q10 (am/quantile samp 0.1)
                              q50 (am/quantile samp 0.5)
                              q90 (am/quantile samp 0.9)
                              true-log (case scenario
                                         :heavy-tail (+ mu (* 0.55 (rand-student-t r 2.5)))
                                         :regime-jump (+ mu (* (if (< t 160) 0.4 1.1) (rand-normal r))))
                              y (max 0.0 (Math/expm1 true-log))
                              ly (Math/log1p y)
                              rec! (fn [k lo hi]
                                     (when (>= t 80)
                                       (let [llo (Math/log1p (max 0.0 lo))
                                             lhi (Math/log1p (max 0.0 hi))
                                             c (if (<= llo ly lhi) 1.0 0.0)
                                             wk (winkler-score llo lhi ly alpha)]
                                         (swap! acc update k (fn [[cs ws]] [(+ cs c) (+ ws wk)])))))]
                          (let [xc (lcal/widen (lcal/coverage-factor @st-cov [:l :c :s]) samp)
                                xs (lcal/widen (lcal/spread-factor @st-spread [:l :c :s]) samp)
                                [alo ahi] (conf/conformal-interval @st-aci q10 q90)]
                            (rec! :cov (am/quantile xc 0.1) (am/quantile xc 0.9))
                            (rec! :spread (am/quantile xs 0.1) (am/quantile xs 0.9))
                            (rec! :aci alo ahi))
                          (swap! st-aci conf/conformal-observe q10 q90 y)
                          (swap! batch conj {:level :l :channel :c :stratum :s :q10 q10 :q50 q50 :q90 q90 :actual y})
                          (when (= 10 (count @batch))
                            (swap! st-cov lcal/learn-coverage @batch)
                            (swap! st-spread lcal/learn-spread @batch)
                            (reset! batch []))))
                      @acc))
                  n (* 240.0 (count runs))
                  stat (fn [k]
                         (let [c (/ (reduce + 0.0 (map #(first (get % k)) runs)) n)
                               wk (/ (reduce + 0.0 (map #(second (get % k)) runs)) n)]
                           {:cov c :err (Math/abs (- c 0.8)) :winkler wk}))]
              {:cov (stat :cov) :spread (stat :spread) :aci (stat :aci)}))]
      (let [ht (run-scenario :heavy-tail)]
        (is (< (:winkler (:aci ht)) (:winkler (:spread ht))) "ACI beats learn-spread Winkler on heavy tails")
        (is (< (:winkler (:aci ht)) (:winkler (:cov ht))) "ACI beats learn-coverage Winkler on heavy tails")
        (is (< (:err (:aci ht)) 0.04) "ACI holds tight target coverage on heavy tails"))
      (let [rj (run-scenario :regime-jump)]
        (is (< (:err (:aci rj)) (:err (:cov rj))) "ACI has much lower coverage error on regime jump")
        (is (< (:winkler (:aci rj)) (:winkler (:cov rj))) "ACI beats learn-coverage Winkler on regime jump")))))

(deftest paired-ablation-real-lattice-model-dispersion-jump
  (testing "On real holon.lattice.model NB forecasts under dispersion shift, ACI conformal beats built-in coverage"
    (let [alpha 0.2
          runs (for [seed (range 1 11)
                     :let [r (rng/make-rng (+ 6000 seed))
                           m (lm/create {:nodes [{:id "n0" :level 0}]}
                                        {:channels 1 :forecast-mode :per-channel :coverage? true})
                           cal (atom (conf/make-conformal {:mode :aci :alpha alpha :window 60 :gamma 0.05 :log1p? true}))
                           acc (atom {:built-in [0.0 0.0] :aci [0.0 0.0]})]]
                 (do
                   (dotimes [t 240]
                     (let [y (double (if (< t 120) (rand-nb r 12.0 1.2) (rand-nb r 12.0 10.0)))
                           fc (get (lm/forecast m {:sims 60 :seed (+ (* 1000 seed) t)}) "n0")
                           lo (aget ^doubles (:lo fc) 0)
                           hi (aget ^doubles (:hi fc) 0)
                           [alo ahi] (conf/conformal-interval @cal lo hi)
                           ly (Math/log1p y)]
                       (when (>= t 60)
                         (let [b-lo (Math/log1p (max 0.0 lo)) b-hi (Math/log1p (max 0.0 hi))
                               a-lo (Math/log1p (max 0.0 alo)) a-hi (Math/log1p (max 0.0 ahi))]
                           (swap! acc update :built-in
                                  (fn [[c w]] [(+ c (if (<= b-lo ly b-hi) 1.0 0.0))
                                               (+ w (winkler-score b-lo b-hi ly alpha))]))
                           (swap! acc update :aci
                                  (fn [[c w]] [(+ c (if (<= a-lo ly a-hi) 1.0 0.0))
                                               (+ w (winkler-score a-lo a-hi ly alpha))]))))
                       (swap! cal conf/conformal-observe lo hi y)
                       (lm/observe! m t {"n0" (double-array [y])})))
                   @acc))
          n (* 180.0 (count runs))
          b-cov (/ (reduce + 0.0 (map #(first (:built-in %)) runs)) n)
          a-cov (/ (reduce + 0.0 (map #(first (:aci %)) runs)) n)
          b-wk  (/ (reduce + 0.0 (map #(second (:built-in %)) runs)) n)
          a-wk  (/ (reduce + 0.0 (map #(second (:aci %)) runs)) n)]
      (is (< (Math/abs (- a-cov 0.8)) (Math/abs (- b-cov 0.8)))
          (str "ACI coverage " a-cov " should be closer to 0.80 than built-in " b-cov))
      (is (< a-wk b-wk)
          (str "ACI Winkler " a-wk " should beat built-in " b-wk)))))

(deftest widen-conformal-handles-singleton-and-degenerate-narrowing
  (testing "singleton sample stays centered rather than shifting downward"
    (let [w (conf/widen-conformal 0.5 (double-array [10.0]))]
      (is (= 1 (alength w)))
      (is (< (Math/abs (- (aget w 0) 10.0)) 1e-12))))
  (testing "negative margin narrowing does not invert points across the median when one side is degenerate"
    (let [xs (double-array [9.0 10.0 10.0 10.0 10.0 10.0 10.0 10.0 10.0 50.0])
          w (conf/widen-conformal -0.5 xs)]
      (is (<= (aget w 0) 10.0) "lower tail point must not cross above median when narrowing")))
  (testing "learn-conformal skips incomplete rows without crashing"
    (is (= {} (conf/learn-conformal {} [{:level :l :channel :c :stratum :s :q10 nil :q90 2.0 :actual 1.0}])))))
