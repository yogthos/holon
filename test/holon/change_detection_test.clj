(ns holon.change-detection-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.inference :as inf]
            [holon.agent.inference-learning :as learn]
            [holon.lattice.model :as lm]
            [holon.region.calibration :as rc]
            [holon.change-detection :as chg]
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

(defn- brute-force-darkhovsky [xs]
  (let [v (vec (map double xs))
        n (count v)]
    (loop [t 1 best-t 1 best-u -1.0]
      (if (< t n)
        (let [u (loop [i 0 s 0.0]
                  (if (< i t)
                    (let [xi (double (nth v i))
                          inner (loop [j t a 0.0]
                                  (if (< j n)
                                    (let [d (- (double (nth v j)) xi)]
                                      (recur (inc j) (+ a (cond (pos? d) 1.0 (neg? d) -1.0 :else 0.0))))
                                    a))]
                      (recur (inc i) (+ s inner)))
                    (Math/abs s)))]
          (if (> u best-u)
            (recur (inc t) t u)
            (recur (inc t) best-t best-u)))
        {:tau best-t :u-max best-u}))))

(deftest stefanyuk-exact-properties
  (testing "density ratio is positive, normalized (sum p_k r_k = 1), and disorder is symmetric & non-negative"
    (let [r (rng/make-rng 101)
          ref (double-array (for [_ (range 80)] (rand-normal r)))
          tst (double-array (for [_ (range 80)] (+ 1.5 (rand-normal r))))
          {:keys [p r]} (chg/stefanyuk-ratio ref tst)
          norm (reduce + 0.0 (map * (vec p) (vec r)))
          d-fg (chg/stefanyuk-disorder ref tst)
          d-gf (chg/stefanyuk-disorder tst ref)
          d-same (chg/stefanyuk-disorder ref ref)]
      (is (every? pos? (vec r)))
      (is (< (Math/abs (- norm 1.0)) 1e-9))
      (is (< (Math/abs (- d-fg d-gf)) 1e-12) "disorder score is symmetric")
      (is (< d-same 1e-9) "identical samples give zero disorder")
      (is (> d-fg 0.5) "shifted samples give strong positive disorder")))
  (testing "constant samples do not throw and yield zero disorder"
    (let [c (double-array (repeat 20 3.0))]
      (is (== 0.0 (chg/stefanyuk-disorder c c)))))
  (testing "empty input rejected"
    (is (thrown? Exception (chg/stefanyuk-ratio [] [1.0])))))

(deftest darkhovsky-matches-brute-force-with-ties
  (testing "O(n log n) midrank identity equals exact O(n^2) sign-sum even with heavy ties"
    (let [xs [1.0 2.0 2.0 1.0 5.0 5.0 5.0 3.0 4.0 4.0 9.0 9.0 8.0]
          fast (chg/darkhovsky-scan xs)
          slow (brute-force-darkhovsky xs)]
      (is (= (:tau slow) (:tau fast)))
      (is (< (Math/abs (- (double (:u-max slow)) (double (:u-max fast)))) 1e-9))))
  (testing "localizes a clean step change accurately"
    (let [r (rng/make-rng 202)
          xs (double-array (concat (for [_ (range 60)] (rand-normal r))
                                   (for [_ (range 60)] (+ 2.0 (rand-normal r)))))
          res (chg/darkhovsky-scan xs)]
      (is (<= (Math/abs (- (long (:tau res)) 60)) 5))
      (is (< (double (:p-approx res)) 1e-6)))))

(deftest paired-ablation-heavy-tails-and-outliers-vs-cusum
  (testing "Darkhovsky and Stefanyuk eliminate CUSUM's false alarms on heavy-tailed/outlier nulls while detecting shifts"
    (let [seeds (range 1 25)
          run-null (fn [kind]
                     (let [runs (for [s seeds
                                      :let [r (rng/make-rng (+ 3000 s))
                                            xs (double-array
                                                (for [_ (range 220)]
                                                  (if (= kind :heavy)
                                                    (rand-student-t r 2.5)
                                                    (if (< (rng/next-double! r) 0.025)
                                                      (* (if (< (rng/next-double! r) 0.5) 1.0 -1.0) 8.0)
                                                      (rand-normal r)))))]]
                                  {:cusum (loop [i 0 st (rc/make-cusum)]
                                            (if (< i (alength xs))
                                              (let [st' (rc/cusum-step st (aget xs i))]
                                                (if (:last-alarm st') true (recur (inc i) st')))
                                              false))
                                   :dark (loop [i 0 st (chg/make-darkhovsky-detector {:window 80 :stride 10 :p-threshold 0.005})]
                                           (if (< i (alength xs))
                                             (let [st' (chg/darkhovsky-step st (aget xs i))]
                                               (if (:last-alarm st') true (recur (inc i) st')))
                                             false))
                                   :stef (loop [i 0 st (chg/make-stefanyuk-detector {:window 50 :stride 10 :threshold 0.28 :alpha 0.02})]
                                           (if (< i (alength xs))
                                             (let [st' (chg/stefanyuk-step st (aget xs i))]
                                               (if (:last-alarm st') true (recur (inc i) st')))
                                             false))})]
                       {:cusum (/ (double (count (filter :cusum runs))) (count runs))
                        :dark  (/ (double (count (filter :dark runs))) (count runs))
                        :stef  (/ (double (count (filter :stef runs))) (count runs))}))]
      (doseq [kind [:heavy :outlier]]
        (let [{:keys [cusum dark stef]} (run-null kind)]
          (is (> cusum 0.8) (str "baseline CUSUM suffers high FAR on " kind))
          (is (< dark 0.15) (str "Darkhovsky keeps low FAR on " kind " got " dark))
          (is (< stef 0.15) (str "Stefanyuk keeps low FAR on " kind " got " stef)))))))

(deftest paired-ablation-lattice-dispersion-shift-vs-cusum
  (testing "On real holon.lattice.model NB dispersion shifts (same mean=10, disp 1.2 -> 8.0), Stefanyuk and Darkhovsky-scale catch what default CUSUM misses"
    (let [seeds (range 1 21)
          runs (for [s seeds
                     :let [r (rng/make-rng (+ 5000 s))
                           m (lm/create {:nodes [{:id "n0" :level 0}]}
                                        {:channels 1 :cusum-enabled true})
                           cusum-hit (atom false)
                           stef-st (atom (chg/make-stefanyuk-detector {:window 50 :stride 10 :threshold 0.26 :alpha 0.02}))
                           dark-st (atom (chg/make-darkhovsky-detector {:window 100 :stride 10 :p-threshold 0.005 :mode :scale}))
                           stef-hit (atom false)
                           dark-hit (atom false)]]
                 (do
                   (dotimes [t 300]
                     (let [y (double (if (< t 150) (rand-nb r 10.0 1.2) (rand-nb r 10.0 8.0)))
                           pred (aget ^doubles (get (lm/predict-rates m) "n0") 0)
                           ansc (- (* 2.0 (Math/sqrt (+ y 0.375)))
                                   (* 2.0 (Math/sqrt (+ (max 0.0 pred) 0.375))))]
                       (lm/observe! m t {"n0" (double-array [y])})
                       (when (and (>= t 150) (= t (lm/regime-flag m "n0" 0)))
                         (reset! cusum-hit true))
                       (let [s' (chg/stefanyuk-step @stef-st ansc)
                             d' (chg/darkhovsky-step @dark-st ansc)]
                         (reset! stef-st s')
                         (reset! dark-st d')
                         (when (and (>= t 150) (:last-alarm s')) (reset! stef-hit true))
                         (when (and (>= t 150) (:last-alarm d')) (reset! dark-hit true)))))
                   {:cusum @cusum-hit :stef @stef-hit :dark @dark-hit}))
          rate (fn [k] (/ (double (count (filter k runs))) (count runs)))]
      (is (< (rate :cusum) 0.5) "default mean-CUSUM misses most dispersion-only shifts")
      (is (>= (rate :stef) 0.75) (str "Stefanyuk catches dispersion shift: " (rate :stef)))
      (is (>= (rate :dark) 0.85) (str "Darkhovsky-scale catches dispersion shift: " (rate :dark))))))

(deftest stefanyuk-catches-zero-mean-unit-variance-bimodal-shift
  (testing "Stefanyuk detects bimodal shape shifts with zero mean shift and identical variance"
    (let [r (rng/make-rng 707)
          ref (double-array (for [_ (range 100)] (rand-normal r)))
          tst (double-array (for [_ (range 100)]
                              (let [sgn (if (< (rng/next-double! r) 0.5) -1.0 1.0)]
                                (+ (* sgn 0.95) (* 0.31225 (rand-normal r))))))
          d-shift (chg/stefanyuk-disorder ref tst {:K 12 :alpha 0.002})
          ref2 (double-array (for [_ (range 100)] (rand-normal r)))
          d-null (chg/stefanyuk-disorder ref ref2 {:K 12 :alpha 0.002})]
      (is (> d-shift (* 3.0 (max 0.02 d-null)))))))

(deftest auto-detector-adapts-to-clean-heavy-tail-and-shape-regimes
  (testing "Input-adaptive auto-detector automatically selects CUSUM on clean streams, Darkhovsky on heavy-tail/outlier streams, and Stefanyuk on bimodal shape shifts"
    (let [run-sc (fn [sc]
                   (let [st0 (chg/make-auto-detector {:window 50 :stride 10 :warmup-cusum? false})
                         runs (vec (for [seed (range 1 16)
                                         :let [r (rng/make-rng (+ 4100 seed))
                                               xs (vec (for [t (range 340)]
                                                         (let [post? (>= t 170)]
                                                           (case sc
                                                             :clean-null  (rand-normal r)
                                                             :clean-mean  (+ (if post? 1.3 0.0) (rand-normal r))
                                                             :var-shift   (* (if post? 2.5 1.0) (rand-normal r))
                                                             :heavy-null  (rand-student-t r 2.5)
                                                             :heavy-shift (+ (if post? 1.5 0.0) (rand-student-t r 2.5))
                                                             :out-null    (if (< (rng/next-double! r) 0.025)
                                                                            (* (if (< (rng/next-double! r) 0.5) -1.0 1.0) 8.0)
                                                                            (rand-normal r))))))]]
                                     (loop [t 0 st st0 pre false post nil dets {}]
                                       (if (< t 340)
                                         (let [st' (chg/auto-step st (nth xs t))
                                               al? (some? (:last-alarm st'))]
                                           (recur (inc t) st'
                                                  (or pre (and (< t 170) al?))
                                                  (if (and (nil? post) (>= t 170) al?) (- t 170) post)
                                                  (update dets (:active-detector st') (fnil inc 0))))
                                         {:pre pre :det (some? post) :delay post :dets dets}))))
                         n (double (count runs))
                         ds (keep :delay runs)]
                     {:far (/ (double (count (filter :pre runs))) n)
                      :det (/ (double (count (filter :det runs))) n)
                      :delay (when (seq ds) (/ (reduce + 0.0 ds) (double (count ds))))
                      :dets (apply merge-with + (map :dets runs))}))
          cn (run-sc :clean-null)
          cm (run-sc :clean-mean)
          vs (run-sc :var-shift)
          hn (run-sc :heavy-null)
          hs (run-sc :heavy-shift)
          on (run-sc :out-null)]
      (is (<= (:far cn) 0.15) (str "low clean-null FAR: " (:far cn)))
      (is (>= (:det cm) 0.9) (str "catches clean mean shift: " (:det cm)))
      (is (< (double (:delay cm)) 22.0) (str "fast clean mean-shift delay via CUSUM: " (:delay cm)))
      (is (> (long (get (:dets cm) :cusum 0)) (long (get (:dets cm) :darkhovsky 0)))
          "clean stream routes primarily to CUSUM")
      (is (>= (:det vs) 0.9) (str "catches zero-mean variance shift: " (:det vs)))
      (is (<= (:far hn) 0.10) (str "suppresses heavy-tail null FAR: " (:far hn)))
      (is (>= (:det hs) 0.9) (str "catches heavy-tail shift: " (:det hs)))
      (is (> (long (get (:dets hs) :darkhovsky 0)) (long (get (:dets hs) :cusum 0)))
          "heavy-tail stream routes automatically to Darkhovsky")
      (is (<= (:far on) 0.10) (str "suppresses outlier null FAR: " (:far on)))))
  (testing "classify-stream distinguishes :clean, :heavy-tail, and :shape windows directly"
    (let [r (rng/make-rng 919)
          ref (double-array (repeatedly 120 #(rand-normal r)))
          tst-clean (double-array (repeatedly 120 #(rand-normal r)))
          tst-bimodal (double-array (repeatedly 120 #(+ (if (< (rng/next-double! r) 0.5) -0.95 0.95)
                                                        (* 0.31225 (rand-normal r)))))
          ref-heavy (double-array (repeatedly 120 #(rand-student-t r 2.5)))]
      (is (= :clean (:regime (chg/classify-stream ref tst-clean))))
      (is (= :heavy-tail (:regime (chg/classify-stream ref-heavy tst-clean))))
      (is (= :shape (:regime (chg/classify-stream ref tst-bimodal))))
      (is (= :stefanyuk (:detector (chg/classify-stream ref tst-bimodal)))))))

(deftest inference-learning-auto-change-detector-integration
  (testing "default learner uses input-adaptive :auto detector: instant shock on warmup and nonparametric dispersion/heavy-tail protection"
    (let [base-m (inf/make-model {:sizes [2 2] :G [[[0.6 0.4] [0.4 0.6]]] :precisions [1.0]})
          l-default (learn/make-learner {:model base-m})
          l-dark (learn/make-learner {:model base-m
                                      :change-detector :darkhovsky-scale
                                      :change-detector-opts {:window 60 :stride 5 :p-threshold 0.005}})
          psi [[0.5 -0.2] [-0.2 0.5]]
          r (rng/make-rng 808)]
      (is (= :auto (get-in l-default [:change-detector :type])) "default learner uses input-adaptive :auto detector")
      ;; Step-1 immediate shock still fires during warmup
      (let [shocked (learn/observe-step l-default {:log-psi psi :shock-residual 6.0})]
        (is (true? (get-in shocked [:metrics :shock?]))))
      (is (some? (:change-detector l-dark)))
      (let [[_ shocks]
            (loop [t 0 l l-dark shocks 0]
              (if (< t 100)
                (let [resid (* (if (< t 40) 0.5 3.5) (rand-normal r))
                      out (learn/observe-step l {:log-psi psi :shock-residual resid})
                      m (:metrics out)]
                  (recur (inc t) (:learner out)
                         (if (and (>= t 40) (:shock? m)
                                  (< (double (:pi-control m)) (double (:base-control-precision m))))
                           (inc shocks)
                           shocks)))
                [l shocks]))]
        (is (pos? shocks) "nonparametric detector raises shock and attenuates pi-control")))))

(deftest change-detection-edge-cases-and-auto-knots-and-warmup-reset
  (testing "window-stats and batch scans reject empty and non-finite inputs cleanly"
    (is (thrown? Exception (chg/window-stats [])))
    (is (thrown? Exception (chg/darkhovsky-scan [1.0 Double/NaN 2.0 3.0])))
    (is (thrown? Exception (chg/stefanyuk-ratio [1.0 Double/POSITIVE_INFINITY] [1.0 2.0])))
    (is (thrown? Exception (chg/make-darkhovsky-detector {:p-threshold 0.0})))
    (is (thrown? Exception (chg/make-stefanyuk-detector {:alpha 0.0})))
    (is (thrown? Exception (chg/make-auto-detector {:p-threshold 2.0}))))
  (testing "auto detector resets warmup CUSUM on warmup exit and respects :knots"
    (let [st0 (chg/make-auto-detector {:window 12 :stride 4 :knots 8 :warmup-cusum? true})
          ;; Feed 23 shifted values during warmup so raw warmup CUSUM accumulates without alarming at step 23
          st23 (reduce chg/auto-step st0 (concat (repeat 20 0.5) [1.2 1.2 1.2]))
          st24 (chg/auto-step st23 0.5)]
      (is (= :clean (:active-regime st24)))
      (is (nil? (:last-alarm st24))
          "exiting warmup into :clean must not carry over raw warmup CUSUM state"))
    (let [seen-K (atom nil)
          orig @#'chg/stefanyuk-disorder
          st0 (chg/make-auto-detector {:window 12 :stride 1 :knots 7 :warmup-cusum? false})
          r (rng/make-rng 992)
          ref (repeatedly 12 #(* 0.1 (- (rng/next-double! r) 0.5)))
          tst (repeatedly 12 #(if (< (rng/next-double! r) 0.5) -1.0 1.0))]
      (with-redefs-fn {#'chg/stefanyuk-disorder
                       (fn [a b opts]
                         (reset! seen-K (:K opts))
                         (orig a b opts))}
        #(reduce chg/auto-step st0 (concat ref tst)))
      (is (= 7 @seen-K) "auto-shape-step must pass :knots as :K to stefanyuk-disorder"))))
