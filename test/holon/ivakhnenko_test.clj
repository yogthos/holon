(ns holon.ivakhnenko-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.ivakhnenko :as iv]
            [holon.lattice.model :as lm]
            [holon.readout :as readout]
            [holon.rng :as rng]))

(defn- rand-normal ^double [r]
  (let [u1 (max 1e-12 (rng/next-double! r))
        u2 (rng/next-double! r)]
    (* (Math/sqrt (* -2.0 (Math/log u1)))
       (Math/cos (* 2.0 Math/PI u2)))))

(deftest brown-double-smoothing-beats-ema-and-lattice-on-trending-ramps
  (testing "Brown's double exponential smoothing (Ch. 2) cuts RMSE on piecewise-linear trending streams"
    (let [alpha 0.25 horizon 4 T 160
          runs (for [seed (range 10)
                     :let [r (rng/make-rng (+ 21000 seed))
                           xs (double-array
                               (for [t (range (+ T horizon))]
                                 (let [phase (mod t 80)
                                       base (if (< phase 40) (* 0.6 (double phase)) (* 0.6 (double (- 80 phase))))]
                                   (max 0.0 (+ 10.0 base (* 1.2 (rand-normal r)))))))
                           m (lm/create {:nodes [{:id "n0" :level 0}]} {:channels 1})]]
                 (loop [t 0 s1 (aget xs 0) bf (iv/make-brown-filter {:alpha alpha :non-negative? true})
                        se-ema 0.0 se-br 0.0 se-lat 0.0 cnt 0]
                   (if (< t T)
                     (let [y (aget xs t)
                           s1' (+ (* alpha y) (* (- 1.0 alpha) s1))
                           bf' (iv/brown-step bf y)
                           _ (lm/observe! m t {"n0" (double-array [y])})
                           pl (aget ^doubles (get (lm/predict-rates m) "n0") 0)
                           pb (iv/brown-forecast bf' horizon)
                           tgt (aget xs (+ t horizon))]
                       (if (>= t 40)
                         (recur (inc t) s1' bf'
                                (+ se-ema (Math/pow (- s1' tgt) 2.0))
                                (+ se-br (Math/pow (- pb tgt) 2.0))
                                (+ se-lat (Math/pow (- pl tgt) 2.0))
                                (inc cnt))
                         (recur (inc t) s1' bf' se-ema se-br se-lat cnt)))
                     {:ema (Math/sqrt (/ se-ema (double cnt)))
                      :br (Math/sqrt (/ se-br (double cnt)))
                      :lat (Math/sqrt (/ se-lat (double cnt)))})))
          avg (fn [k] (/ (reduce + 0.0 (map k runs)) (double (count runs))))]
      (is (< (avg :br) (* 0.8 (avg :ema))) (str "Brown " (avg :br) " should beat EMA " (avg :ema)))
      (is (< (avg :br) (* 0.8 (avg :lat))) (str "Brown " (avg :br) " should beat lattice " (avg :lat))))))

(deftest combined-method-beats-persistence-and-cycle-mean
  (testing "Ivakhnenko Ch. 3 combined characteristic-component prediction adapts online from prefix observations"
    (let [N 24
          base (double-array (for [j (range N)]
                               (+ 12.0 (* 6.0 (Math/sin (* 2.0 Math/PI (/ (- (double j) 6.0) 24.0))))
                                  (* 4.0 (Math/exp (- (/ (Math/pow (- (double j) 18.0) 2.0) 10.0)))))))
          m1 (double-array (for [j (range N)] (+ 1.0 (* 0.5 (Math/sin (* 2.0 Math/PI (/ (double j) 24.0)))))))
          m2 (double-array (for [j (range N)] (Math/cos (* 2.0 Math/PI (/ (double j) 24.0)))))
          gen (fn [r]
                (let [a1 (* 3.0 (rand-normal r)) a2 (* 2.5 (rand-normal r))]
                  (double-array (for [j (range N)]
                                  (max 0.0 (+ (aget base j) (* a1 (aget m1 j)) (* a2 (aget m2 j))
                                              (* 0.6 (rand-normal r))))))))
          r (rng/make-rng 22001)
          hist (vec (repeatedly 24 #(gen r)))
          tests (vec (repeatedly 20 #(gen r)))
          model (iv/fit-characteristic-components hist 2)
          ^doubles mean-c (:mean model)
          se-mean (atom 0.0) se-comb (atom 0.0) cnt (atom 0)]
      (doseq [^doubles tc tests]
        (let [pred (iv/combined-predict model (java.util.Arrays/copyOf tc 10) {:reg 0.25 :non-negative? true})]
          (loop [j 10]
            (when (< j N)
              (let [y (aget tc j)]
                (swap! se-mean + (Math/pow (- (aget mean-c j) y) 2.0))
                (swap! se-comb + (Math/pow (- (aget pred j) y) 2.0))
                (swap! cnt inc)
                (recur (inc j)))))))
      (let [rmse-mean (Math/sqrt (/ @se-mean (double @cnt)))
            rmse-comb (Math/sqrt (/ @se-comb (double @cnt)))]
        (is (< rmse-comb (* 0.6 rmse-mean))
            (str "Combined RMSE " rmse-comb " should cut cycle-mean RMSE " rmse-mean " by >40%"))))))

(deftest attribute-selection-improves-holon-readout-under-noisy-channels
  (testing "Ivakhnenko Ch. 4 D_p and Resolving Power recover informative features and boost holon.readout accuracy"
    (let [r (rng/make-rng 23001)
          nc 6 n-inf 4 n-noise 36 nf (+ n-inf n-noise)
          centers (vec (for [_ (range nc)] (double-array (for [_ (range n-inf)] (* 2.0 (- (* 2.0 (rng/next-double! r)) 1.0))))))
          gen (fn [n]
                (let [rows (vec (for [_ (range n)]
                                  (let [c (rng/next-int! r nc)
                                        ^doubles ctr (nth centers c)
                                        x (double-array nf)]
                                    (dotimes [f n-inf] (aset x f (+ (aget ctr f) (* 0.7 (rand-normal r)))))
                                    (dotimes [f n-noise] (aset x (+ n-inf f) (* 1.5 (rand-normal r))))
                                    [x c])))]
                  [(mapv first rows) (mapv second rows)]))
          [Xtr Ytr] (gen 200)
          [Xte Yte] (gen 250)
          dp (iv/distinguished-disputes Xtr Ytr nc)
          top6 (mapv :feature (take 6 dp))
          rp (iv/select-by-resolving-power Xtr Ytr nc 6)
          enc (fn [^doubles x feats]
                (long-array (sort (map-indexed (fn [idx f]
                                                 (+ (* idx 8) (min 7 (max 0 (int (* 4.0 (+ (/ (aget x f) 3.0) 1.0)))))))
                                               feats))))
          ro-all (readout/make-readout nc (* nf 8))
          _ (dotimes [_ 3] (doseq [[x y] (map vector Xtr Ytr)] (readout/observe! ro-all (enc x (range nf)) y 0.05)))
          ro-sel (readout/make-readout nc (* 6 8))
          _ (dotimes [_ 3] (doseq [[x y] (map vector Xtr Ytr)] (readout/observe! ro-sel (enc x top6) y 0.1)))
          acc-all (readout/accuracy ro-all (mapv (fn [x y] [(enc x (range nf)) y]) Xte Yte))
          acc-sel (readout/accuracy ro-sel (mapv (fn [x y] [(enc x top6) y]) Xte Yte))]
      (is (= 4 (count (filter #(< (long %) n-inf) top6))) "D_p recovers all 4 true features in top 6")
      (is (>= (count (filter #(< (long %) n-inf) (:selected rp))) 3) "Resolving Power recovers >=3 true features")
      (is (> acc-sel (+ acc-all 0.1)) (str "Selected SDR readout " acc-sel " beats all-40 " acc-all)))))

(deftest gmdh-recovers-nonlinear-interactions-better-than-linear
  (testing "Ivakhnenko (1968) GMDH beats linear regression on 3-way nonlinear interactions with noise variables"
    (let [r (rng/make-rng 24001)
          d 8
          f (fn [^doubles x]
              (let [a (aget x 0) b (aget x 1) c (aget x 2)]
                (+ (* 1.5 a b) (* -1.0 b b) (* 0.8 a b c) (* 0.5 c))))
          gen (fn [n]
                (let [Xs (vec (repeatedly n #(double-array (repeatedly d (fn [] (rand-normal r))))))
                      Ys (mapv #(+ (f %) (* 0.25 (rand-normal r))) Xs)]
                  [Xs Ys]))
          [Xtr Ytr] (gen 140)
          [Xte Yte] (gen 200)
          gm (iv/gmdh-fit {:X (subvec Xtr 0 98) :y (subvec Ytr 0 98)}
                          {:X (subvec Xtr 98 140) :y (subvec Ytr 98 140)}
                          {:layers 3 :top-k 6 :lambda 1e-2})
          rmse-gm (Math/sqrt (/ (reduce + 0.0 (map #(Math/pow (- (iv/gmdh-predict gm %1) (double %2)) 2.0) Xte Yte))
                                (double (count Xte))))
          y-mean (/ (reduce + 0.0 Ytr) (double (count Ytr)))
          rmse-const (Math/sqrt (/ (reduce + 0.0 (map #(Math/pow (- y-mean (double %)) 2.0) Yte))
                                   (double (count Yte))))]
      (is (pos? (count (:layers gm))))
      (is (< rmse-gm (* 0.7 rmse-const))
          (str "GMDH RMSE " rmse-gm " should beat baseline " rmse-const)))))

(deftest auto-forecast-selects-combined-brown-or-ema-from-input
  (testing "auto-forecast inspects input shape and trend-to-noise ratio to pick the right forecaster"
    (let [r (rng/make-rng 25001)
          ;; 1. Periodic cycles -> :combined
          cycles (vec (for [_ (range 15)]
                        (let [a (+ 1.0 (* 0.4 (rand-normal r)))]
                          (double-array (for [t (range 12)]
                                          (* a (Math/sin (/ (* 2.0 Math/PI (double t)) 12.0))))))))
          prefix (double-array (for [t (range 5)] (* 1.8 (Math/sin (/ (* 2.0 Math/PI (double t)) 12.0)))))
          r-comb (iv/auto-forecast {:cycles cycles :prefix prefix})
          ;; 2. Trending ramp -> :brown
          ramp (double-array (for [t (range 40)] (+ (* 0.8 (double t)) (* 0.3 (rand-normal r)))))
          r-brown (iv/auto-forecast {:series ramp :horizon 2})
          ;; 3. Stationary noisy series -> :ema
          stat (double-array (for [_ (range 40)] (+ 5.0 (* 1.0 (rand-normal r)))))
          r-ema (iv/auto-forecast stat)]
      (is (= :combined (:method r-comb)))
      (is (= 12 (alength ^doubles (:forecast r-comb))))
      (is (= :brown (:method r-brown)))
      (is (> (double (:forecast r-brown)) 30.0))
      (is (= :ema (:method r-ema)))
      (is (< (Math/abs (- (double (:forecast r-ema)) 5.0)) 2.0)))))

(deftest ivakhnenko-input-validation-guards-against-empty-and-degenerate-inputs
  (is (thrown? Exception (iv/auto-forecast [])))
  (is (thrown? Exception (iv/auto-forecast {:series [1.0 2.0] :alpha 1.5})))
  (is (thrown? Exception (iv/fit-characteristic-components [[]])))
  (is (thrown? Exception (iv/fit-characteristic-components [[1.0 2.0] [1.0]])))
  (is (thrown? Exception (iv/gmdh-fit {:X [[1.0]] :y [1.0]} {:X [[1.0]] :y [1.0]})))
  (is (thrown? Exception (iv/gmdh-predict {:layers []} [1.0 2.0])))
  (is (thrown? Exception (iv/distinguished-disputes [] [] 2)))
  (is (thrown? Exception (iv/distinguished-disputes [[1.0 2.0]] [0 1] 2))))
