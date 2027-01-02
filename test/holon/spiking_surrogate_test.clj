(ns holon.spiking-surrogate-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.rng :as rng]
            [holon.spiking :as spk]))

(deftest galushkin-atan-surrogate-exact-formula-and-fd-check
  (testing "atan-surrogate matches SpikingJelly / Galushkin (1974) formula and equals derivative of (1/pi)*atan(B*u) + 0.5"
    (let [alpha 2.0
          B (* 0.5 Math/PI alpha)
          smooth-h (fn [^double u] (+ 0.5 (/ (Math/atan (* B u)) Math/PI)))
          eps 1e-6]
      (is (== 1.0 (spk/heaviside 0.0)))
      (is (== 1.0 (spk/heaviside 0.25)))
      (is (== 0.0 (spk/heaviside -0.01)))
      (is (< (Math/abs (- 1.0 (spk/atan-surrogate 0.0 2.0))) 1e-12))
      (doseq [u [-2.0 -0.5 0.0 0.3 1.7]]
        (let [fd (/ (- (smooth-h (+ (double u) eps)) (smooth-h (- (double u) eps))) (* 2.0 eps))
              got (spk/atan-surrogate u alpha)]
          (is (< (Math/abs (- got fd)) 1e-9) (str "at u=" u " got=" got " fd=" fd)))))
    (is (thrown? Exception (spk/atan-surrogate 0.0 0.0)))))

(deftest spiking-layer-backward-matches-smooth-arctan-finite-differences
  (testing "spiking-layer-backward produces exact surrogate gradients w.r.t. W, b, and x"
    (let [in-dim 4 out-dim 3 alpha 2.0
          B (* 0.5 Math/PI alpha)
          x (double-array [0.4 -0.7 1.1 0.2])
          w (double-array [0.3 -0.5 0.2 0.8, -0.4 0.6 -0.1 0.5, 0.7 0.2 -0.6 -0.3])
          b (double-array [0.1 -0.2 0.05])
          d-spikes (double-array [1.2 -0.8 0.5])
          layer {:w w :b b :out-dim out-dim :in-dim in-dim :alpha alpha}
          {:keys [pre spikes]} (spk/spiking-layer-forward layer x)
          {:keys [d-w d-b d-x]} (spk/spiking-layer-backward layer x pre d-spikes)
          smooth-loss (fn [^doubles xx ^doubles ww ^doubles bb]
                        (loop [j 0 acc 0.0]
                          (if (< j out-dim)
                            (let [off (* j in-dim)
                                  u (loop [i 0 s (aget bb j)]
                                      (if (< i in-dim) (recur (inc i) (+ s (* (aget ww (+ off i)) (aget xx i)))) s))
                                  sh (+ 0.5 (/ (Math/atan (* B u)) Math/PI))]
                              (recur (inc j) (+ acc (* (aget d-spikes j) sh))))
                            acc)))
          eps 1e-6]
      (is (every? #(or (== 0.0 (double %)) (== 1.0 (double %))) (vec spikes)))
      (dotimes [k (alength w)]
        (let [orig (aget w k)
              _ (aset w k (+ orig eps)) f+ (smooth-loss x w b)
              _ (aset w k (- orig eps)) f- (smooth-loss x w b)
              _ (aset w k orig)]
          (is (< (Math/abs (- (aget d-w k) (/ (- f+ f-) (* 2.0 eps)))) 1e-8))))
      (dotimes [j out-dim]
        (let [orig (aget b j)
              _ (aset b j (+ orig eps)) f+ (smooth-loss x w b)
              _ (aset b j (- orig eps)) f- (smooth-loss x w b)
              _ (aset b j orig)]
          (is (< (Math/abs (- (aget d-b j) (/ (- f+ f-) (* 2.0 eps)))) 1e-8))))
      (dotimes [i in-dim]
        (let [orig (aget x i)
              _ (aset x i (+ orig eps)) f+ (smooth-loss x w b)
              _ (aset x i (- orig eps)) f- (smooth-loss x w b)
              _ (aset x i orig)]
          (is (< (Math/abs (- (aget d-x i) (/ (- f+ f-) (* 2.0 eps)))) 1e-8)))))))

(defn- train-2layer-hard-spiking [X Y Xte Yte {:keys [d-in d-hid d-out steps lr mode seed]}]
  (let [r (rng/make-rng seed)
        N (count X)
        W1 (double-array (for [_ (range (* d-hid d-in))] (* 0.5 (- (* 2.0 (rng/next-double! r)) 1.0))))
        b1 (double-array d-hid)
        W2 (double-array (for [_ (range (* d-out d-hid))] (* 0.5 (- (* 2.0 (rng/next-double! r)) 1.0))))
        b2 (double-array d-out)
        eval-hard (fn [Xs Ys]
                    (/ (double
                        (count
                         (filter true?
                                 (map (fn [^doubles x y]
                                        (let [^doubles h (:spikes (spk/spiking-layer-forward {:w W1 :b b1 :out-dim d-hid :in-dim d-in} x))
                                              best (loop [c 0 bc 0 bv -1e300]
                                                     (if (< c d-out)
                                                       (let [off (* c d-hid)
                                                             s (loop [j 0 a (aget b2 c)]
                                                                 (if (< j d-hid) (recur (inc j) (+ a (* (aget W2 (+ off j)) (aget h j)))) a))]
                                                         (if (> s bv) (recur (inc c) c s) (recur (inc c) bc bv)))
                                                       bc))]
                                          (= best (long y))))
                                      Xs Ys))))
                       (double (count Xs))))]
    (dotimes [_ steps]
      (let [gW1 (double-array (alength W1)) gb1 (double-array d-hid)
            gW2 (double-array (alength W2)) gb2 (double-array d-out)
            invN (/ 1.0 (double N))]
        (dotimes [idx N]
          (let [^doubles x (nth X idx)
                y (long (nth Y idx))
                layer1 {:w W1 :b b1 :out-dim d-hid :in-dim d-in :alpha 2.0}
                {:keys [^doubles pre ^doubles spikes]} (spk/spiking-layer-forward layer1 x)
                h (if (= mode :posthoc)
                    (let [a (double-array d-hid)]
                      (dotimes [j d-hid] (aset a j (/ 1.0 (+ 1.0 (Math/exp (- (aget pre j)))))))
                      a)
                    spikes)
                logits (double-array d-out)
                probs (double-array d-out)
                mx (loop [c 0 m -1e300]
                     (if (< c d-out)
                       (let [off (* c d-hid)
                             s (loop [j 0 a (aget b2 c)]
                                 (if (< j d-hid) (recur (inc j) (+ a (* (aget W2 (+ off j)) (aget ^doubles h j)))) a))]
                         (aset logits c s) (recur (inc c) (max m s)))
                       m))
                tot (loop [c 0 s 0.0]
                      (if (< c d-out)
                        (let [e (Math/exp (- (aget logits c) mx))]
                          (aset probs c e) (recur (inc c) (+ s e)))
                        s))
                dh (double-array d-hid)]
            (dotimes [c d-out]
              (let [dl (* invN (- (/ (aget probs c) tot) (if (= c y) 1.0 0.0)))
                    off (* c d-hid)]
                (aset gb2 c (+ (aget gb2 c) dl))
                (dotimes [j d-hid]
                  (aset gW2 (+ off j) (+ (aget gW2 (+ off j)) (* dl (aget ^doubles h j))))
                  (aset dh j (+ (aget dh j) (* dl (aget W2 (+ off j))))))))
            (if (= mode :atan)
              (let [{:keys [^doubles d-w ^doubles d-b]} (spk/spiking-layer-backward layer1 x pre dh)]
                (dotimes [k (alength gW1)] (aset gW1 k (+ (aget gW1 k) (aget d-w k))))
                (dotimes [j d-hid] (aset gb1 j (+ (aget gb1 j) (aget d-b j)))))
              (dotimes [j d-hid]
                (let [s (aget ^doubles h j)
                      du (* (aget dh j) s (- 1.0 s))
                      off (* j d-in)]
                  (aset gb1 j (+ (aget gb1 j) du))
                  (dotimes [i d-in] (aset gW1 (+ off i) (+ (aget gW1 (+ off i)) (* du (aget x i))))))))))
        (dotimes [k (alength W1)] (aset W1 k (- (aget W1 k) (* (double lr) (aget gW1 k)))))
        (dotimes [j d-hid] (aset b1 j (- (aget b1 j) (* (double lr) (aget gb1 j)))))
        (dotimes [k (alength W2)] (aset W2 k (- (aget W2 k) (* (double lr) (aget gW2 k)))))
        (dotimes [c d-out] (aset b2 c (- (aget b2 c) (* (double lr) (aget gb2 c)))))))
    (eval-hard Xte Yte)))

(deftest paired-ablation-atan-surrogate-vs-posthoc-hard-spiking
  (testing "Galushkin ATan surrogate trains nonlinear 4-class hard-threshold spiking layers where post-hoc quantization fails"
    (let [gen (fn [seed n]
                (let [r (rng/make-rng seed)
                      Xs (vec (for [_ (range n)]
                                (double-array (for [_ (range 4)] (- (* 2.0 (rng/next-double! r)) 1.0)))))
                      Ys (mapv (fn [^doubles x]
                                 (+ (if (>= (* (aget x 0) (aget x 1)) 0.0) 2 0)
                                    (if (>= (* (aget x 2) (aget x 3)) 0.0) 1 0)))
                               Xs)]
                  [Xs Ys]))
          [Xtr Ytr] (gen 7001 200)
          [Xte Yte] (gen 7002 300)
          posthoc-acc (/ (reduce + 0.0 (map #(train-2layer-hard-spiking Xtr Ytr Xte Yte
                                               {:d-in 4 :d-hid 24 :d-out 4 :steps 220 :lr 0.35 :mode :posthoc :seed (+ 10 %)})
                                            (range 5)))
                         5.0)
          atan-acc    (/ (reduce + 0.0 (map #(train-2layer-hard-spiking Xtr Ytr Xte Yte
                                               {:d-in 4 :d-hid 24 :d-out 4 :steps 220 :lr 0.35 :mode :atan :seed (+ 10 %)})
                                            (range 5)))
                         5.0)]
      (is (< posthoc-acc 0.45) (str "posthoc should fail on hard-threshold XOR, got " posthoc-acc))
      (is (> atan-acc 0.65) (str "Galushkin ATan should learn hard-threshold XOR, got " atan-acc))
      (is (> (- atan-acc posthoc-acc) 0.25)))))

(deftest spiking-surrogate-validates-alpha-and-layer-dimensions
  (is (thrown? Exception (spk/atan-surrogate 0.0 Double/POSITIVE_INFINITY)))
  (is (thrown? Exception (spk/atan-surrogate 0.0 Double/NaN)))
  (let [layer {:w (double-array [1.0 2.0]) :b (double-array [0.0]) :out-dim 1 :in-dim 2}]
    (is (thrown? Exception (spk/spiking-layer-forward layer (double-array [1.0]))))
    (is (thrown? Exception (spk/spiking-layer-backward layer (double-array [1.0 2.0])
                                                       (double-array [0.0 0.0])
                                                       (double-array [1.0]))))))
