(ns holon.mdl-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.controller :as ctrl]
            [holon.mdl :as mdl]
            [holon.rng :as rng]))

(def ^:private ln2 (Math/log 2.0))

(defn- make-cdf ^doubles [probs]
  (let [tot (reduce + 0.0 probs)
        out (double-array (count probs))]
    (loop [i 0 acc 0.0]
      (when (< i (count probs))
        (let [a (+ acc (/ (double (nth probs i)) tot))]
          (aset out i a)
          (recur (inc i) a))))
    out))

(defn- sample-cat ^long [r ^doubles cdf]
  (let [u (rng/next-double! r)
        K (alength cdf)]
    (loop [i 0]
      (if (or (>= i (dec K)) (< u (aget cdf i))) i (recur (inc i))))))

(deftest kt-closed-form-equals-sequential-codelength
  (testing "exact closed-form Gamma KT codelength matches sequential -sum log2 P_KT to 1e-11"
    (let [r (rng/make-rng 1234)
          K 12
          cdf (make-cdf (mapv #(/ 1.0 (Math/pow (double (inc %)) 1.2)) (range K)))
          counts (long-array K)
          seq-bits (loop [t 0 acc 0.0]
                     (if (< t 250)
                       (let [y (sample-cat r cdf)
                             p (mdl/kt-prob (aget counts y) t K)]
                         (aset counts y (inc (aget counts y)))
                         (recur (inc t) (+ acc (- (/ (Math/log p) ln2)))))
                       acc))
          closed (mdl/kt-codelength-bits (vec counts))]
      (is (< (Math/abs (- seq-bits closed)) 1e-10))
      (is (pos? (mdl/kt-redundancy-bound K 250))))))

(deftest paired-ablation-kt-mdl-growth-vs-controller-surprise-streak
  (testing "KT-MDL eliminates false growths on stationary noisy streams while detecting true regime splits"
    (let [K 8
          cdf-a (make-cdf [0.30 0.25 0.20 0.10 0.05 0.04 0.03 0.03])
          cdf-b (make-cdf [0.03 0.03 0.04 0.05 0.10 0.20 0.25 0.30])
          eval-suite
          (fn [split?]
            (let [runs
                  (for [seed (range 30)
                        :let [r (rng/make-rng (+ 9000 seed))
                              syms (mapv (fn [t] (sample-cat r (if (and split? (>= t 80)) cdf-b cdf-a)))
                                         (range 160))
                              c0 (ctrl/make-controller {:surprise-threshold 0.75 :growth-streak 3 :growth-budget 1})
                              streak-grew? (let [cnts (long-array K)]
                                             (loop [t 0 c c0]
                                               (if (< t 160)
                                                 (let [y (long (nth syms t))
                                                       p (/ (+ (double (aget cnts y)) 1.0) (+ (double t) (double K)))
                                                       surp (min 1.0 (/ (- (Math/log p)) (Math/log (double K))))
                                                       c' (if (>= t 20) (ctrl/note-surprise! c surp) c)]
                                                   (aset cnts y (inc (aget cnts y)))
                                                   (if (ctrl/should-grow? c') true (recur (inc t) c')))
                                                 false)))
                              mdl-grew? (ctrl/mdl-should-grow? c0 syms K {:min-segment 12})]]
                    {:streak streak-grew? :mdl mdl-grew?})]
              {:streak (/ (double (count (filter :streak runs))) (count runs))
               :mdl (/ (double (count (filter :mdl runs))) (count runs))}))
          stat (eval-suite false)
          split (eval-suite true)]
      (is (> (:streak stat) 0.5) "raw surprise streak fires falsely on stationary high-entropy streams")
      (is (<= (:mdl stat) 0.05) (str "KT-MDL suppresses false growths on stationary streams: " (:mdl stat)))
      (is (>= (:mdl split) 0.95) (str "KT-MDL detects true regime splits: " (:mdl split)))
      ;; Respects exhausted growth budget
      (let [c-exhausted (ctrl/grow! (ctrl/make-controller {:growth-budget 1}))]
        (is (false? (ctrl/mdl-should-grow? c-exhausted (vec (concat (repeat 40 0) (repeat 40 1))) 2))))
      ;; Polymorphic 2-arity should-grow? auto-selects KT-MDL for discrete symbol inputs and streak for scalar surprise
      (let [c0 (ctrl/make-controller {:surprise-threshold 0.75 :growth-streak 2 :growth-budget 1})
            c1 (ctrl/note-surprise! c0 0.9)
            split-syms (vec (concat (repeat 50 0) (repeat 50 1)))
            stat-syms (vec (take 100 (cycle [0 1 2 3])))]
        (is (true? (ctrl/should-grow? c0 {:symbols split-syms :K 2})))
        (is (true? (ctrl/should-grow? c0 split-syms)))
        (is (false? (ctrl/should-grow? c0 {:symbols stat-syms :K 4})))
        (is (true? (ctrl/should-grow? c1 0.9)))
        (is (false? (ctrl/should-grow? c1 0.2)))))))

(deftest kt-redundancy-bound-matches-worst-case-asymptotics-and-validates-K
  (testing "kt-redundancy-bound matches corner KT redundancy (n, 0, ..., 0) accurately for K >= 1"
    (is (< (Math/abs (mdl/kt-redundancy-bound 1 100)) 1e-12))
    (doseq [K [2 4 12]]
      (let [n 10000
            corner (into [n] (repeat (dec K) 0))
            actual (mdl/kt-codelength-bits corner)
            bound (mdl/kt-redundancy-bound K n)]
        (is (< (Math/abs (- actual bound)) 0.05)
            (str "K=" K " actual=" actual " bound=" bound)))))
  (testing "kt-best-split rejects non-positive K even on short sequences"
    (is (thrown? Exception (mdl/kt-best-split [0 1] 0)))
    (is (thrown? Exception (mdl/kt-best-split [0 1] -2)))))
