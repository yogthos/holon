(ns holon.columns.temporal-memory-test
  "Ports of htmresearch's shared tests for ApicalTiebreakTemporalMemory:
  apical_tiebreak_test_base.py and sequence_memory_test_base.py (Numenta,
  AGPL-3.0), adapted to holon.columns.temporal-memory."
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.rng :as rng]
            [holon.columns.connections :as conn]
            [holon.columns.temporal-memory :as tm]
            [holon.agent.inference-policy-test]
            [holon.sensorimotor :as sm]))

(defn- tm-sensorimotor-action-space []
  (sm/action-space [{:id :act :actions 2}]))
(defn- tm-encode-action [as a] (sm/encode-action-sdr as [a]))
(defn- tm-decode-action-bits [as bits]
  (sm/decode-action-sdr as bits))

(def ^:private n 2048)
(def ^:private w 40)

(defn- random-pattern
  ([rng] (random-pattern rng n w))
  ([rng size width] (vec (sort (rng/sample-indices rng size width)))))

(defn- noise
  "Deactivate w-flip bits of pattern and activate the same number of new bits
  in 0..size-1 (shared_tests noisy)."
  [rng pattern w-flip size]
  (let [p (set pattern)
        pv (vec p)
        removed (set (map #(nth pv %) (rng/sample-indices rng (count pv) w-flip)))
        base (set (remove removed p))]
    (loop [s base]
      (if (= (count s) (count p))
        (vec (sort s))
        (let [v (rng/next-int! rng size)]
          (if (or (contains? p v) (contains? s v))
            (recur s)
            (recur (conj s v))))))))

(defn- cols [cpc cells] (set (map #(quot (long %) cpc) cells)))
(defn- cell-set [cells] (set (vec cells)))

(defn- predicted-active-cells [model] (cell-set (tm/get-predicted-cells model)))
(defn- cell-set-of [a] (cell-set a))

(defn- predicted-active [model]
  (set/intersection (cell-set (tm/get-predicted-cells model))
                            (cell-set (tm/get-active-cells model))))
(defn- predicted-inactive [model]
  (set/difference (cell-set (tm/get-predicted-cells model))
                          (cell-set (tm/get-active-cells model))))
(defn- predicted-active-columns [model cpc]
  (let [p (cols cpc (tm/get-predicted-cells model))
        a (cols cpc (tm/get-active-cells model))]
    (set/intersection p a)))
(defn- bursting-columns [model cpc]
  (let [p (cols cpc (tm/get-predicted-cells model))
        a (cols cpc (tm/get-active-cells model))]
    (set/difference a p)))
(defn- predicted-inactive-columns [model cpc]
  (let [p (cols cpc (tm/get-predicted-cells model))
        a (cols cpc (tm/get-active-cells model))]
    (set/difference p a)))

;; --- apical tiebreak tests (pair memory) ----------------------------------------------------

(defn- pair-tm [overrides]
  (tm/pair-memory (merge {:column-count 2048
                          :basal-input-size 1000
                          :apical-input-size 1000
                          :cells-per-column 32
                          :initial-permanence 0.5
                          :connected-permanence 0.6
                          :min-threshold 25
                          :sample-size 30
                          :permanence-increment 0.1
                          :permanence-decrement 0.02
                          :basal-predicted-segment-decrement 0.0
                          :apical-predicted-segment-decrement 0.0
                          :activation-threshold 25
                          :seed 42}
                         overrides)))

(defn- pair-compute [model active-columns basal apical learn?]
  (tm/compute-pair model active-columns basal apical nil nil learn?))

(deftest apical-modulation-primes-during-online-learning
  (is (< (long (:reduced-basal-threshold tm/default-params))
         (long (:activation-threshold tm/default-params))))
  (let [model0 (tm/pair-memory
                {:column-count 1 :cells-per-column 1
                 :basal-input-size 2 :apical-input-size 1
                 :activation-threshold 2 :reduced-basal-threshold 1
                 :apical-activation-threshold 1
                 :min-threshold 1 :apical-min-threshold 1
                 :initial-permanence 0.6 :connected-permanence 0.5
                 :use-apical-modulation-basal-threshold true})
        [basal _] (conn/create-and-grow-segments
                   (:basal model0) (:rng model0) [0] [0] 1 0.6)
        [apical _] (conn/create-and-grow-segments
                    (:apical model0) (:rng model0) [0] [0] 1 0.6)
        model (assoc model0 :basal basal :apical apical)
        out (tm/depolarize-cells model [0] [0] true)]
    (is (= [0] (vec (tm/get-next-predicted-cells out)))
        "active apical input lowers the basal threshold while learning")))

(deftest apical-basal-input-required-for-predictions
  (let [r (rng/make-rng 101)
        model (pair-tm {})
        active-columns (random-pattern r)
        basal (random-pattern r 1000 w)
        apical (random-pattern r 1000 w)
        model (reduce (fn [m _] (pair-compute m active-columns basal apical true)) model (range 3))
        model (pair-compute model active-columns [] apical false)]
    (is (= (set active-columns) (bursting-columns model 32)))))

(deftest apical-basal-predictions-without-apical
  (let [r (rng/make-rng 102)
        model (pair-tm {})
        active-columns (random-pattern r)
        basal1 (random-pattern r 1000 w)
        basal2 (random-pattern r 1000 w)
        apical1 (random-pattern r 1000 w)
        apical2 (random-pattern r 1000 w)
        [model active1] (reduce (fn [[m _] _]
                                  (let [m (pair-compute m active-columns basal1 apical1 true)]
                                    [m (tm/get-active-cells m)]))
                                [model nil] (range 3))
        [model active2] (reduce (fn [[m _] _]
                                  (let [m (pair-compute m active-columns basal2 apical2 true)]
                                    [m (tm/get-active-cells m)]))
                                [model nil] (range 3))
        model (pair-compute model active-columns (into (set basal1) basal2) [] false)]
    (is (= (set/union (cell-set active1) (cell-set active2))
           (cell-set (tm/get-active-cells model))))))

(defn- learn3 [m active-columns basal apical]
  (reduce (fn [m _] (pair-compute m active-columns basal apical true)) m (range 3)))

(deftest apical-narrows-the-predictions
  (let [r (rng/make-rng 103)
        model (pair-tm {})
        active-columns (random-pattern r)
        basal1 (random-pattern r 1000 w)
        basal2 (random-pattern r 1000 w)
        apical1 (random-pattern r 1000 w)
        apical2 (random-pattern r 1000 w)
        m (-> model
              (learn3 active-columns basal1 apical1)
              (learn3 active-columns basal2 apical2))
        m (learn3 m active-columns basal1 apical1)
        active1 (tm/get-active-cells m)
        m (learn3 m active-columns basal2 apical2)
        active2 (tm/get-active-cells m)
        m (pair-compute m active-columns (into (set basal1) basal2) apical1 false)]
    (is (= (cell-set active1) (cell-set (tm/get-active-cells m))))))

(deftest union-of-feedback
  (let [r (rng/make-rng 104)
        model (pair-tm {})
        active-columns (random-pattern r)
        basals (vec (repeatedly 3 #(random-pattern r 1000 w)))
        apicals (vec (repeatedly 3 #(random-pattern r 1000 w)))
        m (reduce (fn [m [b ap]] (learn3 m active-columns b ap))
                  model (map vector basals apicals))
        [m active-cells] (reduce (fn [[m out] [b ap]]
                                   (let [m (learn3 m active-columns b ap)]
                                     [m (conj out (cell-set (tm/get-active-cells m)))]))
                                 [m []] (map vector basals apicals))
        m (pair-compute m active-columns
                        (into (set (nth basals 0)) (concat (nth basals 1) (nth basals 2)))
                        (into (set (nth apicals 0)) (nth apicals 1))
                        false)]
    (is (= (set/union (nth active-cells 0) (nth active-cells 1))
           (cell-set (tm/get-active-cells m))))))

;; --- basic sequence memory tests ------------------------------------------------------------

(def ^:dynamic *constant-action*
  "When set, the same action accompanies every pattern."
  nil)

(defn- seq-params [overrides]
  (merge {:column-count n
          :cells-per-column 32
          :initial-permanence 0.5
          :connected-permanence 0.6
          :min-threshold 25
          :sample-size 30
          :permanence-increment 0.1
          :permanence-decrement 0.02
          :basal-predicted-segment-decrement 0.08
          :activation-threshold 25
          :seed 42
          :apical-input-size 0
          :action-input-size (if *constant-action* 1024 0)}
         overrides))

(defn- seq-compute [model active-columns learn?]
  (if *constant-action*
    (tm/compute-action model {:active-columns active-columns
                              :action-sdr *constant-action* :learn? learn?})
    (tm/compute model active-columns (long-array 0) nil learn?)))

(deftest B1-basic-first-order-sequence
  (let [r (rng/make-rng 201)
        model (tm/sequence-memory (seq-params {:cells-per-column 1}))
        sequence (vec (repeatedly 100 #(random-pattern r)))
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                          (tm/reset m)))
                      model (range 2))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [m (seq-compute m (nth sequence i) false)]
          (when (pos? i)
            (is (= (cell-set (tm/get-predicted-cells m))
                   (cell-set (tm/get-active-cells m)))))
          (recur (inc i) m))
        (is true)))))

(deftest B5-first-order-with-32-cells
  (let [r (rng/make-rng 202)
        model (tm/sequence-memory (seq-params {}))
        sequence (vec (repeatedly 100 #(random-pattern r)))
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                          (tm/reset m)))
                      model (range 2))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [m (seq-compute m (nth sequence i) false)]
          (when (pos? i)
            (is (= (cell-set (tm/get-predicted-cells m))
                   (cell-set (tm/get-active-cells m)))))
          (recur (inc i) m))
        (is true)))))

(deftest B7-B8-slow-learning
  (doseq [cpc [1 32]]
    (let [r (rng/make-rng 203)
          model (tm/sequence-memory (seq-params {:cells-per-column cpc
                                                 :initial-permanence 0.2
                                                 :connected-permanence 0.7
                                                 :permanence-increment 0.2}))
          sequence (vec (repeatedly 100 #(random-pattern r)))
          model (reduce (fn [m _]
                          (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                            (tm/reset m)))
                        model (range 4))]
      (loop [i 0 m model]
        (if (< i (count sequence))
          (let [m (seq-compute m (nth sequence i) false)]
            (when (pos? i)
              (is (= (cell-set (tm/get-predicted-cells m))
                     (cell-set (tm/get-active-cells m)))))
            (recur (inc i) m))
          (is true))))))

(deftest B9-not-enough-training
  (let [r (rng/make-rng 204)
        model (tm/sequence-memory (seq-params {:initial-permanence 0.2
                                               :connected-permanence 0.7
                                               :permanence-increment 0.2}))
        sequence (vec (repeatedly 100 #(random-pattern r)))
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                          (tm/reset m)))
                      model (range 3))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [m (seq-compute m (nth sequence i) false)]
          (when (pos? i)
            (is (empty? (cell-set (tm/get-predicted-cells m))))
            (is (= (* w 32) (count (tm/get-active-cells m)))))
          (recur (inc i) m))
        (is true)))))

(deftest B11-spatial-noise-in-inference
  (let [r (rng/make-rng 205)
        model (tm/sequence-memory (seq-params {}))
        sequence (vec (repeatedly 100 #(random-pattern r)))
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m p] (seq-compute m p true)) m sequence)]
                          (tm/reset m)))
                      model (range 2))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [p (noise r (nth sequence i) 3 n)
              m (seq-compute m p false)]
          (when (pos? i)
            (is (= (- w 3) (count (predicted-active m))))
            (is (= 3 (count (predicted-inactive m))))
            (is (= 3 (count (bursting-columns m 32)))))
          (recur (inc i) m))
        (is true)))))

(deftest H2-shared-subsequence-in-the-middle
  (let [r (rng/make-rng 206)
        model (tm/sequence-memory (seq-params {}))
        shared (vec (repeatedly 5 #(random-pattern r)))
        mk-seq (fn [] (vec (concat (repeatedly 10 #(random-pattern r))
                                   shared
                                   (repeatedly 5 #(random-pattern r)))))
        sequences [(mk-seq) (mk-seq)]
        model (reduce (fn [m _]
                        (let [m (reduce (fn [m seq]
                                          (let [m (reduce (fn [m p] (seq-compute m p true)) m seq)]
                                            (tm/reset m)))
                                        m sequences)]
                          m))
                      model (range 20))]
    (doseq [seq sequences]
      (loop [i 0 m model]
        (if (< i (count seq))
          (let [m (seq-compute m (nth seq i) false)]
            (when (pos? i)
              (is (= (cell-set (tm/get-predicted-cells m))
                     (cell-set (tm/get-active-cells m)))))
            (recur (inc i) m))
          (is true))))))

(deftest H3-shared-subsequence-at-the-beginning
  (let [r (rng/make-rng 207)
        model (tm/sequence-memory (seq-params {}))
        shared (vec (repeatedly 5 #(random-pattern r)))
        sequences [(vec (concat shared (repeatedly 15 #(random-pattern r))))
                   (vec (concat shared (repeatedly 15 #(random-pattern r))))]
        model (reduce (fn [m _]
                        (reduce (fn [m seq]
                                  (let [m (reduce (fn [m p] (seq-compute m p true)) m seq)]
                                    (tm/reset m)))
                                m sequences))
                      model (range 20))]
    (doseq [seq sequences]
      (loop [i 0 m model]
        (if (< i (count seq))
          (let [m (seq-compute m (nth seq i) false)]
            (when (pos? i)
              (if (= i 5)
                (do
                  (is (set/subset? (cell-set (tm/get-active-cells m))
                                           (cell-set (tm/get-predicted-cells m))))
                  (is (> (count (tm/get-predicted-cells m)) (count (tm/get-active-cells m)))))
                (is (= (cell-set (tm/get-predicted-cells m))
                       (cell-set (tm/get-active-cells m))))))
            (recur (inc i) m))
          (is true))))))

(deftest cell-death-fault-tolerance
  (testing "killing cells mid-training degrades gracefully and recovers"
    (let [r (rng/make-rng 208)
          model (tm/sequence-memory (seq-params {}))
          shared (vec (repeatedly 5 #(random-pattern r)))
          sequences [(vec (concat (repeatedly 10 #(random-pattern r))
                                  shared
                                  (repeatedly 5 #(random-pattern r))))
                     (vec (concat (repeatedly 10 #(random-pattern r))
                                  shared
                                  (repeatedly 5 #(random-pattern r))))]
          train-pass (fn [m]
                       (reduce (fn [m seq]
                                 (let [m (reduce (fn [m p] (seq-compute m p true)) m seq)]
                                   (tm/reset m)))
                               m sequences))
          hit-fraction (fn [m sequence]
                         (let [m (tm/reset m)
                               [hits total]
                               (loop [i 0 m m hits 0 total 0]
                                 (if (< i (count sequence))
                                   (let [m (seq-compute m (nth sequence i) false)
                                         pred (cell-set (tm/get-predicted-cells m))
                                         act (cell-set (tm/get-active-cells m))]
                                     (if (pos? i)
                                       (recur (inc i) m
                                              (if (seq (set/intersection pred act)) (inc hits) hits)
                                              (inc total))
                                       (recur (inc i) m hits total)))
                                   [hits total]))]
                           (/ (double hits) (double (max 1 total)))))
          model (reduce (fn [m _] (train-pass m)) model (range 10))
          before (hit-fraction model (first sequences))
          killed (tm/kill-cells! model 0.4)
          after-kill (hit-fraction killed (first sequences))
          relearned (reduce (fn [m _] (train-pass m)) killed (range 10))
          recovered (hit-fraction relearned (first sequences))
          replay (reduce (fn [m p] (seq-compute m p false))
                         (tm/reset relearned) (first sequences))
          dead (:dead relearned)]
      (is (> before 0.8) (str "prediction hit fraction before death " before))
      (is (< after-kill (* 0.5 before))
          (str "accuracy drops after 40% cell death: " after-kill " vs " before))
      (is (> recovered (* 0.8 before))
          (str "remaining cells relearn: " recovered " vs " before))
      (is (pos? (long (count (tm/get-active-cells replay)))))
      (is (empty? (set/intersection dead (cell-set (tm/get-active-cells replay))))
          "dead cells never activate after fault injection")
      (is (empty? (set/intersection dead (cell-set (tm/get-predicted-cells replay))))
          "dead cells are never predicted after fault injection"))))

;; --- remaining shared htmresearch tests --------------------------------------------------

(defn- shuffle-vec [rng xs]
  (let [v (vec xs)
        n (count v)
        perm (rng/sample-indices rng n n)]
    (mapv #(nth v (long %)) perm)))

(defn- contains-sublist? [xs sub]
  (let [n (count xs) m (count sub)]
    (and (pos? m) (<= m n)
         (some (fn [i] (= (subvec (vec xs) i (+ i m)) (vec sub))) (range (inc (- n m)))))))

(defn- longest-shared-subseq
  "Longest contiguous subsequence occurring more than once across `sequences`
  (port of getLongestSharedSubsequence in sequence_memory_test_base.py)."
  [sequences]
  (let [seqs (mapv vec sequences)
        nseq (count seqs)
        best (atom [])]
    (dotimes [si nseq]
      (let [cur (seqs si)]
        (dotimes [i0 (count cur)]
          (loop [i i0 cand [(cur i0)]]
            (let [others (cons (subvec cur (inc i)) (subvec seqs (inc si)))]
              (when (some #(contains-sublist? % cand) others)
                (when (> (count cand) (count @best)) (reset! best cand))
                (when (< (inc i) (count cur))
                  (recur (inc i) (conj cand (cur (inc i)))))))))))
    @best))

(deftest B3-long-first-order-sequence
  (let [r (rng/make-rng 301)
        model (tm/sequence-memory (seq-params {:cells-per-column 1}))
        sequence (vec (repeatedly 300 #(random-pattern r)))
        model (reduce (fn [m _]
                        (tm/reset (reduce (fn [m p] (seq-compute m p true)) m sequence)))
                      model (range 2))]
    (loop [i 0 m model]
      (if (< i (count sequence))
        (let [m (seq-compute m (nth sequence i) false)]
          (when (pos? i)
            (is (= (cell-set (tm/get-predicted-cells m))
                   (cell-set (tm/get-active-cells m)))))
          (recur (inc i) m))
        (is true)))))

(deftest B4-B6-multiple-first-order-sequences
  (doseq [cpc [1 32]]
    (let [r (rng/make-rng (+ 302 cpc))
          model (tm/sequence-memory (seq-params {:cells-per-column cpc}))
          sequences [(vec (repeatedly 300 #(random-pattern r)))
                     (vec (repeatedly 300 #(random-pattern r)))
                     (vec (repeatedly 300 #(random-pattern r)))]
          model (reduce (fn [m _]
                          (reduce (fn [m seq]
                                    (tm/reset (reduce (fn [m p] (seq-compute m p true)) m seq)))
                                  m sequences))
                        model (range 2))]
      (doseq [seq sequences]
        (loop [i 0 m model]
          (if (< i (count seq))
            (let [m (seq-compute m (nth seq i) false)]
              (when (pos? i)
                (is (= (cell-set (tm/get-predicted-cells m))
                       (cell-set (tm/get-active-cells m)))))
              (recur (inc i) m))
            (is true)))))))

(deftest H1-shared-subsequence-with-one-cell-per-column
  (let [r (rng/make-rng 303)
        model (tm/sequence-memory (seq-params {:cells-per-column 1}))
        shared (vec (repeatedly 5 #(random-pattern r)))
        mk (fn [] (vec (concat (repeatedly 10 #(random-pattern r))
                               shared
                               (repeatedly 5 #(random-pattern r)))))
        sequences [(mk) (mk)]
        model (reduce (fn [m _]
                        (reduce (fn [m seq]
                                  (tm/reset (reduce (fn [m p] (seq-compute m p true)) m seq)))
                                m sequences))
                      model (range 20))]
    (doseq [seq sequences]
      (loop [i 0 m model]
        (if (< i (count seq))
          (let [m (seq-compute m (nth seq i) false)]
            (when (pos? i)
              (if (= i 15)
                (do
                  (is (set/subset? (cell-set (tm/get-active-cells m))
                                   (cell-set (tm/get-predicted-cells m))))
                  (is (> (count (tm/get-predicted-cells m)) (count (tm/get-active-cells m)))))
                (is (= (cell-set (tm/get-predicted-cells m))
                       (cell-set (tm/get-active-cells m))))))
            (recur (inc i) m))
          (is true))))))

(deftest H9-spatial-noise-with-shared-subsequence
  (let [r (rng/make-rng 304)
        model (tm/sequence-memory (seq-params {}))
        shared (vec (repeatedly 5 #(random-pattern r)))
        mk (fn [] (vec (concat (repeatedly 10 #(random-pattern r))
                               shared
                               (repeatedly 5 #(random-pattern r)))))
        sequences [(mk) (mk)]
        model (reduce (fn [m _]
                        (reduce (fn [m seq]
                                  (tm/reset (reduce (fn [m p] (seq-compute m p true)) m seq)))
                                m sequences))
                      model (range 20))]
    (doseq [seq sequences]
      (loop [i 0 m model]
        (if (< i (count seq))
          (let [p (noise r (nth seq i) 3 n)
                m (seq-compute m p false)]
            (when (pos? i)
              (is (= (- w 3) (count (predicted-active m))))
              (is (= 3 (count (predicted-inactive m))))
              (is (= 3 (count (bursting-columns m 32)))))
            (recur (inc i) m))
          (is true))))))

(deftest H10-predicted-segment-decrement-reduces-orphan-predictions
  (let [r (rng/make-rng 305)
        shared (vec (repeatedly 3 #(random-pattern r)))
        sequences [(vec (concat (repeatedly 5 #(random-pattern r))
                                shared
                                (repeatedly 2 #(random-pattern r))))
                   (vec (concat (repeatedly 5 #(random-pattern r))
                                shared
                                (repeatedly 2 #(random-pattern r))))]
        noisy-seq (fn [seq] (mapv #(noise r % 2 n) seq))
        noisy-data (vec (repeatedly 10 #(mapv noisy-seq sequences)))
        train (fn [decrement]
                (let [model (tm/sequence-memory (seq-params {:initial-permanence 0.70
                                                             :basal-predicted-segment-decrement decrement}))]
                  (reduce (fn [m pass]
                            (reduce (fn [m seq]
                                      (tm/reset (reduce (fn [m p] (seq-compute m p true)) m seq)))
                                    m pass))
                          model noisy-data)))
        count-inactive (fn [model learn?]
                         (reduce (fn [acc seq]
                                   (let [m (reduce (fn [m p] (seq-compute m p learn?)) model seq)]
                                     (+ acc (count (predicted-inactive-columns m 32)))))
                                 0 sequences))
        before-model (train 0.0)
        after-model (train 0.08)
        before-count (count-inactive before-model false)
        after-count (count-inactive after-model false)]
    (is (> before-count 0))
    (is (> before-count after-count))))

(deftest H4-shared-patterns-shuffled
  (let [r (rng/make-rng 306)
        model (tm/sequence-memory (seq-params {}))
        elements (vec (repeatedly 10 #(random-pattern r)))
        two-shuffles (loop [tries 0]
                       (let [a (shuffle-vec r elements)
                             b (shuffle-vec r elements)
                             shared (longest-shared-subseq [a b])]
                         (if (or (< (count shared) 4) (> tries 50))
                           [a b]
                           (recur (inc tries)))))
        sequences two-shuffles
        model (reduce (fn [m _]
                        (reduce (fn [m seq]
                                  (tm/reset (reduce (fn [m p] (seq-compute m p true)) m seq)))
                                m sequences))
                      model (range 40))]
    (doseq [seq sequences]
      (loop [i 0 m model]
        (if (< i (count seq))
          (let [m (seq-compute m (nth seq i) false)]
            (when (pos? i)
              (if (> i 5)
                (is (= (cell-set (tm/get-predicted-cells m))
                       (cell-set (tm/get-active-cells m))))
                (is (set/subset? (cell-set (tm/get-active-cells m))
                                 (cell-set (tm/get-predicted-cells m))))))
            (recur (inc i) m))
          (is true))))))

(deftest H5-shared-patterns-and-shared-subsequence
  (let [r (rng/make-rng 307)
        model (tm/sequence-memory (seq-params {}))
        elements (vec (repeatedly 20 #(random-pattern r)))
        shared (vec (repeatedly 5 #(random-pattern r)))
        mk (fn []
             (let [s (shuffle-vec r elements)]
               (vec (concat (subvec s 0 10) shared (subvec s 10)))))
        sequences [(mk) (mk)]
        model (reduce (fn [m _]
                        (reduce (fn [m seq]
                                  (tm/reset (reduce (fn [m p] (seq-compute m p true)) m seq)))
                                m sequences))
                      model (range 80))]
    (doseq [seq sequences]
      (loop [i 0 m model]
        (if (< i (count seq))
          (let [m (seq-compute m (nth seq i) false)]
            (when (pos? i)
              (if (> i 5)
                (is (= (cell-set (tm/get-predicted-cells m))
                       (cell-set (tm/get-active-cells m))))
                (is (set/subset? (cell-set (tm/get-active-cells m))
                                 (cell-set (tm/get-predicted-cells m))))))
            (recur (inc i) m))
          (is true))))))

(deftest zero-permanence-synapses-are-destroyed-and-slots-reused
  (testing "dead synapses are removed, ignored by activity and slots reused"
    (let [c0 (holon.columns.connections/empty-connections 4 8)
          [c1 ids] (holon.columns.connections/create-segments c0 [0])
          sid (aget ^longs ids 0)
          c2 (holon.columns.connections/grow-synapses-to-sample
              c1 (rng/make-rng 1) (long-array [sid])
              (long-array [0 1 2 3]) 4 0.5)
          seg-syn-count (fn [c] (aget ^longs (:seg-syn-count c) sid))
          syn-list (fn [c]
                     (loop [e (aget ^longs (:seg-head c) sid) acc []]
                       (if (>= e 0)
                         (recur (aget ^longs (:syn-next c) e)
                                (conj acc [(aget ^longs (:syn-pre c) e) (aget ^doubles (:syn-perm c) e)]))
                         acc)))]
      (is (= 4 (seg-syn-count c2)))
      ;; learn with only [0 1] active: synapses to 2,3 decrement 0.5 -> clamped 0 and destroyed
      (let [c3 (holon.columns.connections/adjust-synapses
                c2 (long-array [sid]) (long-array [0 1]) 0.1 -0.5)
            present (set (map first (syn-list c3)))]
        (is (= 2 (seg-syn-count c3)))
        (is (= #{0 1} present))
        (testing "destroyed synapses no longer contribute to activity"
          (let [act (holon.columns.connections/activity c3 (long-array [2 3]) 0.5)]
            (is (= 0 (aget ^longs (:potential act) sid)))
            (is (= 0 (aget ^longs (:connected act) sid)))))
        (testing "destroyed synapses are unlinked from presynaptic posting lists"
          (doseq [bit [2 3]]
            (is (not (some (fn [[pre _]] (= pre bit)) (syn-list c3))))))
        (testing "destroyed slots are reused when growing again"
          (let [cap-before (long (:syn-count c3))
                c4 (holon.columns.connections/grow-synapses-to-sample
                    c3 (rng/make-rng 2) (long-array [sid])
                    (long-array [2 3]) 2 0.4)]
            (is (= 4 (seg-syn-count c4)))
            (is (= cap-before (long (:syn-count c4)))
                "free synapse slots were reused instead of bumping the high-water mark")))))))

(deftest adjust-active-synapses-destroys-zero-permanence
  (let [c0 (holon.columns.connections/empty-connections 4 8)
        [c1 ids] (holon.columns.connections/create-segments c0 [0])
        sid (aget ^longs ids 0)
        c2 (holon.columns.connections/grow-synapses-to-sample
            c1 (rng/make-rng 1) (long-array [sid]) (long-array [0 1]) 2 0.3)
        c3 (holon.columns.connections/adjust-active-synapses
            c2 (long-array [sid]) (long-array [0]) -0.5)]
    (is (= 1 (aget ^longs (:seg-syn-count c3) sid)))
    (is (= 0 (aget ^longs (:potential (holon.columns.connections/activity c3 (long-array [0]) 0.5)) sid)))
    (is (= 1 (aget ^longs (:potential (holon.columns.connections/activity c3 (long-array [1]) 0.2)) sid)))))

(deftest max-synapses-per-segment-is-enforced
  (let [r (rng/make-rng 77)
        model (tm/pair-memory {:column-count 4 :cells-per-column 2 :basal-input-size 12
                               :apical-input-size 0 :min-threshold 2 :activation-threshold 2
                               :reduced-basal-threshold 2 :sample-size 20
                               :max-synapses-per-segment 3
                               :initial-permanence 0.5 :connected-permanence 0.6
                               :permanence-increment 0.1 :permanence-decrement 0.02
                               :seed 3})
        model (tm/compute-pair model [0] (long-array [0 1 2 3 4 5]) nil nil nil true)
        c (:basal model)]
    (is (= 3 (long (:syn-count c))) "new segment grows at most max-synapses-per-segment")
    (let [model (reduce (fn [m _]
                          (tm/compute-pair m [0] (long-array [6 7 8 9]) nil nil nil true))
                        model (range 5))
          c (:basal model)]
      (is (<= (long (:syn-count c)) 6) "later growth never exceeds the per-segment cap")
      (is (every? #(<= (long %) 3) (vec (:seg-syn-count c)))))))

(deftest kill-cells-replaces-dead-set-and-tie-break-prefers-lowest-cell
  (let [m (tm/sequence-memory (seq-params {:column-count 8 :cells-per-column 4 :seed 5}))
        m1 (tm/kill-cells! m 0.5)
        n1 (count (:dead m1))
        m2 (tm/kill-cells! m1 0.25)]
    (is (= 16 n1))
    (is (= 8 (count (:dead m2))) "a later kill-cells call replaces the dead set, as upstream does")
    (is (= (set (take 8 (vec (:zombie-permutation m2)))) (:dead m2))))
  (let [c0 (holon.columns.connections/empty-connections 8 8)
        [c1 ids] (holon.columns.connections/create-segments c0 [2 0])
        ;; segments 0 (cell 2) and 1 (cell 0); give both overlap 2 from input [0 1]
        c2 (holon.columns.connections/grow-synapses-to-sample
            c1 (rng/make-rng 3) (long-array [0 1]) (long-array [0 1]) 2 0.6)
        best (holon.columns.connections/choose-best-segment-per-column
              c2 (long-array [0 2]) (long-array [0 1]) (long-array [2 2]) 4)]
    (is (= [1] (vec best)) "equal overlap picks the lower cell, not the lower segment id")))

(deftest new-segment-can-be-empty-when-max-synapses-is-zero
  (let [model (tm/pair-memory {:column-count 4 :cells-per-column 2 :basal-input-size 8
                               :apical-input-size 0 :min-threshold 2 :activation-threshold 2
                               :reduced-basal-threshold 2 :sample-size 4
                               :max-synapses-per-segment 0 :initial-permanence 0.5
                               :connected-permanence 0.6 :permanence-increment 0.1
                               :permanence-decrement 0.02 :seed 4})
        model (tm/compute-pair model [0] (long-array [0 1 2]) nil nil nil true)]
    (is (pos? (long (get-in model [:basal :seg-count]))))
    (is (= 0 (long (get-in model [:basal :syn-count])))
        "max-synapses-per-segment 0 creates no synapses on a new segment")))

(deftest permanences-behave-as-float32-like-nupic-real32
  (let [c0 (holon.columns.connections/empty-connections 4 8)
        [c1 ids] (holon.columns.connections/create-segments c0 [0])
        sid (aget ^longs ids 0)
        c2 (holon.columns.connections/grow-synapses-to-sample
            c1 (rng/make-rng 1) (long-array [sid]) (long-array [0 1]) 2 0.21)
        p-before (vec (take 2 ^doubles (:syn-perm c2)))
        _ (holon.columns.connections/adjust-synapses
           c2 (long-array [sid]) (long-array [1]) 0.1 0.0)
        p-after (vec (take 2 ^doubles (:syn-perm c2)))]
    (is (= (vec (repeat 2 (double (float 0.21)))) p-before))
    (is (= (double (float 0.31)) (nth p-after 0)))
    (is (not= 0.31 (nth p-after 0)))))


(deftest activity-skips-synapses-pointing-past-stale-segment-count
  ;; guard against corrupt/stale scalar metadata; stale connection values are
  ;; unsupported and callers must thread the returned value
  (let [c0 (holon.columns.connections/empty-connections 4 8)
        [c1 _] (holon.columns.connections/create-segments c0 [0])
        stale (assoc c1 :seg-count 1)
        [c2 ids2] (holon.columns.connections/create-segments c1 [1])
        sid2 (aget ^longs ids2 0)
        c3 (holon.columns.connections/grow-synapses-to-sample
            c2 (rng/make-rng 1) (long-array [sid2]) (long-array [0 1]) 2 0.5)
        act (holon.columns.connections/activity stale (long-array [0 1]) 0.5)]
    (is (= 1 (alength ^longs (:potential act))))
    (is (= 0 (aget ^longs (:potential act) 0)))
    (is (= 0 (aget ^longs (:connected act) 0)))))

(deftest activity-bounds-stale-posting-ids-before-capacity-growth
  ;; stale maps are unsupported; kernel guards only avoid undefined reads
  (let [c0 (holon.columns.connections/empty-connections 4 1200)
        [c1 ids] (holon.columns.connections/create-segments c0 [0])
        sid (aget ^longs ids 0)
        stale c1
        cands (long-array (range 1100))
        c2 (holon.columns.connections/grow-synapses-to-sample
            c1 (rng/make-rng 5) (long-array [sid]) cands 1100 0.5)]
    (is (> (long (:syn-cap c2)) 1024) "growth crossed the old synapse capacity")
    (let [a-stale (holon.columns.connections/activity stale (long-array [1099]) 0.5)
          a-live (holon.columns.connections/activity c2 (long-array [1099]) 0.5)]
      (is (= 0 (aget ^longs (:potential a-stale) sid))
          "out-of-range posting ids are skipped instead of reading past stale arrays")
      (is (= 1 (aget ^longs (:potential a-live) sid)))
      (is (= 1 (aget ^longs (:connected a-live) sid)))))
  (let [c0 (holon.columns.connections/empty-connections 4 8)
        [c1 ids] (holon.columns.connections/create-segments c0 [0])
        sid (aget ^longs ids 0)
        c2 (holon.columns.connections/grow-synapses-to-sample
            c1 (rng/make-rng 1) (long-array [sid]) (long-array [0]) 1 0.5)
        stale-count (assoc c2 :syn-count 0)
        act (holon.columns.connections/activity stale-count (long-array [0]) 0.5)]
    (is (= 0 (aget ^longs (:potential act) sid)))
    (is (= 0 (aget ^longs (:connected act) sid)))))

(deftest inference-activation-matches-spec-and-skips-learning-side-effects
  (let [params (seq-params {:column-count 16 :cells-per-column 4 :min-threshold 3
                            :activation-threshold 3 :reduced-basal-threshold 3
                            :sample-size 4 :seed 7})
        pats (mapv #(long-array %) [[0 3 7 11] [1 4 8 12] [2 5 9 13] [3 6 10 14]])
        train (fn []
                (let [m0 (tm/sequence-memory params)]
                  (reduce (fn [m _]
                            (reduce (fn [m p] (tm/compute m p (long-array 0) nil true))
                                    m pats))
                          m0 (range 3))))
        m (train)
        prior-pred (vec (:predicted-cells m))
        prior-rng (vec (:rng m))
        syn-before (vec (:syn-perm (:basal m)))
        seg-before (long (:seg-count (:basal m)))
        ;; novel bursting pattern: none of these columns is predicted
        active-cols [4 5 6]
        pred-cols (set (map #(quot (long %) 4) prior-pred))
        _ (assert (not-any? pred-cols active-cols) "test pattern must burst")
        out (tm/activate-cells m (long-array active-cols) (long-array 0) (long-array 0)
                               (long-array 0) (long-array 0) false)
        expected-active (vec (sort (for [c active-cols i (range 4)] (+ (* (long c) 4) i))))]
    (is (empty? (filter pred-cols active-cols)) "the test pattern is not predicted")
    (is (= expected-active (vec (tm/get-active-cells out))))
    (is (empty? (vec (tm/get-predicted-active-cells out))))
    (is (empty? (vec (tm/get-winner-cells out)))
        "inference leaves winner cells empty on a burst, unlike the learning path")
    (is (= prior-rng (vec (:rng out))) "inference does not consume rng")
    (is (= seg-before (long (:seg-count (:basal out)))) "inference does not grow segments")
    (is (= syn-before (vec (:syn-perm (:basal out)))) "inference does not mutate permanences"))
  ;; compare inference activate with the learning path's activation calculation
  ;; on identically seeded models
  (let [params (seq-params {:column-count 16 :cells-per-column 4 :min-threshold 3
                            :activation-threshold 3 :reduced-basal-threshold 3
                            :sample-size 4 :seed 11})
        pats (mapv #(long-array %) [[0 3 7 11] [1 4 8 12] [2 5 9 13] [3 6 10 14]])
        train (fn []
                (let [m0 (tm/sequence-memory params)]
                  (reduce (fn [m _]
                            (reduce (fn [m p] (tm/compute m p (long-array 0) nil true))
                                    m pats))
                          m0 (range 3))))
        m1 (tm/depolarize-cells (train) (long-array [0 1 2 3 4 5 6]) (long-array 0) true)
        m2 (tm/depolarize-cells (train) (long-array [0 1 2 3 4 5 6]) (long-array 0) true)
        cols (long-array [0 3 7 11])
        o1 (tm/activate-cells m1 cols (long-array [0 1 2]) (long-array 0)
                            (long-array [4 5 6]) (long-array 0) false)
        o2 (tm/activate-cells m2 cols (long-array [0 1 2]) (long-array 0)
                            (long-array [4 5 6]) (long-array 0) true)]
    (is (= (vec (tm/get-active-cells o2)) (vec (tm/get-active-cells o1))))
    (is (= (vec (tm/get-predicted-active-cells o2))
           (vec (tm/get-predicted-active-cells o1))))))

(deftest activate-inference-normalizes-unsorted-and-duplicate-columns
  (let [params (seq-params {:column-count 64 :cells-per-column 4
                            :min-threshold 3 :activation-threshold 3
                            :reduced-basal-threshold 3 :sample-size 4
                            :seed 11})
        pats (mapv (fn [base] (long-array (range base (+ base 6)))) [0 10 20 30])
        trained (reduce (fn [m _]
                          (tm/reset
                           (reduce (fn [m p] (tm/compute m p nil nil true)) m pats)))
                        (tm/sequence-memory params) (range 8))
        killed (tm/kill-cells! trained 0.4)
        state (-> killed
                  (tm/compute (nth pats 0) nil nil false)
                  (tm/compute (nth pats 1) nil nil false))
        pred-cols (vec (sort (distinct (map #(quot (long %) 4)
                                            (vec (:predicted-cells state))))))
        ; unsorted order, includes predicted columns and a burst column, with duplicates
        extra (first (remove (set pred-cols) [0 9 15 25 40]))
        cols (vec (concat (reverse pred-cols) [extra extra (first pred-cols)]))
        sorted (long-array (vec (sort (distinct cols))))
        sorted? (fn [^longs a]
                  (let [n (alength a)]
                    (loop [i 1]
                      (if (< i n)
                        (if (<= (aget a i) (aget a (dec i))) false (recur (inc i)))
                        true))))
        out-vec (tm/activate-cells state cols nil nil nil nil false)
        out-arr (tm/activate-cells state (long-array cols) nil nil nil nil false)
        out-sorted (tm/activate-cells state sorted nil nil nil nil false)
        dead (:dead state)
        active (vec (:active-cells out-vec))
        active-arr (vec (:active-cells out-arr))
        expected (vec (:active-cells out-sorted))
        pred-active (vec (:predicted-active-cells out-vec))]
    (is (seq pred-cols) "the test state has predictions to match")
    (is (seq pred-active) "the chosen columns include predicted columns")
    (is (sorted? (:active-cells out-vec)))
    (is (sorted? (:active-cells out-arr)))
    (is (= expected active))
    (is (= expected active-arr))
    (is (= (vec (:predicted-active-cells out-sorted)) pred-active))
    (is (empty? (filter dead active)))
    (is (empty? (filter dead pred-active)))
    (is (empty? (filter dead active-arr)))))

(deftest stale-handle-fails-fast
  (let [pat (fn [i] (vec (sort (take 8 (range (* i 20) (+ (* i 20) 8))))))
        p0 (pat 0) p1 (pat 1) p2 (pat 2)
        tm0 (tm/sequence-memory {:column-count 64 :cells-per-column 4
                                 :min-threshold 2 :activation-threshold 2
                                 :reduced-basal-threshold 2 :sample-size 5
                                 :initial-permanence 0.5 :connected-permanence 0.6
                                 :seed 3})
        tm1 (tm/compute tm0 p0 nil nil true)
        tm2 (tm/compute tm1 p1 nil nil true)]
    (testing "learning on a stale sequence handle throws immediately"
      (is (thrown-with-msg? Exception #"stale TM handle" (tm/compute tm0 p1 nil nil true)))
      (is (thrown-with-msg? Exception #"stale TM handle" (tm/compute tm1 p2 nil nil true))))
    (testing "the fresh returned handle still learns"
      (let [tm3 (tm/compute tm2 p2 nil nil true)]
        (is (some? tm3))
        (is (pos? (alength ^longs (tm/get-active-cells tm3))))
        (testing "reset keeps inference safe but a learning reset invalidates both handles"
          (let [r (tm/reset tm3)
                r1 (tm/compute r p0 nil nil false)]
            (is (some? r1))
            (is (some? (tm/compute tm3 p0 nil nil false))))
          (let [r1 (tm/reset tm3)
                r2 (tm/compute r1 p0 nil nil true)]
            (is (some? r2))
            (is (thrown-with-msg? Exception #"stale TM handle"
                                  (tm/compute tm3 p0 nil nil true))))))
    (testing "pair memory stale handle throws and fresh handle learns"
      (let [pm0 (tm/pair-memory {:column-count 16 :basal-input-size 32
                                 :cells-per-column 2 :min-threshold 2
                                 :activation-threshold 2 :reduced-basal-threshold 2
                                 :sample-size 4 :seed 5})
            pm1 (tm/compute-pair pm0 [0 1] (long-array [0 1 2 3]) nil nil nil true)]
        (is (thrown-with-msg? Exception #"stale TM handle"
                              (tm/compute-pair pm0 [0 1] (long-array [4 5]) nil nil nil true)))
        (is (some? (tm/compute-pair pm1 [0 1] (long-array [4 5]) nil nil nil true)))))
    (testing "nor is anything read of a stale handle that is in the connections"
      (let [learned (fn [m] (tm/compute-pair m [0 1] (long-array [0 1 2 3]) nil nil nil true))
            old (learned (tm/pair-memory {:column-count 16 :basal-input-size 32 :cells-per-column 2
                                          :min-threshold 2 :activation-threshold 2 :reduced-basal-threshold 2
                                          :sample-size 4 :initial-permanence 0.6 :seed 5}))
            now (learned old)]
        (doseq [[what f] {"basal" tm/get-basal-predicted-cells "apical" tm/get-apical-predicted-cells
                          "next basal" tm/get-next-basal-predicted-cells "next apical" tm/get-next-apical-predicted-cells
                          "context" tm/context-cells}]
          (testing what
            (is (thrown-with-msg? Exception #"stale TM handle" (f old)))
            (is (some? (f now)))))))
    (testing "kill-cells! invalidates the old handle"
      (let [base (tm/compute (tm/compute (tm/sequence-memory {:column-count 64 :cells-per-column 4
                                                               :min-threshold 2 :activation-threshold 2
                                                               :reduced-basal-threshold 2 :sample-size 5
                                                               :initial-permanence 0.5 :connected-permanence 0.6
                                                               :seed 3})
                                          p0 nil nil true) p1 nil nil true)
            k (tm/kill-cells! base 0.1)]
        (is (thrown-with-msg? Exception #"stale TM handle" (tm/compute base p0 nil nil true)))
        (is (some? (tm/compute k p0 nil nil false))))))))

;; --- performance regression / parity helpers ------------------------------------------------

(defn- model-state-digest
  "Deterministic digest over all TM activity/connection state, including the
  raw connection arrays and checkpoint-relevant scalars, for bit-exact parity
  checks of the learning activation path."
  [m]
  (let [sb (StringBuilder.)]
    (.append sb (pr-str (vec (:rng m))))
    (.append sb (pr-str (:dead m)))
    (.append sb (pr-str (:zombie-permutation m)))
    (doseq [k [:active-cells :winner-cells :predicted-cells :predicted-active-cells
               :active-basal-segments :active-apical-segments
               :matching-basal-segments :matching-apical-segments
               :basal-potential-overlaps :apical-potential-overlaps
               :prev-predicted-cells :prev-apical-input :prev-apical-growth-candidates
               :dead-sorted]]
      (when-let [a (get m k)]
        (.append sb (pr-str (if (instance? (Class/forName "[J") a) (vec a) a)))))
    (doseq [side [:basal :apical]
            k [:num-cells :input-size :seg-cap :seg-count :syn-cap :syn-count
               :seg-cell :seg-head :seg-syn-count :syn-pre :syn-perm :syn-next
               :syn-seg :syn-pre-next :syn-pre-prev :syn-free-head :pre-head
               :cell-seg-count :mask :stamp]]
      (when-let [v (get-in m [side k])]
        (.append sb (pr-str [k (cond (number? v) v
                                     (or (instance? (Class/forName "[J") v)
                                         (instance? (Class/forName "[D") v)) (vec v)
                                     :else v)]))))
    (format "%016x" (hash (.toString sb)))))

(deftest learning-activate-is-bit-exact-on-seeded-workload
  ;; Digest of the learned state for this exact seeded sequence training run,
  ;; the same before and after segments got a separate action part.
  (let [params {:column-count 2048 :cells-per-column 32 :min-threshold 15
                :activation-threshold 15 :reduced-basal-threshold 15
                :sample-size 40 :basal-predicted-segment-decrement 0.01
                :initial-permanence 0.21 :connected-permanence 0.5
                :permanence-increment 0.1 :permanence-decrement 0.1
                :seed 42 :apical-input-size 0}
        r (rng/make-rng 7)
        pats (mapv (fn [_] (long-array (vec (rng/sample-indices r 2048 40)))) (range 12))
        trained (reduce (fn [m _] (reduce (fn [m p] (tm/compute m p nil nil true)) m pats))
                        (tm/reset (tm/sequence-memory params)) (range 4))
        r2 (rng/make-rng 123)
        extra (mapv (fn [_] (long-array (vec (sort (rng/sample-indices r2 2048 40))))) (range 5))
        final (reduce (fn [m p] (tm/compute m p nil nil true)) trained extra)]
    (is (= "00000000f6f5e21a" (model-state-digest final))
        "learning activation keeps RNG, activity, segments, synapses and scratch arrays bit-identical")))

(deftest learning-activate-normalizes-unsorted-active-columns
  (let [params {:column-count 64 :cells-per-column 4 :min-threshold 3
                :activation-threshold 3 :reduced-basal-threshold 3
                :sample-size 5 :initial-permanence 0.5 :connected-permanence 0.6
                :permanence-increment 0.1 :permanence-decrement 0.02
                :seed 21 :apical-input-size 0}
        r (rng/make-rng 5)
        pats (mapv (fn [_] (vec (sort (rng/sample-indices r 64 8)))) (range 12))
        run (fn [cols-fn]
              (reduce (fn [m p] (tm/compute m (cols-fn p) nil nil true))
                      (tm/sequence-memory params) pats))
        sorted-run (run identity)
        unsorted-run (run (fn [p] (long-array (reverse p))))]
    (is (= (vec (tm/get-active-cells sorted-run))
           (vec (tm/get-active-cells unsorted-run))))
    (is (= (model-state-digest sorted-run) (model-state-digest unsorted-run))
        "sorted vectors, sorted long-arrays and unsorted long-arrays activate identically")))

;; --- microbench probe ------------------------------------------------------------------------

(defn- bench-us [f warm n]
  (dotimes [_ warm] (f))
  (let [ts (double-array n)]
    (dotimes [i n]
      (let [t0 (System/nanoTime)]
        (f)
        (aset ts i (/ (double (- (System/nanoTime) t0)) 1000.0))))
    (let [s (java.util.Arrays/copyOf ts (int n))]
      (java.util.Arrays/sort s)
      {:min-us (aget s 0) :median-us (aget s (quot n 2))})))

(defn bench-tm-training-step
  "Opt-in microbench probe for the sequence and pair learning steps.
  Not part of the test run; call from the REPL or via -e."
  []
  (let [params {:column-count 2048 :cells-per-column 32 :min-threshold 15
                :activation-threshold 15 :reduced-basal-threshold 15
                :sample-size 40 :basal-predicted-segment-decrement 0.01
                :initial-permanence 0.21 :connected-permanence 0.5
                :permanence-increment 0.1 :permanence-decrement 0.1
                :seed 42 :apical-input-size 0}
        r (rng/make-rng 7)
        pats (mapv (fn [_] (long-array (vec (rng/sample-indices r 2048 40)))) (range 12))
        trained (reduce (fn [m _] (reduce (fn [m p] (tm/compute m p nil nil true)) m pats))
                        (tm/reset (tm/sequence-memory params)) (range 4))
        st (atom trained)
        seq-train (bench-us
                   #(swap! st (fn [m] (tm/compute m (nth pats 0) nil nil true)))
                   10 120)
        pair-params {:column-count 32 :cells-per-column 4 :basal-input-size 64
                     :apical-input-size 64 :min-threshold 3 :activation-threshold 3
                     :reduced-basal-threshold 2 :sample-size 10
                     :initial-permanence 0.5 :connected-permanence 0.5
                     :permanence-increment 0.1 :permanence-decrement 0.05
                     :max-synapses-per-segment 12 :seed 11}
        pr (rng/make-rng 9)
        pair-trained (reduce (fn [m _]
                               (tm/compute-pair
                                m (long-array (vec (rng/sample-indices pr 32 8)))
                                (long-array (vec (rng/sample-indices pr 64 12)))
                                (long-array (vec (rng/sample-indices pr 64 12)))
                                true))
                             (tm/pair-memory pair-params) (range 60))
        cols (long-array (vec (rng/sample-indices pr 32 8)))
        bas (long-array (vec (rng/sample-indices pr 64 12)))
        ap (long-array (vec (rng/sample-indices pr 64 12)))
        pst (atom pair-trained)
        pair-train (bench-us
                    #(swap! pst (fn [m] (tm/compute-pair m cols bas ap true)))
                    20 200)]
    {:sequence-train seq-train
     :pair-train pair-train}))

(deftest inference-winner-cells-independent-array
  (let [params (seq-params {:column-count 16 :cells-per-column 4 :min-threshold 3
                            :activation-threshold 3 :reduced-basal-threshold 3
                            :sample-size 4 :seed 7})
        pats (mapv #(long-array %) [[0 3 7 11] [1 4 8 12] [2 5 9 13] [3 6 10 14]])
        m (reduce (fn [m _]
                    (reduce (fn [m p] (tm/compute m p (long-array 0) nil true))
                            m pats))
                  (tm/sequence-memory params) (range 3))
        pred-cols (vec (sort (set (map #(quot (long %) 4) (:predicted-cells m)))))
        _ (is (seq pred-cols))
        o (tm/activate-cells m (long-array (take 2 pred-cols))
                             (long-array 0) (long-array 0)
                             (long-array 0) (long-array 0) false)]
    (is (pos? (alength ^longs (:winner-cells o))))
    (is (= (vec (tm/get-winner-cells o))
           (vec (tm/get-predicted-active-cells o))))
    (is (not (identical? (:winner-cells o) (:predicted-active-cells o)))
        "winner cells getter returns an independent array")))

;; --- bwo: action conditioning, safety defaults, segment caps -------------------------------

(deftest bwo-safe-defaults-and-caps
  (is (pos? (double (:basal-predicted-segment-decrement tm/default-params))))
  (is (pos? (double (:apical-predicted-segment-decrement tm/default-params))))
  (is (and (pos? (long (:max-synapses-per-segment tm/default-params)))
           (<= (long (:max-synapses-per-segment tm/default-params)) 128)))
  (is (and (pos? (long (:max-segments-per-cell tm/default-params)))
           (<= (long (:max-segments-per-cell tm/default-params)) 128)))
  (is (= 0 (long (:action-input-size tm/default-params))))
  (let [m (tm/sequence-memory {:column-count 16 :cells-per-column 4})]
    (is (= (* 16 4) (long (get-in m [:params :basal-input-size]))))
    (is (= (* 16 4) (long (get-in m [:params :sensory-basal-input-size])))))
  (is (thrown? Exception (tm/sequence-memory {:action-input-size -1}))))

(defn- action-seq-step [m pat act learn?]
  (tm/compute-action m {:active-columns pat :apical-input (long-array 0)
                        :apical-growth nil :learn? learn?
                        :action-sdr (long-array [act])}))

(defn- action-branch-model [action-size epochs]
  (let [params {:column-count 9 :cells-per-column 1 :min-threshold 3
                :activation-threshold 3 :reduced-basal-threshold 3
                :sample-size 3 :initial-permanence 0.5 :connected-permanence 0.6
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.05 :apical-input-size 0
                :action-input-size action-size :seed 42}
        step (if (pos? action-size) action-seq-step
                 (fn [m pat _ learn?]
                   (tm/compute m pat (long-array 0) nil learn?)))
        A [0 1 2] B [3 4 5] C [6 7 8]]
    (reduce (fn [m _]
              (let [m (tm/reset m)
                    m (step m A 0 true)
                    m (step m B 0 true)
                    m (tm/reset m)
                    m (step m A 1 true)
                    m (step m C 1 true)]
                m))
            (tm/sequence-memory params) (range epochs))))

(defn- pred-cols [m]
  (set (map #(quot (long %) 1) (tm/get-next-predicted-cells m))))

(deftest bwo-action-conditioned-sequence-predictions
  (let [step (fn [m pat act learn? as]
               (if (pos? as) (action-seq-step m pat act learn?)
                   (tm/compute m pat (long-array 0) nil learn?)))
        A [0 1 2] B [3 4 5] C [6 7 8]
        cond-model (action-branch-model 2 12)
        blind-model (action-branch-model 0 12)
        cond0 (step (tm/reset cond-model) A 0 false 2)
        cond1 (step (tm/reset cond-model) A 1 false 2)
        blind0 (step (tm/reset blind-model) A 0 false 0)]
    (is (= #{3 4 5} (pred-cols cond0))
        "action 0 predicts the action-specific next pattern only")
    (is (= #{6 7 8} (pred-cols cond1))
        "action 1 predicts the other action-specific next pattern")
    (is (not= (pred-cols cond0) (pred-cols cond1)))
    (is (= #{3 4 5 6 7 8} (pred-cols blind0))
        "action-blind model predicts the union of both branches")
    (is (< (count (tm/get-next-predicted-cells cond0))
           (count (tm/get-next-predicted-cells blind0)))
        "action conditioning removes wrong-branch predictions")
    (let [pred0 (vec (tm/get-next-predicted-cells cond0))
          pred1 (vec (tm/get-next-predicted-cells cond1))
          m0 (step cond0 B 0 false 2)
          m1 (step cond1 C 1 false 2)]
      (is (= (vec (tm/get-active-cells m0)) (vec (sort pred0)))
          "B is fully predicted under action 0")
      (is (= (vec (tm/get-active-cells m1)) (vec (sort pred1)))
          "C is fully predicted under action 1"))))

(deftest split-activate-depolarize-action-timing
  (let [params {:column-count 9 :cells-per-column 1 :min-threshold 3
                :activation-threshold 3 :reduced-basal-threshold 3
                :sample-size 4 :initial-permanence 0.5 :connected-permanence 0.4
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.05 :apical-input-size 0
                :action-input-size 2 :seed 42}
        A [0 1 2] B [3 4 5] C [6 7 8]
        train (fn [m]
                (let [m (tm/reset m)
                      m (tm/activate-step m {:active-columns A :action-sdr nil :learn? true})
                      m (tm/depolarize-step m {:action-sdr [0] :learn? true})
                      ;; previous depolarize stored action [0]; explicit activate action
                      ;; [1] must learn (A, action 1) -> B, not (A, action 0) -> B
                      m (tm/activate-step m {:active-columns B :action-sdr [1] :learn? true})
                      m (tm/depolarize-step m {:action-sdr [0] :learn? true})
                      m (tm/activate-step m {:active-columns C :action-sdr [0] :learn? true})
                      m (tm/depolarize-step m {:action-sdr [1] :learn? true})]
                  m))
        trained (reduce (fn [m _] (train m)) (tm/sequence-memory params) (range 12))
        pred-after (fn [action]
                     (let [m (tm/reset trained)
                           m (tm/activate-step m {:active-columns A :action-sdr nil :learn? false})
                           m (tm/depolarize-step m {:action-sdr [action] :learn? false})]
                       (set (tm/get-next-predicted-cells m))))
        pred-a0 (pred-after 0)
        pred-a1 (pred-after 1)
        chain (let [m (tm/reset trained)
                    m (tm/activate-step m {:active-columns A :action-sdr nil :learn? false})
                    m (tm/depolarize-step m {:action-sdr [1] :learn? false})
                    m (tm/activate-step m {:active-columns B :action-sdr [1] :learn? false})
                    m (tm/depolarize-step m {:action-sdr [0] :learn? false})]
                {:predicted (set (tm/get-next-predicted-cells m))
                 :active (set (tm/get-active-cells m))})]
    (is (= #{3 4 5} pred-a1)
        "learning uses the explicit a_{t-1} on activate-step, not stored prior action")
    (is (not (contains? pred-a0 3))
        "action 0 must not predict the action-1 branch")
    (is (seq chain))
    (is (seq (:active chain)))
    (is (= #{6 7 8} (:predicted chain))
        "depolarize-step predicts o_{t+1} from current active o_t and selected a_t")))

(deftest multi-group-action-budget-reserves-sensory-synapses
  (let [as (tm-sensorimotor-action-space)
        as2 (sm/action-space [{:id :g1 :actions 2}
                                              {:id :g2 :actions 2}])
        a0 (sm/encode-action-sdr as2 [0 0])
        a1 (holon.sensorimotor/encode-action-sdr as2 [1 1])
        params {:column-count 16 :cells-per-column 1 :min-threshold 4
                :activation-threshold 4 :reduced-basal-threshold 4
                :sample-size 20 :initial-permanence 0.5
                :connected-permanence 0.6 :permanence-increment 0.1
                :permanence-decrement 0.02 :apical-input-size 0
                :action-input-size (:n as2) :seed 42}
        A [0 1 2 3] B [4 5 6 7]
        epoch (fn [m]
                (let [m (tm/reset m)
                      m (tm/activate-step m {:active-columns A :action-sdr nil :learn? true})
                      m (tm/depolarize-step m {:action-sdr a0 :learn? true})
                      m (tm/activate-step m {:active-columns B :action-sdr a0 :learn? true})
                      m (tm/depolarize-step m {:action-sdr a0 :learn? true})]
                  m))
        trained (reduce (fn [m _] (epoch m)) (tm/sequence-memory params) (range 12))
        basal (:basal trained)
        sensory-size 16
        seg-synapses
        (fn [seg]
          (let [^longs head (:seg-head basal)
                ^longs nxt (:syn-next basal)
                ^longs pre (:syn-pre basal)]
            (loop [e (aget head (long seg)) out []]
              (if (and (>= e 0) (< (long e) (alength pre)))
                (recur (aget nxt e) (conj out (aget pre e)))
                out))))
        seg-cells (vec (for [i (range (long (:seg-count basal)))]
                         (aget ^longs (:seg-cell basal) i)))
        b-segs (vec (for [i (range (long (:seg-count basal)))
                          :when (and (>= (long (nth seg-cells i)) 4)
                                     (<= (long (nth seg-cells i)) 7))]
                      i))
        segs (mapv (fn [seg]
                     (let [pres (seg-synapses seg)]
                       {:seg seg
                        :action (count (filter #(>= (long %) sensory-size) pres))
                        :sensory (count (filter #(< (long %) sensory-size) pres))
                        :total (count pres)}))
                   b-segs)
        pred-ok (let [m (tm/reset trained)
                      m (tm/activate-step m {:active-columns A :action-sdr nil :learn? false})
                      m (tm/depolarize-step m {:action-sdr a0 :learn? false})]
                  (set (tm/get-next-predicted-cells m)))
        pred-wrong (let [m (tm/reset trained)
                         m (tm/activate-step m {:active-columns A :action-sdr nil :learn? false})
                         m (tm/depolarize-step m {:action-sdr a1 :learn? false})]
                     (set (tm/get-next-predicted-cells m)))]
    (is (= 48 (long (:action-input-size params))))
    (is (= 24 (count a0)) "two 12-bit groups activate 24 action bits")
    (is (seq segs))
    (is (every? #(and (pos? (long (:action %)))
                      (pos? (long (:sensory %)))
                      (<= (long (:action %)) 20)
                      (<= (long (:sensory %)) 20))
                segs)
        "each part of a new basal segment gets a sample of its own")
    (is (= #{4 5 6 7} pred-ok)
        "action-conditioned prediction still works")
    (is (every? #(or (> (long %) 7) (< (long %) 4)) pred-wrong)
        "wrong action does not predict the trained next pattern")))

(deftest bwo-action-conditioned-pair-memory
  (let [params {:column-count 6 :cells-per-column 2 :basal-input-size 4
                :apical-input-size 0 :min-threshold 2 :activation-threshold 2
                :reduced-basal-threshold 2 :sample-size 4
                :initial-permanence 0.5 :connected-permanence 0.6
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.05
                :action-input-size 2 :seed 17}
        Y0 [0] Y1 [3] ctx [0 1]
        train (fn [m]
                (reduce (fn [m _]
                          (let [m (tm/reset m)
                                m (tm/compute-pair-action
                                   m {:active-columns Y0 :basal-input ctx
                                      :action-sdr [0] :learn? true})]
                            (tm/compute-pair-action
                             m {:active-columns Y1 :basal-input ctx
                                :action-sdr [1] :learn? true})))
                        m (range 12)))
        m (train (tm/pair-memory params))
        p0 (tm/compute-pair-action
            (tm/reset m) {:active-columns Y0 :basal-input ctx
                          :action-sdr [0] :learn? false})
        p1 (tm/compute-pair-action
            (tm/reset m) {:active-columns Y1 :basal-input ctx
                          :action-sdr [1] :learn? false})]
    (is (= #{0} (set (map #(quot (long %) 2) (tm/get-predicted-cells p0)))))
    (is (= #{3} (set (map #(quot (long %) 2) (tm/get-predicted-cells p1)))))
    (is (not= (vec (tm/get-predicted-cells p0))
              (vec (tm/get-predicted-cells p1)))
        "pair memory conditions predictions on action efference copy")
    (is (thrown? Exception
                 (tm/compute-pair-action
                  m {:active-columns Y0 :basal-input ctx
                     :action-sdr [5] :learn? false})))))

(deftest compute-pair-action-forwards-growth-overrides-independently
  (let [params {:column-count 4 :cells-per-column 2 :basal-input-size 6
                :apical-input-size 4 :min-threshold 2 :activation-threshold 2
                :reduced-basal-threshold 2 :sample-size 4 :seed 7
                :action-input-size 2}
        m (tm/pair-memory params)
        capture (fn [overrides]
                  (let [calls (atom [])]
                    (with-redefs [tm/compute-pair
                                  (fn [& args]
                                    (swap! calls conj (vec args))
                                    m)]
                      (tm/compute-pair-action
                       m
                       (merge {:active-columns [0 1] :basal-input [0 1]
                               :apical-input [2 3] :action-sdr [0 1]
                               :learn? true}
                              overrides)))
                    (first @calls)))
        entry (fn [overrides]
                (let [[_ active basal apical bg ag learn] (capture overrides)]
                  {:active (vec active)
                   :basal (vec basal)
                   :apical (vec apical)
                   :basal-growth (when bg (vec bg))
                   :apical-growth (when ag (vec ag))
                   :learn? learn}))]
    (testing "apical-growth without :basal-growth is forwarded"
      (let [r (entry {:apical-growth [9 10 11 12]})]
        (is (= [9 10 11 12] (:apical-growth r)))
        (is (nil? (:basal-growth r)))
        (is (= [2 3] (:apical r)))
        (is (= [0 1 6 7] (:basal r))
            "action bits append at the sensory-basal offset")))
    (testing "both growth overrides forward independently"
      (let [r (entry {:basal-growth [4 5]
                      :apical-growth [13 14 15 16]})]
        (is (= [4 5 6 7] (:basal-growth r))
            "basal growth keeps action bits appended at the sensory offset")
        (is (= [13 14 15 16] (:apical-growth r)))
        (is (= [0 1 6 7] (:basal r)))
        (is (= [2 3] (:apical r)))))
    (testing "basal-growth only forwards nil apical growth for compute-pair default"
      (let [r (entry {:basal-growth [4 5]})]
        (is (= [4 5 6 7] (:basal-growth r)))
        (is (nil? (:apical-growth r)))))
    (testing "neither or explicit nil overrides stay nil"
      (is (nil? (:basal-growth (entry {}))))
      (is (nil? (:apical-growth (entry {}))))
      (is (nil? (:basal-growth (entry {:basal-growth nil}))))
      (is (nil? (:apical-growth (entry {:basal-growth nil}))))
      (is (nil? (:basal-growth (entry {:apical-growth nil}))))
      (is (nil? (:apical-growth (entry {:apical-growth nil})))))))

(deftest bwo-max-segments-per-cell-bounds-growth
  (let [params {:column-count 8 :cells-per-column 2 :min-threshold 2
                :activation-threshold 2 :reduced-basal-threshold 2
                :sample-size 4 :initial-permanence 0.5 :connected-permanence 0.6
                :permanence-increment 0.1 :permanence-decrement 0.02
                :max-segments-per-cell 2 :seed 7 :apical-input-size 0}
        r (rng/make-rng 55)
        model (tm/sequence-memory params)
        seqs (vec (repeatedly 20 #(vec (repeatedly 6 #(random-pattern r 8 3)))))
        trained (reduce (fn [m seq]
                          (tm/reset (reduce (fn [m p] (seq-compute m p true)) m seq)))
                        model seqs)
        c (:basal trained)
        sc (vec (for [i (range (long (:seg-count c)))]
                  (aget ^longs (:seg-cell c) (long i))))]
    (doseq [cell (range 16)]
      (is (<= (count (filter #(= cell %) sc)) 2)
          (str "cell " cell " segments bounded")))
    (is (<= (long (:seg-count c)) (* 16 2))
        "live and recycled segment storage stays bounded by the per-cell cap")))

(deftest bwo-multibit-action-sdr-required-for-prediction
  (let [as (tm-sensorimotor-action-space)]
    (is (= 12 (:bits-per-action as)))
    (is (= [1] (tm-decode-action-bits as (tm-encode-action as 1))))
    (let [params {:column-count 32 :cells-per-column 1
                  :min-threshold 10 :activation-threshold 13
                  :reduced-basal-threshold 13 :sample-size 20
                  :initial-permanence 0.5 :connected-permanence 0.6
                  :permanence-increment 0.1 :permanence-decrement 0.02
                  :basal-predicted-segment-decrement 0.01
                  :apical-input-size 0 :action-input-size (:n as) :seed 42}
          a0 (tm-encode-action as 0)
          a1 (tm-encode-action as 1)
          A (vec (range 0 16))
          B (vec (range 24 32))
          step (fn [m cols bits learn?]
                 (tm/compute-action m {:active-columns cols
                                       :action-sdr bits
                                       :apical-input (long-array 0)
                                       :learn? learn?}))
          train-epoch (fn [m]
                        (let [m (tm/reset m)
                              m (step m A a0 true)]
                          (step m B a0 true)))
          trained (reduce (fn [m _] (train-epoch m))
                          (tm/sequence-memory params) (range 12))
          p-ok (step (tm/reset trained) A a0 false)
          p-wrong (step (tm/reset trained) A a1 false)
          pred-ok (set (tm/get-next-predicted-cells p-ok))
          pred-wrong (set (tm/get-next-predicted-cells p-wrong))
          ;; Repeated wrong-action learning must not depress the action-0
          ;; synapses into uselessness: the segment stays non-matching below
          ;; min-threshold instead of being reinforced wrong.
          trained-wrong (reduce (fn [m _]
                                  (let [m (tm/reset m)
                                        m (step m A a1 true)]
                                    (step m B a1 true)))
                                trained (range 8))
          p-after (step (tm/reset trained-wrong) A a0 false)
          pred-after (set (tm/get-next-predicted-cells p-after))]
      (is (= #{} pred-wrong)
          "sensory context alone under wrong action does not reach basal threshold")
      (is (seq pred-ok))
      (is (every? #(<= 24 (long %) 31) pred-ok)
          "correct action predicts the trained next pattern")
      (is (= pred-ok pred-after)
          "wrong-action learning trials do not destroy the valid action-block synapses"))))

(deftest bwo-split-growth-candidates-apical-offsets
  (let [params {:column-count 4 :cells-per-column 2 :basal-input-size 4
                :apical-input-size 8 :action-input-size 4
                :min-threshold 2 :activation-threshold 2
                :reduced-basal-threshold 2 :sample-size 4 :seed 7}
        m (tm/pair-memory params)
        split (var-get #'holon.columns.temporal-memory/split-growth-candidates)
        [basal-act basal-ctx] (split m :basal (long-array [0 1 4 5 6 7]))
        [apical-act apical-ctx] (split m :apical (long-array [0 1 4 5 7]))]
    (is (= [4 5 6 7] (vec basal-act)))
    (is (= [0 1] (vec basal-ctx)))
    (is (empty? (vec apical-act))
        "apical growth bits are never misclassified as action bits")
    (is (= [0 1 4 5 7] (vec apical-ctx))
        "all apical growth candidates stay in apical context including high indices")))


(deftest replay-single-observation-primes-without-self-transition-learning
  (let [params {:column-count 2 :cells-per-column 1
                :min-threshold 1 :activation-threshold 1
                :reduced-basal-threshold 1 :sample-size 2
                :initial-permanence 0.5 :connected-permanence 0.4
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.0
                :apical-input-size 2 :action-input-size 2 :seed 42}
        tm0 (tm/sequence-memory params)
        [basal _] (conn/create-and-grow-segments
                   (:basal tm0) (:rng tm0) [0] [0 2] 2 0.5)
        tm (assoc tm0 :basal basal)
        before (vec (get-in tm [:basal :syn-perm]))
        out (tm/replay-trajectory
             tm {:active-columns [0] :action-sdr [0] :macro-apical-bits [0]})]
    (is (= before (vec (get-in out [:basal :syn-perm]))))
    (is (= 1 (long (get-in out [:basal :seg-count]))))
    (is (empty? (vec (:active-cells out))))))

(deftest replay-scales-permanence-and-resets-without-new-segments
  (let [params {:column-count 2 :cells-per-column 1
                :min-threshold 1 :activation-threshold 1
                :reduced-basal-threshold 1 :sample-size 2
                :initial-permanence 0.5 :connected-permanence 0.4
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.0
                :apical-input-size 2 :action-input-size 2 :seed 42}
        tm0 (tm/sequence-memory params)
        [basal _] (conn/create-and-grow-segments
                   (:basal tm0) (:rng tm0) [1] [0 2] 2 0.5)
        tm (assoc tm0 :basal basal)
        action-synapse (.indexOf (vec (get-in tm [:basal :syn-pre])) 2)
        p0 (aget ^doubles (get-in tm [:basal :syn-perm]) action-synapse)
        out (tm/replay-trajectory
             tm {:steps [{:active-columns [0] :action-sdr [0]
                           :macro-apical-bits [0]}
                          {:active-columns [1] :action-sdr [0]
                           :macro-apical-bits [0]}]} {})
        p1 (aget ^doubles (get-in out [:basal :syn-perm]) action-synapse)]
    (is (< (Math/abs (- 0.035 (- p1 p0))) 1.0e-6))
    (is (= 1 (long (get-in out [:basal :seg-count]))))
    (is (empty? (vec (:active-cells out))))
    (is (empty? (vec (:winner-cells out))))))

(deftest replay-learns-transitions-with-the-previous-action
  (let [params {:column-count 2 :cells-per-column 1
                :min-threshold 1 :activation-threshold 1
                :reduced-basal-threshold 1 :sample-size 2
                :initial-permanence 0.5 :connected-permanence 0.4
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.0
                :apical-input-size 2 :action-input-size 2 :seed 42}
        tm0 (tm/sequence-memory params)
        [basal _] (conn/create-and-grow-segments
                   (:basal tm0) (:rng tm0) [1] [0 2] 2 0.5)
        tm (assoc tm0 :basal basal)
        pre (vec (get-in tm [:basal :syn-pre]))
        action-synapse (.indexOf pre 2)
        p0 (aget ^doubles (get-in tm [:basal :syn-perm]) action-synapse)
        out (tm/replay-trajectory
             tm {:steps [{:active-columns [0] :action-sdr [0]}
                         {:active-columns [1] :action-sdr [1]}]})
        p1 (aget ^doubles (get-in out [:basal :syn-perm]) action-synapse)]
    (is (<= 0 action-synapse))
    (is (< (Math/abs (- 0.035 (- p1 p0))) 1.0e-6))))

(deftest replay-apical-context-improves-only-intended-motor-score
  (let [tm0 ((var-get (resolve 'holon.agent.inference-policy-test/motor-tm)))
        _ (doseq [side [:basal :apical]
                  :let [^doubles perms (get-in tm0 [side :syn-perm])]
                  i (range (alength perms))]
            (aset perms i 0.39))
        action-sdrs {0 [0] 1 [1]}
        before (tm/score-action-sdrs tm0 action-sdrs
                                     {:apical-input [0 1] :active-cells [0]})
        out (tm/replay-trajectory
             tm0 {:steps [{:active-columns [0] :action-sdr [0]
                           :macro-apical-bits [0 1]}
                          {:active-columns [1] :action-sdr [0]
                           :macro-apical-bits [0 1]}]})
        intended (tm/score-action-sdrs out action-sdrs
                                        {:apical-input [0 1] :active-cells [0]})
        other (tm/score-action-sdrs out action-sdrs
                                     {:apical-input [4 5] :active-cells [0]})]
    (is (zero? (double (get before 0))))
    (is (> (double (get intended 0)) (double (get other 0))))))

(deftest action-scores-weigh-correct-size-and-precision
  (let [state (assoc ((var-get (resolve 'holon.agent.inference-policy-test/motor-tm)))
                     :active-cells (long-array [0 1]))
        k (count (distinct (map #(quot % (long (get-in state [:params :cells-per-column])))
                                [0 1])))
        predictions {0 [0], 1 [0 1 2 3], 2 [0 1 2 3 90 91 92 93], 3 [], 4 [90]}
        score-with (fn [goal]
                     (let [queue (atom (map predictions (range 5)))]
                       (with-redefs [tm/basal-predicted-for-action
                                     (fn [_ _ _]
                                       (let [p (first @queue)]
                                         (swap! queue rest)
                                         (long-array p)))
                                     tm/apical-goal-cells (fn [& _] (long-array goal))]
                         (tm/score-action-sdrs state (vec (repeat 5 [0]))))))
        [one full broad none wrong :as scores] (score-with [0 1 2 3])]
    (is (= (/ 1.0 (+ 1 k)) one))
    (is (= (/ 4.0 (+ 4 k)) full))
    (is (< one full) "one hit cannot tie a larger correct match")
    (is (< broad full) "wrong extra predictions cost")
    (is (= 0.0 none wrong))
    (is (= scores (score-with (range 80)))
        "a goal set grown by other states changes nothing")
    (is (every? zero? (score-with [])))))

(deftest replay-options-preserve-ordinary-activation-defaults
  (let [params {:column-count 2 :cells-per-column 1
                :min-threshold 1 :activation-threshold 1
                :reduced-basal-threshold 1 :sample-size 1
                :initial-permanence 0.5 :connected-permanence 0.4
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.0
                :apical-input-size 2 :action-input-size 2 :seed 42}
        tm0 (tm/sequence-memory params)
        [basal _] (conn/create-and-grow-segments
                   (:basal tm0) (:rng tm0) [0] [0] 1 0.5)
        tm (assoc tm0 :basal basal)
        tm-b0 (tm/sequence-memory params)
        [basal-b _] (conn/create-and-grow-segments
                     (:basal tm-b0) (:rng tm-b0) [0] [0] 1 0.5)
        tm-b (assoc tm-b0 :basal basal-b)
        ordinary (tm/activate-step tm {:active-columns [0] :action-sdr [0]})
        with-nil (tm/activate-step tm-b {:active-columns [0] :action-sdr [0]
                                        :perm-scale nil :grow? nil
                                        :create-new-segments? nil})
        state-map (fn [state]
                    (into {}
                          (for [k [:active-cells :winner-cells :predicted-cells
                                   :active-basal-segments]]
                            [k (vec (get state k))])))]
    (is (= (state-map ordinary) (state-map with-nil))))

)

(deftest a-frozen-memory-still-names-the-closest-known-context
  (let [params {:column-count 64 :cells-per-column 4 :min-threshold 5
                :activation-threshold 8 :reduced-basal-threshold 8 :sample-size 10
                :initial-permanence 0.7 :connected-permanence 0.5 :seed 3}
        a (vec (range 0 10)) b (vec (range 20 30)) x (vec (range 40 50))
        play (fn [m learn? & inputs]
               (reduce #(tm/compute %1 %2 (long-array 0) nil learn?) (tm/reset m) inputs))
        trained (reduce (fn [m _] (-> m (play true a x) (play true b x)))
                        (tm/sequence-memory params) (range 6))
        ;; activate only: predicting the next input would replace the matches
        see (fn [before input]
              (tm/activate-step (play trained false before)
                                {:active-columns input :learn? false}))
        after (fn [before input] (vec (tm/context-cells (see before input))))
        after-a (after a x) after-b (after b x)]
    (is (= 10 (count after-a) (count after-b)))
    (is (empty? (filter (set after-a) after-b)) "the same input in two contexts")
    (testing "too different to predict, close enough to recognize"
      (let [worn (vec (concat (range 0 6) (range 56 60)))
            seen (see worn x)]
        (is (empty? (vec (tm/get-predicted-active-cells seen))))
        (is (= after-a (vec (tm/context-cells seen))))))
    (is (empty? (after (vec (range 50 60)) x)) "an unknown context names nothing")))

(deftest a-pair-memory-learns-in-proportion-to-the-weight
  (let [params {:column-count 8 :cells-per-column 2 :basal-input-size 8 :action-input-size 2 :sample-size 4
                :min-threshold 3 :activation-threshold 3 :reduced-basal-threshold 3
                :connected-permanence 0.5 :initial-permanence 0.75 :permanence-increment 0.5
                :permanence-decrement 0.25 :basal-predicted-segment-decrement 0.125 :seed 3}
        came (fn [m columns place more]
               (tm/compute-pair-action m (merge {:active-columns columns :basal-input place :action-sdr [0] :learn? true} more)))
        ;; what each synapse of the one segment of a column has, by its input
        permanences (fn [m column]
                      (let [{:keys [seg-cell seg-head seg-count syn-pre syn-perm syn-next]} (:basal m)
                            segment (first (filter #(= column (quot (long (aget ^longs seg-cell %)) 2)) (range seg-count)))]
                        (loop [e (aget ^longs seg-head segment) so-far {}]
                          (if (neg? e) so-far (recur (aget ^longs syn-next e) (assoc so-far (aget ^longs syn-pre e) (aget ^doubles syn-perm e)))))))
        same (fn [inputs permanence] (zipmap inputs (repeat permanence)))
        once (fn [weight] (came (tm/pair-memory params) [5] [0 1 2 3] {:weight weight}))]
    (is (= (same [0 1 2 3 8] 0.375) (permanences (once 0.5) 5)) "where a permanence begins")
    (is (= (same [0 1 2 3 8] 0.5) (permanences (came (once 0.5) [5] [0 1 2 3] {:weight 0.25}) 5)) "how much it gains")
    (is (= (assoc (same [0 1 2 8] 0.5) 3 0.3125) (permanences (came (once 0.5) [5] [0 1 2] {:weight 0.25}) 5)) "how much one loses that was not on")
    (is (= (same [0 1 2 3 8] 0.34375) (permanences (came (once 0.5) [6] [0 1 2 3] {:weight 0.25}) 5)) "and how much all lose that foretold something else")
    (testing "without a weight it learns as much as with all of it"
      (let [twice (fn [more] (-> (tm/pair-memory params) (came [5] [0 1 2 3] more) (came [6] [0 1 2 3] more)))]
        (is (= (model-state-digest (twice {})) (model-state-digest (twice {:weight 1.0}))))))
    (is (= (:params (tm/pair-memory params)) (:params (once 0.5))) "the next step goes by its own weight")
    (doseq [weight [0.0 -0.5 1.5 ##NaN nil]]
      (is (thrown-with-msg? Exception #"weight" (once weight)) (str "a weight can not be " weight)))))
