(ns holon.architecture-eow2-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.grounding :as gr]
            [holon.region.belief :as b]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- grounded-two-state-model []
  (let [reg0 (gr/make-state-registry {:max-active 64})
        [reg1 _] (gr/ensure-state reg0 :scope/a)
        [reg2 _] (gr/ensure-state reg1 :scope/b)
        model (gr/grounded-action-model reg2 {:actions 2 :outcomes 2})]
    [model reg2]))

(defn- learn-n [model reg state next-state action outcome n]
  (reduce (fn [[m r] _]
            (let [[m' r'] (gr/learn-grounded-transition
                          m r {:state state :next-state next-state
                               :action action :outcome outcome})]
              [m' r']))
          [model reg] (range n)))

(deftest grounded-transition-rows-concentrate-with-explicit-novelty
  (let [[m0 reg0] (grounded-two-state-model)
        [m1 _] (learn-n m0 reg0 :scope/a :scope/b 0 1 10)
        S (long (:states m1))
        p (b/transition-probs m1 0 0)
        active (set (:active-state-indices m1))
        active-mass (reduce + 0.0 (map #(nth p %) (sort active)))
        unseen-mass (reduce + 0.0 (for [i (range S) :when (not (contains? active i))]
                                    (nth p i)))]
    (is (= 64 S))
    (is (= [0 1] (:active-state-indices m0)))
    (is (= [0 1] (:active-state-indices m1)))
    (is (= 1.0 (:novelty-prior m1)))
    (is (approx= 1.0 (reduce + 0.0 p)))
    (is (> (nth p 1) 0.8)
        (str "deterministic transition mass should concentrate: " (nth p 1)))
    (is (< (nth p 0) 0.1))
    (is (> active-mass 0.9))
    (is (> unseen-mass 0.0) "unseen-state novelty allowance must remain explicit")
    (is (< unseen-mass 0.1))
    (let [row-sum (reduce + 0.0 (for [i (range S)]
                                  (double (get (:transition-counts m1) i 0.0))))]
      (is (approx= unseen-mass (/ (double (:novelty-prior m1))
                                  (+ (* 2.0 (double (:prior m1)))
                                     (double (:novelty-prior m1)) row-sum)))
          "unseen mass matches the one-slot novelty allowance"))
    (testing "allocating a third active state updates active indices"
      (let [[reg3 _] (gr/ensure-state reg0 :scope/c)
            [m2 _] (learn-n m1 reg3 :scope/c :scope/b 0 1 1)]
        (is (= [0 1 2] (:active-state-indices m2)))))))

(deftest multi-step-rollout-preserves-transition-belief
  (let [[m0 reg0] (grounded-two-state-model)
        [m1 reg1] (learn-n m0 reg0 :scope/a :scope/b 0 1 10)
        [m2 _] (learn-n m1 reg1 :scope/b :scope/b 0 1 10)
        S (long (:states m2))
        one-hot (vec (for [i (range S)] (if (zero? i) 1.0 0.0)))
        d1 (efe/step-efe m2 0 one-hot [0.0 0.0] {:horizon 2 :gamma 0.95})
        b1 (vec (:next-state-belief d1))
        d2 (efe/step-efe m2 0 b1 [0.0 0.0] {:horizon 2 :gamma 0.95})
        b2 (vec (:next-state-belief d2))
        roll (efe/rollout m2 {:state-belief one-hot :preferences [0.0 0.0]
                              :horizon 2 :gamma 0.95 :beam-width 2})]
    (is (> (nth b1 1) 0.75) (str "step-1 belief should stay sharp: " (nth b1 1)))
    (is (> (nth b2 1) 0.75) (str "step-2 belief should stay sharp: " (nth b2 1)))
    (is (> (reduce + 0.0 (take 2 b2)) 0.9))
    (is (approx= 1.0 (reduce + 0.0 b2)))
    (is (<= (long (:evaluated-steps roll)) 12))
    (is (map? (:scores roll)))))

(deftest prepare-model-cache-is-incremental-and-bounded
  (let [[m0 _] (grounded-two-state-model)
        prep0 (efe/prepare-model m0)
        prep0b (efe/prepare-model m0)
        m1 (b/action-model-update m0 0 0 1 1)
        prep1 (efe/prepare-model m1)
        fresh (with-meta m0 nil)]
    (is (identical? prep0 prep0b)
        "repeated prepare-model on the same model returns the cached object")
    (is (= (get-in prep1 [:transition-rows 0 0])
           (b/transition-row m1 0 0))
        "incremental cache reflects updated transition row")
    (is (= (get-in prep1 [:outcome-likelihoods 0 0])
           (vec (b/outcome-probs m1 0 0))))
    (is (identical? (get-in prep0 [:transition-rows 1])
                    (get-in prep1 [:transition-rows 1]))
        "unaffected action matrices are shared, not rebuilt")
    (is (identical? (get-in prep0 [:outcome-likelihoods 0 1])
                    (get-in prep1 [:outcome-likelihoods 0 1]))
        "unaffected state rows are shared")
    (is (not (identical? (get-in prep0 [:transition-rows 0 0])
                         (get-in prep1 [:transition-rows 0 0])))
        "visited transition row is refreshed")
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (let [time-it (fn [f n]
                      (let [t0 (System/nanoTime)]
                        (dotimes [_ (long n)] (f))
                        (/ (double (- (System/nanoTime) t0)) 1e6)))
            cached-ms (time-it #(efe/prepare-model m1) 30)
            fresh-ms (time-it #(efe/prepare-model fresh) 30)]
        (println (format "prepare-model cache: %.4f ms cached vs %.4f ms fresh"
                         cached-ms fresh-ms))
        (is (< cached-ms fresh-ms)
            (str "cached prepare-model should be faster: cached=" cached-ms
                 " fresh=" fresh-ms))
        (is (< cached-ms 20.0)
            (str "cached prepare-model latency guard failed: " cached-ms " ms"))))
    (testing "EDN/schema compatibility"
      (let [rt (edn/read-string (pr-str m1))]
        (is (= m1 rt))
        (is (= 1 (:schema-version rt)))
        (is (= [0 1] (:active-state-indices rt)))
        (is (= (get-in prep1 [:transition-rows 0 0])
               (get-in (efe/prepare-model rt) [:transition-rows 0 0])))))))

(deftest action-model-extra-field-validation
  (is (thrown? Exception
               (b/make-action-model {:actions 2 :states 4 :outcomes 2
                                     :active-state-indices [0 4]})))
  (is (thrown? Exception
               (b/make-action-model {:actions 2 :states 4 :outcomes 2
                                     :active-state-indices [0 0]})))
  (is (thrown? Exception
               (b/make-action-model {:actions 2 :states 4 :outcomes 2
                                     :active-state-indices [0.5]})))
  (is (thrown? Exception
               (b/make-action-model {:actions 2 :states 4 :outcomes 2
                                     :novelty-prior 0.0})))
  (is (thrown? Exception
               (b/make-action-model {:actions 2 :states 4 :outcomes 2
                                     :novelty-prior Double/NaN})))
  (let [m (b/make-action-model {:actions 2 :states 4 :outcomes 2
                                :active-state-indices [0 2]
                                :novelty-prior 0.5})]
    (is (= [0 2] (:active-state-indices m)))
    (is (= 0.5 (:novelty-prior m)))
    (is (approx= 1.0 (reduce + 0.0 (b/transition-probs m 0 0))))))
