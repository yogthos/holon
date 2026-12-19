(ns holon.agent.adaptive-decay-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.adaptive-decay :as a]
            [holon.agent.policy :as policy]))

(def usual {:loss 0.0 :scale 1.0 :negative 0})
(def bad {:loss 1.0 :scale 1.0 :negative 50})

(defn decisions [blocks stride]
  (loop [xs blocks state {} result []]
    (if (empty? xs)
      result
      (let [[next alarm? cut?] (a/advance state (first xs) stride)]
        (recur (rest xs) next (conj result [alarm? cut?]))))))

(deftest sustained-change-required
  (doseq [blocks [(repeat 20 bad)
                  (concat (repeat 4 usual) [bad usual bad])
                  (concat (repeat 4 usual) (repeat 2 (assoc bad :negative 4)))
                  (concat (repeat 4 usual) (repeat 2 (assoc bad :loss 0.25)))]]
    (is (every? #(= [false false] %) (decisions blocks 1))))
  (let [prefix (repeat 4 usual)
        run (decisions (concat prefix [bad bad bad bad usual bad]) 2)]
    (is (= [[false false] [true true] [false false] [false true]
            [false false] [false false]] (drop 4 run))))
  (doseq [stride [1 2]]
    (let [run (decisions (concat (repeat 4 usual) (repeat 50 bad)) stride)]
      (is (= 1 (count (filter first run))))
      (is (= 8 (count (filter second run)))))))

(deftest feedback-clock-and-independent-policies
  (let [alarms (atom []) cuts (atom [])
        observe (a/detector :adaptive alarms cuts)
        pol (policy/make-policy [2 3] 1)
        weights (mapv :weights (:groups pol))]
    (doseq [^doubles w weights] (aset w 0 10.0))
    (dotimes [i 299] (observe (assoc pol :step (* 4 (inc i))) (if (< i 200) 1.0 -1.0)))
    (is (empty? @cuts))
    (observe (assoc pol :step 1200) -1.0)
    (is (= [1200] @alarms))
    (is (= [10] @cuts))
    (is (= [9.0 9.0] (mapv #(aget ^doubles % 0) weights)))
    ;; A new policy starts with a smaller step even in the same gate report.
    (dotimes [i 150] (observe (assoc pol :step (inc i)) -1.0))
    (is (= [10] @cuts))))

(deftest scoped-hook-on-live-updates
  (let [original policy/update-with-stats!
        run #(a/run-trial % 101 :t4 400)
        fixed (run :none)
        active (run :adaptive)]
    (is (= (:before fixed) (:before active)))
    (is (= 500 (first (:alarms active))))
    (is (pos? (:cuts active)))
    (is (identical? original policy/update-with-stats!))
    (is (= fixed (run :none)))))

(deftest strict-threshold-and-initial-cut
  (doseq [[loss expected] [[0.35 []] [0.5 [10 10]] [1.0 [50 10]]]]
    (let [cuts (atom [])
          observe (a/detector :strict (atom []) cuts)
          p (policy/make-policy [2] 1)]
      (dotimes [i 350]
        (observe (assoc p :step (inc i)) (if (< i 200) 1.0 (- loss))))
      (is (= expected @cuts)))))
