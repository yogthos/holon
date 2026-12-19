(ns doom.histories-test
  (:require [clojure.test :refer [deftest is]]
            [doom.histories :as h]))

(deftest feature-indices-are-disjoint
  (let [probs [(double-array [0.0 0.0 1.0]) (double-array [0.5 0.5])]
        bits (h/features (long-array [0 626]) probs 6 159 627)]
    (is (= [0 626 627 634 642 645 650 659 662 667] bits))
    (is (= 669 (last (h/features [] [[0 1 0] [0 1]] 0 0 627))))))

(deftest change-only-for-a-strict-advantage
  (let [model {:weights [[1 2 3] [1 4 2]] :threshold 1}]
    (is (= [2.0 6.0 5.0] (h/predict (:weights model) [0 1])))
    (is (= 1 (h/preference model [0 1] 0)))
    (is (nil? (h/preference model [0 1] 1)))
    (is (nil? (h/preference model [0 1] 2)))))

(deftest replay-checks-through-the-observation-at-the-fork
  (let [original {:layout [[0 0]] :trace [{:action 1} {:bits [2] :action 3}]}
        replay (-> original (assoc-in [:trace 1 :action] 0) (assoc :change {:at 1}))]
    (is (nil? (h/verify original replay 1)))
    (doseq [bad [(assoc replay :layout [[1 0]])
                 (assoc-in replay [:trace 0 :action] 0)
                 (assoc-in replay [:trace 1 :bits] [3])
                 (assoc-in replay [:change :at] 0)]]
      (is (thrown? Exception (h/verify original bad 1))))))
