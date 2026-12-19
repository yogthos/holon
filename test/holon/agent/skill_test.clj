(ns holon.agent.skill-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.policy :as policy]
            [holon.agent.skill :as s]
            [holon.agent.skill-priorities :as goals]
            [holon.agent.skill-report :as report]))

(deftest complete-windows-only
  (let [m (s/make-skill 2 2 {})]
    (s/observe! m [1] 0 1)
    (s/end-episode! m)
    (doseq [move [1 0]]
      (s/observe! m (long-array [0 0 1]) move 0)
      (dotimes [_ 6] (s/observe! m [] 0 0))
      (is (nil? (s/recommend m [1])))
      (s/observe! m [] 0 move)
      (s/end-episode! m))
    (is (= [1 1 1 1] (vec (:counts m))))
    (is (= 1 (s/recommend m [0 1])))
    (is (= [0.5 0.5] (s/probabilities m [] 0.0)))
    (is (= [0.1 0.9] (s/probabilities m [0] 0.2)))))

(deftest signed-timing-and-episode-boundary
  (let [m (s/make-skill 1 2 {:mode :lags :horizon 4 :minimum 2})]
    (is (= 0 (:delay (s/calibrate m))))
    (dotimes [_ 2]
      (doseq [a [0 1]]
        (s/observe! m [0] a 0.0)
        (dotimes [_ 2] (s/observe! m [] 0 0))
        (s/observe! m [] 0 (if (zero? a) -1.0 1.0))
        (s/end-episode! m)))
    (let [fixed (s/calibrate m)]
      (is (= 3 (:delay fixed)))
      (is (= [0.0 0.0] (:scores (s/predict (assoc m :delay 0) [0]))))
      (is (= [-1.0 1.0] (:scores (s/predict fixed [0]))))
      (is (= 1 (s/recommend fixed [0])))
      (is (empty? @(:pending m)))
      (is (= (vec (repeat 8 2)) (vec (:counts fixed)))))))

(deftest immediate-and-forgetting
  (let [m (s/make-skill 1 2 {:mode :lags :memory 1 :horizon 2})]
    (doseq [a [0 1]]
      (s/observe! m [0] a a)
      (s/end-episode! m))
    (let [fixed (s/calibrate m)]
      (is (= 0 (:delay fixed)))
      (is (= 1 (s/recommend fixed [0])))
      (s/observe! fixed [0] 1 -1)
      (is (= 0 (s/recommend fixed [0]))))))

(deftest changing-priorities
  (is (= [0 1 0] (goals/swap-goal 321)))
  (let [a (s/make-skill 1 2 {:horizon 1})
        b (s/make-skill 1 2 {:horizon 1})]
    (doseq [i [0 1]]
      (s/observe! a [0] i i)
      (s/observe! b [0] i (- 1 i)))
    (is (= [0.5 0.5] (s/arbitrate [[a 1] [b 1]] [0] 0)))
    (is (= [1.0 0.0] (s/arbitrate [[a 0] [b 1]] [0] 0)))
    (is (= [0.0 1.0] (s/arbitrate [[a 1] [b 0]] [0] 0)))))

(deftest invalid-inputs
  (let [m (s/make-skill 1 2 {})]
    (doseq [f [#(s/make-skill 1 2 {:horizon 0})
               #(s/make-skill 1 2 {:prior ##Inf})
               #(s/probabilities m [] ##NaN)
               #(s/observe! m [1] 0 0)
               #(s/observe! m [] 2 0)
               #(s/observe! m [] 0 ##NaN)
               #(s/calibrate m)
               #(s/probabilities m [0] 1.1)
               #(s/arbitrate [] [0] 0)
               #(s/arbitrate [[m -1]] [0] 0)]]
      (is (thrown? Exception (f))))
    (is (empty? @(:pending m)))))

(deftest comparison-is-scoped
  (let [original policy/act!
        row (report/run-skill :calibrated 321 :t2 320)]
    (is (= 3 (:delay row)))
    (is (identical? original policy/act!))))
