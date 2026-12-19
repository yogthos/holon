(ns holon.agent.skill-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.skill :as s]
            [holon.rng :as rng]))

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

(deftest changing-outcome-priorities-without-retraining
  (let [health (s/make-skill 1 2 {:horizon 1})
        ammo (s/make-skill 1 2 {:horizon 1})]
    (doseq [i [0 1]]
      ;; health action 0 wins; ammo action 1 wins
      (s/observe! health [0] i (- 1 i))
      (s/observe! ammo [0] i i))
    (is (= [0.5 0.5] (s/arbitrate [[health 1] [ammo 1]] [0] 0)))
    (is (= [1.0 0.0] (s/arbitrate [[health 10.0] [ammo 0.1]] [0] 0)))
    (is (= [0.0 1.0] (s/arbitrate [[health 0.1] [ammo 10.0]] [0] 0)))
    (is (= [1.0 0.0] (s/arbitrate [[health 10.0] [ammo 0.1]] [0] 0)))))

(deftest unseen-and-flat-fallbacks-and-sampling
  (let [m (s/make-skill 2 3 {:mode :lags :horizon 1})]
    (is (nil? (s/predict m [0])))
    (is (nil? (s/recommend m [1])))
    (is (every? #(< (Math/abs (- (/ 1.0 3.0) (double %))) 1e-12)
                (s/probabilities m [] 0.5)))
    (let [r1 (rng/make-rng 42)
          r2 (rng/make-rng 42)]
      (is (= (repeatedly 10 #(s/sample [0.2 0.3 0.5] r1))
             (repeatedly 10 #(s/sample [0.2 0.3 0.5] r2)))))))

(deftest snapshot-restore-edn-roundtrip
  (let [m (s/make-skill 2 2 {:mode :lags :horizon 4 :memory 4 :prior 1.5 :minimum 2})]
    (dotimes [_ 3]
      (s/observe! m [0] 0 0.0)
      (s/observe! m [0] 1 0.0)
      (s/observe! m [] 0 0.0)
      (s/observe! m [] 0 1.0))
    (let [fixed (s/calibrate m)
          snap (s/snapshot fixed)
          roundtrip (edn/read-string (pr-str snap))
          restored (s/restore roundtrip)]
      (is (= snap (s/snapshot restored)))
      (is (= :short-term-skill (:kind snap)))
      (is (= s/schema-version (:schema-version snap)))
      (is (= (:delay fixed) (:delay restored)))
      (is (not (identical? (:counts fixed) (:counts restored))))
      (is (not (identical? (:means fixed) (:means restored))))
      (let [live (s/observe! (s/restore roundtrip) [0] 1 -1.0)
            orig (s/observe! fixed [0] 1 -1.0)]
        (is (= (s/snapshot live) (s/snapshot orig))))
      ;; snapshot isolation: mutating the original after snapshot does not edit it
      (s/observe! fixed [0] 0 99.0)
      (is (= snap (s/snapshot restored))))))

(deftest invalid-inputs
  (let [m (s/make-skill 1 2 {})]
    (doseq [f [#(s/make-skill 1 2 {:horizon 0})
               #(s/make-skill 1 2 {:prior ##Inf})
               #(s/make-skill 1 2 {:delay 2})
               #(s/probabilities m [] ##NaN)
               #(s/observe! m [1] 0 0)
               #(s/observe! m [] 2 0)
               #(s/observe! m [] 0 ##NaN)
               #(s/calibrate m)
               #(s/probabilities m [0] 1.1)
               #(s/arbitrate [] [0] 0)
               #(s/arbitrate [[m -1]] [0] 0)
               #(s/restore {:schema-version 99})
               #(s/restore (assoc (s/snapshot m) :counts [1]))
               #(s/restore (assoc (s/snapshot m) :means [##NaN 0.0]))]]
      (is (thrown? Exception (f))))
    (is (empty? @(:pending m)))))
