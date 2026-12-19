(ns holon.agent.decay-report-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.decay-report :as report]
            [holon.agent.policy :as policy]
            [holon.agent.toys :as toys]
            [holon.bench.arbiter-a1 :as priorities]
            [holon.rng :as rng]))

(deftest decay-only-after-warmup-and-restores-policy-functions
  (let [original policy/update-with-stats!
        p (policy/make-policy [3 2] 1)
        w (mapv :weights (:groups p))
        _ (doseq [^doubles a w] (aset a 0 10.0))
        apply-update #(policy/update! (assoc p :step %) 0.0)
        run (fn []
              (apply-update 100)
              (apply-update 199)
              (is (= [10.0 10.0] (mapv #(aget ^doubles % 0) w)))
              (apply-update 200)
              {})]
    (is (= 1 (:blocks (report/measured 10 100 run))))
    (is (= [9.0 9.0] (mapv #(aget ^doubles % 0) w)))
    (is (identical? original policy/update-with-stats!))
    (apply-update 300)
    (is (= [9.0 9.0] (mapv #(aget ^doubles % 0) w)))))

(deftest no-decay-preserves-delayed-feedback
  (let [run #(toys/t1-probs (toys/t1-train {:steps 400 :seed 103}))
        control (run)
        observed (report/measured 0 100 run)]
    (is (= 3 (:blocks observed)))
    (is (= control (dissoc observed :blocks)))
    (is (= 0.5 (report/fraction (long-array [-1 1 -1 0 -1]) 0 5)))))

(deftest priority-evaluation-preserves-training-state
  (let [p (policy/make-policy [3] 90)
        state (report/priority-block p 1 priorities/p1 (rng/make-rng 3) (rng/make-rng 1))
        trained (:policy state)
        weights #(vec (get-in trained [:groups 0 :weights]))
        before (weights)
        probe (report/priority-block trained 2 priorities/p2 (rng/make-rng 4) nil)]
    (is (= 100 (:step trained)))
    (is (= trained (:policy probe)))
    (is (= before (weights)))
    (is (some #(not (zero? %)) before))))
