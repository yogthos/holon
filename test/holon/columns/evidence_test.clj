(ns holon.columns.evidence-test
  (:require [clojure.test :refer [deftest is]]
            [holon.columns.evidence :as evidence]
            [holon.rng :as rng]))

(defn- after [e outcomes] (reduce evidence/observe e outcomes))

(deftest every-try-adds-to-what-is-known
  (let [held (after evidence/nothing (repeat 10 1.0)) failed (after evidence/nothing (repeat 10 0.0))
        grows (fn [x] (map evidence/experience (reductions evidence/observe evidence/nothing (repeat 30 x))))]
    (is (< 0.85 (evidence/likely held)))
    (is (> 0.15 (evidence/likely failed)))
    (is (< 1.0e-9 (evidence/experience failed)))
    (is (< (abs (- (evidence/experience held) (evidence/experience failed))) 1.0e-9) "a failure teaches as much as a success")
    (is (apply < (grows 1.0)))
    (is (apply < (grows 0.0)))))

(deftest what-is-unreliable-is-known-to-be
  (doseq [rate [0.1 0.3 0.5 0.7 0.9]]
    (let [r (rng/make-rng (long (* 100 rate)))
          es (reductions evidence/observe evidence/nothing (repeatedly 400 #(if (< (rng/next-double! r) rate) 1.0 0.0)))
          off (map #(abs (- (evidence/likely %) rate)) (drop 100 es))]
      (println "  rate" rate "off by, mean" (/ (reduce + off) (count off)) "most" (reduce max off) "experience" (evidence/experience (last es)))
      (is (< (/ (reduce + off) (count off)) 0.1)))))

(deftest a-change-is-noticed-and-learned
  (doseq [n [5 20 100 1000]]
    (let [before (after evidence/nothing (repeat n 1.0))
          tries (count (take-while #(<= 0.5 (evidence/likely %)) (reductions evidence/observe before (repeat 0.0))))
          changed (after before (repeat 5 0.0))]
      (println "  after holding" n "times, tries until it is expected to fail:" tries "one failure leaves" (evidence/likely (evidence/observe before 0.0)))
      (is (<= tries 4) "however long it held")
      (is (< 0.5 (evidence/likely (evidence/observe before 0.0))) "one failure is not a change")
      (is (or (< n 10) (< (evidence/experience changed) (evidence/experience before))) "the new state of things is less well known"))))

(deftest what-is-uncertain-counts-less
  (is (< 0.5 (evidence/likely (evidence/observe evidence/nothing 0.8)) (evidence/likely (evidence/observe evidence/nothing 1.0))))
  (is (= 0.5 (evidence/likely (evidence/observe evidence/nothing 0.5)))))
