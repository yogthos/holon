(ns holon.columns.voting-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.objects :as objects]
            [holon.columns.models :as models]
            [holon.columns.voting :as voting]))

(deftest columns-together-need-fewer-steps
  (let [voted (objects/voting (assoc (objects/cases "similar") :seed 4 :tries 40 :most 2)) {one 1 two 2} voted]
    (println " " "voting" voted)
    (is (< (:steps two) (* 0.7 (:steps one))))
    (is (<= (max 90 (- (:right one) 5)) (:right two)) "and they do not agree on the wrong thing")))

(deftest what-is-not-known-yet-does-not-vote
  (let [one (voting/observe (voting/columns 1) nil [[1 2 3]]) two (voting/observe (voting/columns 2) nil [[1 2 3] [4 5 6]])]
    (is (nil? (voting/recognized two 0)) "nothing is known yet")
    (is (= (first (:columns one)) (voting/agreed one 0)) "one column has none to listen to")
    (testing "a vote does not change what a column found out by itself"
      (is (= (models/observe models/nothing nil [1 2 3]) (first (:columns two)))))))
