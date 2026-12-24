(ns holon.columns.models-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.objects :as objects]))

(deftest things-met-one-after-the-other-are-kept-apart
  (doseq [[which least] [["distinct" 80] ["turned" 80]]]
    (testing which
      (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (objects/cases which) :things 5 :pool 30 :noise 0 :epochs 4 :seed 2 :steps 30))
            {:keys [things turns]} ((:outline (objects/engines "models")) state)]
        (println " " which epochs things)
        (is (= 5 things) "one model for each thing, without being told how many there are")
        (is (= 8 turns) "every way to turn or mirror a square, found from the actions")
        (is (<= least (peek (peek epochs))) "most looks are foretold")))))

(deftest places-that-look-alike-are-not-laid-on-top-of-each-other
  ;; 6 looks for 9 places. Two maps still being drawn differ, also if the agent
  ;; is at the same place on both
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (objects/cases "similar") :epochs 2 :seed 4 :steps 100))
        {:keys [places]} ((:outline (objects/engines "models")) state)]
    (is (= [9 9 9 9 9] (vec places)))))
