(ns holon.columns.models-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.objects :as objects]))

(deftest things-met-one-after-the-other-are-kept-apart
  (doseq [[which least most] [["distinct" 65 5] ["turned" 65 6]]]
    (testing which
      (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (objects/cases which) :things 5 :pool 30 :noise 0 :epochs 4 :seed 2 :steps 30))
            {:keys [things turns]} ((:outline (objects/engines "models")) state)]
        (println " " which epochs things)
        ;; two models of one thing are not joined yet, which shows with turned ones
        (is (<= 5 things most) "one model for each thing, without being told how many there are")
        (is (= 8 turns) "every way to turn or mirror a square, found from the actions")
        (is (<= least (peek (peek epochs))) "most looks are foretold")))))
