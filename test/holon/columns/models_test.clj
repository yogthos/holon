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

(deftest another-thing-is-noticed-without-being-told
  ;; the action before seems to have led there. Nothing says it is another thing
  (doseq [[which seed steps] [["distinct" 4 60] ["similar" 9 100]]]
    (testing which
      (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (merge (objects/cases which) (objects/cases "untold")) :epochs 2 :seed seed :steps steps))]
        (println " " which "untold" epochs ((:outline (objects/engines "models")) state))
        (is (<= 80 (first (peek epochs))) "things are known again")
        (is (= (count (:log state)) (reduce + (map (comp count :path) (concat (:past state) (:ended (first (:hypotheses state))) [(first (:hypotheses state))]))))
            "each step belongs to one visit")))))

(deftest actions-that-tell-most-need-fewer-steps
  (let [{:keys [random telling] :as asked} (objects/asking (assoc (objects/cases "similar") :seed 4 :tries 40))]
    (println " " "asking" asked)
    (is (< (:steps telling) (* 0.8 (:steps random))))
    (is (<= (max 90 (- (:right random) 3)) (:right telling)) "and it is not sure of the wrong thing instead")))

(deftest moves-that-go-another-way-are-made-up-for
  (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (objects/cases "slips") :epochs 2 :seed 4 :steps 100))]
    (println " " "slips" epochs ((:outline (objects/engines "models")) state))
    (is (<= 80 (first (peek epochs))) "things are known again")))

(deftest few-hypotheses-are-open-once-it-is-clear
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (objects/cases "distinct") :epochs 2 :seed 4 :steps 60))]
    (is (> 20 (count (:hypotheses state))))))

(deftest what-no-visit-connects-is-not-one-thing
  ;; the first swap is not noticed at first, and three things were on one map
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (objects/cases "untold") :epochs 3 :seed 5 :steps 60))]
    (is (= [9 9 9 9 9] (vec (:places ((:outline (objects/engines "models")) state)))))
    (doseq [[id model] (:models state) :when (some #(= id (:id %)) (:past state))]
      (is (= (:visits model) (count (filter #(= id (:id %)) (:past state)))) "each visit is counted once"))))

(deftest what-follows-what-is-learned
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (objects/cases "ordered") :epochs 4 :seed 5 :steps 60))
        likely ((ns-resolve 'holon.columns.models 'following) state) odds (sort > (map likely (keys (:models state))))]
    (println " " "odds of what comes next" odds)
    (is (< 0.75 (first odds)))))

(deftest the-grid-is-found-though-most-places-look-the-same
  ;; 3 looks for 9 places. No grid was found here at first
  (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (objects/cases "alike") :epochs 3 :seed 5 :steps 100))]
    (println " " "alike" epochs)
    (is (= [9 9 9 9 9] (vec (:places ((:outline (objects/engines "models")) state)))))
    (is (<= 80 (first (peek epochs))))))

(deftest a-place-keeps-its-look
  ;; two things that look alike were one, with places that showed now this, now that
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (merge (objects/cases "turned") (objects/cases "similar")) :epochs 2 :seed 4 :steps 100))]
    (is (= 5 (count (:models state))))
    (is (every? #(= 1 (count %)) (mapcat (comp vals :places) (vals (:models state)))))))
