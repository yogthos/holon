(ns holon.columns.relations-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.relations :as relations]
            [holon.rng :as rng]))

(defn- walk
  "[names actions] of a random walk. `moves` {action step}, on `cells`."
  [moves cells looks steps seed]
  (let [r (rng/make-rng seed) actions (vec (sort (keys moves))) cells (vec (sort cells)) shown (zipmap cells (map #(if (< % looks) % (rng/next-int! r looks)) (range))) there? (set cells)]
    (loop [i 0 at (cells 0) names [(shown (cells 0))] acts [nil]]
      (if (= i steps)
        [names acts]
        (let [a (actions (rng/next-int! r (count actions))) to (mapv + at (moves a)) to (if (there? to) to at)]
          (recur (inc i) to (conj names (shown to)) (conj acts a)))))))

(defn- alike?
  "Whether two grids say the same: the same sums of actions lead back."
  [a b actions]
  (let [back? (fn [grid word] (every? #(< (Math/abs (double %)) 1.0e-6) (reduce #(mapv + %1 %2) (repeat (count (val (first grid))) 0.0) (keep grid word))))
        words (concat (for [x actions y actions] [x y]) (for [x actions y actions z actions] [x y z]))]
    (and (= (set (keys a)) (set (keys b))) (every? #(= (back? a %) (back? b %)) words))))

(deftest each-relation-takes-a-dimension-away
  (is (= {1 [1.0 0.0] 2 [0.0 1.0]} (relations/grid [1 2] [])))
  (is (= {1 [1.0] 2 [-1.0]} (relations/grid [1 2] [[1 2]])))
  (is (= {1 [1.0]} (relations/grid [1 2] [[2]])) "an action that leads nowhere is not on the grid"))

(defn- shown
  "The grid by those relations alone that explain more than it takes to name them."
  [ranked actions]
  (relations/grid actions (reduce (fn [held [word gain]]
                                    (let [with (conj held word)]
                                      (if (or (<= gain 0.0) (< (count (relations/grid actions with)) (count (relations/grid actions held)))) held with)))
                                  [] ranked)))

(deftest the-grid-shows-in-what-leads-back
  (doseq [[what moves cells]
          [["a line" {1 [1] 2 [-1]} (for [x (range 6)] [x])]
           ["a plane" {1 [1 0] 2 [0 1] 3 [-1 0] 4 [0 -1]} (for [x (range 4) y (range 4)] [x y])]
           ["hexagons" {1 [1 0] 2 [0 1] 3 [-1 1] 4 [-1 0] 5 [0 -1] 6 [1 -1]} (for [x (range 5) y (range 5) :when (<= 2 (+ x y) 6)] [x y])]
           ["three dimensions" {1 [1 0 0] 2 [0 1 0] 3 [0 0 1] 4 [-1 0 0] 5 [0 -1 0] 6 [0 0 -1]} (for [x (range 3) y (range 3) z (range 3)] [x y z])]]
          seed [1 2 3]]
    (testing [what seed]
      (let [[names acts] (walk moves cells (count cells) 600 seed) grid (shown (relations/ranked names acts) (keys moves))]
        (is (alike? (into {} (remove #(every? zero? (val %)) moves)) grid (keys moves)) (str grid))))))

(deftest what-is-least-surprising-decides
  (let [ranked [[[1 2] -1.0] [[1 3] -2.0] [[2 4] -3.0]] truth (relations/grid [1 2 3 4] [[1 3] [2 4]])
        surprise (fn [grid] (cond (= grid truth) 0.0 (= grid (relations/grid [1 2 3 4] [[1 3]])) 50.0 (= grid (relations/grid [1 2 3 4] [])) 150.0 :else 100.0))]
    (is (= (relations/grid [1 2 3 4] [[1 2]]) (first (relations/search (take 1 ranked) [1 2 3 4] surprise))))
    (is (= truth (first (relations/search (rest ranked) [1 2 3 4] surprise))))
    (is (nil? (first (relations/search [] [1 2] surprise))))))

(deftest an-action-that-moves-nothing-is-not-on-the-grid
  (let [truth (relations/grid [1 2 3] [[1 2] [3]]) surprise (fn [grid] (if (= grid truth) 0.0 (* 50.0 (count grid))))]
    ;; a door that is opened and closed by the same action leads back when that is done twice
    (doseq [ranked [[[[3] 1.0] [[1 2] 0.5]] [[[1 2] 1.0] [[3] 0.5]] [[[1 2] 1.0] [[3 3] 0.5]]]]
      (is (= truth (first (relations/search ranked [1 2 3] surprise)))))))
