(ns holon.columns.chances-test
  "Which reading is kept, and which grid, is decided by how likely all was that
  came. So of all looks that may come next, and one never met, one comes: together
  they are as likely as that, and never more. Else what counts something twice
  would win by it."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.algebra-test :as algebra-test]
            [holon.columns.frames :as models]
            [holon.columns.links-test :as links-test]
            [holon.columns.relations :as relations]
            [holon.rng :as rng]))

(defn- numbered "The walk with a number for each look." [walk] (let [looks (zipmap (distinct (map second walk)) (range))] (mapv (fn [[signal look]] [signal (looks look)]) walk)))

(defn- in-rooms
  "What a random walk in a world of rooms is, [[signal look] ..], and how the
  signals move there."
  [world seed steps]
  (let [{:keys [state names]} (@#'links-test/wander world seed steps {:nothing [] :observe (fn [walk signal look] (conj walk [signal look])) :expected (constantly nil)})]
    [(numbered state) (relations/grid (vals names) [[(names :a) (names :b)] [(names :c) (names :d)] [(names :e)]])]))

(defn- in-algebra
  "The same if the signals are rules and the looks are statements."
  [{:keys [from step rules]} undone seed steps]
  (let [r (rng/make-rng seed)] [(numbered (reductions (fn [[_ at] rule] [rule (step at rule)]) [nil from] (repeatedly steps #(rules (rng/next-int! r (count rules)))))) (relations/grid rules undone)]))

(def ^:private walks
  {"stairs" (in-rooms (partial @#'links-test/inside :stairs) 16 24) "doors" (in-rooms @#'links-test/doors 5 24)
   "powers" (in-algebra @#'algebra-test/powers [[:times-x :over-x] [:times-y :over-y]] 1 24) "rewriting" (in-algebra @#'algebra-test/rewriting [[:expand :collect]] 2 24)})

(def ^:private step @#'models/step)

(defn- before
  "What is known before the walk, had the signals moved like this from the start."
  [walk moves]
  (let [looks (distinct (map second walk))] (@#'models/lived (assoc models/nothing :looks {:looks (zipmap looks (map vector looks))}) moves true)))

(defn- on [state [signal look]] (step state signal look))

(defn- chances
  "How likely all looks are together at each step of the walk."
  [walk moves]
  (map (fn [state [signal _]] (reduce + (for [look (conj (keys (get-in state [:looks :looks])) :unmet)] (Math/exp (- (:surprise state) (:surprise (step state signal look)))))))
       (reductions on (before walk moves) walk) walk))

(deftest what-is-learned-of-a-signal-is-no-gain-for-what-it-did-before
  ;; more is known of a signal each time it comes, so what it did before is less
  ;; surprising by now. That says nothing of the look that comes
  (doseq [[what [walk]] walks]
    (testing what
      (is (every? #(< % 1.000001) (chances walk {}))))))

(deftest one-of-all-looks-comes
  (doseq [[what [walk moves]] walks [how moves] [["by links alone" {}] ["each signal its own way" (relations/grid (distinct (keep first walk)) [])] ["as they do" moves]]
          :let [[start & more] (chances walk moves)]]
    (testing (str what ", " how)
      (is (< (abs (- 1.0 start)) 1e-9) "it may find itself anywhere")
      (is (every? #(< % 1.000001) more) "nothing counts twice")
      (is (every? #(< (if (empty? moves) 0.999999 0.8) %) more) "and only what is too unlikely to be kept is left out"))))
