(ns holon.agent.context-split-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.context-split :as cs]
            [holon.rng :as rng]))

(defn- cells [context] (vec (range (* 10 context) (+ 8 (* 10 context)))))

(defn- live
  "Observe `n` steps in 8 random contexts with 2 random actions. `good?` says
  whether an action is followed by food in a context."
  [seed n good?]
  (let [r (rng/make-rng seed)]
    (loop [st (cs/make-state) i 0]
      (if (= i n)
        st
        (let [c (rng/next-int! r 8) a (rng/next-int! r 2)]
          (recur (cs/observe st {:sensed :x :cells (cells c) :action a
                                 :result (if (good? r c a) :fed :hungry)})
                 (inc i)))))))

(defn- states [st] (mapv #(cs/resolve st :x (cells %)) (range 8)))

(deftest contexts-that-change-the-outcome-split-the-state
  (doseq [seed (range 10)]
    (let [ids (states (live seed 80 (fn [_ c a] (= a (mod c 2)))))]
      (is (= 2 (count (distinct ids))) "eight contexts, two cases")
      (is (apply = (take-nth 2 ids)))
      (is (every? #(= [:context :x] (pop %)) ids)))))

(deftest contexts-that-change-nothing-do-not-split
  (doseq [seed (range 10)
          good? [(fn [_ _ a] (= a 1))
                 (fn [r _ _] (zero? (rng/next-int! r 2)))
                 (fn [r _ _] (zero? (rng/next-int! r 10)))]]
    (is (= #{:x} (set (states (live seed 160 good?)))))))

(deftest what-the-memory-is-unsure-about-stays-unsure
  (let [st (live 1 80 (fn [_ c a] (= a (mod c 2))))
        union (fn [& cs] (vec (mapcat cells cs)))]
    (is (= (cs/resolve st :x (cells 0)) (cs/resolve st :x (union 0 2 4)))
        "several possible contexts of one case name that case")
    (is (= :x (cs/resolve st :x (union 0 1))) "contexts of both cases do not")
    (is (= :x (cs/resolve st :x (cells 50))) "nor does a context never seen")
    (is (= :x (cs/resolve st :x [])))
    (is (= :y (cs/resolve st :y (cells 0))))))

;; Eight cells per context. The contexts of one case are the even ones.
(deftest a-clear-part-of-a-context-is-enough
  (let [st (live 1 80 (fn [_ c a] (= a (mod c 2))))
        part (fn [n c] (take n (cells c)))
        other (range 1000 1004)]
    (is (= (cs/resolve st :x (cells 0)) (cs/resolve st :x (concat (part 5 0) other))))
    (is (= :x (cs/resolve st :x (concat (part 3 0) other))) "too little to go by")
    (is (= :x (cs/resolve st :x (concat (part 5 0) (part 4 1)))) "a mix of both cases")
    (is (= (cs/resolve st :x (cells 0)) (cs/resolve st :x (concat (part 5 0) (part 4 2))))
        "a mix within one case")))

(deftest memory-of-contexts-is-bounded
  (let [st (reduce (fn [st c] (cs/observe st {:sensed :x :cells (cells c)
                                              :action 0 :result :fed}))
                   (cs/make-state {:max-contexts 5}) (range 30))]
    (is (= 5 (count (get-in st [:states :x :contexts]))))))
