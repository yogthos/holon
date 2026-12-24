(ns holon.columns.looks-test
  "What is behind sensations that are never the same twice."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.looks :as looks]
            [holon.rng :as rng]))

(defn- noisy
  "The look with `swapped` of its inputs replaced by any others."
  [r look swapped]
  (let [m (count look) gone (set (rng/sample-indices r m swapped))]
    (loop [out (set (keep-indexed #(when-not (gone %1) %2) look))]
      (if (= m (count out)) (vec (sort out)) (recur (conj out (rng/next-int! r 150)))))))

(defn- learned
  "[known names truth] after `n` sensations of these `kinds`."
  [r kinds swapped n]
  (let [truth (vec (repeatedly n #(rng/next-int! r (count kinds)))) sensed (mapv #(noisy r (kinds %) swapped) truth)
        [known names] (reduce (fn [[known names] s] (let [[known id] (looks/learn known s)] [known (conj names id)])) [looks/nothing []] sensed)
        [known names] (looks/reconsider known sensed names)]
    [known names truth]))

(defn- one-to-one? [names truth] (= (count (set names)) (count (set truth)) (count (set (map vector names truth)))))

(deftest a-noisy-look-is-known-again
  (let [r (rng/make-rng 1) kinds (vec (repeatedly 10 #(vec (sort (rng/sample-indices r 150 10)))))
        [known names truth] (learned r kinds 2 300) of (zipmap names truth)
        right (count (filter true? (repeatedly 200 #(let [k (rng/next-int! r 10)] (= k (of (looks/recognize known (noisy r (kinds k) 2))))))))]
    (is (one-to-one? names truth))
    (is (= 200 right) "also in sensations it never had")
    (is (= (set kinds) (set (map #(looks/pattern known %) (set names)))) "and what it expects is without the noise")))

(deftest looks-that-differ-in-little-are-not-mixed-up
  (let [r (rng/make-rng 1) kinds (mapv #(into (vec (range 100 114)) [(* 2 %) (inc (* 2 %))]) (range 9))
        [_ names truth] (learned r kinds 0 300)]
    (is (one-to-one? names truth) "14 of 16 inputs are always the same, which tells nothing")))

(deftest early-mistakes-are-put-right
  (doseq [seed [2 3 4 5 6]]
    (let [r (rng/make-rng seed) a (vec (range 10)) b (vec (range 5 15)) sensed (vec (mapcat #(vector (noisy r a %) (noisy r b %)) (repeat 40 1)))
          count-in (fn [m s] (merge-with + m (zipmap s (repeat 1))))
          as-named (fn [names] (reduce (fn [known [id s]]
                                         (-> known (update :n inc) (update :inputs count-in s)
                                             (update-in [:looks id :n] (fnil inc 0)) (update-in [:looks id :inputs] count-in s)))
                                       (assoc looks/nothing :next 10) (map vector names sensed)))
          truth (vec (take 80 (cycle [0 1])))
          ;; noise may happen to look like a pattern, so one of them may still be in two
          found? (fn [names] (let [names (second (looks/reconsider (as-named names) sensed names))]
                               (and (= (count (set names)) (count (set (map vector names truth)))) (<= 2 (count (set names)) 4))))]
      (is (found? (vec (repeat 80 0))) "two that were taken for one")
      (is (found? (mapv #(+ %1 (* 2 (quot %2 40))) truth (range 80))) "each of the two taken for two"))))
