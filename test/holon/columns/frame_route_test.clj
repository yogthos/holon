(ns holon.columns.frame-route-test
  "Recall where something was seen, and find a way there by imagining it."
  (:require [clojure.test :refer [deftest is]]
            [holon.columns.frame-tracker :as ft]
            [holon.columns.frame-tracker-test :refer [compass look make-world wander]]
            [holon.rng :as rng]))

(defn- shortest
  "Length of the shortest way from `from` to `to` in the real world."
  [{:keys [rooms]} actions from to]
  (loop [front #{from} seen #{from} n 0]
    (cond (contains? front to) n
          (empty? front) nil
          :else (let [front (set (for [p front m (vals actions) :let [q (mapv + p m)]
                                       :when (and (contains? (rooms 0) q) (not (seen q)))] q))]
                  (recur front (into seen front) (inc n))))))

(deftest recall-where-something-was-seen-and-go-there
  ;; two rooms side by side, joined by one door; health is in the far one
  (let [results
        (for [seed (range 2)]
          (let [health 20
                world (update (make-world (+ 30 seed) {:rooms 1 :sides [11 5] :pool 21}) :rooms
                              (fn [[room]]
                                [(-> (reduce dissoc room (for [y (range 5) :when (not= y 2)] [5 y]))
                                     (update-vals #(mod % 20))
                                     (assoc [9 4] health))]))
                {:keys [tracker]} (wander world compass (ft/make-tracker) {:steps 1800 :at [2 2]})
                sign (set ((:looks world) health))
                goal? (fn [expected] (<= 9 (count (filter sign expected))))
                ;; put in the near room, find out where that is
                walk (fn [t a p] (ft/observe t a (look world 0 p) false))
                [t at] (loop [t (walk tracker nil [1 1]) at [1 1] i 0]
                         (if (or (= i 60) (and (ft/located? t) (< (first at) 5)))
                           [t at]
                           (let [a ([:north :south :east :west] (rng/next-int! (:r world) 4))
                                 to (mapv + at (compass a)) to (if (contains? ((:rooms world) 0) to) to at)]
                             (recur (walk t a to) to (inc i)))))
                path (ft/route t goal?)
                end (reduce (fn [p a] (let [q (mapv + p (compass a))] (if (contains? ((:rooms world) 0) q) q p))) at path)]
            {:from at :steps (count path) :shortest (shortest world compass at [9 4])
             :found (= end [9 4]) :without-memory (ft/route t (constantly false))}))]
    (println "recall, then route:" (map #(dissoc % :without-memory) results))
    (is (every? :found results))
    (is (every? #(<= (:steps %) (+ 2 (:shortest %))) results) "by a short way")
    (is (every? #(nil? (:without-memory %)) results))))
