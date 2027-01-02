(require 'holon.columns.models-test '[holon.columns.models :as models] '[holon.rng :as rng])
(let [walked @(ns-resolve 'holon.columns.models-test 'walked)
      [kind steps rounds] *command-line-args* steps (parse-long steps)
      r (rng/make-rng 5) look #(vec (sort (rng/sample-indices r 150 10)))
      a (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look)) b (if (= kind "look") (assoc a [0 0] (look)) (dissoc a [2 2]))
      state (reduce (fn [state thing] (first (walked r state thing [1 1] steps true))) models/nothing (take (* 2 (parse-long rounds)) (cycle [a b])))]
  (println "TT" kind steps rounds "past" (map :id (:past state)) "open" (:id (first (:hypotheses state))))
  (doseq [[i m] (:models state)]
    (println "TT  model" i (:frame m) (:visits m) (into (sorted-map) (:places m)))
    (println "TT  shut" (filter (fn [[_ [x y]]] (and (pos? x) (pos? y))) (:walls m)) "only" (count (filter (fn [[_ [x y]]] (and (pos? (+ x y)) (zero? (min x y)))) (:walls m))))))
