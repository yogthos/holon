(require 'clojure.test '[clojure.string :as str])
(let [src (slurp "bench/test/holon/bench/learning_test.clj") src (str/replace src "(ft/imagine" "(identity") src (str/replace src "[holon.columns.frame-tracker :as ft]" "[holon.columns.atlas :as ft]")] (spit "target/measure/lt_td.clj" src) (load-file "target/measure/lt_td.clj"))
(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.columns.models :as m] '[holon.columns.atlas :as atlas])
(let [ag @@(ns-resolve 'holon.bench.learning-test 'trained-in-two-doors) spec @(ns-resolve 'holon.bench.learning 'env-spec) moved @(ns-resolve 'holon.bench.learning 'moved-to) make (get l/seeded-worlds :two-doors) t (:frame-tracker ag)]
  (spit "target/measure/td.edn" (pr-str t))
  (doseq [[id md] (:models t)] (println "TD model" id (:frame md) (:visits md) (into (sorted-map) (map (fn [[k v]] [(mapv long k) v]) (:places md)))) (println "TD walls" id (into (sorted-map) (map (fn [[[at a] v]] [[(mapv long at) a] v]) (:walls md)))))
  (println "TD habits" (let [[a b c d] (@(ns-resolve 'holon.columns.models 'habits) t)] [a b c (dissoc d :tells)]) "moves" (:moves t) "visits" (count (:past t)))
  (loop [r (moved ag (spec (make 203 :shut [2]) 203 1000000)) i 0]
    (when (< i 44) (let [r2 (rt/step r) c (atlas/chart (:frame-tracker r2))]
      (println "TD step" (:state (:env r)) "->" (:prev-action r2) (:state (:env r2)) "end" (rt/episode-end? r2) (if (:model (first (:hypotheses (:frame-tracker r2)))) (map (fn [h] [(:id h) (mapv long (:at h)) (/ (Math/round (* 100.0 (:cost h))) 100.0) (when (:ended h) :e) (into {} (filter (fn [[_ [b f]]] (and (pos? b) (or (pos? f) (not (get (:models (:frame-tracker r2)) (:id h)))))) (:walls (:model h))))]) (take 4 (:hypotheses (:frame-tracker r2)))) nil)) (recur r2 (inc i))))))
