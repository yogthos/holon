;; SIGNM SEED : random order. What is believed at each step of the first episodes, and why at the start
(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.columns.models :as m])
(let [[s] *command-line-args* seed (parse-long s) world ((get l/seeded-worlds :signpost) seed :mixed? true) p #(deref (ns-resolve 'holon.bench.learning %)) q #(deref (ns-resolve 'holon.columns.models %))
      ag ((p 'moved-to) (first ((p 'play) (rt/make-runtime (assoc ((p 'agent-opts) world seed {:frames? true}) :env ((p 'env-spec) world seed 0))) 60)) ((p 'env-spec) world seed 1000000))
      pc #(int (Math/round (* 100.0 (double %))))
      t (:frame-tracker ag)]
  (binding [*print-length* nil *print-level* nil] (spit (str "target/measure/signm" seed ".edn") (pr-str t)))
  (println "SM pairs" (frequencies (partition 2 1 (map :id (:past t)))) "entered" (let [e (:entered ((q 'links) t))] [(:doubt e) (update-vals (:came e) (fn [m] (update-keys m #(mapv long %))))]))
  (doseq [[i md] (:models t)] (println "SM model" i (:frame md) (:visits md) (into (sorted-map) (map (fn [[k v]] [(mapv long k) v]) (:places md)))))
  (loop [r ag n 0 k 0]
    (when (< n 6)
      (let [r2 (rt/step r) t (:frame-tracker r2) w (map (fn [h] [[(:id h) (mapv long (:at h)) (:look h)] (Math/exp (- (:cost h)))]) (:hypotheses t)) z (reduce + (map second w))]
        (when (< k 9) (println "SM" n k (:state (:env r2)) "after" (:prev-action r2) (take 4 (sort-by (comp - val) (update-vals (group-by first w) #(pc (/ (reduce + (map second %)) z)))))))
        (if (rt/episode-end? r2) (recur r2 (inc n) 0) (recur r2 n (inc k)))))))
