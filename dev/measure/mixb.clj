(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.columns.models :as m] '[holon.columns.atlas :as atlas])
(let [[s eps] *command-line-args* seed (parse-long s) world ((get l/seeded-worlds :signpost) seed :mixed? true) p #(deref (ns-resolve 'holon.bench.learning %))
      [ag wins] ((p 'play) (rt/make-runtime (assoc ((p 'agent-opts) world seed {:frames? true}) :env ((p 'env-spec) world seed 0))) (parse-long eps)) agent ((p 'moved-to) ag ((p 'env-spec) world seed 1000000)) t (:frame-tracker agent)]
  (spit (str "target/measure/mix" seed ".edn") (pr-str t))
  (println "MIXB wins" (apply str (map #(if % "+" ".") wins)) "moves" (:moves t) "steps" (count (:log t)))
  (doseq [[id md] (:models t)] (println "MIXB model" id (:visits md) (:places md)))
  (loop [r agent i 0] (when (< i 45) (let [r2 (rt/step r) c (atlas/chart (:frame-tracker r2))]
    (println "MIXB step" (:state (:env r)) "->" (:prev-action r2) (:state (:env r2)) "believes" (map (fn [[[id _ at look] q]] [id (mapv long at) look (int (* 100 q))]) (take 3 (sort-by (comp - val) (:here c))))) (recur r2 (inc i))))))
