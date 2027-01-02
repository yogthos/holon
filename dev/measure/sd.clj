(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.columns.models :as m])
(let [[w s n f] *command-line-args* seed (parse-long s) world ((get l/seeded-worlds (keyword w)) seed) p #(deref (ns-resolve 'holon.bench.learning %)) t0 (System/nanoTime)
      ob m/observe big (atom [])]
  (with-redefs [m/observe (fn [s & a] (let [t (System/nanoTime) r (apply ob s a) d (quot (- (System/nanoTime) t) 1000000)] (when (> d 3000) (println "SD slow" (count (:log r)) d "ms" (:places (m/outline r)) "moves" (:moves r) "things" (count (:models r)) "visits" (count (:past r)) "firm" (:firm r))) r))]
    (let [[agent wins] ((p 'play) (rt/make-runtime (assoc ((p 'agent-opts) world seed {:frames? true}) :env ((p 'env-spec) world seed 0))) (parse-long n)) t (:frame-tracker agent)]
      (spit f (pr-str t))
      (println "SD wins" (apply str (map #(if % "+" ".") wins)) "steps" (count (:log t)) "looks" (count (:looks (:looks t))) (quot (- (System/nanoTime) t0) 1000000000) "s")
      (doseq [[id md] (:models t)] (println "SD model" id "frame" (:frame md) (:visits md) "slips" (:slips md) (into (sorted-map) (map (fn [[k v]] [(mapv #(/ (Math/round (* 2.0 %)) 2.0) k) v]) (:places md)))))
      (println "SD visits" (frequencies (map (juxt :id :came) (:past t)))))))
