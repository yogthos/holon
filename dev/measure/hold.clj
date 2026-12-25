(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.agent.frame-plan :as fp])
(let [seed (parse-long (first *command-line-args*)) world ((get l/seeded-worlds :signpost) seed :mixed? true) p #(deref (ns-resolve 'holon.bench.learning %))
      ag ((p 'moved-to) (first ((p 'play) (rt/make-runtime (assoc ((p 'agent-opts) world seed {:frames? true}) :env ((p 'env-spec) world seed 0))) 60)) ((p 'env-spec) world seed 1000000))
      look (fn [sensed] ((deref (ns-resolve 'holon.agent.frame-plan 'look-of)) (:frame-outcomes ag) sensed)) t (:frame-tracker ag)]
  (println "HO world" (pr-str (dissoc world :rng)))
  (doseq [[k v] (:looks (:frame-outcomes ag))] (println "HO look" (pr-str k) (pr-str v)))
  (println "HO turns" (count (:turns t)) "past" (count (:past t)))
  (doseq [[id m] (:models t)] (println "HO model" id "frame" (:frame m) (pr-str (into (sorted-map) (:places m)))) (println "HO    ways" (pr-str (take 12 (:ways m))) (keys m))))
