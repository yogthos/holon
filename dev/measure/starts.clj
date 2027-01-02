(require '[holon.bench.learning :as l])
(doseq [seed [69 72 76 77]]
  (let [w ((get l/seeded-worlds :signpost) seed :mixed? true) st (map (:start w) (range 60))
        spec ((deref (ns-resolve 'holon.bench.learning 'env-spec)) w seed 0)]
    (println "ST" seed "rooms" (frequencies (map first st)) "at the junction" (frequencies (map first (filter #(= [0 0] (second %)) st))) "in order" (apply str (map first st)))
    (println "ST   by place" (into (sorted-map) (update-vals (group-by second st) #(frequencies (map first %)))) "unseen starts" (map first (map (:start-unseen w) (range 1000000 1000012))))))
