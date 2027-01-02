(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.columns.models :as m])
(let [[s eps] *command-line-args* seed (parse-long s) world ((get l/seeded-worlds :signpost) seed :mixed? true) p #(deref (ns-resolve 'holon.bench.learning %))]
  (println "MIX rooms" (map #(first ((:start-unseen world) (+ 1000000 %))) (range 12)) "train" (frequencies (map #(first ((:start world) %)) (range (parse-long eps)))) "pairs" (frequencies (partition 2 1 (map #(first ((:start world) %)) (range (parse-long eps))))))
  (let [agent ((p 'moved-to) (first ((p 'play) (rt/make-runtime (assoc ((p 'agent-opts) world seed {:frames? true}) :env ((p 'env-spec) world seed 0))) (parse-long eps))) ((p 'env-spec) world seed 1000000))
        runs (loop [r agent path [] runs []] (if (= 12 (count runs)) runs (let [path (conj path (second (:state (:env r)))) r (rt/step r)] (if (rt/episode-end? r) (recur r [] (conj runs [(boolean (:success? (:env r))) (count path) (second path)])) (recur r path runs)))))]
    (println "MIX" seed "found" (count (filter first runs)) "read first" (count (filter #(= [0 -1] (peek %)) runs)) (map second runs) (:places (m/outline (:frame-tracker agent))))))
