;; SIGNB SEED mixed|plain : what is believed of the rooms when an episode begins, and what is done
(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.columns.models :as m] '[holon.columns.atlas :as atlas])
(let [[s mixed] *command-line-args* seed (parse-long s) world (if (= mixed "mixed") ((get l/seeded-worlds :signpost) seed :mixed? true) ((get l/seeded-worlds :signpost) seed :same? false)) p #(deref (ns-resolve 'holon.bench.learning %))
      ag ((p 'moved-to) (first ((p 'play) (rt/make-runtime (assoc ((p 'agent-opts) world seed {:frames? true}) :env ((p 'env-spec) world seed 0))) 60)) ((p 'env-spec) world seed 1000000))]
  (println "SB things" (:places (m/outline (:frame-tracker ag))) "past" (map :id (:past (:frame-tracker ag))))
  (loop [r ag n 0 k 0 start (:state (:env ag))]
    (when (< n 12)
      (let [r2 (rt/step r) t (:frame-tracker r2)]
        (when (= k 0) (println "SB start" (:state (:env r2)) "believes" (let [w (map (fn [h] [(:id h) (Math/exp (- (:cost h)))]) (:hypotheses t)) z (reduce + (map second w))] (update-vals (group-by first w) #(int (* 100 (/ (reduce + (map second %)) z)))))))
        (when (= k 1) (println "SB first" (:prev-action r2) (:state (:env r2))))
        (if (rt/episode-end? r2) (recur r2 (inc n) 0 nil) (recur r2 n (inc k) nil))))))
