;; WORLD SEED MOMENTS [FILE] : what an agent of bench.learning lives in one of its seeded worlds, as its map is told of it.
;; Only the walk, the core on frames is not asked. FILE is target/measure/real_log-WORLD-SEED-MOMENTS.edn if not told, and
;; real_log_told.clj takes it from there: [signal sensed] for each moment, without a signal where a visit begins
(require '[clojure.java.io :as io] '[clojure.string :as str] '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt])
(let [[world seed moments file] *command-line-args* seed (parse-long seed) moments (parse-long moments)
      file (or file (str "target/measure/real_log-" world "-" seed "-" moments ".edn")) p #(deref (ns-resolve 'holon.bench.learning %))]
  (when (#{21 22 23} seed) (throw (ex-info "This seed is held out" {:seed seed})))
  (let [w (get l/seeded-worlds (keyword world)) w (if w (w seed) (throw (ex-info "No such world" {:world world :worlds (keys l/seeded-worlds)})))
        log (loop [agent (rt/make-runtime (assoc ((p 'agent-opts) w seed {:frames? true}) :env ((p 'env-spec) w seed 0)))]
              (let [log (get-in agent [:frame-tracker :log])] (if (< (count log) moments) (recur (rt/step agent)) (subvec log 0 moments))))]
    (io/make-parents file)
    (spit file (str "{:world " (keyword world) " :seed " seed " :moments\n [" (str/join "\n  " (map (fn [[signal sensed]] (pr-str [signal (vec sensed)])) log)) "]}\n"))
    (println file "moments" (count log) "visits" (count (remove first log)))))
