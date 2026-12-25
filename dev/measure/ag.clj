(require '[holon.bench.learning :as l])
(let [[w seed train test] *command-line-args* t (System/currentTimeMillis) r (l/run-seed (keyword w) (parse-long seed) {:train (parse-long train) :test (parse-long test) :frames? true})]
  (println "AGENT" w seed (select-keys r [:trained :random :untrained]) (quot (- (System/currentTimeMillis) t) 1000) "s"))
