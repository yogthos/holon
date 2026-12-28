(require '[holon.columns.by-senses-test :as t] '[holon.columns.two-senses :as two] '[holon.columns.frame-api :as frames])
(doseq [[name world] two/worlds]
  (let [walk (@#'t/walks-of name world) t0 (System/nanoTime) [state nats] (@#'t/through world (@#'t/beginner world) walk)]
    (println name (count walk) "nats" nats "outline" (frames/outline state) "where" (@#'t/where walk state) (quot (- (System/nanoTime) t0) 1000000) "ms") (flush)))
