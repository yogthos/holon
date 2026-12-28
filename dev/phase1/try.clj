(require '[holon.columns.by-senses-test :as t] '[holon.columns.two-senses :as two] '[holon.columns.frame-api :as frames])
(doseq [[name world] two/worlds]
  (let [walk (vec (take 75 (@#'t/walks-of name world)))]
    (reduce (fn [[state nats] [i [signal w more]]]
      (let [t0 (System/nanoTime) {now :state p :log-likelihood} (frames/observe-transition state {:signal signal :shows (@#'t/told world w more nil)} {})]
        (println name i signal (/ (Math/round (* 1000.0 (- p))) 1000.0) "guesses" (count (:guesses now)) (quot (- (System/nanoTime) t0) 1000000) "ms") (flush) [now (- nats p)]))
      [(@#'t/beginner world) 0.0] (map-indexed vector walk))))
