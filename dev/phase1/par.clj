(require '[holon.columns.by-senses-test :as t] '[holon.columns.two-senses :as two] '[holon.columns.frame-api :as frames])
(let [[name world] (first two/worlds) walk (vec (take 52 (@#'t/walks-of name world)))]
  (reduce (fn [[state nats] [i [signal w more]]]
    (let [{now :state p :log-likelihood} (frames/observe-transition state {:signal signal :shows (@#'t/told world w more nil)} {})]
      (when (or (nil? signal) (= i 51)) (println i "nats" nats (update-vals (select-keys (:memory now) [:doubts :guarded :goes-by :alike :along :news :size]) identity)) (println (frames/outline now) (count (:frames (:memory now)))))
      [now (- nats p)]))
    [(@#'t/beginner world) 0.0] (map-indexed vector walk)))
