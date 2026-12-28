(require '[holon.columns.by-senses-test :as t] '[holon.columns.two-senses :as two] '[holon.columns.frame-api :as frames])
(let [[name world] (first two/worlds) walk (vec (take 8 (@#'t/walks-of name world)))]
  (reduce (fn [state [i [signal w more]]]
    (let [{now :state} (frames/observe-transition state {:signal signal :shows (@#'t/told world w more nil)} {})]
      (println i signal "at" (:at (first (:guesses now))) "size" (:size (:memory now)) "where" (map (fn [[k [id shift piece]]] [k id]) (:where (:memory now))) "best places" (count (:rows (:best now))))
      now))
    (@#'t/beginner world) (map-indexed vector walk)))
