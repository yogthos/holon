(require '[holon.bench.objects :as o] '[holon.columns.frames :as f])
(let [[case seed epochs steps] *command-line-args* t (System/nanoTime) {:keys [epochs state]} (o/run {:make (constantly f/nothing) :observe f/observe :expected f/expected} (assoc (o/cases case) :epochs (parse-long epochs) :seed (parse-long seed) :steps (parse-long steps)))]
  (println "OBJ" case seed epochs (f/outline state) "moves" (vals (:moves state)) (quot (- (System/nanoTime) t) 1000000000) "s"))
