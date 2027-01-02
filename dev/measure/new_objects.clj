(require '[holon.bench.objects :as o] '[holon.columns.frame-topology :as topology] '[holon.columns.frame-api :as f])
(let [[case seed epochs steps] *command-line-args* t (System/nanoTime) {:keys [epochs state]} (o/run {:make (constantly f/nothing) :observe f/observe :expected f/expected} (assoc (o/cases case) :epochs (parse-long epochs) :seed (parse-long seed) :steps (parse-long steps)))]
  (println "OBJ" case seed epochs (f/outline state) "rules" (mapv (comp :back topology/says) (:held state)) (quot (- (System/nanoTime) t) 1000000000) "s"))
