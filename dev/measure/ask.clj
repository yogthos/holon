(require '[holon.bench.objects :as o])
(let [[kind s tries] *command-line-args* t (System/nanoTime) r (({"asking" o/asking "voting" o/voting} kind) (assoc (o/cases "similar") :seed (parse-long s) :tries (parse-long tries) :most 2))]
  (println "ASK" kind s r (quot (- (System/nanoTime) t) 1000000000) "s"))
