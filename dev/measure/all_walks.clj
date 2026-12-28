;; What all that may be sensed among a few places is together, by links alone and by rules that hold there with and
;; without what it takes to say them. No more than 1 may come of it: `all_walks.clj PLACES STEPS SEED`, with -A:test
(require '[holon.columns.rule-proposals-test :as test])
(let [[places steps seed :as asked] (map parse-long *command-line-args*) began (System/nanoTime)]
  (println "ALL WALKS" asked (@#'test/sensed-among places steps seed) (quot (- (System/nanoTime) began) 1000000000) "s"))
