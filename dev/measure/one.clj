;; NAMESPACE TEST : one test alone, so that several can run at once
(require 'clojure.test)
(let [[n t] *command-line-args* start (System/nanoTime)] (require (symbol n))
  (binding [clojure.test/*report-counters* (ref clojure.test/*initial-report-counters*)]
    (clojure.test/test-vars [(ns-resolve (symbol n) (symbol t))])
    (println "TEST" t (select-keys @clojure.test/*report-counters* [:pass :fail :error]) (quot (- (System/nanoTime) start) 1000000000) "s")))
