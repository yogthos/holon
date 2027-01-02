(require 'clojure.test 'holon.columns.models-test)
(let [t (System/nanoTime)] (binding [clojure.test/*report-counters* (ref clojure.test/*initial-report-counters*)] (clojure.test/test-vars [(ns-resolve 'holon.columns.models-test (symbol (first *command-line-args*)))]) (println "TEST" (first *command-line-args*) @clojure.test/*report-counters* (quot (- (System/nanoTime) t) 1000000000) "s")))
