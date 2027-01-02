;; LT TEST : one test of learning_test, without those that use the old tracker
(require 'clojure.test '[clojure.string :as str])
(let [src (slurp "bench/test/holon/bench/learning_test.clj") src (str/replace src "(ft/imagine" "(identity") src (str/replace src "[holon.columns.frame-tracker :as ft]" "[holon.columns.atlas :as ft]")]
  (spit (str "target/measure/lt_" (first *command-line-args*) ".clj") src)
  (load-file (str "target/measure/lt_" (first *command-line-args*) ".clj"))
  (let [t (System/currentTimeMillis)] (binding [clojure.test/*report-counters* (ref clojure.test/*initial-report-counters*)]
    (clojure.test/test-vars [(ns-resolve 'holon.bench.learning-test (symbol (first *command-line-args*)))])
    (println "TEST" (first *command-line-args*) @clojure.test/*report-counters* (quot (- (System/currentTimeMillis) t) 1000) "s"))))
