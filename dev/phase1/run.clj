;; NAMESPACE [TEST ..] : runs a test namespace, or only some tests of it. Exits 0 only if something was checked and nothing failed
(require '[clojure.test :as t])
(let [[ns-name & tests] *command-line-args* n (symbol ns-name) began (System/nanoTime)]
  (require n)
  (let [chosen (mapv (fn [test] (or (ns-resolve n (symbol test)) (throw (ex-info (str "no such test " test) {})))) tests)
        result (if (seq chosen)
                 (binding [t/*report-counters* (ref t/*initial-report-counters*)] (t/test-vars chosen) @t/*report-counters*)
                 (t/run-tests n))
        {:keys [pass fail error] :or {pass 0 fail 0 error 0}} result]
    (println "RESULT" ns-name (vec tests) {:pass pass :fail fail :error error} (quot (- (System/nanoTime) began) 1000000000) "s")
    (System/exit (if (and (pos? pass) (zero? (+ fail error))) 0 1))))
