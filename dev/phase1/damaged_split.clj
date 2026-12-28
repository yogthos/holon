;; jolt -A:test damaged.clj DAMAGES.edn [NAME ..] : in one process and in a copy (cwd): each damage is loaded over the code, the tests that should notice it
;; are run until one does, and the code is loaded again as it was. No file is changed. DAMAGES.edn: [[name file old new [[test-ns [test ..]] ..]] ..], no tests are all of them
(require '[clojure.test :as t] '[clojure.edn :as edn] '[clojure.string :as str])
(let [[from & names] *command-line-args* all (edn/read-string (slurp from)) chosen (if (seq names) (filter (comp (set names) first) all) all)
      order '[holon.columns.frame-rules holon.columns.grid-compiler holon.columns.frame-topology holon.columns.rule-proposals holon.columns.place-rules holon.columns.frame-memory holon.columns.frame-inference holon.columns.frame-filing holon.columns.frame-generative holon.columns.frame-api]
      file-of (fn [n] (str "src/" (-> (str n) (str/replace "." "/") (str/replace "-" "_")) ".clj"))
      load-from (fn [file text] ; what is built on it is loaded again as well, the tests not: they ask for it by name
                  (load-string text) (doseq [n (rest (drop-while #(not= file (file-of %)) order)) :when (find-ns n)] (load-file (file-of n))))]
  (doseq [n (distinct (mapcat (comp (partial map first) #(nth % 4)) chosen))] (require (symbol n)))
  (println "begin" (count chosen) "damages") (flush)
  (doseq [[name file old new asked] chosen]
    (let [text (slurp file) n (count (re-seq (re-pattern (java.util.regex.Pattern/quote old)) text)) began (System/nanoTime)]
      (if (not= 1 n) (println "NO MATCH" name n)
          (let [failed (try (load-from file (str/replace text old new)) (when (some (comp #{"holon.columns.guarded-test"} first) asked) (load-file "test/holon/columns/guarded_test.clj")) ; it remembers what it learned
                            (some (fn [[test v]] (let [out (java.io.StringWriter.)
                                                   {:keys [fail error]} (binding [t/*report-counters* (ref t/*initial-report-counters*) t/*test-out* out *out* out] (t/test-var v) @t/*report-counters*)]
                                               (when (pos? (+ (or fail 0) (or error 0))) [test fail error (when (pos? (or error 0)) (first (re-seq #"(?m)^.*(?:actual|rror|xception).*$" (str out))))])))
                                  (for [[test-ns tests] asked :let [n (symbol test-ns)] test (if (seq tests) (map symbol tests) (map key (filter (comp :test meta val) (ns-interns n))))] [test (or (ns-resolve n test) (throw (ex-info (str "no such test " test) {})))]))
                            (catch Throwable e [:not-loaded (str/replace (str (.getMessage e)) "\n" " ")]))]
            (println (if failed "seen     " "NOT SEEN ") name failed (quot (- (System/nanoTime) began) 1000000) "ms")
            (load-from file text)))
      (flush)))
  (println "end") (System/exit 0))
