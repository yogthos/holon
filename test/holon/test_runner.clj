(ns holon.test-runner
  "Runs every *-test namespace found under test/, so that none is forgotten.
  With an argument like 2/4 it runs the second of four parts, for running them
  side by side. Prints how long each namespace took."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :as t]
            [holon.slow-test-runner :as slow]))

(defn- namespaces
  "All test namespaces below directory `root`."
  [root]
  (->> (file-seq (io/file root))
       (map str)
       (filter #(str/ends-with? % "_test.clj"))
       (map #(subs % (inc (count root))))
       (map #(-> (subs % 0 (- (count %) 4)) (str/replace "/" ".") (str/replace "_" "-") symbol))
       sort))

(def elsewhere
  "Tests with a runner of their own: `jolt -M:slow-test`, and
  `jolt -M:quality selftest`, which needs another library."
  (conj (set slow/test-namespaces) 'holon.quality-test))

(defn part
  "Part `n` of `m` of `items`: every m-th one."
  [items n m]
  (keep-indexed (fn [i x] (when (= (rem i m) (dec n)) x)) items))

(defn -main [& [share]]
  (let [[n m] (if share (map parse-long (str/split share #"/")) [1 1])
        all (remove elsewhere (namespaces "test"))
        chosen (part all n m)
        results (doall
                 (for [test-ns chosen]
                   (let [start (System/nanoTime)]
                     (require test-ns)
                     (assoc (t/run-tests test-ns)
                            :ns test-ns :seconds (quot (- (System/nanoTime) start) 1000000000)))))
        total (fn [k] (reduce + 0 (map #(get % k 0) results)))]
    (println "\nslowest:" (vec (take 8 (map (juxt :seconds :ns) (sort-by (comp - :seconds) results)))))
    (println "part" n "of" m ":" (count chosen) "of" (count all) "namespaces," (total :test) "tests,"
             (total :fail) "failures," (total :error) "errors")
    (System/exit (if (and (seq chosen) (zero? (+ (total :fail) (total :error)))) 0 1))))
