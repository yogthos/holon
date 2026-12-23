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

(def heavy
  "Namespaces that hold hundreds of megabytes for a while. They go first: every
  other namespace leaves its code in memory, about a gigabyte in the end, and
  the peak would come on top of that."
  '#{holon.sequence-bench-test holon.columns.two-part-segments-test
     holon.columns.temporal-memory-test holon.sensorimotor.runtime-test
     holon.sweep-test})

(defn- peak-megabytes
  "The most memory this process ever had, or nil where that is not known."
  []
  (let [status (io/file "/proc/self/status")]
    (when (.exists status)
      (some->> (slurp status) (re-find #"VmHWM:\s+(\d+)") second parse-long (#(quot % 1024))))))

(defn- run [test-ns]
  (let [start (System/nanoTime)]
    (require test-ns)
    (let [result (t/run-tests test-ns)]
      (System/gc)
      (assoc result :ns test-ns :seconds (quot (- (System/nanoTime) start) 1000000000)
             :peak (peak-megabytes)))))

(defn -main [& [share]]
  (let [[n m] (if share (map parse-long (str/split share #"/")) [1 1])
        all (remove elsewhere (namespaces "test"))
        chosen (sort-by (complement (comp boolean heavy)) (part all n m))
        results (mapv run chosen)
        total (fn [k] (reduce + 0 (map #(get % k 0) results)))]
    (println "\nslowest:" (vec (take 8 (map (juxt :seconds :ns) (sort-by (comp - :seconds) results)))))
    (println "peak memory in MB after the first namespaces and at the end:"
             (mapv (juxt :ns :peak) (concat (take-while (comp heavy :ns) results) (take-last 1 results))))
    (println "part" n "of" m ":" (count chosen) "of" (count all) "namespaces," (total :test) "tests,"
             (total :fail) "failures," (total :error) "errors")
    (System/exit (if (and (seq chosen) (zero? (+ (total :fail) (total :error)))) 0 1))))
