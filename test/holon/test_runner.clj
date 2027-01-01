(ns holon.test-runner
  "Runs every *-test namespace found under test/, so that none is forgotten.
  With an argument like 2/4 it runs the second of four duration-balanced parts,
  for running them side by side. Pass `-j N` (or `-j auto`, or `JOLT_TEST_WORKERS=N`)
  to run across N parallel worker subprocesses. Prints how long each namespace took."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :as t]
            [holon.slow-test-runner :as slow]
            [jolt.process :as proc]))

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

(def ^:private known-seconds
  "Measured relative durations for the slower namespaces (keyed by suffix after `holon.`),
  used for deterministic longest-processing-time-first (LPT) shard balancing."
  {"columns.agent-frame-test" 900
   "columns.frames-test" 828
   "columns.by-senses-test" 691
   "columns.visits-test" 373
   "agent.place-plan-test" 362
   "columns.elsewhere-test" 330
   "columns.structure-test" 300
   "columns.nested-frames-test" 271
   "columns.covered-test" 234
   "columns.outcomes-test" 220
   "sensorimotor.frame-runtime-test" 216
   "columns.learned-rules-test" 176
   "columns.models-test" 163
   "columns.misled-test" 163
   "columns.generative-test" 160
   "columns.guarded-test" 155
   "columns.own-rules-test" 130
   "columns.column-test" 118
   "columns.alike-test" 107
   "columns.algebra-test" 103
   "columns.rules-by-look-test" 100
   "columns.any-topology-test" 99
   "columns.incremental-revision-test" 84
   "sensorimotor.only-what-is-sensed-test" 79
   "columns.nested-test" 70
   "sensorimotor.runtime-test" 68
   "columns.two-part-segments-test" 45
   "columns.temporal-memory-test" 45
   "sequence-bench-test" 45
   "columns.chances-test" 43
   "columns.soft-senses-test" 33
   "columns.place-rules-test" 32
   "columns.missing-own-test" 26
   "columns.voting-test" 25
   "columns.unlearned-test" 22})

(defn- ns-weight ^long [ns-sym]
  (let [s (str ns-sym)
        k (if (str/starts-with? s "holon.") (subs s 6) s)]
    (long (get known-seconds k 3))))

(defn- bucket-assign
  "Deterministic LPT bin-packing of `items` into `m` buckets."
  [items m]
  (let [ordered (sort-by (fn [x] [(- (ns-weight x)) (str x)]) items)
        init-buckets (vec (repeat m []))
        init-loads (vec (repeat m 0))]
    (first
      (reduce (fn [[buckets loads] item]
                (let [w (ns-weight item)
                      idx (loop [i 1 best-i 0 best-l (long (nth loads 0))]
                            (if (= i m)
                              best-i
                              (let [l (long (nth loads i))]
                                (if (< l best-l)
                                  (recur (inc i) i l)
                                  (recur (inc i) best-i best-l)))))]
                  [(update buckets idx conj item)
                   (update loads idx + w)]))
              [init-buckets init-loads]
              ordered))))

(defn part
  "Part `n` of `m` of `items`, balanced by `known-seconds` (LPT bin-packing)."
  [items n m]
  (if (<= (long m) 1)
    (vec items)
    (nth (bucket-assign items (long m)) (dec (long n)))))

(def heavy
  "Namespaces that hold hundreds of megabytes for a while. They go first: every
  other namespace leaves its code in memory, about a gigabyte in the end, and
  the peak would come on top of that."
  '#{holon.sequence-bench-test holon.columns.two-part-segments-test
     holon.columns.temporal-memory-test holon.sensorimotor.runtime-test
     holon.sweep-test})

(defn- order-for-run [nss]
  (vec (sort-by (fn [ns-sym] [(if (heavy ns-sym) 0 1) (- (ns-weight ns-sym)) (str ns-sym)]) nss)))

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

(defn- auto-workers []
  (let [cpus (.availableProcessors (Runtime/getRuntime))]
    (long (min 3 (max 1 (quot cpus 3))))))

(defn- parse-workers [s]
  (when (and s (not (str/blank? s)))
    (let [t (str/trim s)]
      (if (= "auto" t)
        (auto-workers)
        (let [w (parse-long t)]
          (when (and w (pos? w)) (long w)))))))

(defn- parse-args [args]
  (loop [xs (seq args) opts {:share nil :workers nil :worker? false :summary-file nil :explicit-nss []}]
    (if-not xs
      opts
      (let [a (first xs)]
        (cond
          (or (= "-j" a) (= "--workers" a))
          (recur (nnext xs) (assoc opts :workers (parse-workers (second xs))))

          (= "--worker" a)
          (recur (next xs) (assoc opts :worker? true))

          (= "--summary-file" a)
          (recur (nnext xs) (assoc opts :summary-file (second xs)))

          (and (not (:worker? opts)) (re-matches #"\d+/\d+" a))
          (recur (next xs) (assoc opts :share a))

          :else
          (recur (next xs) (update opts :explicit-nss conj (symbol a))))))))

(defn- run-parallel [chosen total-all n m workers]
  (let [w (long (min workers (count chosen)))
        shards (filterv seq (bucket-assign chosen w))
        actual-w (count shards)
        tmp-dir (io/file (System/getProperty "java.io.tmpdir") (str "holon-test-" (System/nanoTime)))
        _ (.mkdirs tmp-dir)
        t0 (System/nanoTime)
        launched
        (mapv (fn [idx shard]
                (let [log-file (io/file tmp-dir (str "worker-" idx ".log"))
                      sum-file (io/file tmp-dir (str "worker-" idx ".edn"))
                      argv (into ["jolt" "-M:test" "--worker" "--summary-file" (.getAbsolutePath sum-file)]
                                 (map str) (order-for-run shard))]
                  {:idx (inc idx) :shard shard :log log-file :sum sum-file
                   :proc (proc/process argv {:out log-file :err :out})}))
              (range actual-w) shards)]
    (println (format "Running %d of %d namespaces across %d parallel workers..." (count chosen) total-all actual-w))
    (flush)
    (try
      (let [done (mapv (fn [{:keys [idx shard log sum proc]}]
                         (let [{:keys [exit]} @proc
                               summary (when (.exists sum) (edn/read-string (slurp sum)))
                               ok? (and (zero? (long exit))
                                        (some? summary)
                                        (= (count shard) (count (:results summary)))
                                        (zero? (+ (long (:fail summary 0)) (long (:error summary 0)))))]
                           (println (format "  worker %d/%d finished: exit=%d, %d/%d namespaces, %d tests, %d failures, %d errors (%ds)"
                                            idx actual-w (long exit)
                                            (count (:results summary)) (count shard)
                                            (long (:test summary 0)) (long (:fail summary 0)) (long (:error summary 0))
                                            (long (:wall-seconds summary 0))))
                           (when-not ok?
                             (println (format "\n--- worker %d/%d output ---" idx actual-w))
                             (when (.exists log) (print (slurp log)))
                             (println (format "--- end worker %d/%d ---\n" idx actual-w)))
                           (flush)
                           {:ok? ok? :exit exit :summary summary :shard shard}))
                       launched)
            results (vec (mapcat #(get-in % [:summary :results]) done))
            total (fn [k] (reduce + 0 (map #(long (get % k 0)) results)))
            wall-s (quot (- (System/nanoTime) t0) 1000000000)
            all-ok? (and (every? :ok? done)
                         (= (count chosen) (count results))
                         (zero? (+ (long (total :fail)) (long (total :error)))))]
        (println "\nslowest:" (vec (take 8 (map (juxt :seconds :ns) (sort-by (comp - :seconds) results)))))
        (println "part" n "of" m ":" (count results) "of" total-all "namespaces," (total :test) "tests,"
                 (total :fail) "failures," (total :error) "errors"
                 (format "(%d workers, %ds wall)" actual-w wall-s))
        (System/exit (if all-ok? 0 1)))
      (finally
        (doseq [{:keys [proc log sum]} launched]
          (when (proc/alive? proc) (proc/destroy-tree proc))
          (when (.exists log) (.delete log))
          (when (.exists sum) (.delete sum)))
        (.delete tmp-dir)))))

(defn -main [& args]
  (let [{:keys [share workers worker? summary-file explicit-nss]} (parse-args args)
        workers (or workers (when-not worker? (parse-workers (System/getenv "JOLT_TEST_WORKERS"))) 1)]
    (if worker?
      (let [t0 (System/nanoTime)
            chosen (order-for-run explicit-nss)
            results (mapv run chosen)
            total (fn [k] (reduce + 0 (map #(long (get % k 0)) results)))
            wall-s (quot (- (System/nanoTime) t0) 1000000000)
            summary {:results (mapv #(select-keys % [:ns :test :pass :fail :error :seconds :peak]) results)
                     :test (total :test) :fail (total :fail) :error (total :error) :wall-seconds wall-s}]
        (when summary-file
          (spit summary-file (pr-str summary)))
        (System/exit (if (and (seq chosen) (zero? (+ (long (total :fail)) (long (total :error))))) 0 1)))
      (let [[n m] (if share (map parse-long (str/split share #"/")) [1 1])
            all (remove elsewhere (namespaces "test"))
            chosen (if (seq explicit-nss)
                     (order-for-run explicit-nss)
                     (order-for-run (part all n m)))]
        (if (and (> (long workers) 1) (> (count chosen) 1))
          (run-parallel chosen (count all) n m workers)
          (let [results (mapv run chosen)
                total (fn [k] (reduce + 0 (map #(get % k 0) results)))]
            (println "\nslowest:" (vec (take 8 (map (juxt :seconds :ns) (sort-by (comp - :seconds) results)))))
            (println "peak memory in MB after the first namespaces and at the end:"
                     (mapv (juxt :ns :peak) (concat (take-while (comp heavy :ns) results) (take-last 1 results))))
            (println "part" n "of" m ":" (count chosen) "of" (count all) "namespaces," (total :test) "tests,"
                     (total :fail) "failures," (total :error) "errors")
            (System/exit (if (and (seq chosen) (zero? (+ (total :fail) (total :error)))) 0 1))))))))
