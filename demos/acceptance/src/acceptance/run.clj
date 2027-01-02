(ns acceptance.run
  "Unified CLI entry point for Epic #170 cumulative acceptance demos.
  Usage:
    --demo all|mainline-tour|regime-change-containment|local-world-builder
    --mode smoke|acceptance
    --out <dir>
    --commit <sha>
    --branch <name>
  Exits nonzero if any demo control fails."
  (:require [acceptance.harness :as h]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(defn- detect-git-provenance
  "Reads current git branch and commit SHA directly from `.git` without spawning a subprocess."
  []
  (try
    (let [dot-git (io/file ".git")
          git-dir (cond
                    (.isDirectory dot-git) dot-git
                    (.isFile dot-git) (let [s (str/trim (slurp dot-git))]
                                        (when (str/starts-with? s "gitdir:")
                                          (io/file (str/trim (subs s 7)))))
                    :else nil)
          head-file (when git-dir (io/file git-dir "HEAD"))]
      (when (and head-file (.isFile head-file))
        (let [head (str/trim (slurp head-file))]
          (if (str/starts-with? head "ref:")
            (let [ref-path (str/trim (subs head 4))
                  branch (str/replace ref-path #"^refs/heads/" "")
                  ref-file (io/file git-dir ref-path)
                  commit (cond
                           (.isFile ref-file) (str/trim (slurp ref-file))
                           (.isFile (io/file git-dir "packed-refs"))
                           (some (fn [line]
                                   (let [parts (str/split (str/trim line) #"\s+")]
                                     (when (= ref-path (second parts)) (first parts))))
                                 (str/split-lines (slurp (io/file git-dir "packed-refs"))))
                           :else nil)]
              {:branch branch :commit commit})
            {:branch "HEAD" :commit head}))))
    (catch Exception _ nil)))

(defn- parse-args [args]
  (loop [xs args opts {:demo "all" :mode :smoke :out "target/acceptance"}]
    (if (empty? xs)
      opts
      (let [[k v & more] xs]
        (case k
          "--demo"   (recur more (assoc opts :demo v))
          "--mode"   (recur more (assoc opts :mode (keyword v)))
          "--out"    (recur more (assoc opts :out v))
          "--commit" (recur more (assoc opts :commit v))
          "--branch" (recur more (assoc opts :branch v))
          (throw (ex-info (str "Unknown argument: " k) {:arg k})))))))

(def ^:private runners
  [["mainline-tour" 'acceptance.mainline-tour/run]
   ["regime-change-containment" 'acceptance.regime-change-containment/run]
   ["local-world-builder" 'acceptance.local-world-builder/run]])

(defn run-demos
  [{:keys [demo mode out commit branch] :as opts}]
  (let [git-prov (when (or (nil? commit) (nil? branch)) (detect-git-provenance))
        commit (or commit (:commit git-prov))
        branch (or branch (:branch git-prov))
        selected (if (= "all" demo)
                   runners
                   (let [hit (filter #(= demo (first %)) runners)]
                     (when (empty? hit)
                       (throw (ex-info (str "Unknown demo: " demo) {:demo demo})))
                     hit))
        cmd (str "acceptance.run --demo " demo " --mode " (name mode) " --out " out)
        results (vec (for [[dname sym] selected
                           :let [f (requiring-resolve sym)
                                 sub-out (str out "/" dname)
                                 res (f {:mode mode :out-dir sub-out :commit commit :branch branch :command cmd})]]
                       (do
                         (println (format "[%s] mode=%s passed=%s elapsed=%dms checks=%d/%d out=%s"
                                          dname (name mode) (boolean (:passed? res)) (long (:elapsed-ms res))
                                          (count (filter :passed? (:checks res))) (count (:checks res)) sub-out))
                         (flush)
                         res)))
        all-ok? (every? :passed? results)]
    (h/write-edn! (str out "/suite-summary.edn")
                  {:schema-version 1
                   :mode mode
                   :passed? all-ok?
                   :demos (mapv #(select-keys % [:demo :mode :passed? :elapsed-ms :checks]) results)})
    {:passed? all-ok? :results results}))

(defn -main [& args]
  (let [opts (parse-args args)
        {:keys [passed? results]} (run-demos opts)]
    (when-not passed?
      (doseq [r results :when (not (:passed? r))]
        (println "FAILED DEMO:" (:demo r))
        (doseq [c (:checks r) :when (not (:passed? c))]
          (println "  FAIL:" (:id c) (:detail c))))
      (System/exit 1))))
