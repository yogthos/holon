(ns holon.layout-test
  "Layout invariant: everything under src/holon is the general engine only.
  No source file may require a namespace without a file under src/holon, and
  no source file may mention benchmark/project namespaces or hard-coded
  domain ontology literals."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is]]))

(defn- ns->src-path [ns-sym]
  (let [s (str ns-sym)
        path (-> s
                 (str/replace "." "/")
                 (str/replace "-" "_"))]
    (str "src/" path ".clj")))

(defn- ns-form [file]
  (with-open [r (java.io.PushbackReader. (io/reader file))]
    (read {:eof nil} r)))

(defn- required-ns-syms [form]
  (let [clauses (drop-while #(not (and (sequential? %) (= :require (first %)))) form)]
    (when-let [req (first clauses)]
      (keep (fn [spec]
              (cond
                (symbol? spec) spec
                (and (or (vector? spec) (seq? spec)) (symbol? (first spec)))
                (first spec)
                :else nil))
            (rest req)))))

(defn- repo-root
  "The repo root resolved from this test's own source file, so the walk does
  not depend on the process working directory."
  []
  (let [r (io/resource "holon/layout_test.clj")]
    (if (and r (= "file" (.getProtocol ^java.net.URL r)))
      (-> (io/file (java.net.URI. (str r)))
          .getParentFile .getParentFile .getParentFile str)
      (System/getProperty "user.dir"))))

(defn src-files
  "All engine source files under `root`."
  [root]
  (let [src-root (io/file root "src" "holon")]
    (->> (file-seq src-root)
         (filter #(and (.isFile ^java.io.File %)
                       (str/ends-with? (.getName ^java.io.File %) ".clj")))
         (sort-by #(.getPath ^java.io.File %)))))

(defn layout-violations
  "All layout violations under `root` (repo root string)."
  [root]
  (let [files (src-files root)
        violations (atom [])]
    (doseq [^java.io.File f files]
      (let [rel (subs (.getPath f) (inc (count root)))
            text (slurp f)
            form (try (ns-form f) (catch Exception _ nil))]
        (doseq [sym (when form (required-ns-syms form))
                    :when (str/starts-with? (str sym) "holon.")]
          (let [p (ns->src-path sym)]
            (when-not (.exists (io/file root p))
              (swap! violations conj {:file rel :require sym :path p :kind :missing-src-ns}))))
        ;; The generic S1c region module legitimately uses sanctioned generic
        ;; :region / :region-* identifiers. Exempt only the generic :region
        ;; prefix in region paths and keep scanning any suffix (so a domain
        ;; keyword such as :region-country still violates :country); all
        ;; other forbidden domain mentions/requires remain enforced everywhere
        ;; (and the stricter token scan lives in holon.region.input-test).
        (let [scan-text (if (str/starts-with? rel "src/holon/region/")
                          (-> text
                              (str/replace #":region(?![A-Za-z0-9_-])" "")
                              (str/replace #":region-" ":"))
                          text)]
          (doseq [m (distinct
                     (re-seq
                      #"(?i)holon\.bench|\bbnm\b|\bdoom\b|\bnewsroom\b|bayesian-news-model|:verbal-coop|:material-coop|:verbal-conflict|:protest|:coercion|:violence|:gdelt|:newsroom|:dyad|:subregion|:actor\b|:province\b|:country\b|:region\b|:world\b|\b(?:vizdoom|medkit|pickup|player|enemy|combat|hud|weapon|fireball)\b|death[-_ ]frame|spawn[-_ ]frame|:(?:player|enemy|medkit|ammo|health)(?![A-Za-z0-9_-])"
                      scan-text))]
            (swap! violations conj {:file rel :match m :kind :forbidden-mention})))))
    @violations))

(deftest src-is-engine-only
  (let [root (repo-root)]
    (is (>= (count (src-files root)) 20)
        (str "expected to scan the engine sources under " root))
    (is (empty? (layout-violations root))))
  (let [tmp (str (System/getProperty "java.io.tmpdir") "/holon-layout-test-" (System/nanoTime))
        f (io/file tmp "src/holon/bad.clj")]
    (.mkdirs (.getParentFile f))
    (spit f "(ns holon.bad\n  \"mentions holon.bench and bnm and doom\"\n  (:require [holon.bench.perf :as p] [holon.missing] [clojure.string :as s]))\n")
    (try
      (let [vs (layout-violations tmp)
            kinds (set (map :kind vs))]
        (is (contains? kinds :forbidden-mention))
        (is (contains? kinds :missing-src-ns))
        (is (>= (count vs) 2)))
      (finally
        (doseq [file (reverse (file-seq (io/file tmp)))]
          (.delete ^java.io.File file))))))



(deftest use-case-token-scan-and-generic-lifecycle-allowlist
  (let [tokens ["vizdoom" "medkit" "pickup" "player" "enemy" "combat"
                "hud" "weapon" "fireball" "death-frame" "spawn-frame"
                ":player" ":enemy" ":medkit" ":ammo" ":health"]
        tmp (str (str/replace (System/getProperty "java.io.tmpdir") #"/+$" "")
                 "/holon-layout-usecase-test-" (System/nanoTime))
        good-file (io/file tmp "src/holon/good_generic.clj")]
    (.mkdirs (.getParentFile good-file))
    (doseq [[i tok] (map-indexed vector tokens)]
      (let [f (io/file tmp (str "src/holon/bad_usecase_" i ".clj"))]
        (spit f (str "(ns holon.bad-usecase" i ")\n(def token "
                     (if (str/starts-with? tok ":")
                       tok
                       (str "\"" tok "\""))
                     ")\n"))))
    (spit good-file
          "(ns holon.good-generic)\n(def lifecycle :death)\n(def level-kind :spawn)\n(def assessment :health-assessment)\n(defn spawn-level [] :spawn)\n")
    (let [combined (io/file tmp "src/holon/bad_usecase_all.clj")]
      (spit combined
            (str "(ns holon.bad-usecase-all)\n(def all ["
                 (str/join " " (map #(if (str/starts-with? % ":") % (str "\"" % "\"")) tokens))
                 "])\n")))
    (try
      (let [vs (layout-violations tmp)
            by-file (into {} (map (juxt :file identity)) vs)
            combined-matches (set (map (comp str/lower-case :match)
                                       (filter #(= "src/holon/bad_usecase_all.clj" (:file %)) vs)))
            good-vs (filter #(= "src/holon/good_generic.clj" (:file %)) vs)]
        (is (empty? good-vs)
            "generic region :death, hierarchy :spawn, spawn-level and health-assessment stay allowed")
        (doseq [[i tok] (map-indexed vector tokens)]
          (let [v (get by-file (str "src/holon/bad_usecase_" i ".clj"))]
            (is (some? v) (str "token not caught: " tok))
            (is (= tok (str/lower-case (str (:match v))))
                (str "wrong match for " tok ": " v))))
        (is (= (set (map str/lower-case tokens)) combined-matches)
            (str "combined scan missed tokens: " combined-matches)))
      (finally
        (doseq [file (reverse (file-seq (io/file tmp)))]
          (.delete ^java.io.File file))))))

(deftest region-path-still-policed
  (let [tmp-base (str/replace (System/getProperty "java.io.tmpdir") #"/+$" "")
        tmp (str tmp-base "/holon-layout-region-test-" (System/nanoTime))
        ok-file (io/file tmp "src/holon/region/ok.clj")
        bad-file (io/file tmp "src/holon/region/bad.clj")
        bad-domain-file (io/file tmp "src/holon/region/bad_domain.clj")
        bad-doom-file (io/file tmp "src/holon/region/bad_doom.clj")]
    (.mkdirs (.getParentFile ok-file))
    (spit ok-file
          "(ns holon.region.ok)\n(def kinds [:region :region-id :region-code-space-exhausted])\n")
    (spit bad-file
          "(ns holon.region.bad\n  \"mentions holon.bench and doom\"\n  (:require [holon.bench.perf :as p]))\n(def y :region)\n")
    (spit bad-domain-file
          "(ns holon.region.bad-domain)\n(def y :region-country)\n")
    (spit bad-doom-file
          "(ns holon.region.bad-doom)\n(def z :region-doom)\n")
    (try
      (let [vs (layout-violations tmp)
            ok-vs (filter #(= "src/holon/region/ok.clj" (:file %)) vs)
            bad-vs (filter #(= "src/holon/region/bad.clj" (:file %)) vs)
            dom-vs (filter #(= "src/holon/region/bad_domain.clj" (:file %)) vs)
            doom-vs (filter #(= "src/holon/region/bad_doom.clj" (:file %)) vs)
            bad-kinds (set (map :kind bad-vs))
            bad-matches (set (map :match bad-vs))]
        (is (empty? ok-vs))
        (is (contains? bad-kinds :forbidden-mention))
        (is (contains? bad-kinds :missing-src-ns))
        (is (some #(re-find #"(?i)holon\.bench|doom" (str %)) bad-matches))
        (is (some #(= :forbidden-mention (:kind %)) dom-vs))
        (is (some #(= ":country" (:match %)) dom-vs))
        (is (some #(= :forbidden-mention (:kind %)) doom-vs))
        (is (some #(= "doom" (:match %)) doom-vs)))
      (finally
        (doseq [file (reverse (file-seq (io/file tmp)))]
          (.delete ^java.io.File file))))))

(defn- loaded-by
  "All that is loaded with a namespace of the engine, besides itself."
  [root ns-sym]
  (loop [[one & more] [ns-sym] found #{}]
    (if-not one
      (disj found ns-sym)
      (recur (into more (remove found (filter #(str/starts-with? (str %) "holon.") (required-ns-syms (ns-form (io/file root (ns->src-path one)))))))
             (conj found one)))))

(deftest who-plans-on-places-loads-nothing-of-the-regions
  ;; P2-4.5. What is asked of a dense model is asked by `efe-model`, that is not needed here
  (let [root (repo-root) loaded (loaded-by root 'holon.agent.place-plan)]
    (is (contains? loaded 'holon.columns.frames) "it follows what is required")
    (is (= [] (sort (filter #(str/starts-with? (str %) "holon.region.") loaded))))
    (is (contains? (loaded-by root 'holon.agent.efe-model) 'holon.region.belief))))
