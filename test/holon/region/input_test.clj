(ns holon.region.input-test
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.region.input :as input]
            [holon.region.bridge :as bridge]))

(defn- region-files []
  (->> (file-seq (io/file "src/holon/region"))
       (filter #(and (.isFile ^java.io.File %) (str/ends-with? (.getName ^java.io.File %) ".clj")))
       (map #(.getPath ^java.io.File %))
       (sort)))

;; --- Frozen §6.1 reader-symbol/keyword token and import scan --------------

(def banned-segments
  #{"doom" "vizdoom" "ammo" "enemy" "threat" "pickup" "bnm" "cities" "city"
    "country" "countries" "market" "stock" "supply" "hostname" "protocol"
    "repo" "treesitter"})

(def banned-compounds
  ["healthgathering" "defendthecenter" "supplychain" "repotoken"
   "treesitter" "vizdoom"])

(def allowed-exact-ns
  #{"holon.rng" "holon.spatial" "holon.lattice.calibrate"
    "holon.lattice.ledger" "holon.lattice.model" "holon.agent.arbiter"
    "holon.canonical"
    ;; probability maths, of no domain
    "holon.free-energy"})

(defn- allowed-ns? [sym]
  (let [s (str sym)]
    (or (str/starts-with? s "clojure.")
        (contains? allowed-exact-ns s)
        (str/starts-with? s "holon.region.")
        (str/starts-with? s "augur."))))

(defn- read-forms [rdr]
  (let [eof (Object.)]
    (loop [acc []]
      (let [form (read {:eof eof :read-cond :allow} rdr)]
        (if (identical? form eof) acc (recur (conj acc form)))))))

(defn- form-tokens [x]
  (let [base (cond
               (symbol? x) [(str x)]
               (keyword? x) [(str x)]
               (map? x) (mapcat (fn [[k v]] (concat (form-tokens k) (form-tokens v))) x)
               (coll? x) (mapcat form-tokens x)
               :else [])
        m (try (meta x) (catch Throwable _ nil))]
    (if (seq m) (concat (form-tokens m) base) base)))

(defn- forbidden-token [tok]
  (let [raw (str/replace (str tok) #"^:+" "")
        lower (str/lower-case raw)
        segments (->> (str/split lower #"[^a-z0-9]+") (remove str/blank?))
        normalized (str/replace lower #"[^a-z0-9]" "")]
    (cond
      (some banned-segments segments) :forbidden-segment
      (some #(str/includes? normalized %) banned-compounds) :forbidden-compound
      :else nil)))

(defn- ns-spec-syms [spec]
  (cond
    (symbol? spec) [spec]
    (and (sequential? spec) (= 'quote (first spec)) (symbol? (second spec)))
    [(second spec)]
    (and (sequential? spec) (symbol? (first spec)))
    (let [head (first spec)
          nested (filter #(or (vector? %) (seq? %)) (rest spec))]
      (if (seq nested)
        (mapv (fn [x] (symbol (str head "." (first x)))) nested)
        [head]))
    :else []))

(defn- ns-clause-syms [forms]
  (when-let [ns-form (first (filter #(and (sequential? %) (= 'ns (first %))) forms))]
    (for [clause (drop 2 ns-form)
          :when (and (sequential? clause) (keyword? (first clause)))
          :let [kind (first clause)]
          :when (contains? #{:require :require-macros :use :import} kind)
          spec (rest clause)
          sym (ns-spec-syms spec)]
      {:kind kind :sym sym})))

(defn- scan-text [rel text]
  (let [parsed (try
                 {:ok? true
                  :forms (with-open [rdr (java.io.PushbackReader.
                                           (java.io.StringReader. text))]
                           (read-forms rdr))}
                 (catch Throwable e {:ok? false :error (or (ex-message e) (str e))}))
        forms (:forms parsed)
        token-violations
        (if (:ok? parsed)
          (vec (distinct
                (for [tok (mapcat form-tokens forms)
                      :let [kind (forbidden-token tok)]
                      :when kind]
                  {:file rel :kind kind :token (str tok)})))
          [{:file rel :kind :read-error :error (:error parsed)}])
        reqs (when (:ok? parsed) (ns-clause-syms forms))
        import-violations
        (vec (for [{:keys [kind sym]} reqs
                   :when (not (allowed-ns? sym))]
               {:file rel :kind kind :require sym}))]
    {:files 1
     :token-violations token-violations
     :import-violations import-violations
     :violations (vec (concat token-violations import-violations))
     :clean (and (:ok? parsed) (empty? token-violations)
                 (empty? import-violations))}))

(defn- scan-files [files]
  (let [scans (mapv (fn [f] (scan-text f (slurp f))) files)
        tv (vec (mapcat :token-violations scans))
        iv (vec (mapcat :import-violations scans))]
    {:files (count files)
     :token-violations tv
     :import-violations iv
     :violations (vec (concat tv iv))
     :clean (and (pos? (count files)) (empty? tv) (empty? iv))}))

(deftest input-contract-validation
  (is (map? (input/validate-event {:observations [{:token :a :features [0]}]})))
  (is (thrown? Exception (input/validate-event {:observations [{:features [0]}]})))
  (is (thrown? Exception (input/validate-event {:hints {:bad 1}})))
  (let [inp (input/validate-input
             {:entities [{:id :e0} {:id :e1}]
              :events [{:observations [{:entity-id :e0 :features [0]}]
                        :actions {:action :a0 :efference :a0}}]
              :channel-schemas {:ch {:type :categorical :K 4 :prior [1 1 1 1]
                                     :support-bins (mapv (fn [i] {:outcome i}) (range 4))}}})]
    (is (= 2 (count (:entities inp))))
    (is (not (input/self-label? inp :e0)))))

(deftest engine-token-scan-and-imports
  (let [files (region-files)
        scan (scan-files files)]
    (is (= 14 (count files)))
    (is (empty? (:token-violations scan)))
    (is (empty? (:import-violations scan)))
    (is (:clean scan))
    (doseq [v (:import-violations scan)]
      (is (nil? v) (str "domain/unallowed import: " v))))
  (testing "reader tokenization ignores comments/strings and checks imports"
    (let [clean (scan-text
                 "clean.clj"
                 "(ns holon.region.clean\n  \"doc mentions doom bnm holon.bench\"\n  (:require [holon.region.ids :as ids]\n            [clojure.string :as str]\n            [holon.lattice.calibrate :as c]))\n; doom bnm healthgathering\n(def x :region-id)\n(def s \"doom bnm :country\")\n")
          bad (scan-text
               "bad.clj"
               "(ns holon.region.bad)\n(def :doom 1)\n(defn bnm [])\n(def kw :health-gathering)\n(defn cleanup [] :country)\n")
          bad-import (scan-text
                      "bad_import.clj"
                      "(ns holon.region.bad-import\n  (:require [holon.bench.s1c-c0 :as r]\n            [doom.core :as d]\n            [holon.region.ids :as ids]))\n")]
      (is (:clean clean))
      (is (not (:clean bad)))
      (is (some #(= :forbidden-segment (:kind %)) (:token-violations bad)))
      (is (some #(= :forbidden-compound (:kind %)) (:token-violations bad)))
      (is (some #(= ":country" (:token %)) (:token-violations bad)))
      (is (not (:clean bad-import)))
      (is (some #(= 'holon.bench.s1c-c0 (:require %)) (:import-violations bad-import)))
      (is (some #(= 'doom.core (:require %)) (:import-violations bad-import))))))

(deftest validate-event-at-parity
  (let [evs [{:observations [{:entity-id :e :features [1] :value 1.0}]
              :channels {:c 1} :actions {:a 0}}
             {:observations [{:token :t :features [0 2]}]
              :hints {:relations [[:a :b]]} :goals [:g] :outcome 3}
             {:observations [] :channels {} :actions {} :event-index 9}]]
    (doseq [ev evs]
      (is (= (input/validate-event (assoc ev :event-index 7))
             (input/validate-event-at ev 7))))))
