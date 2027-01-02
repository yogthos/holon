(ns acceptance.harness
  "Shared acceptance demo harness for Epic #170 cumulative phase gates.
  Writes protocol.edn, provenance.edn, per-seed events.jsonl, summary.edn,
  deterministic EDN snapshots, and human-readable report.md with rendered
  frame/place graphs and inspectable prediction/outcome traces."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.pprint :as pprint]
            [clojure.string :as str]
            [holon.canonical :as canonical]
            [holon.columns.frame-api :as frames]))

;; ---------------------------------------------------------- JSONL formatting

(defn- json-safe
  "Converts arbitrary Clojure/EDN data into deterministic JSON-serializable structures."
  [x]
  (cond
    (nil? x) nil
    (boolean? x) x
    (integer? x) x
    (number? x) (if (canonical/finite-number? x) (double x) nil)
    (string? x) x
    (keyword? x) (if-let [ns (namespace x)] (str ns "/" (name x)) (name x))
    (symbol? x) (str x)
    (map? x) (into (array-map)
                   (for [[k v] (sort-by (comp canonical/canonical-edn key) x)]
                     [(cond
                        (keyword? k) (if-let [ns (namespace k)] (str ns "/" (name k)) (name k))
                        (string? k) k
                        :else (pr-str k))
                      (json-safe v)]))
    (set? x) (mapv json-safe (sort-by canonical/canonical-edn x))
    (sequential? x) (mapv json-safe x)
    :else (pr-str x)))

(defn to-json
  "Deterministic JSON line encoding for event logs."
  [x]
  (json/write-str (json-safe x)))

;; ---------------------------------------------------------- EDN & checksums

(defn canonical-digest
  "Deterministic SHA-256 hex digest of canonical EDN."
  [x]
  (canonical/sha256 (canonical/canonical-edn x)))

(defn edn-roundtrip
  "Verifies plain-EDN roundtrip and returns the restored value."
  [x]
  (edn/read-string (pr-str x)))

(defn pretty-edn-str [x]
  (with-out-str (pprint/pprint x)))

;; --------------------------------------------------------- file writing

(defn ensure-dir! [path]
  (let [f (io/file (str path))]
    (.mkdirs f)
    f))

(defn write-text! [path content]
  (let [f (io/file (str path))]
    (when-let [p (.getParentFile f)] (.mkdirs p))
    (spit f (str content))
    path))

(defn write-edn! [path data]
  (write-text! path (pretty-edn-str data)))

(defn write-jsonl! [path events]
  (write-text! path (str (str/join "\n" (map to-json events)) (when (seq events) "\n"))))

;; --------------------------------------------------------- checks & provenance

(defn check
  "Constructs a structured pass/fail check entry."
  [id passed? detail]
  {:id id :passed? (boolean passed?) :detail detail})

(defn all-passed? [checks]
  (every? :passed? checks))

(defn round4 ^double [x]
  (if (number? x)
    (/ (Math/round (* 10000.0 (double x))) 10000.0)
    x))

(defn provenance-info
  "Records run provenance cleanly for EDN serialization."
  [{:keys [demo mode command commit branch excluded-notes]}]
  {:schema-version 1
   :demo demo
   :mode mode
   :commit (or commit :unknown)
   :branch (or branch :unknown)
   :command command
   :smoke-caveat (when (= :smoke mode)
                   "Smoke mode verifies execution and exact invariants only; broad competence claims require acceptance mode.")
   :excluded-or-quarantined (or excluded-notes [])})

;; -------------------------------------------------- frame/place graph renderer

(defn render-frame-graph
  "Renders a learned canonical `frames` state into inspectable Markdown containing
  outline, discovered rulesets, ways/links summary, and a Mermaid `graph LR`."
  [state title]
  (let [out (frames/outline state)
        {:keys [here ways]} (frames/ways state)
        links (frames/links state)
        rsets (frames/rulesets state)
        belief (take 5 (frames/place-belief state))
        nodes (vec (distinct (concat (when here [here])
                                     (map first ways)
                                     (map #(nth % 2) ways))))
        node-idx (into {} (map-indexed (fn [i n] [n (str "P" i)])) nodes)
        shown-ways (take 32 (sort-by canonical/canonical-edn ways))
        header (str "### Learned Frame Graph — " title "\n\n"
                    "- **Outline (frame sizes):** `" (pr-str out) "`\n"
                    "- **Rulesets:** `" (pr-str (update-vals rsets :shape)) "`\n"
                    "- **Current place (`here`):** `" (pr-str here) "` | **Ways:** " (count ways)
                    " | **Cross-frame links:** " (count links) "\n"
                    "- **Top place belief:** `"
                    (pr-str (mapv (fn [{:keys [place weight]}] {:place place :w (round4 weight)}) belief))
                    "`\n\n")]
    (if (empty? shown-ways)
      header
      (str header
           "```mermaid\ngraph LR\n"
           (apply str (for [n nodes] (str "  " (node-idx n) "[\"" (pr-str n) "\"]\n")))
           (apply str (for [[from sig to] shown-ways]
                        (str "  " (node-idx from) " -->|\"" (pr-str sig) "\"| " (node-idx to) "\n")))
           "```\n\n"))))

(defn render-trace-table
  "Renders a concise Markdown table of issued predictions vs realized observations."
  [events title]
  (str "### Inspectable Trace — " title "\n\n"
       "| Step | Signal | Issued Prediction | Realized Outcome | Top Place Hypothesis | Log-LL | Delta / Note |\n"
       "|---:|---|---|---|---|---:|---|\n"
       (apply str
              (for [{:keys [step signal issued realized top-place log-likelihood note]} (take 24 events)]
                (str "| " step
                     " | `" (pr-str signal) "`"
                     " | `" (pr-str issued) "`"
                     " | `" (pr-str realized) "`"
                     " | `" (pr-str top-place) "`"
                     " | " (if (number? log-likelihood) (round4 log-likelihood) "-")
                     " | " (or note "") " |\n")))
       "\n"))

(defn render-checks-table [checks]
  (str "| Check | Status | Detail |\n"
       "|---|---|---|\n"
       (apply str
              (for [{:keys [id passed? detail]} checks]
                (str "| `" (name id) "` | " (if passed? "PASS" "**FAIL**") " | `" (pr-str detail) "` |\n")))
       "\n"))

;; ------------------------------------------------------- artifact bundle writer

(defn write-bundle!
  "Writes the complete Epic #170 artifact bundle under `out-dir`:
  - `protocol.edn`
  - `provenance.edn`
  - `seeds/seed-<id>/events.jsonl` and top-level `events.jsonl`
  - `snapshots/<name>.edn`
  - `summary.edn`
  - `report.md`"
  [out-dir {:keys [protocol provenance events-by-seed snapshots summary report-md]}]
  (ensure-dir! out-dir)
  (write-edn! (str out-dir "/protocol.edn") protocol)
  (write-edn! (str out-dir "/provenance.edn") provenance)
  (let [all-events (vec (mapcat (fn [[seed evs]]
                                  (write-jsonl! (str out-dir "/seeds/seed-" seed "/events.jsonl") evs)
                                  (map #(assoc % :seed seed) evs))
                                (sort-by key events-by-seed)))]
    (write-jsonl! (str out-dir "/events.jsonl") all-events))
  (doseq [[snap-name snap-val] (sort-by (comp str key) snapshots)]
    (write-edn! (str out-dir "/snapshots/" (name snap-name) ".edn") snap-val))
  (write-edn! (str out-dir "/summary.edn") summary)
  (write-text! (str out-dir "/report.md") report-md)
  out-dir)
