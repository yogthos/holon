(ns holon.columns.cutover-test
  "The core on frames and places (`holon.columns.frames`) takes the place of the
  one before it, which is to be deleted. Until then this tells who may still use
  the old one, and nobody else may begin to. Which task takes whom off it stands
  in docs/CUTOVER-CLEANUP-MAP.md."
  (:require [clojure.java.io :as io]
            [clojure.set :as set]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.canonical :as canon]))

(def ^:private reviewed
  "Who used what of the old core at 102013d, {namespace #{who ..}}, a script by its
  path. The planner on the old map belongs to it, and so do those old tests that
  others take something from. Whoever puts a name together from parts, so that
  the source does not tell which, is under `holon.columns`.

  This is how it was, so it does not change. Whoever is off the old core goes to
  `moved`."
  '{holon.columns.models
    #{holon.sensorimotor.runtime holon.columns.atlas holon.columns.voting
      holon.bench.learning holon.bench.objects
      holon.columns.models-test holon.columns.atlas-test holon.columns.links-test
      holon.columns.things-test holon.columns.voting-test
      holon.sensorimotor.runtime-test holon.sensorimotor.cutover-transitions
      "dev/measure/filed.clj" "dev/measure/jump.clj" "dev/measure/mix.clj" "dev/measure/mixb.clj"
      "dev/measure/npe.clj" "dev/measure/odds.clj" "dev/measure/order.clj" "dev/measure/plan.clj"
      "dev/measure/rev.clj" "dev/measure/rev69.clj" "dev/measure/sd.clj" "dev/measure/signb.clj"
      "dev/measure/signm.clj" "dev/measure/td.clj" "dev/measure/truth3.clj" "dev/measure/truth4.clj"
      "dev/measure/tt.clj" "dev/measure/ways.clj"}
    holon.columns.atlas
    #{holon.sensorimotor.runtime holon.columns.atlas-test holon.sensorimotor.runtime-test
      "dev/measure/lt.clj" "dev/measure/mixb.clj" "dev/measure/plan.clj" "dev/measure/signb.clj"
      "dev/measure/td.clj"}
    holon.agent.frame-plan
    #{holon.sensorimotor.runtime holon.agent.frame-plan-test holon.agent.cutover-planning
      holon.bench.learning-test "dev/measure/hold.clj" "dev/measure/why.clj"}
    holon.columns.voting #{holon.bench.objects holon.columns.voting-test}
    holon.columns.relations #{holon.columns.models holon.columns.relations-test}

    holon.columns.frame-tracker
    #{holon.columns.frame-tracker-test holon.columns.frame-route-test
      holon.columns.nested-frames-test holon.columns.oriented-map-test holon.columns.states-test
      holon.agent.frame-plan-test holon.bench.learning-test
      "dev/measure/lt.clj" "dev/measure/td.clj"}
    holon.columns.displacement #{holon.columns.frame-tracker holon.columns.displacement-test}
    holon.columns.evidence #{holon.columns.frame-tracker holon.columns.evidence-test}
    holon.columns.parts #{holon.columns.frame-tracker holon.columns.parts-test holon.free-energy-test}
    holon.columns.likeness
    #{holon.columns.frame-tracker holon.agent.frame-plan holon.columns.likeness-test
      holon.columns.frame-tracker-test}
    holon.columns.frame-column #{holon.columns.frame-tracker holon.columns.frame-column-test}
    holon.columns.location-column
    #{holon.columns.frame-tracker holon.columns.frame-column holon.columns.location-column-test
      holon.columns.frame-column-test}
    holon.columns.location-module #{holon.columns.location-column holon.columns.location-module-test}
    holon.columns.column-pooler
    #{holon.columns.frame-column holon.columns.column-pooler-test holon.columns.frame-column-test}

    holon.columns.links-test
    #{holon.columns.frames-test holon.columns.chances-test
      "dev/measure/rules_first.clj" "dev/measure/worlds.clj"
      "dev/measure/tonel_a-call-is-no-other-than-stairs.clj"
      "dev/measure/tonel_a-door-stays-as-it-was-left.clj"
      "dev/measure/tonel_rooms-that-were-mixed-up-are-sorted-out.clj"
      "dev/measure/tonel_stairs-lead-to-another-map.clj"
      "dev/measure/tonel_what-moves-nothing-is-not-taken-for-a-fresh-start.clj"}
    holon.columns.models-test #{"dev/measure/tone.clj" "dev/measure/tt.clj"}
    holon.columns.relations-test #{"dev/measure/rules_first.clj"}
    holon.columns.frame-tracker-test #{holon.columns.frame-route-test holon.agent.frame-plan-test}
    holon.columns.oriented-map-test #{holon.agent.frame-plan-test}

    holon.columns
    #{holon.columns.structure-test "dev/measure/rules_first.clj" "dev/measure/worlds.clj"}})

(def ^:private moved
  "Who of those does not use it any more, in the same form. Nobody comes back
  from here."
  '{})

(def legacy-dependents
  "Who may use what of the old core, {namespace #{who ..}}. What nobody is left
  for can be deleted. As this is what was `reviewed` without what has `moved` it
  only gets shorter."
  (merge-with set/difference reviewed moved))

;; ------------------------------------------------------------ who names what

(defn- namespaces-of
  "The namespace that a symbol names. In a string, which may be a name, the
  beginning of one or a piece of code, those that it is or that follow a bracket
  or a quote."
  [x]
  (if (symbol? x)
    [(or (namespace x) (name x))]
    (map second (re-seq #"(?:^(?=\S+$)|[\[('])([\w-]+(?:\.[\w-]+)*)" x))))

(defn- names-in
  "Which of `namespaces` a source names, in what it requires or anywhere else.
  What is said of them in comments and docstrings does not count, and what is
  loaded by the path of its file is not found."
  [namespaces text]
  (let [form (read-string {:read-cond :allow} (str "[" (str/replace text "::" ":") "\n]"))]
    (into #{} (comp (filter #(or (symbol? %) (string? %))) (mapcat namespaces-of)
                    (keep (comp namespaces symbol)))
          (tree-seq coll? seq form))))

(defn- sources
  "The paths of all Clojure files here, without what git ignores."
  []
  (let [ours? (fn [^java.io.File f]
                (not (re-find #"^\.|^target$|^data$|\.build$" (.getName f))))]
    (->> (tree-seq #(.isDirectory ^java.io.File %)
                   #(filter ours? (.listFiles ^java.io.File %))
                   (io/file "."))
         (map str)
         (filter #(re-find #"\.clj[cs]?$" %))
         (map #(subs % 2)))))

(defn- called "What a source is called: its namespace, or its path if it is a script." [path text]
  (or (some-> (re-find #"(?m)^\(ns\s+([^\s()]+)" text) second symbol) path))

(defn- dependents-on
  "Who names which of some namespaces, {namespace #{who ..}}, of those whose path is
  `wanted?`. This test names them all and does not count."
  ([namespaces] (dependents-on namespaces any?))
  ([namespaces wanted?]
   (let [namespaces (set namespaces)]
     (reduce (fn [found [namespace who]] (update found namespace (fnil conj #{}) who))
             {}
             (for [path (sources) :when (wanted? path)
                   :let [text (slurp path) who (called path text)]
                   :when (and (not= 'holon.columns.cutover-test who)
                              (some #(str/includes? text (str %)) namespaces))
                   namespace (names-in namespaces text)
                   :when (not= namespace who)]
               [namespace who])))))

(defn- besides "What is in `those` and not in `these`, both {namespace #{who ..}}." [these those]
  (into {} (for [[namespace who] those
                 :let [more (set/difference who (get these namespace #{}))]
                 :when (seq more)]
             [namespace more])))

;; -------------------------------------------------------------------- guards

(deftest nobody-else-uses-the-old-core
  (let [found (dependents-on (keys reviewed))]
    (is (= {} (besides legacy-dependents found))
        "They are new here. What they name is to be deleted, holon.columns.frames takes its place")
    (is (= {} (besides found legacy-dependents))
        "They do not use it any more and go to `moved`")
    (is (= {} (besides reviewed moved))
        "Only those that were `reviewed` can move")))

(deftest nobody-was-added-to-those-that-were-reviewed
  (is (= "11fbc1be4383515850d701698e55714d93d7b228c77174cdf5e440551b862dc0"
         (canon/sha256 (canon/canonical-edn reviewed)))
      "`reviewed` is not what it was. That somebody else may use what is to be deleted is a decision, and no repair"))

(deftest nothing-runs-on-the-new-core-yet
  (is (= {} (dependents-on '[holon.columns.frames] #(re-find #"(^|/)src/" %)))
      "No production code uses holon.columns.frames before the runtime does"))

(deftest whatever-names-a-namespace-is-found
  (let [found (partial names-in '#{holon.columns.models holon.columns})]
    (doseq [text ["(ns a (:require [holon.columns.models :as models]))"
                  "(ns a (:require holon.columns.models))"
                  "(ns a (:use [holon.columns.models :only [observe]]))"
                  "(ns a (:require #?(:clj [holon.columns.models :as models])))"
                  "(require '[holon.columns.models :as models])"
                  "(requiring-resolve 'holon.columns.models/observe)"
                  "(ns-resolve 'holon.columns.models 'lived)"
                  "(resolve (symbol \"holon.columns.models\" \"observe\"))"
                  "(resolve (symbol \"holon.columns.models/observe\"))"
                  "(alter-var-root #'holon.columns.models/observe f)"
                  "(load-string (str/replace text \"[a :as m]\" \"[holon.columns.models :as m]\"))"]]
      (is (= '#{holon.columns.models} (found text)) text))
    (testing "and so is what may lead to it"
      (doseq [text ["(ns a (:require [holon.columns [models :as models]]))"
                    "(the-ns (symbol (str \"holon.columns.\" n)))"]]
        (is (= '#{holon.columns} (found text)) text)))
    (testing "but not what is only said of it"
      (doseq [text ["(defn a \"As holon.columns.models/observe does.\" [])"
                    "(def a 1) ; holon.columns.models"
                    "(ns a (:require [holon.columns.models-test :as t] [holon.columns.frames :as f]))"
                    "(models/observe ::models/a :holon.columns.models/b)"]]
        (is (= #{} (found text)) text)))))
