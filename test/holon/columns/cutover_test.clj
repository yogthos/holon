(ns holon.columns.cutover-test
  "The core on frames and places (`holon.columns.frame-api`) and a runtime of its own
  take the place of what models the world before them: the old columns core, the
  regions, and the belief model by numbered states and actions. Those are to be
  deleted. Until then this tells who may still use them, and nobody else may
  begin to. What goes when stands in docs/CUTOVER-CLEANUP-MAP.md."
  (:require [clojure.java.io :as io]
            [clojure.set :as set]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.canonical :as canon]))

(def ^:private reviewed
  "Who used what of the old models at d0bd30a, {namespace #{who ..}}, a script by
  its path. The planner on the old map belongs to them, and so do those old tests
  that others take something from. `holon.region.belief` is there as it hands on
  all of `belief-action-model` under names of its own. Whoever puts a name
  together from parts, so that the source does not tell which, is under
  `holon.columns` or `holon.region`. There are some who came later:
  `structure-test`, which only reads how the new core is built,
  `dev/measure/frame_cutover.clj` and `place-plan-test`, which compare the planner
  on places with the old ones, and `efe-model`, which has what `efe-math` asked of
  the belief model, so that who only needs its terms does not load that.

  This is how it was, so it does not change. Whoever is off them goes to `moved`."
  '{holon.columns.models
    #{holon.sensorimotor.runtime holon.columns.atlas holon.columns.voting
      holon.bench.learning holon.bench.objects
      holon.columns.models-test holon.columns.atlas-test holon.columns.links-test
      holon.columns.things-test holon.columns.voting-test
      holon.sensorimotor.runtime-test holon.sensorimotor.cutover-transitions
      "dev/measure/filed.clj" "dev/measure/jump.clj" "dev/measure/mix.clj" "dev/measure/mixb.clj"
      "dev/measure/frame_cutover.clj" "dev/measure/npe.clj" "dev/measure/odds.clj" "dev/measure/order.clj" "dev/measure/plan.clj"
      "dev/measure/rev.clj" "dev/measure/rev69.clj" "dev/measure/sd.clj" "dev/measure/signb.clj"
      "dev/measure/signm.clj" "dev/measure/td.clj" "dev/measure/truth3.clj" "dev/measure/truth4.clj"
      "dev/measure/tt.clj" "dev/measure/ways.clj"}
    holon.columns.atlas
    #{holon.sensorimotor.runtime holon.columns.atlas-test holon.sensorimotor.runtime-test
      "dev/measure/frame_cutover.clj" "dev/measure/lt.clj" "dev/measure/mixb.clj" "dev/measure/plan.clj" "dev/measure/signb.clj"
      "dev/measure/td.clj"}
    holon.agent.frame-plan
    #{holon.sensorimotor.runtime holon.agent.frame-plan-test holon.agent.cutover-planning
      holon.bench.learning-test "dev/measure/frame_cutover.clj" "dev/measure/hold.clj" "dev/measure/why.clj"}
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
    #{holon.columns.structure-test "dev/measure/rules_first.clj" "dev/measure/worlds.clj"}

    holon.region.state
    #{holon.sensorimotor.runtime doom.sensorimotor
      holon.bench.learning holon.bench.hierarchical-inference-engine
      holon.bench.s1c-c0 holon.bench.s1c-c0-bench holon.bench.s1c-c0-fixtures
      holon.region.state-test holon.region.affinity-test holon.region.belief-test
      holon.region.calibration-test holon.region.checkpoint-test holon.region.cross-domain-test
      holon.region.decision-test holon.region.ids-test holon.region.lifecycle-test
      holon.sensorimotor-test holon.sensorimotor.runtime-test holon.telemetry-test
      holon.architecture-eow16-test holon.replay-equivalence-test holon.bench.s1c-c0-test}
    holon.region.belief-action-model #{holon.region.belief holon.agent.consolidation}
    holon.region.belief
    #{holon.sensorimotor.runtime holon.region.state holon.region.belief-action-model
      holon.agent.efe holon.agent.efe-math holon.agent.efe-model holon.agent.emission holon.agent.graph
      holon.agent.grounding holon.agent.hierarchical-inference-control
      holon.agent.inference-perception holon.agent.working-context doom.sensorimotor
      holon.bench.beyond-horizon holon.bench.capability holon.bench.consolidation
      holon.bench.control holon.bench.hierarchical-inference-engine holon.bench.learning
      holon.bench.perception holon.bench.s1c-c0 holon.bench.s1c-c0-bench
      holon.bench.s1c-c0-fixtures
      holon.region.belief-test holon.region.checkpoint-test holon.region.decision-test
      holon.region.lifecycle-test holon.region.sparse-transitions-test holon.region.state-test
      holon.agent.consolidation-test holon.agent.cutover-planning holon.agent.efe-sweep-test
      holon.agent.efe-test holon.agent.emission-test holon.agent.factored-modalities-test
      holon.agent.frame-plan-test holon.agent.grounding-test holon.agent.habitual-test
      holon.agent.hierarchical-inference-test holon.agent.hierarchy-consolidation-test
      holon.agent.hierarchy-planner-test holon.agent.hierarchy-test
      holon.agent.inference-control-test holon.agent.inference-perception-test
      holon.agent.inference-policy-test holon.agent.unified-factored-core-test
      holon.agent.working-context-test holon.agent.place-plan-test "dev/measure/frame_cutover.clj"
      holon.sensorimotor.cutover-folding holon.sensorimotor.cutover-goals
      holon.sensorimotor.cutover-transitions holon.sensorimotor.runtime-test
      holon.architecture-eow2-test holon.architecture-eow3-test holon.architecture-eow10-test
      holon.architecture-eow16-test holon.architecture-n4o-s1-test holon.architecture-n4o-s2-test}
    holon.region #{holon.region.input-test holon.bench.s1c-c0}})

(def ^:private moved
  "Who of those does not use it any more, in the same form. Nobody comes back
  from here."
  '{holon.region.belief #{holon.agent.efe-math}
    holon.columns.models #{holon.columns.things-test}
    holon.columns.frame-tracker #{holon.bench.learning-test}})

(def legacy-dependents
  "Who may use what of the old models, {namespace #{who ..}}. What nobody is left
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

(defn- in-parts
  "The names that a form may give in two parts, as `[holon [columns.looks :as l]]`
  does with `holon.columns.looks`."
  [form]
  (when (and (sequential? form) (symbol? (first form)))
    (for [part (rest form)
          :let [end (if (sequential? part) (first part) part)]
          :when (symbol? end)]
      (symbol (str (first form) "." end)))))

(defn- names-in
  "Which of `namespaces` a source names, in what it requires or anywhere else.
  What is said of them in comments and docstrings does not count, and what is
  loaded by the path of its file is not found."
  [namespaces text]
  (let [forms (tree-seq coll? seq (read-string {:read-cond :allow}
                                               (str "[" (str/replace text "::" ":") "\n]")))]
    (into #{} (comp (filter #(or (symbol? %) (string? %))) (mapcat namespaces-of)
                    (keep (comp namespaces symbol)))
          (concat forms (mapcat in-parts forms)))))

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
                   :when (not= 'holon.columns.cutover-test who)
                   namespace (names-in namespaces text)
                   :when (not= namespace who)]
               [namespace who])))))

(defn- besides "What is in `those` and not in `these`, both {namespace #{who ..}}." [these those]
  (into {} (for [[namespace who] those
                 :let [more (set/difference who (get these namespace #{}))]
                 :when (seq more)]
             [namespace more])))

;; -------------------------------------------------------------------- guards

(deftest nobody-else-uses-what-is-to-be-deleted
  (let [found (dependents-on (keys reviewed))]
    (is (= {} (besides legacy-dependents found))
        "They are new here. What they name is to be deleted, use holon.columns.frame-api instead")
    (is (= {} (besides found legacy-dependents))
        "They do not use it any more and go to `moved`")
    (is (= {} (besides reviewed moved))
        "Only those that were `reviewed` can move")))

(deftest nobody-was-added-to-those-that-were-reviewed
  (is (= "e5a7df538c02da76b1794dbc24ef2bb511d5387ef7cdc984582dada23a114111"
         (canon/sha256 (canon/canonical-edn reviewed)))
      "`reviewed` is not what it was. That somebody else may use what is to be deleted is a decision, and no repair"))

(deftest the-runtime-that-is-there-stays-on-the-old-side
  (is (= {} (dependents-on '[holon.columns.frame-api holon.columns.frame-filing holon.columns.frame-generative holon.columns.frame-inference holon.columns.frame-memory] #{"src/holon/sensorimotor/runtime.clj"}))
      "The core on frames gets a runtime of its own, and is compared with this one as it was"))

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
                  "(load-string (str/replace text \"[a :as m]\" \"[holon.columns.models :as m]\"))"
                  "(ns a (:require [holon [columns.models :as models]]))"
                  "(ns a (:require (holon canonical [columns.models :as models])))"]]
      (is (= '#{holon.columns.models} (found text)) text))
    (testing "and so is what may lead to it"
      (is (= '#{holon.columns holon.columns.models}
             (found "(ns a (:require [holon.columns looks [models :as models]]))")))
      (is (= '#{holon.columns} (found "(the-ns (symbol (str \"holon.columns.\" n)))"))))
    (testing "but not what is only said of it"
      (doseq [text ["(defn a \"As holon.columns.models/observe does.\" [])"
                    "(def a 1) ; holon.columns.models"
                    "(ns a (:require [holon.columns.models-test :as t] [holon.columns.frame-api :as f]))"
                    "(models/observe ::models/a :holon.columns.models/b)"]]
        (is (= #{} (found text)) text)))))
