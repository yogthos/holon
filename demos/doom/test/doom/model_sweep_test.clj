(ns doom.model-sweep-test
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [doom.model-sweep-aggregate :as agg]
            [doom.model-sweep-common :as sc]
            [doom.model-sweep-eval :as eval]))

(deftest variants-and-arm-options-cover-bounded-sizes
  (is (= [:small :medium :large :xlarge] sc/variant-order))
  (is (= {} (get-in sc/variants [:medium :model])))
  (let [flat (sc/eval-opts :medium :flat)
        hier (sc/eval-opts :medium :hierarchy)
        large (sc/eval-opts :large :flat)]
    (is (= "medium-flat" (:arm flat)))
    (is (false? (:hierarchy flat)))
    (is (false? (:include-hierarchy? flat)))
    (is (true? (:track-activity? flat)))
    (is (= "medium-hierarchy" (:arm hier)))
    (is (= {} (:hierarchy hier)))
    (is (true? (:goal-blocks? hier)))
    (is (= 16 (:apical-input-size hier)))
    (is (= [4 4] (get-in large [:model :grid])))
    (is (= 32 (get-in large [:model :columns]))))
  (is (thrown? clojure.lang.ExceptionInfo (sc/eval-opts :bogus :flat)))
  (is (thrown? clojure.lang.ExceptionInfo (sc/eval-opts :medium :bogus))))

(defn- sweep-rows
  ([] (sweep-rows [1 2]))
  ([seeds]
   (vec (for [{:keys [variant label kind]} (sc/arm-specs)
              seed seeds
              ep [0 1]]
         (let [hier? (= :hierarchy kind)
               base ({:small 0.5 :medium 1.0 :large 2.0 :xlarge 3.0} variant)
               reward (+ base (if hier? 1.0 0.0))]
           {:scenario :basic :arm label :seed seed :episode ep :steps 10
            :reward reward :shaped-reward reward
            :reached? true :block 0
            :diagnostics (cond-> {:indicators {}
                                  :mean-total-drive 1.0
                                  :mean-curiosity-bonus 0.1
                                  :mean-credit-reward 0.2
                                  :agenda-active-counts {:threat 10}
                                  :planning-mode-counts {:deliberative 10}
                                  :efe-fallback-rate 0.0
                                  :skill-proposal-rate 0.0}
                           hier? (assoc :hierarchy
                                        {:goal-blocks
                                         {:active-ids 2 :archived-ids 0
                                          :goal-levels 0 :sdr-bits-total 0
                                          :peak-goal-levels 2 :peak-sdr-bits 8
                                          :mean-goal-levels-step 1.0
                                          :mean-sdr-bits-step 4.0
                                          :goal-level-steps 20 :steps 20}}))})))))

(deftest sweep-aggregate-compares-variants-and-arms
  (let [rows (sweep-rows)
        res (agg/aggregate-rows [{:rows rows :scenario :basic :config-hash "cfg"}]
                                {:commit "c1" :shard-commit "c1"
                                 :seeds [1 2] :episodes 2})
        summary (:summary res)
        diags (:diagnostics res)]
    (is (= 32 (count (:rows res))))
    (is (= 8 (count (:arms summary))))
    (is (= 4 (get-in summary [:arms "small-flat" :basic :n])))
    (is (= 0.5 (get-in summary [:arms "small-flat" :basic :mean-reward])))
    (is (= 1.5 (get-in summary [:arms "small-hierarchy" :basic :mean-reward])))
    (is (= 1.0 (get-in summary [:baseline-comparisons "large-flat" :basic :diff])))
    (is (= 1.0 (get-in summary [:arm-comparisons :medium :basic :diff])))
    (is (= 2.0 (get-in summary [:arm-comparisons :medium :basic :hierarchy-mean])))
    (is (= 1.0 (get-in summary [:arm-comparisons :medium :basic :flat-mean])))
    (is (contains? (get-in summary [:frozen-comparisons "small-flat" :basic])
                   :agent))
    (is (= 4 (get-in diags ["small-hierarchy" :basic :goal-blocks :episodes])))
    (is (contains? (get-in diags ["small-hierarchy" :basic]) :hierarchy))
    (is (not (contains? (get-in diags ["small-flat" :basic]) :hierarchy)))
    (is (= :model-size-sweep (get-in res [:protocol :protocol])))
    (is (= [1 2] (get-in res [:protocol :seeds])))
    (is (false? (get-in summary [:adoption :adopted?])))
    (let [md (doom.model-sweep-report/report-md summary diags "c1")]
      (is (str/includes? md "model-size-sweep"))
      (is (str/includes? md "small-flat"))
      (is (str/includes? md "hierarchy - flat"))
      (is (str/includes? md "adoption is not automatic")))))

(deftest sweep-aggregate-supports-validation-subset
  (let [rows (filterv #(or (clojure.string/starts-with? (:arm %) "medium-")
                           (clojure.string/starts-with? (:arm %) "large-"))
                      (sweep-rows [4 5]))
        res (agg/aggregate-rows [{:rows rows :scenario :basic :config-hash "cfg"}]
                                {:commit "c2" :shard-commit "c2"
                                 :seeds [4 5] :episodes 60 :phase :validation})
        summary (:summary res)
        diags (:diagnostics res)
        labels (set (keys (:arms summary)))]
    (is (= #{"medium-flat" "medium-hierarchy"
             "large-flat" "large-hierarchy"} labels))
    (is (= :validation (:phase summary)))
    (is (= #{"large-flat" "large-hierarchy"}
           (set (keys (:baseline-comparisons summary)))))
    (is (= 1.0 (get-in summary [:baseline-comparisons "large-flat" :basic :diff])))
    (is (= #{:medium :large}
           (set (keys (:arm-comparisons summary)))))
    (is (= 4 (count (keys (:arms summary)))))
    (is (= 4 (count (keys diags))))
    (is (str/includes? (doom.model-sweep-report/report-md summary diags "c2")
                       "validation"))))

(deftest diagnosis-variants-and-flat-only-aggregation
  (is (= [:medium :noskill :habit-major] sc/diagnosis-variant-order))
  (let [n (sc/eval-opts :noskill :flat)
        h (sc/eval-opts :habit-major :flat)]
    (is (== 0.0 (double (get-in n [:model :combine :log-skill-weight]))))
    (is (== 2.0 (double (get-in h [:model :combine :log-habitual-weight]))))
    (is (== 0.5 (double (get-in h [:model :combine :log-efe-precision]))))
    (is (== 0.0 (double (get-in h [:model :combine :log-skill-weight])))))
  (let [rows (vec (for [variant [:medium :noskill :habit-major]
                        seed [1 2] ep [0 1]
                        :let [label (sc/arm-label variant :flat)]]
                    {:scenario :basic :arm label :seed seed :episode ep
                     :steps 10
                     :reward (+ (if (= variant :medium) 1.0 2.0)
                                (if (= variant :habit-major) 1.0 0.0))
                     :shaped-reward 1.0 :reached? true :block 0
                     :diagnostics {:indicators {}
                                   :mean-total-drive 1.0
                                   :mean-curiosity-bonus 0.1
                                   :mean-credit-reward 0.2}}))
        res (agg/aggregate-rows [{:rows rows :scenario :basic :config-hash "cfg"}]
                                {:commit "c3" :shard-commit "c3"
                                 :seeds [1 2] :episodes 2
                                 :phase :diagnosis :title "# Diagnosis r1"})
        summary (:summary res)
        diags (:diagnostics res)]
    (is (= #{"medium-flat" "noskill-flat" "habit-major-flat"}
           (set (keys (:arms summary)))))
    (is (empty? (:arm-comparisons summary)))
    (is (= 1.0 (get-in summary [:baseline-comparisons "noskill-flat" :basic :diff])))
    (is (= 2.0 (get-in summary [:baseline-comparisons "habit-major-flat" :basic :diff])))
    (is (= "# Diagnosis r1" (:title summary)))
    (is (= :diagnosis (:phase summary)))
    (is (= 3 (count (keys diags))))
    (let [md (doom.model-sweep-report/report-md summary diags "c3")]
      (is (str/includes? md "# Diagnosis r1"))
      (is (str/includes? md "noskill-flat"))
      (is (not (str/includes? md "Hierarchy diagnostics"))))))

(deftest diagnosis-r2-variants-cover-tuning-knobs
  (is (= [:noskill :flip :sharp :noarb :events :calm]
         sc/diagnosis2-variant-order))
  (is (apply distinct? (map #(:model (sc/eval-opts % :flat)) sc/all-variant-order))
      "no arm is another one under a new name")
  (let [flip (sc/eval-opts :flip :flat)
        sharp (sc/eval-opts :sharp :flat)
        noarb (sc/eval-opts :noarb :flat)
        events (sc/eval-opts :events :flat)
        calm (sc/eval-opts :calm :flat)]
    (is (== 0.25 (double (get-in flip [:model :combine
                                       :log-habitual-weight]))))
    (is (== 2.0 (double (get-in flip [:model :combine
                                      :log-efe-precision]))))
    (is (== 0.25 (double (get-in sharp [:model :combine
                                        :proposal-temperature :habitual]))))
    (is (== 0.5 (double (get-in sharp [:model :combine
                                       :proposal-temperature :arbiter]))))
    (is (= 0.0 (get-in noarb [:model :combine :log-arbiter-precision])))
    (is (= 5.0 (get-in events [:model :preferences
                               :event-utilities :kill])))
    (is (= 0.25 (get-in events [:model :preferences :need-shaping])))
    (is (= 0.005 (get-in calm [:model :arbiter-opts :prior-var])))
    (is (= 0.5 (get-in calm [:model :arbiter-opts :tau])))))

(deftest aggregate-supports-custom-baseline-variant
  (let [rows (vec (for [variant [:noskill :flip]
                        seed [1 2]
                        :let [label (sc/arm-label variant :flat)]]
                    {:scenario :basic :arm label :seed seed :episode 0
                     :steps 10
                     :reward (if (= variant :flip) 3.0 1.0)
                     :shaped-reward 1.0 :reached? true :block 0
                     :diagnostics {:indicators {}}}))
        res (agg/aggregate-rows [{:rows rows :scenario :basic
                                  :config-hash "cfg"}]
                                {:commit "c4" :shard-commit "c4"
                                 :seeds [1 2] :episodes 1
                                 :phase :diagnosis
                                 :baseline-variant :noskill
                                 :title "# Diagnosis r2"})
        summary (:summary res)]
    (is (= :noskill (:baseline-variant summary)))
    (is (= :noskill (get-in res [:protocol :baseline-variant])))
    (is (= 2.0 (get-in summary [:baseline-comparisons "flip-flat"
                                :basic :diff])))
    (is (str/includes? (doom.model-sweep-report/report-md
                        summary (:diagnostics res) "c4")
                       "vs noskill-flat baseline"))))
