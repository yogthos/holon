(ns holon.bench.hierarchical-inference-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.hierarchical-inference :as bench]
            [holon.bench.hierarchical-inference-engine :as engine]
            [holon.bench.hierarchical-inference-scenarios :as sc]
            [holon.canonical :as canon]))

(defn- strip-latency [x]
  (cond
    (map? x) (into {}
                   (for [[k v] x
                         :when (not (contains? #{:latency :step-ms :elapsed-ms
                                                 :latency-ms :state-bytes} k))]
                     [k (strip-latency v)]))
    (sequential? x) (mapv strip-latency x)
    :else x))

(defn- small-opts []
  {:seeds [11 12] :episodes 1
   :arms (take 5 bench/arms)})

(def ^:private historical-stage4-arms
  [:hierarchical :legacy-hierarchy :legacy-noskill :frozen-hierarchical
   :random-control :hierarchical-no-coupling :hierarchical-no-emission
   :hierarchical-zero-control :hierarchical-shuffled-goal
   :hierarchical-no-precision])

(def ^:private historical-stage4-scenarios
  [:basic :health_gathering :defend_the_center :wide_multiroom])

(deftest hierarchical-inference-benchmark-is-deterministic
  (let [s1 (bench/run-all (small-opts))
        s2 (bench/run-all (small-opts))]
    (is (= (strip-latency s1) (strip-latency s2))
        "deterministic fields repeat across runs")
    (is (= 1 (:schema-version s1)))
    (is (= :hierarchical-inference (:benchmark s1)))
    (is (= (set bench/scenarios) (set (keys (:scenarios s1)))))
    (is (= (mapv :arm (:arms (small-opts))) (:arms s1)))))

(deftest hierarchical-inference-benchmark-arms-contrasts-and-diagnostics
  (let [configs (take 5 bench/arms)
        s (bench/run-all {:seeds [11 12] :episodes 1 :arms configs})]
    (doseq [kind bench/scenarios]
      (let [{:keys [config arms contrasts sweep]} (get-in s [:scenarios kind])]
        (is (= [11 12] (:seeds config)))
        (is (= 1 (long (:episodes config))))
        (is (pos? (long (:max-steps config))))
        (testing (str kind " hierarchical arm records inference telemetry")
          (let [h (get arms :hierarchical)]
            (is (pos? (double (:mean-inference-free-energy h))))
            (is (number? (:mean-policy-complexity h)))
            (is (map? (:latency h)))
            (is (map? (:learning-diagnostics h)))
            (is (= 2 (count (:per-seed h))))
            (is (contains? (:latency h) :step-ms))
            (is (contains? (:latency h) :state-bytes))))
        (testing (str kind " paired-seed contrasts and capacity diagnostics")
          (doseq [arm (map :arm (rest configs))]
            (let [c (get contrasts arm)]
              (is (map? c) (str kind " " arm))
              (is (number? (:mean c)))
              (is (number? (:lo c)))
              (is (number? (:hi c)))))
          (is (contains? sweep :configs))
          (is (contains? sweep :comparisons)))))))

(deftest chances-are-drawn-anew-at-each-step
  (doseq [seed [11 12 31 32]]
    (testing seed
      (let [tries (fn [kind state-id action happens?]
                    (let [step (get-in (sc/runtime-opts kind {} seed) [:env :step])]
                      (for [episode (range 20)]
                        (for [n (range 12)]
                          (happens? (step {:state-id state-id :episode episode :step-in-episode n}
                                          {:action action}))))))
            share (fn [episodes] (/ (count (filter true? (flatten episodes))) 240.0))
            passed (tries :multi_room_sparse 1 2 #(= 2 (get-in % [:transition :next-state])))
            hurt (tries :defend_the_center :left 1 #(contains? (:events %) :damage))
            did (->> (engine/call :make-runtime (sc/runtime-opts :wide_multiroom {:random? true} seed))
                     (iterate #(engine/call :step %))
                     rest
                     (take 240)
                     (map #(get-in % [:decision :action]))
                     frequencies)]
        (is (< 0.6 (share passed) 0.9) "forward leads out of room 1 in three of four tries")
        (is (< 0.15 (share hurt) 0.45) "a wrong shot hurts in three of ten")
        (is (< 15 (count (distinct passed))) "one episode is not like the other")
        (is (every? #(< 50 (get did % 0) 110) (range 3)) (pr-str "the random control" did))))))

(deftest every-arm-gets-through-a-scenario-whose-basins-change
  (let [s (bench/run-all {:seeds [11] :scenarios [:wide_multiroom]})
        arms (get-in s [:scenarios :wide_multiroom :arms])]
    (is (= (set (map :arm bench/arms)) (set (keys arms))))
    (is (every? #(number? (:mean-reward %)) (vals arms)))))

(deftest single-path-recorded-artifact-roundtrip
  (let [path "bench/results/hierarchical-inference-single-path/summary.edn"
        text (slurp path)
        s (edn/read-string text)]
    (is (= text (str (canon/canonical-edn s) "\n"))
        "current single-path artifact is canonical")
    (is (= 1 (:schema-version s)))
    (is (= :hierarchical-inference (:benchmark s)))
    (is (= bench/seeds (:seeds s)))
    (is (= bench/episodes (:episodes s)))
    (is (= (mapv :arm bench/arms) (vec (:arms s))))
    (is (= (set bench/scenarios) (set (keys (:scenarios s)))))
    (doseq [kind bench/scenarios
            :let [sc (get-in s [:scenarios kind])]]
      (is (= (set (map :arm bench/arms)) (set (keys (:arms sc)))))
      (is (true? (every? true? (vals (:checks sc)))))
      (is (true? (get-in sc [:latency :within-budget?])))
      (doseq [arm (map :arm (rest bench/arms))]
        (is (number? (get-in sc [:contrasts arm :mean]))))
      (is (pos? (double (get-in sc [:arms :hierarchical
                                    :mean-inference-free-energy])))))))

(deftest historical-stage4-recorded-artifact-roundtrip
  (let [path "bench/results/hierarchical-inference/summary.edn"
        text (slurp path)
        s (edn/read-string text)]
    (is (= text (str (canon/canonical-edn s) "\n"))
        "pre-cutover Stage 4 artifact stays canonical and unchanged")
    (is (= 1 (:schema-version s)))
    (is (= :hierarchical-inference-mode (:benchmark s)))
    (is (= bench/seeds (:seeds s)))
    (is (= historical-stage4-arms (vec (:arms s))))
    (is (= (set historical-stage4-scenarios) (set (keys (:scenarios s)))))
    (is (true? (:held-out-seeds s)))
    (doseq [kind historical-stage4-scenarios]
      (let [{:keys [arms contrasts]} (get-in s [:scenarios kind])]
        (is (= (set historical-stage4-arms) (set (keys arms))))
        (doseq [arm historical-stage4-arms]
          (let [a (get arms arm)]
            (is (map? a) (str kind " " arm))
            (is (number? (:mean-reward a)))
            (is (<= 0.0 (double (:success-rate a)) 1.0))
            (is (= bench/seeds (vec (sort (keys (:per-seed a))))))
            (is (map? (:latency a)))
            (is (map? (:learning-diagnostics a)))))
        (doseq [arm (remove #{:hierarchical} historical-stage4-arms)]
          (is (number? (get-in contrasts [arm :mean]))))
        (testing (str kind " pre-cutover hierarchical path telemetry")
          (is (pos? (double (get-in arms [:hierarchical
                                          :mean-inference-free-energy]))))
          (is (zero? (double (get-in arms [:legacy-hierarchy
                                           :mean-inference-free-energy])))))))))


(deftest learning-canary-reports-model-and-action-deltas
  (let [s (bench/run-all {:seeds [11] :episodes 2
                          :arms (take 2 bench/arms)
                          :scenarios [:wide_multiroom]})
        learned (get-in s [:scenarios :wide_multiroom :arms :hierarchical
                           :learning-canary])
        frozen (get-in s [:scenarios :wide_multiroom :arms :frozen-hierarchical
                          :learning-canary])]
    (is (seq learned))
    (is (seq frozen))
    (doseq [row (concat learned frozen)]
      (is (contains? row :log-g-before))
      (is (contains? row :log-g-after))
      (is (contains? row :coupling-counts-before))
      (is (contains? row :coupling-counts-after))
      (is (contains? row :emission-evidence-before))
      (is (contains? row :emission-evidence-after))
      (is (contains? row :action-posterior-before))
      (is (contains? row :action-posterior-after)))
    (is (some :log-g-changed? learned)
        "learning changes the empirical coupling model")
    (is (some #(pos? (double (:coupling-learning-delta %))) learned)
        "learning adds evidence beyond structural coupling seeds")
    (is (some #(pos? (double (:emission-evidence-delta %))) learned)
        "learning accumulates emission evidence")
    (is (some #(pos? (double (:action-posterior-delta %))) learned)
        "the action posterior changes after experience")
    (is (every? #(zero? (double (:coupling-learning-delta %))) frozen)
        "frozen inference adds no evidence beyond structural coupling seeds")
    (is (every? #(zero? (double (:emission-evidence-delta %))) frozen)
        "frozen inference leaves emission evidence unchanged")))


(deftest nonstationary-canary-adapts-after-planted-flip
  (let [before ((var-get #'holon.bench.hierarchical-inference-scenarios/branches)
                :wide_multiroom 2 2 11 4)
        after (binding [holon.bench.hierarchical-inference-scenarios/*flip-after* 5]
                ((var-get #'holon.bench.hierarchical-inference-scenarios/branches)
                 :wide_multiroom 2 2 11 6))
        _ (is (not= before after))
        s (bench/run-all {:seeds [11] :episodes 2 :flip-after 5
                          :arms (take 2 bench/arms)
                          :scenarios [:wide_multiroom]})
        learned (get-in s [:scenarios :wide_multiroom :arms :hierarchical
                           :learning-canary])
        frozen (get-in s [:scenarios :wide_multiroom :arms :frozen-hierarchical
                          :learning-canary])]
    (is (some :log-g-changed? learned))
    (is (some #(pos? (double (:action-posterior-delta %))) learned))
    (is (every? #(zero? (double (:coupling-learning-delta %))) frozen))
    (is (every? #(zero? (double (:emission-evidence-delta %))) frozen))))
