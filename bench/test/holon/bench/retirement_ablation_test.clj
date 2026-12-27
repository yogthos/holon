(ns holon.bench.retirement-ablation-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.decision-fusion :as fusion]
            [holon.agent.habitual :as habitual]
            [holon.agent.skill :as skill]
            [holon.bench.hierarchical-inference :as hi]
            [holon.bench.retirement-ablation :as ablation]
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
  {:seeds [31 32] :episodes 1 :scenarios [:multi_room_sparse]
   :arms [(first ablation/arms)
          (nth ablation/arms 3)
          (nth ablation/arms 5)
          (nth ablation/arms 7)]})

(deftest retirement-ablation-deterministic-and-shaped
  (let [s1 (ablation/run-all (small-opts))
        s2 (ablation/run-all (small-opts))
        arms (mapv :arm (:arms (small-opts)))
        sc (get-in s1 [:scenarios :multi_room_sparse])]
    (is (= (strip-latency s1) (strip-latency s2)))
    (is (= :post-cutover-retirement (:benchmark s1)))
    (is (= [31 32] (:seeds s1)))
    (is (= arms (:arms s1)))
    (is (= (set arms) (set (keys (:arms sc)))))
    (is (true? (every? true? (vals (:checks sc)))))
    (doseq [arm (remove #{:hierarchical} arms)]
      (is (number? (get-in sc [:contrasts arm :mean])))
      (is (number? (get-in s1 [:aggregate-contrasts arm :mean]))))))

(defn- calls-in
  "How often each loop :learns in `arm`, and how often it :says something, which
  is to prefer an action in a decision where it has weight."
  [arm]
  (let [calls (atom {})
        call! #(swap! calls update-in % (fnil inc 0))
        counted (fn [what f] (fn [& args] (call! what) (apply f args)))
        weigh fusion/log-linear-weights
        distill habitual/distill]
    (with-redefs [fusion/log-linear-weights
                  (fn [settings props scores]
                    (let [weights (weigh settings props scores)]
                      (doseq [[slot by-action] scores
                              :when (and (pos? (double (weights slot 0.0)))
                                         (apply not= (vals by-action)))]
                        (call! [:says slot]))
                      weights))
                  habitual/learn (counted [:learns :habitual] habitual/learn)
                  arbiter/observe (counted [:learns :arbiter] arbiter/observe)
                  skill/observe! (counted [:learns :skill] skill/observe!)
                  habitual/distill (fn [habit & args]
                                     (let [learned (apply distill habit args)]
                                       (when (not= (:distill-step habit) (:distill-step learned))
                                         (call! [:learns :choices]))
                                       learned))]
      (hi/run-matrix {:arms [arm] :seeds [(first ablation/seeds)]
                      :episodes ablation/episodes :scenarios ablation/scenarios}))
    @calls))

(def ^:private loops
  "What learns in each arm, and what has no say in its decisions."
  {:hierarchical [#{:habitual :arbiter :skill} #{}]
   :frozen-hierarchical [#{} #{:habitual :arbiter :skill}]
   :random-exploration [#{} #{:efe :habitual :arbiter :skill}]
   :no-habit-prior [#{:habitual :arbiter :skill} #{:habitual}]
   :no-arbiter [#{:habitual :skill} #{:arbiter}]
   :no-skill-influence [#{:habitual :arbiter :skill} #{:skill}]
   :no-skill-loop [#{:habitual :arbiter} #{:skill}]
   :posterior-distill [#{:habitual :arbiter :skill :choices} #{}]})

(deftest each-arm-changes-what-runs
  (is (= (set (keys loops)) (set (map :arm ablation/arms))))
  (is (apply distinct? (vals loops)))
  (doseq [{:keys [arm] :as config} ablation/arms
          :let [{:keys [learns says] :as calls} (calls-in config)
                [learning silent] (loops arm)]]
    (testing arm
      (is (= learning (set (keys learns))) (pr-str calls))
      (is (empty? (select-keys says silent)) (pr-str calls))
      (when (= :hierarchical arm)
        (is (= #{:efe :habitual :arbiter :skill} (set (keys says))) (pr-str calls))))))

(deftest retirement-recorded-artifact-roundtrip
  (let [path "bench/results/retirement-ablation/summary.edn"
        text (slurp path)
        s (edn/read-string text)]
    (is (= text (str (canon/canonical-edn s) "\n")))
    (is (= :post-cutover-retirement (:benchmark s)))
    (is (= ablation/seeds (:seeds s)))
    (is (= (mapv :arm ablation/arms) (vec (:arms s))))
    (is (= (set ablation/scenarios) (set (keys (:scenarios s)))))
    (doseq [kind ablation/scenarios
            :let [sc (get-in s [:scenarios kind])
                  free-energy (double (get-in sc [:arms :hierarchical
                                                  :mean-inference-free-energy]))]]
      (is (true? (every? true? (vals (:checks sc)))))
      (doseq [arm (remove #{:hierarchical} (map :arm ablation/arms))]
        (is (number? (get-in sc [:contrasts arm :mean]))))
      (is (not (zero? free-energy)))
      ;; the name of a state counts relative to a guess among all of them
      (is (< (- (Math/log (count (get-in sc [:config :states])))) free-energy)))
    (doseq [arm (remove #{:hierarchical} (map :arm ablation/arms))]
      (is (number? (get-in s [:aggregate-contrasts arm :mean]))))))
