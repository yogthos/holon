(ns holon.architecture-n4o-s4-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.inference-policy :as policy]
            [holon.sensorimotor :as sm]
            [holon.columns.checkpoint :as ck]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- motor-tm []
  (let [params {:column-count 4 :cells-per-column 1 :min-threshold 1
                :activation-threshold 1 :reduced-basal-threshold 1
                :sample-size 4 :initial-permanence 0.5
                :connected-permanence 0.4 :permanence-increment 0.1
                :permanence-decrement 0.02 :apical-min-threshold 1
                :apical-activation-threshold 1 :apical-input-size 8
                :action-input-size 2 :seed 42 :use-apical-tiebreak true}
        A [0] B [1] C [2]
        g1 [0 1] g2 [4 5]
        epoch (fn [m action target g]
                (let [m (tm/reset m)
                      m (tm/activate-step
                         m {:active-columns A :action-sdr nil :learn? true})
                      m (tm/depolarize-step
                         m {:action-sdr action :apical-input g :learn? true})
                      m (tm/activate-step
                         m {:active-columns target :action-sdr action :learn? true})
                      m (tm/depolarize-step
                         m {:action-sdr action :apical-input g :learn? true})]
                  m))
        train (fn [m action target g]
                (reduce (fn [m _] (epoch m action target g)) m (range 8)))
        trained (-> (tm/sequence-memory params)
                    (train [0] B g1)
                    (train [1] C g2))
        m (tm/reset trained)]
    (tm/activate-step m {:active-columns A :action-sdr nil :learn? false})))

(defn- tm-state-key [m]
  (let [enc (ck/encode-tm m)]
    {:meta (:meta enc) :data (vec (:data enc))
     :rng (long (rng/state (:rng m)))
     :gen (vec (:gen-cell m))
     :lru (long (:lru-step m))
     :conn-gen [(vec (:gen-cell (:basal m)))
                (vec (:gen-cell (:apical m)))]
     :activity [(vec (:active-cells m)) (vec (:winner-cells m))
                (vec (:predicted-cells m)) (vec (:predicted-active-cells m))]}))

(deftest tm-score-action-sdrs-counterfactual-apical-match
  (let [m (motor-tm)
        g1 [0 1]
        g2 [4 5]
        actions {0 [0] 1 [1]}
        s1 (tm/score-action-sdrs m actions {:apical-input g1})
        s2 (tm/score-action-sdrs m actions {:apical-input g2})
        s1b (tm/score-action-sdrs m actions {:apical-input g1})]
    (is (= #{0 1} (set (keys s1))))
    (is (every? number? (vals s1)))
    (is (> (double (get s1 0)) (double (get s1 1)))
        "action 0 matches the apical goal-depolarized cells")
    (is (> (double (get s2 1)) (double (get s2 0)))
        "action 1 matches the alternate apical goal")
    (is (= s1 s1b) "counterfactual scoring is deterministic"))
  (testing "read-only inference leaves TM, connections and RNG untouched"
    (let [m (motor-tm)
          before (tm-state-key m)
          _ (tm/score-action-sdrs m {0 [0] 1 [1]} {:apical-input [0 1]})
          after (tm-state-key m)]
      (is (= before after))
      (is (= [1] (vec (:gen-cell m)))
          "inference does not invalidate or bump the generation cell"))
    (let [m (motor-tm)
          enc-before (ck/encode-tm m)
          _ (tm/score-action-sdrs m {0 [0] 1 [1]} {:apical-input [0 1]})
          enc-after (ck/encode-tm m)]
      (is (= [(:meta enc-before) (vec (:data enc-before))]
             [(:meta enc-after) (vec (:data enc-after))])
          "TM checkpoint snapshot identity is preserved"))))


(defn- large-apical-tm []
  (let [n 120
        params {:column-count n :cells-per-column 1 :min-threshold 1
                :activation-threshold 1 :reduced-basal-threshold 1
                :sample-size 4 :initial-permanence 0.5
                :connected-permanence 0.4 :permanence-increment 0.1
                :permanence-decrement 0.02 :basal-predicted-segment-decrement 0.0
                :apical-predicted-segment-decrement 0.0 :apical-min-threshold 1
                :apical-activation-threshold 1 :apical-input-size 8
                :action-input-size 2 :seed 42 :use-apical-tiebreak true}
        g1 [0 1]
        m1 (tm/activate-step (tm/sequence-memory params)
                             {:active-columns [0] :action-sdr nil :learn? true})
        m2 (tm/depolarize-step m1 {:action-sdr [0] :apical-input g1 :learn? true})
        m3 (tm/activate-step m2 {:active-columns [1] :action-sdr [0] :learn? true})
        m4 (tm/depolarize-step m3 {:action-sdr [1] :apical-input g1 :learn? true})
        ;; from the same state, action 1 leads to a pattern of many columns
        mf (-> (tm/reset m4)
               (tm/activate-step {:active-columns [0] :action-sdr nil :learn? true})
               (tm/depolarize-step {:action-sdr [1] :apical-input g1 :learn? true})
               (tm/activate-step {:active-columns (vec (range 2 n))
                                  :action-sdr [1] :learn? true})
               (tm/depolarize-step {:action-sdr [1] :apical-input g1 :learn? true}))]
    (tm/reset mf)))

(deftest tm-action-score-is-not-diluted-by-large-apical-goal-set
  (let [m (-> (large-apical-tm)
              (tm/activate-step {:active-columns [0] :action-sdr nil :learn? false}))
        scores (tm/score-action-sdrs m {0 [0] 1 [1]} {:apical-input [0 1]})]
    (is (> (double (get scores 1)) (double (get scores 0)))
        (str "a larger correct match scores above the one-cell match: " scores))
    (is (= 0.5 (double (get scores 0)))
        "one correct cell for a one-column code, whatever the goal set's size")
    (is (> (double (get scores 1)) 0.99))))

(deftest runtime-tm-motor-proposal-opt-in-wiring
  (let [base (synthetic-opts)
        run (fn [extra-cfg]
              (rt/step (rt/make-runtime
                        (update base :config merge extra-cfg))))
        r-off (run {})
        r-false (run {:tm-motor-proposal? false})
        r-on (run {:tm-motor-proposal? true :tm-motor-weight 0.25})
        r-ll (run {:tm-motor-proposal? true :tm-motor-weight 0.25
                   :combine {:combination-mode :log-linear
                             :log-habitual-weight 0.5
                             :log-efe-precision 1.0
                             :log-prob-floor 1.0e-12}})]
    (testing "default-off preserves base telemetry and proposal shape"
      (is (not (contains? (:telemetry r-off) :tm-motor-proposal)))
      (is (not (contains? (:telemetry r-false) :tm-motor-proposal)))
      (is (not (contains? (get-in r-off [:decision :selection
                                         :proposal-scores])
                          :tm-motor)))
      (is (= (get-in r-off [:decision :selection :scores])
             (get-in r-false [:decision :selection :scores]))))
    (testing "enabled TM motor slot flows through decide/combine and telemetry"
      (let [sel (get-in r-on [:decision :selection])
            prop (get-in r-on [:decision :tm-motor-proposal])
            tel (:tm-motor-proposal (:telemetry r-on))]
        (is (map? prop))
        (is (contains? (:proposal-scores sel) :tm-motor))
        (is (contains? (:proposal-distributions sel) :tm-motor))
        (is (> (double (get-in sel [:weights :tm-motor])) 0.0))
        (is (map? tel))
        (is (= (:action prop) (:action tel)))
        (is (= 0 (long (:action prop)))
            "zero apical match scores tie-break deterministically")))
    (testing "log-linear combine accepts the generic TM motor slot"
      (let [sel (get-in r-ll [:decision :selection])]
        (is (= :log-linear (:combination-mode sel)))
        (is (contains? (:proposal-scores sel) :tm-motor))
        (is (> (double (get-in sel [:weights :tm-motor])) 0.0))
        (is (number? (:policy-complexity sel)))))))

(deftest what-is-recalled-tells-which-action-leads-there
  (let [likeliest (fn [recalled]
                    (:action (#'rt/tm-motor-proposal
                              {:tm-motor-proposal? true}
                              {:htm (motor-tm)
                               :hierarchy {:goal-ids (goals/empty-registry 64 4)}
                               :working-context {:recall-bits recalled}}
                              (sm/action-space [{:id :act :actions 2}] {:bits-per-action 1}) 2)))]
    ;; with an apical input of 8 bits these are the two goals it was trained with
    (is (= [0 1] (map likeliest [[4 5] [0 1]])))))

(deftest policy-posterior-keeps-action-vector-sdr-consistent
  (let [aspace (sm/action-space [{:id :act :actions 2}])
        encode (fn [a] (vec (sm/encode-action-sdr aspace [a])))
        out (policy/policy-posterior
             {:efe {:scores {0 -2.0 1 2.0} :uncertainty 0.0}
              :action-space aspace
              :combine {:log-habitual-weight 0.0
                        :log-efe-precision 1.0
                        :log-arbiter-precision 0.0
                        :log-skill-weight 0.0
                        :selection-mode :argmax}})]
    (is (= 1 (long (:action out))))
    (is (= [1] (:action-vector out)))
    (is (= (encode 1) (vec (:action-sdr out))))))

(deftest tm-combine-config-merges-log-linear-extra-weights
  (let [tm-combine (var-get (resolve 'holon.sensorimotor.runtime/tm-combine-config))
        cfg {:tm-motor-weight 0.25}
        defaults (tm-combine cfg {})
        custom (tm-combine
                cfg {:combination-mode :log-linear
                     :log-habitual-weight 0.5
                     :log-extra-weights {:foo 0.3}})]
    (is (= {:tm-motor 0.25} (:log-extra-weights defaults)))
    (is (= {:foo 0.3 :tm-motor 0.25}
           (:log-extra-weights custom)))
    (is (= :log-linear (:combination-mode custom)))
    (is (= 0.5 (:log-habitual-weight custom)))))
