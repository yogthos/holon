(ns holon.agent.inference-control-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchical-inference-control :as hcontrol]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-option-planning :as planning]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.inference-control :as ctrl]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(def A [:basin :a])
(def B [:basin :b])
(def C [:basin :c])

(defn- outcome-schema []
  (grounding/make-outcome-schema
   [{:id :energy :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- make-partition [m2b]
  (let [b2m (reduce-kv (fn [m micro basin]
                         (update m basin (fnil conj []) micro))
                       {} m2b)
        basins (into {} (for [[b ms] b2m]
                          [b {:id b :members (vec ms) :size (count ms)
                              :confidence 1.0}]))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency {} :portals {}
     :metrics {:n-micro (count m2b) :n-basins (count b2m)
               :micro-diameter 1 :basin-diameter 1
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition
     :canonical-order (canon/sort-canonical (keys m2b))}))

(defn- parent-level []
  (let [part (make-partition {:c0 A :c1 A :c2 B :c3 B})
        cfg (h/merge-config {:prior 1.0 :forget 1.0})
        model (-> (sm/make-model
                   {:outcomes 1 :states [A B] :prior 1.0 :forget 1.0})
                  (sm/set-local-options A [B])
                  (sm/set-local-options B [A])
                  (sm/update-portal A B :c2)
                  (sm/update-portal A B :c2)
                  (sm/update-portal A B :c3))]
    {:basin-map part :semimarkov model :config cfg
     :current {:basin A}}))

(deftest perceptual-prior-and-goal-seed-are-separate-channels
  (let [p (parent-level)
        g (ctrl/perceptual-prior (:basin-map p)
                                 {:c0 3.0 :c1 1.0 :c2 0.0 :c3 0.0})
        g0 (ctrl/perceptual-prior (:basin-map p))
        part (:basin-map p)
        pA A
        pB B
        stay (ctrl/subgoal-seed p {:kind :stay :target A} g {})
        reach (ctrl/subgoal-seed p {:kind :reach :target B} g
                                 {:target-weight 2.0 :portal-weight 1.0})
        reach2 (ctrl/subgoal-seed p {:kind :reach :target B} g
                                  {:target-weight 1.0 :portal-weight 3.0})]
    (is (= {:c0 0.75 :c1 0.25} (get g A)))
    (is (= {:c2 0.5 :c3 0.5} (get g B)))
    (is (= {:c0 0.5 :c1 0.5} (get g0 A)))
    (is (= {:c2 0.5 :c3 0.5} (get g0 B)))
    (is (= {:c0 0.75 :c1 0.25} stay)
        "stay seed is the empirical child prior of the current parent")
    (is (= g (ctrl/perceptual-prior (:basin-map p)
                                    {:c0 3.0 :c1 1.0 :c2 0.0 :c3 0.0}))
        "perceptual prior unchanged by control options")
    (is (approx? (/ 5.0 3.0) (get reach :c2) 1e-12))
    (is (approx? (/ 4.0 3.0) (get reach :c3) 1e-12))
    (is (not (contains? reach :c0))
        "target basin children only; source basin children excluded")
    (is (not= reach reach2) "control weights change goal projection only")
    (is (approx? 2.5 (get reach2 :c2) 1e-12))
    (is (approx? 1.5 (get reach2 :c3) 1e-12))
    (is (= g (ctrl/perceptual-prior (:basin-map p)
                                    {:c0 3.0 :c1 1.0 :c2 0.0 :c3 0.0})))
    (testing "invalid weights and missing option targets rejected"
      (is (thrown? Exception
                   (ctrl/subgoal-seed p {:kind :reach :target B} g
                                      {:target-weight -1.0})))
      (is (thrown? Exception
                   (ctrl/subgoal-seed p {:kind :reach :target nil} g {}))))))

(defn- chain-level []
  (let [m2b {:s0 A :s1 B :s2 C}
        part (make-partition m2b)
        cfg (h/merge-config {:prior 1.0 :forget 1.0})
        lvl (levels/make-relational-level 1 part
                                         {:config cfg
                                          :outcome-schema (outcome-schema)})]
    (assoc lvl :current (assoc (:current lvl) :basin A)
               :semimarkov
               (-> (:semimarkov lvl)
                   (sm/set-local-options A [B])
                   (sm/set-local-options B [C])
                   (sm/set-local-options C [B])
                   (sm/observe-option A (sm/reach-option-id A B) B 0 1)
                   (sm/observe-option A (sm/reach-option-id A B) B 0 1)
                   (sm/observe-option B (sm/reach-option-id B C) C 0 1)
                   (sm/observe-option B (sm/stay-option-id B) B 0 1)
                   (sm/observe-option C (sm/stay-option-id C) C 0 1)))))

(deftest empirical-rows-and-bounded-bellman-goal-diffusion
  (let [lvl (chain-level)
        rows (ctrl/empirical-rows lvl)
        V0 {C 1.0}
        v0 (ctrl/diffuse-subgoal V0 rows {:steps 0 :decay 0.85})
        v1 (ctrl/diffuse-subgoal V0 rows {:steps 1 :decay 0.85})
        v2 (ctrl/diffuse-subgoal V0 rows {:steps 2 :decay 0.85})
        v6 (ctrl/diffuse-subgoal V0 rows {:steps 6 :decay 0.85})
        looped (ctrl/diffuse-subgoal {C 1.0}
                                     {A {A 1.0} B {B 1.0} C {C 1.0}}
                                     {:steps 20 :decay 0.85})]
    (is (= {C 1.0} v0))
    (is (not (contains? v1 A)))
    (is (approx? 0.85 (get v1 B) 1e-12)
        "one option leads there for sure, and that the other one stays takes nothing from it")
    (is (pos? (double (get v2 A))))
    (is (<= (apply max (vals v6)) (+ 1.0 1e-12))
        "Bellman-max diffusion never exceeds initial potential bound")
    (is (<= (double (get v6 A)) (double (get v6 B)))
        "potential decays backward from target across empirical rows")
    (is (pos? (double (get v6 A))))
    (is (approx? 1.0 (get looped C) 1e-12))
    (is (<= (apply max (vals looped)) (+ 1.0 1e-12))
        "self-looping high-dwell states cannot inflate potential")))

(deftest control-precision-formula-and-threat-gates
  (let [base {:pi 2.0 :u-plan 0.25
              :drive-features {:needs {} :total-drive 0.0}
              :uncertainty 0.0 :floor-proximity 0.0
              :recovery-velocity 0.0}
        normal (ctrl/control-precision base)
        uncertain (ctrl/control-precision (assoc base :u-plan 1.0))
        shocked (ctrl/control-precision
                 (assoc base :shock? true
                        :config {:shock-gate 0.1}))
        slowing (ctrl/control-precision
                 (assoc base :recovery-velocity -0.5))
        recovering (ctrl/control-precision
                    (assoc base :recovery-velocity 0.5))
        floor-veto (ctrl/control-precision
                    (assoc base :floor-proximity 1.5
                           :option-kind :reach
                           :config {:top-down {:floor-cap 1.0
                                               :escape-drive-floor 0.5}}))
        high-drive-stay (ctrl/control-precision
                         (assoc base :drive-features {:needs {} :total-drive 2.0})
                         )
        high-drive-reach (ctrl/control-precision
                          (assoc base :drive-features {:needs {} :total-drive 2.0}
                                 :option-kind :reach
                                 :config {:top-down {:escape-drive-floor 0.5}}))]
    (is (approx? 1.5 (double (:precision normal)) 1e-12)
        "Pi_ctrl = Pi*(1-u_plan)*g_safe")
    (is (approx? 1.0 (double (:g-safe normal)) 1e-12))
    (is (approx? 0.0 (double (:precision uncertain)) 1e-12))
    (is (approx? 0.15 (double (:precision shocked)) 1e-12)
        "shock drops control precision through g_safe")
    (is (approx? 0.75 (double (:precision slowing)) 1e-12)
        "negative recovery velocity attenuates control precision")
    (is (approx? 1.5 (double (:precision recovering)) 1e-12)
        "positive recovery velocity does not attenuate")
    (is (approx? 0.0 (double (:precision floor-veto)) 1e-12)
        "floor-proximity hard veto holds even for reach escape")
    (is (approx? 0.0 (double (:precision high-drive-stay)) 1e-12))
    (is (approx? 0.75 (double (:precision high-drive-reach)) 1e-12)
        "reach escape floor preserves reach control under high drive while
        hard floor/urgency/surprise gates stay strict")
    (is (thrown? Exception (ctrl/control-precision (assoc base :u-plan 1.2))))
    (is (thrown? Exception (ctrl/control-precision (assoc base :pi -1.0))))
    (is (thrown? Exception
                 (ctrl/control-precision
                  (assoc base :recovery-velocity Double/NaN))))))

(deftest uncertainty-maps-to-surprise-veto
  (let [base {:pi 2.0 :u-plan 0.0 :drive-features {:needs {} :total-drive 0.0}
              :uncertainty 0.0 :floor-proximity 0.0
              :recovery-velocity 0.0}
        normal (ctrl/control-precision base)
        uncertain (ctrl/control-precision (assoc base :uncertainty 1.0))
        explicit (ctrl/control-precision (assoc base :surprise 1.0))]
    (is (approx? 2.0 (double (:precision normal)) 1e-12))
    (is (approx? (* 2.0 (Math/exp -1.0)) (double (:precision uncertain)) 1e-9)
        "uncertainty drives the surprise gate in control precision")
    (is (approx? (double (:precision uncertain))
                 (double (:precision explicit)) 1e-12))))

(deftest empirical-transition-rows-use-observed-counts-only
  (let [am0 (belief/make-action-model
             {:actions 2 :states 3 :outcomes 2 :prior 1.0 :forget 1.0})
        idx (fn [a s sp] (+ (* (+ (* (long a) 3) (long s)) 3) (long sp)))
        counts (-> (vec (repeat 18 0.0))
                   (assoc (idx 0 0 1) 3.0)
                   (assoc (idx 0 0 2) 1.0)
                   (assoc (idx 1 0 2) 1.0))
        am (assoc am0 :transition-counts counts)
        rows (hcontrol/transition-rows-with-context am [:s0 :s1 :s2] {})]
    (is (= [{1 0.75 2 0.25} {2 1.0}] (rows 0))
        "each action leads where it was seen to, without prior smearing")
    (is (= [{1 1.0} {1 1.0}] (rows 1))
        "unvisited state falls back to self loop, not uniform smearing")
    (is (= [{2 1.0} {2 1.0}] (rows 2)))))

(deftest flatten-potential-weights-by-learned-coupling
  (let [part {:micro->basin {:s0 :b0 :s1 :b0}
              :basin->micros {:b0 [:s0 :s1]}}
        hierarchy {:levels [{} {:basin-map part}]}
        inf {:level-ids [[:s0 :s1] [:b0]]
             :partitions [nil part]}
        model {:coupling-counts [{[0 0] 3.0 [0 1] 1.0}]}
        fp (var-get (resolve 'holon.agent.hierarchical-inference-control/flatten-potential))
        out (fp {:inf inf :model model :hierarchy hierarchy
                 :level-index 2 :V0 {:b0 1.0}})]
    (is (approx? 0.75 (double (get out :s0 0.0)) 1e-12))
    (is (approx? 0.25 (double (get out :s1 0.0)) 1e-12))))

(defn- two-action-model []
  (let [m0 (belief/make-action-model
            {:actions 2 :states 2 :outcomes 2 :prior 0.1 :forget 1.0})
        tc (vec (for [a (range 2) s (range 2) sp (range 2)]
                  (cond
                    (and (= a 0) (= s sp)) 1000.0
                    (and (= a 1) (= s 0) (= sp 1)) 1000.0
                    (and (= a 1) (= s 1) (= sp 1)) 1000.0
                    :else 0.0)))
        oc (vec (for [a (range 2) s (range 2) o (range 2)]
                  (* 1000.0 (if (and (= s 1) (= o 1)) 1.0 (if (zero? o) 1.0 0.0)))))]
    (-> m0
        (assoc :transition-counts tc :outcome-counts oc
               :observations 4000))))

(deftest soft-belief-goal-efe-integration
  (let [model (two-action-model)
        prefs [0.0 2.0]
        soft-q [0.6 0.4]
        goal (ctrl/efe-goal-opts {1 1.0} 0.5 {})
        goal-strong (ctrl/efe-goal-opts {1 1.0} 2.0 {})
        no-goal (ctrl/efe-goal-opts {1 1.0} 0.0 {})
        base {:state-belief soft-q :preferences prefs :horizon 2 :gamma 0.9
              :costs [0.0 0.0]}
        r0 (efe/rollout model (assoc base :state-belief [1.0 0.0]))
        r-soft (efe/rollout model base)
        r-plain (efe/rollout model base)
        r-goal (efe/rollout model (merge base goal))
        r-strong (efe/rollout model (merge base goal-strong))
        r-zero (efe/rollout model (merge base no-goal))]
    (is (= {:state-prior {1 1.0} :state-prior-precision 0.5} goal))
    (is (= soft-q (:state-belief r-soft))
        "soft inferred q0 is accepted by EFE rollout")
    (is (= [1.0 0.0] (:state-belief r0)))
    (is (= 1 (:chosen r-goal)))
    (is (= 1 (:chosen r-strong)))
    (is (not= (:scores r-goal) (:scores r-zero)))
    (is (< (double (get-in r-goal [:candidate-scores 1 :terms :top-down]))
           (double (get-in r-zero [:candidate-scores 1 :terms :top-down])))
        "positive goal potential lowers EFE through negative top-down term")
    (is (< (double (get-in r-strong [:candidate-scores 1 :terms :top-down]))
           (double (get-in r-goal [:candidate-scores 1 :terms :top-down])))
        "control precision scales goal projection influence")
    (is (= (:scores r-zero) (:scores r-plain))
        "zero control precision leaves planning identical to no goal")
    (testing "anti-dwell and sojourn options remain available with goal opts"
      (let [r-ad (efe/rollout model
                              (merge base goal
                                     {:anti-dwell-weight 1.0
                                      :anti-dwell-drive 0.8
                                      :anti-dwell-scale 0.2}))]
        (is (= 1 (:chosen r-ad)))
        (is (number? (get-in r-ad [:candidate-scores 1 :terms :anti-dwell])))))
    (testing "invalid control precision rejected"
      (is (thrown? Exception (ctrl/efe-goal-opts {1 1.0} -0.1 {})))
      (is (thrown? Exception (ctrl/efe-goal-opts {1 1.0} Double/NaN {}))))))

(defn- simple-level [counts]
  (let [part (make-partition {:s0 A :s1 B})
        cfg (h/merge-config {:prior 1.0 :forget 1.0
                             :level-horizon 2 :level-gamma 1.0
                             :level-beam-width 4
                             :option-exploration-weight 0.0})
        lvl (levels/make-relational-level 1 part
                                         {:config cfg
                                          :outcome-schema (outcome-schema)})
        model (-> (:semimarkov lvl)
                  (sm/set-local-options A [B])
                  (sm/set-local-options B [A]))
        model (reduce (fn [m [[state oid next outcome] n]]
                        (reduce (fn [m _]
                                  (sm/observe-option m state oid next outcome 1))
                                m (range (long n))))
                      model counts)]
    (assoc lvl :config cfg :current (assoc (:current lvl) :basin A)
               :semimarkov model)))

(deftest soft-continuation-option-rollout-and-one-hot-compatibility
  (let [det-counts [[[A (sm/reach-option-id A B) B 0] 20]
                    [[A (sm/stay-option-id A) A 0] 20]
                    [[B (sm/reach-option-id B A) A 2] 20]
                    [[B (sm/stay-option-id B) B 2] 20]]
        det (simple-level det-counts)
        ctx {:preferences [0.0 0.0 4.0]
             :drive-features {:needs {} :total-drive 0.0}
             :uncertainty 0.0}
        legacy (planning/option-rollout det ctx (:config det)
                                        (planner/available-option-ids det A))
        one-hot (planning/option-rollout
                 det (assoc ctx :inferred-belief {A 1.0})
                 (:config det) (planner/available-option-ids det A))
        soft-det (planning/option-rollout
                  det (assoc ctx :inferred-belief {A 0.75 B 0.25})
                  (:config det) (planner/available-option-ids det A))]
    (is (= (:scores legacy) (:scores one-hot))
        "one-hot inferred belief is bit-compatible with legacy rollout")
    (is (= (:chosen legacy) (:chosen one-hot)))
    (is (= (:trace (get-in legacy [:candidate-scores (:chosen legacy)]))
           (:trace (get-in one-hot [:candidate-scores (:chosen one-hot)]))))
    (is (map? (:scores soft-det)))
    (is (= 2 (count (:scores soft-det))))
    (testing "soft inferred belief q_l changes expected option scores"
      (let [prob-counts [[[A (sm/reach-option-id A B) B 0] 20]
                         [[A (sm/reach-option-id A B) A 0] 20]
                         [[A (sm/stay-option-id A) A 0] 20]
                         [[B (sm/reach-option-id B A) A 2] 20]
                         [[B (sm/stay-option-id B) B 2] 20]]
            prob (simple-level prob-counts)
            legacy-p (planning/option-rollout
                      prob ctx (:config prob)
                      (planner/available-option-ids prob A))
            one-hot-p (planning/option-rollout
                       prob (assoc ctx :inferred-belief {A 1.0})
                       (:config prob)
                       (planner/available-option-ids prob A))
            soft-p (planning/option-rollout
                    prob (assoc ctx :inferred-belief {A 0.75 B 0.25})
                    (:config prob)
                    (planner/available-option-ids prob A))]
        (is (= (:scores legacy-p) (:scores one-hot-p)))
        (is (not= (:scores legacy-p) (:scores soft-p))
            "soft q_l weights option scores across inferred basins")
        (is (= [0.75 0.25] (:state-belief soft-p)))))))
