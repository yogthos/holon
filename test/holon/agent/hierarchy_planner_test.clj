(ns holon.agent.hierarchy-planner-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-stage :as stage]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-7))

(defn- outcome-schema []
  (grounding/make-outcome-schema
   [{:id :energy :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- singleton-partition [micros basin-ids adjacency]
  (let [m2b (zipmap micros basin-ids)
        b2m (into {} (for [[m b] m2b] [b [m]]))
        basins (into {} (for [b basin-ids]
                          [b {:id b :members (get b2m b)
                              :size 1 :confidence 1.0}]))
        adj (into {} (for [b basin-ids] [b (set (get adjacency b #{}))]))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency adj :portals {}
     :metrics {:n-micro (count micros) :n-basins (count basin-ids)
               :micro-diameter (dec (count micros))
               :basin-diameter (dec (count basin-ids))
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition
     :canonical-order (canon/sort-canonical micros)}))

(def A [:basin :a])
(def B [:basin :b])
(def C [:basin :c])

(defn- three-basin-partition []
  (singleton-partition
   [:a :b :c] [A B C]
   {A #{B} B #{C} C #{B}}))

(defn- base-cfg [overrides]
  (h/merge-config
   (merge {:max-degree 8 :forget 1.0 :prior 1.0
           :level-horizon 3 :level-gamma 0.9 :level-beam-width 4
           :duration-discount-mode :expected
           :duration-cost-mode :mean
           :option-exploration-weight 0.0
           :top-down {:base-precision 1.0 :target-weight 1.0
                      :portal-weight 0.5 :critical-drive 0.75
                      :floor-cap 1.0 :urgency-scale 1.0
                      :surprise-scale 1.0 :margin-scale 1.0
                      :confidence-mode :margin-visits}}
          overrides)))

(defn- make-level [cfg]
  (let [cfg' (base-cfg cfg)
        lvl (levels/make-relational-level
             1 (three-basin-partition)
             {:config cfg'
              :outcome-schema (outcome-schema)})]
    (assoc lvl :config cfg' :current (assoc (:current lvl) :basin A))))

(defn- obs-n [model state oid next outcome n tau]
  (reduce (fn [m _] (sm/observe-option m state oid next outcome tau))
          model (range (long n))))

(defn- seed [level f]
  (update level :semimarkov f))

(defn- seed-multihop [level]
  (seed level
        (fn [m]
          (let [stayA (sm/stay-option-id A)
                stayB (sm/stay-option-id B)
                stayC (sm/stay-option-id C)
                rAB (sm/reach-option-id A B)
                rBC (sm/reach-option-id B C)]
            (-> m
                (obs-n A stayA A 0 20 1)
                (obs-n A rAB B 0 20 1)
                (obs-n B stayB B 0 20 1)
                (obs-n B rBC C 1 20 1)
                (obs-n C stayC C 2 20 1)
                (obs-n C (sm/reach-option-id C B) B 1 20 1))))))

(defn- ctx [prefs extra]
  (merge {:preferences prefs
          :drive-features {:needs {} :total-drive 0.0}
          :uncertainty 0.0}
         extra))

(deftest parent-topdown-projection-composes-with-inferred-belief
  (let [level (make-level {})
        coord {:config (:config level)
               :levels [level level
                        (assoc-in level [:cache :top-down]
                                  {:V {A 1.0} :precision 1.0})]}
        seen (atom nil)]
    (with-redefs [planner/project-for-level
                  (fn [td _]
                    (reset! seen td)
                    {:state-prior {0 1.0} :state-prior-precision 1.0})]
      (let [result ((var-get #'stage/merge-parent-opts)
                    {:inferred-beliefs {1 {A 0.25 B 0.75}}}
                    coord 1 level)]
        (is (some? @seen))
        (is (= {A 0.25 B 0.75} (:inferred-belief result)))
        (is (= {0 1.0} (:state-prior result)))))))

(deftest soft-belief-aligns-root-options-by-identity
  (let [level (seed-multihop (make-level {:level-horizon 2}))
        rAB (sm/reach-option-id A B)
        oids (planner/available-option-ids level A)
        idx (long (.indexOf (vec oids) rAB))
        result (planner/select-option
                level (ctx [0.0 0.0 4.0]
                           {:inferred-belief {A 0.5 B 0.5}})
                (:config level))]
    (is (= {A 1.0}
           (get-in result [:efe :candidate-scores idx :basin-weights]))
        "A→B is evaluated only where that option exists, not as B→C"))
  (let [level (seed-multihop (make-level {:level-horizon 2}))
        stay (sm/stay-option-id A)
        oids (planner/available-option-ids level A)
        idx (long (.indexOf (vec oids) stay))
        result (planner/select-option
                level (ctx [0.0 0.0 4.0]
                           {:inferred-belief {A 0.5 C 0.5}})
                (:config level))
        candidate (get-in result [:efe :candidate-scores idx])]
    (is (= {A 0.5 C 0.5} (:basin-weights candidate))
        "stay is aligned by policy role across basins")
    (is (> (double (get-in candidate [:terms :info-gain])) 0.0)
        "different basin outcome rows produce relational state information gain")))

(deftest a-belief-names-the-basins-it-is-about
  (let [level (seed-multihop (make-level {:level-horizon 2}))
        plan (fn [belief]
               (try (get-in (planner/select-option
                             level (ctx [0.0 0.0 4.0] {:inferred-belief belief})
                             (:config level))
                            [:efe :state-belief])
                    (catch Exception e (ex-message e))))]
    (is (= [0.25 0.0 0.75] (plan {A 0.25 C 0.75})))
    (is (= "inferred-belief must be a map by basin" (plan [0.25 0.0 0.75]))
        "by position it would pass for one about any other three basins")
    (is (= "inferred-belief key is not a level basin"
           (plan {A 0.25 [:basin :gone] 0.75})))))

;; Staying at A and at C was seen eight times each, always with the same outcome.
;; With a prior of 1 the need is [9 1 1]/11 at A and [1 9 1]/11 at C, and the
;; event [9 1]/10 and [1 9]/10. An agent that is at either with the same
;; probability learns from an outcome what is left of the entropy of both
;; together after that of each:
;;   need   0.9347698979 - 0.6001660732 = 0.3346038247
;; The need leaves 9 to 1 for one of them in 10 of 11 cases and 1 to 1 in the other
;; one. So the event tells beyond it
;;   10/11 * (0.4713934868 - 0.3250829734) + 1/11 * (0.6931471806 - 0.3250829734) = 0.1664699401

(defn- staying [schema at-a at-c belief]
  (let [cfg (base-cfg {:level-horizon 2})
        level (-> (levels/make-relational-level 1 (three-basin-partition) {:config cfg :outcome-schema schema})
                  (assoc :config cfg)
                  (assoc-in [:current :basin] A)
                  (seed #(-> % (obs-n A (sm/stay-option-id A) A at-a 8 1)
                             (obs-n C (sm/stay-option-id C) C at-c 8 1))))
        idx (.indexOf (vec (planner/available-option-ids level A)) (sm/stay-option-id A))]
    (get-in (planner/select-option level (ctx nil {:inferred-belief belief}) cfg)
            [:efe :candidate-scores (long idx)])))

(def hunger
  [{:id :energy :setpoint 1.0 :range [0.5 1.0] :weight 1.0 :exponent 1.0 :floor 0.1}])

(deftest every-modality-tells-an-agent-where-it-may-be
  (let [schema (grounding/make-outcome-schema hunger [:hit] {:factored? true :modality-weights {:event/hit 0.5}})
        at-a {:need/energy 0 :event/hit 0}
        at-c {:need/energy 1 :event/hit 1}
        at (partial staying schema at-a at-c)
        info #(get-in % [:terms :info-gain])
        both (at {A 0.5 C 0.5})]
    (testing "each what those before it have not told, whatever its weight"
      (is (approx= 0.5010737648 (info both)) "0.3346038247 + 0.1664699401")
      (is (approx= 0.3346038247 (get-in both [:terms :modality-terms :need/energy :info-gain])))
      (is (approx= 0.1664699401 (get-in both [:terms :modality-terms :event/hit :info-gain]))))
    (testing "and that counts in the score"
      (is (approx= (- (/ (+ (:efe (at {A 1.0})) (:efe (at {C 1.0}))) 2.0) 0.5010737648)
                   (:efe both))))
    (testing "nothing is left to tell once the place is known"
      (is (zero? (info (at {A 1.0})))))
    (testing "as much as with a table of states"
      (let [learn (fn [m s o] (nth (iterate #(belief/action-model-update % 0 s s o) m) 8))
            table (-> (belief/make-action-model {:actions 1 :states 2 :outcome-schema schema :prior 1.0 :forget 1.0})
                      (learn 0 at-a) (learn 1 at-c))
            step (efe/rollout table {:state-belief [0.5 0.5] :horizon 2 :open-loop? true
                                     :preferences {:need/energy [0.0 0.0 0.0] :event/hit [0.0 0.0]}})]
        (is (approx= (info both) (get-in step [:candidate-scores 0 :terms :info-gain])))))
    (testing "and as much as in a flat model, if there is one modality"
      (let [belief {A 0.5 C 0.5}]
        (is (approx= 0.3346038247 (info (staying (outcome-schema) 0 1 belief))))
        (is (approx= 0.3346038247
                     (info (staying (grounding/make-outcome-schema hunger [] {:factored? true})
                                    {:need/energy 0} {:need/energy 1} belief))))))))

(defn- candidate
  "What `level` says of the option `oid` at A, with `more` in the context."
  [level oid more]
  (get-in (planner/select-option level (ctx [0.0 0.0 4.0] more) (:config level))
          [:efe :candidate-scores (long (.indexOf (vec (planner/available-option-ids level A)) oid))]))

(deftest what-is-reached-from-several-basins-tells-which-it-was
  ;; To B it goes from A and from C, and what it pays differs.
  (let [level (seed-multihop (make-level {:level-horizon 2}))
        to-b (sm/reach-option-id A B)
        either (candidate level to-b {:inferred-belief {A 0.5 C 0.5}})
        from-a (candidate level to-b {:inferred-belief {A 1.0}})]
    (is (= {A 0.5 C 0.5} (:basin-weights either)))
    (is (= {A 1.0} (:basin-weights from-a)))
    (is (zero? (get-in from-a [:terms :info-gain])))
    (is (< 0.1 (get-in either [:terms :info-gain])))))

(deftest an-option-never-tried-draws-only-an-agent-that-learns
  (let [level (make-level {:level-horizon 2 :option-exploration-weight 1.0})
        to-b (sm/reach-option-id A B)]
    (doseq [belief [nil {:inferred-belief {A 0.5 C 0.5}}]
            :let [bonus #(get-in (candidate level to-b (merge belief %)) [:terms :intrinsic-bonus])]]
      (is (= 1.0 (bonus {})))
      (is (= 1.0 (bonus {:config {:learn? true}})))
      (is (= 0.0 (bonus {:config {:learn? false}}))))))

(deftest a-step-that-rests-on-nothing-tells-nothing-about-the-basin
  (let [level (seed-multihop (make-level {:level-horizon 2}))
        stay #(candidate % (sm/stay-option-id A) {:inferred-belief {A 0.5 C 0.5}})
        known (stay level)
        unknown (stay (assoc-in level [:semimarkov :observations] 0))]
    (is (= [false true] (map :fallback? [known unknown])))
    (is (pos? (get-in known [:terms :info-gain])))
    (is (zero? (get-in unknown [:terms :info-gain])))
    (is (approx= (:efe unknown) (+ (:efe known) (get-in known [:terms :info-gain]))))))

(deftest planner-multihop-planning-uses-actual-continuation-options
  (let [level (seed-multihop (make-level {:level-horizon 3}))
        res (planner/select-option level (ctx [0.0 0.0 4.0] {}) (:config level))
        rAB (sm/reach-option-id A B)
        oids (planner/available-option-ids level A)
        chosen-idx (long (get-in res [:efe :chosen]))
        cand (get-in res [:efe :candidate-scores chosen-idx])
        trace (:trace cand)
        model (:semimarkov level)]
    (is (= rAB (:option res)))
    (is (= rAB (nth oids chosen-idx)))
    (is (= :reach (:kind res)))
    (is (= B (:target res)))
    (is (= rAB (:option cand)))
    (is (= 3 (long (:rollout-depth cand))))
    (is (= [A B C] (mapv :state-id trace))
        "depth-3 trace visits the preferred-outcome basin through local options")
    (is (= [(sm/reach-option-id A B)
            (sm/reach-option-id B C)
            (sm/stay-option-id C)]
           (mapv :option trace)))
    (is (= [A B C] (:state-sequence cand)))
    (is (= [(sm/reach-option-id A B)
            (sm/reach-option-id B C)
            (sm/stay-option-id C)]
           (:option-sequence cand)))
    (doseq [[step state-id] (map vector trace [A B C])]
      (is (contains? (set (planner/available-option-ids level state-id))
                     (:option step))
          "every continuation step uses an option available in its basin"))
    (is (> (double (get-in trace [0 :terms :pragmatic-cost])) 3.8)
        "root immediate outcome remains unpreferred")
    (is (< (double (get-in trace [2 :terms :pragmatic-cost]))
           (double (get-in trace [0 :terms :pragmatic-cost])))
        "continuation reaches the preferred outcome basin")
    (is (contains? cand :terms))
    (is (contains? cand :step-terms))
    (is (= 3 (count (:step-terms cand))))
    (doseq [step trace]
      (is (number? (get-in step [:terms :transition-novelty])))
      (is (number? (get-in step [:terms :outcome-novelty])))
      (is (approx= (+ (double (get-in step [:terms :transition-novelty]))
                      (double (get-in step [:terms :outcome-novelty])))
                   (double (get-in step [:terms :parameter-novelty])))))))

(deftest planner-multihop-prefers-shorter-horizon-blindness-fixed
  (testing "horizon 2 cannot see three-step reward, horizon 3 can"
    (let [level2 (seed-multihop (make-level {:level-horizon 2}))
          res2 (planner/select-option level2 (ctx [0.0 0.0 4.0] {})
                                      (:config level2))
          level3 (seed-multihop (make-level {:level-horizon 3}))
          res3 (planner/select-option level3 (ctx [0.0 0.0 4.0] {})
                                      (:config level3))]
      (is (= 2 (count (get-in res2 [:efe :candidate-scores
                                     (get-in res2 [:efe :chosen])
                                     :trace]))))
      (is (= (sm/reach-option-id A B) (:option res3)))
      (is (not= (:option res2) (:option res3))
          "multi-hop value changes selection only when horizon reaches it"))))

(deftest planner-continuation-novelty-reflects-actual-destination-counts
  (let [rAB (sm/reach-option-id A B)
        stayB (sm/stay-option-id B)
        rBC (sm/reach-option-id B C)
        ;; B stayB heavily observed with preferred outcome -> low novelty
        level-vis (-> (make-level {:level-horizon 2})
                      (seed (fn [m]
                              (-> m
                                  (obs-n A (sm/stay-option-id A) A 0 10 1)
                                  (obs-n A rAB B 0 10 1)
                                  (obs-n B stayB B 2 100 1)
                                  (obs-n B rBC C 1 1 1)
                                  (obs-n C (sm/stay-option-id C) C 0 1 1)))))
        res-vis (planner/select-option level-vis (ctx [0.0 0.0 4.0] {})
                                       (:config level-vis))
        cand-vis (get-in res-vis [:efe :candidate-scores
                                  (get-in res-vis [:efe :chosen])])
        step-b (get-in cand-vis [:trace 1])
        nov-vis (double (get-in step-b [:terms :parameter-novelty]))
        ;; B stayB observed bad outcome; unvisited B reachC chosen for high
        ;; novelty/prior; its novelty must be clearly higher
        level-unv (-> (make-level {:level-horizon 2})
                      (seed (fn [m]
                              (-> m
                                  (obs-n A (sm/stay-option-id A) A 0 10 1)
                                  (obs-n A rAB B 0 10 1)
                                  (obs-n B stayB B 0 100 1)
                                  (obs-n C (sm/stay-option-id C) C 2 10 1)
                                  (obs-n C (sm/reach-option-id C B) B 1 10 1)))))
        ;; Option rBC exists from adjacency but has zero observed rows.
        res-unv (planner/select-option level-unv (ctx [0.0 0.0 4.0] {})
                                       (:config level-unv))
        cand-unv (get-in res-unv [:efe :candidate-scores
                                  (get-in res-unv [:efe :chosen])])
        step-b2 (get-in cand-unv [:trace 1])
        nov-unv (double (get-in step-b2 [:terms :parameter-novelty]))]
    (is (= B (:state-id step-b)))
    (is (= stayB (:option step-b)))
    (is (< nov-vis 0.15) "visited destination basin novelty is small")
    (is (= B (:state-id step-b2)))
    (is (= rBC (:option step-b2))
        "continuation may choose an unvisited option available in B")
    (is (> nov-unv (+ nov-vis 0.2))
        "unvisited continuation option keeps high parameter novelty")))

(deftest planner-continuation-uses-actual-duration-node
  (let [rAB (sm/reach-option-id A B)
        rBC (sm/reach-option-id B C)
        stayB (sm/stay-option-id B)
        level (-> (make-level {:level-horizon 2})
                  (seed (fn [m]
                          (-> m
                              (obs-n A (sm/stay-option-id A) A 0 10 1)
                              (obs-n A rAB B 0 10 1)
                              (obs-n B stayB B 0 10 1)
                              ;; long B->C duration tau 5 observed many times
                              (obs-n B rBC C 2 10 5)
                              (obs-n C (sm/stay-option-id C) C 2 10 1)))))
        res (planner/select-option level (ctx [0.0 0.0 4.0] {})
                                   (:config level))
        cand (get-in res [:efe :candidate-scores
                          (get-in res [:efe :chosen])])
        step-b (get-in cand [:trace 1])
        node (sm/duration-node (:semimarkov level) B rBC)
        expected (sm/duration-predictive-mean node)]
    (is (= B (:state-id step-b)))
    (is (= rBC (:option step-b)))
    (is (approx= expected (get-in step-b [:terms :expected-duration])))
    (is (> (double (get-in step-b [:terms :expected-duration])) 4.0)
        "continuation duration is not the default prior mean")
    (is (approx= (sm/duration-discount node 0.9 :expected)
                 (get-in step-b [:terms :duration-discount])))))

(deftest planner-option-action-model-is-state-dependent-and-sparse
  (let [level (seed-multihop (make-level {:level-horizon 3}))
        model (planner/option-action-model level A
                                          (planner/available-option-ids level A))
        row-bc (get-in model [:option-rows [B (sm/reach-option-id B C)]])
        row-ab (get-in model [:option-rows [A (sm/reach-option-id A B)]])]
    (is (= :hierarchy-option-planning-model (:type model)))
    (is (= 3 (:states model)))
    (is (= [A B C] (:basins model)))
    (is (= (planner/available-option-ids level A) (:root-options model)))
    (is (= A (:root-basin model)))
    (is (= 20.0 (get-in row-ab [:transition-counts 1]))
        "A reach B stores real transition count to basin B")
    (is (= 20.0 (get-in row-bc [:transition-counts 2]))
        "continuation B reach C stores real count to basin C")
    (is (= 20.0 (get-in row-bc [:outcome-counts 1]))
        "continuation basin outcome counts are not zeroed")
    (is (pos? (long (get-in row-bc [:duration :observations]))))
    (is (= (set (keys (:state-options model))) #{A B C})
        "all basins expose their own local options")))

;; What one option shows in one basin was never seen, all else is as good as known. All
;; three outcomes being as likely, that teaches ln 3 - 5/6 = 0.2652789553 nats. After
;; one more the next has the chances 1/2, 1/4 and 1/4 and teaches 1.0397207708 - 5/6 =
;; 0.2063874375, and after two of them it is
;; (0.9502705392 + 1.0549201679) / 2 - 5/6 = 0.1692620202.
(deftest what-is-left-to-learn-of-an-option-gets-less-with-every-try
  (doseq [[where here there] [["to and fro between two rooms" [:basin :a] [:basin :b]]
                              ["adding one, from even numbers to odd ones and back" [:numbers :even] [:numbers :odd]]]
          :let [there-and-back (sm/reach-option-id here there)
                again (sm/stay-option-id here)]
          [oid leads-to horizon learned] [[there-and-back there 2 0.2652789553]
                                          [there-and-back there 3 0.4716663928]
                                          [again here 2 0.4716663928]
                                          [again here 3 0.6409284131]]
          :let [cfg (base-cfg {:level-horizon horizon :level-gamma 1.0})
                level (levels/make-relational-level
                       1 (singleton-partition [:x :y] [here there] {here #{there} there #{here}})
                       {:config cfg :outcome-schema (outcome-schema)})
                known (fn [m [state option next]]
                        (-> m (assoc-in [:transition-counts [state option]] {next 1.0e9})
                            (assoc-in [:outcome-counts [state option]] {0 1.0e9 1 1.0e9 2 1.0e9})))
                level (-> (assoc level :config cfg :current (assoc (:current level) :basin here))
                          (seed (fn [m]
                                  (-> (reduce known m [[here again here] [here there-and-back there]
                                                       [there (sm/stay-option-id there) there]
                                                       [there (sm/reach-option-id there here) here]])
                                      (assoc-in [:transition-counts [here oid]] {leads-to 1.0e9})
                                      (update :outcome-counts dissoc [here oid])
                                      (assoc :observations 1000)))))
                idx (.indexOf (vec (planner/available-option-ids level here)) oid)
                {:keys [efe trace]} (get-in (planner/select-option level (ctx [0.0 0.0 0.0] {}) cfg)
                                            [:efe :candidate-scores (long idx)])]]
    (testing (str where ", " horizon " steps")
      (is (< (Math/abs (- (- (* horizon (Math/log 3.0)) learned) efe)) 1.0e-6))
      (is (< (Math/abs (- learned (reduce + (map #(get-in % [:terms :parameter-novelty]) trace)))) 1.0e-6)
          "and the trace shows it where it is counted"))))

(deftest planner-single-basin-horizon-parity-with-efe
  (let [part (singleton-partition [:a] [A] {})
        cfg (base-cfg {:level-horizon 2})
        lvl (levels/make-relational-level
             1 part {:config cfg :outcome-schema (outcome-schema)})
        lvl (assoc lvl :config cfg :current (assoc (:current lvl) :basin A))
        lvl (seed lvl (fn [m]
                        (obs-n m A (sm/stay-option-id A) A 2 10 2)))
        res (planner/select-option lvl (ctx [0.0 0.0 4.0] {}) cfg)
        m (:semimarkov lvl)
        node (sm/duration-node m A (sm/stay-option-id A))
        am {:schema-version 1 :type :action-model :actions 1 :states 1
            :outcomes 3 :prior 1.0 :forget 1.0
            :transition-counts [10.0]
            :outcome-counts [0.0 0.0 10.0]
            :observations 10}
        eref (efe/rollout
              am {:state 0 :preferences [0.0 0.0 4.0]
                  :horizon 2 :gamma 0.9 :beam-width 4
                  :action-durations {0 node}
                  :duration-discount-mode :expected
                  :duration-cost-mode :mean
                  :intrinsic-bonus {0 0.0}})
        r (get-in res [:efe :candidate-scores 0])
        er (get-in eref [:candidate-scores 0])]
    (is (= (:chosen eref) (get-in res [:efe :chosen])))
    (is (= (:option res) (sm/stay-option-id A)))
    (is (approx= (:efe er) (:efe r)))
    (is (approx= (:margin eref) (get-in res [:efe :margin])))
    (is (approx= (:uncertainty eref) (get-in res [:efe :uncertainty])))
    (is (approx= (get-in er [:terms :total-efe])
                 (get-in r [:terms :total-efe])))
    (is (approx= (get-in er [:terms :parameter-novelty])
                 (get-in r [:terms :parameter-novelty])))
    (is (approx= (get-in er [:terms :duration-discount])
                 (get-in r [:terms :duration-discount])))))


(defn- two-basin-partition []
  (singleton-partition [:a :b] [A B] {A #{B} B #{A}}))

(defn- make-pair-level [cfg]
  (let [cfg' (base-cfg cfg)
        lvl (levels/make-relational-level
             1 (two-basin-partition)
             {:config cfg' :outcome-schema (outcome-schema)})]
    (assoc lvl :config cfg'
               :current (assoc (:current lvl) :basin A))))

(defn- seed-risk-pair [level {:keys [fail damage outcome-a outcome-b n]
                              :or {fail 0.0 damage 0.0
                                   outcome-a 2 outcome-b 2 n 10}}]
  (let [stayA (sm/stay-option-id A)
        reachAB (sm/reach-option-id A B)
        stayB (sm/stay-option-id B)]
    (update level :semimarkov
            (fn [m]
              (cond-> (-> m
                          (obs-n A stayA B outcome-a n 1)
                          (obs-n A reachAB B outcome-b n 1)
                          (obs-n B stayB B 2 n 1))
                (pos? (double fail))
                (assoc-in [:failure-counts [A stayA]] (double fail))
                (pos? (double damage))
                (assoc-in [:damage-totals [A stayA]] (double damage)))))))

(deftest planner-failure-damage-risk-prefers-safe-option
  (let [cfg {:level-horizon 2 :forget 1.0
             :failure-risk-weight 1.0 :damage-risk-weight 1.0}
        level (seed-risk-pair (make-pair-level cfg) {:fail 5.0 :damage 5.0})
        res (planner/select-option level (ctx [0.0 0.0 4.0] {}) (:config level))
        stay-cand (get-in res [:efe :candidate-scores 0])
        reach-cand (get-in res [:efe :candidate-scores 1])
        safe-risk (get-in reach-cand [:terms :risk-penalty])
        risky-risk (get-in stay-cand [:terms :risk-penalty])]
    (is (= (sm/reach-option-id A B) (:option res))
        "risky failed/damaged option loses to equal safe option")
    (is (> (double risky-risk) 0.0))
    (is (= 0.0 (double safe-risk)))
    (is (> (double (get-in stay-cand [:terms :failure-risk])) 0.0))
    (is (> (double (get-in stay-cand [:terms :expected-damage])) 0.0))
    (is (= safe-risk (:risk-penalty res))
        "selection metadata exposes chosen option risk penalty")
    (is (= 0.0 (:failure-risk res)))
    (is (= 0.0 (:expected-damage res)))
    (testing "zero weights disable risk penalty"
      (let [lvl (assoc-in level [:config :failure-risk-weight] 0.0)
            lvl (assoc-in lvl [:config :damage-risk-weight] 0.0)
            r (planner/select-option lvl (ctx [0.0 0.0 4.0] {}) (:config lvl))
            t0 (get-in r [:efe :candidate-scores 0 :terms])
            t1 (get-in r [:efe :candidate-scores 1 :terms])]
        (is (= (sm/stay-option-id A) (:option r))
            "equal options tie-break to lower index when weights are zero")
        (is (= 0.0 (double (:risk-penalty t0))))
        (is (= 0.0 (double (:risk-penalty t1))))))))

(deftest planner-risk-failure-and-damage-components-independent
  (let [cfg {:level-horizon 2 :forget 1.0
             :failure-risk-weight 1.0 :damage-risk-weight 1.0}
        fail-level (seed-risk-pair (make-pair-level cfg) {:fail 2.0 :damage 0.0})
        fail-res (planner/select-option fail-level
                                        (ctx [0.0 0.0 4.0] {})
                                        (:config fail-level))
        fail-terms (get-in fail-res [:efe :candidate-scores 0 :terms])
        dmg-level (seed-risk-pair (make-pair-level cfg) {:fail 0.0 :damage 4.0})
        dmg-res (planner/select-option dmg-level
                                       (ctx [0.0 0.0 4.0] {})
                                       (:config dmg-level))
        dmg-terms (get-in dmg-res [:efe :candidate-scores 0 :terms])]
    (is (= (sm/reach-option-id A B) (:option fail-res)))
    (is (> (double (:failure-risk fail-terms)) 0.0))
    (is (= 0.0 (double (:expected-damage fail-terms))))
    (is (> (double (:risk-penalty fail-terms)) 0.0))
    (is (= (sm/reach-option-id A B) (:option dmg-res)))
    (is (= 0.0 (double (:failure-risk dmg-terms))))
    (is (> (double (:expected-damage dmg-terms)) 0.0))
    (is (> (double (:risk-penalty dmg-terms)) 0.0))))

(deftest planner-risk-decay-on-success-restores-preference
  (let [cfg {:level-horizon 2 :forget 0.5
             :failure-risk-weight 1.0 :damage-risk-weight 1.0}
        stayA (sm/stay-option-id A)
        reachAB (sm/reach-option-id A B)
        stayB (sm/stay-option-id B)
        prefs [0.0 0.0 1.5]
        level (-> (make-pair-level (assoc cfg :forget 1.0))
                  (update :semimarkov
                          (fn [m]
                            (-> m
                                (obs-n A stayA B 0 10 1)
                                (obs-n A reachAB B 2 10 1)
                                (obs-n B stayB B 2 10 1)
                                (assoc-in [:failure-counts [A reachAB]] 10.0)
                                (assoc-in [:damage-totals [A reachAB]] 10.0))))
                  (assoc-in [:config :forget] 0.5)
                  (assoc-in [:semimarkov :forget] 0.5))
        r0 (planner/select-option level (ctx prefs {}) (:config level))
        p0 (get-in r0 [:efe :candidate-scores 1 :terms :risk-penalty])
        level1 (update level :semimarkov
                       (fn [m]
                         (-> m
                             (sm/observe-option A reachAB B 2)
                             (sm/observe-option A reachAB B 2)
                             (sm/observe-option A reachAB B 2))))
        r1 (planner/select-option level1 (ctx prefs {}) (:config level1))
        p1 (get-in r1 [:efe :candidate-scores 1 :terms :risk-penalty])]
    (is (= stayA (:option r0))
        "large accumulated failure/damage risk overrides mild preference")
    (is (> (double p0) 0.0))
    (is (< (double p1) (double p0))
        "successful observations decay failure/damage risk")
    (is (= reachAB (:option r1))
        "decayed risk restores preference for the reach option")))

;; What damage does to the needs is in the outcomes, and what they are worth in
;; the preferences. That is all expected free energy has to know about it.
(deftest damage-counts-once-through-what-it-does-to-the-needs
  (let [[stay reach] [(sm/stay-option-id A) (sm/reach-option-id A B)]
        level (fn [cfg hurts]
                (-> (make-pair-level (merge {:level-horizon 2 :forget 1.0} cfg))
                    (update :semimarkov
                            (fn [m]
                              (-> m
                                  (obs-n A stay A (if hurts 0 1) 10 1)
                                  (obs-n A reach B 1 10 1)
                                  (obs-n B (sm/stay-option-id B) B 1 10 1)
                                  (assoc-in [:damage-totals [A stay]] (if hurts 10.0 0.0)))))))
        select (fn [level] (planner/select-option level (ctx [-3.0 0.0 0.0] {}) (:config level)))
        staying (fn [level] (get-in (select level) [:efe :candidate-scores 0 :terms]))
        hurt (level {} true)]
    (is (= reach (:option (select hurt))) "harm is avoided for what it does")
    (is (= stay (:option (select (level {} false)))) "and not without harm")
    (is (zero? (double (:risk-penalty (staying hurt)))))
    (is (approx= (:total-efe (staying hurt))
                 (:total-efe (staying (assoc-in hurt [:semimarkov :damage-totals [A stay]] 0.0))))
        "the tally of damage itself changes nothing")))

(deftest planner-risk-config-validation
  (doseq [bad [-1.0 Double/NaN Double/POSITIVE_INFINITY]]
    (is (thrown? Exception
                 (h/check-config (h/merge-config {:failure-risk-weight bad}))))
    (is (thrown? Exception
                 (h/check-config (h/merge-config {:damage-risk-weight bad})))))
  (let [lvl (assoc-in (seed-risk-pair (make-pair-level {:forget 1.0})
                                      {:fail 2.0})
                      [:semimarkov :failure-counts [A (sm/stay-option-id A)]]
                      Double/NaN)]
    (is (thrown? Exception
                 (planner/select-option lvl (ctx [0.0 0.0 4.0] {})
                                        (:config lvl))))))


(deftest planner-option-costs-read-from-planning-context
  (let [level (seed-multihop (make-level {:level-horizon 3}))
        cfg (:config level)
        base-ctx (ctx [0.0 0.0 4.0] {})
        rAB (sm/reach-option-id A B)
        stayA (sm/stay-option-id A)
        r0 (planner/select-option level base-ctx cfg)
        r-map (planner/select-option level
                                     (ctx [0.0 0.0 4.0] {:costs {rAB 100.0}})
                                     cfg)
        r-seq (planner/select-option level
                                     (ctx [0.0 0.0 4.0] {:costs [0.0 100.0]})
                                     cfg)
        r-scalar (planner/select-option level
                                        (ctx [0.0 0.0 4.0] {:costs 5.0})
                                        cfg)]
    (is (= rAB (:option r0)))
    (is (= stayA (:option r-map))
        "map costs keyed by option id actually penalize the expensive reach")
    (is (= stayA (:option r-seq))
        "sequential costs keyed by root index penalize the expensive reach")
    (is (= rAB (:option r-scalar)))
    (is (> (double (get-in r-map [:efe :candidate-scores 1 :terms :cost]))
           50.0)
        "root reach candidate reports the supplied cost")
    (is (= 0.0 (double (get-in r0 [:efe :candidate-scores 1 :terms :cost])))
        "absent costs stay zero")))

(deftest option-outcome-preserves-signed-external-reward
  (let [schema (grounding/make-outcome-schema
                [] [] {:factored? true :reward {:id :external}})
        level {:outcome-schema schema}]
    (is (= {:reward/external 2}
           (levels/encode-outcome
            level {:reward 1.0 :need-deltas {} :events []})))
    (is (= {:reward/external 0}
           (levels/encode-outcome
            level {:reward -1.0 :need-deltas {} :events []})))
    (is (= {:reward/external 1}
           (levels/encode-outcome
            level {:reward 0.0 :need-deltas {} :events []})))))
