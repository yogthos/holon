(ns holon.region.decision-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.decision :as d]
            [holon.region.schema :as schema]
            [holon.region.state :as st]
            [holon.region.checkpoint :as cp]
            [holon.region.belief :as b]
            [holon.agent.decision :as dec]
            [holon.agent.efe :as efe]
            [holon.agent.habitual :as habitual]
            [holon.agent.arbiter :as arb]
            [holon.sensorimotor :as sm]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-12))

(deftest inert-head-exact-formula-and-boundary
  (let [h (d/make-head {:option-values [1.0 0.0] :visits 0})
        h1 (d/inert-advance h 5)
        h2 (d/inert-advance h1 10)]
    (is (= schema/decision-schema (:schema h)))
    (is (= (schema/digest schema/decision-schema) (:schema-hash h)))
    (is (= [1.0 0.0] (:option-values h2)))
    (is (= h1 (d/inert-advance h 5)))
    (is (= 1 (:visits h1)))
    (is (= 2 (:visits h2)))
    (is (= 5 (:last-event h1)))
    (is (= 10 (:last-event h2)))
    (is (approx= 0.25 (:confidence h1)))
    (is (approx= (/ 1.0 3.0) (:confidence h2)))
    (is (approx= (* (/ 1.0 2.0) (/ 2.0 3.0)) (:confidence h2)))
    (is (false? (:archived? h2)))
    (testing "make-head confidence formula uses visits"
      (let [h0 (d/make-head {:option-values [1.0 0.0] :visits 10})]
        (is (approx= (* 0.5 (/ 10.0 11.0)) (:confidence h0)))
        (is (= 10 (:visits h0)))
        (is (= 0 (:last-event h0)))))
    (testing "margin uses absolute difference"
      (let [hneg (d/make-head {:option-values [-1.0 0.0] :visits 0})
            h1n (d/inert-advance hneg 3)]
        (is (approx= 0.25 (:confidence h1n)))))
    (testing "equal values give zero confidence, no learning fields"
      (let [heq (d/make-head {:option-values [0.5 0.5] :visits 4})
            hn (d/inert-advance heq 9)]
        (is (approx= 0.0 (:confidence heq)))
        (is (approx= 0.0 (:confidence hn)))
        (is (= [0.5 0.5] (:option-values hn)))
        (is (every? #(not (contains? hn %))
                    [:proposals :efe :evc :policy :proposal-values :efe-terms]))))))

(deftest confidence-is-the-lead-over-the-second-best-wherever-it-is-worked-out
  ;; The best is 1.0 and the second best 0.9. A lead of 0.1 after one visit makes
  ;; 0.1 / 1.1 * 1 / 2 = 1 / 22. How far behind the last one is does not matter.
  (doseq [values [[0.9 0.0 1.0] [0.9 -7.0 1.0]]
          :let [head (d/make-head {:option-values values})
                fresh (d/make-head {:option-values [0.0 0.0 0.0]})]]
    (is (approx= (/ 1.0 22.0) (:confidence (d/make-head {:option-values values :visits 1}))))
    (is (approx= (/ 1.0 22.0) (:confidence (d/inert-advance head 1))))
    (is (approx= (/ 1.0 22.0) (:confidence (d/observe-values fresh values 1 1.0))))
    (is (approx= (/ 1.0 22.0) (:confidence (d/observe-option-value head 2 1.0 1))))
    (is (approx= (/ 1.0 22.0)
                 (:confidence (dec/apply-efe fresh {:scores (zipmap (range) values)} 1)))))
  (testing "two that are equally good leave none"
    (is (zero? (:confidence (d/make-head {:option-values [2.0 2.0 0.0] :visits 9}))))
    (is (zero? (:confidence (dec/apply-efe (d/make-head {:option-values [0.0 0.0 0.0]})
                                           {:scores {0 2.0 1 2.0 2 0.0}} 1))))))

(deftest combine-heads-transfer-formulas-and-schema-guards
  (let [a (d/make-head {:option-values [1.0 0.0] :visits 10})
        b (d/make-head {:option-values [0.0 1.0] :visits 30})
        [m st] (d/combine-heads a b)]
    (is (= :combined st))
    (is (approx= 0.25 (first (:option-values m))))
    (is (approx= 0.75 (second (:option-values m))))
    (is (= 40 (:visits m)))
    (is (approx= (/ (+ (* 10.0 (:confidence a))
                       (* 30.0 (:confidence b)))
                    40.0)
                 (:confidence m)))
    (is (approx= (/ 5.0 11.0) (:confidence a)))
    (is (approx= (/ 15.0 31.0) (:confidence b)))
    (is (= (:schema a) (:schema m))))
  (testing "zero effective visits keeps survivor"
    (let [a (d/make-head {:option-values [0.2 0.8] :visits 0})
          b (d/make-head {:option-values [0.7 0.3] :visits 0})
          [m st] (d/combine-heads a b)]
      (is (= :combined st))
      (is (= [0.2 0.8] (:option-values m)))
      (is (= 0 (:visits m)))))
  (testing "schema mismatch and digest+collision guard"
    (let [base (d/make-head {:option-values [1.0 0.0] :visits 5})
          bad (d/make-head {:option-values [0.0 1.0] :visits 7
                            :schema (assoc schema/decision-schema :feature-width 41)})
          [m st] (d/combine-heads base bad)]
      (is (nil? m))
      (is (= :incompatible st))
      (is (false? (d/compatible? base bad)))
      (testing "equal digest but different canonical schema is incompatible"
        (with-redefs [schema/digest (constantly "deadbeef")]
          (is (= "deadbeef" (schema/digest (:schema bad))))
          (is (false? (d/compatible? base bad)))
          (is (= [nil :incompatible] (d/combine-heads base bad))))))))

(deftest archive-and-checkpoint-value
  (let [h (d/inert-advance (d/make-head {:option-values [1.0 0.0] :visits 10}) 12)
        a (d/archive-head h)]
    (is (true? (:archived? a)))
    (is (= (:option-values h) (:option-values a)))
    (is (= (:visits h) (:visits a)))
    (is (= (:confidence h) (:confidence a)))
    (is (= (:last-event h) (:last-event a)))
    (is (= (:schema h) (:schema a)))
    (is (false? (:archived? h)))
    (is (= a (d/checkpoint-value a)))
    (is (= h (d/checkpoint-value h)))
    (is (= (dissoc h :archived?) (dissoc a :archived?)))
    (testing "state checkpoint preserves inert and archived decision state"
      (let [s0 (st/make-state {:seed 33
                               :initial-columns [{:id :col:0 :atom :a}]
                               :initial-regions
                               [{:id :region:0 :members [:col:0]
                                 :decision-head a}]})
            s1 (st/commit s0 {})
            r (cp/roundtrip s1)]
        (is (= a (get-in s1 [:regions :region:0 :decision-head])))
        (is (= (get-in s1 [:regions :region:0 :decision-head])
               (get-in r [:regions :region:0 :decision-head])))
        (is (= (cp/encode (cp/checkpoint s1))
               (cp/encode (cp/checkpoint r))))))))

(deftest state-candidate-inert-updates-and-archived-skip
  (let [m0 (d/make-head {:option-values [1.0 0.0] :visits 2})
        m1 (d/archive-head (d/make-head {:option-values [0.0 1.0] :visits 7}))
        s0 (assoc (st/make-state {:seed 34}) :candidates {:m0 m0 :m1 m1})
        s1 (st/commit s0 {})
        s2 (st/commit s1 {})
        c0 (get-in s2 [:candidates :m0])
        c1 (get-in s2 [:candidates :m1])]
    (is (= 4 (:visits c0)))
    (is (= 2 (:last-event c0)))
    (is (= [1.0 0.0] (:option-values c0)))
    (is (approx= (* 0.5 (/ 4.0 5.0)) (:confidence c0)))
    (is (= m1 c1) "archived candidates are not advanced")
    (is (true? (:archived? c1)))
    (is (= (cp/encode (cp/checkpoint s2))
           (cp/encode (cp/checkpoint (cp/roundtrip s2)))))
    (testing "state commit never introduces C1 learning/proposal fields"
      (is (not-any? #(contains? c0 %)
                    [:proposals :efe :evc :policy :option-updates :proposal-values])))))

(deftest online-option-value-update-from-evidence
  (let [h (d/make-head {:option-values [1.0 0.0] :visits 0})
        h1 (d/observe-values h [0.6 0.4] 5 0.5)
        h2 (d/observe-values h1 [0.6 0.4] 6 0.5)
        arch (d/archive-head h)
        arch2 (d/observe-values arch [0.6 0.4] 9 0.5)]
    (is (approx= 0.8 (first (:option-values h1))))
    (is (approx= 0.2 (second (:option-values h1))))
    (is (= 1 (:visits h1)))
    (is (= 5 (:last-event h1)))
    (is (false? (:archived? h1)))
    (is (= schema/decision-schema (:schema h1)))
    (is (approx= (* (/ 0.6 1.6) (/ 1.0 2.0)) (:confidence h1)))
    (is (approx= 0.7 (first (:option-values h2))))
    (is (= 2 (:visits h2)))
    (is (= 6 (:last-event h2)))
    (is (> (:confidence h2) (:confidence h1)))
    (is (= arch arch2) "archived heads are not updated")
    (is (= [1.0 0.0] (:option-values h)) "input head is immutable")
    (is (thrown? Exception (d/observe-values h [0.5] 1 0.5)))
    (is (thrown? Exception (d/observe-values h [0.5 0.5] 1 1.5)))))


(defn- efe-model []
  (let [m (b/make-action-model {:actions 2 :states 2 :outcomes 2
                                :prior 0.0001 :forget 1.0})]
    (-> m
        (assoc :transition-counts
               (vec (for [a (range 2) s (range 2) s' (range 2)]
                      (* 1000.0 (if (= s' s) 1.0 0.0)))))
        (assoc :outcome-counts
               (vec (for [a (range 2) s (range 2) o (range 2)]
                      (* 1000.0 (if (= o a) 1.0 0.0))))))))

(deftest efe-decision-head-update-and-counterfactual-api
  (let [m (efe-model)
        opts {:state 0 :preferences [0.0 2.0] :horizon 2}
        sel (dec/select-action m opts)
        sel2 (efe/select-action m opts)
        head0 (d/make-head {:option-values [0.0 0.0]})
        head1 (dec/apply-efe head0 sel 5)
        arch (d/archive-head head1)
        arch2 (dec/apply-efe arch sel 7)
        plan (dec/plan head0 m opts)]
    (is (= 1 (:action sel)))
    (is (= (:action sel) (:action sel2)))
    (is (= (dec/counterfactual-scores m opts)
           (efe/counterfactual-scores m opts)))
    (is (= head0 (:head plan)))
    (is (= sel (:selection plan)))
    (is (= 1 (:visits head1)))
    (is (= 5 (:last-event head1)))
    (is (= sel (:efe head1)))
    (is (= (mapv #(get-in sel [:scores %]) [0 1])
           (:option-values head1)))
    (is (pos? (:confidence head1)))
    (is (= schema/decision-schema (:schema head1)))
    (is (= arch arch2) "archived heads are not updated by EFE")))

(deftest combine-proposals-efe-habitual-arbiter
  (let [m (efe-model)
        sel (dec/select-action m {:state 0 :preferences [0.0 2.0] :horizon 2})
        hab {:action 0 :scores {0 0.9 1 0.1}}
        arb {:action 0 :scores {0 0.8 1 0.2}}
        as (sm/action-space [{:id :act :actions 2}])
        low (dec/combine-proposals sel
                                 {:habitual hab :arbiter arb
                                  :planning-uncertainty 0.1
                                  :log-habitual-weight 1.0
                                  :log-efe-precision 1.0
                                  :log-arbiter-precision 1.0
                                  :action-space as})
        high (dec/combine-proposals sel
                                  {:habitual hab :arbiter arb
                                   :planning-uncertainty 0.9
                                   :log-habitual-weight 1.0
                                   :log-efe-precision 1.0
                                   :log-arbiter-precision 1.0
                                   :action-space as})
        defaults-low (dec/combine-proposals sel {:habitual hab :arbiter arb
                                               :planning-uncertainty 0.1})
        defaults-high (dec/combine-proposals sel {:habitual hab :arbiter arb
                                                :planning-uncertainty 0.9})]
    (is (= 1 (:action low))
        "low uncertainty gives EFE enough precision to select its action")
    (is (= (:scores low) (:scores high))
        "the planner's entropy does not discount its scores a second time")
    (is (= :precision-weighted (:planning-mode low)))
    (is (= :precision-weighted (:planning-mode high)))
    (is (= 1 (:action defaults-low)))
    (is (= 1 (:action defaults-high)))
    (is (= :log-linear (:combination-mode low)))
    (is (= #{0 1} (set (keys (:scores low)))))
    (is (approx= 1.0 (get-in low [:weights :efe])))
    (is (approx= 1.0 (get-in low [:weights :habitual])))
    (is (approx= 1.0 (get-in low [:weights :arbiter])))
    (is (= [1] (:action-vector low)))
    (is (= [1] (sm/decode-action-sdr as (:action-sdr low))))
    (testing "no proposals or bad proposal errors"
      (is (thrown? Exception (dec/combine-proposals nil {})))
      (is (thrown? Exception (dec/combine-proposals nil {:habitual {:scores {:a 1.0}}})))
      (is (thrown? Exception (dec/combine-proposals
                              sel {:habitual hab :planning-uncertainty 0.1
                                   :log-efe-precision -1.0})))
      (is (thrown? Exception (dec/combine-proposals
                              sel {:habitual hab
                                   :combination-mode :linear})))
      (is (thrown? Exception (dec/combine-proposals sel {:habitual hab
                                                       :planning-uncertainty 2.0}))))
    (testing "ties choose the lowest action deterministically"
      (let [tie (dec/combine-proposals nil {:habitual {:scores {0 1.0 1 1.0}}
                                            :selection-mode :argmax})]
        (is (= 0 (:action tie)))
        (is (= 0 (:chosen tie)))))))


(deftest decide-combines-efe-habitual-arbiter-and-updates-head
  (let [m (efe-model)
        as (sm/action-space [{:id :act :actions 2}])
        head0 (d/make-head {:option-values [0.0 0.0]})
        hab (reduce (fn [h _] (habitual/learn h [1 3] 0 1.0 [] true))
                    (habitual/make-habitual {:actions 2 :n-inputs 8
                                             :alpha 0.5 :eta 0.5})
                    (range 3))
        arb0 (reduce arb/add-candidate
                     (arb/make-arbiter {:feature-width 8 :prior-var 0.04
                                        :sigma2 0.02 :forget 1.0
                                        :explore :greedy :tau 1.0})
                     [0 1])
        arb1 (arb/observe arb0 1 [2 3] 1.0)
        res (dec/decide {:head head0 :action-model m :t 9
                       :efe-opts {:state 0 :preferences [0.0 2.0]
                                  :horizon 2 :action-space as}
                       :habitual hab :phi [1 3]
                       :arbiter arb1 :arbiter-features {0 [0 1] 1 [2 3]}
                       :combine {:log-habitual-weight 1.0
                                 :log-efe-precision 1.0
                                 :log-arbiter-precision 1.0
                                 :selection-mode :argmax}})
        res-low (dec/decide {:action-model m
                           :efe-opts {:state 0 :preferences [0.0 2.0]
                                      :horizon 2 :action-space as}
                           :habitual hab :phi [1 3]
                           :combine {:log-habitual-weight 1.0
                                     :log-efe-precision 0.0
                                     :selection-mode :argmax}})]
    (is (= 1 (:action res)))
    (is (= 1 (:action (:selection res))))
    (is (= 0 (:action (:habitual res))))
    (is (= 1 (:action (:arbiter-proposal res))))
    (is (= 1 (:action (:selection res))))
    (is (= 9 (:last-event (:head res))))
    (is (= 1 (:visits (:head res))))
    (is (= (:efe res) (:efe (:head res))))
    (is (map? (:proposal-scores (:selection res))))
    (is (contains? (:active (:arbiter res)) 1))
    (is (= 0 (:action res-low)))
    (is (= :precision-weighted (:planning-mode (:selection res-low))))
    (is (= [1] (:action-vector res)))
    (is (= [0] (:action-vector res-low)))
    (is (thrown? Exception (dec/decide {:efe-opts {}})))
    (is (thrown? Exception (dec/decide {:action-model m :efe-opts {:state 0}
                                      :arbiter arb1})))))


(deftest combine-proposals-preserves-confidence-margins
  (let [uncertain-efe {:scores {0 -1.000001 1 -1.0}}
        confident-hab {:scores {0 2.0 1 0.0}}
        res (dec/combine-proposals
             uncertain-efe
             {:habitual confident-hab
              :planning-uncertainty 0.9
              :log-habitual-weight 2.0
              :log-efe-precision 1.0})
        small-noise (dec/combine-proposals
                     uncertain-efe
                     {:planning-uncertainty 0.9
                      :log-efe-precision 1.0})
        strong-efe (dec/combine-proposals
                    {:scores {0 -10.0 1 0.0}}
                    {:planning-uncertainty 0.9
                     :log-efe-precision 1.0})]
    (is (< (Math/abs (- 0.5
                           (get-in small-noise [:proposal-distributions :efe 0])))
           0.01)
        "tiny EFE noise stays near uniform instead of min-max full conviction")
    (is (= 0 (:action res))
        "confident habitual can arbitrate uncertain EFE without noise amplification")
    (is (> (get-in strong-efe [:proposal-distributions :efe 1])
           (get-in small-noise [:proposal-distributions :efe 1]))
        "real score margins still produce sharp probabilities")))


(deftest combine-proposals-log-linear-scores-normalize
  (let [efe {:scores {0 -1.0 1 -2.0}}
        only-efe (dec/combine-proposals efe {:planning-uncertainty 0.9})
        with-hab (dec/combine-proposals efe {:habitual {:scores {0 1.0 1 0.0}}
                                             :planning-uncertainty 0.9})
        only-hab (dec/combine-proposals nil {:habitual {:scores {0 1.0 1 0.0}}
                                             :planning-uncertainty 0.9
                                             :selection-mode :argmax})]
    (is (approx= 1.0 (reduce + (vals (:scores only-efe)))))
    (is (approx= 1.0 (reduce + (vals (:scores with-hab)))))
    (is (approx= 1.0 (reduce + (vals (:scores only-hab)))))
    (is (= 0 (:action only-hab)))
    (is (> (get-in with-hab [:scores 0])
           (get-in only-efe [:scores 0]))
        "habitual proposal biases the log-linear posterior")))

(deftest what-is-drawn-is-as-hot-as-it-is-told
  ;; the ways out of a room and what may be done to a number, each proposed by one that knows only the other
  (doseq [[domain liked other] [["rooms" [1.0 0.0 -1.0 0.5] [0.0 1.0 -0.5 0.0]] ["algebra" [0.2 -0.4 1.5] [-1.0 0.0 0.3]]]
          slot [:efe :habitual :arbiter :skill :more] t [0.25 1.0 4.0]]
    (testing (str domain " " slot " at " t)
      (let [scored (fn [scores] {:scores (zipmap (range) scores)}) hot (fn [scores] (vec (vals (into (sorted-map) scores)))) softmax (fn [scores] (let [each (map #(Math/exp (double %)) scores) all (reduce + each)] (mapv #(/ % all) each)))
            given (fn [scores temps] (dec/combine-proposals (when (= :efe slot) (scored scores)) (merge {:proposal-temperature temps :log-extra-weights {:more 1.0}} (case slot :efe {} :more {:extra-proposals {:more (scored scores)}} {slot (scored scores)}))))
            near? (fn [a b] (every? true? (map #(< (abs (- (double %1) (double %2))) 1.0e-9) a b))) wanted (softmax (map #(/ (double %) t) liked)) told (given liked t)]
        (is (near? wanted (hot (get-in told [:proposal-distributions slot]))))
        (is (near? wanted (hot (:scores told))) "nobody else proposes anything")
        (is (= (:scores told) (:scores (given liked {slot t}))) "each may have its own")
        (is (= (zipmap (range) (map double liked)) (get-in told [:proposal-scores slot])) "what was proposed is told as it was")
        (when-not (= :efe slot)
          (let [both (dec/combine-proposals (scored other) (merge {:proposal-temperature {slot t} :log-extra-weights {:more 1.0}} (if (= :more slot) {:extra-proposals {:more (scored liked)}} {slot (scored liked)})))]
            (is (near? (softmax (map #(+ (/ (double %1) t) (double %2)) liked other)) (hot (:scores both))) "and leaves the others as they are")))))))

(deftest multi-slot-head-confidence-and-combine-heads
  (let [h-a (d/make-head {:option-values [0.0 0.0 2.0] :visits 10})
        h-b (d/make-head {:option-values [4.0 4.0 0.0 4.0] :visits 30})
        [merged status] (d/combine-heads h-a h-b)
        h-one (d/observe-values h-a [1.0 2.0 3.0] 5)]
    (is (> (double (:confidence h-a)) 0.0)
        "confidence margin considers slots beyond the first two")
    (is (= :combined status))
    (is (= 4 (count (:option-values merged)))
        "higher action option indices are not truncated during merge")
    (is (approx= 3.0 (first (:option-values merged))))
    (is (approx= 0.5 (nth (:option-values merged) 2)))
    (is (approx= 3.0 (nth (:option-values merged) 3)))
    (is (= 40 (:visits merged)))
    (is (= 3 (count (:option-values h-one))))
    (is (approx= 0.1 (first (:option-values h-one))))))
