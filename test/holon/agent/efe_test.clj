(ns holon.agent.efe-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.belief :as b]
            [holon.agent.efe :as efe]
            [holon.agent.efe-model :as efe-model]
            [holon.agent.goals :as goals]
            [holon.sensorimotor :as sm]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-7))

(defn- model-from [outcome-rows transition-rows]
  (let [A (count outcome-rows)
        S (count (first outcome-rows))
        O (count (first (first outcome-rows)))
        m (b/make-action-model {:actions A :states S :outcomes O
                                :prior 0.0001 :forget 1.0})
        tc (vec (for [a (range A) s (range S) s' (range S)]
                  (* 1000.0 (double (get-in transition-rows [a s s'] 0.0)))))
        oc (vec (for [a (range A) s (range S) o (range O)]
                  (* 1000.0 (double (get-in outcome-rows [a s o] 0.0)))))]
    (-> m
        (assoc :transition-counts tc)
        (assoc :outcome-counts oc)
        (assoc :observations (* 1000 A S)))))

(defn- informative-model []
  (model-from
   [[[0.5 0.5] [0.5 0.5]]
    [[0.9 0.1] [0.1 0.9]]]
   [[[1.0 0.0] [0.0 1.0]]
    [[1.0 0.0] [0.0 1.0]]]))

(defn- beta-entropy [[a b]]
  (let [n 20000
        dx (/ 1.0 (double n))
        pdf (fn [x]
              (* (Math/pow x (dec (double a)))
                 (Math/pow (- 1.0 x) (dec (double b)))))
        samples (map (fn [i] (pdf (* dx (+ 0.5 (double i))))) (range n))
        z (* dx (reduce + 0.0 samples))
        moment (* dx (reduce + 0.0 (map (fn [f]
                                         (if (pos? f) (* f (Math/log f)) 0.0))
                                       samples)))]
    (- (Math/log z) (/ moment z))))

(defn- brute-transition-novelty [alphas]
  (let [total (reduce + 0.0 alphas)
        before (beta-entropy alphas)
        after (reduce + 0.0
                      (for [i (range (count alphas))]
                        (* (/ (double (nth alphas i)) total)
                           (beta-entropy (update (vec alphas) i inc)))))]
    (- before after)))

(deftest transition-dirichlet-novelty-matches-brute-force
  (let [m (assoc (b/make-action-model {:actions 1 :states 2 :outcomes 2
                                       :prior 1.0 :forget 1.0})
                 :transition-counts [2.0 1.0 0.0 0.0])
        alphas (b/transition-row-alphas m 0 0)
        actual (efe-model/transition-dirichlet-row-novelty m 0 0)]
    (is (< (Math/abs (- actual (brute-transition-novelty alphas))) 1e-4))))

(deftest transition-novelty-drives-cold-start-learning-and-decays
  (let [m0 (assoc (b/make-action-model {:actions 2 :states 2 :outcomes 2
                                        :prior 1.0 :forget 1.0})
                  :transition-counts [10.0 10.0 10.0 10.0 0.0 0.0 0.0 0.0]
                  :outcome-counts (vec (repeat 8 10.0))
                  :observations 100)
        d0 (efe/step-efe m0 0 [1.0 0.0] [0.0 0.0] {})
        d1 (efe/step-efe m0 1 [1.0 0.0] [0.0 0.0] {})
        selected (efe/select-action m0 {:state 0 :preferences [0.0 0.0]
                                       :horizon 2})
        after (reduce (fn [m _] (b/action-model-update m 1 0 0 0)) m0 (range 10))
        learned (efe/step-efe after 1 [1.0 0.0] [0.0 0.0] {})
        without (efe/step-efe m0 1 [1.0 0.0] [0.0 0.0]
                              {:transition-novelty-weight 0.0})
        deterministic (efe-model/transition-dirichlet-row-novelty
                       (assoc m0 :transition-counts
                              [1000.0 0.0 1000.0 0.0 1000.0 0.0 1000.0 0.0]) 1 0)]
    (is (> (double (get-in d1 [:terms :transition-novelty]))
           (double (get-in d0 [:terms :transition-novelty]))))
    (is (= 1 (:chosen selected)))
    (is (< (double (get-in learned [:terms :transition-novelty]))
           (double (get-in d1 [:terms :transition-novelty]))))
    (is (> (double (get-in d1 [:terms :transition-novelty])) 0.0))
    (is (< (double (get-in d1 [:terms :total-efe]))
           (double (get-in without [:terms :total-efe]))))
    (is (= 1.0 (get-in d1 [:terms :outcome-novelty-weight])))
    (is (= 1.0 (get-in d1 [:terms :transition-novelty-weight])))
    (is (= 0.0 (get-in without [:terms :transition-novelty-weight])))
    (is (every? (fn [step]
                  (let [terms (:terms step)
                        outcome (double (:outcome-novelty terms))
                        transition (double (:transition-novelty terms))]
                    (and (>= outcome 0.0) (>= transition 0.0)
                         (approx= (+ outcome transition)
                                  (double (:parameter-novelty terms))))))
                [d0 d1 learned without]))
    (is (number? deterministic))
    (is (not (Double/isNaN deterministic)))
    (is (>= deterministic 0.0))))

(deftest efe-decomposition-and-informative-preference
  (let [m (informative-model)
        opts {:state-belief [0.5 0.5] :preferences [0.0 0.0]
              :horizon 2 :gamma 0.95 :costs [0.0 0.0]}
        sel (efe/select-action m (assoc opts :open-loop? true))
        s0 (get-in sel [:candidate-scores 0])
        s1 (get-in sel [:candidate-scores 1])
        d1 (efe/step-efe m 1 [0.5 0.5] [0.0 0.0] opts)
        t1 (:terms d1)]
    (is (= :recursive-efe-rollout (:method sel)))
    (is (= 2 (:horizon sel)))
    (is (< (double (:efe s1)) (double (:efe s0)))
        "informative action has lower EFE (higher score) under equal marginal outcomes")
    (is (= 1 (:chosen sel)))
    (is (> (double (:info-gain t1)) 0.0))
    (is (approx= 0.0 (get-in s0 [:terms :risk])))
    (is (approx= (- (double (:pragmatic-cost t1)) (double (:info-gain t1)))
                 (double (:efe t1))))
    (is (approx= (+ (double (:risk t1)) (double (:ambiguity t1)))
                 (double (:efe t1))))
    (is (approx= (+ (double (:kl t1)) (double (:entropy t1)))
                 (double (:pragmatic-cost t1))))
    (is (= 2 (count (:step-terms s1))))
    (is (= 2 (:rollout-depth s1)))
    (is (= 2 (count (:trace s1))))
    (is (= 2 (count (:action-probs sel))))
    (is (<= 0.0 (double (:uncertainty sel)) 1.0))
    (testing "action-space encoding returns one shared action-space action"
      (let [as (sm/action-space [{:id :act :actions 2}])
            sel2 (efe/select-action m (assoc opts :action-space as))]
        (is (= [1] (:action-vector sel2)))
        (is (= [1] (sm/decode-action-sdr as (:action-sdr sel2))))
        (is (= (vec (:action-sdr sel2)) (vec (sm/encode-action-sdr as [1]))))))))

(deftest efe-preferences-costs-and-horizon-rollout
  (let [m (model-from
           [[[0.9 0.1] [0.9 0.1]]
            [[0.1 0.9] [0.1 0.9]]]
           [[[1.0 0.0] [1.0 0.0]]
            [[1.0 0.0] [1.0 0.0]]])
        opts {:state 0 :horizon 2}]
    (is (= 1 (:chosen (efe/select-action m (assoc opts :preferences [0.0 2.0]))))
        "positive preference for outcome 1 selects the outcome-1 action")
    (is (= 0 (:chosen (efe/select-action m (assoc opts :preferences [2.0 0.0]))))
        "preference reversal changes the selected action")
    (is (= 0 (:chosen (efe/select-action m (assoc opts :preferences [0.0 2.0]
                                                 :costs {1 10.0}))))
        "action cost can override preference")
    (testing "recursive horizon reaches a preferred outcome on step 2"
      (let [m2 (model-from
                [[[0.9 0.1] [0.9 0.1]]
                 [[0.1 0.9] [0.1 0.9]]]
                [[[0.3 0.7] [0.3 0.7]]
                 [[0.3 0.7] [0.3 0.7]]])
            ;; states/outcomes: state0 any action yields outcome0; state1
            ;; action1 yields outcome1; action0 stays in state0, action1 moves
            ;; from state0 to state1.
            m3 (-> m2
                   (assoc :outcome-counts
                          (vec (for [a (range 2) s (range 2) o (range 2)]
                                 (* 1000.0 (if (and (= s 1) (= a 1) (= o 1))
                                             1.0
                                             (if (= o 0) 1.0 0.0))))))
                   (assoc :transition-counts
                          (vec (for [a (range 2) s (range 2) s' (range 2)]
                                 (* 1000.0
                                    (cond
                                      (= s 0) (if (= a 1) (if (= s' 1) 1.0 0.0)
                                                  (if (= s' 0) 1.0 0.0))
                                      (= s 1) (if (= s' 1) 1.0 0.0)
                                      :else 0.0))))))
            prefs [0.0 2.0]
            sel2 (efe/select-action m3 {:state 0 :preferences prefs :open-loop? true
                                        :horizon 2 :planning-temperature 1.0})
            c2 (get-in sel2 [:candidate-scores 1])]
        (is (= 1 (:chosen sel2))
            "two-step rollout takes the state-changing action to reach preferred outcome")
        (is (= [1 1] (:continuation c2)))
        (is (= 2 (count (:trace c2))))))
    (is (thrown? Exception (efe/select-action m (assoc opts :horizon 1))))
    (is (thrown? Exception (efe/select-action m (assoc opts :horizon 6))))
    (is (thrown? Exception (efe/select-action m (assoc opts :preferences [1.0]))))
    (is (thrown? Exception (efe/select-action m (assoc opts :state 2))))
    (is (thrown? Exception (efe/select-action
                            m (assoc opts :action-space
                                     (sm/action-space [{:id :a :actions 3}])))))))

(deftest efe-tie-determinism-and-validate
  (let [m (model-from
           [[[0.5 0.5] [0.5 0.5]]
            [[0.5 0.5] [0.5 0.5]]]
           [[[0.5 0.5] [0.5 0.5]]
            [[0.5 0.5] [0.5 0.5]]])
        sel (efe/select-action m {:state 0 :preferences [0 0] :horizon 2})]
    (is (= 0 (:chosen sel)) "equal scores choose the lowest action")
    (is (approx= 0.0 (double (:margin sel))))
    (is (= 2 (count (efe/counterfactual-scores m {:state 0 :preferences [0 0]
                                                  :horizon 2}))))
    (is (thrown? Exception (efe/select-action m {:state 0})))
    (is (thrown? Exception (efe/select-action m {:state 0 :preferences [0 0]
                                                 :gamma 1.5})))))


(deftest efe-fallback-labels-insufficient-evidence
  (let [m (b/make-action-model {:actions 2 :states 2 :outcomes 2
                                :prior 1.0 :forget 1.0})
        d (efe/step-efe m 0 [0.5 0.5] [0.0 2.0] {})
        sel (efe/select-action m {:state 0 :preferences [0.0 2.0]
                                  :horizon 2})]
    (is (false? (boolean (:fallback? m))))
    (is (true? (:fallback? d)))
    (is (= :posterior-payoff (:method d)))
    (is (= :posterior-payoff (get-in d [:terms :method])))
    (is (true? (get-in d [:terms :fallback?])))
    (is (= 0 (long (:observations m))))
    (is (true? (:fallback? sel)))
    (is (= [:posterior-payoff] (:step-methods sel)))
    (is (number? (get-in sel [:scores 0])))
    (is (not (Double/isNaN (double (get-in sel [:scores 0])))))
    (testing "explicit fallback override even with observations"
      (let [m2 (reduce (fn [m _] (b/action-model-update m 0 0 1 1)) m (range 3))
            d2 (efe/step-efe m2 0 [0.5 0.5] [0.0 2.0] {:fallback? true})]
        (is (= :posterior-payoff (:method d2)))))))


(deftest efe-fallback-claims-no-information-gain-but-has-all-to-learn
  (let [m (assoc (b/make-action-model
                  {:actions 1 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
                 :outcome-counts [10.0 0.0 0.0 10.0]
                 :observations 0)
        step (efe/step-efe m 0 [0.5 0.5] [0.0 0.0] {})]
    (is (:fallback? step))
    (is (zero? (get-in step [:terms :info-gain])))
    (is (= (get-in step [:terms :pragmatic-cost]) (get-in step [:terms :efe]))
        "rows that nothing was observed of tell nothing about the state")
    (is (> (double (get-in step [:terms :parameter-novelty])) 0.0))
    (is (pos? (get-in step [:terms :outcome-novelty]))))
  (testing "nor does any of several modalities"
    (let [m (assoc (b/make-action-model
                    {:actions 1 :states 2 :prior 1.0 :modalities [{:id :look :K 2} {:id :smell :K 2}]})
                   :modality-counts {:look [10.0 0.0 0.0 10.0] :smell [10.0 0.0 10.0 0.0]}
                   :observations 0)
          {:keys [terms]} (efe/step-efe m 0 [0.5 0.5] {:look [0.0 0.0] :smell [0.0 0.0]} {})]
      (is (every? zero? (cons (:info-gain terms) (map :info-gain (vals (:modality-terms terms))))))
      (is (every? pos? (map :parameter-novelty (vals (:modality-terms terms))))))))

;; `rows` are {signal [state outcome]}, how likely every outcome is.
(defn- signals [n rows]
  (assoc (b/make-action-model {:actions 1 :states n :prior 1.0e-6
                               :modalities (mapv (fn [[id row]] {:id id :K (count (first row))}) rows)})
         :observations 1000
         :modality-counts (update-vals (into {} rows) (fn [row] (vec (mapcat (fn [ps] (map #(* 1.0e6 %) ps)) row))))))

(defn- answers
  "The rows of a signal that always answers `(f state)`, one of `k`."
  [n k f]
  (vec (for [s (range n)] (vec (for [o (range k)] (if (= o (f s)) 1.0 0.0))))))

(deftest what-outcomes-say-together-is-told-once
  ;; Two signals about one of two states, each right nine times in ten: the first tells
  ;; ln 2 - H(.9) = 0.6931471806 - 0.3250829734 = 0.3680642072. It leaves 9 to 1, so the
  ;; second shows H(.82) - H(.9) = 0.4713934868 - 0.3250829734 = 0.1463105134 more.
  (let [often [[0.9 0.1] [0.1 0.9]]]
    (doseq [[where n rows told]
            [["colour, smell and echo of four rooms" 4
              [[:colour (answers 4 2 #(quot % 2))] [:smell (answers 4 2 #(quot % 2))] [:echo (answers 4 2 #(mod % 2))]]
              {:colour 0.6931471806 :smell 0.0 :echo 0.6931471806}]
             ["two dim lights in two rooms" 2 [[:left often] [:right often]] {:left 0.3680642072 :right 0.1463105134}]
             ["what a number leaves by two, then its digit" 10
              [[:by-two (answers 10 2 #(mod % 2))] [:digit (answers 10 10 identity)] [:above-four (answers 10 2 #(quot % 5))]]
              {:by-two 0.6931471806 :digit 1.6094379124 :above-four 0.0}]
             ["two bad reckoners asked whether a number is odd" 2 [[:one often] [:other often]]
              {:one 0.3680642072 :other 0.1463105134}]]
            :let [m (signals n rows)
                  prefs (into {} (map (fn [[id row]] [id (vec (range (count (first row))))])) rows)
                  even (vec (repeat n (/ 1.0 n)))
                  {:keys [terms]} (efe/step-efe m 0 even prefs {})
                  by-modality (:modality-terms terms)
                  weighed (:terms (efe/step-efe m 0 even prefs {:modality-weights (zipmap (map first rows) [3.0 0.2 0.0])}))]]
      (testing where
        (doseq [[id nats] told]
          (is (approx= nats (get-in by-modality [id :info-gain])) id))
        (is (approx= (reduce + (vals told)) (:info-gain terms)))
        (testing "risk, ambiguity and entropy are those of all outcomes together"
          (is (approx= (:efe terms) (+ (:risk terms) (:ambiguity terms))))
          (is (approx= (:pragmatic-cost terms) (+ (:kl terms) (:entropy terms))))
          (doseq [k [:risk :entropy]] (is (approx= (k terms) (reduce + (map k (vals by-modality)))) k)))
        (testing "the weight of a preference changes neither what is told nor what is left to learn"
          (is (not (approx= (:pragmatic-cost terms) (:pragmatic-cost weighed))))
          (doseq [k [:info-gain :parameter-novelty :outcome-novelty]]
            (is (approx= (k terms) (k weighed)) k))
          (doseq [[id t] by-modality, k [:info-gain :parameter-novelty]]
            (is (approx= (k t) (get-in weighed [:modality-terms id k])) [id k]))))))
  (testing "a great many signals, more than can be gone through together"
    ;; Each of 14 lights is on seven times in ten in one room and three times in ten in
    ;; the other. How many are on says all that they tell, 0.5460505230 nats. So it is
    ;; with 14 bad reckoners who say whether a number is even, right seven times in ten.
    ;; What is left by two, three and four tells every number below nine, ln 9 nats,
    ;; whatever 11 dice show.
    (doseq [[where n rows at-least at-most]
            [["lights in two rooms" 2 (for [i (range 14)] [[:light i] [[0.7 0.3] [0.3 0.7]]]) 0.47 0.5460505230]
             ["reckoners asked whether a number is even" 2 (for [i (range 14)] [[:reckoner i] [[0.7 0.3] [0.3 0.7]]]) 0.47 0.5460505230]
             ["dice, and what is left of a number" 9 (concat (for [i (range 11)] [[:die i] (vec (repeat 9 (vec (repeat 6 (/ 1.0 6)))))])
                                                             (for [k [2 3 4]] [[:left k] (answers 9 k #(mod % k))]))
              2.1972245773 2.1972245773]]
            :let [rows (vec rows)
                  told (get-in (efe/step-efe (signals n rows) 0 (vec (repeat n (/ 1.0 n)))
                                             (into {} (map (fn [[id row]] [id (vec (repeat (count (first row)) 0.0))])) rows) {})
                               [:terms :info-gain])]]
      (is (< (- at-least 1.0e-6) told (+ at-most 1.0e-6)) where))))

(deftest efe-dirichlet-parameter-novelty-and-beam-bounds
  (let [m0 (b/make-action-model {:actions 2 :states 1 :outcomes 2
                                 :prior 1.0 :forget 1.0})
        balanced (reduce (fn [m _]
                           (-> m
                               (b/action-model-update 0 0 0 0)
                               (b/action-model-update 0 0 0 1)))
                         m0 (range 10))
        d0 (efe/step-efe balanced 0 [1.0] [0.0 0.0] {})
        d1 (efe/step-efe balanced 1 [1.0] [0.0 0.0] {})
        sel (efe/select-action balanced {:state 0 :preferences [0.0 0.0]
                                         :horizon 2})
        after (reduce (fn [m _]
                        (-> m
                            (b/action-model-update 1 0 0 0)
                            (b/action-model-update 1 0 0 1)))
                      balanced (range 10))
        d2 (efe/step-efe after 1 [1.0] [0.0 0.0] {})]
    (is (> (double (get-in d1 [:terms :parameter-novelty]))
           (double (get-in d0 [:terms :parameter-novelty])))
        "untried action has higher Dirichlet parameter novelty")
    (is (approx= (get-in d0 [:terms :efe]) (get-in d1 [:terms :efe]))
        "latent-state EFE terms are equal under uniform outcome rows")
    (is (= 1 (:chosen sel))
        "parameter novelty prefers the untried action under equal preferences")
    (is (< (double (get-in d2 [:terms :parameter-novelty]))
           (double (get-in d1 [:terms :parameter-novelty])))
        "parameter novelty decays with evidence")
    (testing "precomputed matrices and bounded beam width"
      (let [m6 (b/make-action-model {:actions 6 :states 2 :outcomes 2
                                     :prior 1.0 :forget 1.0})
            prep (efe/prepare-model m6)
            res (efe/rollout m6 {:state 0 :preferences [0.0 0.0] :open-loop? true
                                 :horizon 5 :beam-width 4})
            res1 (efe/rollout m6 {:state 0 :preferences [0.0 0.0] :open-loop? true
                                  :horizon 5 :beam-width 1})]
        (is (= 6 (count (:transition-rows prep))))
        (is (= 6 (count (:outcome-likelihoods prep))))
        (is (= 4 (:beam-width res)))
        (is (< (long (:evaluated-steps res)) 1000)
            "beam width bounds rollout evaluations instead of A^H")
        (is (< (long (:evaluated-steps res1))
               (long (:evaluated-steps res)))
            "narrower beam evaluates fewer nodes")
        (is (some? (:chosen res)))
        (is (thrown? Exception (efe/rollout m6 {:state 0 :preferences [0 0]
                                                :horizon 2 :beam-width 0})))))))


(deftest efe-intrinsic-weight-is-independent-of-cost-weight
  (let [m (informative-model)
        base {:state 1 :preferences [0.0 0.0] :horizon 2 :gamma 0.95
              :costs [0.0 0.0] :cost-weight 0.0}
        d-none (efe/step-efe m 0 [1.0 0.0] [0.0 0.0] base)
        d-bonus (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                              (assoc base :intrinsic-bonus {0 0.5}))
        d-zero (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                             (assoc base :intrinsic-bonus {0 0.5}
                                    :intrinsic-weight 0.0))
        d-half (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                             (assoc base :intrinsic-bonus {0 0.5}
                                    :intrinsic-weight 0.5))
        base-efe (double (get-in d-none [:terms :total-efe]))]
    (is (approx= (- base-efe 0.5) (get-in d-bonus [:terms :total-efe]))
        "intrinsic bonus is weighted by intrinsic-weight even when cost-weight is zero")
    (is (approx= base-efe (get-in d-zero [:terms :total-efe])))
    (is (approx= (- base-efe 0.25) (get-in d-half [:terms :total-efe])))
    (is (thrown? Exception
                 (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                               (assoc base :intrinsic-bonus 0.5
                                      :intrinsic-weight -1.0))))))


(deftest efe-continuation-strips-root-intrinsic-bonus
  (let [m (informative-model)
        base {:state-belief [0.5 0.5] :preferences [0.0 0.0]
              :horizon 2 :gamma 0.95 :costs [0.0 0.0] :open-loop? true}
        no-bonus (efe/rollout m base)
        with-bonus (efe/rollout m (assoc base :intrinsic-bonus {0 10.0}))
        c0-no (get-in no-bonus [:candidate-scores 0])
        c0-bonus (get-in with-bonus [:candidate-scores 0])
        c1-no (get-in no-bonus [:candidate-scores 1])
        c1-bonus (get-in with-bonus [:candidate-scores 1])]
    (is (= 1 (:chosen no-bonus)))
    (is (= 0 (:chosen with-bonus))
        "large root bonus selects the bonus action at depth zero")
    (is (approx= 10.0 (get-in c0-bonus [:trace 0 :terms :intrinsic-bonus])))
    (is (every? #(approx= 0.0 (get-in % [:terms :intrinsic-bonus]))
                (rest (:trace c0-bonus)))
        "continuation steps do not receive the root intrinsic bonus")
    (is (every? #(approx= 0.0 (get-in % [:terms :intrinsic-bonus]))
                (rest (:trace c1-bonus))))
    (is (approx= (- (double (:efe c0-no)) 10.0) (double (:efe c0-bonus)))
        "root bonus affects only depth-zero total")
    (is (= (:continuation c0-no) (:continuation c0-bonus))
        "continuation choices for root action 0 are unchanged by root bonus")
    (is (= (:continuation c1-no) (:continuation c1-bonus))
        "continuation choices for root action 1 are unchanged by root bonus")
    (is (= (mapv #(get-in % [:terms :total-efe]) (rest (:trace c0-no)))
           (mapv #(get-in % [:terms :total-efe]) (rest (:trace c0-bonus)))))
    (is (some #(pos? (double (get-in % [:terms :info-gain])))
              (rest (:trace c0-no)))
        "state-dependent info-gain still contributes at continuation depth")
    (is (thrown? Exception
                 (efe/rollout m (assoc base :intrinsic-bonus -1.0))))))


(defn- topdown-model []
  (model-from
   [[[0.9 0.1] [0.9 0.1]]
    [[0.1 0.9] [0.1 0.9]]]
   [[[1.0 0.0] [0.0 1.0]]
    [[0.0 1.0] [0.0 1.0]]]))

(deftest efe-duration-aware-planning
  (let [m (informative-model)
        base {:state-belief [0.5 0.5] :preferences [0.0 0.0]
              :horizon 3 :gamma 0.5 :costs {0 2.0 1 4.0} :open-loop? true}
        s0 (efe/step-efe m 0 [0.5 0.5] [0.0 0.0] base)
        base-roll (efe/rollout m base)
        d1-opts (assoc base :action-durations 1.0)
        d1-step (efe/step-efe m 0 [0.5 0.5] [0.0 0.0] d1-opts)
        d1-roll (efe/rollout m d1-opts)
        dur-opts (assoc base :action-durations {0 2.0 1 3.0})
        dur-step0 (efe/step-efe m 0 [0.5 0.5] [0.0 0.0] dur-opts)
        dur-step1 (efe/step-efe m 1 [0.5 0.5] [0.0 0.0] dur-opts)
        dur-roll (efe/rollout m dur-opts)
        trace0 (get-in dur-roll [:candidate-scores 0 :trace])
        meta {:shape 2.0 :rate 1.0 :prior-shape 1.0 :prior-rate 1.0
              :observations 1}
        meta-exp (efe/step-efe m 0 [0.5 0.5] [0.0 0.0]
                               (assoc base :action-durations {0 meta}
                                      :duration-discount-mode :expected))
        meta-mean (efe/step-efe m 0 [0.5 0.5] [0.0 0.0]
                                (assoc base :action-durations {0 meta}
                                       :duration-discount-mode :mean))
        none-cost (efe/step-efe m 0 [0.5 0.5] [0.0 0.0]
                                (assoc base :action-durations {0 2.0}
                                       :duration-cost-mode :none))]
    (is (not (contains? (:terms s0) :expected-duration)))
    (is (not (contains? (:terms s0) :duration-discount)))
    (is (not (contains? (:terms s0) :duration-cost)))
    (is (not (contains? (get-in base-roll [:candidate-scores 0 :terms])
                        :expected-duration)))
    (is (not-any? #(contains? % :duration)
                  (get-in base-roll [:candidate-scores 0 :trace])))
    (is (= (:chosen base-roll) (:chosen d1-roll)))
    (is (= (:scores base-roll) (:scores d1-roll))
        "duration=1 preserves rollout scores")
    (is (approx= (double (get-in s0 [:terms :total-efe]))
                 (double (get-in d1-step [:terms :total-efe])))
        "duration=1 preserves step total EFE")
    (is (approx= 1.0 (get-in d1-step [:terms :expected-duration])))
    (is (approx= 0.5 (get-in d1-step [:terms :duration-discount])))
    (is (approx= 2.0 (get-in d1-step [:terms :duration-cost])))
    (is (approx= 2.0 (get-in dur-step0 [:terms :expected-duration])))
    (is (approx= 0.25 (get-in dur-step0 [:terms :duration-discount])))
    (is (approx= 4.0 (get-in dur-step0 [:terms :duration-cost])))
    (is (approx= 3.0 (get-in dur-step1 [:terms :expected-duration])))
    (is (approx= 0.125 (get-in dur-step1 [:terms :duration-discount])))
    (is (approx= 12.0 (get-in dur-step1 [:terms :duration-cost])))
    (is (= 3 (count trace0)))
    (is (every? #(contains? % :duration) trace0))
    (is (every? #(contains? % :duration-discount) trace0))
    (let [expected (reduce (fn [{:keys [acc disc]} st]
                             (let [terms (:terms st)
                                   acc' (+ acc (* disc (double (:total-efe terms))))
                                   d (double (:duration-discount terms))]
                               {:acc acc' :disc (* disc d)}))
                           {:acc 0.0 :disc 1.0} trace0)]
      (is (approx= (:acc expected)
                   (get-in dur-roll [:candidate-scores 0 :efe]))
          "rollout discounts each step by prior duration-discount products"))
    (is (approx= 3.0 (get-in meta-exp [:terms :expected-duration])))
    (is (approx= (* 0.5 (Math/pow (/ 1.0 1.5) 2.0))
                 (get-in meta-exp [:terms :duration-discount]))
        "Gamma expected duration-discount uses exact shifted-NB moment")
    (is (approx= (Math/pow 0.5 3.0)
                 (get-in meta-mean [:terms :duration-discount]))
        "mean mode uses gamma^E[tau]")
    (is (> (double (get-in meta-exp [:terms :duration-discount]))
           (double (get-in meta-mean [:terms :duration-discount])))
        "exact E[gamma^tau] exceeds gamma^E[tau] by convexity")
    (is (approx= 6.0 (get-in meta-exp [:terms :duration-cost])))
    (is (approx= 2.0 (get-in none-cost [:terms :duration-cost]))
        "duration-cost-mode :none leaves base action cost")
    (is (thrown? Exception (efe/rollout m (assoc base :action-durations 0.5))))
    (is (thrown? Exception (efe/rollout m (assoc base :action-durations {0 -1.0}))))
    (is (thrown? Exception (efe/rollout m (assoc base :action-durations
                                                {0 {:shape -1.0 :rate 1.0}}))))
    (is (thrown? Exception (efe/rollout m (assoc base :action-durations
                                                {0 {:mean 0.5}}))))
    (is (thrown? Exception (efe/rollout m (assoc base :duration-discount-mode :bad))))
    (is (thrown? Exception (efe/rollout m (assoc base :duration-cost-mode :bad))))))

(deftest efe-root-action-durations-do-not-leak-into-continuations
  (let [m (informative-model)
        result (efe/rollout
                m {:state-belief [0.5 0.5] :preferences [0.0 0.0]
                   :horizon 2 :gamma 0.5
                   :root-action-durations {0 2.0 1 3.0}})
        trace (get-in result [:candidate-scores 0 :trace])]
    (is (approx= 2.0 (get-in trace [0 :terms :expected-duration])))
    (is (not (contains? (:terms (second trace)) :expected-duration)))
    (is (not (contains? (second trace) :duration)))))

(deftest a-duration-known-only-for-now-discounts-all-that-follows
  ;; Nothing happens here but that actions cost 1 and 3. Two later steps come to
  ;; 1 + 0.5 * 1 = 1.5, as the cheaper one is taken.
  (let [m (b/make-action-model {:actions 2 :states 1 :outcomes 1 :prior 1.0 :forget 1.0})
        base {:state 0 :preferences [0.0] :horizon 3 :gamma 0.5 :costs [1.0 3.0]}
        same? (fn [expected opts]
                (every? true? (for [open-loop? [false true]
                                    :let [{:keys [efes]} (efe/rollout m (merge base opts {:open-loop? open-loop?}))]]
                                (every? true? (map #(approx= %1 (efes %2)) expected [0 1])))))]
    (is (same? [1.75 3.75] {}) "1 + 0.5 * 1.5 and 3 + 0.5 * 1.5")
    (testing "if it takes 3 steps it costs 3 times as much, and what follows counts 0.5 ^ 3"
      (is (same? [3.1875 3.75] {:root-action-durations {0 3.0}}) "3 + 0.125 * 1.5")
      (is (same? [3.1875 3.75] {:root-action-durations {0 {:mean 3.0}}}))
      (is (same? [3.1875 9.1875] {:root-action-durations 3.0}) "9 + 0.125 * 1.5")
      (is (same? [3.3333333333 3.75] {:root-action-durations {0 {:shape 2.0 :rate 1.0}}})
          "3 on average, for which 0.5 * (1 / 1.5) ^ 2 = 0.2222222222 is to be expected")
      (is (same? [1.1875 3.75] {:root-action-durations {0 3.0} :duration-cost-mode :none})))
    (testing "what is not known for now is as in general"
      ;; two later steps of 2 come to 2 + 0.25 * 2 = 2.5
      (is (same? [3.3125 6.625] {:action-durations 2.0 :root-action-durations {0 3.0}})
          "3 + 0.125 * 2.5 and 2 * 3 + 0.25 * 2.5")
      (is (same? [2.625 6.625] {:action-durations {0 2.0 1 2.0} :root-action-durations {}})
          "2 + 0.25 * 2.5"))))

(deftest efe-top-down-state-prior-and-attenuation
  (let [m (topdown-model)
        base {:state 0 :preferences [2.0 0.0] :horizon 2 :gamma 0.95
              :costs [0.0 0.0]}
        prior {:state-prior {1 5.0} :state-prior-precision 1.0}
        no-prior (efe/rollout m base)
        with-prior (efe/rollout m (merge base prior))
        zero-prior (efe/rollout m (merge base {:state-prior {1 5.0}
                                               :state-prior-precision 0.0}))
        step-base (efe/step-efe m 1 [1.0 0.0] [2.0 0.0] base)
        step-prior (efe/step-efe m 1 [1.0 0.0] [2.0 0.0] (merge base prior))
        quiet (goals/attenuate-top-down-precision
               {:precision-raw 1.5 :surprise 0.0
                :drive-features
                {:total-drive 0.0
                 :needs {:health {:drive 0.0 :floor-proximity 0.0
                                  :urgency 0.0}}}})
        threat (goals/attenuate-top-down-precision
                {:precision-raw 1.5 :surprise 0.0
                 :drive-features
                 {:total-drive 0.95
                  :needs {:health {:drive 0.95 :floor-proximity 0.0
                                   :urgency 0.0}}}})
        floor (goals/attenuate-top-down-precision
               {:precision-raw 1.5 :surprise 0.0
                :drive-features
                {:total-drive 0.0
                 :needs {:health {:drive 0.0 :floor-proximity 1.0
                                  :urgency 0.0}}}})
        surprise (goals/attenuate-top-down-precision
                  {:precision-raw 1.5 :drive-features {:total-drive 0.0 :needs {}}
                   :surprise 1.0 :surprise-scale 1.0})
        r-gated (efe/rollout m (merge base prior
                                      {:state-prior-precision (:precision threat)}))
        r-cleared (efe/rollout m (merge base prior
                                        {:state-prior-precision (:precision quiet)}))]
    (is (= 0 (:chosen no-prior)))
    (is (not (contains? (:terms step-base) :top-down)))
    (is (= 1 (:chosen with-prior))
        "positive potential on state 1 biases selection toward its action")
    (is (= 0 (:chosen zero-prior))
        "zero top-down precision is neutral")
    (is (= (:scores no-prior) (:scores zero-prior)))
    (is (neg? (double (get-in step-prior [:terms :top-down]))))
    (is (pos? (double (get-in step-prior [:terms :state-prior-scalar]))))
    (is (approx= (double (get-in step-base [:terms :total-efe]))
                 (- (double (get-in step-prior [:terms :total-efe]))
                    (double (get-in step-prior [:terms :top-down]))))
        "top-down enters total EFE additively without changing other terms")
    (is (approx= 1.5 (:precision quiet)))
    (is (approx= 1.0 (:gate quiet)))
    (is (approx= 0.0 (:precision threat)))
    (is (approx= 0.0 (:precision floor)))
    (is (<= 0.0 (double (:precision surprise)) 1.5))
    (is (< (double (:precision surprise)) 1.5))
    (is (= 0 (:chosen r-gated))
        "attenuated top-down lets local preference override")
    (is (= 1 (:chosen r-cleared))
        "cleared threat restores top-down bias")
    (is (thrown? Exception
                 (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                               (merge base {:state-prior [1.0]
                                            :state-prior-precision 1.0}))))
    (is (thrown? Exception
                 (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                               (merge base {:state-prior {1 1.0}
                                            :state-prior-precision -1.0}))))
    (is (thrown? Exception
                 (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                               (merge base {:state-prior {1 Double/NaN}
                                            :state-prior-precision 1.0}))))
    (is (thrown? Exception
                 (efe/step-efe m 0 [1.0 0.0] [0.0 0.0]
                               (merge base {:state-prior {1 1.0}}))))))

(deftest unused-capacity-is-not-novel
  (let [model (fn [capacity]
                (reduce (fn [m _] (b/action-model-update m 0 0 1 0))
                        (b/make-action-model
                         {:actions 1 :states capacity :outcomes 2
                          :active-state-indices [0 1 2]})
                        (range 10)))
        small (model 8)
        large (model 64)
        novelty #(efe-model/transition-dirichlet-row-novelty % 0 0)]
    (is (= (novelty small) (novelty large))
        "what is left to learn does not depend on the size of the table")
    (testing "novelty and prediction describe the same row"
      (let [alphas (b/transition-row-alphas large 0 0)
            total (reduce + alphas)
            probs (b/transition-probs large 0 0)]
        (is (every? #(< (Math/abs (double %)) 1.0e-9)
                    (map #(- (/ %1 total) %2) (butlast alphas) probs)))
        (is (< (Math/abs (- (/ (last alphas) total)
                            (reduce + (drop 3 probs)))) 1.0e-9))))))
