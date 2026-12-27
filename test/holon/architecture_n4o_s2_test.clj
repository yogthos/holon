(ns holon.architecture-n4o-s2-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.decision :as decision]
            [holon.agent.habitual :as habitual]
            [holon.region.belief :as belief]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-7))

(defn- synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- efe-model [good-action]
  (let [m (belief/make-action-model
           {:actions 2 :states 1 :outcomes 2 :prior 0.0001 :forget 1.0})
        rows (vec (for [a (range 2) o (range 2)]
                    (* 1000.0 (if (= o (if (= a good-action) 1 0)) 1.0 0.0))))]
    (assoc m :transition-counts (vec (repeat 2 1000.0))
           :outcome-counts rows :observations 4000)))

(defn- ll-props [overrides]
  (merge {:habitual {:scores {0 2.0 1 -2.0}}
          :combination-mode :log-linear
          :log-habitual-weight 1.0
          :log-habitual-warmup 0.0
          :log-efe-precision 1.0
          :log-efe-temperature 1.0
          :log-arbiter-precision 1.0
          :log-skill-weight 1.0
          :log-prob-floor 1.0e-12
          :log-extra-weights {}
          :selection-mode :argmax}
         overrides))

(deftest arbiter-proposal-preserves-precision-and-variance
  (let [a0 (-> (arbiter/make-arbiter
                {:feature-width 4 :prior-var 0.04 :sigma2 0.02
                 :forget 1.0 :explore :greedy :tau 1.0})
               (arbiter/add-candidate 0)
               (arbiter/add-candidate 1)
               (arbiter/observe 0 [0 1] 1.0)
               (arbiter/observe 1 [2 3] -0.5))
        [_ info] (arbiter/select a0 {0 [0 1] 1 [2 3]})
        [_ prop] (habitual/arbiter-proposal a0 {0 [0 1] 1 [2 3]})]
    (is (= (:precisions info) (:precisions prop)))
    (is (= (:vars info) (:vars prop)))
    (is (= (:sds info) (:sds prop)))
    (is (every? #(pos? (double %)) (vals (:precisions prop))))))

(deftest log-linear-is-the-only-combination-mode
  (let [efe {:scores {0 -1.0 1 -2.0} :uncertainty 0.2}
        props {:habitual {:scores {0 0.5 1 -0.5}}
               :arbiter {:scores {0 0.1 1 -0.1}}}
        r0 (decision/combine-proposals efe props)]
    (is (= :log-linear (:combination-mode r0)))
    (is (= :precision-weighted (:planning-mode r0)))
    (is (contains? r0 :policy-complexity))
    (is (approx= 1.0 (reduce + (vals (:scores r0)))))
    (is (thrown? Exception
                 (decision/combine-proposals
                  efe (assoc props :combination-mode :linear))))
    (is (thrown? Exception
                 (decision/combine-proposals
                  efe (assoc props :combination-mode :bogus))))))

(deftest log-linear-fusion-uses-efe-scores-and-continuous-precision
  (let [efe {:scores {0 -5.0 1 -1.0} :efes {0 5.0 1 1.0}
             :uncertainty 0.05 :margin 4.0}
        sign-res (decision/combine-proposals
                  efe (ll-props {:habitual nil :log-efe-precision 2.0}))]
    (is (= 1 (:action sign-res))
        "EFE :scores are -total-efe so higher is better, not :efes")
    (is (approx= 1.0 (reduce + (vals (:scores sign-res)))))
    (is (= :log-linear (:combination-mode sign-res)))
    (is (= :precision-weighted (:planning-mode sign-res))))
  (testing "sharp habitual voter resists noisy EFE"
    (let [res (decision/combine-proposals
               {:scores {0 -1.0 1 -0.99} :uncertainty 0.9}
               (ll-props {:habitual {:scores {0 3.0 1 -3.0}}
                          :log-habitual-weight 2.0}))]
      (is (= 0 (:action res)))
      (is (> (get-in res [:scores 0]) 0.85))
      (is (> (get-in res [:scores 0]) (get-in res [:scores 1])))))
  (testing "the policy posterior is softmax(ln E - gamma G)"
    (let [G {0 1.0 1 2.0 2 3.0 3 3.0}
          post (fn [gamma pu]
                 (:scores (decision/combine-proposals
                           {:scores (update-vals G -) :uncertainty pu}
                           {:habitual {:scores {0 0.0 1 0.0 2 0.0 3 0.0}}
                            :log-efe-precision gamma})))
          exact (fn [gamma]
                  (let [w (update-vals G #(Math/exp (- (* gamma (double %)))))
                        z (reduce + (vals w))]
                    (update-vals w #(/ % z))))]
      (doseq [gamma [0.5 1.0 2.0] pu [0.0 0.5 1.0] a (range 4)]
        (is (approx= (get (exact gamma) a) (get (post gamma pu) a))
            "the planner's own entropy does not discount it again"))
      (is (thrown? Exception
                   (decision/combine-proposals
                    {:scores {0 -1.0 1 1.0}} (ll-props {:log-efe-temperature 0.0}))))
      (is (thrown? Exception
                   (decision/combine-proposals
                    {:scores {0 -1.0 1 1.0}} (ll-props {:log-habitual-weight -1.0}))))))
  (testing "habitual ramp warms prior weight with step"
    (let [base {:scores {0 -1.0 1 1.0} :uncertainty 0.0}
          props (ll-props {:habitual {:scores {0 1.0 1 -1.0}}
                           :log-habitual-weight 3.0
                           :log-efe-precision 1.5
                           :log-habitual-warmup 10.0})
          prob1 (fn [step]
                  (get-in (decision/combine-proposals
                           base (assoc props :habitual-step step))
                          [:scores 1]))
          p0 (prob1 0)
          p10 (prob1 10)
          p100 (prob1 100)]
      (is (> p0 p10 p100)
          "habitual prior weight ramps monotonically with step"))))

(deftest log-linear-complexity-and-precision-weighted-arbiter
  (let [efe {:scores {0 -2.0 1 2.0} :uncertainty 0.0}
        hab {:scores {0 1.0 1 -1.0}}
        habit-only (decision/combine-proposals
                    efe (ll-props {:habitual hab
                                   :log-habitual-weight 1.0
                                   :log-efe-precision 0.0}))
        override (decision/combine-proposals
                  efe (ll-props {:habitual hab
                                 :log-habitual-weight 0.2
                                 :log-efe-precision 4.0}))]
    (is (approx= 0.0 (double (:policy-complexity habit-only))))
    (is (= 0 (:action habit-only)))
    (is (= 1 (:action override)))
    (is (> (double (:policy-complexity override)) 0.0)))
  (testing "arbiter precision amplifies trusted posterior value"
    (let [base {:scores {0 0.0 1 0.0} :uncertainty 0.0}
          props (ll-props {:habitual nil :log-efe-precision 0.0
                           :log-arbiter-precision 1.0
                           :log-skill-weight 0.0})
          equal-prec (decision/combine-proposals
                      base (assoc props :arbiter
                                  {:means {0 0.9 1 0.4}
                                   :precisions {0 1.0 1 1.0}}))
          skewed (decision/combine-proposals
                  base (assoc props :arbiter
                              {:means {0 0.9 1 0.4}
                               :precisions {0 100.0 1 1.0}}))
          high-prec-lower-mean (decision/combine-proposals
                                base (assoc props :arbiter
                                            {:means {0 0.2 1 0.3}
                                             :precisions {0 100.0 1 1.0}}))]
      (is (= 0 (:action equal-prec)))
      (is (> (get-in skewed [:scores 0])
             (get-in equal-prec [:scores 0])))
      (is (= 0 (:action high-prec-lower-mean))
          "precision-weighted arbiter trusts the high-precision estimate"))))

(deftest log-linear-normalizes-bare-arbiter-and-skill-proposals
  (let [efe {:scores {0 0.0 1 0.0} :uncertainty 0.0}
        base (ll-props {:habitual nil :log-efe-precision 0.0
                        :log-arbiter-precision 1.0
                        :log-skill-weight 1.0})]
    (doseq [[label arb] [["bare map" {0 -2.0 1 2.0}]
                         ["vector" [-2.0 2.0]]
                         ["values" {:values {0 -2.0 1 2.0}}]
                         ["probs" {:probs {0 0.1 1 0.9}}]]]
      (let [res (decision/combine-proposals
                 efe (assoc base :arbiter arb))]
        (is (= 1 (:action res))
            (str "log-linear arbiter " label " proposal should not zero out"))
        (is (> (get-in res [:scores 1]) (get-in res [:scores 0])))))
    (doseq [[label skill] [["bare map" {0 -2.0 1 2.0}]
                           ["vector" [-2.0 2.0]]
                           ["values" {:values {0 -2.0 1 2.0}}]
                           ["probs" {:probs {0 0.1 1 0.9}}]]]
      (let [res (decision/combine-proposals
                 efe (assoc base :skill skill))]
        (is (= 1 (:action res))
            (str "log-linear skill " label " proposal should not zero out"))
        (is (> (get-in res [:scores 1]) (get-in res [:scores 0])))))))

(deftest log-linear-arbiter-uses-thompson-scores-and-absolute-precision
  (let [efe {:scores {0 0.0 1 0.0} :uncertainty 0.0}
        props (ll-props {:habitual nil :log-efe-precision 0.0
                         :log-arbiter-precision 1.0
                         :log-skill-weight 0.0})]
    (testing "Thompson :scores take precedence over posterior :means"
      (let [res (decision/combine-proposals
                 efe (assoc props :arbiter
                            {:means {0 2.0 1 0.0}
                             :scores {0 0.0 1 1.0}
                             :precisions {0 1.0 1 1.0}}))]
        (is (= 1 (:action res)))
        (is (> (get-in res [:scores 1]) (get-in res [:scores 0])))))
    (testing "overall arbiter precision scale affects influence"
      (let [gap (fn [prec]
                  (let [res (decision/combine-proposals
                             efe (assoc props :arbiter
                                        {:scores {0 0.9 1 0.4}
                                         :precisions {0 prec 1 prec}}))]
                    (- (get-in res [:scores 0])
                       (get-in res [:scores 1]))))
            untrained (gap 0.01)
            trained (gap 100.0)]
        (is (pos? (double untrained)))
        (is (> (double trained) (double untrained))
            (str "trained precision gap " trained
                 " should exceed untrained " untrained))))))

(deftest generic-extra-proposal-slots-merge-through-log-linear-weights
  (let [efe {:scores {0 1.0 1 -1.0} :uncertainty 0.1}
        extra {:tm-motor {:scores {0 -1.0 1 3.0}}}
        ll (decision/combine-proposals
            {:scores {0 0.0 1 0.0} :uncertainty 0.0}
            (ll-props {:habitual nil :log-efe-precision 0.0
                       :log-skill-weight 0.0 :extra-proposals extra
                       :log-extra-weights {:tm-motor 1.0}}))]
    (is (= 1 (:action ll)))
    (is (= {0 -1.0 1 3.0} (get-in ll [:proposal-scores :tm-motor])))
    (is (contains? (:proposal-distributions ll) :tm-motor))
    (is (approx= 1.0 (get-in ll [:weights :tm-motor])))
    (is (approx= 1.0 (reduce + (vals (:scores ll)))))))

(deftest decide-forwards-habitual-step-and-extra-proposals
  (testing "habitual step drives log-linear warmup ramp"
    (let [m (efe-model 0)
          hab (assoc (habitual/make-habitual
                      {:actions 2 :n-inputs 8 :tau 1.0})
                     :weights {1 {0 3.0}}
                     :step 0)
          base {:action-model m :phi [0]
                :efe-opts {:state 0 :preferences [0.0 2.0]
                           :horizon 2 :gamma 0.9 :costs [0.0 0.0]}
                :habitual hab
                :combine {:combination-mode :log-linear
                          :log-habitual-weight 4.0
                          :log-habitual-warmup 10.0
                          :log-efe-precision 1.0
                          :log-prob-floor 1.0e-12
                          :selection-mode :argmax}}
          r0 (decision/decide base)
          r20 (decision/decide
               (assoc-in base [:habitual :step] 20))]
      (is (= :log-linear (get-in r0 [:selection :combination-mode])))
      (is (= 0 (:action r0)))
      (is (= 1 (:action r20)))
      (is (> (double (get-in r20 [:selection :policy-complexity])) 0.0))))
  (testing "extra proposal slot passes through decide and selection"
    (let [m (efe-model 0)
          r (decision/decide
             {:action-model m :phi [0]
              :efe-opts {:state 0 :preferences [0.0 2.0]
                         :horizon 2 :gamma 0.9 :costs [0.0 0.0]}
              :combine {:log-habitual-weight 0.0
                        :log-efe-precision 0.0
                        :log-arbiter-precision 0.0
                        :log-skill-weight 0.0
                        :log-extra-weights {:tm-motor 1.0}}
              :extra-proposals {:tm-motor {:scores {0 -2.0 1 2.0}}}})]
      (is (= 1 (:action r)))
      (is (= 1 (:action (:selection r))))
      (is (contains? (get-in r [:selection :proposal-distributions])
                     :tm-motor)))))

(defn- distill-phi [] [0 1])

(defn- distill-selection [p0 p1 margin unc]
  {:action-probs {0 p0 1 p1} :margin margin :uncertainty unc})

(deftest habitual-distill-clipped-and-gated
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 4 :tau 1.0})
        phi (distill-phi)
        high (distill-selection 0.05 0.95 2.0 0.1)
        opts {:rate 0.5 :min-confidence 0.75 :min-margin 0.1
              :max-uncertainty 0.25 :max-delta 0.1}
        h1 (habitual/distill h0 phi high opts)
        h-zero (habitual/distill h0 phi high (assoc opts :rate 0.0))
        low-conf (habitual/distill
                  h0 phi (distill-selection 0.5 0.5 2.0 0.1) opts)
        low-margin (habitual/distill
                    h0 phi (distill-selection 0.05 0.95 0.0 0.1) opts)
        high-unc (habitual/distill
                  h0 phi (distill-selection 0.05 0.95 2.0 0.5) opts)
        clipped (habitual/distill
                 h0 phi high (assoc opts :max-delta 0.03))]
    (is (= {} (:weights h0) (:choice-weights h0) (:weights h1))
        "distill is pure and does not mutate its input, nor what an action is worth")
    (is (= h0 h-zero)
        "zero rate returns habitual state unchanged")
    (is (= h0 low-conf))
    (is (= h0 low-margin))
    (is (= h0 high-unc))
    (is (= 1 (long (:distill-step h1))))
    (is (= 0 (long (:step h1)))
        "distillation does not advance TD step")
    (is (> (double (get-in h1 [:choice-weights 1 0])) 0.0))
    (is (< (double (get-in h1 [:choice-weights 0 0])) 0.0))
    (is (<= (reduce max 0.0 (map #(Math/abs (double %))
                                  (vals (get (:choice-weights h1) 1 {}))))
            (+ 0.1 1.0e-12)))
    (is (<= (reduce max 0.0 (map #(Math/abs (double %))
                                  (vals (get (:choice-weights clipped) 1 {}))))
            (+ 0.03 1.0e-12))
        "per-update delta is clipped to max-delta")
    (is (> (get-in (habitual/propose h1 phi) [:probs 1]) 0.5)
        "distilled policy moves toward the high-confidence EFE posterior")
    (is (= h1 (edn/read-string (pr-str h1))))
    (is (= h1 (habitual/restore (habitual/snapshot h1))))
    (is (thrown? Exception
                 (habitual/distill h0 phi high (assoc opts :max-delta 0.0))))))

(deftest habitual-distill-normalizes-per-active-feature
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 64 :tau 1.0})
        selection (distill-selection 0.05 0.95 2.0 0.1)
        opts {:rate 0.5 :min-confidence 0.75 :min-margin 0.1
              :max-uncertainty 0.25 :max-delta 0.1}
        single-phi [0]
        wide-phi (vec (range 50))
        single (habitual/distill h0 single-phi selection opts)
        wide (habitual/distill h0 wide-phi selection opts)
        q0 (habitual/action-values h0 wide-phi)
        q-single (habitual/action-values single single-phi)
        q-wide (habitual/action-values wide wide-phi)]
    (is (approx= 0.1 (- (nth q-wide 1) (nth q0 1)))
        "clipped distill delta is a total Q movement, not per-bit amplification")
    (is (approx= -0.1 (- (nth q-wide 0) (nth q0 0))))
    (is (<= (reduce max 0.0
                    (map #(Math/abs (double %))
                         (vals (get-in wide [:choice-weights 1] {}))))
            (+ (/ 0.1 50.0) 1.0e-12))
        "per-feature weight delta is divided by 50 active features")
    (let [probs-single (:probs (habitual/propose single single-phi))
          probs-wide (:probs (habitual/propose wide wide-phi))]
      (is (approx= (get probs-single 0) (get probs-wide 0)))
      (is (approx= (get probs-single 1) (get probs-wide 1))
          "policy movement is invariant to active SDR width given total delta")
      (is (< (get probs-wide 1) 0.9)
          "50-bit SDR distillation does not saturate softmax"))
    (doseq [a (range 2)]
      (is (approx= (nth q-single a) (nth q-wide a))))
    (let [clipped (habitual/distill h0 wide-phi selection
                                    (assoc opts :max-delta 0.03))
          q-clipped (habitual/action-values clipped wide-phi)]
      (is (approx= 0.03 (- (nth q-clipped 1) (nth q0 1)))
          "max-delta clips total row update while preserving per-feature scaling"))))

(deftest runtime-threads-selection-efe-and-posterior-distill
  (let [base (synthetic-opts)
        std (rt/standard-collaborators
             {:action-space (:action-space base)
              :descriptor (:descriptor base)
              :config (:config base)})
        learn-fn (:learn std)
        seen (atom nil)
        opts (assoc base
                    :collaborators
                    {:learn (fn [ctx]
                              (reset! seen ctx)
                              (learn-fn ctx))})
        r1 (rt/step (rt/make-runtime opts))]
    (is (some? r1))
    (is (map? (:selection @seen)))
    (is (map? (:efe @seen))))
  (testing "unified log-linear policy is the runtime path and distillation is configurable"
    (let [base (update (synthetic-opts) :env
                       (fn [env]
                         (update env :step
                                 (fn [step-fn]
                                   (fn [e a]
                                     (assoc (step-fn e a) :terminal? true))))))
          base (assoc-in base [:config :consolidation :enabled?] true)
          run (fn [cfg]
                (-> (rt/make-runtime (update base :config merge cfg))
                    rt/step rt/step))
          r0 (run {:habitual-distill-min-confidence 0.0
                   :habitual-distill-min-margin 0.0
                   :habitual-distill-max-uncertainty 1.0})
          off (run {:habitual-distill-rate 0.0})]
      (is (= :log-linear (get-in r0 [:decision :selection :combination-mode])))
      (is (contains? (:selection (:decision r0)) :policy-complexity))
      (is (contains? (:telemetry r0) :policy-complexity))
      (is (pos? (long (get-in r0 [:habitual :distill-step])))
          "posterior distillation runs when its confidence gates are relaxed explicitly")
      (is (zero? (long (or (get-in off [:habitual :distill-step]) 0)))
          "distill can be disabled explicitly")
      (is (not= (:choice-weights (:habitual r0)) (:choice-weights (:habitual off))))
      (is (= (:weights (:habitual r0)) (:weights (:habitual off)))
          "what an action is worth is learned from reward alone")))
  (testing "distill active changes habitual weights and tracks step"
    (let [base (update (synthetic-opts) :env
                       (fn [env]
                         (update env :step
                                 (fn [step-fn]
                                   (fn [e a]
                                     (assoc (step-fn e a) :terminal? true))))))
          base (assoc-in base [:config :consolidation :enabled?] true)
          run (fn [cfg]
                (-> (rt/make-runtime (update base :config merge cfg))
                    rt/step))
          on (run {:habitual-distill-rate 0.5
                   :habitual-distill-min-confidence 0.3
                   :habitual-distill-min-margin 0.0
                   :habitual-distill-max-uncertainty 1.0
                   :habitual-distill-max-delta 0.05})]
      (is (pos? (long (or (:distill-step (:habitual on)) 0)))
          "confident policy posterior distills into habitual weights")
      (let [sel (get-in on [:decision :selection])
            last-distill (:last-distill (:habitual on))]
        (is (< (Math/abs (- (double (apply max (vals (:scores sel))))
                            (double (:confidence last-distill))))
               1e-12)
            "runtime distillation targets the unified policy posterior")
        (is (= (:planning-uncertainty sel)
               (double (:uncertainty last-distill)))))))
  (testing "frozen learning keeps habitual prior and inference model fixed"
    (let [base (synthetic-opts)
          r0 (rt/make-runtime (update base :config merge {:learn? false}))
          r2 (rt/step (rt/step r0))]
      (is (= (select-keys (:habitual r0) [:weights :choice-weights])
             (select-keys (:habitual r2) [:weights :choice-weights])))
      (is (= (get-in r0 [:inference :emission])
             (get-in r2 [:inference :emission]))))))
