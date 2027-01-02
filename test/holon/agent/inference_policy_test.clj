(ns holon.agent.inference-policy-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.decision :as decision]
            [holon.agent.decision-fusion :as fusion]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.habitual :as habitual]
            [holon.agent.hierarchy-runtime]
            [holon.agent.inference-policy :as policy]
            [holon.columns.temporal-memory :as tm]
            [holon.region.belief :as belief]
            [holon.rng :as rng]
            [holon.sensorimotor :as sm]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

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

(defn- habit []
  (-> (habitual/make-habitual
       {:actions 2 :n-inputs 2 :alpha 0.2 :eta 0.2 :gamma 0.9})
      (assoc :weights {0 {0 1.5} 1 {0 -1.5}})))

(deftest unified-policy-posterior-is-one-log-linear-step
  (let [efe {:scores {0 -1.0 1 -0.5} :uncertainty 0.1 :margin 0.5
             :efes {0 1.0 1 0.5}}
        hab (habit)
        phe [0]
        arb (policy/arbiter-term-proposal
             {:scores {0 0.2 1 0.2}
              :means {0 0.1 1 0.4}
              :precisions {0 30.0 1 30.0}}
             0.04)
        skill (policy/skill-term-proposal {:scores {0 0.0 1 1.0}
                                           :spread 0.5})
        tm (motor-tm)
        action-sdrs {0 [0] 1 [1]}
        apical [0 1]
        base {:efe efe :habitual hab :phi phe
              :arbiter arb :skill skill
              :tm-state tm :tm-action-sdrs action-sdrs
              :apical-input apical :tm-weight 0.25
              :combine {:log-habitual-weight 0.5
                        :log-habitual-warmup 0.0
                        :log-efe-precision 1.0
                        :log-efe-temperature 1.0
                        :log-arbiter-precision 1.0
                        :log-skill-weight 1.0
                        :log-prob-floor 1.0e-12
                        :selection-mode :argmax}}
        tm-prop (policy/tm-term-proposal tm action-sdrs apical)
        res (policy/policy-step base)
        sel (:selection res)
        direct (decision/combine-proposals
                efe (assoc (:combine base)
                           :combination-mode :log-linear
                           :habitual (habitual/propose hab phe {})
                           :habitual-step 0
                           :planning-uncertainty 0.1
                           :arbiter arb
                           :skill skill
                           :extra-proposals {:tm-motor tm-prop}
                           :log-extra-weights {:tm-motor 0.25}))]
    (is (= :log-linear (:combination-mode sel)))
    (is (= :precision-weighted (:planning-mode sel)))
    (is (= 1 (long (:action sel))))
    (is (approx? 1.0 (reduce + 0.0 (vals (:scores sel))) 1e-9))
    (is (= (set [:efe :habitual :arbiter :skill :tm-motor])
           (set (keys (:proposal-scores sel)))))
    (is (= (:scores sel) (:scores direct))
        "policy posterior matches one log-linear decision_fusion step")
    (is (= (:action sel) (:action direct)))
    (is (= (:action sel) (:action res)))
    (is (= (:scores sel) (:policy-posterior res)))))

(deftest distill-target-derives-posterior-probs-margin-and-uncertainty
  (let [sel {:scores {0 0.7 1 0.3} :uncertainty 0.4}
        target (policy/distill-target sel {:efe {:uncertainty 0.9}})
        no-unc (policy/distill-target
                {:scores {0 0.8 1 0.2} :planning-uncertainty 0.25}
                {:efe {:uncertainty 0.9}})]
    (is (= {0 0.7 1 0.3} (:action-probs target)))
    (is (= {0 0.7 1 0.3} (:probs target)))
    (is (approx? 0.4 (:margin target) 1e-12))
    (is (approx? 0.4 (:uncertainty target) 1e-12))
    (is (approx? 0.6 (:margin no-unc) 1e-12))
    (is (approx? 0.25 (:uncertainty no-unc) 1e-12))
    (is (approx? 0.9 (:uncertainty
                      (policy/distill-target {:scores {0 0.5 1 0.5}}
                                             {:efe {:uncertainty 0.9}}))
                 1e-12))))

(deftest arbiter-raw-precision-relative-to-prior-var-and-means
  (let [props {:scores {0 0.0 1 1.0}
               :means {0 2.0 1 0.0}
               :precisions {0 100.0 1 25.0}}
        p04 (policy/arbiter-term-proposal props 0.04)
        p01 (policy/arbiter-term-proposal props 0.01)
        v04 (policy/arbiter-term-proposal
             {:means {0 0.0 1 1.0} :vars {0 0.01 1 0.04}} 0.04)]
    (is (= {0 2.0 1 0.0} (:scores p04))
        ":means preferred over Thompson :scores")
    (is (approx? 4.0 (get-in p04 [:precisions 0]) 1e-9))
    (is (approx? 1.0 (get-in p04 [:precisions 1]) 1e-9))
    (is (approx? 1.0 (get-in p01 [:precisions 0]) 1e-9))
    (is (approx? 0.25 (get-in p01 [:precisions 1]) 1e-9))
    (is (approx? 4.0 (get-in v04 [:precisions 0]) 1e-9))
    (is (approx? 1.0 (get-in v04 [:precisions 1]) 1e-9))
    (testing "arbiter uses its means in the unified posterior"
      (let [efe {:scores {0 0.0 1 0.0} :uncertainty 0.0}
            base {:efe efe :arbiter (policy/arbiter-term-proposal props 0.04)
                  :combine {:log-habitual-weight 0.0
                            :log-efe-precision 0.0
                            :log-arbiter-precision 1.0
                            :log-skill-weight 0.0
                            :selection-mode :argmax}}]
        (is (= 0 (long (:action (policy/policy-posterior base)))))))
    (testing "raw precision-weighted score is not mean-normalized"
      (let [post (fn [scale]
                   (let [efe {:scores {0 0.0 1 0.0} :uncertainty 0.0}
                         arb (policy/arbiter-term-proposal
                              {:scores {0 (* scale -1.0) 1 scale}
                               :precisions {0 50.0 1 50.0}} 0.01)]
                     (policy/policy-posterior
                      {:efe efe :arbiter arb
                       :combine {:log-habitual-weight 0.0
                                 :log-efe-precision 0.0
                                 :log-arbiter-precision 1.0
                                 :log-skill-weight 0.0}})))]
        (is (> (double (get-in (post 10.0) [:scores 1]))
               (double (get-in (post 1.0) [:scores 1])))
            "larger raw weighted scores exert stronger posterior influence")))))

(deftest skill-spread-and-habitual-warmup-distillation
  (let [efe {:scores {0 0.0 1 0.0} :uncertainty 0.0 :margin 0.0}
        base {:efe efe
              :combine {:log-habitual-weight 0.0
                        :log-efe-precision 0.0
                        :log-skill-weight 1.0}}
        s0 (policy/policy-posterior
            (assoc base :skill (policy/skill-term-proposal
                                {:scores {0 0.0 1 1.0} :spread 0.0})))
        skill (policy/skill-term-proposal {:scores {0 0.0 1 1.0} :spread 2.0})
        s2 (policy/policy-posterior (assoc base :skill skill))
        hab (habit)
        warm0 (policy/policy-posterior
               {:efe {:scores {0 0.0 1 1.0} :uncertainty 0.0}
                :habitual hab :phi [0] :habitual-step 0
                :combine {:log-habitual-weight 3.0
                          :log-habitual-warmup 10.0
                          :log-efe-precision 1.0}})
        warm100 (policy/policy-posterior
                 {:efe {:scores {0 0.0 1 1.0} :uncertainty 0.0}
                  :habitual hab :phi [0] :habitual-step 100
                  :combine {:log-habitual-weight 3.0
                            :log-habitual-warmup 10.0
                            :log-efe-precision 1.0}})
        strong-efe {:scores {0 0.0 1 10.0} :uncertainty 0.0 :margin 1.0
                    :efes {0 0.0 1 10.0}}
        distilled (policy/policy-step
                   {:efe strong-efe :habitual hab :phi [0]
                    :distill {:rate 1.0 :min-confidence 0.5
                              :min-margin 0.0 :max-uncertainty 1.0
                              :max-delta 0.5}
                    :combine {:log-habitual-weight 0.0
                              :log-efe-precision 5.0}})
        plain (policy/policy-step
               {:efe strong-efe :habitual hab :phi [0]
                :combine {:log-habitual-weight 0.0
                          :log-efe-precision 5.0}})]
    (is (= {0 0.0 1 1.0} (:scores skill))
        "skill scores are not multiplied by their own spread")
    (is (= 1 (long (:action s2))))
    (is (= (double (get-in s0 [:scores 1]))
           (double (get-in s2 [:scores 1])))
        "spread does not square centered skill logits")
    (is (= 1 (long (:action warm0)))
        "habit weight starts at zero during warmup")
    (is (= 0 (long (:action warm100)))
        "habit prior dominates after warmup")
    (is (> (double (get-in warm100 [:scores 0]))
           (double (get-in warm0 [:scores 0]))))
    (is (true? (:habitual-distilled? distilled)))
    (is (false? (:habitual-distilled? plain)))
    (is (> (double (get-in distilled [:habitual :choice-weights 1 0]))
           (double (get-in plain [:habitual :choice-weights 1 0] 0.0)))
        "confident posterior distilled toward chosen action")
    (is (< (double (get-in distilled [:habitual :choice-weights 0 0]))
           (double (get-in plain [:habitual :choice-weights 0 0] 0.0))))
    (is (= (get-in plain [:habitual :weights]) (get-in distilled [:habitual :weights])))
    (testing "low-confidence posterior skips distillation"
      (let [low (policy/policy-step
                 {:efe {:scores {0 0.0 1 0.1} :uncertainty 0.9 :margin 0.0}
                  :habitual hab :phi [0]
                  :distill {:rate 1.0 :min-confidence 0.9
                            :min-margin 0.5 :max-uncertainty 0.2
                            :max-delta 0.5}
                  :combine {:log-habitual-weight 0.0
                            :log-efe-precision 1.0}})]
        (is (false? (:habitual-distilled? low)))
        (is (= hab (:habitual low)))))))

(deftest arbiter-precision-scales-with-feature-count-and-prior
  (let [feats (fn [] (vec (range 50)))
        arb0 (reduce arbiter/add-candidate
                     (arbiter/make-arbiter
                      {:feature-width 50 :prior-var 0.04 :sigma2 0.01
                       :forget 1.0 :explore :greedy :tau 1.0})
                     [0 1])
        prop-of (fn [a]
                  (second (habitual/arbiter-proposal
                           a {0 (feats) 1 (feats)})))
        untrained (policy/arbiter-term-proposal (prop-of arb0) 0.04)
        arb1 (reduce (fn [a _] (arbiter/observe a 1 (feats) 1.5))
                     arb0 (range 20))
        trained (policy/arbiter-term-proposal (prop-of arb1) 0.04)]
    (is (approx? 1.0 (get-in untrained [:precisions 0]) 1e-6))
    (is (approx? 1.0 (get-in untrained [:precisions 1]) 1e-6))
    (is (approx? 1.0 (get-in trained [:precisions 0]) 1e-6))
    (is (> (double (get-in trained [:precisions 1])) 1.0))
    (is (> (double (get-in trained [:precisions 1]))
           (double (get-in trained [:precisions 0]))))
    (testing "vars fallback normalizes by prior-var without double-counting"
      (let [p (policy/arbiter-term-proposal
               {:scores {0 0.0 1 1.0}
                :vars {0 0.04 1 0.01}} 0.04)]
        (is (approx? 1.0 (get-in p [:precisions 0]) 1e-9))
        (is (approx? 4.0 (get-in p [:precisions 1]) 1e-9))))
    (testing "feature counts normalize summed feature variances"
      (let [p (policy/arbiter-term-proposal
               {:scores {0 0.0 1 1.0}
                :vars {0 0.08 1 0.04}
                :feature-counts {0 2 1 1}} 0.04)]
        (is (approx? 1.0 (get-in p [:precisions 0]) 1e-9))
        (is (approx? 1.0 (get-in p [:precisions 1]) 1e-9))))))

(deftest an-arbiter-counts-the-same-in-both-ways-to-decide
  ;; Action 0 has two features and was rewarded once, with 1. Of that each
  ;; feature takes 0.04 / (2 * 0.04 + 0.02) = 0.4, so the mean is 0.8, and the
  ;; variance goes from 2 * 0.04 to 0.08 * (1 - 0.4) = 0.048. Action 1 is at 0 and
  ;; keeps 0.08. So action 0 is 0.4 above the middle, with a spread of
  ;; sqrt (0.08 + 0.048), and action 1 is 0.4 below, with one of sqrt (0.08 + 0.08):
  ;; 0.4 / 0.3577708764 + 0.4 / 0.4 = 2.1180339887, which leaves
  ;; 1 / (1 + exp (-2.1180339887)) = 0.8926436702 for action 0.
  ;; Rewards counted in units twice as big are half as much, and their variances a
  ;; quarter. That is the same arbiter, and all stays as it is.
  (let [features {0 [0 1] 1 [2 3]}
        rewarded (fn [reward prior-var sigma2]
                   (-> (reduce arbiter/add-candidate
                               (arbiter/make-arbiter {:feature-width 4 :prior-var prior-var :sigma2 sigma2
                                                      :forget 1.0 :explore :greedy})
                               [0 1])
                       (arbiter/observe 0 [0 1] reward)))
        combine {:log-habitual-weight 0.0 :log-efe-precision 0.0 :selection-mode :argmax}
        decide #(decision/decide
                 (merge {:action-model (belief/make-action-model {:actions 2 :states 1 :outcomes 1})
                         :efe-opts {:state 0 :preferences [0.0] :horizon 2}
                         :combine combine}
                        %))
        chances #(get-in (decide %) [:selection :scores])]
    (doseq [[reward prior-var sigma2] [[1.0 0.04 0.02] [0.5 0.01 0.005]]
            :let [arb (rewarded reward prior-var sigma2)
                  proposal (second (habitual/arbiter-proposal arb features))
                  direct (chances {:arbiter arb :arbiter-features features})]]
      (testing (str "reward " reward ", prior variance " prior-var)
        (is (approx? 0.8926436702 (get direct 0) 1e-9))
        (is (= direct (:scores (policy/policy-posterior
                                {:efe {:scores {0 0.0 1 0.0}} :arbiter proposal :combine combine})))
            "the policy posterior says the same")
        (is (= direct (chances {:arbiter-proposal proposal}))
            "and so does a proposal made beforehand")
        (is (= direct (chances {:arbiter-proposal (dissoc proposal :precisions)}))
            "also if it only has variances")
        (is (= direct (chances {:arbiter-proposal (policy/arbiter-term-proposal proposal)}))
            "what is relative already is taken as it is")))
    (testing "without a word on how sure it is, scores count as they are"
      ;; 1 / (1 + exp (-1))
      (doseq [proposal [{0 1.0 1 0.0} [1.0 0.0] {:scores {0 1.0 1 0.0}}
                        (policy/arbiter-term-proposal {:scores {0 1.0 1 0.0}})]]
        (is (approx? 0.7310585786 (get (chances {:arbiter-proposal proposal}) 0) 1e-9))))))

(defn- vote
  "The chances of the actions by nothing but what an arbiter says."
  [proposal]
  (:scores (decision/combine-proposals nil {:arbiter proposal :selection-mode :argmax})))

(defn- ahead
  "How far the logit of action `a` is above the one of action `b`."
  [chances a b]
  (- (Math/log (get chances a)) (Math/log (get chances b))))

(defn- leaning
  "How far the vote of an arbiter leans to action 0 rather than 1."
  [proposal]
  (ahead (vote proposal) 0 1))

(deftest an-arbiter-leans-less-the-surer-it-is
  ;; Both actions pay 0.5. The variance of a payoff was 0.09 before anything was
  ;; learned, and v of it is left. The mean of action 0 is off by as much as it
  ;; may well be, sqrt v, and the vote leans to it by sqrt (v / (0.09 + v)):
  ;;   v 0.09     sqrt (0.09 / 0.18)     = 0.7071067812
  ;;   v 0.01     sqrt (0.01 / 0.10)     = 0.3162277660
  ;;   v 0.0001   sqrt (0.0001 / 0.0901) = 0.0333148302
  ;; What was drawn does not count, or the vote would be another each time.
  (doseq [[v expected] [[0.09 0.7071067812] [0.01 0.3162277660] [0.0001 0.0333148302]]
          drawn [0.0 0.5 3.0]]
    (is (approx? expected
                 (leaning {:means {0 (+ 0.5 (Math/sqrt v)) 1 0.5}
                           :scores {0 0.5 1 drawn}
                           :vars {0 v 1 v} :prior-var 0.09})
                 1e-9)
        (str "variance " v ", drawn " drawn))))

(def ^:private known-by
  "The features each of two actions goes by. In rooms: the hall, and the door on
  the left or on the right. In algebra: a sum, one unknown, and to take away from
  both sides or to divide them."
  {"rooms" {0 [0 1] 1 [0 2]}
   "algebra" {0 [0 1 2] 1 [0 1 3]}})

(defn- leanings
  "How far the vote leans in each of 40 runs, after both actions were tried `n`
  times and paid 1 or nothing by the same coin."
  [features n]
  (mapv (fn [run]
          (let [coin (rng/make-rng (inc run))
                arb (reduce arbiter/add-candidate
                            (arbiter/make-arbiter {:feature-width 4 :prior-var 0.04 :sigma2 0.25
                                                   :forget 1.0 :seed (inc run)})
                            [0 1])
                arb (reduce #(arbiter/observe %1 %2 (features %2)
                                              (if (< (rng/next-double! coin) 0.5) 1.0 0.0))
                            arb (take (* 2 n) (cycle [0 1])))]
            (leaning (second (habitual/arbiter-proposal arb features)))))
        (range 40)))

(deftest chance-moves-the-vote-of-an-arbiter-less-the-more-it-has-seen
  ;; Both actions pay the same, so wherever the vote leans, it is by chance.
  (doseq [[world features] known-by
          :let [spreads (mapv #(let [xs (leanings features %)]
                                 (Math/sqrt (/ (reduce + (map * xs xs)) (count xs))))
                              [4 32 256])]]
    (is (apply > spreads) (str world " " spreads))
    (is (< (peek spreads) (* 0.5 (first spreads))) (str world " " spreads))))

(deftest the-vote-of-an-arbiter-takes-nothing-from-chance
  (doseq [[world features] known-by
          explore [:thompson :greedy]
          :let [arb (-> (reduce arbiter/add-candidate
                                (arbiter/make-arbiter {:feature-width 4 :prior-var 0.04 :sigma2 0.25
                                                       :explore explore :seed 7})
                                [0 1])
                        (arbiter/observe 1 (features 1) 1.0))
                [after proposal] (habitual/arbiter-proposal arb features)]]
    (testing (str world " " explore)
      (is (= (vec (:rng arb)) (vec (:rng after))) "nothing is drawn that does not count")
      (is (= (:means proposal) (:scores proposal)))
      (is (= 1 (:action proposal)) "it proposes what paid"))))

(deftest a-prior-without-variance-is-refused
  ;; Nothing could be learned from there, and one over its spread has no limit.
  (doseq [prior-var [0.0 -0.1 Double/NaN Double/POSITIVE_INFINITY]
          :let [proposal {:means {0 1.0 1 0.0} :vars {0 0.01 1 0.04} :prior-var prior-var}]]
    (testing (str "prior variance " prior-var)
      (is (thrown? Exception (arbiter/make-arbiter {:feature-width 4 :prior-var prior-var})))
      (is (thrown? Exception (policy/arbiter-term-proposal proposal)))
      (is (thrown? Exception (vote proposal)))
      (is (thrown? Exception (vote (assoc proposal :normalized? true :precisions {0 1.0 1 1.0})))))))

(deftest a-precision-that-is-none-is-refused
  (doseq [precision [Double/NaN Double/POSITIVE_INFINITY -1.0 nil]
          normalized? [true false]]
    (is (thrown? Exception (vote {:means {0 1.0 1 0.0} :precisions {0 precision 1 1.0}
                                  :prior-var 0.04 :normalized? normalized?}))
        (str precision (when normalized? ", relative")))))

(deftest an-action-the-arbiter-is-silent-on-counts-as-one-it-never-tried
  ;; Of action 1 it does not say how sure it is, so that is as open as it was
  ;; before anything was learned. All in units of the payoff, as for action 0:
  ;; 0.05 / sqrt (0.04 + 0.01) + 0.05 / sqrt (0.04 + 0.04).
  (let [means {0 0.6 1 0.5}]
    (doseq [[how proposal] {"variances" {:vars {0 0.01}}
                            "precisions" {:precisions {0 100.0}}
                            "relative precisions" {:precisions {0 4.0} :normalized? true}}
            :let [proposal (merge {:means means :prior-var 0.04} proposal)]]
      (is (approx? 0.4003834930 (leaning proposal) 1e-9) how)
      (is (approx? 0.4003834930 (leaning (if (:normalized? proposal)
                                           proposal
                                           (policy/arbiter-term-proposal proposal))) 1e-9)
          (str how ", made relative")))))

(deftest a-constant-on-all-rewards-does-not-move-the-vote-of-an-arbiter
  ;; The means are 0.1 apart and so 0.05 from the middle. The variances with the
  ;; one from before are 0.04 + 0.01 and 0.04 + 0.04:
  ;;   0.05 / sqrt 0.05 + 0.05 / sqrt 0.08 = 0.2236067977 + 0.1767766953
  (doseq [more [0.0 1.0 10.0 -10.0]]
    (is (approx? 0.4003834930
                 (leaning {:means {0 (+ more 0.6) 1 (+ more 0.5)}
                           :vars {0 0.01 1 0.04} :prior-var 0.04})
                 1e-9)
        (str more " more"))
    ;; The same with an action the habit knows of and the arbiter does not. That
    ;; one is left where it is, so the logits are 0.2236067977, -0.1767766953, 0.
    (let [chances (:scores (decision/combine-proposals
                            nil {:habitual {0 0.0 1 0.0 2 0.0} :selection-mode :argmax
                                 :arbiter {:means {0 (+ more 0.6) 1 (+ more 0.5)}
                                           :vars {0 0.01 1 0.04} :prior-var 0.04}}))]
      (is (approx? 0.2236067977 (ahead chances 0 2) 1e-9) (str more " more"))
      (is (approx? -0.1767766953 (ahead chances 1 2) 1e-9) (str more " more")))))

(deftest a-sure-arbiter-does-not-get-louder-without-end
  ;; Payoffs 0.2 apart, where 0.2 = sqrt 0.04 was common before anything was
  ;; learned. That is 1 at most, however little is left open.
  (doseq [v [1.0e-3 1.0e-6 1.0e-12]
          :let [lean (leaning {:means {0 0.7 1 0.5} :vars {0 v 1 v} :prior-var 0.04})]]
    (is (<= 0.98 lean 1.0) (str "variance " v " leans by " lean))))

(deftest to-be-surer-of-the-lesser-action-does-not-make-it-the-better-one
  ;; Means 0.8, 0.5 and 0, on average 0.4333. Of the second one the arbiter is
  ;; ten times as sure. 0.3667 / sqrt 0.08 = 1.296 for the first, and
  ;; 0.0667 / sqrt 0.044 = 0.318 for the second.
  (let [chances (vote {:means {0 0.8 1 0.5 2 0.0} :vars {0 0.04 1 0.004 2 0.04} :prior-var 0.04})]
    (is (> (get chances 0) (get chances 1) (get chances 2)))
    (is (approx? (- 1.2963624 0.3178209) (ahead chances 0 1) 1e-6))))

(deftest how-far-a-decision-goes-from-the-habit-is-never-negative
  ;; With a floor of 0.1, and summing to one after it, the decision [0.8 0.2 0] is
  ;; [8 2 1] / 11 and the habit [1 0 0] is [10 1 1] / 12:
  ;; 8/11 ln (96/110) + 2/11 ln (24/11) + 1/11 ln (12/11) = 0.0507519180
  (is (approx? 0.0507519180 (fusion/policy-complexity {0 0.8 1 0.2 2 0.0} {0 1.0 1 0.0 2 0.0} 0.1) 1e-9))
  (testing "whatever the two are"
    (let [r (rng/make-rng 11)
          chances (fn [n] (let [ws (vec (repeatedly n #(Math/pow (rng/next-double! r) 6.0)))
                                total (reduce + ws)]
                            (into {} (map-indexed (fn [a w] [a (/ w total)]) ws))))]
      (doseq [floor [1.0e-12 0.01 0.1 0.3] n [2 3 6] _ (range 20)
              :let [combined (chances n) habit (chances n) far (fusion/policy-complexity combined habit floor)]]
        (is (<= 0.0 far) (str floor " " combined " " habit))
        (is (zero? (fusion/policy-complexity habit habit floor))))))
  (testing "nor where a decision reports it"
    (is (<= 0.0 (:policy-complexity
                 (decision/combine-proposals {:scores {0 0.0 1 3.0 2 -9.0}}
                                             {:habitual {:scores {0 9.0 1 0.0 2 0.0}}
                                              :log-prob-floor 0.1 :selection-mode :argmax}))))))

(deftest policy-posterior-carries-action-space-and-tm-extra-weights
  (let [aspace (sm/action-space [{:id :act :actions 2}])
        base {:efe {:scores {0 -1.0 1 1.0} :uncertainty 0.0}
              :action-space aspace
              :combine {:log-habitual-weight 0.0
                        :log-efe-precision 1.0
                        :log-arbiter-precision 0.0
                        :log-skill-weight 0.0}}
        sel (policy/policy-posterior base)]
    (is (= 1 (long (:action sel))))
    (is (= [1] (:action-vector sel))
        "policy-posterior attaches action-vector from action-space")
    (is (= (vec (sm/encode-action-sdr aspace [1]))
           (vec (:action-sdr sel)))
        "policy-posterior attaches matching action-sdr"))
  (testing "custom TM weight and log-extra-weights survive combine merge"
    (let [tm (motor-tm)
          sdrs {0 [0] 1 [1]}
          run (fn [combine extra]
                (policy/policy-posterior
                 (merge {:efe {:scores {0 0.0 1 0.0} :uncertainty 0.0}
                         :tm-state tm :tm-action-sdrs sdrs :apical-input [0 1]
                         :combine combine}
                        extra)))]
      (is (approx? 0.25
                   (get-in (run {:log-habitual-weight 0.0
                                 :log-efe-precision 0.0
                                 :log-arbiter-precision 0.0
                                 :log-skill-weight 0.0
                                 :log-extra-weights {:foo 0.3}}
                                {:tm-weight 0.25})
                           [:weights :tm-motor])
                   1e-9)
          "tm-motor weight merges with custom log-extra-weights")
      (is (approx? 0.4
                   (get-in (run {:log-habitual-weight 0.0
                                 :log-efe-precision 0.0
                                 :log-arbiter-precision 0.0
                                 :log-skill-weight 0.0
                                 :log-extra-weights {:tm-motor 0.4
                                                     :foo 0.3}} {})
                           [:weights :tm-motor])
                   1e-9)
          "custom combine tm-motor weight is preserved without :tm-weight")
      (is (approx? 0.25
                   (get-in (run {:log-habitual-weight 0.0
                                 :log-efe-precision 0.0
                                 :log-arbiter-precision 0.0
                                 :log-skill-weight 0.0
                                 :log-extra-weights {:tm-motor 0.4
                                                     :foo 0.3}}
                                {:tm-weight 0.25})
                           [:weights :tm-motor])
                   1e-9)
          "explicit :tm-weight overrides custom combine weight"))))

(deftest tm-counterfactual-proposal-and-motor-closure
  (let [tm (motor-tm)
        action-sdrs {0 [0] 1 [1]}
        apical [0 1]
        tm-prop (policy/tm-term-proposal tm action-sdrs apical)
        expected (tm/score-action-sdrs tm action-sdrs {:apical-input apical})
        res (policy/policy-step
             {:efe {:scores {0 -1.0 1 -1.0} :uncertainty 0.0}
              :tm-state tm :tm-action-sdrs action-sdrs :apical-input apical
              :tm-weight 0.5
              :tm-learn? false
              :combine {:log-habitual-weight 0.0 :log-efe-precision 0.0
                        :log-extra-weights {:tm-motor 0.5}
                        :selection-mode :argmax}})]
    (is (= expected (:scores tm-prop)))
    (is (> (double (get (:scores tm-prop) 0))
           (double (get (:scores tm-prop) 1)))
        "TM counterfactual score prefers apical-matching action")
    (is (contains? (:proposal-scores (:selection res)) :tm-motor))
    (is (= (:action res) (long (:action tm-prop)))
        "TM proposal drives the unified posterior")
    (let [tm' (:tm-state res)]
      (is (not (identical? tm tm')))
      (is (= [0] (vec (:prev-action-input tm')))
          "selected action SDR is sent back to TM")
      (is (= apical (vec (:prev-apical-input tm')))
          "apical goal prediction is sent to TM")))
  (testing "invalid TM proposal inputs rejected"
    (is (thrown? Exception (policy/skill-term-proposal
                            {:scores {0 0.0 1 1.0} :spread -1.0})))
    (is (thrown? Exception (policy/arbiter-term-proposal {} 0.0)))))


(deftest canonical-posterior-sampling-frequencies-and-replay
  (let [efe {:scores {0 0.0 1 2.0} :uncertainty 0.0}
        first-result (decision/combine-proposals efe {})
        probabilities (:scores first-result)
        replay (decision/combine-proposals efe {:rng-state 42})
        same (decision/combine-proposals efe {:rng-state 42})
        samples (loop [i 0 state (:rng-state first-result) counts {0 0 1 0}]
                  (if (= i 2000)
                    counts
                    (let [r (decision/combine-proposals efe {:rng-state state})]
                      (recur (inc i) (:rng-state r)
                             (update counts (:action r) inc)))))
        p1 (/ (double (get samples 1)) 2000.0)
        explicit (decision/combine-proposals efe {:selection-mode :argmax})]
    (is (= :sample (:selection-mode first-result)))
    (is (= (:action replay) (:action same)))
    (is (= (:rng-state replay) (:rng-state same)))
    (is (> (double (get probabilities 1)) 0.8))
    (is (approx? (double (get probabilities 1)) p1 0.06))
    (is (= 1 (:action explicit)))
    (is (= :argmax (:selection-mode explicit)))
    (is (nil? (:rng-state explicit)))))

(deftest habitual-epsilon-is-not-a-second-exploration-channel
  (let [h (habitual/make-habitual
           {:actions 2 :n-inputs 1 :epsilon 1.0 :seed 9})
        h (assoc h :weights {0 {0 5.0} 1 {0 -5.0}})
        p1 (habitual/propose h [0] {:explore? true})
        p2 (habitual/propose (assoc h :rng-state (:rng-state p1)) [0]
                             {:explore? true})]
    (is (= 0 (:action p1)))
    (is (= 0 (:action p2)))
    (is (false? (:explored? p1)))
    (is (= (:rng-state p1) (:rng-state p2))
        "the final policy posterior, not habitual epsilon, owns exploration RNG")
    (is (not (contains? h :epsilon)))))


(deftest runtime-has-one-policy-entry-and-no-refinement-wrapper
  (let [calls (atom 0)
        original decision/combine-proposals]
    (with-redefs [decision/combine-proposals
                  (fn [selection props]
                    (swap! calls inc)
                    (original selection props))]
      (policy/policy-step
       {:efe {:scores {0 0.0 1 0.0} :uncertainty 0.0}
        :combine {:selection-mode :argmax}}))
    (is (= 1 @calls))
    (is (nil? (resolve 'holon.agent.hierarchy-runtime/refine-decision)))))

(deftest predictive-row-contract-shares-flat-factored-and-depth-preferences
  (let [base {:states 1 :state-index 0 :next-state-belief [1.0]
              :outcome-probs [0.2 0.3 0.5] :parameter-novelty 0.1
              :observations 10}
        preferences [-1.0 0.0 1.0]
        opts {:preferences preferences :gamma 0.9 :selection-mode :argmax}
        flat (efe-math/step-efe-predictive base preferences opts)
        factored-base (assoc base
                             :modalities [{:id :reward/external :K 3 :precision 1.0}]
                             :modality-outcome-probs {:reward/external [0.2 0.3 0.5]}
                             :modality-parameter-novelty {:reward/external 0.1})
        factored (efe-math/step-efe-factored-predictive
                  factored-base {:reward/external preferences} opts)
        dynamic (efe-math/step-efe-predictive
                 base nil
                 (assoc opts :depth 2
                        :preferences-fn
                        (fn [ctx]
                          (is (= 2 (:depth ctx)))
                          preferences)))]
    (doseq [k [:expected-utility :pragmatic-cost :info-gain :total-efe]]
      (is (approx? (double (get-in flat [:terms k]))
                   (double (get-in factored [:terms k])) 1.0e-9)))
    (is (= (:terms flat) (:terms dynamic)))))
