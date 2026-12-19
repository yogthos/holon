(ns doom.retention-test
  (:require [clojure.test :refer [deftest is]]
            [doom.retention :as r]
            [holon.agent.policy :as policy]))

(defn- example []
  {:base-eta 0.002
   :policy (policy/make-policy [3 2] 1)})

(defn- weights [a]
  (mapv :weights (get-in a [:policy :groups])))

(deftest separate-rate-and-weight-interventions
  (let [a (example)
        ref {:policy-weights [(double-array [2 1 0]) (double-array [1 2])]}
        w (first (weights a))]
    (aset ^doubles w 0 4.0)
    (is (= 0.002 (:base-eta (r/adjust a :slow 11 nil))))
    (is (= 0.0002 (:base-eta (r/adjust a :slow 12 ref))))
    (is (= 0.0002 (:base-eta (r/adjust (assoc a :base-eta 0.0002) :slow 13 ref))))
    (doseq [arm r/arms] (r/adjust a arm 12 ref))
    (is (= [4.0 0.0 0.0] (vec w)))
    (r/adjust a :anchor 13 ref)
    (is (< (Math/abs (- 3.8 (aget ^doubles w 0))) 1e-10))
    (is (= [2.0 1.0 0.0] (vec (first (:policy-weights ref)))))
    (is (= [0.5 0.25 0.0] (vec (first (:policy-weights (r/softened ref))))))
    (is (= [2.0 1.0 0.0] (vec (first (:policy-weights ref)))))
    (r/adjust a :decay 14 ref)
    (is (< (Math/abs (- 3.42 (aget ^doubles w 0))) 1e-10))))

(deftest policy-probe-ignores-ties
  (let [a (example)
        bank [(long-array [0]) (long-array [0])]
        d (r/diagnose (:policy a) bank)]
    (is (< (Math/abs (- (/ 1.0 6) (:confidence d))) 1e-10))
    (is (nil? (:same-choice d)))
    (is (zero? (:untied d)))
    (doseq [^doubles w (weights a)] (aset w 0 10.0))
    (let [d (r/diagnose (:policy a) bank)]
      (is (> (:confidence d) 0.99))
      (is (= 1.0 (:same-choice d)))
      (is (= 2 (:untied d)))
      (is (= 0 (get-in a [:policy :step]))))))

(deftest selection-uses-the-best-validation-mean-and-breaks-ties-late
  (let [scores {12 [{:score 400} {:score 300}]
                30 [{:score 550} {:score 550}]
                60 [{:score 640} {:score 300}]}]
    (is (= 30 (r/choose-checkpoint scores)))
    (is (= 60 (r/choose-checkpoint (assoc scores 60 (get scores 30)))))
    (is (= 12 (r/choose-checkpoint (assoc scores 12 [{:score 640}]))))))
