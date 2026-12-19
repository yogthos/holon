(ns doom.cues-test
  (:require [clojure.test :refer [deftest is]]
            [doom.agent :as agent]
            [doom.classify :as classify]
            [doom.cues :as cues]
            [doom.exploration-run :as run]
            [holon.agent.env :as env]
            [holon.agent.loop :as live]
            [holon.agent.policy :as policy]))

(def scenario (run/scenario-for :health_gathering :control))
(def left {:name "Medikit" :x 20 :y 45 :w 10 :h 9})
(def right (assoc left :x 130))
(def ammo {:name "Clip" :x 100 :y 52 :w 5 :h 5})

(defn observed [labels]
  (classify/observe {:labels labels :vars {:health 45.0}} scenario nil))

(defn features [obs]
  [(vec (agent/feature-vector (agent/make-space) obs)) (vec (agent/context-sdr obs))])

(deftest hide-only-the-pack
  (let [obs (update (observed [left ammo]) :events conj :health-pickup)
        hidden (cues/view :hidden obs)]
    (is (= (features (update (observed [ammo]) :events conj :health-pickup))
           (features hidden)))
    (is (= (:targets (observed [ammo])) (:targets hidden)))
    (is (= (:need-values obs) (:need-values hidden)))
    (is (= (:events obs) (:events hidden)))
    (is (= [:ammo] (mapv :category (vals (:items hidden)))))
    (is (= :left (get-in obs [:targets :health-sector])))))

(deftest mirror-items-bearing-and-context
  (let [obs (observed [left ammo])
        mirror (cues/view :mirror obs)
        expected (observed [right ammo])]
    (is (= (:targets expected) (:targets mirror)))
    (is (= (keys (:items expected)) (keys (:items mirror))))
    (is (= (features expected) (features mirror)))
    (is (not= (features obs) (features mirror)))
    (is (= (features obs) (features (cues/view :mirror mirror))))
    (is (= (observed []) (cues/view :mirror (observed []))))
    (is (= (features (observed [right left]))
           (features (cues/view :mirror (observed [left right])))))))

(deftest filter-reset-and-step
  (let [base (reify env/Env
               (reset-env [_] (observed [left]))
               (step-env [_ action] {:reward 4 :done? false :observation (observed [right])}))
        hidden (cues/->Filtered base nil :hidden)
        mirror (cues/->Filtered base nil :mirror)]
    (is (empty? (:items (env/reset-env hidden))))
    (is (empty? (get-in (env/step-env hidden [0 1]) [:observation :items])))
    (is (= 4 (:reward (env/step-env hidden [0 1]))))
    (is (= :right (get-in (env/reset-env mirror) [:targets :health-sector])))
    (is (= :left (get-in (env/step-env mirror [0 1]) [:observation :targets :health-sector])))
    (is (= [[0 1] [1 1] [2 1]] (mapv #(cues/rule % 0) [:left :center :right])))))

(deftest steering-compares-probabilities-for-the-same-turn
  (let [space (agent/make-space)
        p (policy/make-policy [3 2] (:n space))
        obs (observed [left])
        phi (live/encode-phi {:policy p :feature-fn (agent/make-feature-fn space true)} obs nil)
        tape (atom [])
        [sums record!] (cues/observer p tape)
        record-left! #(record! 0 {:actions [0 1] :obs obs :probs (policy/probabilities p phi)})]
    (record-left!)
    (is (= (:toward @sums) (:reflected @sums)))
    ;; Give left turns a bonus only for the left sector's first item bit.
    (aset ^doubles (get-in p [:groups 0 :weights]) 88 5.0)
    (record-left!)
    (is (> (- (:toward @sums) (:reflected @sums)) 0.6))
    (record! 1 {:actions [1 1] :obs (observed [])})
    (record! 2 {:actions [2 1] :obs (observed [left ammo])})
    (is (= 3 (:visible @sums)))
    (is (= 2 (:offside @sums)))
    (is (= [[0 1] [0 1] [1 1] [2 1]] @tape))))
