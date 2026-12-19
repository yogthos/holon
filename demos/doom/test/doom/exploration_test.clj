(ns doom.exploration-test
  (:require [clojure.test :refer [deftest is]]
            [doom.exploration :as x]
            [doom.exploration-run :as runner]
            [doom.agent :as agent]
            [doom.env :as doom]
            [holon.agent.env :as env]
            [holon.agent.loop :as live]))

(def empty-obs {:items {} :events #{}})
(def start (x/begin {} empty-obs [0 0]))

(defn advance [s]
  (first (x/observe s :soft [0 0] empty-obs [0 0] false)))

(deftest selective-exploration-is-temporary
  (let [s (nth (iterate advance start) 16)
        recovered (first (x/observe s :soft [0 0] (assoc empty-obs :events #{:hit}) nil true))]
    (is (= 12 (:remaining s)))
    (is (= 0 (:remaining (nth (iterate advance s) 12))))
    (is (= 1 (:recoveries recovered)))
    (is (= 0 (:remaining recovered)))
    (is (= {:epsilon 0.0 :tau 1.0} (x/settings :control 12)))
    (is (= {:epsilon 0.1 :tau 1.0} (x/settings :fixed 0)))
    (is (= {:epsilon 0.35 :tau 1.0} (x/settings :selective 1)))
    (is (= {:epsilon 0.35 :tau 4.0} (x/settings :soft 3)))
    (is (= {:epsilon 0.0 :tau 1.0} (x/settings :soft 0)))
    (is (not (x/stalled? (mapv #(hash-map :action 1 :scene % :place %) (range 16)))))
    (is (not (x/stalled? (mapv #(hash-map :action (mod % 2)) (range 16)))))))

(deftest novelty-does-not-reward-loops
  (is (= [-1 1] (x/place {:objects [{:name "DoomPlayer" :x -1 :y 65}]})))
  (is (nil? (x/place {})))
  (doseq [arm [:scene :place :combined]]
    (let [obs (assoc empty-obs :items {:new {}})
          step #(x/observe % arm [0 1] obs [1 1] false)
          [s b] (step start)]
      (is (= 2.0 b))
      (is (zero? (second (step s))))
      (is (zero? (second (x/observe start arm [0 1] obs [1 1] true))))
      (is (zero? (second (x/observe s arm [0 1] empty-obs [0 0] false)))))))

(deftest progress-is-distinct-from-unpredictability
  (let [gains (fn [xs] (map second (rest (reductions
                     (fn [[m _] outcome] (x/predict-step m outcome)) [{} 0] xs))))]
    (is (every? zero? (gains (range 24))))
    (is (= [0.25 0.0 0.0] (drop 1 (take-nth 4 (drop 3 (gains (repeat 16 :same)))))))
    (is (not (contains? (x/arms :basic_pixels) :place)))))

(defrecord FakeGame [latest-raw]
  env/Env
  (reset-env [_] empty-obs)
  (step-env [_ a]
    {:observation (assoc empty-obs :items {:target {}})
     :reward 1.0 :done? false :info {:raw-reward 3.0 :action a}}))

(deftest intrinsic-reward-is-internal-and-visits-reset
  (let [game (x/instrument (->FakeGame (atom {})) :scene)]
    (env/reset-env game)
    (let [r (env/step-env game [0 0])]
      (is (= 3.0 (:reward r)))
      (is (= 3.0 (get-in r [:info :raw-reward])))
      (is (= 2.0 (get-in r [:info :exploration :bonus]))))
    (is (= 1.0 (:reward (env/step-env game [0 0]))))
    (env/reset-env game)
    (is (zero? (:bonus @(:memory game))))
    (is (= 3.0 (:reward (env/step-env game [0 0]))))))

(deftest predictor-crosses-episode-boundaries-but-alerts-do-not
  (let [game (x/instrument (->FakeGame (atom {})) :progress)]
    (env/reset-env game)
    (dotimes [_ 16] (env/step-env game [0 0]))
    (let [before @(:memory game)]
      (is (pos? (:remaining before)))
      (is (seq (:models before)))
      (env/reset-env game)
      (is (zero? (:remaining @(:memory game))))
      (is (= (:models before) (:models @(:memory game)))))))

(deftest frozen-probe-is-independent
  (let [s (runner/scenario-for :health_gathering :control)
        combat (runner/scenario-for :basic :control)
        make-agent #(-> (agent/make-agent (doom/toy-env combat) combat) :agent)
        advance #(first (live/step! % false))
        trained (nth (iterate advance (make-agent)) 12)
        saved (runner/snapshot trained)
        probe (runner/frozen (make-agent) saved)]
    (is (runner/weights-equal? saved (nth (iterate advance probe) 24)))
    (is (not (runner/weights-equal? saved (nth (iterate advance trained) 12))))
    (is (runner/weights-equal? saved probe))
    (is (= [70.0 100.0] (get-in s [:needs 0 :range])))
    (is (= [100.0 100.0] (get-in (runner/scenario-for :health_gathering :full-health)
                                 [:needs 0 :range])))
    (is (thrown? Exception (runner/scenario-for :basic_pixels :place)))))
