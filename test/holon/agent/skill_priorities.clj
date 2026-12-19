(ns holon.agent.skill-priorities
  "Reuse independently learned outcomes with changing priorities."
  (:require [clojure.data.json :as json]
            [holon.agent.env :as env]
            [holon.agent.skill :as skill]
            [holon.agent.toys :as toys]
            [holon.bench.arbiter-a1 :as bench]
            [holon.rng :as rng]))

(defn best [ps]
  (let [high (apply max ps)]
    (first (keep-indexed #(when (= high %2) %1) ps))))

(defn swap-goal [seed]
  (let [world (toys/need-bandit-env)
        models (vec (repeatedly 2 #(skill/make-skill 1 2 {:horizon 1})))
        random (rng/make-rng seed)]
    (env/reset-env world)
    (dotimes [_ 128]
      (let [action (rng/next-int! random 2)
            result (env/step-env world [action])
            levels (get-in result [:observation :need-values])]
        (doseq [[model id] (map vector models [:health :ammo])]
          (skill/observe! model [0] action (- (levels id) 20.0)))))
    (mapv (fn [weights] (best (skill/arbitrate (map vector models weights) [0] 0.0)))
          [[10.0 0.1] [0.1 10.0] [10.0 0.1]])))

(defn block [models n matrix world random]
  (let [steps (* n bench/steps-per-episode)]
    (loop [i 0 h nil ret 0.0 crit 0]
      (if (= i steps)
        {:mean-return (/ ret n) :critical-step-fraction (/ (double crit) steps)}
        (let [levels (if (zero? (mod i bench/steps-per-episode)) (bench/start-episode world) h)
              context (rng/next-int! world 4)
              weights (mapv (fn [v] (- 1.0 v)) levels)
              probs (skill/arbitrate (map vector models weights) [context] (if random 0.02 0.0))
              move (if random (skill/sample probs random) (best probs))
              result (bench/env-step levels move context matrix world)
              after (:h result)]
          (when random
            (doseq [j (range 3)]
              (skill/observe! (nth models j) [context] move (- (nth after j) (nth levels j)))))
          (recur (inc i) after (+ ret (:reward result)) (if (:critical? result) (inc crit) crit)))))))

(defn combined [seed]
  (let [models (vec (repeatedly 3 #(skill/make-skill 4 3 {:horizon 1 :memory 32 :minimum 4})))
        world (rng/make-rng seed)
        random (rng/make-rng (+ seed bench/arbiter-seed-offset))
        phase (fn [n matrix offset]
                (block models n matrix world random)
                (block models bench/eval-episodes matrix (rng/make-rng (+ seed offset)) nil))
        pre (phase bench/pre-train-episodes bench/p1 bench/pre-eval-seed-offset)
        post (phase (- bench/train-episodes bench/pre-train-episodes)
                    bench/p2 bench/post-eval-seed-offset)]
    {:pre pre :post post}))

(defn -main [s path]
  (let [seed (parse-long s)
        rows (for [[k result] [[:combined (combined seed)] [:bayes (bench/run-arm-seed "bayes-arbiter" seed)]]]
               {:seed seed :method k :task :priorities :budget 120
                :pre-return (get-in result [:pre :mean-return])
                :post-return (get-in result [:post :mean-return])
                :pre-critical (get-in result [:pre :critical-step-fraction])
                :post-critical (get-in result [:post :critical-step-fraction])})]
    (spit path (json/write-str {:choices (swap-goal seed) :rows (vec rows)}))
    (println "goals" seed "complete")))
