(ns holon.agent.decay-report
  "Standalone experiment, run in an isolated process. See docs/WEIGHT-DECAY.md."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [holon.agent.loop :as live]
            [holon.agent.policy :as p]
            [holon.agent.round2-toys-report :as gates]
            [holon.agent.toys :as toys]
            [holon.bench.arbiter-a1 :as priorities]
            [holon.rng :as rng]))

(def rates [0 1 10])

(defn shrink! [pol pct]
  (let [keep (- 1.0 (/ (double pct) 100.0))]
    (doseq [{:keys [weights]} (:groups pol)]
      (let [^doubles w weights]
        (dotimes [i (alength w)]
          (aset w i (* keep (aget w i))))))))

(defn measured [pct interval f]
  ;; Isolate this hook in the standalone report process. Both direct
  ;; policy updates and the agent loop go through update-with-stats!.
  (let [update-policy p/update-with-stats!
        blocks (atom 0)]
    (with-redefs [p/update-with-stats!
                  (fn [pol delta]
                    (let [[next :as result] (update-policy pol delta)
                          n (:step next)]
                      (when (and (> n interval) (zero? (mod n interval)))
                        (swap! blocks inc)
                        (when (pos? pct) (shrink! next pct)))
                      result))]
      (let [result (f)]
        (assoc result :blocks @blocks)))))

(def budgets {:t1 6000 :t2 3200 :health 1200 :ammo 1200 :t5 700
              :t6 1200 :t6b 1200 :t7 1800 :t8 700})

(defn train [task n seed]
  (let [opts {:steps n :seed seed}]
    (case task
      :t1 (toys/t1-train opts)
      :t2 (toys/t2-train (assoc opts :trials (quot n 4)))
      :health (nth (iterate #(first (live/step! % false)) (toys/t3-agent 10.0 0.1 seed)) n)
      :ammo (nth (iterate #(first (live/step! % false)) (toys/t3-agent 0.1 10.0 seed)) n)
      :t7 (toys/t7-train opts)
      :t8 (toys/t8-train (assoc opts :trials n))
      :t4 (toys/t4-flip {:phase1 (- n 1200) :phase2 1200 :seed seed}))))

(defn fraction [^longs correct start end]
  (loop [i start ok 0 n 0]
    (if (= i end)
      (/ (double ok) n)
      (let [v (aget correct i)]
        (recur (inc i) (if (= v 1) (inc ok) ok) (if (neg? v) n (inc n)))))))

(defn uncertainty [seed n window]
  (loop [a (toys/t5-agent seed) i 0 first-sum 0.0 last-sum 0.0]
    (if (= i n)
      {:initial-need (/ first-sum window) :late-need (/ last-sum window)}
      (let [[next _] (live/step! a false)
            u (get-in next [:values :uncertainty])
            stop (quot n 3)]
        (recur next (inc i)
               (if (<= (- stop window) i (dec stop)) (+ first-sum u) first-sum)
               (if (>= i (- n window)) (+ last-sum u) last-sum))))))

(defn attention-run [task seed n window ^longs correct]
  (let [make (if (= task :t6) toys/t6-agent toys/t6b-agent)]
    (loop [a (make true seed) i 0 missing 0]
      (if (= i n)
        {:late-empty (/ (double missing) window)}
        (let [[next info] (live/step! a)
              best? (= 1.0 (:env-reward info))]
          (when-not (= best? (= 1 (aget correct i)))
            (throw (ex-info "Context misaligned" {:step i :task task})))
          (recur next (inc i)
                 (if (and (>= i (- n window)) (zero? (alength ^longs (:phi info))))
                   (inc missing) missing)))))))

(defn behavior [task seed budget]
  (let [flip? (= task :t4)
        n (if flip? (+ budget 1200) (* 3 budget))
        window (quot budget 5)
        correct (long-array n)
        ;; T6/b present context 0 first, then the same seed-23 stream.
        contexts (rng/make-rng 23)
        act p/act!
        record (fn [pol ^longs phi r]
                 (let [i (:step pol)
                       [_ out :as result] (act pol phi r)
                       choice (first (:actions out))
                       good (case task
                              :t1 (quot (aget phi 0) 8)
                              :t2 (when (zero? (mod i 4)) 0)
                              :ammo 1
                              :t4 (if (< i budget) 0 1)
                              (:t6 :t6b) (if (zero? i) 0 (rng/next-int! contexts 3))
                              :t8 (mod i 2)
                              0)]
                   (aset correct i (cond (nil? good) -1 (= good choice) 1 :else 0))
                   result))
        extra (with-redefs [p/act! record]
                (case task
                  :t5 (uncertainty seed n window)
                  (:t6 :t6b) (attention-run task seed n window correct)
                  (do (train task n seed) {})))]
    (if flip?
      {:before (fraction correct (- budget 200) budget)
       :early (fraction correct budget (+ budget 200))
       :late (fraction correct (- n 200) n)
       :mistakes (reduce + (for [i (range budget n)] (- 1 (aget correct i))))}
      (assoc extra :initial (fraction correct (- budget window) budget)
                   :late (fraction correct (- n window) n)))))

(defn task-result [task seed budget pct interval]
  (let [row (measured pct interval #(behavior task seed budget))
        n (if (= task :t4) (+ budget 1200) (* budget 3))]
    (when-not (= (:blocks row) (dec (quot n interval)))
      (throw (ex-info "Unexpected number of updates" {:task task :blocks (:blocks row)})))
    (assoc row :task task :budget budget :rate pct :seed seed)))

(defn toy-run [seed interval tasks]
  (vec (for [pct rates
             [task budget] (concat tasks [[:t4 400] [:t4 4000]])]
         (task-result task seed budget pct interval))))

(defn priority-input [h c]
  (long-array
    (mapcat (fn [i]
              (map #(+ (* 30 i) %)
                   (priorities/candidate-features "bayes-arbiter" h c i)))
            [0 1 2])))

(defn greedy [pol phi]
  (let [^doubles probs (first (p/probabilities pol phi))]
    (reduce (fn [best i] (if (> (aget probs i) (aget probs best)) i best)) 0 [1 2])))

(defn priority-block [initial episodes matrix world actions]
  ;; Each episode starts fresh. With no action RNG this is read-only.
  (let [n (* episodes priorities/steps-per-episode)]
    (loop [pol initial i 0 h nil total 0.0 critical 0]
      (if (= i n)
        {:policy pol :return (/ total episodes) :critical (/ (double critical) n)}
        (let [start? (zero? (mod i priorities/steps-per-episode))
              h (if start? (priorities/start-episode world) h)
              c (rng/next-int! world 4)
              phi (priority-input h c)
              [next a] (if actions
                         (let [[p' out] (p/act! (if start? (p/clear-traces pol) pol) phi actions)]
                           [p' (first (:actions out))])
                         [pol (greedy pol phi)])
              result (priorities/env-step h a c matrix world)
              reward (:reward result)]
          (recur (if actions (p/update! next reward) next)
                 (inc i) (:h result) (+ total reward)
                 (if (:critical? result) (inc critical) critical)))))))

(defn priority-run [seed]
  (let [pol (p/make-policy [3] 90 {:eta 0.05 :lambda 0.0 :tau 1.0})
        world (rng/make-rng seed)
        actions (rng/make-rng (+ priorities/arbiter-seed-offset seed))
        train (fn [p n matrix] (:policy (priority-block p n matrix world actions)))
        evaluate (fn [p matrix offset]
                   (priority-block p priorities/eval-episodes matrix
                                   (rng/make-rng (+ offset seed)) nil))
        pre (train pol priorities/pre-train-episodes priorities/p1)
        before (evaluate pre priorities/p1 priorities/pre-eval-seed-offset)
        post (train pre (- priorities/train-episodes priorities/pre-train-episodes)
                    priorities/p2)
        after (evaluate post priorities/p2 priorities/post-eval-seed-offset)]
    {:seed seed :task :priorities :budget priorities/train-episodes
     :pre-return (:return before) :post-return (:return after)
     :pre-critical (:critical before) :post-critical (:critical after)}))

(defn -main [mode seed path]
  (let [s (parse-long seed)
        result (case mode
                 "gates" (mapv #(assoc (measured % 100 (fn [] (gates/toy-metrics {}))) :rate %) rates)
                 "toys" (toy-run s 100 budgets)
                 "followup" (toy-run s 160 (select-keys budgets [:t1 :t5]))
                 "priorities" (mapv (fn [pct] (assoc (measured pct 100 #(priority-run s))
                                                     :rate pct)) rates))]
    (io/make-parents path)
    (spit path (json/write-str result))
    (println mode s "complete")))
