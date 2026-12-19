(ns holon.agent.skill-report
  "Isolated comparison on the same tasks and scoring hooks as decay-report."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [holon.agent.adaptive-decay :as adaptive]
            [holon.agent.decay-report :as fixed]
            [holon.agent.loop :as live]
            [holon.agent.policy :as policy]
            [holon.agent.skill :as skill]
            [holon.bench.arbiter-a1 :as priorities]))

(def settings
  {:event {:mode :event :horizon 8 :minimum 4}
   :now {:mode :lags :horizon 1 :memory 32 :prior 2.0 :minimum 4}
   :calibrated {:mode :lags :horizon 8 :memory 32 :prior 2.0 :minimum 4}
   :lags {:mode :lags :horizon 8 :memory 32 :prior 2.0 :minimum 4}})
(def variants [:none :fast-adaptive :event :now :lags])

(defn run-skill [method seed task budget]
  (let [table (atom nil)
        pending (atom nil)
        total (atom 0)
        step live/step!
        clear policy/clear-traces
        loop? (#{:health :ammo :t5 :t6 :t6b} task)
        finish! (fn [signal]
                  (when-let [[bits move] @pending]
                    (skill/observe! @table bits move signal)
                    (reset! pending nil)
                    (swap! total inc)
                    (when (and (= task :t2) (zero? (mod @total 4)))
                      (skill/end-episode! @table))))
        act! (fn [pol phi random]
               ;; A missing update on the preceding decision means silence.
               (finish! 0.0)
               (when-not @table
                 (when-not (= 1 (count (:groups pol)))
                   (throw (ex-info "Expected one action group" {})))
                 (reset! table (skill/make-skill (:n-inputs pol)
                                                (get-in pol [:groups 0 :actions])
                                                (settings method))))
               (when (and (= method :calibrated) (= @total 128))
                 (swap! table skill/calibrate))
               (let [eps (if (and (= method :calibrated) (< @total 128)) 1.0 0.02)
                     probs (skill/probabilities @table phi eps)
                     move (skill/sample probs random)]
                 (reset! pending [(vec phi) move])
                 [(update pol :step inc)
                  {:actions [move] :probs [(double-array probs)]}]))
        update! (fn [pol signal]
                  (when-not loop? (finish! signal))
                  [pol {}])
        ;; Observe the task's existing reward, including intrinsic needs,
        ;; before subtracting the critic's prediction.
        advance (fn [& args]
                  (let [[_ info :as result] (apply step args)]
                    (finish! (+ (:env-reward info) (:goal-reward info) (:feedback info)))
                    result))
        eval-probs (fn [_ phi] [(double-array (skill/probabilities @table phi 0.0))])
        row (with-redefs [policy/act! act!
                          policy/update-with-stats! update!
                          policy/probabilities eval-probs
                          policy/clear-traces (fn [pol]
                                                (when @table (skill/end-episode! @table))
                                                (clear pol))
                          live/step! advance]
              (if (= task :priorities)
                (fixed/priority-run seed)
                (fixed/behavior task seed budget)))
        expected (case task
                   :priorities (* budget priorities/steps-per-episode)
                   :t4 (+ budget 1200)
                   (* 3 budget))]
    (finish! 0.0)
    (when-not (= @total expected)
      (throw (ex-info "Bad outcome count" {:expected expected :actual @total :task task})))
    (assoc row :method method :task task :budget budget :seed seed :delay (:delay @table))))

(defn trial [method seed task budget]
  (if (settings method)
    (run-skill method seed task budget)
    (adaptive/run-trial method seed task budget)))

(defn -main [mode s path]
  (let [seed (parse-long s)
        tasks (case mode
                "toys" (concat fixed/budgets [[:t4 400] [:t4 4000]])
                "priorities" [[:priorities priorities/train-episodes]])
        methods (if (>= seed 321) [:none :fast-adaptive :now :lags :calibrated] variants)
        rows (vec (for [method methods [task budget] tasks]
                    (trial method seed task budget)))]
    (io/make-parents path)
    (spit path (json/write-str rows))
    (println mode seed "complete")))
