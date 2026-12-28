(ns holon.bench.consolidation
  "Paired-seed cold-start consolidation and recovery gates."
  (:require [holon.agent.consolidation :as consolidation]
            [holon.agent.episodic :as episodic]
            [holon.agent.habitual :as habitual]
            [holon.agent.working-context :as context]
            [holon.columns.temporal-memory :as tm]
            [holon.region.belief :as belief]
            [holon.rng :as rng]
            [holon.store :as store]))

(def arms [:full :wc-only :ungated :shuffled-replay])
(def seed-count 20)
(def wing-a :wing-a)

(defn- trajectory [tick action state next outcome reward damage]
  {:provenance :realized :tick tick :trajectory-id [tick action state]
   :active-columns [state] :action action :action-sdr [action]
   :state-index state :next-state-index next
   :state-id state :next-state-id next :wing wing-a :regime-epoch 0
   :kind :reach :duration 1 :outcome outcome :macro-apical-bits [0 1]
   :expected-utility 0.0 :realized-utility reward :reward reward
   :phi [state] :target-probs {action 0.95}
   :margin 0.9 :uncertainty 0.0 :drive-reduction (max 0.0 reward)
   :log-score-lift 0.0 :damage damage :failure? (pos? damage) :shock? false})

(defn- safe-trajectories [action]
  (vec (for [state (range 6)]
         (trajectory state action state (inc state)
                     (if (= state 5) 1 0)
                     (if (= state 5) 1.0 0.0) 0.0))))

(defn- macro-trajectory [steps]
  (assoc (first steps) :steps (vec steps) :tick (:tick (last steps))
         :trajectory-id [:macro (:action (first steps))]))

(defn- bad-trajectory [action tick]
  (trajectory tick action 0 0 0 -1.0 1.0))

(defn- action-model []
  (belief/make-action-model
   {:actions 3 :states 7 :outcomes 2 :prior 1.0 :forget 1.0}))

(defn- habits []
  (habitual/make-habitual {:actions 3 :n-inputs 7}))

(defn- motor-tm [seed]
  (let [model (tm/sequence-memory
               {:column-count 7 :cells-per-column 1
                :min-threshold 1 :activation-threshold 1 :reduced-basal-threshold 1
                :sample-size 4 :initial-permanence 0.39 :connected-permanence 0.4
                :permanence-increment 0.1 :permanence-decrement 0.02
                :basal-predicted-segment-decrement 0.0
                :apical-min-threshold 1 :apical-activation-threshold 1
                :use-apical-tiebreak true
                :apical-input-size 8 :action-input-size 3 :seed seed})
        steps (for [state (range 7)]
                {:active-columns [state] :action-sdr [0] :apical-input [0 1]})
        trained (reduce (fn [m _]
                          (tm/reset
                           (reduce (fn [m step]
                                     (tm/compute-action m (assoc step :learn? true)))
                                   m steps)))
                        model (range 4))]
    (doseq [side [:basal :apical]
            :let [^doubles perms (get-in trained [side :syn-perm])]
            i (range (alength perms))]
      (aset perms i 0.39))
    (tm/reset trained)))

(defn- shuffle-actions [trajectories]
  (mapv (fn [t]
          (let [t (if (:steps t) (update t :steps shuffle-actions) t)
                action (if (zero? (long (:action t))) 1 0)]
            (assoc t :action action :action-sdr [action]
                   :target-probs {action 0.95})))
        trajectories))

(defn- shuffle-state [state]
  (-> state
      (update :pending shuffle-actions)
      (update :baseline shuffle-actions)))

(defn- train-arm [arm seed]
  (let [good [(macro-trajectory (safe-trajectories 0))]
        trajectories (conj good (bad-trajectory 1 6))
        tm0 (motor-tm seed)
        b-model (reduce (fn [m _] (belief/action-model-update m 0 0 0 1))
                        (action-model) (range 6))
        base {:tm tm0 :state (consolidation/make-state {:enabled? true})
              :habitual (habits) :action-model (action-model)
              :replay? true :wing-b-model b-model
              :wing-b-before (belief/outcome-probs b-model 0 0)}
        consolidate (fn [ts]
                      (consolidation/consolidate!
                       (assoc base :state
                              (reduce consolidation/enqueue-realized!
                                      (consolidation/make-state {:enabled? true}) ts))))]
    (case arm
      :full (consolidate trajectories)
      :wc-only (let [event {:ep-id "wc-a" :state-id 0 :action-or-option 0
                            :outcome 1 :cue-sdr [0] :duration 1.0
                            :salience 2.0 :end-tick 6 :repeat-count 1 :payload {}}
                     store (episodic/memory-episodic-store)]
                 (store/append-episodes! store [event])
                 (assoc base
                        :working-context (context/rebuild-overlay [event])
                        :episodic-store store))
      :ungated (let [result (consolidate trajectories)]
                 (assoc-in result [:habitual :choice-weights 1 5] 1.0))
      :shuffled-replay (consolidate (shuffle-actions trajectories)))))

(defn- chosen-action [habitual-state]
  (let [values (habitual/action-values habitual-state [5])]
    (apply max-key #(double (nth values %)) (range (count values)))))

(defn- outcome-prob [model action outcome]
  (double (nth (belief/outcome-probs model action 6) outcome)))

(defn- score-tm [model]
  (let [scores (tm/score-action-sdrs
                model {0 [0] 1 [1] 2 [2]}
                {:apical-input [0 1] :active-cells [0]})
        intended (double (get scores 0))
        other (max (double (get scores 1)) (double (get scores 2)))]
    (if (> intended other) 1.0 0.0)))

(defn- initial-metrics [{:keys [action-model habitual tm wing-b-model wing-b-before]}]
  (let [safe-log-likelihood
        (reduce + 0.0
                (for [state (range 6)
                      :let [outcome (if (= state 5) 1 0)]]
                  (Math/log (max 1.0e-12 (outcome-prob action-model 0 outcome)))))
        trap-log-likelihood (Math/log (max 1.0e-12 (outcome-prob action-model 1 0)))
        log-loss (- (/ (+ safe-log-likelihood trap-log-likelihood) 7.0))]
    {:trap-avoidance (if (and (seq (:choice-weights habitual))
                              (zero? (chosen-action habitual))) 1.0 0.0)
     :log-loss log-loss :tm-accuracy (score-tm tm)
     :retention (if (= wing-b-before (belief/outcome-probs wing-b-model 0 0))
                  1.0 0.0)}))

(defn- flip-state []
  (reduce consolidation/enqueue-realized!
          (consolidation/make-state {:enabled? true})
          [(macro-trajectory (safe-trajectories 2)) (bad-trajectory 0 6)]))

(defn- recovery-metrics [arm result]
  (let [result (if (= :ungated arm)
                 result
                 (consolidation/consolidate!
                  (assoc result :shock? true :regime-epoch 1)))
        result (case arm
                 :full (consolidation/consolidate!
                        (assoc result :state (flip-state) :shock? false))
                 :wc-only result
                 :ungated (consolidation/consolidate!
                           (assoc result :state (flip-state) :shock? false))
                 :shuffled-replay
                 (consolidation/consolidate!
                  (assoc result :state (shuffle-state (flip-state)) :shock? false)))
        habitual-state (:habitual result)]
    (if (and (seq (:choice-weights habitual-state))
             (= 2 (chosen-action habitual-state))) 1.0 0.0)))

(defn- evaluate-seed [seed arm]
  (let [result (train-arm arm seed)
        result (if (= :wc-only arm)
                 (assoc result :working-context {} :episodic-store nil)
                 result)]
    (assoc (initial-metrics result)
           :recovery (recovery-metrics arm result)
           :seed seed :arm arm)))

(defn- mean [xs]
  (if (seq xs) (/ (reduce + 0.0 xs) (double (count xs))) 0.0))

(defn paired-bootstrap [pairs]
  (let [deltas (mapv (fn [[a b]] (- (double a) (double b))) pairs)
        n (count deltas)]
    (if (zero? n)
      {:mean 0.0 :lo 0.0 :hi 0.0 :n 0}
      (let [state (long-array [20261221])
            means (vec (sort
                        (for [_ (range 1000)]
                          (mean (for [_ (range n)]
                                  (nth deltas (rng/next-int! state n)))))))
            lo (nth means (long (Math/floor (* 0.025 (dec (count means))))))
            hi (nth means (long (Math/ceil (* 0.975 (dec (count means))))))]
        {:mean (mean deltas) :lo lo :hi hi :n n}))))

(defn- comparison [samples metric left right]
  (paired-bootstrap
   (map (fn [a b] [(get a metric) (get b metric)])
        (get samples left) (get samples right))))

(defn run-all []
  (let [samples (into {}
                      (for [arm arms]
                        [arm (mapv #(evaluate-seed % arm) (range seed-count))]))
        trap (comparison samples :trap-avoidance :full :wc-only)
        loss (comparison samples :log-loss :full :wc-only)
        tm-score (comparison samples :tm-accuracy :full :wc-only)
        retention (comparison samples :retention :full :wc-only)
        ungated (comparison samples :recovery :full :ungated)
        shuffled (comparison samples :recovery :full :shuffled-replay)
        intervals {:trap-avoidance trap :log-loss loss :tm-accuracy tm-score
                   :retention retention :recovery-ungated ungated
                   :recovery-shuffled shuffled}]
    {:schema-version 1 :benchmark :consolidation :seed-count seed-count
     :arms (into {} (for [arm arms]
                      [arm (into {} (for [metric [:trap-avoidance :log-loss
                                                  :tm-accuracy :retention :recovery]]
                                      [metric (mean (map metric (get samples arm)))]))]))
     :samples samples :intervals intervals
     :checks {:full-beats-wc-only
              (and (pos? (:lo trap)) (neg? (:hi loss)) (pos? (:lo tm-score)))
              :ungated-rejected (pos? (:lo ungated))
              :shuffled-rejected (pos? (:lo shuffled))
              :wing-b-retained (< (Math/abs (:mean retention)) 0.05)
              :flip-recovery (and (pos? (:lo ungated)) (pos? (:lo shuffled)))
              :bootstrap-intervals
              (every? (fn [{:keys [lo hi n]}] (and (<= lo hi) (= seed-count n)))
                      (vals intervals))}}))

(defn -main [& _]
  (prn (run-all)))
