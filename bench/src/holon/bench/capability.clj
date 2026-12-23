(ns holon.bench.capability
  "Primitive, domain-independent active-inference capability gates."
  (:require [holon.agent.efe :as efe]
            [holon.agent.emission :as em]
            [holon.agent.grounding :as grounding]
            [holon.agent.inference :as inf]
            [holon.agent.inference-perception :as perception]
            [holon.agent.state-discovery :as discovery]
            [holon.bench.beyond-horizon :as horizon]
            [holon.region.belief :as belief]))

(defn- aliasing-gate []
  (let [candidate (fn [burst]
                    {:parent-id :place :context-bits [8 9] :burst-rate burst})
        result (reduce (fn [{:keys [state proposal]} c]
                         (let [r (discovery/consider-alias state c)]
                           {:state (:state r)
                            :proposal (or (:proposal r) proposal)}))
                       {:state (discovery/make-state) :proposal nil}
                       (concat (repeat 4 (candidate 1.0))
                               (repeat 4 (candidate 0.0)) [(candidate 0.0)]))]
    {:splits (if (:proposal result) 1 0) :proposal (:proposal result)}))

(defn- calibration-gate []
  (let [model (belief/make-action-model
               {:actions 2 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
        learned (reduce (fn [m _]
                          (-> m
                              (belief/action-model-update 0 0 1 1)
                              (belief/action-model-update 1 0 0 0)))
                        model (range 12))
        log-loss (fn [m]
                   (- (/ (+ (Math/log (max 1.0e-12
                                           (second (belief/outcome-probs m 0 0))))
                            (Math/log (max 1.0e-12
                                           (first (belief/outcome-probs m 1 0)))))
                         2.0)))]
    {:learned-log-loss (log-loss learned)
     :uniform-log-loss (Math/log 2.0)
     :forward-probability (second (belief/transition-probs learned 0 0))}))

(defn- delayed-preference-gate []
  (let [model (belief/make-action-model
               {:actions 2 :states 3 :outcomes 2 :prior 0.001 :forget 1.0})
        model (assoc model
                     :transition-counts
                     (vec (for [a (range 2) s (range 3) sp (range 3)]
                            (let [next (if (zero? a) (min 2 (inc s)) s)]
                              (if (= next sp) 20.0 0.0))))
                     :outcome-counts
                     (vec (for [a (range 2) s (range 3) o (range 2)]
                            (let [next (if (zero? a) (min 2 (inc s)) s)
                                  reward (and (zero? a) (= next 2))]
                              (if (= o (if reward 1 0)) 20.0 0.0)))))
        result (efe/rollout model {:state 0 :preferences [0.0 2.0]
                                   :horizon 2 :gamma 1.0 :beam-width 3})]
    {:action (:chosen result) :efes (:efes result)}))

(defn- absence-gate []
  (let [model (em/make-model
               {:width 8 :alpha0 1.0 :beta0 1.0
                :states {:expected {:n 20.0 :counts {1 19.0}}
                         :other {:n 20.0 :counts {2 19.0}}
                         :neutral {:n 20.0 :counts {3 19.0}}}})
        base {:emission model :states [:expected :other :neutral]
              :blocks [{:id :a :offset 0 :width 8}] :floor 1.0e-12}
        missing (perception/level0-log-psi (assoc base :bits [3]))
        present (perception/level0-log-psi (assoc base :bits [1 3]))]
    {:missing-penalty (- (nth missing 2) (first missing))
     :present-lift (- (first present) (first missing))}))

(defn- lifecycle-model []
  (let [registry (first (grounding/ensure-state
                         (first (grounding/ensure-state
                                 (grounding/make-state-registry {:max-active 2}) :s0))
                         :s1))
        action (assoc (grounding/grounded-action-model registry {:actions 1 :outcomes 2})
                      :transition-counts [1.0 2.0 3.0 4.0]
                      :outcome-counts [1.0 2.0 3.0 4.0])
        emission (em/make-model
                  {:width 4 :states {0 {:n 6.0 :counts {0 5.0}}
                                     1 {:n 4.0 :counts {1 3.0}}}})
        inference (inf/make-model
                   {:sizes [2 1] :log-G [[[1.0 1.0]]]
                    :coupling-counts [{[0 0] 3.0 [0 1] 2.0}]})]
    {:registry registry :action-model action :emission emission
     :inference-model inference
     :state-discovery (assoc (discovery/make-state)
                             :aliases {:s0 {:context-bits [0] :contexts #{[0]}
                                            :error-streak 1 :stable-count 1}
                                       :s1 {:context-bits [1] :contexts #{[1]}
                                            :error-streak 1 :stable-count 1}})}))

(defn- lifecycle-gate []
  (loop [n 1 current (lifecycle-model)]
    (if (> n 20)
      {:cycles 20 :max-active (count (get-in current [:registry :active]))
       :transition-total (reduce + 0.0 (vals (:transition-counts (:action-model current))))}
      (let [retired (keyword (str "s" n))
            next-id (keyword (str "s" (inc n)))
            merged (grounding/merge-and-recycle
                    (assoc current :survivor-id :s0 :retired-id retired))
            [registry slot] (grounding/ensure-state (:registry merged) next-id)]
        (when-not (and (= 1 slot) (= 2 (:next-index registry))
                       (= 2 (count (:active registry))))
          (throw (ex-info "lifecycle capacity contract failed" {:cycle n})))
        (recur (inc n) (assoc merged :registry registry))))))

(defn- checks [aliasing calibration delayed horizon-result absence lifecycle]
  {:sp-aliasing (= 1 (:splits aliasing))
   :action-calibration (and (< (:learned-log-loss calibration)
                               (:uniform-log-loss calibration))
                            (> (:forward-probability calibration) 0.9))
   :delayed-preference (zero? (long (:action delayed)))
   :beyond-horizon (every? true? (vals (:checks horizon-result)))
   :expected-absence (and (pos? (:missing-penalty absence))
                          (pos? (:present-lift absence)))
   :beyond-capacity (and (= 20 (:cycles lifecycle))
                         (= 2 (:max-active lifecycle))
                         (= 10.0 (:transition-total lifecycle)))})

(defn run-all []
  (let [aliasing (aliasing-gate)
        calibration (calibration-gate)
        delayed (delayed-preference-gate)
        horizon-result (horizon/run-all)
        absence (absence-gate)
        lifecycle (lifecycle-gate)]
    {:schema-version 1 :benchmark :capability
     :aliasing aliasing :calibration calibration :delayed delayed
     :horizon horizon-result :absence absence :lifecycle lifecycle
     :checks (checks aliasing calibration delayed horizon-result absence lifecycle)}))

(defn -main [& _]
  (prn (run-all)))
