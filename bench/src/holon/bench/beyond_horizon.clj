(ns holon.bench.beyond-horizon
  "Generic sparse-outcome chain for checking credit propagation beyond the
  primitive EFE horizon through learned options and goal-state priors."
  (:require [holon.agent.efe :as efe]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.inference-control :as ctrl]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(def distance 12)
(def primitive-horizon 3)
(def option-horizon 3)
(def max-steps 24)
(def states (mapv #(keyword (str "s" %)) (range (inc distance))))
(def start :s0)
(def goal :s12)
(def preferences {:reward/external [-2.0 0.0 2.0]})

(defn- corridor-partition []
  (let [micro->basin (zipmap states states)
        basin->micros (into {} (for [s states] [s [s]]))
        adjacency (into {}
                        (for [s states
                              :let [i (.indexOf states s)]]
                          [s (set (for [j [(dec i) (inc i)]
                                        :when (<= 0 j distance)]
                                    (nth states j)))]))]
    {:schema-version 1 :type :partition
     :micro->basin micro->basin :basin->micros basin->micros
     :basins (into {} (for [s states]
                        [s {:id s :members [s] :size 1 :confidence 1.0}]))
     :adjacency adjacency :portals {}
     :metrics {:n-micro (count states) :n-basins (count states)
               :micro-diameter distance :basin-diameter distance
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition :canonical-order (canon/sort-canonical states)}))

(defn- outcome-schema []
  (grounding/make-outcome-schema
   [] [] {:factored? true :reward {:id :external}}))

(defn- config []
  (h/merge-config
   {:max-degree 4 :forget 1.0 :prior 1.0
    :level-horizon option-horizon :level-gamma 1.0 :level-beam-width 4
    :duration-discount-mode :expected :duration-cost-mode :none
    :option-exploration-weight 0.0}))

(defn make-level []
  (let [cfg (config)
        level (levels/make-relational-level
               1 (corridor-partition)
               {:config cfg :outcome-schema (outcome-schema)})]
    (assoc level :config cfg
           :current (assoc (:current level) :basin start))))

(defn- outcome [schema reward]
  (grounding/encode-observation-outcome
   schema {:need-deltas {} :events #{} :reward reward}))

(defn- observe-row [model schema state oid next reward]
  (let [encoded (outcome schema reward)]
    (reduce (fn [m _] (sm/observe-option m state oid next encoded 1))
            model (range 20))))

(defn learn-transitions [level]
  (let [schema (:outcome-schema level)]
    (update level :semimarkov
            (fn [model]
              (reduce
               (fn [m state]
                 (reduce
                  (fn [m oid]
                    (let [option (get-in m [:options oid])
                          next (:target option)
                          forward? (and (= :reach (:kind option))
                                        (> (.indexOf states next)
                                           (.indexOf states state)))
                          reward (if (and forward? (= goal next)) 1.0 0.0)]
                      (observe-row m schema state oid next reward)))
                  m (sm/available-options m state)))
               model states)))))

(defn shuffle-transitions [level]
  (update-in level [:semimarkov :transition-counts]
             (fn [counts]
               (let [entries (sort-by (comp canon/canonical-key key) counts)]
                 (into {}
                       (map (fn [[[state oid] _] [_ row]]
                              [[state oid] row])
                            entries (reverse entries)))))))

(defn- reward-potential [level]
  (let [preference-values [-2.0 0.0 2.0]]
    (into {}
          (for [state states
                :let [utility
                      (reduce
                       (fn [best oid]
                         (let [raw (sm/outcome-probs
                                    (get-in level [:semimarkov]) state oid)
                               probs (if (map? raw) (get raw :reward/external) raw)
                               value (reduce + 0.0
                                             (map #(* (double %1) (double %2))
                                                  preference-values probs))]
                           (max best value)))
                       Double/NEGATIVE_INFINITY
                       (sm/available-options (get-in level [:semimarkov]) state))]
                :when (pos? utility)]
          [state (/ utility 2.0)]))))

(defn- neutral-transitions [level]
  (update level :semimarkov
          (fn [model]
            (assoc model :modality-outcome-counts
                   (into {}
                         (for [[k _] (:modality-outcome-counts model)]
                           [k #:reward{:external {1 20.0}}]))))))

(defn- goal-context [level current]
  (let [rows (ctrl/empirical-rows level)
        potential (ctrl/diffuse-subgoal
                   (reward-potential level) rows {:steps distance :decay 0.99})
        index (planner/basin-index-map level)]
    (merge {:preferences preferences
            :inferred-belief {current 1.0}}
           (ctrl/efe-goal-opts
            potential 8.0 {:state-index-fn #(get index %)}))))

(defn- execute-option [current option-id]
  (let [option-kind (if (= current (sm/stay-option-id current)) :stay :reach)]
    (if (= :stay option-kind)
      current
      (let [i (.indexOf states current)
            forward (when (< i distance) (nth states (inc i)))
            backward (when (pos? i) (nth states (dec i)))]
        (cond
          (= option-id (sm/reach-option-id current forward)) forward
          (= option-id (sm/reach-option-id current backward)) backward
          :else current)))))

(defn- option-trajectory [level]
  (loop [level level current start step 0 trajectory [start] first-option nil]
    (if (or (= current goal) (>= step max-steps))
      {:reached? (= current goal) :steps step
       :reward (if (= current goal) 1.0 0.0)
       :trajectory trajectory :initial-option first-option}
      (let [level (assoc-in level [:current :basin] current)
            selection (planner/select-option
                       level (goal-context level current) (:config level))
            next (execute-option current (:option selection))]
        (recur level next (inc step) (conj trajectory next)
               (or first-option (:option selection)))))))

(defn- dense-primitive-model []
  (let [n (count states)
        model (belief/make-action-model
               {:actions 2 :states n :outcomes 3 :prior 0.001 :forget 1.0})]
    (assoc model
           :observations (* 2 n 100)
           :transition-counts
           (vec (for [a (range 2) s (range n) sp (range n)]
                  (let [next (if (or (zero? a) (= s distance)) s (inc s))]
                    (if (= sp next) 100.0 0.0))))
           :outcome-counts
           (vec (for [a (range 2) s (range n) o (range 3)]
                  (let [next (if (or (zero? a) (= s distance)) s (inc s))
                        reward? (= next distance)]
                    (if (= o (if reward? 2 1)) 100.0 0.0)))))))

(defn- primitive-step [model state]
  (let [result (efe/rollout
                model {:state state :preferences [-2.0 0.0 2.0]
                       :horizon primitive-horizon :gamma 1.0 :beam-width 4
                       :open-loop? true})]
    (:chosen result)))

(defn- primitive-trajectory []
  (let [model (dense-primitive-model)]
    (loop [state 0 step 0 trajectory [0] first-action nil]
      (if (or (= state distance) (>= step max-steps))
        {:reached? (= state distance) :steps step
         :reward (if (= state distance) 1.0 0.0)
         :trajectory (mapv states trajectory) :initial-action first-action}
        (let [action (primitive-step model state)
              next (if (or (zero? action) (= state distance)) state (inc state))]
          (recur next (inc step) (conj trajectory next)
                 (or first-action action)))))))

(defn- checks [arms]
  {:hierarchical-beats-primitive
   (and (:reached? (:hierarchical arms))
        (not (:reached? (:primitive arms))))
   :hierarchical-beats-frozen
   (and (:reached? (:hierarchical arms))
        (not (:reached? (:frozen arms))))
   :hierarchical-beats-placebo
   (and (:reached? (:hierarchical arms))
        (not (:reached? (:shuffled-transitions arms))))
   :hierarchical-beats-no-reward
   (and (:reached? (:hierarchical arms))
        (not (:reached? (:no-reward arms))))})

(defn run-all []
  (let [learned (learn-transitions (make-level))
        frozen (make-level)
        shuffled (shuffle-transitions learned)
        no-reward (neutral-transitions learned)
        arms {:primitive (primitive-trajectory)
              :hierarchical (option-trajectory learned)
              :frozen (option-trajectory frozen)
              :shuffled-transitions (option-trajectory shuffled)
              :no-reward (option-trajectory no-reward)}]
    {:schema-version 1 :benchmark :beyond-horizon
     :distance distance :primitive-horizon primitive-horizon
     :option-horizon option-horizon :max-steps max-steps
     :states states :preferences preferences
     :config [{:arm :primitive} {:arm :hierarchical}
              {:arm :frozen} {:arm :shuffled-transitions}
              {:arm :no-reward}]
     :arms arms :checks (checks arms)}))

(defn -main [& _]
  (prn (run-all)))
