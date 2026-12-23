(ns holon.architecture-eow11-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- e11-approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-9))

(defn- e11-frame [kind]
  (vec (for [y (range 4) x (range 4)]
         (case kind
           :a 0.2
           :b (if (< y 2) 0.9 0.1)))))

(defn- e11-synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- e11-scope-fn [scope-state ctx]
  (let [s (long (get-in ctx [:env :state] 0))
        fine (if (zero? s) :fine/a :fine/b)
        coarse (if (zero? s) :coarse/a :coarse/b)]
    [scope-state {:path [coarse fine]
                  :node (str "scope/f" (name fine))
                  :coarse-node (str "scope/c" (name coarse))
                  :created [false false] :forced? false :capped [false false]
                  :fine-similarity 1.0 :coarse-similarity 1.0}]))

(defn- e11-scope-env
  ([] (e11-scope-env {}))
  ([{:keys [terminal-at reward-by-tick events-by-tick]
     :or {reward-by-tick {1 0.25 2 -0.5}
          events-by-tick {1 [:hit] 2 [:miss]}}}]
   (let [initial {:state 0 :tick 0}]
     {:initial initial
      :observe (fn [{:keys [state]}]
                 (let [s (long state)]
                   {:inputs {:cam (e11-frame (if (zero? s) :a :b))}
                    :needs {:energy 0.5} :drives {:drive 0.8}
                    :attention {:focus []}}))
      :step (fn [{:keys [state tick]} _]
              (let [t (inc (long (or tick 0)))
                    s (long state)
                    n (- 1 s)]
                {:env {:state n :tick t}
                 :reward (double (get reward-by-tick t 0.0))
                 :terminal? (and terminal-at (= t (long terminal-at)))
                 :events (vec (get events-by-tick t []))
                 :need-values {:energy 0.5}
                 :need-deltas {:energy (if (= t 1) 0.1 (- 0.1))}
                 :outcome 0
                 :transition {:action 0 :state s :next-state n
                              :outcome 0 :reward 0.0}}))})))

(defn- e11-grounding-cfg []
  {:max-active 4 :threshold 0.05
   :outcome-schema (grounding/make-outcome-schema [] [:hit :miss])})

(defn- e11-deferred-opts []
  (let [base (e11-synthetic-opts)]
    (-> base
        (assoc :env (e11-scope-env))
        (assoc-in [:config :grounding] (e11-grounding-cfg))
        (assoc :collaborators {:scope e11-scope-fn}))))

(deftest scope-grounded-transitions-close-on-next-observation
  (let [opts (e11-deferred-opts)
        r1 (rt/step (rt/make-runtime opts))
        action1 (long (get-in r1 [:decision :action]))
        r2 (rt/step (rt/snapshot r1))
        a-model (or (get-in r2 [:regions :action-model])
                    (get-in r2 [:beliefs :action-model]))
        reg-idx (get-in r2 [:grounding :registry :id->state])
        i0 (long (get reg-idx :fine/a))
        i1 (long (get reg-idx :fine/b))
        tc (:transition-counts a-model)
        S (long (:states a-model))
        tidx (fn [a s sp] (+ (* (+ (* (long a) S) (long s)) S) (long sp)))
        i0b (long (get-in r2 [:grounding :registry :id->state :fine/a]))
        i1b (long (get-in r2 [:grounding :registry :id->state :fine/b]))
        last-g (:last-grounded (:grounding r2))]
    (is (= 0 i0b))
    (is (= 1 i1b))
    (is (> (double (get tc (tidx action1 i0 i1) 0.0)) 0.0)
        "step-1 transition closes from s_t to observed s_{t+1}")
    (is (zero? (double (get tc (tidx action1 i0 i0) 0.0)))
        "scope-grounded transitions are not self-loops")
    (is (= :fine/a (:state-id last-g))
        "last-grounded transition is closed on the next step")
    (is (= :fine/b (:next-state-id last-g)))
    (is (= 0 (long (:state last-g))))
    (is (= 1 (long (:next-state last-g))))
    (let [r3 (rt/step r2)
          a-model3 (or (get-in r3 [:regions :action-model])
                       (get-in r3 [:beliefs :action-model]))
          tc3 (:transition-counts a-model3)
          S3 (long (:states a-model3))
          tidx3 (fn [a s sp] (+ (* (+ (* (long a) S3) (long s)) S3) (long sp)))
          action2 (long (get-in r2 [:decision :action]))]
      (is (> (double (get tc3 (tidx3 action2 i1 i0) 0.0)) 0.0)
          "step-2 transition closes from s_1 back to s_0")
      (is (zero? (double (get tc3 (tidx3 action2 i1 i1) 0.0)))))))

(deftest hierarchy-coordinator-consumes-aligned-closed-transition
  (let [base (e11-synthetic-opts)
        hcfg {:enabled? true :max-levels 2 :max-basins 4
              :min-basin-size 1 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.4
              :max-boundary-flux 0.65 :min-edge-count 1.0
              :consolidation-interval 2 :min-evidence-observations 2
              :partition-hysteresis {:cadences 1 :min-overlap 0.5}
              :level-horizon 2 :option-exploration-weight 1.0}
        seen (atom [])
        opts (-> base
                 (assoc :env (e11-scope-env))
                 (assoc-in [:config :grounding] (e11-grounding-cfg))
                 (assoc-in [:config :hierarchy] hcfg)
                 (assoc :collaborators
                        {:scope e11-scope-fn
                         :hierarchy
                         (fn [state ctx]
                           (swap! seen conj ctx)
                           (hr/step-coordinator state ctx))}))
        r1 (rt/step (rt/make-runtime opts))
        action1 (long (get-in r1 [:decision :action]))
        _ (rt/step (rt/snapshot r1))
        ctx1 (first @seen)]
    (is (= 1 (count @seen))
        "hierarchy step runs when the deferred transition closes")
    (is (= :fine/a (get-in ctx1 [:env-result :transition :state-id])))
    (is (= :fine/b (get-in ctx1 [:env-result :transition :next-state-id])))
    (is (= action1 (long (:action ctx1))))
    (is (e11-approx= 0.25 (double (:reward ctx1))))
    (is (= [:hit] (vec (:events (:env-result ctx1)))))
    (is (= {:energy 0.1} (:need-deltas (:env-result ctx1))))
    (is (= :fine/a (:prev-state-id (:env-result ctx1))))
    (is (= :fine/b (:next-state-id (:env-result ctx1))))))

(defn- e11-terminal-partition []
  (let [A [:basin :sc-a] B [:basin :sc-b]]
    {:schema-version 1 :type :partition
     :micro->basin {:fine/a A :fine/b B}
     :basin->micros {A [:fine/a] B [:fine/b]}
     :basins {A {:id A :members [:fine/a] :size 1 :confidence 1.0}
              B {:id B :members [:fine/b] :size 1 :confidence 1.0}}
     :adjacency {A #{B} B #{A}}
     :portals {}
     :metrics {:n-micro 2 :n-basins 2 :micro-diameter 1 :basin-diameter 1
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition :canonical-order [:fine/a :fine/b]}))

(deftest scope-grounded-terminal-step-0-prepares-hierarchy
  (let [base (e11-synthetic-opts)
        hcfg {:enabled? true :max-levels 2 :max-basins 4
              :min-basin-size 1 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.4
              :max-boundary-flux 0.65 :min-edge-count 1.0
              :consolidation-interval 100 :level-horizon 2 :forget 1.0
              :top-down {:base-precision 4.0}}
        opts (-> base
                 (assoc :env (e11-scope-env))
                 (assoc-in [:config :grounding] (e11-grounding-cfg))
                 (assoc-in [:config :hierarchy] hcfg)
                 (assoc :collaborators {:scope e11-scope-fn}))
        rt0 (rt/make-runtime opts)
        h1 (h/attach-partition (:hierarchy rt0) (e11-terminal-partition)
                               {:current-micro :fine/a})
        step-data (fn [opts]
                    (merge {:prev-state-id :fine/a :next-state-id :fine/a
                            :reward 0.0 :need-deltas {} :events []
                            :action 0 :drive-features {:needs {} :total-drive 0.0}
                            :uncertainty 0.0 :damage 0.0
                            :preferences [0.0 0.0 0.0]}
                           opts))
        h2 (h/step h1 (step-data {}))
        h3 (h/step h2 (step-data {:terminal? true :damage 0.5}))
        rt1 (assoc rt0 :hierarchy h3)
        r1 (rt/step rt1)
        l1 (get-in r1 [:hierarchy :levels 1])]
    (is (true? (get-in h3 [:episode :just-reset?])))
    (is (some? (get-in l1 [:current :basin])))
    (is (some? (get-in l1 [:current :option])))
    (is (seq (get-in r1 [:hierarchy :top-down :V]))
        "step 0 scope fresh-id fallback prepares top-down potential")
    (is (pos? (double (get-in r1 [:hierarchy :top-down :precision-raw]))))))

