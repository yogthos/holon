(ns holon.architecture-33c-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(defn- test-partition []
  (let [A [:basin :a] B [:basin :b]]
    {:schema-version 1 :type :partition
     :micro->basin {:a A :b B}
     :basin->micros {A [:a] B [:b]}
     :basins {A {:id A :members [:a] :size 1 :confidence 1.0}
              B {:id B :members [:b] :size 1 :confidence 1.0}}
     :adjacency {A #{B} B #{A}}
     :portals {}
     :metrics {:n-micro 2 :n-basins 2 :micro-diameter 1 :basin-diameter 1
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition :canonical-order [:a :b]}))

(defn- test-hierarchy-config []
  {:enabled? true :max-levels 2 :max-basins 4
   :min-basin-size 1 :min-clusters 2 :max-clusters 2
   :min-timescale-separation 1.2 :min-dwell-ratio 0.4
   :max-boundary-flux 0.65 :min-edge-count 1.0
   :consolidation-interval 100 :level-horizon 2
   :forget 1.0 :option-exploration-weight 1.0})

(defn- test-grounding-config [state-fn]
  (cond-> {:max-active 4 :threshold 0.05
           :outcome-schema (grounding/make-outcome-schema [] [:e1 :e2])}
    (some? state-fn) (assoc :state-fn state-fn)))

(defn- deferred-step-env [base state-id observe-fn step-fn]
  (let [orig-observe (:observe (:env base))
        orig-step (:step (:env base))
        step-no (atom -1)]
    {:initial (:initial (:env base))
     :observe (fn [e]
                (let [obs (orig-observe e)
                      id (state-id e)]
                  (assoc (merge obs (observe-fn e))
                         :state-id id :decision-state id)))
     :step (fn [e action-ctx]
             (let [k (swap! step-no inc)]
               (step-fn k (orig-step e action-ctx))))}))

(deftest runtime-deferred-hierarchy-forwards-pending-shock-and-residuals
  (let [base (synthetic-opts)
        state-id (fn [e] (if (zero? (long (:state e 0))) :a :b))
        env (deferred-step-env
             base state-id
             (fn [e]
               (if (zero? (long (:state e 0)))
                 {:shock? false}
                 {:shock? false
                  :shock-residual 9.0 :drive-residual 8.0
                  :critic-residual 7.0 :td-residual 6.0}))
             (fn [k r]
               (case (long k)
                 0 (-> r
                       (assoc :terminal? false :shock? false
                              :shock-residual 6.0 :drive-residual 1.5
                              :critic-residual 2.5 :td-residual 3.5)
                       (assoc-in [:transition :next-state-id] nil))
                 (-> r
                     (assoc :terminal? false :shock? false
                            :shock-residual 0.25 :drive-residual 0.35
                            :critic-residual 0.45 :td-residual 0.55)
                     (assoc-in [:transition :next-state-id] :s1)))))
        seen (atom [])
        snap (fn [state ctx]
               (let [er (:env-result ctx)
                     eo (:env-observation ctx)
                     ks [:shock? :shock-residual :drive-residual
                         :critic-residual :td-residual]
                     state' (hr/step-coordinator state ctx)]
                 {:terminal? (boolean (:terminal? ctx))
                  :env-result (select-keys er ks)
                  :env-observation (select-keys eo ks)
                  :shock-count (long (get-in state' [:shock :shock-count] 0))}))
        opts (-> base
                 (assoc :env env)
                 (assoc-in [:config :grounding] (test-grounding-config state-id))
                 (assoc-in [:config :hierarchy] (test-hierarchy-config))
                 (assoc :collaborators
                        {:hierarchy (fn [state ctx]
                                      (let [entry (snap state ctx)]
                                        (swap! seen conj entry)
                                        (hr/step-coordinator state ctx)))}))
        rt0 (rt/make-runtime opts)
        rt1 (rt/step rt0)
        _ (is (some? (:grounding-pending rt1)))
        _ (rt/step rt1)
        [pending current] @seen]
    (is (= 2 (count @seen))
        "deferred close runs pending then current hierarchy stage")
    (is (= {:shock? false :shock-residual 6.0 :drive-residual 1.5
            :critic-residual 2.5 :td-residual 3.5}
           (:env-result pending))
        "pending pass receives saved step t-1 shock/residual fields")
    (is (= {} (:env-observation pending))
        "pending pass strips step t shock keys from env-observation")
    (is (= 1 (long (:shock-count pending)))
        "pending residual 6.0 trips CUSUM instead of step t residuals")
    (is (= {:shock? false :shock-residual 0.25 :drive-residual 0.35
            :critic-residual 0.45 :td-residual 0.55}
           (:env-result current)))
    (is (= {:shock? false :shock-residual 9.0 :drive-residual 8.0
            :critic-residual 7.0 :td-residual 6.0}
           (:env-observation current))
        "current pass retains step t env-observation shock fields")
    (is (= 1 (long (:shock-count current))))))

(deftest runtime-deferred-pending-detects-env-observation-and-region-shock
  (let [base (synthetic-opts)
        orig-observe (:observe (:env base))
        orig-step (:step (:env base))
        env {:initial (:initial (:env base))
             :observe (fn [e]
                        (assoc (orig-observe e)
                               :state-id :a :decision-state :a
                               :shock? true))
             :step (fn [e a]
                     (let [r (orig-step e a)]
                       (-> r
                           (assoc :terminal? false :shock? false)
                           (assoc-in [:transition :next-state-id] nil))))}
        gcfg (test-grounding-config (fn [ctx] (get-in ctx [:env-observation :state-id])))
        opts (-> base
                 (assoc :env env)
                 (assoc-in [:config :grounding] gcfg)
                 (assoc-in [:config :hierarchy] (test-hierarchy-config)))
        r1 (rt/step (rt/make-runtime opts))]
    (is (true? (get-in r1 [:grounding-pending :shock?]))
        "deferred pending shock reads env-observation shock flag"))
  (let [base (synthetic-opts)
        orig-observe (:observe (:env base))
        orig-step (:step (:env base))
        env {:initial (:initial (:env base))
             :observe (fn [e]
                        (assoc (orig-observe e)
                               :state-id :a :decision-state :a))
             :step (fn [e a]
                     (let [r (orig-step e a)]
                       (-> r
                           (assoc :terminal? false :shock? false)
                           (assoc-in [:transition :next-state-id] nil))))}
        gcfg (test-grounding-config (fn [ctx] (get-in ctx [:env-observation :state-id])))
        opts (-> base
                 (assoc :env env)
                 (assoc-in [:config :grounding] gcfg)
                 (assoc-in [:config :hierarchy] (test-hierarchy-config))
                 (assoc-in [:config :regions-event-fn] (constantly {})))
        learn (:regions (::rt/collaborators (rt/make-runtime opts)))
        opts (assoc opts :collaborators
                    {:regions (fn [state ctx]
                                (cond-> (learn state ctx)
                                  (= 1 (:step ctx))
                                  (assoc-in [:channel-calibration :c] {:regime :shock})))})
        runs (take 5 (iterate rt/step (rt/make-runtime opts)))]
    (is (= [false true false false]
           (map #(get-in % [:grounding-pending :shock?]) (rest runs)))
        "a region's shock is told of the step that brings it, and once")))

(deftest runtime-pending-hierarchy-ignores-current-step-region-shock
  (let [base (synthetic-opts)
        state-id (fn [e] (if (zero? (long (:state e 0))) :a :b))
        env (deferred-step-env
             base state-id (fn [_] {})
             (fn [k r]
               (-> r
                   (assoc :terminal? false)
                   (assoc-in [:transition :next-state-id]
                             (when (= 1 (long k)) :s1)))))
        seen (atom [])
        opts0 (-> base
                  (assoc :env env)
                  (assoc-in [:config :grounding] (test-grounding-config state-id))
                  (assoc-in [:config :hierarchy] (test-hierarchy-config)))
        base-rt (rt/make-runtime opts0)
        orig (::rt/collaborators base-rt)
        orig-regions (:regions orig)
        opts (assoc opts0 :collaborators
                    (assoc orig
                           :regions
                           (fn [state ctx]
                             (let [s' (orig-regions state ctx)]
                               (if (= 1 (long (:step ctx)))
                                 (assoc-in s' [:channel-calibration :test]
                                           {:regime :shock})
                                 s')))
                           :hierarchy
                           (fn [state ctx]
                             (let [state' (hr/step-coordinator state ctx)]
                               (swap! seen conj
                                      (long (get-in state' [:shock :shock-count] 0)))
                               state'))))
        rt1 (rt/step (rt/make-runtime opts))
        _ (is (some? (:grounding-pending rt1)))
        _ (rt/step rt1)]
    (is (= 2 (count @seen)))
    (is (= [0 1] @seen)
        "pending pass ignores step t region shock; current pass sees it")))

(deftest runtime-nil-pending-state-id-keeps-current-hierarchy-step
  (let [base (synthetic-opts)
        orig-observe (:observe (:env base))
        orig-step (:step (:env base))
        env {:initial (:initial (:env base))
             :observe (fn [e]
                        (dissoc (orig-observe e) :state-id :decision-state))
             :step (fn [e action-ctx]
                     (update (orig-step e action-ctx)
                             :transition dissoc :next-state-id))}
        calls (atom 0)
        opts (-> base
                 (assoc :env env)
                 (assoc-in [:config :grounding]
                           (test-grounding-config nil))
                 (assoc-in [:config :hierarchy] (test-hierarchy-config))
                 (assoc :collaborators
                        {:scope (fn [state _ctx] state)
                         :hierarchy (fn [state ctx]
                                      (swap! calls inc)
                                      (hr/step-coordinator state ctx))}))
        r1 (rt/step (rt/make-runtime opts))]
    (is (nil? (:grounding-pending r1))
        "missing grounding state id does not store a pending transition")
    (is (= 1 (long @calls))
        "hierarchy still runs current step when sid-deferred is nil")
    (is (= 1 (long (get-in r1 [:hierarchy :clock :tick])))
        "current hierarchy transition advances instead of dropping")))
(deftest runtime-terminal-step-after-deferred-grounding-closes-both-hierarchy-transitions
  (let [base (synthetic-opts)
        cfg (:config base)
        hcfg {:enabled? true :max-levels 2 :max-basins 4
              :min-basin-size 1 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.4
              :max-boundary-flux 0.65 :min-edge-count 1.0
              :consolidation-interval 100 :level-horizon 2
              :forget 1.0 :option-exploration-weight 1.0}
        gcfg {:max-active 4 :threshold 0.05
              :outcome-schema (grounding/make-outcome-schema [] [:e1 :e2])
              :state-fn (fn [ctx] (get-in ctx [:env-observation :state-id]))}
        step-calls (atom 0)
        orig-observe (:observe (:env base))
        orig-step (:step (:env base))
        env {:initial (:initial (:env base))
             :observe (fn [e]
                        (let [obs (orig-observe e)
                              id (if (zero? (long (:state e 0))) :a :b)]
                          (assoc obs :state-id id :decision-state id)))
             :step (fn [e action-ctx]
                     (let [k (swap! step-calls inc)
                           r (orig-step e action-ctx)]
                       (if (= 1 (long k))
                         (assoc-in (assoc r :terminal? false)
                                   [:transition :next-state-id] nil)
                         (assoc r :terminal? true :damage 0.5))))}
        seen (atom [])
        opts (-> base
                 (assoc :env env)
                 (assoc-in [:config :grounding] gcfg)
                 (assoc-in [:config :hierarchy] hcfg)
                 (assoc :collaborators
                        {:hierarchy (fn [state ctx]
                                      (swap! seen conj ctx)
                                      (hr/step-coordinator state ctx))}))
        rt0 (rt/make-runtime opts)
        h0 (h/attach-partition (:hierarchy rt0) (test-partition)
                               {:current-micro :a})
        rt1 (rt/step (assoc rt0 :hierarchy h0))
        ctxs-after-first (vec @seen)
        rt2 (rt/step rt1)
        ctxs-after-second (vec @seen)
        h2 (:hierarchy rt2)
        terminal-events (filter #(and (= :option-terminated (:kind %))
                                      (= :terminal-episode-end (:cause %)))
                                (:events h2))]
    (is (some? (:grounding-pending rt1))
        "first non-terminal tick stores deferred grounding pending")
    (is (empty? ctxs-after-first)
        "deferred non-terminal tick skips hierarchy stage")
    (is (= 2 (count ctxs-after-second))
        "terminal tick runs hierarchy on closed pending then current terminal ctx")
    (is (= 1 (count (filter :terminal? ctxs-after-second)))
        "terminal hierarchy context fires exactly once")
    (is (= 1 (count (filter #(= :terminal-episode-end (:cause %))
                            terminal-events)))
        "terminal episode close fires exactly once")
    (let [[first-ctx second-ctx] ctxs-after-second]
      (is (false? (boolean (:terminal? first-ctx))))
      (is (= :b (get-in first-ctx [:env-result :transition :next-state-id])))
      (is (= :a (get-in first-ctx [:env-result :transition :state-id])))
      (is (true? (boolean (:terminal? second-ctx))))
      (is (true? (boolean (get-in second-ctx [:env-result :terminal?]))))
      (is (== 0.5 (double (get-in second-ctx [:env-result :damage])))))
    (is (true? (get-in h2 [:episode :just-reset?]))
        "terminal hierarchy state resets episode after current terminal ctx")
    (is (nil? (get-in h2 [:levels 1 :current :basin])))
    (is (nil? (get-in h2 [:levels 1 :current :option])))
    (is (seq terminal-events)
        "terminal transition closes active hierarchy option in order")
    (is (some #(and (== 0.5 (double (:damage %)))
                    (= :terminal-episode-end (:cause %)))
              terminal-events)
        "terminal damage from current step reaches hierarchy close-out")
    (is (nil? (:grounding-pending rt2)))
    (is (sm/validate-state
         (dissoc rt2 :holon.sensorimotor.runtime/config
                 :holon.sensorimotor.runtime/collaborators)))))

(deftest sojourn-cost-uses-multi-need-total-drive-preference-order
  (let [health {:id :health :setpoint 1.0 :range [0.5 1.0]
                :weight 1.0 :exponent 1.0 :floor 0.1}
        energy {:id :energy :setpoint 1.0 :range [0.5 1.0]
                :weight 1.0 :exponent 1.0}
        needs [health energy]
        schema (grounding/make-outcome-schema needs [:danger] {:threshold 0.05})
        values {:health 0.3 :energy 0.9}
        opts {:sojourn-cost-weight 1.0 :event-utilities {:danger -1.0}}
        utilities (grounding/outcome-utilities schema needs values opts)
        prefs (grounding/preferences-from-needs schema needs values
                                               (assoc opts :beta 1.0))
        idx (fn [pred]
              (first (keep-indexed (fn [i e] (when (pred e) i)) (:entries schema))))
        health-gain (idx #(and (= :health (:need %)) (= 1 (long (:bin %)))))
        health-stable (idx #(and (= :health (:need %)) (zero? (long (:bin %)))))
        energy-stable (idx #(and (= :energy (:need %)) (zero? (long (:bin %)))))
        danger (idx #(= :danger (:event %)))]
    (is (= (grounding/outcome-utilities schema needs values)
           (grounding/outcome-utilities schema needs values
                                        {:sojourn-cost-weight 0.0}))
        "zero sojourn weight preserves exact default utilities")
    (is (> (double (nth utilities health-gain))
           (double (nth utilities energy-stable)))
        "distressed healing must outrank healthy neutral under sojourn cost")
    (is (> (double (nth utilities health-gain))
           (double (nth utilities health-stable))))
    (is (> (double (nth utilities energy-stable))
           (double (nth utilities danger))))
    (is (> (double (nth prefs health-gain))
           (double (nth prefs energy-stable)))
        "softmax preference order follows total-drive sojourn shaping")
    (is (> (double (nth prefs energy-stable))
           (double (nth prefs danger))))))

(deftest runtime-forwards-top-level-anti-dwell-and-distill-config
  (let [base (synthetic-opts)
        top {:anti-dwell-weight 0.5 :anti-dwell-scale 0.25
             :settle-weight 0.25 :anti-dwell-drive 0.9
             :habitual-distill-rate 0.5
             :habitual-distill-min-confidence 0.3
             :habitual-distill-min-margin 0.0
             :habitual-distill-max-uncertainty 1.0
             :habitual-distill-max-delta 0.05}
        top-opts (merge base top)
        nested-opts (update base :config merge top)
        rt-top (rt/make-runtime top-opts)
        rt-nested (rt/make-runtime nested-opts)
        cfg-top (:config (:holon.sensorimotor.runtime/config rt-top))
        cfg-nested (:config (:holon.sensorimotor.runtime/config rt-nested))
        merged (hr/decision-efe-opts
                cfg-top {:total-drive 0.9 :drive-features {:total-drive 0.9}
                         :inference-decision {:state-prior {}
                                              :state-prior-precision 0.0}}
                {:preferences [0.0 0.0] :state 0})]
    (doseq [k (keys top)]
      (is (= (get top k) (get cfg-top k))
          (str "top-level " k " forwarded into runtime config")))
    (is (= (select-keys cfg-top (keys top))
           (select-keys cfg-nested (keys top))))
    (is (= 0.5 (double (:anti-dwell-weight merged))))
    (is (= 0.25 (double (:anti-dwell-scale merged))))
    (is (= 0.25 (double (:settle-weight merged))))
    (is (= 0.9 (double (:anti-dwell-drive merged))))
    (let [a (rt/step (rt/step (rt/make-runtime top-opts)))
          b (rt/step (rt/step (rt/make-runtime nested-opts)))
          off (rt/step (rt/step (rt/make-runtime base)))]
      (is (= (:habitual a) (:habitual b))
          "top-level habitual distill config matches nested config behavior")
      (is (zero? (long (or (get-in a [:habitual :distill-step]) 0))))
      (is (= (select-keys (:habitual a) [:weights :choice-weights])
             (select-keys (:habitual off) [:weights :choice-weights]))))))
