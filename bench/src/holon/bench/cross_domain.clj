(ns holon.bench.cross-domain
  "Adapter-only code dependency graph and market-stream generality fixtures."
  (:require [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.agent.working-context :as context]
            [holon.bench.hierarchical-inference-scenarios :as scenarios]
            [holon.sensorimotor.runtime :as rt]
            [holon.spatial :as spatial]
            [holon.store :as store]))

(def cells (spatial/all-cells 1))
(def cell-a (nth cells 0))
(def cell-b (nth cells 1))

(defn- frame [cell regime]
  {:level 2 :cell-id cell :cell-p1 cell :cell-p2 cell
   :layout-epoch 0 :regime-epoch regime :sojourn-scale 2.0})

(defn- event-row [id cell regime state action outcome tick payload]
  {:ep-id id :level 2 :cell-id cell :cell-p1 cell :cell-p2 cell
   :layout-epoch 0 :regime-epoch regime :episode-number 0
   :start-tick tick :end-tick (inc tick) :time-bucket tick
   :state-id state :action-or-option action :outcome outcome
   :need-deltas {} :duration 1.0 :reward 0.0 :damage 0.0
   :surprise 0.0 :salience 2.0 :cue-sdr [0] :payload payload})

(defn- append-domain-history! [store-impl cell regime state action outcome payload]
  (store/append-episodes!
   store-impl
   (for [i (range 32)]
     (event-row (str "event-" cell "-" regime "-" i) cell regime
                state action outcome i payload))))

(defn- request [tick cell regime]
  {:tick tick :frame (frame cell regime) :goal-frames []
   :cue-bits [0] :hot-evidence 0 :regime-epoch regime})

(defn- outcome-log-loss [result state action outcome]
  (let [overlay (context/rebuild-overlay (:entries result))
        counts (get-in overlay [:overlays :outcomes [state action]] {})
        total (reduce + 0.0 (vals counts))
        p (if (pos? total) (/ (double (get counts outcome 0.0)) total) 0.5)]
    (- (Math/log (max 1.0e-12 p)))))

(defn- dependency-layout [graph roots]
  (let [nodes (vec (sort-by pr-str
                            (set (concat roots (keys graph) (mapcat val graph)))))
        steps (loop [frontier (vec (distinct roots)) seen #{} steps []]
                (if (empty? frontier)
                  steps
                  (let [seen (into seen frontier)
                        next (vec (distinct
                                   (remove seen (mapcat #(get graph % []) frontier))))]
                    (recur next seen (conj steps (vec (sort-by pr-str frontier)))))))
        relations (vec (for [[a bs] graph b bs]
                         {:a a :b b :weight 1.0 :kind :dependency}))
        layout (spatial/make-layout
                nodes {:hints {:relations relations} :temporal-steps steps}
                {:addressing :spectral})
        node-cells (into {} (map (fn [node]
                                   [node (spatial/layout-address layout node)]) nodes))]
    {:cells (mapv node-cells nodes)
     :node-cells node-cells
     :layout layout
     :addressing (:addressing layout)
     :active-sources (:active-sources layout)
     :propagated-events (dec (count steps))}))

(defn- sensor-frame [domain idx]
  (let [frame (vec (for [y (range 4) x (range 4)]
                     (let [tile (+ (* 2 (quot y 2)) (quot x 2))]
                       (if (bit-test (long idx) tile) 0.85 0.15))))]
    (if (= :market domain) (mapv #(- 1.0 (double %)) frame) frame)))

(defn- energy-for [state]
  (+ 0.5 (* 0.5 (/ (double state) 3.0))))

(defn- domain-observe [domain env]
  (let [state (long (:state-id env))
        energy (energy-for state)]
    {:inputs {:frame (sensor-frame domain state)}
     :need-values {:energy energy} :needs {:energy energy}
     :state-id state :decision-state state
     :channels {:reward (max 0.0 (double (:last-reward env 0.0))) :seen 1}
     :attention {:focus []}}))

(defn- domain-next-state [domain state action]
  (if (= :market domain)
    (case (long action) 0 0 1 (long state) 2 3 (long state))
    (case (long action)
      0 (max 0 (dec (long state)))
      1 (long state)
      2 (min 3 (inc (long state)))
      (long state))))

(def ^:private start {:state-id 0 :step-in-episode 0 :last-reward 0.0})

(defn- domain-step [domain env action-ctx]
  (let [state (long (:state-id env))
        action (long (:action action-ctx 0))
        next-state (domain-next-state domain state action)
        goal? (and (= 3 next-state) (not= 3 state))
        reward (if goal? 1.0 -0.02)
        step-in (inc (long (:step-in-episode env 0)))
        terminal? (or goal? (>= step-in 4))
        energy (energy-for next-state)
        env' (assoc env :state-id next-state :step-in-episode step-in
                    :last-reward reward)]
    {:env (if terminal? start env') :reward reward :terminal? terminal?
     :final-observation (when terminal? (domain-observe domain env'))
     :need-values {:energy energy}
     :need-deltas {:energy (- energy (energy-for state))}
     :events (if goal? #{:goal} #{})
     :transition {:action action :state state :next-state next-state
                  :state-id state :next-state-id next-state
                  :outcome (if goal? 1 0) :reward reward}}))

(defn- domain-env [domain]
  {:initial start
   :observe (fn [env] (domain-observe domain env))
   :step (fn [env action-ctx] (domain-step domain env action-ctx))})

(defn- shared-runtime-gate [domain episodic-store]
  (let [opts (scenarios/runtime-opts
              :multi_room_sparse
              {:random? true
               :runtime-config {:episodic-store episodic-store
                                :consolidation {:enabled? true}}}
              0)
        runtime (rt/advance (rt/make-runtime (assoc opts :env (domain-env domain))) 12)]
    {:steps (long (:step runtime))
     :emission-observations (long (get-in runtime [:inference :emission :observations] 0))
     :action-observations (long (get-in runtime [:beliefs :action-model :observations] 0))
     :consolidations (long (get-in runtime [:consolidation :counters :consolidations] 0))}))

(defn- runtime-pass? [runtime]
  (and (= 12 (:steps runtime))
       (= 12 (:emission-observations runtime))
       (pos? (:consolidations runtime))))

(defn- code-gate []
  (let [graph {:core [:parser] :parser [:analyzer] :analyzer [:codegen]}
        layout (dependency-layout graph [:core])
        inner (episodic/memory-episodic-store)
        block (spatial/where-block (:layout layout) (keys (:node-cells layout)))]
    (append-domain-history! inner cell-a 1 :analyzer :propagate 1
                            {:event :fault :next-state-id :codegen})
    (append-domain-history! inner cell-b 1 :analyzer :propagate 0
                            {:event :edit :next-state-id :parser})
    (let [result (retrieval/retrieve-context inner {} (request 40 cell-a 1))
          wrong (retrieval/retrieve-context inner {} (request 40 cell-b 1))]
      (assoc (dissoc layout :layout)
             :where-block block
             :log-loss (outcome-log-loss result :analyzer :propagate 1)
             :global-log-loss (Math/log 2.0)
             :wrong-subsystem-log-loss (outcome-log-loss wrong :analyzer :propagate 1)
             :scanned (get-in result [:counters :scanned])
             :loaded (get-in result [:counters :loaded])
             :runtime (shared-runtime-gate :code inner)))))

(defn- payload-regime-log-loss [result expected]
  (let [regimes (map #(get-in % [:payload :regime]) (:entries result))
        p (if (seq regimes)
            (/ (double (count (filter #{expected} regimes))) (count regimes))
            0.5)]
    (- (Math/log (max 1.0e-12 p)))))

(defn- market-gate []
  (let [inner (episodic/memory-episodic-store)]
    (append-domain-history! inner cell-a 1 :risk-on :rebalance 1
                            {:price 104.0 :volume 1.4 :regime :bull})
    (append-domain-history! inner cell-a 2 :risk-on :rebalance 0
                            {:price 96.0 :volume 2.1 :regime :bear})
    (let [result (retrieval/retrieve-context inner {} (request 50 cell-a 1))
          wrong (retrieval/retrieve-context inner {} (request 50 cell-a 2))]
      {:log-loss (payload-regime-log-loss result :bull)
       :global-log-loss (Math/log 2.0)
       :wrong-regime-log-loss (payload-regime-log-loss wrong :bull)
       :regime-epoch 1 :placebo-regime-epoch 2
       :placebo-payload-regimes (vec (distinct (map #(get-in % [:payload :regime])
                                                    (:entries wrong))))
       :scanned (get-in result [:counters :scanned])
       :loaded (get-in result [:counters :loaded])
       :runtime (shared-runtime-gate :market inner)})))

(defn run-all []
  (let [code (code-gate)
        market (market-gate)]
    {:schema-version 1 :benchmark :cross-domain
     :code code :market market
     :checks {:code-dependency-geometry
              (and (= 3 (:propagated-events code))
                   (seq (:where-block code))
                   (< (:log-loss code) (:global-log-loss code))
                   (< (:log-loss code) (:wrong-subsystem-log-loss code))
                   (<= (:scanned code) 256)
                   (runtime-pass? (:runtime code)))
              :market-regime-retrieval
              (and (< (:log-loss market) (:global-log-loss market))
                   (< (:log-loss market) (:wrong-regime-log-loss market))
                   (not= (:regime-epoch market) (:placebo-regime-epoch market))
                   (= [:bear] (:placebo-payload-regimes market))
                   (<= (:scanned market) 256)
                   (runtime-pass? (:runtime market)))}}))

(defn -main [& _]
  (prn (run-all)))
