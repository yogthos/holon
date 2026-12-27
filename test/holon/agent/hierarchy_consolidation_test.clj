(ns holon.agent.hierarchy-consolidation-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchical-inference :as hinf]
            [holon.agent.hierarchical-inference-control :as hcontrol]
            [holon.agent.hierarchical-inference-model :as hmodel]
            [holon.agent.hierarchy :as h]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.episodic :as episodic]
            [holon.agent.hierarchy-consolidation :as cons]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-interrupts :as interrupts]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-option-planning :as option-planning]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.agent.hierarchy-sync :as hsync]
            [holon.agent.hierarchy-transfer :as transfer]
            [holon.agent.metastable :as m]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]
            [holon.store :as store]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1.0e-8))

(defn- outcome-schema []
  (grounding/make-outcome-schema
   [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- make-coord [cfg actions]
  (h/make-coordinator
   {:config cfg
    :outcome-schema (outcome-schema)
    :registry (grounding/make-state-registry {:max-active 16})
    :actions actions}))

(defn- zero-df [] {:needs {} :total-drive 0.0})

(defn- step-data [prev next reward deltas events]
  {:prev-state-id prev :next-state-id next :reward reward
   :need-deltas deltas :events events :action 0
   :drive-features (zero-df) :uncertainty 0.0 :damage 0.0
   :preferences [0.0 0.0 0.0]})

(defn- singleton-partition [micros basin-ids adjacency]
  (let [m2b (zipmap micros basin-ids)
        b2m (into {} (for [[m b] m2b] [b [m]]))
        basins (into {} (for [b basin-ids]
                          [b {:id b :members (get b2m b)
                              :size 1 :confidence 1.0}]))
        n (count micros)
        adj (into {} (for [b basin-ids]
                       [b (set (get adjacency b #{}))]))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency adj :portals {}
     :metrics {:n-micro n :n-basins (count basin-ids)
               :micro-diameter (dec n) :basin-diameter (dec n)
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :modularity 0.5 :block-null-gain 4.0
               :complexity-penalty 1.0 :partition-score 3.0}
     :status :partition
     :canonical-order (canon/sort-canonical micros)}))

(defn- corridor-partition []
  (singleton-partition
   [:a :b :c :d]
   [[:basin :a] [:basin :b] [:basin :c] [:basin :d]]
   {[:basin :a] #{[:basin :b]}
    [:basin :b] #{[:basin :a] [:basin :c]}
    [:basin :c] #{[:basin :b] [:basin :d]}
    [:basin :d] #{[:basin :c]}}))

(defn- fork-partition []
  (singleton-partition
   [:a :b :c]
   [[:basin :a] [:basin :b] [:basin :c]]
   {[:basin :a] #{[:basin :b] [:basin :c]}
    [:basin :b] #{[:basin :a]}
    [:basin :c] #{[:basin :a]}}))

(defn- spawn-coord
  ([] (spawn-coord {}))
  ([overrides]
   (make-coord
    (merge {:max-levels 3 :spawn-max-levels 3 :spawn-min-evidence 4
            :min-evidence-observations 4 :consolidation-interval 100
            :min-basin-size 2 :min-clusters 2 :max-clusters 2
            :min-timescale-separation 1.2 :min-dwell-ratio 0.5
            :max-boundary-flux 0.5 :min-edge-count 1.0
            :partition-hysteresis {:cadences 1 :min-overlap 0.5}
            :level-horizon 2 :forget 1.0
            :duration-prior {:shape 10.0 :rate 1.0}}
           overrides)
    2)))

(defn- observe-n [model state oid next outcome n]
  (reduce (fn [m _] (sm/observe-option m state oid next outcome 1))
          model (range (long n))))

(defn- seed-stay-row [model state next outcome n]
  (observe-n model state (sm/stay-option-id state) next outcome n))

(defn- seed-corridor-counts [model]
  (let [A [:basin :a] B [:basin :b] C [:basin :c] D [:basin :d]]
    (-> model
        (seed-stay-row A A 0 2)
        (seed-stay-row A B 0 10)
        (seed-stay-row B A 0 10)
        (seed-stay-row B B 0 2)
        (seed-stay-row B C 0 1)
        (seed-stay-row C B 0 1)
        (seed-stay-row C C 0 2)
        (seed-stay-row C D 0 10)
        (seed-stay-row D C 0 10)
        (seed-stay-row D D 0 2))))

(defn- seed-complete-counts [model states]
  (reduce (fn [m s]
            (reduce (fn [m2 t] (seed-stay-row m2 s t 0 5))
                    m states))
          model states))

(defn- with-level1-model [coord f]
  (update-in coord [:levels 1 :semimarkov] f))

(defn- fill-residual [coord n]
  (reduce (fn [c i]
            (h/step c (assoc (step-data :a :a 0.0 {} []) :drive-residual 1.0)))
          coord (range (long n))))

(defn- spawn-ready-coord [& [overrides]]
  (let [c (spawn-coord overrides)
        c1 (h/attach-partition c (corridor-partition) {:current-micro :a})
        c2 (with-level1-model c1 seed-corridor-counts)]
    (fill-residual c2 4)))

(defn- spawn-ready-complete-coord []
  (let [c (spawn-coord)
        c1 (h/attach-partition c (corridor-partition) {:current-micro :a})
        states (planner/basin-ids (get-in c1 [:levels 1]))
        c2 (with-level1-model c1 #(seed-complete-counts % states))]
    (fill-residual c2 4)))

(deftest free-energy-spawn-gating-calibrates-against-baseline
  (let [prep (fn []
               (let [c (spawn-coord)
                     c1 (h/attach-partition c (corridor-partition)
                                            {:current-micro :a})]
                 (with-level1-model c1 seed-corridor-counts)))
        step (fn [fe]
               (assoc (step-data :a :a 0.0 {} []) :tree-free-energy fe))]
    (testing "constant healthy free energy does not satisfy sustained residual"
      (let [c (reduce (fn [x _] (h/step x (step 0.8))) (prep) (range 8))
            c1 (h/consolidate c)]
        (is (= 2 (count (:levels c1))))
        (is (some #{:no-sustained-residual}
                  (get-in c1 [:spawn :last-result :reasons])))))
    (testing "unexpected increase above free-energy baseline triggers evidence"
      (let [c (reduce (fn [x _] (h/step x (step 0.5))) (prep) (range 4))
            c (reduce (fn [x _] (h/step x (step 2.0))) c (range 4))
            c1 (h/consolidate c)]
        (is (= 3 (count (:levels c1))))
        (is (= :spawned (get-in c1 [:spawn :last-result :status])))))))

(deftest hierarchy-emergent-spawn-requires-all-criteria-and-hysteresis
  (testing "all criteria met spawns a uniform relational level with portals"
    (let [c (spawn-ready-coord)
          c1 (h/consolidate c)
          l2 (get-in c1 [:levels 2])]
      (is (= 3 (count (:levels c1))))
      (is (= :relational (:kind l2)))
      (is (= 2 (long (:level l2))))
      (is (= (get-in c1 [:levels 1 :outcome-schema])
             (:outcome-schema l2)))
      (is (sm/validate-model (:semimarkov l2)))
      (is (seq (:portals (:semimarkov l2)))
          "spawn transfers aggregated lower-level portal counts")
      (is (seq (:transition-counts (:semimarkov l2)))
          "spawn transfers aggregated lower-level transition counts")
      (is (= :spawned (get-in c1 [:spawn :last-result :status])))
      (is (= 2 (long (get-in c1 [:stats :spawns])))
          "explicit level-1 attach plus emergent level-2 spawn")
      (is (>= (long (get-in c1 [:stats :consolidations])) 1))
      (is (some #(and (= :level-spawned (:kind %)) (= 2 (:level %)))
                (:events c1)))
      (is (h/validate-coordinator c1))
      (is (= c1 (h/restore (h/snapshot c1))))))
  (testing "flat complete/bandit graph never spawns even with sustained drive"
    (let [c (spawn-ready-complete-coord)
          c1 (h/consolidate c)]
      (is (= 2 (count (:levels c1))))
      (is (= :rejected (get-in c1 [:spawn :last-result :status])))
      (is (some #{:flat :no-partition-gain}
                (get-in c1 [:spawn :last-result :reasons])))
      (is (= 1 (count (get-in c1 [:spawn :rejected]))))))
  (testing "no sustained residual blocks spawn"
    (let [c (spawn-coord)
          c1 (h/attach-partition c (corridor-partition)
                                 {:current-micro :a})
          c2 (with-level1-model c1 seed-corridor-counts)
          c3 (h/consolidate c2)]
      (is (= 2 (count (:levels c3))))
      (is (some #{:no-sustained-residual}
                (get-in c3 [:spawn :last-result :reasons])))))
  (testing "hysteresis cadences debounce unstable spawn candidate"
    (let [c (spawn-ready-coord {:partition-hysteresis
                                {:cadences 2 :min-overlap 0.5}})
          c1 (h/consolidate c)
          c2 (h/consolidate c1)]
      (is (= 2 (count (:levels c1))))
      (is (= :pending (get-in c1 [:spawn :last-result :status])))
      (is (= 1 (long (get-in c1 [:spawn :pending-count]))))
      (is (= 3 (count (:levels c2))))
      (is (= :spawned (get-in c2 [:spawn :last-result :status])))))
  (testing "max-levels/spawn-max-levels cap rejects extra levels"
    (doseq [overrides [{:max-levels 1 :spawn-max-levels 3}
                       {:max-levels 3 :spawn-max-levels 1}]]
      (let [c (spawn-ready-coord overrides)
            c1 (h/consolidate c)
            reasons (set (get-in c1 [:spawn :last-result :reasons]))]
        (is (= 2 (count (:levels c1))))
        (is (or (contains? reasons :max-levels)
                (contains? reasons :spawn-max-levels)))))))

(defn- fork-coord [overrides]
  (let [cfg (merge {:max-levels 3 :spawn-min-evidence 20
                    :consolidation-interval 1000
                    :min-basin-size 1 :min-clusters 2 :max-clusters 2
                    :min-timescale-separation 1.2 :min-dwell-ratio 0.3
                    :max-boundary-flux 0.7 :min-edge-count 1.0
                    :partition-hysteresis {:cadences 1 :min-overlap 0.5}
                    :level-horizon 2 :forget 1.0
                    :interrupt-quantile 1.0
                    :duration-prior {:shape 1.0 :rate 1.0}}
                   overrides)
        c (make-coord cfg 2)]
    (h/attach-partition c (fork-partition))))

(deftest hierarchy-timeout-interrupt-failure-damage-and-replan
  (let [c0 (fork-coord nil)
        ;; initialize basin A and deterministically select reach B first
        c1 (h/step c0 (step-data :a :a 0.0 {} []))
        opt-b (sm/reach-option-id [:basin :a] [:basin :b])
        opt-c (sm/reach-option-id [:basin :a] [:basin :c])]
    (is (= opt-b (get-in c1 [:levels 1 :current :option])))
    (let [step-dmg (assoc (step-data :a :a 0.0 {} []) :damage 1.0)
          c6 (reduce (fn [c _] (h/step c step-dmg))
                     c1 (range 5))
          l1 (get-in c6 [:levels 1])
          intr (first (filter #(= :option-interrupted (:kind %))
                              (:events c6)))
          model (:semimarkov l1)]
      (is (= 1 (long (get-in l1 [:stats :interrupts]))))
      (is (= 1 (long (get-in c6 [:stats :interrupts]))))
      (is (= :timeout (:cause intr)))
      (is (= opt-b (:option intr)))
      (is (= 5 (long (:duration intr))))
      (is (approx= 5.0 (:damage intr)))
      (is (pos? (double (get-in model [:failure-counts [[:basin :a] opt-b]] 0.0)))
          "intended option failure count recorded")
      (is (approx= 5.0 (get-in model [:damage-totals [[:basin :a] opt-b]]))
          "accumulated damage recorded")
      (is (pos? (double (get-in model [:transition-counts
                                       [[:basin :a] opt-b] [:basin :a]] 0.0)))
          "failed self-transition recorded")
      (is (pos? (long (get-in model [:durations [[:basin :a] opt-b]
                                     :observations] 0))))
      (is (= opt-c (get-in l1 [:current :option]))
          "replan explores the alternative reach option")
      (is (= [:basin :c] (get-in l1 [:current :target])))
      (is (= c6 (h/restore (h/snapshot c6))))
      (is (h/validate-coordinator c6)))))

(deftest hierarchy-cusum-shock-interrupt
  (let [c0 (fork-coord nil)
        c1 (h/step c0 (step-data :a :a 0.0 {} []))
        opt-b (sm/reach-option-id [:basin :a] [:basin :b])
        c2 (h/step c1 (assoc (step-data :a :a 0.0 {} []) :shock-residual 6.0))
        l1 (get-in c2 [:levels 1])
        model (:semimarkov l1)
        intr (first (filter #(= :option-interrupted (:kind %))
                            (:events c2)))]
    (is (= 1 (long (get-in c2 [:shock :shock-count]))))
    (is (= 2 (long (get-in c2 [:shock :last-shock-tick]))))
    (is (= 1 (count (get-in c2 [:shock :detector :alarms]))))
    (is (= :shock (:cause intr)))
    (is (= opt-b (:option intr)))
    (is (= 1 (long (get-in l1 [:stats :interrupts]))))
    (is (pos? (double (get-in model [:failure-counts [[:basin :a] opt-b]] 0.0))))
    (is (pos? (double (get-in model [:transition-counts
                                     [[:basin :a] opt-b] [:basin :a]] 0.0))))
    (is (= c2 (h/restore (h/snapshot c2))))
    (testing "explicit shock flag also trips detector and interrupts"
      (let [c3 (h/step c1 (assoc (step-data :a :a 0.0 {} []) :shock? true))]
        (is (= 1 (long (get-in c3 [:shock :shock-count]))))
        (is (some #(= :shock (:cause %)) (:events c3)))))))

(deftest hierarchy-hindsight-relabel-on-unexpected-exit
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        c0 (fork-coord nil)
        c1 (h/step c0 (step-data :a :a 0.0 {} []))
        opt-b (sm/reach-option-id A B)
        opt-c (sm/reach-option-id A C)]
    (is (= opt-b (get-in c1 [:levels 1 :current :option])))
    (let [c2 (h/step c1 (assoc (step-data :a :c 0.0 {:health 0.2} [])
                               :damage 2.0))
          l1 (get-in c2 [:levels 1])
          model (:semimarkov l1)
          term (first (filter #(= :option-terminated (:kind %))
                              (:events c2)))]
      (is (= C (get-in l1 [:current :basin])))
      (is (:failure? term))
      (is (:relabel? term))
      (is (= opt-c (:relabel-option term)))
      (is (approx= 2.0 (:damage term)))
      (is (= 1 (long (get-in l1 [:stats :relabels]))))
      (is (= 1 (long (get-in c2 [:stats :relabels]))))
      (is (pos? (double (get-in model [:transition-counts [A opt-b] C] 0.0)))
          "intended option records observed exit")
      (is (zero? (double (get-in model [:transition-counts [A opt-b] B] 0.0))))
      (is (= 1.0 (get-in model [:failure-counts [A opt-b]])))
      (is (approx= 2.0 (get-in model [:damage-totals [A opt-b]])))
      (is (pos? (double (get-in model [:transition-counts [A opt-c] C] 0.0)))
          "relabeled achieved-basin option updated separately")
      (is (pos? (double (get-in model [:outcome-counts [A opt-c] 2] 0.0)))
          "relabeled row carries shared outcome bin")
      (is (= 1 (long (get-in model [:durations [A opt-c] :observations]))))
      (is (nil? (get-in model [:failure-counts [A opt-c]]))
          "relabel row keeps intended failure semantics distinct")
      (is (= 1.0 (get-in model [:portals [A C] :a]))
          "portal exit-state recorded once for observed crossing")
      (is (= c2 (h/restore (h/snapshot c2))))))
  (testing "hindsight-weight 0 disables relabel while keeping failure stats"
    (let [A [:basin :a] B [:basin :b] C [:basin :c]
          c0 (fork-coord {:hindsight-weight 0.0})
          c1 (h/step c0 (step-data :a :a 0.0 {} []))
          opt-b (sm/reach-option-id A B)
          opt-c (sm/reach-option-id A C)
          c2 (h/step c1 (assoc (step-data :a :c 0.0 {} []) :damage 1.0))
          l1 (get-in c2 [:levels 1])
          model (:semimarkov l1)
          term (first (filter #(= :option-terminated (:kind %))
                              (:events c2)))]
      (is (= opt-b (get-in c1 [:levels 1 :current :option])))
      (is (not (:relabel? term)))
      (is (= 0 (long (get-in l1 [:stats :relabels]))))
      (is (= 1.0 (get-in model [:failure-counts [A opt-b]])))
      (is (zero? (double (get-in model [:transition-counts [A opt-c] C] 0.0))))
      (is (= C (get-in l1 [:current :basin]))))))

(deftest hierarchy-transfer-split-merge-preserves-unaffected-and-merges
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        old-part (singleton-partition
                  [:a :b :c] [A B C]
                  {A #{B} B #{A C} C #{B}})
        AB [:basin :a]
        new-part {:schema-version 1 :type :partition
                  :micro->basin {:a AB :b AB :c C}
                  :basin->micros {AB [:a :b] C [:c]}
                  :basins {AB {:id AB :members [:a :b]
                               :size 2 :confidence 1.0}
                           C {:id C :members [:c]
                              :size 1 :confidence 1.0}}
                  :adjacency {AB #{C} C #{AB}}
                  :portals {}
                  :metrics {:n-micro 3 :n-basins 2 :micro-diameter 2
                            :basin-diameter 1 :internal-dwell-ratio 0.8
                            :boundary-flux 0.2 :spectral-gap 0.2
                            :timescale-separation 2.0}
                  :status :partition
                  :canonical-order [:a :b :c]}
        cfg {:max-levels 3 :min-basin-size 1 :min-clusters 2 :max-clusters 2
             :min-timescale-separation 1.2 :min-dwell-ratio 0.3
             :max-boundary-flux 0.7 :min-edge-count 1.0 :forget 1.0
             :consolidation-interval 100 :partition-hysteresis
             {:cadences 1 :min-overlap 0.5}}
        c0 (make-coord cfg 2)
        c1 (h/attach-partition c0 old-part {:current-micro :a})
        stayA (sm/stay-option-id A)
        stayB (sm/stay-option-id B)
        stayC (sm/stay-option-id C)
        reachAB (sm/reach-option-id A B)
        c2 (update-in c1 [:levels 1 :semimarkov]
                      (fn [model]
                        (-> model
                            (observe-n A stayA A 0 1)
                            (observe-n A stayA B 2 6)
                            (observe-n A reachAB B 2 4)
                            (observe-n B stayB B 1 2)
                            (observe-n B stayB C 1 10)
                            (observe-n C stayC C 2 7)
                            (update-in [:failure-counts [A stayA]] (constantly 1.0))
                            (update-in [:damage-totals [A stayA]] (constantly 3.0))
                            (update-in [:portals [B C] :b] (constantly 4.0))
                            (update-in [:portals [C B] :c] (constantly 5.0)))))
        reg (:registry (get-in c2 [:consolidation :partitioner]))
        reg2 (reduce (fn [r id] (first (grounding/ensure-state r id)))
                     reg [AB C])
        part {:partition new-part :evidence-count 9 :registry reg2}
        c3 (cons/sync-level1-partition c2 part)
        l1 (get-in c3 [:levels 1])
        model (:semimarkov l1)
        stayAB (sm/stay-option-id AB)
        stayC2 (sm/stay-option-id C)]
    (is (= new-part (:basin-map l1)))
    (is (= 1 (long (get-in c3 [:stats :merges]))))
    (is (= 0 (long (get-in c3 [:stats :relabels]))))
    (testing "unaffected basin C row is preserved"
      (is (= 7.0 (get-in model [:transition-counts [C stayC] C])))
      (is (= 7.0 (get-in model [:outcome-counts [C stayC] 2]))))
    (testing "merged A/B rows transfer into merged basin AB"
      (is (= 13.0 (get-in model [:transition-counts [AB stayAB] AB])))
      (is (= 10.0 (get-in model [:transition-counts [AB stayAB] C])))
      (is (= 1.0 (get-in model [:failure-counts [AB stayAB]])))
      (is (approx= 3.0 (get-in model [:damage-totals [AB stayAB]])))
      (is (pos? (long (get-in model [:durations [AB stayAB] :observations])))))
    (testing "portals remap target basins and preserve exit counts"
      (is (= 5.0 (get-in model [:portals [C AB] :c])))
      (is (= 4.0 (get-in model [:portals [AB C] :b]))))
    (is (= c3 (h/restore (h/snapshot c3))))
    (is (h/validate-coordinator c3))
    (testing "transfer descriptor map routes all old basins"
      (let [tm (transfer/partition-transfer-map old-part new-part
                                                {:partition-hysteresis
                                                 {:min-overlap 0.5}})]
        (is (= [AB] (get tm A)))
        (is (= [AB] (get tm B)))
        (is (= [C] (get tm C)))))))


(deftest hierarchy-hindsight-weight-scales-relabel-update
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        c0 (fork-coord {:hindsight-weight 0.5})
        c1 (h/step c0 (step-data :a :a 0.0 {} []))
        opt-b (sm/reach-option-id A B)
        opt-c (sm/reach-option-id A C)
        c2 (h/step c1 (assoc (step-data :a :c 0.0 {} []) :damage 1.0))
        model (get-in c2 [:levels 1 :semimarkov])]
    (is (= opt-b (get-in c1 [:levels 1 :current :option])))
    (is (approx= 1.0 (get-in model [:failure-counts [A opt-b]])))
    (is (approx= 0.5 (get-in model [:transition-counts [A opt-c] C])))
    (is (approx= 0.5 (get-in model [:outcome-counts [A opt-c] 0])))
    (is (= 1 (long (get-in model [:durations [A opt-c] :observations]))))
    (is (contains? (get-in c2 [:levels 1 :basin-map :adjacency A]) C))
    (is (contains? (get-in c2 [:levels 1 :basin-map :adjacency C]) A))))


(deftest hierarchy-spawn-runs-only-on-slow-consolidation-cadence
  (let [c (spawn-coord {:consolidation-interval 4})
        c1 (h/attach-partition c (corridor-partition) {:current-micro :a})
        c2 (with-level1-model c1 seed-corridor-counts)
        step (assoc (step-data :a :a 0.0 {} []) :drive-residual 1.0)
        c3 (reduce (fn [x _] (h/step x step)) c2 (range 3))]
    (is (= 2 (count (:levels c3)))
        "no spawn before cadence due even with evidence")
    (let [c4 (h/step c3 step)]
      (is (= 3 (count (:levels c4)))
          "spawn fires on the slow consolidation cadence")
      (is (= :spawned (get-in c4 [:spawn :last-result :status])))
      (is (= 1 (long (get-in c4 [:stats :consolidations]))))
      (is (= 8 (long (get-in c4 [:consolidation :next-due-tick]))))
      (let [c5 (h/step c4 step)]
        (is (= 3 (count (:levels c5)))
            "no per-frame respawn after level cap/empty top evidence")))))


(deftest hierarchy-goal-id-registry-stable-across-partition-merge
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        old-part (singleton-partition
                  [:a :b :c] [A B C]
                  {A #{B} B #{A C} C #{B}})
        AB [:basin :a]
        new-part {:schema-version 1 :type :partition
                  :micro->basin {:a AB :b AB :c C}
                  :basin->micros {AB [:a :b] C [:c]}
                  :basins {AB {:id AB :members [:a :b]
                               :size 2 :confidence 1.0}
                           C {:id C :members [:c]
                              :size 1 :confidence 1.0}}
                  :adjacency {AB #{C} C #{AB}}
                  :portals {}
                  :metrics {:n-micro 3 :n-basins 2 :micro-diameter 2
                            :basin-diameter 1 :internal-dwell-ratio 0.8
                            :boundary-flux 0.2 :spectral-gap 0.2
                            :timescale-separation 2.0}
                  :status :partition
                  :canonical-order [:a :b :c]}
        cfg {:max-levels 3 :spawn-min-evidence 20
             :consolidation-interval 100 :min-basin-size 1
             :min-clusters 2 :max-clusters 2 :min-timescale-separation 1.2
             :min-dwell-ratio 0.3 :max-boundary-flux 0.7
             :min-edge-count 1.0 :forget 1.0
             :partition-hysteresis {:cadences 1 :min-overlap 0.5}}
        c0 (make-coord cfg 2)
        c1 (h/attach-partition c0 old-part)
        c2 (h/step c1 (assoc (step-data :a :a 0.0 {} [])
                             :drive-residual 0.0))
        opt-b (sm/reach-option-id A B)
        slot-before (get-in c2 [:goal-ids :id->slot opt-b])
        reg (:registry (get-in c2 [:consolidation :partitioner]))
        reg2 (reduce (fn [r id] (first (grounding/ensure-state r id)))
                     reg [AB C])
        c3 (cons/sync-level1-partition c2 {:partition new-part
                                           :evidence-count 5 :registry reg2})
        goal-ids (:goal-ids c3)
        new-opt (sm/reach-option-id AB C)
        [reg-after _bits] (goals/ensure-goal-sdr goal-ids new-opt)
        slot-new (get-in reg-after [:id->slot new-opt])]
    (is (some? slot-before))
    (is (seq (get-in c2 [:goal-sdrs 1])))
    (let [cur-oid (get-in c3 [:levels 1 :current :option])
          [_ bits] (goals/ensure-goal-sdr goal-ids cur-oid)]
      (is (some? cur-oid))
      (is (= bits (get-in c3 [:goal-sdrs 1]))
          "repartitioned level goal SDR matches its current valid option")
      (is (not= (get-in c2 [:goal-sdrs 1]) (get-in c3 [:goal-sdrs 1]))
          "retired option bits are not left broadcasting after repartition"))
    (is (= slot-before (get-in goal-ids [:archived opt-b]))
        "retired merged option keeps archived stable goal slot")
    (is (not (contains? (:id->slot goal-ids) opt-b)))
    (is (= 2 (long (:next-slot goal-ids)))
        "repartitioned level current option registers a slot after retired archive")
    (is (= 2 (long slot-new))
        "new option allocates a fresh slot, never reusing archived slot")
    (is (= 3 (long (:next-slot reg-after))))
    (is (= c3 (h/restore (h/snapshot c3))))
    (is (h/validate-coordinator c3))))


(deftest hierarchy-terminal-resets-episode-state-and-skips-cross-episode-transition
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        c0 (fork-coord nil)
        c1 (h/step c0 (step-data :a :a 0.0 {} []))
        opt-b (sm/reach-option-id A B)
        c2 (h/step c1 (step-data :a :b 1.0 {} []))
        l1-before (get-in c2 [:levels 1])
        model-before (:semimarkov l1-before)
        oid-before (get-in l1-before [:current :option])
        conf-before (:confidence l1-before)
        obs-before (long (:observations model-before 0))
        part-before (get-in c2 [:consolidation :partitioner])
        portal-before (get-in model-before [:portals [A B]])
        term (assoc (step-data :b :b 1.5 {:health 0.2} [:goal])
                    :terminal? true :damage 0.75)
        c3 (h/step c2 term)
        l1-term (get-in c3 [:levels 1])
        model-term (:semimarkov l1-term)
        fresh (step-data :b :c 0.0 {} [])
        c4 (h/step c3 fresh)
        l1-fresh (get-in c4 [:levels 1])
        model-fresh (:semimarkov l1-fresh)
        part-fresh (get-in c4 [:consolidation :partitioner])
        crossings-before (long (get-in c3 [:levels 1 :stats :boundary-crossings]))
        c5 (h/step c4 (step-data :c :a 0.0 {} []))]
    (is (= opt-b (get-in c1 [:levels 1 :current :option])))
    (is (pos? (double (get-in model-before
                              [:transition-counts [A opt-b] B] 0.0))))
    (testing "terminal frame learns final outcome/damage/sojourn then clears transient state"
      (is (= (levels/empty-current) (:current l1-term)))
      (is (nil? (get-in l1-term [:cache :efe])))
      (is (= (levels/empty-current)
             (get-in c3 [:levels 0 :current])))
      (is (nil? (get-in c3 [:active :option])))
      (is (= {} (get-in c3 [:top-down :V])))
      (is (= part-before (get-in c3 [:consolidation :partitioner]))
          "terminal frame logs no cross-episode transition")
      (is (= (inc obs-before) (long (:observations model-term 0)))
          "terminal tick observation is recorded")
      (is (pos? (double (get-in model-term
                                [:transition-counts [B oid-before] B] 0.0)))
          "active option terminal transition is recorded")
      (is (pos? (reduce + 0.0 (vals (get-in model-term
                                             [:outcome-counts [B oid-before]] {}))))
          "terminal outcome is recorded")
      (is (pos? (double (get-in model-term
                                [:durations [B oid-before] :observations] 0))))
      (is (pos? (double (get-in model-term [:failure-counts [B oid-before]] 0.0)))
          "terminal damage records failure against active option")
      (is (> (double (get-in model-term [:damage-totals [B oid-before]] 0.0))
             0.0))
      (is (= conf-before (:confidence l1-term))
          "confidence/visits are preserved across episode reset")
      (is (= :terminal-episode-end
             (get-in (peek (:events c3)) [:cause])))
      (is (= c3 (h/restore (h/snapshot c3)))))
    (testing "episode-start frame reinitializes from fresh state without stale edge"
      (is (= C (get-in l1-fresh [:current :basin])))
      (is (= :c (get-in l1-fresh [:current :micro])))
      (is (some? (get-in l1-fresh [:current :option]))
          "fresh option selected on episode-start frame")
      (is (= model-term model-fresh)
          "no phantom boundary update or portal on episode-start frame")
      (is (= part-before part-fresh)
          "no phantom partitioner transition on episode-start frame")
      (is (= crossings-before
             (long (get-in c4 [:levels 1 :stats :boundary-crossings]))))
      (is (= portal-before (get-in model-fresh [:portals [A B]])))
      (is (= :c (get-in c4 [:levels 0 :current :micro])))
      (is (= c4 (h/restore (h/snapshot c4)))))
    (testing "normal intra-episode boundary crossing still works"
      (is (= A (get-in c5 [:levels 1 :current :basin])))
      (is (= (inc crossings-before)
             (long (get-in c5 [:levels 1 :stats :boundary-crossings]))))
      (is (pos? (double (get-in c5 [:levels 1 :semimarkov :portals [C A] :c] 0.0))))
      (is (not= part-fresh (get-in c5 [:consolidation :partitioner]))))))


(defn- partition-from [basin->micros adjacency]
  (let [b2m (into {} (for [[b ms] basin->micros]
                       [b (canon/sort-canonical ms)]))
        m2b (into {} (for [[b ms] b2m m ms] [m b]))
        basins (into {} (for [[b ms] b2m]
                          [b {:id b :members ms :size (count ms)
                              :confidence 1.0}]))
        ids (canon/sort-canonical (keys b2m))
        micros (canon/sort-canonical (keys m2b))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency (into {} (for [b ids] [b (set (get adjacency b #{}))]))
     :portals {}
     :metrics {:n-micro (count micros) :n-basins (count ids)
               :micro-diameter (max 0 (dec (count micros)))
               :basin-diameter (max 0 (dec (count ids)))
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :modularity 0.5 :block-null-gain 4.0
               :complexity-penalty 1.0 :partition-score 3.0}
     :status :partition :canonical-order micros}))

(defn- sync-cfg []
  {:max-levels 3 :min-basin-size 1 :min-clusters 2 :max-clusters 2
   :min-timescale-separation 1.2 :min-dwell-ratio 0.3
   :max-boundary-flux 0.7 :min-edge-count 1.0 :forget 1.0
   :consolidation-interval 100
   :partition-hysteresis {:cadences 1 :min-overlap 0.5}})

(defn- stale-topdown [source option target v]
  {:source-level source :target-level (dec source) :option option
   :target-basin target :kind :reach :V v :portal {}
   :precision-raw 1.0 :precision-effective 1.0
   :attenuation {:total-drive 0.0 :floor-proximity 0.0 :urgency 0.0
                 :surprise 0.0 :gate 1.0}
   :updated-tick 3})

(deftest what-an-interrupted-option-gathered-counts-for-the-level-above-too
  (let [A [:basin :a] near [:basin :near] far [:basin :far]
        arrived (-> (h/attach-partition
                     (fork-coord nil)
                     (partition-from {near [A] far [[:basin :b] [:basin :c]]}
                                     {near #{far} far #{near}})
                     {:current-micro A})
                    (h/step (step-data :a :a 0.0 {} [])))
        ;; every step from there does some good and some harm
        ended (fn [& steps]
                (->> (reduce (fn [c facts]
                               (h/step c (merge (step-data :a :a 1.0 {:health 0.25} [])
                                                {:damage 0.5} facts)))
                             arrived steps)
                     :events
                     (filter #(#{:option-terminated :option-interrupted} (:kind %)))
                     (map (juxt :tick :level :cause :reward :damage
                                (comp :health :need-deltas)))))]
    (testing "a shock breaks off the options of both"
      (is (= [[4 1 :shock 3.0 1.5 0.75] [4 2 :shock 3.0 1.5 0.75]]
             (ended {} {} {:shock? true}))))
    (testing "only the lower one takes too long, and the upper one goes on"
      (is (= [[6 1 :timeout 5.0 2.5 1.25]
              [8 1 :boundary-crossing 2.0 1.0 0.5]
              [8 2 :boundary-crossing 7.0 3.5 1.75]]
             (ended {} {} {} {} {} {} {:next-state-id :b}))))))

(deftest hierarchy-level1-split-resyncs-level2-and-clears-caches
  (let [AB [:basin :ab] C [:basin :c] D [:basin :d]
        A [:basin :a] B [:basin :b]
        SA [:basin :super-a] SB [:basin :super-b]
        old-l1 (partition-from {AB [:a :b] C [:c] D [:d]}
                               {AB #{C} C #{AB D} D #{C}})
        new-l1 (partition-from {A [:a] B [:b] C [:c] D [:d]}
                               {A #{B C} B #{A} C #{A B D} D #{C}})
        l2-part (partition-from {SA [AB C] SB [D]}
                                {SA #{SB} SB #{SA}})
        c0 (make-coord (sync-cfg) 2)
        c1 (h/attach-partition c0 old-l1 {:current-micro :a})
        c2 (h/attach-partition c1 l2-part {:current-micro AB})
        reach (sm/reach-option-id SA SB)
        stay-sa (sm/stay-option-id SA)
        stay-sb (sm/stay-option-id SB)
        l2-model (-> (get-in c2 [:levels 2 :semimarkov])
                     (observe-n SA stay-sa SA 0 3)
                     (observe-n SA reach SB 1 2)
                     (observe-n SB stay-sb SB 2 4)
                     (assoc-in [:failure-counts [SA reach]] 1.0)
                     (assoc-in [:damage-totals [SA reach]] 2.0)
                     (assoc-in [:portals [SA SB]] {AB 2.0 C 1.0}))
        td2 (stale-topdown 2 reach SB {AB 1.0 D 0.5})
        td1 (stale-topdown 1 (sm/reach-option-id C AB) AB {:a 1.0})
        c2 (-> c2
               (assoc-in [:levels 2 :semimarkov]
                         (sm/validate-model l2-model))
               (assoc-in [:levels 2 :cache]
                         {:efe {:chosen 1} :topdown td2})
               (assoc-in [:levels 1 :cache]
                         {:efe {:chosen 0} :topdown td1})
               (assoc :top-down td2)
               (assoc :active {:top-level 2 :level 2 :basin SA
                               :option reach :target SB}))
        reg (:registry (get-in c2 [:consolidation :partitioner]))
        part {:partition new-l1 :evidence-count 11 :registry reg}
        c3 (cons/sync-level1-partition c2 part)
        c4 (cons/sync-level1-partition c3 part)
        l1 (get-in c3 [:levels 1])
        l2 (get-in c3 [:levels 2])
        bm2 (:basin-map l2)
        m2 (:semimarkov l2)
        l2-td-keys (set (keys (get-in l2 [:cache :topdown :V])))
        retire #{AB}]
    (is (= new-l1 (:basin-map l1)))
    (is (= 1 (long (get-in c3 [:stats :splits]))))
    (is (nil? (get-in l1 [:cache :efe])))
    (is (nil? (get-in l1 [:cache :topdown])))
    (is (nil? (get-in l2 [:cache :efe])))
    (is (nil? (get-in l2 [:cache :topdown])))
    (is (empty? (get-in c3 [:top-down :V])))
    (is (not (contains? l2-td-keys AB)))
    (is (= {A SA B SA C SA D SB} (:micro->basin bm2))
        "new split Level1 basins map into existing Level2 basin")
    (is (= [A B C] (get-in bm2 [:basin->micros SA])))
    (is (= [D] (get-in bm2 [:basin->micros SB])))
    (is (not (contains? (:basins bm2) AB)))
    (is (not (contains? (:options m2) (sm/reach-option-id AB C))))
    (is (= 3.0 (get-in m2 [:transition-counts [SA stay-sa] SA])))
    (is (= 2.0 (get-in m2 [:transition-counts [SA reach] SB])))
    (is (= 4.0 (get-in m2 [:transition-counts [SB stay-sb] SB])))
    (is (= 1.0 (get-in m2 [:failure-counts [SA reach]])))
    (is (approx= 2.0 (get-in m2 [:damage-totals [SA reach]])))
    (is (pos? (long (get-in m2 [:durations [SA reach] :observations]))))
    (let [portals (get-in m2 [:portals [SA SB]])]
      (is (not (contains? portals AB)))
      (is (= #{A B C} (set (keys portals))))
      (is (approx= 3.0 (reduce + 0.0 (vals portals)))))
    (is (contains? (:micro->basin bm2) (get-in l2 [:current :micro])))
    (is (= SA (get-in l2 [:current :basin])))
    (is (contains? (:options m2) (get-in l2 [:current :option])))
    (is (= (get-in l2 [:current :option]) (:option (:active c3))))
    (is (= 2 (long (:top-level (:active c3)))))
    (is (= 2 (:active-level (h/telemetry-summary c3))))
    (is (empty? (filter (fn [[k _]] (contains? retire k))
                        (:micro->basin bm2))))
    (is (h/validate-coordinator c3))
    (is (= c3 (h/restore (h/snapshot c3))))
    (is (= c3 c4) "repeated identical sync is idempotent")))

(deftest hierarchy-level1-merge-resyncs-level2-and-remaps-portals
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        AB [:basin :a]
        SA [:basin :super-a] SB [:basin :super-b]
        old-l1 (partition-from {A [:a] B [:b] C [:c]}
                               {A #{B} B #{A C} C #{B}})
        new-l1 (partition-from {AB [:a :b] C [:c]}
                               {AB #{C} C #{AB}})
        l2-part (partition-from {SA [A B] SB [C]}
                                {SA #{SB} SB #{SA}})
        c0 (make-coord (sync-cfg) 2)
        c1 (h/attach-partition c0 old-l1 {:current-micro :a})
        c2 (h/attach-partition c1 l2-part {:current-micro B})
        stay-sa (sm/stay-option-id SA)
        reach (sm/reach-option-id SA SB)
        stay-sb (sm/stay-option-id SB)
        l2-model (-> (get-in c2 [:levels 2 :semimarkov])
                     (observe-n SA stay-sa SA 0 5)
                     (observe-n SA reach SB 1 2)
                     (observe-n SB stay-sb SB 2 3)
                     (assoc-in [:portals [SA SB]] {A 2.0 B 1.0})
                     (assoc-in [:portals [SB SA]] {C 1.0}))
        td2 (stale-topdown 2 reach SB {A 1.0 B 1.0})
        c2 (-> c2
               (assoc-in [:levels 2 :semimarkov]
                         (sm/validate-model l2-model))
               (assoc-in [:levels 2 :cache]
                         {:efe {:chosen 1} :topdown td2})
               (assoc :top-down td2))
        reg (:registry (get-in c2 [:consolidation :partitioner]))
        part {:partition new-l1 :evidence-count 7 :registry reg}
        c3 (cons/sync-level1-partition c2 part)
        l2 (get-in c3 [:levels 2])
        bm2 (:basin-map l2)
        m2 (:semimarkov l2)]
    (is (= 1 (long (get-in c3 [:stats :merges]))))
    (is (nil? (get-in l2 [:cache :topdown])))
    (is (empty? (get-in c3 [:top-down :V])))
    (is (= {AB SA C SB} (:micro->basin bm2)))
    (is (= [AB] (get-in bm2 [:basin->micros SA])))
    (is (= [C] (get-in bm2 [:basin->micros SB])))
    (is (= 5.0 (get-in m2 [:transition-counts [SA stay-sa] SA])))
    (is (= 2.0 (get-in m2 [:transition-counts [SA reach] SB])))
    (is (= 3.0 (get-in m2 [:transition-counts [SB stay-sb] SB])))
    (is (= {AB 3.0} (get-in m2 [:portals [SA SB]])))
    (is (= {C 1.0} (get-in m2 [:portals [SB SA]])))
    (is (= AB (get-in l2 [:current :micro])))
    (is (= SA (get-in l2 [:current :basin])))
    (is (contains? (:options m2) (get-in l2 [:current :option])))
    (is (h/validate-coordinator c3))
    (is (= c3 (h/restore (h/snapshot c3))))))


(deftest hierarchy-spawns-from-disconnected-weak-components
  (let [micros [:a1 :a2 :a3 :a4 :b1 :b2 :b3 :b4]
        a1 [:basin :a1] a2 [:basin :a2] a3 [:basin :a3] a4 [:basin :a4]
        b1 [:basin :b1] b2 [:basin :b2] b3 [:basin :b3] b4 [:basin :b4]
        basins [a1 a2 a3 a4 b1 b2 b3 b4]
        adj {a1 #{a2} a2 #{a1 a3} a3 #{a2 a4} a4 #{a3}
             b1 #{b2} b2 #{b1 b3} b3 #{b2 b4} b4 #{b3}}
        part (singleton-partition micros basins adj)
        c0 (spawn-coord)
        c1 (h/attach-partition c0 part {:current-micro :a1})
        edges [[a1 a2] [a2 a3] [a3 a4] [b1 b2] [b2 b3] [b3 b4]]
        c2 (with-level1-model
            c1 (fn [m]
                 (reduce (fn [m2 [u v]]
                           (-> m2 (seed-stay-row u v 0 10)
                               (seed-stay-row v u 0 10)))
                         m edges)))
        c3 (reduce (fn [c _]
                     (h/step c (assoc (step-data :a1 :a1 0.0 {} [])
                                      :drive-residual 1.0)))
                   c2 (range 4))
        cand-res (cons/candidate-partition (get-in c3 [:levels 1])
                                           (:config c3))
        cand (:metrics (:partition cand-res))
        c4 (h/consolidate c3)]
    (is (= :partition (:status (:partition cand-res))))
    (is (pos? (double (:partition-score cand)))
        "block-model comparison supports separating the two components")
    (is (> (double (:modularity cand)) 0.3))
    (is (= 3 (count (:levels c4))) "disconnected components spawn level 2")
    (is (= :spawned (get-in c4 [:spawn :last-result :status])))
    (is (= 2 (get-in c4 [:levels 2 :basin-map :metrics :n-basins])))
    (is (pos? (double (get-in c4 [:levels 2 :basin-map :metrics
                                  :partition-score]))))
    (is (h/validate-coordinator c4))
    (is (= c4 (h/restore (h/snapshot c4))))))

(deftest hierarchy-level1-membership-shift-preserves-level2-model
  (let [A [:basin :a] B [:basin :b] C [:basin :c] D [:basin :d]
        SA [:basin :super-a] SB [:basin :super-b]
        old-l1 (partition-from {A [:a1 :a2] B [:b1 :b2]
                                C [:c1] D [:d1]}
                               {A #{B} B #{A} C #{D} D #{C}})
        new-l1 (partition-from {A [:a1 :b2] B [:b1 :a2]
                                C [:c1] D [:d1]}
                               {A #{B} B #{A} C #{D} D #{C}})
        l2-part (partition-from {SA [A B] SB [C D]}
                                {SA #{SB} SB #{SA}})
        c0 (make-coord (sync-cfg) 2)
        c1 (h/attach-partition c0 old-l1 {:current-micro :a1})
        c2 (h/attach-partition c1 l2-part {:current-micro A})
        stay-sa (sm/stay-option-id SA)
        reach (sm/reach-option-id SA SB)
        stay-sb (sm/stay-option-id SB)
        l2-model (-> (get-in c2 [:levels 2 :semimarkov])
                     (observe-n SA stay-sa SA 0 3)
                     (observe-n SA reach SB 1 2)
                     (observe-n SB stay-sb SB 2 4)
                     (assoc-in [:failure-counts [SA reach]] 1.5)
                     (assoc-in [:damage-totals [SA reach]] 2.25))
        c2 (assoc-in c2 [:levels 2 :semimarkov]
                     (sm/validate-model l2-model))
        reg (:registry (get-in c2 [:consolidation :partitioner]))
        c3 (cons/sync-level1-partition
            c2 {:partition new-l1 :evidence-count 9 :registry reg})
        l2 (get-in c3 [:levels 2])
        m2 (:semimarkov l2)]
    (is (= new-l1 (:basin-map (get-in c3 [:levels 1])))
        "Level1 micro assignment shifted between existing basin IDs")
    (is (= (:micro->basin (:basin-map l2))
           (get-in c2 [:levels 2 :basin-map :micro->basin]))
        "Level2 projection micro->basin stayed identical")
    (is (= 3.0 (get-in m2 [:transition-counts [SA stay-sa] SA])))
    (is (= 2.0 (get-in m2 [:transition-counts [SA reach] SB])))
    (is (= 4.0 (get-in m2 [:transition-counts [SB stay-sb] SB])))
    (is (= 1.5 (get-in m2 [:failure-counts [SA reach]])))
    (is (approx= 2.25 (get-in m2 [:damage-totals [SA reach]])))
    (is (h/validate-coordinator c3))))

;; What was inferred is about the basins there were. The same step may show the
;; hierarchy that its states belong together in another way.

(defn- registry-of [ids]
  (reduce (fn [r id] (first (grounding/ensure-state r id)))
          (grounding/make-state-registry {:max-active 8}) ids))

(defn- six-states []
  (registry-of [:a :b :c :d :e :f]))

(defn- six-state-model []
  (belief/make-action-model
   {:actions 2 :states 6 :outcomes 2 :prior 1.0 :forget 1.0}))

(defn- divided
  "A hierarchy with these partitions, the basins of each being the states of the
  next, and the agent in :a."
  [& partitions]
  (reduce (fn [[coord at] partition]
            [(h/attach-partition coord partition {:current-micro at})
             (get-in partition [:micro->basin at])])
          [(h/make-coordinator {:config (sync-cfg) :actions 2
                                :outcome-schema (outcome-schema)
                                :registry (six-states)})
           :a]
          partitions))

(defn- having-inferred
  "An inference with this hierarchy that came to `beliefs`, by level and ID."
  [coord registry beliefs]
  (let [inference (hinf/make-state
                   {:runtime-config {} :width 8 :hierarchy coord
                    :registry registry :action-model (six-state-model)})]
    (assoc-in inference [:learner :last-result :marginals]
              (mapv (fn [ids belief] (mapv #(get belief % 0.0) ids))
                    (:level-ids inference) beliefs))))

(defn- rounded [x]
  (/ (Math/round (* 1.0e6 (double x))) 1.0e6))

(defn- taken-for-belief
  "What the planners of the levels take for the belief when the agent goes from
  :a to :f, and level 1 turns out to be divided as `now` says. `beliefs` is what
  was inferred with the hierarchy as it was, by level and ID."
  [[coord] now beliefs & [grounding]]
  (try
    (let [after (hr/step-coordinator
                 (assoc-in coord [:consolidation :partitioner :partition] now)
                 {:prev-state-id :a :next-state-id :f
                  :drive-features (zero-df) :grounding grounding
                  :inference (having-inferred coord (six-states) beliefs)})]
      (vec (for [level (rest (:levels after))]
             (zipmap (planner/basin-ids level)
                     (map rounded (get-in level [:cache :efe :state-belief]))))))
    (catch Exception e [(ex-message e)])))

(def ^:private in-states {:a 0.1 :b 0.1 :c 0.1 :d 0.2 :e 0.3 :f 0.2})

(deftest belief-in-a-basin-goes-where-its-states-went
  (let [A [:basin :a] C [:basin :c] D [:basin :d] E [:basin :e]
        after (fn [old now beliefs]
                (first (taken-for-belief (divided (partition-from old {}))
                                         (partition-from now {}) beliefs)))]
    (testing "nothing changed"
      (is (= {A 0.6 D 0.4}
             (after {A [:a :b :c] D [:d :e :f]} {A [:a :b :c] D [:d :e :f]}
                    [in-states {A 0.6 D 0.4}]))))
    (testing "one was merged into another"
      (is (= {A 0.8 E 0.2}
             (after {A [:a :b] C [:c :d] E [:e :f]} {A [:a :b :c :d] E [:e :f]}
                    [in-states {A 0.5 C 0.3 E 0.2}]))))
    (testing "one was split: :c and :d hold 3 of the 8 parts that are in it"
      (is (= {A 0.6 C 0.15 E 0.25}
             (after {A [:a :b] C [:c :d :e :f]}
                    {A [:a :b] C [:c :d] E [:e :f]}
                    [in-states {A 0.6 C 0.4}]))))
    (testing "as many as before, but :c changed sides and gave its name to the other"
      (is (= {A 0.4 C 0.6}
             (after {A [:a :b :c] D [:d :e :f]} {A [:a :b] C [:c :d :e :f]}
                    [in-states {A 0.6 D 0.4}]))))
    (testing "the same names as before, but :e changed sides, with 3 of 5 parts"
      (is (= {A 0.2 C 0.8}
             (after {A [:a :b :e] C [:c :d :f]} {A [:a :b] C [:c :d :e :f]}
                    [in-states {A 0.5 C 0.5}]))))
    (testing "one was split, and nothing is believed of any state in it"
      (is (= {A 0.4 C 0.2 D 0.4}
             (after {A [:a :b] C [:c :d :f]} {A [:a :b] C [:c] D [:d :f]}
                    [{:a 0.5 :b 0.5} {A 0.4 C 0.6}]))))))

(deftest belief-at-higher-levels-follows-the-states-too
  (let [A [:basin :a] C [:basin :c] D [:basin :d] E [:basin :e]
        SA [:basin :super-a] SC [:basin :super-c] SE [:basin :super-e]]
    ;; :c joins :a and :b, which makes one basin of the two above them
    (is (= [{A 0.6 D 0.2 E 0.2} {SA 0.7 SE 0.3}]
           (taken-for-belief
            (divided (partition-from {A [:a :b] C [:c :d] E [:e :f]} {})
                     (partition-from {SA [A] SC [C] SE [E]} {}))
            (partition-from {A [:a :b :c] D [:d] E [:e :f]} {})
            [in-states {A 0.5 C 0.3 E 0.2} {SA 0.4 SC 0.3 SE 0.3}])))))

(deftest belief-in-states-that-have-gone
  (let [A [:basin :a] C [:basin :c] E [:basin :e] F [:basin :f]
        now (partition-from {A [:a :b] F [:d :f]} {})
        old (divided (partition-from {A [:a :b] C [:c] F [:d :f]} {}))
        [_ folded] (grounding/merge-states (six-state-model) (six-states) :d :c)]
    (is (= [{A 0.5 F 0.5}]
           (taken-for-belief old now [in-states {A 0.5 C 0.3 F 0.2}]
                             {:registry folded}))
        "one that was folded into another is where that one is")
    (is (= [{A 0.75 F 0.25}]
           (taken-for-belief old now [in-states {A 0.6 C 0.2 F 0.2}]))
        "of one without a place nothing is known, so the others are left")
    (is (= [{A 0.0 F 1.0}]
           (taken-for-belief old now [in-states {C 1.0}]))
        "and with none left the agent plans from where it is")))

(deftest the-next-inference-starts-from-what-was-believed
  (let [A [:basin :a] C [:basin :c] D [:basin :d]
        halves (partition-from {A [:a :b :c] D [:d :e :f]} {})
        starts-from (fn [registry [was] beliefs registry' [now]]
                      (let [inference (hmodel/sync-state
                                       (having-inferred was registry beliefs)
                                       {:hierarchy now :grounding {:registry registry'}
                                        :regions {:action-model (six-state-model)}})]
                        (mapv #(update-vals (hmodel/prev-q-map inference %) rounded)
                              (range (count (:level-ids inference))))))]
    (is (= [in-states {A 0.4 C 0.6}]
           (starts-from (six-states) (divided halves) [in-states {A 0.6 D 0.4}]
                        (six-states)
                        (divided (partition-from {A [:a :b] C [:c :d :e :f]} {}))))
        "the states are the same, and :c is on the other side")
    (is (= [in-states {A 0.5 D 0.5}]
           (starts-from (six-states) (divided) [in-states]
                        (six-states) (divided halves)))
        "a level that is new has no belief yet")
    (is (= [{:a 0.2 :b 0.2 :c 0.2 :d 0.2 :e 0.2 :f 0.0}]
           (starts-from (registry-of [:a :b :c :d :e]) (divided)
                        [{:a 0.2 :b 0.2 :c 0.2 :d 0.2 :e 0.2}]
                        (six-states) (divided)))
        "a place was found")
    (let [[_ folded] (grounding/merge-states (six-state-model) (six-states) :d :c)]
      (is (= [{:a 0.1 :b 0.1 2 0.0 :d 0.3 :e 0.3 :f 0.2}]
             (starts-from (six-states) (divided) [in-states] folded (divided)))
          "one was folded into another, and its slot is free"))))

;; A goal counts as much as it is better than the next best. An option that was
;; compared with nothing is not better than anything.

(defn- went
  "The hierarchy after the agent went from one state to another, or stayed."
  [coord from to]
  (h/step coord (step-data from to 0.0 {} [])))

(defn- put-at
  "The hierarchy when an episode begins with the agent in state `id`."
  [coord id]
  (-> (h/step coord (assoc (step-data :a :a 0.0 {} []) :terminal? true))
      (h/prepare-episode (step-data id id 0.0 {} []))))

(defn- redivided
  "The hierarchy after its level 1 turned out to be divided as `partition` says,
  the agent staying in state `id`."
  [coord partition id]
  (went (assoc-in coord [:consolidation :partitioner :partition] partition) id id))

(defn- inferred-in
  "What an inference with this hierarchy comes to when the agent is in state
  `id`: what the planner is told, what is attended to, how much is learned."
  [coord id]
  (let [out (hinf/step (hinf/make-state
                        {:runtime-config {} :width 8 :hierarchy coord
                         :registry (six-states) :action-model (six-state-model)})
                       {:hierarchy coord :grounding {:registry (six-states)}
                        :regions {:action-model (six-state-model)}
                        :env-observation {:state-id id} :features [1 3]
                        :sensory-observation {:block-order [:eye]}
                        :descriptor {:blocks {:eye {:id :eye :offset 0 :width 8}}}
                        :drive-features (zero-df)})]
    (assoc (dissoc out :state) :gain (hinf/gain-factor (:state out)))))

(defn- without-a-goal [coord id]
  (with-redefs [hcontrol/active-option (constantly nil)] (inferred-in coord id)))

(defn- goal
  "The level that gives the goal, the states that it is made of, and what it
  counts, when the agent is in state `id`."
  [coord id]
  (let [{:keys [active-option state-prior state-prior-precision]}
        (:decision (inferred-in coord id))]
    [(:level active-option)
     (into #{} (map #(nth [:a :b :c :d :e :f] %)) (keys state-prior))
     state-prior-precision]))

(defn- certainty [coord level]
  (- 1.0 (double (get-in coord [:levels level :confidence :planning-uncertainty]))))

(deftest only-the-best-of-several-options-is-a-goal
  (let [A [:basin :a] D [:basin :d] SA [:basin :super-a]
        halves {A [:a :b :c] D [:d :e :f]}
        apart (partition-from halves {})
        joined (partition-from halves {A #{D} D #{A}})]
    (testing "the only one there is"
      (let [coord (went (first (divided apart)) :a :f)]
        (is (= [:stay D] ((juxt :kind :target) (get-in coord [:levels 1 :current]))))
        (is (zero? (certainty coord 1)))
        (is (= [nil #{} 0.0] (goal coord :f)))
        (is (= (without-a-goal coord :f) (inferred-in coord :f))
            "all goes on as if there were none")))
    (testing "the better of two"
      (let [coord (went (first (divided joined)) :a :f)]
        (is (< 0.0 (certainty coord 1) 1.0))
        (is (= [1 #{:a :b :c} (certainty coord 1)] (goal coord :f)))))
    (testing "the only one at the top, and the better of two below it"
      (let [coord (put-at (first (divided joined (partition-from {SA [A D]} {}))) :f)]
        (is (= [:stay SA] ((juxt :kind :target) (get-in coord [:levels 2 :current]))))
        (is (= [1 #{:a :b :c} (certainty coord 1)] (goal coord :f)))))))

(deftest a-level-that-was-divided-anew-has-chosen-nothing-yet
  (let [A [:basin :a] C [:basin :c] D [:basin :d] E [:basin :e]
        SA [:basin :super-a] SD [:basin :super-d]
        ways {A #{D} D #{A}}
        concern #(select-keys (hr/agenda-concern {:drive-features (zero-df)
                                                  :runtime {:hierarchy %}})
                              [:option :drive :margin])]
    (testing "the basin with the option in it is no more"
      (let [before (went (first (divided (partition-from {A [:a :b :c] D [:d :e :f]} ways)))
                         :a :f)
            after (redivided before
                             (partition-from {A [:a :b :c] D [:d] E [:e :f]}
                                             {A #{D} D #{A E} E #{D}})
                             :f)]
        (is (= [:reach A] ((juxt :kind :target) (get-in before [:levels 1 :current]))))
        (is (= [:stay E] ((juxt :kind :target) (get-in after [:levels 1 :current]))))
        (is (zero? (certainty after 1)))
        (is (= (without-a-goal after :f) (inferred-in after :f)))
        (is (= {:option (sm/stay-option-id E) :drive 0.0 :margin 0.0} (concern after))
            "nor is it a concern")
        (is (= 1 (get-in after [:levels 1 :confidence :visits])))))
    (testing "the level above goes on with what it has chosen"
      (let [before (put-at (first (divided (partition-from {A [:a] C [:b :c] D [:d :e :f]}
                                                           {A #{C} C #{A D} D #{C}})
                                           (partition-from {SA [A C] SD [D]}
                                                           {SA #{SD} SD #{SA}})))
                           :f)
            after (redivided before (partition-from {A [:a :b :c] D [:d :e :f]} ways) :f)]
        (is (= [2 #{:a :b :c} (certainty before 2)] (goal before :f)))
        (is (= (goal before :f) (goal after :f)))
        (is (= (concern before) (concern after)))))))

(defn- endings
  "How the options that were begun in one of `basins` ended, and what was counted
  of them."
  [coord basins]
  (for [event (:events coord)
        :when (and (#{:option-terminated :option-interrupted} (:kind event))
                   (contains? basins (:from-basin event)))]
    ((juxt :level :kind :option :duration :reward) event)))

(deftest a-visit-goes-on-when-its-level-is-divided-anew
  (let [A [:basin :a] C [:basin :c] D [:basin :d] E [:basin :e]
        SA [:basin :super-a] SD [:basin :super-d]
        ways {A #{C} C #{A D} D #{C}}
        stay (fn [coord ticks]
               (nth (iterate #(h/step % (step-data :f :f 1.0 {} [])) coord) ticks))
        leave (fn [coord] (h/step coord (step-data :f :c 1.0 {} [])))
        anew (fn [coord basins ways]
               (assoc-in coord [:consolidation :partitioner :partition]
                         (partition-from basins ways)))
        arrived (put-at (first (divided (partition-from {A [:a :b] C [:c] D [:d :e :f]} ways)
                                        (partition-from {SA [A C] SD [D]}
                                                        {SA #{SD} SD #{SA}})))
                        :f)
        above [2 :option-terminated (sm/reach-option-id SD SA) 6 6.0]]
    (is (= [[1 :option-terminated (sm/reach-option-id D C) 6 6.0] above]
           (endings (leave (stay arrived 5)) #{D SD})
           (endings (-> (stay arrived 3) (anew {A [:a] C [:b :c] D [:d :e :f]} ways)
                        (stay 2) leave)
                    #{D SD}))
        "nothing changes where the agent is or wants to go")
    (is (= [[1 :option-terminated (sm/stay-option-id E) 6 6.0] above]
           (endings (-> (stay arrived 3)
                        (anew {A [:a :b] C [:c] D [:d] E [:e :f]}
                              {A #{C} C #{A D E} D #{C E} E #{C D}})
                        (stay 2) leave)
                    #{D E SD}))
        "where it is has another name now, and its option was of the old one")))

(deftest a-visit-that-goes-on-is-remembered-from-where-it-began
  (let [A [:basin :a] C [:basin :c] D [:basin :d] E [:basin :e]
        SA [:basin :super-a] SD [:basin :super-d]
        ways {A #{C} C #{A D} D #{C}}
        kept (fn [basins ways]
               (let [store (episodic/memory-episodic-store)
                     goes (fn [coord [from to look]]
                            (h/step coord (assoc (step-data from to 1.0 {} [])
                                                 :episodic-store store :active-columns [look])))
                     arrived (put-at (first (divided (partition-from {A [:a :b] C [:c] D [:d :e :f]}
                                                                     {A #{C} C #{A D} D #{C}})
                                                     (partition-from {SA [A C] SD [D]}
                                                                     {SA #{SD} SD #{SA}})))
                                     :d)
                     begun (reduce goes arrived [[:d :e 1] [:e :f 2]])]
                 (reduce goes (assoc-in begun [:consolidation :partitioner :partition]
                                        (partition-from basins ways))
                         [[:f :f 3] [:f :c 4]])
                 (for [{:keys [level start-tick state-id cue-sdr end-tick duration payload]}
                       (sort-by :level (store/query-episodes store {}))]
                   [level start-tick state-id cue-sdr end-tick (:to-micro payload) duration])))]
    (is (= [[1 2 :d [1] 5 :c 4.0] [2 2 :d [1] 5 :c 4.0]]
           (kept {A [:a :b] C [:c] D [:d :e :f]} ways)
           (kept {A [:a] C [:b :c] D [:d :e :f]} ways)
           (kept {A [:a :b] C [:c] D [:d] E [:e :f]}
                 {A #{C} C #{A D E} D #{C E} E #{C D}})))))

(deftest a-visit-has-begun-when-a-level-is-made-in-the-middle-of-it
  ;; four ticks in :a, and then :b from the fifth on
  (let [goes (fn [coord from to]
               (h/step coord (assoc (step-data from to 0.0 {} []) :drive-residual 1.0)))
        coord (-> (spawn-ready-coord) (goes :a :b) (goes :b :b) (goes :b :b))
        begun #(mapv (comp :sojourn-start-tick :current) (rest (:levels %)))
        first-step #(mapv (comp :start-tick :began :current) (rest (:levels %)))
        attached (h/attach-partition
                  coord (partition-from {[:basin :l] [[:basin :a] [:basin :b]]
                                         [:basin :r] [[:basin :c] [:basin :d]]} {})
                  {:current-micro [:basin :b]})]
    (is (= [[5 5] [6 6]] ((juxt begun first-step) (h/consolidate coord)))
        "the agent is in the new basin at least since it came to the one below")
    (is (= [[5 7] [6 nil]] ((juxt begun first-step) attached))
        "what is attached knows only that the agent is there now")))

(deftest hierarchy-level1-split-with-empty-old-model-portals-remaps-once
  (let [A [:basin :a] B [:basin :b] A2 [:basin :a2]
        SA [:basin :super-a] SB [:basin :super-b]
        old-l1 (partition-from {A [:a1 :a2] B [:b1]}
                               {A #{B} B #{A}})
        new-l1 (partition-from {A [:a1] A2 [:a2] B [:b1]}
                               {A #{A2 B} A2 #{A} B #{A}})
        l2-part (partition-from {SA [A] SB [B]}
                                {SA #{SB} SB #{SA}})
        c0 (make-coord (sync-cfg) 2)
        c1 (h/attach-partition c0 old-l1 {:current-micro :a1})
        c2 (h/attach-partition c1 l2-part {:current-micro A})
        c2 (-> c2
               (assoc-in [:levels 2 :basin-map :portals]
                         {[SA SB] {A 2.0}})
               (assoc-in [:levels 2 :semimarkov :portals] {}))
        reg (:registry (get-in c2 [:consolidation :partitioner]))
        c3 (cons/sync-level1-partition
            c2 {:partition new-l1 :evidence-count 5 :registry reg})
        portals (get-in c3 [:levels 2 :semimarkov :portals [SA SB]])]
    (is (= {A 1.0 A2 1.0} portals)
        "projected portals from old partition are remapped with lower-transfer once, not twice")
    (is (h/validate-coordinator c3))))


(deftest hierarchy-level1-init-chains-to-higher-levels
  (let [A [:basin :a] B [:basin :b] C [:basin :c] D [:basin :d]
        SA [:basin :super-a] SB [:basin :super-b]
        l1-part (singleton-partition [:a :b :c :d] [A B C D]
                                     {A #{B} B #{A C} C #{B D} D #{C}})
        l2-part (partition-from {SA [A B] SB [C D]}
                                {SA #{SB} SB #{SA}})
        c0 (make-coord (sync-cfg) 2)
        c1 (h/attach-partition c0 l1-part {:current-micro nil})
        c2 (h/attach-partition c1 l2-part {:current-micro nil})
        c3 (h/step c2 (step-data :a :a 0.0 {} []))
        l1 (get-in c3 [:levels 1])
        l2 (get-in c3 [:levels 2])]
    (is (nil? (get-in c2 [:levels 1 :current :basin])))
    (is (nil? (get-in c2 [:levels 2 :current :basin])))
    (is (= A (get-in l1 [:current :basin])))
    (is (= :a (get-in l1 [:current :micro])))
    (is (some? (get-in l1 [:current :option])))
    (is (= SA (get-in l2 [:current :basin])))
    (is (= A (get-in l2 [:current :micro])))
    (is (some? (get-in l2 [:current :option])))
    (is (= 2 (long (get-in c3 [:active :top-level]))))
    (is (seq (get-in c3 [:goal-sdrs 1])))
    (is (seq (get-in c3 [:goal-sdrs 2])))
    (is (some? (get-in l1 [:cache :top-down :V]))
        "Level2 top-down prior is applied when Level1 initializes from nil")
    (is (h/validate-coordinator c3))
    (is (= c3 (h/restore (h/snapshot c3))))))

(defn- scale-model-counts [coord factor]
  (update-in coord [:levels 1 :semimarkov :transition-counts]
             (fn [m]
               (into {}
                     (for [[k row] m]
                       [k (into {}
                                (for [[t v] row]
                                  [t (* (double factor) (double v))]))])))))

(deftest hierarchy-spawn-leaves-duration-and-outcome-priors-uninformative
  (let [c0 (scale-model-counts
            (spawn-ready-coord {:duration-prior {:shape 1.0 :rate 1.0}})
            10.0)
        c1 (h/consolidate c0)
        l2 (get-in c1 [:levels 2])
        m (:semimarkov l2)
        pm (option-planning/planning-model l2)
        basin (get-in l2 [:current :basin])
        oids (sm/available-options m basin)
        opt (get-in m [:options (first oids)])
        reach (first (filter #(= :reach (:kind (get-in m [:options %])))
                             oids))]
    (is (= :spawned (get-in c1 [:spawn :last-result :status])))
    (is (some? reach) "spawned level exposes a reach option")
    (is (empty? (:durations m))
        "lower-level transition totals do not collapse spawned duration nodes")
    (let [node (sm/duration-node m basin reach)
          upper (sm/duration-upper-bound node 2.0)
          tmp (assoc-in c1 [:levels 2 :current]
                        (assoc (get-in l2 [:current])
                               :basin basin :option reach
                               :kind :reach
                               :target (get-in m [:options reach :target])
                               :sojourn-start-tick 0))]
      (is (= 0 (long (:observations node))))
      (is (= {:shape 1.0 :rate 1.0}
             {:shape (double (:prior-shape node))
              :rate (double (:prior-rate node))}))
      (is (>= (long upper) 5)
          "unseeded prior keeps the timeout upper bound realistic")
      (is (nil? (interrupts/timeout-info tmp 2 3))
          "spawned reach option does not timeout at elapsed tick 3"))
    (is (seq (:outcome-counts m)))
    (is (every? #(every? (fn [[o c]] (and (= 0 (long o)) (pos? (double c)))) %)
                (vals (:outcome-counts m)))
        "spawned evidence preserves observed outcomes without fake uniform mass")
    (let [row (some #(when (= reach (:option %)) %)
                    (get-in pm [:rows-by-state (get (:basin-index pm) basin)]))
          actual-novelty (efe-math/dirichlet-novelty-from-counts
                          [1.0 0.0 0.0] 1.0)]
      (is (= {0 1.0} (:outcome-counts row)))
      (is (approx= actual-novelty (double (:parameter-novelty row)))
          "spawned option novelty follows real outcome evidence"))))

(deftest hierarchy-terminal-close-maps-level2-and-bubbles-sojourn
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        SA [:basin :sa] SB [:basin :sb]
        l1-part (partition-from {A [:a] B [:b] C [:c]}
                                {A #{B C} B #{A C} C #{A B}})
        l2-part (partition-from {SA [A B] SB [C]}
                                {SA #{SB} SB #{SA}})
        c0 (make-coord (sync-cfg) 2)
        c1 (h/attach-partition c0 l1-part {:current-micro :a})
        c2 (h/attach-partition c1 l2-part {:current-micro A})
        c3 (h/step c2 (step-data :a :a 0.0 {} []))
        reach (sm/reach-option-id SA SB)
        c4 (-> c3
               (assoc-in [:levels 2 :current :option] reach)
               (assoc-in [:levels 2 :current :target] SB)
               (assoc-in [:levels 2 :current :kind] :reach)
               (assoc-in [:levels 1 :current :accum :reward] 2.5)
               (assoc-in [:levels 1 :current :accum :need-deltas]
                         {:health 0.2})
               (assoc-in [:levels 1 :current :accum :events] [:prior]))
        c5 (h/step c4 (assoc (step-data :a :c 0.5 {:health 0.1} [:finish])
                             :terminal? true :damage 0.0))
        l2-model (get-in c5 [:levels 2 :semimarkov])
        ev2 (some #(when (and (= :option-terminated (:kind %))
                              (= 2 (long (:level %))))
                     %)
                   (:events c5))]
    (is (= SB (:to-basin ev2))
        "terminal close threads the mapped Level1 next basin into Level2")
    (is (approx= 3.0 (double (:reward ev2)))
        "Level2 terminal event includes bubbled Level1 sojourn reward")
    (is (approx= 0.3 (double (get-in ev2 [:need-deltas :health])))
        "Level2 terminal event includes bubbled Level1 need deltas")
    (is (pos? (double (get-in l2-model [:transition-counts [SA reach] SB] 0.0)))
        "Level2 reach records the mapped target basin transition")
    (is (zero? (double (get-in l2-model [:failure-counts [SA reach]] 0.0)))
        "terminal reach into the target Level2 basin is not scored as failure")
    (is (h/validate-coordinator c5))
    (is (= c5 (h/restore (h/snapshot c5))))))

(deftest hierarchy-resync-archives-level2-goals-and-clears-stale-sdrs
  (let [A [:basin :a] B [:basin :b] C [:basin :c]
        AB [:basin :merged]
        SA [:basin :sa] SB [:basin :sb] SC [:basin :sc]
        old-l1 (partition-from {A [:a] B [:b] C [:c]}
                               {A #{B C} B #{A C} C #{A B}})
        new-l1 (partition-from {AB [:a :b] C [:c]}
                               {AB #{C} C #{AB}})
        old-l2 (partition-from {SA [A] SB [B] SC [C]}
                               {SA #{SB SC} SB #{SA SC} SC #{SA SB}})
        c0 (make-coord (sync-cfg) 2)
        c1 (h/attach-partition c0 old-l1 {:current-micro :a})
        c2 (h/attach-partition c1 old-l2 {:current-micro A})
        old-opt (sm/reach-option-id SA SB)
        [gids bits] (goals/ensure-goal-sdr (:goal-ids c2) old-opt)
        c3 (-> c2
               (assoc :goal-ids gids)
               (assoc-in [:goal-sdrs 2] bits)
               (assoc-in [:levels 2 :current :option] old-opt)
               (assoc-in [:levels 2 :current :target] SB)
               (assoc-in [:levels 2 :current :kind] :reach))
        reg (:registry (get-in c3 [:consolidation :partitioner]))
        c4 (cons/sync-level1-partition c3 {:partition new-l1
                                           :evidence-count 5
                                           :registry reg})
        new-opt (get-in c4 [:levels 2 :current :option])
        [_ new-bits] (goals/ensure-goal-sdr (:goal-ids c4) new-opt)
        c5 (hsync/sync-level-goal-sdr c3 2 {:current {:option nil}})]
    (is (some? new-opt))
    (is (not= old-opt new-opt))
    (is (contains? (get-in c4 [:goal-ids :archived]) old-opt)
        "retired Level2 option goal is archived on resync")
    (is (not (contains? (get-in c4 [:goal-ids :id->slot]) old-opt)))
    (is (= new-bits (get-in c4 [:goal-sdrs 2]))
        "Level2 goal SDR tracks the surviving current option")
    (is (not (contains? (:goal-sdrs c5) 2))
        "sync-level-goal-sdr clears stale SDR when no option is current")
    (is (h/validate-coordinator c4))
    (is (= c4 (h/restore (h/snapshot c4))))))
