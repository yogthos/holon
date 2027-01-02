(ns holon.telemetry-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arb]
            [holon.agent.env :as env]
            [holon.agent.features :as features]
            [holon.agent.loop :as loop]
            [holon.agent.q :as q]
            [holon.agent.state :as state]
            [holon.columns.checkpoint]
            [holon.columns.connections :as conn]
            [holon.columns.sensory-regions :as regions]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.lattice.model :as lat]
            [holon.memory.gla :as gla]
            [holon.region.state :as rst]
            [holon.rng :as rng]
            [holon.sdr :as sdr]
            [holon.telemetry :as tel]
            [holon.telemetry.report :as report]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- patterns []
  (mapv #(sdr/sdr %) [[0 1 2 3] [4 5 6 7] [8 9 10 11]
                      [0 2 4 6] [1 3 5 7] [8 10 1 5]]))

(defn- trained-tm []
  (let [params {:column-count 16 :cells-per-column 4 :min-threshold 2
                :activation-threshold 2 :reduced-basal-threshold 2
                :sample-size 4 :initial-permanence 0.4
                :connected-permanence 0.45
                :permanence-increment 0.1 :permanence-decrement 0.02
                :seed 7 :apical-input-size 0}
        pats (mapv #(sdr/sdr %) [[0 1 2 3] [4 5 6 7] [8 9 10 11]
                                 [12 13 14 15] [0 2 4 6] [1 3 5 7]])]
    (reduce (fn [m _]
              (reduce (fn [m p] (tm/compute m p nil nil true)) m pats))
            (tm/sequence-memory params) (range 6))))

(defn- reward-env []
  (let [i (atom 0)]
    (reify env/Env
      (reset-env [_] {:items {:a {:code (long-array [1 3]) :salience 1.0 :novelty 1.0}}
                      :features (long-array [1 3])
                      :need-values {}})
      (step-env [_ _]
        (let [k (long @i)]
          (swap! i inc)
          {:observation {:items {:a {:code (long-array [1 3]) :salience 1.0
                                     :novelty 1.0}}
                         :features (long-array [1 3])
                         :need-values {}}
           :reward (if (even? k) 1.0 -0.5)
           :done? false})))))

(defn- small-agent []
  (loop/make-agent
   (reward-env)
   {:groups [{:id :turn :actions 2} {:id :fire :actions 2}]
    :n-inputs 8 :seed 5
    :needs [] :attention {:budget 2 :fund 4.0 :sti 0.2}
    :policy {:eta 0.05 :lambda 0.8 :gamma 0.95 :tau 1.0 :epsilon 0.2}
    :critic {:alpha 0.1 :gamma 0.95 :lambda 0.8}
    :credit {:scale-rate 0.05 :scale-floor 1.0}}))

(deftest summary-histogram-entropy-and-bytes
  (let [s (tel/summary-stats [1 2 3 4 nil Double/NaN 5])]
    (is (= 5 (:n s)))
    (is (approx? 1.0 (:min s) 1e-12))
    (is (approx? 5.0 (:max s) 1e-12))
    (is (approx? 3.0 (:mean s) 1e-12))
    (is (approx? 3.0 (:p50 s) 1e-12)))
  (is (= 0 (:n (tel/summary-stats []))))
  (let [h (tel/histogram [0.0 0.25 0.5 0.75 1.0 -1.0 2.0] 4)]
    (is (= [2 1 1 3] (:counts h)))
    (is (= 4 (:bins h))))
  (is (approx? 0.0 (tel/binary-entropy 0.0) 1e-12))
  (is (approx? (Math/log 2.0) (tel/binary-entropy 0.5) 1e-12))
  (is (approx? 0.0 (tel/distribution-entropy []) 1e-12))
  (is (approx? (Math/log 2.0) (tel/distribution-entropy [1 1]) 1e-12))
  (is (= 32 (tel/array-bytes (double-array 4))))
  (is (= 24 (tel/array-bytes {:x (long-array 3)} 3))))

(deftest summary-stats-quantiles-nearest-rank
  (testing "n=1"
    (let [s (tel/summary-stats [5])]
      (is (approx? 5.0 (:p50 s) 1e-12))
      (is (approx? 5.0 (:p90 s) 1e-12))
      (is (approx? 5.0 (:p99 s) 1e-12))))
  (testing "n=2 keeps p99 at max and orders p50/p99"
    (let [s (tel/summary-stats [0.438 0.848])]
      (is (approx? 0.438 (:p50 s) 1e-12))
      (is (approx? 0.848 (:p90 s) 1e-12))
      (is (approx? 0.848 (:p99 s) 1e-12))
      (is (<= (:p50 s) (:p99 s)))))
  (testing "n=3 [1 2 3]"
    (let [s (tel/summary-stats [1 2 3])]
      (is (approx? 2.0 (:p50 s) 1e-12))
      (is (approx? 3.0 (:p90 s) 1e-12))
      (is (approx? 3.0 (:p99 s) 1e-12))
      (is (= 3.0 (:max s)))))
  (testing "n=5 [1..5]"
    (let [s (tel/summary-stats [1 2 3 4 5])]
      (is (approx? 3.0 (:p50 s) 1e-12))
      (is (approx? 5.0 (:p90 s) 1e-12))
      (is (approx? 5.0 (:p99 s) 1e-12))))
  (testing "n=100"
    (let [s (tel/summary-stats (range 1 101))]
      (is (approx? 50.0 (:p50 s) 1e-12))
      (is (approx? 90.0 (:p90 s) 1e-12))
      (is (approx? 99.0 (:p99 s) 1e-12))
      (is (>= (:p99 s) (:p50 s)))
      (is (<= (:p99 s) (:max s))))))

(deftest temporal-snapshot-and-aggregate
  (let [tm (trained-tm)
        enc0 (let [e (holon.columns.checkpoint/encode-tm tm)]
               [(:meta e) (vec (:data e))])
        snap (tel/temporal-memory-snapshot tm)
        enc1 (let [e (holon.columns.checkpoint/encode-tm tm)]
               [(:meta e) (vec (:data e))])]
    (testing "schema, structure and read-only identity"
      (is (= tel/schema-version (:schema-version snap)))
      (is (= :temporal-memory (:kind snap)))
      (is (= 16 (get-in snap [:config :columns])))
      (is (= 4 (get-in snap [:config :cells-per-column])))
      (is (= 64 (get-in snap [:config :cells])))
      (is (= enc0 enc1) "snapshot must not mutate TM state")
      (is (= snap (tel/temporal-memory-snapshot tm)) "deterministic repeat"))
    (testing "connection utilization and activity values are populated"
      (is (pos? (get-in snap [:connections :basal :capacities :live-synapses])))
      (is (pos? (get-in snap [:connections :basal :capacities :live-segments])))
      (is (pos? (get-in snap [:activity :active-cells])))
      (is (>= (get-in snap [:activity :burst-rate]) 0.0))
      (is (<= (get-in snap [:activity :burst-rate]) 1.0))
      (is (>= (get-in snap [:connections :basal :synapses :connected-fraction]) 0.0))
      (is (> (:state-bytes snap) 0)))
    (testing "step telemetry + aggregate"
      (let [p (first (patterns))
            m (tm/compute tm p nil nil false)
            rec (tel/temporal-step-telemetry m 1)
            agg (tel/temporal-aggregate [rec rec])]
        (is (= :temporal-memory-step (:kind rec)))
        (is (= 1 (:step rec)))
        (is (= 2 (:steps agg)))
        (is (approx? (get-in rec [:activity :burst-rate])
                     (get-in agg [:burst-rate :mean]) 1e-12))))))

(deftest spatial-snapshot-and-step-aggregate
  (let [p (sp/make-sp {:column-dimensions [16] :input-size 32
                       :activation-level 0.25
                       :random-seed 3
                       :proximal {:max-synapse-count 8 :stimulus-threshold 1
                                  :perm-connected 0.2 :perm-init 0.5}
                       :duty-cycle-period 10})
        inputs [(sdr/sdr [0 1 2 3 4]) (sdr/sdr [5 6 7 8 9])
                (sdr/sdr [10 11 12 13 14])]
        [p1 recs]
        (reduce (fn [[p acc] x]
                  (let [[p' info] (sp/step! p x true)]
                    [p' (conj acc (tel/spatial-step-telemetry p' info (count acc)))]))
                [p []] inputs)
        snap (tel/spatial-pooler-snapshot p1)
        enc0 (let [e (holon.columns.spatial-pooler/encode-sp p1)]
               [(:meta e) (vec (:data e))])
        snap2 (tel/spatial-pooler-snapshot p1)
        agg (tel/spatial-aggregate recs)]
    (testing "snapshot schema/config/utilization and read-only"
      (is (= tel/schema-version (:schema-version snap)))
      (is (= :spatial-pooler (:kind snap)))
      (is (= 16 (get-in snap [:config :columns])))
      (is (= 4 (get-in snap [:config :target-active-columns])))
      (is (= (- 16 (count (distinct (mapcat :active-columns recs))))
             (get-in snap [:utilization :never-active])))
      ;; initial active duty is activation-level and decays with steps
      (is (> (get-in snap [:active-duty :stats :mean]) 0.0))
      (is (= snap2 (tel/spatial-pooler-snapshot p1)))
      (is (= enc0 (let [e (holon.columns.spatial-pooler/encode-sp p1)]
                    [(:meta e) (vec (:data e))])))
      (is (= 3 (:timestep snap))))
    (testing "step records and aggregate describe patterns"
      (is (= 3 (count recs)))
      (is (every? #(= :spatial-pooler-step (:kind %)) recs))
      (is (pos? (get-in (first recs) [:active-count])))
      (is (= 3 (:steps agg)))
      (is (= 3 (:distinct-patterns agg)))
      (is (approx? 0.0 (:pattern-collision-rate agg) 1e-12))
      (is (> (:pattern-entropy agg) 0.0)))))

(deftest columns-that-were-never-active-are-counted
  (let [r (rng/make-rng 3)
        inputs (vec (repeatedly 60 #(sdr/sdr (rng/sample-indices r 128 16))))
        ;; [never active, as the snapshot says, its indicators] before and after each step
        life (fn [proximal]
               (let [look (fn [p seen]
                            (let [snap (tel/spatial-pooler-snapshot p)]
                              [(- 64 (count seen)) (:utilization snap)
                               (:spatial-pooler (tel/capacity-indicators {:spatial-pooler snap}))]))
                     p0 (sp/make-sp {:column-dimensions [64] :input-size 128 :activation-level 0.1
                                     :random-seed 3 :proximal (merge {:stimulus-threshold 2} proximal)})]
                 (peek (reduce (fn [[p seen looks] input]
                                 (let [[p info] (sp/step! p input true)
                                       seen (into seen (:active-columns info))]
                                   [p seen (conj looks (look p seen))]))
                               [p0 #{} [(look p0 #{})]] inputs))))
        looks (life {})
        never (mapv first looks)]
    (is (= [64 58] (take 2 never)))
    (is (< 0 (peek never) 32))
    (is (= never (mapv (comp :never-active second) looks)))
    (is (= (mapv #(/ % 64.0) never) (mapv (comp :never-active-rate second) looks)))
    (testing "they are unused headroom, as long as they are at least half of the columns"
      (is (= never (mapv (comp :dead-columns peek) looks)))
      (is (= (mapv #(<= 32 %) never) (mapv (comp :over-capacity? peek) looks))))
    (testing "a pooler that does not count how often a column was active cannot tell"
      (let [[_ utilization indicators] (peek (life {:settle-wins nil}))]
        (is (= [nil nil] ((juxt :never-active :never-active-rate) utilization)))
        (is (false? (:over-capacity? indicators)))))))

(deftest agent-policy-value-q-attention-arbiter-snapshots
  (let [a0 (small-agent)
        [a1 i1] (loop/step! a0)
        [a2 i2] (loop/step! a1)
        snap (tel/agent-snapshot a2)
        pol-snap (tel/policy-snapshot (:policy a2))
        val-snap (tel/value-snapshot (:critic a2))
        att-snap (tel/attention-snapshot (:attention a2))
        step-rec (tel/agent-step-telemetry a2 i2 2)
        agg (tel/agent-aggregate [step-rec step-rec])]
    (testing "agent snapshot covers all layers with schema"
      (is (= :agent (:kind snap)))
      (is (= tel/schema-version (:schema-version snap)))
      (is (= :policy (:kind (:policy snap))))
      (is (= :value (:kind (:critic snap))))
      (is (= :attention (:kind (:attention snap))))
      (is (= :credit (:kind (:credit snap))))
      (is (= :modulators (:kind (:modulators snap))))
      (is (= 2 (:step snap))))
    (testing "policy/value/attention readouts"
      (is (= 2 (count (:groups pol-snap))))
      (is (>= (:trace-entries pol-snap) 1))
      (is (<= 0.0 (:trace-occupancy pol-snap) 1.0))
      (is (= :value (:kind val-snap)))
      (is (>= (:trace-count val-snap) 1))
      (is (> (:trace-norm val-snap) 0.0))
      (is (pos? (:item-count att-snap)))
      (is (>= (:total-sti att-snap) 0.0)))
    (testing "step telemetry captures decision signals"
      (is (= :agent-step (:kind step-rec)))
      (is (= 2 (:step step-rec)))
      (is (seq (:actions step-rec)))
      (is (>= (:action-entropy step-rec) 0.0))
      (is (<= 0.0 (:action-confidence step-rec) 1.0))
      (is (number? (:reward step-rec)))
      (is (number? (:delta step-rec)))
      (is (= 2 (:steps agg)))
      (is (= (:action-entropy step-rec) (get-in agg [:action-entropy :mean]))))
    (testing "q-actor snapshot"
      (let [qa0 (q/make-q-actor [{:id :g :actions 2}] 4
                               {:eta 0.1 :epsilon 0.0 :epsilon-min 0.0
                                :epsilon-decay 1.0 :rng-seed 1 :trace-cap 4})
            qa1 (q/update qa0 (long-array [0 2]) [1] 1.0 (long-array [1]) false)
            qs (tel/q-snapshot qa1)]
        (is (= :q-actor (:kind qs)))
        (is (= 2 (:trace-entries qs)))
        (is (approx? 0.5 (:trace-occupancy qs) 1e-12))
        (is (pos? (get-in qs [:weights :n])))))
    (testing "arbiter snapshot"
      (let [ar0 (-> (arb/make-arbiter {:feature-width 4 :seed 2})
                    (arb/add-candidate :a)
                    (arb/add-candidate :b))
            [ar1 _] (arb/select ar0 {:a [0 1] :b [1 2]})
            ar2 (arb/observe ar1 :a [0 1] 1.0)
            as (tel/arbiter-snapshot ar2)]
        (is (= :arbiter (:kind as)))
        (is (= [:a :b] (:active-ids as)))
        (is (= 2 (:active-count as)))
        (is (pos? (get-in as [:candidates :a :mu-summary :n])))
        (is (every? number? (get-in as [:candidates :a :mu])))
        (is (every? number? (get-in as [:candidates :a :precision])))))))

(deftest default-off-bit-identity-and-determinism
  (testing "taking snapshots between steps never changes RNG/state/behavior"
    (let [run (fn [telemetry?]
                (loop [a (small-agent) i 0 infos []]
                  (if (< i 12)
                    (let [a (if telemetry?
                              (do (tel/agent-snapshot a)
                                  (tel/agent-step-telemetry a {} i)
                                  a)
                              a)
                          [a' info] (loop/step! a)
                          _ (when telemetry?
                              (tel/agent-snapshot a')
                              (tel/agent-step-telemetry a' info i))]
                      (recur a' (inc i) (conj infos info)))
                    [a infos])))
          [a-off infos-off] (run false)
          [a-on infos-on] (run true)]
      (is (= (mapv :actions infos-off) (mapv :actions infos-on)))
      (is (= (mapv :reward infos-off) (mapv :reward infos-on)))
      (is (= (state/encode (dissoc a-off :env))
             (state/encode (dissoc a-on :env))))))
  (testing "seeded snapshots are deterministic"
    (let [mk #(do (let [a (small-agent)] (loop/step! a)))
          [a1 i1] (mk)
          [a2 i2] (mk)]
      (is (= (tel/agent-snapshot a1) (tel/agent-snapshot a2)))
      (is (= (tel/agent-step-telemetry a1 i1 1)
             (tel/agent-step-telemetry a2 i2 1))))))

(deftest event-stream-roundtrip-and-capacity-indicators
  (let [tm (trained-tm)
        snaps {:temporal-memory (tel/temporal-memory-snapshot tm)
               :policy (tel/policy-snapshot (:policy (small-agent)))}
        ind (tel/capacity-indicators snaps)]
    (is (= :capacity-indicators (:kind ind)))
    (is (contains? (:temporal-memory ind) :under-capacity?))
    (is (contains? (:policy ind) :over-capacity?)))
  (let [dir (str (System/getProperty "java.io.tmpdir")
                 "/holon-telemetry-test-" (System/nanoTime))
        recs [{:schema-version 1 :kind :spatial-pooler-step :step 1 :active-count 3}
              {:schema-version 1 :kind :temporal-memory-step :step 1
               :activity {:burst-rate 0.25 :prediction-accuracy 0.75
                          :misprediction-rate 0.25 :active-cells 4 :winner-cells 2
                          :predicted-active-cells 3 :active-basal-segments 1
                          :matching-basal-segments 1}}]
        edn-path (str dir "/events.edn")
        json-path (str dir "/events.jsonl")]
    (try
      (tel/write-edn-lines! edn-path recs)
      (is (= recs (tel/read-edn-lines edn-path)))
      (tel/write-jsonl! json-path recs)
      (let [js (tel/read-jsonl json-path)]
        (is (= 2 (count js)))
        (is (= 1 (:schema-version (first js))))
        (is (= "temporal-memory-step" (name (:kind (second js))))))
      (let [agg (tel/aggregate-records recs)]
        (is (= :telemetry-aggregate (:kind agg)))
        (is (= 2 (:records agg)))
        (is (= 1 (get-in agg [:counts :temporal-memory-step])))
        (is (= 1 (:steps (:temporal agg)))))
      (finally
        (.delete (java.io.File. edn-path))
        (.delete (java.io.File. json-path))
        (.delete (java.io.File. dir))))))

(deftest connection-summary-handles-bounded-and-unbounded-caps
  (let [c (conn/empty-connections 4 8)
        unbounded (tel/connection-summary
                   c {:connected-permanence 0.5
                      :max-synapses-per-segment -1})
        bounded (tel/connection-summary
                 c {:connected-permanence 0.5
                  :max-synapses-per-segment 8
                  :max-segments-per-cell 1})]
    (testing "unbounded caps are reported honestly as nil, not 0 saturation"
      (is (false? (:synapse-cap-bounded? unbounded)))
      (is (false? (:segment-cap-bounded? unbounded)))
      (is (nil? (get-in unbounded [:segments :max-synapses-per-segment])))
      (is (nil? (get-in unbounded [:segments :saturated-segments])))
      (is (nil? (get-in unbounded [:segments :saturation-rate])))
      (is (nil? (get-in unbounded [:segments :per-cell :max-segments-per-cell])))
      (is (nil? (get-in unbounded [:segments :per-cell :saturated]))))
    (testing "bounded caps expose counts and flags"
      (is (true? (:synapse-cap-bounded? bounded)))
      (is (true? (:segment-cap-bounded? bounded)))
      (is (= 8 (get-in bounded [:segments :max-synapses-per-segment])))
      (is (= 0 (get-in bounded [:segments :saturated-segments])))
      (is (= 1 (get-in bounded [:segments :per-cell :max-segments-per-cell]))))))

(deftest spatial-step-pressure-distinguishes-normal-and-excess-demand
  (let [pooler (sp/make-sp {:column-dimensions [16] :input-size 32
                            :activation-level 0.25 :random-seed 3
                            :proximal {:stimulus-threshold 1}})
        boosts (double-array 16)
        _ (dotimes [i 16] (aset boosts i 1.0))
        overlaps-low (long-array [2 2 2 2 0 0 0 0 0 0 0 0 0 0 0 0])
        overlaps-high (long-array (repeat 16 2))
        rec-low (tel/spatial-step-telemetry
                 pooler {:active-columns (long-array [0 1 2 3])
                         :overlaps overlaps-low :boosts boosts} 0)
        rec-high (tel/spatial-step-telemetry
                  pooler {:active-columns (long-array [0 1 2 3])
                          :overlaps overlaps-high :boosts boosts} 1)
        agg (tel/spatial-aggregate [rec-low rec-high])]
    (is (false? (:selection-saturated? rec-low))
        "demand equal to target slots is not saturation pressure")
    (is (approx? 0.0 (:selection-pressure rec-low) 1e-12))
    (is (true? (:selection-saturated? rec-high))
        "demand exceeding target slots is saturation pressure")
    (is (approx? 3.0 (:selection-pressure rec-high) 1e-12))
    (is (= 12 (:excess-overlapping-columns rec-high)))
    (is (= 1 (:saturated-steps agg)))
    (is (approx? 0.5 (:saturation-step-rate agg) 1e-12))))

(deftest capacity-indicator-semantics-are-not-constant
  (let [base-tm {:activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                 :live-cells 100 :used-cells 20 :unused-cells 80 :dead-cells 0
                 :connections {:basal {:segments {:saturated-segments 0
                                                  :saturation-rate 0.0
                                                  :synapse-cap-bounded? false}
                                       :capacities {:live-synapses 10}}}}
        pressure-tm (-> base-tm
                        (assoc :used-cells 95 :unused-cells 5)
                        (update-in [:activity :burst-rate] (constantly 0.8)))
        high-burst-headroom (update-in base-tm [:activity :burst-rate] (constantly 0.9))
        dead-tm (assoc base-tm :dead-cells 40 :live-cells 60
                       :used-cells 50 :unused-cells 10)
        saturated-tm (assoc-in base-tm [:connections :basal :segments
                                        :saturated-segments] 2)
        bounded-sat-tm (-> base-tm
                           (assoc-in [:connections :basal :segments :synapse-cap-bounded?] true)
                           (assoc-in [:connections :basal :segments :saturation-rate] 0.2))
        ind (fn [tm] (tel/capacity-indicators {:temporal-memory tm}))
        hcfg (tel/health-assessment {:temporal-memory base-tm})
        hp (tel/health-assessment {:temporal-memory pressure-tm})
        hh (tel/health-assessment {:temporal-memory high-burst-headroom})
        hd (tel/health-assessment {:temporal-memory dead-tm})
        hs (tel/health-assessment {:temporal-memory saturated-tm})
        hb (tel/health-assessment {:temporal-memory bounded-sat-tm})]
    (testing "unused cells are over-capacity headroom, not under-capacity"
      (is (false? (get-in (ind base-tm) [:temporal-memory :under-capacity?])))
      (is (true? (get-in (ind base-tm) [:temporal-memory :over-capacity?]))))
    (testing "burst/dead/bounded-saturation pressure sets under-capacity"
      (is (true? (get-in (ind pressure-tm) [:temporal-memory :under-capacity?])))
      (is (true? (get-in (ind dead-tm) [:temporal-memory :under-capacity?])))
      (is (false? (get-in (ind dead-tm) [:temporal-memory :over-capacity?])))
      (is (true? (get-in (ind saturated-tm) [:temporal-memory :under-capacity?])))
      (is (true? (get-in (ind bounded-sat-tm) [:temporal-memory :under-capacity?]))))
    (testing "health predicate accepts headroom and rejects pressure/dead/saturation"
      (is (true? (:healthy? hcfg)))
      (is (false? (get-in (ind high-burst-headroom) [:temporal-memory :under-capacity?]))
          "high burst with plenty of unused cells is not capacity pressure")
      (is (true? (:healthy? hh)))
      (is (false? (:healthy? hp)))
      (is (contains? (set (:reasons hp)) :temporal-memory-under-capacity))
      (is (false? (:healthy? hd)))
      (is (false? (:healthy? hs)))
      (is (false? (:healthy? hb)))
      (is (false? (tel/healthy-snapshots? [{:temporal-memory pressure-tm}])))
      (is (true? (tel/healthy-snapshots? [{:temporal-memory base-tm}])))
      (is (false? (tel/healthy-snapshots? []))
          "missing snapshots must not pass health vacuously"))
    (testing "SP and RL flags use pressure vs headroom semantics"
      (let [sp-under (tel/capacity-indicators
                      {:spatial-pooler {:config {:columns 16}
                                        :utilization {:never-active 0 :stalled 0
                                                      :always-active-rate 0.0}
                                        :proximal {:columns-at-synapse-cap 2}}})
            sp-over (tel/capacity-indicators
                     {:spatial-pooler {:config {:columns 16}
                                       :utilization {:never-active 10 :stalled 0
                                                     :always-active-rate 0.0}
                                       :proximal {:columns-at-synapse-cap 0}}})
            pol-under (tel/capacity-indicators
                       {:policy {:trace-occupancy 0.9 :cap-hit-groups 0 :trace-cap 10}})
            pol-over (tel/capacity-indicators
                      {:policy {:trace-occupancy 0.05 :cap-hit-groups 0 :trace-cap 10}})
            q-under (tel/capacity-indicators
                     {:q-actor {:trace-occupancy 0.9 :cap-hit-groups 1 :trace-cap 10}})]
        (is (true? (get-in sp-under [:spatial-pooler :under-capacity?])))
        (is (false? (get-in sp-under [:spatial-pooler :over-capacity?])))
        (is (false? (get-in sp-over [:spatial-pooler :under-capacity?])))
        (is (true? (get-in sp-over [:spatial-pooler :over-capacity?])))
        (is (true? (get-in pol-under [:policy :under-capacity?])))
        (is (false? (get-in pol-under [:policy :over-capacity?])))
        (is (false? (get-in pol-over [:policy :under-capacity?])))
        (is (true? (get-in pol-over [:policy :over-capacity?])))
        (is (true? (get-in q-under [:rl :q-under-capacity?])))
        (is (false? (get-in q-under [:rl :q-over-capacity?])))))))

(deftest structural-model-snapshots
  (let [lm (lat/create {:nodes [{:id "n" :level 0}]}
                       {:channels 2 :decays [0.5 0.9] :bottom-up #{"n"}})
        lma (tel/lattice-model-snapshot lm)]
    (is (= :lattice-model (:kind lma)))
    (is (= 1 (:nodes lma)))
    (is (= 2 (:channels lma))))
  (let [gm (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3})
        gma (tel/gla-model-snapshot gm)]
    (is (= :gla-model (:kind gma)))
    (is (pos? (:parameter-count gma)))
    (is (> (:state-bytes gma) 0)))
  (let [rs (rst/make-state {:seed 1})
        rsa (tel/region-state-snapshot rs)]
    (is (= :state-snapshot (:kind rsa)))
    (is (= 0 (:state-regions rsa)))
    (is (map? (:codespace rsa)))))

(deftest report-generates-self-contained-html-and-svg
  (let [tm (trained-tm)
        snaps {:temporal-memory (tel/temporal-memory-snapshot tm)}
        html (report/html-report
              {:title "Telemetry smoke"
               :runs [{:label "run-a" :scenario "smoke" :seed 1
                       :summary {:mean-reward 1.5 :reached 3 :n 5}
                       :episodes [{:episode 0 :reward -1.0 :reached? false}
                                  {:episode 1 :reward 1.0 :reached? true}
                                  {:episode 2 :reward 2.0 :reached? true}]
                       :snapshots snaps
                       :indicators (tel/capacity-indicators snaps)
                       :latency-ms [0.4 0.6 0.5]
                       :state-bytes (:state-bytes (tel/temporal-memory-snapshot tm))}
                      {:label "run-b" :scenario "smoke" :seed 1
                       :summary {:mean-reward 0.5 :reached 1 :n 5}
                       :episodes [{:episode 0 :reward 0.0 :reached? false}]
                       :snapshots snaps
                       :indicators (tel/capacity-indicators snaps)}]})]
    (is (string? html))
    (is (clojure.string/includes? html "<html"))
    (is (clojure.string/includes? html "<svg"))
    (is (clojure.string/includes? html "Telemetry smoke"))
    (is (clojure.string/includes? html "run-a"))
    (is (clojure.string/includes? html "temporal-memory"))
    (is (not (clojure.string/includes? html "http://")))
    (is (not (clojure.string/includes? html "https://")))))

(deftest report-quantiles-reached-grid-q-bars-and-constant-axis
  (let [base-run {:label "r" :scenario "s" :seed 1
                  :summary {:mean-reward 1.0 :reached 1 :episodes 2}
                  :episodes [{:episode 0 :reward 1.0 :reached? false}
                             {:episode 1 :reward 1.0 :reached? true}]
                  :snapshots {:temporal-memory
                              {:config {:columns 64 :cells-per-column 4}
                               :connections {:basal {:synapses {:permanence-histogram {:counts [1 2 3]}}}}
                               :state-bytes 123}}
                  :latency-ms [0.438 0.848]}
        html (report/html-report {:title "t" :runs [base-run]})]
    (testing "latency p50/p99 uses fixed quantiles and sequence input"
      (is (clojure.string/includes? html "0.438 / 0.848"))
      (is (not (clojure.string/includes? html "0.848 / 0.438"))))
    (testing "latency stats map accepted"
      (let [h (report/html-report
               {:title "t"
                :runs [(assoc base-run :latency-ms {:p50 0.4 :p99 0.8})]})]
        (is (clojure.string/includes? h "0.4 / 0.8"))))
    (testing "reached falls back to :episodes when :n is absent"
      (is (clojure.string/includes? html "1/2")))
    (testing "TM grid is columns x cells-per-column, not columns x columns"
      (is (clojure.string/includes? html "64x4"))
      (is (not (clojure.string/includes? html "64x64"))))
    (testing "constant-y chart scale is symmetric around the constant value"
      (is (clojure.string/includes? html ">2.0</text>"))
      (is (clojure.string/includes? html ">0.0</text>"))
      (is (not (clojure.string/includes? html ">76.0</text>"))))
    (testing "Q occupancy bars support module maps and nested :traces occupancy"
      (let [bars (report/q-occupancy-bars
                  {:schema-version 1 :kind :q-actor
                   :groups [{:id :a :traces {:occupancy 0.25 :capacity 10 :nonzero 2}}
                            {:id :b :traces {:occupancy 0.5 :capacity 20 :nonzero 10}}]
                   :modules {:env {:trace-occupancy 0.4}
                             :needs {:trace-occupancy 0.2}}})]
        (is (= 4 (count bars)))
        (is (= 0.25 (:value (first bars))))
        (is (= 0.5 (:value (second bars))))
        (is (some #(and (= "env" (:label %)) (approx? 0.4 (:value %) 1e-12)) bars))
        (is (some #(and (= "needs" (:label %)) (approx? 0.2 (:value %) 1e-12)) bars)))
      (let [h (report/html-report
               {:title "q"
                :runs [(assoc base-run :snapshots
                              {:q-actor {:schema-version 1 :kind :q-actor
                                         :trace-occupancy 0.4
                                         :modules {:env {:trace-occupancy 0.4}}}})]})]
        (is (clojure.string/includes? h "Q trace occupancy by module"))
        (is (clojure.string/includes? h ">env<"))))))

(deftest q-snapshot-groups-carry-cap-and-occupancy-for-report
  (let [qa0 (q/make-q-actor [{:id :g :actions 2}] 4
                           {:eta 0.1 :epsilon 0.0 :epsilon-min 0.0
                            :epsilon-decay 1.0 :rng-seed 1 :trace-cap 4})
        qa1 (q/update qa0 (long-array [0 2]) [1] 1.0 (long-array [1]) false)
        qs (tel/q-snapshot qa1)
        g (first (:groups qs))
        bars (report/q-occupancy-bars qs)
        run {:label "qrun" :scenario "s" :seed 1
             :summary {:mean-reward 1.0 :reached 1 :n 1}
             :snapshots {:q-actor qs}}
        html (report/html-report {:title "qsnap" :runs [run]})]
    (is (= 4 (:trace-cap g)))
    (is (approx? 0.5 (:trace-occupancy g) 1e-12))
    (is (= 1 (count bars)))
    (is (= :g (keyword (:label (first bars)))))
    (is (approx? 0.5 (:value (first bars)) 1e-12))
    (is (clojure.string/includes? html "Q trace occupancy by module"))
    (is (clojure.string/includes? html ">g<")))
  (testing "fallback to snapshot-level trace-cap when group cap absent"
    (let [bars (report/q-occupancy-bars
                {:schema-version 1 :kind :q-actor :trace-cap 10
                 :groups [{:id :x :trace-entries 4}]})]
      (is (approx? 0.4 (:value (first bars)) 1e-12)))))

(deftest report-trace-bars-not-rendered-for-attention-only
  (let [base {:label "attn" :scenario "s" :seed 1
              :summary {:mean-reward 0.0 :reached 0 :n 1}
              :snapshots {:attention {:schema-version 1 :kind :attention
                                      :budget 2 :focus [] :focus-count 0
                                      :item-count 0}}}
        html (report/html-report {:title "a" :runs [base]})
        html-pol (report/html-report
                  {:title "p"
                   :runs [(assoc-in base [:snapshots :policy]
                                    {:schema-version 1 :kind :policy
                                     :trace-occupancy 0.25})]})]
    (is (not (clojure.string/includes? html "trace occupancy")))
    (is (clojure.string/includes? html-pol "trace occupancy"))))

(deftest learning-diagnostics-progress-statuses-and-recommendations
  (let [headroom-tm {:kind :temporal-memory
                     :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                     :live-cells 100 :used-cells 20 :unused-cells 80
                     :dead-cells 0
                     :connections {:basal {:segments {:synapse-cap-bounded? false
                                                      :saturated-segments nil
                                                      :saturation-rate nil
                                                      :per-cell {:segment-cap-bounded? false
                                                                 :saturated nil}}}}}
        rows-with (fn [rewards]
                    (mapv (fn [r] {:reward (double r)
                                   :snapshots {:temporal-memory headroom-tm}})
                          rewards))
        improving (tel/learning-diagnostics
                   (rows-with [1 2 3 4 5 6]))
        plateau (tel/learning-diagnostics
                 (rows-with [5 5 5 5 5 5]))
        peaked (tel/learning-diagnostics
                (rows-with [8 8 8 3 3 3]))
        few (tel/learning-diagnostics [{:reward 1.0} {:reward 2.0}])]
    (is (= :learning-diagnostics (:kind improving)))
    (is (= tel/schema-version (:schema-version improving)))
    (is (= :improving (get-in improving [:progress :status])))
    (is (= :headroom (get-in improving [:capacity :status])))
    (is (= :continue-training (get-in improving [:recommendation :action])))
    (is (= :plateaued (get-in plateau [:progress :status])))
    (is (= :change-representation-or-learning-params
           (get-in plateau [:recommendation :action])))
    (is (contains? (set (get-in plateau [:recommendation :reasons]))
                   :reward-plateaued))
    (is (= :peaked-declining (get-in peaked [:progress :status])))
    (is (= :reduce-or-regularize (get-in peaked [:recommendation :action])))
    (is (contains? (set (get-in peaked [:recommendation :reasons]))
                   :reward-peaked-declining))
    (is (= :insufficient-data (get-in few [:progress :status])))
    (is (= :collect-more-episodes (get-in few [:recommendation :action])))
    (is (seq (get-in improving [:progress :block-means])))
    (is (seq (get-in improving [:series :rolling-reward])))
    (is (number? (get-in improving [:progress :threshold])))
    (is (number? (get-in improving [:progress :reward-sd])))))

(deftest learning-diagnostics-capacity-statuses-sustained-window-and-series
  (let [sat-tm {:kind :temporal-memory
                :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                :live-cells 100 :used-cells 80 :unused-cells 20 :dead-cells 0
                :connections {:basal {:segments
                                      {:saturated-segments 2 :saturation-rate 0.2
                                       :synapse-cap-bounded? true
                                       :per-cell {:segment-cap-bounded? false
                                                  :saturated nil}}}}}
        pressure-tm {:kind :temporal-memory
                     :activity {:burst-rate 0.9 :prediction-accuracy 0.2}
                     :live-cells 100 :used-cells 95 :unused-cells 5 :dead-cells 0
                     :connections {:basal {:segments
                                           {:saturated-segments nil :saturation-rate nil
                                            :synapse-cap-bounded? false
                                            :per-cell {:segment-cap-bounded? false
                                                       :saturated nil}}}}}
        headroom-tm {:kind :temporal-memory
                     :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                     :live-cells 100 :used-cells 20 :unused-cells 80 :dead-cells 0
                     :connections {:basal {:segments
                                           {:saturated-segments nil :saturation-rate nil
                                            :synapse-cap-bounded? false
                                            :per-cell {:segment-cap-bounded? false
                                                       :saturated nil}}}}}
        rows (fn [tm rewards]
               (mapv (fn [r] {:reward (double r)
                              :prediction-accuracy 0.7
                              :burst-rate (if (= tm pressure-tm) 0.9 0.2)
                              :action-entropy 0.5
                              :trace-occupancy 0.2
                              :trace-norm 1.0
                              :tm-used-cells 60 :tm-unused-cells 40
                              :snapshots {:temporal-memory tm}})
                     rewards))
        sat (tel/learning-diagnostics (rows sat-tm [1 2 3 4 5 6]))
        pressure (tel/learning-diagnostics (rows pressure-tm [1 2 3 4 5 6]))
        headroom (tel/learning-diagnostics (rows headroom-tm [1 2 3 4 5 6]))
        recent-window (tel/learning-diagnostics
                       (rows headroom-tm [1 2 3 4 5 6])
                       {:capacity-window 3 :capacity-observations
                        (mapv (fn [_] {:snapshots {:temporal-memory pressure-tm}})
                              (range 3))})]
    (is (= :saturated (get-in sat [:capacity :status])))
    (is (= :increase-capacity (get-in sat [:recommendation :action])))
    (is (= :pressure (get-in pressure [:capacity :status])))
    (is (= :increase-capacity (get-in pressure [:recommendation :action])))
    (is (= :headroom (get-in headroom [:capacity :status])))
    (is (>= (get-in headroom [:capacity :headroom-rate]) 0.5))
    (is (= :pressure (get-in recent-window [:capacity :status]))
        "extra capacity observations are evaluated over the recent window")
    (is (some #(clojure.string/includes? (name %) "temporal-memory")
              (get-in pressure [:capacity :reasons])))
    (testing "capacity series and learning-signal series populated"
      (is (= 6 (count (get-in headroom [:series :reward]))))
      (is (= 6 (count (get-in headroom [:series :prediction-accuracy]))))
      (is (= 6 (count (get-in headroom [:series :burst-rate]))))
      (is (= 6 (count (get-in headroom [:series :action-entropy]))))
      (is (= 6 (count (get-in headroom [:series :trace-occupancy]))))
      (is (= 6 (count (get-in headroom [:series :trace-norm]))))
      (is (every? number? (get-in headroom [:series :used-fraction])))
      (is (= 6 (count (get-in headroom [:capacity :series :headroom])))))
    (testing "recent-only window ignores stale early pressure"
      (let [stale-then-good
            (tel/learning-diagnostics
             (concat (rows pressure-tm [1 2 3])
                     (rows headroom-tm [4 5 6]))
             {:capacity-window 3})]
        (is (= :headroom (get-in stale-then-good [:capacity :status])))))))

(deftest learning-diagnostics-deterministic-read-only-and-report
  (let [rows (vec (for [i (range 6)]
                    {:reward (double (inc i))
                     :prediction-accuracy (+ 0.1 (* 0.1 i))
                     :burst-rate (- 0.9 (* 0.05 i))
                     :action-entropy 0.5
                     :trace-occupancy (+ 0.1 (* 0.02 i))
                     :trace-norm (+ 1.0 i)
                     :tm-used-cells (+ 30 i)
                     :tm-unused-cells (- 70 i)}))
        before (pr-str rows)
        d1 (tel/learning-diagnostics rows)
        d2 (tel/learning-diagnostics rows)]
    (is (= d1 d2) "deterministic repeat")
    (is (= before (pr-str rows)) "input rows not mutated")
    (is (= d1 (clojure.edn/read-string (pr-str d1)))
        "diagnostics round-trip as EDN-safe data")
    (let [run {:label "diag-run" :scenario "s" :seed 1
               :summary {:mean-reward 3.5 :reached 6 :n 6}
               :episodes (mapv (fn [i] {:episode i :reward (inc i)
                                        :reached? true}) (range 6))
               :snapshots {}
               :learning-diagnostics d1}
          html (report/html-report {:title "diag report" :runs [run]})
          html-plain (report/html-report
                      {:title "plain"
                       :runs [(dissoc run :learning-diagnostics)]})]
      (is (clojure.string/includes? html "Learning health diagnostics"))
      (is (clojure.string/includes? html "improving"))
      (is (clojure.string/includes? html "continue-training"))
      (is (clojure.string/includes? html "reward trend"))
      (is (clojure.string/includes? html "utilization trend"))
      (is (clojure.string/includes? html "prediction accuracy trend"))
      (is (clojure.string/includes? html "burst rate trend"))
      (is (clojure.string/includes? html "trace occupancy trend"))
      (is (not (clojure.string/includes? html-plain "Learning health")))
      (is (not (clojure.string/includes? html-plain "reward trend"))))))

(deftest learning-diagnostics-pools-multi-seed-episode-rows-by-index
  (let [mk-row (fn [seed ep reward tm-burst used unused]
                 {:seed seed :episode ep :reward (double reward)
                  :tm-burst-rate tm-burst
                  :tm-used-cells used :tm-unused-cells unused
                  :tm-dead-cells 0
                  :tm-prediction-accuracy 0.8
                  :action-entropy 0.5
                  :policy-trace-occupancy 0.2
                  :critic-trace-occupancy 0.1})
        seed1 (mapv (fn [ep]
                      (mk-row 1 ep (if (< ep 3) 1.0 9.0) 0.1 20 80))
                    (range 6))
        seed2 (mapv (fn [ep]
                      (mk-row 2 ep 5.0 0.8 80 20))
                    (range 6))
        concat-rows (vec (concat seed1 seed2))
        pooled (tel/pool-episode-rows concat-rows)
        d-concat (tel/learning-diagnostics concat-rows)
        d-pooled (tel/learning-diagnostics pooled)]
    (testing "pooling aligns by episode index across seeds"
      (is (= 6 (count pooled)))
      (is (= [3.0 3.0 3.0 7.0 7.0 7.0] (mapv :reward pooled)))
      (is (every? #(approx? 50.0 (:tm-used-cells %) 1e-12) pooled))
      (is (every? #(approx? 50.0 (:tm-unused-cells %) 1e-12) pooled))
      (is (every? #(approx? 0.45 (:tm-burst-rate %) 1e-12) pooled))
      (is (= [] (tel/pool-episode-rows []))) )
    (testing "progress uses aligned episodes, not seed resets"
      (is (= :improving (get-in d-concat [:progress :status])))
      (is (= [3.0 7.0] (mapv :mean (get-in d-concat [:progress :blocks]))))
      (is (= 6 (get-in d-concat [:progress :n-episodes])))
      (is (:grouped? (:pooling d-concat)))
      (is (= 12 (get-in d-concat [:pooling :input-rows])))
      (is (= 6 (get-in d-concat [:pooling :used-rows]))))
    (testing "capacity averages observations per episode index"
      (is (= :headroom (get-in d-concat [:capacity :status])))
      (is (= 6 (get-in d-concat [:capacity :observations])))
      (is (= (get-in d-concat [:capacity :status])
             (get-in d-pooled [:capacity :status]))))
    (testing "rows without :episode are left unchanged"
      (let [rows [{:reward 1.0} {:reward 2.0}]]
        (is (= rows (tel/pool-episode-rows rows)))))))

(deftest progress-noise-math-overrides-and-finite-filtering
  (let [rows (fn [rewards] (mapv (fn [r] {:reward r}) rewards))
        diag (fn [rewards & [opts]]
               (tel/learning-diagnostics (rows rewards) (or opts {})))
        inc (diag (range 1 13))
        dec (diag (reverse (range 1 13)))
        post-peak (diag [12 12 12 11 10 9])
        flat (diag (repeat 9 5.0))
        noisy (diag [4 7 4 5 8 3 4 6 5 5 5 5])
        override-hi (diag (range 1 7) {:noise 10.0})
        override-lo (diag (range 1 7) {:noise 0.1})
        with-nan (diag [1 2 3 4 5 6 Double/NaN Double/POSITIVE_INFINITY])]
    (testing "noiseless linear slope is improving; threshold does not swallow it"
      (is (= :improving (get-in inc [:progress :status])))
      (is (= [2.0 5.0 8.0 11.0] (mapv :mean (get-in inc [:progress :blocks]))))
      (is (< (double (get-in inc [:progress :threshold])) 3.0))
      (is (number? (get-in inc [:progress :within-sd]))))
    (testing "descending and steady post-peak collapse are peaked-declining"
      (is (= :peaked-declining (get-in dec [:progress :status])))
      (is (= :peaked-declining (get-in post-peak [:progress :status])))
      (is (> (double (get-in post-peak [:progress :peak-gap])) 0.0)))
    (testing "flat and noisy bounded plateaus stay plateaued"
      (is (= :plateaued (get-in flat [:progress :status])))
      (is (approx? 0.0 (get-in flat [:progress :noise]) 1e-12))
      (is (= :plateaued (get-in noisy [:progress :status])))
      (is (> (double (get-in noisy [:progress :noise])) 0.5)))
    (testing "explicit :noise override is honored"
      (is (= :plateaued (get-in override-hi [:progress :status])))
      (is (approx? 10.0 (get-in override-hi [:progress :noise]) 1e-12))
      (is (= :explicit (get-in override-hi [:progress :noise-source])))
      (is (= :improving (get-in override-lo [:progress :status])))
      (is (approx? 0.1 (get-in override-lo [:progress :noise]) 1e-12)))
    (testing "NaN/Inf rewards are excluded from blocks and rolling means"
      (is (= 6 (get-in with-nan [:progress :n-episodes])))
      (is (every? #(and (number? %) (= (double %) (double %)))
                  (mapv :mean (get-in with-nan [:progress :blocks]))))
      (is (every? #(or (nil? %) (and (number? %) (= (double %) (double %))))
                  (get-in with-nan [:series :reward]))))))

(deftest capacity-indicators-sp-and-rl-guards
  (testing "SP over-capacity does not double-count never-active as stalled"
    (let [ind (fn [stalled never]
                (tel/capacity-indicators
                 {:spatial-pooler {:config {:columns 16}
                                   :utilization {:never-active never :stalled stalled
                                                 :always-active-rate 0.0}
                                   :proximal {:columns-at-synapse-cap 0}}}))
          quarter (ind 4 4)
          half (ind 8 8)]
      (is (false? (get-in quarter [:spatial-pooler :over-capacity?])))
      (is (true? (get-in half [:spatial-pooler :over-capacity?])))))
  (testing "qa-only saturation has no phantom value headroom"
    (let [qa {:schema-version 1 :kind :q-actor :trace-occupancy 0.96
              :trace-cap 100 :cap-hit-groups 0}
          ind (tel/capacity-indicators {:q-actor qa})
          rl (:rl ind)
          rows (vec (repeat 3 {:reward 1.0 :snapshots {:q-actor qa}}))
          cd (tel/capacity-diagnostics rows {})]
      (is (true? (:q-saturated? rl)))
      (is (false? (:q-over-capacity? rl)))
      (is (false? (:value-over-capacity? rl)))
      (is (false? (:value-under-capacity? rl)))
      (is (false? (:value-saturated? rl)))
      (is (= :saturated (:status cd)))
      (is (approx? 0.0 (:headroom-rate cd) 1e-12))
      (is (some #{:rl-saturation} (:reasons cd))))
    (testing "value-only occupancy flags"
      (let [over (tel/capacity-indicators {:value {:trace-occupancy 0.05}})
            sat (tel/capacity-indicators {:value {:trace-occupancy 0.96}})]
        (is (true? (get-in over [:rl :value-over-capacity?])))
        (is (false? (get-in over [:rl :q-over-capacity?])))
        (is (false? (get-in over [:rl :q-under-capacity?])))
        (is (true? (get-in sat [:rl :value-saturated?])))
        (is (false? (get-in sat [:rl :q-saturated?])))
        (is (false? (get-in sat [:rl :value-over-capacity?])))))))

(deftest pooling-preserves-all-seed-nested-capacity-snapshots
  (let [headroom {:temporal-memory
                  {:schema-version 1 :kind :temporal-memory
                   :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                   :live-cells 100 :used-cells 20 :unused-cells 80 :dead-cells 0
                   :connections {:basal {:segments
                                         {:synapse-cap-bounded? false
                                          :saturated-segments nil :saturation-rate nil
                                          :per-cell {:segment-cap-bounded? false
                                                     :saturated nil}}}}}}
        saturated {:temporal-memory
                   {:schema-version 1 :kind :temporal-memory
                    :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                    :live-cells 100 :used-cells 90 :unused-cells 10 :dead-cells 0
                    :connections {:basal {:segments
                                          {:synapse-cap-bounded? true
                                           :saturated-segments 2 :saturation-rate 0.2
                                           :per-cell {:segment-cap-bounded? false
                                                      :saturated nil}}}}}}
        pressure {:temporal-memory
                  {:schema-version 1 :kind :temporal-memory
                   :activity {:burst-rate 0.9 :prediction-accuracy 0.2}
                   :live-cells 100 :used-cells 95 :unused-cells 5 :dead-cells 0
                   :connections {:basal {:segments
                                         {:synapse-cap-bounded? false
                                          :saturated-segments nil :saturation-rate nil
                                          :per-cell {:segment-cap-bounded? false
                                                     :saturated nil}}}}}}
        rows (fn [seed snaps]
               (mapv (fn [ep] {:seed seed :episode ep
                               :reward (double (+ ep seed))
                               :snapshots snaps})
                     (range 4)))
        sat-rows (vec (concat (rows 1 headroom) (rows 2 saturated)))
        press-rows (vec (concat (rows 1 headroom) (rows 2 pressure)))
        dsat (tel/learning-diagnostics sat-rows)
        dpress (tel/learning-diagnostics press-rows)
        pooled (tel/pool-episode-rows sat-rows)]
    (testing "pooled nested snapshot preserves boolean OR and averaged numerics"
      (is (= 4 (count pooled)))
      (is (true? (get-in (first pooled)
                         [:snapshots :temporal-memory :connections :basal
                          :segments :synapse-cap-bounded?])))
      (is (approx? 55.0 (get-in (first pooled)
                                [:snapshots :temporal-memory :used-cells]) 1e-12)))
    (testing "seed2 saturation is detected over seed1 headroom"
      (is (= :saturated (get-in dsat [:capacity :status])))
      (is (approx? 1.0 (get-in dsat [:capacity :saturation-rate]) 1e-12))
      (is (approx? 0.0 (get-in dsat [:capacity :headroom-rate]) 1e-12)))
    (testing "seed2 pressure is detected over seed1 headroom"
      (is (= :pressure (get-in dpress [:capacity :status])))
      (is (approx? 1.0 (get-in dpress [:capacity :pressure-rate]) 1e-12))
      (is (approx? 0.0 (get-in dpress [:capacity :headroom-rate]) 1e-12)))))

(defn- two-senses
  "Sight was used, and its columns have at least 32 synapses. Touch has fewer
  and was never used."
  [synapse-cap]
  (let [views (mapv #(sdr/sdr (range % (+ (long %) 16))) [0 16 32 48])]
    (reduce (fn [poolers view] (first (regions/step! poolers view true)))
            (regions/make-regions
             (features/make-space [{:id :field :width 64 :modality :sight}
                                   {:id :level :width 10 :modality :touch}])
             {:columns 64 :active 8
              :pooler {:ff-potential-radius 1.0 :ff-init-frac 0.5 :duty-cycle-period 10
                       :proximal {:stimulus-threshold 1 :max-synapse-count synapse-cap}}})
            (take 40 (cycle views)))))

(deftest capacity-indicators-tell-the-poolers-of-the-senses-apart
  (let [indicators (fn [pooler] (:spatial-pooler (tel/capacity-indicators
                                                  {:spatial-pooler (tel/spatial-pooler-snapshot pooler)})))
        full (two-senses 16)
        alone (into {} (map (juxt :modality (comp indicators :pooler))) (:senses full))
        {:keys [senses] :as together} (indicators full)
        flags [:under-capacity? :over-capacity? :saturated?]]
    (testing "each sense has the indicators of its own pooler"
      (is (= #{:sight :touch} (set (keys alone))))
      (is (= alone senses))
      (is (= [true false] (mapv #(:saturated? (senses %)) [:sight :touch])))
      (is (< 0 (long (:stalled-columns (senses :sight))) (long (:stalled-columns (senses :touch))))))
    (testing "together the counts are sums, and a flag that any sense has is set"
      (is (= (apply merge-with + (map #(apply dissoc % flags) (vals alone)))
             (apply dissoc together :senses flags)))
      (is (every? true? (map together [:under-capacity? :saturated?]))))
    (testing "a sense under pressure is not healthy, whatever the others are"
      (let [snaps (fn [pooler] {:spatial-pooler (tel/spatial-pooler-snapshot pooler)})
            pressed (tel/health-assessment (snaps full))]
        (is (= [false [:spatial-under-capacity]] ((juxt :healthy? :reasons) pressed)))
        (is (= [true false] (mapv #(get-in pressed [:indicators :spatial-pooler :senses % :under-capacity?])
                                  [:sight :touch])))
        (is (true? (:healthy? (tel/health-assessment (snaps (two-senses 300))))))
        (is (= :saturated (:status (tel/capacity-diagnostics (repeat 3 {:snapshots (snaps full)}) {}))))))))

(deftest report-shows-the-pooler-of-each-sense
  (let [snaps {:spatial-pooler (tel/spatial-pooler-snapshot (two-senses 16))}
        html (report/html-report {:title "t" :runs [{:label "r" :snapshots snaps
                                                     :indicators (tel/capacity-indicators snaps)}]})
        shown? (fn [text] (clojure.string/includes? html text))
        bars (fn [title]
               (let [chart (first (clojure.string/split
                                   (or (second (clojure.string/split html (re-pattern (str ">" title "</text>")))) "")
                                   #"</svg>"))]
                 (mapv (comp parse-double second) (re-seq #"height=\"([0-9.]+)\" fill=\"#3b82f6\"" chart))))]
    (doseq [[sense {:keys [active-duty]}] (get-in snaps [:spatial-pooler :senses])
            :let [counts (get-in active-duty [:histogram :counts])]]
      (is (some pos? counts))
      (is (= (map pos? counts) (map pos? (bars (str "r: active-duty distribution, " (name sense)))))))
    (is (shown? "sight true / true, touch false / true"))
    (is (shown? "<td>sight 32 cols, touch 32 cols</td>"))
    (is (shown? (str "<td>" (clojure.string/replace
                             (pr-str {:config (update-vals (get-in snaps [:spatial-pooler :senses]) :config)})
                             "\"" "&quot;")
                     "</td>")))))

(deftest report-shows-the-configuration-of-a-run-without-a-pooler
  (let [config {:columns 64 :cells-per-column 8}
        row (fn [run] (second (re-find #"Size / configuration.*?<td>r</td><td>(.*?)</td>"
                                       (report/html-report {:title "t" :runs [(assoc run :label "r")]}))))]
    (is (= (pr-str {:config config}) (row {:snapshots {:temporal-memory {:config config}}})))
    (is (= (pr-str {:config {:columns 9}}) (row {:snapshots {:spatial-pooler {:config {:columns 9}}
                                                             :temporal-memory {:config config}}})))
    (is (= (pr-str {:cells 4}) (row {:config {:cells 4} :snapshots {:temporal-memory {:config config}}})))
    (is (= "{}" (row {})))))
