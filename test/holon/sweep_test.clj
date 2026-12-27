(ns holon.sweep-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.features :as features]
            [holon.columns.sensory-regions :as regions]
            [holon.sweep :as sweep]
            [holon.telemetry :as tel]))


(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(deftest grid-expansion-is-deterministic-and-ordered
  (is (= [{:a 1 :b 10} {:a 1 :b 20} {:a 2 :b 10} {:a 2 :b 20}]
         (sweep/grid-configs (array-map :a [1 2] :b [10 20]))))
  (is (= [{:a 1} {:a 2}]
         (sweep/grid-configs [[:a [1 2]]])))
  (is (= [{}] (sweep/grid-configs {}))))

(deftest sweep-runs-seeds-and-records-metrics-telemetry-timing
  (let [calls (atom [])
        sw (sweep/run-sweep
            {:grid (array-map :size [1 2] :bias [0])
             :seeds [1 2]
             :run-fn (fn [config seed]
                       (swap! calls conj [config seed])
                       {:metrics {:reward (+ (double (:size config))
                                             (* 0.1 (double seed)))}
                        :telemetry {:state-bytes 42}
                        :state-bytes 42
                        :snapshot {:x (long-array 2)}})})
        sum (sweep/summarize-sweep sw {:primary-metric :reward
                                       :metrics [:reward]
                                       :seed 7 :reps 50
                                       :healthy-fn (fn [_] true)})
        rec (sweep/capacity-recommendation sum)]
    (is (= :sweep (:kind sw)))
    (is (= 4 (count (:results sw))))
    (is (= [[{:size 1 :bias 0} 1] [{:size 1 :bias 0} 2]
            [{:size 2 :bias 0} 1] [{:size 2 :bias 0} 2]]
           @calls))
    (is (every? #(contains? % :elapsed-ms) (:results sw)))
    (is (= :sweep-summary (:kind sum)))
    (is (= 2 (count (:configs sum))))
    (is (true? (get-in sum [:comparisons (pr-str (sorted-map :bias 0 :size 1))
                           :baseline?])))
    (is (= :capacity-recommendation (:kind rec)))
    (is (= {:size 2 :bias 0} (get-in rec [:recommended :config]))
        "best-performing config is selected when smaller is strictly worse")
    (let [runs (sweep/sweep->report-runs sw sum)]
      (is (= 2 (count runs)))
      (is (every? #(contains? % :summary) runs))
      (is (every? #(map? (:latency-ms %)) runs))
      (is (every? #(contains? (:latency-ms %) :p50) runs)))))

(deftest non-inferiority-and-healthy-headroom-selection
  (let [sw {:schema-version 1 :kind :sweep
            :configs [{:size 1 :healthy true} {:size 2 :healthy false}
                      {:size 4 :healthy true}]
            :seeds [1 2 3]
            :results
            (vec
             (for [[cfg vals] [[{:size 1 :healthy true} [1.0 1.0 1.0]]
                               [{:size 2 :healthy false} [10.0 10.0 10.0]]
                               [{:size 4 :healthy true} [1.1 1.0 0.9]]]
                   [i v] (map-indexed vector vals)]
               {:schema-version 1 :kind :sweep-result :config cfg :seed (inc i)
                :metrics {:reward v} :state-bytes 10 :elapsed-ms 1.0
                :result {}}))}
        sum (sweep/summarize-sweep sw {:primary-metric :reward
                                       :metrics [:reward]
                                       :seed 7 :reps 50
                                       :healthy-fn #(:healthy %)})
        rec (sweep/capacity-recommendation sum)]
    (testing "baseline is config 1; unhealthy config 2 excluded even with high reward"
      (is (nil? (some #(= 2 (get-in % [:config :size])) (:candidates sum)))))
    (testing "smallest healthy non-inferior config is selected (baseline size 1)"
      (is (= 1 (get-in rec [:recommended :config :size]))))
    (testing "unhealthy baseline is skipped in favor of a healthy tied config"
      (let [sw-h (assoc sw :configs [{:size 1 :healthy false}
                                     {:size 2 :healthy false}
                                     {:size 4 :healthy true}])
            sum-h (sweep/summarize-sweep sw-h {:primary-metric :reward
                                               :metrics [:reward] :seed 7 :reps 50
                                               :healthy-fn #(:healthy %)})]
        (is (= 4 (-> (sweep/capacity-recommendation sum-h)
                     (get-in [:recommended :config :size]))))))
    (testing "smallest-tied breaks by size when multiple non-inferior candidates"
      (let [sw2 (assoc sw :configs [{:size 1 :healthy true} {:size 2 :healthy true}])
            results2 (vec (for [[cfg v] [[{:size 1 :healthy true} 1.0]
                                         [{:size 2 :healthy true} 1.0]]
                                s [1 2 3]]
                            {:config cfg :seed s :metrics {:reward v}
                             :state-bytes 10 :elapsed-ms 1.0}))
            sum2 (sweep/summarize-sweep (assoc sw :configs (:configs sw2) :results results2)
                                        {:primary-metric :reward :metrics [:reward]
                                         :seed 7 :reps 50
                                         :healthy-fn #(:healthy %)})]
        (is (= 1 (-> (sweep/capacity-recommendation sum2)
                     (get-in [:recommended :config :size]))))))))

(deftest entry-health-predicate-rejects-unhealthy-configs
    (let [healthy-tm {:kind :temporal-memory
                      :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
                      :live-cells 100 :used-cells 20 :unused-cells 80
                      :dead-cells 0
                      :connections {:basal {:segments {:synapse-cap-bounded? false}}}}
          unhealthy-tm (-> healthy-tm
                           (assoc :used-cells 95 :unused-cells 5)
                           (assoc-in [:activity :burst-rate] 0.9))
          sw {:schema-version 1 :kind :sweep
              :configs [{:size 1} {:size 2} {:size 4}]
              :seeds [1 2 3]
              :results
              (vec
               (for [[cfg tm v] [[{:size 1} healthy-tm 1.0]
                                 [{:size 2} unhealthy-tm 10.0]
                                 [{:size 4} healthy-tm 1.0]]
                     s [1 2 3]]
                 {:config cfg :seed s :metrics {:reward v}
                  :state-bytes 10 :elapsed-ms 1.0
                  :snapshot (:temporal-memory tm)
                  :snapshots {:temporal-memory tm}}))}
          sum (sweep/summarize-sweep
               sw {:primary-metric :reward :metrics [:reward]
                   :seed 7 :reps 50
                   :entry-healthy-fn
                   #(tel/healthy-snapshots? (:full-snapshots %))
                   }) ]
      (is (false? (get (:healthy sum) (pr-str (sorted-map :size 2)))))
      (is (true? (get (:healthy sum) (pr-str (sorted-map :size 1)))))
      (is (not-any? #(= 2 (get-in % [:config :size])) (:candidates sum)))))

(deftest heterogeneous-metric-keys-and-default-seeds
  (let [results [{:config {:size 1} :seed 1 :metrics {:reward 1.0 :extra 5.0}
                  :state-bytes 10 :elapsed-ms 1.0}
                 {:config {:size 2} :seed 1 :metrics {:reward 2.0}
                  :state-bytes 10 :elapsed-ms 1.0}
                 {:config {:size 1} :seed 2 :metrics {:reward 1.5 :extra 7.0}
                  :state-bytes 10 :elapsed-ms 1.0}
                 {:config {:size 2} :seed 2 :metrics {:reward 2.5}
                  :state-bytes 10 :elapsed-ms 1.0}]
        sw {:schema-version 1 :kind :sweep :configs [{:size 1} {:size 2}]
            :seeds [1 2] :results results}
        opts {:primary-metric :reward :metrics [:reward :extra]
              :seed 7 :reps 50}]
    (testing "a config omitting a metric key does not NPE mean/sd"
      (let [sum (sweep/summarize-sweep sw opts)
            k2 (pr-str (sorted-map :size 2))]
        (is (= 0.0 (get-in sum [:configs k2 :metrics :extra])))
        (is (approx? 2.25 (get-in sum [:configs k2 :mean]) 1e-12))
        (is (= 6.0 (get-in sum [:configs (pr-str (sorted-map :size 1)) :metrics :extra])))))
    (testing "omitted seeds are derived from results, matching explicit seeds"
      (let [explicit (sweep/summarize-sweep sw opts)
            omitted (sweep/summarize-sweep (dissoc sw :seeds) opts)
            pick #(select-keys % [:comparisons :selection-comparisons
                                  :candidates :configs :best-config])]
        (is (= (pick explicit) (pick omitted)))
        (is (seq (:candidates omitted)))
        (is (not (some #(and (= 0.0 (get-in % [:comparison :diff]))
                             (not (get-in % [:comparison :baseline?]))
                             (= [0.0 0.0]
                                [(get-in % [:comparison :ci :lower])
                                 (get-in % [:comparison :ci :upper])]))
                       (:candidates omitted)))
            "derived seeds produce real CIs, not [0,0] bogus non-inferiority")))))

(deftest sweep-report-runs-use-telemetry-kind-for-missing-snapshots
  (let [sp {:schema-version 1 :kind :spatial-pooler
            :config {:columns 16 :input-size 32 :target-active-columns 4}
            :utilization {:never-active 0 :stalled 0 :always-active-rate 0.0}
            :proximal {:columns-at-synapse-cap 0}}
        sw {:schema-version 1 :kind :sweep
            :seeds [1] :configs [{:size 1 :threshold 0}]
            :results [{:config {:size 1 :threshold 0} :seed 1
                       :metrics {:reward 1.0} :state-bytes 10 :elapsed-ms 1.0
                       :telemetry sp}]}
        sum (sweep/summarize-sweep sw {:primary-metric :reward :metrics [:reward]
                                       :seed 7 :reps 20})
        runs (sweep/sweep->report-runs sw sum)]
    (is (= 1 (count runs)))
    (is (contains? (:snapshots (first runs)) :spatial-pooler))
    (is (not (contains? (:snapshots (first runs)) :temporal-memory)))
    (is (contains? (:indicators (first runs)) :spatial-pooler))
    (is (not (contains? (:indicators (first runs)) :temporal-memory)))))

(deftest a-run-with-several-senses-has-the-indicators-of-their-poolers
  (let [space (features/make-space [{:id :field :width 64 :modality :sight}
                                    {:id :level :width 10 :modality :touch}])
        snapshot (tel/spatial-pooler-snapshot (regions/make-regions space {:columns 64 :active 8}))
        report-of (fn [result]
                    (let [sw (sweep/run-sweep {:configs [{:size 1}]
                                               :run-fn (fn [_ _] (assoc result :metrics {:reward 1.0}))})]
                      (first (sweep/sweep->report-runs
                              sw (sweep/summarize-sweep sw {:primary-metric :reward :metrics [:reward]
                                                            :seed 7 :reps 20})))))
        run (report-of {:telemetry snapshot})]
    (is (= #{:sight :touch} (set (keys (get-in run [:indicators :spatial-pooler :senses])))))
    (is (= (select-keys (report-of {:snapshots {:spatial-pooler snapshot}}) [:snapshots :indicators])
           (select-keys run [:snapshots :indicators]))
        "as if the run had said that it is the snapshot of its spatial pooler")))

(deftest sweep-diagnostics-from-episode-rows-flow-into-summary-and-report
  (let [ep-rows (mapv (fn [i]
                        {:reward (double (inc i))
                         :tm-burst-rate 0.2
                         :tm-used-cells 30
                         :tm-unused-cells 70
                         :tm-dead-cells 0
                         :policy-trace-occupancy 0.1
                         :critic-trace-occupancy 0.2
                         :critic-trace-norm 1.0
                         :tm-prediction-accuracy 0.8
                         :action-entropy 0.5})
                      (range 6))
        sw {:schema-version 1 :kind :sweep :seeds [1]
            :configs [{:size 1}]
            :results [{:config {:size 1} :seed 1
                       :metrics {:reward 3.5} :state-bytes 10 :elapsed-ms 1.0
                       :episode-rows ep-rows
                       :snapshots {:temporal-memory {:kind :temporal-memory
                                                     :activity {:burst-rate 0.2}
                                                     :live-cells 100 :used-cells 30
                                                     :unused-cells 70 :dead-cells 0
                                                     :connections {:basal {:segments {:synapse-cap-bounded? false}}}}}}]}
        sum (sweep/summarize-sweep sw {:primary-metric :reward :metrics [:reward]
                                       :seed 7 :reps 20})
        runs (sweep/sweep->report-runs sw sum)
        d (get-in sum [:configs (pr-str (sorted-map :size 1)) :learning-diagnostics])]
    (is (map? d))
    (is (= :learning-diagnostics (:kind d)))
    (is (= :improving (get-in d [:progress :status])))
    (is (map? (:learning-diagnostics (first runs))))
    (is (= 6 (count (get-in (first runs) [:learning-diagnostics :series :reward]))))))

(deftest sweep-pools-multi-seed-episode-rows-by-episode-index
  (let [mk (fn [seed ep reward burst used unused]
             {:seed seed :episode ep :reward (double reward)
              :tm-burst-rate burst :tm-used-cells used
              :tm-unused-cells unused :tm-dead-cells 0
              :tm-prediction-accuracy 0.8 :action-entropy 0.5
              :policy-trace-occupancy 0.2 :critic-trace-occupancy 0.1})
        r1 (mapv (fn [ep] (mk 1 ep (if (< ep 3) 1.0 9.0) 0.1 20 80)) (range 6))
        r2 (mapv (fn [ep] (mk 2 ep 5.0 0.8 80 20)) (range 6))
        tm {:kind :temporal-memory :activity {:burst-rate 0.45}
            :live-cells 100 :used-cells 50 :unused-cells 50 :dead-cells 0
            :connections {:basal {:segments {:synapse-cap-bounded? false}}}}
        sw {:schema-version 1 :kind :sweep :seeds [1 2]
            :configs [{:size 1}]
            :results [{:config {:size 1} :seed 1 :metrics {:reward 5.0}
                       :state-bytes 10 :elapsed-ms 1.0 :episode-rows r1
                       :snapshots {:temporal-memory tm}}
                      {:config {:size 1} :seed 2 :metrics {:reward 5.0}
                       :state-bytes 10 :elapsed-ms 1.0 :episode-rows r2
                       :snapshots {:temporal-memory tm}}]}
        sum (sweep/summarize-sweep sw {:primary-metric :reward :metrics [:reward]
                                       :seed 7 :reps 20})
        v (get-in sum [:configs (pr-str (sorted-map :size 1))])
        d (:learning-diagnostics v)
        run (first (sweep/sweep->report-runs sw sum))]
    (is (= 6 (count (:episode-rows v))))
    (is (= [3.0 3.0 3.0 7.0 7.0 7.0] (mapv :reward (:episode-rows v))))
    (is (= :improving (get-in d [:progress :status])))
    (is (= :headroom (get-in d [:capacity :status])))
    (is (= 6 (get-in d [:capacity :observations])))
    (is (= 6 (get-in run [:learning-diagnostics :progress :n-episodes])))
    (is (= :improving (get-in run [:learning-diagnostics :progress :status])))
    (is (= [3.0 7.0]
           (mapv :mean (get-in run [:learning-diagnostics :progress :blocks]))))))

(deftest sweep-missing-seed-or-metric-uses-common-seeds-only
  (let [tm {:kind :temporal-memory :activity {:burst-rate 0.1 :prediction-accuracy 0.9}
            :live-cells 100 :used-cells 20 :unused-cells 80 :dead-cells 0
            :connections {:basal {:segments {:synapse-cap-bounded? false}}}}
        sw {:schema-version 1 :kind :sweep :seeds [1 2]
            :configs [{:size 1} {:size 2} {:size 3}]
            :results
            [{:config {:size 1} :seed 1 :metrics {:reward 0.0}
              :state-bytes 10 :elapsed-ms 1.0 :snapshots {:temporal-memory tm}}
             {:config {:size 1} :seed 2 :metrics {:reward 0.0}
              :state-bytes 10 :elapsed-ms 1.0 :snapshots {:temporal-memory tm}}
             {:config {:size 2} :seed 1 :metrics {:reward 1.0}
              :state-bytes 10 :elapsed-ms 1.0 :snapshots {:temporal-memory tm}}
             {:config {:size 2} :seed 2 :metrics {}
              :state-bytes 10 :elapsed-ms 1.0 :snapshots {:temporal-memory tm}}
             {:config {:size 3} :seed 1 :metrics {:reward 2.0}
              :state-bytes 10 :elapsed-ms 1.0 :snapshots {:temporal-memory tm}}]}
        sum (sweep/summarize-sweep sw {:primary-metric :reward :metrics [:reward]
                                       :seed 7 :reps 50})
        k2 (pr-str (sorted-map :size 2))
        k3 (pr-str (sorted-map :size 3))
        k1 (pr-str (sorted-map :size 1))
        c2 (get-in sum [:comparisons k2])
        c3 (get-in sum [:comparisons k3])]
    (is (nil? (get-in sum [:configs k2 :per-seed 2 :mean])))
    (is (= 1.0 (:mean (get-in sum [:configs k2 :per-seed 1]))))
    (is (approx? 1.0 (:diff c2) 1e-12)
        "only common seed 1 contributes, not a fake zero diff for seed 2")
    (is (approx? 1.0 (get-in c2 [:ci :lower]) 1e-12))
    (is (approx? 2.0 (:diff c3) 1e-12))
    (is (true? (:baseline? (get-in sum [:comparisons k1]))))
    (is (nil? (get-in sum [:configs k3 :per-seed 2 :mean])))))

(deftest sweep-numeric-values-ignore-nan-and-inf
  (let [sw {:schema-version 1 :kind :sweep :seeds [1 2 3]
            :configs [{:size 1}]
            :results
            [{:config {:size 1} :seed 1 :metrics {:reward 1.0}
              :state-bytes 10 :elapsed-ms 1.0}
             {:config {:size 1} :seed 2 :metrics {:reward Double/NaN}
              :state-bytes 10 :elapsed-ms 1.0}
             {:config {:size 1} :seed 3 :metrics {:reward Double/POSITIVE_INFINITY}
              :state-bytes 10 :elapsed-ms 1.0}]}
        sum (sweep/summarize-sweep sw {:primary-metric :reward :metrics [:reward]
                                       :seed 7 :reps 20})
        v (get-in sum [:configs (pr-str (sorted-map :size 1))])]
    (is (approx? 1.0 (:mean v) 1e-12))
    (is (approx? 0.0 (:sd v) 1e-12))
    (is (nil? (get-in v [:per-seed 2 :mean])))
    (is (nil? (get-in v [:per-seed 3 :mean])))
    (is (= :sweep-summary (:kind sum)))))

(deftest sweep-report-fallback-key-handles-explicit-nil-kind
  (let [tele {:schema-version 1 :kind nil :marker :x}
        sw {:schema-version 1 :kind :sweep :seeds [1]
            :configs [{:size 1}]
            :results [{:config {:size 1} :seed 1 :metrics {:reward 1.0}
                       :state-bytes 10 :elapsed-ms 1.0 :telemetry tele}]}
        sum (sweep/summarize-sweep sw {:primary-metric :reward :metrics [:reward]
                                       :seed 7 :reps 20})
        run (first (sweep/sweep->report-runs sw sum))]
    (is (contains? (:snapshots run) :temporal-memory))
    (is (= tele (get-in run [:snapshots :temporal-memory])))))
