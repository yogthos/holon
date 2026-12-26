(ns holon.agent.episodic-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-test]
            [holon.agent.working-context :as context]
            [holon.store :as store]
            [holon.store.sqlite :as sqlite]))

(defn- sample [overrides]
  (merge {:ep-id "ep-a"
          :level 1 :cell-id 105 :cell-p2 10 :cell-p1 15
          :layout-epoch 2 :regime-epoch 3 :episode-number 4
          :start-tick 100 :end-tick 105 :time-bucket 96
          :state-id [:state :a] :action-or-option [:option :reach :a :b]
          :outcome {:reward/external 2} :need-deltas {:energy 0.25}
          :duration 5.0 :reward 1.0 :damage 0.0 :failure? false
          :surprise 0.5 :salience 2.0
          :repeat-count 1 :recall-count 0 :last-recalled-tick nil
          :cue-sdr (vec (range 70))
          :payload {:portal-exit :a :cause :boundary-crossing}}
         overrides))

(defn- close-after [db f]
  (try (f) (finally (sqlite/close db))))

(defn- with-each-store
  "Calls `f` with an empty store of either kind."
  [f]
  (testing "in memory" (f (episodic/memory-episodic-store)))
  (testing "in SQLite"
    (let [db (sqlite/open ":memory:")]
      (close-after db #(f (episodic/sqlite-episodic-store db))))))

(defn- exercise-roundtrip [s]
  (let [stored (store/append-episodes! s [(sample {})])
        row (first stored)]
    (is (= 1 (count stored)))
    (is (= "ep-a" (:ep-id row)))
    (is (= 64 (count (:cue-sdr row))))
    (is (= (vec (range 64)) (:cue-sdr row)))
    (is (= {:reward/external 2} (:outcome row)))
    (is (= {:energy 0.25} (:need-deltas row)))
    (is (= {:portal-exit :a :cause :boundary-crossing} (:payload row)))
    (is (= [row] (store/query-episodes
                  s {:level 1 :cell-p1 15 :state-id [:state :a]
                     :action-or-option [:option :reach :a :b]
                     :cue-bits [0 63] :since-tick 100 :until-tick 105})))
    (store/update-episode-stats!
     s [{:ep-id "ep-a" :repeat-delta 2 :recall-delta 1 :last-recalled-tick 110}])
    (let [updated (first (store/query-episodes s {:ep-id "ep-a"}))]
      (is (= 3 (:repeat-count updated)))
      (is (= 1 (:recall-count updated)))
      (is (= 110 (:last-recalled-tick updated))))))

(deftest memory-and-sqlite-round-trip-canonical-episodes
  (testing "deterministic sorted-map store"
    (exercise-roundtrip (episodic/memory-episodic-store)))
  (testing "SQLite shares the same API and EDN boundary"
    (let [db (sqlite/open ":memory:")]
      (close-after db #(exercise-roundtrip (episodic/sqlite-episodic-store db))))))

(deftest sqlite-append-and-stat-updates-avoid-full-table-scans
  (let [db (sqlite/open ":memory:")]
    (close-after
     db
     (fn []
       (let [s (episodic/sqlite-episodic-store db)]
         (store/append-episodes! s [(sample {})])
         (with-redefs [holon.agent.episodic/all-sql-rows
                       (fn [& _]
                         (throw (ex-info "full table scan" {})))]
           (store/append-episodes! s [(sample {:ep-id "ep-b" :outcome 2})])
           (store/update-episode-stats! s [{:ep-id "ep-a" :recall-delta 1}]))
         (is (= 2 (count (store/query-episodes s {}))))
         (is (= 1 (:recall-count (first (store/query-episodes s {:ep-id "ep-a"}))))))))))

(deftest near-identical-events-fold-without-losing-evidence
  (let [s (episodic/memory-episodic-store)]
    (store/append-episodes! s [(sample {})])
    (store/append-episodes!
     s [(sample {:ep-id "ep-b" :end-tick 106 :duration 9.0 :reward -0.25
                 :cue-sdr [2 70 71]})])
    (let [rows (store/query-episodes s {})]
      (is (= 1 (count rows)))
      (is (= 2 (:repeat-count (first rows))))
      (is (= 100 (:start-tick (first rows))))
      (is (= 106 (:end-tick (first rows))))
      (is (= 14.0 (:duration (first rows))))
      (is (= 0.75 (:reward (first rows))))
      (is (= 64 (count (:cue-sdr (first rows))))))
    (store/append-episodes! s [(sample {:ep-id "flat" :outcome 1})])
    (is (= 2 (count (store/query-episodes s {}))))))

(deftest queries-are-bounded-and-deterministic
  (let [s (episodic/memory-episodic-store)
        episodes (for [i (range 300)]
                   (sample {:ep-id (str "ep-" i) :end-tick i :start-tick i
                            :time-bucket 0 :outcome i}))]
    (store/append-episodes! s episodes)
    (let [default-rows (store/query-episodes s {})
          capped (store/query-episodes s {:limit 1000})]
      (is (= 32 (count default-rows)))
      (is (= 256 (count capped)))
      (is (= 299 (:end-tick (first default-rows))))
      (is (= (map :ep-id default-rows)
             (map :ep-id (store/query-episodes s {})))))))

(deftest level0-writes-only-salient-realized-sensory-events
  (let [base {:level 0 :tick 8 :state-id :a :action 1
              :active-columns [3 7] :predicted-columns [3 99]
              :interoceptive-bits [11] :cell-id 5 :cell-p2 2 :cell-p1 3}
        quiet (episodic/event->episode base {})
        first-attempt (episodic/event->episode (assoc base :first-attempt? true) {})
        shocking (episodic/event->episode (assoc base :shock? true) {})]
    (is (nil? quiet))
    (is (some? first-attempt))
    (is (some? shocking))
    (is (= [3 7 11] (:cue-sdr first-attempt)))
    (is (not (some #{99} (:cue-sdr first-attempt))))
    (is (= 0 (:time-bucket first-attempt)))
    (is (= 8 (:end-tick first-attempt)))
    (is (= 64 (episodic/time-bucket 65 1)))
    (is (= 256 (episodic/time-bucket 300 2)))
    (is (= 1024 (episodic/time-bucket 2000 3)))))

(deftest pruning-preserves-landmarks-and-rolls-up-pruned-evidence
  (let [s (episodic/memory-episodic-store)
        episodes (for [i (range 6)]
                   (sample {:ep-id (str "fine-" i) :level 0
                            :start-tick i :end-tick i :time-bucket i
                            :salience (double (inc i))
                            :landmark? (= i 0)}))]
    (store/append-episodes! s episodes)
    (let [result (store/prune-episodes!
                  s {:caps {0 3} :now-tick 10 :ttls {0 5.0}})
          fine (store/query-episodes s {:level 0})
          coarse (store/query-episodes s {:level 1})]
      (is (= 3 (count (:deleted result))))
      (is (= 3 (count fine)))
      (is (some #(= "fine-0" (:ep-id %)) fine)
          "an extreme landmark survives age-based eviction")
      (is (= 1 (count coarse)))
      (is (= 3 (get-in (first coarse) [:payload :rolled-up-count])))
      (is (pos? (double (:repeat-count (first coarse))))))))

(deftest default-caps-and-epoch-fallback
  (is (= {0 2000 1 500 2 200} episodic/default-caps))
  (let [s (episodic/memory-episodic-store)]
    (store/append-episodes! s [(sample {})])
    (is (empty? (store/query-episodes s {:layout-epoch 99})))
    (is (= 1 (count (store/query-episodes
                     s {:layout-epoch 99 :state-id [:state :a]
                        :action-or-option [:option :reach :a :b]
                        :epoch-fallback? true}))))
    (store/update-episode-stats!
     s [{:ep-id "ep-a" :layout-epoch 99 :cell-id 106 :cell-p1 16}])
    (let [reindexed (first (store/query-episodes s {:layout-epoch 99}))]
      (is (= 106 (:cell-id reindexed)))
      (is (= 16 (:cell-p1 reindexed)))
      (is (= 1 (:repeat-count reindexed))))))

(deftest the-layout-epoch-asked-for-comes-before-any-other
  (with-each-store
    (fn [s]
      (store/append-episodes! s [(sample {:ep-id "asked for" :layout-epoch 2})
                                 (sample {:ep-id "newer" :layout-epoch 1 :end-tick 205})])
      (doseq [query [{} {:state-id [:state :a]}
                     {:action-or-option [:option :reach :a :b]}
                     {:level 1 :cell-p1 15 :state-id [:state :a] :cue-bits [3]}]
              :let [found (fn [epoch]
                            (map :ep-id (store/query-episodes s (merge query epoch))))]]
        (testing (pr-str query)
          (is (= ["asked for"] (found {:layout-epoch 2 :epoch-fallback? true})))
          (is (= ["newer" "asked for"] (found {:layout-epoch 9 :epoch-fallback? true}))
              "nothing there, so any will do")
          (is (empty? (found {:layout-epoch 9}))
              "unless only that one is wanted")
          (is (empty? (found {:layout-epoch 9 :epoch-fallback? true :since-tick 300}))
              "the rest of the query still holds"))))))

(deftest sqlite-stat-updates-are-atomic
  (let [db (sqlite/open ":memory:")]
    (close-after
     db
     (fn []
       (let [s (episodic/sqlite-episodic-store db)]
         (store/append-episodes! s [(sample {})])
         (is (thrown? Exception
                      (store/update-episode-stats!
                       s [{:ep-id "ep-a" :repeat-delta 5}
                          {:ep-id "ep-a" :recall-delta -1}])))
         (is (= 1 (:repeat-count
                   (first (store/query-episodes s {:ep-id "ep-a"}))))))))))


(deftest hierarchy-stage-persists-events-without-snapshot-handles
  (let [[c _ _ _] ((var-get (resolve 'holon.agent.hierarchy-test/attached)))
        step-data (var-get (resolve 'holon.agent.hierarchy-test/step-data))
        s (episodic/memory-episodic-store)
        c1 (h/step c (assoc (step-data :a1 :a1 0.0 {} []) :episodic-store s))
        c2 (h/step c1 (assoc (step-data :a1 :a2 0.0 {} []) :episodic-store s))
        c3 (h/step c2 (assoc (step-data :a2 :b1 0.5 {} []) :episodic-store s))
        rows (store/query-episodes s {:level 1})]
    (is (= 1 (count rows)))
    (is (= :option-terminated (get-in (first rows) [:payload :kind])))
    (is (= 0.5 (:reward (first rows))))
    (is (= [:option :reach] (take 2 (:action-or-option (first rows)))))
    (is (not (contains? (h/snapshot c3) :episodic-store)))))

(deftest sqlite-pruning-matches-memory-lifecycle
  (let [db (sqlite/open ":memory:")]
    (close-after
     db
     (fn []
       (let [s (episodic/sqlite-episodic-store db)]
         (store/append-episodes!
          s (for [i (range 4)]
              (sample {:ep-id (str "sql-fine-" i) :level 0
                       :start-tick i :end-tick i :time-bucket i
                       :salience (double (inc i))})))
         (store/prune-episodes! s {:caps {0 2} :now-tick 10})
         (is (= 2 (count (store/query-episodes s {:level 0}))))
         (is (= 1 (count (store/query-episodes s {:level 1})))))))))

(deftest a-rollup-says-only-what-was-seen
  (let [s (episodic/memory-episodic-store)
        row (fn [i to outcome]
              (sample {:ep-id (str "e" i) :level 0 :start-tick i :end-tick i
                       :time-bucket i :salience 1.0 :outcome outcome
                       :duration 1.0 :damage 2.0 :repeat-count 1 :landmark? false
                       :payload (if to {:to-micro to} {})}))]
    (store/append-episodes! s [(row 0 :b 1) (row 1 :b 1) (row 2 :c 0) (row 3 nil 0)
                               (assoc (row 9 :b 1) :salience 9.0)])
    (store/prune-episodes! s {:caps {0 1} :now-tick 10})
    (let [rows (store/query-episodes s {:level 1})
          {:keys [transitions outcomes durations risks]}
          (:overlays (context/rebuild-overlay rows))]
      (is (= [{:b 2.0 :c 1.0}] (vals transitions)) "no step back to where it started")
      (is (= [{1 2.0 0 2.0}] (vals outcomes)))
      (is (= [1.0] (map :mean (vals durations))) "four steps of one tick each")
      (is (= [8.0] (map :damage (vals risks)))))))

(deftest a-pruned-episode-needs-no-statistics
  (doseq [s [(episodic/memory-episodic-store)]]
    (store/append-episodes! s [(sample {})])
    (is (= ["ep-a"] (map :ep-id (store/update-episode-stats!
                                 s [{:ep-id "gone" :recall-delta 1}
                                    {:ep-id "ep-a" :recall-delta 1}]))))
    (is (= 1 (:recall-count (first (store/query-episodes s {:ep-id "ep-a"})))))))
