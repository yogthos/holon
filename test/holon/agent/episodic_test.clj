(ns holon.agent.episodic-test
  (:require [clojure.java.io :as io]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-test]
            [holon.agent.working-context :as context]
            [holon.rng :as rng]
            [holon.store :as store]
            [holon.store.sqlite :as sqlite]
            [jdbc.core :as jdbc]))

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

(defn- scans
  "The statements run by `f` for which SQLite looks at every row of a table."
  [conn f]
  (let [run (atom {})
        watched (fn [run-statement]
                  (fn [conn statement & opts]
                    (when (vector? statement)
                      (swap! run assoc (first statement) (rest statement)))
                    (apply run-statement conn statement opts)))]
    (with-redefs [jdbc/fetch (watched jdbc/fetch)
                  jdbc/execute! (watched jdbc/execute!)]
      (f))
    (vec (for [[sql params] @run
               :let [plan (jdbc/fetch conn (into [(str "explain query plan " sql)]
                                                 params))]
               :when (some #(re-find #"SCAN" (:detail %)) plan)]
           sql))))

(deftest no-table-is-scanned-to-write-an-episode
  (let [path (str (java.io.File/createTempFile "holon-episodic-index-test" ".db"))
        opened (fn [f]
                 (let [{:keys [conn] :as db} (sqlite/open path)]
                   (close-after db #(f conn (episodic/sqlite-episodic-store db)))))
        write! (fn [s]
                 (store/append-episodes! s [(sample {:ep-id "ep-b" :outcome 2})])
                 (store/update-episode-stats! s [{:ep-id "ep-a" :recall-delta 1}]))]
    (try
      (opened
       (fn [conn s]
         (store/append-episodes! s [(sample {})])
         (is (= [] (scans conn #(write! s))) "in a new database")
         (testing "one that was made before there was an index for it"
           (doseq [{:keys [name]}
                   (jdbc/fetch conn ["select name from sqlite_master where type = 'index' and tbl_name = 'episodic_cue_bits' and sql is not null"])]
             (jdbc/execute! conn (str "drop index " name)))
           (is (= ["delete from episodic_cue_bits where ep_id = ?"]
                  (scans conn #(write! s)))))))
      (opened
       (fn [conn s]
         (is (= [] (scans conn #(write! s))) "has it when it was opened again")
         (is (= #{"ep-a" "ep-b"}
                (set (map :ep-id (store/query-episodes s {:cue-bits [0 63]}))))
             "and what was in it")))
      (finally
        (doseq [suffix ["" "-wal" "-shm"]]
          (io/delete-file (str path suffix) true))))))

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

(defn- answer
  "The IDs that `query` finds in `s`, and how many candidates were looked at."
  [s query]
  (let [{:keys [rows scanned]} (store/query-episodes-accounted s query)]
    [(mapv :ep-id rows) scanned]))

(deftest each-store-looks-at-the-newest-candidates-first-and-counts-them
  (with-each-store
    (fn [s]
      ;; one episode in each of the cells 1 and 2 at ticks 1 to 6, salient at the
      ;; even ones, and one that has neither cell nor state
      (store/append-episodes!
       s (cons (sample {:ep-id "nowhere" :cell-id nil :state-id nil :cue-sdr []
                        :start-tick 0 :end-tick 0})
               (for [tick (range 1 7) cell [1 2]]
                 (sample {:ep-id (str cell "-" tick) :cell-id cell :cue-sdr [cell 9]
                          :start-tick tick :end-tick tick :time-bucket tick
                          :salience (if (even? tick) 2.0 0.0)}))))
      (testing "what is not fit for the query is counted"
        (is (= [["1-6" "1-4"] 3] (answer s {:cell-id 1 :min-salience 1.0 :limit 2}))
            "tick 5 is not salient")
        (is (= [["1-6" "1-5"] 3] (answer s {:cell-id 1 :since-tick 5}))
            "tick 4 is too early, and so are all after it")
        (is (= [["1-6"] 2] (answer s {:cell-id 1 :min-salience 1.0 :scan-limit 2}))))
      (testing "what happened later is no candidate"
        (is (= [["1-4"] 1] (answer s {:cell-id 1 :until-tick 4 :limit 1})))
        (is (= [["1-4" "1-3" "1-2" "1-1"] 4] (answer s {:cell-id 1 :until-tick 4 :scan-limit 4}))))
      (testing "what lacks a field or a cue bit is no candidate"
        (is (= [["2-6" "2-5"] 2] (answer s {:cue-bits [2 9] :limit 2})))
        (is (= [["2-6"] 1] (answer s {:level 1 :cell-id 2 :cue-bits [2] :scan-limit 1})))
        (is (= [[] 0] (answer s {:cell-id 2 :cue-bits [1]}))))
      (testing "nil asks for what has none"
        (is (= [["nowhere"] 1] (answer s {:cell-id nil})))
        (is (= [["nowhere"] 1] (answer s {:state-id nil :level 1})))
        (is (= [[] 0] (answer s {:action-or-option nil})))
        (is (= [[] 0] (answer s {:layout-epoch nil}))))
      (testing "both questions of a fallback count, and share one scan limit"
        (let [query {:cell-id 1 :layout-epoch 2 :epoch-fallback? true :min-salience 3.0}]
          (is (= [[] 12] (answer s query)))
          (is (= [[] 8] (answer s (assoc query :scan-limit 8))))
          (is (= [[] 6] (answer s (assoc query :scan-limit 6)))))))))

(deftest however-much-happened-since-the-past-is-found
  (with-each-store
    (fn [s]
      (store/append-episodes! s (for [tick (range 300)]
                                  (sample {:ep-id (str tick) :start-tick tick :end-tick tick :time-bucket tick
                                           :cell-id 3 :state-id :here :cue-sdr [7]})))
      (doseq [query [{:state-id :here} {:level 1 :cell-id 3} {:cue-bits [7]} {}]]
        (is (= [["2" "1" "0"] 3] (answer s (assoc query :until-tick 2 :scan-limit 256))))))))

(deftest a-look-is-found-however-many-features-it-has
  (with-each-store
    (fn [s]
      (let [look (fn [n] (vec (for [i (range n)] (+ (* 1000 n) i))))
            sizes [1 63 64 65 200]
            found (fn [bits] (map :ep-id (store/query-episodes s {:cue-bits bits})))]
        (store/append-episodes! s (for [n sizes] (sample {:ep-id (str n) :state-id n :cue-sdr (look n)})))
        (doseq [n sizes]
          (testing (str n " features")
            (is (= [(str n)] (found (look n))))
            (is (= [(str n)] (found (reverse (look n)))))
            (is (= [] (found (cons 0 (look n)))) "one more, that it didn't have")))))))

(deftest the-stores-give-the-same-answers
  (let [r (rng/make-rng 7)
        pick (fn [xs] (nth xs (rng/next-int! r (count xs))))
        cells [nil 5 6 7]
        names [nil :a [:state :b] {:x 1 :y 2} "text" 3]
        episodes (for [i (range 80)]
                   {:ep-id (str "ep-" i) :level (pick [0 1 2]) :cell-id (pick cells)
                    :cell-p2 (pick cells) :cell-p1 (pick cells) :layout-epoch (pick [0 1 2])
                    :regime-epoch (pick [0 1]) :episode-number i
                    :end-tick (rng/next-int! r 40) :state-id (pick names)
                    :action-or-option (pick names) :salience (double (rng/next-int! r 4))
                    :cue-sdr (rng/sample-indices r 6 (inc (rng/next-int! r 3)))})
        choices {:level [0 1 2] :cell-id cells :cell-p2 cells :cell-p1 cells
                 :layout-epoch [0 1 2 9] :regime-epoch [0 1 9] :state-id (conj names :gone)
                 :action-or-option (conj names :gone) :since-tick [0 10 30]
                 :until-tick [10 30 40] :min-salience [0.0 1.0 3.0] :cue-bits [[] [0] [3 1]]
                 :limit [1 3 300] :scan-limit [1 4 300] :epoch-fallback? [true false]}
        queries (vec (repeatedly
                      600 (fn []
                            (into {} (map (fn [i] (let [k (nth (vec (keys choices)) i)]
                                                    [k (pick (choices k))])))
                                  (rng/sample-indices r (count choices) (rng/next-int! r 6))))))
        db (sqlite/open ":memory:")]
    (close-after
     db
     (fn []
       (let [stores [(episodic/memory-episodic-store) (episodic/sqlite-episodic-store db)]]
         (doseq [s stores] (store/append-episodes! s episodes))
         (is (< 200 (count (filter #(seq (first (answer (first stores) %))) queries)))
             "most questions have an answer")
         (is (= [] (take 3 (remove (fn [query]
                                     (apply = (map #(store/query-episodes-accounted % query)
                                                   stores)))
                                   queries)))))))))

(deftest equal-values-are-found-and-folded-however-they-were-put-together
  (with-each-store
    (fn [s]
      (store/append-episodes!
       s [(sample {:ep-id "a" :state-id {:x 1 :y 2} :payload {:to-micro :b :cause :step}
                   :need-deltas {:energy 0.25 :warmth 0.5}})])
      (is (= ["a"] (map :ep-id (store/query-episodes s {:state-id {:y 2 :x 1}}))))
      (store/append-episodes!
       s [(sample {:ep-id "b" :state-id {:y 2 :x 1} :payload {:cause :step :to-micro :b}
                   :need-deltas {:warmth 0.5 :energy 0.25}})])
      (is (= [["a" 2]] (map (juxt :ep-id :repeat-count) (store/query-episodes s {})))
          "the same event twice"))))

(deftest the-stores-keep-the-same-episodes
  (dotimes [seed 3]
    (let [r (rng/make-rng seed)
          pick (fn [xs] (nth xs (rng/next-int! r (count xs))))
          db (sqlite/open ":memory:")
          stores [(episodic/memory-episodic-store) (episodic/sqlite-episodic-store db)]]
      (close-after
       db
       (fn []
         (dotimes [round 5]
           (let [now (* 20 (inc round))
                 episodes (vec (for [i (range 12)]
                                 {:ep-id (str (rng/next-int! r 1000) "-" round "-" i)
                                  :level (pick [0 0 1]) :cell-id 1 :cell-p1 (pick [1 2]) :cell-p2 1
                                  :end-tick (- now (rng/next-int! r 20)) :episode-number (pick [0 1])
                                  :state-id (pick [:a :b]) :action-or-option (pick [0 1])
                                  :outcome (pick [0 1]) :reward (rng/next-double! r)
                                  :salience (rng/next-double! r)
                                  :need-deltas (pick [{} {:energy 0.1 :warmth 0.7}])
                                  :cue-sdr (rng/sample-indices r 90 40)
                                  :payload (pick [{} {:to-micro :a} {:to-micro :b}])}))
                 updates (for [{:keys [ep-id]} (take 4 episodes)]
                           {:ep-id ep-id :recall-delta 1 :salience (rng/next-double! r)})
                 opts {:caps {0 (pick [3 6]) 1 (pick [3 6]) 2 5} :now-tick now}]
             (doseq [[what f] [["appended" #(store/append-episodes! % episodes)]
                               ["updated" #(store/update-episode-stats! % updates)]
                               ["pruned" #(store/prune-episodes! % opts)]
                               ["kept" #(store/query-episodes % {:limit 256})]]]
               (is (apply = (map f stores)) (str what " in round " round " of " seed))))))))))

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

(deftest an-option-of-any-level-leads-from-one-state-to-another
  (let [[c _ a-bid b-bid] ((var-get (resolve 'holon.agent.hierarchy-test/attached)))
        super-partition (var-get (resolve 'holon.agent.hierarchy-test/super-partition))
        step-data (var-get (resolve 'holon.agent.hierarchy-test/step-data))
        s (episodic/memory-episodic-store)
        c (h/attach-partition c (super-partition a-bid b-bid)
                              {:current-micro a-bid :config (:config c)})
        end (reduce (fn [c [from to look shock?]]
                      (h/step c (assoc (step-data from to 0.0 {} []) :episodic-store s
                                       :active-columns [look] :shock? shock?)))
                    c
                    ;; only with the first step does level 1 choose an option
                    [[:a1 :a1 1] [:a1 :a2 2] [:a2 :b1 3]
                     [:b1 :b2 4] [:b2 :b2 5 true] [:b2 :b1 6 true]])
        kept (fn [level]
               (for [{:keys [start-tick end-tick state-id cue-sdr payload]}
                     (sort-by :end-tick (store/query-episodes s {:level level}))]
                 [start-tick state-id cue-sdr end-tick (:to-micro payload) (:cause payload)]))]
    (is (= 3 (count (:levels end))))
    (is (= [[2 :a1 [2] 3 :b1 :boundary-crossing]
            [4 :b1 [4] 5 :b2 :shock]
            [6 :b2 [6] 6 :b1 :shock]]
           (kept 1)))
    (is (= [[1 :a1 [1] 3 :b1 :boundary-crossing]
            [4 :b1 [4] 5 :b2 :shock]
            [6 :b2 [6] 6 :b1 :shock]]
           (kept 2)))
    (is (= end (h/restore (h/snapshot end))))))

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
