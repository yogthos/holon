(ns holon.agent.episodic
  "Bounded generic episodic persistence over realized state/action/outcome
  events. Memory and SQLite implementations share canonical folding, bounded
  deterministic queries, statistics updates, and TTL/landmark pruning."
  (:require [clojure.string :as str]
            [db.jdbc]
            [holon.canonical :as canon]
            [holon.store :as store]
            [jdbc.core :as jdbc]))

(set! *unchecked-math* true)

(def default-caps {0 2000 1 500 2 200})
(def default-ttls {0 1024.0 1 4096.0 2 16384.0})
(def rollup-widths [16 64 256 1024])
(def max-cue-bits 64)
(def max-query-rows 256)
(def default-query-rows 32)

(defn- fail! [message data]
  (throw (ex-info message (assoc data :error :invalid-episode))))

(defn- integer-at-least [value minimum field]
  (when-not (and (integer? value) (>= (long value) (long minimum)))
    (fail! "episode field must be an integer above its minimum"
           {:field field :value value :minimum minimum}))
  (long value))

(defn- finite-number [value field]
  (when-not (and (number? value) (canon/finite-number? value))
    (fail! "episode field must be finite numeric" {:field field :value value}))
  (double value))

(defn- optional-cell [value field]
  (when (some? value) (integer-at-least value Long/MIN_VALUE field)))

(defn- canonical-cue [values]
  (vec (take max-cue-bits
             (sort (distinct (map #(integer-at-least % 0 :cue-bit)
                                  (or values [])))))))

(defn time-bucket
  "Fixed geometric raw-tick bucket for a hierarchy level."
  [tick level]
  (let [tick (integer-at-least tick 0 :tick)
        width (nth rollup-widths (min 3 (max 0 (long level))))]
    (* (long width) (quot tick (long width)))))

(defn- generated-ep-id [row]
  (str "ep-" (canon/sha256 (canon/canonical-edn row))))

(defn normalize-episode
  "Validate and canonicalize one episode, generating a stable ID when absent."
  [episode]
  (when-not (map? episode) (fail! "episode must be a map" {:episode episode}))
  (let [level (integer-at-least (:level episode 0) 0 :level)
        end-tick (integer-at-least (or (:end-tick episode) (:tick episode))
                                   0 :end-tick)
        start-tick (integer-at-least (or (:start-tick episode) end-tick)
                                     0 :start-tick)
        _ (when (> start-tick end-tick)
            (fail! "episode start tick follows end tick"
                   {:start-tick start-tick :end-tick end-tick}))
        base {:level level
              :cell-id (optional-cell (:cell-id episode) :cell-id)
              :cell-p2 (optional-cell (:cell-p2 episode) :cell-p2)
              :cell-p1 (optional-cell (:cell-p1 episode) :cell-p1)
              :layout-epoch (integer-at-least (:layout-epoch episode 0) 0 :layout-epoch)
              :regime-epoch (integer-at-least (:regime-epoch episode 0) 0 :regime-epoch)
              :episode-number (integer-at-least
                               (or (:episode-number episode) (:episode episode) 0)
                               0 :episode-number)
              :start-tick start-tick :end-tick end-tick
              :time-bucket (integer-at-least
                            (or (:time-bucket episode) (time-bucket end-tick level))
                            0 :time-bucket)
              :state-id (:state-id episode)
              :action-or-option (or (:action-or-option episode)
                                    (:option episode) (:action episode))
              :outcome (:outcome episode)
              :need-deltas (or (:need-deltas episode) {})
              :duration (finite-number (:duration episode 1.0) :duration)
              :reward (finite-number (:reward episode 0.0) :reward)
              :damage (finite-number (:damage episode 0.0) :damage)
              :failure? (boolean (:failure? episode))
              :surprise (finite-number (:surprise episode 0.0) :surprise)
              :salience (finite-number (:salience episode 0.0) :salience)
              :repeat-count (integer-at-least (:repeat-count episode 1) 1 :repeat-count)
              :recall-count (integer-at-least (:recall-count episode 0) 0 :recall-count)
              :last-recalled-tick (:last-recalled-tick episode)
              :cue-sdr (canonical-cue (:cue-sdr episode))
              :payload (or (:payload episode) {})
              :landmark? (boolean (:landmark? episode))}]
    (when (some? (:last-recalled-tick base))
      (integer-at-least (:last-recalled-tick base) 0 :last-recalled-tick))
    (assoc base :ep-id (or (:ep-id episode) (generated-ep-id base)))))

(def ^:private fold-fields
  [:level :cell-id :cell-p2 :cell-p1 :layout-epoch :regime-epoch
   :episode-number :time-bucket :state-id :action-or-option :outcome
   :need-deltas :failure? :payload :landmark?])

(defn- fold-key [row]
  (select-keys row fold-fields))

(defn- merge-cues [a b]
  (canonical-cue (concat a b)))

(defn- fold-episode [old new]
  (-> old
      (assoc :start-tick (min (long (:start-tick old)) (long (:start-tick new)))
             :end-tick (max (long (:end-tick old)) (long (:end-tick new)))
             :duration (+ (double (:duration old)) (double (:duration new)))
             :reward (+ (double (:reward old)) (double (:reward new)))
             :damage (+ (double (:damage old)) (double (:damage new)))
             :surprise (max (double (:surprise old)) (double (:surprise new)))
             :salience (max (double (:salience old)) (double (:salience new)))
             :repeat-count (+ (long (:repeat-count old)) (long (:repeat-count new)))
             :recall-count (+ (long (:recall-count old)) (long (:recall-count new)))
             :last-recalled-tick (when-let [ticks (seq (keep :last-recalled-tick [old new]))]
                                   (reduce max ticks))
             :cue-sdr (merge-cues (:cue-sdr old) (:cue-sdr new))
             :landmark? (or (:landmark? old) (:landmark? new)))))

(defn- append-rows [rows episodes]
  (reduce
   (fn [{:keys [rows by-fold stored] :as acc} episode]
     (let [row (normalize-episode episode)
           fk (fold-key row)
           existing-id (get by-fold fk)]
       (if-let [existing (get rows existing-id)]
         (let [folded (fold-episode existing row)]
           {:rows (assoc rows existing-id folded)
            :by-fold by-fold
            :stored (assoc stored existing-id folded)})
         (do
           (when-let [conflict (get rows (:ep-id row))]
             (fail! "episode ID already identifies a different event"
                    {:ep-id (:ep-id row) :existing conflict :episode row}))
           {:rows (assoc rows (:ep-id row) row)
            :by-fold (assoc by-fold fk (:ep-id row))
            :stored (assoc stored (:ep-id row) row)}))))
   {:rows (into (sorted-map) (map (juxt :ep-id identity) rows))
    :by-fold (into {} (map (fn [row] [(fold-key row) (:ep-id row)]) rows))
    :stored {}}
   episodes))

(defn- matches? [row query]
  (let [fallback? (and (:epoch-fallback? query)
                       (or (contains? query :state-id)
                           (contains? query :action-or-option)))
        exact-or (fn [k] (if (contains? query k)
                           (= (get row k) (get query k))
                           true))]
    (and (every? #(not (false? %))
                 [(when-let [v (:ep-id query)] (= v (:ep-id row)))
                  (when-let [v (:level query)] (= (long v) (long (:level row))))
                  (exact-or :cell-id) (exact-or :cell-p2) (exact-or :cell-p1)
                  (when (and (contains? query :layout-epoch) (not fallback?))
                    (= (:layout-epoch query) (:layout-epoch row)))
                  (when (contains? query :regime-epoch)
                    (= (:regime-epoch query) (:regime-epoch row)))
                  (exact-or :state-id) (exact-or :action-or-option)
                  (when-let [v (:since-tick query)] (>= (long (:end-tick row)) (long v)))
                  (when-let [v (:until-tick query)] (<= (long (:end-tick row)) (long v)))
                  (when-let [v (:min-salience query)]
                    (>= (double (:salience row)) (double v)))])
         (every? (set (:cue-sdr row)) (:cue-bits query [])))))

(defn- query-limit [query]
  (min max-query-rows
       (integer-at-least (:limit query default-query-rows) 1 :limit)))

(defn- row-order-key [row]
  [(- (long (:end-tick row))) (str (:ep-id row))])

(def ^:private indexed-fields
  [:ep-id :level :cell-id :cell-p2 :cell-p1 :layout-epoch :regime-epoch
   :state-id :action-or-option])

(defn- replace-memory-row [state row]
  (let [ep-id (:ep-id row)
        old (get-in state [:rows ep-id])
        order-key (row-order-key row)
        state (if old
                (reduce (fn [s field]
                          (update-in s [:indexes field (get old field)]
                                     dissoc (row-order-key old)))
                        (update state :order dissoc (row-order-key old))
                        indexed-fields)
                state)]
    (reduce (fn [s field]
              (update-in s [:indexes field (get row field)]
                         (fnil assoc (sorted-map)) order-key ep-id))
            (-> state
                (assoc-in [:rows ep-id] row)
                (assoc-in [:order order-key] ep-id))
            indexed-fields)))

(defn- memory-state [rows]
  (reduce replace-memory-row
          {:rows (sorted-map) :order (sorted-map) :indexes {}}
          rows))

(defn- scan-limit [query]
  (when (contains? query :scan-limit)
    (min max-query-rows
         (integer-at-least (:scan-limit query) 1 :scan-limit))))

(defn- query-index-fields [query]
  (let [fallback? (and (:epoch-fallback? query)
                       (or (contains? query :state-id)
                           (contains? query :action-or-option)))]
    (cond-> []
      (:ep-id query) (conj :ep-id)
      (some? (:level query)) (conj :level)
      (contains? query :cell-id) (conj :cell-id)
      (contains? query :cell-p2) (conj :cell-p2)
      (contains? query :cell-p1) (conj :cell-p1)
      (and (contains? query :layout-epoch) (not fallback?)) (conj :layout-epoch)
      (contains? query :regime-epoch) (conj :regime-epoch)
      (contains? query :state-id) (conj :state-id)
      (contains? query :action-or-option) (conj :action-or-option))))

(defn- query-candidates [state query]
  (let [fields (query-index-fields query)
        order (if (seq fields)
                (->> fields
                     (map #(get-in state [:indexes % (get query %)] (sorted-map)))
                     (apply min-key count))
                (:order state))]
    (keep (:rows state) (vals order))))

(defn- query-rows [state query]
  (let [limit (query-limit query)
        scan-limit (scan-limit query)
        since (:since-tick query)]
    (loop [candidates (seq (query-candidates state query)) rows [] scanned 0]
      (if (or (empty? candidates)
              (= limit (count rows))
              (and scan-limit (= scan-limit scanned)))
        {:rows rows :scanned scanned}
        (let [row (first candidates)]
          (if (and since (< (long (:end-tick row)) (long since)))
            {:rows rows :scanned (inc scanned)}
            (let [rows (if (matches? row query) (conj rows row) rows)]
              (recur (next candidates) rows (inc scanned)))))))))

(defn- nonneg-delta [update k]
  (integer-at-least (get update k 0) 0 k))

(defn- update-rows [rows updates]
  (let [updates (vec updates)
        ;; an episode may have been pruned while someone still works with it
        updates (filterv #(contains? rows (:ep-id %)) updates)
        updated (mapv (fn [patch]
                        (let [old (get rows (:ep-id patch))]
                          (cond-> old
                            (contains? patch :repeat-delta)
                            (update :repeat-count + (nonneg-delta patch :repeat-delta))
                            (contains? patch :recall-delta)
                            (update :recall-count + (nonneg-delta patch :recall-delta))
                            (contains? patch :last-recalled-tick)
                            (assoc :last-recalled-tick
                                   (integer-at-least (:last-recalled-tick patch)
                                                     0 :last-recalled-tick))
                            (contains? patch :salience)
                            (assoc :salience (finite-number (:salience patch) :salience))
                            (contains? patch :cell-id)
                            (assoc :cell-id (optional-cell (:cell-id patch) :cell-id))
                            (contains? patch :cell-p2)
                            (assoc :cell-p2 (optional-cell (:cell-p2 patch) :cell-p2))
                            (contains? patch :cell-p1)
                            (assoc :cell-p1 (optional-cell (:cell-p1 patch) :cell-p1))
                            (contains? patch :layout-epoch)
                            (assoc :layout-epoch
                                   (integer-at-least (:layout-epoch patch)
                                                     0 :layout-epoch)))))
                      updates)]
    {:rows (into rows (map (juxt :ep-id identity) updated)) :updated updated}))

(defn- eviction-score [now ttl row]
  (let [age (max 0 (- (long now) (long (:end-tick row))))]
    (* (double (:salience row))
       (Math/exp (- (/ (double age) (double ttl)))))))

(defn- prune-group [rows {:keys [now ttls]} [group-cap rows]]
  (let [[level _] group-cap
        cap (second group-cap)
        ttl (get ttls (min 2 (long level)) (get default-ttls 2))]
    (if (<= (count rows) cap)
      {:keep rows :delete []}
      (let [ordered (sort-by (fn [row]
                               [(if (:landmark? row) 0 1)
                                (- (eviction-score now ttl row))
                                (- (long (:end-tick row))) (str (:ep-id row))])
                             rows)
            keep-set (set (map :ep-id (take cap ordered)))]
        {:keep (filter #(contains? keep-set (:ep-id %)) rows)
         :delete (remove #(contains? keep-set (:ep-id %)) rows)}))))

(def ^:private followed-by
  "What tells where an episode led to, and who gave the states their names."
  [:to-micro :next-state-id :to-basin :portal-exit :named-by])

(defn- rollup-row [level rows]
  (let [new-level (inc (long level))
        end-tick (reduce max (map :end-tick rows))
        base {:level new-level
              :cell-id (:cell-p1 (first rows))
              :cell-p2 (:cell-p2 (first rows))
              :cell-p1 (:cell-p2 (first rows))
              :layout-epoch (reduce max (map :layout-epoch rows))
              :regime-epoch (reduce max (map :regime-epoch rows))
              :episode-number (reduce max (map :episode-number rows))
              :start-tick (reduce min (map :start-tick rows))
              :end-tick end-tick
              :state-id (:state-id (first rows))
              :action-or-option (:action-or-option (first rows))
              :outcome (when (apply = (map :outcome rows)) (:outcome (first rows)))
              :need-deltas (apply merge-with + (map :need-deltas rows))
              :duration (reduce + 0.0 (map :duration rows))
              :reward (reduce + 0.0 (map :reward rows))
              :damage (reduce + 0.0 (map :damage rows))
              :failure? (boolean (some :failure? rows))
              :surprise (reduce max 0.0 (map :surprise rows))
              :salience (reduce max 0.0 (map :salience rows))
              :repeat-count (reduce + 0 (map :repeat-count rows))
              :recall-count (reduce + 0 (map :recall-count rows))
              :last-recalled-tick (when-let [ticks (seq (keep :last-recalled-tick rows))]
                                    (reduce max ticks))
              :cue-sdr (reduce merge-cues [] (map :cue-sdr rows))
              :payload (merge (select-keys (:payload (first rows)) followed-by)
                              {:rolled-up-count (count rows)
                               :source-ep-ids (mapv :ep-id rows)})
              :landmark? (boolean (some :landmark? rows))}]
    (normalize-episode base)))

(defn- prune-rows [rows opts]
  (let [caps (merge default-caps (:caps opts {}))
        now (long (:now-tick opts (reduce max 0 (map :end-tick rows))))
        ttls (merge default-ttls (:ttls opts {}))
        groups (group-by (fn [row]
                           [(:level row) (:cell-p1 row)
                            (get caps (min 2 (long (:level row))) 200)]) rows)
        pruned (reduce (fn [acc [[level cell _ :as group] group-rows]]
                         (let [group-cap [level (get caps (min 2 (long level)) 200)]
                               result (prune-group group-rows {:now now :ttls ttls}
                                                   [group-cap group-rows])]
                           (-> acc
                               (update :keep into (:keep result))
                               (update :delete into (:delete result)))))
                       {:keep [] :delete []} groups)
        deleted (:delete pruned)
        rollups (vec (mapcat (fn [[level level-rows]]
                               (when (< (long level) 2)
                                 (map #(rollup-row level %)
                                      (vals (group-by (fn [row]
                                                        [(:state-id row)
                                                         (:action-or-option row)
                                                         (:outcome row)
                                                         (select-keys (:payload row) followed-by)
                                                         (:cell-p1 row) (:cell-p2 row)])
                                                      level-rows)))))
                             (group-by :level deleted)))
        kept-rows (into (sorted-map) (map (juxt :ep-id identity) (:keep pruned)))
        appended (append-rows (vals kept-rows) rollups)]
    {:rows (:rows appended)
     :deleted (mapv :ep-id deleted)
     :rolled-up (vals (:stored appended))}))

(defn memory-episodic-store
  "Deterministic in-memory EpisodicStore backed by episode and recency indexes."
  []
  (let [state (atom (memory-state []))]
    (reify store/EpisodicStore
      (append-episodes! [_ episodes]
        (let [result (atom nil)]
          (swap! state
                 (fn [current]
                   (let [r (append-rows (vals (:rows current)) episodes)]
                     (reset! result (:stored r))
                     (reduce replace-memory-row current (vals (:stored r))))))
          (vec (vals @result))))
      (query-episodes [_ query]
        (:rows (query-rows @state (or query {}))))
      (update-episode-stats! [_ updates]
        (let [result (atom nil)]
          (swap! state
                 (fn [current]
                   (let [r (update-rows (:rows current) updates)]
                     (reset! result (:updated r))
                     (reduce replace-memory-row current (:updated r)))))
          @result))
      (prune-episodes! [_ opts]
        (let [result (atom nil)]
          (swap! state
                 (fn [current]
                   (let [r (prune-rows (vals (:rows current)) (or opts {}))]
                     (reset! result r)
                     (memory-state (vals (:rows r))))))
          (select-keys @result [:deleted :rolled-up])))
      store/EpisodicQueryAccounting
      (query-episodes-accounted [_ query]
        (query-rows @state (or query {}))))))

(defn- salient-level0? [event opts]
  (let [threshold (fn [k default] (double (get opts k default)))]
    (boolean
     (or (:shock? event) (:first-attempt? event)
         (not= 0.0 (double (:reward event 0.0)))
         (not= 0.0 (double (:damage event 0.0)))
         (some #(not (zero? (double %))) (filter number? (vals (:need-deltas event {}))))
         (> (double (:excess-free-energy event 0.0))
            (threshold :excess-free-energy-threshold 0.25))
         (> (double (or (:novelty event) (:novelty-mass event) 0.0))
            (threshold :novelty-threshold 0.5))
         (> (double (:burst-rate event 0.0)) (threshold :burst-rate-threshold 0.5))))))

(defn event->episode
  "Canonical compact episode from an event. Level 0 admits only salient
  exceptions; cues contain realized SP/interoceptive bits only. With
  :tick-offset the event was timed by a clock that lags by that much.
  :named-by tells in which run the states got their names."
  [event opts]
  (let [level (long (:level event 0))
        kind (:kind event)]
    (when (and (or (pos? level) (salient-level0? event opts))
               (or (zero? level) (nil? kind)
                   (contains? #{:option-terminated :option-interrupted} kind)))
      (let [frame (:frame event {})
            offset (long (:tick-offset opts 0))
            tick (max 0 (+ offset (long (or (:end-tick event) (:tick event) 0))))
            start (min tick (max 0 (if-let [t (or (:start-tick event) (:sojourn-start-tick event))]
                                     (+ offset (long t))
                                     tick)))
            cue (or (:cue-sdr event)
                    (concat (:active-columns event) (:emission-bits event)
                            (:interoceptive-bits event)))
            surprise (double (:surprise event 0.0))]
        (normalize-episode
         {:ep-id (:ep-id event) :level level
          :cell-id (or (:cell-id event) (:cell-id frame))
          :cell-p2 (or (:cell-p2 event) (:cell-p2 frame))
          :cell-p1 (or (:cell-p1 event) (:cell-p1 frame))
          :layout-epoch (or (:layout-epoch event) (:layout-epoch frame) 0)
          :regime-epoch (or (:regime-epoch event) (:regime-epoch frame) 0)
          :episode-number (or (:episode-number event) (:episode event) 0)
          :start-tick start :end-tick tick
          :state-id (or (:state-id event) (:to-micro event) (:next-state-id event))
          :action-or-option (or (:action-or-option event) (:option event)
                                (:action event))
          :outcome (:outcome event)
          :need-deltas (:need-deltas event {})
          :duration (or (:duration event) (max 1 (- tick start)))
          :reward (:reward event 0.0) :damage (:damage event 0.0)
          :failure? (:failure? event) :surprise surprise
          :salience (or (:salience event)
                        (+ surprise (Math/abs (double (:reward event 0.0)))
                           (Math/abs (double (:damage event 0.0)))
                           (if (:first-attempt? event) 1.0 0.0)))
          :cue-sdr cue
          :payload (merge (select-keys event [:kind :cause :portal-exit :from-micro :to-micro])
                          (select-keys opts [:named-by])
                          (:payload event {}))
          :landmark? (:landmark? event)})))))


(def ^:private episode-columns
  ["ep_id" "level" "cell_id" "cell_p2" "cell_p1" "layout_epoch"
   "regime_epoch" "episode_number" "start_tick" "end_tick" "time_bucket"
   "state_id" "action_or_option" "outcome" "need_deltas" "duration"
   "reward" "damage" "failure_p" "surprise" "salience" "repeat_count"
   "recall_count" "last_recalled_tick" "cue_sdr" "payload" "landmark_p"])

(defn- episode-params [row]
  [(:ep-id row) (long (:level row)) (:cell-id row) (:cell-p2 row) (:cell-p1 row)
   (long (:layout-epoch row)) (long (:regime-epoch row))
   (long (:episode-number row)) (long (:start-tick row)) (long (:end-tick row))
   (long (:time-bucket row)) (some-> (:state-id row) store/->text)
   (some-> (:action-or-option row) store/->text)
   (some-> (:outcome row) store/->text) (store/->text (:need-deltas row))
   (double (:duration row)) (double (:reward row)) (double (:damage row))
   (if (:failure? row) 1 0) (double (:surprise row)) (double (:salience row))
   (long (:repeat-count row)) (long (:recall-count row))
   (:last-recalled-tick row) (store/->text (:cue-sdr row))
   (store/->text (:payload row)) (if (:landmark? row) 1 0)])

(defn- sql-row->episode [row]
  {:ep-id (:ep_id row) :level (long (:level row))
   :cell-id (:cell_id row) :cell-p2 (:cell_p2 row) :cell-p1 (:cell_p1 row)
   :layout-epoch (long (:layout_epoch row))
   :regime-epoch (long (:regime_epoch row))
   :episode-number (long (:episode_number row))
   :start-tick (long (:start_tick row)) :end-tick (long (:end_tick row))
   :time-bucket (long (:time_bucket row))
   :state-id (store/<-text (:state_id row))
   :action-or-option (store/<-text (:action_or_option row))
   :outcome (store/<-text (:outcome row))
   :need-deltas (store/<-text (:need_deltas row))
   :duration (double (:duration row)) :reward (double (:reward row))
   :damage (double (:damage row)) :failure? (pos? (long (:failure_p row)))
   :surprise (double (:surprise row)) :salience (double (:salience row))
   :repeat-count (long (:repeat_count row)) :recall-count (long (:recall_count row))
   :last-recalled-tick (:last_recalled_tick row)
   :cue-sdr (store/<-text (:cue_sdr row)) :payload (store/<-text (:payload row))
   :landmark? (pos? (long (:landmark_p row)))})

(defn- write-sql-rows! [conn rows]
  (let [columns (str/join ", " episode-columns)
        placeholders (str/join ", " (repeat (count episode-columns) "?"))]
    (doseq [row rows]
      (jdbc/execute!
       conn
       (into [(str "insert or replace into episodes (" columns ") values ("
                   placeholders ")")]
             (episode-params row)))
      (jdbc/execute! conn ["delete from episodic_cue_bits where ep_id = ?"
                           (:ep-id row)])
      (doseq [bit (:cue-sdr row)]
        (jdbc/execute! conn ["insert into episodic_cue_bits (level, bit_id, ep_id) values (?, ?, ?)"
                             (long (:level row)) (long bit) (:ep-id row)])))))

(defn- all-sql-rows [conn]
  (mapv sql-row->episode (jdbc/fetch conn ["select * from episodes"])))

(defn- sql-episodes-by-ids [conn ids]
  (let [ids (vec (distinct ids))]
    (if (empty? ids)
      []
      (let [marks (str/join "," (repeat (count ids) "?"))]
        (mapv sql-row->episode
              (jdbc/fetch conn
                          (into [(str "select * from episodes where ep_id in (" marks ")")]
                                ids)))))))

(defn- sql-fold-candidates [conn row]
  (let [sql (str "select * from episodes where level = ? and cell_id is ? "
                 "and cell_p2 is ? and cell_p1 is ? and layout_epoch = ? "
                 "and regime_epoch = ? and episode_number = ? and time_bucket = ? "
                 "and state_id is ? and action_or_option is ? and outcome is ? "
                 "and need_deltas = ? and failure_p = ? and payload = ? and landmark_p = ?")]
    (mapv sql-row->episode
          (jdbc/fetch
           conn
           [sql (long (:level row)) (:cell-id row) (:cell-p2 row) (:cell-p1 row)
            (long (:layout-epoch row)) (long (:regime-epoch row))
            (long (:episode-number row)) (long (:time-bucket row))
            (some-> (:state-id row) store/->text)
            (some-> (:action-or-option row) store/->text)
            (some-> (:outcome row) store/->text)
            (store/->text (:need-deltas row)) (if (:failure? row) 1 0)
            (store/->text (:payload row)) (if (:landmark? row) 1 0)]))))

(defn- append-sql-candidates [conn episodes]
  (let [rows (mapv normalize-episode episodes)
        by-id (sql-episodes-by-ids conn (map :ep-id rows))
        by-fold (mapcat #(sql-fold-candidates conn %) rows)]
    (vec (vals (into {} (map (juxt :ep-id identity) (concat by-id by-fold)))))))

(defn- sql-filter [query]
  (let [fallback? (and (:epoch-fallback? query)
                       (or (contains? query :state-id)
                           (contains? query :action-or-option)))
        entries (cond-> []
                  (:ep-id query) (conj ["ep_id = ?" (:ep-id query)])
                  (some? (:level query)) (conj ["level = ?" (long (:level query))])
                  (contains? query :cell-id) (conj ["cell_id = ?" (:cell-id query)])
                  (contains? query :cell-p2) (conj ["cell_p2 = ?" (:cell-p2 query)])
                  (contains? query :cell-p1) (conj ["cell_p1 = ?" (:cell-p1 query)])
                  (and (contains? query :layout-epoch) (not fallback?))
                  (conj ["layout_epoch = ?" (long (:layout-epoch query))])
                  (contains? query :regime-epoch)
                  (conj ["regime_epoch = ?" (long (:regime-epoch query))])
                  (contains? query :state-id)
                  (conj ["state_id = ?" (store/->text (:state-id query))])
                  (contains? query :action-or-option)
                  (conj ["action_or_option = ?"
                         (store/->text (:action-or-option query))])
                  (some? (:since-tick query))
                  (conj ["end_tick >= ?" (long (:since-tick query))])
                  (some? (:until-tick query))
                  (conj ["end_tick <= ?" (long (:until-tick query))])
                  (some? (:min-salience query))
                  (conj ["salience >= ?" (double (:min-salience query))]))
        entries (reduce (fn [es bit]
                          (conj es [(str "exists (select 1 from episodic_cue_bits cb "
                                         "where cb.ep_id = episodes.ep_id and "
                                         "cb.level = episodes.level and cb.bit_id = ?)")
                                    (long bit)]))
                        entries (sort (distinct (:cue-bits query []))))]
    {:clauses (mapv first entries) :params (mapv second entries)}))

(defn- query-sql [conn query]
  (let [{:keys [clauses params]} (sql-filter query)
        limit (min (query-limit query) (or (scan-limit query) max-query-rows))
        sql (str "select * from episodes"
                 (when (seq clauses) (str " where " (str/join " and " clauses)))
                 " order by end_tick desc, ep_id asc limit " limit)]
    (mapv sql-row->episode (jdbc/fetch conn (into [sql] params)))))

(defn- query-sql-with-fallback [conn query]
  (let [rows (query-sql conn query)]
    (if (and (empty? rows) (:epoch-fallback? query)
             (contains? query :layout-epoch))
      (query-sql conn (dissoc query :layout-epoch))
      rows)))

(defn sqlite-episodic-store
  "EpisodicStore over an open holon.store.sqlite database map."
  [{:keys [conn lock]}]
  (reify store/EpisodicStore
    (append-episodes! [_ episodes]
      (locking lock
        (let [result (append-rows (append-sql-candidates conn episodes) episodes)
              stored (vec (vals (:stored result)))]
          (jdbc/atomic conn (write-sql-rows! conn stored))
          stored)))
    (query-episodes [_ query]
      (locking lock
        (query-sql-with-fallback conn (or query {}))))
    (update-episode-stats! [_ updates]
      (locking lock
        (let [result (update-rows (into (sorted-map)
                                        (map (juxt :ep-id identity)
                                             (sql-episodes-by-ids conn (map :ep-id updates))))
                                  updates)]
          (jdbc/atomic conn (write-sql-rows! conn (:updated result)))
          (:updated result))))
    (prune-episodes! [_ opts]
      (locking lock
        (let [result (prune-rows (all-sql-rows conn) (or opts {}))]
          (jdbc/atomic conn
            (doseq [ep-id (:deleted result)]
              (jdbc/execute! conn ["delete from episodic_cue_bits where ep_id = ?" ep-id])
              (jdbc/execute! conn ["delete from episodes where ep_id = ?" ep-id]))
            (write-sql-rows! conn (:rolled-up result)))
          (select-keys result [:deleted :rolled-up]))))
      store/EpisodicQueryAccounting
      (query-episodes-accounted [_ query]
        (locking lock
          (let [rows (query-sql-with-fallback conn (or query {}))]
            {:rows rows :scanned (count rows)})))))


(defn append-event!
  "Persist one eligible event through a caller-owned store; return its
  canonical episode or nil when the event is not salient/persistable."
  ([episodic-store event] (append-event! episodic-store event {}))
  ([episodic-store event opts]
   (when episodic-store
     (when-let [episode (event->episode event opts)]
       (first (store/append-episodes! episodic-store [episode]))))))
