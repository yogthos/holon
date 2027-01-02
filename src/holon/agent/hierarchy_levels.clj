(ns holon.agent.hierarchy-levels
  "Uniform DecisionLevel construction from shared grounding schema/registry
  and metastable partitions, plus level state helpers."
  (:require [holon.agent.episodic :as episodic]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-validation :as hv]
            [holon.agent.metastable :as metastable]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def schema-version hv/schema-version)

(defn empty-accum []
  {:reward 0.0 :need-deltas {} :events [] :damage 0.0})

(defn primitive-options [action-count]
  (vec (for [a (range (long action-count))]
         {:id [:option :primitive a] :kind :primitive :action (long a)
          :source :primitive :target :primitive :local-index (long a)})))

(defn identity-basin-map []
  {:schema-version schema-version :type :identity-basin-map :identity true
   :micro->basin {} :basin->micros {} :basins {} :adjacency {}
   :portals {} :metrics {:n-micro 0 :n-basins 0} :status :partition
   :canonical-order []})

(defn empty-confidence
  "How sure a level is of its option when it did not choose it. :alternatives
  counts the options that a chosen one was compared with: without any, nothing
  is known of how good it is, and that is no certainty."
  []
  {:alternatives 0 :efe-margin 0.0 :planning-uncertainty 1.0
   :visits 0 :efe-confidence 0.0})

(defn empty-active []
  {:top-level 0 :level 0 :basin nil :option nil :target nil})

(defn empty-topdown []
  {:source-level nil :target-level nil :option nil :target-basin nil
   :V {} :portal {} :precision-raw 0.0 :precision-effective 0.0
   :attenuation {:total-drive 0.0 :floor-proximity 0.0 :urgency 0.0
                 :surprise 0.0 :gate 0.0}
   :updated-tick nil})

(defn empty-episode []
  {:just-reset? false :last-terminal-tick nil})

(defn empty-level-stats []
  {:ticks 0 :boundary-crossings 0 :interrupts 0 :relabels 0
   :spawn-events 0 :top-down-applied 0})

(defn empty-current []
  {:basin nil :micro nil :option nil :target nil :kind nil
   :sojourn-start-tick 0 :sojourn 0 :start-micro nil :last-micro nil
   :accum (empty-accum)})

(defn level0 [opts cfg]
  (let [schema (:outcome-schema opts)
        model (sm/make-model
               {:outcome-schema schema :states [] :prior (:prior cfg 1.0)
                :forget (:forget cfg 0.99)
                :duration-prior (:duration-prior cfg)
                :max-degree (:max-degree cfg 8)})]
    {:schema-version schema-version :level 0 :kind :primitive
     :outcome-schema schema :registry (:registry opts)
     :basin-map (identity-basin-map) :semimarkov model
     :options (primitive-options (:actions opts 1))
     :current (empty-current) :confidence (empty-confidence)
     :consolidation {:last-tick 0 :next-due 0 :evidence-count 0
                     :partition-history [] :pending-transfer nil}
     :stats (empty-level-stats) :cache {:efe nil}}))

(defn- partition-portals [partition]
  (into {}
        (for [[k row] (:portals partition)]
          [k (into {} (for [[exit c] row] [exit (double c)]))])))

(defn- partition-model [partition cfg schema]
  (let [basins (canon/sort-canonical (keys (:basin->micros partition)))
        adj (:adjacency partition)
        model0 (sm/make-model
                {:outcome-schema schema :states basins
                 :max-degree (:max-degree cfg 8)
                 :prior (:prior cfg 1.0) :forget (:forget cfg 0.99)
                 :duration-prior (:duration-prior cfg)})
        model1 (reduce (fn [m b]
                         (sm/set-local-options m b (vec (get adj b #{}))))
                       model0 basins)]
    (assoc model1 :portals (partition-portals partition))))

(defn- registry-for-basins [partition opts cfg]
  (let [reg0 (or (:registry opts)
                 (grounding/make-state-registry
                  {:max-active (grounding/registry-capacity cfg)}))]
    (reduce (fn [r b]
              (if (contains? (:id->state r) b)
                r
                (first (grounding/ensure-state r b))))
            reg0 (canon/sort-canonical (keys (:basin->micros partition))))))

(defn- relational-current [partition model {micro :current-micro since :since}]
  (let [basin (when (some? micro) (get-in partition [:micro->basin micro]))
        stay (when basin (sm/stay-option-id basin))]
    (assoc (empty-current)
           :basin basin :micro micro
           :option (when (contains? (:options model) stay) stay)
           :target (when stay basin) :kind (when stay :stay)
           :sojourn-start-tick (long (or since 0))
           :start-micro micro :last-micro micro)))

(defn make-relational-level
  "Build a relational DecisionLevel from a validated metastable partition. The
  agent has been at `:current-micro`, if that is given, `:since` this tick."
  [level-index partition opts]
  (metastable/validate-partition partition)
  (let [cfg (or (:config opts) (hv/merge-config {}))
        schema (:outcome-schema opts)
        model (partition-model partition cfg schema)
        registry (registry-for-basins partition opts cfg)
        interval (long (:consolidation-interval cfg 64))]
    {:schema-version schema-version :level (long level-index)
     :kind :relational :outcome-schema schema :registry registry
     :basin-map partition :semimarkov model
     :options (planner/option-records model)
     :current (relational-current partition model opts)
     :confidence (empty-confidence)
     :consolidation {:last-tick 0 :next-due interval :evidence-count 0
                     :partition-history [] :pending-transfer nil}
     :stats (empty-level-stats) :cache {:efe nil}}))

(defn encode-outcome [level accum]
  (let [schema (:outcome-schema level)]
    (if (and schema (or (grounding/factored-schema? schema)
                        (seq (:entries schema))))
      (grounding/encode-observation-outcome
       schema {:need-deltas (:need-deltas accum {})
               :events (set (:events accum []))
               :reward (:reward accum 0.0)})
      0)))

(defn- chain-next-basin [coord lvl b]
  (when (< (inc lvl) (count (:levels coord)))
    (get-in coord [:levels (inc lvl) :basin-map :micro->basin b])))

(defn init-chain
  "Build an ascending initialization chain of uninitialized relational levels
  starting at `level-index` with mapped `basin`/`micro`; stops at the first
  already-initialized level or missing mapping. Higher-level entries use the
  previous level's basin ID as their microstate."
  [coord {:keys [level-index basin micro]}]
  (loop [lvl (long level-index) m micro b basin acc []]
    (cond
      (or (>= lvl (count (:levels coord))) (nil? b)) acc
      (some? (get-in coord [:levels lvl :current :basin])) acc
      :else (recur (inc lvl) b (chain-next-basin coord lvl b)
                   (conj acc {:level-index lvl :basin b :micro m})))))

(defn mapped-basin [level micro]
  (when (some? micro)
    (get-in level [:basin-map :micro->basin micro])))

(defn level-has-option? [coord idx]
  (let [cur (get-in coord [:levels idx :current])]
    (and (some? (:basin cur)) (some? (:option cur)))))

(defn highest-active-level [coord fallback]
  (or (some (fn [idx] (when (level-has-option? coord idx) idx))
            (reverse (range 1 (count (:levels coord)))))
      (long fallback)))

(defn- current-active [coord idx]
  (let [cur (get-in coord [:levels idx :current])]
    {:top-level (long idx) :level (long idx) :basin (:basin cur)
     :option (:option cur) :target (:target cur)}))

(defn selection-active [coord level-index basin sel]
  (let [old (:active coord)
        old-top (long (or (:top-level old) 0))
        keep? (and (> old-top (long level-index))
                   (< old-top (count (:levels coord)))
                   (level-has-option? coord old-top)
                   (some? (:option old)))]
    (if keep?
      old
      (let [top (long (highest-active-level coord level-index))]
        (if (and (> top (long level-index))
                 (level-has-option? coord top))
          (current-active coord top)
          {:top-level top :level (long level-index)
           :basin basin :option (:option sel) :target (:target sel)})))))

(defn set-current-basin [coord {:keys [level-index basin micro tick]}]
  (let [level (get-in coord [:levels level-index])
        model (:semimarkov level)
        stay (when basin (sm/stay-option-id basin))]
    (assoc-in coord [:levels level-index :current]
              (assoc (empty-current)
                     :basin basin :micro micro
                     :option (when (contains? (:options model) stay) stay)
                     :target (when stay basin) :kind (when stay :stay)
                     :sojourn-start-tick (long tick)
                     :start-micro micro :last-micro micro))))


(defn metastable-opts [cfg]
  (select-keys cfg
               [:max-basins :max-basin-ids :min-basin-size :min-clusters
                :max-clusters :min-dwell-ratio :max-boundary-flux
                :min-edge-count :structure-penalty :consolidation-interval
                :min-evidence-observations :partition-hysteresis]))

(defn note-beginnings
  "For options whose first step is the one `step-data` tells of, note when and
  where they began and what was sensed there. That was not known yet when they
  were chosen."
  [coord step-data]
  (let [began {:state-id (:prev-state-id step-data) :start-tick (:tick step-data)
               :active-columns (vec (:active-columns step-data))
               :frame (or (:spacetime-frame step-data)
                          {:regime-epoch (get-in coord [:shock :shock-count] 0)})}]
    (update coord :levels
            (partial mapv (fn [{:keys [current] :as level}]
                            (cond-> level
                              (and (:option current) (not (:began current)))
                              (assoc-in [:current :began] began)))))))

(defn- option-episode
  "The episode of the option that ended with `event`. The event names the places
  of its own level, but an episode means the same at any: in the state where the
  option began it led to the one that its last step led to, if that was seen."
  [coord event step-data]
  (let [to (:next-state-id step-data)]
    (cond-> (merge (dissoc event :from-micro :to-micro)
                   (get-in coord [:levels (:level event) :current :began]))
      (some? to) (assoc :to-micro to))))

(defn record-event
  "Add `event` to those of the coordinator. With the `step-data` of the step that
  ended an option, that is also kept as an episode."
  ([coord event] (record-event coord event nil))
  ([coord event step-data]
   (when-let [episodic-store (:episodic-store step-data)]
     (episodic/append-event! episodic-store (option-episode coord event step-data)
                             (select-keys step-data [:tick-offset :named-by])))
   (let [max-e (long (get-in coord [:config :max-events] 128))
         events (vec (take-last max-e (conj (:events coord) event)))]
     (-> coord
         (assoc :events events)
         (assoc-in [:clock :event-clock]
                   (inc (long (get-in coord [:clock :event-clock] 0))))
         (assoc-in [:clock :last-event-tick] (long (:tick event)))
         (update-in [:stats :events-processed] (fnil inc 0))))))

(defn bump-stat [coord k n]
  (update-in coord [:stats k] (fnil + 0) (long n)))
