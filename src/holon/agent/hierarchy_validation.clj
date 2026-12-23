(ns holon.agent.hierarchy-validation
  "Hierarchy configuration defaults/validation and coordinator/DecisionLevel
  validation (no sensorimotor dependencies)."
  (:require [holon.agent.metastable-discovery :as mdisc]
            [holon.agent.semimarkov-validation :as sval]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def schema-version 1)

(def defaults
  {:enabled? true
   :max-levels 4
   :max-degree 8
   :max-basins 8
   :min-basin-size 2
   :min-clusters 2 :max-clusters 8
   :min-dwell-ratio 0.75 :max-boundary-flux 0.25
   :min-edge-count 1.0 :structure-penalty 0.05
   :prior 1.0 :forget 0.99
   :duration-prior {:shape 1.0 :rate 1.0}
   :duration-discount-mode :expected
   :duration-cost-mode :mean
   :consolidation-interval 64
   :min-evidence-observations 20
   :partition-hysteresis {:cadences 2 :min-overlap 0.5}
   :spawn-min-evidence 20 :spawn-max-levels 4
   :interrupt-quantile 2.0
   :hindsight-weight 1.0
   :top-down {:base-precision 1.0
              :target-weight 1.0
              :portal-weight 0.5
              :critical-drive 0.75
              :floor-cap 1.0
              :urgency-scale 1.0
              :surprise-scale 1.0
              :margin-scale 1.0
              :confidence-mode :margin-visits}
   :level-horizon 2
   :level-gamma 0.95
   :level-beam-width 4
   :option-exploration-weight 1.0
   ;; Extra cost of options that failed or did damage. Off, because expected
   ;; free energy already has both: failing in where the option leads, damage
   ;; in what it does to the needs. Anything here counts them a second time.
   :failure-risk-weight 0.0
   :damage-risk-weight 0.0
   :goal-block-width 64
   :goal-active-bits 4
   :max-events 128
   :event-log-max 256})

(defn invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-hierarchy} data))))

(defn merge-config [opts]
  (let [opts (or opts {})]
    (merge defaults opts
           {:top-down (merge (:top-down defaults) (:top-down opts))
            :duration-prior (merge (:duration-prior defaults)
                                   (:duration-prior opts))
            :partition-hysteresis
            (merge (:partition-hysteresis defaults)
                   (:partition-hysteresis opts))})))

(defn hierarchy-block
  "Normalize an optional runtime :hierarchy config block. Returns nil when
  disabled and the map (possibly empty) when enabled; rejects other types."
  [h]
  (cond
    (nil? h) nil
    (false? h) nil
    (true? h) {}
    (map? h) (when-not (false? (:enabled? h true)) h)
    :else (invalid! "invalid :hierarchy config" {:hierarchy h})))

(defn- ensure! [ok? msg data]
  (when-not ok? (invalid! msg data)))

(defn- rule-predicate [rule]
  (case rule
    :positive-int #(and (integer? %) (pos? (long %)))
    :nonneg-int #(and (integer? %) (not (neg? (long %))))
    :positive #(pos? (double %))
    :nonneg #(>= (double %) 0.0)
    :unit #(<= 0.0 (double %) 1.0)
    :finite #(number? %)
    (fn [_] false)))

(defn- check-number! [field v rule]
  (let [x (when (number? v) (double v))
        finite? (and x (== x x) (< (Math/abs x) Double/POSITIVE_INFINITY))
        ok? (and finite? ((rule-predicate rule) v))]
    (when-not ok? (invalid! (str field " invalid")
                            {:field field :value v :rule rule}))
    v))

(defn- check-fields [target specs]
  (doseq [[k rule] specs]
    (check-number! k (get target k) rule)))

(defn- check-level-bounds [cfg]
  (check-fields cfg
                [[:max-levels :positive-int] [:max-degree :positive-int]
                 [:max-basins :positive-int] [:min-basin-size :positive-int]
                 [:min-clusters :positive-int] [:max-clusters :positive-int]
                 [:consolidation-interval :positive-int]
                 [:spawn-min-evidence :positive-int]
                 [:spawn-max-levels :positive-int]
                 [:level-horizon :positive-int]
                 [:level-beam-width :positive-int]
                 [:goal-block-width :positive-int]
                 [:goal-active-bits :positive-int]
                 [:max-events :positive-int] [:event-log-max :positive-int]
                 [:min-evidence-observations :nonneg-int]])
  (ensure! (<= (long (:min-clusters cfg)) (long (:max-clusters cfg)))
           "min-clusters exceeds max-clusters" {:config cfg})
  (ensure! (<= (long (:goal-active-bits cfg))
               (long (:goal-block-width cfg)))
           "goal-active-bits exceeds goal-block-width" {:config cfg}))

(defn- check-anti-dwell [cfg]
  (doseq [[k rule] [[:anti-dwell-weight :nonneg]
                    [:settle-weight :nonneg]
                    [:anti-dwell-scale :positive]]
          :when (contains? cfg k)]
    (check-number! k (get cfg k) rule)))

(defn- check-config-ranges [cfg]
  (check-fields cfg
                [[:min-edge-count :positive]
                 [:prior :positive]
                 [:min-dwell-ratio :unit] [:max-boundary-flux :unit]
                 [:forget :unit] [:level-gamma :unit]
                 [:hindsight-weight :nonneg] [:interrupt-quantile :nonneg]
                 [:option-exploration-weight :nonneg]
                 [:failure-risk-weight :nonneg]
                 [:damage-risk-weight :nonneg]
                 [:structure-penalty :nonneg]])
  (ensure! (<= (long (:level-horizon cfg)) 5)
           "level-horizon must be <=5" {:level-horizon (:level-horizon cfg)})
  (ensure! (contains? #{:expected :mean} (:duration-discount-mode cfg))
           "invalid duration-discount-mode"
           {:value (:duration-discount-mode cfg)})
  (ensure! (contains? #{:mean :none} (:duration-cost-mode cfg))
           "invalid duration-cost-mode" {:value (:duration-cost-mode cfg)})
  (check-anti-dwell cfg))

(defn- check-top-down [cfg]
  (let [td (:top-down cfg)]
    (ensure! (map? td) "top-down config must be a map" {:value td})
    (check-fields td
                  [[:base-precision :nonneg] [:target-weight :nonneg]
                   [:portal-weight :nonneg] [:margin-scale :nonneg]
                   [:critical-drive :positive] [:floor-cap :positive]
                   [:urgency-scale :positive] [:surprise-scale :positive]])
    (ensure! (contains? #{:margin-visits} (:confidence-mode td))
             "invalid top-down confidence-mode"
             {:value (:confidence-mode td)})
    (when (contains? td :escape-drive-floor)
      (check-number! :escape-drive-floor (:escape-drive-floor td) :unit))
    (doseq [[k rule] [[:portal-diffusion-steps :nonneg-int]
                      [:portal-diffusion-decay :unit]]
            :when (contains? td k)]
      (check-number! k (get td k) rule))))

(defn- check-duration-prior [cfg]
  (let [dp (:duration-prior cfg)]
    (ensure! (map? dp) "duration-prior must be a map" {:value dp})
    (check-fields dp [[:shape :positive] [:rate :positive]])))

(defn check-config
  "Validate a merged hierarchy config map and return it."
  [cfg]
  (ensure! (map? cfg) "hierarchy config must be a map" {:config cfg})
  (check-level-bounds cfg)
  (check-config-ranges cfg)
  (check-top-down cfg)
  (check-duration-prior cfg)
  (when (contains? cfg :max-basin-ids)
    (check-number! :max-basin-ids (:max-basin-ids cfg) :positive-int))
  cfg)

(defn- check-coordinator-core! [c]
  (ensure! (map? c) "invalid hierarchy coordinator" {:coordinator c})
  (ensure! (= schema-version (:schema-version c))
           "hierarchy schema-version mismatch" {:coordinator c})
  (ensure! (= :hierarchy-coordinator (:type c))
           "invalid hierarchy coordinator type" {:coordinator c})
  (ensure! (map? (:config c)) "hierarchy config missing" {})
  (ensure! (sequential? (:levels c)) "levels must be sequential" {})
  (ensure! (seq (:levels c)) "hierarchy needs level 0" {})
  (ensure! (map? (:clock c)) "clock must be a map" {})
  (ensure! (vector? (:events c)) "events must be a vector" {}))

(defn- check-coordinator-maps! [c]
  (doseq [k [:active :top-down :goal-ids :goal-sdrs :consolidation
             :spawn :stats :telemetry :shock]]
    (ensure! (map? (get c k)) (str (name k) " must be a map") {:key k})))

(defn- check-clock! [c]
  (check-fields (:clock c)
                [[:tick :nonneg-int] [:event-clock :nonneg-int]
                 [:last-event-tick :nonneg-int]]))

(defn- check-level-header! [level idx]
  (ensure! (map? level) "decision level must be a map" {:index idx})
  (ensure! (= schema-version (:schema-version level))
           "level schema-version mismatch" {:index idx})
  (ensure! (= (long idx) (long (:level level -1)))
           "level index mismatch" {:index idx})
  (ensure! (contains? #{:primitive :relational} (:kind level))
           "invalid level kind" {:index idx :kind (:kind level)})
  (ensure! (map? (:registry level)) "level registry missing" {:index idx})
  (ensure! (map? (:basin-map level)) "level basin-map missing" {:index idx})
  (ensure! (vector? (:options level)) "level options must be a vector"
           {:index idx})
  (doseq [k [:current :confidence :consolidation :stats :cache]]
    (ensure! (map? (get level k)) (str (name k) " must be a map")
             {:index idx :key k})))

(defn- check-registry! [reg idx]
  (ensure! (= schema-version (:schema-version reg))
           "registry schema-version mismatch" {:index idx})
  (ensure! (and (integer? (:max-active reg)) (pos? (long (:max-active reg))))
           "registry max-active invalid" {:index idx})
  (ensure! (map? (:id->state reg)) "registry id->state invalid" {:index idx})
  (ensure! (map? (:state->id reg)) "registry state->id invalid" {:index idx})
  (ensure! (and (integer? (:next-index reg))
                (not (neg? (long (:next-index reg)))))
           "registry next-index invalid" {:index idx})
  (ensure! (sequential? (:active reg)) "registry active invalid" {:index idx})
  (ensure! (map? (:archived reg)) "registry archived invalid" {:index idx}))

(defn- check-option-list! [level idx]
  (let [opts (:options (:semimarkov level) {})]
    (doseq [opt (:options level)]
      (ensure! (and (map? opt) (contains? opt :id))
               "option record invalid" {:index idx :option opt})
      (when (= :relational (:kind level))
        (ensure! (contains? opts (:id opt))
                 "relational option missing from model"
                 {:index idx :option (:id opt)})))))

(defn- check-current-accum! [accum idx]
  (ensure! (map? accum) "current accum must be a map" {:index idx})
  (check-fields accum [[:reward :finite] [:damage :finite]])
  (ensure! (map? (:need-deltas accum)) "need-deltas must be a map"
           {:index idx})
  (doseq [[k v] (:need-deltas accum)]
    (check-number! k v :finite))
  (ensure! (vector? (:events accum)) "accum events must be a vector"
           {:index idx})
  (ensure! (<= (count (:events accum)) 64) "accum events unbounded"
           {:index idx}))

(defn- check-current! [level idx]
  (let [cur (:current level)]
    (ensure! (map? cur) "current must be a map" {:index idx})
    (ensure! (map? (:accum cur)) "current accum missing" {:index idx})
    (check-current-accum! (:accum cur) idx)
    (check-fields cur [[:sojourn :nonneg-int]
                       [:sojourn-start-tick :nonneg-int]])))

(defn- check-confidence! [conf idx]
  (check-fields conf [[:efe-margin :nonneg]
                      [:planning-uncertainty :nonneg]
                      [:visits :nonneg-int]
                      [:efe-confidence :unit]]))

(defn- check-level-stats! [stats idx]
  (doseq [k [:ticks :boundary-crossings :interrupts :relabels
             :spawn-events :top-down-applied]]
    (check-number! k (get stats k 0) :nonneg-int)))

(defn- check-level-consolidation! [cons idx]
  (check-fields cons [[:last-tick :nonneg-int] [:next-due :nonneg-int]
                      [:evidence-count :nonneg-int]])
  (ensure! (sequential? (:partition-history cons))
           "partition-history must be sequential" {:index idx}))

(defn- check-relational-level! [level idx]
  (let [bm (:basin-map level)
        cur (:current level)]
    (mdisc/validate-partition bm)
    (when (some? (:basin cur))
      (ensure! (contains? (:basin->micros bm) (:basin cur))
               "current basin missing from basin-map"
               {:index idx :basin (:basin cur)}))
    (when (some? (:option cur))
      (ensure! (contains? (:options (:semimarkov level)) (:option cur))
               "current option missing from model"
               {:index idx :option (:option cur)}))))

(defn- check-primitive-level! [level idx]
  (let [bm (:basin-map level)]
    (ensure! (true? (:identity bm))
             "level 0 requires identity basin-map" {:index idx})
    (ensure! (= :identity-basin-map (:type bm))
             "level 0 identity basin-map type invalid" {:index idx})))

(defn- check-level! [level idx]
  (check-level-header! level idx)
  (check-registry! (:registry level) idx)
  (sval/validate-model (:semimarkov level))
  (check-option-list! level idx)
  (check-current! level idx)
  (check-confidence! (:confidence level) idx)
  (check-level-stats! (:stats level) idx)
  (check-level-consolidation! (:consolidation level) idx)
  (if (= :relational (:kind level))
    (check-relational-level! level idx)
    (check-primitive-level! level idx)))

(defn- check-levels! [c]
  (let [levels (:levels c)
        max-levels (long (get-in c [:config :max-levels] 4))]
    (ensure! (<= (count levels) (inc max-levels))
             "too many hierarchy levels" {:levels (count levels)})
    (doseq [[idx level] (map-indexed vector levels)]
      (check-level! level idx))))

(defn- shape-event! [ev]
  (ensure! (and (contains? ev :tick) (contains? ev :level)
                (contains? ev :kind))
           "event missing tick/level/kind" {:event ev})
  (check-number! :tick (:tick ev) :nonneg-int)
  (check-number! :event-level (:level ev) :nonneg-int))

(defn- check-events! [c]
  (let [events (:events c)
        max-e (long (get-in c [:config :max-events] 128))]
    (ensure! (<= (count events) max-e)
             "event queue exceeds max-events" {:count (count events)})
    (doseq [ev events]
      (ensure! (map? ev) "event must be a map" {:event ev})
      (shape-event! ev))))

(defn- check-active! [c]
  (let [active (:active c)
        n (count (:levels c))]
    (check-fields active [[:top-level :nonneg-int] [:level :nonneg-int]])
    (ensure! (< (long (:top-level active)) n)
             "active top-level out of range" {:active active})
    (ensure! (< (long (:level active)) n)
             "active level out of range" {:active active})))

(defn- check-top-down-map! [td]
  (when (some? (:V td))
    (ensure! (map? (:V td)) "top-down V must be a map" {})
    (doseq [[k v] (:V td)] (check-number! k v :finite)))
  (when (some? (:portal td))
    (ensure! (map? (:portal td)) "top-down portal must be a map" {})
    (doseq [[k v] (:portal td)] (check-number! k v :nonneg)))
  (check-fields td [[:precision-raw :nonneg]
                    [:precision-effective :nonneg]])
  (when (some? (:updated-tick td))
    (check-number! :updated-tick (:updated-tick td) :nonneg-int))
  (let [att (:attenuation td)]
    (ensure! (map? att) "attenuation must be a map" {})
    (doseq [k [:total-drive :floor-proximity :urgency :surprise :gate]]
      (check-number! k (get att k 0.0) :nonneg))))

(defn- check-slot-map! [label m width]
  (ensure! (map? m) (str label " must be a map") {})
  (doseq [[k slot] m]
    (ensure! (and (integer? slot) (<= 0 (long slot) (dec (long width))))
             (str label " slot out of range") {:id k :slot slot})))

(defn- check-goal-ids! [g]
  (let [w (long (:width g 64))]
    (check-fields g [[:width :positive-int] [:active-bits :positive-int]
                     [:next-slot :nonneg-int]])
    (ensure! (<= (long (:active-bits g)) w)
             "goal active-bits exceeds width" {:goal-ids g})
    (check-slot-map! "id->slot" (:id->slot g) w)
    (check-slot-map! "archived" (:archived g) w)
    (ensure! (map? (:slot->id g)) "slot->id must be a map" {})
    (doseq [[slot id] (:slot->id g)]
      (ensure! (and (integer? slot) (<= 0 (long slot) (dec w)))
               "slot->id slot out of range" {:slot slot})
      (ensure! (= (long slot) (long (get-in g [:id->slot id] -1)))
               "slot->id disagrees with id->slot" {:slot slot :id id}))))

(defn- check-goal-sdrs! [c]
  (let [sdrs (:goal-sdrs c)
        w (long (get-in c [:goal-ids :width] 64))]
    (doseq [[lvl bits] sdrs]
      (ensure! (and (integer? lvl) (not (neg? (long lvl))))
               "goal-sdr level invalid" {:level lvl})
      (ensure! (sequential? bits) "goal-sdr bits must be sequential"
               {:level lvl})
      (doseq [b bits]
        (ensure! (and (integer? b) (<= 0 (long b) (dec w)))
                 "goal-sdr bit out of range" {:level lvl :bit b})))))

(defn- check-partitioner! [c]
  (let [p (get-in c [:consolidation :partitioner])]
    (ensure! (map? p) "partitioner missing" {})
    (ensure! (= schema-version (:schema-version p))
             "partitioner schema-version mismatch" {})
    (ensure! (= :metastable-partitioner (:type p))
             "partitioner type mismatch" {})
    (ensure! (map? (:config p)) "partitioner config invalid" {})
    (ensure! (map? (:counts p)) "partitioner counts invalid" {})
    (when (some? (:partition p))
      (mdisc/validate-partition (:partition p))))
  (check-fields (:consolidation c)
                [[:next-due-tick :nonneg-int] [:interval :positive-int]]))

(defn- check-spawn! [spawn]
  (doseq [k [:evidence-window :candidates :rejected]]
    (ensure! (sequential? (get spawn k)) (str k " must be sequential") {})
    (ensure! (<= (count (get spawn k)) 256)
             (str k " is unbounded") {:key k}))
  (check-number! :pending-count (:pending-count spawn 0) :nonneg-int)
  (when (some? (:pending-candidate spawn))
    (ensure! (map? (:pending-candidate spawn))
             "pending-candidate must be a map" {})
    (mdisc/validate-partition (:pending-candidate spawn)))
  (when (some? (:last-result spawn))
    (ensure! (map? (:last-result spawn)) "spawn last-result must be a map" {})))

(defn- check-stats! [c]
  (let [stats (:stats c)]
    (doseq [k [:spawns :splits :merges :interrupts :relabels
               :consolidations :events-processed :boundary-crossings]]
      (check-number! k (get stats k 0) :nonneg-int))
    (ensure! (map? (:dormant-ticks stats))
             "dormant-ticks must be a map" {})
    (doseq [[k v] (:dormant-ticks stats)]
      (ensure! (and (integer? k) (not (neg? (long k))))
               "dormant-ticks level invalid" {:level k})
      (check-number! :dormant-ticks v :nonneg-int))))

(defn- check-cusum-detector! [det]
  (ensure! (map? det) "shock detector must be a map" {})
  (check-fields det [[:cp :nonneg] [:cn :nonneg] [:n :nonneg-int]])
  (ensure! (sequential? (:alarms det)) "detector alarms must be sequential" {})
  (ensure! (<= (count (:alarms det)) 64) "detector alarms unbounded" {})
  (when (some? (:last-alarm det))
    (ensure! (keyword? (:last-alarm det))
             "detector last-alarm must be keyword" {})))

(defn- check-shock! [c]
  (let [s (:shock c)]
    (check-number! :cusum-state (:cusum-state s 0.0) :finite)
    (check-number! :shock-count (:shock-count s 0) :nonneg-int)
    (when (some? (:last-shock-tick s))
      (check-number! :last-shock-tick (:last-shock-tick s) :nonneg-int))
    (when (some? (:detector s))
      (check-cusum-detector! (:detector s)))))

(defn- check-episode! [c]
  (when-let [e (:episode c)]
    (ensure! (map? e) "episode state must be a map" {})
    (when (some? (:just-reset? e))
      (ensure! (boolean? (:just-reset? e)) "episode just-reset? invalid" {}))
    (when (some? (:last-terminal-tick e))
      (check-number! :last-terminal-tick (:last-terminal-tick e)
                     :nonneg-int))))

(defn validate-header
  "Cheap structural coordinator check safe for per-step use."
  [c]
  (check-coordinator-core! c)
  (check-coordinator-maps! c)
  (check-clock! c)
  (check-episode! c)
  c)

(defn validate-coordinator
  "Validate coordinator config, DecisionLevels, models/partitions, bounded
  events/goal tables, finite top-down and shock state; returns coordinator."
  [c]
  (validate-header c)
  (let [cfg (:config c)]
    (ensure! (map? cfg) "hierarchy config missing" {})
    (check-config cfg)
    (check-levels! c)
    (check-events! c)
    (check-active! c)
    (check-top-down-map! (:top-down c))
    (check-goal-ids! (:goal-ids c))
    (check-goal-sdrs! c)
    (check-partitioner! c)
    (check-spawn! (:spawn c))
    (check-stats! c)
    (check-shock! c))
  c)
