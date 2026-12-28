(ns holon.sensory
  "Domain-generic pluggable sensory encoder/decoder layer.

  A caller supplies an adapter spec map (or composes several through a
  pipeline). No global registry is required: each adapter is an explicit map
  with lifecycle callbacks :describe, :observe/:encode, :reset, :close and
  optional :decode. State is persistent data returned from callbacks, so
  observations are deterministic and reproducible.

  Every observation is canonicalized to schema version 1:
    {:schema-version 1
     :sensor id
     :step n
     :block-order [block-id ...]
     :blocks {id {:modality keyword :width n :sdr long-array}}
     (a block with :change? true tells what just changed, not what is there, and
      one with :visible? false was covered: it does not tell that nothing is there)
     :sdrs {id long-array}
     :scalars {keyword finite-number}
     :events [...]
     :metadata {...}
     :modalities [keyword ...]
     :modality-masks {modality long-array}}

  :sdrs duplicates the active-bit arrays from :blocks for convenience.
  :modality-masks are deterministic bitset words over :block-order positions.
  Default-off: this namespace is additive and changes no engine defaults."
  (:require [holon.agent.features :as features]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(def schema-version 1)

(defn fail!
  "Throw an ExceptionInfo with message `msg` and data map `data`."
  [msg data]
  (throw (ex-info msg data)))

(defn finite? [x]
  (and (number? x)
       (let [d (double x)]
         (and (= d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn positive-int? [x]
  (and (integer? x) (pos? (long x))))

(defn clamp01 ^double [^double x]
  (max 0.0 (min 1.0 x)))

(defn bucket ^long [^double v ^long buckets]
  (min (dec buckets)
       (long (Math/round (* (clamp01 v) (double (dec buckets)))))))

(defn raw-values
  "Extract numeric values from an input map (first present key in `keys`),
  a number, a sequence, or a primitive numeric array."
  [input keys error-msg]
  (let [d (if (map? input)
            (some (fn [k] (when (contains? input k) (get input k))) keys)
            input)]
    (cond
      (number? d) [d]
      (sdr/sdr? d) (vec d)
      (sequential? d) (vec d)
      (instance? (Class/forName "[D") d) (vec d)
      :else (fail! error-msg {:input input}))))

(defn- block-bits-raw [raw]
  (cond
    (contains? raw :sdr) (:sdr raw)
    (contains? raw :bits) (:bits raw)
    :else (fail! "sensory block needs :sdr/:bits" {:block raw})))

(defn- validate-bits [id raw width]
  (let [bits (block-bits-raw raw)]
    (when-not (sequential? bits)
      (when-not (sdr/sdr? bits)
        (fail! "sensory block bits must be a sequence or long-array"
              {:block id :bits bits})))
    (doseq [b bits]
      (when-not (integer? b)
        (fail! "sensory block bit must be an integer" {:block id :bit b}))
      (when-not (and (<= 0 (long b)) (< (long b) (long width)))
        (fail! "sensory block bit out of bounds"
              {:block id :bit b :width width})))
    (sdr/sdr bits)))

(defn- canonical-block [id raw]
  (when-not (keyword? id)
    (fail! "sensory block id must be a keyword" {:block id}))
  (when-not (map? raw)
    (fail! "sensory block must be a descriptor map" {:block id :value raw}))
  (let [width (:width raw)
        modality (:modality raw)]
    (when-not (positive-int? width)
      (fail! "sensory block :width must be a positive integer"
            {:block id :width width}))
    (when-not (keyword? modality)
      (fail! "sensory block :modality must be a keyword"
            {:block id :modality modality}))
    (when-not (boolean? (:visible? raw true))
      (fail! "sensory block :visible? must be true or false"
            {:block id :visible? (:visible? raw)}))
    (cond-> {:modality modality :width (long width)
             :sdr (validate-bits id raw width)}
      (:change? raw) (assoc :change? true)
      (not (:visible? raw true)) (assoc :visible? false))))

(def ^:private block-keys "What there is to a block." [:modality :width :sdr :change? :visible?])

(defn- canonical-blocks [raw-blocks]
  (when-not (map? raw-blocks)
    (fail! "sensory observation :blocks must be a map" {:blocks raw-blocks}))
  (into {} (for [[id raw] raw-blocks] [id (canonical-block id raw)])))

(defn- canonical-scalars [scalars]
  (when-not (map? scalars)
    (fail! "sensory observation :scalars must be a map" {:scalars scalars}))
  (into {}
        (for [[k v] scalars]
          (do
            (when-not (keyword? k)
              (fail! "sensory scalar key must be a keyword" {:scalar k}))
            (when-not (finite? v)
              (fail! "sensory scalar must be a finite number"
                    {:scalar k :value v}))
            [k (double v)]))))

(defn- mask-words [n]
  (long-array (quot (+ (long n) 63) 64)))

(defn- set-mask-bit! [^longs words ^long bit]
  (let [w (quot bit 64)
        b (mod bit 64)]
    (aset words w (bit-or (aget words w) (bit-shift-left 1 b)))))

(defn- modality-masks [block-order blocks]
  (let [words-by-mod (reduce
                      (fn [m [i id]]
                        (let [mod (:modality (get blocks id))]
                          (update m mod (fnil identity (mask-words (count block-order))))))
                      {} (map-indexed vector block-order))]
    (doseq [i (range (count block-order))
            :let [id (nth block-order i)
                  mod (:modality (get blocks id))]]
      (set-mask-bit! (get words-by-mod mod) i))
    words-by-mod))

(defn- canonical-events [events]
  (when-not (sequential? events)
    (fail! "sensory observation :events must be a sequence" {:events events}))
  (mapv (fn [e]
          (when-not (or (keyword? e) (map? e))
            (fail! "sensory event must be a keyword or map" {:event e}))
          e)
        events))

(defn- canonical-metadata [metadata]
  (when-not (map? metadata)
    (fail! "sensory observation :metadata must be a map" {:metadata metadata}))
  metadata)

(defn canonical-observation
  "Validate and canonicalize an adapter observation with schema version 1."
  [raw sensor step]
  (when-not (map? raw)
    (fail! "sensory observation must be a map" {:sensor sensor :value raw}))
  (let [blocks (canonical-blocks (:blocks raw {}))
        order (vec (sort-by str (keys blocks)))
        masks (modality-masks order blocks)
        mods (vec (sort-by str (keys masks)))]
    {:schema-version schema-version
     :sensor sensor
     :step (long step)
     :block-order order
     :blocks blocks
     :sdrs (into {} (for [[id b] blocks] [id (:sdr b)]))
     :scalars (canonical-scalars (:scalars raw {}))
     :events (canonical-events (:events raw []))
     :metadata (canonical-metadata (:metadata raw {}))
     :modalities mods
     :modality-masks masks}))

(defn validate-observation
  "Return `obs` after checking schema version and canonical keys."
  [obs]
  (when-not (and (map? obs) (= schema-version (:schema-version obs)))
    (fail! "unsupported sensory observation schema" {:obs obs}))
  (canonical-observation obs (:sensor obs) (:step obs)))

(defn block-sdr
  "Validated active-bit long-array for observation block `id`."
  ^longs [obs id]
  (let [b (get-in obs [:blocks id])]
    (when-not b (fail! "unknown sensory block" {:block id}))
    (validate-bits id {:sdr (:sdr b)} (:width b))))

(defn modality-block-ids
  "Block ids (in canonical block order) belonging to `modality`."
  [obs modality]
  (let [words (:modality-masks obs)
        ws (get words modality (long-array 0))
        order (:block-order obs)]
    (vec (for [i (range (count order))
               :when (let [w (quot i 64) b (mod i 64)]
                       (and (< w (alength ^longs ws))
                            (not (zero? (bit-and (aget ^longs ws w)
                                                  (bit-shift-left 1 b))))))]
           (nth order i)))))

;; --- adapter spec and lifecycle ----------------------------------------------------------

(defn- check-spec-basic [spec]
  (when-not (map? spec)
    (fail! "sensory adapter spec must be a map" {:spec spec}))
  (when-not (and (keyword? (:id spec)) (seq (name (:id spec))))
    (fail! "sensory adapter spec needs a keyword :id" {:id (:id spec)}))
  (when-not (or (fn? (:observe spec)) (fn? (:encode spec)))
    (fail! "sensory adapter spec needs :observe or :encode callback"
           {:id (:id spec)})))

(defn- check-spec-callbacks [spec]
  (doseq [k [:reset :close :decode]]
    (when (and (some? (get spec k)) (not (fn? (get spec k))))
      (fail! "sensory adapter callback must be a function"
             {:id (:id spec) :key k}))))

(defn- check-spec-describe [spec]
  (when (and (some? (:describe spec))
             (not (fn? (:describe spec)))
             (not (map? (:describe spec))))
    (fail! "sensory :describe must be a map or function" {:id (:id spec)})))

(defn normalize-spec
  "Validate an adapter spec map. Required: :id keyword and one of
  :observe/:encode callback (fn [state input] -> [state' raw-observation] or
  raw-observation). Optional :describe (map or fn), :reset (fn [opts]),
  :close (fn [state]), :decode (fn [observation])."
  [spec]
  (check-spec-basic spec)
  (check-spec-callbacks spec)
  (check-spec-describe spec)
  (merge {:schema-version schema-version :modalities []} spec))

(defn open
  "Open a stateful adapter instance from `spec` and optional `opts`."
  ([spec] (open spec {}))
  ([spec opts]
   (let [spec (normalize-spec spec)
         reset-fn (or (:reset spec) (fn [_] {}))
         state (reset-fn opts)]
     {:spec spec :opts opts :state state :step 0 :closed? false})))

(defn describe
  "Description map for an adapter instance."
  [instance]
  (let [spec (:spec instance)
        d (:describe spec)
        desc (cond
               (fn? d) (d (:state instance))
               (map? d) d
               :else {})]
    (merge {:id (:id spec) :schema-version (:schema-version spec)
            :modalities (vec (:modalities spec []))}
           desc)))

(defn- call-step [cb state input]
  (let [r (cb state input)]
    (if (and (vector? r) (= 2 (count r)))
      r
      [state r])))

(defn- run-step [instance input key]
  (when (:closed? instance)
    (fail! "sensory adapter is closed" {:sensor (get-in instance [:spec :id])}))
  (let [spec (:spec instance)
        alt (if (= key :observe) :encode :observe)
        cb (or (get spec key) (get spec alt))
        [state' raw] (call-step cb (:state instance) input)
        step' (inc (long (:step instance)))
        obs (canonical-observation raw (:id spec) step')]
    [(assoc instance :state state' :step step') obs]))

(defn observe
  "Ingest one input and return [instance' canonical-observation]."
  [instance input]
  (run-step instance input :observe))

(defn encode
  "Alias encode step: [instance' canonical-observation]."
  [instance input]
  (run-step instance input :encode))

(defn reset
  "Reset adapter state and step counter, returning a fresh instance."
  [instance]
  (when (:closed? instance)
    (fail! "sensory adapter is closed" {:sensor (get-in instance [:spec :id])}))
  (let [spec (:spec instance)
        reset-fn (or (:reset spec) (fn [_] {}))]
    (assoc instance :state (reset-fn (:opts instance)) :step 0)))

(defn close
  "Close an adapter instance; calls :close callback once. Idempotent."
  [instance]
  (if (:closed? instance)
    instance
    (let [cb (get-in instance [:spec :close])]
      (when cb (cb (:state instance)))
      (assoc instance :closed? true))))

(defn decode
  "Decode an observation with the adapter's optional :decode callback."
  [instance obs]
  (let [cb (get-in instance [:spec :decode])]
    (when-not cb
      (fail! "sensory adapter has no decoder"
            {:sensor (get-in instance [:spec :id])}))
    (cb obs)))

;; --- fusion and feature integration ------------------------------------------------------

(defn fuse-context
  "Merge context extras into an observation. `context` may carry :blocks
  descriptors (same schema as observation blocks, default modality :context),
  :scalars, :events and :metadata; existing blocks/scalars override context
  keys on conflict."
  [obs context]
  (let [obs (validate-observation obs)
        ctx (or context {})
        ctx-blocks (into {} (for [[id raw] (:blocks ctx {})]
                              [id (if (:modality raw) raw
                                      (assoc raw :modality :context))]))
        ]
    (when (seq (filter #(contains? (:blocks obs) %) (keys ctx-blocks)))
      (fail! "context block id collides with observation block"
            {:blocks (vec (filter #(contains? (:blocks obs) %) (keys ctx-blocks)))}))
    (canonical-observation
     {:blocks (merge (into {} (for [[id b] (:blocks obs)]
                                [id (select-keys b block-keys)]))
                     ctx-blocks)
      :scalars (merge (:scalars ctx {}) (:scalars obs))
      :events (vec (concat (:events obs) (:events ctx [])))
      :metadata (merge (:metadata ctx {}) (:metadata obs))}
     (:sensor obs) (:step obs))))

(defn- sensor-name [id]
  (if (keyword? id) (name id) (str id)))

(defn- qualified-id [sid id]
  (keyword (str (sensor-name sid) "/" (sensor-name id))))

(defn- fuse-one [acc [sid obs]]
  (let [pref-block (fn [[bid b]]
                     [(qualified-id sid bid) (select-keys b block-keys)])
        pref-scalar (fn [[k v]] [(qualified-id sid k) v])
        evs (mapv (fn [e] (if (map? e) (assoc e :sensor sid)
                              {:sensor sid :kind e}))
                  (:events obs))]
    (-> acc
        (update :blocks into (map pref-block (:blocks obs)))
        (update :scalars into (map pref-scalar (:scalars obs)))
        (update :events into evs)
        (update :metadata assoc sid (:metadata obs))
        (assoc :step (max (long (:step acc)) (long (:step obs)))))))

(defn fuse-observations
  "Fuse a map or sequence of canonical observations into one canonical
  observation with sensor-prefixed block/scalar/event ids and modality masks."
  [observations]
  (let [pairs (if (map? observations) observations
                  (into {} (for [o observations] [(:sensor o) o])))
        sorted (sort-by (comp str key) pairs)
        acc0 {:blocks {} :scalars {} :events [] :metadata {} :step 0}
        fused (reduce fuse-one acc0 sorted)]
    (canonical-observation fused :pipeline (:step fused))))

(defn observation->feature-blocks
  "Block descriptors (one bits block per observation block plus optional
  extra-blocks) for holon.agent.features/make-space."
  ([obs] (observation->feature-blocks obs {}))
  ([obs {:keys [extra-blocks]}]
   (let [obs (validate-observation obs)
         blocks (vec (for [id (:block-order obs)]
                       (assoc (select-keys (get-in obs [:blocks id]) [:width :modality :change?]) :id id)))]
     (into blocks extra-blocks))))

(defn observation->features
  "Encode observation block SDRs (and matching scalar blocks present in
  `space`) into one validated sorted long-array feature vector. Optional opts
  {:validated? true} trusts a canonical observation from the sensory pipeline
  and skips redundant re-canonicalization."
  ([obs space] (observation->features obs space nil))
  ([obs space {:keys [validated?]}]
   (let [obs (if validated? obs (validate-observation obs))
         sdr-parts (for [id (:block-order obs)]
                     (features/encode-bits space id (:sdr (get-in obs [:blocks id]))))
         scalar-parts (for [[k v] (:scalars obs)
                            :when (and (contains? (:blocks space) k)
                                       (= :scalar (get-in space [:blocks k :kind])))]
                        (features/encode-scalar space k v))]
     (features/union (vec (concat sdr-parts scalar-parts))))))

(defn observation->flat-sdr
  "Compact all observation SDR blocks into disjoint offsets: returns
  {:width total-width :bits long-array :offsets {id offset}}."
  [obs]
  (let [obs (validate-observation obs)
        widths (into {} (for [id (:block-order obs)]
                          [id (long (get-in obs [:blocks id :width]))]))
        [offsets total]
        (reduce (fn [[m off] id]
                  [(assoc m id (long off))
                   (+ (long off) (long (get widths id)))])
                [{} 0] (:block-order obs))
        bits (vec (mapcat (fn [id]
                            (let [off (long (get offsets id))]
                              (for [b (:sdr (get-in obs [:blocks id]))]
                                (+ off (long b)))))
                          (:block-order obs)))]
    {:width total :bits (sdr/sdr bits) :offsets offsets}))

;; --- pipeline composition ---------------------------------------------------------------

(defn- normalize-sensor-entry [entry]
  (cond
    (map? entry) entry
    (and (vector? entry) (= 2 (count entry)))
    {:id (nth entry 0) :adapter (nth entry 1)}
    :else (fail! "pipeline sensor entry must be a map or [id adapter]"
                {:entry entry})))

(defn make-pipeline
  "Open a pipeline from sensor entries [{:id sensor-id :adapter spec
  :opts opts} ...]. Sensor ids must be unique keywords."
  [sensors]
  (let [entries (mapv normalize-sensor-entry sensors)
        ids (mapv :id entries)]
    (when (or (empty? entries) (not= (count ids) (count (distinct ids))))
      (fail! "pipeline needs non-empty unique sensor ids" {:ids ids}))
    (doseq [e entries]
      (when-not (keyword? (:id e))
        (fail! "pipeline sensor :id must be a keyword" {:id (:id e)})))
    {:sensors (mapv (fn [e]
                      {:id (:id e)
                       :instance (open (or (:adapter e) (:spec e)) (:opts e {}))})
                    entries)
     :step 0 :closed? false}))

(defn- pipeline-input [inputs order i sid]
  (cond
    (map? inputs) (if (contains? inputs sid)
                    (get inputs sid)
                    (fail! "pipeline input missing sensor" {:sensor sid}))
    (sequential? inputs) (if (< i (count inputs))
                           (nth inputs i)
                           (fail! "pipeline input sequence too short" {:index i}))
    :else (if (= 1 (count order)) inputs
              (fail! "pipeline inputs must be a map or sequence"
                    {:sensors order}))))

(defn- pipeline-run [pipeline inputs run-fn]
  (when (:closed? pipeline)
    (fail! "sensory pipeline is closed" {}))
  (let [entries (:sensors pipeline)
        order (mapv :id entries)
        [entries' obs-map]
        (reduce (fn [[acc sensor-obs] [i e]]
                  (let [inp (pipeline-input inputs order i (:id e))
                        [inst' o] (run-fn (:instance e) inp)]
                    [(conj acc (assoc e :instance inst'))
                     (assoc sensor-obs (:id e) o)]))
                [[] {}] (map-indexed vector entries))
        fused (fuse-observations obs-map)]
    [(assoc pipeline :sensors entries' :step (inc (long (:step pipeline)))) fused]))

(defn pipeline-observe
  "Observe one input per sensor and return [pipeline' fused-observation]."
  [pipeline inputs]
  (pipeline-run pipeline inputs observe))

(defn pipeline-encode
  "Encode one input per sensor and return [pipeline' fused-observation]."
  [pipeline inputs]
  (pipeline-run pipeline inputs encode))

(defn pipeline-reset [pipeline]
  (assoc pipeline
         :sensors (mapv #(update % :instance reset) (:sensors pipeline))
         :step 0))

(defn pipeline-close [pipeline]
  (if (:closed? pipeline)
    pipeline
    (assoc pipeline :closed? true
           :sensors (mapv #(update % :instance close) (:sensors pipeline)))))

(defn pipeline-describe [pipeline]
  (mapv (fn [e] {:id (:id e) :description (describe (:instance e))})
        (:sensors pipeline)))
