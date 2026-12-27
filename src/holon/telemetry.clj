(ns holon.telemetry
  "Generic, domain-free, read-only inspectability snapshots for engine
  components. Nothing here is called by default execution paths: snapshots
  are computed only when requested, never mutate their arguments, and do not
  consume RNG state. All snapshots carry :schema-version 1 and a :kind tag,
  contain only EDN-safe values (primitive arrays are summarized), and can be
  written as an EDN or JSONL event stream."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.string :as str]
            [holon.agent.attention :as attention]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.policy :as policy]
            [holon.free-energy :as fe]
            [holon.agent.q :as q]
            [holon.agent.value :as value]
            [holon.columns.temporal-memory :as tm]))

(set! *unchecked-math* true)

(def schema-version 1)

(def ^:private long-arr-class (Class/forName "[J"))
(def ^:private double-arr-class (Class/forName "[D"))
(def ^:private int-arr-class (Class/forName "[I"))
(def ^:private byte-arr-class (Class/forName "[B"))

;; --- numeric/histogram helpers ----------------------------------------------

(defn- finite? [x]
  (and (number? x)
       (let [d (double x)] (and (= d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn summary-stats
  "Numeric summary with nearest-rank quantiles: rank = ceil(p*n) clamped to
  1..n (p=0 maps to the minimum). Non-finite values are skipped; empty input
  yields zeros with :n 0."
  [xs]
  (let [v (vec (keep #(when (finite? %) (double %)) xs))
        n (count v)
        sorted (vec (sort v))
        q (fn [p]
            (if (zero? n)
              0.0
              (let [rank (long (Math/ceil (* (double p) (double n))))
                    idx (max 0 (min (dec n) (dec (max 1 rank))))]
                (double (nth sorted idx)))))
        mean (if (pos? n) (/ (reduce + 0.0 v) (double n)) 0.0)
        var (if (pos? n)
              (/ (reduce + 0.0 (map (fn [x] (let [d (- (double x) mean)] (* d d))) v))
                 (double n))
              0.0)]
    {:n n
     :min (if (pos? n) (double (first sorted)) 0.0)
     :max (if (pos? n) (double (last sorted)) 0.0)
     :mean (double mean)
     :sd (Math/sqrt (max 0.0 (double var)))
     :p50 (q 0.5)
     :p90 (q 0.9)
     :p99 (q 0.99)}))

(defn histogram
  "Fixed-width count histogram over [lo, hi]; values outside are clamped.
  Returns {:bins :lo :hi :counts}."
  ([xs bins] (histogram xs bins 0.0 1.0))
  ([xs bins lo hi]
   (let [bins (max 1 (long bins))
         lo (double lo)
         hi (double hi)
         width (/ (- hi lo) (double bins))
         counts (long-array bins)]
     (doseq [x xs :when (finite? x)]
       (let [v (double x)
             b (if (pos? width)
                 (long (Math/floor (/ (- v lo) width)))
                 (if (< v lo) -1 bins))
             b (max 0 (min (dec bins) b))]
         (aset counts b (inc (aget counts b)))))
     {:bins bins
      :lo lo
      :hi hi
      :counts (vec (for [i (range bins)] (aget counts i)))})))

(defn binary-entropy
  "Bernoulli entropy in nats for SDR occupancy fraction p."
  ^double [p]
  (let [p (max 0.0 (min 1.0 (double p)))]
    (if (or (<= p 0.0) (>= p 1.0))
      0.0
      (- (+ (* p (Math/log p)) (* (- 1.0 p) (Math/log (- 1.0 p))))))))

(defn distribution-entropy
  "Shannon entropy in nats of non-negative frequencies/counts."
  ^double [freqs]
  (let [vs (vec (keep (fn [x] (when (pos? (double x)) (double x))) freqs))
        total (reduce + 0.0 vs)]
    (if (pos? total) (fe/entropy (map #(/ (double %) total) vs)) 0.0)))

(defn array-bytes
  "Logical payload bytes of nested primitive arrays (bounded depth), useful
  for memory telemetry without serializing or mutating state."
  ([x] (array-bytes x 12))
  ([x depth]
   (cond
     (<= (long depth) 0) 0
     (instance? double-arr-class x) (* 8 (alength ^doubles x))
     (instance? long-arr-class x) (* 8 (alength ^longs x))
     (instance? int-arr-class x) (* 4 (alength ^ints x))
     (instance? byte-arr-class x) (alength ^bytes x)
     (map? x) (reduce + 0 (for [[k v] x]
                            (+ (array-bytes k (dec (long depth)))
                               (array-bytes v (dec (long depth))))))
     (or (vector? x) (set? x) (sequential? x))
     (reduce + 0 (map #(array-bytes % (dec (long depth))) x))
     :else 0)))

;; --- connections ------------------------------------------------------------

(defn- live-segment-ids [^longs seg-cell ^long seg-count]
  (loop [i 0 out (transient [])]
    (if (< i seg-count)
      (if (>= (aget seg-cell i) 0)
        (recur (inc i) (conj! out i))
        (recur (inc i) out))
      (persistent! out))))

(defn- segment-permanences [conn ^long seg]
  (let [^longs sh (:seg-head conn)
        ^longs sn (:syn-next conn)
        ^doubles sp (:syn-perm conn)
        n (alength sn)
        head (if (and (>= seg 0) (< seg (alength sh))) (aget sh seg) -1)]
    (loop [e (long head) steps 0 out []]
      (if (and (>= e 0) (< e (long n)) (< steps (max 1 (long n))))
        (recur (aget sn e) (inc steps) (conj out (double (aget sp e))))
        out))))

(defn connection-summary
  "Read-only structural/utilization snapshot of a connection set. Optional
  opts :connected-permanence, :max-segments-per-cell,
  :max-synapses-per-segment enable saturation counts."
  ([conn] (connection-summary conn {}))
  ([conn {:keys [connected-permanence max-segments-per-cell
                 max-synapses-per-segment]
           :or {connected-permanence 0.5}}]
   (let [^longs seg-cell (:seg-cell conn)
         seg-count (long (min (or (:seg-count conn) 0) (alength seg-cell)))
         seg-cap (long (or (:seg-cap conn) 0))
         syn-cap (long (or (:syn-cap conn) 0))
         syn-count-high (long (or (:syn-count conn) 0))
         live-segs (live-segment-ids seg-cell seg-count)
         ^longs seg-syn-counts (:seg-syn-count conn)
         per-seg-counts (mapv #(max 0 (long (aget seg-syn-counts (long %))))
                              live-segs)
         perms (vec (mapcat #(segment-permanences conn (long %)) live-segs))
         total-live (count perms)
         pcon (double connected-permanence)
         connected (count (filter #(>= (double %) pcon) perms))
         ^longs csc (:cell-seg-count conn)
         cell-counts (vec (for [i (range (alength csc))]
                            (max 0 (long (aget csc i)))))
         zero-cells (count (filter zero? cell-counts))
         maxseg (when (pos? (long (or max-segments-per-cell 0)))
                  (long max-segments-per-cell))
         maxsyn (when (pos? (long (or max-synapses-per-segment 0)))
                  (long max-synapses-per-segment))
         ^longs fh (:syn-free-head conn)
         ^longs sn (:syn-next conn)
         free (loop [e (if (pos? (alength fh)) (aget fh 0) -1)
                     steps 0 c 0]
                (if (and (>= e 0) (< e (long syn-cap))
                         (< steps (max 1 (long syn-cap))))
                  (recur (aget sn e) (inc steps) (inc c))
                  c))
         ^longs sh (:pre-head conn)
         posting-nonempty (count (filter #(>= (long %) 0)
                                         (for [i (range (alength sh))] (aget sh i))))]
     {:schema-version schema-version
      :kind :connections
      :segment-cap-bounded? (some? maxseg)
      :synapse-cap-bounded? (some? maxsyn)
      :capacities {:seg-cap seg-cap
                   :seg-high-water seg-count
                   :live-segments (count live-segs)
                   :syn-cap syn-cap
                   :syn-high-water syn-count-high
                   :live-synapses total-live
                   :free-synapse-slots free
                   :seg-utilization (if (pos? seg-cap)
                                      (/ (double (count live-segs)) (double seg-cap))
                                      0.0)
                   :syn-utilization (if (pos? syn-cap)
                                      (/ (double total-live) (double syn-cap))
                                      0.0)}
      :segments {:per-cell (assoc (summary-stats cell-counts)
                                  :zero zero-cells
                                  :max-segments-per-cell maxseg
                                  :segment-cap-bounded? (some? maxseg)
                                  :saturated (when maxseg
                                               (count (filter #(>= (long %) maxseg)
                                                              cell-counts))))
                 :per-segment-synapses (summary-stats per-seg-counts)
                 :max-synapses-per-segment maxsyn
                 :synapse-cap-bounded? (some? maxsyn)
                 :saturated-segments (when maxsyn
                                       (count (filter #(>= (long %) maxsyn)
                                                      per-seg-counts)))
                 :saturation-rate (when maxsyn
                                    (if (seq per-seg-counts)
                                      (/ (double (count (filter #(>= (long %) maxsyn)
                                                                per-seg-counts)))
                                         (double (count per-seg-counts)))
                                      0.0))}
      :synapses {:permanence (summary-stats perms)
                 :permanence-histogram (histogram perms 10)
                 :connected connected
                 :connected-permanence pcon
                 :connected-fraction (if (pos? total-live)
                                       (/ (double connected) (double total-live))
                                       0.0)}
      :posting-lists {:input-bits (alength sh)
                      :nonempty-heads posting-nonempty
                      :empty-heads (- (alength sh) posting-nonempty)}})))

;; --- temporal memory --------------------------------------------------------

(defn- longs->set ^java.util.HashSet [^longs a]
  (let [s (java.util.HashSet.)]
    (dotimes [i (alength a)]
      (.add s (Long/valueOf (aget a i))))
    s))

(defn- col-set ^java.util.HashSet [^longs a ^long cpc]
  (let [s (java.util.HashSet.)]
    (dotimes [i (alength a)]
      (.add s (Long/valueOf (quot (aget a i) cpc))))
    s))

(defn- counts-per-col [^longs a ^long ncols ^long cpc]
  (let [out (long-array ncols)]
    (dotimes [i (alength a)]
      (let [c (quot (aget a i) cpc)]
        (when (and (>= c 0) (< c ncols))
          (aset out c (inc (aget out c))))))
    (vec (for [i (range ncols)] (aget out i)))))

(defn temporal-activity
  "Current-step temporal-memory activity/counts and burst/prediction rates."
  [tm]
  (let [p (:params tm)
        cc (long (:column-count p 0))
        cpc (long (max 1 (:cells-per-column p 1)))
        ncells (* cc cpc)
        ^longs active (:active-cells tm)
        ^longs winner (:winner-cells tm)
        pred-cur (tm/get-predicted-cells tm)
        pred-next (tm/get-next-predicted-cells tm)
        ^longs pred-active (:predicted-active-cells tm)
        active-set (longs->set active)
        active-cols (col-set active cpc)
        pred-cols (col-set pred-cur cpc)
        burst-cols (count (remove #(.contains pred-cols %) active-cols))
        pacols (count (filter #(.contains active-cols %) pred-cols))
        pred-active-n (loop [i 0 c 0]
                        (if (< i (alength pred-active))
                          (recur (inc i)
                                 (if (.contains active-set (Long/valueOf (aget pred-active i)))
                                   (inc c) c))
                          c))
        active-n (alength active)
        active-per-col (counts-per-col active cc cpc)
        winner-per-col (counts-per-col winner cc cpc)
        total-active (max 1 (reduce + 0 active-per-col))
        load-freqs (map #(/ (double %) (double total-active)) active-per-col)
        n-active-cols (count active-cols)]
    {:columns cc
     :cells ncells
     :cells-per-column cpc
     :active-cells active-n
     :winner-cells (alength winner)
     :predicted-current-cells (alength ^longs pred-cur)
     :predicted-next-cells (alength ^longs pred-next)
     :predicted-active-cells (alength pred-active)
     :matched-active-predictions pred-active-n
     :active-columns n-active-cols
     :bursted-columns burst-cols
     :predicted-active-columns pacols
     :active-basal-segments (alength ^longs (:active-basal-segments tm))
     :active-apical-segments (alength ^longs (:active-apical-segments tm))
     :matching-basal-segments (alength ^longs (:matching-basal-segments tm))
     :matching-apical-segments (alength ^longs (:matching-apical-segments tm))
     :burst-rate (if (pos? n-active-cols)
                   (/ (double burst-cols) (double n-active-cols))
                   0.0)
     :prediction-accuracy (if (pos? active-n)
                            (/ (double pred-active-n) (double active-n))
                            0.0)
     :misprediction-rate (if (pos? active-n)
                           (- 1.0 (/ (double pred-active-n) (double active-n)))
                           0.0)
     :active-cells-per-column (summary-stats active-per-col)
     :winner-cells-per-column (summary-stats winner-per-col)
     :column-load-entropy (distribution-entropy load-freqs)}))

(defn temporal-memory-snapshot
  "Read-only temporal-memory + basal/apical connection utilization snapshot."
  [tm]
  (let [p (:params tm)
        cc (long (:column-count p 0))
        cpc (long (max 1 (:cells-per-column p 1)))
        ncells (* cc cpc)
        dead (count (:dead tm))
        basal (:basal tm)
        apical (:apical tm)
        pcon (double (:connected-permanence p 0.5))
        maxsyn (long (:max-synapses-per-segment p -1))
        maxseg (long (:max-segments-per-cell p 64))
        basal-snap (connection-summary basal
                                       {:connected-permanence pcon
                                        :max-synapses-per-segment maxsyn
                                        :max-segments-per-cell maxseg})
        apical-snap (connection-summary apical
                                        {:connected-permanence pcon
                                         :max-synapses-per-segment maxsyn
                                         :max-segments-per-cell maxseg})
        ^longs csc (:cell-seg-count basal)
        cell-segs (vec (for [i (range (alength csc))] (max 0 (long (aget csc i)))))
        used-cells (count (filter pos? cell-segs))
        live-cells (max 0 (- ncells dead))
        unused (max 0 (- live-cells used-cells))
        col-segs (vec (for [c (range cc)]
                        (reduce + 0 (for [k (range cpc)]
                                      (long (nth cell-segs (+ (* c cpc) k) 0))))))
        maxseg-obs (apply max 0 cell-segs)]
    {:schema-version schema-version
     :kind :temporal-memory
     :config {:mode (:mode p)
              :columns cc
              :cells ncells
              :cells-per-column cpc
              :activation-threshold (:activation-threshold p)
              :min-threshold (:min-threshold p)
              :reduced-basal-threshold (:reduced-basal-threshold p)
              :sample-size (:sample-size p)
              :connected-permanence pcon
              :max-synapses-per-segment maxsyn
              :apical-input-size (:apical-input-size p 0)
              :seed (:seed p)}
     :activity (temporal-activity tm)
     :dead-cells dead
     :unused-cells unused
     :live-cells live-cells
     :used-cells used-cells
     :segments-per-cell (assoc (summary-stats cell-segs)
                               :max-observed maxseg-obs
                               :zero (count (filter zero? cell-segs)))
     :segment-load-per-column (summary-stats col-segs)
     :connections {:basal basal-snap :apical apical-snap}
     :state-bytes (array-bytes tm)}))

(defn temporal-step-telemetry
  "Per-step temporal snapshot carrying schema/kind/step."
  ([tm] (temporal-step-telemetry tm 0))
  ([tm step]
   (-> (temporal-memory-snapshot tm)
       (assoc :kind :temporal-memory-step :step (long step)))))

(defn temporal-aggregate
  "Aggregate a sequence of temporal-memory step records."
  [records]
  (let [rs (vec records)]
    {:schema-version schema-version
     :kind :temporal-memory-aggregate
     :steps (count rs)
     :burst-rate (summary-stats (map #(get-in % [:activity :burst-rate]) rs))
     :prediction-accuracy
     (summary-stats (map #(get-in % [:activity :prediction-accuracy]) rs))
     :misprediction-rate
     (summary-stats (map #(get-in % [:activity :misprediction-rate]) rs))
     :active-cells (summary-stats (map #(get-in % [:activity :active-cells]) rs))
     :winner-cells (summary-stats (map #(get-in % [:activity :winner-cells]) rs))
     :predicted-active-cells
     (summary-stats (map #(get-in % [:activity :predicted-active-cells]) rs))
     :active-basal-segments
     (summary-stats (map #(get-in % [:activity :active-basal-segments]) rs))
     :matching-basal-segments
     (summary-stats (map #(get-in % [:activity :matching-basal-segments]) rs))}))

;; --- spatial pooler ---------------------------------------------------------

(defn spatial-pooler-snapshot
  "Read-only spatial-pooler structural/utilization snapshot: active/overlap
  duty cycles, boosts, dead/stalled/always-active counts, proximal
  connections and saturation. `:never-active` is nil for a pooler that does
  not count how often its columns were active (`:settle-wins` nil)."
  [sp]
  (if-let [senses (:senses sp)]
    {:schema-version schema-version :kind :sensory-regions
     :senses (into {} (map (fn [s] [(:modality s) (spatial-pooler-snapshot (:pooler s))])) senses)}
  (let [p (:params sp)
        ncols (long (:n-columns sp 0))
        input-size (long (:n-inputs sp 0))
        act-level (double (:activation-level p 0.02))
        target (max 1 (long (Math/round (* act-level (double ncols)))))
        prox (:proximal p)
        pcon (double (:perm-connected prox 0.2))
        maxsyn (long (:max-synapse-count prox 300))
        maxseg (long (:max-segments prox 1))
        conn (:proximal-sg sp)
        conn-snap (connection-summary conn
                                      {:connected-permanence pcon
                                       :max-synapses-per-segment maxsyn
                                       :max-segments-per-cell maxseg})
        ^doubles boosts (:boosts sp)
        ^doubles aduty (:active-duty-cycles sp)
        ^doubles oduty (:overlap-duty-cycles sp)
        boost-v (vec (for [i (range (alength boosts))] (aget boosts i)))
        ad-v (vec (for [i (range (alength aduty))] (aget aduty i)))
        od-v (vec (for [i (range (alength oduty))] (aget oduty i)))
        ts (long (:timestep sp 0))
        stalled-thr (* 0.25 act-level)
        stalled (count (filter #(< (double %) stalled-thr) ad-v))
        ;; a duty cycle starts at the activation level, so it is never zero
        never (when (:settle-wins prox) (count (filter zero? (:wins sp))))
        always (count (filter #(>= (double %) 0.9) ad-v))
        ^longs ssc (:seg-syn-count conn)
        at-cap (count (filter (fn [c]
                                (and (>= (long c) 0)
                                     (< (long c) (alength ssc))
                                     (>= (long (aget ssc (long c))) maxsyn)))
                              (range ncols)))]
    {:schema-version schema-version
     :kind :spatial-pooler
     :config {:column-dimensions (:column-dimensions sp)
              :input-dimensions (:input-dimensions sp)
              :columns ncols
              :input-size input-size
              :activation-level act-level
              :target-active-columns target
              :spatial-pooling (:spatial-pooling p)
              :stimulus-threshold (get-in p [:proximal :stimulus-threshold])
              :max-synapse-count maxsyn
              :max-segments-per-cell maxseg
              :connected-permanence pcon
              :duty-cycle-period (:duty-cycle-period p)
              :boost-active-duty-ratio (:boost-active-duty-ratio p)
              :max-boost (:max-boost p)}
     :timestep ts
     :boosts {:stats (summary-stats boost-v)
              :histogram (histogram boost-v 10 0.0 (max 2.0 (double (:max-boost p 1.5))))}
     :active-duty {:stats (summary-stats ad-v)
                   :histogram (histogram ad-v 10)}
     :overlap-duty {:stats (summary-stats od-v)
                    :histogram (histogram od-v 10)}
     :utilization {:never-active never
                   :stalled stalled
                   :always-active always
                   :stalled-threshold stalled-thr
                   :always-active-threshold 0.9
                   :stalled-rate (if (pos? ncols) (/ (double stalled) (double ncols)) 0.0)
                   :never-active-rate (when never (if (pos? ncols) (/ (double never) (double ncols)) 0.0))
                   :always-active-rate (if (pos? ncols) (/ (double always) (double ncols)) 0.0)}
     :proximal {:connections conn-snap
                :synapses-per-column (summary-stats
                                      (for [c (range ncols)]
                                        (if (and (>= c 0) (< c (alength ssc)))
                                          (max 0 (long (aget ssc c))) 0)))
                :columns-at-synapse-cap at-cap}
     :state-bytes (array-bytes sp)})))

(defn spatial-step-telemetry
  "Per-step spatial-pooler record from state `sp` and `step!` info."
  ([sp info] (spatial-step-telemetry sp info 0))
  ([sp info step]
   (let [p (:params sp)
         ncols (long (:n-columns sp 0))
         act-level (double (:activation-level p 0.02))
         target (max 1 (long (Math/round (* act-level (double ncols)))))
         ^longs active (:active-columns info)
         ^longs overlaps (:overlaps info)
         ^doubles boost-arr (:boosts info)
         nact (alength active)
         act-vec (vec (for [i (range nact)] (long (aget active i))))
         pfrac (if (pos? ncols) (/ (double nact) (double ncols)) 0.0)
         stim (long (get-in p [:proximal :stimulus-threshold] 2))
         ov-vals (vec (for [i (range (alength overlaps))] (long (aget overlaps i))))
         overlaps-n (count (filter #(>= (long %) stim) ov-vals))
         excess (max 0 (- (long overlaps-n) (long target)))
         pressure (if (pos? target) (/ (double excess) (double target)) 0.0)]
     {:schema-version schema-version
      :kind :spatial-pooler-step
      :step (long step)
      :timestep (long (:timestep sp 0))
      :active-count nact
      :active-columns act-vec
      :active-fraction pfrac
      :target-active-columns target
      :selection-saturated? (pos? excess)
      :selection-pressure (double pressure)
      :excess-overlapping-columns excess
      :stimulus-threshold stim
      :overlapping-columns overlaps-n
      :entropy (binary-entropy pfrac)
      :overlap (summary-stats ov-vals)
      :boosts (if boost-arr
                (summary-stats (for [i (range (alength boost-arr))] (aget boost-arr i)))
                (summary-stats []))})))

(defn spatial-aggregate
  "Aggregate spatial-pooler step records including distinct SDR patterns,
  collision rate, pattern entropy, occupancy and saturated-step rate."
  [records]
  (let [rs (vec records)
        patterns (mapv :active-columns rs)
        freq (frequencies patterns)
        n (count rs)
        distinct (count freq)
        ent (distribution-entropy (vals freq))
        sat (count (filter :selection-saturated? rs))]
    {:schema-version schema-version
     :kind :spatial-pooler-aggregate
     :steps n
     :distinct-patterns distinct
     :pattern-collision-rate (if (pos? n) (- 1.0 (/ (double distinct) (double n))) 0.0)
     :pattern-entropy (double ent)
     :active-count (summary-stats (map :active-count rs))
     :active-fraction (summary-stats (map :active-fraction rs))
     :entropy (summary-stats (map :entropy rs))
     :overlap-mean (summary-stats (map #(get-in % [:overlap :mean]) rs))
     :boosts-mean (summary-stats (map #(get-in % [:boosts :mean]) rs))
     :overlapping-columns (summary-stats (map :overlapping-columns rs))
     :selection-pressure (summary-stats (map :selection-pressure rs))
     :excess-overlapping-columns (summary-stats (map :excess-overlapping-columns rs))
     :saturated-steps sat
     :saturation-step-rate (if (pos? n) (/ (double sat) (double n)) 0.0)}))

;; --- agent / RL snapshots ---------------------------------------------------

(defn- weights-summary [arrays]
  (let [vals (mapcat (fn [^doubles a]
                       (when a
                         (for [i (range (alength a))] (aget a i))))
                     arrays)]
    (summary-stats vals)))

(defn- policy-trace-summary [policy]
  (let [cap (long (or (:trace-cap policy 4096) 4096))
        gs (:groups policy)
        per (vec (for [g gs
                       :let [id (:id g)
                             n (long (policy/trace-count policy id))]]
                   {:id id
                    :actions (long (or (:actions g) 0))
                    :trace-entries n
                    :trace-cap cap
                    :cap-hit? (>= n cap)}))
        total (reduce + 0 (map :trace-entries per))
        cap-total (* cap (max 1 (count per)))]
    {:trace-cap cap
     :trace-prune (:trace-prune policy)
     :groups per
     :trace-entries total
     :trace-occupancy (if (pos? cap-total) (/ (double total) (double cap-total)) 0.0)
     :cap-hit-groups (count (filter :cap-hit? per))}))

(defn policy-snapshot
  "Read-only policy/weights/trace snapshot."
  [policy]
  (let [weights (map :weights (:groups policy))
        tr (policy-trace-summary policy)]
    {:schema-version schema-version
     :kind :policy
     :n-inputs (:n-inputs policy)
     :step (:step policy)
     :eta (:eta policy)
     :lambda (:lambda policy)
     :gamma (:gamma policy)
     :tau (:tau policy)
     :epsilon (:epsilon policy)
     :advantage-baseline-enabled? (some? (:advantage-baseline policy))
     :advantage-scale-enabled? (some? (:advantage-scale policy))
     :trace-cap (:trace-cap policy)
     :trace-entries (:trace-entries tr)
     :trace-occupancy (:trace-occupancy tr)
     :cap-hit-groups (:cap-hit-groups tr)
     :groups (:groups tr)
     :weights (weights-summary weights)}))

(defn value-snapshot
  "Read-only critic/value snapshot including trace occupancy and weights."
  [critic]
  (let [vals (when-let [^doubles w (:weights critic)]
               (for [i (range (alength w))] (aget w i)))
        cap 4096
        tc (long (or (value/trace-count critic) 0))]
    {:schema-version schema-version
     :kind :value
     :n (:n critic)
     :alpha (:alpha critic)
     :gamma (:gamma critic)
     :lambda (:lambda critic)
     :visit-kappa (:visit-kappa critic)
     :trace-count tc
     :trace-cap cap
     :trace-occupancy (if (pos? cap) (/ (double tc) (double cap)) 0.0)
     :trace-norm (double (if (and (:traces critic) (seq (:traces critic)))
                           (value/trace-norm critic)
                           0.0))
     :weights (summary-stats vals)}))

(defn q-snapshot
  "Read-only Q-actor (engine) snapshot with per-group dense weights and
  sparse traces."
  [qa]
  (let [gs (:groups qa)
        cap (long (or (:trace-cap qa 4096) 4096))
        per (vec (for [i (range (count gs))
                       :let [g (nth gs i)
                             n (long (q/trace-count qa i))]]
                   {:id (:id g)
                    :actions (long (:actions g))
                    :trace-entries n
                    :trace-cap cap
                    :trace-occupancy (if (pos? cap) (/ (double n) (double cap)) 0.0)
                    :cap-hit? (>= n cap)
                    :trace-keys (count (q/trace-keys qa i))}))
        total (reduce + 0 (map :trace-entries per))
        cap-total (* cap (max 1 (count per)))]
    {:schema-version schema-version
     :kind :q-actor
     :n-inputs (:n-inputs qa)
     :step (:step qa)
     :lambda (:lambda qa)
     :gamma (:gamma qa)
     :eta (:eta qa)
     :epsilon (:epsilon qa)
     :trace-cap cap
     :trace-prune (:trace-prune qa)
     :trace-entries total
     :trace-occupancy (if (pos? cap-total) (/ (double total) (double cap-total)) 0.0)
     :cap-hit-groups (count (filter :cap-hit? per))
     :groups per
     :weights (weights-summary (map :w gs))}))

(defn attention-snapshot
  "Read-only attention/ECAN snapshot: focus, STI/salience distribution and
  learned/observed source counts."
  [attn]
  (when attn
    (let [items (:items attn {})
          focus (vec (attention/focus attn {}))
          vals (fn [k] (for [[_ it] items] (double (get it k 0.0))))]
      {:schema-version schema-version
       :kind :attention
       :budget (:budget attn)
       :item-count (count items)
       :fund (double (:fund attn 0.0))
       :total-sti (double (attention/total-sti attn))
       :focus focus
       :focus-count (count focus)
       :sti (summary-stats (vals :sti))
       :lti (summary-stats (vals :lti))
       :salience (summary-stats (vals :salience))
       :learned-salience (summary-stats (vals :learned-salience))
       :observed-salience (summary-stats (vals :observed-salience))
       :novelty (summary-stats (vals :novelty))
       :learned-items (count (filter #(pos? (double %))
                                     (vals :learned-salience)))
       :observed-items (count (filter #(pos? (double %))
                                      (vals :observed-salience)))
       :link-pairs (reduce + 0 (for [[_ ls] (:links attn {})] (count ls)))
       :assoc-pairs (count (:assoc attn {}))})))

(defn arbiter-snapshot
  "Read-only Bayesian arbiter snapshot with per-candidate posterior
  mean/variance/precision summaries and active/archived candidate sets."
  [arb]
  (when arb
    (let [ids (arbiter/active-candidates arb)
          archived (arbiter/archived-candidates arb)
          cand (into {}
                     (for [id ids
                           :let [st (arbiter/candidate-state arb id)
                                 mu-v (vec (:mu st))
                                 va-v (vec (:var st))
                                 pr-v (vec (for [v va-v]
                                             (/ 1.0 (+ (double v) 1.0e-12))))]]
                       [id {:mu-summary (summary-stats mu-v)
                            :var-summary (summary-stats va-v)
                            :precision-summary (summary-stats pr-v)
                            :mu mu-v
                            :var va-v
                            :precision pr-v}]))]
      {:schema-version schema-version
       :kind :arbiter
       :feature-width (:feature-width arb)
       :clock (:clock arb)
       :explore (:explore arb)
       :tau (:tau arb)
       :prior-var (:prior-var arb)
       :sigma2 (:sigma2 arb)
       :forget (:forget arb)
       :active-ids ids
       :archived-ids archived
       :active-count (count ids)
       :archived-count (count archived)
       :candidates cand})))

(defn modulators-snapshot [mods]
  (when mods
    {:schema-version schema-version
     :kind :modulators
     :values (into {} (for [[k v] mods]
                        [k (if (number? v) (double v) v)]))}))

(defn credit-snapshot [credit]
  (when credit
    {:schema-version schema-version
     :kind :credit
     :w-drive (:w-drive credit)
     :w-env (:w-env credit)
     :w-feedback (:w-feedback credit)
     :scale-rate (:scale-rate credit)
     :scale-floor (:scale-floor credit)
     :ema (:ema credit)
     :scale (:scale credit)
     :last-raw (:last-raw credit)
     :channel-ema (:channel-ema credit)
     :reward-centering (:reward-centering credit)}))

(defn agent-snapshot
  "Read-only snapshot of a loop agent's policy/value/Q/attention/credit/
  modulator/arbiter state."
  [a]
  {:schema-version schema-version
   :kind :agent
   :step (:step a)
   :n-inputs (:n-inputs a)
   :n-needs (count (:needs a []))
   :values (into {} (for [[k v] (:values a)]
                      [k (if (number? v) (double v) v)]))
   :last-reward (:last-reward a)
   :episode-reward (:episode-reward a)
   :total-reward (:total-reward a)
   :feedback (:feedback a)
   :policy (when (:policy a) (policy-snapshot (:policy a)))
   :critic (when (:critic a) (value-snapshot (:critic a)))
   :q-actor (when (:q-actor a) (q-snapshot (:q-actor a)))
   :attention (attention-snapshot (:attention a))
   :modulators (modulators-snapshot (:mods a))
   :credit (credit-snapshot (:credit a))
   :arbiter (when (:arbiter a) (arbiter-snapshot (:arbiter a)))})

(defn- probs-vec [p]
  (if (instance? double-arr-class p)
    (vec (for [i (range (alength ^doubles p))] (aget ^doubles p i)))
    (vec p)))

(defn- probs-summary [probs]
  (let [ps (mapv probs-vec probs)
        n (count ps)]
    {:entropy (if (pos? n)
                (/ (reduce + 0.0 (map fe/entropy ps)) (double n))
                0.0)
     :confidence (if (pos? n)
                   (/ (reduce + 0.0
                              (map (fn [v]
                                     (if (seq v) (reduce max 0.0 (map double v)) 0.0))
                                   ps))
                      (double n))
                   0.0)}))

(defn agent-step-telemetry
  "Per-decision agent record built from post-step agent state and loop info."
  ([agent info] (agent-step-telemetry agent info 0))
  ([agent info step]
   (let [probs (:probs info)
         ps (probs-summary probs)
         actions (:actions info)
         focus (:focus info)]
     {:schema-version schema-version
      :kind :agent-step
      :step (long step)
      :agent-step (:step agent)
      :actions (vec actions)
      :action-count (count actions)
      :action-entropy (:entropy ps)
      :action-confidence (:confidence ps)
      :focus (vec focus)
      :focus-count (count focus)
      :phi-count (if-let [^longs phi (:phi info)] (alength phi) 0)
      :reward (:reward info)
      :env-reward (:env-reward info)
      :goal-reward (:goal-reward info)
      :feedback (:feedback info)
      :done? (:done? info)
      :tau (:tau info)
      :eta (:eta info)
      :attention-budget (:attention-budget info)
      :delta (:delta info)
      :advantage (:advantage info)
      :update-signal (:update-signal info)
      :v-s (:v-s info)
      :v-s2 (:v-s2 info)
      :critic-trace-norm (:critic-trace-norm info)
      :critic-alpha-stats (:critic-alpha-stats info)
      :credit-state (:credit-state info)
      :group-stats (:group-stats info)
      :modulators (:mods info)})))

(defn agent-aggregate
  "Aggregate per-decision agent telemetry records."
  [records]
  (let [rs (vec records)]
    {:schema-version schema-version
     :kind :agent-aggregate
     :steps (count rs)
     :reward (summary-stats (map :reward rs))
     :env-reward (summary-stats (map :env-reward rs))
     :goal-reward (summary-stats (map :goal-reward rs))
     :delta (summary-stats (map :delta rs))
     :advantage (summary-stats (map :advantage rs))
     :critic-trace-norm (summary-stats (map :critic-trace-norm rs))
     :action-entropy (summary-stats (map :action-entropy rs))
     :action-confidence (summary-stats (map :action-confidence rs))
     :focus-count (summary-stats (map :focus-count rs))
     :phi-count (summary-stats (map :phi-count rs))}))

;; --- model/lattice/GLA/region structural snapshots -------------------------

(defn region-state-snapshot
  "Read-only structural/epoch summary of a region state map."
  [state]
  (let [cs (:codespace state)
        slots (:slots cs)]
    {:schema-version schema-version
     :kind :state-snapshot
     :columns (count (:columns state))
     :state-regions (count (:regions state))
     :active-columns (count (:active-columns state))
     :archived-regions (count (:archived-regions state))
     :pending (count (:pending state))
     :ledger-entries (count (:ledger state))
     :epochs {:observation (:observation-epoch state)
              :stream (:stream-event-index state)
              :state-map (get state (keyword "region-map-epoch"))
              :output (:output-epoch state)}
     :codespace {:capacity (:capacity cs)
                 :slots (count slots)
                 :owners (count (:owners cs))
                 :version (:version cs)
                 :tombstones (count (:tombstones cs))}
     :state-bytes (array-bytes state)}))

(defn lattice-model-snapshot
  "Read-only structural summary of a lattice model."
  [model]
  (let [cfg (:config model)
        nodes (:nodes model)]
    {:schema-version schema-version
     :kind :lattice-model
     :nodes (count nodes)
     :channels (:channels cfg)
     :forecast-mode (:forecast-mode cfg)
     :order-count (count (:order model []))
     :decays (vec (:decays cfg))
     :bottom-up (vec (sort-by str (:bottom-up cfg #{})))
     :unit (:unit model)
     :state-bytes (array-bytes model)}))

(defn gla-model-snapshot
  "Read-only structural summary of a GLA model."
  [model]
  (let [params (:params model)
        sizes (into {} (for [[k v] params]
                         [k (cond
                              (instance? double-arr-class v) (alength ^doubles v)
                              (instance? long-arr-class v) (alength ^longs v)
                              (instance? int-arr-class v) (alength ^ints v)
                              :else 0)]))]
    {:schema-version schema-version
     :kind :gla-model
     :vocab (:vocab model)
     :d-in (:d-in model)
     :d-k (:d-k model)
     :d-v (:d-v model)
     :d-ff (:d-ff model)
     :swa-window (:swa-window model)
     :d-swa (:d-swa model)
     :step (:step model)
     :param-sizes sizes
     :parameter-count (reduce + 0 (vals sizes))
     :state-bytes (array-bytes model)}))

;; --- event streams and aggregation ------------------------------------------

(defn- write-lines! [path records serialize]
  (let [f (java.io.File. ^String path)]
    (when-let [parent (.getParentFile f)]
      (.mkdirs parent))
    (spit f (str (str/join "\n" (map serialize records)) "\n")))
  (count records))

(defn- read-lines [path parse]
  (if (.exists (java.io.File. ^String path))
    (vec (for [line (str/split-lines (slurp path))
               :when (not (str/blank? line))]
           (parse line)))
    []))

(defn write-edn-lines!
  "Write records as one EDN map per line; creates parent directories."
  [path records]
  (write-lines! path records pr-str))

(defn read-edn-lines
  "Read EDN-line records written by write-edn-lines!; missing file -> []."
  [path]
  (read-lines path edn/read-string))

(defn json-safe
  "Recursively convert telemetry data to JSON-safe values: keyword keys/values
  become strings, non-keyword map keys are pr-str'd, sets become vectors."
  [x]
  (cond
    (nil? x) nil
    (or (string? x) (number? x) (boolean? x)) x
    (keyword? x) (name x)
    (symbol? x) (str x)
    (map? x) (into {}
                   (for [[k v] x]
                     [(if (keyword? k) (name k) (pr-str k))
                      (json-safe v)]))
    (set? x) (mapv json-safe (sort-by pr-str x))
    (sequential? x) (mapv json-safe x)
    :else (str x)))

(defn write-jsonl!
  "Write records as one JSON object per line after json-safe conversion."
  [path records]
  (write-lines! path records #(json/write-str (json-safe %))))

(defn read-jsonl
  "Read JSONL records; missing file -> []."
  [path]
  (read-lines path #(json/read-str % :key-fn keyword)))

(defn aggregate-records
  "Aggregate a heterogeneous telemetry record vector by kind."
  [records]
  (let [rs (vec records)
        by (group-by :kind rs)]
    {:schema-version schema-version
     :kind :telemetry-aggregate
     :records (count rs)
     :counts (into {} (for [[k v] by] [k (count v)]))
     :spatial (when (seq (:spatial-pooler-step by))
                (spatial-aggregate (:spatial-pooler-step by)))
     :temporal (when (seq (:temporal-memory-step by))
                 (temporal-aggregate (:temporal-memory-step by)))
     :agent (when (seq (:agent-step by))
              (agent-aggregate (:agent-step by)))}))

(defn timed
  "Call thunk f and return [result elapsed-ms] for opt-in phase timing."
  [f]
  (let [t0 (System/nanoTime)
        r (f)]
    [r (/ (double (- (System/nanoTime) t0)) 1.0e6)]))

(defn- pooler-indicators
  "The indicators of one pooler, from its snapshot."
  [sp]
  (let [u (:utilization sp)
        columns (long (or (get-in sp [:config :columns]) 0))
        never (long (or (:never-active u) 0))
        stalled (long (:stalled u 0))
        always (long (:always-active u 0))
        always-rate (double (:always-active-rate u 0.0))
        at-cap (long (or (get-in sp [:proximal :columns-at-synapse-cap]) 0))]
    {:under-capacity? (or (pos? at-cap) (>= always-rate 0.2))
     :over-capacity? (and (pos? columns)
                          (>= (max never stalled) (* 0.5 (double columns))))
     :saturated? (pos? at-cap)
     :deep-columns at-cap
     :dead-columns never
     :stalled-columns stalled
     :always-active-columns always
     :columns-at-synapse-cap at-cap}))

(defn- spatial-indicators
  "The indicators of a pooler, or of the poolers of several senses together:
  their counts are added, a flag is set if it is for any of them, and :senses
  has those of each."
  [{:keys [senses] :as sp}]
  (if senses
    (let [each (update-vals senses pooler-indicators)]
      (assoc (apply merge-with #(if (boolean? %1) (or %1 %2) (+ (long %1) (long %2)))
                    (vals each))
             :senses each))
    (pooler-indicators sp)))

(defn capacity-indicators
  "Informational under/over-capacity indicators derived from snapshots.
  `:under-capacity?` means pressure/too small or faulty (dead fraction/burst/
  bounded-cap saturation for TM; synapse-cap/competition pressure for SP;
  near-full or cap-hit trace tables for RL). `:over-capacity?` means unused
  headroom (unused TM cells, never-active/stalled SP columns, mostly empty RL
  trace tables). With a pooler for each sense, those of SP cover all of them,
  and its `:senses` has the ones of each. These are not gates; see
  capacity-health for rejection of under-capacity pressure."
  [snaps]
  (let [sp (:spatial-pooler snaps)
        tm (:temporal-memory snaps)
        pol (:policy snaps)
        value (:value snaps)
        qa (:q-actor snaps)
        agent (:agent snaps)
        attention (:attention snaps)
        base {:schema-version schema-version :kind :capacity-indicators}
        base (if sp (assoc base :spatial-pooler (spatial-indicators sp)) base)
        base (if tm
               (let [a (:activity tm)
                     b (get-in tm [:connections :basal])
                     live (max 0 (long (:live-cells tm 0)))
                     dead (long (:dead-cells tm 0))
                     unused (long (:unused-cells tm 0))
                     total (max 1 (+ live dead))
                     live-den (max 1 live)
                     dead-frac (/ (double dead) (double total))
                     unused-frac (/ (double unused) (double live-den))
                     sat-seg (get-in b [:segments :saturated-segments])
                     sat-cell (get-in b [:segments :per-cell :saturated])
                     sat-rate (get-in b [:segments :saturation-rate])
                     bounded? (or (true? (get-in b [:segments :synapse-cap-bounded?]))
                                  (true? (get-in b [:segments :per-cell :segment-cap-bounded?])))
                     pressure-sat (or (pos? (long (or sat-seg 0)))
                                      (pos? (long (or sat-cell 0)))
                                      (and bounded? (pos? (double (or sat-rate 0.0)))))
                     ;; Burst is capacity pressure only when headroom is low;
                     ;; high burst with mostly unused cells is a prediction/
                     ;; learning issue, not an undersized TM.
                     under? (or (and (>= (double (:burst-rate a 0.0)) 0.5)
                                     (< unused-frac 0.5))
                                (>= dead-frac 0.25)
                                pressure-sat)
                     over? (>= unused-frac 0.5)]
                 (assoc base :temporal-memory
                        {:under-capacity? under?
                         :over-capacity? over?
                         :saturated? pressure-sat
                         :burst-rate (double (:burst-rate a 0.0))
                         :prediction-accuracy (double (:prediction-accuracy a 0.0))
                         :unused-cells unused
                         :dead-cells dead
                         :live-cells live
                         :used-cells (long (:used-cells tm 0))
                         :dead-fraction dead-frac
                         :unused-fraction unused-frac
                         :cap-bounded? bounded?
                         :saturated-segments sat-seg
                         :saturated-cells sat-cell
                         :live-synapses (long (or (get-in b [:capacities :live-synapses]) 0))
                         :live-segments (long (or (get-in b [:capacities :live-segments]) 0))}))
               base)
        base (if pol
               (let [occ (double (:trace-occupancy pol 0.0))
                     hits (long (:cap-hit-groups pol 0))]
                 (assoc base :policy
                        {:under-capacity? (or (>= occ 0.8) (pos? hits))
                         :over-capacity? (< occ 0.1)
                         :saturated? (or (pos? hits) (>= occ 0.95))
                         :trace-occupancy occ
                         :cap-hit-groups hits}))
               base)
        base (if (or value qa)
               (let [vocc (double (or (:trace-occupancy value) 0.0))
                     qocc (double (or (:trace-occupancy qa) 0.0))
                     qhits (long (or (:cap-hit-groups qa) 0))
                     q? (some? qa)
                     v? (some? value)]
                 (assoc base :rl
                        {:value-trace-occupancy vocc
                         :q-trace-occupancy qocc
                         :q-cap-hit-groups qhits
                         :q-under-capacity? (and q? (or (>= qocc 0.8) (pos? qhits)))
                         :q-over-capacity? (and q? (< qocc 0.1))
                         :q-saturated? (and q? (or (pos? qhits) (>= qocc 0.95)))
                         :value-under-capacity? (and v? (>= vocc 0.8))
                         :value-over-capacity? (and v? (< vocc 0.1))
                         :value-saturated? (and v? (>= vocc 0.95))}))
               base)
        base (if agent
               (assoc base :agent {:episode-reward (:episode-reward agent)})
               base)]
    (if attention
      (assoc base :attention {:focus-count (:focus-count attention)
                              :item-count (:item-count attention)})
      base)))

(defn health-assessment
  "Assess whether snapshots show capacity/pressure health problems. Rejects
  under-capacity pressure (burst/dead/bounded saturation, SP pressure, RL
  near-full/cap-hit traces) while allowing unused headroom (over-capacity
  flags). Missing snapshots yield an unhealthy result; use
  `healthy-snapshots?` for per-run collections."
  [snaps]
  (let [ind (capacity-indicators snaps)
        reasons (vec (concat
                      (when (get-in ind [:spatial-pooler :under-capacity?])
                        [:spatial-under-capacity])
                      (when (get-in ind [:temporal-memory :under-capacity?])
                        [:temporal-memory-under-capacity])
                      (when (get-in ind [:policy :under-capacity?])
                        [:policy-under-capacity])
                      (when (get-in ind [:rl :q-under-capacity?])
                        [:q-under-capacity])
                      (when (get-in ind [:rl :value-under-capacity?])
                        [:value-under-capacity])))
        present? (boolean (some #(contains? snaps %) [:spatial-pooler :temporal-memory
                                                           :policy :value :q-actor]))]
    {:schema-version schema-version
     :kind :health-assessment
     :healthy? (and present? (empty? reasons))
     :reasons (if present? reasons [:no-snapshots])
     :indicators ind}))

(defn healthy-snapshots?
  "True only when `snapshots` is non-empty and every snapshot map passes
  `health-assessment`."
  [snapshots]
  (let [xs (cond
             (nil? snapshots) []
             (map? snapshots) [snapshots]
             (sequential? snapshots) (vec snapshots)
             :else [])]
    (boolean
     (and (seq xs)
          (every? #(boolean (:healthy? (health-assessment %))) xs)))))


;; --- learning-health diagnostics --------------------------------------------

(defn- first-num [xs]
  (first (filter #(and (number? %) (= (double %) (double %))
                       (< (Math/abs (double %)) Double/POSITIVE_INFINITY))
                 xs)))

(defn- episode-reward [row]
  (first-num [(:reward row)
              (get-in row [:episode-row :reward])
              (get-in row [:episode :reward])
              (get-in row [:metrics :reward])]))

(defn- tm-snapshot [row]
  (or (get-in row [:snapshots :temporal-memory])
      (when (= :temporal-memory (:kind row)) row)
      (when (:activity row) row)))

(defn- snapshots-of [row]
  (cond
    (map? (:snapshots row)) (:snapshots row)
    (map? (:snapshots (:episode-row row))) (:snapshots (:episode-row row))
    :else nil))

(defn- learning-series [rows]
  (let [per (vec
             (for [row rows]
               (let [snaps (snapshots-of row)
                     tm (tm-snapshot row)
                     act (:activity tm)
                     pol (:policy snaps)
                     val (:value snaps)
                     qa (:q-actor snaps)
                     learner (:learner row)
                     acc (first-num [(:prediction-accuracy row)
                                     (:tm-prediction-accuracy row)
                                     (get-in row [:metrics :prediction-accuracy])
                                     (:prediction-accuracy act)])
                     burst (first-num [(:burst-rate row)
                                       (:tm-burst-rate row)
                                       (get-in row [:metrics :burst-rate])
                                       (:burst-rate act)])
                     ent (first-num [(:action-entropy row)
                                     (get-in row [:metrics :action-entropy])])
                     occ-cands (keep #(when (number? %) (double %))
                                     [(:trace-occupancy row)
                                      (:policy-trace-occupancy row)
                                      (:critic-trace-occupancy row)
                                      (:q-trace-occupancy row)
                                      (:trace-occupancy pol)
                                      (:trace-occupancy val)
                                      (:trace-occupancy qa)
                                      (:trace-occupancy learner)])
                     occ (when (seq occ-cands) (reduce max occ-cands))
                     norm-cands (keep #(when (number? %) (double %))
                                     [(:trace-norm row)
                                      (:policy-trace-norm row)
                                      (:critic-trace-norm row)
                                      (:trace-norm val)
                                      (:trace-norm qa)
                                      (:trace-norm learner)])
                     norm (when (seq norm-cands) (reduce max norm-cands))
                     used (first-num [(:tm-used-cells row)
                                      (:used-cells row)
                                      (:used-cells tm)])
                     unused (first-num [(:tm-unused-cells row)
                                        (:unused-cells row)
                                        (:unused-cells tm)])
                     live (first-num [(:live-cells tm)
                                      (when (and used unused) (+ used unused))])
                     used-frac (if (and used live (pos? (double live)))
                                 (/ (double used) (double live))
                                 nil)]
                 {:reward (episode-reward row)
                  :prediction-accuracy acc
                  :burst-rate burst
                  :action-entropy ent
                  :trace-occupancy occ
                  :trace-norm norm
                  :used-fraction used-frac
                  :policy-trace-occupancy
                  (first-num [(:policy-trace-occupancy row)
                              (:trace-occupancy pol)])
                  :critic-trace-occupancy
                  (first-num [(:critic-trace-occupancy row)
                              (:trace-occupancy val)])
                  :q-trace-occupancy
                  (first-num [(:q-trace-occupancy row)
                              (:trace-occupancy qa)
                              (:trace-occupancy learner)])})))
        col (fn [k] (mapv k per))]
    {:reward (col :reward)
     :prediction-accuracy (col :prediction-accuracy)
     :burst-rate (col :burst-rate)
     :action-entropy (col :action-entropy)
     :trace-occupancy (col :trace-occupancy)
     :trace-norm (col :trace-norm)
     :used-fraction (col :used-fraction)
     :policy-trace-occupancy (col :policy-trace-occupancy)
     :critic-trace-occupancy (col :critic-trace-occupancy)
     :q-trace-occupancy (col :q-trace-occupancy)}))

(defn- rolling-means [xs window]
  (let [w (max 1 (long window))
        n (count xs)]
    (vec (for [i (range n)]
           (let [from (max 0 (- (inc i) w))
                 vals (vec (keep #(when (finite? %) (double %))
                                 (subvec xs from (inc i))))]
             (if (seq vals)
               (/ (reduce + 0.0 vals) (double (count vals)))
               nil))))))

(defn progress-diagnostics
  "Reward progress status from block/rolling means with noise-scaled
  thresholds: :insufficient-data, :improving, :plateaued or
  :peaked-declining. Noise is the pooled within-block standard error
  (pooled within-block variance / sqrt(block-size)), so clean slopes do not
  inflate their own threshold; explicit non-negative finite :noise overrides
  it. opts: :min-episodes 6, :block-size 3, :window 6, :patience 1,
  :min-delta 0.0, :noise-k 1.0, :noise optional."
  [reward-series opts]
  (let [min-ep (long (:min-episodes opts 6))
        bs (max 1 (long (:block-size opts 3)))
        window (max 1 (long (:window opts 6)))
        patience (max 1 (long (:patience opts 1)))
        min-delta (double (:min-delta opts 0.0))
        noise-k (double (:noise-k opts 1.0))
        all-rewards (vec reward-series)
        valid (vec (keep #(when (finite? %) (double %)) all-rewards))
        n (count valid)
        rolling (rolling-means all-rewards window)
        nblocks (quot n bs)
        chunks (vec (for [b (range nblocks)]
                      (subvec valid (* b bs) (* (inc b) bs))))
        blocks (vec (for [b (range nblocks)
                          :let [chunk (nth chunks b)
                                m (/ (reduce + 0.0 chunk) (double bs))]]
                      {:block b :start (* b bs) :end (* (inc b) bs)
                       :n bs :mean m}))
        block-means (mapv :mean blocks)
        block-stats (summary-stats block-means)
        reward-stats (summary-stats valid)
        block-sd (double (:sd block-stats))
        reward-sd (double (:sd reward-stats))
        within-ss (reduce + 0.0
                          (for [i (range nblocks)
                                :let [chunk (nth chunks i)
                                      m (double (nth block-means i))]]
                            (reduce + 0.0 (map (fn [x]
                                                 (let [d (- (double x) m)] (* d d)))
                                               chunk))))
        dof (* nblocks (max 0 (dec bs)))
        within-sd (if (pos? dof)
                    (Math/sqrt (/ within-ss (double dof)))
                    0.0)
        within-se (* within-sd (Math/sqrt (/ 2.0 (double bs))))
        explicit-noise (:noise opts)
        explicit? (and (finite? explicit-noise)
                       (>= (double explicit-noise) 0.0))
        noise (if explicit? (double explicit-noise) within-se)
        noise-source (if explicit? :explicit :within-block)
        threshold (max min-delta (* noise-k noise))
        recent (if (seq valid)
                 (let [from (max 0 (- n window))]
                   (/ (reduce + 0.0 (subvec valid from n))
                      (double (- n from))))
                 nil)
        prior (if (> n window)
                (let [hi (- n window)
                      lo (max 0 (- hi window))]
                  (/ (reduce + 0.0 (subvec valid lo hi))
                     (double (- hi lo))))
                nil)
        diffs (vec (for [i (range 1 (count block-means))]
                     (- (double (nth block-means i))
                        (double (nth block-means (dec i))))))
        recent-diffs (if (>= (count diffs) patience)
                       (subvec diffs (- (count diffs) patience))
                       [])
        enough? (and (>= n min-ep)
                     (>= (count blocks) (inc patience)))
        up? (and enough? (every? #(> (double %) threshold) recent-diffs))
        down? (and enough? (every? #(< (double %) (- threshold)) recent-diffs))
        last-mean (when (seq block-means) (peek block-means))
        prior-block-means (if (seq block-means) (pop block-means) [])
        best-prior (when (seq prior-block-means)
                     (apply max prior-block-means))
        peak-gap (if (and best-prior last-mean)
                   (max 0.0 (- (double best-prior) (double last-mean)))
                   0.0)
        status (cond
                 (not enough?) :insufficient-data
                 (and down? (> peak-gap threshold)) :peaked-declining
                 up? :improving
                 down? :peaked-declining
                 :else :plateaued)]
    {:status status
     :n-episodes n
     :min-episodes min-ep
     :block-size bs
     :window window
     :patience patience
     :min-delta min-delta
     :noise-k noise-k
     :noise noise
     :noise-source noise-source
     :within-sd within-sd
     :within-se within-se
     :threshold threshold
     :reward-mean (double (:mean reward-stats))
     :reward-sd reward-sd
     :block-sd block-sd
     :recent-mean recent
     :prior-mean prior
     :delta (when (and recent prior) (- (double recent) (double prior)))
     :blocks blocks
     :block-means block-means
     :block-diffs diffs
     :rolling-means rolling
     :last-block-mean last-mean
     :best-prior-block-mean best-prior
     :peak-gap peak-gap
     :reason (cond
               (not enough?) :too-few-episodes-or-blocks
               (and down? (> peak-gap threshold)) :declining-from-earlier-peak
               up? :block-means-improving
               down? :block-means-declining
               :else :block-means-within-noise-threshold)}))

(defn- indicator->observation [ind]
  (let [sp (:spatial-pooler ind)
        tm (:temporal-memory ind)
        pol (:policy ind)
        rl (:rl ind)
        under {:spatial-pooler (boolean (:under-capacity? sp))
               :temporal-memory (boolean (:under-capacity? tm))
               :policy (boolean (:under-capacity? pol))
               :rl (boolean (or (:q-under-capacity? rl)
                                (:value-under-capacity? rl)))}
        over {:spatial-pooler (boolean (:over-capacity? sp))
              :temporal-memory (boolean (:over-capacity? tm))
              :policy (boolean (:over-capacity? pol))
              :rl (boolean (or (:q-over-capacity? rl)
                               (:value-over-capacity? rl)))}
        saturated {:spatial-pooler (boolean (:saturated? sp))
                   :temporal-memory (boolean (:saturated? tm))
                   :policy (boolean (:saturated? pol))
                   :rl (boolean (or (:q-saturated? rl)
                                    (:value-saturated? rl)))}
        any? (fn [m] (boolean (some true? (vals m))))]
    {:under under :over over :saturated saturated
     :pressure? (any? under)
     :saturated? (any? saturated)
     :headroom? (any? over)}))

(defn- capacity-observation [row]
  (let [snaps (snapshots-of row)
        ind (cond
              (and snaps (seq snaps)) (capacity-indicators snaps)
              (map? (:indicators row)) (:indicators row)
              :else
              (let [tm-fields? (some #(contains? row %)
                                     [:tm-burst-rate :tm-used-cells :tm-unused-cells
                                      :tm-dead-cells :tm-prediction-accuracy])
                    used (first-num [(:tm-used-cells row) (:used-cells row)])
                    unused (first-num [(:tm-unused-cells row) (:unused-cells row)])
                    dead (or (first-num [(:tm-dead-cells row) (:dead-cells row)]) 0.0)
                    live (first-num [(:tm-live-cells row) (:live-cells row)
                                     (when (and used unused) (+ used unused))])
                    burst (or (first-num [(:tm-burst-rate row) (:burst-rate row)]) 0.0)
                    pred-acc (first-num [(:tm-prediction-accuracy row)
                                         (:prediction-accuracy row)])
                    tm-snap (when (and tm-fields? used unused)
                              {:activity {:burst-rate burst
                                          :prediction-accuracy pred-acc}
                               :live-cells live :used-cells used :unused-cells unused
                               :dead-cells dead
                               :connections {:basal {:segments
                                                     {:saturated-segments
                                                      (:tm-saturated-segments row)
                                                      :saturation-rate
                                                      (:tm-saturation-rate row)
                                                      :synapse-cap-bounded?
                                                      (boolean (:tm-cap-bounded? row))
                                                      :per-cell
                                                      {:saturated (:tm-saturated-cells row)
                                                       :segment-cap-bounded? false}}}}})
                    pol-occ (first-num [(:policy-trace-occupancy row)])
                    q-occ (first-num [(:q-trace-occupancy row)
                                      (:trace-occupancy row)
                                      (get-in row [:learner :trace-occupancy])])
                    pol-snap (when pol-occ
                               {:trace-occupancy pol-occ
                                :cap-hit-groups (or (:policy-cap-hit-groups row) 0)})
                    q-snap (when q-occ
                             {:trace-occupancy q-occ
                              :cap-hit-groups (or (:q-cap-hit-groups row) 0)})
                    smap (cond-> {}
                           tm-snap (assoc :temporal-memory tm-snap)
                           pol-snap (assoc :policy pol-snap)
                           q-snap (assoc :q-actor q-snap))]
                (when (seq smap) (capacity-indicators smap))))]
    (when ind
      (indicator->observation ind))))

(defn capacity-diagnostics
  "Sustained recent-window capacity status from per-episode capacity
  observations (reusing capacity-indicators semantics): :insufficient-data,
  :headroom, :pressure or :saturated. opts: :capacity-window 10,
  :min-capacity-observations 2, :capacity-rate-threshold 0.5,
  :capacity-observations extra row/snapshot maps appended to episode rows."
  [rows opts]
  (let [window (max 1 (long (:capacity-window opts 10)))
        min-obs (max 1 (long (:min-capacity-observations opts 2)))
        rate-thr (double (:capacity-rate-threshold opts 0.5))
        extra (or (:capacity-observations opts) [])
        obs (vec (keep identity (map capacity-observation (concat rows extra))))
        m (count obs)
        recent (if (>= m min-obs)
                 (subvec obs (max 0 (- m window)) m)
                 [])
        wc (count recent)
        rate (fn [pred] (if (pos? wc)
                          (/ (double (count (filter pred recent))) (double wc))
                          0.0))
        pressure-rate (rate :pressure?)
        saturation-rate (rate :saturated?)
        headroom-rate (rate :headroom?)
        layer-rate (fn [k flag] (rate #(boolean (get-in % [flag k]))))
        under-rates (into {} (for [k [:spatial-pooler :temporal-memory :policy :rl]]
                               [k (layer-rate k :under)]))
        over-rates (into {} (for [k [:spatial-pooler :temporal-memory :policy :rl]]
                              [k (layer-rate k :over)]))
        saturation-rates (into {} (for [k [:spatial-pooler :temporal-memory :policy :rl]]
                                    [k (layer-rate k :saturated)]))
        status (cond
                 (< m min-obs) :insufficient-data
                 (>= saturation-rate rate-thr) :saturated
                 (>= pressure-rate rate-thr) :pressure
                 :else :headroom)
        reasons (vec (sort (distinct
                            (concat
                             (for [k [:spatial-pooler :temporal-memory :policy :rl]
                                   :when (>= (double (get under-rates k 0.0)) rate-thr)]
                               (keyword (str (name k) "-pressure")))
                             (for [k [:spatial-pooler :temporal-memory :policy :rl]
                                   :when (>= (double (get saturation-rates k 0.0)) rate-thr)]
                               (keyword (str (name k) "-saturation")))
                             (for [k [:spatial-pooler :temporal-memory :policy :rl]
                                   :when (>= (double (get over-rates k 0.0)) rate-thr)]
                               (keyword (str (name k) "-headroom")))
                             (when (= status :insufficient-data) [:too-few-capacity-observations])
                             (when (and (= status :headroom) (zero? headroom-rate))
                               [:no-sustained-pressure])))))]
    {:status status
     :window window
     :min-observations min-obs
     :rate-threshold rate-thr
     :observations m
     :recent-observations wc
     :pressure-rate pressure-rate
     :saturation-rate saturation-rate
     :headroom-rate headroom-rate
     :under-rates under-rates
     :over-rates over-rates
     :saturation-rates saturation-rates
     :reasons reasons
     :series
     {:pressure (mapv :pressure? obs)
      :saturated (mapv :saturated? obs)
      :headroom (mapv :headroom? obs)}}))

(defn- learning-recommendation [progress capacity]
  (let [ps (:status progress)
        cs (:status capacity)
        cap-pressure? (contains? #{:pressure :saturated} cs)
        [{:keys [action]} reasons]
        (cond
          (= ps :peaked-declining)
          [{:action :reduce-or-regularize}
           (vec (concat [:reward-peaked-declining]
                        (when cap-pressure? [(keyword (str "capacity-" (name cs)))])
                        (when (= cs :headroom) [:capacity-headroom])))]
          cap-pressure?
          [{:action :increase-capacity}
           (vec (concat [(keyword (str "capacity-" (name cs)))]
                        [(keyword (str "progress-" (name ps)))]
                        (:reasons capacity)))]
          (or (= ps :insufficient-data)
              (and (= ps :plateaued) (= cs :insufficient-data)))
          [{:action :collect-more-episodes}
           (vec (concat [(keyword (str "progress-" (name ps)))]
                        [(keyword (str "capacity-" (name cs)))]
                        (:reasons progress)
                        (:reasons capacity)))]
          (= ps :improving)
          [{:action :continue-training}
           (vec (concat [:reward-improving]
                        [(keyword (str "capacity-" (name cs)))]))]
          (and (= ps :plateaued) (= cs :headroom))
          [{:action :change-representation-or-learning-params}
           (vec (concat [:reward-plateaued :capacity-headroom]
                        [:ample-capacity-headroom]))]
          :else
          [{:action :collect-more-episodes}
           [(keyword (str "progress-" (name ps)))
            (keyword (str "capacity-" (name cs)))]])]
    {:action action
     :reasons reasons
     :informational? true}))

(defn- deep-pool-values [vals]
  (let [xs (vec (remove nil? vals))]
    (cond
      (empty? xs) nil
      (every? map? xs)
      (let [ks (sort-by pr-str (distinct (mapcat keys xs)))]
        (into {}
              (keep (fn [k]
                      (let [vs (keep #(when (contains? % k) (get % k)) xs)
                            v (deep-pool-values vs)]
                        (when (some? v) [k v]))))
              ks))
      (every? #(or (number? %) (boolean? %)) xs)
      (if (every? boolean? xs)
        (boolean (some true? xs))
        (let [nums (vec (keep #(when (finite? %) (double %)) xs))]
          (cond
            (empty? nums) nil
            (apply = nums) (first xs)
            :else (/ (reduce + 0.0 nums) (double (count nums))))))
      (every? #(or (sequential? %) (set? %)) xs)
      (let [vecs (mapv #(if (set? %) (vec (sort-by pr-str %)) %) xs)]
        (if (apply = (map count vecs))
          (mapv deep-pool-values (apply map vector vecs))
          (first xs)))
      :else (first xs))))

(defn pool-episode-rows
  "Align multi-seed episode rows by :episode index. Numeric metrics (including
  nested snapshot maps/vectors) are averaged per episode index, booleans are
  OR-combined (so any seed's saturation/pressure survives), and non-numeric
  fields take the first non-nil value. Rows missing :episode are returned
  unchanged."
  [rows]
  (let [rs (vec rows)]
    (if (or (empty? rs) (some #(nil? (:episode %)) rs))
      rs
      (let [groups (group-by :episode rs)]
        (vec (for [ep (sort (keys groups))
                   :let [g (vec (get groups ep))
                         ks (sort-by pr-str (distinct (mapcat keys g)))
                         m (reduce
                            (fn [acc k]
                              (if (= k :episode)
                                acc
                                (let [raw (keep #(when (contains? % k) (get % k)) g)
                                      v (if (= k :seed)
                                          (when (apply = (map :seed g)) (:seed (first g)))
                                          (deep-pool-values raw))]
                                  (if (some? v) (assoc acc k v) acc))))
                            {:episode ep} ks)]]
               m))))))

(defn- auto-pool-rows [rows]
  (let [rs (vec rows)]
    (if (and (> (count (distinct (map :seed rs))) 1)
             (every? #(contains? % :episode) rs)
             (> (count rs) (count (distinct (map :episode rs)))))
      (pool-episode-rows rs)
      rs)))

(defn learning-diagnostics
  "Compact, read-only learning-health diagnostics over an episode stream.
  Accepts adapter agent-episode-telemetry records, size-sweep
  episode-summaries, v5 episode telemetry records or generic rows with :reward
  and optional flat/nested telemetry fields. Multi-seed rows with repeated
  :episode indices are pooled by episode index before analysis. Returns
  deterministic EDN/JSON-safe status for progress (:insufficient-data/
  :improving/:plateaued/:peaked-declining), capacity over a recent window
  (:insufficient-data/:headroom/:pressure/:saturated), learning-signal
  series/trends and an informational recommendation (never adjusts defaults).
  opts are documented in docs/TELEMETRY.md."
  ([rows] (learning-diagnostics rows {}))
  ([rows opts]
   (let [rs (auto-pool-rows rows)
         series (learning-series rs)
         progress-opts (select-keys opts [:min-episodes :block-size :window
                                          :patience :min-delta :noise-k :noise])
         progress (progress-diagnostics (:reward series) progress-opts)
         cap-opts (select-keys opts [:capacity-window :min-capacity-observations
                                     :capacity-rate-threshold
                                     :capacity-observations])
         capacity (capacity-diagnostics rs cap-opts)
         rec (learning-recommendation progress capacity)]
     {:schema-version schema-version
      :kind :learning-diagnostics
      :progress progress
      :capacity capacity
      :series (assoc series :rolling-reward (:rolling-means progress))
      :recommendation rec
      :pooling {:mode :episode-index-average
                :input-rows (count rows)
                :used-rows (count rs)
                :grouped? (not= (count rows) (count rs))}
      :config {:min-episodes (:min-episodes progress)
               :block-size (:block-size progress)
               :window (:window progress)
               :patience (:patience progress)
               :min-delta (:min-delta progress)
               :noise-k (:noise-k progress)
               :threshold (:threshold progress)
               :capacity-window (:window capacity)
               :min-capacity-observations (:min-observations capacity)
               :capacity-rate-threshold (:rate-threshold capacity)}})))
