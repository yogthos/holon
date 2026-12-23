(ns holon.sensory.network
  "Domain-generic numeric signal and packet/event record encoder adapters.
  Numeric streams encode sampled value, signed delta, count and rate buckets;
  event records encode counts, bytes, rate, inter-arrival histogram, signed
  deltas and optional class histograms into sparse SDR blocks. Field names are
  configurable via :time-field/:bytes-field/:kind-field."
  (:require [holon.sdr :as sdr]
            [holon.sensory :as sensory]))

(set! *unchecked-math* true)

(defn- check-range [k v]
  (when-not (and (sequential? v) (= 2 (count v))
                 (every? sensory/finite? v)
                 (< (double (first v)) (double (second v))))
    (sensory/fail! (str "network " k " must be [lo hi] with lo < hi") {k v})))

(defn- check-pos [k v]
  (when-not (and (sensory/finite? v) (pos? (double v)))
    (sensory/fail! (str "network " k " must be positive finite") {k v})))

(defn- normalize ^double [^double x ^double lo ^double hi]
  (sensory/clamp01 (/ (- x lo) (- hi lo))))

(defn- signed-index ^long [^double d ^long buckets]
  (let [d (max -1.0 (min 1.0 d))
        neg? (< d 0.0)
        lane (if neg? 0 (long buckets))
        mag (if neg? (- d) d)]
    (+ lane (sensory/bucket mag buckets))))

(defn- delta-block [mod d buckets]
  {:modality mod :change? true :width (* 2 (long buckets))
   :sdr (sdr/sdr [(signed-index d buckets)])})

(defn- bucket-block [mod width bit]
  {:modality mod :width (long width) :sdr (sdr/sdr [bit])})

(defn- sample-fields [input]
  (if (map? input)
    (let [present (filter #(contains? input %) [:samples :value :sample])]
      (when (not= 1 (count present))
        (sensory/fail! "signal input map needs exactly one of :samples/:value/:sample"
                       {:fields (vec present)}))
      (sensory/raw-values input present "signal input needs numeric sample(s)"))
    (sensory/raw-values input [] "signal input needs numeric sample(s)")))

(defn- check-sample-opts [{:keys [id buckets value-range delta-range
                                  max-samples change-threshold]}]
  (when-not (keyword? id)
    (sensory/fail! "signal :id must be a keyword" {:id id}))
  (when-not (and (sensory/positive-int? buckets) (> (long buckets) 1))
    (sensory/fail! "signal :buckets must be > 1" {:buckets buckets}))
  (check-range :value-range value-range)
  (when-not (sensory/positive-int? max-samples)
    (sensory/fail! "signal :max-samples must be positive" {:max-samples max-samples}))
  (let [[lo hi] value-range
        dr (or delta-range [-1.0 1.0])]
    (check-range :delta-range dr)
    (when-not (and (sensory/finite? change-threshold)
                   (<= 0.0 (double change-threshold) 1.0))
      (sensory/fail! "signal :change-threshold must be in [0,1]" {}))
    {:id id :buckets (long buckets) :value-range [(double lo) (double hi)]
     :delta-range [(double (first dr)) (double (second dr))]
     :max-samples (long max-samples) :change-threshold (double change-threshold)}))

(defn- validate-sample-opts [opts]
  (check-sample-opts
   (merge {:id :network-signal :buckets 8 :value-range [0.0 1.0]
           :max-samples 16 :change-threshold 0.5} opts)))

(defn- sample-stats [cfg samples]
  (let [n (count samples)
        [lo hi] (:value-range cfg)
        vals (mapv #(normalize (double %) lo hi) samples)]
    {:mean (/ (reduce + 0.0 vals) (double n))
     :min (reduce min vals) :max (reduce max vals)
     :last (double (last vals)) :count n}))

(defn- signed-delta [cfg prev last]
  (if (nil? prev)
    0.0
    (let [[dlo dhi] (:delta-range cfg)
          d (- (double last) (double prev))]
      (- (* 2.0 (normalize d dlo dhi)) 1.0))))

(defn- sample-blocks [cfg stats delta rate]
  (let [b (long (:buckets cfg))]
    {:value (bucket-block :network b (sensory/bucket (:mean stats) b))
     :delta (delta-block :network delta b)
     :count (bucket-block :network b (sensory/bucket rate b))
     :rate (bucket-block :network b (sensory/bucket rate b))}))

(defn- sample-scalars [stats delta meta]
  {:mean (:mean stats) :min (:min stats) :max (:max stats)
   :spread (- (:max stats) (:min stats)) :delta delta
   :count (double (:count stats)) :rate (:rate meta)
   :cumulative-count (double (:total meta)) :window-index (:idx meta)})

(defn- sample-observation [cfg state samples]
  (when (empty? samples)
    (sensory/fail! "signal input window must not be empty" {}))
  (when-not (every? sensory/finite? samples)
    (sensory/fail! "signal samples must be finite numbers" {}))
  (let [stats (sample-stats cfg samples)
        delta (signed-delta cfg (:prev-value state) (:last stats))
        cnt (long (:count stats))
        rate (sensory/clamp01 (/ (double cnt) (double (:max-samples cfg))))
        change? (>= (Math/abs (double delta)) (:change-threshold cfg))
        idx (inc (long (:windows state 0)))
        total (+ (long (:count state 0)) cnt)]
    [{:prev-value (:last stats) :count total :windows idx}
     {:blocks (sample-blocks cfg stats delta rate)
      :scalars (sample-scalars stats delta {:rate rate :total total :idx idx})
      :events (if change?
                [{:kind :step-change :delta delta :mean (:mean stats)}] [])
      :metadata {:buckets (:buckets cfg) :value-range (:value-range cfg)
                 :delta-range (:delta-range cfg) :max-samples (:max-samples cfg)
                 :window-index idx}}]))

(defn- first-bit ^long [bits]
  (if-let [b (first bits)] (long b) 0))

(defn- decode-bucket [bits buckets]
  (/ (double (first-bit bits)) (double (dec (long buckets)))))

(defn- decode-signed [bits buckets]
  (let [b (first-bit bits) buckets (long buckets)]
    (if (>= b buckets)
      (/ (double (- b buckets)) (double (dec buckets)))
      (- (/ (double b) (double (dec buckets)))))))

(defn- decode-samples [obs]
  (let [b (long (get-in obs [:metadata :buckets] 8))]
    {:mean (decode-bucket (:sdr (get-in obs [:blocks :value])) b)
     :delta (decode-signed (:sdr (get-in obs [:blocks :delta])) b)
     :rate (decode-bucket (:sdr (get-in obs [:blocks :rate])) b)
     :count (decode-bucket (:sdr (get-in obs [:blocks :count])) b)}))

(defn sample-adapter
  "Create a numeric sample/signal adapter spec. Options: :id, :buckets,
  :value-range [lo hi], :delta-range [dlo dhi], :max-samples,
  :change-threshold."
  [opts]
  (let [cfg (validate-sample-opts opts) b (long (:buckets cfg))]
    {:id (:id cfg)
     :modalities [:network]
     :describe {:buckets b :value-range (:value-range cfg)
                :delta-range (:delta-range cfg) :max-samples (:max-samples cfg)
                :blocks {:value b :delta (* 2 b) :count b :rate b}}
     :reset (fn [_] {:prev-value nil :count 0 :windows 0})
     :observe (fn [state input]
                (sample-observation cfg state (sample-fields input)))
     :encode (fn [state input]
               (sample-observation cfg state (sample-fields input)))
     :decode (fn [obs] (decode-samples obs))}))

(defn- check-event-basic [{:keys [id buckets inter-arrival-bins classes]}]
  (when-not (keyword? id)
    (sensory/fail! "events :id must be a keyword" {:id id}))
  (when-not (and (sensory/positive-int? buckets) (> (long buckets) 1))
    (sensory/fail! "events :buckets must be > 1" {}))
  (when-not (sensory/positive-int? inter-arrival-bins)
    (sensory/fail! "events :inter-arrival-bins must be positive"
                   {:inter-arrival-bins inter-arrival-bins}))
  (when-not (and (sequential? classes) (every? keyword? classes)
                 (= (count classes) (count (distinct classes))))
    (sensory/fail! "events :classes must be distinct keywords" {:classes classes})))

(defn- check-event-numeric [{:keys [max-count max-bytes max-rate
                                   inter-arrival-max time-window burst-count]}]
  (doseq [[k v] [[:max-count max-count] [:max-bytes max-bytes]
                 [:max-rate max-rate] [:inter-arrival-max inter-arrival-max]
                 [:time-window time-window] [:burst-count burst-count]]]
    (check-pos k v)))

(defn- validate-event-opts [opts]
  (let [o (merge {:id :network-events :buckets 8 :classes [] :time-field :time
                  :bytes-field :bytes :kind-field :kind :max-count 8
                  :max-bytes 1024.0 :max-rate 100.0 :inter-arrival-bins 8
                  :inter-arrival-max 1.0 :time-window 1.0 :burst-count 4} opts)]
    (check-event-basic o)
    (check-event-numeric o)
    (assoc o :buckets (long (:buckets o)) :classes (vec (:classes o))
           :max-count (double (:max-count o)) :max-bytes (double (:max-bytes o))
           :max-rate (double (:max-rate o))
           :inter-arrival-bins (long (:inter-arrival-bins o))
           :inter-arrival-max (double (:inter-arrival-max o))
           :time-window (double (:time-window o))
           :burst-count (double (:burst-count o)))))

(defn- event-records [input]
  (cond
    (map? input) (let [evs (or (:events input) (:records input))]
                   (cond
                     (sequential? evs) (vec evs)
                     (map? evs) [evs]
                     :else [input]))
    (sequential? input) (vec input)
    :else (sensory/fail! "event input must be a record, sequence or {:events [...]}"
                         {:input input})))

(defn- parse-event [cfg ev]
  (when-not (map? ev)
    (sensory/fail! "event record must be a map" {:event ev}))
  (let [t (get ev (:time-field cfg))
        b (get ev (:bytes-field cfg) 0.0)
        k (get ev (:kind-field cfg))]
    (when-not (sensory/finite? t)
      (sensory/fail! "event timestamp must be finite" {:event ev}))
    (when-not (and (sensory/finite? b) (>= (double b) 0.0))
      (sensory/fail! "event bytes must be finite >= 0" {:event ev}))
    (when (and (some? k) (not (keyword? k)))
      (sensory/fail! "event kind must be a keyword" {:event ev :kind k}))
    {:time (double t) :bytes (double b) :kind k}))

(defn- parse-events [cfg events]
  (let [records (mapv #(parse-event cfg %) events)]
    (loop [xs records prev nil out []]
      (if (seq xs)
        (let [r (first xs)]
          (when (and prev (< (:time r) (:time prev)))
            (sensory/fail! "event timestamps must be nondecreasing"
                           {:previous (:time prev) :current (:time r)}))
          (recur (rest xs) r (conj out r)))
        out))))

(defn- bin-for [duration max-d bins]
  (let [ratio (/ (double duration) (double max-d))]
    (min (dec (long bins))
         (max 0 (long (Math/floor (* (sensory/clamp01 ratio) (double bins))))))))

(defn- inter-arrivals [prev-time records]
  (let [times (mapv :time records)]
    (if (empty? times)
      []
      (vec (concat (when (some? prev-time)
                     [(- (double (first times)) (double prev-time))])
                   (for [i (range 1 (count times))]
                     (- (double (nth times i)) (double (nth times (dec i))))))))))

(defn- histogram-block [cfg durations]
  (let [buckets (:buckets cfg) bins (:inter-arrival-bins cfg)
        counts (frequencies (map #(bin-for % (:inter-arrival-max cfg) bins)
                                 durations))
        bits (for [[b c] (sort-by key counts) :when (pos? (long c))]
               (+ (* (long b) (long buckets))
                  (sensory/bucket (/ (double c) (:max-count cfg)) buckets)))]
    {:modality :network :width (* (long bins) (long buckets))
     :sdr (sdr/sdr bits)}))

(defn- kind-block [cfg class-counts]
  (let [buckets (:buckets cfg) classes (:classes cfg)]
    (when (seq classes)
      {:modality :network :width (* (long (count classes)) (long buckets))
       :sdr (sdr/sdr (for [i (range (count classes))
                           :let [c (get class-counts (nth classes i) 0)]
                           :when (pos? (long c))]
                       (+ (* (long i) (long buckets))
                          (sensory/bucket (/ (double c) (:max-count cfg))
                                          buckets))))})))

(defn- event-stats [cfg state records durations]
  (let [n (count records)
        bytes (reduce + 0.0 (map :bytes records))
        times (mapv :time records)
        span (if (> n 1) (- (reduce max times) (reduce min times)) 0.0)
        base (if (pos? span) span (:time-window cfg))
        class-counts (reduce (fn [m r]
                               (if-let [k (:kind r)]
                                 (update m k (fnil inc 0)) m))
                             {} records)
        dc (- (double n) (double (:prev-count state 0.0)))
        db (- bytes (double (:prev-bytes state 0.0)))]
    {:count n :bytes bytes :rate (/ (double n) (double base))
     :class-counts class-counts
     :mean-arrival (if (seq durations)
                     (/ (reduce + 0.0 durations) (double (count durations))) 0.0)
     :max-arrival (if (seq durations) (reduce max durations) 0.0)
     :delta-count (/ dc (:max-count cfg)) :delta-bytes (/ db (:max-bytes cfg))
     :cum-count (+ (double n) (double (:cum-count state 0.0)))
     :cum-bytes (+ bytes (double (:cum-bytes state 0.0)))}))

(defn- event-blocks [cfg stats durations]
  (let [b (:buckets cfg) n (long (:count stats))
        blocks {:count (bucket-block :network b
                                     (sensory/bucket (/ (double n) (:max-count cfg)) b))
                :bytes (bucket-block :network b
                                     (sensory/bucket (/ (:bytes stats) (:max-bytes cfg)) b))
                :rate (bucket-block :network b
                                    (sensory/bucket (/ (:rate stats) (:max-rate cfg)) b))
                :delta-count (delta-block :network (:delta-count stats) b)
                :delta-bytes (delta-block :network (:delta-bytes stats) b)
                :inter-arrival (histogram-block cfg durations)}
        kb (kind-block cfg (:class-counts stats))]
    (if kb (assoc blocks :kinds kb) blocks)))

(defn- event-state [state stats last-time idx]
  {:last-time last-time :prev-count (:count stats) :prev-bytes (:bytes stats)
   :cum-count (:cum-count stats) :cum-bytes (:cum-bytes stats) :windows idx})

(defn- event-scalars [stats idx]
  {:count (double (:count stats)) :bytes (:bytes stats) :rate (:rate stats)
   :mean-inter-arrival (:mean-arrival stats)
   :max-inter-arrival (:max-arrival stats)
   :delta-count (:delta-count stats) :delta-bytes (:delta-bytes stats)
   :cumulative-count (:cum-count stats)
   :cumulative-bytes (:cum-bytes stats) :window-index idx})

(defn- event-observation [cfg state input]
  (let [records (parse-events cfg (event-records input))
        prev (:last-time state)
        _ (when (and prev (seq records) (< (:time (first records)) (double prev)))
            (sensory/fail! "event timestamp precedes prior stream time"
                           {:previous prev :current (:time (first records))}))
        durations (inter-arrivals prev records)
        stats (event-stats cfg state records durations)
        last-time (if (seq records) (:time (last records)) prev)
        idx (inc (long (:windows state 0)))
        events (if (>= (double (:count stats)) (:burst-count cfg))
                 [{:kind :burst :count (:count stats) :bytes (:bytes stats)}] [])]
    [(event-state state stats last-time idx)
     {:blocks (event-blocks cfg stats durations)
      :scalars (event-scalars stats idx)
      :events events
      :metadata {:buckets (:buckets cfg) :classes (:classes cfg)
                 :class-counts (:class-counts stats)
                 :time-field (:time-field cfg) :bytes-field (:bytes-field cfg)
                 :kind-field (:kind-field cfg) :window-index idx}}]))

(defn- decode-events [obs]
  (let [b (long (get-in obs [:metadata :buckets] 8))
        bits (fn [k] (:sdr (get-in obs [:blocks k])))]
    {:count-bucket (decode-bucket (bits :count) b)
     :bytes-bucket (decode-bucket (bits :bytes) b)
     :rate-bucket (decode-bucket (bits :rate) b)
     :delta-count (decode-signed (bits :delta-count) b)
     :delta-bytes (decode-signed (bits :delta-bytes) b)
     :inter-arrival-bins (vec (bits :inter-arrival))
     :class-counts (get-in obs [:metadata :class-counts])}))

(defn event-adapter
  "Create a packet/event record adapter spec. Options: :id, :buckets,
  :classes, :time-field, :bytes-field, :kind-field, :max-count, :max-bytes,
  :max-rate, :inter-arrival-bins, :inter-arrival-max, :time-window,
  :burst-count."
  [opts]
  (let [cfg (validate-event-opts opts) b (:buckets cfg)]
    {:id (:id cfg)
     :modalities [:network]
     :describe {:buckets b :classes (:classes cfg)
                :time-field (:time-field cfg) :bytes-field (:bytes-field cfg)
                :kind-field (:kind-field cfg)
                :blocks {:count b :bytes b :rate b :delta-count (* 2 b)
                         :delta-bytes (* 2 b)
                         :inter-arrival (* (long (:inter-arrival-bins cfg)) b)}}
     :reset (fn [_] {:last-time nil :prev-count 0 :prev-bytes 0.0
                     :cum-count 0 :cum-bytes 0.0 :windows 0})
     :observe (fn [state input] (event-observation cfg state input))
     :encode (fn [state input] (event-observation cfg state input))
     :decode (fn [obs] (decode-events obs))}))
