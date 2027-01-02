(ns holon.sweep
  "Generic parameter/size sweep and comparison helper. Holds seeds fixed
  across configurations, records metrics/telemetry/latency/memory per run,
  compares configurations against a baseline with paired-seed bootstrap
  intervals, and recommends the smallest configuration that is statistically
  tied with the baseline and satisfies a supplied utilization/headroom
  predicate. Purely opt-in: no engine defaults are touched."
  (:require [holon.region.calibration :as calibration]
            [holon.telemetry :as tel]))

(set! *unchecked-math* true)

(def schema-version tel/schema-version)

(defn- ordered-grid
  "Cartesian product of an ordered map/vector of [key values] pairs; keeps
  input value order so configuration order is deterministic."
  [grid-pairs]
  (if (empty? grid-pairs)
    [{}]
    (let [[[k vs] & more] grid-pairs
          tails (ordered-grid more)]
      (vec (for [v vs
                 t tails]
             (assoc t k v))))))

(defn grid-configs
  "Expand `grid` (map key -> values, or ordered vector of [key values]) into
  deterministic configuration maps."
  [grid]
  (let [pairs (if (map? grid)
                (vec (for [[k vs] grid] [k (vec vs)]))
                (vec (for [[k vs] grid] [k (vec vs)])))]
    (ordered-grid pairs)))

(defn run-sweep
  "Run `run-fn` (fn [config seed] -> result map) for every config in `grid`
  and every seed. Results include :metrics (result :metrics or entire result
  if numeric?), :telemetry, :elapsed-ms and :state-bytes. Results are ordered
  config-major then seed order."
  [{:keys [grid configs seeds run-fn metric-fn]
    :or {seeds [1]}}]
  (let [configs (vec (or configs (grid-configs grid)))
        seeds (vec seeds)]
    {:schema-version schema-version
     :kind :sweep
     :seeds seeds
     :configs configs
     :results
     (vec (for [config configs
                seed seeds]
            (let [t0 (System/nanoTime)
                  res (run-fn config seed)
                  elapsed (/ (double (- (System/nanoTime) t0)) 1.0e6)
                  metrics (if metric-fn
                            (metric-fn res config seed)
                            (or (:metrics res) {}))]
              {:schema-version schema-version
               :kind :sweep-result
               :config config
               :seed seed
               :metrics metrics
               :telemetry (:telemetry res)
               :snapshot (:snapshot res)
               :snapshots (:snapshots res)
               :episode-rows (:episode-rows res)
               :state-bytes (or (:state-bytes res)
                                (tel/array-bytes (:snapshot res)))
               :elapsed-ms elapsed
               :result res})))}))

(defn- config-key [config]
  (pr-str (into (sorted-map) (map (fn [[k v]] [k v]) config))))

(defn- finite-number? [x]
  (and (number? x)
       (let [d (double x)] (and (= d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn- numeric-vals [xs]
  (vec (keep (fn [x] (when (finite-number? x) (double x))) xs)))

(defn- mean [xs]
  (let [vs (numeric-vals xs)]
    (if (seq vs) (/ (reduce + 0.0 vs) (double (count vs))) 0.0)))

(defn- mean-or-nil [xs]
  (let [vs (numeric-vals xs)]
    (when (seq vs) (/ (reduce + 0.0 vs) (double (count vs))))))

(defn- sd [xs]
  (let [vs (numeric-vals xs)
        n (count vs)]
    (if (pos? n)
      (let [m (mean vs)]
        (Math/sqrt (/ (reduce + 0.0 (map (fn [x] (let [d (- x m)] (* d d))) vs))
                      (double n))))
      0.0)))

(defn- result-metric [r metric]
  (get-in r [:metrics metric]))

(defn- per-config-entry
  [config rs seeds metric-keys primary-metric]
  (let [per-seed
        (into {}
              (for [s seeds]
                [s (let [xs (filter #(= s (:seed %)) rs)]
                     {:n (count xs)
                      :mean (mean-or-nil (map #(result-metric % primary-metric) xs))
                      :metrics (into {}
                                     (for [m metric-keys]
                                       [m (mean (map #(result-metric % m) xs))]))})]))
        episode-rows (tel/pool-episode-rows (vec (mapcat :episode-rows rs)))
        diag (when (seq episode-rows) (tel/learning-diagnostics episode-rows))]
    (cond->
     {:config config
      :n (count rs)
      :primary-metric primary-metric
      :mean (mean (map #(result-metric % primary-metric) rs))
      :sd (sd (map #(result-metric % primary-metric) rs))
      :per-seed per-seed
      :latency-ms (tel/summary-stats (map :elapsed-ms rs))
      :state-bytes (tel/summary-stats (map :state-bytes rs))
      :snapshots (vec (keep :snapshot rs))
      :full-snapshots (vec (keep :snapshots rs))
      :metrics (into {}
                     (for [m metric-keys]
                       [m (mean (map #(result-metric % m) rs))]))}
      (seq episode-rows) (assoc :episode-rows episode-rows)
      diag (assoc :learning-diagnostics diag))))

(defn- paired-comparison
  [entry base-entry seeds margin seed reps]
  (let [diffs (vec (for [s seeds
                         :let [a (get-in entry [:per-seed s :mean])
                               b (get-in base-entry [:per-seed s :mean])]
                         :when (and (number? a) (number? b))]
                     (- (double a) (double b))))]
    (if (empty? diffs)
      {:baseline? false
       :diff 0.0
       :ci {:lower nil :upper nil :mean nil :reps 0}
       :non-inferior? false
       :superior? false}
      (let [boot (calibration/paired-bootstrap diffs seed reps)]
        {:baseline? false
         :diff (mean diffs)
         :ci boot
         :non-inferior? (>= (double (:lower boot)) (- (double margin)))
         :superior? (> (double (:lower boot)) 0.0)}))))

(defn- comparisons-for
  [per-config configs base-key seeds margin seed reps]
  (into {}
        (for [config configs
              :let [k (config-key config)
                    v (get per-config k)]]
          [k (if (= k base-key)
               {:baseline? true
                :diff 0.0
                :ci {:lower 0.0 :upper 0.0 :mean 0.0 :reps 0}
                :non-inferior? true
                :superior? false}
               (paired-comparison v (get per-config base-key)
                                  seeds margin seed reps))])))

(defn summarize-sweep
  "Summarize a sweep by config with per-seed means for every metric path in
  `metrics` (default common keys present in results), latency/memory stats,
  and paired-seed comparison against baseline config (defaults to first
  config) for `primary-metric`. Non-inferiority margin defaults to 0.0."
  [{:keys [results configs seeds]}
   {:keys [metrics primary-metric margin baseline-config
           healthy-fn entry-healthy-fn seed reps]
    :or {primary-metric :reward margin 0.0 seed 20261217 reps 2000}}]
  (let [seeds (vec (or (seq seeds)
                       (sort (distinct (map :seed results)))))
        configs (or configs (vec (distinct (map :config results))))
        baseline (or baseline-config (first configs))
        base-key (config-key baseline)
        metric-keys (or metrics
                        (vec (sort (distinct (mapcat (fn [r] (keys (:metrics r)))
                                                      results)))))
        by-config (group-by #(config-key (:config %)) results)
        per-config (into {}
                         (for [config configs
                               :let [k (config-key config)]]
                           [k (per-config-entry config (get by-config k []) seeds
                                                metric-keys primary-metric)]))
        comparisons (comparisons-for per-config configs base-key seeds
                                     margin seed reps)
        healthy? (fn [v]
                   (cond
                     entry-healthy-fn (boolean (entry-healthy-fn v))
                     healthy-fn (boolean (healthy-fn (:config v)))
                     :else true))
        healthy-map (into {} (for [[k v] per-config] [k (healthy? v)]))
        healthy-entries (vec (for [[k v] per-config
                                   :when (get healthy-map k)]
                               [k v]))
        best-key (when (seq healthy-entries)
                   (ffirst (sort-by (fn [[k v]]
                                      [(- (double (:mean v)))
                                       (long (or (:size (:config v)) 0))
                                       k])
                                    healthy-entries)))
        best-entry (get per-config best-key)
        baseline-healthy? (boolean (get healthy-map base-key))
        superior-to-baseline? (boolean
                               (some (fn [[k _]]
                                       (and (get healthy-map k)
                                            (:superior? (get comparisons k))))
                                     per-config))
        use-best? (or (not baseline-healthy?)
                      superior-to-baseline?)
        selection-key (if use-best? best-key base-key)
        selection-reference (if use-best? :best :baseline)
        selection-comparisons (if selection-key
                                (comparisons-for per-config configs selection-key seeds
                                                 margin seed reps)
                                {})
        candidates (vec (for [[k v] per-config
                              :let [cmp (get selection-comparisons k)]
                              :when (and (get healthy-map k) (:non-inferior? cmp))]
                          {:key k
                           :config (:config v)
                           :mean (:mean v)
                           :sd (:sd v)
                           :size (:size (:config v) 0)
                           :comparison cmp}))]
    {:schema-version schema-version
     :kind :sweep-summary
     :primary-metric primary-metric
     :margin (double margin)
     :baseline-config baseline
     :best-config (:config best-entry)
     :selection-reference selection-reference
     :configs per-config
     :comparisons comparisons
     :selection-comparisons selection-comparisons
     :healthy healthy-map
     :candidates candidates}))

(defn select-smallest-tied
  "Pick the smallest (by :size then config key) candidate with healthy
  utilization and non-inferiority to baseline; returns nil if none."
  [summary]
  (let [cs (:candidates summary)]
    (when (seq cs)
      (first (sort-by (fn [c] [(long (or (:size c) 0))
                               (config-key (:config c))])
                      cs)))))

(defn capacity-recommendation
  "Human-readable recommendation map for a sweep summary; informational
  only (never auto-adopts defaults)."
  [summary]
  (let [pick (select-smallest-tied summary)]
    {:schema-version schema-version
     :kind :capacity-recommendation
     :baseline-config (:baseline-config summary)
     :primary-metric (:primary-metric summary)
     :margin (:margin summary)
     :selection-reference (:selection-reference summary)
     :recommended (when pick {:config (:config pick)
                              :mean (:mean pick)
                              :sd (:sd pick)
                              :comparison (:comparison pick)})
     :reason (if pick
               "smallest healthy config statistically tied with selection reference"
               "no healthy config was statistically tied with selection reference")
     :candidates (count (:candidates summary))}))

(defn- snapshot-key
  "The key under which :snapshots has a snapshot of this kind. The poolers of
  several senses are one spatial pooler there."
  [kind]
  (case kind
    nil :temporal-memory
    :sensory-regions :spatial-pooler
    kind))

(defn sweep->report-runs
  "Convert sweep results into run entries accepted by holon.telemetry.report
  /holon.telemetry.report/html-report; one run per config summarizing seeds
  and attaching telemetry snapshot/indicators from the last result."
  [sweep summary]
  (vec (for [[k v] (:configs summary)
             :let [rs (filter #(= k (config-key (:config %))) (:results sweep))
                   last-r (last rs)
                   tele (:telemetry last-r)
                   snaps (or (:snapshots last-r)
                             (when tele
                               {(snapshot-key (:kind tele)) tele}))
                   indicators (when snaps (tel/capacity-indicators snaps))
                   eps (map-indexed (fn [i r]
                                      {:episode i
                                       :reward (get-in r [:metrics (:primary-metric summary)] 0.0)
                                       :reached? (>= (get-in r [:metrics (:primary-metric summary)] 0.0)
                                                     (or (:threshold (:config v)) 0.0))})
                                    rs)]]
         {:label k
          :scenario (str (:primary-metric summary))
          :seed (count (:seeds sweep))
          :summary {:n (count rs)
                    :mean-reward (:mean v)
                    :reached (count (filter :reached? eps))}
          :episodes eps
          :snapshots snaps
          :indicators indicators
          :latency-ms (:latency-ms v)
          :state-bytes (get-in v [:state-bytes :mean])
          :config (:config v)
          :learning-diagnostics (:learning-diagnostics v)})))
