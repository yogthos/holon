(ns holon.agent.inference-model
  "Validation, model assembly, coupling-count update and EDN snapshots for
  holon.agent.inference. Pure, deterministic, zero-RNG."
  )

(set! *unchecked-math* true)

(def schema-version 1)

(def defaults
  {:pi0 1.0
   :lambda 1.0
   :min-pi 0.05
   :max-pi 20.0
   :step-size 0.5
   :backtrack-factor 0.5
   :max-backtracks 30
   :max-sweeps 20
   :grad-tol 1.0e-8
   :coupling-forget 0.99
   :coupling-prune 1.0e-12
   :coupling-prior 1.0
   :max-effective-count 100.0})

(def ^:private option-keys
  [:pi0 :lambda :min-pi :max-pi :step-size :backtrack-factor
   :max-backtracks :max-sweeps :grad-tol :coupling-forget :coupling-prune
   :coupling-prior :max-effective-count])

(def ^:private snapshot-keys
  [:sizes :log-G :precisions :pi0 :lambda :min-pi :max-pi :step-size
   :backtrack-factor :max-backtracks :max-sweeps :grad-tol :coupling-forget
   :coupling-prune :coupling-prior :max-effective-count :coupling-counts])

(defn fail! [msg data]
  (throw (ex-info msg (assoc data :error :invalid-inference))))

(defn finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn positive-int? [x]
  (and (integer? x) (pos? (long x))))

(defn valid-log? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< d Double/POSITIVE_INFINITY)))))

(defn param-at [v l]
  (if (sequential? v) (double (nth v (long l))) (double v)))

(defn log-vector [label xs n]
  (when-not (and (sequential? xs) (= (long n) (count xs)))
    (fail! (str label " length mismatch") {:expected n :got (count xs)}))
  (mapv (fn [v]
          (when-not (valid-log? v)
            (fail! (str label " entries must be finite or -inf") {:value v}))
          (double v))
        xs))

(defn- prob-vector [label xs n]
  (when-not (and (sequential? xs) (= (long n) (count xs)))
    (fail! (str label " length mismatch") {:expected n :got (count xs)}))
  (mapv (fn [v]
          (when-not (and (finite-number? v) (>= (double v) 0.0))
            (fail! (str label " entries must be finite non-negative")
                   {:value v}))
          (let [d (double v)]
            (if (== d 0.0) Double/NEGATIVE_INFINITY (Math/log d))))
        xs))

(defn- matrix-rows [label rows {:keys [nrows ncols log?]}]
  (when-not (and (sequential? rows) (= (long nrows) (count rows)))
    (fail! (str label " row count mismatch")
           {:expected nrows :got (count rows)}))
  (mapv (fn [row]
          (let [rv (if log?
                     (log-vector label row ncols)
                     (prob-vector label row ncols))]
            (when (every? #(= Double/NEGATIVE_INFINITY (double %)) rv)
              (fail! (str label " row has no finite support") {}))
            rv))
        rows))

(defn- parse-edge-matrix [l raw sizes log?]
  (let [nchild (long (nth sizes l))
        nparent (long (nth sizes (inc l)))]
    (matrix-rows (str "edge " l) raw
                 {:nrows nparent :ncols nchild :log? log?})))

(defn- validate-log-G [sizes spec]
  (let [edges (dec (count sizes))
        has-log? (contains? spec :log-G)
        raw (if has-log? (:log-G spec) (:G spec))]
    (if (zero? edges)
      []
      (do
        (when-not (and (sequential? raw) (= edges (count raw)))
          (fail! "coupling count must equal level count minus one"
                 {:edges edges :got (when (sequential? raw) (count raw))}))
        (mapv (fn [l] (parse-edge-matrix l (nth raw l) sizes has-log?))
              (range edges))))))

(defn- normalize-sizes [sizes]
  (when-not (and (sequential? sizes) (seq sizes)
                 (every? positive-int? sizes))
    (fail! "sizes must be a non-empty sequence of positive integers"
           {:sizes sizes}))
  (mapv long sizes))

(defn validate-hyper-number [label v pred]
  (let [d (when (finite-number? v) (double v))]
    (if (and d (pred d))
      d
      (fail! (str label " invalid") {:label label :value v}))))

(defn- normalize-edge-param [label raw edges pred]
  (if (sequential? raw)
    (do (when-not (= edges (count raw))
          (fail! (str label " edge count mismatch") {:expected edges}))
        (mapv #(validate-hyper-number label % pred) raw))
    (validate-hyper-number label raw pred)))

(defn- normalize-precisions [edges raw lo hi]
  (let [check #(validate-hyper-number "precision" % pos?)
        vals (if (sequential? raw)
               (do (when-not (= edges (count raw))
                     (fail! "precisions edge count mismatch" {:expected edges}))
                   (mapv check raw))
               (check raw))]
    (if (sequential? raw)
      (mapv #(Math/min (double hi) (Math/max (double lo) (double %))) vals)
      (Math/min (double hi) (Math/max (double lo) (double vals))))))

(defn- count-key-valid? [k sizes l]
  (and (sequential? k) (= 2 (count k))
       (let [p (first k)
             c (second k)]
         (and (integer? p) (integer? c)
              (<= 0 (long p)) (< (long p) (long (nth sizes (inc l))))
              (<= 0 (long c)) (< (long c) (long (nth sizes l)))))))

(defn- normalize-count-entry [acc sizes l [k v]]
  (when-not (and (count-key-valid? k sizes l)
                 (finite-number? v) (>= (double v) 0.0))
    (fail! "invalid coupling count entry" {:level l :key k :value v}))
  (if (pos? (double v))
    (assoc acc [(long (first k)) (long (second k))] (double v))
    acc))

(defn- normalize-count-map [raw sizes l]
  (when-not (map? raw)
    (fail! "coupling counts level must be a map" {:level l :value raw}))
  (reduce (fn [acc entry] (normalize-count-entry acc sizes l entry))
          {} raw))

(defn- normalize-coupling-counts [sizes raw]
  (let [edges (dec (count sizes))
        raw (or raw (vec (repeat edges {})))]
    (when-not (and (sequential? raw) (= edges (count raw)))
      (fail! "coupling-counts edge count mismatch" {:expected edges}))
    (mapv (fn [l] (normalize-count-map (nth raw l) sizes l)) (range edges))))

(defn- normalize-limits [spec]
  (let [lo (get spec :min-pi (:min-pi defaults))
        hi (get spec :max-pi (:max-pi defaults))]
    (validate-hyper-number "min-pi" lo pos?)
    (validate-hyper-number "max-pi" hi #(>= % (double lo)))
    [(double lo) (double hi)]))

(defn- checked-opt [spec k pred]
  (validate-hyper-number (name k) (get spec k (get defaults k)) pred))

(defn- normalize-step-options [spec]
  (checked-opt spec :step-size pos?)
  (checked-opt spec :backtrack-factor #(and (pos? %) (< % 1.0)))
  (checked-opt spec :max-backtracks #(>= % 0.0))
  (checked-opt spec :max-sweeps #(>= % 0.0))
  (checked-opt spec :grad-tol #(>= % 0.0))
  (checked-opt spec :coupling-forget #(and (>= % 0.0) (<= % 1.0)))
  (checked-opt spec :coupling-prune #(>= % 0.0))
  (checked-opt spec :coupling-prior pos?)
  (checked-opt spec :max-effective-count pos?)
  {:step-size (double (get spec :step-size (:step-size defaults)))
   :backtrack-factor (double (get spec :backtrack-factor
                                  (:backtrack-factor defaults)))
   :max-backtracks (long (get spec :max-backtracks (:max-backtracks defaults)))
   :max-sweeps (long (get spec :max-sweeps (:max-sweeps defaults)))
   :grad-tol (double (get spec :grad-tol (:grad-tol defaults)))
   :coupling-forget (double (get spec :coupling-forget
                                 (:coupling-forget defaults)))
   :coupling-prune (double (get spec :coupling-prune (:coupling-prune defaults)))
   :coupling-prior (double (get spec :coupling-prior (:coupling-prior defaults)))
   :max-effective-count (double (get spec :max-effective-count
                                      (:max-effective-count defaults)))})

(defn- normalize-model-inputs [spec]
  (let [sizes (normalize-sizes (:sizes spec))
        edges (dec (count sizes))
        log-G (validate-log-G sizes spec)
        [lo hi] (normalize-limits spec)
        precisions (normalize-precisions
                    edges (or (:precisions spec) (vec (repeat edges 1.0))) lo hi)
        pi0 (normalize-edge-param
             "pi0" (or (:pi0 spec) (:precision-prior spec) 1.0) edges pos?)
        lam (normalize-edge-param
             "lambda" (or (:lambda spec) (:precision-prior-weight spec) 1.0)
             edges #(>= (double %) 0.0))]
    {:sizes sizes :log-G log-G :precisions precisions
     :pi0 pi0 :lambda lam :min-pi lo :max-pi hi
     :steps (normalize-step-options spec)
     :coupling-counts (normalize-coupling-counts sizes (:coupling-counts spec))}))

(defn- assemble-model [{:keys [sizes log-G precisions pi0 lambda min-pi
                               max-pi steps coupling-counts]}]
  (merge {:schema-version schema-version
          :sizes sizes
          :log-G log-G
          :precisions precisions
          :pi0 pi0
          :lambda lambda
          :min-pi min-pi
          :max-pi max-pi
          :coupling-counts coupling-counts}
         steps))

(defn make-model
  "Create a pure inference model from `spec`: :sizes positive level cardinalities,
  :log-G (parent-row/child-column matrices) or :G non-negative matrices,
  optional :precisions (default 1.0 per edge), :coupling-counts sparse maps,
  and update/coupling options (:pi0 :lambda :min-pi :max-pi :step-size
  :backtrack-factor :max-backtracks :max-sweeps :grad-tol :coupling-forget
  :coupling-prune :coupling-prior :max-effective-count). :coupling-prior is what
  log-G is made with when it is made from the counts again."
  [spec]
  (when-not (map? spec)
    (fail! "make-model expects a map" {:spec spec}))
  (assemble-model (normalize-model-inputs spec)))

(defn merge-options [model opts]
  (let [opts (or opts {})]
    (reduce (fn [m k] (if (contains? opts k) (assoc m k (get opts k)) m))
            model option-keys)))

(defn- add-joint-counts [counts joint innovation]
  (let [w (double innovation)]
    (reduce (fn [m [p row]]
              (reduce (fn [m2 [c q]]
                        (let [k [p c]
                              v (+ (double (get m k 0.0)) (* w (double q)))]
                          (assoc m2 k v)))
                      m (map-indexed vector row)))
            counts (map-indexed vector joint))))

(defn- prune-counts [counts prune]
  (let [threshold (double prune)]
    (reduce (fn [m [k v]] (if (> (double v) threshold) m (dissoc m k)))
            counts (vec counts))))

(defn- cap-parent-row [counts cap]
  (let [total (reduce + 0.0 (map double (vals counts)))]
    (if (> total (double cap))
      (let [scale (/ (double cap) total)]
        (reduce-kv (fn [m k v]
                     (assoc m k (* scale (double v))))
                   {} counts))
      counts)))

(defn visit-decay
  "The part of what was counted before that is left after a visit of `weight`,
  which is how much the visit adds to the counts. A full visit discounts by
  `forget`, and one that is next to nothing takes next to nothing, so evidence
  fades with visits and not with time."
  ^double [weight forget]
  (max 0.0 (- 1.0 (* (double weight) (- 1.0 (double forget))))))

(defn- update-edge-counts
  [old joint {:keys [innovation prune max-effective-count forgetting]}]
  (let [responsibility (mapv #(reduce + 0.0 (map double %)) joint)
        parents (filter #(pos? (double (nth responsibility %)))
                        (range (count joint)))
        kept (mapv #(visit-decay (* (double innovation) (double %)) forgetting)
                   responsibility)
        old (reduce-kv (fn [m [p _ :as k] v]
                         (assoc m k (* (double (nth kept p)) (double v))))
                       {} old)
        added (add-joint-counts old joint innovation)]
    (prune-counts
     (reduce (fn [m p]
               (let [row (into {} (for [[[p0 c] v] added
                                        :when (= p p0)]
                                    [[p0 c] v]))]
                 (merge m (cap-parent-row row max-effective-count))))
             added parents)
     prune)))

(defn- coupling-params [model opts]
  (let [opts (or opts {})]
    {:forgetting (double (get opts :forgetting
                              (get model :coupling-forget 0.99)))
     :prune (double (get opts :prune (get model :coupling-prune 1.0e-12)))
     :max-effective-count (double (get opts :max-effective-count
                                       (get model :max-effective-count 100.0)))
     :innovations (or (:innovation-weights opts) (:innovation opts) 1.0)}))

(defn update-coupling-counts
  "Update sparse Dirichlet coupling counts N_l(p,c) from pairwise posteriors:
  a visit of w_p = innovation_l*q_{l+1}(p) keeps the part 1-w_p*(1-:forgetting)
  of the row of parent p and adds innovation_l*q_l(c,p). Rescale only visited
  parent rows whose total exceeds :max-effective-count, then prune entries
  <= prune. Unvisited parent rows are unchanged."
  ([model result] (update-coupling-counts model result nil))
  ([model result opts]
   (let [params (coupling-params model opts)
         joints (:joints result)
         counts (:coupling-counts model)]
     (when-not (= (count counts) (count joints))
       (fail! "coupling counts and result edges disagree"
              {:counts (count counts) :joints (count joints)}))
     (assoc model :coupling-counts
            (mapv (fn [l]
                    (update-edge-counts
                     (nth counts l) (nth joints l)
                     (assoc params :innovation
                            (param-at (:innovations params) l))))
                  (range (count counts)))))))

(defn- checked-coupling-row [counts-l prior p nchild]
  (let [row (mapv (fn [c]
                    (let [v (double (get counts-l [p c] 0.0))]
                      (when-not (and (finite-number? v) (>= v 0.0))
                        (fail! "coupling count invalid"
                               {:p p :c c :value v}))
                      v))
                  (range nchild))
        total (+ (* (double prior) nchild) (reduce + 0.0 row))]
    (mapv (fn [v] (Math/log (/ (+ (double prior) (double v)) total)))
          row)))

(defn- coupling-edge-log-G [counts-l prior nchild nparent]
  (when-not (map? counts-l)
    (fail! "coupling counts edge must be a map" {}))
  (mapv (fn [p] (checked-coupling-row counts-l prior p nchild))
        (range nparent)))

(defn coupling-log-G
  "Convert sparse coupling counts N_l(p,c) to log conditional matrices
  log G_l(c|p) with a symmetric Dirichlet prior (default the model's
  :coupling-prior, or 1.0). Accepts an explicit counts vector or reads the
  model's :coupling-counts."
  ([model] (coupling-log-G model (get model :coupling-prior 1.0)))
  ([model prior] (coupling-log-G model (:coupling-counts model) prior))
  ([model counts prior]
   (let [prior (validate-hyper-number "coupling-prior" prior pos?)
         sizes (:sizes model)
         edges (dec (count sizes))
         counts (if (and (map? counts) (= 1 edges)) [counts] counts)]
     (when-not (and (sequential? counts) (= edges (count counts)))
       (fail! "coupling counts edge count mismatch"
              {:expected edges :got (when (sequential? counts) (count counts))}))
     (mapv (fn [l]
             (coupling-edge-log-G (nth counts l) prior
                                  (long (nth sizes l))
                                  (long (nth sizes (inc l)))))
           (range edges)))))

(defn snapshot
  "EDN-safe deterministic snapshot of the pure model state."
  [model]
  {:format-version 1
   :schema-version schema-version
   :model (select-keys model snapshot-keys)})

(defn restore
  "Restore and validate an EDN snapshot produced by `snapshot`."
  [snap]
  (when-not (and (map? snap) (= 1 (:format-version snap))
                 (= schema-version (:schema-version snap)))
    (fail! "unsupported inference snapshot" {:snapshot snap}))
  (let [model (:model snap)]
    (when-not (map? model)
      (fail! "inference snapshot missing model map" {:snapshot snap}))
    (make-model model)))


(defn merge-state-evidence
  "Fold retired parent/child coupling evidence into survivor and rebuild log-G.
  Optional parent-map maps hierarchy level -> retired parent id -> survivor id."
  ([model survivor retired] (merge-state-evidence model survivor retired nil))
  ([model survivor retired parent-map]
   (if (= (long survivor) (long retired))
     model
     (let [remap (fn [level x]
                   (if (= (long x) (long retired))
                     (if (nil? parent-map)
                       (long survivor)
                       (if (contains? parent-map level)
                         (long (get (get parent-map level) retired x))
                         (long x)))
                     (long x)))
           counts (mapv (fn [level-idx level]
                          (reduce-kv (fn [m [p c] v]
                                       (let [p' (remap (inc (long level-idx)) p)
                                             c' (remap level-idx c)]
                                         (assoc m [p' c']
                                                (+ (double (get m [p' c'] 0.0))
                                                   (double v)))))
                                     {} level))
                        (range (count (:coupling-counts model)))
                        (:coupling-counts model))
           model' (assoc model :coupling-counts counts)]
       (assoc model' :log-G (coupling-log-G model'))))))
