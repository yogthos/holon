(ns holon.agent.inference-learning
  "Online learning for the hierarchical active-inference engine: sparse
  coupling counts N_l updated from exact pairwise posteriors with event
  innovation weighting, targeted forgetting and per-visit evidence caps, empirical
  G_l resynchronized from
  counts, bounded precision learning, partition seeding/transfer across
  hierarchy splits/merges, CUSUM shock/damage safety attenuation and tree
  free-energy routing into hierarchy consolidation growth evidence."
  (:require [holon.agent.hierarchy-transfer :as htransfer]
            [holon.agent.inference :as inf]
            [holon.agent.inference-control :as ctrl]
            [holon.agent.inference-model :as im]
            [holon.agent.inference-perception :as ip]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.calibration :as calibration]
            [holon.change-detection :as chg]))

(set! *unchecked-math* true)

(defn- invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-inference-learner} data))))

(defn- sync-model-counts [model counts prior]
  (let [lg (inf/coupling-log-G (assoc model :sizes (:sizes model))
                               counts prior)]
    (inf/make-model (assoc model :coupling-counts counts :log-G lg
                           :coupling-prior prior))))

(defn- source-rows [counts]
  (if (map? counts)
    (into {}
          (for [[k v] counts]
            [k (if (map? v) v {:total v})]))
    counts))

(defn seed-counts
  "Initialize or seam sparse coupling counts from a metastable partition.
  Options: :partition (:micro->basin), :micros, :basins, :counts (child source
  totals or target-count rows), :prior (default that of the model). Seeded
  counts are added to the existing first-edge counts and log-G is resynchronized."
  [model {:keys [partition micros basins counts prior]}]
  (when-not (map? model)
    (invalid! "seed-counts requires an inference model" {}))
  (let [counts-vec (vec (:coupling-counts model))]
    (when (empty? counts-vec)
      (invalid! "model has no coupling edge to seed" {}))
    (let [seeded (ip/seed-coupling-counts partition micros basins
                                          (source-rows counts))
          merged (merge-with + (first counts-vec) seeded)
          updated (assoc counts-vec 0 merged)
          prior (im/validate-hyper-number "coupling-prior"
                                          (or prior (:coupling-prior model) 1.0)
                                          pos?)]
      (sync-model-counts model updated prior))))

(defn- validate-precision-sweeps [v]
  (when-not (and (integer? v) (not (neg? (long v))))
    (invalid! "precision-sweeps must be a non-negative integer" {:value v}))
  (long v))

(defn- base-model [opts]
  (or (:model opts)
      (inf/make-model
       (select-keys opts
                    [:sizes :G :log-G :precisions :pi0 :lambda
                     :min-pi :max-pi :step-size :backtrack-factor
                     :max-backtracks :max-sweeps :grad-tol
                     :coupling-forget :coupling-prune
                     :coupling-prior :max-effective-count]))))

(defn- seed-model [opts model]
  (if (contains? opts :partition)
    (seed-counts model
                 (select-keys opts [:partition :micros :basins :counts :prior]))
    model))

(defn- with-forget-override [opts model]
  (if (contains? opts :coupling-forget)
    (assoc model :coupling-forget
           (im/validate-hyper-number "coupling-forget"
                                     (:coupling-forget opts)
                                     #(and (>= % 0.0) (<= % 1.0))))
    model))

(def ^:private change-detectors
  #{:auto :cusum :stefanyuk :darkhovsky :darkhovsky-scale :darkhovsky-both})

(defn- make-change-detector [kind opts]
  (case kind
    :auto (chg/make-auto-detector (or opts {}))
    :cusum nil
    :stefanyuk (chg/make-stefanyuk-detector (or opts {}))
    :darkhovsky (chg/make-darkhovsky-detector (merge {:mode :location} opts))
    :darkhovsky-scale (chg/make-darkhovsky-detector (merge {:mode :scale} opts))
    :darkhovsky-both (chg/make-darkhovsky-detector (merge {:mode :both} opts))
    (invalid! "change-detector must be :auto, :cusum, :stefanyuk, :darkhovsky, :darkhovsky-scale, or :darkhovsky-both"
              {:change-detector kind})))

(defn- learner-config [opts]
  (let [raw-cd (:change-detector opts)
        cdet (if (nil? raw-cd) :auto raw-cd)]
    (when-not (contains? change-detectors cdet)
      (invalid! "invalid change-detector" {:change-detector cdet}))
    {:dwell-innovation
     (im/validate-hyper-number "dwell-innovation"
                               (:dwell-innovation opts 0.25)
                               #(and (>= % 0.0) (<= % 1.0)))
     :coupling-prior (im/validate-hyper-number
                      "coupling-prior"
                      (:coupling-prior opts (get-in opts [:model :coupling-prior] 1.0))
                      pos?)
     :precision-sweeps (validate-precision-sweeps (:precision-sweeps opts 1))
     :update-precisions? (if (contains? opts :update-precisions?)
                           (boolean (:update-precisions? opts))
                           true)
     :update-coupling? (if (contains? opts :update-coupling?)
                         (boolean (:update-coupling? opts))
                         true)
     :change-detector cdet}))

(defn make-learner
  "Create an online inference learner. Options: :model (existing inference
  model) or model construction keys, :partition/:micros/:basins/:counts to seed
  coupling counts, :coupling-prior (default that of the model, or 1.0),
  :dwell-innovation (h in [0,1], default 0.25), :update-precisions? (default
  true), :precision-sweeps (default 1), :change-detector (:auto default —
  automatically selects CUSUM, Darkhovsky, or Stefanyuk from empirical stream
  tails/shape — or explicit :cusum, :stefanyuk, :darkhovsky, :darkhovsky-scale,
  :darkhovsky-both), :change-detector-opts, :coupling-forget override."
  [opts]
  (when-not (map? opts)
    (invalid! "make-learner expects a map" {:opts opts}))
  (let [cfg (learner-config opts)
        model1 (seed-model opts (base-model opts))
        model2 (if (seq (:coupling-counts model1))
                 (sync-model-counts model1 (:coupling-counts model1)
                                   (:coupling-prior cfg))
                 model1)
        model3 (with-forget-override opts model2)
        cd-state (make-change-detector (:change-detector cfg)
                                       (:change-detector-opts opts))]
    (cond-> {:schema-version 1 :type :inference-learner
             :model model3 :timestep 0
             :cusum (calibration/make-cusum)
             :config cfg :last-result nil :metrics {}}
      cd-state (assoc :change-detector cd-state))))

(defn- state-changed? [step]
  (or (true? (:state-changed? step))
      (true? (:boundary? step))
      (pos? (long (or (:boundary-crossings step) 0)))
      (and (contains? step :state) (contains? step :prev-state)
           (not= (:state step) (:prev-state step)))))

(defn- innovation-weight [learner step]
  (if (state-changed? step)
    1.0
    (double (get-in learner [:config :dwell-innovation] 0.25))))

(defn- next-cusum [learner step]
  (if (contains? step :shock-residual)
    (let [r (:shock-residual step)]
      (when-not (and (number? r) (canon/finite-number? r))
        (invalid! "shock-residual must be finite" {:value r}))
      (calibration/cusum-step (:cusum learner) r))
    ;; an alarm is of the step that raised it
    (assoc (:cusum learner) :last-alarm nil)))

(defn- next-change-detector [learner step]
  (when-let [det (:change-detector learner)]
    (if (contains? step :shock-residual)
      (let [r (:shock-residual step)]
        (when-not (and (number? r) (canon/finite-number? r))
          (invalid! "shock-residual must be finite" {:value r}))
        (case (:type det)
          :auto (chg/auto-step det r)
          :stefanyuk (chg/stefanyuk-step det r)
          (chg/darkhovsky-step det r)))
      (assoc det :last-alarm nil))))

(defn- learner-ctrl-base [step]
  (merge (select-keys step [:drive-features :uncertainty :surprise
                            :floor-proximity :recovery-velocity
                            :option-kind :config])
         {:pi (double (or (:pi step) 1.0))
          :u-plan (double (or (:u-plan step) 0.0))}))

(defn- safety-ctx [base step alarm?]
  (let [rc-key (keyword "region" "calibration")]
    (cond-> (merge base (select-keys step [:regions :hierarchy :damage
                                           :damage-event :shock? :shock-severity]))
      (contains? step rc-key) (assoc rc-key (get step rc-key))
      alarm? (assoc :shock-alarm true))))

(defn- learner-safety [step cusum det]
  (let [base (learner-ctrl-base step)
        alarm? (some? (:last-alarm (or det cusum)))
        ctrl-ctx (safety-ctx base step alarm?)
        threat (ctrl/assess-threat ctrl-ctx)
        res-ctrl (ctrl/control-precision ctrl-ctx)]
    {:shock? (boolean (:shock? threat))
     :shock-sources (:sources threat)
     :pi-control (double (:precision res-ctrl))
     :g-safe (double (:g-safe res-ctrl))
     :base-control-precision (double (:precision (ctrl/control-precision base)))}))

(defn- sweep-telemetry [out]
  (select-keys (:telemetry out)
               [:outer-sweeps :converged? :stalled? :gradient-norm
                :accepted-steps :backtracks]))

(defn- learner-precision-update [model psi cfg]
  (if (:update-precisions? cfg)
    (let [out (inf/update-precisions model psi {:max-sweeps (:precision-sweeps cfg)})]
      [(:model out) (:result out) (sweep-telemetry out)])
    [model (inf/tree-bp model psi)
     {:outer-sweeps 0 :converged? false :stalled? false
      :gradient-norm 0.0 :accepted-steps 0 :backtracks 0}]))

(defn- append-bounded [v x limit]
  (vec (take-last (long limit) (conj (vec v) x))))

(defn- update-learner-counts [learner step r0]
  (let [model (:model learner)]
    (if-not (get-in learner [:config :update-coupling?] true)
      model
      (let [w (innovation-weight learner step)
            rho (if (contains? step :coupling-forget)
                  (:coupling-forget step)
                  (double (:coupling-forget model 0.99)))
            model1 (inf/update-coupling-counts
                    model r0 {:forgetting rho :innovation w
                              :prune (:coupling-prune model 1.0e-12)})]
        (sync-model-counts model1 (:coupling-counts model1)
                           (get-in learner [:config :coupling-prior] 1.0))))))

(defn- free-energy-stats [learner result]
  (let [ft (double (:free-energy result))
        cum (+ (double (get-in learner [:metrics :cumulative-free-energy] 0.0))
               (max 0.0 ft))
        hist (append-bounded
              (get-in learner [:metrics :free-energy-history] []) ft 64)]
    {:ft ft :cum cum :hist hist}))

(defn- build-metrics
  [{:keys [model result w cum hist cusum det safety sweep]}]
  (merge
   (cond-> {:innovation w
            :tree-free-energy (:free-energy result)
            :cumulative-free-energy cum
            :free-energy-history hist
            :precision (:precisions model)
            :cusum cusum}
     det (assoc :change-detector det))
   sweep safety))

(defn- checked-step [learner step]
  (when-not (map? learner)
    (invalid! "observe-step requires a learner map" {}))
  (when-not (map? step)
    (invalid! "observe-step requires a step map" {}))
  (when-not (sequential? (:log-psi step))
    (invalid! "observe-step requires :log-psi" {:log-psi (:log-psi step)}))
  step)

(defn- updated-learner
  [{:keys [learner model3 result metrics cusum det]}]
  (cond-> (assoc learner
                 :model model3
                 :timestep (inc (long (:timestep learner 0)))
                 :cusum cusum
                 :last-result result
                 :metrics metrics)
    det (assoc :change-detector det)))

(defn observe-step
  "Observe one perception step with unary `:log-psi`. Computes exact tree BP,
  updates sparse coupling counts with innovation weight (1.0 on state change
  or boundary crossing, h while dwelling) and per-visit evidence caps, resynchronizes log-G
  from counts, optionally runs bounded precision learning, advances the CUSUM
  (or opt-in nonparametric) shock detector, and computes control precision with
  shock/damage/floor/recovery safety attenuation. Returns {:learner :model
  :result :metrics}."
  [learner step]
  (let [step (checked-step learner step)
        psi (:log-psi step)
        r0 (inf/tree-bp (:model learner) psi)
        model1 (update-learner-counts learner step r0)
        [model3 result sweep] (learner-precision-update model1 psi (:config learner))
        {:keys [ft cum hist]} (free-energy-stats learner result)
        cusum (next-cusum learner step)
        det (next-change-detector learner step)
        safety (learner-safety step cusum det)
        metrics (build-metrics {:model model3 :result result :w (innovation-weight learner step)
                                :ft ft :cum cum :hist hist :cusum cusum :det det
                                :safety safety :sweep sweep})]
    {:learner (updated-learner {:learner learner :model3 model3 :result result
                                :metrics metrics :cusum cusum :det det})
     :model model3 :result result :metrics metrics}))

(defn- parent-index [ids]
  (into {} (map-indexed (fn [i id] [id (long i)]) ids)))

(defn- transfer-one-count
  [{:keys [transfer old-parents new-index value p c]}]
  (let [old-id (nth old-parents (long p))
        targets (filter #(contains? new-index %) (get transfer old-id [old-id]))
        n (count targets)]
    (into {}
          (for [t targets
                :let [ni (get new-index t)]]
            [[ni (long c)] (/ (double value) (double n))]))))

(defn- transfer-count-map [counts transfer old-parents new-index]
  (reduce-kv
   (fn [acc [p c] v]
     (reduce-kv (fn [a k x] (update a k (fnil + 0.0) (double x)))
                acc (transfer-one-count
                     {:transfer transfer :old-parents old-parents
                      :new-index new-index :value v :p p :c c})))
   {} counts))

(defn- transfer-parent-lists [model opts]
  (let [sizes (:sizes model)
        edges (dec (count sizes))
        l (long (or (:edge opts) 0))
        _ (when-not (and (= 0 l) (= 1 edges))
            (invalid! "transfer supports the single top coupling edge"
                      {:sizes sizes :edge l}))
        old-ps (vec (or (:old-parents opts)
                        (canon/sort-canonical
                         (keys (:basin->micros (:old-partition opts))))))
        new-ps (vec (or (:new-parents opts)
                        (canon/sort-canonical
                         (keys (:basin->micros (:new-partition opts))))))]
    (when-not (= (long (nth sizes 1)) (count old-ps))
      (invalid! "old parent list must match model parent cardinality"
                {:expected (nth sizes 1) :got (count old-ps)}))
    {:sizes sizes :old-ps old-ps :new-ps new-ps
     :transfer (htransfer/partition-transfer-map
                (:old-partition opts) (:new-partition opts)
                (or (:transfer-opts opts) {}))}))

(defn- transferred-model [model {:keys [sizes old-ps new-ps transfer]}]
  (let [new-index (parent-index new-ps)
        counts-l (first (:coupling-counts model))
        new-counts (transfer-count-map counts-l transfer old-ps new-index)
        new-sizes (assoc sizes 1 (count new-ps))
        new-counts-vec [new-counts]
        lg (inf/coupling-log-G (assoc model :sizes new-sizes)
                               new-counts-vec (:coupling-prior model 1.0))]
    (inf/make-model (assoc model :sizes new-sizes
                           :coupling-counts new-counts-vec :log-G lg))))

(defn transfer-across-partition
  "Transfer top-edge coupling counts N_l across a metastable partition
  split/merge using hierarchy-transfer/partition-transfer-map. Distributing an
  old parent's counts equally over its mapped new parents preserves total mass;
  log-G is resynchronized and model parent cardinality updated."
  [learner opts]
  (let [learner-map? (contains? learner :model)
        model (if learner-map? (:model learner) learner)
        _ (when-not (map? model)
            (invalid! "transfer-across-partition requires model or learner" {}))
        info (transfer-parent-lists model (or opts {}))
        new-model (transferred-model model info)]
    (if learner-map?
      (assoc learner :model new-model)
      {:model new-model})))
