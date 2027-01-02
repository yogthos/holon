(ns holon.bench.gla-gpu
  "Reproducible native, phase-1 GPU, and resident-session GLA comparisons.
  Boundary calls include CPU/GPU synchronization and result materialization;
  resident synchronization is measured separately. GPU execution is opt-in."
  (:require [holon.memory.gla :as gla]
            [holon.memory.gla.gpu.session :as session]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def target-workloads
  [{:name :combined-t48
    :seed 3
    :tokens 48
    :model {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :d-ff 32
            :swa-window 32 :seed 1}}
   {:name :combined-t256
    :seed 3
    :tokens 256
    :model {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :d-ff 32
            :swa-window 32 :seed 1}}])

(def ^:private default-operations
  [:forward :backward :train-step :multi-step])

(defn- comparison-costs [backend]
  (case backend
    :native [:public-call :native-computation :result-materialization]
    :gpu-resident [:session-train :gpu-dispatch :public-synchronization :metric-download]
    [:public-cpu-upload :buffer-allocation :gpu-dispatch
     :public-synchronization :cpu-download :result-materialization]))

(defn tokens-for-workload
  "Return the deterministic token vector for a workload map."
  [{:keys [seed tokens model] :or {seed 3}}]
  (let [r (rng/make-rng seed)
        vocab (long (get model :vocab 256))]
    (vec (repeatedly tokens #(rng/next-int! r vocab)))))

(defn speedup
  "Return native-time / gpu-time."
  [native-time gpu-time]
  (when-not (pos? (double gpu-time))
    (throw (IllegalArgumentException. "GPU time must be positive")))
  (/ (double native-time) (double gpu-time)))

(defn- elapsed-us [f]
  (let [start (System/nanoTime)
        result (f)]
    {:result result
     :us (/ (double (- (System/nanoTime) start)) 1000.0)}))

(defn- median [values]
  (let [sorted (vec (sort values))]
    (nth sorted (quot (count sorted) 2))))

(defn- device-info [backend model]
  (if (= :native backend)
    {:backend :native :actual-backend :native :name "jolt.native"}
    (merge (:backend-info model)
           (:device (:backend-info model))
           {:requested-backend :gpu
            :actual-backend (:backend model)})))

(defn- train-options []
  {:lr 0.01 :weight-decay 0.01})

(defn- invoke-operation [operation state tokens forwards multi-steps]
  (case operation
    :forward (gla/forward @state tokens)
    :backward (gla/backward @state (get @forwards (:backend @state)))
    :train-step (swap! state
                       (fn [model]
                         (:model (gla/train-step! model tokens (train-options)))))
    :multi-step
    (let [result (atom nil)]
      (dotimes [_ multi-steps]
        (let [r (gla/train-step! @state tokens (train-options))]
          (reset! result r)
          (reset! state (:model r))))
      @result)))

(defn- prepare-invocation [_backend model operation tokens multi-steps]
  (let [state (atom model)
        forwards (atom {})]
    (when (= :backward operation)
      (swap! forwards assoc (:backend model) (gla/forward model tokens)))
    #(invoke-operation operation state tokens forwards multi-steps)))

(defn- prepare-resident-invocation [session operation tokens multi-steps]
  (case operation
    :train-step #(session/train-step! session tokens (train-options))
    :multi-step
    (fn []
      (let [result (atom nil)]
        (dotimes [_ multi-steps]
          (reset! result (session/train-step! session tokens (train-options))))
        @result))))

(defn- measure-backend
  [backend model operation tokens {:keys [warmup runs interleave? multi-steps]
                                   :or {multi-steps 4}}]
  (let [f (prepare-invocation backend model operation tokens multi-steps)
        cold (:us (elapsed-us f))]
    (dotimes [_ warmup] (f))
    (let [times (mapv (fn [_] (:us (elapsed-us f))) (range runs))
          min-us (Math/round (double (apply min times)))
          median-us (Math/round (double (median times)))]
      {:backend backend
       :workload (:workload model)
       :operation operation
       :device (device-info backend model)
       :runtime-revision (System/getProperty "jolt.version")
       :cold-us (Math/round (double cold))
       :min-us min-us
       :median-us median-us
       :speedup 1.0
       :median-speedup 1.0
       :costs-included (comparison-costs backend)
       :samples times
       :interleaved? (boolean interleave?)})))

(defn- profile-gpu-train-step [model tokens]
  (doseq [sym '[holon.memory.gla.gpu/train-step!
                holon.memory.gla.gpu/run-forward!
                holon.memory.gla.gpu/run-backward!
                holon.memory.gla.gpu/copy-floats!
                holon.memory.gla.layout/pack-params
                jolt.gpu/buffer jolt.gpu/read jolt.gpu/run-items!]]
    (requiring-resolve sym))
  (let [stats (atom {})
        dispatches (atom 0)
        record (fn [k elapsed]
                 (swap! stats update k (fnil + 0.0) (double elapsed)))
        wrap (fn [sym k dispatch-count?]
               (let [v (resolve sym)
                     original @v]
                 {v (fn [& args]
                      (let [start (System/nanoTime)
                            result (apply original args)]
                        (record k (/ (double (- (System/nanoTime) start)) 1000.0))
                        (when dispatch-count?
                          (swap! dispatches + (count (first args))))
                        result))}))
        vars (merge (wrap 'holon.memory.gla.layout/pack-params :pack-us false)
                    (wrap 'jolt.gpu/buffer :buffer-allocation-upload-us false)
                    (wrap 'jolt.gpu/read :read-total-us false)
                    (wrap 'jolt.gpu/run-items! :submit-wait-us true)
                    (wrap 'holon.memory.gla.gpu/run-forward! :forward-record-us false)
                    (wrap 'holon.memory.gla.gpu/run-backward! :backward-record-us false)
                    (wrap 'holon.memory.gla.gpu/copy-floats! :cpu-materialization-us false))]
    (gla/train-step! model tokens (train-options))
    (reset! stats {})
    (reset! dispatches 0)
    (with-redefs-fn vars #(gla/train-step! model tokens (train-options)))
    (let [s @stats
          submit (get s :submit-wait-us 0.0)
          download (- (get s :read-total-us 0.0) submit)]
      (into {:dispatch-count @dispatches
             :download-us (Math/round (max 0.0 download))}
            (map (fn [k] [k (Math/round (double (get s k 0.0)))])
                 [:pack-us :buffer-allocation-upload-us :forward-record-us
                  :backward-record-us :submit-wait-us :cpu-materialization-us])))))

(defn- init-workload-model [spec backend workload]
  (assoc (gla/init-model (assoc spec :backend backend))
         :workload (dissoc workload :model)))

(defn- measure-backend-interleaved
  [spec workload operation tokens
   {:keys [warmup runs interleave? multi-steps resident?]}]
  (let [native-model (init-workload-model spec :native workload)
        gpu-model (init-workload-model spec :gpu workload)
        resident-init (when resident?
                        (elapsed-us
                          #(session/open (init-workload-model spec :gpu workload)
                                         {:max-seq-len (count tokens)})))
        resident-session (:result resident-init)
        open-us (double (or (:us resident-init) 0.0))]
    (try
      (let [native-f (prepare-invocation :native native-model operation tokens multi-steps)
            gpu-f (prepare-invocation :gpu-boundary gpu-model operation tokens multi-steps)
            resident-f (when resident-session
                         (prepare-resident-invocation resident-session operation tokens multi-steps))
            native-cold (:us (elapsed-us native-f))
            gpu-cold (:us (elapsed-us gpu-f))
            resident-cold (when resident-f (:us (elapsed-us resident-f)))]
        (if interleave?
          (dotimes [_ warmup]
            (native-f)
            (gpu-f)
            (when resident-f (resident-f)))
          (do
            (dotimes [_ warmup] (native-f))
            (dotimes [_ warmup] (gpu-f))
            (when resident-f (dotimes [_ warmup] (resident-f)))))
        (let [native-times (double-array runs)
              gpu-times (double-array runs)
              resident-times (when resident-f (double-array runs))]
          (if interleave?
            (dotimes [i runs]
              (aset native-times i (:us (elapsed-us native-f)))
              (aset gpu-times i (:us (elapsed-us gpu-f)))
              (when resident-f
                (aset resident-times i (:us (elapsed-us resident-f)))))
            (do
              (dotimes [i runs] (aset native-times i (:us (elapsed-us native-f))))
              (dotimes [i runs] (aset gpu-times i (:us (elapsed-us gpu-f))))
              (when resident-f
                (dotimes [i runs] (aset resident-times i (:us (elapsed-us resident-f)))))))
          (let [native-samples (vec native-times)
                gpu-samples (vec gpu-times)
                resident-samples (when resident-times (vec resident-times))
                native-min (Math/round (double (apply min native-samples)))
                gpu-min (Math/round (double (apply min gpu-samples)))
                native-median (Math/round (double (median native-samples)))
                gpu-median (Math/round (double (median gpu-samples)))
                common {:workload (:workload native-model)
                        :operation operation
                        :runtime-revision (System/getProperty "jolt.version")
                        :interleaved? (boolean interleave?)}
                native-row (merge common
                                  {:backend :native :device (device-info :native native-model)
                                   :costs-included (comparison-costs :native)
                                   :cold-us (Math/round (double native-cold))
                                   :min-us native-min :median-us native-median
                                   :speedup 1.0 :median-speedup 1.0 :samples native-samples})
                gpu-row (cond-> (merge common
                                       {:backend :gpu-boundary :device (device-info :gpu-boundary gpu-model)
                                        :costs-included (comparison-costs :gpu-boundary)
                                        :cold-us (Math/round (double gpu-cold))
                                        :min-us gpu-min :median-us gpu-median
                                        :speedup (speedup native-min gpu-min)
                                        :median-speedup (speedup native-median gpu-median)
                                        :samples gpu-samples})
                          (= :train-step operation)
                          (assoc :cost-profile
                                 (profile-gpu-train-step
                                   (init-workload-model spec :gpu workload) tokens)))]
            (if-not resident-f
              [native-row gpu-row]
              (let [resident-min (Math/round (double (apply min resident-samples)))
                    resident-median (Math/round (double (median resident-samples)))
                    materialize-us (:us (elapsed-us #(session/materialize resident-session)))
                    sync-model (init-workload-model spec :gpu workload)
                    sync-in-us (:us (elapsed-us #(session/sync-in! resident-session sync-model)))
                    resident-row (merge common
                                        {:backend :gpu-resident
                                         :device (device-info :gpu-resident gpu-model)
                                         :costs-included (comparison-costs :gpu-resident)
                                         :open-us (Math/round (double open-us))
                                         :cold-us (Math/round (double resident-cold))
                                         :min-us resident-min :median-us resident-median
                                         :speedup (speedup native-min resident-min)
                                         :median-speedup (speedup native-median resident-median)
                                         :phase1-speedup (speedup gpu-min resident-min)
                                         :phase1-median-speedup (speedup gpu-median resident-median)
                                         :synchronization {:materialize-us (Math/round (double materialize-us))
                                                           :sync-in-us (Math/round (double sync-in-us))}
                                         :samples resident-samples})]
                [native-row gpu-row resident-row])))))
      (finally
        (when resident-session
          (session/close! resident-session))))))

(defn run-comparison
  "Benchmark one workload and return native and requested GPU rows. Resident
  train operations include phase-1 rows and separate synchronization timings.
  Options: :backend :native (default), :gpu-boundary or :gpu-resident, :workload, :operations,
  :warmup (default 3), :runs (default 9), :interleave? (default true), and
  :multi-steps (default 4). Cold first use is reported separately."
  [{:keys [backend workload warmup runs interleave? operations multi-steps]
    :or {backend :native warmup 3 runs 9 interleave? true multi-steps 4
         operations default-operations}}]
  (let [workload (or workload (first target-workloads))
        _ (when (neg? (long warmup))
            (throw (IllegalArgumentException. "warmup must be non-negative")))
        _ (when-not (pos? (long runs))
            (throw (IllegalArgumentException. "runs must be positive")))
        _ (when-not (pos? (long multi-steps))
            (throw (IllegalArgumentException. "multi-steps must be positive")))
        tokens (tokens-for-workload workload)
        spec (:model workload)
        gpu-probe (when (contains? #{:gpu-boundary :gpu-resident} backend)
                    (init-workload-model spec :gpu workload))
        gpu? (and gpu-probe (= :gpu (:backend gpu-probe)))
        resident? (= :gpu-resident backend)]
    (vec
      (mapcat
        (fn [operation]
          (if gpu?
            (measure-backend-interleaved
              spec workload operation tokens
              {:warmup warmup :runs runs :interleave? interleave?
               :multi-steps multi-steps
               :resident? (and resident? (contains? #{:train-step :multi-step} operation))})
            [(cond-> (measure-backend
                       :native (init-workload-model spec :native workload) operation tokens
                       {:warmup warmup :runs runs :interleave? interleave?
                        :multi-steps multi-steps})
               gpu-probe (assoc :gpu-fallback (:backend-info gpu-probe)))]))
        operations))))

(defn- parse-long-arg [option value]
  (try
    (Long/parseLong value)
    (catch Throwable _
      (throw (IllegalArgumentException.
               (str option " requires an integer, got " (pr-str value)))))))

(defn- parse-args [args]
  (loop [args (seq args)
         opts {:backend (if (System/getenv "JOLT_GPU") :gpu-boundary :native)
               :workloads target-workloads
               :operations default-operations
               :warmup 3 :runs 9 :interleave? true :multi-steps 4}]
    (if-let [arg (first args)]
      (case arg
        "--native" (recur (next args) (assoc opts :backend :native))
        "--gpu" (recur (next args) (assoc opts :backend :gpu-boundary))
        "--resident" (recur (next args) (assoc opts :backend :gpu-resident))
        "--no-interleave" (recur (next args) (assoc opts :interleave? false))
        "--workload"
        (let [name (keyword (second args))
              workload (first (filter #(= name (:name %)) target-workloads))]
          (when-not workload
            (throw (IllegalArgumentException. (str "unknown workload: " name))))
          (recur (nnext args) (assoc opts :workloads [workload])))
        "--warmup" (recur (nnext args)
                          (assoc opts :warmup (parse-long-arg arg (second args))))
        "--runs" (recur (nnext args)
                        (assoc opts :runs (parse-long-arg arg (second args))))
        "--multi-steps" (recur (nnext args)
                               (assoc opts :multi-steps (parse-long-arg arg (second args))))
        (throw (IllegalArgumentException. (str "unknown option: " arg))))
      opts)))

(defn -main [& args]
  (let [{:keys [workloads] :as opts} (parse-args args)]
    (doseq [workload workloads
            row (run-comparison (assoc opts :workload workload))]
      (prn (dissoc row :samples)))
    (flush)))
