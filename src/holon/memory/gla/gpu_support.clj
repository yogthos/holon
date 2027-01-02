(ns holon.memory.gla.gpu-support
  (:require [holon.memory.gla.layout :as layout]))

(def ^:private required-runtime-vars
  '[jolt.gpu/available?
    jolt.gpu/device
    jolt.gpu.matrix/mm!
    jolt.gpu.backprop/rmsnorm-forward!
    jolt.gpu.backprop/rmsnorm-backward!
    jolt.gpu.backprop/matmul-grad-a!
    jolt.gpu.backprop/matmul-grad-b!])

(def ^:private supported-architecture-keys
  (set (layout/param-keys-for 1 1 true 4)))

(defn- runtime-var [sym]
  (try
    (requiring-resolve sym)
    (catch Throwable _ nil)))

(defn- architecture-supported?
  [{:keys [d-ff swa-window branch-norm swa-sinks qk-activation gate-mode]}]
  (let [dff (long (or d-ff 0))
        W (long (or swa-window 0))
        ns (long (or swa-sinks 0))]
    (and (= :independent (or gate-mode :independent))
         (contains? #{:none :relu :sigmoid} (or qk-activation :none))
         (<= 0 dff)
         (<= 0 W)
         (<= 0 ns 4)
         (or (zero? ns) (pos? W))
         (every? supported-architecture-keys
                 (layout/param-keys-for dff W (boolean branch-norm) ns)))))

(defn capabilities
  "Report GPU runtime, device, and architecture support for a GLA model."
  [model]
  (let [resolved (mapv (fn [sym] [sym (runtime-var sym)]) required-runtime-vars)
        runtime (into {} resolved)
        missing (into [] (keep (fn [[sym v]] (when-not v sym))) resolved)
        available-fn (get runtime 'jolt.gpu/available?)
        device-fn (get runtime 'jolt.gpu/device)
        device (when (and available-fn device-fn (available-fn))
                 (device-fn))
        supported? (architecture-supported? model)
        reason (cond
                 (seq missing) :unsupported-jolt
                 (nil? device) :no-device
                 (not supported?) :unsupported-architecture
                 :else nil)]
    {:available? (nil? reason)
     :architecture-supported? (boolean supported?)
     :reason reason
     :missing missing
     :device device}))
