(ns holon.memory.gla.backend)

(defn- gpu-capabilities [model]
  ((requiring-resolve 'holon.memory.gla.gpu-support/capabilities) model))

(defn resolve-backend
  "Resolve the requested compute backend, falling back to native with the
  capability report when GPU execution is unavailable."
  ([model]
   (resolve-backend model gpu-capabilities))
  ([model capabilities-fn]
   (let [requested (or (:backend model) :native)]
     (when-not (contains? #{:native :gpu} requested)
       (throw (ex-info "GLA backend must be :native or :gpu"
                       {:backend requested
                        :supported-backends [:native :gpu]})))
     (if (= :native requested)
       (assoc model :requested-backend :native :backend :native :backend-info nil)
       (let [info (capabilities-fn model)]
         (assoc model
                :requested-backend :gpu
                :backend (if (:available? info) :gpu :native)
                :backend-info info))))))
