(ns holon.scope.runtime
  "Online streaming glue between scope discovery and the lattice: every new
  fine or coarse scope becomes a lattice node at runtime. Coarse nodes are
  level 1 parents of fine level 0 children, and both observe the channel
  vector of the event in its scope (a parent's own counts track events in its
  scope; bottom-up blending uses its children's rates)."
  (:require [holon.lattice.model :as lat]
            [holon.lattice.store :as lst]
            [holon.scope.discover :as scope]))

(defn make-runtime
  "A runtime with an empty lattice model and a fresh two-level scope
  discoverer. `scope-opts` go to `holon.scope.discover/make-scope`; `cfg` goes
  to `holon.lattice.model/create`."
  [scope-opts cfg]
  {:scope (scope/make-scope scope-opts)
   :model (lat/create {:nodes []} cfg)})

(defn snapshot-runtime
  "Opaque in-memory checkpoint of a runtime. The scope's mutable primitive
  arrays are deep-copied and the lattice model is serialized through
  holon.lattice.store header/rows, so later observations on the original
  runtime cannot mutate the snapshot."
  [{:keys [scope model]}]
  {:scope (scope/snapshot-scope scope)
   :model-header (lst/header model)
   :model-rows (lst/rows model)})

(defn restore-runtime
  "Build an independent runtime from snapshot-runtime output; continues
  bit-exactly from the checkpointed scope and lattice model state."
  [{:keys [scope model-header model-rows]}]
  {:scope (scope/restore-scope scope)
   :model (lst/assemble model-header model-rows)})

(defn- ensure-node [model spec]
  (if (lat/node model (:id spec))
    model
    (lat/add-node model spec)))

(defn- scope-info-map [res created-c? created-f?]
  (let [[c-id f-id] (:path res)]
    (cond-> {:path [c-id f-id]
             :node (str "scope/f" f-id)
             :coarse-node (str "scope/c" c-id)
             :created [created-c? created-f?]
             :forced? (boolean (:forced? res))
             :fine-similarity (:fine-similarity res)
             :coarse-similarity (:coarse-similarity res)
             :capped (:capped res)}
      (:growth-mode res) (assoc :growth-mode (:growth-mode res)
                                :split-alpha (:split-alpha res)
                                :split-alphas (:split-alphas res)))))

(defn- attach!
  "Create/link lattice nodes for a scope result and build its info map."
  [{:keys [model] :as rt} res]
  (let [[c-id f-id] (:path res)
        c-node (str "scope/c" c-id)
        f-node (str "scope/f" f-id)
        created-c? (nil? (lat/node model c-node))
        created-f? (nil? (lat/node model f-node))
        model (ensure-node model {:id c-node :level 1})
        model (ensure-node model {:id f-node :level 0 :parents [c-node]})
        ;; Link every observed coarse/fine association, not only at creation:
        ;; a fine scope seen under a new coarse parent gets the new parent
        ;; source and the coarse node gets the child, so no coarse node stays
        ;; childless after it gains an existing fine scope.
        model (lat/link-child! model c-node f-node)]
    [(assoc rt :model model)
     (scope-info-map res created-c? created-f?)]))

(defn prepare!
  "Assign `sdr` to scopes, creating/linking any new lattice nodes, without
  observing the lattice observation yet. Returns [runtime' info]."
  [{:keys [scope] :as rt} sdr]
  (let [[scope' res] (scope/observe! scope sdr)]
    (attach! (assoc rt :scope scope') res)))

(defn preview!
  "Resolve the scope path `sdr` would be assigned by prepare! without
  mutating the scope, lattice model or node counts. Returns [runtime info]
  with the same :path/:node/:coarse-node keys as prepare!, so callers can
  check pending forecasts before deciding whether to prepare! or force-grow!."
  [{:keys [scope] :as rt} sdr]
  (let [res (scope/preview-scope scope sdr)
        [c-id f-id] (:path res)]
    [rt {:path [c-id f-id]
         :node (str "scope/f" f-id)
         :coarse-node (str "scope/c" c-id)
         :created (:created res)
         :capped (:capped res)
         :fine-similarity (:fine-similarity res)
         :coarse-similarity (:coarse-similarity res)
         :forced? false}]))

(def ^:private growth-modes #{:fresh :scale-preserving})

(defn- validate-growth-opts! [opts]
  (let [mode (:growth-mode opts)]
    (when-not (or (nil? mode) (contains? growth-modes mode))
      (throw (ex-info "growth-mode must be :fresh or :scale-preserving"
                      {:growth-mode mode})))))

(defn force-grow!
  "Force a fresh fine/coarse scope pair for `sdr` (surprise growth), creating
  and linking its lattice nodes. Optional opts :growth-mode :fresh (default)
  or :scale-preserving clones and rescales the nearest existing centroid via
  holon.growth/split-scale. Returns [runtime' info]."
  ([rt sdr] (force-grow! rt sdr nil))
  ([{:keys [scope] :as rt} sdr opts]
   (validate-growth-opts! opts)
   (let [[scope' res] (scope/force-observe! scope sdr opts)]
     (attach! (assoc rt :scope scope') res))))

(defn observe-model!
  "Feed `observation` to the lattice nodes in `info` (fine node and coarse
  parent), updating only those active nodes sparsely. Uses perceptual
  observation mode so inactive sibling fine scopes under the same coarse
  parent are not fed zero observations (they stay prediction context only).
  Optional `opts` may carry :action (forwarded to action-conditioned lattice
  transitions). Returns runtime'."
  ([rt info observation] (observe-model! rt info observation nil))
  ([{:keys [model] :as rt} info observation opts]
   (let [f-node (:node info)
         c-node (:coarse-node info)
         bin (long (or (get-in model [:stats :bins]) 0))
         action (:action opts)
         lat-opts (cond-> {:active [f-node c-node]
                           :observation-mode :perceptual}
                    (some? action) (assoc :action action))
         model (lat/observe! model bin {f-node observation c-node observation}
                             lat-opts)]
     (assoc rt :model model))))

(defn regime-alarms
  "Return active node regime flags of a runtime, or of a lattice model as such,
  as {:id :strength} maps, sorted by strength."
  [runtime]
  (let [model (:model runtime runtime)
        nodes (if (map? (:nodes model))
                (vals (:nodes model))
                (or (:nodes model) []))]
    (vec
     (sort-by (fn [alarm] [(- (double (:strength alarm))) (str (:id alarm))])
              (keep (fn [node]
                      (let [flag (if (seq (:regime-flag node))
                                   (aget ^longs (:regime-flag node) 0)
                                   0)
                            strength (if (seq (:regime-strength node))
                                       (aget ^doubles (:regime-strength node) 0)
                                       0.0)]
                        (when (or (pos? (long flag)) (pos? (double strength)))
                          {:id (:id node)
                           :strength (Math/abs (double strength))})))
                    nodes)))))

(defn observe!
  "Observe one SDR and its channel observation (a double-array). Updates scope
  clusters, creates any new coarse/fine lattice nodes, and feeds the
  observation to both the fine node and its coarse parent. Returns [runtime'
  info] with info {:path :node :coarse-node :created [coarse? fine?]}."
  ([rt sdr observation] (observe! rt sdr observation nil))
  ([rt sdr observation opts]
   (let [[rt1 info] (if (:force-new? opts)
                      (force-grow! rt sdr (select-keys opts [:growth-mode :scale-base :k]))
                      (prepare! rt sdr))
         rt2 (observe-model! rt1 info observation opts)]
     [rt2 info])))
