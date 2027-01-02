(ns holon.agent.grounding
  "Generic grounding bridge between dynamic scope/region/codespace IDs,
  homeostatic need/drive changes and the discrete action-model/EFE interface.
  Stable external IDs bind deterministically to bounded latent-state indices
  via a registry (birth allocates, split allocates, merge combines rows,
  archive retains without reuse, unseen falls back to prior/nearest); outcome
  IDs are discretized per-need drive-delta bins plus optional event
  categories; EFE preference distributions derive from goals/log-preference
  drive reduction. Default-off, EDN-safe/checkpointable, no domain tokens."
  (:require [holon.agent.distill :as distill]
            [holon.agent.emission :as emission]
            [holon.agent.goals :as goals]
            [holon.agent.inference-model :as inference-model]
            [holon.agent.state-discovery :as state-discovery]
            [holon.canonical :as canon]
            [holon.numeric :as numeric]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)
(def schema-version 1)

(defn registry-capacity
  "Capacity for a monotonic, never-reusing state registry: explicit
  :max-basin-ids if configured, else generous headroom (64x active basin cap,
  at least 4096) so cumulative splits/relabels do not exhaust a registry sized
  only for currently active basins."
  [cfg]
  (let [cfg (or cfg {})]
    (long (or (:max-basin-ids cfg)
              (max 4096 (* 64 (long (:max-basins cfg 8))))))))

(defn make-state-registry
  ([] (make-state-registry {}))
  ([{:keys [max-active embeddings]}]
   {:schema-version schema-version :max-active (long (or max-active 64))
    :embeddings (or embeddings {}) :id->state {} :state->id {}
    :next-index 0 :active [] :archived {} :free-indices [] :overflow 0}))

(defn- check-space [reg]
  (when-not (and (map? reg) (= schema-version (:schema-version reg)))
    (throw (ex-info "invalid state registry" {:registry reg})))
  reg)

(defn state-index [reg id] (get-in (check-space reg) [:id->state id]))
(defn state-id [reg idx] (get-in (check-space reg) [:state->id (long idx)]))

(defn slot-name
  "The state in a slot, or a name for the slot if it is empty: its number,
  unless a state goes by that number."
  [reg idx]
  (let [idx (long idx) id (when reg (state-id reg idx))]
    (cond (some? id) id
          (and reg (state-index reg idx)) [:slot idx]
          :else idx)))

(defn ensure-state
  "Return [registry' idx]. Existing active IDs keep their index; unseen IDs
  consume a deterministic free slot before extending :next-index. Ordinary
  archived IDs remain monotonic; only atomically merged slots are recycled."
  [reg id]
  (check-space reg)
  (if-let [i (get-in reg [:id->state id])]
    [reg (long i)]
    (let [free (vec (:free-indices reg))
          recycled? (seq free)
          n (long (if recycled? (first free) (:next-index reg)))
          max-e (long (:max-active reg))]
      (when (and (not recycled?) (>= n max-e))
        (throw (ex-info "state registry active state capacity exhausted"
                        {:max-active max-e :next-index n
                         :active (count (:active reg)) :id id})))
      (let [reg' (-> reg
                     (assoc :free-indices (if recycled? (vec (rest free)) free))
                     (assoc-in [:id->state id] n)
                     (assoc-in [:state->id n] id)
                     (assoc :next-index (if recycled? (:next-index reg) (inc n))
                            :active (conj (vec (:active reg)) id)))]
        [reg' n]))))

(defn canonical-id
  "The live external ID for id: a state folded into another answers to its
  survivor, so memories recorded under the old name stay reachable."
  [reg id]
  (if (some? (get-in reg [:id->state id]))
    id
    (get-in reg [:redirects id] id)))

(defn folded-ids
  "The names of the states that were folded into id, latest first. What was
  recorded under them is about id now."
  [reg id]
  (filterv #(= id (get-in reg [:redirects %])) (rseq (vec (:redirect-order reg [])))))

(defn- redirect-state
  "Point retired, and everything already folded into it, at survivor. Only the
  most recent redirects are kept, in proportion to the registry's capacity."
  [reg survivor retired]
  (let [cap (* 64 (long (:max-active reg)))
        order (conj (vec (remove #{retired} (:redirect-order reg []))) retired)
        dropped (take (max 0 (- (count order) cap)) order)
        redirects (reduce-kv (fn [m id target]
                               (assoc m id (if (= target retired) survivor target)))
                             {} (:redirects reg {}))]
    (assoc reg
           :redirects (-> (apply dissoc redirects survivor dropped)
                          (assoc retired survivor))
           :redirect-order (vec (drop (count dropped) order)))))

(def terminal-state-id
  "External ID of the absorbing latent state entered when an episode ends and
  the environment names no destination of its own."
  ::terminal)

(defn allocatable?
  "True when id already has a slot or one is free within the registry and the
  optional model state count."
  [reg id model-states]
  (boolean
   (or (state-index reg id)
       (seq (:free-indices reg))
       (< (long (:next-index reg))
          (min (long (:max-active reg))
               (long (or model-states Long/MAX_VALUE)))))))

(defn can-make-room?
  "True when a full registry can fold live states to admit the terminal state
  and still tell a source from its destination."
  [reg model-states]
  (<= 3 (long (:max-active reg)) (long (or model-states Long/MAX_VALUE))))

(defn absorb-terminal
  "Record that the terminal state persists under every action with the outcome
  that ended the episode, so planning neither explores past it nor treats it as
  free of consequences."
  [model index outcome]
  (reduce (fn [m action]
            (belief/update-action-model
             m {:action action :state index :next-state index :outcome outcome}))
          model (range (long (:actions model)))))

(defn archive-state [reg id]
  (if-let [i (state-index reg id)]
    (-> reg
        (update :id->state dissoc id)
        (update :state->id dissoc i)
        (update :active (fn [a] (vec (remove #{id} a))))
        (assoc-in [:archived id] {:index i :retained true}))
    reg))

(defn nearest-state
  "Deterministic nearest active state by embedding if present, else nil."
  [reg embedding]
  (let [emb (:embeddings reg)]
    (when (and (seq emb) (sequential? embedding))
      (let [dist2 (fn [a b] (reduce + 0.0 (map (fn [x y] (let [d (- (double x) (double y))] (* d d))) a b)))
            best (reduce (fn [best [id e]]
                           (let [d (dist2 embedding e)
                                 bi (nth best 0)
                                 bd (nth best 1)]
                             (cond
                               (nil? bi) [id d]
                               (< d (double bd)) [id d]
                               (and (= d (double bd))
                                    (neg? (compare (str id) (str bi)))) [id d]
                               :else best)))
                         [nil nil] emb)]
        (first best)))))

(defn resolve-state
  "Resolve external ID to [registry idx source]; unseen uses nearest embedding
  if provided (ensuring it) else returns [registry nil :prior]."
  [reg id embedding]
  (if-let [i (state-index reg id)]
    [reg (long i) :bound]
    (if-let [near (when (and (seq (:embeddings reg)) (nil? (state-index reg id)))
                    (nearest-state reg embedding))]
      (let [[r i] (ensure-state reg near)] [r i :nearest])
      [reg nil :prior])))

(defn- merge-state-sources [si ri s]
  (cond
    (= s ri) []
    (= s si) (if (= ri si) [si] [si ri])
    :else [s]))

(defn- merged-counts
  [{:keys [counts A S D si ri]}]
  (vec (for [a (range A) s (range S) d (range D)]
         (reduce + 0.0
                 (for [s0 (merge-state-sources si ri s)]
                   (double (nth counts (+ (* (+ (* a S) s0) D) d))))))))

(defn- merge-outcome-counts [model si ri]
  (merged-counts {:counts (vec (:outcome-counts model))
                  :A (long (:actions model)) :S (long (:states model))
                  :D (long (:outcomes model)) :si si :ri ri}))

(defn- merge-transition-counts
  "What was counted from or to state `ri` now counts for `si`."
  [model si ri]
  (let [S (long (:states model))
        moved (fn [s] (if (= (long s) (long ri)) (long si) (long s)))]
    (reduce-kv (fn [acc i c]
                 (let [i (long i) row (quot i S)
                       to (+ (* (+ (* (quot row S) S) (long (moved (rem row S)))) S)
                             (long (moved (rem i S))))]
                   (update acc to (fnil + 0.0) c)))
               {} (belief/sparse-counts (:transition-counts model)))))

(defn- registry-state-indices [registry]
  (vec (sort (distinct (keep #(get-in registry [:id->state %])
                              (:active registry))))))

(defn- merge-factored-outcome-counts [model si ri]
  (let [A (long (:actions model)) S (long (:states model))]
    (into {}
          (for [m (:modalities model)
                :let [mid (:id m) K (long (:K m))
                      counts (get-in model [:modality-counts mid])]]
            [mid (merged-counts {:counts counts :A A :S S :D K :si si :ri ri})]))))

(defn- merge-model-states [model si ri]
  (let [base (assoc model
                    :transition-counts (merge-transition-counts model si ri))]
    (if (belief/factored-action-model? model)
      (assoc base :modality-counts (merge-factored-outcome-counts model si ri))
      (assoc base :outcome-counts (merge-outcome-counts model si ri)))))

(defn sync-action-model-indices
  "Sync action-model :active-state-indices with active registry state indices.
  Sets the key when the model tracks it or the registry has active states;
  preserves cached prepared matrices when the set is unchanged."
  [model registry]
  (if (and model registry)
    (let [idxs (registry-state-indices registry)]
      (if (or (contains? model :active-state-indices) (seq idxs))
        (belief/set-active-state-indices model idxs)
        model))
    model))

(defn reattach-action-model-caches
  "Reattach prepared-cache metadata to action models in cloned runtime state
  maps after arrays/clone-value strips metadata."
  [source target]
  (reduce (fn [t path]
            (let [s (get-in source path)
                  tm (get-in target path)]
              (if (and (map? s) (map? tm) (= :action-model (:type s)))
                (let [holder (belief/prepared-cache-holder s)]
                  (assoc-in t path
                            (belief/with-prepared-cache
                              tm (when holder @holder))))
                t)))
          target [[:regions :action-model] [:beliefs :action-model]]))

(defn merge-states
  "Merge retired state into survivor: collapse outgoing rows and incoming
  columns of the retired latent state into the survivor for both transition
  and outcome Dirichlet counts (retired row/columns become zero), then
  archive the retired external ID and expose its slot for deterministic reuse.
  Returns [model registry']."
  [model reg survivor retired]
  (let [si (state-index reg survivor)
        ri (state-index reg retired)
        both? (and (some? si) (some? ri))]
    (cond
      (and both? (= (long si) (long ri))) [model reg]
      both? (let [reg' (-> (archive-state reg retired)
                           (redirect-state survivor retired)
                           (update :free-indices conj (long ri))
                           (update :free-indices #(vec (sort %))))
                  m1 (belief/reset-prepared-cache
                      (merge-model-states model (long si) (long ri)))
                  m2 (if (contains? m1 :active-state-indices)
                       (belief/set-active-state-indices
                        m1 (registry-state-indices reg'))
                       m1)]
              [m2 reg'])
      :else [model (if (some? ri) (archive-state reg retired) reg)])))

(defn merge-and-recycle
  "Atomically fold retired evidence into survivor across action, emission,
  coupling, and alias state, then expose the retired slot for deterministic
  reuse. Emission, inference and alias models that are not there, or nil, are
  left out. The action model is what the slots belong to, so two states with a
  slot each cannot be folded without it: that throws. If one of them has no
  slot, or both have the same, nothing is folded and no model is needed.
  Returns one complete value with cache invalidation metadata."
  [{:keys [action-model registry emission inference-model state-discovery
           survivor-id retired-id]
    :as current}]
  (let [si (state-index registry survivor-id)
        ri (state-index registry retired-id)]
    (cond
      (or (nil? si) (nil? ri))
      (assoc current :cache-invalidated false)
      (= (long si) (long ri))
      (assoc current :cache-invalidated false)
      :else
      (let [[model registry'] (merge-states action-model registry
                                            survivor-id retired-id)
            registry' (update registry' :free-indices
                              (fn [free]
                                (vec (sort (distinct (conj (vec free) (long ri)))))))]
        (cond-> (assoc current
                       :action-model model
                       :registry registry'
                       :cache-invalidated true
                       :freed-index (long ri))
          emission
          (assoc :emission (emission/merge-states emission si ri))
          inference-model
          (assoc :inference-model (inference-model/merge-state-evidence
                                   inference-model si ri
                                   (:parent-map current)))
          state-discovery
          (assoc :state-discovery (state-discovery/merge-states
                                   state-discovery survivor-id retired-id)))))))

(defn- visits
  "How often something was counted to follow the state in slot `idx`."
  ^double [model idx]
  (let [S (long (:states model 0)) A (long (:actions model 0))
        counts (:transition-counts model)]
    (if (and idx counts (pos? S) (pos? A))
      (double (reduce + 0.0 (for [a (range A) next-state (range S)]
                              (double (get counts (+ (* (+ (* (long a) S) (long idx)) S)
                                                     (long next-state))
                                           0.0)))))
      0.0)))

(def ^:private rule-sample
  "Enough states to tell what usually follows an action."
  64)

(defn- worth-keeping
  "Function of a state ID: what would be lost without it. That is how much its
  outcomes differ from what usually follows the same actions, in nats, plus how
  much of the time the agent is there, up to 1. So a state where something
  happened once is worth more than one where nothing ever does, and among
  those the least visited goes first."
  [model registry]
  (let [S (long (:states model 0))
        ids (:active registry)
        total (max 1.0 (double (reduce + 0.0 (map #(visits model (state-index registry %)) ids))))
        tables (if-let [by-modality (:modality-counts model)]
                 (for [{:keys [id K]} (:modalities model)] [(get by-modality id) (long K)])
                 (when (and (:outcome-counts model) (:outcomes model))
                   [[(:outcome-counts model) (long (:outcomes model))]]))
        rows (for [[counts K] tables a (range (long (:actions model 0)))]
               (let [row (fn [idx] (mapv (fn [o] (double (get counts (+ (* (+ (* (long a) S) (long idx)) (long K)) (long o)) 0.0)))
                                         (range K)))
                     by-id (into {} (keep (fn [id]
                                            (when-let [idx (state-index registry id)]
                                              (let [r (row idx)]
                                                (when (pos? (double (reduce + r))) [id r])))))
                                 ids)]
                 [by-id (distill/general (take rule-sample (vals by-id)))]))
        rows (vec rows)]
    (fn [id]
      (+ (/ (double (visits model (state-index registry id))) total)
         (double (reduce + 0.0 (for [[by-id rule] rows
                                     :let [r (by-id id)] :when (and r rule)]
                                 (max 0.0 (double (distill/surprise r rule))))))))))

(defn fold-state
  "Fold one state into another in every model that indexes states."
  [{:keys [registry merge-level] :as current} survivor retired]
  (let [si (state-index registry survivor)
        ri (state-index registry retired)
        parent-map (if (= 0 merge-level)
                     (into {0 {ri si}}
                           (for [level (range 1 (count (get-in current [:inference-model :sizes])))]
                             [level {}]))
                     (:parent-map current))]
    (merge-and-recycle
     (cond-> (-> (dissoc current :merge-level)
                 (assoc :survivor-id survivor :retired-id retired))
       parent-map (assoc :parent-map parent-map)))))

(defn ensure-state-with-capacity
  "Ensure id by merging a low-evidence active state when allocation is full.
  Returns the complete model map with :index, or the ordinary ensure-state shape
  augmented with :index. Merge selection is deterministic and never uses basins."
  [current id]
  (letfn [(evidence-score [registry id]
            (visits (:action-model current) (state-index registry id)))
          (connectivity-score [registry left right]
            (let [left-idx (state-index registry left)
                  right-idx (state-index registry right)
                  S (long (:states (:action-model current) 0))
                  A (long (:actions (:action-model current) 0))
                  counts (:transition-counts (:action-model current))]
              (if (and left-idx right-idx counts (pos? S) (pos? A))
                (reduce (fn [total a]
                          (+ total
                             (double (get counts (+ (* (+ (* (long a) S) left-idx) S)
                                                    right-idx) 0.0))
                             (double (get counts (+ (* (+ (* (long a) S) right-idx) S)
                                                    left-idx) 0.0))))
                        0.0 (range A))
                0.0)))
          (distance [a b]
            (reduce + 0.0
                    (map (fn [x y]
                           (let [d (- (double x) (double y))]
                             (* d d)))
                         a b)))
          (survivor-for [registry retired]
            (let [candidates (remove #{retired terminal-state-id} (:active registry))
                  embeddings (:embeddings registry)
                  retired-embedding (get embeddings retired)
                  embedding-candidates (filter #(sequential? (get embeddings %)) candidates)]
              (when (seq candidates)
                (if (and (sequential? retired-embedding) (seq embedding-candidates))
                  (first
                   (sort-by (fn [candidate]
                              [(distance retired-embedding
                                         (get embeddings candidate))
                               (str candidate)])
                            embedding-candidates))
                  (first
                   (sort-by (fn [candidate]
                              [(- (connectivity-score registry retired candidate))
                               (- (evidence-score registry candidate))
                               (str candidate)])
                            candidates))))))]
    (let [protected-ids (:protected-ids current)
          merge-level (:merge-level current)
          current (dissoc current :protected-ids :merge-level)
          registry (:registry current)]
      (if-let [idx (state-index registry id)]
        (assoc current :index (long idx))
        (let [free (vec (:free-indices registry))
              next-index (long (:next-index registry))
              max-active (long (:max-active registry))]
          (if (or (seq free) (< next-index max-active))
            (let [[registry' idx] (ensure-state registry id)]
              (assoc current :registry registry' :index (long idx)))
            (let [protected-ids (conj (or protected-ids #{}) terminal-state-id)
                  candidates (sort-by str (remove protected-ids (:active registry)))
                  worth (worth-keeping (:action-model current) registry)
                  retired (first (sort-by (juxt worth str) candidates))
                  survivor (survivor-for registry retired)]
              (when-not survivor
                (throw (ex-info "state registry active state capacity exhausted"
                                {:max-active max-active :next-index next-index
                                 :active (count (:active registry)) :id id})))
              (let [merged (fold-state (cond-> current merge-level (assoc :merge-level merge-level))
                                       survivor retired)
                    [registry' idx] (ensure-state (:registry merged) id)]
                (assoc merged :registry registry' :index (long idx))))))))))

(def factored-schema-version 2)

(defn factored-schema? [schema]
  (and (map? schema)
       (= factored-schema-version (:schema-version schema))
       (= :factored (:mode schema))))

(defn validate-flat-outcome-schema!
  "Reject factored outcome schemas at consumers that only accept flat outcome
  indices. Returns schema unchanged for legacy flat schemas."
  [schema context]
  (when (factored-schema? schema)
    (throw (ex-info "factored outcome schema is not supported by this consumer"
                    {:error :invalid-hierarchy
                     :context context :outcome-schema schema})))
  schema)

(defn- id-name [x]
  (cond
    (keyword? x) (name x)
    (symbol? x) (name x)
    :else (str x)))

(defn- modality-key [prefix id]
  (keyword prefix (id-name id)))

(defn- need-modalities [needs]
  (vec (for [need needs
             :let [id (:id need)]]
         {:id (modality-key "need" id)
          :source :need :need id :type :categorical :K 3 :precision 1.0
          :outcomes [{:id :loss :bin -1}
                     {:id :stable :bin 0}
                     {:id :gain :bin 1}]})))

(defn- event-spec [ev]
  (if (map? ev)
    (do (when (nil? (:id ev))
          (throw (ex-info "event modality requires :id"
                          {:error :invalid-outcome-schema :event ev})))
        (merge {:type :binary} ev))
    {:id ev :type :binary}))

(defn- event-outcomes [type max-count]
  (if (= type :count)
    (vec (for [k (range (inc max-count))]
           {:id (keyword (str "count-" k)) :count k}))
    [{:id :absent :value 0} {:id :present :value 1}]))

(defn- event-modality [spec]
  (let [id (:id spec)
        type (:type spec :binary)
        max-count (when (= type :count) (long (or (:max-count spec) 0)))]
    (when-not (contains? #{:binary :count} type)
      (throw (ex-info "event modality type must be :binary or :count"
                      {:error :invalid-outcome-schema :event id :type type})))
    (when (and (= type :count) (neg? max-count))
      (throw (ex-info "count modality :max-count must be non-negative"
                      {:error :invalid-outcome-schema :event id
                       :max-count max-count})))
    (cond-> {:id (modality-key "event" id)
             :source :event :event id :type type :precision 1.0
             :outcomes (event-outcomes type (or max-count 0))}
      (= type :count) (assoc :K (inc max-count) :max-count max-count)
      (= type :binary) (assoc :K 2))))

(defn- schema-fail [msg data]
  (throw (ex-info msg (assoc data :error :invalid-outcome-schema))))

(defn- reward-modality [spec]
  (when spec
    (let [spec (if (map? spec) spec {:id spec})
          id (or (:id spec) :external)
          edges (vec (or (:bin-edges spec) [-1.0e-9 1.0e-9]))
          outcomes (vec (or (:outcomes spec)
                            (mapv (fn [i] {:id (keyword (str "bin-" i))})
                                  (range (inc (count edges))))))]
      (when-not (and (keyword? id)
                     (every? canon/finite-number? edges)
                     (apply < edges)
                     (= (count outcomes) (inc (count edges))))
        (schema-fail "reward modality requires sorted finite bin edges and matching outcomes"
                     {:reward spec}))
      {:id (modality-key "reward" id)
       :source :reward :reward id :type :categorical
       :K (count outcomes)
       :precision 1.0
       :bin-edges edges
       :outcomes outcomes})))

(defn- apply-modality-weights [modalities opts]
  (if-let [weights (:modality-weights opts)]
    (do (canon/check-nonneg-keyed-map (map :id modalities) weights schema-fail)
        (mapv (fn [m]
                (if (contains? weights (:id m))
                  (assoc m :precision (double (get weights (:id m))))
                  m))
              modalities))
    modalities))(defn- make-factored-schema [needs events {:keys [threshold] :as opts}]
  (let [th (double (or threshold 0.05))
        needs (vec needs)
        specs (mapv event-spec (or events []))
        modalities (apply-modality-weights
                    (vec (concat (need-modalities needs)
                                 (map event-modality specs)
                                 (when-let [r (reward-modality (:reward opts))] [r])))
                    opts)]
    {:schema-version factored-schema-version
     :mode :factored
     :needs needs
     :events (mapv :id specs)
     :threshold th
     :modalities modalities}))

(defn- legacy-outcome-schema [needs events threshold]
  (let [th (double (or threshold 0.05))
        needs (vec needs)
        event-ids (vec events)
        per (vec (for [need needs
                       bin [-1 0 1]
                       :let [id (:id need)
                             k (str (name id) ":" (if (neg? bin) :loss
                                                      (if (pos? bin) :gain :stable)))]]
                   {:id k :need id :bin bin :threshold th}))
        entries (vec (concat (map-indexed (fn [i b] (assoc b :index i)) per)
                             (map-indexed (fn [i ev]
                                            {:id (str "event:" (name ev)) :event ev
                                             :index (+ (count per) i)})
                                          event-ids)))]
    {:schema-version schema-version :needs needs :events event-ids
     :threshold th :entries entries :size (count entries)}))

(defn make-outcome-schema
  "Outcome schema from needs and events. Legacy flat mode (default) returns
  winner-take-all bin/event entries with stable flat indices. With
  :factored? true returns schema v2 with named independent modalities:
  per-need categorical loss/stable/gain and per-event binary/count."
  ([needs] (make-outcome-schema needs [] {}))
  ([needs events] (make-outcome-schema needs events {}))
  ([needs events opts]
   (if (:factored? opts)
     (make-factored-schema needs events opts)
     (legacy-outcome-schema needs events (:threshold opts)))))

(defn- need-span [need]
  (let [[lo hi] (goals/need-range need)
        span (- (double hi) (double lo))]
    (if (> span 1.0e-12) span 1.0)))

(defn- need-spans [schema]
  (into {} (for [n (:needs schema)] [(:id n) (need-span n)])))

(defn- changed-outcome-candidates [entries deltas th spans]
  (vec (for [e entries
             :when (and (:need e) (contains? deltas (:need e)))
             :let [d (double (get deltas (:need e) 0.0))
                   span (double (get spans (:need e) 1.0))
                   b (cond (> d th) 1 (< d (- th)) -1 :else 0)]
             :when (and (= (long (:bin e)) (long b))
                        (not (zero? (long b))))]
         {:index (:index e) :need (:need e) :bin (long b)
          :magnitude (/ (Math/abs d) span)})))

(defn- best-changed-outcome [changed]
  (when (seq changed)
    (first (sort-by (fn [c]
                      [(- (double (:magnitude c))) (long (:index c))])
                    changed))))

(defn- event-outcome-index [entries event-set]
  (some (fn [e]
          (when (and (:event e) (contains? event-set (:event e)))
            (:index e)))
        entries))

(defn- stable-outcome-index [entries deltas]
  (some (fn [e]
          (when (and (:need e) (= 0 (:bin e))
                     (contains? deltas (:need e)))
            (:index e)))
        entries))

(defn- legacy-encode-outcome [schema deltas events]
  (let [th (double (:threshold schema 0.05))
        entries (:entries schema)
        changed (changed-outcome-candidates entries deltas th
                                            (need-spans schema))
        best (best-changed-outcome changed)
        event-index (event-outcome-index entries (set events))
        stable-index (stable-outcome-index entries deltas)]
    (or (:index best) event-index stable-index 0)))

(defn- need-outcome-index [th delta]
  (let [d (double delta) th (double th)]
    (cond
      (> d th) 2
      (< d (- th)) 0
      :else 1)))

(defn- event-count [events event-id]
  (cond
    (map? events)
    (let [v (get events event-id 0.0)]
      (cond
        (number? v) (double v)
        (true? v) 1.0
        :else 0.0))
    (or (set? events) (sequential? events))
    (if (some #(= event-id %) events) 1.0 0.0)
    :else 0.0))

(defn- event-modality-outcome [modality events]
  (let [n (event-count events (:event modality))]
    (case (:type modality)
      :count (min (long (:max-count modality 0))
                  (max 0 (long n)))
      :binary (if (pos? n) 1 0)
      0)))

(defn- reward-outcome-index [modality reward]
  (let [x (double (or reward 0.0))]
    (count (filter #(<= (double %) x) (:bin-edges modality)))))

(defn- factored-modality-outcome [modality deltas events th reward]
  (case (:source modality)
    :need (need-outcome-index th (get deltas (:need modality) 0.0))
    :event (event-modality-outcome modality events)
    :reward (reward-outcome-index modality reward)
    0))

(defn- factored-encode-outcome [schema deltas events reward]
  (let [th (double (:threshold schema 0.05))]
    (into {}
          (for [m (:modalities schema)]
            [(:id m) (factored-modality-outcome m deltas events th reward)]))))

(defn encode-observation-outcome
  "Encode one observation map with :need-deltas, :events and optional :reward.
  Factored schemas return every modality independently, including signed reward
  bins when configured. Legacy schemas preserve winner-take-all behavior."
  [schema {:keys [need-deltas events reward]}]
  (if (factored-schema? schema)
    (factored-encode-outcome schema (or need-deltas {}) (or events #{}) reward)
    (legacy-encode-outcome schema (or need-deltas {}) (or events #{}))))

(defn encode-outcome
  "Encode observations to an outcome. Legacy flat schema returns a single
  deterministic winner-take-all outcome index (or first stable bin/0). Factored
  schema returns a modality-id -> outcome-index map covering every independent
  need/event modality, preserving simultaneous events and per-need deltas."
  [schema deltas events]
  (if (factored-schema? schema)
    (factored-encode-outcome schema deltas events nil)
    (legacy-encode-outcome schema deltas events)))

(defn- need-inside? [need h]
  (let [[lo hi] (goals/need-range need)]
    (and (>= (double h) (double lo)) (<= (double h) (double hi)))))

(defn observe-outcome-sizes
  "Keep the mean size of the changes seen for each need and outcome bin.
  `sizes` is {need-id {bin {:n count :mean delta}}}. A bin only says that a
  need rose or fell; what that is worth depends on how far it moved."
  [sizes schema deltas]
  (let [th (double (:threshold schema 0.05))]
    (reduce-kv
     (fn [m need-id delta]
       (let [d (double delta)
             bin (cond (> d th) 1 (< d (- th)) -1 :else 0)
             {:keys [n mean] :or {n 0 mean 0.0}} (get-in m [need-id bin])
             n' (inc (long n))]
         (assoc-in m [need-id bin]
                   {:n n' :mean (+ (double mean)
                                   (/ (- d (double mean)) (double n')))})))
     (or sizes {}) (or deltas {}))))

(defn- need-after
  "Expected need value after outcome `bin`: the mean change seen so far, or
  one threshold step when that outcome was never seen."
  [need bin {:keys [h th sizes]}]
  (+ (double h)
     (double (or (get-in sizes [(:id need) (long bin) :mean])
                 (* (double bin) (double th) (double (need-span need)))))))

(defn- need-move-utility [need h h2]
  (let [span (need-span need)
        h2 (double h2)
        base (- (double (goals/drive need h))
                (double (goals/drive need h2)))
        sp (double (:setpoint need 0.0))
        w (double (or (:weight need) 1.0))
        shaped (/ (* w (- (Math/abs (- (double h) sp))
                          (Math/abs (- h2 sp))))
                  span)]
    (if (and (== 0.0 (double base))
             (need-inside? need h)
             (need-inside? need h2))
      shaped
      base)))

(defn- event-utility [opts event]
  (let [eus (or (:event-utilities opts) (:event-preferences opts) {})]
    (double (or (get eus event)
                (get eus (keyword event))
                (get eus (name event))
                0.0))))

(defn- need-outcome-utility [need bin {:keys [h w needs values] :as opts}]
  (let [h2 (need-after need bin opts)
        base (need-move-utility need h h2)]
    (if (pos? (double w))
      (let [post-values (assoc (or values {}) (:id need) h2)
            total (goals/total-drive-at (vec needs) post-values)]
        (- (double base) (* (double w) (double total))))
      base)))

(defn- legacy-outcome-utilities [schema needs values opts]
  (let [by-id (into {} (for [n needs] [(:id n) n]))
        th (double (:threshold schema 0.05))
        opts (or opts {})
        sw (goals/top-down-number :sojourn-cost-weight
                                  (get opts :sojourn-cost-weight 0.0))]
    (vec
     (for [e (:entries schema)]
       (double
        (cond
          (:event e) (event-utility opts (:event e))
          (:need e) (if-let [need (get by-id (:need e))]
                      (need-outcome-utility
                       need (:bin e)
                       {:h (double (get values (:need e) 0.0))
                        :sizes (:outcome-sizes opts)
                        :th th :w sw :needs needs :values values})
                      0.0)
          :else 0.0))))))

(defn- sojourn-weight [opts]
  (goals/top-down-number :sojourn-cost-weight
                         (get (or opts {}) :sojourn-cost-weight 0.0)))

(defn- need-modality-utilities
  [{:keys [schema needs values opts modality]}]
  (let [by-id (into {} (for [n needs] [(:id n) n]))
        need-id (:need modality)
        need (get by-id need-id)
        sw (sojourn-weight opts)
        th (double (:threshold schema 0.05))]
    (if need
      (mapv (fn [outcome]
              (double (need-outcome-utility
                       need (:bin outcome)
                       {:h (double (get values need-id 0.0))
                        :sizes (:outcome-sizes opts)
                        :th th :w sw :needs needs :values values})))
            (:outcomes modality))
      (vec (repeat (long (:K modality)) 0.0)))))

(defn- explicit-outcome-utilities [opts modality]
  (let [um (or (:outcome-utilities opts) (:outcome-preferences opts) {})
        ks [(:id modality) (:event modality) (:reward modality)]
        u (some #(get um %) ks)]
    (when (some? u)
      (let [v (vec u)]
        (if-not (= (count v) (long (:K modality)))
          (throw (ex-info "outcome utility vector has wrong modality cardinality"
                          {:modality (:id modality)
                           :expected (long (:K modality))
                           :actual (count v)}))
          (mapv double v))))))

(defn- event-modality-utilities [opts modality]
  (let [explicit (explicit-outcome-utilities opts modality)
        u (event-utility opts (or (:reward modality) (:event modality)))
        K (long (:K modality))]
    (cond
      explicit explicit
      (= :count (:type modality))
      (vec (for [k (range K)] (* (double k) u)))
      :else
      (vec (for [o (range K)] (if (zero? (long o)) 0.0 u))))))

(defn- factored-outcome-utilities [schema needs values opts]
  (let [needs (vec needs)]
    (into {}
          (for [m (:modalities schema)]
            [(:id m) (case (:source m)
                       :need (need-modality-utilities
                              {:schema schema :needs needs :values values
                               :opts opts :modality m})
                       :event (event-modality-utilities opts m)
                       :reward (event-modality-utilities opts m)
                       (vec (repeat (long (:K m)) 0.0)))]))))

(defn outcome-utilities
  "Utility per outcome. Legacy flat schema returns a vector over flat entries:
  need outcomes score drive reduction with span-normalized setpoint shaping
  inside the healthy range, plus optional :sojourn-cost-weight total-drive
  shaping; event outcomes use :event-utilities/:event-preferences. Factored
  schema returns {modality-id [utility ...]} independently per modality."
  ([schema needs values] (outcome-utilities schema needs values {}))
  ([schema needs values opts]
   (if (factored-schema? schema)
     (factored-outcome-utilities schema needs values opts)
     (legacy-outcome-utilities schema needs values opts))))

(defn- check-beta [beta]
  (let [b (double beta)]
    (when-not (and (number? beta) (canon/finite-number? beta) (pos? b))
      (throw (ex-info "preference beta must be positive finite"
                      {:error :invalid-preference :beta beta})))
    b))

(defn- softmax-preferences [utilities beta]
  (let [b (check-beta beta)
        u (vec utilities)
        n (count u)
        z (double-array n)]
    (dotimes [i n] (aset z i (* b (double (nth u i)))))
    (vec (numeric/softmax-region n z))))

(defn- factored-preferences
  [{:keys [schema needs values opts beta]}]
  (let [utilities (factored-outcome-utilities schema needs values opts)]
    (into {}
          (for [[mid u] utilities]
            [mid (softmax-preferences u beta)]))))

(defn preferences-from-needs
  "P_g(o)=softmax(beta * utility(o)) derived from goals/log-preference drive
  reduction. Legacy flat schema returns one probability vector; factored schema
  returns {modality-id probability-vector} with each modality owning its own
  preference distribution. Fourth argument may be beta or an opts map with
  :beta and outcome-utilities options (:event-utilities/:event-preferences,
  :sojourn-cost-weight, :outcome-sizes from observe-outcome-sizes)."
  ([schema needs values] (preferences-from-needs schema needs values 1.0))
  ([schema needs values beta-or-opts]
   (let [opts (if (map? beta-or-opts) beta-or-opts {})
         beta (if (map? beta-or-opts)
                (double (:beta beta-or-opts 1.0))
                (double beta-or-opts))]
     (if (factored-schema? schema)
       (factored-preferences {:schema schema :needs needs :values values
                              :opts opts :beta beta})
       (softmax-preferences
        (legacy-outcome-utilities schema needs values opts) beta)))))

(defn- log-pref-vector [p]
  (mapv #(Math/log (max 1.0e-12 (double %))) p))

(defn log-preferences
  "Convert preference probability vector (legacy) or {modality-id vector}
  (factored) to log preferences clamped at 1e-12."
  [prefs]
  (if (map? prefs)
    (into {} (for [[mid p] prefs] [mid (log-pref-vector p)]))
    (log-pref-vector prefs)))

(defn- grounded-action-inputs [registry opts]
  (let [{:keys [actions outcomes prior forget novelty-prior]} opts
        S (max 1 (long (:max-active registry 64)))
        p (or prior 1.0)
        base {:actions actions :states S
              :prior p :forget (or forget 0.99)
              :active-state-indices (registry-state-indices registry)
              :novelty-prior (or novelty-prior p)}]
    (cond
      (contains? opts :outcome-schema)
      (assoc base :outcome-schema (:outcome-schema opts))
      (contains? opts :modalities)
      (assoc base :modalities (:modalities opts))
      :else
      (assoc base :outcomes outcomes))))

(defn grounded-action-model
  "Create an action model sized for bounded registry states and fixed action
  count. Legacy options use :outcomes (flat schema v1); factored options accept
  :outcome-schema (factored v2) or :modalities. Tracks allocated registry state
  indices and an explicit novelty-prior allowance for unallocated states."
  [registry opts]
  (belief/make-action-model (grounded-action-inputs registry opts)))

(defn learn-grounded-transition
  "Update registry/action-model from an observed external-ID transition:
  (state-id,action)->(next-state-id,outcome-id). Unseen states allocate;
  returns [model' registry' indices]."
  [model registry {:keys [state next-state action outcome]}]
  (let [[reg1 si src1] (resolve-state registry state nil)
        [reg2 si2 src2] (resolve-state reg1 next-state nil)
        _ (when (nil? si) (throw (ex-info "unseen state has no registry row" {:state state})))
        _ (when (nil? si2) (throw (ex-info "unseen next-state has no registry row" {:next-state next-state})))
        active (registry-state-indices reg2)
        model0 (if (contains? model :active-state-indices)
                 (belief/set-active-state-indices model active)
                 model)
        model' (belief/action-model-update model0 action si si2 outcome)]
    [model' reg2 {:state-index (long si) :next-state-index (long si2)
                  :sources [src1 src2]}]))
