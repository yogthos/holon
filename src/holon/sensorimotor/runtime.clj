(ns holon.sensorimotor.runtime
  "Generic closed-loop sensorimotor runtime over the schema-v1 state.

  Orchestrates one explicit stage order and one owner per state transition:
  perceive/fuse (sensory pipeline + versioned observation) -> spatial pooler ->
  action-conditioned temporal memory with efference copy -> scope/lattice ->
  optional bounded episodic retrieval and hierarchical inference -> region/
  codespace and action-conditioned belief update -> EFE/habitual/arbiter
  decision -> one shared action-space action -> env step -> normalized learn/
  credit/attention -> efference copy + derived telemetry. Stage mechanics live
  in reusable collaborators; domain adapters only supply sensory mapping,
  environment callbacks, actions/rewards/needs and configuration. All stages
  are pure state transforms over the runtime map so snapshot/restore/reset are
  deterministic and whole-loop; telemetry is derived from the state snapshot."
  (:require [holon.agent.agenda :as agenda]
            [holon.agent.attention :as attention]
            [holon.agent.features :as features]
            [holon.agent.auxiliary :as auxiliary]
            [holon.agent.consolidation :as consolidation]
            [holon.agent.context-split :as context-split]
            [holon.agent.relevance :as relevance]
            [holon.columns.sensory-regions :as regions]
            [holon.agent.fill-in :as fill-in]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.decision :as decision]
            [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as episodic-retrieval]
            [holon.agent.frame-plan :as frame-plan]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as grounding]
            [holon.agent.habitual :as habitual]
            [holon.agent.hierarchical-inference-model :as hmodel]
            [holon.agent.hierarchical-inference-observation :as hobs]
            [holon.agent.hierarchy-runtime :as hierarchy-runtime]
            [holon.agent.spacetime :as spacetime]
            [holon.columns.atlas :as atlas]
            [holon.columns.models :as models]
            [holon.agent.working-context :as working-context]
            [holon.arrays :as arrays]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.free-energy :as fe]
            [holon.region.belief :as belief]
            [holon.region.decision :as region-decision]
            [holon.region.state :as rst]
            [holon.scope.runtime :as srt]
            [holon.sensorimotor :as sm]
            [holon.sensory :as sensory]
            [holon.spatial.online :as online]
            [holon.store :as store]))

(set! *unchecked-math* true)

(def runtime-schema-version 1)

(defn- fail! [msg data]
  (throw (ex-info msg (merge {:error :invalid-runtime} data))))

(defn- validate-state? [runtime]
  (let [cfg (or (::config runtime) {})]
    (boolean (or (:validate? cfg) (:validate-state? cfg)))))

(defn- maybe-validate-state! [runtime]
  (when (validate-state? runtime)
    (sm/validate-state (dissoc runtime ::config ::collaborators))))

(defn- env-initial [env-spec]
  (when-not (map? env-spec)
    (fail! "runtime :env must be a map with :initial :observe :step" {:env env-spec}))
  (when-not (fn? (:observe env-spec))
    (fail! "runtime :env needs :observe fn" {:env env-spec}))
  (when-not (fn? (:step env-spec))
    (fail! "runtime :env needs :step fn" {:env env-spec}))
  (when-not (contains? env-spec :initial)
    (fail! "runtime :env needs :initial state" {:env env-spec}))
  (:initial env-spec))

(defn- make-pipeline-from [opts]
  (cond
    (some? (:pipeline opts))
    (arrays/clone-value (:pipeline opts))
    (sequential? (:adapters opts))
    (sensory/make-pipeline (:adapters opts))
    :else
    (fail! "runtime needs :adapters or :pipeline" {:opts (keys opts)})))

(defn- encode-observation
  "Runtime observation encoder. `raw` always comes from sensory/pipeline-observe
  (a canonical fused observation), so the shared encoder skips re-canonicalizing
  it while still validating numeric option maps/action encodings."
  ([raw aspace prev-action needs drives attention]
   (encode-observation raw aspace prev-action needs drives attention nil))
  ([raw aspace prev-action needs drives attention drive-features]
   (sm/encode-observation raw
                          {:action-space aspace
                           :previous-action prev-action
                           :needs (or needs {})
                           :drives (or drives {})
                           :drive-features drive-features
                           :attention (or attention {:focus []})
                           :sensory-validated? true})))

;; --- standard collaborators -------------------------------------------------

(defn- default-htm-bits [htm width]
  (let [w (long width)]
    (if (and (map? htm) (pos? w))
      (vec (sort (distinct (map long (seq (:active-cells htm))))))
      [])))

(defn- default-region-bits [regions width]
  (let [live (or (:regions regions) regions {})
        archived (set (keys (:archived-regions regions {})))]
    (vec (for [[i rid] (map-indexed vector (sort-by pr-str (keys live)))
               :let [h (get-in live [rid :decision-head])]
               :when (and (< (long i) (long width))
                          (not (contains? archived rid))
                          (pos? (long (:visits h 0))))]
           (long i)))))

(defn- default-drive-bits [drives width]
  (vec (for [[i [k v]] (map-indexed vector (sort-by (comp pr-str key) drives))
             :when (and (< (long i) (long width))
                        (> (double v) 0.5))]
         (long i))))

(def ^:private region-modality (keyword "region"))
(def ^:private region-id-key (keyword "region-id"))

(defn- drive-lane-bits-for [lane width [k v]]
  (when (or (= lane (name k))
            (and (= lane "signed-velocity") (= k :velocity)))
    (goals/drive-lane-bits (goals/drive-lane-value lane v) width)))

(defn- drive-need-bits [nm width [id lanes]]
  (let [prefix (str "drive-" (name id) "-")]
    (when (and (>= (count nm) (count prefix))
               (= prefix (subs nm 0 (count prefix))))
      (let [lane (subs nm (count prefix))]
        (some (partial drive-lane-bits-for lane width) lanes)))))

(defn- drive-feature-block-bits [df bid width]
  (let [nm (name bid)]
    (some (partial drive-need-bits nm width) (get (or df {}) :needs {}))))

(defn standard-joint-sdr
  "Default joint SDR over the shared descriptor blocks. Supports :htm (TM
  active/winner cells), region modality (regions with decision visits), :drive
  (drives above 0.5) by block id or modality, plus optional
  :joint-block-fns config overrides keyed by block id."
  [descriptor config ctx]
  (let [block-fns (:joint-block-fns config)
        blocks (into {}
                     (for [[bid b] (:blocks descriptor)
                           :let [mod (:modality b) width (long (:width b))
                                 df-bits (drive-feature-block-bits (:drive-features ctx) bid width)]
                           :let [bits (cond
                                        (contains? block-fns bid) ((get block-fns bid) ctx)
                                        (some? df-bits) df-bits
                                        (= :htm mod) (default-htm-bits (:htm ctx) width)
                                        (or (= region-modality mod) (= :regions mod))
                                        (default-region-bits (:regions ctx) width)
                                        (= :drive mod) (default-drive-bits (:drives ctx) width)
                                        (= :sensory mod) (vec (take width (:features ctx)))
                                        (= :goal mod) (hierarchy-runtime/goal-block-bits
                                                       (:hierarchy ctx) bid width)
                                        :else [])]]
                       [bid bits]))]
    (habitual/joint-sdr descriptor blocks)))

(defn- fit-htm-layout [layout htm]
  (let [columns (long (get-in htm [:params :column-count] 0))
        cells-per-column (long (get-in htm [:params :cells-per-column] 1))
        cells (* columns cells-per-column)
        descriptor (:descriptor layout)
        blocks (vec (sort-by :offset (vals (:blocks descriptor {}))))]
    (if (and (pos? cells)
             (some #(and (= :htm (:modality %))
                         (< (long (:width %)) cells)) blocks))
      (assoc layout :descriptor
             (sm/feature-space-descriptor
              (mapv (fn [block]
                      (let [b (select-keys block [:id :kind :width :modality])]
                        (if (= :htm (:modality block))
                          (update b :width max cells)
                          b)))
                    blocks)))
      layout)))

(defn- region-entity-id [config ctx]
  (or (when-let [f (:regions-entity-fn config)] (f ctx))
      (:entity-id (:env-observation ctx))
      (when-let [fid (:scope-fine-id ctx)]
        (keyword "scope" (str "entity-" fid)))
      :scope))

(defn- complete-transition? [tr]
  (and (map? tr)
       (every? #(some? (get tr %))
               [:action :state :next-state :outcome])))

(defn- default-region-event [config ctx]
  (let [event (or (:regions-event-fn config)
                  (fn [ctx]
                    (let [eo (:env-observation ctx)
                          eid (region-entity-id config ctx)]
                      {:channels (or (:channels eo) {})
                       :observations (or (:observations eo)
                                         [{:entity-id eid
                                           :features (vec (:features ctx))
                                           :value 1.0}])})))
        base (event ctx)
        _ (when-not (map? base)
            (fail! "region-event-fn must return a map" {:event base}))
        tr (:last-transition ctx)
        valid-transition? (complete-transition? tr)]
    (cond-> base
      valid-transition?
      (assoc :action-transition
             (select-keys tr [:action :state :next-state :outcome region-id-key]))
      (and (map? tr) (contains? tr :action))
      (assoc :actions {:option (:action tr) :reward (:reward tr 0.0)}))))

(defn- learning?
  "False only when the configuration freezes the agent."
  [config]
  (boolean (get config :learn? true)))

(defn- standard-regions [regions ctx]
  (let [ev (default-region-event (:config ctx) ctx)]
    (if (empty? ev)
      regions
      (rst/commit regions ev))))

(defn- resolved-need-concern? [active-id drive-features]
  (when (and active-id drive-features
             (contains? (:needs drive-features) active-id))
    (let [m (get-in drive-features [:needs active-id])]
      (and (<= (double (:drive m 0.0)) 0.0)
           (<= (double (:floor-proximity m 0.0)) 0.0)))))

(defn- need-concerns [drive-features]
  (when drive-features
    (into {}
          (for [[id m] (:needs drive-features)
                :when (or (pos? (double (:drive m 0.0)))
                          (> (double (:floor-proximity m 0.0)) 0.0))]
            [id {:id id :kind :need
                 :drive (double (:drive m 0.0))
                 :magnitude (+ (double (:deficit m 0.0))
                               (double (:floor-proximity m 0.0)))
                 :surprise (double (:urgency m 0.0))}]))))

(defn- resolve-stale-agenda [agenda-state drive-features]
  (let [active-id (:active agenda-state)]
    (if (resolved-need-concern? active-id drive-features)
      (agenda/resolve-concern agenda-state active-id {:healthy true})
      agenda-state)))

(defn- next-agenda [{:keys [agenda-state drive-features ecfg runtime]}]
  (when agenda-state
    (let [a0 (resolve-stale-agenda agenda-state drive-features)
          concerns (need-concerns drive-features)
          cf (:agenda-candidates-fn ecfg)
          concerns (if cf
                     (merge concerns (cf {:drive-features drive-features
                                          :agenda a0 :runtime runtime}))
                     concerns)]
      (agenda/update-agenda a0 concerns))))

(defn- obs-state-id [ctx]
  (let [eo (:env-observation ctx)]
    (or (:state-id eo) (:decision-state eo))))

(defn- alias-state-id [ctx]
  (when-let [{:keys [parent-id context-bits]} (:alias-proposal ctx)]
    (let [registry (get-in ctx [:grounding :registry])
          model-states (get-in ctx [:beliefs :action-model :states])
          capacity (long (min (long (:max-active registry 0))
                              (long (or model-states Long/MAX_VALUE))))
          free? (seq (:free-indices registry))]
      (when (or free? (< (long (:next-index registry 0)) capacity))
        [:context-alias parent-id (vec context-bits)]))))

(defn- grounding-state-ids
  [{:keys [env-result grounding state-fn next-fn ctx terminal?]}]
  (let [model-states (or (get-in ctx [:regions :action-model :states])
                         (get-in ctx [:beliefs :action-model :states]))
        sid (or (alias-state-id ctx)
                (get-in env-result [:transition :state-id])
                (when state-fn (state-fn ctx))
                (obs-state-id ctx)
                (when-not state-fn (:scope-fine-id ctx))
                (:current-id grounding))
        nsid (or (get-in env-result [:transition :next-state-id])
                 (when next-fn (next-fn ctx))
                 (when (and terminal?
                            (or (grounding/allocatable?
                                 (:registry grounding) grounding/terminal-state-id
                                 model-states)
                                (grounding/can-make-room?
                                 (:registry grounding) model-states)))
                   grounding/terminal-state-id)
                 sid)
        canonical (partial grounding/canonical-id (:registry grounding))]
    [(canonical sid) (canonical nsid)]))

(defn- grounding-default-id [ctx state-fn]
  (or (when state-fn (state-fn ctx))
      (when-not state-fn (get (:env-observation ctx) :state-id))
      (when-not state-fn (get (:env-observation ctx) :decision-state))
      (when-not state-fn (:scope-fine-id ctx))))

(defn- observed-ground-id [config ctx]
  (let [g (:grounding ctx)
        id (or (grounding-default-id ctx (get-in config [:grounding :state-fn]))
               (:current-id g))]
    (when (some? id) (grounding/canonical-id (:registry g) id))))

(defn- grounding-record [{:keys [si nsii sid nsid outcome deltas]}]
  {:state si :next-state nsii :state-id sid
   :next-state-id nsid :outcome outcome :need-deltas deltas})

(defn- grounding-model-state [grounding ctx]
  (let [inference (or (:inference ctx) (get-in ctx [:runtime :inference]))
        action-model (or (get-in ctx [:regions :action-model])
                         (get-in ctx [:beliefs :action-model]))]
    (cond-> (assoc grounding :merge-level 0)
      action-model (assoc :action-model action-model)
      inference (assoc :emission (:emission inference)
                       :inference-model (get-in inference [:learner :model])
                       :state-discovery (:state-discovery inference)))))

(defn- ensure-ground-registry [grounding sid nsid]
  (let [protected-ids (set (remove nil? [sid nsid]))
        current (assoc grounding :protected-ids protected-ids)
        with-sid (if (some? sid)
                   (grounding/ensure-state-with-capacity current sid)
                   current)
        with-nsid (if (some? nsid)
                    (grounding/ensure-state-with-capacity
                     (assoc with-sid :protected-ids protected-ids) nsid)
                    with-sid)
        registry (:registry with-nsid)]
    [(dissoc with-nsid :index :protected-ids)
     (when (some? sid) (grounding/state-index registry sid))
     (when (some? nsid) (grounding/state-index registry nsid))]))

(defn- merged-inference-state [inference grounding]
  (if (and inference grounding)
    (cond-> inference
      (contains? grounding :emission) (assoc :emission (:emission grounding))
      (contains? grounding :inference-model)
      (assoc-in [:learner :model] (:inference-model grounding))
      (contains? grounding :state-discovery)
      (assoc :state-discovery (:state-discovery grounding)))
    inference))

(defn- grounding-update-state [opts]
  (let [{:keys [grounding config deltas events ctx terminal?]} opts
        outcome (grounding/encode-observation-outcome
                 (:outcome-schema grounding)
                 {:need-deltas deltas :events events
                  :reward (:reward (:env-result opts))})
        ctx-for-state (assoc ctx :env-result (:env-result opts)
                             :action (:action-id opts)
                             :observation (:observation opts)
                             :needs (:needs opts))
        [sid nsid] (grounding-state-ids
                    {:env-result (:env-result opts) :grounding grounding
                     :terminal? terminal?
                     :state-fn (:state-fn config)
                     :next-fn (:next-state-fn config)
                     :ctx ctx-for-state})
        [updated si nsii] (ensure-ground-registry
                           (grounding-model-state grounding ctx-for-state) sid nsid)]
    (assoc updated
           :current-id (when-not terminal? nsid)
           :last-grounded (grounding-record
                           {:si si :nsii nsii :sid sid :nsid nsid
                            :outcome outcome :deltas deltas}))))

(defn- update-grounding [opts]
  (when (and (:grounding opts) (:config opts))
    (merge (:grounding opts) (grounding-update-state opts))))

(defn- pre-step-grounding-id [_grounding-cfg ctx]
  (hierarchy-runtime/observation-state-id ctx))

(defn- deferred-grounding-step? [config env-result]
  (and (some? config)
       (not (boolean (:terminal? env-result)))
       (not (boolean (:truncated? env-result)))
       (nil? (get-in env-result [:transition :next-state-id]))
       (nil? (:next-state-fn config))))

(defn- closed-transition-map [pending si nsii]
  (cond-> {:action (:action pending)
           :outcome (:outcome pending)
           :state si :next-state nsii
           :reward (:reward pending)
           :state-id (:state-id pending)
           :next-state-id (:next-state-id pending)}
    (some? (region-id-key pending))
    (assoc region-id-key (region-id-key pending))))

(defn- close-grounding-pending [ctx pending]
  (let [grounding (:grounding ctx)
        grounding-cfg (get-in ctx [:config :grounding])
        state-id (:state-id pending)
        next-id (or (pre-step-grounding-id grounding-cfg ctx) state-id)
        state-id (grounding/canonical-id (:registry grounding) state-id)
        [updated si nsii] (ensure-ground-registry
                           (grounding-model-state grounding ctx) state-id next-id)
        closed (assoc pending :next-state-id next-id
                      :next-state-index (long nsii))
        g (assoc updated
                 :current-id next-id
                 :last-grounded {:state si :next-state nsii
                                 :state-id state-id
                                 :next-state-id next-id
                                 :outcome (:outcome pending)
                                 :need-deltas (:deltas pending)})]
    {:grounding g
     :regions (cond-> (:regions ctx)
                (:action-model g) (assoc :action-model (:action-model g)))
     :beliefs (cond-> (:beliefs ctx)
                (:action-model g) (assoc :action-model (:action-model g)))
     :inference (merged-inference-state
                 (or (:inference ctx) (get-in ctx [:runtime :inference])) g)
     :transition (closed-transition-map closed si nsii)
     :pending closed}))

(defn- ground-observation
  "Bind the observed state before anything reads the models. Making room may
  fold two states together, so every model that indexes states moves with it."
  [ctx config]
  (when-let [g (:grounding ctx)]
    (when-let [id (observed-ground-id config ctx)]
      (when-not (grounding/state-index (:registry g) id)
        (let [[updated] (ensure-ground-registry (grounding-model-state g ctx) id nil)
              model (:action-model updated)]
          {:grounding (assoc g :registry (:registry updated) :current-id id)
           :regions (cond-> (:regions ctx) model (assoc :action-model model))
           :beliefs (cond-> (:beliefs ctx) model (assoc :action-model model))
           :inference (merged-inference-state
                       (or (:inference ctx) (get-in ctx [:runtime :inference]))
                       updated)})))))

(defn- pending-env-result [pending]
  (merge
   {:reward (:reward pending)
    :need-deltas (:deltas pending)
    :events (:events pending)
    :damage (:damage pending)
    :terminal? (:terminal? pending)
    :prev-state-id (:state-id pending)
    :next-state-id (:next-state-id pending)
    :transition {:action (:action pending)
                 :outcome (:outcome pending)
                 :reward (:reward pending)
                 :state-id (:state-id pending)
                 :next-state-id (:next-state-id pending)}}
   (select-keys pending
                [:shock? :shock-residual :drive-residual
                 :critic-residual :td-residual])))

(defn- pending-hierarchy-ctx
  "The context in which the hierarchy is told of the step of `pending`. What
  happened is that of the step, what the agent believes and knows is of now."
  [ctx pending]
  (let [eo (dissoc (:env-observation ctx) :shock? :shock :shock-residual
                   :drive-residual :critic-residual :td-residual)
        regions (or (get-in ctx [:runtime :regions]) (:regions ctx))]
    (-> ctx
        (dissoc :shock? :shock :shock-residual :drive-residual
                :critic-residual :td-residual)
        (assoc :env-result (pending-env-result pending)
               :env-observation (assoc eo :uncertainty (:uncertainty pending))
               :regions regions
               :memory-tick (dec (long (:memory-tick ctx)))
               :sensed (:sensed pending)
               :spacetime-frame (get-in pending [:sensed :frame])
               :reward (:reward pending)
               :action (:action pending)
               :need-deltas (:deltas pending)
               :terminal? (:terminal? pending)
               :drive-features (:drive-features pending)
               :need-values (:need-values pending)
               :next-need-values (:next-need-values pending)
               :prev-state-id (:state-id pending)
               :next-state-id (:next-state-id pending))
        (cond-> (:inference ctx)
          (assoc-in [:inference :last-metrics :tree-free-energy]
                    (:tree-free-energy pending))))))

(defn- grounded-preferences [config ctx]
  (when-let [ground-cfg (:grounding config)]
    (let [needs (:needs config)
          need-values (:need-values ctx)
          schema (:outcome-schema ctx)]
      (when (and needs schema (seq need-values))
        (let [opts (assoc (select-keys ground-cfg
                                      [:event-utilities :event-preferences
                                       :sojourn-cost-weight])
                          :outcome-sizes (get-in ctx [:grounding :outcome-sizes])
                          :beta (double (or (:beta ground-cfg) 1.0)))
              p (grounding/preferences-from-needs
                 schema (vec needs) need-values opts)]
          (grounding/log-preferences p))))))

(defn- tm-burst-fraction [htm]
  (if (and (map? htm) (some? (:active-cells htm)))
    (let [p (:params htm)
          cpc (max 1 (long (:cells-per-column p 1)))
          ^longs active (:active-cells htm)
          ^longs pred (tm/get-predicted-cells htm)
          acols (into #{} (for [i (range (alength active))]
                           (quot (long (aget active i)) cpc)))
          pcols (into #{} (for [i (range (alength pred))]
                           (quot (long (aget pred i)) cpc)))
          burst (count (remove pcols acols))]
      (if (seq acols) (/ (double burst) (double (count acols))) 0.0))
    0.0))

(defn- focus-direct-block-match? [focus-set bid]
  (let [ns-kw (when-let [n (namespace bid)] (keyword n))]
    (or (contains? focus-set bid)
        (and ns-kw (contains? focus-set ns-kw))
        (and (contains? focus-set :hierarchy/goal)
             (= "goal" (namespace bid))))))

(defn- focus-observation-precisions [space focus config]
  (let [fs (set focus)
        direct (set (filter #(focus-direct-block-match? fs (:id %))
                            (vals (:blocks space))))
        unfocused (max 0.0 (min 1.0 (double (or (:unfocused-precision config)
                                                0.25))))]
    (if (and (:focus-gating? config) (seq focus) (seq direct))
      (into {}
            (for [block (vals (:blocks space))]
              [(:id block) (if (contains? direct block) 1.0 unfocused)]))
      {})))

(defn- gate-features [space features focus config]
  (let [raw (cond
              (:focus-gate-fn config)
              ((:focus-gate-fn config) {:features (vec features) :focus (vec focus)
                                        :space space :config config})
              :else features)
        xs (mapv long raw)
        n (long (or (:n space) 0))]
    (when-not (every? #(and (>= (long %) 0) (< (long %) n)) xs)
      (fail! "focus-gated features out of range" {:space-n n}))
    (sm/sorted-sdr xs)))

(defn- resolve-current-ground-state
  "Resolve the current grounded state index before planning from the current
  observation/ctx via grounding :state-fn (with env-observation :state-id and
  prior :current-id fallbacks). Returns {:grounding .. :state-index idx} or
  nil when grounding is disabled."
  [config ctx]
  (when-let [g (:grounding ctx)]
    (let [ext-id (observed-ground-id config ctx)
          [reg idx] (if (some? ext-id)
                      (grounding/ensure-state (:registry g) ext-id)
                      [(:registry g) nil])]
      {:grounding (if (some? ext-id)
                    (assoc g :registry reg :current-id ext-id)
                    g)
       :state-index (when (some? idx) (long idx))})))

(defn- decision-efe-opts
  [{:keys [state belief prefs action-space bonus]}]
  (cond-> {:preferences prefs :action-space action-space
           :intrinsic-bonus bonus}
    (some? belief) (assoc :state-belief belief)
    (nil? belief) (assoc :state state)))

(defn- factored-model? [model]
  (and (map? model) (= :factored (:mode model))))

(defn- default-preferences-for [model]
  (if (factored-model? model)
    (into {}
          (for [m (:modalities model)]
            [(:id m) (vec (repeat (long (:K m 0)) 0.0))]))
    (vec (repeat (long (:outcomes model 1)) 0.0))))

(defn- preference-provider-opts [config ctx]
  (let [direct (:efe-preferences-fn config)
        premap (:modality-preferences-fns config)
        pref-fn (:preferences-fn config)]
    (cond-> {}
      (fn? direct) (assoc :preferences-fn direct)
      (and (nil? direct) (fn? pref-fn))
      (assoc :preferences-fn (fn [pctx] (pref-fn (merge ctx pctx))))
      (map? premap) (assoc :modality-preferences-fns premap))))

(defn- best-motor-action [scores A]
  (reduce (fn [best a]
            (if (> (double (get scores a 0.0))
                   (double (get scores best 0.0)))
              (long a) (long best)))
          0 (range 1 (long A))))

(defn- tm-motor-action-sdrs [action-space A]
  (into {}
        (for [a (range (long A))]
          [(long a)
           (vec (sm/encode-action-sdr
                 action-space
                 (sm/decode-joint-action action-space (long a))))])))

(defn- tm-motor-proposal [config ctx action-space A]
  (when (and (:tm-motor-proposal? config) (map? (:htm ctx)))
    (let [tm-state (:htm ctx)
          apical (hierarchy-runtime/efference-apical-input tm-state ctx)
          scores (tm/score-action-sdrs
                  tm-state (tm-motor-action-sdrs action-space A)
                  {:apical-input apical})
          vals (mapv #(double (get scores (long %) 0.0)) (range (long A)))]
      {:action (best-motor-action scores A)
       :scores scores
       :probs (decision/score-probabilities vals)})))

(defn- tm-combine-config [config combine]
  (let [w (double (or (:tm-motor-weight config) 0.1))
        combine (or combine {})]
    (assoc combine :log-extra-weights
           (assoc (or (:log-extra-weights combine) {}) :tm-motor w))))

(defn- map-habit-certainty
  "Gate habitual weight when `chart` is present so habits act only once
  localization on the map is sure (`max_p >= 0.9`); while uncertain,
  deliberative planning disambiguates or routes around changes while
  `habit-features` stays unchanged."
  [chart combine]
  (if-let [here (seq (:here chart))]
    (let [max-p (double (reduce (fn [^double mx [_ p]] (max mx (double p))) 0.0 here))]
      (if (< max-p 0.9)
        (assoc (or combine {}) :log-habitual-weight 0.0)
        combine))
    combine))

(defn- decision-call-opts
  [{:keys [ctx config model opts phi chart extra-proposals]}]
  (let [combine0 (hierarchy-runtime/decision-combine-config config ctx)
        combine1 (if (contains? (or extra-proposals {}) :tm-motor)
                   (tm-combine-config config combine0)
                   combine0)
        combine (map-habit-certainty chart combine1)]
    (cond-> {:head (get-in ctx [:decision :head])
             :action-model model
             :efe-opts opts
             :t (:step ctx)
             :habitual (:habitual ctx)
             :phi phi
             :combine combine}
      (contains? config :habitual-explore?)
      (assoc :habitual-explore? (boolean (:habitual-explore? config)))
      (seq extra-proposals)
      (assoc :extra-proposals extra-proposals))))

(defn- decision-result [{:keys [res phi ground-res model aux-state]}]
  (cond-> {:head (:head res)
           :selection (:selection res)
           :efe (:efe res)
           :action (:action res)
           :action-vector (:action-vector res)
           :action-sdr (:action-sdr res)
           :habitual-proposal (:habitual res)
           :phi phi}
    (some? model) (assoc :action-model model)
    (some? (:habitual-state res)) (assoc :habitual-state (:habitual-state res))
    (some? (get-in res [:selection :rng-state]))
    (assoc :action-rng-state (long (get-in res [:selection :rng-state])))
    (:grounding ground-res) (assoc :grounding (:grounding ground-res))
    (get-in res [:extra-proposals :tm-motor])
    (assoc :tm-motor-proposal (get-in res [:extra-proposals :tm-motor]))
    (:arbiter aux-state) (assoc :arbiter (:arbiter aux-state))
    (:skill aux-state) (assoc :skill (:skill aux-state))))

(defn- sync-grounding-models [regions beliefs grounding]
  (let [model (or (:action-model grounding)
                  (:action-model regions) (:action-model beliefs))]
    (if (and model grounding)
      (let [synced (grounding/sync-action-model-indices
                    model (:registry grounding))]
        (if (identical? synced model)
          [regions beliefs]
          [(assoc regions :action-model synced)
           (assoc beliefs :action-model synced)]))
      [regions beliefs])))

(defn- uniform-place-transitions?
  "True when every action at `k` in `places` is tried, mapped, leaves `k`, and
  either reaches the exact same `[dest perhaps]` or (when at most one moving
  action is known and no action has `:perhaps`) reaches the same destination
  look across frame models."
  [single-move? places k]
  (let [{:keys [next perhaps untried]} (get places k)
        ks (keys next)]
    (and (> (count ks) 1)
         (empty? untried)
         (let [tos (map #(get next %) ks)]
           (and (every? #(and (not= :unmapped %) (not= k %)) tos)
                (or (= 1 (count (set (map (fn [a] [(get next a) (get perhaps a)]) ks))))
                    (and single-move?
                         (empty? perhaps)
                         (every? vector? tos)
                         (= 1 (count (set (map peek tos)))))))))))

(defn- uniform-map-transitions?
  "True when every action at every place in `here` leads to an indistinguishable
  destination on the map, so the map cannot distinguish actions by where they
  lead and the action model should decide."
  [tracker {:keys [here places]}]
  (let [moves (:moves tracker)
        single-move? (and (map? moves) (<= (count moves) 1))]
    (and (seq here)
         (every? #(uniform-place-transitions? single-move? places (key %)) here))))

(defn- frame-outlook
  "What `chart`, the map of the current frame, says about each action, or nil."
  [ctx chart model opts action-space]
  (when (and chart (not (uniform-map-transitions? (:frame-tracker ctx) chart)))
    (let [index (into {} (for [a (range (long (:actions model)))]
                           [(vec (sm/decode-joint-action action-space (long a))) a]))]
      (frame-plan/outlook (:frame-outcomes ctx) chart model opts (comp index vec)))))

(defn- habit-features
  "What the habit goes by. Where `chart` knows the place of the agent, that is
  the place and what the agent is after, its strongest need and the goals it
  has. Another place may look the same and ask for something else, and so may
  this one when the agent is after something else. Where the place is not known,
  it is all of the joint features `phi`.

  On something new it is nothing. All that is new is called the next until it is
  left, and what was learned on one of them would come back on another. Only the
  first thing of all is sure to keep that name."
  [chart {:keys [drives hierarchy] {:keys [models next]} :frame-tracker} phi]
  (if-let [[thing :as place] (some (fn [[place p]] (when (< 0.5 (double p)) place)) (:here chart))]
    (if (some #{thing} (or (keys models) [next]))
      [[place
        (ffirst (sort-by (fn [[need drive]] [(- (double drive)) (str need)])
                         (filter (comp pos? double val) drives)))
        (:goal-sdrs hierarchy)]]
      [])
    phi))

(defn- habit-went-by
  "The features the habit proposed by in this step. It learns by the same."
  [ctx]
  (vec (or (get-in ctx [:habitual-proposal :phi]) (:phi ctx) [])))

(defn map-chart
  "Returns the current chart for `runtime`'s `:frame-tracker`, or nil if none."
  [runtime]
  (some-> (:frame-tracker runtime) atlas/chart))

(defn map-expected
  "Returns the expected sensation for `action` on `runtime`'s `:frame-tracker`, without mutating state."
  [runtime action]
  (when-let [tracker (:frame-tracker runtime)]
    (models/expected tracker action)))

(defn- standard-decision [action-space descriptor config ctx]
  (let [model0 (or (:action-model (:regions ctx))
                   (get-in ctx [:beliefs :action-model]))]
    (when-not model0
      (fail! "standard decision needs a regions action-model" {}))
    (let [phi ((or (:joint-features config)
                   (fn [ctx] (standard-joint-sdr descriptor config ctx)))
               ctx)
          grounded-prefs (grounded-preferences config ctx)
          prefs (cond
                  grounded-prefs grounded-prefs
                  (:preferences config) (:preferences config)
                  :else (default-preferences-for model0))
          ground-res (resolve-current-ground-state config ctx)
          model (if-let [registry (get-in ground-res [:grounding :registry])]
                  (grounding/sync-action-model-indices model0 registry)
                  model0)
          ground-state (:state-index ground-res)
          state (cond
                  (:decision-state-fn config) ((:decision-state-fn config) ctx)
                  (some? ground-state) (long ground-state)
                  :else (or (:decision-state (:env-observation ctx)) 0))
          A (long (:actions model))
          belief (get-in ctx [:inference-decision :state-belief])
          base-opts (merge (:efe-opts config)
                           (decision-efe-opts
                            {:state state :belief belief :prefs prefs
                             :action-space action-space :bonus []}))
          base-opts (merge base-opts (preference-provider-opts config ctx))
          opts (cond-> (hierarchy-runtime/decision-efe-opts config ctx base-opts)
                 (not (learning? (:config ctx))) (merge efe-math/no-parameter-learning))
          ;; how often the next state will be recognized: as perception has it, or
          ;; always if the state is simply given
          opts (merge {:recognition
                       (if belief
                         (double (get-in ctx [:inference :config :state-id-reliability] 1.0))
                         1.0)}
                      opts)
          chart (some-> (:frame-tracker ctx) atlas/chart)
          opts (if-let [ahead (frame-outlook ctx chart model opts action-space)]
                 (assoc opts :outlook ahead)
                 opts)
          tm-prop (tm-motor-proposal config ctx action-space A)
          extra-proposals (when tm-prop {:tm-motor tm-prop})
          aux-res (when (or (:arbiter ctx) (:skill ctx))
                    (auxiliary/decision-proposals
                     (select-keys ctx [:arbiter :skill])
                     (assoc ctx :phi phi :actions A)))
          call-opts (merge (decision-call-opts
                            {:ctx ctx :config config :model model :opts opts
                             :phi (habit-features chart ctx phi)
                             :chart chart
                             :extra-proposals extra-proposals})
                           (:options aux-res))
          res (decision/decide call-opts)]
      (decision-result {:res res :phi phi :ground-res ground-res
                        :model model :aux-state (:state aux-res)}))))

(defn- learn-habit
  "Value learning needs the state an action led to, which is only seen one step
  later: finish the previous step's update with the current features and keep
  this one waiting. An ending settles at once, because nothing follows it. A
  time limit says nothing about what would have followed, so that update is
  dropped. If the environment tells the features that follow, there is no need
  to wait, but those are joint ones, and tell nothing to a habit that goes by
  the place."
  [habit ctx {:keys [phi] :as current}]
  (let [update-with (fn [h item next-phi done?]
                      (habitual/learn h (:phi item) (:action item) (:reward item)
                                      next-phi done?
                                      (select-keys item [:greedy-action :eta-scale])))
        habit (if-let [waiting (:habitual-pending ctx)]
                (update-with habit waiting phi false)
                habit)
        next-phi (when (= phi (vec (:phi ctx))) (get-in ctx [:env-result :next-phi]))]
    (cond
      (:terminal? ctx)
      {:habitual (update-with habit current [] true) :habitual-pending nil}
      next-phi
      {:habitual (cond-> (update-with habit current (vec next-phi) false)
                   (:truncated? ctx) habitual/without-traces)
       :habitual-pending nil}
      (:truncated? ctx)
      {:habitual (habitual/without-traces habit) :habitual-pending nil}
      :else
      {:habitual habit :habitual-pending current})))

(defn- standard-learn [config ctx]
  (let [hab0 (:habitual ctx)
        action (:action ctx)
        [aux-state learning-reward]
        (auxiliary/compose-credit
         (select-keys ctx [:credit :curiosity :attention])
         {:observation-key (hierarchy-runtime/observation-state-id ctx)
          :env-reward (double (or (:reward ctx) 0.0))
          :drive-reduction (double (or (:drive-reduction (:env-result ctx))
                                       (:drive-reduction ctx) 0.0))
          :drive (double (or (:total-drive ctx) 0.0))
          :uncertainty (double (or (get-in ctx [:env-observation :uncertainty])
                                   (get-in ctx [:unaided :efe :uncertainty]) 0.0))
          :prediction-error (double (or (:prediction-error ctx) 0.0))})
        aux-state (if (or (:arbiter ctx) (:skill ctx))
                    (merge aux-state
                           (auxiliary/observe-outcome
                            (select-keys ctx [:arbiter :skill])
                            {:action action :reward learning-reward
                             :cues (vec (or (:phi ctx) []))
                             :terminal? (boolean (:terminal? ctx))}))
                    aux-state)
        aux-state (if (:attention ctx)
                    (auxiliary/attend
                     aux-state
                     {:reward learning-reward
                      :drives (:drives ctx)
                      :outcome-goals (:need-deltas ctx)
                      :precision (get-in ctx [:inference :last-attention :precision])
                      :surprise (get-in ctx [:inference :last-attention :surprise])})
                    aux-state)]
    (cond-> aux-state
      hab0 (merge (learn-habit hab0 ctx
                               {:phi (habit-went-by ctx)
                                :action action :reward learning-reward
                                :greedy-action
                                (or (get-in ctx [:unaided :efe :chosen])
                                    (get-in ctx [:unaided :selection :chosen]) action)
                                :eta-scale
                                (hierarchy-runtime/learning-gain config ctx)})))))

(defn standard-collaborators
  "Default reusable engine stage collaborators for the standard Holon stack.
  Every stage is invoked on each step; config hooks may override behavior
  without duplicating loop mechanics in adapters."
  [{:keys [action-space descriptor config include?]}]
  (let [learn? (fn [ctx] (learning? (merge config (:config ctx))))
        active? (fn [k] (if (fn? include?) (include? k) true))]
    (cond-> {}
      (active? :spatial-pooler)
      (assoc :spatial-pooler
             (fn [sp-state ctx]
               ((if (:senses sp-state) regions/step! sp/step!) sp-state (:features ctx) (learn? ctx))))
      (active? :temporal-memory)
      (assoc :temporal-memory
             (fn [tm-state ctx]
               (tm/activate-step
                tm-state
                {:active-columns (or (:sequence-columns ctx) (:spatial-columns ctx) (:features ctx))
                 :action-sdr (when-let [pa (:prev-action ctx)]
                               (sm/encode-action-sdr action-space pa))
                 :learn? (learn? ctx)})))
      (active? :scope)
      (assoc :scope
             (fn [rt ctx]
               (let [bits (sm/sorted-sdr (or (when-not (:context-split? config)
                                              (:spatial-columns ctx))
                                            (:features ctx)))
                     y (if-let [f (:scope-observation-fn config)]
                         (f ctx)
                         (let [r (double (or (:last-reward ctx) 0.0))
                               channels (long (get-in rt [:model :config :channels] 1))]
                           (if (= 2 channels)
                             (double-array [(max 0.0 r) (max 0.0 (- r))])
                             (double-array [(Math/abs r)]))))
                     opts (when-let [pa (:prev-action ctx)]
                            (let [a (if-let [f (:scope-action-fn config)]
                                      (f pa ctx)
                                      (first pa))]
                              (when (some? a) {:action (long a)})))]
                 (srt/observe! rt bits y opts))))
      (active? :regions)
      (assoc :regions standard-regions)
      (active? :decision)
      (assoc :decision
             (fn [ctx]
               (standard-decision action-space descriptor config ctx)))
      (active? :learn)
      (assoc :learn (fn [ctx]
                      (if (learn? ctx)
                        (standard-learn config ctx)
                        ;; sampling state still advances; nothing is learned
                        (merge (select-keys ctx [:arbiter :skill])
                               {:habitual (:habitual ctx)}))))
      (active? :efference-copy)
      (assoc :efference-copy
             (fn [tm-state ctx]
               (tm/depolarize-step
                tm-state
                {:action-sdr (when-let [av (:action-vector ctx)]
                               (sm/encode-action-sdr action-space av))
                 ;; the memory learns with this at the next look
                 :apical-input (hierarchy-runtime/efference-apical-input
                                tm-state (working-context/without-recall ctx))
                 :learn? (learn? ctx)}))))))

;; --- telemetry --------------------------------------------------------------

(defn- ranked-attention-blocks [att k]
  (let [ps (:precision att {})
        su (:surprise att {})
        score (fn [b] (+ (double (get ps b 0.0))
                         (double (get su b 0.0))))
        blocks (sort-by (fn [b] [(- (score b)) (str b)])
                        (set (concat (keys ps) (keys su))))]
    (vec (take (long k) blocks))))

(defn derive-telemetry
  "Telemetry derived from the current runtime state snapshot (no parallel
  counters)."
  [state]
  (let [dec (:decision state)
        sel (:selection dec)
        model (or (get-in state [:beliefs :action-model])
                  (:action-model (:regions state)))
        tr (:pending-transition state)]
    (merge
     (cond-> {:source :state-snapshot
     :step (long (:step state 0))
     :action (get-in dec [:action])
     :action-vector (get-in dec [:action-vector])
     :candidates (vec (sort (keys (:scores sel))))
     :selection-method (:method sel)
     :planning-mode (:planning-mode sel)
     :planning-uncertainty (:planning-uncertainty sel)
     :efe-method (get-in dec [:efe :method])
     :fallback? (boolean (get-in dec [:efe :fallback?]))
     :decision-visits (long (get-in dec [:head :visits] 0))
     :observation-step (long (get-in state [:observation :step] 0))
     :pipeline-step (long (get-in state [:pipeline :step] 0))
     :spatial-timestep (long (get-in state [:spatial-pooler :timestep] 0))
     :temporal-step (long (get-in state [:htm :lru-step] 0))
     :scope-observations (long (get-in state [:scope :scope :observations] 0))
     :belief-observations (long (:observations model 0))
     :habitual-step (long (get-in state [:habitual :step] 0))
     :habitual-distill-step (long (get-in state [:habitual :distill-step] 0))
     :attention-focus (ranked-attention-blocks
                       (get-in state [:inference :last-attention]) 4)
     :last-reward (double (or (:last-reward state) 0.0))
     :last-transition (when (map? tr)
                        (select-keys tr [:action :state :next-state :outcome :reward]))
     :agenda-active (get-in state [:agenda :active])
     :agenda-focus (when (:agenda state) (agenda/focus (:agenda state) 4))
     :total-drive (double (or (get-in state [:drive-features :total-drive]) 0.0))
     :terminal? (boolean (:terminal? state))}
      (:retrieval state)
      (assoc :retrieval (:retrieval state))
      (:consolidation state)
      (assoc :consolidation
             (select-keys (:consolidation state)
                          [:quiet-reason :counters :pending :baseline :priors-consolidated?]))
      (get-in state [:stage-info :feature-providers])
      (assoc :feature-providers (get-in state [:stage-info :feature-providers])
             :feature-sources (get-in state [:stage-info :feature-sources])))
     (hierarchy-runtime/telemetry-extras state))))

(defn- attach-decision-telemetry [tel state]
  (let [sel (get-in state [:decision :selection])
        tm (get-in state [:decision :tm-motor-proposal])]
    (cond-> tel
      (:policy-complexity sel)
      (assoc :policy-complexity (double (:policy-complexity sel)))
      (some? tm)
      (assoc :tm-motor-proposal (select-keys tm [:action :scores :probs])))))

(defn telemetry
  "Derive telemetry fresh from the current runtime state snapshot; applies an
  optional :telemetry collaborator override (fn [state base] -> map)."
  [runtime]
  (let [collab (::collaborators runtime {})
        base (hierarchy-runtime/attach-telemetry
              (attach-decision-telemetry (derive-telemetry runtime) runtime)
              runtime)]
    (if-let [f (:telemetry collab)]
      (f runtime base)
      base)))

;; --- runtime construction / step -------------------------------------------

(defn- clone-state [x] (arrays/clone-value x))

(defn- attach-internals [runtime cfg collab]
  (assoc runtime ::config cfg ::collaborators collab))

(defn- with-memory-clock
  "Steps are counted from zero in every run, but the episodes of earlier runs
  must stay in the past. :memory-offset is what to add to a step for that.
  It also tells the runs that share a store apart: a state is named when it is
  first met, so the same name means something else in another run."
  [runtime]
  (if-let [episodic-store (get-in runtime [::config :config :episodic-store])]
    (let [latest (:end-tick (first (store/query-episodes episodic-store {:limit 1})))
          needed (if latest (- (inc (long latest)) (long (:step runtime 0))) 0)
          offset (max needed (long (:memory-offset runtime 0)))]
      (assoc runtime :memory-offset offset :named-by (:named-by runtime offset)))
    runtime))

(defn make-runtime
  "Build an initialized whole-loop runtime over the schema-v1 state.

  opts:
  :adapters sensory pipeline adapter entries (or :pipeline an open pipeline)
  :env {:initial env :observe (fn [env] {:inputs :needs :drives :attention
         :channels :decision-state :entity-id}) :step (fn [env action-ctx]
         {:env :reward :terminal? :outcome :transition :signals
          :drive-reduction :needs :drives :next-phi
          :truncated? true when a time limit, not the world, ended the episode
          :final-observation what :observe would have returned for the last
          frame of an ended episode, so the HTM can learn how it ends, and
          the scope what that brought. Without it there is no look that the
          last reward led to, so the scope isn't told of that one})}
  :action-space shared descriptor from holon.sensorimotor/action-space
  :feature-space features/make-space space for sensory observations
  :descriptor shared feature-space descriptor (HTM/region-modality/drive blocks)
  :initial map of initial stage states (:htm :spatial-pooler :scope
     :regions :habitual; optional are :beliefs, :decision, :spatial-layout,
     :observation, which is assigned automatically from adapters+env when
     absent, and :frame-tracker, see :reference-frames-fn)
  :config engine collaborator config (:preferences :efe-opts :combine
     :regions-event-fn :scope-observation-fn :joint-features etc), plus
     default-off unified integration blocks :needs (need specs for
     goals/drive-features and outcome schema), :agenda (agenda opts/state),
     :credit, :curiosity, :attention and :arbiter (their opts),
     :grounding ({:state-fn :next-state-fn
     :beta :threshold :events :max-active :outcome-schema :registry}),
     :context-split? (states are what is sensed, split by sequence context
     only where the context changes what follows; the scope then takes the
     feature space's width, not the column count),
     :reference-frames-fn (ctx -> all frames we are in, from the smallest to
     the largest, or nil if unknown; what was learned in a frame is
     consolidated when it is left, while the frames around it stay as they
     are; by default the frame is the thing that the :frame-tracker of
     :initial recognizes, which starts as holon.columns.models/nothing and
     learns from actions and sensed features alone which things there are;
     without a tracker there are no frames),
     and :skill ({:width :actions :outcomes ...}; :outcome-weights,
     :skill-cues-fn, :skill-signal-fn, :epsilon). :needs, :agenda and
     :grounding may also be passed top-level. Debug flag :validate? (default
     false; alias :validate-state?) enables full sm/validate-state on
     step/snapshot/restore for development and tests; production keeps the
     low-overhead path and reuses canonical pipeline observations/features.
  :collaborators optional stage collaborator overrides merged over
     standard-collaborators."
  [opts]
  (when-not (map? opts)
    (fail! "make-runtime expects an options map" {:opts opts}))
  (let [aspace (:action-space opts)
        initial (or (:initial opts) {})
        layout (fit-htm-layout
                (hierarchy-runtime/effective-layout
                 opts (:descriptor opts) (:feature-space opts))
                (:htm initial))
        space (:space layout)
        descriptor (:descriptor layout)
        env-spec (:env opts)
        env0 (clone-state (env-initial env-spec))
        dist-defaults {:habitual-distill-rate 0.15
                       :habitual-distill-min-confidence 0.75
                       :habitual-distill-min-margin 0.1
                       :habitual-distill-max-uncertainty 0.25
                       :habitual-distill-max-delta 0.1}
        cfg (hierarchy-runtime/augment-config
             (merge {:validate? false}
                    dist-defaults
                    (or (:config opts) {})
                    (select-keys opts [:needs :grounding :agenda
                                       :preferences :preferences-fn
                                       :efe-preferences-fn
                                       :modality-preferences-fns
                                       :efe-opts :combine
                                       :regions-event-fn :regions-entity-fn
                                       :scope-observation-fn :joint-features :needs-config
                                       :hierarchy :validate? :validate-state?
                                       :feature-providers :habitual-explore?
                                       :hierarchical-inference
                                       :tm-motor-proposal? :tm-motor-weight
                                       :inference-gain?
                                       :anti-dwell-weight :anti-dwell-scale
                                       :anti-dwell-drive :settle-weight
                                       :habitual-distill-rate
                                       :habitual-distill-min-confidence
                                       :habitual-distill-min-margin
                                       :habitual-distill-max-uncertainty
                                       :habitual-distill-max-delta])))
        cfg (cond-> cfg
              (and (contains? cfg :learn?)
                   (not (contains? (:hierarchical-inference cfg) :learn?)))
              (assoc-in [:hierarchical-inference :learn?] (boolean (:learn? cfg))))
        fps ((requiring-resolve 'holon.features.providers/validate-providers)
             (:feature-providers cfg))
        cfg (cond-> cfg fps (assoc :feature-providers fps))
        pipeline (make-pipeline-from opts)
        [obs0 obs-spec]
        (if-let [obs (:observation initial)]
          (do
            (sm/validate-observation obs)
            [(clone-state obs) ((:observe env-spec) env0)])
          (let [spec ((:observe env-spec) env0)
                _ (when-not (and (map? spec) (contains? spec :inputs))
                    (fail! "env :observe must return a map with :inputs" {:spec spec}))
                ;; a preview: the first step takes this frame in
                [_ raw] (sensory/pipeline-observe pipeline (:inputs spec))
                obs (encode-observation raw aspace nil (:needs spec) (:drives spec)
                                       (:attention spec))]
            [obs spec]))
        _ (when-not (map? aspace)
            (fail! "runtime needs :action-space descriptor" {:action-space aspace}))
        _ (when-not (and (map? space) (integer? (:n space)))
            (fail! "runtime needs :feature-space" {:feature-space space}))
        _ (when-not (and (map? descriptor) (:blocks descriptor))
            (fail! "runtime needs :descriptor" {:descriptor descriptor}))
        collab0 (standard-collaborators
                 {:action-space aspace :descriptor descriptor
                  :config cfg :include? (:include-collaborators opts)})
        collab (merge (hierarchy-runtime/collab collab0 opts cfg)
                      (or (:collaborators opts) {}))
        regions-src (or (:regions initial)
                        (fail! "runtime :initial needs :regions" {}))
        regions0 (-> (grounding/reattach-action-model-caches
                      {:regions regions-src}
                      {:regions (clone-state regions-src)})
                     :regions)
        beliefs-src (or (:beliefs initial)
                        (if-let [am (:action-model regions-src)]
                          {:action-model am}
                          {}))
        beliefs0 (-> (grounding/reattach-action-model-caches
                      {:beliefs beliefs-src}
                      {:beliefs (clone-state beliefs-src)})
                     :beliefs)
        decision0 (clone-state (or (:decision initial)
                                   {:head (region-decision/make-head)
                                    :selection nil :efe nil :action nil}))
        ecfg cfg
        needs-spec (or (:needs cfg) (:needs-config cfg))
        agenda-cfg (or (:agenda opts) (:agenda ecfg))
        grounding-cfg (or (:grounding opts) (:grounding ecfg))
        agenda0 (when (some? agenda-cfg)
                  (if (and (map? agenda-cfg) (:schema-version agenda-cfg))
                    (clone-state agenda-cfg)
                    (agenda/make-agenda agenda-cfg)))
        grounding0 (when (some? grounding-cfg)
                     (let [needs-vec (vec (or needs-spec []))
                           events-vec (vec (or (:events grounding-cfg) []))
                           factored? (if (contains? grounding-cfg :factored?)
                                       (boolean (:factored? grounding-cfg))
                                       (boolean (and (nil? (:outcome-schema grounding-cfg))
                                                     (or (seq needs-vec)
                                                         (seq events-vec)))))]
                       {:registry (clone-state
                                   (or (:registry grounding-cfg)
                                       (grounding/make-state-registry
                                        (select-keys grounding-cfg [:max-active]))))
                        :outcome-schema
                        (or (:outcome-schema grounding-cfg)
                            (grounding/make-outcome-schema
                             needs-vec events-vec
                             (cond-> {:threshold (:threshold grounding-cfg)
                                      :factored? factored?}
                               (contains? grounding-cfg :modality-weights)
                               (assoc :modality-weights
                                      (:modality-weights grounding-cfg))
                               (contains? grounding-cfg :reward)
                               (assoc :reward (:reward grounding-cfg)))))
                        :current-id nil}))
        hierarchy0 (hierarchy-runtime/make-coordinator
                    {:opts opts :ecfg ecfg :grounding grounding0
                     :regions regions0 :beliefs beliefs0 :aspace aspace
                     :needs needs-spec})
        inference0 (hierarchy-runtime/make-inference-state
                    {:config cfg :space space :grounding grounding0
                     :regions regions0 :beliefs beliefs0
                     :hierarchy hierarchy0 :descriptor descriptor})
        state0 {:schema-version sm/state-schema-version
                :step (long (or (:step initial) 0))
                :observation obs0
                :htm (clone-state (or (:htm initial)
                                      (fail! "runtime :initial needs :htm" {})))
                :regions regions0
                :beliefs beliefs0
                :decision decision0
                :habitual (hierarchy-runtime/widen-habitual
                           (clone-state (or (:habitual initial)
                                            (fail! "runtime :initial needs :habitual" {})))
                           descriptor)
                :telemetry {}
                :pipeline pipeline
                :spatial-pooler (clone-state (or (:spatial-pooler initial)
                                                 (fail! "runtime :initial needs :spatial-pooler" {})))
                :scope (clone-state (or (:scope initial)
                                        (fail! "runtime :initial needs :scope" {})))
                :env env0
                :needs (or (:needs obs-spec) {})
                :drives (or (:drives obs-spec) {})
                :prev-action nil
                :last-reward (double (or (:last-reward initial) 0.0))
                :last-outcome nil
                :pending-transition nil
                :terminal? false
                :need-values (or (:need-values obs-spec) {})
                :prev-need-values (or (:need-values obs-spec) {})
                :drive-features nil
                :agenda nil
                :grounding nil
                :stage-info {}}
        state0 (cond-> state0
                 needs-spec (assoc :needs-config needs-spec)
                 agenda0 (assoc :agenda agenda0)
                 grounding0 (assoc :grounding grounding0)
                 hierarchy0 (assoc :hierarchy hierarchy0)
                 inference0 (assoc :inference inference0)
                 (or (:spatial-layout initial) (:spatial-layout opts))
                 (assoc :spatial-layout
                        (or (:spatial-layout initial) (:spatial-layout opts)))
                 (:frame-tracker initial)
                 (assoc :frame-tracker (clone-state (:frame-tracker initial)))
                 (:frame-outcomes initial)
                 (assoc :frame-outcomes (:frame-outcomes initial))
                 (get-in ecfg [:consolidation :enabled?])
                 (assoc :consolidation
                        (consolidation/make-state (:consolidation ecfg)))
                 (or (contains? ecfg :credit) (contains? ecfg :curiosity)
                     (contains? ecfg :arbiter) (contains? ecfg :skill)
                     (contains? ecfg :attention))
                 (merge (auxiliary/initial-state ecfg)))
        s0 (assoc state0 :telemetry (derive-telemetry state0))
        rt (attach-internals s0 (assoc opts :config cfg
                                       :descriptor descriptor
                                       :feature-space space) collab)]
    (sm/validate-state (dissoc rt ::config ::collaborators))
    (with-memory-clock (assoc rt :telemetry (telemetry rt)))))

(defn- clone-runtime-state [runtime snapshot?]
  (let [state (dissoc runtime ::config ::collaborators)
        copied (cond
                 (not (validate-state? runtime)) (arrays/clone-value state)
                 snapshot? (sm/snapshot-state state)
                 :else (sm/restore-state state))
        copied (grounding/reattach-action-model-caches state copied)
        config (if snapshot?
                 (-> (::config runtime)
                     (dissoc :episodic-store)
                     (update :config dissoc :episodic-store))
                 (::config runtime))]
    (assoc copied
           ::config config
           ::collaborators (::collaborators runtime))))

(defn snapshot
  "Whole-loop deterministic snapshot: deep-copies adapters/env/HTM/SP/scope/
  region/belief/decision/habitual/arbiter/attention/credit state and RNGs;
  immutable config/callback specs are shared."
  [runtime]
  (clone-runtime-state runtime true))

(defn restore
  "Restore an independent runtime from snapshot output."
  [snapshot]
  (when-not (map? snapshot)
    (fail! "restore expects a snapshot map" {:snapshot snapshot}))
  (clone-runtime-state snapshot false))

(defn freeze
  "The same agent with learning switched off, for measuring what it has
  already learned. Its inference takes over the levels that the hierarchy has
  now, as it would in the next step."
  [runtime]
  (cond-> (update-in runtime [::config :config]
                     #(-> %
                          (assoc :learn? false)
                          (assoc-in [:hierarchical-inference :learn?] false)))
    (get-in runtime [:inference :config])
    (-> (update :inference hmodel/sync-state runtime)
        (assoc-in [:inference :config :learn?] false))))

(defn attach-episodic-store
  "Attach a host-owned episodic store to a restored runtime. Snapshot config
  intentionally excludes store handles; callers explicitly provide them here.
  Episodes that were written under another outcome schema are refused when they
  are recalled."
  [runtime episodic-store]
  (-> runtime
      (assoc-in [::config :config :episodic-store] episodic-store)
      (with-memory-clock)))

(defn reset
  "Deterministic whole-episode reset by rebuilding from the preserved initial
  configuration (fresh adapters, env, HTM/SP/scope/region/belief/decision/
  habitual/arbiter/attention/credit state and RNGs)."
  [runtime]
  (make-runtime (::config runtime)))

(defn- require-collab [collab k]
  (let [f (get collab k)]
    (when-not (fn? f)
      (fail! "runtime collaborator missing or not a function" {:collaborator k}))
    f))

(defn- result-state [x]
  (cond
    (map? x) x
    (and (sequential? x) (= 2 (count x))) (first x)
    :else (fail! "collaborator returned invalid state result" {:result x})))

(defn- stage-result [x]
  (if (and (sequential? x) (= 2 (count x)))
    x
    [x nil]))

(defn episode-end?
  "True when the last step ended an episode, whether the world or a time limit
  ended it."
  [runtime]
  (boolean (or (:terminal? runtime) (:truncated? runtime))))

(defn- inference-attention-focus
  "What was attended to last. An episode starts with nothing in focus."
  [runtime]
  (if (episode-end? runtime)
    []
    (vec (distinct
          (concat (:prev-focus (:attention runtime))
                  (ranked-attention-blocks
                   (get-in runtime [:inference :last-attention]) 4))))))

(defn- ended-option
  "The event of an option that ended with the last step the hierarchy knows of,
  or `before` steps earlier."
  ([ctx] (ended-option ctx 0))
  ([ctx before]
   (let [hierarchy (:hierarchy ctx)
         tick (- (long (get-in hierarchy [:clock :tick] 0)) (long before))]
     (last (filter #(and (= tick (:tick %))
                         (#{:option-terminated :option-interrupted} (:kind %)))
                   (:events hierarchy))))))

(defn- realized-trajectory [ctx step-no]
  (let [action (:action ctx)
        {:keys [selection efe]} (:unaided ctx)
        candidate (get-in efe [:candidate-scores action])
        grounded (or (:realized-transition ctx)
                     ;; nobody saw where this step led
                     (dissoc (get-in ctx [:grounding :last-grounded])
                             :next-state :next-state-id))
        ;; what ended when the last step was closed is told of that one
        last-event (when-not (:open-step? ctx) (ended-option ctx))
        option-id (get-in ctx [:hierarchy :active :option])
        option-level (get-in ctx [:hierarchy :active :top-level] 0)
        option-kind (or (:option-kind last-event)
                        (get-in ctx [:hierarchy :levels option-level :options
                                     option-id :kind])
                        (when (vector? option-id) (second option-id))
                        :stay)
        outcome (or (:outcome ctx) (:outcome grounded))
        reward (double (or (:reward ctx) 0.0))]
    {:provenance :realized :tick step-no
     :active-columns (vec (or (:sequence-columns ctx) (:spatial-columns ctx)
                              (:features ctx) []))
     :action action :action-sdr (vec (or (:action-sdr ctx) []))
     :outcome outcome
     :state-index (:state grounded) :next-state-index (:next-state grounded)
     :state-id (:state-id grounded) :next-state-id (:next-state-id grounded)
     :wing (or (:wing ctx) (get-in ctx [:spacetime-frame :cell-p1]))
     :reference-frame (first (:reference-frames ctx))
     :regime-epoch (long (or (get-in ctx [:spacetime-frame :regime-epoch])
                             (get-in ctx [:hierarchy :shock :shock-count]) 0))
     :kind option-kind
     ;; one that was cut short would have taken longer
     :duration (if (or (:open-step? ctx) (= :option-interrupted (:kind last-event)))
                 nil
                 (or (:duration last-event) (get-in ctx [:env-result :duration])))
     :expected-utility (double (get-in candidate [:terms :expected-utility] 0.0))
     :realized-utility reward :reward reward
     :phi (habit-went-by ctx)
     ;; a choice that was not followed did not lead to what came of it
     :target-probs (or (when (= action (:chosen selection action)) (:scores selection)) {})
     :margin (double (or (:margin efe) (:margin selection) 0.0))
     :uncertainty (double (or (:planning-uncertainty selection)
                              (:uncertainty selection)
                              (:uncertainty efe) 0.0))
     :macro-apical-bits (vec (or (hierarchy-runtime/efference-apical-input
                                  (:htm ctx) (working-context/without-recall ctx))
                                 []))
     :surprise (double (or (:prediction-error ctx) 0.0))
     :drive-reduction (double (or (:drive-reduction (:env-result ctx)) 0.0))
     :damage (double (or (:damage (:env-result ctx)) 0.0))
     :failure? (boolean (:failure? (:env-result ctx)))
     :shock? (some? (:shock-step ctx))}))

(defn- enqueue-realized-step [state item]
  (let [previous (last (:pending state))
        max-steps (long (get-in state [:config :max-replay-steps] 64))
        ;; steps in different frames belong to different contexts, also if the
        ;; agent comes back, and a long way is kept in pieces rather than
        ;; losing its beginning
        previous (when (and (= (:reference-frame previous) (:reference-frame item))
                            (= (inc (long (:tick previous -1))) (long (:tick item 0)))
                            (< (count (:steps previous)) max-steps))
                   previous)
        item (if previous
               (let [steps (concat (or (:steps previous)
                                       [(dissoc previous :steps)])
                                   [(dissoc item :steps)])]
                 (-> (merge previous item)
                     (assoc :trajectory-id (:trajectory-id previous)
                            :steps (vec steps))))
               item)]
    (consolidation/enqueue-realized! state item)))

(defn- close-last-step
  "The step of `tick`, if it is the last one waiting to be saved, with what is
  known since: where it led, and `ended`, the event of an option that ended with
  it, if one did."
  [state tick closed ended]
  (let [pending (:pending state)
        waiting (peek pending)]
    (if-not (= tick (:tick waiting))
      state
      (let [known (cond-> (select-keys closed [:next-state-id :next-state-index :duration])
                    ended (assoc :kind (or (:option-kind ended) (:kind waiting))
                                 :duration (when (= :option-terminated (:kind ended))
                                             (:duration ended))))
            waiting (cond-> (merge waiting known)
                      (:steps waiting)
                      (update :steps #(conj (pop %) (merge (peek %) known))))]
        (cond-> (assoc state :pending (conj (pop pending) waiting))
          (<= 1.0 (double (or (:duration waiting) 0.0)))
          (consolidation/update-wing-statistics!
           [(or (:wing waiting) :global) (:kind waiting)] (:duration waiting)))))))

(defn- left?
  "Whether `trajectory` is from a frame that is not one of `frames`, those the
  agent is in now."
  [frames {:keys [reference-frame]}]
  (and (some? reference-frame) (not-any? #{reference-frame} frames)))

(defn- frame-changed?
  "Whether the agent left a frame with steps waiting to be saved. Going into
  another one inside of it is not leaving it."
  [state ctx]
  ;; while the agent searches, it does not know which frames it is in
  (let [frames (:reference-frames ctx)]
    (boolean (and (seq frames) (some #(left? frames %) (:pending state))))))

(defn- with-current-slots
  "Steps waiting to be saved, or saved before, with the states that hold their
  evidence now. Slots of folded states are given to others."
  [state registry]
  (let [step (fn [m [id-key slot-key]]
               (if (some? (get m id-key))
                 (let [id (grounding/canonical-id registry (get m id-key))]
                   (assoc m id-key id slot-key (grounding/state-index registry id)))
                 m))
        both (fn [m] (reduce step m [[:state-id :state-index]
                                     [:next-state-id :next-state-index]]))
        trajectory (fn [t] (cond-> (both t)
                             (:steps t) (update :steps #(mapv both %))))]
    (if (and state (seq (:redirects registry)))
      (reduce (fn [s k] (cond-> s (seq (get s k)) (update k #(mapv trajectory %))))
              (consolidation/rename-states state (partial grounding/canonical-id registry))
              [:pending :baseline])
      state)))

(defn- resume-frame
  "Take up the step that was set aside, the first in the new frame or the first
  after what was saved."
  [state]
  (if-let [item (:first-of-frame state)]
    (enqueue-realized-step (dissoc state :first-of-frame) item)
    state))

(defn- consolidate-left
  "Save the frames that were left. What waits in the frames that the agent is
  still in goes on waiting. If it left none, all is saved."
  [{:keys [state] :as components}]
  (let [frames (:frames-now state)
        stays? #(and (some? (:reference-frame %)) (not (left? frames %)))
        waiting (filterv stays? (:pending state))]
    (-> (consolidation/consolidate!
         (assoc components :shock? false :state (update state :pending #(vec (remove stays? %)))))
        (update :state #(-> (assoc % :pending waiting) (dissoc :frames-now) resume-frame)))))

(defn- consolidate
  "Save what came before a step that was set aside before anything else, also
  when that step comes as a surprise. The surprise is about what is new and is
  handled after that."
  [{:keys [state shock?] :as components}]
  (if (and (:quiet-reason state) (:first-of-frame state))
    (let [saved (consolidate-left components)]
      (if shock?
        (assoc-in (consolidation/consolidate! (assoc saved :shock? true))
                  [:state :quiet-reason] (:quiet-reason state))
        saved))
    (consolidation/consolidate! components)))

(defn- update-consolidation
  "The steps that wait to be saved, with the present one, and the reason to save
  them now, if there is one. A step in a new frame is set aside, and so is one
  that is still open, as only the next one shows where it led."
  [state ctx terminal? step-no]
  (if-not state
    nil
    (let [state (if (contains? consolidation/context-boundaries (:quiet-reason state))
                  (assoc state :quiet-reason nil)
                  state)
          open? (:open-step? ctx)
          changed? (and (not terminal?) (frame-changed? state ctx))
          item (realized-trajectory ctx step-no)
          continued (enqueue-realized-step state item)
          kind (cond terminal? :terminal (ended-option ctx) :option-terminated)
          ;; while a step is open this is asked for the one before it, and a
          ;; surprise is no quiet moment
          quiet (when-not (and open? (not changed?) (:shock? (peek (:pending state))))
                  (consolidation/quiet-boundary?
                   (if open? state continued)
                   {:terminal? terminal? :frame-changed? changed?
                    :kind kind :tick (if open? (dec step-no) step-no)}))
          state (cond
                  changed? (assoc state :first-of-frame item
                                  :frames-now (vec (:reference-frames ctx)))
                  (and open? quiet) (assoc state :first-of-frame item)
                  :else continued)
          precisions (get-in ctx [:inference :learner :model :precisions])
          state (if (and quiet (seq precisions)
                         (get-in ctx [:inference :learner :metrics :converged?])
                         (not (:shock? (last (:pending state)))))
                  (reduce consolidation/record-pi0-sample! state precisions)
                  state)]
      (assoc state :quiet-reason quiet))))

(defn- transition-hot-count [model state action]
  (if (and model (integer? state) (integer? action))
    (working-context/transitions-counted model state action)
    0.0))

(defn- write-primitive-events!
  "Keep the steps just completed as episodes, if they are worth it: what was
  sensed where, what the agent did, and what came of it. `events` are
  {:tick :transition :sensed :result}: when it was, the transition with the names
  of its states, what was known when the agent acted, and what came of it."
  [ecfg ctx events]
  (when-let [episodic-store (and (learning? ecfg) (:episodic-store ecfg))]
    (let [registry (get-in ctx [:grounding :registry])
          live #(when (some? %) (if registry (grounding/canonical-id registry %) %))
          model (get-in ctx [:beliefs :action-model])]
      (doseq [{:keys [tick transition sensed result]} events
              :let [{:keys [state action state-id next-state-id outcome]} transition
                    from (live state-id) to (live next-state-id)]
              :when (some? from)]
        (episodic/append-event!
         episodic-store
         (merge
          sensed
          (select-keys result [:reward :damage :failure? :need-deltas :shock? :surprise])
          {:level 0 :tick tick :state-id from :action action :action-or-option action
           :outcome outcome
           ;; not yet counted: the models learn from this step afterwards
           :first-attempt? (zero? (double (transition-hot-count model state action)))
           :payload (if (some? to) {:to-micro to} {})})
         {:named-by (long (:named-by ctx 0))})))))

(defn- regime-epoch
  "How many shocks there were when the agent looked. The coordinator counts them, but one
  that came with a step still open, or with this look, it will only be told of."
  [ctx]
  (let [look (:env-observation ctx)]
    (if-let [counted (get-in ctx [:hierarchy :shock :shock-count])]
      (cond-> (long counted)
        (get-in ctx [:runtime :grounding-pending :shock?]) inc
        (or (true? (:shock? look)) (true? (:shock look))) inc)
      0)))

(defn- as-of-shock
  "The `frame` of the step of `ctx`, once it is known what came of it. A shock starts a
  new regime, and what brought it is the first that is known of that."
  [frame ctx {:keys [shock?]}]
  (cond-> frame
    (and frame shock? (:hierarchy ctx)
         (= (:regime-epoch frame) (regime-epoch (update ctx :env-observation dissoc :shock? :shock))))
    (update :regime-epoch inc)))

(defn- with-spacetime-frames [ctx step-no]
  (let [layout (:spatial-layout ctx)
        regime (regime-epoch ctx)
        level (get-in ctx [:hierarchy :levels 0] {:level 0})
        frame (spacetime/level-frame
               {:level level :layout layout
                :state-id (hierarchy-runtime/observation-state-id ctx)
                :regime-epoch regime :tick step-no})
        levels (get-in ctx [:hierarchy :levels])
        indexed-levels (if (map? levels) levels (map-indexed vector levels))
        goal-frames (vec
                     (keep (fn [[idx level]]
                             (when-let [option (get-in level [:current :option])]
                               (spacetime/level-frame
                                {:level (assoc level :level idx) :layout layout
                                 :state-id (get-in level [:current :basin])
                                 :regime-epoch regime :tick step-no})))
                           indexed-levels))]
    (assoc ctx :spacetime-frame frame :goal-frames goal-frames)))

(def ^:private max-folded-names
  "How many former names of a state to look for in the episodes."
  8)

(defn- retrieval-request [ctx step-no]
  {:tick step-no :frame (:spacetime-frame ctx)
   :goal-frames (:goal-frames ctx [])
   :state-id (hierarchy-runtime/observation-state-id ctx)
   :folded-ids (when-let [registry (get-in ctx [:grounding :registry])]
                 (vec (take max-folded-names
                            (grounding/folded-ids
                             registry (hierarchy-runtime/observation-state-id ctx)))))
   :active-basin (:scope-fine-id ctx)
   :active-option (get-in ctx [:hierarchy :active :option])
   ;; episodes keep no more of a look than this
   :cue-bits (get-in ctx [:observation-packet :emission-bits])
   :features (:features ctx)
   :named-by (long (:named-by ctx 0))
   :hot-evidence (long (get-in ctx [:beliefs :action-model :observations] 0))
   :surprise (double (or (:prediction-error ctx) 0.0))
   :regime-epoch (regime-epoch ctx)})

(defn- p99 [xs]
  (let [xs (vec (sort xs))]
    (if (seq xs)
      (double (nth xs (max 0 (dec (long (Math/ceil (* 0.99 (count xs))))))))
      0.0)))

(defn- canonical-entries
  "Recalled entries renamed to the states that now hold their evidence."
  [registry entries]
  (if-not registry
    entries
    (let [rename #(when (some? %) (grounding/canonical-id registry %))
          rename-in (fn [m k] (if (contains? m k) (update m k rename) m))]
      (mapv (fn [entry]
              (cond-> (rename-in entry :state-id)
                (map? (:payload entry))
                (update :payload #(-> % (rename-in :to-micro)
                                      (rename-in :next-state-id)))))
            entries))))

(defn- told-entries
  "Recalled entries as they are to be understood here and now."
  [ctx entries]
  (canonical-entries (get-in ctx [:grounding :registry]) entries))

(defn- attach-working-context [runtime ecfg ctx step-no]
  (if-let [episodic-store (:episodic-store ecfg)]
    (let [started (System/nanoTime)
          previous (:working-context runtime)
          result (episodic-retrieval/retrieve-context
                  episodic-store previous (retrieval-request ctx step-no))
          elapsed (/ (double (- (System/nanoTime) started)) 1.0e6)
          context (working-context/rebuild-overlay
                   (told-entries ctx (:entries result))
                   {:blend-log-weights (:blend-log-weights previous [0.0 0.0])})
          state (merge (when (learning? ecfg) (select-keys previous [:rerun?]))
                       (:state result)
                       (select-keys context [:overlays :recall-bits :blend-log-weights]))
          state (assoc state :weight-scale
                       (working-context/blend-context-scale (:blend-log-weights state)))
          hits (long (:cache-hits previous 0))
          hits (if (zero? (long (get-in result [:counters :queries] 0)))
                 (inc hits) hits)
          latencies (vec (take-last 64 (conj (vec (:latencies-ms previous [])) elapsed)))
          state (assoc state :cache-hits hits :latencies-ms latencies)
          weights (vec (:blend-log-weights state [0.0 0.0]))
          telemetry (assoc (:counters result)
                           :cache-hits hits :latencies-ms latencies
                           :latency-p99-ms (p99 latencies)
                           :blend-weight (second (fe/belief weights)))
          model (or (get-in ctx [:beliefs :action-model])
                    (get-in ctx [:regions :action-model]))
          registry (get-in ctx [:grounding :registry])
          state-ids (when model
                      (mapv (fn [i] (grounding/slot-name registry i))
                            (range (long (:states model)))))
          view (when model
                 (working-context/contextual-action-model
                  model state-ids {:overlays (:overlays state)
                                   :weight-scale (:weight-scale state)}))
          ctx (cond-> (assoc ctx :working-context state)
                view (assoc-in [:beliefs :action-model] view)
                view (assoc-in [:regions :action-model] view))]
      [ctx state telemetry])
    [ctx (:working-context runtime) (:retrieval runtime)]))

(defn- cell-counts?
  "Tells the cells of senses that matter from others. Nil means all matter."
  [pooler tm relevant]
  (if (and relevant (:senses pooler))
    (let [per-column (long (tm/get-cells-per-column tm))]
      #(contains? relevant (regions/column-sense pooler (quot (long %) per-column))))
    (constantly true)))

(defn- resolve-context
  "The state for what is sensed, given the sequence context. Also counts the
  previous step, whose result is only known now."
  [ecfg ctx tm sensed-id]
  (when (:context-split? ecfg)
    (let [runtime (:runtime ctx)
          learn? (learning? (:config ctx))
          ;; an episode's first input has no context yet
          cells (when (:prev-action runtime)
                  (vec (if learn? (tm/get-winner-cells tm) (tm/context-cells tm))))
          split (or (:context-split runtime) (context-split/make-state))
          ;; what it looks like to the senses that matter
          [senses look sensed-id]
          (if (false? (:relevance? ecfg))
            [nil nil sensed-id]
            (relevance/perceive (or (:relevance runtime) (relevance/make-state))
                                (relevance/parts (get-in runtime [::config :feature-space]) (:features ctx))
                                sensed-id))
          cells (filterv (cell-counts? (:spatial-pooler ctx) tm (:relevant senses)) cells)
          state-id (context-split/resolve split sensed-id cells)
          pending (when learn? (:context-pending runtime))]
      {:sensed sensed-id :cells cells :state-id state-id :learn? learn?
       :senses senses :look look
       :split (cond-> split
                pending (context-split/observe
                         (assoc pending :result [(:outcome pending) state-id])))})))

(defn- relevant-columns
  "The active columns of the senses that matter, as far as that is known."
  [runtime pooler columns]
  (let [relevant (get-in runtime [:relevance :relevant])]
    (if (and relevant (:senses pooler))
      (filterv #(contains? relevant (regions/column-sense pooler %)) columns)
      columns)))

(defn- relevant-features
  "[those of the senses that matter, the others]"
  [runtime features]
  (if-let [relevant (get-in runtime [:relevance :relevant])]
    (let [parts (relevance/parts (get-in runtime [::config :feature-space]) features)
          kept (into #{} (mapcat val) (select-keys parts relevant))]
      [(filterv kept features) (into [] (remove kept) features)])
    [features []]))

(defn- fill-in-sensation
  "Lets what the sequence memory predicted stand in for a bad look."
  [ecfg runtime all-features columns]
  (when (:context-split? ecfg)
    (let [tm (:htm runtime)
          per-column (long (tm/get-cells-per-column tm))
          [features others] (relevant-features runtime all-features)
          [state seen] (fill-in/perceive
                        (or (:fill-in runtime) (fill-in/make-state))
                        {:features features :columns columns
                         :predicted (into #{} (map #(quot (long %) per-column))
                                          (tm/get-next-predicted-cells tm))
                         :action (:prev-action runtime)
                         :outcome (:outcome (:context-pending runtime))
                         :learn? (learning? ecfg)})]
      (assoc seen :state state
             :features (if (:filled? seen)
                         (vec (sort (into (set (:features seen)) others)))
                         all-features)))))

(defn- close-context
  "Runtime keys for the step just taken: counted at once when the episode
  ended, otherwise kept until the next state is known."
  [{:keys [split learn?] :as context} action outcome ended?]
  (when context
    (let [step (assoc (select-keys context [:sensed :cells :look])
                      :action action :outcome outcome)]
      {:context-split (cond-> split
                        (and ended? learn?)
                        (context-split/observe (assoc step :result [outcome :end])))
       :context-pending (when-not ended? step)})))

(defn- fold-states
  "Take states for others from now on, as {name survivor}, in everything that
  the agent has learned about them."
  [runtime renamed]
  (let [folded (reduce (fn [current [retired survivor]]
                         (let [reg (:registry current)
                               retired (grounding/canonical-id reg retired)
                               survivor (grounding/canonical-id reg survivor)]
                           (if (or (= retired survivor) (nil? (grounding/state-index reg retired)))
                             current
                             (-> (grounding/ensure-state-with-capacity
                                  (assoc current :protected-ids #{retired survivor} :merge-level 0)
                                  survivor)
                                 (dissoc :index)
                                 (assoc :merge-level 0)
                                 (grounding/fold-state survivor retired)))))
                       (grounding-model-state (:grounding runtime) runtime)
                       (sort-by (comp str key) renamed))
        registry (:registry folded)
        canonical #(grounding/canonical-id registry %)
        model (:action-model folded)]
    (-> runtime
        (update :grounding #(cond-> (assoc % :registry registry)
                              (:current-id %) (update :current-id canonical)))
        (update :grounding-pending
                #(when %
                   (let [id (canonical (:state-id %))]
                     (cond-> (assoc % :state-id id)
                       (:state-index %) (assoc :state-index (grounding/state-index registry id))))))
        (cond-> model (-> (assoc-in [:regions :action-model] model)
                          (assoc-in [:beliefs :action-model] model)))
        (update :inference merged-inference-state folded)
        (cond-> (:consolidation runtime)
          (update :consolidation with-current-slots registry)))))

(defn- learn-relevance
  "Counts what followed the last look. When that shows which senses matter,
  states that differ in others only are folded together. `before` is the step
  that led to the present look, and this step is `now` if it ended an episode."
  [runtime {:keys [senses learn? look]} before now]
  (if-not (and senses learn?)
    runtime
    (let [[senses renamed]
          (reduce (fn [[st renamed] [step next-look]]
                    (if (:look step)
                      (let [[st more] (relevance/observe
                                       st {:key (:look step) :sensed (:sensed step) :action (:action step)
                                           :outcome (:outcome step) :next-key next-look})]
                        [st (merge renamed more)])
                      [st renamed]))
                  [senses {}] [[before look] [now :end]])
          runtime (assoc runtime :relevance senses)]
      (if (empty? renamed)
        runtime
        (let [[split renamed] (context-split/fold
                               (:context-split runtime) renamed
                               (cell-counts? (:spatial-pooler runtime) (:htm runtime) (:relevant senses)))]
          (-> (fold-states (assoc runtime :context-split split) renamed)
              (update :context-pending
                      #(when % (update % :sensed (fn [id] (get renamed id id)))))))))))

(defn- recalled-of
  "The entries that tell what came of `action-id` in the state `id`."
  [ctx working id action-id]
  (filterv #(and (= id (:state-id %)) (= action-id (:action-or-option %)))
           (told-entries ctx (:entries working))))

(defn- judge-recall
  "`working` with the trust in what is recalled as `parts` leave it, those of a
  step that came as recalled or not. With `since` they add to what others of the
  same step said before."
  [working ecfg entries parts step-no since]
  (if (empty? parts)
    working
    (let [scored (working-context/score-parts {:log-weights (:blend-log-weights working [0.0 0.0])} parts)
          gain (+ (double since)
                  (double (working-context/update-recall-stats! (:episodic-store ecfg) entries scored step-no)))]
      (assoc working :blend-log-weights (:log-weights scored)
             :weight-scale (working-context/blend-context-scale (:log-weights scored))
             :rerun? (neg? gain)
             :context-gain gain :prequential-scores (:expert-log-scores scored)))))

(defn- led-to-part
  "What was recalled of where `action-id` leads from the state `id`, now that it is
  known that it led to `came`. `known` has the model and the registry from before."
  [known working id action-id came]
  (let [model (get-in known [:beliefs :action-model])
        registry (get-in known [:grounding :registry])]
    (when (and model (integer? action-id))
      (working-context/transition-part
       model (mapv #(if registry (grounding/state-id registry %) %) (range (long (:states model))))
       working [id action-id] came))))

(defn- judge-where-it-led
  "The working context of the last step, judged by where that step led, if that was
  not known yet when it was judged by its outcome."
  [ecfg runtime {:keys [state-id action next-state-id] :as closed} step-no]
  (let [working (:working-context runtime)
        entries (when closed (recalled-of runtime working state-id action))]
    (if (and (learning? ecfg) (seq entries))
      (judge-recall working ecfg entries
                    (keep identity [(led-to-part runtime working state-id action next-state-id)])
                    step-no (:context-gain working 0.0))
      working)))

(defn- score-working-context
  "Score what was recalled for the current state and action against the outcome
  they just produced, and where they led, `came`, unless that is not known yet:
  by every part of it that something was recalled about. A part of the outcome
  counts as much as it does in planning. How much recalling is trusted has no say
  in it, as that is what the score decides. Nor has how a place looks: episodes
  are recalled because it looks the same, so that would always speak for them."
  [ecfg ctx action-id {:keys [outcome came]} step-no]
  (let [working (:working-context ctx)
        external-state (hierarchy-runtime/observation-state-id ctx)
        registry (get-in ctx [:grounding :registry])
        state-index (if registry
                      (grounding/state-index registry external-state)
                      (when (integer? external-state) external-state))
        model (get-in ctx [:beliefs :action-model])
        entries (recalled-of ctx working external-state action-id)
        recalled (get-in working [:overlays :outcomes [external-state action-id]])
        place {:state external-state :action action-id}]
    (if-not (and model (integer? action-id) (some? state-index) (seq entries))
      working
      (let [expected (belief/outcome-probs model action-id state-index)
            n-hot (transition-hot-count model state-index action-id)
            part (fn [weight param episodic observed]
                   (when (and (integer? observed) (seq episodic))
                     (let [param (vec param)
                           pooled (working-context/hydrate-distribution
                                   {:param-probs (zipmap (range (count param)) param)
                                    :ep-probs episodic :n-hot n-hot})]
                       {:weight weight :outcome observed
                        :expert-probs [param (mapv #(get pooled % 0.0) (range (count param)))]})))
            parts (if (belief/factored-action-model? model)
                    (let [weight-of (efe-math/modality-weights model (:efe-opts ecfg))]
                      (keep (fn [{:keys [id]}]
                              (part (weight-of id) (get expected id)
                                    (working-context/episodic-modality-probs
                                     recalled id (count (get expected id)) place)
                                    (get outcome id)))
                            (:modalities model)))
                    (keep identity [(part 1.0 expected
                                          (working-context/check-recalled recalled (count expected) place)
                                          outcome)]))
            led-to (led-to-part ctx working external-state action-id came)]
        (judge-recall working ecfg entries (cond-> (vec parts) led-to (conj led-to)) step-no 0.0)))))

(defn- commit-transition [regions transition]
  (cond-> regions
    (:action-model regions)
    (update :action-model belief/update-action-model
            (select-keys transition [:action :state :next-state :outcome]))))

(defn- terminal-destination? [grounding]
  (= grounding/terminal-state-id
     (get-in grounding [:last-grounded :next-state-id])))

(defn- absorb-terminal-transition [regions transition]
  (cond-> regions
    (and (:action-model regions) transition)
    (update :action-model grounding/absorb-terminal
            (:next-state transition) (:outcome transition))))

(defn- encode-frame
  "Features of one raw sensory frame, gated by the current focus and merged
  with any configured feature providers."
  [runtime {:keys [raw env env-observation prev-action focus needs drives
                   drive-features step]}]
  (let [cfg (::config runtime)
        ecfg (:config cfg)
        space (:feature-space cfg)
        gate-focus (if-let [f (:sensory-focus-fn ecfg)]
                     (vec (f {:focus focus :env-observation env-observation
                              :runtime runtime}))
                     (vec (distinct
                           (concat focus
                                   (get-in env-observation [:attention :focus] [])))))
        sm-obs (encode-observation raw (:action-space cfg) prev-action
                                   needs drives {:focus focus} drive-features)
        features (gate-features space
                                (sensory/observation->features
                                 (:sensory sm-obs) space {:validated? true})
                                gate-focus ecfg)
        prov-res (when-let [providers (seq (:feature-providers ecfg))]
                   ((requiring-resolve 'holon.features.providers/collect-features)
                    (vec providers)
                    {:step step :runtime runtime :env env
                     :env-observation env-observation :observation sm-obs
                     :sensory-observation (:sensory sm-obs)
                     :features features :needs needs :drives drives
                     :drive-features drive-features}
                    (long (:n space))))]
    {:gate-focus gate-focus :sm-obs sm-obs :prov-res prov-res
     :features (if prov-res
                 ((requiring-resolve 'holon.features.providers/merge-bits)
                  features (:bits prov-res))
                 features)}))

(defn- observe-final-frame
  "Let the HTM, the scope and the map see the frame an episode ended on, with
  the `reward` and the `outcome` of getting there. No decision follows it."
  [runtime sp-state tm-state scope-state
   {:keys [pipeline env-observation action-vector frame-tracker frame-outcomes
           reward outcome]
    :as frame}]
  (when-not (and (map? env-observation) (contains? env-observation :inputs))
    (fail! "env :final-observation must be a map with :inputs"
           {:spec env-observation}))
  (let [collab (::collaborators runtime)
        [_ raw] (sensory/pipeline-observe pipeline (:inputs env-observation))
        {:keys [sm-obs features]}
        (encode-frame runtime (assoc frame :raw raw :prev-action action-vector))
        ctx (merge (select-keys frame [:step :env :env-observation :needs
                                       :drives :drive-features])
                   {:config (:config (::config runtime)) :runtime runtime
                    :observation sm-obs :sensory-observation (:sensory sm-obs)
                    :features features :prev-action action-vector
                    :last-reward reward})
        [sp' info] (stage-result ((require-collab collab :spatial-pooler)
                                  sp-state ctx))
        columns (or (:active-columns info) features)
        ctx (assoc ctx :spatial-pooler sp' :spatial-columns columns
                   :sequence-columns (relevant-columns runtime sp' columns))
        learn? (learning? (:config ctx))
        lasting (when frame-tracker
                  (features/lasting (get-in runtime [::config :feature-space]) features))]
    [sp' (result-state ((require-collab collab :temporal-memory) tm-state ctx))
     (result-state ((require-collab collab :scope) scope-state ctx))
     (some-> frame-tracker (models/observe action-vector lasting learn?))
     (cond-> frame-outcomes
       (and frame-tracker learn?) (frame-plan/observe lasting outcome))]))

(def ^:private learned-slots
  "Runtime state that only experience may change."
  [:spatial-pooler :scope :regions :beliefs :habitual :habitual-pending
   :credit :curiosity :spatial-layout :consolidation])

(def ^:private learned-paths
  "Learned parts of slots that also carry moment-to-moment state."
  [[:grounding :registry]
   [:inference :learner :model] [:inference :emission]
   [:inference :state-discovery]])

(defn- without-learning
  "The state after a step with everything learned put back as it was. The
  stages still update their own working copies, so perception within the step
  behaves normally. The HTM is told not to learn instead, because its activity
  must carry over."
  [before after]
  (let [restored (reduce (fn [s k] (if (contains? before k)
                                     (assoc s k (get before k))
                                     (dissoc s k)))
                         after learned-slots)
        restored (reduce (fn [s path]
                           (if (some? (get-in s (pop path)))
                             (assoc-in s path (get-in before path))
                             s))
                         restored learned-paths)]
    (cond-> restored
      (:hierarchy before)
      (update :hierarchy hierarchy-runtime/restore-learned (:hierarchy before)))))

(defn- learned-working-copy
  "Independent copies of the learned state that stages update in place."
  [runtime]
  (reduce (fn [r k] (if (contains? r k) (update r k arrays/clone-value) r))
          runtime [:spatial-pooler :scope :regions]))

(defn- joint-action-number
  "Where an action vector stands among all joint actions, counted as
  `sm/decode-joint-action` does."
  [action-space actions]
  (reduce (fn [n [group a]] (+ (* n (long (:actions group))) (long a)))
          0 (map vector (:groups action-space) actions)))

(declare step)

(defn- step-as-filled-in
  "What the agent does if it takes what was filled in for what is there: the :decision of
  a copy that learns nothing, and what the world gave back for it, as :result."
  [runtime env-observation]
  (let [result (atom nil)
        world (fn [{act :step}]
                {:observe (constantly env-observation)
                 :step (fn [env action] (reset! result (act env action)))})
        after (step (update-in (freeze runtime) [::config :env] world))]
    {:decision (:decision after) :result @result}))

(defn- step* [runtime]
  (sm/validate-observation (:observation runtime))
  (maybe-validate-state! runtime)
  (let [cfg (::config runtime)
        collab (::collaborators runtime)
        aspace (:action-space cfg)
        space (:feature-space cfg)
        descriptor (:descriptor cfg)
        step-no (long (:step runtime 0))
        memory-tick (+ step-no (long (:memory-offset runtime 0)))
        env0 (:env runtime)
        env-spec (:env cfg)
        env-obs ((:observe env-spec) env0)
        _ (when-not (and (map? env-obs) (contains? env-obs :inputs))
            (fail! "env :observe must return a map with :inputs" {:spec env-obs}))
        [pipe' raw] (sensory/pipeline-observe (:pipeline runtime) (:inputs env-obs))
        ecfg (:config cfg)
        needs-spec (or (:needs ecfg) (:needs cfg) (:needs-config runtime))
        need-values (or (:need-values env-obs) (:need-values runtime) {})
        drive-features (when needs-spec
                         (goals/drive-features needs-spec need-values
                                               (:prev-need-values runtime)))
        needs (if drive-features need-values
                  (or (:needs env-obs) (:needs runtime) {}))
        drives (if drive-features (:drives drive-features)
                   (or (:drives env-obs) (:drives runtime) {}))
        total-drive (double (or (:total-drive drive-features) 0.0))
        agenda-state (:agenda runtime)
        agenda0 (next-agenda {:agenda-state agenda-state
                              :drive-features drive-features
                              :ecfg ecfg :runtime runtime})
        prev-focus (inference-attention-focus runtime)
        agenda-focus (when agenda0 (vec (take 8 (agenda/focus agenda0 8))))
        focus (if (seq agenda-focus)
                (vec (distinct (concat agenda-focus prev-focus)))
                prev-focus)
        {:keys [gate-focus sm-obs features prov-res]}
        (encode-frame runtime
                      {:raw raw :env env0 :env-observation env-obs
                       :prev-action (:prev-action runtime) :focus focus
                       :needs needs :drives drives
                       :drive-features drive-features :step step-no})
        ctx0-base {:step step-no :memory-tick memory-tick
                   :named-by (long (:named-by runtime 0)) :config ecfg :runtime runtime :env env0
                   :env-observation env-obs :observation sm-obs
                   :sensory-observation (:sensory sm-obs)
                   :features features
                   :observation-precisions
                   (focus-observation-precisions space gate-focus ecfg)
                   :needs needs :drives drives
                   :need-values need-values :drive-features drive-features
                   :total-drive total-drive :agenda agenda0
                   :prev-action (:prev-action runtime)
                   :last-reward (if (episode-end? runtime)
                                  0.0
                                  (double (or (:last-reward runtime) 0.0)))
                   :last-transition (:pending-transition runtime)
                   :regions (:regions runtime)
                   :beliefs (:beliefs runtime)
                   :htm (:htm runtime)
                   :decision (:decision runtime)
                   :habitual (:habitual runtime)
                   :credit (:credit runtime)
                   :curiosity (:curiosity runtime)
                   :arbiter (:arbiter runtime)
                   :skill (:skill runtime)
                   :attention (:attention runtime)
                   :grounding (:grounding runtime)
                   :outcome-schema (get-in runtime [:grounding :outcome-schema])}
        rt-hierarchy (:hierarchy runtime)
        ctx0 (cond-> ctx0-base
               rt-hierarchy (assoc :hierarchy rt-hierarchy)
               (:spatial-layout runtime)
               (assoc :spatial-layout (:spatial-layout runtime)))
        sp-fn (require-collab collab :spatial-pooler)
        pool (fn [ctx]
               (let [[pooler info] (stage-result (sp-fn (:spatial-pooler runtime) ctx))]
                 [pooler info (or (:active-columns info) features)]))
        fills-in? (and (:context-split? ecfg) (learning? ecfg))
        ;; What was filled in was not seen. It tells what to do, but nothing is
        ;; learned from it. The copy has to go before anything learns in place.
        unlearned (when fills-in? (pool (assoc-in ctx0 [:config :learn?] false)))
        ;; what follows upon what is learned from the senses that matter
        relevant (fn [[pooler _ columns]] (relevant-columns runtime pooler columns))
        seen (when fills-in? (fill-in-sensation ecfg runtime features (relevant unlearned)))
        led (when (:filled? seen) (step-as-filled-in runtime env-obs))
        [sp' sp-info spatial-cols :as pooled] (pool ctx0)
        sequence-cols (relevant pooled)
        seen (if fills-in? seen (fill-in-sensation ecfg runtime features sequence-cols))
        seen (cond-> seen led (select-keys [:state]))
        features (:features seen features)
        spatial-cols (if (:filled? seen)
                       (into (vec (:columns seen)) (remove (set sequence-cols)) spatial-cols)
                       spatial-cols)
        code-share (if (seq spatial-cols)
                     (/ (double (count sequence-cols)) (double (count spatial-cols)))
                     1.0)
        sequence-cols (:columns seen sequence-cols)
        ctx0 (assoc ctx0 :features features)
        ctx1 (assoc ctx0 :spatial-pooler sp'
                    :spatial-columns spatial-cols
                    :sequence-columns sequence-cols
                    :stage-info {:spatial-pooler sp-info})
        ;; A map needs to know when something looks as it did before. The codes
        ;; of the spatial pooler change as it learns, and what just changed
        ;; depends on where the agent came from.
        lasting (when (:frame-tracker runtime) (features/lasting space features))
        frame-tracker' (some-> (:frame-tracker runtime)
                               (models/observe (:prev-action runtime) lasting
                                                      (learning? ecfg)))
        frame-outcomes' (when frame-tracker'
                          (cond-> (or (:frame-outcomes runtime) (frame-plan/make-outcomes))
                            (and (:prev-action runtime) (learning? ecfg))
                            (frame-plan/observe lasting
                                                (:outcome (:pending-transition runtime)))))
        ctx1 (cond-> ctx1
               frame-tracker' (assoc :frame-tracker frame-tracker'
                                     :frame-outcomes frame-outcomes'
                                     :reference-frames (atlas/whereabouts frame-tracker')))
        tm-fn (require-collab collab :temporal-memory)
        tm' (result-state (tm-fn (tm/with-code-share (:htm runtime) code-share)
                                 ctx1))
        activation-burst (double (tm-burst-fraction tm'))
        ;; the share of the input the HTM failed to anticipate is the engine's
        ;; own surprise signal
        ctx2 (assoc ctx1 :htm tm' :activation-burst activation-burst
                    :prediction-error activation-burst)
        scope-fn (require-collab collab :scope)
        [scope' scope-info] (stage-result (scope-fn (:scope runtime) ctx2))
        scope-path (:path scope-info)
        context (resolve-context ecfg (assoc ctx2 :runtime runtime) tm'
                                 (second scope-path))
        scope-fine-id (if context (:state-id context) (second scope-path))
        scope-coarse-id (first scope-path)
        ctx3 (assoc ctx2 :scope scope'
                    :scope-info scope-info
                    :scope-path scope-path
                    :scope-fine-id scope-fine-id
                    :scope-coarse-id scope-coarse-id
                    :scope-node (:node scope-info)
                    :scope-coarse-node (:coarse-node scope-info)
                    :scope-fine-similarity (:fine-similarity scope-info)
                    :scope-coarse-similarity (:coarse-similarity scope-info)
                    :scope-alarms (srt/regime-alarms scope')
                    :stage-info (assoc (:stage-info ctx2) :scope
                                       (assoc scope-info :signed-reward
                                              (double (or (:last-reward ctx2) 0.0)))))
        ctx3a (assoc ctx3 :agenda agenda0)
        pending-prev (:grounding-pending runtime)
        close (when (and pending-prev (:grounding ctx3a))
                (close-grounding-pending ctx3a pending-prev))
        closed-pending (:pending close)
        ctx3b (if close
                (assoc ctx3a :last-transition (:transition close)
                       :grounding (:grounding close))
                ctx3a)
        bound (when-not close (ground-observation ctx3b ecfg))
        ctx3b (cond-> ctx3b bound (assoc :grounding (:grounding bound)))
        regions-fn (require-collab collab :regions)
        settled (or close bound)
        regions' (or (:regions settled) (:regions runtime))
        beliefs' (or (:beliefs settled) (:beliefs runtime))
        inference-runtime (if (:inference settled)
                            (assoc runtime :inference (:inference settled))
                            runtime)
        ;; states that were folded into others give their places back
        layout0 (some-> (:spatial-layout runtime)
                        (online/rename-ids (partial grounding/canonical-id
                                                    (get-in ctx3b [:grounding :registry]))))
        layout-state-id (hierarchy-runtime/observation-state-id ctx3b)
        ;; a full map stays as it is: a state without a place is better than none
        layout' (if (and layout0 layout-state-id
                         (online/room-for? layout0 layout-state-id))
                  (online/step layout0 [layout-state-id])
                  layout0)
        ctx4-pre (with-spacetime-frames
                  (cond-> (assoc ctx3b :regions regions' :beliefs beliefs'
                                 :observation-packet
                                 (hobs/observation-packet (:inference inference-runtime) ctx3b))
                    layout' (assoc :spatial-layout layout')
                    ;; no action led to where an episode starts
                    (episode-end? runtime) (dissoc :last-transition)) step-no)
        [ctx4-work _working-state retrieval-tel]
        (attach-working-context
         (cond-> runtime
           closed-pending (assoc :working-context (judge-where-it-led ecfg runtime closed-pending memory-tick)))
         ecfg ctx4-pre memory-tick)
        prepared-hierarchy (when rt-hierarchy
                             (hierarchy-runtime/prepare-episode
                              rt-hierarchy ctx4-work))
        ctx4 (cond-> ctx4-work
               rt-hierarchy (assoc :hierarchy
                                   (or prepared-hierarchy rt-hierarchy))
               (seq (:scope-alarms ctx3))
               (assoc :shock-residual
                      (double (apply max 0.0 (map :strength (:scope-alarms ctx3))))))
        ctx4-inf (hierarchy-runtime/attach-inference ctx4 inference-runtime)
        dec-fn (require-collab collab :decision)
        dec-res (dec-fn ctx4-inf)
        _ (when-not (map? dec-res)
            (fail! "decision collaborator must return a map" {:result dec-res}))
        ;; what it would do if it had recalled nothing. Only that is learned from
        unaided (if (and (learning? ecfg)
                         (seq (working-context/trusted-overlays (:working-context ctx4))))
                  (dec-fn (hierarchy-runtime/unaided ctx4-inf))
                  dec-res)
        dec-res (merge dec-res (select-keys (:decision led) [:action :action-vector]))
        action (or (:action dec-res) (get-in dec-res [:decision :action]))
        _ (when-not (some? action)
            (fail! "decision collaborator did not return an :action"
                   {:result (dissoc dec-res :selection :efe :head)}))
        dec-model (working-context/strip-context-view (:action-model dec-res))
        regions1 (if (some? dec-model)
                   (assoc regions' :action-model dec-model)
                   regions')
        dec-beliefs (if (contains? dec-res :beliefs)
                      (:beliefs dec-res) beliefs')
        beliefs1 (if (some? dec-model)
                   (assoc dec-beliefs :action-model dec-model)
                   dec-beliefs)
        ;; proposal sampling advances module state, which learning must continue
        ctx4b (merge (assoc ctx4-inf :regions regions1 :beliefs beliefs1)
                     (select-keys dec-res [:arbiter :skill]))
        raw-actions (or (:action-vector dec-res)
                        (if (map? action) action
                            (if (sequential? action) action [action])))
        action-vector (sm/action-vector aspace raw-actions)
        action-sdr (sm/encode-action-sdr aspace action-vector)
        action-id (if (integer? action) (long action)
                      (joint-action-number aspace action-vector))
        habitual-pre-learn (or (:habitual-state dec-res)
                               (:habitual runtime))
        decision' (merge (:decision runtime)
                         (if-let [d (:decision dec-res)] d {})
                         (select-keys dec-res
                                      [:head :selection :efe :habitual-proposal
                                       :phi :action-rng-state :tm-motor-proposal])
                         {:action action-id
                          :action-vector action-vector
                          :action-sdr action-sdr})
        env-step-fn (:step env-spec)
        env-result (or (:result led)
                       (env-step-fn env0 {:action action-id
                                          :action-vector action-vector
                                          :action-sdr action-sdr
                                          :step step-no}))
        _ (when-not (and (map? env-result) (contains? env-result :env))
            (fail! "env :step must return a map with :env" {:result env-result}))
        reward (double (or (:reward env-result) 0.0))
        terminal? (boolean (:terminal? env-result))
        truncated? (and (not terminal?) (boolean (:truncated? env-result)))
        ended? (or terminal? truncated?)
        env' (clone-state (:env env-result))
        next-values (or (:need-values env-result) need-values)
        deltas (or (:need-deltas env-result)
                   (when needs-spec
                     (into {} (for [n needs-spec
                                    :let [id (:id n)]]
                                [id (- (double (get next-values id 0.0))
                                       (double (get need-values id 0.0)))]))))
        drive-features' (when needs-spec
                           (goals/drive-features needs-spec next-values need-values))
        ;; the agent knows its own needs, so it need not be told that one was met
        env-result (cond-> env-result
                     (and needs-spec (nil? (:drive-reduction env-result)))
                     (assoc :drive-reduction
                            (goals/goal-reward needs-spec need-values next-values)))
        grounding0 (or (:grounding dec-res) (:grounding ctx4b) (:grounding runtime))
        grounding-cfg (or (:grounding ecfg) (:grounding cfg))
        defer? (deferred-grounding-step? grounding-cfg env-result)
        sid-deferred (when (and defer? grounding0)
                       (pre-step-grounding-id grounding-cfg ctx4b))
        defer-active? (and defer? (some? grounding0) (some? sid-deferred))
        deferred-allocation (when defer-active?
                              (ensure-ground-registry
                               (grounding-model-state grounding0 ctx4b) sid-deferred nil))
        si-d (when deferred-allocation (second deferred-allocation))
        deferred-outcome (when defer-active?
                           (grounding/encode-observation-outcome
                            (:outcome-schema grounding0)
                            {:need-deltas deltas :events (:events env-result)
                             :reward reward}))
        grounding' (if defer-active?
                     (assoc (merge grounding0 (first deferred-allocation))
                            :current-id sid-deferred)
                     (update-grounding
                      {:grounding grounding0
                       :config grounding-cfg :deltas deltas
                       :events (:events env-result) :needs needs
                       :ctx ctx4b :env-result env-result
                       :action-id action-id :terminal? terminal?
                       :observation sm-obs}))
        ;; nothing was observed after a time limit, so unless the environment
        ;; names the next state there is no transition to learn
        unseen-next? (and truncated? (some? grounding-cfg)
                          (nil? (get-in env-result [:transition :next-state-id]))
                          (nil? (:next-state-fn grounding-cfg)))
        grounding' (cond-> grounding'
                     (and truncated? grounding') (assoc :current-id nil)
                     (and grounding' (learning? ecfg))
                     (update :outcome-sizes grounding/observe-outcome-sizes
                             (:outcome-schema grounding') deltas))
        sensed {:active-columns (vec (or (get-in ctx4b [:observation-packet :emission-bits])
                                         (:features ctx4b) []))
                :frame (:spacetime-frame ctx4b)}
        pending-grounding' (when defer-active?
                             {:sensed sensed :state-id sid-deferred :state-index si-d
                              :action action-id :outcome deferred-outcome
                              :reward reward :deltas deltas
                              :events (vec (or (:events env-result) []))
                              :terminal? false
                              :duration (:duration env-result)
                              :damage (double (or (:damage env-result) 0.0))
                              :drive-features (or drive-features' drive-features)
                              :need-values need-values
                              :next-need-values next-values
                              :uncertainty (double (or (:uncertainty env-obs) 0.0))
                              :tree-free-energy (get-in ctx4b [:inference :last-metrics
                                                               :tree-free-energy])
                              region-id-key (get-in env-result [:transition region-id-key])})
        [regions2 beliefs2] (if grounding'
                              (sync-grounding-models regions1 beliefs1 grounding')
                              [regions1 beliefs1])
        pending-tr (cond
                     unseen-next? nil
                     defer-active?
                     {:action action-id :state si-d :next-state nil
                      :outcome deferred-outcome :reward reward
                      :state-id sid-deferred}
                     (and grounding' (:last-grounded grounding'))
                     (merge (select-keys (:last-grounded grounding')
                                         [:state-id :next-state-id])
                            (:transition env-result)
                            {:action action-id
                             :state (get-in grounding' [:last-grounded :state])
                             :next-state (get-in grounding' [:last-grounded :next-state])
                             :outcome (get-in grounding' [:last-grounded :outcome])
                             :reward reward})
                     :else (:transition env-result))
        working-after-outcome
        (if (learning? ecfg)
          (score-working-context
           ecfg ctx4b action-id
           {:outcome (or (:outcome pending-tr) (:outcome env-result))
            :came (:next-state-id pending-tr)} memory-tick)
          (:working-context ctx4b))
        ctx5 (assoc ctx4b
                    :sensed sensed
                    :working-context working-after-outcome
                    :regions regions2
                    :beliefs beliefs2
                    :inference (merged-inference-state (:inference ctx4b) grounding')
                    :action action-id
                    :action-vector action-vector
                    :action-sdr action-sdr
                    :phi (:phi decision')
                    :habitual-proposal (:habitual-proposal decision')
                    :habitual habitual-pre-learn
                    :prev-need-values need-values
                    :next-need-values next-values
                    :env-result env-result
                    :reward reward
                    :outcome (:outcome env-result)
                    :terminal? terminal?
                    :truncated? truncated?
                    :habitual-pending (:habitual-pending runtime)
                    :next-env env' :pipeline pipe'
                    :grounding grounding' :need-deltas deltas
                    :realized-transition pending-tr
                    :unaided (select-keys (merge (:decision unaided) unaided)
                                          [:selection :efe])
                    :observation sm-obs :selection (:selection decision')
                    :efe (:efe decision'))
        current-tr (when (and (not defer-active?)
                              (complete-transition? pending-tr))
                     pending-tr)
        commit-tr (or (:transition close) current-tr)
        ctx5-commit (assoc ctx5 :last-transition commit-tr)
        regions2 (cond-> (result-state (regions-fn regions2 ctx5-commit))
                   ;; an ending episode closes the deferred transition and
                   ;; realizes its own final one in the same step
                   (and (:transition close) current-tr)
                   (commit-transition current-tr)
                   (terminal-destination? grounding')
                   (absorb-terminal-transition current-tr))
        signals (hierarchy-runtime/step-signals (assoc ctx5 :regions regions2))
        sensed (update sensed :frame as-of-shock ctx5 signals)
        ctx5-commit (assoc ctx5-commit :sensed sensed :spacetime-frame (:frame sensed))
        ;; only now is it known where the last step led, and how surprising
        ;; that was
        _ (write-primitive-events!
           ecfg ctx5
           (cond-> []
             close (conj {:tick (dec memory-tick)
                          :transition (:transition close)
                          :sensed (:sensed closed-pending)
                          :result (assoc closed-pending
                                         :need-deltas (:deltas closed-pending)
                                         :surprise activation-burst)})
             current-tr (conj {:tick memory-tick
                               :transition (merge (:last-grounded grounding') current-tr)
                               :sensed sensed
                               :result {:reward reward :need-deltas deltas
                                        :damage (double (or (:damage env-result) 0.0))
                                        :failure? (:failure? env-result)
                                        :shock? (:shock? signals)}})))
        beliefs2 (if-let [am (:action-model regions2)]
                   (assoc beliefs2 :action-model am)
                   beliefs2)
        ctx5 (assoc ctx5-commit :regions regions2 :beliefs beliefs2)
        learn-fn (require-collab collab :learn)
        learn-res (learn-fn ctx5)
        _ (when-not (map? learn-res)
            (fail! "learn collaborator must return a map" {:result learn-res}))
        hierarchy' (when rt-hierarchy
                     (let [base (or prepared-hierarchy rt-hierarchy)
                           df (or drive-features' drive-features)
                           base (if closed-pending
                                  (hierarchy-runtime/run-stage
                                   (assoc runtime :hierarchy base)
                                   (pending-hierarchy-ctx
                                    (assoc ctx5 :drive-features df)
                                    closed-pending)
                                   collab)
                                  base)
                           ;; the hierarchy resets its episode either way
                           ctx5 (assoc ctx5 :terminal? ended?)]
                       (if defer-active?
                         base
                         (hierarchy-runtime/run-stage
                          (assoc runtime :hierarchy base)
                          (assoc ctx5 :drive-features df) collab))))
        ctx5' (cond-> (assoc ctx5 :open-step? defer-active?)
                hierarchy' (assoc :hierarchy hierarchy'))
        shock-step (when (:consolidation runtime)
                     (hierarchy-runtime/shock-step
                      ctx5' step-no (get-in runtime [:consolidation :shock-step])))
        ctx5' (assoc ctx5' :shock-step shock-step)
        consolidation' (update-consolidation
                        (cond-> (:consolidation runtime)
                          close (close-last-step
                                 (dec step-no) closed-pending
                                 (ended-option ctx5' (if defer-active? 0 1))))
                        (cond-> ctx5'
                          (:reference-frames-fn ecfg)
                          (assoc :reference-frames ((:reference-frames-fn ecfg) ctx5')))
                        ended? step-no)
        consolidation' (with-current-slots consolidation' (:registry grounding'))
        eff-fn (require-collab collab :efference-copy)
        [htm'' eff-info] (stage-result (eff-fn tm' ctx5'))
        [sp' htm'' scope' frame-tracker' frame-outcomes']
                    (if (and ended? (some? (:final-observation env-result)))
                      (observe-final-frame
                       runtime sp' htm'' scope'
                       {:pipeline pipe' :env env' :step step-no
                        :env-observation (:final-observation env-result)
                        :action-vector action-vector :focus focus
                        :needs (if drive-features' next-values needs)
                        :drives (if drive-features' (:drives drive-features') drives)
                        :drive-features drive-features'
                        :frame-tracker frame-tracker' :frame-outcomes frame-outcomes'
                        :reward reward :outcome (:outcome current-tr)})
                      [sp' htm'' scope' frame-tracker' frame-outcomes'])
        habitual' (if (contains? learn-res :habitual)
                    (:habitual learn-res)
                    habitual-pre-learn)
        inference' (hierarchy-runtime/finalize-inference
                     (:inference ctx5) env-result ended?)
        consolidation' (cond-> consolidation' shock-step (assoc :shock-step shock-step))
        quiet-consolidate?
        (and consolidation'
             (learning? ecfg)
             (or (:quiet-reason consolidation') shock-step))
        consolidated
        (if quiet-consolidate?
          (consolidate
           {:tm htm'' :state consolidation' :habitual habitual'
            :keep-activity? (not ended?)
            :action-model (:action-model beliefs2)
            :semimarkov (get-in hierarchy' [:levels 1 :semimarkov])
            :inference-model (get-in inference' [:learner :model])
            :shock? (some? shock-step)
            ;; all that waits is from before
            :regime-epoch (inc (long (:regime-epoch (or (:first-of-frame consolidation')
                                                        (last (:pending consolidation'))) 0)))
            :options {:distill-rate (* (double (or (:habitual-distill-rate ecfg) 0.15))
                                       (hierarchy-runtime/learning-gain ecfg ctx5))
                      :min-confidence (:habitual-distill-min-confidence ecfg)
                      :min-margin (:habitual-distill-min-margin ecfg)
                      :max-uncertainty (:habitual-distill-max-uncertainty ecfg)
                      :max-delta (:habitual-distill-max-delta ecfg)}})
          {:tm htm'' :state consolidation' :habitual habitual'
           :action-model (:action-model beliefs2)
           :semimarkov (get-in hierarchy' [:levels 1 :semimarkov])
           :inference-model (get-in inference' [:learner :model])})
        _ (when (and quiet-consolidate? (:quiet-reason consolidation')
                     (:episodic-store ecfg))
            (store/prune-episodes! (:episodic-store ecfg) {:now-tick memory-tick}))
        layout-final (if (and layout' quiet-consolidate?
                              (:quiet-reason consolidation'))
                       (online/consolidate layout')
                       layout')
        htm-final (if ended? (tm/reset (:tm consolidated)) (:tm consolidated))
        consolidation'' (some-> (:state consolidated) resume-frame)
        habitual-final (:habitual consolidated)
        credit-final (when (contains? learn-res :credit) (:credit learn-res))
        curiosity-final (when (contains? learn-res :curiosity) (:curiosity learn-res))
        arbiter-final (when (contains? learn-res :arbiter) (:arbiter learn-res))
        skill-final (when (contains? learn-res :skill) (:skill learn-res))
        attention-final (when-let [attn (or (:attention learn-res) (:attention runtime))]
                          (if ended? (attention/reset-episode! attn) attn))
        beliefs-final (cond-> beliefs2
                        (:action-model consolidated)
                        (assoc :action-model (:action-model consolidated)))
        regions-final (cond-> regions2
                        (:action-model consolidated)
                        (assoc :action-model (:action-model consolidated)))
        inference-final (cond-> inference'
                          (:inference-model consolidated)
                          (assoc-in [:learner :model] (:inference-model consolidated)))
        hierarchy-final (cond-> hierarchy'
                          (and hierarchy' (:semimarkov consolidated))
                          (assoc-in [:levels 1 :semimarkov] (:semimarkov consolidated)))
        needs' (if drive-features' next-values (or (:needs env-result) needs))
        drives' (if drive-features' (:drives drive-features')
                  (or (:drives env-result) drives))
        state1 (assoc runtime
                      :step (inc step-no)
                      :need-values next-values
                      :prev-need-values (if ended? {} need-values)
                      :drive-features drive-features'
                      :agenda agenda0
                      :grounding grounding'
                      :observation sm-obs
                      :pipeline (if ended? (sensory/pipeline-reset pipe') pipe')
                      :spatial-pooler sp'
                      :htm htm-final
                      :scope scope'
                      :regions regions-final
                      :beliefs beliefs-final
                      ;; what was done, but the agent goes on from what was sensed
                      :decision (if led
                                  (merge (:decision led) (select-keys decision' [:head :action-rng-state]))
                                  decision')
                      :habitual habitual-final
                      :env env'
                      :needs needs'
                      :drives drives'
                      :prev-action (when-not ended? action-vector)
                      :last-reward reward
                      :last-outcome (:outcome env-result)
                      :pending-transition pending-tr
                      :grounding-pending (some-> pending-grounding'
                                                 (merge signals {:sensed sensed}))
                      :terminal? terminal?
                      :truncated? truncated?
                      :habitual-pending (:habitual-pending learn-res)
                      :stage-info (cond-> (assoc (:stage-info ctx3)
                                                 :decision (select-keys dec-res [:phi])
                                                 :learn {}
                                                 :efference-copy eff-info)
                                    prov-res
                                    (assoc :feature-providers (:diagnostics prov-res)
                                           :feature-sources (:sources prov-res))))
        step-outcome (or deferred-outcome
                         (get-in grounding' [:last-grounded :outcome]))
        state1 (merge state1 (close-context context action-id step-outcome ended?))
        fill-in-final (when-let [st (:state seen)]
                        (if ended?
                          (fill-in/finish st action-vector step-outcome
                                          (and terminal? (learning? ecfg)))
                          st))
        retrieval-final (when retrieval-tel
                          (assoc retrieval-tel :context-gain
                                 (double (:context-gain working-after-outcome 0.0))))
        state1 (cond-> state1
                 layout-final (assoc :spatial-layout layout-final)
                 fill-in-final (assoc :fill-in fill-in-final)
                 frame-tracker' (assoc :frame-tracker frame-tracker'
                                       :reference-frames (:reference-frames ctx1)
                                       :frame-outcomes frame-outcomes')
                 hierarchy-final (assoc :hierarchy hierarchy-final)
                 inference-final (assoc :inference inference-final)
                 working-after-outcome (assoc :working-context working-after-outcome)
                 retrieval-final (assoc :retrieval retrieval-final)
                 consolidation'' (assoc :consolidation consolidation'')
                 credit-final (assoc :credit credit-final)
                 curiosity-final (assoc :curiosity curiosity-final)
                 arbiter-final (assoc :arbiter arbiter-final)
                 skill-final (assoc :skill skill-final)
                 attention-final (assoc :attention attention-final))
        state1 (learn-relevance state1 context (:context-pending runtime)
                                (when ended?
                                  {:look (:look context) :sensed (:sensed context)
                                   :action action-id :outcome step-outcome}))
        state1 (if (learning? ecfg)
                 state1
                 (without-learning (::frozen runtime) state1))]
    (maybe-validate-state! state1)
    (let [state1 (assoc state1 :telemetry {})
          tel (telemetry state1)
          state2 (assoc state1 :telemetry tel)]
      (maybe-validate-state! state2)
      state2)))

(defn step
  "Advance the runtime by one closed-loop step, invoking every configured
  stage in contract order and returning the validated next runtime state. With
  :learn? false in the configuration, nothing learned changes."
  [runtime]
  (when-not (map? runtime)
    (fail! "step expects a runtime map" {:runtime runtime}))
  (if (learning? (get-in runtime [::config :config]))
    (step* runtime)
    (dissoc (step* (assoc (learned-working-copy runtime) ::frozen runtime))
            ::frozen)))

(defn advance
  "Advance the runtime by `n` closed-loop steps."
  [runtime n]
  (when-not (and (integer? n) (not (neg? (long n))))
    (fail! "advance n must be a non-negative integer" {:n n}))
  (loop [rt runtime i (long n)]
    (if (zero? i) rt (recur (step rt) (dec i)))))
