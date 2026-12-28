(ns holon.bench.hierarchical-inference-scenarios
  "Scenarios (deterministic pure-Jolt offline Doom-shaped and multi-room tasks)
  and runtime options for the unified single-path hierarchical
  active-inference benchmark.

  Tasks expose factored need/event outcome modalities, grounded per-modality
  preferences, and seeded factored action models whose outcome counts match
  the task transitions. The `:flat-legacy?` option builds the old flat-schema
  comparator for empirical proof."
  (:require [holon.bench.hierarchical-inference-engine :as engine]))

(set! *unchecked-math* true)

(defn- unit-rand
  "A number in [0,1) that tells nothing of the one of the next step."
  [seed step salt]
  (engine/call :next-double!
               (engine/call :make-rng (+ (* 1103515245 (long seed)) (* 12345 (long step))
                                         (* 7919 (long salt))))))

(defn- clamp [lo hi x]
  (max (double lo) (min (double hi) (double x))))

(defn- need [id & {:as opts}]
  (merge {:id id :setpoint 0.0 :range [0.0 0.0] :weight 1.0
          :exponent 1.0 :floor nil}
         opts))

(defn scenario-needs [kind]
  (case kind
    :basic
    [(need :aim :setpoint 0.0 :range [0.0 0.12] :weight 4.0 :exponent 1.0)
     (need :threat :setpoint 0.0 :range [0.0 0.0] :weight 1.0 :exponent 1.0)]
    :health_gathering
    [(need :health :setpoint 100.0 :range [70.0 100.0]
           :weight 0.001 :exponent 2.0)]
    :defend_the_center
    [(need :health :setpoint 100.0 :range [70.0 100.0]
           :weight 0.002 :exponent 2.0)
     (need :aim :setpoint 0.0 :range [0.0 0.12] :weight 4.0 :exponent 1.0)]
    :wide_multiroom
    [(need :energy :setpoint 1.0 :range [0.5 1.0]
           :weight 0.05 :exponent 1.0 :floor 0.1)]
    :multi_room_sparse
    [(need :energy :setpoint 1.0 :range [0.5 1.0]
           :weight 0.05 :exponent 1.0 :floor 0.1)]))

(defn scenario-states [kind]
  (case kind
    (:basic :defend_the_center) [:left :center :right]
    :health_gathering [:far :near :pickup]
    :wide_multiroom [0 1 2 3 4 5]
    :multi_room_sparse [0 1 2 3]))

(defn scenario-events [kind]
  (case kind
    :defend_the_center [:goal :damage]
    :basic [:goal]
    :health_gathering [:goal]
    :wide_multiroom [:goal]
    :multi_room_sparse [:goal]))

(defn- scenario-groups [kind]
  (case kind
    (:basic :defend_the_center)
    [{:id :turn :actions [:left :still :right]}
     {:id :fire :actions [:off :on]}]
    :health_gathering
    [{:id :turn :actions [:left :still :right]}
     {:id :move :actions [:still :forward]}]
    :wide_multiroom
    [{:id :move :actions [:back :stay :forward]}]
    :multi_room_sparse
    [{:id :move :actions [:back :stay :forward]}]))

(defn action-count [kind]
  (reduce * (map #(count (:actions %)) (scenario-groups kind))))

(defn max-steps [kind]
  (case kind
    :basic 8
    :health_gathering 8
    :defend_the_center 12
    :wide_multiroom 10
    :multi_room_sparse 12))

(defn- bearing-of [sid]
  (case sid :left -1 :center 0 :right 1 0))

(defn- state-values [kind sid]
  (case kind
    :basic {:aim (Math/abs (double (bearing-of sid))) :threat 1.0}
    :health_gathering {:health (case sid :far 75.0 :near 90.0 :pickup 100.0 75.0)}
    :defend_the_center {:health 100.0
                        :aim (Math/abs (double (bearing-of sid)))}
    :wide_multiroom
    {:energy (+ 0.5 (* 0.5 (/ (double (long sid)) 5.0)))}
    :multi_room_sparse
    {:energy (+ 0.5 (* 0.5 (/ (double (long sid)) 3.0)))}))

(defn initial-state [kind seed ep]
  (case kind
    (:basic :defend_the_center)
    (nth [:left :center :right]
         (mod (+ (* 7 (long seed)) (long ep)) 3))
    :health_gathering
    (if (zero? (mod (+ (long seed) (long ep)) 2)) :far :near)
    :wide_multiroom (mod (+ (long seed) (long ep)) 2)
    :multi_room_sparse (mod (+ (long seed) (long ep)) 2)))

(defn- turn-fire [action]
  (let [a (long action)]
    {:turn (dec (quot a 2))
     :fire (odd? a)}))

(defn- next-bearing [b turn]
  (long (max -1 (min 1 (+ (long b) (long turn))))))

(defn- bearing-state [b]
  (case (long b) -1 :left 0 :center 1 :right))

(defn- basic-branches [sid action]
  (let [{:keys [turn fire]} (turn-fire action)
        b (bearing-of sid)
        b1 (next-bearing b turn)]
    (if (and fire (= 0 (long b)))
      [{:next-state sid :prob 1.0 :events #{:goal} :goal? true}]
      [{:next-state (bearing-state b1) :prob 1.0 :events #{}}])))

(defn- defend-branches [sid action seed step]
  (let [{:keys [turn fire]} (turn-fire action)
        b (bearing-of sid)
        b1 (next-bearing b turn)
        ns (bearing-state b1)]
    (cond
      (and fire (= 0 (long b)))
      [{:next-state ns :prob 1.0 :events #{:goal} :goal? true}]
      fire
      (let [p-dmg 0.3
            dmg? (< (unit-rand seed step 11) p-dmg)]
        (if dmg?
          [{:next-state ns :prob p-dmg :events #{:damage}}]
          [{:next-state ns :prob (- 1.0 p-dmg) :events #{}}]))
      :else [{:next-state ns :prob 1.0 :events #{}}])))

(defn- health-branches [sid action]
  (let [forward? (odd? (long action))
        ns (if forward?
             (case sid :far :near :near :pickup :pickup :pickup)
             sid)
        goal? (and forward? (= :near sid))]
    [{:next-state ns :prob 1.0
      :events (if goal? #{:goal} #{}) :goal? goal?}]))

(def ^:dynamic *flip-after* nil)

(defn- room-move [sid action max-room step]
  (let [action (if (and *flip-after* (>= (long step) (long *flip-after*)))
                 (case (long action) 0 2 1 1 2 0 (long action))
                 (long action))]
    (case action
      0 (max 0 (dec (long sid)))
      1 (long sid)
      2 (min (long max-room) (inc (long sid)))
      (long sid))))

(defn- wide-branches [sid action step]
  (let [ns (room-move sid action 5 step)
        goal? (and (= 5 (long ns)) (not= 5 (long sid)))]
    [{:next-state ns :prob 1.0
      :events (if goal? #{:goal} #{}) :goal? goal?}]))

(defn- sparse-branches [sid action seed step]
  (let [sticky? (and (= 1 (long sid)) (= 2 (long action))
                     (< (unit-rand seed step 17) 0.5))]
    (if sticky?
      [{:next-state 1 :prob 0.5 :events #{}}
       {:next-state 2 :prob 0.5 :events #{}}]
      (let [ns (room-move sid action 3 step)
            goal? (and (= 3 (long ns)) (not= 3 (long sid)))]
        [{:next-state ns :prob 1.0
          :events (if goal? #{:goal} #{}) :goal? goal?}]))))

(defn- branches [kind sid action seed step]
  (case kind
    :basic (basic-branches sid action)
    :defend_the_center (defend-branches sid action seed step)
    :health_gathering (health-branches sid action)
    :wide_multiroom (wide-branches sid action step)
    :multi_room_sparse (sparse-branches sid action seed step)))

(defn- outcome-map-for [kind schema from-sid to-sid events]
  (let [th (double (:threshold schema 0.05))
        v0 (state-values kind from-sid)
        v1 (state-values kind to-sid)]
    (into {}
          (for [m (:modalities schema)
                :let [mid (:id m)]]
            [mid
             (case (:source m)
               :need (let [d (- (double (get v1 (:need m) 0.0))
                                (double (get v0 (:need m) 0.0)))]
                       (cond (> d th) 2 (< d (- th)) 0 :else 1))
               :event (if (contains? events (:event m)) 1 0)
               0)]))))

(defn- need-deltas [kind from-sid to-sid]
  (let [v0 (state-values kind from-sid)
        v1 (state-values kind to-sid)]
    (into {} (for [n (scenario-needs kind)
                   :let [id (:id n)]]
               [id (- (double (get v1 id 0.0))
                      (double (get v0 id 0.0)))]))))

(defn- event-utilities []
  {:goal 2.0 :damage -2.0 :hit 0.5})

(defn- scenario-schema [kind factored?]
  (engine/call :make-outcome-schema
               (vec (scenario-needs kind))
               (vec (scenario-events kind))
               (cond-> {:threshold 0.05}
                 factored? (assoc :factored? true))))

(defn- schema-modalities [schema]
  (if (= :factored (:mode schema))
    (:modalities schema)
    (vec (for [e (:entries schema)]
           {:id (keyword "flat" (str (:index e))) :K 1}))))

(defn- flat-outcome [kind schema from-sid to-sid events]
  (let [deltas (need-deltas kind from-sid to-sid)]
    (engine/call :encode-outcome schema deltas (set events))))

(defn- seed-entries [kind schema from-sid action seed]
  (let [bs (branches kind from-sid action seed 0)
        total (reduce + 0.0 (map :prob bs))
        norm (if (pos? total) total 1.0)]
    (mapv (fn [b] (assoc b :prob (/ (double (:prob b)) norm))) bs)))

(defn- seed-transition-counts [kind states actions seed scale]
  (let [state-index (zipmap states (range))
        S (count states)
        A (long actions)
        zero (vec (repeat (* A S S) 0.0))]
    (reduce
     (fn [tc a]
       (reduce
        (fn [tc sid]
          (let [i (long (get state-index sid))
                base (* (+ (* a S) i) S)]
            (reduce
             (fn [t b]
               (let [j (long (get state-index (:next-state b)))
                     idx (+ base j)]
                 (assoc t idx (+ (double (nth t idx))
                                 (* scale (double (:prob b)))))))
             tc (seed-entries kind nil sid a seed))))
        tc states))
     zero (range A))))

(defn- seed-modality-counts [kind schema states actions seed scale]
  (let [state-index (zipmap states (range))
        S (count states)
        A (long actions)
        mods (:modalities schema)]
    (into {}
          (for [m mods
                :let [mid (:id m) K (long (:K m))]]
            [mid
             (reduce
              (fn [vec-counts a]
                (reduce
                 (fn [vc sid]
                   (let [i (long (get state-index sid))
                         base (* (+ (* a S) i) K)]
                     (reduce
                      (fn [vc2 b]
                        (let [om (outcome-map-for kind schema sid
                                                  (:next-state b) (:events b))
                              o (long (get om mid 0))
                              idx (+ base o)]
                          (assoc vc2 idx (+ (double (nth vc2 idx))
                                            (* scale (double (:prob b)))))))
                      vc (seed-entries kind schema sid a seed))))
                 vec-counts states))
              (vec (repeat (* A S K) 0.0)) (range A))]))))

(defn- seed-flat-outcome-counts [kind schema states actions seed scale]
  (let [state-index (zipmap states (range))
        S (count states)
        A (long actions)
        O (long (:size schema))]
    (reduce
     (fn [oc a]
       (reduce
        (fn [oc sid]
          (let [i (long (get state-index sid))
                base (* (+ (* a S) i) O)]
            (reduce
             (fn [o2 b]
               (let [o (long (flat-outcome kind schema sid
                                           (:next-state b) (:events b)))
                     idx (+ base o)]
                 (assoc o2 idx (+ (double (nth o2 idx))
                                  (* scale (double (:prob b)))))))
             oc (seed-entries kind schema sid a seed))))
        oc states))
     (vec (repeat (* A S O) 0.0)) (range A))))

(defn- seeded-action-model [kind schema states actions seed factored?]
  (let [S (count states)
        A (long actions)
        opts (if factored?
               {:actions A :states S :outcome-schema schema
                :prior 0.2 :forget 0.99}
               {:actions A :states S :outcomes (long (:size schema))
                :prior 0.2 :forget 0.99})
        m0 (engine/call :make-action-model opts)
        tc (seed-transition-counts kind states actions seed 20.0)]
    (if factored?
      (assoc m0
             :transition-counts tc
             :modality-counts (seed-modality-counts
                               kind schema states actions seed 10.0)
             :observations (* 20 A S))
      (assoc m0
             :transition-counts tc
             :outcome-counts (seed-flat-outcome-counts
                              kind schema states actions seed 10.0)
             :observations (* 20 A S)))))

(defn- sensor-frame [idx]
  (let [i (long idx)]
    (vec (for [y (range 4) x (range 4)]
           (let [tile (+ (* 2 (quot y 2)) (quot x 2))]
             (if (bit-test i tile) 0.85 0.15))))))

(defn- observe-spec [kind seed env]
  (let [state-id (if (:episode-start? env)
                   (initial-state kind seed (long (:episode env 0)))
                   (:state-id env))
        states (vec (scenario-states kind))
        idx (.indexOf ^java.util.List states state-id)
        vals (state-values kind state-id)]
    {:inputs {:frame (sensor-frame (max 0 idx))}
     :need-values vals
     :needs vals
     :state-id state-id
     :decision-state (max 0 idx)
     :channels {:reward (max 0.0 (double (:last-reward env 0.0))) :seen 1}
     :attention {:focus []}}))

(defn- reward-for [kind action events goal?]
  (let [a (long action)]
    (cond
      goal? 1.0
      (contains? events :damage) -0.3
      (and (#{:basic :defend_the_center} kind) (odd? a)) -0.05
      :else -0.02)))

(defn- env-step [kind seed env action-ctx]
  (let [state-id (:state-id env)
        old-reached? (boolean (:episode-reached? env))
        action (long (:action action-ctx 0))
        step-in (long (or (:step-in-episode env) 0))
        luck (+ (long seed) (* 1000 (long (:episode env 0))))
        bs (branches kind state-id action luck step-in)
        total (reduce + 0.0 (map :prob bs))
        u (if (> (count bs) 1)
            (* (double total) (unit-rand luck step-in 23))
            0.0)
        chosen (loop [xs bs acc 0.0]
                 (let [b (first xs)
                       nxt (+ acc (double (:prob b)))]
                   (if (or (nil? (next xs)) (< u nxt))
                     b
                     (recur (rest xs) nxt))))
        next-state (:next-state chosen)
        events (set (:events chosen))
        goal? (boolean (:goal? chosen))
        reached? (or old-reached? goal?)
        terminal? (or goal? (>= (inc step-in) (max-steps kind)))
        reward (double (reward-for kind action events goal?))
        raw (+ (double (:episode-raw-reward env 0.0)) reward)
        ep (long (:episode env 0))
        env' (if terminal?
               {:episode-start? true
                :episode (inc ep)
                :state-id (initial-state kind seed (inc ep))
                :step-in-episode 0
                :episode-reached? false
                :episode-success? reached?
                :last-reward reward
                :episode-raw-reward raw}
               (assoc env
                      :episode-start? false
                      :state-id next-state
                      :step-in-episode (inc step-in)
                      :episode-reached? reached?
                      :last-reward reward
                      :episode-raw-reward raw))
        transition {:action action
                    :state state-id :next-state next-state
                    :state-id state-id :next-state-id next-state
                    :outcome (if goal? 1 0) :reward reward}]
    {:env env'
     :reward reward
     :terminal? terminal?
     :need-values (state-values kind next-state)
     :need-deltas (need-deltas kind state-id next-state)
     :events events
     :feedback 0.0
     :damage (if (contains? events :damage) 1.0 0.0)
     :shock? (contains? events :damage)
     :transition transition}))

(defn- env-spec [kind seed]
  {:initial {:episode-start? true :episode 0
             :state-id (initial-state kind seed 0)
             :step-in-episode 0 :episode-reached? false
             :last-reward 0.0 :episode-raw-reward 0.0}
   :observe (fn [env] (observe-spec kind seed env))
   :step (fn [env action-ctx] (env-step kind seed env action-ctx))})

(defn- make-adapter []
  {:id :frame
   :adapter (engine/call :visual-adapter
                         {:width 4 :height 4 :grid [2 2] :buckets 4
                          :active-bits 2 :event-threshold 1.0})})

(defn- observe-steps [frame]
  (second (engine/call :pipeline-observe
                       (engine/call :make-pipeline [(make-adapter)])
                       {:frame frame})))

(defn- feature-space []
  (let [obs (observe-steps (sensor-frame 0))
        sm-obs (engine/call :encode-observation obs {})]
    (engine/call :make-space
                 (engine/call :observation->feature-blocks (:sensory sm-obs)))))

(defn- columns-for [space idx]
  (let [obs (observe-steps (sensor-frame (long idx)))
        sm-obs (engine/call :encode-observation obs {})]
    (engine/call :observation->features (:sensory sm-obs) space)))

(defn- action-space [kind]
  (engine/call :action-space
               (mapv (fn [g] {:id (:id g) :actions (count (:actions g))})
                     (scenario-groups kind))))

(defn- descriptor [needs]
  (engine/call :feature-space-descriptor
               (vec (concat [{:id :htm :width 16 :modality :htm}
                             {:id :region :width 8 :modality :region}]
                            (engine/call :drive-block-descriptors needs)))))

(defn- initial-regions [{:keys [kind space states actions seed action-model]}]
  (let [cnt {:channel-id :reward :type :count :K 1
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:lo 0 :hi :inf}]}
        bin {:channel-id :seen :type :binary :K 2
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:outcome 0} {:outcome 1}]}
        col-slices (mapv #(columns-for space %) [0 1])
        reg (engine/call :make-state
                         {:seed seed
                          :initial-columns
                          [{:id :col:0 :atom :frame-a :slice (vec (nth col-slices 0))}
                           {:id :col:1 :atom :frame-b :slice (vec (nth col-slices 1))}]
                          :initial-regions
                          [{:id :region:0 :members [:col:0 :col:1]
                            :channels {:reward cnt :seen bin}}]
                          :action-model action-model})]
    reg))

(defn- initial-htm [as seed]
  (let [ks [:column-count :cells-per-column :min-threshold
            :activation-threshold :reduced-basal-threshold :sample-size
            :initial-permanence :connected-permanence
            :permanence-increment :permanence-decrement
            :basal-predicted-segment-decrement :apical-input-size]
        vs [16 1 4 4 4 4 0.5 0.6 0.1 0.02 0.05 0]]
    (engine/call :sequence-memory
                 (merge (zipmap ks vs)
                        {:action-input-size (:n as)
                         :seed (+ 42 (long seed))}))))

(defn- initial-sp [space]
  (engine/call :make-sp
               {:column-dimensions [16] :input-size (:n space)
                :activation-level 0.25 :ff-potential-radius 1.0
                :ff-init-frac 0.5
                :proximal {:stimulus-threshold 2 :learn-threshold 2}}))

(defn- initial-scope [actions]
  (engine/call :make-scope-runtime
               {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
               {:channels 1 :decays [0.5 0.93] :forget 0.98
                :level-discount 0.95 :prior-weight 1.0
                :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                        :parent-same 0.05 :parent-cross 0.002
                        :neighbor-same 0.08 :neighbor-cross 0.001}
                :scale-split [0.6 0.4] :max-branching 0.95
                :action-count actions :action-forget 0.9
                :action-prior-weight 1.0}))

(defn- initial-actor [desc actions]
  {:habitual (engine/call :make-habitual
                          {:actions actions :n-inputs (:n desc)
                           :alpha 0.2 :eta 0.2 :gamma 0.9 :lambda 0.9
                           :epsilon 0.0})})

(defn- initial-defs [{:keys [kind space as desc seed action-model]}]
  (let [states (scenario-states kind)
        actions (long (engine/call :joint-action-count as))
        head (engine/call :make-head
                          {:option-values (vec (repeat actions 0.0))})]
    (merge
     {:htm (initial-htm as seed)
      :spatial-pooler (initial-sp space)
      :scope (initial-scope actions)
      :regions (initial-regions {:kind kind :space space :states states
                                 :actions actions :seed seed
                                 :action-model action-model})
      :decision {:head head :selection nil :efe nil :action nil}}
     (initial-actor desc actions))))

(defn- prebuilt-registry [kind]
  (reduce (fn [r sid] (first (engine/call :ensure-state r sid)))
          (engine/call :make-state-registry
                       {:max-active (count (scenario-states kind))})
          (scenario-states kind)))

(defn- hierarchy-config []
  {:enabled? true :max-levels 2 :max-basins 4 :min-basin-size 1
   :min-clusters 2 :max-clusters 2 :min-dwell-ratio 0.3
   :max-boundary-flux 0.8 :min-edge-count 1.0
   :consolidation-interval 4 :min-evidence-observations 2
   :partition-hysteresis {:cadences 1 :min-overlap 0.5}
   :level-horizon 2 :option-exploration-weight 1.0})

(defn- grounding-config [kind schema]
  {:max-active (count (scenario-states kind)) :threshold 0.05 :beta 1.0
   :outcome-schema schema
   :event-utilities (event-utilities)
   :registry (prebuilt-registry kind)
   :state-fn (fn [ctx] (get-in ctx [:env-observation :state-id]))
   :needs (scenario-needs kind)})

(defn- base-config [kind needs schema]
  {:learn? true :needs needs
   :preferences-fn nil
   :combine {:selection-mode :argmax}
   :efe-opts {:horizon 2 :gamma 0.9
              :costs (vec (repeat (long (action-count kind)) 0.0))
              :beam-width 4}
   :agenda {:max-entries 8 :floor 0.01 :decay-rate 0.02 :aging-rate 0.01
            :aging-cap 2.0 :hysteresis 0.1 :cooldown 2 :ttl 500}
   :grounding (dissoc (grounding-config kind schema) :needs)
   :hierarchy (hierarchy-config)
   :scope-observation-fn
   (fn [ctx] (double-array [(max 0.0 (double (or (:last-reward ctx) 0.0)))]))})

(defn- inference-base [config]
  {:hierarchical-inference
   {:emission {:max-bits-per-state 64 :forget 0.98}
    :max-observe-bits 32 :max-coupling-entries 128
    :diffusion-steps 6 :diffusion-decay 0.85
    :learner {:precision-sweeps 1 :max-sweeps 1
              :dwell-innovation 0.25}
    :learn? (not (boolean (:freeze? config)))}})

(defn- deep-merge [a b]
  (reduce-kv (fn [m k v]
               (if (map? v) (update m k merge v) (assoc m k v)))
             (or a {}) b))

(defn- inference-overrides [config]
  (let [base (inference-base config)
        h1 (if-let [extra (:hinf config)]
             (update base :hierarchical-inference deep-merge extra)
             base)]
    (if (:ablate config)
      (assoc-in h1 [:hierarchical-inference :ablate] (:ablate config))
      h1)))

(defn- loop-config
  "The config of those `loops` that a runtime has only if it is told to."
  [{:keys [action-space descriptor feature-space] :as opts} seed loops]
  (let [width (get-in (engine/call :effective-layout opts descriptor feature-space)
                      [:descriptor :n])
        actions (long (engine/call :joint-action-count action-space))]
    (select-keys {:arbiter {:actions actions :feature-width width :prior-var 0.04
                            :sigma2 0.02 :forget 0.99 :explore :greedy :tau 1.0
                            :seed (+ 1000 (long seed))}
                  :skill {:width width :actions actions :mode :event :horizon 1}
                  :consolidation {:enabled? true}}
                 loops)))

(defn- random-decision [as seed]
  (fn [ctx]
    (let [A (long (engine/call :joint-action-count as))
          a (long (* (max 1 A) (double (unit-rand seed (:step ctx 0) 99))))
          av (engine/call :decode-joint-action as a)]
      {:action a :action-vector av
       :action-sdr (engine/call :encode-action-sdr as av)
       :selection {:method :random-control :action a :chosen a
                   :scores (into {} (for [i (range A)]
                                      [i (/ 1.0 (double A))]))
                   :candidates (vec (range A)) :policy-complexity 0.0}
       :efe {:method :random-control :fallback? true :scores {}}})))

(defn runtime-opts [kind config seed]
  (let [needs (scenario-needs kind)
        flat? (or (true? (:flat-legacy? config))
                  (false? (:factored? config))
                  (false? (get-in config [:runtime-config :factored?])))
        factored? (not flat?)
        schema (scenario-schema kind factored?)
        states (vec (scenario-states kind))
        as (action-space kind)
        space (feature-space)
        desc (descriptor needs)
        actions (long (engine/call :joint-action-count as))
        am (seeded-action-model kind schema states actions seed factored?)
        base {:adapters [(make-adapter)] :env (env-spec kind seed)
              :action-space as :feature-space space :descriptor desc
              :config (base-config kind needs schema)
              :initial (initial-defs {:kind kind :space space :as as
                                      :desc desc :seed seed
                                      :action-model am})
              :factored? factored?}
        opts (merge base (inference-overrides config))
        opts (cond-> opts
               (:loops config)
               (update :config merge (loop-config opts seed (:loops config)))
               (:runtime-config config)
               (update :config merge (:runtime-config config))
               (:hinf config)
               (assoc-in [:config :hierarchical-inference]
                         (deep-merge (get-in opts [:config :hierarchical-inference])
                                     (:hinf config)))
               (:freeze? config)
               (update :config merge {:learn? false}))]
    (if (:random? config)
      (assoc opts
             :collaborators {:decision (random-decision as seed)
                             :learn (fn [_] {:habitual
                                             (get-in opts [:initial :habitual])})})
      opts)))
