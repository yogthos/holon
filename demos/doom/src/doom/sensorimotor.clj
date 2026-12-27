(ns doom.sensorimotor
  "Doom adapter for the generic holon.sensorimotor.runtime closed loop.

  All Doom-specific mapping stays here: structured classified observations
  become a small 4x4 salience/needs frame for the generic tiled visual
  sensory adapter, scenario action groups become a shared multi-group
  action-space, scenario needs feed goals/drive features, and sidecar
  environment callbacks mirror the runtime env contract. The engine remains
  domain-free."
  (:require [doom.actions :as actions]
            [doom.env :as denv]
            [holon.agent.env :as env-api]
            [holon.agent.features :as features]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as grounding]
            [holon.agent.habitual :as habitual]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.region.belief :as belief]
            [holon.region.decision :as region-decision]
            [holon.region.state :as rst]
            [holon.scope.runtime :as srt]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensory :as sensory]
            [holon.sensory.visual :as visual]))

(set! *unchecked-math* true)

(def frame-width 4)
(def frame-height 4)
(def frame-length 16)
(def tm-columns 16)
(def tm-cells-per-column 1)
(def model-states 4)
(def outcome-events
  [:kill :hit :damage-taken :health-pickup :ammo-pickup
   :shot :enemy-sighted :enemy-lost :death])

(defn clamp01 ^double [^double x]
  (max 0.0 (min 1.0 x)))

(defn frame-for
  "Doom classified observation -> 4x4 numeric frame in [0,1] for the generic
  visual adapter. Columns 0..2 encode entity salience by sector; column 3
  carries normalized health, ammo, threat and aim-alignment scalars."
  [obs]
  (let [items (:items obs {})
        sc (:scalars obs {})
        base (reduce (fn [g [_ it]]
                       (let [sector (:sector it :center)
                             dist (:distance it :far)
                             x ({:left 0 :center 1 :right 2} sector 1)
                             y ({:near 0 :mid 1 :far 2} dist 2)
                             idx (+ (* (long y) 4) (long x))
                             sal (clamp01 (double (:salience it 0.0)))]
                         (update g idx #(clamp01 (+ (double %) sal)))))
                     (vec (repeat frame-length 0.0))
                     items)
        health (clamp01 (/ (double (:health sc 100.0)) 100.0))
        ammo (clamp01 (/ (double (:ammo-frac sc 0.0)) 1.5))
        threat (clamp01 (/ (double (:threat sc 0.0)) 4.0))
        aim (clamp01 (- 1.0 (double (:aim-error sc 1.0))))]
    (assoc base 3 health 7 ammo 11 threat 15 aim)))

(defn state-id-for [obs]
  (or (:phase obs) :explore))

(defn state-index-for [obs]
  (case (state-id-for obs)
    :explore 0 :combat 1 :retreat 2 0))

(defn entity-id-for [obs]
  (if (pos? (long (get-in obs [:scalars :threat] 0)))
    :col:1
    :col:0))

(defn- model-tm-columns [model]
  (long (or (:tm-columns model) (:columns model) tm-columns)))

(defn- model-sp-columns [model]
  (long (or (:sp-columns model) (:columns model) tm-columns)))

(defn- model-cells [model]
  (long (or (:cells-per-column model) tm-cells-per-column)))

(defn adapter-opts
  "Tiled visual adapter options; optional model :grid/:buckets/:active-bits
  default to the pre-registered 4x4 frame tiling."
  ([] (adapter-opts {}))
  ([{:keys [grid buckets active-bits]}]
   {:width frame-width :height frame-height
    :grid (or grid [2 2]) :buckets (or buckets 4)
    :active-bits (or active-bits 2) :event-threshold 1.0}))

(defn adapters
  ([] (adapters {}))
  ([model] [{:id :frame :adapter (visual/adapter (adapter-opts model))}]))

(defn probe-observation
  ([] (probe-observation {}))
  ([model] (second (sensory/pipeline-observe
                    (sensory/make-pipeline (adapters model))
                    {:frame (vec (repeat frame-length 0.0))}))))

(defn space
  ([] (space {}))
  ([model] (features/make-space
            (sensory/observation->feature-blocks (probe-observation model)))))

(defn action-groups [scenario]
  (actions/make-groups (:action-groups scenario)))

(defn action-space [scenario]
  (sm/action-space (mapv (fn [g] {:id (:id g) :actions (:actions g)})
                        (action-groups scenario))))

(defn descriptor
  ([needs] (descriptor needs {}))
  ([needs model]
   (let [width (* (model-tm-columns model) (model-cells model))]
     (sm/feature-space-descriptor
      (vec (concat [{:id :htm :width width :modality :htm}
                    {:id :region :width 8 :modality :region}]
                   (goals/drive-block-descriptors needs)))))))

(defn outcome-schema [needs]
  (grounding/make-outcome-schema (vec needs) outcome-events
                                 {:factored? true :threshold 0.05}))

(defn- need-good-sign [need h]
  (let [sp (double (:setpoint need 0.0))
        [lo hi] (let [[a b] (or (:range need) [sp sp])]
                  [(min (double a) (double b)) (max (double a) (double b))])
        h (double h)]
    (cond
      (< h lo) 1.0
      (> h hi) -1.0
      (> sp (/ (+ lo hi) 2.0)) 1.0
      :else -1.0)))

(defn- log-softmax [utils beta]
  (let [logits (mapv #(* (double beta) (double %)) utils)
        mx (reduce max 0.0 logits)
        z (reduce + 0.0 (map #(Math/exp (- (double %) mx)) logits))
        logz (Math/log (if (pos? z) z 1.0))]
    (mapv #(- (double %) mx logz) logits)))

(defn- need-bin-utility [{:keys [need bin h shaping base]}]
  (let [dir-u (if need (* shaping bin (need-good-sign need h)) 0.0)]
    (if (or (zero? base) (< (* base dir-u) 0.0)) dir-u base)))

(defn- outcome-utility [{:keys [by-id values event-utilities shaping]} e base]
  (cond
    (:event e)
    (+ (double base) (double (get event-utilities (:event e) 0.0)))
    (and (:need e) (not (zero? shaping))
         (not (zero? (double (:bin e)))))
    (need-bin-utility {:need (get by-id (:need e)) :bin (double (:bin e))
                       :h (double (get values (:need e) 0.0))
                       :shaping shaping :base (double base)})
    :else (double base)))

(defn- factored-pref-map
  [{:keys [schema needs values event-utilities shaping beta]}]
  (let [by-id (into {} (map (fn [n] [(:id n) n]) needs))
        ur (grounding/outcome-utilities schema needs values)]
    (into {}
          (for [m (:modalities schema)
                :let [mid (:id m)
                      u (get ur mid)
                      utils (case (:source m)
                              :need (mapv (fn [o base]
                                           (need-bin-utility
                                            {:need (get by-id (:need m))
                                             :bin (double (:bin o 0))
                                             :h (double (get values (:need m) 0.0))
                                             :shaping shaping :base (double base)}))
                                          (:outcomes m) u)
                              :event (let [eu (double (get event-utilities (:event m) 0.0))]
                                       (mapv (fn [o base]
                                               (+ (double base)
                                                  (if (= :count (:type m))
                                                    (* (double (or (:count o 0))) eu)
                                                    (if (zero? (long (or (:value o 0)))) 0.0 eu))))
                                             (:outcomes m) u))
                              (mapv double u))]]
            [mid (log-softmax utils beta)]))))

(defn utility-preferences-fn
  "Build an opt-in adapter preferences-fn over the grounding outcome schema.
  Base utility comes from grounding/outcome-utilities (drive reduction).
  Event entries add :event-utilities, and zero-utility in-range need bins add
  directional shaping toward the need setpoint (:need-shaping). Utilities are
  softmaxed with :beta and returned as log-preferences (flat vector or factored
  modality map)."
  [{:keys [event-utilities need-shaping beta]
    :or {event-utilities {} need-shaping 0.0 beta 1.0}}]
  (let [event-utilities (into {}
                               (map (fn [[k v]] [(keyword k) (double v)]))
                               event-utilities)
        shaping (double need-shaping)
        beta (double beta)]
    (fn [ctx]
      (when-let [schema (:outcome-schema ctx)]
        (let [needs (vec (or (get-in ctx [:config :needs]) []))
              values (or (:next-need-values ctx) (:need-values ctx) {})]
          (if (grounding/factored-schema? schema)
            (factored-pref-map {:schema schema :needs needs :values values
                                :event-utilities event-utilities
                                :shaping shaping :beta beta})
            (let [by-id (into {} (map (fn [n] [(:id n) n]) needs))
                  base (grounding/outcome-utilities schema needs values)
                  uctx {:by-id by-id :values values
                        :event-utilities event-utilities :shaping shaping}]
              (log-softmax (mapv #(outcome-utility uctx %1 %2)
                                 (:entries schema) base)
                           beta))))))))

(defn normalized-scalars [obs]
  (let [sc (:scalars obs {})]
    [(clamp01 (/ (double (:health sc 100.0)) 100.0))
     (clamp01 (/ (double (:ammo-frac sc 0.0)) 1.5))
     (clamp01 (/ (double (:threat sc 0.0)) 4.0))
     (clamp01 (/ (double (:aim-error sc 0.0)) 1.0))]))

(defn prediction-error [before-obs after-obs]
  (let [a (normalized-scalars before-obs)
        b (normalized-scalars after-obs)]
    (if (and (seq a) (seq b))
      (clamp01 (/ (reduce + 0.0 (map (fn [x y] (Math/abs (- (double x) (double y)))) a b))
                  (double (count a))))
      0.0)))

(defn outcome-signals [needs before-values after-values]
  (into {}
        (for [need needs
              :let [id (:id need)
                    before (double (goals/drive need (double (get before-values id 0.0))))
                    after (double (goals/drive need (double (get after-values id 0.0))))]]
          [id (max 0.0 (- before after))])))

(defn sidecar-session
  "Sidecar-backed env session matching the runtime env callback contract.
  Evaluation closes it with :close! after the scenario/seed run."
  [scenario seed]
  (let [side (denv/sidecar-env (assoc scenario :seed seed :teacher? false))]
    {:scenario scenario
     :seed seed
     :reset! (fn [] (env-api/reset-env side))
     :step! (fn [action-vector]
              (let [res (env-api/step-env side action-vector)]
                {:observation (:observation res)
                 :reward (double (:reward res 0.0))
                 :raw-reward (double (or (get-in res [:info :raw-reward])
                                         (:reward res 0.0)))
                 :done? (boolean (:done? res))
                 :feedback (double (:feedback res 0.0))
                 :events (get-in res [:observation :events] #{})
                 :info (:info res)}))
     :close! (fn [] (denv/close-env! side))}))

(defn env-spec
  "Runtime env map contract over a session (:reset! :step!). The runtime env
  state carries episode bookkeeping and the last raw reward; the external
  session owns the simulator process."
  [scenario session]
  (let [needs (vec (:needs scenario))
        max-steps (long (or (:max-steps scenario) 200))
        latest (atom nil)
        observation-of (fn [obs]
                         {:inputs {:frame (frame-for obs)}
                          :needs (:need-values obs {})
                          :need-values (:need-values obs {})
                          :curiosity-key (state-id-for obs)
                          :entity (entity-id-for obs)
                          :attention {:focus []}})]
    {:initial {:episode-start? true :step 0 :state-id :explore
               :entity :col:0 :raw-reward 0.0 :episode-raw-reward 0.0}
     :observe
     (fn [env-map]
       (let [obs (if (:episode-start? env-map)
                   (let [o ((:reset! session))]
                     (reset! latest o)
                     o)
                   @latest)]
         (when-not obs
           (throw (ex-info "doom sensorimotor observe before session reset" {})))
         (observation-of obs)))
     :step
     (fn [env-map {:keys [action action-vector]}]
       (let [before-obs @latest
             before-values (:need-values before-obs {})
             before-drives (goals/drives needs before-values)
             res ((:step! session) (vec action-vector))
             obs2 (:observation res)
             after-values (:need-values obs2 {})
             after-drives (goals/drives needs after-values)
             reward (double (:reward res 0.0))
             raw-reward (double (:raw-reward res reward))
             feedback (double (:feedback res 0.0))
             step' (inc (long (:step env-map 0)))
             terminal? (boolean (:done? res))
             truncated? (and (not terminal?) (>= step' max-steps))
             drive-red (double (goals/goal-reward needs before-values after-values))
             outcome-sigs (outcome-signals needs before-values after-values)
             deltas (into {} (for [n needs
                                   :let [id (:id n)]]
                               [id (- (double (get after-values id 0.0))
                                      (double (get before-values id 0.0)))]))
             events (:events res)
             pe (prediction-error before-obs obs2)
             state-id (state-id-for obs2)
             entity (entity-id-for obs2)
             episode-raw (+ (double (:episode-raw-reward env-map 0.0)) raw-reward)]
         (reset! latest obs2)
         {:env (assoc env-map
                      :episode-start? false :step step' :state-id state-id
                      :entity entity :raw-reward raw-reward
                      :episode-raw-reward episode-raw)
          :reward reward
          :terminal? terminal?
          :truncated? truncated?
          :final-observation (when (and obs2 (or terminal? truncated?))
                               (observation-of obs2))
          :need-values after-values
          :need-deltas deltas
          :drive-reduction drive-red
          :feedback feedback
          :signals {:drive-reduction drive-red :env-reward reward
                    :feedback feedback}
          :outcome-signals outcome-sigs
          :outcome-goals outcome-sigs
          :events events
          :prediction-error pe
          :outcome raw-reward
          :transition {:action action :reward reward}}))}))

(defn- probe-features [space frame model]
  (let [[_ obs] (sensory/pipeline-observe
                 (sensory/make-pipeline (adapters model))
                 {:frame frame})
        sm-obs (sm/encode-observation obs {:attention {:focus []}})]
    (vec (sensory/observation->features (:sensory sm-obs) space))))

(defn- initial-regions [{:keys [scenario space as needs outcomes model]}]
  (let [groups (action-groups scenario)
        a-count (long (sm/joint-action-count as))
        frame-a (vec (for [i (range frame-length)]
                       (if (even? i) 0.15 0.85)))
        frame-b (vec (for [i (range frame-length)]
                       (if (even? i) 0.75 0.25)))
        cols-a (probe-features space frame-a model)
        cols-b (probe-features space frame-b model)
        cnt {:channel-id :reward :type :count :K 1
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:lo 0 :hi :inf}]}
        bin {:channel-id :seen :type :binary :K 2
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:outcome 0} {:outcome 1}]}]
    {:groups groups
     :regions
     (rst/make-state
      {:seed 101
       :initial-columns [{:id :col:0 :atom :frame-a :slice (vec cols-a)}
                         {:id :col:1 :atom :frame-b :slice (vec cols-b)}]
       :initial-regions
       [{:id :region:0 :members [:col:0 :col:1]
         :channels {:reward cnt :seen bin}}]
       :action-model (belief/make-action-model
                      {:actions a-count :states model-states
                       :outcome-schema outcomes
                       :prior 1.0 :forget 0.99})})}))

(defn- initial-htm [model as seed]
  (tm/sequence-memory
   {:column-count (model-tm-columns model)
    :cells-per-column (model-cells model)
    :min-threshold 4 :activation-threshold 4
    :reduced-basal-threshold 4 :sample-size 4
    :initial-permanence 0.5 :connected-permanence 0.6
    :permanence-increment 0.1 :permanence-decrement 0.02
    :basal-predicted-segment-decrement 0.05
    :apical-input-size 0 :action-input-size (:n as)
    :seed (+ 42 (long seed))}))

(defn- initial-sp [model space]
  (sp/make-sp
   (merge {:column-dimensions [(model-sp-columns model)]
           :input-size (:n space)
           :activation-level (double (or (:sp-activation-level model) 0.25))
           :ff-potential-radius 1.0 :ff-init-frac 0.5
           :proximal {:stimulus-threshold 2 :learn-threshold 2}}
          (:sp-opts model))))

(defn- initial-states [{:keys [scenario seed space as desc needs outcomes model]}]
  (let [{:keys [regions]} (initial-regions
                           {:scenario scenario :space space :as as
                            :needs needs :outcomes outcomes :model model})
        groups (action-groups scenario)
        a-count (long (sm/joint-action-count as))
        scope-opts {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
        lat-cfg {:channels 1 :decays [0.5 0.93] :forget 0.98
                 :level-discount 0.95 :prior-weight 1.0
                 :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                         :parent-same 0.05 :parent-cross 0.002
                         :neighbor-same 0.08 :neighbor-cross 0.001}
                 :scale-split [0.6 0.4] :max-branching 0.95
                 :action-count a-count :action-forget 0.9 :action-prior-weight 1.0}
        habitual-opts (merge {:actions a-count :n-inputs (:n desc)
                              :alpha 0.2 :eta 0.2 :gamma 0.9 :lambda 0.9
                              :epsilon 0.05}
                             (:habitual-opts model))]
    {:groups groups
     :initial
     {:htm (initial-htm model as seed)
      :spatial-pooler (initial-sp model space)
      :scope (srt/make-runtime scope-opts lat-cfg)
      :regions regions
      :decision {:head (region-decision/make-head
                        {:option-values (vec (repeat a-count 0.0))})
                 :selection nil :efe nil :action nil}
      :habitual (habitual/make-habitual habitual-opts)}}))

(defn runtime-config [scenario as needs]
  (let [a-count (long (sm/joint-action-count as))]
    {:learn? true
     :needs needs
     :grounding {:max-active model-states :threshold 0.05 :beta 1.0
                 :events outcome-events}
     :agenda {:max-entries 16 :floor 0.01 :decay-rate 0.02
              :aging-rate 0.01 :aging-cap 2.0 :hysteresis 0.1
              :cooldown 2 :ttl 500}
     :efe-opts {:horizon 2 :gamma 0.9 :costs (vec (repeat a-count 0.0))
                :beam-width 4}
     :combine {}
     :scope-observation-fn
     (fn [ctx] (double-array [(max 0.0 (double (or (:last-reward ctx) 0.0)))]))
     :regions-event-fn
     (fn [ctx]
       (let [eid (get-in ctx [:env-observation :entity] :col:0)
             r (double (or (:last-reward ctx) 0.0))]
         {:observations [{:entity-id eid :features (vec (:features ctx))
                          :value 1.0}]
          :channels {:reward (max 0.0 r) :seen (if (>= r 0.0) 1 0)}}))}))

(defn- apply-model-config [cfg model]
  (cond-> cfg
    (:efe-opts model) (update :efe-opts merge (:efe-opts model))
    (:combine model) (update :combine merge (:combine model))
    (:preferences model)
    (assoc :preferences-fn (utility-preferences-fn (:preferences model)))))

(defn runtime-opts
  "Build runtime options for one Doom scenario and session. Optional :model
  overrides bounded model-size knobs (visual grid/buckets/active-bits, SP/TM
  columns and cells, SP activation, EFE/combine and habitual opts); absent
  keys keep the pre-registered defaults."
  [scenario session {:keys [seed model] :or {seed 1}}]
  (let [model (or model {})
        needs (vec (:needs scenario))
        as (action-space scenario)
        space (space model)
        desc (descriptor needs model)
        outcomes (outcome-schema needs)
        {:keys [initial]} (initial-states
                           {:scenario scenario :seed seed :space space
                            :as as :desc desc :needs needs
                            :outcomes outcomes :model model})
        cfg (apply-model-config (runtime-config scenario as needs) model)]
    {:adapters (adapters model)
     :env (env-spec scenario session)
     :action-space as
     :feature-space space
     :descriptor desc
     :config cfg
     :initial initial}))

(defn make-runtime
  "Construct a closed-loop sensorimotor runtime for a Doom scenario/session."
  ([scenario session] (make-runtime scenario session {}))
  ([scenario session opts]
   (rt/make-runtime (runtime-opts scenario session opts))))
