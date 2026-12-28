(ns holon.agent.inference-control
  "Option-conditioned control channel separated from perceptual empirical
  priors. Builds G_l(c|p) child priors from partition membership and empirical
  counts; projects parent stay/reach goals into V0 by blending target G_l and
  empirical portal exits; diffuses V0 backward with bounded Bellman-max backup
  over empirical transition rows; computes control precision
  Pi_ctrl = Pi*(1-u_plan)*g_safe(shock, floor-proximity, negative recovery
  velocity) preserving reach escape while keeping hard safety vetoes."
  (:require [holon.agent.goals :as goals]
            [holon.agent.graph :as graph]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.calibration :as calibration]))

(set! *unchecked-math* true)

(defn- invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-control} data))))

(defn- nonneg-or [label v default]
  (goals/top-down-number label (if (nil? v) default v)))

(defn- unit-or [label v default]
  (let [x (goals/top-down-number label (if (nil? v) default v))]
    (when (> x 1.0)
      (invalid! (str label " must be in [0,1]") {:field label :value v}))
    x))

(defn- normalized-child-row [members counts]
  (let [members (vec members)
        ws (mapv #(nonneg-or :empirical-count (get counts % 0.0) 0.0) members)
        total (reduce + 0.0 ws)
        n (count members)]
    (cond
      (zero? n) {}
      (pos? total)
      (into {} (map (fn [c w] [c (/ (double w) total)]) members ws))
      :else
      (into {} (map (fn [c] [c (/ 1.0 (double n))]) members)))))

(defn perceptual-prior
  "G_l(c|p): empirical child-basin prior within each parent basin p. `counts`
  maps child basin -> non-negative empirical mass; zero-total parent rows fall
  back to uniform membership."
  ([partition] (perceptual-prior partition {}))
  ([partition counts]
   (when-not (and (map? partition) (map? (:basin->micros partition)))
     (invalid! "partition requires :basin->micros map" {:partition partition}))
   (when-not (map? counts)
     (invalid! "empirical counts must be a map" {:counts counts}))
   (into {}
         (for [[p members] (:basin->micros partition)]
           [p (normalized-child-row members counts)]))))

(defn rows-by-action
  "What was counted under [state action], as {state [{next probability} ..]} with
  a row for each action that was tried there."
  [counts]
  (reduce-kv (fn [rows [state _action] row]
               (let [total (double (reduce + 0.0 (vals row)))]
                 (cond-> rows
                   (pos? total) (update state (fnil conj []) (update-vals row #(/ (double %) total))))))
             {} counts))

(defn empirical-rows
  "Where every option was seen to lead from each of `level`'s basins, see
  `rows-by-action`."
  [level]
  (rows-by-action (get-in level [:semimarkov :transition-counts] {})))

(defn- check-option-basin! [kind G from target]
  (when-not (contains? #{:stay :reach} kind)
    (invalid! "parent option kind must be :stay or :reach" {:kind kind}))
  (when-not (contains? G from)
    (invalid! "current parent basin missing from G"
              {:basin from :parents (keys G)}))
  (when (and (= kind :reach) (nil? target))
    (invalid! "reach option requires :target" {:kind kind}))
  (when (and (= kind :reach) (not (contains? G target)))
    (invalid! "reach target basin missing from G"
              {:target target :parents (keys G)})))

(defn- option-context [parent-level option G opts]
  (when-not (map? parent-level)
    (invalid! "parent-level must be a map" {:parent-level parent-level}))
  (when-not (map? G)
    (invalid! "perceptual prior G must be a map" {:G G}))
  (when-not (map? option)
    (invalid! "parent option must be a map" {:option option}))
  (let [opts (or opts {})
        from (or (:from opts) (get-in parent-level [:current :basin]))
        kind (or (:kind option) :stay)
        target (:target option)]
    (check-option-basin! kind G from target)
    {:from from :kind kind :target target
     :target-weight (nonneg-or :target-weight (:target-weight opts) 1.0)
     :portal-weight (nonneg-or :portal-weight (:portal-weight opts) 0.5)
     :portal-probs (:portal-probs opts)}))

(defn- reach-subgoal [parent-level G {:keys [from target target-weight
                                             portal-weight portal-probs]}]
  (let [g-target (get G target)
        portal (or portal-probs
                   (sm/portal-probs (:semimarkov parent-level) from target))
        children (canon/sort-canonical (concat (keys g-target) (keys portal)))]
    (into {}
          (keep (fn [c]
                  (let [v (+ (* target-weight (double (get g-target c 0.0)))
                             (* portal-weight (double (get portal c 0.0))))]
                    (when (pos? v) [c v]))))
          children)))

(defn subgoal-seed
  "Level-l subgoal seed V0 from a selected parent option. Stay uses
  G_l(c|p); reach p->p' blends target-weight*G_l(c|p') with portal-weight*
  empirical portal-exit distribution P_portal(c|p,p') over child basins."
  [parent-level option G opts]
  (let [{:keys [from kind] :as ctx} (option-context parent-level option G opts)]
    (if (= kind :stay) (into {} (get G from))
        (reach-subgoal parent-level G ctx))))

(defn diffuse-subgoal
  "Backward-diffuse subgoal seed `V0` over `rows` with bounded Bellman-max
  backup (delegates to holon.agent.graph/diffuse-potential)."
  [V0 rows opts]
  (when-not (map? V0)
    (invalid! "V0 must be a map" {:V0 V0}))
  (when-not (map? rows)
    (invalid! "transition rows must be a map" {:rows rows}))
  (graph/diffuse-potential rows V0 opts))

(defn- recovery-velocity-of [ctx]
  (let [raw (if (contains? ctx :recovery-velocity)
              (:recovery-velocity ctx)
              (let [vs (keep (fn [need]
                               (when (map? need)
                                 (or (:recovery-velocity need) (:velocity need))))
                             (vals (get-in ctx [:drive-features :needs] {})))]
                (if (seq vs)
                  (/ (reduce + 0.0 (map double vs)) (double (count vs)))
                  0.0)))]
    (when-not (and (number? raw) (canon/finite-number? raw))
      (invalid! "recovery-velocity must be finite"
                {:recovery-velocity raw}))
    (double raw)))

(defn- safe-config [ctx]
  (let [cfg (or (:config ctx) {})
        td (or (:top-down cfg) {})
        shock-gate (unit-or :shock-gate
                                (or (:shock-gate td) (:shock-gate cfg))
                                0.05)
        neg-weight (nonneg-or :negative-recovery-weight
                                  (or (:negative-recovery-weight td)
                                      (:negative-recovery-weight cfg))
                                  1.0)]
    {:top-down td :shock-gate shock-gate :neg-weight neg-weight}))

(defn- attenuation-opts [ctx top-down rv drive-features]
  (merge top-down
         {:precision-raw 1.0
          :drive-features drive-features
          :uncertainty (double (or (:uncertainty ctx) 0.0))
          :surprise (double (or (:surprise ctx) (:uncertainty ctx) 0.0))
          :velocity rv}
         (select-keys ctx [:floor-proximity :urgency :surprise
                           :total-drive :escape-drive-floor :critical-drive
                           :floor-cap :urgency-scale :surprise-scale])
         (when (contains? ctx :option-kind)
           {:option-kind (:option-kind ctx)})))

(def ^:private region-calibration-key (keyword "region" "calibration"))

(defn- hierarchy-shock? [ctx]
  (let [h (:hierarchy ctx)
        s (:shock h)
        tick (get-in h [:clock :tick])
        lst (:last-shock-tick s)]
    (boolean (or (some? (get-in s [:detector :last-alarm]))
                 (and (some? lst) (or (nil? tick) (= (long lst) (long tick))))))))

(defn- threat-flags [ctx]
  {:calibration-shock? (goals/region-shock? ctx)
   :hier? (hierarchy-shock? ctx)
   :cusum? (or (some? (:shock-alarm ctx))
               (some? (get-in ctx [:cusum :last-alarm])))
   :explicit? (boolean (:shock? ctx))
   :damage (nonneg-or :damage (or (:damage ctx) (:damage-event ctx)) 0.0)})

(defn- threat-severity [ctx flags cfg]
  (let [dmg (:damage flags)
        scale (max 1.0e-12
                   (nonneg-or :damage-shock-scale
                              (or (:damage-shock-scale cfg)
                                  (get-in cfg [:top-down :damage-shock-scale]))
                              1.0))
        dmg-sev (if (pos? dmg) (min 1.0 (/ dmg scale)) 0.0)
        exp-sev (if (contains? ctx :shock-severity)
                  (unit-or :shock-severity (:shock-severity ctx) 0.0)
                  0.0)]
    (max exp-sev dmg-sev)))

(defn- threat-sources [flags]
  (vec (cond-> []
         (:explicit? flags) (conj :explicit)
         (:calibration-shock? flags) (conj region-calibration-key)
         (:hier? flags) (conj :hierarchy-shock)
         (:cusum? flags) (conj :cusum)
         (pos? (:damage flags)) (conj :damage))))

(defn assess-threat
  "Collect shock/damage evidence from region calibration regimes/CUSUM,
  hierarchy interrupt detector alarms, explicit CUSUM/no-shock flags and
  damage events into {:shock? :shock-severity :sources}."
  [ctx]
  (let [cfg (or (:config ctx) {})
        flags (threat-flags ctx)
        sev (threat-severity ctx flags cfg)
        sources (threat-sources flags)]
    {:shock? (boolean (or (:explicit? flags) (:calibration-shock? flags) (:hier? flags)
                          (:cusum? flags) (pos? (:damage flags))))
     :shock-severity sev
     :sources sources}))

(defn- shock-factor [shock? shock-gate severity]
  (if shock? (* shock-gate (- 1.0 (double severity))) 1.0))

(defn- recovery-factor [rv neg-weight]
  (if (neg? rv) (max 0.0 (- 1.0 (* neg-weight (- rv)))) 1.0))

(defn control-precision
  "Compute control precision Pi_ctrl = Pi*(1-u_plan)*g_safe. g_safe combines
  the canonical top-down safety gate (floor-proximity, urgency, surprise,
  drive, with reach escape floor) with shock attenuation and a negative
  recovery-velocity penalty. Hard floor/urgency/surprise vetoes remain zero."
  [ctx]
  (let [ctx (or ctx {})
        pi (nonneg-or :pi (:pi ctx) 1.0)
        u (unit-or :u-plan (:u-plan ctx) 0.0)
        {:keys [top-down shock-gate neg-weight]} (safe-config ctx)
        drive-features (or (:drive-features ctx) {:needs {} :total-drive 0.0})
        rv (double (recovery-velocity-of ctx))
        threat (assess-threat ctx)
        att (goals/attenuate-top-down-precision
             (attenuation-opts ctx top-down rv drive-features))
        sg (shock-factor (:shock? threat) shock-gate
                         (:shock-severity threat))
        rg (recovery-factor rv neg-weight)
        g-safe (* (double (:gate att)) sg rg)
        precision (* pi (- 1.0 u) g-safe)]
    {:precision precision :pi pi :u-plan u :g-safe g-safe
     :base-gate (double (:gate att)) :shock-gate sg
     :recovery-gate rg :option-kind (:option-kind ctx)
     :attenuation att :threat threat :shock? (:shock? threat)}))

(defn efe-goal-opts
  "Convert a goal potential V and control precision into EFE rollout options
  (:state-prior map over state indices, :state-prior-precision)."
  ([V precision] (efe-goal-opts V precision {}))
  ([V precision {:keys [state-index-fn]}]
   (when-not (map? V)
     (invalid! "goal potential V must be a map" {:V V}))
   (let [prec (nonneg-or :precision precision 0.0)
         idx-fn (or state-index-fn identity)
         prior (into {}
                     (keep (fn [[k v]]
                             (let [pot (nonneg-or :goal-potential v 0.0)
                                   i (idx-fn k)]
                               (when (some? i)
                                 [(long i) pot]))))
                     V)]
     {:state-prior prior :state-prior-precision prec})))
