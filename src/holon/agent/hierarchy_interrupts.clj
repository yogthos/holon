(ns holon.agent.hierarchy-interrupts
  "Generic hierarchy interrupt and hindsight helpers: shared CUSUM shock
  detector update, duration-bound timeout detection, failed-option model
  updates and unexpected-exit hindsight relabeling."
  (:require [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.semimarkov :as sm]
            [holon.agent.semimarkov-failure :as smf]
            [holon.region.calibration :as calibration]))

(set! *unchecked-math* true)

(defn- shock-inputs [step-data]
  (let [er (:env-result step-data)
        flag? (or (true? (:shock? step-data))
                  (true? (:shock step-data))
                  (true? (:shock? er))
                  (true? (:shock er)))]
    {:flag? flag?
     :residual (if flag?
                 (+ (double calibration/cusum-h) 1.0)
                 (double (or (:shock-residual step-data)
                             (:residual step-data) 0.0)))}))

(defn update-shock
  "Advance shared two-sided CUSUM detector from explicit shock flag/residual;
  returns coordinator with bounded detector state and shock counter."
  [coord step-data]
  (let [s (:shock coord)
        detector (or (:detector s) (calibration/make-cusum))
        {:keys [flag? residual]} (shock-inputs step-data)
        det0 (calibration/cusum-step detector residual)
        det (update det0 :alarms #(vec (take-last 32 (or % []))))
        shock? (or flag? (some? (:last-alarm det)))
        tick (long (or (:tick step-data)
                       (get-in coord [:clock :tick] 0)))
        s1 (assoc s :detector det
                  :cusum-state (max (double (:cp det 0.0))
                                    (double (:cn det 0.0))))]
    (assoc coord :shock
           (if shock?
             (-> s1
                 (assoc :last-shock-tick tick)
                 (update :shock-count (fnil inc 0)))
             s1))))

(defn shock-this-tick? [coord tick]
  (let [t (:last-shock-tick (:shock coord))]
    (and (some? t) (= (long tick) (long t)))))

(defn- duration-upper [level cfg]
  (let [cur (:current level)
        basin (:basin cur)
        oid (:option cur)
        opt (get-in level [:semimarkov :options oid])]
    (when (and basin oid (= :reach (:kind opt)))
      (sm/duration-upper-bound
       (sm/duration-node (:semimarkov level) basin oid)
       (double (:interrupt-quantile cfg 2.0))))))

(defn timeout-info
  "Return {:elapsed n :upper bound} when current option's elapsed sojourn
  exceeds its Gamma-Poisson posterior upper bound; nil otherwise."
  [coord level-index tick]
  (let [level (get-in coord [:levels level-index])
        cur (:current level)
        upper (duration-upper level (:config coord))]
    (when (and upper (:basin cur) (:option cur))
      (let [start (long (:sojourn-start-tick cur 0))
            elapsed (- (long tick) start)]
        (when (> elapsed (long upper))
          {:elapsed elapsed :upper (long upper)})))))

(defn interrupt-damage [cur]
  (max 0.0 (double (or (get-in cur [:accum :damage]) 0.0))))

(defn- reach-targets [model source]
  (vec (keep (fn [[_ opt]]
               (when (and (= source (:source opt)) (= :reach (:kind opt)))
                 (:target opt)))
             (:options model))))

(defn- ensure-reach-option
  "Ensure reach source->target exists when degree capacity allows. At
  max-degree, skip new unexpected-exit targets rather than evicting existing
  learned options; relabeling is left unchanged and the model stays valid."
  [model source target]
  (let [oid (sm/reach-option-id source target)]
    (cond
      (contains? (:options model) oid) model
      (>= (count (sm/available-options model source))
          (long (:max-degree model 8))) model
      :else
      (sm/validate-model
       (sm/set-local-options model source
                             (conj (reach-targets model source) target))))))

(defn apply-interrupt-model
  "Record intended-option failed self-transition, outcome/duration and
  failure/damage stats; returns updated semi-Markov model."
  [level {:keys [basin oid outcome tau damage]}]
  (let [model (:semimarkov level)]
    (if (and basin oid (contains? (:options model) oid))
      (sm/validate-model
       (smf/observe-failed-option
        model {:state basin :oid oid :next-state basin :outcome outcome
               :tau tau :damage (double damage)}))
      model)))

(defn- observe-boundary [model spec failure?]
  (let [{:keys [prev-basin oid next-basin outcome tau damage]} spec]
    (if failure?
      (smf/observe-failed-option
       model {:state prev-basin :oid oid :next-state next-basin
              :outcome outcome :tau tau :damage (double (or damage 0.0))})
      (sm/observe-option model prev-basin oid next-basin outcome tau))))

(defn- relabel-option-id [source next-basin oid]
  (let [rid (sm/reach-option-id source next-basin)]
    (when (not= rid oid) rid)))

(defn- weighted-duration [node tau weight]
  (assoc node
         :shape (+ (double (:shape node))
                   (* (double weight) (- (double tau) 1.0)))
         :rate (+ (double (:rate node)) (double weight))
         :observations (inc (long (:observations node 0)))))

(defn- weighted-observe [model spec]
  (let [{:keys [state oid next-state outcome tau weight]} spec
        m0 (sm/forget-row model state oid (:forget model))
        node (sm/duration-node m0 state oid)
        k [state oid]]
    (-> m0
        (assoc-in [:transition-counts k next-state]
                  (+ (double (get-in m0 [:transition-counts k next-state] 0.0))
                     (double weight)))
        (sm/add-outcome-weight k outcome (double weight))
        (assoc-in [:durations k] (weighted-duration node tau weight))
        (update :observations #(inc (long (or % 0)))))))

(defn- apply-relabel [model spec weight]
  (let [rid (relabel-option-id (:prev-basin spec) (:next-basin spec)
                               (:oid spec))]
    (if (nil? rid)
      [model nil]
      (let [m1 (ensure-reach-option model (:prev-basin spec)
                                    (:next-basin spec))]
        (if (contains? (:options m1) rid)
          [(weighted-observe
            m1 {:state (:prev-basin spec) :oid rid
                :next-state (:next-basin spec) :outcome (:outcome spec)
                :tau (:tau spec) :weight weight})
           rid]
          [model nil])))))

(defn- relabel-update [model spec failure?]
  (let [weight (double (or (:hindsight-weight (:cfg spec)) 1.0))]
    (if (and failure? (> weight 0.0))
      (apply-relabel model spec weight)
      [model nil])))

(defn- apply-portal-update [model spec]
  (if (and (:prev-micro spec) (:prev-basin spec)
           (:next-basin spec)
           (not= (:prev-basin spec) (:next-basin spec)))
    (sm/update-portal model (:prev-basin spec) (:next-basin spec)
                      (:prev-micro spec))
    model))

(defn apply-boundary-model
  "Apply intended option update (decayed transition/outcome/duration), failure
  stats on unexpected exit basin, and separate hindsight relabel update to
  achieved-basin option reach(source->observed basin). A terminal episode
  event with accumulated damage also records failure/damage against the active
  option so terminal hazard/damage signals are learned."
  [level spec]
  (let [model (:semimarkov level)
        oid (:oid spec)
        opt (get-in model [:options oid])]
    (if-not (and opt (contains? (:options model) oid))
      {:model model :failure? false :relabel? false :damage 0.0}
      (let [damage (double (or (:damage spec) 0.0))
            failure? (boolean
                      (or (and (= :reach (:kind opt)) (some? (:target opt))
                               (not= (:target opt) (:next-basin spec)))
                          (and (:terminal? spec) (pos? damage))))
            m0 (observe-boundary model spec failure?)
            [m2 rid] (relabel-update m0 spec failure?)
            m3 (apply-portal-update m2 spec)]
        {:model (sm/validate-model m3)
         :failure? failure?
         :damage (double (or (:damage spec) 0.0))
         :relabel? (some? rid)
         :relabel-option rid}))))

;; --- stage interrupt helpers ------------------------------------------------

(defn interrupt-event [cur spec cause]
  (let [{:keys [level-index basin micro tick duration outcome damage
                elapsed upper]} spec]
    {:tick (long tick) :level (long level-index)
     :kind :option-interrupted :cause cause
     :from-basin basin :to-basin basin
     :from-micro micro :to-micro micro
     :option (:option cur) :target (:target cur)
     :option-kind (:kind cur)
     :duration (long duration) :outcome outcome
     :damage (double damage)
     :reward (double (get-in cur [:accum :reward] 0.0))
     :need-deltas (get-in cur [:accum :need-deltas] {})
     :elapsed (long (or elapsed duration))
     :upper (when upper (long upper))}))

(defn interrupt-level-state [level {:keys [basin oid outcome tau damage]}]
  (let [model (apply-interrupt-model
               level {:basin basin :oid oid :outcome outcome
                      :tau tau :damage damage})]
    (-> level
        (assoc :semimarkov model
               :options (planner/option-records model))
        (update-in [:stats :interrupts] (fnil inc 0))
        (update-in [:stats :ticks] (fnil inc 0)))))

(defn interrupt-spec [msg cur facts]
  (assoc msg :level-index (:level-index facts) :basin (:basin facts)
         :micro (:micro cur) :tick (:tick facts)
         :duration (:tau facts) :outcome (:outcome facts)
         :damage (:damage facts)))

(defn interrupt-facts [coord level-index level ctx]
  (let [cur (:current level)
        tick (long (:tick ctx))]
    {:level-index level-index :basin (:basin cur) :tick tick
     :tau (max 1 (- tick (long (:sojourn-start-tick cur 0))))
     :outcome (levels/encode-outcome level (:accum cur))
     :damage (interrupt-damage cur)}))

(defn finish-interrupt [coord {:keys [level-index level1 cur facts msg]}]
  (let [tick (long (:tick facts))]
    (-> coord
        (assoc-in [:levels level-index] level1)
        (levels/bump-stat :interrupts 1)
        (levels/record-event
         (interrupt-event cur (interrupt-spec msg cur facts) (:cause msg))
         (:ctx msg))
        (levels/set-current-basin {:level-index level-index
                                   :basin (:basin facts)
                                   :micro (:micro cur) :tick tick}))))

(defn interrupt-cause [coord level-index tick]
  (if (shock-this-tick? coord tick)
    {:cause :shock}
    (when-let [info (timeout-info coord level-index tick)]
      {:cause :timeout :elapsed (:elapsed info) :upper (:upper info)})))

(defn interrupt-one [coord idx ctx]
  (let [level (get-in coord [:levels idx])
        cur (:current level)
        basin (:basin cur)
        oid (:option cur)
        tick (long (:tick ctx))]
    (when (and basin oid)
      (when-let [msg (interrupt-cause coord idx tick)]
        (let [facts (interrupt-facts coord idx level ctx)
              level1 (interrupt-level-state level (assoc facts :oid oid))
              msg' (assoc msg :level-index idx :ctx ctx)]
          {:coord (finish-interrupt coord {:level-index idx :level1 level1
                                           :cur cur :facts facts :msg msg'})
           :level-index idx})))))
