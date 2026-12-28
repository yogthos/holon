(ns holon.agent.inference-policy
  "Unified log-linear policy posterior over one decision_fusion step:
  habitual warmup prior, EFE likelihood, the lead of an arbiter's posterior means
  in units of the spread it sees, calibrated
  skill evidence and counterfactual TM scores with pred denominator. Confident
  posteriors can be distilled into habitual weights; the selected action and
  apical prediction are sent back to TM to close the motor error loop."
  (:require [holon.agent.decision :as decision]
            [holon.agent.decision-fusion :as fusion]
            [holon.agent.habitual :as habitual]
            [holon.canonical :as canon]
            [holon.columns.temporal-memory :as tm]))

(set! *unchecked-math* true)

(defn- invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-policy} data))))

(defn- finite-number [label v]
  (when-not (and (number? v) (canon/finite-number? v))
    (invalid! (str label " must be finite") {:field label :value v}))
  (double v))

(defn- nonneg [label v]
  (let [x (finite-number label v)]
    (when (neg? x)
      (invalid! (str label " must be non-negative") {:field label :value v}))
    x))

(defn- action-key [a]
  (let [i (long a)]
    (when-not (and (integer? a) (>= i 0))
      (invalid! "action id must be a non-negative integer" {:action a}))
    i))

(defn- score-map [label raw]
  (when-not (map? raw)
    (invalid! (str label " scores must be a map") {:scores raw}))
  (when (empty? raw)
    (invalid! (str label " scores must not be empty") {:scores raw}))
  (into {}
        (for [[a s] raw
              :let [action (action-key a)
                    v (finite-number label s)]]
          [action v])))

(defn- proposal-raw-scores [proposal]
  (cond
    (not (map? proposal)) proposal
    (map? (:scores proposal)) (:scores proposal)
    (map? (:means proposal)) (:means proposal)
    (map? (:values proposal)) (:values proposal)
    (map? (:probs proposal)) (:probs proposal)
    :else proposal))

(defn arbiter-term-proposal
  "Normalize an arbiter proposal/state into a fusion proposal: prefer posterior
  `:means` over Thompson `:scores`/:values/:probs; compute raw precision relative
  to the candidate's prior total precision over its active feature count (summed
  feature variances are normalized by k*prior-var, never divided by the
  action mean or double-counting prior-var)."
  ([proposal] (arbiter-term-proposal proposal (or (:prior-var proposal) 0.01)))
  ([proposal prior-var]
   (when-not (map? proposal)
     (invalid! "arbiter proposal must be a map" {:arbiter proposal}))
   (let [scores (score-map :arbiter (fusion/arbiter-score-source proposal))
         prior-var (nonneg :prior-var (or prior-var (:prior-var proposal) 0.01))
         rel (fusion/relative-precisions proposal (keys scores) prior-var)]
     (merge {:scores scores :precisions rel :prior-var prior-var
             :source (if (map? (:means proposal)) :means :raw)
             :normalized? true}
            (select-keys proposal [:feature-count :feature-counts])))))

(defn skill-term-proposal
  "Normalize a skill proposal without multiplying scores by their own spread."
  [proposal]
  (when-not (map? proposal)
    (invalid! "skill proposal must be a map" {:skill proposal}))
  (let [scores (score-map :skill (proposal-raw-scores proposal))
        spread (nonneg :skill-spread (get proposal :spread 1.0))]
    {:scores scores
     :spread spread
     :spread-scaled? true}))

(defn tm-term-proposal
  "Read-only counterfactual TM scores over candidate action SDRs using the
  pred-denominator `temporal-memory/score-action-sdrs`."
  ([tm-state action-sdrs] (tm-term-proposal tm-state action-sdrs nil))
  ([tm-state action-sdrs apical-input]
   (when-not (map? tm-state)
     (invalid! "tm-state must be a map" {}))
   (when-not (map? action-sdrs)
     (invalid! "tm action-sdrs must be a map" {:action-sdrs action-sdrs}))
   (let [scores (tm/score-action-sdrs tm-state action-sdrs
                                      (when (some? apical-input)
                                        {:apical-input apical-input}))
         scores (score-map :tm scores)
         action (first (sort-by (fn [a] [(- (double (get scores a))) a])
                                (keys scores)))]
     {:scores scores :action (long action)})))

(defn- prepared-habitual [opts]
  (or (:habitual-proposal opts)
      (when (and (:habitual opts) (:phi opts))
        (habitual/propose (:habitual opts) (:phi opts)
                          (or (:habitual-opts opts) {})))))

(defn- prepared-arbiter [opts]
  (when-let [arb (:arbiter opts)]
    (if (:normalized? arb) arb (arbiter-term-proposal arb (:prior-var opts)))))

(defn- prepared-skill [opts]
  (when-let [sk (:skill opts)]
    (if (:spread-scaled? sk) sk (skill-term-proposal sk))))

(defn- merge-extra [extra tm-prop]
  (cond-> (or extra {})
    tm-prop (assoc :tm-motor tm-prop)))

(defn- merge-log-extra [combine tm-prop tm-weight]
  (let [existing (or (:log-extra-weights combine) {})
        tmw (when tm-prop
              (nonneg :tm-weight
                      (if (some? tm-weight)
                        tm-weight
                        (or (when (contains? existing :tm-motor)
                              (:tm-motor existing))
                            0.25))))]
    (cond-> existing
      tm-prop (assoc :tm-motor (double tmw)))))

(defn- policy-props
  [{:keys [opts hab arb skill tm-prop combine]}]
  (let [log-extra (merge-log-extra combine tm-prop (:tm-weight opts))
        base {:habitual hab :arbiter arb :skill skill
              :habitual-step (long (or (:habitual-step opts)
                                       (:step (:habitual opts)) 0))
              :planning-uncertainty
              (double (or (:planning-uncertainty opts)
                          (:uncertainty (:efe opts) 0.0)))
              :log-extra-weights log-extra}
        extra (merge-extra (:extra-proposals opts) tm-prop)
        merged (merge base combine {:combination-mode :log-linear})]
    (cond-> (assoc merged
                   :action-space (:action-space opts)
                   :log-extra-weights log-extra)
      (seq extra) (assoc :extra-proposals extra))))

(defn policy-posterior
  "Run one log-linear decision_fusion combination over EFE, habitual warmup,
  arbiter, spread-scaled skill and counterfactual TM proposals. Returns the
  combined policy posterior/selection map."
  [opts]
  (when-not (map? opts)
    (invalid! "policy opts must be a map" {}))
  (when-not (map? (:efe opts))
    (invalid! "policy requires :efe selection" {}))
  (let [combine (or (:combine opts) {})
        _ (when (and (contains? combine :combination-mode)
                     (not= :log-linear (:combination-mode combine)))
            (invalid! "policy fusion requires :combination-mode :log-linear"
                      {:combination-mode (:combination-mode combine)}))
        hab (prepared-habitual opts)
        arb (prepared-arbiter opts)
        skill (prepared-skill opts)
        tm-prop (when (and (:tm-state opts) (:tm-action-sdrs opts))
                  (tm-term-proposal (:tm-state opts) (:tm-action-sdrs opts)
                                    (:apical-input opts)))
        props (policy-props {:opts opts :hab hab :arb arb :skill skill
                             :tm-prop tm-prop :combine combine})]
    (decision/combine-proposals (:efe opts) props)))

(defn- selection-margin [selection]
  (if (number? (:margin selection))
    (double (:margin selection))
    (let [vs (vec (sort > (map double (vals (:scores selection)))))]
      (if (<= (count vs) 1) 0.0 (- (double (first vs)) (double (second vs)))))))

(defn distill-target
  "Build the policy-distillation target from the unified policy posterior
  selection, deriving margin and fallback uncertainty for `habitual/distill`."
  [selection opts]
  (let [scores (:scores selection)
        target (assoc selection :action-probs scores :probs scores)]
    (-> target
        (assoc :margin (selection-margin selection))
        (assoc :uncertainty
               (double (or (:uncertainty selection)
                           (:planning-uncertainty selection)
                           (get-in opts [:efe :uncertainty]) 0.0))))))

(defn- tm-close [opts selection]
  (when (and (:tm-state opts) (:tm-action-sdrs opts))
    (let [action (long (:action selection))
          sdr (get (:tm-action-sdrs opts) action)]
      (when (nil? sdr)
        (invalid! "tm-action-sdrs missing selected action" {:action action}))
      (tm/depolarize-step (:tm-state opts)
                          {:action-sdr sdr
                           :apical-input (or (:apical-input opts) [])
                           :learn? (boolean (:tm-learn? opts))}))))

(defn policy-step
  "Compute the unified policy posterior, distill confident posterior mass into
  habitual weights when `:distill` opts are supplied, and send the selected
  action SDR plus apical prediction to TM when :tm-state/:tm-action-sdrs are
  supplied. Returns {:selection :action :policy-posterior :habitual
  :habitual-distilled? :tm-state}."
  [opts]
  (let [selection (policy-posterior opts)
        habit0 (:habitual opts)
        [habit1 distilled?]
        (if (and habit0 (:phi opts) (:distill opts))
          (let [h1 (habitual/distill habit0 (:phi opts)
                                     (distill-target selection opts)
                                     (:distill opts))]
            [h1 (not= h1 habit0)])
          [habit0 false])
        tm1 (tm-close opts selection)]
    (cond-> {:selection selection :action (:action selection)
             :policy-posterior (:scores selection)
             :habitual habit1 :habitual-distilled? distilled?}
      (some? tm1) (assoc :tm-state tm1)
      (nil? tm1) (assoc :tm-state (:tm-state opts)))))
