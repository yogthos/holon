(ns holon.agent.decision
  "Expected Free Energy decision-head integration and EFE/habitual/arbiter
  proposal combination over one shared action-space action. Kept outside the
  frozen holon.region namespace boundary."
  (:require [holon.agent.decision-fusion :as fusion]
            [holon.agent.efe :as efe]
            [holon.agent.habitual :as habitual]
            [holon.numeric :as numeric]
            [holon.rng :as rng]
            [holon.sensorimotor :as sm]))

;; --- Expected Free Energy decision integration ------------------------------

(defn select-action
  "Run recursive EFE action selection over an action-conditioned belief model.
  See holon.region.efe/select-action for options/return shape."
  [action-model opts]
  (efe/select-action action-model opts))

(defn counterfactual-scores
  "Counterfactual candidate action EFE scores over an action model."
  [action-model opts]
  (efe/counterfactual-scores action-model opts))

(defn plan
  "Read-only planning helper: run EFE rollout and return {:head :selection}."
  [head action-model opts]
  {:head head
   :selection (efe/select-action action-model opts)})

(defn- selection-confidence [selection visits]
  (let [scores (vals (:scores selection))
        ordered (vec (sort > (map double scores)))
        best (double (or (first ordered) 0.0))
        second (double (or (second ordered) best))
        margin (Math/abs (- best second))
        m (/ margin (+ 1.0 margin))
        v (long visits)]
    (* m (/ (double v) (+ 1.0 (double v))))))

(defn apply-efe
  "Update a decision head with an EFE selection: stores the full rollout under
  :efe (scored candidates, traces, selected action), advances visits and
  last-event, refreshes confidence from the selected score margin, and updates
  :option-values when option count matches the candidate action count.
  Archived heads are returned unchanged; schema identity is preserved."
  [head selection t]
  (if (:archived? head)
    head
    (let [visits (inc (long (:visits head 0)))
          t (long t)
          scores (:scores selection)
          action-count (count scores)
          ov (:option-values head)
          ordered-actions (vec (sort (keys scores)))
          target-values (mapv (fn [a] (double (get scores a 0.0))) ordered-actions)
          nv (if (= (count ov) action-count)
               target-values
               ov)
          conf (selection-confidence selection visits)
          base (if (= 8 (count head))
                 {:schema-version (:schema-version head)
                  :schema (:schema head)
                  :schema-hash (:schema-hash head)
                  :option-values nv
                  :visits visits
                  :confidence (double conf)
                  :last-event t
                  :archived? (:archived? head)}
                 (assoc head :option-values nv :visits visits
                        :confidence (double conf) :last-event t))]
      (assoc base :efe selection))))

(defn- checked-proposal-entry [label k v]
  (when-not (and (integer? k) (>= (long k) 0)
                 (number? v) (== (double v) (double v))
                 (< (Math/abs (double v)) Double/POSITIVE_INFINITY))
    (throw (ex-info "proposal scores must map non-negative action ids to finite numbers"
                    {:error :invalid-decision-proposal
                     :proposal label :action k :value v})))
  [(long k) (double v)])

(defn- proposal-score-map [label proposal]
  (when proposal
    (let [raw (cond
                (map? (:scores proposal)) (:scores proposal)
                (map? (:means proposal)) (:means proposal)
                (map? (:values proposal)) (:values proposal)
                (map? (:probs proposal)) (:probs proposal)
                (map? proposal) proposal
                (sequential? proposal) (zipmap (range) proposal)
                :else (throw (ex-info (str "invalid " label " proposal")
                                      {:error :invalid-decision-proposal
                                       :proposal proposal})))
          entries (vec (for [[k v] raw]
                         (checked-proposal-entry label k v)))]
      (when (empty? entries)
        (throw (ex-info "proposal has no action scores"
                        {:error :invalid-decision-proposal :proposal label})))
      (into {} entries))))

(defn- proposal-temperature [temps label]
  (let [raw (cond
              (map? temps) (get temps label 1.0)
              (some? temps) temps
              :else 1.0)
        t (double raw)]
    (when-not (and (number? raw) (== t t) (pos? t)
                   (< (Math/abs t) Double/POSITIVE_INFINITY))
      (throw (ex-info "proposal temperature must be positive finite"
                      {:error :invalid-decision-proposal
                       :label label :temperature raw})))
    t))

(defn- temperature-distribution
  "Temperature-scaled softmax over raw proposal scores. Preserves confidence
  margins (tiny score noise stays near uniform; strong margins stay sharp);
  no min-max amplification."
  [score-map actions temperature]
  (when score-map
    (let [vals (mapv (fn [a] (double (get score-map a 0.0))) actions)
          n (count actions)
          t (double temperature)
          z (double-array n)]
      (dotimes [i n] (aset z i (/ (double (nth vals i)) t)))
      (let [probs (if (pos? n) (vec (numeric/softmax-region n z)) [])]
        (into {} (map (fn [a p] [a (double p)]) actions probs))))))

(defn score-probabilities
  "Temperature-1 softmax distribution map over action indices for a raw score vector."
  [scores]
  (let [actions (vec (range (count scores)))
        score-map (into {} (map-indexed (fn [a s] [(long a) (double s)]) scores))]
    (temperature-distribution score-map actions 1.0)))

(defn- extra-slot-scores [props]
  (into {}
        (for [[slot proposal] (:extra-proposals props)]
          (let [k (fusion/slot-key slot)]
            (when (contains? (set fusion/base-slots) k)
              (throw (ex-info "extra proposal slot collides with base slot"
                              {:error :invalid-decision-proposal :slot slot})))
            [k (proposal-score-map k proposal)]))))

(defn- proposal-scores [efe-selection props]
  (let [base (cond-> {}
               efe-selection
               (assoc :efe (proposal-score-map :efe (:scores efe-selection)))
               (:habitual props)
               (assoc :habitual (proposal-score-map :habitual (:habitual props)))
               (:arbiter props)
               (assoc :arbiter (proposal-score-map :arbiter (:arbiter props)))
               (:skill props)
               (assoc :skill (proposal-score-map :skill (:skill props))))
        scores (merge base (extra-slot-scores props))]
    (when-not (some some? (vals scores))
      (throw (ex-info "combine-proposals needs at least one proposal"
                      {:error :invalid-decision-proposal})))
    scores))

(defn- proposal-actions [scores]
  (vec (sort (distinct (mapcat (fn [[_ m]] (when m (keys m))) scores)))))

(defn- tempered
  "The scores of each slot over its temperature. What is drawn goes by these, and
  so does what is told of each slot."
  [scores temps]
  (into {}
        (for [[slot sm] scores :let [t (proposal-temperature temps slot)]]
          [slot (when sm (update-vals sm #(/ (double %) t)))])))

(defn- project-proposal-map [m scores]
  (let [extra (select-keys m (fusion/extra-slot-keys scores))
        keep (fn [k] (if (or (contains? scores k) (contains? m k))
                       (contains? m k)
                       false))]
    (cond-> (into {} (for [k [:efe :habitual :arbiter :skill]
                           :when (keep k)]
                       [k (get m k)]))
      (seq extra) (merge extra))))

(defn- selection-mode [props]
  (let [mode (or (:selection-mode props)
                 (:action-selection-mode props)
                 (when (:sample-action? props) :sample)
                 :sample)]
    (when-not (contains? #{:argmax :sample} mode)
      (throw (ex-info "decision :selection-mode must be :argmax or :sample"
                      {:error :invalid-decision-proposal
                       :selection-mode mode})))
    mode))

(defn- sample-combined [actions combined props]
  (let [rng (or (:rng props)
                (rng/make-rng
                 (long (or (:rng-state props) (:seed props) 42))))
        probs (mapv #(max 0.0 (double (get combined % 0.0))) actions)
        total (reduce + 0.0 probs)
        probs (if (pos? total)
                (mapv #(/ (double %) total) probs)
                (vec (repeat (count actions) (/ 1.0 (double (count actions))))))
        u (rng/next-double! rng)
        n (count probs)]
    (loop [i 0 acc 0.0]
      (let [v (+ acc (double (nth probs i)))]
        (if (or (< u v) (= i (dec n)))
          [(long (nth actions i)) (long (rng/state rng))]
          (recur (inc i) v))))))

(defn- choose-combined [actions combined mode props]
  (if (= :sample mode)
    (sample-combined actions combined props)
    (let [arg (reduce (fn [best-entry a]
                        (let [s (double (get combined a 0.0))]
                          (if (> s (double (second best-entry)))
                            [a s] best-entry)))
                      [(first actions) (double (get combined (first actions) 0.0))]
                      (rest actions))]
      [(long (first arg)) nil])))

(defn- base-selection
  [{:keys [mode scores source-scores dists weights pu planning-mode temps
           actions chosen rng-state extra]}]
  (cond-> (merge
           {:method :efe-habitual-arbiter-combination
            :action chosen
            :chosen chosen
            :selection-mode mode
            :scores scores
            :proposal-scores (project-proposal-map source-scores source-scores)
            :proposal-distributions (project-proposal-map dists source-scores)
            :weights (project-proposal-map weights source-scores)
            :planning-uncertainty pu
            :planning-mode planning-mode
            :proposal-temperature temps
            :candidates actions}
           extra)
    (some? rng-state) (assoc :rng-state rng-state)))

(defn- attach-action-space [base actions chosen action-space]
  (if (nil? action-space)
    base
    (let [expected (long (sm/joint-action-count action-space))]
      (when-not (and (map? action-space) (= (count actions) expected))
        (throw (ex-info "decision action-space joint action count mismatch"
                        {:error :invalid-decision-proposal
                         :actions (count actions)
                         :space-actions expected})))
      (let [acts (sm/decode-joint-action action-space chosen)]
        (assoc base
               :action-vector acts
               :action-sdr (sm/encode-action-sdr action-space acts))))))

(defn- log-linear-base
  [{:keys [settings props actions scores tempered dists pu temps] :as ctx}]
  (let [logits (fusion/log-linear-logits (assoc ctx :scores tempered))
        combined (temperature-distribution logits actions 1.0)
        mode (selection-mode props)
        [chosen rng] (choose-combined actions combined mode props)
        extra {:combination-mode :log-linear
               :planning-precision (fusion/efe-precision settings)
               :policy-complexity (fusion/policy-complexity
                                  combined (:habitual dists) (:pfloor settings))}
        base (base-selection {:mode mode :scores combined :source-scores scores
                              :dists dists
                              :weights (fusion/log-linear-weights settings props scores)
                              :pu pu :planning-mode :precision-weighted
                              :temps temps :actions actions :chosen chosen
                              :rng-state rng :extra extra})]
    {:base base :chosen chosen}))

(defn- combine-log-linear [efe-selection props]
  (let [settings (fusion/log-settings props)
        scores (proposal-scores efe-selection props)
        actions (proposal-actions scores)
        temps (:proposal-temperature props 1.0)
        tempered (tempered scores temps)
        dists (update-vals tempered #(temperature-distribution % actions 1.0))
        pu (fusion/checked-number "planning uncertainty"
                                  (:planning-uncertainty props)
                                  (:uncertainty efe-selection 0.0)
                                  (fn [x] (and (<= 0.0 x) (<= x 1.0))))
        out (log-linear-base {:settings settings :props props :actions actions
                              :scores scores :tempered tempered :dists dists :pu pu :temps temps})]
    (attach-action-space (:base out) actions (:chosen out)
                         (:action-space props))))

(defn combine-proposals
  "Combine an EFE selection with optional habitual actor-critic, Bayesian
  arbiter, skill and generic :extra-proposals slots over candidate action ids
  through the unified log-linear precision-weighted policy posterior. Uses
  explicit log-space keys: :log-habitual-weight, :log-habitual-warmup,
  :log-efe-precision, :log-efe-temperature,
  :log-arbiter-precision, :log-skill-weight, :log-prob-floor and
  :log-extra-weights; :proposal-temperature, one for all or {slot t}, divides
  the scores of a slot before anything else is done with them; EFE :scores (-total-efe, higher better) update the
  habitual prior scaled by the EFE precision, with resulting
  KL(combined||habit) reported as :policy-complexity. All proposals are
  normalized first (bare maps/vectors, :scores/:means/:values/:probs);
  arbiter and skill terms read those normalized maps, preferring arbiter
  Thompson :scores over :means and weighting by absolute posterior precision
  so overall precision scale is preserved. Supports :selection-mode :sample
  with :rng-state/:seed or :rng, and attaches shared :action-vector/:action-sdr
  when :action-space matches the candidate count."
  [efe-selection props]
  (let [mode (:combination-mode props)]
    (when-not (or (nil? mode) (= :log-linear mode))
      (throw (ex-info "decision :combination-mode must be :log-linear"
                      {:error :invalid-decision-proposal
                       :combination-mode mode})))
    (combine-log-linear efe-selection props)))

(defn- habitual-propose-opts [opts]
  (merge {:explore? true}
         (or (:habitual-opts opts) {})
         (when (contains? opts :habitual-explore?)
           {:explore? (boolean (:habitual-explore? opts))})))

(defn- advance-habitual-state [habitual proposal]
  (if (and habitual proposal (:rng-state proposal))
    (assoc habitual :rng-state (long (:rng-state proposal)))
    habitual))

(defn- decide-arbiter [{:keys [arbiter arbiter-features]}]
  (when arbiter
    (when-not arbiter-features
      (throw (ex-info "decision/decide :arbiter requires :arbiter-features"
                      {:error :invalid-decision})))
    (habitual/arbiter-proposal arbiter arbiter-features)))

(defn- relative-arbiter
  "An arbiter proposal with its precisions relative to its prior, which one that
  is :normalized? has already."
  [proposal]
  (if (or (nil? proposal) (:normalized? proposal))
    proposal
    (let [scores (proposal-score-map :arbiter proposal)]
      {:scores scores
       :precisions (fusion/relative-precisions proposal (keys scores) (:prior-var proposal))})))

(defn- combine-decide-opts
  [{:keys [opts sel proposals hab-state]}]
  (let [base {:habitual (:habitual proposals)
              :arbiter (relative-arbiter (:arbiter proposals))
              :skill (:skill proposals)
              :habitual-step (long (or (:step hab-state) 0))
              :planning-uncertainty (:uncertainty sel)
              :action-space (:action-space (:efe-opts opts))}]
    (cond-> (merge base (:combine opts))
      (some? (:extra-proposals opts))
      (assoc :extra-proposals (:extra-proposals opts)))))

(defn- decide-result
  [{:keys [head sel hab-proposal sk-proposal arb' arb-proposal
           combined hab-state opts]}]
  (cond-> {:head head
           :efe sel
           :habitual hab-proposal
           :skill sk-proposal
           :skill-proposal sk-proposal
           :arbiter arb'
           :arbiter-proposal arb-proposal
           :selection combined
           :action (:action combined)
           :action-vector (:action-vector combined)
           :action-sdr (:action-sdr combined)
           :habitual-state hab-state}
    (some? (:extra-proposals opts))
    (assoc :extra-proposals (:extra-proposals opts))))

(defn decide
  "Closed-loop decision step over one shared action space. Runs recursive EFE
  planning on `:action-model`, optional fast habitual actor proposal over
  `:phi` (the features the habit goes by), optional Bayesian arbiter selection
  over `:arbiter-features`, and optional generic `:extra-proposals` slots,
  then combines real scored candidates through the log-linear policy
  posterior (`:combine` merged with EFE :uncertainty; habitual-step is
  forwarded for warmup). The arbiter counts by how much surer it is than its
  prior, as in `inference-policy/policy-posterior`. A precomputed normalized
  :arbiter-proposal is used directly and :arbiter-state is forwarded without
  reselection. Returns {:head head' :efe selection :habitual proposal-or-nil
  :arbiter arb' :arbiter-proposal proposal-or-nil :selection combined
  :action chosen}; the updated decision head stores the EFE rollout and updated
  option values."
  [{:keys [head action-model efe-opts habitual phi arbiter
           arbiter-state arbiter-proposal skill skill-proposal combine t] :as opts}]
  (when-not (map? opts)
    (throw (ex-info "decision/decide requires a map" {:error :invalid-decision})))
  (when-not action-model
    (throw (ex-info "decision/decide requires :action-model"
                    {:error :invalid-decision})))
  (let [t (long (or t 0))
        sel (efe/select-action action-model efe-opts)
        hab-proposal (when habitual
                       (habitual/propose habitual phi
                                         (habitual-propose-opts opts)))
        hab-state (advance-habitual-state habitual hab-proposal)
        arb-result (when (and (nil? arbiter-proposal) arbiter)
                     (decide-arbiter opts))
        arb' (or arbiter-state (when arb-result (first arb-result)))
        arb-proposal (or arbiter-proposal (when arb-result (second arb-result)))
        sk-proposal (or skill-proposal skill)
        combine-opts (combine-decide-opts
                      {:opts opts :sel sel :hab-state hab-state
                       :proposals {:habitual hab-proposal :arbiter arb-proposal
                                   :skill sk-proposal}})
        combined (combine-proposals sel combine-opts)
        head' (if (contains? opts :head)
                (apply-efe head sel t)
                head)]
    (decide-result {:head head' :sel sel :hab-proposal hab-proposal
                    :sk-proposal sk-proposal :arb' arb' :arb-proposal arb-proposal
                    :combined combined :hab-state hab-state :opts opts})))
