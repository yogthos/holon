(ns holon.agent.efe
  "Recursive Expected Free Energy decision rollout over a short 2-5 step
  horizon for action-conditioned region belief models.

  Immediate EFE follows the contract risk + ambiguity decomposition:
    pragmatic-cost = -E_Q[ln P_g(o)] = -expected-utility(q_o, beta*C)
    info-gain = I(s;o) = H(Q(o)) - E_{Q(s)}[H(P(o|s))]
    EFE = risk + ambiguity = pragmatic-cost - info-gain
  with risk = KL(Q(o) || P_g(o)) and ambiguity = E_{Q(s)}[H(P(o|s))].
  Action costs are added to the policy rollout objective. Rollouts are
  recursive over the transition model P(s'|s,a) with discount gamma and
  return scored counterfactual candidate actions plus the selected action.
  Default-off opt-in namespace; all inputs/outputs are EDN-safe values."
  (:require [holon.agent.efe-extensions :as ext]
            [holon.agent.efe-math :as math]
            [holon.agent.efe-reactive :as reactive]
            [holon.agent.preference :as preference]
            [holon.numeric :as numeric]
            [holon.region.belief :as belief]
            [holon.sensorimotor :as sm]))

(set! *unchecked-math* true)

(def min-horizon math/min-horizon)
(def max-horizon math/max-horizon)
(def default-horizon math/default-horizon)
(def default-gamma math/default-gamma)
(def default-beta math/default-beta)
(def default-planning-temperature math/default-planning-temperature)
(def default-beam-width math/default-beam-width)
(def default-parameter-novelty-weight math/default-parameter-novelty-weight)
(def default-transition-novelty-weight math/default-transition-novelty-weight)

(def preference-distribution math/preference-distribution)
(def dirichlet-parameter-novelty math/dirichlet-parameter-novelty)

(defn- prepared-legacy-extras [model A S]
  {:schema-version 1
   :outcomes (long (:outcomes model))
   :outcome-likelihoods (vec (for [a (range A)]
                               (belief/action-outcome-likelihood model a)))
   :parameter-novelty
   (vec (for [a (range A)]
          (vec (for [s (range S)] (math/dirichlet-row-novelty model a s))))) })

(defn- factored-likelihoods [model A mods]
  (let [by-action (mapv #(belief/action-outcome-likelihood model %) (range A))]
    (into {}
          (for [m mods
                :let [mid (:id m)]]
            [mid (mapv #(get % mid) by-action)]))))

(defn- factored-novelty [model A S mods]
  (into {}
        (for [m mods
              :let [mid (:id m)]]
          [mid (vec (for [a (range A)]
                      (vec (for [s (range S)]
                             (math/modality-dirichlet-row-novelty model mid a s)))))])))

(defn- prepared-factored-extras [model A S]
  (let [mods (:modalities model)]
    {:schema-version 2 :mode :factored :modalities mods
     :modality-outcome-likelihoods (factored-likelihoods model A mods)
     :parameter-novelty (factored-novelty model A S mods)}))

(defn- build-prepared-model [model]
  (belief/validate-action-model model)
  (let [A (long (:actions model))
        S (long (:states model))
        common {:actions A :states S
                :observations (long (:observations model 0))
                :transition-matrices
                (vec (for [a (range A)]
                       (belief/action-transition-matrix model a)))
                :transition-novelty
                (vec (for [a (range A)]
                       (vec (for [s (range S)]
                              (math/transition-dirichlet-row-novelty model a s)))))}]
    (if (belief/factored-action-model? model)
      (merge common (prepared-factored-extras model A S))
      (merge common (prepared-legacy-extras model A S)))))

(defn prepare-model
  "Precompute transition matrices, outcome likelihood rows and Dirichlet
  parameter-novelty rows once for an action model so rollouts do not rebuild
  them at every node. Cached on the model's prepared-cache metadata and
  refreshed incrementally by update-prepared-cache after row updates."
  [model]
  (let [holder (belief/prepared-cache-holder model)
        cached (when holder @holder)]
    (if (some? cached)
      cached
      (let [prep (build-prepared-model model)]
        (when holder (vreset! holder prep))
        prep))))

(defn- update-common-row [prep model a s]
  (-> prep
      (assoc-in [:transition-matrices a s]
                (vec (belief/transition-probs model a s)))
      (assoc-in [:transition-novelty a s]
                (math/transition-dirichlet-row-novelty model a s))
      (assoc :observations (long (:observations model 0)))))

(defn- update-legacy-rows [prep model a s]
  (-> prep
      (assoc-in [:outcome-likelihoods a s]
                (vec (belief/outcome-probs model a s)))
      (assoc-in [:parameter-novelty a s]
                (math/dirichlet-row-novelty model a s))))

(defn- update-factored-rows [prep model a s]
  (reduce (fn [p m]
            (let [mid (:id m)]
              (-> p
                  (assoc-in [:modality-outcome-likelihoods mid a s]
                            (vec (belief/modality-outcome-probs model mid a s)))
                  (assoc-in [:parameter-novelty mid a s]
                            (math/modality-dirichlet-row-novelty model mid a s)))))
          prep (:modalities prep)))

(defn update-prepared-cache
  "Incrementally refresh a cached prepared model after one action-model row
  update, sharing unaffected action matrices and state rows."
  [ctx]
  (let [{:keys [model prep action state]} ctx
        a (long action) s (long state)
        prep' (update-common-row prep model a s)
        prep'' (if (belief/factored-action-model? model)
                 (update-factored-rows prep' model a s)
                 (update-legacy-rows prep' model a s))]
    (belief/with-prepared-cache model prep'')))

(defn step-efe
  "One-step EFE terms for `action` under current state belief. Options:
  :preferences (log-preference vector or factored modality->vector map),
  :modality-weights, :preferences-fn/:modality-preferences-fns dynamic
  providers, :depth, :beta, :risk-weight, :info-gain-weight,
  :parameter-novelty-weight, :cost-weight, :intrinsic-weight (default 1.0),
  :costs, :action-space. Returns {:action :terms {...} ...}; factored models
  also report :modality-terms additive per-modality contributions."
  [model action state-belief preferences opts]
  (math/step-efe-prepared (prepare-model model)
                          {:action action :state-belief state-belief
                           :preferences preferences :opts opts}))

(defn- validate-horizon ^long [h]
  (when-not (and (integer? h) (<= (long min-horizon) (long h) (long max-horizon)))
    (throw (ex-info "EFE :horizon must be an integer in [2,5]"
                    {:error :invalid-efe-input :horizon h})))
  (long h))

(defn- validate-beam-width ^long [w]
  (when-not (and (integer? w) (pos? (long w)))
    (throw (ex-info "EFE :beam-width must be a positive integer"
                    {:error :invalid-efe-input :beam-width w})))
  (long w))

(defn- best-beam-result [beam evaluated]
  (let [best (reduce (fn [bp p]
                       (if (< (double (:total p)) (double (:total bp)))
                         p bp))
                     (first beam) (rest beam))]
    {:total (double (:total best))
     :sequence (:sequence best)
     :steps (:steps best)
     :evaluated evaluated}))

(defn- ordered-beam [nodes ^long beam-width]
  (let [ordered (sort-by (fn [p]
                           [(:total p)
                            (mapv #(long (:action %)) (:steps p))])
                         nodes)]
    (vec (take beam-width ordered))))

(defn- rollout-scalars [opts]
  (let [horizon (validate-horizon (or (:horizon opts) default-horizon))
        gamma (double (or (:gamma opts) default-gamma))
        temp (double (or (:planning-temperature opts) default-planning-temperature))
        beam-width (validate-beam-width (or (:beam-width opts) default-beam-width))]
    (when-not (and (math/finite-number? gamma) (<= 0.0 gamma 1.0))
      (throw (ex-info "EFE :gamma must be in [0,1]"
                      {:error :invalid-efe-input :gamma gamma})))
    (when-not (and (math/finite-number? temp) (pos? temp))
      (throw (ex-info "EFE :planning-temperature must be positive"
                      {:error :invalid-efe-input :planning-temperature temp})))
    {:horizon horizon :gamma gamma :temp temp :beam-width beam-width}))

(defn- checked-actions [kind xs A]
  (let [acts (vec (sort (distinct (map long xs))))]
    (when (empty? acts)
      (throw (ex-info (str "EFE requires at least one " (name kind) " action")
                      {:error :invalid-efe-input :kind kind})))
    (doseq [a acts]
      (when-not (and (>= (long a) 0) (< (long a) (long A)))
        (throw (ex-info (str "EFE " (name kind) " action out of range")
                        {:error :invalid-efe-input :kind kind
                         :action a :actions A}))))
    acts))

(defn- initial-belief [opts S]
  (cond
    (contains? opts :state)
    (let [s (long (:state opts))]
      (when-not (and (>= s 0) (< s (long S)))
        (throw (ex-info "EFE :state out of range"
                        {:error :invalid-efe-input :state s :states S})))
      (mapv #(if (= (long %) s) 1.0 0.0) (range (long S))))
    (contains? opts :state-belief)
    (math/check-vector :state-belief (:state-belief opts) S)
    :else (vec (repeat (long S) (/ 1.0 (double S))))))

(defn- rollout-preferences [model opts]
  (cond
    (contains? opts :preferences)
    (math/validate-preferences model (:preferences opts))
    (math/dynamic-preferences? opts) nil
    :else (math/validate-preferences model nil)))

(defn- rollout-setup [model opts]
  (let [A (long (:actions model))
        S (long (:states model))
        factored? (belief/factored-action-model? model)
        O (when-not factored? (long (:outcomes model)))
        {:keys [horizon gamma temp beam-width]} (rollout-scalars opts)
        prefs (rollout-preferences model opts)
        actions (checked-actions :candidate (or (:actions opts) (range A)) A)
        cont-actions (checked-actions :continuation
                                      (or (:continuation-actions opts) (range A)) A)
        b (initial-belief opts S)]
    {:A A :S S :O O :horizon horizon :gamma gamma :temp temp
     :beam-width beam-width :prefs prefs :actions actions
     :cont-actions cont-actions :b b}))

(defn- beam-step-result [ctx path a step]
  (let [eff (double (get-in step [:terms :total-efe]))]
    (if (:duration? ctx)
      (let [d (double (:discount path))]
        {:state (:next-state-belief step)
         :total (+ (double (:total path)) (* d eff))
         :discount (* d (double (get-in step [:terms :duration-discount])))
         :sequence (conj (:sequence path) a)
         :steps (conj (:steps path) step)})
      {:state (:next-state-belief step)
       :total (+ (double (:total path))
                 (* (double (:gamma-pow ctx)) eff))
       :sequence (conj (:sequence path) a)
       :steps (conj (:steps path) step)})))

(defn- step-options [ctx depth]
  (assoc (dissoc (:opts ctx) :intrinsic-bonus :root-action-durations)
         :depth (long depth) :horizon (:horizon ctx) :gamma (:gamma ctx)))

(defn- continuation-step [ctx action state depth]
  (math/step-efe-prepared
   (:prep ctx)
   {:action action :state-belief state :preferences (:prefs ctx)
    :opts (step-options ctx depth)}))

(defn- expand-beam [ctx beam depth gamma-pow]
  (vec
   (for [path beam a (:cont-actions ctx)
         :let [step (continuation-step ctx a (:state path) (inc (long depth)))]]
     (beam-step-result (assoc ctx :gamma-pow gamma-pow) path a step))))

(defn- initial-beam [ctx b]
  (if (:duration? ctx)
    [{:state b :total 0.0 :sequence [] :steps []
      :discount (double (:initial-discount ctx))}]
    [{:state b :total 0.0 :sequence [] :steps []}]))

(defn- beam-best-continuation
  "Beam search for the minimum cumulative total-EFE continuation sequence
  over `remaining` option steps. Continuation options strip the root
  :intrinsic-bonus and :root-action-durations; duration-aware mode discounts
  each step by the accumulated per-action duration-discount product."
  [ctx b remaining]
  (if (<= (long remaining) 0)
    {:total 0.0 :sequence [] :steps [] :evaluated 0}
    (loop [depth 0 beam (initial-beam ctx b) gamma-pow 1.0 evaluated 0]
      (if (= (long depth) (long remaining))
        (best-beam-result beam evaluated)
        (let [nodes (expand-beam ctx beam depth gamma-pow)
              beam' (ordered-beam nodes (:beam-width ctx))]
          (recur (inc (long depth)) beam'
                 (* gamma-pow (double (:gamma ctx)))
                 (+ (long evaluated) (count nodes))))))))

(defn- renormalize-branches [branches]
  (let [total (reduce + 0.0 (map :probability branches))]
    (if (pos? total)
      (mapv (fn [branch]
              (update branch :probability #(/ (double %) total)))
            branches)
      [])))

(defn- reactive-step-discount [ctx step]
  (if (:duration? ctx)
    (double (:duration-discount step))
    (double (:gamma ctx))))

(defn- expand-reactive-level [ctx paths remaining depth next-id evaluated]
  (let [candidates (vec
                    (for [path paths
                          action (:cont-actions ctx)
                          :let [step (continuation-step ctx action (:state path) depth)
                                _ (vswap! evaluated inc)]]
                      {:id (:id path) :path path :action action :step step
                       :branches []}))
        selected (vec (take (long (:beam-width ctx))
                            (sort-by (fn [node]
                                       [(+ (double (:rank (:path node) 0.0))
                                           (double (get-in node [:step :terms :total-efe])))
                                        (long (:action node)) (long (:id node))])
                                     candidates)))
        expanded (if (<= (long remaining) 1)
                   selected
                   (mapv
                    (fn [node]
                      (let [{:keys [branches mass]}
                            (reactive/observation-branches
                             (:prep ctx) (:action node)
                             (get-in node [:step :next-state-belief]) (:opts ctx))
                            children (mapv
                                      (fn [branch]
                                        (let [id (long @next-id)]
                                          (vswap! next-id inc)
                                          (assoc branch :id id :options []
                                                 :state (:state-belief branch)
                                                 :rank (+ (double (:rank (:path node) 0.0))
                                                          (double (get-in node [:step :terms :total-efe]))))))
                                      branches)]
                        (assoc node :branches children :observation-mass mass)))
                    selected))
        by-parent (group-by :id expanded)]
    (vec
     (keep (fn [path]
             (let [options (vec (get by-parent (:id path) []))]
               (when (seq options)
                 (assoc path :options options))))
           paths))))

(defn- reactive-option-evaluation [ctx node child-values]
  (let [step (:step node)
        action (:action node)
        immediate (double (get-in step [:terms :total-efe]))
        branches (renormalize-branches
                  (mapv (fn [branch]
                          (assoc branch :policy
                                 (get child-values (:id branch)
                                      {:action nil :value 0.0 :sequence [] :steps []})))
                        (:branches node)))
        expected (reduce + 0.0
                         (map (fn [branch]
                                (* (double (:probability branch))
                                   (double (get-in branch [:policy :value]))))
                              branches))
        primary (first branches)]
    {:action action
     :value (+ immediate (* (reactive-step-discount ctx step) expected))
     :sequence (into [action] (get-in primary [:policy :sequence] []))
     :steps (into [step] (get-in primary [:policy :steps] []))
     :branches branches
     :observation-mass (double (:observation-mass node 1.0))}))

(defn- reactive-level-evaluation [ctx paths child-values]
  (into {}
        (for [path paths
              :let [best (first
                          (sort-by (fn [option]
                                     [(double (:value option)) (:sequence option)])
                                   (mapv #(reactive-option-evaluation
                                           ctx % child-values)
                                         (:options path))))]]
          [(:id path)
           (or best {:action nil :value 0.0 :sequence [] :steps [] :branches []
                     :observation-mass 1.0})])))

(defn- reactive-tree-evaluation [ctx levels]
  (reduce (fn [values paths]
            (merge values (reactive-level-evaluation ctx paths values)))
          {} (reverse levels)))

(defn- reactive-best-continuation
  [ctx action state remaining depth]
  (if (<= (long remaining) 0)
    {:total 0.0 :sequence [] :steps [] :branches [] :evaluated 0}
    (let [evaluated (volatile! 0)
          next-id (volatile! 0)
          {:keys [branches mass]} (reactive/observation-branches
                                   (:prep ctx) action state (:opts ctx))
          initial (mapv (fn [branch]
                          (let [id (long @next-id)]
                            (vswap! next-id inc)
                            (assoc branch :id id :options []
                                   :state (:state-belief branch) :rank 0.0)))
                        branches)
          levels (loop [paths initial level remaining node-depth depth result []]
                   (let [parents (expand-reactive-level
                                  ctx paths level node-depth next-id evaluated)
                         result (conj result parents)]
                     (if (<= (long level) 1)
                       result
                       (recur (vec (mapcat (fn [parent]
                                             (mapcat :branches (:options parent)))
                                           parents))
                              (dec (long level)) (inc (long node-depth)) result))))
          values (reactive-tree-evaluation ctx levels)
          results (renormalize-branches
                   (mapv (fn [path]
                           (let [policy (get values (:id path))]
                             (assoc path :action (:action policy)
                                    :value (:value policy) :policy policy
                                    :sequence (:sequence policy) :steps (:steps policy))))
                         (first levels)))
          primary (first results)
          expected (reduce + 0.0
                           (map (fn [branch]
                                  (* (double (:probability branch))
                                     (double (:value branch))))
                                results))]
      {:total (* (double (:initial-discount ctx)) expected)
       :sequence (vec (:sequence primary)) :steps (vec (:steps primary))
       :branches results :observation-mass mass :evaluated @evaluated})))

(defn- step-terms-projection [st]
  (select-keys (:terms st)
               [:expected-utility :pragmatic-cost :risk :ambiguity :info-gain
                :parameter-novelty :outcome-novelty :transition-novelty
                :outcome-novelty-weight :transition-novelty-weight :cost :efe :total-efe
                :expected-duration :duration-discount :duration-cost
                :top-down :state-prior-scalar :anti-dwell]))

(defn- trace-entry [st dur?]
  (cond-> {:action (:action st) :terms (:terms st)
           :state-belief (:state-belief st)
           :next-state-belief (:next-state-belief st)
           :outcome-dist (:outcome-dist st)}
    dur? (assoc :duration (:duration st)
                :duration-discount (:duration-discount st))))

(defn- build-candidate [ctx a step cont]
  (let [dur? (:duration? ctx)
        gamma (double (:gamma ctx))
        stotal (double (get-in step [:terms :total-efe]))
        ctotal (double (:total cont))
        total (if dur? (+ stotal ctotal)
                  (+ stotal (* gamma ctotal)))
        all-steps (into [step] (:steps cont))
        sequence (into [a] (:sequence cont))]
    [a {:action a :efe total :score (- total)
        :terms (get-in step [:terms])
        :step-terms (mapv step-terms-projection all-steps)
        :continuation sequence
        :method (:method step)
        :fallback? (boolean (or (:fallback? step)
                                (some #(:fallback? %) (:steps cont))))
        :step-methods (mapv #(:method %) all-steps)
        :rollout-depth (count sequence)
        :evaluated-steps (inc (long (:evaluated cont)))
        :trace (mapv #(trace-entry % dur?) all-steps)}]))

(defn- chosen-candidate [ordered-scores]
  (reduce (fn [best entry]
            (if (> (double (get-in entry [1 :score]))
                   (double (get-in best [1 :score])))
              entry best))
          (first ordered-scores) (rest ordered-scores)))

(defn- rollout-softmax [total-efes temp]
  (let [n (count total-efes)
        arr (double-array (mapv #(/ (- (double %)) (double temp)) total-efes))]
    [(vec (numeric/softmax-region n arr)) n]))

(defn- rollout-final [ctx candidates]
  (let [ordered (vec (sort-by (fn [[a _]] (long a)) candidates))
        chosen-entry (chosen-candidate ordered)
        chosen (long (first chosen-entry))
        total-efes (mapv (fn [[a _]] (double (get-in candidates [a :efe]))) ordered)
        sorted-efes (vec (sort total-efes))
        margin (if (<= (count sorted-efes) 1)
                 0.0
                 (- (double (second sorted-efes)) (double (first sorted-efes))))
        [probs n] (rollout-softmax total-efes (:temp ctx))
        entropy (preference/entropy probs)
        uncertainty (if (<= n 1)
                      0.0
                      (max 0.0 (min 1.0 (/ entropy (Math/log (double n))))))]
    {:ordered ordered :chosen chosen :margin margin :entropy entropy
     :uncertainty uncertainty :probs probs}))

(defn- rollout-ctx [model opts setup]
  (assoc setup :prep (prepare-model model) :opts opts
               :evaluated (volatile! 0)
               :reactive? (boolean (:reactive? opts))
               :duration? (ext/duration-opts? opts)))

(defn- root-step [ctx a]
  (let [opts (cond-> (assoc (:opts ctx) :depth 0
                            :horizon (:horizon ctx) :gamma (:gamma ctx))
               (contains? (:opts ctx) :root-action-durations)
               (assoc :action-durations (:root-action-durations (:opts ctx))))]
    (math/step-efe-prepared
     (:prep ctx)
     {:action a :state-belief (:b ctx) :preferences (:prefs ctx)
      :opts opts})))

(defn- outlook-candidate
  "Score an action by what the map of the current frame says. It replaces the
  continuation of the state table, and also the first step if the map knows
  where the action leads."
  [ctx a]
  (let [{:keys [here actions]} (:outlook (:opts ctx))
        {mapped :step ahead :ahead} (get actions a)
        step (cond-> (root-step ctx a)
               mapped (merge (select-keys mapped [:terms :outcome-dist :method :fallback?])))]
    (vswap! (:evaluated ctx) inc)
    (build-candidate ctx a step {:total (or ahead here) :steps [] :sequence [] :evaluated 0})))

(defn- table-candidate [ctx a]
  (let [step (root-step ctx a)
        cont-ctx {:prep (:prep ctx)
                  :cont-actions (:cont-actions ctx)
                  :prefs (:prefs ctx) :opts (:opts ctx)
                  :gamma (:gamma ctx) :beam-width (:beam-width ctx)
                  :duration? (:duration? ctx)
                  :initial-discount (if (:duration? ctx)
                                      (:duration-discount step)
                                      1.0)}
        remaining (dec (long (:horizon ctx)))
        cont (if (:reactive? ctx)
               (reactive-best-continuation cont-ctx a (:next-state-belief step)
                                           remaining 1)
               (beam-best-continuation cont-ctx (:next-state-belief step) remaining))
        _ (vswap! (:evaluated ctx) + (inc (long (:evaluated cont))))
        candidate (build-candidate ctx a step cont)]
    (if (:reactive? ctx)
      (update candidate 1 assoc :policy cont)
      candidate)))

(defn- rollout-candidate [ctx a]
  (if (and (:outlook (:opts ctx)) (not (:duration? ctx)))
    (outlook-candidate ctx a)
    (table-candidate ctx a)))

(defn- rollout-result [ctx setup candidates]
  (let [fin (rollout-final ctx candidates)
        ordered (:ordered fin)]
    {:method (cond (and (:outlook (:opts ctx)) (not (:duration? ctx))) :frame-efe-sweep
                   (:reactive? ctx) :reactive-efe-rollout
                   :else :recursive-efe-rollout)
     :fallback? (boolean (some #(get-in % [1 :fallback?]) ordered))
     :step-methods (vec (sort (distinct (mapcat #(get-in % [1 :step-methods]) ordered))))
     :horizon (:horizon setup) :beam-width (:beam-width setup)
     :evaluated-steps @(:evaluated ctx)
     :gamma (:gamma setup)
     :preferences (:prefs setup)
     :state-belief (:b setup)
     :candidate-scores candidates
     :scores (into {} (map (fn [[a v]] [a (:score v)]) ordered))
     :efes (into {} (map (fn [[a v]] [a (:efe v)]) ordered))
     :chosen (:chosen fin) :action (:chosen fin)
     :margin (:margin fin)
     :entropy (:entropy fin)
     :uncertainty (:uncertainty fin)
     :action-probs (into {} (map (fn [a p] [a p]) (:actions setup) (:probs fin)))}))

(defn rollout
  "Recursive/beam EFE action rollout. Options: :state or :state-belief,
  :actions, :continuation-actions, :horizon (2..5), :gamma, :preferences
  (legacy vector or factored modality->vector map), :modality-weights,
  :preferences-fn/:modality-preferences-fns dynamic per-depth/state providers,
  :beta, :costs, :cost-weight, :risk-weight, :info-gain-weight,
  :parameter-novelty-weight, :intrinsic-weight, :intrinsic-bonus,
  :planning-temperature, :beam-width, :reactive? (default false: plan over
  observation-conditioned branches, see issue #24), :outlook (what the map of
  the current frame says, from frame-plan/outlook), optional :action-durations,
  :duration-discount-mode, :duration-cost-mode, :duration-cost-weight and
  :state-prior/:state-prior-precision. Returns scored candidates, chosen
  action, traces, entropy-based :uncertainty, score margin, :beam-width and
  :evaluated-steps."
  [model opts]
  (let [setup (rollout-setup model opts)
        ctx (rollout-ctx model opts setup)
        candidates (into {}
                         (for [a (:actions setup)]
                           (rollout-candidate ctx a)))]
    (rollout-result ctx setup candidates)))

(defn counterfactual-scores
  "Map candidate action -> {:efe :score :terms :continuation :trace}."
  [model opts]
  (:candidate-scores (rollout model opts)))

(defn select-action
  "Run recursive EFE rollout and return the selected action plus scored
  candidates. With :action-space (single group matching the model action
  count), also returns the shared :action-vector and efference-copy :action-sdr."
  [model opts]
  (let [res (rollout model opts)]
    (if-let [as (:action-space opts)]
      (let [A (long (:actions model))]
        (when-not (map? as)
          (throw (ex-info "EFE :action-space must be a descriptor map"
                          {:error :invalid-efe-input})))
        (when-not (= A (long (sm/joint-action-count as)))
          (throw (ex-info "EFE action-space joint action count does not match model"
                          {:error :invalid-efe-input
                           :model-actions A
                           :space-actions (sm/joint-action-count as)})))
        (let [chosen (long (:chosen res))
              acts (sm/decode-joint-action as chosen)]
          (assoc res
                 :action-vector acts
                 :action-sdr (sm/encode-action-sdr as acts))))
      res)))
