(ns holon.agent.efe
  "Recursive Expected Free Energy decision rollout over a short 2-5 step
  horizon for action-conditioned region belief models.

  Immediate EFE follows the contract risk + ambiguity decomposition:
    pragmatic-cost = -E_Q[ln P_g(o)] = -expected-utility(q_o, beta*C)
    info-gain = I(s;o) = H(Q(o)) - E_{Q(s)}[H(P(o|s))]
    EFE = risk + ambiguity = pragmatic-cost - info-gain
  with risk = KL(Q(o) || P_g(o)) and ambiguity = E_{Q(s)}[H(P(o|s))].
  Action costs are added to the policy rollout objective.

  The first step of every action is scored on what the agent believes now. What
  comes after it is valued by `efe-sweep`. Preferences that change on the way
  cannot be swept; then fixed sequences of actions are tried (a beam over the
  transition model), which is also what `:open-loop?` asks for."
  (:require [holon.agent.efe-extensions :as ext]
            [holon.agent.efe-math :as math]
            [holon.agent.efe-model :as efe-model]
            [holon.agent.efe-sweep :as sweep]
            [holon.free-energy :as fe]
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
(def dirichlet-parameter-novelty efe-model/dirichlet-parameter-novelty)

(defn- column [k table]
  (mapv #(mapv k %) table))

(defn- learned-column
  "`f` of the parameters of every row. Rows with equal ones, such as all unused,
  share the answer."
  [f table]
  (let [known (volatile! {})
        answer (fn [alphas]
                 (or (get @known alphas)
                     (let [x (f alphas)]
                       (vswap! known assoc alphas x)
                       x)))]
    (mapv #(mapv (comp answer :alphas) %) table)))

(defn- prepared-transitions [model]
  (let [table (belief/transition-table model)
        lessons (learned-column math/lessons table)]
    {:transition-rows (column :row table)
     :transition-novelty (column first lessons)
     :transition-lessons lessons}))

(defn- prepared-legacy-extras [model]
  (let [table (belief/outcome-table model)]
    {:schema-version 1
     :outcomes (long (:outcomes model))
     :outcome-likelihoods (column :probs table)
     :parameter-novelty (learned-column math/dirichlet-novelty table)
     :outcome-lessons (learned-column math/dirichlet-lessons table)}))

(defn- prepared-factored-extras [model]
  (let [tables (belief/outcome-table model)]
    {:schema-version 2 :mode :factored :modalities (:modalities model)
     :modality-outcome-likelihoods (update-vals tables #(column :probs %))
     :parameter-novelty (update-vals tables #(learned-column math/dirichlet-novelty %))
     :outcome-lessons (update-vals tables #(learned-column math/dirichlet-lessons %))}))

(defn- build-prepared-model [model]
  (belief/validate-action-model model)
  (let [A (long (:actions model))
        S (long (:states model))
        active (some-> (:active-state-indices model) set)
        common (merge {:actions A :states S
                       :observations (long (:observations model 0))
                       ;; which states share the `:known` probability of a row
                       :known? (mapv #(or (nil? active) (contains? active %)) (range S))}
                      (prepared-transitions model))]
    (if (belief/factored-action-model? model)
      (merge common (prepared-factored-extras model))
      (merge common (prepared-legacy-extras model)))))

(defn prepare-model
  "Precompute transition rows, outcome likelihood rows and Dirichlet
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
      (assoc-in [:transition-rows a s] (belief/transition-row model a s))
      (assoc-in [:transition-novelty a s]
                (efe-model/transition-dirichlet-row-novelty model a s))
      (assoc-in [:transition-lessons a s] (efe-model/transition-row-lessons model a s))
      (assoc :observations (long (:observations model 0)))))

(defn- update-legacy-rows [prep model a s]
  (-> prep
      (assoc-in [:outcome-likelihoods a s]
                (vec (belief/outcome-probs model a s)))
      (assoc-in [:parameter-novelty a s]
                (efe-model/dirichlet-row-novelty model a s))
      (assoc-in [:outcome-lessons a s]
                (math/dirichlet-lessons (belief/outcome-row-alphas model a s)))))

(defn- update-factored-rows [prep model a s]
  (reduce (fn [p m]
            (let [mid (:id m)]
              (-> p
                  (assoc-in [:modality-outcome-likelihoods mid a s]
                            (vec (belief/modality-outcome-probs model mid a s)))
                  (assoc-in [:parameter-novelty mid a s]
                            (efe-model/modality-dirichlet-row-novelty model mid a s))
                  (assoc-in [:outcome-lessons mid a s]
                            (math/dirichlet-lessons (belief/modality-row-alphas model mid a s))))))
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

(defn- open-loop? [opts]
  (boolean (or (:open-loop? opts) (math/dynamic-preferences? opts))))

(defn- validate-horizon
  "Trying sequences gets too expensive beyond a few steps, sweeping does not."
  ^long [h opts]
  (let [longest (if (open-loop? opts) (long max-horizon) Long/MAX_VALUE)]
    (when-not (and (integer? h) (<= (long min-horizon) (long h) longest))
      (throw (ex-info "EFE :horizon must be an integer of at least 2, and at most 5 for open-loop plans"
                      {:error :invalid-efe-input :horizon h})))
    (long h)))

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
  (let [horizon (validate-horizon (or (:horizon opts) default-horizon) opts)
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

(defn- discount-after
  "How much all that follows `step` counts: less, the longer the action takes."
  ^double [ctx step]
  (double (or (:duration-discount step) (:gamma ctx))))

(defn- lesson-after
  "What the next try teaches after `tries`, a number that need not be whole."
  ^double [lessons ^double tries]
  (let [k (long tries) more (- tries k)]
    (+ (* (- 1.0 more) (double (nth lessons k 0.0)))
       (* more (double (nth lessons (inc k) 0.0))))))

(defn- left-to-learn
  "`prep` with what `action` still teaches in every state, if it was tried there as
  often as `tried` says."
  [prep action tried]
  (let [left (fn [lessons] (mapv lesson-after (get lessons action) tried))]
    (cond-> (assoc-in prep [:transition-novelty action] (left (:transition-lessons prep)))
      (= :factored (:mode prep))
      (update :parameter-novelty
              (fn [tables] (into {} (for [[id table] tables]
                                      [id (assoc table action (left (get-in prep [:outcome-lessons id])))]))))
      (not= :factored (:mode prep))
      (assoc-in [:parameter-novelty action] (left (:outcome-lessons prep))))))

(defn- tried-too
  "`tried`, how often every action was likely taken in each state so far, with one
  more try of `a` in `belief`."
  [tried a belief]
  (update tried a #(if % (mapv + % belief) belief)))

(defn- beam-step-result [ctx path a step]
  (let [d (double (:discount path))]
    {:state (:next-state-belief step)
     :tried (tried-too (:tried path) a (:state path))
     :total (+ (double (:total path))
               (* d (double (get-in step [:terms :total-efe]))))
     :discount (* d (discount-after ctx step))
     :sequence (conj (:sequence path) a)
     :steps (conj (:steps path) step)}))

(defn- step-options [ctx depth]
  (assoc (dissoc (:opts ctx) :intrinsic-bonus :root-costs :root-action-durations)
         :depth (long depth) :horizon (:horizon ctx) :gamma (:gamma ctx)))

(defn- continuation-step [ctx action {:keys [state tried]} depth]
  (math/step-efe-prepared
   (cond-> (:prep ctx) (get tried action) (left-to-learn action (get tried action)))
   {:action action :state-belief state :preferences (:prefs ctx)
    :opts (step-options ctx depth)}))

(defn- expand-beam [ctx beam depth]
  (vec
   (for [path beam a (:cont-actions ctx)
         :let [step (continuation-step ctx a path (inc (long depth)))]]
     (beam-step-result ctx path a step))))

(defn- beam-best-continuation
  "Beam search for the minimum cumulative total-EFE continuation sequence
  over `remaining` option steps. Continuation options strip the root
  :intrinsic-bonus, :root-costs and :root-action-durations. Each step is
  discounted by all those before it, but not by the root step, see
  `build-candidate`. It teaches what is left to learn after those before it and
  after what the root step `tried`."
  [ctx b tried remaining]
  (if (<= (long remaining) 0)
    {:total 0.0 :sequence [] :steps [] :evaluated 0}
    (loop [depth 0
           beam [{:state b :tried tried :total 0.0 :discount 1.0 :sequence [] :steps []}]
           evaluated 0]
      (if (= (long depth) (long remaining))
        (best-beam-result beam evaluated)
        (let [nodes (expand-beam ctx beam depth)]
          (recur (inc (long depth))
                 (ordered-beam nodes (:beam-width ctx))
                 (+ (long evaluated) (count nodes))))))))

(defn- step-terms-projection [st]
  (select-keys (:terms st)
               [:expected-utility :pragmatic-cost :risk :ambiguity :info-gain
                :parameter-novelty :outcome-novelty :transition-novelty
                :outcome-novelty-weight :transition-novelty-weight :cost :efe :total-efe
                :expected-duration :duration-discount :duration-cost
                :top-down :state-prior-scalar :anti-dwell :map-term]))

(defn- trace-entry [st]
  (cond-> {:action (:action st) :terms (:terms st)
           :state-belief (:state-belief st)
           :next-state-belief (:next-state-belief st)
           :outcome-dist (:outcome-dist st)}
    (:duration st) (assoc :duration (:duration st)
                          :duration-discount (:duration-discount st))))

(defn- build-candidate
  "`step` and the continuation `cont`, which is not discounted yet."
  [ctx a step cont]
  (let [stotal (double (get-in step [:terms :total-efe]))
        total (+ stotal (* (discount-after ctx step) (double (:total cont))))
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
        :trace (mapv trace-entry all-steps)}]))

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
        entropy (fe/entropy probs)
        uncertainty (if (<= n 1)
                      0.0
                      (max 0.0 (min 1.0 (/ entropy (Math/log (double n))))))]
    {:ordered ordered :chosen chosen :margin margin :entropy entropy
     :uncertainty uncertainty :probs probs}))

(defn- rollout-ctx [model opts setup]
  (assoc setup :prep (prepare-model model) :opts opts
               :evaluated (volatile! 0)))

(defn- root-step [ctx a]
  (math/step-efe-prepared
   (:prep ctx)
   {:action a :state-belief (:b ctx) :preferences (:prefs ctx)
    :opts (math/root-options (assoc (:opts ctx) :depth 0
                                    :horizon (:horizon ctx) :gamma (:gamma ctx))
                             a)}))

(defn- outlook-candidate
  "Score an action by what the map of the current frame says. It replaces the
  continuation of the state table, and also the first step if the map knows
  where the action leads. On the map every action takes one step, in what it
  costs and in what follows it, so none is taken for longer here."
  [ctx a]
  (let [{:keys [here actions]} (:outlook (:opts ctx))
        {mapped :step ahead :ahead} (get actions a)
        step (cond-> (root-step (update ctx :opts dissoc :root-action-durations) a)
               mapped (merge (select-keys mapped [:terms :outcome-dist :method :fallback?])))]
    (vswap! (:evaluated ctx) inc)
    (build-candidate ctx a step {:total (or ahead here) :steps [] :sequence [] :evaluated 0})))

(defn- open-loop-candidate [ctx a]
  (let [step (root-step ctx a)
        cont-ctx {:prep (:prep ctx)
                  :cont-actions (:cont-actions ctx)
                  :prefs (:prefs ctx) :opts (:opts ctx)
                  :gamma (:gamma ctx) :beam-width (:beam-width ctx)}
        cont (beam-best-continuation cont-ctx (:next-state-belief step) (tried-too {} a (:b ctx))
                                     (dec (long (:horizon ctx))))]
    (vswap! (:evaluated ctx) + (inc (long (:evaluated cont))))
    (build-candidate ctx a step cont)))

(defn- swept-candidate [{:keys [plan] :as ctx} a]
  (let [{:keys [told ahead]} (sweep/after-action plan a)
        worth (* (double (:iw (math/term-weights (:opts ctx)))) (double told))
        step (update (root-step ctx a) :terms
                     (fn [terms]
                       (-> terms
                           (assoc :recognition-gain told)
                           (update :info-gain + told)
                           (update :efe - worth)
                           (update :total-efe - worth))))]
    (vswap! (:evaluated ctx) inc)
    (build-candidate ctx a step {:total ahead :steps [] :sequence [] :evaluated 0})))

(defn- plan-for [ctx]
  (let [plan (sweep/make-plan (:prep ctx) (:prefs ctx) (:b ctx)
                              (assoc (:opts ctx) :horizon (:horizon ctx) :gamma (:gamma ctx)))]
    (vswap! (:evaluated ctx) + (long (sweep/size plan)))
    plan))

(defn- planner-of [ctx]
  (cond (and (:outlook (:opts ctx)) (not (ext/duration-opts? (:opts ctx)))) :frame-efe-sweep
        (open-loop? (:opts ctx)) :recursive-efe-rollout
        :else :efe-sweep))

(defn- rollout-candidates [ctx]
  (let [candidate (case (:method ctx)
                    :frame-efe-sweep (partial outlook-candidate ctx)
                    :recursive-efe-rollout (partial open-loop-candidate ctx)
                    :efe-sweep (partial swept-candidate (assoc ctx :plan (plan-for ctx))))]
    (into {} (map candidate) (:actions ctx))))

(defn- rollout-result [ctx setup candidates]
  (let [fin (rollout-final ctx candidates)
        ordered (:ordered fin)]
    {:method (:method ctx)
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
  "Scores every action by the expected free energy of taking it now and of all
  that comes after. Options: :state or :state-belief, :actions, :horizon (at
  least 2), :gamma, :preferences (legacy vector or factored modality->vector
  map), :modality-weights, :beta, :costs, :cost-weight, :risk-weight,
  :info-gain-weight, :parameter-novelty-weight, :intrinsic-weight,
  :intrinsic-bonus (now only, but in an :outlook on every step),
  :planning-temperature, :outlook (what the map of the current frame says, from
  frame-plan/outlook), :state-prior with :state-prior-precision, and optional
  :action-durations, :duration-discount-mode, :duration-cost-mode,
  :duration-cost-weight. Now only: :root-costs, on top of :costs, and
  :root-action-durations, before :action-durations.

  Planning on beliefs, see `efe-sweep`: :look-ahead, :recognition,
  :observation-mass, :observation-width.

  Fixed sequences instead, up to 5 steps: :open-loop?, :continuation-actions,
  :beam-width, :preferences-fn/:modality-preferences-fns.

  Returns scored candidates, chosen action, entropy-based :uncertainty, score
  margin and :evaluated-steps."
  [model opts]
  (let [setup (rollout-setup model opts)
        ctx (rollout-ctx model opts setup)
        ctx (assoc ctx :method (planner-of ctx))]
    (rollout-result ctx setup (rollout-candidates ctx))))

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
