(ns holon.agent.hierarchy-option-planning
  "Option-aware multi-hop EFE planning over state-dependent relational options.

  The planning model keeps sparse per-(state, option) predictive statistics
  (transitions, outcomes, duration nodes, failures/damage) with each basin's
  actual local stay/reach options. Continuation values are evaluated over
  concrete reachable basins using that basin's own local options; no dummy
  self-loops or zero outcome rows are substituted for other basins, and no
  dense O(A*S*S) action-model tensor is built. Root candidate indices map
  directly to the current basin's local option list. Trace entries record both
  the local option index and the actual option ID/state ID for deterministic
  diagnostics."
  (:require [holon.agent.efe-extensions :as ext]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.hierarchy-model :as model]
            [holon.agent.hierarchy-risk :as risk]
            [holon.free-energy :as fe]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.numeric :as numeric]))

(set! *unchecked-math* true)

(defn- invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-hierarchy} data))))

(defn- transition-counts [sm-model index-map basin oid]
  (into {}
        (keep (fn [[b c]]
                (when-let [i (get index-map b)]
                  [(long i) (double c)])))
        (get-in sm-model [:transition-counts [basin oid]] {})))

(defn- outcome-predictions [sm-model basin oid outcomes]
  (let [prior (double (:prior sm-model 1.0))
        counts (into {}
                     (map (fn [[o c]] [(long o) (double c)]))
                     (get-in sm-model [:outcome-counts [basin oid]] {}))
        dense (vec (for [o (range (long outcomes))]
                     (double (get counts o 0.0))))]
    {:counts counts
     :probs (canon/dirichlet-vector dense prior 0 (long outcomes))
     :novelty (double (efe-math/dirichlet-novelty-from-counts dense prior))}))

(defn- modality-prediction [sm-model basin oid m]
  (let [prior (double (:prior sm-model 1.0))
        mid (:id m) K (long (:K m))
        counts (get-in sm-model [:modality-outcome-counts [basin oid] mid] {})
        dense (vec (for [o (range K)]
                     (double (get counts o 0.0))))]
    {:probs (canon/dirichlet-vector dense prior 0 K)
     :novelty (double (efe-math/dirichlet-novelty-from-counts dense prior))}))

(defn- modality-predictions [sm-model basin oid modalities]
  (into {}
        (for [m modalities :let [mid (:id m)]
              :let [p (modality-prediction sm-model basin oid m)]]
          [mid p])))

(defn- make-option-row [sm-model index-map ctx]
  (let [{:keys [basin idx oid outcomes]} ctx
        opt (get-in sm-model [:options oid])
        transitions (transition-counts sm-model index-map basin oid)
        dense-transitions (vec (for [i (range (count index-map))]
                                 (double (get transitions i 0.0))))
        base {:option oid :local-index (long idx) :source basin
              :target (:target opt) :kind (:kind opt)
              :transition-counts transitions
              :transition-novelty
              (efe-math/dirichlet-novelty-from-counts
               dense-transitions (double (:prior sm-model 1.0)))
              :risk-stats (risk/row-stats sm-model basin oid)
              :duration (sm/duration-node sm-model basin oid)}]
    (if (sm/factored? sm-model)
      (let [mods (modality-predictions sm-model basin oid (:modalities sm-model))]
        (assoc base
               :modality-outcome-probs
               (into {} (for [[mid p] mods] [mid (:probs p)]))
               :modality-parameter-novelty
               (into {} (for [[mid p] mods] [mid (:novelty p)]))))
      (let [out (outcome-predictions sm-model basin oid outcomes)]
        (assoc base :outcome-counts (:counts out)
               :outcome-probs (:probs out)
               :parameter-novelty (:novelty out))))))

(defn- basin-rows [sm-model index-map {:keys [basin outcomes]}]
  (vec (map-indexed
        (fn [idx oid]
          (make-option-row sm-model index-map
                           {:basin basin :idx idx :oid oid
                            :outcomes outcomes}))
        (sm/available-options sm-model basin))))

(defn- index-rows [bids rows-by-state]
  (let [rows-by-index (into {}
                            (for [[s rows] (map-indexed vector rows-by-state)
                                  row rows]
                              [[(long s) (:option row)] row]))
        option-rows (into {}
                          (for [[[s oid] row] rows-by-index]
                            [[(nth bids (long s)) oid] row]))]
    {:rows-by-index rows-by-index
     :option-rows option-rows
     :state-options (into {}
                          (for [[s rows] (map-indexed vector rows-by-state)]
                            [(nth bids (long s)) (mapv :option rows)]))}))

(defn planning-model
  "Build sparse state-dependent option rows over all basins of `level`."
  [level]
  (let [sm-model (:semimarkov level)
        bids (model/basin-ids level)
        factored? (sm/factored? sm-model)
        outcomes (when-not factored? (long (:outcomes sm-model)))
        index-map (model/basin-index-map level)
        rows-by-state (vec (for [b bids]
                             (basin-rows sm-model index-map
                                         {:basin b :outcomes outcomes})))
        base {:schema-version 2 :type :hierarchy-option-planning-model
              :states (count bids) :basins bids
              :basin-index index-map :prior (double (:prior sm-model 1.0))
              :forget (double (:forget sm-model 0.99))
              :observations (long (:observations sm-model 0))
              :rows-by-state rows-by-state}]
    (merge (if factored?
             (assoc base :mode :factored :modalities (:modalities sm-model))
             (assoc base :outcomes outcomes))
           (index-rows bids rows-by-state))))

(defn option-action-model
  "Return the sparse option-aware planning model rooted at `basin` with
  `oids` as root candidate options."
  [level basin oids]
  (let [pm (planning-model level)]
    (assoc pm :root-basin basin
              :root-state (get (:basin-index pm) basin)
              :root-options (vec (or oids [])))))

(defn- one-hot [states idx]
  (assoc (vec (repeat (long states) 0.0)) (long idx) 1.0))

(defn- transition-belief [pm row]
  (let [S (long (:states pm))
        counts (:transition-counts row)
        dense (vec (for [i (range S)] (double (get counts i 0.0))))]
    (canon/dirichlet-vector dense (double (:prior pm 1.0)) 0 S)))

(defn- finite-cost! [v]
  (let [c (double v)]
    (when-not (and (number? v) (== c c)
                   (< (Math/abs c) Double/POSITIVE_INFINITY))
      (throw (ex-info "hierarchy option cost must be finite"
                      {:error :invalid-efe-input :cost v})))
    c))

(defn- option-cost [ctx row root-index]
  (let [costs (:costs ctx)
        oid (:option row)]
    (cond
      (nil? costs) 0.0
      (number? costs) (finite-cost! costs)
      (map? costs) (finite-cost! (or (get costs oid)
                                     (when (some? root-index)
                                       (get costs (long root-index)))
                                     0.0))
      (sequential? costs) (finite-cost! (if (some? root-index)
                                          (get (vec costs) (long root-index) 0.0)
                                          (get (vec costs)
                                               (long (:local-index row)) 0.0)))
      :else (invalid! "hierarchy option costs must be number, map or vector"
                      {:costs costs}))))

(defn- preference-providers [ctx cfg]
  (cond-> (select-keys ctx [:preferences-fn :modality-preferences-fns])
    (and (nil? (:preferences-fn ctx)) (fn? (:preferences-fn cfg)))
    (assoc :preferences-fn (:preferences-fn cfg))
    (and (nil? (:modality-preferences-fns ctx))
         (map? (:modality-preferences-fns cfg)))
    (assoc :modality-preferences-fns (:modality-preferences-fns cfg))))

(defn- step-common-opts [pm ctx cfg]
  (let [base (merge {:preferences (model/planning-preferences ctx pm)
                     :horizon (long (:level-horizon cfg 2))
                     :gamma (double (:level-gamma cfg 0.95))
                     :beam-width (long (:level-beam-width cfg 4))
                     :duration-discount-mode (:duration-discount-mode cfg)
                     :duration-cost-mode (:duration-cost-mode cfg)
                     :duration-cost-weight (or (:duration-cost-weight cfg) 1.0)
                     :transition-novelty-weight
                     (double (or (:transition-novelty-weight ctx)
                                 (:transition-novelty-weight cfg) 1.0))}
                    (preference-providers ctx cfg)
                    (when (false? (get-in ctx [:config :learn?]))
                      efe-math/no-parameter-learning))
        drive (or (:anti-dwell-drive ctx)
                  (:anti-dwell-drive cfg)
                  (get-in ctx [:drive-features :total-drive])
                  (:total-drive ctx) 0.0)
        ad (ext/anti-dwell-config-opts cfg drive)]
    (cond-> base
      (seq (:state-prior ctx))
      (assoc :state-prior (:state-prior ctx)
             :state-prior-precision
             (double (or (:state-prior-precision ctx) 0.0)))
      (some? ad) (merge ad))))

(defn- option-step-opts [common row ctx]
  (let [cost (option-cost (:ctx ctx) row (:root-index ctx))
        opts (assoc common
                    :action-durations {0 (:duration row)}
                    :costs {0 cost})]
    (cond-> opts
      (and (some? (:root-bonus ctx)) (pos? (double (:root-bonus ctx))))
      (assoc :intrinsic-bonus {0 (double (:root-bonus ctx))}))))

(defn- row-step [rctx {:keys [state-index row root-bonus root-index depth]}]
  (let [pm (:pm rctx)
        step-opts (option-step-opts (:common rctx) row
                                    {:ctx (:ctx rctx)
                                     :root-bonus root-bonus
                                     :root-index root-index})
        step-opts (assoc step-opts :depth (long (or depth 0)))
        base {:states (long (:states pm))
              :state-index (long state-index)
              :next-state-belief (transition-belief pm row)
              :transition-novelty (double (:transition-novelty row 0.0))
              :risk (risk/scored-risk (:risk-stats row) (:cfg rctx))
              :observations (long (:observations pm 0))}]
    (swap! (:eval-count rctx) inc)
    (if (= :factored (:mode pm))
      (efe-math/step-efe-factored-predictive
       (assoc base
              :modalities (:modalities pm)
              :modality-outcome-probs (:modality-outcome-probs row)
              :modality-parameter-novelty (:modality-parameter-novelty row))
       (:preferences step-opts) step-opts)
      (efe-math/step-efe-predictive
       (assoc base
              :outcomes (long (:outcomes pm))
              :outcome-probs (:outcome-probs row)
              :parameter-novelty (double (:parameter-novelty row)))
       (:preferences step-opts) step-opts))))

(defn- step-discount [step gamma duration?]
  (if duration?
    (double (:duration-discount step))
    (double gamma)))

(defn- step-terms-projection [terms]
  (select-keys terms
               [:expected-utility :pragmatic-cost :risk :ambiguity :info-gain
                :parameter-novelty :outcome-novelty :transition-novelty
                :outcome-novelty-weight :transition-novelty-weight :cost :efe :total-efe :expected-duration
                :duration-discount :duration-cost :top-down
                :state-prior-scalar :anti-dwell :failure-risk :expected-damage
                :risk-penalty :modality-terms]))

(defn- trace-entry [{:keys [state-index state-id row step local-index duration?]}]
  (cond-> {:action (long local-index)
           :option (:option row)
           :state-id state-id
           :state-index (long state-index)
           :method (:method step)
           :fallback? (boolean (:fallback? step))
           :terms (:terms step)
           :state-belief (:state-belief step)
           :next-state-belief (:next-state-belief step)
           :outcome-dist (:outcome-dist step)}
    duration? (assoc :duration (:duration step)
                     :duration-discount (:duration-discount step))))

(defn- modal-index [belief]
  (let [arr (double-array (map double belief))]
    (numeric/argmax arr)))

(defn- belief-expectation [belief values]
  (reduce + 0.0
          (map (fn [p v] (* (double p) (double v))) belief values)))

(defn- dominant-plan [belief plans]
  (let [plan (nth plans (modal-index belief))]
    {:value (belief-expectation belief (mapv :score plans))
     :trace (:trace plan)}))

(defn- continue-plan [step k prev-plans]
  (if (> (long k) 1)
    (dominant-plan (:next-state-belief step) prev-plans)
    {:value 0.0 :trace []}))

(defn- eval-step
  [{:keys [rctx state-index local-index row k prev-plans root-bonus root-index]}]
  (let [depth (max 0 (- (long (:horizon rctx)) (long k)))
        step (row-step rctx {:state-index state-index :row row
                             :root-bonus root-bonus :root-index root-index
                             :depth depth})
        d (step-discount step (:gamma rctx) (:duration? rctx))
        cont (continue-plan step k prev-plans)
        total (+ (double (get-in step [:terms :total-efe]))
                 (* d (double (:value cont))))
        entry (trace-entry {:state-index state-index
                            :state-id (nth (:basins (:pm rctx)) state-index)
                            :row row :step step :local-index local-index
                            :duration? (:duration? rctx)})]
    {:total total :step step :trace (into [entry] (:trace cont))}))

(defn- step-plan [{:keys [rctx state-index local-index row k prev-plans]}]
  (let [ev (eval-step {:rctx rctx :state-index state-index
                       :local-index local-index :row row :k k
                       :prev-plans prev-plans :root-bonus 0.0
                       :root-index nil})]
    {:score (:total ev) :action (long local-index) :trace (:trace ev)}))

(defn- best-cont-result [results]
  (reduce (fn [best r]
            (cond
              (< (double (:score r)) (double (:score best))) r
              (and (= (double (:score r)) (double (:score best)))
                   (< (long (:action r)) (long (:action best)))) r
              :else best))
          (first results) (rest results)))

(defn- plan-state [rctx state-index k prev-plans]
  (let [rows (get-in (:pm rctx) [:rows-by-state state-index])
        results (mapv (fn [[idx row]]
                        (step-plan {:rctx rctx :state-index state-index
                                    :local-index idx :row row :k k
                                    :prev-plans prev-plans}))
                      (map-indexed vector rows))]
    (if (empty? results)
      {:score 0.0 :trace [] :action nil}
      (best-cont-result results))))

(defn- plan-layer [rctx k prev-plans]
  (vec (for [s (range (long (:states (:pm rctx))))]
         (plan-state rctx s k prev-plans))))

(defn- continuation-plans [rctx horizon]
  (loop [k 1 plans nil]
    (if (>= (long k) (long horizon))
      plans
      (recur (inc (long k)) (plan-layer rctx k plans)))))

(defn- option-unseen? [row]
  (zero? (reduce + 0.0 (vals (:transition-counts row)))))

(defn- root-bonus [pm cfg state-index oid]
  (let [row (get-in pm [:rows-by-index [(long state-index) oid]])
        w (double (or (:option-exploration-weight cfg) 1.0))]
    (if (and (= :reach (:kind row)) (option-unseen? row)) w 0.0)))

(defn- sequence-meta [trace]
  {:continuation (mapv :action trace)
   :option-sequence (mapv :option trace)
   :state-sequence (mapv :state-id trace)})

(defn- flag-meta [step trace]
  {:fallback? (boolean (or (:fallback? step) (some :fallback? trace)))
   :step-methods (vec (sort (distinct (map :method trace))))
   :step-terms (mapv #(step-terms-projection (:terms %)) trace)})

(defn- root-result [{:keys [idx row total step trace]}]
  (merge {:action (long idx) :option (:option row)
          :efe total :score (- (double total))
          :terms (:terms step) :trace trace
          :rollout-depth (long (count trace))
          :evaluated-steps (long (count trace))
          :method (:method step)}
         (sequence-meta trace)
         (flag-meta step trace)))

(defn- root-candidate [rctx {:keys [root-state idx row root-bonus plans horizon]}]
  (let [ev (eval-step {:rctx rctx :state-index root-state :local-index idx
                       :row row :k horizon :prev-plans plans
                       :root-bonus root-bonus :root-index idx})]
    (root-result {:idx idx :row row :total (:total ev)
                  :step (:step ev) :trace (:trace ev)})))

(defn- check-horizon! [h]
  (when-not (and (integer? h) (<= 2 (long h) 5))
    (throw (ex-info "EFE :horizon must be an integer in [2,5]"
                    {:error :invalid-efe-input :horizon h})))
  (long h))

(defn- check-beam! [b]
  (when-not (and (integer? b) (pos? (long b)))
    (throw (ex-info "EFE :beam-width must be a positive integer"
                    {:error :invalid-efe-input :beam-width b})))
  (long b))

(defn- checked-scalars [ctx cfg]
  (let [horizon (check-horizon! (long (:level-horizon cfg 2)))
        beam-width (check-beam! (long (:level-beam-width cfg 4)))
        gamma (double (:level-gamma cfg 0.95))]
    (when-not (and (number? gamma) (== gamma gamma)
                   (<= 0.0 gamma 1.0))
      (throw (ex-info "EFE :gamma must be in [0,1]"
                      {:error :invalid-efe-input :gamma gamma})))
    {:horizon horizon :beam-width beam-width :gamma gamma
     :temperature (double (or (:planning-temperature ctx) 1.0))}))

(defn- chosen-root [ordered]
  (let [arr (double-array (map :score ordered))]
    (nth ordered (numeric/argmax arr))))

(defn- rollout-metrics [rctx ordered]
  (let [totals (mapv :efe ordered)
        n (count ordered)
        temp (double (:temperature rctx))
        arr (double-array (mapv #(/ (- (double %)) temp) totals))
        probs (vec (numeric/softmax-region n arr))
        entropy (fe/entropy probs)
        uncertainty (if (<= n 1) 0.0
                        (max 0.0 (min 1.0 (/ entropy (Math/log (double n))))))
        sorted-totals (vec (sort (map double totals)))
        margin (if (<= (count sorted-totals) 1)
                 0.0
                 (- (double (second sorted-totals))
                    (double (first sorted-totals))))]
    {:hi (apply max totals) :lo (apply min totals) :margin margin
     :entropy entropy :uncertainty uncertainty :probs probs}))

(defn- score-maps [ordered probs]
  (let [act (fn [c] (long (:action c)))]
    {:scores (into {} (for [c ordered] [(act c) (:score c)]))
     :efes (into {} (for [c ordered] [(act c) (:efe c)]))
     :action-probs (into {} (map (fn [c p] [(act c) p]) ordered probs))}))

(defn- belief-vector [pm belief-map]
  (vec (for [b (:basins pm)]
         (double (get belief-map b 0.0)))))

(defn- rollout-final [rctx candidates ordered]
  (let [m (rollout-metrics rctx ordered)
        chosen (chosen-root ordered)
        action (long (:action chosen))
        belief (if-let [bm (:belief-map rctx)]
                 (belief-vector (:pm rctx) bm)
                 (one-hot (long (:states (:pm rctx)))
                          (long (:root-state rctx))))]
    (merge
     {:method :option-aware-efe-rollout
      :fallback? (boolean (some :fallback? ordered))
      :step-methods (vec (sort (distinct (mapcat :step-methods ordered))))
      :horizon (long (:horizon rctx)) :beam-width (long (:beam-width rctx))
      :evaluated-steps (long @(:eval-count rctx))
      :gamma (double (:gamma rctx)) :preferences (:preferences (:common rctx))
      :state-belief belief :candidate-scores candidates
      :chosen action :action action
      :margin (double (:margin m))
      :entropy (:entropy m) :uncertainty (:uncertainty m)}
     (score-maps ordered (:probs m)))))

(defn- check-root! [pm basin oids]
  (when (nil? (get (:basin-index pm) basin))
    (invalid! "current basin missing from level basin map" {:basin basin}))
  (when (empty? oids)
    (invalid! "no relational options for current basin" {:basin basin})))

(defn- belief-values [raw basins]
  (cond
    (map? raw)
    (do
      (doseq [k (keys raw)]
        (when-not (some #(= k %) basins)
          (invalid! "inferred-belief key is not a level basin" {:basin k})))
      (mapv #(double (get raw % 0.0)) basins))
    (sequential? raw)
    (do (when-not (= (count basins) (count raw))
          (invalid! "inferred-belief length mismatch"
                    {:expected (count basins) :got (count raw)}))
        (mapv double raw))
    :else (invalid! "inferred-belief must be a map or vector" {})))

(defn- parsed-belief [raw pm]
  (let [basins (:basins pm)
        vals (belief-values raw basins)
        _ (doseq [p vals]
            (when-not (and (canon/finite-number? p) (>= p 0.0))
              (invalid! "inferred-belief entries must be finite non-negative" {})))
        total (reduce + 0.0 vals)]
    (when-not (pos? total)
      (invalid! "inferred-belief must have positive mass" {}))
    (zipmap basins (mapv #(/ (double %) total) vals))))

(defn- inferred-belief [ctx pm]
  (when (contains? ctx :inferred-belief)
    (parsed-belief (:inferred-belief ctx) pm)))

(defn- rollout-context [level ctx cfg oids]
  (let [pm (planning-model level)
        basin (get-in level [:current :basin])
        root-state (get (:basin-index pm) basin)]
    (check-root! pm basin oids)
    (let [scalars (checked-scalars ctx cfg)
          common (step-common-opts pm ctx cfg)
          rctx (merge scalars
                      {:pm pm :common common :ctx ctx :cfg cfg
                       :duration? (ext/duration-opts? common)
                       :belief-map (inferred-belief ctx pm)
                       :root-basin basin
                       :root-state root-state
                       :eval-count (atom 0)})]
      {:rctx rctx :pm pm :scalars scalars :basin basin})))

(defn- plan-candidates [rctx oids plans horizon]
  (let [root-state (:root-state rctx)
        pm (:pm rctx)
        cfg (:cfg rctx)]
    (into {}
          (for [[idx oid] (map-indexed vector oids)
                :let [row (get-in pm [:rows-by-index [(long root-state) oid]])]
                :when row]
            [(long idx)
             (root-candidate rctx
                             {:root-state root-state :idx idx :row row
                              :root-bonus (root-bonus pm cfg root-state oid)
                              :plans plans :horizon horizon})]))))

(defn- basin-option-row [pm b oid root-basin]
  (let [sidx (get (:basin-index pm) b)
        oid (if (= oid (sm/stay-option-id root-basin))
              (sm/stay-option-id b)
              oid)]
    (when (and (some? sidx) (some? oid))
      (let [row (get-in pm [:rows-by-index [(long sidx) oid]])]
        (when row {:state-index (long sidx) :oid oid :row row})))))

(defn- basin-root-entry
  [rctx {:keys [idx oid plans horizon]} b q]
  (when-let [br (basin-option-row (:pm rctx) b oid (:root-basin rctx))]
    (let [pm (:pm rctx) cfg (:cfg rctx)
          sidx (:state-index br)
          res (root-candidate
               rctx
               {:root-state sidx :idx idx :row (:row br)
                :root-bonus (root-bonus pm cfg sidx (:oid br))
                :plans plans :horizon horizon})]
      {:basin b :mass (double q) :result res})))

(defn- told-by
  "What one outcome is expected to tell, in nats, of which of the `rows` it is
  from."
  [weights rows]
  (if (and (seq rows)
           (every? sequential? rows)
           (apply = (map count rows)))
    (let [mix (apply mapv (fn [& ps]
                            (reduce + 0.0 (map * weights ps)))
                     rows)
          conditional (reduce + 0.0 (map #(* (double %1)
                                             (fe/entropy %2))
                                         weights rows))]
      (max 0.0 (- (fe/entropy mix) conditional)))
    0.0))

(defn- belief-outcome-info
  "What the outcome of the root step is expected to tell about the basin, as
  [total by-modality]. Modalities add up by their weights, as everywhere in the
  expected free energy. A flat model has none."
  [rctx contribs mass]
  (let [weights (mapv #(/ (double (:mass %)) mass) contribs)
        rows (mapv #(get-in % [:result :trace 0 :outcome-dist]) contribs)]
    (if (= :factored (:mode (:pm rctx)))
      (let [by-modality (into {}
                              (map (fn [[id w]]
                                     [id (* (double w) (double (told-by weights (mapv #(get % id) rows))))]))
                              (efe-math/modality-weights (:pm rctx) (:common rctx)))]
        [(reduce + 0.0 (vals by-modality)) by-modality])
      [(told-by weights rows) nil])))

(defn- root-summary [rctx contribs mass idx]
  (let [expected (/ (reduce + 0.0
                            (map #(* (double (:mass %))
                                     (double (get-in % [:result :efe])))
                                 contribs))
                    mass)
        [info by-modality] (belief-outcome-info rctx contribs mass)
        adjustment (* (double (get-in rctx [:common :info-gain-weight] 1.0)) info)
        total (- expected adjustment)
        rep (:result
             (first (sort-by (fn [c] [(- (double (:mass c)))
                                      (canon/canonical-key (:basin c))])
                             contribs)))]
    (-> rep
        (assoc :action (long idx)
               :efe total :score (- (double total))
               :basin-weights (into {}
                                    (for [c contribs]
                                      [(:basin c) (/ (double (:mass c)) mass)])))
        (update :terms
                (fn [terms]
                  (reduce-kv (fn [terms id told]
                               (assoc-in terms [:modality-terms id :info-gain] told))
                             (assoc terms
                                    :info-gain info
                                    :efe (- (double (:efe terms)) adjustment)
                                    :total-efe (- (double (:total-efe terms)) adjustment))
                             by-modality))))))

(defn- belief-root-candidate [rctx belief {:keys [idx oid plans horizon]}]
  (let [ctl {:idx idx :oid oid :plans plans :horizon horizon}
        contribs (vec (keep (fn [[b q]]
                              (when (pos? (double q))
                                (basin-root-entry rctx ctl b q)))
                            belief))
        mass (reduce + 0.0 (map :mass contribs))]
    (when (pos? mass)
      (root-summary rctx contribs mass idx))))

(defn- plan-candidates-belief [rctx oids plans horizon]
  (let [belief (:belief-map rctx)]
    (into {}
          (keep (fn [[idx oid]]
                  (when-let [res (belief-root-candidate
                                  rctx belief {:idx idx :oid oid :plans plans
                                               :horizon horizon})]
                    [(long idx) res])))
          (map-indexed vector oids))))

(defn option-rollout
  "Run option-aware multi-hop EFE rollout from `level`'s current basin over
  `oids` root options. Root action indices map directly onto `oids`; optional
  soft continuation / :inferred-belief q_l expectation preserves one-hot
  legacy compatibility."
  [level ctx cfg oids]
  (let [{:keys [rctx scalars basin]} (rollout-context level ctx cfg oids)
        plans (continuation-plans rctx (:horizon scalars))
        candidates (if (:belief-map rctx)
                     (plan-candidates-belief rctx oids plans (:horizon scalars))
                     (plan-candidates rctx oids plans (:horizon scalars)))
        ordered (vec (sort-by :action (vals candidates)))]
    (when (empty? ordered)
      (invalid! "root options unavailable in current basin"
                {:basin basin :options (vec oids)}))
    (rollout-final rctx candidates ordered)))
