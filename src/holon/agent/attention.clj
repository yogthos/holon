(ns holon.agent.attention
  "Attentional importance currency adapted from OpenCog ECAN (AGPL-3.0 with
  linking exception; see THIRD_PARTY_NOTICES.md): every item carries short-term
  importance (STI), long-term importance (LTI), bottom-up salience and
  novelty, and learned Hebbian links. A conserved STI fund pays wages, rent
  returns currency to the fund, diffusion moves STI along links without
  creating or destroying it, and the focus is the top-K items by STI plus
  top-down goal bias. Items below the LTI floor are forgotten."
  (:refer-clojure :exclude [cycle])
  (:require [holon.canonical :as canon]
            [holon.free-energy :as fe]))

(set! *unchecked-math* true)

(def defaults
  {:budget 8
   :rent-rate 0.05
   :diffusion-rate 0.1
   :wage-rate 0.25
   :lti-gain 0.1
   :lti-decay 0.01
   :lti-floor 0.02
   :new-lti 0.1
   :hebbian-rate 0.1
   :hebbian-decay 0.99
   :hebbian-cap 1.0
   :assoc-rate 0.1
   :salience-rate 0.05
   :salience-cap 0.1
   :salience-decay 0.5
   :bottom-up-rate 0.1
   :assoc-decay 0.99
   :assoc-cap 1.0
   :learned-salience-decay 0.99
   :fund 10.0})

(defn- dist-vector [label v]
  (when-not (and (sequential? v) (seq v)
                 (every? #(and (canon/finite-number? %) (>= (double %) 0.0)) v))
    (throw (ex-info (str label " must be a non-negative finite distribution")
                    {:error :invalid-attention :label label :value v})))
  (let [vs (mapv double v) total (reduce + 0.0 vs)]
    (when-not (pos? total)
      (throw (ex-info (str label " distribution needs positive mass")
                      {:error :invalid-attention :label label :value v})))
    (mapv #(/ (double %) total) vs)))

(defn kl-surprise
  "Pure KL(post || pre) surprise with 1e-12 probability floor; inputs are
  normalized finite non-negative distributions."
  [pre post]
  (let [p (dist-vector :pre pre)
        q (dist-vector :post post)]
    (when-not (= (count p) (count q))
      (throw (ex-info "KL distributions must have equal length"
                      {:error :invalid-attention :pre pre :post post})))
    ;; nothing is taken for impossible here
    (fe/divergence (mapv #(if (> (double %) 1.0e-12) % 0.0) q) (mapv #(max 1.0e-12 (double %)) p))))

(defn precision-gain
  "Bounded continuous gain in [0.1,2.0] from calibrated precision p in [0,1]
  and non-negative KL surprise s: (0.1+0.9p)*(1+(1-exp(-s)))."
  [precision surprise]
  (let [p0 (if (number? precision) (double precision) 0.0)
        s0 (if (number? surprise) (double surprise) 0.0)
        p1 (if (and (== p0 p0) (< (Math/abs p0) Double/POSITIVE_INFINITY)) p0 0.0)
        s1 (if (and (== s0 s0) (< (Math/abs s0) Double/POSITIVE_INFINITY)) s0 0.0)
        p (max 0.0 (min 1.0 p1))
        s (max 0.0 s1)]
    (* (+ 0.1 (* 0.9 p))
       (+ 1.0 (- 1.0 (Math/exp (- s)))))))

(defn precision-salience-map
  "Pure salience map scaling base salience by continuous precision gain for
  items in precision/surprise maps."
  [base-salience precision surprise]
  (let [base (or base-salience {})
        ids (distinct (concat (keys precision) (keys surprise)))]
    (reduce (fn [m id]
              (let [v (max 0.0 (double (get base id 0.0)))
                    g (precision-gain (get precision id 0.5)
                                      (get surprise id 0.0))]
                (assoc m id (* v g))))
            base ids)))

(defn make-attention
  "Create attention state over `items` (ids, or {:id ..} maps) with options.
  :sti is the initial STI per item (default 0.0); :fund is unallocated STI
  (default 10.0 so conserved wages are active by default; pass :fund 0.0 to
  disable them). The sum of item STIs plus :fund is conserved by every
  operation."
  ([items] (make-attention items {}))
  ([items opts]
   (let [cfg (merge defaults opts)
         ids (mapv #(if (map? %) (:id %) %) items)
         sti0 (double (:sti cfg 0.0))
         learned0 (double (:learned-salience cfg (:salience cfg 0.0)))
         observed0 (double (:observed-salience cfg 0.0))
         sal0 (max learned0 observed0)
         fund0 (double (:fund cfg 10.0))]
     (assoc cfg
            :items (into {} (for [id ids]
                              [id {:sti sti0
                                   :lti (double (:lti cfg 0.1))
                                   :salience sal0
                                   :learned-salience learned0
                                   :observed-salience observed0
                                   :novelty (double (:novelty cfg 1.0))}]))
            :links (into {} (for [id ids] [id {}]))
            :assoc {}
            :fund fund0
            :total-sti (+ (* sti0 (count ids)) fund0)))))

(defn total-sti
  "Total currency: sum of item STI plus the fund."
  ^double [attn]
  (+ (double (:fund attn))
     (reduce + 0.0 (map (comp double :sti val) (:items attn)))))

(defn- learned-salience ^double [item]
  (double (or (:learned-salience item)
              (:salience item)
              0.0)))

(defn- observed-salience ^double [item]
  (double (or (:observed-salience item) 0.0)))

(defn- effective-salience ^double [learned observed]
  (max 0.0 learned observed))

(defn- ensure-item [attn id]
  (if (contains? (:items attn) id)
    attn
    (let [init-lti (max (double (:new-lti attn 0.1))
                        (* 1.5 (double (:lti-floor attn 0.02))))]
      (assoc attn
             :items (assoc (:items attn)
                           id {:sti 0.0 :lti init-lti :salience 0.0
                               :learned-salience 0.0 :observed-salience 0.0
                               :novelty 1.0})
             :links (assoc (:links attn) id {})))))

(defn- apply-observed-salience
  ([attn salience] (apply-observed-salience attn salience {}))
  ([attn salience {:keys [precision-salience? precision surprise]}]
   (let [sal (if (or (:precision-salience? attn) precision-salience?)
               (precision-salience-map salience precision surprise)
               salience)]
     (reduce (fn [a [id v]]
               (let [a (ensure-item a id)
                     item (get-in a [:items id])
                     learned (learned-salience item)
                     observed (max (observed-salience item)
                                   (max 0.0 (double v)))]
                 (assoc-in a [:items id]
                           (assoc item
                                  :learned-salience learned
                                  :observed-salience observed
                                  :salience (effective-salience learned observed)))))
             attn (or sal {})))))

(defn pay!
  "Transfer up to `amount` STI from the fund to item `id` (wage). Raises
  LTI by :lti-gain * paid. Returns [attn' paid]."
  [attn id ^double amount]
  (let [attn (ensure-item attn id)
        paid (min (max 0.0 amount) (double (:fund attn)))
        item (get-in attn [:items id])]
    [(-> attn
         (assoc :fund (- (double (:fund attn)) paid))
         (assoc-in [:items id :sti] (+ (double (:sti item)) paid))
         (assoc-in [:items id :lti]
                   (+ (double (:lti item)) (* (double (:lti-gain attn)) paid))))
     paid]))

(defn collect-rent!
  "Collect rent from every item into the fund. Rent is :rent-rate * max(0, sti),
  deducted from the item (not below zero) and added to the fund."
  [attn]
  (let [rate (double (:rent-rate attn))]
    (reduce (fn [a [id item]]
              (let [r (min (double (:sti item))
                           (* rate (max 0.0 (double (:sti item)))))]
                (-> a
                    (assoc-in [:items id :sti] (- (double (:sti item)) r))
                    (assoc-in [:items id :lti]
                              (max 0.0 (- (double (:lti item))
                                          (* (double (:lti-decay attn)) r))))
                    (update :fund + r))))
            attn (:items attn))))

(defn diffuse!
  "Move :diffusion-rate of each item's STI to its linked neighbours in shares
  proportional to positive link weights; STI is conserved across items."
  [attn]
  (let [rate (double (:diffusion-rate attn))
        items (:items attn)
        links (:links attn)
        ;; sent: id -> amount removed; incoming: id -> amount received
        [sent incoming]
        (reduce (fn [[sent incoming] [id item]]
                  (let [nbrs (get links id {})
                        weights (vec (for [[nb w] nbrs
                                           :let [ww (max 0.0 (double w))]
                                           :when (pos? ww)]
                                       [nb ww]))
                        wsum (reduce + 0.0 (map second weights))
                        out (* rate (max 0.0 (double (:sti item))))]
                    (if (or (empty? weights) (<= wsum 0.0))
                      [sent incoming]
                      (let [scale (/ out wsum)]
                        [(assoc sent id out)
                         (reduce (fn [inc-map [nb ww]]
                                   (update inc-map nb (fnil + 0.0) (* scale ww)))
                                 incoming weights)]))))
                [{} {}] items)
        items' (reduce (fn [m [id item]]
                         (assoc m id
                                (assoc item :sti
                                       (+ (- (double (:sti item)) (double (get sent id 0.0)))
                                          (double (get incoming id 0.0))))))
                       {} items)]
    (assoc attn :items items' :links links)))

(defn hebbian-update!
  "Decay all existing link weights by :hebbian-decay (pruning negligible
  entries), then strengthen bidirectional Hebbian links between every pair of
  `focused` items by :hebbian-rate, capped at :hebbian-cap."
  [attn focused]
  (let [rate (double (:hebbian-rate attn))
        decay (max 0.0 (min 1.0 (double (:hebbian-decay attn 0.99))))
        cap (max 0.0 (double (:hebbian-cap attn 1.0)))
        fs (vec (distinct focused))
        attn (reduce ensure-item attn fs)
        attn (if (= decay 1.0)
               attn
               (update attn :links
                       (fn [links]
                         (into {}
                               (for [[i nbrs] links]
                                 [i (into {}
                                          (for [[j w] nbrs
                                                :let [w' (* decay (double w))]
                                                :when (> w' 1e-12)]
                                            [j w']))])))))]
    (reduce (fn [a [i j]]
              (if (= i j)
                a
                (-> a
                    (assoc-in [:links i j]
                              (min cap (+ rate (double (get-in a [:links i j] 0.0)))))
                    (assoc-in [:links j i]
                              (min cap (+ rate (double (get-in a [:links j i] 0.0))))))))
            attn
            (for [a (range (count fs)) b (range (inc a) (count fs))]
              [(nth fs a) (nth fs b)]))))

(defn goal-bias
  "Top-down bias per item: sum_g drives[g] * A[item, g]."
  [attn drives]
  (let [assoc-map (:assoc attn)]
    (into {}
          (for [id (keys (:items attn))]
            [id (reduce + 0.0
                        (for [[g w] drives
                              :let [a (double (get assoc-map [id g] 0.0))]
                              :when (pos? (double w))]
                          (* (double w) a)))]))))

(defn focus
  "Top-K items by STI + goal bias, strongest first (ties by id). Never
  returns more than :budget items."
  [attn drives]
  (let [bias (goal-bias attn drives)
        ranked (sort-by (fn [[id item]]
                          [(- (+ (double (:sti item)) (double (get bias id 0.0))))
                           (str id)])
                        (:items attn))]
    (->> ranked (take (long (:budget attn))) (mapv first))))

(defn learn-goal-assoc!
  "Strengthen item-goal associations for focused items. `goal-deltas` maps
  goal id -> signed outcome valence (for example per-need drive deltas);
  importance association uses magnitude and is bounded by :assoc-cap
  (default 1.0) with gentle :assoc-decay (default 0.99) applied to updated
  pairs: A[i,g]' = min(cap, assoc-decay*A[i,g] + assoc-rate*|delta|).
  :assoc-decay 1.0 preserves additive updates. Valence sign belongs to
  policy/value/preference, not to the attention association weight."
  ([attn focused goal-deltas] (learn-goal-assoc! attn focused goal-deltas true))
  ([attn focused goal-deltas decay-old?]
   (let [rate (double (:assoc-rate attn))
         cap (max 0.0 (double (:assoc-cap attn 1.0)))
         decay (if decay-old?
                 (max 0.0 (min 1.0 (double (:assoc-decay attn 0.99))))
                 1.0)]
     (reduce (fn [a [i g]]
               (let [old (double (get-in a [:assoc [i g]] 0.0))
                     v (+ (* decay old)
                          (* rate (Math/abs (double (get goal-deltas g 0.0)))))]
                 (assoc-in a [:assoc [i g]] (max 0.0 (min cap v)))))
             attn
             (for [i focused [g d] goal-deltas :when (not= 0.0 (double d))] [i g])))))

(defn decay-assoc!
  "Decay all item-goal associations by :assoc-decay (default 0.99), dropping
  negligible weights so stale early associations cannot permanently freeze
  focus over the conserved STI economy."
  [attn]
  (let [d (max 0.0 (min 1.0 (double (:assoc-decay attn 0.99))))]
    (if (== d 1.0)
      attn
      (assoc attn :assoc
             (into {} (for [[[i g] w] (:assoc attn)
                            :let [v (* d (double w))]
                            :when (> v 1e-12)]
                        [[i g] v]))))))

(defn- decay-learned-salience
  "Gentle adaptation of learned salience each cycle so recurring background
  items cannot pin at :salience-cap forever; 1.0 disables decay."
  [attn]
  (let [d (max 0.0 (min 1.0 (double (:learned-salience-decay attn 0.99))))]
    (if (== d 1.0)
      attn
      (update attn :items
              (fn [items]
                (into {}
                      (for [[id item] items
                            :let [learned (max 0.0 (* d (learned-salience item)))
                                  observed (observed-salience item)]]
                        [id (assoc item
                                   :learned-salience learned
                                   :salience (effective-salience learned observed))])))))))

(defn learn-salience!
  "Raise learned salience of focused items in proportion to reward magnitude
  (absolute valence; sign is handled by policy/value/preference), bounded by
  :salience-cap (default 0.1) so repeated unsigned outcomes cannot saturate
  salience or lock attention onto a stale item. The effective :salience field
  is max(learned, observed) so observed bottom-up salience cannot overwrite
  or become permanently sticky."
  [attn focused ^double reward]
  (let [dr (* (double (:salience-rate attn)) (Math/abs reward))
        cap (max 0.0 (double (:salience-cap attn 0.1)))
        attn (reduce ensure-item attn (distinct focused))]
    (reduce (fn [a id]
              (let [item (get-in a [:items id])
                    learned (max 0.0 (min cap (+ (learned-salience item) dr)))
                    observed (observed-salience item)]
                (assoc-in a [:items id]
                          (assoc item
                                 :learned-salience learned
                                 :salience (effective-salience learned observed)))))
            attn focused)))

(defn reset-episode!
  "Clear episode-transient attention state at an episode boundary:
  :prev-focus becomes empty and each item's :observed-salience is zeroed so
  effective :salience falls back to :learned-salience. Learned salience,
  STI/LTI, links and goal associations persist."
  [attn]
  (assoc attn
         :prev-focus []
         :items (into {}
                      (for [[id item] (:items attn)
                            :let [learned (learned-salience item)]]
                        [id (assoc item
                                   :learned-salience learned
                                   :observed-salience 0.0
                                   :salience (effective-salience learned 0.0))]))))

(defn forget!
  "Remove items whose LTI fell below :lti-floor; their STI returns to the
  fund and their links/associations are removed."
  [attn]
  (let [floor (double (:lti-floor attn))
        forgotten (vec (for [[id item] (:items attn)
                              :when (< (double (:lti item)) floor)]
                          id))]
    (if (empty? forgotten)
      [attn []]
      (let [fset (set forgotten)
            released (reduce + 0.0 (for [id forgotten] (double (get-in attn [:items id :sti]))))
            items' (into {} (for [[id item] (:items attn) :when (not (contains? fset id))] [id item]))
            links' (into {}
                         (for [[id nbrs] (:links attn) :when (not (contains? fset id))]
                           [id (into {} (for [[nb w] nbrs
                                              :when (not (contains? fset nb))]
                                          [nb w]))]))
            assoc' (into {} (for [[[id g] v] (:assoc attn)
                                  :when (not (contains? fset id))]
                              [[id g] v]))]
        [(assoc attn
                :items items'
                :links links'
                :assoc assoc'
                :fund (+ (double (:fund attn)) released))
         forgotten]))))

(defn- observed-decay ^double [attn]
  (max 0.0 (min 1.0
                (double (or (:observed-salience-decay attn)
                            (:salience-decay attn 0.5))))))

(defn- credit-focus!
  "Apply reward magnitude wages, goal associations and learned salience to
  explicit `focused` items, then return [attn' wages]. STI is an importance
  currency: both positive and negative outcomes pay wages from the fund by
  |reward| * :reward-scale instead of confiscating STI on aversive outcomes.
  Salience and goal associations also use magnitudes; valence sign is left to
  policy/value/preference. When `outcome-goals` is absent/empty or has no
  nonzero delta, the reward magnitude is broadcast to driven goals."
  [attn focused {:keys [drives outcome-goals reward reward-scale assoc-decay?]
                 :or {reward 0.0 reward-scale 1.0 assoc-decay? true}}]
  (let [reward-focus (filterv #(contains? (:items attn) %) (distinct focused))
        ;; bottom-up weights for wage split: effective salience * novelty,
        ;; at least epsilon
        u (into {} (for [id reward-focus]
                     [id (max 1e-9 (* (max 0.0 (double (get-in attn [:items id :salience] 0.0)))
                                      (max 0.0 (double (get-in attn [:items id :novelty] 1.0)))))]))
        wsum (reduce + 0.0 (vals u))
        reward (double reward)
        magnitude (Math/abs reward)
        [attn wages]
        (if (and (pos? magnitude) (pos? (double (:fund attn))) (pos? wsum))
          (let [spend (* (double (:fund attn))
                         (max 0.0 (min 1.0 (double (:wage-rate attn))))
                         magnitude reward-scale)
                spend (min spend (double (:fund attn)))]
            (reduce (fn [[a paid] id]
                      (let [[a' p] (pay! a id (* spend (/ (double (get u id)) wsum)))]
                        [a' (assoc paid id p)]))
                    [attn {}] reward-focus))
          [attn {}])
        explicit-goals? (some? outcome-goals)
        goal-deltas (if explicit-goals?
                      (or outcome-goals {})
                      (if (pos? magnitude)
                        (into {} (for [g (keys drives)] [g magnitude]))
                        {}))
        attn (if (pos? magnitude)
               (-> attn
                   (learn-goal-assoc! reward-focus goal-deltas assoc-decay?)
                   (learn-salience! reward-focus magnitude))
               attn)]
    [attn wages]))

(defn credit-reward!
  "Credit an outcome reward/wages, goal associations and learned salience to
  explicit `focused` items without running observation/rent/diffusion updates.
  Used by the loop to credit a terminal transition before clearing pending
  reward state and resetting the episode."
  [attn focused opts]
  (first (credit-focus! attn focused opts)))

(defn- reward-focus-ids [attn prior-focus focused mode]
  (let [base (if (= :current mode)
               focused
               (if (seq prior-focus) prior-focus focused))]
    (filterv #(contains? (:items attn) %) base)))

(defn cycle
  "One attentional cycle.
  Inputs (all optional):
    :reward-focus-mode :prior (default, agent/loop start-of-step previous
                          reward) or :current (credit reward to the newly
                          computed current focus, used by end-of-step
                          closed-loop runtimes).
    :salience / :novelty  maps item id -> observation value. Observation
                          salience is bottom-up (transient): it is decayed by
                          :salience-decay each cycle and merged by max with
                          new observation values into :observed-salience.
                          Learned reward salience lives separately in
                          :learned-salience and decays gently by
                          :learned-salience-decay (default 0.99; 1.0 disables)
                          so background items do not pin at the cap. Effective
                          :salience is max(learned, observed).
    :drives               map goal id -> drive
    :outcome-goals        map goal id -> signed outcome delta for association
                          learning (association uses |delta|, e.g. per-need
                          drive deltas from the agent loop). Absent/nil keeps
                          the reward-magnitude fallback broadcast to driven
                          goals; an explicit zero/empty map disables broadcast.
    :reward               scalar outcome valence; attention credit uses its
                          magnitude (wages/salience/assoc), while the loop's
                          policy/value/preference layers carry the sign.
                          Reward is credited to the previous cycle's focus
                          (:prev-focus), not the newly observed focus; on the
                          first cycle it falls back to the current focus.
  :precision-salience? (default false) with :precision (0..1 precision-norm)
  and :surprise (pre/post KL) maps scales observed salience by continuous
  precision gain; STI remains conserved by fund-paid wages.
  Order: decay learned and observed salience + goal associations, observe
  bottom-up salience/novelty, compute focus, pay wages from the fund for
  reward magnitude, learn goal associations (capped) and learned salience for
  the reward focus, collect rent, diffuse STI along links, update Hebbian
  links among the current focus, forget below-floor items, recompute focus,
  and remember it as :prev-focus. Returns [attn' info]."
  [attn {:keys [salience novelty drives outcome-goals reward reward-scale
                reward-focus-mode precision-salience? precision surprise]
         :or {reward 0.0 reward-scale 1.0}}]
  (let [prior-focus (vec (or (:prev-focus attn) []))
        decay (observed-decay attn)
        attn (-> attn decay-learned-salience decay-assoc!)
        attn (update attn :items
                     (fn [items]
                       (into {}
                             (for [[id item] items
                                   :let [learned (learned-salience item)
                                         observed (max 0.0 (* decay (observed-salience item)))]]
                               [id (assoc item
                                          :learned-salience learned
                                          :observed-salience observed
                                          :salience (effective-salience learned observed))]))))
        attn (apply-observed-salience
              attn salience
              {:precision-salience? precision-salience?
               :precision precision :surprise surprise})
        attn (reduce (fn [a [id v]]
                       (let [a (ensure-item a id)]
                         (assoc-in a [:items id :novelty] (double v))))
                     attn (or novelty {}))
        ;; bottom-up wages from the fund proportional to salience*novelty
        attn (let [u (into {} (for [[id item] (:items attn)]
                               [id (max 0.0 (* (double (:salience item))
                                               (double (:novelty item))))]))
                   total-u (reduce + 0.0 (vals u))
                   spend (* (double (:fund attn))
                            (max 0.0 (min 1.0 (* (double (:bottom-up-rate attn))
                                                  total-u))))]
               (if (and (pos? total-u) (pos? spend))
                 (reduce (fn [a [id v]]
                           (first (pay! a id (* spend (/ (double v) total-u)))))
                         attn u)
                 attn))
        drives (or drives {})
        focused (focus attn drives)
        reward-focus (reward-focus-ids attn prior-focus focused
                                       reward-focus-mode)
        [attn wages] (credit-focus! attn reward-focus
                                    {:drives drives
                                     :outcome-goals outcome-goals
                                     :reward reward
                                     :reward-scale reward-scale
                                     :assoc-decay? false})
        attn (collect-rent! attn)
        attn (diffuse! attn)
        attn (hebbian-update! attn focused)
        [attn forgotten] (forget! attn)
        focus' (focus attn drives)]
    [(assoc attn :prev-focus focus')
     {:focus focus' :wages wages :forgotten forgotten}]))
