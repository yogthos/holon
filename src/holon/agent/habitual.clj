(ns holon.agent.habitual
  "Fast habitual actor-critic / trace-enabled Q(λ) proposal over sparse joint
  SDRs. Generic opt-in module: sparse normalized Q weights with sparse
  eligibility traces (Q(lambda)), deterministic greedy proposal, and Bayesian
  arbiter proposal. `joint-sdr` composes block SDRs using the shared
  holon.sensorimotor feature-space descriptor so HTM/region/drive blocks share
  one indexed SDR. A feature is an index of that SDR, or the name of something
  that has none, as a place: any value but a number. `learn` applies normalized
  trace-enabled TD updates bounded by trace-cap/prune; all state is plain
  EDN-safe maps/vectors.

  What an action is worth is learned in `:weights`, from reward alone. What the
  agent chose when it was sure is learned in `:choice-weights`, by `distill`. A
  proposal goes by the sum of both."
  (:require [clojure.edn :as edn]
            [holon.agent.arbiter :as arbiter]
            [holon.numeric :as numeric]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(def schema-version 1)
(def defaults
  {:alpha 0.1 :gamma 0.9 :eta 0.05 :tau 1.0 :lambda 0.9
   :trace-cap 4096 :trace-prune 1.0e-8
   :trace-update-mode :replace :trace-max 1.0 :seed 20261219})

(defn- finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn- trace-update-settings [opts]
  (let [mode (or (:trace-update-mode opts) :replace)
        tmax (if (contains? opts :trace-max) (:trace-max opts) 1.0)
        mx (when (some? tmax) (double tmax))]
    (when-not (contains? #{:replace :accumulate} mode)
      (throw (ex-info "habitual :trace-update-mode must be :replace or :accumulate"
                      {:error :invalid-habitual :trace-update-mode mode})))
    (when-not (or (nil? mx) (and (finite-number? mx) (pos? mx)))
      (throw (ex-info "habitual :trace-max must be nil or positive finite"
                      {:error :invalid-habitual :trace-max tmax})))
    [mode mx]))

(defn make-habitual
  "Create a habitual learner. Options: :actions, :n-inputs, :alpha (default
  0.1), :gamma (0.9), :eta (0.05), :tau (1.0), :lambda (0.9 eligibility
  trace decay), :trace-cap (4096), :trace-prune (1e-8), :trace-update-mode
  (:replace or :accumulate), :trace-max (1.0 or nil), :seed."
  [{:keys [actions n-inputs alpha gamma eta tau lambda trace-cap trace-prune
           trace-update-mode trace-max seed]
    :or {alpha 0.1 gamma 0.9 eta 0.05 tau 1.0 lambda 0.9
         trace-cap 4096 trace-prune 1.0e-8 seed 20261219}
    :as opts}]
  (when-not (and (integer? actions) (pos? (long actions)))
    (throw (ex-info "habitual :actions must be a positive integer"
                    {:error :invalid-habitual :actions actions})))
  (when-not (and (integer? n-inputs) (pos? (long n-inputs)))
    (throw (ex-info "habitual :n-inputs must be a positive integer"
                    {:error :invalid-habitual :n-inputs n-inputs})))
  (doseq [[k v] [[:alpha alpha] [:gamma gamma] [:eta eta] [:tau tau]]]
    (when-not (and (finite-number? v) (pos? (double v)))
      (throw (ex-info (str "habitual :" (name k) " must be positive finite")
                      {:error :invalid-habitual :field k :value v}))))
  (when-not (and (finite-number? lambda) (<= 0.0 (double lambda) 1.0))
    (throw (ex-info "habitual :lambda must be in [0,1]"
                    {:error :invalid-habitual :lambda lambda})))
  (when-not (and (<= (double gamma) 1.0)
                 (integer? trace-cap) (pos? (long trace-cap)))
    (throw (ex-info "habitual trace parameters invalid"
                    {:error :invalid-habitual})))
  (let [[tmode tmax] (trace-update-settings
                      (cond-> {}
                        (contains? opts :trace-update-mode)
                        (assoc :trace-update-mode trace-update-mode)
                        (contains? opts :trace-max) (assoc :trace-max trace-max)))]
    {:schema-version schema-version
     :actions (long actions)
     :n-inputs (long n-inputs)
     :alpha (double alpha)
     :gamma (double gamma)
     :eta (double eta)
     :tau (double tau)
     :lambda (double lambda)
     :trace-cap (long trace-cap)
     :trace-prune (double trace-prune)
     :trace-update-mode tmode
     :trace-max tmax
     :rng-state (long seed)
     :weights {}
     :choice-weights {}
     :traces {}
     :trace-shares {}
     :step 0}))

(defn joint-sdr
  "Compose block SDRs into one sorted SDR using the shared feature-space
  descriptor."
  [descriptor blocks]
  (when-not (and (map? descriptor) (map? blocks))
    (throw (ex-info "joint-sdr needs descriptor and blocks maps"
                    {:error :invalid-habitual})))
  (when-let [unknown (seq (remove #(contains? (:blocks descriptor) %) (keys blocks)))]
    (throw (ex-info "joint-sdr unknown block id"
                    {:error :invalid-habitual :unknown (vec unknown)})))
  (sdr/sdr
   (for [[bid bits] blocks
         :let [b (get-in descriptor [:blocks bid])
               width (long (:width b))
               off (long (:offset b))]
         bit bits]
     (do
       (when-not (and (integer? bit) (<= 0 (long bit)) (< (long bit) width))
         (throw (ex-info "joint-sdr block bit out of range"
                         {:error :invalid-habitual :block bid :bit bit :width width})))
       (+ off (long bit))))))

(defn- check-phi
  "The features of `phi`, each of them once."
  [habitual phi]
  (let [n (long (:n-inputs habitual))
        names (when-not (sdr/sdr? phi) (distinct (remove number? phi)))
        p (if (sdr/sdr? phi) phi (sdr/sdr (filter number? phi)))]
    (when-not (every? #(and (>= (long %) 0) (< (long %) n)) p)
      (throw (ex-info "habitual feature index out of range"
                      {:error :invalid-habitual :feature-width n})))
    (if (seq names) (into (vec names) p) p)))

(defn- sparse-action-value [weights phi action]
  (let [row (get weights (long action) {})]
    (reduce + 0.0 (map (fn [f] (double (get row f 0.0))) phi))))

(defn action-values
  "Read-only vector of what speaks for every action on sparse features `phi`:
  its Q value, and on top what the choices that were made there add."
  [habitual phi]
  (let [phi (check-phi habitual phi)
        A (long (:actions habitual))]
    (mapv #(+ (double (sparse-action-value (:weights habitual) phi %))
              (double (sparse-action-value (:choice-weights habitual) phi %)))
          (range A))))

(defn- policy-probs [habitual vals]
  (let [A (long (:actions habitual))
        tau (double (:tau habitual))
        z (double-array A)]
    (dotimes [a A] (aset z a (/ (double (nth vals a)) tau)))
    (vec (numeric/softmax-region A z))))

(defn- proposal-choice [habitual _A greedy _explore?]
  [greedy (long (:rng-state habitual 1))])

(defn- proposal-result
  [{:keys [chosen greedy rng1 vals probs phi]}]
  {:action chosen
   :greedy-action greedy
   :rng-state rng1
   :explored? (not= chosen greedy)
   :scores (into {} (map-indexed (fn [a v] [a (double v)]) vals))
   :probs (into {} (map-indexed (fn [a p] [a (double p)]) probs))
   :values (vec (map double vals))
   :phi (vec phi)})

(defn propose
  "Fast habitual proposal for sparse features `phi`. Returns {:action
  :scores :probs :values :phi :rng-state}; read-only on the input habitual map.
  Exploration is sampled from the final unified policy posterior instead."
  ([habitual phi] (propose habitual phi {}))
  ([habitual phi {:keys [explore?] :or {explore? false}}]
   (let [phi (check-phi habitual phi)
         A (long (:actions habitual))
         vals (action-values habitual phi)
         greedy (long (numeric/argmax (double-array vals)))
         probs (policy-probs habitual vals)
         [chosen rng1] (proposal-choice habitual A greedy explore?)]
     (proposal-result {:chosen chosen :greedy greedy :rng1 rng1
                       :vals vals :probs probs :phi phi}))))

(defn- sparse-map [m kind]
  (cond
    (nil? m) {}
    (map? m) m
    :else (throw (ex-info (str "habitual " kind " map must be a map")
                          {:error :invalid-habitual :kind kind :value m}))))

(defn- check-sparse-index! [[idx limit] kind what data]
  (when-not (and (integer? idx) (>= (long idx) 0) (< (long idx) limit))
    (throw (ex-info (str "habitual " kind " " what " out of range") data)))
  (long idx))

(defn- normalize-sparse-row [row n-inputs kind action]
  (when-not (map? row)
    (throw (ex-info (str "habitual " kind " row must be a map")
                    {:error :invalid-habitual :action action :value row})))
  (reduce
   (fn [r [f v]]
     (let [f (if (number? f)
               (check-sparse-index!
                [f n-inputs] kind "feature"
                {:error :invalid-habitual :action action
                 :feature f :n-inputs n-inputs})
               f)]
       (when-not (finite-number? v)
         (throw (ex-info (str "habitual " kind " entry invalid")
                         {:error :invalid-habitual :action action
                          :feature f :value v})))
       (if (not= 0.0 (double v))
         (assoc r f (double v))
         r)))
   {} row))

(defn- normalize-sparse-map [m actions n-inputs kind]
  (reduce
   (fn [out [a row]]
     (let [a (check-sparse-index!
              [a actions] kind "action"
              {:error :invalid-habitual :action a :actions actions})]
       (assoc out a (normalize-sparse-row row n-inputs kind a))))
   {} (sparse-map m kind)))
(defn validate
  "Validate and normalize habitual learner state at external/snapshot
  boundaries, coercing sparse weight/trace maps and rejecting malformed rows."
  [habitual]
  (when-not (and (map? habitual) (= schema-version (:schema-version habitual)))
    (throw (ex-info "invalid habitual state"
                    {:error :invalid-habitual :value habitual})))
  (let [A (:actions habitual)
        n (:n-inputs habitual)]
    (when-not (and (integer? A) (pos? (long A)))
      (throw (ex-info "habitual :actions must be a positive integer"
                      {:error :invalid-habitual :actions A})))
    (when-not (and (integer? n) (pos? (long n)))
      (throw (ex-info "habitual :n-inputs must be a positive integer"
                      {:error :invalid-habitual :n-inputs n})))
    (let [A (long A) n (long n)]
      (assoc habitual
             :weights (normalize-sparse-map (:weights habitual) A n "weight")
             :choice-weights (normalize-sparse-map (:choice-weights habitual) A n "choice")
             :traces (normalize-sparse-map (:traces habitual) A n "trace")
             :trace-shares (normalize-sparse-map (:trace-shares habitual) A n
                                                 "trace share")))))

(defn snapshot
  "Validated EDN-safe deep snapshot of habitual learner state."
  [habitual]
  (-> (validate habitual) pr-str edn/read-string))

(defn restore
  "Validate and return a restored habitual learner snapshot."
  [snap]
  (validate snap))
(defn- max-sparse-action-value [weights phi ^long actions]
  (loop [a 1 best (double (sparse-action-value weights phi 0))]
    (if (< a actions)
      (let [v (double (sparse-action-value weights phi a))]
        (recur (inc a) (if (> v best) v best)))
      best)))

(defn- decay-sparse-traces [traces ^double decay ^double prune]
  (into {}
        (keep (fn [[a row]]
                (let [row' (into {}
                                 (keep (fn [[f v]]
                                         (let [nv (* decay (double v))]
                                           (when (> (Math/abs nv) prune)
                                             [f nv]))))
                                 row)]
                  (when (seq row') [a row']))))
        traces))

(defn- next-trace-value [old {:keys [mode max]}]
  (let [nv (if (= mode :replace) 1.0 (+ (double old) 1.0))]
    (if (some? max) (min (double max) nv) nv)))

(defn- add-sparse-active-traces [traces phi selected settings]
  (reduce (fn [tr f]
            (let [row (get tr selected {})]
              (assoc tr selected (assoc row f (next-trace-value (get row f 0.0) settings)))))
          traces phi))

(defn- add-shares
  "The features that are active together share one in all of every step they are
  in, however many they are, so that an error found later moves the value of
  each place by the same part. A trace that adds up has the mean of its shares."
  [shares traces phi selected mode]
  (let [share (/ 1.0 (max 1.0 (double (count phi))))
        before (when (= mode :accumulate) (get traces selected))]
    (assoc shares selected
           (reduce (fn [row f]
                     (let [n (double (get before f 0.0))]
                       (assoc row f (/ (+ (* n (double (get row f share))) share)
                                       (+ n 1.0)))))
                   (get shares selected {}) phi))))

(defn- shares-in [shares traces]
  (into {} (map (fn [[a row]] [a (select-keys (get shares a) (keys row))])) traces))

(defn without-traces
  "`habitual` where what follows says nothing about what was done before."
  [habitual]
  (assoc habitual :traces {} :trace-shares {}))

(defn- apply-row-weight-delta
  "Each feature of `row` gets its share of `step`. Those without one, as in a
  trace of older code, are taken as active together."
  [weights a row shares ^double step]
  (let [a (long a)
        old-row (get weights a {})
        even (/ 1.0 (max 1.0 (double (count row))))
        new-row (reduce (fn [r [f v]]
                          (let [nv (+ (double (get r f 0.0))
                                      (* step (double v)
                                         (double (get shares f even))))]
                            (if (>= (Math/abs nv) 1.0e-15)
                              (assoc r f nv)
                              (dissoc r f))))
                        old-row row)]
    (if (seq new-row)
      (assoc weights a new-row)
      (dissoc weights a))))

(defn- apply-sparse-weight-delta [weights traces shares ^double step]
  (reduce (fn [w [a row]]
            (apply-row-weight-delta w a row (get shares a) step))
          (or weights {})
          (or traces {})))

(defn- cap-and-prune-traces [traces ^long cap ^double prune]
  (let [entries (vec (for [[a row] traces [f v] row]
                       [(long a) f (double v)]))
        ;; equal ones are kept by action first, then by index, then by name
        capped (if (> (count entries) cap)
                 (vec (take cap (sort-by (fn [[a f v]]
                                           [(- (Math/abs v)) a (if (number? f) f Long/MAX_VALUE)
                                            (if (number? f) "" (pr-str f))])
                                         entries)))
                 entries)]
    (reduce (fn [m [a f v]]
              (if (> (Math/abs v) prune)
                (assoc-in m [a f] v)
                m))
            {} capped)))

(defn- trace-cut-settings [opts]
  (let [mode (or (:trace-cut-mode opts) :soft)
        d (double (or (:trace-cut-decay opts) 0.5))]
    (when-not (contains? #{:watkins :soft :keep} mode)
      (throw (ex-info "habitual :trace-cut-mode must be :watkins, :soft or :keep"
                      {:error :invalid-habitual :trace-cut-mode mode})))
    (when-not (and (finite-number? d) (pos? d) (<= d 1.0))
      (throw (ex-info "habitual :trace-cut-decay must be in (0,1]"
                      {:error :invalid-habitual :trace-cut-decay d})))
    [mode d]))

(defn- trace-base [{:keys [traces-in cut? decay prune opts]}]
  (let [[mode cut-decay] (trace-cut-settings opts)]
    (if (and cut? (= mode :watkins))
      {}
      (let [d (if (and cut? (= mode :soft))
                (* decay cut-decay) decay)]
        (if (== d 1.0)
          traces-in
          (decay-sparse-traces traces-in d prune))))))

(defn- validate-learn-args [habitual action opts]
  (let [A (long (:actions habitual))]
    (when-not (map? opts)
      (throw (ex-info "habitual learn opts must be a map"
                      {:error :invalid-habitual :opts opts})))
    (let [selected (long (or (:selected-action opts) action))]
      (when-not (and (integer? action) (integer? selected)
                     (>= selected 0) (< selected A))
        (throw (ex-info "habitual action out of range"
                        {:error :invalid-habitual :action action :actions A})))
      (when (contains? opts :greedy-action)
        (let [g (:greedy-action opts)]
          (when-not (and (integer? g) (>= (long g) 0) (< (long g) A))
            (throw (ex-info "habitual greedy action out of range"
                            {:error :invalid-habitual :greedy-action g
                             :actions A})))))
      selected)))

(defn learn
  "Apply one normalized Q(lambda) trace-enabled Watkins TD update for
  `action` with `reward` from `phi` to `next-phi` (terminal done? eliminates
  bootstrap and clears eligibility traces). Optional opts map: :selected-action
  (defaults to action), :greedy-action (validated behavior greedy action),
  :cut-traces? (force Watkins trace cut when selected action was strictly
  suboptimal at decision time). Strictly suboptimal actions cut traces before
  adding current features; tied actions do not. Sparse weights and eligibility
  traces stay as EDN-safe nested maps and are updated directly with sparse
  Watkins semantics (no dense actions*n-inputs arrays or scans per call).
  Updates touch only traced weight entries in O(|traces|) with inline
  zero-pruning and share untouched rows; full sparse-map validation/coercion
  happens at validate/snapshot/restore boundaries, trace-cap/prune stay
  bounded and snapshot/restore stays EDN-safe. A step counts as one if it taught
  something: with nothing active, now or before, it did not."
  ([habitual phi action reward next-phi done?]
   (learn habitual phi action reward next-phi done? nil))
  ([habitual phi action reward next-phi done? opts]
   (let [phi (check-phi habitual phi)
         next-phi (check-phi habitual next-phi)
         A (long (:actions habitual))
         opts (or opts {})
         selected (validate-learn-args habitual action opts)
         _ (when-not (finite-number? reward)
             (throw (ex-info "habitual reward must be finite"
                             {:error :invalid-habitual :reward reward})))
         gamma (double (:gamma habitual))
         eta (* (double (:eta habitual)) (double (get opts :eta-scale 1.0)))
         weights (sparse-map (:weights habitual) "weight")
         traces-in (sparse-map (:traces habitual) "trace")
         decay (* gamma (double (:lambda habitual 0.9)))
         prune (double (:trace-prune habitual 1.0e-8))
         cap (long (:trace-cap habitual 4096))
         qsa (double (sparse-action-value weights phi selected))
         maxq (double (max-sparse-action-value weights phi A))
         next-max (if done? 0.0
                      (double (max-sparse-action-value weights next-phi A)))
         td (+ (double reward) (* gamma next-max) (- qsa))
         cut? (or (boolean (:cut-traces? opts)) (< qsa maxq))
         base-traces (trace-base {:traces-in traces-in :cut? cut?
                                  :decay decay :prune prune :opts opts})
         [tmode tmax] (trace-update-settings
                       (merge (select-keys habitual [:trace-update-mode :trace-max])
                              (select-keys opts [:trace-update-mode :trace-max])))
         with-active (add-sparse-active-traces
                      base-traces phi selected {:mode tmode :max tmax})
         shares (add-shares (sparse-map (:trace-shares habitual) "trace share")
                            base-traces phi selected tmode)
         step (* eta td)
         weights' (apply-sparse-weight-delta weights with-active shares step)
         traces' (if done? {} (cap-and-prune-traces with-active cap prune))]
     (-> habitual
         (assoc :weights weights'
                :traces traces'
                :trace-shares (shares-in shares traces')
                :step (cond-> (long (:step habitual)) (seq with-active) inc)
                :last-td td
                :last-q-delta td
                :last-v-delta td)
         (dissoc :critic)))))

(defn- convert-id-map [m vf]
  (into {}
        (for [[k v] m]
          (if (integer? k)
            [(long k) (vf v)]
            (throw (ex-info "arbiter action ids must be integers"
                            {:error :invalid-habitual :id k}))))))

(defn- convert-action-map [m] (convert-id-map m double))

(defn arbiter-proposal
  "Select a proposal from an existing Bayesian arbiter over sparse features
  `features-by-id` (action ids must be numeric action indices), preserving
  posterior means, variances, sds and precisions. The vote is by the means, so
  nothing is drawn, whatever `:explore` says, and `arb` stays as it is."
  [arb features-by-id]
  (let [[_ info] (arbiter/select (assoc arb :explore :greedy) features-by-id)
        chosen (:chosen info)]
    (when-not (integer? chosen)
      (throw (ex-info "arbiter action ids must be integer action indices"
                      {:error :invalid-habitual :chosen chosen})))
    [arb {:action (long chosen)
          :chosen (long chosen)
          :scores (convert-id-map (:scores info) double)
          :means (convert-id-map (:means info) double)
          :vars (convert-id-map (:vars info) double)
          :sds (convert-id-map (:sds info) double)
          :precisions (convert-id-map (:precisions info) double)
          :feature-counts (convert-id-map (:feature-counts info) long)
          :prior-var (double (:prior-var arb 0.01))}]))


(defn- distill-options [opts]
  (let [defaults {:rate 0.0 :min-confidence 0.75 :min-margin 0.1
                  :max-uncertainty 0.25 :max-delta 0.1}
        cfg (merge defaults (select-keys (or opts {}) (keys defaults)))
        vals (into {}
                   (for [[k v] cfg]
                     (if (and (number? v) (finite-number? v))
                       [k (double v)]
                       (throw (ex-info "habitual distill options must be finite numbers"
                                       {:error :invalid-habitual :field k :value v})))))]
    (when-not (and (<= 0.0 (:rate vals) 1.0)
                   (<= 0.0 (:min-confidence vals) 1.0)
                   (<= 0.0 (:max-uncertainty vals) 1.0)
                   (>= (:min-margin vals) 0.0)
                   (pos? (:max-delta vals)))
      (throw (ex-info "habitual distill options out of range"
                      {:error :invalid-habitual :options vals})))
    vals))

(defn- normalize-target [raw A]
  (let [vals (cond
               (map? raw) (mapv #(double (get raw % 0.0)) (range A))
               (sequential? raw) (mapv double raw)
               :else nil)
        valid? (and vals (= (long A) (count vals))
                    (every? #(and (finite-number? %) (>= (double %) 0.0)) vals))
        total (if valid? (reduce + 0.0 vals) 0.0)]
    (when (and valid? (pos? total))
      (mapv #(/ (double %) total) vals))))

(defn- distill-gate [opt selection target]
  (and target
       (>= (apply max target) (:min-confidence opt))
       (>= (double (or (:margin selection) 0.0)) (:min-margin opt))
       (<= (double (or (:uncertainty selection) 0.0)) (:max-uncertainty opt))))

(defn- distill-row [weights a delta {:keys [phi max-delta]}]
  (let [clipped (max (- (double max-delta))
                     (min (double max-delta) (double delta)))]
    (if (< (Math/abs clipped) 1.0e-15)
      weights
      (apply-row-weight-delta
       weights a (zipmap phi (repeat 1.0)) nil clipped))))

(defn- distill-weights [habitual {:keys [probs target phi rate max-delta]}]
  (reduce (fn [w a]
            (let [delta (* (double rate)
                           (- (double (nth target a))
                              (double (get probs a 0.0))))]
              (distill-row w a delta {:phi phi :max-delta max-delta})))
          (or (:choice-weights habitual) {})
          (range (long (:actions habitual)))))

(defn- distill-update [habitual {:keys [phi selection opt target]}]
  (let [phi (check-phi habitual phi)
        probs (policy-probs habitual (action-values habitual phi))
        weights (distill-weights
                 habitual {:probs probs :target target :phi phi
                           :rate (:rate opt) :max-delta (:max-delta opt)})]
    (assoc habitual
           :choice-weights weights
           :distill-step (inc (long (or (:distill-step habitual) 0)))
           :last-distill {:confidence (double (apply max target))
                          :margin (double (or (:margin selection) 0.0))
                          :uncertainty (double (or (:uncertainty selection) 0.0))})))

(defn distill
  "Pure clipped policy distillation toward a confident unified policy posterior.
  `selection` supplies :action-probs (or :probs), :margin and :uncertainty;
  opts: :rate (default 0.0 no-op), :min-confidence, :min-margin,
  :max-uncertainty gates, :max-delta per-update clip. Sparse `:choice-weights`
  update by rate * (target_a - policy_a) clipped to max-delta total per action
  and divided by max(1, count distinct active features in `phi`) per active
  feature, matching `learn` feature-count normalization; untouched rows are
  shared and EDN-safe habitual state is returned. What an action is worth is
  not touched. Where nothing is active there is nothing to learn."
  [habitual phi selection opts]
  (let [opt (distill-options opts)
        target (when (pos? (:rate opt))
                 (normalize-target (or (:action-probs selection)
                                       (:probs selection))
                                   (long (:actions habitual))))]
    (if (and (seq phi) (pos? (:rate opt)) (distill-gate opt selection target))
      (distill-update habitual {:phi phi :selection selection
                                :opt opt :target target})
      habitual)))
