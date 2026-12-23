(ns holon.region.belief-action-model
  "Action-conditioned discrete belief models: shared transition Dirichlet
  counts plus either the frozen legacy v1 flat outcome index or opt-in v2
  independent observation modalities with per-modality Dirichlet tables.
  Pure, deterministic and EDN-safe."
  (:require [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def action-model-schema-version 1)
(def factored-action-model-schema-version 2)
(def prepared-cache-key (keyword "holon.region.belief" "prepared-cache"))

(defn- invalid!
  ([msg] (invalid! msg {}))
  ([msg data] (throw (ex-info msg (merge {:error :invalid-action-model} data)))))

(defn factored-action-model? [model]
  (and (map? model)
       (= factored-action-model-schema-version (:schema-version model))
       (= :factored (:mode model))))

(defn prepared-cache-holder [model]
  (get (meta model) prepared-cache-key))

(defn with-prepared-cache [model prep]
  (with-meta model (assoc (meta model) prepared-cache-key (volatile! prep))))

(defn reset-prepared-cache [model]
  (with-prepared-cache model nil))

(defn- validate-action-model-extras!
  [{:keys [states active-state-indices novelty-prior]}]
  (when (some? active-state-indices)
    (let [S (long states)
          idxs (vec active-state-indices)]
      (when-not (and (every? #(and (integer? %) (<= 0 (long %) (dec S))) idxs)
                     (= (count idxs) (count (distinct idxs))))
        (invalid! "action model active-state-indices invalid"
                  {:active-state-indices active-state-indices}))))
  (when (some? novelty-prior)
    (when-not (and (canon/finite-number? novelty-prior)
                   (pos? (double novelty-prior)))
      (invalid! "action model novelty-prior must be positive finite"
                {:novelty-prior novelty-prior})))
  true)

(defn set-active-state-indices [model indices]
  (let [idxs (vec (sort (distinct (map long indices))))]
    (validate-action-model-extras! {:states (:states model)
                                    :active-state-indices idxs})
    (if (= idxs (:active-state-indices model))
      model
      (reset-prepared-cache (assoc model :active-state-indices idxs)))))

(defn- action-model-int [label x]
  (if (and (integer? x) (pos? (long x)))
    (long x)
    (invalid! (str "action model " label " must be a positive integer")
              {:field label :value x})))

(defn- modality-precision [id m]
  (let [raw (:precision m 1.0) p (double raw)]
    (when-not (and (canon/finite-number? raw) (>= p 0.0))
      (invalid! "modality precision must be finite non-negative"
                {:modality id :precision raw}))
    p))

(defn- positive-K [id K0]
  (if (and (integer? K0) (pos? (long K0)))
    (long K0)
    (invalid! "action model modality requires positive :K" {:modality id :K K0})))

(defn- check-modality-K! [id type K m]
  (when (and (= type :binary) (not= 2 K))
    (invalid! "binary modality must have K=2" {:modality id :K K}))
  (when (and (= type :count) (:max-count m)
             (not= K (inc (long (:max-count m)))))
    (invalid! "count modality K must equal max-count + 1"
              {:modality id :K K :max-count (:max-count m)}))
  K)

(defn- modality-K [id type m]
  (let [K0 (or (:K m)
               (when (= type :count) (some-> (:max-count m) long inc)))
        K (positive-K id K0)]
    (check-modality-K! id type K m)))

(defn- normalize-modality [m]
  (when-not (map? m)
    (invalid! "action model modality must be a map" {:modality m}))
  (let [id (:id m)
        type (or (:type m) :categorical)]
    (when (nil? id)
      (invalid! "action model modality requires :id" {:modality m}))
    (when-not (contains? #{:categorical :binary :count} type)
      (invalid! "action model modality type invalid"
                {:modality id :type type}))
    (assoc m :type type
           :K (modality-K id type m)
           :precision (modality-precision id m))))

(defn- normalize-modalities [raw]
  (when-not (and (sequential? raw) (seq raw))
    (invalid! "factored action model requires non-empty :modalities"
              {:modalities raw}))
  (let [ms (mapv normalize-modality raw)
        dups (->> (map :id ms) frequencies
                  (filter #(> (long (val %)) 1)) (map key) vec)]
    (when (seq dups)
      (invalid! "action model modality ids must be unique" {:ids dups}))
    ms))

(defn- factored-modalities [opts]
  (cond
    (contains? opts :modalities) (normalize-modalities (:modalities opts))
    (contains? opts :outcome-schema)
    (let [schema (:outcome-schema opts)]
      (when-not (and (map? schema) (= :factored (:mode schema)))
        (invalid! "action model :outcome-schema must be factored schema v2"
                  {:outcome-schema schema}))
      (normalize-modalities (:modalities schema)))
    :else nil))

(defn- parse-prior-forget [opts]
  (let [{:keys [prior forget] :or {prior 1.0 forget 0.99}} opts
        p (double prior)
        r (double forget)]
    (when-not (and (number? prior) (== p p) (> p 0.0)
                   (< (Math/abs p) Double/POSITIVE_INFINITY))
      (invalid! "action model :prior must be a positive finite number"
                {:prior prior}))
    (when-not (and (number? forget) (== r r) (<= 0.0 r 1.0))
      (invalid! "action model :forget must be in [0,1]" {:forget forget}))
    [p r]))

(defn- attach-options [model opts]
  (let [idxs (some->> (:active-state-indices opts) (map long) distinct sort vec)
        model (cond-> model
                (some? (:active-state-indices opts))
                (assoc :active-state-indices idxs)
                (some? (:novelty-prior opts))
                (assoc :novelty-prior (double (:novelty-prior opts)))
                (some? (:prior-table opts))
                (assoc :prior-table (:prior-table opts)))]
    (with-meta model {prepared-cache-key (volatile! nil)})))

;; Transition counts are kept as {index count}, index = (a*S + s)*S + s', for
;; the transitions that were seen. Models saved as a full vector still work.
(defn- count-at ^double [counts i]
  (double (get counts i 0.0)))

(defn sparse-counts
  "Transition counts as {index count}, also if they were saved as a vector."
  [counts]
  (if (map? counts)
    counts
    (into {} (keep-indexed (fn [i c] (when-not (zero? (double c)) [i c]))) counts)))

(defn- build-legacy [opts dims]
  (let [{:keys [A S O p r]} dims]
    {:schema-version action-model-schema-version :type :action-model
     :actions A :states S :outcomes O :prior p :forget r
     :transition-counts {}
     :outcome-counts (vec (repeat (* A S O) 0.0)) :observations 0}))

(defn- build-factored [dims modalities]
  (let [{:keys [A S p r]} dims]
    {:schema-version factored-action-model-schema-version :mode :factored
     :type :action-model :actions A :states S :modalities modalities
     :prior p :forget r
     :transition-counts {}
     :modality-counts
     (into {} (for [m modalities]
                [(:id m) (vec (repeat (* A S (:K m)) 0.0))]))
     :observations 0}))

(defn make-action-model
  "Create an action model. Legacy input uses :outcomes positive int and
  returns frozen schema v1 flat outcome counts. Factored input supplies
  :modalities or a factored :outcome-schema and returns schema v2 with
  independent per-modality Dirichlet count tables."
  [opts]
  (when-not (map? opts)
    (invalid! "action model options must be a map" {:opts opts}))
  (let [modalities (factored-modalities opts)
        A (action-model-int :actions (:actions opts))
        S (action-model-int :states (:states opts))
        [p r] (parse-prior-forget opts)]
    (validate-action-model-extras!
     {:states S
      :active-state-indices (:active-state-indices opts)
      :novelty-prior (:novelty-prior opts)})
    (when (and modalities (contains? opts :outcomes))
      (invalid! "action model cannot mix :outcomes and factored modalities"))
    (if modalities
      (attach-options (build-factored {:A A :S S :p p :r r} modalities) opts)
      (let [O (action-model-int :outcomes (:outcomes opts))]
        (attach-options (build-legacy opts {:A A :S S :O O :p p :r r}) opts)))))

(defn- count-vector? [v n]
  (and (sequential? v) (= (long n) (count v))))

(defn- valid-count-vector? [v n]
  (and (count-vector? v n)
       (every? #(and (canon/finite-number? %) (>= (double %) 0.0)) v)))

;; the values are only looked at when `each?`
(defn- transition-counts? [counts n each?]
  (if (map? counts)
    (or (not each?)
        (every? (fn [[i c]] (and (integer? i) (< -1 (long i) (long n))
                                 (canon/finite-number? c) (>= (double c) 0.0)))
                counts))
    ((if each? valid-count-vector? count-vector?) counts n)))

(defn- validate-modality-counts! [model A S ms valid?]
  (let [mcs (:modality-counts model) ids (set (map :id ms))]
    (when-not (and (map? mcs) (= ids (set (keys mcs))))
      (invalid! "factored action model modality-counts keys invalid"
                {:expected ids :got (when (map? mcs) (set (keys mcs)))}))
    (doseq [m ms :let [mid (:id m) n (* A S (long (:K m)))]]
      (when-not (valid? (get mcs mid) n)
        (invalid! "factored action model modality count length invalid"
                  {:modality mid :expected n})))))

(defn- validate-factored-model! [model valid?]
  (let [A (long (:actions model))
        S (long (:states model))
        ms (normalize-modalities (:modalities model))]
    (when-not (and (= :factored (:mode model))
                   (= :action-model (:type model))
                   (integer? (:actions model)) (pos? A)
                   (integer? (:states model)) (pos? S))
      (invalid! "invalid factored action model header" {:model model}))
    (when-not (transition-counts? (:transition-counts model) (* A S S)
                                  (identical? valid? valid-count-vector?))
      (invalid! "factored action model transition-counts invalid"
                {:expected (* A S S)}))
    (validate-modality-counts! model A S ms valid?)
    (when-not (and (integer? (:observations model 0))
                   (not (neg? (long (:observations model 0)))))
      (invalid! "factored action model observations invalid"
                {:observations (:observations model)}))
    (validate-action-model-extras! model)
    model))

(defn- check-legacy-model [model]
  (when-not (and (map? model) (= :action-model (:type model)))
    (invalid! "expected an action model" {}))
  (when-not (= action-model-schema-version (:schema-version model))
    (invalid! "unsupported action model schema version"
              {:schema-version (:schema-version model)}))
  (validate-action-model-extras! model)
  model)

(defn- check-action-model
  "Checks the shape only, because every row access comes through here and the
  tables grow with the square of the states. Updates keep counts valid."
  [model]
  (if (factored-action-model? model)
    (validate-factored-model! model count-vector?)
    (check-legacy-model model)))

(defn validate-action-model
  "Checks the shape and every count. For models from outside: restored,
  supplied, or about to be merged."
  [model]
  (if (factored-action-model? model)
    (validate-factored-model! model valid-count-vector?)
    (check-legacy-model model)))

(defn- check-action-state [model action state]
  (check-action-model model)
  (let [A (long (:actions model))
        S (long (:states model))
        a (long action) s (long state)]
    (when-not (and (>= a 0) (< a A))
      (invalid! "action model action out of range"
                {:action action :actions A}))
    (when-not (and (>= s 0) (< s S))
      (invalid! "action model state out of range"
                {:state state :states S}))
    [a s]))

(defn- check-outcome-index [model action state outcome]
  (let [[a s] (check-action-state model action state)
        O (long (:outcomes model))
        o (long outcome)]
    (when-not (and (integer? outcome) (>= o 0) (< o O))
      (invalid! "action model outcome out of range"
                {:outcome outcome :outcomes O}))
    [a s o]))

(defn- check-next-state [model next-state]
  (let [S (long (:states model)) s' (long next-state)]
    (when-not (and (>= s' 0) (< s' S))
      (invalid! "action model next-state out of range"
                {:next-state next-state :states S}))
    s'))

(defn- modality-by-id [model mid]
  (some #(when (= mid (:id %)) %) (:modalities model)))

(defn- check-outcome-map [model outcomes]
  (when-not (map? outcomes)
    (invalid! "factored action model outcome must be a modality map"
              {:outcome outcomes}))
  (let [ms (:modalities model) ids (set (map :id ms))]
    (when-not (= ids (set (keys outcomes)))
      (invalid! "factored outcome modalities must match model"
                {:expected ids :got (set (keys outcomes))}))
    (doseq [m ms :let [mid (:id m) o (get outcomes mid) K (long (:K m))]]
      (when-not (and (integer? o) (<= 0 (long o) (dec K)))
        (invalid! "factored outcome out of range"
                  {:modality mid :outcome o :K K})))
    (into {} (for [m ms] [(:id m) (long (get outcomes (:id m)))]))))

(defn- scale-slice [counts offset n factor]
  (if (== (double factor) 1.0)
    counts
    (let [r (double factor)]
      (reduce (fn [v k]
                (let [idx (+ offset (long k))]
                  (assoc v idx (* r (double (nth v idx))))))
              counts (range (long n))))))

;; `nil` counts for a row that is not there, so nothing is stored for it
(defn- scale-row [counts offset n factor]
  (if (== (double factor) 1.0)
    counts
    (let [offset (long offset) r (double factor)]
      (reduce (fn [v k]
                (let [idx (+ offset (long k))]
                  (if-let [c (get v idx)] (assoc v idx (* r (double c))) v)))
              counts (range (long n))))))

(defn- refresh-updated-cache [model old-model action state]
  (let [holder (prepared-cache-holder old-model)
        prep (when holder @holder)]
    (if (and holder prep)
      (if-let [updater (resolve 'holon.agent.efe/update-prepared-cache)]
        (updater {:model model :prep prep :action action :state state})
        (reset-prepared-cache model))
      (with-prepared-cache model nil))))

(defn- union-active-indices [model s s']
  (when (contains? model :active-state-indices)
    (vec (sort (distinct (conj (vec (:active-state-indices model)) s s'))))))

(defn- finish-update [model updated old-model {:keys [a s s']}]
  (let [active' (union-active-indices model s s')]
    (if (and active' (not= active' (:active-state-indices model)))
      (reset-prepared-cache (assoc updated :active-state-indices active'))
      (refresh-updated-cache updated old-model a s))))

(defn- update-legacy [model {:keys [action state next-state outcome]}]
  (let [[a s o] (check-outcome-index model action state outcome)
        S (long (:states model)) O (long (:outcomes model))
        s' (check-next-state model next-state)
        r (double (:forget model))
        t-base (* (+ (* a S) s) S)
        o-base (* (+ (* a S) s) O)
        tc (:transition-counts model)
        oc (:outcome-counts model)
        tc' (scale-row tc t-base S r)
        oc' (scale-slice oc o-base O r)
        tidx (+ t-base s') oidx (+ o-base o)
        updated (assoc model
                       :transition-counts
                       (assoc tc' tidx (inc (count-at tc' tidx)))
                       :outcome-counts
                       (assoc oc' oidx (inc (double (nth oc' oidx))))
                       :observations (inc (long (:observations model 0))))]
    (finish-update model updated model {:a a :s s :s' s'})))

(defn- update-factored-modalities [model {:keys [a s outcomes factor]}]
  (let [S (long (:states model)) r (double factor)]
    (reduce-kv
     (fn [m mid o]
       (let [mrec (modality-by-id model mid)
             K (long (:K mrec))
             offset (* (+ (* a S) s) K)
             counts (get m mid)
             counts' (scale-slice counts offset K r)
             idx (+ offset (long o))]
         (assoc m mid (assoc counts' idx (inc (double (nth counts' idx)))))))
     (:modality-counts model) outcomes)))

(defn- update-factored [model {:keys [action state next-state outcome]}]
  (let [[a s] (check-action-state model action state)
        S (long (:states model))
        s' (check-next-state model next-state)
        outcomes (check-outcome-map model outcome)
        r (double (:forget model))
        t-base (* (+ (* a S) s) S)
        tc (:transition-counts model)
        tc' (scale-row tc t-base S r)
        tidx (+ t-base s')
        mcs' (update-factored-modalities
              model {:a a :s s :outcomes outcomes :factor r})
        updated (assoc model
                       :transition-counts
                       (assoc tc' tidx (inc (count-at tc' tidx)))
                       :modality-counts mcs'
                       :observations (inc (long (:observations model 0))))]
    (finish-update model updated model {:a a :s s :s' s'})))

(defn update-action-model [model input]
  (if (factored-action-model? model)
    (update-factored model input)
    (update-legacy model input)))

(defn- scale-all [v r]
  (cond (== r 1.0) v
        (map? v) (if (zero? r) {} (update-vals v #(* r (double %))))
        :else (mapv #(* r (double %)) v)))

(defn forget-action-model [model factor]
  (check-action-model model)
  (let [r (double factor)]
    (when-not (and (number? factor) (== r r) (<= 0.0 r 1.0))
      (invalid! "action model forgetting factor must be in [0,1]"
                {:factor factor}))
    (if (== r 1.0)
      model
      (reset-prepared-cache
       (cond-> (assoc model
                      :transition-counts (scale-all (:transition-counts model) r))
         (factored-action-model? model)
         (assoc :modality-counts
                (into {} (for [[mid v] (:modality-counts model)]
                           [mid (scale-all v r)])))
         (not (factored-action-model? model))
         (assoc :outcome-counts (scale-all (:outcome-counts model) r)))))))

(defn shock-discount-action-model [model factor]
  (forget-action-model model factor))

(defn- discount-modalities [model a s r]
  (let [S (long (:states model))]
    (into {}
          (for [[mid v] (:modality-counts model)
                :let [K (long (:K (modality-by-id model mid)))
                      offset (* (+ (* a S) s) K)]]
            [mid (scale-slice v offset K r)]))))

(defn- discount-row-map [model a s r]
  (let [S (long (:states model))
        t-base (* (+ (* a S) s) S)
        tc (scale-row (:transition-counts model) t-base S r)
        factored? (factored-action-model? model)
        mcs (when factored? (discount-modalities model a s r))
        oc (when-not factored?
             (let [O (long (:outcomes model))
                   o-base (* (+ (* a S) s) O)]
               (scale-slice (:outcome-counts model) o-base O r)))]
    (cond-> (assoc model :transition-counts tc)
      mcs (assoc :modality-counts mcs)
      oc (assoc :outcome-counts oc))))

(defn discount-model-row [model {:keys [factor action state]}]
  (check-action-model model)
  (let [[a s] (check-action-state model action state)
        r (double factor)]
    (when-not (and (number? factor) (== r r) (<= 0.0 r 1.0))
      (invalid! "action model shock factor must be in [0,1]" {:factor factor}))
    (if (== r 1.0)
      model
      (reset-prepared-cache (discount-row-map model a s r)))))

(def compatible-keys
  [:schema-version :mode :actions :states :outcomes :modalities
   :prior :forget :active-state-indices :novelty-prior :prior-table])

(defn compatible? [a b]
  (let [a (validate-action-model a)
        b (validate-action-model b)]
    (= (select-keys a compatible-keys)
       (select-keys b compatible-keys))))

(defn- combine-modality-counts [a b]
  (into {} (for [m (:modalities a)
                 :let [mid (:id m)]]
             [mid (mapv + (get (:modality-counts a) mid)
                        (get (:modality-counts b) mid))])))

(defn combine-action-models [a b]
  (if-not (compatible? a b)
    [nil :incompatible]
    [(reset-prepared-cache
      (cond-> (assoc a
                     :transition-counts
                     (merge-with + (sparse-counts (:transition-counts a))
                                 (sparse-counts (:transition-counts b)))
                     :observations (+ (long (:observations a 0))
                                      (long (:observations b 0))))
        (factored-action-model? a)
        (assoc :modality-counts (combine-modality-counts a b))
        (not (factored-action-model? a))
        (assoc :outcome-counts
               (mapv + (:outcome-counts a) (:outcome-counts b)))))
     :combined]))

(defn- dirichlet-probs [counts prior offset n]
  (canon/dirichlet-vector counts (double prior) (long offset) (long n)))

(defn- checked-prior-vector [prior n]
  (when (some? prior)
    (when-not (and (sequential? prior) (= (long n) (count prior))
                   (every? #(and (canon/finite-number? %) (pos? (double %))) prior))
      (invalid! "structured Dirichlet prior has wrong shape or non-positive mass"
                {:prior prior :size n}))
    (mapv double prior)))

(defn- outcome-prior-vector [model action state n]
  (let [group (get-in model [:prior-table :group-of state])]
    (checked-prior-vector
     (get-in model [:prior-table :outcomes group action]) n)))

(defn- modality-prior-vector [model modality action state n]
  (let [group (get-in model [:prior-table :group-of state])]
    (checked-prior-vector
     (get-in model [:prior-table :modalities group modality action]) n)))

(defn- dirichlet-vector-probs [counts priors offset]
  (let [offset (long offset)
        alphas (mapv (fn [i prior]
                       (+ (double prior) (double (nth counts (+ offset i)))))
                     (range (count priors)) priors)
        total (reduce + 0.0 alphas)]
    (mapv #(/ (double %) total) alphas)))

(defn- visited-states
  "The states an action was seen to lead to from here."
  [model ^long base]
  (let [counts (:transition-counts model)]
    (into [] (remove #(zero? (count-at counts (+ base (long %)))))
          (range (long (:states model))))))

(defn- row-base ^long [model a s]
  (let [S (long (:states model))]
    (* (+ (* (long a) S) (long s)) S)))

(defn- stay-bias [model a s]
  (when (:active-state-indices model)
    (when-let [group (get-in model [:prior-table :group-of s])]
      (some-> (get-in model [:prior-table :stay-bias group a])
              (checked-prior-vector 2)))))

(defn- row-of
  "See `transition-row`. `visited` are the states counted in the row."
  [model a s visited]
  (let [S (long (:states model))
        base (row-base model a s)
        counts (:transition-counts model)
        prior (double (:prior model))
        bias (stay-bias model a s)
        ;; without a list of the known states, every state is one
        listed (some-> (:active-state-indices model) set)
        singled (cond-> visited
                  (and bias (not (some #{s} visited))) (conj s))
        n-known (if listed
                  (+ (count listed) (count (remove listed singled)))
                  S)
        ;; the bias weighs staying against leaving; leaving is shared by all the
        ;; places there are to go to, else it would grow with their number.
        ;; It says where the prior weight goes, not how much there is of it
        others (dec n-known)
        k (if bias (/ (* prior n-known) (double (reduce + bias))) 1.0)
        stay (if bias (* k (double (first bias))) prior)
        other (cond (nil? bias) prior
                    (pos? others) (* k (/ (double (second bias)) others))
                    :else 0.0)
        unseen (- S n-known)
        novelty (if (pos? unseen) (double (or (:novelty-prior model) prior)) 0.0)
        alpha (fn [i] (+ (if (= i s) stay other) (count-at counts (+ base (long i)))))
        total (+ (* other (- n-known (count singled))) novelty
                 (double (reduce + 0.0 (map alpha singled))))]
    {:to singled
     :p (mapv #(/ (double (alpha %)) total) singled)
     :known (/ other total)
     :unseen (if (pos? unseen) (/ novelty unseen total) 0.0)}))

(defn- given-row [probs]
  (let [to (into [] (remove #(zero? (double (nth probs %)))) (range (count probs)))]
    {:to to :p (mapv #(double (nth probs %)) to) :known 0.0 :unseen 0.0}))

(defn transition-row
  "Where an action leads, without spelling out what was never seen: `:to` are
  the states it led to and `:p` their probabilities. Every other known state
  has probability `:known`, and every unused one `:unseen`."
  [model action state]
  (let [[a s] (check-action-state model action state)]
    (if-let [given (get-in model [:context-transition-probs [a s]])]
      (given-row given)
      (row-of model a s (visited-states model (row-base model a s))))))

(defn- alpha-groups
  "The Dirichlet parameters of a row, equal ones together as [value how-many].
  Unused capacity counts as one more outcome, not as something to learn about."
  [model a s visited]
  (let [S (long (:states model))
        base (row-base model a s)
        counts (:transition-counts model)
        prior (double (:prior model))
        active (:active-state-indices model)
        others (if active (count (reduce disj (set active) visited)) (- S (count visited)))
        unseen (- S (count visited) others)]
    (cond-> (mapv (fn [i] [(+ prior (count-at counts (+ base (long i)))) 1]) visited)
      (pos? others) (conj [prior others])
      (pos? unseen) (conj [(double (or (:novelty-prior model) prior)) 1]))))

(defn transition-alphas
  "`transition-row-alphas` with equal values together, as [value how-many]."
  [model action state]
  (let [[a s] (check-action-state model action state)]
    (alpha-groups model a s (visited-states model (row-base model a s)))))

(defn transition-table
  "`transition-row` and `transition-alphas` for all actions and states, as
  [action][state] {:row :alphas}. Looks at what was counted, not at everything
  that could have been."
  [model]
  (check-action-model model)
  (let [A (long (:actions model)) S (long (:states model))
        visited (reduce-kv (fn [acc i c]
                             (if (zero? (double c))
                               acc
                               (update acc (quot (long i) S) (fnil conj []) (rem (long i) S))))
                           {} (sparse-counts (:transition-counts model)))]
    (vec (for [a (range A)]
           (vec (for [s (range S)]
                  (let [visited (vec (sort (get visited (+ (* a S) s) [])))
                        given (get-in model [:context-transition-probs [a s]])]
                    {:row (if given (given-row given) (row-of model a s visited))
                     :alphas (alpha-groups model a s visited)})))))))

(defn row-probs
  "A `transition-row` spelled out for every state."
  [model {:keys [to p known unseen]}]
  (let [S (long (:states model))
        start (if-let [active (:active-state-indices model)]
                (reduce #(assoc %1 %2 known) (vec (repeat S unseen)) active)
                (vec (repeat S known)))]
    (reduce (fn [row [i q]] (assoc row i q)) start (map vector to p))))

(defn transition-probs [model action state]
  (if-let [given (get-in model [:context-transition-probs [(long action) (long state)]])]
    (do (check-action-state model action state) (vec given))
    (row-probs model (transition-row model action state))))

(defn transition-row-alphas
  "Dirichlet parameters of a transition row, over the same outcomes as
  `transition-probs`: every known state, and one entry for all the states not
  seen yet. Unused capacity is not something left to learn about."
  [model action state]
  (check-action-model model)
  (let [[a s] (check-action-state model action state)
        S (long (:states model))
        prior (double (:prior model))
        base (* (+ (* a S) s) S)
        counts (:transition-counts model)
        alpha (fn [i] (+ prior (count-at counts (+ base (long i)))))]
    (if-let [active (:active-state-indices model)]
      (let [counted (visited-states model base)
            known (sort (into (set active) counted))]
        (cond-> (mapv alpha known)
          (< (count known) S)
          (conj (double (or (:novelty-prior model) prior)))))
      (mapv alpha (range S)))))

(defn- legacy-outcome-probs [model action state]
  (let [[a s] (check-outcome-index model action state 0)
        S (long (:states model)) O (long (:outcomes model))]
    (if-let [override (get-in model [:context-outcome-probs [a s]])]
      (vec override)
      (let [base (* (+ (* a S) s) O)]
        (if-let [priors (outcome-prior-vector model a s O)]
          (dirichlet-vector-probs (:outcome-counts model) priors base)
          (dirichlet-probs (:outcome-counts model) (:prior model) base O))))))

(defn- modality-row-context [model modality action state]
  (when-not (factored-action-model? model)
    (invalid! "factored action model modality row required"
              {:modality modality}))
  (let [[a s] (check-action-state model action state)
        m (modality-by-id model modality)]
    (when-not m
      (invalid! "unknown action model modality" {:modality modality}))
    (let [S (long (:states model)) K (long (:K m))
          base (* (+ (* a S) s) K)
          counts (get-in model [:modality-counts modality])]
      {:K K :base base :counts counts})))

(defn modality-outcome-probs [model modality action state]
  (let [{:keys [K base counts]}
        (modality-row-context model modality action state)]
    (if-let [override (get-in model [:context-modality-outcome-probs modality [action state]])]
      (vec override)
      (if-let [priors (modality-prior-vector model modality action state K)]
        (dirichlet-vector-probs counts priors base)
        (dirichlet-probs counts (:prior model) base K)))))

(defn- factored-outcome-probs [model action state]
  (check-action-model model)
  (into {}
        (for [m (:modalities model)]
          [(:id m) (modality-outcome-probs model (:id m) action state)])))

(defn outcome-probs [model action state]
  (if (factored-action-model? model)
    (factored-outcome-probs model action state)
    (legacy-outcome-probs model action state)))

(defn action-outcome-likelihood [model action]
  (check-action-model model)
  (if (factored-action-model? model)
    (let [S (long (:states model))]
      (into {}
            (for [m (:modalities model)
                  :let [mid (:id m)]]
              [mid (mapv #(modality-outcome-probs model mid action %)
                         (range S))])))
    (let [S (long (:states model))]
      (mapv #(outcome-probs model action %) (range S)))))

(defn action-transition-matrix [model action]
  (check-action-model model)
  (let [S (long (:states model))]
    (mapv #(transition-probs model action %) (range S))))

(defn factored-outcome-likelihood [model action state outcomes]
  (when-not (factored-action-model? model)
    (invalid! "factored-outcome-likelihood requires factored action model" {}))
  (let [outcomes (check-outcome-map model outcomes)]
    (reduce * 1.0
            (for [m (:modalities model)
                  :let [mid (:id m)
                        probs (modality-outcome-probs model mid action state)
                        o (long (get outcomes mid))]]
              (double (nth probs o))))))

(defn outcome-row-alphas [model action state]
  (check-action-model model)
  (when (factored-action-model? model)
    (invalid! "outcome-row-alphas requires legacy flat action model" {}))
  (let [[a s] (check-outcome-index model action state 0)
        S (long (:states model)) O (long (:outcomes model))
        base (* (+ (* a S) s) O)
        priors (or (outcome-prior-vector model a s O)
                   (vec (repeat O (double (:prior model)))))
        counts (:outcome-counts model)]
    (vec (for [o (range O)]
           (+ (nth priors o) (double (nth counts (+ base o))))))))

(defn modality-row-alphas [model modality action state]
  (let [{:keys [K base counts]}
        (modality-row-context model modality action state)
        priors (or (modality-prior-vector model modality action state K)
                   (vec (repeat K (double (:prior model)))))]
    (vec (for [o (range K)]
           (+ (nth priors o) (double (nth counts (+ base o))))))))

(defn- outcome-rows
  "{:probs :alphas} of one outcome table as [action][state]. Rows without any
  experience are the same for every state, so they are made once."
  [{:keys [actions states prior]} counts size given-of prior-of]
  (let [A (long actions) S (long states) K (long size)
        plain (vec (repeat K (double prior)))
        row (fn [base priors]
              (let [alphas (mapv (fn [o p] (+ (double p) (double (nth counts (+ (long base) (long o))))))
                                 (range K) priors)
                    total (double (reduce + 0.0 alphas))]
                {:alphas alphas :probs (mapv #(/ (double %) total) alphas)}))
        unused {:alphas plain :probs (vec (repeat K (/ 1.0 (double K))))}
        unused? (fn [base]
                  (let [base (long base)]
                    (loop [o 0]
                      (cond (= o K) true
                            (zero? (double (nth counts (+ base o)))) (recur (inc o))
                            :else false))))]
    (vec (for [a (range A)]
           (vec (for [s (range S)
                      :let [base (* (+ (* (long a) S) (long s)) K)
                            priors (prior-of a s)
                            made (if (and (nil? priors) (unused? base))
                                   unused
                                   (row base (or priors plain)))
                            given (given-of a s)]]
                  (if given (assoc made :probs (vec given)) made)))))))

(defn outcome-table
  "What `outcome-probs` and the row alphas say for all actions and states, as
  [action][state] {:probs :alphas}; {modality table} for a factored model."
  [model]
  (check-action-model model)
  (if (factored-action-model? model)
    (into {}
          (for [{:keys [id K]} (:modalities model)]
            [id (outcome-rows model (get-in model [:modality-counts id]) K
                              (fn [a s] (get-in model [:context-modality-outcome-probs id [a s]]))
                              (fn [a s] (modality-prior-vector model id a s K)))]))
    (outcome-rows model (:outcome-counts model) (:outcomes model)
                  (fn [a s] (get-in model [:context-outcome-probs [a s]]))
                  (fn [a s] (outcome-prior-vector model a s (long (:outcomes model)))))))
