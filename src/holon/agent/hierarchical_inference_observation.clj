(ns holon.agent.hierarchical-inference-observation
  "Observation projection, state-channel potentials and per-block attention
  maps for hierarchical active inference."
  (:require [holon.canonical :as canon]
            [holon.agent.emission :as em]))

(set! *unchecked-math* true)

(defn descriptor-blocks-edn [desc]
  (when (and (map? desc) (map? (:blocks desc)))
    (vec (for [b (sort-by :offset (vals (:blocks desc)))]
           (select-keys b [:id :offset :width :kind :modality])))))

(defn- observe-blocks [inf ctx]
  (if (sequential? (:observe-blocks inf))
    (vec (:observe-blocks inf))
    (let [desc (or (:descriptor inf) (:descriptor ctx)
                   (:feature-space ctx))]
      (descriptor-blocks-edn desc))))

(defn- block-groups [bits blocks]
  (if (empty? blocks)
    [bits]
    (let [in-block? (fn [x b]
                      (let [o (long (:offset b 0))
                            w (long (:width b 0))]
                        (and (<= o (long x)) (< (long x) (+ o w)))))
          groups (mapv (fn [b] (filterv #(in-block? % b) bits)) blocks)
          leftover (filterv (fn [x] (not-any? #(in-block? x %) blocks)) bits)]
      (cond-> groups (seq leftover) (conj leftover)))))

(defn- allocate-quotas [sizes cap]
  (let [n (count sizes)
        cap (long cap)]
    (cond
      (zero? n) []
      (<= cap n) (let [keep (set (map #(quot (* (long %) n) cap) (range cap)))]
                   (mapv #(if (contains? keep %) 1 0) (range n)))
      :else
      (let [extra (- cap n)
            total (max 1 (reduce + sizes))
            scaled (mapv #(* extra (/ (double %) (double total))) sizes)
            floors (mapv #(long (Math/floor (double %))) scaled)
            used (reduce + floors)
            order (vec (sort-by (fn [[i s _]] [(- (double s) (double (nth floors i)))
                                               (long i)])
                                (map-indexed (fn [i f] [i f (nth sizes i)])
                                             scaled)))
            pick (set (take (- extra used) (map first order)))]
        (vec (for [i (range n)]
               (+ 1 (long (nth floors i)) (if (contains? pick i) 1 0))))))))

(defn- sample-block-bits [bits q]
  (let [n (count bits) q (long q)]
    (cond
      (or (zero? q) (zero? n)) []
      (>= q n) bits
      :else (vec (distinct (map #(nth bits (min (dec n) (quot (* (long %) n) q)))
                                (range q)))))))

(defn observe-bits [inf ctx]
  (let [bits (vec (sort (distinct (filter #(and (integer? %)
                                                  (<= 0 (long %) (dec (long (:width inf)))))
                                              (or (:features ctx) (:spatial-columns ctx) [])))))
        cap (long (get-in (:config inf) [:max-observe-bits]))
        groups (block-groups bits (observe-blocks inf ctx))
        quotas (allocate-quotas (mapv count groups) cap)]
    (if (<= (count bits) cap)
      bits
      (vec (sort (distinct (mapcat sample-block-bits groups quotas)))))))

(defn- columns-for-cells [cells-per-column cells]
  (let [cpc (max 1 (long (or cells-per-column 1)))]
    (vec (sort (distinct (map #(quot (long %) cpc) cells))))))

(defn- burst-rate-for [htm]
  (let [cpc (get-in htm [:params :cells-per-column] 1)
        active (get htm :active-cells)
        previous (get htm :prev-predicted-cells)]
    (if (and active previous (pos? (count active)))
      (let [active-cols (columns-for-cells cpc active)
            previous-cols (set (columns-for-cells cpc previous))
            bursts (count (remove previous-cols active-cols))]
        (/ (double bursts) (double (count active-cols))))
      0.0)))

(defn- prediction-error-for [htm]
  (let [cpc (get-in htm [:params :cells-per-column] 1)
        active (set (columns-for-cells cpc (:active-cells htm)))
        predicted (set (columns-for-cells cpc (:prev-predicted-cells htm)))
        union (into active predicted)]
    (if (seq union)
      (/ (double (count (remove #(and (contains? active %)
                                      (contains? predicted %)) union)))
         (double (count union)))
      0.0)))

(defn observation-packet
  "Separate raw observation evidence from the TM's surprise and winner-cell
  trajectory context. Only :emission-bits may enter P(observation|state)."
  [inf ctx]
  (let [htm (:htm ctx)
        cpc (get-in htm [:params :cells-per-column] 1)]
    {:emission-bits (observe-bits inf ctx)
     :context-bits (vec (sort (distinct (map long (:winner-cells htm)))))
     :burst-rate (double (or (:activation-burst ctx) (burst-rate-for htm)))
     :prediction-error (prediction-error-for htm)}))

(defn- current-regions [ctx]
  (or (get-in ctx [:regions :regions])
      (get-in ctx [:runtime :regions :regions]) {}))

(defn- region-channel-table [ctx]
  (into {}
        (for [[rid r] (sort-by (comp canon/canonical-key key)
                               (current-regions ctx))]
          [rid (or (:channels r) {})])))

(defn region-channels [ctx]
  (reduce (fn [m [_ ch]] (merge m ch)) {} (region-channel-table ctx)))

(defn- channels-by-state [ctx states]
  (let [table (region-channel-table ctx)
        all (reduce (fn [m [_ ch]] (merge m ch)) {} table)]
    (into {} (for [s states]
               [s (if (contains? table s) (get table s) all)]))))

(defn channel-options [ctx cfg states]
  (let [channels (region-channels ctx)
        raw (or (get-in ctx [:env-observation :channels]) {})
        allowed? (fn [[cid v]]
                   (let [node (get channels cid)
                         k (long (or (:K node) 0))]
                     (and node (> k 1) (integer? v)
                          (<= 0 (long v) (dec k)))))
        obs (into {} (filter allowed? raw))]
    (when (seq obs)
      {:channels-by-state (channels-by-state ctx states)
       :observations obs
       :weights (or (:channel-weights cfg) {})})))

(defn- attention-descriptor [inf ctx]
  (let [d (or (:descriptor inf) (:descriptor ctx) (:feature-space ctx))]
    (cond
      (sequential? (:observe-blocks inf))
      (into {} (for [b (:observe-blocks inf)] [(:id b) b]))
      (and (map? d) (map? (:blocks d)))
      (into {} (for [b (vals (:blocks d))] [(:id b) b]))
      :else nil)))

(defn- attention-bits [ctx block]
  (let [o (long (:offset block 0)) w (long (:width block 0))
        feats (or (:features ctx) (:spatial-columns ctx) [])]
    (filterv #(and (integer? %) (<= o (long %) (dec (+ o w)))) feats)))

(defn- attention-belief
  "What was inferred from what was sensed. How surprising that is, is learned
  from, so what was recalled for the decision does not count."
  [inf ctx]
  (vec (or (first (get-in inf [:learner :last-result :marginals]))
           (:state-belief (:last-decision inf))
           (get-in ctx [:inference-decision :state-belief])
           [])))

(defn- attention-active [inf]
  (let [n (count (:state-ids inf))
        raw (or (:active-state-indices inf) (range n))]
    (filterv #(and (integer? %) (<= 0 (long %) (dec (long n)))) raw)))

(defn- expected-block-lls
  "Log likelihood of what is sensed in every block, over the believed states."
  [inf ctx blocks]
  (let [q (attention-belief inf ctx)
        bits (into [] (comp (mapcat #(attention-bits ctx %)) (distinct)) blocks)]
    (reduce (fn [total s]
              (let [weight (double (get q s 0.0))]
                (if (zero? weight)
                  total
                  (merge-with + total
                              (update-vals (em/block-log-likelihoods (:emission inf) s blocks bits)
                                           #(* weight (double %)))))))
            {} (attention-active inf))))

(defn- block-attention
  [{:keys [ll block pi burst-rate prediction-error observation-precision]}]
  (let [nll-rate (/ (max 0.0 (- (double ll)))
                    (double (max 1 (long (:width block 1)))))
        surprise (max (min 1.0 nll-rate)
                      (double (or burst-rate 0.0))
                      (double (or prediction-error 0.0)))
        precision (max 0.0 (min 2.0 (* (double pi)
                                       (double (or observation-precision 1.0))
                                       (- 1.0 (min 1.0 surprise)))))]
    [precision surprise]))

(defn- block-attention-entry [inf ctx desc lls b]
  (let [block (get desc b)
        m (:last-metrics inf)
        [p s] (block-attention
               {:ll (get lls (:id block) 0.0)
                :block block
                :pi (double (or (:pi-control m) 1.0))
                :burst-rate (get-in ctx [:observation-packet :burst-rate])
                :prediction-error (get-in ctx [:observation-packet
                                               :prediction-error])
                :observation-precision (get-in ctx [:observation-precisions b])})]
    [b {:precision p :surprise s}]))

(defn attention-maps [inf ctx]
  (let [seq-obs (:sensory-observation ctx)
        desc (attention-descriptor inf ctx)
        blocks (or (:block-order seq-obs) (some->> desc keys vec))
        lls (expected-block-lls inf ctx (vec (keep #(get desc %) blocks)))
        maps (into {} (for [b blocks] (block-attention-entry inf ctx desc lls b)))]
    {:precision (into {} (map (fn [[b v]] [b (:precision v)]) maps))
     :surprise (into {} (map (fn [[b v]] [b (:surprise v)]) maps))
     :burst-rate (double (get-in ctx [:observation-packet :burst-rate] 0.0))
     :prediction-error (double (get-in ctx [:observation-packet
                                         :prediction-error] 0.0))
     :precision-salience? true}))
