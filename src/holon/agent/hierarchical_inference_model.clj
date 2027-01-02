(ns holon.agent.hierarchical-inference-model
  "Sparse model/sync/caps, emission potentials and observation log-potentials
  for hierarchical inference runtime integration."
  (:require [holon.agent.emission :as em]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchical-inference-config :as config]
            [holon.agent.hierarchical-inference-observation :as hobs]
            [holon.agent.hierarchy-transfer :as transfer]
            [holon.agent.inference :as inf]
            [holon.agent.inference-learning :as learn]
            [holon.agent.inference-perception :as ip]
            [holon.agent.state-discovery :as state-discovery]
            [holon.agent.working-context :as wc]
            [holon.canonical :as canon]
            [holon.free-energy :as fe]))

(set! *unchecked-math* true)

(def schema-version config/schema-version)
(def defaults config/defaults)
(def normalize-config config/normalize-config)

(defn observation-state-id
  "Best current observation state identifier from runtime ctx."
  [ctx]
  (let [state-fn (get-in ctx [:config :grounding :state-fn])
        eo (:env-observation ctx)
        id (or (when state-fn (state-fn ctx))
               (:state-id eo) (:decision-state eo)
               (:scope-fine-id ctx) (get-in ctx [:grounding :current-id]))]
    (if-let [registry (get-in ctx [:grounding :registry])]
      (grounding/canonical-id registry id)
      id)))

(defn index-map [ids]
  (into {} (map-indexed (fn [i id] [id (long i)]) ids)))

(defn- state-id-at [registry i]
  (grounding/slot-name registry i))

(defn- active-state-indices [n action-model registry]
  (let [from-reg (when (map? registry)
                   (or (keys (:state->id registry))
                       (vals (:id->state registry))))
        from-am (when (and (map? action-model)
                           (contains? action-model :active-state-indices))
                  (:active-state-indices action-model))
        raw (cond
              (seq from-reg) from-reg
              (seq from-am) from-am
              :else [0])
        ;; observing anything at all rules out the terminal state
        terminal (when (map? registry)
                   (grounding/state-index registry grounding/terminal-state-id))
        idxs (->> raw
                  (filter #(and (integer? %) (not= % terminal)
                                (<= 0 (long %) (dec (long n)))))
                  (map long) distinct sort vec)]
    (if (seq idxs) idxs [0])))

(defn- state-active-indices [inf]
  (let [n (count (:state-ids inf))
        raw (:active-state-indices inf)]
    (if (some? raw)
      (let [idxs (->> raw
                      (filter #(and (integer? %)
                                    (<= 0 (long %) (dec (long n)))))
                      (map long) distinct sort vec)]
        (if (seq idxs) idxs [0]))
      (vec (range n)))))

(defn- level-ids [hierarchy idx]
  (vec (canon/sort-canonical
        (keys (get-in hierarchy [:levels idx :basin-map :basin->micros] {})))))

(defn chain-ids [hierarchy registry states]
  (loop [idx 1 acc [(vec (for [i (range (long states))]
                           (state-id-at registry i)))]]
    (if (>= idx (count (:levels hierarchy [])))
      acc
      (let [ids (level-ids hierarchy idx)]
        (if (seq ids) (recur (inc idx) (conj acc ids)) acc)))))

(defn chain-partitions [hierarchy n]
  (vec (for [idx (range n)]
         (when (pos? idx) (get-in hierarchy [:levels idx :basin-map])))))

(defn edge-parent-map [partitions l child-ids]
  (let [m2b (get-in (get partitions (inc l)) [:micro->basin] {})]
    (into {} (keep (fn [c] (when-let [p (get m2b c)] [c p]))) child-ids)))

(defn uniform-log-G [sizes]
  (vec (for [l (range (dec (count sizes)))
             :let [nc (long (nth sizes l)) np (long (nth sizes (inc l)))]]
         (vec (repeat np (vec (repeat nc (- (Math/log nc)))))))))

(defn- model-base-opts [cfg]
  (let [l (:learner cfg)]
    {:sizes [1] :precisions 1.0 :pi0 1.0 :lambda (:lambda l)
     :min-pi (:min-pi l) :max-pi (:max-pi l) :step-size (:step-size l)
     :backtrack-factor 0.5 :max-backtracks (:backtracks l)
     :max-sweeps (:max-sweeps l) :grad-tol (:grad-tol l)
     :coupling-forget (:coupling-forget l)
     :coupling-prune (:coupling-prune l)
     :coupling-prior (:coupling-prior l)
     :max-effective-count (:max-effective-count l)}))

(defn- rotate-rows [rows]
  (if (> (count rows) 1)
    (vec (concat (rest rows) [(first rows)]))
    rows))

(defn- shuffle-coupling-model [model cfg]
  (if (get-in cfg [:ablate :shuffle-coupling?])
    (inf/make-model (assoc model :log-G (mapv rotate-rows (:log-G model))))
    model))

(defn- build-model
  ([sizes counts precs cfg] (build-model sizes counts precs cfg 1.0))
  ([sizes counts precs cfg pi0]
   (let [prior (get-in cfg [:learner :coupling-prior] 1.0)
         lg (if (get-in cfg [:ablate :coupling?] true)
              (inf/coupling-log-G {:sizes sizes} counts prior)
              (uniform-log-G sizes))
         m (inf/make-model
            (merge (model-base-opts cfg)
                   {:sizes sizes :log-G lg :coupling-counts counts
                    :precisions (vec precs) :pi0 pi0}))]
     (shuffle-coupling-model m cfg))))

(defn- seed-counts [partitions ids cfg]
  (vec (for [l (range (dec (count ids)))
             :let [part (get partitions (inc l))]]
         (if (and part (get-in cfg [:ablate :coupling?] true))
           (ip/seed-coupling-counts part (nth ids l) (nth ids (inc l)))
           {}))))

(defn- make-learner [model cfg]
  (let [l (:learner cfg)
        learner (learn/make-learner
                 {:model model :dwell-innovation (:dwell-innovation l)
                  :coupling-prior (:coupling-prior l)
                  :precision-sweeps (:precision-sweeps l)
                  :update-precisions? (:update-precisions? l)
                  :update-coupling? (:update-coupling? l)})]
    (assoc learner :model (shuffle-coupling-model (:model learner) cfg))))

(defn- initial-chain [opts cfg states]
  (let [ids (chain-ids (:hierarchy opts) (:registry opts) states)
        parts (chain-partitions (:hierarchy opts) (count ids))]
    {:ids ids :parts parts
     :active (active-state-indices states (:action-model opts) (:registry opts))
     :sizes (mapv count ids)
     :counts (seed-counts parts ids cfg)}))

(defn make-state
  "Create the initial :inference state block for the unified inference engine.
  Options: :runtime-config, :action-model, :width (feature-space width),
  :registry (grounding registry), :hierarchy (coordinator or nil)."
  [opts]
  (let [cfg (normalize-config (:runtime-config opts))
        width (config/check-int! :width (:width opts) 1 1000000)
        states (config/check-int! :states (or (:states (:action-model opts)) 1) 1 256)
        {:keys [ids parts active sizes counts]} (initial-chain opts cfg states)
        model (build-model sizes counts (repeat (dec (count sizes)) 1.0) cfg)
        emission (em/make-model
                  (merge (dissoc (:emission cfg) :max-bits-per-state)
                         {:width width}))]
    {:schema-version schema-version :type :hierarchical-inference
     :config cfg :width width :emission emission
     :learner (make-learner model cfg)
     :state-ids (first ids) :active-state-indices active
     :level-ids ids :partitions parts
     :observe-blocks (hobs/descriptor-blocks-edn
                      (or (:space opts) (:descriptor opts)))
     :state-discovery (state-discovery/make-state)
     :timestep 0 :last-observed-state nil :pending-signals nil
     :last-metrics nil :last-decision nil :last-attention nil}))

(defn- valid-emission? [m]
  (and (map? m) (pos? (long (:width m 0))) (map? (:states m))))

(defn- validate-active-indices [s]
  (when (contains? s :active-state-indices)
    (let [n (count (:state-ids s))
          a (:active-state-indices s)]
      (when-not (and (sequential? a) (seq a)
                     (every? #(and (integer? %) (<= 0 (long %) (dec (long n)))) a)
                     (= (count a) (count (distinct a))))
        (config/invalid! "active-state-indices invalid" {:active a})))))

(defn validate-state [s]
  (when-not (and (map? s) (= schema-version (:schema-version s))
                 (= :hierarchical-inference (:type s)))
    (config/invalid! "invalid hierarchical inference state" {:state s}))
  (when-not (valid-emission? (:emission s))
    (config/invalid! "invalid inference emission model" {}))
  (let [m (get-in s [:learner :model])]
    (when-not (map? m) (config/invalid! "inference learner missing model" {}))
    (inf/make-model m)
    (when-not (and (sequential? (:state-ids s))
                   (sequential? (:level-ids s))
                   (sequential? (:partitions s)))
      (config/invalid! "inference chain fields malformed" {}))
    (validate-active-indices s))
  s)

(defn- cap-count-map [m limit]
  (if (<= (count m) (long limit))
    m
    (into {} (take (long limit)
                   (sort-by (fn [[k v]] [(- (double v)) (canon/canonical-key k)]) m)))))

(defn- cap-coupling-counts [counts limit]
  (let [entries (for [[l m] (map-indexed vector counts) [k v] m] [l k (double v)])
        kept (take (long limit)
                   (sort-by (fn [[l k v]]
                              [(- (double v)) (long l) (canon/canonical-key k)])
                            entries))]
    (reduce (fn [acc [l k v]] (assoc-in acc [l k] v))
            (vec (repeat (count counts) {})) kept)))

(defn- cap-emission-node [model node max-bits]
  (let [counts (:counts node {})
        capped (cap-count-map counts max-bits)]
    (if (= capped counts)
      node
      (let [n (double (:n node 0.0))]
        {:n n :counts capped :Z (em/baseline-Z model n capped)}))))

(defn- cap-emission [model max-bits]
  (let [states' (into {} (for [[sid node] (:states model)]
                           [sid (cap-emission-node model node max-bits)]))]
    (if (= states' (:states model))
      model
      (assoc model :states states'))))

(defn- model-with-counts [model counts cfg]
  (let [prior (get-in cfg [:learner :coupling-prior] 1.0)
        lg (if (get-in cfg [:ablate :coupling?] true)
             (inf/coupling-log-G model counts prior)
             (uniform-log-G (:sizes model)))
        m (inf/make-model (assoc model :log-G lg :coupling-counts counts))]
    (shuffle-coupling-model m cfg)))

(defn cap-model [model cfg]
  (let [counts (cap-coupling-counts (:coupling-counts model)
                                    (long (:max-coupling-entries cfg)))]
    (if (= counts (:coupling-counts model))
      model
      (model-with-counts model counts cfg))))

(defn- old-chain [inf]
  {:ids (:level-ids inf) :partitions (:partitions inf)})

(defn- new-chain [hierarchy registry states]
  (let [ids (chain-ids hierarchy registry states)]
    {:ids ids :partitions (chain-partitions hierarchy (count ids))}))

(defn- mapped-parents [old-pid ctx]
  (let [cs (get (:children-by-parent ctx) old-pid [])
        pis (keep #(when-let [pid (get (:new-parent-map ctx) %)]
                     (get (:new-parent-index ctx) pid))
                  cs)
        uniq (vec (distinct pis))]
    (if (seq uniq)
      uniq
      (if-let [i (get (:new-parent-index ctx) old-pid)] [(long i)] []))))

(defn- remap-child-index [ctx old-cid c]
  (or (get (:new-child-index ctx) old-cid)
      (when (and (integer? old-cid) (= (long old-cid) (long c))
                 (< (long c) (long (:new-child-count ctx 0))))
        (long c))))

(defn- remap-entry [entry ctx]
  (let [old-pid (get (:old-parent-ids ctx) (:p entry))
        old-cid (get (:old-child-ids ctx) (:c entry))
        nci (remap-child-index ctx old-cid (:c entry))
        targets (when (some? nci) (mapped-parents old-pid ctx))
        share (/ (double (:v entry)) (double (max 1 (count targets))))]
    (when (some? nci)
      (for [npi targets] [[(long npi) (long nci)] share]))))

(defn- remap-context [old-chain new-chain l]
  (let [oc (nth (:ids old-chain) l)
        op (nth (:ids old-chain) (inc l))
        nc (nth (:ids new-chain) l)
        np (nth (:ids new-chain) (inc l))
        old-pm (edge-parent-map (:partitions old-chain) l oc)
        new-pm (edge-parent-map (:partitions new-chain) l nc)]
    {:old-child-ids oc :old-parent-ids op :new-child-index (index-map nc)
     :new-child-count (count nc)
     :new-parent-index (index-map np) :new-parent-map new-pm
     :children-by-parent (reduce (fn [m c]
                                   (if-let [p (get old-pm c)]
                                     (update m p (fnil conj []) c) m))
                                 {} oc)}))

(defn- remap-edge-counts [old-counts old-chain new-chain l]
  (let [ctx (remap-context old-chain new-chain l)]
    (reduce-kv
     (fn [acc [p c] v]
       (reduce (fn [a [k share]] (update a k (fnil + 0.0) (double share)))
               acc (remap-entry {:p p :c c :v v} ctx)))
     {} old-counts)))

(defn- edge-counts [old-model old-chain new-chain l]
  (let [cfg (:cfg new-chain)
        old-edges (dec (count (:ids old-chain)))]
    (cond
      (and old-model (< l old-edges))
      (remap-edge-counts (get-in old-model [:coupling-counts l] {})
                         old-chain new-chain l)
      (and (get-in cfg [:ablate :coupling?] true)
           (get (:partitions new-chain) (inc l)))
      (ip/seed-coupling-counts (get (:partitions new-chain) (inc l))
                               (nth (:ids new-chain) l)
                               (nth (:ids new-chain) (inc l)))
      :else {})))

(defn- rebuild-learner [learner old-c new-c]
  (let [cfg (:cfg new-c)
        old-model (:model learner)
        edges (dec (count (:ids new-c)))
        sizes (mapv count (:ids new-c))
        counts (vec (for [l (range edges)] (edge-counts old-model old-c new-c l)))
        precs (vec (take edges (concat (:precisions old-model []) (repeat 1.0))))
        old-pi0 (:pi0 old-model)
        pi0 (if (sequential? old-pi0)
              (vec (take edges (concat old-pi0 (repeat 1.0))))
              (or old-pi0 1.0))
        m2 (cap-model (build-model sizes counts precs cfg pi0) cfg)]
    (-> learner
        (assoc :model m2)
        (assoc-in [:metrics :precision] (:precisions m2)))))

(defn- transfer-level1 [learner old-c new-c]
  (let [cfg (:cfg new-c)
        old-part (get (:partitions old-c) 1)
        new-part (get (:partitions new-c) 1)
        old-ids (:ids old-c)
        new-ids (:ids new-c)
        same-children? (= (get old-ids 0) (get new-ids 0))
        can? (and (get-in cfg [:ablate :coupling?] true) old-part new-part
                  same-children? (= 2 (count old-ids))
                  (= 2 (count new-ids)) (not= old-part new-part))]
    (when can?
      (let [l1 (learn/transfer-across-partition
                learner {:old-partition old-part :old-parents (get old-ids 1)
                         :new-partition new-part :new-parents (get new-ids 1)
                         :edge 0})
            m (:model l1)
            m2 (cap-model (model-with-counts m (:coupling-counts m) cfg) cfg)]
        (-> l1 (assoc :model m2)
            (assoc-in [:metrics :precision] (:precisions m2)))))))

(defn- same-chain? [old-c new-c]
  (and (= (:ids old-c) (:ids new-c))
       (= (:partitions old-c) (:partitions new-c))))

(defn marginal-vector [inf l]
  (let [ms (:marginals (:last-result (:learner inf)))
        ids (nth (:level-ids inf) l)
        m (when (and (sequential? ms) (< (long l) (count ms))) (nth ms l))]
    (when (and (sequential? m) (= (count m) (count ids))) (mapv double m))))

(defn beliefs
  "What was inferred last, as {level {id mass}}: of the states at level 0, of
  the basins above."
  [inf]
  (into {}
        (keep (fn [l]
                (when-let [m (marginal-vector inf l)]
                  [l (zipmap (nth (:level-ids inf) l) m)])))
        (range (count (:level-ids inf)))))

(defn- marginals-over
  "What was inferred last, over the IDs of the levels in `new-c`. Nothing is
  believed in a level that is new."
  [inf new-c registry]
  (let [known (beliefs inf)
        live-id #(grounding/canonical-id registry %)
        belief-at (fn [level]
                    (if (zero? (long level))
                      (reduce (fn [m [id mass]] (update m (live-id id) (fnil + 0.0) mass))
                              {} (get known 0))
                      (transfer/transfer-belief
                       known level {:old-parts (:partitions inf)
                                    :new-parts (:partitions new-c)
                                    :live-id live-id})))]
    (vec (map-indexed (fn [level ids]
                        (let [belief (belief-at level)]
                          (mapv #(get belief % 0.0) ids)))
                      (:ids new-c)))))

(defn- chain-synced [inf old-c new-c active registry]
  (if (same-chain? old-c new-c)
    (assoc inf :state-ids (first (:ids new-c))
           :active-state-indices active)
    (let [learner (:learner inf)
          learner' (or (transfer-level1 learner old-c new-c)
                       (rebuild-learner learner old-c new-c))]
      (assoc inf :learner (assoc learner' :last-result
                                 (when (:last-result learner)
                                   {:marginals (marginals-over inf new-c registry)}))
             :state-ids (first (:ids new-c))
             :active-state-indices active
             :level-ids (:ids new-c)
             :partitions (:partitions new-c)))))

(defn sync-state [inf ctx]
  (let [cfg (:config inf)
        hierarchy (:hierarchy ctx)
        am (or (:action-model (:regions ctx))
               (get-in ctx [:beliefs :action-model]))
        states (long (or (:states am) 1))
        registry (get-in ctx [:grounding :registry])
        old-c (old-chain inf)
        new-c (assoc (new-chain hierarchy registry states) :cfg cfg)
        active (active-state-indices states am registry)
        synced (chain-synced inf old-c new-c active registry)]
    synced))

(defn prev-q-map [inf l]
  (let [ids (nth (:level-ids inf) l)
        n (count ids)
        m (marginal-vector inf l)]
    (if (and m (pos? (reduce + 0.0 m)))
      (zipmap ids m)
      (into {} (map (fn [id] [id (/ 1.0 (double (max 1 n)))]) ids)))))

(def observe-bits hobs/observe-bits)

(defn- region-channels [ctx] (hobs/region-channels ctx))

(defn- channel-options [ctx cfg states]
  (hobs/channel-options ctx cfg states))

(defn- action-id [ctx]
  (let [a (:action (:last-transition ctx))]
    (cond
      (integer? a) (long a)
      (and (sequential? (:prev-action ctx)) (seq (:prev-action ctx)))
      (long (first (:prev-action ctx)))
      :else nil)))

(defn action-model-of [ctx]
  (or (:action-model (:regions ctx))
      (get-in ctx [:beliefs :action-model])))

(defn- uniform-emission [width]
  (em/make-model {:width width :alpha0 1.0 :beta0 1.0 :kbar 1.0}))

(defn- mask-inactive-psi [inf psi]
  (let [active (set (state-active-indices inf))]
    (vec (map-indexed
          (fn [i v]
            (if (contains? active i) (double v) Double/NEGATIVE_INFINITY))
          psi))))

(defn- episodic-bit-rate
  "How often feature j was there in the recalled episodes. A few episodes
  prove little, so they start from the same prior as the emission model."
  [emission ep j]
  (let [counts (:cue-counts ep {})
        alpha (double (:alpha0 emission)) beta (double (:beta0 emission))
        observations (max 1.0 (double (:observations ep 0.0))
                            (reduce max 0.0 (map double (vals counts))))]
    (/ (+ alpha (double (get counts j 0.0))) (+ alpha beta observations))))

(defn- context-bit-delta [emission node ep {:keys [n-hot trust]} j observed?]
  (let [param (if node (em/bit-rate emission node j)
                  (/ (double (:alpha0 emission))
                     (+ (double (:alpha0 emission)) (double (:beta0 emission)))))
        episodic (episodic-bit-rate emission ep j)
        pooled (wc/hydrate-distribution
                {:param-probs {true param false (- 1.0 param)}
                 :ep-probs {true episodic false (- 1.0 episodic)}
                 :n-hot n-hot :weight-scale trust})
        p (get pooled observed? 0.0)
        p0 (if observed? param (- 1.0 param))]
    (- (Math/log (max 1.0e-12 (double p)))
       (Math/log (max 1.0e-12 (double p0))))))

(defn- state-context-delta [inf ctx state-ids i state-id bits]
  (let [emission (:emission inf)
        node (get-in emission [:states i])
        context (:working-context ctx)
        ep (get-in (wc/trusted-overlays context) [:emissions state-id])
        observed (set bits)]
    (if-not ep
      0.0
      (let [weights {:n-hot (double (:n node 0.0)) :trust (wc/trust context)}
            candidates (distinct (concat (keys (:counts node))
                                         (keys (:cue-counts ep)) observed))]
        (reduce + 0.0
                (map #(context-bit-delta emission node ep weights %
                                         (contains? observed %))
                     candidates))))))

(defn- context-log-psi [inf ctx bits]
  (let [state-ids (:state-ids inf)
        precision (em/sdr-precision (:emission inf) bits)]
    (vec (map-indexed
          (fn [i state-id]
            (* precision
               (state-context-delta inf ctx state-ids i state-id bits)))
          state-ids))))

(defn- grounded-id-log-psi
  "Evidence from the grounded state identity. It is an observation like any
  other: it names the right state with probability :state-id-reliability and
  any other active state otherwise. Without it, labels learned from the
  posterior alone can drift away from the states the action model indexes.
  Evidence is relative to a uniform guess, so having more states is not in
  itself surprising.

  A state that is met for the first time exists because nothing known fits.
  There is no model yet of what it looks like, so older states would always
  explain the sensation better. Then the name alone decides."
  [inf cfg ctx]
  (let [states (:state-ids inf)
        active (set (state-active-indices inf))
        observed (observation-state-id ctx)
        idx (when (some? observed)
              (first (keep-indexed (fn [i s] (when (= s observed) i)) states)))
        seen? (fn [i] (pos? (double (:n (em/state-node (:emission inf) i)))))
        first-visit? (and idx (not (seen? idx)) (some seen? active))
        r (if first-visit? (- 1.0 1.0e-9) (double (:state-id-reliability cfg)))
        n (count active)
        others (dec n)]
    (if (and idx (contains? active idx) (pos? others))
      (let [hit (Math/log (* r (double n)))
            miss (Math/log (/ (* (- 1.0 r) (double n)) (double others)))]
        (mapv #(if (= (long %) (long idx)) hit miss) (range (count states))))
      (vec (repeat (count states) 0.0)))))

(defn- followed?
  "Whether the present follows upon something that was inferred. An episode
  begins with the agent being put somewhere: no action and no time led there."
  [inf]
  (some? (:last-result (:learner inf))))

(defn- level0-psi [inf cfg ctx bits]
  (let [em-used (if (get-in cfg [:ablate :emission?] true)
                  (:emission inf) (uniform-emission (:width inf)))
        states (:state-ids inf)
        observation-precision (double (or (:observation-precision ctx) 1.0))
        base (merge {:emission em-used :states states :bits bits
                     :emission-keys (zipmap states (range (count states)))
                     :floor (get-in cfg [:emission :prob-floor] 1.0e-12)
                     :blocks (:observe-blocks inf)
                     :observation-precision observation-precision
                     :observation-precisions (:observation-precisions ctx)}
                    (channel-options ctx cfg states))
        am (action-model-of ctx)
        action (action-id ctx)
        psi0 (if (and am action (followed? inf))
               (ip/level0-log-psi
                (assoc base :action-model am :action action
                       :prev-q (prev-q-map inf 0)))
               (ip/level0-log-psi base))
        psi (mapv + psi0 (context-log-psi inf ctx bits)
                  (grounded-id-log-psi inf cfg ctx))]
    (mask-inactive-psi inf psi)))

(defn- higher-psi [inf cfg ctx]
  (for [l (range 1 (count (:level-ids inf)))
        :let [sm-model (get-in ctx [:hierarchy :levels l :semimarkov])
              ids (nth (:level-ids inf) l)]]
    (if (and sm-model (seq ids) (followed? inf))
      (ip/semimarkov-log-prior
       {:semimarkov sm-model :states ids :prev-q (prev-q-map inf l)
        :active-option (get-in ctx [:hierarchy :levels l :current :option])
        :floor (get-in cfg [:emission :prob-floor] 1.0e-12)})
      (vec (repeat (count ids) 0.0)))))

(defn build-log-psi [inf cfg ctx bits]
  (into [(level0-psi inf cfg ctx bits)] (higher-psi inf cfg ctx)))

(defn- topdown-child [psi-l gtilde parent-marg]
  (let [nchild (count psi-l)
        logp (mapv #(Math/log (max 1.0e-300 (double %))) parent-marg)
        msgs (for [c (range nchild)]
               (fe/log-sum-exp
                (mapv (fn [p] (+ (double (nth logp p))
                                 (double (get-in gtilde [p c]))))
                      (range (count parent-marg)))))]
    (fe/belief (mapv + (map double psi-l) msgs))))

(defn top-down-marginals
  "Top-down-only posterior approximation used by the :tree-bp? ablation:
  parent marginals come from their unary potentials, then pass downward
  without bottom-up child evidence or exact joint coupling."
  [model log-psi]
  (let [res (inf/tree-bp model log-psi)
        gtildes (:log-Gtilde res)
        levels (count log-psi)
        top (fe/belief (mapv double (nth log-psi (dec levels))))]
    (loop [l (- levels 2) parent top acc [top]]
      (if (neg? (long l))
        acc
        (let [child (topdown-child (nth log-psi l) (nth gtildes l) parent)]
          (recur (dec l) child (into [child] acc)))))))

(defn novelty-mass [inf cfg bits]
  (let [em-model (if (get-in cfg [:ablate :emission?] true)
                   (:emission inf) (uniform-emission (:width inf)))
        active (state-active-indices inf)
        n (count active)
        prior (double (:novelty-prior cfg 0.05))
        prec (em/sdr-precision em-model bits)
        ll-known (em/log-likelihoods em-model active bits)
        lp-known (if (pos? n)
                   (Math/log (max 1.0e-12 (/ (- 1.0 prior) (double n)))) 0.0)
        lls (concat (when (pos? n)
                      (for [i active]
                        (+ (* prec (double (get ll-known i 0.0))) lp-known)))
                    [(+ (* prec (em/novelty-log-likelihood em-model bits))
                        (Math/log (max 1.0e-12 prior)))])
        z (fe/log-sum-exp lls)
        nov (double (last lls))]
    (if (canon/finite-number? z)
      (max 0.0 (min 1.0 (Math/exp (- nov z))))
      0.0)))

(defn update-emission [inf cfg bits result]
  (if-not (and (:learn? cfg) (get-in cfg [:ablate :emission?] true))
    (:emission inf)
    (let [q0 (first (:marginals result))
          active (set (state-active-indices inf))
          reps (into {} (keep-indexed (fn [i q]
                                        (when (and (contains? active i)
                                                   (> (double q) 0.0))
                                          [(long i) (double q)]))
                                      q0))
          em1 (if (seq reps)
                (em/update (:emission inf) bits reps
                           {:forget (get-in cfg [:emission :forget])
                            :support-threshold
                            (get-in cfg [:emission :support-threshold])
                            :count-prune (get-in cfg [:emission :count-prune])})
                (:emission inf))]
      (cap-emission em1 (long (get-in cfg [:emission :max-bits-per-state]))))))

