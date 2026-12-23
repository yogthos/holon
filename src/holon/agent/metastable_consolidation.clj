(ns holon.agent.metastable-consolidation
  "Slow-cadence metastable consolidation lifecycle: hysteresis, grounding
  registry births/splits/merges, transfer descriptors, portal remapping,
  transitions and EDN-safe snapshots."
  (:require [clojure.edn :as edn]
            [clojure.set :as set]
            [holon.agent.grounding :as grounding]
            [holon.agent.metastable-discovery :as disc]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def schema-version disc/schema-version)

(defn- containment-overlap [a b]
  (let [inter (count (set/intersection a b))
        smaller (min (count a) (count b))]
    (if (zero? smaller) 0.0 (/ (double inter) (double smaller)))))

(defn- overlap-map [old-members new-members min-overlap]
  (into {}
        (for [[ob oms] old-members]
          (let [hits (into {}
                           (keep (fn [[nb nms]]
                                   (let [j (containment-overlap oms nms)]
                                     (when (>= j (double min-overlap))
                                       [nb j]))))
                           new-members)]
            [ob hits]))))

(defn- add-portal-weights [row exits]
  (reduce-kv (fn [m exit w]
               (update m exit (fnil + 0.0) (double w)))
             (or row {}) exits))

(defn- add-portal-entry [m [u' v'] exits]
  (if (= u' v') m (update m [u' v'] add-portal-weights exits)))

(defn- portal-transfer-map [old-portals old->new]
  (reduce-kv
   (fn [m [u v] row]
     (reduce (fn [m2 u']
               (reduce (fn [m3 v'] (add-portal-entry m3 [u' v'] row))
                       m2 (get old->new v [])))
             m (get old->new u [])))
   {} old-portals))

(defn- descriptor [event old new old->new]
  (merge event
         {:micro->basin (:micro->basin new)
          :counts-transfer old->new
          :portal-transfer (portal-transfer-map (:portals old) old->new)
          :duration-transfer old->new
          :option-remap old->new}))

(defn- routing-map [old new min-overlap]
  (let [old-ms (into {} (map (fn [[b ms]] [b (set ms)]) (:basin->micros old)))
        new-ms (into {} (map (fn [[b ms]] [b (set ms)]) (:basin->micros new)))
        overlap (overlap-map old-ms new-ms min-overlap)
        old->new (into {}
                       (map (fn [[b hits]]
                              [b (vec (sort-by canon/canonical-key (keys hits)))]))
                       overlap)
        rev (reduce-kv (fn [m ob nbs]
                         (reduce (fn [m2 nb] (update m2 nb (fnil conj []) ob))
                                 m nbs))
                       {} old->new)]
    {:old old :new new :old->new old->new :rev rev
     :old-ids (set (keys old-ms)) :new-ids (set (keys new-ms))}))

(defn- split-descriptor [ctx ob]
  (let [nbs (get-in ctx [:old->new ob])
        survivor (if (contains? (:new-ids ctx) ob) ob (first nbs))
        event {:kind :split
               :retired-ids (vec (remove #{survivor} [ob]))
               :survivor-id survivor
               :new-ids (vec (remove #{survivor} nbs))}]
    (descriptor event (:old ctx) (:new ctx) (:old->new ctx))))

(defn- merge-descriptor [ctx nb]
  (let [obs (vec (sort-by canon/canonical-key (get-in ctx [:rev nb])))
        event {:kind :merge
               :retired-ids (vec (remove #{nb} obs))
               :survivor-id nb :new-ids []}]
    (descriptor event (:old ctx) (:new ctx) (:old->new ctx))))

(defn- birth-descriptor [ctx nb]
  (descriptor {:kind :birth :retired-ids [] :survivor-id nil :new-ids [nb]}
              (:old ctx) (:new ctx) (:old->new ctx)))

(defn- event-sort-key [d]
  [(name (:kind d)) (pr-str (:survivor-id d))
   (pr-str (:retired-ids d)) (pr-str (:new-ids d))])

(defn- split-keys [ctx]
  (filter #(> (count (get-in ctx [:old->new %])) 1) (keys (:old->new ctx))))

(defn- merge-keys [ctx]
  (filter #(> (count (get-in ctx [:rev %])) 1) (keys (:rev ctx))))

(defn- birth-keys [ctx]
  (filter #(and (not (contains? (:old-ids ctx) %))
                (empty? (get-in ctx [:rev %] [])))
          (:new-ids ctx)))

(defn transfer-descriptors
  "Compute deterministic birth/split/merge transfer descriptors between two
  validated partitions, including routing maps for counts/portals/durations."
  [old new opts]
  (disc/validate-partition old)
  (disc/validate-partition new)
  (let [min-overlap (double (or (get-in opts [:partition-hysteresis :min-overlap])
                                0.5))
        ctx (routing-map old new min-overlap)]
    (vec (sort-by event-sort-key
                  (concat (map #(split-descriptor ctx %) (split-keys ctx))
                          (map #(merge-descriptor ctx %) (merge-keys ctx))
                          (map #(birth-descriptor ctx %) (birth-keys ctx)))))))

(defn- partition-signature [p]
  (:micro->basin p))

(defn- sync-basin-registry [reg old-ids new-ids]
  (disc/check-registry-id! reg)
  (let [retired (remove new-ids old-ids)
        unseen (remove #(contains? (:id->state reg) %) new-ids)
        capacity? (<= (+ (long (:next-index reg)) (count unseen))
                      (long (:max-active reg)))]
    (if-not capacity?
      [reg :registry-capacity]
      (let [reg1 (reduce (fn [r id]
                           (if (contains? (:id->state r) id)
                             r
                             (first (grounding/ensure-state r id))))
                         reg (canon/sort-canonical new-ids))
            reg2 (reduce (fn [r id]
                           (if (contains? (:id->state r) id)
                             (grounding/archive-state r id)
                             r))
                         reg1 (canon/sort-canonical retired))]
        [reg2 nil]))))

(defn- remap-portals [old new transfers]
  (if (empty? (:portals old))
    {}
    (let [all-old->new (reduce (fn [m d]
                                 (merge-with (fn [a b] (vec (distinct (concat a b))))
                                             m (:counts-transfer d)))
                               {} transfers)
          m2b (:micro->basin new)
          old->new (if (seq all-old->new)
                     all-old->new
                     (into {} (for [[b ms] (:basin->micros old)]
                                [b [(get m2b (first ms))]])))]
      (portal-transfer-map (:portals old)
                           (into {} (for [[k v] old->new] [k (vec v)]))))))

(declare validate-partitioner)

(defn- append-bounded [v xs limit]
  (vec (take-last (long limit) (concat v xs))))

(defn- candidate-commit [c candidate opts]
  (let [old (:partition c)
        old-ids (set (keys (:basin->micros old)))
        new-ids (set (keys (:basin->micros candidate)))
        transfers (if old (transfer-descriptors old candidate opts) [])
        [reg err] (sync-basin-registry (:registry c) old-ids new-ids)]
    {:old old :transfers transfers :registry reg
     :registry-before (:registry c) :error err}))

(defn- attach-portals [old candidate transfers]
  (assoc candidate :portals
         (if old (remap-portals old candidate transfers)
             (:portals candidate))))

(defn- accepted-state [c candidate commit opts]
  (let [old (:old commit)
        transfers (:transfers commit)
        new-part (attach-portals old candidate transfers)
        histories (append-bounded
                   (:history c)
                   [{:tick (:tick c) :micro->basin (:micro->basin new-part)}]
                   (:max-history opts 8))
        old-transfers (append-bounded (:transfers c) transfers
                                      (:max-transfers opts 32))
        last-tr (last transfers)]
    (-> c
        (assoc :partition new-part :registry (:registry commit)
               :registry-before (:registry-before commit)
               :pending-candidate nil :pending-count 0
               :history histories :transfers old-transfers
               :last-transfer last-tr
               :last-result {:status :accepted
                             :kind (or (:kind last-tr) :stable)
                             :transfers transfers}))))

(defn- accept-candidate [c candidate opts]
  (let [commit (candidate-commit c candidate opts)]
    (if (:error commit)
      (assoc c :last-result {:status :rejected :reason (:error commit)})
      (accepted-state c candidate commit opts))))

(defn- hysteresis-decision [c candidate opts]
  (let [pending (:pending-candidate c)
        same? (and pending
                   (= (partition-signature pending)
                      (partition-signature candidate)))
        count' (if same? (inc (long (:pending-count c 0))) 1)
        needed (long (or (get-in opts [:partition-hysteresis :cadences]) 2))]
    (if (>= count' needed)
      (accept-candidate c candidate opts)
      (assoc c :pending-candidate candidate :pending-count count'
             :last-result {:status :pending :pending-count count'}))))

(defn consolidate
  "Run one explicit consolidation of `evidence` against the consolidator's
  current partition with partition hysteresis and grounding transfers.
  Advances the next-due cadence tick."
  [c evidence]
  (validate-partitioner c)
  (let [opts (:config c)
        interval (long (:consolidation-interval opts 64))
        candidate (disc/discover-partition
                   (or evidence {:states [] :edges []}) opts)
        c (assoc c :next-due-tick (+ (long (:tick c)) interval))
        old (:partition c)]
    (cond
      (not= :partition (:status candidate))
      (assoc c :last-result {:status :rejected :reason (:status candidate)})
      (nil? old)
      (accept-candidate c candidate opts)
      (= (partition-signature old) (partition-signature candidate))
      (assoc c :last-result {:status :stable :kind :stable :transfers []}
             :pending-candidate nil :pending-count 0)
      :else (hysteresis-decision c candidate opts))))

(defn maybe-consolidate
  "Run consolidation only when the cadence tick and minimum evidence
  observations are reached; returns evidence-free state otherwise."
  [c evidence]
  (let [opts (:config c)]
    (if (and (>= (long (:tick c 0))
                 (long (:next-due-tick c (long (:consolidation-interval opts 64)))))
             (>= (long (:evidence-count c 0))
                 (long (:min-evidence-observations opts 20))))
      (consolidate c (or evidence {:counts (:counts c)}))
      c)))

(defn- new-partitioner-state [cfg]
  {:schema-version schema-version :type :metastable-partitioner :config cfg
   :tick 0 :next-due-tick (long (:consolidation-interval cfg 64))
   :evidence-count 0 :counts {} :partition nil
   :registry (grounding/make-state-registry
              {:max-active (grounding/registry-capacity cfg)})
   :pending-candidate nil :pending-count 0
   :history [] :transfers [] :last-transfer nil :last-result nil})

(defn make-partitioner
  "Create a deterministic metastable partitioner/consolidator state."
  ([] (make-partitioner {}))
  ([opts]
   (let [cfg (disc/merge-config opts)
         _ (disc/check-config cfg)]
     (new-partitioner-state cfg))))

(defn- record-observation [c prev micro w]
  (cond-> c
    true (update :tick inc)
    true (update :evidence-count inc)
    (and (some? prev) (some? micro))
    (update :counts
            (fn [m] (update m prev
                            (fn [row] (update (or row {}) micro
                                              (fnil + 0.0) w)))))
    (and (:partition c) (some? prev) (some? micro))
    (update :partition disc/update-portals prev micro w)))

(defn observe-transition
  "Record one observed microstate transition, updating cadence/evidence,
  accumulated transition counts and portals; triggers a cadence consolidation
  only when due and enough evidence has accumulated."
  ([c prev-micro micro] (observe-transition c prev-micro micro 1.0))
  ([c prev-micro micro weight]
   (validate-partitioner c)
   (let [w (double weight)]
     (when-not (and (canon/finite-number? w) (pos? w))
       (disc/invalid! "transition weight must be positive finite" {:weight weight}))
     (maybe-consolidate (record-observation c prev-micro micro w) nil))))

(defn rename-micros
  "What was counted for a microstate counts for the one `rename` gives. The
  partition follows with the next consolidation."
  [c rename]
  (let [changed? (fn [micro] (not= micro (rename micro)))]
    (if-not (some (fn [[from row]] (or (changed? from) (some changed? (keys row))))
                  (:counts c))
      c
      (assoc c :counts
             (reduce-kv (fn [m from row]
                          (reduce-kv (fn [m to w]
                                       (update-in m [(rename from) (rename to)]
                                                  (fnil + 0.0) w))
                                     m row))
                        {} (:counts c))))))

(defn- partitioner-keys? [c]
  (and (map? c) (= schema-version (:schema-version c))
       (= :metastable-partitioner (:type c))
       (map? (:config c)) (map? (:counts c)) (map? (:registry c))
       (or (nil? (:partition c)) (map? (:partition c)))))

(defn- partitioner-counters? [c]
  (and (integer? (:tick c)) (not (neg? (long (:tick c))))
       (integer? (:evidence-count c))
       (not (neg? (long (:evidence-count c))))))

(defn- check-partitioner-header! [c]
  (when-not (and (partitioner-keys? c) (partitioner-counters? c))
    (disc/invalid! "invalid metastable partitioner" {:state c})))

(defn validate-partitioner
  "Validate partitioner/consolidator state and optional embedded partition."
  [c]
  (check-partitioner-header! c)
  (when (:partition c) (disc/validate-partition (:partition c)))
  c)

(defn snapshot
  "Validated EDN-safe deep snapshot of partitioner or partition state."
  [state]
  (cond
    (and (map? state) (= :partition (:type state)))
    (-> (disc/validate-partition state) pr-str edn/read-string)
    :else
    (-> (validate-partitioner state) pr-str edn/read-string)))

(defn restore
  "Validate and return a restored partition or partitioner snapshot."
  [snap]
  (cond
    (and (map? snap) (= :partition (:type snap)))
    (disc/validate-partition snap)
    :else
    (validate-partitioner snap)))
