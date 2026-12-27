(ns holon.agent.hierarchy-transfer
  "Deterministic partition-repartition transfer for relational DecisionLevels:
  routes sparse Semi-Markov counts, outcomes, durations, failures/damage,
  portals and options across grounding/metastable basin split/merge/birth
  descriptors while preserving unaffected rows and stable basin/option IDs."
  (:require [holon.agent.hierarchy-levels :as levels]
            [holon.agent.metastable :as metastable]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(defn- explicit-transfers [descriptors]
  (reduce (fn [m d]
            (merge-with (fn [a b] (vec (distinct (concat a b))))
                        m (:counts-transfer d)))
          {} descriptors))

(defn partition-transfer-map
  "Map every old basin ID to sorted new basin IDs via metastable transfer
  descriptors with membership fallback for unchanged basins."
  [old-part new-part opts]
  (let [descs (metastable/transfer-descriptors old-part new-part opts)
        explicit (explicit-transfers descs)
        new-ids (set (keys (:basin->micros new-part)))
        m2b (:micro->basin new-part)]
    (into {}
          (for [[ob members] (:basin->micros old-part)]
            (let [xs (concat (get explicit ob [])
                             (when (contains? new-ids ob) [ob])
                             (keep #(get m2b %) members))]
              [ob (vec (sort-by canon/canonical-key
                                (distinct (filter new-ids xs))))])))))

(defn- place
  "The basin that a state is in on the last of `partitions`, or nil. They go up
  from level 1."
  [partitions state]
  (reduce (fn [id partition] (get-in partition [:micro->basin id]))
          state partitions))

(defn- shares
  "How a mass on `states` is divided over the basins that `now` finds them in, as
  {basin share}. Each state counts as much as is believed of it, or all the same
  if that is nothing."
  [states now belief]
  (let [placed (for [state states :let [basin (now state)] :when basin]
                 [basin (double (get belief state 0.0))])
        believed? (some (comp pos? second) placed)
        weights (reduce (fn [m [basin mass]]
                          (update m basin (fnil + 0.0) (if believed? mass 1.0)))
                        {} placed)
        total (reduce + 0.0 (vals weights))]
    (into {} (map (fn [[basin weight]] [basin (/ (double weight) total)]))
          weights)))

(defn transfer-belief
  "The belief at `level`, which is about the basins of `old-parts`, over those of
  `new-parts`. `beliefs` is {level {id mass}} with the states at level 0. The
  partitions are by level too, and level 0 has none.

  To be in a basin is to be in one of its states, so each state takes its part
  of the mass along to the basin it is in now, as large as the belief in it. A
  state that was folded into another is where the one is that `live-id` names.
  What was believed of a basin without a state that still has a place is left
  out, and what has no mass."
  [beliefs level {:keys [old-parts new-parts live-id]}]
  (when-let [belief (get beliefs level)]
    (let [up-to-level #(subvec (vec %) 1 (inc (long level)))
          old-parts (up-to-level old-parts)
          new-parts (up-to-level new-parts)
          states (group-by #(place old-parts %)
                           (:canonical-order (first old-parts)))
          now #(or (place new-parts %) (place new-parts (live-id %)))]
      (reduce (fn [moved [basin mass]] (update moved basin (fnil + 0.0) mass))
              {}
              (for [[basin mass] belief
                    :when (pos? (double mass))
                    [to share] (shares (get states basin) now (get beliefs 0))]
                [to (* (double mass) (double share))])))))

(defn- option-id-for [model source target]
  (let [oid (if (= source target)
              (sm/stay-option-id source)
              (sm/reach-option-id source target))]
    (when (contains? (:options model) oid) oid)))

(defn- option-pairs [model transfer old-opt]
  (let [srcs (get transfer (:source old-opt) [(:source old-opt)])]
    (if (= :stay (:kind old-opt))
      (vec (distinct (keep (fn [s]
                             (when-let [oid (option-id-for model s s)]
                               [s oid]))
                           srcs)))
      (let [tgts (get transfer (:target old-opt)
                      [(:target old-opt)])]
        (vec (distinct (for [s srcs t tgts
                             :let [oid (option-id-for model s t)]
                             :when oid]
                         [s oid])))))))

(defn- next-distribution [transfer old-next share amount]
  (let [nexts (get transfer old-next [old-next])
        n (max 1 (count nexts))
        part (* (double amount) (double share) (/ 1.0 (double n)))]
    (for [nn nexts :when (> part 0.0)] [nn part])))

(defn- add-transition [acc pair next-state value]
  (update-in acc [:transition-counts pair next-state]
             (fnil + 0.0) (double value)))

(defn- add-outcome [acc pair outcome value]
  (update-in acc [:outcome-counts pair outcome]
             (fnil + 0.0) (double value)))

(defn- add-modality-outcome [acc pair mid outcome value]
  (update-in acc [:modality-outcome-counts pair mid outcome]
             (fnil + 0.0) (double value)))

(defn- add-scalar [acc field pair value]
  (update-in acc [field pair] (fnil + 0.0) (double value)))

(defn- transfer-transitions [acc transfer ctx]
  (let [{:keys [old-row pair share]} ctx]
    (reduce
     (fn [a [old-next c]]
       (reduce (fn [a2 [nn w]] (add-transition a2 pair nn w))
               a (next-distribution transfer old-next share c)))
     acc old-row)))

(defn- transfer-modality-outcomes [acc pair old-mod share]
  (reduce-kv
   (fn [a mid counts]
     (reduce-kv (fn [a2 o c]
                  (add-modality-outcome a2 pair mid o
                                        (* (double c) (double share))))
                a counts))
   acc old-mod))

(defn- transfer-outcomes [acc ctx]
  (let [{:keys [old-out old-mod-out pair share factored?]} ctx]
    (if factored?
      (transfer-modality-outcomes acc pair old-mod-out share)
      (reduce (fn [a [o c]]
                (add-outcome a pair o (* (double c) (double share))))
              acc old-out))))

(defn- add-duration-row [acc pair node]
  (update acc :durations
          (fn [ds]
            (if-let [old (get ds pair)]
              (assoc ds pair (sm/merge-durations old node))
              (assoc ds pair node)))))

(defn- row-payload [old-model k]
  {:old-row (get-in old-model [:transition-counts k] {})
   :old-out (get-in old-model [:outcome-counts k] {})
   :old-mod-out (get-in old-model [:modality-outcome-counts k] {})
   :fail (double (get-in old-model [:failure-counts k] 0.0))
   :dmg (double (get-in old-model [:damage-totals k] 0.0))
   :node (get-in old-model [:durations k])})

(defn- transfer-pair [acc transfer ctx]
  (let [{:keys [payload pair share factored?]} ctx
        {:keys [old-row old-out old-mod-out fail dmg node]} payload
        rctx {:old-row old-row :old-out old-out :old-mod-out old-mod-out
              :pair pair :share share :factored? factored?}
        has-out? (if factored? (seq old-mod-out) (seq old-out))
        a1 (if (seq old-row) (transfer-transitions acc transfer rctx) acc)
        a2 (if has-out? (transfer-outcomes a1 rctx) a1)
        a3 (if (pos? fail)
             (add-scalar a2 :failure-counts pair (* fail share))
             a2)
        a4 (if (pos? dmg)
             (add-scalar a3 :damage-totals pair (* dmg share))
             a3)]
    (if node (add-duration-row a4 pair node) a4)))

(defn- transfer-row-components [acc old-model transfer k]
  (let [old-opt (get-in old-model [:options (second k)])
        pairs (option-pairs (:base-model acc) transfer old-opt)
        factored? (sm/factored? old-model)]
    (if (empty? pairs)
      acc
      (let [payload (row-payload old-model k)
            share (/ 1.0 (double (count pairs)))]
        (reduce (fn [a pair]
                  (transfer-pair a transfer
                                 {:payload payload :pair pair :share share
                                  :factored? factored?}))
                acc pairs)))))

(defn- old-row-keys [old-model]
  (vec (sort-by canon/canonical-key
                (distinct
                 (concat (keys (:transition-counts old-model))
                         (keys (:outcome-counts old-model))
                         (keys (:modality-outcome-counts old-model))
                         (keys (:failure-counts old-model))
                         (keys (:damage-totals old-model))
                         (keys (:durations old-model)))))))

(defn- transfer-all-rows [acc old-model transfer]
  (reduce (fn [a k] (transfer-row-components a old-model transfer k))
          acc (old-row-keys old-model)))

(defn- portal-pairs [transfer old-src old-tgt]
  (let [srcs (get transfer old-src [old-src])
        tgts (get transfer old-tgt [old-tgt])]
    (vec (distinct (for [s srcs t tgts :when (not= s t)] [s t])))))

(defn- add-portal-exits [acc pair exits share]
  (reduce (fn [a [exit c]]
            (update-in a [:portals pair exit]
                       (fnil + 0.0) (* (double c) (double share))))
          acc exits))

(defn- transfer-portal-row [acc transfer [old-src old-tgt] exits]
  (let [pairs (portal-pairs transfer old-src old-tgt)]
    (if (empty? pairs)
      acc
      (let [share (/ 1.0 (double (count pairs)))]
        (reduce (fn [a pair] (add-portal-exits a pair exits share))
                acc pairs)))))

(defn- transfer-portal-rows [acc old-model transfer]
  (reduce-kv (fn [a k exits] (transfer-portal-row a transfer k exits))
             acc (:portals old-model)))

(defn- empty-transfer-acc [base-model]
  {:base-model base-model :transition-counts {}
   :outcome-counts {} :modality-outcome-counts {}
   :failure-counts {} :damage-totals {} :durations {} :portals {}})

(defn- transferred-model [base-model acc old-model]
  (let [portals (if (seq (:portals old-model))
                  (:portals acc)
                  (:portals base-model))
        model (cond-> (-> base-model
                          (assoc :transition-counts (:transition-counts acc)
                                 :outcome-counts (:outcome-counts acc)
                                 :failure-counts (:failure-counts acc)
                                 :damage-totals (:damage-totals acc)
                                 :portals portals
                                 :durations (:durations acc)
                                 :observations (long (:observations old-model 0))))
                (sm/factored? base-model)
                (assoc :modality-outcome-counts
                       (:modality-outcome-counts acc)))]
    (sm/validate-model model)))

(defn transfer-model
  "Transfer sparse model rows from old-model into base-model according to
  old/new partitions and transfer descriptors (or an explicit transfer map)."
  [old-model base-model {:keys [old-part new-part opts transfer-map]}]
  (let [transfer (or transfer-map
                     (partition-transfer-map old-part new-part opts))
        acc0 (empty-transfer-acc base-model)
        acc1 (transfer-all-rows acc0 old-model transfer)
        acc2 (transfer-portal-rows acc1 old-model transfer)]
    (transferred-model base-model acc2 old-model)))

(defn- transfer-base-level [old-level new-partition opts]
  (let [{:keys [micro sojourn-start-tick]} (:current old-level)]
    (levels/make-relational-level
     (long (:level old-level)) new-partition
     (merge opts {:outcome-schema (:outcome-schema old-level)
                  :current-micro (or (:current-micro opts) micro)
                  :since sojourn-start-tick}))))

(defn- transferred-level-model [old-level base-level new-partition opts]
  (let [old-part (:basin-map old-level)
        old-model (:semimarkov old-level)
        base-model (:semimarkov base-level)]
    (if (and (= (:micro->basin old-part) (:micro->basin new-partition))
             (= (:adjacency old-part) (:adjacency new-partition)))
      old-model
      (transfer-model
       old-model base-model
       {:old-part old-part :new-part new-partition
        :transfer-map (:transfer-map opts)
        :opts {:partition-hysteresis
               (get-in opts [:config :partition-hysteresis])}}))))

(defn- finalize-transferred-level [old-level base-level model]
  (assoc base-level
         :semimarkov model
         :options (vec (sort-by (comp canon/canonical-key :id)
                                (vals (:options model))))
         :confidence (assoc (levels/empty-confidence)
                            :visits (get-in old-level [:confidence :visits] 0))
         :stats (:stats old-level)
         :consolidation (:consolidation old-level)
         :cache {:efe nil}))

(defn- on-the-same-visit
  "`level` goes on where `old-level` was. The agent has not moved, so what has
  gone by of its visit still counts. So does the option, with the confidence in
  it, if it leads from the basin that the agent is in now. Otherwise the level
  stays there, which nobody chose, so there is no confidence in it."
  [level old-level]
  (let [old-current (:current old-level)
        level (update level :current merge
                      (select-keys old-current [:began :sojourn :accum]))
        {:keys [id source target kind]}
        (get-in level [:semimarkov :options (:option old-current)])]
    (if (and id (= source (get-in level [:current :basin])))
      (-> level
          (update :current assoc :option id :target target :kind kind)
          (assoc :confidence (:confidence old-level)))
      level)))

(defn transfer-level
  "Build a repartitioned level transferring learned model data from old-level;
  preserves stats/consolidation metadata, the number of choices, the current
  microstate and the visit that the agent is on."
  [old-level new-partition opts]
  (metastable/validate-partition new-partition)
  (let [base-level (transfer-base-level old-level new-partition opts)
        model (transferred-level-model old-level base-level new-partition opts)]
    (-> (finalize-transferred-level old-level base-level model)
        (on-the-same-visit old-level))))
