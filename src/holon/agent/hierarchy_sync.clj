(ns holon.agent.hierarchy-sync
  "Resynchronizes higher hierarchy levels above a repartitioned Level1:
  projects Level1 basin membership into higher-level partitions, transfers
  higher-level sparse models with explicit basin mappings, remaps portal exit
  microstates and clears stale caches/current references."
  (:require [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-transfer :as transfer]
            [holon.agent.metastable :as metastable]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(defn- inverse-transfer [transfer-map]
  (reduce-kv (fn [m old-ids new-ids]
               (reduce (fn [m2 new-id]
                         (update m2 new-id (fnil conj #{}) old-ids))
                       m new-ids))
             {} transfer-map))

(defn- basin-owners [old-part old-lowers]
  (into #{}
        (keep (fn [old-lower] (get-in old-part [:micro->basin old-lower])))
        old-lowers))

(defn- member-owners [old-part lower-old-part lower-new-part nb]
  (basin-owners
   old-part
   (keep (fn [m]
           (let [old-lower (get-in lower-old-part [:micro->basin m])]
             (when (some? old-lower) old-lower)))
         (get-in lower-new-part [:basin->micros nb] []))))

(defn- owners-for-basin
  [{:keys [old-part lower-old-part lower-new-part inv-transfer
           nb fallback]}]
  (let [from-transfer (basin-owners old-part (get inv-transfer nb #{}))
        from-members (if (empty? from-transfer)
                       (member-owners old-part lower-old-part
                                      lower-new-part nb)
                       #{})]
    (cond
      (seq from-transfer) from-transfer
      (seq from-members) from-members
      (some? fallback) #{fallback}
      :else #{})))

(defn- assignments [old-part lower-old-part lower-new-part lower-transfer]
  (let [inv (inverse-transfer lower-transfer)
        new-micros (canon/sort-canonical
                    (keys (:basin->micros lower-new-part)))
        fallback (first (canon/sort-canonical
                         (keys (:basin->micros old-part))))]
    (into (array-map)
          (for [nb new-micros]
            [nb (owners-for-basin
                 {:old-part old-part :lower-old-part lower-old-part
                  :lower-new-part lower-new-part :inv-transfer inv
                  :nb nb :fallback fallback})]))))

(defn- merge-groups [groups xs]
  (let [hit? (fn [g] (boolean (some #(contains? g %) xs)))
        hit (filter hit? groups)
        restg (remove hit? groups)]
    (conj (vec restg) (into (set xs) (mapcat identity hit)))))

(defn- basin-groups [old-part assigns]
  (let [old-ids (canon/sort-canonical (keys (:basin->micros old-part)))
        groups (reduce merge-groups (mapv hash-set old-ids)
                       (vals assigns))]
    (vec (sort-by (fn [g] (canon/canonical-key
                           (first (canon/sort-canonical g))))
                  groups))))

(defn- group-maps [groups]
  (reduce (fn [m g]
            (let [survivor (first (canon/sort-canonical g))]
              (reduce (fn [m2 oid] (assoc m2 oid [survivor]))
                      m g)))
          {} groups))

(defn- survivor-for [id->new owners]
  (let [oid (first (canon/sort-canonical owners))]
    (when oid (first (get id->new oid [oid])))))

(defn- new-members [new-micros assigns id->new]
  (reduce (fn [m nb]
            (let [owner (survivor-for id->new (get assigns nb #{}))]
              (if (nil? owner) m (update m owner (fnil conj []) nb))))
          {} new-micros))

(defn- basin-summary [old-part id members]
  (let [base (or (get-in old-part [:basins id])
                 {:id id :confidence 1.0})]
    (assoc base :id id :members members :size (count members))))

(defn- add-edge [adj s old-nbrs id->new]
  (reduce (fn [a n]
            (let [t (first (get id->new n [n]))]
              (if (and t (not= s t)) (update a s conj t) a)))
          adj old-nbrs))

(defn- add-adjacency [adj id->new [old-id nbrs]]
  (let [s (first (get id->new old-id [old-id]))]
    (if (contains? adj s)
      (add-edge adj s nbrs id->new)
      adj)))

(defn- project-adjacency [old-part id->new new-ids]
  (let [base (into {} (for [id new-ids] [id #{}]))]
    (reduce (fn [adj entry] (add-adjacency adj id->new entry))
            base (:adjacency old-part))))

(defn- add-exit [row exit amount]
  (update row exit (fnil + 0.0) (double amount)))

(defn- exit-map [exits lower-transfer]
  (reduce-kv
   (fn [out exit c]
     (let [nexts (get lower-transfer exit [exit])
           n (max 1 (count nexts))
           share (/ (double c) (double n))]
       (reduce (fn [out2 nxt] (add-exit out2 nxt share)) out nexts)))
   {} exits))

(defn- add-row [m pair row]
  (update m pair
          (fn [old]
            (merge-with (fn [a b] (+ (double a) (double b)))
                        (or old {}) row))))

(defn- add-portal-pairs [acc us vs row]
  (reduce (fn [a [u v]]
            (if (= u v) a (add-row a [u v] row)))
          acc (for [u us v vs] [u v])))

(defn- remap-partition-portals [portals basin-transfer lower-transfer]
  (reduce-kv
   (fn [acc [u v] exits]
     (let [us (get basin-transfer u [u])
           vs (get basin-transfer v [v])
           row (exit-map exits lower-transfer)]
       (if (empty? row) acc (add-portal-pairs acc us vs row))))
   {} portals))

(defn- remap-model-portals [portals lower-transfer]
  (reduce-kv
   (fn [acc pair exits]
     (let [row (exit-map exits lower-transfer)]
       (if (empty? row) acc (assoc acc pair row))))
   {} portals))

(defn- projection-maps [new-micros assigns id->new]
  (let [members (new-members new-micros assigns id->new)
        new-ids (canon/sort-canonical (keys members))
        b2m (into {} (for [[id ms] members]
                       [id (canon/sort-canonical ms)]))
        m2b (into {} (for [[id ms] b2m m ms] [m id]))]
    {:new-ids new-ids :b2m b2m :m2b m2b}))

(defn- higher-partition
  [{:keys [old-part id->new new-micros maps lower-transfer]}]
  (let [{:keys [new-ids b2m m2b]} maps
        basins (into {} (for [[id ms] b2m]
                          [id (basin-summary old-part id ms)]))
        portals (remap-partition-portals (:portals old-part)
                                         id->new lower-transfer)
        metrics (assoc (:metrics old-part {})
                       :n-micro (count new-micros)
                       :n-basins (count new-ids))]
    {:schema-version 1 :type :partition :micro->basin m2b
     :basin->micros b2m :basins basins
     :adjacency (project-adjacency old-part id->new new-ids)
     :portals portals :metrics metrics :status :partition
     :canonical-order new-micros}))

(defn- project-higher-partition [old-part lower-old-part lower-new-part
                                 lower-transfer]
  (let [assigns (assignments old-part lower-old-part lower-new-part
                             lower-transfer)
        groups (basin-groups old-part assigns)
        id->new (group-maps groups)
        new-micros (canon/sort-canonical (keys assigns))
        maps (projection-maps new-micros assigns id->new)
        part (higher-partition
              {:old-part old-part :id->new id->new
               :new-micros new-micros :maps maps
               :lower-transfer lower-transfer})]
    (metastable/validate-partition part)
    {:partition part :basin-transfer id->new}))

(defn- choose-micro [{:keys [old-micro preferred lower-transfer micro->basin]}]
  (let [cands (get lower-transfer old-micro [old-micro])]
    (or (when (contains? micro->basin preferred) preferred)
        (first (filter #(contains? micro->basin %) cands))
        (first (canon/sort-canonical (keys micro->basin))))))

(defn- current-option-id [old-cur new-model new-basin]
  (let [old-oid (:option old-cur)
        opt (get-in new-model [:options old-oid])]
    (if (and opt (= new-basin (:source opt)))
      old-oid
      (let [stay (sm/stay-option-id new-basin)]
        (if (contains? (:options new-model) stay)
          stay
          nil)))))

(defn- set-higher-current [level {:keys [old-lvl micro basin model]}]
  (let [old-cur (:current old-lvl)
        oid (current-option-id old-cur model basin)
        opt (get-in model [:options oid])
        base (or (get-in level [:current]) old-cur)]
    (cond-> (assoc level :current
                   (assoc base :basin basin :micro micro
                          :option oid :target (:target opt) :kind (:kind opt)
                          :start-micro micro :last-micro micro))
      (= oid (:option old-cur)) (assoc :confidence (:confidence old-lvl)))))

(defn archive-level-goals
  "Archive option goal IDs retired by replacing `old-level` with `lvl`."
  [coord old-level lvl]
  (update coord :goal-ids goals/archive-retired
          (map :id (:options old-level)) (map :id (:options lvl))))

(defn sync-level-goal-sdr
  "Refresh the goal SDR block for repartitioned level `idx` from its current
  option, or clear the block when no current option exists, so retired option
  bits are never broadcast to TM apical/features after option archiving."
  [coord idx lvl]
  (if-let [oid (get-in lvl [:current :option])]
    (let [[gids bits] (goals/ensure-goal-sdr (:goal-ids coord) oid)]
      (-> coord
          (assoc :goal-ids gids)
          (assoc-in [:goal-sdrs (long idx)] bits)))
    (update coord :goal-sdrs dissoc (long idx))))

(defn- validated-higher-model [base old-lvl lower-transfer]
  (let [model0 (:semimarkov base)
        old-portals (:portals (:semimarkov old-lvl))]
    ;; When old-model has portal rows, transfer-model transferred those rows
    ;; with source/target basin mapping only, so exits still need one
    ;; lower-transfer remap. If old-model had no portals, base-model's
    ;; portals already came from the projected higher partition (already
    ;; remapped by lower-transfer); remapping again would double-map them.
    (sm/validate-model
     (assoc model0 :portals
            (if (seq old-portals)
              (remap-model-portals (:portals model0) lower-transfer)
              (:portals model0))))))

(defn- resynced-level
  [{:keys [old-lvl new-part micro lower-transfer base]}]
  (let [model (validated-higher-model base old-lvl lower-transfer)
        lvl0 (assoc base :semimarkov model
                    :options (vec (sort-by (comp canon/canonical-key :id)
                                           (vals (:options model))))
                    :cache {:efe nil})]
    (set-higher-current
     lvl0 {:old-lvl old-lvl :micro micro
           :basin (get-in new-part [:micro->basin micro])
           :model model})))

(defn- resync-base
  [{:keys [old-lvl new-part micro btransfer cfg]}]
  (transfer/transfer-level
   old-lvl new-part
   {:config cfg :registry (:registry old-lvl)
    :current-micro micro :transfer-map btransfer}))

(defn- resync-projection [old-lvl lower-old lower-new lower-transfer]
  (let [old-part (:basin-map old-lvl)
        proj (project-higher-partition old-part lower-old lower-new
                                       lower-transfer)]
    {:old-part old-part :new-part (:partition proj)
     :btransfer (:basin-transfer proj)}))

(defn- resync-one [coord {:keys [idx lower-old lower-new lower-transfer cfg]}]
  (let [old-lvl (get-in coord [:levels idx])
        {:keys [old-part new-part btransfer]}
        (resync-projection old-lvl lower-old lower-new lower-transfer)
        micro (choose-micro
               {:old-micro (get-in old-lvl [:current :micro])
                :preferred (get-in coord [:levels (dec idx) :current :basin])
                :lower-transfer lower-transfer
                :micro->basin (:micro->basin new-part)})
        base (resync-base {:old-lvl old-lvl :new-part new-part
                           :micro micro :btransfer btransfer :cfg cfg})
        lvl (resynced-level
             {:old-lvl old-lvl :new-part new-part :micro micro
              :lower-transfer lower-transfer :base base})
        coord1 (-> coord
                   (assoc-in [:levels idx] lvl)
                   (archive-level-goals old-lvl lvl)
                   (sync-level-goal-sdr idx lvl))]
    {:coord coord1 :old-part old-part :new-part new-part
     :basin-transfer btransfer}))

(defn- resync-loop [{:keys [coord idx lower-old lower-new lower-transfer cfg]}]
  (if (>= (long idx) (count (:levels coord)))
    coord
    (let [r (resync-one coord {:idx idx :lower-old lower-old
                               :lower-new lower-new
                               :lower-transfer lower-transfer :cfg cfg})]
      (recur {:coord (:coord r) :idx (inc (long idx))
              :lower-old (:old-part r) :lower-new (:new-part r)
              :lower-transfer (:basin-transfer r) :cfg cfg}))))

(defn- clean-active [coord]
  (let [top (long (levels/highest-active-level coord 0))]
    (if (and (pos? top) (levels/level-has-option? coord top))
      (let [cur (get-in coord [:levels top :current])]
        (assoc coord :active
               {:top-level top :level top :basin (:basin cur)
                :option (:option cur) :target (:target cur)}))
      (assoc coord :active (levels/empty-active)))))

(defn refresh-active [coord]
  (clean-active coord))

(defn sync-higher-levels
  "Resync levels 2+ after Level1 repartition; clears coordinator top-down
  projection and refreshes active-level metadata."
  [coord old-l1-part new-l1-part cfg]
  (let [opts {:partition-hysteresis (get-in cfg [:partition-hysteresis])}
        l1-transfer (transfer/partition-transfer-map
                     old-l1-part new-l1-part opts)
        coord1 (resync-loop {:coord coord :idx 2
                             :lower-old old-l1-part
                             :lower-new new-l1-part
                             :lower-transfer l1-transfer :cfg cfg})]
    (-> coord1
        (assoc :top-down (levels/empty-topdown))
        clean-active)))
