(ns holon.agent.hierarchy-consolidation
  "Slow-cadence hierarchy consolidation: sustained-residual evidence window,
  emergent multi-level spawning criteria, top-level repartitioning and
  partition sync with count/portal/duration/option transfer."
  (:require [holon.agent.hierarchy-goals :as goals]
            [holon.canonical :as canon]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-sync :as hsync]
            [holon.agent.hierarchy-transfer :as transfer]
            [holon.agent.metastable :as metastable]
            [holon.agent.semimarkov :as sm]))

(set! *unchecked-math* true)

(defn level-transition-counts [level]
  (reduce-kv
   (fn [m [src _oid] row]
     (reduce-kv (fn [m2 tgt c]
                  (update-in m2 [src tgt] (fnil + 0.0) (double c)))
                m row))
   {} (get-in level [:semimarkov :transition-counts] {})))

(defn total-transitions [counts]
  (reduce + 0.0
          (for [row (vals counts) c (vals row)] (double c))))

(defn candidate-partition [level cfg]
  (let [counts (level-transition-counts level)
        evidence {:states (planner/basin-ids level) :counts counts}
        cand (metastable/discover-partition
              evidence (levels/metastable-opts cfg))]
    {:partition cand :counts counts}))

(defn- drive-total [df]
  (or (:total-drive df)
      (reduce max 0.0
              (map (fn [m]
                     (max (double (or (:drive m) 0.0))
                          (double (or (:floor-proximity m) 0.0))))
                   (vals (:needs df {}))))
      0.0))

(defn- explicit-residual [step-data]
  (let [total (double (drive-total (:drive-features step-data)))
        explicit (double (or (:drive-residual step-data)
                             (:critic-residual step-data)
                             (:td-residual step-data)
                             (:residual step-data)
                             0.0))]
    (max 0.0 total explicit)))

(defn- free-energy-excess [coord step-data]
  (let [raw (or (:tree-free-energy step-data) (:free-energy step-data))]
    (when (and (number? raw) (canon/finite-number? raw))
      (let [fe (max 0.0 (double raw))
            base (get-in coord [:spawn :fe-baseline])
            has-base? (and (number? base) (canon/finite-number? base))
            excess (if has-base? (max 0.0 (- fe (double base))) 0.0)
            base' (if has-base? (+ (* 0.98 (double base)) (* 0.02 fe)) fe)]
        [excess base']))))

(defn- residual-sample [coord step-data]
  (let [explicit (explicit-residual step-data)
        [excess base] (or (free-energy-excess coord step-data) [0.0 nil])]
    [(max explicit (double excess)) base]))

(defn- window-length [cfg]
  (min 256 (max (inc (long (:level-horizon cfg 2)))
                (long (:spawn-min-evidence cfg 20)))))

(defn record-residual [coord step-data]
  (let [target (window-length (:config coord))
        [sample base] (residual-sample coord step-data)
        window (:evidence-window (:spawn coord []))
        coord' (if (some? base)
                 (assoc-in coord [:spawn :fe-baseline] (double base))
                 coord)]
    (assoc-in coord' [:spawn :evidence-window]
              (vec (take-last target (conj (vec window) (double sample)))))))

(defn- sustained-residual? [coord cfg]
  (let [target (window-length cfg)
        window (vec (get-in coord [:spawn :evidence-window] []))
        positives (count (filter #(pos? (double %)) window))
        needed (max 1 (quot (+ (* 3 target) 3) 4))
        last-v (double (or (peek window) 0.0))]
    (and (>= (count window) target)
         (>= positives needed)
         (pos? last-v))))

(defn- spawn-capacity-reasons [coord]
  (let [cfg (:config coord)
        n (count (:levels coord))
        top (dec n)
        max-levels (long (:max-levels cfg 4))
        spawn-max (long (:spawn-max-levels cfg 4))]
    (cond-> []
      (< top 1) (conj :no-relational-level)
      (>= n (inc max-levels)) (conj :max-levels)
      (> n spawn-max) (conj :spawn-max-levels))))

(defn- partition-shape-reasons [cfg cand]
  (let [m (:metrics cand)
        status (:status cand)
        min-dwell (double (:min-dwell-ratio cfg 0.75))
        max-flux (double (:max-boundary-flux cfg 0.25))]
    (cond-> []
      (not= :partition status)
      (conj (if (= :flat status) :flat :no-partition))
      (< (double (get m :internal-dwell-ratio 0.0)) min-dwell)
      (conj :low-dwell)
      (> (double (get m :boundary-flux 1.0)) max-flux)
      (conj :high-boundary-flux))))

(defn- partition-evidence-reasons [cfg cand]
  (let [m (:metrics cand)
        score (double (get m :partition-score 0.0))]
    (cond-> []
      (<= score 0.0)
      (conj :no-partition-gain))))

(defn- partition-reasons [cfg cand]
  (vec (concat (partition-shape-reasons cfg cand)
               (partition-evidence-reasons cfg cand))))

(defn- spawn-reasons [coord {:keys [partition counts]}]
  (let [cfg (:config coord)
        min-evidence (double (:spawn-min-evidence cfg 20))]
    (vec (concat (spawn-capacity-reasons coord)
                 (partition-reasons cfg partition)
                 (cond-> []
                   (< (total-transitions counts) min-evidence)
                   (conj :insufficient-evidence)
                   (not (sustained-residual? coord cfg))
                   (conj :no-sustained-residual))))))

(defn- hysteresis-need [cfg]
  (max 1 (long (get-in cfg [:partition-hysteresis :cadences] 2))))

(defn- add-portal-count [m m2b {:keys [src tgt c]}]
  (let [su (get m2b src)
        tv (get m2b tgt)]
    (if (and su tv (not= su tv))
      (update-in m [[su tv] src] (fnil + 0.0) (double c))
      m)))

(defn- add-portals-row [m m2b src row]
  (reduce-kv (fn [m2 tgt c]
               (add-portal-count m2 m2b {:src src :tgt tgt :c c}))
             m row))

(defn- candidate-portals [partition counts]
  (let [m2b (:micro->basin partition)]
    (reduce-kv (fn [m src row] (add-portals-row m m2b src row))
               {} counts)))

(defn- append-bounded [v x]
  (vec (take-last 16 (conj (vec v) x))))

(defn- spawn-summary [partition counts tick]
  {:tick tick :status (:status partition)
   :n-basins (get-in partition [:metrics :n-basins] 0)
   :diameter (get-in partition [:metrics :micro-diameter] 0)
   :transitions (total-transitions counts)})

(defn- add-spawn-row [model m2b u row]
  (reduce-kv
   (fn [m v c]
     (let [su (get m2b u)
           tv (get m2b v)
           stay? (= su tv)
           oid (cond
                 (or (nil? su) (nil? tv)) nil
                 stay? (sm/stay-option-id su)
                 :else (sm/reach-option-id su tv))
           target (if stay? su tv)]
       (if (and oid (contains? (:options m) oid))
         (update-in m [:transition-counts [su oid] target]
                    (fnil + 0.0) (double c))
         m)))
   model row))

(defn- spawn-option-target [model candidate u v]
  (let [m2b (:micro->basin candidate)
        su (get m2b u)
        tv (get m2b v)
        sp-oid (cond
                 (or (nil? su) (nil? tv)) nil
                 (= su tv) (sm/stay-option-id su)
                 :else (sm/reach-option-id su tv))]
    (when (and sp-oid (contains? (:options model) sp-oid))
      [su sp-oid])))

(defn- add-outcome-share [model k orow w]
  (sm/merge-scaled-outcome-row model k orow w))

(defn- add-spawn-target-outcomes [model {:keys [candidate u orow row ttotal]}]
  (reduce-kv
   (fn [m2 v c]
     (if-let [[su sp-oid] (spawn-option-target m2 candidate u v)]
       (add-outcome-share m2 [su sp-oid] orow (/ (double c) ttotal))
       m2))
   model row))

(defn- add-spawn-row-outcomes
  [model {:keys [candidate top-model u oid row]}]
  (let [k [u oid]
        orow (if (sm/factored? top-model)
               (get-in top-model [:modality-outcome-counts k])
               (get-in top-model [:outcome-counts k]))
        ttotal (reduce + 0.0 (vals row))]
    (if (and (seq orow) (pos? ttotal))
      (add-spawn-target-outcomes
       model {:candidate candidate :u u :orow orow :row row :ttotal ttotal})
      model)))

(defn- add-spawn-outcomes [model candidate top-model]
  (reduce-kv
   (fn [m [u oid] row]
     (add-spawn-row-outcomes
      m {:candidate candidate :top-model top-model :u u :oid oid :row row}))
   model (:transition-counts top-model)))

(defn- seed-spawned-evidence [model]
  (let [total (reduce + 0.0
                      (mapcat vals (vals (:transition-counts model))))]
    (assoc model :observations (long (Math/round total)))))

(defn- seed-spawned-model [model candidate counts top-model]
  (let [m2b (:micro->basin candidate)
        seeded (reduce-kv (fn [m u row] (add-spawn-row m m2b u row))
                          model counts)
        seeded (add-spawn-outcomes seeded candidate top-model)]
    (seed-spawned-evidence seeded)))

(defn- spawned-level
  "The level above the top one. The agent has been in its basin at least since
  it came to the one below."
  [coord candidate counts]
  (let [top (peek (:levels coord))
        idx (count (:levels coord))
        lvl (levels/make-relational-level
             idx candidate
             {:config (:config coord) :outcome-schema (:outcome-schema top)
              :current-micro (get-in top [:current :basin])
              :since (get-in top [:current :sojourn-start-tick])})
        model (seed-spawned-model (:semimarkov lvl) candidate counts
                                  (:semimarkov top))]
    (-> lvl
        (assoc :semimarkov model
               :options (planner/option-records model))
        (update :current merge (select-keys (:current top) [:began])))))

(defn- spawn-level [coord partition counts tick]
  (let [candidate (assoc partition :portals (candidate-portals partition counts))
        idx (count (:levels coord))
        lvl (spawned-level coord candidate counts)
        coord1 (-> coord
                   (assoc :levels (conj (:levels coord) lvl))
                   (update-in [:stats :dormant-ticks] assoc idx 0)
                   (levels/bump-stat :spawns 1)
                   (hsync/sync-level-goal-sdr idx lvl)
                   (assoc-in [:spawn :pending-candidate] nil)
                   (assoc-in [:spawn :pending-count] 0)
                   (assoc-in [:spawn :last-result]
                             {:status :spawned :level idx
                              :candidate (spawn-summary candidate counts tick)}))]
    (levels/record-event
     coord1 {:tick tick :level idx :kind :level-spawned
             :cause :consolidation
             :n-basins (get-in candidate [:metrics :n-basins] 0)
             :diameter (get-in candidate [:metrics :micro-diameter] 0)})))

(defn- reject-spawn [coord spawn summary reasons]
  (let [spawn1 (-> spawn
                   (assoc :candidates
                          (append-bounded (:candidates spawn []) summary))
                   (assoc :rejected
                          (append-bounded (:rejected spawn [])
                                          (assoc summary :reasons (vec reasons))))
                   (assoc :pending-candidate nil
                          :pending-count 0
                          :last-result {:status :rejected
                                        :reasons (vec reasons)}))]
    (assoc coord :spawn spawn1)))

(defn- pending-spawn [coord spawn {:keys [partition summary cnt]}]
  (let [spawn1 (-> spawn
                   (assoc :candidates
                          (append-bounded (:candidates spawn []) summary))
                   (assoc :pending-candidate partition
                          :pending-count cnt
                          :last-result {:status :pending
                                        :pending-count cnt}))]
    (assoc coord :spawn spawn1)))

(defn- apply-spawn-eval [coord {:keys [partition counts reasons]} tick]
  (let [spawn (:spawn coord)
        summary (spawn-summary partition counts tick)
        coord1 (assoc-in coord [:spawn :candidates]
                         (append-bounded (:candidates spawn []) summary))]
    (if (seq reasons)
      (reject-spawn coord spawn summary reasons)
      (let [pending (:pending-candidate spawn)
            same? (and pending
                       (= (:micro->basin pending) (:micro->basin partition)))
            cnt (if same? (inc (long (:pending-count spawn 0))) 1)]
        (if (>= cnt (hysteresis-need (:config coord)))
          (spawn-level coord1 partition counts tick)
          (pending-spawn coord1 spawn
                         {:partition partition :summary summary :cnt cnt}))))))

(defn- transfer-descriptors-for [old-part new-part cfg]
  (metastable/transfer-descriptors
   old-part new-part
   {:partition-hysteresis (get-in cfg [:partition-hysteresis])}))

(defn- transfer-stats [descs]
  (frequencies (map :kind descs)))

(defn- top-repartition-context [coord]
  (let [levels (:levels coord)
        n (count levels)]
    (when (>= n 3)
      (let [idx (dec n)]
        {:idx idx :top (nth levels idx) :child (nth levels (dec idx))}))))

(defn- level1-transfer-stats [old-part new-part cfg]
  (let [stats (transfer-stats
               (transfer-descriptors-for old-part new-part cfg))]
    {:splits (long (get stats :split 0))
     :merges (long (get stats :merge 0))}))

(defn- accept-repartition [coord {:keys [idx top]} candidate tick]
  (let [cfg (:config coord)
        lvl (transfer/transfer-level top candidate {:config cfg})
        {:keys [splits merges]} (level1-transfer-stats (:basin-map top)
                                                       candidate cfg)]
    (-> coord
        (hsync/archive-level-goals top lvl)
        (hsync/sync-level-goal-sdr idx lvl)
        (assoc-in [:levels idx] lvl)
        (assoc-in [:levels idx :consolidation :pending-transfer] nil)
        (update-in [:stats :splits] (fnil + 0) splits)
        (update-in [:stats :merges] (fnil + 0) merges)
        (assoc-in [:consolidation :last-repartition]
                  {:status :accepted :level idx
                   :splits splits :merges merges})
        (levels/record-event
         {:tick tick :level idx :kind :level-repartitioned
          :cause :consolidation :splits splits :merges merges})
        hsync/refresh-active)))

(defn- pending-repartition [coord {:keys [idx top]} candidate tick]
  (let [pending (get-in top [:consolidation :pending-transfer])
        sig (:micro->basin candidate)
        same? (and (map? pending) (= (:signature pending) sig))
        cnt (if same? (inc (long (:count pending 0))) 1)
        need (hysteresis-need (:config coord))]
    (if (>= cnt need)
      (accept-repartition coord {:idx idx :top top} candidate tick)
      (-> coord
          (assoc-in [:levels idx :consolidation :pending-transfer]
                    {:signature sig :partition candidate :count cnt})
          (assoc-in [:consolidation :last-repartition]
                    {:status :pending :level idx :count cnt})))))

(defn- repartition-top-level [coord tick]
  (if-let [{:keys [idx top child]} (top-repartition-context coord)]
    (let [{:keys [partition]} (candidate-partition child (:config coord))
          cur-sig (get-in top [:basin-map :micro->basin])
          cand-sig (get-in partition [:micro->basin])]
      (cond
        (not= :partition (:status partition))
        (-> coord
            (assoc-in [:levels idx :consolidation :pending-transfer] nil)
            (assoc-in [:consolidation :last-repartition]
                      {:status :rejected :level idx
                       :reason (:status partition)}))
        (= cur-sig cand-sig)
        (-> coord
            (assoc-in [:levels idx :consolidation :pending-transfer] nil)
            (assoc-in [:consolidation :last-repartition]
                      {:status :stable :level idx}))
        :else (pending-repartition coord {:idx idx :top top} partition tick)))
    coord))

(defn- scan-eval [coord]
  (let [levels (:levels coord)]
    (when (>= (count levels) 2)
      (let [top (peek levels)
            {:keys [partition counts]} (candidate-partition top (:config coord))]
        {:partition partition :counts counts
         :reasons (spawn-reasons coord {:partition partition
                                        :counts counts})}))))

(defn- consolidation-result [coord1 coord2 tick]
  {:tick tick
   :repartition (get-in coord1 [:consolidation :last-repartition])
   :spawn (get-in coord2 [:spawn :last-result])})

(defn- consolidate-scan [coord data]
  (let [tick (long (:tick data))
        coord1 (repartition-top-level coord tick)
        eval (scan-eval coord1)
        coord2 (if eval
                 (apply-spawn-eval coord1 eval tick)
                 (assoc-in coord1 [:spawn :last-result]
                           {:status :rejected :reasons [:no-relational-level]}))
        result (consolidation-result coord1 coord2 tick)]
    (-> coord2
        (update-in [:stats :consolidations] (fnil inc 0))
        (assoc-in [:consolidation :last-result]
                  {:status :consolidated :tick tick
                   :spawn (:spawn result)
                   :repartition (:repartition result)})
        (assoc-in [:consolidation :last-consolidation] result))))

(declare consolidate-now)

(defn maybe-consolidate [coord data]
  (let [tick (long (:tick data))
        due (long (get-in coord [:consolidation :next-due-tick] 0))]
    (if (>= tick due)
      (consolidate-now coord data)
      coord)))

(defn- residual-data? [data]
  (boolean (some #(contains? data %)
                 [:drive-features :drive-residual :critic-residual
                  :td-residual :tree-free-energy :free-energy
                  :cumulative-free-energy :residual])))

(defn consolidate-now [coord data]
  (let [tick (long (or (:tick data) (get-in coord [:clock :tick] 0)))
        interval (max 1 (long (get-in coord [:consolidation :interval] 64)))
        data (assoc data :tick tick)
        coord1 (if (residual-data? data)
                 (record-residual coord data)
                 coord)]
    (-> (consolidate-scan coord1 data)
        (assoc-in [:consolidation :next-due-tick] (+ tick interval)))))

(defn- apply-level1-transfer [coord old-level lvl {:keys [part splits merges]}]
  (let [tick (long (get-in coord [:clock :tick] 0))]
    (-> coord
        (hsync/archive-level-goals old-level lvl)
        (hsync/sync-level-goal-sdr 1 lvl)
        (assoc-in [:levels 1] lvl)
        (assoc-in [:levels 1 :consolidation :evidence-count]
                  (long (:evidence-count part 0)))
        (update-in [:stats :splits] (fnil + 0) splits)
        (update-in [:stats :merges] (fnil + 0) merges)
        (levels/record-event
         {:tick tick :level 1 :kind :level-repartitioned
          :cause :consolidation :splits splits :merges merges}))))

(defn- level1-transfer-accept [coord part lvl]
  (let [cfg (:config coord)
        old-level (get-in coord [:levels 1])
        old-part (:basin-map old-level)
        new-part (:partition part)
        dstats (merge {:part part}
                      (level1-transfer-stats old-part new-part cfg))
        coord1 (apply-level1-transfer coord old-level lvl dstats)]
    (hsync/sync-higher-levels coord1 old-part new-part cfg)))

(defn sync-level1-partition [coord part]
  (let [old (get-in coord [:levels 1])
        new-part (:partition part)]
    (if (= (:micro->basin (:basin-map old)) (:micro->basin new-part))
      (let [part-reg (:registry part)]
        (-> coord
            (assoc-in [:levels 1 :registry]
                      (if (seq (:id->state part-reg))
                        part-reg
                        (get-in coord [:levels 1 :registry])))
            (assoc-in [:levels 1 :consolidation :evidence-count]
                      (long (:evidence-count part 0)))))
      (let [lvl (transfer/transfer-level
                 old new-part
                 {:config (:config coord) :registry (:registry part)})]
        (level1-transfer-accept coord part lvl)))))
