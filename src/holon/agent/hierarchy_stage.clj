(ns holon.agent.hierarchy-stage
  "Event-driven hierarchy stage: bounded event clock, boundary crossing
  detection, sojourn aggregation, top-down selection/projection, semi-Markov
  option updates, interrupts, hindsight relabeling and slow consolidation."
  (:require [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy-consolidation :as consolidation]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-interrupts :as interrupts]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-portal :as portal]
            [holon.agent.hierarchy-transfer :as transfer]
            [holon.agent.hierarchy-validation :as hv]
            [holon.agent.metastable :as metastable]))

(set! *unchecked-math* true)

(defn- add-accum [acc data]
  {:reward (+ (double (:reward acc 0.0))
              (double (or (:reward data) 0.0)))
   :need-deltas (merge-with + (:need-deltas acc {})
                            (or (:need-deltas data) {}))
   :events (vec (take-last 64 (concat (:events acc [])
                                     (or (:events data) []))))
   :damage (+ (double (:damage acc 0.0))
              (double (or (:damage data) 0.0)))})

(defn- accum-step [level step-data]
  (assoc-in level [:current :accum]
            (add-accum (get-in level [:current :accum]
                               (levels/empty-accum))
                       step-data)))

(defn- accum-summary [level summary]
  (assoc-in level [:current :accum]
            (add-accum (get-in level [:current :accum]
                               (levels/empty-accum))
                       summary)))

(defn- termination-event [cur spec]
  {:tick (long (:tick spec)) :level (long (:level-index spec))
   :kind :option-terminated :cause :boundary-crossing
   :from-basin (:prev-basin spec) :to-basin (:next-basin spec)
   :from-micro (:prev-micro spec) :to-micro (:next-micro spec)
   :option (:oid spec) :target (:target spec) :option-kind (:kind spec)
   :duration (:tau spec) :outcome (:outcome spec)
   :reward (double (get-in cur [:accum :reward] 0.0))
   :need-deltas (get-in cur [:accum :need-deltas] {})})

(defn- add-relabel-adjacency [level spec res]
  (if (:relabel? res)
    (let [a (:prev-basin spec)
          b (:next-basin spec)]
      (update-in level [:basin-map :adjacency]
                 (fn [adj]
                   (-> adj
                       (update a (fnil conj #{}) b)
                       (update b (fnil conj #{}) a)))))
    level))

(defn- model-updated-level [level spec res]
  (let [model (:model res)]
    (-> level
        (assoc :semimarkov model
               :options (planner/option-records model))
        (update-in [:stats :ticks] (fnil inc 0))
        (cond-> (:relabel? res)
          (update-in [:stats :relabels] (fnil inc 0)))
        (add-relabel-adjacency spec res))))

(defn- termination-level [level spec res]
  (-> (model-updated-level level spec res)
      (update-in [:stats :boundary-crossings] (fnil inc 0))))

(defn- termination-update [level spec cur]
  (let [oid (:option cur)
        tick (long (:tick spec))
        start (long (:sojourn-start-tick cur 0))
        tau (max 1 (- tick start))
        outcome (levels/encode-outcome level (:accum cur))
        damage (interrupts/interrupt-damage cur)
        tspec (assoc spec :oid oid :tau tau :outcome outcome
                     :target (:target cur) :kind (:kind cur)
                     :damage damage)
        res (interrupts/apply-boundary-model level tspec)
        ev (assoc (termination-event cur tspec)
                  :failure? (boolean (:failure? res))
                  :damage (:damage res)
                  :relabel? (boolean (:relabel? res))
                  :relabel-option (:relabel-option res))]
    {:level (termination-level level tspec res)
     :event ev
     :relabel? (:relabel? res)}))

(declare select-for-level bubble-level set-fresh-current select-fresh-levels)

(defn- terminate-option [coord spec]
  (let [idx (:level-index spec)
        level (get-in coord [:levels idx])
        cur (:current level)
        out (termination-update level (assoc spec :cfg (:config coord)) cur)
        tick (long (:tick spec))]
    (-> coord
        (assoc-in [:levels idx] (:level out))
        (levels/bump-stat :boundary-crossings 1)
        (cond-> (:relabel? out) (levels/bump-stat :relabels 1))
        (levels/record-event (:event out) (:ctx spec))
        (levels/set-current-basin {:level-index idx :basin (:next-basin spec)
                                   :micro (:next-micro spec) :tick tick}))))

(defn- selected-level [level sel cfg]
  (let [margin (double (:margin sel))
        alternatives (dec (count (get-in sel [:efe :scores])))
        visits (inc (long (get-in level [:confidence :visits] 0)))
        conf (planner/confidence-factor margin visits cfg)]
    (-> level
        (assoc-in [:confidence :alternatives] alternatives)
        (assoc-in [:confidence :efe-margin] margin)
        (assoc-in [:confidence :planning-uncertainty]
                  (if (pos? alternatives) (double (:uncertainty sel)) 1.0))
        (assoc-in [:confidence :visits] visits)
        (assoc-in [:confidence :efe-confidence] conf)
        (assoc-in [:cache :efe] (:efe sel))
        (assoc-in [:current :option] (:option sel))
        (assoc-in [:current :target] (:target sel))
        (assoc-in [:current :kind] (:kind sel))
        (update-in [:stats :ticks] (fnil inc 0)))))

(defn- parent-context [coord level-index level]
  (let [parent (get-in coord [:levels (inc (long level-index))])
        td (get-in parent [:cache :top-down])]
    (when (and td (seq (:V td)))
      {:td td :idx (planner/basin-index-map level)})))

(defn- level-belief
  "What was inferred of the place at this level, over the basins that it has
  now. Without :inferred-partitions it is about those already."
  [coord level-index {:keys [inferred-beliefs inferred-partitions]}]
  (if inferred-partitions
    (let [registry (get-in coord [:levels 0 :registry])]
      (transfer/transfer-belief
       inferred-beliefs level-index
       {:old-parts inferred-partitions
        :new-parts (map :basin-map (:levels coord))
        :live-id #(grounding/canonical-id registry %)}))
    (get inferred-beliefs level-index)))

(defn- merge-parent-opts [ctx coord level-index level]
  (let [belief (level-belief coord level-index ctx)
        ctx' (cond-> ctx (seq belief) (assoc :inferred-belief belief))]
    (or (when-let [p (parent-context coord level-index level)]
          (when-let [po (planner/project-for-level
                         (:td p)
                         {:cfg (:config coord) :drive-features (:drive-features ctx)
                          :uncertainty (:uncertainty ctx)
                          :state-index-fn (fn [b] (get (:idx p) b))})]
            (merge ctx' po)))
        ctx')))

(defn- selection-event [m]
  {:tick (long (:tick m)) :level (long (:level-index m))
   :kind :option-selected :cause :replan :basin (:basin m)
   :option (get-in m [:sel :option]) :target (get-in m [:sel :target])
   :option-kind (get-in m [:sel :kind])
   :margin (get-in m [:sel :margin])
   :risk-penalty (double (or (get-in m [:sel :risk-penalty]) 0.0))
   :confidence (get-in m [:level1 :confidence :efe-confidence])})

(defn- selection-coord [coord level-index basin m]
  (let [{:keys [level1 td sel gids bits]} m
        c1 (-> coord
                (assoc-in [:levels level-index] level1)
                (assoc-in [:levels level-index :cache :top-down] td)
                (assoc :goal-ids gids)
                (assoc-in [:goal-sdrs (long level-index)] bits)
                (assoc :active (levels/selection-active
                                (assoc-in coord [:levels level-index] level1)
                                level-index basin sel))
                (levels/bump-stat :top-down-applied 1))]
    (if (= 1 (long level-index))
      (assoc c1 :top-down td)
      c1)))

(defn- commit-selection [coord level-index basin {:keys [level1 sel ctx tick]}]
  (let [sctx (portal/selection-ctx coord level-index (assoc ctx :tick tick))
        td (planner/project-top-down level1 (:config coord) sctx)
        [gids bits] (goals/ensure-goal-sdr (:goal-ids coord) (:option sel))
        coord1 (selection-coord coord level-index basin
                                {:level1 level1 :td td :sel sel
                                 :gids gids :bits bits})]
    (levels/record-event
     coord1 (selection-event
             {:level-index level-index :basin basin
              :sel sel :level1 level1 :tick tick}))))

(defn- select-for-level [coord {:keys [level-index ctx]}]
  (let [level (get-in coord [:levels level-index])
        basin (get-in level [:current :basin])]
    (if (nil? basin)
      coord
      (let [sctx (merge-parent-opts ctx coord level-index level)
            sel (planner/select-option level sctx (:config coord))
            tick (long (or (:tick sctx)
                           (get-in coord [:clock :tick] 0)))
            level1 (selected-level level sel (:config coord))]
        (commit-selection coord level-index basin
                          {:level1 level1 :sel sel :ctx sctx :tick tick})))))

(defn- within-basin-step [coord {:keys [level-index micro tick]}]
  (let [cur (get-in coord [:levels level-index :current])
        start (long (:sojourn-start-tick cur 0))
        soj (max (long (:sojourn cur 0)) (- (long tick) start))]
    (-> coord
        (assoc-in [:levels level-index :current :micro] micro)
        (assoc-in [:levels level-index :current :last-micro] micro)
        (assoc-in [:levels level-index :current :sojourn] soj))))

(defn- within-level-at-event [level summary next tick]
  (let [l1 (if (some? summary) (accum-summary level summary) level)
        cur (:current l1)
        start (long (:sojourn-start-tick cur 0))
        soj (max (long (:sojourn cur 0)) (- (long tick) start))]
    (-> l1
        (assoc-in [:current :micro] next)
        (assoc-in [:current :last-micro] next)
        (assoc-in [:current :sojourn] soj))))

(defn- init-basin-and-select [coord {:keys [level-index basin micro tick ctx]}]
  (-> coord
      (levels/set-current-basin {:level-index level-index :basin basin
                                 :micro micro :tick tick})
      (select-for-level {:level-index level-index :ctx ctx})))

(defn- bubble-boundary [coord tr cur nxt]
  (let [idx (:level-index tr)
        level (get-in coord [:levels idx])
        summary (:summary tr)
        lvl1 (if (some? summary) (accum-summary level summary) level)
        old-acc (get-in lvl1 [:current :accum])
        ctx (:ctx tr)
        tick (long (:tick ctx))
        coord1 (-> coord
                   (assoc-in [:levels idx] lvl1)
                   (terminate-option
                    {:level-index idx :prev-micro (:prev tr)
                     :next-micro (:next tr) :prev-basin cur
                     :next-basin nxt :tick tick :ctx ctx}))]
    (-> (bubble-level coord1 {:level-index (inc (long idx)) :prev cur
                              :next nxt :summary old-acc :ctx ctx})
        (select-for-level {:level-index idx :ctx ctx}))))

(defn- bubble-level [coord {:keys [level-index prev next summary ctx]}]
  (if (>= (long level-index) (count (:levels coord)))
    coord
    (let [level (get-in coord [:levels level-index])
          cur (get-in level [:current :basin])
          nxt (levels/mapped-basin level next)
          tick (long (:tick ctx))]
      (cond
        (and (nil? cur) (nil? nxt)) coord
        (nil? cur) (init-basin-and-select
                    coord {:level-index level-index :basin nxt :micro next
                           :tick tick :ctx ctx})
        (or (nil? nxt) (= cur nxt))
        (assoc-in coord [:levels level-index]
                  (within-level-at-event level summary next tick))
        :else (bubble-boundary coord
                               {:level-index level-index :prev prev
                                :next next :summary summary :ctx ctx}
                               cur nxt)))))

(defn- level1-boundary [coord {:keys [prev next cur nxt ctx]}]
  (let [level (get-in coord [:levels 1])
        old-acc (get-in level [:current :accum])
        tick (long (:tick ctx))
        coord1 (terminate-option
                coord {:level-index 1 :prev-micro prev :next-micro next
                       :prev-basin cur :next-basin nxt
                       :tick tick :ctx ctx})]
    (-> (bubble-level coord1 {:level-index 2 :prev cur :next nxt
                              :summary old-acc :ctx ctx})
        (select-for-level {:level-index 1 :ctx ctx}))))

(defn- init-level-chain [coord {:keys [level-index basin micro tick ctx]}]
  (let [chain (levels/init-chain coord {:level-index level-index
                                        :basin basin :micro micro})]
    (if (empty? chain)
      coord
      (-> coord
          (set-fresh-current chain tick)
          (select-fresh-levels chain ctx)))))

(defn- advance-level1 [coord {:keys [prev next ctx]}]
  (let [level (get-in coord [:levels 1])
        cur (get-in level [:current :basin])
        nxt (levels/mapped-basin level next)
        tick (long (:tick ctx))]
    (cond
      (and (nil? cur) (nil? nxt)) coord
      (nil? cur) (init-level-chain
                  coord {:level-index 1 :basin nxt :micro next
                         :tick tick :ctx ctx})
      (or (nil? nxt) (= cur nxt))
      (within-basin-step coord {:level-index 1
                                :micro (or next (:micro (:current level)))
                                :tick tick})
      :else (level1-boundary coord {:prev prev :next next
                                    :cur cur :nxt nxt :ctx ctx}))))

(defn- process-level1 [coord step-data]
  (if (< (count (:levels coord)) 2)
    coord
    (let [level (get-in coord [:levels 1])
          cur-basin (get-in level [:current :basin])
          coord0 (if cur-basin
                   (assoc-in coord [:levels 1] (accum-step level step-data))
                   coord)]
      (advance-level1 coord0
                      {:prev (:prev-state-id step-data)
                       :next (:next-state-id step-data)
                       :ctx step-data}))))

(defn- interruptible-level? [coord idx tick]
  (let [cur (get-in coord [:levels idx :current])
        start (long (:sojourn-start-tick cur 0))]
    (and (some? (:basin cur))
         (some? (:option cur))
         (pos? (- (long tick) start)))))

(defn- bubble-interrupt
  "The visit of the level above goes on, with what was gathered below."
  [coord idx summary]
  (let [above (inc (long idx))]
    (cond-> coord
      (some? (get-in coord [:levels above :current :basin]))
      (update-in [:levels above] accum-summary summary))))

(defn- check-interrupts [coord ctx]
  (let [tick (long (:tick ctx))
        [coord1 affected]
        (reduce (fn [[c acc] idx]
                  (if-let [r (and (interruptible-level? c idx tick)
                                  (interrupts/interrupt-one c idx ctx))]
                    [(bubble-interrupt (:coord r) idx (get-in c [:levels idx :current :accum]))
                     (conj acc (:level-index r))]
                    [c acc]))
                [coord []] (range 1 (count (:levels coord))))]
    (reduce (fn [c idx]
              (select-for-level c {:level-index idx :ctx ctx}))
            coord1 (reverse affected))))

(defn- add-level1 [coord part]
  (let [lvl (levels/make-relational-level
             1 (:partition part)
             {:config (:config coord)
              :outcome-schema (get-in coord [:levels 0 :outcome-schema])
              :registry (:registry part)})]
    (-> coord
        (assoc :levels (conj (:levels coord) lvl))
        (update-in [:stats :dormant-ticks] assoc 1 0)
        (levels/bump-stat :spawns 1)
        (levels/record-event {:tick (long (get-in coord [:clock :tick] 0))
                              :level 1 :kind :level-spawned
                              :cause :partition}))))

(defn- sync-level-from-partition [coord part]
  (let [levels (:levels coord)
        p (:partition part)]
    (cond
      (not= :partition (:status p)) coord
      (<= (count levels) 1) (add-level1 coord part)
      :else (consolidation/sync-level1-partition coord part))))

(defn- update-partitioner [coord prev next]
  (let [part0 (get-in coord [:consolidation :partitioner])
        part (if (and prev next)
               (metastable/observe-transition part0 prev next)
               part0)]
    (-> coord
        (assoc-in [:consolidation :partitioner] part)
        (assoc-in [:consolidation :last-result] (:last-result part))
        (assoc-in [:consolidation :registry] (:registry part)))))

(defn- fresh-state-id [data]
  (or (:next-state-id data) (:prev-state-id data)))

(defn- set-level0-micro [coord data]
  (let [micro (fresh-state-id data)
        reg (when-let [g (:grounding data)]
              (or (:registry g) g))
        l0 (get-in coord [:levels 0])]
    (-> coord
        (assoc-in [:levels 0 :registry] (or reg (:registry l0)))
        (assoc-in [:levels 0 :current :micro] micro)
        (assoc-in [:levels 0 :current :last-micro] micro))))

(defn- update-level0 [coord step-data]
  (-> (set-level0-micro coord step-data)
      (update-in [:levels 0 :stats :ticks] (fnil inc 0))))

(defn- level-active-at? [coord idx tick]
  (boolean (some (fn [ev]
                   (and (= (long tick) (long (:tick ev)))
                        (= (long idx) (long (:level ev)))))
                 (:events coord))))

(defn- bump-dormant-one [coord idx tick]
  (if (level-active-at? coord idx tick)
    coord
    (update-in coord [:stats :dormant-ticks] update idx (fnil inc 0))))

(defn- bump-dormant-ticks [coord tick]
  (reduce (fn [c idx] (bump-dormant-one c idx tick))
          coord (range 1 (count (:levels coord)))))

(defn- refresh-top-down-level [coord idx step-data]
  (let [td (get-in coord [:levels idx :cache :top-down])]
    (if td
      (let [td1 (planner/refresh-top-down td (:config coord)
                                          (:drive-features step-data)
                                          (:uncertainty step-data))]
        (-> coord
            (assoc-in [:levels idx :cache :top-down] td1)
            (cond-> (= 1 (long idx)) (assoc :top-down td1))))
      coord)))

(defn- update-topdown-refresh [coord step-data]
  (reduce (fn [c idx] (refresh-top-down-level c idx step-data))
          coord (range 1 (count (:levels coord)))))

(defn- reset-level [level]
  (assoc level
         :current (levels/empty-current)
         :cache {:efe nil}))

(defn- reset-episode [coord tick]
  (-> coord
      (update :levels (fn [levels] (mapv reset-level levels)))
      (assoc :active (levels/empty-active)
             :top-down (levels/empty-topdown)
             :goal-sdrs {})
      (assoc-in [:episode :just-reset?] true)
      (assoc-in [:episode :last-terminal-tick] tick)))

(defn- set-fresh-current [coord chain tick]
  (reduce (fn [c {:keys [level-index basin micro]}]
            (levels/set-current-basin
             c {:level-index level-index :basin basin
                :micro micro :tick tick}))
          coord chain))

(defn- select-fresh-levels [coord chain ctx]
  (reduce (fn [c {:keys [level-index]}]
            (select-for-level c {:level-index level-index :ctx ctx}))
          coord (reverse chain)))

(defn- fresh-chain [coord fresh]
  (let [l1-basin (levels/mapped-basin (get-in coord [:levels 1]) fresh)]
    (if (some? l1-basin)
      (levels/init-chain coord {:level-index 1 :basin l1-basin :micro fresh})
      [])))

(defn- start-fresh-episode [coord data]
  (let [tick (long (:tick data))
        fresh (fresh-state-id data)
        c0 (-> coord
               (assoc-in [:clock :tick] tick)
               (assoc-in [:episode :just-reset?] false)
               (update-level0 data))
        chain (fresh-chain c0 fresh)
        c1 (set-fresh-current c0 chain tick)
        c2 (if (and (>= (count (:levels c1)) 2) (seq chain))
             (assoc-in c1 [:levels 1]
                       (accum-step (get-in c1 [:levels 1]) data))
             c1)]
    (-> (select-fresh-levels c2 chain data)
        (bump-dormant-ticks tick)
        (update-topdown-refresh data))))

(defn prepare-episode
  "Initialize a freshly reset coordinator for the upcoming episode step
  before the runtime decision so step 0 receives a top-down prior. Clock
  advancement and transition accounting stay in the following `step`."
  [coord data]
  (hv/validate-header coord)
  (if-not (get-in coord [:episode :just-reset?])
    coord
    (let [tick (long (or (:tick data)
                         (inc (long (get-in coord [:clock :tick] 0)))))
          fresh (fresh-state-id data)
          data (assoc data :tick tick)
          c0 (-> coord
                 (assoc-in [:episode :just-reset?] false)
                 (set-level0-micro data))
          chain (fresh-chain c0 fresh)
          ;; an option begins when the step before the first of its own is over
          c1 (set-fresh-current c0 chain (dec tick))]
      (hv/validate-header (select-fresh-levels c1 chain data)))))

(defn- terminal-spec [{:keys [coord idx level cur data]}]
  (let [tick (long (:tick data))
        next-id (or (:next-state-id data) (:prev-state-id data))
        basin (:basin cur)
        accum (get-in level [:current :accum])
        damage (max 0.0 (double (or (:damage accum) 0.0)))]
    {:level-index idx
     :prev-micro (or (:micro cur) (:last-micro cur))
     :next-micro (or next-id (:micro cur))
     :prev-basin basin
     :next-basin (or (levels/mapped-basin level next-id) basin)
     :tick tick :ctx data :cfg (:config coord)
     :oid (:option cur) :tau (max 1 (- tick (long (:sojourn-start-tick cur 0))))
     :outcome (levels/encode-outcome level accum)
     :target (:target cur) :kind (:kind cur)
     :damage damage :terminal? true}))

(defn- terminal-event [cur spec res]
  (assoc (termination-event cur spec)
         :kind :option-terminated :cause :terminal-episode-end
         :failure? (boolean (:failure? res))
         :damage (:damage spec)
         :relabel? (boolean (:relabel? res))
         :relabel-option (:relabel-option res)))

(defn- close-terminal-level [coord {:keys [idx data next-id summary]}]
  (let [level (get-in coord [:levels idx])
        cur (:current level)
        lvl0 (if (some? summary) (accum-summary level summary) (accum-step level data))]
    (if-not (and (:basin cur) (:option cur))
      {:coord (assoc-in coord [:levels idx] lvl0)
       :next-basin (or (levels/mapped-basin lvl0 next-id) (:basin cur))
       :summary (get-in lvl0 [:current :accum])}
      (let [spec (terminal-spec {:coord coord :idx idx :level lvl0 :cur cur
                                 :data (assoc data :next-state-id next-id)})
            res (interrupts/apply-boundary-model lvl0 spec)]
        {:coord (-> coord
                    (assoc-in [:levels idx] (model-updated-level lvl0 spec res))
                    (cond-> (:relabel? res) (levels/bump-stat :relabels 1))
                    (levels/record-event (terminal-event (:current lvl0) spec res)
                                         data))
         :next-basin (:next-basin spec)
         :summary (get-in lvl0 [:current :accum])}))))

(defn- terminal-episode-step [coord data]
  (let [tick (long (:tick data))
        c1 (-> (assoc-in coord [:clock :tick] tick)
               (levels/note-beginnings data))
        next-id0 (or (:next-state-id data) (:prev-state-id data))
        c2 (loop [c c1 idx 1 next-id next-id0 summary nil]
             (if (>= (long idx) (count (:levels c1)))
               c
               (let [r (close-terminal-level
                        c {:idx idx :data data
                           :next-id next-id :summary summary})]
                 (recur (:coord r) (inc (long idx))
                        (:next-basin r) (:summary r)))))]
    (reset-episode c2 tick)))

(defn- step-pipeline [coord data]
  (let [tick (long (:tick data))
        learn? (:learn? data true)
        c0 (-> coord
               (assoc-in [:clock :tick] tick)
               (consolidation/record-residual data)
               (interrupts/update-shock data))
        c1 (cond-> c0
             learn? (update-partitioner (:prev-state-id data) (:next-state-id data)))
        part (get-in c1 [:consolidation :partitioner])
        c2 (if (:partition part) (sync-level-from-partition c1 part) c1)
        c3 (-> (update-level0 c2 data)
               (levels/note-beginnings data))
        c4 (if (>= (count (:levels c3)) 2) (process-level1 c3 data) c3)
        c5 (check-interrupts c4 data)
        c6 (cond-> c5 learn? (consolidation/maybe-consolidate data))]
    (-> c6
        (bump-dormant-ticks tick)
        (update-topdown-refresh data))))

(defn step
  "Advance coordinator one primitive runtime tick from step-data. Higher
  levels are touched only when a lower boundary crossing bubbles upward, an
  interrupt fires, or slow consolidation is due. With :learn? false in the
  step-data no level is divided anew, as the agent goes on in the basins that
  it is in."
  [coord step-data]
  (hv/validate-header coord)
  (let [tick (inc (long (get-in coord [:clock :tick] 0)))
        data (assoc step-data :tick tick)
        result (cond
                 (:terminal? data) (terminal-episode-step coord data)
                 (get-in coord [:episode :just-reset?])
                 (start-fresh-episode coord data)
                 :else (step-pipeline coord data))]
    (hv/validate-header result)
    result))
