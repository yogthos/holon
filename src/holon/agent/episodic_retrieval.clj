(ns holon.agent.episodic-retrieval
  "Bounded coarse-to-fine episodic retrieval into a deterministic, snapshot-safe
  working set. Store handles are call inputs only, never retained in state."
  (:require [holon.agent.spacetime :as st]
            [holon.spatial :as spatial]
            [holon.store :as store]))

(set! *unchecked-math* true)

(def max-scanned 256)
(def max-loaded 32)
(def surprise-cooldown 4)
(def replacement-hysteresis 0.15)

(defn- frame-signature [frame]
  (when frame
    (select-keys frame [:cell-id :cell-p1 :cell-p2 :layout-epoch :regime-epoch])))

(defn- places-asked
  "Where the agent may be by the :belief of a request, the likeliest places first and no more
  than there is room for. Nil without a belief."
  [{:keys [belief]}]
  (let [likely (update-vals (dissoc (group-by :place belief) nil)
                            #(reduce + 0.0 (map :weight %)))]
    (seq (take max-loaded (map key (sort-by (juxt (comp - val) (comp str key)) likely))))))

(defn- request-signature [request]
  (let [places (places-asked request)]
    (cond-> {:frame (frame-signature (:frame request))
             :goal-frames (mapv frame-signature (:goal-frames request []))
             :active-basin (:active-basin request)
             :active-option (:active-option request)
             :regime-epoch (:regime-epoch request)}
      places (assoc :places (set places)))))

(defn- frames-for-query [request]
  (vec (distinct (keep #(when % (merge (frame-signature %)
                                       (select-keys % [:level :sojourn-scale])))
                       (cons (:frame request) (:goal-frames request []))))))

(defn- level-frames
  "The frame at its own level, where its events are kept, and one level up,
  where they are rolled up to."
  [frame]
  (let [level (long (:level frame 2))]
    (cond-> [(assoc frame :level level)]
      (:cell-p1 frame)
      (conj (assoc frame :level (inc level) :cell-id (:cell-p1 frame)))
      (and (> level 1) (:cell-p1 frame))
      (conj (assoc frame :level (dec level) :cell-id (:cell-p1 frame))))))

(defn- base-descriptors [request]
  (let [tick (long (:tick request 0))
        ;; before this run the cells were other places
        began (long (:named-by request 0))
        common {:until-tick tick}]
    (vec
     (for [frame (frames-for-query request)
           level-frame (level-frames frame)
           :let [level (:level level-frame)
                 cell (:cell-id level-frame)
                 scale (max 1.0 (double (:sojourn-scale level-frame 1.0)))
                 since (max began (- tick (* 4 (long (Math/ceil scale)))))]
           :when cell
           descriptor [{:level level :cell-id cell :since-tick since :limit max-scanned}
                       {:level level :cell-id cell :since-tick began :min-salience 1.0
                        :limit max-loaded}]]
       (merge common descriptor)))))

(defn- widening-descriptors [request widening]
  (let [tick (long (:tick request 0))
        began (long (:named-by request 0))
        widening (long widening)
        common {:until-tick tick :limit 64}]
    (vec
     (for [frame (frames-for-query request)
           level-frame (level-frames frame)
           :let [level (:level level-frame)
                 scale (max 1.0 (double (:sojourn-scale level-frame 1.0)))
                 window (* 4 (long (Math/ceil scale)) (long (Math/pow 2 widening)))
                 since (max began (- tick window))]
           cell (cons (:cell-id level-frame)
                      (when (:cell-id level-frame)
                        (st/spatial-ring (:cell-id level-frame))))
           :when cell]
       (merge common {:level level :cell-id cell :since-tick since})))))

(defn- state-descriptors
  "What happened in the current state, or in each that it may be, wherever and
  whenever that was."
  [request]
  (let [common {:until-tick (long (:tick request 0)) :limit max-loaded}]
    (if-let [places (places-asked request)]
      ;; not so many of one that nothing can be asked for the others
      (let [limit (min max-loaded (quot max-scanned (count places)))]
        (for [place places]
          (assoc common :state-id place :limit limit)))
      (when (some? (:state-id request))
        (for [id (cons (:state-id request) (:folded-ids request))]
          (assoc common :state-id id))))))

(defn- look-descriptors
  "What looked like here before this run, and since it began."
  [request]
  (let [began (long (:named-by request 0))]
    (when (and (pos? began) (seq (:cue-bits request)))
      (for [ticks [{:until-tick (dec began)}
                   {:since-tick began :until-tick (long (:tick request 0))}]]
        (merge ticks {:cue-bits (:cue-bits request) :limit max-loaded})))))

(defn- fallback-descriptors [request]
  (let [common {:until-tick (long (:tick request 0)) :limit max-scanned}
        state-id (or (:state-id request) (:active-basin request))
        action (some #(when (not= :unknown %) %)
                     [(:action-or-option request) (:active-option request)])
        state-query (when (or (some? state-id) (some? action))
                      (cond-> common
                        (some? state-id) (assoc :state-id state-id)
                        (some? action) (assoc :action-or-option action)))
        ;; the state may have been recorded under other names
        folded (when state-query
                 (map #(assoc state-query :state-id %) (:folded-ids request)))
        cue-query (when (seq (:cue-bits request))
                    (assoc common :cue-bits (:cue-bits request)))]
    (vec (remove nil? (concat [state-query] folded [cue-query])))))

(defn- execute-queries [episodic-store descriptors initial]
  (reduce
   (fn [{:keys [scanned candidates queries] :as acc} descriptor]
     (let [remaining (- max-scanned (long scanned))]
       (if (<= remaining 0)
         (reduced acc)
         (let [query (assoc descriptor
                            :limit (min remaining
                                        (long (:limit descriptor remaining)))
                            :scan-limit remaining)
               result (store/query-episodes-with-stats episodic-store query)
               rows (:rows result)
               candidates (reduce (fn [m row] (assoc m (:ep-id row) row))
                                  candidates rows)]
           {:scanned (+ scanned (long (:scanned result 0)))
            :candidates candidates :queries (inc (long queries))}))))
   initial descriptors))

(defn- cell-at-resolution [cell resolution]
  (when cell
    (if (= resolution (spatial/cell-resolution cell))
      cell
      (spatial/cell-parent cell resolution))))

(defn- hop-distance [hops-from a b]
  (when (and a b)
    (let [ra (spatial/cell-resolution a)
          rb (spatial/cell-resolution b)
          resolution (min ra rb)]
      ((hops-from (cell-at-resolution b resolution))
       (cell-at-resolution a resolution)))))

(defn- spatial-distance
  "How many hops a row is from the nearest of the `frames`, as a function of
  the row. What is searched from the cell of a frame answers for all rows."
  [frames]
  (let [hops-from (memoize spatial/hops-from)]
    (fn [row]
      (if-let [distances (seq (keep #(hop-distance hops-from (:cell-id row) (:cell-id %)) frames))]
        (reduce min distances)
        0))))

(defn- cue-overlap [row cue-bits]
  (let [a (set (:cue-sdr row))
        b (set cue-bits)
        union (count (into a b))]
    (if (zero? union)
      0.0
      (/ (double (count (filter b a))) (double union)))))

(defn- retrieval-score [request distance row]
  (let [tick (long (:tick request 0))
        scale (max 1.0 (* 4.0 (double (get-in request [:frame :sojourn-scale] 1.0))))
        age (max 0 (- tick (long (:end-tick row 0))))
        salience (max 0.0 (double (:salience row 0.0)))
        recency (/ (double age) (* scale (+ 1.0 (Math/log1p salience))))
        regime-penalty (if (and (some? (:regime-epoch request))
                                (not= (:regime-epoch request) (:regime-epoch row)))
                         4.0 0.0)]
    (+ (* -1.5 (double (distance row)))
       (- recency)
       (* 2.0 (cue-overlap row (:cue-bits request [])))
       (- regime-penalty))))

(defn- score-candidates [request distance candidates]
  (mapv (fn [row]
          (assoc row :retrieval-score (retrieval-score request distance row)))
        (vals candidates)))

(defn- compare-entries [a b]
  (let [sa (double (:retrieval-score a 0.0))
        sb (double (:retrieval-score b 0.0))]
    (cond
      (> sa sb) -1
      (< sa sb) 1
      (> (long (:end-tick a 0)) (long (:end-tick b 0))) -1
      (< (long (:end-tick a 0)) (long (:end-tick b 0))) 1
      :else (compare (str (:ep-id a)) (str (:ep-id b))))))

(defn- apply-hysteresis [old-entries candidates]
  (let [old-by-id (into {} (map (juxt :ep-id identity) old-entries))]
    (mapv (fn [new]
            (if-let [old (get old-by-id (:ep-id new))]
              (if (< (double (:retrieval-score new 0.0))
                     (+ replacement-hysteresis
                        (double (:retrieval-score old 0.0))))
                old
                new)
              new))
          candidates)))

(defn- expired? [request pinned-ids row]
  (let [ttl (:ttl request)
        age (- (long (:tick request 0)) (long (:end-tick row 0)))]
    (boolean
     (and ttl (not (contains? pinned-ids (:ep-id row)))
          (> age (long ttl))))))

(defn- act-of
  "What was done in an episode, to tell if it is the same as in another one. One that is not
  known need not be the same as any other."
  [{:keys [action-or-option ep-id]}]
  (if (= :unknown action-or-option) [:unknown ep-id] action-or-option))

(defn- closest-evidence
  "Of what is known about the same act in the same state, only what fits the
  present best. A shock means that things may have changed: what was known
  before it holds until something is seen since. And what happened here counts
  more than what happened elsewhere under the same name. `distance` tells how
  far a row is from here."
  [request distance rows]
  (let [regime (:regime-epoch request)
        about (juxt :state-id act-of)
        far (fn [row] [(if (or (nil? regime) (= regime (:regime-epoch row))) 0 1)
                       (distance row)])
        rows (mapv (juxt about far identity) rows)
        best (reduce (fn [m [k d]] (if (and (m k) (<= (compare (m k) d) 0)) m (assoc m k d)))
                     {} rows)]
    (into [] (keep (fn [[k d row]] (when (= d (best k)) row))) rows)))

(defn- by-turns
  "The rows in their order, but first those of the places that were asked for. If there is
  not `room` for all, one of each is taken in turn. So none has more than another that has
  any left, however likely it is, or what is recalled would speak for the place that was
  asked for most."
  [request room rows]
  (if-let [places (places-asked request)]
    (let [of (group-by :state-id rows)
          turns (for [place places turn (map-indexed vector (of place))] turn)
          kept (into #{} (comp (take room) (map (comp :ep-id peek))) (sort-by first turns))]
      (concat (filter (comp kept :ep-id) rows) (remove (comp (set places) :state-id) rows)))
    rows))

(defn- run-of
  "The run in which `row` got its names, by the tick that it began at."
  [request row]
  (long (get-in row [:payload :named-by] (:named-by request 0))))

(defn- own? [request row]
  (= (long (:named-by request 0)) (run-of request row)))

(defn- told-of-here
  "What other runs tell of the present place, as if this one had found it. Their
  names, cells, moments and regimes mean nothing here, so the rows in `alike` are
  about this place if all that they kept of a look is seen now. But if any run, be it
  this one, had several names for that look, it does not tell which of those
  places this is. Of what a run found about an act only its latest regime holds,
  and what this run found about it itself, in its `own` rows, counts instead."
  [request own alike]
  (let [seen (set (:features request))
        run (partial run-of request)
        here (:state-id request)
        name-here (zipmap (:folded-ids request) (repeat here))
        alike (filter #(every? seen (:cue-sdr %)) alike)
        names (into #{[(long (:named-by request 0)) here]}
                    (for [{:keys [state-id] :as row} alike :when (some? state-id)]
                      [(run row) (if (own? request row) (name-here state-id state-id) state-id)]))
        done (set (for [{:keys [state-id] :as row} own
                        :when (= here (name-here state-id state-id))]
                    (act-of row)))
        others (remove #(or (own? request %) (done (act-of %))) alike)
        about (juxt run act-of)
        latest (reduce (fn [m row] (update m (about row) (fnil max 0) (:regime-epoch row)))
                       {} others)]
    (when (apply distinct? (map first names))
      (for [row others :when (= (:regime-epoch row) (latest (about row)))]
        (-> (merge row (frame-signature (:frame request))
                   {:state-id here :regime-epoch (:regime-epoch request)})
            (update :payload dissoc :moment :to-micro :next-state-id :to-basin :portal-exit))))))

(defn- trigger-type [state entries request]
  (let [tick (long (:tick request 0))
        signature (request-signature request)
        structural? (not= signature (:signature state))
        surprise? (and (> (double (:surprise request 0.0))
                          (double (:surprise-threshold request 0.5)))
                       (>= (- tick (long (or (:last-surprise-tick state) -1000000)))
                           surprise-cooldown))
        low-evidence? (and (< (long (:hot-evidence request 0)) 4)
                           (< (count entries) 4)
                           (>= (- tick (long (or (:last-query-tick state) -1000000)))
                               surprise-cooldown))]
    (cond
      (empty? state) :cold
      (:force? request) :forced
      structural? :structure
      surprise? :surprise
      low-evidence? :evidence
      :else nil)))

(defn- retrieve-candidates
  "What this run found itself about here and near here, and what others tell of
  here. `entries` were found before."
  [episodic-store request entries]
  (let [alike (execute-queries episodic-store (look-descriptors request)
                               {:scanned 0 :candidates {} :queries 0})
        ask (fn [result descriptors]
              (update (execute-queries episodic-store descriptors result)
                      :candidates #(into {} (filter (comp (partial own? request) val)) %)))
        base (ask (assoc alike :candidates {})
                  (concat (state-descriptors request) (base-descriptors request)))
        widening (fn [result n] (ask result (widening-descriptors request n)))
        [after-wide widenings]
        (loop [result base n 0]
          (if (or (>= (count (:candidates result)) max-loaded)
                  (>= n 2) (>= (long (:scanned result)) max-scanned))
            [result n]
            (recur (widening result (inc n)) (inc n))))
        fallback? (empty? (:candidates after-wide))
        final (cond-> after-wide fallback? (ask (fallback-descriptors request)))
        told (told-of-here request (concat entries (vals (:candidates final)))
                           (vals (:candidates alike)))]
    (-> final
        (update :candidates into (map (juxt :ep-id identity)) told)
        (assoc :widenings widenings :fallback? fallback?))))

(defn- finish-context [state request evicted trigger retrieval]
  (let [distance (spatial-distance (frames-for-query request))
        old-scored (score-candidates
                    request distance (into {} (map (juxt :ep-id identity) (:entries state))))
        state (assoc state :entries old-scored)
        candidates (score-candidates request distance (:candidates retrieval))
        candidates (apply-hysteresis (:entries state) candidates)
        pinned-ids (into (set (:pinned-ids state #{})) (:pinned-ids request #{}))
        old-by-id (into {} (map (juxt :ep-id identity) (:entries state)))
        candidate-by-id (into {} (map (juxt :ep-id identity) candidates))
        pinned (vec (sort-by (comp str :ep-id)
                             (keep #(or (candidate-by-id %) (old-by-id %)) pinned-ids)))
        pinned-set (set (map :ep-id pinned))
        remaining (vec (sort compare-entries
                             (remove #(contains? pinned-set (:ep-id %))
                                     (concat candidates
                                             (remove (fn [row]
                                                       (or (contains? candidate-by-id (:ep-id row))
                                                           (contains? pinned-set (:ep-id row))))
                                                     (:entries state))))))
        [kept others] (split-with (comp pinned-set :ep-id)
                                  (closest-evidence request distance (concat pinned remaining)))
        others (by-turns request (- max-loaded (count kept)) others)
        entries (vec (take max-loaded (concat kept others)))
        entries (vec (remove #(expired? request pinned-ids %) entries))
        tick (long (:tick request 0))
        queried? (pos? (long (:queries retrieval 0)))
        counters {:queries (long (:queries retrieval 0))
                  :scanned (long (:scanned retrieval 0))
                  :loaded (count (:candidates retrieval))
                  :widenings (long (:widenings retrieval 0))
                  :fallback? (boolean (:fallback? retrieval))
                  :evicted (count evicted)
                  :trigger trigger}
        state {:entries entries :pinned-ids pinned-ids
               :signature (request-signature request)
               :last-query-tick (if queried? tick (:last-query-tick state tick))
               :last-surprise-tick (if (and queried? (= :surprise trigger))
                                     tick (:last-surprise-tick state))
               :ttl (:ttl request (:ttl state))}]
    {:state state :entries entries :counters counters}))

(defn retrieve-context
  "Retrieve a bounded working set from `episodic-store` using pure `state`
  and the current request. Returns {:state state' :entries [...] :counters ...}.
  This run began at the tick :named-by. What others found is recalled where all
  that they kept of the look is among the :features seen now, and is told in the
  names of this run.
  If the request has a :belief, [{:place :weight ..} ..], where the agent may be
  (`frames/place-belief`), each place of it is asked for instead of one :state-id."
  [episodic-store state request]
  (let [state (or state {})
        request (or request {})
        pinned-ids (into (set (:pinned-ids state #{})) (:pinned-ids request #{}))
        retained (vec (remove #(expired? request pinned-ids %) (:entries state)))
        evicted (remove (set (map :ep-id retained)) (:entries state))
        trigger (trigger-type state retained request)
        ;; others are asked anew, as they only tell of here
        retained (cond->> retained trigger (filterv #(or (own? request %) (pinned-ids (:ep-id %)))))
        retrieval (if trigger
                    (retrieve-candidates episodic-store request retained)
                    {:scanned 0 :candidates {} :queries 0
                     :widenings 0 :fallback? false})
        state (assoc state :entries retained)]
    (finish-context state request evicted trigger retrieval)))
