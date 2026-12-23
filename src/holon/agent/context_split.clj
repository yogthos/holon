(ns holon.agent.context-split
  "Split a state by its sequence context only when the context matters.

  A state here is what is sensed. The same sensation can need different
  actions depending on what came before, which the temporal memory carries in
  its cells. For each state we count what followed each action in each context,
  and compare two models of those counts: one pooled over contexts, and one
  where contexts fall into groups with their own outcomes. The state is split
  when the grouped model is clearly the more probable one.

  A context that has not been seen before belongs to no group, so the caller
  gets the undivided state: we know what is sensed, not which case it is."
  (:refer-clojure :exclude [resolve]))

(def defaults
  {:concentration 0.5     ; Dirichlet prior on each kind of result
   :min-log-odds 3.0      ; about 20 to 1 in favour of splitting
   :match 0.8             ; share of a context's cells that must be present
   :partial 0.5           ; enough if nothing matches better and nothing contradicts
   :agreement 0.9         ; share of matching evidence that names one group
   :max-contexts 64})

(defn make-state
  ([] (make-state {}))
  ([opts] {:config (merge defaults opts) :states {}}))

(defn- log-evidence
  "Log probability of the counts of one action under a Dirichlet prior."
  ^double [counts ^double alpha ^long kinds]
  (let [rising (fn ^double [^double start ^long n]
                 (loop [i 0 acc 0.0]
                   (if (< i n) (recur (inc i) (+ acc (Math/log (+ start i)))) acc)))
        total (long (reduce + 0 (vals counts)))]
    (- (double (reduce + 0.0 (map #(rising alpha (long %)) (vals counts))))
       (rising (* alpha (double kinds)) total))))

(defn- add-counts [a b] (merge-with #(merge-with + %1 %2) a b))

(defn- score [counts alpha kinds]
  (reduce-kv (fn [acc action row]
               (+ (double acc) (log-evidence row alpha (long (kinds action)))))
             0.0 counts))

(defn- partition-contexts
  "Greedy grouping, most seen contexts first: each joins the group it fits
  best, or opens one. The prior on groupings is a Chinese restaurant process,
  so an extra group has to pay for itself."
  [contexts alpha kinds]
  (reduce
   (fn [groups {:keys [counts] :as context}]
     (let [alone (double (score counts alpha kinds))
           options (map-indexed
                    (fn [i g]
                      [(+ (- (double (score (add-counts (:counts g) counts) alpha kinds))
                             (double (score (:counts g) alpha kinds)))
                          (Math/log (double (count (:members g)))))
                       i])
                    groups)
           best (when (seq options) (apply max-key first options))]
       (if (and best (>= (double (first best)) alone))
         (-> groups
             (update-in [(second best) :counts] add-counts counts)
             (update-in [(second best) :members] conj (:key context)))
         (conj groups {:counts counts :members [(:key context)]}))))
   []
   (sort-by (fn [c] [(- (long (:n c))) (:key c)]) contexts)))

(defn- relabel
  "Keep a group's label while most of its contexts stay together."
  [entry groups]
  (loop [groups (sort-by (comp - count :members) groups) taken #{} next-label (:next-label entry 1) labels {}]
    (if-let [g (first groups)]
      (let [old (->> (:members g) (keep #(get-in entry [:labels %])) (remove taken)
                     frequencies (sort-by (fn [[l n]] [(- (long n)) l])) ffirst)
            label (or old next-label)]
        (recur (rest groups) (conj taken label)
               (if old next-label (inc (long next-label)))
               (into labels (map #(vector % label) (:members g)))))
      (assoc entry :labels labels :next-label next-label))))

(defn- grouping-log-prior
  "Log prior of these group sizes, relative to everything in one group, under
  a Chinese restaurant process. Many ways to group means each is unlikely."
  ^double [sizes]
  (let [log-factorial (fn [n] (reduce + 0.0 (map #(Math/log (double %)) (range 2 (inc (long n))))))]
    (- (double (reduce + 0.0 (map #(log-factorial (dec (long %))) sizes)))
       (double (log-factorial (dec (long (reduce + 0 sizes))))))))

(defn- regroup [entry {:keys [concentration min-log-odds]}]
  (let [contexts (map (fn [[k c]] (assoc c :key k)) (:contexts entry))
        pooled (reduce add-counts {} (map :counts contexts))
        kinds (into {} (map (fn [[a row]] [a (count row)]) pooled))
        alpha (double concentration)
        groups (partition-contexts contexts alpha kinds)
        odds (+ (grouping-log-prior (map (comp count :members) groups))
                (- (double (reduce + 0.0 (map #(score (:counts %) alpha kinds) groups)))
                   (double (score pooled alpha kinds))))
        entry (assoc entry :log-odds odds)]
    (if (and (> (count groups) 1) (>= odds (double min-log-odds)))
      (relabel entry groups)
      (dissoc entry :labels))))

(defn- shares
  "[share context-entry] for the known contexts: how much of each is present."
  [entry cells]
  (let [present (set cells)]
    (map (fn [[_ c :as context]]
           [(/ (double (count (filter present (:cells c))))
               (double (max 1 (count (:cells c)))))
            context])
         (:contexts entry))))

(defn- matching-contexts
  "Known contexts that these cells contain. An ambiguous memory activates the
  cells of several contexts at once, so several can match."
  [entry cells ^double match]
  (keep (fn [[share context]] (when (>= (double share) match) context))
        (shares entry cells)))

(defn- resembling-contexts
  "The contexts to go by: those that match, or else the one that is present in
  part, with all that are at least half as present. Cells of unrelated contexts
  hardly overlap, so a large part is no accident, but a mix of two is no answer."
  [entry cells match partial-match]
  (or (seq (matching-contexts entry cells (double match)))
      (let [found (shares entry cells)
            best (double (reduce max 0.0 (map first found)))]
        (when (>= best (double partial-match))
          (keep (fn [[share context]] (when (>= (* 2.0 (double share)) best) context))
                found)))))

(defn- find-context [entry cells match]
  (when-let [found (seq (matching-contexts entry cells match))]
    (key (first (sort-by (fn [[k c]] [(- (long (:n c))) k]) found)))))

(defn resolve
  "The state to use for `sensed` in this context: [:context sensed group] when
  the contexts these cells may stand for agree on a group, otherwise `sensed`."
  [st sensed cells]
  (let [entry (get-in st [:states sensed])
        {:keys [match agreement partial]} (merge defaults (:config st))
        votes (when (and (:labels entry) (seq cells))
                (reduce (fn [m [k c]]
                          (update m (get-in entry [:labels k]) (fnil + 0) (:n c)))
                        {} (resembling-contexts entry cells match partial)))
        total (reduce + 0 (vals votes))
        [label n] (when (pos? (long total)) (apply max-key val (sort votes)))]
    (if (and label (>= (/ (double n) (double total)) (double agreement)))
      [:context sensed label]
      sensed)))

(defn- renamed-results
  "Counts by what followed, with the states under their present names."
  [counts names]
  (update-vals counts
               (fn [row]
                 (reduce-kv (fn [m result n]
                              (update m (if (vector? result)
                                          (let [[outcome id] result] [outcome (names id id)])
                                          result)
                                      (fnil + 0) n))
                            {} row))))

(defn fold
  "Sensations that are taken for others from now on, as {name survivor}.
  `keep-cell?` tells which cells still count. Returns [state' renamed], with
  the states of their contexts added."
  [st names keep-cell?]
  (let [cfg (merge defaults (:config st))
        in-all (fn [states names]
                 (update-vals states
                              (fn [entry]
                                (update entry :contexts update-vals
                                        (fn [c] (update c :counts renamed-results names))))))
        old (in-all (:states st) names)
        merged (reduce
                (fn [out [target group]]
                  (let [contexts (for [[id entry] (sort-by (comp str key) group) [k c] (sort-by key (:contexts entry))
                                       :let [cells (into #{} (filter keep-cell?) (:cells c))]
                                       :when (seq cells)]
                                   [[id (get-in entry [:labels k])] (assoc c :cells cells)])
                        kept (vec (take (:max-contexts cfg) (sort-by (comp - :n second) contexts)))
                        entry (regroup {:contexts (into {} (map-indexed (fn [i [_ c]] [i c])) kept)
                                        :next-key (count kept)}
                                       cfg)
                        votes (reduce (fn [m [i [[id label] c]]]
                                        (if label
                                          (update-in m [[:context id label] (get-in entry [:labels i])]
                                                     (fnil + 0) (:n c))
                                          m))
                                      {} (map-indexed vector kept))]
                    (-> out
                        (assoc-in [:states target] entry)
                        (update :names into
                                (for [[id by-label] votes
                                      :let [label (key (apply max-key val by-label))
                                            new (if label [:context target label] target)]
                                      :when (not= id new)]
                                  [id new])))))
                {:states {} :names {}}
                (group-by (fn [[id _]] (names id id)) old))]
    [(assoc st :states (in-all (:states merged) (:names merged)))
     (merge names (:names merged))]))

(defn observe
  "Count that `action` in `sensed` and this context was followed by `result`."
  [st {:keys [sensed cells action result]}]
  (if (empty? cells)
    st
    (let [cfg (:config st)
          entry (get-in st [:states sensed] {:contexts {} :next-key 0})
          known (find-context entry cells (double (:match cfg)))
          k (or known (:next-key entry))
          entry (cond-> entry
                  (not known)
                  (-> (assoc-in [:contexts k] {:cells (set cells) :n 0 :counts {}})
                      (assoc :next-key (inc (long k)))))
          entry (-> entry
                    (update-in [:contexts k :n] inc)
                    (update-in [:contexts k :counts action result] (fnil inc 0)))
          entry (if (> (count (:contexts entry)) (long (:max-contexts cfg)))
                  (let [[old _] (apply min-key (fn [[i c]] (+ (* 1.0e6 (:n c)) i))
                                       (dissoc (:contexts entry) k))]
                    (update entry :contexts dissoc old))
                  entry)]
      (assoc-in st [:states sensed] (regroup entry cfg)))))
