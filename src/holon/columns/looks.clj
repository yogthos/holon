(ns holon.columns.looks
  "Knows a noisy sensation again.

  A look is what is behind sensations that only resemble each other. For each
  look it is counted how often every input came with it, as the permanence of
  a synapse does. An input that always comes speaks for the look when it is
  there and against it when it is missing. One that comes and goes hardly
  counts, and neither does one that comes with everything. So nothing says how
  much noise there is, or how alike two sensations have to be.

  Looks compete for a sensation. One that nothing known explains better than
  chance is a new look. Cells that compete like this, with synapses that learn
  how often an input came with them, learn the causes behind what they receive
  (Nessler et al. 2013, Bayesian computation emerges in generic cortical
  microcircuits through spike-timing-dependent plasticity)."
  (:require [holon.free-energy :as fe]))

(def nothing "Before anything was sensed." {:n 0 :inputs {} :looks {} :next 0})

(defn- usual
  "How often an input is active, whatever is sensed."
  ^double [{:keys [n inputs]} input]
  (/ (+ 0.5 (double (get inputs input 0))) (+ 1.0 (double n))))

(defn- explains
  "How much better a look explains the sensation than chance does, as a log
  ratio. Before it was seen often a look is taken to be like everything else,
  which counts as much as having seen it once."
  ^double [known rates {:keys [n inputs]} sensed]
  (let [n (double n)]
    (reduce-kv (fn [sum input rate]
                 (let [rate (double rate) c (double (get inputs input 0))]
                   (+ (double sum)
                      (if (contains? sensed input)
                        (Math/log (/ (+ c rate) (* (inc n) rate)))
                        (Math/log (/ (+ (- n c) (- 1.0 rate)) (* (inc n) (- 1.0 rate))))))))
               0.0 rates)))

(defn surprises
  "How surprising the sensation is if it is each of the known looks, or a
  `:new` one: {look -log p}, up to what all have in common. A look that was met
  often is met again more easily."
  [{:keys [inputs looks] :as known} sensed]
  (let [sensed (set sensed)
        rates (into {} (map (fn [i] [i (usual known i)])) (into sensed (keys inputs)))]
    (into {:new 0.0}
          (map (fn [[id look]] [id (- (+ (Math/log (double (:n look))) (double (explains known rates look sensed))))]))
          looks)))

(defn- count-in [m sensed ^long d] (reduce (fn [m i] (let [c (+ d (long (get m i 0)))] (if (pos? c) (assoc m i c) (dissoc m i)))) m sensed))

(defn- note [known id sensed]
  (-> known (update :n inc) (update :inputs count-in sensed 1)
      (update-in [:looks id] (fn [look] {:n (inc (long (:n look 0))) :inputs (count-in (:inputs look {}) sensed 1)}))))

(defn- forget [known id sensed]
  (let [known (-> known (update :n dec) (update :inputs count-in sensed -1)
                  (update-in [:looks id] (fn [look] {:n (dec (long (:n look))) :inputs (count-in (:inputs look) sensed -1)})))]
    (if (zero? (long (get-in known [:looks id :n]))) (update known :looks dissoc id) known)))

(defn recognize
  "The look that explains the sensation best, `:new` if none does."
  [known sensed]
  (key (apply min-key val (sort-by (comp str key) (surprises known sensed)))))

(defn doubts
  "Which other looks it may be, if it was taken for `id`: {look how much more
  surprising that is}. Nil if none comes within `margin`."
  [known sensed id margin]
  (let [costs (surprises known sensed) best (double (reduce min (vals costs)))]
    (not-empty (into {} (keep (fn [[look c]] (let [more (- (double c) best)]
                                               (when (and (not= look id) (not= look :new) (< more (double margin))) [look more]))))
                     costs))))

(defn learn
  "Learns the sensation as the look it is: [known look]."
  [known sensed]
  (let [id (recognize known sensed)
        [id known] (if (= :new id) [(:next known) (update known :next inc)] [id known])]
    [(note known id sensed) id]))

(defn- evidence
  "Log probability of all that was sensed as one look."
  ^double [rates {:keys [n inputs]}]
  (reduce-kv (fn [sum input rate]
               (let [c (long (get inputs input 0))]
                 (+ (double sum) (fe/log-evidence [c (- (long n) c)] [rate (- 1.0 (double rate))]))))
             ;; the more often a look was met, the more easily it is met again
             (reduce + 0.0 (map #(Math/log (double %)) (range 1 n))) rates))

(defn- join
  "Takes looks for the same that are better explained as one, the clearest case
  first: [known {old name, new name}]. One sensation after the other never gets
  there, as each is best explained by the half it is in."
  [{:keys [inputs] :as known}]
  (let [rates (into {} (map (fn [i] [i (usual known i)])) (keys inputs))
        both (fn [a b] {:n (+ (long (:n a)) (long (:n b))) :inputs (merge-with + (:inputs a) (:inputs b))})
        gains (fn [looks alone id others]
                (for [o others :when (not= o id)]
                  [(- (evidence rates (both (looks id) (looks o))) (double (alone id)) (double (alone o))) (min id o) (max id o)]))]
    (loop [looks (:looks known) alone (update-vals looks #(evidence rates %)) names {}
           pairs (let [ids (sort (keys looks))] (vec (mapcat (fn [i id] (gains looks alone id (drop (inc (long i)) ids))) (range) ids)))]
      (let [[gain a b] (when (seq pairs) (apply max-key first pairs))]
        (if (or (nil? gain) (<= (double gain) 0.0))
          [(assoc known :looks looks) names]
          (let [one (both (looks a) (looks b)) looks (-> looks (dissoc b) (assoc a one)) alone (-> alone (dissoc b) (assoc a (evidence rates one)))]
            (recur looks alone (assoc (update-vals names #(if (= b %) a %)) b a)
                   (into (filterv (fn [[_ x y]] (not (some #{a b} [x y]))) pairs) (gains looks alone a (sort (keys looks)))))))))))

(defn reconsider
  "Goes through what was sensed again with all that is known by now: [known
  looks]. Early on nothing tells which inputs matter."
  [known sensations names]
  (loop [known known names (vec names) i 0 changed 0 passes 0]
    (cond
      (< i (count names))
      (let [s (nth sensations i) [known id] (learn (forget known (nth names i) s) s)]
        (recur known (assoc names i id) (inc i) (if (= id (nth names i)) changed (inc changed)) passes))
      (or (zero? changed) (= passes 9)) (let [[known same] (join known)] [known (mapv #(get same % %) names)])
      :else (recur known names 0 0 (inc passes)))))

(defn pattern
  "What is usually sensed with a look, as sorted inputs."
  [known id]
  (when-let [{:keys [n inputs]} (get-in known [:looks id])]
    (vec (sort (keep (fn [[i c]] (when (< (long n) (* 2 (long c))) i)) inputs)))))
