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
  microcircuits through spike-timing-dependent plasticity).")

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

(defn learn
  "Learns the sensation as the look it is: [known look]."
  [known sensed]
  (let [id (recognize known sensed)
        [id known] (if (= :new id) [(:next known) (update known :next inc)] [id known])]
    [(note known id sensed) id]))

(defn reconsider
  "Goes through what was sensed again with all that is known by now: [known
  looks]. Early on nothing tells which inputs matter."
  [known sensations names]
  (loop [known known names (vec names) i 0 changed 0 passes 0]
    (cond
      (< i (count names))
      (let [s (nth sensations i) [known id] (learn (forget known (nth names i) s) s)]
        (recur known (assoc names i id) (inc i) (if (= id (nth names i)) changed (inc changed)) passes))
      (or (zero? changed) (= passes 9)) [known names]
      :else (recur known names 0 0 (inc passes)))))
