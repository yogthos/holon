(ns holon.columns.looks
  "Knows a noisy sensation again.

  A look is what is behind sensations that only resemble each other. For each
  look it is counted how often every input came with it, as the permanence of
  a synapse does. An input that always comes speaks for the look when it is
  there and against it when it is missing. One that comes and goes hardly
  counts, and neither does one that comes with everything. So nothing says how
  much noise there is, or how alike two sensations have to be.

  Looks compete for a sensation. One that nothing known explains better than
  chance is a new look, the more easily the more often something new came so
  far. Cells that compete like this, with synapses that learn
  how often an input came with them, learn the causes behind what they receive
  (Nessler et al. 2013, Bayesian computation emerges in generic cortical
  microcircuits through spike-timing-dependent plasticity)."
  (:require [holon.free-energy :as fe]))

(def nothing "Before anything was sensed. `:new` is how many of the sensations were a new look, each as far as it was." {:n 0 :inputs {} :looks {} :next 0 :new 0.0})

(defn- usual
  "How often an input is active, whatever is sensed."
  ^double [{:keys [n inputs]} input]
  (/ (+ 0.5 (double (get inputs input 0))) (+ 1.0 (double n))))

(defn- either
  "Log of a probability that is `a` with the chance `own`, and else `b`, both
  given as logs."
  ^double [^double own ^double a ^double b]
  (let [most (max a b)] (+ most (Math/log (+ (* own (Math/exp (- a most))) (* (- 1.0 own) (Math/exp (- b most))))))))

(defn- telling
  "What is to be expected of an input that comes at `rate`, for a look nothing
  is known of. Of what comes the part `own` belongs to the look and the rest is
  chance. What belongs to a look may come with it at any rate, so it `:may`
  belong the more easily the more common it is. All of it together comes to
  `rate` again. `:seen` and `:missed` are what knowing so little counts for."
  [own rate]
  (let [own (double own) rate (double rate) mean (max 0.5 rate) may (/ (* own rate) mean)]
    {:may may :chance (/ (* rate (- 1.0 own)) (- 1.0 may)) :seen (* 2.0 mean) :missed (* 2.0 (- 1.0 mean))}))

(defn- by-chance ^double [{:keys [chance]} ^double c ^double n]
  (+ (* c (Math/log (double chance))) (* (- n c) (Math/log (- 1.0 (double chance))))))

(defn- its-own ^double [{:keys [seen missed]} ^double c ^double n] (fe/log-evidence-of c n seen missed))

(defn- belongs
  "How likely an input that came with a look `c` of `n` times belongs to it."
  ^double [{:keys [may] :as input} ^double c ^double n]
  (let [may (double may) more (- (by-chance input c n) (its-own input c n))]
    (/ may (+ may (* (- 1.0 may) (Math/exp (min 700.0 more)))))))

(defn- coming
  "How likely an input is to come with a look it came with `c` of `n` times.
  Most inputs have nothing to do with a look: they come as often as ever, and
  what they do tells nothing about it. Which those are shows in the counts, as
  in the cortex only some inputs get a synapse."
  ^double [{:keys [chance seen missed] :as input} ^double c ^double n]
  (+ (double chance) (* (belongs input c n) (- (/ (+ c (double seen)) (+ n (double seen) (double missed))) (double chance)))))

(defn- came
  "Log probability that an input came with a look `c` of `n` times."
  ^double [{:keys [may] :as input} ^double c ^double n]
  (either may (its-own input c n) (by-chance input c n)))

(defn- weights
  "What each input says for a look, as a log ratio to chance: `:none` if none
  comes, and how much more it is for each that does. As with synapses this only
  changes if the look learns."
  [{:keys [own rates]} {:keys [n inputs]}]
  (let [n (double n)]
    (loop [none 0.0 on (transient {}) [[input rate] & more :as left] (seq rates)]
      (if left
        (let [rate (double rate) p (coming (telling own rate) (double (get inputs input 0)) n) missing (Math/log (/ (- 1.0 p) (- 1.0 rate)))]
          (recur (+ none missing) (assoc! on input (- (Math/log (/ p rate)) missing)) more))
        {:none none :on (persistent! on)}))))

(defn- explains
  "How much better a look explains the sensation than chance does."
  ^double [{:keys [none on]} sensed]
  (reduce (fn [sum input] (+ (double sum) (double (get on input 0.0)))) none sensed))

(defn- rates-of
  "What is to be expected of any look: how often each input comes anyway, and
  how much of what comes with a look belongs to it. So how noisy the senses are
  is learned as well, from how much of what came with the known looks did again."
  [{:keys [inputs looks] :as known}]
  (let [rates (into {} (map (fn [i] [i (usual known i)])) (keys inputs)) tells (update-vals rates #(telling 0.5 %))
        [belong all] (reduce (fn [sums {:keys [n inputs]}]
                               (if (< 1 (long n))
                                 (reduce-kv (fn [[b a] input c] [(+ (double b) (* (double c) (belongs (tells input) (double c) (double n)))) (+ (double a) (double c))]) sums inputs)
                                 sums))
                             [1.0 2.0] (vals looks))]
    {:own (/ (double belong) (double all)) :rates rates}))

(def ^:private news "How often something new may come, against one that came once. Before anything is known it may be as rare as it may be frequent." [1.0e-4 1.0e-3 0.01 0.1 1.0 10.0 100.0 1000.0 10000.0])

(defn- so-many-new
  "How likely it is that so many kinds came in `n` times, for each of the `news`,
  as logs."
  [kinds n] (map (fn [new] (- (* (double kinds) (Math/log (double new))) (fe/rising new n))) news))

(defn- newness
  "How much more easily something new comes than a look that was met once, as a
  log. That is learned from how many of `n` were new."
  ^double [kinds n]
  (let [odds (fe/belief (so-many-new kinds n)) n (double n) by (fn [part] (reduce + 0.0 (map (fn [p new] (/ (* (double p) (double (part new))) (+ n (double new)))) odds news)))]
    (Math/log (/ (double (by identity)) (double (by (constantly 1.0)))))))

(defn- costs [looks weighed sensed]
  (into {:new 0.0} (map (fn [[id {:keys [n]}]] [id (- (+ (Math/log (double n)) (explains (get weighed id) sensed)))])) looks))

(defn surprises
  "How surprising the sensation is if it is each of the known looks, or a
  `:new` one: {look -log p}, up to what all have in common. A look that was met
  often is met again more easily."
  [{:keys [looks n new] :as known} sensed]
  (let [sensed (set sensed) rates (update (rates-of known) :rates into (map (fn [i] [i (usual known i)])) sensed)]
    (update (costs looks (update-vals looks #(weights rates %)) sensed) :new - (newness (or new (count looks)) n))))

(defn- count-in [m sensed ^long d] (reduce (fn [m i] (let [c (+ d (long (get m i 0)))] (if (pos? c) (assoc m i c) (dissoc m i)))) m sensed))

(defn- note [known id sensed]
  (-> known (update :n inc) (update :inputs count-in sensed 1)
      (update-in [:looks id] (fn [look] {:n (inc (long (:n look 0))) :inputs (count-in (:inputs look {}) sensed 1)}))))

(defn- forget [known id sensed]
  (let [known (-> known (update :n dec) (update :inputs count-in sensed -1)
                  (update-in [:looks id] (fn [look] {:n (dec (long (:n look))) :inputs (count-in (:inputs look) sensed -1)})))]
    (if (zero? (long (get-in known [:looks id :n]))) (update known :looks dissoc id) known)))

(defn- as-new "How likely it is that a sensation was a look like none before." ^double [costs]
  (let [known (vals (dissoc costs :new))] (if (empty? known) 1.0 (/ 1.0 (+ 1.0 (Math/exp (+ (double (:new costs)) (double (fe/log-sum-exp (map - known))))))))))

(defn recognize
  "The look that explains the sensation best, `:new` if that it is one of them,
  whichever, is less likely than a new one."
  ([known sensed] (recognize (surprises known sensed)))
  ([costs] (if (< 0.5 (as-new costs)) :new (key (apply min-key val (sort-by (comp str key) (dissoc costs :new)))))))

(defn doubts
  "Which other looks it may be, if it was taken for `id`: {look how much more
  surprising that is}. Nil if none comes within `margin`."
  [costs id margin]
  (let [best (double (reduce min (vals costs)))]
    (not-empty (into {} (keep (fn [[look c]] (let [more (- (double c) best)]
                                               (when (and (not= look id) (not= look :new) (< more (double margin))) [look more]))))
                     costs))))

(defn learn
  "Learns the sensation as the look it is, or as `id` for who knows better:
  [known look]. Whether it was `new` may be in doubt, and counts only as far as
  it was. Otherwise the belief that all is new would prove itself."
  ([known sensed] (let [costs (surprises known sensed)] (learn known sensed (recognize costs) (as-new costs))))
  ([known sensed id] (learn known sensed id (if (= :new id) 1.0 0.0)))
  ([known sensed id new]
   (let [[id known] (if (= :new id) [(:next known) (update known :next inc)] [id known])]
     [(update (note known id sensed) :new (fnil + 0.0) new) id])))

(defn- soft-from
  "Soft emission candidates `{look weight}` (summing to 1) from `surprises` `costs`, chosen `id` and
  `rec` (`:new` or a known look), within `margin`. nil when unambiguous."
  [known costs id rec margin]
  (let [raw-doubts (doubts costs rec margin)
        near-doubts (if (= :new rec)
                      (not-empty (into {} (filter (fn [[k _]] (< 1 (long (get-in known [:looks k :n] 0))))) raw-doubts))
                      raw-doubts)]
    (when near-doubts
      (let [ll-of (fn [k]
                    (if (and (= :new rec) (= k id))
                      0.0
                      (- (- (double (get costs k)))
                         (Math/log (double (get-in known [:looks k :n] 1))))))
            cands (conj (vec (keys near-doubts)) id)
            lls (mapv ll-of cands)
            best-ll (double (reduce max lls))
            kept (filterv (fn [[k ll]]
                            (and (< (- best-ll (double ll)) (if (= :new rec) (min 5.0 (double margin)) (double margin)))
                                 (or (= k id) (= :new rec) (pos? (double ll)))))
                          (map vector cands lls))]
        (when (next kept)
          (zipmap (map first kept) (fe/belief (mapv second kept))))))))

(defn learn-soft
  "As `learn`, and also returns soft emission candidates `{look weight}` when another look comes
  within `margin` in `surprises`, nil when unambiguous: [known id soft]."
  [known sensed margin]
  (let [costs (surprises known sensed)
        rec (recognize costs)
        new-p (as-new costs)
        [known' id] (learn known sensed rec new-p)]
    [known' id (soft-from known costs id rec margin)]))

(defn candidates
  "Soft emission candidates `{look weight}` for `sensed` against `known` when `id` is the chosen
  look and another look comes within `margin`, nil when unambiguous."
  [known sensed id margin]
  (let [costs (surprises known sensed)
        known? (contains? (:looks known) id)]
    (soft-from known costs id (if known? id :new) margin)))

(defn- at-place
  "The look that explains best what was sensed at a place that has shown the
  looks `shown`, {look count}. `places` says at how many places each look is.
  A place mostly shows what it has shown, and else what other places do."
  [looks weighed sensed shown places]
  (let [some (double (reduce + (vals places))) new (Math/exp (newness (count looks) some)) all (+ some new)
        ways (map (fn [[look c]]
                     (let [often (double (:n (get looks look) 1)) at (double (if (= :new look) new (get places look 0)))]
                       [look (- (+ (double c) (Math/log often)) (Math/log (+ (/ at all) (double (get shown look 0)))))]))
                   (costs looks weighed sensed))]
    (first (apply min-key second (sort-by (comp str first) ways)))))

(defn- log-factorial ^double [^long n] (reduce + 0.0 (map #(Math/log (double %)) (range 2 (inc n)))))

(defn- evidence
  "Log probability of all that was sensed as one look, and of meeting it `at`
  these places, {place count}, of `all` places looks were met at. A look is
  taken by one place after the other, the more easily the more have it. And a
  place that has shown it shows it again. So it is unlikely that one place
  shows one thing or another by chance. Any look is `new` once. (This is a
  hierarchical Dirichlet process: Teh et al. 2006, doi 10.1198/016214506000000302.)"
  ^double [{:keys [own rates]} [all new] {:keys [n inputs]} at]
  (reduce-kv (fn [sum input rate]
               (+ (double sum) (came (telling own rate) (double (get inputs input 0)) (double n))))
             (+ (double new) (- (log-factorial (dec (count at))) (* (count at) (Math/log (double all))))
                (double (reduce + 0.0 (map #(log-factorial (dec (long %))) (vals at)))))
             rates))

(defn- met-at "At how many places all looks were met together, and the `newness` by that." [at] (let [all (reduce + (map count (vals at)))] [all (newness (count at) all)]))

(defn- places-of
  "{look {place count}}"
  [names places] (reduce (fn [m [id place]] (update-in m [id place] (fnil inc 0))) {} (map vector names places)))

(defn- join
  "Takes looks for the same that are better explained as one, the clearest case
  first: [known {old name, new name}]. One sensation after the other never gets
  there, as each is best explained by the half it is in."
  [known names places]
  (let [rates (rates-of known) at (places-of names places) all (met-at at)
        worth (fn [{:keys [at] :as look}] (evidence rates all look at))
        both (fn [a b] {:n (+ (long (:n a)) (long (:n b))) :inputs (merge-with + (:inputs a) (:inputs b)) :at (merge-with + (:at a) (:at b))})
        gains (fn [looks alone id others]
                (for [o others :when (not= o id)]
                  [(- (double (worth (both (looks id) (looks o)))) (double (alone id)) (double (alone o))) (min id o) (max id o)]))
        looks (into {} (map (fn [[id look]] [id (assoc look :at (get at id {}))])) (:looks known))]
    (loop [looks looks alone (update-vals looks worth) same {}
           pairs (let [ids (sort (keys looks))] (vec (mapcat (fn [i id] (gains looks alone id (drop (inc (long i)) ids))) (range) ids)))]
      (let [[gain a b] (when (seq pairs) (apply max-key first pairs))]
        (if (or (nil? gain) (<= (double gain) 0.0))
          [(assoc known :looks (update-vals looks #(dissoc % :at))) same]
          (let [one (both (looks a) (looks b)) looks (-> looks (dissoc b) (assoc a one)) alone (-> alone (dissoc b) (assoc a (worth one)))]
            (recur looks alone (assoc (update-vals same #(if (= b %) a %)) b a)
                   (into (filterv (fn [[_ x y]] (not (some #{a b} [x y]))) pairs) (gains looks alone a (sort (keys looks)))))))))))

(defn- halves
  "Ways in which the sensations of one look would make two, each the numbers of
  the sensations of both. What makes a look is that inputs come together. So
  each way begins with those that have one input and those that do not, for the
  inputs that tell most about the others. Then each goes where it fits best."
  [rates look sensations numbers]
  (let [n (count numbers) sensed (into {} (map (fn [i] [i (set (nth sensations i))])) numbers)
        look-of (fn [is] {:n (count is) :inputs (reduce #(count-in %1 (sensed %2) 1) {} is)})
        chance (fn [c n input] (came (telling (:own rates) (get-in rates [:rates input])) (double c) (double n)))
        met (filter (fn [[_ c]] (< 1 (long c) n)) (:inputs look))
        tells (fn [[input _]]
                (let [with (filterv #(contains? (sensed %) input) numbers) {m :n together :inputs} (look-of with)]
                  [(reduce (fn [sum [other c]]
                             (if (= other input) sum
                                 (let [t (long (get together other 0))]
                                   (- (+ (double sum) (double (chance t m other)) (double (chance (- (long c) t) (- n (long m)) other))) (double (chance c n other))))))
                           0.0 met)
                   input]))
        settle (fn [input]
                 (loop [parts (group-by #(contains? (sensed %) input) numbers) passes 0]
                   (let [one (parts false) other (parts true)]
                     (when (and (seq one) (seq other))
                       (let [x (weights rates (look-of one)) y (weights rates (look-of other))
                             parts' (group-by #(< (explains x (sensed %)) (explains y (sensed %))) numbers)]
                         (if (or (= passes 5) (= parts parts')) [one other] (recur parts' (inc passes))))))))]
    (distinct (keep (comp settle second) (take 3 (sort-by (fn [[gain input]] [(- (double gain)) input]) (map tells met)))))))

(defn- split
  "Takes a look for two where that explains better what was sensed. If it was
  met at several places, one of them may be where the other one is."
  [known sensations names places]
  (let [rates (rates-of known) all (met-at (places-of names places))
        look-of (fn [is] {:n (count is) :inputs (reduce #(count-in %1 (nth sensations %2) 1) {} is)})
        worth (fn [is] (evidence rates all (look-of is) (frequencies (map places is))))]
    (loop [known known names names [[id numbers] & more :as left] (sort-by key (group-by names (range (count names))))]
      (if (empty? left)
        [known names]
        (let [look (get-in known [:looks id])
              ;; what is not remembered any more cannot be told apart
              here (when (= (:n look) (count numbers)) (vals (group-by places numbers)))
              ways (concat (when here (halves rates look sensations numbers))
                           ;; a place that it was met at once tells no more than the sensation
                           (when (next here) (for [is here :when (next is) :let [is? (set is)]] [(vec (remove is? numbers)) is])))
              [gain [one other]] (when (seq ways)
                                   (let [whole (double (worth numbers))]
                                     (apply max-key first (map (fn [parts] [(- (double (reduce + (map worth parts))) whole) parts]) ways))))]
          (if (and one (pos? (double gain)))
            (let [new (:next known)]
              (recur (-> known (update :next inc) (assoc-in [:looks id] (look-of one)) (assoc-in [:looks new] (look-of other)))
                     (reduce #(assoc %1 %2 new) names other) (concat [[id one] [new other]] more)))
            (recur known names more)))))))

(def ^:private owns "How much of what comes with a look may belong to it. The rest is noise." [0.02 0.2 0.4 0.6 0.8 0.98])

(defn- all-evidence
  "Log probability of all that was sensed with these looks, however noisy the
  senses are and however often something new comes."
  ^double [{:keys [looks] :as known} names places]
  (let [{:keys [rates]} (rates-of known) at (places-of names places) mean (fn [logs] (- (double (fe/log-sum-exp logs)) (Math/log (count logs)))) n (reduce + (map count (vals at)))]
    (+ (double (mean (map (fn [own] (reduce + 0.0 (map (fn [[id look]] (evidence {:own own :rates rates} [1 0.0] look (at id))) looks))) owns))) (double (mean (so-many-new (count looks) n))))))

(defn- settled
  "Each sensation as the look it is, and looks split and joined, as long as that
  explains more: [known names]."
  [known sensations names places]
  (let [weigh (fn [known rates] (update-vals (:looks known) #(weights rates %)))]
    ;; the clearer the looks, the better they tell how noisy the senses are
    (loop [known known rates (rates-of known) weighed (weigh known rates) names (vec names) at (places-of names places) i 0 changed 0 passes 0]
      (cond
        (< i (count names))
        (let [s (nth sensations i) old (nth names i) place (nth places i)
              without (forget known old s) weighed' (if-let [look (get-in without [:looks old])] (assoc weighed old (weights rates look)) (dissoc weighed old))
              at' (update at old count-in [place] -1)
              shown (into {} (keep (fn [[look at]] (when-let [n (get at place)] [look n]))) at')
              id (at-place (:looks without) weighed' s shown (update-vals at' count))]
          (if (or (= id old) (and (= id :new) (not (contains? (:looks without) old))))
            (recur known rates weighed names at (inc i) changed passes)
            (let [[known id] (learn without s id)]
              (recur known rates (assoc weighed' id (weights rates (get-in known [:looks id]))) (assoc names i id) (update at' id count-in [place] 1) (inc i) (inc changed) passes))))
        (= passes 9) [known names]
        :else
        (let [[known' names'] (split known sensations names places) [known' same] (join known' names' places) names' (mapv #(get same % %) names') rates (rates-of known')]
          (if (and (zero? changed) (= names names')) [known names] (recur known' rates (weigh known' rates) names' (places-of names' places) 0 0 (inc passes))))))))

(defn reconsider
  "Goes through what was sensed again with all that is known by now: [known
  looks]. Early on nothing tells which inputs matter, so what was taken for one
  look may be two, or the other way round. Neither shows as long as one
  sensation after the other goes to the look that explains it best. So looks
  are also split and joined where that explains all of it better. Who takes all
  for noise finds nothing that speaks against it, so it is asked as well what
  comes of it if nothing is known to begin with.

  `places` says where each was sensed, as far as that is known. A sensation
  alone may not tell which of two looks it is, but what else was sensed there
  does. In the cortex a feature is likewise learned at a location, which
  predicts it."
  ([known sensations names] (reconsider known sensations names (vec (range (count names)))))
  ([known sensations names places]
   (let [anew (when (= (:n known) (count names))
                (reduce (fn [[known names] s] (let [[known id] (learn known s)] [known (conj names id)])) [(assoc nothing :next (:next known)) []] sensations))
         cur (settled known sensations names places)
         alt (when anew (settled (first anew) sensations (second anew) places))
         [known names] (if (and alt (> (all-evidence (first alt) (second alt) places)
                                       (+ (all-evidence (first cur) (second cur) places) 1.0e-9)))
                         alt
                         cur)]
     [(assoc known :new (double (count (:looks known)))) names])))

(defn pattern
  "What is usually sensed with a look, as sorted inputs."
  [known id]
  (when-let [{:keys [n inputs]} (get-in known [:looks id])]
    (vec (sort (keep (fn [[i c]] (when (< (long n) (* 2 (long c))) i)) inputs)))))
