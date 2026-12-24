(ns holon.columns.parts
  "Finds the frames inside a frame.

  A room of a house, or a group of functions that call each other: places
  that are well connected among themselves, with few ways to the rest. All
  that is given is which places are next to each other as far as moves go, and
  whether the step between them was found open or blocked. No sizes, no
  shapes, and nothing about what the places are.

  A division into parts says that steps between parts are open at another rate
  than steps within them. It is scored by how much better that explains what
  was found than one rate for all, with both rates unknown. After Tomov et
  al. (2020), doi:10.1371/journal.pcbi.1007594, who divide a graph into
  clusters that are linked by few bridges. There every pair of places in a
  cluster should be linked, which divides an open room as well. Here only
  steps that the moves allow are counted.

  With enough divisions to choose from, some fit well by chance. So the best
  one counts only if it is better than what is found when as many steps are
  blocked at random places. An open room with things standing in it stays
  whole.

  The frame is not cut up. Its places keep their positions in it, and have a
  part as well."
  (:require [holon.rng :as rng]))

(def defaults
  {:starts 6       ; searches, as each may end in a poor division
   :controls 19    ; random ones to beat, so that 1 in 20 is wrong by chance
   :seed 42})

(defn- log-factorials
  "Table of them, up to `n`."
  ^doubles [n]
  (let [table (double-array (inc (long n)))]
    (loop [i 2 acc 0.0]
      (when (<= i (long n))
        (let [acc (+ acc (Math/log (double i)))] (aset table i acc) (recur (inc i) acc))))
    table))

(defn- evidence
  "Log likelihood of `open` steps of `n` being open, the rate being unknown."
  ^double [^doubles table ^long open ^long n]
  (- (+ (aget table open) (aget table (- n open))) (aget table (inc n))))

(defn- total-of
  "All steps, counted, and what `score` needs to know of them."
  [steps]
  (let [open (count (filter val steps)) n (count steps) table (log-factorials (inc n))]
    {:open open :n n :table table :whole (evidence table open n)}))

(defn- score
  "Log odds of a division against none, if `open` steps of `n` are between its
  parts."
  ^double [total ^long open ^long n]
  (if (zero? n)
    0.0
    (let [^doubles table (:table total) all-open (long (:open total)) all (long (:n total))]
      (- (+ (evidence table open n) (evidence table (- all-open open) (- all n))) (double (:whole total))))))

(defn- neighbours
  "{place [[other open?] ...]}"
  [steps]
  (reduce (fn [m [[a b] open?]] (-> m (update a (fnil conj []) [b open?]) (update b (fnil conj []) [a open?]))) {} steps))

(defn- grow
  "Starts with every place as a part, and joins two parts at a time: those that
  leave the best division, and among about equally good ones the closest knit.
  Returns the best division on the way, as {:score :part-of :open :n}, or nil
  if none is better than no division."
  [places steps total r]
  (let [add (fn [m a b open?] (update-in m [a b] (fn [[n o]] [(inc (long (or n 0))) (+ (long (or o 0)) (if open? 1 0))])))]
    (loop [members (into {} (map (fn [p] [p [p]])) places)
           ;; {part {other [steps between them, how many are open]}}
           between (reduce (fn [m [[a b] open?]] (-> m (add a b open?) (add b a open?))) {} steps)
           open (long (:open total)) n (long (:n total)) best nil]
      (let [joins (persistent!
                   (reduce-kv (fn [acc a others]
                                (reduce-kv (fn [acc b mo]
                                             (let [m (long (nth mo 0)) o (long (nth mo 1))]
                                               (if (and (pos? o) (< (long a) (long b)))
                                                 (conj! acc [(score total (- open o) (- n m)) a b m o])
                                                 acc)))
                                           acc others))
                              (transient []) between))
            top (reduce (fn [t j] (let [x (double (nth j 0))] (if (< (double t) x) x t))) ##-Inf joins)]
        (if (empty? joins)
          best
          (let [near (filter #(< (- (double top) 1.0) (double (first %))) joins)
                knit (fn [[_ a b _ o]] (/ (double o) (Math/sqrt (double (* (count (members a)) (count (members b)))))))
                most (reduce max (map knit near))
                tied (vec (sort-by (fn [[_ a b]] [a b]) (filter #(= most (knit %)) near)))
                [now a b m o] (nth tied (rng/next-int! r (count tied)))
                members (-> members (update a into (members b)) (dissoc b))
                between (-> (reduce-kv (fn [bs c [m o]]
                                         (if (= c a)
                                           bs
                                           (let [[m' o'] (get-in bs [a c] [0 0]) both [(+ (long m) (long m')) (+ (long o) (long o'))]]
                                             (-> bs (update c dissoc b) (assoc-in [a c] both) (assoc-in [c a] both)))))
                                       between (get between b))
                            (update a dissoc b) (dissoc b))
                open (- open (long o)) n (- n (long m))]
            (recur members between open n
                   (if (and (< (+ 1.0e-9 (double (or (:score best) 0.0))) (double now)) (every? #(<= 2 (count %)) (vals members)))
                     {:score now :open open :n n
                      :part-of (into {} (for [[part ps] members p ps] [p part]))}
                     best))))))))

(defn- settle
  "Moves single places to the part next to them while that is better."
  [next-to total division]
  (loop [{:keys [part-of open n] now :score :as division} division places (sort (keys part-of)) moved? false
         sizes (frequencies (vals part-of))]
    (if-let [[p & more] (seq places)]
      (let [mine (part-of p)
            better (when (< 2 (long (sizes mine)))
                     (first (for [other (sort (distinct (for [[q open?] (next-to p) :when (and open? (not= mine (part-of q)))] (part-of q))))
                                  :let [change (fn [one] (reduce (fn [acc [q open?]]
                                                                   (let [w (long (one open?))]
                                                                     (condp = (part-of q) mine (+ (long acc) w) other (- (long acc) w) acc)))
                                                                 0 (next-to p)))
                                        open (+ (long open) (long (change #(if % 1 0)))) n (+ (long n) (long (change (constantly 1))))
                                        then (score total open n)]
                                  :when (< (+ 1.0e-9 (double now)) then)]
                              {:score then :open open :n n :part-of (assoc part-of p other)})))]
        (if better
          (recur better more true (-> sizes (update mine dec) (update (get-in better [:part-of p]) inc)))
          (recur division more moved? sizes)))
      (if moved? (recur division (sort (keys part-of)) false sizes) division))))

(defn- divide
  "The best division found in `starts` searches, or nil."
  [places steps starts r]
  (let [total (total-of steps) next-to (neighbours steps)]
    (reduce (fn [best _]
              (let [found (some->> (grow places steps total r) (settle next-to total))]
                (if (< (double (or (:score best) 0.0)) (double (or (:score found) 0.0))) found best)))
            nil (range starts))))

(defn- connected? [places steps]
  (let [next-to (neighbours (filter val steps)) start (first places)]
    (loop [seen #{start} front [start]]
      (if-let [p (peek front)]
        (let [new (remove seen (map first (next-to p)))] (recur (into seen new) (into (pop front) new)))
        (= (count seen) (count places))))))

(defn- at-random
  "The same places, with as many steps blocked, but anywhere. As before, every
  place can be got to. nil if it takes too long to find such a one."
  [places steps r]
  (let [ks (vec (sort (keys steps))) blocked (count (remove val steps))]
    (first (filter #(connected? places %)
                   (repeatedly 200 #(let [closed (set (map ks (rng/sample-indices r (count ks) blocked)))]
                                      (into {} (map (fn [k] [k (not (closed k))])) ks)))))))

(defn parts
  "The part each place belongs to, as {place part}, named by one of its places,
  or nil if this is one whole. `steps` is {[place other] open?}, with each
  pair of places that a move leads between once. Places have to be comparable."
  ([steps] (parts steps {}))
  ([steps opts]
   (let [{:keys [starts controls seed]} (merge defaults opts)
         names (vec (sort (distinct (mapcat key steps)))) r (rng/make-rng seed)
         ;; places are numbers from here on
         number (zipmap names (range)) places (vec (range (count names)))
         steps (into {} (map (fn [[[a b] open?]] [[(number a) (number b)] open?])) steps)]
     (when (and (< 3 (count places)) (some (comp not val) steps) (connected? places steps))
       (when-let [{:keys [part-of] :as found} (divide places steps starts r)]
         ;; stops at the first one that is as good
         (when (every? (fn [_]
                         (let [chance (at-random places steps r)]
                           (or (nil? chance) (< (double (or (:score (divide places chance 2 r)) 0.0)) (double (:score found))))))
                       (range controls))
           (let [name-of (into {} (map (fn [[part ps]] [part (names (reduce min (map key ps)))])) (group-by val part-of))]
             (into {} (map (fn [[p part]] [(names p) (name-of part)])) part-of))))))))
