(ns holon.columns.displacement
  "Learns how far each action moves the agent in its reference frame, from
  nothing but what it did and what it sensed.

  When a path leads back to where it began, its moves add up to zero. Which
  paths lead back is not known either, since two places can look the same. But
  moves that really lead back do so from everywhere, while a resemblance is
  local. So for each net number of moves of each kind, we ask whether it
  brought back the same sensation from the different places it was tried at.
  Every net move that does is a linear constraint on the displacements.

  At first each action is a dimension of its own. Constraints are added one by
  one, as long as everything the resulting frame says leads back fits what
  happened better than before, by more than it costs to name one more
  constraint. What they leave open is the frame: its number of dimensions and,
  up to a choice of axes, what each action does in it. Nothing here is
  specific to space, or to two dimensions.

  A frame is used once twice the experience did not change its number of
  dimensions. Until then no map should be built with it.

  Some actions change the orientation instead: a state that decides what the
  other actions do. Repeated often enough they lead back by themselves, from
  everywhere, which a move never does, so orientations form a ring. For a body
  that is the way it faces. For someone reading code it may be whether
  following a call goes to the callers or the callees. Neither is known here.
  In each orientation (`heading`) an action counts as a move of its own, and
  how these relate is learned from the paths that lead back, like everything
  else. That a column needs its orientation to predict where a movement leads
  is from Hawkins, Ahmad and Cui (2017), doi:10.3389/fncir.2017.00081.

  Limits. A heading is one of a whole number of equal steps round the ring. An
  action either turns or moves. Going all the way round has to happen a few
  times first, which is rare for many headings and random actions. Headings that no path of whole steps connects,
  such as 45 degrees on a square grid, each get dimensions of their own."
  (:require [holon.agent.graph :as graph]))

(set! *unchecked-math* true)

(def defaults
  {:max-return 24          ; longest path considered as a return
   :history 4096           ; steps kept
   :first-fit 64           ; steps before the first attempt, doubled after each
   :moves 0.05             ; an action moves if it changes the senses this often
   :return-rate 0.9        ; how often a real return looks the same
   :max-turn 24            ; most steps round a ring
   :candidates 32})        ; constraints weighed against each other per round

(defn make-learner
  ([] (make-learner {}))
  ([opts]
   (let [config (merge defaults opts)]
     {:config config :sensed [] :actions [] :next-fit (:first-fit config)
      :steps 0 :revision 0})))

;; ---------------------------------------------------------------- returns

(defn- moving-actions
  "Actions that change what is sensed, at least now and then."
  [sensed actions share]
  (let [seen (reduce (fn [m i]
                       (let [i (long i)]
                         (update m (nth actions i)
                                 (fn [[n c]]
                                   [(inc (long (or n 0)))
                                    (+ (long (or c 0))
                                       (if (= (nth sensed i) (nth sensed (inc i))) 0 1))]))))
                     {} (remove #(= ::gap (nth actions %)) (range (count actions))))]
    (vec (sort-by str (keep (fn [[a [n c]]]
                              (when (> (/ (double c) (double n)) (double share)) a))
                            seen)))))

(defn- net-moves
  "For each net number of moves: per starting sensation, how often it was
  tried and how often it led back. A moving action that changed nothing was
  probably blocked, so no path goes across it.

  With `turns`, {action steps round a ring of `headings`}, every other action
  is counted apart for each heading it was made in, relative to the heading at
  the start of the path. Only paths that end in that heading count: what is
  sensed depends on it."
  ([sensed actions moving max-return] (net-moves sensed actions moving max-return {} 1))
  ([sensed actions moving max-return turns headings]
   (let [movers (vec (remove turns moving))
         headings (long headings)
         index (zipmap movers (range)) moving (set moving) n (count actions)
         none (vec (repeat (* headings (count movers)) 0))]
     (loop [i 0 table (transient {})]
       (if (>= i n)
         (persistent! table)
         (let [start (nth sensed i)]
           (recur
            (inc i)
            (loop [j (inc i) net none heading 0 table table]
              (if (or (> j n) (> (- j i) (long max-return)))
                table
                (let [action (nth actions (dec j))
                      here (nth sensed j)]
                  (if (or (= ::gap action)
                          (and (moving action) (= here (nth sensed (dec j)))))
                    table
                    (let [k (index action)
                          net (if k (update net (+ (* headings (long k)) heading) inc) net)
                          heading (long (mod (+ heading (long (get turns action 0))) headings))]
                      (recur (inc j) net heading
                             (if (or (= j (inc i)) (= net none) (not (zero? heading)))
                               table
                               (let [places (get table net {})
                                     [tried back] (get places start [0 0])]
                                 (assoc! table net
                                         (assoc places start
                                                [(inc (long tried))
                                                 (if (= start here) (inc (long back)) back)])))))))))))))))))

(defn- merge-places [a b]
  (merge-with (fn [[t k] [t' k']] [(+ (long t) (long t')) (+ (long k) (long k'))]) a b))

(defn- return-evidence
  "Log odds that these moves lead back rather than resemble it by chance,
  judged by the share of places from which they did. Repeated visits to one
  place are not further evidence."
  ^double [places ^double base {:keys [return-rate]}]
  (let [rate (double return-rate)
        n (double (count places))
        k (double (reduce-kv (fn [acc _ [tried back]]
                               (+ (double acc) (/ (double back) (double tried))))
                             0.0 places))]
    (+ (* k (Math/log (/ rate base)))
       (* (- n k) (Math/log (/ (- 1.0 rate) (- 1.0 base)))))))

;; ---------------------------------------------------------------- algebra

(defn- mat-mul [a b]
  (let [cols (apply mapv vector b)]
    (mapv (fn [row] (mapv (fn [col] (reduce + 0.0 (map * row col))) cols)) a)))

(defn- transpose [m] (apply mapv vector m))

(defn- scatter
  "Sum of w * v v^T over [v w]."
  [d weighted]
  (reduce (fn [m [v w]]
            (mapv (fn [row x]
                    (if (zero? (long x)) row
                        (mapv (fn [e y] (+ (double e) (* (double w) (double x) (double y)))) row v)))
                  m v))
          (vec (repeat d (vec (repeat d 0.0)))) weighted))

(defn- normalized [m]
  (let [trace (reduce + 0.0 (map-indexed (fn [i row] (nth row i)) m))]
    (if (pos? (double trace)) (mapv (fn [row] (mapv #(/ (double %) (double trace)) row)) m) m)))

(defn- whitening
  "Basis in which the moves of all paths are spread evenly, and its inverse."
  [m]
  (let [{:keys [values vectors]} (graph/symmetric-eigen (normalized m))
        sizes (mapv #(Math/sqrt (max 1.0e-9 (double %))) values)]
    [(transpose (mapv (fn [size v] (mapv #(/ (double %) (double size)) v)) sizes vectors))
     (mapv (fn [size v] (mapv #(* (double %) (double size)) v)) sizes vectors)]))

(defn- norm2 [v] (reduce + 0.0 (map * v v)))

(defn- constraint-gain
  "Evidence added by the paths that start to lead back when the `m` directions
  in `us`, at right angles and of length one, are taken out of the frame.
  `ends` holds where each path ends, one row of `d` numbers per path, and
  `odds` the evidence that it leads back."
  ^double [^doubles ends ^doubles odds ^long d ^doubles us ^long m]
  (let [n (alength odds)]
    (loop [i 0 gain 0.0]
      (if (< i n)
        (let [base (* i d)
              size (loop [j 0 acc 0.0]
                     (if (< j d) (let [x (aget ends (+ base j))] (recur (inc j) (+ acc (* x x)))) acc))]
          (recur (inc i)
                 (if (< size 1.0e-9)
                   gain
                   (let [along (loop [r 0 total 0.0]
                                 (if (< r m)
                                   (let [a (loop [j 0 acc 0.0]
                                             (if (< j d)
                                               (recur (inc j) (+ acc (* (aget ends (+ base j)) (aget us (+ (* r d) j)))))
                                               acc))]
                                     (recur (inc r) (+ total (* a a))))
                                   total))]
                     (if (< (- size along) (* 1.0e-9 size)) (+ gain (aget odds i)) gain)))))
        gain))))

(defn- unit [v] (let [size (Math/sqrt (double (norm2 v)))] (mapv #(/ (double %) size) v)))

(defn- take-out
  "`row` without its part along the unit vector `u`."
  [row u]
  (let [along (reduce + 0.0 (map * row u))]
    (mapv #(- (double %1) (* (double along) (double %2))) row u)))

(defn- by-end
  "Pool the paths that end in the same place of the frame as it is now, and
  the same path in reverse. They visit the same pairs of places, so counted
  apart one resemblance would look like many. Paths that lead back are left
  out. `ends` is a sequence of [end places]."
  [ends]
  (vals (reduce (fn [m [end places]]
                  (if (< (double (norm2 end)) 1.0e-9)
                    m
                    (let [end (if (neg? (double (first (filter #(< 1.0e-6 (Math/abs (double %))) end))))
                                (mapv - end) end)
                          k (mapv #(Math/round (* 1.0e5 (double %))) end)]
                      (update m k (fn [old] [end (if old (merge-places (second old) places) places)])))))
                (sorted-map) ends)))

(defn- orbit
  "The direction `u` as it is in every heading, as directions at right angles."
  [u rotations]
  (reduce (fn [us rotation]
            (let [v (reduce take-out (first (mat-mul [u] rotation)) us)]
              (if (< (double (norm2 v)) 1.0e-9) us (conj us (unit v)))))
          [(unit u)] rotations))

(defn- constrain
  "Add constraints while they pay. Returns the directions taken out, and the
  evidence they brought. `ends` is a sequence of [end places]. What holds in
  one heading holds in all, so a constraint comes with its `rotations`."
  [ends d evidence candidates rotations]
  (loop [groups (by-end ends) directions [] total 0.0]
    (let [ends (mapv first groups) n (count ends)
          odds (double-array (map (comp evidence second) groups))
          flat (double-array (mapcat identity ends))
          cost (Math/log (double (max 2 n)))
          likely (take candidates (sort-by (fn [i] [(- (aget odds (long i))) i]) (range n)))
          [gain us] (reduce (fn [[best _ :as acc] i]
                              (let [us (orbit (ends i) rotations)
                                    gain (constraint-gain flat odds d (double-array (mapcat identity us)) (count us))]
                                (if (> gain (double best)) [gain us] acc)))
                            [cost nil] likely)]
      (if (nil? us)
        {:directions directions :evidence total}
        (recur (by-end (map (fn [[end places]] [(reduce take-out end us) places]) groups))
               (into directions us) (+ total (- (double gain) cost)))))))

(defn- coordinates
  "What each action does in the dimensions that are left. The average action
  has length one."
  [basis directions]
  (let [k (- (count basis) (count directions))
        rows (mapv #(reduce take-out % directions) basis)
        axes (subvec (:vectors (graph/symmetric-eigen (normalized (mat-mul (transpose rows) rows)))) 0 k)
        rows (if (zero? k) (mapv (constantly []) rows) (mat-mul rows (transpose axes)))
        step (Math/sqrt (/ (double (reduce + 0.0 (map norm2 rows))) (count rows)))]
    (mapv (fn [row] (mapv #(/ (double %) step) row)) rows)))

(defn- return-rate
  "How often paths lead back to what was sensed at their start, by chance."
  ^double [table]
  (let [[tried back] (reduce-kv (fn [acc _ places]
                                  (reduce-kv (fn [[t b] _ [t' b']] [(+ (long t) (long t')) (+ (long b) (long b'))])
                                             acc places))
                                [0 0] table)]
    (max 0.001 (min 0.8 (/ (double back) (max 1.0 (double tried)))))))

(defn- find-turns
  "Actions that go round a ring, as {:turns {action steps} :headings n}. One
  of them defines the step: the fewest repetitions that lead back from
  everywhere. Others are then measured by how they combine with it."
  [table moving {:keys [max-turn] :as config}]
  (let [d (count moving) base (return-rate table)
        cost (Math/log (double (* d (long max-turn))))
        evidence (fn [net] (if-let [places (get table net)] (return-evidence places base config) 0.0))
        only (fn [pairs] (reduce (fn [v [i n]] (assoc v i n)) (vec (repeat d 0)) pairs))
        ;; going round is rare, unless steps back and forth are netted
        undoes (fn [i] (first (filter #(and (not= i %) (> (double (evidence (only [[i 1] [% 1]]))) (* 2.0 cost)))
                                      (range d))))
        around (fn [i]
                 (let [back (undoes i)]
                   (reduce-kv (fn [m net places]
                                (let [n (- (long (nth net i)) (long (if back (nth net back) 0)))]
                                  (if (and (not (zero? n))
                                           (every? #(or (= i %) (= back %) (zero? (long (nth net %)))) (range d)))
                                    (update m (Math/abs n) #(merge-places (or % {}) places))
                                    m)))
                              {} table)))
        round (fn [i] (let [ends (around i)]
                        (first (filter (fn [n] (when-let [places (get ends n)]
                                                 (> (return-evidence places base config) (* 2.0 cost))))
                                       (range 2 (inc (long max-turn)))))))
        rings (keep (fn [i] (when-let [n (round i)] [i n])) (range d))]
    (when (seq rings)
      (let [[ring n] (apply max-key second rings)
            pairs (fn [i] (filter (fn [net] (and (pos? (long (nth net i)))
                                                 (every? #(or (= i %) (= ring %) (zero? (long (nth net %))))
                                                         (range d))))
                                  (keys table)))
            steps (fn [i]
                    (let [nets (pairs i)
                          score (fn [h] (reduce + 0.0 (keep (fn [net]
                                                              (when (zero? (mod (+ (* (long h) (long (nth net i)))
                                                                                   (long (nth net ring)))
                                                                                (long n)))
                                                                (evidence net)))
                                                            nets)))
                          best (apply max-key score (range 1 n))]
                      (when (> (double (score best)) (* 2.0 cost)) best)))]
        {:headings n
         :turns (into {(nth moving ring) 1}
                      (keep (fn [i] (when (not= i ring) (when-let [h (steps i)] [(nth moving i) h]))))
                      (range d))}))))

(defn- turned
  "The same path begun in every heading."
  [net ^long headings]
  (let [blocks (mapv vec (partition headings net))]
    (mapv (fn [by] (into [] (mapcat (fn [b] (map #(nth b (mod (- (long %) (long by)) headings)) (range headings))))
                         blocks))
          (range headings))))

(defn fit
  "Displacements from a record of sensations and the actions between them.
  Returns {:displacements {action vector} :dimensions :evidence}, or nil if
  nothing suggests a frame."
  [sensed actions opts]
  (let [{:keys [max-return moves candidates] :as config} (merge defaults opts)
        moving (moving-actions sensed actions moves)
        plain (when (seq moving) (net-moves sensed actions moving max-return))]
    (when (seq plain)
      (let [{:keys [turns headings] :or {turns {} headings 1}} (find-turns plain moving config)
            headings (long headings)
            movers (vec (remove turns moving))
            table (if (= 1 headings) plain (net-moves sensed actions moving max-return turns headings))
            labels (if (= 1 headings) movers (vec (for [a movers h (range headings)] [a h])))
            still (remove (into #{::gap} moving) (distinct actions))]
        (when (seq table)
          (let [d (count labels)
                base (return-rate table)
                paths (for [net (sort (keys table)) t (if (= 1 headings) [net] (turned net headings))]
                        [t (table net)])
                [basis inverse] (whitening (scatter d (map (fn [[net places]] [net (/ (double (count places))
                                                                            (double (reduce + net)))]) paths)))
                unit-rows (for [i (range d)] (assoc (vec (repeat d 0)) i 1))
                rotations (for [by (range 1 headings)]
                            (mat-mul inverse (mat-mul (mapv #(nth (turned % headings) by) unit-rows) basis)))
                {:keys [directions evidence]}
                (constrain (map (fn [[net places]] [(first (mat-mul [net] basis)) places]) paths)
                           d #(/ (return-evidence % base config) headings) candidates rotations)
                dimensions (- d (count directions))]
            (when (and (or (seq directions) (seq turns)) (pos? dimensions))
              {:displacements (merge (zipmap still (repeat (vec (repeat dimensions 0.0))))
                                     (zipmap labels (coordinates basis directions)))
               :turns turns :headings headings
               :dimensions dimensions :evidence evidence})))))))

;; ---------------------------------------------------------------- over time

(defn- onto-axes
  "Express `new` in the axes of `old`, by least squares over shared actions. A
  frame can be described with any axes, and changing them would invalidate
  every place already stored."
  [old new]
  (let [shared (filter #(contains? old %) (keys new))
        a (mapv new shared) b (mapv old shared)
        at (transpose a)
        {:keys [values vectors]} (graph/symmetric-eigen (mat-mul at a))
        largest (double (first values))]
    (when (> (double (peek values)) (* 1.0e-6 largest))
      (let [inverse (mat-mul (transpose vectors)
                             (mapv (fn [value v] (mapv #(/ (double %) (double value)) v)) values vectors))
            turn (mat-mul inverse (mat-mul at b))]
        (into {} (map (fn [[k v]] [k (first (mat-mul [v] turn))])) new)))))

(defn- agrees? [old new]
  (every? (fn [[action v]] (or (nil? (new action))
                               (< (double (norm2 (map - v (new action)))) 0.01)))
          old))

(defn- adopt
  "Take over a fit. Keeps the axes in use, and starts a new `:revision` only
  if actions turn out to do something else than was thought."
  [learner fitted]
  (let [shape (juxt :dimensions :headings :turns)
        steady? (and fitted (= (shape fitted) (:last-shape learner)))
        old (:displacements learner)
        aligned (when (and steady? old (= (shape fitted) (shape learner)))
                  (onto-axes old (:displacements fitted)))
        learner (assoc learner :last-shape (some-> fitted shape))]
    (cond
      (not steady?) learner
      (and aligned (agrees? old aligned)) (assoc learner :displacements (merge aligned old))
      :else (-> learner
                (merge (select-keys fitted [:displacements :dimensions :turns :headings]))
                (update :revision inc)))))

(defn observe
  "Record that `action` was followed by `sensed`, any value that is equal when
  the same is sensed. Without an action, a new stretch begins here."
  [{:keys [config] :as learner} action sensed]
  (let [learner (cond
                  (some? action) (-> learner (update :actions conj action) (update :steps inc))
                  (seq (:sensed learner)) (update learner :actions conj ::gap)
                  :else learner)
        learner (update learner :sensed conj sensed)
        excess (- (count (:actions learner)) (long (:history config)))
        learner (if (> excess 256)
                  (-> learner (update :actions #(vec (drop excess %))) (update :sensed #(vec (drop excess %))))
                  learner)]
    (if (< (long (:steps learner)) (long (:next-fit learner)))
      learner
      (adopt (assoc learner :next-fit (+ (long (:steps learner))
                                         (min (long (:steps learner)) (long (:history config)))))
             (fit (:sensed learner) (:actions learner) config)))))

(defn record
  "The last `n` steps as [action sensed], with nil for the action where a new
  stretch begins."
  [{:keys [sensed actions]} n]
  (let [from (max 0 (- (count sensed) (long n)))]
    (mapv (fn [i] (let [a (when (< from (long i)) (nth actions (dec (long i))))]
                    [(when (not= ::gap a) a) (nth sensed i)]))
          (range from (count sensed)))))

(defn sure? [learner] (some? (:displacements learner)))

(defn oriented?
  "Whether what an action does depends on an orientation that others change."
  [learner] (< 1 (long (or (:headings learner) 1))))

(defn turn
  "By how many steps `action` changes the heading. Zero if it does not."
  ^long [learner action] (long (get (:turns learner) action 0)))

(defn displacement
  "What `action` does to the position when facing `heading`, or nil while that
  is not known."
  ([learner action] (displacement learner action 0))
  ([{:keys [displacements headings dimensions turns]} action heading]
   (cond
     (contains? turns action) (vec (repeat dimensions 0.0))
     (< 1 (long (or headings 1))) (or (get displacements [action heading]) (get displacements action))
     :else (get displacements action))))
