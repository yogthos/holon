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

  Limits. An action must have the same effect everywhere, so forward and turn
  do not qualify by themselves: they need the heading as part of the action.
  Rings, where the same step repeated leads back, look like no movement."
  (:require [holon.agent.graph :as graph]))

(set! *unchecked-math* true)

(def defaults
  {:max-return 24          ; longest path considered as a return
   :history 4096           ; steps kept
   :first-fit 64           ; steps before the first attempt, doubled after each
   :moves 0.05             ; an action moves if it changes the senses this often
   :return-rate 0.9        ; how often a real return looks the same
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
  probably blocked, so no path goes across it."
  [sensed actions moving max-return]
  (let [index (zipmap moving (range)) n (count actions)
        none (vec (repeat (count moving) 0))]
    (loop [i 0 table (transient {})]
      (if (>= i n)
        (persistent! table)
        (let [start (nth sensed i)]
          (recur
           (inc i)
           (loop [j (inc i) net none table table]
             (if (or (> j n) (> (- j i) (long max-return)))
               table
               (let [k (index (nth actions (dec j)))
                     here (nth sensed j)]
                 (if (or (= ::gap (nth actions (dec j)))
                         (and k (= here (nth sensed (dec j)))))
                   table
                   (let [net (if k (update net k inc) net)
                         places (get table net {})
                         [tried back] (get places start [0 0])]
                     (recur (inc j) net
                            (if (or (= j (inc i)) (= net none))
                              table
                              (assoc! table net
                                      (assoc places start
                                             [(inc (long tried))
                                              (if (= start here) (inc (long back)) back)])))))))))))))))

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
  "Basis in which the moves of all paths are spread evenly."
  [m]
  (let [{:keys [values vectors]} (graph/symmetric-eigen (normalized m))]
    (transpose (mapv (fn [value v] (mapv #(/ (double %) (Math/sqrt (max 1.0e-9 (double value)))) v))
                     values vectors))))

(defn- norm2 [v] (reduce + 0.0 (map * v v)))

(defn- constraint-gain
  "Evidence added by the paths that start to lead back when direction `u` is
  taken out of the frame. `ends` holds where each path ends, one row of `d`
  numbers per path, and `odds` the evidence that it leads back."
  ^double [^doubles ends ^doubles odds ^long d ^doubles u]
  (let [n (alength odds)]
    (loop [i 0 gain 0.0]
      (if (< i n)
        (let [base (* i d)
              size (loop [j 0 acc 0.0]
                     (if (< j d) (let [x (aget ends (+ base j))] (recur (inc j) (+ acc (* x x)))) acc))]
          (recur (inc i)
                 (if (< size 1.0e-9)
                   gain
                   (let [along (loop [j 0 acc 0.0]
                                 (if (< j d) (recur (inc j) (+ acc (* (aget ends (+ base j)) (aget u j)))) acc))]
                     (if (< (- size (* along along)) (* 1.0e-9 size)) (+ gain (aget odds i)) gain)))))
        gain))))

(defn- unit [v] (let [size (Math/sqrt (double (norm2 v)))] (mapv #(/ (double %) size) v)))

(defn- take-out
  "`row` without its part along the unit vector `u`."
  [row u]
  (let [along (reduce + 0.0 (map * row u))]
    (mapv #(- (double %1) (* (double along) (double %2))) row u)))

(defn- merge-places [a b]
  (merge-with (fn [[t k] [t' k']] [(+ (long t) (long t')) (+ (long k) (long k'))]) a b))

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

(defn- constrain
  "Add constraints while they pay. Returns the direction taken out by each,
  and the evidence they brought. `ends` is a sequence of [end places]."
  [ends d evidence candidates]
  (loop [groups (by-end ends) directions [] total 0.0]
    (let [ends (mapv first groups) n (count ends)
          odds (double-array (map (comp evidence second) groups))
          flat (double-array (mapcat identity ends))
          cost (Math/log (double (max 2 n)))
          likely (take candidates (sort-by (fn [i] [(- (aget odds (long i))) i]) (range n)))
          [gain u] (reduce (fn [[best _ :as acc] i]
                             (let [u (unit (ends i))
                                   gain (constraint-gain flat odds d (double-array u))]
                               (if (> gain (double best)) [gain u] acc)))
                           [cost nil] likely)]
      (if (nil? u)
        {:directions directions :evidence total}
        (recur (by-end (map (fn [[end places]] [(take-out end u) places]) groups))
               (conj directions u) (+ total (- (double gain) cost)))))))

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

(defn fit
  "Displacements from a record of sensations and the actions between them.
  Returns {:displacements {action vector} :dimensions :evidence}, or nil if
  nothing suggests a frame."
  [sensed actions opts]
  (let [{:keys [max-return moves candidates] :as config} (merge defaults opts)
        moving (moving-actions sensed actions moves)
        table (when (seq moving) (net-moves sensed actions moving max-return))]
    (when (seq table)
      (let [[tried back] (reduce-kv (fn [acc _ places]
                                      (reduce-kv (fn [[t b] _ [t' b']] [(+ (long t) (long t')) (+ (long b) (long b'))])
                                                 acc places))
                                    [0 0] table)
            base (max 0.001 (min 0.8 (/ (double back) (double tried))))
            nets (vec (sort (keys table)))
            basis (whitening (scatter (count moving)
                                      (map (fn [net] [net (/ (double (count (table net)))
                                                             (double (reduce + net)))]) nets)))
            {:keys [directions evidence]} (constrain (map (fn [net] [(first (mat-mul [net] basis)) (table net)]) nets)
                                                     (count moving) #(return-evidence % base config) candidates)
            dimensions (- (count moving) (count directions))]
        (when (and (seq directions) (pos? dimensions))
          {:displacements (merge (zipmap (remove #{::gap} (distinct actions)) (repeat (vec (repeat dimensions 0.0))))
                                 (zipmap moving (coordinates basis directions)))
           :dimensions dimensions :evidence evidence})))))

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
  (let [steady? (and fitted (= (:dimensions fitted) (:last-dimensions learner)))
        old (:displacements learner)
        aligned (when (and steady? old (= (:dimensions fitted) (:dimensions learner)))
                  (onto-axes old (:displacements fitted)))
        learner (assoc learner :last-dimensions (:dimensions fitted))]
    (cond
      (not steady?) learner
      (and aligned (agrees? old aligned)) (assoc learner :displacements (merge aligned old))
      :else (-> learner
                (assoc :displacements (:displacements fitted) :dimensions (:dimensions fitted))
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

(defn displacement
  "What `action` does to the position, or nil while that is not known."
  [learner action] (get (:displacements learner) action))
