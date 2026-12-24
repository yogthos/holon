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
  action either turns or moves. Going all the way round has to happen first,
  which is rare for many headings and random actions. Headings that no path of
  whole steps connects, such as 45 degrees on a square grid, each get
  dimensions of their own."
  (:require [holon.agent.graph :as graph]))

(set! *unchecked-math* true)

(def defaults
  {:max-return 24          ; longest path considered as a return
   :history 4096           ; steps kept
   :first-fit 64           ; steps before the first attempt, doubled after each
   :moves 0.0              ; an action moves if it changes the senses more often than this
   :return-rate 0.9        ; how often a real return looks the same
   :max-turn 24            ; most steps round a ring
   :rings 4                ; guesses about what turns that are worked out
   :candidates 32          ; constraints weighed against each other per round
   :sure 4.6})             ; log odds that settle what is no move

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
  tried, how often it led back, and which steps each path that did went over
  more often one way than the other, as numbers. A moving action that changed nothing was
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
         none (vec (repeat (* headings (count movers)) 0))
         numbers (zipmap (distinct sensed) (range)) size (count numbers)
         steps (mapv (fn [a b] (let [a (long (numbers a)) b (long (numbers b))] (cond (< a b) (+ (* size a) b) (> a b) (- (+ (* size b) a)) :else 0)))
                     sensed (rest sensed))
         one-way (fn [path]
                   (keys (remove #(zero? (long (val %)))
                                 (reduce (fn [m step]
                                           (let [step (long step)]
                                             (if (zero? step) m
                                                 (update m (Math/abs step) (fnil + 0) (if (pos? step) 1 -1)))))
                                         {} path))))]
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
                                     [tried back over] (get places start [0 0 nil])]
                                 (assoc! table net
                                         (assoc places start
                                                (if (= start here)
                                                  [(inc (long tried)) (inc (long back)) (conj over (one-way (subvec steps i j)))]
                                                  [(inc (long tried)) back over]))))))))))))))))))

(defn- merge-places [a b]
  (merge-with (fn [[t k over] [t' k' over']] [(+ (long t) (long t')) (+ (long k) (long k')) (into over over')]) a b))

(defn- repeated
  "How many of the returns, counted in places, are no witnesses of their own.
  All that go over one and the same step are a single one: a loop is walked
  round from every place on it. Takes the step that most of them go over, then
  of the others the one that most go over, and so on. `groups` is a sequence
  of places, in which each return is found `copies` times, once per heading."
  ^double [groups copies]
  (loop [returns (vec (for [places groups [_ [tried _ over]] places steps over :when (seq steps)]
                        [(/ 1.0 (* (double copies) (double tried))) (set steps)]))
         extra 0.0]
    (let [weights (reduce (fn [m [part steps]] (reduce (fn [m step] (assoc m step (+ (double part) (double (get m step 0.0))))) m steps)) {} returns)
          [step weight] (reduce (fn [[s w :as best] [s' w']] (if (or (nil? s) (> (double w') (double w)) (and (== (double w') (double w)) (< (long s') (long s)))) [s' w'] best))
                                nil weights)]
      (if (or (nil? step) (<= (double weight) 1.0))
        extra
        (recur (filterv (fn [[_ steps]] (not (contains? steps step))) returns) (+ extra (- (double weight) 1.0)))))))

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

(defn- explained-by
  "Indices of the `ends` that lead back when the directions `us` are taken out."
  [ends us]
  (keep-indexed (fn [i end]
                  (let [size (double (norm2 end)) along (double (reduce + 0.0 (map #(let [a (double (reduce + 0.0 (map * end %)))] (* a a)) us)))]
                    (when (and (<= 1.0e-9 size) (< (- size along) (* 1.0e-9 size))) i)))
                ends))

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
  one heading holds in all, so a constraint comes with its `rotations`.

  One step that leads elsewhere, a passage, is enough for a way round that
  really leads back, and it does so from every place on it, once round or
  twice. All that is a single witness, worth `witness`: what holds everywhere
  has others, that do not go over the same step. A path that goes over it and
  back is a witness of its own, as wherever the step leads, that cancels out."
  [ends d evidence witness candidates rotations]
  (loop [groups (vec (by-end ends)) directions [] total 0.0]
    (let [ends (mapv first groups) n (count ends)
          odds (double-array (map (comp evidence second) groups))
          flat (double-array (mapcat identity ends))
          cost (Math/log (double (max 2 n)))
          likely (take candidates (sort-by (fn [i] [(- (aget odds (long i))) i]) (range n)))
          [gain us] (reduce (fn [[best _ :as acc] i]
                              (let [us (orbit (ends i) rotations)
                                    gain (constraint-gain flat odds d (double-array (mapcat identity us)) (count us))
                                    gain (if (> gain (double best))
                                           (- gain (* (double witness)
                                                      (repeated (map #(second (nth groups %)) (explained-by ends us)) (inc (count rotations)))))
                                           gain)]
                                (if (> gain (double best)) [gain us] acc)))
                            [cost nil] likely)]
      (if (nil? us)
        {:directions directions :evidence total}
        (recur (vec (by-end (map (fn [[end places]] [(reduce take-out end us) places]) groups)))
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
  "Ways in which actions may go round a ring, as {:turns {action steps}
  :headings n}, the most promising first. One action defines the step: a
  number of repetitions seems to lead back from everywhere. Others are then
  measured by how they combine with it."
  [table moving {:keys [max-turn rings] :as config}]
  (let [d (count moving) base (return-rate table)
        cost (Math/log (double (* d (long max-turn))))
        judge (fn [places] (if places (double (return-evidence places base config)) 0.0))
        evidence (fn [net] (judge (get table net)))
        only (fn [pairs] (reduce (fn [v [i n]] (assoc v i n)) (vec (repeat d 0)) pairs))
        ;; going round is rare, unless steps back and forth are netted
        undoes (fn [i] (first (filter #(and (not= i %) (> (double (evidence (only [[i 1] [% 1]]))) (* 2.0 cost)))
                                      (range d))))
        around (fn [i]
                 (let [back (undoes i)]
                   (reduce-kv (fn [m net places]
                                (let [n (- (long (nth net i)) (long (if back (nth net back) 0)))]
                                  (if (and (< 1 (Math/abs n) (inc (long max-turn)))
                                           (every? #(or (= i %) (= back %) (zero? (long (nth net %)))) (range d)))
                                    (update m (Math/abs n) #(merge-places (or % {}) places))
                                    m)))
                              {} table)))
        guesses (->> (for [i (range d) [n places] (around i) :let [e (judge places)] :when (pos? (double e))]
                       [e i n])
                     (sort-by (fn [[e i n]] [(- (double e)) i n]))
                     (take rings))]
    (for [[_ ring n] guesses]
      (let [pairs (fn [i] (filter (fn [net] (and (pos? (long (nth net i)))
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

(defn- fit-with
  "The frame that explains the paths best if these are the `turns`."
  [sensed actions moving plain {:keys [max-return candidates] :as config} {:keys [turns headings]}]
  (let [headings (long headings)
        movers (vec (remove turns moving))
        table (if (= 1 headings) plain (net-moves sensed actions moving max-return turns headings))
        labels (if (= 1 headings) movers (vec (for [a movers h (range headings)] [a h])))
        still (remove (into #{::gap} moving) (distinct actions))]
    (when (and (seq table) (seq labels))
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
                       d #(/ (return-evidence % base config) headings)
                       (Math/log (/ (double (:return-rate config)) base)) candidates rotations)
            dimensions (- d (count directions))]
        (when (and (or (seq directions) (seq turns)) (pos? dimensions))
          {:displacements (merge (zipmap still (repeat (vec (repeat dimensions 0.0))))
                                 (zipmap labels (coordinates basis directions)))
           :turns turns :headings headings
           :dimensions dimensions :evidence evidence})))))

(defn- fit-alike
  "The same, if the moves do in every heading what they do in the others.
  Then what `turns` is no direction but a state of the world, as whether a
  door is open. It decides what is sensed and what is blocked, and not where
  a step leads."
  [sensed actions moving {:keys [max-return] :as config} {:keys [turns headings]}]
  (let [movers (vec (remove turns moving))
        table (when (seq movers) (net-moves sensed actions movers max-return))]
    (when (seq table)
      (when-let [{:keys [displacements] :as fitted} (fit-with sensed actions movers table config {:turns {} :headings 1})]
        (assoc fitted :turns turns :headings headings :state? true
               :displacements (into {} (mapcat (fn [[a v]]
                                                 (cond (contains? turns a) nil
                                                       (some #{a} movers) (for [h (range headings)] [[a h] v])
                                                       :else [[a v]])))
                                    displacements))))))

(defn- explained
  "Evidence for the returns a fitted frame claims: how often paths lead back
  that should, pooled by their net number of moves. This does not depend on
  how the frame counts them, so that any two frames can be compared."
  ^double [sensed actions moving base {:keys [max-return] :as config} {:keys [displacements turns headings dimensions]}]
  (let [n (count actions) headings (long headings) dimensions (long dimensions)
        index (zipmap moving (range)) moving (set moving)
        none (vec (repeat (count index) 0))
        moves (into {} (for [a moving :when (not (contains? turns a))]
                         [a (mapv #(double-array (displacements (if (= 1 headings) a [a %]))) (range headings))]))
        claimed (loop [i 0 table {}]
                  (if (>= i n)
                    table
                    (let [start (nth sensed i) ^doubles at (double-array dimensions)]
                      (recur (inc i)
                             (loop [j (inc i) net none heading 0 table table]
                               (if (or (> j n) (> (- j i) (long max-return)))
                                 table
                                 (let [action (nth actions (dec j)) here (nth sensed j)]
                                   (if (or (= ::gap action) (and (moving action) (= here (nth sensed (dec j)))))
                                     table
                                     (let [k (index action)
                                           net (if k (update net k inc) net)]
                                       (when-let [by-heading (moves action)]
                                         (let [^doubles v (nth by-heading heading)]
                                           (dotimes [x dimensions] (aset at x (+ (aget at x) (aget v x))))))
                                       (let [heading (long (mod (+ heading (long (get turns action 0))) headings))
                                             size (loop [x 0 acc 0.0]
                                                    (if (< x dimensions) (recur (inc x) (+ acc (* (aget at x) (aget at x)))) acc))]
                                         (recur (inc j) net heading
                                                (if (and (zero? heading) (< size 1.0e-6) (not= net none))
                                                  (update-in table [net start]
                                                             (fn [[t b]] [(inc (long (or t 0)))
                                                                          (+ (long (or b 0)) (if (= start here) 1 0))]))
                                                  table))))))))))))]
    (double (reduce + 0.0 (map #(return-evidence % base config) (vals claimed))))))

(defn- fit-moves
  "Displacements from a record of sensations and the actions between them.
  Returns {:displacements {action vector} :dimensions :evidence}, or nil if
  nothing suggests a frame. If some actions may go round a ring, the frames
  with and without it compete."
  [sensed actions opts]
  (let [{:keys [max-return moves max-turn] :as config} (merge defaults opts)
        moving (moving-actions sensed actions moves)
        plain (when (seq moving) (net-moves sensed actions moving max-return))]
    (when (seq plain)
      (let [without (fit-with sensed actions moving plain config {:turns {} :headings 1})
            guesses (find-turns plain moving config)]
        (if (empty? guesses)
          without
          (let [base (return-rate plain)
                worth #(if % (explained sensed actions moving base config %) 0.0)
                ;; what it takes to name the actions that turn, and by how much
                cost (fn [f] (* (inc (count (:turns f))) (Math/log (double (* (count moving) (long max-turn))))))
                rated (for [g guesses f [(fit-with sensed actions moving plain config g) (fit-alike sensed actions moving config g)] :when f]
                        [(- (double (worth f)) (double (cost f))) f])
                [best with] (when (seq rated) (apply max-key first rated))]
            (if (and with (> (double best) (double (worth without)))) with without)))))))

;; ---------------------------------------------------------------- moves and ways

(defn- collinear? [u v]
  (let [uv (double (reduce + 0.0 (map * u v))) uu (double (norm2 u)) vv (double (norm2 v))]
    (and (< 1.0e-9 uu) (< 1.0e-9 vv) (< (- (* uu vv) (* uv uv)) (* 1.0e-6 uu vv)))))

(defn- rank ^long [vectors]
  (if (empty? vectors)
    0
    (let [at (transpose vectors)
          values (map double (:values (graph/symmetric-eigen (mat-mul at vectors))))
          top (double (reduce max 0.0 values))]
      (count (filter #(< (* 1.0e-6 (max 1.0e-6 top)) (double %)) values)))))

(defn- walked-back
  "How often each action of `groups` changed what is sensed, and how often a
  path that should lead back, by `displacements`, went over it soon after, as
  {action [changed back]}. With `swapped?` only the paths count that went over
  the action's group again at another place beside it, as in `swaps`. Going
  back the way one came is possible anywhere, and tells nothing about that."
  [sensed actions displacements groups {:keys [max-return]} swapped?]
  (let [n (count actions)
        group-of (into {} (for [g groups a g] [a g]))
        near? (fn [u v] (< (double (norm2 (map - u v))) 1.0e-6))]
    (reduce (fn [m i]
              (let [action (nth actions i) group (group-of action)]
                (if (or (nil? group) (= (nth sensed i) (nth sensed (inc (long i)))))
                  m
                  (let [zero (mapv (constantly 0.0) (displacements action))
                        back? (loop [j (inc (long i)) at (displacements action) beside zero apart? (not swapped?)]
                                (cond
                                  (and apart? (near? at zero)) true
                                  (or (>= j n) (> (- j (long i)) (long max-return))) false
                                  :else (let [a (nth actions j) move (displacements a)]
                                          (cond
                                            (or (nil? move) (= ::gap a)) false
                                            ;; blocked
                                            (= (nth sensed j) (nth sensed (inc j))) (recur (inc j) at beside apart?)
                                            (contains? group a) (recur (inc j) (mapv + at move) beside (or apart? (not (near? beside zero))))
                                            :else (recur (inc j) (mapv + at move) (mapv + beside move) apart?)))))]
                    (update m action (fn [[t b]] [(inc (long (or t 0))) (+ (long (or b 0)) (if back? 1 0))]))))))
            {} (range n))))

(defn- alone
  "Actions with a dimension of their own that no path leads back over."
  [displacements moving]
  (let [all (rank (mapv displacements moving))]
    (set (filter (fn [a] (< (rank (mapv displacements (remove #{a} moving))) all)) moving))))

(defn- due
  "Those of `doubtful` that were used so often that, as moves, they would have
  been walked back. Before that it tells nothing that no path supports them.
  How often a move is walked back is learned from the other ones."
  [sensed actions displacements groups doubtful {:keys [sure] :as config} swapped?]
  (if (empty? doubtful)
    #{}
    (let [walked (walked-back sensed actions displacements groups config swapped?)
          [changed back] (reduce (fn [[c b] a] (let [[t k] (get walked a [0 0])] [(+ (long c) (long t)) (+ (long b) (long k))]))
                                 [0 0] (remove (set doubtful) (mapcat identity groups)))
          missed (- (Math/log (- 1.0 (/ (double back) (+ 1.0 (double changed))))))]
      (set (filter (fn [a] (<= (double sure) (* missed (double (first (get walked a [0 0])))))) doubtful)))))

(defn- swaps
  "Evidence that the actions of `group` are moves of this frame. A move does
  the same everywhere, so it can be swapped with others: there, along, and
  back leads as far as along alone. Looks at the paths that should lead back
  and go over actions of the group at different places of the other
  dimensions. nil if there was no such path. Going there and straight back
  tells nothing, as that also holds for a way into another frame."
  [sensed actions moving base {:keys [max-return] :as config} {:keys [displacements dimensions]} group]
  (let [n (count actions) dimensions (long dimensions)
        index (zipmap moving (range)) moving (set moving)
        none (vec (repeat (count index) 0))
        zero (vec (repeat dimensions 0.0))
        near? (fn [u v] (< (double (norm2 (map - u v))) 1.0e-6))
        tried (loop [i 0 table {}]
                (if (>= i n)
                  table
                  (let [start (nth sensed i)]
                    (recur (inc i)
                           ;; `beside` is where the path is, but for the group's own moves
                           (loop [j (inc i) net none at zero beside zero crossed nil apart? false table table]
                             (if (or (> j n) (> (- j i) (long max-return)))
                               table
                               (let [action (nth actions (dec j)) here (nth sensed j)]
                                 (if (or (= ::gap action) (and (moving action) (= here (nth sensed (dec j)))))
                                   table
                                   (let [move (get displacements action zero) in? (contains? group action)
                                         net (if-let [k (index action)] (update net k inc) net)
                                         at (mapv + at move)
                                         apart? (or apart? (boolean (and in? crossed (not (near? crossed beside)))))
                                         crossed (if in? (or crossed beside) crossed)
                                         beside (if in? beside (mapv + beside move))]
                                     (recur (inc j) net at beside crossed apart?
                                            (if (and apart? (near? at zero))
                                              (update-in table [net start]
                                                         (fn [[t b]] [(inc (long (or t 0))) (+ (long (or b 0)) (if (= start here) 1 0))]))
                                              table)))))))))))]
    (when (seq tried)
      (double (reduce + 0.0 (map #(return-evidence % base config) (vals tried)))))))

(defn- state-instead
  "The actions of `group` seem to lead into another frame. That claims nothing
  about what they do, so it can not be wrong. If one of them is a state of the
  world, see `fit-alike`, that explains more: it says what using it again leads
  back to. Gives the frame with that state, if it explains the paths better by
  more than it takes to name the action and the number of states."
  [sensed actions group opts]
  (let [config (merge defaults opts)
        moving (moving-actions sensed actions (:moves config))
        plain (net-moves sensed actions moving (:max-return config))
        guesses (when (seq plain) (filter #(every? group (keys (:turns %))) (find-turns plain moving config)))]
    (when (seq guesses)
      (let [base (return-rate plain)
            without (mapv #(if (contains? group %) ::gap %) actions)
            others (vec (remove group moving))
            as-way (if-let [f (fit-moves sensed without opts)] (explained sensed without others base config f) 0.0)
            cost (Math/log (double (* (count moving) (long (:max-turn config)))))
            rated (for [g guesses :let [f (fit-alike sensed actions moving config g)] :when f]
                    [(- (double (explained sensed actions moving base config f)) cost) f])
            [best f] (when (seq rated) (apply max-key first rated))]
        (when (and f (> (double best) (double as-way))) f)))))

(defn- inwards
  "If the moves of `fitted` do the same in every heading, see `fit-alike`,
  what turns there is no part of this frame. It is a move in frames of their
  own, that are connected to places of this one: here it leads nowhere, and
  there it goes round. `:inside` has the `:turns` and `:headings` of those."
  [{:keys [state? turns headings dimensions displacements] :as fitted}]
  (if-not state?
    fitted
    (-> (dissoc fitted :state?)
        (assoc :turns {} :headings 1 :inside {:turns turns :headings headings}
               :displacements (merge (into {} (for [[a v] displacements :when (not (and (vector? a) (= 2 (count a)) (pos? (long (peek a)))))]
                                                [(if (and (vector? a) (= 2 (count a))) (first a) a) v]))
                                     (zipmap (keys turns) (repeat (vec (repeat dimensions 0.0)))))))))

(defn- outwards
  "The same frame the way it was fitted, to be compared with others."
  [{:keys [inside displacements] :as fitted}]
  (if-not inside
    fitted
    (let [{:keys [turns headings]} inside]
      (-> (dissoc fitted :inside)
          (assoc :turns turns :headings headings
                 :displacements (into {} (for [[a v] displacements :when (not (contains? turns a)) h (range headings)] [[a h] v])))))))

(defn- fit-poses
  "See `fit`."
  [sensed actions {:keys [known-ways] :or {known-ways #{}} :as opts}]
  (let [config (merge defaults opts)]
    (loop [actions actions ways #{}]
      (let [{:keys [displacements headings] :as fitted} (fit-moves sensed actions opts)
            moving (moving-actions sensed actions (:moves config))
            ;; what turns decides about other actions, so it can not be swapped
            groups (when (and fitted (= 1 (long headings)) (< 1 (long (:dimensions fitted))))
                     ;; one that changes what is sensed, and stays where it is, as
                     ;; a switch does, is in no group
                     (distinct (keep (fn [a] (not-empty (set (filter #(collinear? (displacements a) (displacements %)) moving)))) moving)))
            base (when (seq groups) (return-rate (net-moves sensed actions moving (:max-return config))))
            rated (for [group groups] [(swaps sensed actions moving base config fitted group) group])
            settle (fn [doubtful swapped?] (not-empty (due sensed actions displacements groups doubtful config swapped?)))
            group (when (seq groups)
                    (or (settle (alone displacements moving) false)
                        (not-empty (into #{} (filter known-ways) (alone displacements moving)))
                        (some (fn [[e group]] (when (and (or (nil? e) (neg? (double e))) (every? known-ways group)) group)) rated)
                        ;; those that swaps speak against, the clearest first
                        (some (fn [[_ group]] (settle group false)) (sort-by first (filter (fn [[e _]] (and e (neg? (double e)))) rated)))
                        ;; those that were never swapped
                        (some (fn [[e group]] (when (nil? e) (settle group true))) rated)))]
        (if group
          (if-let [stateful (state-instead sensed actions group opts)]
            (assoc stateful :ways (reduce disj (into ways (remove (set moving)) known-ways) (keys (:turns stateful))))
            (recur (mapv #(if (contains? group %) ::gap %) actions) (into ways group)))
          (some-> fitted (assoc :ways (into ways (remove (set moving)) known-ways))))))))

(defn fit
  "Displacements from a record of sensations and the actions between them.
  Returns {:displacements {action vector} :dimensions :evidence}, or nil if
  nothing suggests a frame. If some actions may go round a ring, the frames
  with and without it compete.

  Actions that change something but are no moves of the frame are its `:ways`:
  they lead into another frame, or out of this one. Paths do not go across
  them. `:known-ways` are those of other frames. They are taken for ways here
  too, unless paths lead back over them. What seems to be a way may be a state
  of the world instead, see `state-instead`.

  An action that changes something while the agent stays where it is moves it
  in a frame that is connected to the place, see `inwards`."
  [sensed actions opts]
  (some-> (fit-poses sensed actions opts) inwards))

;; ---------------------------------------------------------------- over time

(defn- change-of-axes
  "The matrix that takes the vectors `from` to the vectors `to`, by least
  squares, or nil if they do not span the frame."
  [from to]
  (let [at (transpose from)
        {:keys [values vectors]} (graph/symmetric-eigen (mat-mul at from))]
    (when (> (double (peek values)) (* 1.0e-6 (double (first values))))
      (let [inverse (mat-mul (transpose vectors)
                             (mapv (fn [value v] (mapv #(/ (double %) (double value)) v)) values vectors))]
        (mat-mul inverse (mat-mul at to))))))

(defn- onto-axes
  "Express `new` in the axes of `old`, by the actions both have. A frame can be
  described with any axes, and changing them would invalidate every place
  already stored."
  [old new]
  (let [shared (filter #(contains? old %) (keys new))]
    (when-let [m (change-of-axes (mapv new shared) (mapv old shared))]
      (into {} (map (fn [[k v]] [k (first (mat-mul [v] m))])) new))))

(defn- rotations-of
  "For every change of heading, the matrix that turns a move made in one
  heading into the same move made in the other."
  [{:keys [displacements headings turns]}]
  (let [k (long headings)
        labels (filterv #(and (vector? %) (= 2 (count %)) (contains? displacements %)
                              (not (contains? turns (first %))))
                        (when (< 1 k) (for [a (distinct (map first (filter vector? (keys displacements)))) h (range k)] [a h])))]
    (into {} (for [by (range 1 k)
                   :let [m (when (seq labels)
                             (change-of-axes (mapv displacements labels)
                                             (mapv (fn [[a h]] (displacements [a (mod (+ (long h) (long by)) k)])) labels)))]
                   :when m]
               [by m]))))

(defn- agrees? [old new]
  (every? (fn [[action v]] (or (nil? (new action))
                               (< (double (norm2 (map - v (new action)))) 0.01)))
          old))

(defn- adopt
  "Take over a fit. Keeps the axes in use, and starts a new `:revision` only
  if actions turn out to do something else than was thought."
  [learner fitted]
  (let [shape (juxt :dimensions :headings :turns :ways :inside)
        steady? (and fitted (= (shape fitted) (:last-shape learner)))
        old (:displacements learner)
        aligned (when (and steady? old (= (shape fitted) (shape learner)))
                  (onto-axes old (:displacements fitted)))
        learner (assoc learner :last-shape (some-> fitted shape))]
    (cond
      (not steady?) learner
      (and aligned (agrees? old aligned)) (assoc learner :displacements (merge aligned old))
      :else (-> learner
                (merge (select-keys (merge {:inside nil} fitted) [:displacements :dimensions :turns :headings :ways :inside]))
                (assoc :rotations (rotations-of fitted))
                (update :revision inc)))))

(defn- shape [learner] [(:dimensions learner) (:headings learner) (:turns learner) (or (:ways learner) #{}) (:inside learner)])

(defn heir
  "A learner for a frame of its own. Until it has evidence, its actions are
  taken to do what they do for `learner`."
  [{:keys [config] :as learner}]
  (assoc learner :heir? true :sensed [] :actions [] :steps 0 :next-fit (:first-fit config) :last-shape (shape learner)))

(defn grounded?
  "Whether what the actions do was confirmed by the learner's own steps."
  [{:keys [config steps] :as learner}]
  (and (<= (long (:first-fit config)) (long steps)) (= (shape learner) (:last-shape learner))))

(defn alike?
  "Whether actions do the same in two frames, so that places can be compared."
  [a b]
  (or (identical? a b)
      (and (= (shape a) (shape b))
           (every? (fn [[action v]] (if-let [w (get (:displacements b) action)] (< (double (norm2 (map - v w))) 0.01) true))
                   (:displacements a)))))

(defn learn-from
  "Take over from `other` what actions do that `learner` does not know yet."
  [learner other]
  (if (and (= (shape learner) (shape other)) (not= (count (:displacements learner)) (count (:displacements other))) (alike? learner other))
    (update learner :displacements #(merge (:displacements other) %))
    learner))

(defn join
  "`a` with the steps of `b`, a learner of the same frame."
  [a b]
  (if (or (empty? (:sensed a)) (empty? (:sensed b)))
    (if (empty? (:sensed a)) (merge a (select-keys b [:sensed :actions :steps])) a)
    (assoc a :sensed (into (vec (:sensed b)) (:sensed a))
           :actions (into (conj (vec (:actions b)) ::gap) (:actions a))
           :steps (+ (long (:steps a)) (long (:steps b))))))

(defn- explains-better?
  "Whether `new` explains the returns in this record beyond doubt better than
  `old`."
  [{:keys [sensed actions config]} old new]
  (let [ways (into (or (:ways old) #{}) (:ways new))
        actions (mapv #(if (contains? ways %) ::gap %) actions)
        moving (moving-actions sensed actions (:moves config))
        old (outwards old) new (outwards new)
        knows? (fn [{:keys [displacements turns]}] (every? #(or (contains? turns %) (contains? displacements %) (contains? displacements [% 0])) moving))]
    (or (not (knows? old))
        (and (knows? new)
             (let [base (return-rate (net-moves sensed actions moving (:max-return config)))]
               (< (+ (double (explained sensed actions moving base config old)) (double (:sure config)))
                  (double (explained sensed actions moving base config new))))))))

(defn differs?
  "Whether the steps of this frame's `learner` speak for what it knows, and
  against what `other` does, that knows more of other frames."
  [learner other]
  (and (not (alike? learner other)) (explains-better? learner other learner)))

(defn take-from
  "What `other` knows of the actions, with the steps of `learner`."
  [learner other]
  (let [learner (merge learner (select-keys other [:displacements :dimensions :turns :headings :ways :rotations :inside]))]
    (assoc learner :last-shape (shape learner))))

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
      (let [before (or (:last-shape learner) [nil 1 {} #{} nil])
            fitted (fit (:sensed learner) (:actions learner)
                        (cond-> config (:heir? learner) (assoc :known-ways (or (:ways learner) #{}))))
            adopted (adopt learner fitted)
            ;; a frame starts from a guess, and gives it up only for something better
            learner (if (and (:heir? learner) (not= (:revision learner) (:revision adopted))
                             (not (explains-better? learner learner fitted)))
                      (assoc learner :last-shape (shape learner))
                      adopted)
            ;; What turns was weighed against nothing turning, so when that
            ;; is news, it is worth confirming soon.
            wait (if (= (rest before) (rest (:last-shape learner))) 1 2)]
        (assoc learner :next-fit (+ (long (:steps learner))
                                    (quot (min (long (:steps learner)) (long (:history config))) wait)))))))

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

(defn way?
  "Whether `action` leads into another frame, or out of this one."
  [learner action] (contains? (:ways learner #{}) action))

(defn within
  "What actions do in a frame that is met at a place of this one: they go
  round. nil if no action does that."
  [{:keys [inside]}]
  (when inside
    (assoc inside :dimensions 1 :displacements {} :ways #{} :rotations {})))

(defn turn
  "By how many steps `action` changes the heading. Zero if it does not."
  ^long [learner action] (long (get (:turns learner) action 0)))

(defn displacement
  "What `action` does to the position when facing `heading`, or nil while that
  is not known."
  ([learner action] (displacement learner action 0))
  ([{:keys [displacements headings dimensions turns ways]} action heading]
   (cond
     ;; a way leads to another frame, if anywhere. In this one it changes nothing
     (or (contains? turns action) (contains? ways action)) (vec (repeat dimensions 0.0))
     (< 1 (long (or headings 1))) (or (get displacements [action heading]) (get displacements action))
     :else (get displacements action))))

;; ---------------------------------------------------------------- poses

(defn origin
  "The pose a frame begins with. A pose is a position with the heading as its
  last element."
  [{:keys [dimensions]}] (conj (vec (repeat dimensions 0.0)) 0))

(defn after
  "The pose `action` leads to from `pose`, or nil if its effect is not known."
  [{:keys [headings] :as learner} pose action]
  (when-let [move (displacement learner action (peek pose))]
    (conj (mapv + (pop pose) move)
          (mod (+ (long (peek pose)) (turn learner action)) (long (or headings 1))))))

(defn- rotated [{:keys [rotations]} v by]
  (if (zero? (long by)) v (when-let [m (get rotations by)] (first (mat-mul [v] m)))))

(defn relation
  "How two frames lie to each other if pose `a` in one is pose `b` in the
  other: as [offset turn], to be used by `related`. nil if not known."
  [{:keys [headings] :as learner} a b]
  (let [by (mod (- (long (peek b)) (long (peek a))) (long (or headings 1)))]
    (when-let [v (rotated learner (pop a) by)] [(mapv - (pop b) v) by])))

(defn related
  "What `pose` of the one frame is in the other."
  [{:keys [headings] :as learner} [offset by] pose]
  (conj (mapv + offset (rotated learner (pop pose) by))
        (mod (+ (long (peek pose)) (long by)) (long (or headings 1)))))
