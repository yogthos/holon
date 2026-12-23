(ns holon.agent.efe-sweep
  "Plans on the state table by expected free energy.

  Values of known states come from sweeping backwards (Paul et al. 2023,
  arXiv:2307.00504): with h steps to go, V_h(s) = min over actions of the cost
  of the step plus the discounted V_(h-1) of where it leads. That costs states
  x actions per step, however many plans there are.

  The table takes for granted that the next state will be known. So the first
  `:look-ahead` steps are planned on beliefs instead: what is seen on the way
  changes what the agent takes to be true, and it may act on that. Two things
  are seen: the outcome of the action, which says something about the state it
  was taken in, and then the sensation of the next state, given by
  `:recognition`.

  Observations are only left out if they are unlikely. What they would have
  led to still counts, as if the agent went on without learning anything. That
  never looks better than the exact value. Observations that tell next to
  nothing are not told apart, and an agent that is all but certain of its state
  plans as if it was."
  (:require [holon.agent.efe-extensions :as ext]
            [holon.agent.efe-math :as math]))

(set! *unchecked-math* true)

(def defaults
  {:look-ahead 2
   :observation-mass 0.98   ; how much of what may be seen is looked at
   :observation-width 16    ; and at most how many different things
   :min-news 0.02           ; nats an observation has to say to be told apart
   :certain 0.9})           ; from here on, the agent counts as knowing its state

(defn- xlogx ^double [^double p]
  (if (> p 1e-300) (* p (Math/log p)) 0.0))

(defn- summed ^double [^doubles xs]
  (let [n (alength xs)]
    (loop [i 0 acc 0.0] (if (< i n) (recur (inc i) (+ acc (aget xs i))) acc))))

;; ---- the model over the states that matter ----

(defn- members
  "The states to tell apart: those known, those met without being listed, and
  those something is expected of. All others are alike, one stands for them."
  [{:keys [actions states known? transition-rows]} belief potential]
  (let [rows (for [a (range actions)] (nth transition-rows a))
        met (into #{} (for [per-state rows [s row] (map-indexed vector per-state)
                            :when (seq (:to row))
                            i (cons s (:to row))]
                        i))
        named (filterv #(or (nth known? %) (contains? met %)
                            (and potential (not (zero? (double (nth potential %))))))
                       (range states))
        unused (remove (set named) (range states))]
    {:named named :alike (first unused) :n-alike (count unused)
     :belief (let [out (double-array (cond-> (mapv #(nth belief %) named)
                                       (seq unused) (conj (reduce + 0.0 (map #(nth belief %) unused)))))]
               out)}))

(defn- transitions
  "Rows over the members. Known ones share a probability, and so do unknown
  ones; `:delta` is what a visited one has on top."
  [{:keys [actions known? transition-rows]} {:keys [named alike n-alike]}]
  (let [ids (cond-> named alike (conj alike))
        n (count ids)
        place (into {} (map-indexed (fn [i s] [s i])) ids)
        size (fn [i] (if (and alike (= i (dec n))) (double n-alike) 1.0))
        row (fn [a s] (get-in transition-rows [a s]))
        cells (vec (for [a (range actions) s ids] (row a s)))]
    {:n n :A actions :ids ids
     :known (double-array (map #(if (nth known? %) 1.0 0.0) ids))
     :size (double-array (map size (range n)))
     :to (mapv #(long-array (map place (:to %))) cells)
     :delta (mapv (fn [{:keys [to p known unseen]}]
                    (double-array (map (fn [i p] (- (double p)
                                                    (double (if (nth known? i) known unseen))))
                                       to p)))
                  cells)
     :to-known (double-array (map :known cells))
     :to-unseen (double-array (map :unseen cells))}))

(defn- expected
  "What `value` is on average after action `a` in member `i`. The sums of
  `value` over the known and the other members are passed in."
  ^double [{:keys [n to delta ^doubles to-known ^doubles to-unseen]} a i ^doubles value
           [known-sum other-sum]]
  (let [cell (+ (* (long a) (long n)) (long i))
        ^longs to (nth to cell)
        ^doubles delta (nth delta cell)
        m (alength to)]
    (loop [k 0 acc (+ (* (aget to-known cell) (double known-sum))
                      (* (aget to-unseen cell) (double other-sum)))]
      (if (< k m)
        (recur (inc k) (+ acc (* (aget delta k) (aget value (aget to k)))))
        acc))))

(defn- sums-of [{:keys [n ^doubles known ^doubles size]} ^doubles value]
  (loop [i 0 k 0.0 o 0.0]
    (if (< i (long n))
      (let [v (* (aget size i) (aget value i))]
        (if (pos? (aget known i)) (recur (inc i) (+ k v) o) (recur (inc i) k (+ o v))))
      [k o])))

(defn- advance
  "Where action `a` takes the mass `v`."
  ^doubles [{:keys [n to delta ^doubles to-known ^doubles to-unseen
                    ^doubles known ^doubles size]} a ^doubles v]
  (let [n (long n) out (double-array n)]
    (loop [i 0 k 0.0 u 0.0]
      (if (< i n)
        (let [q (aget v i) cell (+ (* (long a) n) i)]
          (if (zero? q)
            (recur (inc i) k u)
            (let [^longs to (nth to cell) ^doubles delta (nth delta cell)]
              (dotimes [j (alength to)]
                (aset out (aget to j) (+ (aget out (aget to j)) (* q (aget delta j)))))
              (recur (inc i) (+ k (* q (aget to-known cell))) (+ u (* q (aget to-unseen cell)))))))
        (dotimes [i n]
          (aset out i (Math/max 0.0 (+ (aget out i)
                                       (* (aget size i) (if (pos? (aget known i)) k u))))))))
    out))

;; ---- what a step costs, and what it tells ----

(defn- outcome-tables
  "Every modality as {:K :weight :p}, `:p` being [action member outcome]."
  [prep {:keys [ids A]} opts]
  (let [table (fn [rows] (double-array (for [a (range A) s ids p (get-in rows [a s])] p)))]
    (if (math/factored-prep? prep)
      (let [weights (math/modality-weights prep opts)]
        (vec (for [{:keys [id K]} (:modalities prep)]
               {:id id :K (long K) :weight (double (get weights id))
                :p (table (get-in prep [:modality-outcome-likelihoods id]))
                :novelty (get-in prep [:parameter-novelty id])})))
      [{:id :flat :K (long (:outcomes prep)) :weight 1.0
        :p (table (:outcome-likelihoods prep)) :novelty (:parameter-novelty prep)}])))

(defn- row-entropies [{:keys [K ^doubles p]}]
  (let [K (long K)]
    (double-array (for [c (range (quot (alength p) K))]
                    (loop [o 0 h 0.0]
                      (if (< o K) (recur (inc o) (- h (xlogx (aget p (+ (* (long c) K) o))))) h))))))

(defn- recognition-table
  "P(taken for member k | in member i). `recognition` is how often a state is
  recognized, any other being as likely a mistake, or rows [state][state]. nil
  if the agent will not be told anything about where it is."
  [recognition {:keys [ids n]}]
  (cond (nil? recognition) nil
        (number? recognition) (let [r (if (= 1 n) 1.0 (double recognition))]
                                {:right r :wrong (/ (- 1.0 r) (Math/max 1.0 (double (dec (long n)))))})
        :else {:p (double-array (for [i ids k ids] (get-in recognition [i k])))}))

(defn- seen-after
  "What the agent will take itself to be, if the next state is as `v` says."
  ^doubles [{:keys [^doubles p right wrong]} ^doubles v]
  (let [n (alength v)]
    (if p
      (let [out (double-array n)]
        (dotimes [i n]
          (let [q (aget v i)]
            (when-not (zero? q)
              (dotimes [k n]
                (aset out k (+ (aget out k) (* q (aget p (+ (* i n) k)))))))))
        out)
      (let [wrong (double wrong) more (- (double right) wrong) base (* wrong (summed v))]
        (amap v i out (+ base (* more (aget v i))))))))

(defn- taken-for
  "The part of `v` that will be taken for member `k`."
  ^doubles [{:keys [^doubles p right wrong]} ^doubles v k]
  (let [n (alength v) k (long k)]
    (if p
      (amap v i out (* (aget v i) (aget p (+ (* i n) k))))
      (let [right (double right) wrong (double wrong)]
        (amap v i out (* (aget v i) (if (= i k) right wrong)))))))

(defn- entropy-of
  "Entropy of `v` scaled to sum to one, times its sum."
  ^double [^doubles v]
  (let [total (summed v) n (alength v)]
    (if (pos? total)
      (loop [i 0 acc (xlogx total)]
        (if (< i n) (recur (inc i) (- acc (xlogx (aget v i)))) acc))
      0.0)))

(defn- unit ^doubles [n i]
  (let [out (double-array n)] (aset out (int i) 1.0) out))

(defn- seen-entropies
  "For every action and member, how unsure it is what the next state will be
  taken for."
  [{:keys [right wrong] :as recognition}
   {:keys [n A to delta ^doubles to-known ^doubles to-unseen ^doubles known ^doubles size] :as net}]
  (let [n (long n) cells (* n (long A))]
    (if (:p recognition)
      (double-array (for [a (range A) i (range n)]
                      (entropy-of (seen-after recognition (advance net a (unit n i))))))
      ;; members never visited from here are all alike, so count them
      (let [wrong (double wrong) more (- (double right) wrong)
            part (fn ^double [^double p] (- (xlogx (+ wrong (* more p)))))
            n-known (long (summed known))
            out (double-array cells)]
        (dotimes [cell cells]
          (let [k (aget to-known cell) u (aget to-unseen cell)
                ^longs to (nth to cell) ^doubles delta (nth delta cell)
                m (alength to)
                shared (fn ^double [^long j] (* (aget size j) (if (pos? (aget known j)) k u)))
                visited (loop [x 0 acc 0.0]
                          (if (< x m)
                            (let [j (aget to x) s (double (shared j))]
                              (recur (inc x) (+ acc (- (double (part (+ s (aget delta x)))) (double (part s))))))
                            acc))
                ;; the last member may stand for many
                unknown (- n n-known)
                last-share (if (pos? unknown) (double (part (* (aget size (dec n)) u))) 0.0)]
            (aset out cell (+ visited last-share
                              (* n-known (double (part k)))
                              (* (Math/max 0 (dec unknown)) (double (part u)))))))
        out))))

(defn- step-costs
  "The part of every step that is the same whatever else the agent believes."
  [prep prefs {:keys [ids A n] :as net} tables opts]
  (let [{:keys [rw cw pw tw]} (math/term-weights opts)
        beta (double (or (:beta opts) math/default-beta))
        ;; ln P(o) of what is preferred, as a distribution
        log-wanted (into {} (map (fn [{:keys [id]}]
                                   (let [logs (mapv #(* beta (double %)) (if (= :flat id) prefs (get prefs id)))
                                         top (double (reduce max logs))
                                         total (+ top (Math/log (reduce + 0.0 (map #(Math/exp (- (double %) top)) logs))))]
                                     [id (mapv #(- (double %) total) logs)])))
                         tables)
        settle (if-let [{:keys [term]} (ext/anti-dwell-plan opts [1.0] [1.0])] (double term) 0.0)
        {:keys [precision potential]} (ext/state-prior-plan opts (:states prep))
        pull (when potential
               (double-array (map #(* (double precision) (double (nth potential %))) ids)))
        pull-sums (when pull (sums-of net pull))
        extra (mapv #(math/step-cost-duration opts %) (range A))]
    (double-array
     (for [a (range A) i (range n)
           :let [s (nth ids i)
                 cell (+ (* (long a) (long n)) (long i))]]
       (+ (* (double cw) (double (:term (nth extra a))))
          (- (* (double tw) (double (get-in prep [:transition-novelty a s] 0.0))))
          (if (zero? settle)
            0.0
            (let [{:keys [to p known unseen]} (get-in prep [:transition-rows a s])
                  k (first (keep-indexed (fn [k j] (when (= j s) k)) to))]
              (* settle (double (cond k (nth p k) (nth (:known? prep) s) known :else unseen)))))
          (if pull (- (expected net a i pull pull-sums)) 0.0)
          (double
           (reduce (fn [acc {:keys [id K weight p novelty]}]
                     (let [K (long K) ^doubles p p
                           wanted (get log-wanted id)
                           good (loop [o 0 u 0.0]
                                  (if (< o K)
                                    (recur (inc o) (+ u (* (aget p (+ (* cell K) o))
                                                           (double (nth wanted o)))))
                                    u))]
                       (- (double acc)
                          (* (double weight)
                             (+ (* (double rw) good)
                                (* (double pw) (double (get-in novelty [a s]))))))))
                   0.0 tables)))))))

(defn- cost-at ^double [{:keys [^doubles cost net]} a ^doubles v]
  (let [n (long (:n net)) base (* (long a) n)]
    (loop [i 0 acc 0.0]
      (if (< i n) (recur (inc i) (+ acc (* (aget v i) (aget cost (+ base i))))) acc))))

(defn- outcome-mass
  "How much of `v` goes with every outcome of one modality."
  ^doubles [{:keys [K ^doubles p]} n a ^doubles v]
  (let [K (long K) n (long n) out (double-array K)]
    (dotimes [i n]
      (let [q (aget v i) row (* (+ (* (long a) n) i) K)]
        (when-not (zero? q)
          (dotimes [o K] (aset out o (+ (aget out o) (* q (aget p (+ row o)))))))))
    out))

(defn- told
  "Expected information about the state the action was taken in, times the mass
  of `v`: from its outcome and from the sensation that follows. Being told
  which way a random action went is not worth anything by itself."
  ^double [{:keys [tables net recognition ^doubles seen-entropy info-weight]} a ^doubles v ^doubles after]
  (let [n (long (:n net)) base (* (long a) n)
        within (fn [^doubles h] (loop [i 0 acc 0.0]
                                  (if (< i n) (recur (inc i) (+ acc (* (aget v i) (aget h (+ base i))))) acc)))
        gain (fn [mass h] (Math/max 0.0 (- (entropy-of mass) (double (within h)))))]
    (* (double info-weight)
       (+ (double (reduce (fn [acc {:keys [weight entropy] :as table}]
                            (+ (double acc)
                               (* (double weight) (double (gain (outcome-mass table n a v) entropy)))))
                          0.0 tables))
          (if recognition (double (gain (seen-after recognition after) seen-entropy)) 0.0)))))

;; ---- values of known states ----

(defn- sweep
  "[V_0 V_1 ... V_steps], and the best action per member for each of them."
  [{:keys [net ^doubles cost ^doubles discount]} steps]
  (let [n (long (:n net)) A (long (:A net))]
    (loop [h 0 tables [(double-array n)]]
      (if (= h (long steps))
        tables
        (let [last-value (peek tables)
              sums (sums-of net last-value)
              value (double-array n)]
          (dotimes [i n]
            (aset value i
                  (double
                   (loop [a 0 best Double/POSITIVE_INFINITY]
                     (if (< a A)
                       (recur (inc a)
                              (Math/min best (+ (aget cost (+ (* a n) i))
                                                (* (aget discount a)
                                                   (expected net a i last-value sums)))))
                       best)))))
          (recur (inc h) (conj tables value)))))))

(defn- dot ^double [^doubles xs ^doubles ys]
  (let [n (alength xs)]
    (loop [i 0 acc 0.0] (if (< i n) (recur (inc i) (+ acc (* (aget xs i) (aget ys i)))) acc))))

;; ---- looking ahead on beliefs ----

(defn- likeliest
  "The biggest parts that make up `:observation-mass` of `total`."
  [{:keys [observation-mass observation-width]} total parts]
  (let [enough (* (double observation-mass) (double total))]
    (loop [[p & more] (sort-by (comp - first) parts) kept [] mass 0.0]
      (if (or (nil? p) (>= mass enough) (>= (count kept) (long observation-width))
              (<= (double (first p)) 0.0))
        kept
        (recur more (conj kept p) (+ mass (double (first p))))))))

(defn- split
  "Tells `parts` apart further by what is observed. `masses` gives how much of
  a part goes with every symbol, `given` the part that goes with one."
  [plan total parts masses given]
  (mapv (fn [[mass v o]] [mass (given v o)])
        (likeliest plan total
                   (for [[_ v] parts, [o mass] (map-indexed vector (masses v))]
                     [mass v o]))))

(defn- after-observing
  "What the agent may believe after action `a`, each as mass over the members,
  and what is left out."
  [{:keys [tables net recognition min-news] :as plan} a ^doubles v ^doubles after]
  (let [n (long (:n net))
        base (* (long a) n)
        total (summed v)
        ;; an observation that says nothing new leaves the belief as it is
        news? (fn [mass ^doubles entropy]
                (< (* (double min-news) total)
                   (- (entropy-of mass)
                      (double (loop [i 0 acc 0.0]
                                (if (< i n) (recur (inc i) (+ acc (* (aget v i) (aget entropy (+ base i))))) acc))))))
        parts (reduce (fn [parts {:keys [K ^doubles p entropy] :as table}]
                        (if (news? (outcome-mass table n a v) entropy)
                          (split plan total parts #(outcome-mass table n a %)
                                 (fn [^doubles v o]
                                   (amap v i out (* (aget v i) (aget p (+ (* (+ base i) (long K)) (long o)))))))
                          parts))
                      [[total v]] tables)
        moved (if (= 1 (count parts))
                [[(first (first parts)) (if (identical? v (second (first parts)))
                                          after
                                          (advance net a (second (first parts))))]]
                (mapv (fn [[mass w]] [mass (advance net a w)]) parts))
        ;; which of several possible next states it is matters, also if that
        ;; says nothing about where the agent was
        parts (if (and recognition (< (double min-news) (/ (entropy-of after) (Math/max total 1e-300))))
                (split plan total moved #(seen-after recognition %) #(taken-for recognition %1 %2))
                moved)
        rest (double-array after)]
    (doseq [[_ ^doubles w] parts]
      (dotimes [i n] (aset rest i (Math/max 0.0 (- (aget rest i) (aget w i))))))
    [(mapv second parts) rest]))

(defn- unaware
  "The value of `v` with `h` steps to go for an agent that learns nothing on
  the first `ahead` of them. Not lower than the exact one."
  ^double [{:keys [net values ^doubles discount] :as plan} ^doubles v h ahead]
  (cond (<= (summed v) 1e-12) 0.0
        (or (zero? (long ahead)) (zero? (long h))) (dot v (nth values h))
        :else (reduce (fn [best a]
                        (Math/min (double best)
                                  (+ (cost-at plan a v)
                                     (* (aget discount a)
                                        (double (unaware plan (advance net a v) (dec (long h))
                                                         (dec (long ahead))))))))
                      Double/POSITIVE_INFINITY (range (:A net)))))

(defn- sure? [{:keys [certain]} ^doubles v]
  (let [enough (* (double certain) (summed v)) n (alength v)]
    (loop [i 0] (cond (= i n) false (> (aget v i) enough) true :else (recur (inc i))))))

(declare aware)

(defn- onward
  "What comes after action `a` in belief `v`, `h` steps being left then."
  ^double [plan a ^doubles v ^doubles after h ahead]
  (if (zero? (long h))
    0.0
    (let [[parts rest] (after-observing plan a v after)]
      (reduce (fn [acc part] (+ (double acc) (double (aware plan part h ahead))))
              (double (unaware plan rest h ahead)) parts))))

(defn- aware
  "The value of `v` with `h` steps to go, the first `ahead` of them planned on
  what will be seen."
  ^double [{:keys [net values ^doubles discount] :as plan} ^doubles v h ahead]
  (if (or (zero? (long ahead)) (zero? (long h)) (sure? plan v))
    (dot v (nth values h))
    (reduce (fn [best a]
              (let [after (advance net a v)]
                (Math/min (double best)
                          (+ (- (cost-at plan a v) (told plan a v after))
                             (* (aget discount a)
                                (double (onward plan a v after (dec (long h)) (dec (long ahead)))))))))
            Double/POSITIVE_INFINITY (range (:A net)))))

(defn- setting [opts k valid?]
  (let [x (get opts k (get defaults k))]
    (when-not (valid? x)
      (throw (ex-info (str "EFE " k " is not valid") {:error :invalid-efe-input k x})))
    x))

(defn make-plan
  "Everything needed to value actions from `belief`, with `horizon` steps in
  all. `prefs` must not depend on what happens on the way."
  [prep prefs belief {:keys [horizon gamma] :as opts}]
  (let [who (members prep belief (:potential (ext/state-prior-plan opts (:states prep))))
        net (transitions prep who)
        tables (mapv #(assoc % :entropy (row-entropies %)) (outcome-tables prep net opts))
        {:keys [iw]} (math/term-weights opts)
        recognition (recognition-table (:recognition opts) net)
        A (:A net)
        base {:net net :tables tables :info-weight iw :recognition recognition
              :belief (:belief who) :horizon horizon
              :look-ahead (setting opts :look-ahead #(and (integer? %) (<= 0 (long %))))
              :observation-mass (setting opts :observation-mass #(and (number? %) (< 0.0 (double %) 1.0000001)))
              :observation-width (setting opts :observation-width #(and (integer? %) (pos? (long %))))
              :min-news (setting opts :min-news #(and (number? %) (<= 0.0 (double %))))
              :certain (setting opts :certain #(and (number? %) (< 0.0 (double %))))
              :cost (step-costs prep prefs net tables opts)
              :discount (double-array (for [a (range A)]
                                        (or (get-in (math/step-cost-duration opts a) [:dp :duration-discount])
                                            gamma)))}
        plan (cond-> base
               recognition
               (assoc :seen-entropy
                      (seen-entropies recognition net)))]
    (assoc plan :values (sweep plan (dec (long horizon))))))

(defn after-action
  "What a plan says about taking action `a` now: `:told`, what the sensation
  that follows is worth for knowing where it was taken, and `:ahead`, the
  expected free energy of all that comes after."
  [{:keys [belief horizon look-ahead recognition] :as plan} a]
  (let [after (advance (:net plan) a belief)]
    {:told (if recognition (told (assoc plan :tables []) a belief after) 0.0)
     :ahead (onward plan a belief after (dec (long horizon)) look-ahead)}))

(defn size
  "How many steps the values took."
  [{:keys [net horizon]}]
  (* (long (:n net)) (long (:A net)) (dec (long horizon))))
