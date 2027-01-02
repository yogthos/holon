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
  plans as if it was.

  What there is to learn about the table itself gets less with every try. The
  first step is known, so whatever it tries has been tried in all that follows.
  A table does not know which way led to a state, and so not what was tried
  after the first step. So each step may claim what it teaches or leave that to
  a later one, and the k-th claim of a way counts as if the same had been tried
  in each one before. For an agent that knows its state that is never more than
  there is to learn. It is right for a way that comes back to one place, and too
  little for the second of two that nobody knows."
  (:require [holon.agent.efe-extensions :as ext]
            [holon.agent.efe-math :as math]
            [holon.free-energy :as fe]))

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
     :states (cond-> (mapv vector named) (seq unused) (conj (vec unused)))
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
  "Every modality as {:K :weight :p :lessons}, `:p` being [action member outcome]
  and `:weight` that of what is wished for."
  [prep {:keys [ids A]} opts]
  (let [table (fn [rows] (double-array (for [a (range A) s ids p (get-in rows [a s])] p)))]
    (if (math/factored-prep? prep)
      (let [weights (math/modality-weights prep opts)]
        (vec (for [{:keys [id K]} (:modalities prep)]
               {:id id :K (long K) :weight (double (get weights id))
                :p (table (get-in prep [:modality-outcome-likelihoods id]))
                :lessons (get-in prep [:outcome-lessons id])})))
      [{:id :flat :K (long (:outcomes prep)) :weight 1.0
        :p (table (:outcome-likelihoods prep)) :lessons (:outcome-lessons prep)}])))

(defn- row-entropies [{:keys [K ^doubles p]}]
  (let [K (long K)]
    (double-array (for [c (range (quot (alength p) K))]
                    (loop [o 0 h 0.0]
                      (if (< o K) (recur (inc o) (- h (xlogx (aget p (+ (* (long c) K) o))))) h))))))

(defn- recognition-table
  "P(taken for member k | in member i). `recognition` is how often a state is
  recognized, any other being as likely a mistake, or rows [state][state]. Then
  the one that stands for many is taken for any of them, whichever of them it is.
  nil if the agent will not be told anything about where it is."
  [recognition {:keys [states]} {:keys [n]}]
  (cond (nil? recognition) nil
        (number? recognition) (let [r (if (= 1 n) 1.0 (double recognition))]
                                {:right r :wrong (/ (- 1.0 r) (Math/max 1.0 (double (dec (long n)))))})
        :else {:p (double-array (for [from states to states]
                                  (/ (double (reduce + 0.0 (for [i from k to] (get-in recognition [i k]))))
                                     (count from))))}))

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
  "The part of every step that is the same whatever else the agent believes and
  has learned on the way."
  [prep prefs {:keys [ids A n] :as net} tables opts]
  (let [{:keys [rw cw]} (math/term-weights opts)
        beta (double (or (:beta opts) math/default-beta))
        ;; ln P(o) of what is preferred, as a distribution
        log-wanted (into {} (map (fn [{:keys [id]}]
                                   [id (fe/log-belief (mapv #(* beta (double %)) (if (= :flat id) prefs (get prefs id))))]))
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
          (if (zero? settle)
            0.0
            (let [{:keys [to p known unseen]} (get-in prep [:transition-rows a s])
                  k (first (keep-indexed (fn [k j] (when (= j s) k)) to))]
              (* settle (double (cond k (nth p k) (nth (:known? prep) s) known :else unseen)))))
          (if pull (- (expected net a i pull pull-sums)) 0.0)
          (double
           (reduce (fn [acc {:keys [id K weight p]}]
                     (let [K (long K) ^doubles p p
                           wanted (get log-wanted id)
                           good (loop [o 0 u 0.0]
                                  (if (< o K)
                                    (recur (inc o) (+ u (* (aget p (+ (* cell K) o))
                                                           (double (nth wanted o)))))
                                    u))]
                       (- (double acc) (* (double weight) (double rw) good))))
                   0.0 tables)))))))

(defn- first-lessons
  "What every action teaches in every member at its first try, at its second, and so
  on, as far as a plan of `horizon` steps can tell them apart. Nothing if learning
  counts for nothing."
  [prep {:keys [ids A]} tables {:keys [horizon] :as opts}]
  (let [{:keys [pw tw]} (math/term-weights opts)
        by-try (fn [weight table a s tries] (* (double weight) (double (get-in table [a s tries]))))]
    (when (or (pos? (double pw)) (pos? (double tw)))
      (mapv (fn [tries]
              (double-array (for [a (range A) s ids]
                              (reduce (fn [acc {:keys [lessons]}] (+ (double acc) (double (by-try pw lessons a s tries))))
                                      (by-try tw (:transition-lessons prep) a s tries) tables))))
            (range (min (long horizon) (long math/most-lessons)))))))

(defn- over
  "What `cells`, numbers by action and member, come to for action `a` in `v`."
  ^double [{:keys [n]} ^doubles cells a ^doubles v]
  (let [n (long n) base (* (long a) n)]
    (loop [i 0 acc 0.0]
      (if (< i n) (recur (inc i) (+ acc (* (aget v i) (aget cells (+ base i))))) acc))))

(defn- outcome-mass
  "How much of `v` goes with every outcome of one modality."
  ^doubles [{:keys [K ^doubles p]} n a ^doubles v]
  (let [K (long K) n (long n) out (double-array K)]
    (dotimes [i n]
      (let [q (aget v i) row (* (+ (* (long a) n) i) K)]
        (when-not (zero? q)
          (dotimes [o K] (aset out o (+ (aget out o) (* q (aget p (+ row o)))))))))
    out))

;; ---- values of known states ----

(defn- levels
  "How many different numbers of lessons there may have been claimed since the first
  step with `h` steps to go."
  ^long [{:keys [lessons horizon]} h]
  (min (inc (count lessons)) (- (long horizon) (long h))))

(defn- claiming
  "The better of claiming a `lesson`, after which `claimed` is to come, and leaving
  it to a later step, after which `waiting` is."
  ^double [waiting claimed lesson]
  (Math/min (double waiting) (- (double claimed) (double lesson))))

(defn- choosing-too
  "Lets every member of `value` choose action `a` as well, for one number of lessons
  claimed before. No `lesson` is left if all of them were."
  [{:keys [net ^doubles cost]} a ^doubles value ^doubles waiting ^doubles claimed ^doubles lesson]
  (let [n (alength value) base (* (long a) (long (:n net)))]
    (dotimes [i n]
      (let [cell (+ base i)]
        (aset value i (Math/min (aget value i)
                                (+ (aget cost cell)
                                   (claiming (aget waiting i) (aget claimed i) (if lesson (aget lesson cell) 0.0)))))))))

(defn- one-step-more
  "The values with one more step to go than those of `later`."
  [{:keys [net lessons ^doubles discount] :as plan} later claims]
  (let [n (long (:n net))
        sums (mapv #(sums-of net %) later)
        values (vec (repeatedly claims #(double-array n Double/POSITIVE_INFINITY)))
        after (fn [a value sums]
                (let [out (double-array n)]
                  (dotimes [i n] (aset out i (* (aget discount a) (expected net a i value sums))))
                  out))]
    (dotimes [a (:A net)]
      (let [onward (mapv #(after a %1 %2) later sums)]
        (dotimes [k claims]
          (choosing-too plan a (nth values k) (nth onward k) (nth onward (inc k) (nth onward k)) (get lessons k)))))
    values))

(defn- sweep
  "[V_0 V_1 ... V_steps], each by the number of lessons claimed before. That is at
  most as many numbers as `math/most-lessons`, so a step costs states x actions times
  that, whatever was done before."
  [{:keys [net] :as plan} steps]
  (reduce (fn [tables h] (conj tables (one-step-more plan (peek tables) (levels plan (inc (long h))))))
          [(vec (repeat (levels plan 0) (double-array (long (:n net)))))]
          (range steps)))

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

(defn- gain
  "What one more thing that is seen after action `a` tells about the state it was
  taken in, times the mass of `v`. `masses` is how much of `v` goes with all that it
  may be, `unsure` how open it is if the state is known. Being told which way a
  random action went is not worth anything by itself."
  ^double [net ^doubles masses unsure a v]
  (Math/max 0.0 (- (entropy-of masses) (over net unsure a v))))

(defn- sure? [{:keys [certain]} ^doubles v]
  (let [enough (* (double certain) (summed v)) n (alength v)]
    (loop [i 0] (cond (= i n) false (> (aget v i) enough) true :else (recur (inc i))))))

(defn- by-outcome
  "What the outcome of action `a` tells about the state it was taken in, times the
  mass of `v`, and `v` by what it may be, as [nats [[mass part] ..]]. A modality
  counts for what those before it have not told, so all together never tell more than
  there is to know. What is no news, or left out, tells nothing, nor does anything
  once the agent is sure."
  [{:keys [tables net min-news] :as plan} a ^doubles v]
  (let [n (long (:n net))
        base (* (long a) n)
        total (summed v)]
    (loop [[{:keys [K ^doubles p entropy] :as table} & more] tables
           nats 0.0 open [[total v]] settled []]
      (if (or (nil? table) (empty? open))
        [nats (into settled open)]
        (let [masses #(outcome-mass table n a %)
              news (double (reduce (fn [acc [_ w]] (+ (double acc) (gain net (masses w) entropy a w))) 0.0 open))]
          (if (< (* (double min-news) total) news)
            (let [parts (split plan total open masses
                               (fn [^doubles v o]
                                 (amap v i out (* (aget v i) (aget p (+ (* (+ base i) (long K)) (long o)))))))
                  {open false, sure true} (group-by #(sure? plan (second %)) parts)]
              (recur more (+ nats news) (vec open) (into settled sure)))
            (recur more nats open settled)))))))

(defn- telling
  "What is seen after action `a` in `v`, which takes it to `after`. `:outcome` and
  `:sensation` are what these two tell, the second beyond the first. `:parts` are
  what the agent may believe after the outcome, as [mass part-after], the latter
  delayed."
  [{:keys [net recognition seen-entropy info-weight] :as plan} a v after]
  (let [[nats parts] (by-outcome plan a v)
        parts (mapv (fn [[mass w]] [mass (if (identical? v w) (delay after) (delay (advance net a w))) w]) parts)
        sensed (fn [acc [_ moved w]]
                 (if (sure? plan w) acc (+ (double acc) (gain net (seen-after recognition @moved) seen-entropy a w))))]
    {:outcome (* (double info-weight) (double nats))
     :sensation (if recognition (* (double info-weight) (double (reduce sensed 0.0 parts))) 0.0)
     :parts parts}))

(defn- by-sensation
  "What the agent may believe once it has been told all, each as mass over the
  members, and what is left out."
  [{:keys [recognition min-news] :as plan} parts ^doubles after]
  (let [total (summed after)
        parts (mapv (fn [[mass moved]] [mass @moved]) parts)
        ;; which of several possible next states it is matters, also if that
        ;; says nothing about where the agent was
        parts (if (and recognition (< (double min-news) (/ (entropy-of after) (Math/max total 1e-300))))
                (split plan total parts #(seen-after recognition %) #(taken-for recognition %1 %2))
                parts)
        rest (double-array after)]
    (doseq [[_ ^doubles w] parts]
      (dotimes [i (alength rest)] (aset rest i (Math/max 0.0 (- (aget rest i) (aget w i))))))
    [(mapv second parts) rest]))

;; What follows gives a value for each number of lessons claimed before, as the
;; tables do.

(defn- known
  "The value of `v` with `h` steps to go if the state will be known."
  [{:keys [values]} v h]
  (mapv #(dot v %) (nth values h)))

(defn- best-of
  "The value of `v` with `h` steps to go. `now` is what an action costs there and
  `later` what comes after it."
  [{:keys [net lessons ^doubles discount] :as plan} v h now later]
  (apply mapv min
         (for [a (range (:A net))
               :let [now (double (now a))
                     onward (mapv #(* (aget discount a) (double %)) (later a))
                     taught (mapv #(over net % a v) lessons)]]
           (mapv #(+ now (claiming (nth onward %) (nth onward (inc %) (nth onward %)) (get taught % 0.0)))
                 (range (levels plan h))))))

(defn- unaware
  "The value of `v` with `h` steps to go for an agent that learns nothing about its
  state on the first `ahead` of them. Not lower than the exact one."
  [{:keys [net cost] :as plan} v h ahead]
  (if (or (zero? (long ahead)) (zero? (long h)) (<= (summed v) 1e-12))
    (known plan v h)
    (best-of plan v h #(over net cost % v)
             #(unaware plan (advance net % v) (dec (long h)) (dec (long ahead))))))

(declare aware)

(defn- onward
  "What comes after an action that took the agent to `after`, by the `parts` it may
  tell apart by its outcome. `h` steps are left then."
  [plan parts after h ahead]
  (if (or (zero? (long h)) (zero? (long ahead)))
    (known plan after h)
    (let [[parts rest] (by-sensation plan parts after)]
      (apply mapv + (unaware plan rest h ahead) (map #(aware plan % h ahead) parts)))))

(defn- aware
  "The value of `v` with `h` steps to go, the first `ahead` of them planned on
  what will be seen."
  [{:keys [net cost] :as plan} v h ahead]
  (if (or (zero? (long ahead)) (zero? (long h)) (sure? plan v))
    (known plan v h)
    (let [after (mapv #(advance net % v) (range (:A net)))
          told (mapv #(telling plan % v (nth after %)) (range (:A net)))]
      (best-of plan v h
               #(- (over net cost % v) (double (:outcome (nth told %))) (double (:sensation (nth told %))))
               #(onward plan (:parts (nth told %)) (nth after %) (dec (long h)) (dec (long ahead)))))))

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
        recognition (recognition-table (:recognition opts) who net)
        tells (if (math/fallback-step? (:observations prep) opts) 0.0 1.0)
        A (:A net)
        base {:net net :tables tables :recognition recognition
              :tells tells :info-weight (* tells (double iw))
              :belief (:belief who) :horizon horizon
              :look-ahead (setting opts :look-ahead #(and (integer? %) (<= 0 (long %))))
              :observation-mass (setting opts :observation-mass #(and (number? %) (< 0.0 (double %) 1.0000001)))
              :observation-width (setting opts :observation-width #(and (integer? %) (pos? (long %))))
              :min-news (setting opts :min-news #(and (number? %) (<= 0.0 (double %))))
              :certain (setting opts :certain #(and (number? %) (< 0.0 (double %))))
              :cost (step-costs prep prefs net tables opts)
              :lessons (first-lessons prep net tables opts)
              :discount (double-array (for [a (range A)]
                                        (or (get-in (math/step-cost-duration opts a) [:dp :duration-discount])
                                            gamma)))}
        plan (cond-> base
               recognition
               (assoc :seen-entropy
                      (seen-entropies recognition net)))]
    (cond-> plan
      (empty? (:lessons plan)) (assoc :values (sweep plan (dec (long horizon)))))))

(defn- having-tried
  "`plan` for all that comes after its first action `a`, which has been tried in
  every state as likely as the agent was there."
  [{:keys [net lessons ^doubles belief horizon] :as plan} a]
  (if (empty? lessons)
    plan
    (let [n (long (:n net)) base (* (long a) n) ^doubles size (:size net)
          left (mapv (fn [^doubles now ^doubles then]
                       (let [out (aclone now)]
                         (dotimes [i n]
                           (let [p (/ (aget belief i) (aget size i)) cell (+ base i)]
                             (aset out cell (+ (* (- 1.0 p) (aget now cell)) (* p (aget then cell))))))
                         out))
                     lessons (rest lessons))
          plan (assoc plan :lessons left)]
      (assoc plan :values (sweep plan (dec (long horizon)))))))

(defn after-action
  "What a plan says about taking action `a` now: `:told`, the nats that the
  sensation that follows tells about where it was taken beyond the outcome, and
  `:ahead`, the expected free energy of all that comes after. As many combinations
  of outcomes count as in `efe-math/told-by`."
  [{:keys [net belief horizon look-ahead tells] :as plan} a]
  (let [plan (having-tried plan a)
        after (advance net a belief)]
    {:told (:sensation (telling (assoc plan :info-weight tells :min-news 0.0 :certain 1.0 :observation-mass 1.0
                                       :observation-width math/together)
                                a belief after))
     :ahead (first (onward plan (:parts (telling plan a belief after)) after (dec (long horizon)) look-ahead))}))

(defn size
  "How many steps there are values for."
  [{:keys [net horizon]}]
  (* (long (:n net)) (long (:A net)) (dec (long horizon))))
