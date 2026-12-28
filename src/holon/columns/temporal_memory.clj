(ns holon.columns.temporal-memory
  "Apical-tiebreak temporal memory, ported from htmresearch (Numenta,
  AGPL-3.0): htmresearch/algorithms/apical_tiebreak_temporal_memory.py.

  Two entry points, matching the Python classes:

  - `pair-memory`: ApicalTiebreakPairMemory. Basal and apical inputs are
    external bit sets; `compute` depolarizes from them, then activates the
    given columns and learns.
  - `sequence-memory`: ApicalTiebreakSequenceMemory. Basal input is the
    layer's own previous active cells; `compute` activates from the previous
    timestep's predictions, then depolarizes from the new active cells and the
    current apical input. `get-predicted-cells` is the prediction the model
    made for the current input (the previous timestep's prediction);
    `get-next-predicted-cells` is the prediction for the next input.

  Learning is the local Hebbian rule: active synapses on learning segments are
  reinforced, inactive ones depressed, matching segments in bursting columns
  are learned on, cells with the fewest segments are selected for new
  segments, and incorrect predictions are punished by
  `basal/predicted-segment-decrement`. Dead cells (fault injection via
  `kill-cells!`) lose their segments and take no part in activation or
  learning. TM and connection values are handles to mutable arrays (single
  owner, not snapshots): a learning compute/compute-pair or kill-cells!
  invalidates older TM handles; reset and inference-only compute may share
  the generation cell. Using a stale handle throws ex-info instead of walking
  corrupted connection arrays; a learning call hands the returned TM a fresh
  cell."
  (:require [holon.arrays :as arrays]
            [holon.columns.connections :as conn]
            [holon.rng :as rng]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(def ^:dynamic *perm-scale* 1.0)
(def ^:dynamic *grow?* true)
(def ^:dynamic *create-new-segments?* true)

(def default-params
  {:column-count 2048
   :basal-input-size 0
   :apical-input-size 0
   :cells-per-column 32
   :activation-threshold 13
   :apical-activation-threshold 3
   :reduced-basal-threshold 10
   :initial-permanence 0.21
   :connected-permanence 0.50
   :min-threshold 10
   :apical-min-threshold 2
   :sample-size 20
   :permanence-increment 0.1
   :permanence-decrement 0.1
   :basal-predicted-segment-decrement 0.01
   :apical-predicted-segment-decrement 0.01
   :max-synapses-per-segment 64
   :max-segments-per-cell 64
   :action-input-size 0
   :seed 42
   :use-apical-tiebreak true
   :use-apical-modulation-basal-threshold true
   :mode :pair})

(defn- empty-activity
  []
  {:active-cells (long-array 0)
   :winner-cells (long-array 0)
   :predicted-cells (long-array 0)
   :predicted-active-cells (long-array 0)
   :active-basal-segments (long-array 0)
   :active-apical-segments (long-array 0)
   :matching-basal-segments (long-array 0)
   :matching-apical-segments (long-array 0)
   :basal-potential-overlaps (long-array 0)
   :basal-action-overlaps (long-array 0)
   :apical-potential-overlaps (long-array 0)})

(defn- validate-threshold-params! [p]
  (doseq [k [:apical-activation-threshold :apical-min-threshold]]
    (let [v (get p k)]
      (when-not (and (integer? v) (not (neg? (long v))))
        (throw (ex-info (str "TM " k " must be a non-negative integer")
                        {k v})))))
  p)

(defn- init-tm [mode opts]
  (let [action-size (long (or (:action-input-size opts) 0))
        _ (when-not (and (integer? (:action-input-size opts 0)) (>= action-size 0))
            (throw (ex-info "TM :action-input-size must be a non-negative integer"
                            {:action-input-size (:action-input-size opts)})))
        p (merge default-params
                 {:mode mode}
                 (when (= mode :sequence)
                   {:basal-input-size nil})
                 opts
                 {:action-input-size action-size})
        cc (long (:column-count p))
        cpc (long (:cells-per-column p))
        sensory-basal (if (= mode :sequence)
                        (* cc cpc)
                        (long (or (:basal-input-size p) 0)))
        basal-size (+ sensory-basal action-size)
        p (assoc p :sensory-basal-input-size sensory-basal
                 :basal-input-size basal-size
                 :apical-input-size (long (or (:apical-input-size p) 0)))
        _ (validate-threshold-params! p)
        tm (merge
            {:params p
             :rng (rng/make-rng (:seed p))
             :basal (conn/empty-connections (* cc cpc) basal-size)
             :apical (conn/empty-connections (* cc cpc) (long (or (:apical-input-size p) 0)))
             :dead #{}
             :dead-sorted (long-array 0)
             :zombie-permutation nil
             :lru-step 0
             :prev-action-input (long-array 0)
             ;; generation cell: 1 while this handle shares the current
             ;; connection arrays, set to 0 when a mutating call allocates a
             ;; fresh cell for its returned TM. Checked once at entry.
             :gen-cell (long-array [1])}
            (empty-activity))]
    (if (= mode :sequence)
      (assoc tm
             :prev-predicted-cells (long-array 0)
             :prev-apical-input (long-array 0)
             :prev-apical-growth-candidates (long-array 0))
      tm)))

(defn pair-memory
  "An ApicalTiebreakPairMemory with the given parameter overrides. Set
  :action-input-size > 0 and use compute-pair-action for action-conditioned
  basal context; defaults include gentle predicted-segment decrement, a
  bounded max-synapses-per-segment (64) and per-cell max-segments-per-cell
  LRU cap (64)."
  ([] (pair-memory {}))
  ([opts] (init-tm :pair opts)))

(defn sequence-memory
  "An ApicalTiebreakSequenceMemory with the given parameter overrides.
  Basal input size is column-count * cells-per-column, plus
  :action-input-size when motor efference-copy conditioning is enabled (use
  compute-action with :action-sdr)."
  ([] (sequence-memory {}))
  ([opts] (init-tm :sequence opts)))

(defn check-gen!
  "One array read: reject a TM handle invalidated by a mutating call. The TM
  if it is still good."
  [tm]
  (when-let [^longs c (:gen-cell tm)]
    (when (zero? (aget c 0))
      (throw (ex-info "stale TM handle: a previous learning compute or kill-cells! mutated this model; use the returned TM"
                      {:stale true}))))
  tm)

(defn- fresh-gen [tm]
  (assoc tm :gen-cell (long-array [1])))

(defn- invalidate-gen! [tm]
  (when-let [^longs c (:gen-cell tm)]
    (aset c 0 0))
  tm)

(defn reset
  "Clear all cell and segment activity (learned connections stay). Keeps the
  shared generation cell: the old and reset handles stay valid together until
  a learn call mutates connections and invalidates them in favor of its newly
  returned handle."
  [tm]
  (check-gen! tm)
  (if (= :sequence (get-in tm [:params :mode]))
    (merge tm
           (empty-activity)
           {:prev-predicted-cells (long-array 0)
            :prev-action-input (long-array 0)
            :prev-apical-input (long-array 0)
            :prev-apical-growth-candidates (long-array 0)})
    (merge tm (empty-activity) {:prev-action-input (long-array 0)})))

;; --- helpers --------------------------------------------------------------------------------

(def ^:private long-array-class (Class/forName "[J"))
(def ^:private empty-longs (long-array 0))

(defn- sorted-unique-longs
  "A sorted long-array of distinct bit indices. A long-array argument is
  assumed already sorted and unique and returned as is."
  ^longs [xs]
  (cond
    (instance? long-array-class xs) xs
    (nil? xs) empty-longs
    :else
    (let [v (long-array (mapv long xs))
          n (alength v)]
      (if (zero? n)
        empty-longs
        (do
          (java.util.Arrays/sort v)
          (let [out (long-array n)]
            (loop [i 0 k 0]
              (if (< i n)
                (let [x (aget v i)]
                  (if (and (pos? k) (= x (aget out (dec k))))
                    (recur (inc i) k)
                    (do (aset out k x)
                        (recur (inc i) (inc k)))))
                (java.util.Arrays/copyOf out (int k))))))))))

(defn- as-arr ^longs [xs]
  (if (instance? long-array-class xs) xs (sorted-unique-longs xs)))

(defn- sorted-unique-arr? [^longs a]
  (let [n (alength a)]
    (loop [i 1]
      (if (< i n)
        (if (<= (aget a i) (aget a (dec i))) false (recur (inc i)))
        true))))

(defn- normalize-sorted-unique ^longs [xs]
  (if (instance? long-array-class xs)
    (let [^longs a xs]
      (if (sorted-unique-arr? a)
        a
        (let [n (alength a)
              copy (java.util.Arrays/copyOf a (int n))]
          (conn/sort-longs! copy n)
          (let [out (long-array n)]
            (loop [i 0 k 0]
              (if (< i n)
                (let [v (aget copy i)]
                  (if (and (pos? k) (= v (aget out (dec k))))
                    (recur (inc i) k)
                    (do (aset out k v) (recur (inc i) (inc k)))))
                (java.util.Arrays/copyOf out (int k))))))))
    (sorted-unique-longs xs)))

(defn- param
  ([tm k] (get-in tm [:params k]))
  ([tm k default] (get-in tm [:params k] default)))

(defn- normalize-action-input
  ^longs [tm action-sdr]
  (let [n (long (param tm :action-input-size))
        bits (if (nil? action-sdr)
               empty-longs
               (normalize-sorted-unique action-sdr))]
    (when-not (every? #(and (>= (long %) 0) (< (long %) n)) bits)
      (throw (ex-info "TM action SDR bit out of bounds"
                      {:action-input-size n :action-sdr (vec bits)})))
    bits))

(defn- sort-longs-array
  ^longs [^longs a]
  (let [v (vec a)
        n (alength a)]
    (if (zero? n)
      empty-longs
      (sorted-unique-longs v))))

(defn- merge-basal-context
  ^longs [tm context action-bits]
  (let [^longs ctx (as-arr context)
        ^longs act (normalize-sorted-unique action-bits)
        na (alength act)]
    (if (zero? na)
      ctx
      (let [offset (long (param tm :sensory-basal-input-size))
            n1 (alength ctx)
            out (long-array (+ n1 na))]
        (System/arraycopy ctx 0 out 0 n1)
        (dotimes [i na] (aset out (+ n1 i) (+ offset (aget act i))))
        (sort-longs-array out)))))

(defn- touch-used-segments [tm ^long step]
  (let [bs (vec (concat (seq (:active-basal-segments tm))
                        (seq (:matching-basal-segments tm))))
        as (vec (concat (seq (:active-apical-segments tm))
                        (seq (:matching-apical-segments tm))))]
    (-> tm
        (update :basal conn/touch-segments! bs step)
        (update :apical conn/touch-segments! as step))))

(defn- asize ^long [^longs a] (alength a))
(defn- agetl ^long [^longs a ^long i] (aget a i))

(defn- live-cells-in-columns
  "All cells in `columns`, excluding dead cells, sorted."
  ^longs [tm columns]
  (let [cpc (long (param tm :cells-per-column))
        ^longs cols (as-arr columns)
        ^longs dead (if-let [d (:dead-sorted tm)] d empty-longs)
        nd (alength dead)
        ncols (alength cols)
        out (long-array (* ncols cpc))
        k (loop [ci 0 k 0]
            (if (< ci ncols)
              (let [base (* (aget cols ci) cpc)
                    k (loop [i 0 d (if (zero? nd) 0 (arrays/lower-bound dead nd base)) k k]
                        (if (< i cpc)
                          (let [cell (+ base i)
                                next-d (loop [d d]
                                         (if (and (< d nd) (< (aget dead d) cell))
                                           (recur (inc d))
                                           d))]
                            (if (and (< next-d nd) (= (aget dead next-d) cell))
                              (recur (inc i) next-d k)
                              (do (aset out k cell)
                                  (recur (inc i) next-d (inc k)))))
                          k))]
                (recur (inc ci) k))
              k))]
    (if (= k (alength out))
      out
      (java.util.Arrays/copyOf out (int k)))))

(defn- sorted-intersection ^longs [^longs a ^longs b]
  (let [na (alength a) nb (alength b)
        out (long-array (min na nb))
        k (loop [i 0 j 0 k 0]
            (if (and (< i na) (< j nb))
              (let [x (aget a i) y (aget b j)]
                (cond
                  (< x y) (recur (inc i) j k)
                  (> x y) (recur i (inc j) k)
                  :else (if (and (pos? k) (= x (aget out (dec k))))
                          (recur (inc i) (inc j) k)
                          (do (aset out k x) (recur (inc i) (inc j) (inc k))))))
              k))]
    (if (= k (alength out)) out (java.util.Arrays/copyOf out (int k)))))

(defn- sorted-difference ^longs [^longs a ^longs b]
  (let [na (alength a) nb (alength b)
        out (long-array na)
        k (loop [i 0 j 0 k 0]
            (if (< i na)
              (let [x (aget a i)]
                (if (< j nb)
                  (let [y (aget b j)]
                    (cond
                      (< y x) (recur i (inc j) k)
                      (= y x) (recur (inc i) (inc j) k)
                      :else (if (and (pos? k) (= x (aget out (dec k))))
                              (recur (inc i) j k)
                              (do (aset out k x) (recur (inc i) j (inc k))))))
                  (if (and (pos? k) (= x (aget out (dec k))))
                    (recur (inc i) j k)
                    (do (aset out k x) (recur (inc i) j (inc k))))))
              k))]
    (if (= k (alength out)) out (java.util.Arrays/copyOf out (int k)))))

(defn- indices-of-cells
  "Segment ids from `seg-ids` whose cell is in cell set."
  ^longs [conn seg-ids cells]
  (conn/filter-segments-by-cell conn seg-ids cells))

;; --- depolarize -----------------------------------------------------------------------------

(defn- merge-sorted-unique ^longs [^longs a ^longs b]
  (let [na (alength a) nb (alength b) out (long-array (+ na nb))
        k (loop [i 0 j 0 k 0]
            (if (and (< i na) (< j nb))
              (let [x (aget a i) y (aget b j)]
                (cond (< x y) (do (aset out k x) (recur (inc i) j (inc k)))
                      (> x y) (do (aset out k y) (recur i (inc j) (inc k)))
                      :else (do (aset out k x) (recur (inc i) (inc j) (inc k)))))
              (loop [i i j j k k]
                (if (< i na)
                  (do (aset out k (aget a i)) (recur (inc i) j (inc k)))
                  (if (< j nb)
                    (do (aset out k (aget b j)) (recur i (inc j) (inc k)))
                    k)))))]
    (if (= k (+ na nb)) out (java.util.Arrays/copyOf out (int k)))))

(defn- predicted-in-active-columns
  "Sorted predicted cells whose column is in the sorted active-cols array."
  ^longs [^longs predicted ^longs active-cols ^long cpc]
  (let [np (alength predicted)
        na (alength active-cols)]
    (if (or (zero? np) (zero? na))
      empty-longs
      (native ^:hold-gc [^longs predicted ^longs active-cols ^long cpc]
        (let [np (alength predicted)
              na (alength active-cols)
              cnt (loop [i 0 j 0 c 0]
                    (if (< i np)
                      (let [pcol (quot (aget predicted i) cpc)
                            j (loop [j j]
                                (if (and (< j na) (< (aget active-cols j) pcol))
                                  (recur (inc j))
                                  j))]
                        (if (and (< j na) (= (aget active-cols j) pcol))
                          (recur (inc i) j (inc c))
                          (recur (inc i) j c)))
                      c))]
          (if (zero? cnt)
            (long-array 0)
            (let [out (long-array cnt)]
              (loop [i 0 j 0 w 0]
                (if (< i np)
                  (let [cell (aget predicted i)
                        pcol (quot cell cpc)
                        j (loop [j j]
                            (if (and (< j na) (< (aget active-cols j) pcol))
                              (recur (inc j))
                              j))]
                    (if (and (< j na) (= (aget active-cols j) pcol))
                      (do (aset out w cell)
                          (recur (inc i) j (inc w)))
                      (recur (inc i) j w)))
                  out)))))))))

(defn- active-columns-without-prediction
  "Sorted active columns that have no predicted cell, via a linear merge."
  ^longs [^longs active-cols ^longs predicted ^long cpc]
  (let [na (alength active-cols)
        np (alength predicted)]
    (if (zero? na)
      empty-longs
      (native ^:hold-gc [^longs active-cols ^longs predicted ^long cpc]
        (let [na (alength active-cols)
              np (alength predicted)
              cnt (loop [i 0 p 0 c 0]
                    (if (< i na)
                      (let [col (aget active-cols i)
                            p2 (loop [p p]
                                 (if (and (< p np) (< (quot (aget predicted p) cpc) col))
                                   (recur (inc p))
                                   p))]
                        (if (and (< p2 np) (= (quot (aget predicted p2) cpc) col))
                          (recur (inc i) p2 c)
                          (recur (inc i) p2 (inc c))))
                      c))]
          (if (zero? cnt)
            (long-array 0)
            (let [out (long-array cnt)]
              (loop [i 0 p 0 w 0]
                (if (< i na)
                  (let [col (aget active-cols i)
                        p2 (loop [p p]
                             (if (and (< p np) (< (quot (aget predicted p) cpc) col))
                               (recur (inc p))
                               p))]
                    (if (and (< p2 np) (= (quot (aget predicted p2) cpc) col))
                      (recur (inc i) p2 w)
                      (do (aset out w col)
                          (recur (inc i) p2 (inc w)))))
                  out)))))))))

(defn- filter-cells-in-columns
  "Sorted cells whose column is present in the sorted unique `cols` array."
  ^longs [^longs cells ^longs cols ^long cpc]
  (let [nc (alength cells)
        nk (alength cols)]
    (if (or (zero? nc) (zero? nk))
      empty-longs
      (native ^:hold-gc [^longs cells ^longs cols ^long cpc]
        (let [nc (alength cells)
              nk (alength cols)
              cnt (loop [i 0 j 0 c 0]
                    (if (< i nc)
                      (let [cell (aget cells i)
                            col (quot cell cpc)
                            j (loop [j j]
                                (if (and (< j nk) (< (aget cols j) col))
                                  (recur (inc j))
                                  j))]
                        (if (and (< j nk) (= (aget cols j) col))
                          (recur (inc i) j (inc c))
                          (recur (inc i) j c)))
                      c))]
          (if (zero? cnt)
            (long-array 0)
            (let [out (long-array cnt)]
              (loop [i 0 j 0 w 0]
                (if (< i nc)
                  (let [cell (aget cells i)
                        col (quot cell cpc)
                        j (loop [j j]
                            (if (and (< j nk) (< (aget cols j) col))
                              (recur (inc j))
                              j))]
                    (if (and (< j nk) (= (aget cols j) col))
                      (do (aset out w cell)
                          (recur (inc i) j (inc w)))
                      (recur (inc i) j w)))
                  out)))))))))

(defn- columns-without-matching-cells
  "Sorted `cols` whose column has no cell in the sorted `cells` array."
  ^longs [^longs cols ^longs cells ^long cpc]
  (let [nk (alength cols)]
    (if (zero? nk)
      empty-longs
      (native ^:hold-gc [^longs cols ^longs cells ^long cpc]
        (let [nk (alength cols)
              nc (alength cells)
              cnt (loop [i 0 j 0 c 0]
                    (if (< i nk)
                      (let [col (aget cols i)
                            j (loop [j j]
                                (if (< j nc)
                                  (let [ccol (quot (aget cells j) cpc)]
                                    (if (< ccol col)
                                      (recur (inc j))
                                      j))
                                  j))]
                        (if (and (< j nc) (= (quot (aget cells j) cpc) col))
                          (recur (inc i) j c)
                          (recur (inc i) j (inc c))))
                      c))]
          (if (zero? cnt)
            (long-array 0)
            (let [out (long-array cnt)]
              (loop [i 0 j 0 w 0]
                (if (< i nk)
                  (let [col (aget cols i)
                        j (loop [j j]
                            (if (< j nc)
                              (let [ccol (quot (aget cells j) cpc)]
                                (if (< ccol col)
                                  (recur (inc j))
                                  j))
                              j))]
                    (if (and (< j nc) (= (quot (aget cells j) cpc) col))
                      (recur (inc i) j w)
                      (do (aset out w col)
                          (recur (inc i) j (inc w)))))
                  out)))))))))

(defn- segments-in-inactive-columns
  "Sorted segment ids whose live cell's column is not in active-cols."
  ^longs [^longs seg-cell ^longs seg-ids ^longs active-cols ^long cpc]
  (let [n (alength seg-ids)]
    (if (zero? n)
      empty-longs
      (native ^:hold-gc [^longs seg-cell ^longs seg-ids ^longs active-cols ^long cpc]
        (let [n (alength seg-ids)
              ns (alength seg-cell)
              na (alength active-cols)
              cnt (loop [i 0 c 0]
                    (if (< i n)
                      (let [id (aget seg-ids i)]
                        (if (and (>= id 0) (< id ns))
                          (let [cell (aget seg-cell id)]
                            (if (>= cell 0)
                              (let [col (quot cell cpc)
                                    found (loop [lo 0 hi (dec na)]
                                            (if (> lo hi)
                                              0
                                              (let [mid (bit-shift-right (+ lo hi) 1)
                                                    v (aget active-cols mid)]
                                                (if (= v col)
                                                  1
                                                  (if (< v col)
                                                    (recur (inc mid) hi)
                                                    (recur lo (dec mid)))))))]
                                (if (= found 1)
                                  (recur (inc i) c)
                                  (recur (inc i) (inc c))))
                              (recur (inc i) c)))
                          (recur (inc i) c)))
                      c))]
          (if (zero? cnt)
            (long-array 0)
            (let [out (long-array cnt)]
              (loop [i 0 w 0]
                (if (< i n)
                  (let [id (aget seg-ids i)]
                    (if (and (>= id 0) (< id ns))
                      (let [cell (aget seg-cell id)]
                        (if (>= cell 0)
                          (let [col (quot cell cpc)
                                found (loop [lo 0 hi (dec na)]
                                        (if (> lo hi)
                                          0
                                          (let [mid (bit-shift-right (+ lo hi) 1)
                                                v (aget active-cols mid)]
                                            (if (= v col)
                                              1
                                              (if (< v col)
                                                (recur (inc mid) hi)
                                                (recur lo (dec mid)))))))]
                            (if (= found 1)
                              (recur (inc i) w)
                              (do (aset out w id)
                                  (recur (inc i) (inc w)))))
                          (recur (inc i) w)))
                      (recur (inc i) w)))
                  out)))))))))

(defn- predicted-cells
  "Compute predicted cells from basal/apical active segments with the
  apical tiebreak rule, without persistent set/filter intermediates."
  [^longs cfb ^longs cfa ^longs dead ^long cpc ^boolean use-tiebreak]
  (let [nfb (alength cfb) nfa (alength cfa) nd (alength dead)]
    (if (or (not use-tiebreak) (zero? nfa))
      (if (zero? nd)
        cfb
        (let [out (long-array nfb)
              k (loop [i 0 k 0]
                  (if (< i nfb)
                    (let [c (aget cfb i)]
                      (if (arrays/sorted-member? dead nd c)
                        (recur (inc i) k)
                        (do (aset out k c) (recur (inc i) (inc k)))))
                    k))]
          (java.util.Arrays/copyOf out (int k))))
      (let [;; fully depolarized cells = intersection of sorted cfb and cfa
            maxf (min nfb nfa)
            fully (long-array maxf)
            nf (loop [i 0 j 0 k 0]
                 (if (and (< i nfb) (< j nfa))
                   (let [x (aget cfb i) y (aget cfa j)]
                     (cond (< x y) (recur (inc i) j k)
                           (> x y) (recur i (inc j) k)
                           :else (do (aset fully k x) (recur (inc i) (inc j) (inc k)))))
                   k))
            ;; distinct columns of fully cells (already sorted by cell)
            fcols (long-array nf)
            nfc (loop [i 0 k 0]
                  (if (< i nf)
                    (let [col (quot (aget fully i) cpc)]
                      (if (and (pos? k) (= col (aget fcols (dec k))))
                        (recur (inc i) k)
                        (do (aset fcols k col) (recur (inc i) (inc k)))))
                    k))
            out (long-array nfb)]
        (loop [i 0 fi 0 fci 0 k 0]
          (if (< i nfb)
            (let [cell (aget cfb i)
                  col (quot cell cpc)
                  fci (loop [q fci]
                        (if (and (< q nfc) (< (aget fcols q) col)) (recur (inc q)) q))
                  fi (loop [q fi]
                       (if (and (< q nf) (< (aget fully q) cell)) (recur (inc q)) q))
                  is-full? (and (< fi nf) (= (aget fully fi) cell))
                  col-full? (and (< fci nfc) (= (aget fcols fci) col))
                  keep? (if is-full? true (not col-full?))
                  dead? (and (pos? nd) (arrays/sorted-member? dead nd cell))]
              (if (and keep? (not dead?))
                (do (aset out k cell) (recur (inc i) fi fci (inc k)))
                (recur (inc i) fi fci k)))
            (java.util.Arrays/copyOf out (int k))))))))

;; With an action input, a basal segment has two parts, one for the context and
;; one for the action, as the delta segments of htmresearch's
;; SingleLayerLocationMemory (single_layer_location_memory.py): "For the segment
;; to be active, both parts must be active." Each part is counted, sampled and
;; grown on its own. The original keeps the parts in two aligned connection
;; stores; here they share one store and are told apart by input range.

(defn- split-basal-input
  "[action-bits context-bits] of basal input bits."
  [tm input]
  (let [offset (long (param tm :sensory-basal-input-size))
        ^longs arr (as-arr input)
        n (alength arr)
        act (long-array n)
        ctx (long-array n)
        na (loop [i 0 a 0 c 0]
             (if (< i n)
               (let [v (aget arr i)]
                 (if (>= v offset)
                   (do (aset act a v) (recur (inc i) (inc a) c))
                   (do (aset ctx c v) (recur (inc i) a (inc c)))))
               a))]
    [(java.util.Arrays/copyOf act (int na))
     (java.util.Arrays/copyOf ctx (int (- n na)))]))

(defn- basal-parts
  "Activity of basal segments against `basal-in`: :context, and :action with
  the number of active :action-bits when an action is given. Without an action
  there is no second part to satisfy. The action part is only counted where at
  least `floor` context synapses are active: no other segment can pass."
  [tm basal-in cp ^long floor]
  (if (pos? (long (param tm :action-input-size 0)))
    (let [[^longs act ctx] (split-basal-input tm basal-in)
          context (conn/activity (:basal tm) ctx cp)]
      (cond-> {:context context}
        (pos? (alength act))
        (assoc :action (conn/segment-overlaps
                        (:basal tm)
                        (conn/indices-where (:potential context) (max 1 floor))
                        act cp)
               :action-bits (alength act))))
    {:context (conn/activity (:basal tm) basal-in cp)}))

(defn- add-overlaps ^longs [^longs a ^longs b]
  (let [n (alength a) out (long-array n)]
    (dotimes [i n] (aset out i (+ (aget a i) (aget b i))))
    out))

(defn- filter-by-overlap ^longs [seg-ids ^longs overlaps ^long threshold]
  (let [n (alength seg-ids)
        out (long-array n)
        k (loop [i 0 k 0]
            (if (< i n)
              (let [id (aget seg-ids i)]
                (if (>= (aget overlaps id) threshold)
                  (do (aset out k id) (recur (inc i) (inc k)))
                  (recur (inc i) k)))
              k))]
    (if (= k n) seg-ids (java.util.Arrays/copyOf out (int k)))))

(defn- require-action ^longs
  [seg-ids {:keys [action action-bits]} kind ^long threshold]
  ;; The original uses one threshold for both parts. An action code can have
  ;; fewer bits than that, and then all of them are needed.
  (if action
    (filter-by-overlap seg-ids (get action kind)
                       (min threshold (long action-bits)))
    seg-ids))

(defn- basal-threshold
  "A threshold for as much of a code as is in use, see `with-code-share`."
  ^long [tm k]
  (let [threshold (long (param tm k))]
    (if-let [share (:code-share tm)]
      (max 1 (long (Math/round (* (double share) (double threshold)))))
      threshold)))

(defn with-code-share
  "Thresholds are set for a full code. When only a share of the usual columns
  is given to the memory, as much less is enough."
  [tm share]
  (if (= 1.0 (double share)) (dissoc tm :code-share) (assoc tm :code-share (double share))))

(defn depolarize-cells
  "Calculate predictions from `basal-input` and `apical-input` (collections or
  sorted long-arrays), as ApicalTiebreakTemporalMemory.depolarizeCells."
  [tm basal-input apical-input learn?]
  (check-gen! tm)
  (let [basal-in (as-arr basal-input)
        apical-in (as-arr apical-input)
        cpc (long (param tm :cells-per-column))
        cp (double (param tm :connected-permanence))
        at (basal-threshold tm :activation-threshold)
        rbt (basal-threshold tm :reduced-basal-threshold)
        mt (basal-threshold tm :min-threshold)
        ap-at (long (or (param tm :apical-activation-threshold)
                        (param tm :activation-threshold)))
        ap-mt (long (or (param tm :apical-min-threshold) (param tm :min-threshold)))
        use-tiebreak (boolean (param tm :use-apical-tiebreak))
        use-mod (boolean (param tm :use-apical-modulation-basal-threshold))
        parts (basal-parts tm basal-in cp (min at rbt mt))
        bas-con ^longs (get-in parts [:context :connected])
        ctx-pot ^longs (get-in parts [:context :potential])
        act-pot ^longs (get-in parts [:action :potential] empty-longs)
        bas-pot (if (:action parts) (add-overlaps ctx-pot act-pot) ctx-pot)
        ap-act (conn/activity (:apical tm) apical-in cp)
        ap-pot ^longs (:potential ap-act)
        active-ap (conn/indices-where ^longs (:connected ap-act) ap-at)
        matching-ap (conn/indices-where ap-pot ap-mt)
        reduced-cells (if (or (not use-mod) (zero? (alength active-ap)))
                        (long-array 0)
                        (conn/map-segments-to-cells (:apical tm) active-ap))
        outright (conn/indices-where bas-con at)
        active-bas
        (if (and (not= rbt at) (pos? (alength reduced-cells)))
          (let [n (alength bas-con)
                cond-ids (long-array (alength bas-con))
                nr (alength reduced-cells)
                k (loop [i 0 k 0]
                    (if (< i n)
                      (let [v (aget bas-con i)]
                        (if (and (>= v rbt) (< v at))
                          (if-let [cell (conn/cell-of (:basal tm) i)]
                            (if (arrays/sorted-member? reduced-cells nr cell)
                              (do (aset cond-ids k i) (recur (inc i) (inc k)))
                              (recur (inc i) k))
                            (recur (inc i) k))
                          (recur (inc i) k)))
                      k))]
            (merge-sorted-unique outright (java.util.Arrays/copyOf cond-ids (int k))))
          outright)
        active-bas (require-action active-bas parts :connected at)
        matching-bas (require-action (conn/indices-where ctx-pot mt)
                                     parts :potential mt)
        cells-for-basal (conn/map-segments-to-cells (:basal tm) active-bas)
        cells-for-apical (conn/map-segments-to-cells (:apical tm) active-ap)
        dead ^longs (if-let [d (:dead-sorted tm)] d (long-array 0))
        dead (if (nil? dead) (long-array 0) dead)
        predicted (predicted-cells cells-for-basal cells-for-apical dead cpc use-tiebreak)]
    (assoc tm
           :predicted-cells predicted
           :active-basal-segments active-bas
           :active-apical-segments active-ap
           :matching-basal-segments matching-bas
           :matching-apical-segments matching-ap
           :basal-potential-overlaps bas-pot
           :basal-action-overlaps act-pot
           :apical-potential-overlaps ap-pot)))

(defn- apical-goal-cells [tm apical-in cp ap-at]
  (let [ap-act (conn/activity (:apical tm) (as-arr apical-in) cp)
        active-ap (conn/indices-where (:connected ap-act) ap-at)]
    (conn/map-segments-to-cells (:apical tm) active-ap)))

(defn- basal-predicted-for-action [tm basal-in cp]
  (let [at (basal-threshold tm :activation-threshold)
        parts (basal-parts tm basal-in cp at)
        active-bas (require-action
                    (conn/indices-where (get-in parts [:context :connected]) at)
                    parts :connected at)]
    (conn/map-segments-to-cells (:basal tm) active-bas)))

(defn- code-size
  "Columns active in the current input, the size one precise prediction is
  expected to have."
  [tm]
  (let [cpc (long (param tm :cells-per-column))]
    (count (into #{} (map #(quot (long %) cpc)) (:active-cells tm)))))

(defn- action-score [tm action-sdr apical-cells cp]
  (let [action-in (normalize-action-input tm action-sdr)
        basal-in (merge-basal-context tm (:active-cells tm) action-in)
        pred (basal-predicted-for-action tm basal-in cp)
        overlap (alength (sorted-intersection pred apical-cells))
        denom (+ (alength pred) (max 1 (long (code-size tm))))]
    (/ (double overlap) (double denom))))

(defn score-action-sdrs
  "Read-only counterfactual motor scoring over candidate `action-sdrs` (map
  action id -> action SDR bits, or sequential SDRs). Computes apical
  goal-depolarized cells once from opts :apical-input (default current
  :prev-apical-input) and, per candidate action, merges the action bits into
  the current active-cell basal context and scores
  |predicted∩goal|/(|predicted|+k), where k is the number of columns active
  now. Wrong predictions lower the score, a match much smaller than a normal
  code earns little, and the size of the goal set does not matter: it pools
  every state seen under the goal. No RNG, learning or generation mutation."
  ([tm action-sdrs] (score-action-sdrs tm action-sdrs {}))
  ([tm action-sdrs {:keys [apical-input active-cells]}]
   (check-gen! tm)
   (let [tm (if active-cells (assoc tm :active-cells (as-arr active-cells)) tm)
         cp (double (param tm :connected-permanence))
         ap-at (long (or (param tm :apical-activation-threshold)
                         (param tm :activation-threshold)))
         apical-in (or apical-input (:prev-apical-input tm) [])
         apical-cells (apical-goal-cells tm apical-in cp ap-at)]
     (if (map? action-sdrs)
       (into {} (map (fn [[action sdr]]
                       [(long action) (action-score tm sdr apical-cells cp)]))
             action-sdrs)
       (mapv (fn [sdr] (action-score tm sdr apical-cells cp)) action-sdrs)))))

;; --- learning helpers -----------------------------------------------------------------------

(defn- prune-before-new [tm conn-key new-cells cap]
  (let [conn0 (get tm conn-key)
        ^longs csc (:cell-seg-count conn0)
        needing (when (pos? cap)
                  (filterv #(and (>= (long %) 0) (< (long %) (alength csc))
                                 (>= (aget csc (long %)) cap))
                           (vec new-cells)))]
    (if (seq needing)
      (first (conn/prune-segments-per-cell conn0 (max 0 (dec cap)) needing))
      conn0)))

(defn- split-growth-candidates [tm conn-key growth-input]
  (if (and (= conn-key :basal) (pos? (long (param tm :action-input-size))))
    (split-basal-input tm growth-input)
    [empty-longs (as-arr growth-input)]))

(defn- split-synapse-budgets [num-new n-act n-ctx]
  (let [budget (max 0 (long num-new))
        n-act (max 0 (long n-act))
        n-ctx (max 0 (long n-ctx))]
    (cond
      (zero? budget) [0 0]
      (or (zero? n-act) (zero? n-ctx))
      [(min budget n-act) (min budget n-ctx)]
      :else
      (let [want-s (min n-ctx (max 1 (quot budget 2)))
            want-a (min n-act (max 1 (quot budget 2)))
            base-a (min n-act want-a)
            base-c (min n-ctx (max 0 (- budget base-a)))
            left (- budget (+ base-a base-c))
            extra-a (min (max 0 left) (- n-act base-a))
            final-a (+ base-a extra-a)
            final-c (min n-ctx (max 0 (- budget final-a)))]
        [final-a final-c]))))

(defn- existing-growth-budgets
  "[action-budgets context-budgets] by segment id: each part grows to
  sample-size on its own, within the room left on the segment."
  [{:keys [seg-ids overlaps action-overlaps seg-syn-count sample-size max-syn
           n-act n-ctx]}]
  (let [sample-size (long sample-size) max-syn (long max-syn)
        n-act (long n-act) n-ctx (long n-ctx)
        ^longs action-overlaps action-overlaps
        need (fn [^long n ^long pot]
               (max 0 (- (if (= sample-size -1) n (min n sample-size)) pot)))]
    (reduce (fn [[am cm] id]
              (let [id (long id)
                    pot-a (if (< id (alength action-overlaps))
                            (aget action-overlaps id) 0)
                    pot-c (- (agetl overlaps id) pot-a)
                    a (long (need n-act pot-a))
                    c (long (if (= sample-size -1) n-ctx
                                (max 0 (- sample-size pot-c))))
                    room (if (= max-syn -1) (+ a c)
                             (max 0 (- max-syn (agetl seg-syn-count id))))
                    a (min a room)]
                [(assoc am id a) (assoc cm id (min c (- room a)))]))
            [{} {}] (vec seg-ids))))

(defn- grow-existing-split
  [{:keys [tm conn seg-ids act ctx budgets initial]}]
  (if-not *grow?*
    conn
    (let [[ab cb] budgets
          conn (if (pos? (alength ^longs act))
                 (conn/grow-synapses-to-sample conn (:rng tm) seg-ids act ab initial)
                 conn)]
      (conn/grow-synapses-to-sample conn (:rng tm) seg-ids ctx cb initial))))

(defn- learn-existing-segments
  "Adjust permanences and grow existing learning segments, each part of a
  segment to its own sample."
  [tm conn-key seg-ids reinforce-input growth-input overlaps learn?]
  (if (or (not learn?) (zero? (asize seg-ids)))
    tm
    (let [conn (get tm conn-key)
          initial (double (param tm :initial-permanence))
          conn (conn/adjust-synapses conn seg-ids reinforce-input
                                     (* (double *perm-scale*)
                                        (double (param tm :permanence-increment)))
                                     (- (* (double *perm-scale*)
                                           (double (param tm :permanence-decrement)))))
          [act ctx] (split-growth-candidates tm conn-key (or growth-input []))
          budgets (existing-growth-budgets
                   {:seg-ids seg-ids :overlaps overlaps
                    :action-overlaps (if (= conn-key :basal)
                                       (or (:basal-action-overlaps tm) empty-longs)
                                       empty-longs)
                    :seg-syn-count (:seg-syn-count conn)
                    :sample-size (long (param tm :sample-size))
                    :max-syn (long (param tm :max-synapses-per-segment))
                    :n-act (alength ^longs act) :n-ctx (alength ^longs ctx)})
          conn (grow-existing-split
                {:tm tm :conn conn :seg-ids seg-ids :act act :ctx ctx
                 :budgets budgets :initial initial})]
      (assoc tm conn-key conn))))

(defn- new-segment-budgets
  "[action context] synapses for a new segment: a full sample of each part,
  shared out when the segment cannot hold both."
  [^long n-act ^long n-ctx ^long sample-size ^long max-syn]
  (let [take-n (fn [^long n] (if (= sample-size -1) n (min n sample-size)))
        a (long (take-n n-act))
        c (long (take-n n-ctx))]
    (if (or (= max-syn -1) (<= (+ a c) max-syn))
      [a c]
      (split-synapse-budgets max-syn a c))))

(defn- learn-on-new-segments
  "ApicalTiebreakTemporalMemory._learnOnNewSegments: create a segment on each
  cell and grow up to sample-size synapses to growth candidates. With an
  action the segment gets a sample of the context and a sample of the action,
  and as in ApicalDependentTemporalMemory it only grows if there is both."
  [tm conn-key new-cells growth-input learn?]
  (let [[^longs act ^longs ctx] (split-growth-candidates tm conn-key growth-input)]
    (if (or (not learn?) (not *create-new-segments?*)
            (zero? (alength ctx)) (zero? (asize new-cells)))
      tm
      (let [initial (double (param tm :initial-permanence))
            conn (prune-before-new tm conn-key new-cells
                                   (long (param tm :max-segments-per-cell)))
            [action-n ctx-n] (new-segment-budgets
                              (alength act) (alength ctx)
                              (long (param tm :sample-size))
                              (long (param tm :max-synapses-per-segment)))
            [conn ids] (conn/create-and-grow-segments
                        conn (:rng tm) new-cells ctx (long ctx-n) initial)
            conn (if (pos? (long action-n))
                   (conn/grow-synapses-to-sample conn (:rng tm) ids act
                                                 (long action-n) initial)
                   conn)]
        (assoc tm conn-key
               (conn/touch-segments! conn ids (long (:lru-step tm 0))))))))

;; --- activate -------------------------------------------------------------------------------

(defn- activate-inference-kernel
  [^longs active-cols ^longs predicted ^longs dead ^long cpc
   ^longs out-active ^longs out-correct ^longs state]
  (native ^:hold-gc [^longs active-cols ^longs predicted ^longs dead ^long cpc
                     ^longs out-active ^longs out-correct ^longs state]
    (let [na (alength active-cols) np (alength predicted) nd (alength dead)]
      (if (zero? nd)
        (loop [ai 0 ao 0]
          (if (< ai na)
            (let [col (aget active-cols ai)
                  p0 (loop [p (aget state 0)]
                       (if (< p np)
                         (let [pc (quot (aget predicted p) cpc)]
                           (if (< pc col) (recur (inc p)) p))
                         p))
                  _ (aset state 0 p0)]
              (if (and (< p0 np) (= (quot (aget predicted p0) cpc) col))
                (let [ao2 (loop [p p0 ao ao]
                            (if (and (< p np) (= (quot (aget predicted p) cpc) col))
                              (let [cell (aget predicted p)
                                    co (aget state 1)]
                                (aset out-active ao cell)
                                (aset out-correct co cell)
                                (aset state 1 (inc co))
                                (aset state 0 (inc p))
                                (recur (inc p) (inc ao)))
                              ao))]
                  (recur (inc ai) ao2))
                (let [base (* col cpc)
                      ao2 (loop [i 0 ao ao]
                            (if (< i cpc)
                              (do (aset out-active ao (+ base i))
                                  (recur (inc i) (inc ao)))
                              ao))]
                  (recur (inc ai) ao2))))
            (do (aset state 3 ao) nil)))
        (loop [ai 0 ao 0]
          (if (< ai na)
            (let [col (aget active-cols ai)
                  p0 (loop [p (aget state 0)]
                       (if (< p np)
                         (let [pc (quot (aget predicted p) cpc)]
                           (if (< pc col) (recur (inc p)) p))
                         p))
                  _ (aset state 0 p0)]
              (if (and (< p0 np) (= (quot (aget predicted p0) cpc) col))
                (let [ao2 (loop [p p0 ao ao]
                            (if (and (< p np) (= (quot (aget predicted p) cpc) col))
                              (let [cell (aget predicted p)
                                    co (aget state 1)]
                                (aset out-active ao cell)
                                (aset out-correct co cell)
                                (aset state 1 (inc co))
                                (aset state 0 (inc p))
                                (recur (inc p) (inc ao)))
                              ao))]
                  (recur (inc ai) ao2))
                (let [base (* col cpc)
                      ao2 (loop [i 0 ao ao]
                            (if (< i cpc)
                              (let [cell (+ base i)
                                    d (loop [d (aget state 2)]
                                        (if (and (< d nd) (< (aget dead d) cell))
                                          (recur (inc d))
                                          d))
                                    _ (aset state 2 d)
                                    dead? (and (< d nd) (= (aget dead d) cell))]
                                (if dead?
                                  (recur (inc i) ao)
                                  (do (aset out-active ao cell)
                                      (recur (inc i) (inc ao)))))
                              ao))]
                  (recur (inc ai) ao2))))
            (do (aset state 3 ao) nil)))))))

(defn- activate-inference
  "Inference-only activation: computes active and predicted-active cells
  without learning-candidate scans or RNG use. Keeps the same active/predicted
  cells as the learning path; winner cells are the correctly predicted cells
  since no learning selection happens."
  [tm active-columns]
  (let [^longs active-cols (normalize-sorted-unique active-columns)
        ^longs predicted (normalize-sorted-unique (:predicted-cells tm))
        ^longs dead (:dead-sorted tm)
        dead (if (nil? dead) (long-array 0) dead)
        cpc (long (param tm :cells-per-column))
        nact (alength active-cols)
        max-active (* nact cpc)
        out-active (long-array max-active)
        out-correct (long-array (alength predicted))
        state (long-array 4)]
    (activate-inference-kernel active-cols predicted dead cpc out-active out-correct state)
    (let [ao (int (aget state 3))
          co (int (aget state 1))
          active-arr (cond
                       (zero? ao) empty-longs
                       (= ao max-active) out-active
                       :else (java.util.Arrays/copyOf out-active ao))
          correct-arr (cond
                        (zero? co) empty-longs
                        (= co (alength out-correct)) out-correct
                        :else (java.util.Arrays/copyOf out-correct co))
          ;; Keep winner cells as an independent array matching the previous
          ;; getter aliasing contract.
          winner-arr (java.util.Arrays/copyOf ^longs correct-arr (int co))]
      (assoc tm
             :active-cells active-arr
             :winner-cells winner-arr
             :predicted-active-cells correct-arr))))

(defn context-cells
  "One cell per recognized active column: the predicted cells, and in bursting
  columns the cell whose learned context fits best. Same choice as learning
  makes, without learning. Columns with no matching segment give nothing.
  Call on a memory that has just been activated without learning."
  ^longs [tm]
  (check-gen! tm)
  (let [cpc (long (param tm :cells-per-column))
        ^longs correct (as-arr (:predicted-active-cells tm))
        ^longs active-cols (long-array (sort (distinct (map #(quot (long %) cpc) (:active-cells tm)))))
        ^longs bursting (active-columns-without-prediction active-cols correct cpc)
        matching (:matching-basal-segments tm)
        cells (conn/map-segments-to-cells (:basal tm) matching)
        candidates (filter-cells-in-columns cells bursting cpc)
        best (conn/choose-best-segment-per-column
              (:basal tm) candidates matching (:basal-potential-overlaps tm) cpc)]
    (merge-sorted-unique correct (conn/map-segments-to-cells (:basal tm) best))))

(defn activate-cells
  "Activate cells in `active-columns` from the predictions in `tm` (set by
  the last depolarize) and update the active/winner cells.

  With learn? true, learns and updates active/winner cells as htmresearch's
  activateCells using the reinforcement/growth candidates. With learn? false,
  runs inference only: no learning, no RNG consumption, winner cells are the
  correctly predicted cells (empty on bursts), and active cells are the
  predicted cells in predicted columns plus live cells of bursting columns.

  Inputs are the same six candidates as htmresearch's activateCells:
  basal/apical reinforce and growth candidates are sorted arrays/collections
  of input bits."
  [tm active-columns basal-reinforce apical-reinforce basal-growth apical-growth learn?]
  (check-gen! tm)
  (if-not learn?
    (activate-inference tm active-columns)
    (let [active-cols (normalize-sorted-unique active-columns)
        step (inc (long (:lru-step tm 0)))
        tm (assoc tm :lru-step step)
        basal-rein (as-arr basal-reinforce)
        apical-rein (as-arr apical-reinforce)
        basal-growth (as-arr basal-growth)
        apical-growth (as-arr apical-growth)
        cpc (long (param tm :cells-per-column))
        ^longs dead (if-let [d (:dead-sorted tm)] d empty-longs)
        ^longs predicted (normalize-sorted-unique (:predicted-cells tm))
        ;; correctly predicted cells: predicted cells whose column is active
        ^longs correct (predicted-in-active-columns predicted active-cols cpc)
        ^longs bursting (active-columns-without-prediction active-cols predicted cpc)
        new-active (merge-sorted-unique correct (live-cells-in-columns tm bursting))
        ;; --- basal learning calculation ---
        active-bas-segs (:active-basal-segments tm)
        matching-bas-segs (:matching-basal-segments tm)
        basal-pot-overlaps (:basal-potential-overlaps tm)
        learning-active-bas (if (zero? (asize active-bas-segs))
                              (long-array 0)
                              (indices-of-cells (:basal tm) active-bas-segs correct))
        cells-for-matching-bas (conn/map-segments-to-cells (:basal tm) matching-bas-segs)
        ^longs matching-cells-in-bursting
        (filter-cells-in-columns cells-for-matching-bas bursting cpc)
        ^longs bursting-with-no-match
        (columns-without-matching-cells bursting cells-for-matching-bas cpc)
        learning-matching-bas (conn/choose-best-segment-per-column
                               (:basal tm) matching-cells-in-bursting matching-bas-segs basal-pot-overlaps cpc)
        new-basal-cells (conn/cells-with-fewest-segments
                         (:basal tm) (:rng tm) bursting-with-no-match cpc dead)
        cells-of-learning-matching-bas (conn/map-segments-to-cells (:basal tm) learning-matching-bas)
        learning-cells (merge-sorted-unique correct
                                             (merge-sorted-unique cells-of-learning-matching-bas
                                                                  new-basal-cells))
        basal-to-punish (if (zero? (asize matching-bas-segs))
                          (long-array 0)
                          (segments-in-inactive-columns (:seg-cell (:basal tm))
                                                        matching-bas-segs active-cols cpc))
        ;; --- apical learning calculation ---
        active-ap-segs (:active-apical-segments tm)
        matching-ap-segs (:matching-apical-segments tm)
        apical-pot-overlaps (:apical-potential-overlaps tm)
        learning-active-ap (if (zero? (asize active-ap-segs))
                             (long-array 0)
                             (indices-of-cells (:apical tm) active-ap-segs learning-cells))
        cells-with-active-ap (conn/map-segments-to-cells (:apical tm) learning-active-ap)
        learning-cells-without-active-ap (sorted-difference learning-cells cells-with-active-ap)
        cells-for-matching-ap (conn/map-segments-to-cells (:apical tm) matching-ap-segs)
        learning-cells-with-matching-ap (sorted-intersection learning-cells-without-active-ap cells-for-matching-ap)
        learning-matching-ap (conn/choose-best-segment-per-cell
                              (:apical tm) learning-cells-with-matching-ap matching-ap-segs apical-pot-overlaps)
        new-apical-cells (sorted-difference learning-cells-without-active-ap cells-for-matching-ap)
        apical-to-punish (if (zero? (asize matching-ap-segs))
                           (long-array 0)
                           (segments-in-inactive-columns (:seg-cell (:apical tm))
                                                         matching-ap-segs active-cols cpc))
        tm' (if learn?
              (-> tm
                  (learn-existing-segments :basal learning-active-bas basal-rein basal-growth basal-pot-overlaps true)
                  (learn-existing-segments :basal learning-matching-bas basal-rein basal-growth basal-pot-overlaps true)
                  (learn-existing-segments :apical learning-active-ap apical-rein apical-growth apical-pot-overlaps true)
                  (learn-existing-segments :apical learning-matching-ap apical-rein apical-growth apical-pot-overlaps true))
              tm)
        basal-dec (* (double *perm-scale*)
                     (double (param tm :basal-predicted-segment-decrement)))
        apical-dec (* (double *perm-scale*)
                      (double (param tm :apical-predicted-segment-decrement)))
        tm' (if (and learn? (not (zero? basal-dec)) (pos? (asize basal-to-punish)))
              (update tm' :basal conn/adjust-active-synapses basal-to-punish basal-rein (- basal-dec))
              tm')
        tm' (if (and learn? (not (zero? apical-dec)) (pos? (asize apical-to-punish)))
              (update tm' :apical conn/adjust-active-synapses apical-to-punish apical-rein (- apical-dec))
              tm')
        tm' (learn-on-new-segments tm' :basal new-basal-cells basal-growth learn?)
        tm' (learn-on-new-segments tm' :apical new-apical-cells apical-growth learn?)
        tm' (if learn? (touch-used-segments tm' step) tm')
        res (assoc tm'
                   :active-cells new-active
                   :winner-cells learning-cells
                   :predicted-active-cells correct)]
    (invalidate-gen! tm)
    (fresh-gen res))))

;; --- compute --------------------------------------------------------------------------------

(defn compute-pair
  "One timestep of the pair memory: depolarize from basal/apical input, then
  activate active-columns and learn. Growth candidates default to the inputs."
  ([tm active-columns basal-input apical-input learn?]
   (compute-pair tm active-columns basal-input apical-input nil nil learn?))
  ([tm active-columns basal-input apical-input basal-growth apical-growth learn?]
   (check-gen! tm)
   (let [basal-in (as-arr basal-input)
         apical-in (as-arr apical-input)
         basal-growth (if (nil? basal-growth) basal-in (as-arr basal-growth))
         apical-growth (if (nil? apical-growth) apical-in (as-arr apical-growth))
         tm (depolarize-cells tm basal-in apical-in learn?)]
     (activate-cells tm active-columns basal-in apical-in basal-growth apical-growth learn?))))

(def ^:private learning-rates
  "What says how far a permanence goes in one step, and where it begins."
  [:initial-permanence :permanence-increment :permanence-decrement
   :basal-predicted-segment-decrement :apical-predicted-segment-decrement])

(defn- weighed
  "The memory with learning rates that are only so much of its own."
  [tm weight]
  (when-not (and (number? weight) (< 0.0 (double weight)) (<= (double weight) 1.0))
    (throw (ex-info "TM :weight has to be above zero and one at most" {:weight weight})))
  (if (== 1.0 (double weight))
    tm
    (update tm :params #(reduce (fn [params k] (update params k * weight)) % learning-rates))))

(defn compute-pair-action
  "Action-conditioned pair-memory step. `args` map keys: :active-columns,
  :basal-input, :apical-input (optional), :action-sdr (bits in the configured
  :action-input-size range), :basal-growth/:apical-growth (optional), :learn?
  (default true), :weight (default 1.0). Action bits are appended to the basal
  input/growth context at :sensory-basal-input-size so (basal_context, action)
  predicts the active columns/next state using the shared action-space
  efference-copy SDR. The :weight says how sure the context is: a step learns
  and punishes that much of what it does at 1.0. It changes no prediction."
  [tm args]
  (check-gen! tm)
  (let [{:keys [active-columns basal-input apical-input basal-growth apical-growth
                action-sdr learn? weight]
         :or {basal-input [] apical-input [] learn? true weight 1.0}} args
        act (normalize-action-input tm action-sdr)
        basal (merge-basal-context tm basal-input act)
        apical-in (as-arr apical-input)
        bg (when (some? basal-growth)
             (merge-basal-context tm basal-growth act))
        ag (when (some? apical-growth) apical-growth)]
    (assoc (compute-pair (weighed tm weight) active-columns basal apical-in bg ag learn?)
           :params (:params tm))))

(defn- basal-context-pair [tm action-bits]
  [(merge-basal-context tm (:active-cells tm) action-bits)
   (merge-basal-context tm (:winner-cells tm) action-bits)])

(defn activate-step
  "Activate/learn sequence step for observation o_t. `action-sdr` is the
  explicit previous action a_{t-1} that caused the transition into o_t (nil
  when no previous action exists). Builds basal reinforce/growth context from
  the previous active/winner cells plus a_{t-1}, activates `active-columns`
  against the prior predictions, and updates active/winner cells. Does not
  depolarize; call `depolarize-step` after the next action is selected."
  [tm opts]
  (check-gen! tm)
  (binding [*perm-scale* (double (or (:perm-scale opts) 1.0))
            *grow?* (if (nil? (:grow? opts)) true (boolean (:grow? opts)))
            *create-new-segments?* (if (nil? (:create-new-segments? opts))
                                     true (boolean (:create-new-segments? opts)))]
    (let [active-cols (as-arr (:active-columns opts))
          action-in (normalize-action-input tm (:action-sdr opts))
          learn? (if (contains? opts :learn?) (boolean (:learn? opts)) true)
          [basal-rein basal-growth] (basal-context-pair tm action-in)
          tm (assoc tm :prev-predicted-cells (:predicted-cells tm)
                       :prev-action-input action-in)]
      (activate-cells tm active-cols basal-rein (:prev-apical-input tm)
                      basal-growth (:prev-apical-growth-candidates tm)
                      learn?))))

(defn depolarize-step
  "Depolarize/predict sequence step after action a_t is selected: build basal
  context from the current active cells plus `action-sdr` a_t and predict the
  next observation, storing prior apical/action context for the next
  activate-step."
  [tm opts]
  (check-gen! tm)
  (binding [*perm-scale* (double (or (:perm-scale opts) 1.0))
            *grow?* (if (nil? (:grow? opts)) true (boolean (:grow? opts)))
            *create-new-segments?* (if (nil? (:create-new-segments? opts))
                                     true (boolean (:create-new-segments? opts)))]
    (let [apical-in (as-arr (or (:apical-input opts) []))
          apical-growth (if (nil? (:apical-growth opts))
                          apical-in
                          (as-arr (:apical-growth opts)))
          action-in (normalize-action-input tm (:action-sdr opts))
          learn? (if (contains? opts :learn?) (boolean (:learn? opts)) true)
          current-basal (merge-basal-context tm (:active-cells tm) action-in)
          tm (depolarize-cells tm current-basal apical-in learn?)]
      (assoc tm :prev-action-input action-in
             :prev-apical-input apical-in
             :prev-apical-growth-candidates apical-growth))))

(defn- sequence-step [tm {:keys [active-columns apical-input apical-growth
                                action-sdr learn?]
                          :or {apical-input [] learn? true}}]
  (check-gen! tm)
  (let [stored-prev (normalize-sorted-unique (:prev-action-input tm))
        tm (activate-step tm {:active-columns active-columns
                              :action-sdr stored-prev
                              :learn? learn?})]
    (depolarize-step tm {:apical-input apical-input
                         :apical-growth apical-growth
                         :action-sdr action-sdr
                         :learn? learn?})))

(defn compute-action
  "Action-conditioned sequence-memory step. `args` map keys: :active-columns,
  :apical-input (optional), :apical-growth (optional), :action-sdr (bits in
  the configured :action-input-size range), :learn? (default true). This
  combined convenience keeps the original semantics (activate with stored
  previous action, then depolarize with the passed action); closed-loop
  runtime stages use `activate-step` before decision and `depolarize-step`
  after action selection."
  [tm args]
  (sequence-step tm args))

(defn compute
  "One timestep of the sequence memory: activate active-columns using the
  previous step's predictions and basal context (previous active/winner cells
  plus previous action efference copy when :action-input-size > 0), then
  depolarize from the new active cells plus current action and the current
  apical input. For action SDRs use `compute-action`."
  ([tm active-columns] (sequence-step tm {:active-columns active-columns}))
  ([tm active-columns apical-input]
   (sequence-step tm {:active-columns active-columns :apical-input apical-input}))
  ([tm active-columns apical-input apical-growth learn?]
   (sequence-step tm {:active-columns active-columns :apical-input apical-input
                      :apical-growth apical-growth :learn? learn?})))

;; --- getters --------------------------------------------------------------------------------

(defn get-active-cells [tm] (:active-cells tm))
(defn get-winner-cells [tm] (:winner-cells tm))
(defn get-predicted-active-cells [tm] (:predicted-active-cells tm))

(defn get-predicted-cells
  "Pair: the current predictions. Sequence: the prediction made for the
  current timestep (the previous timestep's prediction)."
  [tm]
  (if (= :sequence (get-in tm [:params :mode]))
    (:prev-predicted-cells tm)
    (:predicted-cells tm)))

(defn get-next-predicted-cells
  "Sequence memory: the prediction for the next timestep."
  [tm]
  (if (= :sequence (get-in tm [:params :mode]))
    (:predicted-cells tm)
    (:predicted-cells tm)))

(defn get-active-basal-segments [tm] (:active-basal-segments tm))
(defn get-active-apical-segments [tm] (:active-apical-segments tm))
(defn get-matching-basal-segments [tm] (:matching-basal-segments tm))
(defn get-matching-apical-segments [tm] (:matching-apical-segments tm))

(defn get-basal-predicted-cells [tm]
  (conn/map-segments-to-cells (:basal (check-gen! tm)) (:active-basal-segments tm)))

(defn get-apical-predicted-cells [tm]
  (conn/map-segments-to-cells (:apical (check-gen! tm)) (:active-apical-segments tm)))

(defn get-next-basal-predicted-cells [tm] (get-basal-predicted-cells tm))
(defn get-next-apical-predicted-cells [tm] (get-apical-predicted-cells tm))

(defn number-of-columns [tm] (long (param tm :column-count)))
(defn number-of-cells [tm] (* (number-of-columns tm) (long (param tm :cells-per-column))))
(defn get-cells-per-column [tm] (long (param tm :cells-per-column)))

;; --- fault tolerance ------------------------------------------------------------------------

(defn- filter-activity-for-dead [tm]
  (let [^longs dead-arr (:dead-sorted tm)
        nd (alength dead-arr)
        filter-arr (fn [^longs a]
                     (let [n (alength a)
                           out (long-array n)
                           k (loop [i 0 k 0]
                               (if (< i n)
                                 (let [cell (aget a i)]
                                   (if (arrays/sorted-member? dead-arr nd cell)
                                     (recur (inc i) k)
                                     (do (aset out k cell)
                                         (recur (inc i) (inc k)))))
                                 k))]
                       (if (= k n) out (java.util.Arrays/copyOf out (int k)))))]
    (-> tm
        (update :active-cells filter-arr)
        (update :winner-cells filter-arr)
        (update :predicted-cells filter-arr)
        (update :predicted-active-cells filter-arr)
        (cond-> (= :sequence (get-in tm [:params :mode]))
          (update :prev-predicted-cells filter-arr)))))

(defn kill-cells!
  "Fault injection (htmresearch FaultyTemporalMemory.killCells): consider
  `percent` of all cells dead, using a fixed shuffled permutation created on
  the first call. Dead cells lose all segments and take no part in
  activation, prediction, or learning. Mutates the shared connection arrays;
  only the returned TM is valid afterwards (older TM/connection values are
  invalid and unsupported)."
  [tm percent]
  (check-gen! tm)
  (let [n (number-of-cells tm)
        k (long (Math/round (* (double percent) (double n))))
        rng (:rng tm)
        perm (or (:zombie-permutation tm) (rng/permutation rng n))
        k (max 0 (min n k))
        dead (set (take k (vec perm)))
        dead-sorted (let [a (long-array (count dead))
                          _ (loop [xs (sort dead) i 0]
                              (when (seq xs)
                                (aset a i (long (first xs)))
                                (recur (next xs) (inc i))))
                          _ (java.util.Arrays/sort a)]
                      a)
        tm (assoc tm :zombie-permutation perm :dead dead :dead-sorted dead-sorted)
        ;; destroy segments of every dead cell in both connection matrices
        basal (conn/destroy-segments-for-cells (:basal tm) dead)
        apical (conn/destroy-segments-for-cells (:apical tm) dead)
        res (-> tm
                (assoc :basal basal :apical apical)
                (filter-activity-for-dead))]
    (invalidate-gen! tm)
    (fresh-gen res)))


(defn with-activity-of
  "`tm` with the cell activity and predictions of `live`, an earlier value of
  the same memory. For going on where `live` was after a replay that created
  no segments."
  [tm live]
  (merge tm (select-keys live (concat (keys (empty-activity))
                                      [:prev-predicted-cells :prev-action-input
                                       :prev-apical-input
                                       :prev-apical-growth-candidates]))))

(defn replay-trajectory
  "Replay one realized trajectory with gentle permanence scaling and macro/goal
  apical context. Resets activity before and after replay, preserving learned
  connections. New segments are disabled by default."
  ([tm trajectory] (replay-trajectory tm trajectory {}))
  ([tm trajectory opts]
   (let [opts (merge {:perm-scale 0.35 :grow? true
                      :create-new-segments? false} (or opts {}))
         steps (vec (take 64 (or (:steps trajectory) [trajectory])))
         prepare (fn [step learn?]
                   (merge step opts
                          {:learn? learn?
                           :apical-input (or (:apical-input step)
                                             (:macro-apical-bits step))
                           :apical-growth (or (:apical-growth step)
                                              (:macro-apical-bits step))}))
         tm (reset tm)
         tm (if (seq steps)
              (let [first-step (prepare (first steps) false)]
                (-> tm
                    (activate-step first-step)
                    (depolarize-step first-step)))
              tm)
         tm' (reduce (fn [tm [previous step]]
                       (let [step (prepare step true)
                             incoming (assoc step :action-sdr (:action-sdr previous))]
                         (-> tm
                             (activate-step incoming)
                             (depolarize-step step))))
                     tm (map vector steps (rest steps)))]
     (reset tm'))))
