(ns holon.scope.discover
  "Online scope discovery over sparse distributed codes.

  A symbol/context SDR arrives; a clusterer computes the centroid mass on its
  active bits relative to the larger of the two (a soft overlap in which
  neither side may be a mere part of the other), assigns it to the best cluster above
  the level's threshold, or allocates a new cluster when the input is novel
  (allocate on surprise; nothing is overwritten). The assigned cluster's
  centroid is updated by exponential smoothing.

  `make-scope` pairs a fine level (high threshold: variants separate) with a
  coarse level (low threshold: similar variants merge), giving an online
  two-level scope path [coarse fine] without a batch clustering pass."
  (:require [holon.arrays :as arrays]
            [holon.growth :as growth]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(def ^:private long-array-class (Class/forName "[J"))
(def ^:private double-array-class (Class/forName "[D"))

(defn- normalize-bits
  "Canonical sorted distinct long-array of active bits. Sorted unique inputs
  are returned as-is (no copy); duplicates and unsorted inputs are sorted and
  deduplicated so each bit contributes once."
  ^longs [bits]
  (let [^longs a (if (instance? long-array-class bits)
                   bits
                   (long-array (map long bits)))
        n (alength a)]
    (if (<= n 1)
      a
      (let [sorted-unique?
            (loop [i 1]
              (if (< i n)
                (if (< (aget a (dec i)) (aget a i))
                  (recur (inc i))
                  false)
                true))]
        (if sorted-unique?
          a
          (let [copy (java.util.Arrays/copyOf a n)
                _ (java.util.Arrays/sort copy)
                out (long-array n)
                k (loop [i 0 k 0]
                    (if (< i n)
                      (let [v (aget copy i)]
                        (if (and (pos? k) (= v (aget out (dec k))))
                          (recur (inc i) k)
                          (do (aset out k v) (recur (inc i) (inc k)))))
                      k))]
            (if (= k n) out (java.util.Arrays/copyOf out (int k)))))))))

(defn- make-level [^long n ^double threshold ^double alpha max-centroids]
  (let [mc (long (or max-centroids 1))]
    {:n n :threshold threshold :alpha alpha :max max-centroids
     :centroids [] :flat (double-array 0) :cap 0 :count 0 :capped 0
     :mass (double-array (max 1 mc))
     :sims (double-array (max 1 mc)) :out (double-array 1)}))

(defn make-scope
  "A two-level online scope discoverer. Options: :n SDR width (bits),
  :fine-threshold (default 0.7), :coarse-threshold (default 0.25),
  :alpha centroid smoothing (default 0.1), :max-fine / :max-coarse
  maximum centroid counts (defaults 2048 / 256). When full, a novel SDR
  folds into the nearest existing centroid instead of growing without bound."
  [{:keys [n fine-threshold coarse-threshold alpha max-fine max-coarse]
    :or {n 128 fine-threshold 0.7 coarse-threshold 0.25 alpha 0.1
         max-fine 2048 max-coarse 256}}]
  {:n (long n)
   :fine (make-level n (double fine-threshold) (double alpha) (long max-fine))
   :coarse (make-level n (double coarse-threshold) (double alpha) (long max-coarse))
   :fine-parents {}
   :observations 0})

(defn- scan-region
  "Find the newest centroid most similar to an input of `size` valid bits over
  the flat bit-major centroid array: shared mass over the larger of input size
  and centroid mass, and 1.0 if both are empty. Writes best similarity into
  out[0] and returns its id."
  ^long [^doubles flat ^long cap ^long count ^long n ^longs bits ^double size ^doubles mass ^doubles sims ^doubles out]
  (native [^doubles flat ^long cap ^long count ^long n ^longs bits ^double size ^doubles mass ^doubles sims ^doubles out]
    (do
      (dotimes [i count] (aset sims i 0.0))
      (dotimes [k (alength bits)]
        (let [b (aget bits k)]
          (if (and (>= b 0) (< b n))
            (let [base (* b cap)]
              (dotimes [i count]
                (aset sims i (+ (aget sims i) (aget flat (+ base i))))))
            nil)))
      (loop [i 0 bi -1 bs -1.0]
        (if (< i count)
          (let [m (aget mass i)
                larger (if (> m size) m size)
                s (if (> larger 0.0) (/ (aget sims i) larger) 1.0)]
            (if (>= s bs)
              (recur (inc i) i s)
              (recur (inc i) bi bs)))
          (do (aset out 0 bs) bi))))))

(defn- update-region
  [^doubles flat ^long cap ^long n ^long id ^longs bits ^double alpha ^doubles c]
  (native [^doubles flat ^long cap ^long n ^long id ^longs bits ^double alpha ^doubles c]
    (do
      (dotimes [b n]
        (let [idx (+ (* b cap) id)]
          (aset flat idx (* (- 1.0 alpha) (aget flat idx)))))
      (let [w (alength bits)]
        (dotimes [k w]
          (let [b (aget bits k)]
            (if (and (>= b 0) (< b n))
              (let [idx (+ (* b cap) id)]
                (aset flat idx (+ (aget flat idx) alpha)))
              nil))))
      (dotimes [b n]
        (aset c b (aget flat (+ (* b cap) id))))
      nil)))

(defn- store-centroid-region [^doubles flat ^long cap ^long n ^long id ^doubles c]
  (native [^doubles flat ^long cap ^long n ^long id ^doubles c]
    (dotimes [b n]
      (aset flat (+ (* b cap) id) (aget c b)))))

(defn- grow-flat-region
  [^doubles old ^long oldcap ^doubles nflat ^long newcap ^long n ^long cnt ^doubles c]
  (native [^doubles old ^long oldcap ^doubles nflat ^long newcap ^long n ^long cnt ^doubles c]
    (dotimes [b n]
      (let [oldbase (* b oldcap)
            newbase (* b newcap)]
        (dotimes [i cnt]
          (aset nflat (+ newbase i) (aget old (+ oldbase i))))
        (aset nflat (+ newbase cnt) (aget c b))))))

(defn- valid-bit-count ^long [^long n ^longs bits]
  (loop [i 0 k 0]
    (if (< i (alength bits))
      (let [b (aget bits i)]
        (recur (inc i) (if (and (>= b 0) (< b n)) (inc k) k)))
      k)))

(defn- grown-to
  "The array itself when it holds `needed` entries, else a larger copy."
  ^doubles [^doubles a ^long needed]
  (let [n (alength a)]
    (if (>= n needed)
      a
      (let [b (double-array (loop [c (max 1 n)] (if (< c needed) (recur (* 2 c)) c)))]
        (System/arraycopy a 0 b 0 n)
        b))))

(defn- update-centroid! [level ^long id ^longs bits]
  (let [^long n (:n level)
        ^doubles flat (:flat level)
        ^doubles c (nth (:centroids level) id)]
    (update-region flat (long (:cap level)) n (long id) bits
                   (double (:alpha level)) c)
    (let [^doubles mass (:mass level)
          m (aget mass id)]
      (aset mass id (+ m (* (double (:alpha level))
                            (- (double (valid-bit-count n bits)) m)))))
    level))

(defn- new-centroid-array ^doubles [^long n ^longs bits]
  (let [c (double-array n)]
    (dotimes [i (alength bits)]
      (let [b (aget bits i)]
        (if (and (>= b 0) (< b n))
          (aset c b 1.0)
          nil)))
    c))

(defn- add-centroid [level ^longs bits]
  (let [^long n (:n level)
        cnt (long (:count level))
        next-count (inc cnt)
        ^doubles flat (:flat level)
        cap (long (:cap level))
        sims (grown-to (:sims level) next-count)
        ^doubles mass (grown-to (:mass level) next-count)
        _ (aset mass cnt (double (valid-bit-count n bits)))
        c (new-centroid-array n bits)]
    (if (< cnt cap)
      (do
        (store-centroid-region flat cap n (long cnt) c)
        (-> level
            (assoc :sims sims :mass mass)
            (update :centroids conj c)
            (assoc :count next-count)))
      (let [new-cap (if (zero? cap) 4 (* 2 cap))
            nflat (double-array (* new-cap n))]
        (grow-flat-region flat cap nflat new-cap n cnt c)
        (-> level
            (assoc :flat nflat :cap new-cap :sims sims :mass mass
                   :count next-count)
            (update :centroids conj c))))))

(defn- scan-plan
  "Scan one level without mutating it; returns the outcome observe-level would
  choose: {:outcome :update/:capped/:new :id :similarity}."
  [{:keys [^long n :threshold] :as level} ^longs bits]
  (let [nc (long (:count level))
        ^doubles flat (:flat level)
        cap (long (:cap level))
        sims (double-array (max 1 nc))
        out (double-array 1)
        best-id (scan-region flat cap nc (long n) bits (double (valid-bit-count n bits))
                             (:mass level) sims out)
        best-sim (aget out 0)
        max-n (when-let [m (:max level)] (long m))
        clamped (if (neg? best-sim) 0.0 best-sim)]
    (cond
      (and (>= best-id 0) (>= best-sim (double threshold)))
      {:outcome :update :id best-id :similarity best-sim}

      (and max-n (>= nc max-n) (>= best-id 0))
      {:outcome :capped :id best-id :similarity clamped}

      :else
      {:outcome :new :id nc :similarity clamped})))

(defn- observe-level
  "Assign one SDR to a level. Returns [level' {:id :similarity :created?}]."
  [level ^longs bits]
  (let [{:keys [outcome id similarity]} (scan-plan level bits)
        id (long id)]
    (case outcome
      :update
      (do
        (update-centroid! level id bits)
        [level {:id id :similarity similarity :created? false}])

      :capped
      (do
        (update-centroid! level id bits)
        [(update level :capped inc)
         {:id id :similarity similarity :created? false :capped? true}])

      :new
      [(add-centroid level bits)
       {:id id :similarity similarity :created? true}])))

(defn- split-replace-centroid
  "Overwrite freshly added centroid `id` with a clone of centroid `src` that has
  also seen `bits`. Its weights and mass stay at the scale of the patterns they
  are matched with."
  [level id src bits]
  (let [^doubles mass (:mass level)]
    (store-centroid-region (:flat level) (long (:cap level)) (long (:n level))
                           (long id) (nth (:centroids level) (long src)))
    (aset mass (long id) (aget mass (long src)))
    (update-centroid! level (long id) bits)))

(defn- force-level
  "Allocate a new centroid for `bits` regardless of threshold (unless at
  capacity, in which case fold into the nearest). Used on persistent surprise
  growth. With opts :growth-mode :scale-preserving, a level that knows the
  pattern gets a clone of the centroid nearest to it instead of a fresh one."
  [{:keys [^long n :threshold :alpha :centroids :max] :as level} ^longs bits opts]
  (let [nc (long (:count level))
        ^doubles flat (:flat level)
        cap (long (:cap level))
        ^doubles sims (:sims level)
        ^doubles out (:out level)
        best-id (scan-region flat cap nc (long n) bits (double (valid-bit-count n bits))
                             (:mass level) sims out)
        best-sim (aget out 0)
        max-n (when max (long max))]
    (cond
      (and max-n (>= nc max-n) (>= best-id 0))
      (do
        (update-centroid! level best-id bits)
        [(update level :capped inc)
         {:id best-id :similarity (if (neg? best-sim) 0.0 best-sim)
          :created? false :capped? true}])
      :else
      (let [level' (add-centroid level bits)
            info {:id nc :similarity (if (neg? best-sim) 0.0 best-sim)
                  :created? true :capped? false}]
        (if (and (= :scale-preserving (:growth-mode opts))
                 (>= best-id 0) (>= best-sim (double threshold)))
          [(split-replace-centroid level' nc best-id bits)
           (assoc info :growth-mode :scale-preserving :cloned-from best-id
                  :split-alpha (growth/split-scale
                                (double (or (:scale-base opts) 1.0))
                                (long (or (:k opts) 1)) nc))]
          [level' info])))))

(defn- finish-observe
  [scope fine' fres coarse' cres]
  (let [c-id (:id cres) f-id (:id fres)]
    [(-> scope
         (assoc :fine fine' :coarse coarse')
         (update :observations inc)
         (update-in [:fine-parents f-id] (fnil conj #{}) c-id))
     {:path [c-id f-id]
      :created [(boolean (:created? cres)) (boolean (:created? fres))]
      :capped [(boolean (:capped? cres)) (boolean (:capped? fres))]
      :fine-similarity (:similarity fres)
      :coarse-similarity (:similarity cres)}]))

(defn force-observe!
  "Like observe!, but allocates fresh fine and coarse centroids on surprise
  growth even if the SDR is above the similarity threshold. Returns
  [scope' result] with the same shape as observe!. With opts :growth-mode
  :scale-preserving a level that knows the pattern starts the new centroid as a
  clone of the nearest one, which then learns the pattern. The result has the
  scale for what the clones put out (growth/split-scale) under :split-alpha
  (fine) and :split-alphas; it is nil for a level that did not know the pattern
  and took the bits as they are."
  ([scope bits] (force-observe! scope bits nil))
  ([{:keys [fine coarse] :as scope} bits opts]
   (let [^longs bits (normalize-bits bits)
         [fine' fres] (force-level fine bits opts)
         [coarse' cres] (force-level coarse bits opts)
         [scope' res] (finish-observe scope fine' fres coarse' cres)]
     [scope' (cond-> (assoc res :forced? true)
               (= :scale-preserving (:growth-mode opts))
               (assoc :growth-mode :scale-preserving
                      :split-alpha (:split-alpha fres)
                      :split-alphas {:fine (:split-alpha fres)
                                     :coarse (:split-alpha cres)}))])))

(defn observe!
  "Observe one SDR (sorted long-array of active bits). Returns [scope' result]
  where result is {:path [coarse-id fine-id] :created [coarse? fine?]
  :fine-similarity :coarse-similarity}."
  [{:keys [fine coarse] :as scope} bits]
  (let [^longs bits (normalize-bits bits)
        [fine' fres] (observe-level fine bits)
        [coarse' cres] (observe-level coarse bits)]
    (finish-observe scope fine' fres coarse' cres)))

(defn preview-scope
  "Compute the result `observe!` would return for `bits` without mutating the
  scope or incrementing :observations. Uses the same canonicalized bits and
  assignment rules as observe! so callers can resolve pre-observation paths
  before deciding whether to force-grow."
  [{:keys [fine coarse]} bits]
  (let [^longs bits (normalize-bits bits)
        fplan (scan-plan fine bits)
        cplan (scan-plan coarse bits)
        c-id (long (:id cplan))
        f-id (long (:id fplan))]
    {:path [c-id f-id]
     :created [(= :new (:outcome cplan)) (= :new (:outcome fplan))]
     :capped [(= :capped (:outcome cplan)) (= :capped (:outcome fplan))]
     :fine-similarity (:similarity fplan)
     :coarse-similarity (:similarity cplan)}))

(defn- clone-value [x] (arrays/clone-value x))

(defn snapshot-scope
  "Deep-copy a scope discoverer, including every mutable :flat, :centroids,
  :sims and :out primitive array, so later observations on the original
  cannot mutate the snapshot."
  [scope]
  (clone-value scope))

(defn restore-scope
  "Build an independent scope discoverer from a snapshot produced by
  snapshot-scope (arrays are deep-copied again)."
  [snapshot]
  (clone-value snapshot))

(defn fine-count [scope] (count (:centroids (:fine scope))))
(defn coarse-count [scope] (count (:centroids (:coarse scope))))

(defn scope->structure
  "Turn a discovered two-level scope into a lattice structure: one coarse
  parent node (level 1) per coarse cluster with its fine clusters as
  :children, and one fine node (level 0) per fine cluster with the coarse
  cluster(s) it was observed under as :parents. Node ids are
  \"scope/c<id>\" and \"scope/f<id>\". Returns {:nodes [...]}."
  [scope]
  (let [nc (coarse-count scope)
        nf (fine-count scope)
        fp (:fine-parents scope)
        coarse-children (reduce (fn [m [f ps]]
                                  (reduce (fn [m p]
                                            (update m p (fnil conj []) (str "scope/f" f)))
                                          m ps))
                                {} fp)
        coarse-nodes (mapv (fn [c]
                             {:id (str "scope/c" c) :level 1
                              :children (vec (sort (get coarse-children c [])))})
                           (range nc))
        fine-nodes (mapv (fn [f]
                           {:id (str "scope/f" f) :level 0
                            :parents (mapv #(str "scope/c" %) (sort (get fp f #{})))})
                         (range nf))]
    {:nodes (into coarse-nodes fine-nodes)}))
