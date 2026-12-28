(ns holon.arrays
  "Shared primitive-array and deep-copy helpers for ownership/snapshot
  boundaries. Clojure collections are persistent; primitive arrays are
  mutable, so any snapshot/restore crossing must clone them.")

(def double-array-class (Class/forName "[D"))
(def long-array-class (Class/forName "[J"))
(def int-array-class (Class/forName "[I"))
(def object-array-class (Class/forName "[Ljava.lang.Object;"))

(defn primitive-array?
  [x]
  (or (instance? double-array-class x)
      (instance? long-array-class x)
      (instance? int-array-class x)))

(defn object-array? [x] (instance? object-array-class x))

(defn clone-array
  "Clone one primitive array preserving its component type."
  [x]
  (cond
    (instance? double-array-class x) (aclone ^doubles x)
    (instance? long-array-class x) (aclone ^longs x)
    (instance? int-array-class x) (aclone ^ints x)
    :else x))

(defn- none-like
  "What a copy of the map or set `x` begins with: `plain`, or if `x` is sorted, one that
  sorts alike."
  [x plain]
  (if (sorted? x) (with-meta (empty x) nil) plain))

(defn- clone-value* [x seen]
  (cond
    (primitive-array? x) (clone-array x)
    (object-array? x)
    (let [^objects a x]
      (if-let [c (get seen a)]
        c
        (let [^objects c (aclone a)]
          (.put seen a c)
          (dotimes [i (alength a)]
            (aset c i (clone-value* (aget a i) seen)))
          c)))
    (map? x) (into (none-like x {}) (for [[k v] x] [k (clone-value* v seen)]))
    (vector? x) (mapv #(clone-value* % seen) x)
    (list? x) (apply list (map #(clone-value* % seen) x))
    (set? x) (into (none-like x #{}) (map #(clone-value* % seen)) x)
    :else x))

(defn clone-value
  "Recursively copy maps/vectors/sets and primitive/object arrays; other
  immutable values are carried as-is. What is sorted stays sorted, and no
  metadata is carried. Object arrays are cloned depth-first with identity-map
  cycle protection. Used for snapshot/restore isolation."
  [x]
  (clone-value* x (java.util.IdentityHashMap.)))

(defn lower-bound
  "First index in sorted prefix [0,n) of `a` whose value is >= x."
  ^long [^longs a ^long n ^long x]
  (loop [lo 0 hi n]
    (if (< lo hi)
      (let [mid (bit-shift-right (+ lo hi) 1)]
        (if (< (aget a mid) x)
          (recur (inc mid) hi)
          (recur lo mid)))
      lo)))

(defn sorted-member?
  "True when x is in sorted prefix [0,n) of `a`."
  [^longs a ^long n ^long x]
  (loop [lo 0 hi (dec n)]
    (if (> lo hi)
      false
      (let [mid (bit-shift-right (+ lo hi) 1)
            v (aget a mid)]
        (cond (= v x) true
              (< v x) (recur (inc mid) hi)
              :else (recur lo (dec mid)))))))
