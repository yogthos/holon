(ns holon.columns.connections
  "Dendritic segments and synapses, modelled on NuPIC's
  SparseMatrixConnections as used by htmresearch's
  ApicalTiebreakTemporalMemory (AGPL-3.0).

  Performance rewrite: segments and synapses live in flat primitive arrays
  rather than persistent maps, and the per-timestep overlap computation is a
  jolt.native region (compiled to C by `jolt build`, JIT-compiled in dev):

    segment id -> cell        : seg-cell[seg] (-1 once destroyed)
    segment id -> synapse list: seg-head[seg], linked through syn-next
    synapse e                 : syn-pre[e], syn-perm[e], syn-next[e]
    presynaptic posting list  : pre-head[b] head, linked through syn-pre-next,
                                with derived syn-pre-prev reverse links for
                                O(1) unlink. The reverse links are cached out
                                of band keyed by the pre-head array, so the
                                connection map and checkpoint layout stay
                                unchanged; checkpoints/older connection maps
                                rebuild them lazily from pre-head/syn-pre-next.

  Ownership contract: a connection value is a handle to mutable arrays, not
  a snapshot. After any mutating call (create-segments, destroy-segment(s),
  adjust-synapses, adjust-active-synapses, grow-synapses-to-sample,
  create-and-grow-segments) only the returned value is valid; retained older
  values are invalid and must not be read or passed back in. Arrays alias
  between values until a capacity growth forks them, after which older maps
  freeze at a mid-state rather than representing a consistent snapshot.
  Activity scratch (active-input mask and stamp) is also kept in the
  connection value. Stale connection values are unsupported; kernel index
  guards exist only to avoid undefined reads on corrupt/stale input."
  (:require [holon.arrays :as arrays]
            [holon.rng :as rng]
            [jolt.native :refer [native defnative]]))

(set! *unchecked-math* true)

(def ^:private long-array-class (Class/forName "[J"))

(defnative sort-longs!
  [a n]
  (loop [gap (quot n 2)]
    (if (> gap 0)
      (do
        (loop [i gap]
          (if (< i n)
            (do
              (let [temp (aget a i)
                    j (loop [j i]
                        (if (and (>= j gap) (> (aget a (- j gap)) temp))
                          (do (aset a j (aget a (- j gap)))
                              (recur (- j gap)))
                          j))]
                (aset a j temp))
              (recur (inc i)))
            nil))
        (recur (quot gap 2)))
      nil)))

(defn- f32
  "Round a double to the nearest float32 value, matching the Real32 storage
  and arithmetic of nupic.core's SparseMatrixConnections."
  ^double [^double x]
  (double (float x)))

(defn empty-connections
  "A new connection set. `num-cells` is the number of cells that can own
  segments; `input-size` is the number of presynaptic input bits."
  [^long num-cells ^long input-size]
  (let [seg-cap 64
        syn-cap 1024]
    {:num-cells num-cells
     :input-size input-size
     :mask (long-array (max 1 input-size))
     :stamp (long-array [0])
     :seg-cap seg-cap
     :seg-count 0
     :seg-cell (long-array seg-cap)
     :seg-head (long-array seg-cap)
     :seg-syn-count (long-array seg-cap)
     :seg-last-used (long-array seg-cap)
     :seg-free-head (long-array [-1])
     :cell-seg-head (let [a (long-array num-cells)]
                      (java.util.Arrays/fill a -1)
                      a)
     :seg-cell-prev (let [a (long-array seg-cap)]
                      (java.util.Arrays/fill a -1)
                      a)
     :seg-cell-next (let [a (long-array seg-cap)]
                      (java.util.Arrays/fill a -1)
                      a)
     :syn-cap syn-cap
     :syn-count 0
     :syn-pre (long-array syn-cap)
     :syn-perm (double-array syn-cap)
     :syn-next (long-array syn-cap)
     :syn-seg (long-array syn-cap)
     :syn-pre-next (long-array syn-cap)
     :syn-free-head (long-array [-1])
     :pre-head (let [a (long-array (max 1 input-size))]
                 (java.util.Arrays/fill a -1)
                 a)
     :cell-seg-count (long-array num-cells)
     :gen-cell (long-array [1])}))

(defn check-conn!
  "One array read: reject a connection handle invalidated by an earlier
  call that returned a new connection map (capacity growth, synapse or
  segment creation/deletion). Readers do not call this, but who stores the
  connections has to."
  [conn]
  (when-let [^longs c (:gen-cell conn)]
    (when (zero? (aget c 0))
      (throw (ex-info "stale connection handle: an earlier mutation returned a new connection map; use the returned map"
                      {:stale true}))))
  conn)

(defn- fresh-conn [conn]
  (assoc conn :gen-cell (long-array [1])))

(defn- finish-conn
  "When a mutation returned a new map, invalidate the input handle's cell
  and give the result a fresh cell; in-place mutations (same object) keep
  their cell."
  [orig res]
  (if (identical? orig res)
    res
    (do
      (when-let [^longs c (:gen-cell orig)]
        (aset c 0 0))
      (fresh-conn res))))

(defn supersede
  "The same connections under a new handle. Nothing may be asked of the old one any
  more: it shares its arrays with the new one, so it would tell what that learned."
  [conn]
  (check-conn! conn)
  (when-let [^longs c (:gen-cell conn)]
    (aset c 0 0))
  (fresh-conn conn))

;; --- capacity growth ------------------------------------------------------------------------

(defn- copy-longs ^longs [^longs a ^long n]
  (let [b (long-array n)]
    (System/arraycopy a 0 b 0 (alength a))
    b))

(defn- copy-doubles ^doubles [^doubles a ^long n]
  (let [b (double-array n)]
    (System/arraycopy a 0 b 0 (alength a))
    b))

(def ^:private pre-prev-cache
  "Weak identity cache: pre-head long-array -> derived syn-pre-prev long-array.
  Keying by the pre-head array keeps derived reverse links out of the
  checkpointed connection map while letting mutations unlink posting-list
  entries in O(1). Entries are rebuilt lazily for restored/legacy maps."
  (java.util.WeakHashMap.))

(defn- rebuild-pre-prev
  "Rebuild reverse links from pre-head and syn-pre-next."
  ^longs [conn]
  (let [^longs phead (:pre-head conn)
        ^longs spn (:syn-pre-next conn)
        cap (long (:syn-cap conn))
        arr (long-array cap)]
    (java.util.Arrays/fill arr -1)
    (let [m (alength phead)]
      (loop [b 0]
        (if (< b m)
          (do
            (loop [e (aget phead b) prev -1 steps 0]
              (when (and (>= e 0) (< e cap) (< steps cap))
                (aset arr e prev)
                (let [nxt (aget spn e)]
                  (if (and (>= nxt 0) (< nxt cap))
                    (recur nxt e (inc steps))
                    nil))))
            (recur (inc b)))
          nil)))
    arr))

(defn- pre-prev-array
  "Derived syn-pre-prev array for `conn`, rebuilding/caching it when missing
  or when syn capacity grew."
  ^longs [conn]
  (let [key (:pre-head conn)
        cap (long (:syn-cap conn))
        cached (locking pre-prev-cache
                 (.get pre-prev-cache key))]
    (if (and cached (= (alength ^longs cached) cap))
      cached
      (let [arr (rebuild-pre-prev conn)]
        (locking pre-prev-cache
          (.put pre-prev-cache key arr))
        arr))))

(defn- cache-pre-prev!
  [conn ^longs arr]
  (locking pre-prev-cache
    (.put pre-prev-cache (:pre-head conn) arr))
  arr)

(defn- ensure-seg-capacity [conn ^long needed]
  (if (<= needed (long (:seg-cap conn)))
    conn
    (let [new-cap (loop [c (long (:seg-cap conn))]
                    (if (< c needed) (recur (* 2 c)) c))]
      (assoc conn
             :seg-cap new-cap
             :seg-cell (copy-longs (:seg-cell conn) new-cap)
             :seg-head (copy-longs (:seg-head conn) new-cap)
             :seg-syn-count (copy-longs (:seg-syn-count conn) new-cap)
             :seg-last-used (copy-longs (:seg-last-used conn) new-cap)
             :seg-cell-prev (copy-longs (:seg-cell-prev conn) new-cap)
             :seg-cell-next (copy-longs (:seg-cell-next conn) new-cap)))))

(defn- free-synapse-count ^long [conn ^long limit]
  (let [^longs fh (:syn-free-head conn)
        ^longs sn (:syn-next conn)]
    (loop [e (aget fh 0) c 0]
      (if (and (>= e 0) (< c limit))
        (recur (aget sn e) (inc c))
        c))))

(defn- ensure-syn-capacity [conn ^long needed]
  (if (<= needed (long (:syn-cap conn)))
    conn
    (let [^longs spp (pre-prev-array conn)
          old-cap (long (:syn-cap conn))
          new-cap (loop [c old-cap]
                    (if (< c needed) (recur (* 2 c)) c))
          new-spp (let [a (copy-longs spp new-cap)]
                    (dotimes [i (- new-cap old-cap)]
                      (aset a (+ old-cap i) -1))
                    a)]
      (cache-pre-prev! conn new-spp)
      (assoc conn
             :syn-cap new-cap
             :syn-pre (copy-longs (:syn-pre conn) new-cap)
             :syn-perm (copy-doubles (:syn-perm conn) new-cap)
             :syn-next (copy-longs (:syn-next conn) new-cap)
             :syn-seg (copy-longs (:syn-seg conn) new-cap)
             :syn-pre-next (copy-longs (:syn-pre-next conn) new-cap)))))

;; --- active-input mask ----------------------------------------------------------------------

(defn- mark-active-kernel [^longs mask ^longs active ^long stamp]
  (native [^longs mask ^longs active ^long stamp]
    (do
      (let [n (alength active)
            m (alength mask)]
        (loop [i 0]
          (if (< i n)
            (let [b (aget active i)]
              (if (and (>= b 0) (< b m))
                (do (aset mask b stamp) (recur (+ i 1)))
                (recur (+ i 1))))
            nil)))
      nil)))

(defn- mark-active!
  "Stamp every bit in `active-input` (a sorted long-array) in the mask.
  Returns the new stamp; zeros are not in any active input."
  ^long [conn ^longs active-input]
  (let [^longs st (:stamp conn)
        stamp (inc (aget st 0))
        _ (aset st 0 stamp)]
    (when (pos? (alength active-input))
      (mark-active-kernel (:mask conn) active-input stamp))
    stamp))

;; --- segment and synapse queries ------------------------------------------------------------

(defn cell-of [conn id]
  (let [c (aget ^longs (:seg-cell conn) (long id))]
    (when (>= c 0) c)))

(defn- seg-free-push!
  "Push dead segment `id` onto the intrusive free list (reusing seg-head as
  the free-next array, mirroring :syn-free-head/:syn-next)."
  [conn ^long id]
  (when-let [^longs fh (:seg-free-head conn)]
    (let [^longs sh (:seg-head conn)]
      (aset sh id (aget fh 0))
      (aset fh 0 id))))

(defn- seg-cell-link!
  "Push live segment `id` onto cell `cell`'s doubly linked segment list."
  [conn ^long id ^long cell]
  (let [^longs csh (:cell-seg-head conn)
        ^longs scp (:seg-cell-prev conn)
        ^longs scn (:seg-cell-next conn)
        head (aget csh cell)]
    (aset scp id -1)
    (aset scn id head)
    (when (>= head 0)
      (aset scp head id))
    (aset csh cell id)))

(defn- seg-cell-unlink!
  "Unlink live segment `id` from its owning cell's segment list in O(1)."
  [conn ^long id ^long cell]
  (when-let [^longs csh (:cell-seg-head conn)]
    (let [^longs scp (:seg-cell-prev conn)
          ^longs scn (:seg-cell-next conn)
          prev (aget scp id)
          next (aget scn id)]
      (if (>= prev 0)
        (aset scn prev next)
        (when (and (>= cell 0) (< cell (alength csh)))
          (aset csh cell next)))
      (when (>= next 0)
        (aset scp next prev))
      (aset scp id -1)
      (aset scn id -1))))

(defn create-segments
  "Create an empty segment on each cell. Reuses destroyed segment ids from
  the O(1) intrusive free list (`seg-free-head` linked through free slots'
  seg-head values) and links live segments into per-cell lists. Mutates arrays
  in `conn`; returns [conn' new-segment-ids], and only the returned map is
  valid afterwards."
  [conn cells]
  (check-conn! conn)
  (let [orig conn
        cells (vec cells)
        k (count cells)
        n0 (long (:seg-count conn))
        ^longs fh (:seg-free-head conn)
        ^longs sh0 (:seg-head conn)
        ids (long-array k)
        found (loop [f 0]
                (if (and (< f k) (>= (aget fh 0) 0))
                  (let [id (aget fh 0)]
                    (aset fh 0 (aget sh0 id))
                    (aset ids f id)
                    (recur (inc f)))
                  f))
        need (- k found)
        n1 (+ n0 need)
        conn (ensure-seg-capacity conn n1)
        ^longs sc (:seg-cell conn)
        ^longs sh (:seg-head conn)
        ^longs ssc (:seg-syn-count conn)
        ^longs slu (:seg-last-used conn)
        ^longs csc (:cell-seg-count conn)]
    (dotimes [j need] (aset ids (+ found j) (+ n0 j)))
    (dotimes [i k]
      (let [id (aget ids i)
            cell (long (nth cells i))]
        (aset sc id cell)
        (aset sh id -1)
        (aset ssc id 0)
        (aset slu id 0)
        (seg-cell-link! conn id cell)
        (aset csc cell (+ (aget csc cell) 1))))
    [(finish-conn orig (assoc conn :seg-count n1)) ids]))

(defn- remove-synapse!
  "Destroy synapse `e`: unlink it from its presynaptic posting list in O(1)
  through syn-pre-prev/syn-pre-next, mark it dead, and push it on the free
  list."
  [^longs phead ^longs sp ^longs spp ^longs spn ^longs sn ^longs sseg ^doubles sper ^longs fh ^long e]
  (aset sseg e -1)
  (aset sper e 0.0)
  (let [pre (aget sp e)]
    (when (and (>= pre 0) (< pre (alength phead)))
      (let [prev (aget spp e)
            next (aget spn e)]
        (if (>= prev 0)
          (when (< prev (alength spn))
            (aset spn prev next))
          (aset phead pre next))
        (when (>= next 0)
          (when (< next (alength spp))
            (aset spp next prev))))))
  (aset spp e -1)
  (aset spn e -1)
  (let [prev-free (aget fh 0)]
    (aset sn e prev-free)
    (aset fh 0 e)))

(defn- destroy-segment-inplace!
  [conn ^longs spp id]
  (let [id (long id)
        ^longs sc (:seg-cell conn)
        ^longs sh (:seg-head conn)
        ^longs sn (:syn-next conn)
        ^longs sp (:syn-pre conn)
        ^longs spn (:syn-pre-next conn)
        ^longs phead (:pre-head conn)
        ^longs sseg (:syn-seg conn)
        ^doubles sper (:syn-perm conn)
        ^longs fh (:syn-free-head conn)
        ^longs ssc (:seg-syn-count conn)
        ^longs csc (:cell-seg-count conn)
        c (aget sc id)]
    (when (>= c 0)
      (loop [e (aget sh id)]
        (when (>= e 0)
          (let [next-e (aget sn e)]
            (remove-synapse! phead sp spp spn sn sseg sper fh e)
            (recur next-e))))
      (seg-cell-unlink! conn id c)
      (aset ssc id 0)
      (aset sc id -1)
      (aset sh id -1)
      (when (< c (alength csc))
        (aset csc c (dec (aget csc c))))
      (seg-free-push! conn id))
    (when (>= c 0) true)
    ))

(defn destroy-segment
  "Destroy segment `id`. Mutates arrays in `conn`; only the returned value is
  valid afterwards (the old handle is invalidated)."
  [conn id]
  (check-conn! conn)
  (let [spp (pre-prev-array conn)
        changed? (destroy-segment-inplace! conn spp id)]
    (if changed?
      (do (when-let [^longs c (:gen-cell conn)] (aset c 0 0))
          (fresh-conn conn))
      conn)))

(defn- destroy-cell-chain! [conn ^longs spp ^longs csh ^longs scn ^long cell]
  (let [head (aget csh cell)]
    (when (>= head 0)
      (loop [id (long head)]
        (when (>= id 0)
          (let [next-id (aget scn id)]
            (destroy-segment-inplace! conn spp id)
            (recur (long next-id)))))
      true)))

(defn- destroy-linked-dead! [conn ^longs spp ^longs csh ^longs scn dead]
  (loop [cs (seq (sort dead)) changed? false]
    (if cs
      (let [cell (long (first cs))
            changed (if (and (>= cell 0) (< cell (alength csh)))
                      (if (destroy-cell-chain! conn spp csh scn cell)
                        true changed?)
                      changed?)]
        (recur (next cs) changed))
      changed?)))

(defn- destroy-scan-dead! [conn ^longs spp dead]
  (let [n (long (:seg-count conn))
        ^longs sc (:seg-cell conn)]
    (loop [i 0 changed? false]
      (if (< i n)
        (let [c (aget sc i)
              ch (if (and (>= c 0) (contains? dead c))
                   (do (destroy-segment-inplace! conn spp i) true)
                   changed?)]
          (recur (inc i) ch))
        changed?))))

(defn destroy-segments-for-cells
  "Destroy every segment belonging to a cell in `dead`. Uses per-cell segment
  links when available (visiting only segments of dead cells) and falls back
  to a scan for legacy maps. Mutates arrays in `conn`; only the returned value
  is valid afterwards (the old handle is invalidated when anything was
  destroyed)."
  [conn dead]
  (check-conn! conn)
  (if (empty? dead)
    conn
    (let [orig conn
          spp (pre-prev-array conn)
          dead (set (map long dead))
          ^longs csh (:cell-seg-head conn)
          ^longs scn (:seg-cell-next conn)
          changed? (if (and csh scn)
                     (destroy-linked-dead! conn spp csh scn dead)
                     (destroy-scan-dead! conn spp dead))]
      (if changed?
        (finish-conn orig (assoc conn :gen-cell (long-array [1])))
        orig))))

;; --- overlap computation (native region) ----------------------------------------------------

(defn- activity-kernel
  "Posting-list overlap kernel (like SparseMatrixConnections' sparse
  active-input multiply). For each active presynaptic bit b, walk every
  synapse e in b's posting list (pre-head[b], syn-pre-next[e]); add to
  pot[syn-seg[e]] and, when perm >= cp, to con[syn-seg[e]]. Destroyed
  segments (seg-cell < 0) are skipped. Indices are bounded against the arrays
  so stale/corrupt input fails safe instead of reading out of bounds."
  [^longs pre-head ^longs syn-pre-next ^longs syn-seg ^longs seg-cell ^doubles syn-perm
   ^longs active ^longs pot ^longs con ^double cp ^long n ^long sn ^long seg-n]
  (native ^:hold-gc [^longs pre-head ^longs syn-pre-next ^longs syn-seg ^longs seg-cell ^doubles syn-perm
                     ^longs active ^longs pot ^longs con ^double cp ^long n ^long sn ^long seg-n]
    (let [m (alength pre-head)
          na (alength active)]
      (loop [i 0]
        (if (< i na)
          (do
            (let [b (aget active i)]
              (if (and (>= b 0) (< b m))
                (loop [e (aget pre-head b)]
                  (if (and (>= e 0) (< e sn))
                    (let [s (aget syn-seg e)]
                      (if (and (>= s 0) (< s seg-n) (>= (aget seg-cell s) 0))
                        (do
                          (aset pot s (+ (aget pot s) 1))
                          (if (>= (aget syn-perm e) cp)
                            (aset con s (+ (aget con s) 1))
                            nil)
                          (recur (aget syn-pre-next e)))
                        (recur (aget syn-pre-next e))))
                    nil))
                nil))
            (recur (+ i 1)))
          nil)))))

(defn activity
  "Active-synapse overlaps for every segment against `active-input` (a sorted
  long-array of input bit indices).

  Returns {:potential long-array :connected long-array}, each indexed by
  segment id. Potential counts every synapse whose presynaptic cell is active;
  connected counts only those with permanence >= connected-perm."
  [conn ^longs active-input ^double connected-perm]
  (let [n (long (:seg-count conn))
        pot (long-array n)
        con (long-array n)
        cp (f32 (double connected-perm))
        ^longs syn-seg (:syn-seg conn)
        ^longs syn-spn (:syn-pre-next conn)
        ^doubles syn-perm (:syn-perm conn)
        sn (long (min (long (:syn-count conn))
                      (min (alength syn-seg)
                           (min (alength syn-spn) (alength syn-perm)))))
        seg-n (long (min n (alength (:seg-cell conn))))]
    (when (and (pos? n) (pos? (alength active-input)))
      (activity-kernel (:pre-head conn) syn-spn syn-seg
                       (:seg-cell conn) syn-perm
                       active-input pot con cp n sn seg-n))
    {:potential pot :connected con}))

(defn- segment-overlaps-kernel
  [^longs seg-ids ^longs seg-head ^longs syn-next ^longs syn-pre
   ^doubles syn-perm ^longs mask ^long lo ^longs pot ^longs con ^double cp]
  (native [^longs seg-ids ^longs seg-head ^longs syn-next ^longs syn-pre
           ^doubles syn-perm ^longs mask ^long lo ^longs pot ^longs con ^double cp]
    (let [k (alength seg-ids) span (alength mask) cap (alength syn-pre)]
      (loop [i 0]
        (if (< i k)
          (let [id (aget seg-ids i)]
            (loop [e (aget seg-head id)]
              (if (and (>= e 0) (< e cap))
                (let [b (- (aget syn-pre e) lo)]
                  (if (and (>= b 0) (< b span) (= 1 (aget mask b)))
                    (do (aset pot id (+ (aget pot id) 1))
                        (if (>= (aget syn-perm e) cp)
                          (do (aset con id (+ (aget con id) 1)) nil)
                          nil))
                    nil)
                  (recur (aget syn-next e)))
                nil))
            (recur (+ i 1)))
          nil)))))

(defn segment-overlaps
  "As `activity`, but only for the live segments `seg-ids`; the other entries
  stay zero. Cheap when an input reaches many segments and few are of
  interest."
  [conn ^longs seg-ids ^longs active-input ^double connected-perm]
  (let [n (long (:seg-count conn))
        pot (long-array n)
        con (long-array n)
        k (alength active-input)]
    (when (and (pos? k) (pos? (alength seg-ids)))
      (let [lo (aget active-input 0)
            mask (long-array (inc (- (aget active-input (dec k)) lo)))]
        (dotimes [i k] (aset mask (- (aget active-input i) lo) 1))
        (segment-overlaps-kernel seg-ids (:seg-head conn) (:syn-next conn)
                                 (:syn-pre conn) (:syn-perm conn) mask lo
                                 pot con (f32 connected-perm))))
    {:potential pot :connected con}))

(defn- indices-where-kernel [^longs arr ^long threshold ^long n]
  (native [^longs arr ^long threshold ^long n]
    (let [cnt (loop [i 0 c 0]
                (if (< i n)
                  (recur (+ i 1) (if (>= (aget arr i) threshold) (+ c 1) c))
                  c))
          out (long-array cnt)]
      (loop [i 0 j 0]
        (if (< i n)
          (if (>= (aget arr i) threshold)
            (do (aset out j i)
                (recur (+ i 1) (+ j 1)))
            (recur (+ i 1) j))
          out)))))

(defn indices-where
  "Sorted long-array of indices i where (>= (aget arr i) threshold)."
  ^longs [^longs arr ^long threshold]
  (let [n (alength arr)]
    (if (pos? n)
      (indices-where-kernel arr threshold n)
      (long-array 0))))

(defn- sorted-longs ^longs [^longs raw ^long cnt]
  (if (zero? cnt)
    (long-array 0)
    (let [tmp (java.util.Arrays/copyOf raw (int cnt))]
      (java.util.Arrays/sort tmp)
      tmp)))

;; --- recall: overlaps of the matching segments only ---------------------------

(defn recall-scratch
  "Working space for `recall` on `conn`: `old` if it is still large enough.
  Ask again after adding segments. It holds nothing between calls, but must
  not be used by two threads at once."
  ([conn] (recall-scratch conn nil))
  ([conn old]
   (let [cap (alength ^longs (:seg-cell conn))]
     (if (and old (>= (alength ^longs (:counts old)) cap))
       old
       {:counts (long-array cap) :touched (long-array cap)}))))

(defn- count-touched-kernel
  "Add up overlaps like `activity-kernel`, listing each segment the first time
  it is reached. out[0] is how many were listed, out[1] the synapses walked."
  [^longs pre-head ^longs syn-pre-next ^longs syn-seg ^longs seg-cell ^doubles syn-perm
   ^longs active ^longs counts ^longs touched ^longs out ^double cp ^long sn ^long seg-n]
  (native ^:hold-gc [^longs pre-head ^longs syn-pre-next ^longs syn-seg ^longs seg-cell ^doubles syn-perm
                     ^longs active ^longs counts ^longs touched ^longs out ^double cp ^long sn ^long seg-n]
    (let [m (alength pre-head)
          na (alength active)]
      (loop [i 0]
        (if (< i na)
          (do
            (let [b (aget active i)]
              (if (and (>= b 0) (< b m))
                (loop [e (aget pre-head b)]
                  (if (and (>= e 0) (< e sn))
                    (let [s (aget syn-seg e)]
                      (aset out 1 (+ (aget out 1) 1))
                      (if (and (>= s 0) (< s seg-n) (>= (aget seg-cell s) 0)
                               (>= (aget syn-perm e) cp))
                        (do
                          (if (= 0 (aget counts s))
                            (do (aset touched (aget out 0) s)
                                (aset out 0 (+ (aget out 0) 1))
                                nil)
                            nil)
                          (aset counts s (+ (aget counts s) 1))
                          (recur (aget syn-pre-next e)))
                        (recur (aget syn-pre-next e))))
                    nil))
                nil))
            (recur (+ i 1)))
          nil)))))

(defn- keep-matches-kernel
  "Move the listed segments with enough overlap to the front of `touched`.
  Returns how many there are."
  ^long [^longs counts ^longs touched ^long n ^long threshold]
  (native [^longs counts ^longs touched ^long n ^long threshold]
    (loop [i 0 k 0]
      (if (< i n)
        (let [s (aget touched i)]
          (if (>= (aget counts s) threshold)
            (do (aset touched i (aget touched k))
                (aset touched k s)
                (recur (+ i 1) (+ k 1)))
            (recur (+ i 1) k)))
        k))))

(defn- take-counts-kernel
  "Copy the overlaps of `segments`, then clear all counts that were used."
  [^longs counts ^longs touched ^longs segments ^longs overlaps ^long n]
  (native [^longs counts ^longs touched ^longs segments ^longs overlaps ^long n]
    (let [k (alength segments)]
      (dotimes [i k] (aset overlaps i (aget counts (aget segments i))))
      (dotimes [i n] (aset counts (aget touched i) 0)))))

(defn recall
  "The segments that at least `threshold` active inputs reach through synapses
  of permanence `connected-perm` or more, found from the active bits alone.
  Same overlaps as `activity`, but the work follows the number of synapses on
  the active bits, not the number of segments stored. `scratch` comes from
  `recall-scratch`.

  Returns {:segments sorted ids, :overlaps in the same order, :walked synapses
  walked, :touched segments reached}."
  [conn scratch ^longs active-input ^double connected-perm ^long threshold]
  (check-conn! conn)
  (when-not (pos? threshold)
    (throw (ex-info "recall needs a positive threshold" {:threshold threshold})))
  (let [seg-n (long (min (long (:seg-count conn)) (alength ^longs (:seg-cell conn))))
        ^longs syn-spn (:syn-pre-next conn)
        ^doubles syn-perm (:syn-perm conn)
        sn (long (min (long (:syn-count conn)) (alength syn-spn) (alength syn-perm)))
        ^longs counts (:counts scratch)
        ^longs touched (:touched scratch)
        _ (when (< (alength counts) seg-n)
            (throw (ex-info "recall scratch is too small for this memory"
                            {:segments seg-n :scratch (alength counts)})))
        out (long-array 2)]
    (when (and (pos? seg-n) (pos? (alength active-input)))
      (count-touched-kernel (:pre-head conn) syn-spn (:syn-seg conn) (:seg-cell conn)
                            syn-perm active-input counts touched out
                            (f32 connected-perm) sn seg-n))
    (let [n (aget out 0)
          k (keep-matches-kernel counts touched n threshold)
          segments (sorted-longs touched k)
          overlaps (long-array k)]
      (take-counts-kernel counts touched segments overlaps n)
      {:segments segments :overlaps overlaps :touched n :walked (aget out 1)})))

(defn- map-cells-region
  "Collect live cells owning segments in `ids`, sorted and unique. Segment ids
  outside [0, seg-count) or owned by a dead cell are skipped silently."
  [^longs sc ^longs ids]
  (native ^:hold-gc [^longs sc ^longs ids]
    (let [n (alength ids)
          ns (alength sc)
          raw (long-array n)
          c (loop [i 0 k 0]
              (if (< i n)
                (let [id (aget ids i)]
                  (if (and (>= id 0) (< id ns))
                    (let [cell (aget sc id)]
                      (if (>= cell 0)
                        (do (aset raw k cell) (recur (inc i) (inc k)))
                        (recur (inc i) k)))
                    (recur (inc i) k)))
                k))]
      (if (zero? c)
        (long-array 0)
        (do
          (sort-longs! raw c)
          (let [w (loop [i 1 w 1]
                    (if (< i c)
                      (let [v (aget raw i)]
                        (if (= v (aget raw (- w 1)))
                          (recur (inc i) w)
                          (do (aset raw w v) (recur (inc i) (inc w)))))
                      w))
                res (long-array w)]
            (loop [i 0]
              (if (< i w)
                (do (aset res i (aget raw i)) (recur (inc i)))
                nil))
            res))))))

(defn map-segments-to-cells
  "Unique, sorted cells that own the given segments. Segment ids that are
  negative or beyond the connection's segment table, or that belong to no
  live cell (negative cell id), are skipped."
  ^longs [conn seg-ids]
  (let [^longs ids seg-ids]
    (if (zero? (alength ids))
      (long-array 0)
      (map-cells-region (:seg-cell conn) ids))))

(defn- sorted-unique-cells ^longs [cells]
  (if (instance? long-array-class cells)
    (let [^longs arr cells
          n (alength arr)
          sorted? (loop [i 1]
                    (if (< i n)
                      (if (< (aget arr (dec i)) (aget arr i))
                        (recur (inc i))
                        false)
                      true))]
      (if sorted?
        arr
        (let [s (java.util.Arrays/copyOf arr n)
              _ (sort-longs! s n)
              w (loop [i 1 w 1]
                  (if (< i n)
                    (let [v (aget s i)]
                      (if (= v (aget s (- w 1)))
                        (recur (inc i) w)
                        (do (aset s w v) (recur (inc i) (inc w)))))
                    w))]
          (if (= w n) s (java.util.Arrays/copyOf s (int w))))))
    (let [n (count cells)
          a (long-array n)
          k (loop [xs (seq cells) i 0]
              (if xs
                (do (aset a i (long (first xs)))
                    (recur (next xs) (inc i)))
                i))]
      (if (zero? k)
        (long-array 0)
        (let [s (java.util.Arrays/copyOf a (int k))
              _ (sort-longs! s k)
              w (loop [i 1 w 1]
                  (if (< i k)
                    (let [v (aget s i)]
                      (if (= v (aget s (- w 1)))
                        (recur (inc i) w)
                        (do (aset s w v) (recur (inc i) (inc w)))))
                    w))]
          (if (= w k) s (java.util.Arrays/copyOf s (int w))))))))

(defn filter-segments-by-cell
  "Sorted segment ids whose cell is in `cells`."
  ^longs [conn seg-ids cells]
  (let [^longs ids seg-ids
        n (alength ids)
        ^longs sc (:seg-cell conn)
        cs (sorted-unique-cells cells)
        nc (alength cs)
        sorted? (loop [i 1]
                  (if (< i n)
                    (if (<= (aget ids (dec i)) (aget ids i))
                      (recur (inc i))
                      false)
                    true))
        raw (long-array n)
        cnt (loop [i 0 k 0]
              (if (< i n)
                (let [id (aget ids i)
                      c (aget sc id)]
                  (if (and (>= c 0) (arrays/sorted-member? cs nc c))
                    (do (aset raw k id) (recur (inc i) (inc k)))
                    (recur (inc i) k)))
                k))]
    (if (zero? cnt)
      (long-array 0)
      (let [out (if (= cnt n) raw (java.util.Arrays/copyOf raw (int cnt)))]
        (when-not sorted?
          (sort-longs! out cnt))
        out))))

(defn- sort-longs ^longs [^longs a]
  (if (zero? (alength a)) a (do (sort-longs! a (alength a)) a)))

(defn map-segments-to-synapse-counts
  "Synapse count for each segment id in `seg-ids`, as a map id -> count."
  [conn seg-ids]
  (let [^longs ssc (:seg-syn-count conn)]
    (into {} (map (fn [id] [(long id) (aget ssc (long id))])) seg-ids)))

(defn choose-best-segment-per-cell
  "For each cell in `cells`, choose its segment in `matching-segments` with
  the largest potential overlap; ties go to the first (lowest id)."
  ^longs [conn cells matching-segments ^longs overlaps]
  (let [^longs sc (:seg-cell conn)
        cs (sorted-unique-cells cells)
        nc (alength cs)
        best (long-array nc)
        _ (dotimes [i nc] (aset best i -1))
        ^longs ms matching-segments
        nm (alength ms)]
    (loop [i 0]
      (if (< i nm)
        (let [id (aget ms i)
              c (aget sc id)]
          (if (>= c 0)
            (let [ci (loop [lo 0 hi (dec nc)]
                       (if (> lo hi)
                         -1
                         (let [mid (bit-shift-right (+ lo hi) 1)
                               v (aget cs mid)]
                           (cond (= v c) mid (< v c) (recur (inc mid) hi)
                                 :else (recur lo (dec mid))))))]
              (when (>= ci 0)
                (let [cur (aget best ci)]
                  (when (or (neg? cur) (> (aget overlaps id) (aget overlaps cur)))
                    (aset best ci id)))))
            nil)
          (recur (inc i)))
        nil))
    (let [out (long-array nc)
          cnt (loop [i 0 k 0]
                (if (< i nc)
                  (let [v (aget best i)]
                    (if (>= v 0)
                      (do (aset out k v) (recur (inc i) (inc k)))
                      (recur (inc i) k)))
                  k))]
      (sort-longs (java.util.Arrays/copyOf out (int cnt))))))

(defn choose-best-segment-per-column
  "For each column covered by `matching-cells`, choose the matching segment
  with the largest potential overlap; ties go to the lowest id."
  ^longs [conn matching-cells matching-segments ^longs overlaps ^long cells-per-column]
  (let [^longs sc (:seg-cell conn)
        cpc (long cells-per-column)
        cs (sorted-unique-cells matching-cells)
        nc (alength cs)
        col-idx (long-array nc)
        ncols (loop [i 0 k 0]
                (if (< i nc)
                  (let [col (quot (aget cs i) cpc)]
                    (if (and (pos? k) (= col (aget col-idx (dec k))))
                      (recur (inc i) k)
                      (do (aset col-idx k col) (recur (inc i) (inc k)))))
                  k))
        col-best (long-array ncols)
        _ (dotimes [i ncols] (aset col-best i -1))
        ^longs ms matching-segments
        nm (alength ms)]
    (loop [i 0]
      (if (< i nm)
        (let [id (aget ms i)
              c (aget sc id)]
          (if (and (>= c 0)
                   (loop [lo 0 hi (dec nc)]
                     (if (> lo hi)
                       false
                       (let [mid (bit-shift-right (+ lo hi) 1)
                             v (aget cs mid)]
                         (cond (= v c) true (< v c) (recur (inc mid) hi)
                               :else (recur lo (dec mid)))))))
            (let [col (quot c cpc)
                  ci (loop [lo 0 hi (dec ncols)]
                       (if (> lo hi)
                         -1
                         (let [mid (bit-shift-right (+ lo hi) 1)
                               v (aget col-idx mid)]
                           (cond (= v col) mid (< v col) (recur (inc mid) hi)
                                 :else (recur lo (dec mid))))))]
              (when (>= ci 0)
                (let [cur (aget col-best ci)]
                  (when (or (neg? cur)
                            (> (aget overlaps id) (aget overlaps cur))
                            (and (= (aget overlaps id) (aget overlaps cur))
                                 (< c (aget sc cur))))
                    (aset col-best ci id)))))
            nil)
          (recur (inc i)))
        nil))
    (let [out (long-array ncols)
          cnt (loop [i 0 k 0]
                (if (< i ncols)
                  (let [v (aget col-best i)]
                    (if (>= v 0)
                      (do (aset out k v) (recur (inc i) (inc k)))
                      (recur (inc i) k)))
                  k))]
      (sort-longs (java.util.Arrays/copyOf out (int cnt))))))

(defn cells-with-fewest-segments
  "For each column in `columns`, pick one live cell with the fewest segments,
  breaking ties uniformly at random with rng."
  ^longs [conn rng columns ^long cells-per-column dead-cells]
  (let [^longs csc (:cell-seg-count conn)
        ^longs cols (if (instance? long-array-class columns)
                      columns
                      (let [n (count columns)
                            a (long-array n)]
                        (loop [xs (seq columns) i 0]
                          (if xs
                            (do (aset a i (long (first xs)))
                                (recur (next xs) (inc i)))
                            a))))
        ncols (alength cols)
        ^longs dead (if (instance? long-array-class dead-cells)
                      (let [^longs d dead-cells
                            n (alength d)
                            sorted? (loop [i 1]
                                      (if (< i n)
                                        (if (<= (aget d (dec i)) (aget d i))
                                          (recur (inc i))
                                          false)
                                        true))]
                        (if sorted?
                          d
                          (let [s (java.util.Arrays/copyOf d n)]
                            (sort-longs! s n)
                            s)))
                      (let [n (count dead-cells)]
                        (if (zero? n)
                          (long-array 0)
                          (let [a (long-array n)]
                            (loop [xs (seq dead-cells) i 0]
                              (if xs
                                (do (aset a i (long (first xs)))
                                    (recur (next xs) (inc i)))
                                nil))
                            (sort-longs! a n)
                            a))))
        nd (alength dead)
        out (long-array ncols)
        cnt (loop [ci 0 k 0]
              (if (< ci ncols)
                (let [col (aget cols ci)
                      start (* (long col) (long cells-per-column))
                      end (+ start (long cells-per-column))
                      d0 (if (zero? nd) 0 (arrays/lower-bound dead nd start))]
                  (if (zero? nd)
                    (let [minc (loop [c start m 9223372036854775807]
                                 (if (< c end)
                                   (let [v (aget csc c)]
                                     (recur (inc c) (if (< v m) v m)))
                                   m))
                          nties (loop [c start t 0]
                                  (if (< c end)
                                    (recur (inc c) (if (= (aget csc c) minc) (inc t) t))
                                    t))]
                      (if (pos? nties)
                        (let [pick (rng/next-int! rng nties)
                              chosen (loop [c start seen 0]
                                       (if (< c end)
                                         (if (= (aget csc c) minc)
                                           (if (= seen pick) c (recur (inc c) (inc seen)))
                                           (recur (inc c) seen))
                                         -1))]
                          (aset out k chosen)
                          (recur (inc ci) (inc k)))
                        (recur (inc ci) k)))
                    (let [[minc nties]
                          (loop [c start d d0 m 9223372036854775807 t 0]
                            (if (< c end)
                              (let [d (loop [d d]
                                        (if (and (< d nd) (< (aget dead d) c))
                                          (recur (inc d))
                                          d))]
                                (if (and (< d nd) (= (aget dead d) c))
                                  (recur (inc c) (inc d) m t)
                                  (let [v (aget csc c)]
                                    (cond (< v m) (recur (inc c) d v 1)
                                          (= v m) (recur (inc c) d m (inc t))
                                          :else (recur (inc c) d m t)))))
                              [m t]))]
                      (if (pos? nties)
                        (let [pick (rng/next-int! rng nties)
                              chosen (loop [c start d d0 seen 0]
                                       (if (< c end)
                                         (let [d (loop [d d]
                                                   (if (and (< d nd) (< (aget dead d) c))
                                                     (recur (inc d))
                                                     d))]
                                           (if (and (< d nd) (= (aget dead d) c))
                                             (recur (inc c) (inc d) seen)
                                             (if (= (aget csc c) minc)
                                               (if (= seen pick) c (recur (inc c) d (inc seen)))
                                               (recur (inc c) d seen))))
                                         -1))]
                          (aset out k chosen)
                          (recur (inc ci) (inc k)))
                        (recur (inc ci) k)))))
                k))]
    (if (= cnt ncols) out (java.util.Arrays/copyOf out (int cnt)))))

;; --- learning updates -----------------------------------------------------------------------

(defn adjust-synapses
  "On each segment in `seg-ids`: active synapses (presynaptic cell in
  `active-input`) change by +inc, all other synapses by +dec (negative to
  depress). Permanences are clipped to [0, 1] and any synapse that reaches
  0.0 is destroyed (unlinked from its segment and posting list, and its slot
  can be reused). Mutates `conn` in place; only the returned value is valid
  afterwards."
  [conn ^longs seg-ids ^longs active-input ^double inc-amt ^double dec-amt]
  (check-conn! conn)
  (let [spp (pre-prev-array conn)
        stamp (mark-active! conn active-input)
        ^longs mask (:mask conn)
        ^longs sh (:seg-head conn)
        ^longs sp (:syn-pre conn)
        ^doubles sper (:syn-perm conn)
        ^longs sn (:syn-next conn)
        ^longs sseg (:syn-seg conn)
        ^longs spn (:syn-pre-next conn)
        ^longs phead (:pre-head conn)
        ^longs fh (:syn-free-head conn)
        ^longs ssc (:seg-syn-count conn)
        n (alength seg-ids)]
    (dotimes [k n]
      (let [id (aget seg-ids k)]
        (loop [e (aget sh id) head -1 cnt 0]
          (if (>= e 0)
            (let [next-e (aget sn e)
                  p (aget sper e)
                  p' (f32 (max 0.0 (min 1.0 (if (= (aget mask (aget sp e)) stamp)
                                              (+ p (f32 inc-amt))
                                              (+ p (f32 dec-amt))))))]
              (if (> p' 0.0)
                (do (aset sper e p')
                    (aset sn e head)
                    (recur next-e e (inc cnt)))
                (do (remove-synapse! phead sp spp spn sn sseg sper fh e)
                    (recur next-e head cnt))))
            (do (aset sh id head)
                (aset ssc id cnt)))))))
  conn)

(defn adjust-synapses-by-input
  "On each segment in `seg-ids`, change every synapse by the amount `deltas`
  holds for its presynaptic cell. Permanences are clipped to [0, 1] and any synapse that reaches
  0.0 is destroyed (unlinked from its segment and posting list, and its slot
  can be reused). `rates` holds a factor for each segment ID, 1 if it is nil.
  Mutates `conn` in place; only the returned value is valid afterwards."
  ([conn seg-ids deltas] (adjust-synapses-by-input conn seg-ids deltas nil))
  ([conn ^longs seg-ids ^doubles deltas ^doubles rates]
  (check-conn! conn)
  (let [spp (pre-prev-array conn)
        ^longs sh (:seg-head conn)
        ^longs sp (:syn-pre conn)
        ^doubles sper (:syn-perm conn)
        ^longs sn (:syn-next conn)
        ^longs sseg (:syn-seg conn)
        ^longs spn (:syn-pre-next conn)
        ^longs phead (:pre-head conn)
        ^longs fh (:syn-free-head conn)
        ^longs ssc (:seg-syn-count conn)
        n (alength seg-ids)]
    (dotimes [k n]
      (let [id (aget seg-ids k)
            rate (if (nil? rates) 1.0 (aget rates id))]
        (loop [e (aget sh id) head -1 cnt 0]
          (if (>= e 0)
            (let [next-e (aget sn e)
                  p (aget sper e)
                  p' (f32 (max 0.0 (min 1.0 (+ p (f32 (* rate (aget deltas (aget sp e))))))))]
              (if (> p' 0.0)
                (do (aset sper e p')
                    (aset sn e head)
                    (recur next-e e (inc cnt)))
                (do (remove-synapse! phead sp spp spn sn sseg sper fh e)
                    (recur next-e head cnt))))
            (do (aset sh id head)
                (aset ssc id cnt)))))))
   conn))

(defn adjust-active-synapses
  "Like adjust-synapses, but only synapses whose presynaptic cell is active
  are changed (used to punish incorrect predictions). Synapses that reach
  0.0 are destroyed, as in adjust-synapses. Mutates `conn` in place; only the
  returned value is valid afterwards."
  [conn ^longs seg-ids ^longs active-input ^double delta]
  (check-conn! conn)
  (let [spp (pre-prev-array conn)
        stamp (mark-active! conn active-input)
        ^longs mask (:mask conn)
        ^longs sh (:seg-head conn)
        ^longs sp (:syn-pre conn)
        ^doubles sper (:syn-perm conn)
        ^longs sn (:syn-next conn)
        ^longs sseg (:syn-seg conn)
        ^longs spn (:syn-pre-next conn)
        ^longs phead (:pre-head conn)
        ^longs fh (:syn-free-head conn)
        ^longs ssc (:seg-syn-count conn)
        n (alength seg-ids)]
    (dotimes [k n]
      (let [id (aget seg-ids k)]
        (loop [e (aget sh id) head -1 cnt 0]
          (if (>= e 0)
            (let [next-e (aget sn e)
                  p (aget sper e)
                  p' (if (= (aget mask (aget sp e)) stamp)
                       (f32 (max 0.0 (min 1.0 (+ p (f32 delta)))))
                       p)]
              (if (> p' 0.0)
                (do (aset sper e p')
                    (aset sn e head)
                    (recur next-e e (inc cnt)))
                (do (remove-synapse! phead sp spp spn sn sseg sper fh e)
                    (recur next-e head cnt))))
            (do (aset sh id head)
                (aset ssc id cnt)))))))
  conn)

(defn add-synapses
  "Add synapses to segment `id` in `conn` from `pre-ids` with permanences
  `perms` (parallel sequences, same length), skipping any presynaptic id
  already present on the segment or repeated within `pre-ids`. Mutates arrays
  in `conn`; returns the updated connections (only the returned value is valid
  afterwards)."
  [conn id pre-ids perms]
  (check-conn! conn)
  (let [orig conn
        id (long id)
        n (count pre-ids)
        ^longs sc (:seg-cell conn)]
    (if (or (zero? n) (< (aget sc id) 0))
      conn
      (let [^longs sh0 (:seg-head conn)
            ^longs sp0 (:syn-pre conn)
            ^longs sn0 (:syn-next conn)
            existing (loop [e (aget sh0 id) s #{}]
                       (if (>= e 0)
                         (recur (aget sn0 e) (conj s (aget sp0 e)))
                         s))
            ;; dedupe against existing synapses and earlier picks in this call
            picked (loop [i 0 out [] seen existing]
                     (if (< i n)
                       (let [pre (long (nth pre-ids i))]
                         (if (contains? seen pre)
                           (recur (inc i) out seen)
                           (recur (inc i)
                                  (conj out [pre (double (nth perms i))])
                                  (conj seen pre))))
                       out))
            k (count picked)]
        (if (zero? k)
          conn
          (let [start (long (:syn-count conn))
                free-count (free-synapse-count conn (long k))
                fresh-needed (max 0 (- k free-count))
                conn (ensure-syn-capacity conn (+ start fresh-needed))
                ^longs sp (:syn-pre conn)
                ^longs spp (pre-prev-array conn)
                ^doubles sper (:syn-perm conn)
                ^longs sn (:syn-next conn)
                ^longs sh (:seg-head conn)
                ^longs ssc (:seg-syn-count conn)
                ^longs sseg (:syn-seg conn)
                ^longs spn (:syn-pre-next conn)
                ^longs phead (:pre-head conn)
                ^longs fh (:syn-free-head conn)
                head0 (aget sh id)
                [next-new head]
                (loop [i 0 next-new start head head0]
                  (if (< i k)
                    (let [pair (nth picked i)
                          pre (long (nth pair 0))
                          perm (double (nth pair 1))
                          fhv (aget fh 0)
                          e (if (>= fhv 0)
                              (do (aset fh 0 (aget sn fhv)) fhv)
                              next-new)
                          next-new (if (>= fhv 0) next-new (inc next-new))]
                      (let [old-head (aget phead pre)]
                        (aset sp e pre)
                        (aset sper e (f32 perm))
                        (aset sn e head)
                        (aset sseg e id)
                        (aset spn e old-head)
                        (aset spp e -1)
                        (aset phead pre e)
                        (when (>= old-head 0)
                          (aset spp old-head e)))
                      (aset sh id e)
                      (aset ssc id (inc (aget ssc id)))
                      (recur (inc i) next-new e))
                    [next-new head]))]
            (finish-conn orig (assoc conn :syn-count next-new))))))))

(defn- as-long-array ^longs [xs]
  (if (instance? long-array-class xs)
    xs
    (let [v (vec xs)
          n (count v)
          a (long-array n)]
      (loop [i 0]
        (if (< i n)
          (do (aset a i (long (nth v i)))
              (recur (inc i)))
          a)))))

(defn- fill-growth-candidates
  "Copy in-range unseen growth candidates into `cand-buf`, returning count.
  Out-of-range presynaptic ids are skipped for bounds safety."
  ^long [^longs growth-candidates ^longs mask ^long mlen ^longs cand-buf]
  (let [n-cands (alength growth-candidates)]
    (loop [i 0 k 0]
      (if (< i n-cands)
        (let [pre (aget growth-candidates i)]
          (if (or (< pre 0) (>= pre mlen) (= (aget mask pre) -1))
            (recur (inc i) k)
            (do (aset cand-buf k pre)
                (recur (inc i) (inc k)))))
        k))))

(defn- grow-one
  "Add up to max-new synapses on segment id to distinct growth candidates not
  already present, at initial-permanence. Reuses destroyed synapse slots when
  available. Existing presynaptic bits are tested with the reusable mask/stamp
  scratch (temporarily marking the segment's presynaptic bits in :mask and
  restoring the exact prior mask contents, leaving :stamp untouched). Mutates
  `conn` in place; returns [conn' added] and only the returned map is valid
  afterwards. `cand-buf`/`old-buf` are caller-owned scratch arrays sized to the
  growth candidates and the largest target segment synapse count."
  [conn rng id ^longs growth-candidates ^long max-new ^double initial-perm
   ^longs cand-buf ^longs old-buf]
  (if (not (pos? max-new))
    [conn 0]
    (let [id (long id)
          ^longs sc (:seg-cell conn)
          ^longs sh (:seg-head conn)
          ^longs sp0 (:syn-pre conn)
          ^longs sn0 (:syn-next conn)
          ^longs mask (:mask conn)
          mlen (alength mask)
          ;; -1 is outside the positive stamp sequence and stays in the
          ;; native fixnum range (a wider sentinel would widen :mask's backing
          ;; and make later native regions reject the array).
          tmp-stamp -1]
      (if (< (aget sc id) 0)
        [conn 0]
        (let [marked (loop [e (aget sh id) j 0]
                       (if (>= e 0)
                         (let [pre (aget sp0 e)]
                           (if (and (>= pre 0) (< pre mlen))
                             (if (= (aget mask pre) tmp-stamp)
                               (recur (aget sn0 e) j)
                               (if (< j (alength old-buf))
                                 (do (aset old-buf j (aget mask pre))
                                     (aset mask pre tmp-stamp)
                                     (recur (aget sn0 e) (inc j)))
                                 (recur (aget sn0 e) j)))
                             (recur (aget sn0 e) j)))
                         j))
              n-cands (alength growth-candidates)
              avail-count (fill-growth-candidates growth-candidates mask mlen cand-buf)
              _ (loop [e (aget sh id) j 0]
                  (if (and (>= e 0) (< j marked))
                    (let [pre (aget sp0 e)]
                      (if (and (>= pre 0) (< pre mlen)
                               (= (aget mask pre) tmp-stamp))
                        (do (aset mask pre (aget old-buf j))
                            (recur (aget sn0 e) (inc j)))
                        (recur (aget sn0 e) j)))
                    nil))
              k (long (min max-new avail-count))]
          (if (zero? k)
            [conn 0]
            (let [idxs (rng/sample-indices rng avail-count k)
                  start (long (:syn-count conn))
                  free-count (free-synapse-count conn k)
                  fresh-needed (max 0 (- k free-count))
                  conn (ensure-syn-capacity conn (+ start fresh-needed))
                  ^longs sp (:syn-pre conn)
                  ^longs spp (pre-prev-array conn)
                  ^doubles sper (:syn-perm conn)
                  ^longs sn (:syn-next conn)
                  ^longs sh (:seg-head conn)
                  ^longs ssc (:seg-syn-count conn)
                  ^longs sseg (:syn-seg conn)
                  ^longs spn (:syn-pre-next conn)
                  ^longs phead (:pre-head conn)
                  ^longs fh (:syn-free-head conn)
                  head0 (aget sh id)
                  [next-new head]
                  (loop [i 0 next-new start head head0]
                    (if (< i k)
                      (let [fhv (aget fh 0)
                            e (if (>= fhv 0)
                                (do (aset fh 0 (aget sn fhv)) fhv)
                                next-new)
                            next-new (if (>= fhv 0) next-new (inc next-new))
                            pre (long (aget cand-buf (long (nth idxs i))))
                            old-head (aget phead pre)]
                        (aset sp e pre)
                        (aset sper e (f32 initial-perm))
                        (aset sn e head)
                        (aset sseg e id)
                        (aset spn e old-head)
                        (aset spp e -1)
                        (aset phead pre e)
                        (when (>= old-head 0)
                          (aset spp old-head e))
                        (aset sh id e)
                        (aset ssc id (inc (aget ssc id)))
                        (recur (inc i) next-new e))
                      [next-new head]))]
              [(assoc conn :syn-count next-new) k])))))))

(defn- rebuild-cell-links! [^longs sc ^longs csh ^longs scp ^longs scn
                            ^long seg-count ^long num-cells]
  ;; Scanning ascending and pushing at the cell head yields the same head
  ;; order as online creation (newest/highest id first).
  (loop [i 0]
    (when (< i seg-count)
      (let [c (aget sc i)]
        (when (and (>= c 0) (< c num-cells))
          (let [head (aget csh c)]
            (aset scp i -1)
            (aset scn i head)
            (when (>= head 0) (aset scp head i))
            (aset csh c i))))
      (recur (inc i)))))

(defn- rebuild-free-list! [^longs sc ^longs sh ^longs fh ^long seg-count]
  ;; Push dead ids in descending order so the LIFO free list pops lowest ids
  ;; first, matching the pre-free-list ascending scan.
  (loop [i (dec seg-count)]
    (when (>= i 0)
      (when (< (aget sc i) 0)
        (aset sh i (aget fh 0))
        (aset fh 0 i))
      (recur (dec i)))))

(defn rebuild-segment-links
  "Return `conn` with a fresh segment free list and per-cell segment links
  derived from seg-cell/seg-head/seg-count. Used when decoding legacy
  checkpoints (or SP states) that predate the link arrays; allocates fresh
  link arrays and copies seg-head so dead slots carry free-list links."
  [conn]
  (let [seg-cap (long (:seg-cap conn))
        num-cells (long (:num-cells conn))
        seg-count (long (min (long (:seg-count conn)) seg-cap))
        ^longs sc (:seg-cell conn)
        sh-in (:seg-head conn)
        sh (if sh-in (copy-longs sh-in seg-cap) (long-array seg-cap))
        csh (let [a (long-array num-cells)] (java.util.Arrays/fill a -1) a)
        scp (let [a (long-array seg-cap)] (java.util.Arrays/fill a -1) a)
        scn (let [a (long-array seg-cap)] (java.util.Arrays/fill a -1) a)
        fh (long-array [-1])]
    (rebuild-cell-links! sc csh scp scn seg-count num-cells)
    (rebuild-free-list! sc sh fh seg-count)
    (assoc conn :seg-head sh :seg-free-head fh
           :cell-seg-head csh :seg-cell-prev scp :seg-cell-next scn)))

(defn touch-segments!
  "Mark live segments in `seg-ids` as used at `step` for per-cell LRU pruning."
  [conn seg-ids ^long step]
  (check-conn! conn)
  (let [^longs sc (:seg-cell conn) ^longs slu (:seg-last-used conn)
        seg-ids (as-long-array seg-ids)]
    (dotimes [i (alength seg-ids)]
      (let [id (aget seg-ids i)]
        (when (and (>= id 0) (< id (alength sc)) (>= (aget sc id) 0)) (aset slu id (long step)))))
    conn))

(defn- linked-cell-segments [^longs csh ^longs scn ^longs sc ^long n ^long cell]
  (loop [id (aget csh cell) out [] steps 0]
    (if (and (>= id 0)
             (< id (alength sc))
             (>= (aget sc id) 0)
             (< steps (inc n)))
      (recur (aget scn id) (conj out id) (inc steps))
      out)))

(defn- scan-cell-segments [^longs sc ^long n cell-filter]
  (loop [i 0 m {}]
    (if (< i n)
      (let [c (aget sc i)]
        (if (and (>= c 0) (or (nil? cell-filter)
                              (contains? cell-filter c)))
          (recur (inc i) (update m c (fnil conj []) i))
          (recur (inc i) m)))
      m)))

(defn- add-linked-cell [m ^longs csh ^longs scn ^longs sc ^long n ^long cell]
  (if (and (>= cell 0) (< cell (alength csh)))
    (let [segs (linked-cell-segments csh scn sc n cell)]
      (if (seq segs) (assoc m cell segs) m))
    m))

(defn- collect-cell-segments
  "Map cell -> live segment ids. Traverses per-cell doubly linked lists (only
  the requested cells when `cell-filter` is given), with a fallback scan for
  legacy connection maps without cell links."
  [conn cell-filter]
  (let [^longs sc (:seg-cell conn)
        n (long (:seg-count conn))
        ^longs csh (:cell-seg-head conn)
        ^longs scn (:seg-cell-next conn)]
    (if (and csh scn)
      (let [cells (if cell-filter
                    (sort (map long cell-filter))
                    (range (long (alength csh))))]
        (reduce (fn [m cell]
                  (add-linked-cell m csh scn sc n (long cell)))
                {} cells))
      (scan-cell-segments sc n cell-filter))))

(defn- lru-victims [^longs slu by-cell cap]
  (vec (mapcat identity
               (for [[_ segs] (sort-by key by-cell) :when (> (count segs) cap)]
                 (vec (take (- (count segs) cap)
                            (sort-by (fn [id] [(aget slu (long id)) (long id)]) segs)))))))

(defn- evict-lru-segments! [conn max-segments cell-filter]
  (let [victims (lru-victims (:seg-last-used conn)
                             (collect-cell-segments conn cell-filter)
                             (max 0 (long max-segments)))]
    (when (seq victims)
      (let [spp (pre-prev-array conn)]
        (doseq [id victims] (destroy-segment-inplace! conn spp (long id)))))
    victims))

(defn prune-segments-per-cell
  "Cap each cell (or only `cells` when supplied) to at most `max-segments`
  segments, destroying least-recently-used segments first. Segment recency is
  maintained by `touch-segments!` and segment creation; ties evict the oldest
  segment id. Mutates `conn` in place; returns [conn' evicted-segment-ids]
  and only the returned connection handle is valid afterwards."
  ([conn ^long max-segments] (prune-segments-per-cell conn max-segments nil))
  ([conn ^long max-segments cells]
   (check-conn! conn)
   (let [cell-filter (when (some? cells) (set (map long cells)))
         victims (evict-lru-segments! conn max-segments cell-filter)]
     (if (empty? victims)
       [conn []]
       (do (when-let [^longs c (:gen-cell conn)] (aset c 0 0))
           [(fresh-conn conn) victims])))))

(defn grow-synapses-to-sample
  "Grow synapses on each segment id in `seg-ids`. `max-news` is either a
  number (same for every segment) or a map segment-id -> max new synapses.
  Mutates arrays in `conn`; returns the updated connections, and only the
  returned value is valid afterwards."
  [conn rng ^longs seg-ids growth-candidates max-news ^double initial-perm]
  (check-conn! conn)
  (let [orig conn
        n (alength seg-ids)
        ^longs gc (as-long-array growth-candidates)
        cand-buf (long-array (alength gc))
        ^longs ssc (:seg-syn-count conn)
        max-existing (loop [k 0 m 0]
                       (if (< k n)
                         (let [id (aget seg-ids k)]
                           (if (and (>= id 0) (< id (alength ssc)))
                             (let [v (aget ssc id)]
                               (recur (inc k) (if (> v m) v m)))
                             (recur (inc k) m)))
                         m))
        old-buf0 (long-array (max 1 max-existing))
        res (loop [k 0 c conn old-buf old-buf0]
              (if (< k n)
                (let [id (aget seg-ids k)
                      mx (cond
                           (number? max-news) (long max-news)
                           (map? max-news) (long (get max-news id 0))
                           (fn? max-news) (long (max-news id))
                           :else (long 0))
                      ;; Duplicate seg-ids can grow the same segment in an
                      ;; earlier iteration; size old-buf to the current
                      ;; segment synapse count before scanning its mask bits.
                      ^longs ssc-c (:seg-syn-count c)
                      need (if (and (>= id 0) (< id (alength ssc-c)))
                             (max 1 (long (aget ssc-c id)))
                             1)
                      old-buf (if (< (alength old-buf) need)
                                (long-array need)
                                old-buf)
                      [c' _] (grow-one c rng id gc mx initial-perm cand-buf old-buf)]
                  (recur (inc k) c' old-buf))
                c))]
    (finish-conn orig res)))

(defn create-and-grow-segments
  "Create one segment per cell in `cells` and grow up to `max-new` synapses
  on each from `growth-candidates`. Mutates arrays in `conn`; returns
  [conn' new-ids], and only the returned map is valid afterwards."
  [conn rng cells growth-candidates ^long max-new ^double initial-perm]
  (check-conn! conn)
  (let [orig conn
        [conn ids] (create-segments conn cells)
        ^longs ids ids
        n (alength ids)
        ^longs gc (as-long-array growth-candidates)
        cand-buf (long-array (alength gc))
        old-buf (long-array 0)
        res (loop [k 0 c conn]
              (if (< k n)
                (let [[c' _] (grow-one c rng (aget ids k) gc max-new initial-perm cand-buf old-buf)]
                  (recur (inc k) c'))
                c))]
    [(finish-conn orig res) ids]))
