(ns holon.spatial.online
  "S1b online experience-driven spatial map (pre-registered in
  docs/SPATIAL-DESIGN.md). S1 is unchanged. This namespace implements the
  frozen online rule: chronological pair events, attraction with eta decay,
  clamped coordinate anchors, weighted hint events, seeded homeostatic
  repulsion, birth centroid+jitter, hysteresis/address epochs, capped O(n)
  affinity accumulator, and anchored sleep consolidation."
  (:require [clojure.set :as set]
            [dodeca.core :as a5]
            [holon.agent.graph :as graph]
            [dodeca.core.cell :as dcell]
            [dodeca.core.coordinate-transforms :as dct]
            [dodeca.core.serialization :as dser]
            [dodeca.geometry.pentagon :as dpent]
            [dodeca.projections.dodecahedron :as dproj]
            [dodeca.utils.unsigned :as u]
            [holon.rng :as rng]
            [holon.spatial :as spatial]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(def layout-version :holon.spatial.online/v1)
(def seed 20261219)
(def birth-seed 20261219)
(def rep-seed 20261220)
(def eta0 0.05)
(def kappa 32)
(def temporal-window 8)
(def hint-sweep-interval 100)
(def repulsion-samples 8)
(def repulsion-cos-threshold 0.5)
(def repulsion-eta 0.005)
(def jitter-sigma 0.05)
(def affinity-degree-cap 8)
(def sleep-interval 500)
(def lambda-sleep 0.25)

(def ^:private pi 3.141592653589793)
(def ^:private hint-source-order [:relations :groups :hierarchy])
(def ^:private address-change-log-cap 256)

;; --- basic vector and canonical helpers -------------------------------------

(defn- canonical-pair [a b]
  (if (neg? (compare (pr-str a) (pr-str b))) [a b] [b a]))

(defn- pair-key [[a b]] [(pr-str a) (pr-str b)])

(defn- dot3 [a b]
  (+ (* (double (nth a 0)) (double (nth b 0)))
     (* (double (nth a 1)) (double (nth b 1)))
     (* (double (nth a 2)) (double (nth b 2)))))

(defn- norm3 [v]
  (Math/sqrt (dot3 v v)))

(defn- normalize3
  ([v] (normalize3 v [1.0 0.0 0.0]))
  ([v fallback]
   (let [n (norm3 v)]
     (if (> n 1.0e-12)
       [(/ (double (nth v 0)) n)
        (/ (double (nth v 1)) n)
        (/ (double (nth v 2)) n)]
       [(double (nth fallback 0))
        (double (nth fallback 1))
        (double (nth fallback 2))]))))

(defn eta
  "Pre-registered visit-count learning rate eta(k) = eta0 / (1 + k/kappa)."
  [k]
  (/ (double eta0) (+ 1.0 (/ (double k) (double kappa)))))

(defn attract-vectors
  "Pure simultaneous attraction update for two features with pre-event visit
  counts ka, kb and event weight w. Returns {:ua :ub :ka :kb}; visit counts
  increment by 1 per attraction event. Zero-norm results retain old vectors."
  [ua ub ka kb w]
  (let [aa (* (eta ka) (double w))
        ab (* (eta kb) (double w))
        va (mapv (fn [x y] (+ (double x) (* aa (- (double y) (double x))))) ua ub)
        vb (mapv (fn [x y] (+ (double x) (* ab (- (double y) (double x))))) ub ua)]
    {:ua (normalize3 va ua)
     :ub (normalize3 vb ub)
     :ka (inc (long ka))
     :kb (inc (long kb))}))

(defn repel-update
  "Pure symmetric homeostatic repulsion update for one near pair."
  [ux uy eta-rep]
  (let [er (double eta-rep)
        vx (mapv (fn [x y] (+ (double x) (* er (- (double x) (double y))))) ux uy)
        vy (mapv (fn [x y] (+ (double x) (* er (- (double x) (double y))))) uy ux)]
    {:ux (normalize3 vx ux)
     :uy (normalize3 vy uy)}))

(defn raw-cell
  "Quantize a unit 3-vector to a dodeca cell at resolution L using the S1
  lon/lat formula."
  [L u]
  (let [[x y z] u
        lon (* (/ 180.0 pi) (Math/atan2 (double y) (double x)))
        lat (* (/ 180.0 pi) (Math/asin (max -1.0 (min 1.0 (double z)))))]
    (long (spatial/lon-lat->cell [lon lat] (long L)))))

;; --- canonical hints and derived skip structures ----------------------------

(defn- canonical-hints [hints]
  (let [h (spatial/parse-hints hints)]
    (cond-> {}
      (contains? h :coordinates)
      (assoc :coordinates
             (into {}
                   (for [[id v] (:coordinates h)]
                     [id [(double (nth v 0))
                          (double (nth v 1))
                          (double (nth v 2))]])))
      (contains? h :relations)
      (assoc :relations
             (let [rs (for [r (:relations h)
                            :let [[a b] (canonical-pair (:a r) (:b r))]]
                        {:a a :b b
                         :weight (double (:weight r))
                         :kind (:kind r)})]
               (vec (sort-by (fn [r]
                               [(pr-str (:a r)) (pr-str (:b r))
                                (double (:weight r)) (str (:kind r))])
                             rs))))
      (contains? h :groups)
      (assoc :groups
             (into {}
                   (for [[gid members] (:groups h)]
                     [gid (vec (sort-by pr-str (distinct members)))])))
      (contains? h :hierarchy)
      (assoc :hierarchy
             (into {}
                   (for [[p cs] (:hierarchy h)]
                     [p (vec (sort-by pr-str cs))])))
      (contains? h :displacement)
      (assoc :displacement (:displacement h)))))

(defn- coord-anchor-map [hints]
  (let [coords (:coordinates hints)]
    (if (empty? coords)
      {}
      (let [entries (vec (for [[id c] coords] [id (mapv double c)]))
            n (double (count entries))
            cx (/ (reduce + 0.0 (map (fn [[_ c]] (double (nth c 0))) entries)) n)
            cy (/ (reduce + 0.0 (map (fn [[_ c]] (double (nth c 1))) entries)) n)
            cz (/ (reduce + 0.0 (map (fn [[_ c]] (double (nth c 2))) entries)) n)
            rel (vec (for [[id c] entries]
                       [id [(- (double (nth c 0)) cx)
                            (- (double (nth c 1)) cy)
                            (- (double (nth c 2)) cz)]]))
            radius (reduce max 0.0 (map (fn [[_ v]] (norm3 v)) rel))
            r (max 1.0e-12 (double radius))]
        (into {}
              (for [[id v] rel]
                (let [scaled (mapv #(/ (double %) r) v)]
                  [id (normalize3 scaled [1.0 0.0 0.0])])))))))

(defn- derive-hints [hints]
  (let [rel-pairs (set (map (fn [r] (canonical-pair (:a r) (:b r)))
                            (:relations hints)))
        rel-partners (reduce (fn [m r]
                               (let [a (:a r) b (:b r)]
                                 (-> m
                                     (update a (fnil conj #{}) b)
                                     (update b (fnil conj #{}) a))))
                             {} (:relations hints))
        id-groups (reduce
                   (fn [m [gid members]]
                     (reduce (fn [m id]
                               (update m id (fnil conj #{}) gid))
                             m members))
                   {} (:groups hints))
        hierarchy (:hierarchy hints)
        parent (reduce (fn [m [p cs]]
                         (reduce (fn [m c] (assoc m c p)) m cs))
                       {} hierarchy)
        nodes (set (concat (keys hierarchy) (mapcat val hierarchy)))
        id-roots (into {}
                       (for [node nodes]
                         [node (loop [x node]
                                 (if-let [p (get parent x)]
                                   (recur p)
                                   x))]))]
    {:rel-pairs rel-pairs
     :rel-partners rel-partners
     :id-groups id-groups
     :id-roots id-roots
     :coord-anchors (coord-anchor-map hints)}))

(defn repulsion-skip-reason
  "Return :anchor, :relation, :group, :hierarchy, or nil for a candidate
  repulsion pair under current hints."
  [state id-a id-b]
  (let [ia (get (:id->slot state) id-a)
        ib (get (:id->slot state) id-b)]
    (cond
      (or (nil? ia) (nil? ib)) :unknown
      (or (= 1 (aget ^longs (:anchor-flags state) (long ia)))
          (= 1 (aget ^longs (:anchor-flags state) (long ib)))) :anchor
      (contains? (get (:rel-partners state) id-a #{}) id-b) :relation
      (let [ga (get (:id-groups state) id-a #{})
            gb (get (:id-groups state) id-b #{})]
        (some #(contains? gb %) ga)) :group
      (let [ra (get (:id-roots state) id-a)
            rb (get (:id-roots state) id-b)]
        (and (some? ra) (some? rb) (= ra rb))) :hierarchy
      :else nil)))

;; --- event generation --------------------------------------------------------

(defn pair-events
  "Chronological arrival-order unordered pair events for a current active set
  and previous steps (oldest->newest). Deterministic order [dt, pr-str pair];
  dt=0 weight 1.0, dt=1 weight 2.0, dt>=2 weight 1.0; duplicates within a
  (T,dt) batch collapse to one event; self pairs skipped."
  [prev-steps active-set]
  (let [active (vec (sort-by pr-str (distinct active-set)))
        prior-sets (vec (map #(vec (sort-by pr-str (distinct %))) prev-steps))]
    (vec
     (mapcat
      (fn [dt]
        (let [pairs
              (if (zero? (long dt))
                (vec (for [i (range (count active))
                           j (range (inc (long i)) (count active))]
                       (canonical-pair (nth active i) (nth active j))))
                (let [ps (nth prior-sets (- (count prior-sets) (long dt)))]
                  (vec (distinct
                        (for [x ps y active :when (not= x y)]
                          (canonical-pair x y))))))]
          (map (fn [[a b]]
                 {:a a :b b :w (if (= dt 1) 2.0 1.0) :dt (long dt)})
               (sort-by pair-key pairs))))
      (range 0 (min temporal-window (inc (count prior-sets))))))))

(defn hint-events
  "Weighted hint attraction events from relations/groups/hierarchy over the
  given ids, using S1 normalized channel affinities and source weights.
  Sources are ordered relations, groups, hierarchy; canonical pairs sorted by
  pr-str within each source. Coordinate affinity is excluded."
  [ids hints]
  (let [ids (vec (sort-by pr-str (distinct ids)))
        h (canonical-hints hints)
        srcs (spatial/hint-affinities ids h)
        n (count ids)
        sw {:relations (double (get spatial/source-weights :relations))
            :groups (double (get spatial/source-weights :groups))
            :hierarchy (double (get spatial/source-weights :hierarchy))}]
    (vec
     (mapcat
      (fn [src]
        (if-let [A (get srcs src)]
          (for [i (range n)
                j (range (inc (long i)) n)
                :let [v (double (spatial/affinity-value A i j))]
                :when (pos? v)]
            {:a (nth ids i) :b (nth ids j)
             :w (* (double (get sw src)) v)
             :source src})
          []))
      hint-source-order))))

;; --- affinity accumulator ----------------------------------------------------

(defn- evict-if-needed [aff x]
  (loop [aff aff]
    (let [row (get aff x {})]
      (if (<= (count row) (long affinity-degree-cap))
        aff
        (let [min-w (reduce min (map (fn [[_ w]] (double w)) row))
              cands (vec (filter (fn [[_ w]] (= (double w) (double min-w))) row))
              partner (first (last (sort-by (fn [[p _]] (pr-str p)) cands)))
              prow (dissoc (get aff partner {}) x)]
          (recur (cond-> (assoc aff x (dissoc row partner))
                   (seq prow) (assoc partner prow)
                   (empty? prow) (dissoc partner))))))))

(defn add-affinity
  "Increment symmetric sparse edge a-b in aff and enforce the fixed degree
  cap 8 per feature: when a node exceeds 8, evict its incident edge with the
  smallest weight, tie lexicographically largest partner id, from both
  endpoints. Endpoints are canonicalized before update/eviction so the
  result does not depend on caller argument order."
  [aff a b w]
  (let [[a b] (canonical-pair a b)
        w (double w)]
    (if (or (= a b) (<= w 0.0))
      aff
      (let [aff1 (-> aff
                     (update a (fnil identity {}))
                     (update b (fnil identity {})))
            aff2 (assoc aff1 a (assoc (get aff1 a {}) b
                                      (+ (double (get (get aff1 a {}) b 0.0)) w)))
            aff3 (assoc aff2 b (assoc (get aff2 b {}) a
                                      (+ (double (get (get aff2 b {}) a 0.0)) w)))
            aff4 (evict-if-needed aff3 a)]
        (evict-if-needed aff4 b)))))

;; --- resolution helpers ------------------------------------------------------

(defn- table [L] (spatial/resolution-table (long L)))

(defn- given-cell-idx
  "Index in the table of the cell `addr` that feature `id` is given with. An
  address that the table does not have, like one of another resolution, is an
  error."
  [tbl id addr]
  (or (get (:cell-index tbl) addr)
      (throw (ex-info "feature at an unknown cell address"
                      {:id id :addr addr :L (:L tbl)}))))

(defn- adjacent-or-same?
  [tbl cur-cell raw-cell]
  (if (= (long cur-cell) (long raw-cell))
    true
    (let [cidx (:cell-index tbl)
          ci (get cidx (long cur-cell))
          ri (get cidx (long raw-cell))]
      (if (or (nil? ci) (nil? ri))
        false
        (let [^ints nbrs (get (:neighbors tbl) (long ci))
              m (alength nbrs)]
          (loop [k 0]
            (if (< k m)
              (if (= (long (aget nbrs k)) (long ri))
                true
                (recur (inc k)))
              false)))))))

(defn- hop-within? [tbl cur-cell raw-cell margin]
  (cond
    (= (long cur-cell) (long raw-cell)) true
    (<= (long margin) 1) (adjacent-or-same? tbl cur-cell raw-cell)
    :else
    (let [cells ^longs (:cells tbl)
          cidx (:cell-index tbl)
          cur (long (get cidx (long cur-cell)))
          goal (long (get cidx (long raw-cell)))]
      (loop [frontier [cur] visited #{cur} d 0]
        (if (or (>= d (long margin)) (empty? frontier))
          false
          (let [nxt (vec (distinct
                          (for [idx frontier
                                :let [^ints na (get (:neighbors tbl) (long idx))]
                                k (range (alength na))
                                :let [nb (long (aget na k))]
                                :when (not (contains? visited nb))]
                            nb)))]
            (if (some #(= (long %) goal) nxt)
              true
              (recur nxt (into visited nxt) (inc d)))))))))

(def ^:private assign-geometry-cache (atom {}))
(def ^:private assign-thread-scratch (ThreadLocal.))

(defn- hash-cell-index ^long [^long k ^long mask]
  (let [h1 (* (bit-xor k (unsigned-bit-shift-right k 31))
                               -7046029254386353131)]
    (bit-and (unsigned-bit-shift-right h1 16) mask)))

(defn- build-cell-hash [tbl]
  (let [M (long (:M tbl))
        cells ^longs (:cells tbl)
        cap (loop [c 1] (if (< c (* 2 M)) (recur (bit-shift-left c 1)) c))
        mask (dec cap)
        keys ^longs (long-array cap)
        vals ^ints (int-array cap)]
    (dotimes [i cap] (aset vals i -1))
    (dotimes [i M]
      (let [k (aget cells i)
            h0 (hash-cell-index k mask)]
        (loop [p h0]
          (if (neg? (long (aget vals p)))
            (do (aset keys p k)
                (aset vals p (int i)))
            (recur (bit-and (inc p) mask))))))
    {:hkeys keys :hvals vals :hmask mask}))

(defn- cell->idx-fast
  "Primitive open-addressing lookup in the scratch cell hash table."
  ^long [scratch cell]
  (let [k (long cell)
        ^longs keys (:hkeys scratch)
        ^ints vals (:hvals scratch)
        mask (long (:hmask scratch))]
    (loop [p (hash-cell-index k mask)]
      (let [v (long (aget vals p))]
        (if (neg? v)
          -1
          (if (= (long (aget keys p)) k)
            v
            (recur (bit-and (inc p) mask))))))))

(defn- ll->unit [lon lat]
  (let [lonr (Math/toRadians (double lon))
        latr (Math/toRadians (double lat))
        cl (Math/cos latr)]
    [(* cl (Math/cos lonr)) (* cl (Math/sin lonr)) (Math/sin latr)]))

(defn- build-cell-caps [tbl pents]
  ;; Cover each cell with conservative inscribed spherical caps for fast
  ;; "is the raw cell still C?" checks. Any point accepted by a cap is safely
  ;; inside C; points outside all caps fall back to exact containment/dodeca.
  (let [cells ^longs (:cells tbl)
        M (alength cells)
        orig ^ints (:pent-origins pents)
        pent-arr ^objects (:pentagons pents)
        max-caps 21
        cap-start (int-array M)
        cap-count (int-array M)
        cx (double-array (* M max-caps))
        cy (double-array (* M max-caps))
        cz (double-array (* M max-caps))
        cc (double-array (* M max-caps))]
    (dotimes [ci M]
      (let [cell (aget cells ci)
            boundary (a5/cell->boundary cell {:closed-ring false :segments 8})
            bpts (mapv (fn [[blon blat]] (ll->unit blon blat)) boundary)
            verts (vec (aget pent-arr ci))
            n (count verts)
            mx (/ (reduce + 0.0 (map first verts)) (double n))
            my (/ (reduce + 0.0 (map second verts)) (double n))
            oid (long (aget orig ci))
            cands
            (vec (concat
                  [[mx my]]
                  (for [i (range n)
                        :let [a (nth verts i)
                              b (nth verts (mod (inc i) n))
                              midx (* 0.5 (+ (double (first a)) (double (first b))))
                              midy (* 0.5 (+ (double (second a)) (double (second b))))]
                        t [0.45 0.72]]
                    [(+ (double mx) (* t (- midx (double mx))))
                     (+ (double my) (* t (- midy (double my))))])
                  (for [i (range n)
                        :let [v (nth verts i)]
                        t [0.45]]
                    [(+ (double mx) (* t (- (double (first v)) (double mx))))
                     (+ (double my) (* t (- (double (second v)) (double my))))])))
            base (* ci max-caps)
            cnt
            (loop [cs cands k 0]
              (if (and (seq cs) (< k max-caps))
                (let [[fx fy] (first cs)
                      sph (dproj/inverse [fx fy] oid)
                      ll (dct/to-lon-lat sph)
                      [ux uy uz] (ll->unit (first ll) (second ll))
                      nearest-dot (reduce (fn [md [bx by bz]]
                                            (let [d (+ (* ux bx) (* uy by) (* uz bz))]
                                              (if (> d md) d md)))
                                          -1.0 bpts)
                      ang (Math/acos (max -1.0 (min 1.0 nearest-dot)))
                      r (* 0.65 ang)]
                  (if (> r 0.02)
                    (do (aset cx (+ base k) ux)
                        (aset cy (+ base k) uy)
                        (aset cz (+ base k) uz)
                        (aset cc (+ base k) (Math/cos r))
                        (recur (rest cs) (inc k)))
                    (recur (rest cs) k)))
                k))]
        (aset cap-start ci (int base))
        (aset cap-count ci (int cnt))))
    {:cap-start cap-start :cap-count cap-count
     :cap-x cx :cap-y cy :cap-z cz :cap-cos cc}))

(defn- build-cell-pentagons [tbl]
  (let [cells ^longs (:cells tbl)
        M (alength cells)
        orig (int-array M)
        pents (object-array M)]
    (dotimes [i M]
      (let [ser (dser/deserialize (aget cells i))
            oid (int (:id (:origin ser)))]
        (aset orig i oid)
        (aset pents i (dcell/get-pentagon ser))))
    {:pent-origins orig :pentagons pents}))

(defn- get-assign-geometry [tbl]
  (let [L (long (:L tbl))]
    (or (get @assign-geometry-cache L)
        (locking assign-geometry-cache
          (or (get @assign-geometry-cache L)
              (let [M (long (:M tbl))
                    h (build-cell-hash tbl)
                    pents (build-cell-pentagons tbl)
                    caps (build-cell-caps tbl pents)
                    geom (merge
                          {:cells (:cells tbl)
                           :cidx (:cell-index tbl)
                           :neighbors (:neighbors tbl)
                           :M M}
                          h pents caps)]
                (swap! assign-geometry-cache assoc L geom)
                geom))))))

(defn- get-assign-scratch [tbl]
  (let [L (long (:L tbl))
        cached (.get assign-thread-scratch)
        sc (when cached (get cached L))]
    (or sc
        (let [geom (get-assign-geometry tbl)
              M (long (:M geom))
              sc' (assoc geom
                         :vis-stamps (int-array M)
                         :queue (long-array M)
                         :stamp (long-array 1))
              cache' (assoc (or cached {}) L sc')]
          (.set assign-thread-scratch cache')
          sc'))))

(defn- assign-nearest-free-idx
  "Nearest free cell index to raw-idx by hop distance, tie lowest unsigned
  cell id. `occ` is a primitive occupancy array (1 occupied, 0 free); BFS
  visited stamps and queue are per-thread scratch (constant O(M), no M^2).
  If the reachable component has no free slot (full/corrupt occupancy), BFS
  terminates and returns raw-idx."
  [scratch raw-idx ^ints occ]
  (let [raw-idx (long raw-idx)]
    (if (zero? (long (aget occ raw-idx)))
      raw-idx
      (let [cells ^longs (:cells scratch)
            vis ^ints (:vis-stamps scratch)
            q ^longs (:queue scratch)
            st-arr ^longs (:stamp scratch)
            st (inc (long (aget st-arr 0)))
            _ (aset st-arr 0 st)
            _ (aset vis raw-idx (int st))
            _ (aset q 0 raw-idx)
            nbrs (:neighbors scratch)]
        (loop [head 0 tail 1 layer-end 1]
          (let [free-idx
                (loop [k head best -1]
                  (if (< k layer-end)
                    (let [idx (long (aget q k))]
                      (if (zero? (long (aget occ idx)))
                        (let [best' (if (or (neg? (long best))
                                            (neg? (u/unsigned-compare
                                                   (aget cells idx)
                                                   (aget cells (long best)))))
                                     idx best)]
                          (recur (inc k) best'))
                        (recur (inc k) best)))
                    best))]
            (if (>= (long free-idx) 0)
              (long free-idx)
              (let [tail2
                    (loop [k head t tail]
                      (if (< k layer-end)
                        (let [idx (long (aget q k))
                              ^ints na (get nbrs idx)
                              t2 (loop [e 0 t t]
                                   (if (< e (alength na))
                                     (let [nb (long (aget na e))]
                                       (if (not= (long (aget vis nb)) (long st))
                                         (do (aset vis nb (int st))
                                             (aset q t nb)
                                             (recur (inc e) (inc t)))
                                         (recur (inc e) t)))
                                     t))]
                          (recur (inc k) t2))
                        t))]
                (if (= (long tail2) (long layer-end))
                  raw-idx
                  (recur layer-end tail2 tail2))))))))))

(defn- assign-nearest-free
  "Cell-id wrapper for initialization/batch layout paths."
  [scratch raw-cell ^ints occ]
  (let [raw-cell (long raw-cell)
        raw-idx (long (cell->idx-fast scratch raw-cell))]
    (if (or (neg? raw-idx) (zero? (long (aget occ raw-idx))))
      raw-cell
      (let [idx (assign-nearest-free-idx scratch raw-idx occ)]
        (long (aget ^longs (:cells scratch) idx))))))

;; --- state array helpers -----------------------------------------------------

(defn- copy-doubles ^doubles [^doubles a]
  (let [o (double-array (alength a))]
    (System/arraycopy a 0 o 0 (alength a))
    o))

(defn- copy-longs ^longs [^longs a]
  (let [o (long-array (alength a))]
    (System/arraycopy a 0 o 0 (alength a))
    o))

(defn- copy-ints ^ints [^ints a]
  (let [o (int-array (alength a))]
    (System/arraycopy a 0 o 0 (alength a))
    o))

(defn- clone-state [s]
  (let [base (assoc s
                    :positions (copy-doubles (:positions s))
                    :ks (copy-longs (:ks s))
                    :addrs (copy-longs (:addrs s))
                    :versions (copy-ints (:versions s))
                    :addr-idxs (copy-ints (:addr-idxs s))
                    :raw-cache-idx (copy-ints (:raw-cache-idx s))
                    :raw-valid (copy-ints (:raw-valid s))
                    :need-raw (copy-ints (:need-raw s))
                    :need-cur (copy-ints (:need-cur s))
                    :need-occ (copy-longs (:need-occ s))
                    :anchor-flags (copy-longs (:anchor-flags s))
                    :birth-events (copy-longs (:birth-events s))
                    :occ (copy-ints (:occ s)))]
    (if (some? (:skip-masks s))
      (assoc base :skip-masks (copy-longs (:skip-masks s)))
      base)))

(defn- own-pos-ks
  "Copy-on-write the position/visit-count arrays before a step mutation."
  [s]
  (assoc s
         :positions (copy-doubles (:positions s))
         :ks (copy-longs (:ks s))))

(defn- get-pos [state slot]
  (let [p ^doubles (:positions state)
        o (* 3 (long slot))]
    [(aget p o) (aget p (+ o 1)) (aget p (+ o 2))]))

(defn- set-pos! [state slot v]
  (let [p ^doubles (:positions state)
        o (* 3 (long slot))]
    (aset p o (double (nth v 0)))
    (aset p (+ o 1) (double (nth v 1)))
    (aset p (+ o 2) (double (nth v 2)))))

(defn- tracked-slot-count [state] (long (:n state)))

(defn tracked-ids
  "Tracked feature ids sorted by pr-str."
  [state]
  (vec (sort-by pr-str (:slot-ids state))))

(defn- add-slot!
  [state id u k version anchor? birth-event]
  (let [slot (count (:slot-ids state))
        nmax (long (:n-max state))]
    (when (>= slot nmax)
      (throw (ex-info "online map n-max exceeded" {:id id :n-max nmax})))
    (set-pos! state slot u)
    (aset ^longs (:ks state) slot (long k))
    (aset ^longs (:addrs state) slot (long 0))
    (aset ^ints (:addr-idxs state) slot (int 0))
    (aset ^ints (:raw-cache-idx state) slot (int -1))
    (aset ^ints (:raw-valid state) slot (int 0))
    (aset ^ints (:need-raw state) slot (int -1))
    (aset ^ints (:need-cur state) slot (int -1))
    (aset ^longs (:need-occ state) slot (long -1))
    (aset ^ints (:versions state) slot (int version))
    (aset ^longs (:anchor-flags state) slot (long (if anchor? 1 0)))
    (aset ^longs (:birth-events state) slot (long birth-event))
    (assoc state
           :slot-ids (conj (:slot-ids state) id)
           :id->slot (assoc (:id->slot state) id slot)
           :n (inc (long (:n state))))))

(defn room-for?
  "Whether id is on the map or can still be added."
  [state id]
  (or (contains? (:id->slot state) id)
      (< (count (:slot-ids state)) (long (:n-max state)))))

(defn feature-state
  "Current per-feature state (or nil when untracked)."
  [state id]
  (when-let [slot (get (:id->slot state) id)]
    (let [slot (long slot)]
      {:id id
       :u (get-pos state slot)
       :k (long (aget ^longs (:ks state) slot))
       :addr (long (aget ^longs (:addrs state) slot))
       :version (long (aget ^ints (:versions state) slot))
       :anchor? (= 1 (aget ^longs (:anchor-flags state) slot))
       :birth-event (long (aget ^longs (:birth-events state) slot))
       :slot slot})))

(defn cell-for-id
  "Resolve a tracked feature at its current address, or project its learned
  continuous position to another A5 resolution."
  ([state id] (:addr (feature-state state id)))
  ([state id resolution]
   (when-let [feature (feature-state state id)]
     (let [target (long resolution)
           current (long (:L state))]
       (cond
         (neg? target) (throw (ex-info "cell resolution must be non-negative"
                                       {:resolution resolution}))
         (= target current) (:addr feature)
         (> target current) (raw-cell target (:u feature))
         :else (spatial/cell-parent (:addr feature) target))))))

(defn where-block
  "Coarse where-block over current online learned addresses."
  ([state active-ids] (where-block state active-ids {}))
  ([state active-ids opts]
   (spatial/where-block-by #(cell-for-id state %) active-ids opts)))

(defn addresses [state]
  (into {} (for [id (:slot-ids state)]
             [id (:addr (feature-state state id))])))

;; --- RNG helpers -------------------------------------------------------------

(defn- rng-from-state ^longs [st]
  (let [r (rng/make-rng 0)]
    (rng/set-state! r (long st))
    r))

(defn- draw-normal! ^double [^longs r]
  (let [u1 (max 1.0e-12 (double (rng/next-double! r)))
        u2 (double (rng/next-double! r))]
    (* (Math/sqrt (* -2.0 (Math/log u1)))
       (Math/cos (* 2.0 pi u2)))))

(defn- random-unit! [^longs r]
  (let [v [(draw-normal! r) (draw-normal! r) (draw-normal! r)]]
    (normalize3 v [1.0 0.0 0.0])))

;; --- map construction --------------------------------------------------------

(defn- normalize-exclude-pairs [pairs]
  (set (map (fn [[a b]] (canonical-pair a b)) (or pairs []))))

(defn- exclude-pair-set [pairs]
  (normalize-exclude-pairs pairs))

(defn- skip-pair? [{:keys [rel groups roots]} id-a id-b]
  (or (contains? (get rel id-a #{}) id-b)
      (let [ga (get groups id-a #{})
            gb (get groups id-b #{})]
        (some #(contains? gb %) ga))
      (let [ra (get roots id-a)
            rb (get roots id-b)]
        (and (some? ra) (some? rb) (= ra rb)))))

(defn- rebuild-skip-masks [state]
  (when-let [^longs masks (:skip-masks state)]
    (let [slots (:slot-ids state)
          n (count slots)
          ctx {:rel (:rel-partners state)
               :groups (:id-groups state)
               :roots (:id-roots state)}]
      (java.util.Arrays/fill masks 0)
      (dotimes [i n]
        (let [id-a (nth slots i)]
          (doseq [j (range (inc i) n)]
            (when (skip-pair? ctx id-a (nth slots j))
              (aset masks i (bit-or (aget masks i) (bit-shift-left 1 j)))
              (aset masks j (bit-or (aget masks j) (bit-shift-left 1 i)))))))
      state)))

(defn- derive-exclude-neighbors [pairs]
  (reduce (fn [m [a b]]
            (-> m
                (update a (fnil conj #{}) b)
                (update b (fnil conj #{}) a)))
          {} (normalize-exclude-pairs pairs)))

(defn make-map
  "Create an online map. opts:
  :n-max (required) declared vocabulary cap including future births;
  :hints optional hint map; :seed default seed; :eta-rep default repulsion-eta;
  :hysteresis-margin default 1; :lambda-sleep default lambda-sleep;
  :sleep-interval default sleep-interval; :frozen? default false;
  :exclude-pairs optional harness held-out pair exclusion set;
  :initial-features optional map id->{:u [x y z] :k :addr :version :anchor?
  :birth-event} for deterministic tests/prebuilt layouts;
  :init :random with :initial-ids pre-populates all ids from seed."
  [opts]
  (let [nmax (long (or (:n-max opts)
                       (throw (ex-info "online map requires :n-max" {}))))
        _ (when-not (pos? nmax)
            (throw (ex-info "online map :n-max must be positive" {:n-max nmax})))
        res (spatial/choose-resolution nmax)
        L (long (:L res))
        lambda-sleep* (double (if (contains? opts :lambda-sleep)
                                (:lambda-sleep opts) lambda-sleep))
        sleep-interval* (long (if (contains? opts :sleep-interval)
                                (:sleep-interval opts) sleep-interval))
        _ (when-not (and (>= lambda-sleep* 0.0) (<= lambda-sleep* 1.0))
            (throw (ex-info "online map :lambda-sleep must be in [0,1]"
                            {:lambda-sleep lambda-sleep*})))
        _ (when-not (pos? sleep-interval*)
            (throw (ex-info "online map :sleep-interval must be positive"
                            {:sleep-interval sleep-interval*})))
        hints (canonical-hints (:hints opts))
        derived (derive-hints hints)
        nmax-int (int nmax)
        seed* (long (or (:seed opts) seed))
        base {:version layout-version
              :layout-version layout-version
              :seed seed*
              :n-max nmax
              :L L
              :M (long (:M (table L)))
              :occ (int-array (long (:M (table L))))
              :eta-rep (double (or (:eta-rep opts) repulsion-eta))
              :hysteresis-margin (long (or (:hysteresis-margin opts) 1))
              :lambda-sleep lambda-sleep*
              :sleep-interval sleep-interval*
              :frozen? (boolean (:frozen? opts))
              :exclude-pairs (normalize-exclude-pairs (:exclude-pairs opts))
              :exclude-neighbors (derive-exclude-neighbors (:exclude-pairs opts))
              :skip-masks (when (<= nmax 64) (long-array nmax-int))
              :slot-ids []
              :id->slot {}
              :n 0
              :positions (double-array (* 3 nmax-int))
              :ks (long-array nmax-int)
              :addrs (long-array nmax-int)
              :addr-idxs (int-array nmax-int)
              :raw-cache-idx (int-array nmax-int)
              :raw-valid (int-array nmax-int)
              :need-raw (int-array nmax-int)
              :need-cur (int-array nmax-int)
              :need-occ (long-array nmax-int)
              :versions (int-array nmax-int)
              :anchor-flags (long-array nmax-int)
              :birth-events (long-array nmax-int)
              :hints hints
              :rel-pairs (:rel-pairs derived)
              :rel-partners (:rel-partners derived)
              :id-groups (:id-groups derived)
              :id-roots (:id-roots derived)
              :coord-anchors (:coord-anchors derived)
              :recent-steps []
              :affinity {}
              :birth-rng-state seed*
              :rep-rng-state (inc seed*)
              :stream-event-count 0
              :pair-event-count 0
              :address-epoch 0
              :occ-version 0
              :address-change-count 0
              :consolidations 0
              :persistence-total 0
              :persistence-changed 0
              :address-changes []}
        _ (dotimes [i nmax-int]
            (aset ^ints (:raw-cache-idx base) i -1)
            (aset ^ints (:need-raw base) i -1)
            (aset ^ints (:need-cur base) i -1)
            (aset ^longs (:need-occ base) i -1))
        init-features (:initial-features opts)
        init-random? (= :random (:init opts))
        state
        (cond
          (seq init-features)
          (let [ids (vec (sort-by pr-str (keys init-features)))
                tbl (table L)
                scratch (get-assign-scratch tbl)
                ^ints occ (:occ base)
                _ (doseq [id ids
                          :let [spec (get init-features id)]
                          :when (contains? spec :addr)]
                    (aset occ (int (given-cell-idx tbl id (:addr spec))) 1))
                slots
                (loop [ids ids
                       s base]
                  (if (seq ids)
                    (let [id (first ids)
                          spec (get init-features id)
                          u (mapv double (:u spec))
                          has-coord? (contains? (:coordinates hints) id)
                          anchor? (boolean (if (contains? spec :anchor?)
                                             (:anchor? spec)
                                             has-coord?))
                          k (long (or (:k spec) 1))
                          version (long (or (:version spec) 0))
                          birth-event (long (or (:birth-event spec) 0))]
                      (if (nil? u)
                        (throw (ex-info "initial-feature requires :u" {:id id})))
                      (if (contains? spec :addr)
                        (let [a (long (:addr spec))
                              ai (int (given-cell-idx tbl id a))
                              s1 (add-slot! s id u k version anchor? birth-event)
                              slot (long (get (:id->slot s1) id))]
                          (aset occ ai 1)
                          (aset ^longs (:addrs s1) slot a)
                          (aset ^ints (:addr-idxs s1) slot ai)
                          (recur (rest ids) s1))
                        (let [raw (raw-cell L u)
                              a (assign-nearest-free scratch raw occ)
                              ai (int (or (get (:cell-index tbl) a) 0))
                              s1 (add-slot! s id u k version anchor? birth-event)
                              slot (long (get (:id->slot s1) id))]
                          (aset occ ai 1)
                          (aset ^longs (:addrs s1) slot a)
                          (aset ^ints (:addr-idxs s1) slot ai)
                          (recur (rest ids) s1))))
                    s))]
            {:state slots :init-rng-pos nil})
          init-random?
          (let [ids (vec (sort-by pr-str (distinct (:initial-ids opts))))
                r (rng/make-rng seed*)
                anchors (:coord-anchors derived)
                tbl (table L)
                scratch (get-assign-scratch tbl)
                ^ints occ (:occ base)
                feats
                (loop [ids ids out {}]
                  (if (seq ids)
                    (let [id (first ids)
                          u (if-let [a (get anchors id)]
                              a
                              (random-unit! r))]
                      (recur (rest ids) (assoc out id {:u u})))
                    out))
                ;; assign unique addresses sequentially sorted ids
                slots
                (loop [ids ids
                       s base]
                  (if (seq ids)
                    (let [id (first ids)
                          u (get-in feats [id :u])
                          anchor? (contains? (:coordinates hints) id)
                          raw (raw-cell L u)
                          a (assign-nearest-free scratch raw occ)
                          ai (int (or (get (:cell-index tbl) a) 0))
                          s1 (add-slot! s id u 1 0 anchor? 0)
                          slot (long (get (:id->slot s1) id))]
                      (aset occ ai 1)
                      (aset ^longs (:addrs s1) slot a)
                      (aset ^ints (:addr-idxs s1) slot ai)
                      (recur (rest ids) s1))
                    s))]
            {:state slots :init-rng-pos nil})
          :else {:state base :init-rng-pos nil})]
    (if (:skip-masks (:state state))
      (rebuild-skip-masks (:state state))
      (:state state))))

;; --- address commit ----------------------------------------------------------

(defn- cell-contains-cached? [scratch cell-idx px py pz]
  (let [lon (* (/ 180.0 pi) (Math/atan2 (double py) (double px)))
        lat (* (/ 180.0 pi) (Math/asin (max -1.0 (min 1.0 (double pz)))))
        sph (dct/from-lon-lat [lon lat])
        theta (double (nth sph 0))
        phi (double (nth sph 1))
        sin-phi (Math/sin phi)
        ux (* sin-phi (Math/cos theta))
        uy (* sin-phi (Math/sin theta))
        uz (Math/cos phi)
        oid (long (aget ^ints (:pent-origins scratch) (long cell-idx)))
        pent (aget ^objects (:pentagons scratch) (long cell-idx))
        [fx fy] (dproj/forward-cartesian [ux uy uz] oid)]
    (pos? (double (dpent/contains-point pent [fx fy])))))

(defn- cell-in-caps? [scratch cell-idx px py pz]
  (let [start (long (aget ^ints (:cap-start scratch) (long cell-idx)))
        cnt (long (aget ^ints (:cap-count scratch) (long cell-idx)))
        cx ^doubles (:cap-x scratch)
        cy ^doubles (:cap-y scratch)
        cz ^doubles (:cap-z scratch)
        cc ^doubles (:cap-cos scratch)]
    (loop [k 0]
      (if (< k cnt)
        (let [p (+ start k)]
          (if (> (+ (* px (aget cx p)) (* py (aget cy p)) (* pz (aget cz p)))
                 (aget cc p))
            true
            (recur (inc k))))
        false))))

(defn- raw-idx-slot* [^doubles pos L scratch slot]
  (let [o (* 3 (long slot))
        x (double (aget pos o))
        y (double (aget pos (+ o 1)))
        z (double (aget pos (+ o 2)))
        lon (* (/ 180.0 pi) (Math/atan2 y x))
        lat (* (/ 180.0 pi) (Math/asin (max -1.0 (min 1.0 z))))
        cell (long (spatial/lon-lat->cell [lon lat] (long L)))]
    (cell->idx-fast scratch cell)))

(defn- hop-within-idx? [scratch cur-idx raw-idx margin]
  (let [cur (long cur-idx) raw (long raw-idx)]
    (cond
      (= cur raw) true
      (zero? (long margin)) false
      (<= (long margin) 1)
      (let [nbrs (:neighbors scratch)
            ^ints na (get nbrs cur)
            m (alength na)]
        (loop [k 0]
          (if (< k m)
            (if (= (long (aget na k)) raw)
              true
              (recur (inc k)))
            false)))
      :else
      (let [nbrs (:neighbors scratch)]
        (loop [frontier [cur] visited #{cur} d 0]
          (if (or (>= d (long margin)) (empty? frontier))
            false
            (let [nxt (vec (distinct
                            (for [idx frontier
                                  :let [^ints na (get nbrs (long idx))]
                                  k (range (alength na))
                                  :let [nb (long (aget na k))]
                                  :when (not (contains? visited nb))]
                              nb)))]
              (if (some #(= (long %) raw) nxt)
                true
                (recur nxt (into visited nxt) (inc d))))))))))

(defn- commit-slots!
  "Optimized atomic commit using slot indices directly. new-slots are appended
  birth slots (already in deterministic id order); dirty-slots are existing
  slots to validate/re-address. Mutates work-state arrays."
  [state new-slots dirty-slots {:keys [reason force cow?]}]
  (let [n (long (:n state))
        L (long (:L state))
        addrs ^longs (:addrs state)
        addr-idxs ^ints (:addr-idxs state)
        raw-cache ^ints (:raw-cache-idx state)
        raw-valid ^ints (:raw-valid state)
        need-raw ^ints (:need-raw state)
        need-cur ^ints (:need-cur state)
        need-occ ^longs (:need-occ state)
        ^ints occ (:occ state)
        occ-ver (long (:occ-version state))
        versions ^ints (:versions state)
        ^doubles pos (:positions state)
        margin (long (:hysteresis-margin state))
        n-new (count new-slots)
        old-count (- n n-new)
        slot-ids (:slot-ids state)
        force-ids (if (seq force) (set force) #{})
        dirty-clean (if (pos? n-new)
                      (vec (remove #(>= (long %) old-count) dirty-slots))
                      dirty-slots)
        tbl (table L)
        scratch (get-assign-scratch tbl)
        force-nonempty? (pos? (count force-ids))
        needs
        (if (empty? dirty-clean)
          []
          (let [out (volatile! [])]
            (loop [ds dirty-clean]
              (when (seq ds)
                (let [slot (long (first ds))
                      cur (long (aget addrs slot))
                      cur-idx (long (aget addr-idxs slot))
                      forced? (and (boolean force-nonempty?)
                                   (contains? force-ids (nth slot-ids slot)))
                      cached (long (aget raw-cache slot))
                      valid? (= 1 (long (aget raw-valid slot)))
                      o (* 3 slot)
                      px (double (aget pos o))
                      py (double (aget pos (+ o 1)))
                      pz (double (aget pos (+ o 2)))
                      inside? (and (>= cached 0)
                                   (cell-in-caps? scratch cached px py pz))]
                  (when-not (and inside? valid? (not forced?))
                    (let [raw-idx (cond
                                    inside? cached
                                    (and (>= cached 0)
                                         (cell-contains-cached?
                                          scratch cached px py pz))
                                    cached
                                    :else
                                    (let [r (raw-idx-slot* pos L scratch slot)]
                                      (aset raw-cache slot (int r))
                                      r))
                          need? (cond
                                  forced? true
                                  (zero? margin) (not= raw-idx cur-idx)
                                  :else (not (hop-within-idx?
                                              scratch cur-idx raw-idx margin)))]
                      (if need?
                        (if (and (not forced?)
                                 (zero? n-new)
                                 (= raw-idx (long (aget need-raw slot)))
                                 (= cur-idx (long (aget need-cur slot)))
                                 (= occ-ver (long (aget need-occ slot))))
                          (aset raw-valid slot (int 0))
                          (do (aset raw-valid slot (int 0))
                              (vswap! out conj [slot cur cur-idx raw-idx])))
                        (aset raw-valid slot (int 1))))))
                (recur (rest ds))))
            @out))
        n-needs (count needs)]
    (if (and (zero? n-new) (zero? n-needs))
      (assoc state
             :persistence-total (+ (long (:persistence-total state)) n))
      (let [state (if cow?
                    (assoc state
                           :addrs (copy-longs (:addrs state))
                           :addr-idxs (copy-ints (:addr-idxs state))
                           :raw-cache-idx (copy-ints (:raw-cache-idx state))
                           :raw-valid (copy-ints (:raw-valid state))
                           :need-raw (copy-ints (:need-raw state))
                           :need-cur (copy-ints (:need-cur state))
                           :need-occ (copy-longs (:need-occ state))
                           :versions (copy-ints (:versions state))
                           :occ (copy-ints (:occ state)))
                    state)
            addrs ^longs (:addrs state)
            addr-idxs ^ints (:addr-idxs state)
            raw-cache ^ints (:raw-cache-idx state)
            raw-valid ^ints (:raw-valid state)
            need-raw ^ints (:need-raw state)
            need-cur ^ints (:need-cur state)
            need-occ ^longs (:need-occ state)
            ^ints occ (:occ state)
            versions ^ints (:versions state)
            cells ^longs (:cells scratch)
            _ (loop [slots new-slots]
                (if (seq slots)
                  (let [slot (long (first slots))
                        raw-idx (raw-idx-slot* pos L scratch slot)
                        _ (aset raw-cache slot (int raw-idx))
                        idx (assign-nearest-free-idx scratch raw-idx occ)
                        cell (long (aget cells (long idx)))]
                    (aset occ (int idx) 1)
                    (aset addrs slot cell)
                    (aset addr-idxs slot (int idx))
                    (recur (rest slots)))
                  nil))
            needs-sorted (if (> n-needs 1)
                           (vec (sort-by (fn [[slot _ _ _]]
                                           (pr-str (nth slot-ids (long slot))))
                                         needs))
                           needs)
            changes
            (loop [ns needs-sorted
                   changes []]
              (if (seq ns)
                (let [[slot cur cur-idx raw-idx] (first ns)
                      slot (long slot)
                      _ (aset occ (int cur-idx) 0)
                      idx (assign-nearest-free-idx scratch raw-idx occ)]
                  (if (= (long idx) (long cur-idx))
                    (do (aset occ (int idx) 1)
                        (aset need-raw slot (int raw-idx))
                        (aset need-cur slot (int cur-idx))
                        (aset need-occ slot (long occ-ver))
                        (aset raw-valid slot (int 0))
                        (recur (rest ns) changes))
                    (let [new-cell (long (aget cells (long idx)))
                          v (inc (long (aget versions slot)))]
                      (aset occ (int idx) 1)
                      (aset addrs slot new-cell)
                      (aset addr-idxs slot (int idx))
                      (aset need-raw slot (int -1))
                      (aset need-cur slot (int -1))
                      (aset need-occ slot (long -1))
                      (aset raw-valid slot (int 0))
                      (aset versions slot (int v))
                      (recur (rest ns)
                             (conj changes
                                   {:id (nth slot-ids slot)
                                    :old cur :new new-cell
                                    :version v})))))
                changes))
            n-changed (count changes)
            epoch0 (long (:address-epoch state))
            epoch (if (pos? n-changed) (inc epoch0) epoch0)
            records (if (pos? n-changed)
                      (mapv (fn [c]
                              (assoc c :epoch epoch :reason (or reason :step)))
                            changes)
                      [])
            log0 (:address-changes state)
            log1 (if (seq records)
                   (let [all (into log0 records)]
                     (if (> (count all) address-change-log-cap)
                       (vec (subvec all (- (count all) address-change-log-cap)))
                       all))
                   log0)]
        (assoc state
               :address-epoch epoch
               :occ-version (if (or (pos? n-new) (pos? n-changed))
                              (inc occ-ver)
                              occ-ver)
               :address-change-count (+ (long (:address-change-count state))
                                        n-changed)
               :persistence-total (+ (long (:persistence-total state)) old-count)
               :persistence-changed (+ (long (:persistence-changed state))
                                       n-changed)
               :address-changes log1)))))

(defn- commit-with-births!
  "ID-based wrapper over commit-slots! (public commits, hints, sleep, frozen)."
  [state new-ids dirty-ids opts]
  (let [id->slot (:id->slot state)
        slot-ids (:slot-ids state)
        new-slots (vec (for [id (sort-by pr-str (distinct new-ids))]
                         (long (get id->slot id))))
        dirty-ids (vec (sort-by pr-str (distinct dirty-ids)))
        dirty-slots (vec (keep #(get id->slot %) dirty-ids))]
    (commit-slots! state new-slots dirty-slots opts)))

(defn commit-addresses
  "Public atomic address commit for a state and dirty existing ids. opts:
  :reason keyword, :force set of ids to re-address even within hysteresis."
  ([state dirty-ids] (commit-addresses state dirty-ids {}))
  ([state dirty-ids opts]
   (let [work (clone-state state)]
     (commit-with-births! work [] dirty-ids opts))))

;; --- attraction / hints / repulsion work ------------------------------------

(defn- apply-attraction-work!
  [state id-a id-b w]
  (let [slot-a (get (:id->slot state) id-a)
        slot-b (get (:id->slot state) id-b)]
    (if (or (nil? slot-a) (nil? slot-b))
      state
      (let [sa (long slot-a) sb (long slot-b)
            ^doubles p (:positions state)
            oa (* 3 sa) ob (* 3 sb)
            uax (double (aget p oa))
            uay (double (aget p (+ oa 1)))
            uaz (double (aget p (+ oa 2)))
            ubx (double (aget p ob))
            uby (double (aget p (+ ob 1)))
            ubz (double (aget p (+ ob 2)))
            ^longs ks (:ks state)
            ka (long (aget ks sa))
            kb (long (aget ks sb))
            aa (* (/ (double eta0) (+ 1.0 (/ (double ka) (double kappa))))
                  (double w))
            ab (* (/ (double eta0) (+ 1.0 (/ (double kb) (double kappa))))
                  (double w))
            nax (+ uax (* aa (- ubx uax)))
            nay (+ uay (* aa (- uby uay)))
            naz (+ uaz (* aa (- ubz uaz)))
            nbx (+ ubx (* ab (- uax ubx)))
            nby (+ uby (* ab (- uay uby)))
            nbz (+ ubz (* ab (- uaz ubz)))
            na (Math/sqrt (+ (* nax nax) (* nay nay) (* naz naz)))
            nb (Math/sqrt (+ (* nbx nbx) (* nby nby) (* nbz nbz)))
            ^longs flags (:anchor-flags state)
            anchor-a? (= 1 (long (aget flags sa)))
            anchor-b? (= 1 (long (aget flags sb)))]
        (when (and (not anchor-a?) (> na 1.0e-12))
          (aset p oa (/ nax na))
          (aset p (+ oa 1) (/ nay na))
          (aset p (+ oa 2) (/ naz na)))
        (when (and (not anchor-b?) (> nb 1.0e-12))
          (aset p ob (/ nbx nb))
          (aset p (+ ob 1) (/ nby nb))
          (aset p (+ ob 2) (/ nbz nb)))
        (aset ks sa (long (inc ka)))
        (aset ks sb (long (inc kb)))
        state))))

(defn- apply-hint-events-work! [state]
  (let [ids (tracked-ids state)
        events (hint-events ids (:hints state))
        exclude (:exclude-pairs state)]
    (loop [evs events
           s state
           dirty #{}]
      (if (seq evs)
        (let [e (first evs)
              a (:a e) b (:b e) w (:w e)
              cp (canonical-pair a b)]
          (if (contains? exclude cp)
            (recur (rest evs) s dirty)
            (let [s1 (assoc s :affinity
                            (add-affinity (:affinity s) a b w))
                  s2 (apply-attraction-work! s1 a b w)]
              (recur (rest evs) s2 (-> dirty (conj a) (conj b))))))
        [s dirty]))))

(defn- repulsion-work-clj!
  "Clojure reference for one S=8 repulsion sweep (fallback for n>64)."
  [state]
  (let [n (long (:n state))]
    (if (< n 2)
      [state #{}]
      (let [slots (:slot-ids state)
            eta (double (:eta-rep state))
            ^doubles p (:positions state)
            ^longs flags (:anchor-flags state)
            rel-partners (:rel-partners state)
            id-groups (:id-groups state)
            id-roots (:id-roots state)
            ^longs masks (:skip-masks state)
            use-masks? (some? masks)
            [moved rng-state]
            (loop [s 0 st (long (:rep-rng-state state)) moved #{}]
              (if (< s (long repulsion-samples))
                (let [g -7046029254386353131
                      m1 -4658895280553007687
                      m2 -7723592293110705685
                      ;; first uniform draw over n
                      z0a (unchecked-add st g)
                      z1a (*                            (bit-xor z0a (unsigned-bit-shift-right z0a 30)) m1)
                      z2a (*                            (bit-xor z1a (unsigned-bit-shift-right z1a 27)) m2)
                      za (bit-xor z2a (unsigned-bit-shift-right z2a 31))
                      i (mod (bit-and za 0x7fffffff) n)
                      ;; second uniform draw over n-1
                      z0b (unchecked-add z0a g)
                      z1b (*                            (bit-xor z0b (unsigned-bit-shift-right z0b 30)) m1)
                      z2b (*                            (bit-xor z1b (unsigned-bit-shift-right z1b 27)) m2)
                      zb (bit-xor z2b (unsigned-bit-shift-right z2b 31))
                      j0 (mod (bit-and zb 0x7fffffff) (dec n))
                      j (if (< j0 i) j0 (inc j0))
                      ia (long i) jb (long j)
                      id-a (nth slots ia)
                      id-b (nth slots jb)
                      skip? (if use-masks?
                              (or (= 1 (long (aget flags ia)))
                                  (= 1 (long (aget flags jb)))
                                  (not (zero?
                                        (bit-and (aget masks ia)
                                                 (bit-shift-left 1 jb)))))
                              (or (= 1 (long (aget flags ia)))
                                  (= 1 (long (aget flags jb)))
                                  (contains? (get rel-partners id-a #{}) id-b)
                                  (let [ga (get id-groups id-a #{})
                                        gb (get id-groups id-b #{})]
                                    (some #(contains? gb %) ga))
                                  (let [ra (get id-roots id-a)
                                        rb (get id-roots id-b)]
                                    (and (some? ra) (some? rb) (= ra rb)))))]
                  (if skip?
                    (recur (inc s) z0b moved)
                    (let [oa (* 3 ia) ob (* 3 jb)
                          uax (double (aget p oa))
                          uay (double (aget p (+ oa 1)))
                          uaz (double (aget p (+ oa 2)))
                          ubx (double (aget p ob))
                          uby (double (aget p (+ ob 1)))
                          ubz (double (aget p (+ ob 2)))
                          d (+ (* uax ubx) (* uay uby) (* uaz ubz))]
                      (if (and (> d (double repulsion-cos-threshold))
                               (not (zero? eta)))
                        (let [nax (+ uax (* eta (- uax ubx)))
                              nay (+ uay (* eta (- uay uby)))
                              naz (+ uaz (* eta (- uaz ubz)))
                              nbx (+ ubx (* eta (- ubx uax)))
                              nby (+ uby (* eta (- uby uay)))
                              nbz (+ ubz (* eta (- ubz uaz)))
                              na (Math/sqrt (+ (* nax nax) (* nay nay) (* naz naz)))
                              nb (Math/sqrt (+ (* nbx nbx) (* nby nby) (* nbz nbz)))]
                          (when (> na 1.0e-12)
                            (aset p oa (/ nax na))
                            (aset p (+ oa 1) (/ nay na))
                            (aset p (+ oa 2) (/ naz na)))
                          (when (> nb 1.0e-12)
                            (aset p ob (/ nbx nb))
                            (aset p (+ ob 1) (/ nby nb))
                            (aset p (+ ob 2) (/ nbz nb)))
                          (recur (inc s) z0b (-> moved (conj ia) (conj jb))))
                        (recur (inc s) z0b moved)))))
                [moved st]))]
        [(assoc state :rep-rng-state (long rng-state)) moved]))))

(defn- repulsion-native!
  "Native skip/dot/repel loop over 8 pre-drawn slot pairs. Writes the moved
  slot bitmask into out; pure double math and bit ops (no overflow)."
  [^doubles p ^longs flags ^longs masks ^long n ^double eta ^double thresh
   ^longs draws ^longs out]
  (native [^doubles p ^longs flags ^longs masks ^long n ^double eta
           ^double thresh ^longs draws ^longs out]
    (loop [s 0 mask 0]
      (if (< s 8)
        (let [ia (aget draws (* 2 s))
              jb (aget draws (+ (* 2 s) 1))
              skip (if (or (= 1 (aget flags ia))
                           (= 1 (aget flags jb))
                           (not (zero? (bit-and (aget masks ia)
                                                (bit-shift-left 1 jb)))))
                     1 0)]
          (if (= skip 1)
            (recur (inc s) mask)
            (let [oa (* 3 ia)
                  ob (* 3 jb)
                  uax (aget p oa)
                  uay (aget p (+ oa 1))
                  uaz (aget p (+ oa 2))
                  ubx (aget p ob)
                  uby (aget p (+ ob 1))
                  ubz (aget p (+ ob 2))
                  d (+ (* uax ubx) (* uay uby) (* uaz ubz))]
              (if (and (> d thresh) (> eta 0.0))
                (let [nax (+ uax (* eta (- uax ubx)))
                      nay (+ uay (* eta (- uay uby)))
                      naz (+ uaz (* eta (- uaz ubz)))
                      nbx (+ ubx (* eta (- ubx uax)))
                      nby (+ uby (* eta (- uby uay)))
                      nbz (+ ubz (* eta (- ubz uaz)))
                      na (Math/sqrt (+ (* nax nax) (* nay nay) (* naz naz)))
                      nb (Math/sqrt (+ (* nbx nbx) (* nby nby) (* nbz nbz)))]
                  (if (> na 1e-12)
                    (do (aset p oa (/ nax na))
                        (aset p (+ oa 1) (/ nay na))
                        (aset p (+ oa 2) (/ naz na))))
                  (if (> nb 1e-12)
                    (do (aset p ob (/ nbx nb))
                        (aset p (+ ob 1) (/ nby nb))
                        (aset p (+ ob 2) (/ nbz nb))))
                  (recur (inc s)
                         (bit-or mask (bit-shift-left 1 ia)
                                 (bit-shift-left 1 jb))))
                (recur (inc s) mask)))))
        (aset out 0 mask))))
  nil)

(defn- repulsion-work! [state]
  (let [n (long (:n state))
        masks (:skip-masks state)]
    (if (and masks (>= n 2) (<= n 62))
      (let [r (rng-from-state (:rep-rng-state state))
            draws (long-array 16)]
        (dotimes [s (long repulsion-samples)]
          (let [i (rng/next-int! r n)
                j0 (rng/next-int! r (dec n))
                j (if (< j0 i) j0 (inc j0))]
            (aset draws (* 2 s) (long i))
            (aset draws (+ (* 2 s) 1) (long j))))
        (let [newst (rng/state r)
              out (long-array 1)]
          (repulsion-native! ^doubles (:positions state)
                             ^longs (:anchor-flags state)
                             ^longs masks
                             n
                             (double (:eta-rep state))
                             (double repulsion-cos-threshold)
                             draws out)
          (let [mask (long (aget out 0))
                moved (loop [i 0 outm #{}]
                        (if (< i n)
                          (if (not (zero? (bit-and mask (bit-shift-left 1 i))))
                            (recur (inc i) (conj outm i))
                            (recur (inc i) outm))
                          outm))]
            [(assoc state :rep-rng-state (long newst)) moved])))
      (repulsion-work-clj! state))))

(defn apply-repulsion
  "Public single repulsion sweep (no address commit), useful for tests and
  deterministic step composition."
  [state]
  (let [work (clone-state state)]
    (first (repulsion-work! work))))

(defn hint-sweep
  "Public hint sweep: apply current hint events over tracked ids, then commit
  addresses (reason :hint). Does not increment stream-event count."
  [state]
  (let [work (clone-state state)]
    (let [[s dirty] (apply-hint-events-work! work)]
      (commit-with-births! s [] dirty {:reason :hint}))))

(defn- tracked-anchor-changes! [state]
  (let [anchors (:coord-anchors state)
        coords (:coordinates (:hints state))
        slots (:slot-ids state)
        n (count slots)]
    (loop [i 0 s state dirty #{} force #{}]
      (if (< i n)
        (let [id (nth slots i)
              has? (contains? coords id)
              old-anchor? (= 1 (aget ^longs (:anchor-flags s) i))
              oldu (get-pos s i)]
          (if has?
            (let [nu (get anchors id)
                  changed? (or (not old-anchor?) (not= oldu nu))]
              (aset ^longs (:anchor-flags s) i 1)
              (if changed?
                (do
                  (set-pos! s i nu)
                  (recur (inc i) s (conj dirty id) (conj force id)))
                (recur (inc i) s dirty force)))
            (do
              (when old-anchor?
                (aset ^longs (:anchor-flags s) i 0))
              (recur (inc i) s dirty force))))
        [s dirty force]))))

(defn change-hints
  "Update hints state, recompute clamped coordinate anchors (forcing anchor
  re-addressing when their target changes), sweep hint events immediately,
  and commit addresses (reason :hint). Frozen maps only update hints state."
  [state new-hints]
  (let [ch (canonical-hints new-hints)
        derived (derive-hints ch)
        s0 (assoc state :hints ch :rel-pairs (:rel-pairs derived)
                  :rel-partners (:rel-partners derived) :id-groups (:id-groups derived)
                  :id-roots (:id-roots derived) :coord-anchors (:coord-anchors derived))]
    (if (:frozen? s0)
      (if-let [^longs m (:skip-masks s0)]
        (rebuild-skip-masks (assoc s0 :skip-masks (copy-longs m)))
        s0)
      (let [work (clone-state s0)
            work (if (:skip-masks work) (rebuild-skip-masks work) work)
            [s1 dirty0 force] (tracked-anchor-changes! work)
            [s2 dirty1] (apply-hint-events-work! s1)
            dirty (into dirty0 dirty1)]
        (commit-with-births! s2 [] dirty {:reason :hint :force force})))))

;; --- birth -------------------------------------------------------------------

(defn- birth-position!
  "Compute birth position for non-coordinate id from active context and
  birth RNG state. Returns [u new-birth-rng-state]."
  [state context-ids]
  (let [positions (mapv (fn [id] (get-pos state (long (get (:id->slot state) id))))
                        context-ids)
        sumv (reduce (fn [acc u]
                       [(+ (double (nth acc 0)) (double (nth u 0)))
                        (+ (double (nth acc 1)) (double (nth u 1)))
                        (+ (double (nth acc 2)) (double (nth u 2)))])
                     [0.0 0.0 0.0] positions)
        c (let [n (norm3 sumv)]
            (if (> n 1.0e-12)
              (mapv #(/ (double %) n) sumv)
              [0.0 0.0 0.0]))
        r (rng-from-state (:birth-rng-state state))
        j (mapv (fn [_] (* (double jitter-sigma) (draw-normal! r))) (range 3))
        u (normalize3 (mapv + c j) [1.0 0.0 0.0])]
    [u (rng/state r)]))

(defn- birth-ids!
  "Birth untracked ids in sorted order into work state. Returns [state new-ids]."
  [state active-set event-index]
  (let [id-set (set (:slot-ids state))
        untracked (vec (sort-by pr-str (remove id-set (distinct active-set))))
        recent-sets (:recent-steps state)]
    (loop [ids untracked s state new-ids []]
      (if (seq ids)
        (let [id (first ids)
              anchors (:coord-anchors s)
              coords (:coordinates (:hints s))]
          (if (contains? coords id)
            (let [u (get anchors id)
                  s1 (add-slot! s id u 1 0 true (long event-index))]
              (recur (rest ids) s1 (conj new-ids id)))
            (let [tracked-now (set (:slot-ids s))
                  ctx (vec (sort-by pr-str
                                    (distinct
                                     (filter #(and (not= % id)
                                                   (contains? tracked-now %))
                                             (concat active-set
                                                     (mapcat seq recent-sets))))))
                  [u new-birth-state] (birth-position! s ctx)
                  s1 (add-slot! (assoc s :birth-rng-state new-birth-state)
                                id u 1 0 false (long event-index))]
              (recur (rest ids) s1 (conj new-ids id)))))
        [s new-ids]))))

;; --- step and sleep ----------------------------------------------------------

(defn- update-history [state active]
  (let [prev (:recent-steps state)
        all (conj (vec prev) active)
        len (count all)
        keep-n (dec (long temporal-window))]
    (assoc state :recent-steps
           (if (> len keep-n) (subvec all (- len keep-n)) all))))

(defn- dirty-slots-from-flags [state ^ints flags]
  (let [n (long (:n state))]
    (loop [i 0 out []]
      (if (< i n)
        (if (= 1 (long (aget flags i)))
          (recur (inc i) (conj out i))
          (recur (inc i) out))
        out))))

(defn step
  "Process one stream step (one stream event) with active feature ids.
  Births -> chronological pair events -> repulsion -> periodic hint sweep
  (every 100 events) -> atomic address commit. Does not run sleep; callers
  invoke consolidate at the pre-registered schedule.

  Copy-on-write: non-birth steps clone only the arrays they actually mutate
  (positions/ks on attraction/repulsion, raw cache/valid masks and only the
  commit arrays when an address commit needs them; the full occupancy buffer
  is copied lazily only on births or address changes). Unmodified arrays are
  shared with the input state, which remains immutable."
  [state active-ids]
  (let [active (if (= 1 (count active-ids))
                 (vec active-ids)
                 (vec (sort-by pr-str (distinct active-ids))))
        T (inc (long (:stream-event-count state)))
        id->slot0 (:id->slot state)
        tracked-all? (every? #(contains? id->slot0 %) active)
        pre-n (long (:n state))
        need-births? (and (not tracked-all?) (seq active))
        work0 (assoc (if need-births? (clone-state state) state)
                     :stream-event-count T)
        work1 (if need-births?
                (first (birth-ids! work0 active T))
                work0)
        new-slots (vec (range pre-n (long (:n work1))))
        work1 (if (and (seq new-slots) (:skip-masks work1))
                (rebuild-skip-masks work1)
                work1)]
    (if (:frozen? work1)
      (let [s2 (commit-slots! work1 new-slots [] {:reason :step})
            s3 (update-history s2 active)]
        s3)
      (let [nmax (int (:n-max work1))
            dirty-flags (int-array nmax)
            prev-steps (:recent-steps work1)
            exclude-nb (:exclude-neighbors work1)
            exclude-empty? (empty? exclude-nb)
            n-hist (count prev-steps)
            singleton? (and (= 1 (count active))
                            (every? #(<= (count %) 1) prev-steps))
            [s2 n-pairs pos-ks-owned?]
            (if singleton?
              (let [cur (first active)
                    cur-slot (long (get (:id->slot work1) cur))
                    max-dt (min (dec (long temporal-window)) n-hist)]
                (loop [dt 1 s work1 n 0 owned? need-births?]
                  (if (<= dt max-dt)
                    (let [prev-step (nth prev-steps (- n-hist dt))
                          prev-tok (first prev-step)]
                      (if (or (nil? prev-tok)
                              (= prev-tok cur)
                              (and (not exclude-empty?)
                                   (contains? (get exclude-nb prev-tok #{}) cur)))
                        (recur (inc dt) s n owned?)
                        (let [w (if (= dt 1) 2.0 1.0)
                              [pa pb] (canonical-pair cur prev-tok)
                              slot-prev (long (get (:id->slot s) prev-tok))
                              s (if owned? s (own-pos-ks s))
                              s1 (apply-attraction-work! s pa pb w)
                              s2 (assoc s1 :affinity
                                        (add-affinity (:affinity s1) pa pb w))]
                          (aset dirty-flags cur-slot 1)
                          (aset dirty-flags slot-prev 1)
                          (recur (inc dt) s2 (inc n) true))))
                    [s n owned?])))
              (let [evs (pair-events prev-steps active)]
                (loop [es evs s work1 n 0 owned? need-births?]
                  (if (seq es)
                    (let [e (first es)
                          a (:a e) b (:b e) w (:w e)
                          cp [a b]]
                      (if (contains? (:exclude-pairs s) cp)
                        (recur (rest es) s n owned?)
                        (let [sa (long (get (:id->slot s) a))
                              sb (long (get (:id->slot s) b))
                              s (if owned? s (own-pos-ks s))
                              s1 (apply-attraction-work! s a b w)
                              s2 (assoc s1 :affinity
                                        (add-affinity (:affinity s1) a b w))]
                          (aset dirty-flags (int sa) 1)
                          (aset dirty-flags (int sb) 1)
                          (recur (rest es) s2 (inc n) true))))
                    [s n owned?]))))
            s3 (if (pos? (long n-pairs))
                 (assoc s2 :pair-event-count
                        (+ (long (:pair-event-count s2)) (long n-pairs)))
                 s2)
            s3 (if (and (>= (long (:n s3)) 2)
                        (not pos-ks-owned?)
                        (not (zero? (double (:eta-rep s3)))))
                 (own-pos-ks s3)
                 s3)
            pos-ks-owned? (or pos-ks-owned?
                              (and (>= (long (:n s3)) 2)
                                   (not (zero? (double (:eta-rep s3))))))
            [s4 repelled] (repulsion-work! s3)
            _ (doseq [slot repelled]
                (aset dirty-flags (int slot) 1))
            [s5 hint-dirty]
            (if (zero? (mod T (long hint-sweep-interval)))
              (let [s (if pos-ks-owned? s4 (own-pos-ks s4))]
                (apply-hint-events-work! s))
              [s4 #{}])
            _ (let [id->slot (:id->slot s5)]
                (doseq [id hint-dirty]
                  (when-let [slot (get id->slot id)]
                    (aset dirty-flags (int slot) 1))))
            dirty-slots (dirty-slots-from-flags s5 dirty-flags)
            s5 (if (and (not need-births?) (seq dirty-slots))
                 (assoc s5
                        :raw-cache-idx (copy-ints (:raw-cache-idx s5))
                        :raw-valid (copy-ints (:raw-valid s5)))
                 s5)
            s6 (commit-slots! s5 new-slots dirty-slots
                              {:reason :step :cow? (not need-births?)})
            s7 (update-history s6 active)]
        s7))))

(defn sleep-scheduled?
  "True when sleep is scheduled at stream event count (every interval events,
  default 500) or on the final event if not already at a multiple."
  ([event-count final?]
   (sleep-scheduled? event-count final? sleep-interval))
  ([event-count final? interval]
   (let [c (long event-count)
         i (long interval)]
     (when-not (pos? i)
       (throw (ex-info "sleep interval must be positive" {:interval interval})))
     (boolean
      (and (pos? c)
           (or (zero? (mod c i))
               (and final? (not (zero? (mod c i))))))))))

(defn- excluded-hint-affinities [ids hints idx exclude-pairs]
  (let [h (spatial/hint-affinities ids hints)]
    (if (seq exclude-pairs)
      (let [pairs (into #{}
                        (keep (fn [[a b]]
                                (let [ia (get idx a) ib (get idx b)]
                                  (when (and (some? ia) (some? ib))
                                    [(min (long ia) (long ib))
                                     (max (long ia) (long ib))]))))
                        exclude-pairs)]
        (into {} (for [[src A] h]
                   [src (spatial/exclude-affinity-pairs A pairs)])))
      h)))

(defn batch-affinity
  "Build the normalized batch affinity over tracked ids from the capped
  accumulator (temporal source) plus current hint affinities. Coordinates are
  excluded from hint sources unless opts :include-coordinates? is true."
  [state opts]
  (let [ids (tracked-ids state)
        n (count ids)
        idx (into {} (map-indexed (fn [i id] [id i]) ids))
        aff (:affinity state)
        raw-rows (vec (repeat n {}))
        rows0 (if (zero? n)
                []
                (reduce
                 (fn [rows [id row]]
                   (let [i (long (get idx id))]
                     (reduce
                      (fn [rows [p w]]
                        (if-let [j (get idx p)]
                          (let [j (long j)]
                            (if (and (< i j) (pos? (double w)))
                              (-> rows
                                  (update i #(assoc % j (double w)))
                                  (update j #(assoc % i (double w))))
                              rows))
                          rows))
                      rows row)))
                 raw-rows aff))
        mx (double (reduce max 0.0
                           (for [r rows0 v (vals r)] (double v))))
        temporal (when (pos? mx)
                   {:n n
                    :rows (vec (for [i (range n)]
                                 (into {i 1.0}
                                       (for [[j v] (get rows0 i)]
                                         [(long j) (min 1.0 (/ (double v) mx))]))))})
        hsrc0 (if (pos? n)
                (excluded-hint-affinities ids (:hints state) idx
                                          (:exclude-pairs state))
                {})
        hsrc (if (:include-coordinates? opts)
               hsrc0
               (dissoc hsrc0 :coordinates))
        sources (cond-> hsrc temporal (assoc :temporal temporal))
        comb (if (pos? n)
               (spatial/combine-affinities ids sources spatial/source-weights)
               {:A nil :weights {} :active-sources [] :source-shares {}})]
    {:ids ids
     :A (:A comb)
     :combined comb
     :sources sources}))

(defn batch-layout
  "S1 spectral eigenmap target unit positions and quantized unique addresses
  over tracked ids from the accumulator + hints (coordinates included when
  :include-coordinates? true; default false for sleep targets)."
  ([state] (batch-layout state {}))
  ([state opts]
   (let [ids (tracked-ids state)
         n (count ids)
         aff (batch-affinity state opts)]
     (if (zero? n)
       {:ids [] :positions {} :addresses {} :L (:L state)}
       (let [vecs (spatial/spectral-unit-vectors (:A aff))
             L (long (:L state))
             tbl (table L)
             scratch (get-assign-scratch tbl)
             occ (int-array (long (:M tbl)))
             positions (into {} (map-indexed (fn [i id] [id (nth vecs i)]) ids))
             addresses
             (loop [ids ids out {}]
               (if (seq ids)
                 (let [id (first ids)
                       u (get positions id)
                       raw (raw-cell L u)
                       a (assign-nearest-free scratch raw occ)
                       ai (int (or (get (:cell-index tbl) a) 0))]
                   (aset occ ai 1)
                   (recur (rest ids) (assoc out id a)))
                 out))]
         {:ids ids :positions positions :addresses addresses :L L})))))

(defn- mat3-vec [m v]
  (let [[x y z] v]
    [(+ (* (double (get-in m [0 0])) x)
        (* (double (get-in m [0 1])) y)
        (* (double (get-in m [0 2])) z))
     (+ (* (double (get-in m [1 0])) x)
        (* (double (get-in m [1 1])) y)
        (* (double (get-in m [1 2])) z))
     (+ (* (double (get-in m [2 0])) x)
        (* (double (get-in m [2 1])) y)
        (* (double (get-in m [2 2])) z))]))

(defn- outer3 [a b]
  (let [[ax ay az] a
        [bx by bz] b]
    [[(* ax bx) (* ax by) (* ax bz)]
     [(* ay bx) (* ay by) (* ay bz)]
     [(* az bx) (* az by) (* az bz)]]))

(defn- mat3-add [a b]
  (mapv (fn [ra rb] (mapv + ra rb)) a b))

(defn- mat3-transpose [m]
  (vec (for [i (range 3)]
         (vec (for [j (range 3)] (get-in m [j i]))))))

(defn- mat3-mul [a b]
  (let [bt (mat3-transpose b)]
    (mapv (fn [ra] (mapv #(dot3 ra %) bt)) a)))

(defn- residual3 [v u]
  (let [d (dot3 v u)]
    (mapv (fn [x y] (- (double x) (* d (double y)))) v u)))

(defn- orthogonal-completion [us]
  (let [cands [[1.0 0.0 0.0] [0.0 1.0 0.0] [0.0 0.0 1.0]]
        scored (mapv (fn [c]
                       (let [v (reduce residual3 c us)]
                         [(norm3 v) v]))
                     cands)
        best (first (sort-by (fn [[n _]] (- (double n))) scored))]
    (normalize3 (nth best 1) [1.0 0.0 0.0])))

(defn- polar-frame [c]
  (let [{:keys [values vectors]}
        (graph/symmetric-eigen (mat3-mul (mat3-transpose c) c))
        sigmas (mapv #(Math/sqrt (max 0.0 (double %))) values)
        tol (* 1.0e-5 (max 1.0 (double (or (first sigmas) 0.0))))
        us (reduce (fn [acc [sigma v]]
                     (if (> (double sigma) tol)
                       (let [u (reduce residual3 (mat3-vec c v) acc)
                             n (norm3 u)]
                         (if (> n tol)
                           (conj acc (normalize3 u [0.0 0.0 0.0]))
                           (conj acc (orthogonal-completion acc))))
                       (conj acc (orthogonal-completion acc))))
                   [] (map vector sigmas vectors))
        [u0 u1 u2] us
        [v0 v1 v2] vectors]
    (mat3-add (mat3-add (outer3 v0 u0) (outer3 v1 u1))
              (outer3 v2 u2))))

(defn- procrustes-frame [current targets]
  (let [c (reduce mat3-add
                  [[0.0 0.0 0.0] [0.0 0.0 0.0] [0.0 0.0 0.0]]
                  (map (fn [p t] (outer3 t p)) current targets))]
    (polar-frame c)))

(defn- align-targets [state ids targets]
  (let [current (mapv (fn [id]
                        (get-pos state (long (get (:id->slot state) id))))
                      ids)
        tvecs (mapv (fn [id] (get targets id [1.0 0.0 0.0])) ids)
        frame (procrustes-frame current tvecs)]
    (into {}
          (for [[id t] (map vector ids tvecs)]
            [id (normalize3 (mat3-vec frame t) t)]))))

(defn consolidate
  "Anchored sleep consolidation: compute batch spectral targets from the
  capped accumulator + hint affinities (coordinates excluded), anchor-blend
  non-anchor positions with lambda_sleep, re-quantize with hysteresis, and
  commit one epoch if any address changes. Not a stream event."
  [state]
  (if (:frozen? state)
    state
    (let [work (clone-state state)
          batch (batch-layout work {:include-coordinates? false})
          ids (tracked-ids work)
          targets (align-targets work ids (:positions batch))
          lam (double (:lambda-sleep work lambda-sleep))
          dirty
          (reduce
           (fn [dirty id]
             (let [slot (long (get (:id->slot work) id))
                   anchor? (= 1 (aget ^longs (:anchor-flags work) slot))]
               (if anchor?
                 dirty
                 (let [old (get-pos work slot)
                       tgt (get targets id old)
                       blended (mapv (fn [o t]
                                       (+ (* (- 1.0 lam) (double o))
                                          (* lam (double t))))
                                     old tgt)
                       nu (normalize3 blended old)]
                   (set-pos! work slot nu)
                   (conj dirty id)))))
           #{} ids)
          s1 (commit-with-births! work [] dirty {:reason :sleep})]
      (assoc s1 :consolidations (inc (long (:consolidations s1)))))))

;; --- snapshot / restore ------------------------------------------------------

(defn snapshot
  "EDN-safe full state snapshot/checkpoint."
  [state]
  (let [features (into {}
                       (for [id (:slot-ids state)
                             :let [slot (long (get (:id->slot state) id))]]
                         [id {:u (get-pos state slot)
                              :k (long (aget ^longs (:ks state) slot))
                              :addr (long (aget ^longs (:addrs state) slot))
                              :version (long (aget ^ints (:versions state) slot))
                              :anchor? (= 1 (aget ^longs (:anchor-flags state) slot))
                              :birth-event (long (aget ^longs (:birth-events state) slot))
                              :raw-cache-idx (long (aget ^ints (:raw-cache-idx state) slot))
                              :raw-valid (long (aget ^ints (:raw-valid state) slot))
                              :need-raw (long (aget ^ints (:need-raw state) slot))
                              :need-cur (long (aget ^ints (:need-cur state) slot))
                              :need-occ (long (aget ^longs (:need-occ state) slot))}]))]
    {:version layout-version
     :layout-version layout-version
     :seed (long (:seed state))
     :n-max (long (:n-max state))
     :L (long (:L state))
     :M (long (:M state))
     :eta-rep (double (:eta-rep state))
     :hysteresis-margin (long (:hysteresis-margin state))
     :lambda-sleep (double (:lambda-sleep state lambda-sleep))
     :sleep-interval (long (:sleep-interval state sleep-interval))
     :frozen? (boolean (:frozen? state))
     :exclude-pairs (vec (sort-by pair-key (:exclude-pairs state)))
     :slot-ids (vec (:slot-ids state))
     :stream-event-count (long (:stream-event-count state))
     :pair-event-count (long (:pair-event-count state))
     :occ-version (long (:occ-version state))
     :address-epoch (long (:address-epoch state))
     :address-change-count (long (:address-change-count state))
     :consolidations (long (:consolidations state))
     :persistence-total (long (:persistence-total state))
     :persistence-changed (long (:persistence-changed state))
     :birth-rng-state (long (:birth-rng-state state))
     :rep-rng-state (long (:rep-rng-state state))
     :hints (:hints state)
     :recent-steps (mapv (fn [s] (vec (sort-by pr-str s))) (:recent-steps state))
     :affinity (:affinity state)
     :address-changes (vec (:address-changes state))
     :features features}))

(defn restore
  "Restore a map from snapshot/checkpoint. Validates layout version, epoch and
  the cell address of each feature; opts :expected-epoch (optional) must match
  or throws deterministically."
  ([cp] (restore cp {}))
  ([cp opts]
   (when-not (map? cp)
     (throw (ex-info "online map checkpoint must be a map" {:checkpoint cp})))
   (when-not (and (= layout-version (:version cp))
                  (= layout-version (:layout-version cp)))
     (throw (ex-info "unsupported or missing online layout version"
                     {:version (:version cp)
                      :layout-version (:layout-version cp)})))
   (when (and (contains? opts :expected-epoch)
              (not= (long (:expected-epoch opts))
                    (long (:address-epoch cp))))
     (throw (ex-info "online map checkpoint epoch mismatch"
                     {:expected-epoch (:expected-epoch opts)
                      :checkpoint-epoch (:address-epoch cp)})))
   (let [nmax (long (:n-max cp))
         L (long (:L cp))
         _ (when-not (= L (long (:L (spatial/choose-resolution nmax))))
             (throw (ex-info "online map checkpoint resolution mismatch"
                             {:L L :n-max nmax})))
         slot-ids (vec (:slot-ids cp))
         nmax-int (int nmax)
         feats (:features cp)
         restore-tbl (table L)
         M (long (:M restore-tbl))
         _ (when (and (contains? cp :M) (not= (long (:M cp)) M))
             (throw (ex-info "online map checkpoint M mismatch"
                             {:M (:M cp) :expected M})))
         positions (double-array (* 3 nmax-int))
         ks (long-array nmax-int)
         addrs (long-array nmax-int)
         addr-idxs (int-array nmax-int)
         raw-cache-idx (int-array nmax-int)
         raw-valid (int-array nmax-int)
         need-raw (int-array nmax-int)
         need-cur (int-array nmax-int)
         need-occ (long-array nmax-int)
         versions (int-array nmax-int)
         anchor-flags (long-array nmax-int)
         birth-events (long-array nmax-int)
         occ (int-array M)
         _ (dotimes [i nmax-int]
             (aset raw-cache-idx i -1)
             (aset need-raw i -1)
             (aset need-cur i -1)
             (aset need-occ i -1))
         _ (dotimes [i (count slot-ids)]
             (let [id (nth slot-ids i)
                   f (get feats id)]
               (when-not f
                 (throw (ex-info "checkpoint missing feature" {:id id})))
               (let [u (mapv double (:u f))
                     o (* 3 i)
                     ai (int (given-cell-idx restore-tbl id (:addr f)))]
                 (aset positions o (double (nth u 0)))
                 (aset positions (+ o 1) (double (nth u 1)))
                 (aset positions (+ o 2) (double (nth u 2)))
                 (aset ks i (long (:k f)))
                 (aset addrs i (long (:addr f)))
                 (aset addr-idxs i ai)
                 (aset occ ai 1)
                 (aset raw-cache-idx i (int (:raw-cache-idx f -1)))
                 (aset raw-valid i (int (:raw-valid f 0)))
                 (aset need-raw i (int (:need-raw f -1)))
                 (aset need-cur i (int (:need-cur f -1)))
                 (aset need-occ i (long (:need-occ f -1)))
                 (aset versions i (int (:version f 0)))
                 (aset anchor-flags i (long (if (:anchor? f false) 1 0)))
                 (aset birth-events i (long (:birth-event f 0))))))
         hints (canonical-hints (:hints cp))
         derived (derive-hints hints)
         state {:version layout-version
                :layout-version layout-version
                :seed (long (:seed cp))
                :n-max nmax
                :L L
                :M M
                :eta-rep (double (:eta-rep cp))
                :hysteresis-margin (long (:hysteresis-margin cp))
                :lambda-sleep (double (if (contains? cp :lambda-sleep)
                                        (:lambda-sleep cp) lambda-sleep))
                :sleep-interval (long (if (contains? cp :sleep-interval)
                                        (:sleep-interval cp) sleep-interval))
                :frozen? (boolean (:frozen? cp))
                :exclude-pairs (normalize-exclude-pairs (:exclude-pairs cp))
                :exclude-neighbors (derive-exclude-neighbors (:exclude-pairs cp))
                :skip-masks (when (<= nmax 64) (long-array nmax-int))
                :slot-ids slot-ids
                :id->slot (into {} (map-indexed (fn [i id] [id i]) slot-ids))
                :n (long (count slot-ids))
                :occ occ
                :positions positions
                :ks ks
                :addrs addrs
                :addr-idxs addr-idxs
                :raw-cache-idx raw-cache-idx
                :raw-valid raw-valid
                :need-raw need-raw
                :need-cur need-cur
                :need-occ need-occ
                :occ-version (long (or (:occ-version cp) 0))
                :versions versions
                :anchor-flags anchor-flags
                :birth-events birth-events
                :hints hints
                :rel-pairs (:rel-pairs derived)
                :rel-partners (:rel-partners derived)
                :id-groups (:id-groups derived)
                :id-roots (:id-roots derived)
                :coord-anchors (:coord-anchors derived)
                :recent-steps (mapv vec (:recent-steps cp))
                :affinity (:affinity cp)
                :birth-rng-state (long (:birth-rng-state cp))
                :rep-rng-state (long (:rep-rng-state cp))
                :stream-event-count (long (:stream-event-count cp))
                :pair-event-count (long (or (:pair-event-count cp) 0))
                :address-epoch (long (:address-epoch cp))
                :address-change-count (long (:address-change-count cp))
                :consolidations (long (:consolidations cp))
                :persistence-total (long (:persistence-total cp))
                :persistence-changed (long (:persistence-changed cp))
                :address-changes (vec (:address-changes cp))}]
     (if (:skip-masks state) (rebuild-skip-masks state) state))))

;; --- ids that are one --------------------------------------------------------

(defn- rename-affinity
  "What was seen together with an id counts for the one that it is now."
  [aff canonical]
  (->> (for [[a row] aff [b w] row :when (= [a b] (canonical-pair a b))]
         [(canonical-pair (canonical a) (canonical b)) w])
       (reduce (fn [m [pair w]] (update m pair (fnil + 0.0) w)) {})
       (sort-by (comp pair-key key))
       (reduce (fn [aff [[a b] w]] (add-affinity aff a b w)) {})))

(defn rename-ids
  "The map once ids were folded into others: `canonical` gives the id that each
  one is now. Ids that are one now have one place, that of the id itself, or
  else of the first that was folded into it, unless its coordinates are known.
  The other places are free again."
  [state canonical]
  (if (every? #(= % (canonical %)) (:slot-ids state))
    state
    (let [cp (snapshot state)
          ids (:slot-ids cp)
          kept (reduce (fn [m id] (if (m (canonical id)) m (assoc m (canonical id) id)))
                       {} (concat (filter #(= % (canonical %)) ids) ids))
          now (set/map-invert kept)
          renamed (restore
                   (-> cp
                       (assoc :slot-ids (vec (keep now ids))
                              :features (update-vals kept (:features cp)))
                       (update :affinity rename-affinity canonical)
                       (update :recent-steps
                               (partial mapv #(vec (sort-by pr-str (distinct (map canonical %))))))
                       (update :address-changes
                               (partial into [] (comp (filter (comp now :id)) (map #(update % :id now)))))
                       ;; there may be room now where none was for a move
                       (update :occ-version inc)))
          [renamed dirty force] (tracked-anchor-changes! renamed)]
      (if (seq dirty)
        (commit-with-births! renamed [] dirty {:reason :hint :force force})
        renamed))))

;; --- metrics -----------------------------------------------------------------

(defn churn-per-1000
  "Post-birth feature address changes per 1000 stream events."
  [state]
  (let [c (long (:stream-event-count state))]
    (if (pos? c)
      (* 1000.0 (/ (double (:address-change-count state)) (double c)))
      0.0)))

(defn address-persistence
  "Fraction of feature-interval comparisons with unchanged address."
  [state]
  (let [total (long (:persistence-total state))]
    (if (pos? total)
      (- 1.0 (/ (double (:persistence-changed state)) (double total)))
      1.0)))

(defn mean-pairwise-cosine [state]
  (let [ids (tracked-ids state)
        n (count ids)]
    (if (< n 2)
      0.0
      (let [positions (mapv (fn [id] (get-pos state (long (get (:id->slot state) id))))
                            ids)
            [sum cnt]
            (loop [i 0 sum 0.0 cnt 0]
              (if (< i n)
                (let [ui (nth positions i)
                      [s c]
                      (loop [j (inc i) s sum c cnt]
                        (if (< j n)
                          (recur (inc j)
                                 (+ s (dot3 ui (nth positions j)))
                                 (inc c))
                          [s c]))]
                  (recur (inc i) s c))
                [sum cnt]))]
        (/ sum (double cnt))))))

(defn occupied-coarse-cells [state]
  (count (set (for [id (:slot-ids state)
                    :let [slot (long (get (:id->slot state) id))]
                    :let [addr (long (aget ^longs (:addrs state) slot))]]
                (long (spatial/cell-parent addr 1))))))
