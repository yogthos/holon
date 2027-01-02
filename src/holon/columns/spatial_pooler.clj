(ns holon.columns.spatial-pooler
  "Spatial pooler (proximal dendrites, feed-forward k-WTA inhibition,
  homeostasis and boosting), ported from comportex's spatial pooler
  (org.nfrac.comportex.topography/inhibition/homeostasis/layer SP pieces,
  AGPL-3.0) to Jolt primitive arrays over holon.columns.connections.
  Connections/overlaps run through the native posting-list kernel; learning
  and inhibition are plain array loops.

  State is a map of mutable primitive arrays (like connections): after
  a learning `step!` only the returned pooler state is valid, and an older one
  is refused, also by what only reads. An output SDR is the
  sorted long-array of active column ids under :active-columns in the info
  map. Params default to comportex's spatial-pooling defaults; `:input-size`
  (or :input-dimensions, product) is required because the standalone pooler
  has no embedding object.

  Compatibility limits (validated by `make-sp`): one proximal segment per
  column (`:proximal :max-segments` must be 1), no distal learning (the
  `:distal` map is accepted with `:max-segments` 1 and otherwise unused),
  `:proximal :learn-threshold` is inert (all active columns whose overlap
  meets `:stimulus-threshold` learn), and `:proximal :perm-stable-inc` is
  inert (there is no stable-bit source in the standalone pooler).

  Hybrid recipe: when wiring the pooler into `holon.model.hybrid` its
  `:column-dimensions [n]` must equal the hybrid `:column-count`, and choose
  `:activation-level` so `n * activation-level` is at least the TM
  activation threshold (6 in `hybrid/make-hybrid`), e.g. 128 columns with
  `:activation-level 0.1` (~13 active columns) or 64 columns with 0.2 (~13).
  The comportex default 0.02 gives only ~3 active columns at 128 columns,
  below the TM threshold; acceptable for standalone pooling tests but not
  for sequence learning through the hybrid TM."
  (:require [holon.columns.connections :as conn]
            [holon.rng :as rng]
            [holon.sdr :as sdr]
            [holon.store :as store]
            [jolt.native :refer [defnative]]))

(set! *unchecked-math* true)

(def ^:private long-array-class (Class/forName "[J"))
(def ^:private double-array-class (Class/forName "[D"))
(def ^:private byte-array-class (Class/forName "[B"))

;; Min-heap order for select-global-k!: root is the worst kept column so a
;; better candidate replaces it. Higher boosted overlap is better; equal
;; scores rank the lower column id better (ties lowest id first).
(defnative ^:private select-worse?
  [overlaps boosts a b]
  (let [va (* (double (aget overlaps a)) (aget boosts a))
        vb (* (double (aget overlaps b)) (aget boosts b))]
    (if (< va vb)
      true
      (if (= va vb)
        (> a b)
        false))))

;; Native top-k selection via a k-element min-heap in `chosen`
;; (O(ncols log k)): fills `chosen` with up to k column ids whose raw overlap
;; is >= stim, highest boosted overlap first, ties by lowest id. `used` is
;; scratch zero long-array of length ncols (nonzero entries are skipped);
;; returned chosen ids are marked 1 in `used`. Returns selected count.
(defnative select-global-k!
  [^longs overlaps ^doubles boosts ^longs chosen ^longs used ^long ncols ^long stim ^long k]
  (if (<= k 0)
    0
    (let [h (loop [i 0 h 0]
              (if (< i ncols)
                (let [ov (aget overlaps i)]
                  (if (if (= 0 (aget used i))
                        (>= ov stim)
                        false)
                    (if (< h k)
                      (let [pos (loop [pos h]
                                  (if (> pos 0)
                                    (let [parent (quot (- pos 1) 2)
                                          pid (aget chosen parent)]
                                      (if (select-worse? overlaps boosts i pid)
                                        (do (aset chosen pos pid)
                                            (recur parent))
                                        pos))
                                    pos))]
                        (aset chosen pos i)
                        (recur (+ i 1) (+ h 1)))
                      (let [root (aget chosen 0)]
                        (if (select-worse? overlaps boosts root i)
                          (let [pos (loop [pos 0]
                                      (let [left (+ (* 2 pos) 1)]
                                        (if (< left h)
                                          (let [right (+ left 1)
                                                child-pos (if (< right h)
                                                            (if (select-worse? overlaps boosts
                                                                                (aget chosen right)
                                                                                (aget chosen left))
                                                              right
                                                              left)
                                                            left)
                                                child (aget chosen child-pos)]
                                            (if (select-worse? overlaps boosts child i)
                                              (do (aset chosen pos child)
                                                  (recur child-pos))
                                              pos))
                                          pos)))]
                            (aset chosen pos i)
                            (recur (+ i 1) h))
                          (recur (+ i 1) h))))
                    (recur (+ i 1) h)))
                h))]
      ;; Heapsort the min-heap in place: the root (worst) moves to the end each
      ;; round, leaving chosen[0..h) best-first (descending score, lowest id on ties).
      (loop [end (- h 1)]
        (if (> end 0)
          (let [worst (aget chosen 0)
                last-id (aget chosen end)]
            (aset chosen end worst)
            (let [pos (loop [pos 0]
                        (let [left (+ (* 2 pos) 1)]
                          (if (< left end)
                            (let [right (+ left 1)
                                  child-pos (if (< right end)
                                              (if (select-worse? overlaps boosts
                                                                  (aget chosen right)
                                                                  (aget chosen left))
                                                right
                                                left)
                                              left)
                                  child (aget chosen child-pos)]
                              (if (select-worse? overlaps boosts child last-id)
                                (do (aset chosen pos child)
                                    (recur child-pos))
                                pos))
                            pos)))]
              (aset chosen pos last-id)
              (recur (- end 1))))
          (do
            (loop [j 0]
              (if (< j h)
                (do (aset used (aget chosen j) 1)
                    (recur (+ j 1)))
                nil))
            h))))))

(def defaults
  {:column-dimensions [1000]
   :input-size 1000
   :activation-level 0.02
   :ff-potential-radius 1.0
   :ff-init-frac 0.25
   :ff-perm-init [0.10 0.25]
   :proximal {:max-segments 1
              :max-synapse-count 300
              :new-synapse-count 12
              :stimulus-threshold 2
              :learn-threshold 7
              :perm-inc 0.04
              ;; wins after which a column learns half as fast, nil for never.
              ;; At a constant rate its code would follow the latest inputs
              ;; for good, and what others learned about it would go stale
              :settle-wins 20
              :perm-stable-inc 0.15
              :perm-dec 0.01
              :perm-punish 0.002
              :perm-connected 0.20
              :perm-init 0.25
              :learn? true
              :punish? false
              :grow? true}
   :max-boost 1.5
   :duty-cycle-period 1000
   :boost-active-duty-ratio 0.02
   :adjust-overlap-duty-ratio 0.02
   :float-overlap-duty-ratio 0.02
   :float-overlap-duty-ratio-hi 20.0
   :boost-active-every 100
   :adjust-overlap-every 300
   :float-overlap-every 100
   :inh-radius-every 1000
   :inh-radius-scale 1.0
   :inhibition-base-distance 1
   :spatial-pooling :standard
   :random-seed 42
   :depth 1
   :lateral-synapses? false
   :distal {:max-segments 1}})

;; --- topography (comportex topography.cljc, 1D/2D/3D) -----------------------

(defn make-topography
  "A regular grid from dimensions `[w]`, `[w h]` or `[w h d]`. 1D returns
  integer coordinates; 2D/3D return vectors."
  [dims]
  (let [d (mapv long dims)]
    (when-not (and (seq d) (every? pos? d))
      (throw (ex-info "topography dimensions must be positive" {:dimensions dims})))
    {:dims d}))

(defn dimensions [topo] (:dims topo))

(defn topo-size ^long [topo]
  (reduce * 1 (dimensions topo)))

(defn coordinates-of-index
  [topo idx]
  (let [d (dimensions topo)
        n (count d)
        idx (long idx)]
    (case n
      1 idx
      2 (let [w (nth d 0)] [(rem idx w) (quot idx w)])
      3 (let [w (nth d 0) h (nth d 1)]
          [(rem idx w) (quot (rem idx (* w h)) w) (quot idx (* w h))])
      (throw (ex-info "unsupported topography dimensions" {:dimensions d})))))

(defn index-of-coordinates
  [topo coord]
  (let [d (dimensions topo)]
    (case (count d)
      1 (long coord)
      2 (let [[x y] coord] (+ (long x) (* (long y) (nth d 0))))
      3 (let [[x y z] coord]
          (+ (long x) (* (long y) (nth d 0))
             (* (long z) (nth d 0) (nth d 1))))
      (throw (ex-info "unsupported topography dimensions" {:dimensions d})))))

(defn coord-distance ^double [topo a b]
  (let [d (dimensions topo)]
    (case (count d)
      1 (Math/abs (- (double b) (double a)))
      (let [m (count d)]
        (loop [i 0 mx 0.0]
          (if (< i m)
            (recur (inc i) (max mx (Math/abs (- (double (nth b i)) (double (nth a i))))))
            mx))))))

(defn neighbours
  "Coordinates within Chebyshev distance `outer-r` of `coord`, excluding
  those at distance <= `inner-r` (inner-r -1 includes coord)."
  ([topo coord radius] (neighbours topo coord radius 0))
  ([topo coord outer-r inner-r]
   (let [d (dimensions topo)
         outer (long outer-r)
         inner (long inner-r)]
     (case (count d)
       1 (let [c (long coord) w (nth d 0)
               lo (max 0 (- c outer))
               hi (min (dec w) (+ c outer))]
           (vec (for [x (range lo (inc hi))
                      :when (> (Math/abs (- x c)) inner)]
                  x)))
       2 (let [[cx cy] coord [w h] d
               xlo (max 0 (- cx outer)) xhi (min (dec w) (+ cx outer))
               ylo (max 0 (- cy outer)) yhi (min (dec h) (+ cy outer))]
           (vec (for [x (range xlo (inc xhi))
                      y (range ylo (inc yhi))
                      :when (> (max (Math/abs (- x cx)) (Math/abs (- y cy))) inner)]
                  [x y])))
       3 (let [[cx cy cz] coord [w h dz] d
               xlo (max 0 (- cx outer)) xhi (min (dec w) (+ cx outer))
               ylo (max 0 (- cy outer)) yhi (min (dec h) (+ cy outer))
               zlo (max 0 (- cz outer)) zhi (min (dec dz) (+ cz outer))]
           (vec (for [x (range xlo (inc xhi))
                      y (range ylo (inc yhi))
                      z (range zlo (inc zhi))
                      :when (> (max (Math/abs (- x cx)) (Math/abs (- y cy))
                                    (Math/abs (- z cz))) inner)]
                  [x y z])))
       (throw (ex-info "unsupported topography dimensions" {:dimensions d}))))))

(defn neighbours-indices
  ([topo idx radius] (neighbours-indices topo idx radius 0))
  ([topo idx outer-r inner-r]
   (mapv (partial index-of-coordinates topo)
         (neighbours topo (coordinates-of-index topo idx) outer-r inner-r))))

;; --- inhibition (comportex inhibition.cljc) ---------------------------------

(defn inhibits-exc
  ^double [^double x ^double dist ^double max-dist ^double base-dist]
  (let [z (- 1.0 (/ (max 0.0 (- dist base-dist))
                    (max 1.0 (- max-dist base-dist))))]
    (* x z)))

(defn inhibit-globally
  "Top `n-on` column ids from an excitation map, highest value first; ties by
  ascending column id."
  [exc n-on]
  (let [n (long n-on)]
    (if (<= n 0)
      []
      (->> exc
           (sort-by (fn [[c v]] [(- (double v)) (long c)]))
           (take n)
           (mapv first)))))

(defn inhibit-locally
  "Greedy local inhibition over excitation map `exc` (column -> boosted
  overlap) on `topo`; `inh-radius` outer radius and `inh-base-dist` base
  distance, returning up to `n-on` selected columns."
  [exc topo inh-radius inh-base-dist n-on]
  (let [n (topo-size topo)
        n-on (long n-on)
        radius (long inh-radius)
        base (double inh-base-dist)
        order (->> exc
                   (sort-by (fn [[c v]] [(- (double v)) (long c)]))
                   (mapv first))]
    (loop [xs order sel [] emask (vec (map #(get exc %) (range n)))]
      (if (and (seq xs) (< (count sel) n-on))
        (let [col (long (first xs))
              x (nth emask col)]
          (if x
            (let [x (double x)
                  emask
                  (reduce
                   (fn [em nb]
                     (let [nv (nth em (long nb))]
                       (if nv
                         (let [dist (coord-distance topo (coordinates-of-index topo col)
                                                    (coordinates-of-index topo nb))]
                           (if (<= (double nv)
                                   (inhibits-exc x dist (double radius) base))
                             (assoc em (long nb) nil)
                             em))
                         em)))
                   emask
                   (neighbours-indices topo col radius 0))]
              (recur (rest xs) (conj sel col) emask))
            (recur (rest xs) sel emask)))
        sel))))

;; --- homeostasis (comportex homeostasis.cljc) -------------------------------

(defn update-duty-cycles
  "Vector version of NuPIC duty-cycle update:
  y[t] = ((period-1)*y[t-1] + 1[active]) / period."
  [v is period]
  (let [period (double period)
        d (/ 1.0 period)
        decay (* d (dec period))
        out (mapv #(* (double %) decay) v)]
    (if (seq is)
      (reduce (fn [a i] (assoc a (long i) (+ (double (get a (long i))) d))) out is)
      out)))

(defn boost-factor
  ^double [^double y ^double neighbour-max ^double crit-ratio ^double max-boost]
  (cond
    ;; A zero duty-ratio target means boosting is disabled/neutral; avoid
    ;; dividing 0/0 or y/0 into NaN/Infinity when called directly.
    (<= crit-ratio 0.0) 1.0
    (<= neighbour-max 0.0) max-boost
    :else
    (let [crit-y (* neighbour-max crit-ratio)]
      (max 1.0 (- max-boost (* (- max-boost 1.0) (/ y crit-y)))))))

(defn boost-factors-global [ys params]
  (let [crit (double (or (:boost-active-duty-ratio params) 0.0))
        maxb (double (or (:max-boost params) (:max-boost defaults)))
        max-y (double (if (seq ys) (apply max (map double ys)) 0.0))]
    (mapv #(boost-factor (double %) max-y crit maxb) ys)))

(defn boost-factors-local [ys topo inh-radius params]
  (let [crit (double (or (:boost-active-duty-ratio params) 0.0))
        maxb (double (or (:max-boost params) (:max-boost defaults)))
        n (topo-size topo)]
    (mapv (fn [col]
            (let [nb (neighbours-indices topo col inh-radius 0)
                  max-y (double (if (seq nb)
                                  (apply max (map #(double (nth ys %)) nb))
                                  0.0))]
              (boost-factor (double (nth ys col)) max-y crit maxb)))
          (range n))))

;; --- connection helpers -----------------------------------------------------

(defn- all-infos ^longs [^long input-size]
  (let [a (long-array input-size)]
    (dotimes [i input-size] (aset a i i))
    a))

(defn column-receptive-field-size
  "Span of connected presynaptic input bits on column `col`'s proximal
  segment in input topography coordinates."
  [conn input-topo col pcon]
  (conn/check-conn! conn)
  (let [^longs sh (:seg-head conn)
        ^longs sp (:syn-pre conn)
        ^longs sn (:syn-next conn)
        ^doubles sper (:syn-perm conn)
        n (count (dimensions input-topo))
        coords (loop [e (aget sh (long col)) acc []]
                 (if (>= e 0)
                   (let [p (aget sper e)]
                     (recur (aget sn e)
                            (if (>= p (double pcon))
                              (conj acc (coordinates-of-index input-topo (aget sp e)))
                              acc)))
                   acc))]
    (if (empty? coords)
      0.0
      (if (= 1 n)
        (- (double (apply max coords)) (double (apply min coords)))
        (apply max
               (for [j (range n)]
                 (let [cs (map #(nth % j) coords)]
                   (- (double (apply max cs)) (double (apply min cs))))))))))

(defn inhibition-radius
  "Column inhibition radius from average receptive field span (comportex)."
  ^long [conn col-topo input-topo pcon]
  (let [ncols (topo-size col-topo)
        arfs (if (pos? ncols)
               (/ (reduce + (map #(column-receptive-field-size conn input-topo % pcon)
                                 (range ncols)))
                  (double ncols))
               0.0)
        max-dim (double (apply max (dimensions col-topo)))
        max-idim (double (apply max (dimensions input-topo)))
        cols-diameter (* max-dim (/ arfs (max 1.0 max-idim)))
        cols-radius (quot (long cols-diameter) 2)]
    (max 1 (long (Math/round (double cols-radius))))))

;; --- initial feed-forward synapses (comportex uniform-ff-synapses) ----------

(defn- ff-focus
  [col-topo input-topo ncols col ^long radius]
  (let [cd (dimensions col-topo)
        id (dimensions input-topo)
        one-d? (or (= 1 (count cd)) (= 1 (count id)))]
    (if one-d?
      (int (* (double (topo-size input-topo)) (/ (double col) (double ncols))))
      (let [[cw ch _] (concat cd [1 1 1])
            [iw ih idepth] (concat id [1 1 1])
            [cx cy _] (coordinates-of-index col-topo col)
            ix (if (<= iw (inc (* 2 radius)))
                 (quot iw 2)
                 (int (+ radius (* (/ (double cx) (double cw))
                                   (- iw (* 2 radius))))))
            iy (if (<= ih (inc (* 2 radius)))
                 (quot ih 2)
                 (int (+ radius (* (/ (double cy) (double ch))
                                   (- ih (* 2 radius))))))
            icoord (if (>= (count id) 3)
                     (let [iz (if (<= idepth (inc (* 2 radius)))
                                (quot idepth 2)
                                (+ radius (mod col (max 1 (- idepth (* 2 radius))))))]
                       [ix iy iz])
                     [ix iy])]
        (index-of-coordinates input-topo icoord)))))

(defn- sample-ff-synapses
  "Map input-bit -> initial permanence for column `col`, sampling distinct
  input bits without replacement (either globally or within the column's
  potential radius)."
  [col-topo input-topo params rng ncols col]
  (let [[p-lo p-hi] (:ff-perm-init params)
        span (- (double p-hi) (double p-lo))
        frac (double (:ff-init-frac params))
        ff-r (double (:ff-potential-radius params))
        max-syns (long (or (get-in params [:proximal :max-synapse-count]) 300))
        cap (fn [n] (let [n (max 0 (long n))]
                      (if (pos? max-syns) (min n max-syns) n)))
        input-size (topo-size input-topo)
        global? (>= ff-r 1.0)
        radius (long (* ff-r (double (apply max (dimensions input-topo)))))
        perm-of (fn [pre] [pre (+ p-lo (* span (rng/next-double! rng)))])]
    (if global?
      (let [n-syns (cap (Math/round (* frac (double input-size))))]
        (into {}
              (for [pre (rng/sample-indices rng input-size n-syns)]
                (perm-of pre))))
      (let [focus (ff-focus col-topo input-topo ncols col radius)
            all-ids (vec (neighbours-indices input-topo focus radius -1))
            n (min (count all-ids)
                   (cap (Math/round (* frac (double (count all-ids))))))]
        (if (zero? n)
          {}
          (into {}
                (for [idx (rng/sample-indices rng (count all-ids) n)]
                  (perm-of (nth all-ids idx)))))))))

(defn- column-synapse-budget
  "Growth replaces synapses a column has lost; it never widens the column
  beyond the share of the input it started with, or winners would connect to
  everything and stop telling inputs apart."
  ^long [params ^long n-inputs]
  (min (long (get-in params [:proximal :max-synapse-count]))
       (max (long (get-in params [:proximal :new-synapse-count]))
            (Math/round (* (double (:ff-init-frac params)) (double n-inputs))))))

(defn- growth-candidates
  "Active input bits within column `col`'s potential radius (all active bits
  when :ff-potential-radius >= 1). Growth never creates synapses outside the
  column's potential pool."
  [sp col ^longs input]
  (let [params (:params sp)
        ff-r (double (:ff-potential-radius params))]
    (if (>= ff-r 1.0)
      input
      (let [input-topo (:input-topography sp)
            col-topo (:column-topography sp)
            ncols (long (:n-columns sp))
            radius (long (* ff-r (double (apply max (dimensions input-topo)))))
            focus (ff-focus col-topo input-topo ncols col radius)
            pool (set (neighbours-indices input-topo focus radius -1))]
        (long-array (filter #(contains? pool (long %)) (vec input)))))))

(defn- merge-params [opts]
  (let [opts (or opts {})
        prox (merge (:proximal defaults) (:proximal opts))
        distal (merge (:distal defaults) (:distal opts))]
    (merge defaults opts {:proximal prox :distal distal})))

(defn- whole-number? [x]
  (and (number? x) (== (double x) (Math/rint (double x)))))

(defn- validate-params [params]
  (let [prox (:proximal params)
        distal (:distal params)]
    (when-not (map? prox)
      (throw (ex-info "spatial pooler :proximal must be a map" {:proximal prox})))
    (when-not (map? distal)
      (throw (ex-info "spatial pooler :distal must be a map" {:distal distal})))
    (when-not (and (whole-number? (:max-segments prox))
                   (= 1 (long (:max-segments prox))))
      (throw (ex-info "spatial pooler supports one proximal segment per column"
                      {:max-segments (:max-segments prox)})))
    (when-not (and (whole-number? (:max-segments distal))
                   (= 1 (long (:max-segments distal))))
      (throw (ex-info "spatial pooler has no distal learning; :distal :max-segments must be 1"
                      {:distal-max-segments (:max-segments distal)})))
    (when-not (and (whole-number? (:learn-threshold prox))
                   (>= (long (:learn-threshold prox)) 0))
      (throw (ex-info "spatial pooler :learn-threshold is inert and must be a non-negative integer"
                      {:learn-threshold (:learn-threshold prox)})))
    (when-not (and (number? (:perm-stable-inc prox))
                   (>= (double (:perm-stable-inc prox)) 0.0)
                   (< (Math/abs (double (:perm-stable-inc prox))) Double/POSITIVE_INFINITY))
      (throw (ex-info "spatial pooler :perm-stable-inc is inert and must be non-negative"
                      {:perm-stable-inc (:perm-stable-inc prox)})))
    true))

(defn make-sp
  "Create a spatial pooler. Options are comportex-style params merged over
  `defaults`; `:input-size` (default 1000) or `:input-dimensions` sets the
  feed-forward input width. Returns the mutable-array state map."
  ([] (make-sp {}))
  ([opts]
   (let [params (merge-params opts)
         _ (validate-params params)
         col-dims (vec (map long (:column-dimensions params)))
         ncols (long (reduce * 1 col-dims))
         input-dims (vec (map long (or (:input-dimensions params)
                                       [(:input-size params)])))
         input-size (long (reduce * 1 input-dims))
         _ (when-not (and (pos? ncols) (pos? input-size))
             (throw (ex-info "spatial pooler dimensions must be positive"
                             {:column-dimensions col-dims :input-dims input-dims})))
         _ (when-not (contains? #{:standard :local-inhibition} (:spatial-pooling params))
             (throw (ex-info "unknown spatial-pooling mode" {:mode (:spatial-pooling params)})))
         col-topo (make-topography col-dims)
         input-topo (make-topography input-dims)
         rng (rng/make-rng (long (:random-seed params)))
         pcon (double (get-in params [:proximal :perm-connected]))
         conn0 (conn/empty-connections ncols input-size)
         conn1 (first (conn/create-segments conn0 (range ncols)))
         conn (loop [col 0 c conn1]
                (if (< col ncols)
                  (let [syns (sample-ff-synapses col-topo input-topo params rng ncols col)
                        pres (vec (keys syns))
                        perms (mapv #(double (get syns %)) pres)]
                    (recur (inc col) (conn/add-synapses c col pres perms)))
                  c))
         boosts (double-array ncols)
         active-duty (double-array ncols)
         overlap-duty (double-array ncols)
         act-level (double (:activation-level params))
         _ (dotimes [i ncols]
             (aset boosts i 1.0)
             (aset active-duty i act-level)
             (aset overlap-duty i act-level))
         sp {:params params
             :column-dimensions col-dims
             :input-dimensions input-dims
             :n-columns ncols
             :n-inputs input-size
             :column-topography col-topo
             :input-topography input-topo
             :rng rng
             :proximal-sg conn
             :boosts boosts
             :active-duty-cycles active-duty
             :overlap-duty-cycles overlap-duty
             :input-duty-cycles (double-array input-size)
             :wins (double-array ncols)
             :timestep 0
             :inh-radius 1}]
     (assoc sp :inh-radius
            (inhibition-radius conn col-topo input-topo pcon)))))

(defn- sort-unique-prefix!
  "Sort the first `n` entries of long-array `a` in place with the native
  primitive sort, compact duplicates in place, and return the unique count."
  ^long [^longs a ^long n]
  (if (<= n 1)
    n
    (do
      (conn/sort-longs! a n)
      (loop [i 1 w 1]
        (if (< i n)
          (let [v (aget a i)]
            (if (= v (aget a (- w 1)))
              (recur (inc i) w)
              (do (aset a w v)
                  (recur (inc i) (inc w)))))
          w)))))

(defn active-columns
  "Activate `sp` on `active-bits` (SDR / collection of input bit ids);
  returns [active-columns-sorted-long-array info] without learning. A pooler
  that was learned on since is refused, as its arrays are of a later one."
  [sp active-bits]
  (let [params (:params sp)
        ncols (long (:n-columns sp))
        input (if (instance? long-array-class active-bits)
                active-bits
                (sdr/sdr active-bits))
        pcon (double (get-in params [:proximal :perm-connected]))
        stim (long (get-in params [:proximal :stimulus-threshold]))
        conn (conn/check-conn! (:proximal-sg sp))
        act (conn/activity conn input pcon)
        ^longs con (:connected act)
        ^doubles boosts (:boosts sp)
        n-on (max 1 (long (Math/round (* (double (:activation-level params))
                                         (double ncols)))))
        overlaps (long-array ncols)]
    (dotimes [i ncols]
      (let [v (aget con i)]
        (aset overlaps i (if (>= v stim) v 0))))
    (let [selected
          (if (= :local-inhibition (:spatial-pooling params))
            (let [exc (loop [i 0 m (transient {})]
                        (if (< i ncols)
                          (let [v (aget overlaps i)]
                            (if (pos? v)
                              (recur (inc i) (assoc! m i (* (double v) (aget boosts i))))
                              (recur (inc i) m)))
                          (persistent! m)))
                  radius (max 1 (long (Math/round (* (double (:inh-radius sp))
                                                     (double (:inh-radius-scale params))))))
                  sel (inhibit-locally exc (:column-topography sp) radius
                                       (long (:inhibition-base-distance params)) n-on)
                  arr (long-array sel)
                  n (alength arr)]
              (if (zero? n)
                arr
                (let [w (sort-unique-prefix! arr n)]
                  (if (= w n)
                    arr
                    (java.util.Arrays/copyOf arr (int w))))))
            (let [chosen (long-array n-on)
                  used (long-array ncols)
                  cnt (select-global-k! overlaps boosts chosen used ncols stim n-on)]
              (if (zero? cnt)
                (long-array 0)
                (let [w (sort-unique-prefix! chosen cnt)]
                  (if (and (= w cnt) (= cnt n-on))
                    chosen
                    (java.util.Arrays/copyOf chosen (int w)))))))]
      [selected
       {:active-columns (aclone ^longs selected)
        :overlaps overlaps
        :boosts (aclone boosts)}])))

(defn- active-duty-update! [^doubles v ^longs active period]
  (let [d (/ 1.0 (double period))
        decay (* d (double (dec period)))]
    (dotimes [i (alength v)] (aset v i (* decay (aget v i))))
    (dotimes [i (alength active)]
      (let [j (aget active i)]
        (aset v j (+ (aget v j) d))))))

(defn- overlap-duty-update! [^doubles v ^longs overlaps ^long stim period]
  (let [d (/ 1.0 (double period))
        decay (* d (double (dec period)))]
    (dotimes [i (alength v)] (aset v i (* decay (aget v i))))
    (dotimes [i (alength overlaps)]
      (when (>= (aget overlaps i) stim)
        (aset v i (+ (aget v i) d))))))

(defn- update-boosts! [sp]
  (let [params (:params sp)
        ratio (double (:boost-active-duty-ratio params))
        maxb (double (:max-boost params))
        ncols (long (:n-columns sp))
        ^doubles duty (:active-duty-cycles sp)
        ^doubles boosts (:boosts sp)]
    (when (pos? ratio)
      (if (>= (double (:ff-potential-radius params)) 1.0)
        (let [max-y (loop [i 0 m 0.0]
                      (if (< i ncols) (recur (inc i) (max m (aget duty i))) m))]
          (dotimes [i ncols]
            (aset boosts i (boost-factor (aget duty i) max-y ratio maxb))))
        (let [topo (:column-topography sp)
              radius (max 1 (long (:inh-radius sp)))]
          (dotimes [i ncols]
            (let [nb (neighbours-indices topo i radius 0)
                  max-y (loop [xs nb m 0.0]
                          (if (seq xs)
                            (recur (next xs) (max m (aget duty (long (first xs)))))
                            m))]
              (aset boosts i (boost-factor (aget duty i) max-y ratio maxb)))))))
    boosts))

(defn- reinforce-all! [conn seg-ids ^longs all-inputs ^double delta]
  (if (pos? (alength seg-ids))
    (conn/adjust-synapses conn seg-ids all-inputs delta 0.0)
    conn))

(defn- punish-all! [conn seg-ids ^longs empty-input ^double delta]
  (if (pos? (alength seg-ids))
    (conn/adjust-synapses conn seg-ids empty-input 0.0 (- (double delta)))
    conn))

(defn- adjust-overlap-sp! [sp]
  (let [params (:params sp)
        ratio (double (:adjust-overlap-duty-ratio params))]
    (if (pos? ratio)
      (let [ys (:overlap-duty-cycles sp)
            ncols (long (:n-columns sp))
            max-y (loop [i 0 m 0.0] (if (< i ncols) (recur (inc i) (max m (aget ^doubles ys i))) m))
            crit-y (* max-y ratio)
            segs (loop [i 0 acc (transient [])]
                   (if (< i ncols)
                     (recur (inc i) (if (<= (aget ^doubles ys i) crit-y) (conj! acc i) acc))
                     (persistent! acc)))
            seg-ids (long-array segs)
            pcon (double (get-in params [:proximal :perm-connected]))
            conn (reinforce-all! (:proximal-sg sp) seg-ids
                                 (all-infos (long (:n-inputs sp)))
                                 (* 0.1 pcon))]
        (assoc sp :proximal-sg conn))
      sp)))

(defn- float-overlap-sp! [sp]
  (let [params (:params sp)
        lo-z (double (:float-overlap-duty-ratio params))]
    (if (pos? lo-z)
      (let [ys (:active-duty-cycles sp)
            ncols (long (:n-columns sp))
            ref-y (double (:activation-level params))
            hi-z (double (:float-overlap-duty-ratio-hi params))
            [weak strong]
            (loop [i 0 wk (transient []) st (transient [])]
              (if (< i ncols)
                (let [z (/ (aget ^doubles ys i) ref-y)]
                  (recur (inc i)
                         (if (< z lo-z) (conj! wk i) wk)
                         (if (> z hi-z) (conj! st i) st)))
                [(persistent! wk) (persistent! st)]))
            pcon (double (get-in params [:proximal :perm-connected]))
            delta (* 0.1 pcon)
            conn (:proximal-sg sp)
            conn (reinforce-all! conn (long-array weak)
                                 (all-infos (long (:n-inputs sp))) delta)
            conn (punish-all! conn (long-array strong) (long-array 0) delta)]
        (assoc sp :proximal-sg conn))
      sp)))

(defn- input-duty-update!
  "Track how often each input bit is on: a plain average over the first
  period, then a moving one."
  [^doubles v ^longs input ^long timestep ^double period]
  (let [d (/ 1.0 (min period (double (inc timestep))))]
    (dotimes [i (alength v)] (aset v i (* (- 1.0 d) (aget v i))))
    (dotimes [i (alength input)]
      (let [j (aget input i)]
        ;; bits beyond the pooler's input reach no column
        (when (< j (alength v))
          (aset v j (+ (aget v j) d)))))))

(defn- input-deltas
  "Permanence change per input bit for a column that just won. A bit counts as
  evidence only as far as it was not to be expected anyway, so a bit that is
  always on teaches nothing. For rare bits this is plain :perm-inc and
  :perm-dec."
  ^doubles [^doubles duty ^longs input ^double pinc ^double pdec]
  (let [out (double-array (alength duty))]
    (dotimes [i (alength duty)]
      (let [p (aget duty i)]
        (aset out i (if (>= p 1.0) 0.0 (- (max pdec (* pinc p)))))))
    (dotimes [i (alength input)]
      (let [j (aget input i)]
        (when (< j (alength out))
          (aset out j (* pinc (- 1.0 (aget duty j)))))))
    out))

(defn- settling-rates!
  "How fast each column learns, by how often it has won. Counts this win."
  ^doubles [^doubles wins ^longs active ^double settle]
  (let [rates (double-array (alength wins))]
    (dotimes [i (alength active)]
      (let [col (aget active i) n (aget wins col)]
        (aset rates col (/ settle (+ settle n)))
        (aset wins col (+ n 1.0))))
    rates))

(defn step!
  "Process one input SDR (sorted long-array or collection of input bit ids).
  Returns [sp' info] with :active-columns (sorted SDR of column ids),
  :overlaps (raw connected overlaps per column) and :boosts snapshot. When
  `learn?` is true (default) proximal permanences, duty cycles, boosts,
  overlap floating and inhibition radius update; when false state is not
  mutated."
  ([sp active-bits] (step! sp active-bits true))
  ([sp active-bits learn?]
   (let [params (:params sp)
         prox (:proximal params)
         ncols (long (:n-columns sp))
         n-inputs (long (:n-inputs sp))
         input (if (instance? long-array-class active-bits)
                 active-bits
                 (sdr/sdr active-bits))
         [active-sdr info] (active-columns sp input)
         ^longs active active-sdr
         ^longs overlaps (:overlaps info)
         pcon (double (:perm-connected prox))
         stim (long (:stimulus-threshold prox))]
     (if-not learn?
       [sp info]
       (let [conn (conn/supersede (:proximal-sg sp))
             _ (input-duty-update! (:input-duty-cycles sp) input
                                   (long (:timestep sp))
                                   (double (:duty-cycle-period params)))
             ;; proximal learn on active columns (all active columns had
             ;; overlap >= stimulus-threshold and thus match a segment)
             pinc (double (:perm-inc prox))
             pdec (double (:perm-dec prox))
             rates (when-let [settle (:settle-wins prox)]
                     (settling-rates! (:wins sp) active (double settle)))
             conn (if (:learn? prox)
                    (let [stable (double (:perm-stable-inc prox))
                          conn (if (pos? (alength active))
                                 (conn/adjust-synapses-by-input
                                  conn active
                                  (input-deltas (:input-duty-cycles sp) input pinc pdec)
                                  rates)
                                 conn)
                          ;; optional stable-bit extra increment: active bits
                          ;; not distinguished in pure SP unless supplied later
                          _ stable
                          ;; growth: fill toward new-synapse-count in free space
                          conn (if (:grow? prox)
                                 (let [max-syns (long (column-synapse-budget params n-inputs))
                                       new-syns (long (:new-synapse-count prox))
                                       ;; a grown synapse starts with one win's worth
                                       ;; of permanence, like one that had decayed
                                       ;; to zero and won once. Starting near the
                                       ;; connected threshold would undo forgetting
                                       ;; and keep changing the codes of known inputs
                                       pinit (min (double (:perm-init prox)) pinc
                                                  (max 0.0 (- pcon pinc)))
                                       max-news (loop [i 0 acc []]
                                                  (if (< i (alength active))
                                                    (let [col (aget active i)
                                                          exc (aget overlaps col)
                                                          ssc (aget ^longs (:seg-syn-count conn) col)
                                                          g (max 0 (min (- new-syns (long exc))
                                                                        (- max-syns ssc)))]
                                                      (recur (inc i) (conj acc g)))
                                                    acc))]
                                   (loop [i 0 c conn]
                                     (if (< i (alength active))
                                       (let [col (aget active i)
                                             mx (long (nth max-news i))]
                                         (recur (inc i)
                                                (if (pos? mx)
                                                  (let [cands (growth-candidates sp col input)]
                                                    (if (pos? (alength cands))
                                                      (conn/grow-synapses-to-sample c (:rng sp)
                                                                                    (long-array [col])
                                                                                    cands mx pinit)
                                                      c))
                                                  c)))
                                       c)))
                                 conn)]
                      conn)
                    conn)
             ;; optional proximal punishment of inhibited matching columns
             conn (if (:punish? prox)
                    (let [bad (loop [i 0 acc (transient [])]
                                (if (< i ncols)
                                  (let [ov (aget overlaps i)]
                                    (if (and (>= ov stim)
                                             (not (sdr/contains-bit? active i)))
                                      (recur (inc i) (conj! acc i))
                                      (recur (inc i) acc)))
                                  (persistent! acc)))
                          bad-ids (long-array bad)]
                      (if (pos? (alength bad-ids))
                        (conn/adjust-active-synapses conn bad-ids input
                                                     (- (double (:perm-punish prox))))
                        conn))
                    conn)
             timestep (inc (long (:timestep sp)))
             period (double (:duty-cycle-period params))
             _ (active-duty-update! (:active-duty-cycles sp) active period)
             _ (overlap-duty-update! (:overlap-duty-cycles sp) overlaps stim period)
             sp (assoc sp :proximal-sg conn :timestep timestep)
             sp (if (and (pos? (double (:boost-active-duty-ratio params)))
                         (zero? (mod timestep (long (:boost-active-every params)))))
                  (do (update-boosts! sp) sp)
                  sp)
             sp (if (and (pos? (double (:adjust-overlap-duty-ratio params)))
                         (zero? (mod timestep (long (:adjust-overlap-every params)))))
                  (adjust-overlap-sp! sp)
                  sp)
             sp (if (and (pos? (double (:float-overlap-duty-ratio params)))
                         (zero? (mod timestep (long (:float-overlap-every params)))))
                  (float-overlap-sp! sp)
                  sp)
             sp (if (zero? (mod timestep (long (:inh-radius-every params))))
                  (assoc sp :inh-radius
                         (inhibition-radius (:proximal-sg sp)
                                            (:column-topography sp)
                                            (:input-topography sp)
                                            (double (:perm-connected (:proximal (:params sp))))))
                  sp)]
         [sp (assoc info :active-columns active)])))))

;; --- a pooler that learns nothing -----------------------------------------------------------

(defn- next-free
  "The next column in an `order` that is not `on` yet."
  [order ^long columns on]
  (let [column (rng/next-int! order columns)]
    (if (on column) (recur order columns on) column)))

(defn fixed-columns
  "The active columns, sorted, for a collection of `inputs`. The pooler learns
  nothing: `:active` of so many `:columns` are on as soon as there is one input,
  none without. An input set has the same columns whenever it comes, and two that
  share inputs share as much of their columns.

  So it keeps the likeness of what comes in, and that is all. It is not adaptive
  and not homeostatic: it does not learn what is alike, and an input that tells
  more than the others has no more columns than they. What is noise and what
  belongs together is left to who reads the codes.

  Each input has an order of its own of all columns, drawn from the `:seed`. They
  take turns, and each time one takes its next column that is still free, until
  there are enough. Who goes first is drawn too. If there are more inputs than
  `:active`, those that would go last have no column."
  [{:keys [columns active seed]} inputs]
  (when-not (<= 1 (long active) (long columns))
    (throw (ex-info "so many columns can not be active" {:active active :columns columns})))
  (let [columns (long columns) start (rng/next-long! (rng/make-rng seed))
        in-turn (->> (distinct inputs)
                     (map #(rng/make-rng (unchecked-add start (long %))))
                     (map (fn [order] [(rng/next-long! order) order]))
                     (sort-by first)
                     (mapv second))]
    (loop [on #{} turn 0]
      (if (or (empty? in-turn) (= (count on) (long active)))
        (vec (sort on))
        (let [order (nth in-turn (mod turn (count in-turn)))]
          (recur (conj on (next-free order columns on)) (inc turn)))))))

;; --- checkpoint -----------------------------------------------------------------------------

(def checkpoint-version 1)

(def conn-long-keys
  [:seg-cell :seg-head :seg-syn-count :seg-last-used
   :seg-free-head :cell-seg-head :seg-cell-prev :seg-cell-next
   :syn-pre :syn-next :syn-seg :syn-pre-next :pre-head :cell-seg-count
   :mask :stamp :syn-free-head])
(def conn-double-keys [:syn-perm])
(def conn-scalar-keys
  [:num-cells :input-size :seg-cap :seg-count :syn-cap :syn-count])

(defn- ckey [k] (keyword (str "conn-" (name k))))

(defn encode-sp
  "A pooler state as {:meta <EDN map> :data <bytes>} for checkpointing. One
  that was learned on since is refused: its arrays are what came of it."
  [sp]
  (let [conn (conn/check-conn! (:proximal-sg sp))
        arrays (merge {:boosts (:boosts sp)
                       :active-duty-cycles (:active-duty-cycles sp)
                       :overlap-duty-cycles (:overlap-duty-cycles sp)
                       :input-duty-cycles (:input-duty-cycles sp)
                       :wins (:wins sp)}
                      (into {} (for [k conn-long-keys] [(ckey k) (get conn k)]))
                      (into {} (for [k conn-double-keys] [(ckey k) (get conn k)])))
        meta {:version checkpoint-version
              :params (:params sp)
              :column-dimensions (:column-dimensions sp)
              :input-dimensions (:input-dimensions sp)
              :n-columns (:n-columns sp)
              :n-inputs (:n-inputs sp)
              :timestep (:timestep sp)
              :inh-radius (:inh-radius sp)
              :rng (vec (:rng sp))
              :conn-scalars (select-keys conn conn-scalar-keys)}]
    {:meta meta :data (store/encode-arrays-mixed arrays)}))

(defn- checkpoint-int ^long [m k]
  (let [v (get m k)]
    (when-not (and (whole-number? v) (<= Long/MIN_VALUE (double v) Long/MAX_VALUE))
      (throw (ex-info "spatial pooler checkpoint missing or invalid scalar"
                      {:key k :value v})))
    (long v)))

(defn decode-sp
  "Rebuild a pooler from `meta` and packed `data` produced by `encode-sp`."
  [meta ^bytes data]
  (when-not (map? meta)
    (throw (ex-info "spatial pooler checkpoint meta must be a map" {:meta meta})))
  (when-not (instance? byte-array-class data)
    (throw (ex-info "spatial pooler checkpoint data must be a byte array"
                    {:type (some-> data type)})))
  (when-not (= checkpoint-version (:version meta))
    (throw (ex-info "unsupported spatial pooler checkpoint version" {:version (:version meta)})))
  (let [long-keys (set (map ckey conn-long-keys))
        arrays (store/decode-arrays-typed data long-keys)
        params (:params meta)
        col-dims (vec (:column-dimensions meta))
        input-dims (vec (:input-dimensions meta))
        ncols (long (:n-columns meta))
        input-size (long (:n-inputs meta))
        scalars (:conn-scalars meta)
        _ (when-not (map? scalars)
            (throw (ex-info "spatial pooler checkpoint missing :conn-scalars" {:meta meta})))
        seg-cap (checkpoint-int scalars :seg-cap)
        seg-count (checkpoint-int scalars :seg-count)
        syn-cap (checkpoint-int scalars :syn-cap)
        syn-count (checkpoint-int scalars :syn-count)
        num-cells (checkpoint-int scalars :num-cells)
        scalar-input-size (checkpoint-int scalars :input-size)
        _ (when-not (and (pos? seg-cap) (<= 0 seg-count seg-cap))
            (throw (ex-info "spatial pooler checkpoint invalid segment counts"
                            {:seg-cap seg-cap :seg-count seg-count})))
        _ (when-not (and (pos? syn-cap) (<= 0 syn-count syn-cap))
            (throw (ex-info "spatial pooler checkpoint invalid synapse counts"
                            {:syn-cap syn-cap :syn-count syn-count})))
        _ (when-not (and (pos? num-cells) (= num-cells ncols))
            (throw (ex-info "spatial pooler checkpoint num-cells disagrees"
                            {:num-cells num-cells :n-columns ncols})))
        _ (when-not (and (pos? scalar-input-size) (= scalar-input-size input-size))
            (throw (ex-info "spatial pooler checkpoint input-size disagrees"
                            {:conn-input-size scalar-input-size :n-inputs input-size})))
        _ (when-not (and (map? params) (validate-params (merge-params params)))
            (throw (ex-info "spatial pooler checkpoint invalid params" {:params params})))
        _ (when-not (and (sequential? (:rng meta))
                         (seq (:rng meta))
                         (every? #(and (number? %) (whole-number? %)) (:rng meta)))
            (throw (ex-info "spatial pooler checkpoint invalid rng state" {:rng (:rng meta)})))
        _ (when-not (and (whole-number? (:timestep meta))
                         (>= (long (:timestep meta)) 0))
            (throw (ex-info "spatial pooler checkpoint invalid timestep" {:timestep (:timestep meta)})))
        _ (when-not (and (whole-number? (:inh-radius meta))
                         (>= (long (:inh-radius meta)) 0))
            (throw (ex-info "spatial pooler checkpoint invalid inh-radius" {:inh-radius (:inh-radius meta)})))
        conn (assoc (merge scalars
                           (into {} (for [k conn-long-keys]
                                      [k (get arrays (ckey k))]))
                           (into {} (for [k conn-double-keys]
                                      [k (get arrays (ckey k))])))
                    :gen-cell (long-array [1]))
        conn (cond-> conn
               (nil? (:seg-last-used conn))
               (assoc :seg-last-used (long-array (long seg-cap)))
               (nil? (:stamp conn))
               (assoc :stamp (long-array [0]))
               (nil? (:syn-free-head conn))
               (assoc :syn-free-head (long-array [-1]))
               (nil? (:mask conn))
               (assoc :mask (long-array (max 1 (long input-size)))))
        conn (if (some #(nil? (get conn %))
                       [:seg-free-head :cell-seg-head
                        :seg-cell-prev :seg-cell-next])
               (conn/rebuild-segment-links conn)
               conn)
        rng (let [v (:rng meta) a (long-array (count v))]
              (dotimes [i (count v)] (aset a i (long (nth v i))))
              a)]
    (when-not (and (seq col-dims) (every? pos? col-dims)
                   (= ncols (long (reduce * 1 col-dims))))
      (throw (ex-info "spatial pooler checkpoint dimensions disagree" {:meta meta})))
    (when-not (and (seq input-dims) (every? pos? input-dims)
                   (= input-size (long (reduce * 1 input-dims))))
      (throw (ex-info "spatial pooler checkpoint dimensions disagree" {:meta meta})))
    (let [expected-long {:seg-cell seg-cap
                         :seg-head seg-cap
                         :seg-syn-count seg-cap
                         :seg-last-used seg-cap
                         :seg-cell-prev seg-cap
                         :seg-cell-next seg-cap
                         :syn-pre syn-cap
                         :syn-next syn-cap
                         :syn-seg syn-cap
                         :syn-pre-next syn-cap
                         :pre-head (max 1 input-size)
                         :cell-seg-count num-cells
                         :cell-seg-head num-cells
                         :mask (max 1 input-size)
                         :stamp 1
                         :syn-free-head 1
                         :seg-free-head 1}]
      (let [legacy-optional #{:seg-last-used :stamp :syn-free-head :mask
                              :seg-free-head :cell-seg-head
                              :seg-cell-prev :seg-cell-next}]
        (doseq [[k len] expected-long]
          (let [a (get conn k)]
            (if (nil? a)
              (when-not (contains? legacy-optional k)
                (throw (ex-info "spatial pooler checkpoint missing long array"
                                {:key k})))
              (do
                (when-not (instance? long-array-class a)
                  (throw (ex-info "spatial pooler checkpoint missing long array"
                                  {:key k})))
                (when-not (= (long len) (alength ^longs a))
                  (throw (ex-info "spatial pooler checkpoint array length mismatch"
                                  {:key k :expected len
                                   :actual (alength ^longs a)}))))))))
      (doseq [k conn-double-keys]
        (let [a (get conn k)]
          (when-not (instance? double-array-class a)
            (throw (ex-info "spatial pooler checkpoint missing double array" {:key k})))
          (when-not (= (long syn-cap) (alength ^doubles a))
            (throw (ex-info "spatial pooler checkpoint array length mismatch"
                            {:key k :expected syn-cap :actual (alength ^doubles a)}))))))
    (when-let [a (get arrays :input-duty-cycles)]
      (when-not (and (instance? double-array-class a)
                     (= input-size (alength ^doubles a)))
        (throw (ex-info "spatial pooler checkpoint state array length mismatch"
                        {:key :input-duty-cycles :expected input-size}))))
    (when-let [a (:wins arrays)]
      (when-not (and (instance? double-array-class a) (= ncols (alength ^doubles a)))
        (throw (ex-info "spatial pooler checkpoint state array length mismatch"
                        {:key :wins :expected ncols}))))
    (doseq [k [:boosts :active-duty-cycles :overlap-duty-cycles]]
      (let [a (get arrays k)]
        (when-not (instance? double-array-class a)
          (throw (ex-info "spatial pooler checkpoint missing state array" {:key k})))
        (when-not (= (long ncols) (alength ^doubles a))
          (throw (ex-info "spatial pooler checkpoint state array length mismatch"
                          {:key k :expected ncols :actual (alength ^doubles a)})))))
    {:params params
     :column-dimensions col-dims
     :input-dimensions input-dims
     :n-columns ncols
     :n-inputs input-size
     :column-topography (make-topography col-dims)
     :input-topography (make-topography input-dims)
     :rng rng
     :proximal-sg conn
     :boosts (get arrays :boosts)
     :active-duty-cycles (get arrays :active-duty-cycles)
     :overlap-duty-cycles (get arrays :overlap-duty-cycles)
     ;; checkpoints from before input rates were tracked start them afresh
     :wins (or (:wins arrays) (double-array ncols))
     :input-duty-cycles (or (get arrays :input-duty-cycles)
                            (double-array input-size))
     :timestep (long (:timestep meta))
     :inh-radius (long (:inh-radius meta))}))

(defn save-sp!
  "Save pooler state as row `id` in `store` (a holon.store/ModelStore)."
  [store id sp]
  (let [{:keys [meta data]} (encode-sp sp)]
    (store/write! store {} [{:id id :level 0 :links (pr-str {:holon/sp meta}) :data data}] [])
    sp))

(defn load-sp
  "The pooler saved under `id`, or nil."
  [store id]
  (when-let [row (first (store/read-nodes store [id]))]
    (let [links (store/<-text (:links row))]
      (when-let [meta (:holon/sp links)]
        (decode-sp meta (:data row))))))
