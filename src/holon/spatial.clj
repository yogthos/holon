(ns holon.spatial
  "Opt-in S1 spatial-structure layer: dodeca/A5 address space, generic optional
  data channels, diffusion-embedding + Kohonen SOM learned layout, direct
  coordinate addressing path, fixed-width where-block, and versioned
  persistence. Engine defaults are untouched; off/nil leaves state and updates
  bit-identical. See docs/SPATIAL-DESIGN.md (pre-registration freeze)."
  (:require [clojure.set :as set]
            [dodeca.core :as a5]
            [dodeca.utils.unsigned :as u]
            [holon.agent.state :as state]
            [holon.rng :as rng]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(def layout-version :holon.spatial/layout/v1)
(def seed 20261219)
(def projection-dim 64)
(def diffusion-beta 0.5)
(def diffusion-terms 5)
(def som-epochs 30)
(def som-lr-start 0.5)
(def som-lr-end 0.05)
(def som-sigma-start 2.0)
(def som-sigma-end 0.5)
(def temporal-window 8)
(def source-weights
  {:temporal 1.0 :coordinates 1.0 :relations 1.0 :groups 0.5 :hierarchy 0.5})

(defn- finite-double? [x]
  (and (number? x)
       (let [d (double x)]
         (and (= d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

;; --- dodeca wrappers and address-space tables ---------------------------------

(defn lon-lat->cell
  [lon-lat resolution]
  (a5/lon-lat->cell lon-lat (long resolution)))

(defn cell->lon-lat [cell] (a5/cell->lon-lat cell))

(defn cell-resolution [cell] (a5/resolution cell))

(defn cell-parent
  ([cell] (a5/cell->parent cell))
  ([cell resolution] (a5/cell->parent cell (long resolution))))

(defn- sort-cells [cells]
  (vec (sort (fn [a b] (u/unsigned-compare a b)) cells)))

(defn all-cells
  "All dodeca cells at resolution L in canonical unsigned order."
  [L]
  (let [L (long L)]
    (if (<= L 0)
      (sort-cells (a5/res0-cells))
      (loop [cells (sort-cells (a5/res0-cells)) r 0]
        (if (>= r L)
          cells
          (recur (sort-cells (mapcat #(a5/cell->children %) cells)) (inc r)))))))

(defn cell-neighbors
  "Edge-sharing neighbor cells (excludes self) at the cell's resolution."
  [cell]
  (->> (a5/uncompact (a5/grid-disk cell 1))
       (remove #(= (long %) (long cell)))
       sort-cells))

(defn hop-distance
  "BFS hop distance between two dodeca cells on the edge-sharing graph."
  [a b]
  (let [a (long a) b (long b)]
    (if (= a b)
      0
      (loop [frontier [a] visited #{a} d 0]
        (let [d (inc d)
              nxt (vec (distinct (for [c frontier
                                       n (cell-neighbors c)
                                       :when (not (contains? visited n))]
                                   (long n))))]
          (if (some #(= (long %) b) nxt)
            d
            (if (seq nxt)
              (recur nxt (into visited nxt) d)
              nil)))))))

(def ^:private tables-cache (atom {}))

(defn- coarse-tables [P]
  (let [cells (long-array (all-cells P))
        index (into {} (for [i (range (alength cells))]
                         [(aget cells i) i]))
        nbrs (vec (for [i (range (alength cells))]
                    (let [c (aget cells i)
                          is (keep #(get index %) (cell-neighbors c))]
                      (int-array (sort is)))))]
    {:cells cells :index index :neighbors nbrs}))

(defn- resolution-tables [L]
  (let [cells (long-array (all-cells L))
        M (alength cells)
        index (into {} (for [i (range M)] [(aget cells i) i]))
        nbrs (vec (for [i (range M)]
                    (let [c (aget cells i)]
                      (int-array (sort (keep #(get index %) (cell-neighbors c)))))))]
    {:L (long L) :M M :cells cells :cell-index index :neighbors nbrs
     :coarse-p1 (or (get @tables-cache [::coarse 1])
                    (let [ct (coarse-tables 1)]
                      (swap! tables-cache assoc [::coarse 1] ct) ct))
     :coarse-p2 (or (get @tables-cache [::coarse 2])
                    (let [ct (coarse-tables 2)]
                      (swap! tables-cache assoc [::coarse 2] ct) ct))}))

(defn- get-resolution-tables [L]
  (or (get @tables-cache [::res (long L)])
      (let [t (resolution-tables L)]
        (swap! tables-cache assoc [::res (long L)] t)
        t)))

(defn- get-coarse-tables [P]
  (or (get @tables-cache [::coarse (long P)])
      (let [t (coarse-tables P)]
        (swap! tables-cache assoc [::coarse (long P)] t)
        t)))

(defn num-cells* ^long [L] (long (a5/num-cells (long L))))

(defn choose-resolution
  "Occupancy rule A2: smallest L in {3,4,5} with num-cells(L) >= 2n.
  If no resolution meets 2n at the cap, L=5 with occupancy-exception true up
  to n<=15360; n>15360 unsupported."
  [n]
  (let [n (long n)]
    (when-not (pos? n)
      (throw (ex-info "spatial layout requires at least one feature id" {:n n})))
    (when (> n 15360)
      (throw (ex-info "spatial S1 supports at most 15360 feature ids" {:n n})))
    (let [cands (for [L [3 4 5]
                      :let [M (num-cells* L)]
                      :when (>= M (* 2 n))]
                  {:n n :L L :M M :occupancy (/ (double n) (double M))
                   :occupancy-exception? false})]
      (if (seq cands)
        (first cands)
        {:n n :L 5 :M 15360 :occupancy (/ (double n) 15360.0)
         :occupancy-exception? true}))))

;; --- hint parsing/validation --------------------------------------------------

(def ^:private hint-keys #{:coordinates :relations :groups :hierarchy :displacement})
(def ^:private displacement-keys #{:from :to :kind :delta :weight})

(defn- valid-coordinate? [xyz]
  (and (sequential? xyz) (= 3 (count xyz)) (every? finite-double? xyz)))

(defn- parse-coordinate-entry [[id xyz]]
  (when (nil? id)
    (throw (ex-info "coordinate id must not be nil" {})))
  (when-not (valid-coordinate? xyz)
    (throw (ex-info "coordinate must be [x y z] finite numbers"
                    {:id id :value xyz})))
  [id (mapv double xyz)])

(defn- parse-coordinates [c]
  (when-not (map? c)
    (throw (ex-info ":coordinates must be a map id->[x y z]" {:coordinates c})))
  (into {} (map parse-coordinate-entry c)))

(defn- parse-relation [r]
  (when-not (map? r)
    (throw (ex-info "relation entry must be a map" {:relation r})))
  (when-not (and (some? (:a r)) (some? (:b r)))
    (throw (ex-info "relation requires :a and :b" {:relation r})))
  (let [w (double (or (:weight r) 1.0))
        kind (or (:kind r) :generic)]
    (when-not (and (finite-double? w) (>= w 0.0))
      (throw (ex-info "relation :weight must be finite >= 0" {:relation r})))
    (when-not (keyword? kind)
      (throw (ex-info "relation :kind must be a keyword" {:relation r})))
    {:a (:a r) :b (:b r) :weight w :kind kind}))

(defn- parse-relations [rs]
  (when-not (sequential? rs)
    (throw (ex-info ":relations must be a sequence" {:relations rs})))
  (mapv parse-relation rs))

(defn- parse-member-vector [members msg data]
  (when-not (sequential? members)
    (throw (ex-info msg data)))
  (when (some nil? members)
    (throw (ex-info (str msg " (nil member)") data)))
  (mapv identity members))

(defn- parse-groups [gs]
  (when-not (map? gs)
    (throw (ex-info ":groups must be a map group-id->[ids]" {:groups gs})))
  (reduce (fn [m [gid members]]
            (when (nil? gid)
              (throw (ex-info "group id must not be nil" {})))
            (assoc m gid
                   (parse-member-vector members "group members must be sequential"
                                        {:group gid :members members})))
          {} gs))

(defn- hierarchy-parents [hs]
  (when-not (map? hs)
    (throw (ex-info ":hierarchy must be a map parent->[children]" {:hierarchy hs})))
  (into {}
        (for [[p cs] hs]
          (do
            (when (nil? p) (throw (ex-info "hierarchy parent nil" {})))
            [p (parse-member-vector cs "hierarchy children must be sequential"
                                    {:parent p :children cs})]))))

(defn- hierarchy-child-parent [parents]
  (reduce (fn [m [p cs]]
            (reduce (fn [m c]
                      (when (contains? m c)
                        (throw (ex-info "duplicate child parent in hierarchy"
                                        {:child c :parents [(get m c) p]})))
                      (assoc m c p))
                    m cs))
          {} parents))

(defn- hierarchy-cycle [child-parent nodes]
  (reduce (fn [_ start]
            (loop [node start path #{}]
              (cond
                (contains? path node)
                (throw (ex-info "hierarchy cycle detected" {:node node}))
                (nil? (get child-parent node)) nil
                :else (recur (get child-parent node) (conj path node)))))
          nil nodes))

(defn- parse-hierarchy [hs]
  (let [parents (hierarchy-parents hs)
        child-parent (hierarchy-child-parent parents)
        nodes (set (concat (keys parents) (mapcat val parents)))]
    (hierarchy-cycle child-parent nodes)
    parents))

(defn- displacement-fields [d]
  (when-not (map? d)
    (throw (ex-info "displacement entry must be a map" {:displacement d})))
  (let [bad (set/difference (set (keys d)) displacement-keys)]
    (when (seq bad)
      (throw (ex-info "unknown displacement field(s)" {:fields (vec bad)})))))

(defn- displacement-delta [d]
  (let [delta (:delta d [0.0 0.0 0.0])]
    (when-not (and (sequential? delta) (= 3 (count delta))
                   (every? finite-double? delta))
      (throw (ex-info "displacement :delta must be [dx dy dz] finite numbers"
                      {:displacement d})))
    (mapv double delta)))

(defn- canonical-displacement [d]
  (displacement-fields d)
  (when-not (and (some? (:from d)) (some? (:to d)))
    (throw (ex-info "displacement requires :from and :to" {:displacement d})))
  (let [kind (or (:kind d) :generic)
        weight (double (or (:weight d) 1.0))]
    (when-not (keyword? kind)
      (throw (ex-info "displacement :kind must be a keyword" {:displacement d})))
    (when-not (and (finite-double? weight) (>= weight 0.0))
      (throw (ex-info "displacement :weight must be finite >= 0"
                      {:displacement d})))
    {:from (:from d) :to (:to d) :kind kind
     :delta (displacement-delta d) :weight weight}))

(defn- parse-displacement [x]
  (let [entries (cond
                  (map? x) [x]
                  (sequential? x) x
                  :else (throw (ex-info ":displacement must be a map or sequence"
                                        {:displacement x})))
        ds (mapv canonical-displacement entries)]
    (vec (sort-by (fn [d]
                    [(pr-str (:from d)) (pr-str (:to d)) (pr-str (:kind d))
                     (:delta d) (:weight d)])
                  ds))))

(def ^:private hint-parsers
  {:coordinates parse-coordinates
   :relations parse-relations
   :groups parse-groups
   :hierarchy parse-hierarchy
   :displacement parse-displacement})

(defn parse-hints
  "Validate and canonicalize optional exogenous hint channels. Nil -> {}.
  Malformed input throws ExceptionInfo (never silently coerced)."
  [hints]
  (when (some? hints)
    (when-not (map? hints)
      (throw (ex-info "spatial hints must be a map or nil" {:hints hints})))
    (let [bad (set/difference (set (keys hints)) hint-keys)]
      (when (seq bad)
        (throw (ex-info "unknown spatial hint channel(s)" {:keys (vec bad)})))))
  (let [h (or hints {})]
    (into {}
          (for [k [:coordinates :relations :groups :hierarchy :displacement]
                :when (contains? h k)]
            [k ((get hint-parsers k) (get h k))]))))

;; --- affinity construction ---------------------------------------------------

(defn- make-affinity [rows] {:n (count rows) :rows (vec rows)})

(defn affinity-row [A i] (get (:rows A) (long i)))

(defn affinity-value ^double [A i j]
  (double (get (get (:rows A) (long i)) (long j) 0.0)))

(defn- normalize-offdiag [rows]
  (let [n (count rows)
        mx (double (reduce max 0.0 (for [r rows v (vals r)] (double v))))]
    (vec (for [i (range n)
               :let [row (get rows i)]]
           (if (pos? mx)
             (into {i 1.0}
                   (for [[j v] row
                         :when (not= (long i) (long j))]
                     [(long j) (max 0.0 (min 1.0 (/ (double v) mx)))]))
             {i 1.0})))))

(defn exclude-affinity-pairs
  "Return a copy of affinity A with the given canonical unordered pair set
  zeroed (off-diagonal), renormalized by off-diagonal max, diagonal 1."
  [A pairs]
  (let [n (long (:n A))
        excluded? (fn [i j]
                    (let [a (long i) b (long j)]
                      (contains? pairs [(min a b) (max a b)])))
        rows0 (vec (for [i (range n)]
                     (into {}
                           (for [[j v] (get (:rows A) i)
                                 :when (and (not= i j)
                                            (not (excluded? i j)))]
                             [j v]))))]
    (make-affinity (normalize-offdiag rows0))))

(defn- add-sym-edge [rows i j w]
  (let [i (long i) j (long j) w (double w)]
    (if (= i j)
      rows
      (-> rows
          (update i #(update % j (fnil + 0.0) w))
          (update j #(update % i (fnil + 0.0) w))))))

(defn- median [xs]
  (let [sv (vec (sort (map double xs)))
        n (count sv)]
    (if (zero? n)
      0.0
      (if (odd? n)
        (double (nth sv (quot n 2)))
        (* 0.5 (+ (double (nth sv (dec (quot n 2))))
                  (double (nth sv (quot n 2)))))))))

(defn- coordinate-affinity [ids coords]
  (let [n (count ids)
        present (vec (for [i (range n) :when (contains? coords (nth ids i))] i))
        dist (fn [i j]
               (let [a (get coords (nth ids i))
                     b (get coords (nth ids j))]
                 (Math/sqrt (reduce + 0.0 (map (fn [x y] (* (- x y) (- x y))) a b)))))
        pos-dists (for [ii (range (count present))
                        jj (range (inc ii) (count present))
                        :let [d (dist (nth present ii) (nth present jj))]
                        :when (pos? d)]
                    d)
        sigma (if (seq pos-dists) (median pos-dists) 0.0)]
    (make-affinity
     (vec (for [i (range n)]
            (into {i 1.0}
                  (for [j (range n)
                        :when (and (not= i j)
                                   (contains? coords (nth ids i))
                                   (contains? coords (nth ids j)))
                        :let [d (dist i j)
                              v (if (pos? sigma)
                                  (Math/exp (- (/ (* d d) (* 2.0 sigma sigma))))
                                  0.0)]
                        :when (pos? v)]
                    [j v])))))))

(defn- relations-affinity [ids relations]
  (let [n (count ids)
        idx (into {} (for [i (range n)] [(nth ids i) i]))
        rows0 (reduce
               (fn [rows r]
                 (if-let [i (get idx (:a r))]
                   (if-let [j (get idx (:b r))]
                     (add-sym-edge rows i j (:weight r))
                     rows)
                   rows))
               (vec (repeat n {})) relations)]
    (make-affinity (normalize-offdiag rows0))))

(defn- groups-affinity [ids groups]
  (let [n (count ids)
        idx (into {} (for [i (range n)] [(nth ids i) i]))
        rows0 (reduce
               (fn [rows [_ members]]
                 (let [is (vec (distinct (keep idx members)))
                       s (count is)]
                   (if (> s 1)
                     (let [w (/ 1.0 (double (dec s)))]
                       (reduce (fn [rows [a b]] (add-sym-edge rows a b w))
                               rows
                               (for [x (range s) y (range (inc x) s)]
                                 [(nth is x) (nth is y)])))
                     rows)))
               (vec (repeat n {})) groups)]
    (make-affinity (normalize-offdiag rows0))))

(defn- hierarchy-affinity [ids hierarchy]
  (let [n (count ids)
        nodes (set (concat (keys hierarchy) (mapcat val hierarchy)))
        parent (reduce (fn [m [p cs]]
                         (reduce (fn [m c] (assoc m c p)) m cs))
                       {} hierarchy)
        depth (fn depth [node]
                (loop [node node d 0]
                  (if-let [p (get parent node)]
                    (recur p (inc d))
                    d)))
        max-depth (if (seq nodes) (reduce max 0 (map depth nodes)) 0)
        adj (reduce (fn [m [p cs]]
                      (reduce (fn [m c]
                                (-> m (update p (fnil conj []) c)
                                    (update c (fnil conj []) p)))
                              m cs))
                    {} hierarchy)
        ;; One BFS per source node; distances are reused for all targets.
        dists-from (fn [a]
                     (if-not (contains? nodes a)
                       {}
                       (loop [frontier [a] visited #{a} d 0 acc {a 0}]
                         (let [nxt (vec (distinct (for [x frontier
                                                        y (get adj x [])
                                                        :when (not (contains? visited y))]
                                                    y)))]
                           (if (seq nxt)
                             (recur nxt (into visited nxt) (inc d)
                                    (into acc (map (fn [y] [y (inc d)]) nxt)))
                             acc)))))
        dists-all (mapv (fn [i] (dists-from (nth ids i))) (range n))
        denom (* 2.0 (double (max 1 max-depth)))]
    (make-affinity
     (vec (for [i (range n)]
            (let [ds (nth dists-all i)]
              (into {i 1.0}
                    (for [j (range n)
                          :when (not= i j)
                          :let [d (get ds (nth ids j))
                                v (if d (max 0.0 (- 1.0 (/ (double d) denom))) 0.0)]
                          :when (> v 0.0)]
                      [j v]))))))))

(defn- displacement-edge-weight ^double [d]
  (let [[dx dy dz] (:delta d)
        norm (Math/sqrt (+ (* dx dx) (* dy dy) (* dz dz)))]
    (/ (double (:weight d 1.0)) (+ 1.0 norm))))

(defn displacement-affinity
  "Symmetric affinity from canonical displacement hints: each entry adds
  weight / (1 + ||delta||) between its :from and :to ids (summed for repeated
  pairs, self/unknown ids ignored), normalized by max off-diagonal, diagonal 1."
  [ids hints]
  (let [n (count ids)
        idx (into {} (for [i (range n)] [(nth ids i) i]))
        ds (:displacement (parse-hints hints))
        rows0 (reduce (fn [rows d]
                        (if-let [i (get idx (:from d))]
                          (if-let [j (get idx (:to d))]
                            (add-sym-edge rows i j (displacement-edge-weight d))
                            rows)
                          rows))
                      (vec (repeat n {})) ds)]
    (make-affinity (normalize-offdiag rows0))))

(defn temporal-affinity
  "Symmetric temporal co-activity within window 8 steps plus adjacent
  transition counts, normalized by max off-diagonal (diagonal 1)."
  [ids steps]
  (let [n (count ids)
        idx (into {} (for [i (range n)] [(nth ids i) i]))
        steps (mapv (fn [s]
                      (vec (distinct (keep idx s))))
                    steps)
        T (count steps)
        rows0 (reduce
               (fn [rows t]
                 (let [a (nth steps t)]
                   (reduce
                    (fn [rows dt]
                      (let [t2 (+ t dt)]
                        (if (and (< t2 T) (< dt temporal-window))
                          (let [b (nth steps t2)
                                wt (if (= dt 1) 2.0 1.0)]
                            (reduce
                             (fn [rows [i j]]
                               (if (= i j) rows (add-sym-edge rows i j wt)))
                             rows
                             (for [x a y b :when (not= x y)] [x y])))
                          rows)))
                    rows (range (min temporal-window (- T t))))))
               (vec (repeat n {})) (range T))]
    (make-affinity (normalize-offdiag rows0))))

(defn hint-affinities
  "Affinity maps for the hint channels present (keys in
  #{:coordinates :relations :groups :hierarchy :displacement})."
  [ids hints]
  (let [h (parse-hints hints)
        ids (vec ids)]
    (cond-> {}
      (contains? h :coordinates)
      (assoc :coordinates (coordinate-affinity ids (:coordinates h)))
      (contains? h :relations)
      (assoc :relations (relations-affinity ids (:relations h)))
      (contains? h :groups)
      (assoc :groups (groups-affinity ids (:groups h)))
      (contains? h :hierarchy)
      (assoc :hierarchy (hierarchy-affinity ids (:hierarchy h)))
      (contains? h :displacement)
      (assoc :displacement (displacement-affinity ids h)))))

(defn- source-mass [rows]
  (let [n (count rows)]
    (reduce + 0.0
            (for [i (range n)
                  [j v] (sort-by key (get rows i))
                  :when (> (long j) i)]
              (double v)))))

(defn combine-affinities
  "Weighted sum of source affinities normalized by max entry, diagonal 1;
  reports active sources and per-source share of combined weighted affinity
  mass (self/diagonal excluded consistently)."
  [ids sources weights]
  (let [n (count ids)
        order [:temporal :coordinates :relations :groups :hierarchy :displacement]
        wmap (merge {:displacement 0.0} source-weights (or weights {}))
        active (vec (filter #(and (contains? sources %)
                                  (not (zero? (double (get wmap % 0.0)))))
                            order))
        weights-used (into {} (for [s active] [s (double (get wmap s 0.0))]))
        rows0 (vec (repeat n {}))
        add-src (fn [rows s]
                  (let [A (get sources s)
                        w (double (get weights-used s 0.0))]
                    (if (zero? w)
                      rows
                      (reduce
                       (fn [rows i]
                         (reduce
                          (fn [rows [j av]]
                            (let [v (* w (double av))]
                              (if (zero? v)
                                rows
                                (update rows i (fn [r]
                                                 (assoc r (long j)
                                                        (+ (double (get r (long j) 0.0))
                                                           v)))))))
                          rows (get (:rows A) i)))
                       rows (range n)))))
        raw (reduce add-src rows0 active)
        mx (double (reduce max 0.0 (for [r raw v (vals r)] (double v))))
        rows (vec (for [i (range n)]
                    (into {i 1.0}
                          (for [[j v] (sort-by key (get raw i))
                                :when (not= (long j) i)
                                :let [v (double v)
                                      nv (if (pos? mx)
                                           (max 0.0 (min 1.0 (/ v mx)))
                                           0.0)]
                                :when (> nv 0.0)]
                            [(long j) nv]))))
        A (make-affinity rows)
        masses (into {} (for [s active]
                          [s (* (double (get weights-used s 0.0))
                                (source-mass (:rows (get sources s))))]))
        total (reduce + 0.0 (vals masses))
        shares (into {} (for [s active]
                          [s (if (pos? total)
                               (/ (double (get masses s 0.0)) total)
                               0.0)]))]
    {:A A :weights weights-used :active-sources active :source-shares shares}))

;; --- seeded projection and diffusion embedding (A1) ---------------------------

(defn- draw-projection! ^doubles [^longs r n d]
  (let [out (double-array (* (long n) (long d)))
        twopi (* 2.0 3.141592653589793)]
    (dotimes [i n]
      (dotimes [j d]
        (let [u1 (max 1.0e-12 (double (rng/next-double! r)))
              u2 (double (rng/next-double! r))
              z (* (Math/sqrt (* -2.0 (Math/log u1)))
                   (Math/cos (* twopi u2)))]
          (aset out (+ (* (long i) (long d)) (long j)) z))))
    out))

(defn seeded-projection
  "Deterministic n x d (flat row-major double-array) Gaussian projection
  from holon.rng seed with Box-Muller (two draws per entry)."
  [n d seed]
  (draw-projection! (rng/make-rng seed) (long n) (long d)))

(defn- affinity->csr [A]
  (let [rows (:rows A)
        n (count rows)
        row-ptr (long-array (inc n))
        cols-list (java.util.ArrayList.)
        vals-list (java.util.ArrayList.)]
    (dotimes [i n]
      (let [row (get rows i)
            sum (double (reduce + 0.0 (vals row)))
            denom (max 1.0e-12 sum)]
        (doseq [[j w] (sort-by (comp long key) row)]
          (.add cols-list (long j))
          (.add vals-list (/ (double w) denom))))
      (aset row-ptr (inc i) (long (.size cols-list))))
    {:n n :row-ptr row-ptr
     :cols (long-array (.toArray cols-list))
     :vals (double-array (.toArray vals-list))}))

(defn- csr-multiply-interpreted
  ^doubles [^longs row-ptr ^longs cols ^doubles vals ^doubles v ^long n ^long d]
  (let [out (double-array (* (long n) (long d)))]
    (dotimes [i n]
      (let [bo (* (long i) (long d))
            start (aget row-ptr i)
            end (aget row-ptr (inc i))]
        (dotimes [k d]
          (let [acc (loop [e start acc 0.0]
                      (if (< e end)
                        (let [j (aget cols e)
                              w (aget vals e)
                              vb (aget v (+ (* j d) k))]
                          (recur (inc e) (+ acc (* w vb))))
                        acc))]
            (aset out (+ bo k) acc)))))
    out))

(defn- csr-multiply-native
  ^doubles [^longs row-ptr ^longs cols ^doubles vals ^doubles v ^long n ^long d]
  (let [out (double-array (* (long n) (long d)))]
    (native [^longs row-ptr ^longs cols ^doubles vals ^doubles v ^doubles out
             ^long n ^long d]
      (dotimes [i n]
        (let [bo (* i d)
              start (aget row-ptr i)
              end (aget row-ptr (inc i))]
          (dotimes [k d]
            (let [acc (loop [e start acc 0.0]
                        (if (< e end)
                          (let [j (aget cols e)
                                w (aget vals e)
                                vb (aget v (+ (* j d) k))]
                            (recur (inc e) (+ acc (* w vb))))
                          acc))]
              (aset out (+ bo k) acc)))))
      nil)
    out))

(defn diffusion-embedding-interpreted
  ^doubles [A ^doubles R opts]
  (let [n (long (:n A))
        d (quot (alength R) (max 1 n))
        beta (double (or (:beta opts) diffusion-beta))
        terms (long (or (:terms opts) diffusion-terms))
        csr (affinity->csr A)
        ^longs rp (:row-ptr csr)
        ^longs cols (:cols csr)
        ^doubles vals (:vals csr)
        F (double-array R)]
    (loop [prev R t 1 coeff beta]
      (if (< t terms)
        (let [nxt (csr-multiply-interpreted rp cols vals prev n d)]
          (dotimes [i (alength ^doubles F)]
            (aset F i (+ (aget F i) (* coeff (aget nxt i)))))
          (recur nxt (inc t) (* coeff beta)))
        F))))

(defn diffusion-embedding-native
  ^doubles [A ^doubles R opts]
  (let [n (long (:n A))
        d (quot (alength R) (max 1 n))
        beta (double (or (:beta opts) diffusion-beta))
        terms (long (or (:terms opts) diffusion-terms))
        csr (affinity->csr A)
        ^longs rp (:row-ptr csr)
        ^longs cols (:cols csr)
        ^doubles vals (:vals csr)
        F (double-array R)]
    (loop [prev R t 1 coeff beta]
      (if (< t terms)
        (let [nxt (csr-multiply-native rp cols vals prev n d)]
          (dotimes [i (alength ^doubles F)]
            (aset F i (+ (aget F i) (* coeff (aget nxt i)))))
          (recur nxt (inc t) (* coeff beta)))
        F))))

(defn diffusion-embedding
  (^doubles [A ^doubles R] (diffusion-embedding A R {}))
  (^doubles [A ^doubles R opts]
   (if (false? (:native opts))
     (diffusion-embedding-interpreted A R opts)
     (diffusion-embedding-native A R opts))))

;; --- SOM kernels (native + interpreted references) ----------------------------

(defn bmu-scan-interpreted ^long
  [^doubles proto ^doubles f ^long off ^long m ^long d]
  (loop [j 0 best 0 best-dist Double/POSITIVE_INFINITY]
    (if (< j m)
      (let [bo (* j d)
            dist (loop [k 0 acc 0.0]
                   (if (< k d)
                     (let [diff (- (aget f (+ off k)) (aget proto (+ bo k)))]
                       (recur (inc k) (+ acc (* diff diff))))
                     acc))]
        (if (< dist best-dist)
          (recur (inc j) j dist)
          (recur (inc j) best best-dist)))
      best)))

(defn bmu-scan-native ^long
  [^doubles proto ^doubles f ^long off ^long m ^long d]
  (native [^doubles proto ^doubles f ^long off ^long m ^long d]
    (let [best (loop [j 1 best 0
                      best-dist (loop [k 0 acc 0.0]
                                  (if (< k d)
                                    (let [diff (- (aget f (+ off k))
                                                 (aget proto k))]
                                      (recur (inc k) (+ acc (* diff diff))))
                                    acc))]
                 (if (< j m)
                   (let [bo (* j d)
                         dist (loop [k 0 acc 0.0]
                                (if (< k d)
                                  (let [diff (- (aget f (+ off k))
                                               (aget proto (+ bo k)))]
                                    (recur (inc k) (+ acc (* diff diff))))
                                  acc))]
                     (if (< dist best-dist)
                       (recur (inc j) j dist)
                       (recur (inc j) best best-dist)))
                   best))]
      best)))

(defn bmu-scan ^long [proto f off m d]
  (bmu-scan-native proto f off m d))

(defn som-update-interpreted
  [^doubles proto ^doubles f ^long off ^long m ^long d ^longs dists
   ^double lr ^double sigma]
  (let [denom (* 2.0 sigma sigma)]
    (dotimes [j m]
      (let [di (aget dists j)]
        (when (and (>= di 0) (<= di 6))
          (let [dist (double di)
                h (Math/exp (- (/ (* dist dist) denom)))
                step (* lr h)
                bo (* j d)]
            (when (not= step 0.0)
              (dotimes [k d]
                (let [idx (+ bo k)]
                  (aset proto idx (+ (aget proto idx)
                                     (* step (- (aget f (+ off k))
                                               (aget proto idx)))))))))))))
  proto)

(defn som-update-native
  [^doubles proto ^doubles f ^long off ^long m ^long d ^longs dists
   ^double lr ^double sigma]
  (native [^doubles proto ^doubles f ^long off ^long m ^long d ^longs dists
           ^double lr ^double sigma]
    (let [denom (* 2.0 sigma sigma)]
      (dotimes [j m]
        (let [di (aget dists j)]
          (when (and (>= di 0) (<= di 6))
            (let [dist (double di)
                  h (Math/exp (- (/ (* dist dist) denom)))
                  step (* lr h)
                  bo (* j d)]
              (when (not= step 0.0)
                (dotimes [k d]
                  (let [idx (+ bo k)]
                    (aset proto idx (+ (aget proto idx)
                                       (* step (- (aget f (+ off k))
                                                 (aget proto idx))))))))))))
      nil))
  proto)

(defn som-update [proto f off m d dists lr sigma]
  (som-update-native proto f off m d dists lr sigma))

;; --- layout construction ------------------------------------------------------

(def ^:private max-neighborhood-radius 6)

(defn- bfs-index-dists*
  [neighbors ^long start ^long m max-radius]
  (let [dists (long-array m -1)
        queue (long-array m)]
    (aset dists start 0)
    (aset queue 0 start)
    (loop [head 0 tail 1]
      (if (< head tail)
        (let [cur (aget queue head)
              d (aget dists cur)]
          (if (and max-radius (>= d (long max-radius)))
            (recur (inc head) tail)
            (let [nbrs (get neighbors cur)
                  tail2 (loop [i 0 t tail]
                          (if (< i (alength ^ints nbrs))
                            (let [nb (long (aget ^ints nbrs i))]
                              (if (neg? (aget dists nb))
                                (do (aset dists nb (inc d))
                                    (aset queue t nb)
                                    (recur (inc i) (inc t)))
                                (recur (inc i) t)))
                            t))]
              (recur (inc head) tail2))))
        dists))))

(defn- bfs-fill!*
  "Fill dists/queue scratch for BFS from start, returning queue tail count.
  Caller must reset visited dists entries back to -1 after use."
  [neighbors ^long start ^long m max-radius ^longs dists ^longs queue]
  (aset dists start 0)
  (aset queue 0 start)
  (loop [head 0 tail 1]
    (if (< head tail)
      (let [cur (aget queue head)
            d (aget dists cur)]
        (if (and max-radius (>= d (long max-radius)))
          (recur (inc head) tail)
          (let [nbrs (get neighbors cur)
                tail2 (loop [i 0 t tail]
                        (if (< i (alength ^ints nbrs))
                          (let [nb (long (aget ^ints nbrs i))]
                            (if (neg? (aget dists nb))
                              (do (aset dists nb (inc d))
                                  (aset queue t nb)
                                  (recur (inc i) (inc t)))
                              (recur (inc i) t)))
                          t))]
            (recur (inc head) tail2))))
      tail)))

(defn- som-update-queue-interpreted!
  [^doubles proto ^doubles f ^long off ^long m ^long d ^longs dists ^longs queue ^long tail
   ^double lr ^double sigma]
  (let [denom (* 2.0 sigma sigma)]
    (dotimes [qi tail]
      (let [j (aget queue qi)
            di (aget dists j)]
        (when (and (>= di 0) (<= di 6))
          (let [dist (double di)
                h (Math/exp (- (/ (* dist dist) denom)))
                step (* lr h)
                bo (* j d)]
            (when (not= step 0.0)
              (dotimes [k d]
                (let [idx (+ bo k)]
                  (aset proto idx (+ (aget proto idx)
                                     (* step (- (aget f (+ off k))
                                               (aget proto idx)))))))))))))
  proto)

(defn- som-update-queue-native!
  [^doubles proto ^doubles f ^long off ^long m ^long d ^longs dists ^longs queue ^long tail
   ^double lr ^double sigma]
  (native [^doubles proto ^doubles f ^long off ^long m ^long d ^longs dists
           ^longs queue ^long tail ^double lr ^double sigma]
    (let [denom (* 2.0 sigma sigma)]
      (dotimes [qi tail]
        (let [j (aget queue qi)
              di (aget dists j)]
          (when (and (>= di 0) (<= di 6))
            (let [dist (double di)
                  h (Math/exp (- (/ (* dist dist) denom)))
                  step (* lr h)
                  bo (* j d)]
              (when (not= step 0.0)
                (dotimes [k d]
                  (let [idx (+ bo k)]
                    (aset proto idx (+ (aget proto idx)
                                       (* step (- (aget f (+ off k))
                                                 (aget proto idx))))))))))))
      nil))
  proto)

(defn- bfs-index-dists-full [neighbors ^long start ^long m]
  (bfs-index-dists* neighbors start m nil))

(defn- bmu-index [proto f off m d use-native?]
  (if use-native?
    (bmu-scan-native proto f off m d)
    (bmu-scan-interpreted proto f off m d)))

(defn- matvec ^doubles [^doubles m ^long d ^doubles v]
  (let [out (double-array d)]
    (dotimes [i d]
      (let [s (loop [j 0 acc 0.0]
                (if (< j d)
                  (recur (inc j) (+ acc (* (aget m (+ (* i d) j)) (aget v j))))
                  acc))]
        (aset out i s)))
    out))

(defn- norm-row-matvec ^doubles [rows n ^doubles v]
  (let [out (double-array n)]
    (dotimes [i n]
      (let [row (get rows i)
            ss (double (reduce + 0.0 (vals row)))
            denom (max 1.0e-12 ss)]
        (aset out i (loop [es (seq row) acc 0.0]
                      (if es
                        (let [e (first es)]
                          (recur (next es)
                                 (+ acc (* (/ (double (val e)) denom)
                                           (aget v (long (key e)))))))
                        acc)))))
    out))

(defn- orth-against! [^doubles w orth-vecs ^long n]
  (doseq [^doubles u orth-vecs]
    (let [p (loop [i 0 s 0.0]
              (if (< i n)
                (recur (inc i) (+ s (* (aget w i) (aget u i))))
                s))]
      (dotimes [i n]
        (aset w i (- (aget w i) (* p (aget u i)))))))
  w)

(defn- spectral-vector
  "Power iteration from `start` for the leading direction that is orthogonal to
  all in `orth`. It is zero if those leave none."
  ^doubles [rows n start orth iters]
  (loop [v (if (< (count orth) (long n)) start (double-array n)) iter 0]
    (if (< iter (long iters))
      (let [w (norm-row-matvec rows n v)
            _ (orth-against! w orth n)
            norm (Math/sqrt (loop [i 0 s 0.0]
                              (if (< i n)
                                (recur (inc i) (+ s (* (aget w i) (aget w i))))
                                s)))]
        (if (pos? norm)
          (do (dotimes [i n] (aset w i (/ (aget w i) norm)))
              (recur w (inc iter)))
          v))
      v)))

(defn- spectral-initial-prototypes
  "Deterministic spectral (diffusion-map top-2 non-trivial eigenvectors of
  the combined affinity) + ridge-linear smooth initialization of dodeca SOM
  prototypes. Breaks sparse-lattice random/duplicate traps; the Kohonen SOM
  schedule itself is unchanged."
  ^doubles [A ^doubles F ^long n ^long d ^long M ^longs cells rng-obj]
  (let [rows (:rows A)
        mean (double-array d)
        C (double-array (* n d))]
    (dotimes [i n]
      (dotimes [k d]
        (aset mean k (+ (aget mean k) (aget F (+ (* i d) k))))))
    (dotimes [k d] (aset mean k (/ (aget mean k) (double n))))
    (dotimes [i n]
      (dotimes [k d]
        (aset C (+ (* i d) k)
              (- (aget F (+ (* i d) k)) (aget mean k)))))
    (let [ones (double-array n)]
      (dotimes [i n] (aset ones i (/ 1.0 (Math/sqrt (double n)))))
      (let [starts (vec (for [_ (range 2)]
                          (let [v (double-array n)]
                            (dotimes [i n]
                              (aset v i (- (* 2.0 (double (rng/next-double! rng-obj))) 1.0)))
                            v)))
            v1 (spectral-vector rows n (nth starts 0) [ones] 60)
            v2 (spectral-vector rows n (nth starts 1) [ones v1] 60)
            p0 v1
            p1 v2
            scale (loop [i 0 mx 1.0e-9]
                    (if (< i n)
                      (let [r (Math/sqrt (+ (* (aget p0 i) (aget p0 i))
                                            (* (aget p1 i) (aget p1 i))))]
                        (recur (inc i) (max mx r)))
                      mx))
            xtx00 (loop [i 0 ss 1.0e-6]
                    (if (< i n)
                      (let [a (/ (aget p0 i) scale)]
                        (recur (inc i) (+ ss (* a a))))
                      ss))
            xtx01 (loop [i 0 ss 0.0]
                    (if (< i n)
                      (recur (inc i)
                             (+ ss (* (/ (aget p0 i) scale)
                                       (/ (aget p1 i) scale))))
                      ss))
            xtx11 (loop [i 0 ss 1.0e-6]
                    (if (< i n)
                      (let [b (/ (aget p1 i) scale)]
                        (recur (inc i) (+ ss (* b b))))
                      ss))
            det (- (* xtx00 xtx11) (* xtx01 xtx01))
            inv00 (/ xtx11 det)
            inv01 (/ (- xtx01) det)
            inv11 (/ xtx00 det)
            xtf0 (double-array d)
            xtf1 (double-array d)]
        (dotimes [i n]
          (let [a0 (/ (aget p0 i) scale)
                a1 (/ (aget p1 i) scale)]
            (dotimes [k d]
              (let [v (aget C (+ (* i d) k))]
                (aset xtf0 k (+ (aget xtf0 k) (* a0 v)))
                (aset xtf1 k (+ (aget xtf1 k) (* a1 v)))))))
        (let [b0 (double-array d)
              b1 (double-array d)
              proto (double-array (* M d))]
          (dotimes [k d]
            (aset b0 k (+ (* inv00 (aget xtf0 k)) (* inv01 (aget xtf1 k))))
            (aset b1 k (+ (* inv01 (aget xtf0 k)) (* inv11 (aget xtf1 k)))))
          (dotimes [j M]
            (let [cell (aget cells j)
                  [lon lat] (a5/cell->lon-lat cell)
                  lonr (Math/toRadians (double lon))
                  latr (Math/toRadians (double lat))
                  rr (Math/sqrt (* 0.5 (- 1.0 (Math/sin latr))))
                  u (* rr (Math/sin lonr))
                  v (* rr (Math/cos lonr))
                  bo (* j d)]
              (dotimes [k d]
                (aset proto (+ bo k)
                      (+ (aget mean k)
                         (* u (aget b0 k))
                         (* v (aget b1 k)))))))
          proto)))))

;; --- primary spectral eigenmap learner --------------------------------------

(def ^:private spectral-iters 100)

(defn- symmetric-normalized-csr [A]
  (let [rows (:rows A)
        n (count rows)
        sqrtd (double-array n)]
    (dotimes [i n]
      (let [s (double (reduce + 0.0 (vals (get rows i))))]
        (aset sqrtd i (Math/sqrt (max 1.0e-12 s)))))
    (let [row-ptr (long-array (inc n))
          cols-list (java.util.ArrayList.)
          vals-list (java.util.ArrayList.)]
      (dotimes [i n]
        (doseq [[j w] (sort-by (comp long key) (get rows i))]
          (let [j (long j)
                s (/ (double w) (* (aget sqrtd i) (aget sqrtd j)))]
            (when (not= s 0.0)
              (.add cols-list j)
              (.add vals-list s))))
        (aset row-ptr (inc i) (long (.size cols-list))))
      {:n n
       :sqrtd sqrtd
       :row-ptr row-ptr
       :cols (long-array (.toArray cols-list))
       :vals (double-array (.toArray vals-list))})))

(defn- csr-matvec ^doubles [^longs rp ^longs cols ^doubles vals
                            ^doubles v ^long n]
  (let [out (double-array n)]
    (dotimes [i n]
      (let [start (aget rp i)
            end (aget rp (inc i))]
        (loop [e start acc 0.0]
          (if (< e end)
            (recur (inc e)
                   (+ acc (* (aget vals e)
                             (aget v (aget cols e)))))
            (aset out i acc)))))
    out))

(defn- vec-dot ^double [^doubles a ^doubles b ^long n]
  (loop [i 0 s 0.0]
    (if (< i n)
      (recur (inc i) (+ s (* (aget a i) (aget b i))))
      s)))

(defn- normalize-vec! [^doubles v ^long n]
  (let [norm (Math/sqrt (vec-dot v v n))]
    (if (> norm 1.0e-12)
      (do (dotimes [i n] (aset v i (/ (aget v i) norm)))
          true)
      false)))

(defn- spectral-right-eigenvectors
  "Top three non-trivial right eigenvectors of Ahat = D^-1 A, or all if there
  are less than four nodes, via symmetric normalized adjacency
  S = D^-1/2 A D^-1/2, shifted power iteration on (I+S)/2 with deterministic
  seeded starts and deflation."
  [A]
  (let [n (long (:n A))
        {:keys [sqrtd row-ptr cols vals]} (symmetric-normalized-csr A)
        ^longs rp row-ptr
        ^longs cs cols
        ^doubles vs vals
        rng-obj (rng/make-rng seed)
        u0 (double-array n)]
    (dotimes [i n] (aset u0 i (aget ^doubles sqrtd i)))
    (normalize-vec! u0 n)
    (if (< n 2)
      []
      (loop [k 0 prev []]
        (if (< k (min 3 (dec n)))
          (let [start (double-array n)]
            (dotimes [i n]
              (aset start i
                    (- (* 2.0 (double (rng/next-double! rng-obj))) 1.0)))
            (let [orth0 (vec (cons u0 prev))]
              (orth-against! start orth0 n)
              (when-not (normalize-vec! start n)
                ;; deterministic fallback orthogonal basis vector
                (dotimes [i n] (aset start i 0.0))
                (aset start (mod k n) 1.0)
                (orth-against! start orth0 n)
                (normalize-vec! start n))
              (let [orth (vec (cons u0 prev))
                    v (loop [iter 0 v start]
                        (if (< iter spectral-iters)
                          (let [sv (csr-matvec rp cs vs v n)
                                w (double-array n)]
                            (dotimes [i n]
                              (aset w i (* 0.5 (+ (aget v i) (aget sv i)))))
                            (orth-against! w orth n)
                            (if (normalize-vec! w n)
                              (recur (inc iter) w)
                              v))
                          v))]
                (recur (inc k) (conj prev v)))))
          ;; convert symmetric eigenvectors S -> right eigenvectors of Ahat,
          ;; weighted by their eigenvalues (same eigenspaces; stable diffusion
          ;; coordinate scale).
          (mapv (fn [^doubles u]
                  (let [su (csr-matvec rp cs vs u n)
                        lam (vec-dot u su n)
                        r (double-array n)]
                    (dotimes [i n]
                      (aset r i (/ (* lam (aget u i))
                                   (aget ^doubles sqrtd i))))
                    r))
                prev))))))

(defn- spectral-sphere-vectors [A]
  (let [n (long (:n A))
        vecs (spectral-right-eigenvectors A)]
    (vec (for [i (range n)]
           (let [x (if (>= (count vecs) 1) (aget ^doubles (nth vecs 0) i) 0.0)
                 y (if (>= (count vecs) 2) (aget ^doubles (nth vecs 1) i) 0.0)
                 z (if (>= (count vecs) 3) (aget ^doubles (nth vecs 2) i) 0.0)
                 norm (Math/sqrt (+ (* x x) (* y y) (* z z)))]
             (if (> norm 1.0e-12)
               [(/ x norm) (/ y norm) (/ z norm)]
               [1.0 0.0 0.0]))))))

(defn- sphere-vector->cell [vec3 L]
  (let [[x y z] vec3
        lon (* (/ 180.0 3.141592653589793) (Math/atan2 y x))
        lat (* (/ 180.0 3.141592653589793)
               (Math/asin (max -1.0 (min 1.0 z))))]
    (lon-lat->cell [lon lat] L)))

(defn- som-train
  "Train Kohonen SOM on the diffusion embedding F (flat nxd) returning
  assignment BMU cell indices for each item (sorted by item index)."
  [n d L tables opts]
  (let [M (long (:M tables))
        neighbors (:neighbors tables)
        rng-obj (rng/make-rng (long (or (:seed opts) seed)))
        R (draw-projection! rng-obj (long n) (long d))
        A-opts {:beta diffusion-beta :terms diffusion-terms}
        native? (not= :interpreted (:kernels opts))
        F (if native?
            (diffusion-embedding-native (:A (:channels opts)) R A-opts)
            (diffusion-embedding-interpreted (:A (:channels opts)) R A-opts))
        ;; smooth PCA-linear prototype initialization on the dodeca lattice
        prototypes (spectral-initial-prototypes (:A (:channels opts)) F n d M (:cells tables) rng-obj)
        E (long som-epochs)
        dists-scratch (long-array M -1)
        queue-scratch (long-array M)]
    (dotimes [e E]
      (let [lr (* som-lr-start (Math/pow (/ som-lr-end som-lr-start)
                                       (/ (double e) (double (dec E)))))
            sig-scale (Math/pow 2.0 (double (- (long L) 3)))
            sigma (* (* som-sigma-start sig-scale)
                     (Math/pow (/ som-sigma-end som-sigma-start)
                               (/ (double e) (double (dec E)))))
            perm (rng/permutation rng-obj n)]
        (dotimes [pi n]
          (let [i (long (aget perm pi))
                off (* i d)
                j* (bmu-index prototypes F off M d native?)
                tail (bfs-fill!* neighbors j* M max-neighborhood-radius
                                 dists-scratch queue-scratch)]
            (if native?
              (som-update-queue-native! prototypes F off M d dists-scratch
                                        queue-scratch tail lr sigma)
              (som-update-queue-interpreted! prototypes F off M d dists-scratch
                                             queue-scratch tail lr sigma))
            (dotimes [qi tail]
              (aset dists-scratch (aget queue-scratch qi) -1))))))
    (vec (for [i (range n)]
           (let [off (* i d)]
             (bmu-index prototypes F off M d native?))))))

(defn- assign-unique-index
  "Resolve a BMU lattice index to an unoccupied cell nearest by hop distance
  (tie lowest unsigned cell id). Returns [assigned-idx displaced?]."
  [bmu ^longs cells neighbors occupied]
  (if-not (contains? occupied bmu)
    [bmu false]
    (let [cmp-fn (fn [a b]
                   (u/unsigned-compare (aget cells (long a))
                                       (aget cells (long b))))
          M (alength cells)]
      (loop [frontier [bmu] visited #{bmu}]
        (let [free (sort cmp-fn (filter #(not (contains? occupied %)) frontier))]
          (if (seq free)
            [(long (first free)) true]
            (let [nxt (vec (distinct
                            (for [x frontier
                                  :let [nbrs (get neighbors x)]
                                  i (range (alength ^ints nbrs))
                                  :let [nb (long (aget ^ints nbrs i))]
                                  :when (not (contains? visited nb))]
                              nb)))]
              (if (seq nxt)
                (recur nxt (into visited nxt))
                [bmu false]))))))))

(defn- assign-unique-dodeca
  "Coordinate-path unique-address rule using dodeca grid-disk rings."
  [cell occupied R]
  (let [cells (a5/num-cells (long R))]
    (when (>= (count occupied) cells)
      (throw (ex-info "coordinate layout resolution has no free cells"
                      {:resolution (long R)
                       :occupied (count occupied)
                       :cells cells})))
    (if-not (contains? occupied cell)
      [(long cell) false]
      (loop [k 1]
        (let [cands (->> (a5/uncompact (a5/grid-disk cell k))
                         (map long)
                         (remove occupied)
                         sort-cells)]
          (if (seq cands)
            [(long (first cands)) true]
            (recur (inc k))))))))

(defn- layout-hash* [layout]
  (let [s (pr-str [(long 1) layout-version (:addressing layout)
                   (:layout-kind layout) (:n layout) (:L layout)
                   (:feature-ids layout)
                   (vec (:addresses layout))])
        ;; FNV-1a 32-bit over UTF-8 bytes
        v (loop [i 0 h 2166136261]
            (if (< i (count s))
              (let [c (int (nth s i))]
                (recur (inc i)
                       (bit-and (* (bit-xor (long h) (bit-and c 0xff))
                                   16777619)
                                4294967295)))
              h))]
    (format "fnv1a32-%08x" (long v))))

(defn layout-hash [layout] (or (:layout-hash layout) (layout-hash* layout)))

(defn- coarse-index-array [addresses P]
  (let [ct (get-coarse-tables P)
        idx (:index ct)
        out (int-array (alength ^longs addresses))]
    (dotimes [i (alength ^longs addresses)]
      (let [parent (a5/cell->parent (aget ^longs addresses i) (long P))]
        (aset out i (int (get idx parent)))))
    out))

(defn- finish-layout
  [ids addresses L opts extra]
  (let [n (count ids)
        _ (when (< (long L) 2)
            (throw (ex-info "spatial layout resolution must be at least 2 for coarse parent tables"
                            {:L L :min-resolution 2})))
        p1-idx (coarse-index-array addresses 1)
        p2-idx (coarse-index-array addresses 2)
        ct1 (get-coarse-tables 1)
        ct2 (get-coarse-tables 2)
        base
        (merge
         {:version layout-version
          :seed (long (or (:seed opts) seed))
          :n n
          :L (long L)
          :P 1
          :occupancy (/ (double n) (double (num-cells* L)))
          :collision-displaced 0
          :collision-displaced-fraction 0.0
          :source-weights source-weights
          :source-shares {}
          :active-sources []
          :feature-ids (vec ids)
          :addresses addresses
          :id->index (into {} (for [i (range n)] [(nth ids i) i]))
          :coarse-index p1-idx
          :coarse-index-p2 p2-idx
          :coarse-ids (:cells ct1)
          :coarse-ids-p2 (:cells ct2)
          :coarse-neighbors (:neighbors ct1)
          :coarse-neighbors-p2 (:neighbors ct2)}
         extra)]
    (assoc base :layout-hash (layout-hash* base))))

(defn- layout-from-som
  [ids channels opts]
  (let [{:keys [hints temporal-steps weights sources]} channels
        h (parse-hints hints)
        srcs (or sources
                 (let [hsrc (hint-affinities ids h)]
                   (cond-> hsrc
                     temporal-steps (assoc :temporal (temporal-affinity ids temporal-steps)))))
        comb (combine-affinities ids srcs (or weights source-weights))
        res (choose-resolution (count ids))
        L (:L res)
        tables (get-resolution-tables L)
        n (count ids)
        d projection-dim
        channels* {:A (:A comb) :M (:M tables)}
        bmus (som-train n d L tables
                        (assoc opts :channels channels*))
        cells ^longs (:cells tables)
        neighbors (:neighbors tables)
        occupied (atom #{})
        assigned (int-array n)
        displaced (atom 0)]
    (dotimes [i n]
      (let [[ai disp?] (assign-unique-index (nth bmus i) cells neighbors @occupied)]
        (swap! occupied conj ai)
        (when disp? (swap! displaced inc))
        (aset assigned i (int ai))))
    (let [addresses (long-array n)]
      (dotimes [i n]
        (aset addresses i (aget cells (aget assigned i))))
      (finish-layout
       ids addresses L opts
       {:layout-kind :trained :addressing :som
        :M (:M tables)
        :occupancy (/ (double n) (double (:M tables)))
        :collision-displaced @displaced
        :collision-displaced-fraction (if (pos? n) (/ (double @displaced) n) 0.0)
        :source-weights (:weights comb)
        :source-shares (:source-shares comb)
        :active-sources (:active-sources comb)
        :cells cells
        :neighbors neighbors
        :cell-index (:cell-index tables)}))))

(defn- layout-from-spectral
  [ids channels opts]
  (let [{:keys [hints temporal-steps weights sources]} channels
        h (parse-hints hints)
        srcs (or sources
                 (let [hsrc (hint-affinities ids h)]
                   (cond-> hsrc
                     temporal-steps (assoc :temporal (temporal-affinity ids temporal-steps)))))
        comb (combine-affinities ids srcs (or weights source-weights))
        res (choose-resolution (count ids))
        L (:L res)
        tables (get-resolution-tables L)
        n (count ids)
        cells ^longs (:cells tables)
        neighbors (:neighbors tables)
        cell-index (:cell-index tables)
        sphere-vecs (spectral-sphere-vectors (:A comb))
        targets (mapv (fn [v]
                        (let [cell (sphere-vector->cell v L)]
                          (long (or (get cell-index cell)
                                    (throw (ex-info "spectral cell missing from resolution table"
                                                    {:cell cell :L L}))))))
                      sphere-vecs)
        occupied (atom #{})
        assigned (int-array n)
        displaced (atom 0)]
    (dotimes [i n]
      (let [[ai disp?] (assign-unique-index (nth targets i) cells neighbors @occupied)]
        (swap! occupied conj ai)
        (when disp? (swap! displaced inc))
        (aset assigned i (int ai))))
    (let [addresses (long-array n)]
      (dotimes [i n]
        (aset addresses i (aget cells (aget assigned i))))
      (finish-layout
       ids addresses L opts
       {:layout-kind :trained :addressing :spectral
        :M (:M tables)
        :occupancy (/ (double n) (double (:M tables)))
        :collision-displaced @displaced
        :collision-displaced-fraction (if (pos? n) (/ (double @displaced) n) 0.0)
        :source-weights (:weights comb)
        :source-shares (:source-shares comb)
        :active-sources (:active-sources comb)
        :spectral-iterations spectral-iters
        :cells cells
        :neighbors neighbors
        :cell-index cell-index}))))

(defn- coordinates-centroid [coords]
  (let [all (vals coords)
        n (count all)]
    [(/ (reduce + 0.0 (map first all)) n)
     (/ (reduce + 0.0 (map second all)) n)
     (/ (reduce + 0.0 (map #(nth % 2) all)) n)]))

(defn- coordinate-target-cell
  ([id coords frame R]
   (coordinate-target-cell id coords frame R
                           (when (= frame :abstract)
                             (coordinates-centroid coords))))
  ([id coords frame R centroid]
   (let [[x y z] (get coords id)]
     (when (nil? x)
       (throw (ex-info "coordinate addressing requires coordinates for every id"
                       {:id id})))
     (case frame
       :geo (lon-lat->cell [x y] R)
       :abstract
       (let [[cx cy cz] centroid
             dx (- x cx) dy (- y cy) dz (- z cz)
             r (Math/sqrt (+ (* dx dx) (* dy dy) (* dz dz)))
             rr (if (pos? r) r 1.0)
             lon (if (pos? r)
                   (* (/ 180.0 3.141592653589793) (Math/atan2 dy dx))
                   0.0)
             lat (if (pos? r)
                   (* (/ 180.0 3.141592653589793)
                      (Math/asin (max -1.0 (min 1.0 (/ dz rr)))))
                   0.0)]
         (lon-lat->cell [lon lat] R))
       (throw (ex-info "unknown coordinate frame" {:frame frame}))))))

(defn- layout-from-coordinates
  [ids channels opts]
  (let [h (parse-hints (:hints channels))
        coords (:coordinates h)]
    (when-not (seq coords)
      (throw (ex-info "coordinate addressing requires :coordinates hints" {})))
    (let [n (count ids)
          R (long (or (:resolution opts)
                      (throw (ex-info "coordinate addressing requires :resolution" {}))))
          _ (when (< R 2)
              (throw (ex-info "coordinate layout :resolution must be at least 2"
                              {:resolution R :min-resolution 2})))
          cells (a5/num-cells R)
          _ (when (> n cells)
              (throw (ex-info "coordinate layout resolution has fewer cells than feature ids"
                              {:resolution R :n n :cells cells})))
          frame (or (:frame opts) :geo)
          centroid (when (= frame :abstract)
                     (coordinates-centroid coords))
          targets (mapv #(coordinate-target-cell % coords frame R centroid) ids)
          occupied (atom #{})
          assigned (long-array n)
          displaced (atom 0)]
      (dotimes [i n]
        (let [[addr disp?] (assign-unique-dodeca (nth targets i) @occupied R)]
          (swap! occupied conj addr)
          (when disp? (swap! displaced inc))
          (aset assigned i addr)))
      (finish-layout
       ids assigned R opts
       {:layout-kind :coordinate :addressing :coordinate
        :M (num-cells* R)
        :collision-displaced @displaced
        :collision-displaced-fraction (if (pos? (count ids))
                                        (/ (double @displaced) (count ids))
                                        0.0)
        :source-weights source-weights
        :source-shares {:coordinates 1.0}
        :active-sources [:coordinates]
        :frame frame}))))

(defn random-layout
  "Seeded random unique-address layout (control)."
  ([ids] (random-layout ids {}))
  ([ids opts]
   (let [ids (vec (sort-by pr-str ids))
         n (count ids)
         res (choose-resolution n)
         L (:L res)
         tables (get-resolution-tables L)
         M (long (:M tables))
         cells ^longs (:cells tables)
         r (rng/make-rng (long (or (:seed opts) seed)))
         perm (rng/permutation r M)
         addresses (long-array (for [i (range n)]
                                 (aget cells (long (aget perm i)))))]
     (finish-layout ids addresses L opts
                    {:layout-kind :random :addressing :random
                     :M M
                     :occupancy (/ (double n) (double M))
                     :collision-displaced 0
                     :collision-displaced-fraction 0.0
                     :source-shares {} :active-sources []
                     :cells cells :neighbors (:neighbors tables)
                     :cell-index (:cell-index tables)}))))

(defn make-layout
  "Build a layout: :spectral eigenmap (default primary learner),
  :coordinate (A9, direct projection), :random, or opt-in diagnostic :som
  (diffusion+SOM refinement). channels: {:hints map :temporal-steps seq
  :weights map}. opts: {:addressing :spectral|:coordinate|:random|:som,
  :kernels :native|:interpreted, :seed, :resolution, :frame}."
  ([ids channels] (make-layout ids channels {}))
  ([ids channels opts]
   (let [ids (vec (sort-by pr-str ids))]
     (when (empty? ids)
       (throw (ex-info "spatial layout requires non-empty ids" {})))
     (when (not= (count ids) (count (distinct ids)))
       (throw (ex-info "spatial layout ids must be distinct" {:ids ids})))
     (case (or (:addressing opts) :spectral)
       :random (random-layout ids opts)
       :coordinate (layout-from-coordinates ids channels opts)
       :spectral (layout-from-spectral ids channels opts)
       :som (layout-from-som ids channels opts)
       (throw (ex-info "unknown addressing mode" {:addressing (:addressing opts)}))))))

(defn layout-address [layout id]
  (let [i (get (:id->index layout) id)]
    (when (nil? i) (throw (ex-info "unknown feature id in layout" {:id id})))
    (aget ^longs (:addresses layout) (long i))))

(defn layout-hop-distance
  "Lattice hop distance between the addresses of two ids in a layout."
  [layout id-a id-b]
  (let [a (layout-address layout id-a)
        b (layout-address layout id-b)]
    (if (= a b)
      0
      (if-let [neighbors (:neighbors layout)]
        (let [cells ^longs (:cells layout)
              idx (:cell-index layout)
              ca (long (or (get idx a)
                           (throw (ex-info "address not in layout cells" {:address a}))))
              cb (long (or (get idx b)
                           (throw (ex-info "address not in layout cells" {:address b}))))
              M (alength cells)
              dists (bfs-index-dists-full neighbors ca M)]
          (aget dists cb))
        (hop-distance a b)))))

(def ^:private finest-layout-resolution
  "The finest that `choose-resolution` gives."
  5)

(defn- hops-in
  "How many hops each cell of a `table` is from `cell`, as a function of the
  cell. It gives nil where no way leads to."
  [{:keys [cell-index neighbors]} cell]
  (let [hops ^longs (bfs-index-dists-full neighbors (long (get cell-index cell)) (count neighbors))]
    (fn [other]
      (when-let [i (get cell-index other)]
        (let [n (aget hops (long i))]
          (when-not (neg? n) n))))))

(defn hops-from
  "How many hops each cell is from `cell`, as a function of the cell: the
  `hop-distance`, but one search answers for all cells. It goes over the table
  of their resolution. Finer cells than a layout has are too many for a table,
  and are searched for one by one."
  [cell]
  (let [cell (long cell)
        L (long (cell-resolution cell))
        hops (delay (if (<= L finest-layout-resolution)
                      (hops-in (get-resolution-tables L) cell)
                      #(hop-distance cell %)))]
    (fn [other]
      (let [other (long other)]
        (if (= cell other) 0 (@hops other))))))

;; --- persistence --------------------------------------------------------------

(defn layout->state
  "EDN-safe encoded layout state (typed arrays encoded via holon.agent.state)."
  [layout]
  (state/encode layout))

(defn state->layout
  "Decode and validate a persisted layout state."
  [st]
  (when-not (and (map? st) (= layout-version (:version st)))
    (throw (ex-info "unsupported or missing spatial layout version"
                    {:version (when (map? st) (:version st))})))
  (let [l (state/decode st)]
    (when-not (= layout-version (:version l))
      (throw (ex-info "unsupported spatial layout version" {:version (:version l)})))
    l))

;; --- where-block and concrete SDR integration (A3) ----------------------------

(defn where-block-by
  "Coarse where-block for active feature ids resolved by `cell-of`.
  opts: :parent-resolution 1|2, :k 0|1. Returns sparse support
  [[idx weight] ...] sorted by idx, width, support size and sparsity."
  ([cell-of active-ids] (where-block-by cell-of active-ids {}))
  ([cell-of active-ids {:keys [parent-resolution k] :or {parent-resolution 1 k 0}}]
   (when-not (#{1 2} (long parent-resolution))
     (throw (ex-info "parent-resolution must be 1 or 2" {:parent-resolution parent-resolution})))
   (when-not (#{0 1} (long k))
     (throw (ex-info "where-block k must be 0 or 1" {:k k})))
   (let [P (long parent-resolution)
         k (long k)
         W (if (= P 1) 60 240)
         table (get-coarse-tables P)
         idx-map (:index table)
         cnbrs (:neighbors table)
         acc (java.util.HashMap.)
         unknown (atom 0)]
     (doseq [id active-ids]
       (if-let [cell (cell-of id)]
         (if-let [ci (get idx-map (cell-parent cell P))]
           (let [ci (long ci)]
             (.put acc ci (+ (double (or (.get acc ci) 0.0)) 1.0))
             (when (= k 1)
               (let [nbrs ^ints (get cnbrs ci)]
                 (dotimes [i (alength nbrs)]
                   (let [nb (long (aget nbrs i))]
                     (.put acc nb (+ (double (or (.get acc nb) 0.0)) 0.25)))))))
           (swap! unknown inc))
         (swap! unknown inc)))
     (let [support (vec (sort-by first
                                 (for [[ci w] (into {} (for [e (.entrySet acc)]
                                                         [(.getKey e) (min 1.0 (double (.getValue e)))]))]
                                   [(long ci) (double w)])))]
       {:width W
        :parent-resolution P
        :k k
        :support support
        :support-size (count support)
        :sparsity (double (/ (count support) (double W)))
        :unknown-count @unknown}))))

(defn where-block
  "Coarse where-block for active feature ids in an offline learned layout."
  ([layout active-ids] (where-block layout active-ids {}))
  ([layout active-ids opts]
   (let [idx-map (:id->index layout)
         addresses (:addresses layout)]
     (where-block-by
      (fn [id]
        (when-let [fi (get idx-map id)]
          (aget ^longs addresses (long fi))))
      active-ids opts))))

(defn where-bits
  "Sorted long-array of binary where-block bit indices (0..W-1)."
  ([layout active-ids] (where-bits layout active-ids {}))
  ([layout active-ids opts]
   (let [support (:support (where-block layout active-ids opts))]
     (long-array (mapv first support)))))

(defn- append-block-bits
  [base base-width bit-indices]
  (if (and base (seq bit-indices))
    (long-array (vec (sort (distinct (concat (map long base)
                                             (map #(+ (long base-width) (long %))
                                                  bit-indices))))))
    base))

(defn append-where-block
  "Concatenate where-block bits at fixed offsets [base-width, base-width+W)
  beyond the existing predictor input SDR (token block positions unchanged).
  Nil/off layout or empty active support returns base unchanged."
  ([base-sdr base-width layout active-ids]
   (append-where-block base-sdr base-width layout active-ids {}))
  ([base-sdr base-width layout active-ids opts]
   (if (nil? layout)
     base-sdr
     (let [bits (vec (where-bits layout active-ids opts))]
       (append-block-bits base-sdr base-width bits)))))

(defn resolution-table
  "Public read-only access to the cached fixed-resolution dodeca tables
  (cells, cell-index, neighbors, M, L) for reuse by S1b. Does not expose a
  mutable hop table to callers and does not change S1 layouts."
  [L]
  (get-resolution-tables (long L)))

(defn spectral-unit-vectors
  "S1 spectral eigenmap unit 3-vector targets aligned to affinity rows
  (same deterministic seeded spectral placement used by layout-from-spectral;
  exposed for S1b sleep/batch-end targets). Does not change S1 layouts."
  [A]
  (spectral-sphere-vectors A))

(defn runtime-table-bytes
  "Approximate raw byte size of persisted runtime tables."
  [layout]
  (let [arr-bytes (fn [a] (cond
                            (nil? a) 0
                            (instance? (Class/forName "[D") a) (* 8 (alength ^doubles a))
                            (instance? (Class/forName "[J") a) (* 8 (alength ^longs a))
                            (instance? (Class/forName "[I") a) (* 4 (alength ^ints a))
                            :else 0))
        nbr-bytes (fn [ns]
                    (if (sequential? ns)
                      (reduce + 0 (map arr-bytes ns))
                      (arr-bytes ns)))]
    (long (+ (arr-bytes (:addresses layout))
             (arr-bytes (:coarse-index layout))
             (arr-bytes (:coarse-index-p2 layout))
             (arr-bytes (:cells layout))
             (nbr-bytes (:neighbors layout))
             (arr-bytes (:coarse-ids layout))
             (arr-bytes (:coarse-ids-p2 layout))
             (nbr-bytes (:coarse-neighbors layout))
             (nbr-bytes (:coarse-neighbors-p2 layout))))))

;; --- deterministic hint scrambling control ------------------------------------

(defn scramble-hints
  "Deterministically permute all hint ids with a seeded RNG (scrambled-hints
  control preserving hint value structure)."
  [hints seed]
  (let [h (parse-hints hints)
        ids (vec (sort-by pr-str
                          (distinct
                           (concat (keys (:coordinates h))
                                   (mapcat (fn [r] [(:a r) (:b r)]) (:relations h))
                                   (mapcat val (:groups h))
                                   (keys (:hierarchy h))
                                   (mapcat val (:hierarchy h))
                                   (mapcat (fn [d] [(:from d) (:to d)])
                                           (:displacement h))))))
        n (count ids)
        r (rng/make-rng (long seed))
        perm (rng/permutation r n)
        mapping (into {} (for [i (range n)]
                           [(nth ids i) (nth ids (long (aget perm i)))]))]
    (parse-hints
     (cond-> {}
       (contains? h :coordinates)
       (assoc :coordinates
              (into {} (for [[id v] (:coordinates h)] [(get mapping id) v])))
       (contains? h :relations)
       (assoc :relations
              (mapv (fn [rel] (assoc rel :a (get mapping (:a rel))
                                     :b (get mapping (:b rel))))
                    (:relations h)))
       (contains? h :groups)
       (assoc :groups
              (into {} (for [[g members] (:groups h)]
                         [g (mapv #(get mapping %) members)])))
       (contains? h :hierarchy)
       (assoc :hierarchy
              (into {} (for [[p cs] (:hierarchy h)]
                         [(get mapping p) (mapv #(get mapping %) cs)])))
       (contains? h :displacement)
       (assoc :displacement
              (mapv (fn [d] (assoc d :from (get mapping (:from d))
                                   :to (get mapping (:to d))))
                    (:displacement h)))))))
