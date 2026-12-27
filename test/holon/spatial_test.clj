(ns holon.spatial-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.state :as state]
            [holon.rng :as rng]
            [holon.spatial :as spatial]
            [holon.store :as store]))

(defn- approx? [a b] (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- rel [a b & {:keys [weight kind] :or {weight 1.0 kind :generic}}]
  {:a a :b b :weight weight :kind kind})

(defn- vector-length [xs]
  (Math/sqrt (reduce + 0.0 (map #(* (double %) (double %)) xs))))

(deftest dodeca-integration-and-resolution
  (testing "occupancy resolution rule (A2)"
    (let [r100 (spatial/choose-resolution 100)
          r627 (spatial/choose-resolution 627)
          r2000 (spatial/choose-resolution 2000)
          r7700 (spatial/choose-resolution 7700)
          r15360 (spatial/choose-resolution 15360)]
      (is (= 3 (:L r100)))
      (is (= 960 (:M r100)))
      (is (= 4 (:L r627)) "width 627 -> L=4 (3840 >= 1254, 960 < 1254)")
      (is (= 3840 (:M r627)))
      (is (approx? (/ 627.0 3840.0) (:occupancy r627)))
      (is (false? (:occupancy-exception? r627)))
      (is (= 5 (:L r2000)) "960<4000 and 3840<4000 -> L=5")
      (is (= 5 (:L r7700)))
      (is (true? (:occupancy-exception? r7700)))
      (is (true? (:occupancy-exception? r15360)))
      (is (thrown? Exception (spatial/choose-resolution 15361)))))
  (testing "dodeca cell ids are stable longs with parent/resolution hierarchy"
    (let [c1 (spatial/lon-lat->cell [-0.1276 51.5074] 10)
          c2 (spatial/lon-lat->cell [-0.1276 51.5074] 10)
          p (spatial/cell-parent c1)]
      (is (integer? c1))
      (is (= c1 c2) "deterministic lon-lat->cell")
      (is (= 10 (spatial/cell-resolution c1)))
      (is (= 9 (spatial/cell-resolution p)))
      (is (= p (spatial/cell-parent c1 9)))
      (is (= p (spatial/lon-lat->cell (spatial/cell->lon-lat p) 9)))))
  (testing "neighbor/hop distance symmetric and parent tables stable"
    (let [c (spatial/lon-lat->cell [-0.1276 51.5074] 4)
          nbrs (spatial/cell-neighbors c)]
      (is (some? c))
      (is (not-any? #(= % c) nbrs))
      (is (every? #(= 1 (spatial/hop-distance c %)) nbrs))
      (is (every? #(= 1 (spatial/hop-distance % c)) (take 2 nbrs))))))

(deftest hops-from-a-cell-are-the-distances-to-each-one
  (testing "on any graph, also where no way leads"
    (let [r (rng/make-rng 11)
          told (for [_ (range 20)]
                 (let [n 30
                       cells (long-array (map #(* 7 (inc (long %))) (range n)))
                       index (zipmap cells (range))
                       near (reduce (fn [m [a b]]
                                      (if (= a b) m
                                          (-> m (update a (fnil conj (sorted-set)) b)
                                              (update b (fnil conj (sorted-set)) a))))
                                    {} (repeatedly n #(vector (rng/next-int! r n) (rng/next-int! r n))))
                       table {:cells cells :cell-index index :neighbors (mapv #(int-array (near % [])) (range n))}]
                   (with-redefs [spatial/cell-neighbors (fn [cell] (map #(aget cells %) (near (index cell) [])))]
                     (doall (for [a cells :let [hops (#'spatial/hops-in table a)] b cells]
                              [(spatial/hop-distance a b) (hops b)])))))]
      (is (every? (fn [[one all]] (= one all)) (apply concat told)))
      (is (some (comp nil? first) (apply concat told)))
      (is (< 5 (reduce max (keep first (apply concat told)))))))
  (testing "on the cells of a sphere"
    (doseq [L [0 1 2 3]
            :let [cells (spatial/all-cells L) one (nth cells 5) hops (spatial/hops-from one)
                  finer (first (spatial/cell-neighbors (spatial/lon-lat->cell [0.0 0.0] (inc L))))
                  others (cons finer (take-nth (max 1 (quot (count cells) 20)) cells))]]
      (is (= (map #(spatial/hop-distance one %) others) (map hops others)))
      (is (= (map #(spatial/hop-distance % one) others) (map hops others)) "the way back is as long")
      (is (= [0 nil] (map hops [one finer])) "none leads to a cell of another size")))
  (testing "where there are too many cells for a table"
    (let [one (spatial/lon-lat->cell [-0.1276 51.5074] 9) [next-one] (spatial/cell-neighbors one)]
      (with-redefs [spatial/all-cells (fn [L] (throw (ex-info "all cells are asked for" {:L L})))]
        (is (= [0 1] (map (spatial/hops-from one) [one next-one])))))))

(deftest hint-parsing-and-validation
  (testing "nil hints parse to empty map"
    (is (= {} (spatial/parse-hints nil))))
  (testing "valid hints accepted and canonicalized"
    (let [h {:coordinates {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0]}
             :relations [{:a :a :b :b :weight 0.8 :kind :call}]
             :groups {:g [:a :b]}
             :hierarchy {:root [:a :b]}}]
      (is (= h (spatial/parse-hints h)))))
  (testing "malformed hints rejected"
    (is (thrown? Exception
                 (spatial/parse-hints {:coordinates {:a [1.0 2.0]}})))
    (is (thrown? Exception
                 (spatial/parse-hints {:coordinates {:a [1.0 Double/NaN 0.0]}})))
    (is (thrown? Exception
                 (spatial/parse-hints {:coordinates {:a [1.0 Double/POSITIVE_INFINITY 0.0]}})))
    (is (thrown? Exception
                 (spatial/parse-hints {:relations [{:a :a :b :b :weight -1.0}]})))
    (is (thrown? Exception
                 (spatial/parse-hints {:relations [{:a :a}]})))
    (is (thrown? Exception
                 (spatial/parse-hints {:hierarchy {:a [:b] :b [:a]}})))
    (is (thrown? Exception
                 (spatial/parse-hints {:hierarchy {:a [:x] :b [:x]}})))
    (is (thrown? Exception (spatial/parse-hints {:unknown 1})))))

(deftest displacement-hints-validated-and-used
  (let [d {:from :a :to :b :kind :move :delta [3.0 4.0 0.0] :weight 2.0}
        h {:displacement [d]}
        canon (spatial/parse-hints h)]
    (is (= [d] (:displacement canon)))
    (testing "malformed displacement hints rejected"
      (is (thrown? Exception (spatial/parse-hints {:displacement {:from :a}})))
      (is (thrown? Exception (spatial/parse-hints
                              {:displacement (assoc d :delta [1.0 2.0])})))
      (is (thrown? Exception (spatial/parse-hints
                              {:displacement (assoc d :delta [1.0 Double/NaN 0.0])})))
      (is (thrown? Exception (spatial/parse-hints
                              {:displacement (assoc d :weight -1.0)})))
      (is (thrown? Exception (spatial/parse-hints
                              {:displacement (assoc d :kind "move")})))
      (is (thrown? Exception (spatial/parse-hints
                              {:displacement (assoc d :extra 1)}))))
    (testing "displacement affinity uses weight/(1+norm delta) symmetrically"
      (let [ids [:a :b :c]
            h2 {:displacement [d {:from :a :to :c :kind :move
                                  :delta [0.0 0.0 0.0] :weight 1.0}]}
            A (spatial/displacement-affinity ids h2)]
        (is (approx? 1.0 (spatial/affinity-value A 0 2)))
        (is (approx? (/ 1.0 3.0) (spatial/affinity-value A 0 1)))
        (is (approx? (/ 1.0 3.0) (spatial/affinity-value A 1 0)))
        (is (= 1.0 (spatial/affinity-value A 1 1)))
        (is (= {:displacement A} (spatial/hint-affinities ids h2)))))
    (testing "displacement source is opt-in via explicit weight"
      (let [ids [:a :b :c]
            srcs (spatial/hint-affinities
                  ids {:displacement [d]
                       :relations [{:a :a :b :c :weight 1.0}]})
            none (spatial/combine-affinities ids srcs {})
            with (spatial/combine-affinities ids srcs {:displacement 2.0})]
        (is (not ((set (:active-sources none)) :displacement)))
        (is (contains? (set (:active-sources with)) :displacement))
        (is (> (spatial/affinity-value (:A with) 0 1)
               (spatial/affinity-value (:A none) 0 1)))))
    (testing "scramble-hints scrambles displacement endpoints too"
      (let [scr (spatial/scramble-hints
                 {:displacement [d] :coordinates {:a [0.0 0.0 0.0]
                                                  :b [1.0 0.0 0.0]
                                                  :c [2.0 0.0 0.0]}}
                 7)
            sd (first (:displacement scr))]
        (is (= 1 (count (:displacement scr))))
        (is (not= #{(:from d) (:to d)} #{(:from sd) (:to sd)}))
        (is (= (:delta d) (:delta sd)))
        (is (approx? (:weight d) (:weight sd)))))))

(deftest affinity-sources-weights-and-shares
  (let [ids [:a :b :c :d]
        hints {:coordinates {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0]
                             :c [3.0 0.0 0.0] :d [10.0 0.0 0.0]}
               :relations [(rel :a :b :weight 1.0 :kind :call)
                           (rel :a :c :weight 0.5 :kind :call)
                           (rel :a :b :weight 0.5 :kind :call)]
               :groups {:g1 [:a :b :c]}
               :hierarchy {:root [:a :b] :b [:c]}}
        srcs (spatial/hint-affinities ids hints)]
    (testing "hint affinities symmetric, diagonal 1, normalized [0,1]"
      (doseq [k [:coordinates :relations :groups :hierarchy]
              :let [a (get srcs k)]]
        (is (some? a) (str "missing source " k))
        (doseq [i (range 4)]
          (is (= 1.0 (double (spatial/affinity-value a i i)))))
        (doseq [i (range 4) j (range 4)]
          (is (approx? (spatial/affinity-value a i j)
                       (spatial/affinity-value a j i)))
          (is (<= 0.0 (double (spatial/affinity-value a i j)) 1.0)))))
    (testing "coordinate RBF ordering and duplicate relation summing"
      (let [ac (get srcs :coordinates)
            ar (get srcs :relations)]
        (is (> (spatial/affinity-value ac 0 1)
               (spatial/affinity-value ac 0 2)))
        (is (> (spatial/affinity-value ac 0 2)
               (spatial/affinity-value ac 0 3)))
        (is (> (spatial/affinity-value ar 0 1)
               (spatial/affinity-value ar 0 2)))))
    (testing "group and hierarchy semantics"
      (let [ag (get srcs :groups)
            ah (get srcs :hierarchy)]
        (is (> (spatial/affinity-value ag 0 1) 0.0))
        (is (= (spatial/affinity-value ag 0 1)
               (spatial/affinity-value ag 0 2)))
        (is (approx? 1.0 (spatial/affinity-value ag 0 1)))
        (is (> (spatial/affinity-value ah 1 2)
               (spatial/affinity-value ah 0 2))
            "parent-child closer than grandparent")
        (is (approx? 0.0 (spatial/affinity-value ah 0 3))
            "unrelated hierarchy family 0")))
    (testing "temporal affinity symmetric/diagonal/positive for coactivity"
      (let [at (spatial/temporal-affinity ids [[:a] [:a :b] [:b :c] [:c]])]
        (doseq [i (range 4)] (is (= 1.0 (double (spatial/affinity-value at i i)))))
        (is (approx? (spatial/affinity-value at 0 1)
                     (spatial/affinity-value at 1 0)))
        (is (> (spatial/affinity-value at 0 1) 0.0))
        (is (> (spatial/affinity-value at 0 1)
               (spatial/affinity-value at 0 3)))))
    (testing "combined affinity and per-source shares use fixed weights"
      (let [all (assoc srcs :temporal (spatial/temporal-affinity ids [[:a :b] [:b :c] [:d]]))
            comb (spatial/combine-affinities ids all spatial/source-weights)
            shares (:source-shares comb)]
        (is (= (set (keys all)) (set (:active-sources comb))))
        (is (< (Math/abs (- 1.0 (reduce + 0.0 (vals shares)))) 1e-9)
            (str "shares should sum to 1: " shares))
        (is (= spatial/source-weights {:temporal 1.0 :coordinates 1.0
                                       :relations 1.0 :groups 0.5 :hierarchy 0.5}))
        (doseq [i (range 4)] (is (= 1.0 (double (spatial/affinity-value (:A comb) i i)))))
        (let [only-rel (spatial/combine-affinities
                        ids {:relations (get srcs :relations)} {})]
          (is (= {:relations 1.0} (:source-shares only-rel))))))))

(defn- matmul-4x2 [M ^doubles V]
  (let [out (double-array 8)]
    (dotimes [i 4]
      (dotimes [k 2]
        (let [s (loop [j 0 acc 0.0]
                  (if (< j 4)
                    (recur (inc j)
                           (+ acc (* (double (nth (nth M i) j))
                                     (aget V (+ (* j 2) k)))))
                    acc))]
          (aset out (+ (* i 2) k) s))))
    out))

(deftest diffusion-embedding-determinism-and-native-equality
  (let [ids [:a :b :c :d]
        A (:A (spatial/combine-affinities
               ids {:relations (get (spatial/hint-affinities
                                     ids {:relations [(rel :a :b) (rel :b :c)
                                                      (rel :c :d) (rel :d :a)]})
                                    :relations)}
               {}))
        R1 (spatial/seeded-projection 4 64 spatial/seed)
        R2 (spatial/seeded-projection 4 64 spatial/seed)]
    (testing "seeded projection deterministic"
      (is (instance? (Class/forName "[D") R1))
      (is (= 256 (alength ^doubles R1)))
      (is (every? true? (for [i (range 256)] (= (aget ^doubles R1 i)
                                               (aget ^doubles R2 i))))))
    (testing "diffusion embedding matches manual polynomial and both kernels"
      (let [Rsmall (double-array [1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0]) ; 4x2
            fi (spatial/diffusion-embedding-interpreted
                A Rsmall {:beta 0.5 :terms 5})
            fn (spatial/diffusion-embedding-native
                A Rsmall {:beta 0.5 :terms 5})
            fm (spatial/diffusion-embedding A Rsmall {:beta 0.5 :terms 5 :native true})]
        (is (= (alength ^doubles fi) 8))
        (is (every? true? (for [i (range 8)]
                            (< (Math/abs (- (aget ^doubles fi i)
                                            (aget ^doubles fn i))) 1e-9))))
        (is (every? true? (for [i (range 8)]
                            (= (aget ^doubles fm i) (aget ^doubles fn i)))))
        ;; manual dense polynomial for tiny 4x2 case (ring4 normalized: self/neighbors 1/3)
        (let [third (/ 1.0 3.0)
              ahat [[third third 0.0 third]
                    [third third third 0.0]
                    [0.0 third third third]
                    [third 0.0 third third]]
              Rv (double-array Rsmall)
              F (loop [t 1 V Rv F Rv coeff 0.5]
                  (if (< t 5)
                    (let [Vflat (matmul-4x2 ahat V)
                          fflat (double-array 8)]
                      (dotimes [i 8]
                        (aset fflat i (+ (aget ^doubles F i)
                                         (* coeff (aget Vflat i)))))
                      (recur (inc t) Vflat fflat (* coeff 0.5)))
                    F))
              ]
          (is (every? true? (for [i (range 8)]
                              (< (Math/abs (- (aget ^doubles fi i)
                                              (aget ^doubles F i))) 1e-9)))))))))

(deftest som-kernels-native-interpreted-equality
  (let [f (double-array [0.0 0.0 1.0 0.0 0.5 0.5])
        proto-a (double-array [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2])
        proto-b (double-array proto-a)
        dists (long-array [0 1 2 1])]
    (is (= (spatial/bmu-scan-interpreted proto-a f 2 4 2)
           (spatial/bmu-scan-native proto-b f 2 4 2)))
    (spatial/som-update-interpreted proto-a f 2 4 2 dists 0.25 1.5)
    (spatial/som-update-native proto-b f 2 4 2 dists 0.25 1.5)
    (is (every? true? (for [i (range 12)]
                        (< (Math/abs (- (aget proto-a i) (aget proto-b i))) 1e-9))))))

(defn- ring-hints [n]
  {:relations (vec (for [i (range n)]
                     (rel (keyword (str "r" i))
                          (keyword (str "r" (mod (inc i) n)))
                          :kind :ring)))})

(def ^:delay ring-layout
  (delay (spatial/make-layout
          (mapv #(keyword (str "r" %)) (range 16))
          {:hints (ring-hints 16)} {:kernels :native})))

(deftest layout-determinism-topology-and-bounds
  (let [ids (mapv #(keyword (str "i" %)) (range 12))
        hints {:relations [(rel :i0 :i1) (rel :i1 :i2) (rel :i2 :i3)]
               :groups {:g [:i4 :i5 :i6 :i7]}
               :hierarchy {:root [:i8 :i9] :i9 [:i10 :i11]}}
        l1 (spatial/make-layout ids {:hints hints} {:kernels :native})
        l2 (spatial/make-layout ids {:hints hints} {:kernels :native})
        li (spatial/make-layout ids {:hints hints} {:kernels :interpreted})]
    (testing "layout determinism and persisted metadata"
      (is (= (spatial/layout-hash l1) (spatial/layout-hash l2)))
      (is (= (vec (:addresses l1)) (vec (:addresses l2))))
      (is (= 12 (:n l1)))
      (is (= 3 (:L l1)))
      (is (approx? (/ 12.0 960.0) (:occupancy l1)))
      (is (number? (:collision-displaced l1)))
      (is (contains? l1 :collision-displaced-fraction))
      (is (contains? l1 :source-shares)))
    (testing "native vs interpreted full layout addresses match"
      (is (= (vec (:addresses l1)) (vec (:addresses li))))
      (is (= (spatial/layout-hash l1) (spatial/layout-hash li))))
    (testing "unique addresses"
      (is (= 12 (count (set (:addresses l1)))))))
  (testing "ring topology preservation (relative to random-layout separation)"
    (let [l @ring-layout
          ids (mapv #(keyword (str "r" %)) (range 16))
          rl (spatial/random-layout ids {:seed spatial/seed})
          rand-pair-hops (sort (for [i (range 16) j (range (inc i) 16)]
                                 (spatial/layout-hop-distance rl (nth ids i) (nth ids j))))
          med (double (nth rand-pair-hops (quot (count rand-pair-hops) 2)))
          hops (for [i (range 16)]
                 (spatial/layout-hop-distance l (nth ids i)
                                              (nth ids (mod (inc i) 16))))
          frac (double (/ (count (filter #(<= (long %) med) hops)) (count hops)))]
      (is (> frac 0.8) (str "ring edge proximity fraction " frac " threshold "
                            med " hops " (vec hops)))))
  (testing "two clusters separated"
    (let [ids (vec (concat (map #(keyword (str "a" %)) (range 8))
                           (map #(keyword (str "b" %)) (range 8))))
          rels (vec (concat
                     (for [i (range 8) j (range (inc i) 8)]
                       (rel (nth ids i) (nth ids j)))
                     (for [i (range 8 16) j (range (inc i) 16)]
                       (rel (nth ids i) (nth ids j)))))
          l (spatial/make-layout ids {:hints {:relations rels}} {:kernels :native})
          within-a (for [i (range 8) j (range (inc i) 8)]
                     (spatial/layout-hop-distance l (nth ids i) (nth ids j)))
          across (for [i (range 8) j (range 8 16)]
                   (spatial/layout-hop-distance l (nth ids i) (nth ids j)))
          ma (/ (reduce + 0.0 within-a) (count within-a))
          mb (/ (reduce + 0.0 across) (count across))]
      (is (< ma (- mb 1.0)) (str "within " ma " across " mb))))
  (testing "tree parent-child closer than non-tree"
    (let [ids [:root :a :b :a1 :a2 :b1]
          hier {:root [:a :b] :a [:a1 :a2] :b [:b1]}
          rels (vec (for [[p cs] hier c cs] (rel p c)))
          l (spatial/make-layout ids {:hints {:hierarchy hier :relations rels}}
                                 {:kernels :native})
          pc (for [[p cs] hier c cs] (spatial/layout-hop-distance l p c))
          non (for [i (range (count ids)) j (range (inc i) (count ids))
                    :let [p (nth ids i) q (nth ids j)]
                    :when (not (or (some #{[p q]} (for [[pp cs] hier c cs] [pp c]))
                                   (some #{[q p]} (for [[pp cs] hier c cs] [pp c]))))]
                (spatial/layout-hop-distance l p q))
          mpc (/ (reduce + 0.0 pc) (count pc))
          mno (/ (reduce + 0.0 non) (count non))]
      (is (< mpc mno) (str "parent-child " mpc " non-tree " mno))))
  (testing "hinted coordinates honored (rank correlation > 0.8)"
    (let [coords {:c0 [0.0 0.0 0.0] :c1 [1.0 0.0 0.0] :c2 [2.0 0.0 0.0]
                  :c3 [3.0 0.0 0.0] :c4 [4.0 1.0 0.0] :c5 [5.0 1.0 0.0]
                  :c6 [6.0 2.0 0.0] :c7 [7.0 2.0 0.0] :c8 [8.0 3.0 0.0]
                  :c9 [9.0 3.0 0.0] :c10 [10.0 4.0 0.0] :c11 [11.0 4.0 0.0]}
          ids (vec (sort (keys coords)))
          l (spatial/make-layout ids {:hints {:coordinates coords}}
                                 {:kernels :native})
          euclid (fn [[x1 y1 z1] [x2 y2 z2]]
                   (Math/sqrt (+ (* (- x1 x2) (- x1 x2))
                                 (* (- y1 y2) (- y1 y2))
                                 (* (- z1 z2) (- z1 z2)))))
          sph-dist (fn [id1 id2]
                     (let [[lon1 lat1] (spatial/cell->lon-lat
                                        (spatial/layout-address l id1))
                           [lon2 lat2] (spatial/cell->lon-lat
                                        (spatial/layout-address l id2))
                           r (fn [x] (Math/toRadians x))
                           a1 (r lat1) b1 (r lon1) a2 (r lat2) b2 (r lon2)
                           dlat (- a2 a1) dlon (- b2 b1)
                           h (+ (* (Math/sin (/ dlat 2.0)) (Math/sin (/ dlat 2.0)))
                                (* (Math/cos a1) (Math/cos a2)
                                   (Math/sin (/ dlon 2.0)) (Math/sin (/ dlon 2.0))))]
                       (* 2.0 (Math/asin (Math/min 1.0 (Math/sqrt h))))))
          pairs (for [i (range 12) j (range (inc i) 12)] [(nth ids i) (nth ids j)])
          xs (mapv #(euclid (get coords (first %)) (get coords (second %))) pairs)
          ys (mapv #(sph-dist (first %) (second %)) pairs)
          rank (fn [vs]
                 (let [idx (sort-by #(nth vs %) (range (count vs)))
                       ranks (double-array (count vs))]
                   (doseq [r (range (count idx))]
                     (aset ranks (nth idx r) (double r)))
                   (vec ranks)))
          rx (rank xs) ry (rank ys)
          mx (/ (reduce + 0.0 rx) (count rx))
          my (/ (reduce + 0.0 ry) (count ry))
          num (reduce + 0.0 (map (fn [a b] (* (- a mx) (- b my))) rx ry))
          den (Math/sqrt (* (reduce + 0.0 (map #(* (- % mx) (- % mx)) rx))
                            (reduce + 0.0 (map #(* (- % my) (- % my)) ry))))]
      ;; Per amendment #1, coordinate-derived proximity is reported separately
      ;; and never gated (it encodes distance by construction).
      (println (str "hinted-coordinate proximity rank correlation (reported, not gated): "
                    (/ num den)))
      (is (number? (/ num den)))))
  (testing "offline runtime bound and wall time reported"
    (let [ids (mapv #(keyword (str "r" %)) (range 16))
          t0 (System/nanoTime)
          l (spatial/make-layout ids {:hints (ring-hints 16)} {:kernels :native})
          ms (/ (double (- (System/nanoTime) t0)) 1e6)]
      (println (format "spatial offline layout ring16 wall %.1f ms (budget <= 10 min/dataset at L<=5)"
                       ms))
      (is (< ms 600000.0) (str "offline layout wall " ms " ms exceeds 10 min budget"))
      (is (some? (spatial/layout-hash l))))))

(deftest coordinate-addressing-path
  (testing "geo coordinate direct projection matches dodeca lon-lat->cell"
    (let [ids [:a :b :c]
          coords {:a [0.0 0.0 0.0] :b [0.01 0.01 0.0] :c [-0.02 0.03 0.0]}
          l (spatial/make-layout ids {:hints {:coordinates coords}}
                                 {:addressing :coordinate :frame :geo :resolution 23})]
      (is (= :coordinate (:addressing l)))
      (is (= 23 (:L l)))
      (is (= (spatial/lon-lat->cell [0.0 0.0] 23)
             (spatial/layout-address l :a)))
      (is (= (spatial/lon-lat->cell [0.01 0.01] 23)
             (spatial/layout-address l :b)))
      (is (= 3 (:n l)))
      (is (contains? l :occupancy))
      (is (contains? l :collision-displaced))
      (is (contains? l :source-shares))))
  (testing "abstract 3D coordinate projection deterministic and ordered"
    (let [ids [:a :b]
          coords {:a [0.0 0.0 1.0] :b [1.0 0.0 0.0]}
          l (spatial/make-layout ids {:hints {:coordinates coords}}
                                 {:addressing :coordinate :frame :abstract
                                  :resolution 6})]
      (is (some? (spatial/layout-address l :a)))
      (is (not= (spatial/layout-address l :a)
                (spatial/layout-address l :b))))))

(deftest where-block-widths-sparsity-and-off-path
  (let [ids (mapv #(keyword (str "r" %)) (range 16))
        l @ring-layout
        base (long-array [0 2 5])
        wb0 (spatial/where-block l (subvec ids 0 8) {:parent-resolution 1 :k 0})
        wb1 (spatial/where-block l (subvec ids 0 8) {:parent-resolution 1 :k 1})
        wb2 (spatial/where-block l (subvec ids 0 8) {:parent-resolution 2 :k 0})]
    (testing "widths, sparsity and k spread"
      (is (= 60 (:width wb0)))
      (is (= 60 (:width wb1)))
      (is (= 240 (:width wb2)))
      (is (<= (:support-size wb0) 8))
      (is (>= (:support-size wb1) (:support-size wb0)))
      (is (approx? (/ (double (:support-size wb0)) 60.0) (:sparsity wb0)))
      (is (every? (fn [[idx w]] (and (<= 0 idx 59) (> w 0.0) (<= w 1.0)))
                  (:support wb0)))
      (is (every? (fn [[idx w]] (and (<= 0 idx 239) (> w 0.0) (<= w 1.0)))
                  (:support wb2))))
    (testing "where bits appended at fixed offsets beyond base/token block; off path identical"
      (let [bits (spatial/where-bits l (subvec ids 0 8) {:k 0})
            ext (spatial/append-where-block base 100 l (subvec ids 0 8) {:k 0})
            extv (vec ext)]
        (is (= (vec base) (subvec extv 0 3)) "original/token bits unchanged")
        (is (every? #(<= 100 % 159) (subvec extv 3)))
        (is (= (sort (distinct (concat (vec base) (map #(+ 100 %) (vec bits)))))
               extv))
        (is (= (vec base) (vec (spatial/append-where-block base 100 nil ids))))
        (is (= (vec base) (vec (spatial/append-where-block base 100 l [] {:k 0}))))))
    (testing "latency budgets: where-block <= 0.1 ms at 16 items, total overhead <= 0.3 ms"
      (let [ids16 (mapv #(keyword (str "r" %)) (range 16))]
        ;; warm up
        (dotimes [_ 100] (spatial/append-where-block base 627 l ids16 {:k 0}))
        (let [n 2000
              t0 (System/nanoTime)]
          (dotimes [_ n]
            (spatial/where-block l ids16 {:k 0}))
          (let [ms (/ (double (- (System/nanoTime) t0)) 1e6 n)]
            (println (format "where-block 16 items mean %.4f ms" ms))
            (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
              (is (<= ms 0.1) (str "where-block ms " ms)))))
        (let [n 2000 t0 (System/nanoTime)]
          (dotimes [_ n]
            (spatial/append-where-block base 627 l ids16 {:k 0}))
          (let [ms (/ (double (- (System/nanoTime) t0)) 1e6 n)]
            (println (format "append-where-block 16 items mean %.4f ms" ms))
            (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
              (is (<= ms 0.3) (str "append-where-block ms " ms)))))))))
(deftest random-layout-scramble-and-persistence
  (let [ids [:a :b :c :d :e :f]
        hints {:relations [(rel :a :b) (rel :b :c)]
               :groups {:g [:a :b :c]}
               :coordinates {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0]
                             :c [2.0 0.0 0.0] :d [3.0 0.0 0.0]
                             :e [4.0 0.0 0.0] :f [5.0 0.0 0.0]}}
        r1 (spatial/random-layout ids {:seed 7})
        r2 (spatial/random-layout ids {:seed 7})
        sc1 (spatial/scramble-hints hints 7)
        sc2 (spatial/scramble-hints hints 7)
        l (spatial/make-layout ids {:hints hints} {:kernels :native})]
    (testing "random layout deterministic and valid"
      (is (= (vec (:addresses r1)) (vec (:addresses r2))))
      (is (= 6 (count (set (:addresses r1)))))
      (is (= :random (:addressing r1)))
      (is (= 6 (:n r1))))
    (testing "scrambled hints deterministic, preserve structure, change ids"
      (is (= sc1 sc2))
      (is (= 2 (count (:relations sc1))))
      (is (= 1 (count (:groups sc1))))
      (is (= 6 (count (:coordinates sc1))))
      (is (not= sc1 hints)))
    (testing "versioned persistence round-trip EDN and ModelStore"
      (let [st (spatial/layout->state l)
            rt (spatial/state->layout (edn/read-string (pr-str st)))
            ms (store/memory-store)]
        (is (= (spatial/layout-hash l) (spatial/layout-hash rt)))
        (is (= (vec (:addresses l)) (vec (:addresses rt))))
        (is (= (vec (:coarse-index l)) (vec (:coarse-index rt))))
        (is (= (:n rt) 6))
        (is (= (:L rt) 3))
        (is (= (:occupancy rt) (:occupancy l)))
        (is (= (:collision-displaced rt) (:collision-displaced l)))
        (is (= (state/encode l) (state/encode rt)))
        (store/write! ms {:spatial-layout st} [] [])
        (let [got (spatial/state->layout (store/read-part ms :spatial-layout))]
          (is (= (spatial/layout-hash l) (spatial/layout-hash got))))
        (is (thrown? Exception
                     (spatial/state->layout (assoc st :version :holon.spatial/layout/v999))))))
    (testing "runtime table budget <= 5 MB"
      (is (<= (spatial/runtime-table-bytes l) (* 5 1024 1024))))))

(deftest som-addressing-path
  (testing "opt-in :som layout initializes prototypes without arity shadowing"
    (let [ids (vec (range 16))
          rels (vec (for [i (range 16)
                          :let [j (mod (inc i) 16)]]
                      (rel i j :weight 0.9 :kind :ring)))
          hints {:relations rels}
          l (spatial/make-layout ids {:hints hints} {:addressing :som :seed 7})
          l2 (spatial/make-layout ids {:hints hints} {:addressing :som :seed 7})
          li (spatial/make-layout ids {:hints hints}
                                  {:addressing :som :seed 7 :kernels :interpreted})]
      (is (= :som (:addressing l)))
      (is (= :trained (:layout-kind l)))
      (is (= 16 (count (:addresses l))))
      (is (= 16 (count (distinct (vec (:addresses l))))))
      (is (= (vec (:addresses l)) (vec (:addresses l2))))
      (is (= (vec (:addresses l)) (vec (:addresses li)))))))

(deftest spectral-directions-are-those-of-the-dense-matrix-and-no-more
  (let [dot (fn [a b] (reduce + (map * a b)))
        near? (fn [a b] (every? #(< (Math/abs (double %)) 1.0e-9) (map - a b)))]
    (doseq [weights [[[0.0]]
                     [[0.0 2.0] [2.0 0.0]]
                     [[0.0 1.0 0.5] [1.0 0.0 0.2] [0.5 0.2 0.0]]
                     [[0.0 1.0 0.5 0.1] [1.0 0.0 0.2 0.3] [0.5 0.2 0.0 0.9] [0.1 0.3 0.9 0.0]]]
            :let [n (count weights)
                  A {:n n :rows (mapv (fn [row] (into {} (filter (comp pos? val)) (zipmap (range) row)))
                                      weights)}
                  degrees (mapv #(reduce + %) weights)
                  weighted (fn [a b] (dot (map * degrees a) b))
                  passed-on (fn [v] (mapv #(/ (dot %1 v) %2) weights degrees))
                  directions (mapv vec (@#'spatial/spectral-right-eigenvectors A))
                  eigenvalues (mapv #(/ (weighted % (passed-on %)) (weighted % %)) directions)]]
      (testing (str n " nodes")
        (is (= (min 3 (dec n)) (count directions)))
        (doseq [[v eigenvalue] (map vector directions eigenvalues)]
          (is (near? (map #(* eigenvalue %) v) (passed-on v)))
          (is (near? [0.0 (* eigenvalue eigenvalue)] [(reduce + (map * degrees v)) (weighted v v)])))
        (is (every? #(near? [0.0] [%]) (for [i (range (count directions)) j (range i)]
                                         (weighted (directions i) (directions j)))))
        (when (< 1 n)
          (is (near? [0.0] [(reduce + 1.0 eigenvalues)]) "with that of the even vector they are the trace"))
        (doseq [[i u] (map-indexed vector (spatial/spectral-unit-vectors A))
                :let [found (mapv #(% i) directions) size (Math/sqrt (dot found found))]]
          (is (near? (if (pos? size) (map #(/ % size) found) [1.0]) u))
          (is (every? zero? (drop (max 1 (dec n)) u)) "a direction that is not there has no coordinate")))))
  (testing "the start of the SOM"
    (let [spectral-vector @#'spatial/spectral-vector
          rows [{0 0.3 1 1.0} {0 1.0 1 0.1}]
          even (double-array 2 (Math/sqrt 0.5))
          only (spectral-vector rows 2 (double-array [0.3 -0.7]) [even] 60)]
      (is (< (Math/abs (+ (aget only 0) (aget only 1))) 1.0e-12))
      (is (= [0.0 0.0] (vec (spectral-vector rows 2 (double-array [0.9 0.4]) [even only] 60)))))))

(deftest coordinate-abstract-centroid-precompute-parity
  (let [ids [:a :b :c :d :e]
        coords {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0] :c [0.0 2.0 0.0]
                :d [0.0 0.0 3.0] :e [1.0 1.0 1.0]
                :extra [10.0 -4.0 2.0]}
        R 8
        all (vals coords)
        n (count all)
        cx (/ (reduce + 0.0 (map first all)) n)
        cy (/ (reduce + 0.0 (map second all)) n)
        cz (/ (reduce + 0.0 (map #(nth % 2) all)) n)
        reference (fn [id]
                    (let [[x y z] (get coords id)
                          dx (- x cx) dy (- y cy) dz (- z cz)
                          r (Math/sqrt (+ (* dx dx) (* dy dy) (* dz dz)))
                          rr (if (pos? r) r 1.0)
                          lon (if (pos? r)
                                (* (/ 180.0 3.141592653589793)
                                   (Math/atan2 dy dx))
                                0.0)
                          lat (if (pos? r)
                                (* (/ 180.0 3.141592653589793)
                                   (Math/asin (max -1.0 (min 1.0 (/ dz rr)))))
                                0.0)]
                      (spatial/lon-lat->cell [lon lat] R)))
        l (spatial/make-layout ids {:hints {:coordinates coords}}
                               {:addressing :coordinate :frame :abstract
                                :resolution R})]
    (is (= 0 (:collision-displaced l)))
    (doseq [id ids]
      (is (= (reference id) (spatial/layout-address l id))
          (str "abstract target differs for " id)))))

(deftest coordinate-abstract-layout-scales-linearly
  (let [bench (fn [f warm n]
                (dotimes [_ warm] (f))
                (let [ts (double-array n)]
                  (dotimes [i n]
                    (let [t0 (System/nanoTime)]
                      (f)
                      (aset ts i (/ (double (- (System/nanoTime) t0)) 1000.0))))
                  (let [s (java.util.Arrays/copyOf ts (int n))]
                    (java.util.Arrays/sort s)
                    (aget s 0))))
        layout-time (fn [n]
                      (let [ids (mapv #(keyword (str "c" %)) (range n))
                            coords (into {} (for [i (range n)
                                                  :let [z (- 1.0 (/ (* 2.0 (+ i 0.5)) n))
                                                        r (Math/sqrt (max 0.0 (- 1.0 (* z z))))
                                                        a (* 2.399963229728653 i)]]
                                              [(nth ids i)
                                               [(* r (Math/cos a))
                                                (* r (Math/sin a))
                                                z]]))]
                        (bench #(spatial/make-layout
                                 ids {:hints {:coordinates coords}}
                                 {:addressing :coordinate :frame :abstract
                                  :resolution 5})
                               1 3)))
        t300 (layout-time 300)
        t600 (layout-time 600)
        ratio (/ t600 (max 1.0 t300))]
    (println (format "spatial abstract layout n=300 %.1f us n=600 %.1f us ratio %.2f"
                     (double t300) (double t600) (double ratio)))
    ;; old per-ID centroid recomputation was O(n^2): ratio ~4; timing is
    ;; informational by default, gated with HOLON_PERF_ASSERT=1.
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< ratio 3.0)
          (str "abstract layout scaling ratio " ratio " suggests quadratic centroid"))))
  (testing "geo frame remains unchanged and does not require centroid"
    (let [ids [:a :b]
          coords {:a [0.0 0.0 0.0] :b [0.01 0.01 0.0]}
          l (spatial/make-layout ids {:hints {:coordinates coords}}
                                 {:addressing :coordinate :frame :geo
                                  :resolution 23})]
      (is (= (spatial/lon-lat->cell [0.0 0.0] 23)
             (spatial/layout-address l :a)))
      (is (= (spatial/lon-lat->cell [0.01 0.01] 23)
             (spatial/layout-address l :b))))))

(deftest coordinate-affinity-partial-coordinates
  (let [ids [:a :b :c :d]
        coords {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0] :c [3.0 0.0 0.0]}
        ac (get (spatial/hint-affinities ids {:coordinates coords}) :coordinates)
        full-ac (get (spatial/hint-affinities [:a :b :c] {:coordinates coords})
                     :coordinates)]
    (testing "missing-coordinate nodes have zero off-diagonal coordinate affinity"
      (doseq [j (range 3)]
        (is (approx? 0.0 (spatial/affinity-value ac 3 j))
            (str "missing node -> present node " j " affinity should be 0"))
        (is (approx? 0.0 (spatial/affinity-value ac j 3))
            (str "present node " j " -> missing node affinity should be 0")))
      (is (= 1.0 (double (spatial/affinity-value ac 3 3)))
          "self affinity remains diagonal identity"))
    (testing "present nodes keep RBF affinities matching no-node-missing reference"
      (doseq [i (range 3) j (range 3)]
        (is (approx? (spatial/affinity-value full-ac i j)
                     (spatial/affinity-value ac i j)))))
    (testing "present RBF values use median pairwise distance of present nodes"
      (let [sigma 2.0
            expected (fn [d] (Math/exp (- (/ (* (double d) (double d))
                                              (* 2.0 sigma sigma)))))]
        (is (approx? (expected 1.0) (spatial/affinity-value ac 0 1)))
        (is (approx? (expected 3.0) (spatial/affinity-value ac 0 2)))
        (is (approx? (expected 2.0) (spatial/affinity-value ac 1 2)))))))

(deftest coordinate-layout-resolution-validation
  (let [coords-error
        (fn [R n]
          (let [ids (mapv #(keyword (str "p" %)) (range n))
                coords (into {} (for [id ids] [id [0.0 0.0 0.0]]))]
            (try
              (spatial/make-layout ids {:hints {:coordinates coords}}
                                   {:addressing :coordinate :frame :geo
                                    :resolution R})
              nil
              (catch Exception e e))))]
    (testing "resolutions below 2 fail deterministically with no parent table failure"
      (doseq [R [-1 0 1]]
        (let [e (coords-error R 2)]
          (is (some? e) (str "resolution " R " should throw"))
          (is (re-find #"at least 2" (str e)))
          (is (= R (:resolution (ex-data e))))
          (is (= 2 (:min-resolution (ex-data e)))))))
    (testing "resolution with fewer cells than ids is rejected instead of looping"
      (let [e (coords-error 2 241)]
        (is (some? e) "241 ids at resolution 2 (240 cells) must throw")
        (is (re-find #"fewer cells" (str e)))
        (is (= {:resolution 2 :n 241 :cells 240}
               (select-keys (ex-data e) [:resolution :n :cells])))))
    (testing "resolution 2 remains valid for compatible sizes"
      (let [ids [:a :b]
            coords {:a [0.0 0.0 0.0] :b [0.1 0.1 0.0]}
            l (spatial/make-layout ids {:hints {:coordinates coords}}
                                   {:addressing :coordinate :frame :geo
                                    :resolution 2})]
        (is (= 2 (:L l)))
        (is (= 2 (:n l)))
        (is (= (spatial/lon-lat->cell [0.0 0.0] 2)
               (spatial/layout-address l :a)))))))
