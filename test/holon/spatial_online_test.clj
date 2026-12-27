(ns holon.spatial-online-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [dodeca.utils.unsigned :as u]
            [holon.rng :as rng]
            [holon.spatial :as spatial]
            [holon.spatial.online :as online]))

(defn- approx?
  ([a b] (approx? a b 1e-9))
  ([a b tol] (< (Math/abs (- (double a) (double b))) (double tol))))

(defn- canonical-pair [a b]
  (if (neg? (compare (pr-str a) (pr-str b))) [a b] [b a]))

(defn- unit-length [v]
  (Math/sqrt (reduce + 0.0 (map (fn [x] (* (double x) (double x))) v))))

(defn- norm [v]
  (let [l (unit-length v)]
    (if (> l 1.0e-12)
      (mapv #(/ (double %) l) v)
      [1.0 0.0 0.0])))

(defn- cell-center-unit [cell]
  (let [[lon lat] (spatial/cell->lon-lat cell)
        lonr (Math/toRadians (double lon))
        latr (Math/toRadians (double lat))]
    [(* (Math/cos latr) (Math/cos lonr))
     (* (Math/cos latr) (Math/sin lonr))
     (Math/sin latr)]))

(defn- pick-cells []
  (let [c0 (long (first (spatial/all-cells 3)))
        n0 (vec (spatial/cell-neighbors c0))
        c1 (long (first n0))
        n1 (vec (spatial/cell-neighbors c1))
        n0set (set n0)
        c2 (long (first (remove #(or (= (long %) c0)
                                      (contains? n0set (long %))
                                      (= (long %) c1))
                                  n1)))]
    [c0 c1 c2]))

(defn- feature [state id] (online/feature-state state id))
(defn- pos [state id] (:u (feature state id)))

(deftest constants-and-map-construction
  (is (= :holon.spatial.online/v1 online/layout-version))
  (is (= 20261219 online/seed))
  (is (= 20261219 online/birth-seed))
  (is (= 20261220 online/rep-seed))
  (is (= 0.05 online/eta0))
  (is (= 32 online/kappa))
  (is (= 8 online/temporal-window))
  (is (= 100 online/hint-sweep-interval))
  (is (= 8 online/repulsion-samples))
  (is (= 0.5 online/repulsion-cos-threshold))
  (is (= 0.005 online/repulsion-eta))
  (is (= 0.05 online/jitter-sigma))
  (is (= 8 online/affinity-degree-cap))
  (is (= 500 online/sleep-interval))
  (is (= 0.25 online/lambda-sleep))
  (let [m (online/make-map {:n-max 20})
        cp (online/snapshot m)]
    (is (= online/layout-version (:version cp)))
    (is (= 20 (:n-max cp)))
    (is (= 3 (:L cp)))
    (is (= 0 (:address-epoch cp)))
    (is (= 0 (:stream-event-count cp)))
    (is (= 0 (:consolidations cp)))
    (is (= [] (online/tracked-ids m)))
    (is (empty? (:features cp)))))

(deftest deterministic-pair-events-order-and-weights
  (testing "within-step pairs dt=0 weight 1, sorted canonical"
    (let [evs (online/pair-events [] #{:b :a})]
      (is (= 1 (count evs)))
      (is (= {:a :a :b :b :w 1.0 :dt 0} (first evs)))))
  (testing "chronological window dt ascending with dt=1 weight 2"
    (let [evs (online/pair-events [[:c] [:b]] [:a])]
      (is (= 2 (count evs)))
      (is (= {:a :a :b :b :w 2.0 :dt 1} (nth evs 0)))
      (is (= {:a :a :b :c :w 1.0 :dt 2} (nth evs 1)))))
  (testing "duplicate unordered pair within a dt batch is emitted once"
    (let [evs (online/pair-events [[:a :b]] [:a :b])]
      (is (= 2 (count evs)))
      (is (= [1.0 2.0] (mapv :w evs)))
      (is (= [0 1] (mapv :dt evs)))
      (is (every? #(and (= :a (:a %)) (= :b (:b %))) evs))))
  (testing "self pairs skipped"
    (is (empty? (online/pair-events [[:a]] [:a])))
    (is (empty? (online/pair-events [] [:a])))
    (let [evs (online/pair-events [[:a]] [:a :b])]
      (is (= 2 (count evs)))
      (is (= [1.0 2.0] (mapv :w evs)))
      (is (= [0 1] (mapv :dt evs))))))

(deftest attraction-eta-decay-and-symmetric-normalization
  (is (approx? 0.05 (online/eta 0)))
  (is (approx? (/ 0.05 (+ 1.0 (/ 1.0 32.0))) (online/eta 1)))
  (is (approx? 0.025 (online/eta 32)))
  (let [ua [1.0 0.0 0.0]
        ub [0.0 1.0 0.0]
        ka 1
        kb 3
        w 2.0
        r (online/attract-vectors ua ub ka kb w)
        aa (* (online/eta ka) w)
        ab (* (online/eta kb) w)
        ua* (norm (mapv (fn [x y] (+ (double x) (* aa (- (double y) (double x))))) ua ub))
        ub* (norm (mapv (fn [x y] (+ (double x) (* ab (- (double y) (double x))))) ub ua))]
    (is (= 2 (:ka r)))
    (is (= 4 (:kb r)))
    (is (approx? 1.0 (unit-length (:ua r))))
    (is (approx? 1.0 (unit-length (:ub r))))
    (is (every? true? (map #(approx? %1 %2) (:ua r) ua*)))
    (is (every? true? (map #(approx? %1 %2) (:ub r) ub*)))
    (testing "zero norm retains old vector"
      (let [z (online/attract-vectors [1.0 0.0 0.0] [-1.0 0.0 0.0] 0 0 10.0)]
        (is (= [1.0 0.0 0.0] (:ua z)))
        (is (= [-1.0 0.0 0.0] (:ub z)))))))

(deftest step-attraction-updates-simultaneously-and-increments-k
  (let [m0 (online/make-map
            {:n-max 4
             :eta-rep 0.0
             :initial-features
             {:a {:u [1.0 0.0 0.0] :k 1}
              :b {:u [0.0 1.0 0.0] :k 3}}})
        m1 (online/step m0 [:b])
        before (online/snapshot m1)
        ua (:u (get-in before [:features :a]))
        ub (:u (get-in before [:features :b]))
        r (online/attract-vectors ua ub 1 3 2.0)
        m2 (online/step m1 [:a])
        after (online/snapshot m2)]
    (is (= 2 (:stream-event-count after)))
    (is (= 2 (get-in after [:features :a :k])))
    (is (= 4 (get-in after [:features :b :k])))
    (is (every? true? (map (fn [x y] (approx? x y 1e-8))
                           (get-in after [:features :a :u]) (:ua r))))
    (is (every? true? (map (fn [x y] (approx? x y 1e-8))
                           (get-in after [:features :b :u]) (:ub r))))))

(deftest hint-events-order-weights-and-coordinate-anchors
  (let [hints {:relations [{:a :a :b :b :weight 1.0 :kind :x}
                           {:a :b :b :c :weight 0.5 :kind :x}]
               :groups {:g [:a :b :c]}
               :hierarchy {:root [:a :b] :b [:c]}}
        evs (online/hint-events [:a :b :c] hints)]
    (is (= [:relations :relations :groups :groups :groups
            :hierarchy :hierarchy :hierarchy]
           (mapv :source evs)))
    (is (= [[:a :b] [:b :c]]
           (vec (take 2 (map (fn [e] [(:a e) (:b e)]) evs)))))
    (is (approx? 1.0 (:w (nth evs 0))))
    (is (approx? 0.5 (:w (nth evs 1))))
    (is (every? #(approx? 0.5 (:w %)) (subvec evs 2 5)))
    (let [hier (subvec evs 5)
          wmap (into {} (map (fn [e] [[(:a e) (:b e)] (:w e)]) hier))]
      (is (= [[:a :b] [:a :c] [:b :c]]
             (mapv (fn [e] [(:a e) (:b e)]) hier)))
      (is (approx? 2.0 (/ (get wmap [:a :b]) (get wmap [:a :c])) 1e-9)
          "hierarchy S1 affinity ratio 0.5 / 0.25 = 2")
      (is (approx? 0.25 (get wmap [:a :b])))
      (is (approx? 0.375 (get wmap [:b :c])))
      (is (every? #(> (:w %) 0.0) hier))))
  (testing "coordinate clamping mapping is centroid/max-radius normalized"
    (let [coords {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0] :c [0.0 1.0 1.0]}
          m (online/make-map {:n-max 4 :hints {:coordinates coords}})
          m1 (online/step m [:a])
          m2 (online/step m1 [:b])
          m3 (online/step m2 [:c])
          pa (norm [-1.0 -1.0 -1.0])
          pb (norm [2.0 -1.0 -1.0])
          pc (norm [-1.0 2.0 2.0])]
      (is (= [:a :b :c] (online/tracked-ids m3)))
      (is (every? true? (map #(approx? %1 %2 1e-9) (pos m3 :a) pa)))
      (is (every? true? (map #(approx? %1 %2 1e-9) (pos m3 :b) pb)))
      (is (every? true? (map #(approx? %1 %2 1e-9) (pos m3 :c) pc)))
      (is (true? (:anchor? (feature m3 :a))))
      (testing "anchors never move under attraction or hint sweeps"
        (let [m4 (online/change-hints
                  m3 {:coordinates coords
                      :relations [{:a :a :b :b :weight 1.0 :kind :x}
                                  {:a :c :b :b :weight 1.0 :kind :x}]})]
          (is (every? true? (map #(approx? %1 %2 1e-12) (pos m4 :a) pa)))
          (is (every? true? (map #(approx? %1 %2 1e-12) (pos m4 :c) pc)))
          (is (> (:k (feature m4 :b)) (:k (feature m3 :b))))))))
  (testing "hint sweep updates positions and k, not stream-event count"
    (let [m0 (online/make-map
              {:n-max 4 :eta-rep 0.0
               :initial-features
               {:a {:u [1.0 0.0 0.0] :k 1}
                :b {:u [0.0 1.0 0.0] :k 1}}})
          m1 (online/change-hints m0 {:relations
                                      [{:a :a :b :b :weight 1.0 :kind :x}]})
          cp (online/snapshot m1)]
      (is (= 0 (:stream-event-count cp)))
      (is (= 2 (get-in cp [:features :a :k])))
      (is (= 2 (get-in cp [:features :b :k])))
      (is (not= (get-in cp [:features :a :u]) [1.0 0.0 0.0])))))

(deftest birth-centroid-jitter-and-anchor-rules
  (testing "first birth uses jitter from seed, k=1, version 0, deterministic"
    (let [m1 (online/make-map {:n-max 4})
          m2 (online/step m1 [:a])
          m3 (online/step (online/make-map {:n-max 4}) [:a])
          cp2 (online/snapshot m2)
          cp3 (online/snapshot m3)]
      (is (= cp2 cp3))
      (is (approx? 1.0 (unit-length (get-in cp2 [:features :a :u]))))
      (is (= 1 (get-in cp2 [:features :a :k])))
      (is (= 0 (get-in cp2 [:features :a :version])))
      (is (= 1 (get-in cp2 [:features :a :birth-event])))
      (is (false? (get-in cp2 [:features :a :anchor?])))
      (is (= 0 (:address-epoch cp2)) "birth alone does not bump epoch")
      (is (= 0 (:address-change-count cp2)))))
  (testing "second birth uses centroid of active context plus seeded jitter"
    (let [m1 (online/step (online/make-map {:n-max 4}) [:a])
          ua (pos m1 :a)
          m2 (online/step m1 [:b])
          ub (pos m2 :b)
          cp2 (online/snapshot m2)]
      (let [dot (reduce + 0.0 (map (fn [x y] (* (double x) (double y))) ua ub))]
        (is (> dot 0.90)))
      (is (= 2 (get-in cp2 [:features :b :birth-event])))
      (is (= 2 (get-in cp2 [:features :b :k]))
          "birth k=1 then dt=1 pair event increments to 2")
      (is (not= (get-in cp2 [:features :a :addr])
                (get-in cp2 [:features :b :addr])))))
  (testing "coordinate-hinted feature birth is clamped anchor, no leakage"
    (let [coords {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0]}
          m1 (online/step (online/make-map {:n-max 4 :hints {:coordinates coords}}) [:a])
          m2 (online/step m1 [:b])]
      (is (true? (:anchor? (feature m1 :a))))
      (is (true? (:anchor? (feature m2 :b))))
      (is (not= (pos m2 :a) (pos m2 :b))))))

(deftest repulsion-law-sampling-seed-threshold-and-skips
  (testing "pure repulsion update matches symmetric normalized formula"
    (let [ux [1.0 0.0 0.0]
          uy [0.6 0.8 0.0]
          eta 0.005
          rx (norm (mapv (fn [a b] (+ (double a) (* eta (- (double a) (double b))))) ux uy))
          ry (norm (mapv (fn [a b] (+ (double a) (* eta (- (double a) (double b))))) uy ux))
          r (online/repel-update ux uy eta)]
      (is (approx? 1.0 (unit-length (:ux r))))
      (is (approx? 1.0 (unit-length (:uy r))))
      (is (every? true? (map #(approx? %1 %2) (:ux r) rx)))
      (is (every? true? (map #(approx? %1 %2) (:uy r) ry)))))
  (testing "8 samples applied sequentially, deterministic, near pair only"
    (let [ua [1.0 0.0 0.0]
          ub [(/ 3.0 5.0) (/ 4.0 5.0) 0.0]
          m (online/make-map
             {:n-max 4 :eta-rep 0.005
              :initial-features {:a {:u ua} :b {:u ub}}})
          m1 (online/apply-repulsion m)
          m2 (online/apply-repulsion m)
          cp1 (online/snapshot m1)
          cp2 (online/snapshot m2)
          expected (reduce (fn [[x y] _]
                             (let [r (online/repel-update x y 0.005)]
                               [(:ux r) (:uy r)]))
                           [ua ub] (range 8))]
      (is (= cp1 cp2) "seeded repulsion deterministic")
      (is (not= (:rep-rng-state cp1) (:rep-rng-state (online/snapshot m))))
      (is (every? true? (map #(approx? %1 %2 1e-8)
                             (get-in cp1 [:features :a :u]) (first expected))))
      (is (every? true? (map #(approx? %1 %2 1e-8)
                             (get-in cp1 [:features :b :u]) (second expected))))
      (is (= 1 (get-in cp1 [:features :a :k])) "repulsion does not change k")))
  (testing "threshold is strict cosine > 0.5"
    (let [ua [1.0 0.0 0.0]
          ub [0.5 (Math/sqrt 0.75) 0.0]
          m (online/make-map
             {:n-max 4 :eta-rep 0.005
              :initial-features {:a {:u ua} :b {:u ub}}})
          cp (online/snapshot (online/apply-repulsion m))]
      (is (== 0.5 (reduce + 0.0 (map (fn [x y] (* (double x) (double y)))
                                    ua ub))))
      (is (= (get-in cp [:features :a :u]) ua))
      (is (= (get-in cp [:features :b :u]) ub))))
  (testing "related, same-group, same-tree, and anchor pairs are skipped"
    (doseq [[label hints]
            [[:relation {:relations [{:a :a :b :b :weight 1.0 :kind :x}]}]
             [:group {:groups {:g [:a :b]}}]
             [:hierarchy {:hierarchy {:root [:a :b]}}]
             [:anchor {}]]]
      (let [feats (cond-> {:a {:u [1.0 0.0 0.0]} :b {:u [1.0 0.0 0.0]}}
                    (= label :anchor) (assoc :a {:u [1.0 0.0 0.0] :anchor? true}))
            m (online/make-map
               {:n-max 4 :eta-rep 0.005 :hints hints :initial-features feats})
            cp (online/snapshot (online/apply-repulsion m))
            expected-reason (case label :relation :relation
                              :group :group :hierarchy :hierarchy :anchor :anchor)]
        (is (= (get-in cp [:features :a :u]) [1.0 0.0 0.0]) (str label))
        (is (= (get-in cp [:features :b :u]) [1.0 0.0 0.0]) (str label))
        (is (= expected-reason (online/repulsion-skip-reason m :a :b))
            (str label))))))

(deftest hysteresis-epoch-version-atomic-commit-and-unique-address
  (let [[c0 c1 c2] (pick-cells)
        c3 (long (first (filter (fn [c]
                                  (let [c (long c)
                                        u (cell-center-unit c)]
                                    (and (not= c c0) (not= c c1) (not= c c2)
                                         (>= (spatial/hop-distance c0 c) 2)
                                         (>= (spatial/hop-distance c1 c) 2)
                                         (= c (online/raw-cell 3 u)))))
                                (spatial/all-cells 3))))
        u0 (cell-center-unit c0)
        u1 (cell-center-unit c1)
        u2 (cell-center-unit c2)
        u3 (cell-center-unit c3)]
    (is (= c0 (online/raw-cell 3 u0)))
    (is (= c1 (online/raw-cell 3 u1)))
    (is (= c2 (online/raw-cell 3 u2)))
    (is (= 1 (spatial/hop-distance c0 c1)))
    (is (>= (spatial/hop-distance c0 c2) 2))
    (testing "1-hop raw change retains address with margin 1"
      (let [m (online/make-map
               {:n-max 4 :hysteresis-margin 1
                :initial-features {:a {:u u1 :addr c0}}})
            m1 (online/commit-addresses m [:a] {:reason :step})
            cp (online/snapshot m1)]
        (is (= c0 (get-in cp [:features :a :addr])))
        (is (= 0 (get-in cp [:features :a :version])))
        (is (= 0 (:address-epoch cp)))
        (is (= 0 (:address-change-count cp)))))
    (testing ">=2-hop raw change re-addresses, bumps version/epoch/count"
      (let [m (online/make-map
               {:n-max 4 :hysteresis-margin 1
                :initial-features {:a {:u u2 :addr c0}}})
            m1 (online/commit-addresses m [:a] {:reason :step})
            cp (online/snapshot m1)
            old-cp (online/snapshot m)]
        (is (= c2 (get-in cp [:features :a :addr])))
        (is (= 1 (get-in cp [:features :a :version])))
        (is (= 1 (:address-epoch cp)))
        (is (= 1 (:address-change-count cp)))
        (is (= c0 (get-in old-cp [:features :a :addr]))
            "old state unchanged by commit")
        (let [ch (peek (:address-changes cp))]
          (is (= {:epoch 1 :id :a :old c0 :new c2 :version 1 :reason :step} ch)))))
    (testing "margin 0 re-addresses on any raw cell change"
      (let [m (online/make-map
               {:n-max 4 :hysteresis-margin 0
                :initial-features {:a {:u u1 :addr c0}}})
            cp (online/snapshot (online/commit-addresses m [:a] {:reason :step}))]
        (is (= c1 (get-in cp [:features :a :addr])))
        (is (= 1 (:address-epoch cp)))
        (is (= 1 (get-in cp [:features :a :version])))))
    (testing "force re-address (anchor hint change) overrides 1-hop retention"
      (let [m (online/make-map
               {:n-max 4 :hysteresis-margin 1
                :initial-features {:a {:u u1 :addr c0}}})
            cp (online/snapshot
                (online/commit-addresses m [:a] {:reason :hint :force #{:a}}))]
        (is (= c1 (get-in cp [:features :a :addr])))
        (is (= 1 (get-in cp [:features :a :version])))))
    (testing "atomic multi-feature changes share one epoch increment"
      (let [m (online/make-map
               {:n-max 4
                :initial-features {:a {:u u2 :addr c0}
                                   :b {:u u3 :addr c1}}})
            cp (online/snapshot
                (online/commit-addresses m [:a :b] {:reason :step}))]
        (is (= 1 (:address-epoch cp)))
        (is (= 1 (get-in cp [:features :a :version])))
        (is (= 1 (get-in cp [:features :b :version])))
        (is (= 2 (:address-change-count cp)))
        (is (= 2 (count (:address-changes cp))))
        (is (= [1 1] (mapv :epoch (:address-changes cp))))
        (let [aa (get-in cp [:features :a :addr])
              ab (get-in cp [:features :b :addr])]
          (is (not= aa ab) "addresses unique after atomic commit")
          (is (= c2 aa) "first sorted id takes free raw target")
          (is (= c3 ab) "second id takes its own free raw target"))))
    (testing "no-op commit does not increment epoch"
      (let [m (online/make-map
               {:n-max 4 :hysteresis-margin 1
                :initial-features {:a {:u u0 :addr c0}}})
            cp (online/snapshot (online/commit-addresses m [:a] {:reason :step}))]
        (is (= 0 (:address-epoch cp)))
        (is (= 0 (:address-change-count cp)))))))

(deftest capped-top-eight-affinity-accumulator-eviction
  (let [a0 (reduce (fn [aff p]
                     (online/add-affinity aff :a p (double (inc p)) ))
                   {} (range 8))
        deg (fn [aff id] (count (get aff id {})))]
    (is (= 8 (deg a0 :a)))
    (is (= 1 (deg a0 0)))
    (testing "9th heavier edge evicts smallest weight incident edge"
      (let [a1 (online/add-affinity a0 :a :p9 100.0)]
        (is (= 8 (deg a1 :a)))
        (is (contains? (get a1 :a) :p9))
        (is (not (contains? (get a1 :a) 0)))
        (is (not (contains? (get a1 0 {}) :a))
            "evicted edge removed from both endpoints")))
    (testing "tie evicts lexicographically largest partner id"
      (let [base {:a {:p1 1.0 :p2 2.0 :p3 3.0 :p4 4.0
                      :p5 5.0 :p6 6.0 :p7 7.0 :p8 8.0}}
            aff1 (online/add-affinity base :a :p9 1.0)]
        (is (= 8 (count (get aff1 :a))))
        (is (contains? (get aff1 :a) :p1))
        (is (not (contains? (get aff1 :a) :p9)))
        (is (not (contains? (get aff1 :p9 {}) :a)))
        (let [aff2 (online/add-affinity base :a :p0 1.0)]
          (is (= 8 (count (get aff2 :a))))
          (is (contains? (get aff2 :a) :p0))
          (is (not (contains? (get aff2 :a) :p1))
              "tie p0/p1 evicts lexicographically largest partner p1"))))
    (testing "edge addition updates both endpoints symmetrically"
      (let [aff (online/add-affinity {} :a :b 2.5)]
        (is (= 2.5 (get-in aff [:a :b])))
        (is (= 2.5 (get-in aff [:b :a])))))))

(deftest sleep-consolidation-blend-anchor-and-trigger
  (is (false? (online/sleep-scheduled? 499 false)))
  (is (true? (online/sleep-scheduled? 500 false)))
  (is (true? (online/sleep-scheduled? 1000 false)))
  (is (true? (online/sleep-scheduled? 1500 false)))
  (is (true? (online/sleep-scheduled? 2000 false)))
  (is (false? (online/sleep-scheduled? 0 false)))
  (is (true? (online/sleep-scheduled? 123 true)))
  (let [hints {:relations [{:a :a :b :b :weight 1.0 :kind :x}
                           {:a :b :b :c :weight 1.0 :kind :x}
                           {:a :c :b :d :weight 1.0 :kind :x}]
               :coordinates {:d [1.0 0.0 0.0]}}
        m0 (online/make-map
            {:n-max 8 :hints hints :eta-rep 0.0
             :initial-features
             {:a {:u [1.0 0.0 0.0] :k 2}
              :b {:u [0.0 1.0 0.0] :k 5}
              :c {:u [0.0 0.0 1.0] :k 7}
              :d {:u [0.0 1.0 0.0] :k 3 :anchor? true}}})
        m1 (online/change-hints m0 hints)
        cp0 (online/snapshot m1)
        target (:positions (online/batch-layout m1 {:include-coordinates? false}))
        ids (online/tracked-ids m1)
        aligned (#'online/align-targets m1 ids target)
        m2 (online/consolidate m1)
        cp1 (online/snapshot m2)]
    (is (= 1 (:consolidations cp1)))
    (is (= (:stream-event-count cp0) (:stream-event-count cp1))
        "sleep is not a stream event")
    (is (= (get-in cp0 [:features :d :u]) (get-in cp1 [:features :d :u]))
        "clamped anchor unchanged by sleep")
    (is (= (mapv #(get-in cp0 [:features % :k]) [:a :b :c :d])
           (mapv #(get-in cp1 [:features % :k]) [:a :b :c :d]))
        "sleep does not change k")
    (doseq [id [:a :b :c]]
      (let [old (get-in cp0 [:features id :u])
            tgt (get aligned id)
            exp (norm (mapv (fn [o t]
                              (+ (* (- 1.0 online/lambda-sleep) (double o))
                                 (* online/lambda-sleep (double t))))
                            old tgt))
            got (get-in cp1 [:features id :u])]
        (is (every? true? (map #(approx? %1 %2 1e-8) got exp))
            (str "sleep blend mismatch for " id))))
    (is (every? #(approx? 1.0 (unit-length (get-in cp1 [:features % :u])))
                [:a :b :c :d]))
    (is (= cp1 (online/snapshot (online/consolidate m1)))
        "sleep deterministic repeated"))
  (testing "anchor-only sleep increments consolidation count but no epoch"
    (let [m (online/make-map
             {:n-max 4 :hints {:coordinates {:a [0.0 0.0 0.0] :b [1.0 0.0 0.0]}}
              :initial-features {:a {:u [1.0 0.0 0.0] :anchor? true}
                                 :b {:u [0.0 1.0 0.0] :anchor? true}}})
          cp (online/snapshot (online/consolidate m))]
      (is (= 1 (:consolidations cp)))
      (is (= 0 (:address-epoch cp))))))

(deftest persistence-checkpoint-restore-exact-and-version-errors
  (let [hints {:relations [{:a :a :b :b :weight 1.0 :kind :x}
                           {:a :b :b :c :weight 0.5 :kind :x}]
               :coordinates {:c [0.0 0.0 0.0] :d [1.0 1.0 1.0]}}
        m (online/make-map {:n-max 8 :hints hints})
        m (reduce online/step m [[:a] [:b] [:c] [:d] [:a :b] [:b :c] [:a :c] [:d]])
        m (online/change-hints
            m {:relations [{:a :a :b :b :weight 1.0 :kind :x}
                           {:a :b :b :d :weight 1.0 :kind :x}]
               :coordinates {:c [0.0 0.0 0.0] :d [0.5 1.0 1.0]}})
        cp (online/snapshot m)
        cp-edn (edn/read-string (pr-str cp))
        m-restored (online/restore cp-edn)
        cp-r (online/snapshot m-restored)]
    (is (= cp cp-r) "snapshot restores exactly")
    (is (= (:birth-rng-state cp) (:birth-rng-state cp-r)))
    (is (= (:rep-rng-state cp) (:rep-rng-state cp-r)))
    (let [tail [[:a] [:b] [:a :c] [:d] [:c]]
          cont (reduce online/step m tail)
          cont-restored (reduce online/step m-restored tail)
          cont-cp (online/snapshot cont)
          cont-r-cp (online/snapshot cont-restored)]
      (is (= cont-cp cont-r-cp)
          "continued run bit-identical after restore"))
    (let [cont (online/snapshot (reduce online/step m [[:a] [:b]]))
          cont-sleep (online/snapshot
                      (online/consolidate
                       (reduce online/step m-restored [[:a] [:b]])))]
      (is (= cont-sleep (online/snapshot (online/consolidate
                                          (reduce online/step m [[:a] [:b]]))))))
    (testing "version and epoch mismatch errors deterministically"
      (is (thrown? Exception
                   (online/restore (assoc cp :version :holon.spatial.online/v999))))
      (is (thrown? Exception
                   (online/restore cp {:expected-epoch 12345})))
      (is (thrown? Exception
                   (online/restore (assoc cp :layout-version :bad)))))))

(deftest determinism-repeated-runs-and-hint-order-independence
  (let [hints1 {:relations [{:a :a :b :b :weight 1.0 :kind :x}
                            {:a :b :b :c :weight 0.5 :kind :x}]
                :groups {:g1 [:a :b] :g2 [:b :c]}}
        hints2 {:groups {:g2 [:b :c] :g1 [:a :b]}
                :relations [{:a :b :b :c :weight 0.5 :kind :x}
                            {:a :a :b :b :weight 1.0 :kind :x}]}
        stream [[:a] [:b] [:c] [:a :b] [:c] [:b] [:a :c] [:d] [:d] [:a]]
        run (fn [hints]
              (reduce online/step
                      (online/make-map {:n-max 8 :hints hints})
                      stream))
        cp1 (online/snapshot (run hints1))
        cp2 (online/snapshot (run hints1))
        cp3 (online/snapshot (run hints2))]
    (is (= cp1 cp2) "repeated runs bit-identical")
    (is (= cp1 cp3) "hint map/relation order does not affect outcome")))

(deftest churn-and-persistence-metrics
  (let [cp (online/snapshot (online/make-map {:n-max 4}))
        cp2 (assoc cp :stream-event-count 1000 :address-change-count 25)
        m (online/restore cp2)]
    (is (approx? 25.0 (online/churn-per-1000 m)))
    (is (approx? 0.0 (online/churn-per-1000 (online/make-map {:n-max 4})))))
  (testing "births excluded and hint/sleep changes counted"
    (let [m (online/make-map {:n-max 4})
          m1 (online/step m [:a])]
      (is (= 0 (:address-change-count (online/snapshot m1))))
      (is (= 1.0 (online/address-persistence m1))))))

(deftest latency-singleton-stream-and-linear-memory
  (testing "singleton E6-like stream step target <=0.1ms mean/median"
    (let [ids (vec (map #(keyword (str "r" %)) (range 32)))
          hints {:relations
                 (vec (for [i (range 32)]
                        {:a (nth ids i)
                         :b (nth ids (mod (inc i) 32))
                         :weight 1.0 :kind :ring}))}
          walk (vec (map #(nth ids (mod % 32)) (range 32)))
          tokens (vec (take 1200 (cycle walk)))
          steps (subvec tokens 101 1101)
          m (reduce online/step (online/make-map {:n-max 32 :hints hints})
                    (map vector (take 100 tokens)))
          times (double-array (count steps))]
      (loop [s m i 0]
        (if (< i (count steps))
          (let [t0 (System/nanoTime)
                s2 (online/step s [(nth steps i)])
                dt (/ (double (- (System/nanoTime) t0)) 1e6)]
            (aset times i dt)
            (recur s2 (inc i)))
          nil))
      (let [sv (vec (sort (map #(aget times %) (range (count times)))))
            n (count sv)
            mean (/ (reduce + 0.0 sv) (double n))
            median (if (odd? n)
                     (nth sv (quot n 2))
                     (* 0.5 (+ (nth sv (dec (quot n 2)))
                               (nth sv (quot n 2)))))]
        (println (format "online singleton stream step mean %.4f ms median %.4f ms"
                         mean median))
        ;; wall-clock budgets are load-sensitive; keep the measurement visible
        ;; and gate the hard assertions under HOLON_PERF_ASSERT=1.
        (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
          (is (<= mean 0.1) (str "mean step ms " mean " exceeds 0.1 ms target"))
          (is (<= median 0.1)
              (str "median step ms " median " exceeds 0.1 ms target"))))))
  (testing "state is O(n) with capped degree-8 accumulator and no M^2 tables"
    (let [mk-feats (fn [n]
                     (into {}
                           (for [i (range n)]
                             [(keyword (str "f" i))
                              {:u (norm [(Math/cos (double i)) (Math/sin (double i))
                                         (* 0.2 (double i))])
                               :k 1}])))
          m16 (online/make-map {:n-max 32 :initial-features (mk-feats 16)})
          m32 (online/make-map {:n-max 32 :initial-features (mk-feats 32)})
          cp16 (online/snapshot m16)
          cp32 (online/snapshot m32)
          size16 (count (pr-str cp16))
          size32 (count (pr-str cp32))
          sn (online/snapshot
              (reduce online/step m16 [[:f0 :f1 :f2] [:f3 :f4] [:f0 :f5]]))]
      (is (< size32 (* 3 size16)) "state size scales linearly with n")
      (is (not-any? #(re-find #"(?i)hop.*table|table.*hop|distance.*matrix"
                              (str %))
                    (keys sn)))
      (is (<= (reduce + 0 (map count (vals (:affinity sn))))
              (* 8 (count (online/tracked-ids
                           (online/restore sn)))))
          "accumulator edges <= 8n"))))

(deftest native-repulsion-equals-reference-and-caps-are-inside-cells
  (testing "native repulsion matches Clojure reference bit-for-bit"
    (let [ids (vec (map #(keyword (str "v" %)) (range 8)))
          hints {:relations
                 (vec (for [i (range 8)]
                        {:a (nth ids i)
                         :b (nth ids (mod (inc i) 8))
                         :weight 1.0 :kind :r}))}
          m (reduce online/step
                    (online/make-map {:n-max 8 :hints hints})
                    (map vector ids))
          w1 (#'online/clone-state m)
          w2 (#'online/clone-state m)
          [s1 moved1] (#'online/repulsion-work-clj! w1)
          [s2 moved2] (#'online/repulsion-work! w2)]
      (is (= (online/snapshot s1) (online/snapshot s2)))
      (is (= moved1 moved2))))
  (testing "accepted caps always quantize to their cell"
    (let [tbl (spatial/resolution-table 3)
          sc (#'online/get-assign-scratch tbl)
          starts ^ints (:cap-start sc)
          counts ^ints (:cap-count sc)
          cx ^doubles (:cap-x sc)
          cy ^doubles (:cap-y sc)
          cz ^doubles (:cap-z sc)
          cells ^longs (:cells sc)]
      (dotimes [ci 960]
        (when (pos? (long (aget counts ci)))
          (let [p (long (aget starts ci))
                ux (aget cx p) uy (aget cy p) uz (aget cz p)
                lon (* (/ 180.0 3.141592653589793) (Math/atan2 uy ux))
                lat (* (/ 180.0 3.141592653589793) (Math/asin (max -1.0 (min 1.0 uz))))
                cell (long (spatial/lon-lat->cell [lon lat] 3))]
            (is (true? (#'online/cell-in-caps? sc ci ux uy uz)))
            (is (= (aget cells ci) cell))))))))

(deftest ids-that-are-one-now-have-one-place
  (let [full (reduce online/step (online/make-map {:n-max 4}) [[:a] [:b] [:c] [:d] [:b] [:a :b]])
        before (online/snapshot full)
        as (fn [names m] (online/rename-ids m #(get names % %)))
        place (fn [m id] (dissoc (online/feature-state m id) :id :slot))
        one (as {:a :b} full)]
    (testing "that of the id itself, and all others stay where they are"
      (is (= [:b :c :d] (online/tracked-ids one)))
      (is (= (map #(place full %) [:b :c :d]) (map #(place one %) [:b :c :d])))
      (is (not-any? #{:a} (tree-seq coll? seq (online/snapshot one))))
      (is (= before (online/snapshot full)))
      (is (identical? full (as {:x :b} full))))
    (testing "what was seen together with the other counts for it"
      (let [aff (:affinity before)]
        (is (= (merge-with + (dissoc (aff :a) :b) (dissoc (aff :b) :a))
               (get-in (online/snapshot one) [:affinity :b])))
        (is (= [[:b] [:b] [:c] [:d] [:b] [:b]] (:recent-steps (online/snapshot one))))))
    (testing "the place of the other goes to the next new one"
      (is (= [false true] (map #(online/room-for? % :e) [full one])))
      (let [again-full (online/step one [:e])]
        (is (= [:b :c :d :e] (online/tracked-ids again-full)))
        (is (= 4 (count (set (vals (online/addresses again-full))))))
        (testing "or to the old name, when that is an id of its own again"
          (is (not (online/room-for? again-full :a)))
          (let [back (online/step (as {:e :c} again-full) [:a])]
            (is (= [:a :b :c :d] (online/tracked-ids back)))
            (is (= (:stream-event-count back) (:birth-event (place back :a))) "it starts anew")))))
    (testing "or to one that was kept out of it"
      (let [here [1.0 0.0 0.0]
            crowded (reduce online/step
                            (online/make-map {:n-max 4 :hysteresis-margin 0 :eta-rep 0.0
                                              :initial-features {:a {:u here} :b {:u here} :c {:u [0.99 0.14 0.0]}}})
                            [[:b] [:c] [:b]])
            wanted (:addr (place crowded :a))]
        (is (not= wanted (:addr (place (online/step crowded [:c]) :b))))
        (is (= wanted (:addr (place (online/step (as {:a :c} crowded) [:c]) :b))))))
    (testing "an id that had none takes over that of the first"
      (let [m (as {:b :x :c :x} full)]
        (is (= [:a :d :x] (online/tracked-ids m)))
        (is (= (place full :b) (place m :x)))))
    (testing "an id is where its coordinates are"
      (let [up [0.0 0.0 1.0]
            after (fn [id]
                    (let [hints {:coordinates {id up :elsewhere [0.0 0.0 -1.0]}}]
                      (as {:b :x} (online/change-hints full hints))))]
        (is (= [true up (online/raw-cell (:L full) up)]
               ((juxt :anchor? :u :addr) (place (after :x) :x))))
        (is (= [false up] ((juxt :anchor? :u) (place (after :b) :x))) "it has none")))))

(deftest a-full-map-goes-on-with-each-id-that-is-folded
  (let [r (rng/make-rng 5)
        pick (fn [xs] (nth xs (rng/next-int! r (count xs))))]
    (reduce
     (fn [m id]
       (let [[from to] (when-not (online/room-for? m id)
                         (repeatedly 2 #(pick (online/tracked-ids m))))
             ;; at times the new one is one that was there
             to (if (= from to) id to)
             m (online/step (cond-> m from (online/rename-ids #(if (= from %) to %))) [id])
             ids (set (online/tracked-ids m))
             cp (online/snapshot m)
             again [(pick (vec ids))]]
         (is (contains? ids id))
         (is (= (count ids) (count (set (vals (online/addresses m))))) "each has a place of its own")
         (is (every? ids (concat (keys (:affinity cp)) (mapcat keys (vals (:affinity cp)))
                                 (mapcat identity (:recent-steps cp)) (map :id (:address-changes cp)))))
         (is (= (online/snapshot (online/step (online/restore cp) again))
                (online/snapshot (online/step m again)))
             "it goes on the same after it was saved")
         m))
     (online/make-map {:n-max 6})
     (repeatedly 150 #(pick (range 14))))))

(deftest s1b2-configurable-sleep-and-two-hop-hysteresis
  (testing "defaults remain frozen and snapshot reports sleep options"
    (let [cp (online/snapshot (online/make-map {:n-max 8}))]
      (is (= 0.25 (:lambda-sleep cp)))
      (is (= 500 (:sleep-interval cp)))
      (is (false? (online/sleep-scheduled? 499 false 250)))
      (is (true? (online/sleep-scheduled? 250 false 250)))
      (is (true? (online/sleep-scheduled? 500 false 250)))
      (is (true? (online/sleep-scheduled? 1000 false 250)))
      (is (false? (online/sleep-scheduled? 100 false 250)))
      (is (true? (online/sleep-scheduled? 123 true 250)))))
  (testing "custom lambda-sleep and sleep interval persist and blend at 0.5"
    (let [hints {:relations [{:a :a :b :b :weight 1.0 :kind :x}
                             {:a :b :b :c :weight 1.0 :kind :x}]}
          m0 (online/make-map
              {:n-max 8 :hints hints :eta-rep 0.0
               :lambda-sleep 0.5 :sleep-interval 250
               :initial-features
               {:a {:u [1.0 0.0 0.0] :k 2}
                :b {:u [0.0 1.0 0.0] :k 5}
                :c {:u [0.0 0.0 1.0] :k 7}}})
          m1 (online/change-hints m0 hints)
          cp0 (online/snapshot m1)
          target (:positions (online/batch-layout m1 {:include-coordinates? false}))
          ids (online/tracked-ids m1)
          aligned (#'online/align-targets m1 ids target)
          m2 (online/consolidate m1)
          cp1 (online/snapshot m2)
          m-restored (online/restore (edn/read-string (pr-str cp1)))]
      (is (= 0.5 (:lambda-sleep cp0)))
      (is (= 250 (:sleep-interval cp0)))
      (is (= 1 (:consolidations cp1)))
      (doseq [id [:a :b :c]]
        (let [old (get-in cp0 [:features id :u])
              tgt (get aligned id)
              exp (norm (mapv (fn [o t] (+ (* 0.5 (double o)) (* 0.5 (double t))))
                              old tgt))
              got (get-in cp1 [:features id :u])]
          (is (every? true? (map #(approx? %1 %2 1e-8) got exp))
              (str "lambda-sleep=0.5 blend mismatch " id))))
      (is (= cp1 (online/snapshot m-restored)))
      (is (= 0.5 (:lambda-sleep (online/snapshot m-restored))))
      (is (= 250 (:sleep-interval (online/snapshot m-restored))))
      (is (= (online/snapshot (online/consolidate m2))
             (online/snapshot (online/consolidate m-restored))))))
  (testing "hysteresis margin 2 retains closed 2-hop raw target, re-addresses at hop>=3"
    (let [[c0] (pick-cells)
          cells (vec (spatial/all-cells 3))
          c2 (long (first (filter #(= 2 (long (spatial/hop-distance c0 (long %)))) cells)))
          c3 (long (first (filter #(>= (long (spatial/hop-distance c0 (long %))) 3) cells)))
          u2 (cell-center-unit c2)
          u3 (cell-center-unit c3)
          mk (fn [margin u addr]
               (online/make-map
                {:n-max 4 :hysteresis-margin margin
                 :initial-features {:a {:u u :addr addr}}}))]
      (is (= c2 (online/raw-cell 3 u2)))
      (is (= c3 (online/raw-cell 3 u3)))
      (let [cp2 (online/snapshot (online/commit-addresses (mk 2 u2 c0) [:a] {:reason :step}))
            cp1 (online/snapshot (online/commit-addresses (mk 1 u2 c0) [:a] {:reason :step}))
            cp3 (online/snapshot (online/commit-addresses (mk 2 u3 c0) [:a] {:reason :step}))
            cpf (online/snapshot (online/commit-addresses (mk 2 u2 c0) [:a]
                                                          {:reason :hint :force #{:a}}))]
        (is (= 2 (:hysteresis-margin cp2)))
        (is (= c0 (get-in cp2 [:features :a :addr])))
        (is (= 0 (get-in cp2 [:features :a :version])))
        (is (= 0 (:address-epoch cp2)))
        (is (= c2 (get-in cp1 [:features :a :addr]))
            "margin 1 re-addresses at 2-hop target")
        (is (= c3 (get-in cp3 [:features :a :addr])))
        (is (= 1 (get-in cp3 [:features :a :version])))
        (is (= 1 (:address-epoch cp3)))
        (is (= c2 (get-in cpf [:features :a :addr]))
            "forced anchor change overrides 2-hop retention")
        (is (= 2 (:hysteresis-margin
                  (online/snapshot (online/restore (edn/read-string (pr-str cp2)))))))))))

(deftest displaced-feature-unsticks-and-snapshot-restores-complete-occ-state
  (let [[c0 c1 c2] (pick-cells)
        u1 (cell-center-unit c1)
        u2 (cell-center-unit c2)
        m0 (online/make-map
            {:n-max 4 :hysteresis-margin 0
             :initial-features {:a {:u u1 :addr c1}
                                :b {:u u1 :addr c0}}})
        m1 (online/commit-addresses m0 [:b] {:reason :step})
        cp (online/snapshot m1)
        r1 (online/restore (edn/read-string (pr-str cp)))]
    (is (= c0 (get-in cp [:features :b :addr]))
        "displaced feature stays in its old cell while raw target is occupied")
    (is (= 0 (get-in cp [:features :b :raw-valid]))
        "trapped feature is not marked raw-valid and must recheck occ-version")
    (is (not= -1 (get-in cp [:features :b :need-raw])))
    (is (>= (get-in cp [:features :b :need-cur]) 0))
    (is (= (:occ-version cp) (get-in cp [:features :b :need-occ])))
    (is (contains? cp :occ-version))
    (is (= cp (online/snapshot r1))
        "restore preserves occ-version, raw-valid, and pending need-* fields")
    (let [move-a (fn [m]
                   (let [work (#'online/clone-state m)
                         slot-a (long (get-in work [:id->slot :a]))
                         _ (#'online/set-pos! work slot-a u2)
                         m2 (online/commit-addresses work [:a]
                                                    {:reason :hint :force #{:a}})
                         m3 (online/commit-addresses m2 [:b] {:reason :step})]
                     m3))
          live (online/snapshot (move-a m1))
          rest (online/snapshot (move-a r1))]
      (is (= c2 (get-in live [:features :a :addr])))
      (is (= c1 (get-in live [:features :b :addr]))
          "feature moves to its raw cell after the blocker vacates and bumps occ-version")
      (is (= live rest) "live and restored trapped states continue identically"))))

(deftest add-affinity-canonical-order-and-singleton-general-parity
  (let [aff {:a {:n0 0.4 :n1 5.0 :n2 5.0 :n3 5.0 :n4 5.0 :n5 5.0 :n6 5.0 :n7 5.0}
             :b {:n1 5.0 :n2 5.0 :n3 5.0 :n4 5.0 :n5 5.0 :n6 5.0 :n7 5.0 :n8 5.0}
             :n0 {:a 0.4}
             :n1 {:a 5.0 :b 5.0} :n2 {:a 5.0 :b 5.0}
             :n3 {:a 5.0 :b 5.0} :n4 {:a 5.0 :b 5.0}
             :n5 {:a 5.0 :b 5.0} :n6 {:a 5.0 :b 5.0}
             :n7 {:a 5.0 :b 5.0} :n8 {:b 5.0}}
        feats {:a {:u [1.0 0.0 0.0]} :b {:u [0.0 1.0 0.0]}}
        base (online/snapshot
              (online/make-map {:n-max 8 :eta-rep 0.0 :initial-features feats}))
        s0 (online/restore (assoc base :affinity aff :stream-event-count 1
                                  :recent-steps [[:a]]))
        g0 (online/restore (assoc base :affinity aff :stream-event-count 1
                                  :recent-steps [[:a :a]]))
        cs (online/snapshot (online/step s0 [:b]))
        cg (online/snapshot (online/step g0 [:b]))]
    (is (= (online/add-affinity aff :a :b 2.0)
           (online/add-affinity aff :b :a 2.0))
        "add-affinity is canonical and order-independent at the degree cap")
    (is (= (:affinity cs) (:affinity cg))
        "singleton fast path and general pair-events path yield the same affinity graph")
    (is (= (:features cs) (:features cg)))
    (is (= 1 (:pair-event-count cs) (:pair-event-count cg)))))

(deftest batch-affinity-and-consolidation-exclude-held-out-pairs
  (let [hints-with {:relations [{:a :a :b :b :weight 1.0 :kind :x}
                                {:a :a :b :c :weight 0.5 :kind :x}]}
        hints-without {:relations [{:a :a :b :c :weight 0.5 :kind :x}]}
        feats {:a {:u [1.0 0.0 0.0]}
               :b {:u [0.0 1.0 0.0]}
               :c {:u [0.0 0.0 1.0]}}
        m-with (online/make-map
                {:n-max 8 :hints hints-with :exclude-pairs [[:a :b]]
                 :eta-rep 0.0 :initial-features feats})
        m-without (online/make-map
                   {:n-max 8 :hints hints-without
                    :eta-rep 0.0 :initial-features feats})
        aff-with (online/batch-affinity m-with {})
        aff-without (online/batch-affinity m-without {})
        lay-with (online/batch-layout m-with {:include-coordinates? false})
        lay-without (online/batch-layout m-without {:include-coordinates? false})]
    (is (= (:relations (:sources aff-with))
           (:relations (:sources aff-without))))
    (is (= (:A aff-with) (:A aff-without)))
    (is (= (:positions lay-with) (:positions lay-without)))
    (is (= (:addresses lay-with) (:addresses lay-without)))
    (is (= (:features (online/snapshot (online/consolidate m-with)))
           (:features (online/snapshot (online/consolidate m-without))))
        "held-out hint edges do not affect sleep targets")))

(deftest make-map-derives-birth-and-repulsion-rng-from-seed
  (let [cp7 (online/snapshot (online/make-map {:n-max 8 :seed 7}))
        cp8 (online/snapshot (online/make-map {:n-max 8 :seed 8}))]
    (is (= 7 (:seed cp7) (:birth-rng-state cp7)))
    (is (= 8 (:rep-rng-state cp7)))
    (is (= 8 (:birth-rng-state cp8)))
    (is (= 9 (:rep-rng-state cp8)))
    (let [birth (fn [s]
                  (online/snapshot
                   (online/step (online/make-map {:n-max 8 :seed s}) [:a])))
          b7 (birth 7) b8 (birth 8)]
      (is (= b7 (birth 7)) "same seed deterministic")
      (is (not= (:features b7) (:features b8))
          "different seeds produce distinct birth jitter streams"))
    (let [mk (fn [s]
               (online/make-map
                {:n-max 4 :seed s :eta-rep 0.005
                 :initial-features {:a {:u [1.0 0.0 0.0]}
                                    :b {:u [0.6 0.8 0.0]}
                                    :c {:u [0.8 0.6 0.0]}}}))
          r7 (online/snapshot (online/apply-repulsion (mk 7)))
          r8 (online/snapshot (online/apply-repulsion (mk 8)))]
      (is (= 8 (:rep-rng-state (online/snapshot (mk 7)))))
      (is (not= (:features r7) (:features r8))
          "repulsion RNG stream is derived from seed+1"))))

(deftest parallel-maps-thread-safe-and-bfs-scratch-isolated
  (let [mk (fn [seed]
             (online/make-map
              {:n-max 32 :seed seed
               :initial-features
               (into {}
                     (for [i (range 16)]
                       [(keyword (str "f" i))
                        {:u (norm [(Math/cos (double (+ i seed)))
                                   (Math/sin (double (+ i seed)))
                                   (* 0.1 (double i))])}]))}))
        run (fn [seed]
              (let [tokens (vec (for [t (range 80)]
                                  [(keyword (str "f" (mod (+ t seed) 16)))]))]
                (online/snapshot
                 (reduce online/step (mk seed) tokens))))
        seeds (vec (range 8))
        expected (mapv run seeds)
        got (mapv deref (mapv (fn [s] (future (run s))) seeds))]
    (doseq [i (range (count seeds))]
      (is (= (nth expected i) (nth got i))
          (str "parallel map " i " matches sequential"))
      (let [addrs (vals (get-in (nth got i) [:features]))]
        (is (= (count addrs) (count (set (map :addr addrs))))
            (str "parallel map " i " has unique addresses"))))
    (let [tbl (spatial/resolution-table 3)
          probe (fn []
                  (let [p (promise)
                        r (reify Runnable
                            (run [_]
                              (deliver p (#'online/get-assign-scratch tbl))))
                        t (Thread. r)]
                    (.start t) (.join t) @p))
          scs (mapv (fn [_] (probe)) (range 3))]
      (is (identical? (:cells (first scs)) (:cells (second scs)))
          "immutable geometry tables are shared")
      (is (not (identical? (:vis-stamps (first scs))
                           (:vis-stamps (second scs))))
          "BFS visited scratch is per thread")
      (is (not (identical? (:queue (first scs)) (:queue (second scs))))
          "BFS queue scratch is per thread"))))

(deftest primitive-occupancy-tracks-addresses-and-restores
  (let [m0 (online/make-map
            {:n-max 8 :eta-rep 0.0
             :hints {:relations [{:a :a :b :b :weight 1.0 :kind :x}]}})
        m (reduce online/step m0
                  [[:a] [:b] [:a :b] [:c] [:c :a] [:d] [:a :d] [:b] [:e :a]])
        check (fn [s]
                (let [^ints occ (:occ s)
                      ^ints idxs (:addr-idxs s)
                      n (long (:n s))]
                  (and (= n (count (filter #(= 1 (aget occ (int %)))
                                           (range (alength occ)))))
                       (every? (fn [i]
                                 (= 1 (aget occ (int (aget idxs i)))))
                               (range n)))))
        r (online/restore (online/snapshot m))
        ml (online/step m [:f])
        mr (online/step r [:f])]
    (is (check m))
    (is (check r))
    (is (= (online/snapshot m) (online/snapshot r)))
    (is (check ml))
    (is (= (online/snapshot ml) (online/snapshot mr)))))

(deftest assign-nearest-free-idx-terminates-when-occupancy-full
  (let [tbl (#'online/table 3)
        M (long (:M tbl))
        sc (#'online/get-assign-scratch tbl)
        occ (int-array M)]
    (dotimes [i M] (aset occ i (int 1)))
    (is (= 0 (long (#'online/assign-nearest-free-idx sc 0 occ)))
        "full occupancy returns raw index instead of spinning forever")))

(deftest restore-uses-table-M-and-rejects-mismatched-M
  (let [m (online/make-map {:n-max 8
                            :hints {:relations [{:a :a :b :b :weight 1.0 :kind :x}]}})
        m (reduce online/step m [[:a] [:b] [:a :b]])
        cp (online/snapshot m)
        table-M (long (:M (#'online/table (long (:L cp)))))]
    (is (= table-M (long (:M cp))) "snapshot M matches resolution table M")
    (let [r (online/restore cp)]
      (is (= table-M (long (:M r))))
      (is (= (alength ^ints (:occ r)) table-M)))
    (is (thrown? Exception
                 (online/restore (assoc cp :M (inc table-M))))
        "mismatched checkpoint :M is rejected deterministically")))

(deftest a-cell-address-that-is-not-on-the-map-is-rejected
  (let [cp (online/snapshot (reduce online/step (online/make-map {:n-max 8})
                                    [[:a] [:b] [:c] [:a :b]]))
        known (long (get-in cp [:features :b :addr]))
        finer (long (first (spatial/all-cells (inc (long (:L cp))))))
        unknown [finer 0 -1 (bit-xor known 1) nil "cell" 123456789012345678901234567890N]
        refused (fn [f] (try (f) :accepted
                             (catch Exception e (select-keys (ex-data e) [:id :addr]))))]
    (testing "by restore, which names the feature and the address"
      (doseq [addr unknown]
        (is (= {:id :b :addr addr}
               (refused #(online/restore (assoc-in cp [:features :b :addr] addr))))))
      (is (= {:id :b :addr nil}
             (refused #(online/restore (update-in cp [:features :b] dissoc :addr))))))
    (testing "by a map that is made of given features"
      (doseq [addr unknown]
        (is (= {:id :b :addr addr}
               (refused #(online/make-map
                          {:n-max 8 :initial-features {:a {:u [1.0 0.0 0.0]}
                                                       :b {:u [0.0 1.0 0.0] :addr addr}}}))))))
    (testing "but the first cell of the map is a cell like the others"
      (let [cell (aget ^longs (:cells (spatial/resolution-table (:L cp))) 0)
            m (online/make-map {:n-max 8 :initial-features {:a {:u (cell-center-unit cell) :addr cell}}})
            r (online/restore (online/snapshot m))]
        (doseq [s [m r]]
          (is (= {:a cell} (online/addresses s)))
          (is (= [0 1] [(aget ^ints (:addr-idxs s) 0) (aget ^ints (:occ s) 0)])))
        (is (= (online/snapshot m) (online/snapshot r)))))))

(deftest step-copy-on-write-shares-unchanged-buffers-and-preserves-input
  (let [m (online/make-map {:n-max 4 :eta-rep 0.0
                            :initial-features {:a {:u [1.0 0.0 0.0]}}})
        cp0 (online/snapshot m)
        m1 (online/step m [:a])
        cp1 (online/snapshot m1)]
    (is (= cp0 (online/snapshot m))
        "step leaves the input state unmodified")
    (is (identical? (:occ m) (:occ m1))
        "occupancy buffer is shared when no address commit is needed")
    (is (identical? (:positions m) (:positions m1))
        "positions are shared when no position changes")
    (is (identical? (:anchor-flags m) (:anchor-flags m1)))
    (is (= (:features cp0) (:features cp1)))
    (let [m2 (online/step m [:b])
          cp-m2 (online/snapshot m2)
          m3 (online/step m [:c])
          cp-m3 (online/snapshot m3)]
      (is (= cp0 (online/snapshot m))
          "birth step does not mutate the input state")
      (is (contains? (:features cp-m2) :b))
      (is (not (contains? (:features cp-m2) :c)))
      (is (contains? (:features cp-m3) :c))
      (is (not (contains? (:features cp-m3) :b))
          "independent branches from the same input state do not alias")
      (is (= (:occ-version cp-m2) (:occ-version cp-m3)))))
  (testing "attraction step clones positions before mutating and preserves input"
    (let [m (online/make-map {:n-max 4 :eta-rep 0.0
                              :initial-features {:a {:u [1.0 0.0 0.0]}
                                                 :b {:u [0.0 1.0 0.0]}}})
          m1 (online/step m [:a])
          cp0 (online/snapshot m1)
          m2 (online/step m1 [:b])
          cp2 (online/snapshot m2)]
      (is (= cp0 (online/snapshot m1)))
      (is (not= (get-in cp0 [:features :a :u])
                (get-in cp2 [:features :a :u]))
          "pair attraction moved the active feature")
      (is (= cp2 (online/snapshot (online/step (online/restore cp0) [:b])))
          "copy-on-write step remains deterministic across restore"))))

(defn- mat3-apply [m v]
  (mapv (fn [row] (reduce + 0.0 (map #(* (double %1) (double %2)) row v)))
        m))

(defn- mat3-transpose [m]
  (mapv (fn [i] (mapv #(get-in m [% i]) (range 3))) (range 3)))

(defn- mat3-mul [a b]
  (let [bt (mat3-transpose b)]
    (mapv (fn [ra] (mapv #(reduce + 0.0 (map (fn [x y] (* (double x) (double y))) ra %)) bt))
          a)))

(defn- mat3-orth-error [m]
  (let [p (mat3-mul m (mat3-transpose m))]
    (reduce max 0.0
            (for [i (range 3) j (range 3)]
              (Math/abs (- (get-in p [i j]) (if (= i j) 1.0 0.0)))))))

(defn- vec-distance [a b]
  (Math/sqrt (reduce + 0.0
                     (map (fn [x y]
                            (let [d (- (double x) (double y))]
                              (* d d)))
                          a b))))

(deftest rebuild-skip-masks-loops-all-non-self-pairs
  (let [feats {:a {:u [1.0 0.0 0.0]}
               :b {:u [0.0 1.0 0.0]}
               :c {:u [0.0 0.0 1.0]}
               :d {:u [0.70710678 0.70710678 0.0]}}
        hints {:relations [{:a :a :b :c :weight 1.0 :kind :x}]
               :groups {:g [:b :d]}}
        m (online/change-hints
            (online/make-map {:n-max 4 :eta-rep 0.0
                              :initial-features feats})
            hints)
        masks (:skip-masks m)]
    (is (= 4 (count masks)))
    (is (= (bit-shift-left 1 2) (aget masks 0))
        "slot 0 masks non-adjacent relation partner slot 2")
    (is (= (bit-shift-left 1 3) (aget masks 1))
        "slot 1 masks non-adjacent group partner slot 3")
    (is (= 1 (aget masks 2)))
    (is (= 2 (aget masks 3)))
    (doseq [i (range 4)]
      (is (zero? (bit-and (aget masks i) (bit-shift-left 1 i)))
          "self bit stays clear"))))

(deftest change-hints-preserves-skip-mask-immutability
  (let [feats {:a {:u [1.0 0.0 0.0]}
               :b {:u [0.0 1.0 0.0]}
               :c {:u [0.0 0.0 1.0]}
               :d {:u [0.70710678 0.70710678 0.0]}}
        old-hints {:relations [{:a :a :b :c :weight 1.0 :kind :x}]}
        new-hints {:relations [{:a :a :b :b :weight 1.0 :kind :x}]}
        m0 (online/change-hints
            (online/make-map {:n-max 4 :eta-rep 0.0
                              :initial-features feats})
            old-hints)
        masks0 (:skip-masks m0)
        before0 (vec masks0)
        snap0 (online/snapshot m0)
        m1 (online/change-hints m0 new-hints)
        m2 (online/change-hints m0 new-hints)]
    (testing "non-frozen change-hints clones before rebuilding masks"
      (is (= before0 (vec masks0))
          "caller state's skip-masks array is not mutated")
      (is (= snap0 (online/snapshot m0))
          "caller state snapshot stays identical")
      (is (= [2 1 0 0] (vec (:skip-masks m1)))
          "new state's masks are rebuilt from new hints")
      (is (not (identical? masks0 (:skip-masks m1))))
      (is (= (online/snapshot m1) (online/snapshot m2))
          "repeated change-hints from same input is pure"))
    (testing "frozen change-hints updates hints without rebuilding masks"
      (let [f0 (online/make-map
                {:n-max 4 :eta-rep 0.0 :frozen? true
                 :hints old-hints :initial-features feats})
            fmasks0 (:skip-masks f0)
            fbefore (vec fmasks0)
            f1 (online/change-hints f0 new-hints)
            fmasks1 (:skip-masks f1)]
        (is (= fbefore (vec fmasks0))
            "frozen caller state's skip-masks array is not mutated")
        (is (= [2 1 0 0] (vec fmasks1))
            "frozen change-hints rebuilds masks on a copy")
        (is (not (identical? fmasks0 fmasks1)))
        (is (= [4 0 1 0] (vec fmasks0)))
        (is (= (:rel-partners (:hints f1)) (:rel-partners new-hints))
            "frozen state still updates hints")
        (is (= (online/snapshot f0)
               (online/snapshot (online/change-hints f0 old-hints)))
            "frozen input snapshot remains unchanged")))))

(deftest frozen-apply-repulsion-rebuilds-skip-masks
  (let [feats {:a {:u [1.0 0.0 0.0]}
               :b {:u [1.0 0.1 0.0]}}
        f0 (online/make-map
            {:n-max 4 :eta-rep 0.5 :seed 11 :frozen? true
             :initial-features feats})
        f1 (online/change-hints
            f0 {:relations [{:a :a :b :b :weight 1.0 :kind :x}]})
        before (vec (:skip-masks f1))
        rep (online/apply-repulsion f1)]
    (is (= before (vec (:skip-masks f1)))
        "frozen input skip masks are not mutated")
    (is (= (get-in (online/snapshot f1) [:features :a :u])
           (get-in (online/snapshot rep) [:features :a :u]))
        "repulsion on a frozen map honors current skip masks")
    (is (= (get-in (online/snapshot f1) [:features :b :u])
           (get-in (online/snapshot rep) [:features :b :u])))
    (is (= [2 1 0 0] (vec (:skip-masks rep)))
        "repulsion clone rebuilds masks from current hints")))

(defn- ring-hints [n]
  (let [ids (mapv #(keyword (str "f" %)) (range n))]
    {:relations (vec (for [i (range n)]
                       {:a (nth ids i) :b (nth ids (mod (inc i) n))
                        :weight 1.0 :kind :ring}))
     :ids ids}))

(defn- torus-hints [w h]
  (let [id (fn [x y] (keyword (str "t" x "-" y)))
        rels (vec
              (concat
               (for [y (range h) x (range w)
                     :let [a (id x y)
                           b (id (mod (inc x) w) y)
                           c (id x (mod (inc y) h))]]
                 [{:a a :b b :weight 1.0 :kind :torus}
                  {:a a :b c :weight 1.0 :kind :torus}])))]
    {:relations (vec (apply concat rels))
     :ids (vec (for [y (range h) x (range w)] (id x y)))}))

(deftest consolidation-preserves-layout-under-orthogonal-sign-frames
  (let [frame [[0.0 -1.0 0.0]
               [1.0 0.0 0.0]
               [0.0 0.0 -1.0]]
        {:keys [ids relations]} (ring-hints 8)
        base-feats (into {} (for [id ids] [id {:u [1.0 0.0 0.0] :k 1}]))
        base (online/make-map
              {:n-max 16 :hints {:relations relations} :eta-rep 0.0
               :initial-features base-feats})
        targets (:positions (online/batch-layout base
                                                 {:include-coordinates? false}))
        feats (into {} (for [id ids
                             :let [u (mat3-apply frame (get targets id))]]
                         [id {:u u :k 1}]))
        m (online/make-map {:n-max 16 :hints {:relations relations}
                            :eta-rep 0.0 :lambda-sleep 1.0
                            :initial-features feats})
        before (online/snapshot m)
        m1 (online/consolidate m)
        after (online/snapshot m1)]
    (is (= 1 (:consolidations after)))
    (doseq [id ids]
      (let [u0 (get-in before [:features id :u])
            u1 (get-in after [:features id :u])]
        (is (every? true? (map #(approx? %1 %2 1e-7) u0 u1))
            (str "orthogonal-frame sleep keeps position for " id))))
    (is (= (into {} (for [id ids]
                      [id (select-keys (get-in before [:features id])
                                       [:k :addr :version :anchor?])]))
           (into {} (for [id ids]
                      [id (select-keys (get-in after [:features id])
                                       [:k :addr :version :anchor?])]))
           )
        "addresses, versions and visit counts stay unchanged")
    (is (= (:address-epoch before) (:address-epoch after)))))

(deftest consolidation-stable-on-degenerate-torus-and-sign-rewiring
  (let [rot [[0.0 0.0 1.0]
             [1.0 0.0 0.0]
             [0.0 -1.0 0.0]]
        sign [[-1.0 0.0 0.0]
              [0.0 1.0 0.0]
              [0.0 0.0 1.0]]
        {:keys [ids relations]} (torus-hints 4 4)
        base-feats (into {} (for [id ids] [id {:u [1.0 0.0 0.0] :k 2}]))
        base (online/make-map
              {:n-max 32 :hints {:relations relations} :eta-rep 0.0
               :initial-features base-feats})
        targets (:positions (online/batch-layout base
                                                 {:include-coordinates? false}))
        feats (into {} (for [id ids
                             :let [u (mat3-apply rot (get targets id))]]
                         [id {:u u :k 2}]))
        m (online/make-map {:n-max 32 :hints {:relations relations}
                            :eta-rep 0.0 :lambda-sleep 0.25
                            :initial-features feats})
        before (online/snapshot m)
        cos0 (online/mean-pairwise-cosine m)
        m1 (online/consolidate m)
        cp1 (online/snapshot m1)
        restored (online/restore (edn/read-string (pr-str cp1)))
        cos1 (online/mean-pairwise-cosine m1)
        drift (reduce max 0.0
                      (for [id ids
                            :let [u0 (get-in before [:features id :u])
                                  u1 (get-in cp1 [:features id :u])]]
                        (Math/sqrt (reduce + 0.0
                                           (map (fn [a b]
                                                  (let [d (- (double a) (double b))]
                                                    (* d d)))
                                                u0 u1)))))]
    (is (< drift 1.0e-5)
        "degenerate torus consolidation stays in the current coordinate frame")
    (is (approx? cos0 cos1 1.0e-5)
        "mean pairwise layout similarity is preserved")
    (is (= cp1 (online/snapshot restored)))
    (is (every? #(approx? 1.0 (unit-length (get-in cp1 [:features % :u])) 1e-9)
                ids))
    ;; sign-flip frame on the same targets preserves positions too
    (let [sfeats (into {} (for [id ids
                                :let [u (mat3-apply sign (get targets id))]]
                            [id {:u u :k 2}]))
          sm (online/make-map {:n-max 32 :hints {:relations relations}
                               :eta-rep 0.0 :lambda-sleep 1.0
                               :initial-features sfeats})
          sb (online/snapshot sm)
          sa (online/snapshot (online/consolidate sm))]
      (doseq [id ids]
        (is (every? true? (map #(approx? %1 %2 1e-7)
                               (get-in sb [:features id :u])
                               (get-in sa [:features id :u]))))))))

(deftest polar-frame-orthonormal-on-rank-deficient-planar-frames
  (let [rot-y (fn [a]
                (let [c (Math/cos a) s (Math/sin a)]
                  [[c 0.0 s] [0.0 1.0 0.0] [(- s) 0.0 c]]))
        rot-z (fn [a]
                (let [c (Math/cos a) s (Math/sin a)]
                  [[c (- s) 0.0] [s c 0.0] [0.0 0.0 1.0]]))
        rot (mat3-mul (rot-y 1.1) (rot-z 0.63))
        sign [[-1.0 0.0 0.0]
              [0.0 1.0 0.0]
              [0.0 0.0 1.0]]
        targets (vec (for [i (range 8)]
                       (let [a (* 2.0 Math/PI (/ (double i) 8.0))]
                         [(Math/cos a) (Math/sin a) 0.0])))
        polar-for (fn [frame]
                    (let [c (reduce
                             (fn [acc t]
                               (let [scaled (mapv #(* 0.9 (double %)) t)
                                     p (mat3-apply frame scaled)
                                     [tx ty tz] t
                                     [px py pz] p]
                                 (mapv (fn [ra rb] (mapv + ra rb)) acc
                                       [[(* tx px) (* tx py) (* tx pz)]
                                        [(* ty px) (* ty py) (* ty pz)]
                                        [(* tz px) (* tz py) (* tz pz)]])))
                             [[0.0 0.0 0.0] [0.0 0.0 0.0] [0.0 0.0 0.0]]
                             targets)]
                      (#'online/polar-frame c)))]
    (doseq [[label frame] [["rotation" rot]
                           ["rotation-sign" (mat3-mul rot sign)]
                           ["sign-rotation" (mat3-mul sign rot)]
                           ["rotation-twice" (mat3-mul rot rot)]]]
      (let [f (polar-for frame)]
        (is (< (mat3-orth-error f) 1.0e-9)
            (str label " polar frame orthonormal error " (mat3-orth-error f)))
        (doseq [t targets]
          (is (< (vec-distance (mat3-apply frame t) (mat3-apply f t)) 1.0e-9)
              (str label " planar target mapping drift")))))))
