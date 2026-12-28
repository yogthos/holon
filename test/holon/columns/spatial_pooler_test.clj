(ns holon.columns.spatial-pooler-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.connections :as conn]
            [holon.columns.spatial-pooler :as sp]
            [holon.rng :as rng]
            [holon.sdr :as sdr]
            [holon.store :as store]))

(def numb-bits 127)
(def numb-on-bits 21)
(def numb-max 100)
(def n-in-items 5)
(def bit-width (* numb-bits n-in-items))

(def params
  {:column-dimensions [1000]
   :input-size bit-width
   :ff-potential-radius 0.5
   :duty-cycle-period 600
   :depth 1
   :distal {:max-segments 1}
   :lateral-synapses? false})

(defn- linear-bits [offset x]
  (let [x (max 0.0 (min (double numb-max) (double x)))
        z (/ x (double numb-max))
        i (long (* z (- numb-bits numb-on-bits)))]
    (map #(+ (long offset) (long %)) (range i (+ i numb-on-bits)))))

(defn- encode-input [values]
  (sdr/sdr
   (mapcat (fn [j v] (linear-bits (* j numb-bits) v)) (range) values)))

(defn- input-seq [n]
  (let [r (rng/make-rng 42)]
    (vec (for [_ (range n)]
           (vec (for [_ (range n-in-items)] (rng/next-int! r numb-max)))))))

(defn- quantile [xs p]
  (let [s (vec (sort xs))]
    (nth s (long (* (double p) (dec (count s)))))))

(defn- connected-count [sp col]
  (let [sg (:proximal-sg sp)
        pcon (double (get-in (:params sp) [:proximal :perm-connected]))
        ^longs sh (:seg-head sg)
        ^longs spv (:syn-pre sg)
        ^longs sn (:syn-next sg)
        ^doubles sper (:syn-perm sg)]
    (loop [e (aget sh (long col)) c 0]
      (if (>= e 0)
        (recur (aget sn e) (if (>= (aget sper e) pcon) (inc c) c))
        c))))

(deftest spatial-pooling-comportex-acceptance
  (let [inputs (input-seq 500)
        [htm1 actives]
        (reduce (fn [[p acts] vals]
                  (let [[p' info] (sp/step! p (encode-input vals))]
                    [p' (conj acts (vec (:active-columns info)))]))
                [(sp/make-sp params) []]
                inputs)
        n-cols (:n-columns htm1)
        duty (vec (:active-duty-cycles htm1))
        boosts (vec (:boosts htm1))]
    (testing "Column activation is distributed and moderated."
      (is (pos? (count (last actives))) "Some columns are active.")
      (is (pos? (quantile duty 0.9))
          "At least 10% of columns have been active.")
      (let [nactive-ts (map count (subvec actives 400 500))]
        (is (every? #(< (long %) (* n-cols 0.20)) nactive-ts)
            "Inhibition limits active columns in each time step."))
      (let [nsyns (map #(connected-count htm1 %) (range n-cols))]
        (is (>= (apply min nsyns) 1)
            "All columns have at least one connected input synapse."))
      (is (== 1.0 (quantile boosts 0.1))
          "At least 10% of columns are unboosted."))
    (testing "Column activation acts as a Locality Sensitive Hashing function."
      (let [base [50 50 50 50 50]
            run (fn [delta]
                  (let [[_ info] (sp/step! htm1 (encode-input (mapv #(+ % delta) base)) false)]
                    (set (vec (:active-columns info)))))
            m (into {} (map (fn [[k d]] [k (run d)])
                            [[:orig 0] [:near 2] [:mid 8] [:far 25]]))
            inter (fn [a b] (count (clojure.set/intersection (m a) (m b))))]
        (is (> (inter :orig :near) (* 0.5 (count (m :orig)))))
        (is (< (inter :orig :mid) (inter :orig :near)))
        (is (< (inter :orig :far) (inter :orig :mid)))))))

(deftest spatial-pooler-determinism-and-checkpoint
  (let [inputs (take 40 (input-seq 40))
        run (fn [p n]
              (reduce (fn [[p acts] vals]
                        (let [[p' info] (sp/step! p (encode-input vals))]
                          [p' (conj acts (vec (:active-columns info)))]))
                      [p []] (take n inputs)))
        [p-a acts-a] (run (sp/make-sp params) 40)
        [p-b acts-b] (run (sp/make-sp params) 40)]
    (is (= acts-a acts-b) "same seed and inputs give identical active columns")
    (is (= (vec (:boosts p-a)) (vec (:boosts p-b))))
    (is (= (vec (:active-duty-cycles p-a)) (vec (:active-duty-cycles p-b))))
    (let [[p-mid _] (run (sp/make-sp params) 20)
          {:keys [meta data]} (sp/encode-sp p-mid)
          restored (sp/decode-sp meta data)
          st (store/memory-store)
          _ (sp/save-sp! st "sp-row" p-mid)
          loaded (sp/load-sp st "sp-row")
          [orig next-a] (run p-mid 20)
          [rebuilt next-b] (run restored 20)
          [_ next-c] (run loaded 20)]
      (is (= next-a next-b) "restored pooler continues identically")
      (is (= next-a next-c) "store save/load continues identically")
      (is (= (vec (:active-duty-cycles orig)) (vec (:active-duty-cycles rebuilt))))
      (is (= (vec (:overlap-duty-cycles orig)) (vec (:overlap-duty-cycles rebuilt))))
      (is (= (vec (:boosts orig)) (vec (:boosts rebuilt))))
      (is (= (vec (get-in orig [:proximal-sg :syn-perm]))
             (vec (get-in rebuilt [:proximal-sg :syn-perm]))))
      (is (thrown? Exception (sp/decode-sp (assoc meta :version 99) data))))))

(deftest topography-inhibition-and-homeostasis-helpers
  (let [t1 (sp/make-topography [10])
        t2 (sp/make-topography [3 2])]
    (is (= [10] (sp/dimensions t1)))
    (is (= 10 (sp/topo-size t1)))
    (is (= 4 (sp/index-of-coordinates t1 4)))
    (is (= [2 1] (sp/coordinates-of-index t2 5)))
    (is (= 5 (sp/index-of-coordinates t2 [2 1])))
    (is (= 2.0 (sp/coord-distance t1 1 3)))
    (is (= 2.0 (sp/coord-distance t2 [0 0] [2 1])))
    (is (= #{2 4} (set (sp/neighbours-indices t1 3 1 0))))
    (is (= #{0 2} (set (sp/neighbours-indices t1 1 1 0))))
    (is (= #{1 3 4} (set (sp/neighbours-indices t2 0 1 0))))
    (is (= [0 1 2] (sp/neighbours-indices t1 0 2 -1))))
  (testing "global and local inhibition"
    (let [exc {0 5.0 1 4.0 2 3.0 3 2.0 4 1.0}]
      (is (= [0 1] (sp/inhibit-globally exc 2)))
      (is (= [0 1] (sp/inhibit-globally {0 5.0 1 5.0} 2)))
      (let [sel (sp/inhibit-locally exc (sp/make-topography [5]) 1 1 2)]
        (is (= 2 (count sel)))
        (is (= 0 (first sel)))
        (is (not (contains? (set sel) 1)) "neighbor 1 is inhibited by 0"))))
  (testing "boosting, duty cycles and adjustment helpers"
    (is (== 1.5 (sp/boost-factor 0.0 1.0 0.5 1.5)))
    (is (== 1.0 (sp/boost-factor 0.5 1.0 0.5 1.5)))
    (is (== 1.0 (sp/boost-factor 1.0 1.0 0.5 1.5)))
    (let [bf (sp/boost-factors-global [0.0 0.5 1.0] {:boost-active-duty-ratio 0.5
                                                      :max-boost 1.5})]
      (is (== 1.5 (double (nth bf 0))))
      (is (== 1.0 (double (nth bf 2)))))
    (is (= [0.55 0.45] (mapv #(/ (Math/round (* 100.0 %)) 100.0)
                              (sp/update-duty-cycles [0.5 0.5] [0] 10))))
    (is (= [0.45 0.45] (sp/update-duty-cycles [0.5 0.5] [] 10)))))

(deftest spatial-pooler-local-inhibition-boosting-and-growth
  (let [p0 (sp/make-sp {:column-dimensions [24]
                        :input-size 40
                        :ff-potential-radius 1.0
                        :ff-init-frac 0.5
                        :activation-level 0.25
                        :spatial-pooling :local-inhibition
                        :max-boost 1.5
                        :boost-active-duty-ratio 0.99
                        :boost-active-every 5
                        :adjust-overlap-duty-ratio 0.5
                        :adjust-overlap-every 5
                        :float-overlap-duty-ratio 0.5
                        :float-overlap-every 5
                        :inh-radius-every 5
                        :proximal {:stimulus-threshold 1 :learn-threshold 1
                                   :max-synapse-count 12 :new-synapse-count 4
                                   :grow? true :punish? true}})
        ins (vec (for [i (range 20)]
                   (long-array (range (mod (* i 3) 30) (+ (mod (* i 3) 30) 10)))))
        [p1 infos] (reduce (fn [[p is] x]
                             (let [[p' info] (sp/step! p x)]
                               [p' (conj is info)]))
                           [p0 []] ins)]
    (is (every? #(<= 1 (count (:active-columns %)) 6) infos)
        "local inhibition respects activation level")
    (is (every? #(apply < (vec (:active-columns %))) infos)
        "active column SDR is sorted")
    (is (some #(> (double %) 1.0) (vec (:boosts p1)))
        "periodic boost raises under-active columns")
    (is (every? #(<= 1.0 (double %) 1.5) (vec (:boosts p1))))
    (is (pos? (:timestep p1)))))

(deftest spatial-pooler-bench
  (let [bit-width 635
        p0 (sp/make-sp params)
        r (rng/make-rng 7)
        inputs (vec (for [_ (range 130)]
                      (encode-input (vec (for [_ (range n-in-items)]
                                           (rng/next-int! r 100))))))
        p (loop [p p0 xs (take 30 inputs)]
            (if (seq xs)
              (recur (first (sp/step! p (first xs))) (rest xs))
              p))
        test-inputs (subvec inputs 30 130)
        t0 (System/nanoTime)]
    (reduce (fn [p x] (first (sp/step! p x))) p test-inputs)
    (let [ms (/ (- (System/nanoTime) t0) 1e6)
          per-step (/ ms (count test-inputs))]
      (println (format "spatial-pooler bench: %.3f ms/step (1000 cols, 635 bits, 105 active)" per-step))
      (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
        (is (< per-step 5.0)
            (str "1000 columns / 635 bits step should be under 5ms, was " per-step))))))


(defn- reference-select
  "Old O(ncols*k) repeated-scan selection, kept as a parity oracle:
  highest boosted overlap first, ties by lowest id, raw overlap >= stim."
  [^longs overlaps ^doubles boosts ^long ncols ^long stim ^long k used-ids]
  (loop [slot 0 used (set used-ids) out []]
    (if (< slot k)
      (let [best (loop [i 0 bi -1 bv -1.0]
                   (if (< i ncols)
                     (let [ov (aget overlaps i)]
                       (if (and (not (contains? used i)) (>= ov stim))
                         (let [v (* (double ov) (aget boosts i))]
                           (if (or (< bi 0) (> v bv))
                             (recur (inc i) i v)
                             (recur (inc i) bi bv)))
                         (recur (inc i) bi bv)))
                     bi))]
        (if (>= (long best) 0)
          (let [b (long best)]
            (recur (inc slot) (conj used b) (conj out b)))
          out))
      out)))

(defn- run-select [^longs overlaps ^doubles boosts ^long stim ^long k preused]
  (let [ncols (alength overlaps)
        chosen (long-array k)
        used (long-array ncols)]
    (doseq [i preused] (aset used (long i) 1))
    (let [cnt (sp/select-global-k! overlaps boosts chosen used ncols stim k)]
      {:count cnt
       :chosen (vec (take (long cnt) chosen))
       :used (vec used)})))

(deftest select-global-k-min-heap-parity-and-ties
  (testing "matches old repeated-scan selection across stim/k and input shapes"
    (let [r (rng/make-rng 99)
          ncols 137
          overlaps (long-array ncols)
          boosts (double-array ncols)]
      (dotimes [i ncols]
        (aset overlaps i (if (zero? (mod i 5)) 0 (rng/next-int! r 9)))
        (aset boosts i (+ 0.5 (* 1.5 (rng/next-double! r)))))
      (doseq [stim (range 0 5)
              k [0 1 3 20 137 150]
              preused [[] [0 7 13]]]
        (let [expected (reference-select overlaps boosts ncols stim k preused)
              {:keys [chosen used] sel-count :count} (run-select overlaps boosts stim k preused)
              preused-set (set preused)
              chosen-set (set chosen)]
          (is (= (count expected) sel-count)
              (str "count stim=" stim " k=" k " preused=" preused))
          (is (= expected chosen)
              (str "order stim=" stim " k=" k " preused=" preused))
          (is (= (vec (for [i (range ncols)]
                        (if (or (contains? preused-set i) (contains? chosen-set i))
                          1 0)))
                 used)
              "used marks selected ids and preserves pre-used marks")))))
  (testing "equal scores tie by lowest column id"
    (let [overlaps (long-array [5 5 5 7 7 1 4 6])
          boosts (double-array [1.0 1.0 1.0 1.0 1.0 1.0 1.5 1.0])]
      ;; scores: ids 0..2 = 5, ids 3..4 = 7, id 5 = 1, ids 6..7 = 6
      (is (= [3 4 6 7 0 1] (:chosen (run-select overlaps boosts 2 6 []))))
      (is (= [3 4 6 7] (:chosen (run-select overlaps boosts 2 4 []))))
      (is (= [3 4 6 7 0 1 2] (:chosen (run-select overlaps boosts 2 20 []))))
      (is (= [3 4 6 7 0 1 2 5] (:chosen (run-select overlaps boosts 1 20 []))))
      (is (= (reference-select overlaps boosts 8 2 20 [])
             (:chosen (run-select overlaps boosts 2 20 [])))))
    (is (= [0 1]
           (:chosen (run-select (long-array [4 6]) (double-array [1.5 1.0]) 1 2 [])))
        "boosted overlap products that tie keep lowest id first"))
  (testing "threshold is inclusive on raw overlap, not boosted score"
    (let [overlaps (long-array [1 2 2 3 0])
          boosts (double-array [10.0 1.0 2.0 1.0 100.0])]
      (is (= [2 3 1] (:chosen (run-select overlaps boosts 2 10 []))))
      (is (= [0 2 3 1 4] (:chosen (run-select overlaps boosts 0 10 []))))
      (is (= [3] (:chosen (run-select overlaps boosts 3 10 []))))))
  (testing "k=0 leaves chosen/used untouched; full k returns all eligible"
    (let [overlaps (long-array [5 5 5])
          boosts (double-array [1.0 1.0 1.0])
          chosen (long-array [99 98])
          used (long-array [7 0 0])
          cnt (sp/select-global-k! overlaps boosts chosen used 3 1 0)]
      (is (zero? cnt))
      (is (= [99 98] (vec chosen)))
      (is (= [7 0 0] (vec used))))
    (is (= [0 1 2] (:chosen (run-select (long-array [5 5 5])
                                        (double-array [1.0 1.0 1.0]) 1 3 []))))
    (is (= [1 2 0] (:chosen (run-select (long-array [2 5 5])
                                        (double-array [1.0 1.0 1.0]) 1 3 []))))))

(deftest active-columns-single-sort-parity
  (let [opts {:column-dimensions [128] :input-size 256
              :ff-potential-radius 1.0 :ff-init-frac 0.5
              :activation-level 0.1
              :proximal {:stimulus-threshold 2}}
        p (sp/make-sp opts)
        r (rng/make-rng 17)
        bits (vec (sort (distinct (for [_ (range 30)] (rng/next-int! r 256)))))
        input (long-array bits)
        before (aclone input)
        [active info] (sp/active-columns p input)
        ncols 128
        stim 2
        n-on (max 1 (long (Math/round (* 0.1 (double ncols)))))
        expected (vec (sort (reference-select ^longs (:overlaps info)
                                              ^doubles (:boosts info)
                                              ncols stim n-on [])))]
    (testing "active columns are sorted, unique and match old selection"
      (is (= expected (vec active)))
      (is (= expected (vec (:active-columns info))))
      (is (not (identical? active (:active-columns info)))
          "return value and info active-columns are independent arrays")
      (dotimes [i (dec (alength ^longs active))]
        (is (< (aget ^longs active i) (aget ^longs active (inc i)))
            "active columns strictly ascending")))
    (testing "input array is not mutated"
      (is (= (vec before) (vec input))))
    (testing "unsorted duplicate collection input matches sorted SDR"
      (let [[from-coll _] (sp/active-columns p (vec (concat (reverse bits)
                                                            bits bits)))]
        (is (= expected (vec from-coll)))))
    (testing "local inhibition output is also sorted and unique"
      (let [pl (sp/make-sp (assoc opts :spatial-pooling :local-inhibition))
            [al infol] (sp/active-columns pl input)]
        (is (= (vec al) (vec (:active-columns infol))))
        (is (not (identical? al (:active-columns infol))))
        (dotimes [i (dec (alength ^longs al))]
          (is (< (aget ^longs al i) (aget ^longs al (inc i)))
              "local active columns strictly ascending"))
        (is (= (vec before) (vec input)))))))

(deftest spatial-pooler-validates-compatibility-limits
  (doseq [opts [{:proximal {:max-segments 2}}
                {:distal {:max-segments 2}}
                {:proximal {:learn-threshold -1}}
                {:proximal {:learn-threshold 1.5}}
                {:proximal {:perm-stable-inc -0.1}}
                {:proximal {:perm-stable-inc Double/NaN}}]]
    (is (thrown? Exception (sp/make-sp opts))
        (str "unsupported inert option should be rejected: " opts)))
  (is (map? (sp/make-sp {:proximal {:learn-threshold 7
                                    :perm-stable-inc 0.15}})))
  (testing "decode-sp rejects malformed meta, scalar counts, lengths and data"
    (let [p (sp/make-sp {:column-dimensions [16] :input-size 24})
          {:keys [meta data]} (sp/encode-sp p)]
      (is (thrown? Exception (sp/decode-sp meta "not-bytes")))
      (is (thrown? Exception (sp/decode-sp (assoc meta :conn-scalars nil) data)))
      (is (thrown? Exception (sp/decode-sp (assoc meta :version 99) data)))
      (is (thrown? Exception (sp/decode-sp meta (byte-array 0))))
      (is (thrown? Exception
                   (sp/decode-sp (assoc meta :conn-scalars
                                        (assoc (:conn-scalars meta) :seg-cap 999))
                                 data)))
      (is (thrown? Exception
                   (sp/decode-sp (assoc meta :conn-scalars
                                        (assoc (:conn-scalars meta) :syn-count -1))
                                 data)))
      (is (thrown? Exception (sp/decode-sp (assoc meta :n-columns 0) data)))
      (is (thrown? Exception (sp/decode-sp (assoc meta :rng []) data)))
      (is (thrown? Exception (sp/decode-sp (assoc-in meta [:params :proximal :max-segments] 2)
                                      data))))))

(defn- seg-pres [sp col]
  (let [sg (:proximal-sg sp)
        ^longs sh (:seg-head sg)
        ^longs spv (:syn-pre sg)
        ^longs sn (:syn-next sg)]
    (loop [e (aget sh (long col)) acc []]
      (if (>= e 0)
        (recur (aget sn e) (conj acc (aget spv e)))
        acc))))

(deftest boost-factors-guard-zero-duty-ratio
  (testing "direct boost-factor with disabled duty ratio stays finite"
    (let [v (sp/boost-factor 0.0 1.0 0.0 1.5)]
      (is (and (>= v 1.0) (<= v 1.5)) (str "boost-factor 0 ratio was " v))
      (is (== 1.0 v)))
    (is (== 1.5 (sp/boost-factor 0.0 0.0 0.5 1.5))
        "no active neighbour max still boosts under-active columns")
    (is (== 1.0 (sp/boost-factor 0.0 0.0 0.0 1.5))
        "disabled duty ratio is neutral even with zero neighbour max")
    (is (== 1.0 (sp/boost-factor 0.5 1.0 0.0 1.5))))
  (testing "default boost-active-duty-ratio 0.0 helpers never return NaN/Inf"
    (let [ys [0.0 0.0 0.5 1.0]
          g (sp/boost-factors-global ys {:boost-active-duty-ratio 0.0 :max-boost 1.5})
          l (sp/boost-factors-local ys (sp/make-topography [4]) 1
                                    {:boost-active-duty-ratio 0.0 :max-boost 1.5})
          finite-range? (fn [v] (and (>= (double v) 1.0) (<= (double v) 1.5)))]
      (is (= 4 (count g)))
      (is (= 4 (count l)))
      (is (every? finite-range? g) (str "global boosts " g))
      (is (every? finite-range? l) (str "local boosts " l)))
    (let [g (sp/boost-factors-global [0.0 0.0] {:boost-active-duty-ratio 0.0 :max-boost 1.5})]
      (is (every? #(and (>= (double %) 1.0) (<= (double %) 1.5)) g)))))

(deftest ff-sampling-without-replacement-respects-full-counts
  (testing "global branch samples the full requested count uniquely per column"
    (let [ncols 20
          input-size 200
          frac 0.5
          p (sp/make-sp {:column-dimensions [ncols]
                         :input-size input-size
                         :ff-potential-radius 1.0
                         :ff-init-frac frac})
          sg (:proximal-sg p)
          ^longs ssc (:seg-syn-count sg)
          expect (long (Math/round (* frac (double input-size))))]
      (dotimes [col ncols]
        (let [pres (seg-pres p col)]
          (is (= expect (long (aget ssc col))) (str "column " col " count"))
          (is (= expect (count (set pres))) (str "column " col " unique pres"))
          (is (every? #(<= 0 (long %) (dec input-size)) pres))))))
  (testing "local branch samples without replacement for small and large fracs"
    (let [ncols 10
          input-size 200
          frac 0.2
          p (sp/make-sp {:column-dimensions [ncols]
                         :input-size input-size
                         :ff-potential-radius 0.5
                         :ff-init-frac frac
                         :random-seed 7})
          sg (:proximal-sg p)
          ^longs ssc (:seg-syn-count sg)
          radius (long (* 0.5 (double input-size)))]
      (dotimes [col ncols]
        (let [focus (int (* (double input-size) (/ (double col) (double ncols))))
              lo (max 0 (- focus radius))
              hi (min (dec input-size) (+ focus radius))
              pool-set (set (range lo (inc hi)))
              expect (long (Math/round (* frac (double (count pool-set)))))
              pres (seg-pres p col)]
          (is (= expect (long (aget ssc col)))
              (str "column " col " local count " (aget ssc col) " expected " expect))
          (is (= expect (count (set pres))) (str "column " col " unique local pres"))
          (is (every? #(contains? pool-set (long %)) pres)
              (str "column " col " pres stay in potential pool")))))))

(deftest growth-honors-ff-potential-radius-and-stays-unique
  (let [ncols 4
        input-size 64
        ff-r 0.25
        opts {:column-dimensions [ncols]
              :input-size input-size
              :ff-potential-radius ff-r
              :ff-init-frac 0.25
              :ff-perm-init [0.25 0.30]
              :activation-level 1.0
              :max-boost 1.5
              :proximal {:stimulus-threshold 1 :learn-threshold 1
                         :max-synapse-count 60 :new-synapse-count 12
                         :perm-init 0.25 :perm-connected 0.2
                         :grow? true}}
        p0 (sp/make-sp opts)
        sg0 (:proximal-sg p0)
        ^longs ssc0 (:seg-syn-count sg0)
        initial (mapv #(long (aget ssc0 %)) (range ncols))
        input (long-array (range input-size))
        [p1 _] (sp/step! p0 input true)
        sg1 (:proximal-sg p1)
        ^longs ssc1 (:seg-syn-count sg1)
        radius (long (* ff-r (double input-size)))
        pool (fn [col]
               (let [focus (int (* (double input-size) (/ (double col) (double ncols))))]
                 (set (range (max 0 (- focus radius))
                             (inc (min (dec input-size) (+ focus radius)))))))]
    (is (some #(> (long (aget ssc1 %)) (long (nth initial %))) (range ncols))
        "growth adds synapses to active columns")
    (dotimes [col ncols]
      (let [pres (seg-pres p1 col)]
        (is (= (long (aget ssc1 col)) (count pres)))
        (is (= (count pres) (count (set pres)))
            (str "column " col " keeps unique pres after growth"))
        (is (every? #(contains? (pool col) (long %)) pres)
            (str "column " col " grew outside its potential radius: " pres))))))

(deftest stale-sp-handle-fails-fast
  (let [opts {:column-dimensions [64] :input-dimensions [256] :random-seed 7
              :proximal {:grow? true :max-synapse-count 300 :new-synapse-count 12}}
        gen (fn [seed] (long-array (vec (rng/sample-indices (rng/make-rng seed) 256 20))))
        p0 (sp/make-sp opts)
        [p1 _] (sp/step! p0 (gen 1) true)
        [p2 _] (sp/step! p1 (gen 2) true)]
    (is (thrown-with-msg? Exception #"stale connection handle"
                          (sp/step! p0 (gen 2) true))
        "learning through a stale SP handle throws instead of hanging")
    (doseq [[what f] {"which columns are active" #(sp/active-columns % (gen 3))
                      "a step that learns nothing" #(sp/step! % (gen 3) false)
                      "what a column is connected to" #(sp/column-receptive-field-size (:proximal-sg %) (:input-topography %) 0 0.2)
                      "how far columns inhibit" #(sp/inhibition-radius (:proximal-sg %) (:column-topography %) (:input-topography %) 0.2)}]
      (testing what
        (is (thrown-with-msg? Exception #"stale connection handle" (f p0)) "is not read from arrays that were changed since")
        (is (some? (f p2)))))
    (is (thrown-with-msg? Exception #"stale connection handle" (sp/encode-sp p0))
        "but it is not stored: its arrays are what came afterwards by now, and its numbers are not")))

(defn- seg-perm-map [sp col]
  (let [sg (:proximal-sg sp)
        ^longs sh (:seg-head sg)
        ^longs spv (:syn-pre sg)
        ^longs sn (:syn-next sg)
        ^doubles sper (:syn-perm sg)]
    (loop [e (aget sh (long col)) acc {}]
      (if (>= e 0)
        (recur (aget sn e) (assoc acc (aget spv e) (aget sper e)))
        acc))))

(defn- approx-perm? [a b]
  (and (number? a)
       (number? b)
       (< (Math/abs (- (double a) (double b))) 1e-5)))

(deftest spatial-pooler-inactive-synapses-depress
  (let [opts {:column-dimensions [1]
              :input-size 10
              :ff-potential-radius 1.0
              :ff-init-frac 1.0
              :ff-perm-init [0.5 0.5]
              :activation-level 1.0
              :max-boost 1.0
              :proximal {:stimulus-threshold 1
                         :perm-connected 0.2
                         :perm-inc 0.1
                         :perm-dec 0.05
                         :learn? true
                         :punish? false
                         :grow? false}}
        p0 (sp/make-sp opts)
        initial (seg-perm-map p0 0)
        input (long-array [0 1])
        ;; a long history in which these bits were rare
        p0 (assoc p0 :timestep 1000000)
        [p1 info] (sp/step! p0 input true)
        after1 (seg-perm-map p1 0)]
    (testing "winning column step depresses inactive input synapses"
      (is (= [0] (vec (:active-columns info))))
      (is (= 10 (count initial)))
      (doseq [bit (range 10)]
        (let [before (double (get initial bit))
              after (get after1 bit)]
          (is (approx-perm? 0.5 before))
          (if (< bit 2)
            (is (< (Math/abs (- 0.6 (double after))) 1e-3)
                (str "active synapse " bit " should potentiate"))
            (do
              (is (approx-perm? (- 0.5 0.05) after)
                  (str "inactive synapse " bit " should depress, was " after))
              (is (< (double (or after Double/POSITIVE_INFINITY)) before)
                  (str "inactive synapse " bit " must decrease, was " after)))))))
    (testing "repeated wins saturate active synapses and eliminate inactive ones"
      (let [[pn _] (loop [p p1 n 1]
                     (if (< n 30)
                       (let [[p' _] (sp/step! p input true)]
                         (recur p' (inc n)))
                       [p n]))
            final (seg-perm-map pn 0)]
        (is (approx-perm? 1.0 (get final 0)))
        (is (approx-perm? 1.0 (get final 1)))
        (doseq [bit (range 2 10)]
          (is (not (contains? final bit))
              (str "inactive synapse " bit " should be depressed to removal, was "
                   (get final bit))))))))

(deftest gentle-homeostatic-defaults-and-room-recovery
  (let [d sp/defaults]
    (is (pos? (double (:boost-active-duty-ratio d))))
    (is (pos? (double (:adjust-overlap-duty-ratio d))))
    (is (pos? (double (:float-overlap-duty-ratio d))))
    (is (true? (get-in d [:proximal :grow?])))
    (let [ys [0.0 0.5 1.0]
          boosts (sp/boost-factors-global
                  ys {:boost-active-duty-ratio (:boost-active-duty-ratio d)
                      :max-boost (:max-boost d)})]
      (is (> (double (first boosts)) 1.0) "underactive column receives boost")
      (is (= 1.0 (double (last boosts))) "top-duty column is not boosted")))
  (let [ncols 32 input-size 64
        opt (merge sp/defaults
                   {:column-dimensions [ncols] :input-size input-size
                    :activation-level 0.1 :ff-potential-radius 1.0
                    :ff-init-frac 0.25 :duty-cycle-period 20
                    :boost-active-every 5 :adjust-overlap-every 7
                    :float-overlap-every 6 :random-seed 11})
        r (rng/make-rng 31)
        pat (fn [lo] (sdr/sdr (map #(+ lo %) (rng/sample-indices r 12 32))))
        room-a (vec (repeatedly 80 #(pat 0)))
        room-b (vec (repeatedly 120 #(pat 32)))
        room-b-bits (fn [p] (count (filter #(>= (long %) 32)
                                           (mapcat #(keys (seg-perm-map p %))
                                                   (range ncols)))))
        run (fn [p inputs]
              (reduce (fn [[p acts] in]
                        (let [[p' info] (sp/step! p in)]
                          [p' (into acts (:active-columns info))]))
                      [p #{}] inputs))
        [p-a acts-a] (run (sp/make-sp opt) room-a)
        room-b-before (room-b-bits p-a)
        [p-b acts-b] (run p-a room-b)
        room-b-after (room-b-bits p-b)
        boosts (:boosts p-b)
        syn-counts (:syn-count (:proximal-sg p-b))
        init-syns (long (Math/round (* 0.25 input-size)))]
    (is (seq acts-a))
    (is (some #(not (contains? acts-a %)) acts-b)
        "room switch activates different columns")
    (is (> (reduce max boosts) 1.0)
        "homeostatic boosting engages across rooms")
    (is (<= (long syn-counts) (* ncols init-syns))
        "growth never widens a column beyond its share of the input")
    (is (> room-b-after room-b-before)
        "growth replaces lost synapses with ones for the new room")))

(deftest learning-keeps-inputs-apart
  (testing "patterns that share most of their bits, some of them always on"
    (let [inputs (vec (for [i (range 16)]
                        (vec (sort (concat (range 8)
                                           (for [t (range 4)]
                                             (+ 8 (* 2 t) (if (bit-test i t) 1 0))))))))
          codes (fn [p] (mapv #(vec (:active-columns (second (sp/step! p % false))))
                              inputs))
          distinct-after
          (for [seed (range 4)]
            (let [p0 (sp/make-sp {:column-dimensions [64] :input-size 16
                                  :activation-level 0.125 :random-seed seed
                                  :ff-potential-radius 1.0 :ff-init-frac 0.5
                                  :proximal {:stimulus-threshold 2 :learn-threshold 2}})
                  p (reduce (fn [p i] (first (sp/step! p (inputs (mod (* 7 i) 16)))))
                            p0 (range 800))]
              (count (distinct (codes p)))))]
      (is (every? #(>= % 12) distinct-after) (pr-str distinct-after)))))

(deftest a-column-learns-slower-the-more-it-has-won
  (let [fresh #(sp/make-sp {:column-dimensions [4] :input-size 8 :activation-level 1.0
                            :ff-init-frac 1.0 :ff-perm-init [0.5 0.5]
                            :proximal {:stimulus-threshold 1 :grow? false :perm-inc 0.01
                                       :perm-dec 0.01 :settle-wins 10}})
        rare (fn [i] [(+ 1 (mod i 7))])
        perm (fn [p] (get (seg-perm-map p 0) 1))
        change (fn [p] (let [before (perm p)] (- before (perm (first (sp/step! p (rare 1)))))))
        first-change (change (fresh))
        p (reduce (fn [p i] (first (sp/step! p (rare i)))) (fresh) (range 1 91))
        later-change (change p)]
    (is (pos? first-change))
    (is (< 0.05 (/ later-change first-change) 0.2) "10 / (10 + 91 wins) of the rate")))

(deftest codes-settle-but-new-inputs-are-still-learned
  (let [r (rng/make-rng 5)
        looks (fn [n] (vec (repeatedly n #(vec (sort (rng/sample-indices r 64 16))))))
        old (looks 6) new (looks 6)
        spoil (fn [look] (vec (sort (distinct (concat (drop 4 look) (rng/sample-indices r 64 4))))))
        live (fn [p looks n] (reduce (fn [p i] (first (sp/step! p (spoil (looks (mod i 6)))))) p (range n)))
        codes (fn [p looks] (mapv #(set (:active-columns (second (sp/step! p % false)))) looks))
        shared (fn [as bs] (/ (reduce + (map #(double (count (set/intersection %1 %2))) as bs))
                              (reduce + (map count as))))
        run (fn [settle]
              (let [p (sp/make-sp {:column-dimensions [256] :input-size 64 :activation-level 0.06
                                   :ff-init-frac 0.5
                                   :proximal {:stimulus-threshold 2 :learn-threshold 2 :settle-wins settle}})
                    p (live p old 600) at-600 (codes p old)
                    p (live p old 1200) at-1800 (codes p old)
                    p (live p new 600)
                    p (live p new 600)]
                {:old-kept (shared at-600 at-1800)
                 :new-apart (count (distinct (codes p new)))
                 :new-robust (shared (codes p new) (codes p (mapv spoil new)))}))
        settling (run 20) constant (run nil)]
    (is (< 0.9 (:old-kept settling)))
    (is (= 6 (:new-apart settling)))
    (is (<= (- (:new-robust constant) 0.1) (:new-robust settling)) (pr-str settling constant))))

(deftest constant-bits-teach-nothing
  (let [p0 (sp/make-sp {:column-dimensions [4] :input-size 8 :activation-level 1.0
                        :ff-init-frac 1.0 :ff-perm-init [0.5 0.5]
                        :proximal {:stimulus-threshold 1 :grow? false}})
        steps (take 200 (cycle [[0 1] [0 2]]))
        p (reduce (fn [p in] (first (sp/step! p in))) p0 steps)]
    (is (approx-perm? 0.5 (get (seg-perm-map p 0) 0)))
    (is (= (vec (:input-duty-cycles p))
           (vec (:input-duty-cycles (let [{:keys [meta data]} (sp/encode-sp p)]
                                      (sp/decode-sp meta data)))))
        "input rates survive a checkpoint")
    (is (= [200.0 200.0 200.0 200.0]
           (vec (:wins (let [{:keys [meta data]} (sp/encode-sp p)] (sp/decode-sp meta data))))))))


(deftest decode-sp-defaults-missing-legacy-seg-last-used
  (let [p (sp/make-sp {:column-dimensions [16] :input-size 24})
        {:keys [meta data]} (sp/encode-sp p)
        long-keys (set (map #(keyword (str "conn-" (name %))) sp/conn-long-keys))
        arrays (store/decode-arrays-typed data long-keys)
        legacy-data (store/encode-arrays-mixed
                     (apply dissoc arrays [:conn-seg-last-used :conn-stamp
                                           :conn-syn-free-head]))
        legacy (sp/decode-sp meta legacy-data)
        normal (sp/decode-sp meta data)
        sg (:proximal-sg legacy)]
    (is (some? (:seg-last-used sg)))
    (is (= (long (get-in meta [:conn-scalars :seg-cap]))
           (alength ^longs (:seg-last-used sg)))
        "legacy decoded pooler gets a zero seg-last-used array")
    (is (every? zero? (vec (:seg-last-used sg))))
    (is (some? (:stamp sg)))
    (is (= [-1] (vec (:syn-free-head sg))))
    (let [step (fn [pooler]
                 (first (sp/step! pooler (encode-input (repeat n-in-items 10.0)) false)))
          a (step normal)
          b (step legacy)]
      (is (= (vec (:active-duty-cycles a)) (vec (:active-duty-cycles b))))
      (is (= (vec (:syn-perm (:proximal-sg a)))
             (vec (:syn-perm (:proximal-sg b))))))
    (let [{m1 :meta d1 :data} (sp/encode-sp (sp/decode-sp meta data))
          {m2 :meta d2 :data} (sp/encode-sp legacy)]
      (is (= m1 m2))
      (is (= (vec d1) (vec d2)))
      (is (= (vec d1) (vec (:data (sp/encode-sp (sp/decode-sp m1 d1)))))))))


(deftest decode-sp-rebuilds-missing-segment-links-legacy
  (let [p (sp/make-sp (assoc params :input-size bit-width))
        {:keys [meta data]} (sp/encode-sp p)
        long-keys (set (map #(keyword (str "conn-" (name %))) sp/conn-long-keys))
        arrays (store/decode-arrays-typed data long-keys)
        legacy-data (store/encode-arrays-mixed
                     (apply dissoc arrays
                            [:conn-seg-free-head :conn-cell-seg-head
                             :conn-seg-cell-prev :conn-seg-cell-next]))
        legacy (sp/decode-sp meta legacy-data)
        normal (sp/decode-sp meta data)
        input (encode-input (repeat n-in-items 10.0))
        act-a (first (sp/step! normal input false))
        act-b (first (sp/step! legacy input false))]
    (is (some? (:seg-free-head (:proximal-sg legacy))))
    (is (some? (:cell-seg-head (:proximal-sg legacy))))
    (is (= (vec (:active-columns act-a)) (vec (:active-columns act-b))))
    (let [{m1 :meta d1 :data} (sp/encode-sp legacy)]
      (is (= m1 (:meta (sp/encode-sp (sp/decode-sp m1 d1))))))))


(deftest decode-sp-validates-present-seg-last-used-length
  (let [p (sp/make-sp (assoc params :input-size bit-width))
        {:keys [meta data]} (sp/encode-sp p)
        long-keys (set (map #(keyword (str "conn-" (name %))) sp/conn-long-keys))
        arrays (store/decode-arrays-typed data long-keys)
        short (store/encode-arrays-mixed
               (assoc arrays :conn-seg-last-used (long-array 1)))
        legacy (store/encode-arrays-mixed
                (dissoc arrays :conn-seg-last-used))
        decoded-legacy (sp/decode-sp meta legacy)
        sg (:proximal-sg decoded-legacy)]
    (is (thrown? Exception (sp/decode-sp meta short))
        "present seg-last-used with wrong length is rejected")
    (is (some? sg))
    (is (= (long (:seg-cap sg)) (alength ^longs (:seg-last-used sg)))
        "missing legacy seg-last-used defaults to seg-cap zeros")
    (is (every? zero? (vec (:seg-last-used sg))))
    (is (some? (sp/decode-sp meta data))
        "valid roundtrip still decodes")))

(defn- quarters
  "One of sixteen inputs: four quarters that are dark or bright, plus eight
  bits that are always on and sixteen never used. Inputs differing in one quarter are very similar."
  [i]
  (vec (concat (mapcat (fn [q] (let [b (+ (* 4 q) (if (bit-test i q) 2 0))] [b (inc b)]))
                       (range 4))
               (range 16 24))))

(defn- quarters-pooler [seed]
  (sp/make-sp {:column-dimensions [64] :input-size 40 :activation-level 0.125
               :ff-init-frac 0.5 :random-seed seed
               :proximal {:stimulus-threshold 2 :learn-threshold 2}}))

(deftest codes-of-familiar-inputs-settle-while-learning-stays-on
  (let [changes (for [seed [42 7 11]]
                  (let [r (rng/make-rng (+ 9 seed))]
                    (loop [p (quarters-pooler seed) i 0 codes {} changed 0]
                      (if (= i 1800)
                        changed
                        (let [c (rng/next-int! r 16)
                              [p info] (sp/step! p (long-array (quarters c)) true)
                              code (vec (:active-columns info))]
                          (recur p (inc i) (assoc codes c code)
                                 (if (and (>= i 1200) (not= code (codes c code)))
                                   (inc changed) changed)))))))]
    (is (< (/ (reduce + changes) 1800.0) 0.05) (str "changes per seed " (vec changes)))))

(deftest a-pooler-still-grows-connections-to-new-inputs
  (let [p (sp/make-sp {:column-dimensions [16] :input-size 40 :activation-level 0.25
                       :ff-init-frac 0.25 :random-seed 3
                       :proximal {:stimulus-threshold 1 :learn-threshold 1}})
        input (long-array (range 20))
        strength (fn [[_ info]] (reduce + (map #(aget ^longs (:overlaps info) %)
                                               (:active-columns info))))
        before (strength (sp/step! p input false))
        ;; other inputs in between, or the bits would count as always on
        trained (reduce (fn [p i] (first (sp/step! p (if (even? i) input (long-array (range 20 40))) true)))
                        p (range 60))]
    (is (> (strength (sp/step! trained input false)) (* 1.5 before)))))

(deftest a-pooler-that-learns-nothing-has-one-code-for-each-input-set
  (let [code (partial sp/fixed-columns {:columns 1024 :active 40 :seed 5})
        shared (fn [a b] (count (set/intersection (set (code a)) (set (code b)))))
        r (rng/make-rng 3)
        some-inputs (fn [n] (rng/sample-indices r 200 n))]
    (is (= [] (code [])))
    (doseq [n [1 2 3 7 10 39 40 41 150] :let [inputs (some-inputs n)]]
      (testing (str n " inputs")
        (is (= 40 (count (distinct (code inputs)))))
        (is (= (sort (code inputs)) (code inputs)))
        (is (every? #(< -1 % 1024) (code inputs)))
        (is (= (code inputs) (code (reverse inputs)) (code (concat inputs inputs)) (code (long-array inputs)))
            "whatever their order, and however often they are told")
        (is (not= (code inputs) (sp/fixed-columns {:columns 1024 :active 40 :seed 6} inputs)))))
    (testing "each input has as many columns as the others, whoever they are"
      (doseq [[n least] [[2 18] [4 28] [10 34] [20 36]]
              :let [[one & others :as inputs] (some-inputs (inc n)) before (vec (cons one (butlast others))) after (vec (rest inputs))]]
        (is (<= least (shared before after) (+ 2 (- 40 (quot 40 n)))) (str "one of " n " is another"))))
    (testing "of too many inputs the last ones by a drawn order have none"
      (let [inputs (some-inputs 100) told (filter #(not= (code inputs) (code (remove #{%} inputs))) inputs)]
        (is (= 40 (count told)))
        (is (= (code told) (code inputs)))))
    (testing "of so few columns so many can not be active"
      (is (thrown? Exception (sp/fixed-columns {:columns 8 :active 9 :seed 5} [1])))
      (is (thrown? Exception (sp/fixed-columns {:columns 8 :active 0 :seed 5} [1]))))))
