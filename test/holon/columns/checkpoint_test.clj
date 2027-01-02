(ns holon.columns.checkpoint-test
  (:require [clojure.java.io :as io]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.checkpoint :as ck]
            [holon.columns.connections :as conn]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.store :as store]
            [holon.store.sqlite :as sqlite]))

(defn- trained-pair []
  (let [r (rng/make-rng 77)
        cols (fn [] (vec (sort (rng/sample-indices r 64 6))))
        basal (fn [] (vec (sort (rng/sample-indices r 64 5))))
        apical (fn [] (vec (sort (rng/sample-indices r 64 5))))
        m0 (tm/pair-memory {:column-count 64 :basal-input-size 64 :apical-input-size 64
                            :cells-per-column 4 :min-threshold 3 :activation-threshold 3
                            :reduced-basal-threshold 3 :sample-size 5
                            :initial-permanence 0.5 :connected-permanence 0.6
                            :permanence-increment 0.1 :permanence-decrement 0.02
                            :seed 11})
        data (vec (for [_ (range 12)] [(cols) (basal) (apical)]))]
    (reduce (fn [m [c b a]] (tm/compute-pair m c b a nil nil true)) m0 data)))

(defn- trained-seq []
  (let [r (rng/make-rng 78)
        pat (fn [] (vec (sort (rng/sample-indices r 64 6))))
        m0 (tm/sequence-memory {:column-count 64 :apical-input-size 64
                                :cells-per-column 4 :min-threshold 3 :activation-threshold 3
                                :reduced-basal-threshold 3 :sample-size 5
                                :initial-permanence 0.5 :connected-permanence 0.6
                                :permanence-increment 0.1 :permanence-decrement 0.02
                                :seed 12})
        seqs (vec (repeatedly 4 #(vec (repeatedly 8 pat))))]
    (reduce (fn [m _]
              (reduce (fn [m seq]
                        (tm/reset (reduce (fn [m p] (tm/compute m p nil nil true)) m seq)))
                      m seqs))
            m0 (range 4))))

(defn- state-summary [m]
  {:active (vec (tm/get-active-cells m))
   :predicted (vec (tm/get-predicted-cells m))
   :next-predicted (vec (tm/get-next-predicted-cells m))
   :seg-count (get-in m [:basal :seg-count])
   :syn-count (get-in m [:basal :syn-count])
   :basal-syn-perm (vec (get-in m [:basal :syn-perm]))
   :apical-syn-perm (vec (get-in m [:apical :syn-perm]))
   :dead (:dead m)})

(defn- check-round-trip [store]
  (let [tm (trained-seq)
        _ (ck/save-tm! store "tm-seq" tm)
        back (ck/load-tm store "tm-seq")
        next-pats (let [r (rng/make-rng 999)]
                    (vec (repeatedly 5 #(vec (sort (rng/sample-indices r 64 6))))))
        continue (fn [m]
                   (reduce (fn [m p] (tm/compute m p nil nil true)) m next-pats))]
    (is (some? back))
    (is (= (state-summary tm) (state-summary back)) "restored state equals the saved state")
    (let [a (continue tm)
          b (continue back)]
      (is (= (state-summary a) (state-summary b)) "restored model continues identically"))))

(deftest round-trip-memory-store
  (check-round-trip (store/memory-store)))

(deftest round-trip-file-store
  (let [path (str (java.io.File/createTempFile "holon-tm-checkpoint" ".bin"))]
    (io/delete-file path true)
    (try
      (check-round-trip (store/file-store path))
      (finally (io/delete-file path true)
               (io/delete-file (str path ".part") true)))))

(deftest round-trip-sqlite-store
  (let [db (sqlite/open ":memory:")]
    (try
      (check-round-trip (sqlite/sqlite-store db))
      (finally (sqlite/close db)))))

(deftest pair-memory-round-trip
  (let [s (store/memory-store)
        m (trained-pair)
        _ (ck/save-tm! s "tm-pair" m)
        back (ck/load-tm s "tm-pair")]
    (is (= (state-summary m) (state-summary back)))
    (is (= (vec (:apical-potential-overlaps m)) (vec (:apical-potential-overlaps back))))))

(deftest only-the-memory-that-learned-last-is-stored
  (doseq [[what trained on] [["pair" trained-pair #(tm/compute-pair % [1 2 3 4 5 6] [1 2 3 4 5] [1 2 3 4 5] nil nil true)]
                             ["sequence" trained-seq #(tm/compute % [1 2 3 4 5 6] nil nil true)]]]
    (testing what
      (let [before (trained) after (on before) store (store/memory-store)]
        (is (thrown-with-msg? Exception #"stale TM handle" (ck/encode-tm before)) "its arrays are what came afterwards by now, and its numbers are not")
        (is (thrown-with-msg? Exception #"stale TM handle" (ck/save-tm! store "tm-old" before)))
        (is (nil? (ck/load-tm store "tm-old")) "nothing was written")
        (is (= (state-summary after) (state-summary (let [{:keys [meta data]} (ck/encode-tm after)] (ck/decode-tm meta data)))))))))

(deftest checkpoint-rejects-bad-versions-and-truncated-shapes
  (let [s (store/memory-store)
        m (trained-pair)
        {:keys [meta data]} (ck/encode-tm m)]
    (is (= ck/checkpoint-version (:version meta)))
    (testing "version must be present and supported"
      (is (thrown? Exception (ck/decode-tm (dissoc meta :version) data)))
      (is (thrown? Exception (ck/decode-tm (assoc meta :version 999) data))))
    (testing "missing connection metadata is refused instead of defaulting to zero capacity"
      (is (thrown? Exception (ck/decode-tm (dissoc meta :conn-meta) data)))
      (is (thrown? Exception (ck/decode-tm (update meta :conn-meta dissoc :basal) data)))
      (is (thrown? Exception (ck/decode-tm (assoc-in meta [:conn-meta :basal :seg-cap] 0) data))))
    (testing "inconsistent array lengths are refused"
      (let [arrays (store/decode-arrays data)
            short (assoc arrays :basal-cell-seg-count (double-array 1))]
        (is (thrown? Exception (ck/decode-tm meta (store/encode-arrays short)))))
      (let [arrays (store/decode-arrays data)
            missing (dissoc arrays :basal-syn-perm)]
        (is (thrown? Exception (ck/decode-tm meta (store/encode-arrays missing))))))
    (testing "a bad rng/dead list is refused"
      (is (thrown? Exception (ck/decode-tm (assoc meta :rng []) data)))
      (is (thrown? Exception (ck/decode-tm (assoc meta :dead [999999]) data))))))

(deftest encoded-tm-blob-decodes-generically-and-typed
  (let [m (trained-pair)
        {:keys [meta data]} (ck/encode-tm m)
        doubles (store/decode-arrays data)
        long-keys (into (set (map #(keyword (str "tm-" (name %))) ck/tm-long-keys))
                        (for [side [:basal :apical] k ck/conn-long-keys]
                          (keyword (str (name side) "-" (name k)))))
        typed (store/decode-arrays-typed data long-keys)]
    (is (= (set (keys doubles)) (set (keys typed))))
    (is (every? #(= (mapv double (vec (get typed %))) (vec (get doubles %))) (keys typed)))
    (testing "malformed data is rejected by decode-tm"
      (is (thrown? Exception (ck/decode-tm meta (store/encode-arrays-mixed {:bogus (long-array [1])}))))
      (is (thrown? Exception (ck/decode-tm meta (java.util.Arrays/copyOf ^bytes data 16)))))))

(deftest derived-posting-links-keep-checkpoint-layout-and-continue
  (let [m (trained-pair)
        {:keys [meta data]} (ck/encode-tm m)
        arrays (store/decode-arrays data)
        back (ck/decode-tm meta data)]
    (testing "checkpoint layout stays version-1 with no serialized derived array"
      (is (= ck/checkpoint-version (:version meta)))
      (is (not (contains? arrays :basal-syn-pre-prev)))
      (is (not (contains? arrays :apical-syn-pre-prev)))
      (is (not (contains? (:basal m) :syn-pre-prev))
          "fresh connections keep derived reverse links out of the map")
      (is (= (set (keys (:basal m))) (set (keys (:basal back))))
          "decoded connection maps have the same keys as fresh maps"))
    (testing "decoded connections rebuild posting links lazily and continue bit-identically"
      (let [step (fn [model]
                   (let [basal (:basal model)
                         segs (long-array (vec (range (long (:seg-count basal)))))
                         b1 (conn/adjust-synapses basal segs (long-array 0) 0.0 -1.0)
                         r (rng/make-rng 555)
                         b2 (conn/grow-synapses-to-sample b1 r segs
                                                          (long-array (vec (range 16))) 3 0.4)]
                     (assoc model :basal b2)))
            a (step m)
            b (step back)]
        (doseq [k [:seg-count :syn-count :seg-cell :seg-head :seg-syn-count :syn-pre
                   :syn-perm :syn-next :syn-seg :syn-pre-next :pre-head
                   :syn-free-head :mask :stamp]]
          (let [va (get-in a [:basal k])
                vb (get-in b [:basal k])]
            (is (= (if (number? va) va (vec va))
                   (if (number? vb) vb (vec vb)))
                (str "basal " k " continues identically after decode"))))
        (let [act-a (conn/activity (:basal a) (long-array (vec (range 16))) 0.5)
              act-b (conn/activity (:basal b) (long-array (vec (range 16))) 0.5)]
          (is (= (vec (:potential act-a)) (vec (:potential act-b))))
          (is (= (vec (:connected act-a)) (vec (:connected act-b)))))))))

(deftest action-conditioned-tm-roundtrip-preserves-lru-and-action-state
  (let [params {:column-count 8 :cells-per-column 2 :min-threshold 2
                :activation-threshold 2 :reduced-basal-threshold 2
                :sample-size 4 :initial-permanence 0.5 :connected-permanence 0.6
                :permanence-increment 0.1 :permanence-decrement 0.02
                :max-segments-per-cell 3 :action-input-size 2 :seed 5
                :apical-input-size 0}
        step (fn [m pat act]
               (tm/compute-action m {:active-columns pat :apical-input (long-array 0)
                                     :action-sdr [act] :learn? true}))
        m (reduce (fn [m i]
                    (let [p [(mod (* i 3) 8) (mod (+ (* i 3) 2) 8)]]
                      (step (step m p 0) [(mod (inc (* i 3)) 8)] 1)))
                  (tm/sequence-memory params) (range 8))
        s (store/memory-store)
        _ (ck/save-tm! s "tm-action" m)
        back (ck/load-tm s "tm-action")]
    (is (= (long (:lru-step m)) (long (:lru-step back))))
    (is (= (vec (:prev-action-input m)) (vec (:prev-action-input back))))
    (is (= (vec (:seg-last-used (:basal m)))
           (vec (:seg-last-used (:basal back)))))
    (let [p [0 1]
          a (step m p 0)
          b (step back p 0)]
      (is (= (vec (tm/get-next-predicted-cells a))
             (vec (tm/get-next-predicted-cells b)))))))


(deftest segment-free-list-checkpoint-round-trip
  (let [base (trained-pair)
        basal (:basal base)
        live (vec (for [i (range (long (:seg-count basal)))
                        :when (>= (aget ^longs (:seg-cell basal) (long i)) 0)]
                    i))
        [_ d1 d2] (take 3 live)
        basal1 (conn/destroy-segment basal d1)
        basal2 (conn/destroy-segment basal1 d2)
        m (assoc base :basal basal2)
        {:keys [meta data]} (ck/encode-tm m)
        back (ck/decode-tm meta data)]
    (is (= (vec (:seg-free-head (:basal m)))
           (vec (:seg-free-head (:basal back))))
        "free-list head round-trips")
    (is (= (vec (:cell-seg-head (:basal m)))
           (vec (:cell-seg-head (:basal back))))
        "per-cell segment links round-trip")
    (is (= (vec (:seg-cell-prev (:basal m)))
           (vec (:seg-cell-prev (:basal back)))))
    (is (= (vec (:seg-cell-next (:basal m)))
           (vec (:seg-cell-next (:basal back)))))
    (let [[a ids-a] (conn/create-segments (:basal m) [0])
          [b ids-b] (conn/create-segments (:basal back) [0])]
      (is (= (vec ids-a) (vec ids-b))
          "restored connection reuses the same free segment slot")
      (is (= (long (:seg-count a)) (long (:seg-count b))))
      (is (= (vec (:seg-cell a)) (vec (:seg-cell b))))
      (is (= (vec (:seg-head a)) (vec (:seg-head b)))))))

(deftest legacy-checkpoint-without-segment-links-rebuilds-on-decode
  (let [m (trained-pair)
        basal (:basal m)
        live (vec (for [i (range (long (:seg-count basal)))
                        :when (>= (aget ^longs (:seg-cell basal) (long i)) 0)]
                    i))
        [d1 d2] (take 2 live)
        m (assoc m :basal (-> basal
                              (conn/destroy-segment d1)
                              (conn/destroy-segment d2)))
        {:keys [meta data]} (ck/encode-tm m)
        long-keys (into (set (map #(keyword (str "tm-" (name %))) ck/tm-long-keys))
                        (for [side [:basal :apical] k ck/conn-long-keys]
                          (keyword (str (name side) "-" (name k)))))
        arrays (store/decode-arrays-typed data long-keys)
        legacy-data (store/encode-arrays-mixed
                     (apply dissoc arrays
                            [:basal-seg-free-head :basal-cell-seg-head
                             :basal-seg-cell-prev :basal-seg-cell-next
                             :apical-seg-free-head :apical-cell-seg-head
                             :apical-seg-cell-prev :apical-seg-cell-next]))
        back (ck/decode-tm meta legacy-data)]
    (is (some? (:seg-free-head (:basal back))))
    (is (some? (:cell-seg-head (:basal back))))
    (is (= (alength ^longs (:seg-cell-prev (:basal back)))
           (alength ^longs (:seg-cell (:basal back)))))
    (let [b2 (-> (:basal back)
                 (conn/destroy-segment (first live))
                 (conn/destroy-segment (second live)))
          b3 (first (conn/create-segments b2 [0]))]
      (is (>= (long (:seg-count b3)) 0))
      (is (= (alength ^longs (:seg-cell-prev b3))
             (alength ^longs (:seg-cell b3))))
      (is (= (alength ^longs (:cell-seg-head b3))
             (long (:num-cells b3)))))))
