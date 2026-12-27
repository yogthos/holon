(ns holon.lattice.store-test
  (:require [clojure.java.io :as io]
            [clojure.test :refer [deftest is testing]]
            [holon.lattice.model :as lat]
            [holon.lattice.store :as lst]
            [holon.store :as store]))

(defn- test-structure []
  {:nodes [{:id "p" :kind :country :level 1 :children ["c1" "c2"] :neighbors []}
           {:id "c1" :kind :dyad :level 0 :neighbors ["c2"]}
           {:id "c2" :kind :dyad :level 0 :neighbors ["c1"]}]})

(defn- observe-train [m n start]
  (reduce (fn [mm t]
            (let [a (double-array [(+ 0.5 (double (mod t 3))) (+ 1.0 (double (mod t 4)))
                                   (if (zero? (mod t 5)) 2.0 0.5) 0.0 1.0 2.0])
                  b (double-array [(double (+ 1 (mod t 2))) 0.0 0.0 0.0 0.0 0.5])
                  c (double-array [(double (mod t 3)) (double (+ 1 (mod t 3))) 0.0 0.0 0.0 1.0])]
              (lat/observe! mm t {"p" a "c1" b "c2" c})))
          m (range start (+ start n))))

(defn- bit-equal ^boolean [a b]
  (cond
    (and (instance? (Class/forName "[D") a) (instance? (Class/forName "[D") b))
    (and (= (alength ^doubles a) (alength ^doubles b))
         (every? true? (for [i (range (alength ^doubles a))]
                         (= (Double/doubleToLongBits (aget ^doubles a i))
                            (Double/doubleToLongBits (aget ^doubles b i))))))
    (and (instance? (Class/forName "[J") a) (instance? (Class/forName "[J") b))
    (and (= (alength ^longs a) (alength ^longs b))
         (every? true? (for [i (range (alength ^longs a))]
                         (= (aget ^longs a i) (aget ^longs b i)))))
    (and (instance? (Class/forName "[I") a) (instance? (Class/forName "[I") b))
    (and (= (alength ^ints a) (alength ^ints b))
         (every? true? (for [i (range (alength ^ints a))]
                         (= (aget ^ints a i) (aget ^ints b i)))))
    :else
    (if (and (some? a) (some? b)) (= a b) (and (nil? a) (nil? b)))))

(defn- map-arrays-equal? [a b]
  (and (= (set (keys a)) (set (keys b)))
       (every? (fn [k] (bit-equal (get a k) (get b k))) (keys a))))

(defn- forecast-bit-equal? [a b]
  (and (= (set (keys a)) (set (keys b)))
       (every? (fn [id] (map-arrays-equal? (get a id) (get b id))) (keys a))))

(defn- models-bit-equal? [a b]
  (and (= (:bin a) (:bin b))
       (= (:stats a) (:stats b))
       (= (:unit a) (:unit b))
       (= (:config a) (:config b))
       (= (mapv :id (:nodes a)) (mapv :id (:nodes b)))
       (every? true?
               (for [x (:nodes a) y (:nodes b) :when (= (:id x) (:id y))]
                 (every? (fn [k] (bit-equal (get x k) (get y k)))
                         (concat [:id :kind :level :parents :neighbors :children
                                  :sources :kinds :k]
                                 lst/saved-double-keys lst/saved-long-keys
                                 [:src :child-idx]))))
       (or (nil? (:pool a)) (nil? (:pool b))
           (and (= (:mu a) (:mu b))
                (= (set (keys (:shares a))) (set (keys (:shares b))))
                (every? true? (for [k (keys (:shares a))]
                                (bit-equal (get-in a [:pool :shares k])
                                           (get-in b [:pool :shares k]))))))))

(deftest store-round-trip-includes-calibration-dispersion-cusum-and-continues
  (let [m0 (lat/create (test-structure) {:channels 6 :cusum-enabled true :cusum-h 2.0 :cusum-disp-power 0.0})
        ;; first ten bins train, then a shift to trigger CUSUM and
        ;; fractional channels fill exceedance/coverage calibration
        m (observe-train m0 12 0)
        m (reduce (fn [mm t]
                    (let [a (double-array [4.0 3.5 2.0 1.0 1.0 3.0])
                          b (double-array [10.0 0.5 0.5 0.0 0.0 1.0])
                          c (double-array [6.0 1.5 0.5 0.0 0.0 2.0])]
                      (lat/observe! mm t {"p" a "c1" b "c2" c})))
                  m (range 12 42))
        n-p (lat/node m "p")
        _ (is (some #(pos? (aget ^doubles (:cal-n (lat/node m %)) 0)) ["p" "c1" "c2"]))
        _ (is (some #(> (aget ^doubles (:res-total (lat/node m %)) 0) 0.0) ["p" "c1" "c2"]))
        _ (is (some #(not= 1.0 (aget ^doubles (:disp (lat/node m %)) 0)) ["p" "c1" "c2"]))
        _ (is (some #(or (>= (aget ^longs (:regime-flag (lat/node m %)) 0) 0)
                         (pos? (aget ^doubles (:regime-strength (lat/node m %)) 0)))
                    ["p" "c1" "c2"]))
        s (store/memory-store)
        _ (lst/save-model! s m)
        back (lst/load-model s)]
    (is (models-bit-equal? m back) "learned arrays round-trip bit-exact")
    (is (= (aget ^doubles (:mu (lat/node m "p")) 0)
           (aget ^doubles (:mu (lat/node back "p")) 0)))
    (testing "forecast is identical after round-trip"
      (let [fa (lat/forecast m {:sims 32 :seed 7 :horizon 4 :samples? true})
            fb (lat/forecast back {:sims 32 :seed 7 :horizon 4 :samples? true})]
        (is (= (set (keys fa)) (set (keys fb))))
        (doseq [id (keys fa) c (range 6)]
          (is (bit-equal (get-in fa [id :samples c]) (get-in fb [id :samples c]))))))
    (testing "continuing after load matches continuing the original bit-exact"
      (let [m1 (observe-train m 6 42)
            b1 (observe-train back 6 42)]
        (is (models-bit-equal? m1 b1))
        (let [fa (lat/forecast m1 {:sims 16 :seed 3 :horizon 2})
              fb (lat/forecast b1 {:sims 16 :seed 3 :horizon 2})]
          (is (forecast-bit-equal? fa fb))))
      (testing "restructure carries saved pool/state and saves cleanly"
        (let [new-st {:nodes [{:id "p" :kind :country :level 1 :children ["c1"] :neighbors []}
                              {:id "c1" :kind :dyad :level 0 :neighbors []}]}
              m2 (lat/restructure m new-st)
              b2 (lat/restructure back new-st)]
          (is (models-bit-equal? m2 b2)))))))

(deftest store-file-and-dropped-node-deletion
  (let [m (observe-train (lat/create (test-structure) {:channels 6}) 10 0)
        path (str (java.io.File/createTempFile "holon-lattice-store-test" ".bin"))
        _ (io/delete-file path true)]
    (try
      (lst/save-model! (store/file-store path) m)
      (let [back (lst/load-model (store/file-store path))]
        (is (models-bit-equal? m back)))
      (let [m2 (lat/restructure m {:nodes [{:id "p" :kind :country :level 1 :children ["c1"] :neighbors []}
                                           {:id "c1" :kind :dyad :level 0 :neighbors []}
                                           {:id "new" :kind :dyad :level 0 :neighbors []}]})
            s (store/file-store path)]
        (lst/save-model! s m2)
        (is (= #{"p" "c1" "new"} (set (store/node-ids s))))
        (is (nil? (lst/load-model (store/memory-store))) "empty store loads nil")
        (is (models-bit-equal? m2 (lst/load-model s))))
      (finally
        (io/delete-file path true)
        (io/delete-file (str path ".part") true)))))

(deftest store-kind-fn-and-malformed-inputs
  (let [m (observe-train
           (lat/create (test-structure)
                       {:channels 6 :kind-fn (fn [id] (if (clojure.string/starts-with? id "c") :dyad :country))})
           4 0)
        s (store/memory-store)]
    (lst/save-model! s m)
    (let [back (lst/load-model s)]
      (is (= :country (:kind (lat/node back "p"))))
      (is (= :dyad (:kind (lat/node back "c1"))))
      (is (not (contains? (:config back) :kind-fn)))
      (is (models-bit-equal? (assoc m :config (dissoc (:config m) :kind-fn))
                             back))))
  (testing "corrupt header or row is rejected"
    (let [s (store/memory-store)]
      (store/write! s {:header {:format 99}} [] [])
      (is (thrown? Exception (lst/load-model s))))
    (let [s (store/memory-store)
          m (lat/create (test-structure) {:channels 6})]
      (lst/save-model! s m)
      (let [row (first (store/read-nodes s nil))
            bad (update row :data (fn [^bytes b] (java.util.Arrays/copyOf b 12)))]
        (store/write! s {} [bad] [])
        (is (thrown? Exception (lst/load-model s))))))
  (testing "row blob from another shape is rejected"
    (let [s (store/memory-store)
          m (lat/create (test-structure) {:channels 6})
          other (lat/create {:nodes [{:id "p" :kind :country :level 1 :neighbors [] :children []}]}
                            {:channels 2})
          other-row (first (lst/rows other))]
      (lst/save-model! s m)
      (store/write! s {} [(assoc other-row :id "p")] [])
      (is (thrown? Exception (lst/load-model s))))))


(deftest store-round-trip-preserves-observe-unit
  (let [m0 (lat/create {:nodes [{:id "a" :level 0}]}
                       {:channels 1 :disp-update :constant-rate})
        m (reduce (fn [mm t]
                    (lat/observe! mm t {"a" (double-array [(double (mod t 3))])}
                                  {:unit 2.5}))
                  m0 (range 8))
        s (store/memory-store)
        _ (lst/save-model! s m)
        back (lst/load-model s)]
    (is (= 2.5 (:unit m) (:unit back)))
    (is (models-bit-equal? m back))
    (let [fa (lat/forecast m {:sims 8 :seed 3 :horizon 2})
          fb (lat/forecast back {:sims 8 :seed 3 :horizon 2})]
      (is (forecast-bit-equal? fa fb)))))

(deftest decode-into-reports-missing-and-extra-correctly
  (let [mu (double-array [1.0])
        lam (double-array [2.0])
        e1 (try (lst/decode-into! {:id "x" :mu mu}
                                  (store/encode-arrays-mixed {:mu mu :lam lam}))
                nil
                (catch Exception e e))
        e2 (try (lst/decode-into! {:id "x" :mu mu :lam lam}
                                  (store/encode-arrays-mixed {:mu mu}))
                nil
                (catch Exception e e))]
    (is (some? e1))
    (is (= #{:lam} (set (:extra (ex-data e1))))
        (str "extra keys are keys present in stored data but not the node: " (ex-data e1)))
    (is (= #{} (set (:missing (ex-data e1)))))
    (is (some? e2))
    (is (= #{:lam} (set (:missing (ex-data e2))))
        (str "missing keys are keys the node needs but stored data lacks: " (ex-data e2)))
    (is (= #{} (set (:extra (ex-data e2)))))))

(deftest store-format-version-rejects-legacy-and-new-roundtrips
  (let [m (observe-train (lat/create (test-structure) {:channels 6}) 4 0)]
    (is (= 3 lst/format-version))
    (is (= lst/format-version (:format (lst/header m))))
    (let [s (store/memory-store)]
      (lst/save-model! s m)
      (is (= lst/format-version (:format (store/read-part s :header))))
      (is (models-bit-equal? m (lst/load-model s)))
      (testing "legacy pre-per-channel-ta format-1 header is rejected explicitly"
        (store/write! s {:header (assoc (lst/header m) :format 1)} (lst/rows m) [])
        (let [e (try (lst/load-model s) nil (catch Exception ex ex))]
          (is (some? e))
          (is (= 1 (:format (ex-data e))))
          (is (= lst/format-version (:expected (ex-data e))))
          (is (re-find #"format" (str (ex-message e))))))
      (testing "legacy ta shape under a current header is a clean shape error"
        (let [pnode (lat/node m "p")
              k (long (:k pnode))
              sc (* (count (get-in m [:config :decays]))
                    (long (get-in m [:config :channels])))
              legacy-ta (java.util.Arrays/copyOf ^doubles (:ta pnode) (int (* k sc)))
              bad-node (assoc pnode :ta legacy-ta)
              bad-data (lst/encode-node bad-node)
              rows (mapv (fn [row]
                           (if (= (:id row) "p")
                             (assoc row :data bad-data)
                             row))
                         (lst/rows m))]
          (store/write! s {:header (lst/header m)} rows [])
          (let [e (try (lst/load-model s) nil (catch Exception ex ex))]
            (is (some? e))
            (is (= "p" (:id (ex-data e))))
            (is (= :ta (:key (ex-data e))))))))))

(deftest store-loads-legacy-format-2-without-child-coobs
  (let [m (observe-train (lat/create (test-structure) {:channels 6}) 4 0)
        s (store/memory-store)
        node-arrays (var-get (resolve 'holon.lattice.store/node-arrays))
        rows (mapv (fn [row]
                     (let [node (lat/node m (:id row))
                           data (store/encode-arrays-mixed
                                 (dissoc (node-arrays node) :child-coobs))]
                       (assoc row :data data)))
                   (lst/rows m))]
    (store/write! s {:header (assoc (lst/header m) :format 2)} rows [])
    (let [back (lst/load-model s)]
      (is (some? back))
      (is (every? #(every? zero? (vec (:child-coobs %)))
                  (:nodes back)))
      (is (= (:config m) (:config back)))
      (is (= (count (:nodes m)) (count (:nodes back)))))))

(deftest link-child-parent-order-survives-store-reload
  (let [m0 (lat/create {:nodes [{:id "f" :level 0}
                                {:id "z" :level 1}
                                {:id "a" :level 1}]}
                       {:channels 1})
        m1 (lat/link-child! m0 "z" "f")
        m2 (lat/link-child! m1 "a" "f")
        fnode (lat/node m2 "f")]
    (is (= ["z" "a"] (vec (:parents fnode)))
        "parents append in link order, not lexicographic order")
    (is (= ["f" "z" "a"] (vec (:sources fnode))))
    (let [s (store/memory-store)]
      (lst/save-model! s m2)
      (let [back (lst/load-model s)
            bf (lat/node back "f")]
        (is (= ["z" "a"] (vec (:parents bf))))
        (is (= ["f" "z" "a"] (vec (:sources bf)))
            "stored sources match regenerated sources on reload")))))


(deftest store-round-trip-preserves-perceptual-child-coobservations
  (let [struct {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                        {:id "c1" :level 0}
                        {:id "c2" :level 0}]}
        m (reduce (fn [model t]
                    (let [ch (if (even? (long t)) "c1" "c2")]
                      (lat/observe! model t
                                    {"p" (double-array [2.0])
                                     ch (double-array [2.0])}
                                    {:active ["p" ch]
                                     :observation-mode :perceptual})))
                  (lat/create struct {:channels 1 :forecast-mode :posterior-nb})
                  (range 20))
        s (store/memory-store)
        _ (lst/save-model! s m)
        back (lst/load-model s)]
    (is (= [10.0 10.0] (vec (:child-coobs (lat/node m "p")))))
    (is (= (vec (:child-coobs (lat/node m "p")))
           (vec (:child-coobs (lat/node back "p")))))
    (is (models-bit-equal? m back))
    (is (forecast-bit-equal? (lat/forecast m {:sims 64 :seed 5 :horizon 2})
                             (lat/forecast back {:sims 64 :seed 5 :horizon 2})))))

(deftest store-round-trip-preserves-action-conditioned-effects
  (let [m0 (lat/create {:nodes [{:id "dst" :level 0}]}
                       {:channels 1 :action-count 2 :action-prior-weight 2.0
                        :action-forget 0.95})
        m (reduce (fn [mm t]
                    (let [a (mod t 2)
                          y (if (zero? a) 4.0 1.0)]
                      (lat/observe! mm t {"dst" (double-array [y])} {:action a})))
                  m0 (range 150))
        s (store/memory-store)
        _ (lst/save-model! s m)
        back (lst/load-model s)]
    (is (models-bit-equal? m back)
        "action conditioning arrays and config round-trip bit-exact")
    (is (= (lat/action-multiplier m "dst" 0 0)
           (lat/action-multiplier back "dst" 0 0)))
    (is (= (lat/action-multiplier m "dst" 0 1)
           (lat/action-multiplier back "dst" 0 1)))
    (is (forecast-bit-equal? (lat/forecast m {:sims 32 :seed 5 :action 0})
                             (lat/forecast back {:sims 32 :seed 5 :action 0})))))
