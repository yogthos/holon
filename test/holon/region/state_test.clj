(ns holon.region.state-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.state :as st]
            [holon.region.ids :as ids]
            [holon.region.schema :as schema]
            [holon.region.calibration :as cal]
            [holon.region.checkpoint :as cp]
            [holon.region.belief :as belief]
            [holon.bench.s1c-c0-fixtures :as fx]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- error-of [f]
  (try
    (f)
    nil
    (catch Throwable e
      (or (:error (ex-data e)) (ex-message e)))))

(defn- enc [s] (cp/encode (cp/checkpoint s)))

(deftest shared-event-counter-empty-batches-and-epochs
  (let [s0 (st/make-state {:seed 1})
        s1 (st/commit s0 {})
        s2 (st/commit s1 {})
        s3 (st/step s2 {})]
    (is (= 0 (:observation-epoch s0) (:stream-event-index s0)))
    (is (= 0 (:region-map-epoch s0) (:output-epoch s0)))
    (is (= 1 (:observation-epoch s1) (:stream-event-index s1) (:last-event-index s1)))
    (is (= 2 (:observation-epoch s2) (:stream-event-index s2) (:last-event-index s2)))
    (is (= 3 (:observation-epoch s3) (:stream-event-index s3) (:last-event-index s3)))
    (is (= 0 (:region-map-epoch s1) (:output-epoch s1) (:region-map-epoch s2) (:output-epoch s2)))
    (is (empty? (:ledger s1)))
    (is (empty? (:ledger s2)))
    (testing "disabled bridge is untouched by empty commits"
      (is (= (:bridge s0) (:bridge s1) (:bridge s2)))
      (is (false? (get-in s2 [:bridge :enabled?]))))))

(deftest epochs-only-on-changes-and-independent
  (testing "column birth changes region-map epoch only"
    (let [s0 (st/make-state {:seed 2})
          s1 (st/commit s0 {:observations [{:entity-id :a :features [0]}]})
          s2 (st/commit s1 {:observations [{:entity-id :a :features [0]}]})]
      (is (= 0 (:region-map-epoch s1) (:output-epoch s1)))
      (is (empty? (:regions s1)))
      (is (empty? (:columns s1)) "first observation only stages pending")
      (is (= {:a [1]} (:pending s1)))
      (is (= [:col:0] (vec (keys (:columns s2)))))
      (is (= 1 (:region-map-epoch s2)))
      (is (= 0 (:output-epoch s2)))
      (is (= :birth (:kind (first (:ledger s2)))))
      (is (= 2 (:tx-id (first (:ledger s2)))))))
  (testing "stable activity batch changes no structural/output epoch"
    (let [s0 (st/make-state {:seed 3 :initial-columns [{:id (ids/col-id 0) :atom :a}]})
          s1 (st/commit s0 {:observations [{:entity-id :a :features [0]}]})
          s2 (st/commit s1 {})]
      (is (= 1 (:observation-epoch s1)))
      (is (= 2 (:observation-epoch s2)))
      (is (= 0 (:region-map-epoch s1) (:region-map-epoch s2)))
      (is (= 0 (:output-epoch s1) (:output-epoch s2)))
      (is (empty? (:ledger s1)))
      (is (empty? (:ledger s2)))
      (is (= 1 (:last-active-event (get-in s1 [:columns (ids/col-id 0)]))))
      (is (= 1 (:last-active-event (get-in s2 [:columns (ids/col-id 0)]))))
      (is (= 1 (:inactivity-count (get-in s2 [:columns (ids/col-id 0)]))))))
  (testing "region birth allocates a meta slot: both region-map and output epochs bump"
    (let [c4 (mapv ids/col-id (range 4))
          e (fx/complete-edges c4 0.9 true)
          s0 (st/make-state {:seed 4 :initial-columns (fx/cols 4) :initial-edges e})
          states (reductions st/commit s0 (repeat 50 {}))
          s49 (nth states 49)
          s50 (nth states 50)]
      (is (empty? (:regions s49)))
      (is (= 0 (:region-map-epoch s49) (:output-epoch s49)))
      (is (= #{:region:0} (set (keys (:regions s50)))))
      (is (= 1 (:region-map-epoch s50)))
      (is (= 1 (:output-epoch s50)))
      (is (= 0 (get-in s50 [:regions :region:0 :meta-slot])))
      (is (= [:col:0 :col:1 :col:2 :col:3]
             (get-in s50 [:regions :region:0 :members])))
      (is (every? #(= 50 (:tx-id %)) (:ledger s50)))))
  (testing "membership change without slot change bumps region-map only"
    (let [c0 (ids/col-id 0) c1 (ids/col-id 1)
          s0 (st/make-state
              {:seed 5
               :initial-columns [{:id c0 :atom :a0 :inactivity-count 199}
                                 {:id c1 :atom :a1}]
               :initial-regions [{:id :region:0 :members [c0 c1]}]})
          s1 (st/commit s0 {:observations [{:entity-id :col:1 :features [0]}]})]
      (is (= 1 (:observation-epoch s1) (:stream-event-index s1)))
      (is (not (contains? (:columns s1) c0)))
      (is (contains? (:columns s1) c1))
      (is (= [:col:1] (get-in s1 [:regions :region:0 :members])))
      (is (= 1 (:region-map-epoch s1)))
      (is (= 0 (:output-epoch s1)))
      (is (= [:death] (mapv :kind (:ledger s1))))))
  (testing "region death tombstones slots and leaves active ungrouped columns alive"
    (let [c0 (ids/col-id 0)
          s0 (st/make-state {:seed 6
                             :initial-columns [{:id c0 :atom :a0}]
                             :initial-regions [{:id :region:0 :members []}]})
          s1 (st/commit s0 {:observations [{:entity-id :a0 :features [0]}]})]
      (is (empty? (:regions s1)))
      (is (contains? (:columns s1) c0))
      (is (:active? (get-in s1 [:columns c0])))
      (is (= 1 (:region-map-epoch s1) (:output-epoch s1)))
      (is (contains? (get-in s1 [:ids :tombstones :regions]) :region:0))
      (is (= [:meta :region:0 nil 0]
             (get-in s1 [:codespace :tombstones 0])))
      (is (true? (get-in s1 [:codespace :slots 0 :tombstoned?])))
      (is (empty? (:owners (:codespace s1)))))))

(deftest column-before-region-death-order-and-never-reuse
  (let [c0 (ids/col-id 0) c4 (ids/col-id 4) c10 (ids/col-id 10)
        s0 (st/make-state
            {:seed 7
             :initial-columns [{:id c0 :atom :a0 :inactivity-count 199}
                               {:id c4 :atom :a4 :inactivity-count 199}
                               {:id c10 :atom :a10 :inactivity-count 199}]
             :initial-regions [{:id :region:0 :members [c0 c4 c10]}
                               {:id :region:10 :members []}]})
        s1 (st/commit s0 {})
        deaths (filter #(= :death (:kind %)) (:ledger s1))
        col-deaths (filter #(contains? (:from %) :column-id) deaths)
        reg-deaths (filter #(and (contains? (:from %) :region-id)
                                 (not (contains? (:from %) :column-id)))
                           deaths)
        slot-retires (filter #(= :slot-retire (:kind %)) (:ledger s1))]
    (is (= [:col:0 :col:10 :col:4] (mapv #(get-in % [:from :column-id]) col-deaths)))
    (is (every? #(= :region:0 (get-in % [:from :region-id])) col-deaths))
    (is (= [:region:0 :region:10] (mapv #(get-in % [:from :region-id]) reg-deaths)))
    (is (= 2 (count slot-retires)))
    (is (= 0 (count (:columns s1))))
    (is (= 0 (count (:regions s1))))
    (is (= #{:col:0 :col:4 :col:10} (get-in s1 [:ids :tombstones :columns])))
    (is (= #{:region:0 :region:10} (get-in s1 [:ids :tombstones :regions])))
    (is (empty? (:owners (:codespace s1))))
    (is (every? #(get-in (:slots (:codespace s1)) [% :tombstoned?]) [0 1]))
    (is (map? (get-in s1 [:archived-regions :region:0])))
    (is (map? (get-in s1 [:archived-regions :region:10])))
    (is (every? #(map? (get-in s1 [:archived-regions [:column %]])) [c0 c4 c10]))
    (testing "retired IDs are never reused"
      (is (= (ids/col-id 11) (first (ids/allocate-col (:ids s1)))))
      (is (= (ids/region-id 11) (first (ids/allocate-region (:ids s1))))))))

(deftest rollback-leaves-state-bit-identical
  (testing "validation error"
    (let [s0 (st/make-state {:seed 8 :initial-columns [{:id (ids/col-id 0) :atom :a}]})
          before (enc s0)]
      (is (= :invalid-input
             (error-of #(st/commit s0 {:observations [{:features [0]}]}))))
      (is (= before (enc s0)))))
  (testing "resource exhaustion during lazy channel attach"
    (let [ex (fx/code-exhaustion)
          s0 (:state ex)
          before (enc s0)
          schema {:channel-id :ch3 :type :binary :K 2 :prior {:alpha 1.0 :beta 1.0}
                  :support-bins [{:outcome 0} {:outcome 1}]}
          ev {:channel-events [{:region-id :region:0 :channel-id :ch3
                                :outcome 1 :schema schema}]}]
      (is (= :region-code-space-exhausted
             (error-of #(st/commit s0 ev))))
      (is (= before (enc s0)))
      (is (= 0 (:observation-epoch s0) (:stream-event-index s0)))
      (is (= 0 (:region-map-epoch s0) (:output-epoch s0)))
      (is (empty? (:ledger s0)))))
  (testing "resource error rolls back earlier phases of the same batch"
    (let [ex (fx/code-exhaustion)
          s0 (:state ex)
          s1 (st/commit s0 {:observations [{:entity-id :new :features [3]}]})
          before (enc s1)
          schema {:channel-id :ch3 :type :binary :K 2 :prior {:alpha 1.0 :beta 1.0}
                  :support-bins [{:outcome 0} {:outcome 1}]}
          ev {:observations [{:entity-id :new :features [3]}]
              :channel-events [{:region-id :region:0 :channel-id :ch3
                                :outcome 1 :schema schema}]}]
      (is (= :region-code-space-exhausted (error-of #(st/commit s1 ev))))
      (is (= before (enc s1)))
      (is (= 1 (:observation-epoch s1) (:stream-event-index s1)))
      (is (= 1 (:last-event-index s1)))
      (is (= [:new] (keys (:pending s1)))))))

(deftest lazy-channel-attach-kgt15-block-index-and-same-epoch
  (let [k31 {:channel-id :ch-k31 :type :categorical :K 31
             :prior (vec (repeat 31 1.0))
             :support-bins (mapv (fn [i] {:outcome i}) (range 31))}
        c0 (ids/col-id 0)
        s0 (st/make-state {:seed 10 :belief-forget 1.0 :belief-shock-discount 1.0
                           :initial-columns [{:id c0 :atom :a0}]
                           :initial-regions [{:id (fx/reg 0) :members [c0]}]})
        s1 (st/commit s0 {:channel-events
                          [{:region-id (fx/reg 0) :channel-id :ch-k31
                            :outcome 17 :schema k31}]})
        r1 (get-in s1 [:regions (fx/reg 0)])
        slots (get-in r1 [:channel-slots :ch-k31])
        allocs (filterv #(and (= :slot-alloc (:kind %))
                              (= :ch-k31 (get-in % [:to :channel-id])))
                        (:ledger s1))]
    (is (= 0 (:meta-slot r1)))
    (is (= [1 2 3] slots))
    (is (= 1 (get-in r1 [:channels :ch-k31 :counts 17])))
    (is (= 31 (get-in r1 [:channels :ch-k31 :K])))
    (is (= (schema/lattice-schema-hash (:channels r1))
           (get-in r1 [:schema-hashes :lattice])))
    (is (= [0 1 2] (mapv #(get-in % [:to :block-index]) allocs)))
    (is (= [1 2 3] (mapv #(get-in % [:to :slot]) allocs)))
    (is (= 3 (count allocs)))
    (is (= 1 (:observation-epoch s1) (:stream-event-index s1)))
    (is (= 1 (:region-map-epoch s1) (:output-epoch s1)))
    (is (every? #(= 1 (get-in s1 [:codespace :slots % :version])) [1 2 3]))
    (is (= :ch-k31 (get-in s1 [:channel-schemas :ch-k31 :channel-id])))
    (testing "second observation updates existing node without allocating again"
      (let [s2 (st/commit s1 {:channel-events
                              [{:region-id (fx/reg 0) :channel-id :ch-k31
                                :outcome 0 :schema k31}]})
            r2 (get-in s2 [:regions (fx/reg 0)])]
        (is (= slots (get-in r2 [:channel-slots :ch-k31])))
        (is (= 1 (get-in r2 [:channels :ch-k31 :counts 17])))
        (is (= 1 (get-in r2 [:channels :ch-k31 :counts 0])))
        (is (= 2 (:observation-epoch s2)))
        (is (= 1 (:region-map-epoch s2) (:output-epoch s2)))
        (is (= 3 (count (filter #(and (= :slot-alloc (:kind %))
                                      (= :ch-k31 (get-in % [:to :channel-id])))
                                (:ledger s2)))))))
    (testing "binary channel lazy attach K=2 blocks one and type stats"
      (let [c2 {:channel-id :ch-bin :type :binary :K 2
                :prior {:alpha 1.0 :beta 1.0}
                :support-bins [{:outcome 0} {:outcome 1}]}
            s3 (st/commit s1 {:channel-events
                              [{:region-id (fx/reg 0) :channel-id :ch-bin
                                :outcome 1 :schema c2}]})
            r3 (get-in s3 [:regions (fx/reg 0)])]
        (is (= [4] (get-in r3 [:channel-slots :ch-bin])))
        (is (= 1 (get-in r3 [:channels :ch-bin :successes])))
        (is (= 0 (get-in r3 [:channels :ch-bin :failures])))))))

(deftest binary-channel-calibration-uses-predictive-probs
  (let [bin {:channel-id :p :type :binary :K 2
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:outcome 0} {:outcome 1}]}
        c0 (ids/col-id 0)
        s0 (st/make-state {:seed 11 :belief-forget 1.0 :belief-shock-discount 1.0
                           :initial-columns [{:id c0 :atom :a0}]
                           :initial-regions
                           [{:id (fx/reg 0) :members [c0]
                             :channels {:p bin}}]})
        s1 (st/commit s0 {:channels {:p 1}})
        cal1 (get (:channel-calibration s1) [(fx/reg 0) :p])
        s2 (st/commit s1 {:channels {:p 1}})
        cal2 (get (:channel-calibration s2) [(fx/reg 0) :p])
        s3 (st/commit s2 {:channels {:p 0}})
        cal3 (get (:channel-calibration s3) [(fx/reg 0) :p])
        ell1 (Math/log 0.5)
        mean0 (- (Math/log 4.0))
        var0 1.0
        mean1 (+ (* 0.99 mean0) (* 0.01 ell1))
        var1 (+ (* 0.99 var0) (* 0.01 (Math/pow (- ell1 mean0) 2)))
        exp-z1 (/ (- ell1 mean0) 1.0)
        ell2 (Math/log (/ 2.0 3.0))
        exp-z2 (/ (- ell2 mean1) (Math/sqrt var1))
        bad-z2 (/ (- (Math/log (/ 1.0 3.0)) mean1) (Math/sqrt var1))
        mean2 (+ (* 0.99 mean1) (* 0.01 ell2))
        var2 (+ (* 0.99 var1) (* 0.01 (Math/pow (- ell2 mean1) 2)))
        ell3 (Math/log 0.25)
        exp-z3 (/ (- ell3 mean2) (Math/sqrt var2))]
    (is (approx= exp-z1 (:last-z cal1)))
    (is (approx= mean1 (:mean-ell cal1)))
    (is (approx= var1 (:var-ell cal1)))
    (is (approx= exp-z2 (:last-z cal2)))
    (is (not (approx= bad-z2 (:last-z cal2)))
        "outcome1 must be scored with predictive P(1)=2/3 not P(0)=1/3")
    (is (approx= mean2 (:mean-ell cal2)))
    (is (approx= var2 (:var-ell cal2)))
    (is (approx= exp-z3 (:last-z cal3)))
    (is (= 2 (get-in s2 [:regions (fx/reg 0) :channels :p :successes])))
    (is (= 0 (get-in s2 [:regions (fx/reg 0) :channels :p :failures])))
    (is (= 2 (get-in s3 [:regions (fx/reg 0) :channels :p :successes])))
    (is (= 1 (get-in s3 [:regions (fx/reg 0) :channels :p :failures])))))

(deftest region-birth-decision-schema-hash-not-nil
  (let [c4 (mapv ids/col-id (range 4))
        e (fx/complete-edges c4 0.9 true)
        s0 (st/make-state {:seed 12 :initial-columns (fx/cols 4) :initial-edges e})
        s50 (last (reductions st/commit s0 (repeat 50 {})))]
    (is (= #{:region:0} (set (keys (:regions s50)))))
    (is (= (schema/decision-schema-hash)
           (get-in s50 [:regions :region:0 :schema-hashes :decision])))
    (is (= (schema/lattice-schema-hash {})
           (get-in s50 [:regions :region:0 :schema-hashes :lattice])))
    (is (= (schema/digest schema/decision-schema)
           (schema/decision-schema-hash)))
    (testing "partial column death never leaves nil in members"
      (let [c0 (ids/col-id 0) c1 (ids/col-id 1)
            s0 (st/make-state {:seed 13
                               :initial-columns [{:id c0 :atom :a :inactivity-count 199}
                                                 {:id c1 :atom :b}]
                               :initial-regions [{:id (fx/reg 0) :members [c0 c1]}]})
            s1 (st/commit s0 {})]
        (is (= [c1] (get-in s1 [:regions (fx/reg 0) :members])))
        (is (not-any? nil? (get-in s1 [:regions (fx/reg 0) :members])))
        (is (= 1 (:region-map-epoch s1)))
        (is (= 0 (:output-epoch s1)))
        (is (= [:death] (mapv :kind (:ledger s1))))
        (is (= (cp/encode (cp/checkpoint s1))
               (cp/encode (cp/checkpoint (cp/restore (cp/encode (cp/checkpoint s1)))))))))
    (testing "global :initial-channels schema supports lazy attach without per-event schema"
      (let [gsch {:channel-id :ch-global :type :categorical :K 2
                  :prior [1.0 1.0]
                  :support-bins [{:outcome 0} {:outcome 1}]}
            c0 (ids/col-id 0)
            s0 (st/make-state {:seed 14 :belief-forget 1.0 :belief-shock-discount 1.0
                               :initial-columns [{:id c0 :atom :a0}]
                               :initial-channels {:ch-global gsch}
                               :initial-regions [{:id (fx/reg 0) :members [c0]}]})
            s1 (st/commit s0 {:channel-events
                              [{:region-id (fx/reg 0) :channel-id :ch-global
                                :outcome 1}]})]
        (is (= [1] (get-in s1 [:regions (fx/reg 0) :channel-slots :ch-global])))
        (is (= [0 1] (get-in s1 [:regions (fx/reg 0) :channels :ch-global :counts])))
        (is (= 1 (:observation-epoch s1) (:output-epoch s1)))
        (is (= 1 (:region-map-epoch s1)))))))

(deftest split-partition-regression
  (let [{:keys [s99]} (fx/life-split-basic)
        s100 (st/commit s99 {})]
    (is (= #{:region:0 :region:1} (set (keys (:regions s100))))
        "split-partition must produce a sibling region at t=100")
    (is (= (set (map fx/col (range 0 4)))
           (set (get-in s100 [:regions (fx/reg 0) :members]))))
    (is (= (set (map fx/col (range 4 8)))
           (set (get-in s100 [:regions (fx/reg 1) :members]))))))

(deftest update-channel-validation-before-calibration-binary
  (let [bin (assoc (fx/channel-binary 2) :channel-id :p)
        c0 (ids/col-id 0)
        s0 (st/make-state {:seed 21 :belief-forget 1.0 :belief-shock-discount 1.0
                           :initial-columns [{:id c0 :atom :a0}]
                           :initial-regions
                           [{:id (fx/reg 0) :members [c0]
                             :channels {:p bin}}]})
        before (enc s0)]
    (testing "binary 1.0/0.0 outcomes update belief and calibration"
      (let [s1 (st/commit s0 {:channels {:p 1.0}})
            s2 (st/commit s1 {:channels {:p 0.0}})
            n2 (get-in s2 [:regions (fx/reg 0) :channels :p])]
        (is (= 1 (:successes n2)))
        (is (= 1 (:failures n2)))
        (is (some? (get-in s2 [:channel-calibration [(fx/reg 0) :p]])))))
    (testing "invalid outcomes reject before calibration/belief mutation"
      (doseq [bad [-1 2 1.5 :bad]]
        (is (= :invalid-outcome
               (error-of #(st/commit s0 {:channels {:p bad}})))
            (str "scalar outcome " (pr-str bad)))
        (is (= before (enc s0))))
      (is (= :invalid-outcome
             (error-of #(st/commit s0 {:channel-events
                                       [{:region-id (fx/reg 0) :channel-id :p
                                         :outcome 2}]})))
          "channel-event invalid outcome")
      (is (= before (enc s0))))))

(deftest expand-codespace-rebuilds-region-slot-pointers
  (let [bin (assoc (fx/channel-binary 2) :channel-id :ch)
        s0 (st/make-state {:seed 32
                           :initial-columns (fx/cols 2)
                           :initial-regions
                           [{:id (fx/reg 0) :members [(fx/col 0)]
                             :channels {:ch bin}}
                            {:id (fx/reg 1) :members [(fx/col 1)]
                             :channels {:ch bin}}]})
        old0 (get-in s0 [:regions (fx/reg 0)])
        old1 (get-in s0 [:regions (fx/reg 1)])
        old-slots (concat [(:meta-slot old0)]
                          (get-in old0 [:channel-slots :ch])
                          [(:meta-slot old1)]
                          (get-in old1 [:channel-slots :ch]))
        s1 (st/expand-codespace
            s0 {:version 2 :capacity 64 :from-version 1
                :requests [{:kind :meta :region-id (fx/reg 0)}
                           {:kind :channel :region-id (fx/reg 0)
                            :channel-id :ch :block-index 0}]}
            50)
        cs (:codespace s1)
        r0 (get-in s1 [:regions (fx/reg 0)])
        r1 (get-in s1 [:regions (fx/reg 1)])]
    (is (= 2 (:version cs)))
    (is (every? #(get-in cs [:slots % :tombstoned?]) old-slots))
    (is (= 1 (count (get-in r0 [:channel-slots :ch]))))
    (is (some? (:meta-slot r0)))
    (is (every? #(and (some? %) (false? (get-in cs [:slots % :tombstoned?])))
                (concat [(:meta-slot r0)] (get-in r0 [:channel-slots :ch]))))
    (is (every? #(= 2 (get-in cs [:slots % :version]))
                (concat [(:meta-slot r0)] (get-in r0 [:channel-slots :ch]))))
    (is (nil? (:meta-slot r1)) "unrequested region meta pointer cleared")
    (is (= {} (:channel-slots r1)) "unrequested region channel pointers cleared")
    (is (= (schema/lattice-schema-hash (:channels r0))
           (get-in r0 [:schema-hashes :lattice])))
    (is (= (schema/decision-schema-hash) (get-in r0 [:schema-hashes :decision])))
    (is (= (cp/encode (cp/checkpoint s1))
           (cp/encode (cp/checkpoint (cp/restore (cp/encode (cp/checkpoint s1)))))))))

(deftest merge-regions-carries-channel-provenance
  (let [s0 (:s0 (fx/life-merge-basic))
        s0 (-> s0
               (assoc-in [:regions (fx/reg 0) :channel-provenance]
                         {:ch-shared #{(fx/col 0) (fx/col 1)}
                          :ch-only-0 #{(fx/col 2)}})
               (assoc-in [:regions (fx/reg 1) :channel-provenance]
                         {:ch-shared #{(fx/col 5) (fx/col 6)}
                          :ch-only-1 #{(fx/col 7)}}))
        s (last (reductions st/commit s0 (repeat 101 {})))
        prov (get-in s [:regions (fx/reg 0) :channel-provenance])]
    (is (= #{ (fx/col 0) (fx/col 1) (fx/col 5) (fx/col 6)}
           (get prov :ch-shared)))
    (is (= #{(fx/col 2)} (get prov :ch-only-0)))
    (is (= #{(fx/col 7)} (get prov :ch-only-1)))))


(deftest lazy-inactivity-death-scheduling-and-checkpoint
  (testing "initial baseline inactivity due death exact"
    (let [c0 (ids/col-id 0)
          s0 (st/make-state {:seed 21 :initial-columns [{:id c0 :atom :a0 :inactivity-count 197}]})
          ss (vec (reductions st/commit s0 (repeat 3 {})))]
      (is (contains? (:columns (nth ss 2)) c0))
      (is (empty? (:columns (nth ss 3))))
      (is (= 3 (:tx-id (first (:ledger (nth ss 3))))))
      (is (some #(and (= :death (:kind %)) (= c0 (get-in % [:from :column-id])))
                (:ledger (nth ss 3))))
      (is (= 200 (:inactivity-count (get-in (nth ss 3) [:archived-regions [:column c0]]))))))
  (testing "active event resets timestamp and delays death by exactly patience"
    (let [c0 (ids/col-id 0)
          s0 (st/make-state {:seed 22 :initial-columns [{:id c0 :atom :a0 :inactivity-count 197}]})
          s1 (st/commit s0 {:observations [{:entity-id c0}]})
          states (vec (reductions st/commit s1 (repeat 200 {})))
          s200 (nth states 199)
          s201 (nth states 200)
          r1 (cp/restore (cp/encode (cp/checkpoint s1)))
          r-cont (nth (vec (reductions st/commit r1 (repeat 200 {}))) 200)]
      (is (= 0 (:inactivity-count (get-in s1 [:columns c0]))))
      (is (= 1 (:last-active-event (get-in s1 [:columns c0]))))
      (is (true? (:active? (get-in s1 [:columns c0]))))
      (is (= 1 (:last-active-event (get-in s200 [:columns c0]))))
      (is (contains? (:columns s200) c0) "alive through event 200")
      (is (empty? (:columns s201)) "dead at event 201")
      (is (= 201 (:tx-id (first (:ledger s201)))))
      (is (= (enc s201) (enc r-cont)) "checkpoint restore mid-idle preserves due")
      (is (contains? (:columns (st/commit s0 {})) c0)
          "initial 197 count survives event 1")
      (is (= 200 (:inactivity-count (get-in s201 [:archived-regions [:column c0]]))))))
  (testing "region baseline/active death timing and count compatibility"
    (let [c0 (ids/col-id 0) r0 (ids/region-id 0)
          s0 (st/make-state {:seed 23 :initial-columns [{:id c0 :atom :a0}]
                             :initial-regions [{:id r0 :members [c0]
                                                :inactivity-count 197}]})
          ss (vec (reductions st/commit s0 (repeat 3 {})))]
      (is (contains? (:regions (nth ss 2)) r0))
      (is (empty? (:regions (nth ss 3))))
      (is (= 200 (:inactivity-count (get-in (nth ss 3) [:archived-regions r0])))))
    (let [c0 (ids/col-id 0) r0 (ids/region-id 0)
          s0 (st/make-state {:seed 24 :initial-columns [{:id c0 :atom :a0}]
                             :initial-regions [{:id r0 :members [c0]
                                                :inactivity-count 197}]})
          s1 (st/commit s0 {:observations [{:entity-id c0}]})
          states (vec (reductions st/commit s1 (repeat 200 {})))]
      (is (= 0 (get-in s1 [:regions r0 :inactivity-count])))
      (is (= 1 (get-in s1 [:regions r0 :last-active-event])))
      (is (contains? (:regions (nth states 199)) r0))
      (is (not (contains? (:regions (nth states 200)) r0))))))

(deftest birth-tick-ungrouped-cache-includes-new-columns-in-region-birth
  (let [c0..c3 (mapv ids/col-id (range 4))
        atoms [:a0 :a1 :a2 :a3]
        obs (vec (for [i (range 4)]
                   {:entity-id (nth atoms i) :features [i]}))
        s0 (st/make-state
            {:seed 40
             :initial-columns []
             :initial-edges (fx/complete-edges c0..c3 0.9 true)
             :initial-birth-counters [{:columns c0..c3 :counter 49}]})
        s1 (assoc s0 :pending (into {} (for [a atoms] [a [0]])))
        s2 (st/commit s1 {:observations obs})]
    (is (= (set c0..c3) (set (keys (:columns s2)))))
    (is (contains? (:regions s2) (fx/reg 0))
        "new columns participate in ungrouped region birth on their birth tick")
    (is (= c0..c3 (get-in s2 [:regions (fx/reg 0) :members])))
    (is (every? #(= (fx/reg 0) (get-in s2 [:columns % :region-id])) c0..c3))))

(deftest restore-inactive-column-with-nil-last-active-dies-on-schedule
  (let [c0 (ids/col-id 0)
        s0 (st/make-state
            {:seed 41
             :initial-columns [{:id c0 :atom :a0 :active? true
                                :last-active-event nil :inactivity-count 197}]})
        s1 (st/commit s0 {})
        r1 (cp/restore (cp/encode (cp/checkpoint s1)))
        s2 (st/commit r1 {})
        s3 (st/commit s2 {})]
    (is (contains? (:columns s1) c0))
    (is (false? (get-in s2 [:columns c0 :active?])))
    (is (= 197 (get-in s2 [:columns c0 :inactivity-count]))
        "deactivation with nil last-active-event must not advance inactivity-count")
    (is (empty? (:columns s3))
        "restored column still dies at its scheduled due time")
    (is (= 200 (get-in s3 [:archived-regions [:column c0] :inactivity-count])))))

(deftest split-compute-complete-graph-fast-path
  (let [members (mapv ids/col-id (range 8))
        s0 (st/make-state
            {:seed 42
             :initial-columns (fx/cols 8)
             :initial-regions [{:id (fx/reg 0) :members members}]
             :initial-edges (fx/complete-edges members 0.5 true)})
        [part expiry qual-set] (#'st/split-compute
                                members (:columns s0) (:affinity s0) 10)]
    (is (nil? part))
    (is (= 28 (count qual-set)) "all pairs qualified")
    (is (> (long expiry) 10))))

(deftest remove-col-edges-prunes-adjacency-cleanly
  (let [c0 (ids/col-id 0) c1 (ids/col-id 1)
        c2 (ids/col-id 2) c3 (ids/col-id 3)
        s0 (st/make-state
            {:seed 43
             :initial-columns [{:id c0 :atom :a0 :inactivity-count 199}
                               {:id c1 :atom :a1}
                               {:id c2 :atom :a2}
                               {:id c3 :atom :a3}]
             :initial-edges [[c0 c1 {:a 0.5 :active? true :last 1}]
                             [c2 c3 {:a 0.5 :active? true :last 1}]]})
        s1 (st/commit s0 {})
        adj (get-in s1 [:affinity :adj])
        edges (get-in s1 [:affinity :edges])]
    (is (not (contains? (:columns s1) c0)))
    (is (not (contains? adj c0)) "dead column removed from adjacency")
    (is (not (contains? adj c1)) "isolated neighbor entry pruned, not left empty")
    (is (every? seq (vals adj)) "no empty adjacency sets remain")
    (is (= #{c3} (get adj c2)))
    (is (= #{c2} (get adj c3)))
    (is (not (contains? edges [c0 c1])))
    (is (contains? edges [c2 c3]))))

(deftest phase-functions-isolated-threaded-parity
  (letfn [(run-phases [s0 ev]
            (let [[s1 ctx1] (st/phase-prepare s0 ev)
                  [s2 ctx2] (st/phase-death s1 ctx1)
                  [s3 ctx3] (st/phase-birth s2 ctx2)
                  [s4 ctx4] (st/phase-merge s3 ctx3)
                  [s5 ctx5] (st/phase-split s4 ctx4)
                  [s6 ctx6] (st/phase-placement s5 ctx5)
                  [s7 ctx7] (st/phase-channels s6 ctx6)
                  [s8 ctx8] (st/phase-decisions s7 ctx7)
                  s9 (st/phase-finalize s8 ctx8)]
              [s9 s1 ctx1 s2 ctx2]))]
    (testing "full precedence transition event matches commit across all phases"
      (let [s0 (:s0 (fx/life-precedence-conflict))
            before (enc s0)
            [pf s1 ctx1] (run-phases s0 {})
            committed (st/commit s0 {})]
        (is (= before (enc s0)) "phase chain leaves input state untouched")
        (is (= (enc committed) (enc pf)))
        (is (= (:ledger committed) (:ledger pf)))
        (is (= (mapv #(select-keys % [:region-map-epoch :output-epoch])
                     [committed]) (mapv #(select-keys % [:region-map-epoch :output-epoch]) [pf]))
            "region-map/output epochs preserved")
        (is (= (enc s0) before))
        (testing "phase purity: re-running a phase yields same state/ctx"
          (let [[s2a ctx2a] (st/phase-death s1 ctx1)
                [s2b ctx2b] (st/phase-death s1 ctx1)]
            (is (= (enc s2a) (enc s2b)))
            (is (= ctx2a ctx2b))))))))

(deftest belief-forgetting-and-cusum-shock-discounting
  (let [cnt (assoc (fx/channel-count 1) :channel-id :c)
        c0 (ids/col-id 0)
        mk (fn [opts]
             (st/make-state
              (merge {:seed 55
                      :initial-columns [{:id c0 :atom :a0}]
                      :initial-regions
                      [{:id (fx/reg 0) :members [c0]
                        :channels {:c cnt}}]}
                     opts)))
        s0 (mk {})
        s1 (st/commit s0 {:channels {:c 3}})
        s2 (st/commit s1 {:channels {:c 2}})
        n1 (get-in s1 [:regions (fx/reg 0) :channels :c])
        n2 (get-in s2 [:regions (fx/reg 0) :channels :c])
        sd0 (mk {:belief-forget 1.0 :belief-shock-discount 1.0})
        sd1 (st/commit sd0 {:channels {:c 3}})
        sd2 (st/commit sd1 {:channels {:c 1}})]
    (is (approx= 3.0 (:sum-counts n1)))
    (is (approx= 1.0 (:exposure n1)))
    (is (approx= (+ (* 0.99 3.0) 2.0) (:sum-counts n2))
        "default state belief updates apply exponential forgetting")
    (is (approx= (+ (* 0.99 1.0) 1.0) (:exposure n2)))
    (is (= 4.0 (get-in sd2 [:regions (fx/reg 0) :channels :c :sum-counts]))
        "explicit forget=1 opt-out keeps the additive v1 conjugate contract")
    (is (= 2.0 (get-in sd2 [:regions (fx/reg 0) :channels :c :exposure])))
    (let [s0f (mk {:belief-forget 0.5 :belief-shock-discount 0.25})
          s1f (st/commit s0f {:channels {:c 3}})
          s2f (st/commit s1f {:channels {:c 2}})
          s3f (st/commit s2f {:channels {:c 1000}})
          n2f (get-in s2f [:regions (fx/reg 0) :channels :c])
          n3f (get-in s3f [:regions (fx/reg 0) :channels :c])
          ckf (get (:channel-calibration s3f) [(fx/reg 0) :c])]
      (is (approx= 3.5 (:sum-counts n2f)))
      (is (approx= 1.5 (:exposure n2f)))
      (is (= :shock (:regime ckf)) "large residual CUSUM flags a shock")
      (is (approx= (* 0.25 (+ (* 0.5 3.5) 1000.0)) (:sum-counts n3f))
          "shock discounts accumulated count posterior")
      (is (approx= (* 0.25 (+ (* 0.5 1.5) 1.0)) (:exposure n3f)))
      (is (approx= (/ (+ (/ 1001.75 4.0) 1.0) (+ (/ 1.75 4.0) 1.0))
                   (:mean (belief/predictive n3f)))))))

(deftest the-alarm-of-a-channel-is-the-same-wherever-it-is-computed
  ;; it is written out in five places, to meet the time limit of a commit
  (let [update-node @#'st/calibrate-and-update-node
        in-commits (fn [node ckal outcome]
                     [(second (update-node node ckal outcome))
                      (second (update-node node ckal outcome 0.98 0.5))])
        by-log-probability (fn [{:keys [counts prior]} ckal outcome]
                             (let [mass (mapv + counts prior)]
                               (cal/benchmark-cat-ell-step
                                ckal (Math/log (/ (mass outcome) (reduce + mass))))))
        ;; the residual of a log-probability with mean 0 and variance 1 is itself
        by-residual (fn [ckal z]
                      (merge (cal/benchmark-cat-ell-step
                              (assoc ckal :mean-ell 0.0 :var-ell 1.0) z)
                             (select-keys ckal [:mean-ell :var-ell])))
        counted (belief/make-channel-node {:channel-id :c :type :count})
        chosen (belief/make-channel-node {:channel-id :c :type :categorical :K 3})
        ;; where the residual is 0, some come to lie on a threshold or just above
        ckals (for [up [0.0 1.5 1.6 2.5 4.9 5.5] down [0.0 1.5 1.6 2.5 4.9 5.5]
                    mean-ell [-3.0 (Math/log (/ 1.0 3.0))] var-ell [0.0 0.04 1.0]
                    more [{} {:note :kept}]]
                (merge (cal/make-benchmark-channel-cal) more
                       {:n 3 :cusum-pos up :cusum-neg down
                        :mean-ell mean-ell :var-ell var-ell}))
        branch (fn [{:keys [regime last-z]}] (if (= :shock regime) [:shock (pos? last-z)] regime))]
    (doseq [[label results]
            {"count" (for [ckal ckals sum [0.0 3.0 6.0] outcome [0 1 2 9]]
                       (let [ways (in-commits (assoc counted :sum-counts sum :exposure 3.0)
                                              ckal outcome)]
                         (conj ways (by-residual ckal (:last-z (first ways))))))
             "categorical" (for [ckal ckals counts [[0 0 0] [7 2 0]] outcome [0 2]]
                             (let [node (assoc chosen :counts counts)]
                               (conj (in-commits node ckal outcome)
                                     (by-log-probability node ckal outcome))))}]
      (testing label
        (is (empty? (remove #(apply = %) results)))
        (is (= #{[:shock true] [:shock false] :rising :falling :stable}
               (set (map (comp branch first) results))))))))

(deftest region-decision-heads-learn-from-channel-evidence
  (let [bin (assoc (fx/channel-binary 2) :channel-id :p)
        c0 (ids/col-id 0)
        s0 (st/make-state {:seed 56
                           :initial-columns [{:id c0 :atom :a0}]
                           :initial-regions
                           [{:id (fx/reg 0) :members [c0]
                             :channels {:p bin}}]})
        ev {:observations [{:entity-id c0 :features [0] :value 1.0}]
            :channels {:p 1}}
        s1 (st/commit s0 ev)
        h1 (get-in s1 [:regions (fx/reg 0) :decision-head])
        s1e (st/commit s1 {})
        h1e (get-in s1e [:regions (fx/reg 0) :decision-head])
        s2 (st/commit s1 ev)
        h2 (get-in s2 [:regions (fx/reg 0) :decision-head])]
    (is (= 1 (:visits h1)))
    (is (= 1 (:last-event h1)))
    (is (not= [0.0 0.0] (:channel-values h1))
        "active region decision head learns channel-surprise evidence separately")
    (is (= [0.0 0.0] (:option-values h1))
        "channel evidence does not overwrite per-action option values")
    (is (= h1 h1e) "empty batches leave decision heads untouched")
    (is (= 2 (:visits h2)))
    (is (= 2 (:last-event h2)))
    (is (not= (:channel-values h1) (:channel-values h2)))
    (is (pos? (:confidence h2)))
    (is (= schema/decision-schema (:schema h2)))
    (is (= (get-in s2 [:regions (fx/reg 0) :decision-head])
           (get-in (cp/roundtrip s2) [:regions (fx/reg 0) :decision-head])))))

(deftest split-counters-drop-newly-split-region
  (let [{:keys [s99 s120]} (fx/life-split-basic)]
    (is (contains? (:split-counters s99) (fx/reg 0)))
    (is (not (contains? (:split-counters s120) (fx/reg 0)))
        "newly split survivor region id is cleared from split counters")
    (is (empty? (:split-counters s120)))
    (is (= #{:region:0 :region:1} (set (keys (:regions s120)))))))


(deftest region-decision-head-action-outcome-update
  (let [c0 (ids/col-id 0)
        s0 (st/make-state {:seed 57
                           :initial-columns [{:id c0 :atom :a0}]
                           :initial-regions [{:id (fx/reg 0) :members [c0]}]})
        s1 (st/commit s0 {:observations [{:entity-id c0 :features [0] :value 1.0}]
                          :actions {:option 1 :reward 0.8}})
        h1 (get-in s1 [:regions (fx/reg 0) :decision-head])]
    (is (= 1 (:visits h1)))
    (is (= 1 (:last-event h1)))
    (is (approx= 0.0 (first (:option-values h1))))
    (is (approx= 0.08 (second (:option-values h1))))
    (is (pos? (:confidence h1)))))

(deftest action-model-state-events-checkpoint-and-shock
  (let [c0 (ids/col-id 0)
        base {:seed 61
              :initial-columns [{:id c0 :atom :a0}]
              :initial-regions [{:id (fx/reg 0) :members [c0]}]}
        s0 (st/make-state (assoc base
                                 :action-model {:actions 2 :states 2 :outcomes 2
                                                :prior 1.0 :forget 0.5}))
        s1 (st/commit s0 {:action-transition {:action 0 :state 0 :next-state 1 :outcome 1}})
        s2 (st/commit s1 {:action-transition {:action 0 :state 0 :next-state 1 :outcome 1}})
        s3 (st/commit s2 {:action-transition {:action 1 :state 0 :next-state 0 :outcome 0}})
        m3 (:action-model s3)
        restored (cp/restore (cp/checkpoint s3))]
    (is (not (contains? (st/make-state base) :action-model))
        "action model is default-off and absent unless opted in")
    (is (= 3 (long (:observations m3))))
    (is (> (second (belief/transition-probs m3 0 0))
           (first (belief/transition-probs m3 0 0))))
    (is (> (first (belief/transition-probs m3 1 0))
           (second (belief/transition-probs m3 1 0))))
    (is (= m3 (:action-model restored)))
    (let [s4 (st/commit restored
                        {:action-transition {:action 0 :state 0 :next-state 1 :outcome 1}})
          s4-direct (st/commit s3
                               {:action-transition {:action 0 :state 0 :next-state 1 :outcome 1}})]
      (is (= (:action-model s4) (:action-model s4-direct))
          "restored state continues action-model updates identically"))
    (testing "invalid action-transition events fail deterministically"
      (is (= :invalid-input
             (error-of #(st/commit s0 {:action-transition {:action 0 :state 0}}))))
      (is (thrown? Exception
                   (st/commit s0 {:action-transition {:action 5 :state 0
                                                      :next-state 1 :outcome 1}}))))
    (testing "channel shocks discount action-model counts"
      (let [cnt {:channel-id :reward :type :count :K 1
                 :prior {:alpha 1.0 :beta 1.0}
                 :support-bins [{:lo 0 :hi :inf}]}
            sh0 (st/make-state
                 {:seed 62
                  :initial-columns [{:id c0 :atom :a0}]
                  :initial-regions [{:id (fx/reg 0) :members [c0]
                                     :channels {:reward cnt}}]
                  :action-model {:actions 2 :states 2 :outcomes 2
                                 :prior 1.0 :forget 1.0}})
            sh1 (st/commit sh0 {:channels {:reward 2.0}
                                :action-transition {:action 0 :state 0
                                                    :next-state 1 :outcome 1}})
            sh2 (st/commit sh1 {:channels {:reward 1.0}})
            sh3 (st/commit sh2 {:channels {:reward 1000.0}})
            ckal (get (:channel-calibration sh3) [(fx/reg 0) :reward])
            tc (:transition-counts (:action-model sh3))]
        (is (= :shock (:regime ckal)))
        (is (approx= (* 0.25 1.0) (get tc 1 0.0))
            "action-model transition counts are shock-discounted")
        (is (= :invalid-action-model
               (error-of #(st/make-state
                           (assoc base :action-model {:actions 0})))))
        (is (thrown? Exception
                     (st/make-state
                      (assoc base :action-model {:actions 2 :states 2
                                                 :outcomes 2 :forget 2.0}))))))))


(deftest decision-head-action-options-grow-and-shock-is-row-scoped
  (let [c0 (ids/col-id 0) c1 (ids/col-id 1)
        cnt {:channel-id :reward :type :count :K 1
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:lo 0 :hi :inf}]}
        s0 (st/make-state
            {:seed 71
             :initial-columns [{:id c0 :atom :a0} {:id c1 :atom :a1}]
             :initial-regions
             [{:id (fx/reg 0) :members [c0] :channels {:reward cnt}}
              {:id (fx/reg 1) :members [c1] :channels {:reward cnt}}]
             :action-model {:actions 2 :states 2 :outcomes 2
                            :prior 1.0 :forget 1.0}})
        s1 (st/commit s0
                      {:action-transition {:action 0 :state 0 :next-state 1
                                           :outcome 1 :region-id (fx/reg 0)}})
        s2 (st/commit s1
                      {:action-transition {:action 1 :state 1 :next-state 0
                                           :outcome 0 :region-id (fx/reg 1)}})
        h2 (get-in s2 [:regions (fx/reg 0) :decision-head])
        h2s (get-in s2 [:regions (fx/reg 1) :decision-head])
        s4 (st/commit s2 {:actions {:option 2 :reward 0.9}
                          :channel-events [{:region-id (fx/reg 0)
                                            :channel-id :reward :outcome 2.0}]})
        s5 (st/commit s4 {:channel-events [{:region-id (fx/reg 0)
                                            :channel-id :reward :outcome 1.0}]})
        s6 (st/commit s5 {:channel-events [{:region-id (fx/reg 0)
                                            :channel-id :reward :outcome 1000.0}]})
        h6 (get-in s6 [:regions (fx/reg 0) :decision-head])
        model6 (:action-model s6)
        tc (:transition-counts model6)
        row (fn [a s sp] (+ (* (+ (* a 2) s) 2) sp))]
    (is (= 3 (count (:option-values (get-in s4 [:regions (fx/reg 0) :decision-head]))))
        "action option index >= 2 grows per-action option values instead of dropping")
    (is (approx= 0.09 (nth (:option-values (get-in s4 [:regions (fx/reg 0) :decision-head])) 2)))
    (is (= :shock (get-in s6 [:channel-calibration [(fx/reg 0) :reward] :regime])))
    (is (approx= 0.25 (get tc (row 0 0 1) 0.0))
        "shock discounts the affected region's last transition row")
    (is (approx= 1.0 (get tc (row 1 1 0) 0.0))
        "shock leaves unrelated region/action rows intact")
    (is (not= (:channel-values h6) [0.0 0.0])
        "channel evidence updates separate channel evidence fields")
    (is (= (:option-values (get-in s4 [:regions (fx/reg 0) :decision-head]))
           (:option-values h6))
        "channel evidence does not alter per-action option values")))
