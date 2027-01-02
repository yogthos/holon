(ns holon.agent.inference-learning-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.emission :as em]
            [holon.agent.hierarchy-consolidation :as hcons]
            [holon.agent.hierarchical-inference-model :as him]
            [holon.agent.inference :as inf]
            [holon.agent.inference-control :as ctrl]
            [holon.agent.inference-model :as im]
            [holon.agent.inference-learning :as learn]
            [holon.agent.hierarchy-transfer :as htransfer]
            [holon.canonical :as canon]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- two-level []
  (inf/make-model
   {:sizes [2 2]
    :G [[[0.6 0.4] [0.4 0.6]]]
    :precisions [1.0]
    :pi0 1.0 :lambda 0.2 :min-pi 0.05 :max-pi 5.0
    :coupling-forget 0.9 :coupling-prune 1.0e-12
    :step-size 0.2 :max-sweeps 1 :max-backtracks 4}))

(deftest coupling-log-g-and-seeded-counts
  (let [m (two-level)
        counts {[0 0] 3.0 [1 1] 1.0}
        lg (inf/coupling-log-G m counts 1.0)]
    (is (= 1 (count lg)))
    (let [rows (first lg)
          row0 (first rows)
          row1 (second rows)
          z0 (+ (Math/exp (double (nth row0 0)))
                (Math/exp (double (nth row0 1))))
          z1 (+ (Math/exp (double (nth row1 0)))
                (Math/exp (double (nth row1 1))))]
      (is (approx? 1.0 z0 1e-10))
      (is (approx? 1.0 z1 1e-10))
      (is (approx? (/ 4.0 5.0) (Math/exp (double (nth row0 0))) 1e-10))
      (is (approx? (/ 1.0 5.0) (Math/exp (double (nth row0 1))) 1e-10))
      (is (approx? (/ 2.0 3.0) (Math/exp (double (nth row1 1))) 1e-10)))
    (let [uniform (inf/coupling-log-G m {} 1.0)]
      (is (approx? 0.5 (Math/exp (double (get-in uniform [0 0 0]))) 1e-10))
      (is (approx? 0.5 (Math/exp (double (get-in uniform [0 1 1]))) 1e-10)))
    (testing "partition seeding and seam merge"
      (let [part {:micro->basin {0 0 1 0 2 1 3 1}}
            m4 (inf/make-model
                {:sizes [4 2]
                 :G [[[0.25 0.25 0.25 0.25] [0.25 0.25 0.25 0.25]]]
                 :precisions [1.0]})
            seeded (learn/seed-counts
                    m4 {:partition part :micros [0 1 2 3] :basins [0 1]
                        :counts {0 2.0 1 1.0 2 0.0 3 0.0}})
            seam (learn/seed-counts
                  (assoc-in m4 [:coupling-counts 0] {[0 0] 1.0})
                  {:partition part :micros [0 1 2 3] :basins [0 1]
                   :counts {0 2.0 1 1.0}})]
        (is (= {[0 0] 2.0 [0 1] 1.0 [1 2] 1.0 [1 3] 1.0}
               (first (:coupling-counts seeded))))
        (is (= 3.0 (get-in seam [:coupling-counts 0 [0 0]]))
            "seam adds partition counts to existing counts")
        (is (= (inf/coupling-log-G (:model (learn/make-learner
                                            {:model seeded}))
                                  (first (:coupling-counts seeded)) 1.0)
               (get-in (learn/make-learner {:model seeded}) [:model :log-G])))
        (is (thrown? Exception (learn/seed-counts m4 {:partition {:bad 1} :micros [0] :basins [0] :counts {}})))))))

(deftest unvisited-parent-coupling-counts-do-not-decay
  (let [m (inf/make-model
           {:sizes [2 2]
            :G [[[0.5 0.5] [0.5 0.5]]]
            :precisions [1.0]
            :coupling-counts [{[0 0] 2.0 [0 1] 1.0 [1 0] 3.0 [1 1] 5.0}]})
        r {:joints [[[0.6 0.4] [0.0 0.0]]]}
        m1 (inf/update-coupling-counts m r {:forgetting 0.9 :innovation 1.0
                                            :prune 1e-12})
        c (first (:coupling-counts m1))]
    (is (approx? 2.4 (get c [0 0] 0.0) 1e-10))
    (is (approx? 1.3 (get c [0 1] 0.0) 1e-10))
    (is (approx? 3.0 (get c [1 0] 0.0) 1e-10)
        "unvisited parent row is unchanged")
    (is (approx? 5.0 (get c [1 1] 0.0) 1e-10)))
  (testing "partial responsibility scales parent decay"
    ;; responsibility 1/2 with innovation 1/2 is a visit of 1/4, which keeps
    ;; 1 - 1/4 (1 - 0.9) = 0.975 of the row and adds 1/4: 0.975 * 4 + 0.25 = 4.15
    (let [m (inf/make-model
             {:sizes [2 2]
              :G [[[0.5 0.5] [0.5 0.5]]]
              :precisions [1.0]
              :coupling-counts [{[0 0] 4.0 [1 0] 4.0}]})
          r {:joints [[[0.5 0.0] [0.0 0.0]]]}
          c (first (:coupling-counts
                    (inf/update-coupling-counts
                     m r {:forgetting 0.9 :innovation 0.5
                          :prune 1e-12})))]
      (is (approx? 4.15 (get c [0 0] 0.0) 1e-10))
      (is (approx? 4.0 (get c [1 0] 0.0) 1e-10)))))

(deftest a-visit-discounts-coupling-as-it-does-looks
  ;; with forget 0.9 a visit of w keeps 1 - w (1 - 0.9) and adds w
  ;;   w = 1     0.9   * 0    + 1    = 1
  ;;   w = 1/2   0.95  * 1    + 0.5  = 1.45
  ;;   w = 1/4   0.975 * 1.45 + 0.25 = 1.66375
  (let [visits [1.0 0.5 0.25]
        coupled (fn [m w]
                  (inf/update-coupling-counts m {:joints [[[w 0.0]]]}
                                              {:forgetting 0.9}))
        seen (fn [m w] (em/update m [0] {:s w}))]
    (doseq [[label totals]
            {"coupling" (map #(get-in % [:coupling-counts 0 [0 0]])
                             (reductions coupled
                                         (inf/make-model {:sizes [2 1]
                                                          :G [[[0.5 0.5]]]})
                                         visits))
             "looks" (map #(:n (em/state-node % :s))
                          (reductions seen (em/make-model {:width 8 :forget 0.9})
                                      visits))}]
      (is (every? true? (map #(approx? %1 %2 1e-12)
                             [1.0 1.45 1.66375] (rest totals)))
          (str label " " (vec totals)))))
  (testing "one that weighs more than 1 leaves nothing of what was there"
    ;; 1 - 3 (1 - 1/2) is below 0, and counts are not
    (let [m (inf/make-model {:sizes [2 1] :G [[[0.5 0.5]]]
                             :coupling-counts [{[0 0] 4.0 [0 1] 1.0}]})]
      (is (= [{[0 0] 3.0}]
             (:coupling-counts
              (inf/update-coupling-counts m {:joints [[[1.0 0.0]]]}
                                          {:forgetting 0.5 :innovation 3.0})))))))

(deftest a-basin-keeps-what-was-learned-of-it-while-the-agent-is-elsewhere
  ;; Basin 0 has the rooms 0 and 1, basin 1 the rooms 2 and 3. The agent spends
  ;; 40 ticks in the first two and then 200 in the others.
  (let [made (learn/make-learner
              {:model (inf/make-model
                       {:sizes [4 2]
                        :G [[[0.45 0.45 0.05 0.05] [0.05 0.05 0.45 0.45]]]
                        :coupling-counts [{[0 0] 5.0 [0 1] 5.0
                                           [1 2] 5.0 [1 3] 5.0}]})})
        walk (fn [basin-psi]
               (let [psi (fn [room]
                           [(mapv #(if (= room %) 0.0 -6.0) (range 4))
                            (basin-psi (quot room 2))])
                     stay (fn [learner ticks rooms]
                            (reduce #(:learner (learn/observe-step
                                                %1 {:log-psi (psi %2)}))
                                    learner (take ticks (cycle rooms))))
                     row (fn [learner]
                           (mapv #(get-in learner [:model :coupling-counts 0 [0 %]]
                                          0.0)
                                 (range 4)))
                     here (stay made 40 [0 1])]
                 [(row here) (row (stay here 200 [2 3]))]))]
    (testing "where the basin is known, its row is next to never visited"
      ;; Its posterior stays below 0.002 then and dwelling counts 1/4, so 200
      ;; ticks make less than a tenth of a visit. That keeps more than
      ;; 1 - 0.1 (1 - 0.99) = 0.999.
      (let [[before after] (walk #(assoc [-4.0 -4.0] % 0.0))]
        (doseq [room [0 1]]
          (is (< (* 0.99 (before room)) (after room) (* 1.01 (before room)))
              (str "room " room ": " (before room) " then " (after room))))))
    (testing "where it is only told by the room, its rooms are still its own"
      (let [[_ after] (walk (constantly [0.0 0.0]))]
        (is (< (reduce max (drop 2 after)) (reduce min (take 2 after)))
            (pr-str after))))))

(deftest coupling-rows-rescale-only-above-effective-count-cap
  (let [m (inf/make-model
           {:sizes [2 2]
            :G [[[0.5 0.5] [0.5 0.5]]]
            :precisions [1.0]
            :max-effective-count 4.0
            :coupling-counts [{[0 0] 4.0 [1 0] 4.0}]})
        r {:joints [[[0.5 0.0] [0.0 0.0]]]}
        c (first (:coupling-counts
                  (inf/update-coupling-counts
                   m r {:innovation 0.5 :prune 1e-12})))]
    (is (approx? 4.0 (get c [0 0] 0.0) 1e-10)
        "visited row is capped after adding responsibility")
    (is (approx? 4.0 (get c [1 0] 0.0) 1e-10)
        "unvisited row is not rescaled")))

(deftest learner-made-from-model-options-keeps-each-of-them
  (let [options {:precisions [0.7] :pi0 0.8 :lambda 0.3 :min-pi 0.1 :max-pi 4.0
                 :step-size 0.2 :backtrack-factor 0.4 :max-backtracks 4
                 :max-sweeps 2 :grad-tol 1.0e-6 :coupling-forget 0.9
                 :coupling-prune 1.0e-9 :max-effective-count 3.0}
        made (learn/make-learner (merge {:sizes [2 2] :G [[[0.6 0.4] [0.4 0.6]]]}
                                        options))
        psi [[2.0 -2.0] [2.0 -2.0]]
        learned (nth (iterate #(:learner (learn/observe-step
                                          % {:log-psi psi :state-changed? true}))
                              made) 40)
        row (for [[[p _] v] (get-in learned [:model :coupling-counts 0])
                  :when (zero? (long p))] v)]
    (is (= options (select-keys (:model made) (keys options))))
    (is (approx? 3.0 (reduce + row) 1e-9) "and the cap on evidence is the one used")))

(deftest shock-signals-remain-targeted-after-evidence-update
  (let [base (learn/make-learner {:model (two-level)
                                  :update-precisions? false})
        psi [[0.2 -0.1] [-0.3 0.4]]
        calm (learn/observe-step base {:log-psi psi})
        shocked (learn/observe-step base {:log-psi psi
                                          :shock-residual 100.0})]
    (is (false? (get-in calm [:metrics :shock?])))
    (is (true? (get-in shocked [:metrics :shock?])))
    (is (< (get-in shocked [:metrics :g-safe])
           (get-in calm [:metrics :g-safe])))
    (is (= (select-keys (:metrics calm) [:shock? :shock-sources :g-safe])
           (select-keys (:metrics (learn/observe-step (:learner shocked) {:log-psi psi})) [:shock? :shock-sources :g-safe]))
        "an alarm is over with the step that raised it, also if the next one brings no residual")))

(deftest innovation-weighted-counts-and-dwelling
  (let [psi [[0.2 -0.1] [-0.3 0.4]]
        base (learn/make-learner {:model (two-level)
                                  :dwell-innovation 0.25
                                  :update-precisions? false})
        r0 (inf/tree-bp (:model base) psi)
        s1 (learn/observe-step base {:log-psi psi :state-changed? true})
        c1 (first (get-in s1 [:model :coupling-counts]))
        expected1 (into {}
                        (for [p (range 2) c (range 2)
                              :let [v (double (get-in (:model base)
                                                      [:coupling-counts 0
                                                       [p c]] 0.0))]]
                          [[p c] v]))
        expected1 (reduce (fn [m [p row]]
                            (reduce (fn [m2 [c q]]
                                      (let [k [p c]]
                                        (assoc m2 k (+ (double (get m2 k 0.0))
                                                       (* 1.0 (double q))))))
                                    m (map-indexed vector row)))
                          expected1 (map-indexed vector (first (:joints r0))))
        s2 (learn/observe-step (:learner s1)
                               {:log-psi psi :state-changed? false})
        r1 (inf/tree-bp (:model (:learner s1)) psi)
        c2 (first (get-in s2 [:model :coupling-counts]))
        j1 (first (:joints r1))
        kept (mapv (fn [row]
                     (- 1.0 (* 0.25 (reduce + 0.0 (map double row)) 0.1)))
                   j1)
        expected2 (reduce (fn [m [p row]]
                            (reduce (fn [m2 [c q]]
                                      (let [k [p c]]
                                        (assoc m2 k (+ (* (nth kept p)
                                                          (double (get m2 k 0.0)))
                                                       (* 0.25 (double q))))))
                                    m (map-indexed vector row)))
                          c1
                          (map-indexed vector j1))]
    (is (= 1.0 (double (get-in s1 [:metrics :innovation]))))
    (is (= 0.25 (double (get-in s2 [:metrics :innovation]))))
    (doseq [[k v] expected1]
      (is (approx? v (double (get c1 k 0.0)) 1e-10) (str "step1 " k)))
    (doseq [[k v] expected2]
      (is (approx? v (double (get c2 k 0.0)) 1e-10) (str "step2 " k)))
    (is (= (inf/coupling-log-G (:model (:learner s1)) c1 1.0)
           (get-in (:learner s1) [:model :log-G]))
        "empirical coupling prior G_l updates from accumulated N_l")
    (let [s1b (learn/observe-step base {:log-psi psi :boundary? true})]
      (is (= 1.0 (double (get-in s1b [:metrics :innovation])))))))

(deftest nonstationary-adaptation-and-precision-bounds
  (let [m (two-level)
        p0 [[1.0 -1.0] [0.0 0.0]]
        p1 [[-1.0 1.0] [0.0 0.0]]
        learner (learn/make-learner
                 {:model (assoc m :coupling-forget 0.999) :dwell-innovation 0.1
                  :precision-sweeps 1})
        frozen (learn/make-learner
                {:model (assoc m :coupling-forget 1.0)
                 :update-precisions? false :coupling-forget 1.0})
        train (fn [l n psi]
                (reduce (fn [l _] (:learner (learn/observe-step l {:log-psi psi})))
                        l (range n)))
        adapted (train learner 20 p0)
        adapted (train adapted 40 p1)
        frozen-l (train frozen 20 p0)
        frozen-l (train frozen-l 40 p1)
        res-a (inf/tree-bp (:model adapted) p1)
        res-f (inf/tree-bp (:model frozen-l) p1)]
    (is (<= (double (:free-energy res-a))
            (+ (double (:free-energy res-f)) 0.01))
        "cumulative learning achieves equal or lower free energy than frozen on changed context")
    (is (not= (get-in adapted [:model :coupling-counts])
              (get-in frozen-l [:model :coupling-counts]))
        "learner accumulates different empirical evidence")
    (is (not= (get-in adapted [:model :log-G])
              (get-in frozen-l [:model :log-G])))
    (testing "shock safety and bounds over long runs"
      (let [pre (ctrl/control-precision
                 {:pi 1.0 :u-plan 0.0 :recovery-velocity 0.0
                  :floor-proximity 0.0
                  :drive-features {:needs {} :total-drive 0.0}})
            region-shock (ctrl/control-precision
                          {:pi 1.0 :u-plan 0.0 :recovery-velocity 0.0
                           :floor-proximity 0.0
                           :regions {:channel-calibration
                                     {:c {:regime :shock}}}
                           :drive-features {:needs {} :total-drive 0.0}})
            damage-shock (ctrl/control-precision
                          {:pi 1.0 :u-plan 0.0 :recovery-velocity 0.0
                           :floor-proximity 0.0 :damage 1.0
                           :drive-features {:needs {} :total-drive 0.0}})
            hierarchy-shock (ctrl/control-precision
                             {:pi 1.0 :u-plan 0.0 :recovery-velocity 0.0
                              :floor-proximity 0.0
                              :hierarchy {:clock {:tick 5}
                                          :shock {:last-shock-tick 5}}
                              :drive-features {:needs {} :total-drive 0.0}})]
        (is (pos? (double (:precision pre))))
        (is (< (double (:precision region-shock))
               (* 0.2 (double (:precision pre)))))
        (is (< (double (:precision damage-shock))
               (* 0.2 (double (:precision pre)))))
        (is (< (double (:precision hierarchy-shock))
               (* 0.2 (double (:precision pre))))))
      (let [l0 (learn/make-learner {:model m :precision-sweeps 1})
            shock-l (:learner (learn/observe-step l0 {:log-psi p0 :damage 1.0}))
            alarm-l (:learner (learn/observe-step l0 {:log-psi p0
                                                     :shock-residual 6.0}))]
        (is (true? (get-in shock-l [:metrics :shock?])))
        (is (< (double (get-in shock-l [:metrics :pi-control]))
               (double (get-in shock-l [:metrics :base-control-precision]))))
        (is (true? (get-in alarm-l [:metrics :shock?]))
            "CUSUM residual alarm triggers immediate control attenuation"))
      (let [l (reduce (fn [l i]
                        (:learner (learn/observe-step
                                   l {:log-psi (if (even? (long i)) p0 p1)})))
                      (learn/make-learner {:model m :precision-sweeps 1})
                      (range 10000))]
        (is (= 10000 (long (:timestep l))))
        (is (every? #(and (canon/finite-number? %)
                          (<= 0.05 (double %) 5.0))
                    (get-in l [:model :precisions])))
        (is (every? #(and (canon/finite-number? %)
                          (>= (double %) 0.0))
                    (vals (first (get-in l [:model :coupling-counts])))))
        (is (every? true?
                    (map #(and (canon/finite-number? %)
                               (<= 0.05 (double %) 5.0))
                         (get-in l [:metrics :precision]))))
        (is (every? #(and (canon/finite-number? %)
                          (< (Math/abs (double %)) Double/POSITIVE_INFINITY))
                    (get-in l [:metrics :free-energy-history])))))))

(defn- full-partition [m2b]
  (let [b2m (reduce-kv (fn [m micro basin]
                         (update m basin (fnil conj []) micro))
                       {} m2b)
        basins (into {} (for [[b ms] b2m]
                          [b {:id b :members (vec ms) :size (count ms)
                              :confidence 1.0}]))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency {} :portals {}
     :metrics {:n-micro (count m2b) :n-basins (count b2m)
               :micro-diameter 1 :basin-diameter 1
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition
     :canonical-order (canon/sort-canonical (keys m2b))}))

(deftest coupling-count-transfer-across-split-and-merge
  (let [old-part (full-partition {:m0 :a :m1 :a :m2 :b :m3 :b})
        split-part (full-partition {:m0 :a1 :m1 :a2 :m2 :b :m3 :b})
        merge-part (full-partition {:m0 :m :m1 :m :m2 :m :m3 :m})
        m0 (assoc (two-level) :coupling-counts
                  [{[0 0] 2.0 [0 1] 4.0 [1 0] 6.0 [1 1] 8.0}])
        old-parents [:a :b] new-parents [:a1 :a2 :b]
        split (learn/transfer-across-partition
               m0 {:old-partition old-part
                   :old-parents old-parents
                   :new-partition split-part
                   :new-parents new-parents})
        merged (learn/transfer-across-partition
                m0 {:old-partition old-part
                    :old-parents old-parents
                    :new-partition merge-part
                    :new-parents [:m]})]
    (is (= 3 (get-in split [:model :sizes 1])))
    (is (= 1 (get-in merged [:model :sizes 1])))
    (let [c0 (first (get-in split [:model :coupling-counts]))]
      (is (approx? 1.0 (get c0 [0 0] 0.0) 1e-10))
      (is (approx? 2.0 (get c0 [0 1] 0.0) 1e-10))
      (is (approx? 1.0 (get c0 [1 0] 0.0) 1e-10))
      (is (approx? 2.0 (get c0 [1 1] 0.0) 1e-10))
      (is (approx? 6.0 (get c0 [2 0] 0.0) 1e-10))
      (is (approx? 8.0 (get c0 [2 1] 0.0) 1e-10))
      (is (= (inf/coupling-log-G (:model split) c0 1.0)
             (get-in split [:model :log-G]))))
    (let [cm (first (get-in merged [:model :coupling-counts]))]
      (is (approx? 8.0 (get cm [0 0] 0.0) 1e-10))
      (is (approx? 12.0 (get cm [0 1] 0.0) 1e-10)))
    (is (map? (htransfer/partition-transfer-map old-part split-part {})))))

(deftest a-learner-keeps-the-coupling-prior-of-its-model
  (let [options {:sizes [2 2] :G [[[0.6 0.4] [0.4 0.6]]] :coupling-prior 3.0}
        model (inf/make-model (assoc options :coupling-counts [{[0 0] 2.0 [1 1] 4.0}]))
        learner (learn/make-learner {:model model})
        partitions {:old-partition (full-partition {:m0 :a :m1 :a :m2 :b :m3 :b})
                    :old-parents [:a :b]
                    :new-partition (full-partition {:m0 :m :m1 :m :m2 :m :m3 :m})
                    :new-parents [:m]}]
    (doseq [[label m]
            {"of the model" (:model learner)
             "given to the learner" (:model (learn/make-learner
                                             {:model (assoc model :coupling-prior 1.0)
                                              :coupling-prior 3.0}))
             "among the options of a model" (:model (learn/make-learner options))
             "after a step" (:model (learn/observe-step
                                     learner {:log-psi [[0.2 -0.1] [-0.3 0.4]]}))
             "after seeding" (learn/seed-counts
                              model {:partition {:micro->basin {0 0 1 1}}
                                     :micros [0 1] :basins [0 1]})
             "after a transfer" (:model (learn/transfer-across-partition
                                         learner partitions))}]
      (testing label
        (is (= 3.0 (:coupling-prior m)))
        (is (= (inf/coupling-log-G m (:coupling-counts m) 3.0) (:log-G m)))))))

(deftest merge-state-evidence-remaps-parents-at-the-next-level
  (let [model (inf/make-model
               {:sizes [3 3 3]
                :G [[[0.5 0.25 0.25] [0.5 0.25 0.25] [0.5 0.25 0.25]]
                    [[0.5 0.25 0.25] [0.5 0.25 0.25] [0.5 0.25 0.25]]]
                :coupling-counts [{[1 0] 1.0 [0 1] 2.0 [2 2] 4.0}
                                  {[1 1] 8.0 [0 1] 16.0}]})
        merged (im/merge-state-evidence
                model 2 1 {0 {1 2 2 0}
                           1 {1 0 2 1}
                           2 {1 2 2 0}})]
    (is (= {[0 0] 1.0 [0 2] 2.0 [2 2] 4.0}
           (get-in merged [:coupling-counts 0])))
    (is (= {[2 0] 8.0 [0 0] 16.0}
           (get-in merged [:coupling-counts 1])))))

(deftest free-energy-routes-into-consolidation-residual-window
  (let [coord {:config {:level-horizon 2 :spawn-min-evidence 4}
               :spawn {:evidence-window []}}
        c1 (hcons/record-residual
            coord {:drive-features {:needs {} :total-drive 0.0}
                   :tree-free-energy 0.75})
        c2 (hcons/record-residual
            c1 {:drive-features {:needs {} :total-drive 0.0}
                :free-energy 0.25})
        c3 (hcons/record-residual
            c2 {:drive-features {:needs {} :total-drive 0.0}
                :tree-free-energy 1.75})]
    (is (= [0.0] (get-in c1 [:spawn :evidence-window]))
        "initial free energy establishes the baseline without residual")
    (is (= [0.0 0.0] (get-in c2 [:spawn :evidence-window]))
        "reduction below baseline stays non-positive")
    (is (> (double (peek (get-in c3 [:spawn :evidence-window]))) 0.0)
        "unexpected increase above baseline produces residual")
    (is (= [0.0] (get-in (hcons/record-residual coord {:drive-features
                                                       {:needs {}
                                                        :total-drive 0.0}})
                         [:spawn :evidence-window])))))


(deftest hierarchy-rebuild-preserves-and-extends-pi0
  (let [cfg (him/normalize-config {})
        old-c {:cfg cfg :ids [[0] [0]] :partitions {}}
        new-c {:cfg cfg :ids [[0 1] [0] [0]] :partitions {}}
        learner {:model (inf/make-model
                         {:sizes [1 1] :G [[[1.0]]] :coupling-counts [{}]
                          :pi0 [2.5]})
                 :metrics {}}
        rebuilt ((var-get #'holon.agent.hierarchical-inference-model/rebuild-learner)
                 learner old-c new-c)]
    (is (= [2.5 1.0] (get-in rebuilt [:model :pi0])))
    (is (= [1.0 1.0] (get-in rebuilt [:model :precisions]))))
  (let [cfg (him/normalize-config {})
        old-c {:cfg cfg :ids [[0] [0]] :partitions {}}
        new-c {:cfg cfg :ids [[0 1] [0]] :partitions {}}
        learner {:model (inf/make-model
                         {:sizes [1 1] :G [[[1.0]]] :coupling-counts [{}]
                          :pi0 2.5})
                 :metrics {}}
        rebuilt ((var-get #'holon.agent.hierarchical-inference-model/rebuild-learner)
                 learner old-c new-c)]
    (is (= 2.5 (get-in rebuilt [:model :pi0])))))

(deftest change-detector-rejects-false-and-clears-alarm-without-residual
  (is (thrown? Exception (learn/make-learner {:model (two-level) :change-detector false})))
  (let [l0 (learn/make-learner {:model (two-level) :update-precisions? false})
        psi [[0.2 -0.2] [0.2 -0.2]]
        s1 (learn/observe-step l0 {:log-psi psi :shock-residual 6.0})
        s2 (learn/observe-step (:learner s1) {:log-psi psi})]
    (is (true? (get-in s1 [:metrics :shock?])))
    (is (false? (get-in s2 [:metrics :shock?]))
        "auto change detector alarm must clear on subsequent step without shock-residual")))
