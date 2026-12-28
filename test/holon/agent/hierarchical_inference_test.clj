(ns holon.agent.hierarchical-inference-test
  (:require [clojure.edn :as edn]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.emission :as em]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchical-inference :as hinf]
            [holon.agent.hierarchical-inference-model :as hmodel]
            [holon.agent.hierarchical-inference-control :as hcontrol]
            [holon.agent.hierarchical-inference-observation :as hobs]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.agent.inference :as inf]
            [holon.agent.inference-control :as ctrl]
            [holon.agent.inference-model :as inf-model]
            [holon.agent.inference-perception :as ip]
            [holon.agent.semimarkov :as semimarkov]
            [holon.agent.working-context :as wc]
            [holon.region.belief :as belief]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- canon-number? [x]
  (and (number? x) (== (double x) (double x))
       (< (Math/abs (double x)) Double/POSITIVE_INFINITY)))

(defn- runtime-key [r]
  ((var-get (resolve 'holon.sensorimotor.runtime-test/runtime-key)) r))

(defn- hierarchy-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/hierarchy-runtime-opts))))

(defn- hierarchical-opts
  ([] (hierarchical-opts {}))
  ([hinf-cfg]
   (assoc-in (hierarchy-opts) [:config :hierarchical-inference] hinf-cfg)))

(defn- state-only [r]
  (dissoc r :holon.sensorimotor.runtime/config
            :holon.sensorimotor.runtime/collaborators))

(deftest inference-config-and-validation
  (let [cfg (hinf/normalize-config
             {:hierarchical-inference
              {:emission {:max-bits-per-state 8}
               :max-observe-bits 16
               :ablate {:goal? false :precision? false}}})]
    (is (= 8 (get-in cfg [:emission :max-bits-per-state])))
    (is (= 16 (:max-observe-bits cfg)))
    (is (= :argmax (get-in (hinf/normalize-config {}) [:combine :selection-mode])))
    (is (false? (get-in cfg [:ablate :goal?])))
    (is (approx? 0.25 (get-in cfg [:learner :dwell-innovation]) 1e-12))
    (is (true? (get-in cfg [:learner :update-coupling?])))
    (is (false? (get-in cfg [:learner :update-precisions?])))
    (is (not (contains? hinf/defaults :max-states))
        "unused max-states option is not part of the inference config")
    (is (not (contains? hinf/defaults :max-basins))
        "unused max-basins option is not part of the inference config"))
  (doseq [bad [{:hierarchical-inference {:max-observe-bits 0}}
               {:hierarchical-inference {:ablate {:emission? :no}}}
               {:hierarchical-inference {:emission {:max-bits-per-state 0}}}
               {:hierarchical-inference {:unsupported 1 :max-observe-bits 0}}]]
    (is (thrown? Exception (hinf/normalize-config bad)) (pr-str bad))))

(defn- two-state-context []
  (let [am0 (belief/make-action-model
             {:actions 2 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
        tc (vec (for [a (range 2) s (range 2) sp (range 2)]
                  (if (and (= a 1) (= s 0) (= sp 1)) 10.0
                      (if (= s sp) 10.0 0.0))))
        am (assoc am0 :transition-counts tc :observations 40)
        reg (first (grounding/ensure-state
                    (first (grounding/ensure-state
                            (grounding/make-state-registry {:max-active 4})
                            :s0))
                    :s1))
        g {:registry reg :outcome-schema
           (grounding/make-outcome-schema [] [])
           :current-id :s0}
        r0 {:regions {:regions {:r {:channels {}}}}
            :grounding g}
        h0 (h/make-coordinator
            {:config {:enabled? true :max-levels 2 :min-basin-size 1
                      :consolidation-interval 100 :min-evidence-observations 100}
             :outcome-schema (get-in g [:outcome-schema])
             :registry reg :actions 2 :action-model am})]
    {:action-model am :registry reg :grounding g :hierarchy h0
     :runtime r0}))

(deftest direct-step-caps-precision-and-telemetry
  (let [ctx0 (two-state-context)
        cfg {:hierarchical-inference
             {:emission {:max-bits-per-state 3 :alpha0 1.0 :beta0 4.0}
              :max-observe-bits 5 :max-coupling-entries 2
              :learner {:precision-sweeps 1 :max-sweeps 1}
              :diffusion-steps 4}}
        inf0 (hinf/make-state
              {:runtime-config cfg :action-model (:action-model ctx0)
               :width 12 :registry (:registry ctx0)
               :hierarchy (:hierarchy ctx0)})
        ctx (merge ctx0
                   {:step 0 :config cfg
                    :env-observation {:state-id :s0 :channels {}}
                    :observation {:sensory {:block-order [:a]}}
                    :features [0 1 2 3 4 5 6]
                    :beliefs {:action-model (:action-model ctx0)}
                    :drive-features {:needs {} :total-drive 0.0}
                    :uncertainty 0.0
                    :runtime {:regions {:regions {:r {:channels {}}}}}})
        s1 (hinf/step inf0 ctx)
        s2 (hinf/step (:state s1) (assoc-in ctx [:env-observation :state-id] :s1))
        st (:state s2)
        m (:metrics s2)]
    (is (= 1 (:schema-version st)))
    (is (= :hierarchical-inference (:type st)))
    (is (= 2 (long (:timestep st))))
    (is (approx? 1.0 (reduce + 0.0 (:state-belief (:decision s2))) 1e-9))
    (is (= 2 (count (:state-belief (:decision s2)))))
    (is (every? #(and (canon-number? %) (<= 0.0 (double %) 1.0))
                (:state-belief (:decision s2))))
    (is (contains? m :tree-free-energy))
    (is (number? (:tree-free-energy m)))
    (is (<= 0.0 (double (:novelty-mass m)) 1.0))
    (is (integer? (:outer-sweeps m)))
    (is (>= (long (:outer-sweeps m)) 0))
    (is (boolean? (:converged? m)))
    (is (= (:precision m) (get-in st [:learner :model :precisions])))
    (is (every? #(<= 0.05 (double %) 5.0) (:precision m)))
    (testing "sparse caps hold after repeated updates"
      (let [st8 (reduce (fn [l _]
                          (:state (hinf/step l
                                             (assoc ctx :features [0 1 2 3 4 5 6 7 8]))))
                        inf0 (range 8))
            counts (get-in st8 [:learner :model :coupling-counts])
            em (:emission st8)]
        (is (every? #(<= (count (:counts %)) 3) (vals (:states em))))
        (is (<= (reduce + 0 (map count counts)) 2))
        (is (hinf/validate-state st8))
        (is (= 3 (count (get-in st8 [:emission :states 0 :counts] {}))))))
    (testing "telemetry derives F_t/Pi_l/novelty/sweeps/convergence/policy"
      (let [tel (hinf/telemetry-summary st 0.25)]
        (is (approx? (:tree-free-energy m) (:free-energy tel) 1e-12))
        (is (= (:precision m) (:precisions tel)))
        (is (approx? (:novelty-mass m) (:novelty-mass tel) 1e-12))
        (is (= (long (:outer-sweeps m)) (long (:outer-sweeps tel))))
        (is (= (boolean (:converged? m)) (:converged? tel)))
        (is (approx? 0.25 (:policy-complexity tel) 1e-12))))))

(defn- inference-ctx
  ([am cfg] (inference-ctx am cfg nil))
  ([am cfg registry]
   {:step 0 :config cfg
    :grounding (when registry {:registry registry})
   :env-observation {:state-id :a :channels {}}
   :observation {:sensory {:block-order [:a]}}
   :features [0 1]
   :beliefs {:action-model am}
   :regions {:action-model am :regions {:r {:channels {}}}}
   :drive-features {:needs {} :total-drive 0.0}
   :uncertainty 0.0
   :runtime {:regions {:regions {:r {:channels {}}}}}}))

(deftest level0-masks-unallocated-slots-and-keys-emissions-by-index
  (let [am (belief/make-action-model
            {:actions 2 :states 4 :outcomes 2 :prior 1.0 :forget 1.0})
        one (first (grounding/ensure-state
                    (grounding/make-state-registry {:max-active 4}) :a))
        two (first (grounding/ensure-state
                    (first (grounding/ensure-state
                            (grounding/make-state-registry {:max-active 4}) :a))
                    :b))
        cfg (hinf/normalize-config
             {:hierarchical-inference {:emission {:max-bits-per-state 8}}})
        inf1 (hinf/make-state {:runtime-config cfg :action-model am
                               :width 8 :registry one})
        s1 (hinf/step inf1 (inference-ctx am cfg one))
        q1 (get-in s1 [:decision :state-belief])
        inf2 (hinf/make-state {:runtime-config cfg :action-model am
                               :width 8 :registry two})
        s2 (hinf/step inf2 (inference-ctx am cfg two))
        q2 (get-in s2 [:decision :state-belief])
        em1 (get-in s1 [:state :emission])]
    (is (= [0] (:active-state-indices inf1)))
    (is (= [0 1] (:active-state-indices inf2)))
    (is (approx? 1.0 (double (nth q1 0)) 1e-9))
    (is (every? #(< (double %) 1e-12) (subvec (vec q1) 1))
        "unallocated slots are masked from level0 psi")
    (is (approx? 0.95 (double (nth q2 0)) 1e-9)
        "the observed state id is evidence with its stated reliability")
    (is (approx? 0.05 (double (nth q2 1)) 1e-9))
    (is (every? #(< (double %) 1e-12) (subvec (vec q2) 2))
        "step0 mass on allocated states only")
    (is (= [0] (vec (keys (:states em1))))
        "emission updates write only allocated slot index 0")
    (is (pos? (double (:n (get-in em1 [:states 0])))))
    (is (not (contains? (:states em1) :a))
        "emission nodes stay keyed by allocated index, not external id")))

(deftest novelty-mass-uses-active-slots-and-sdr-precision
  (let [cfg (hinf/normalize-config {})
        em0 (em/make-model
             {:width 8 :alpha0 1.0 :beta0 9.0 :pi-emit 1.5 :kbar 2.0
              :states {0 {:n 20.0 :counts {0 18.0 1 18.0}}}})
        inf {:config cfg :width 8 :state-ids [:a 1 2 3]
             :active-state-indices [0] :emission em0}
        bits [2 3]
        pi (em/sdr-precision em0 bits)
        ll-known (get (em/log-likelihoods em0 [0] bits) 0 0.0)
        lp-known (Math/log 0.95)
        l-nov (+ (* pi (em/novelty-log-likelihood em0 bits))
                 (Math/log 0.05))
        l-known (+ (* pi ll-known) lp-known)
        expected (/ (Math/exp l-nov) (+ (Math/exp l-known)
                                        (Math/exp l-nov)))
        nov (hmodel/novelty-mass inf cfg bits)
        zero-em (em/make-model {:width 8 :alpha0 1.0 :beta0 9.0
                                :pi-emit 1.5 :kbar 2.0})
        inf-zero {:config cfg :width 8 :state-ids [:a 1 2 3]
                  :active-state-indices [0] :emission zero-em}]
    (is (approx? expected (double nov) 1e-9)
        "novelty mass applies sdr-precision and excludes unallocated slots")
    (is (approx? 0.05 (double (hmodel/novelty-mass inf-zero cfg [0 1])) 1e-9)
        "untrained virtual novelty stays at the 5% prior floor")))

(deftest sync-state-preserves-external-id-remap-counts-and-emission-key
  (let [am (belief/make-action-model
            {:actions 2 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
        hmap {:levels [{} {:basin-map
                           {:micro->basin {:a :b0 :b :b0}
                            :basin->micros {:b0 [:a :b]}}}]}
        cfg (hinf/normalize-config {})
        em0 (em/make-model {:width 8 :states {0 {:n 1.0 :counts {0 1.0}}}})
        inf0 (-> (hinf/make-state {:runtime-config cfg :action-model am
                                   :width 8 :hierarchy hmap})
                 (assoc :emission em0)
                 (assoc-in [:learner :model :coupling-counts 0] {[0 0] 4.0}))
        reg (first (grounding/ensure-state
                    (first (grounding/ensure-state
                            (grounding/make-state-registry {:max-active 4}) :a))
                    :b))
        ctx (-> (inference-ctx am cfg reg)
                (assoc :hierarchy hmap))
        inf1 (hmodel/sync-state inf0 ctx)]
    (is (= [:a :b] (:state-ids inf1)))
    (is (= {[0 0] 4.0}
           (get-in inf1 [:learner :model :coupling-counts 0]))
        "external id binding preserves slot coupling counts")
    (is (= 1.0 (get-in inf1 [:emission :states 0 :n]))
        "emission node keyed by index survives external id binding")))

(deftest emission-evidence-is-discounted-by-the-visits-that-were-inferred
  (let [{:keys [action-model registry]} (two-state-context)
        look {:s0 [0 1 2 3] :s1 [0 4 5 6]}
        made (hinf/make-state {:runtime-config {} :action-model action-model
                               :width 16 :registry registry})
        visit (fn [inf id]
                (:state (hinf/step inf (-> (inference-ctx action-model {} registry)
                                           (assoc :features (look id))
                                           (assoc-in [:env-observation :state-id] id)))))
        learned (reductions visit made (concat (repeat 15 :s0) (repeat 15 :s1)))
        away (reductions visit (last learned) (repeat 200 :s0))
        forget (get-in made [:emission :forget])
        known (fn [inf]
                (- (em/log-likelihood (:emission inf) 1 (look :s1))
                   (em/novelty-log-likelihood (:emission inf) (look :s1))))]
    (is (= 0.98 forget))
    (doseq [i [0 1]
            :let [beliefs (map #(nth (get-in % [:last-decision :state-belief]) i)
                               (concat (rest learned) (rest away)))]]
      (is (approx? (reduce (fn [n q] (+ (* (- 1.0 (* q (- 1.0 forget))) n) q))
                           0.0 beliefs)
                   (get-in (last away) [:emission :states i :n]) 1e-6)
          (str "state " i)))
    (is (> (known (last learned)) 5.0))
    (is (approx? (known (last learned)) (known (last away)) 0.2)
        "200 ticks elsewhere, each with a small belief in it, are no visit")))

(defn- basin-hierarchy [micro->basin basin->micros]
  (let [basins (vec (keys basin->micros))]
    {:levels [{} {:basin-map {:micro->basin micro->basin
                              :basin->micros basin->micros}}
               {:basin-map
                {:micro->basin (zipmap basins (repeat :root))
                 :basin->micros {:root basins}}}]}))

(defn- bound-registry []
  (first (grounding/ensure-state
          (first (grounding/ensure-state
                  (grounding/make-state-registry {:max-active 4}) :s0))
          :s1)))

(defn- remap-context [old-h]
  (let [am (belief/make-action-model
            {:actions 2 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
        cfg (hinf/normalize-config {})
        reg (bound-registry)
        inf0 (hinf/make-state {:runtime-config cfg :action-model am
                               :width 8 :registry reg :hierarchy old-h})]
    {:sync (fn [counts new-h]
             (hmodel/sync-state
              (assoc-in inf0 [:learner :model :coupling-counts 0] counts)
              {:action-model am :hierarchy new-h
               :grounding {:registry reg}
               :regions {:action-model am}}))}))

(deftest sync-state-remaps-parent-counts-across-split-and-merge
  (let [old-b {:micro->basin {:s0 :b0 :s1 :b0}
               :basin->micros {:b0 [:s0 :s1]}}
        split-b {:micro->basin {:s0 :b0 :s1 :b1}
                 :basin->micros {:b0 [:s0] :b1 [:s1]}}
        old-split (basin-hierarchy (:micro->basin old-b) (:basin->micros old-b))
        new-split (basin-hierarchy (:micro->basin split-b) (:basin->micros split-b))
        split-ctx (remap-context old-split)
        split ((:sync split-ctx) {[0 0] 2.0 [0 1] 6.0} new-split)
        split-counts (get-in split [:learner :model :coupling-counts 0])
        merge-old-b {:micro->basin {:s0 :b0 :s1 :b1}
                     :basin->micros {:b0 [:s0] :b1 [:s1]}}
        merge-new-b {:micro->basin {:s0 :bm :s1 :bm}
                     :basin->micros {:bm [:s0 :s1]}}
        merge-old (basin-hierarchy (:micro->basin merge-old-b) (:basin->micros merge-old-b))
        merge-new (basin-hierarchy (:micro->basin merge-new-b) (:basin->micros merge-new-b))
        merge-ctx (remap-context merge-old)
        merged ((:sync merge-ctx) {[0 0] 2.0 [1 1] 6.0} merge-new)
        merge-counts (get-in merged [:learner :model :coupling-counts 0])]
    (is (= {[0 0] 1.0 [1 0] 1.0 [0 1] 3.0 [1 1] 3.0}
           split-counts)
        "split maps old parent counts onto every new parent basin")
    (is (= {[0 0] 2.0 [0 1] 6.0} merge-counts)
        "merge combines old parent rows into surviving parent index")))

(deftest configured-evidence-caps-hold-through-construction-updates-and-rebuilds
  (let [{:keys [action-model registry]} (two-state-context)
        one-basin (basin-hierarchy {:s0 :b0 :s1 :b0} {:b0 [:s0 :s1]})
        two-basins (basin-hierarchy {:s0 :b0 :s1 :b1} {:b0 [:s0] :b1 [:s1]})
        caps (juxt #(get-in % [:learner :model :max-effective-count])
                   #(get-in % [:emission :max-effective-count]))
        walk (fn [inf hierarchy]
               (reduce (fn [inf id]
                         (:state (hinf/step
                                  inf (-> (inference-ctx action-model {} registry)
                                          (assoc :hierarchy hierarchy
                                                 :features [0 1 2 3])
                                          (assoc-in [:env-observation :state-id] id)))))
                       inf (concat (repeat 20 :s0) (repeat 20 :s1))))]
    (doseq [max-entries [256 2]
            :let [made (hinf/make-state
                        {:runtime-config
                         {:hierarchical-inference
                          {:learner {:max-effective-count 3.0}
                           :emission {:max-effective-count 4.0 :max-bits-per-state 2}
                           :max-coupling-entries max-entries}}
                         :action-model action-model :width 8
                         :registry registry :hierarchy one-basin})]]
      (is (= [3.0 4.0] (caps made)) "as constructed")
      (reduce (fn [inf [stage hierarchy]]
                (let [inf (walk inf hierarchy)
                      {:keys [sizes coupling-counts]} (get-in inf [:learner :model])
                      rows (for [counts coupling-counts
                                 row (vals (group-by ffirst counts))]
                             (reduce + (map val row)))
                      visits (map :n (vals (get-in inf [:emission :states])))]
                  (testing (str stage " " sizes ", at most " max-entries " entries")
                    (is (= [3.0 4.0] (caps inf)))
                    (is (every? #(<= (double %) 3.000001) rows) (pr-str rows))
                    (is (every? #(<= (double %) 4.000001) visits) (pr-str visits))
                    (is (< 2.9 (apply max rows))
                        "enough was seen to fill a row, but for entries dropped after")
                    (is (approx? 4.0 (apply max visits) 1e-6) "and to fill a state"))
                  inf))
              made [["one basin" one-basin] ["split" two-basins]
                    ["one again" one-basin]]))))

(deftest region-channels-use-current-tick-regions
  (let [bnode {:channel-id :seen :type :binary :K 2
               :prior {:alpha 1.0 :beta 1.0}
               :support-bins [{:outcome 0} {:outcome 1}]}
        rc (var-get (resolve 'holon.agent.hierarchical-inference-model/region-channels))
        current {:regions {:regions {:r {:channels {:seen bnode}}}}
                 :runtime {:regions {:regions {:r {:channels {}}}}}}
        stale {:regions {:regions {:r {:channels {}}}}
               :runtime {:regions {:regions {:r {:channels {:seen bnode}}}}}}]
    (is (= {:seen bnode} (rc current))
        "current ctx regions provide channel options")
    (is (= {} (rc stale))
        "previous runtime regions are not read as current channels")))

(deftest inference-step-forwards-surprise-control-veto
  (let [ctx0 (two-state-context)
        cfg (hinf/normalize-config {})
        inf0 (hinf/make-state
              {:runtime-config cfg :action-model (:action-model ctx0)
               :width 12 :registry (:registry ctx0)
               :hierarchy (:hierarchy ctx0)})
        base (merge ctx0
                    {:step 0 :config cfg
                     :env-observation {:state-id :s0 :channels {}}
                     :observation {:sensory {:block-order [:a]}}
                     :features [0 1]
                     :beliefs {:action-model (:action-model ctx0)}
                     :drive-features {:needs {} :total-drive 0.0}
                     :runtime {:regions {:regions {:r {:channels {}}}}}})
        pi-at (fn [unc]
                (double (get-in (hinf/step inf0
                                           (assoc base :uncertainty unc))
                                [:metrics :pi-control])))]
    (is (approx? 1.0 (pi-at 0.0) 1e-9))
    (is (approx? (Math/exp -1.0) (pi-at 1.0) 1e-9)
        "uncertainty reaches learner control surprise veto")))

(defn- test-channel-node [outcomes]
  (reduce (fn [n o] (belief/update-node n o))
          (belief/make-channel-node
           {:channel-id :seen :type :binary :K 2
            :prior {:alpha 1.0 :beta 1.0}
            :support-bins [{:outcome 0} {:outcome 1}]})
          outcomes))

(deftest level0-channel-potentials-are-state-dependent
  (let [ctx0 (two-state-context)
        cfg (hinf/normalize-config {})
        inf0 (hinf/make-state
              {:runtime-config cfg :action-model (:action-model ctx0)
               :width 12 :registry (:registry ctx0)
               :hierarchy (:hierarchy ctx0)})
        node-a (test-channel-node [1 1 1 1 1 1 0])
        node-b (test-channel-node [0 0 0 0 0 0 1])
        base (-> (inference-ctx (:action-model ctx0) cfg (:registry ctx0))
                 (assoc-in [:regions :regions]
                           {:s0 {:channels {:seen node-a}}
                            :s1 {:channels {:seen node-b}}})
                 (assoc :hierarchy (:hierarchy ctx0))
                 (assoc-in [:env-observation :channels] {:seen 1}))
        r1 (hinf/step inf0 base)
        q1 (get-in r1 [:decision :state-belief])
        r0 (hinf/step inf0 (assoc-in base [:env-observation :channels]
                                     {:seen 0}))
        q0 (get-in r0 [:decision :state-belief])]
    (is (> (double (nth q1 0)) 0.75)
        "outcome 1 favors state whose region channel predicts it")
    (is (< (double (nth q1 1)) 0.25))
    (is (> (double (nth q0 1)) 0.75)
        "outcome 0 favors the other region's state channel")))

(deftest observe-bits-preserves-high-offset-blocks
  (let [desc (sm/feature-space-descriptor
              [{:id :sensory :width 80 :modality :sensory}
               {:id :drive :width 4 :modality :drive}])
        bits (vec (concat (range 20) [80 81 82]))
        cfg (hinf/normalize-config
             {:hierarchical-inference {:max-observe-bits 6}})
        inf {:config cfg :width 84 :descriptor desc}
        out (hmodel/observe-bits inf {:features bits})]
    (is (= 6 (count out)))
    (is (some #(>= (long %) 80) out)
        "high-offset drive block survives observation cap")
    (is (some #(< (long %) 80) out))
    (is (= (vec (sort (distinct out))) (vec out)))
    (is (= out (hmodel/observe-bits inf {:features (reverse bits)}))
        "projection is deterministic and order-independent")))

(deftest inference-attention-maps-are-per-block
  (let [desc (sm/feature-space-descriptor
              [{:id :a :width 4 :modality :sensory}
               {:id :b :width 4 :modality :sensory}])
        cfg (hinf/normalize-config {})
        em0 (em/make-model
             {:width 8 :pi-emit 1.0 :kbar 1.0
              :states {0 {:n 20.0 :counts {0 18.0 1 18.0}}}})
        inf {:config cfg :width 8 :descriptor desc :emission em0
             :state-ids [:s] :active-state-indices [0]
             :last-metrics {:pi-control 0.8 :novelty-mass 0.6}}
        ctx {:sensory-observation {:block-order [:a :b]}
             :features [0 1 6 7]
             :inference-decision {:state-belief [1.0]}}
        att (hinf/attention-maps inf ctx)
        pa (get-in att [:precision :a])
        pb (get-in att [:precision :b])
        sa (get-in att [:surprise :a])
        sb (get-in att [:surprise :b])]
    (is (= #{:a :b} (set (keys (:precision att)))))
    (is (= #{:a :b} (set (keys (:surprise att)))))
    (is (not= pa pb) "precision is not a scalar broadcast")
    (is (not= sa sb) "surprise is not a scalar broadcast")
    (is (> (double sb) (double sa))
        "unseen active block has higher surprise")
    (is (every? #(<= 0.0 (double %) 2.0) [pa pb])
        "precision gain remains bounded")
    (is (every? #(<= 0.0 (double %) 1.0) [sa sb]))))

(deftest runtime-default-is-single-inference-path
  (let [opts (hierarchy-opts)
        r0 (rt/make-runtime opts)
        a (rt/advance r0 5)
        b (rt/advance (rt/make-runtime
                       (assoc-in opts [:config :hierarchical-inference] {})) 5)]
    (is (= :hierarchical-inference (get-in r0 [:inference :type])))
    (is (= (get-in r0 [:inference :config])
           (hinf/normalize-config {})))
    (is (contains? (:telemetry a) :inference))
    (is (= (runtime-key a) (runtime-key b)))
    (is (= :log-linear (get-in a [:decision :selection :combination-mode])))
    (is (number? (get-in a [:telemetry :policy-complexity])))))

(deftest runtime-hierarchical-mode-wiring-snapshots-and-telemetry
  (let [opts (assoc-in (hierarchical-opts) [:config :validate?] true)
        r0 (rt/make-runtime opts)
        r6 (rt/advance r0 6)
        inf (:inference r6)
        sel (get-in r6 [:decision :selection])
        tel (:telemetry r6)
        restored (rt/restore (rt/snapshot r6))
        reset (rt/reset r6)
        edn-inf (edn/read-string (pr-str inf))]
    (is (= :hierarchical-inference (:type inf)))
    (is (= 1 (:schema-version inf)))
    (is (= [4 2] (get-in inf [:learner :model :sizes]))
        "hierarchy level-1 partition syncs the two-level inference chain")
    (is (= 2 (count (:levels (:hierarchy r6)))))
    (is (pos? (long (get-in inf [:emission :observations] 0))))
    (is (seq (first (get-in inf [:learner :model :coupling-counts]))))
    (is (= (inf/coupling-log-G (get-in inf [:learner :model])
                               (get-in inf [:learner :model :coupling-counts])
                               1.0)
           (get-in inf [:learner :model :log-G]))
        "empirical G_l resynchronizes from sparse coupling counts")
    (is (= :log-linear (:combination-mode sel)))
    (is (= :precision-weighted (:planning-mode sel)))
    (is (number? (:policy-complexity sel)))
    (is (approx? (double (:policy-complexity sel))
                 (double (get-in tel [:inference :policy-complexity])) 1e-12))
    (testing "derive-telemetry exposes inference and policy complexity"
      (let [d (rt/derive-telemetry r6)
            it (:inference d)]
        (is (map? it))
        (is (number? (:free-energy it)))
        (is (number? (:tree-free-energy it)))
        (is (vector? (:precisions it)))
        (is (= (count (get-in inf [:learner :model :precisions]))
               (count (:per-level-precision it))))
        (is (<= 0.0 (double (:novelty-mass it)) 1.0))
        (is (integer? (:outer-sweeps it)))
        (is (boolean? (:converged? it)))
        (is (approx? (double (:policy-complexity sel))
                     (double (:policy-complexity d)) 1e-12))
        (is (approx? (double (:free-energy it))
                     (double (or (get-in inf [:last-metrics :tree-free-energy])
                                 0.0)) 1e-12))))
    (testing "soft inference belief and control channel drive the decision"
      (is (= (get-in inf [:last-decision :state-belief])
             (vec (get-in r6 [:decision :efe :state-belief]))))
      (is (= 4 (count (get-in r6 [:decision :efe :state-belief]))))
      (let [cands (vals (get-in r6 [:decision :efe :candidate-scores]))]
        (is (some #(contains? (:terms %) :top-down) cands))
        (is (some #(> (double (get-in % [:terms :state-prior-scalar] 0.0))
                      0.0) cands))))
    (testing "validate-state, snapshot/restore/reset and EDN"
      (is (sm/validate-state (state-only r6)))
      (is (= inf edn-inf))
      (is (= (runtime-key r6) (runtime-key restored)))
      (is (= (:inference r6) (:inference restored)))
      (is (= (:telemetry r6) (:telemetry restored)))
      (is (= (:inference r0) (:inference reset)))
      (is (= (:inference r0) (:inference (rt/make-runtime opts))))
      (is (thrown? Exception
                   (sm/validate-state
                    (assoc-in (state-only r6) [:inference :emission :width] -1))))
      (is (thrown? Exception
                   (sm/validate-state
                    (assoc-in (state-only r6) [:inference :type] :bad)))))))

(deftest runtime-sparse-caps-latency-and-ablation
  (let [opts (hierarchical-opts
              {:emission {:max-bits-per-state 3}
               :max-observe-bits 4
               :max-coupling-entries 3
               :learner {:precision-sweeps 1 :max-sweeps 1}})
        t0 (System/nanoTime)
        r (rt/advance (rt/make-runtime opts) 30)
        ms (/ (double (- (System/nanoTime) t0)) 1.0e6)
        inf (:inference r)
        it (:inference (:telemetry r))]
    (is (every? #(<= (count (:counts %)) 3)
                (vals (get-in inf [:emission :states] {}))))
    (is (<= (reduce + 0 (map count (get-in inf [:learner :model :coupling-counts]))) 3))
    (is (<= (long (:outer-sweeps it)) 1))
    (is (< ms 10000.0)
        (str "30 capped hierarchical steps bounded: " ms " ms"))
    (is (= 30 (long (:step r))))
    (is (sm/validate-state (state-only r)))
    (testing "nested ablation configs are real (no coupling/emission/control)"
      (doseq [[abl key] [[{:coupling? false} :coupling?]
                         [{:emission? false} :emission?]
                         [{:control? false} :control?]
                         [{:goal? false} :goal?]]]
        (let [ropt (hierarchical-opts
                    {:ablate (merge (get-in hinf/defaults [:ablate]) abl)})
              rr (rt/advance (rt/make-runtime ropt) 6)
              dec (get-in rr [:inference :last-decision])]
          (is (map? dec) (str key))
          (when (= key :control?)
            (is (zero? (double (:pi-control dec)))))
          (when (= key :goal?)
            (is (empty? (:state-prior dec))))
          (is (sm/validate-state (state-only rr))))))))

(deftest runtime-control-precision-attenuates-under-threat-and-policy-complexity
  (let [health (atom 1.0)
        base (hierarchy-opts)
        obs0 (:observe (:env base))
        opts (-> (-> (hierarchical-opts
                      {:combine {:log-habitual-weight 2.0
                                 :log-efe-precision 1.0
                                 :log-skill-weight 0.5}})
                     (assoc-in [:config :needs]
                               [{:id :health :setpoint 1.0 :range [0.5 1.0]
                                 :weight 1.0 :exponent 1.0 :floor 0.1}]))
                 (update :env
                         (fn [env]
                           (assoc env
                                  :observe
                                  (fn [e]
                                    (assoc (obs0 e)
                                           :need-values {:health (double @health)}
                                           :needs {:health (double @health)}))))))
        r4 (rt/advance (rt/make-runtime opts) 6)
        pi-good (double (get-in r4 [:inference :last-metrics :pi-control]))
        prec-good (double (get-in r4 [:inference :last-decision :state-prior-precision]))
        pc (double (get-in r4 [:decision :selection :policy-complexity]))]
    (is (pos? pi-good))
    (is (pos? prec-good))
    (is (number? pc))
    (reset! health 0.0)
    (let [r5 (rt/step r4)
          pi-threat (double (get-in r5 [:inference :last-metrics :pi-control]))
          prec-threat (double (get-in r5 [:inference :last-decision :state-prior-precision]))]
      (is (< pi-threat (* 0.2 pi-good))
          "floor/drive threat attenuates control precision")
      (is (< prec-threat (* 0.2 prec-good))
          "control channel state-prior precision follows Pi_ctrl")
      (is (sm/validate-state (state-only r5))))))

(deftest runtime-inference-attention-and-learning-gain-replace-scalar-seams
  (let [base (-> (hierarchical-opts)
                 (assoc-in [:config :inference-gain?] true))
        orig requiring-resolve
        called (atom [])]
    (with-redefs [requiring-resolve
                  (fn [sym]
                    (when (str/includes? (str sym) "precision-attention")
                      (swap! called conj sym)
                      (throw (ex-info "precision-attention used" {:sym sym})))
                    (orig sym))]
      (let [r (rt/advance (rt/make-runtime base) 6)
            belief (get-in r [:inference :last-decision :state-belief])]
        (is (empty? @called))
        (is (vector? belief))
        (is (= 4 (count belief)))
        (is (= belief (vec (get-in r [:decision :efe :state-belief]))))
        (is (approx? 1.0 (reduce + 0.0 belief) 1e-9))
        (is (number? (get-in r [:telemetry :inference :free-energy])))
        (is (sm/validate-state (state-only r)))))))

(deftest runtime-hierarchical-shock-and-damage-attenuate-control
  (let [shock (atom false)
        base (hierarchy-opts)
        step0 (:step (:env base))
        opts (-> (hierarchical-opts)
                 (update :env
                         (fn [env]
                           (assoc env :step
                                  (fn [e action-ctx]
                                    (cond-> (step0 e action-ctx)
                                      @shock (assoc :damage 1.0
                                                    :shock? true)))))))
        r6 (rt/advance (rt/make-runtime opts) 6)
        base-pi (double (get-in r6 [:inference :last-metrics :pi-control]))]
    (is (pos? base-pi))
    (reset! shock true)
    (let [r7 (rt/step r6)
          r8 (rt/step r7)
          m8 (get-in r8 [:inference :last-metrics])]
      (is (true? (:shock? m8)))
      (is (some #{:damage} (:shock-sources m8)))
      (is (< (double (:pi-control m8)) (* 0.2 base-pi)))
      (is (= (boolean (:shock? (:inference (:telemetry r8)))) true))
      (is (sm/validate-state (state-only r8))))))

(deftest hierarchical-inference-ablation-matrix-options
  (testing "new ablation config keys validate and normalize"
    (let [cfg (hinf/normalize-config
               {:hierarchical-inference
                {:ablate {:learn-coupling? false :tree-bp? false
                          :shuffle-coupling? true
                          :free-energy-growth? false}}})]
      (is (false? (get-in cfg [:ablate :learn-coupling?])))
      (is (false? (get-in cfg [:ablate :tree-bp?])))
      (is (true? (get-in cfg [:ablate :shuffle-coupling?])))
      (is (false? (get-in cfg [:ablate :free-energy-growth?])))
      (is (false? (get-in cfg [:learner :update-coupling?])))
      (is (true? (get-in cfg [:learner :update-precisions?]))))
    (is (thrown? Exception
                 (hinf/normalize-config
                  {:hierarchical-inference {:ablate {:tree-bp? :no}}}))))
  (testing "top-down-only marginals differ from exact tree BP"
    (let [m (inf/make-model
             {:sizes [2 2] :G [[[0.8 0.2] [0.2 0.8]]] :precisions [1.0]})
          psi [[0.9 -0.9] [-0.2 0.2]]
          exact (inf/tree-bp m psi)
          td (hmodel/top-down-marginals m psi)]
      (is (= 2 (count td)))
      (is (approx? 1.0 (reduce + 0.0 (first td)) 1e-9))
      (is (approx? 1.0 (reduce + 0.0 (second td)) 1e-9))
      (is (not= (first (:marginals exact)) (first td))))))

(deftest fixed-g-shuffled-coupling-and-topdown-runtime-ablation
  (testing "fixed G_l keeps seeded coupling counts frozen while learning emission"
    (let [opts (hierarchical-opts {:ablate {:learn-coupling? false}})
          r6 (rt/advance (rt/make-runtime opts) 6)
          c6 (get-in r6 [:inference :learner :model :coupling-counts])
          r9 (rt/advance r6 3)
          c9 (get-in r9 [:inference :learner :model :coupling-counts])]
      (is (= c6 c9))
      (is (= (inf/coupling-log-G (get-in r9 [:inference :learner :model]) c9 1.0)
             (get-in r9 [:inference :learner :model :log-G])))
      (is (pos? (long (get-in r9 [:inference :emission :observations] 0))))))
  (testing "shuffled coupling rotates log-G rows and freezes count sync"
    (let [opts (hierarchical-opts {:ablate {:shuffle-coupling? true}})
          r6 (rt/advance (rt/make-runtime opts) 6)
          model (get-in r6 [:inference :learner :model])
          counts (get model :coupling-counts)
          expected (inf/coupling-log-G model counts 1.0)]
      (is (= [4 2] (:sizes model)))
      (is (not= expected (:log-G model)))
      (is (false? (get-in r6 [:inference :config :learner :update-coupling?])))
      (is (sm/validate-state (state-only r6)))))
  (testing "tree-bp? false uses top-down-only state belief"
    (let [exact (rt/advance (rt/make-runtime (hierarchical-opts)) 6)
          td (rt/advance (rt/make-runtime
                          (hierarchical-opts {:ablate {:tree-bp? false}})) 6)
          b-ex (get-in exact [:inference :last-decision :state-belief])
          b-td (get-in td [:inference :last-decision :state-belief])]
      (is (approx? 1.0 (reduce + 0.0 b-td) 1e-9))
      (is (not= b-ex b-td))
      (is (= b-td (vec (get-in td [:decision :efe :state-belief])))))))

(defn- no-spawn-opts [hinf-cfg]
  (-> (hierarchical-opts hinf-cfg)
      (update-in [:config :hierarchy] merge
                 {:consolidation-interval 100
                  :min-evidence-observations 100})))

(deftest configured-coupling-prior-holds-when-a-full-registry-merges-states
  (let [opts (hierarchical-opts {:learner {:coupling-prior 3.0}})
        env-step (get-in opts [:env :step])
        ;; four slots, four states, and a fifth at tick 9
        opts (assoc-in opts [:env :step]
                       (fn [env action]
                         (cond-> (env-step env action)
                           (= 8 (:tick env)) (-> (assoc-in [:env :micro] 4)
                                                 (assoc-in [:transition :next-state-id] 4)))))
        seen (mapv (fn [r] {:model (get-in r [:inference :learner :model])
                            :states (get-in r [:grounding :registry :active])})
                   (take 12 (rest (iterate rt/step (rt/make-runtime opts)))))]
    (is (= [[4 2] [0 1 2 3]] ((juxt (comp :sizes :model) :states) (nth seen 7))))
    (is (= [[4 2] [0 1 3 4]] ((juxt (comp :sizes :model) :states) (nth seen 8)))
        "merged below a basin level that is there")
    (doseq [[tick {:keys [model]}] (map-indexed vector seen)]
      (is (= (inf/coupling-log-G model (:coupling-counts model) 3.0)
             (:log-G model))
          (str "tick " (inc tick))))))

(deftest a-level-that-is-new-to-the-inference-has-no-belief-yet
  ;; Nobody says where a step led, so when an episode ends the hierarchy takes in
  ;; two steps at once, and after the first it may have a level more.
  (doseq [end [:terminal? :truncated?]]
    (let [opts (-> (hierarchical-opts)
                   ;; one slot is for the end
                   (assoc-in [:config :grounding :max-active] 5)
                   (assoc-in [:initial :regions :action-model]
                             (belief/make-action-model
                              {:actions 2 :states 5 :outcomes 2 :prior 1.0 :forget 0.99}))
                   (update-in [:env :step]
                              (fn [act]
                                (fn [env action]
                                  (let [result (act env action)]
                                    (cond-> (update result :transition dissoc :next-state :next-state-id)
                                      (zero? (mod (:tick (:env result)) 5)) (assoc end true)))))))
          step hr/step-coordinator
          levels (atom #{})]
      (with-redefs [hr/step-coordinator
                    (fn [state ctx]
                      (swap! levels conj
                             [(count (:levels state))
                              (count (get-in ctx [:inference :level-ids]))])
                      (step state ctx))]
        (is (= 12 (try (:step (rt/advance (rt/make-runtime opts) 12))
                       (catch Exception e (class e))))
            (str end)))
      (is (contains? @levels [2 1]) "a level was found in between"))))

(deftest free-energy-growth-routing-ablation
  (let [on (rt/advance (rt/make-runtime (no-spawn-opts {})) 5)
        off (rt/advance (rt/make-runtime
                         (no-spawn-opts
                          {:ablate {:free-energy-growth? false}})) 5)]
    (is (pos? (double (get-in on [:inference :last-metrics :tree-free-energy]))))
    (is (some? (get-in on [:hierarchy :spawn :fe-baseline]))
        "healthy free energy is routed as a running baseline")
    (let [residuals (map double (get-in on [:hierarchy :spawn :evidence-window]))]
      ;; meeting a new state may surprise a little, once
      (is (>= 1 (count (remove zero? residuals))))
      (is (every? #(< % 0.1) residuals)
          "healthy free energy baseline does not create sustained residual"))
    (is (every? #(zero? (double %))
                (get-in off [:hierarchy :spawn :evidence-window])))
    (is (nil? (get-in off [:hierarchy :spawn :fe-baseline]))
        "free-energy growth ablation omits the baseline route")))


(deftest observation-packet-separates-raw-evidence-from-tm-context
  (let [inf {:width 16 :config {:max-observe-bits 64}}
        ctx {:features [0 1]
             :spatial-columns [4 5]
             :htm {:params {:cells-per-column 2}
                   :active-cells [0 1]
                   :prev-predicted-cells [2 3]
                   :predicted-cells [2 3]
                   :winner-cells [4 5]}}
        packet (hobs/observation-packet inf ctx)
        measured (hobs/observation-packet inf (assoc ctx :activation-burst 0.25))]
    (is (= [0 1] (:emission-bits packet))
        "raw feature coordinates match the emission width and block offsets")
    (is (= [4 5] (:context-bits packet))
        "winner-cell trajectory context is not observation evidence")
    (is (= 1.0 (double (:burst-rate packet))))
    (is (= 0.25 (double (:burst-rate measured)))
        "runtime's measured activation burst reaches the observation packet")
    (is (= 1.0 (double (:prediction-error packet))))
    (is (not-any? #{0 1} (:context-bits packet)))
    (is (every? #{0 1} (:emission-bits packet)))))


(defn- expected-bit-model []
  (em/make-model
   {:width 8 :alpha0 1.0 :beta0 1.0
    :states {:expected {:n 20.0 :counts {1 19.0}}
             :other {:n 20.0 :counts {2 19.0}}
             :neutral {:n 20.0 :counts {3 19.0}}}}))

(deftest expected-absence-and-false-activation-change-level0-posterior
  (let [model (expected-bit-model)
        blocks [{:id :a :offset 0 :width 8}]
        base {:emission model :states [:expected :other :neutral]
              :blocks blocks :floor 1.0e-12}
        missing-psi (ip/level0-log-psi
                     (assoc base :states [:expected :other :neutral] :bits [3]))
        present-psi (ip/level0-log-psi
                     (assoc base :states [:expected :other :neutral] :bits [1 3]))
        false-psi (ip/level0-log-psi
                   (assoc base :states [:other :neutral] :bits [2 3]))]
    (is (> (nth missing-psi 2) (first missing-psi))
        "removing an expected bit suppresses its latent state")
    (is (> (first present-psi) (first missing-psi))
        "the realized expected bit raises the state's potential")
    (is (> (second false-psi) (first missing-psi))
        "a false activation favors the state that predicts it")
    (is (not= (first missing-psi) (first present-psi))
        "missing and realized observations produce different potentials")))

(deftest context-never-updates-emission-counts
  (let [am (belief/make-action-model
            {:actions 2 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
        cfg (hinf/normalize-config {})
        inf0 (hinf/make-state {:runtime-config cfg :action-model am :width 8})
        ctx (-> (inference-ctx am cfg)
                (assoc :observation-packet
                       {:emission-bits [1]
                        :context-bits [4 5]
                        :burst-rate 1.0}))
        st (:state (hinf/step inf0 ctx))]
    (is (= #{1} (set (keys (get-in st [:emission :states 0 :counts]))))
        "only realized observation bits update emission evidence")
    (is (not-any? #{4 5} (keys (get-in st [:emission :states 0 :counts])))
        "context cells stay out of the learned emission model")))


(deftest observation-packet-drives-bounded-alias-proposal
  (let [am (belief/make-action-model
            {:actions 2 :states 3 :outcomes 2 :prior 1.0 :forget 1.0})
        cfg (hinf/normalize-config {})
        inf0 (hinf/make-state {:runtime-config cfg :action-model am :width 8
                               :registry (:registry (inference-ctx am cfg))})
        base (-> (inference-ctx am cfg)
                 (assoc :observation-packet
                        {:emission-bits [1]
                         :context-bits [4 5] :burst-rate 1.0}))
        results (vec (reductions
                      (fn [inf i]
                        (let [burst (if (< i 4) 1.0 0.0)]
                          (:state (hinf/step
                                   inf (assoc-in base [:observation-packet :burst-rate]
                                                 burst)))))
                      inf0 (range 9)))
        result (nth results 8)
        proposal (:alias-proposal result)
        ids ((var-get #'holon.sensorimotor.runtime/grounding-state-ids)
             {:env-result {} :grounding {:registry (assoc (:registry base) :max-active 3)}
              :ctx {:alias-proposal proposal
                    :grounding {:registry (assoc (:registry base) :max-active 3)}
                    :beliefs {:action-model am}}})]
    (is (= :context-alias (:kind proposal)))
    (is (= [4 5] (:context-bits proposal)))
    (is (= [[:context-alias :a [4 5]] [:context-alias :a [4 5]]] ids))
    (is (nil? (:alias-proposal (peek results)))
        "a proposal does not outlive the observation that raised it")))

(deftest context-likelihood-hydrates-cold-rows-without-changing-hot-counts
  (let [ctx0 (two-state-context)
        cfg (hinf/normalize-config {})
        em0 (em/make-model
             {:width 12 :states {0 {:n 100.0 :counts {0 100.0}}}})
        inf (assoc (hinf/make-state
                    {:runtime-config cfg :action-model (:action-model ctx0)
                     :width 12 :registry (:registry ctx0)
                     :hierarchy (:hierarchy ctx0)})
                   :emission em0)
        context {:overlays
                 {:emissions {:s0 {:cue-counts {0 100.0} :observations 100.0}
                              :s1 {:cue-counts {0 100.0}}}
                  :transitions {[:s0 1] {:s1 100.0}
                                [:s1 1] {:s0 100.0}}
                  :durations {[:s0 0] {:mean 4.0}}
                  :risks {[:s0 0] {:observations 2.0 :failures 1.0 :damage 1.0}}}}
        ctx (assoc ctx0 :working-context context)
        base (hmodel/build-log-psi inf cfg ctx0 [0])
        contextual (hmodel/build-log-psi inf cfg ctx [0])]
    (is (= (first (nth base 0)) (first (nth contextual 0)))
        "matching hot emission evidence adds no extra likelihood")
    (is (> (second (nth contextual 0)) (second (nth base 0)))
        "a cold row hydrates from recalled normalized evidence")
    (is (= em0 (:emission inf)))
    (let [am (update (:action-model ctx0) :transition-counts
                     #(assoc % 0 0.0 1 0.0 2 0.0 3 0.0 4 0.0 6 0.0 7 0.0))
          rows (hcontrol/transition-rows-with-context am [:s0 :s1] ctx)]
      (is (= {1 1.0} (get-in rows [0 1]))
          "matching hot transitions remain unchanged")
      (is (= {0 1.0} (get-in rows [1 1]))
          "cold transition rows hydrate from context")
      (is (= [{0 1.0} {1 1.0}] [(get-in rows [0 0]) (get-in rows [1 0])])
          "nothing was seen or recalled of the other action"))
    (let [opts (hcontrol/context-efe-options ctx :s0 0)
          forwarded (hr/decision-efe-opts
                     {} {:inference-decision opts} {:costs [0.25 0.5]})]
      (is (= 4.0 (get-in opts [:action-durations 0 :mean])))
      (is (= 1.0 (get-in opts [:costs 0])))
      (is (not (contains? opts :intrinsic-bonus)))
      (is (= [0.25 0.5] (:costs forwarded))
          "what was remembered of one state is no cost of the action elsewhere")
      (is (= {0 1.0} (:root-costs forwarded)))
      (is (= (:action-durations opts) (:root-action-durations forwarded)))
      (is (not (contains? forwarded :action-durations))))))

(deftest what-is-recalled-of-a-place-without-a-state-is-no-way-to-the-goal
  (doseq [[domain [here there lost gone]] {"rooms" [:kitchen :pantry :cellar :attic] "algebra" [6 3 12 24]}]
    (testing domain
      (let [nothing-known (belief/make-action-model {:actions 2 :states 2 :outcomes 2 :prior 0.5 :forget 1.0})
            rows #(hcontrol/transition-rows-with-context
                   nothing-known [here there] {:working-context {:overlays {:transitions {[here 1] %}}}})
            some-of-it (rows {lost 2.0 gone 1.0 there 1.0})]
        (is (= {0 [{0 1.0} {1 0.25 :unmapped 0.75}] 1 [{1 1.0} {1 1.0}]} some-of-it))
        (is (= {0 [{0 1.0} {:unmapped 1.0}] 1 [{1 1.0} {1 1.0}]} (rows {lost 4.0}))
            "it was not recalled that it stays")
        (is (= {0 0.125 1 1.0} (ctrl/diffuse-subgoal {1 1.0} some-of-it {:steps 3 :decay 0.5})))))))

(defn- on-the-way-out
  "What is inferred in :d after :c with this working context. The agent is in
  the basin :far, of :c and :d, and wants to get to :near, of :a and :b. It has
  seen itself that :c leads to :d, three times. It may also have made other
  `steps`, how often by action and from where to where, and have gone out to
  :near itself, how often by the state that it left in `exits`. Tells what it
  has `:learned` to infer and what it believes as well."
  [context & {:keys [steps exits]}]
  (let [ids [:a :b :c :d]
        index (zipmap ids (range))
        registry (reduce #(first (grounding/ensure-state %1 %2))
                         (grounding/make-state-registry {:max-active 4}) ids)
        hierarchy {:levels [{} {:basin-map {:micro->basin {:a :near :b :near :c :far :d :far}
                                            :basin->micros {:near [:a :b] :far [:c :d]}}
                                :semimarkov (cond-> (-> (semimarkov/make-model {:outcomes 2 :states [:near :far]})
                                                        (semimarkov/set-local-options :near [:far])
                                                        (semimarkov/set-local-options :far [:near]))
                                              exits (assoc-in [:portals [:far :near]] exits))
                                :current {:basin :far :option (semimarkov/reach-option-id :far :near)}
                                :confidence {:alternatives 1 :planning-uncertainty 0.0}}]
                   :active {:top-level 1}}
        known (assoc (belief/make-action-model {:actions 2 :states 4 :outcomes 2})
                     :transition-counts
                     (into {} (for [[[action from to] times] (assoc steps [0 :c :d] 3.0)]
                                [(+ (* 4 (+ (* 4 action) (index from))) (index to)) times])))
        infer (fn [inf id context]
                (let [model (wc/contextual-action-model known ids context)]
                  (hinf/step inf (-> (inference-ctx model {} registry)
                                     (assoc :hierarchy hierarchy :working-context context
                                            :last-transition {:action 0})
                                     (assoc-in [:env-observation :state-id] id)))))
        before (infer (hinf/make-state {:runtime-config {} :action-model known :width 8
                                        :registry registry :hierarchy hierarchy})
                      :c nil)
        {:keys [state] :as out} (infer (:state before) :d context)]
    (assoc (dissoc out :state) :beliefs (hmodel/beliefs state)
           :learned {:model (get-in state [:learner :model]) :emission (:emission state)})))

(def ^:private recalled
  "Something of each kind that can be recalled in the agent of `on-the-way-out`."
  {:emissions {:d {:cue-counts {0 4.0 1 4.0} :observations 4.0}}
   :transitions {[:c 0] {:a 1.0} [:d 0] {:b 1.0}}
   :portals {[:far :near] {:c 2.0}}
   :durations {[:d 0] {:mean 4.0}}
   :risks {[:d 1] {:observations 2.0 :failures 1.0 :damage 1.0}}})

(deftest what-was-recalled-counts-as-far-as-it-is-trusted
  (let [nothing (on-the-way-out nil)
        numbers (fn [{{:keys [state-belief goal-potential action-durations costs]} :decision}]
                  (mapv #(/ (Math/round (* 1.0e9 (double %))) 1.0e9)
                        (concat state-belief
                                (for [i (range 4)] (get goal-potential i 0.0))
                                (for [a [0 1]] (get-in action-durations [a :mean] 1.0))
                                (for [a [0 1]] (get costs a 0.0)))))]
    (doseq [[table rows] recalled
            :let [trusted (fn [trust] (on-the-way-out {:overlays {table rows}
                                                       :weight-scale trust}))
                  [none hardly :as steps] (mapv (comp numbers trusted)
                                                [0.0 1.0e-7 0.25 0.5 0.75 1.0])]]
      (testing (name table)
        (is (= nothing (trusted 0.0)) "without trust nothing was recalled")
        (is (every? #(< (Math/abs (double %)) 1.0e-6) (map - none hardly))
            "with hardly any it is nearly that")
        (is (every? #(or (apply <= %) (apply >= %)) (apply map vector steps)))
        (is (some #(or (apply < %) (apply > %)) (apply map vector (rest steps)))
            "the more trust, the more it counts")))
    (testing "with full trust"
      (let [{{:keys [goal-potential action-durations costs]} :decision}
            (on-the-way-out {:overlays recalled :weight-scale 1.0})]
        (is (= [0.5 0.5 0.5 0.425] (mapv goal-potential (range 4)))
            "each of :a and :b is half of :near, the way out counts half, and :d leads to :b")
        (is (= {0 {:mean 4.0}} action-durations))
        (is (= {1 1.0} costs))))))

(deftest what-was-recalled-is-not-learned
  (let [nothing (on-the-way-out nil)]
    (doseq [[table rows] recalled
            :let [with-it (on-the-way-out {:overlays {table rows}})]]
      (testing (name table)
        (is (not= (:decision nothing) (:decision with-it)) "it counts for what to do")
        (is (= (:learned nothing) (:learned with-it)))
        (is (= (:beliefs nothing) (:beliefs with-it)) "what comes next follows upon what was sensed")))))

(deftest what-was-recalled-gives-way-to-what-was-seen-of-the-same
  (let [decision (fn [& seen]
                   (:decision (apply on-the-way-out
                                     {:overlays {:portals {[:far :near] {:d 1.0}}
                                                 :durations {[:d 1] {:mean 5.0}}
                                                 :risks {[:d 1] {:observations 1.0 :failures 1.0}}}}
                                     seen)))
        of-the-action (juxt #(get-in % [:action-durations 1 :mean]) #(get-in % [:costs 1]))]
    (is (= [[0.25 0.25] [0.375 0.125] [0.45 0.05]]
           (for [times [1.0 3.0 9.0]]
             (mapv (:goal-potential (decision :exits {:c times})) [2 3])))
        "the more often it went out at :c, the less it looks for a way out at :d")
    (is (= [[5.0 1.0] [3.0 0.5] [2.0 0.25]]
           (for [times [0.0 1.0 3.0]]
             (of-the-action (decision :steps {[1 :d :d] times}))))
        "the more often it tried the action here, the less it goes by what it recalls")
    (is (= [5.0 1.0] (of-the-action (decision :steps {[0 :d :d] 9.0})))
        "what came of another action says nothing of this one")))

(defn- worth
  "What each number below `n` is worth, to eight digits, to an agent that wants to get
  to 0. `tried` is how often it has seen what an action does, as {[action from to]
  times}, and `recalled` what it recalls of that, as {[from action] {to times}}."
  [n actions tried recalled]
  (let [others (vec (range 1 n))
        registry (reduce #(first (grounding/ensure-state %1 %2))
                         (grounding/make-state-registry {:max-active n}) (range n))
        known (assoc (belief/make-action-model {:actions actions :states n :outcomes 2})
                     :transition-counts
                     (into {} (for [[[action from to] times] tried]
                                [(+ (* n (+ (* n action) from)) to) times])))
        hierarchy {:levels [{} {:basin-map {:micro->basin (into {0 :there} (map #(vector % :here)) others)
                                            :basin->micros {:there [0] :here others}}
                                :semimarkov (-> (semimarkov/make-model {:outcomes 2 :states [:here :there]})
                                                (semimarkov/set-local-options :here [:there]))
                                :current {:basin :here :option (semimarkov/reach-option-id :here :there)}
                                :confidence {:alternatives 1 :planning-uncertainty 0.0}}]
                   :active {:top-level 1}}
        {{:keys [goal-potential]} :decision}
        (hinf/step (hinf/make-state {:runtime-config {} :action-model known :width 8
                                     :registry registry :hierarchy hierarchy})
                   (-> (inference-ctx known {} registry)
                       (assoc :hierarchy hierarchy :working-context {:overlays {:transitions recalled}})
                       (assoc-in [:env-observation :state-id] (peek others))))]
    (mapv #(/ (Math/round (* 1.0e8 (double (get goal-potential % 0.0)))) 1.0e8) (range n))))

;; Each step to the goal takes .15 of the worth, and it is the shortest way that counts:
;; .85, .7225, .614125, .52200625 and .4437053125.
(deftest a-goal-is-as-near-as-the-best-way-to-it
  (doseq [[where acts right [near by]]
          [["six rooms in a row: west, east, and two walls"
            [#(max 0 (dec %)) #(min 5 (inc %)) identity identity]
            [1.0 0.85 0.7225 0.614125 0.52200625 0.44370531] [1 0]]
           ["numbers below eight, where eight is nothing again: one more, twice as many, as it is"
            [#(mod (inc %) 8) #(mod (* 2 %) 8) identity]
            ;; 4 x 2 and 7 + 1 are there, 1 goes by 2 and 4
            [1.0 0.614125 0.7225 0.7225 0.85 0.614125 0.7225 0.85] [4 1]]]
          :let [n (count right)
                each (for [[a act] (map-indexed vector acts) s (range n)] [a s (act s)])
                worth (partial worth n (count acts))
                still (dec (count acts))]]
    (testing where
      (is (= right (worth (zipmap each (repeat 1.0)) {})))
      (is (= right (worth (into {} (for [[_ from to :as step] each] [step (if (= from to) 9.0 1.0)])) {}))
          "however often it tried what gets it nowhere")
      (is (= 0.85 (nth (worth {[still near near] 9.0} {[near by] {0 1.0}}) near))
          "nor does that take anything from what it recalls of another action")
      (is (= [0.0 0.0] (map #(nth (worth {[still near near] 9.0} %) near) [{} {[near still] {near 1.0}}]))
          "if it knows no way there it is worth nothing"))))

;; One action gets there three times in four, else it stays. Another one gets there every
;; second time, else it is lost for good. One step before the goal the first is worth
;; .85 * .75 = .6375, two steps before .85 * (.75 + .25 * .6375) = .77296875 and so on up
;; to .6375 / (1 - .2125) = .8095238095.
(deftest a-way-counts-by-how-likely-it-gets-there
  (doseq [[where [near lost] [slips risky]] [["ice in front of the door, and a ledge" [1 2] [0 1]]
                                             ["two taken from two, one forgets it and one halves instead" [2 1] [1 0]]]
          :let [seen {[slips near 0] 3.0 [slips near near] 1.0
                      [risky near 0] 5.0 [risky near lost] 5.0
                      [slips lost lost] 1.0 [risky lost lost] 1.0}
                of (worth 3 2 seen {})]]
    (is (< 0.80952 (nth of near) 0.80953) where)
    (is (= 0.425 (nth (worth 3 2 (dissoc seen [slips near 0] [slips near near]) {}) near)) where)
    (is (= 0.0 (nth of lost)) where)))

(deftest attach-inference-does-not-rerun-identical-context
  (let [ctx0 (two-state-context)
        cfg {:hierarchical-inference {:learner {:precision-sweeps 0 :max-sweeps 1}}}
        inf (hinf/make-state {:runtime-config cfg :action-model (:action-model ctx0)
                              :width 12 :registry (:registry ctx0)
                              :hierarchy (:hierarchy ctx0)})
        runtime (assoc (:runtime ctx0) :inference inf)
        ctx (merge ctx0
                   {:step 0 :config cfg :env-observation {:state-id :s0 :channels {}}
                    :observation {:sensory {:block-order [:a]}} :features [0 1]
                    :beliefs {:action-model (:action-model ctx0)}
                    :drive-features {:needs {} :total-drive 0.0}
                    :working-context {:rerun? true :overlays {}}})
        calls (atom 0)
        original inf/tree-bp]
    (with-redefs [inf/tree-bp (fn [model psi]
                                (swap! calls inc)
                                (original model psi))]
      (let [res (hr/attach-inference ctx runtime)]
        (is (= 1 @calls)
            "unchanged context and log-psi are evaluated only once")
        (is (= 1 (get-in res [:working-context :passes])))
        (is (some? (:inference res)))))))


(defn- led-agent
  "An agent that is taken through `episodes`, each of the form [state action
  state action .. state], and does there what it is told. All states look the
  same. An episode ends with `over`."
  [over episodes]
  (let [frame (var-get (resolve 'holon.sensorimotor.runtime-test/slice-frame))]
    (-> (hierarchy-opts)
        (assoc-in [:config :grounding :max-active] 6)
        (assoc-in [:initial :regions :action-model]
                  (belief/make-action-model {:actions 2 :states 6 :outcomes 2}))
        (assoc :collaborators {:decision (fn [{[[_ action]] :env}] {:action action})}
               :env {:initial episodes
                     :observe (fn [[[state]]]
                                {:inputs {:cam (frame :a)} :state-id state})
                     :step (fn [[[from action & [to & more :as ahead]] & later] _]
                             {:env (if more (cons ahead later) later)
                              :reward 0.0 :outcome 0 over (nil? more)
                              :transition {:action action :state-id from
                                           :next-state-id to}})})
        rt/make-runtime)))

(deftest an-episode-begins-as-if-none-came-before
  (doseq [over [:terminal? :truncated?]]
    (testing (name over)
      ;; it is frozen, so that how an episode ends changes nothing it has learned
      (let [agent (-> (led-agent over (repeat 8 [:a 1 :b 1 :a 1 :b 1 :c 1 :d 1 :c 1 :d
                                                 1 :a 0 :b 1 :a 0 :a 1 :b 1 :c 0 :c 1 :d]))
                      (rt/advance (* 8 15))
                      rt/freeze)
            inferred (fn [agent steps & episodes]
                       (let [inf (:inference (rt/advance (assoc agent :env episodes) steps))]
                         {:beliefs (hmodel/beliefs inf) :decision (:last-decision inf)
                          :weight (get-in inf [:last-metrics :innovation])
                          :attention (:last-attention inf)}))]
        (is (= [[:basin :a] [:basin :c]] (get-in agent [:inference :level-ids 1])))
        (doseq [start [:a :never-seen]]
          (is (= 1 (count (set (for [ending [[:a 1 :b 0 :b] [:a 1 :b 1 :c]
                                             [:c 1 :a 0 :a] [:c 1 :d 1 :a]]]
                                 (inferred agent 3 ending [start 0 start 0 start])))))
              (str "put at " start)))
        (is (= 3 (count (set (for [before [[:a 1] [:a 0] [:c 1]]]
                               (inferred agent 2 (into before [:b 0 :b 0 :b]))))))
            "within an episode it counts where the agent was and what it did")
        (is (= (:beliefs (inferred agent 1 [:a 0 :a 0 :a]))
               (:beliefs (inferred (update-in agent [:hierarchy :levels 1 :semimarkov]
                                              assoc :transition-counts {} :durations {})
                                   1 [:a 0 :a 0 :a])))
            "how long it stays in a basin tells nothing of where it was put")))))

(deftest basin-merge-does-not-recycle-level0-evidence
  (let [reg0 (first (grounding/ensure-state
                     (first (grounding/ensure-state
                             (grounding/make-state-registry {:max-active 2}) :s0)) :s1))
        action (assoc (belief/make-action-model
                       {:actions 1 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
                      :transition-counts [1.0 2.0 3.0 4.0]
                      :outcome-counts [1.0 2.0 3.0 4.0])
        emission (em/make-model
                  {:width 4 :states {0 {:n 2.0 :counts {0 1.0}}
                                     1 {:n 3.0 :counts {1 2.0}}}})
        initial (assoc (hmodel/make-state
                        {:runtime-config (hmodel/normalize-config {})
                         :action-model action :width 4 :registry reg0})
                       :emission emission)
        initial (assoc initial :learner
                       (assoc (:learner initial)
                              :model (inf-model/make-model
                                      {:sizes [2 2 2] :G [[[0.5 0.5] [0.5 0.5]]
                                                         [[0.5 0.5] [0.5 0.5]]]
                                       :coupling-counts [{[0 0] 1.0 [1 0] 2.0}
                                                         {[1 1] 4.0}]})))
        hierarchy {:levels [{:level 0}]
                   :consolidation
                   {:partitioner
                    {:registry-before reg0
                     :last-transfer {:kind :merge :survivor-id :s0
                                     :retired-ids [:s1]}}}}
        result (hmodel/sync-state
                initial {:hierarchy hierarchy :grounding {:registry reg0}
                         :regions {:action-model action}})]
    (is (nil? (:action-model result))
        "no corrupted Level-0 action model is attached by a basin transfer")
    (is (= emission (:emission result)))
    (is (= {[0 0] 1.0 [1 0] 2.0}
           (get-in result [:learner :model :coupling-counts 0])))
    (is (= {[1 1] 4.0}
           (get-in result [:learner :model :coupling-counts 1]))))
)