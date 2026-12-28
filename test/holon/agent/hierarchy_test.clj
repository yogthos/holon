(ns holon.agent.hierarchy-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-goals :as hg]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-runtime :as hr]
            [holon.agent.metastable :as m]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1.0e-8))

(defn- outcome-schema []
  (grounding/make-outcome-schema
   [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- group-edges [groups inner self-w weak]
  (let [pairs (fn [xs] (for [a xs b xs] [a b]))
        within (for [g groups [a b] (pairs g)]
                 [a b (if (= a b) self-w inner)])
        between (for [g1 groups g2 groups
                      :when (neg? (compare (pr-str (first g1))
                                           (pr-str (first g2))))
                      a g1 b g2 [from to] [[a b] [b a]]]
                  [from to weak])]
    (vec (concat within between))))

(defn- two-room-evidence []
  {:edges (group-edges [[:a1 :a2] [:b1 :b2]] 20.0 20.0 1.0)})

(defn- room-partition []
  (m/discover-partition
   (two-room-evidence)
   {:min-edge-count 1.0 :min-clusters 2 :max-clusters 4
    :min-basin-size 2 :min-timescale-separation 1.5
    :min-dwell-ratio 0.75 :max-boundary-flux 0.25}))

(defn- registry []
  (reduce (fn [r id] (first (grounding/ensure-state r id)))
          (grounding/make-state-registry {:max-active 8})
          [:a1 :a2 :b1 :b2]))

(defn- coord []
  (h/make-coordinator
   {:config {:max-basins 8 :min-basin-size 2 :min-clusters 2 :max-clusters 4
             :min-timescale-separation 1.5 :min-dwell-ratio 0.75
             :max-boundary-flux 0.25 :min-edge-count 1.0
             :consolidation-interval 100 :min-evidence-observations 100}
    :outcome-schema (outcome-schema)
    :registry (registry)
    :actions 2}))

(defn- zero-df []
  {:needs {} :total-drive 0.0})

(defn- step-data [prev next reward deltas events]
  {:prev-state-id prev :next-state-id next :reward reward
   :need-deltas deltas :events events :action 0
   :drive-features (zero-df) :uncertainty 0.0
   :preferences [0.0 0.0 0.0]})

(defn- attached []
  (let [p (room-partition)
        a-bid (get-in p [:micro->basin :a1])
        b-bid (get-in p [:micro->basin :b1])
        p (assoc-in p [:portals [a-bid b-bid]] {:a1 1.0 :a2 1.0})]
    [(h/attach-partition (coord) p) p a-bid b-bid]))

(deftest hierarchy-level-construction-options-and-topdown
  (let [[c p a-bid b-bid] (attached)
        l0 (get-in c [:levels 0])
        l1 (get-in c [:levels 1])
        model (:semimarkov l1)]
    (is (= 2 (count (:levels c))))
    (is (= :primitive (:kind l0)))
    (is (= 2 (count (:options l0))))
    (is (= :relational (:kind l1)))
    (is (= model (sm/validate-model model)))
    (is (= #{a-bid b-bid} (set (keys (:basin->micros (:basin-map l1))))))
    (is (some #(= :reach (:kind %)) (vals (:options model)))
        "relational level has stay + reach local options")
    (is (= :partition (:status (:basin-map l1))))
    (is (= (edn/read-string (pr-str c)) c) "coordinator state is EDN-safe")
    (let [c1 (h/step c (step-data :a1 :a1 0.0 {} []))
          lvl (get-in c1 [:levels 1])
          opt-id (get-in lvl [:current :option])
          opt (get-in lvl [:semimarkov :options opt-id])
          td (:top-down c1)]
      (is (= a-bid (get-in lvl [:current :basin])))
      (is (= :reach (:kind opt))
          "reach option wins deterministic exploration tie-breaking")
      (is (= b-bid (:target opt)))
      (is (= b-bid (:target-basin td)))
      (is (= 1 (:source-level td)))
      (is (= 0 (:target-level td)))
      (is (> (double (:precision-raw td)) 0.0))
      (is (approx= (:precision-raw td) (:precision-effective td)))
      (is (approx= 1.0 (get-in td [:V :b1])))
      (is (approx= 1.0 (get-in td [:V :b2])))
      (is (approx= 0.25 (get-in td [:V :a1]))
          "portal exits add portal-weight * portal probability")
      (is (approx= 0.25 (get-in td [:V :a2])))
      (is (= b-bid (get-in c1 [:active :target])))
      (is (h/validate-coordinator c1))
      (is (= c1 (h/restore (h/snapshot c1)))))
    (testing "local threat attenuates persisted top-down precision and recovers"
      (let [c1 (h/step c (step-data :a1 :a1 0.0 {} []))
            raw (double (get-in c1 [:top-down :precision-raw]))
            threat-df {:needs {:health {:drive 1.0 :floor-proximity 0.0
                                        :urgency 0.0}}
                       :total-drive 1.0}
            c2 (h/step c1 (assoc (step-data :a1 :a1 0.0 {} [])
                                 :drive-features threat-df))
            c3 (h/step c2 (step-data :a1 :a1 0.0 {} []))]
        (is (pos? raw))
        (is (= 0.0 (double (get-in c2 [:top-down :precision-effective]))))
        (is (= 0.0 (double (get-in c2 [:top-down :attenuation :gate]))))
        (is (approx= raw (get-in c3 [:top-down :precision-effective]))
            "top-down bias resumes smoothly when threat clears")))))

(deftest hierarchy-event-clock-dormancy-sojourn-and-boundary-update
  (let [[c _ a-bid b-bid] (attached)
        c1 (h/step c (step-data :a1 :a1 0.0 {} []))
        opt-id (get-in c1 [:levels 1 :current :option])
        c2 (h/step c1 (step-data :a1 :a2 1.0 {:health 0.1} [:hit]))
        l1-dormant (get-in c2 [:levels 1])
        c3 (h/step c2 (step-data :a2 :b1 0.5 {:health 0.0} []))
        l1 (get-in c3 [:levels 1])
        model (:semimarkov l1)
        events (:events c3)]
    (is (= 1 (long (get-in l1-dormant [:stats :ticks])))
        "within-basin tick does not plan/replan higher level")
    (is (= opt-id (get-in l1-dormant [:current :option])))
    (is (= 1 (long (get-in l1-dormant [:current :sojourn]))))
    (is (= 1.0 (double (get-in l1-dormant [:current :accum :reward]))))
    (is (= {:health 0.1} (get-in l1-dormant [:current :accum :need-deltas])))
    (is (= [:hit] (get-in l1-dormant [:current :accum :events])))
    (is (= b-bid (get-in l1 [:current :basin])))
    (is (= 1 (long (get-in l1 [:stats :boundary-crossings]))))
    (is (some #(and (= :option-terminated (:kind %))
                    (= :boundary-crossing (:cause %))
                    (= opt-id (:option %))
                    (= 2 (long (:duration %))))
              events))
    (is (pos? (double (get-in model [:transition-counts [a-bid opt-id] b-bid] 0.0))))
    (is (pos? (double (get-in model [:outcome-counts [a-bid opt-id] 2] 0.0)))
        "accumulated need gain encoded into shared outcome schema")
    (is (= 1 (long (get-in model [:durations [a-bid opt-id] :observations]))))
    (is (pos? (double (get-in model [:portals [a-bid b-bid] :a2] 0.0))))
    (is (>= (long (get-in c3 [:clock :event-clock])) 3))
    (is (> (long (get-in c3 [:stats :events-processed])) 0))
    (is (= c3 (h/restore (h/snapshot c3))))
    (is (= c3 (edn/read-string (pr-str c3))))
    (testing "invalid coordinator/state validation fails deterministically"
      (is (thrown? Exception (h/validate-coordinator (assoc c3 :type :bad))))
      (is (thrown? Exception (h/restore (assoc (h/snapshot c3) :levels [])))))))

(defn- super-partition [a-bid b-bid]
  {:schema-version 1 :type :partition
   :micro->basin {a-bid [:basin :super-a] b-bid [:basin :super-b]}
   :basin->micros {[:basin :super-a] [a-bid] [:basin :super-b] [b-bid]}
   :basins {[:basin :super-a] {:id [:basin :super-a] :members [a-bid]
                               :size 1 :confidence 1.0}
            [:basin :super-b] {:id [:basin :super-b] :members [b-bid]
                               :size 1 :confidence 1.0}}
   :adjacency {[:basin :super-a] #{[:basin :super-b]}
               [:basin :super-b] #{[:basin :super-a]}}
   :portals {}
   :metrics {:n-micro 2 :n-basins 2 :internal-dwell-ratio 1.0
             :boundary-flux 0.0 :micro-diameter 1 :basin-diameter 1}
   :status :partition
   :canonical-order [a-bid b-bid]})

(deftest hierarchy-multi-crossing-bubbles-up-deterministically
  (let [[c _ a-bid b-bid] (attached)
        c1 (h/attach-partition c (super-partition a-bid b-bid)
                               {:current-micro a-bid :config (:config c)})
        c2 (h/step c1 (step-data :a1 :a1 0.0 {} []))
        c3 (h/step c2 (step-data :a2 :b1 1.0 {} []))
        l1 (get-in c3 [:levels 1])
        l2 (get-in c3 [:levels 2])
        terminated (filter #(= :option-terminated (:kind %)) (:events c3))]
    (is (= 3 (count (:levels c3))))
    (is (= 1 (long (get-in l1 [:stats :boundary-crossings]))))
    (is (= 1 (long (get-in l2 [:stats :boundary-crossings])))
        "single runtime step bubbles the level-1 crossing to level 2")
    (is (= 2 (count terminated)) "both levels record deterministic termination events")
    (is (= b-bid (get-in l1 [:current :basin])))
    (is (= [:basin :super-b] (get-in l2 [:current :basin])))
    (is (= c3 (h/restore (h/snapshot c3))))))


(deftest hierarchy-dormant-counters-and-sojourn-aggregation
  (let [[c _ a-bid b-bid] (attached)
        c1 (h/step c (step-data :a1 :a1 0.0 {} []))
        opt-id (get-in c1 [:levels 1 :current :option])
        c2 (h/step c1 (step-data :a1 :a2 1.0 {:health 0.1} [:hit]))
        c3 (h/step c2 (step-data :a2 :b1 0.5 {:health 0.2} [:door]))
        ev (first (filter #(and (= :option-terminated (:kind %))
                                (= opt-id (:option %)))
                          (:events c3)))]
    (is (= 0 (long (get-in c1 [:stats :dormant-ticks 1])))
        "selection tick is not dormant")
    (is (= 1 (long (get-in c2 [:stats :dormant-ticks 1])))
        "within-basin tick increments dormant counter without replanning")
    (is (= 1 (long (get-in c3 [:stats :dormant-ticks 1])))
        "boundary tick terminates/reselects and is not dormant")
    (is (= 2 (long (:duration ev))))
    (is (= 2 (long (:outcome ev)))
        "outcome encoded from accumulated need deltas via shared schema")
    (is (approx= 1.5 (double (:reward ev))))
    (is (approx= 0.3 (get-in ev [:need-deltas :health])))
    (is (= (get-in c1 [:levels 0 :outcome-schema])
           (get-in c3 [:levels 1 :outcome-schema])))
    (is (= 1 (long (get-in c1 [:clock :event-clock]))))
    (is (= 1 (long (get-in c2 [:clock :event-clock])))
        "event clock advances only on events, not routine ticks")
    (is (= 3 (long (get-in c3 [:clock :event-clock]))))
    (is (= b-bid (get-in c3 [:levels 1 :current :basin])))
    (is (= 1 (long (get-in c3 [:levels 1 :stats :boundary-crossings]))))))

(deftest hierarchy-smooth-top-down-attenuation-intermediate
  (let [[c _ _ _] (attached)
        c1 (h/step c (step-data :a1 :a1 0.0 {} []))
        raw (double (get-in c1 [:top-down :precision-raw]))
        half-drive {:needs {} :total-drive 0.375}
        c2 (h/step c1 (assoc (step-data :a1 :a1 0.0 {} [])
                             :drive-features half-drive))]
    (is (pos? raw))
    (is (approx= (* raw 0.5)
                 (get-in c2 [:top-down :precision-effective])))
    (is (approx= 0.5 (get-in c2 [:top-down :attenuation :drive-gate])))))

(defn- grouped-super-partition [a-bid b-bid]
  {:schema-version 1 :type :partition
   :micro->basin {a-bid [:basin :super-a] b-bid [:basin :super-a]
                  :dummy [:basin :super-b]}
   :basin->micros {[:basin :super-a] [a-bid b-bid]
                   [:basin :super-b] [:dummy]}
   :basins {[:basin :super-a] {:id [:basin :super-a]
                               :members [a-bid b-bid]
                               :size 2 :confidence 1.0}
            [:basin :super-b] {:id [:basin :super-b] :members [:dummy]
                               :size 1 :confidence 1.0}}
   :adjacency {[:basin :super-a] #{[:basin :super-b]}
               [:basin :super-b] #{[:basin :super-a]}}
   :portals {}
   :metrics {:n-micro 3 :n-basins 2 :internal-dwell-ratio 1.0
             :boundary-flux 0.0 :micro-diameter 2 :basin-diameter 1}
   :status :partition
   :canonical-order (canon/sort-canonical [a-bid b-bid :dummy])})

(deftest hierarchy-higher-level-accumulates-lower-sojourn-summaries
  (let [[c _ a-bid b-bid] (attached)
        c1 (h/attach-partition c (grouped-super-partition a-bid b-bid)
                               {:current-micro a-bid :config (:config c)})
        s2 (step-data :a1 :a1 0.0 {} [])
        s3 (assoc (step-data :a1 :a2 2.0 {:health 0.1} [:e1]) :tick 0)
        s4 (assoc (step-data :a2 :b1 3.0 {:health 0.2} [:e2]) :tick 0)
        s5 (assoc (step-data :b1 :b2 7.0 {:health 0.0} []) :tick 0)
        s6 (assoc (step-data :b2 :a1 11.0 {:health 0.3} [:e3]) :tick 0)
        r1 (h/step c1 s2)
        r2 (h/step r1 s3)
        r3 (h/step r2 s4)
        l2a (get-in r3 [:levels 2])
        r4 (h/step r3 s5)
        r5 (h/step r4 s6)
        l2 (get-in r5 [:levels 2])]
    (is (= [:basin :super-a] (get-in l2 [:current :basin]))
        "level1 crossings within the same super-basin stay at level2")
    (is (= 0 (long (:observations (:semimarkov l2))))
        "level2 option model only updates on its own boundary")
    (is (= 0 (long (get-in l2 [:stats :boundary-crossings]))))
    (is (= 0 (long (get-in l2 [:stats :ticks]))))
    (is (approx= 5.0 (double (get-in l2a [:current :accum :reward])))
        "level2 aggregates the first lower-level sojourn reward")
    (is (approx= 0.3 (get-in l2a [:current :accum :need-deltas :health])))
    (is (= [:e1 :e2] (get-in l2a [:current :accum :events])))
    (is (approx= 23.0 (double (get-in l2 [:current :accum :reward])))
        "level2 accumulates lower-level sojourn summaries across crossings")
    (is (approx= 0.6 (get-in l2 [:current :accum :need-deltas :health])))
    (is (= [:e1 :e2 :e3] (get-in l2 [:current :accum :events])))
    (is (= 5 (long (get-in l2 [:current :sojourn]))))
    (is (pos? (long (get-in r5 [:stats :dormant-ticks 2]))))
    (is (= r5 (h/restore (h/snapshot r5))))))

(deftest hierarchy-stage-forwards-inferred-belief-to-planning
  (let [[c _ a-bid b-bid] (attached)
        seen (atom nil)
        orig planner/select-option]
    (with-redefs [planner/select-option
                  (fn [level ctx cfg]
                    (reset! seen (:inferred-belief ctx))
                    (orig level ctx cfg))]
      (h/step c (assoc (step-data :a1 :a1 0.0 {} [])
                       :inferred-beliefs {1 {a-bid 0.75 b-bid 0.25}})))
    (is (= {a-bid 0.75 b-bid 0.25} @seen)
        "hierarchy selection receives inferred q_l from step data")))

(deftest hierarchy-parent-top-down-biases-lower-option-selection
  (let [[c0 _ a-bid b-bid] (attached)
        ;; Stronger parent precision isolates top-down bias from equal
        ;; per-option evidence novelty in this short fixture.
        c (assoc-in c0 [:config :top-down :base-precision] 8.0)
        c1 (h/attach-partition c (super-partition a-bid b-bid)
                               {:current-micro a-bid :config (:config c)})
        r1 (h/step c1 (step-data :a1 :a1 0.0 {} []))
        r2 (h/step r1 (step-data :a1 :a2 0.0 {} []))
        r3 (h/step r2 (step-data :a2 :b1 0.0 {} []))
        l2 (get-in r3 [:levels 2])
        r4 (h/step r3 (step-data :b1 :b2 0.0 {} []))
        r5 (h/step r4 (step-data :b2 :a1 0.0 {} []))
        l1 (get-in r5 [:levels 1])
        cands (vals (get-in l1 [:cache :efe :candidate-scores]))]
    (is (= b-bid (get-in l2 [:current :micro]))
        "level2 selected/moved to its super-b basin")
    (is (seq (get-in l2 [:cache :top-down :V]))
        "level2 projects a top-down potential over level1 basins")
    (is (some #(contains? (:terms %) :top-down) cands)
        "level1 option EFE consumes parent top-down state prior")
    (is (some #(not (zero? (double (:top-down (:terms %))))) cands))
    (is (= b-bid (get-in l1 [:current :target]))
        "parent preference biases level1 reach toward preferred super-b basin")
    (is (= r5 (h/restore (h/snapshot r5))))))

(deftest hierarchy-goal-id-registry-stable-bounded-and-encoded
  (let [r0 (hg/empty-registry 4 2)
        [r1 b1] (hg/ensure-goal-sdr r0 :goal/a)
        [r2 b2] (hg/ensure-goal-sdr r1 :goal/b)
        [r3 b3] (hg/ensure-goal-sdr r2 :goal/c)
        [r4 b4] (hg/ensure-goal-sdr r3 :goal/d)
        r5 (hg/archive-id r4 :goal/a)
        [r6 b6] (hg/ensure-goal-sdr r5 :goal/a)
        [r7 b7] (hg/ensure-goal-sdr r5 :goal/e)]
    (is (= [0 1] b1))
    (is (= [2 3] b2))
    (is (= [0 1] b3))
    (is (= [2 3] b4))
    (is (= 2 (count b1)))
    (is (= b1 (second (hg/ensure-goal-sdr r1 :goal/a)))
        "existing active ID keeps its stable slot/SDR")
    (is (= b1 b6) "archived ID mapping is retained")
    (is (= 4 (:next-slot r4)))
    (is (= 0 (get-in r5 [:archived :goal/a])))
    (is (not (contains? (:id->slot r5) :goal/a)))
    (is (= 4 (:next-slot r7))
        "next-slot stays monotonic; archived slot is not reused")
    (is (every? #(and (>= (long %) 0) (< (long %) 4)) b7)
        "bounded hash projection stays within block width")
    (is (= r6 (clojure.edn/read-string (pr-str r6))))))

(deftest hierarchy-validation-rejects-malformed-config-state-and-invariants
  (is (thrown? Exception (h/make-coordinator {:config {:max-levels 0}})))
  (is (thrown? Exception (h/make-coordinator {:config {:level-gamma 1.5}})))
  (is (thrown? Exception (h/make-coordinator {:config {:goal-active-bits 65}})))
  (let [[c _ a-bid b-bid] (attached)
        c1 (h/step c (step-data :a1 :a1 0.0 {} []))]
    (testing "finite/precision/event/goal validation errors are deterministic"
      (doseq [bad [(assoc-in c1 [:top-down :precision-raw] -1.0)
                   (assoc-in c1 [:top-down :V :a1] :not-a-number)
                   (assoc-in c1 [:events] (vec (repeat 1000 {:tick 1 :level 1
                                                             :kind :x})))
                   (assoc-in c1 [:goal-ids :slot->id 0] :mismatch)]]
        (let [err (try (h/validate-coordinator bad) nil
                       (catch Exception e (ex-data e)))]
          (is (= :invalid-hierarchy (:error err))))))
    (testing "invalid semi-Markov and partition data keep module error tags"
      (let [err1 (try (h/validate-coordinator
                       (assoc-in c1 [:levels 1 :semimarkov :prior] -1.0))
                      nil (catch Exception e (ex-data e)))
            err2 (try (h/validate-coordinator
                       (assoc-in c1 [:levels 1 :basin-map :status] :bad))
                      nil (catch Exception e (ex-data e)))]
        (is (= :invalid-semimarkov (:error err1)))
        (is (= :invalid-metastable (:error err2)))))
    (testing "max-levels caps relational levels"
      (let [c0 (h/make-coordinator
                {:config {:max-levels 1 :max-basins 8 :min-basin-size 1
                          :min-clusters 2 :max-clusters 2
                          :min-timescale-separation 1.2 :min-dwell-ratio 0.4
                          :max-boundary-flux 0.65 :min-edge-count 1.0
                          :consolidation-interval 4 :min-evidence-observations 4}
                 :outcome-schema (outcome-schema)
                 :registry (registry) :actions 2})
            p (room-partition)
            c1' (h/attach-partition c0 p)]
        (is (= 2 (count (:levels c1'))))
        (let [err (try (h/attach-partition c1' p) nil
                       (catch Exception e (ex-data e)))]
          (is (= :invalid-hierarchy (:error err)))
          (is (= :max-levels (:reason err))))))))


(deftest hierarchy-topdown-cascade-and-active-top-level
  (let [[c0 _ a-bid b-bid] (attached)
        c1 (h/attach-partition c0 (super-partition a-bid b-bid)
                               {:current-micro a-bid :config (:config c0)})
        r1 (h/step c1 (step-data :a1 :a1 0.0 {} []))
        r2 (h/step r1 (step-data :a1 :a2 0.0 {} []))
        r3 (h/step r2 (step-data :a2 :b1 0.0 {} []))
        r4 (h/step r3 (step-data :b1 :b2 0.0 {} []))
        r5 (h/step r4 (step-data :b2 :a1 0.0 {} []))
        r6 (h/step r5 (assoc (step-data :a1 :a1 0.0 {} [])
                             :shock? true))
        tick6 (long (get-in r6 [:clock :tick]))
        ev6 (vec (filter #(= tick6 (long (:tick %))) (:events r6)))
        sel-pos (fn [lvl]
                  (first (keep-indexed
                          (fn [i ev]
                            (when (and (= :option-selected (:kind ev))
                                       (= lvl (:level ev)))
                              i))
                          ev6)))
        l2td (get-in r6 [:levels 2 :cache :top-down])
        l1-cands (vals (get-in r6 [:levels 1 :cache :efe :candidate-scores]))
        agenda (hr/agenda-concern {:drive-features {:total-drive 0.0}
                                   :runtime {:hierarchy r5}})]
    (is (= 2 (long (get-in r3 [:active :top-level])))
        "higher active level survives same-tick lower replan")
    (is (= 2 (long (get-in r3 [:active :level]))))
    (is (= (get-in r3 [:levels 2 :current :option])
           (get-in r3 [:active :option])))
    (is (= 2 (long (get-in r4 [:active :top-level]))))
    (is (= 2 (long (get-in r5 [:active :top-level]))))
    (is (= (get-in r5 [:levels 2 :current :option])
           (get-in r5 [:active :option])))
    (is (= 2 (long (:active-level (h/telemetry-summary r5)))))
    (is (= 2 (:level agenda)))
    (is (= (hr/goal-block-id 2) (:goal-block agenda)))
    (is (= 2 (count (filter #(= :option-interrupted (:kind %)) ev6)))
        "shock interrupts both active relational levels once")
    (is (some #(and (= :option-interrupted (:kind %)) (= 1 (:level %))) ev6))
    (is (some #(and (= :option-interrupted (:kind %)) (= 2 (:level %))) ev6))
    (is (some? (sel-pos 2)))
    (is (some? (sel-pos 1)))
    (is (< (long (sel-pos 2)) (long (sel-pos 1)))
        "higher level replans before lower level under shock")
    (is (= 2 (long (get-in r6 [:active :top-level]))))
    (is (some #(not (zero? (double (get-in % [:terms :top-down] 0.0))))
              l1-cands))
    (doseq [cand l1-cands
            :let [scalar (double (get-in cand [:terms :state-prior-scalar] 0.0))
                  td (double (get-in cand [:terms :top-down] 0.0))]
            :when (not (zero? scalar))]
      (is (< (Math/abs (- (- td)
                          (* scalar
                             (double (:precision-effective l2td)))))
             1.0e-8)
          "Level1 replan uses fresh Level2 top-down precision"))
    (is (= r6 (h/restore (h/snapshot r6))))
    (is (h/validate-coordinator r6))))


(deftest hierarchy-relational-level-registry-cumulative-capacity
  (let [cfg (h/merge-config {:max-basins 8})
        lvl (levels/make-relational-level
             1 (room-partition)
             {:config cfg :outcome-schema (outcome-schema)})
        reg (reduce (fn [r i]
                      (first (grounding/ensure-state r (keyword (str "b" i)))))
                    (:registry lvl) (range 12))
        bounded-cfg (h/merge-config {:max-basins 8 :max-basin-ids 2})
        lvl2 (levels/make-relational-level
              1 (room-partition)
              {:config bounded-cfg :outcome-schema (outcome-schema)})]
    (is (>= (long (get-in lvl [:registry :max-active])) 4096)
        "default relational level registry has cumulative ID headroom")
    (is (= 14 (long (:next-index reg)))
        "more than max-basins cumulative basin IDs can be registered")
    (is (= 2 (long (get-in lvl2 [:registry :max-active])))
        "explicit :max-basin-ids remains a hard cumulative bound")
    (is (thrown? Exception
                 (grounding/ensure-state (:registry lvl2) :basin-c)))))

(deftest a-recalled-duration-holds-for-the-action-taken-now
  ;; Actions cost 1 and 3, and nothing else matters. The first is remembered to
  ;; take 3 steps here: 3 * 1 now, and 0.5 ^ 3 of the two steps after it, which
  ;; come to 1 + 0.5 * 1. The other one is 3 + 0.5 * 1.5.
  (let [model (belief/make-action-model {:actions 2 :states 1 :outcomes 1 :prior 1.0 :forget 1.0})
        opts (hr/decision-efe-opts {} {:inference-decision {:action-durations {0 {:mean 3.0}}}}
                                   {:state 0 :preferences [0.0] :horizon 3 :gamma 0.5 :costs [1.0 3.0]})
        {:keys [efes chosen]} (efe/rollout model opts)]
    (is (approx= 3.1875 (efes 0)))
    (is (approx= 3.75 (efes 1)))
    (is (= 0 chosen))))

(deftest a-recalled-risk-is-that-of-the-action-taken-now
  ;; Actions cost 1 and 3 on each of three steps, and nothing else matters. The
  ;; first one is remembered to have gone wrong here, which is 1 more. Elsewhere
  ;; and later it is as before, so two later steps come to 1 + 0.5 * 1 = 1.5.
  (let [model (belief/make-action-model {:actions 2 :states 1 :outcomes 1 :prior 1.0 :forget 1.0})
        plan (fn [costs opts]
               (efe/rollout model (hr/decision-efe-opts
                                   {} {:inference-decision {:costs {0 1.0}}}
                                   (merge {:state 0 :preferences [0.0] :horizon 3 :gamma 0.5 :costs costs} opts))))]
    (doseq [open-loop? [false true]
            :let [efes (fn [costs] (:efes (plan costs {:open-loop? open-loop?})))]]
      (testing "2 + 0.5 * 1.5 and 3 + 0.5 * 1.5"
        (doseq [costs [[1.0 3.0] {0 1.0 1 3.0}]]
          (is (= {0 2.75 1 3.75} (efes costs)))))
      (testing "if all cost 1 so does the other one: 2 + 0.5 * 1.5 and 1 + 0.5 * 1.5"
        (is (= {0 2.75 1 1.75} (efes 1.0))))
      (testing "without other costs nothing is left for later"
        (is (= {0 1.0 1 0.0} (efes nil)))))))
