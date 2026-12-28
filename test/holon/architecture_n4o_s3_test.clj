(ns holon.architecture-n4o-s3-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.graph :as graph]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-7))

(def A [:basin :a])
(def B [:basin :b])

(defn- chain-rows [n]
  (into {}
        (for [i (range n)]
          [(keyword (str "s" i))
           (if (< i (dec n))
             {(keyword (str "s" (inc i))) 1.0}
             {(keyword (str "s" i)) 1.0})])))

(deftest graph-diffuse-potential-deterministic-backward-spread
  (let [s0 :s0 s1 :s1 s2 :s2
        rows {s0 {s1 1.0} s1 {s2 1.0} s2 {}}
        v0 {s2 1.0}
        r0 (graph/diffuse-potential rows v0 {:steps 0 :decay 0.85})
        r1 (graph/diffuse-potential rows v0 {:steps 1 :decay 0.85})
        r2 (graph/diffuse-potential rows v0 {:steps 2 :decay 0.85})
        r3 (graph/diffuse-potential rows v0 {:steps 3 :decay 0.85})
        r3b (graph/diffuse-potential rows v0 {:steps 3 :decay 0.85})]
    (is (= {s2 1.0} r0)
        "zero steps preserves the flat potential exactly")
    (is (= r3 r3b) "diffusion is deterministic")
    (is (= {s2 1.0} v0) "input potential map is not mutated")
    (is (not (contains? r1 s0)))
    (is (approx= 0.85 (double (get r1 s1))))
    (is (approx= 0.7225 (double (get r2 s0))))
    (is (approx= 0.85 (double (get r3 s1))))
    (is (approx= 0.7225 (double (get r3 s0))))
    (is (approx= 1.0 (double (get r3 s2))))
    (is (thrown? Exception
                 (graph/diffuse-potential rows v0 {:steps -1 :decay 0.85})))
    (is (thrown? Exception
                 (graph/diffuse-potential rows v0 {:steps 1.5 :decay 0.85})))
    (is (thrown? Exception
                 (graph/diffuse-potential rows v0 {:steps 2 :decay 1.5})))
    (is (thrown? Exception
                 (graph/diffuse-potential rows v0 {:steps 2 :decay -0.1})))
    (testing "room graph diameter beyond horizon gives monotonic portal gradient"
      (let [n 8
            rows (chain-rows n)
            far (keyword (str "s" (dec n)))
            diff (graph/diffuse-potential rows {far 1.0}
                                         {:steps 6 :decay 0.85})
            vals (mapv #(double (get diff (keyword (str "s" %)) 0.0))
                       (range n))]
        (is (pos? (nth vals 2))
            "six diffusion steps reach six rooms beyond the horizon")
        (is (apply < (drop 2 vals))
            "potential decreases monotonically with distance from the goal")))))

(deftest of-several-rows-of-a-state-the-best-counts
  (doseq [[where rows goal right]
          [["a cellar, a hall and a garden with nothing to do in it"
            {:cellar [{:cellar 1.0} {:hall 0.5 :cellar 0.5}] :hall [{:garden 1.0} {:cellar 1.0}] :garden []}
            ;; .85 * .5 * .85 = .36125
            :garden {:cellar 0.36125 :hall 0.85 :garden 1.0}]
           ["halving a number or taking one from it, down to one"
            {4 [{3 1.0} {2 1.0}] 3 [{2 1.0}] 2 {1 1.0} 1 []}
            1 {4 0.7225 3 0.7225 2 0.85 1 1.0}]]
          :let [worth (graph/diffuse-potential rows {goal 1.0} {:steps 2 :decay 0.85})]]
    (is (= (set (keys right)) (set (keys worth))) where)
    (doseq [[state x] right]
      (is (approx= x (get worth state)) [where state]))))

(deftest diffuse-potential-bellman-max-bounded-and-target-dominant
  (testing "self-looping portal cannot grow above target potential"
    (let [rows {:portal {:portal 1.0} :target {}}
          v0 {:portal 0.9 :target 1.0}
          v (graph/diffuse-potential rows v0 {:steps 25 :decay 0.85})]
      (is (<= (apply max (vals v)) 1.0)
          (str "bellman max backup keeps potential bounded by max V0: " v))
      (is (approx= 0.9 (double (get v :portal)))
          "self-loop 0.85*0.9 < base 0.9 preserves portal level")
      (is (approx= 1.0 (double (get v :target))))
      (is (> (double (get v :target)) (double (get v :portal))))))
  (testing "high-dwell target self-loop stays bounded at V0"
    (let [rows {:start {:target 1.0} :target {:target 1.0}}
          v0 {:target 1.0}
          v (graph/diffuse-potential rows v0 {:steps 25 :decay 0.85})]
      (is (approx= 1.0 (double (get v :target)))
          "target self-loop does not inflate toward V0/(1-decay)")
      (is (approx= 0.85 (double (get v :start))))
      (is (<= (apply max (vals v)) 1.0)))))

(defn- h-schema []
  (grounding/make-outcome-schema
   [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- planner-diffusion-level []
  (let [part {:schema-version 1 :type :partition
              :micro->basin {:m0 A :m1 A :m2 A :m3 A :m4 B}
              :basin->micros {A [:m0 :m1 :m2 :m3] B [:m4]}
              :basins {A {:id A :members [:m0 :m1 :m2 :m3]
                          :size 4 :confidence 1.0}
                       B {:id B :members [:m4] :size 1 :confidence 1.0}}
              :adjacency {A #{B} B #{A}} :portals {}
              :metrics {:n-micro 5 :n-basins 2 :micro-diameter 4
                        :basin-diameter 1 :internal-dwell-ratio 0.9
                        :boundary-flux 0.1 :spectral-gap 0.2
                        :timescale-separation 2.0}
              :status :partition
              :canonical-order (canon/sort-canonical [:m0 :m1 :m2 :m3 :m4])}
        lvl (levels/make-relational-level
             1 part {:config (h/merge-config {})
                     :outcome-schema (h-schema)})]
    (assoc lvl
           :current (assoc (:current lvl) :basin A
                           :option (sm/reach-option-id A B)
                           :target B :kind :reach)
           :confidence (assoc (:confidence lvl) :efe-confidence 1.0))))

(defn- planner-rows []
  {:m0 {:m1 1.0} :m1 {:m2 1.0} :m2 {:m3 1.0}
   :m3 {:m4 1.0} :m4 {:m4 1.0}})

(deftest planner-portal-diffusion-and-cached-v
  (let [level (planner-diffusion-level)
        rows (planner-rows)
        ctx {:portal-rows rows :drive-features {:needs {} :total-drive 0.0}
             :uncertainty 0.0 :tick 1}
        cfg0 (h/merge-config {})
        cfg (h/merge-config
             {:top-down {:portal-diffusion-steps 3
                         :portal-diffusion-decay 0.85}})
        td0 (planner/project-top-down level cfg0 ctx)
        td (planner/project-top-down level cfg ctx)
        v0 (:V td0)
        v (:V td)
        td-refreshed (with-redefs [graph/diffuse-potential
                                   (fn [& _]
                                     (throw (ex-info "traversal on refresh" {})))]
                       (planner/refresh-top-down
                        td cfg
                        {:needs {} :total-drive 0.0} 0.0))]
    (is (= {:m4 1.0} v0)
        "default steps=0 preserves the flat target potential")
    (is (<= (apply max (vals v)) (+ 1.0 1.0e-9))
        "projected target self-loop potential stays bounded by max V0")
    (is (> (double (get v :m4)) (double (get v :m3))))
    (is (> (double (get v :m3)) (double (get v :m2))))
    (is (> (double (get v :m2)) (double (get v :m1))))
    (is (> (double (get v :m1)) (double (get v :m0 0.0))))
    (is (= v (:V td-refreshed))
        "refresh reuses cached V without re-traversing the graph")
    (is (identical? v (:V td-refreshed)))))


(def SA [:basin :super-a])
(def SB [:basin :super-b])

(defn- test-partition [micros basin-ids adjacency]
  (let [m2b (zipmap micros basin-ids)
        b2m (into {} (for [[m b] m2b] [b [m]]))
        basins (into {} (for [b basin-ids]
                          [b {:id b :members (get b2m b)
                              :size 1 :confidence 1.0}]))
        adj (into {} (for [b basin-ids] [b (set (get adjacency b #{}))]))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency adj :portals {}
     :metrics {:n-micro (count micros) :n-basins (count basin-ids)
               :micro-diameter (dec (count micros))
               :basin-diameter (dec (count basin-ids))
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition
     :canonical-order (canon/sort-canonical micros)}))

(defn- h-registry []
  (reduce (fn [r id] (first (grounding/ensure-state r id)))
          (grounding/make-state-registry {:max-active 8})
          [:a :b]))

(defn- h-coord [td-cfg]
  (h/make-coordinator
   {:config (merge {:max-basins 8 :min-basin-size 1 :min-clusters 2
                    :max-clusters 2 :min-timescale-separation 1.2
                    :min-dwell-ratio 0.75 :max-boundary-flux 0.25
                    :min-edge-count 1.0 :consolidation-interval 100
                    :min-evidence-observations 100}
                   (when td-cfg {:top-down td-cfg}))
    :outcome-schema (h-schema)
    :registry (h-registry)
    :actions 2}))

(defn- seeded-coord [td-cfg]
  (let [c0 (h-coord td-cfg)
        l1 (test-partition [:a :b] [A B] {A #{B} B #{A}})
        l2 (test-partition [A B] [SA SB] {SA #{SB} SB #{SA}})
        c1 (h/attach-partition c0 l1)
        c1 (update-in c1 [:levels 1 :semimarkov :transition-counts]
                      (fn [tc]
                        (-> tc
                            (assoc-in [[A (sm/stay-option-id A)]] {B 10.0})
                            (assoc-in [[B (sm/stay-option-id B)]] {A 10.0}))))
        c2 (h/attach-partition c1 l2)]
    c2))

(defn- h-step-data [prev next]
  {:prev-state-id prev :next-state-id next :reward 0.0
   :need-deltas {} :events [] :action 0
   :drive-features {:needs {} :total-drive 0.0} :uncertainty 0.0
   :preferences [0.0 0.0 0.0]})

(deftest a-way-counts-for-as-much-as-the-best-action-on-it
  ;; One action always leads on, the other always stays, and staying was done more
  ;; often. The way there is as sure as if there was nothing else to do.
  (doseq [[where stays goes] [["rooms" 0 1] ["adding nothing or one, by two" 1 0]]
          :let [steps (cycle (concat (repeat 3 [:a :a stays]) [[:a :b goes]] (repeat 3 [:b :b stays]) [[:b :a goes]]))
                slot {:a 0 :b 1}
                [coord] (reduce (fn [[coord model] [prev next action]]
                                  (let [model (belief/action-model-update model action (slot prev) (slot next) 0)]
                                    [(h/step coord (assoc (h-step-data prev next) :action action
                                                          :action-model model
                                                          :grounding {:registry (h-registry)}))
                                     model]))
                                [(h/attach-partition (h-coord {:portal-diffusion-steps 1 :portal-diffusion-decay 0.5 :portal-weight 0.0})
                                                     (test-partition [:a :b] [A B] {A #{B} B #{A}}))
                                 (belief/make-action-model {:actions 2 :states 8 :outcomes 3 :active-state-indices [0 1]})]
                                (take 24 steps))
                potential (get-in coord [:levels 1 :cache :top-down :V])]]
    (is (= [0.5 1.0] (sort (vals potential))) where)))

(deftest level2-portal-diffusion-uses-child-basin-transitions
  (let [c0 (seeded-coord nil)
        cd (seeded-coord {:portal-diffusion-steps 2
                          :portal-diffusion-decay 0.5})
        r0 (h/step c0 (h-step-data :a :a))
        rd (h/step cd (h-step-data :a :a))
        v0 (get-in r0 [:levels 2 :cache :top-down :V])
        vd (get-in rd [:levels 2 :cache :top-down :V])]
    (is (some? v0))
    (is (some? vd))
    (is (zero? (double (get v0 A 0.0)))
        "default step-0 projection has no neighbor potential")
    (is (pos? (double (get vd A 0.0)))
        "level2 diffuses over child level1 basin transitions, not primitive micro counts")
    (is (pos? (double (get vd B 0.0))))
    (testing "top-down config validation rejects bad diffusion values"
      (doseq [bad [{:portal-diffusion-steps -1}
                   {:portal-diffusion-steps 1.5}
                   {:portal-diffusion-decay -0.1}
                   {:portal-diffusion-decay 1.2}
                   {:portal-diffusion-decay Double/NaN}]]
        (is (thrown? Exception (h/check-config (h/merge-config {:top-down bad})))))
      (is (h/check-config
           (h/merge-config
            {:top-down {:portal-diffusion-steps 2
                        :portal-diffusion-decay 0.85}}))))))
