(ns holon.agent.grounding-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.emission :as em]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as gr]
            [holon.agent.inference-model :as im]
            [holon.agent.state-discovery :as sd]
            [holon.region.belief :as belief]))

(deftest grounding-registry-outcomes-preferences-and-efe-flip
  (let [reg0 (gr/make-state-registry {:max-active 4})
        [reg1 i0] (gr/ensure-state reg0 :scope/a)
        [reg2 i1] (gr/ensure-state reg1 :scope/b)
        [reg3 i0b] (gr/ensure-state reg2 :scope/a)
        reg4 (gr/archive-state reg3 :scope/a)
        m0 (gr/grounded-action-model reg2 {:actions 2 :outcomes 3})
        [m1 _] (gr/learn-grounded-transition m0 reg2
                 {:state :scope/a :next-state :scope/b :action 0 :outcome 1})
        [m2 reg5] (gr/merge-states m1 reg2 :scope/b :scope/a)
        need {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
              :exponent 1.0 :floor 0.1}
        schema (gr/make-outcome-schema [need])
        o-loss (gr/encode-outcome schema {:health -0.2} #{})
        o-gain (gr/encode-outcome schema {:health 0.2} #{})
        pref-low (gr/preferences-from-needs schema [need] {:health 0.2} 4.0)
        pref-high (gr/preferences-from-needs schema [need] {:health 0.8} 4.0)
        model (assoc (gr/grounded-action-model reg2 {:actions 2 :outcomes 3})
                     :transition-counts
                     (vec (for [a (range 2) s (range 4) s' (range 4)]
                            (* 100.0 (if (= s' s) 1.0 0.0))))
                     :outcome-counts
                     (vec (for [a (range 2) s (range 4) o (range 3)]
                            (* 100.0 (if (= o (if (zero? a) o-loss o-gain)) 1.0 0.0)))))
        sel-low (efe/select-action model {:state 0 :preferences (vec (map #(Math/log (max 1e-12 %)) pref-low)) :horizon 2})
        sel-high (efe/select-action model {:state 0 :preferences (vec (map #(Math/log (max 1e-12 %)) pref-high)) :horizon 2})]
    (is (= 0 i0 i0b))
    (is (= 1 i1))
    (is (= 2 (long (:next-index reg2))))
    (is (nil? (gr/state-index reg4 :scope/a)))
    (is (contains? (:archived reg4) :scope/a))
    (is (= 2 (:active-count (assoc {} :active-count (count (:active reg2))))))
    (is (not= o-loss o-gain))
    (is (= 3 (:size schema)))
    (is (not= pref-low pref-high))
    (is (= 1 (:chosen sel-low)) "below-range need prefers drive-reducing action 1")
    (is (= 1 (:chosen sel-high))
        "healthy need prefers gain over loss inside healthy range")
    (is (some? (:outcome-counts m2)))
    (is (= reg5 (edn/read-string (pr-str reg5))) "registry is EDN-safe/checkpointable")
    (testing "merge and unseen fallback"
      (let [[m3 _] (gr/learn-grounded-transition m0 reg2
                     {:state :scope/a :next-state :scope/b :action 0 :outcome 1})
            [m4 _] (gr/merge-states m3 reg2 :scope/b :scope/a)]
        (is (= m4 (edn/read-string (pr-str m4)))))
      (is (thrown? Exception (gr/ensure-state (reduce gr/ensure-state reg0 [:a :b :c :d]) :e))))))


(deftest grounding-outcome-encoding-all-bins-and-events-reachable
  (let [needs [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1}
               {:id :ammo :setpoint 1.0 :range [0.3 1.0] :weight 1.0
                :exponent 1.0 :floor 0.0}]
        schema (gr/make-outcome-schema needs [:hit :kill] {:threshold 0.05})
        idx (fn [need bin]
              (:index (first (filter #(and (= need (:need %))
                                           (= bin (:bin %)))
                                     (:entries schema)))))]
    (is (= 8 (:size schema)))
    (is (= (idx :health -1) (gr/encode-outcome schema {:health -0.2} #{})))
    (is (= (idx :health 0) (gr/encode-outcome schema {:health 0.0} #{})))
    (is (= (idx :health 1) (gr/encode-outcome schema {:health 0.2} #{})))
    (is (= (idx :ammo -1) (gr/encode-outcome schema {:ammo -0.2} #{})))
    (is (= (idx :ammo 0) (gr/encode-outcome schema {:ammo 0.0} #{})))
    (is (= (idx :ammo 1) (gr/encode-outcome schema {:ammo 0.2} #{})))
    (is (= (idx :ammo 1)
           (gr/encode-outcome schema {:health 0.0 :ammo 0.2} #{}))
        "non-first need changes are encoded despite stable first need")
    (is (= (idx :ammo -1)
           (gr/encode-outcome schema {:health 0.2 :ammo -0.3} #{}))
        "largest delta chooses the changed need deterministically")
    (is (= (:index (first (filter #(= :hit (:event %)) (:entries schema))))
           (gr/encode-outcome schema {:health 0.0 :ammo 0.0} #{:hit})))
    (is (= (:index (first (filter #(= :kill (:event %)) (:entries schema))))
           (gr/encode-outcome schema {} #{:kill})))
    (is (not= (gr/encode-outcome schema {} #{:hit})
              (gr/encode-outcome schema {} #{:kill})))))

(deftest grounding-registry-bounds-after-archive
  (let [reg0 (gr/make-state-registry {:max-active 2})
        [reg1 _] (gr/ensure-state reg0 :a)
        [reg2 _] (gr/ensure-state reg1 :b)
        reg3 (gr/archive-state reg2 :a)]
    (is (= 2 (:next-index reg3)))
    (is (= 1 (count (:active reg3))))
    (is (thrown? Exception (gr/ensure-state reg3 :c))
        "archived states do not free index capacity past model state count")
    (let [[reg4 i] (gr/ensure-state reg3 :b)]
      (is (= 1 i))
      (is (= reg3 reg4)))))

(deftest grounding-merge-folds-incoming-columns-and-outcomes
  (let [reg0 (gr/make-state-registry {:max-active 3})
        [reg1 _] (gr/ensure-state reg0 :survivor)
        [reg2 _] (gr/ensure-state reg1 :retired)
        [reg3 _] (gr/ensure-state reg2 :other)
        S 3 A 2 O 2
        tidx (fn [a s t] (+ (* (+ (* a S) s) S) t))
        oidx (fn [a s o] (+ (* (+ (* a S) s) O) o))
        tc0 (reduce (fn [tc [a s t v]]
                      (assoc tc (tidx a s t) (double v)))
                    (vec (repeat (* A S S) 0.0))
                    [[0 1 2 2.0] [0 1 0 1.0] [0 0 2 3.0]
                     [0 2 1 4.0] [0 2 0 1.0] [0 0 1 5.0]
                     [0 1 1 6.0] [1 0 2 7.0]])
        oc0 (reduce (fn [oc [a s o v]]
                      (assoc oc (oidx a s o) (double v)))
                    (vec (repeat (* A S O) 0.0))
                    [[0 1 0 2.0] [0 0 0 3.0] [0 0 1 1.0]
                     [0 2 1 4.0] [1 1 1 5.0]])
        m0 (assoc (gr/grounded-action-model reg3 {:actions A :outcomes O})
                  :transition-counts tc0 :outcome-counts oc0)
        [m1 reg4] (gr/merge-states m0 reg3 :survivor :retired)
        tc (:transition-counts m1)
        oc (:outcome-counts m1)]
    (is (= 12.0 (double (get tc (tidx 0 0 0) 0.0)))
        "outgoing rows and outgoing-to-retired cells collapse into survivor")
    (is (= 5.0 (double (get tc (tidx 0 0 2) 0.0))))
    (is (= 5.0 (double (get tc (tidx 0 2 0) 0.0)))
        "incoming column from other states folds into survivor")
    (is (every? #(zero? (double %))
                (for [a (range A) s [1] t (range S)] (get tc (tidx a s t) 0.0))))
    (is (every? #(zero? (double %))
                (for [a (range A) s (range S) t [1]] (get tc (tidx a s t) 0.0))))
    (is (= 7.0 (double (get tc (tidx 1 0 2) 0.0))))
    (is (= 5.0 (double (nth oc (oidx 0 0 0)))))
    (is (= 1.0 (double (nth oc (oidx 0 0 1)))))
    (is (= 4.0 (double (nth oc (oidx 0 2 1)))))
    (is (= 5.0 (double (nth oc (oidx 1 0 1))))
        "retired outcome rows fold coherently into survivor")
    (is (every? #(zero? (double %))
                (for [a (range A) o (range O)] (nth oc (oidx a 1 o)))))
    (is (nil? (gr/state-index reg4 :retired)))
    (is (contains? (:archived reg4) :retired))
    (is (= 0 (gr/state-index reg4 :survivor)))
    (is (= 3 (:next-index reg4)))
    (is (= reg4 (edn/read-string (pr-str reg4))))))


(deftest grounding-outcome-tie-uses-schema-need-order
  (let [needs [{:id :z :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1}
               {:id :a :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1}]
        schema (gr/make-outcome-schema needs [] {:threshold 0.05})
        idx (fn [need bin]
              (:index (first (filter #(and (= need (:need %))
                                           (= bin (:bin %)))
                                     (:entries schema)))))]
    (is (= (idx :z 1)
           (gr/encode-outcome schema {:z 0.1 :a 0.1} #{}))
        "equal magnitude deltas resolve by schema need order, not keyword sort")
    (is (= (idx :z -1)
           (gr/encode-outcome schema {:z -0.2 :a -0.2} #{})))))


(deftest grounding-self-merge-short-circuits
  (let [reg0 (first (gr/ensure-state (gr/make-state-registry {:max-active 4}) :a))
        reg1 (first (gr/ensure-state reg0 :b))
        model (-> (gr/grounded-action-model reg1 {:actions 2 :outcomes 3})
                  (gr/learn-grounded-transition reg1
                    {:state :a :action 0 :next-state :b :outcome 1})
                  first)
        [m1 r1] (gr/merge-states model reg1 :a :a)
        [m2 r2] (gr/merge-states model reg1 :b :b)]
    (is (= model m1) "self-merge leaves model counts unchanged")
    (is (= reg1 r1) "self-merge neither archives nor mutates survivor registry")
    (is (= 0 (gr/state-index r1 :a)))
    (is (= 1 (gr/state-index r1 :b)))
    (is (not (contains? (:archived r1) :a)))
    (is (identical? model m1))
    (is (identical? reg1 r1))
    (is (= model m2))
    (is (= reg1 r2))
    (is (not (contains? (:archived r2) :b)))))


(deftest ensure-state-with-capacity-merges-and-reuses-slots
  (let [reg0 (first (gr/ensure-state
                     (first (gr/ensure-state
                             (gr/make-state-registry {:max-active 2}) :s0)) :s1))
        action (assoc (gr/grounded-action-model reg0 {:actions 1 :outcomes 2})
                      :transition-counts [3.0 4.0 1.0 2.0]
                      :outcome-counts [3.0 4.0 1.0 2.0])
        emission (em/make-model
                  {:width 2 :states {0 {:n 4.0 :counts {0 4.0}}
                                     1 {:n 6.0 :counts {1 6.0}}}})
        inference (im/make-model
                   {:sizes [2 2] :log-G [[[0.0 0.0] [0.0 0.0]]]
                    :coupling-counts [{[0 0] 1.0 [0 1] 2.0
                                       [1 0] 3.0 [1 1] 4.0}]})
        discovery (sd/make-state)
        initial {:registry reg0 :action-model action :emission emission
                 :inference-model inference :state-discovery discovery}
        result (loop [n 2 current initial]
                 (if (> n 21)
                   current
                   (let [next-id (keyword (str "s" n))
                         merged (gr/ensure-state-with-capacity current next-id)]
                     (is (= 1 (:index merged)))
                     (is (= 2 (get-in merged [:registry :next-index])))
                     (is (= 2 (count (get-in merged [:registry :active]))))
                     (is (= 10.0 (reduce + 0.0 (vals (get-in merged [:action-model :transition-counts])))))
                     (is (= 10.0 (get-in merged [:emission :states 0 :n])))
                     (is (= 10.0 (get-in merged [:inference-model
                                                :coupling-counts 0 [0 0]])))
                     (recur (inc n) merged))))]
    (is (= #{:s0 :s21} (set (get-in result [:registry :active]))))
    (is (empty? (get-in result [:registry :free-indices])))))

(deftest ensure-state-with-capacity-preserves-available-slots-and-existing-ids
  (let [reg0 (gr/make-state-registry {:max-active 2})
        initial {:registry reg0 :action-model {:transition-counts [4.0]}
                 :custom-evidence {:keep true}}
        allocated (gr/ensure-state-with-capacity initial :a)
        existing (gr/ensure-state-with-capacity allocated :a)]
    (is (= 0 (:index allocated)))
    (is (= [:a] (get-in allocated [:registry :active])))
    (is (= {:keep true} (:custom-evidence allocated)))
    (is (= 0 (:index existing)))
    (is (= allocated existing))
    (is (not (:cache-invalidated existing)))))

(deftest what-happened-once-is-kept-if-it-matters
  (let [schema (gr/make-outcome-schema [{:id :health :setpoint 1.0}] [] {:factored? true})
        start {:registry (gr/make-state-registry {:max-active 16})
               :action-model (belief/make-action-model
                              {:actions 2 :states 16 :outcome-schema schema :prior 1.0 :forget 1.0
                               :active-state-indices []})
               :inference-model (im/make-model {:sizes [16 1] :G [(vec (repeat 1 (vec (repeat 16 1.0))))]})}
        visit (fn [cur s action outcome to]
                (let [room #(gr/ensure-state-with-capacity (assoc %1 :protected-ids #{s to}) %2)
                      cur (-> cur (room s) (room to))
                      at #(gr/state-index (:registry cur) %)]
                  (update cur :action-model belief/action-model-update
                          action (at s) (at to) {:need/health outcome})))
        after (fn [outcome]
                (reduce (fn [cur i] (visit cur [:hall (mod i 40)] (mod i 2) 1 [:hall (mod (inc i) 40)]))
                        (visit start :once 0 outcome [:hall 0])
                        (range 1000)))]
    (doseq [[label outcome kept?] [["health was found" 2 true] ["health was lost" 0 true]
                                   ["nothing happened" 1 false]]]
      (is (= kept? (some? (gr/state-index (:registry (after outcome)) :once))) label))))

(deftest ensure-state-with-capacity-prefers-nearest-embedding
  (let [reg0 (gr/make-state-registry
              {:max-active 3 :embeddings {:a [0.0 0.0] :b [1.0 0.0]}})
        registry (reduce (fn [reg id] (first (gr/ensure-state reg id)))
                         reg0 [:a :b :c])
        action (gr/grounded-action-model registry {:actions 1 :outcomes 2})
        inference (im/make-model {:sizes [3 1] :G [[[1.0 1.0 1.0]]]})
        result (gr/ensure-state-with-capacity
                {:registry registry :action-model action :inference-model inference} :new)]
    (is (= :a (:retired-id result)))
    (is (= :b (:survivor-id result)))
    (is (= 0 (:index result)))
    (is (= #{:b :c :new} (set (get-in result [:registry :active]))))))

(deftest ensure-state-with-capacity-uses-transition-connectivity-without-embeddings
  (let [registry (reduce (fn [reg id] (first (gr/ensure-state reg id)))
                         (gr/make-state-registry {:max-active 3})
                         [:a :b :c])
        counts (assoc (vec (repeat 27 0.0))
                      1 1.0
                      3 2.0 4 2.0 5 2.0
                      7 10.0 8 10.0)
        action (assoc (gr/grounded-action-model registry {:actions 1 :outcomes 2})
                      :transition-counts counts)
        inference (im/make-model {:sizes [3 1] :G [[[1.0 1.0 1.0]]]})
        result (gr/ensure-state-with-capacity
                {:registry registry :action-model action :inference-model inference} :new)]
    (is (= :a (:retired-id result)))
    (is (= :b (:survivor-id result))
        "learned connectivity takes precedence over unrelated high evidence")
    (is (= 0 (:index result)))))

(deftest capacity-level0-merges-recompute-parent-remapping
  (let [registry (first (gr/ensure-state
                         (first (gr/ensure-state
                                 (gr/make-state-registry {:max-active 2}) :a)) :b))
        action (assoc (gr/grounded-action-model registry {:actions 1 :outcomes 2})
                      :transition-counts [1.0 2.0 3.0 4.0])
        inference (im/make-model
                   {:sizes [2 2] :log-G [[[0.0 0.0] [0.0 0.0]]]
                    :coupling-counts [{[0 0] 1.0 [0 1] 2.0
                                       [1 0] 3.0 [1 1] 4.0}]})
        initial {:registry registry :action-model action :inference-model inference}
        first-merge (gr/ensure-state-with-capacity
                     (assoc initial :merge-level 0 :protected-ids #{:b}) :c)
        second-merge (gr/ensure-state-with-capacity
                      (assoc first-merge :merge-level 0 :protected-ids #{:c}) :d)
        counts (get-in second-merge [:inference-model :coupling-counts 0])]
    (is (= :a (:retired-id first-merge)))
    (is (= :b (:retired-id second-merge)))
    (is (= :c (:survivor-id second-merge)))
    (is (= 3.0 (get counts [0 0])))
    (is (= 7.0 (get counts [1 0])))
    (is (nil? (get counts [0 1])))
    (is (nil? (get counts [1 1])))))

(deftest ensure-state-with-capacity-rejects-a-merge-without-a-survivor
  (let [registry (first (gr/ensure-state (gr/make-state-registry {:max-active 1}) :only))]
    (is (thrown-with-msg?
         Exception #"active state capacity exhausted"
         (gr/ensure-state-with-capacity {:registry registry} :new)))
    (is (= [:only] (:active registry))
        "a failed allocation leaves the input registry unchanged")))

(deftest merge-and-recycle-is-atomic-beyond-capacity
  (let [reg0 (first (gr/ensure-state
                     (first (gr/ensure-state
                             (gr/make-state-registry {:max-active 2}) :s0)) :s1))
        action (assoc (gr/grounded-action-model reg0 {:actions 1 :outcomes 2})
                      :transition-counts [1.0 2.0 3.0 4.0]
                      :outcome-counts [1.0 2.0 3.0 4.0])
        action (belief/with-prepared-cache action {:stale true})
        emission (em/make-model
                  {:width 2 :states {0 {:n 4.0 :counts {0 4.0}}
                                     1 {:n 6.0 :counts {1 6.0}}}})
        inference (im/make-model
                   {:sizes [2 2] :log-G [[[0.0 0.0] [0.0 0.0]]]
                    :coupling-counts [{[0 0] 1.0 [0 1] 2.0
                                       [1 0] 3.0 [1 1] 4.0}]})
        discovery (assoc (sd/make-state)
                         :aliases {:s0 {:context-bits [0] :contexts #{[0]}
                                        :error-streak 1 :stable-count 1}
                                   :s1 {:context-bits [1] :contexts #{[1]}
                                        :error-streak 1 :stable-count 1}})
        initial {:registry reg0 :action-model action :emission emission
                 :inference-model inference :state-discovery discovery}
        result (loop [n 1 current initial]
                 (if (> n 20)
                   current
                   (let [retired (keyword (str "s" n))
                         next-id (keyword (str "s" (inc n)))
                         merged (gr/merge-and-recycle
                                 (assoc current :survivor-id :s0 :retired-id retired))
                         [registry idx] (gr/ensure-state (:registry merged) next-id)]
                     (is (= 1 idx) (str "cycle " n " reuses the retired slot"))
                     (is (= 2 (:next-index registry)))
                     (is (nil? (gr/state-index registry retired)))
                     (is (nil? (get-in merged [:state-discovery :aliases retired])))
                     (is (= 2 (count (:active registry))))
                     (is (= 10.0 (reduce + 0.0 (vals (:transition-counts (:action-model merged))))))
                     (is (= 10.0 (get-in merged [:emission :states 0 :n])))
                     (is (not (contains? (get-in merged [:emission :states]) 1)))
                     (is (= 10.0 (get-in merged [:inference-model
                                                :coupling-counts 0 [0 0]])))
                     (is (nil? @(belief/prepared-cache-holder
                                 (:action-model merged))))
                     (recur (inc n)
                            (assoc merged :registry registry
                                   :action-model
                                   (gr/sync-action-model-indices
                                    (:action-model merged) registry))))))]
    (is (= #{:s0 :s21} (set (get-in result [:registry :active]))))
    (is (= [0.0 0.0]
           (mapv #(get-in result [:action-model :transition-counts %] 0.0) [2 3])))
    (is (= [0.0 0.0]
           (subvec (vec (get-in result [:action-model :outcome-counts])) 2 4))
        "reused slots contain no retired evidence")
    (is (= #{:s0} (set (keys (get-in result [:state-discovery :aliases])))))
    (is (= (:inference-model result)
           (im/restore (im/snapshot (:inference-model result)))))
    (is (= (:emission result) (em/restore (em/snapshot (:emission result)))))
    (is (= (:registry result) (edn/read-string (pr-str (:registry result)))))
    (is (= (efe/select-action (:action-model result)
                              {:state 0 :preferences [0.0 0.0]
                               :horizon 2 :selection-mode :argmax})
           (efe/select-action (:action-model result)
                              {:state 0 :preferences [0.0 0.0]
                               :horizon 2 :selection-mode :argmax})))
    (is (true? (:cache-invalidated result)))))

(deftest states-are-merged-and-slots-reused-without-an-inference-model
  (let [registry (reduce #(first (gr/ensure-state %1 %2))
                         (gr/make-state-registry {:max-active 2}) [:a :b])
        bare {:registry registry
              :action-model (assoc (gr/grounded-action-model
                                    registry {:actions 1 :outcomes 2})
                                   :transition-counts [1.0 2.0 3.0 4.0]
                                   :outcome-counts [1.0 2.0 3.0 4.0])}
        inference (im/make-model {:sizes [2 1] :G [[[1.0 1.0]]]
                                  :coupling-counts [{[0 0] 3.0 [0 1] 2.0}]})
        others #(dissoc % :inference-model :parent-map)]
    (doseq [[label merge-in]
            {"merge-and-recycle" #(gr/merge-and-recycle
                                   (assoc % :survivor-id :a :retired-id :b))
             "fold-state" #(gr/fold-state (assoc % :merge-level 0) :a :b)
             "ensure-state-with-capacity" #(gr/ensure-state-with-capacity
                                            (assoc % :protected-ids #{:a}) :c)}
            :let [with-inference (merge-in (assoc bare :inference-model inference))]]
      (testing label
        (is (= {[0 0] 5.0} (get-in with-inference
                                   [:inference-model :coupling-counts 0])))
        (is (= (others with-inference) (others (merge-in bare)))
            "all else is merged as it is with one")
        (is (= (assoc (merge-in bare) :inference-model nil)
               (merge-in (assoc bare :inference-model nil)))
            "nil stays nil")
        (is (not-any? (partial contains? (merge-in bare))
                      [:inference-model :emission :state-discovery])
            "and no model is made up")))))

(deftest merged-coupling-uses-the-prior-its-model-was-built-with
  ;; The two children of one parent become one, with 3 + 2 = 5 counts. With a
  ;; prior of 3 for each of 2 columns that is (3 + 5) / (2 * 3 + 5) = 8 / 11
  ;; for the survivor and 3 / 11 for the slot that is free now.
  (let [registry (reduce #(first (gr/ensure-state %1 %2))
                         (gr/make-state-registry {:max-active 2}) [:a :b])
        merged (:inference-model
                (gr/merge-and-recycle
                 {:registry registry :survivor-id :a :retired-id :b
                  :action-model (gr/grounded-action-model
                                 registry {:actions 1 :outcomes 2})
                  :inference-model (im/make-model
                                    {:sizes [2 1] :G [[[1.0 1.0]]]
                                     :coupling-prior 3.0
                                     :coupling-counts [{[0 0] 3.0 [0 1] 2.0}]})}))]
    (is (every? #(< (Math/abs (double %)) 1e-12)
                (map - (map #(Math/exp %) (get-in merged [:log-G 0 0]))
                     [(/ 8.0 11.0) (/ 3.0 11.0)])))
    (is (= 3.0 (:coupling-prior merged)) "for the next one too")
    (is (= merged (im/restore (edn/read-string (pr-str (im/snapshot merged))))))))

(deftest redirects-follow-chained-merges-and-stay-bounded
  (let [model (belief/make-action-model {:actions 1 :states 3 :outcomes 2
                                         :prior 1.0 :forget 1.0})
        [r1 _] (gr/ensure-state (gr/make-state-registry {:max-active 3}) :a)
        [r2 _] (gr/ensure-state r1 :b)
        [r3 _] (gr/ensure-state r2 :c)
        [m1 r4] (gr/merge-states model r3 :b :a)
        [_ r5] (gr/merge-states m1 r4 :c :b)]
    (is (= :a (gr/canonical-id r3 :a)))
    (is (= :b (gr/canonical-id r4 :a)))
    (is (= [:c :c :c] (map #(gr/canonical-id r5 %) [:a :b :c])))
    (is (= :unknown (gr/canonical-id r5 :unknown)))
    (is (= #{:a :b} (set (gr/folded-ids r5 :c))))
    (is (= [] (gr/folded-ids r5 :unknown)))
    (let [[_ reg] (reduce (fn [[m reg] n]
                            (let [[reg _] (gr/ensure-state reg n)]
                              (gr/merge-states m reg :c n)))
                          [m1 r5] (range 500))]
      (is (= (* 64 3) (count (:redirects reg)) (count (:redirect-order reg)))))))

(deftest outcomes-are-worth-what-they-really-change
  (let [needs [{:id :energy :setpoint 1.0 :range [0.9 1.0] :weight 1.0 :exponent 2.0}]
        schema (gr/make-outcome-schema needs [] {:factored? true :threshold 0.05})
        sizes (reduce #(gr/observe-outcome-sizes %1 schema %2) nil
                      [{:energy 0.5} {:energy 0.3} {:energy -0.4} {:energy 0.0}])
        gap (fn [opts]
              (let [[loss _ gain] (:need/energy
                                   (gr/log-preferences
                                    (gr/preferences-from-needs
                                     schema needs {:energy 0.5} opts)))]
                (- gain loss)))]
    (is (= 2 (get-in sizes [:energy 1 :n])))
    (is (< (Math/abs (- 0.4 (get-in sizes [:energy 1 :mean]))) 1e-9))
    ;; drive falls from 0.4^2 to 0 on a gain, rises to 0.8^2 on a loss
    (is (< (Math/abs (- 0.64 (gap {:outcome-sizes sizes}))) 1e-9))
    (is (< (gap {}) 0.02) "unseen sizes fall back to one threshold step")))
