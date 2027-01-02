(ns holon.agent.habitual-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arb]
            [holon.agent.consolidation :as consolidation]
            [holon.agent.habitual :as habitual]
            [holon.agent.q :as q]
            [holon.sdr :as sdr]
            [holon.sensorimotor :as sm]
            [holon.agent.efe :as efe]
            [holon.agent.decision :as decision]
            [holon.region.belief :as belief]))

(deftest habitual-actor-critic-proposes-learns-and-checkpoints
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 16
                                    :alpha 0.2 :eta 0.2 :gamma 0.9})
        p0 (habitual/propose h0 (long-array [1 3]))
        h1 (reduce (fn [h _] (habitual/learn h [1 3] 0 1.0 [] true))
                   h0 (range 5))
        p1 (habitual/propose h1 [1 3])
        h2 (reduce (fn [h _] (habitual/learn h [1 3] 1 0.2 [] true))
                   h0 (range 2))
        p2 (habitual/propose h2 [1 3])]
    (is (= 0 (:action p0)) "ties propose the lowest action")
    (is (= {0 0.0 1 0.0} (:scores p0)))
    (is (< (Math/abs (- 1.0 (reduce + (vals (:probs p0))))) 1e-9))
    (is (= 0 (:action p1)))
    (is (> (get-in p1 [:scores 0]) (get-in p1 [:scores 1])))
    (is (= 1 (:action p2)))
    (is (= 5 (:step h1)))
    (is (= 2 (long (:step h2))))
    (is (= h1 (edn/read-string (pr-str h1)))
        "habitual state is EDN-safe with no hidden arrays")
    (is (= (habitual/propose h1 [1 3]) p1)
        "proposal is deterministic and read-only")))

(deftest habitual-learn-bootstraps-and-validates
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 8 :gamma 0.5
                                    :alpha 0.5 :eta 0.5})
        p1 (habitual/learn h0 [0 1] 0 1.0 [2] false)
        p2 (habitual/learn p1 [2] 0 1.0 [] true)]
    (is (number? (:last-v-delta p1)))
    (is (number? (:last-q-delta p1)))
    (is (not= (:weights p1) (:weights p2))
        "terminal update with zero bootstrap still updates only observed action features")
    (is (= 0 (long (:step h0))))
    (is (thrown? Exception (habitual/make-habitual {:actions 0 :n-inputs 4})))
    (is (thrown? Exception (habitual/make-habitual {:actions 2 :n-inputs 0})))
    (is (thrown? Exception (habitual/make-habitual {:actions 2 :n-inputs 4 :gamma 2.0})))
    (is (thrown? Exception (habitual/learn h0 [9] 0 1.0 [] true)))
    (is (thrown? Exception (habitual/learn h0 [0] 2 1.0 [] true)))
    (is (thrown? Exception (habitual/learn h0 [0] 0 Double/NaN [] true)))))

(deftest habitual-sparse-state-rejects-non-integer-indices
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 4})]
    (is (thrown? Exception
                 (habitual/restore (assoc h0 :weights {0.5 {0 1.0}}))))
    (is (thrown? Exception
                 (habitual/restore (assoc h0 :weights {0 {0.5 1.0}}))))
    (is (thrown? Exception
                 (habitual/validate (assoc h0 :traces {0.5 {0 1.0}}))))))

(deftest joint-sdr-composes-block-descriptors
  (let [desc (sm/feature-space-descriptor
              [{:id :htm :width 4 :modality :htm}
               {:id :region :width 4 :modality :region}
               {:id :drive :width 2 :kind :scalar :modality :drive}])
        s (habitual/joint-sdr desc {:htm [3 1] :region [0 2] :drive [1]})]
    (is (= [1 3 4 6 9] (vec s)))
    (is (= (vec (sdr/sdr [1 3 4 6 9])) (vec s)))
    (is (thrown? Exception (habitual/joint-sdr desc {:htm [4]})))
    (is (thrown? Exception (habitual/joint-sdr desc {:nope [0]})))
    (is (thrown? Exception (habitual/joint-sdr desc {:drive [2]})))))

(deftest habitual-arbiter-proposal
  (let [a0 (reduce arb/add-candidate
                   (arb/make-arbiter {:feature-width 6 :prior-var 0.04
                                      :sigma2 0.02 :forget 1.0
                                      :explore :greedy :tau 1.0})
                   [0 1])
        [a1 p1] (habitual/arbiter-proposal a0 {0 [0 1] 1 [2 3]})
        a2 (arb/observe a1 1 [2 3] 1.0)
        [_ p2] (habitual/arbiter-proposal a2 {0 [0 1] 1 [2 3]})]
    (is (= 0.04 (:prior-var p1)) "arbiter proposal preserves its custom prior variance")
    (is (= 0 (:action p1)))
    (is (= 1 (:action p2)))
    (is (number? (get-in p1 [:means 0])))
    (is (thrown? Exception
                 (habitual/arbiter-proposal
                  (arb/add-candidate (arb/make-arbiter {:feature-width 4}) :a)
                  {:a [0]})))))

(deftest habitual-trace-delayed-credit-and-bounds
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 4
                                    :alpha 0.5 :eta 0.5 :gamma 0.9
                                    :lambda 0.9 :trace-cap 4})
        h1 (habitual/learn h0 [0] 0 0.0 [1] false)
        h2 (habitual/learn h1 [1] 1 0.0 [2] false)
        h3 (habitual/learn h2 [2] 1 1.0 [] true)]
    (is (> (double (get-in h3 [:weights 0 0] 0.0)) 0.0)
        "terminal reward propagates through eligibility traces to frame-0 action")
    (is (> (double (get-in h3 [:weights 1 1] 0.0)) 0.0))
    (is (<= (reduce + 0 (map count (vals (:traces h3)))) 4)
        "trace storage stays bounded by trace-cap")
    (is (every? (fn [[_ row]] (every? #(> (Math/abs (double %)) 1.0e-8) (vals row)))
                (:traces h3))
        "traces are pruned below trace-prune")
    (is (= h3 (clojure.edn/read-string (pr-str h3)))
        "trace learner state is EDN-safe"))
  (testing "habitual proposals leave exploration to the unified posterior sampler"
    (let [h (habitual/make-habitual {:actions 3 :n-inputs 4 :epsilon 1.0
                                     :seed 9})
          [h' p1] (let [p (habitual/propose h [0] {:explore? true})]
                    [(assoc h :rng-state (:rng-state p)) p])
          p2 (habitual/propose h' [0] {:explore? true})]
      (is (false? (:explored? p1)))
      (is (= (:rng-state p1) (:rng-state p2)))
      (is (not (contains? h :epsilon))))))

(deftest multi-group-action-space-decision
  (let [as (sm/action-space [{:id :move :actions 2} {:id :act :actions 3}])
        m (belief/make-action-model
           {:actions 6 :states 1 :outcomes 2 :prior 1.0 :forget 1.0})
        m (reduce (fn [m _]
                    (-> m
                        (belief/action-model-update 4 0 0 1)
                        (belief/action-model-update 4 0 0 1)))
                  m (range 3))
        sel (efe/select-action
             m {:state 0 :preferences [0.0 2.0] :horizon 2 :action-space as})
        acts (:action-vector sel)
        combined (decision/combine-proposals
                  sel {:planning-uncertainty 0.9
                       :log-efe-precision 10.0
                       :action-space as})]
    (is (= 6 (sm/joint-action-count as)))
    (is (= 2 (count acts)))
    (is (= (sm/decode-joint-action as (:chosen sel)) acts))
    (is (= acts (sm/decode-action-sdr as (:action-sdr sel))))
    (is (= 4 (:chosen sel)))
    (is (= acts (:action-vector combined)))
    (is (= acts (sm/decode-action-sdr as (:action-sdr combined))))
    (is (thrown? Exception (sm/decode-joint-action as 6)))))


(deftest habitual-next-max-terminal-traces-and-watkins-cut
  (let [base (habitual/make-habitual {:actions 2 :n-inputs 4 :gamma 0.5
                                      :eta 0.5 :lambda 0.9 :alpha 0.5})
        seeded (assoc base :weights {0 {2 1.0}})
        with-bootstrap (habitual/learn seeded [0] 0 0.0 [2] false)
        without-bootstrap (habitual/learn seeded [0] 0 0.0 [] false)
        h1 (habitual/learn base [0] 0 0.0 [1] false)
        terminal (habitual/learn h1 [1] 1 1.0 [] true)
        cut-h (assoc base :weights {0 {0 0.0} 1 {0 1.0}}
                     :traces {0 {0 1.0} 1 {1 1.0}})
        off-policy (habitual/learn cut-h [0] 0 0.0 [0] false
                                      {:trace-cut-mode :watkins})
        tied-h (assoc base :weights {0 {0 1.0} 1 {0 1.0}}
                      :traces {0 {0 1.0} 1 {1 1.0}})
        tied (habitual/learn tied-h [0] 0 0.0 [0] false)]
    (is (> (double (get-in with-bootstrap [:weights 0 0] 0.0))
           (double (get-in without-bootstrap [:weights 0 0] 0.0)))
        "nonzero next-max bootstraps the deferred TD target")
    (is (> (double (get-in terminal [:weights 0 0] 0.0)) 0.0)
        "terminal update still applies learned credit")
    (is (= {} (:traces terminal))
        "done? clears eligibility traces at episode boundary")
    (is (= {0 {0 1.0}} (:traces off-policy))
        "strictly suboptimal chosen action cuts all prior traces before adding itself")
    (is (contains? (:traces tied) 1)
        "tied greedy actions do not cut traces")
    (is (= terminal (edn/read-string (pr-str terminal))))))


(deftest habitual-sparse-learn-exact-updates-and-trace-cap
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 2 :gamma 0.5
                                    :lambda 0.5 :eta 1.0})
        s1 (habitual/learn h0 [0] 0 1.0 [1] false)
        s2 (habitual/learn s1 [1] 1 0.0 [0] false)
        cap-h (habitual/make-habitual {:actions 1 :n-inputs 3 :gamma 0.5
                                       :lambda 0.5 :eta 0.1
                                       :trace-cap 2 :trace-prune 0.0})
        c1 (habitual/learn cap-h [0] 0 0.0 [0] false)
        c2 (habitual/learn c1 [1] 0 0.0 [0] false)
        c3 (habitual/learn c2 [2] 0 0.0 [0] false)
        prune-h (assoc cap-h :trace-prune 0.5)
        p1 (habitual/learn prune-h [0] 0 0.0 [0] false)
        p2 (habitual/learn p1 [1] 0 0.0 [0] false)
        p3 (habitual/learn p2 [2] 0 0.0 [0] false)]
    (is (= {0 {0 1.0}} (:traces s1)))
    (is (= {0 {0 1.0}} (:weights s1)))
    (is (< (Math/abs (- 0.5 (double (:last-td s2)))) 1e-12))
    (is (= {0 {0 1.125} 1 {1 0.5}} (:weights s2))
        "sparse Watkins update matches dense reference arithmetic")
    (is (= {0 {0 0.25} 1 {1 1.0}} (:traces s2)))
    (is (= {0 {1 0.25 2 1.0}} (:traces c3))
        "trace-cap keeps largest |trace| entries and drops oldest weak trace")
    (is (= {0 {2 1.0}} (:traces p3))
        "trace-prune drops entries at or below prune threshold")))

(deftest habitual-learn-avoids-dense-conversion-and-materialization
  (let [h0 (habitual/make-habitual {:actions 8 :n-inputs 8192 :gamma 0.9
                                    :lambda 0.9 :eta 0.05})
        boom (fn [& _] (throw (ex-info "dense conversion called" {})))
        learned (with-redefs [q/update-group-sparse! boom
                              q/trace-map->table boom
                              q/table->trace-map boom]
                  (reduce (fn [h i]
                            (habitual/learn h [(mod i 8192) (mod (+ i 17) 8192)]
                                             (mod i 8) 0.1 [] false))
                          h0 (range 20)))
        large (habitual/learn h0 (vec (range 0 8192 128)) 3 1.0 [] false)
        arr? (fn [x] (or (instance? (Class/forName "[D") x)
                         (instance? (Class/forName "[J") x)))]
    (is (= 20 (long (:step learned))))
    (let [p (habitual/propose learned [0 17])]
      (is (<= 0 (long (:action p)) 7))
      (is (= p (habitual/propose learned [0 17]))))
    (is (< (count (or (:weights learned) {})) 16)
        "sparse weights stay small rather than materializing actions*n-inputs entries")
    (is (not-any? arr? (tree-seq coll? seq learned))
        "habitual state remains EDN-safe maps/vectors with no hidden primitive arrays")
    (is (= learned (edn/read-string (pr-str learned))))
    (is (= 1 (long (:step large))))
    (is (seq (:traces large)))))

(deftest habitual-sparse-learn-perf-hook
  (let [h0 (habitual/make-habitual {:actions 8 :n-inputs 8192 :gamma 0.9
                                    :lambda 0.9 :eta 0.05})
        n 100
        t0 (System/nanoTime)
        h (reduce (fn [h i]
                    (habitual/learn h [(mod i 8192) (mod (+ i 31) 8192)]
                                    (mod i 8) 0.0 [] false))
                  h0 (range n))
        ms (/ (- (System/nanoTime) t0) 1.0e6 (double n))]
    (is (= n (long (:step h))))
    (println (format "habitual sparse learn: %.4f ms/step (n=8192, actions=8)" ms))
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< ms 5.0)
          (str "sparse habitual learn should stay under 5ms/step, was " ms))
      (let [big-weights (into {}
                              (for [a (range 8)]
                                [a (into {} (for [f (range 8192)]
                                              [f 0.001]))]))
            big-h (assoc h0 :weights big-weights)
            t1 (System/nanoTime)
            big (reduce (fn [h i]
                          (habitual/learn h [(mod i 8192)] 0 0.1 [] false))
                        big-h (range 20))
            big-ms (/ (- (System/nanoTime) t1) 1.0e6 20.0)]
        (is (= 20 (long (:step big))))
        (is (identical? (get big-weights 1) (get (:weights big) 1))
            "incremental update does not copy untouched action rows")
        (is (< big-ms 2.0)
            (str "incremental learn should not scan 65k weights; was "
                 big-ms " ms/step"))))))


(deftest habitual-all-negative-q-preserves-traces-and-true-next-max
  (let [base (habitual/make-habitual {:actions 2 :n-inputs 2 :gamma 0.5
                                      :lambda 1.0 :eta 0.5})
        greedy (assoc base
                      :weights {0 {0 -1.0} 1 {0 -2.0}}
                      :traces {0 {1 0.5} 1 {0 0.25}})
        g1 (habitual/learn greedy [0] 0 0.0 [] false)
        tied (assoc base
                    :weights {0 {0 -1.0} 1 {0 -1.0}}
                    :traces {0 {1 0.5} 1 {0 0.25}})
        t1 (habitual/learn tied [0] 1 0.0 [] false)
        subopt (assoc base
                      :weights {0 {0 -1.0} 1 {0 -2.0}}
                      :traces {0 {0 0.75} 1 {0 0.25}})
        s1 (habitual/learn subopt [0] 1 0.0 [] false
                            {:trace-cut-mode :watkins})
        td-h (assoc base
                    :weights {0 {0 -2.0} 1 {0 -1.0}})
        td1 (habitual/learn td-h [0] 0 0.0 [0] false)]
    (is (contains? (:traces g1) 1)
        "all-negative greedy selection does not cut existing traces")
    (is (contains? (:traces t1) 0)
        "tied all-negative actions do not cut traces")
    (is (not (contains? (:traces s1) 0))
        "strictly suboptimal all-negative selection cuts other-action traces")
    (is (contains? (:traces s1) 1))
    (is (< (Math/abs (- 1.5 (double (:last-td td1)))) 1e-12)
        "TD next-max uses true max negative Q, not zero floor")))


(deftest habitual-validate-snapshot-restore-boundaries
  (let [h (habitual/learn (habitual/make-habitual {:actions 2 :n-inputs 4})
                          [0] 0 1.0 [] true)
        snap (habitual/snapshot h)]
    (is (= h snap))
    (is (= h (habitual/restore snap)))
    (is (= snap (edn/read-string (pr-str snap))))
    (is (thrown? Exception
                 (habitual/restore (assoc snap :weights {0.5 {0 1.0}}))))
    (is (thrown? Exception
                 (habitual/restore (assoc snap :weights {0 {0.5 1.0}}))))
    (is (thrown? Exception (habitual/restore (assoc snap :traces "bad"))))
    (is (thrown? Exception (habitual/restore (assoc snap :weights "bad"))))
    (is (thrown? Exception
                 (habitual/restore (assoc snap :choice-weights {0 {0.5 1.0}}))))
    (is (= h (habitual/restore (dissoc snap :choice-weights))) "as older code left it")
    (is (thrown? Exception (habitual/restore (assoc snap :actions 0))))
    (is (thrown? Exception (habitual/restore (assoc snap :schema-version 99))))
    (is (thrown? Exception
                 (habitual/snapshot (assoc h :weights {0.5 {0 1.0}}))))))

(deftest habitual-incremental-learn-preserves-untouched-weights
  (let [base (habitual/make-habitual {:actions 3 :n-inputs 4 :gamma 0.5
                                      :lambda 0.5 :eta 0.5
                                      :trace-cap 16 :trace-prune 0.0})
        seeded (assoc base
                      :weights {0 {0 1.0 1 0.5 2 1.0e-16}
                                2 {3 7.0}}
                      :traces {})
        learned (habitual/learn seeded [1] 1 0.0 [1] false)
        w0 (get (:weights seeded) 0)
        w2 (get (:weights seeded) 2)
        zero-base (assoc base :eta 1.0)
        zeroed (habitual/learn
                (assoc zero-base :weights {0 {0 1.0 1 2.0}} :traces {})
                [0] 0 0.0 [] true)
        emptied (habitual/learn
                 (assoc zero-base :weights {0 {0 1.0} 1 {2 3.0}} :traces {})
                 [0] 0 0.0 [] true)]
    (is (= {0 {0 1.0 1 0.5 2 1.0e-16}
            1 {1 0.125}
            2 {3 7.0}}
           (:weights learned))
        "only traced action/feature entries update; untouched tiny sentinel stays")
    (is (identical? w0 (get (:weights learned) 0))
        "untouched action weight row is shared, not rebuilt")
    (is (identical? w2 (get (:weights learned) 2)))
    (is (= {1 {1 1.0}} (:traces learned)))
    (is (= {0 {1 2.0}} (:weights zeroed))
        "touched zero weight is pruned inline while sibling stays")
    (is (= {1 {2 3.0}} (:weights emptied))
        "emptied touched action row is removed")
    (is (= learned (habitual/restore (habitual/snapshot learned))))))


(deftest what-is-learned-does-not-depend-on-how-many-features-a-place-has
  (let [values (fn [from to]
                 (let [here (vec (range from)) there (vec (range 1000 (+ 1000 to)))
                       walk (fn [m]
                              (-> m
                                  (habitual/learn here 0 0.0 there false)
                                  (habitual/learn there 0 0.4 [] true)))]
                   (for [m (take 60 (rest (iterate walk (habitual/make-habitual
                                                         {:actions 2 :n-inputs 2000 :eta 0.2}))))
                         place [here there]]
                     (first (habitual/action-values m place)))))
        near? (fn [xs ys] (every? #(< (Math/abs (double %)) 1.0e-9) (map - xs ys)))]
    (is (near? (values 45 45) (values 325 45)) "a place of many features before one of few")
    (is (near? (values 45 45) (values 45 325)) "and the other way round")
    (is (every? #(<= 0.0 % 0.4) (values 325 45)) "nothing is worth more than what is gained")))

(deftest what-gains-nothing-is-not-valued-more-and-more
  ;; the cells of a place are all active if it comes as a surprise, and one in
  ;; each column if it was predicted
  (let [surprise (vec (range 320)) predicted (vec (range 0 320 8))
        round (fn [m]
                (-> m
                    (habitual/learn surprise 0 0.0 predicted false)
                    (habitual/learn predicted 1 0.0 surprise false)))
        start (habitual/learn (habitual/make-habitual {:actions 2 :n-inputs 320 :eta 0.2})
                              surprise 0 0.4 [] true)
        values (fn [m] (mapcat #(habitual/action-values m %) [surprise predicted]))
        most (apply max (values start))]
    (doseq [[n m] (map-indexed vector (take 40 (iterate round start)))]
      (is (every? #(<= (Math/abs (double %)) (+ most 1.0e-9)) (values m)) (str "round " n)))))

(deftest a-trace-that-adds-up-makes-nothing-from-nothing-either
  (let [surprise (vec (range 320))
        places (into [surprise] (map #(vec (range % 320 8))) (range 8))
        start (habitual/learn (habitual/make-habitual
                               {:actions 2 :n-inputs 320 :eta 0.2
                                :trace-update-mode :accumulate :trace-max nil})
                              surprise 0 0.4 [] true)
        most (fn [h] (apply max (map #(Math/abs (double (first (habitual/action-values h %))))
                                     places)))
        end (reduce (fn [h [from to]] (habitual/learn h from 0 0.0 to false))
                    start (take 90 (partition 2 1 (cycle places))))]
    (is (< (most end) (most start)))))

(deftest how-long-a-place-counts-does-not-depend-on-how-many-features-it-has
  (let [wide (vec (range 200)) narrow [900] after [901]
        start (fn [opts] (habitual/make-habitual
                          (merge {:actions 2 :n-inputs 1000 :eta 0.5} opts)))
        pass (fn [h place] (habitual/learn h place 0 0.0 after false))
        gain (fn [h place]
               (first (habitual/action-values (habitual/learn h after 0 1.0 [] true) place)))]
    (testing "a trace is dropped when it is old"
      (doseq [place [wide narrow]]
        (is (< (Math/abs (- 0.405 (gain (pass (start {:trace-prune 0.01}) place) place)))
               1.0e-9)
            (str (count place) " features"))))
    (testing "and the oldest goes first if there are too many"
      (let [h (pass (reduce pass (start {:trace-cap 205}) (map vector (range 910 920))) wide)]
        (is (= (into (set wide) (range 915 920)) (set (keys (get-in h [:traces 0])))))))
    (testing "a place in a snapshot of older code, without shares, does not get too much"
      (let [h (habitual/restore (dissoc (habitual/snapshot (pass (start {}) wide))
                                        :trace-shares))]
        (is (< 0.4 (gain h wide) 0.405))))))

(deftest a-habit-learns-by-names-as-it-does-by-indices
  ;; what has no index in the joint SDR, as a place, stands for itself
  (let [here [[:thing 0] [1.0 2.0]] there [[:thing 0] [1.0 3.0]]
        start (habitual/make-habitual {:actions 2 :n-inputs 4 :eta 0.5 :gamma 0.5 :lambda 0.5})
        walk (fn [h a b]
               (-> h
                   (habitual/learn [a] 0 0.0 [b] false)
                   (habitual/learn [b] 1 1.0 [] true)))
        by-index (nth (iterate #(walk % 0 1) start) 3)
        by-name (nth (iterate #(walk % here there) start) 3)
        named {0 here 1 there}]
    (testing "the same is learned"
      (is (= (update-vals (:weights by-index) #(update-keys % named)) (:weights by-name)))
      (is (= (habitual/action-values by-index [1]) (habitual/action-values by-name [there])))
      (is (pos? (double (first (habitual/action-values by-name [here]))))
          "a place gets its share of what comes later"))
    (testing "and of no other place"
      (is (= [0.0 0.0] (habitual/action-values by-name [[[:thing 1] [1.0 2.0]]])
             (habitual/action-values by-name [0]))))
    (testing "both can be learned by in turn"
      (let [mixed (walk start 3 here)]
        (is (= {0 #{3} 1 #{here}} (update-vals (:weights mixed) (comp set keys))))
        (is (= [there] (:phi (habitual/propose mixed [there]))))
        (is (= #{3 here} (set (:phi (habitual/propose mixed [here 3 here])))) "each counts once")))
    (testing "it is kept and taken up again"
      (is (= by-name (habitual/restore (habitual/snapshot by-name)))))
    (testing "what was planned well becomes a habit there"
      (let [selection {:action-probs {0 0.1 1 0.9} :margin 0.8 :uncertainty 0.0}
            distilled (habitual/distill start [here] selection {:rate 0.5})]
        (is (= 1 (:action (habitual/propose distilled [here]))))
        (is (= 0 (:action (habitual/propose distilled [there]))))))
    (testing "the smallest traces go first, whatever they are of"
      (let [h (reduce (fn [h f] (habitual/learn h [f] 0 0.0 [f] false))
                      (assoc start :trace-cap 2 :trace-prune 0.0) [here 2 there])]
        (is (= #{2 there} (set (keys (get-in h [:traces 0])))))))
    (testing "an index is still checked"
      (is (thrown? Exception (habitual/learn start [here 4] 0 1.0 [] true)))
      (is (thrown? Exception (habitual/propose start [-1 here])))
      (is (thrown? Exception (habitual/restore (assoc start :weights {0 {here :much}})))))))

(deftest habitual-trace-cut-modes-preserve-or-soften-off-policy-traces
  (let [base (habitual/make-habitual {:actions 2 :n-inputs 2 :gamma 1.0
                                      :lambda 1.0 :eta 1.0})
        seeded (assoc base :weights {0 {0 0.0} 1 {0 1.0}}
                      :traces {0 {0 1.0} 1 {1 1.0}})
        watkins (habitual/learn seeded [0] 0 0.0 [0] false
                                {:trace-cut-mode :watkins})
        keep (habitual/learn seeded [0] 0 0.0 [0] false
                             {:trace-cut-mode :keep})
        soft (habitual/learn seeded [0] 0 0.0 [0] false
                             {:trace-cut-mode :soft :trace-cut-decay 0.5})
        tied (habitual/learn seeded [0] 0 0.0 [] true
                             {:trace-cut-mode :soft :trace-cut-decay 0.5
                              :cut-traces? false})]
    (is (= {0 {0 1.0}} (:traces watkins)))
    (is (= {0 {0 1.0} 1 {1 1.0}} (:traces keep)))
    (is (= {0 {0 1.0} 1 {1 0.5}} (:traces soft)))
    (is (= {} (:traces tied))
        "mode does not suppress terminal clearing")
    (is (thrown? Exception
                 (habitual/learn seeded [0] 0 0.0 [0] false
                                 {:trace-cut-mode :bogus})))
    (is (thrown? Exception
                 (habitual/learn seeded [0] 0 0.0 [0] false
                                 {:trace-cut-mode :soft :trace-cut-decay 0.0})))))


(deftest what-was-chosen-does-not-change-what-an-action-is-worth
  ;; the first action leads from one place to the other, and there to the food
  (doseq [[domain [porch kitchen]] {"rooms" [:porch :kitchen] "algebra" [3 6]}]
    (testing domain
      (let [start (habitual/make-habitual {:actions 2 :n-inputs 10 :eta 0.2})
            walk #(-> %
                      (habitual/learn [porch] 0 0.0 [kitchen] false)
                      (habitual/learn [kitchen] 0 1.0 [] true))
            chose (fn [h action place]
                    (habitual/distill h [place] {:action-probs {action 0.9 (- 1 action) 0.1} :margin 0.8 :uncertainty 0.0}
                                      {:rate 0.15}))
            fed (nth (iterate walk start) 60)
            sure (nth (iterate #(reduce (fn [h place] (chose h 0 place)) (walk %) [porch kitchen]) start) 60)
            chance (fn [h place] (get-in (habitual/propose h [place]) [:probs 0]))]
        (is (= (:weights fed) (:weights sure)) "that is told by the food alone")
        (is (< (Math/abs (double (:last-td sure))) 0.01) "and is as it was expected in the end")
        (doseq [place [porch kitchen]]
          (is (< 0.5 (chance fed place) (chance sure place)) "both speak for doing it again")
          (is (< (Math/abs (- 0.1 (chance (nth (iterate #(chose % 1 place) fed) 600) place))) 0.01)
              "until it proposes what was chosen, whatever the food says"))
        (is (= sure (habitual/restore (habitual/snapshot sure))))))))

(deftest a-step-that-teaches-nothing-is-not-counted
  ;; How long a habit was trained says how much it has a say
  (doseq [[where here there] [["rooms" [:kitchen] [:hall]] ["algebra" [6] [3]]]
          :let [fresh (habitual/make-habitual {:actions 2 :n-inputs 8 :lambda 0.9})
                sure {:action-probs [0.9 0.1] :margin 1.0 :uncertainty 0.0}
                distilled #(habitual/distill % [] sure {:rate 0.5})]]
    (testing where
      (is (= fresh (distilled fresh)) "no name for the place, so no habit there")
      (is (= 0 (:step (habitual/learn fresh [] 0 1.0 there false))) "nor is any earlier step there to be rewarded")
      (let [once (habitual/learn fresh here 0 0.0 there false)
            later (habitual/learn once [] 1 1.0 there false)]
        (is (= 1 (:step once)))
        (is (= 2 (:step later)) "it counts if it tells of an earlier one")
        (is (not= (:weights once) (:weights later)))
        (is (= later (distilled later)))))))

(deftest ex-post-distillation-rejects-confident-damaging-choices
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 1})
        trajectory {:provenance :realized :kind :option-terminated
                    :phi [0] :target-probs {0 0.95 1 0.05}
                    :margin 0.9 :uncertainty 0.0
                    :expected-utility 0.5 :realized-utility -1.0
                    :reward -1.0 :drive-reduction 0.0
                    :damage 1.0 :failure? true :shock? false}
        rejected (consolidation/distill-trajectory h0 trajectory {})
        accepted (consolidation/distill-trajectory
                  h0 (assoc trajectory :expected-utility -2.0 :realized-utility 1.0
                            :reward 1.0 :damage 0.0 :failure? false)
                  {})]
    (is (= h0 rejected))
    (is (= 1 (long (:distill-step accepted))))
    (is (not= (:choice-weights h0) (:choice-weights accepted)))
    (is (= h0 (consolidation/distill-trajectory
               h0 (assoc trajectory :target-probs {} :expected-utility -2.0 :realized-utility 1.0
                         :reward 1.0 :damage 0.0 :failure? false)
               {:min-confidence 0.0 :min-margin 0.0}))
        "nothing was chosen")
    (is (= h0 (consolidation/distill-trajectory
               h0 (assoc trajectory :expected-utility 0.0 :realized-utility 0.0
                         :reward 0.0 :damage 0.0 :failure? false :log-score-lift 1.0)
               {}))
        "that memory foretold it well does not make it a success")))


(deftest positive-macro-trajectory-consolidates-realized-steps
  (let [h0 (habitual/make-habitual {:actions 2 :n-inputs 1})
        step (fn [reward]
               {:phi [0] :target-probs {0 0.9 1 0.1}
                :margin 0.8 :uncertainty 0.0
                :expected-utility 0.0 :realized-utility reward
                :reward reward :drive-reduction reward
                :damage 0.0 :failure? false :shock? false})
        trajectory {:provenance :realized :kind :option-terminated
                    :steps [(step 0.2) (step 0.1)]}
        result (consolidation/distill-trajectory h0 trajectory {})]
    (is (= 2 (long (:distill-step result))))
    (is (not= (:choice-weights h0) (:choice-weights result)))))
