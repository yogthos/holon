(ns holon.agent.consolidation-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.consolidation :as consolidation]
            [holon.agent.distill :as distill]
            [holon.agent.habitual :as habitual]
            [holon.agent.inference :as inf]
            [holon.agent.semimarkov :as sm]
            [holon.region.belief :as belief]
            [holon.rng :as rng]))

(defn- realized [i]
  {:provenance :realized :tick i :active-columns [(mod i 8)]
   :action 0 :outcome 1 :expected-utility 0.5 :realized-utility 1.0
   :phi [(mod i 8)] :target-probs {0 0.75 1 0.25}
   :macro-apical-bits [0] :surprise 0.1
   :drive-reduction 0.3 :failure? false :shock? false})

(deftest only-realized-trajectories-enter-bounded-queues
  (let [state0 (consolidation/make-state)
        rejected (consolidation/enqueue-realized!
                  state0 (assoc (realized 0) :provenance :recalled))
        state (reduce consolidation/enqueue-realized!
                      rejected (map realized (range 80)))]
    (is (= 1 (get-in rejected [:counters :rejected-recalled])))
    (is (= 64 (count (:pending state))))
    (is (empty? (:baseline state)) "nothing has been saved yet")
    (is (= (range 64 80) (map :tick (:baseline (consolidation/mark-consolidated! state 80)))))
    (is (= 16 (:tick (first (:pending state)))))
    (is (= 79 (:tick (last (:pending state)))))
    (is (= 80 (get-in state [:counters :realized-enqueued])))
    (let [entry (last (:pending state))]
      (is (set/subset? #{:active-columns :action :outcome :expected-utility
                         :realized-utility :phi :target-probs :macro-apical-bits
                         :surprise :drive-reduction :failure? :shock?
                         :consolidated-count :priors-consolidated?}
                       (set (keys entry)))))))

(deftest quiet-boundaries-come-at-a-limited-rate-but-never-stop
  (let [boundary consolidation/quiet-boundary?
        option {:kind :option-terminated}
        state (consolidation/enqueue-realized!
               (consolidation/make-state {:enabled? true}) (realized 0))]
    (is (= :terminal (boundary state {:terminal? true :tick 1})))
    (is (nil? (boundary state (assoc option :tick 63))))
    (is (= :macro-option (boundary state (assoc option :tick 64))))
    (is (nil? (boundary state {:tick 499})))
    (is (= :idle (boundary state {:tick 500})))
    (let [run (fn [ended?]
                (loop [st (consolidation/make-state {:enabled? true}) t 1 saved []]
                  (if (= t 3000)
                    saved
                    (let [st (consolidation/enqueue-realized! st (realized t))]
                      (if-let [why (boundary st {:tick t :kind (when (ended? t) :option-terminated)})]
                        (recur (consolidation/mark-consolidated! st t) (inc t) (conj saved [t why]))
                        (recur st (inc t) saved))))))]
      (is (= [500 1000 1500 2000 2500] (map first (run (constantly false)))))
      (is (= (range 70 3000 70) (map first (run #(zero? (mod % 10)))))
          "options end every 10 ticks"))
    (testing "the rate limits options, never the end of a context"
      (let [more (consolidation/enqueue-realized!
                  (consolidation/mark-consolidated! state 500) (realized 501))]
        (is (nil? (boundary more (assoc option :tick 502))))
        (is (= :terminal (boundary more {:terminal? true :tick 502})))
        (is (= :frame-change (boundary more {:frame-changed? true :tick 502}))))))
  (testing "opt-in leaves quiet scheduling disabled"
    (let [state (consolidation/enqueue-realized!
                 (consolidation/make-state) (realized 0))]
      (is (nil? (consolidation/quiet-boundary? state {:terminal? true :tick 1}))))))


(deftest replay-takes-what-is-new-and-then-what-was-kept
  (let [trajectory (fn [id n]
                     {:trajectory-id id :provenance :realized
                      :steps (vec (repeat n {:active-columns [0] :action [0]
                                             :macro-apical-bits [0]}))})
        add (partial reduce consolidation/enqueue-realized!)
        state (fn [budget old new]
                (-> (consolidation/make-state {:enabled? true :replay-steps budget})
                    (add old) (consolidation/mark-consolidated! 1) (add new)))
        chosen #(mapv :trajectory-id (consolidation/select-replay-trajectories %))
        old (for [i (range 10)] (trajectory [:old i] 4))
        plenty (state 1000 old [(trajectory :a 4) (trajectory :b 4)])
        tight (state 20 old [(trajectory :a 4) (trajectory :b 4)])]
    (is (= [:b :a] (take 2 (chosen plenty))) "the latest first")
    (is (= (set (map :trajectory-id old)) (set (drop 2 (chosen plenty)))) "all that was kept")
    (is (= 5 (count (chosen tight))) "20 steps are 5 trajectories of 4")
    (is (= (chosen tight) (chosen tight)))
    (is (= 1 (count (chosen (state 1 [] [(trajectory :long 64)])))) "at least one, however long")
    (let [calls (atom [])
          result (consolidation/replay-consolidation
                  :tm tight
                  (fn [tm trajectory opts]
                    (swap! calls conj [tm (:trajectory-id trajectory) (:perm-scale opts)])
                    tm))]
      (is (= (chosen tight) (map second @calls)))
      (is (every? #(= 0.35 (nth % 2)) @calls))
      (is (= :tm (:tm result)))
      (is (empty? (get-in result [:state :pending])))
      (is (= 2 (get-in result [:state :counters :consolidations])))
      (is (= 12 (count (get-in result [:state :baseline])))))))


(deftest replay-keeps-anonymous-realized-trajectories-distinct
  (let [state (reduce consolidation/enqueue-realized!
                      (consolidation/make-state {:enabled? true})
                      [(realized 0) (realized 1)])
        selected (consolidation/select-replay-trajectories state)]
    (is (= 2 (count selected)))
    (is (= 2 (count (distinct (map :trajectory-id selected)))))))


(deftest a-saved-rule-counts-states-not-visits
  (let [step (fn [s o] {:provenance :realized :tick 0 :action 0 :outcome o :wing :g
                        :state-id s :state-index s :next-state-id s :next-state-index s})
        rule (fn [n] (let [st (reduce consolidation/enqueue-realized!
                                      (consolidation/make-state {:enabled? true :max-instances 5})
                                      (concat (repeat n (step 0 1)) (map #(step % 0) [1 2 3 4])))
                           out (consolidation/consolidate!
                                {:state st :replay-fn (fn [tm _ _] tm)
                                 :action-model (belief/make-action-model
                                                {:actions 1 :states 8 :outcomes 2 :prior 1.0})})]
                       [(get-in out [:action-model :prior-table :outcomes :g 0]) (:state out)]))
        expects (fn [[a b]] (/ a (+ a b)))]
    (doseq [n [1 5 20 50]]
      (is (< (Math/abs (- 0.75 (expects (first (rule n))))) 0.01) (str n " visits to the odd one")))
    (testing "folded states are one, and what is kept is bounded"
      (let [state (second (rule 3))
            tables (fn [st] (get-in st [:prior-evidence :outcomes :g 0]))
            folded (consolidation/rename-states state #(if (= % 4) 1 %))]
        (is (= 5 (count (tables state))))
        (is (= {0 [0.0 3.0] 1 [2.0 0.0] 2 [1.0 0.0] 3 [1.0 0.0]} (tables folded)))))))

(deftest what-is-saved-of-many-things
  ;; Cups are tilted. Outcome 1 is that one leaks.
  (let [step (fn [s o] {:provenance :realized :tick 0 :action 0 :outcome o :wing :cup
                        :state-id s :state-index 0 :next-state-id s :next-state-index 0})
        save (fn [st steps]
               (reduce (fn [st batch]
                         (:state (consolidation/consolidate!
                                  {:state (reduce consolidation/enqueue-realized! st batch)
                                   :replay-fn (fn [tm _ _] tm)
                                   :action-model (belief/make-action-model
                                                  {:actions 1 :states 8 :outcomes 2 :prior 1.0})})))
                       st (partition-all 20 steps)))
        fresh (consolidation/make-state {:enabled? true})
        table (fn [st] (get-in st [:prior-evidence :outcomes :cup 0]))
        leaks (fn [st] (let [[a b] (distill/general (vals (table st)))] (/ b (+ a b))))
        alike (for [cup (range 20) _ (range 5)] (step cup 0))
        with-one (concat alike (repeat 40 (step :odd 1)))]
    (testing "an exception is remembered for that cup, and little expected of others"
      (is (< (leaks (save fresh with-one)) 0.1))
      (is (= [0.0 40.0] (get (table (save fresh with-one)) :odd))))
    (testing "the order does not matter"
      (doseq [seed [1 2 3]
              :let [r (rng/make-rng seed)
                    mixed (map second (sort-by first (map #(vector (rng/next-long! r) %) with-one)))]]
        (is (< (Math/abs (- (leaks (save fresh with-one)) (leaks (save fresh mixed)))) 1.0e-9))))
    (testing "a rule that is not true any more is revised"
      (let [turned (fn [past now] (leaks (save (save fresh (for [_ (range past) cup (range 10)] (step cup 0)))
                                               (for [_ (range now) cup (range 10)] (step cup 1)))))]
        (is (< 0.5 (turned 200 100)) "however long it was true")
        (is (< (turned 200 0) 0.1))))
    (testing "also if memory is full"
      (let [full (save fresh (for [cup (range 256) _ (range 3)] (step cup 0)))
            after (save full (for [cup (range 256)] (step [:new cup] 1)))]
        (is (= 256 (count (table after)) (count (:seen-at after))) "it does not grow")
        (is (< (leaks full) 0.01))
        (is (< 0.9 (leaks after)))))))

(deftest quiet-pi0-update-trims-and-bounds-log-ema
  (let [samples (conj (vec (repeat 9 1.0)) 100.0)
        updated (consolidation/update-pi0-edge 2.0 samples {})
        clamped (consolidation/update-pi0-edge
                 1.0 (conj (vec (repeat 9 100.0)) 1.0) {})]
    (is (< (Math/abs (- (Math/exp (* 0.9 (Math/log 2.0))) updated)) 1.0e-12))
    (is (= 1.25 clamped))
    (is (= 2.0 (consolidation/update-pi0-edge 2.0 [100 100 100 100] {})))
    (is (= 20.0 (consolidation/update-pi0-edge
                 20.0 (repeat 10 1000.0) {:min-pi 0.05 :max-pi 20.0})))))

(deftest wing-duration-statistics-update-only-the-pooled-start
  (let [model {:duration-prior {:shape 1.0 :rate 1.0}
               :duration-prior-cap 2.0
               :group-duration-priors {:group-of {:a :wing}}}
        updated (consolidation/update-wing-duration-prior
                 model :wing :stay {:n 5 :mean 3.0 :m2 8.0})]
    (is (= {:shape 2.0 :rate 1.0}
           (get-in updated [:group-duration-priors :priors :wing :stay])))
    (is (= {:shape 1.0 :rate 1.0} (:duration-prior updated)))
    (is (= model (consolidation/update-wing-duration-prior
                  model :wing :stay {:n 1 :mean 3.0 :m2 0.0})))
  (let [updated (consolidation/update-wing-duration-prior
                 model :wing :stay {:n 5 :mean 5.0 :m2 4.0})
        {:keys [shape rate]} (get-in updated [:group-duration-priors
                                              :priors :wing :stay])]
    (is (= 2.0 (max shape rate)))
    (is (= 4.0 (/ shape rate))
        "joint scaling preserves the duration predictive mean"))))


(defn- wing-trajectory [i]
  (assoc (realized i)
         :wing :wing-a :state-index 0 :next-state-index 0
         :state-id :a :next-state-id :a :regime-epoch 0
         :duration 2 :margin 0.9 :uncertainty 0.0))

(deftest wing-priors-consolidate-incrementally
  (let [model (belief/make-action-model
               {:actions 1 :states 1 :outcomes 3 :prior 1.0 :forget 1.0})
        state (consolidation/enqueue-realized!
               (consolidation/make-state {:enabled? true}) (wing-trajectory 0))
        result (consolidation/consolidate!
                {:state state :action-model model
                 :replay-fn (fn [tm _ _] tm)})
        table (get-in result [:action-model :prior-table])
        second-state (consolidation/enqueue-realized!
                      (:state result) (assoc (wing-trajectory 1) :outcome 0))
        second-result (consolidation/consolidate!
                       {:state second-state :action-model (:action-model result)
                        :replay-fn (fn [tm _ _] tm)})]
    (is (= 3 (count (get-in table [:outcomes :wing-a 0]))))
    (is (> (second (get-in table [:outcomes :wing-a 0]))
           (first (get-in table [:outcomes :wing-a 0]))))
    (is (> (first (get-in table [:stay-bias :wing-a 0]))
           (second (get-in table [:stay-bias :wing-a 0]))))
    (is (true? (get-in result [:state :priors-consolidated?])))
    (let [second-table (get-in second-result [:action-model :prior-table])]
      (is (not= table second-table))
      (is (> (let [xs (get-in second-table [:outcomes :wing-a 0])] (/ (first xs) (reduce + xs)))
             (let [xs (get-in table [:outcomes :wing-a 0])] (/ (first xs) (reduce + xs))))
          "new realized outcome evidence updates the existing wing prior"))))

(deftest ungrouped-realized-evidence-uses-global-wing-priors
  (let [model (belief/make-action-model
               {:actions 1 :states 1 :outcomes 2 :prior 1.0 :forget 1.0})
        state (reduce consolidation/enqueue-realized!
                      (consolidation/make-state {:enabled? true})
                      [(assoc (realized 0) :duration 2)
                       (assoc (realized 1) :duration 2)])
        result (consolidation/consolidate!
                {:state state :action-model model
                 :semimarkov (sm/make-model {:outcomes 2 :states [:a] :forget 1.0})
                 :replay-fn (fn [tm _ _] tm)})]
    (is (some? (get-in result [:action-model :prior-table :outcomes :global 0])))
    (is (some? (get-in result [:semimarkov :group-duration-priors
                               :priors :global :stay])))))

(deftest a-trajectory-that-goes-on-replaces-its-earlier-version
  (let [grow (fn [st n] (consolidation/enqueue-realized!
                         st (assoc (realized n) :trajectory-id :t
                                   :steps (mapv realized (range (inc n))))))
        st (reduce grow (consolidation/make-state {:enabled? true}) (range 5))]
    (is (= [5] (map (comp count :steps) (:pending st))))
    (is (= [5] (map (comp count :steps) (:baseline (consolidation/mark-consolidated! st 5)))))))

(deftest durations-are-learned-from-failures-too
  (let [st (reduce consolidation/enqueue-realized! (consolidation/make-state)
                   (for [i (range 4)]
                     (assoc (realized i) :kind :reach :duration (+ 3.0 i)
                            :damage 0.5 :failure? true :realized-utility -1.0)))]
    (is (= {:n 4 :mean 4.5} (select-keys (get-in st [:wing-statistics [:global :reach]])
                                         [:n :mean])))))

(deftest consolidation-with-nothing-pending-changes-nothing
  (let [action-model #(belief/make-action-model
                       {:actions 1 :states 1 :outcomes 3 :prior 1.0 :forget 1.0})
        state (:state (consolidation/consolidate!
                       {:state (reduce consolidation/enqueue-realized!
                                       (consolidation/make-state {:enabled? true})
                                       (map wing-trajectory (range 100 106)))
                        :action-model (action-model) :replay-fn (fn [tm _ _] tm)}))
        ;; models that do not know yet what was saved, and precisions that wait
        before {:state (reduce consolidation/record-pi0-sample! state (repeat 6 2.0))
                :tm :tm :habitual (habitual/make-habitual {:n-inputs 8 :actions 2})
                :action-model (action-model)
                :semimarkov (sm/make-model {:outcomes 2 :states [:a] :forget 1.0})
                :inference-model (inf/make-model {:sizes [1 1] :G [[[1.0]]]
                                                  :coupling-counts [{}] :pi0 4.0})
                :replay-fn (fn [tm _ _] tm)}]
    (is (empty? (:pending state)))
    (is (= [6 105 1] [(count (:baseline state)) (:last-quiet-tick state)
                      (get-in state [:counters :consolidations])])
        "there is something to lose")
    (doseq [options [{} {:replay? false} {:shock? false :keep-activity? true}]
            :let [before (merge before options)
                  after (consolidation/consolidate! before)]]
      (is (= before after) (pr-str options))
      (is (identical? (:action-model before) (:action-model after))
          "nor is what was prepared from the model thrown away, which = does not see"))
    (testing "a shock is not a save: what it makes doubtful goes, waiting or not"
      (let [after (consolidation/consolidate! (assoc before :shock? true :regime-epoch 1))]
        (is (= 2.0 (get-in after [:inference-model :pi0])))
        (is (empty? (get-in after [:state :prior-evidence])))
        (is (= (:counters state) (get-in after [:state :counters])))))))

(deftest shock-sweep-rejects-stale-evidence-and-discounts-affected-models
  (let [action-model (belief/action-model-update
                      (belief/make-action-model
                       {:actions 1 :states 1 :outcomes 2 :prior 1.0 :forget 1.0})
                      0 0 0 1)
        stay (sm/stay-option-id :a)
        semimarkov (-> (sm/make-model {:outcomes 2 :states [:a] :forget 1.0})
                       (sm/set-local-options :a [])
                       (sm/observe-option :a stay :a 1 2))
        inference (inf/make-model
                   {:sizes [1 1] :G [[[1.0]]] :coupling-counts [{}] :pi0 4.0})
        hab (-> (habitual/make-habitual {:actions 2 :n-inputs 8})
                (assoc :weights {0 {0 1.2} 1 {0 -0.4}}
                       :choice-weights {0 {0 0.8} 1 {0 -0.6}}
                       :traces {0 {0 0.5}}
                       :trace-shares {0 {0 1.0}}))
        state (reduce consolidation/enqueue-realized!
                      (consolidation/make-state {:enabled? true})
                      [(wing-trajectory 0)
                       (assoc (wing-trajectory 1) :shock? true :regime-epoch 1)])
        state (assoc state :priors-consolidated? true)
        result (consolidation/consolidate!
                {:state state :action-model action-model :semimarkov semimarkov
                 :inference-model inference :habitual hab :shock? true :regime-epoch 1
                 :replay-fn (fn [tm _ _] tm)})]
    (is (empty? (get-in result [:state :pending])))
    (is (empty? (get-in result [:state :baseline])))
    (is (false? (get-in result [:state :priors-consolidated?])))
    (is (zero? (long (get-in result [:state :counters :consolidations]))))
    (is (= 2.0 (get-in result [:inference-model :pi0])))
    (is (= 0.5 (get-in result [:action-model :transition-counts 0])))
    (is (= 0.5 (get-in result [:action-model :outcome-counts 1])))
    (is (= 0.5 (get-in result [:semimarkov :transition-counts [:a stay] :a])))
    (is (= 0.5 (get-in result [:semimarkov :outcome-counts [:a stay] 1])))
    (is (= {0 {0 0.6} 1 {0 -0.2}} (get-in result [:habitual :weights])))
    (is (= {0 {0 0.4} 1 {0 -0.3}} (get-in result [:habitual :choice-weights])))
    (is (empty? (get-in result [:habitual :traces])))
    (is (empty? (get-in result [:habitual :trace-shares])))))


(deftest a-shock-is-asked-of-each-step-that-waits
  ;; The steps of a way wait in one trajectory, and what that says of itself is
  ;; so of the last of them. Each step is in a state of its own here.
  (let [states (range 5)
        models {:action-model (reduce #(belief/action-model-update %1 0 %2 %2 0)
                                      (belief/make-action-model
                                       {:actions 1 :states 5 :outcomes 2 :prior 1.0 :forget 1.0}) states)
                :semimarkov (reduce #(-> (sm/set-local-options %1 %2 [])
                                         (sm/observe-option %2 (sm/stay-option-id %2) %2 0 2))
                                    (sm/make-model {:outcomes 2 :states (vec states) :forget 1.0}) states)}
        in-one (fn [steps] [(assoc (peek steps) :steps steps)])
        ticks (fn [t] (mapv :tick (or (:steps t) [t])))
        shock (fn [epoch saved waiting]
                (let [add (partial reduce consolidation/enqueue-realized!)
                      {:keys [state action-model semimarkov]}
                      (consolidation/consolidate!
                       (assoc models :shock? true :regime-epoch epoch
                              :state (-> (consolidation/make-state {:enabled? true})
                                         (add saved) (consolidation/mark-consolidated! 0) (add waiting))))]
                  {:left (concat (:baseline state) (:pending state))
                   :doubted (for [counts [#(get-in action-model [:transition-counts (* 6 %)])
                                          #(get-in semimarkov [:transition-counts [% (sm/stay-option-id %)] %])]]
                              (set (filter #(= 0.5 (counts %)) states)))}))]
    (doseq [[what epoch saved waiting doubted left]
            [["in the wing with the shock" 0 [] [[:a 0] [:a 0] [:a 0 :shock]] #{0 1 2} []]
             ["not in others" 0 [] [[:a 0] [:b 0] [:c 0 :shock]] #{2} [[0 1]]]
             ["what is left did not follow each other" 0 []
              [[:a 0] [:b 0] [:a 0] [:b 0] [:a 0 :shock]] #{0 2 4} [[1] [3]]]
             ["without wings all from before the regime" 1 [] [[nil 0] [nil 0] [nil 1 :shock]] #{0 1} [[2]]]
             ["but not in one" 1 [] [[:a 0] [:b 1 :shock]] #{1} [[0]]]
             ["also if the agent went on after the shock" 0 [] [[:a 0] [:a 0 :shock] [:b 0]] #{0 1} [[2]]]
             ["and of what was saved" 0 [[:a 0] [:b 0] [:c 0]] [[:a 0] [:a 0 :shock]] #{0 3 4} [[1 2]]]
             ["a shock that was saved is over" 0 [[:a 0 :shock] [:a 0]] [[:b 0 :shock]] #{2} [[0 1]]]]
            :let [step (fn [i [wing epoch shock?]]
                         (assoc (realized i) :wing wing :regime-epoch epoch :shock? (some? shock?)
                                :state-index i :next-state-index i :state-id i :next-state-id i))
                  steps (vec (map-indexed step (concat saved waiting)))
                  [saved waiting] (split-at (count saved) steps)
                  bundled (shock epoch (when (seq saved) (in-one (vec saved))) (in-one (vec waiting)))
                  single (shock epoch saved waiting)]]
      (testing what
        (is (= [doubted doubted] (:doubted bundled)))
        (is (= left (map ticks (:left bundled))))
        (is (= (:doubted single) (:doubted bundled)) "as if each waited by itself")
        (is (= (mapcat ticks (:left single)) (mapcat ticks (:left bundled))))
        (is (= (count left) (count (set (map :trajectory-id (:left bundled))))) "each piece is a trajectory")
        (is (= (map (comp steps peek) left) (map #(select-keys % (keys (steps 0))) (:left bundled)))
            "and says of itself what is so of its last step")))))

(deftest realized-durations-feed-wing-pooled-semimarkov-starts
  (let [state (reduce consolidation/enqueue-realized!
                      (consolidation/make-state {:enabled? true})
                      [(wing-trajectory 0) (wing-trajectory 1)])
        stay (sm/stay-option-id :a)
        model (-> (sm/make-model {:outcomes 2 :states [:a] :forget 1.0})
                  (sm/set-local-options :a []))
        result (consolidation/consolidate!
                {:state state :semimarkov model :replay-fn (fn [tm _ _] tm)})
        node (sm/duration-node (:semimarkov result) :a stay)]
    (is (= 2 (long (get-in state [:wing-statistics [:wing-a :stay] :n]))))
    (is (some? (get-in result [:semimarkov :group-duration-priors
                               :priors :wing-a :stay])))
    (is (= 1.0 (double (:prior-shape node))))
    (is (= 1.0 (double (:prior-rate node))))))


(deftest macro-sweep-without-htm-replay-preserves-rng-progress
  (let [state (reduce consolidation/enqueue-realized!
                      (consolidation/make-state {:enabled? true})
                      (map wing-trajectory (range 5)))
        ;; what is new comes in order, only what was kept is drawn at random
        state (consolidation/enqueue-realized! (consolidation/mark-consolidated! state 1)
                                               (wing-trajectory 5))
        seed (:rng-state state)
        result (consolidation/consolidate!
                {:state state :replay? false :replay-fn (fn [tm _ _] tm)})]
    (is (not= seed (get-in result [:state :rng-state])))
    (is (nil? (:tm result)))))


(deftest failures-are-remembered-but-do-not-become-habits
  (let [bad (assoc (wing-trajectory 0) :damage 1.0 :failure? true :reward -1.0
                   :realized-utility -1.0 :drive-reduction 0.0
                   :outcome 2)
        model (belief/make-action-model
               {:actions 1 :states 1 :outcomes 3 :prior 1.0 :forget 1.0})
        habits (atom 0) replayed (atom [])
        result (with-redefs [habitual/distill (fn [h & _] (swap! habits inc) h)]
                 (consolidation/consolidate!
                  {:state (consolidation/enqueue-realized!
                           (consolidation/make-state {:enabled? true}) bad)
                   :action-model model :habitual {:some :habits}
                   :replay-fn (fn [tm t _] (swap! replayed conj t) tm)}))
        outcomes (get-in result [:action-model :prior-table :outcomes :wing-a 0])]
    (is (= 2 (first (apply max-key second (map-indexed vector outcomes))))
        "the bad outcome is what to expect there")
    (is (= [true] (map :failure? @replayed)))
    (is (zero? @habits))))

(deftest prior-attachment-preserves-flat-hot-evidence
  (let [model (belief/action-model-update
               (belief/make-action-model
                {:actions 1 :states 1 :outcomes 2 :prior 1.0 :forget 1.0})
               0 0 0 1)
        before (select-keys model [:transition-counts :outcome-counts :observations])
        state (consolidation/enqueue-realized!
               (consolidation/make-state {:enabled? true}) (wing-trajectory 0))
        result (consolidation/consolidate!
                {:state state :action-model model :replay-fn (fn [tm _ _] tm)})]
    (is (= before (select-keys (:action-model result)
                               [:transition-counts :outcome-counts :observations])))))

(deftest prior-attachment-preserves-factored-hot-evidence
  (let [model (belief/action-model-update
               (belief/make-action-model
                {:actions 1 :states 1 :prior 1.0 :forget 1.0
                 :modalities [{:id :signal :type :categorical :K 2}]})
               0 0 0 {:signal 1})
        before (select-keys model [:transition-counts :modality-counts :observations])
        state (consolidation/enqueue-realized!
               (consolidation/make-state {:enabled? true}) (wing-trajectory 0))
        result (consolidation/consolidate!
                {:state state :action-model model :replay-fn (fn [tm _ _] tm)})]
    (is (= before (select-keys (:action-model result)
                               [:transition-counts :modality-counts :observations])))))


(deftest replay-uses-historical-baseline-buffer
  (let [trajectory (fn [id salience]
                     {:trajectory-id id :provenance :realized
                      :surprise salience
                      :drive-reduction salience
                      :steps [{:active-columns [0] :action-sdr [0]
                               :macro-apical-bits [0]}]})
        state (reduce consolidation/enqueue-realized!
                      (consolidation/make-state {:enabled? true})
                      [(trajectory :ordinary-a 0.1) (trajectory :ordinary-b 0.2)])
        state (consolidation/mark-consolidated! state 1)
        state (consolidation/enqueue-realized! state (trajectory :new-salient 3.0))
        selected (consolidation/select-replay-trajectories state)]
    (is (= [:new-salient :ordinary-a :ordinary-b]
           (mapv :trajectory-id selected)))))
