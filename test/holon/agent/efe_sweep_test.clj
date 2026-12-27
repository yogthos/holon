(ns holon.agent.efe-sweep-test
  "The planner against trying everything there is, step by step."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.region.belief :as b]))

(defn- random-model
  "Any transition and outcome may be likely or not, and little is certain."
  [seed {:keys [actions states sharp] :as opts}]
  (let [rng (java.util.Random. seed)
        table (fn [n size] (vec (mapcat (fn [_] (let [top (.nextInt rng size)]
                                                  (map #(if (and sharp (not= % top)) 0.0
                                                            (* 20.0 (.nextDouble rng)))
                                                       (range size))))
                                        (range n))))
        rows (* actions states)
        m (b/make-action-model (merge {:prior 0.3} (dissoc opts :sharp)))]
    (cond-> (assoc m :transition-counts (table rows states) :observations 100)
      (:outcomes opts) (assoc :outcome-counts (table rows (:outcomes opts)))
      (:modalities opts) (assoc :modality-counts
                                (into {} (for [{:keys [id K]} (:modalities opts)] [id (table rows K)]))))))

(defn- entropy [ps] (- (reduce + 0.0 (map #(if (pos? %) (* % (Math/log %)) 0.0) ps))))
(defn- norm [xs] (let [t (reduce + 0.0 xs)] (mapv #(/ % t) xs)))

(defn- outcomes-of [m]
  (if-let [mods (:modalities m)]
    (reduce (fn [acc {:keys [id K]}] (for [o acc k (range K)] (assoc o id k))) [{}] mods)
    (range (:outcomes m))))

(defn- outcome-prob [m a s o]
  (if (map? o) (b/factored-outcome-likelihood m a s o) (nth (b/outcome-probs m a s) o)))

(defn- exact
  "Expected free energy of `a` in `belief` with `h` steps left, deciding every
  later step after seeing the outcome and, if given, the sensation. No
  observation is left out."
  [m prefs {:keys [recognition gamma] :as opts} belief a h]
  (let [S (:states m) states (range S)
        next-of (mapv #(b/transition-probs m a %) states)
        after (fn [v] (mapv (fn [j] (reduce + (map #(* (v %) ((next-of %) j)) states))) states))
        told (if recognition
               (let [seen (mapv (fn [i] (mapv (fn [k] (reduce + (map #(* ((next-of i) %) (get-in recognition [% k])) states)))
                                              states)) states)]
                 (- (entropy (map (fn [k] (reduce + (map #(* (belief %) ((seen %) k)) states))) states))
                    (reduce + (map #(* (belief %) (entropy (seen %))) states))))
               0.0)
        now (- (get-in (efe/step-efe m a belief prefs opts) [:terms :total-efe])
               (* (:info-gain-weight opts 1.0) told))]
    (if (= 1 h)
      now
      (+ now
         (* gamma
            (reduce +
                    (for [o (outcomes-of m)
                          :let [v (after (mapv #(* (belief %) (outcome-prob m a % o)) states))]
                          k (if recognition states [nil])
                          :let [w (if k (mapv #(* (v %) (get-in recognition [% k])) states) v)
                                p (reduce + w)]
                          :when (< 1e-12 p)]
                      (* p (apply min (map #(exact m prefs opts (norm w) % (dec h))
                                           (range (:actions m))))))))))))

(defn- close? [x y] (< (Math/abs (- (double x) (double y))) 1e-6))
(def ^:private everything {:observation-mass 1.0 :observation-width 1000 :min-news 0.0 :certain 1.0})
(defn- identity-rows [n] (mapv (fn [i] (mapv #(if (= i %) 1.0 0.0) (range n))) (range n)))

(deftest equal-to-trying-everything-if-states-are-seen
  (doseq [seed (range 3) horizon [2 3 4]
          :let [m (random-model seed {:actions 2 :states 3 :outcomes 2 :active-state-indices [0 1 2]})
                opts {:gamma 0.9 :recognition (identity-rows 3) :horizon horizon}
                prefs [0.0 1.5]
                start [1.0 0.0 0.0]
                {:keys [efes]} (efe/rollout m (merge opts everything {:state-belief start :preferences prefs
                                                                     :look-ahead 0}))]
          a (range 2)]
    (is (close? (exact m prefs opts start a horizon) (efes a)) [seed horizon a])))

(deftest equal-to-trying-everything-if-states-are-hidden
  (doseq [seed (range 3)
          [spec prefs] [[{:outcomes 3} [0.0 1.0 -1.0]]
                        [{:modalities [{:id :x :K 2 :precision 0.5} {:id :y :K 2 :precision 1.0}]}
                         {:x [0.0 1.0] :y [0.5 -0.5]}]]
          recognition [nil [[0.8 0.2 0.0] [0.3 0.5 0.2] [0.0 0.1 0.9]]]
          horizon [2 3]
          :let [m (random-model seed (merge {:actions 2 :states 3} spec))
                opts {:gamma 0.9 :recognition recognition :horizon horizon :info-gain-weight 0.7}
                start [0.5 0.3 0.2]
                {:keys [efes]} (efe/rollout m (merge opts everything {:state-belief start :preferences prefs
                                                                     :look-ahead (dec horizon)}))]
          a (range 2)]
    (is (close? (exact m prefs opts start a horizon) (efes a)) [seed horizon a (some? recognition)])))

(deftest leaving-things-out-never-makes-a-plan-look-better
  (doseq [seed (range 8) width [1 2 3] mass [0.3 0.7 1.0]
          :let [m (random-model seed {:actions 2 :states 3 :outcomes 3})
                opts {:state-belief [0.4 0.3 0.3] :preferences [0.0 2.0 -1.0] :horizon 3 :gamma 0.9
                      :look-ahead 2 :recognition 0.8 :min-news 0.0 :certain 1.0}
                full (:efes (efe/rollout m (merge opts everything)))
                part (:efes (efe/rollout m (assoc opts :observation-width width :observation-mass mass)))]
          a (range 2)]
    (is (<= (full a) (+ 1e-9 (part a))) [seed width mass a])))

(deftest unused-capacity-changes-nothing
  (doseq [seed (range 3)]
    (let [grown (fn [n] (nth (iterate (let [rng (java.util.Random. seed)]
                                        (fn [m] (b/action-model-update m (.nextInt rng 2) (.nextInt rng 3)
                                                                       (.nextInt rng 3) (.nextInt rng 2))))
                                      (b/make-action-model {:actions 2 :states n :outcomes 2
                                                            :active-state-indices [0 1 2]}))
                             30))
          efes (fn [n] (:efes (efe/rollout (grown n) {:state 0 :preferences [0.0 1.0] :horizon 6 :look-ahead 2
                                                      :recognition 0.95})))]
      (is (every? true? (map close? (vals (efes 5)) (vals (efes 40))))))))

;; Two rooms that look the same. The prize is on the left in one of them and on
;; the right in the other; a wrong guess hurts. A sign says which room it is,
;; and reading it costs a step.
(defn- which-room [sign?]
  (let [[room-a room-b end-a end-b] (range 4) [left right read] (range 3)
        goes (fn [a s] (cond (= a read) s (= s room-a) end-a (= s room-b) end-b :else s))
        shown (fn [a s] (cond (or (> s room-b)) 0
                              (= a read) (if (and sign? (= s room-a)) 3 4)
                              (= (= a left) (= s room-a)) 1
                              :else 2))]
    (assoc (b/make-action-model {:actions 3 :states 4 :outcomes 5 :prior 0.001})
           :observations 100
           :transition-counts (vec (for [a (range 3) s (range 4) t (range 4)] (if (= t (goes a s)) 100.0 0.0)))
           :outcome-counts (vec (for [a (range 3) s (range 4) o (range 5)] (if (= o (shown a s)) 100.0 0.0))))))

(deftest reads-the-sign-before-choosing
  (let [prefs [0.0 3.0 -6.0 0.0 0.0]
        plan (fn [m belief opts]
               (:chosen (efe/rollout m (merge {:state-belief belief :preferences prefs :horizon 3
                                               ;; reading must pay by itself, not by being curious
                                               :info-gain-weight 0.0 :parameter-novelty-weight 0.0
                                               :transition-novelty-weight 0.0} opts))))
        unsure [0.5 0.5 0.0 0.0]]
    (is (= 2 (plan (which-room true) unsure {})))
    (is (= 0 (plan (which-room true) [1.0 0.0 0.0 0.0] {})) "no need to read it if the room is known")
    (is (= 1 (plan (which-room true) [0.0 1.0 0.0 0.0] {})))
    (testing "it is what the sign says that is worth it"
      (let [value (fn [sign? ahead]
                    ((:efes (efe/rollout (which-room sign?)
                                         {:state-belief unsure :preferences prefs :horizon 3
                                          :info-gain-weight 0.0 :look-ahead ahead})) 2))]
        (is (< (+ 1.0 (value true 2)) (value false 2)))
        ;; the known limit: beyond the look-ahead every state counts as known
        (is (< (value false 0) (+ 0.1 (value true 0))))))))

;; Two operations on the numbers from 0 to 5. What is told of a number is what it
;; leaves when divided by two.
(defn- halves-and-steps []
  (let [goes (fn [a s] (if (zero? a) (mod (inc s) 6) (quot s 2)))]
    (assoc (b/make-action-model {:actions 2 :states 6 :outcomes 2 :prior 0.001})
           :observations 100
           :transition-counts (vec (for [a (range 2) s (range 6) t (range 6)] (if (= t (goes a s)) 100.0 0.0)))
           :outcome-counts (vec (for [_ (range 2) s (range 6) o (range 2)] (if (= o (mod s 2)) 100.0 0.0))))))

(deftest what-is-not-known-well-enough-claims-to-tell-nothing
  (doseq [[where world opts] [["rooms" #(which-room true) {:state-belief [0.5 0.5 0.0 0.0]
                                                           :preferences [0.0 3.0 -6.0 0.0 0.0]}]
                              ["numbers" halves-and-steps {:state-belief (vec (repeat 6 (/ 1.0 6)))
                                                           :preferences [0.0 0.5]}]]
          recognition [nil 0.9]
          :let [m (world)
                efes (fn [m more] (:efes (efe/rollout m (merge opts {:horizon 3 :recognition recognition} more))))
                nothing-told (efes m {:info-gain-weight 0.0})]]
    (is (not-every? true? (map close? (vals nothing-told) (vals (efes m {}))))
        (str where ": there is something to tell"))
    (is (every? true? (map close? (vals nothing-told) (vals (efes m {:fallback? true})))) where)
    (is (every? true? (map close? (vals nothing-told) (vals (efes (assoc (world) :observations 9) {:min-observations 10}))))
        (str where ": seen too few times"))))

;; The same, but there is no sign: another door leads to a place that looks
;; different depending on the room. Only the sensation tells, no outcome does.
(deftest goes-where-it-can-tell-where-it-is
  (let [[room-a room-b spot-a spot-b end] (range 5)
        [left right look] (range 3)
        prize (fn [a s] (cond (or (= a look) (= s end)) 0
                              (= (= a left) (contains? #{room-a spot-a} s)) 1
                              :else 2))
        goes (fn [a s] (cond (= a look) ({room-a spot-a room-b spot-b} s s) :else end))
        m (assoc (b/make-action-model {:actions 3 :states 5 :outcomes 3 :prior 0.001})
                 :observations 100
                 :transition-counts (vec (for [a (range 3) s (range 5) t (range 5)] (if (= t (goes a s)) 100.0 0.0)))
                 :outcome-counts (vec (for [a (range 3) s (range 5) o (range 3)] (if (= o (prize a s)) 100.0 0.0))))
        same-rooms (-> (identity-rows 5)
                       (assoc room-a [0.5 0.5 0.0 0.0 0.0] room-b [0.5 0.5 0.0 0.0 0.0]))
        same-spots (assoc same-rooms spot-a [0.0 0.0 0.5 0.5 0.0] spot-b [0.0 0.0 0.5 0.5 0.0])
        choose (fn [recognition]
                 (:chosen (efe/rollout m {:state-belief [0.5 0.5 0.0 0.0 0.0] :preferences [0.0 3.0 -6.0]
                                          :horizon 3 :recognition recognition})))]
    (is (= look (choose same-rooms)))
    (testing "what the sensation tells is worth something by itself, too"
      (let [gain (fn [recognition a]
                   (get-in (efe/rollout m {:state-belief [0.5 0.5 0.0 0.0 0.0] :preferences [0.0 0.0 0.0]
                                           :horizon 2 :recognition recognition})
                           [:candidate-scores a :terms :recognition-gain]))]
        (is (< 0.6 (gain same-rooms look)) "one bit is 0.69")
        (is (< (Math/abs (double (gain same-spots look))) 0.01))))))

(deftest a-random-transition-is-no-news
  ;; knowing where you are, it teaches nothing about that to be thrown about
  (let [m (assoc (b/make-action-model {:actions 2 :states 3 :outcomes 2 :prior 0.001})
                 :observations 1000
                 :transition-counts [1e3 0 0 1e3 0 0 1e3 0 0
                                     0 5e2 5e2 1e3 0 0 1e3 0 0]
                 :outcome-counts (vec (repeat 12 5e2)))
        {:keys [candidate-scores]} (efe/rollout m {:state 0 :preferences [0.0 0.0] :horizon 2 :recognition 1.0})]
    (is (close? 0.0 (get-in candidate-scores [1 :terms :recognition-gain])))))

(deftest equal-to-trying-all-sequences-if-nothing-is-random
  ;; actions that take different times and cost different things
  (doseq [seed (range 6)
          :let [m (assoc (random-model seed {:actions 3 :states 5 :outcomes 2 :sharp true}) :prior 1e-9)
                opts {:state 0 :preferences [0.0 1.0] :horizon 4 :gamma 0.8 :costs [0.1 0.4 0.0]
                      :action-durations {0 1.0 1 2.5 2 4.0}
                      :parameter-novelty-weight 0.0 :transition-novelty-weight 0.0}
                swept (:efes (efe/rollout m opts))
                tried (:efes (efe/rollout m (assoc opts :open-loop? true :beam-width 1000)))]
          a (range 3)]
    (is (close? (tried a) (swept a)) [seed a])))

(deftest a-recognition-rate-is-short-for-a-table
  (doseq [seed (range 3) states [3 7]
          :let [m (reduce (fn [m i] (b/action-model-update m (mod i 2) (mod (* seed i) 3) (mod (* i i) 3) (mod i 2)))
                          (b/make-action-model {:actions 2 :states states :outcomes 2 :active-state-indices [0 1 2]})
                          (range 12))
                ;; unused states count as one, however many there are
                m (if (= 7 states) (b/set-active-state-indices m [0 1 2 3 4 5]) m)
                rows (mapv (fn [i] (mapv #(if (= i %) 0.7 (/ 0.3 (dec states))) (range states))) (range states))
                run #(:efes (efe/rollout m {:state-belief (into [0.4 0.4 0.2] (repeat (- states 3) 0.0))
                                            :preferences [0.0 1.0] :horizon 4 :recognition %}))]]
    (is (every? true? (map close? (vals (run 0.7)) (vals (run rows)))) [seed states])))

(deftest sees-as-far-as-asked
  ;; a chain with the prize at its end, 30 steps away
  (let [n 31
        m (assoc (b/make-action-model {:actions 2 :states n :outcomes 2 :prior 1e-6})
                 :observations 1000
                 :transition-counts (vec (for [a (range 2) s (range n) t (range n)]
                                           (if (= t (if (= a 1) (min (dec n) (inc s)) s)) 100.0 0.0)))
                 :outcome-counts (vec (for [a (range 2) s (range n) o (range 2)]
                                        (if (= o (if (= s (dec n)) 1 0)) 100.0 0.0))))
        choose #(efe/rollout m {:state 0 :preferences [0.0 3.0] :horizon %
                                :parameter-novelty-weight 0.0 :transition-novelty-weight 0.0})]
    (is (= 1 (:chosen (choose 32))))
    (is (< 0.1 (:margin (choose 32))))
    (is (close? 0.0 (:margin (choose 20))) "out of sight")))
