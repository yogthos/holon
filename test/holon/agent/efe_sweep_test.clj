(ns holon.agent.efe-sweep-test
  "The planner against trying everything there is, step by step."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.efe-math :as math]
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

(defn- sum [f xs] (reduce + 0.0 (map f xs)))

(defn- seen
  "Everything that may be seen after `a` in `belief`, the outcome and, if given,
  the sensation, as [chance what-it-says-of-the-state-before belief-after]."
  [m recognition belief a]
  (let [states (range (:states m))
        next-of (mapv #(b/transition-probs m a %) states)]
    (for [o (outcomes-of m), k (if recognition states [nil])
          :let [before (mapv #(* (belief %) (outcome-prob m a % o)) states)
                shown (fn [j] (if k (get-in recognition [j k]) 1.0))
                after (mapv (fn [j] (* (shown j) (sum #(* (before %) ((next-of %) j)) states))) states)
                before (mapv (fn [i] (* (before i) (sum #(* ((next-of i) %) (shown %)) states))) states)
                p (reduce + after)]
          :when (< 1e-12 p)]
      [p (norm before) (norm after)])))

(defn- teaches
  "What one more draw teaches about a row after `tries` others, going through all
  that those may show."
  [alphas tries]
  (if (zero? tries)
    (math/dirichlet-novelty alphas)
    (let [total (reduce + alphas)]
      (reduce + (map-indexed (fn [o a] (* (/ a total) (teaches (update alphas o + 1.0) (dec tries)))) alphas)))))

(defn- to-learn
  "What action `a` teaches in state `s` after `tries` others of the same."
  [m a s tries]
  (+ (teaches (b/transition-row-alphas m a s) tries)
     (if-let [mods (:modalities m)]
       (sum #(teaches (b/modality-row-alphas m (:id %) a s) tries) mods)
       (teaches (b/outcome-row-alphas m a s) tries))))

(defn- exact
  "Expected free energy of `a` in `belief` with `h` steps left, deciding every
  later step after seeing the outcome and, if given, the sensation. No
  observation is left out. What is seen tells as much as it takes from how unsure
  the state is. What is left to learn counts for the first step. A later one
  claims it or leaves it to those after it, the k-th claim as if the same had been
  tried in each one before, and once more where the first step may have tried it."
  [m prefs opts belief a h]
  (let [learned (memoize (partial to-learn m))
        seen (memoize (partial seen m (:recognition opts)))
        paid (memoize (fn [belief a]
                        (+ (get-in (efe/step-efe m a belief prefs opts) [:terms :pragmatic-cost])
                           (* (:info-gain-weight opts 1.0)
                              (- (sum (fn [[p before]] (* p (entropy before))) (seen belief a)) (entropy belief))))))
        states (range (:states m))
        tried (fn [action s] (if (= a action) (belief s) 0.0))
        known (atom {})
        later (fn later [belief h k]
                (or (get @known [belief h k])
                    (let [value (if (zero? h)
                                  0.0
                                  (apply min
                                         (for [a (range (:actions m))
                                               :let [lesson (sum #(* (belief %) (+ (* (- 1.0 (tried a %)) (learned a % k))
                                                                                   (* (tried a %) (learned a % (inc k))))) states)
                                                     onward (fn [k] (* (:gamma opts)
                                                                       (sum (fn [[p _ after]] (* p (later after (dec h) k)))
                                                                            (seen belief a))))]]
                                           (+ (paid belief a) (min (onward k) (- (onward (inc k)) lesson))))))]
                      (swap! known assoc [belief h k] value)
                      value)))]
    (+ (paid belief a)
       (- (sum #(* (belief %) (learned a % 0)) states))
       (* (:gamma opts)
          (sum (fn [[p _ after]] (* p (later after (dec h) 0))) (seen belief a))))))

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

(deftest states-that-count-as-one-are-recognized-together
  ;; Of eight places three are in use. Any may be taken for another, those never met
  ;; for each other just as well as for themselves.
  (let [recognition (vec (for [i (range 8)]
                           (vec (for [k (range 8)]
                                  (cond (= i k 0) 0.7 (= i k) (if (< i 3) 0.5 0.1) (and (< 2 i) (< 2 k)) 0.1
                                        (= 0 i) (/ 0.3 7) :else (/ 0.5 (if (< i 3) 7 3)))))))]
    (is (every? #(close? 1.0 (reduce + %)) recognition))
    (doseq [seed (range 3) horizon [2 3]
            :let [m (nth (iterate (let [rng (java.util.Random. seed)]
                                    #(b/action-model-update % (.nextInt rng 2) (.nextInt rng 3) (.nextInt rng 3) (.nextInt rng 2)))
                                  (b/make-action-model {:actions 2 :states 8 :outcomes 2 :active-state-indices [0 1 2]}))
                         15)
                  opts {:gamma 0.9 :recognition recognition :horizon horizon}
                  start (into [0.5 0.3 0.2] (repeat 5 0.0))
                  {:keys [efes]} (efe/rollout m (merge opts everything {:state-belief start :preferences [0.0 1.0]
                                                                       :look-ahead (dec horizon)}))]
            a (range 2)]
      (is (close? (exact m [0.0 1.0] opts start a horizon) (efes a)) [seed horizon a]))))

(deftest what-the-first-step-tells-is-told-in-full-and-in-nats
  (doseq [seed (range 3)
          [what spec prefs] [["one outcome of forty" {:outcomes 40} (vec (repeat 40 0.0))]
                             ["three outcomes, 60 together"
                              {:modalities [{:id :x :K 3} {:id :y :K 4} {:id :z :K 5}]}
                              {:x [0.0 1.0 0.0] :y [0.5 -0.5 0.0 0.0] :z [0.0 0.0 0.0 0.0 0.0]}]]
          weight [1.0 0.3]
          :let [m (random-model seed (merge {:actions 2 :states 3} spec))
                recognition [[0.8 0.2 0.0] [0.3 0.5 0.2] [0.0 0.1 0.9]]
                start [0.5 0.3 0.2]
                {:keys [candidate-scores]} (efe/rollout m {:state-belief start :preferences prefs :horizon 2
                                                           :recognition recognition :info-gain-weight weight})]
          a (range 2)
          :let [{:keys [info-gain efe total-efe pragmatic-cost parameter-novelty]} (get-in candidate-scores [a :terms])
                told (- (entropy start) (sum (fn [[p before]] (* p (entropy before))) (seen m recognition start a)))]]
    (testing (str what ", weight " weight)
      (is (close? told info-gain))
      (is (close? (- pragmatic-cost (* weight told)) efe))
      (is (close? (- efe parameter-novelty) total-efe)))))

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
      (is (every? true? (map close? (vals (efes 5)) (vals (efes 40)))))))
  (testing "nor does it matter that states never met count as one, if the agent is in one of them"
    (doseq [seed (range 3) horizon [2 3]
            :let [m (nth (iterate (let [rng (java.util.Random. seed)]
                                    #(b/action-model-update % 0 (.nextInt rng 3) (.nextInt rng 3) (.nextInt rng 2)))
                                  (b/make-action-model {:actions 1 :states 8 :outcomes 2 :active-state-indices [0 1 2]}))
                         15)
                  start (assoc (vec (repeat 8 0.0)) 5 1.0)
                  opts {:gamma 0.9 :recognition (identity-rows 8) :horizon horizon}
                  {:keys [efes]} (efe/rollout m (merge opts everything {:state-belief start :preferences [0.0 1.0] :look-ahead 0}))]]
      (is (close? (exact m [0.0 1.0] opts start 0 horizon) (efes 0)) [seed horizon]))))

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

;; Nothing moves here, there are only questions. Both answers to the first one say
;; the same, and with the answer to the second it is known which of `n` it is.
(defn- questions [n answer]
  (assoc (b/make-action-model {:actions 2 :states n :modalities [{:id :first :K 3} {:id :second :K 3}] :prior 1e-6})
         :observations 100
         :transition-counts (vec (for [_ (range 2) s (range n) t (range n)] (if (= s t) 1e6 0.0)))
         :modality-counts (into {} (for [id [:first :second]]
                                     [id (vec (for [a (range 2) s (range n) o (range 3)]
                                                (if (= o (answer a id s)) 1e6 0.0)))]))))

(def ^:private only-what-is-told
  "Nothing is wished for and nothing left to learn, and nothing gets less by waiting."
  {:gamma 1.0 :risk-weight 0.0 :parameter-novelty-weight 0.0 :transition-novelty-weight 0.0
   :preferences {:first [0.0 0.0 0.0] :second [0.0 0.0 0.0]}})

(deftest nothing-tells-more-than-there-is-to-know
  (doseq [[where n answer]
          [["rooms" 4 (fn [a id s] (case [a id]
                                     ([0 :first] [0 :second]) (quot s 2)     ; its colour, and the smell of the paint
                                     [1 :first] (mod s 2)                    ; whether there is an echo
                                     0))]
           ["numbers" 6 (fn [a id s] (case [a id]
                                       ([0 :first] [0 :second]) (mod s 2)    ; what is left by 2, and whether it is odd
                                       [1 :first] (mod s 3)
                                       0))]]
          :let [m (questions n answer)
                all (Math/log n)
                told (fn [opts] (map - (vals (:efes (efe/rollout m (merge only-what-is-told
                                                                          {:state-belief (vec (repeat n (/ 1.0 n)))} opts))))))]
          horizon [2 3 4]]
    (is (every? (partial close? all) (told {:horizon horizon})) (str where ", all of it and no more, " horizon " steps"))
    (is (every? (partial close? all) (told {:horizon horizon :modality-weights {:first 3.0 :second 0.2}}))
        (str where ", however much the outcomes are wished for"))
    (testing "nor if the sensation says the same once more"
      (is (every? (partial close? all) (told (assoc everything :horizon horizon :recognition 0.9))) (str where horizon))
      (is (every? #(< 0.0 % (+ all 1e-9)) (told {:horizon horizon :recognition 0.9}))
          (str where horizon ", also if what is unlikely is left out")))))

;; What one action shows at one place was never tried, all else is as good as known.
;; Both answers being as likely, that teaches ln 2 - 1/2 = 0.1931471806 nats. After
;; one more answer the next one has the chances 2/3 and 1/3 and teaches
;; 0.6365141683 - 1/2 = 0.1365141683, after two of them it is
;; (ln 2 + 2 * 0.5623351446) / 3 - 1/2 = 0.1059391566, and after three of them
;; (0.5004024235 + 0.6730116671) / 2 - 1/2 = 0.0867070453. No plan expects more.
(defn- never-tried [n goes places]
  (assoc (b/make-action-model {:actions 2 :states n :modalities [{:id :shown :K 2}] :prior 1.0})
         :observations 100
         :transition-counts (vec (for [a (range 2) s (range n) t (range n)] (if (= t (goes a s)) 1e9 0.0)))
         :modality-counts {:shown (vec (for [a (range 2) s (range n) _ (range 2)]
                                         (if (and (zero? a) (contains? places s)) 0.0 1e9)))}))

(def ^:private only-what-is-learned
  {:gamma 1.0 :risk-weight 0.0 :transition-novelty-weight 0.0 :state 0 :preferences {:shown [0.0 0.0]}})

(deftest what-is-left-to-learn-gets-less-with-every-try
  (doseq [[where n goes horizon learned]
          [["to and fro between two rooms" 2 (fn [a s] (if (zero? a) (- 1 s) s)) 2 0.1931471806]
           ["to and fro between two rooms" 2 (fn [a s] (if (zero? a) (- 1 s) s)) 3 0.3296613489]
           ["to and fro between two rooms" 2 (fn [a s] (if (zero? a) (- 1 s) s)) 5 0.4356005055]
           ["against a wall" 2 (fn [a s] s) 2 0.3296613489]
           ["against a wall" 2 (fn [a s] s) 3 0.4356005055]
           ["against a wall" 2 (fn [a s] s) 6 0.5223075508]
           ["taking a number from three, twice" 4 (fn [a s] (if (zero? a) (- 3 s) s)) 3 0.3296613489]
           ["taking a number from three, four times" 4 (fn [a s] (if (zero? a) (- 3 s) s)) 5 0.4356005055]
           ["doubling zero" 4 (fn [a s] (if (zero? a) (mod (* 2 s) 4) s)) 3 0.4356005055]]
          :let [efes (fn [opts] (:efes (efe/rollout (never-tried n goes #{0}) (merge only-what-is-learned {:horizon horizon} opts))))]]
    (is (close? (- learned) ((efes {}) 0)) (str where ", " horizon " steps"))
    (is (close? (- learned) ((efes {:modality-weights {:shown 7.0}}) 0))
        (str where ", " horizon " steps, however much is wished for what is shown"))
    (when (<= horizon 5)
      (is (close? (- learned) ((efes {:open-loop? true :beam-width 1000}) 0))
          (str where ", " horizon " steps, all sequences")))))

;; What the agent sees of the place it gets to tells it for good where it was. It was
;; nearly sure of that, so this is H(.95) = 0.1985152433 nats.
(deftest the-first-step-counts-all-that-it-tells
  (doseq [[where goes] [["two rooms that look the same, each with its own yard" (fn [_ s] (case (int s) 1 0 2 3 s))]
                        ["one or two, times three" (fn [_ s] (mod (* 3 s) 4))]]
          :let [{:keys [candidate-scores]} (efe/rollout (never-tried 4 goes #{})
                                                        {:state-belief [0.0 0.95 0.05 0.0] :recognition 1.0 :horizon 2
                                                         :preferences {:shown [0.0 0.0]}})]]
    (is (close? 0.1985152433 (get-in candidate-scores [0 :terms :recognition-gain])) where)))

;; The first place is known, the next two are not. The table can not tell that the
;; second of them is another one, so it counts as if the first was tried again. That
;; is too little, but more than one lesson in all.
(deftest two-places-nobody-knows-teach-more-than-one
  (doseq [[where goes] [["walking on" (fn [a s] (if (zero? a) (min 3 (inc s)) s))]
                        ["adding three to a number below four" (fn [a s] (if (zero? a) (mod (+ 3 s) 4) s))]]
          :let [one (if (= 1 (goes 0 0)) #{1} #{3})
                two (if (= 1 (goes 0 0)) #{1 2} #{3 2})
                learned (fn [places] (- ((:efes (efe/rollout (never-tried 4 goes places) (merge only-what-is-learned {:horizon 3}))) 0)))]]
    (is (close? 0.1931471806 (learned one)) where)
    (is (close? 0.3296613489 (learned two)) where)))

;; The agent is at either of two places and does not move. A place teaches what is
;; left after the tries that it is likely to have had: half of one after one step.
;;   ln 2 - 1/2 + (0.1931471806 + 0.1365141683) / 2 = 0.3579778550
(deftest what-may-have-been-tried-teaches-less-in-a-sequence-too
  (doseq [[where places] [["two rooms" #{0 1}] ["even and odd" #{0 1 2 3}]]
          :let [n (count places)
                efes (:efes (efe/rollout (never-tried n (fn [_ s] s) places)
                                         (merge (dissoc only-what-is-learned :state)
                                                {:horizon 2 :open-loop? true :info-gain-weight 0.0
                                                 :state-belief (into [0.5 0.5] (repeat (- n 2) 0.0))})))]]
    (is (close? -0.3579778550 (efes 0)) where)))

(deftest never-claims-a-lesson-twice
  ;; Against counting the tries of every action in every state along each way
  (doseq [seed (range 4) prior [0.3 1.0]
          :let [m (assoc (random-model seed {:actions 2 :states 3 :outcomes 2 :prior prior}) :outcome-counts (vec (repeat 12 0.0)))
                prefs [0.0 0.4]
                learned (memoize (partial to-learn m))
                known (fn [s] (assoc [0.0 0.0 0.0] s 1.0))
                paid (memoize (fn [s a] (get-in (efe/step-efe m a (known s) prefs {}) [:terms :pragmatic-cost])))
                counted (fn counted [s a h tried]
                          (+ (paid s a) (- (learned a s (get tried [a s] 0)))
                             (if (= 1 h)
                               0.0
                               (* 0.9 (sum (fn [t] (* (nth (b/transition-probs m a s) t)
                                                      (apply min (map #(counted t % (dec h) (update tried [a s] (fnil inc 0))) (range 2)))))
                                           (range 3))))))]
          horizon [2 3 4]
          :let [{:keys [efes]} (efe/rollout m {:state 0 :preferences prefs :gamma 0.9 :horizon horizon
                                               :recognition (identity-rows 3)})]
          a (range 2)
          :let [right (counted 0 a horizon {})]]
    (if (= 2 horizon)
      (is (close? right (efes a)) [seed prior a])
      (is (< (- right 1e-9) (efes a)) [seed prior horizon a]))))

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

(defn- calls
  "How often `f` calls each of `parts` of the planner."
  [parts f]
  (let [counts (atom (zipmap parts (repeat 0)))]
    (with-redefs-fn (into {} (for [part parts :let [v (ns-resolve 'holon.agent.efe-sweep part) original @v]]
                               [v (fn [& args] (swap! counts update part inc) (apply original args))]))
      f)
    @counts))

;; What a plan costs. Lessons are counted along each way, and must not make a plan go
;; every way once more for each of them.
(deftest a-plan-does-not-grow-by-more-than-there-is-to-look-at
  (doseq [[where goes] {"rooms in a row" (fn [n a s] (min (dec n) (+ s a)))
                        "times two, three, ..." (fn [n a s] (mod (* s (+ 2 a)) n))}
          start [:sure :unsure]
          :let [plan (fn [states actions horizon & [more]]
                       (let [m (assoc (b/make-action-model {:actions actions :states states :outcomes 3 :prior 0.3})
                                      :observations 100
                                      :transition-counts (vec (for [a (range actions) s (range states) t (range states)]
                                                                (if (= t (goes states a s)) 2.0 0.0)))
                                      :outcome-counts (vec (for [_ (range actions) s (range states) o (range 3)] (if (= o (mod s 3)) 2.0 0.0))))
                             belief (if (= :sure start) (assoc (vec (repeat states 0.0)) 1 1.0) (vec (repeat states (/ 1.0 states))))]
                         (calls '[expected aware unaware]
                                #(efe/rollout m (merge {:state-belief belief :preferences [0.0 1.0 -1.0] :gamma 0.9
                                                        :horizon horizon :recognition 0.9} more)))))
                beliefs (fn [{:syms [aware unaware]}] (+ aware unaware))]]
    (testing (str where ", " start)
      (doseq [[states actions horizon] [[4 2 3] [8 2 3] [32 2 3] [8 3 3] [8 6 3] [8 2 2] [8 2 6] [8 2 12]]
              :let [left (dec (min horizon math/most-lessons))
                    ;; with h steps to go there may have been as many claims as steps, but no
                    ;; more than there are lessons
                    claims (reduce + (map #(min (inc left) (- horizon %)) (range (dec horizon))))]]
        (is (= (* actions actions states claims) ('expected (plan states actions horizon)))
            (str "each value of the table once for each action to begin with: " [states actions horizon])))
      (is (= (beliefs (plan 6 2 6 {:look-ahead 3 :parameter-novelty-weight 0.0 :transition-novelty-weight 0.0}))
             (beliefs (plan 6 2 6 {:look-ahead 3})))
          "to count the lessons takes no belief more than to learn nothing")
      (is (= 1 (count (distinct (map #(beliefs (plan 6 2 %)) [3 4 6 12]))))
          "beyond what is planned on beliefs, more steps are not more beliefs")
      (doseq [[states actions] [[4 2] [32 2] [8 4]]
              :let [width 16
                    unaware (fn unaware [ahead] (if (zero? ahead) 1 (inc (* actions (unaware (dec ahead))))))
                    aware (fn aware [ahead] (if (zero? ahead) 1 (inc (* actions (+ (unaware (dec ahead)) (* width (aware (dec ahead))))))))]]
        (is (<= 1 (beliefs (plan states actions 6)) (* actions (+ (unaware 2) (* width (aware 2)))))
            (str "no more beliefs than are told apart, whatever the number of states: " [states actions]))))))
