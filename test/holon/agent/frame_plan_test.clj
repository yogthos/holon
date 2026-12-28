(ns holon.agent.frame-plan-test
  "Needs decide where to go, and the map of the frame how to get there."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.efe-math]
            [holon.agent.frame-plan :as fp]
            [holon.agent.grounding :as grounding]
            [holon.columns.frame-tracker :as ft]
            [holon.columns.oriented-map-test :as oriented]
            [holon.columns.frame-tracker-test :refer [compass look make-world wander]]
            [holon.region.belief :as belief]
            [holon.rng :as rng]))

(def names [:north :south :east :west])
(def needs [{:id :energy :setpoint 1.0 :range [0.8 1.0] :weight 1.0 :exponent 1.0}])
(def schema (grounding/make-outcome-schema needs [] {:factored? true :threshold 0.05}))
(def model (belief/make-action-model {:actions 4 :states 1 :outcome-schema schema
                                      :prior 1.0 :forget 1.0}))

(defn- two-rooms
  "Joined by one door. One place in the far room looks like nothing else."
  [seed]
  (update (make-world seed {:rooms 1 :sides [11 5] :pool 22}) :rooms
          (fn [[room]]
            [(-> (reduce dissoc room (for [y (range 5) :when (not= y 2)] [5 y]))
                 (update-vals #(mod % 20))
                 (assoc [9 4] 20))])))

(defn- outcome-at [effects world p]
  (grounding/encode-observation-outcome
   schema {:need-deltas {:energy (get effects ((get-in world [:rooms 0]) p) 0.0)}}))

(defn- explored
  "The map after wandering about, and what was experienced, for each of several
  `effects` of what is met."
  [world effects steps]
  (let [outcomes (atom (mapv (fn [_] (fp/make-outcomes)) effects))
        {:keys [tracker]} (wander world compass (ft/make-tracker)
                                  {:steps steps :at [2 2]
                                   :on-step (fn [{:keys [to]}]
                                              (swap! outcomes
                                                     (partial mapv #(fp/observe %2 (look world 0 to)
                                                                                (outcome-at %1 world to))
                                                              effects)))})]
    (mapv #(hash-map :tracker tracker :outcomes %) @outcomes)))

(defn- found
  "Wander, without learning, until the agent knows it is in the near room."
  [world tracker]
  (loop [t (ft/observe tracker nil (look world 0 [1 1]) false) at [1 1] i 0]
    (if (or (= i 80) (and (ft/located? t) (< (first at) 4)))
      [t at]
      (let [a (names (rng/next-int! (:r world) 4))
            to (mapv + at (compass a)) to (if (contains? ((:rooms world) 0) to) to at)]
        (recur (ft/observe t a (look world 0 to) false) to (inc i))))))

(defn- decide [tracker outcomes energy]
  (let [prefs (grounding/log-preferences
               (grounding/preferences-from-needs schema needs {:energy energy}
                                                 {:outcome-sizes {:energy {1 {:n 1 :mean 0.5} -1 {:n 1 :mean -0.5}}}}))
        opts (merge {:state 0 :preferences prefs}
                    holon.agent.efe-math/no-parameter-learning)
        ahead (fp/outlook outcomes (ft/chart tracker) model opts (zipmap names (range)))]
    (efe/select-action model (cond-> opts ahead (assoc :outlook ahead)))))

(defn- walk
  "Follow the best action for `steps`, or until `goal`. All actions look the
  same to an agent that is lost, and it tries any."
  [world {:keys [tracker outcomes]} energy steps goal]
  (let [[t at] (found world tracker)]
    (loop [t t at at path [at]]
      (if (or (= at goal) (< steps (count path)))
        {:path path :arrived? (= at goal)}
        (let [a (names (if (ft/chart t)
                         (:chosen (decide t outcomes energy))
                         (rng/next-int! (:r world) 4)))
              to (mapv + at (compass a)) to (if (contains? ((:rooms world) 0) to) to at)]
          (recur (ft/observe t a (look world 0 to) false) to (conj path to)))))))

(defn- distance
  "Steps from `from` to `to` in the real world, not entering `avoid`."
  [{:keys [rooms]} from to avoid]
  (loop [front #{from} seen #{from} n 0]
    (cond (front to) n
          (empty? front) nil
          :else (let [front (set (for [p front m (vals compass) :let [q (mapv + p m)]
                                       :when (and (contains? (rooms 0) q) (not (seen q)) (not (avoid q)))] q))]
                  (recur front (into seen front) (inc n))))))

(deftest a-need-sends-the-agent-to-where-it-was-met
  (doseq [seed [31 50]]
    (let [world (two-rooms seed)
          [memory] (explored world [{20 0.5}] 1500)
          hungry (walk world memory 0.1 25 [9 4])
          shortest (distance world (first (:path hungry)) [9 4] #{})
          sated (walk world memory 1.0 25 [9 4])
          naive (walk world (assoc memory :outcomes (fp/make-outcomes)) 0.1 25 [9 4])]
      (println "frame plan" seed "hungry:" (dec (count (:path hungry))) "steps, shortest" shortest
               "| sated arrives:" (:arrived? sated) "| never experienced it arrives:" (:arrived? naive))
      (is (:arrived? hungry))
      (is (<= (dec (count (:path hungry))) (+ 2 shortest)))
      (is (not (:arrived? sated)))
      (is (not (:arrived? naive))))))

(deftest harm-on-the-way-is-avoided-if-there-is-another-way
  (let [world (assoc-in (two-rooms 33) [:rooms 0 [7 2]] 21)
        world (assoc-in world [:rooms 0 [8 3]] 21)
        memories (explored world [{20 0.5} {20 0.5 21 -0.5}] 1500)
        traps #{[7 2] [8 3]}
        paths (for [memory memories] (walk world memory 0.1 30 [9 4]))]
    (println "frame plan, traps entered when harmless / harmful:"
             (map #(count (filter traps (:path %))) paths) "steps" (map (comp dec count :path) paths))
    (is (every? :arrived? paths))
    (is (zero? (count (filter traps (:path (second paths))))))))

(defn- line-chart
  "Places 0..n-1 in a row, the last one leading off the map."
  [n]
  {:here {1 1.0}
   :places (into {} (for [i (range n)]
                      [i {:sensed [i] :next {:west (if (zero? i) 0 (dec i))
                                             :east (if (= i (dec n)) :unmapped (inc i))}}]))})

(deftest unknown-places-are-worth-a-look-while-the-agent-can-learn
  (let [known (reduce (fn [o i] (nth (iterate #(fp/observe % [i] {:need/energy 1}) o) 20))
                      (fp/make-outcomes) (range 5))
        prefs {:need/energy (vec (repeat 3 (Math/log (/ 1.0 3.0))))}
        efes (fn [opts]
               (let [{:keys [actions]} (fp/outlook known (line-chart 5) model
                                                   (merge {:preferences prefs} opts) {:west 0 :east 1})]
                 (mapv (fn [a] (+ (get-in actions [a :step :terms :total-efe])
                                  (* 0.95 (get-in actions [a :ahead])))) [0 1])))
        [west east] (efes {})
        [west' east'] (efes holon.agent.efe-math/no-parameter-learning)]
    (is (< east west) "towards the edge of the map")
    (is (< (- west' east') (- west east)) "less so if nothing can be learned")))

(defn- teaches
  "What one more outcome teaches about these concentrations after `tries` others,
  going through all that those may be."
  [alphas tries]
  (if (zero? tries)
    (holon.agent.efe-math/dirichlet-novelty alphas)
    (let [total (reduce + alphas)]
      (reduce + (map-indexed (fn [o a] (* (/ a total) (teaches (update alphas o + 1.0) (dec tries)))) alphas)))))

(deftest the-sweep-agrees-with-trying-every-path
  (let [r (rng/make-rng 3)
        places (into {} (for [i (range 6)]
                          [i {:sensed [i] :next (into {} (for [a names] [a (rng/next-int! r 6)]))}]))
        outcomes (reduce (fn [o [i k]] (fp/observe o [i] {:need/energy k})) (fp/make-outcomes)
                         (for [i (range 6) _ (range 5)] [i (rng/next-int! r 3)]))
        prefs {:need/energy (mapv #(Math/log %) [0.1 0.3 0.6])}
        opts {:preferences prefs :gamma 0.5}
        {:keys [here actions]} (fp/outlook outcomes {:here {0 1.0} :places places} model opts (zipmap names (range)))
        arrive (fn [opts i]
                 (get-in (fp/outlook outcomes {:here {0 1.0} :places {0 {:sensed [0] :next {:north 1}} 1 {:sensed [i] :next {}}}}
                                     model opts {:north 0})
                         [:actions 0 :step]))
        cost (into {} (for [i (range 6)]
                        [i (get-in (arrive (merge opts holon.agent.efe-math/no-parameter-learning) i) [:terms :total-efe])]))
        ;; five outcomes were met at every place, and one more is held from before
        lesson (into {} (for [i (range 6) :let [alphas (mapv #(* 6.0 %) (:need/energy (:outcome-dist (arrive opts i))))]]
                          [i (mapv #(teaches alphas %) (range 4))]))
        ;; every path of eight actions, and every way to count what they teach, the
        ;; k-th lesson as after k others; what comes later is at most 0.5^8 of it
        best (fn best
               ([price at depth] (best price at depth 0))
               ([price at depth k]
                (if (zero? depth) 0.0
                    (reduce min (for [[a to] (get-in places [at :next]) taught (if (< k 4) [nil (get-in lesson [to k])] [nil])]
                                  (+ (price a 0.0) (cost to) (- (or taught 0.0))
                                     (* 0.5 (best price to (dec depth) (if taught (inc k) k)))))))))
        largest (reduce max (map #(Math/abs (double %)) (vals cost)))]
    (is (= 4 (count actions)))
    (is (<= (Math/abs (- here (best {} 0 8))) (* largest 2.0 (Math/pow 0.5 8))))
    (testing "also if actions have a price"
      (let [opts (assoc opts :costs {0 1.0 2 0.3} :intrinsic-bonus [0.0 0.2 0.0 0.0])
            {:keys [here]} (fp/outlook outcomes {:here {0 1.0} :places places} model opts (zipmap names (range)))]
        (is (<= (Math/abs (- here (best {:north 1.0 :south -0.2 :east 0.3} 0 8)))
                (* (+ 1.0 largest) 2.0 (Math/pow 0.5 8))))))))

(deftest a-need-sends-an-agent-that-turns-too
  ;; food looks like nothing else, from any side
  (let [food [0 5 5] food? #(= food (pop %))
        {:keys [go start r actions] :as world}
        (update (oriented/body 34 1 6) :looks into (map (fn [h] [(conj food h) 20]) (range 4)))
        ate (fn [from to] (grounding/encode-observation-outcome
                           schema {:need-deltas {:energy (if (and (food? to) (not= from to)) 0.5 0.0)}}))
        names [:left :right :forward]
        model (belief/make-action-model {:actions 3 :states 1 :outcome-schema schema :prior 1.0 :forget 1.0})
        [tracker outcomes pose]
        (loop [i 0 p start o (fp/make-outcomes) t (ft/observe (ft/make-tracker {:seed 34}) nil (oriented/sensed world start))]
          (if (= i 2200) [t o p]
              (let [a (actions (rng/next-int! r (count actions))) q (go p a) s (oriented/sensed world q)]
                (recur (inc i) q (fp/observe o s (ate p q)) (ft/observe t a s)))))
        steps-to (fn [from] (loop [front #{from} seen #{from} n 0]
                              (if (some food? front) n
                                  (let [next-front (set (remove seen (for [p front a names] (go p a))))]
                                    (recur next-front (into seen next-front) (inc n))))))
        prefs (fn [energy]
                (grounding/log-preferences
                 (grounding/preferences-from-needs
                  schema needs {:energy energy}
                  {:outcome-sizes {:energy {1 {:n 1 :mean 0.5} -1 {:n 1 :mean -0.5}}}})))
        decide (fn [t energy]
                 (let [opts (merge {:state 0 :preferences (prefs energy)} holon.agent.efe-math/no-parameter-learning)
                       ahead (fp/outlook outcomes (ft/chart t) model opts (zipmap names (range)))]
                   (names (:chosen (efe/select-action model (cond-> opts ahead (assoc :outlook ahead)))))))
        away? (fn [p] (< 5 (long (steps-to p))))
        walk (fn [energy tracker pose]
               (let [shortest (steps-to pose)]
                 (loop [t tracker p pose n 0]
                   (if (or (food? p) (= n (+ 6 (long shortest)))) {:arrived? (food? p) :steps n :shortest shortest}
                       (let [a (if (ft/chart t) (decide t energy) (names (rng/next-int! r 3))) q (go p a)]
                         (recur (ft/observe t a (oriented/sensed world q) false) q (inc n)))))))
        ;; wander on between walks, so that each begins elsewhere
        begin (reductions (fn [[t p] _]
                            (let [{t' :tracker p' :pose}
                                  (loop [t t p p i 0]
                                    (if (or (= i 300) (and (< 20 i) (ft/located? t) (away? p))) {:tracker t :pose p}
                                        (let [a (actions (rng/next-int! r (count actions))) q (go p a)]
                                          (recur (ft/observe t a (oriented/sensed world q) false) q (inc i)))))]
                              [t' p']))
                          [tracker pose] (range 8))
        hungry (mapv (fn [[t p]] (walk 0.1 t p)) (rest begin))
        sated (mapv (fn [[t p]] (walk 1.0 t p)) (rest begin))]
    (println "frame plan, turning: hungry [steps shortest]" (mapv (juxt :steps :shortest :arrived?) hungry)
             "| sated arrive" (count (filter :arrived? sated)))
    (is (<= 7 (count (filter :arrived? hungry))))
    (is (<= (reduce + (map :steps hungry)) (+ 8 (reduce + (map :shortest hungry)))))
    (is (< (count (filter :arrived? sated)) (count (filter :arrived? hungry))))))

(deftest what-looks-alike-but-does-otherwise-is-told-apart
  ;; 19 of 20 inputs are shared, which is enough to take one for the other.
  ;; Other looks have none of them, so that sharing them says something.
  (let [plain (vec (range 20)) alike (assoc plain 19 20) food (assoc plain 19 30)
        counts (fn [o look] (get-in o [:looks look :counts :need/energy]))
        see (fn [o look outcome n] (nth (iterate #(fp/observe % look {:need/energy outcome}) o) n))
        begin (reduce (fn [o i] (see o (vec (range (* 100 i) (+ 20 (* 100 i)))) 1 20)) (fp/make-outcomes) (range 1 6))]
    (doseq [[order o] [["food last" (-> begin (see plain 1 20) (see alike 1 5) (see food 2 5))]
                       ["food first" (-> begin (see food 2 5) (see plain 1 20) (see alike 1 5))]]]
      (testing order
        (is (= {2 5} (counts o food)))
        (is (= 7 (count (:looks o))) "the two that lead to the same are one")
        (is (= {1 25} (counts o plain)))))
    (testing "one and the same look may lead to different things"
      (is (= {1 3 2 3} (counts (-> (fp/make-outcomes) (see plain 1 3) (see plain 2 3)) plain))))))

(deftest a-lost-agent-looks-first-if-it-matters
  ;; A junction with an arm to each side, in two rooms that look the same. Only
  ;; a sign next to the junction differs. Food is at the end of one arm.
  (let [steps (range -3 4)
        room (fn [id sign food]
               (into {[id :sign] {:sensed [sign] :next {:west [id :sign] :east [id :sign] :up [id 0] :down [id :sign]}}}
                     (for [x steps]
                       [[id x] {:sensed [(cond (= x food) 5 (= 3 (abs (long x))) 4 :else 0)]
                                :next {:west [id (max -3 (dec (long x)))] :east [id (min 3 (inc (long x)))]
                                       :up [id x] :down (if (zero? (long x)) [id :sign] [id x])}}])))
        chart (fn [food-b & {:keys [here] :or {here {[:a 0] 0.5 [:b 0] 0.5}}}]
                {:here here :sensed [0] :places (merge (room :a 1 3) (room :b 2 food-b))})
        known (reduce (fn [o [look energy]] (nth (iterate #(fp/observe % [look] {:need/energy energy}) o) 30))
                      (fp/make-outcomes) {0 1 1 1 2 1 4 1 5 2})
        opts (merge {:preferences {:need/energy (mapv #(Math/log (double %)) [0.05 0.15 0.8])}}
                    holon.agent.efe-math/no-parameter-learning)
        best (fn [chart opts]
               (let [actions [:west :east :up :down]
                     out (:actions (fp/outlook known chart model opts (zipmap actions (range))))]
                 (apply min-key (fn [a] (let [{:keys [step ahead]} (out (.indexOf actions a))]
                                          (+ (get-in step [:terms :total-efe]) (* 0.95 ahead))))
                        actions)))]
    (is (= :down (best (chart -3) opts)) "the sign tells which arm")
    (is (= :east (best (chart 3) opts)) "the same arm in both, so why look")
    (is (= :east (best (chart -3 :here {[:a 0] 1.0}) opts)) "nothing to find out")
    (is (= :down (best (chart 3) (assoc opts :parameter-novelty-weight 1.0e-6 :info-gain-weight 5.0)))
        "unless it learns, so that knowing is worth something by itself")))

(deftest a-way-that-was-walked-is-preferred
  ;; food at 3. East: over 1 by a step never taken. West: over 2, all walked
  (let [known (-> (reduce (fn [o i] (nth (iterate #(fp/observe % [i] {:need/energy 1}) o) 30)) (fp/make-outcomes) [0 1 2])
                  (as-> o (nth (iterate #(fp/observe % [3] {:need/energy 2}) o) 30)))
        opts {:preferences {:need/energy [(Math/log 0.05) (Math/log 0.15) (Math/log 0.8)]} :parameter-novelty-weight 0.0}
        places (fn [p] {0 {:sensed [0] :next {:west 2 :east 1}}
                        1 {:sensed [1] :next {:west 0 :east 3} :untried (if p {:east p} {})}
                        2 {:sensed [2] :next {:west 3 :east 0}}
                        3 {:sensed [3] :next {:west 3 :east 3}}})
        ahead (fn [p] (let [{:keys [actions]} (fp/outlook known {:here {0 1.0} :places (places p)} model opts {:west 0 :east 1})]
                        (- (double (get-in actions [1 :ahead])) (double (get-in actions [0 :ahead])))))
        on-the-map (fn [chart goal] (with-redefs [ft/located? (constantly true) ft/chart (constantly chart)] (ft/route {} goal)))
        food #(= [3] %)]
    (is (< (abs (ahead nil)) 1.0e-6) "both ways are as good on the map")
    (is (< 0.0 (ahead 0.05) (ahead 0.5)) "the more doubtful, the worse")
    (is (= [:west :west] (on-the-map {:here {0 1.0} :places (places 0.05)} food)))
    (testing "a much shorter way is tried all the same"
      (let [long-way (into {0 {:sensed [0] :next {:west 1 :east 9} :untried {:east 0.05}} 9 {:sensed [3] :next {}}}
                           (for [i (range 1 9)] [i {:sensed [i 7] :next {:west (inc i)}}]))]
        (is (= [:east] (on-the-map {:here {0 1.0} :places long-way} food)))))))

(deftest a-doubted-wall-is-tried-when-there-is-nothing-better
  (let [known (reduce (fn [o i] (nth (iterate #(fp/observe % [i] {:need/energy 1}) o) 30)) (fp/make-outcomes) (range 5))
        opts {:preferences {:need/energy (vec (repeat 3 (Math/log (/ 1.0 3.0))))}}
        chart (fn [doubt]
                {:here {0 1.0}
                 :places {0 {:sensed [0] :next {:west 0 :east 1} :perhaps {:west [:unmapped doubt]}}
                          1 {:sensed [1] :next {:west 0 :east 1}}
                          2 {:sensed [2] :next {:west 1 :east 1}}}})
        gain (fn [doubt]
               (let [{:keys [actions]} (fp/outlook known (chart doubt) model opts {:west 0 :east 1})
                     efe (fn [a] (+ (get-in actions [a :step :terms :total-efe]) (* 0.95 (get-in actions [a :ahead]))))]
                 (- (efe 1) (efe 0))))]
    (is (< (gain 0.0) 0.01) "a sure wall is worth nothing")
    (is (< (gain 0.05) (gain 0.3)))
    (is (pos? (gain 0.3)))
    ;; what a place looks like is worth at most log 4 with three known looks,
    ;; however often the wall could be tried
    (is (< (gain 0.3) (* 0.3 (+ (Math/log 4.0) 1.0))))))

(deftest what-is-off-the-map-is-worth-more-the-less-one-can-guess
  (let [known (reduce (fn [o i] (nth (iterate #(fp/observe % [i] {:need/energy 1}) o) 30)) (fp/make-outcomes) (range 5))
        prefs {:need/energy (vec (repeat 3 (Math/log (/ 1.0 3.0))))}
        gain (fn [chart opts]
               (let [{:keys [actions]} (fp/outlook known chart model (merge {:preferences prefs} opts) {:west 0 :east 1})
                     efe (fn [a] (+ (get-in actions [a :step :terms :total-efe]) (* 0.95 (get-in actions [a :ahead]))))]
                 (- (efe 0) (efe 1))))
        varied (line-chart 5)
        dull (update varied :places update-vals #(assoc % :sensed [0]))]
    (is (< 0.0 (gain dull {}) (gain varied {})))
    (is (< (Math/abs (gain varied holon.agent.efe-math/no-parameter-learning)) (gain varied {})))))

(deftest a-doubt-that-changes-nothing-changes-no-plan
  ;; The same way to a need twice, as on a map that may be mirrored. Nothing is
  ;; known of what comes after, and a wall there was never tried
  (let [chart (fn [& names]
                {:sensed [0] :here (zipmap (map #(vector % 0) names) [0.99 0.01])
                 :places (into {} (for [n names [i e] {0 {:next {:on [n 1] :stay [n 0]} :perhaps {:stay [:unmapped 0.0001]}}
                                                       1 {:next {:on [n 2] :stay [n 1]} :perhaps {:stay [:unmapped 0.0001]}}
                                                       2 {:next {:on [n 2] :stay [n 1]} :perhaps {:on [:unmapped 0.2]} :untried {:stay 0.2}}}]
                                    [[n i] (assoc e :at [i] :sensed [i])]))})
        outcomes (reduce (fn [o [sensed delta]] (nth (iterate #(fp/observe % [sensed] (grounding/encode-observation-outcome schema {:need-deltas {:energy delta}})) o) 9))
                         ;; enough sweeps for what is left to be rounding
                         (assoc-in (fp/make-outcomes) [:config :sweeps] 2000) [[0 -0.1] [1 -0.1] [2 0.5]])
        plan (fn [chart] (update-vals (:actions (fp/outlook outcomes chart model
                                                            (merge {:preferences {:need/energy (mapv #(Math/log (double %)) [0.05 0.15 0.8])}} holon.agent.efe-math/no-parameter-learning)
                                                            {:on 0 :stay 1})) :ahead))
        sure (plan (chart :a)) unsure (plan (chart :a :b))]
    (is (< (sure 0) (sure 1)) "there is something to go for")
    (is (every? (fn [[a v]] (< (Math/abs (- (double v) (double (unsure a)))) 1.0e-4)) sure))))

(defn- close? [a b] (< (Math/abs (- (double a) (double b))) 1.0e-5))

(defn- weigh
  "What the planner makes of :left and :right at place 0 of `places`, where all
  outcomes are as welcome and nothing is known of them. So arriving anywhere
  costs log 3 = 1.0986122887. With `:here` the agent may be at several places."
  [places {:keys [here] :or {here {0 1.0}} :as opts}]
  (let [opts (merge {:state 0 :actions [0 1] :gamma 0.6
                     :preferences {:need/energy (vec (repeat 3 (Math/log (/ 1.0 3.0))))}}
                    holon.agent.efe-math/no-parameter-learning (dissoc opts :here))
        outlook (fp/outlook (fp/make-outcomes) {:here here :places places} model opts {:left 0 :right 1})
        {:keys [method efes chosen]} (efe/select-action model (assoc opts :outlook outlook))]
    {:method method :efes (mapv efes [0 1]) :chosen ([:left :right] chosen)
     :ahead (mapv #(get-in outlook [:actions % :ahead]) [0 1])}))

(def fork
  "To the left all that is left to do is to go right again and again, and the
  other way round."
  {0 {:sensed [0] :next {:left 1 :right 2}}
   1 {:sensed [1] :next {:right 1}}
   2 {:sensed [2] :next {:left 2}}})

(def open-fork
  "Anything can be done anywhere."
  (update-vals {0 [1 2] 1 [1 1] 2 [2 2]} (fn [[left right]] {:sensed [0] :next {:left left :right right}})))

(defn- twice
  "The same map two times over, and an agent that can not tell which it is on."
  [places opts]
  (weigh (into {} (for [twin [:a :b] [k entry] places]
                    [[twin k] (update entry :next update-vals #(vector twin %))]))
         (assoc opts :here {[:a 0] 0.5 [:b 0] 0.5})))

(deftest what-there-is-to-learn-is-learned-once
  ;; Nothing is known of what any place does, and there is nothing else to gain. The
  ;; plan goes on for ever, but a place teaches less every time.
  (let [lesson (mapv #(teaches [(/ 1.0 3) (/ 1.0 3) (/ 1.0 3)] %) (range 8))
        in-all (fn [lessons] (reduce + (map * (iterate #(* 0.6 %) 1.0) lessons)))
        learned (fn [on places] (map - (:efes (on places {})) (:efes (on places {:parameter-novelty-weight 1.0}))))
        leads (fn [places] (update-vals places (fn [[sensed to]] {:sensed [sensed] :next {:left to :right to}})))]
    (doseq [[where places] {"against a wall" {0 [0 0]}
                            "to and fro between two rooms that look the same" {0 [0 1] 1 [0 0]}
                            "adding zero" {0 [0 0]}
                            "adding one by three, where only the sign shows" {0 [0 1] 1 [0 2] 2 [0 0]}}
            on [weigh twice]]
      (is (every? (partial close? (in-all (take 4 lesson))) (learned on (leads places))) where))
    (testing "of two that differ more, but no more than there is"
      (doseq [[where places] {"to and fro between two rooms" {0 [0 1] 1 [1 0]}
                              "even and odd" {0 [0 1] 1 [1 2] 2 [0 3] 3 [1 0]}}
              on [weigh twice]
              nats (learned on (leads places))]
        (is (<= (- (in-all (take 4 lesson)) 1.0e-6) nats (in-all (mapcat #(vector % %) lesson))) where)))))

(deftest an-action-costs-the-same-whenever-it-is-taken
  (testing "one dear step now is better than one after the other later"
    ;; for ever at 1: (2 + 1.0986122887) / (1 - 0.6) = 7.7465307217, at 2: 1.0986122887 / 0.4 = 2.7465307217
    ;; left  1.0986122887 + 0.6 * 7.7465307217, right 2 + 1.0986122887 + 0.6 * 2.7465307217
    (doseq [opts [{:costs {1 2.0}} {:costs [0.0 4.0] :cost-weight 0.5}]
            :let [{:keys [efes chosen]} (weigh fork opts)]]
      (is (every? true? (map close? [5.7465307217 4.7465307217] efes)) efes)
      (is (= :right chosen))))
  (testing "and what is worth something by itself is so on every step"
    ;; for ever at 1: (1.0986122887 - 0.5) / 0.4 = 1.4965307217
    ;; left  1.0986122887 + 0.6 * 1.4965307217, right 1.0986122887 - 0.5 + 0.6 * 2.7465307217
    (doseq [opts [{:intrinsic-bonus {1 0.5}} {:intrinsic-bonus [0.0 0.25] :intrinsic-weight 2.0}]
            :let [{:keys [efes chosen]} (weigh fork opts)]]
      (is (every? true? (map close? [1.9965307217 2.2465307217] efes)) efes)
      (is (= :left chosen))))
  (testing "also for an agent that does not know where it is"
    ;; the cheaper one is taken from then on: (1 + 1.0986122887) / 0.4 = 5.2465307217
    ;; left 1 + 1.0986122887 + 0.6 * 5.2465307217, right one more
    (doseq [on [weigh twice] :let [{:keys [efes]} (on open-fork {:costs {0 1.0 1 2.0}})]]
      (is (every? true? (map close? [5.2465307217 6.2465307217] efes)) efes)))
  (testing "and off the map"
    ;; 1 + 1.0986122887 on every step, wherever that is
    (let [{:keys [efes]} (weigh (assoc-in open-fork [0 :next :left] :unmapped) {:costs 1.0})]
      (is (every? true? (map close? [5.2465307217 5.2465307217] efes)) efes))))

(deftest a-cost-known-only-for-now-is-charged-once
  ;; for ever at 1 + 1.0986122887 a step is 5.2465307217, and now 3 more to the
  ;; left and 1 more to the right
  (doseq [on [weigh twice]
          :let [{:keys [efes chosen]} (on open-fork {:costs {0 1.0 1 2.0} :root-costs {0 3.0}})]]
    (is (every? true? (map close? [8.2465307217 6.2465307217] efes)) efes)
    (is (= :right chosen))))

(deftest a-first-step-is-no-better-for-taking-longer
  ;; Going on for ever at 10 + 1.0986122887 a step comes to 27.7465307217. If the
  ;; first step takes 3, that costs 20 more. What follows counts 0.216 instead of
  ;; 0.6, which only saves 10.6546677971.
  (let [at (fn [places opts] (:efes (weigh places (assoc opts :costs 10.0))))
        long-now {:root-action-durations {0 3.0 1 3.0}}]
    (is (every? true? (map close? [27.7465307217 27.7465307217] (at open-fork {}))))
    (is (every? true? (map <= (at open-fork {}) (at open-fork long-now))) (at open-fork long-now))
    (testing "and two that take as long are as good, on the map or not"
      (let [[left right :as efes] (at (update-in open-fork [0 :next] dissoc :left) long-now)]
        (is (close? left right) efes)))))

(deftest without-a-future-only-the-step-itself-counts
  (let [{:keys [efes ahead chosen]} (weigh open-fork {:gamma 0.0 :costs {1 2.0}})]
    (is (every? true? (map close? [1.0986122887 3.0986122887] efes)) efes)
    (is (every? true? (map close? [1.0986122887 1.0986122887] ahead)) "one more step, which does not count")
    (is (= :left chosen)))
  (testing "with what it tells of where the agent is"
    ;; To the right the two places look different, which tells log 2. An outcome
    ;; with 1/3 of an observation each teaches digamma(4/3) - digamma(2) + log 3
    ;; = -0.1320337800 - 0.4227843351 + 1.0986122887 = 0.5437941736, wherever.
    ;; left 1.0986122887 - 0.5437941736, right 0.6931471806 less
    (let [places (into {} (for [[twin sign] {:a [1] :b [2]}, [i sensed] {0 [0] 1 sign}]
                            [[twin i] {:sensed sensed :next {:left [twin i] :right [twin 1]}}]))
          at (fn [gamma] (:efes (weigh places {:here {[:a 0] 0.5 [:b 0] 0.5} :gamma gamma
                                               :parameter-novelty-weight 1.0 :transition-novelty-weight 1.0})))]
      (is (every? true? (map close? [0.5548181151 -0.1383290655] (at 0.0))) (at 0.0))
      (is (every? true? (map close? (at 1.0e-9) (at 0.0))) "as with next to none"))))
