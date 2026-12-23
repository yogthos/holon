(ns holon.agent.frame-plan-test
  "Needs decide where to go, and the map of the frame how to get there."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.efe-math]
            [holon.agent.frame-plan :as fp]
            [holon.agent.grounding :as grounding]
            [holon.columns.frame-tracker :as ft]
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

(deftest the-sweep-agrees-with-trying-every-path
  (let [r (rng/make-rng 3)
        places (into {} (for [i (range 6)]
                          [i {:sensed [i] :next (into {} (for [a names] [a (rng/next-int! r 6)]))}]))
        outcomes (reduce (fn [o [i k]] (fp/observe o [i] {:need/energy k})) (fp/make-outcomes)
                         (for [i (range 6) _ (range 5)] [i (rng/next-int! r 3)]))
        prefs {:need/energy (mapv #(Math/log %) [0.1 0.3 0.6])}
        opts {:preferences prefs :gamma 0.5}
        {:keys [here actions]} (fp/outlook outcomes {:here {0 1.0} :places places} model opts (zipmap names (range)))
        cost (into {} (for [i (range 6) :let [c {:here {0 1.0} :places {0 {:sensed [0] :next {:north 0}} 1 {:sensed [i] :next {}}}}]]
                        [i (get-in (fp/outlook outcomes (assoc-in c [:places 0 :next :north] 1) model opts {:north 0})
                                   [:actions 0 :step :terms :total-efe])]))
        ;; every path of eight actions; what comes later is at most 0.5^8 of it
        best (fn best [k depth]
               (if (zero? depth) 0.0
                   (reduce min (for [to (vals (get-in places [k :next]))]
                                 (+ (cost to) (* 0.5 (best to (dec depth))))))))
        largest (reduce max (map #(Math/abs (double %)) (vals cost)))]
    (is (= 4 (count actions)))
    (is (<= (Math/abs (- here (best 0 8))) (* largest 2.0 (Math/pow 0.5 8))))))
