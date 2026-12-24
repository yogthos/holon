(ns holon.columns.oriented-map-test
  "Maps where some actions change what the others do. The tracker is not told
  which, nor that there is anything like space."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.arrays]
            [holon.columns.frame-tracker :as ft]
            [holon.rng :as rng]))

(defn- looks-of [r poses pool] (into {} (map (fn [p] [p (rng/next-int! r pool)])) poses))

(defn body
  "Rooms seen by a body that turns and walks. A pose is [room x y heading],
  and every pose has a look of its own."
  [seed rooms side]
  (let [r (rng/make-rng seed)
        looks (looks-of r (for [room (range rooms) x (range side) y (range side) h (range 4)] [room x y h]) 20)]
    {:r r :looks looks :start [0 3 3 0] :actions [:left :right :forward :forward]
     :go (fn [[room x y h :as p] action]
           (case action
             :left [room x y (mod (dec h) 4)]
             :right [room x y (mod (inc h) 4)]
             :forward (let [[dx dy] ([[0 1] [1 0] [0 -1] [-1 0]] h) to [room (+ x dx) (+ y dy) h]]
                        (if (looks to) to p))))}))

(defn- reading
  "Not a space at all: following a chain of calls, towards the callers or the
  callees. A pose is [function which-way]."
  [seed n]
  (let [r (rng/make-rng seed) looks (looks-of r (for [f (range n) way [0 1]] [f way]) 15)]
    {:r r :looks looks :start [(quot n 2) 0] :actions [:flip :follow :follow]
     :go (fn [[f way :as p] action]
           (case action
             :flip [f (- 1 way)]
             :follow (let [to [(+ f (if (zero? way) 1 -1)) way]] (if (looks to) to p))))}))

(defn sensed [{:keys [looks]} pose] (let [i (looks pose)] (vec (range (* 5 i) (* 5 (inc i))))))

(defn act
  "Take random actions until `done?` holds for the tracker and the number of
  steps. Returns the tracker, the pose, and how many predictions of a change
  were right and wrong."
  [{:keys [r go actions] :as world} tracker pose done?]
  (loop [t tracker p pose i 0 tally {true 0 false 0}]
    (if (done? t i)
      {:tracker t :pose p :tally tally :steps i}
      (let [a (actions (rng/next-int! r (count actions))) q (go p a) guess (first (ft/imagine t [a]))]
        (recur (ft/observe t a (sensed world q)) q (inc i)
               (if (and guess (not= p q)) (update tally (= (set guess) (set (sensed world q))) inc) tally))))))

(defn- explore [world seed steps]
  (act world (ft/observe (ft/make-tracker {:seed seed}) nil (sensed world (:start world)))
       (:start world) (fn [_ i] (= i steps))))

(defn- arrives?
  "Whether the way the map shows to a certain look leads there in the world."
  [{:keys [go] :as world} tracker pose goal]
  (let [goal (sensed world goal)]
    (when-let [path (ft/route tracker #(= goal %))]
      (= goal (sensed world (reduce go pose path))))))

(defn- some-poses [{:keys [r looks]} n]
  (let [all (vec (sort (keys looks)))] (repeatedly n #(all (rng/next-int! r (count all))))))

(deftest a-map-has-orientations
  (doseq [[what world steps headings] [["a room" (body 31 1 7) 1800 4]
                                       ["a chain of calls" (reading 21 24) 1200 2]]]
    (let [{:keys [tracker pose tally]} (explore world 31 steps)
          {:keys [tracker pose]} (act world tracker pose (fn [t i] (or (ft/located? t) (= i 80))))
          places (reduce + (map count (vals (:places tracker))))]
      (println "oriented map," what "- headings" (:headings (:learner tracker)) "poses" places "of"
               (count (:looks world)) "predictions" tally)
      (testing what
        (is (= headings (:headings (:learner tracker))))
        (is (= 1 (count (:frames tracker))))
        (is (<= (* 0.9 (count (:looks world))) places (count (:looks world))) "each pose once")
        (is (< 200 (get tally true)))
        (is (<= (* 50 (get tally false)) (get tally true)))
        (is (every? true? (map #(arrives? world tracker pose %) (doall (some-poses world 8)))))))))

(deftest it-finds-out-where-it-is-and-which-way-it-faces
  (let [world (body 31 2 5)
        ;; learn both rooms, coming to each without knowing how
        learned (reduce (fn [{:keys [tracker]} start]
                          (act world (ft/observe tracker nil (sensed world start)) start (fn [_ i] (= i 900))))
                        {:tracker (ft/make-tracker {:seed 31})}
                        [[0 2 2 0] [1 2 2 0]])
        tracker (:tracker learned)
        ;; where a pose of the world is on the map, by its room and heading
        results (doall
                 (for [start (some-poses world 12)]
                   (let [{:keys [pose steps] t :tracker}
                         (act world (ft/observe (holon.arrays/clone-value tracker) nil (sensed world start) false) start
                              (fn [t i] (or (ft/located? t) (= i 60))))]
                     {:steps steps :room (first pose) :frame (:frame t)
                      ;; what it expects from here tells whether it has the pose right
                      :right (when (ft/located? t)
                               (let [plans [[:left] [:right] [:forward] [:left :forward] [:right :forward :left]]]
                                 (every? (fn [plan]
                                           (let [guess (peek (ft/imagine t plan))]
                                             (or (nil? guess) (= guess (sensed world (reduce (:go world) pose plan))))))
                                         plans)))})))]
    (println "oriented map, waking up anywhere:" (mapv (juxt :room :frame :steps :right) results))
    (is (= 2 (count (:frames tracker))))
    (is (<= 11 (count (filter :right results))))
    (is (= 2 (count (set (map (juxt :room :frame) (filter :right results))))) "a frame for each room")))

(deftest two-maps-of-one-place-are-merged
  (let [world (body 31 1 5)
        {:keys [tracker pose]} (explore world 31 1300)
        before (count (:frames tracker))
        ;; as if it had not known this place
        begun (@#'ft/start-frame tracker (sensed world pose) (:now tracker))
        {:keys [tracker]} (act world begun pose (fn [_ i] (= i 300)))]
    (is (= 1 before))
    (is (= 2 (count (:frames begun))))
    (is (= 1 (count (:frames tracker))))
    (is (>= 100 (count (val (first (:places tracker))))) "without any place twice")))

(deftest everything-that-looks-like-this-is-recalled-at-once
  (let [world (body 31 1 5) {:keys [tracker]} (explore world 31 1300)
        by-look (group-by :sensed (mapcat vals (vals (:places tracker))))]
    (is (< 10 (count by-look)))
    (doseq [[look places] by-look]
      (is (= (count places) (count (@#'ft/recall tracker look)))))))
