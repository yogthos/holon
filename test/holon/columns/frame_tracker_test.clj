(ns holon.columns.frame-tracker-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.arrays :as arrays]
            [holon.columns.frame-tracker :as ft]
            [holon.columns.likeness :as likeness]
            [holon.rng :as rng]))

(def compass {:north [0 1] :south [0 -1] :east [1 0] :west [-1 0]})

(defn make-world
  "`rooms` rooms whose places each look like one of `pool` things."
  [seed {:keys [rooms sides pool]}]
  (let [r (rng/make-rng seed)
        places (reduce (fn [ps n] (vec (for [p ps x (range n)] (conj p x)))) [[]] sides)]
    {:r r :sides sides
     :looks (vec (repeatedly pool #(vec (sort (rng/sample-indices r 150 10)))))
     :rooms (vec (repeatedly rooms (fn [] (into {} (map (fn [p] [p (rng/next-int! r pool)])) places))))}))

(defn look [{:keys [looks rooms]} room p] (looks ((rooms room) p)))

(defn wander
  "Move at random for `steps`. Every `jump` steps, if given, the agent finds
  itself somewhere in the next room. Calls `on-step` with what the tracker
  imagined, the tracker after the move, the action, and where it went from and
  to."
  [{:keys [r rooms sides] :as world} actions tracker {:keys [steps jump on-step room at]
                                                     :or {room 0 on-step (fn [& _])}}]
  (let [names (vec (sort (keys actions)))
        somewhere (fn [] (mapv #(rng/next-int! r %) sides))
        start (or at (somewhere))]
    (loop [i 1 room room p start t (ft/observe tracker nil (look world room start))]
      (cond
        (> i steps) {:tracker t :room room :at p}
        (and jump (zero? (rem i jump)))
        (let [room (rem (inc room) (count rooms)) p (somewhere)]
          (recur (inc i) room p (ft/observe t nil (look world room p))))
        :else
        (let [a (names (rng/next-int! r (count names)))
              to (mapv + p (actions a)) to (if (contains? (rooms room) to) to p)
              guess (first (ft/imagine t [a]))
              t' (ft/observe t a (look world room to))]
          (on-step {:guess guess :after t' :room room :action a :from p :to to})
          (recur (inc i) room to t'))))))

(defn- score
  "Predictions of moves that were not blocked, to places seen before. Kept
  apart are moves never made from that place."
  [world]
  (let [tally (atom {}) made (atom #{}) seen (atom #{})]
    {:tally tally
     :on-step (fn [{:keys [guess after room action from to]}]
                (when (and guess (not= from to) (@seen [room to]))
                  (swap! tally update [(if (@made [room from action]) :repeated :new)
                                       (= (set guess) (set (look world room to)))]
                         (fnil inc 0)))
                (when (:frame after)
                  (swap! made conj [room from action]) (swap! seen conj [room to])))}))

(deftest moves-never-made-are-predicted
  (doseq [[what actions world steps]
          [["a room" compass {:rooms 1 :sides [8 8] :pool 20} 900]
           ["a line" {:next [1] :previous [-1]} {:rooms 1 :sides [30] :pool 15} 900]
           ["a cube" {:n [0 1 0] :s [0 -1 0] :e [1 0 0] :w [-1 0 0] :up [0 0 1] :down [0 0 -1]}
            {:rooms 1 :sides [4 4 4] :pool 20} 1300]]]
    (let [world (make-world 1 world) {:keys [tally on-step]} (score world)
          {:keys [tracker]} (wander world actions (ft/make-tracker) {:steps steps :on-step on-step})
          {right [:new true] wrong [:new false] :or {right 0 wrong 0}} @tally]
      (println "frame tracker," what "- predictions" @tally "frames" (count (:frames tracker)))
      (testing what
        (is (= 1 (count (:frames tracker))) "one room is one frame")
        (is (< 5 right))
        (is (<= (* 0.95 (+ right wrong)) right))
        (is (<= (* 0.95 (reduce + (vals @tally))) (+ right (get @tally [:repeated true] 0))))))))

(deftest walls-are-part-of-the-map
  (let [world (make-world 7 {:rooms 1 :sides [6 6] :pool 20})
        tally (atom {}) bumped (atom #{})
        {:keys [tracker]}
        (wander world compass (ft/make-tracker)
                {:steps 1100
                 :on-step (fn [{:keys [guess after action from to]}]
                            (when (= from to)
                              (when (and guess (@bumped [from action]))
                                (swap! tally update (= (set guess) (set (look world 0 from))) (fnil inc 0)))
                              (when (ft/located? after) (swap! bumped conj [from action]))))})
        right (get @tally true 0) wrong (get @tally false 0)]
    (println "frame tracker, walls bumped into before: right" right "wrong" wrong)
    (is (= 1 (count (:frames tracker))))
    (is (< 20 right))
    (is (<= (* 0.9 (+ right wrong)) right) "imagining does not go through known walls")
    (testing "and forgotten when the way is free"
      (let [open (assoc-in world [:rooms 0] (merge (get-in world [:rooms 0])
                                                   (into {} (for [y (range 6)] [[6 y] (mod (* 3 y) 20)]))))
            guesses (atom {})]
        (wander open compass tracker
                {:steps 1100
                 :on-step (fn [{:keys [guess from to]}]
                            (when (and guess (= [5 6] (mapv first [from to])))
                              (swap! guesses assoc (second from)
                                     (= (set guess) (set (look open 0 to))))))})
        (is (<= 4 (count (filter true? (vals @guesses)))))))))

(deftest rooms-are-told-apart-and-known-again
  (let [results
        (for [seed [2 3 5]]
          (let [world (make-world seed {:rooms 2 :sides [8 8] :pool 20})
                named (atom {})
                {:keys [tracker]} (wander world compass (ft/make-tracker {:seed seed})
                                          {:steps 2100 :jump 300
                                           :on-step (fn [{:keys [after room]}]
                                                      (when (ft/located? after)
                                                        (swap! named update-in [(:frame after) room] (fnil inc 0))))})]
            ;; a jump soon after a frame was begun leaves a stray one behind
            [(count (filter #(< 20 (reduce + (vals %))) (vals @named))) @named]))]
    (println "frame tracker, two rooms: [frames {frame {room steps}}]" (vec results))
    (is (<= 2 (count (filter #(= 2 (first %)) results))) "mostly one frame per room")
    (doseq [[_ named] results [_ by-room] named]
      (is (<= (* 0.97 (reduce + (vals by-room))) (reduce max (vals by-room)))
          "no frame stands for both rooms"))))

(deftest a-small-room-is-a-frame-too
  (let [world (make-world 8 {:rooms 2 :sides [3 3] :pool 20})
        named (atom {})]
    (wander world compass (ft/make-tracker)
            {:steps 1200 :jump 200
             :on-step (fn [{:keys [after room]}]
                        (when (ft/located? after) (swap! named update-in [(:frame after) room] (fnil inc 0))))})
    (println "frame tracker, two small rooms" @named)
    (is (= 2 (count @named)))
    (is (every? #(= 1 (count %)) (vals @named)))))

(deftest a-place-that-changed-is-learned-again
  (let [world (make-world 5 {:rooms 1 :sides [6 6] :pool 20})
        {:keys [tracker at]} (wander world compass (ft/make-tracker) {:steps 900})
        place [3 3]
        changed (update-in world [:rooms 0 place] #(mod (+ 7 %) 20))
        guesses (atom [])]
    (wander changed compass tracker
            {:steps 700 :at at
             :on-step (fn [{:keys [guess from to]}]
                        (when (and guess (= place to) (not= from to)) (swap! guesses conj (set guess))))})
    (is (= (set (look world 0 place)) (first @guesses)) "what used to be there is expected first")
    (is (= (set (look changed 0 place)) (peek @guesses)) "and what is there now in the end")))

(deftest things-that-change-do-not-make-it-lost
  ;; ten of 36 places turn into something else now and then, by themselves
  (let [{:keys [r looks rooms]} (make-world 1 {:rooms 1 :sides [6 6] :pool 40})
        places (vec (sort (keys (first rooms))))
        restless (set (take 10 (sort-by (fn [_] (rng/next-double! r)) places)))
        names (vec (sort (keys compass))) steps 1600]
    (loop [i 0 room (first rooms) p [2 2] t (ft/observe (ft/make-tracker) nil (looks (room [2 2]))) known 0]
      (if (< i steps)
        (let [room (reduce (fn [m q] (if (< (rng/next-double! r) 0.02) (assoc m q (rng/next-int! r 40)) m)) room (sort restless))
              a (names (rng/next-int! r 4)) to (mapv + p (compass a)) to (if (contains? room to) to p)
              t (ft/observe t a (looks (room to)))]
          (recur (inc i) room to t (if (and (< (quot steps 2) i) (ft/located? t)) (inc known) known)))
        (let [share (/ (double known) (quot steps 2))
              still (into {} (map (juxt :at :lasts)) (vals (:places (ft/chart t))))
              mean (fn [xs] (/ (double (reduce + xs)) (count xs)))
              ages (vals (get-in t [:places (:frame t)]))]
          (println "ten of 36 places change: knows where it is" share)
          (is (< 0.55 share) "it was 0.49, on three maps, when a place was taken to stay as it is")
          (is (= 1 (count (:places t))) "one room, one map")
          (is (= 36 (count still)))
          (is (every? #(<= 0.0 (double %) 1.0) (vals still)))
          (is (< 1 (count (filter #(pos? (long (:changed % 0))) ages))) "it saw places change")
          (is (< (mean (map #(/ (double (:changed % 0)) (max 1 (long (:watched % 0)))) (filter #(zero? (long (:changed % 0))) ages)))
                 (mean (map #(/ (double (:changed % 0)) (max 1 (long (:watched % 0)))) (filter #(pos? (long (:changed % 0))) ages))))))))))

(deftest a-group-of-copies-is-of-one-frame
  ;; a walk on which places discovered from here lay in another frame, and were
  ;; looked for in this one
  (let [{:keys [r looks rooms]} (make-world 82 {:rooms 1 :sides [6 6] :pool 40})
        restless (set (take 10 (sort-by (fn [_] (rng/next-double! r)) (vec (sort (keys (first rooms)))))))
        names (vec (sort (keys compass)))]
    (loop [i 0 room (first rooms) p [2 2] t (ft/observe (ft/make-tracker) nil (looks (room [2 2])))]
      (if (< i 700)
        (let [room (reduce (fn [m q] (if (< (rng/next-double! r) 0.02) (assoc m q (rng/next-int! r 40)) m)) room (sort restless))
              a (names (rng/next-int! r 4)) to (mapv + p (compass a)) to (if (contains? room to) to p)]
          (recur (inc i) room to (ft/observe t a (looks (room to)))))
        (is (every? :at (mapcat vals (vals (:places t)))) "every place on a map has a pose")))))

(deftest how-long-ago-counts
  (let [lasts @#'ft/lasts tracker {:changes [10 1000]}
        calm {:when 100 :changed 0 :watched 1000} restless {:when 100 :changed 20 :watched 1000}]
    (is (= 1.0 (lasts tracker calm 100)) "just seen")
    (is (> (lasts tracker calm 110) (lasts tracker calm 200)) "the longer ago, the less sure")
    (is (> (lasts tracker calm 200) (lasts tracker restless 200)) "each place at its own pace")
    (is (< 0.99 (lasts {:changes [0 5000]} {:when 100 :watched 50} 200)) "where nothing ever changed, it is sure")))

(defn- joined-rooms
  "`n` rooms, joined by passages that come out somewhere inside the next one."
  [seed n]
  (let [{:keys [r looks rooms] :as world} (make-world seed {:rooms n :sides [5 5] :pool 60})
        inside (fn [] [(rng/next-int! r 4) (rng/next-int! r 4)])
        passages (into {} (mapcat (fn [i] [[[i [4 (rng/next-int! r 5)] :east] [(mod (inc i) n) (inside)]]
                                           [[i [(rng/next-int! r 4) 4] :north] [(mod (dec (+ n i)) n) (inside)]]])
                                  (range n)))]
    (assoc world
           :go (fn [[room p] a] (or (passages [room p a])
                                    (let [to (mapv + p (compass a))] [room (if (contains? (rooms room) to) to p)])))
           :see (fn [[room p]] (looks ((rooms room) p))))))

(deftest a-copy-goes-into-the-room-it-is-a-copy-of
  ;; on the way some places are drawn again next to the map they are on
  (let [{:keys [r go see]} (joined-rooms 172 2) names (vec (sort (keys compass)))]
    (loop [i 0 at [0 [2 2]] t (ft/observe (ft/make-tracker) nil (see at))]
      (if (< i 3000)
        (let [a (names (rng/next-int! r 4)) at (go at a)] (recur (inc i) at (ft/observe t a (see at))))
        (is (= 50 (reduce + (map count (vals (:places t))))) "every place of the two rooms once")))))

(deftest a-frame-on-trial-is-not-lost-on-the-way-out
  ;; the agent maps most of a room behind a passage, and walks out again before
  ;; it is settled whether that is another room
  (let [{:keys [r go see]} (joined-rooms 113 3) names (vec (sort (keys compass)))]
    (loop [i 0 at [0 [2 2]] t (ft/observe (ft/make-tracker) nil (see at)) most 0]
      (if (< i 400)
        (let [a (names (rng/next-int! r 4)) at (go at a) t (ft/observe t a (see at))
              mapped (reduce + (map count (vals (:places t))))]
          (is (< (- most mapped) 10) (str "step " i))
          (recur (inc i) at t (max most mapped)))
        (is (< 1 (count (:places t))) "the rooms have maps of their own")))))

(deftest rooms-that-overlap-do-not-write-over-each-other
  ;; When it is settled how the new map lies to the old one, five of their
  ;; places are the same and four clash. A real place is on a map if one shows
  ;; what the agent saw there when that was seen last.
  (let [{:keys [r go see]} (joined-rooms 175 4) names (vec (sort (keys compass)))
        start [0 [2 2]] begun (ft/observe (ft/make-tracker) nil (see start))]
    (loop [i 0 at start t begun was {(:now begun) start} before nil]
      (when (< i 300)
        (let [a (names (rng/next-int! r 4)) at (go at a) t (ft/observe t a (see at)) was (assoc was (:now t) at)
              mapped (set (map (comp was :when) (mapcat vals (vals (:places t)))))]
          (when before (is (< (count (remove mapped before)) 3) (str "step " i)))
          (recur (inc i) at t was mapped))))))

(deftest ways-that-fit-no-map
  (let [{:keys [r looks rooms go see]} (joined-rooms 1 3)
        names (vec (sort (keys compass)))
        steps 3000]
    (loop [i 0 at [0 [2 2]] t (ft/observe (ft/make-tracker) nil (see at)) known 0]
      (if (< i steps)
        (let [a (names (rng/next-int! r 4)) at (go at a) t (ft/observe t a (see at))]
          (recur (inc i) at t (if (and (< (quot steps 2) i) (ft/located? t)) (inc known) known)))
        (let [share (/ (double known) (quot steps 2)) mapped (reduce + (map count (vals (:places t))))
              common (frequencies (mapcat vals rooms))
              routes (for [[room ps] (map-indexed vector rooms) :when (not= room (first at))
                           [p look] (sort ps) :when (= 1 (common look))
                           :let [path (ft/route t #(= (set %) (set (looks look))))]]
                       (when path (= [room p] (reduce go at path))))]
          (println "passages: knows where it is" share "places mapped" mapped "of 75, routes to other rooms" (frequencies routes))
          (is (< 0.9 share) "0.81 without links")
          (is (< mapped 125) "187 without links, as every passage led to another copy of the room")
          (is (ft/located? t))
          (is (< 0.75 (/ (double (count (filter true? routes))) (count routes))) "it finds the way to things in the other rooms")
          (is (contains? (ft/context t) (:frame t))))))))

(deftest imagining-changes-nothing
  (let [world (make-world 4 {:rooms 1 :sides [6 6] :pool 20})
        {:keys [tracker at]} (wander world compass (ft/make-tracker) {:steps 500})
        copy (arrays/clone-value tracker)
        plan (vec (take 1000 (cycle [:north :east :south :west])))
        dreams (ft/imagine tracker plan)
        after (fn [t] (reduce (fn [t [a p]] (ft/observe t a (look world 0 p))) t
                              [[:north at] [:south at]]))
        view (fn [t] [(:frame t) (ft/located? t) (ft/imagine t [:north :north :east :south])])]
    (is (ft/located? tracker))
    (is (some some? dreams))
    (is (= (view copy) (view tracker)))
    (is (= (view (after copy)) (view (after tracker))))))

(deftest a-frozen-tracker-finds-its-way-but-learns-nothing
  (let [world (make-world 6 {:rooms 2 :sides [6 6] :pool 20})
        {:keys [tracker]} (wander world compass (ft/make-tracker) {:steps 700})
        ;; the other room, which it has never seen
        frozen (reduce (fn [t [a p]] (ft/observe t a (look world 1 p) false)) tracker
                       (cons [nil [0 0]] (for [x (range 1 6)] [:east [x 0]])))]
    (is (= 1 (count (:frames frozen))))
    (is (nil? (:frame frozen)))))

(deftest a-map-grows-from-short-stretches
  ;; the agent is put somewhere else every 15 steps, so it never sees much of
  ;; the room in one go
  (doseq [seed [1 2 3]]
    (let [world (make-world seed {:rooms 1 :sides [4 4] :pool 9})
          {:keys [tracker]} (wander world compass (ft/make-tracker) {:steps 900 :jump 15})
          sizes (map count (vals (:places tracker)))]
      (println "frame tracker, short stretches: places mapped" sizes "of 16")
      (is (<= 12 (reduce max 0 sizes))))))

(deftest a-wall-can-be-doubted
  (let [world (make-world 4 {:rooms 1 :sides [6 6] :pool 20})
        {:keys [tracker]} (wander world compass (ft/make-tracker) {:steps 700})
        frame (first (keys (:frames tracker)))
        go (fn [t steps] (reduce (fn [t [a p]] (ft/observe t a (look world 0 p))) t steps))
        ;; in the middle of the west side, with a wall to the west of it
        t (go tracker (into [[nil [5 3]]] (for [x [4 3 2 1 0]] [:west [x 3]])))
        k (key (first (:here (ft/chart t))))
        doubt (fn [t] (second (get-in (ft/chart t) [:places k :perhaps :west])))
        tried (go t (repeat 3 [:west [0 3]]))]
    (is (ft/located? t))
    (is (< 0.0 (doubt t) 0.5))
    (is (< (doubt tried) (doubt t)) "every time it is met, it is surer")
    (testing "the more often walls turned out wrong, the less they are trusted"
      (is (< (doubt t) (doubt (assoc t :walls-met [20 10])))))
    (testing "a wall that is not there is taken off the map"
      (let [wrong (assoc-in t [:places frame k :walls :east] true)
            after (go wrong [[:east [1 3]] [:east [2 3]] [:west [1 3]] [:west [0 3]]])]
        (is (= k (get-in (ft/chart wrong) [:places k :next :east])))
        (is (some? (get-in (ft/chart after) [:places k :next :east])))
        (is (not= k (get-in (ft/chart after) [:places k :next :east])))))))

(deftest what-was-noted-while-unsure-is-kept-when-the-stretch-ends
  ;; Beyond the east side is a place the agent has never been to. It runs into
  ;; two walls there, or it moved to places that look the same: it cannot tell.
  ;; Then it is put somewhere else.
  (let [world (make-world 4 {:rooms 1 :sides [6 6] :pool 20})
        {:keys [tracker]} (wander world compass (ft/make-tracker) {:steps 700})
        places (fn [t] (count (get-in t [:places (first (keys (:frames t)))])))
        new-look (vec (range 140 150))
        walk (fn [t steps] (reduce (fn [t [a s]] (ft/observe t a s)) t steps))
        at #(look world 0 %)
        there (walk tracker (into [[nil (at [0 0])]] (concat (for [x (range 1 6)] [:east (at [x 0])])
                                                             [[:east new-look] [:north new-look] [:south new-look]])))
        after (walk there [[nil (at [2 2])]])]
    (is (= 1 (count (:frames tracker))))
    (is (< 1 (count (:positions there))) "it is not sure where it is")
    (is (< (places tracker) (places after)))))

(deftest two-finished-maps-of-one-place-become-one
  (let [world (make-world 4 {:rooms 1 :sides [6 6] :pool 20})
        {:keys [tracker at]} (wander world compass (ft/make-tracker) {:steps 700})
        [id] (keys (:frames tracker))
        copied (reduce (fn [t k] (assoc-in t [k 99] (get-in t [k id]))) tracker [:frames :origins :places :extent])
        go (fn [t steps] (reduce (fn [t [a p]] (ft/observe t a (look world 0 p))) t steps))
        after (go copied [[nil [3 3]] [:east [4 3]] [:east [5 3]] [:north [5 4]]])]
    (is (= 1 (count (:frames after))))
    (is (= 1 (count (:places after))))
    (is (ft/located? after))))

(deftest a-map-made-while-lost-is-kept-if-the-way-was-likely
  ;; It knows what its moves do, but this room is new. On the way it runs into
  ;; a wall, or moved to a place that looks the same. Then it is put elsewhere.
  (let [world (make-world 4 {:rooms 2 :sides [6 6] :pool 40})
        {:keys [tracker]} (wander world compass (ft/make-tracker) {:steps 700})
        go (fn [t room steps] (reduce (fn [t [a p]] (ft/observe t a (look world room p))) t steps))
        path [[nil [0 0]] [:west [0 0]] [:east [1 0]] [:east [2 0]] [:north [2 1]] [:east [3 1]]]
        lost (go tracker 1 path)
        after (go lost 0 [[nil [3 3]]])
        fresh (first (remove (set (keys (:frames tracker))) (keys (:frames after))))]
    (is (nil? (:frame lost)))
    (is (< 1 (count (:own (:search lost)))) "it is not sure of its way")
    (is (some? fresh))
    (is (<= 5 (count (get-in after [:places fresh]))))))

(deftest a-lost-agent-has-a-chart-of-where-it-may-be
  (let [world (make-world 1 {:rooms 1 :sides [5 5] :pool 6})
        {:keys [tracker]} (wander world compass (ft/make-tracker) {:steps 900})
        lost (ft/observe tracker nil (look world 0 [1 1]) false)
        {:keys [here places sensed]} (ft/chart lost)]
    (is (not (ft/located? lost)))
    (is (< 2 (count here)))
    (is (< (Math/abs (- 1.0 (reduce + (vals here)))) 1.0e-9))
    (is (contains? (set (map first (keys here))) :own) "it may also be somewhere unknown")
    (is (every? #(= sensed (:sensed (places %))) (keys here)))
    (testing "what it runs into is on all of them"
      (let [bumped (ft/chart (ft/observe lost :north (look world 0 [1 1]) false))]
        (is (some (fn [k] (= k (get-in bumped [:places k :next :north]))) (keys (:here bumped))))))))

(deftest what-is-missing-tells-as-much-as-what-is-new
  ;; Inputs 0 to 9 are nearly always there, so having them says little. The
  ;; food has 90 and 91 instead of two of them.
  (let [usual (vec (range 10))
        place (fn [i] (into usual [(+ 10 (* 3 i)) (+ 11 (* 3 i)) (+ 12 (* 3 i))]))
        food (into (subvec usual 0 8) [10 11 12 90 91])
        common (assoc (zipmap (map place (range 8)) (repeat 20)) food 5)
        tracker (assoc (ft/make-tracker) :telling (likeness/weights common))
        fits? (partial @#'ft/fits? tracker)]
    (is (fits? food food))
    (is (not (fits? food (place 0))) "the food is not there")
    (is (not (fits? (place 0) food)))))

(deftest the-place-in-the-outer-frame-is-kept
  ;; in 18 two maps are joined at the moment it is sure to be back on one
  ;; Frame 0 holds 1 and 2, and both of those hold 3. It may be a table with
  ;; things on it, or functions that call others. `:in` and `:out` are actions
  ;; like any other, nothing says that they lead to another frame.
  (doseq [seed [12 14 18]]
    (let [{:keys [r] :as world} (make-world seed {:rooms 4 :sides [4 4] :pool 60})
          moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}
          names [:a :b :c :d :in :out]
          somewhere (fn [] [(rng/next-int! r 4) (rng/next-int! r 4)])
          holds (into {} (for [[f g] [[0 1] [0 2] [1 3] [2 3]]] [[f (somewhere)] [g (somewhere)]]))
          go (fn [[[f p] & outer :as at] a]
               (case a
                 :in (if-let [to (holds [f p])] (cons to at) at)
                 :out (or outer at)
                 (let [q (mapv + p (moves a))] (if (contains? ((:rooms world) f) q) (cons [f q] outer) at))))
          see (fn [[[f p]]] (look world f p))
          start (list [0 [1 1]])]
      (loop [i 0 at start t (ft/observe (ft/make-tracker) nil (see start)) back [0 0]]
        (if (< i 3000)
          (let [a (names (rng/next-int! r 6)) to (go at a) t (ft/observe t a (see to))
                {:keys [frame] pose :at} (first (:positions t))
                ;; at the likeliest place, whether it is sure of that or not
                right? (and frame (= (see to) (get-in t [:places frame (@#'ft/place-key pose) :sensed])))]
            (recur (inc i) to t
                   ;; back in the outer frame, once there was time to learn
                   (if (and (< 1500 i) (= a :out) (next at))
                     [(+ (first back) (if right? 1 0)) (inc (second back))] back)))
          (do (is (= 2 (:dimensions (:learner t))) (str "seed " seed))
              (is (< 10 (second back)) (str "seed " seed))
              (is (<= (* 0.95 (second back)) (first back)) (str "seed " seed " " back))
              (is (every? #(<= (count %) 16) (vals (:places t))) (str "seed " seed))))))))
