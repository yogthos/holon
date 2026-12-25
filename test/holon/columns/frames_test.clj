(ns holon.columns.frames-test
  "Whatever stands at a place is a frame of its own, in memory as a room is, and
  a feature at that place. The next one like it is the same frame met again."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frames :as models]
            [holon.columns.links-test :as links-test]
            [holon.rng :as rng]))

(def ^:private walk {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- nothing [& _] models/nothing)

(defn- lived
  "The state after random `steps` in `places` {place look}. At `spot`, :use
  leads from one of the looks to the other. `use?` says whether it is tried."
  [r state places spot looks from steps use?]
  (let [see (fn [{:keys [at i]}] (if (= at spot) (looks i) (places at)))]
    (loop [n 0 w {:at from :i 0} state (models/observe state nil (see {:at from :i 0}))]
      (if (= n steps)
        [state w]
        (let [a (nth (if use? [:a :b :c :d :use] [:a :b :c :d]) (rng/next-int! r (if use? 5 4)))
              to (when (walk a) (mapv + (:at w) (walk a)))
              w (cond (and (= a :use) (= spot (:at w))) (update w :i #(- 1 (long %))) (and to (places to)) (assoc w :at to) :else w)]
          (recur (inc n) w (models/observe state a (see w))))))))

(defn- there
  "The state once the agent went on from `w` to `spot`, that shows `look`."
  [[state w] places spot look]
  (loop [state state at (:at w)]
    (if (= at spot) state
        (let [[a to] (first (for [[a d] walk :let [to (mapv + at d) far (fn [p] (reduce + (map #(abs (- %1 %2)) p spot)))] :when (and (places to) (< (far to) (far at)))] [a to]))]
          (recur (models/observe state a (if (= to spot) look (places to))) to)))))

(deftest what-one-does-the-next-one-like-it-does
  ;; the first is met in a room of 3 x 3. The next stands in another room, as
  ;; a second door or lid would, or on a line of steps, as a flag that is read
  ;; in a function would
  (doseq [[where cells spot] [["in a room" (for [x (range 3) y (range 3)] [x y]) [2 1]] ["on a line" (for [x (range 5)] [x 0]) [2 0]]]]
    (testing where
      (let [r (rng/make-rng 3) look #(vec (sort (rng/sample-indices r 150 10))) room (fn [cells] (zipmap cells (repeatedly look)))
            one [(look) (look)] other [(look) (look)] first-room (room (for [x (range 3) y (range 3)] [x y])) second-room (room cells)
            [state] (lived r (nothing (vals first-room) (vals second-room) one other) first-room [1 1] one [0 0] 300 true)
            seen (fn [looks] (there (lived r state second-room spot looks [0 0] 120 false) second-room spot (looks 0)))
            alike (seen one)]
        (is (= (one 1) (models/expected alike :use)) "used as the first one was, though it was not tried")
        (is (= (other 0) (models/expected (seen other) :use)) "nothing is claimed of what was never met")
        (testing "what only looks like it is told apart by what comes of it"
          (is (= (one 0) (models/expected (nth (iterate #(models/observe % :use (one 0)) alike) 3) :use))))))))

(deftest what-stands-at-a-place-is-a-frame
  ;; how it is held in memory, not only what is expected of it
  (let [r (rng/make-rng 3) look #(vec (sort (rng/sample-indices r 150 10))) room (fn [] (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look)))
        one [(look) (look)] first-room (room) second-room (room)
        [once] (lived r (nothing (vals first-room) (vals second-room) one) first-room [1 1] one [0 0] 300 true)
        [twice] (lived r (dissoc once :none) second-room [2 1] one [0 0] 300 true)]
    (is (= {:rooms [9] :things [2]} (models/outline once)) "the room, and what stands in it with its two places")
    (is (= {:rooms [9 9] :things [2]} (models/outline twice)) "another room, and the same thing met again")))

(defn- five-rooms
  "What is known after four visits to each of five rooms, that share looks."
  [seed]
  (let [r (rng/make-rng seed) pool (vec (repeatedly 20 #(vec (sort (rng/sample-indices r 150 10))))) cells (for [x (range 3) y (range 3)] [x y])
        rooms (vec (repeatedly 5 (fn [] (zipmap cells (repeatedly #(pool (rng/next-int! r 20)))))))
        visit (fn [state room] (first (lived r state room [9 9] nil (nth cells (rng/next-int! r 9)) 30 false)))]
    (models/outline (reduce visit (nothing pool) (mapcat #(sort-by (fn [_] (rng/next-double! r)) %) (repeat 4 rooms))))))

(deftest a-room-is-known-again
  (is (= {:rooms [9 9 9 9 9] :things []} (five-rooms 5))))

;; ------------------------------------------------- signals that lead elsewhere

(def ^:private inside @#'links-test/inside)
(def ^:private doors @#'links-test/doors)
(def ^:private two-ways @#'links-test/two-ways)
(def ^:private sure? @#'links-test/sure?)
(defn- wander [world seed steps] (@#'links-test/wander world seed steps {:nothing models/nothing :observe models/observe :expected models/expected}))

(defn- across
  "The steps of the world that lead from one part of it into the other, as what
  is shown there: #{[from signal to]}."
  [{:keys [world names]}]
  (let [{:keys [see go]} world]
    (into #{} (for [at (keys see) a (keys names) :let [to (go at a)] :when (not= (first at) (first to))] [(see at) (names a) (see to)]))))

(defn- joined-up?
  "Whether the links in memory are the ways of the world and no others, and each
  leads to another frame."
  [{:keys [state] :as lived}]
  (let [links (models/links state)]
    (and (= (across lived) (into #{} (map (fn [[from signal to]] [(:shows from) signal (:shows to)])) links))
         (every? (fn [[from _ to]] (not= (:frame from) (:frame to))) links))))

(defn- apart?
  "Whether no frame holds places of both parts of the world."
  [{:keys [state world]}]
  (let [part (into {} (map (fn [[at shows]] [shows (first at)])) (:see world))]
    (every? (fn [shown] (= 1 (count (into #{} (keep part) shown)))) (models/shows state))))

(defn- led-to
  "What is expected of each way into the other part, once the agent went to where
  it begins: [[expected shown] ..]."
  [{:keys [state world at names]}]
  (let [{:keys [see go near?]} world
        to (fn [there] (loop [[[at way] & more] [[at []]] seen #{at}]
                         (if (= there at) way
                             (let [on (for [a [:a :b :c :d :e] :let [to (go at a)] :when (not (seen to))] [to (conj way [a to])])] (recur (concat more on) (into seen (map first) on))))))]
    (for [there (sort near?) :let [state (reduce (fn [s [a to]] (models/observe s (names a) (see to))) state (to there))]]
      [(models/expected state (names :e)) (see (go there :e))])))

(deftest a-signal-leads-into-another-frame
  ;; nothing says that something else begins there
  (doseq [[what seed rooms] [[:stairs 16 [9 12]] [:stairs 5 [9 12]] [:call 17 [5 12]]]]
    (testing (str what " " seed)
      (let [{:keys [right state] :as lived} (wander (partial inside what) seed 600)]
        (println "  frames" what seed right (models/outline state))
        (is (= 4 (count right)) "it went both ways")
        (is (sure? right))
        (is (= rooms (:rooms (models/outline state))) "each is a frame of its own")
        (is (apart? lived) "no frame holds places of both")
        (is (joined-up? lived) "and they are linked, there and back")
        (is (every? (fn [[expected shown]] (= expected shown)) (led-to lived)) "so what is on the other side is known")))))

(deftest ways-that-lie-differently-are-told-apart
  ;; one signal leads to the other part from two places, and no grid holds both
  (let [{:keys [state] :as lived} (wander (partial two-ways :clashes) 3 600)]
    (is (= (sort-by str (across lived)) (sort-by str (map (fn [[from signal to]] [(:shows from) signal (:shows to)]) (models/links state)))) "the four ways, none missing, none invented, none twice")
    (is (every? (fn [[expected shown]] (= expected shown)) (led-to lived)) "what is on the other side is known, there and back")))

(deftest what-stays-as-it-was-left-is-in-one-frame
  (let [{:keys [right state]} (wander doors 5 600)]
    (is (= {:rooms [24] :things [2 2 2 2]} (models/outline state)))
    (is (= [] (models/links state)) "a door leads nowhere else")
    (is (sure? right))))
