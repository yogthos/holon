(ns holon.columns.things-test
  "Whatever stands at a place is a frame of its own, in memory as a room is, and
  a feature at that place. The next one like it is the same frame met again."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.models :as models]
            [holon.rng :as rng]))

(def ^:private walk {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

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
            [state] (lived r models/nothing first-room [1 1] one [0 0] 300 true)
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
        [once] (lived r models/nothing first-room [1 1] one [0 0] 300 true)
        [twice] (lived r (dissoc once :none) second-room [2 1] one [0 0] 300 true)
        sizes (fn [state] (sort (map (comp count :places) (vals (:models (models/observe state nil (first-room [0 0])))))))]
    (is (= [2 9] (sizes once)) "the room, and what stands in it with its two places")
    (is (= [2 9 9] (sizes twice)) "another room, and the same thing met again")))
