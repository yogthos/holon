(ns holon.columns.things-test
  "Whatever stands at a place is an object of its own. What one was seen to do,
  the next one like it does as well. Nothing says what it is."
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

(deftest what-one-does-the-next-one-like-it-does
  ;; the first is met in a room of 3 x 3, the second in another room, where it
  ;; is seen but not used
  (let [r (rng/make-rng 3) look #(vec (sort (rng/sample-indices r 150 10))) room (fn [] (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look)))
        one [(look) (look)] other [(look) (look)] first-room (room) second-room (room)
        [state] (lived r models/nothing first-room [1 1] one [0 0] 300 true)
        ends (fn [looks] (loop [[state w] (lived r state second-room [2 1] looks [0 0] 60 false)]
                           (if (= [2 1] (:at w)) (models/expected state :use)
                               (let [a (cond (< (long (first (:at w))) 2) :c (< (long (second (:at w))) 1) :a :else :b) to (mapv + (:at w) (walk a))]
                                 (recur [(models/observe state a (if (= to [2 1]) (looks 0) (second-room to))) (assoc w :at to)])))))]
    (is (= (one 1) (ends one)) "used as the first one was")
    (is (= (other 0) (ends other)) "nothing is claimed of what was never met")))
