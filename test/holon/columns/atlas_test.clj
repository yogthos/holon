(ns holon.columns.atlas-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.atlas :as atlas]
            [holon.columns.models :as models]
            [holon.rng :as rng]))

(def ^:private walk {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- lived
  "A room of 3 x 3 with something at [1 1] that :e opens and closes. Gives the
  state after random steps, in which :e is only tried in the first two rows."
  [steps]
  (let [r (rng/make-rng 3) look #(vec (sort (rng/sample-indices r 150 10))) shown (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look)) open (look)
        see (fn [{:keys [at open?]}] (if (and open? (= at [1 1])) open (shown at)))]
    (loop [i 0 w {:at [0 0] :open? false} state (models/observe models/nothing nil (see {:at [0 0]}))]
      (if (= i steps)
        {:state state :sensed (see w) :shown shown :open open}
        (let [a (nth (if (< (first (:at w)) 2) [:a :b :c :d :e] [:a :b :c :d]) (rng/next-int! r (if (< (first (:at w)) 2) 5 4)))
              w (if (= a :e) (cond-> w (= [1 1] (:at w)) (update :open? not)) (let [to (mapv + (:at w) (walk a))] (cond-> w (shown to) (assoc :at to))))]
          (recur (inc i) w (models/observe state a (see w))))))))

(deftest a-room-and-what-is-in-it-is-one-graph
  (let [{:keys [state sensed shown open]} (lived 400) {:keys [here places] :as chart} (atlas/chart state)
        of (fn [look] (some (fn [[k p]] (when (= look (:sensed p)) k)) places)) leads (fn [look action] (:sensed (places (get-in places [(of look) :next action]))))]
    (is (= sensed (:sensed chart)))
    (is (< 0.95 (reduce max (vals here))))
    (is (= 10 (count places)) "nine places, one of them open or closed")
    (is (= [open (shown [1 1])] [(leads (shown [1 1]) :e) (leads open :e)]) "what opens it leads from one to the other")
    (is (= (shown [1 2]) (leads (shown [1 1]) :a)))
    (is (= (shown [0 0]) (leads (shown [0 0]) :d)) "a wall leads back")
    (testing "what did nothing so far may do something where it was not tried"
      (let [doubt (fn [at] (second (get-in places [(of (shown at)) :perhaps :e])))]
        (is (< 0.01 (doubt [2 2])))
        (is (< (* 5 (doubt [0 0])) (doubt [2 2])))))
    (is (= [[(first (key (apply max-key val here)))]] (atlas/whereabouts state)))))

(deftest to-find-the-way-changes-nothing-that-is-known
  (let [{:keys [state shown]} (lived 300) known #(select-keys % [:models :past :turned :next :looks :log :steps])]
    (is (= (known state) (known (reduce (fn [state [a at]] (models/observe state a (shown at) false)) state [[nil [0 0]] [:a [0 1]] [:c [1 1]]]))))
    (is (not= (known state) (known (models/observe state nil (shown [0 0])))))
    (is (nil? (atlas/chart models/nothing)) "nothing is known yet")))
