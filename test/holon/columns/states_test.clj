(ns holon.columns.states-test
  "Actions that change the world and not the place of the agent. The tracker
  is not told that there is a door, nor what any action does."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-tracker :as ft]
            [holon.rng :as rng]))

(def ^:private moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- rooms
  "Two rooms of 4 x 4 with a door between them, that :e opens and closes from
  the places beside it. Only there it can be seen whether it is open."
  [r]
  (let [k (rng/next-int! r 4)
        looks (vec (repeatedly 60 #(vec (sort (rng/sample-indices r 150 10)))))]
    {:door k :door? #{[3 k] [4 k]} :ajar {[3 k] (looks 58) [4 k] (looks 59)}
     :shown (into {} (for [x (range 8) y (range 4)] [[x y] (looks (rng/next-int! r 60))]))}))

(defn- see [{:keys [ajar shown]} {:keys [at open]}] (or (when open (ajar at)) (shown at)))

(defn- go [{:keys [door? shown]} {:keys [at open] :as state} action]
  (if (= action :e)
    (if (door? at) (update state :open not) state)
    (let [to (mapv + at (moves action))
          through? (not= (< (long (first at)) 4) (< (long (first to)) 4))]
      (if (and (shown to) (or (not through?) (and open (door? at) (door? to)))) (assoc state :at to) state))))

(defn- live
  "A life of random steps. Gives the tracker and the state of the world, and
  for each step what the agent expected."
  [seed steps]
  (let [r (rng/make-rng seed) {:keys [door?] :as w} (rooms r) actions [:a :b :c :d :e]
        names (zipmap actions (map #(+ 100 (long %)) (sort-by (fn [_] (rng/next-double! r)) (range 5))))]
    (loop [i 0 state {:at [0 0] :open false} t (ft/observe (ft/make-tracker) nil (see w state)) log []]
      (if (= i steps)
        {:world w :names names :r r :tracker t :state state :log log}
        (let [a (nth actions (rng/next-int! r 5))
              a (if (and (door? (:at state)) (< (rng/next-double! r) 0.3)) :e a)
              to (go w state a) expected (first (ft/imagine t [(names a)]))]
          (recur (inc i) to (ft/observe t (names a) (see w to))
                 (conj log {:right? (= expected (see w to)) :sure? (ft/located? t)
                            :at-door? (boolean (or (and (= a :e) (door? (:at state)))
                                                   (and (door? (:at state)) (moves a) (door? (mapv + (:at state) (moves a))))))})))))))

(defn- closed
  "Goes about for a while, closes the door if it is open, and leaves it."
  [{:keys [names r] {:keys [door door?] :as w} :world} now]
  (let [step (fn [[t state] a] (let [state (go w state a)] [(ft/observe t (names a) (see w state)) state]))
        wander (fn [now n] (reduce (fn [now _] (step now (nth [:a :b :c :d] (rng/next-int! r 4)))) now (range n)))
        [_ {:keys [open]} :as now] (wander now 25)]
    (if-not open
      now
      (loop [[_ {[x y :as at] :at} :as now] now]
        (if (door? at)
          (wander (step now :e) 8)
          (recur (step now (cond (< (long y) (long door)) :a (> (long y) (long door)) :b (< (long x) 3) :c :else :d))))))))

(defn- fewest
  "Steps it takes at least to where `goal` is seen."
  [w state goal]
  (loop [front (conj clojure.lang.PersistentQueue/EMPTY [state 0]) seen #{state}]
    (let [[state n] (peek front)]
      (if (= goal (see w state))
        n
        (let [on (remove seen (distinct (map #(go w state %) [:a :b :c :d :e])))]
          (recur (into (pop front) (map #(vector % (inc (long n)))) on) (into seen on)))))))

(deftest a-closed-door-is-opened-on-the-way
  (doseq [seed [1 2 3]]
    (let [{:keys [world names tracker state r log] :as life} (live seed 4000)
          at-door (filter #(and (:sure? %) (:at-door? %)) (drop 2000 log))
          looks (frequencies (vals (:shown world)))
          action-of (into {} (map (fn [[a n]] [n a])) names)]
      (testing (str "seed " seed)
        (println "  door" seed "maps" (mapv count (vals (:places tracker))) "at the door expects right" (count (filter :right? at-door)) "of" (count at-door))
        (is (= {:dimensions 2 :headings 2} (select-keys (:learner tracker) [:dimensions :headings])) "a plane, and a state")
        (is (= [64] (mapv count (vals (:places tracker)))) "every place in both states, and none twice")
        (is (< 50 (count at-door)))
        (is (<= 0.95 (/ (count (filter :right? at-door)) (count at-door))) "it knows what opening does, and closing, and walking against the door")
        (loop [i 0 now [tracker state]]
          (when (< i 10)
            (let [[t {:keys [at] :as state} :as now] (closed life now)
                  left? (< (long (first at)) 4)
                  goals (vec (sort (for [[p look] (:shown world)
                                         :when (and (= 1 (looks look)) (not ((:door? world) p)) (not= left? (< (long (first p)) 4)))] look)))
                  goal (nth goals (rng/next-int! r (count goals)))
                  plan (fn [t] (ft/route t #(= goal (vec %))))
                  best (fewest world state goal)
                  there (loop [[t state :as now] now left (+ best 4)]
                          (if (or (= goal (see world state)) (zero? (long left)))
                            now
                            (if-let [a (action-of (first (plan t)))]
                              (let [state (go world state a)] (recur [(ft/observe t (names a) (see world state)) state] (dec (long left))))
                              now)))]
              (is (false? (:open state)))
              (is (some #{(names :e)} (plan t)) "it plans to open the door, from away from it")
              (is (= goal (see world (second there))) "and gets to the other room")
              (recur (inc i) there))))))))
