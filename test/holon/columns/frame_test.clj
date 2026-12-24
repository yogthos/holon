(ns holon.columns.frame-test
  "Things of different shapes, all to be found by the same algorithm. It gets
  actions without names and what is sensed, and nothing else."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame :as frame]
            [holon.rng :as rng]))

(def ^:private shapes
  "What some actions do to a thing while the agent is at its place."
  {:door    {:start [0] :moves {:e (fn [[x]] [(- 1 x)])}}
   :dial    {:start [0] :moves {:e (fn [[x]] [(mod (inc x) 5)])}}
   :drawer  {:start [0] :moves {:f (fn [[x]] [(min 3 (inc x))]) :g (fn [[x]] [(max 0 (dec x))])}}
   :panel   {:start [0 0] :moves {:f (fn [[x y]] [(min 2 (inc x)) y]) :g (fn [[x y]] [(max 0 (dec x)) y])
                                  :h (fn [[x y]] [x (min 2 (inc y))]) :i (fn [[x y]] [x (max 0 (dec y))])}}
   ;; a dial in it is only seen and turned while it is open
   :cabinet {:start [0 0] :moves {:e (fn [[o d]] [(- 1 o) d]) :t (fn [[o d]] [o (if (= 1 o) (mod (inc d) 4) d)])}
             :shows (fn [[o d]] (if (= 1 o) [1 d] [0]))}})

(def ^:private walk {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- live
  "A life of random steps in a room of 5 x 4 with `kinds` of things in it.
  Gives the frame, and of the second half how often it was right about what
  comes next, by whether the agent walked, did something to a thing, or came
  back to one."
  [kinds seed steps]
  (let [r (rng/make-rng seed) look #(vec (sort (rng/sample-indices r 150 10)))
        room (zipmap (for [x (range 5) y (range 4)] [x y]) (repeatedly look))
        at-spot (zipmap [[1 (rng/next-int! r 4)] [3 (rng/next-int! r 4)]] kinds)
        faces (atom {})
        face (fn [k p] (or (get @faces [k p]) (let [l (look)] (swap! faces assoc [k p] l) l)))
        see (fn [{:keys [at pos]}] (if-let [k (at-spot at)] (face k ((get-in shapes [k :shows] identity) (pos k))) (room at)))
        actions (vec (concat (sort (keys walk)) (sort (distinct (mapcat #(keys (:moves (shapes %))) kinds)))))
        names (zipmap actions (sort-by (fn [_] (rng/next-double! r)) (range 100 (+ 100 (count actions)))))
        go (fn [{:keys [at] :as w} a]
             (if-let [d (walk a)]
               (let [to (mapv + at d)] (if (room to) (assoc w :at to) w))
               (if-let [f (get-in shapes [(at-spot at) :moves a])] (update-in w [:pos (at-spot at)] f) w)))
        start {:at [0 0] :pos (into {} (map (fn [k] [k (:start (shapes k))])) kinds)}]
    (loop [i 0 w start f (frame/observe (frame/make-frame) nil (see start)) right {}]
      (if (= i steps)
        {:frame f :right right}
        (let [thing (at-spot (:at w)) own (when thing (vec (sort (keys (:moves (shapes thing))))))
              a (if (and thing (< (rng/next-double! r) 0.6)) (nth own (rng/next-int! r (count own))) (nth actions (rng/next-int! r (count actions))))
              to (go w a)
              kind (cond (and thing (not (walk a))) :acting (and (not= (:at w) (:at to)) (at-spot (:at to))) :back :else :walking)]
          (recur (inc i) to (frame/observe f (names a) (see to))
                 (cond-> right
                   (<= (quot steps 2) i) (update kind (fn [[k n]] [(+ (or k 0) (if (= (see to) (frame/expected f (names a))) 1 0)) (inc (or n 0))])))))))))

(defn- shape
  "[places dimensions what-is-inside], as a frame drew it."
  [{:keys [places dimensions inside]}] [places dimensions (vec (sort-by str (map shape inside)))])

(deftest one-algorithm-finds-things-of-any-shape
  (doseq [[kinds inside] {[:door] [[2 nil []]]
                          [:dial] [[5 nil []]]
                          [:drawer] [[4 1 []]]
                          [:panel] [[9 2 []]]
                          [:cabinet] [[2 nil [[4 nil []]]]]
                          [:door :drawer] [[2 nil []] [4 1 []]]}]
    (let [{:keys [frame right]} (live kinds 5 2500) found (shape (frame/outline frame))]
      (testing (str kinds)
        (println "  one algorithm" kinds found right)
        (is (= [20 2 inside] found) "the room is a plane, and the thing a frame of its own at its place")
        (doseq [[kind [k n]] right]
          (is (<= 0.98 (/ k n)) (str kind)))))))
