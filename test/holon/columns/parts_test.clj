(ns holon.columns.parts-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.parts :as parts]
            [holon.rng :as rng]))

(defn- pairs
  "Places of a grid that are next to each other."
  [w h]
  (for [x (range w) y (range h) [dx dy] [[1 0] [0 1]] :let [to [(+ x dx) (+ y dy)]] :when (and (< (first to) w) (< (second to) h))]
    [[x y] to]))

(defn- house
  "Rooms, by a function that names the room of a place, with `doors` in every
  wall between two of them."
  [w h room doors r]
  (let [walls (group-by (fn [[a b]] [(room a) (room b)]) (filter (fn [[a b]] (not= (room a) (room b))) (pairs w h)))
        open (set (mapcat (fn [[_ ps]] (map (vec ps) (rng/sample-indices r (count ps) (min doors (count ps))))) (sort-by (comp str key) walls)))]
    (into {} (map (fn [[a b :as p]] [p (boolean (or (= (room a) (room b)) (open p)))])) (pairs w h))))

(defn- cluttered [w h things r]
  (let [ps (vec (pairs w h)) closed (set (map ps (rng/sample-indices r (count ps) things)))]
    (into {} (map (fn [p] [p (not (closed p))])) ps)))

(defn- agree
  "Of all pairs of places, the share for which it is right whether they are in
  the same room."
  [found room]
  (let [ps (vec (keys found)) all (for [i (range (count ps)) j (range i)] [(ps i) (ps j)])]
    (/ (count (filter (fn [[a b]] (= (= (found a) (found b)) (= (room a) (room b)))) all)) (double (count all)))))

(def ^:private quarter (fn [[x y]] [(quot x 4) (quot y 4)]))
(def ^:private uneven (fn [[x y]] [(cond (< x 3) 0 (< x 8) 1 :else 2) (if (< y 5) 0 1)]))

(deftest rooms-are-found
  (doseq [[what w h room] [["four rooms" 8 8 quarter] ["six rooms of all sizes" 12 8 uneven]]]
    (let [found (for [seed (range 5)] (parts/parts (house w h room 1 (rng/make-rng seed))))
          right (map #(if % (agree % room) 0.0) found)]
      (println "parts," what (mapv #(format "%.2f" %) right))
      (testing what
        (is (<= 4 (count (filter #(<= 0.97 %) right))))
        (is (= 5 (count (filter some? found))))))))

(deftest one-room-stays-whole
  (testing "open" (is (nil? (parts/parts (cluttered 8 8 0 (rng/make-rng 1))))))
  (testing "a line" (is (nil? (parts/parts (cluttered 14 1 0 (rng/make-rng 1))))))
  (let [cut (for [things [6 12 24] seed (range 5)] (parts/parts (cluttered 8 8 things (rng/make-rng seed))))]
    (println "parts, one room with things in it, divided" (count (filter some? cut)) "of" (count cut))
    (is (<= (count (filter some? cut)) 2) "1 in 20 is to be expected")))

(deftest no-more-than-steps-is-asked-for
  ;; the same for functions that call each other: names, and no positions
  (let [module (fn [f] (quot (parse-long (subs f 1)) 10))
        r (rng/make-rng 3) fs (mapv #(str "f" (+ 10 %)) (range 40))
        steps (into {} (for [i (range 40) j (range i) :let [same? (= (module (fs i)) (module (fs j)))]
                             :when (< (rng/next-double! r) 0.4)]
                         [[(fs j) (fs i)] (< (rng/next-double! r) (if same? 0.8 0.05))]))
        found (parts/parts steps)]
    (is (some? found))
    (is (<= 0.95 (agree found module)))))
