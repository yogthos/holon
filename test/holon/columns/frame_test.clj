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
   ;; a box in it, and a dial in that, are only seen and used while what is around them is open
   :closet  {:start [0 0 0] :moves {:e (fn [[c b d]] [(- 1 c) b d]) :k (fn [[c b d]] [c (if (= 1 c) (- 1 b) b) d]) :t (fn [[c b d]] [c b (if (= [1 1] [c b]) (mod (inc d) 3) d)])}
             :shows (fn [[c b d]] (cond (= 0 c) [0] (= 0 b) [1 0] :else [1 1 d]))}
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
                          [:closet] [[2 nil [[2 nil [[3 nil []]]]]]
                                      ;; the same to an agent in it: closed, open, and the box open
                                      [4 nil [[3 nil []]]]]
                          [:door :drawer] [[2 nil []] [4 1 []]]}]
    (let [{:keys [frame right]} (live kinds 5 2500) found (shape (frame/outline frame))]
      (testing (str kinds)
        (println "  one algorithm" kinds found right)
        (is (contains? (if (= [:closet] kinds) (set (map #(vector 20 2 [%]) inside)) #{[20 2 inside]}) found) "the room is a plane, and the thing a frame of its own at its place")
        (doseq [[kind [k n]] right]
          (is (<= 0.98 (/ k n)) (str kind)))))))

(defn- wander
  "Random steps in a world that `go` and `see` describe, those that do
  something `near?` a thing (`own`) more often there. Gives the frame, and [right wrong no-idea]
  for the second half, by the `kind` of step."
  [{:keys [start go see near? kind own] :or {own [:e]}} r steps]
  (let [actions [:a :b :c :d :e] names (zipmap actions (sort-by (fn [_] (rng/next-double! r)) (range 100 105)))]
    (loop [i 0 w start f (frame/observe (frame/make-frame) nil (see start)) right {}]
      (if (= i steps)
        {:frame f :right right}
        (let [a (if (and (near? w) (< (rng/next-double! r) 0.3)) (nth own (rng/next-int! r (count own))) (nth actions (rng/next-int! r 5))) to (go w a)
              guess (frame/expected f (names a)) hit (cond (nil? guess) [0 0 1] (= guess (see to)) [1 0 0] :else [0 1 0])]
          (recur (inc i) to (frame/observe f (names a) (see to))
                 (cond-> right (<= (quot steps 2) i) (update (kind w a to) #(mapv + (or % [0 0 0]) hit)))))))))

(defn- looks-of [r places] (zipmap places (repeatedly #(vec (sort (rng/sample-indices r 150 10))))))

(defn- inside-world
  "A room of 4 x 3, where :e leads from one place into something else, and back
  out from where it came in: `:stairs` to a room, `:call` to a line of steps."
  [what r]
  (let [stairs? (= what :stairs)
        shown (looks-of r (concat (for [x (range 4) y (range 3)] [:out x y]) (if stairs? (for [x (range 3) y (range 3)] [:in x y]) (for [x (range 5)] [:in x 0]))))
        spot [:out (rng/next-int! r 4) (rng/next-int! r 3)] entry (if stairs? [:in 1 1] [:in 0 0])]
    {:start [:out 0 0] :see shown :near? #{spot entry} :kind (fn [from _ to] [(first from) (first to)])
     :go (fn [[w x y :as at] a]
           (if (= a :e)
             (condp = at spot entry entry spot at)
             (let [[dx dy] (if (and (not stairs?) (= w :in)) ({:a [1 0] :b [-1 0]} a [0 0]) (walk a)) to [w (+ x dx) (+ y dy)]] (if (shown to) to at))))}))

(defn- doors-world
  "Two rooms of 3 x 4 with two doors between them, so that a door can be come
  back to from behind after it was changed from the other side."
  [r]
  (let [k1 (rng/next-int! r 2) k2 (+ 2 (rng/next-int! r 2)) cells (for [x (range 6) y (range 4)] [x y])
        door-of {[2 k1] 0 [3 k1] 0 [2 k2] 1 [3 k2] 1} shown (looks-of r cells) ajar (looks-of r (sort (keys door-of)))
        open? (fn [{:keys [at open]}] (contains? open (door-of at)))]
    {:start {:at [0 0] :open #{}} :near? (comp door-of :at)
     :see (fn [{:keys [at] :as w}] (if (open? w) (ajar at) (shown at)))
     :kind (fn [w a to] (cond (and (door-of (:at w)) (= a :e)) :switch (not= (< (first (:at w)) 3) (< (first (:at to)) 3)) :through :else :walk))
     :go (fn [{:keys [at open] :as w} a]
           (if (= a :e)
             (if-let [d (door-of at)] (assoc w :open (if (open d) (disj open d) (conj open d))) w)
             (let [to (mapv + at (walk a))]
               (if (and (shown to) (or (= (< (first at) 3) (< (first to) 3)) (and (= (door-of at) (door-of to)) (open? w)))) (assoc w :at to) w))))}))

(defn- sure?
  "Practically never wrong, and it has no idea only where something is new."
  [right]
  (every? (fn [[_ [k wrong no-idea]]] (and (<= wrong (* 0.01 k)) (<= no-idea 4))) right))

(deftest where-an-action-leads-into-is-a-frame-like-any-other
  (doseq [[what inside] {:stairs [9 2 []] :call [5 1 []]}]
    (let [r (rng/make-rng 5) {:keys [frame right]} (wander (inside-world what r) r 1700) found (shape (frame/outline frame))]
      (println "  leads into" what found right)
      (testing (str what)
        (is (= [13 2 [inside]] found) "the room, and what is behind one more place")
        (is (sure? right))))))

(deftest both-sides-of-a-door-show-the-same-frame
  (let [r (rng/make-rng 5) {:keys [frame right]} (wander (doors-world r) r 3200) found (frame/outline frame)]
    (println "  doors" found right)
    (is (= [24 2 [[2 nil []] [2 nil []]]] (shape found)))
    (is (= [2 2] (map :shown-at (:inside found))) "each door from two places")
    (is (sure? right))))

(defn- modes-world
  "Something in which an action changes what another does, and with a drawer
  at one place. `:body` turns to four sides in a room of 4 x 3, `:links` is a
  chain of 8 pages, with links that are followed forwards or backwards."
  [what r]
  (let [links? (= what :links) dirs (if links? [[1 0] [-1 0]] [[1 0] [0 1] [-1 0] [0 -1]]) n (count dirs)
        shown (looks-of r (for [x (range (if links? 8 4)) y (range (if links? 1 3)) h (range n)] [x y h])) drawn (looks-of r (range 4))
        spot (nth (sort (keys shown)) (rng/next-int! r (count shown)))]
    {:start {:at [0 0 0] :pos 0} :see (fn [{:keys [at pos]}] (if (= at spot) (drawn pos) (shown at)))
     :near? #(= spot (:at %)) :own [:d :e] :kind (fn [w a to] (cond (and (= spot (:at w)) (#{:d :e} a)) :thing (= a :a) :go (= a :b) :switch :else :nothing))
     :go (fn [{:keys [at pos] :as w} a]
           (let [[x y h] at [dx dy] (dirs h) to [(+ x dx) (+ y dy) h]]
             (case a
               :a (if (shown to) (assoc w :at to) w)
               :b (assoc w :at [x y (mod (inc h) n)])
               :c w
               (if (= at spot) (assoc w :pos (if (= a :e) (min 3 (inc pos)) (max 0 (dec pos)))) w))))}))

(deftest an-orientation-is-found-where-actions-change-what-others-do
  (doseq [[what places dimensions headings] [[:body 48 2 4] [:links 16 1 2]]]
    (let [r (rng/make-rng 5) {:keys [frame right]} (wander (modes-world what r) r 3000) found (shape (frame/outline frame))]
      (println "  orientation" what found (get-in frame [:moves :headings]) right)
      (testing (str what)
        (is (= [places dimensions [[4 1 []]]] found))
        (is (= headings (get-in frame [:moves :headings])))
        (is (sure? right))))))

(deftest places-that-look-alike-are-told-apart
  (doseq [lost [nil 100]]
    (let [r (rng/make-rng 1) cells (vec (for [x (range 5) y (range 4)] [x y])) kinds (vec (vals (looks-of r (range 10))))
          shown (zipmap (sort-by (fn [_] (rng/next-double! r)) cells) (concat kinds (repeatedly #(nth kinds (rng/next-int! r 10)))))
          put (fn [i] (and lost (pos? i) (zero? (mod i lost))))
          [frame [k wrong no-idea]]
          (loop [i 0 at [0 0] f (frame/observe (frame/make-frame) nil (shown [0 0])) right [0 0 0]]
            (cond (= i 2000) [f right]
                  ;; it is somewhere else all at once, and is not told
                  (put i) (let [at (nth cells (rng/next-int! r 20))] (recur (inc i) at (frame/observe f nil (shown at)) right))
                  :else (let [a (nth [:a :b :c :d] (rng/next-int! r 4)) to (mapv + at (walk a)) to (if (shown to) to at) guess (frame/expected f a)]
                          (recur (inc i) to (frame/observe f a (shown to))
                                 (if (< i 1000) right (mapv + right (cond (nil? guess) [0 0 1] (= guess (shown to)) [1 0 0] :else [0 1 0])))))))]
      (println "  look alike" (frame/outline frame) "lost every" lost [k wrong no-idea])
      (is (= [20 2 []] (shape (frame/outline frame))) "one map, however often it was lost")
      (is (<= wrong 10)) (is (<= no-idea 10)))))

(deftest a-thing-of-a-known-kind-is-known-at-once
  (let [r (rng/make-rng 1) shown (looks-of r (for [x (range 8) y (range 4)] [x y])) face (looks-of r (range 4)) other (looks-of r (range 4))
        first-spot [1 (rng/next-int! r 4)] spot [6 (rng/next-int! r 4)] line {:f #(min 3 (inc %)) :g #(max 0 (dec %))}
        ;; the wall behind which the second thing is goes after a while
        tries (fn [second-face second-thing]
                (let [r (rng/make-rng 2) things {first-spot line spot second-thing} faces {first-spot face spot second-face}
                      see (fn [{:keys [at pos]}] (if-let [f (faces at)] (f (pos at)) (shown at)))]
                  (loop [i 0 w {:at [0 0] :pos {first-spot 0 spot 1}} f (frame/observe (frame/make-frame) nil (shown [0 0])) right []]
                    (if (or (= 10 (count right)) (= i 2400))
                      (count (filter true? right))
                      (let [at (:at w) thing (things at) eager? (< (rng/next-double! r) 0.7)
                            a (cond (and thing eager?) (nth [:f :g] (rng/next-int! r 2)) (and (< 900 i) (< (first at) 5) eager?) :c :else (nth [:a :b :c :d :f :g] (rng/next-int! r 6)))
                            to (if-let [d (walk a)]
                                 (let [to (mapv + at d)] (if (and (shown to) (< (first to) (if (< i 900) 4 8))) (assoc w :at to) w))
                                 (if thing (update-in w [:pos at] (thing a)) w))]
                        (recur (inc i) to (frame/observe f a (see to))
                               (cond-> right (and (= at spot) (thing a)) (conj (= (see to) (frame/expected f a))))))))))
        same (tries face line) unlike (tries other {:f #(mod (+ % 2) 4) :g #(mod (inc %) 4)})]
    (println "  another one, of the first 10 acts right" same "and with something unlike it" unlike)
    (is (<= 8 same) "all but where it stands is known from the first look")
    (is (<= unlike 7) "which is not because it is easy")))

(deftest no-two-sensations-need-to-be-the-same
  (doseq [[kinds swapped] [[20 2] [10 2] [10 3]]]
    (let [r (rng/make-rng 2) cells (vec (for [x (range 5) y (range 4)] [x y])) looks (vec (vals (looks-of r (range kinds))))
          shown (zipmap (sort-by (fn [_] (rng/next-double! r)) cells) (concat looks (repeatedly #(nth looks (rng/next-int! r kinds)))))
          ;; how sure it is of a single input depends on the noise it met
          nearest (fn [guess] (apply max-key #(count (filter (set guess) %)) looks))
          noisy (fn [look] (let [gone (set (rng/sample-indices r 10 swapped))]
                             (loop [out (set (keep-indexed #(when-not (gone %1) %2) look))]
                               (if (= 10 (count out)) (vec (sort out)) (recur (conj out (rng/next-int! r 150)))))))
          [frame [k wrong no-idea]]
          (loop [i 0 at [0 0] f (frame/observe (frame/make-frame) nil (noisy (shown [0 0]))) right [0 0 0]]
            (if (= i 800)
              [f right]
              (let [a (nth [:a :b :c :d] (rng/next-int! r 4)) to (mapv + at (walk a)) to (if (shown to) to at) guess (frame/expected f a)]
                (recur (inc i) to (frame/observe f a (noisy (shown to)))
                       (if (< i 400) right (mapv + right (cond (nil? guess) [0 0 1] (= (nearest guess) (shown to)) [1 0 0] :else [0 1 0])))))))]
      (println "  noise" kinds "looks," swapped "of 10 inputs swapped" (frame/outline frame) [k wrong no-idea])
      (is (= [20 2 []] (shape (frame/outline frame))))
      (is (<= 390 k) "it expects the right look") (is (<= wrong 4)))))
