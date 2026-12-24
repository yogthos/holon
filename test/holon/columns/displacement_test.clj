(ns holon.columns.displacement-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.displacement :as displacement]
            [holon.rng :as rng]))

(def ^:private compass {:north [0 1] :south [0 -1] :east [1 0] :west [-1 0]})
(def ^:private many (merge compass {:north-east [1 1] :south-west [-1 -1] :far-east [2 0] :wait [0 0]}))
(def ^:private solid (merge {:up [0 0 1] :down [0 0 -1]}
                            (into {} (map (fn [[k v]] [k (conj v 0)])) compass)))

(defn- along
  "A step forward and one back in each of `n` dimensions."
  [n]
  (into {} (for [i (range n) [s by] [["more" 1] ["less" -1]]]
             [(keyword (str s i)) (assoc (vec (repeat n 0)) i by)])))

(defn- walk
  "What an agent acting at random senses. Places look like one of `pool`
  things, some are blocked, and some actions fail without notice."
  [seed actions {:keys [size pool steps walls slips] :or {walls 0.0 slips 0.0}}]
  (let [r (rng/make-rng seed) names (vec (sort (keys actions)))
        dims (count (val (first actions)))
        looks (atom {}) blocked (atom {})
        look (fn [p] (get (swap! looks (fn [m] (if (m p) m (assoc m p (rng/next-int! r pool))))) p))
        wall? (fn [p] (get (swap! blocked (fn [m] (if (contains? m p) m (assoc m p (< (rng/next-double! r) walls))))) p))
        start (vec (repeat dims (quot size 2)))]
    (swap! blocked assoc start false)
    (loop [p start i 0 out [[nil (look start)]]]
      (if (= i steps) out
          (let [a (names (rng/next-int! r (count names))) q (mapv + p (actions a))
                q (if (and (every? #(< -1 % size) q) (not (wall? q)) (>= (rng/next-double! r) slips)) q p)]
            (recur q (inc i) (conj out [a (look q)])))))))

(defn- learn [learner record]
  (reduce (fn [l [action sensed]] (displacement/observe l action sensed)) learner record))

(defn- worst-error
  "Largest error over pairs of actions in the sum of their displacements,
  against the truth. Sums that should vanish have to, others must not."
  [learner actions]
  (let [size (fn [v] (Math/sqrt (reduce + 0.0 (map * v v))))]
    (reduce max 0.0
            (for [a (keys actions) b (keys actions)
                  :let [zero? (every? zero? (map + (actions a) (actions b)))
                        got (size (map + (displacement/displacement learner a)
                                       (displacement/displacement learner b)))]]
              (if zero? got (if (< got 0.2) 1.0 0.0))))))

(deftest moves-are-learned-from-returns
  (doseq [[what actions dimensions world needed]
          [["5 looks" compass 2 {:size 8 :pool 5 :steps 1100} 4]
           ["walls and slips" compass 2 {:size 10 :pool 20 :steps 1100 :walls 0.1 :slips 0.1} 4]
           ["8 actions" many 2 {:size 10 :pool 20 :steps 8400 :walls 0.1} 3]
           ["a line" {:next [1] :previous [-1]} 1 {:size 20 :pool 10 :steps 600} 4]
           ["3 dimensions" solid 3 {:size 5 :pool 20 :steps 4200} 3]
           ["4 dimensions" (along 4) 4 {:size 3 :pool 40 :steps 8400} 3]
           ["5 dimensions" (along 5) 5 {:size 3 :pool 40 :steps 8400} 3]]]
    (let [learners (map #(learn (displacement/make-learner) (walk % actions world)) (range 4))
          sure (filter displacement/sure? learners)]
      (println "displacements," what "- sure" (count sure) "of 4, worst error"
               (reduce max 0.0 (map #(worst-error % actions) sure)) "revisions" (mapv :revision learners))
      (testing what
        (is (<= needed (count sure)))
        (is (every? #(= dimensions (:dimensions %)) sure))
        (is (every? #(> 0.05 (double (worst-error % actions))) sure))))))

(deftest one-passage-is-one-witness
  ;; East of the far corner is the near one. The way round really leads back,
  ;; from every place on it, though five steps east and four north are no way
  ;; back anywhere else. As a law that would make the room a line.
  (let [go (fn [p a] (let [q (mapv + p (compass a))]
                       (cond (and (= p [4 4]) (= a :east)) [0 0]
                             (every? #(< -1 % 5) q) q
                             :else p)))
        round (concat (repeat 4 :east) (repeat 4 :north) [:east])
        learned (fn [seed]
                  (let [r (rng/make-rng seed) names (vec (sort (keys compass)))
                        path (concat round round (repeatedly 1100 #(names (rng/next-int! r 4))))]
                    (learn (displacement/make-learner)
                           (cons [nil [0 0]] (map vector path (rest (reductions go [0 0] path)))))))]
    (doseq [seed (range 4)]
      (is (= 2 (:dimensions (learned seed))) (str "seed " seed)))))

;; Coming out leads back to where the agent went in, however far it walked
;; inside. So `in, step, out, in, out` leads back, and does so from every place
;; that is passed on the way. That is one walk, and no law of how far a step
;; goes. With two such walks it was once taken for one.
(deftest a-walk-in-and-out-is-one-witness
  (let [moves {:a [-1] :b [1] :c [-2] :d [2]}
        doors {[0 [9]] [1 [4]], [0 [3]] [1 [8]]}
        go (fn [[[f p :as here] & outer :as at] a]
             (case a
               :in (if-let [to (doors here)] (cons to at) at)
               :out (or outer at)
               (let [q (mapv + p (moves a))] (if (<= 0 (first q) 11) (cons [f q] outer) at))))
        twice [:in :b :out :in :out]
        ;; from place 5 to the one door, and on to the other
        walks (concat [:d :d] [:a :d :a] twice [:b :a] [:c :c :c] [:b :a] twice [:a :b])]
    (doseq [seed (range 6)]
      (let [r (rng/make-rng seed) names (vec (sort (conj (keys moves) :in :out)))
            path (vec (concat walks (repeatedly 900 #(names (rng/next-int! r 6)))))
            sensed (mapv first (reductions go (list [0 [5]]) path))
            {:keys [dimensions ways]} (displacement/fit sensed path {})]
        (is (= [1 #{:in :out}] [dimensions ways]) (str "seed " seed))))))

(deftest nothing-is-claimed-without-evidence
  (let [noise (fn [seed pool]
                (let [r (rng/make-rng seed)]
                  (vec (cons [nil 0] (repeatedly 1100 (fn [] [([:a :b :c :d] (rng/next-int! r 4)) (rng/next-int! r pool)]))))))]
    (is (not (displacement/sure? (learn (displacement/make-learner) (take 100 (walk 0 compass {:size 8 :pool 5 :steps 100}))))))
    (is (not-any? displacement/sure?
                  (for [seed (range 4) pool [3 20 200]] (learn (displacement/make-learner) (noise seed pool))))
        "actions that have no lasting effect are no moves in a frame")))

(deftest axes-stay-the-same-as-more-is-learned
  (let [record (walk 1 many {:size 10 :pool 20 :steps 4200})
        without (remove #(= :far-east (first %)) (walk 2 (dissoc many :far-east) {:size 10 :pool 20 :steps 2100}))
        before (learn (displacement/make-learner) without)
        after (learn before record)]
    (is (displacement/sure? before))
    (is (nil? (displacement/displacement before :far-east)))
    (is (= (:revision before) (:revision after)))
    (is (= (displacement/displacement before :north) (displacement/displacement after :north)))
    (is (every? #(> 0.05 (Math/abs (double %)))
                (map #(- (double %1) (* 2.0 (double %2)))
                     (displacement/displacement after :far-east) (displacement/displacement after :east)))
        "a new action is placed in the frame already in use")))

;; ---------------------------------------------------------------- orientation

(defn- experience
  "What a learner makes of `steps` random `actions`. `looks` says what is sensed
  in each state, `go` where an action leads."
  [r looks go start actions steps]
  (loop [i 0 state start l (displacement/observe (displacement/make-learner) nil (looks start))]
    (if (= i steps)
      l
      (let [a (actions (rng/next-int! r (count actions))) state (go state a)]
        (recur (inc i) state (displacement/observe l a (looks state)))))))

(defn- opposite? [a b] (every? #(< (Math/abs (double %)) 1.0e-6) (map + a b)))

(deftest what-turns-is-found-without-being-told
  (doseq [seed [1 4 8]]
    (let [r (rng/make-rng seed)
          looks (into {} (for [x (range 8) y (range 8) h (range 4)] [[x y h] (rng/next-int! r 20)]))
          go (fn [[x y h] a]
               (case a
                 :left [x y (mod (dec h) 4)]
                 :right [x y (mod (inc h) 4)]
                 :forward (let [[dx dy] ([[0 1] [1 0] [0 -1] [-1 0]] h) to [(+ x dx) (+ y dy) h]]
                            (if (looks to) to [x y h]))))
          l (experience r looks go [3 3 0] [:left :right :forward] 1100)
          ahead (fn [h] (displacement/displacement l :forward h))]
      (is (displacement/oriented? l))
      (is (= [4 2] [(:headings l) (:dimensions l)]))
      (is (zero? (mod (+ (displacement/turn l :left) (displacement/turn l :right)) 4)))
      (is (zero? (displacement/turn l :forward)))
      (is (opposite? (ahead 0) (ahead 2)))
      (is (opposite? (ahead 1) (ahead 3)))
      (is (not (opposite? (ahead 0) (ahead 1)))))))

(deftest orientation-is-not-about-space
  ;; reading along a chain of calls; :flip changes between callers and callees
  (doseq [seed [1 2]]
    (let [r (rng/make-rng seed)
          looks (into {} (for [f (range 24) reading [0 1]] [[f reading] (rng/next-int! r 15)]))
          go (fn [[f reading] a]
               (case a
                 :flip [f (- 1 reading)]
                 :follow (let [to [(+ f (if (zero? reading) 1 -1)) reading]] (if (looks to) to [f reading]))))
          l (experience r looks go [12 0] [:flip :follow :follow] 1100)]
      (is (= {:flip 1} (:turns l)))
      (is (= [2 1] [(:headings l) (:dimensions l)]))
      (is (opposite? (displacement/displacement l :follow 0) (displacement/displacement l :follow 1))))))

(deftest ways-into-other-frames-are-no-dimensions
  ;; Two planes. `:in` leads from one place of the first into the second, and
  ;; `:out` back to where it was left. Neither is a direction of a plane.
  (doseq [seed [21 22 23]]
    (let [r (rng/make-rng seed)
          moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}
          gate [1 1]
          go (fn [[[f p] & outer :as at] a]
               (case a
                 :in (if (and (= f 0) (= p gate)) (cons [1 [2 2]] at) at)
                 :out (or outer at)
                 (let [q (mapv + p (moves a))]
                   (if (every? #(<= 0 % 3) q) (cons [f q] outer) at))))
          names [:a :b :c :d :in :out]]
      (loop [i 0 at (list [0 [0 0]]) sensed [(first at)] actions []]
        (if (< i 2000)
          (let [a (names (rng/next-int! r 6)) at (go at a)]
            (recur (inc i) at (conj sensed (first at)) (conj actions a)))
          (let [{:keys [dimensions ways displacements]} (displacement/fit sensed actions {:moves 0.01})]
            (is (= 2 dimensions) (str "seed " seed))
            (is (= #{:in :out} ways) (str "seed " seed))
            (is (= #{:a :b :c :d} (set (keys (apply dissoc displacements ways)))) (str "seed " seed))))))))

(defn- with-a-door
  "[sensed actions] of a random walk through two rooms, with a door between
  them that the fifth action opens and closes, from both sides of it."
  [seed steps]
  (let [r (rng/make-rng seed) k (rng/next-int! r 4)
        shown (into {} (for [x (range 8) y (range 4)] [[x y] (rng/next-int! r 60)]))
        moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} actions [:a :b :c :d :door]
        door? #{[3 k] [4 k]}
        look (fn [{:keys [at open]}] (if (and open (door? at)) [:open (first at)] (shown at)))
        act (fn [{:keys [at open] :as w} a]
              (if (= a :door)
                (if (door? at) (update w :open not) w)
                (let [to (mapv + at (moves a)) through? (not= (< (long (first at)) 4) (< (long (first to)) 4))]
                  (if (and (shown to) (or (not through?) (and open (door? at) (door? to)))) (assoc w :at to) w))))]
    (loop [i 0 w {:at [0 0] :open false} sensed [(look w)] acted []]
      (if (= i steps)
        [sensed acted]
        (let [a (if (and (door? (:at w)) (< (rng/next-double! r) 0.3)) :door (nth actions (rng/next-int! r 5))) w (act w a)]
          (recur (inc i) w (conj sensed (look w)) (conj acted a)))))))

(deftest an-action-may-change-the-world-and-not-the-place
  ;; such an action has no direction. Working out what it is went on for ever
  (doseq [seed (range 1 13)]
    (let [[sensed actions] (with-a-door seed 128)]
      (is (not= :never (deref (future (displacement/fit sensed actions {})) 20000 :never))))))
