(ns holon.bench.objects
  "Things met one after the other, and swapped without a word: are they known
  again? The setup follows the unsupervised benchmarks of Monty
  (thousandbrainsproject/tbp.monty, docs/overview/benchmark-experiments.md).
  The senses differ, so only the kind of result can be compared.

  A thing has 3 x 3 places, each of which shows one of `:pool` looks. The fewer
  looks, the more alike the things. In every epoch each thing is visited once,
  at random, for `:visit` steps of random moves. `:noise` of the 10 inputs of a
  sensation are others each time. `:turned` turns the thing by any quarter,
  `:repainted` gives it other looks in the last epoch: the look of each kind is
  another one then, and what looked the same still does.

  An engine is {:make (fn []) :observe (fn [t action inputs]) :expected (fn [t action])}.
  The action is nil at the first step of a visit, which is all it is told."
  (:require [clojure.string :as str]
            [holon.columns.models :as models]
            [holon.columns.voting :as voting]
            [holon.rng :as rng]))

(def engines
  {"models" {:make (constantly models/nothing) :observe models/observe :expected models/expected :outline models/outline}})

(def ^:private cells (vec (for [x (range 3) y (range 3)] [x y])))
(def ^:private ways [[0 1] [1 0] [0 -1] [-1 0]])
(def ^:private actions [100 101 102 103])

(defn- noisy [r look noise]
  (let [gone (set (rng/sample-indices r 10 noise))]
    (loop [out (set (keep-indexed #(when-not (gone %1) %2) look))]
      (if (= 10 (count out)) (vec (sort out)) (recur (conj out (rng/next-int! r 150)))))))

(defn- visit
  "One visit of `thing`: [engine state, {:known :after :right}]. It is known if
  nine of the last ten looks were foretold, `:after` as many steps as it took
  to foretell five in a row."
  [{:keys [observe expected]} t thing {:keys [r looks noise turned steps untold slips]}]
  (let [turn (if turned (rng/next-int! r 4) 0) start (cells (rng/next-int! r (count cells)))
        nearest (fn [guess] (apply max-key #(count (filter (set guess) (looks %))) (range (count looks))))
        sense #(noisy r (looks (thing %)) noise)]
    (loop [i 0 at start t (observe t (when untold (actions (rng/next-int! r 4))) (sense start)) log []]
      (if (= i steps)
        [t {:known (<= 9 (count (filter true? (take-last 10 log)))) :right (count (filter true? log))
            :after (or (first (keep-indexed (fn [i xs] (when (every? true? xs) i)) (partition 5 1 log))) steps)}]
        (let [a (rng/next-int! r 4) lead (fn [a] (let [to (mapv + at (ways (mod (+ a turn) 4)))] (if (thing to) to at)))
              ;; at times it goes another way than it means to. What it foretells is about the way it meant
              meant (lead a) to (if (and slips (< (rng/next-double! r) (double slips))) (lead (mod (+ a 1 (rng/next-int! r 3)) 4)) meant) guess (expected t (actions a))]
          (recur (inc i) to (observe t (actions a) (sense to)) (conj log (boolean (when guess (= (nearest guess) (thing meant)))))))))))

(defn run
  "Per epoch [things known in %, median steps until known, looks foretold in %]."
  [{:keys [make] :as engine} {:keys [things pool noise turned repainted untold slips ordered epochs seed steps] :or {things 5 pool 30 noise 0 epochs 4 seed 1 steps 30}}]
  (let [r (rng/make-rng seed) look #(vec (sort (rng/sample-indices r 150 10)))
        looks (vec (repeatedly pool look)) others (vec (repeatedly pool look))
        all (vec (repeatedly things (fn [] (zipmap cells (repeatedly #(rng/next-int! r pool))))))]
    (loop [epoch 0 t (make) out []]
      (if (= epoch epochs)
        {:epochs out :state t :looks looks :all all}
        (let [setup {:r r :noise noise :turned turned :untold untold :slips slips :steps steps :looks (if (and repainted (= epoch (dec epochs))) others looks)}
              [t visits] (reduce (fn [[t visits] i] (let [[t v] (visit engine t (all i) setup)] [t (conj visits v)]))
                                 [t []] (if ordered (range things) (sort-by (fn [_] (rng/next-double! r)) (range things))))]
          (recur (inc epoch) t
                 (conj out [(quot (* 100 (count (filter :known visits))) things)
                            (nth (sort (map :after visits)) (quot things 2))
                            (quot (* 100 (reduce + (map :right visits))) (* things steps))])))))))

(defn asking
  "How many steps it takes to be 95 % sure of what a known thing is, with
  random actions and with those that tell most: {way {:steps :right}}. After
  two rounds of learning. Both start at the same places."
  [{:keys [things pool noise turned seed tries] :or {things 5 pool 30 noise 0 seed 1 tries 60}}]
  (let [{:keys [state looks all]} (run (engines "models") {:things things :pool pool :noise noise :turned turned :seed seed :steps 100 :epochs 2})
        ;; only what is known by now counts, nothing is sorted out anew meanwhile
        state (assoc state :next-fit Long/MAX_VALUE)
        r (rng/make-rng (+ 1000 (long seed))) sense (fn [thing at] (noisy r (looks (thing at)) noise))
        go (fn [thing at a turn] (let [to (mapv + at (ways (mod (+ a turn) 4)))] (if (thing to) to at)))
        ;; the name each thing got, from a long look at it
        names (mapv (fn [thing] (loop [i 0 at [1 1] t (models/observe state nil (sense thing [1 1]))]
                                  (if (= i 60) (first (models/recognized t)) (let [a (rng/next-int! r 4) to (go thing at a 0)] (recur (inc i) to (models/observe t (actions a) (sense thing to)))))))
                    all)
        starts (vec (repeatedly tries (fn [] [(rng/next-int! r things) (cells (rng/next-int! r (count cells))) (if turned (rng/next-int! r 4) 0)])))
        ask (fn [choose [i at turn]]
              (loop [steps 0 at at t (models/observe state nil (sense (all i) at))]
                (let [[id p] (models/recognized t)]
                  (if (or (<= 0.95 (or p 0.0)) (= steps 60))
                    [steps (and (some? id) (= id (names i)))]
                    (let [a (choose t) to (go (all i) at a turn)] (recur (inc steps) to (models/observe t (actions a) (sense (all i) to))))))))
        rated (fn [choose] (let [out (mapv #(ask choose %) starts)] {:steps (/ (reduce + (map first out)) (double tries)) :right (quot (* 100 (count (filter second out))) tries)}))
        random (fn [_] (rng/next-int! r 4))]
    {:random (rated random) :telling (rated (fn [t] (if-let [a (models/telling t)] (- a 100) (random t)))) :names names}))

(defn voting
  "How many steps it takes to be 95 % sure of what a known thing is, for 1, 2,
  .. columns together, with random actions: {columns {:steps :right}}. Each
  column senses something else at each place, as with sensors at different
  spots, or of different kinds. After two rounds of learning."
  [{:keys [things pool noise turned slips untold seed tries most] :or {things 5 pool 30 noise 0 seed 1 tries 60 most 4}}]
  (let [r (rng/make-rng seed) look #(vec (sort (rng/sample-indices r 150 10)))
        looks (vec (repeatedly most #(vec (repeatedly pool look))))
        all (vec (repeatedly things (fn [] (vec (repeatedly most (fn [] (zipmap cells (repeatedly #(rng/next-int! r pool)))))))))
        sense (fn [thing at] (mapv #(noisy r (%1 (%2 at)) noise) looks thing))
        go (fn [at a turn] (let [a (if (and slips (< (rng/next-double! r) (double slips))) (rng/next-int! r 4) a) to (mapv + at (ways (mod (+ a turn) 4)))] (if (some #{to} cells) to at)))
        visit (fn [t thing steps]
                (let [turn (if turned (rng/next-int! r 4) 0)]
                  (loop [i 0 at (cells (rng/next-int! r 9)) t (voting/observe t (when untold (actions (rng/next-int! r 4))) (sense thing at))]
                    (if (= i steps) t (let [a (rng/next-int! r 4) to (go at a turn)] (recur (inc i) to (voting/observe t (actions a) (sense thing to))))))))
        t (reduce (fn [t i] (visit t (all i) 100)) (voting/columns most) (mapcat (fn [_] (sort-by (fn [_] (rng/next-double! r)) (range things))) (range 2)))
        still (fn [t] (update t :columns (fn [cs] (mapv #(assoc % :next-fit Long/MAX_VALUE) cs)))) t (still t)
        names (mapv (fn [thing] (first (voting/recognized (visit t thing 60) 0))) all)
        starts (vec (repeatedly tries (fn [] [(rng/next-int! r things) (cells (rng/next-int! r 9)) (if turned (rng/next-int! r 4) 0) (vec (repeatedly 60 #(rng/next-int! r 4)))])))
        ;; the same walks for all, with only the first `n` columns listened to
        ask (fn [n [i at turn acts]]
              (loop [steps 0 at at t (voting/observe t nil (sense (all i) at))]
                (let [[id p] (voting/recognized (assoc t :columns (subvec (:columns t) 0 n)) 0)]
                  (if (or (<= 0.95 (or p 0.0)) (= steps 60))
                    [steps (and (some? id) (= id (names i)))]
                    (let [a (acts steps) to (go at a turn)] (recur (inc steps) to (voting/observe t (actions a) (sense (all i) to))))))))]
    (into (sorted-map) (for [n [1 2 most]] [n (let [out (mapv #(ask n %) starts)] {:steps (/ (reduce + (map first out)) (double tries)) :right (quot (* 100 (count (filter second out))) tries)})]))))

(def cases
  {"distinct" {} "similar" {:pool 6} "alike" {:pool 3} "noise" {:noise 2} "turned" {:turned true} "repainted" {:repainted true}
   ;; nothing tells that it is another thing now, the action before seems to have led there
   "untold" {:untold true}
   ;; one of ten moves goes another way than meant
   "slips" {:slips 0.1}
   ;; each thing is always followed by the same one
   "ordered" {:ordered true}})

(defn -main
  "ENGINE CASE SEED [THINGS EPOCHS STEPS]. Cases can be joined, as in noise+untold.
  With `asking` as ENGINE, how fast known things are told apart,
  with `voting` how fast by 1, 2 and 4 columns."
  [engine which seed & [things epochs steps]]
  (let [start (System/nanoTime)
        config (cond-> (assoc (reduce merge (map cases (str/split which #"\+"))) :seed (parse-long seed)) things (assoc :things (parse-long things)) epochs (assoc :epochs (parse-long epochs)) steps (assoc :steps (parse-long steps)))]
    (if-let [ask ({"asking" asking "voting" voting} engine)]
      (println (str/upper-case engine) which "seed" seed (ask config) "|" (quot (- (System/nanoTime) start) 1000000000) "s")
      (println "OBJECTS" engine which "seed" seed "| known % / steps until / foretold %, per epoch"
             (let [{:keys [epochs state]} (run (engines engine) config)] [epochs (when-let [outline (:outline (engines engine))] (outline state))])
             "|" (quot (- (System/nanoTime) start) 1000000000) "s"))))
