(ns holon.columns.by-senses-test
  "Several senses of a place, some of which may tell the same, or nothing of it, or are missing for good.
  What each tells counts for what it adds to all others, and no more."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames]
            [holon.columns.ruled :as ruled]
            [holon.columns.two-senses :as two :refer [at called close? likely look-of lived senses-of step visit worlds]]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

;; ------------------------------------------------------------ the same worlds with other senses

(defn- copies "The world with so many senses more that tell what the last one does." [{:keys [senses] :as world} n]
  (let [[_ what] (last (sort-by key senses))] (assoc world :senses (into senses (map (fn [i] [(keyword (str "z" i)) what])) (range n)))))

(defn- by-chance "The walk with so many senses more that each tell one of four things, whichever it is by chance, or with how likely `alike` it is what the last sense tells."
  [{:keys [senses] :as world} n alike walk]
  (let [r (rng/make-rng 77) what (val (last (sort-by key senses)))]
    (mapv (fn [[signal w]] [signal w (into {} (for [i (range n) :let [copy? (< (rng/next-double! r) alike) i (keyword (str "z" i)) any (rng/next-int! r 4)]] [i (if copy? [:as (what w)] [:any any])]))]) walk)))

(defn- told "What all senses tell, and those that go by chance, but for the `missing`." [world w more missing]
  (reduce dissoc (into (two/sensed world w nil) (map (fn [[sense what]] [sense (walks/pattern [sense what])])) more) missing))
(defn- through "The states after a walk of such a world, [state nats], `missing` telling which senses are at each moment."
  [world state walk & [missing]]
  (reduce (fn [[state nats] [i [signal w more]]]
            (let [{now :state p :log-likelihood} (frames/observe-transition state {:signal signal :shows (told world w more (when missing (missing i)))} {})] [now (- nats p)]))
          [state 0.0] (map-indexed vector walk)))

(defn- beginner [{:keys [moves]}] (ruled/known-to (ruled/by-moves moves)))
(defn- walks-of [name world] (vec (mapcat #(visit world % 24) (two/seeds name))))
(defn- where "How likely the agent is where it is, after a walk." [walk state] (at state (called walk (:at (second (peek walk))))))

(def ^:private walked-through
  "Memoized baseline walk and resulting `[walk state nats]` for immutable `[name world]`."
  (memoize (fn [name world]
             (let [walk (walks-of name world)
                   [state nats] (through world (beginner world) walk)]
               [walk state nats]))))

;; ------------------------------------------------------------------- sums

(defn- all-that-may-come "Whatever each of some senses may tell, what it knows and what it never met." [world state senses]
  (reduce (fn [all sense] (for [shown all what (conj (vec (distinct (map (fn [w] (get (two/sensed world w nil) sense)) (:known-at state)))) (walks/pattern [:never sense]))] (assoc shown sense what))) [{}] senses))

(deftest all-that-some-senses-may-tell-adds-up-to-one
  ;; with each of three missing in turn, now, before that, or both
  (doseq [[name {:keys [from] :as world0}] worlds
          :let [world (copies world0 1)
                [walk state] (walked-through name world)
                states (mapv second walk)
                all (senses-of world)
                state-at (assoc state :known-at states)
                told-for (memoize #(vec (all-that-may-come world state-at (remove #{%} all))))
                was-groups (cons [nil (cons nil all)] (for [sense all] [sense [nil sense]]))]
          [was nows] was-groups
          :let [[before] (through world state [[nil from]] (constantly (when was [was])))]
          signal (take 2 (:signals world))
          now nows]
    (testing (str name ", without " was " and then without " now ", " signal)
      (let [told (told-for now)]
        (is (close? 1.0 (reduce + (map #(Math/exp (double (:log-likelihood (frames/observe-transition before {:signal signal :shows %} {})))) told)) 1.0e-3))))))

;; ------------------------------------------------------- what a sense adds

(defn- where-asked "How likely the agent is where it is, conditioned on views that were asked (excluding `never-asked` open view mass)." [walk state]
  (let [open (reduce + 0.0 (map :weight (remove :own (frames/explanations state))))]
    (/ (where walk state) (- 1.0 (double open)))))

(deftest who-is-told-the-same-again-knows-no-more
  (doseq [[name world] worlds :let [[walk alone nats] (walked-through name world)] n [1 4]]
    (testing (str name ", " n " more")
      (let [more (copies world n) [_ state dearer] (walked-through name more)]
        (is (< (- dearer nats) (* n 25.0)) "to find out that it is the same is paid for once")
        (is (= (frames/outline alone) (frames/outline state)))
        (is (close? (where walk alone) (where-asked walk state) 0.02))))))

(deftest what-goes-by-chance-tells-nothing-of-the-place
  (doseq [[name world] worlds :let [[walk alone] (walked-through name world)] [what alike] {"by chance" 0.0 "the same half of the time" 0.5}]
    (testing (str name ", " what)
      (let [[state] (through world (beginner world) (by-chance world 1 alike walk))]
        (is (= (frames/outline alone) (frames/outline state)) "there is no other place because of it")
        (is (< (- (where walk alone) 0.05) (where walk state)))))))

(deftest a-sense-that-is-gone-for-good-is-as-if-it-never-was
  (doseq [[name world] worlds sense (senses-of world)]
    (testing (str name " without " sense)
      (let [walk (walks-of name world) more (copies world 1) ; the first one told something once
            [alone nats] (through (update more :senses dissoc sense) (beginner world) walk) [state dearer] (through more (beginner world) walk #(when (pos? %) [sense]))]
        (is (= (frames/outline alone) (frames/outline state)))
        (is (close? (where walk alone) (where walk state) 0.05))
        (is (< (- dearer nats) 10.0))))))
