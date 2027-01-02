(ns holon.columns.algebra-test
  "A domain is a frame with rules of its own. As long as the rules give a signal
  that can be learned from, it does not matter which domain it is, and the engine
  is never told. So what holds in a room has to hold here, where the agent is at
  a statement, a signal is a rule it tries, and it senses the statement that
  comes of it.

  A grid says that a signal does the same everywhere, in whatever order. That is
  so of powers and not of rewriting. What was tried is known without one, so a
  grid has to show in what was not tried yet, and may not cost what was."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as models] [holon.columns.frame-filing :as filing]
            [holon.columns.frame-topology :as topology]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
            [holon.rng :as rng]))

(defn- power
  "x^m y^n multiplied or divided by x or y. No exponent leaves 0..3."
  [[m n :as at] rule]
  (let [[m n :as to] (case rule :times-x [(inc m) n] :over-x [(dec m) n] :times-y [m (inc n)] :over-y [m (dec n)])]
    (if (and (<= 0 m 3) (<= 0 n 3)) to at)))

(defn- rewritten
  "A statement as a rule rewrites it, or as it was if the rule does not apply.
  :swap turns the two sides round, :inside those of its parts."
  [[op a b :as statement] rule]
  (let [turned (fn [[op a b]] [op b a]) part #(if (vector? %) (turned %) %)]
    (case rule
      :swap (turned statement)
      :inside [op (part a) (part b)]
      :expand (cond (= op '+) statement
                    (vector? b) (let [[_ y z] b] ['+ ['* a y] ['* a z]])
                    :else (let [[_ y z] a] ['+ ['* y b] ['* z b]]))
      :collect (if (= op '*) statement
                   (let [[_ p q] a [_ r s] b]
                     (cond (= p r) ['* p ['+ q s]] (= q s) ['* ['+ p r] q] :else statement))))))

(def ^:private powers {:from [0 0] :step power :rules [:times-x :over-x :times-y :over-y]})
(def ^:private rewriting {:from '[* a [+ b c]] :step rewritten :rules [:swap :inside :expand :collect]})

(defn- reached
  "The statements that rules lead to, each with the way there. `may?` says
  whether a rule is tried at a statement."
  [{:keys [step rules]} from may?]
  (loop [ways {from []} [at & more] [from]]
    (if (nil? at) ways
        (let [on (into {} (for [rule rules :when (may? [at rule]) :let [to (step at rule)] :when (not (ways to))] [to (conj (ways at) [rule to])]))]
          (recur (merge ways on) (into (vec more) (keys on)))))))

(defn- walked
  "What is known after so many random rules, and where that ends. It goes on to
  a statement that a rule led on from before, so that it knows a way from there."
  [{:keys [from step rules] :as world} seed steps]
  (let [r (rng/make-rng seed) looks (into {} (map (fn [s] [s (vec (sort (rng/sample-indices r 150 10)))])) (sort-by str (keys (reached world from any?))))]
    (loop [n 0 at from state (models/observe models/nothing nil (looks from)) tried #{}]
      (if (and (<= steps n) (some #(and (tried [at %]) (not= at (step at %))) rules))
        {:state state :at at :tried tried :looks looks}
        (let [rule (rules (rng/next-int! r (count rules))) to (step at rule)]
          (recur (inc n) to (models/observe state rule (looks to)) (conj tried [at rule])))))))

(defn- answers
  "What the agent says each rule leads to, once it went to a statement by what it
  tried: {[:tried answer] times}. If the rule was not tried there it is :untried,
  or :idle if it does not apply, or :beyond if the agent never was where it
  leads. An answer is :right, :wrong if it names a statement that does not come
  of it, :stays if it says the rule does not apply though it does, or :nothing."
  [{:keys [step rules] :as world} {:keys [state at tried looks]}]
  (let [ways (reached world at tried) named (into {} (map (fn [[s look]] [look s])) looks)]
    (frequencies
     (for [[s way] ways :let [there (reduce (fn [state [rule to]] (models/observe state rule (looks to))) state way)]
           rule rules :let [to (step s rule) said (named (models/expected there rule))]]
       [(cond (tried [s rule]) :tried (= to s) :idle (ways to) :untried :else :beyond)
        (cond (nil? said) :nothing (= said to) :right (= said s) :stays :else :wrong)]))))

(def ^:private after
  "How the signals move in the frames there are, and what `answers` tells, after a walk."
  (memoize (fn [world seed steps] (let [{:keys [state] :as known} (walked world seed steps)] {:grids (set (vals (models/grids state))) :told (answers world known)}))))

(def ^:private letters "The rules of the powers." (ruled/in-any-order (:rules powers) [[:over-x :times-x] [:over-y :times-y]]))
(def ^:private of-letters "Their grid." (:moves (topology/grid letters)))

(def ^:private walks (for [steps [32 64 128] seed [1 2 3]] [seed steps]))

(deftest what-was-tried-is-known-and-no-statement-is-claimed-that-does-not-come-of-it
  (doseq [[domain world] [["powers" powers] ["rewriting" rewriting]] [seed steps :as walk] walks :let [{:keys [told grids]} (after world seed steps)]]
    (println " " domain walk (into (sorted-map) told) (mapv #(into (sorted-map) %) grids))
    (testing [domain walk]
      (is (= #{:right} (set (for [[known said] (keys told) :when (= known :tried)] said))) "what was tried")
      (is (not-any? #(= :wrong (second %)) (keys told)) "what was not"))))

(deftest where-the-order-does-not-matter-what-was-not-tried-is-known
  ;; what its rules take to say is paid for between 32 and 128 steps
  (doseq [[seed steps :as walk] walks :when (not= 64 steps) :let [{:keys [told grids]} (after powers seed steps)]]
    (testing walk
      (if (= steps 32)
        (is (= #{{}} grids) "it is not said before that")
        (do (is (= #{of-letters} grids) "one axis for each letter, and to divide undoes to multiply")
            ;; that a rule does not apply may be likely where it often did not
            (is (= 0 (get told [:untried :nothing] 0)) "the agent has an idea of all that leads to another statement it met"))))))

(deftest where-the-order-matters-there-is-no-grid
  (doseq [[seed steps :as walk] walks]
    (is (= #{{}} (:grids (after rewriting seed steps))) walk)))

(defn- priced
  "What the powers cost by the last `steps` of a walk, if a frame may have their
  grid and by links alone, each with what its rules take to say."
  [seed steps & [of]]
  (let [{:keys [rules]} powers of (or of 64) {:keys [state]} (walked powers seed of) log (subvec (:log state) (- of steps) of)
        price (fn [& some] (+ (#'filing/in-hindsight (#'filing/lived (assoc state :log log) (into [ruled/links-only] some) true)) (proposals/price (map topology/says some) (count rules))))]
    {:grid (price letters) :links (price) :found (= #{of-letters} (set (vals (models/grids state))))}))

(deftest what-a-relation-takes-to-say-is-weighed-against-all-that-was-sensed
  (doseq [seed [2 4]] ; in the third walk the later half makes up for it as well, which tells nothing
    (testing seed
      (let [half (priced seed 32) all (priced seed 64)]
        (is (< (:links half) (:grid half)) "it is said once, and the later half does not make up for it")
        (is (< (:grid all) (:links all)) "all of it does")
        (is (:found all) "so it is found")))))

(deftest as-long-as-both-cost-the-same-neither-is-claimed
  ;; That a rule does what it did at a statement before counts once for what it does
  ;; elsewhere. By that the grid takes 74.96 nats in the seventh walk after 74 steps, and
  ;; links alone 75.63. After 64 it is 70.42 against 68.15
  (let [{:keys [grid links]} (priced 7 74 74) {:keys [told]} (after powers 7 74)]
    (is (< (abs (- grid links)) 1.0))
    (is (= #{:right} (set (for [[known said] (keys told) :when (= known :tried)] said))) "what was tried is known either way")
    (is (not-any? #(= :wrong (second %)) (keys told)) "and nothing wrong is said of the rest")))

(defn- one-more
  "Powers with one more rule. `:clear` makes a one of all, which no rule undoes.
  `:turn` makes i of a one, -1 of that and so on, and is back after four times."
  [rule]
  (let [turned {[0 0] [:unit 1] [:unit 1] [:unit 2] [:unit 2] [:unit 3] [:unit 3] [0 0]}]
    (-> powers (update :rules conj rule)
        (assoc :step (fn [at rule] (case rule :clear (if (= :unit (first at)) at [0 0]) :turn (turned at at) (if (= :unit (first at)) at (power at rule))))))))

(deftest a-rule-that-does-something-else-is-not-on-the-grid
  (doseq [rule [:clear :turn] :let [world (one-more rule) {:keys [told grids]} (after world 2 128)]]
    (println "  powers and" rule (into (sorted-map) told) (mapv #(into (sorted-map) %) grids))
    (testing rule
      (is (= #{of-letters} (disj grids {})) "but the others are")
      (is (= #{:right} (set (for [[known said] (keys told) :when (= known :tried)] said))) "what was tried is known")
      (is (not-any? #(= :wrong (second %)) (keys told)) "and nothing is claimed that is not so"))))
