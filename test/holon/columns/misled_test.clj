(ns holon.columns.misled-test
  "Senses that tell what is not so. Whoever knows its way takes that for what it is: nothing is
  known by it, as if that sense had told nothing. But if a place shows it again and again it has changed."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames]
            [holon.columns.senses :as senses]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.two-senses :refer [at by-one-sense called foretold known likely lived look-of sensed senses-of step visit worlds]]
            [holon.columns.walks :as walks]))

(def ^:private strange @#'structure-test/strange)

(def ^:private all-worlds
  "Each world with a sense that is misled: the only one there is, or one of two."
  (vec (concat (for [[name world] by-one-sense] [(str name ", its only sense") name world :sight]) (for [[name world] worlds sense (senses-of world)] [(str name ", " sense) name world sense]))))

(defn- misled "A walk in which a sense tells at some moments, {moment what}, what is not so." [walk sense told]
  (vec (map-indexed (fn [i [signal w missing]] [signal w (if-let [what (get told i)] {sense what} missing)]) walk)))
(defn- ends-well "How likely the signals from where a walk ended are to show what they do, but for the one that changes something, each." [{:keys [signals leads] :as world} state w] (mapv #(foretold world state % (leads w %)) (rest signals)))

(def ^:private clean-before-then
  (memoize (fn [name world seed moment]
             (let [[_ knew] (known name world)
                   steps (visit world seed 12)
                   [before after] (split-at (inc moment) steps)
                   well (lived world knew before)
                   then-well (lived world well (take 2 after))]
               [steps before after well then-well]))))

(deftest who-is-misled-once-still-knows-where-it-is-and-what-comes
  ;; next to one that was told what is so. At that moment the place may as well have changed, or it was led somewhere
  ;; else, so it is less sure. After two steps it knows
  (doseq [[what name world sense] all-worlds seed [5 6] moment [3 6]]
    (testing (str what " " seed " at " moment)
      (let [[walk knew] (known name world)
            [_ before after well then-well] (clean-before-then name world seed moment)
            here (called walk (:at (second (last before))))
            bad (lived world knew (misled before sense {moment [:never sense]}))
            w (second (second after)) then (called walk (:at w))
            then-bad (lived world bad (take 2 after))]
        (is (= [] (strange bad)))
        (is (< 0.05 (at bad here) (at well here)))
        (is (< (- (at then-well then) 0.15) (at then-bad then)))
        (doseq [[p q] (map vector (ends-well world then-bad w) (ends-well world then-well w))] (is (< (- q 0.15) p)))))))

(def ^:private clean-not-so
  (memoize (fn [name {:keys [from] :as world} seed]
             (let [[_ knew] (known name world)
                   steps (visit world seed 10)
                   well (lived world knew (conj steps [nil from]))
                   sure (peek (reduce (fn [[state all] [signal w :as now]] [(:state (step world state now)) (conj all (foretold world state signal w))]) [well []] (rest steps)))]
               [steps well (/ (reduce + sure) 10.0)]))))

(deftest nothing-is-learned-from-what-is-not-so
  ;; the visit is over, and it knows as many places as who was told what is so, and as much of what comes on that way
  (doseq [[what name {:keys [from] :as world} sense] all-worlds seed [5 6]]
    (testing (str what " " seed)
      (let [[_ knew] (known name world)
            [steps well q] (clean-not-so name world seed)
            bad (lived world knew (conj (misled steps sense {3 [:never sense] 7 [:never-either sense]}) [nil from]))
            sure (fn [state] (peek (reduce (fn [[state all] [signal w :as now]] [(:state (step world state now)) (conj all (foretold world state signal w))]) [state []] (rest steps))))
            p (/ (reduce + (sure bad)) 10.0)]
        (is (= (reduce max (frames/outline well)) (reduce max (frames/outline bad))))
        (is (= [] (strange bad)))
        (is (< (- q 0.05) p) (pr-str p q))))))

(deftest what-a-place-shows-again-and-again-is-so
  ;; it comes back to a place that shows something else since. The first time that may be a mistake
  (doseq [[what name {:keys [signals leads from] :as world} sense] all-worlds]
    (testing what
      (let [[_ knew] (known name world) there (second signals) to (leads from there) back (some (fn [signal] (when (= from (leads to signal)) signal)) signals) as {sense [:never sense]}
            again (iterate (fn [state] (lived world state [[there to as] [back from]])) (lived world knew [[nil from]]))
            sure (fn [state] (first (likely (:hypotheses (frames/generative-step state (frames/place-belief state) there {})) (look-of state (sensed world to as)))))
            [before once _ _ _ often] (map sure (take 6 again))]
        (is (< before 0.01)) (is (< once often)) (is (< 0.9 often))))))

(deftest all-that-may-be-told-adds-up-to-one
  ;; all that this sense ever told, and something new, with the others as they are if there are others
  (doseq [[what name {:keys [signals from] :as world} sense] all-worlds :when (= :sight sense)]
    (testing what
      (let [[walk knew] (known name world) state (lived world knew [[nil from]]) told (get-in world [:senses sense]) patterns (conj (vec (distinct (map (fn [[_ w]] [sense (told w)]) walk))) [:never sense])
            p (fn [signal what] (Math/exp (double (:log-likelihood (step world state [signal from {sense what}])))))]
        (doseq [signal (conj (vec (take 3 signals)) nil)] (is (<= 0.96 (reduce + (map #(p signal %) patterns)) 1.0000001) signal))))))

(deftest a-sense-that-is-wrong-again-and-again-is-trusted-less
  ;; the same odd look at many places. At last it misleads nobody any more
  (doseq [[what name world sense] all-worlds]
    (testing what
      (let [[walk knew] (known name world) odd (zipmap (range 4 41 6) (repeat [:never sense])) steps (misled (visit world 5 40) sense odd)
            states (rest (reductions (fn [state now] (:state (step world state now))) knew steps)) sure (mapv (fn [i] (at (nth states i) (called walk (:at (second (steps i)))))) (sort (keys odd)))]
        (is (< (first sure) (if (= :sight sense) 0.7 0.92))) (is (< (first sure) (peek sure))) (is (< 0.95 (peek sure)) (pr-str sure))
        (is (<= 4 (get-in (last states) [:usual [::senses/wrong sense] true])) "most of them are held for wrong")))))

(deftest what-a-sense-told-instead-it-may-tell-again
  ;; the same odd look came at three places. It comes sooner than one that never came
  (doseq [[what name world sense] all-worlds]
    (testing what
      (let [[_ knew] (known name world) state (lived world knew (misled (visit world 5 20) sense (zipmap [4 9 14] (repeat [:never sense])))) [signal w] (peek (visit world 5 21))
            [same other] (map (fn [told] (Math/exp (double (:log-likelihood (step world state [signal w {sense told}]))))) [[:never sense] [:never-either sense]])]
        (is (< (* 10 other) same))))))

(def ^:private often-misled
  "What one makes of the world who knows its way, and then finds these senses wrong now and then, one after the other."
  (memoize
    (fn [world knew senses]
      (lived world knew (vec (map-indexed (fn [i [signal w]] [signal w (when (zero? (mod i 4)) (let [sense (nth senses (mod (quot i 4) (count senses)))] {sense [:never sense]}))]) (visit world 5 48)))))))

(deftest a-visit-may-begin-with-what-is-not-so
  (doseq [[what name world sense] all-worlds]
    (testing what
      (let [[walk knew] (known name world) steps (visit world 6 1) state (lived world (often-misled world knew [sense]) (misled steps sense {0 [:never sense]}))]
        (is (< 0.4 (at state (called walk (:at (second (peek steps)))))) "one step later it knows where it is")))))

(deftest all-senses-may-be-wrong-at-once
  ;; one step later it is as sure as who sensed nothing then
  (doseq [[name world] worlds seed [5 6 7]]
    (testing (str name " " seed)
      (let [[walk knew] (known name world) all (senses-of world) knew (often-misled world knew all) steps (visit world seed 4) here (called walk (:at (second (peek steps))))
            [bad dark] (map #(at (lived world knew (assoc-in steps [3 2] %)) here) [(into {} (map (juxt identity (partial vector :never))) all) (set all)])]
        (is (< (- dark 0.15) bad))))))
