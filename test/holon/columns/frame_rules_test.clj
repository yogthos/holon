(ns holon.columns.frame-rules-test
  "What follows from the rules of a frame, whatever its signals are and whatever it
  stands for. Which rules hold is not asked here."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]))

(def ^:private plenty 3000)
(defn- rule "Two words that lead to the same place, called by themselves." [left right & [guard]] {:guard (or guard :all) :left left :right right :provenance #{[left right]}})
(defn- undo "Two signals that undo each other." [a b] [[[a b] []] [[b a] []]])
(defn- swap "Their order does not matter." [a b] [[[a b] [b a]]])
(defn- of "A frame with rules, [[left right] ..], and what follows from them as far as the budget goes." [pairs & [budget]] (rules/ruleset :here (map (partial apply rule) pairs) (or budget plenty)))
(defn- word [known w] (:word (rules/normalize known w plenty)))
(defn- same? [known u v] (rules/equivalent? known u v plenty))
(defn- words "All words of these signals up to a length, the simplest ones first." [signals most] (vec (mapcat identity (take (inc most) (iterate (fn [some] (for [w some s signals] (conj w s))) [[]])))))

;; ------------------------------------------------------------- all kinds of rules

(def ^:private kinds
  "What rules make of words."
  {"b undoes a" [(undo :a :b) {[:a :b] [], [:b :a] [], [:a :a :b] [:a], [:b :a :b] [:b], [:b :b :a :a :a] [:a], [:b :b] [:b :b]}]
   "the order does not matter" [(swap :a :b) {[:b :a] [:a :b], [:b :a :b :a] [:a :a :b :b]}]
   "a undoes itself" [[[[:a :a] []]] {[:a :a] [], [:a :a :a] [:a], [:b :a :a :b] [:b :b]}]
   "a cycle" [[[[:a :a :a] []]] {[:a :a :a] [], [:a :a :a :a :a] [:a :a]}]
   "once is as good as twice" [[[[:a :a] [:a]]] {[:a :a :a] [:a], [:a :b :a :a] [:a :b :a]}]
   "a longer way round" [[[[:a :b :c] [:d :e]]] {[:a :b :c] [:d :e], [:d :a :b :c :c] [:d :d :e :c], [:d :e] [:d :e]}]
   "one that clears all" [(concat (undo :a :b) [[[:a :c] [:c]] [[:b :c] [:c]] [[:c :c] [:c]]]) {[:a :a :c] [:c], [:c :a :b :c :a] [:c :a], [:b :c :c] [:c]}]
   "a moves nothing" [[[[:a] []]] {[:a :b :a] [:b]}]
   "no rules" [[] {[] [], [:a :b :a] [:a :b :a]}]})

(deftest a-word-is-brought-to-the-simplest-that-leads-to-the-same-place
  (doseq [[what [pairs come]] kinds :let [known (of pairs)] [from to] come]
    (testing [what from]
      (let [told (rules/normalize known from plenty)]
        (is (= to (:word told)))
        (is (:complete? told))
        (is (= to (word known to)) "that one stays as it is")
        (is (true? (same? known from to)))))))

(deftest words-that-lead-elsewhere-stay-apart
  (doseq [[what pairs some] [["what undoes itself says nothing of the order" [[[:a :a] []] [[:b :b] []]] [[] [:a] [:b] [:a :b] [:b :a] [:a :b :a]]]
                             ["what clears all is not undone" [[[:a :c] [:c]] [[:c :c] [:c]]] [[] [:a] [:c] [:c :a] [:a :a]]]
                             ["to undo in one order says nothing of the other" [[[:a :b] []]] [[] [:b :a] [:b :b :a :a]]]
                             ["a longer way" [[[:a :b :c] [:d :e]]] [[:a :b] [:b :c] [:d] [:e] [:e :d]]]]
          :let [known (of pairs)] u some v some]
    (is (= (= u v) (same? known u v)) [what u v])))

(deftest signals-may-be-anything
  (doseq [[a b] [[1 2] ["up" "down"] ['x 'y] [[:turn 90] [:turn -90]] [:a "a"] [1 :one]] :let [known (of (undo a b))]]
    (is (= [a] (word known [a b a])) [a b])))

;; --------------------------------------------- against all frames where the rules hold

(defn- led "Where a word leads from a place by {signal [where from each place]}." [frame at word] (reduce (fn [at signal] (nth (frame signal) at)) at word))

(defn- frames-with
  "All frames of so many places in which rules hold for :a and :b, each of which
  leads from every place to some place."
  [places pairs]
  (let [ways (reduce (fn [all _] (for [way all to (range places)] (conj way to))) [[]] (range places)) holds? (fn [frame] (every? (fn [[u v]] (every? #(= (led frame % u) (led frame % v)) (range places))) pairs))]
    (filterv holds? (for [a ways b ways] {:a a :b b}))))

(deftest what-is-said-holds-in-each-frame-with-the-rules-and-what-is-denied-fails-in-one
  (doseq [pairs [(undo :a :b) (swap :a :b) [[[:a :a] []]] [[[:a :a :a] []] [[:b :b] []]] [[[:a :a] [:a]]] [[[:a :b] [:a]]] [[[:a :b] [:b]] [[:b :b] [:b]]]
                 [[[:a :a] []] [[:b :b] []] [[:a :b :a :b :a :b] []]] ; all orders of three things
                 (concat [[[:a :a] []] [[:b :b] []]] (swap :a :b)) [[[:a :a :a] [:b]]]]
          :let [known (of pairs) all (mapcat #(frames-with % pairs) [1 2 3 4]) some (words [:a :b] 3)]]
    (testing pairs
      (doseq [[i u] (map-indexed vector some) v (subvec some 0 i) :let [told (same? known u v) alike? (fn [{:keys [a] :as frame}] (every? #(= (led frame % u) (led frame % v)) (range (count a))))]]
        (is (= told (every? alike? all)) [u v])))))

;; ------------------------------------------------- signals that make up a grid

(def ^:private plane {:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]})
(def ^:private crossed "The same, by other names: what undoes a signal does not come next to it." {:a [1 0] :c [-1 0] :b [0 1] :d [0 -1]})
(def ^:private hexagons {:a [1 0] :b [0 1] :c [-1 1] :d [-1 0] :e [0 -1] :f [1 -1]})
(def ^:private grids
  {"a plane" [plane (concat (undo :a :b) (undo :c :d) (swap :a :c)) nil]
   "crossed" [crossed (concat (undo :a :c) (undo :b :d) (swap :a :b)) nil]
   "hexagons" [hexagons (concat (undo :a :d) (undo :b :e) (undo :c :f) (swap :a :b) [[[:a :c] [:b]]]) nil]
   "a ring of four" [{:a [1] :b [-1]} (concat (undo :a :b) [[[:a :a :a :a] []]]) [4]]
   "two switches" [{:a [1 0] :b [0 1]} (concat [[[:a :a] []] [[:b :b] []]] (swap :a :b)) [2 2]]
   "a tube" [plane (concat (undo :a :b) (undo :c :d) (swap :a :c) [[[:c :c :c] []]]) [nil 3]]
   "twice as far" [{:a [1] :b [-1] :c [2] :d [-2]} (concat (undo :a :b) (undo :c :d) [[[:a :a] [:c]]]) nil]})

(defn- sum [moves round word] (let [at (reduce #(mapv + %1 (moves %2)) (mapv (constantly 0) (val (first moves))) word)] (if round (mapv #(if %2 (mod %1 %2) %1) at round) at)))

(deftest a-word-leads-as-far-as-its-signals-do-in-any-order
  (doseq [[what [moves pairs round]] grids :let [known (of pairs) all (words (vec (sort (keys moves))) (if (< 4 (count moves)) 3 4)) simplest (reduce (fn [m w] (let [at (sum moves round w)] (if (m at) m (assoc m at w)))) {} all)]]
    (testing what
      (is (every? (fn [w] (let [{:keys [word complete?]} (rules/normalize known w plenty)] (and complete? (= word (simplest (sum moves round w)))))) all) "the simplest word of all that lead there")
      (is (every? (fn [[u v]] (= (= (sum moves round u) (sum moves round v)) (same? known u v))) (partition 2 (sort-by hash all))) "and whether two do is known"))))

(deftest the-grid-of-a-frame-follows-from-its-rules
  (doseq [[what [moves pairs round]] grids :let [{grid :moves :as known} (rules/grid (of pairs))]]
    (testing what
      (is (= (set (keys moves)) (set (keys grid))))
      (let [all (words (vec (sort (keys moves))) 3) at (fn [word] (reduce (partial rules/step known) (rules/origin known) word))]
        (is (= (count (distinct (map at all))) (count (distinct (map (partial sum moves round) all))) (count (distinct (map (juxt at (partial sum moves round)) all)))) "the same words lead to the same place"))))
  (doseq [[what pairs] (dissoc (update-vals kinds first) "b undoes a" "a undoes itself" "a cycle")]
    (is (= {} (rules/grid (of pairs))) [what "is no grid"])))

(deftest a-grid-is-the-same-whichever-rules-led-to-it
  (let [{[_ pairs] "hexagons"} grids others (concat (undo :a :d) (undo :b :e) (undo :c :f) (swap :c :e) [[[:b :f] [:a]]])]
    (is (= (rules/grid (of pairs)) (rules/grid (of others)) (rules/grid (of (reverse pairs)))))
    (doseq [[u v] others] (is (true? (same? (of pairs) u v)) [u v]))))

(deftest what-is-not-on-the-grid-is-a-word-between-ways-on-it
  ;; e leads back by itself, and nothing is said of the order of e and the others
  (let [known (of (concat (undo :a :c) (undo :b :d) (swap :a :b) [[[:e :e] []]]))]
    (is (= [:a :b :e :b] (word known [:b :a :e :e :e :a :b :c])))
    (is (false? (same? known [:a :e] [:e :a])))
    (is (true? (same? known [:a :e :b :d :e :c] [])))
    (is (= {} (rules/grid known)) "so there are no coordinates for all of it")))

;; ------------------------------------------------------ where a rule holds

(deftest a-rule-holds-in-its-frame-only
  (let [known (rules/ruleset 7 [(assoc (rule [:a :a] []) :frame-id 7)] plenty)]
    (is (= [] (word known [:a :a])))
    (is (= 7 (:frame-id (first (:rules known)))))
    (is (thrown? Exception (rules/with-rule known (assoc (rule [:b :b] []) :frame-id 8) plenty)))
    (testing "one that is born with the rules of another goes its own way"
      (let [born (rules/for-frame known 8) more (rules/with-rule born (rule [:b :b] []) plenty)]
        (is (= [8 [] [:b :b]] [(:frame-id (first (:rules born))) (word born [:a :a]) (word born [:b :b])]))
        (is (= [[] []] [(word more [:b :b]) (word (rules/without more [[:a :a] []] plenty) [:b :b])]))
        (is (= [[:b :b] []] [(word known [:b :b]) (word known [:a :a])]) "the other one has not changed")))))

(deftest a-rule-may-hold-only-where-something-is-shown
  (let [known (rules/ruleset :here [(rule [:e :e] [] #{:door})] plenty) seen (partial rules/seen-from known)]
    (is (= [:unknown {:word [:e :e] :complete? false}] [(same? known [:e :e] []) (select-keys (rules/normalize known [:e :e] plenty) [:word :complete?])]) "nothing is told of what is shown")
    (is (= [true false :unknown] (map #(same? (seen %) [:e :e] []) [{[] #{:door}} {[] #{:wall}} {[:a] #{:door}}])) "a door, something else, and what is not known")
    (is (= :unknown (same? (seen {[] #{:door :wall}}) [:e :e] [])) "it may be either")
    (is (= [[:a] [:a :e :e]] (map #(word (seen {[:a] #{%}}) [:a :e :e]) [:door :wall])) "further on what counts is shown there")
    (is (= :unknown (same? (seen {[] #{:door}}) [:a :e :e] [:a])) "and not where the way began")))

(deftest what-follows-from-two-rules-holds-where-both-do
  (let [known (rules/ruleset :here [(rule [:a :b] [:c] #{1}) (rule [:b :d] [:f] #{2})] plenty) ask (fn [shown] (same? (rules/seen-from known shown) [:c :d] [:a :f]))]
    (is (= [true false false :unknown :unknown] (map ask [{[] #{1} [:a] #{2}} {[] #{1} [:a] #{3}} {[] #{2} [:a] #{2}} {[] #{1}} {}])))))

;; -------------------------------------------- what is not known is not denied

(deftest what-could-not-be-looked-at-is-unknown
  (let [pairs [[[:a :b] [:c]] [[:b :d] [:f]]]]
    (testing "that both rules can be used on a b d was not looked at yet"
      (is (= [:unknown :unknown] (map #(rules/equivalent? (of pairs 0) [:c :d] % 0) [[:a :f] [:g]])))
      (is (false? (:complete? (rules/normalize (of pairs 0) [:c :d] 0)))))
    (testing "and with more to spend it is"
      (is (= [true false] (map #(rules/equivalent? (of pairs 0) [:c :d] % 100) [[:a :f] [:g]])))
      (is (= {:word [:a :f] :complete? true} (select-keys (rules/normalize (of pairs) [:c :d] 100) [:word :complete?])))))
  (testing "a word that takes more steps than may be made"
    (let [once (of [[[:e :e] [:e]]]) often (vec (repeat 60 :e))]
      (is (= :unknown (rules/equivalent? once often [:e :f] 5)))
      (is (false? (:complete? (rules/normalize once often 5))))
      (is (= [[:e] false] [(word once often) (same? once often [:e :f])]))))
  (testing "what follows from a b a = b a b never ends, so nothing is ever denied"
    (let [known (of [[[:a :b :a] [:b :a :b]]] 200)]
      (is (true? (rules/equivalent? known [:a :b :a :a] [:b :b :a :b] 200)))
      (is (= :unknown (rules/equivalent? known [:a] [:b] 200))))))

(deftest what-follows-is-the-same-in-whatever-order-the-rules-came
  (let [pairs [[[:a :a] []] [[:b :b] []] [[:a :b :a :b :a :b] []] [[:c :a] [:a :c]]] all (words [:a :b :c] 4) told (fn [known] (mapv #(select-keys (rules/normalize known % plenty) [:word :complete?]) all))]
    (is (apply = (map (comp told of) [pairs (reverse pairs) (concat (drop 2 pairs) (take 2 pairs))])))))

;; -------------------------------------------------------- proofs, and rules that go

(deftest what-rested-on-a-rule-goes-with-it
  (let [pairs [[[:a :b] [:c]] [[:b :d] [:f]] [[:x :x] []]] known (rules/remember (of pairs) [[:c :d] [:a :b] [:x :x :x]] plenty) from (fn [known w] (:from (:proof (rules/normalize known w plenty))))
        less (rules/without known [[:b :d] [:f]] plenty)]
    (is (= #{[[:a :b] [:c]] [[:b :d] [:f]]} (from known [:c :d])) "it follows from both")
    (is (= #{[[:x :x] []]} (from known [:x :x :x])))
    (is (= #{} (from known [:c])))
    (is (= [[:c :d] #{}] [(word less [:c :d]) (from less [:c :d])]))
    (is (= [[:c] [:x] [:b :d]] (map #(word less %) [[:a :b] [:x :x :x] [:b :d]])) "the others hold as before")
    (is (< (:version known) (:version less)))
    (is (= #{[:a :b] [:x :x :x]} (set (map peek (keys (:normal less))))) "and what is known of words stays, if it did not rest on it")
    (let [never (of (remove #{[[:b :d] [:f]]} pairs)) told (fn [known] (mapv #(select-keys (rules/normalize known % plenty) [:word :complete?]) (words [:a :b :c :d :f :x] 3)))] (is (= (told never) (told less)) "as if it had never been there"))))

(deftest what-was-one-by-two-rules-is-one-by-the-other-still
  (let [known (rules/ruleset :here [(rule [:a :a] []) (assoc (rule [:a :a] []) :provenance #{:seen-again}) (rule [:b :a] [:b])] plenty) less (rules/without known [[:a :a] []] plenty)]
    (is (= [] (word less [:a :a])))
    (is (= [:a :a] (word (rules/without less :seen-again plenty) [:a :a])))))

(deftest a-rule-that-ties-the-grid-goes-and-so-does-the-grid
  (let [[_ pairs] (grids "crossed") known (of pairs) less (rules/without known [[:a :b] [:b :a]] plenty)]
    (is (= {} (rules/grid less)))
    (is (false? (same? less [:a :b] [:b :a])))
    (is (= [] (word less [:a :b :d :c])))
    (is (= (rules/grid known) (rules/grid (rules/with-rule less (rule [:b :a] [:a :b]) plenty))))))

;; -------------------------------------------- only what a change touches is looked at

(deftest one-more-rule-is-asked-only-against-those-it-meets
  (let [far (mapcat (fn [i] [[[[i 0] [i 0]] []] [[[i 0] [i 1] [i 0]] [[i 1]]]]) (range 40)) few (of (take 2 far)) many (of far) with (fn [known] (- (:asked (rules/with-rule known (rule [[0 1] [0 1]] []) plenty)) (:asked known)))]
    (is (pos? (with few)))
    (is (= (with few) (with many)) "however many others there are")
    (is (= 0 (- (:asked (rules/with-rule many (rule [:p :q] [:q :p]) plenty)) (:asked many))) "and one that meets none is asked against none")))
