(ns holon.columns.frame-rules-test
  "What follows from the rules of a frame, whatever its signals are and whatever it
  stands for. Which rules hold is not asked here."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
            [holon.rng :as rng]))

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
   "one of them is never undone" [{:a [1 0] :b [-1 0] :c [0 1]} (concat (undo :a :b) (swap :a :c)) nil]
   "none is ever undone" [{:a [1 0 0] :b [0 1 0] :c [0 0 1]} (concat (swap :a :b) (swap :a :c) (swap :b :c)) nil]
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
  (doseq [[what pairs] (dissoc (update-vals kinds first) "b undoes a" "a undoes itself" "a cycle" "the order does not matter")]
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

;; Two rules may both be used on one word though they do not hold in all the same places. What follows holds where both do

(deftest what-follows-from-a-rule-within-another-is-known-where-both-hold
  ;; which side is the simpler one goes by the names, so the first is asked with others as well. The second rule is used `at` a way from where the first one is
  (doseq [[what broad narrow at u v] [["at its beginning" [[:x :b] []] [[:x] [:a]] [] [:a :b] []] ["at its beginning, by other names" [[:a :b] []] [[:a] [:x]] [] [:x :b] []]
                                      ["in the middle" [[:b :x :c] []] [[:x] [:a]] [:b] [:b :a :c] []] ["at its end" [[:b :x] [:c]] [[:x] [:a]] [:b] [:b :a] [:c]] ["all of it" [[:x :b] [:c]] [[:x :b] [:d]] [] [:d] [:c]]]
          rules (let [[a b :as both] [(rule (first broad) (second broad) #{1 2}) (rule (first narrow) (second narrow) #{1 3})]] [both [b a]])
          :let [with (fn [budget] (reduce #(rules/with-rule %1 %2 budget) (rules/ruleset :here) rules)) seen (fn [known here there] (rules/seen-from known (if (= [] at) {[] (if (= here there) #{here} #{})} {[] #{here} at #{there}}))) told #(select-keys (rules/normalize % u plenty) [:word :complete?])]]
    (testing (str what ", " (:left (first rules)) " first")
      (is (true? (same? (seen (with plenty) 1 1) u v)) "both hold")
      (is (= {:word v :complete? true} (told (seen (with plenty) 1 1))))
      (is (false? (:complete? (told (seen (with 0) 1 1)))) "that was not looked at yet")
      (is (false? (same? (if (= [] at) (seen (with plenty) 2 2) (seen (with plenty) 1 2)) u v)) "only the first one holds"))))

(deftest a-condition-on-where-the-rule-itself-leads-is-no-circle
  ;; What holds at a place depends on what is shown there, and which place that is on what holds. b leads back from where 1 is shown, and a undoes b where
  ;; 2 is shown. So if b leads from the one to the other, a does so too: to know that a and b lead to one place one has to know what is shown there
  (doseq [[what all] {"on itself" [(rule [:b :b] [] #{1}) (rule [:b :a] [] #{2})] "on each other" [(rule [:b :b] [] #{1}) (rule [:b :a] [] #{2}) (rule [:a :a] [] #{1}) (rule [:a :b] [] #{2})]}]
    (testing what
      (let [ask (fn [shown budget] (rules/equivalent? (rules/seen-from (rules/ruleset :here all budget) shown) [:a] [:b] budget))]
        (is (true? (ask {[] #{1} [:b] #{2}} plenty)))
        (is (not (true? (ask {[] #{1} [:b] #{1}} plenty))) "nothing says so if 1 is shown there")
        (is (= [:unknown :unknown :unknown] (map #(ask % plenty) [{} {[] #{1}} {[] #{1} [:b] #{1 2}}])) "what is shown is not known")
        (let [told (map (partial ask {[] #{1} [:b] #{2}}) (range 0 400 3))] (is (= [:unknown true] (distinct told)) "the more there is to spend the more is known, and it is never denied")))
      (is (false? (:complete? (rules/normalize (rules/ruleset :here all plenty) [:b :b :a] plenty))) "and it does not say that this is all"))))

(defn- one-place
  "Which words lead to the same place, the slow way: {word simplest one} for all these
  words, by going on until nothing more is said. nil if a place would show two things."
  [rules shown all]
  (let [simpler @#'rules/simpler signals (distinct (keep peek all)) root (fn [of w] (let [to (of w)] (if (= to w) w (recur of to)))) join (fn [of u v] (if (and (of u) (of v)) (let [[a b] (sort simpler [(root of u) (root of v)])] (assoc of b a)) of))]
    (loop [of (zipmap all all)]
      (let [looks (reduce (fn [looks [way look]] (update looks (root of way) (fnil conj #{}) look)) {} shown)
            more (reduce (fn [of w] (let [at (root of w) here (looks at) of (reduce (fn [of signal] (join of (conj w signal) (conj at signal))) of signals)]
                                      (reduce (fn [of {:keys [guard left right]}] (if (or (= :all guard) (and here (every? guard here))) (join of (into w left) (into w right)) of)) of rules))) of all)]
        (cond (some #(< 1 (count %)) (vals looks)) nil (= more of) (into {} (map (fn [w] [w (root of w)])) all) :else (recur more))))))

(deftest what-is-so-is-never-denied
  ;; two or three rules by chance, each only where some looks are shown, and what is shown at the first places. Asked with much to spend and with little
  (let [asked (for [seed (range 120)
                    :let [r (rng/make-rng seed) pick (fn [some] (nth some (rng/next-int! r (count some)))) by-chance (fn [least more] (vec (repeatedly (+ least (rng/next-int! r more)) #(pick [:a :b :c]))))
                          all (vec (for [_ (range (+ 2 (rng/next-int! r 2))) :let [u (by-chance 1 3) v (by-chance 0 3) guard (pick [:all #{1} #{1 2} #{2} #{1 3}])] :when (not= u v)] (rule u v guard)))
                          shown (into {} (map (fn [way] [way (pick [1 2 3])])) [[] [:a] [:b] [:c]]) so (one-place all shown (words [:a :b :c] 5))]
                    :when so :let [seen (fn [budget] (rules/seen-from (rules/ruleset :here all budget) (update-vals shown hash-set))) much (seen plenty) little (rng/next-int! r 40) less (seen little)]
                    u (words [:a :b :c] 2) v (words [:a :b :c] 2) :when (and (not= u v) (= (so u) (so v)))]
                [(rules/equivalent? much u v 300) (rules/equivalent? less u v little) seed u v])]
    (println "  asked of" (count asked) "that are the same:" (frequencies (map first asked)) "and with little to spend" (frequencies (map second asked)))
    (is (= [] (filter (fn [[much less]] (or (false? much) (false? less))) asked)))
    (is (< (* 0.85 (count asked)) (count (filter (comp true? first) asked))) "and most of it is known")))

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

(deftest a-budget-that-just-does-is-enough
  (testing "for a rule of four signals"
    (let [with (fn [budget] (rules/ruleset :here [(rule [:c :b :c] [:b])] budget))]
      (is (= [1 1 1 1 0 0] (map (comp count :waiting with) (range 6))))
      (is (= [[:c :b :c] [:b]] (map #(word (with %) [:c :b :c]) [3 4])))))
  (testing "for a rule that may hold there or not: that is not known, but it was read to the end"
    (let [with (fn [budget] (rules/ruleset :here [(rule [:e :e] [] #{1}) (rule [:e :e :b] [:c])] budget))]
      (is (= [1 0] (map (comp count :waiting with) [5 6])))
      (is (= :unknown (rules/equivalent? (with 6) [:c] [:b] 100)))))
  (testing "for what follows from two rules"
    ;; that no rule meets itself is seen first and takes 1, then c d = a f takes 1 and its 4 signals, and once more 1 and 4 to be taken in
    (let [known (rules/ruleset :here [(rule [:a :b] [:c]) (rule [:b :d] [:f])] 6)]
      (is (= [[4 0] [3 0] [3 0] [2 1] [2 1] [2 0]] (map #(let [{:keys [pending waiting]} (rules/completed known %)] [(count (filter (fn [[_ a b]] (and (< a 2) (< b 2))) pending)) (count waiting)]) [0 1 5 6 10 11])))
      (is (= [:unknown true] (map #(rules/equivalent? known [:c :d] [:a :f] %) [10 11]))))))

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

(deftest what-rules-say-is-the-same-however-they-came
  ;; what more a rule says may take signals off a grid, or put them on one. Taken back they are as they were, and with it again as with it, also if it was there first
  (let [r (rng/make-rng 5) signals [:a :b :c :d] word (fn [most] (vec (repeatedly (rng/next-int! r (inc most)) #(nth signals (rng/next-int! r 4))))) says (juxt :shape :names :undone :closed :grid)
        all-known? (fn [{:keys [parts pending]}] (every? (fn [[_ _ _ signal]] (:grid (parts signal))) pending))
        tries (for [_ (range 300) :let [[more & some] (distinct (remove (partial apply =) (repeatedly (inc (rng/next-int! r 4)) #(vector (word 4) (word 2)))))] :when some]
                (let [known (of some) with (rules/with-rule known (apply rule more) plenty) less (rules/without with more plenty)] [more some [known less] [with (rules/with-rule less (apply rule more) plenty) (of (cons more some)) (of (reverse (cons more some)))]]))
        done (filter (fn [[_ _ & states]] (every? all-known? (apply concat states))) tries)]
    (is (< 120 (count done)))
    (doseq [[more some without with] done]
      (is (apply = (map says without)) [more some])
      (is (apply = (map says with)) [more some]))))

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

;; ---------------------------------------------------- what it takes to say them

(defn- leading-back "What is said of a frame if these words lead back and no order matters." [& words] (rules/says-of words))
(defn- all-sets
  "What may be said of so many signals with some words that are no longer than that."
  [n longest some]
  (let [signals (range n) sorted (filter (partial apply <=) (filter seq (words signals longest))) more (fn [sets] (distinct (for [set sets word sorted :when (neg? (compare [(count (peek set)) (peek set)] [(count word) word]))] (conj set word))))]
    (vals (into {} (map (juxt rules/grid-of rules/says-of)) (mapcat identity (take some (iterate more (map vector sorted))))))))

(deftest it-takes-as-much-to-say-whichever-rules-led-there
  (let [short [[1 4] [2 5] [3 6] [1 3 5]] says (fn [& words] (:back (rules/says-of words)))]
    (is (= short (says [1 4] [2 5] [3 6] [1 3 5] [2 4 6]) (says [2 4 6] [3 6] [1 3 5] [2 5] [1 4])))
    (is (= short (:back (rules/says (rules/ruleset 7 (rules/in-any-order [[1 4] [2 5] [3 6] [2 4 6]]) plenty)))) "as the frame itself tells it")
    (is (= {:back [] :either [0 0]} (rules/says-of []) (rules/says (rules/ruleset 7)))) "nothing is said where there are none")
  (is (= {:back [] :either [3 3]} (rules/says (of (concat (swap :a :b) (swap :a :c) (swap :b :c))))) "that no order matters is said for each two axes"))

(defn- in-full
  "What it takes to say rules if nothing is known of how often such rules hold: each
  time that there is one more, how long both sides are and which signals are in them.
  A word leads back, and for each two axes the order does not matter, [a b] = [b a]."
  [{:keys [back either]} signals]
  (let [rule (fn [left right] (+ (* (+ 3 left right) (Math/log 2.0)) (* (+ left right) (Math/log signals))))] (+ (reduce + 0.0 (map #(rule (count %) 0) back)) (* (first either) (rule 2 2)))))

(deftest the-first-rules-cost-about-what-it-takes-to-say-them
  (is (= 0.0 (rules/price [] 4)) "nothing is said")
  (doseq [[signals words] [[4 [[1 2]]] [4 [[1 2] [3 4]]] [6 [[1 4] [2 5] [3 6] [1 3 5]]]] :let [says (apply leading-back words)]]
    (is (< 0.6 (/ (rules/price [says] signals) (in-full says signals)) 1.2) words)))

(deftest what-held-before-makes-the-next-ones-cheaper
  ;; how likely a rule is has been learned from those that held and those that did not, whichever signals they name
  (let [price (fn [& sets] (rules/price (map (partial apply leading-back) sets) 9)) first-ones (price [[1 2] [3 4]]) others [[1 3] [2 4]] of-algebra [[5 6] [7 8]]]
    (doseq [[what more] {"the same signals, related differently" others "other signals" of-algebra}]
      (is (< (- (price [[1 2] [3 4]] more) first-ones) (* 0.6 first-ones)) what))
    (let [each (map (fn [n] (/ (apply price (take n (for [a (range 1 9) b (range (inc a) 10)] [[a b]]))) n)) [1 2 4 8 16])]
      (is (apply > each) "each one more costs less"))
    (is (< (- (price [[1 2] [3 4]] others) first-ones) (- (price [[1 2 3]] others) (price [[1 2 3]]))) "of the kind that held before, not of any other")))

(deftest that-there-are-no-rules-stays-the-likeliest-before-anything-was-sensed
  ;; whatever may be said has its share of what is likely, and to say nothing costs nothing. So all of it together may
  ;; not have much, else to have so many to choose from would be a proof of its own
  (doseq [[n longest some] [[1 6 1] [2 6 2] [3 4 3]] :let [sets (remove (comp empty? :back) (all-sets n longest some)) shares (map #(Math/exp (- (rules/price [%] n))) sets)]]
    (println "  sets of" n "signals:" (count sets) "together" (reduce + shares) "the likeliest" (reduce max shares))
    (is (< (reduce + shares) 0.25) [n longest])))
