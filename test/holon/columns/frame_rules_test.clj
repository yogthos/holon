(ns holon.columns.frame-rules-test
  "What follows from the rules of a frame, whatever its signals are and whatever it
  stands for. Which rules hold is not asked here."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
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

(deftest what-is-shown-is-asked-at-each-place-once
  (let [places (fn [where & all] (first (@#'rules/as-places (rules/ruleset :here all plenty) where plenty)))]
    (is (= {[] #{2}} (places {[] #{1 2} [:a :b] #{2 3}} (rule [:a :b] []))) "two ways to one place ask for what both of them do")
    (is (= {[] #{1} [:a] #{2}} (places {[] #{1} [:a] #{2}} (rule [:a :b] []))))
    (is (= {[] #{1}} (places {[] #{1} [:b] #{1 2}} (rule [:b] [] #{1}))) "that they do may go by what has to be shown at the other")
    (is (= {[] #{3} [:b] #{1 2}} (places {[] #{3} [:b] #{1 2}} (rule [:b] [] #{1}))))))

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

(deftest what-was-one-by-two-rules-is-one-by-the-other-still
  (let [known (rules/ruleset :here [(rule [:a :a] []) (assoc (rule [:a :a] []) :provenance #{:seen-again}) (rule [:b :a] [:b])] plenty) less (rules/without known [[:a :a] []] plenty)]
    (is (= [] (word less [:a :a])))
    (is (= [:a :a] (word (rules/without less :seen-again plenty) [:a :a])))))

;; What follows may rest on a rule in one more way: by it two places are one, and then what has to be shown there is asked for once

(defn- some-rules "Three to six rules by chance, most of which hold with some looks only, each called by itself." [seed]
  (let [r (rng/make-rng seed) pick (fn [some] (nth some (rng/next-int! r (count some)))) by-chance (fn [least more] (vec (repeatedly (+ least (rng/next-int! r more)) #(pick [:a :b :c]))))]
    (vec (distinct (for [_ (range (+ 3 (rng/next-int! r 4))) :let [u (by-chance 1 3) v (by-chance 0 2) guard (pick [:all #{1} #{1 2} #{2} #{2 3}])] :when (not= u v)] (assoc (rule u v guard) :provenance #{[u v guard]}))))))
(defn- each-look "All that may be shown if some places have one of these looks each, {way looks}." [where] (reduce (fn [all [way looks]] (for [one all look looks] (assoc one way look))) [{}] where))

(deftest what-follows-names-all-rules-that-it-rests-on
  ;; it has to follow from these alone, if not as the ruleset with these tells it then by going through all words the slow way
  (let [asked (atom 0) all-words (words [:a :b :c] 6)]
    (is (= [] (for [seed (range 160 200) :let [all (some-rules seed)] {:keys [left right where from]} (vals (:rewrites (rules/ruleset :here all 1500))) :when (and (seq (dissoc where [])) (< (count from) (count all)))
                    :let [those (filterv #(some from (:provenance %)) all) known (rules/ruleset :here those 1500)] shown (each-look where)
                    :when (do (swap! asked inc) (not (true? (rules/equivalent? (rules/seen-from known (update-vals shown hash-set)) left right 10000))))
                    :let [so (one-place those shown all-words)] :when (and so (not= (so left) (so right)))]
                [seed left right shown from])))
    (is (< 300 @asked))))

(deftest what-was-asked-for-once-by-a-rule-is-asked-again-without-it
  (testing "if one place would have to show two things nothing follows, but only as long as it is one"
    ;; b leads nowhere where 1 is shown, and it follows from something else that c does so where 1 is shown and 3 where b leads
    (let [more {:left [:c] :right [] :where {[] #{1} [:b] #{3}} :from #{:else}} known (rules/completed (update (rules/ruleset :here [(rule [:b] [] #{1})] plenty) :waiting conj more) plenty)
          told (fn [known] (rules/equivalent? (rules/seen-from known {[] #{1} [:b] #{3}}) [:c] [] plenty))]
      (is (not (true? (told known))))
      (is (true? (told (rules/without known [[:b] []] plenty))))))
  (testing "all that follows without a rule is asked of who had it, and that never denies it"
    (let [asked (atom 0) short (words [:a :b :c] 4) done? (fn [{:keys [pending waiting]}] (and (empty? pending) (empty? waiting)))]
      (is (= [] (for [seed (range 60 100) :let [all (some-rules seed) full (rules/ruleset :here all 1500)] gone all
                      :let [less (rules/without full (first (:provenance gone)) 1500) others (remove #{gone} all) never (rules/ruleset :here others 1500)] :when (and (done? less) (done? never))
                      {:keys [left right where]} (vals (:rewrites never)) shown (each-look where)
                      :when (do (swap! asked inc) (false? (rules/equivalent? (rules/seen-from less (update-vals shown hash-set)) left right 1000))) :when (one-place others shown short)] ; else one place would show two things
                  [seed (:provenance gone) left right shown])))
      (is (< 700 @asked)))))

(deftest a-place-that-is-shown-by-two-ways-shows-what-both-of-them-tell
  (let [known (rules/ruleset :here (map (partial apply rule) [[[:a :b] []] [[:e :e] [] #{1}]]) plenty)]
    (doseq [shown [(array-map [] #{1 2} [:a :b] #{1 3}) (array-map [:a :b] #{1 3} [] #{1 2})]] (is (true? (same? (rules/seen-from known shown) [:e :e] []))))
    (is (true? (same? (rules/seen-from known {(vec (concat (repeat 200 :a) (repeat 200 :b))) #{1}}) [:e :e] [])) "however long the way there is")
    (is (= :unknown (same? (rules/seen-from known {[] #{2} [:a :b] #{1}}) [:e :e] [])) "it can not be both, so nothing is known")))

(deftest what-does-not-count-for-who-goes-there-is-not-denied
  ;; by the look of the place where b leads a and b lead to the same one. A place is not called otherwise for that, but it is not said that they are two
  (let [known (rules/ruleset :here [(rule [:b :b] [] #{1}) (rule [:b :a] [] #{2})] plenty) going (rules/showing known {[] #{1} [:a] #{2} [:b] #{2}})]
    (is (= [[:a] [:b]] (map #(:out (rules/further going [] % plenty)) [[:a] [:b]])))
    (is (not (false? (same? going [:a] [:b]))))
    (is (false? (:complete? (rules/normalize going [:b] plenty))))
    (is (true? (same? (rules/seen-from going {[] #{1} [:b] #{2}}) [:a] [:b])) "who asks what holds there is told")))

(deftest where-something-is-shown-may-take-too-long-to-find
  ;; e e leads back where 1 is shown one step before, and that is found by a long way. The word is read to its end, but too little is left to see that
  (let [long-way (vec (concat (repeat 9 :a) (repeat 9 :b))) known (-> (rules/ruleset :here [(rule [:a :b] [])] plenty) (update :waiting conj {:left [:e :e] :right [] :where {long-way #{1}} :from #{:e}})) known (with-redefs [rules/as-places (fn [_ where budget] [where #{} budget])] (rules/completed known plenty))
        told (map #(rules/further (assoc known :shows {[] #{1}}) [] [:e :e] %) (range 1 60)) known? (fn [{:keys [out open?]}] (and (= [] out) (not open?)))]
    (is (known? (last told)))
    (is (= [] (remove #(or (known? %) (:short? %)) told)) "if it is not known yet that is for want of budget")
    (is (= #{:e [[:a :b] []]} (:from (last told))) "and it rests on what led to that place as well")
    (is (= 1 (count (:waiting (rules/completed (update known :waiting conj {:left [:f :f] :right [] :where {long-way #{1}} :from #{:f}}) 8)))) "what follows waits until there is enough to find it")))

(deftest what-does-not-hold-is-nothing-to-rest-on
  ;; it is asked first whether e e leads where x does, as it does if 2 is shown where c d leads. It is not, so that c d leads back does not matter
  (let [known (rules/ruleset :here [(rule [:c :d] [])] plenty) known (with-redefs [rules/as-places (fn [_ where budget] [where #{} budget])] (rules/completed (update known :waiting into [{:left [:e :e] :right [:x] :where {[:c :d] #{2}} :from #{:x}} {:left [:e :e] :right [] :where {[] #{1}} :from #{:e}}]) plenty))]
    (is (= {:out [] :from #{:e} :open? false} (select-keys (rules/further (assoc known :shows {[] #{1}}) [] [:e :e] plenty) [:out :from :open?])))))

;; -------------------------------------------- only what a change touches is looked at

(deftest one-more-rule-is-asked-only-against-those-it-meets
  (let [far (mapcat (fn [i] [[[[i 0] [i 0]] []] [[[i 0] [i 1] [i 0]] [[i 1]]]]) (range 40)) few (of (take 2 far)) many (of far) with (fn [known] (- (:asked (rules/with-rule known (rule [[0 1] [0 1]] []) plenty)) (:asked known)))]
    (is (pos? (with few)))
    (is (= (with few) (with many)) "however many others there are")
    (is (= 0 (- (:asked (rules/with-rule many (rule [:p :q] [:q :p]) plenty)) (:asked many))) "and one that meets none is asked against none")))

;; --------------------------------------------------- rules that were written down

(def ^:private more-kinds
  "Rules of which a lot follows, and some that hold together where 2 is shown: then the one that came first is used."
  {"a grid" (map (partial apply rule) (concat (undo :a :b) (undo :c :d) (swap :a :c)))
   "algebra" (map (partial apply rule) (concat (undo :expand :collect) (swap :swap :inside) [[[:swap :swap] []] [[:inside :inside] []] [[:expand :swap] [:inside :expand]]]))
   "on ahead, and a quarter turn" (map (partial apply rule) (concat (undo :on :back) [[[:turn :turn :turn :turn] []] [[:turn :turn :on] [:back :turn :turn]]]))
   "two at once" (for [signal [:p :q :r :s :t] [right guard] [[[] #{1 2}] [[:a] #{2 3}]]] (rule [signal signal] right guard))})

(deftest rules-that-were-written-down-go-on-as-those-that-were-not
  ;; text does not tell that something was kept in an order. If all had not followed yet when it was written, what comes next must not depend on that
  (doseq [[what all] (into more-kinds (update-vals kinds (fn [[pairs]] (map (partial apply rule) pairs)))) before [0 10 20 40 80 160]
          :let [known (rules/ruleset :here all before) read-again (edn/read-string (pr-str known)) {:keys [left right]} (first all)]]
    (testing [what before]
      (is (= known read-again))
      (doseq [after [10 20 40 80 160 320]
              [how go-on] (cond-> {"on" #(rules/completed % after) "with one that has nothing to do with them" #(rules/with-rule % (rule [:x :x] []) after)}
                            left (assoc "with one that makes others simpler" #(rules/with-rule % (rule (subvec left 0 1) []) after) "with one less" #(rules/without % [left right] after)))]
        (is (= (go-on known) (go-on read-again)) [after how])))))

;; ------------------------------------------------------- what has to be said of them

(deftest rules-are-said-by-what-was-found-if-it-takes-too-long-to-look-for-shorter-words
  (let [pairs [[[:a :a] []] [[:b :b] []] [[:a :b :a :b :a :b] []] [[:b :a :b :a :b :a] []] [[:a :b :a :a] [:b :a :b :a]]]
        told (fn [pairs budget & [found]] (rules/said (rules/ruleset nil (map (partial apply rule) pairs) (or found plenty)) (map (partial apply rule) pairs) [:a :b] budget))]
    (is (= {:back [[:a :a] [:b :b]] :same [[[:b :a :b] [:a :b :a]]]} (told pairs 20000)))
    (doseq [budget [0 10] pairs [pairs (reverse pairs) (remove #{[[:a :b :a :b :a :b] []]} pairs)]]
      (is (= (told pairs 20000) (told pairs budget)) "it is the same by whichever rules, and what follows from those before is left out"))
    (is (every? (set (concat [[[:a :a] []] [[:b :b] []]] pairs)) (:same (told pairs 0 0))) "as they are if nothing was found yet"))
  (testing "and what goes by a look is said with it"
    (let [rules [(rule [:a :a] []) (rule [:x] [:a] #{1 2})]]
      (is (= {:back [[:a :a]] :guarded [[[:x] [:a] #{1 2}]]} (rules/said (rules/ruleset nil rules plenty) rules [:a :x] 0))))))
