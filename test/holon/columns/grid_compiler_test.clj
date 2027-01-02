(ns holon.columns.grid-compiler-test
  "Coordinates out of rules: which rules allow for them, and that they tell the same
  as the rules do, only sooner."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.grid-compiler :as compiler]
            [holon.rng :as rng]))

(def ^:private plenty 3000)
(defn- rule "Two words that lead to the same place, called by themselves." [left right & [guard]] {:guard (or guard :all) :left left :right right :provenance #{[left right]}})
(defn- undo "Two signals that undo each other." [a b] [[[a b] []] [[b a] []]])
(defn- swap "Their order does not matter." [a b] [[[a b] [b a]]])
(defn- of "The topology of a frame with rules, [[left right] ..], as far as the budget goes." [pairs & [budget]] (topology/by-rules :here (map (partial apply rule) pairs) (or budget plenty)))
(defn- word [known w] (:word (topology/normalize known w plenty)))
(defn- same? [known u v] (topology/equivalent? known u v plenty))
(defn- words "All words of these signals up to a length, the simplest ones first." [signals most] (vec (mapcat identity (take (inc most) (iterate (fn [some] (for [w some s signals] (conj w s))) [[]])))))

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
      (is (every? (fn [w] (let [{:keys [word complete?]} (topology/normalize known w plenty)] (and complete? (= word (simplest (sum moves round w)))))) all) "the simplest word of all that lead there")
      (is (every? (fn [[u v]] (= (= (sum moves round u) (sum moves round v)) (same? known u v))) (partition 2 (sort-by hash all))) "and whether two do is known"))))

(deftest the-grid-of-a-frame-follows-from-its-rules
  (doseq [[what [moves pairs round]] grids :let [{grid :moves :as known} (topology/grid (of pairs))]]
    (testing what
      (is (= (set (keys moves)) (set (keys grid))))
      (let [all (words (vec (sort (keys moves))) 3) at (fn [word] (reduce (partial compiler/step known) (compiler/origin known) word))]
        (is (= (count (distinct (map at all))) (count (distinct (map (partial sum moves round) all))) (count (distinct (map (juxt at (partial sum moves round)) all)))) "the same words lead to the same place"))))
  (doseq [[what pairs] {"what clears all can not be undone" (concat (undo :a :b) [[[:a :c] [:c]] [[:b :c] [:c]] [[:c :c] [:c]]]) "once is as good as twice" [[[:a :a] [:a]]] "a longer way round" [[[:a :b :c] [:d :e]]] "a moves nothing" [[[:a] []]] "no rules" []}]
    (is (= {} (topology/grid (of pairs))) [what "is no grid"])))

(deftest a-grid-is-the-same-whichever-rules-led-to-it
  (let [{[_ pairs] "hexagons"} grids others (concat (undo :a :d) (undo :b :e) (undo :c :f) (swap :c :e) [[[:b :f] [:a]]])]
    (is (= (topology/grid (of pairs)) (topology/grid (of others)) (topology/grid (of (reverse pairs)))))
    (doseq [[u v] others] (is (true? (same? (of pairs) u v)) [u v]))))

(deftest that-no-order-matters-may-follow-from-the-rules
  ;; nobody says it of any two signals here. For a and c it follows, as both ways lead where b does, and then all of them are on a grid. So does it for two factors by which something is multiplied
  (let [hexagon (concat (undo :a :d) (undo :b :e) (undo :c :f) [[[:a :c] [:b]] [[:f :b] [:a]]])
        factors (concat (undo :times-2 :over-2) (undo :times-3 :over-3) (undo :times-6 :over-6) [[[:times-2 :times-3] [:times-6]] [[:over-3 :times-6] [:times-2]]])]
    (doseq [[what pairs said] [["hexagons" hexagon (swap :a :c)] ["factors" factors (swap :times-2 :times-3)]] :let [known (of pairs) grid (topology/grid (of (concat pairs said)))]]
      (testing what
        (is (= 6 (count (:moves grid))))
        (is (= grid (topology/grid known) (topology/grid (of (reverse pairs)))))
        (is (= (topology/says (of (concat pairs said))) (topology/says known)) "so as much is to be said, whichever rules led there")
        (is (= {} (topology/grid (of pairs 0))) "not before that was followed")
        (let [with (topology/with-rule known (rule [:y :z] []) plenty)]
          (is (= {} (topology/grid with)) "there may be more signals that are on none")
          (is (some #{grid} (map :grid (vals (:modules with)))) "and it stays as other rules come")
          (is (= grid (topology/grid (topology/without with [[:y :z] []] plenty))) "and go"))
        (is (= {} (topology/grid (topology/without known (vec (last pairs)) plenty))) "but not without what it follows from"))))
  (testing "nor has it to be said that a signal can be undone where it follows"
    ;; c leads from where a does to where b does, so it can be undone, by e and a
    (is (= (topology/grid (of (second (grids "hexagons")))) (topology/grid (of (concat (undo :a :d) (undo :b :e) (swap :a :b) [[[:a :c] [:b]] [[:f :b] [:a]]])))))
    (is (= 3 (count (:moves (topology/grid (of (concat (swap :a :b) (swap :a :c) (swap :b :c))))))) "where nothing is said of them none has to")
    (is (= {} (topology/grid (of (concat (swap :a :b) (swap :a :c) (swap :b :c) [[[:a :b] [:c :c]]])))) "but if two ways lead to one place it matters"))
  (testing "where one order is not the same as the other there is no grid"
    (is (= {} (topology/grid (of (concat (undo :a :b) [[[:c :c] []] [[:c :a :c] [:b]]])))) "c turns all round")
    (is (= {} (topology/grid (of [[[:a :a] []] [[:b :b] []] [[:a :b :a :b :a :b] []]]))))))

(deftest what-is-not-on-the-grid-is-a-word-between-ways-on-it
  ;; e leads back by itself, and nothing is said of the order of e and the others
  (let [known (of (concat (undo :a :c) (undo :b :d) (swap :a :b) [[[:e :e] []]]))]
    (is (= [:a :b :e :b] (word known [:b :a :e :e :e :a :b :c])))
    (is (false? (same? known [:a :e] [:e :a])))
    (is (true? (same? known [:a :e :b :d :e :c] [])))
    (is (= {} (topology/grid known)) "so there are no coordinates for all of it")))

;; ---------------------------------------- signals that lead as their place shows

(def ^:private plane-rules (concat (undo :a :b) (undo :c :d) (swap :a :c)))
(defn- arrows "On a plane x leads as an arrow on the floor points, and on a line, as if by numbers, to the other one of a pair." [what]
  ({"arrows on a plane" [[:a :b :c :d :x] (concat plane-rules [[[:x] [:a] #{1 2}] [[:x] [:c] #{3}]])]
    "the other one of a pair" [[:a :b :x] (concat (undo :a :b) [[[:x] [:a] #{1 2}] [[:x] [:b] #{3}]])]
    "pairs in a ring" [[:a :x] [[[:a :a :a :a :a :a] []] [[:x] [:a] #{1 2}] [[:x :a] [] #{3}]]]} what))

(deftest a-signal-may-lead-on-a-grid-as-its-place-shows
  (let [with (fn [& guarded] (topology/grid (of (concat plane-rules guarded)))) grid (with [[:x] [:a] #{1 2}] [[:x] [:c] #{3}])]
    (is (= {:x {[1 0] #{1 2} [0 1] #{3}}} (:by-look grid)))
    (is (= (topology/grid (of plane-rules)) (dissoc grid :by-look)) "all else is as it was")
    (testing "in whatever words that is said"
      (doseq [ways [[[[:x :b] [] #{1 2}] [[:x :a] [:a :c] #{3}]] [[[:x] [:a] #{1}] [[:x :d] [] #{3}] [[:x :c] [:c :a] #{2}]] [[[] [:x :d] #{3}] [[:a :c] [:x :c] #{1 2}]]]]
        (is (= grid (apply with ways)) ways)))
    (testing "that some of what holds everywhere holds with some looks says nothing"
      (doseq [no-news [[[:a :b] [] #{1}] [[:a :c :b] [:c] #{3 4}] [[] [:d :c] #{2}]]]
        (is (= (topology/grid (of plane-rules)) (with no-news)) no-news)
        (is (= grid (with [[:x] [:a] #{1 2}] no-news [[:x] [:c] #{3}])) no-news)
        (is (= (topology/says (of plane-rules)) (topology/says (of (conj (vec plane-rules) no-news)))) no-news))
      (let [ring [[[:a :a :a] []]]] (is (= (topology/grid (of ring)) (topology/grid (of (conj ring [[:a :a] [:a :a :a :a :a] #{1}])))) "nor does it if it goes round")))
    (testing "which look that is"
      (is (= [[5 7] [5 7] [4 8] nil :unknown :unknown [5 7] :unknown :unknown] (map #(compiler/step grid [4 7] :x %) [#{1} #{2} #{3} #{4} #{} nil #{1 2} #{1 3} #{1 4}])))
      (is (= [[5 7] nil] (map #(compiler/step grid [4 7] % #{3}) [:a :y])) "the others lead where they do"))
    (testing "what else is said of some looks makes no grid"
      (doseq [[what guarded] {"of a signal that leads as far everywhere" [[[:a] [:c] #{1}]] "of what is shown further on" [[[:a :x] [:c] #{1}]] "of two signals of which nothing else is known" [[[:x :y] [:a] #{1}]]
                              "of one that is given twice" [[[:x :x] [] #{1}]] "that one leads as another that goes by its place itself" [[[:x] [:y] #{1}] [[:y] [:a] #{1}]] "two ways for one look" [[[:x] [:a] #{1 2}] [[:x] [:c] #{2 3}]] "next to one that does" [[[:x] [:a] #{1}] [[:a] [:c] #{2}]]}]
        (is (= {} (apply with guarded)) what))
      (is (= {} (topology/grid (of [[[:x] [:a] #{1}]]))) "nor does it if nothing is said that holds everywhere"))
    (testing "a way on it goes by the others only, whatever the signals are called"
      (doseq [name [:x :0 :z]] (is (= [:a :a :a :c] (compiler/way-to (get-in (of (conj (vec plane-rules) [[name] [:a] #{1}])) [:modules :a]) [3 1] 1000)) name)))
    (testing "if no order matters only by what follows from the rules"
      (let [follows (concat (undo :a :d) (undo :c :e) [[[:a :c] [:b]] [[:c :a] [:b]]])] (is (= {:x {[1 0] #{1}}} (:by-look (topology/grid (of (concat follows [[[:x] [:a] #{1}]]))))))))
    (testing "where it leads rests on no rule as long as it is not known what is shown"
      (let [known (of (concat plane-rules [[[:x] [:a] #{1}]])) from (fn [looks] (-> (topology/showing known (constantly looks)) (topology/normalize [:x] plenty) :proof :from))]
        (is (= #{} (from nil)))
        (is (contains? (from #{1}) [[:x] [:a]]))))
    (testing "where the others can not be undone it takes more to know how far it leads"
      (let [with (fn [& guarded] (topology/grid (of (concat (swap :a :c) guarded))))]
        (is (= {:x {[1 1] #{1}}} (:by-look (with [[:x] [:a :c] #{1}]))))
        (is (= {} (with [[:x :a] [:a :c] #{1}])) "x and then a leads as far as a and c, but from there a may lead to one place from two")))))

(deftest what-a-signal-does-as-its-place-shows-is-said-in-as-few-words-as-can-be
  (doseq [what ["arrows on a plane" "the other one of a pair" "pairs in a ring"] :let [[signals pairs] (arrows what) known (of pairs) {free true guarded false} (group-by #(= 2 (count %)) pairs) ruleset (fn [pairs] (rules/ruleset nil (map #(dissoc (apply rule %) :frame-id) pairs) 10000))]]
    (testing what
      (is (seq (:moves (topology/grid known))))
      (is (= (update (rules/said (ruleset pairs) (map (partial apply rule) guarded) signals 10000 (ruleset free)) :guarded set) (update (select-keys (topology/says known) [:guarded]) :guarded set)) "as by the rules alone")
      (is (= (dissoc (topology/says known) :guarded) (topology/says (of free))) "next to what is said without that")))
  (is (= [[[:a :a] [:x] #{1}] [[:x] [:d] #{2}]] (sort-by (comp vec peek) (:guarded (topology/says (of (concat plane-rules [[[:x] [:a :a] #{1}] [[:x] [:d] #{2}]])))))) "the simpler one comes last"))

;; ----------------------------------------------------- only a quicker way to the rules

(deftest a-grid-says-what-the-rules-say
  ;; the rules alone may take longer, or never come to an end. Where they do say something it is the same
  (let [asked (for [[what [moves pairs]] (assoc grids "one more that is on none" [(assoc plane :e nil) (concat (undo :a :b) (undo :c :d) (swap :a :c) [[[:e :e] []]])])
                    :let [known (of pairs) alone (rules/ruleset :here (map (partial apply rule) pairs) plenty) all (words (vec (sort (keys moves))) (if (< 4 (count moves)) 2 3))]
                    [u v] (concat (partition 2 1 (sort-by hash all)) (partition 2 (sort-by (juxt (comp hash frequencies) hash) all)))]
                [what u v (rules/equivalent? alone u v plenty) (same? known u v)])]
    (println "  asked" (count asked) "by the rules alone:" (frequencies (map #(nth % 3) asked)) "and with coordinates:" (frequencies (map peek asked)))
    (is (= [] (filter (fn [[_ _ _ alone with]] (and (not= :unknown alone) (not= alone with))) asked)))
    (is (= #{true false} (set (map peek asked))) "with coordinates there is always an answer")
    (is (every? pos? (map (frequencies (map #(nth % 3) asked)) [true false])) "and there is something to compare")))

(deftest with-looks-a-grid-says-what-the-rules-say
  (let [asked (for [what ["arrows on a plane" "the other one of a pair" "pairs in a ring"] :let [[signals pairs] (arrows what) known (of pairs) alone (rules/ruleset :here (map (partial apply rule) pairs) plenty) all (words signals (if (< 4 (count signals)) 2 3))]
                    shown [{} {[] #{1}} {[] #{3}} {[] #{4}} {[] #{1 3}} {[] #{1} [:a] #{3}} {[] #{3} [:a] #{2}} {[:a] #{1}}] [u v] (concat (partition 2 1 (sort-by hash all)) (partition 2 (sort-by (juxt (comp hash frequencies) hash) all)))]
                [what shown u v (rules/equivalent? (rules/seen-from alone shown) u v plenty) (topology/equivalent? (topology/seen-from known shown) u v plenty)])]
    (println "  asked" (count asked) "by the rules alone:" (frequencies (map #(nth % 4) asked)) "and with coordinates:" (frequencies (map peek asked)))
    (is (= [] (take 5 (filter (fn [[_ _ _ _ alone with]] (and (not= :unknown alone) (not= alone with))) asked))))
    (is (every? pos? (map (frequencies (map peek asked)) [true false :unknown])) "it is known, or not as something is not shown")
    (is (every? pos? (map (frequencies (map #(nth % 4) asked)) [true false])) "and there is something to compare")))

(deftest what-is-compiled-tells-which-rules-it-rests-on
  (let [pairs (concat (undo :a :b) [[[:e :f] [:g]] [[:f :h] [:i]]]) {:keys [version modules settled proof complete?] :as known} (of pairs)]
    (is (= [0 #{:a :b} true] [version settled complete?]))
    (is (= #{:a :b :e :f :g :h :i} (set (keys modules)) (:names known)))
    (is (= (set (map vec pairs)) (:from proof)))
    (is (= (set (map vec (undo :a :b))) (:from (modules :a))) "each part only on its own")
    (testing "one more rule makes the next version, and what it is not about is taken as it is"
      (let [more (topology/with-rule known (rule [:i :i] []) plenty)]
        (is (= [1 true] [(:version more) (:complete? more)]))
        (is (identical? (modules :a) ((:modules more) :a)))
        (is (not= (modules :e) ((:modules more) :e)))
        (is (= (topology/grid (of (undo :a :b))) (:grid ((:modules more) :a))))))
    (testing "and what the budget did not reach is not taken for all there is"
      (is (false? (:complete? (of pairs 0))))
      (is (true? (:complete? (of (undo :a :b) 0))) "coordinates need none of that"))))

;; -------------------------------------------------------- rules that come and go

(deftest a-rule-that-ties-the-grid-goes-and-so-does-the-grid
  (let [[_ pairs] (grids "crossed") known (of pairs) less (topology/without known [[:a :b] [:b :a]] plenty)]
    (is (= {} (topology/grid less)))
    (is (false? (same? less [:a :b] [:b :a])))
    (is (= [] (word less [:a :b :d :c])))
    (is (= (topology/grid known) (topology/grid (topology/with-rule less (rule [:b :a] [:a :b]) plenty))))))

(deftest what-rules-say-is-the-same-however-they-came
  ;; what more a rule says may take signals off a grid, or put them on one. Taken back they are as they were, and with it again as with it, also if it was there first
  (let [r (rng/make-rng 5) signals [:a :b :c :d] word (fn [most] (vec (repeatedly (rng/next-int! r (inc most)) #(nth signals (rng/next-int! r 4))))) says (juxt :shape :names :undone :closed :grid)
        all-known? (fn [{:keys [settled normal-forms]}] (every? (fn [[_ _ _ signal]] (contains? settled signal)) (:pending normal-forms)))
        tries (for [_ (range 300) :let [[more & some] (distinct (remove (partial apply =) (repeatedly (inc (rng/next-int! r 4)) #(vector (word 4) (word 2)))))] :when some]
                (let [known (of some) with (topology/with-rule known (apply rule more) plenty) less (topology/without with more plenty)] [more some [known less] [with (topology/with-rule less (apply rule more) plenty) (of (cons more some)) (of (reverse (cons more some)))]]))
        done (filter (fn [[_ _ & states]] (every? all-known? (apply concat states))) tries)]
    (is (< 120 (count done)))
    (doseq [[more some without with] done]
      (is (apply = (map says without)) [more some])
      (is (apply = (map says with)) [more some]))))

;; ------------------------------------------------------------------ who has a grid

(deftest only-the-topology-has-a-grid
  (testing "the rules know of none, whatever is done with them"
    (let [known (rules/ruleset :here (map (partial apply rule) (undo :a :b)) plenty)]
      (doseq [[what known] {"new" known "more" (rules/with-rule known (rule [:c :c] []) plenty) "less" (rules/without known [[:a :b] []] plenty) "another frame" (rules/for-frame known 8) "seen" (rules/seen-from known {[] #{1}}) "known by heart" (rules/remember known [[:a :b]] plenty)}]
        (is (= [] (filter #{:grid :modules :settled :names :undone :closed :shape} (keys known))) what))))
  (testing "and nobody else has one made"
    (let [text (fn [file] (slurp (str "src/holon/columns/" file ".clj"))) calls? (fn [file name] (str/includes? (text file) name))]
      (is (not (calls? "frame_rules" "grid-compiler :as")))
      (is (= ["frame_topology"] (filter #(calls? % "/compile-grid") ["frame_memory" "frame_inference" "frame_filing" "frame_generative" "frame_api" "frame_rules" "frame_topology" "grid_compiler" "looks" "readings" "relations" "rule_proposals"]))))))

(deftest words-that-no-rule-can-make-one-are-apart
  ;; in groups and among words, with what follows from the rules as the measure
  (doseq [[what pairs apart] [["orders of three" [[[:a :a] []] [[:b :b] []] [[:a :b :a] [:b :a :b]]] [[[:a] []] [[:a :b] [:a]]]] ["a turn by a quarter" [[[:on :back] []] [[:back :on] []] [[:turn :turn :turn :turn] []] [[:turn :turn :on] [:back :turn :turn]]] [[[:on] []] [[:turn :turn] []] [[:on :turn] []]]]
                              ["once is as good as twice" [[[:c :c] [:c]] [[:a :b] []]] [[[:a] []] [[:a :a :b] [:b]]]] ["no rules" [] [[[:a] [:b]] [[:a :a] [:a]]]]]
          :let [all (map (fn [[left right]] {:guard :all :left left :right right :provenance #{left}}) pairs) apart? (compiler/apart all) known (rules/ruleset nil all 2000) signals (distinct (mapcat (partial apply concat) (concat pairs apart)))
                some-words (mapcat identity (take 4 (iterate (fn [some] (for [w some s signals] (conj w s))) [[]])))]]
    (testing what
      (is (every? (partial apply apart?) apart))
      (is (= [] (for [u some-words v some-words :when (and (apart? u v) (true? (rules/equivalent? known u v 200)))] [u v])) "what is one is never apart"))))

(deftest what-is-said-on-a-grid-is-found-in-time
  ;; words that lead back may be long, and there are the more words the more signals. Then a row of the grid is said by two words that lead to one place
  (let [ring (fn [n] (vec (repeat n :a))) undone [[:b :c] [:d :e] [:f :g] [:h :i]] follows? (fn [{:keys [back same]} [u v]] (let [known (of (concat (map #(vector % []) back) same (for [a [:a :b :d :f :h] b [:a :b :d :f :h] :when (not= a b)] [[a b] [b a]])))] (true? (same? known u v))))
        said (fn [budget words] (let [signals (vec (sort (distinct (apply concat words)))) rows (map #(@#'compiler/counted signals [% []]) words)] (@#'compiler/shortest signals rows (compiler/grid-of words) budget)))]
    (is (= {:back (conj undone (ring 97)) :either 10} (compiler/said-of (conj undone (ring 97)))))
    (doseq [budget [0 5 50 500] words [[[:b :c] (ring 7)] [[:a :a :b :b] (vec (concat (ring 9) [:b :b :b]))] [[:b :c] [:a :b :b :b :b :b]]]
            :let [told (said budget words)]]
      (testing [budget words]
        (is (= told (said budget (reverse words)) (said budget (conj words (vec (apply concat words))))) "it does not go by the rules by which that is known")
        (is (every? (fn [word] (follows? told [word []])) words) "that is all")
        (is (every? (fn [pair] (follows? {:back words} pair)) (concat (map #(vector % []) (:back told)) (:same told))) "and no more")))))

(deftest how-far-a-signal-leads-by-a-look-is-found-in-time
  (let [far 40 pairs (concat (undo :a :b) (undo :c :d) (undo :e :f) (undo :g :h) (swap :a :c) (swap :a :e) (swap :a :g) (swap :c :e) (swap :c :g) (swap :e :g)) leads (into [] cat (repeat 10 [:a :c :e :g]))
        known (topology/by-rules :here (conj (mapv (partial apply rule) pairs) (rule [:x] leads #{1})) 20000)]
    (is (:grid known))
    (is (= far (count leads)))
    (is (= [[[:x] leads #{1}]] (map (fn [[u v some]] (if (= [:x] u) [u v some] [v u some])) (:guarded (topology/says known)))) "as the rule says it, if there are too many shorter words to try")))
