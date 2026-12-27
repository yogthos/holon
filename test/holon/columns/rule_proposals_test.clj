(ns holon.columns.rule-proposals-test
  "What a walk proposes as rules: those that hold where there are some, also if that
  is so in one of its frames only, and none where there are none. That they hold is
  not said by that."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.grid-compiler :as compiler]
            [holon.columns.frames :as frames]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

(defn- paid
  "A walk [[signal look] ..] with what each step costs if nothing is known but
  where a signal led from a look before, [[signal look nats] ..]."
  [walk]
  (let [looks (count (distinct (map second walk)))]
    (first (reduce (fn [[out came] [[_ was] [signal look]]]
                     (let [outs (get came [was signal] {}) n (reduce + 0 (vals outs)) usual (if (= look was) 0.5 (/ 0.5 looks))]
                       [(conj out [signal look (- (Math/log (/ (+ (get outs look 0) (* 0.1 usual)) (+ n 0.1))))]) (update-in came [[was signal] look] (fnil inc 0))]))
                   [[[nil (second (first walk)) 0.0]] {}] (partition 2 1 walk)))))

(defn- through
  "A walk by random signals through frames, [cells {signal step}] each, no two places
  alike. `9` leads from the middle of one to that of the next."
  [frames steps seed]
  (let [r (rng/make-rng seed) signals (vec (sort (cond-> (keys (second (first frames))) (next frames) (conj 9)))) middle (fn [id] (let [cells (vec (sort (first (nth frames id))))] (nth cells (quot (count cells) 2))))]
    (paid (loop [here [0 (middle 0)] walk [[nil [0 (middle 0)]]]]
            (if (< steps (count walk)) walk
                (let [[id at] here signal (nth signals (rng/next-int! r (count signals))) [cells moves] (nth frames id)
                      to (if (= signal 9) (if (= at (middle id)) (let [next (mod (inc id) (count frames))] [next (middle next)]) here) (let [to (mapv + at (moves signal))] (if (some #{to} cells) [id to] here)))]
                  (recur to (conj walk [signal to]))))))))

(defn- cells [w h] (set (for [x (range w) y (range h)] [x y])))
(def ^:private line [(for [x (range 6)] [x]) {1 [1] 2 [-1]}])
(def ^:private plane [(cells 4 4) {1 [1 0] 2 [0 1] 3 [-1 0] 4 [0 -1]}])
(def ^:private turned "The same places, and the signals lead other ways." [(first plane) {1 [1 0] 2 [-1 0] 3 [0 1] 4 [0 -1]}])
(def ^:private hexagons [(for [x (range 5) y (range 5) :when (<= 2 (+ x y) 6)] [x y]) {1 [1 0] 2 [0 1] 3 [-1 1] 4 [-1 0] 5 [0 -1] 6 [1 -1]}])
(defn- shape [[_ moves]] (:shape (ruled/by-moves moves)))
(defn- proposed "What a walk proposes: [[shape gain] ..]." [walk held] (mapv (juxt (comp :shape :rules) :gain) (proposals/proposed walk (count (distinct (keep first walk))) held)))

(deftest a-walk-proposes-the-rules-that-hold
  (doseq [[what frame] {"a line" line "a plane" plane "hexagons" hexagons} seed [1 2 3]]
    (testing [what seed]
      (let [walk (through [frame] 200 seed) truth (shape frame) [[best gain]] (proposed walk [])]
        (is (= truth best) "the true ones first")
        (is (pos? gain) "and they are worth more than it takes to say them")
        (is (not-any? #{truth} (map first (proposed walk [(ruled/by-moves (second frame))]))) "if they are held they are no news")))))

(deftest a-walk-proposes-what-holds-in-one-frame-only
  ;; the signals relate differently in the two, and one more leads from one to the other. No rules hold in both
  (doseq [seed [1 2 3]]
    (testing seed
      (let [walk (through [plane turned] 300 seed) truths (map shape [plane turned]) [[best gain]] (proposed walk [])]
        (is (some #{best} truths) "those of one of them come first")
        (is (pos? gain))))))

(deftest a-walk-proposes-what-holds-in-many-small-frames
  ;; three places in a row each, and one signal more that leads from one to the next. None of them pays for the rules, all together do. That a
  ;; frame begins is no news then: each place that is new was in one of its own as well
  (doseq [seed [1 2 3] :let [walk (through (repeat 8 [(for [x (range 3)] [x]) (second line)]) 120 seed) [[best gain]] (proposed walk [])]]
    (testing seed
      (is (= (shape line) best))
      (is (< 3.0 gain)))))

(deftest where-no-rule-holds-none-is-held
  ;; each signal leads to some place or other from each, always the same. A word may lead back from two or three of them by chance, so little is
  ;; proposed. That is no rule, by what all costs with it
  (doseq [seed [1 2 3] :let [r (rng/make-rng seed) leads (into {} (for [at (range 12) signal [1 2 3 4]] [[at signal] (rng/next-int! r 12)]))
                             walk (loop [at 0 walk [[nil 0]]] (if (< 200 (count walk)) walk (let [signal (inc (rng/next-int! r 4)) to (leads [at signal])] (recur to (conj walk [signal to])))))]]
    (is (every? (comp #(< % 5.0) second) (proposed (paid walk) [])) seed)
    (is (= [] (:held (walks/lived frames/nothing (take 140 walk)))) seed)))

(deftest to-and-fro-at-one-place-proves-nothing
  ;; what leads back there says nothing of other places, however often it did
  (let [[few many] (map (fn [times] (second (first (proposed (paid (cons [nil :a] (take (* 2 times) (cycle [[1 :b] [2 :a]])))) [])))) [10 100])]
    (is (neg? few))
    (is (< (abs (- many few)) 0.5) [few many])))

(deftest what-leads-back-is-told-by-its-shortest-word
  ;; once and once back is the rule, and twice and twice back follows. That it does not hold at once has to be seen
  (let [walk [[nil 1] [:on 2] [:on 3] [:back 2] [:back 1] [:on 2] [:back 1]]]
    (is (= [[:back :on]] (@#'proposals/led-back walk)))
    (is (= [[:on :on :over :over]] (@#'proposals/led-back [[nil 1] [:on 2] [:on 3] [:over 4] [:over 1] [:on 2] [:over 9]])) "here it leads elsewhere if gone once")))

;; ---------------------------------------------------- what it takes to say them

(def ^:private plenty 3000)
(defn- words "All words of these signals up to a length, the simplest ones first." [signals most] (vec (mapcat identity (take (inc most) (iterate (fn [some] (for [w some s signals] (conj w s))) [[]])))))
(defn- leading-back "What is said of a frame if these words lead back and no order matters." [& words] (compiler/said-of words))
(defn- all-sets
  "What may be said of so many signals with some words that are no longer than that."
  [n longest some]
  (let [signals (range n) sorted (filter (partial apply <=) (filter seq (words signals longest))) more (fn [sets] (distinct (for [set sets word sorted :when (neg? (compare [(count (peek set)) (peek set)] [(count word) word]))] (conj set word))))]
    (vals (into {} (map (juxt compiler/grid-of compiler/said-of)) (mapcat identity (take some (iterate more (map vector sorted))))))))

(deftest it-takes-as-much-to-say-whichever-rules-led-there
  (let [short [[1 4] [2 5] [3 6] [1 3 5]] says (fn [& words] (:back (compiler/said-of words)))]
    (is (= short (says [1 4] [2 5] [3 6] [1 3 5] [2 4 6]) (says [2 4 6] [3 6] [1 3 5] [2 5] [1 4])))
    (is (= short (:back (topology/says (topology/by-rules 7 (compiler/in-any-order [[1 4] [2 5] [3 6] [2 4 6]]) plenty)))) "as the frame itself tells it")
    (is (= {:back [] :either [0 0]} (compiler/said-of []) (topology/says (topology/by-rules 7)))) "nothing is said where there are none")
  (is (= {:back [] :either [3 3]} (topology/says (topology/by-rules 7 (map (partial apply rules/either) [[:a :b] [:a :c] [:b :c]]) plenty))) "that no order matters is said for each two axes"))

(defn- in-full
  "What it takes to say rules if nothing is known of how often such rules hold: each
  time that there is one more, how long both sides are and which signals are in them.
  A word leads back, and for each two axes the order does not matter, [a b] = [b a]."
  [{:keys [back either]} signals]
  (let [rule (fn [left right] (+ (* (+ 3 left right) (Math/log 2.0)) (* (+ left right) (Math/log signals))))] (+ (reduce + 0.0 (map #(rule (count %) 0) back)) (* (first either) (rule 2 2)))))

(deftest the-first-rules-cost-about-what-it-takes-to-say-them
  (is (= 0.0 (proposals/price [] 4)) "nothing is said")
  (doseq [[signals words] [[4 [[1 2]]] [4 [[1 2] [3 4]]] [6 [[1 4] [2 5] [3 6] [1 3 5]]]] :let [says (apply leading-back words)]]
    (is (< 0.6 (/ (proposals/price [says] signals) (in-full says signals)) 1.2) words)))

(deftest what-held-before-makes-the-next-ones-cheaper
  ;; how likely a rule is has been learned from those that held and those that did not, whichever signals they name
  (let [price (fn [& sets] (proposals/price (map (partial apply leading-back) sets) 9)) first-ones (price [[1 2] [3 4]]) others [[1 3] [2 4]] of-algebra [[5 6] [7 8]]]
    (doseq [[what more] {"the same signals, related differently" others "other signals" of-algebra}]
      (is (< (- (price [[1 2] [3 4]] more) first-ones) (* 0.6 first-ones)) what))
    (let [each (map (fn [n] (/ (apply price (take n (for [a (range 1 9) b (range (inc a) 10)] [[a b]]))) n)) [1 2 4 8 16])]
      (is (apply > each) "each one more costs less"))
    (is (< (- (price [[1 2] [3 4]] others) first-ones) (- (price [[1 2 3]] others) (price [[1 2 3]]))) "of the kind that held before, not of any other")))

(deftest that-there-are-no-rules-stays-the-likeliest-before-anything-was-sensed
  ;; whatever may be said has its share of what is likely, and to say nothing costs nothing. So all of it together may
  ;; not have much, else to have so many to choose from would be a proof of its own
  (doseq [[n longest some] [[1 6 1] [2 6 2] [3 4 3]] :let [sets (remove (comp empty? :back) (all-sets n longest some)) shares (map #(Math/exp (- (proposals/price [%] n))) sets)]]
    (println "  sets of" n "signals:" (count sets) "together" (reduce + shares) "the likeliest" (reduce max shares))
    (is (< (reduce + shares) 0.25) [n longest])))

;; ------------------------------------------------ which places have to do with each other

(defn- as-read
  "What `tied` is told of a walk, from [at signal at shows ..]: the first place and what it shows, and for each signal
  where it led and what that shows. `:c` leads from `:p` to a place where something is `:q` or not."
  [at shows & more]
  (into [{:signal nil :at at :shows shows :had nil}] (map (fn [[signal at shows]] {:signal signal :at at :shows shows :had nil})) (partition 3 more)))

(deftest what-changed-while-the-agent-was-gone-may-be-the-work-of-a-signal
  ;; `:e` at `:a` changes `:b` each time. `:c` leads there from `:a`, and `:d` back
  (let [reading (as-read :a 1, :c :b 5, :d :a 1, :e :a 1, :c :b 6, :d :a 1, :c :b 6, :d :a 1, :e :a 1, :c :b 5, :d :a 1, :c :b 5) tied (proposals/tied reading [])]
    (is (= [:does 2 1] (first tied)) "it was given for the first time after the third moment, and the second was the first one there")
    (is (= [] (filter #(= [:does 2 1] %) (proposals/tied reading [[:does 2 1]]))) "what is held is no news")
    (is (= [] (filter #(= [:does 2 1] %) (proposals/tied reading [[:does 7 4]]))) "by whichever moments it is told")
    (is (= [] (proposals/tied (as-read :a 1, :c :b 5, :d :a 1, :e :a 1, :c :b 5, :d :a 1, :c :b 5) [])) "where nothing changes nothing is asked")
    (is (= [] (filter #(= :does (first %)) (proposals/tied (as-read :a 1, :c :b 5, :c :b 6, :c :b 5, :c :b 6) []))) "nor where the agent was there when it did")))

(deftest a-place-that-changed-may-be-taken-for-another-one
  ;; the same, but what shows something new is taken for a place that is new. A step should have led to the one before
  (let [reading (as-read :a 1, :c :b 5, :d :a 1, :e :a 1, :c :z 6, :d :a 1, :c :b 5, :d :a 1, :e :a 1, :c :z 6)]
    (is (not-any? #(= [:does 2 1] %) (proposals/tied reading [])))
    (is (= [:does 2 1] (first (proposals/tied (mapv #(cond-> % (= :z (:at %)) (assoc :due :b)) reading) []))) "by that it is seen what has to do with it")))

(deftest what-comes-of-a-signal-may-depend-on-what-another-place-showed
  ;; `:c` leads on from `:a` if `:b` shows 6. `:d` leads there and `:e` back
  (let [reading (as-read :b 5, :e :a 1, :c :a 1, :d :b 6, :e :a 1, :c :g 9, :f :a 1, :d :b 5, :e :a 1, :c :a 1, :d :b 6, :e :a 1, :c :g 9) tied (proposals/tied reading [])]
    (is (= [:asks 1 0] (first tied)) "given for the first time after the second moment, and the first was there")
    (is (= [] (filter #(= [:asks 1 0] %) (proposals/tied reading [[:asks 8 3]]))))
    (is (= [] (proposals/tied (as-read :b 5, :e :a 1, :c :a 1, :d :b 6, :e :a 1, :c :a 1, :d :b 5, :e :a 1, :c :a 1) [])) "where the same comes of it each time nothing is asked")))

(deftest that-places-have-nothing-to-do-with-each-other-stays-the-likeliest
  (let [choose (fn [n k] (reduce (fn [sum i] (+ sum (Math/log (/ (- n i) (inc i))))) 0.0 (range k)))]
    (is (= 0.0 (proposals/price-of-ties 0 5 7)) "nothing is said")
    (doseq [[signals places] [[1 2] [2 3] [5 7] [9 40]] :let [all (* 2 signals places (dec places)) shares (for [k (range 1 (inc all))] (Math/exp (- (choose all k) (proposals/price-of-ties k signals places))))]]
      (is (< (reduce + shares) 0.25) "all that may be said is together less likely than that there is nothing")
      (is (< 0.0 (- (proposals/price-of-ties 1 signals places) (Math/log all)) 4.0) "it takes to say which one, and that there is one")
      (is (< (- (proposals/price-of-ties 2 signals places) (proposals/price-of-ties 1 signals places)) (proposals/price-of-ties 1 signals places)) "where there is one, one more is less rare"))))
