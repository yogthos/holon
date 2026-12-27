(ns holon.columns.rule-proposals-test
  "What a walk proposes as rules: those that hold where there are some, also if that
  is so in one of its frames only, and none where there are none. That they hold is
  not said by that."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-topology-test :as topology-test]
            [holon.columns.grid-compiler :as compiler]
            [holon.columns.frames :as frames]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.free-energy :as fe]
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
(defn- frame "A frame with such rules, [[left right looks] ..], that hold everywhere if no looks are given." [rules] (topology/by-rules nil (map (fn [[left right looks :as rule]] {:left left :right right :guard (or looks :all) :provenance #{rule}}) rules) plenty))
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

(def ^:private where-order-matters
  "What is said of frames where the order matters, or of which some signals can not be undone, {what [says so-many-signals]}."
  (update-vals @#'topology-test/in-other-words (fn [[[pairs]]] [(topology/says (@#'topology-test/of pairs)) (count (distinct (flatten pairs)))])))

(defn- choose ^double [n k] (reduce * 1.0 (map (fn [i] (/ (- n i) (inc i))) (range k))))
(defn- in-full
  "What it takes to say rules if nothing is known of how often such rules hold: each
  time that there is one more, how long both sides are and which signals are in them.
  A word leads back, and for each two axes the order does not matter, [a b] = [b a]. Where it
  does two words lead to the same place. If that is so where some looks are shown it takes
  to say how many of all `looks` these are, and which."
  [{:keys [back round either same guarded]} signals & [looks]]
  (let [rule (fn [left right] (+ (* (+ 3 left right) (Math/log 2.0)) (* (+ left right) (Math/log signals))))]
    (+ (reduce + 0.0 (map #(rule (count %) 0) (concat back round))) (* (first either) (rule 2 2)) (reduce + 0.0 (map (fn [[u v]] (rule (count u) (count v))) (concat same guarded)))
       (reduce + 0.0 (map (fn [[_ _ some]] (Math/log (* (inc looks) (choose looks (count some))))) guarded)))))

(deftest the-first-rules-cost-about-what-it-takes-to-say-them
  (is (= 0.0 (proposals/price [] 4)) "nothing is said")
  (doseq [[signals words] [[4 [[1 2]]] [4 [[1 2] [3 4]]] [6 [[1 4] [2 5] [3 6] [1 3 5]]]] :let [says (apply leading-back words)]]
    (is (< 0.6 (/ (proposals/price [says] signals) (in-full says signals)) 1.2) words))
  (doseq [[what [says signals]] where-order-matters]
    (is (< 0.6 (/ (proposals/price [says] signals) (in-full says signals)) 1.2) what))
  (doseq [looks [2 5] some [#{1} #{1 2}] :let [says {:back [] :guarded [[[:e :e] [:e] some]] :either [0 0]}]]
    (is (< 0.6 (/ (proposals/price [says] 3 looks) (in-full says 3 looks)) 1.2) [looks some])))

(deftest what-is-said-on-a-grid-costs-what-it-did
  ;; these are the prices from before there was one for frames where the order matters
  (doseq [[n sets nats] [[4 [[[1 2] [3 4]]] 20.35572067152704] [6 [[[1 4] [2 5] [3 6] [1 3 5]]] 37.200684513051755] [2 [[[1 2] [1 1 1 1 1]]] 14.344941765787372] [4 [[[1 2] [3 4] [1 1 1 1] [3 3 3]]] 39.937676206253585]
                         [8 [[[1 2] [3 4] [5 6] [7 8]]] 34.843320268133745] [4 [[[1 3] [2 4]] [[1 2] [3 4]]] 25.961821117895656] [9 [[[1 2] [3 4]] [[5 6]] [[7 7 7]]] 44.34966663276756]]]
    (is (= nats (proposals/price (map (partial apply leading-back) sets) n) (proposals/price (map #(topology/says (topology/by-rules 7 (compiler/in-any-order %) plenty)) sets) n)) sets)))

(deftest rules-cost-the-same-whatever-the-signals-are-called
  (doseq [[what [all]] @#'topology-test/in-other-words pairs all
          :let [signals (distinct (flatten pairs)) n (count signals) cost (fn [names n] (proposals/price [(topology/says (@#'topology-test/of (walk/postwalk-replace names pairs)))] n)) nats (cost {} n)]]
    (testing [what pairs]
      (doseq [names [["up" 7 'x [1 2]] [:z :y :x :w]]] (is (< (abs (- nats (cost (zipmap signals names) n))) 1.0e-9) names))
      (is (< nats (cost {} (inc n))) "the more signals there are, the more it takes to say which ones")))
  (testing "nor does it matter which of two words is called first"
    (let [cost (fn [& rules] (proposals/price [{:back [] :same rules :either [0 0]}] 6)) [u v :as rule] [[:e :d] [:d :f]] other [[:b :a] [:a :c]]]
      (is (= (cost other rule) (cost other [v u])))
      (is (< (cost other rule) (* 1.8 (cost rule))) "they are of one kind, so the second one is no news as the first one was"))))

(deftest what-held-before-makes-the-next-ones-cheaper
  ;; how likely a rule is has been learned from those that held and those that did not, whichever signals they name
  (let [price (fn [& sets] (proposals/price (map (partial apply leading-back) sets) 9)) first-ones (price [[1 2] [3 4]]) others [[1 3] [2 4]] of-algebra [[5 6] [7 8]]]
    (doseq [[what more] {"the same signals, related differently" others "other signals" of-algebra}]
      (is (< (- (price [[1 2] [3 4]] more) first-ones) (* 0.6 first-ones)) what))
    (let [each (map (fn [n] (/ (apply price (take n (for [a (range 1 9) b (range (inc a) 10)] [[a b]]))) n)) [1 2 4 8 16])]
      (is (apply > each) "each one more costs less"))
    (is (< (- (price [[1 2] [3 4]] others) first-ones) (- (price [[1 2 3]] others) (price [[1 2 3]]))) "of the kind that held before, not of any other")))

(defn- each-once "What is said of each of some frames, those that say the same but once." [frames] (vals (into {} (map (juxt :shape topology/says)) (filter (comp seq topology/rules-of) frames))))
(defn- as-likely "How likely all of that is together, by what it takes to say it." [says n & [looks]] (map #(Math/exp (- (proposals/price [%] n looks))) says))
(defn- two-words "All that two words may have in common that are together no longer than that: [[u v] ..], the simpler one last." [n longest]
  (let [all (words (range n) longest)] (for [u all v all :when (and (neg? (rules/simpler v u)) (<= (+ (count u) (count v)) longest))] [u v])))
(defn- some-of "All of some looks that a rule may hold with." [looks] (rest (reduce (fn [all look] (into all (map #(conj % look)) all)) [#{}] (range looks))))

(deftest that-there-are-no-rules-stays-the-likeliest-before-anything-was-sensed
  ;; whatever may be said has its share of what is likely, and to say nothing costs nothing. So all of it together may
  ;; not have much, else to have so many to choose from would be a proof of its own
  (doseq [[n longest some] [[1 6 1] [2 6 2] [3 4 3]] :let [shares (as-likely (remove (comp empty? :back) (all-sets n longest some)) n)]]
    (println "  sets of" n "signals:" (count shares) "together" (reduce + shares) "the likeliest" (reduce max shares))
    (is (< (reduce + shares) 0.25) [n longest]))
  ;; and so with all that may be said if the order matters, one thing of it or two
  (doseq [[n longest] [[1 6] [2 5] [3 4]] :let [said (two-words n longest) shares (as-likely (each-once (map frame (concat (map vector said) (for [[a & more] (take-while seq (iterate rest (take 25 said))) b more] [a b])))) n)]]
    (println "  sets of" n "signals in an order:" (count shares) "together" (reduce + shares) "the likeliest" (reduce max shares))
    (is (< (reduce + shares) 0.25) [n longest])))

(deftest where-a-rule-holds-is-not-said-for-nothing
  ;; which looks it takes is chosen from all there are, so all these choices together are no likelier than one that costs nothing
  (doseq [looks (range 1 7) [u v] [[[:e :e] []] [[:a :b] [:c :a]]] :let [says {:back [] :same [[u v]] :either [0 0]} price (fn [says] (proposals/price [says] 3 looks)) more (map (fn [some] (- (price {:back [] :guarded [[u v some]] :either [0 0]}) (price says))) (some-of looks))]]
    (is (every? pos? more) [looks u v])
    (is (<= (reduce + (map #(Math/exp (- %)) more)) 1.0) [looks u v]))
  ;; all rules of so many signals that are no longer than that, each everywhere and with all of the looks that it may take
  (doseq [[n longest looks] [[1 6 1] [1 6 4] [2 4 2] [2 3 3]] :let [rules (two-words n longest) shares (as-likely (each-once (map (comp frame vector) (concat rules (for [[u v] rules some (some-of looks)] [u v some])))) n looks)]]
    (println "  rules of" n "signals and" looks "looks:" (count shares) "together" (reduce + shares))
    (is (< (reduce + shares) 0.5) [n longest looks])))

(defn- of-each-form
  "Of all rules of `n` signals up to a length, counted one by one, [so-many rare] for each form that they have: how many there are,
  and how rare it is to begin with that one holds. A word leads back in any order, or in one order, or two words lead to the same
  place, everywhere or where some of the `looks` are shown."
  [n longest looks]
  (let [same (two-words n longest) words (keep (fn [[u v]] (when (empty? v) u)) same) kind (fn [ways] (first (@#'proposals/so-many-alike ways n))) sorted-by (fn [kind all] (map (fn [alike] [(count alike) (first alike)]) (vals (group-by kind all))))
        rare (fn [size times] (/ 1.0 (inc (* times (Math/pow 2 (+ 3 size)) (Math/pow n size))))) two (sorted-by (fn [[u v]] (kind [[u v] [v u]])) same)]
    (concat (for [[many word] (concat (sorted-by (comp sort vals frequencies) (distinct (map sort words))) (sorted-by #(kind (map vector (rules/ways-round %))) (map first (vals (group-by (comp set rules/ways-round) words)))))] [many (rare (count word) 1)])
            (for [[many [u v]] two] [many (rare (+ (count u) (count v)) 1)])
            (for [[many [u v]] two some (range 1 (inc looks)) :let [ways (choose looks some)]] [(* many ways) (rare (+ (count u) (count v)) (* (inc looks) ways))]))))

(defn- all-together
  "What all sets of such rules have together, each for so many frames, if to have none has 1. That is told by the forms alone: with
  each number of tries none of a form holds, or some of all that there are, and so for the pairs of signals whose order does not matter."
  [n longest looks frames]
  (let [forms (of-each-form n longest looks) none (fn [tries [many rare]] (Math/exp (fe/log-evidence-of 0 (* frames many) (* tries rare) (* tries (- 1.0 rare))))) tries @#'proposals/tries]
    (/ (reduce + (for [tries tries] (+ (reduce * (map #(- 2.0 (none tries %)) forms)) (- 1.0 (none tries [(choose n 2) (/ 1.0 (inc (* (Math/pow 2 7) (Math/pow n 4))))]))))) (count tries))))

(deftest what-rules-cost-is-how-much-less-likely-they-are-than-none
  ;; all that may be said has a share of 1 together, and that there is nothing to say has one of it. So to say some rules in full takes what they cost
  ;; and what it takes to say that there are none. That is the same for all of them, and wherever two are compared it drops out
  (doseq [[n longest looks frames] [[1 6 0 1] [2 5 0 1] [3 4 0 1] [1 4 3 1] [2 3 2 1] [1 4 0 2] [2 3 0 2]]
          :let [rules (two-words n longest) said (each-once (map (comp frame vector) (concat rules (for [[u v] rules some (some-of looks)] [u v some])))) more (when (= 2 frames) (for [[a & more] (take-while seq (iterate rest said)) b more] [a b]))
                none (Math/log (+ (all-together n longest looks 1) (if more (/ (all-together n longest looks 2) 2) 0.0))) in-full (map #(+ none (proposals/price % n looks)) (concat [[]] (map vector said) more))]]
    (testing [n longest looks frames]
      (is (every? pos? in-full))
      (is (<= (reduce + (map #(Math/exp (- %)) in-full)) 1.0))
      (is (< none (/ frames 2.0)) "and that is not much"))))

(deftest how-many-rules-there-are-of-a-kind-is-counted-right
  ;; that is what those are held against that do hold: all others of the kind do not
  (doseq [[n longest] [[1 6] [2 5] [3 4]] :let [alike @#'proposals/so-many-alike kinds (group-by first (map (fn [[u v]] (alike [[u v] [v u]] n)) (two-words n longest)))]]
    (is (every? (fn [[kind all]] (= (double (count all)) (double (second (first all))))) kinds) n))
  (let [alike @#'proposals/so-many-alike rounds (group-by first (map (fn [ways] (alike (map vector ways) 3)) (distinct (map (comp set rules/ways-round) (filter #(<= 3 (count %) 5) (words (range 3) 5))))))]
    (is (every? (fn [[kind all]] (= (double (count all)) (double (second (first all))))) rounds)))
  (doseq [looks (range 1 6)] (is (= (update-vals (group-by count (some-of looks)) (comp double count)) (into {} (map (fn [some] [some (@#'proposals/so-many-looks looks some)])) (range 1 (inc looks)))))))

;; ------------------------------------------------ all that may be sensed

(defn- all-walks
  "All that comes of some signals if each of two leads from any of `n` places to any of them, the places called by when the agent was there
  first, with how many there are that differ only in what the places show, if there are `n` looks, {[[signal place] ..] so-many}."
  [n steps seed]
  (let [r (rng/make-rng seed) signals (vec (repeatedly steps #(nth [:a :b] (rng/next-int! r 2)))) looks (reductions * (range n 0 -1))
        leads (map (partial zipmap (for [at (range n) signal [:a :b]] [at signal])) (reduce (fn [all _] (for [some all to (range n)] (conj some to))) [[]] (range (* 2 n))))]
    (into {} (for [leads leads :let [ats (reductions (fn [at signal] (leads [at signal])) 0 signals) names (zipmap (distinct ats) (range))]] [(mapv vector (cons nil signals) (map names ats)) (nth looks (dec (count names)))]))))

(defn- holding
  "All pairs of words that lead to the same place wherever a walk tells where both do, if it does somewhere. A signal that changed nothing was no step."
  [walk longest]
  (let [places (distinct (map second walk)) leads (into {} (map (fn [[[_ at] [signal to]]] [[at signal] to])) (partition 2 1 walk)) ends (memoize (fn [word] (mapv (fn [at] (reduce (fn [at signal] (let [to (leads [at signal])] (if (or (nil? to) (= to at)) (reduced nil) to))) at word)) places)))]
    (for [[u v] (two-words 2 longest) :let [[u v] (walk/postwalk-replace {0 :a 1 :b} [u v]) both (filter (partial every? some?) (map vector (ends u) (ends v)))] :when (and (seq both) (every? (partial apply =) both))] [u v])))

(defn- lived "A walk gone through once more if a frame may have these rules, by a few guesses." [state rulesets] (@#'frames/lived state (into [ruled/links-only] rulesets) true))
(defn- once "A walk gone through once by links alone: by then it is known how much is in doubt." [walk]
  (let [looks (distinct (map second walk))] (lived (assoc frames/nothing :most 16 :senses {:look {:looks (zipmap looks (map vector looks))}} :log (mapv (fn [[signal look]] [signal {:look look} {:look look} nil 0.0]) walk)) [])))

(defn- explained
  "How surprising a walk is by links alone, `:links`, and by rules that hold there, `:rules` [[nats what-it-takes-to-say-them] ..]: by all of them, and by each thing that they say."
  [walk]
  (let [state (once walk) surprise (comp @#'frames/in-hindsight (partial lived state)) {:keys [back round same either]} (topology/says (frame (holding walk 6)))
        said (concat (map (fn [word] (map (juxt :left :right) (rules/back word))) (concat back round)) (map vector same) (when (pos? (first either)) [[[[:a :b] [:b :a]]]]))]
    {:links (surprise []) :rules (mapv (fn [known] [(surprise [known]) (proposals/price [(topology/says known)] 2)]) (map frame (distinct (filter seq (cons (apply concat said) said)))))}))

(defn- sensed-among
  "How likely all is together that may be sensed among so many places after some signals, by `:links` alone, or for each walk by rules that
  hold there if that takes less, with what it takes to say them, `:paid`, or without, `:free`. `dev/measure/all_walks.clj` asks for longer walks."
  [places steps seed]
  (let [each (doall (for [[walk times] (all-walks places steps seed)] (assoc (explained walk) :times times))) all (fn [nats] (reduce + (map (fn [{:keys [times links rules]}] (* times (Math/exp (- (reduce min links (map nats rules)))))) each)))]
    {:walks (count each) :links (all (constantly ##Inf)) :paid (all (partial apply +)) :free (all first)}))

(deftest all-that-may-be-sensed-among-three-places-is-together-no-more-than-certain
  ;; among so few places no rule ever saves as much as it takes to say it. If one did for nothing, it would be made up for what little was sensed
  (let [{:keys [links paid free] :as all} (sensed-among 3 8 1)]
    (println " " all)
    (is (<= paid 1.0))
    (is (= links paid))
    (is (< links free) "it is the price that keeps them out")))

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
  (is (= 0.0 (proposals/price-of-ties 0 5 7)) "nothing is said")
  (doseq [[signals places] [[1 2] [2 3] [5 7] [9 40]]
          :let [all (* 2 signals places (dec places)) choose (rest (reductions (fn [sum i] (+ sum (Math/log (/ (- all i) (inc i))))) 0.0 (range all))) shares (map (fn [k choose] (Math/exp (- choose (proposals/price-of-ties k signals places)))) (range 1 (inc all)) choose)]]
    (is (< (reduce + shares) 0.25) "all that may be said is together less likely than that there is nothing")
    (is (< 0.0 (- (proposals/price-of-ties 1 signals places) (Math/log all)) 4.0) "it takes to say which one, and that there is one")
    (is (< (- (proposals/price-of-ties 2 signals places) (proposals/price-of-ties 1 signals places)) (proposals/price-of-ties 1 signals places)) "where there is one, one more is less rare")))
