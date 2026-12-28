(ns holon.columns.rule-proposals-test
  "What a walk proposes as rules: those that hold where there are some, also if that
  is so in one of its frames only, and none where there are none. That they hold is
  not said by that."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [holon.columns.any-topology-test :as any-topology-test]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-topology-test :as topology-test]
            [holon.columns.grid-compiler :as compiler]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing]
            [holon.columns.ordered :as ordered]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.free-energy :as fe]
            [holon.rng :as rng]))

(def ^:private plenty 3000)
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
  ;; the signals relate differently in the two, and one more leads from one to the other. No rules hold in both. Where the
  ;; one more led twice the agent was where it had been, so that this leads back may be said as well
  (doseq [seed [1 2 3]]
    (testing seed
      (let [walk (through [plane turned] 300 seed) truths (mapcat (fn [frame] [(shape frame) (:shape (topology/by-rules nil (concat (topology/rules-of (ruled/by-moves (second frame))) [(rules/same [9 9] [] :all)]) plenty))]) [plane turned]) [[best gain]] (proposed walk [])]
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
  (let [[few many] (map (fn [times] (mapv second (proposed (paid (cons [nil :a] (take (* 2 times) (cycle [[1 :b] [2 :a]])))) []))) [10 100])]
    (is (every? neg? few) "it is dearer than what it saves, if it is told at all")
    (is (= (count few) (count many)))
    (is (every? #(< (abs %) 0.5) (map - many few)) [few many])))

(deftest what-leads-back-is-told-by-its-shortest-word
  ;; once and once back is the rule, and twice and twice back follows. That it does not hold at once has to be seen
  (let [led-back (fn [walk] (@#'proposals/led-back (mapv (fn [[signal look] nats] [signal look nats]) walk (range))))]
    (is (= {[:back :on] {3 3.0 5 5.0 6 6.0}} (led-back [[nil 1] [:on 2] [:on 3] [:back 2] [:back 1] [:on 2] [:back 1]])) "each time that it did so tells as much as it was surprising")
    (is (= [[:on :on :over :over]] (keys (led-back [[nil 1] [:on 2] [:on 3] [:over 4] [:over 1] [:on 2] [:over 9]]))) "here it leads elsewhere if gone once")
    (is (= {[:back :on] {2 1.0}} (led-back [[nil 1] [:on 2] [:back 1] [nil 3] [:on 4] [:back 5]])) "half as much if that was from one place of two where it was gone")))

;; ------------------------------------------------- which ways led to one place

(defn- table "Where signals led by one guess, that is told by where the agent was at each moment." [signals places] (@#'proposals/led-from signals places))
(defn- all-steps "All steps of a world by one guess that is sure, each known since a moment of its own." [{:keys [signals leads] :as world}]
  [[1.0 (reduce (fn [table [moment [at signal]]] (assoc-in table [at signal] [(leads at signal) moment])) {} (map vector (rest (range)) (for [at (ordered/places world) signal signals] [at signal])))]])
(defn- twice-as-once "From how many places a signal leads to one where it changes nothing, and from how many to one where it leads on." [{:keys [leads] :as world} signal]
  (let [ends (remove (fn [[at to]] (= at to)) (map (juxt identity #(leads % signal)) (ordered/places world))) stays (count (filter (fn [[_ to]] (= to (leads to signal))) ends))] [stays (- (count ends) stays)]))

(deftest where-signals-led-is-told-by-where-the-agent-was
  (is (= {1 {:on [2 1]} 2 {:on [2 2] :back [1 3]}} (table [nil :on :on :back :on] [1 2 2 1 2])) "since the first time, and where it never led on it leads to the place itself")
  (is (= {1 {:on [2 1]} 2 {:on [3 5] :back [1 3]}} (table [nil :on :on :back :on :on] [1 2 2 1 2 3])) "one that led on once was blocked before")
  (is (= {1 {} 2 {:back [1 2]} 3 {:back [1 4]}} (table [nil :on :back :on :back] [1 2 1 3 1])) "not if it led to one as often as to another")
  (is (= {2 {:back [1 3]}} (table [nil :on nil :back] [1 nil 2 1])) "nor where nobody knows where that was")
  (let [table (table [nil :on :on :back :on] [1 2 2 1 2])]
    (is (= [[1 3] [1 0] nil nil] (map (partial @#'proposals/gone table 1) [[:on :back] [] [:on :on] [:back]])) "what may have been blocked tells nothing of where it leads")))

(deftest two-ways-are-compared-by-all-guesses
  (let [signals [nil :a :b :c :a :b :c :d] by (fn [& guesses] (mapv (fn [[share places]] [share (table signals places)]) guesses)) compared @#'proposals/compared once [1 2 1 3 4 3 1 3]]
    (is (= {:same 2.0 :other 0.0 :tells {2 1.0 5 1.0}} (compared (by [1.0 once]) [:a :b] [])) "from two places, and each time as the last step was new")
    (is (= {:same 1.0 :other 0.0 :tells {7 1.0}} (compared (by [1.0 once]) [:d] [:c]) (compared (by [1.0 once]) [:c] [:d])) "whichever of the two that is")
    (is (= {:same 1.5 :other 0.5 :tells {2 0.75 5 0.75}} (compared (by [0.75 once] [0.25 [1 2 5 3 4 6 1 3]]) [:a :b] [])) "as far as each guess is likely")
    (is (= {:same 2.0 :other 0.0 :tells {2 1.0 5 1.0}} (compared (by [0.75 once] [0.25 once]) [:a :b] [])) "two that say the same say it together")
    (is (= {:same 0.0 :other 0.0 :tells {}} (compared (by [1.0 once]) [:a :a] [])) "what nobody saw says nothing")))

(deftest ways-that-lead-to-one-place-tell-all-that-holds
  ;; whatever the world is like. What never led elsewhere holds in all of it, and what holds from enough places follows from that
  (doseq [[what {:keys [signals] :as world}] (concat ordered/each (sort-by key @#'any-topology-test/worlds))]
    (testing what
      (let [tables (all-steps world) [found left] (@#'proposals/ways-alike tables signals (count signals) (count (second (first tables)))) known (reduce (fn [known {:keys [rules]}] (@#'proposals/with-all known rules signals)) (rules/ruleset nil) (filter (comp zero? :other) found))]
        (is (= 0 left) "nothing is left out")
        (is (= [] (for [{:keys [u v same other]} found :let [counted (if (= u (conj v (peek v))) (twice-as-once world (peek v)) (ordered/alike world u v))] :when (not= counted [(long same) (long other)])] [u v same other counted])))
        (is (= [] (for [{:keys [other rules]} found {:keys [left right]} rules :when (and (zero? other) (pos? (second (ordered/alike world left right))))] [left right])) "nor does it if one begins elsewhere in it")
        (is (= [] (remove (fn [[u v]] (true? (rules/equivalent? known u v plenty))) (ordered/holding world 6))))))))

(deftest what-two-words-begin-or-end-with-alike-tells-nothing
  (let [table {0 {:a [1 1] :b [1 2]} 1 {:c [0 3]}} more? (fn [table [u v]] (@#'proposals/says-more? [[1.0 table]] u v)) alike [[[:a :c] [:b :c]] [[:c :a] [:c :b]] [[:c :a :c] [:c :b :c]]]]
    (is (= [false false false] (map (partial more? table) alike)) "a and b always led to the same place, so there is no more to it")
    (is (= [true true false] (map (partial more? (assoc table 2 {:a [3 4] :b [4 5]})) alike)) "here they did not. Where c leads from there nobody saw")
    (is (= [true true true] (map (partial more? (merge table {2 {:a [3 4] :b [4 5]} 3 {:c [5 6]} 4 {:c [6 7]} 7 {:c [2 8]}})) alike)))
    (is (= [true true true] (map (partial more? table) [[[:a] [:b]] [[:a :c] []] [[:a :c] [:c :b]]])) "they have nothing in common there")
    (is (= [true false] (map (partial more? {0 {:a [1 1]} 1 {:c [0 2]} 2 {:c [0 3]}}) [[[:c :a] [:c]] [[:c :a :c] [:c]]])) "what is left at either side counts: c leads from two places to 0, and a and c lead back from there")))

(deftest what-was-seen-at-one-place-only-is-no-rule
  ;; a and b lead to the same place from 0, and nobody saw where they lead from others. That c leads to 0 from many says no more of them. If there are nine signals it takes more to say it than that
  (let [table (assoc (into {} (for [at (range 1 7)] [at {:c [0 at]}])) 0 {:a [1 7] :b [1 8]})]
    (is (= [[] 0] (@#'proposals/ways-alike [[1.0 table]] [:a :b :c] 9 7)))
    (is (= [[[:b] [:a]]] (map (juxt :u :v) (first (@#'proposals/ways-alike [[1.0 (reduce (fn [table at] (update table at assoc :a [(+ at 10) at] :b [(+ at 10) at])) table (range 1 4))]] [:a :b :c] 9 7)))) "from four places it may be one")))

(deftest a-signal-that-leads-to-one-place-from-everywhere-is-found
  (let [found (fn [what kind] (let [{:keys [signals] :as world} (get-in ordered/worlds [what kind])] (into {} (map (juxt (juxt :u :v) (juxt :same :other))) (first (@#'proposals/ways-alike (all-steps world) signals (count signals) 25)))))]
    (is (= [24.0 0.0] (get (found "one that clears all" :places) [[:home :home] [:home]])) "once more it changes nothing")
    (is (= [30.0 0.0] (get (found "one that clears all" :algebra) [[:clear :clear] [:clear]])))
    (is (= [5.0 15.0] (get (found "one that clears all" :places) [[:east :east] [:east]])) "as does one that is blocked, in some places")))

(defn- judged "Which rules of a frame do not hold in a world, and how much of what holds there does not follow from them." [world known]
  [(for [{:keys [left right]} (topology/rules-of known) :when (pos? (second (ordered/alike world left right)))] [left right])
   (remove (fn [[u v]] (true? (topology/equivalent? known u v plenty))) (ordered/holding world 6))])

(deftest a-walk-proposes-rules-whose-order-matters
  ;; turning before going ahead is not the same as after it, and what clears all can not be undone
  (doseq [[what {:keys [signals] :as world}] ordered/each :let [[{:keys [rules gain]}] (proposals/proposed (paid (walks/wandered world 1 200)) (count signals) [])]]
    (testing what
      (is (= [[] []] (judged world rules)) "all that is proposed first holds, and nothing is missing")
      (is (< 10.0 gain)))))

(deftest places-that-look-alike-are-told-apart-by-where-the-agent-was
  ;; several places show the same, and what led from one of them seems to lead elsewhere from the next. Where it is told which one it was all is as clear as if each had a look of its own
  (doseq [[what kind look] [["heading and ahead" :places (fn [[at facing]] [at (mod facing 2)])] ["turning" :places (fn [[up north]] (sort [up north]))] ["turning" :algebra (partial take 2)] ["closed in two directions" :algebra (fn [[m n]] (mod (+ (* 5 m) n) 7))]]
          :let [{:keys [signals] :as world} (get-in ordered/worlds [what kind]) walk (walks/wandered world 1 200) seen (paid (map (fn [[signal at]] [signal (look at)]) walk)) at (mapv second walk) best (fn [& guesses] (:rules (first (apply proposals/proposed seen (count signals) [] guesses)))) right [[] []]]]
    (testing [what kind]
      (is (= right (judged world (best [[1.0 at]]))))
      (is (not= right (judged world (best))) "by what is shown alone that is not found")
      (is (= right (judged world (best [[0.9 at] [0.1 (mapv second seen)]]))) "nor does it matter what is hardly likely"))))

(deftest what-is-asked-for-is-one-list-by-what-it-saves
  ;; words without order that led back to what was shown, and any two that led to the same place, are told by the same measure: as far as each would have made the walk less surprising
  (let [{:keys [signals] :as world} (get-in ordered/worlds ["rewriting" :algebra]) walk (paid (walks/wandered world 1 200)) guesses [[1.0 (mapv second walk)]] n (count signals)
        by-list (fn [most] (with-redefs [proposals/so-many-asked most] (#'proposals/may-hold walk (@#'proposals/tables-of walk guesses) n))) [all left] (by-list 1000) kind (fn [{:keys [forms]}] (mapv (comp first keys) forms)) saves (fn [{:keys [tells costs]}] (- (reduce + (vals tells)) costs))]
    (is (= 0 left))
    (is (= #{[:words] [:rules] [:words :rules]} (set (map kind all))) "both kinds, and those that are both")
    (is (apply >= (map (comp #(/ (Math/round (* 1.0e6 %)) 1.0e6) saves) all)))
    (doseq [{:keys [forms tells costs]} all]
      (is (= costs (proposals/price [(topology/says (@#'proposals/made-of [(peek forms)]))] n)))
      (is (every? (fn [[moment nats]] (<= 0.0 nats (peek (walk moment)))) tells) "no more than was paid"))
    (doseq [most [1 5] :let [[some left] (by-list most)]]
      (is (= (map :forms (take most all)) (map :forms some)))
      (is (<= 1 left (- (count all) most)) "what there is no room for is told, if it seemed to save something")
      (is (<= (abs (- left (count (filter #(< -5.0 (saves %)) (drop most all))))) 2) "about as much as if all were asked what they take to say"))))

(deftest what-a-signal-does-may-go-by-what-its-place-shows
  ;; one place leads on to the second or to the third, as it shows 0 or 2, and from either there is a way back. The other two show 1 and 3
  (let [looks (take 12 (cycle [0 1 0 2 3 2])) walk (mapv vector (cons nil (cycle [:on :back :turned])) looks (repeat 3.0)) at (map {0 :first 1 :second 2 :first 3 :third} looks)
        proposed (fn [guesses] (into #{} (comp (mapcat :forms) (mapcat :rules) (map (juxt :left :right))) (first (@#'proposals/may-hold walk (@#'proposals/tables-of walk guesses) 3))))]
    (is (contains? (proposed [[1.0 at]]) [[:on :back] []]))
    (is (= #{} (proposed [[1.0 (map #(when (odd? %1) %2) (range) at)]])) "nothing is told of a way if nobody knows from where it led")))

(deftest one-more-is-taken-or-one-less-as-long-as-that-saves-more
  ;; what they save together is given here for each set of them, and nothing by those that are not listed
  (let [some-one (fn [name moments & forms] {:tells (zipmap moments (repeat 1.0)) :costs 0.0 :forms (or forms [name])}) names (fn [taken] (set (map peek taken))) grown (fn [saves asked & [by-look]] (map (fn [[taken nats]] [(names taken) nats]) (@#'proposals/grown (fn [taken] (saves (names taken))) (or by-look (constantly nil)) asked [])))]
    (is (= [[#{:a} 1.0] [#{:a :b} 3.0]] (grown {#{:a} 1.0 #{:b} 0.5 #{:a :b} 3.0} [(some-one :a [1 2]) (some-one :b [3])])))
    (is (= [#{:a} #{:a :x} #{:a :x :b} #{:a :x :b :c} #{:a :b :c}]
           (map first (grown {#{:a} 1.0 #{:a :x} 2.0 #{:a :b} 1.5 #{:a :c} 1.5 #{:a :x :b} 3.0 #{:a :x :b :c} 4.0 #{:a :b :c} 5.0} [(some-one :a [1 2 3]) (some-one :x [4 5]) (some-one :b [6]) (some-one :c [7])]))) "one that is in the way once others are there goes")
    (is (= [#{:a} #{:a :b}] (map first (grown {#{:a} 2.0 #{:a :b} 3.0} (concat (for [i (range 9)] (some-one (if (zero? i) :a [:a i]) [1 2 3])) [(some-one :b [4])])))) "those that tell what is told do not hide one that tells more")
    (is (= [#{:a} #{:a :in-turn}] (map first (grown {#{:a} 1.0 #{:a :in-turn} 2.0} [(some-one :a [1 2]) (some-one :b [3] :in-any-order :in-turn)]))) "in the form that saves more")
    (let [by-look (fn [taken] [(mapv (fn [[one form]] [one ({:a :a' :c :c'} form form)]) taken)]) asked [(some-one :a [1 2]) (some-one :b [3])]]
      (is (= [#{:a} #{:a :b} #{:a' :b}] (map first (grown {#{:a} 1.0 #{:a'} 1.5 #{:a :b} 2.0 #{:a' :b} 3.0} asked by-look))) "said otherwise once nothing else saves more")
      (is (= [#{:a} #{:a'} #{:a' :b}] (map first (grown {#{:a} 1.0 #{:a'} 1.5 #{:a' :b} 3.0} asked by-look))) "and then it goes on")
      (is (= [#{:a} #{:a :b}] (map first (grown {#{:a} 1.0 #{:a :b} 2.0 #{:a' :b} 1.9} asked by-look))) "but only if that saves more")
      (is (= [#{:a} #{:a :b} #{:a :b :c} #{:a' :b :c'}] (map first (grown {#{:a} 1.0 #{:a :b} 2.0 #{:a :b :c} 3.0 #{:a' :b :c'} 3.2 #{:b :c} 3.5} (conj asked (some-one :c [4])) by-look))) "one goes only if it cannot be said otherwise"))))

(deftest no-word-is-left-out-silently
  (let [{:keys [signals] :as world} (get-in ordered/worlds ["heading and ahead" :places]) tables (all-steps world) ways (fn [most] (with-redefs [proposals/so-many-words most] (@#'proposals/ways-alike tables signals 3 36))) [all left] (ways 40000) [some more] (ways 3000)
        walk (paid (walks/wandered world 1 200)) left-out (fn [most] (with-redefs [proposals/so-many-words most] (:left-out (meta (proposals/proposed walk 3 [])))))]
    (is (= 0 left))
    (is (pos? more))
    (is (= (take (count some) all) some) "the shorter ones are found")
    (is (< 0 (count some) (count all)))
    (is (= 0 (left-out 40000)))
    (is (pos? (left-out 1000)))))

(deftest what-can-be-said-shorter-is-not-gone-on-with
  ;; five places in each of two directions, and four guesses that make as much of each way. That no order matters shows with four signals, and by then all but a few of the words are longer than they need to be
  (let [signals [:a :b :c :d] world {:from [0 0] :signals signals :leads (fn [at signal] (mapv #(mod (+ %1 %2) 5) at ({:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} signal)))}
        [[_ table]] (all-steps world) [found left] (@#'proposals/ways-alike (repeat 4 [0.25 table]) signals 4 25) known (rules/ruleset nil (mapcat :rules found) plenty)]
    (is (= 0 left))
    (is (every? #(true? (rules/equivalent? known % [] plenty)) [[:a :a :a :a :a] [:c :c :c :c :c]]))))

(deftest words-are-as-long-as-it-may-be-worth
  ;; to go on for 9 or for 12 leads back, and that is so in each of eight rows
  (doseq [[name [on back up down]] {"places" [:east :west :north :south] "algebra" [:more :less :double :halve]} around [9 12] seed [1 2]
          :let [moves {on [1 0] back [-1 0] up [0 1] down [0 -1]} signals (vec (sort (keys moves))) go (fn [[x y :as at] signal] (let [[dx dy] (moves signal) y' (+ y dy)] (if (< -1 y' 8) [(mod (+ x dx) around) y'] at)))
                r (rng/make-rng seed) walk (paid (vec (take 800 (iterate (fn [[_ at]] (let [signal (nth signals (rng/next-int! r 4))] [signal (go at signal)])) [nil [0 0]]))))
                {:keys [rules]} (first (proposals/proposed walk 4 []))]]
    (testing [name around seed]
      (is (topology/same? rules (topology/by-rules nil (compiler/in-any-order [[on back] [up down] (vec (repeat around on))]) plenty))))))

(deftest what-says-more-takes-the-place-of-what-is-held
  (let [world (get-in ordered/worlds ["heading and ahead" :places]) walk (paid (walks/wandered world 1 200)) of (fn [& pairs] (topology/by-rules nil (map (fn [[u v]] (rules/same u v :all)) pairs) plenty))
        best (fn [& held] (first (proposals/proposed walk 3 held))) price (fn [& all] (- (proposals/price (map topology/says all) 3) (proposals/price [] 3))) {:keys [rules gain]} (best) part (of [[:on :back] []] [[:back :on] []]) other (of [[:turn :on] [:on :turn]]) near? (fn [a b] (< (abs (- a b)) 1.0e-6))]
    (is (topology/adds-to? rules part))
    (is (topology/same? rules (:rules (best part))) "it goes on from what is held")
    (is (near? (+ gain (price part)) (:gain (best part))) "and what that took to say is not paid once more")
    (is (not (topology/adds-to? rules other)))
    (is (near? (- (+ gain (price rules)) (- (price other rules) (price other))) (:gain (best other))) "what it does not say stays as it is, next to it")))

(deftest one-thing-less-may-be-said-of-what-is-held
  (let [of (fn [& all] (topology/by-rules nil (apply concat all) plenty)) in-any-order compiler/in-any-order one-way (fn [u v] [(rules/same u v :all)]) shapes (fn [some] (set (map :shape some)))
        ab (of (rules/back [:a :b])) cd (of (rules/back [:c :d])) pairs (of (rules/back [:a :b]) (rules/back [:c :d])) ring (rules/back [:c :c :c]) clears [(rules/same [:a :o] [:o] :all) (rules/same [:b :o] [:o] :all)] with-looks {1 [(rules/same [:x] [:a] #{:red})] 2 [(rules/same [:x] [:c] #{:blue})]}]
    (doseq [[what known less] [["on a grid each word, or that no order matters" (of (in-any-order [[:a :b] [:c :d]])) [pairs ab cd]]
                               ["the others keep that no order matters" (of (in-any-order [[:a :b] [:c :d] [:e :f]])) (cons (of (mapcat rules/back [[:a :b] [:c :d] [:e :f]])) (map (comp of in-any-order) [[[:a :b] [:c :d]] [[:a :b] [:e :f]] [[:c :d] [:e :f]]]))]
                               ["if the order matters each word" (of (rules/back [:a :b]) ring) [ab (of ring)]]
                               ["or each other rule" (of (rules/back [:a :b]) (one-way [:c :a :c] [:b])) [ab (of (one-way [:c :a :c] [:b]))]]
                               ["what follows from the others is not said, so it can not be left out" (of (rules/back [:a :b]) clears) [(of clears)]]
                               ["on a grid that with some looks one signal leads as another one stays said, and is one thing itself" (of (in-any-order [[:a :b] [:c :d]]) (mapcat with-looks [1 2]))
                                (concat [(of (rules/back [:a :b]) (rules/back [:c :d]) (mapcat with-looks [1 2]))] (for [word [[:a :b] [:c :d]]] (of (in-any-order [word]) (mapcat with-looks [1 2]))) (for [one [1 2]] (of (in-any-order [[:a :b] [:c :d]]) (with-looks one))))]
                               ["one alone is not left out" ab []] ["and of nothing nothing is" (of) []]]]
      (is (= (shapes less) (shapes (proposals/with-less known))) what))))

(def ^:private undone "Worlds in which two pairs of signals undo each other, `:back`, in whichever order they come, and one more leads to the start from anywhere."
  (into {} (for [[kind from [[a b] [c d]] last places go] [[:places [1 1] [[:east :west] [:north :south]] :home (@#'ordered/cells 4 3) (fn [at signal] (mapv + at ({:east [1 0] :west [-1 0] :north [0 1] :south [0 -1]} signal)))]
                                                           [:algebra [1 0] [[:double :halve] [:more :less]] :clear (set (for [m [1 2 4 8] n (range 4)] [m n])) (fn [[m n] signal] (case signal :double [(* 2 m) n] :halve [(/ m 2) n] :more [m (inc n)] :less [m (dec n)]))]]]
             [kind {:from from :signals [a b c d last] :back [[a b] [c d]] :leads (fn [at signal] (if (= last signal) from ((@#'ordered/within places go) at signal)))}])))

(defn- gone-through
  "A walk [[signal place] ..] as an agent goes through it that holds some rules, [walk places]: what each step costs, and where the agent is by the rules. It is where a
  signal leads by them, and that is as surprising as it is that the signal did not change nothing, by how often it did. If it is elsewhere that is one place more
  that has to be said, and what a place shows is new if the rules do not know that it was there before."
  [walk known]
  (let [looks (count (distinct (map second walk))) costs (fn [p] (- (Math/log p)))
        links (first (reduce (fn [[out places came] [[_ was] [signal at]]] [(conj out [signal at (+ (if (came [was signal]) 0.1 (costs (/ 1.0 (inc (count places))))) (if (places at) 0.0 (costs (/ 1.0 (inc looks)))))]) (conj places at) (conj came [was signal])])
                             [[[nil (second (first walk)) 0.0]] #{(second (first walk))} #{}] (partition 2 1 walk)))
        been (mapv (fn [place [_ at]] (or place [:out at])) (map (comp :at (partial apply max-key :nats) :readings) (rest (reductions @#'proposals/read-on (@#'proposals/begun known) (@#'proposals/in-steps links nil)))) walk)]
    [(first (reduce (fn [[out places came rates] [[was] [at [signal look]]]]
                      (let [[same all] (get rates signal [0 0]) stay (/ (+ 0.5 same) (+ 1.0 all)) new? (not (came [was signal])) by-rule (when (and (not= :out (first was)) (contains? (:names known) signal)) [(first was) (topology/leads known (second was) signal)])
                            went (cond (not new?) 0.1 (= at was) (costs stay) (= at by-rule) (costs (- 1.0 stay)) :else (+ (costs (- 1.0 stay)) (costs (/ 1.0 (inc (count places))))))]
                        [(conj out [signal look (+ went (if (places at) 0.0 (costs (/ 1.0 (inc looks)))))]) (conj places at) (conj came [was signal]) (cond-> rates new? (assoc signal [(if (= at was) (inc same) same) (inc all)]))]))
                    [[[nil (second (first walk)) 0.0]] #{(first been)} #{} {}] (partition 2 1 (map vector been walk))))
     been]))

(deftest what-is-held-does-not-tell-that-an-order-matters
  ;; it is held that each pair undoes itself, and by that a place is another one if the agent came to it by the other side of a square. So hardly anybody sees two ways meet there. That no order matters is asked for all the same
  (let [all (for [[kind {:keys [signals back] :as world}] undone seed (range 1 13)
                  :let [n (count signals) held (topology/by-rules nil (mapcat rules/back back) plenty) free (topology/by-rules nil (compiler/in-any-order back) plenty) [walk places] (gone-through (walks/wandered world seed 48) held)
                        price (fn [& all] (proposals/price (map topology/says all) n)) saves (fn [owed?] (@#'proposals/saved (reduce @#'proposals/read-on (@#'proposals/begun free owed?) (@#'proposals/in-steps walk places))))
                        gain (max (- (saves false) (- (price held free) (price held))) (- (saves true) (- (price free) (price held))))
                        found (proposals/proposed walk n [held] [[1.0 places]])]]
              [[kind seed] gain (reduce max -5.0 (map :gain found)) (boolean (some #(topology/same? free (:rules %)) found))])]
    (doseq [[what gain best asked?] all]
      (testing what
        (is (<= gain (+ best 1.0e-6)) "what is proposed first saves as much")
        (is (or asked? (<= gain -5.0)))))
    (doseq [[kind some] (group-by ffirst all)] (is (< 2 (count (filter (fn [[_ gain best]] (< (abs (- gain best)) 1.0e-6)) some))) [kind "and it often is the best"])))
  (testing "all else that is held stays"
    (doseq [[kind {:keys [back signals]}] undone :let [shapes (fn [known] (mapv (comp :shape @#'proposals/made-of vector) (@#'proposals/both-ways known))) of (fn [& rules] (topology/by-rules nil (apply concat rules) plenty)) last (peek signals) clears (cons (rules/same [:in :out] [] :all) (map #(rules/same [% last] [last] :all) signals)) free (compiler/in-any-order back)]]
      (is (= [(:shape (of (mapcat rules/back back) clears)) (:shape (of free clears))] (shapes (of (mapcat rules/back back) clears))) kind)
      (is (= [(:shape (of free))] (shapes (of free))) "if no order matters it is asked for once")
      (is (= [(:shape (of clears))] (shapes (of clears))) "and if nothing leads back"))))

;; ---------------------------------------------------- what it takes to say them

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
    (is (= {:back [] :either 0} (compiler/said-of []) (topology/says (topology/by-rules 7)))) "nothing is said where there are none")
  (is (= {:back [] :either 3} (topology/says (topology/by-rules 7 (map (partial apply rules/either) [[:a :b] [:a :c] [:b :c]]) plenty))) "that no order matters is said for each two axes"))

(def ^:private where-order-matters
  "What is said of frames where the order matters, or of which some signals can not be undone, {what [says so-many-signals]}."
  (update-vals @#'topology-test/in-other-words (fn [[[pairs]]] [(topology/says (@#'topology-test/of pairs)) (count (distinct (flatten pairs)))])))

(def ^:private nothing "What is said of a frame without rules." {:back [] :either 0})
(defn- choose ^double [n k] (reduce * 1.0 (map (fn [i] (/ (- n i) (inc i))) (range k))))
(defn- in-full
  "What it takes to say rules if nothing is known of how often such rules hold: each
  time that there is one more, how long both sides are and which signals are in them.
  A word leads back, and for each two axes the order does not matter, [a b] = [b a]. Where it
  does two words lead to the same place. If that is so where some looks are shown it takes
  to say how many of all `looks` these are, and which. Before that it is said that there is one frame, and no more."
  [{:keys [back round either same guarded]} signals & [looks]]
  (let [rule (fn [left right] (+ (* (+ 3 left right) (Math/log 2.0)) (* (+ left right) (Math/log signals))))]
    (+ (* 2 (Math/log 2.0)) (reduce + 0.0 (map #(rule (count %) 0) (concat back round))) (* either (rule 2 2)) (reduce + 0.0 (map (fn [[u v]] (rule (count u) (count v))) (concat same guarded)))
       (reduce + 0.0 (map (fn [[_ _ some]] (Math/log (* (inc looks) (choose looks (count some))))) guarded)))))

(deftest the-first-rules-cost-about-what-it-takes-to-say-them
  (is (< (abs (- (Math/log 2.0) (proposals/price [] 4))) 1.0e-9) "that there is none is said as well")
  (is (< (Math/log 4.0) (proposals/price [nothing] 4) (+ (Math/log 4.0) 0.5)) "and that a frame has none")
  (doseq [[signals words] [[4 [[1 2]]] [4 [[1 2] [3 4]]] [6 [[1 4] [2 5] [3 6] [1 3 5]]]] :let [says (apply leading-back words)]]
    (is (< 0.6 (/ (proposals/price [says] signals) (in-full says signals)) 1.2) words))
  (doseq [[what [says signals]] where-order-matters]
    (is (< 0.6 (/ (proposals/price [says] signals) (in-full says signals)) 1.2) what))
  (doseq [looks [2 5] some [#{1} #{1 2}] :let [says {:back [] :guarded [[[:e :e] [:e] some]] :either 0}]]
    (is (< 0.6 (/ (proposals/price [says] 3 looks) (in-full says 3 looks)) 1.2) [looks some])))

(deftest what-is-said-on-a-grid-costs-the-same-by-whichever-rules
  ;; the prices, and by how much each went up once the pairs of signals of which no order matters were chosen from all that there are, and
  ;; how many frames there are was said: 2.2, 2.2, 1.5, 1.8, 12.9 (6 of 28 pairs, and before that 6 of 6), 5.5 and 3.9 nats
  (doseq [[n sets nats] [[4 [[[1 2] [3 4]]] 22.558413886786006] [6 [[[1 4] [2 5] [3 6] [1 3 5]]] 39.420049227345785] [2 [[[1 2] [1 1 1 1 1]]] 15.869543208970583] [4 [[[1 2] [3 4] [1 1 1 1] [3 3 3]]] 41.78431975326701]
                         [8 [[[1 2] [3 4] [5 6] [7 8]]] 47.78202430201966] [4 [[[1 3] [2 4]] [[1 2] [3 4]]] 31.437824470527794] [9 [[[1 2] [3 4]] [[5 6]] [[7 7 7]]] 48.263949446574074]]
          price [(proposals/price (map (partial apply leading-back) sets) n) (proposals/price (map #(topology/says (topology/by-rules 7 (compiler/in-any-order %) plenty)) sets) n)]]
    (is (< (abs (- nats price)) 1.0e-9) sets)))

(deftest rules-cost-the-same-whatever-the-signals-are-called
  (doseq [[what [all]] @#'topology-test/in-other-words pairs all
          :let [signals (distinct (flatten pairs)) n (count signals) cost (fn [names n] (proposals/price [(topology/says (@#'topology-test/of (walk/postwalk-replace names pairs)))] n)) nats (cost {} n)]]
    (testing [what pairs]
      (doseq [names [["up" 7 'x [1 2]] [:z :y :x :w]]] (is (< (abs (- nats (cost (zipmap signals names) n))) 1.0e-9) names))
      (is (< nats (cost {} (inc n))) "the more signals there are, the more it takes to say which ones")))
  (testing "nor does it matter which of two words is called first"
    (let [cost (fn [& rules] (proposals/price [{:back [] :same rules :either 0}] 6)) [u v :as rule] [[:e :d] [:d :f]] other [[:b :a] [:a :c]]]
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
(defn- as-likely "How likely each of that is, by what it takes to say it, if that there are no rules counts as 1." [says n & [looks]] (map #(Math/exp (- (proposals/price [nothing] n looks) (proposals/price [%] n looks))) says))
(defn- two-words "All that two words may have in common that are together no longer than that: [[u v] ..], the simpler one last." [n longest]
  (let [all (words (range n) longest)] (for [u all v all :when (and (neg? (rules/simpler v u)) (<= (+ (count u) (count v)) longest))] [u v])))
(defn- some-of "All of some looks that a rule may hold with." [looks] (rest (reduce (fn [all look] (into all (map #(conj % look)) all)) [#{}] (range looks))))

(deftest that-there-are-no-rules-stays-the-likeliest-before-anything-was-sensed
  ;; whatever may be said has its share of what is likely, and to have no rules has 1 of it here. So all of it together may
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
  (doseq [looks (range 1 7) [u v] [[[:e :e] []] [[:a :b] [:c :a]]] :let [says {:back [] :same [[u v]] :either 0} price (fn [says] (proposals/price [says] 3 looks)) more (map (fn [some] (- (price {:back [] :guarded [[u v some]] :either 0}) (price says))) (some-of looks))]]
    (is (every? pos? more) [looks u v])
    (is (<= (reduce + (map #(Math/exp (- %)) more)) 1.0) [looks u v]))
  ;; all rules of so many signals that are no longer than that, each everywhere and with all of the looks that it may take
  (doseq [[n longest looks] [[1 6 1] [1 6 4] [2 4 2] [2 3 3]] :let [rules (two-words n longest) shares (as-likely (each-once (map (comp frame vector) (concat rules (for [[u v] rules some (some-of looks)] [u v some])))) n looks)]]
    (println "  rules of" n "signals and" looks "looks:" (count shares) "together" (reduce + shares))
    (is (< (reduce + shares) 0.5) [n longest looks])))

(defn- one-by-one
  "All things that may be said of `n` signals with words no longer than that together, counted one by one, by their forms, {form [thing ..]}: that a word
  leads back in any order, or in one order, that no order matters for two signals, or that two words lead to the same place, everywhere or with some looks only."
  [n longest looks?]
  (let [same (two-words n longest) words (keep (fn [[u v]] (when (empty? v) u)) same) kind (fn [ways] (first (@#'proposals/so-many-alike ways n))) either? (fn [[u v]] (and (= 2 (count u) (count v)) (= u (reverse v)))) two (fn [[u v]] (kind [[u v] [v u]]))
        any-order? (fn [word] (= (set (rules/ways-round word)) (set (filter #(= (sort %) (sort word)) words))))]
    (merge (update-keys (group-by (comp sort vals frequencies) (distinct (map sort words))) #(vector :back %))
           (update-keys (group-by #(kind (map vector (rules/ways-round %))) (map first (vals (group-by (comp set rules/ways-round) (remove any-order? words))))) #(vector :round %))
           {[:either] (for [a (range n) b (range a)] [a b])}
           (update-keys (group-by two (remove either? (remove (comp empty? second) same))) #(vector :same %))
           (when looks? (update-keys (group-by two same) #(vector :guarded %))))))

(deftest all-forms-that-rules-may-have-are-counted
  (doseq [[n longest looks?] [[1 6 true] [2 6 false] [2 5 true] [3 4 true] [4 3 false] [4 4 true]]]
    (let [longer? (fn [[size]] (< longest size)) size (fn [[kind] thing] (if (= [:either] [kind]) 4 (count (flatten thing))))]
      (is (= (into {} (remove (comp longer? key)) (frequencies (for [[form things] (one-by-one n longest looks?)] [(size form (first things)) (double (count things))])))
             (into {} (remove (comp longer? key)) (@#'proposals/forms n looks?))) [n longest looks?]))))

(defn- all-sayings
  "All that may be said of a frame by words no longer than that together, each thing said or not, and if with some looks only by any of these."
  [n longest looks]
  (reduce (fn [all [[kind] things]] (reduce (fn [all thing]
                                              (into all (mapcat (fn [says] (case kind :either [(update says :either inc)] :guarded (map #(update says :guarded conj (conj (vec thing) %)) (some-of looks)) [(update says kind conj thing)]))) all)) all things))
          [{:back [] :round [] :same [] :guarded [] :either 0}] (one-by-one n longest (pos? looks))))

(deftest all-that-may-be-said-has-no-more-than-one-share-together
  ;; what rules cost is how surprising they are. So all sets of rules that there may be, for no frame, for one, for two or three, are together no likelier
  ;; than certain. What is left is for longer words and for more frames. Each set is asked for one by one, all of its things chosen freely
  (doseq [[n longest looks frames at-least] [[1 6 0 1 0.70] [1 4 1 1 0.65] [1 3 2 1 0.60] [2 2 0 1 0.60] [3 2 0 1 0.60] [1 3 0 3 0.80] [2 2 0 2 0.70]]
          :let [said (all-sayings n longest looks) sets (fn sets [frames] (if (zero? frames) [[]] (for [some (sets (dec frames)) one said] (conj some one))))
                share (reduce + (for [frames (range (inc frames)) sets (sets frames)] (Math/exp (- (proposals/price sets n looks)))))]]
    (println "  " n "signals, words of" longest "," looks "looks, up to" frames "frames:" (count said) "for a frame, together" share)
    (is (< at-least share (- 1.0 (Math/pow 2.0 (- (inc frames))))) "nor likelier than that there are no more frames than that")))

(defn- sorted-out
  "In how many ways `n` signals may be sorted into some of which no order matters among them, {pairs-of-which-no-order-matters so-many}."
  [n] (peek (reduce (fn [all n] (conj all (apply merge-with + (for [k (range 1 (inc n))] (into {} (map (fn [[pairs many]] [(+ pairs (quot (* k (dec k)) 2)) (* many (choose (dec n) (dec k)))])) (all (- n k))))))) [{0 1.0}] (range 1 (inc n)))))

(deftest which-orders-do-not-matter-is-chosen-from-all-signals
  ;; signals of which some go together and the others have nothing to do with these: the more ways there are to sort them the less each is likely
  (doseq [n [2 6 13 16 20] :let [ways (sorted-out n) shares (reductions (fn [so-far _] (apply merge-with + (for [[held many] so-far] (update-keys (update-vals ways #(* many %)) #(+ held %))))) {0 1.0} (range 3))
                                 share (reduce + (for [[frames so-many] (map-indexed vector shares) [held many] so-many] ; how the pairs are spread over the frames makes no difference
                                                   (* many (Math/exp (- (proposals/price (when (pos? frames) (map (fn [i] {:back [] :either (+ (quot held frames) (if (< i (rem held frames)) 1 0))}) (range frames))) n))))))]]
    (println "  " n "signals sorted, up to 3 frames:" (reduce + (vals ways)) "ways, together" share)
    (is (< 0.5 share 0.9375) n))
  (testing "it does not matter whether there are coordinates"
    (let [of (fn [pairs] (topology/says (topology/by-rules 7 (map (partial apply rules/either) pairs) plenty))) apart (of [[:a :b] [:a :c] [:b :c] [:d :e] [:d :f] [:e :f]]) around (of [[:a :b] [:b :c] [:c :d] [:d :e] [:e :f] [:f :a]])]
      (is (= [6 6] (map :either [apart around])))
      (is (= (proposals/price [apart] 6) (proposals/price [around] 6))))))

(deftest rules-that-hold-with-some-looks-are-of-one-kind-however-many-these-are
  (let [says (fn [& guards] [{:back [] :guarded (map (fn [signal guard] [[signal signal] [signal] guard]) [:a :b] guards) :either 0}]) price #(proposals/price % 2 4)]
    (is (< (abs (- (price (says #{1} #{1 2})) (price (says #{1} #{1})) (Math/log (/ 6.0 4.0)))) 1.0e-9) "it takes as much more as there are more looks to choose from")))

(defn- by-look "What it takes to say of one frame that some rules hold with some looks only, [[u v looks] ..]." [n looks & rules] (proposals/price [{:back [] :guarded rules :either 0}] n looks))
(def ^:private each-some "All of some looks, none of them too." (memoize (fn [looks] (cons #{} (some-of looks)))))

(deftest with-which-looks-the-same-words-lead-elsewhere-is-chosen-from-those-that-are-open
  ;; six looks, and with three of them x leads as m does. That it leads as l does with the others is one of the 560 = 28 * 20 ways to
  ;; sort six looks into two sorts and those of neither: there are 28 for how many are of each, and then 20 for which. As a look may be of both, that is
  ;; so in one half of the cases, and in the other each is chosen from all, one of 7 * 20 ways each. With y in place of x nothing is said of one word twice
  (let [once (* 7.0 20.0) apart (by-look 4 6 [[:x] [:m] #{0 1 2}] [[:y] [:l] #{3 4 5}]) more (fn [& rules] (- (apply by-look 4 6 rules) (- apart (* 2 (Math/log once)))))]
    (is (< (abs (- (more [[:x] [:m] #{0 1 2}] [[:x] [:l] #{3 4 5}]) (- (Math/log (+ (/ 0.5 560.0) (/ 0.5 (* once once))))))) 1.0e-9))
    (is (< (abs (- (more [[:x] [:m] #{0 1 2}] [[:x] [:l] #{2 3 4}]) (- (Math/log (/ 0.5 (* once once)))))) 1.0e-9) "with one look it leads as both do")
    (is (< (abs (- (by-look 4 6 [[:m] [:x] #{0 1 2}] [[:x] [:l] #{3 4 5}]) (by-look 4 6 [[:x] [:m] #{0 1 2}] [[:x] [:l] #{3 4 5}]))) 1.0e-9) "whichever of two words is told first"))
  (is (< (abs (- (by-look 4 6 [[:a :b] [] #{0 1 2}] [[:c :d] [] #{3 4 5}]) (by-look 4 6 [[:a :b] [] #{0 1 2}] [[:c :d] [] #{0 1 2}]))) 1.0e-9) "that two words lead back says nothing twice"))

(deftest that-each-side-is-told-once-costs-what-it-did
  (doseq [[n looks sets nats] [[3 6 [[[[:x] [:m] #{0 1 2}]]] 12.883489963894027] [4 5 [[[[:x] [:m] #{0}] [[:y] [:l] #{1 2}]]] 19.048747782024815] [2 3 [[[[:a :a] [:a] #{0 1}] [[:b :b] [] #{1}]]] 18.427979771512653]
                               [5 8 [[[[:x] [:m] #{0 1}]] [[[:x] [:l] #{4 3 2}]]] 26.063773505072703] [3 4 [[[[:a :b] [] #{1}] [[:c :c] [] #{3 2}]]] 20.375451062376683]]]
    (is (= nats (proposals/price (map (fn [rules] {:back [] :guarded rules :either 0}) sets) n looks)) sets)))

(def ^:private told-together
  "Pairs of words that may be told by looks, some words in several of them: one with others, in a row, in a ring, two with two others, each with each other."
  {"one with others" [[0 1] [0 2] [0 3]] "in a row" [[0 1] [1 2] [2 3]] "in a ring" [[0 1] [1 2] [2 3] [3 0]] "two with two" [[0 2] [0 3] [1 2] [1 3]] "each with each" [[0 1] [1 2] [0 2]] "two apart" [[0 1] [0 2] [3 4] [3 5]]})

(deftest all-looks-that-rules-may-have-are-one-share-together
  ;; whichever words are told together, with the looks that they may have, none or any, it adds up to one: nothing is left out and nothing is counted twice
  (doseq [[what pairs] told-together looks [1 2 3] :when (< (* looks (count pairs)) 10)
          :let [nats (fn [guards] (reduce + 0.0 (@#'proposals/with-which looks (map (fn [[u v] guard] [[u] [v] guard]) pairs guards))))
                all (reduce (fn [all _] (for [some all guard (each-some looks)] (conj some guard))) [[]] pairs)]]
    (is (< (abs (- 1.0 (reduce + (map #(Math/exp (- (nats %))) all)))) 1.0e-9) [what looks]))
  ;; and so with the rules themselves, each of all sets said one by one
  (doseq [[n longest looks things] [[3 2 3 (fn [[u v]] (seq v))] [2 2 2 (constantly true)] [2 3 1 (fn [[u v]] (seq v))]]
          :let [pairs (filter things (two-words n longest)) all (reduce (fn [all [u v]] (into all (for [some all guard (some-of looks)] (conj some [u v guard])))) [[]] pairs) share (reduce + (map #(Math/exp (- (apply by-look n looks %))) all))]]
    (println "  " n "signals, words of" longest "," looks "looks, all told by looks:" (count all) "together" share)
    (is (< 0.0 share 0.25) "there is one frame, and that is less than all of it")))

(deftest looks-of-many-signals-are-priced-in-time
  ;; those that have no word in common are told one after the other, and not in each order that there is
  (let [of (fn [signals] (reduce + 0.0 (@#'proposals/with-which 6 (mapcat (fn [signal] [[[signal] [[signal :m]] #{0 1 2}] [[signal] [[signal :l]] #{3 4}]]) signals)))) all (future (of (range 24)))]
    (is (< (abs (- (* 24.0 (double (of [0]))) (double (deref all 20000 0.0)))) 1.0e-9))))

(deftest looks-cost-the-same-however-they-are-told
  (let [r (rng/make-rng 3) shuffled (fn [some] (vec (sort-by (fn [_] (rng/next-double! r)) (vec some))))]
    (doseq [[what pairs] told-together guards [[#{0 1} #{2} #{3 4 5} #{0 2}] [#{0 1 2} #{3} #{4} #{5}]]
            :let [rules (map (fn [[u v] guard] [[u] [v] guard]) pairs guards) nats (apply by-look 6 6 rules)] _ (range 3)
            :let [names (zipmap (range 6) (shuffled [:z "y" 7 'x [1 2] :a])) looks (zipmap (range 6) (shuffled [:red 3 "blue" [:on 1] 'c 0])) other (map (fn [[[u] [v] guard]] (conj (shuffled [[(names u)] [(names v)]]) (set (map looks guard)))) (shuffled rules))]]
      (is (< (abs (- nats (apply by-look 6 6 other))) 1.0e-9) [what other]))))

(deftest what-never-came-may-be-said-and-nothing-twice
  (is (= (proposals/price [(leading-back [1 2] [3 4])] 4) (proposals/price [(leading-back [1 2] [3 4])] 1)) "signals that are named are there")
  (is (= (proposals/price [{:back [] :guarded [[[:a] [:b] #{1 2 3}]] :either 0}] 2 3) (proposals/price [{:back [] :guarded [[[:a] [:b] #{1 2 3}]] :either 0}] 2)) "and so are looks")
  (is (= (by-look 3 2 [[:a] [:b] #{1 2}] [[:a] [:c] #{3 4}]) (by-look 3 4 [[:a] [:b] #{1 2}] [[:a] [:c] #{3 4}])) "all that are named, whichever rules name them")
  (is (thrown? Exception (proposals/price [{:back [] :either 2}] 2)))
  (is (thrown? Exception (fe/log-evidence-of 3.0 2.0 1.0 1.0)))
  (is (= 0.0 (fe/rising 1.0 0.0) (fe/rising 1.0 -1.0e-12)) "less than nothing by rounding is nothing"))

(deftest how-many-rules-there-are-of-a-kind-is-counted-right
  ;; that is what those are held against that do hold: all others of the kind do not
  (doseq [[n longest] [[1 6] [2 5] [3 4]] :let [alike @#'proposals/so-many-alike kinds (group-by first (map (fn [[u v]] (alike [[u v] [v u]] n)) (two-words n longest)))]]
    (is (every? (fn [[_ all]] (= (double (count all)) (double (second (first all))))) kinds) n))
  (let [alike @#'proposals/so-many-alike rounds (group-by first (map (fn [ways] (alike (map vector ways) 3)) (distinct (map (comp set rules/ways-round) (filter #(<= 3 (count %) 5) (words (range 3) 5))))))]
    (is (every? (fn [[_ all]] (= (double (count all)) (double (second (first all))))) rounds)))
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

(defn- lived "A walk gone through once more if a frame may have these rules, by a few guesses." [state rulesets] (@#'filing/lived state (into [ruled/links-only] rulesets) true))
(defn- once "A walk gone through once by links alone: by then it is known how much is in doubt." [walk]
  (let [looks (distinct (map second walk))] (lived (assoc frames/nothing :most 16 :senses {:look {:looks (zipmap looks (map vector looks))}} :log (mapv (fn [[signal look]] [signal {:look look} {:look look} nil 0.0]) walk)) [])))

(defn- explained
  "How surprising a walk is by links alone, `:links`, and by rules that hold there, `:rules` [[nats what-it-takes-to-say-them] ..]: by all of them, and by each thing that they say."
  [walk]
  (let [state (once walk) surprise (comp @#'filing/in-hindsight (partial lived state)) {:keys [back round same either]} (topology/says (frame (holding walk 6)))
        said (concat (map (fn [word] (map (juxt :left :right) (rules/back word))) (concat back round)) (map vector same) (when (pos? either) [[[[:a :b] [:b :a]]]]))]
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
