(ns holon.columns.rule-proposals-test
  "What a walk proposes as rules: those that hold where there are some, also if that
  is so in one of its frames only, and none where there are none. That they hold is
  not said by that."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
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
