(ns holon.columns.frames-test
  "Whatever stands at a place is a frame of its own, in memory as a room is, and
  a feature at that place. The next one like it is the same frame met again."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as models] [holon.columns.frame-filing :as filing] [holon.columns.frame-inference :as inference]
            [holon.columns.links-test :as links-test]
            [holon.columns.ruled :as ruled]
            [holon.rng :as rng]))

(def ^:private walk {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- nothing [& _] models/nothing)

(defn- lived
  "The state after random `steps` in `places` {place look}. At `spot`, :use
  leads from one of the looks to the other. `use?` says whether it is tried."
  [r state places spot looks from steps use?]
  (let [see (fn [{:keys [at i]}] (if (= at spot) (looks i) (places at)))]
    (loop [n 0 w {:at from :i 0} state (models/observe state nil (see {:at from :i 0}))]
      (if (= n steps)
        [state w]
        (let [a (nth (if use? [:a :b :c :d :use] [:a :b :c :d]) (rng/next-int! r (if use? 5 4)))
              to (when (walk a) (mapv + (:at w) (walk a)))
              w (cond (and (= a :use) (= spot (:at w))) (update w :i #(- 1 (long %))) (and to (places to)) (assoc w :at to) :else w)]
          (recur (inc n) w (models/observe state a (see w))))))))

(defn- there
  "The state once the agent went on from `w` to `spot`, that shows `look`."
  [[state w] places spot look]
  (loop [state state at (:at w)]
    (if (= at spot) state
        (let [[a to] (first (for [[a d] walk :let [to (mapv + at d) far (fn [p] (reduce + (map #(abs (- %1 %2)) p spot)))] :when (and (places to) (< (far to) (far at)))] [a to]))]
          (recur (models/observe state a (if (= to spot) look (places to))) to)))))

(deftest what-one-does-the-next-one-like-it-does
  ;; the first is met in a room of 3 x 3. The next stands in another room, as
  ;; a second door or lid would, or on a line of steps, as a flag that is read
  ;; in a function would
  (doseq [[where cells spot] [["in a room" (for [x (range 3) y (range 3)] [x y]) [2 1]] ["on a line" (for [x (range 5)] [x 0]) [2 0]]]]
    (testing where
      (let [r (rng/make-rng 3) look #(vec (sort (rng/sample-indices r 150 10))) room (fn [cells] (zipmap cells (repeatedly look)))
            one [(look) (look)] other [(look) (look)] first-room (room (for [x (range 3) y (range 3)] [x y])) second-room (room cells)
            [state] (lived r (nothing (vals first-room) (vals second-room) one other) first-room [1 1] one [0 0] 300 true)
            seen (fn [looks] (there (lived r state second-room spot looks [0 0] 120 false) second-room spot (looks 0)))
            alike (seen one)]
        (is (= (one 1) (models/expected alike :use)) "used as the first one was, though it was not tried")
        (is (= (other 0) (models/expected (seen other) :use)) "nothing is claimed of what was never met")
        (testing "what only looks like it is told apart by what comes of it"
          (is (= (one 0) (models/expected (nth (iterate #(models/observe % :use (one 0)) alike) 3) :use))))))))

(deftest what-stands-at-a-place-is-a-frame
  ;; how it is held in memory, not only what is expected of it
  (let [r (rng/make-rng 3) look #(vec (sort (rng/sample-indices r 150 10))) room (fn [] (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look)))
        one [(look) (look)] first-room (room) second-room (room)
        [once] (lived r (nothing (vals first-room) (vals second-room) one) first-room [1 1] one [0 0] 300 true)
        [twice] (lived r (dissoc once :none) second-room [2 1] one [0 0] 300 true)]
    (is (= [2 9] (models/outline once)) "the room, and what stands in it with its two places")
    (is (= [2 9 9] (models/outline twice)) "another room, and the same thing met again")))

(defn- five-rooms
  "What is known after four visits to each of five rooms, that share looks."
  [seed]
  (let [r (rng/make-rng seed) pool (vec (repeatedly 20 #(vec (sort (rng/sample-indices r 150 10))))) cells (for [x (range 3) y (range 3)] [x y])
        rooms (vec (repeatedly 5 (fn [] (zipmap cells (repeatedly #(pool (rng/next-int! r 20)))))))
        visit (fn [state room] (first (lived r state room [9 9] nil (nth cells (rng/next-int! r 9)) 30 false)))]
    (models/outline (reduce visit (nothing pool) (mapcat #(sort-by (fn [_] (rng/next-double! r)) %) (repeat 4 rooms))))))

(deftest a-room-is-known-again
  (is (= [9 9 9 9 9] (five-rooms 5))))

;; ------------------------------------------------- signals that lead elsewhere

(def ^:private inside @#'links-test/inside)
(def ^:private doors @#'links-test/doors)
(def ^:private two-ways @#'links-test/two-ways)
(def ^:private sure? @#'links-test/sure?)
(defn- wander [world seed steps] (@#'links-test/wander world seed steps {:nothing models/nothing :observe models/observe :expected models/expected}))

(defn- across
  "The steps of the world that lead from one part of it into the other, as what
  is shown there: #{[from signal to]}."
  [{:keys [world names]}]
  (let [{:keys [see go]} world]
    (into #{} (for [at (keys see) a (keys names) :let [to (go at a)] :when (not= (first at) (first to))] [(see at) (names a) (see to)]))))

(defn- joined-up?
  "Whether the links in memory are the ways of the world and no others, and each
  leads to another frame."
  [{:keys [state] :as lived}]
  (let [links (models/links state)]
    (and (= (across lived) (into #{} (map (fn [[from signal to]] [(:shows from) signal (:shows to)])) links))
         (every? (fn [[from _ to]] (not= (:frame from) (:frame to))) links))))

(defn- apart?
  "Whether no frame holds places of both parts of the world."
  [{:keys [state world]}]
  (let [part (into {} (map (fn [[at shows]] [shows (first at)])) (:see world))]
    (every? (fn [shown] (= 1 (count (into #{} (keep part) shown)))) (models/shows state))))

(defn- led-to
  "What is expected of each way into the other part, once the agent went to where
  it begins: [[expected shown] ..]."
  [{:keys [state world at names]}]
  (let [{:keys [see go near?]} world
        to (fn [there] (loop [[[at way] & more] [[at []]] seen #{at}]
                         (if (= there at) way
                             (let [on (for [a [:a :b :c :d :e] :let [to (go at a)] :when (not (seen to))] [to (conj way [a to])])] (recur (concat more on) (into seen (map first) on))))))]
    (for [there (sort near?) :let [state (reduce (fn [s [a to]] (models/observe s (names a) (see to))) state (to there))]]
      [(models/expected state (names :e)) (see (go there :e))])))

(deftest a-signal-leads-into-another-frame
  ;; nothing says that something else begins there
  (doseq [[what seed rooms] [[:stairs 16 [9 12]] [:stairs 5 [9 12]] [:call 17 [5 12]]]]
    (testing (str what " " seed)
      (let [{:keys [right state] :as lived} (wander (partial inside what) seed 600)]
        (println "  frames" what seed right (models/outline state))
        (is (= 4 (count right)) "it went both ways")
        (is (sure? right))
        (is (= rooms (models/outline state)) "each is a frame of its own")
        (is (apart? lived) "no frame holds places of both")
        (is (joined-up? lived) "and they are linked, there and back")
        (is (every? (fn [[expected shown]] (= expected shown)) (led-to lived)) "so what is on the other side is known")))))

(defn- mapped
  "The ways in memory as steps of the world, [[from signal to] ..]. Which place is
  which is found by going along them from where the agent is, not by what is shown.
  A place that stands for none of the world, or for another, is nil or wrong here."
  [{:keys [state world at names]}]
  (let [{:keys [here ways]} (models/ways state) leads (group-by (juxt first second) ways)
        known (loop [[[place at] & more] [[here at]] known {}]
                (cond (nil? at) known
                      (known place) (recur more known)
                      :else (recur (into (vec more) (for [[a signal] names [_ _ to] (leads [place signal])] [to ((:go world) at a)])) (assoc known place at))))]
    (mapv (fn [[from signal to]] [(known from) signal (known to)]) ways)))

(defn- as-in-the-world
  "Checks that the map has each way between the parts of the world once, by step or
  by link, and that all it has is so in the world."
  [{:keys [world names] :as lived}]
  (let [{:keys [see go]} world steps (for [at (keys see) [a signal] names :let [to (go at a)] :when (not= at to)] [at signal to])
        between (fn [ways] (sort-by str (filter (fn [[from _ to]] (not= (first from) (first to))) ways))) ways (mapped lived)]
    (is (= (between steps) (between ways)) "each way between the parts, none missing, none twice")
    (is (= [] (remove (set steps) ways)) "nothing leads where it does not in the world")
    (is (= (count (distinct ways)) (count ways)) "and no way is there twice")))

(defn- gone-through
  "The state after a walk through places that each show something of their own,
  by the rules of the four signals of `walk`."
  [walked]
  (let [looks (zipmap (distinct (map second walked)) (range))]
    (@#'filing/lived (assoc models/nothing :senses {:look {:looks (update-vals (zipmap (range (count looks)) (range)) vector)}} :next-fit (* 2 (count walked)) :log (mapv (fn [[signal at]] [signal {:look at} {:look (looks at)}]) walked)) [(ruled/by-moves walk)] true)))

(deftest a-way-may-lead-to-a-place-not-seen-yet
  ;; into another room by one way, and back by a second one to a place of the
  ;; first that nobody was at. The next step shows where that is
  (let [out [[nil [:out 0 0]] [:c [:out 1 0]] [:c [:out 2 0]] [:a [:out 2 1]] [:d [:out 1 1]] [:d [:out 0 1]] [:b [:out 0 0]]]
        in [[:e [:in 0 0]] [:c [:in 1 0]] [:a [:in 1 1]] [:b [:in 1 0]] [:a [:in 1 1]]]
        back [[:e [:out 1 2]] [:b [:out 1 1]] [:c [:out 2 1]] [:b [:out 2 0]] [:d [:out 1 0]]]
        {:keys [rows pieces frame at]} (first (:guesses (gone-through (concat out in back)))) first-room (ffirst pieces) at-of (ruled/places walk 6)
        ways (for [[from rows] rows [[_ signal] outs] rows out (keys outs) :when (vector? out)] [from signal (subvec out 1)])]
    (is (= {first-room 7 (first (second pieces)) 3} (frequencies (map first (keys rows)))) "two rooms, and the first has the place now")
    (is (= [first-room (at-of [1 0])] [frame at]))
    (is (= 3 (count pieces)) "what came after the way back is a piece still")
    (is (= #{[[first-room (at-of [0 0])] :e [(first (second pieces)) (at-of [0 0])]] [[(first (second pieces)) (at-of [1 1])] :e [first-room (at-of [1 2])]]} (set ways)) "both ways lead where they do")))

(defn- guessed
  "A guess at a place of a room, that got there by a way from `from`."
  [from cost]
  (let [here [[:new 0] [0.0 0.0]] row [7 :e] out [:to [:new 0] [0.0 0.0]]]
    {:frame [:new 0] :at [0.0 0.0] :last {here 7} :sizes {[:new 0] 2} :places {[:new 0] #{[0.0 0.0] from}} :cost cost :prior 1.0 :nats {}
     :rows {[[:new 0] from] {row {out 1}}} :pieces [[[:new 0] {from {row {[:to 1 [0.0 0.0]] 1}}} nil] [[:new 0] {} nil]] :said {[[[:new 0] from] row out] 0.5}}))

(defn- likeliest [guesses] (@#'inference/likeliest guesses 64))

(deftest guesses-are-one-only-if-they-hold-the-same
  (testing "they are at the same place and saw the same last, but by different ways"
    (is (= 2 (count (likeliest [(guessed [1.0 0.0] 0.0) (guessed [2.0 0.0] 1.0)])))))
  (testing "two that hold the same are as likely as both, and one that differs is not touched"
    (let [chances (fn [costs] (let [ws (map #(Math/exp (- (double %))) costs) all (reduce + ws)] (map #(/ % all) ws)))
          [a b :as left] (likeliest [(guessed [1.0 0.0] 2.0) (guessed [2.0 0.0] 1.5) (guessed [1.0 0.0] 2.0)]) [p q r] (chances [2.0 1.5 2.0])]
      (is (= 2 (count left)))
      (is (every? #(< (abs %) 1e-9) (map - (chances (map :cost [a b])) [(+ p r) q])))
      (is (< (abs (- (:prior a) (- 1.0 (Math/log 2.0)))) 1e-9) "and still are when they are weighed again"))))

(deftest ways-that-lie-differently-are-told-apart
  ;; one signal leads to the other part from two places, and no grid holds both
  (let [lived (wander (partial two-ways :clashes) 3 600)]
    (as-in-the-world lived)
    (is (every? (fn [[expected shown]] (= expected shown)) (led-to lived)) "what is on the other side is known, there and back")))

(deftest what-stays-as-it-was-left-is-in-one-frame
  (let [{:keys [right state]} (wander doors 5 600)]
    (is (= [2 2 2 2 24] (models/outline state)))
    (is (= [] (models/links state)) "a door leads nowhere else")
    (is (sure? right))))

(defn- fifth
  "A room of 4 x 3 where the fifth signal does something else. `:dial`: at one place
  it shows the next of three looks. `:slide`: it leads from anywhere to the start."
  [what r]
  (let [cells (for [x (range 4) y (range 3)] [x y]) shown (@#'links-test/looks-of r (concat cells [[:dial 1] [:dial 2]])) spot [(rng/next-int! r 4) (rng/next-int! r 3)] dial? #(and (= what :dial) (= spot (:at %)))]
    {:start {:at [0 0] :i 0} :near? dial? :kind (fn [w a _] (cond (not= a :e) :walk (dial? w) :dial :else what))
     :see (fn [{:keys [at i] :as w}] (shown (if (and (dial? w) (pos? i)) [:dial i] at)))
     :go (fn [{:keys [at] :as w} a]
           (cond (not= a :e) (let [to (mapv + at (walk a))] (if (shown to) (assoc w :at to) w))
                 (dial? w) (update w :i #(mod (inc %) 3))
                 :else (if (= what :slide) (assoc w :at [0 0]) w)))}))

(deftest a-signal-that-does-something-else-is-not-on-the-grid
  (doseq [what [:dial :slide] :let [{:keys [state right names]} (wander (partial fifth what) 2 200)]]
    (println "  a room with a" what right (models/outline state))
    (testing what
      (is (= (set (map names [:a :b :c :d])) (into #{} (mapcat keys) (vals (models/grids state)))) "but the others are")
      (is (sure? (select-keys right [what])) "and what it does is known")
      (is (= (case what :dial [3 12] :slide [12]) (models/outline state)) "it is one room, and the dial is a frame with three places"))))

(deftest a-way-seen-once-is-known-on-the-way-back
  ;; places in a row, no two alike, once to the end and back. As long as nothing came back the agent can not tell what
  ;; is noise, but that is no reason to take all of them for one
  (doseq [[what there-by back-by] [["a corridor" :right :left] ["the powers of x" :times-x :over-x]] seed [1 2]]
    (testing (str what ", " seed)
      (let [r (rng/make-rng seed) places (vec (repeatedly 20 #(vec (sort (rng/sample-indices r 150 10)))))
            along (fn [state signal ats] (reduce (fn [[state right] at] [(models/observe state signal (places at)) (if (= (places at) (models/expected state signal)) (inc right) right)]) [state 0] ats))
            [there] (along (models/observe models/nothing nil (places 0)) there-by (range 1 20)) [back on-the-way-back] (along there back-by (range 18 -1 -1)) [_ once-more] (along back there-by (range 1 20))]
        (is (<= 5 on-the-way-back) "it takes some steps to see that back is the other way")
        (is (= 19 once-more))))))

(deftest what-shows-several-looks-is-no-reason-to-read-a-visit-again
  ;; a dial in a corridor, and the rule that makes i of a one, -1 of that and so on. No two places look the same, so what
  ;; followed says nothing that was not known. In a ring where two do, it does
  (let [r (rng/make-rng 1) looks (vec (repeatedly 12 #(vec (sort (rng/sample-indices r 150 10)))))
        read-again (fn [walk] (first (@#'filing/read-again (reduce (fn [state [signal at]] (models/observe state signal (looks at))) models/nothing walk))))]
    (doseq [[what on turn turns] [["a corridor" :right :press 3] ["the powers of x" :times-x :turn 4]]]
      (is (nil? (read-again (concat [[nil 0]] (map (fn [i] [turn (if (zero? (mod i turns)) 0 (+ 7 (mod i turns)))]) (range 1 (inc (* 2 turns)))) (map (fn [at] [on at]) (range 1 5))))) what))
    (is (seq (read-again [[nil 0] [:on 1] [:on 0] [:on 2] [:on 0] [:on 1] [:on 0]])) "a, b, a, c in a ring, by the time it closes")))

(deftest few-guesses-are-kept-once-it-is-clear-where-the-agent-is
  ;; to and fro in a corridor where no two places look the same. Each step might have led anywhere, so there is no end of guesses
  (let [r (rng/make-rng 1) looks (vec (repeatedly 10 #(vec (sort (rng/sample-indices r 150 10)))))
        walk (concat [[nil 0]] (cycle (concat (map (fn [at] [:right at]) (range 1 10)) (map (fn [at] [:left at]) (range 8 -1 -1)))))
        kept (map (comp count :guesses) (reductions (fn [state [signal at]] (models/observe state signal (looks at))) models/nothing (take 100 walk)))]
    (println "  guesses kept" (vec (take-nth 10 kept)))
    (is (every? #(< 0 % 30) (drop 50 kept)))))

(deftest what-is-done-often-at-one-place-says-no-more-of-the-others
  ;; a dial at the first of some places in a row, and the rule that makes i of a one, -1 of that and so on. Neither does
  ;; anything elsewhere. So it is at all places but the last, where it was not tried, and then it is done again and again
  (doseq [[what on back turn turns] [["a corridor" :right :left :press 3] ["the powers of x" :times-x :over-x :turn 4]] times [1 10]]
    (testing (str what ", " times " times round")
      (let [r (rng/make-rng 1) looks (vec (repeatedly 12 #(vec (sort (rng/sample-indices r 150 10))))) shown (fn [i] (looks (if (zero? i) 0 (+ 7 i))))
            walk (concat [[nil 0]] (mapcat (fn [at] [[on at] [turn at]]) (range 1 7)) (map (fn [at] [back at]) (range 5 -1 -1)) (map (fn [i] [turn (shown (mod i turns))]) (range 1 (inc (* times turns)))) (map (fn [at] [on at]) (range 1 8)))
            state (reduce (fn [state [signal at]] (models/observe state signal (if (number? at) (looks at) at))) models/nothing walk)]
        (is (= (looks 7) (models/expected state turn)))))))

(deftest something-new-is-likely-once-it-came-often
  ;; statements that rules lead to, or rooms behind doors: how often one is new shows on the way, not only when all is filed
  (let [state (@#'inference/asking models/nothing) new-after (fn [frames] (reduce + (map :likely (:new (@#'inference/choices state {:pieces (vec frames) :sizes (update-keys (frequencies frames) (fn [k] [:new k 0])) :places {}})))))]
    (is (< 0.5 (new-after (range 8))) "all eight were new")
    (is (< (new-after (repeat 8 0)) 0.02) "only the first was")
    (is (< (new-after (repeat 8 0)) (new-after [0 1 0 1 0 1 2 0]) (new-after (range 8))) "and some were")))
