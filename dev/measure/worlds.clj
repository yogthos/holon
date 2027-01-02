;; The worlds that maps.clj, searches.clj and proposals.clj go through, loaded by each.
;;
;; stairs|call|clashes|fits|doors are those of links_test, powers|rewriting|clear|turn those of algebra_test. In
;; line|plane|hexagons|cube each place has a look of its own, in ring|squares|row|degree|room some have the same. rooms are
;; five that share looks, a visit of 30 steps to one after the other. In slip-... one signal in ten does nothing.
;;
;; crossed|inverse: two frames in which the same signals relate differently, joined by :e. In the first room :a undoes :b, in
;; the second it undoes :c. In the second algebra y is 1/x, so that times y undoes times x. uncrossed is the same walk with
;; both rooms alike
(require '[clojure.string :as str] '[holon.columns.frame-topology :as topology] '[holon.columns.frame-api :as f] '[holon.columns.rule-proposals :as proposals] '[holon.columns.ruled :as ruled] '[holon.rng :as rng] 'holon.columns.links-test 'holon.columns.algebra-test)

(def all-worlds ["stairs" "call" "clashes" "fits" "doors" "powers" "rewriting" "clear" "turn" "line" "plane" "hexagons" "cube" "ring" "squares" "row" "degree" "room" "rooms" "crossed" "uncrossed" "inverse"])

(defn from-test [n v] (deref (ns-resolve (symbol (str "holon.columns." n "-test")) v)))
(defn core-var "Where a name of the core is, whichever of its namespaces has it." [v]
  (or (some #(get (ns-interns (the-ns (symbol (str "holon.columns.frame-" %)))) v) '[memory inference filing generative]) (throw (ex-info "The core has no such name" {:name v}))))
(defn core [v] (deref (core-var v)))
(defn round [x] (/ (Math/round (* 10.0 (double x))) 10.0))

(def walking {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})
(def crossed {:a [0 1] :c [0 -1] :b [1 0] :d [-1 0]})
(def six-ways {:a [1 0] :b [0 1] :c [-1 1] :d [-1 0] :e [0 -1] :f [1 -1]})
(def solid {:a [1 0 0] :b [0 1 0] :c [0 0 1] :d [-1 0 0] :e [0 -1 0] :f [0 0 -1]})
(def two [[:a :b] [:c :d]])
(def three [[:a :d] [:b :e] [:c :f]])
(def xy [[:over-x :times-x] [:over-y :times-y]])
(defn cells [w h] (set (for [x (range w) y (range h)] [x y])))
(defn within [cells moves] (fn [at signal] (let [to (mapv + at (moves signal))] (if (cells to) to at))))
(defn slipping [r go] (fn [at signal] (if (< (rng/next-double! r) 0.1) at (go at signal))))
(def pattern (memoize (fn [seen] (vec (sort (rng/sample-indices (rng/make-rng (hash seen)) 150 10))))))

(defn stepped
  "A walk by random signals, [[signal place sensed] ..]. Each place has a look of its own unless `see` says that some
  have the same. `relations` are what leads back, none if there is no grid."
  [{:keys [from signals go see relations] :or {see identity}} r steps]
  {:relations relations
   :walk (loop [at from walk [[nil from (pattern (see from))]]]
           (if (= steps (dec (count walk))) walk (let [signal (nth signals (rng/next-int! r (count signals))) to (go at signal)] (recur to (conj walk [signal to (pattern (see to))])))))})

(defn wandered
  "A walk as `wander` in links_test takes it. `slips?` if one signal in ten does nothing."
  [of slips? seed steps]
  (let [log (atom []) at (atom nil) engine {:nothing nil :observe (fn [_ signal sensed] (swap! log conj [signal @at sensed]) nil) :expected (constantly nil)}
        world (fn [r] (let [{:keys [start go] :as world} (of r) go (if slips? (slipping r go) go)] (reset! at start) (assoc world :go (fn [from action] (reset! at (go from action))))))
        {:keys [names]} ((from-test "links" 'wander) world seed steps engine)]
    {:walk (mapv (fn [[signal at sensed]] [signal (if (map? at) (:at at) at) sensed]) @log) :relations [[(names :a) (names :b)] [(names :c) (names :d)]]}))

(defn joined
  "Two frames, [cells how the signals move there where :e leads to the other] each."
  [& frames]
  (fn [[id at] signal]
    (let [[cells moves door] (nth frames id)]
      (if (= signal :e) (if (= at door) [(- 1 id) (peek (nth frames (- 1 id)))] [id at]) [id ((within cells moves) at signal)]))))

(defn one-after-the-other
  "A visit of so many steps to one of the places' looks, {place look}, after the other, in random order."
  [rooms visit r steps]
  (let [places (vec (sort (keys (first rooms)))) order (mapcat (fn [_] (sort-by (fn [_] (rng/next-double! r)) (range (count rooms)))) (range))]
    {:relations two :walk (vec (take (inc steps) (mapcat (fn [id] (let [room (nth rooms id)] (map (fn [[signal at sensed]] [signal [id at] sensed]) (:walk (stepped {:from (nth places (rng/next-int! r (count places))) :signals [:a :b :c :d] :go (within (set places) walking) :see room} r visit))))) order)))}))

(defn part "The part of the world that a place is in." [world at] (if (and (#{"stairs" "call" "clashes" "fits" "crossed" "uncrossed" "inverse"} (str/replace world "slip-" "")) (vector? at)) (first at) :all))

(defn walk-of
  "A walk through a world, `:walk` [[signal place sensed] ..], and what leads back there, `:relations`, or in some parts
  of it, `:others` {part relations}."
  [world seed steps]
  (let [r (rng/make-rng seed) slips? (str/starts-with? world "slip-") name (if slips? (subs world 5) world) maybe (fn [of] (if slips? (update of :go #(slipping r %)) of)) square (cells 3 3)
        algebra (fn [of] (let [{:keys [from step rules]} of] {:from from :signals rules :go step}))
        own (fn [of] (stepped (maybe of) r steps)) plain (fn [places moves relations] (own {:from (first (sort places)) :signals (vec (sort (keys moves))) :go (within (set places) moves) :relations relations}))
        with-looks (fn [places many] (into {} (for [at (sort places)] [at (rng/next-int! r many)])))]
    (case name
      ("stairs" "call") (wandered (partial (from-test "links" 'inside) (keyword name)) slips? seed steps)
      ("clashes" "fits") (wandered (partial (from-test "links" 'two-ways) (keyword name)) slips? seed steps)
      "doors" (wandered (from-test "links" 'doors) slips? seed steps)
      "powers" (own (assoc (algebra (from-test "algebra" 'powers)) :relations xy))
      "rewriting" (own (algebra (from-test "algebra" 'rewriting)))
      ("clear" "turn") (own (assoc (algebra ((from-test "algebra" 'one-more) (keyword name))) :relations xy))
      "line" (plain (map vector (range 6)) {:a [1] :b [-1]} [[:a :b]])
      "plane" (plain (cells 4 4) walking two)
      "hexagons" (plain (for [[x y] (cells 5 5) :when (<= 2 (+ x y) 6)] [x y]) six-ways (conj three [:a :c :e]))
      "cube" (plain (for [x (range 3) y (range 3) z (range 3)] [x y z]) solid three)
      "ring" (own {:from 0 :signals [:on :back] :see [:a :b :a :c] :go (fn [at signal] (mod (+ at (case signal :on 1 :back 3)) 4)) :relations [[:back :on]]})
      "squares" (own {:from 1 :signals [:next :double] :see #(mod (* % %) 5) :go (fn [x signal] (mod (case signal :next (inc x) :double (* 2 x)) 5))})
      "row" (own {:from [0] :signals [:on :back] :see (comp [:a :b :a :c :a :d :a :e] first) :go (within (set (map vector (range 8))) {:on [1] :back [-1]}) :relations [[:back :on]]})
      "degree" (own {:from [0 0] :signals [:a :b :c :d] :see (partial apply +) :go (within square walking) :relations two})
      "room" (own {:from [0 0] :signals [:a :b :c :d] :see (with-looks (cells 4 3) 5) :go (within (cells 4 3) walking) :relations two})
      "rooms" (one-after-the-other (vec (repeatedly 5 #(with-looks square 20))) 30 r steps)
      ("crossed" "uncrossed") (cond-> (own {:from [0 [0 0]] :signals [:a :b :c :d :e] :go (joined [square walking [1 1]] [square (if (= name "crossed") crossed walking) [1 1]]) :relations two})
                                (= name "crossed") (assoc :others {1 [[:a :c] [:b :d]]}))
      "inverse" (assoc (own {:from [0 [2 1]] :signals [:a :b :c :d :e] :go (joined [(cells 4 4) walking [0 0]] [(set (map vector (range -3 4))) {:a [1] :b [-1] :c [-1] :d [1]} [0]]) :relations two}) :others {1 [[:a :b] [:c :d] [:a :c]]}))))

(defn in-visits
  "The walk as visits of so many steps: the agent finds itself where it is, but is not told how that lies to where it was."
  [walk visit]
  (vec (map-indexed (fn [i [signal at sensed]] [(when-not (zero? (mod i (inc visit))) signal) at sensed]) walk)))

(defn true-rules "The rules of a part of a world: which words lead back there, and that no order matters. None if there is no grid." [{:keys [relations others]} part]
  (let [words (get others part relations)] (if (seq words) (ruled/in-any-order (distinct (flatten words)) words) ruled/links-only)))
(defn words "What the rules of a frame say, as the words that lead back." [known] (:back (topology/says known)))
