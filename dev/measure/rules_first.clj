;; plane|hexagons|stairs|call|clashes|fits|powers|rewriting SEED STEPS [search|drop] : what if nothing is known but links to begin with, and each
;; rule about signals has to pay for itself? The places are given, so there are no guesses and no search in this.
;;
;; A rule says that two ways lead to the same place, from everywhere they go: [a b] = [] that b undoes a, [a b] = [b a]
;; that the order does not matter, [a a] = [] a cycle, [a a] = [a] one that can not be undone, [a] = [] that a moves nothing.
;; A grid is the case where all orders are the same and each signal can be undone. No coordinates, nothing is solved.
;;
;; All sets of rules are priced by the same code on the same steps. Only what a signal does the first time it is tried at a
;; place is counted: after that the place itself tells, whatever the rules are. Each of these is learned by counting:
;; `kind` whether it leads on at all, by signal, apart for whether the rules name a place, `held` whether it is that place,
;; `new` whether it is a new one if they name none or another, `which` one of the known places, all as likely.
;; `says` is what it takes to say the rules: that there is one more, how long both words are, and each signal in them.
;; `short` is the same if undoing, order, and moving nothing were known kinds of rules.
;; With `search` the rules are not given: of all that one or two signals may be the same as, those come first that look best
;; by how often they held, one after the other is taken if the price falls, and dropped again if it falls without it.
;; With `drop` a rule that follows from the others is left out before that is weighed.
;;
;; EXPECTED, written before the first run:
;; 1 plane and powers: the true grid beats links only by more than 40 nats at 256 steps, and is ahead from 64 on.
;; 2 a false rule loses against the same rules without it from 64 on, one added to the true grid by more than 20.
;; 3 all orders the same and nothing undone, which is what the core starts from for free, loses against the true grid by
;;   more than 15, and against links only in rewriting.
;; 4 stairs and call: an axis of its own for :e loses against the walking grid by what it takes to say it. In fits as well,
;;   by less than in clashes.
;; 5 that :e moves nothing never beats the walking grid alone. That :e undoes itself is within 3 of doing without it if
;;   there is one pair of ways, and pays if there are two.
;; 6 rewriting: the three true rules of two signals beat links only at 256, by less than 15. The grid that the core finds
;;   today loses against them by more than 15.
;; Written before the first run of hexagons and of the search:
;; 7 on hexagons each true rule pays when it is added to the others, in any order, by 256 steps. Today's search gets stuck there.
;; 8 taking one rule at a time finds a set as cheap as the true one or cheaper, that says the same, on plane, hexagons and
;;   powers at 256, the walking grid in the link worlds at 512, and no false rule in rewriting.
;; Written after 8 had failed on plane 1 and hexagons 1, before the first run with `drop`:
;; 9 the search gets stuck as it weighs a rule before what it makes needless is dropped. If what follows from the other rules
;;   is dropped first, it finds a set that says the same as the true one and costs no more, on plane, hexagons and powers 1
;;   and 2 at 256. Elsewhere it finds the same as without, or cheaper, and still no false rule in rewriting.
;;
;; WHAT CAME OF 9, nats found against those of the true or the walking grid:
;; plane 1 and 2, 256 steps: 62.6 and 57.2, the true grid itself. Without `drop` plane 1 got stuck at 81.0.
;; hexagons 1 and 2, 256: 92.8 against 95.3 and 98.4 against 100.9, five rules that say all of it, one less than were given.
;;   Without `drop` 115.8 and 103.4.
;; powers 1, 128, and 2, 64: 59.7 and 49.8, the true grid. More steps did not come back within 40 minutes, so that part is open.
;; call 17, 256, and stairs 16, 128: 77.9 and 71.8, the walking grid. As without.
;; clashes 3 and fits 3, 256: 88.6 against 90.1 and 93.0 against 94.2, the walking grid and that :e undoes itself. As without.
;; rewriting 1 to 3, 256: 58.9, 57.8 and 59.8 against 66.9, 67.0 and 66.6, one to three of the five rules, none that is false.
;;   As without.
(require '[clojure.string :as str] '[holon.rng :as rng] 'holon.columns.relations-test 'holon.columns.links-test 'holon.columns.algebra-test)

(defn from-test [n v] (deref (ns-resolve (symbol (str "holon.columns." n "-test")) v)))

(defn trail
  "[[from signal to] ..], places as the world has them."
  [what seed steps]
  (case what
    ("plane" "hexagons")
    (let [[moves cells] (if (= what "plane") [{:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} (for [x (range 4) y (range 4)] [x y])]
                            [{:a [1 0] :b [0 1] :c [-1 1] :d [-1 0] :e [0 -1] :f [1 -1]} (for [x (range 5) y (range 5) :when (<= 2 (+ x y) 6)] [x y])])
          [names signals] ((from-test "relations" 'walk) moves cells (count cells) steps seed)]
      (map vector names (rest signals) (rest names)))
    ("stairs" "call" "clashes" "fits")
    (let [gone (atom []) of (fn [r] (let [{:keys [go] :as w} ((from-test "links" (if (#{"fits" "clashes"} what) 'two-ways 'inside)) (keyword what) r)]
                                      (assoc w :go (fn [at a] (let [to (go at a)] (swap! gone conj [at a to]) to)))))]
      ((from-test "links" 'wander) of seed steps {:nothing nil :observe (fn [_ _ _] nil) :expected (fn [_ _] nil)})
      @gone)
    (let [{:keys [from step rules] :as world} (from-test "algebra" (symbol what)) r (rng/make-rng seed)]
      (dotimes [_ (count ((from-test "algebra" 'reached) world from any?))] (rng/sample-indices r 150 10)) ; the test draws the looks first
      (loop [at from out []] (if (= steps (count out)) out (let [rule (rules (rng/next-int! r (count rules))) to (step at rule)] (recur to (conj out [at rule to]))))))))

;; ---------------------------------------------------------------- what follows from rules

(defn shortest "Words reduced by `rules` {word shorter-or-earlier-word}." [rules]
  (fn [word]
    (loop [out [] in (seq word)]
      (if (nil? in) out
          (let [out (conj out (first in)) hit (first (filter (fn [[l _]] (let [k (- (count out) (count l))] (and (<= 0 k) (= l (subvec out k))))) rules))]
            (if hit (recur (subvec out 0 (- (count out) (count (key hit)))) (seq (concat (val hit) (next in)))) (recur out (next in))))))))

(defn completed
  "Rules that bring any two words that lead to the same place to the same word (Knuth and Bendix). Stops after so many."
  [equations order]
  (let [rank (zipmap order (range)) size (fn [w] (into [(count w)] (map rank) w)) part? (fn [l w] (some #(= l (subvec w % (+ % (count l)))) (range (inc (- (count w) (count l))))))
        pairs (fn [[l r] [m s]] (for [n (range 1 (min (count l) (count m))) :when (= (subvec l (- (count l) n)) (subvec m 0 n))] [(vec (concat r (subvec m n))) (vec (concat (subvec l 0 (- (count l) n)) s))]))]
    (loop [rules {} todo (seq equations) n 0]
      (if (or (nil? todo) (= n 2000)) rules
          (let [nf (shortest rules) [u v] (map nf (first todo))]
            (if (= u v) (recur rules (next todo) (inc n))
                (let [[l r] (if (pos? (compare (size u) (size v))) [u v] [v u]) again (filter #(part? l (key %)) rules) rules (assoc (reduce dissoc rules (map key again)) l r)]
                  (recur rules (seq (concat (next todo) (map vec again) (mapcat (fn [other] (concat (pairs [l r] other) (when (not= l (key other)) (pairs other [l r])))) rules))) (inc n)))))))))

(defn words-from
  "{word place} for the ways that were gone from a place, each as the shortest word that leads to the same. The shortest
  ones first, up to so many."
  [links signals after from]
  (loop [seen {[] from} edge [[[] from]]]
    (let [[seen edge] (reduce (fn [[seen out :as all] [word at s]]
                                (let [to (links [at s])] (if (or (nil? to) (<= 200 (count seen))) all (let [w (after word s)] (if (contains? seen w) all [(assoc seen w to) (conj out [w to])])))))
                              [seen []] (for [[word at] edge s signals] [word at s]))]
      (if (empty? edge) seen (recur seen edge)))))

(defn named-by-rules
  "Where the rules say that a signal leads that was not tried there yet: some way to the place and this signal lead to the
  same as another way that was gone."
  [tables after at s]
  (first (for [table tables [word there] table :when (= there at) :let [to (get table (after word s))] :when to] to)))

;; ---------------------------------------------------------------- prices

(defn price
  "[{part nats} at each of `marks`, how often {what came of it}]."
  [steps signals rules marks]
  (let [after (memoize (let [nf (shortest (completed rules signals))] (fn [word s] (nf (conj word s))))) p (fn [counts ctx k] (let [c (get counts ctx)] (/ (+ (double (get c k 0)) 0.5) (+ (reduce + 0.0 (vals c)) 1.0))))]
    (loop [i 0 [[from s to] & more] steps known [(ffirst steps)] links {} tried #{} counts {} nats {} came {} tables nil out []]
      (let [out (if (some #{i} marks) (conj out nats) out)]
        (cond (nil? from) [out came]
              (tried [from s]) (recur (inc i) more known links tried counts nats came tables out)
              :else
              (let [tables (when (seq rules) (or tables (mapv #(words-from links signals after %) (cons from (remove #{from} (rseq known))))))
                    said (when tables (named-by-rules tables after from s)) went? (not= from to) new? (not (some #{to} known)) held? (and went? (= said to))
                    ctx [:kind s (cond (nil? said) :silent (= said from) :stays :else :leads)]
                    asked (cond-> [[:kind ctx went?]]
                            (and went? said (not= said from)) (conj [:held [:held s] held?])
                            (and went? (not held?)) (conj [:new [:new (some? said)] new?]))
                    which (if (and went? (not held?) (not new?)) (Math/log (double (count (remove (set [from said]) known)))) 0.0)]
                (recur (inc i) more (cond-> known new? (conj to)) (cond-> links went? (assoc [from s] to)) (conj tried [from s])
                       (reduce (fn [c [_ ctx k]] (update-in c [ctx k] (fnil inc 0))) counts asked)
                       (reduce (fn [n [part ctx k]] (update n part (fnil - 0.0) (Math/log (p counts ctx k)))) (update nats :which (fnil + 0.0) which) asked)
                       (update came (cond (nil? said) :silent held? :held went? :FAILED (= said from) :stayed :else :blocked) (fnil inc 0))
                       (when-not went? tables) out)))))))

;; ---------------------------------------------------------------- rules that are found

(defn tested
  "How often a rule named the place a signal led to: [held failed blocked]. All that was tried is known, in whatever order."
  [did places [u v]]
  (let [go (fn [at word] (reduce (fn [at s] (let [to (did [at s])] (if (or (nil? to) (= to at)) (reduced nil) to))) at word))
        asked (fn [u v] (when (seq u) (for [x places :let [at (go x (pop u)) to (go x v)] :when (and at to) :let [came (did [at (peek u)])] :when came] (cond (= came to) 0 (= came at) 2 :else 1))))]
    (reduce (fn [n i] (update n i inc)) [0 0 0] (concat (asked u v) (asked v u)))))

(defn may-hold [signals]
  (let [n (count signals) pairs (for [i (range n) j (range i n)] [(signals i) (signals j)])]
    (concat (for [a signals] [[[a] []]]) (for [[a b] pairs] (distinct [[[a b] []] [[b a] []]])) (for [[a b] pairs :when (not= a b)] [[[a b] [b a]]])
            (for [a signals b signals c signals] [[[a b] [c]]]))))

(defn follows?
  "Whether a rule follows from others: its two words are brought to the same word by them."
  [signals others rule]
  (let [nf (shortest (completed (mapcat identity others) signals))] (every? (fn [[u v]] (= (nf u) (nf v))) rule)))

(defn needed
  "The rules without those that follow from the others, the dearest to say are asked first."
  [signals says kinds]
  (reduce (fn [kinds rule] (let [others (vec (remove #{rule} kinds))] (if (follows? signals others rule) others kinds))) (vec kinds) (sort-by (comp - says vector) kinds)))

(defn found
  "The rules that are left if one after the other is taken for as long as the price falls: [price rules log]."
  [cost ranked left]
  (loop [held [] best (cost []) log [] round 0]
    (let [[held' best' log] (reduce (fn [[held best log] rule] (if (some #{rule} held) [held best log] (let [with (left (conj held rule)) c (cost with)] (if (< c best) [with c (conj log [:+ (first rule) (- c best)])] [held best log])))) [held best log] ranked)
          [held' best' log] (reduce (fn [[held best log] rule] (let [without (vec (remove #{rule} held)) c (cost without)] (if (< c best) [without c (conj log [:- (first rule) (- c best)])] [held best log]))) [held' best' log] held')]
      (if (or (= held held') (= round 5)) [best' held' log] (recur held' best' log (inc round))))))

(let [[what seed steps search?] *command-line-args* steps (trail what (parse-long seed) (parse-long steps)) marks (filter #(<= % (count steps)) [16 32 64 128 256 512])
      signals (vec (sort (distinct (map second steps)))) m (Math/log (double (count signals))) r1 (fn [x] (/ (Math/round (* 10.0 (double x))) 10.0))
      undo (fn [a b] (distinct [[[a b] []] [[b a] []]])) either (fn [a b] [[[a b] [b a]]]) still (fn [a] [[[a] []]])
      ;; what is said is the one rule, what follows from it is not said again
      says (fn [kinds] (reduce + 0.0 (for [[[u v]] kinds] (+ (* (+ 3 (count u) (count v)) (Math/log 2.0)) (* m (+ (count u) (count v)))))))
      short (fn [kinds] (reduce + 0.0 (for [[[u v]] kinds] (+ (Math/log 8.0) (* m (count (if (= (sort u) (sort v)) u (concat u v))))))))
      all-orders (fn [signals] (for [i (range (count signals)) j (range (inc i) (count signals))] (either (signals i) (signals j))))
      grid [(undo :a :b) (undo :c :d) (either :a :c)] both (undo :expand :collect) three [both (undo :swap :swap) (undo :inside :inside)]
      sets (case what
             ("plane" "powers")
             (let [[a b c d] (if (= what "plane") [:a :b :c :d] [:times-x :over-x :times-y :over-y]) grid [(undo a b) (undo c d) (either a c)]]
               [["links only" []] ["a and b undone" [(undo a b)]] ["c and d undone" [(undo c d)]] ["both undone" [(undo a b) (undo c d)]] ["TRUE grid" grid]
                ["grid, false a a = nothing" (conj grid (undo a a))] ["false pairs" [(undo a c) (undo b d) (either a b)]] ["false, a moves nothing" [(undo c d) (still a)]] ["all orders the same" (all-orders signals)]])
             "hexagons"
             (let [ad (undo :a :d) be (undo :b :e) cf (undo :c :f) turn (either :a :b) third [[[:a :c] [:b]]]]
               [["links only" []] ["b e" [be]] ["b e, c f" [be cf]] ["b e, c f, a d" [be cf ad]] ["b e, c f, a d, order" [be cf ad turn]] ["TRUE grid" [be cf ad turn third]] ["TRUE but order" [be cf ad third]] ["TRUE but a d" [be cf turn third]]
                ["as found today" [be cf (undo :a :b) (undo :c :d)]] ["all orders the same" (all-orders signals)]])
             "rewriting"
             [["links only" []] ["collect undoes expand" [both]] ["TRUE three" three] ["TRUE four, swap inside" (conj three (either :swap :inside))]
              ["TRUE five, expand swap" (conj three (either :swap :inside) [[[:expand :swap] [:inside :expand]]])] ["false, swap expand = expand swap" (conj three (either :swap :expand))]
              ["grid as found today" (cons both (remove #(= % (either :collect :expand)) (all-orders signals)))] ["all orders the same" (all-orders signals)]]
             [["links only" []] ["walking grid" grid] ["grid, e undoes itself" (conj grid (undo :e :e))] ["grid, axis for e" (conj grid (either :a :e) (either :c :e))]
              ["grid, axis, e undoes itself" (conj grid (either :a :e) (either :c :e) (undo :e :e))] ["grid, e moves nothing" (conj grid (still :e))] ["all orders the same" (all-orders signals)]])]
  (if search?
    (doseq [n marks :when (<= 64 n)]
      (let [t0 (System/nanoTime) steps (vec (take n steps)) did (into {} (map (fn [[a s b]] [[a s] b])) (rseq steps)) places (distinct (mapcat (fn [[a _ b]] [a b]) steps)) k (Math/log (double (count places)))
            looks-like (fn [rule] (let [[h f] (tested did places (first rule)) kt (fn [n] (reduce + 0.0 (map #(Math/log (+ 0.5 %)) (range n))))] (- (* h k) (says [rule]) (- (reduce + 0.0 (map #(Math/log (+ 1.0 %)) (range (+ h f)))) (kt h) (kt f)))))
            ranked (map first (filter (comp pos? second) (sort-by (comp - second) (map (juxt identity looks-like) (may-hold signals)))))
            asked (atom 0) cost (memoize (fn [kinds] (swap! asked inc) (+ (says kinds) (reduce + 0.0 (vals (last (first (price steps signals (mapcat identity kinds) [n]))))))))
            [best held log] (found cost ranked (if (= search? "drop") (memoize #(needed signals says %)) identity)) true-set (or (first (filter #(#{"TRUE grid" "walking grid"} (first %)) sets)) (last (filter #(str/starts-with? (first %) "TRUE") sets)))]
        (println (str/upper-case search?) what seed n "| links only" (r1 (cost [])) "found" (r1 best) "|" (first true-set) (r1 (cost (second true-set))) "| found" (map first held) "| of" (count ranked) "that look good," @asked "prices," (quot (- (System/nanoTime) t0) 1000000) "ms")
        (println "   " (if (every? #(follows? signals held %) (second true-set)) "says all of it," "does not say all of it,") (if (every? #(follows? signals (second true-set) %) held) "nothing else" "and something else"))
        (println "   " (map (fn [[sign rule by]] [sign rule (r1 by)]) log)) (flush)))
  (do (println "RULES" what seed (count steps) "steps, places" (count (distinct (mapcat (fn [[a _ b]] [a b]) steps))) "| nats with what the rules take to say, at" marks)
  (doseq [[label kinds] sets]
    (let [t0 (System/nanoTime) [nats came] (price steps signals (mapcat identity kinds) marks) end (last nats) all (fn [n] (reduce + 0.0 (vals n)))]
      (println " " (format "%-34s" label) (str/join " " (map #(format "%6.1f" (+ (says kinds) (all %))) nats)) "| says" (r1 (says kinds)) "short" (r1 (short kinds)) "then" (r1 (+ (short kinds) (all end)))
               "|" (into (sorted-map) (update-vals end r1)) (into (sorted-map) came) (quot (- (System/nanoTime) t0) 1000000) "ms")
      (flush))))))
