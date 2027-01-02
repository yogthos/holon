(ns holon.columns.grid-compiler
  "Coordinates for the places of a frame, as far as its rules allow for them.

  Where the order of signals never matters, and all that is said of them besides is
  said of such as can be undone, a word leads as far as the sum of its signals does.
  The places are points of a grid then, and a cycle is where that begins again. Where a
  word leads takes a few sums, and no rule has to be used. No other coordinates are
  known, and no distance but how often a signal is gone. How far one more signal leads
  may go by what its place shows, `:by-look` {signal {how-far looks}}.

  That is a quicker way to what the rules say and says nothing of its own. It is made
  out of the rules of a frame by `compile-grid`, and nothing is kept here: the topology
  of the frame has it (`frame-topology`), and has it made again once the rules change."
  (:require [holon.columns.frame-rules :as rules]))

;; ----------------------------------------------------------- whole-number grids

(defn- times-in "How often a number is in another one, so that what is left is not less than 0." [n many] (quot (- (long n) (long (mod (long n) (long many)))) (long many)))
(defn- less [row times other] (mapv #(- (long %1) (* (long times) (long %2))) row other))

(defn- solved
  "Whole-number rows in the one form that says the same as they do: {column row}.
  A row is called by the last column where it has something, that is more than 0
  there, and all others have less than that there and not less than 0."
  [rows n]
  (loop [col (dec (long n)) rows rows own {}]
    (if (neg? col) own
      (let [there #(long (nth % col)) {with false without true} (group-by (comp zero? there) rows)]
        (if (empty? with) (recur (dec col) without own)
          (let [[least & others] (sort-by #(abs (there %)) with)]
            (if (seq others)
              (recur col (concat [least] (map #(less % (quot (there %) (there least)) least) others) without) own) ; as Euclid does
              (let [least (if (neg? (there least)) (mapv - least) least)] (recur (dec col) without (assoc (update-vals own #(less % (times-in (there %) (there least)) least)) col least))))))))))

(defn- laid-out
  "How far each signal leads, if what these rows count of them leads back:
  `:moves` {signal coordinates}, and `:modulo` where that begins again, [[axis after
  how many row] ..]. The first signals are the axes. One that leads nowhere is left
  out."
  [signals rows]
  (let [n (count signals) own (solved rows n) tied? #(= 1 (get-in own [% %])) axes (vec (remove tied? (range n))) on-axes (fn [row] (mapv row axes))
        moves (into {} (keep (fn [i] (let [move (if (tied? i) (mapv - (on-axes (own i))) (mapv #(if (= i %) 1 0) axes))] (when-not (every? zero? move) [(nth signals i) move])))) (range n))]
    (if (empty? moves) {} {:moves moves :modulo (vec (for [k (range (dec (count axes)) -1 -1) :let [i (axes k) row (own i)] :when row] [k (row i) (on-axes row)]))})))

(defn within "Coordinates as a place has them, where a cycle leads back." [{:keys [modulo]} at]
  (if (empty? modulo)
    at
    (reduce (fn [at [k many row]] (let [times (long (times-in (nth at k) many))] (if (zero? times) at (less at times row)))) at modulo)))

(defn origin "The place where a grid begins." [{:keys [moves]}] (mapv (constantly 0) (some-> (first moves) val)))
(defn step
  "Where a signal leads from a place on a grid, nil if it is not on it. If that goes by which of
  some `looks` the place shows it is nil where no rule tells, and `:unknown` if these do not."
  ([{:keys [moves modulo by-look] :as grid} at signal]
   (if by-look
     (step grid at signal nil)
     (when-let [far (get moves signal)]
       (let [to (case (count at)
                  2 [(+ (long (nth at 0)) (long (nth far 0))) (+ (long (nth at 1)) (long (nth far 1)))]
                  1 [(+ (long (nth at 0)) (long (nth far 0)))]
                  (mapv + at far))]
         (if (empty? modulo) to (within grid to))))))
  ([{:keys [moves modulo by-look] :as grid} at signal looks]
   (if-let [by (when by-look (get by-look signal))]
     (if (and (set? looks) (== 1 (count looks)))
       (let [lk (first looks)]
         (when-let [far (reduce-kv (fn [_ far guard] (if (contains? guard lk) (reduced far) nil)) nil by)]
           (let [to (case (count at)
                      2 [(+ (long (nth at 0)) (long (nth far 0))) (+ (long (nth at 1)) (long (nth far 1)))]
                      1 [(+ (long (nth at 0)) (long (nth far 0)))]
                      (mapv + at far))]
             (if (empty? modulo) to (within grid to)))))
       (let [[far & others] (distinct (map (fn [look] (some (fn [[far guard]] (when (contains? guard look) far)) by)) looks))]
         (cond (or others (empty? looks)) :unknown
               far (if (empty? modulo) (mapv + at far) (within grid (mapv + at far))))))
     (when-let [far (get moves signal)]
       (let [to (case (count at)
                  2 [(+ (long (nth at 0)) (long (nth far 0))) (+ (long (nth at 1)) (long (nth far 1)))]
                  1 [(+ (long (nth at 0)) (long (nth far 0)))]
                  (mapv + at far))]
         (if (empty? modulo) to (within grid to)))))))

;; ------------------------------------------------------- which rules allow for one

(defn- pairs-of "The two words of each rule." [rules] (map (juxt :left :right) rules))

(defn- commuting
  "Which of some signals lead to the same place in either order, #{#{a b} ..}, and
  which can be undone. If one does so with all others of a rule, then with the one
  that is left as well, as the others can be undone. Those of a word can that leads back
  wherever in it one begins, and where no order matters also those of one that leads as
  far as others that can: what undoes these undoes it."
  [signals pairs]
  (let [loops (into #{} (keep (fn [[u v]] (cond (empty? v) u (empty? u) v))) pairs)
        sides (concat pairs (map (fn [[u v]] [v u]) pairs)) both? (fn [known a b] (contains? known (hash-set a b)))
        units (fn [known undone] (into undone (mapcat (fn [[u v]] (when (and (every? undone v) (or (every? (fn [a] (every? #(both? known a %) u)) u) (every? loops (map #(rules/turned u %) (range (count u)))))) u))) sides))]
    (loop [known (into #{} (concat (map hash-set signals) (keep (fn [[u v]] (when (and (= 2 (count u) (count v)) (= v (rules/turned u 1))) (set u))) pairs))) undone #{}]
      (let [also (units known undone)
            more (into known (for [[u v] sides i (range (count u)) :let [beside (concat (subvec u 0 i) (subvec u (inc i)))] :when (and (every? also beside) (or (seq v) (also (nth u i))))
                                   signal signals :when (every? #(both? known signal %) (concat beside v))] (hash-set signal (nth u i))))]
        (if (and (= more known) (= also undone)) {:known known :undone undone} (recur more also))))))

(defn- counted "How much more often each signal is in the first of two words." [signals [u v]] (let [here (frequencies u) there (frequencies v)] (mapv #(- (long (here % 0)) (long (there % 0))) signals)))

(defn- signals-of [words] (vec (sort rules/by-name (distinct (apply concat words)))))

(defn apart
  "Whether two words can not lead to one place, whatever else follows from some rules, as a function of them: each time that a rule
  is used signals come and go as often as it says, and no number of times makes the one word out of the other. If that may be it is
  false, though they may be two all the same."
  [rules]
  (let [pairs (pairs-of rules) signals (signals-of (mapcat identity pairs)) n (count signals) own (solved (map (partial counted signals) pairs) n) known (set signals)]
    (fn [u v]
      (if (not-every? known (concat u v)) (not= (frequencies u) (frequencies v))
          (loop [col (dec n) row (counted signals [u v])]
            (if (neg? col) false
                (let [here (long (nth row col)) by (get own col) each (if by (long (nth by col)) 1)]
                  (cond (zero? here) (recur (dec col) row) (or (nil? by) (not (zero? (rem here each)))) true :else (recur (dec col) (less row (quot here each) by))))))))))

(defn- as-shown
  "The grid with those signals that lead on it as their place shows, if that is all that some
  rules say which hold with some looks only: each of one such signal, that it leads as far as others
  do, after which come only those that can be undone. nil if they say more. What holds on it
  anyway says nothing."
  [{:keys [moves] :as grid} undone guarded]
  (when (seq moves)
    (let [on? (fn [signal] (or (contains? moves signal) (contains? undone signal))) far (fn [word] (reduce (fn [at signal] (mapv + at (get moves signal (origin grid)))) (origin grid) word))
          no-news? (fn [{:keys [left right]}] (and (every? on? left) (every? on? right) (= (within grid (far left)) (within grid (far right)))))
          told (for [{:keys [guard left right]} (remove no-news? guarded)] (some (fn [[[signal & more] v]] (when (and signal (not (on? signal)) (every? undone more) (every? on? v)) [signal (within grid (mapv - (far v) (far more))) guard])) [[left right] [right left]]))]
      (when (every? some? told)
        (let [by-look (reduce (fn [by [signal far guard]] (update-in by [signal far] (fnil into #{}) guard)) {} told)]
          (when (every? (fn [by] (apply distinct? (mapcat val by))) (vals by-look)) (cond-> grid (seq by-look) (assoc :by-look by-look))))))))

(defn- with-grid
  "A part of the rules, signals that they tie to each other. If the order of these
  never matters, and more than that is said only of those that can be undone, they
  make up a `:grid`: then no two ways become one that the sum of their signals tells
  apart. That some order does not matter may be told `besides`, as [[a b] [b a]]. Rules that
  hold with some looks only may tell where others lead on it (`as-shown`)."
  [{:keys [rules] :as part} & [besides]]
  (let [{free true guarded false} (group-by rules/everywhere? rules) pairs (into (vec (pairs-of free)) besides) signals (signals-of (mapcat identity pairs)) {:keys [known undone]} (commuting signals pairs) n (count signals)
        grid (when (and (= (count known) (quot (* n (inc n)) 2)) (every? undone (mapcat (partial apply concat) (remove (fn [[u v]] (= (frequencies u) (frequencies v))) pairs)))) (laid-out signals (map (partial counted signals) pairs)))
        grid (if (and grid (seq guarded)) (as-shown grid undone guarded) grid)]
    (cond-> part grid (assoc :grid grid))))

(defn- as-it-follows
  "A part of the rules with the grid that it has if no order matters by what follows from
  them, though they do not say so: a and c lead where b does, whichever comes first."
  [followed {:keys [rules grid] :as part}]
  (let [signals (signals-of (mapcat identity (pairs-of (filter rules/everywhere? rules)))) where (fn [word] (:out (rules/further followed [] word 1000))) orders (for [[a & more] (take-while seq (iterate rest signals)) b more] [[a b] [b a]])]
    (if (or grid (not-every? (fn [[u v]] (= (where u) (where v))) orders)) part (with-grid part orders))))

(defn compile-grid
  "What the rules of a frame make of it, as far as the budget goes: the `:modules`,
  {signal {:signals :rules :from :grid}}, each with a grid if its signals have
  coordinates, which ones are `:settled` by that, and for all others the `:normal-forms`,
  the rules with what follows from them. That is `:complete?` if nothing more follows.
  It is of this `:version` of the rules, and rests on those that its `:proof` tells.
  Modules of `before` whose rules are the same still are taken as they are. A signal of
  which nothing is told but what follows without it is in no module, and does not keep
  the others from having coordinates."
  [{:keys [parts version] :as rules} budget & [before]]
  (let [known (into {} (map (juxt :rules identity)) (vals (:modules before))) made (into {} (map (fn [{:keys [rules] :as part}] [rules (or (known rules) (with-grid part))])) (distinct (vals parts)))
        on-grids (fn [modules] (into #{} (keep (fn [[signal {:keys [grid]}]] (when grid signal))) modules)) said (update-vals parts (comp made :rules)) followed (rules/completed rules budget {:settled (on-grids said)})
        modules (update-vals said (comp (into {} (map (juxt :rules (partial as-it-follows followed))) (distinct (vals said))) :rules)) settled (on-grids modules)]
    (if (< (count (:parts followed)) (count parts)) (recur followed budget [before])
        {:version version :modules modules :settled settled :normal-forms followed :complete? (rules/decided? followed (keys parts) {:settled settled}) :proof {:from (into #{} (mapcat :provenance) (:rules rules))}})))

;; ------------------------------------------------------------ words on a grid

;; A word that is worked on has the signals that are on a grid as runs, [::run signals how far] each. Two runs are the same if they lead as far

(defn run "Signals on a grid that lead so far, whichever and in whatever order." [signals at] [::run signals at])
(defn run? [x] (and (vector? x) (= ::run (first x))))

(defn jump
  "The word one comes to from a simple one, `out`, by a signal or run that is on a
  grid, and which rules that rests on: [word from open?]. nil if it is on none. `shows` tells
  which looks a place may have. If it goes by that how far the signal leads, and no rule
  tells or it is not known, it is said as it is, and then it is `open?`."
  [modules shows out x]
  (let [{:keys [grid signals from]} (get modules (if (run? x) (first (second x)) x))]
    (when grid
      (let [more? (and (run? (peek out)) (= signals (second (peek out)))) at (if more? (peek (peek out)) (origin grid)) by-look? (contains? (:by-look grid) x)
            to (if (run? x) (within grid (mapv + at (peek x))) (step grid at x (when (and by-look? shows) (shows out)))) before (if more? (pop out) out)]
        (if (and by-look? (not (vector? to))) [(conj out x) #{} (= :unknown to)]
            (let [to (or to at)] [(if (every? zero? to) before (conj before (run signals to))) from false]))))))

(defn way-to
  "The simplest word that leads as far as a run, nil if that takes more than the budget."
  [{:keys [grid signals]} at budget]
  (loop [[[here word] & more] [[(origin grid) []]] next [] seen #{(origin grid)} left (long budget)]
    (cond (nil? here) (when (seq next) (recur next [] seen left))
          (= at here) word
          (neg? left) nil
          :else (let [on (reduce (fn [on signal] (let [to (step grid here signal)] (if (or (not (vector? to)) (seen to) (some #(= to (first %)) on)) on (conj on [to (conj word signal)])))) [] signals)] (recur more (into next on) (into seen (map first) on) (dec left))))))

(defn straight
  "A word that leads as far on a grid as some coordinates, along one axis after the
  other, nil if there is none: some signals can not be undone."
  [undone {:keys [moves]} at]
  (let [along (fn [k] (let [unit (mapv #(if (= k %) 1 0) (range (count at)))] (first (sort rules/by-name (keep (fn [[signal move]] (when (= unit move) signal)) moves)))))]
    (reduce (fn [word [k far]] (let [signal (along k) one (if (neg? (long far)) (undone signal) [signal])] (cond (zero? (long far)) word one (into word cat (repeat (abs (long far)) one)) :else (reduced nil)))) [] (map-indexed vector at))))

;; ----------------------------------------------------- the rules that make up a grid

(defn- orders
  "The pairs whose order has to be said if two words each lead to the same place, `pairs`,
  and no order is to matter: those that do not follow from what was said before."
  [signals pairs]
  (loop [said []]
    (let [{:keys [known]} (commuting signals (into (vec pairs) (map (fn [[a b]] [[a b] [b a]])) said)) next (first (for [[a & more] (take-while seq (iterate rest signals)) b more :when (not (contains? known (hash-set a b)))] [a b]))]
      (if next (recur (conj said next)) said))))

(defn in-any-order "The rules of a frame where these words lead back and no order matters." [words]
  (let [back (vec (mapcat rules/back words))] (into back (map (partial apply rules/either)) (orders (signals-of words) (pairs-of back)))))

(defn- some-of "All ways to take so many of some, each as often as one likes." [signals many]
  (if (zero? (long many)) [[]] (for [[signal :as left] (take-while seq (iterate rest signals)) others (some-of left (dec (long many)))] (into [signal] others))))

(def ^:private enough "How many words are tried to find the shortest ones that say what holds on a grid." 20000)

(defn- as-pair "What a row says as two words that lead to the same place, the simpler one last." [signals row]
  (let [word (fn [sign] (into [] cat (map (fn [signal n] (repeat (max 0 (* (long sign) (long n))) signal)) signals row)))] (vec (sort #(rules/simpler %2 %1) [(word 1) (word -1)]))))

(defn- shortest
  "What leads back on a grid in as few and as short words as can be, `:back`: each word that
  does, unless that follows from those before. Which rules led to the grid does not
  matter then, it always takes as much to say. If these are not all among as many words as are tried at most, what is
  missing is said by two words that lead to the `:same` place, one for each row of the grid. That does not go by the rules either."
  [signals rows grid & [budget]]
  (let [n (count signals) all (solved rows n) back? (fn [word] (every? zero? (reduce #(or (step grid %1 %2) %1) (origin grid) word))) row (fn [[u v]] (counted signals [u v]))
        more (fn [[_ rows so-far :as found] kind say pair] (let [with (conj rows (row pair)) now (solved with n)] (if (= now so-far) found [(update (first found) kind (fnil conj []) say) with now])))
        short (loop [[word & others] (when (seq all) (take (or budget enough) (mapcat #(some-of signals %) (rest (range))))) found [{:back []} [] {}]]
                (if (or (nil? word) (= all (peek found))) found (recur others (if (back? word) (more found :back word [word []]) found))))]
    (first (reduce (fn [found by] (let [[u v :as pair] (as-pair signals by)] (if (empty? v) (more found :back u pair) (more found :same pair pair)))) short (when (not= all (peek short)) (map val (sort-by key all)))))))

(defn- in-few
  "The shortest two words that say how far a signal leads that does so by what its place shows, the simpler one last. If they are not
  among as many as are tried at most it is said as the simplest one of the `rules` does that tell it."
  [{:keys [moves] :as grid} signal far looks rules & [budget]]
  (let [signals (sort rules/by-name (keys moves)) to (fn [at word] (reduce #(within grid (mapv + %1 (moves %2))) at word)) ordered (fn [words] (vec (sort #(rules/simpler %2 %1) words)))]
    (or (first (for [[more v] (take (or budget enough) (for [size (range) after (range (inc size)) more (some-of signals after) v (some-of signals (- size after))] [more v])) :when (= (to (within grid far) more) (to (origin grid) v))]
                 (ordered [(into [signal] more) v])))
        (first (sort (fn [[u v] [u' v']] (rules/simpler (into u v) (into u' v'))) (for [{:keys [guard left right]} rules :when (and (not= :all guard) (some looks guard) (some #{signal} (concat left right)))] (ordered [(vec left) (vec right)])))))))

(defn- in-short [signals rows grid] (let [axes (count (origin grid))] (assoc (shortest signals rows grid) :either (quot (* axes (dec axes)) 2))))

(defn said
  "What has to be said of a module, as short as can be: the words that lead back,
  `:back`, and for how many pairs of signals it has to be said that their order does not
  matter, `:either`. On a grid that is one for each two axes, the others
  follow. If signals lead on it as their place shows, that is said for all looks with which they
  lead as far, `:guarded` [left right looks]. Without a grid it is told besides which words lead
  back in one order only, `:round`, and which others lead to the `:same` place (`rules/said`).
  `known` is what follows from all rules of the frame."
  [{:keys [signals rules grid]} known]
  (if grid (let [{:keys [by-look]} grid signals (vec (remove (set (keys by-look)) signals)) pairs (pairs-of (filter rules/everywhere? rules))]
             (cond-> (in-short signals (map (partial counted signals) pairs) grid)
               by-look (assoc :guarded (vec (for [[signal by] (sort-by key rules/by-name by-look) [far looks] (sort by)] (conj (in-few grid signal far looks rules) looks))))))
      (-> (rules/said known rules signals 20000) (update :back vec) (update :either count))))

(defn grid-of "How far each signal leads if these words lead back and no order matters." [words] (let [signals (signals-of words)] (laid-out signals (map #(counted signals [% []]) words))))
(defn said-of "What has to be said if these words lead back and no order matters." [words] (let [signals (signals-of words)] (in-short signals (map #(counted signals [% []]) words) (grid-of words))))
