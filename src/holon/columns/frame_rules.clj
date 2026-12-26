(ns holon.columns.frame-rules
  "The rules of a frame: which ways lead to the same place. A way is a word, its
  signals one after the other. A rule says that two words lead to the same place
  from everywhere in its frame where both can be gone:

    {:frame-id 3 :guard :all :left [:a :b] :right [] :provenance #{:b-undoes-a}}

  The empty word is to stay. So [:a :b] = [] says that b undoes a, [:a :c] = [:c :a]
  that the order does not matter, [:a :a :a] = [] that this is a cycle, and [:c :c]
  = [:c] is said of what can not be undone. Signals are names and nothing else. One
  that changed nothing was no step, so a wall is against no rule. A `:guard` is the
  looks of the places where the rule holds, or `:all`.

  What follows from the rules is told here, and what it takes to say them (`price`).
  Which of them hold is not: that takes all that was sensed.

  Each rule makes the simpler one of its words out of the other. Where two can be
  used on a word, what comes of that is a rule as well if it is not the same (Knuth
  and Bendix). That may never end, so each question has a `budget`: each signal that
  is read takes one of it, also those on the way to where something has to be shown, and
  what it does not reach is `:unknown`. Where no order matters, and all that is said of
  signals but that can be undone, there is no need for that. There a word leads as far
  as the sum of its signals does, and that is the grid of the frame (`grid`). No other
  coordinates are known.

  A ruleset is a value. A change makes the next `:version` and looks only at what it
  touches. All that follows knows by `:from` which rules it rests on, by what they
  have as their `:provenance`, and goes with them."
  (:require [clojure.set :as set]
            [holon.free-energy :as fe]))

;; -------------------------------------------------------------------- words

(defn by-name
  "Compares signals of any kind, always the same way."
  [a b]
  (let [kind (fn [x] (cond (number? x) 0 (string? x) 1 (keyword? x) 2 (symbol? x) 3 :else 4))] (cond (not= (kind a) (kind b)) (compare (kind a) (kind b)) (= 4 (kind a)) (compare (pr-str a) (pr-str b)) :else (compare a b))))

(defn- simpler
  "Compares two words. The shorter one is the simpler one, then that which comes first by name."
  [u v]
  (if (= (count u) (count v)) (or (first (remove zero? (map by-name u v))) 0) (compare (count u) (count v))))

(defn- turned "A word that leads back, begun later in it." [word i] (into (subvec word i) (subvec word 0 i)))

;; -------------------------------------------------------------------- grids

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

(defn within "Coordinates as a place has them, where a cycle leads back." [{:keys [modulo]} at] (reduce (fn [at [k many row]] (let [times (long (times-in (nth at k) many))] (if (zero? times) at (less at times row)))) at modulo))

(defn origin "The place where a grid begins." [{:keys [moves]}] (mapv (constantly 0) (some-> (first moves) val)))
(defn step "Where a signal leads from a place on a grid, nil if it is not on it." [{:keys [moves] :as grid} at signal] (when-let [move (get moves signal)] (within grid (mapv + at move))))

;; ------------------------------------------------------- signals that belong together

(defn- unguarded? [rule] (= :all (:guard rule)))
(defn- pairs-of "The two words of each rule." [rules] (map (juxt :left :right) rules))

(defn- commuting
  "Which of some signals lead to the same place in either order, #{#{a b} ..}, and
  which can be undone. If one does so with all others of a rule, then with the one
  that is left as well, as the others can be undone."
  [signals pairs]
  (let [loops (into #{} (keep (fn [[u v]] (cond (empty? v) u (empty? u) v))) pairs)
        sides (concat pairs (map (fn [[u v]] [v u]) pairs)) both? (fn [known a b] (contains? known (hash-set a b)))
        units (fn [known] (into #{} (mapcat (fn [word] (when (or (every? loops (map #(turned word %) (range (count word)))) (every? (fn [a] (every? #(both? known a %) word)) word)) word))) loops))]
    (loop [known (into #{} (concat (map hash-set signals) (keep (fn [[u v]] (when (and (= 2 (count u) (count v)) (= v (turned u 1))) (set u))) pairs)))]
      (let [undone (units known)
            more (into known (for [[u v] sides i (range (count u)) :let [beside (concat (subvec u 0 i) (subvec u (inc i)))] :when (and (every? undone beside) (or (seq v) (undone (nth u i))))
                                   signal signals :when (every? #(both? known signal %) (concat beside v))] (hash-set signal (nth u i))))]
        (if (= more known) {:known known :undone undone} (recur more))))))

(defn- counted "How much more often each signal is in the first of two words." [signals [u v]] (let [here (frequencies u) there (frequencies v)] (mapv #(- (long (here % 0)) (long (there % 0))) signals)))

(defn- part
  "Signals that rules tie to each other. If their order never matters, and more than
  that is said only of those that can be undone, they make up a `:grid`: then no two
  ways become one that the sum of their signals tells apart."
  [rules]
  (let [signals (vec (sort by-name (distinct (mapcat (fn [{:keys [left right]}] (concat left right)) rules)))) pairs (pairs-of rules) {:keys [known undone]} (when (every? unguarded? rules) (commuting signals pairs)) n (count signals)]
    (cond-> {:signals signals :rules (set rules) :from (into #{} (mapcat :provenance) rules)}
      (and known (= (count known) (quot (* n (inc n)) 2)) (every? undone (mapcat (partial apply concat) (remove (fn [[u v]] (= (frequencies u) (frequencies v))) pairs)))) (assoc :grid (laid-out signals (map (partial counted signals) pairs))))))

(defn- parts
  "The part of each signal that a rule names, {signal part}. Those of `before` that
  have the same rules still are taken as they are."
  [rules before]
  (let [groups (reduce (fn [groups {:keys [left right] :as rule}] (let [{with true without false} (group-by (fn [[on _]] (boolean (or (some on left) (some on right)))) groups)] (conj (vec without) [(into (set (concat left right)) (mapcat first) with) (into [rule] (mapcat second) with)]))) [] rules)
        known (into {} (map (juxt :rules identity)) (vals before))]
    (into {} (for [[on rules] groups :let [part (or (known (set rules)) (part rules))] signal on] [signal part]))))

;; ------------------------------------------------------------ using rules on a word

;; A word that is worked on has the signals that are on a grid as runs, [::run signals how far] each. Two runs are the same if they lead as far

(defn- run? [x] (and (vector? x) (= ::run (first x))))

(defn- holds?
  "Whether a rule holds at a place, as far as `shows` tells what is shown there and
  on the way, {word looks it may be}. nil if that does not tell. `here` makes the
  place out of a way from there. That is only asked if something is shown: finding a
  place asks for rules as well, and those would ask for it again without end."
  [where shows here]
  (if (empty? shows) (when (empty? where) true)
      (reduce (fn [so-far [way guard]]
                (let [seen (get shows (here way))]
                  (cond (nil? seen) nil (every? guard seen) so-far (not-any? guard seen) (reduced false) :else nil)))
              true where)))

(declare further)

(defn- usable
  "The shortest rule that can be used at the end of a word, whether there may be one
  of which that is not known, and what is `left` of the budget: [rewrite open? left].
  To find the place where something has to be shown takes as much as to go there."
  [{:keys [index shows] :as known} out left]
  (loop [node index i (count out) open? false left left]
    (let [left' (volatile! left)
          here (fn [way] (if (empty? way) (subvec out 0 i) (let [{:keys [out left]} (further (dissoc known :shows) (subvec out 0 i) way @left')] (vreset! left' left) out)))
          [hit open?] (reduce (fn [[_ open?] {:keys [where] :as rewrite}] (let [holds? (holds? where shows here)] (if holds? (reduced [rewrite open?]) [nil (or open? (nil? holds?))]))) [nil open?] (:rewrites node))
          node (when (and (nil? hit) (pos? i)) (get-in node [:next (nth out (dec i))]))]
      (if node (recur node (dec i) open? @left') [hit open? @left']))))

(defn further
  "Where one comes from a simple word, `out`, by what is gone after it, `in`: a word
  as simple as the rules make it, `:out`, by which `:steps`, which rules that rests
  on, `:from`, and what is `:left` of the budget. It is `:open?` if the budget did not
  do, `:short?`, or if it is not known whether a rule may be used."
  [{:keys [parts] :as known} out in budget]
  (loop [out out in (seq in) from #{} steps [] open? false left (long budget)]
    (cond (nil? in) {:out out :from from :steps steps :open? open? :left left}
          (<= left 0) {:out (into out in) :from from :steps steps :open? true :short? true :left 0}
          :else
          (let [x (first in) left (dec left) {:keys [grid signals] :as part} (get parts (if (run? x) (first (second x)) x))]
            (if grid
              (let [more? (and (run? (peek out)) (= signals (second (peek out)))) at (if more? (peek (peek out)) (origin grid)) at (if (run? x) (within grid (mapv + at (peek x))) (or (step grid at x) at)) out (if more? (pop out) out)]
                (recur (if (every? zero? at) out (conj out [::run signals at])) (next in) (into from (:from part)) steps open? left))
              (let [out (conj out x) [{gone :left made :right by :from :as rewrite} may-be? left] (usable known out left) open? (or open? may-be?)]
                (if (nil? rewrite) (recur out (next in) from steps open? left)
                    (let [at (- (count out) (count gone))] (recur (subvec out 0 at) (seq (concat made (next in))) (into from by) (conj steps {:at at :left gone :right made :from by}) open? left)))))))))

(defn- worked-on "A word as simple as the rules make it (`further`)." [{:keys [normal shows] :as known} word budget]
  (or (some-> (get normal [shows word]) (assoc :left budget :open? false)) (further known [] word budget)))

;; ----------------------------------------------------------------- what follows

(defn- rewrite
  "Makes the simpler one of two words that lead to the same place out of the other.
  `where` tells what has to be shown on the way, {way looks}. nil if there is none."
  [u v where from]
  (let [which (simpler u v)] (when-not (or (zero? which) (some empty? (vals where))) (let [[left right] (if (pos? which) [u v] [v u])] {:left left :right right :where where :from from}))))

(defn- begins-in "Where a word has another one in it." [word part] (filter #(= part (subvec word % (+ (long %) (count part)))) (range (inc (- (count word) (count part))))))

(defn- overlaps
  "The words where one rule can be used and another one that begins in it as well:
  [[made by the first, by the second, what has to be shown where] ..]. The other one
  may go on after it, or be all within it. That is so if it does not hold in all the
  places where the first one does, else it would have made that one simpler."
  [{left :left right :right where :where :as rule} {left' :left right' :right where' :where :as other}]
  (let [n (count left) n' (count left')]
    (for [i (range n) :let [k (min n' (- n i)) before (subvec left 0 i)]
          :when (and (= (subvec left i (+ i k)) (subvec left' 0 k)) (or (pos? i) (and (= k n') (not (identical? rule other)))))]
      [(into right (subvec left' k)) (-> before (into right') (into (subvec left (+ i k)))) (merge-with set/intersection where (update-keys where' #(into before %)))])))

(defn- indexed "Rewrites by their left sides, read from the end." [index {:keys [left] :as rewrite}] (update-in index (concat (mapcat #(vector :next %) (rseq left)) [:rewrites]) (fnil conj []) rewrite))

(defn- only
  "The ruleset with only those of its rewrites, by number."
  [known rewrites]
  (let [both? (fn [[_ a b]] (and (rewrites a) (rewrites b)))]
    (-> known (assoc :rewrites rewrites :index (reduce indexed {} (vals rewrites)) :with (reduce-kv (fn [with n {:keys [left]}] (reduce #(update %1 %2 (fnil conj #{}) n) with left)) {} rewrites))
        (update :pending #(into (sorted-set) (filter both?) %)) (update :joined #(into {} (filter (comp both? key)) %)))))

(defn- added
  "The ruleset with one more rewrite. It has yet to be compared with those that have a
  signal in common with it. If it makes the left side of one of them simpler, that is
  no rewrite any more but waits as what it says, and so does what is known of words."
  [{:keys [with next] :as known} {:keys [left where] :as rewrite}]
  (let [beside (fn [known] (map (juxt identity (:rewrites known)) (into (sorted-set) (mapcat (:with known)) left)))
        hit (into {} (filter (fn [[_ other]] (some #(holds? where (:where other) (fn [way] (into (subvec (:left other) 0 %) way))) (begins-in (:left other) left)))) (beside known))
        known (if (empty? hit) known (-> known (only (reduce dissoc (:rewrites known) (keys hit))) (update :waiting into (vals hit)))) pair (fn [a b size] [size a b (first left)])]
    (-> known (assoc-in [:rewrites next] rewrite) (update :index indexed rewrite) (update :next inc) (update :with #(reduce (fn [with signal] (update with signal (fnil conj #{}) next)) % left))
        (update :pending into (cons (pair next next (* 2 (count left))) (mapcat (fn [[other {left' :left}]] (let [size (+ (count left) (count left'))] [(pair next other size) (pair other next size)])) (beside known))))
        (update :normal #(into {} (remove (fn [[_ {:keys [out]}]] (seq (begins-in out left)))) %)))))

(defn- taken-in
  "The ruleset with what one more rule says, as far as it is not known. Where others
  make its words simpler, that is said, and the rule itself is kept with which ones
  did it, `:by`. nil in place of the ruleset if the budget does not do."
  [known {:keys [left right where from] :as rule} budget]
  (let [seen (assoc known :shows where) u (worked-on seen left budget) v (worked-on seen right (:left u)) by (into (:from u) (:from v)) less (:left v)]
    (if (or (:short? u) (:short? v)) [nil 0]
        (let [more (rewrite (:out u) (:out v) where (into from by)) known (if (= [left right] [(:out u) (:out v)]) known (update known :covered conj (assoc rule :by by)))]
          [(if more (added known more) known) less]))))

(defn- on-grid? "Whether a rule, or what follows from one, is of signals on a grid. That says it all then." [{:keys [parts]} {:keys [left right]}] (some? (:grid (parts (or (first left) (first right))))))

(defn- undoing
  "What undoes each signal, {signal word}, as far as words that lead back tell: it
  has to do so before it as well as after it."
  [{:keys [rules] :as known}]
  (let [back? (fn [word] (empty? (:out (worked-on known word 1000))))]
    (reduce (fn [undone [signal & others]] (let [others (vec others)] (if (or (contains? undone signal) (not (back? (into [signal] others))) (not (back? (conj others signal)))) undone (assoc undone signal others))))
            {} (for [word (sort simpler (keep (fn [{:keys [left right]}] (cond (empty? right) (seq left) (empty? left) (seq right))) rules)) :let [word (vec word)] i (range (count word))] (turned word i)))))

(def ^:private so-many-places "Up to how many places it is told whether a frame is closed. With so many, one more or less is no matter." 200)

(defn- closed
  "How many places there are if signals always lead back to one of them, as in a ring,
  nil if there may be more."
  [known grid names]
  (if-let [{:keys [modulo]} grid]
    (when (= (count modulo) (count (origin grid))) (reduce * (map second modulo)))
    (loop [seen #{[]} [at & more] [[]]]
      (cond (nil? at) (count seen)
            (< (long so-many-places) (count seen)) nil
            :else (let [ends (map #(further known at [%] 1000) names)] (when-not (some :open? ends) (let [on (into #{} (comp (map :out) (remove seen)) ends)] (recur (into seen on) (into (vec more) on)))))))))

(defn- told
  "The ruleset with what is asked of it all the time: the `:grid` if there are
  coordinates for all that the rules name, which signals lead somewhere by them,
  `:names`, what undoes each, `:undone`, how many places there are if they are
  `:closed`, and its `:shape`. That is the same for all rules that say the same, as far
  as what follows from them is known: each word that can be made simpler and no part of
  which can, and the simplest one it leads to."
  [{:keys [parts rewrites] :as known}]
  (let [as-simple (fn [{:keys [left right where]}] (let [{:keys [out open?]} (worked-on (assoc known :shows where) right 1000)] [left (if open? right out) where]))
        [part & others :as all] (distinct (vals parts)) grid (when-not others (not-empty (:grid part))) names (set (keys (if grid (:moves grid) parts)))]
    (assoc known :grid grid :names names :undone (undoing known) :closed (closed known grid names)
           :shape (or grid (into (into #{} (keep (comp not-empty :grid)) all) (comp (remove (partial on-grid? known)) (map as-simple)) (vals rewrites))))))

(defn- follow
  "The ruleset with more of what follows from its rules, as far as the budget goes.
  What waits comes first, then what can be used on the shortest words. Signals on a
  grid need none of that."
  [known budget]
  (loop [{:keys [rewrites waiting pending] :as known} known left (long budget)]
    (let [rule (first (remove (partial on-grid? known) waiting)) [_ a b :as pair] (when-not rule (first (remove (fn [[_ a]] (on-grid? known (rewrites a))) pending)))]
      (cond (or (<= left 0) (and (nil? rule) (nil? pair))) known
            rule (let [[more less] (taken-in (assoc known :waiting (into [] (remove #(identical? rule %)) waiting)) rule left)] (if more (recur more (long less)) known))
            :else
            (let [both (into (:from (rewrites a)) (:from (rewrites b)))
                  [more from less] (reduce (fn [[known from left] [u v where]]
                                             (let [known (update known :asked inc) seen (assoc known :shows where) u (worked-on seen u (dec (long left))) v (worked-on seen v (:left u)) from (into from (concat (:from u) (:from v)))]
                                               (if (or (:short? u) (:short? v)) (reduced [nil from 0])
                                                   [(if-let [more (rewrite (:out u) (:out v) where (into both from))] (update known :waiting conj more) known) from (:left v)])))
                                           [known both left] (overlaps (rewrites a) (rewrites b)))]
              (if more (recur (-> more (update :pending disj pair) (assoc-in [:joined pair] from)) (dec (long less))) known))))))

(defn completed "The ruleset with more of what follows from its rules, as far as the budget goes." [known budget] (told (follow known budget)))

(defn- decided?
  "Whether all that can be said of the signals of a word by the rules is known."
  [{:keys [parts pending waiting]} word]
  (let [on (into #{} (comp (keep parts) (remove :grid) (mapcat :signals)) word)] (and (not-any? (fn [[_ _ _ signal]] (contains? on signal)) pending) (not-any? (fn [{:keys [left right]}] (or (some on left) (some on right))) waiting))))

;; ---------------------------------------------------------------------- rulesets

(defn- with-rules [{:keys [frame-id parts] :as known} more]
  (let [more (map #(merge {:frame-id frame-id :guard :all :provenance #{}} %) more) rules (into (:rules known) more) parts' (holon.columns.frame-rules/parts rules parts)
        ;; a word is another one now if what it is about became a grid or is none any more
        same? (fn [[_ word]] (every? #(= (:grid (parts %)) (:grid (parts' %))) word))]
    (doseq [rule more :when (not= frame-id (:frame-id rule))] (throw (ex-info "A rule holds in its own frame only" {:frame-id frame-id :rule rule})))
    (-> known (update :version inc) (assoc :rules rules :parts parts') (update :normal #(into {} (filter (comp same? key)) %))
        (update :waiting into (map (fn [{:keys [guard left right provenance]}] {:left left :right right :where (if (= :all guard) {} {[] (set guard)}) :from provenance})) more))))

(defn ruleset
  "The rules that a frame has, and what follows from them as far as the budget goes."
  [frame-id & [rules budget]]
  (completed (with-rules {:frame-id frame-id :version -1 :rules [] :parts {} :rewrites (sorted-map) :with {} :index {} :next 0 :waiting [] :covered [] :pending (sorted-set) :joined {} :asked 0 :normal {}} rules) (or budget 0)))

(defn with-rule "The next version of a ruleset, with one more rule." [known rule budget] (completed (with-rules known [rule]) budget))

(defn without
  "The next version of a ruleset, without the rules that have this as their
  provenance, and without all that rests on them. What was known by that and by
  others as well is asked again."
  [{:keys [rules parts rewrites joined covered] :as known} id budget]
  (let [rests? #(contains? (:from %) id) rules (filterv #(not (contains? (:provenance %) id)) rules) again (keep (fn [[pair from]] (when (contains? from id) pair)) joined) {back true covered false} (group-by #(contains? (:by %) id) (remove rests? covered))]
    (completed (-> known (update :version inc) (assoc :rules rules :parts (holon.columns.frame-rules/parts rules parts) :covered (vec covered)) (update :pending into again) (update :joined #(reduce dissoc % again))
                   (only (into (sorted-map) (remove (comp rests? val)) rewrites)) (update :waiting #(-> [] (into (remove rests?) %) (into (map (fn [rule] (dissoc rule :by))) back))) (update :normal #(into {} (remove (comp rests? val)) %)))
               budget)))

(defn for-frame "The same rules for another frame, that goes its own way from now on." [known frame-id] (-> known (assoc :frame-id frame-id) (update :rules (partial mapv #(assoc % :frame-id frame-id)))))

(defn seen-from
  "The ruleset at a place from where some places are known, by the way there and the
  looks they may have, {word #{look}}: [] is the place itself."
  [known shown]
  (assoc known :shows (update-keys shown #(:out (worked-on (dissoc known :shows) % 100)))))

;; ------------------------------------------------------------------- questions

(defn- way-to
  "The simplest word that leads as far as a run, nil if that takes more than the budget."
  [{:keys [grid signals]} at budget]
  (loop [[[here word] & more] [[(origin grid) []]] next [] seen #{(origin grid)} left (long budget)]
    (cond (nil? here) (when (seq next) (recur next [] seen left))
          (= at here) word
          (neg? left) nil
          :else (let [on (reduce (fn [on signal] (let [to (step grid here signal)] (if (or (nil? to) (seen to) (some #(= to (first %)) on)) on (conj on [to (conj word signal)])))) [] signals)] (recur more (into next on) (into seen (map first) on) (dec left))))))

(defn- straight
  "A word that leads as far on a grid as some coordinates, along one axis after the
  other, nil if there is none: some signals can not be undone."
  [{:keys [undone]} {:keys [moves]} at]
  (let [along (fn [k] (let [unit (mapv #(if (= k %) 1 0) (range (count at)))] (first (sort by-name (keep (fn [[signal move]] (when (= unit move) signal)) moves)))))]
    (reduce (fn [word [k far]] (let [signal (along k) one (if (neg? (long far)) (undone signal) [signal])] (cond (zero? (long far)) word one (into word cat (repeat (abs (long far)) one)) :else (reduced nil)))) [] (map-indexed vector at))))

(defn way "A word that leads to a place: to some coordinates, or along a simple word. nil if there is none." [{:keys [grid parts] :as known} place]
  (if grid (straight known grid place) (reduce (fn [word x] (if-let [on (if (run? x) (straight known (:grid (parts (first (second x)))) (peek x)) [x])] (into word on) (reduced nil))) [] place)))

(defn by-word "A place as the simple word that it is: coordinates are a single run." [{:keys [grid parts]} place]
  (cond (nil? grid) place (every? zero? place) [] :else [[::run (:signals (first (vals parts))) place]]))

(defn normalize
  "The simplest word that leads to the same place, or the best one that was found
  if the rules are not `:complete?` for it, and which rules that rests on."
  [{:keys [parts] :as known} word budget]
  (let [{:keys [out from steps open? left]} (worked-on known word budget)
        [words found?] (reduce (fn [[words found?] x] (if (run? x) (let [[_ [signal] at] x {:keys [grid] :as part} (parts signal) way (way-to part at left)] [(into words (or way (straight known grid at))) (and found? (some? way))]) [(conj words x) found?])) [[] true] out)]
    {:word words :complete? (and (not open?) found? (decided? known word)) :proof {:from from :steps steps}}))

(defn equivalent?
  "Whether two words lead to the same place by the rules: true, false, or :unknown."
  [known u v budget]
  (let [told (fn [known] (let [a (worked-on known u budget) b (worked-on known v (:left a))] (cond (= (:out a) (:out b)) true (or (:open? a) (:open? b) (not (decided? known (into (vec u) v)))) :unknown :else false))) now (told known)]
    (if (= :unknown now) (told (completed known budget)) now)))

(defn adds-to? "Whether some rules say all that others do, and more." [{:keys [shape] :as known} other]
  (and (not= shape (:shape other)) (every? (fn [{:keys [left right]}] (true? (equivalent? known left right 1000))) (:rules other))))

(defn remember
  "The ruleset with what some words are, so that it need not be found again."
  [{:keys [shows] :as known} words budget]
  (reduce (fn [known word] (let [{:keys [open?] :as is} (worked-on known word budget)] (if open? known (assoc-in known [:normal [shows word]] (select-keys is [:out :from :steps]))))) known words))

(defn grid
  "How far each signal leads, `:moves`, and where that begins again, `:modulo`, if no
  order matters and what is said besides is said of signals that can be undone. Else
  there are no coordinates, {}."
  [known]
  (or (:grid known) {}))

;; ------------------------------------------------------ rules as they are learned

;; What is learned is said in as few words as can be: that a word leads back, wherever in it one begins, and that the order
;; of two signals does not matter. Each may be many rules, that have it as their provenance and go with it

(defn back "The rules that say that a word leads back, wherever in it one begins." [word]
  (let [word (vec word)] (for [begun (distinct (map #(turned word %) (range (count word))))] {:guard :all :left begun :right [] :provenance #{[:back word]}})))

(defn either "The rule that says that the order of two signals does not matter." [a b] {:guard :all :left [a b] :right [b a] :provenance #{[:either #{a b}]}})

(defn- orders
  "The pairs whose order has to be said if some words lead back and no order is to
  matter: those that do not follow from what was said before."
  [signals words]
  (let [loops (for [word words i (range (count word))] [(turned word i) []])]
    (loop [said []]
      (let [{:keys [known]} (commuting signals (into loops (map (fn [[a b]] [[a b] [b a]])) said)) next (first (for [[a & more] (take-while seq (iterate rest signals)) b more :when (not (contains? known (hash-set a b)))] [a b]))]
        (if next (recur (conj said next)) said)))))

(defn- signals-of [words] (vec (sort by-name (distinct (apply concat words)))))
(defn in-any-order "The rules of a frame where these words lead back and no order matters." [words]
  (into (vec (mapcat back words)) (map (partial apply either)) (orders (signals-of words) (mapv vec words))))

(defn- some-of "All ways to take so many of some, each as often as one likes." [signals many]
  (if (zero? (long many)) [[]] (for [[signal :as left] (take-while seq (iterate rest signals)) others (some-of left (dec (long many)))] (into [signal] others))))

(defn- shortest
  "What leads back on a grid in as few and as short words as can be: each word that
  does, unless that follows from those before. Which rules led to the grid does not
  matter then, it always takes as much to say."
  [signals rows grid]
  (let [n (count signals) all (solved rows n) back? (fn [word] (every? zero? (reduce #(or (step grid %1 %2) %1) (origin grid) word)))]
    (loop [[word & more] (when (seq all) (mapcat #(some-of signals %) (rest (range)))) said [] rows [] so-far {}]
      (cond (= all so-far) said
            (not (back? word)) (recur more said rows so-far)
            :else (let [with (conj rows (counted signals [word []])) now (solved with n)] (if (= now so-far) (recur more said rows so-far) (recur more (conj said word) with now)))))))

(defn- in-short [signals rows grid] (let [axes (count (origin grid)) pairs (quot (* axes (dec axes)) 2)] {:back (shortest signals rows grid) :either [pairs pairs]}))

(defn says
  "What has to be said of the rules of a frame, as short as can be: the words that
  lead back, `:back`, and of how many pairs of signals whose order might matter it
  does not, `:either` [such-pairs of-so-many]. That is one for each two axes, the
  others follow. Where there is no grid, nothing is."
  [{:keys [parts]}]
  (reduce (fn [a b] (-> a (update :back into (:back b)) (update :either #(mapv + % (:either b))))) {:back [] :either [0 0]}
          (for [{:keys [signals rules grid]} (distinct (vals parts)) :when grid] (in-short signals (map (partial counted signals) (pairs-of rules)) grid))))

(defn grid-of "How far each signal leads if these words lead back and no order matters, as `grid` tells it." [words] (let [signals (signals-of words)] (laid-out signals (map #(counted signals [% []]) words))))
(defn says-of "What has to be said if these words lead back and no order matters, as `says` tells it." [words] (let [signals (signals-of words)] (in-short signals (map #(counted signals [% []]) words) (grid-of words))))

(defn- so-many
  "How many words there are with `n` signals, whatever their order, in which some are as often as in this one."
  ^double [word n]
  (let [often (vals (frequencies word))] (/ (double (reduce * 1.0 (map #(max 0.0 (- (double n) (double %))) (range (count often))))) (double (reduce * 1.0 (mapcat #(range 1 (inc (long %))) (vals (frequencies often))))))))

(def ^:private tries "After how many tries what came of them counts as much as what it takes to say a rule." [0.1 1.0 10.0 100.0])

(defn price
  "What it takes to say some sets of rules, as `says` tells them, one for all frames
  that have it. Of the rules of a form that there are with so many signals, `n`,
  some hold in a frame and all others do not. How often one of that form does, nobody
  knows to begin with. Then it is as rare as it is long: that there is one more rule,
  how long it is, and which signals are in it. The more of them held where they were
  tried, the less one more costs, and the more did not, the dearer it is."
  ^double [sets n]
  (let [n (double n) as-rare (fn [size] (/ 1.0 (inc (* (Math/pow 2.0 (+ 3.0 (double size))) (Math/pow n (double size)))))) [held pairs] (reduce (fn [[a b] {[held pairs] :either}] [(+ (long a) (long held)) (+ (long b) (long pairs))]) [0 0] sets)
        words (group-by (fn [word] (sort > (vals (frequencies word)))) (mapcat :back sets)) of-each (cons [held pairs (as-rare 4)] (map (fn [[_ [word :as words]]] [(count words) (* (count sets) (so-many word n)) (as-rare (count word))]) words))]
    (if (empty? sets) 0.0
        (- (Math/log (double (count tries)))
           (fe/log-sum-exp (mapv (fn [weight] (reduce + 0.0 (map (fn [[held of rare]] (fe/log-evidence-of held of (* (double weight) (double rare)) (* (double weight) (- 1.0 (double rare))))) of-each))) tries))))))
