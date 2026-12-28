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

  What follows from the rules is told here. Which of them hold is not: that takes
  all that was sensed.

  Each rule makes the simpler one of its words out of the other. Where two can be
  used on a word, what comes of that is a rule as well if it is not the same (Knuth
  and Bendix). That may never end, so each question has a `budget`: each signal that
  is read takes one of it, also those on the way to where something has to be shown, and
  what it does not reach is `:unknown`.

  Nothing but words is known here. Where some signals lead may be told `quicker` by
  something else, as coordinates do (`grid-compiler`). It has to say what the rules do:
  `:jump` makes the word one comes to out of a word and a signal, [word from open?], or tells
  nil, and of the signals that are `:settled` by that nothing more needs to follow.

  A ruleset is a value. A change makes the next `:version` and looks only at what it
  touches. All that follows knows by `:from` which rules it rests on, by what they
  have as their `:provenance`, and goes with them."
  (:require [clojure.set :as set]))

;; -------------------------------------------------------------------- words

(defn by-name
  "Compares signals of any kind, always the same way."
  [a b]
  (let [kind (fn [x] (cond (number? x) 0 (string? x) 1 (keyword? x) 2 (symbol? x) 3 :else 4))] (cond (not= (kind a) (kind b)) (compare (kind a) (kind b)) (= 4 (kind a)) (compare (pr-str a) (pr-str b)) :else (compare a b))))

(defn simpler
  "Compares two words. The shorter one is the simpler one, then that which comes first by name."
  [u v]
  (if (= (count u) (count v)) (or (first (remove zero? (map by-name u v))) 0) (compare (count u) (count v))))

(defn turned "A word that leads back, begun later in it." [word i] (into (subvec word i) (subvec word 0 i)))

;; ------------------------------------------------------- signals that belong together

(defn- part
  "Signals that rules tie to each other: what follows from these rules is of them alone."
  [rules]
  {:signals (vec (sort by-name (distinct (mapcat (fn [{:keys [left right]}] (concat left right)) rules)))) :rules (set rules) :from (into #{} (mapcat :provenance) rules)})

(defn- parts
  "The part of each signal that a rule names, {signal part}. Those of `before` that
  have the same rules still are taken as they are."
  [rules before]
  (let [groups (reduce (fn [groups {:keys [left right] :as rule}] (let [{with true without false} (group-by (fn [[on _]] (boolean (or (some on left) (some on right)))) groups)] (conj (vec without) [(into (set (concat left right)) (mapcat first) with) (into [rule] (mapcat second) with)]))) [] rules)
        known (into {} (map (juxt :rules identity)) (vals before))]
    (into {} (for [[on rules] groups :let [part (or (known (set rules)) (part rules))] signal on] [signal part]))))

;; ------------------------------------------------------------ using rules on a word

(defn- holds?
  "Whether a rule holds at a place, as far as `shows` tells what is shown there and
  on the way, {word looks it may be}, or a function that tells it of a word. nil if that
  does not tell. `here` makes the place out of a way from there. That is only asked if
  something is shown: finding a place asks for rules as well, and those would ask for it
  again without end."
  [where shows here]
  (if (or (nil? shows) (and (map? shows) (empty? shows))) (when (empty? where) true)
      (reduce (fn [so-far [way guard]]
                (let [seen (shows (here way))]
                  (cond (empty? seen) nil (every? guard seen) so-far (not-any? guard seen) (reduced false) :else nil)))
              true where)))

(declare further)

(defn- usable
  "The shortest rule that can be used at the end of a word, whether there may be one
  of which that is not known, and what is `left` of the budget: [rewrite open? left short? beside?].
  To find the place where something has to be shown takes as much as to go there, and if
  that is too much it is `short?`, and the rewrite rests on what led there as well. For who is `going?` there only those count that ask for
  what is shown on the way, and it is told if there is another one `beside?` these."
  [{:keys [index shows going?] :as known} out left quicker]
  (loop [node index i (count out) open? false left left short? false beside? false]
    (let [left' (volatile! left) short (volatile! short?) by (volatile! #{}) beside? (or beside? (boolean (and going? (some :aside? (:rewrites node)))))
          here (fn [way] (if (empty? way) (subvec out 0 i) (let [{:keys [out left short? from]} (further (dissoc known :shows) (subvec out 0 i) way @left' quicker)] (vreset! left' left) (vswap! by into from) (when short? (vreset! short true)) out)))
          [hit open?] (reduce (fn [[_ open?] {:keys [where] :as rewrite}] (let [holds? (do (vreset! by #{}) (holds? where shows here))] (if holds? (reduced [(update rewrite :from into @by) open?]) [nil (or open? (nil? holds?))]))) [nil open?] (cond->> (:rewrites node) going? (remove :aside?)))
          node (when (and (nil? hit) (pos? i)) (get-in node [:next (nth out (dec i))]))]
      (if node (recur node (dec i) open? @left' @short beside?) [hit open? @left' @short beside?]))))

(defn further
  "Where one comes from a simple word, `out`, by what is gone after it, `in`: a word
  as simple as the rules make it, `:out`, by which `:steps`, which rules that rests
  on, `:from`, and what is `:left` of the budget. It is `:open?` if the budget did not
  do, `:short?`, or if it is not known whether a rule may be used. For who is `:going?`
  there may be a rule `:beside?` those that count: the place has this name, and maybe another one."
  ([known out in budget] (further known out in budget nil))
  ([known out in budget {:keys [jump] :as quicker}]
   (loop [out out in (seq in) from #{} steps [] open? false left (long budget) short? false beside? false]
     (cond (nil? in) (cond-> {:out out :from from :steps steps :open? open? :left left} (and open? short?) (assoc :short? true) beside? (assoc :beside? true))
           (<= left 0) {:out (into out in) :from from :steps steps :open? true :short? true :left 0}
           :else
           (let [x (first in) left (dec left) [there by may-be? :as jumped] (when jump (jump out x))]
             (if jumped
               (recur there (next in) (into from by) steps (or open? may-be?) left short? beside?)
               (let [out (conj out x) [{gone :left made :right by :from :as rewrite} may-be? left too-little? other?] (usable known out left quicker) open? (or open? may-be?) short? (or short? too-little?) beside? (or beside? other?)]
                 (if (nil? rewrite) (recur out (next in) from steps open? left short? beside?)
                     (let [at (- (count out) (count gone))] (recur (subvec out 0 at) (seq (concat made (next in))) (into from by) (conj steps {:at at :left gone :right made :from by}) open? left short? beside?))))))))))

(defn worked-on "A word as simple as the rules make it (`further`)." [{:keys [normal shows] :as known} word budget quicker]
  (or (when-not quicker (some-> (get normal [shows word]) (assoc :left budget :open? false))) (further known [] word budget quicker)))

;; ----------------------------------------------------------------- what follows

(defn- rewrite
  "Makes the simpler one of two words that lead to the same place out of the other.
  `where` tells what has to be shown on the way, {way looks}, or `:aside?` if the word
  that it is used on does not lead through all of these places. nil if there is none."
  [u v where from]
  (let [which (simpler u v)]
    (when-not (or (zero? which) (some empty? (vals where)))
      (let [[left right] (if (pos? which) [u v] [v u]) on-it? (fn [way] (and (< (count way) (count left)) (= way (subvec left 0 (count way)))))]
        (cond-> {:left left :right right :where where :from from} (not-every? on-it? (keys where)) (assoc :aside? true))))))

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

(defn- how-long
  "How much there is to a rewrite: how long its left side is, and the ways to where something has to be shown."
  [{:keys [left where]}]
  (reduce #(+ (long %1) 1 (count %2)) (count left) (keys where)))

(defn- added
  "The ruleset with one more rewrite. It has yet to be compared with those that have a
  signal in common with it. If it makes the left side of one of them simpler, that is
  no rewrite any more but waits as what it says, and so does what is known of words."
  [{:keys [next] :as known} {:keys [left where] :as rewrite}]
  (let [beside (fn [known] (map (juxt identity (:rewrites known)) (into (sorted-set) (mapcat (:with known)) left)))
        hit (into {} (filter (fn [[_ other]] (some #(holds? where (:where other) (fn [way] (into (subvec (:left other) 0 %) way))) (begins-in (:left other) left)))) (beside known))
        known (if (empty? hit) known (-> known (only (reduce dissoc (:rewrites known) (keys hit))) (update :waiting into (vals hit)))) size (how-long rewrite) pair (fn [a b size] [size a b (first left)])]
    (-> known (assoc-in [:rewrites next] rewrite) (update :index indexed rewrite) (update :next inc) (update :with #(reduce (fn [with signal] (update with signal (fnil conj #{}) next)) % left))
        (update :pending into (cons (pair next next (* 2 size)) (mapcat (fn [[n other]] (let [size (+ size (how-long other))] [(pair next n size) (pair n next size)])) (beside known))))
        (update :normal #(into {} (remove (fn [[_ {:keys [out]}]] (seq (begins-in out left)))) %)))))

(defn- as-places
  "What has to be shown on the way, {way looks}, told by the simplest ways to the places where that is, as far as what has
  to be shown at the others tells them. Two ways to one place ask for what both of them do: [where from left], with
  which rules that rests on, and what is `left` of the budget: nothing if that did not do."
  [known where budget]
  (if (every? empty? (keys where)) [where #{} budget]
      (reduce (fn [[where from left] way]
                (let [looks (where way) others (dissoc where way) at (worked-on (assoc known :shows others) way left nil)]
                  [(assoc others (:out at) (if-let [more (others (:out at))] (set/intersection more looks) looks)) (into from (:from at)) (:left at)]))
              [where #{} budget] (sort simpler (keys where)))))

(defn- taken-in
  "The ruleset with what one more rule says, as far as it is not known. Where others
  make its words simpler, or two of the places one where something has to be shown, that
  is said, and the rule itself is kept with which ones did it, `:by`. nil in place of the
  ruleset if the budget does not do."
  [known {:keys [left right from] :as rule} budget]
  (let [[where from-places less] (as-places known (:where rule) budget) seen (assoc known :shows where) u (worked-on seen left less nil) v (worked-on seen right (:left u) nil) by (-> from-places (into (:from u)) (into (:from v))) less (:left v)]
    (if (or (:short? u) (:short? v)) [nil 0]
        (let [more (rewrite (:out u) (:out v) where (into from by)) known (if (= [left right (:where rule)] [(:out u) (:out v) where]) known (update known :covered conj (assoc rule :by by)))]
          [(if more (added known more) known) less]))))

(defn- in-order
  "The ruleset with its rewrites as they came, and what is still to be compared by
  size. If it was written down and read again they have lost that order."
  [{:keys [rewrites pending] :as known}]
  (cond-> known (not (sorted? rewrites)) (assoc :rewrites (into (sorted-map) rewrites)) (not (sorted? pending)) (assoc :pending (into (sorted-set) pending))))

(defn- follow
  "The ruleset with more of what follows from its rules, as far as the budget goes.
  What waits comes first, then what can be used on the shortest words and asks for
  least to be shown. Signals that are `settled` need none of that."
  [known budget settled]
  (loop [{:keys [rewrites waiting pending] :as known} (in-order known) left (long budget)]
    (let [settled? (fn [{:keys [left right]}] (contains? settled (or (first left) (first right)))) rule (first (remove settled? waiting)) [_ a b :as pair] (when-not rule (first (remove (fn [[_ a]] (settled? (rewrites a))) pending)))]
      (cond (or (<= left 0) (and (nil? rule) (nil? pair))) known
            rule (let [[more less] (taken-in (assoc known :waiting (into [] (remove #(identical? rule %)) waiting)) rule left)] (if more (recur more (long less)) known))
            :else
            (let [both (into (:from (rewrites a)) (:from (rewrites b)))
                  [more from less] (reduce (fn [[known from left] [u v where]]
                                             (let [known (update known :asked inc) seen (assoc known :shows where) u (worked-on seen u (dec (long left)) nil) v (worked-on seen v (:left u) nil) from (into from (concat (:from u) (:from v)))]
                                               (if (or (:short? u) (:short? v)) (reduced [nil from 0])
                                                   [(if-let [more (rewrite (:out u) (:out v) where (into both from))] (update known :waiting conj more) known) from (:left v)])))
                                           [known both left] (overlaps (rewrites a) (rewrites b)))]
              (if more (recur (-> more (update :pending disj pair) (assoc-in [:joined pair] from)) (dec (long less))) known))))))

(defn- of-those-told
  "The ruleset with the parts of those signals only of which it tells something. What
  rules say of others follows from those that do not name them, as [:a :b :x] = [:x]
  does if :b undoes :a. That would hold for any signal, so it tells nothing of this one."
  [{:keys [rules parts rewrites waiting] :as known}]
  (let [told (into #{} (mapcat (fn [{:keys [left right]}] (when (not= left right) (concat left right)))) (concat (vals rewrites) waiting))]
    (if (every? told (keys parts)) known
        (assoc known :parts (holon.columns.frame-rules/parts (filter (fn [{:keys [left right]}] (every? told (concat left right))) rules) parts)))))

(defn completed
  "The ruleset with more of what follows from its rules, as far as the budget goes. A
  signal of which nothing is told then is in none of its `:parts`."
  ([known budget] (completed known budget nil))
  ([known budget {:keys [settled]}] (of-those-told (follow known budget (or settled {})))))

(defn decided?
  "Whether all that can be said of the signals of a word by the rules is known."
  [{:keys [parts pending waiting]} word {:keys [settled]}]
  (let [on (into #{} (comp (remove #(contains? settled %)) (keep parts) (mapcat :signals)) word)] (and (not-any? (fn [[_ _ _ signal]] (contains? on signal)) pending) (not-any? (fn [{:keys [left right]}] (or (some on left) (some on right))) waiting))))

;; ---------------------------------------------------------------------- rulesets

(defn- with-rules [{:keys [frame-id parts] :as known} more]
  (let [more (map #(merge {:frame-id frame-id :guard :all :provenance #{}} %) more) rules (into (:rules known) more)]
    (doseq [{:keys [guard] :as rule} more]
      (when (not= frame-id (:frame-id rule)) (throw (ex-info "A rule holds in its own frame only" {:frame-id frame-id :rule rule})))
      (when-not (or (= :all guard) (seq guard)) (throw (ex-info "A rule holds everywhere or with some look" {:rule rule}))))
    (-> known (update :version inc) (assoc :rules rules :parts (holon.columns.frame-rules/parts rules parts))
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

(defn showing
  "The ruleset as it holds for who goes there, if `looks-at` tells which looks the place may
  have that a simple word leads to, #{look}, nil if that is not known. Only what is shown on the
  way counts. So what a place is called does not change once it is known what another one shows."
  [known looks-at]
  (assoc known :shows looks-at :going? true))

(defn seen-from
  "The ruleset at a place from where some places are known, by the way there and the
  looks they may have, {word #{look}}: [] is the place itself. If two ways lead to one place it has
  a look that both of them tell. Here all counts that is shown, unlike for who is going there (`showing`)."
  ([known shown] (seen-from known shown nil))
  ([known shown quicker]
   (let [known (dissoc known :shows :going?)]
     (assoc known :shows (reduce (fn [all [way looks]] (update all (:out (worked-on known way (+ 1000 (* 10 (count way))) quicker)) #(if % (set/intersection % (set looks)) looks))) {} shown)))))

;; ------------------------------------------------------------------- questions

(defn normalize
  "The simplest word that leads to the same place, or the best one that was found
  if the rules are not `:complete?` for it, and which rules that rests on."
  [known word budget]
  (let [{:keys [out from steps open? beside?]} (worked-on known word budget nil)] {:word out :complete? (and (not open?) (not beside?) (decided? known word nil)) :proof {:from from :steps steps}}))

(defn equivalent?
  "Whether two words lead to the same place by the rules: true, false, or :unknown."
  ([known u v budget] (equivalent? known u v budget nil))
  ([known u v budget quicker]
   (let [told (fn [known] (let [a (worked-on known u budget quicker) b (worked-on known v (:left a) quicker)] (cond (= (:out a) (:out b)) true (or (some #(or (:open? %) (:beside? %)) [a b]) (not (decided? known (into (vec u) v) quicker))) :unknown :else false))) now (told known)]
     (if (= :unknown now) (told (completed known budget quicker)) now))))

(defn remember
  "The ruleset with what some words are, so that it need not be found again."
  [{:keys [shows] :as known} words budget]
  (reduce (fn [known word] (let [{:keys [open?] :as is} (worked-on known word budget nil)] (if open? known (assoc-in known [:normal [shows word]] (select-keys is [:out :from :steps]))))) known words))

;; ------------------------------------------------------ rules as they are learned

;; What is learned is said in as few words as can be: that a word leads back, wherever in it one begins, that the order of
;; two signals does not matter, or that two words lead to the same place. The first of these may be many rules, that have it
;; as their provenance and go with it

(defn ways-round "A word that leads back, begun anywhere in it." [word] (distinct (map #(turned word %) (range (count word)))))

(defn back "The rules that say that a word leads back, wherever in it one begins." [word]
  (let [word (vec word)] (for [begun (ways-round word)] {:guard :all :left begun :right [] :provenance #{[:back word]}})))

(defn either "The rule that says that the order of two signals does not matter." [a b] {:guard :all :left [a b] :right [b a] :provenance #{[:either #{a b}]}})

(defn same "The rule that says that two words lead to the same place, everywhere or where some looks are shown." [left right guard]
  {:guard guard :left left :right right :provenance #{[:same left right guard]}})

(defn everywhere? "Whether a rule holds in all places of its frame." [rule] (= :all (:guard rule)))

(defn- in-any-order? "Whether a word that leads back wherever one begins does so in any order, as [:a :a :b] does." [word]
  (let [orders (fn [n] (reduce * 1 (range 1 (inc (long n)))))] (= (orders (count word)) (reduce * (count (ways-round word)) (map orders (vals (frequencies word)))))))

(defn- led-to "Where a word leads by some rules, if a place shows this look, nil if that is not told." [known look word]
  (:out (worked-on (assoc known :shows (if (nil? look) {} {[] #{look}})) word 1000 nil)))

(defn- follows? "Whether a rule follows from some others, with each of the looks it holds with." [known {:keys [guard left right]}]
  (every? (fn [look] (= (led-to known look left) (led-to known look right))) (if (= :all guard) [nil] guard)))

(defn- simplest-words
  "All words of some signals up to a length that lead where no simpler one does, nil
  if it takes more than the budget to look for them."
  [known signals most budget]
  (loop [n 0 words [[]] seen #{[]} all [[]] left (long budget)]
    (cond (neg? left) nil
          (= n (long most)) all
          :else (let [[on seen] (reduce (fn [[on seen :as so-far] word] (let [end (led-to known nil word)] (if (contains? seen end) so-far [(conj on word) (conj seen end)]))) [[] seen] (for [word words signal signals] (conj word signal)))]
                  (recur (inc n) on seen (into all on) (- left (* (inc n) (count words) (count signals))))))))

(defn- as-simple
  "That a word leads where the simplest one does that rules make of it. If some of
  them hold with some of the `looks` only, that is one rule for each such word."
  [known looks word]
  (if (empty? looks) [(same word (led-to known nil word) :all)]
      (let [by (group-by #(led-to known % word) looks)] (for [end (distinct (map #(led-to known % word) looks))] (same word end (set (by end)))))))

(defn- as-told "How a rule is told, and all that is said by that: [kind it rules]." [known {:keys [guard left right] :as rule}]
  (cond (not= :all guard) [:guarded [left right guard] [rule]]
        (and (empty? right) (every? #(empty? (led-to known nil %)) (ways-round left)))
        (if (in-any-order? left) [:back (vec (sort by-name left)) (back left)] [:round (first (sort simpler (ways-round left))) (back left)])
        (and (= 2 (count left)) (= right (turned left 1))) [:either left [(either (left 0) (left 1))]]
        :else [:same [left right] [rule]]))

(defn- one-more "What was said, [what-follows told], and one more rule, unless that follows." [known [so-far told :as found] rule]
  (if (follows? so-far rule) found
      (let [[kind it rules] (as-told known rule)] [(completed (with-rules so-far rules) 3000) (update told kind (fnil conj []) it)])))

(defn- as-found
  "What was found to follow for some signals, [left right guard], the shortest and simplest first: what holds everywhere, or by what
  is shown where the word begins. Once that is all it is the same by whichever rules it was found."
  [{:keys [rewrites]} signals]
  (->> (for [{:keys [left right where aside?]} (vals rewrites) :when (and (not aside?) (every? empty? (keys where)) (every? (set signals) (concat left right)))] [left right (get where [] :all)])
       distinct (sort (fn [[u v] [u' v']] (simpler (into (vec u) v) (into (vec u') v'))))))

(defn said
  "What has to be said so that some `rules` of a ruleset follow, if it is known what
  others say, `before`: that two words lead to the same place, the shortest ones first, and
  each only if it does not follow from those before. So it is the same by whichever
  rules it is known. Told are the words that lead back in any order, `:back`, and those
  that do so in one order only, `:round`, the pairs of signals whose order does not matter,
  `:either`, and all other words that lead to the `:same` place, [left right]. What rules
  say that hold where some looks are shown is said with all looks where it is so,
  `:guarded` [left right looks]. If it takes more than the budget to look for the shortest
  words it is said by what was found to follow, the shortest first, which is the same by whichever rules once all is known."
  [known rules signals budget & [before]]
  (let [signals (sort by-name signals) looks (sort by-name (distinct (mapcat :guard (remove everywhere? rules)))) size (fn [{:keys [left right]}] (+ (count left) (count right))) longest (reduce max 0 (map size rules)) more (partial reduce (partial one-more known))]
    (loop [n 1 [so-far told :as found] [(for-frame (or before (ruleset nil)) nil) {}]]
      (if (every? (partial follows? so-far) rules) told
          (if-let [words (when (<= n (long longest)) (simplest-words so-far signals n budget))]
            (recur (inc n) (more found (filter #(= n (size %)) (mapcat (partial as-simple known looks) words))))
            (peek (more found (for [[left right guard] (concat (as-found known signals) (map (juxt :left :right :guard) (sort-by size rules)))] (if (neg? (long (simpler left right))) (same right left guard) (same left right guard))))))))))
