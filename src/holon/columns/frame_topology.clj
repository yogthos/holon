(ns holon.columns.frame-topology
  "The places of a frame, where signals lead from them, and how one frame lies in
  another. All of it follows from the rules of the frame (`frame-rules`), as far as
  they have been compiled (`grid-compiler`). That is done here and nowhere else: who
  has a frame has its topology and neither rules nor a grid beside it.

  A place is what the rules make of the way there from the origin. Two ways are one
  place once the rules say so, and are kept apart as long as they do not. Where all
  signals can be undone, in any order, that is coordinates, else it is the simplest
  word. Who has a place must not look into it, but ask here.

  How something lies in a frame is told by where its origin lies there, `by`: each of
  its places lies where the way to it leads from there. That needs neither distances
  nor directions. It may call its signals otherwise than the frame that it lies in:
  turned or seen in a mirror, `:a` is `:c` there. That goes if all its rules hold
  there as well, with the names changed (`alignments`). Then `by` tells them too,
  {:source its-rules :origin place :signals {signal name-there}}. It is nil if the
  origin lies on the origin.

  What is not told by the rules, or not within the `budget`, is `:unknown`."
  (:require [holon.canonical :as canonical]
            [holon.columns.frame-rules :as rules]
            [holon.columns.grid-compiler :as compiler]
            [holon.rng :as rng]))

(def ^:private enough "What a single step may take. It is as much as thousands of signals read." 10000)

(def ^:private topo-cache (atom []))

(defn- pure-cancel-map
  "When a non-grid, unguarded, unsettled topology has only length-2 cancellation rewrites
  `[a b] -> []` with unique first symbols, returns `{a b}` so `further` reduces to exact
  adjacent-pair cancellation in O(|in|)."
  [{:keys [grid normal-forms settled with-looks]}]
  (when (and (nil? grid)
             (empty? settled)
             (empty? with-looks)
             (nil? (:shows normal-forms))
             (nil? (:going? normal-forms)))
    (let [rws (vals (:rewrites normal-forms))]
      (when (seq rws)
        (reduce (fn [m {:keys [left right where]}]
                  (if (and (nil? where) (= 2 (count left)) (empty? right) (not (contains? m (nth left 0))))
                    (assoc m (nth left 0) (nth left 1))
                    (reduced nil)))
                {} rws)))))

(defn- free-append
  "Exact equivalent of `(:out (further known out in enough))` for a pure-cancellation rewrite map `{a b}`."
  [inv out in]
  (let [n (count in)]
    (loop [i 0 acc out]
      (if (= i n)
        acc
        (let [x (nth in i)]
          (if (and (pos? (count acc)) (= x (get inv (peek acc))))
            (recur (inc i) (pop acc))
            (recur (inc i) (conj acc x))))))))

(defn- free-modules?
  "True when a non-grid, unguarded topology decomposes completely into independent settled
  grid modules (no `:by-look` and every rewrite lives inside a single settled grid module),
  so `further` is exact module run-token merging in O(|in|)."
  [{:keys [grid normal-forms settled modules with-looks]}]
  (boolean
    (and (nil? grid)
         (seq settled)
         (empty? with-looks)
         (nil? (:shows normal-forms))
         (nil? (:going? normal-forms))
         (every? #(nil? (:by-look (:grid %))) (vals modules))
         (every? (fn [{:keys [left right where]}]
                   (and (nil? where)
                        (let [syms (concat left right)]
                          (and (every? settled syms)
                               (let [m0 (get modules (first syms))]
                                 (and (:grid m0)
                                      (every? #(identical? m0 (get modules %)) (rest syms))))))))
                 (vals (:rewrites normal-forms))))))

(defn- add-coords [grid a b]
  (let [to (case (count a)
             1 [(+ (long (nth a 0)) (long (nth b 0)))]
             2 [(+ (long (nth a 0)) (long (nth b 0))) (+ (long (nth a 1)) (long (nth b 1)))]
             (mapv + a b))]
    (if (empty? (:modulo grid)) to (compiler/within grid to))))

(defn- all-zero? [v]
  (case (count v)
    1 (zero? (long (nth v 0)))
    2 (and (zero? (long (nth v 0))) (zero? (long (nth v 1))))
    (every? zero? v)))

(defn- free-modules-step [modules acc x]
  (let [sym (if (compiler/run? x) (first (second x)) x)
        m (get modules sym)]
    (if-let [grid (:grid m)]
      (let [signals (:signals m)
            p (peek acc)
            more? (and (compiler/run? p) (= signals (second p)))
            at (if more? (peek p) (compiler/origin grid))
            to (if (compiler/run? x)
                 (add-coords grid at (peek x))
                 (or (compiler/step grid at x) at))
            before (if more? (pop acc) acc)]
        (if (all-zero? to) before (conj before (compiler/run signals to))))
      (conj acc x))))

(defn- free-modules-append
  "Exact O(cancelled) concatenation of normalized run-token places in a free-modules topology."
  [modules out in]
  (let [n2 (count in)]
    (cond
      (zero? n2) out
      (empty? out) in
      :else
      (loop [acc out i 0]
        (if (= i n2)
          acc
          (let [x (nth in i)]
            (if (empty? acc)
              (if (zero? i) in (subvec in i))
              (let [p (peek acc)]
                (if (and (compiler/run? p) (compiler/run? x) (= (second p) (second x)))
                  (let [m (get modules (first (second x)))
                        grid (:grid m)
                        to (add-coords grid (peek p) (peek x))
                        before (pop acc)]
                    (if (all-zero? to)
                      (recur before (inc i))
                      (let [acc' (conj before (compiler/run (:signals m) to))
                            ni (inc i)]
                        (if (= ni n2) acc' (into acc' (subvec in ni))))))
                  (if (zero? i)
                    (into acc in)
                    (into acc (subvec in i))))))))))))

(defn- free-modules-inv
  "Inverts a normalized run-token word in a free-modules topology when every token is invertible, else nil."
  [modules undone word]
  (let [n (count word)]
    (loop [i (dec n) acc []]
      (if (neg? i)
        acc
        (let [x (nth word i)]
          (if (compiler/run? x)
            (let [sigs (second x)
                  m (get modules (first sigs))]
              (when (and (:grid m) (every? undone sigs))
                (let [c (peek x)
                      neg (case (count c)
                            1 [(- (long (nth c 0)))]
                            2 [(- (long (nth c 0))) (- (long (nth c 1)))]
                            (mapv - c))
                      grid (:grid m)
                      inv-c (if (empty? (:modulo grid)) neg (compiler/within grid neg))]
                  (recur (dec i) (if (all-zero? inv-c) acc (free-modules-step modules acc (compiler/run sigs inv-c)))))))
            (when-let [u (get undone x)]
              (recur (dec i) (reduce #(free-modules-step modules %1 %2) acc u)))))))))

(defn- topo-entry
  "Bounded per-topology memo entry for non-grid, unguarded topologies (`identical?` on `:rewrites`, `:modules`, `:settled`, `:undone`)."
  [{:keys [grid normal-forms modules settled undone] :as known}]
  (when (and (nil? grid) (nil? (:shows normal-forms)) (nil? (:going? normal-forms)))
    (let [rw (:rewrites normal-forms)
          entries @topo-cache]
      (or (loop [i 0 n (count entries)]
            (when (< i n)
              (let [e (nth entries i)]
                (if (and (identical? rw (:rw e))
                         (identical? modules (:mods e))
                         (identical? settled (:settled e))
                         (identical? undone (:und e)))
                  e
                  (recur (inc i) n)))))
          (let [e {:rw rw :mods modules :settled settled :und undone
                   :inv (pure-cancel-map known)
                   :fm? (free-modules? known)
                   :on (atom {}) :off (atom {}) :between (atom {}) :way (atom {})}]
            (swap! topo-cache (fn [v]
                                (let [v (conj v e)]
                                  (if (> (count v) 32) (subvec v 1) v))))
            e)))))

(defn- cached-op [cache-atom k f]
  (let [m @cache-atom]
    (if-let [e (find m k)]
      (val e)
      (let [v (f)]
        (swap! cache-atom (fn [cm] (assoc (if (> (count cm) 8192) {} cm) k v)))
        v))))

;; -------------------------------------------------------- what the rules make of it

(defn- quicker "Where signals lead that have coordinates, for those who ask the rules." [{:keys [modules settled normal-forms]}] (when (seq settled) {:jump (partial compiler/jump modules (:shows normal-forms)) :settled settled}))
(defn rules-of "The rules that a frame has, without what follows from them." [known] (:rules (:normal-forms known)))
(defn whose "Which frame has these rules, nil if they are no one's yet." [known] (:frame-id (:normal-forms known)))
(defn- further "Where one comes from a place by what is gone after it, as the rules tell it (`rules/further`)." [known at way budget] (rules/further (:normal-forms known) at way budget (quicker known)))

(defn- undoing
  "What undoes each signal, {signal word}, as far as the rules tell: it has to do so everywhere, and
  before it as well as after it. If a word leads as far as one that can be undone, each of its
  signals may be undone by the others and what undoes that one."
  [known]
  (let [back? (fn [word] (empty? (:out (further known [] word 1000)))) sides (sort-by identity (fn [[u v] [u' v']] (rules/simpler (into u v) (into u' v'))) (mapcat (fn [{:keys [left right]}] [[(vec left) (vec right)] [(vec right) (vec left)]]) (rules-of known)))]
    (loop [undone {}]
      (let [more (reduce (fn [undone [u v]]
                           (if (or (every? undone u) (not-every? undone v)) undone
                               (let [back (into [] (mapcat undone) (rseq v))]
                                 (reduce (fn [undone i] (let [signal (nth u i) others (-> (subvec u (inc i)) (into back) (into (subvec u 0 i)))] (if (or (contains? undone signal) (not (back? (into [signal] others))) (not (back? (conj others signal)))) undone (assoc undone signal others))))
                                         undone (range (count u))))))
                         undone sides)]
        (if (= more undone) undone (recur more))))))

(defn- by-its-place
  "Which signals lead somewhere with some looks only, {signal #{look}}: those that no rule names that holds everywhere, and the others
  only as what comes first, so that it goes by what the place shows where the signal is given."
  [known]
  (let [{free true guarded false} (group-by rules/everywhere? (rules-of known)) further-on (into #{} cat (concat (mapcat (juxt :left :right) free) (mapcat (fn [{:keys [left right]}] [(rest left) (rest right)]) guarded)))]
    (reduce (fn [told [signal guard]] (update told signal (fnil into #{}) guard)) {} (for [{:keys [guard left right]} guarded side [left right] :let [signal (first side)] :when (and signal (not (contains? further-on signal)))] [signal guard]))))

(def ^:private so-many-places "Up to how many places it is told whether a frame is closed. With so many, one more or less is no matter." 200)

(defn- closed
  "How many places there are if signals always lead back to one of them, as in a ring,
  nil if there may be more, or if two of them may be one as not all that follows is known."
  [known grid names]
  (if-let [{:keys [modulo]} grid]
    (when (= (count modulo) (count (compiler/origin grid))) (reduce * (map second modulo)))
    (loop [seen #{[]} [at & more] [[]]]
      (cond (nil? at) (count seen)
            (or (not (:complete? known)) (< (long so-many-places) (count seen))) nil
            :else (let [ends (map #(further known at [%] 1000) names)] (when-not (some :open? ends) (let [on (into #{} (comp (map :out) (remove seen)) ends)] (recur (into seen on) (into (vec more) on)))))))))

(defn- laid
  "The topology that a frame has by its rules, with what is asked of it all the time:
  the `:grid` if there are coordinates for all that the rules name, which signals lead
  somewhere by them, `:names`, those that do so with some looks only, `:with-looks`
  {signal #{look}}, what undoes each, `:undone`, how many places there are if they are
  `:closed`, and its `:shape`. That is the same for all rules that say the same, as far
  as what follows from them is known: each word that can be made simpler and no part of
  which can, and the simplest one it leads to."
  [rules budget before]
  (let [{:keys [modules settled normal-forms] :as known} (compiler/compile-grid rules budget before)
        as-simple (fn [{:keys [left right where]}] (let [{:keys [out open?]} (further (assoc-in known [:normal-forms :shows] where) [] right 1000)] [left (if open? right out) where]))
        [module & others :as all] (distinct (vals modules)) grid (when-not others (not-empty (:grid module))) names (into #{} (remove (fn [signal] (empty? (:out (further known [] [signal] 1000))))) (keys modules))
        undone (undoing known)
        rs (rules-of known)
        g? (boolean (not-every? rules/everywhere? rs))
        asked-g (when g? (into #{} (comp (map :guard) (filter set?) (mapcat identity)) rs))]
    (assoc known :grid grid :names names :with-looks (not-empty (by-its-place known)) :undone undone :closed (closed known grid names)
           :guarded? g? :asked-guards asked-g
           :shape (or grid (into (into #{} (keep (comp not-empty :grid)) all) (comp (remove (fn [{:keys [left right]}] (contains? settled (or (first left) (first right))))) (map as-simple)) (vals (:rewrites normal-forms)))))))

(defn by-rules "The topology of a frame with some rules, and what follows from them as far as the budget goes." [frame-id & [rules budget]] (laid (rules/ruleset frame-id rules) (or budget 0) nil))
(defn with-rule "The next version of it, with one more rule." [known rule budget] (laid (rules/with-rule (:normal-forms known) rule 0) budget known))
(defn without "The next version of it, without the rules that have this as their provenance and all that rests on them." [known id budget] (laid (rules/without (:normal-forms known) id 0) budget known))
(defn for-frame "The topology of another frame with the same rules, that goes its own way from now on." [known frame-id] (update known :normal-forms rules/for-frame frame-id))

;; ------------------------------------------------------------------ places

(defn origin "The place where a frame begins." [{:keys [grid]}] (if grid (compiler/origin grid) []))

(defn way "A word that leads to a place: to some coordinates, or along a simple word. nil if there is none." [{:keys [grid modules undone] :as known} place]
  (if grid
    (compiler/straight undone grid place)
    (if-let [te (topo-entry known)]
      (cached-op (:way te) place
                 #(reduce (fn [word x] (if-let [on (if (compiler/run? x) (compiler/straight undone (:grid (modules (first (second x)))) (peek x)) [x])] (into word on) (reduced nil))) [] place))
      (reduce (fn [word x] (if-let [on (if (compiler/run? x) (compiler/straight undone (:grid (modules (first (second x)))) (peek x)) [x])] (into word on) (reduced nil))) [] place))))

(defn- by-word "A place as the simple word that it is: coordinates are a single run." [{:keys [grid modules]} place]
  (cond (nil? grid) place (every? zero? place) [] :else [(compiler/run (:signals (first (vals modules))) place)]))

(defn- as-place "The place that a simple word is, nil if there is none on the grid, as no rule tells where some signal leads." [{:keys [grid] :as known} word]
  (cond (nil? grid) word (empty? word) (origin known) (and (nil? (next word)) (compiler/run? (peek word))) (peek (peek word))))

(defn names?
  "Whether a signal leads somewhere by the rules, from a place that shows the `look` if it is told. If not it is a link: it
  led there from here, and that says nothing of other places."
  [{:keys [names with-looks]} signal & [look]]
  (and (contains? names signal) (or (nil? look) (nil? (get with-looks signal)) (contains? (get with-looks signal) look))))
(defn naming "Of the rules only what tells which signals they name (`names?`)." [known] (select-keys known [:names :with-looks]))

(defn leads
  "Where a signal leads from a place, by the rules. nil if it is a link, or if it goes by what places show
  and no rule tells it of one like this. `:unknown` if that is not told within the budget, or if it is not known
  what some place shows (`showing`)."
  ([known at signal] (leads known at signal enough))
  ([{:keys [grid normal-forms with-looks names] :as known} at signal budget]
   (cond (not (contains? names signal)) nil
         grid (if (<= (long budget) 0)
                :unknown
                (if (:by-look grid)
                  (compiler/step grid at signal (some-> (:shows normal-forms) (as-> shows (shows (by-word known at)))))
                  (compiler/step grid at signal)))
         :else (if-let [te (and (pos? (long budget)) (topo-entry known))]
                 (cond
                   (:fm? te) (free-modules-step (:mods te) at signal)
                   (:inv te) (if (and (pos? (count at)) (= signal (get (:inv te) (peek at))))
                               (pop at)
                               (conj at signal))
                   :else (let [{:keys [out open?]} (further known at [signal] budget) told? (get with-looks signal) looks (when told? (some-> (:shows normal-forms) (as-> shows (shows at))))]
                           (cond open? :unknown (or (nil? told?) (and (seq looks) (every? told? looks))) out (or (empty? looks) (some told? looks)) :unknown :else nil)))
                 (let [{:keys [out open?]} (further known at [signal] budget) told? (get with-looks signal) looks (when told? (some-> (:shows normal-forms) (as-> shows (shows at))))]
                   (cond open? :unknown (or (nil? told?) (and (seq looks) (every? told? looks))) out (or (empty? looks) (some told? looks)) :unknown :else nil))))))

(defn along "Where a way leads from a place by the rules, nil unless they tell that of each signal of it (`leads`)." [known at way]
  (reduce (fn [at signal] (let [to (leads known at signal)] (if (contains? #{nil :unknown} to) (reduced nil) to))) at way))

(defn guarded? "Whether some of its rules hold with some looks only, so that it matters what is shown (`showing`)." [known]
  (if (contains? known :guarded?) (:guarded? known) (boolean (not-every? rules/everywhere? (rules-of known)))))
(defn asked-guards "Guard looks named by guarded rules of `known`, nil if none." [known]
  (if (contains? known :asked-guards)
    (:asked-guards known)
    (when (guarded? known) (into #{} (comp (map :guard) (filter set?) (mapcat identity)) (rules-of known)))))
(defn showing "The topology as its rules hold if `looks-at` tells which looks a place may have, #{look}, nil if that is not known. If all of them hold everywhere it is the same." [known looks-at]
  (if (guarded? known) (update known :normal-forms rules/showing (fn [word] (some-> (as-place known word) looks-at))) known))
(defn leads-showing
  "Where `signal` leads from `at` when `looks-at` tells which looks a place may have, skipping
  `showing` map wrapping on guarded grids or when `signal` is unnamed."
  [{:keys [grid names] :as known} at signal looks-at]
  (cond (not (contains? names signal)) nil
        grid (if (:by-look grid)
               (compiler/step grid at signal (looks-at at))
               (compiler/step grid at signal))
        (guarded? known) (leads (showing known looks-at) at signal)
        :else (leads known at signal)))

(defn seen-from
  "The topology at a place from where some places are known, by the way there and the
  looks they may have, {word #{look}}: [] is the place itself."
  [known shown]
  (update known :normal-forms rules/seen-from shown (quicker known)))

(defn normalize
  "The simplest way to where a way from the origin leads, or the best one that was
  found if the rules are not `:complete?` for it, and which rules that rests on."
  [{:keys [modules normal-forms undone] :as known} way budget]
  (let [{:keys [out from steps open? left]} (further known [] way budget)
        [words found?] (reduce (fn [[words found?] x] (if (compiler/run? x) (let [[_ [signal] at] x module (modules signal) way (compiler/way-to module at left)] [(into words (or way (compiler/straight undone (:grid module) at))) (and found? (some? way))]) [(conj words x) found?])) [[] true] out)]
    {:word words :complete? (and (not open?) found? (rules/decided? normal-forms way (quicker known))) :proof {:from from :steps steps}}))

(defn equivalent? "Whether two ways lead to the same place by the rules: true, false, or :unknown." [known u v budget] (rules/equivalent? (:normal-forms known) u v budget (quicker known)))

(defn same? "Whether two frames have the same places, by their rules." [known other] (or (identical? known other) (= (:shape known) (:shape other))))

(defn- holds "Whether a rule holds by what is known of a frame, where its signals are `called` otherwise: true, false, or `:unknown`. If it holds with some looks only that is asked where these are shown." [known called {:keys [guard left right] :as rule}]
  (equivalent? (if (rules/everywhere? rule) known (seen-from known {[] guard})) (mapv called left) (mapv called right) 1000))
(defn- so-by? "Whether it is known that a rule holds (`holds`)." [known called rule] (true? (holds known called rule)))

(defn adds-to? "Whether the rules of some frame say all that those of another do, and more." [{:keys [shape] :as known} other]
  (and (not= shape (:shape other)) (every? (partial so-by? known identity) (rules-of other))))

(defn may-replace?
  "Whether the rules of some frame may take the place of those of another: they say all that those do, and more
  (`adds-to?`), or say of what those hold everywhere that it holds with some looks."
  [known other]
  (or (adds-to? known other)
      (and (guarded? known) (not (same? known other))
           (let [looks (distinct (mapcat :guard (remove rules/everywhere? (rules-of known)))) holds? (fn [rule] (or (so-by? known identity rule) (some #(so-by? known identity (assoc rule :guard #{%})) looks)))]
             (every? (partial some holds?) (vals (group-by :provenance (rules-of other))))))))

(defn grid
  "How far each signal leads, `:moves`, and where that begins again, `:modulo`, if no
  order matters and what is said besides is said of signals that can be undone. Else
  there are no coordinates, {}."
  [known]
  (or (:grid known) {}))

(defn says
  "What has to be said of the rules, as short as can be, by whichever rules it is
  known: the words that lead back, `:back`, and for how many pairs of signals it has to be said
  that their order does not matter, `:either`. If there are any it is told
  which words lead back in one order only, `:round`, which others lead to the `:same` place,
  [left right], and which do so where some looks are shown, `:guarded` [left right looks]."
  [{:keys [modules normal-forms]}]
  (let [by-words (fn [rules signals] ; some hold with some looks only, and there are no coordinates
                   (let [{free true guarded false} (group-by rules/everywhere? (map #(dissoc % :frame-id) rules)) {:keys [settled] :as others} (by-rules nil free enough)]
                     (merge (says others) (rules/said normal-forms guarded signals enough (if (seq settled) (rules/ruleset nil free enough) (:normal-forms others))))))]
    (reduce (fn [told more] (-> (merge-with into told (dissoc more :either)) (update :either + (:either more)))) {:back [] :either 0}
            (for [{:keys [rules signals grid] :as module} (distinct (vals modules))] (if (or grid (every? rules/everywhere? rules)) (compiler/said module normal-forms) (by-words rules signals))))))

(defn more? "Whether a frame may have more places than so many. Without rules there is one, and a ring has as many as it is long." [{:keys [closed]} n] (or (nil? closed) (< (long n) (long closed))))

;; ---------------------------------------------------- how one lies in another

(defn renames? "Whether signals are called otherwise in the frame that something lies in." [by] (map? by))
(defn called "What a signal is called in the frame that something lies in." [by signal] (if (map? by) (get (:signals by) signal signal) signal))
(defn named? "Whether it is known what a signal is called there. If the others are called otherwise it may be anything." [by signal] (or (not (map? by)) (contains? (:signals by) signal)))
(defn rules-in "The rules by which the places of something are called that lies in a frame." [known by] (if (map? by) (:source by) known))

(defn- lies "Where a place lies: where the way to it leads from the origin, by the names of the frame that it lies in." [known {:keys [source origin signals]} place]
  (when-let [way (way source place)] (along known origin (map #(get signals % %) way))))

(defn on "Where a place lies if the origin lies at `by`." [{:keys [grid] :as known} at by]
  (cond (nil? by) at
        (map? by) (lies known by at)
        grid (let [to (case (count at)
                        2 [(+ (long (nth at 0)) (long (nth by 0))) (+ (long (nth at 1)) (long (nth by 1)))]
                        1 [(+ (long (nth at 0)) (long (nth by 0)))]
                        (mapv + at by))]
               (if (empty? (:modulo grid)) to (compiler/within grid to)))
        :else (if-let [te (topo-entry known)]
                (cond
                  (and (:fm? te) (< (count at) 5000)) (free-modules-append (:mods te) by at)
                  (and (:inv te) (< (count at) 5000)) (free-append (:inv te) by at)
                  :else (cached-op (:on te) [by at] #(:out (further known by at enough))))
                (:out (further known by at enough)))))

(defn- back "The way that undoes a way, nil if there is none." [{:keys [undone]} way]
  (when way (let [ways (map undone (rseq way))] (when (every? some? ways) (into [] cat ways)))))

(declare inverse)

(defn off "The place that lies at `at` if the origin lies at `by`, nil if that is not told. It may be one before the origin, to which no `way` leads: a frame begins where it was begun." [{:keys [grid] :as known} at by]
  (cond (nil? by) at
        (map? by) (when-let [back (inverse known by)] (on (:source by) at back))
        grid (let [to (case (count at)
                        2 [(- (long (nth at 0)) (long (nth by 0))) (- (long (nth at 1)) (long (nth by 1)))]
                        1 [(- (long (nth at 0)) (long (nth by 0)))]
                        (mapv - at by))]
               (if (empty? (:modulo grid)) to (compiler/within grid to)))
        :else (if-let [te (topo-entry known)]
                (cond
                  (and (:fm? te) (< (count at) 5000))
                  (when-let [inv-by (free-modules-inv (:mods te) (:und te) by)]
                    (free-modules-append (:mods te) inv-by at))
                  (and (:inv te) (< (count at) 5000))
                  (when-let [b (back known (way known by))]
                    (free-append (:inv te) (free-append (:inv te) [] b) at))
                  :else (cached-op (:off te) [by at] #(when-let [b (back known (way known by))] (:out (further known (:out (further known [] b enough)) at enough)))))
                (when-let [back (back known (way known by))] (:out (further known (:out (further known [] back enough)) at enough))))))

(defn inverse "How a frame lies in what lies in it, nil if that is not told." [known by]
  (cond (nil? by) nil
        (map? by) (let [{:keys [source origin]} by signals (into {} (map (fn [[signal name]] [name signal])) (:signals by)) way (back known (way known origin))]
                    (when-let [from (when way (along source (holon.columns.frame-topology/origin source) (map signals way)))] {:source known :origin from :signals signals}))
        :else (off known (origin known) by)))

(defn way-from "A word that leads from one place to another, nil if none is told: the way to the first one may be one that can not be undone." [known from to]
  (when-let [at (off known to from)] (way known at)))

(defn then "How something lies in a frame if it lies like that in what lies there." [known by there]
  (cond (nil? by) there (nil? there) by
        (or (map? by) (map? there)) {:source (rules-in (rules-in known there) by) :origin (on known (if (map? by) (:origin by) by) there)
                                     :signals (into {} (map (fn [signal] [signal (called there (called by signal))])) (keys (:signals (if (map? by) by there))))}
        :else (on known by there)))

(defn between
  "Where the origin lies if one place lies at another, nil if that is not told: the
  way from the origin may be one that can not be undone."
  [{:keys [grid] :as known} at to]
  (if grid
    (let [d (case (count at)
              2 [(- (long (nth to 0)) (long (nth at 0))) (- (long (nth to 1)) (long (nth at 1)))]
              1 [(- (long (nth to 0)) (long (nth at 0)))]
              (mapv - to at))]
      (if (empty? (:modulo grid)) d (compiler/within grid d)))
    (if-let [te (topo-entry known)]
      (cond
        (:fm? te) (when-let [inv-at (free-modules-inv (:mods te) (:und te) at)]
                    (free-modules-append (:mods te) to inv-at))
        (:inv te) (when-let [b (back known (way known at))]
                    (free-append (:inv te) to b))
        :else (cached-op (:between te) [at to] #(when-let [b (back known (way known at))] (:out (further known to b enough)))))
      (when-let [back (back known (way known at))] (:out (further known to back enough))))))

(defn origins
  "Where the origin may lie if one place lies at another: as told, or else at some of
  those that are known."
  [known at to places]
  (if-let [by (between known at to)] [by] (filterv #(= to (on known at %)) places)))

(defn shift-places
  "For each candidate shift in `shifts`, returns `{shift {at there}}` for all `at` in `q-keys`
  with `there = (on known at shift)` in `table`. When `known` is invertible and `shifts` outnumbers
  `table`, computes via `between` over `q-keys x table` in O(|Q|*|T|) instead of O(|S|*|Q|)."
  [{:keys [grid] :as known} shifts q-keys table]
  (let [n-s (count shifts)
        n-t (count table)
        te (when-not grid (topo-entry known))
        direct (fn []
                 (cond
                   grid
                   (let [no-mod? (empty? (:modulo grid))]
                     (reduce (fn [acc shift]
                               (let [ps (reduce (fn [m at]
                                                  (let [there (cond
                                                                (nil? shift) at
                                                                (map? shift) (lies known shift at)
                                                                :else (let [to (case (count at)
                                                                                 2 [(+ (long (nth at 0)) (long (nth shift 0))) (+ (long (nth at 1)) (long (nth shift 1)))]
                                                                                 1 [(+ (long (nth at 0)) (long (nth shift 0)))]
                                                                                 (mapv + at shift))]
                                                                        (if no-mod? to (compiler/within grid to))))]
                                                    (if (contains? table there) (assoc m at there) m)))
                                                {} q-keys)]
                                 (assoc acc shift ps)))
                             {} shifts))

                   (:fm? te)
                   (let [mods (:mods te)]
                     (reduce (fn [acc shift]
                               (let [ps (reduce (fn [m at]
                                                  (let [there (cond
                                                                (nil? shift) at
                                                                (map? shift) (lies known shift at)
                                                                :else (free-modules-append mods shift at))]
                                                    (if (contains? table there) (assoc m at there) m)))
                                                {} q-keys)]
                                 (assoc acc shift ps)))
                             {} shifts))

                   :else
                   (reduce (fn [acc shift]
                             (let [ps (reduce (fn [m at]
                                                (let [there (on known at shift)]
                                                  (if (contains? table there) (assoc m at there) m)))
                                              {} q-keys)]
                               (assoc acc shift ps)))
                           {} shifts)))]
    (if (<= n-s n-t)
      (direct)
      (cond
        grid
        (let [s-set (set shifts)
              t-keys (vec (keys table))
              no-mod? (empty? (:modulo grid))
              init (zipmap shifts (repeat {}))]
          (reduce (fn [acc at]
                    (let [d (count at)]
                      (reduce (fn [acc to]
                                (let [raw (case d
                                            2 [(- (long (nth to 0)) (long (nth at 0))) (- (long (nth to 1)) (long (nth at 1)))]
                                            1 [(- (long (nth to 0)) (long (nth at 0)))]
                                            (mapv - to at))
                                      sh (if no-mod? raw (compiler/within grid raw))]
                                  (if (contains? s-set sh)
                                    (assoc-in acc [sh at] to)
                                    acc)))
                              acc t-keys)))
                  init q-keys))

        :else
        (if-not (:fm? te)
          (direct)
          (let [mods (:mods te)
                und (:und te)
                invs (loop [qs (seq q-keys) out (transient [])]
                       (if (nil? qs)
                         (persistent! out)
                         (let [at (first qs)]
                           (if-let [ia (free-modules-inv mods und at)]
                             (recur (next qs) (conj! out [at ia]))
                             nil))))]
            (if-not invs
              (direct)
              (let [s-set (set shifts)
                    t-keys (vec (keys table))
                    init (zipmap shifts (repeat {}))]
                (reduce (fn [acc [at inv-at]]
                          (reduce (fn [acc to]
                                    (let [sh (free-modules-append mods to inv-at)]
                                      (if (contains? s-set sh)
                                        (assoc-in acc [sh at] to)
                                        acc)))
                                  acc t-keys))
                        init invs)))))))))

(defn single-origins-by-at
  "When `known` is invertible (`grid` or invertible `free-modules`), returns a function `(fn [at] (fn [to] shift))`
  that precomputes `inv(at)` once per `at`, else nil."
  [{:keys [grid] :as known}]
  (cond
    grid
    (let [no-mod? (empty? (:modulo grid))]
      (fn [at]
        (let [d (count at)]
          (if (and no-mod? (= d 2))
            (let [ax (long (nth at 0)) ay (long (nth at 1))]
              (fn [to] [(- (long (nth to 0)) ax) (- (long (nth to 1)) ay)]))
            (fn [to]
              (let [raw (case d
                          2 [(- (long (nth to 0)) (long (nth at 0))) (- (long (nth to 1)) (long (nth at 1)))]
                          1 [(- (long (nth to 0)) (long (nth at 0)))]
                          (mapv - to at))]
                (if no-mod? raw (compiler/within grid raw))))))))

    :else
    (when-let [te (topo-entry known)]
      (when (:fm? te)
        (let [mods (:mods te)
              und (:und te)]
          (fn [at]
            (when-let [inv-at (free-modules-inv mods und at)]
              (fn [to] (free-modules-append mods to inv-at)))))))))

(defn again "A place as it is called once more, or less, is known, nil if its way has a signal of which it is not told on a grid where that leads." [before now place budget]
  (when-let [way (way before place)]
    (if (:grid now) (along now (origin now) (remove #(and (contains? (:modules now) %) (not (names? now %))) way)) (:out (further now [] way budget)))))

;; -------------------------------------------------------------------- steps

(defn- mostly "What came of a signal at a place most often, as far as it may show that now." [table place signal shown]
  (let [outs (reduce-kv (fn [sum [look s] outs] (if (and (= s signal) (some? look) (contains? (get shown place #{look}) look)) (merge-with + sum outs) sum)) {} (get table place))] (when (seq outs) (key (apply max-key val outs)))))

(defn- seen "The rules as they hold by what is shown, {place #{look}}." [known shown] (if (empty? shown) known (seen-from known (update-keys shown #(way known %)))))

(defn- led
  "Where a signal led by what came of it there most often, else by the rules."
  [place came by-rules]
  (cond (and (vector? came) (= :to (first came))) (let [[_ frame at] came] {:place at :frame frame :status :moved})
        (and (some? came) (not (contains? #{:step :out} came))) {:place place :status :blocked}
        :else (if-let [to (by-rules)] {:place to :status :moved} {:place nil :status :unknown})))

(defn went "Where a signal leads, as `step` tells it, without what that rests on." [{:keys [rules table]} place signal shown budget]
  (led place (mostly table place signal shown) #(let [to (leads (seen rules shown) place signal budget)] (when-not (= :unknown to) to))))

(defn step
  "Where a signal leads from a place of a frame `{:rules :table}`: by what came of it
  there most often, else by the rules, `shown` {place #{look}} being what is shown
  now. `:moved`, `:blocked` if it stayed, or `:unknown`. If it is a way into another
  frame, `:frame` tells which. The rules that this rests on are its `:proof`."
  [{:keys [rules table]} place signal shown budget]
  (let [known (seen rules shown) to (leads known place signal budget) to (when-not (= :unknown to) to) came (mostly table place signal shown) told (led place came (constantly to))]
    (assoc told :proof (if (and to (= to (:place told)) (or (nil? came) (= :step came))) (select-keys (further known (by-word rules place) [signal] budget) [:from :steps]) {:from #{} :steps []}))))

;; ---------------------------------------------------------------- alignments

(defn- namings
  "What the signals of one frame may be called in another one, so that all its rules
  hold there: [[{signal name} ..] all?]. No two are called the same. If the budget
  did not do, or if it is not known of some names whether they fit, that is not `all?`."
  [source target budget]
  (let [names (vec (sort-by str (keys (:modules target)))) signals (vec (sort-by str (keys (:modules source)))) place (zipmap signals (range)) apart? (compiler/apart (rules-of target))
        ;; each rule is asked as soon as all of its signals have a name
        due (group-by (fn [{:keys [left right]}] (reduce max -1 (map place (concat left right)))) (rules-of source))
        size (fn [rules] (reduce + 1 (map #(+ (count (:left %)) (count (:right %))) rules)))
        fits (fn [called] (reduce (fn [so-far {:keys [left right] :as rule}]
                                    (let [holds? (holds target called rule)]
                                      (cond (true? holds?) so-far (or (false? holds?) (apart? (mapv called left) (mapv called right))) (reduced false) :else :unknown)))
                                  true (due (dec (count called)))))]
    ;; those of which something is not known come last. If one of them gets through nobody knows whether it fits
    (loop [sure (list {}) open () all [] left (long budget)]
      (let [called (or (first sure) (first open))]
        (cond (nil? called) [all true]
              (neg? left) [all false]
              (= (count called) (count signals)) (if (seq sure) (recur (rest sure) open (conj all called) left) [all false])
              :else (let [i (count called) with (map #(assoc called (nth signals i) %) (remove (set (vals called)) names)) {fit true unsure :unknown} (group-by fits with) left (- left (* (count with) (long (size (due i)))))]
                      (if (seq sure) (recur (into (rest sure) fit) (into open unsure) all left)
                          (recur sure (-> (rest open) (into fit) (into unsure)) all left))))))))

(defn- one-place? "Whether two names are known to be of one place. They may be if not all has followed yet." [{:keys [grid complete?] :as known} at other]
  (or (= at other) (boolean (when-not (or grid complete? (nil? at) (nil? other)) (let [[u v] (map (partial way known) [at other])] (and u v (true? (equivalent? known u v 1000))))))))

(defn- ways-agree?
  "Whether each way that was seen to lead somewhere in a frame leads to the same
  place where it lies, as far as it was gone there as well."
  [source target by]
  (let [[here there] (map (comp whose :rules) [source target]) lie (partial lies (:rules target) by) ends (fn [outs] (into #{} (comp (filter vector?) (map #(subvec % 1))) (keys outs)))]
    (every? (fn [[at rows]]
              (let [known (get (:table target) (lie at))]
                (every? (fn [[[look signal] outs]]
                          (let [came (get known [look (called by signal)])]
                            (or (empty? came) (every? (fn [[frame to]] (let [end (if (= frame here) [there (lie to)] [frame to])] (or (nil? (peek end)) (some (fn [[frame at]] (and (= frame (first end)) (if (= frame there) (one-place? (:rules target) at (peek end)) (= at (peek end))))) (ends came))))) (ends outs)))))
                        rows)))
            (:table source))))

(defn- ways-to-lie
  "The ways to lay one frame in another, and whether these are all: see `alignments`."
  [source target seeds budget]
  (let [known (:rules source) there (:rules target) seeds (vec seeds) [all done?] (namings known there budget) places (distinct (cons (origin there) (keys (:table target))))]
    [(->> (for [signals all :let [seeds (mapv (fn [[at to]] [at to (lies there {:source known :origin (origin there) :signals signals} at)]) seeds)] by (distinct (mapcat (fn [[_ to at]] (when at (origins there at to places))) seeds))]
            {:source known :origin by :signals signals :seeds (into {} (for [[at to is] seeds :when (and is (one-place? there to (on there is by)))] [at to]))})
          (filter #(ways-agree? source target %)) (sort-by (comp - count :seeds)) (mapv #(assoc % :target there)))
     done?]))

(defn alignments
  "The ways to lay one frame, `{:rules :table}`, in another so that some of the
  `seeds` hold, {place place-there}: those with the most of them first. Each is told
  by where its `:origin` lies and what its `:signals` are called there. All rules of
  the one hold in the other then, and ways that were seen to lead somewhere lead to
  the same place. What does not go together is not mixed, each stays by itself."
  [source target seeds budget]
  (first (ways-to-lie source target seeds budget)))

(defn apply-alignment
  "Where a place of one frame lies in the other, also one that is known in neither.
  `:unknown` unless all ways that are left to lay it there agree."
  [{:keys [all]} place]
  (let [[to & others] (distinct (map #(lies (:target %) % place) all))] (if (or (nil? to) others) :unknown to)))

(defn- agreed "What all of some alignments tell." [source all complete?]
  (let [same (fn [tells] (when (and (seq all) (apply = (map tells all))) (tells (first all)))) lie {:all all}]
    {:places (into {} (for [at (keys (:table source)) :let [to (apply-alignment lie at)] :when (not= :unknown to)] [at to])) :origin (same :origin) :signals (into {} (for [signal (keys (:signals (first all))) :let [name (same #(get (:signals %) signal))] :when name] [signal name]))
     :complete? complete? :proof {:from (into #{} (mapcat :provenance) (mapcat (comp rules-of key) (group-by :target all)))} :all all}))

(defn align
  "How one frame lies in another if some of its places lie where the `seeds` say,
  {place place-there}: as far as all ways to lay it so agree. It is `:complete?` if
  only one is left."
  [source target seeds budget]
  (let [[all done?] (ways-to-lie source target seeds budget) fit (filterv #(= (count seeds) (count (:seeds %))) all)]
    (agreed source (if (empty? seeds) [] fit) (and done? (pos? (count seeds)) (= 1 (count fit))))))

(defn followed-by
  "How one frame lies in a third one by how it lies in a second one and that in the third."
  [first-one next-one]
  (let [all (vec (distinct (for [a (:all first-one) b (:all next-one)] (assoc (then (:target b) (dissoc a :target :seeds) (dissoc b :target :seeds)) :target (:target b) :seeds {}))))]
    (agreed {:table (:places first-one)} all (and (:complete? first-one) (:complete? next-one)))))

;; ------------------------------------------------------------------ places as codes

(def code-size "How many bits the code of a place has, and how many of them are active." {:width 1024 :active 20})

;; A place is called by a number that says nothing of where it is. It gets one when a guess
;; has the agent there and it has none yet, and is that for good: coordinates change when rules
;; are compiled again, and by the number it is found as well then. Where the agent was seen the
;; number is that of the moment. Of a place that it only came to in the dark it is below zero, and a way
;; there from another one is told, until it is seen. Two that turn out to be one have the older number,
;; and the other one leads there too. Nothing is thrown away for that: if they are two after all, each has its own.

(def no-cells "The numbers of all places in the order they were given, `:ids`, how some are found: `:ways` {id [id-from signals]},
  and those that only what is not likely ever asked for, `:loose`: they come after all others. So many were found by a way so far, `:led`." {:ids [] :ways {} :loose [] :led 0})

(defn new-cell "With one more number: for where the agent was at a `moment`, or for where a `way` leads."
  ([cells moment] (update cells :ids conj moment))
  ([{:keys [led] :as cells} _ way] (let [led (inc (long led)) id (- led)] (-> cells (assoc :led led) (update :ids conj id) (assoc-in [:ways id] way)))))

(defn all-ids "All numbers, the older one first of two that are one." [{:keys [ids loose]}] (into ids loose))

(defn settled-cell "With one that is not `:loose` any more." [cells id] (if (some #{id} (:loose cells)) (-> cells (update :ids conj id) (update :loose (partial into [] (remove #{id})))) cells))

(defn without-cells "Without some that nothing needs. One that others are found from stays, and no number is given twice." [{:keys [ids ways loose] :as cells} gone]
  (let [gone (reduce disj (set gone) (map first (vals (reduce dissoc ways gone))))] (assoc cells :ids (into [] (remove gone) ids) :ways (reduce dissoc ways gone) :loose (into [] (remove gone) loose))))

(defn corresponding
  "Which number is which place now, if `at` tells the place of a number and nil where none is known:
  `:cell->key` {id place}, the other way round `:key->cell`, and those that are one with an older one, `:merged` {id older}."
  [cells at]
  (reduce (fn [known id] (if-let [place (at id)]
                           (let [older (get-in known [:key->cell place])] (cond-> (assoc-in known [:cell->key id] place) older (assoc-in [:merged id] older) (nil? older) (assoc-in [:key->cell place] id)))
                           known)) {:cell->key {} :key->cell {} :merged {}} (all-ids cells)))

(defn cell->sdr
  "The code of a place for the memories of a column, a sorted vector of active bits. It
  is drawn from the number that the place has for good and from nothing else, not from the frame either, as that
  may turn out to be a part of another one. So two places that
  are near each other share no more bits than any other two. A way to where the agent never was is no
  number, and what was learned by it would be lost once it comes there, so it has no code.

  A number is of one map, and so is its code. Who mixes places of several maps has to
  put the column before the name."
  [[_ cell :as place]]
  (when-not (int? cell) (throw (ex-info "This place has no number yet" {:place place})))
  (let [{:keys [width active]} code-size
        drawn (reduce (fn [drawn letter] (rng/set-state! drawn (bit-xor (rng/next-long! drawn) (long (int letter))))) (rng/make-rng 0) (canonical/canonical-edn cell))]
    (vec (sort (rng/sample-indices drawn width active)))))
