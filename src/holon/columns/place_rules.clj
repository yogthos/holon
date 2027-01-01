(ns holon.columns.place-rules
  "What signals do at a place, and what a place shows: how likely each outcome is, by
  what is known of the place, of what stands there, and of the signal anywhere.

  All that is known of a place are its rows, {[look signal] {outcome times}}: what came
  of a signal while the place showed a look. An outcome is

  - a look: the agent stayed, and this is what the place showed then;
  - `:step`: it went where the rules of the frame lead (`frame-topology`);
  - `[:to frame place]`: it went anywhere else;
  - `:out`: it was gone, and nobody told where to.

  `[nil ::first]` tells what the place showed when the agent came for the first time in
  a visit, `[look nil]` what it showed when the agent came back to it, and `[nil ::left]`,
  as long as that is not known yet, how the agent left it. A signal that was given
  somewhere else may do something here as well. That is told by a row of its own once the agent
  comes back and sees it, `[look [::from moment]]`, a moment telling which one it is and where
  it was given (`reached`). If several came since then nobody saw which of them did what. The row
  has them all, `[look [::from moment ..]]`, and only tells what came of them together (`several?`).

  The agent shows something itself (`senses`), and what a signal does may depend on it. So
  a row also has what the agent showed when the signal came, [look signal had]. What the
  signal did to that is told by a row of its own, [[look sense was] signal others], with what
  the agent showed after it by one sense as the outcome. What a signal brings besides, like
  something to eat, is told by a row for each such thing, [[look what] signal had]. That may be by
  chance where all else is not, so how sure it is, is learned for each. Which of what it `had` made the
  difference, if any, is asked of all rows of a place that are of the same look and signal
  (`guarded-cost`). It may as well depend on what another place shows. If it does is asked in
  the same way, and that is in what it `had` as `[::there moment]`, a moment telling which one.

  If several senses tell what a place shows a look is {sense look}, of all that told something, and the
  rows are asked for in parts (`parted`), one for each sense: [[::at sense was] signal others], as those of the
  agent, and [[:stay] signal others] for whether it stayed at all. What another sense told before is
  one of the others by `[::at sense]`, and what one that comes before it in order tells now by `[::now sense]`. So a
  sense that told nothing is not in it, and all others count. How much a sense goes by what another one tells now,
  wherever it is, is learned, `:goes-by`: then it tells that once more, and nothing of the place.

  A row is not a rule that holds or does not. How sure it is what comes of a signal is
  told by how often it came. What a place does not tell yet, the frame that stands there
  does, and what that does not tell, what the signal does anywhere (`anywhere`). Nothing
  is kept here: who files what was sensed has the rows (`frames`)."
  (:require [holon.columns.frame-topology :as topology]
            [holon.columns.senses :as senses]
            [holon.free-energy :as fe]
            [jolt.native :refer [defnative native]]))

;; --------------------------------------------------------------- rows and outcomes

(defn plus
  "The table with what `rows` tell, or without it if `sign` is -1."
  [table rows sign]
  (reduce-kv (fn [table row outs]
               (let [now (reduce-kv (fn [o out n] (let [c (+ (long (get o out 0)) (* (long sign) (long n)))] (if (zero? c) (dissoc o out) (assoc o out c)))) (get table row {}) outs)]
                 (if (empty? now) (dissoc table row) (assoc table row now))))
             table rows))

(defn row "The row of a place for a signal that came while it showed the look and the agent `had` that." [look signal had] (if (empty? had) [look signal] [look signal had]))
(defn bare "A row without what the agent showed, by which those go together that only differ in that." [row] (if (= 3 (count row)) (subvec row 0 2) row))
(defn of-agent? "Whether a row tells what became of the agent, and not of the place." [[look]] (and (vector? look) (= 3 (count look)) (not= ::at (first look))))
(defn of-place? "Whether a row tells what one of several senses tells of the place (`in-parts`)." [[look]] (and (vector? look) (= ::at (first look))))
(defn brings? "Whether a row tells what a signal brought." [[look]] (and (vector? look) (= 2 (count look))))
(defn by-had "The rows that go together, with what came by what the agent showed: {[look signal] {had outs}}." [rows]
  (reduce-kv (fn [m row outs]
               (let [b (bare row)
                     h (nth row 2 nil)
                     prev (get m b)]
                 (assoc m b (assoc (or prev {}) h outs))))
             {} rows))
(defn alone? "Whether what a signal does is only told by what the place shows, that by one sense, and rows have nothing else." [{:keys [its-own ties] :as state}]
  (and (empty? its-own)
       (not (senses/several? state))
       (or (empty? ties)
           (loop [s (seq ties)]
             (if (nil? s)
               true
               (if (= :asks (first (first s)))
                 false
                 (recur (next s))))))))
(defn- of-other? "Whether something that the agent `had` is what another place shows, and nothing of its own." [sense] (vector? sense))
(defn- here "Which sense of the same place it is that something the agent `had` tells of, if it does." [sense] (when (and (vector? sense) (contains? #{::at ::now} (first sense))) (peek sense)))
(defn- looks-known "How many looks there are of something that the agent `had`." [state sense] (senses/how-many state (or (here sense) (when-not (of-other? sense) sense))))
(defn now? "Whether that is what another sense of the place tells now." [sense] (and (vector? sense) (= ::now (first sense))))
(defn- asked-by "By what it may differ what comes of a signal: by all senses of the agent, by what other ones told of the place before, and by other places." [{:keys [its-own]} hads]
  (reduce (fn [acc had]
            (if (empty? had)
              acc
              (reduce-kv (fn [s k _]
                           (if (and (of-other? k) (not (now? k)))
                             (conj s k)
                             s))
                         acc had)))
          (set its-own) hads))
(defn- as-place-outs "Outcomes for the place model: any `senses/same?` marker counts as `:other`." [outs]
  (if (some senses/same? (keys outs))
    (reduce-kv (fn [m out n] (update m (if (senses/same? out) :other out) (fnil + 0) n)) {} outs)
    outs))
(defn has-now-key? [m]
  (and (some? m) (reduce-kv (fn [_ k _] (if (now? k) (reduced true) false)) false m)))

(defn- strip-now-keys
  "Removes `now?` keys from `h`, returning nil when all keys were `now?`, or `h` unchanged when none are present."
  [h]
  (when (some? h)
    (if (empty? h)
      h
      (let [any-now? (volatile! false)
            any-plain? (volatile! false)]
        (reduce-kv (fn [_ k _]
                     (if (now? k) (vreset! any-now? true) (vreset! any-plain? true))
                     nil)
                   nil h)
        (cond
          (not @any-now?) h
          (not @any-plain?) nil
          :else (persistent! (reduce-kv (fn [m k v] (if (now? k) m (assoc! m k v))) (transient {}) h)))))))

(defn- has-same-key? [outs]
  (reduce-kv (fn [_ k _] (if (senses/same? k) (reduced true) false)) false outs))

(defn- before-now "What came of a row, {had outs}, without what other senses tell now." [by-had]
  (if (reduce-kv (fn [_ had outs]
                   (if (or (and had (has-now-key? had)) (has-same-key? outs))
                     (reduced false)
                     true))
                 true by-had)
    by-had
    (reduce-kv (fn [m had outs]
                 (let [h (when had
                           (if (has-now-key? had)
                             (not-empty (reduce-kv (fn [acc k v] (if (now? k) acc (assoc acc k v))) {} had))
                             had))
                       o (if (has-same-key? outs) (as-place-outs outs) outs)]
                   (if (contains? m h)
                     (assoc m h (merge-with + (get m h) o))
                     (assoc m h o))))
               {} by-had)))
(defn led-by "The row that tells where a signal leads from a place (`in-parts`)." [[look signal :as row]] (if (map? look) [[:stay] signal] (bare row)))
(defn from? "Whether a signal was given somewhere else than where it did something." [signal] (and (vector? signal) (= ::from (first signal))))
(defn several? "Whether a row tells what came of several such signals together. That is asked by what each of them does." [[_ signal]] (and (from? signal) (< 2 (count signal))))
(defn unseen? "Whether a row tells what a place shows once a signal was given there in the dark." [[_ signal]] (and (from? signal) (some #{::unseen} signal)))
(defn- one-by-one "The rows without those that tell what came of several signals together." [rows] (reduce-kv (fn [m row _] (if (several? row) (dissoc m row) m)) rows rows))

(defn- as-had "What is told of a place, {sense look}, as something that the agent `had`." [as shown had] (reduce-kv (fn [had sense look] (assoc had [as sense] look)) (or had {}) shown))
(defn in-parts
  "What came once of a row of a place that several senses tell of, for each of these, and whether the agent stayed: [[row out] ..].
  What a sense tells that told nothing before is as what it tells first. Of one that tells nothing now nothing is told."
  ([row out] (in-parts nil row out))
  ([state [look signal had :as row-in] out]
   (if (vector? look)
     [[(row (into [nil] (rest look)) signal (as-had ::at (when (map? (first look)) (first look)) had)) out]] ; of the agent, or what a signal brought
     (let [stays? (map? out)
           ipc (when (and stays? state)
                 (let [c (:in-parts-cache state)]
                   (when (and c
                              (identical? (:senses state) (:place-order-senses state))
                              (identical? (:its-own state) (:place-order-own state))
                              (identical? (get-in state [:memory :sense-order]) (:place-order-src state)))
                     c)))]
       (if-let [cached (when ipc (get @ipc [row-in out]))]
         cached
         (let [of-first? (nil? look)
               has-stay? (not (or (nil? signal) (= ::first signal) (from? signal)))
               res
               (if-not stays?
                 (if has-stay?
                   (let [base-at (if (seq look)
                                   (reduce-kv (fn [m s v] (assoc m [::at s] v)) (or had {}) look)
                                   (or had {}))]
                     [[(row [:stay] signal base-at) out]])
                   [])
                 (let [base-at (if (seq look)
                                 (reduce-kv (fn [m s v] (assoc m [::at s] v)) (or had {}) look)
                                 (or had {}))
                       ord (senses/place-order-of-map state out)
                       ord (if (vector? ord) ord (vec ord))
                       m (count ord)
                       parts (cond-> (transient [])
                               has-stay? (conj! [(row [:stay] signal base-at) :stay]))]
                   (loop [i 0 cur-had base-at parts parts]
                     (if (= i m)
                       (persistent! parts)
                       (let [sense (nth ord i)
                             v (get out sense)
                             has-s? (and (some? look) (contains? look sense))
                             h-i (if has-s?
                                   (let [ak [::at sense]]
                                     (if (and had (contains? had ak))
                                       (assoc cur-had ak (get had ak))
                                       (dissoc cur-had ak)))
                                   cur-had)
                             sig-i (if (or of-first? has-s?) signal ::first)
                             parts (conj! parts [(row [::at sense (when has-s? (get look sense))] sig-i h-i) v])]
                         (recur (inc i)
                                (if (< (inc i) m) (assoc cur-had [::now sense] (senses/real-look v)) cur-had)
                                parts))))))]
           (when ipc (vswap! ipc assoc [row-in out] res))
           res))))))

(defn parted "The rows of a place in parts, if several senses tell of it (`in-parts`)." [{:keys [priced] :as state} rows]
  (if-not (and rows (senses/several? state)) rows
          (let [ord (get-in state [:memory :sense-order])
                work (fn []
                       (reduce-kv (fn [m [look signal :as row] outs]
                                    (cond (= ::left signal) m
                                          (and (vector? look) (not (map? (first look)))) (assoc m row outs) ; they are already
                                          (not (or (map? look) (and (nil? look) (some map? (keys outs))) (and (vector? look) (map? (first look))))) (assoc m row outs)
                                          :else (reduce-kv (fn [m out n]
                                                             (let [nl (long n)]
                                                               (reduce (fn [m [prow pout]]
                                                                         (let [prev (get m prow)
                                                                               c (+ (long (get prev pout 0)) nl)]
                                                                           (assoc m prow (assoc (or prev {}) pout c))))
                                                                       m (in-parts state row out))))
                                                           m outs)))
                                  {} rows))]
            (if priced
              (let [k [::parted ord rows]]
                (or (get @priced k)
                    (let [res (work)]
                      (vswap! priced assoc k res)
                      res)))
              (work)))))

(defn together-for
  "The `{had outs}` map for a single bare `kind` in `rows`, for single-sense non-`alone?` states."
  [{:keys [ties]} rows kind]
  (let [no-ties? (empty? ties)]
    (not-empty
      (reduce-kv (fn [m row outs]
                   (if (and (= kind (bare row)) (or no-ties? (not (several? row))))
                     (assoc m (nth row 2 nil) outs)
                     m))
                 {} rows))))

(defn together "The rows of a place as their costs are asked for: those that go together as one, if something is told besides what the place shows." [{:keys [ties priced tog-refs] :as state} rows]
  (if (or (nil? rows) (empty? rows) (alone? state))
    (if (empty? ties) rows (one-by-one rows))
    (let [sev? (senses/several? state)
          has-ties? (boolean (seq ties))
          ord (when sev? (get-in state [:memory :sense-order]))]
      (or (when tog-refs
            (let [v @tog-refs
                  n (count v)]
              (loop [i 0]
                (when (< i n)
                  (let [e (nth v i)]
                    (if (and (identical? rows (nth e 0))
                             (= has-ties? (nth e 2))
                             (= ord (nth e 1)))
                      (nth e 3)
                      (recur (inc i))))))))
          (let [as-asked (fn [] (by-had (parted state (if has-ties? (one-by-one rows) rows))))
                res (if priced
                      (let [pk (if sev? [::together ord has-ties? rows] [::together-1 has-ties? rows])]
                        (or (get @priced pk)
                            (let [r (as-asked)]
                              (vswap! priced assoc pk r)
                              r)))
                      (as-asked))]
            (when tog-refs
              (let [v @tog-refs
                    v' (conj (if (>= (count v) 32) (subvec v 1) v) [rows ord has-ties? res])]
                (vreset! tog-refs v')))
            res)))))
(defn came
  "All that came of a signal while a place showed the look, whatever the agent showed."
  [rows row]
  (if (= 2 (count row)) (get rows row) (let [row (bare row)] (reduce-kv (fn [sum other outs] (if (= row (bare other)) (merge-with + sum outs) sum)) nil rows))))

(defn came-of
  "All that came of `row` in `rows`, ignoring which place senses were shown when several senses tell of places."
  [state rows [look signal :as row]]
  (if-not (and rows (senses/several? state))
    (came rows row)
    (cond
      (map? look)
      (reduce-kv (fn [sum [l s] outs]
                   (if (and (map? l) (= s signal)) (merge-with + sum outs) sum))
                 nil rows)

      (and (vector? look) (map? (first look)))
      (let [tail (rest look)]
        (reduce-kv (fn [sum [l s] outs]
                     (if (and (vector? l) (= s signal) (= tail (rest l))) (merge-with + sum outs) sum))
                   nil rows))

      :else (came rows row))))

(defn- total ^double [outs]
  (if (nil? outs)
    0.0
    (let [n (count outs)]
      (cond
        (zero? n) 0.0
        (== 1 n) (double (val (first outs)))
        :else (double (reduce-kv (fn [^long sum _ n] (+ sum (long n))) 0 outs))))))

(defn gone? "Whether the agent was at another place then." [out] (or (= out :step) (= out :out) (vector? out)))

(defn kind
  "What an outcome is, whatever the look. If several senses told it, it is the same if all that told of both have it so."
  [[look _ :as row] out]
  (cond (brings? row) out (and (map? look) (map? out)) (if (every? (fn [[sense now]] (= now (get look sense now))) out) :same :other) (= out (if (vector? look) (peek look) look)) :same (vector? out) :link (gone? out) out :else :other))

(defn shown
  "All looks in the rows of a place: the places of the frame that stands there."
  [table]
  (reduce-kv (fn [s [look _] outs] (if (vector? look) s (into (if look (conj s look) s) (remove gone?) (keys outs)))) #{} table))

(defn left "What a place shows at the end of a piece, by its rows there." [rows] (key (first (get rows [nil ::left]))))

(defn since "The signals that came to a place since the agent left it, one after the other." [was] (when (map? was) (let [since (:since was)] (when (vector? since) since)))) ; else it is a look
(defn reached
  "How a place was left, once a signal came there that was given at another place: {:was look
  :since [signal ..]}. What they did is not known until the agent comes there."
  [was signal] (update (if (since was) was {:was was :since []}) :since conj signal))
(defn coming
  "The row that tells what a place shows when the agent comes there, by how it was left. If it was not there yet
  that is what it shows at first, unless signals did something there from elsewhere."
  [was]
  (let [since (since was) was (if since (:was was) was)]
    (if (and (nil? was) (every? #(= ::unseen (peek %)) since)) [nil ::first] [was (when since (into [::from] (mapcat rest) since))])))

(defn never-seen? "Whether a row tells what a place shows that something was done to before the agent came there in a visit." [[was signal]] (and (nil? was) (from? signal)))

(defn after
  "The rows of a place in a piece as they count if an earlier piece of the visit
  left it showing `was`, nil if there is none. What it shows when the agent comes
  is told by that then, and not as for the first time."
  [rows was]
  (let [found (when was (get rows [nil ::first])) rows (dissoc rows [nil ::left])] (if found (plus (dissoc rows [nil ::first]) {(coming was) found} 1) rows)))

(defn any-by-uid
  "Assigns a stable integer ID to the `[::any ...]` / `[::by ...]` projection of `usual`,
  with a bounded pointer-identity table so guesses differing only in signal counts share IDs."
  [cache usual]
  (let [c @cache
        refs (:ab-refs c)]
    (if (identical? usual (:ab-last-in c))
      (:ab-last-id c)
      (let [hit (when refs
                  (let [n (count refs)]
                    (loop [i 0]
                      (when (< i n)
                        (let [e (nth refs i)]
                          (if (identical? usual (nth e 0))
                            (nth e 1)
                            (recur (inc i))))))))]
        (if (some? hit)
          (do (vreset! cache (assoc c :ab-last-in usual :ab-last-id hit)) hit)
          (let [u (reduce-kv (fn [m k v]
                               (if (and (vector? k)
                                        (let [t (nth k 0 nil)]
                                          (or (= ::any t) (= ::by t))))
                                 (assoc m k v)
                                 m))
                             {} usual)
                by-ab (or (:by-ab c) {})
                existing (get by-ab u)
                id (if (some? existing) existing (long (or (:ab-next-id c) 0)))
                refs' (let [r (conj (or refs []) [usual id])]
                        (if (> (count r) 64) (subvec r 1) r))]
            (vreset! cache (if (some? existing)
                             (assoc c :ab-last-in usual :ab-last-id id :ab-refs refs')
                             (assoc c :ab-last-in usual :ab-last-id id :ab-refs refs'
                                    :by-ab (assoc by-ab u id) :ab-next-id (inc id))))
            id))))))

(defn any-by-keys
  "Set of outcome keys present in `[::any ...]` and `[::by ...]` entries of `usual`."
  [usual]
  (reduce-kv (fn [m k v]
               (if (and (vector? k)
                        (let [t (nth k 0 nil)]
                          (or (= ::any t) (= ::by t))))
                 (assoc m k (set (keys v)))
                 m))
             {} usual))

(defn usual-uid
  "Assigns a stable integer ID to `usual` (stripped of `wrong-key?` entries), with a bounded
  pointer-identity table (`:refs`) so repeated reads across concurrent guesses hit in O(1)."
  [cache usual]
  (let [c @cache
        refs (:refs c)]
    (if (identical? usual (:last-in c))
      (:last-id c)
      (let [hit (when refs
                  (let [n (count refs)]
                    (loop [i 0]
                      (when (< i n)
                        (let [e (nth refs i)]
                          (if (identical? usual (nth e 0))
                            (nth e 1)
                            (recur (inc i))))))))]
        (if (some? hit)
          (do (vreset! cache (assoc c :last-in usual :last-id hit)) hit)
          (let [wks (reduce-kv (fn [v k _] (if (senses/wrong-key? k) (conj (or v []) k) v)) nil usual)
                u (if wks (reduce dissoc usual wks) usual)
                by-u (:by-u c)
                existing (get by-u u)
                id (if (some? existing) existing (long (:next-id c)))
                refs' (let [r (conj (or refs []) [usual id])]
                        (if (> (count r) 64) (subvec r 1) r))]
            (vreset! cache (if (some? existing)
                             (assoc c :last-in usual :last-id id :refs refs')
                             (assoc c :last-in usual :last-id id :refs refs'
                                    :by-u (assoc by-u u id) :next-id (inc id))))
            id))))))

(defn- state-usual-uid [state]
  (let [u (:usual state)]
    (if (and (some? (:usual-uid state)) (identical? u (:usual-uid-for state)))
      (:usual-uid state)
      (usual-uid (:usual-id-cache state) u))))

(defn- l1-level-id
  "Returns 0 when `level` is identical to `(:l1-m0 state)`, 1 when identical to `(:l1-m1 state)`,
  or a cached integer ID from `(:l1-odds-cache state)` keyed by `level`'s odds parameters."
  [state level]
  (cond (identical? level (:l1-m0 state)) 0
        (identical? level (:l1-m1 state)) 1
        :else
        (when-let [oc (:l1-odds-cache state)]
          (let [m @oc
                k [(:doubts level) (:by-chance level) (:goes-by level) (:by-sharp level)
                   (:sense-order level) (:guarded level) (:along level) (:alike level)]]
            (or (get m k)
                (let [id (+ 2 (count m))]
                  (vswap! oc assoc k id)
                  id))))))

(defn rules-key
  "Lightweight key capturing everything `topology/names?` reads from `rules`."
  [rules]
  (when rules
    (if (:with-looks rules)
      [(:names rules) (:with-looks rules)]
      (:names rules))))

(defn some-gone? [outs]
  (boolean (and outs (reduce-kv (fn [_ k _] (if (gone? k) (reduced true) false)) false outs))))

(defn- some-gone-by-had? [by-had]
  (boolean (and by-had (reduce-kv (fn [_ _ outs] (if (some-gone? outs) (reduced true) false)) false by-had))))

(defn plain "The rows as what stands there tells them: the agent was gone, wherever it went." [rows] (update-vals (one-by-one rows) (fn [outs] (if (some-gone? outs) (reduce-kv (fn [m out n] (update m (if (gone? out) :out out) (fnil + 0) n)) {} outs) outs))))

(defn found "What a place shows when the agent comes for the first time, mostly." [rows] (when-let [outs (get rows [nil ::first])] (key (apply max-key val outs))))
(defn all-found "What each place shows then, {place look}." [table] (reduce-kv (fn [m at rows] (if-let [look (found rows)] (assoc m at look) m)) {} table))

;; -------------------------------------------- how likely, if nothing is known there

(defn as-usual
  "By what the usual outcomes of a signal are known. Those where the rules name it are
  others than those where it is a link. It may be both, if the rules tell of places that show some looks only."
  [rules signal look] (if (or (contains? #{nil ::first} signal) (topology/names? rules signal look)) signal [signal]))

(defn- by-others "What a sense may go by of what others tell now, [[::by sense other look] ..], if a row is of one." [[look _ had :as row]]
  (when (or (of-place? row) (of-agent? row))
    (for [[as told] had :when (and (vector? as) (= ::now (first as)))] [::by (nth look 1) (peek as) told])))

(defn row-look
  "The place look of a row for `topology/names?` (reconstructed from `[::at sense]` in `had` for factored rows, nil if unavailable)."
  [[look _ had]]
  (cond (not (vector? look)) look
        (= [:stay] look) (when (seq had)
                           (not-empty (reduce-kv (fn [m k v] (if (and (vector? k) (= ::at (first k))) (assoc m (peek k) v) m)) {} had)))
        (= ::at (first look)) (let [base (if (seq had)
                                           (reduce-kv (fn [m k v] (if (and (vector? k) (= ::at (first k))) (assoc m (peek k) v) m)) {} had)
                                           {})]
                                (if (= 3 (count look))
                                  (assoc base (nth look 1) (nth look 2))
                                  (not-empty base)))
        :else look))

(defn- put-u! [m usual k]
  (if (contains? m k)
    m
    (if-let [e (find usual k)]
      (assoc! m k (val e))
      m)))

(defn- add-by-others! [m usual of had]
  (if (empty? had)
    m
    (reduce-kv (fn [m as v]
                 (if (now? as)
                   (put-u! m usual [::by of (peek as) v])
                   m))
               m had)))

(defn- add-usual-keys! [m usual with-looks? rules [look signal had :as row]]
  (if (and (not (vector? look)) (not= ::first signal))
    (put-u! m usual (as-usual rules signal (when with-looks? look)))
    (cond
      (= ::first signal)
      (if (vector? look)
        (let [of (nth look 1)]
          (-> m (put-u! usual [::any of]) (add-by-others! usual of had)))
        m)

      (of-place? row)
      (let [of (nth look 1)
            l (when with-looks? (row-look row))]
        (-> m
            (put-u! usual [::any of])
            (put-u! usual [of signal])
            (put-u! usual (as-usual rules signal l))
            (add-by-others! usual of had)))

      (of-agent? row)
      (let [of (nth look 1)
            was (nth look 2)]
        (-> m
            (put-u! usual [of signal])
            (put-u! usual [of was signal])
            (put-u! usual [::any of])
            (add-by-others! usual of had)))

      (brings? row)
      (let [of (peek look)]
        (-> m
            (put-u! usual [::brings of])
            (put-u! usual [::brings of signal])))

      :else
      (put-u! m usual (as-usual rules signal (when with-looks? (row-look row)))))))

(defn usual-of-parts
  "What usually comes of some `parts` (from `in-parts`), by all that is `usual`."
  [usual rules parts]
  (if (or (empty? usual) (empty? parts))
    {}
    (let [with-looks? (some? (:with-looks rules))]
      (persistent!
        (reduce (fn [m [prow]] (add-usual-keys! m usual with-looks? rules prow))
                (transient {}) parts)))))

(defn- add-multi-row-usual! [acc usual state rules [look signal had :as r] outs]
  (cond
    (= ::left signal) acc
    (and (vector? look) (not (map? (first look)))) (add-usual-keys! acc usual false rules r)
    (vector? look)
    (add-usual-keys! acc usual false rules (row (into [nil] (rest look)) signal (as-had ::at (first look) had)))
    (not (or (map? look)
             (and (nil? look) (reduce-kv (fn [_ o _] (if (map? o) (reduced true) false)) false outs))))
    (add-usual-keys! acc usual false rules r)
    (empty? outs) acc
    :else
    (let [of-first? (nil? look)
          has-stay? (not (or (nil? signal) (= ::first signal) (from? signal)))
          acc (if has-stay? (put-u! acc usual (as-usual rules signal nil)) acc)]
      (reduce-kv
        (fn [a out _]
          (if-not (map? out)
            a
            (let [ord (senses/place-order-of-map state out)
                  ord (if (vector? ord) ord (vec ord))
                  m (count ord)]
              (loop [i 0 a a]
                (if (= i m)
                  a
                  (let [s (nth ord i)
                        a (put-u! a usual [::any s])
                        a (if (and (not= ::first signal) (or of-first? (contains? look s)))
                            (-> a
                                (put-u! usual [s signal])
                                (put-u! usual (as-usual rules signal nil)))
                            a)
                        a (if had (add-by-others! a usual s had) a)
                        a (loop [j 0 a a]
                            (if (= j i)
                              a
                              (let [prev-s (nth ord j)]
                                (recur (inc j) (put-u! a usual [::by s prev-s (senses/real-look (get out prev-s))])))))]
                    (recur (inc i) a)))))))
        acc outs))))

(defn usual-of
  "What usually comes of the signals of some rows, by all that is `usual`."
  ([usual rules rows]
   (if (or (empty? usual) (empty? rows))
     {}
     (let [with-looks? (some? (:with-looks rules))]
       (persistent!
         (reduce-kv (fn [m r _] (add-usual-keys! m usual with-looks? rules r))
                    (transient {}) rows)))))
  ([state usual rules rows]
   (if (or (empty? usual) (empty? rows))
     {}
     (if (and (not (senses/several? state)) (alone? state))
       (usual-of usual rules rows)
       (if (and (senses/several? state) (nil? (:with-looks rules)))
         (persistent!
           (reduce-kv (fn [m r outs] (add-multi-row-usual! m usual state rules r outs))
                      (transient {}) rows))
         (usual-of usual rules (parted state rows)))))))

(defn noted
  "What is `usual` once this came of a row. What the agent shows itself is known by what it
  was, wherever it is, and if it never was that by whether a signal changes it. What signals bring
  is known by the signal, and if that never came by what any of them does."
  [usual rules [look signal :as row] out]
  (let [[_ of was] (when (vector? look) look) more (fn [usual by out] (update-in usual [by out] (fnil inc 0)))]
    (cond (of-agent? row) (let [usual (-> usual (more [of was signal] out) (more [of signal] (kind row out)) (more [::any of] out))]
                            (reduce (fn [u by] (more u by out)) usual (by-others row)))
          (brings? row) (-> usual (more [::brings of signal] out) (more [::brings of] out))
          :else (more usual (as-usual rules signal look) (kind row out)))))

(defn- inc-nested! [m k sub]
  (let [inner (get m k)]
    (assoc! m k (assoc (or inner {}) sub (inc (long (get inner sub 0)))))))

(defn noted-in-parts
  "The same for what several senses told of a place: what became of it as a whole, unless that is `known?`, and by each for itself
  whether a signal changes it, but for those parts of it that are. What a sense told is noted anywhere and by every other sense
  shown at the same moment so any sense ordering has complete conditional counts."
  ([usual rules row out known?] (noted-in-parts nil usual rules row out known?))
  ([state usual rules [look signal :as row] out known?]
   (let [base (if (or (nil? look) (and known? (known? row out))) usual (noted usual rules row out))]
     (if-not (map? out)
       base
       (if (and (nil? known?) (not (vector? look)))
         (let [of-first? (nil? look)]
           (persistent!
             (reduce-kv
               (fn [u of pv]
                 (let [sig (if (or of-first? (contains? look of)) signal ::first)
                       was (when look (get look of))
                       u (inc-nested! u [::any of] pv)
                       u (if (= ::first sig) u (inc-nested! u [of sig] (if (= was pv) :same :other)))]
                   (reduce-kv (fn [u other ov]
                                (if (= other of) u
                                    (inc-nested! u [::by of other (senses/real-look ov)] pv)))
                              u out)))
               (transient base) out)))
         (persistent!
           (reduce (fn [u [[[_ of was] sig :as prow] pv]]
                     (if (or (not (of-place? prow)) (and known? (known? prow pv))) u
                         (let [u (inc-nested! u [::any of] pv)
                               u (if (= ::first sig) u (inc-nested! u [of sig] (if (= was pv) :same :other)))]
                           (reduce-kv (fn [u other ov]
                                        (if (= other of) u
                                            (inc-nested! u [::by of other (senses/real-look ov)] pv)))
                                      u out))))
                   (transient base) (in-parts state row out))))))))

(declare place-share indep-prob)

(defn found-with
  "What it takes that the agent shows this when it finds itself somewhere, `gets` {sense
  look}, and what is `usual` then: [nats usual]. It may be what it was at other times, or any look.
  When several senses tell of the agent, later senses in order may go by earlier ones."
  [{:keys [usual memory] :as state} gets]
  (let [sev? (senses/several-own? state)
        goes-by (:goes-by memory)
        by-sharp (:by-sharp memory)]
    (loop [[sense & more] (senses/in-order (keys gets)) now {} nats 0.0 usual usual]
      (if (nil? sense)
        [nats usual]
        (let [look (get gets sense)
              n (inc (double (senses/how-many state sense)))
              came (get usual [sense ::first] {})
              p-self (/ (+ (double (get came look 0)) (/ 1.0 n)) (+ (total came) 1.0))
              p (if (and sev? (seq now))
                  (let [of-sense [sense (get goes-by sense) by-sharp]
                        w-place (place-share (get goes-by sense) true)]
                    (+ (* w-place p-self) (* (- 1.0 w-place) (indep-prob usual of-sense n now look))))
                  p-self)
              usual (-> usual
                        (update-in [[sense ::first] look] (fnil inc 0))
                        (cond-> sev? (update-in [[::any sense] look] (fnil inc 0))))
              usual (if (and sev? (seq now))
                      (reduce-kv (fn [u as told] (update-in u [[::by sense (peek as) told] look] (fnil inc 0))) usual now)
                      usual)]
          (recur more (if sev? (assoc now [::now sense] look) now) (- nats (Math/log p)) usual))))))

(defn- of-agent
  "How likely the agent shows something after a signal, wherever it is."
  ^double [{:keys [usual] :as state} [[_ sense was] signal :as row] out]
  (let [came (get usual [sense was signal] {}) kinds (get usual [sense signal] {}) k (kind row out)
        p (/ (+ (double (get kinds k 0)) 0.5) (+ (total kinds) 1.0))]
    (/ (+ (double (get came out 0)) (if (= k :same) p (/ p (max 1.0 (double (senses/how-many state sense)))))) (+ (total came) 1.0))))

(defn- of-place
  "How likely one of several senses tells something of a place after a signal, wherever that is: any look when it tells something for
  the first time. Then it is changed as often as the signal changes that sense, and if that is not known as often as it changes a place at all."
  ^double [{:keys [usual rules] :as state} [[_ sense was] signal :as row] out]
  (let [looks (double (senses/how-many state sense))]
    (if (or (nil? was) (= ::first signal)) (/ 1.0 (inc looks))
        (let [{:keys [same other] :or {same 0 other 0}} (get usual (as-usual rules signal (when (:with-looks rules) (row-look row)))) open (if (or (nil? signal) (from? signal)) 0.5 (/ 1.0 3.0)) any (/ (+ (double other) open) (+ (double same) (double other) (* 2.0 open)))
              kinds (get usual [sense signal] {}) changed (/ (+ (double (get kinds :other 0)) any) (+ (total kinds) 1.0))]
          (if (= was out) (- 1.0 changed) (/ changed (max 1.0 looks)))))))

(defn- of-signal
  "How likely a signal brings something, wherever it is given."
  ^double [{:keys [usual] :as state} [[_ what] signal] out]
  (let [came (get usual [::brings what signal] {}) any (get usual [::brings what] {}) p (/ (+ (double (get any out 0)) (/ 1.0 (inc (double (senses/values-known state what))))) (+ (total any) 1.0))]
    (/ (+ (double (get came out 0)) p) (+ (total came) 1.0))))

(defn anywhere
  "How likely an outcome is as far as nothing is known but what usually comes of
  the signal in a frame with those `:rules`. Where the agent went if it is gone, is
  another question (`how`)."
  ^double [{:keys [usual rules] :as state} [look signal :as row] out]
  (cond
    (map? out) (reduce (fn [p [row out]] (* (double p) (anywhere state row out))) 1.0 (in-parts state row out))
    (not (vector? look))
    (if (= signal ::first)
      (/ 1.0 (inc (double (senses/how-many state))))
      (let [uk (if (or (nil? signal) (topology/names? rules signal (when (:with-looks rules) look))) signal [signal])
            came (get usual uk)
            kinds (if (or (nil? signal) (from? signal)) 2.0 3.0)
            gone-out? (or (= out :step) (= out :out) (vector? out))
            k (cond (= out look) :same
                    (vector? out) :link
                    gone-out? out
                    :else :other)
            n (if came
                (if gone-out?
                  (+ (long (get came :step 0)) (long (get came :link 0)))
                  (long (get came k 0)))
                0)
            tot (total came)
            p (/ (+ (double n) (/ 1.0 kinds)) (+ tot 1.0))]
        (if (= k :other) (/ p (max 1.0 (double (senses/how-many state)))) p)))
    (of-agent? row) (of-agent state row out)
    (of-place? row) (of-place state row out)
    (brings? row) (of-signal state row out)
    (= signal ::first) (/ 1.0 (inc (double (senses/how-many state))))
    :else
    (let [came (get usual (as-usual rules signal (when (:with-looks rules) (row-look row))) {}) kinds (if (or (nil? signal) (from? signal)) 2.0 3.0) k (kind row out)
          stay? (= [:stay] look) n (cond (gone? out) (+ (long (get came :step 0)) (long (get came :link 0))) stay? (+ (long (get came :same 0)) (long (get came :other 0))) :else (long (get came k 0)))
          p (/ (+ (double n) (/ (if (and stay? (= :stay out)) 2.0 1.0) kinds)) (+ (total came) 1.0))]
      (if (= k :other) (/ p (max 1.0 (double (senses/how-many state)))) p))))

(defn anywhere-plain
  "Bit-exact `anywhere` for single-sense non-vector `look` without allocating `(assoc state ...)`."
  ^double [usual rules ^double n-looks look sig out]
  (if (= sig ::first)
    (/ 1.0 (inc n-looks))
    (let [uk (if (or (nil? sig) (topology/names? rules sig (when (:with-looks rules) look))) sig [sig])
          came (get usual uk)
          kinds (if (or (nil? sig) (from? sig)) 2.0 3.0)
          gone-out? (or (= out :step) (= out :out) (vector? out))
          k (cond (= out look) :same
                  (vector? out) :link
                  gone-out? out
                  :else :other)
          n (if came
              (if gone-out?
                (+ (long (get came :step 0)) (long (get came :link 0)))
                (long (get came k 0)))
              0)
          tot (total came)
          p (/ (+ (double n) (/ 1.0 kinds)) (+ tot 1.0))]
      (if (= k :other) (/ p (max 1.0 n-looks)) p))))

(defn- how
  "How likely it was a step by the rules, or a way to somewhere else, given that
  the agent was gone."
  ^double [{:keys [usual rules]} [look signal :as row] out]
  (let [link? (vector? out) {:keys [step link] :or {step 0 link 0}} (get usual signal)
        look (if (= [:stay] look) (when (:with-looks rules) (row-look row)) look)]
    (cond (not (topology/names? rules signal look)) (if link? 1.0 0.0)
          :else (/ (+ (double (if link? link step)) 0.5) (+ (double step) (double link) 1.0)))))

(defn way
  "How likely it is that the agent went like that, once it is gone. `to` tells
  how likely a place is."
  ^double [state to row out]
  (if (vector? out) (* (how state row out) (double (to row out))) (how state row out)))

(defn way-with
  "As `way`, using `p` directly when `out` is a vector."
  ^double [state row out ^double p]
  (if (vector? out) (* (how state row out) p) (how state row out)))

(defn usually
  "How likely an outcome is at a place if nothing is known."
  ^double [state to row out]
  (if (gone? out) (* (anywhere state row out) (way state to row out)) (anywhere state row out)))

;; ----------------------------------------------- how likely, by what came of it before

(def ^:private doubts "How much a first time may leave open. How likely each is, is learned." [0.001 0.01 0.1 1.0])
(def unsure "How likely each of the doubts is to begin with." (mapv (constantly (/ 1.0 (count doubts))) doubts))
(def ^:private of-chance "The same for what signals bring. That may be by chance wherever it is, and then no place tells much of itself." (into doubts [10.0 100.0]))
(def ^:private rather-sure "How likely each of these is to begin with. Mostly it is the place that makes a difference." (into (mapv #(* 0.9 (double %)) unsure) [0.05 0.05]))

(defn as-sure
  "The level with how much doubt is due where such a row is asked. What signals bring may be by
  chance, and that is no reason to doubt all else. Marks `[[:stay] signal]` rows so `plain-guarded-cost`
  only lifts the external-guard prior when two distinct non-nil looks of the same place are present."
  [{:keys [by-chance goes-by by-sharp] :as level} [look :as row]]
  (cond (brings? row) (assoc level :doubts (get by-chance (peek look) rather-sure))
        (of-place? row) (let [sense (nth look 1)]
                          (assoc level :of-sense [sense (get goes-by sense) by-sharp]))
        (and (of-agent? row) (contains? goes-by (nth look 1)))
        (let [sense (nth look 1)]
          (assoc level :of-sense [sense (get goes-by sense) by-sharp]))
        (= [:stay] look) (assoc level :stay-row? true)
        :else level))

(defn rising
  "log of x (x + 1) .. for so many."
  ^double [x times]
  (let [times (long times) x (double x)]
    (case times
      0 0.0
      1 (Math/log x)
      2 (Math/log (* x (+ x 1.0)))
      3 (Math/log (* (* x (+ x 1.0)) (+ x 2.0)))
      4 (Math/log (* (* (* x (+ x 1.0)) (+ x 2.0)) (+ x 3.0)))
      (loop [i 0 p 1.0 sum 0.0]
        (if (= i times)
          (+ sum (Math/log p))
          (if (< p 1.0e200)
            (recur (inc i) (* p (+ x i)) sum)
            (recur i 1.0 (+ sum (Math/log p)))))))))

(defn- runs-of
  "How likely the outcomes of a row are, one after the other, if `known` came of
  it before, for each of the `doubts`, as logarithms: a long run is less likely than any number can tell."
  [doubts known outs base]
  (let [n (total known) parts (reduce-kv (fn [parts out times] (conj parts [(double (get known out 0)) (double (base out)) (long times)])) [] outs)]
    (mapv (fn [doubt]
            (let [doubt (double doubt)]
              (loop [i 0 n n sum 0.0]
                (if (= i (count parts)) sum
                    (let [[had open times] (nth parts i)] (recur (inc i) (+ n (double times)) (+ sum (- (rising (+ (double had) (* doubt (double open))) times) (rising (+ n doubt) times)))))))))
          doubts)))

(defn- once-cost "The `run-cost` of a single outcome, which is most of what is asked." ^double [ws doubts known out base]
  (let [n (total known) had (double (get known out 0)) open (double (base out))]
    (loop [i 0 sum 0.0] (if (= i (count ws)) (- (Math/log sum)) (let [doubt (double (nth doubts i))] (recur (inc i) (+ sum (* (double (nth ws i)) (/ (+ had (* doubt open)) (+ n doubt))))))))))

(defn run-cost
  "How surprising the outcomes of a row are after `known`, in a level. `base`
  tells how likely one is if nothing is known. The level has as many `:doubts` as are due
  for such a row (`as-sure`)."
  ^double [level known outs base]
  (let [ws (:doubts level)
        nw (count ws)
        n-outs (count outs)]
    (if (== 1 n-outs)
      (let [e (first outs)
            out (key e)
            times (long (val e))]
        (cond
          (== 1 times)
          (if (empty? known)
            (- (Math/log (double (base out))))
            (let [n (total known)
                  had (double (get known out 0))
                  open (double (base out))]
              (if (== 4 nw)
                (- (Math/log (+ (* (double (nth ws 0)) (/ (+ had (* 0.001 open)) (+ n 0.001)))
                                (* (double (nth ws 1)) (/ (+ had (* 0.01 open)) (+ n 0.01)))
                                (* (double (nth ws 2)) (/ (+ had (* 0.1 open)) (+ n 0.1)))
                                (* (double (nth ws 3)) (/ (+ had open) (+ n 1.0))))))
                (once-cost ws of-chance known out base))))

          (== 4 nw)
          (let [n (total known)
                had (double (get known out 0))
                open (double (base out))
                r0 (- (rising (+ had (* 0.001 open)) times) (rising (+ n 0.001) times))
                r1 (- (rising (+ had (* 0.01 open)) times) (rising (+ n 0.01) times))
                r2 (- (rising (+ had (* 0.1 open)) times) (rising (+ n 0.1) times))
                r3 (- (rising (+ had open) times) (rising (+ n 1.0) times))
                top (max (max r0 r1) (max r2 r3))]
            (if (== top ##-Inf)
              ##Inf
              (- (+ top (Math/log (+ (* (double (nth ws 0)) (Math/exp (- r0 top)))
                                     (* (double (nth ws 1)) (Math/exp (- r1 top)))
                                     (* (double (nth ws 2)) (Math/exp (- r2 top)))
                                     (* (double (nth ws 3)) (Math/exp (- r3 top)))))))))

          :else
          (let [runs (runs-of of-chance known outs base)
                top (double (reduce max runs))]
            (if (== top ##-Inf)
              ##Inf
              (loop [i 0 sum 0.0] (if (= i (count runs)) (- (+ top (Math/log sum))) (recur (inc i) (+ sum (* (double (nth ws i)) (Math/exp (- (double (nth runs i)) top)))))))))))
      (if (zero? n-outs)
        0.0
        (let [ds (if (= nw (count doubts)) doubts of-chance)
              runs (runs-of ds known outs base)
              top (double (reduce max runs))]
          (if (== top ##-Inf)
            ##Inf
            (loop [i 0 sum 0.0] (if (= i (count runs)) (- (+ top (Math/log sum))) (recur (inc i) (+ sum (* (double (nth ws i)) (Math/exp (- (double (nth runs i)) top)))))))))))))

(defn posterior-doubts
  "Posterior weights over `doubts` (or `of-chance`) given optional `known` and `outs` (`{out count}`)
  and `base`, plus total count `n = (+ (total known) (total outs))`, as `[ws' ds n]` so
  `(- (run-cost level known (update outs x inc) base) (run-cost level known outs base))` equals
  `(once-cost-posterior [ws' ds n] (+ (get known x 0) (get outs x 0)) (base x))` exactly."
  ([level outs base] (posterior-doubts level nil outs base))
  ([level known outs base]
   (let [ws (:doubts level)
         ds (if (= (count ws) (count doubts)) doubts of-chance)
         nk (total known)
         no (total outs)
         n (+ nk no)]
     (if (zero? no)
       [ws ds n]
       (let [runs (runs-of ds known outs base)
             top (double (reduce max runs))
             unnorm (mapv (fn [w r] (* (double w) (Math/exp (- (double r) top)))) ws runs)
             tot (double (reduce + 0.0 unnorm))]
         [(mapv #(/ (double %) tot) unnorm) ds n])))))

(defn arr-1-costs
  "Bit-exact `[same-cost other-cost]` for single-entry arrival row `[lp nil]` with `outs = {lp k}`."
  [level ^long k ^double p-same ^double p-other]
  (let [ws (:doubts level)
        ds (if (= (count ws) (count doubts)) doubts of-chance)
        runs (mapv (fn [d]
                     (let [d (double d)]
                       (- (rising (* d p-same) k) (rising d k))))
                   ds)
        top (double (reduce max runs))
        unnorm (mapv (fn [w r] (* (double w) (Math/exp (- (double r) top)))) ws runs)
        tot (double (reduce + 0.0 unnorm))
        kd (double k)
        m (count ws)]
    (loop [i 0 s-same 0.0 s-other 0.0]
      (if (= i m)
        [(- (Math/log s-same)) (- (Math/log s-other))]
        (let [w (/ (double (nth unnorm i)) tot)
              d (double (nth ds i))
              denom (+ kd d)]
          (recur (inc i)
                 (+ s-same (* w (/ (+ kd (* d p-same)) denom)))
                 (+ s-other (* w (/ (* d p-other) denom)))))))))

(defn once-cost-posterior
  "Exact marginal predictive cost `-log P(out | outs)` given `[ws' ds n]` from `posterior-doubts`."
  ^double [[ws ds ^double n] ^double had ^double open]
  (if (zero? n)
    (- (Math/log open))
    (let [m (count ws)]
      (loop [i 0 sum 0.0]
        (if (= i m)
          (- (Math/log sum))
          (let [d (double (nth ds i))]
            (recur (inc i) (+ sum (* (double (nth ws i)) (/ (+ had (* d open)) (+ n d)))))))))))

;; --------------------------------------------- whether what the agent showed matters

(def ^:private guards "How often what comes of a signal may depend on what the agent shows. How likely each is, is learned." [0.01 0.03 0.1 0.3])

(defn guards-at-most
  "On how many senses together it may depend what comes of a signal, of so many: as many as are `:asked` for, `:guards`, `:all`
  being no limit, and two if nothing is said. Each one more takes as many times longer as there are senses."
  [{:keys [asked]} n] (let [most (get asked :guards 2)] (if (= :all most) n (min (long n) (long most)))))

(defn- set-apart
  "The ways in which it may make a difference what the agent had `by` one of its senses, for some
  `hads`: [[how-likely sense [hads ..]] ..]. Either each look is told apart, or one from all
  others. If that is one that none of these had, it makes no difference between them."
  [state {:keys [guarded]} by hads]
  (for [sense by :let [by-look (group-by #(get % sense) hads) n (count by-look) all (double (max n (looks-known state sense)))]
        [p parts] (case n 1 [[1.0 [hads]]] 2 [[(+ 0.5 (/ 1.0 all)) (vals by-look)] [(- 0.5 (/ 1.0 all)) [hads]]]
                        (concat [[0.5 (vals by-look)] [(* 0.5 (- 1.0 (/ (double n) all))) [hads]]] (for [[look with] by-look] [(/ 0.5 all) [with (remove #(= look (get % sense)) hads)]])))
        :when (pos? (double p))]
    [(/ (* (double guarded) (double p)) (double (count by))) sense parts]))

(declare depending)

(defn- each-way
  "The ways in which what came may depend on what the agent had, for some `hads`, [[nats sense
  [hads ..]] ..]: on nothing, which names no sense, or on one of them and then, within each part
  that it makes, on one more, `left` of them in all. `nats` tells how surprising all that came
  is by that way, and `cost` how surprising what came with some hads is if there was no
  difference between them."
  [state {:keys [guarded] :as level} cost by left hads]
  (cons [(- (double (cost hads)) (Math/log (- 1.0 (double guarded)))) nil [hads]]
        (for [[p sense parts] (set-apart state level by hads)] [(- (double (reduce + (map #(depending state level cost (disj by sense) (dec (long left)) %) parts))) (Math/log (double p))) sense parts])))

(defn- alike? "Whether there is nothing to ask of what the agent `hads`." [by left hads] (or (nil? (next hads)) (empty? by) (zero? (long left))))

(defn- depending
  "How surprising what came is in whichever way it depends on what the agent `hads`. What is
  not known yet makes no way likelier, so it does not matter in which order all came."
  ^double [state level cost by left hads]
  (if (alike? by left hads) (double (cost hads)) (- (double (fe/log-sum-exp (map (comp - first) (each-way state level cost by left hads)))))))

(defn- in-one [by-had hads] (reduce (fn [sum had] (merge-with + sum (get by-had had))) {} hads))

(defn- once-each
  "What a function gives for some of what the agent `hads`, worked out once for each. There are many
  ways to tell them apart, and most come to the same parts."
  [hads f]
  (let [number (into {} (map-indexed (fn [i had] [had i])) hads) found (volatile! {})]
    (fn [part] (let [those (mapv number part)] (or (get @found those) (let [nats (f part)] (vswap! found assoc those nats) nats))))))

(defn- in-part "How surprising it is that `known` came of a signal and then `outs`, both {had outs}, by what the agent `hads`, if that makes no difference." [level known outs base hads]
  (let [base (memoize base)] (once-each hads (fn [hads] (let [before (in-one known hads)] (+ (run-cost level nil before base) (run-cost level before (in-one outs hads) base)))))))

(defnative ^:private nat-btest [mask i]
  (not (zero? (bit-and mask (bit-shift-left 1 i)))))

(defnative ^:private nat-bclear [mask i]
  (bit-and mask (bit-not (bit-shift-left 1 i))))

(defnative ^:private nat-bcount [x]
  (loop [v x c 0]
    (if (zero? v) c (recur (bit-and v (dec v)) (inc c)))))

(defnative ^:private nat-rising [x times]
  (loop [i 0 p 1.0 sum 0.0]
    (if (== i times)
      (+ sum (Math/log p))
      (if (< p 1.0e200)
        (recur (inc i) (* p (+ x (double i))) sum)
        (recur i 1.0 (+ sum (Math/log p)))))))

(defnative ^:private nat-lse-add! [acc x]
  (let [s (aget acc 1)]
    (if (== s 0.0)
      (do (aset acc 0 x) (aset acc 1 1.0))
      (let [mx (aget acc 0)]
        (if (== x mx)
          (aset acc 1 (+ s 1.0))
          (if (> x mx)
            (do (aset acc 0 x) (aset acc 1 (+ 1.0 (* s (Math/exp (- mx x))))))
            (aset acc 1 (+ s (Math/exp (- x mx))))))))))

(defnative ^:private nat-rc-flat [kbuf has-k ktot obuf otot u base-arr wd-arr d-cnt r-buf]
  (if (zero? otot)
    0.0
    (if (== 1 otot)
      (let [j (loop [j 0] (if (pos? (aget obuf j)) j (recur (inc j))))
            had (if has-k (double (aget kbuf j)) 0.0)
            open (aget base-arr j)
            n (double ktot)]
        (loop [di 0 sum 0.0]
          (if (== di d-cnt)
            (- (Math/log sum))
            (let [w (aget wd-arr di)
                  d (aget wd-arr (+ d-cnt di))]
              (recur (inc di) (+ sum (* w (/ (+ had (* d open)) (+ n d)))))))))
      (do
        (dotimes [di d-cnt]
          (let [d (aget wd-arr (+ d-cnt di))]
            (aset r-buf di
                  (loop [j 0 n (double ktot) s 0.0]
                    (if (== j u)
                      s
                      (let [cnt (aget obuf j)]
                        (if (zero? cnt)
                          (recur (inc j) n s)
                          (let [had (if has-k (double (aget kbuf j)) 0.0)
                                open (aget base-arr j)]
                            (recur (inc j) (+ n (double cnt))
                                   (+ s (- (nat-rising (+ had (* d open)) cnt)
                                           (nat-rising (+ n d) cnt))))))))))))
        (let [top (loop [di 1 mx (aget r-buf 0)]
                    (if (== di d-cnt)
                      mx
                      (let [rv (aget r-buf di)]
                        (recur (inc di) (if (> rv mx) rv mx)))))]
          (if (< top -1.0e300)
            (/ 1.0 0.0)
            (loop [di 0 sum 0.0]
              (if (== di d-cnt)
                (- (+ top (Math/log sum)))
                (recur (inc di) (+ sum (* (aget wd-arr di) (Math/exp (- (aget r-buf di) top)))))))))))))

(defnative ^:private nat-cost-mask [mask meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals]
  (let [slot (bit-and (bit-xor mask (unsigned-bit-shift-right mask 8)) 255)]
    (if (== (aget ckeys slot) mask)
      (aget cvals slot)
      (let [m (aget meta-l 1)
            u (aget meta-l 2)
            has-k (pos? (aget meta-l 3))
            has-o (pos? (aget meta-l 4))
            d-cnt (aget meta-l 5)]
        (when has-k (dotimes [j u] (aset b-buf j 0)))
        (when has-o (dotimes [j u] (aset a-buf j 0)))
        (let [ktot (if has-k
                     (loop [i 0 tot 0]
                       (if (== i m)
                         tot
                         (if (nat-btest mask i)
                           (let [off (* i u)]
                             (recur (inc i)
                                    (loop [j 0 t tot]
                                      (if (== j u)
                                        t
                                        (let [v (aget k-arr (+ off j))]
                                          (if (zero? v)
                                            (recur (inc j) t)
                                            (do (aset b-buf j (+ (aget b-buf j) v))
                                                (recur (inc j) (+ t v)))))))))
                           (recur (inc i) tot))))
                     0)
              otot (if has-o
                     (loop [i 0 tot 0]
                       (if (== i m)
                         tot
                         (if (nat-btest mask i)
                           (let [off (* i u)]
                             (recur (inc i)
                                    (loop [j 0 t tot]
                                      (if (== j u)
                                        t
                                        (let [v (aget o-arr (+ off j))]
                                          (if (zero? v)
                                            (recur (inc j) t)
                                            (do (aset a-buf j (+ (aget a-buf j) v))
                                                (recur (inc j) (+ t v)))))))))
                           (recur (inc i) tot))))
                     0)
              c (if has-k
                  (if has-o
                    (+ (nat-rc-flat b-buf false 0 b-buf ktot u base-arr wd-arr d-cnt r-buf)
                       (nat-rc-flat b-buf true ktot a-buf otot u base-arr wd-arr d-cnt r-buf))
                    (nat-rc-flat b-buf false 0 b-buf ktot u base-arr wd-arr d-cnt r-buf))
                  (nat-rc-flat a-buf false 0 a-buf otot u base-arr wd-arr d-cnt r-buf))]
          (aset ckeys slot mask)
          (aset cvals slot c)
          c)))))

(defnative ^:private nat-dep-1 [by-mask mask meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals]
  (if (or (zero? by-mask) (zero? (bit-and mask (dec mask))))
    (nat-cost-mask mask meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)
    (let [k-senses (aget meta-l 0)
          guarded-d (aget meta-d 0)
          log-1-g (aget meta-d 1)
          n-by (nat-bcount by-mask)
          g-div (/ guarded-d (double n-by))
          c-self (nat-cost-mask mask meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)
          lse (double-array 2)
          parts (long-array 32)
          sub-c (double-array 32)]
      (aset lse 0 0.0)
      (aset lse 1 0.0)
      (nat-lse-add! lse (- log-1-g c-self))
      (loop [si 0]
        (when (< si k-senses)
          (when (nat-btest by-mask si)
            (let [g0 (aget grp-off si)
                  g1 (aget grp-off (inc si))
                  n (loop [gi g0 cnt 0]
                      (if (== gi g1)
                        cnt
                        (let [g (bit-and mask (aget grp-masks gi))]
                          (if (zero? g)
                            (recur (inc gi) cnt)
                            (do (aset parts cnt g)
                                (recur (inc gi) (inc cnt)))))))
                  lk (aget lk-arr si)
                  all (double (if (> n lk) n lk))]
              (if (== n 1)
                (nat-lse-add! lse (- (Math/log g-div) c-self))
                (if (== n 2)
                  (let [c-split (+ (nat-cost-mask (aget parts 0) meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)
                                   (nat-cost-mask (aget parts 1) meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals))
                        p2 (- 0.5 (/ 1.0 all))]
                    (nat-lse-add! lse (- (Math/log (* g-div (+ 0.5 (/ 1.0 all)))) c-split))
                    (when (pos? p2)
                      (nat-lse-add! lse (- (Math/log (* g-div p2)) c-self))))
                  (let [c-all (loop [pi 0 s 0.0]
                                (if (== pi n)
                                  s
                                  (let [cp (nat-cost-mask (aget parts pi) meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)]
                                    (aset sub-c pi cp)
                                    (recur (inc pi) (+ s cp)))))
                        p-same (* 0.5 (- 1.0 (/ (double n) all)))
                        log-p-one (Math/log (* g-div (/ 0.5 all)))]
                    (nat-lse-add! lse (- (Math/log (* g-div 0.5)) c-all))
                    (when (pos? p-same)
                      (nat-lse-add! lse (- (Math/log (* g-div p-same)) c-self)))
                    (loop [pi 0]
                      (when (< pi n)
                        (let [g (aget parts pi)
                              c-pair (+ (aget sub-c pi)
                                        (nat-cost-mask (bit-xor mask g) meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals))]
                          (nat-lse-add! lse (- log-p-one c-pair))
                          (recur (inc pi))))))))))
          (recur (inc si))))
      (- (+ (aget lse 0) (Math/log (aget lse 1)))))))

(defnative ^:private nat-dep-2 [by-mask mask meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals]
  (if (or (zero? by-mask) (zero? (bit-and mask (dec mask))))
    (nat-cost-mask mask meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)
    (let [k-senses (aget meta-l 0)
          guarded-d (aget meta-d 0)
          log-1-g (aget meta-d 1)
          n-by (nat-bcount by-mask)
          g-div (/ guarded-d (double n-by))
          c-self (nat-cost-mask mask meta-l k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)
          lse (double-array 2)
          parts (long-array 32)
          sub-c (double-array 32)]
      (aset lse 0 0.0)
      (aset lse 1 0.0)
      (nat-lse-add! lse (- log-1-g c-self))
      (loop [si 0]
        (when (< si k-senses)
          (when (nat-btest by-mask si)
            (let [g0 (aget grp-off si)
                  g1 (aget grp-off (inc si))
                  n (loop [gi g0 cnt 0]
                      (if (== gi g1)
                        cnt
                        (let [g (bit-and mask (aget grp-masks gi))]
                          (if (zero? g)
                            (recur (inc gi) cnt)
                            (do (aset parts cnt g)
                                (recur (inc gi) (inc cnt)))))))
                  lk (aget lk-arr si)
                  all (double (if (> n lk) n lk))
                  by' (nat-bclear by-mask si)]
              (if (== n 1)
                (nat-lse-add! lse (- (Math/log g-div)
                                     (nat-dep-1 by' mask meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)))
                (if (== n 2)
                  (let [c-split (+ (nat-dep-1 by' (aget parts 0) meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)
                                   (nat-dep-1 by' (aget parts 1) meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals))
                        p2 (- 0.5 (/ 1.0 all))]
                    (nat-lse-add! lse (- (Math/log (* g-div (+ 0.5 (/ 1.0 all)))) c-split))
                    (when (pos? p2)
                      (nat-lse-add! lse (- (Math/log (* g-div p2))
                                           (nat-dep-1 by' mask meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)))))
                  (let [c-all (loop [pi 0 s 0.0]
                                (if (== pi n)
                                  s
                                  (let [cp (nat-dep-1 by' (aget parts pi) meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)]
                                    (aset sub-c pi cp)
                                    (recur (inc pi) (+ s cp)))))
                        p-same (* 0.5 (- 1.0 (/ (double n) all)))
                        log-p-one (Math/log (* g-div (/ 0.5 all)))]
                    (nat-lse-add! lse (- (Math/log (* g-div 0.5)) c-all))
                    (when (pos? p-same)
                      (nat-lse-add! lse (- (Math/log (* g-div p-same))
                                           (nat-dep-1 by' mask meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals))))
                    (loop [pi 0]
                      (when (< pi n)
                        (let [g (aget parts pi)
                              c-pair (+ (aget sub-c pi)
                                        (nat-dep-1 by' (bit-xor mask g) meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals))]
                          (nat-lse-add! lse (- log-p-one c-pair))
                          (recur (inc pi))))))))))
          (recur (inc si))))
      (- (+ (aget lse 0) (Math/log (aget lse 1)))))))

(defn- all-cost
  "The same in whichever way it depends on what the agent `hads`."
  ^double [state {:keys [guarded] :as level} known outs base hads]
  (let [hads (if (vector? hads) hads (vec hads))
        m (count hads)
        by (vec (sort-by str (asked-by state hads)))
        k-senses (count by)
        left0 (long (guards-at-most state k-senses))]
    (if (or (<= m 1) (zero? k-senses) (zero? left0) (> m 30) (> k-senses 25))
      (depending state level (in-part level known outs base hads) (set by) left0 hads)
      (let [ws (:doubts level)
            lk-vec (mapv #(long (looks-known state %)) by)
            full-mask (dec (bit-shift-left 1 m))
            has-known? (boolean (seq known))
            has-outs? (boolean (seq outs))
            u-set (loop [i 0 ks (transient #{})]
                    (if (= i m)
                      (persistent! ks)
                      (let [h (nth hads i)
                            ks (if-let [km (when has-known? (get known h))]
                                 (reduce-kv (fn [s k _] (conj! s k)) ks km)
                                 ks)
                            ks (if-let [om (when has-outs? (get outs h))]
                                 (reduce-kv (fn [s k _] (conj! s k)) ks om)
                                 ks)]
                        (recur (inc i) ks))))
            u-keys (vec (sort-by str u-set))
            u (count u-keys)
            u-idx (loop [j 0 idx {}] (if (= j u) idx (recur (inc j) (assoc idx (nth u-keys j) j))))]
        (if (zero? u)
          0.0
          (let [base-arr (double-array u)
                _ (dotimes [j u] (aset base-arr j (double (base (nth u-keys j)))))
                k-arr (if has-known?
                        (let [arr (long-array (* m u))]
                          (dotimes [i m]
                            (when-let [km (get known (nth hads i))]
                              (let [off (* i u)]
                                (reduce-kv (fn [_ k cnt] (aset arr (+ off (long (get u-idx k))) (long cnt))) nil km))))
                          arr)
                        (long-array 0))
                o-arr (if has-outs?
                        (let [arr (long-array (* m u))]
                          (dotimes [i m]
                            (when-let [om (get outs (nth hads i))]
                              (let [off (* i u)]
                                (reduce-kv (fn [_ k cnt] (aset arr (+ off (long (get u-idx k))) (long cnt))) nil om))))
                          arr)
                        (long-array 0))
                d-cnt (count ws)
                ds-src (if (= d-cnt (count doubts)) doubts of-chance)
                all-by-mask (dec (bit-shift-left 1 k-senses))
                log-1-g (Math/log (- 1.0 (double guarded)))
                guarded-d (double guarded)]
            (if (<= left0 2)
                      (let [wd-arr (double-array (* 2 d-cnt))
                            _ (dotimes [di d-cnt]
                                (aset wd-arr di (double (nth ws di)))
                                (aset wd-arr (+ d-cnt di) (double (nth ds-src di))))
                            grp-off (long-array (inc k-senses))
                            lk-arr (long-array k-senses)
                            grp-list (loop [si 0 off 0 acc (transient [])]
                                       (if (= si k-senses)
                                         (do (aset grp-off k-senses off) (persistent! acc))
                                         (let [sense (nth by si)
                                               _ (aset grp-off si off)
                                               _ (aset lk-arr si (long (nth lk-vec si)))
                                               by-look (loop [i 0 bl {}]
                                                         (if (= i m)
                                                           bl
                                                           (let [v (get (nth hads i) sense)]
                                                             (recur (inc i) (assoc bl v (bit-set (long (get bl v 0)) i))))))
                                               n-g (count by-look)
                                               acc (reduce (fn [a e] (conj! a (val e))) acc (sort-by (comp str key) by-look))]
                                           (recur (inc si) (+ off n-g) acc))))
                            ng (count grp-list)
                            grp-masks (long-array ng)
                            _ (dotimes [gi ng] (aset grp-masks gi (long (nth grp-list gi))))
                            has-k-i (if has-known? 1 0)
                            has-o-i (if has-outs? 1 0)]
                        (native ^:hold-gc [^long all-by-mask ^long full-mask ^long left0 ^long k-senses ^double guarded-d ^double log-1-g
                                           ^longs grp-off ^longs grp-masks ^longs lk-arr
                                           ^long m ^long u ^long has-k-i ^long has-o-i
                                           ^longs k-arr ^longs o-arr ^doubles base-arr ^doubles wd-arr ^long d-cnt]
                          (let [meta-l (long-array 8)
                                meta-d (double-array 2)
                                b-buf (long-array u)
                                a-buf (long-array u)
                                r-buf (double-array 8)
                                ckeys (long-array 256)
                                cvals (double-array 256)]
                            (aset meta-l 0 k-senses)
                            (aset meta-l 1 m)
                            (aset meta-l 2 u)
                            (aset meta-l 3 has-k-i)
                            (aset meta-l 4 has-o-i)
                            (aset meta-l 5 d-cnt)
                            (aset meta-d 0 guarded-d)
                            (aset meta-d 1 log-1-g)
                            (if (== left0 1)
                              (nat-dep-1 all-by-mask full-mask meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)
                              (nat-dep-2 all-by-mask full-mask meta-l meta-d grp-off grp-masks lk-arr k-arr o-arr base-arr wd-arr b-buf a-buf r-buf ckeys cvals)))))
                      (let [ws-arr (double-array d-cnt)
                            ds-arr (double-array d-cnt)
                            _ (dotimes [di d-cnt]
                        (aset ws-arr di (double (nth ws di)))
                        (aset ds-arr di (double (nth ds-src di))))
                    b-buf (long-array u)
                    a-buf (long-array u)
                    r-buf (double-array d-cnt)
                    rc-flat (fn ^double [^longs kbuf ^long ktot ^longs obuf ^long otot]
                              (if (zero? otot)
                                0.0
                                (if (= 1 otot)
                                  (let [j (loop [j 0] (if (pos? (aget obuf j)) j (recur (inc j))))
                                        had (double (if kbuf (aget kbuf j) 0))
                                        open (aget base-arr j)
                                        n (double ktot)]
                                    (loop [di 0 sum 0.0]
                                      (if (= di d-cnt)
                                        (- (Math/log sum))
                                        (let [d (aget ds-arr di)]
                                          (recur (inc di) (+ sum (* (aget ws-arr di) (/ (+ had (* d open)) (+ n d)))))))))
                                  (do
                                    (dotimes [di d-cnt]
                                      (let [d (aget ds-arr di)]
                                        (aset r-buf di
                                              (loop [j 0 n (double ktot) s 0.0]
                                                (if (= j u)
                                                  s
                                                  (let [cnt (aget obuf j)]
                                                    (if (zero? cnt)
                                                      (recur (inc j) n s)
                                                      (let [had (double (if kbuf (aget kbuf j) 0))
                                                            open (aget base-arr j)]
                                                        (recur (inc j) (+ n (double cnt))
                                                               (+ s (- (rising (+ had (* d open)) cnt)
                                                                       (rising (+ n d) cnt))))))))))))
                                    (let [top (loop [di 1 mx (aget r-buf 0)]
                                                (if (= di d-cnt) mx (recur (inc di) (max mx (aget r-buf di)))))]
                                      (loop [di 0 sum 0.0]
                                        (if (= di d-cnt)
                                          (- (+ top (Math/log sum)))
                                          (recur (inc di) (+ sum (* (aget ws-arr di) (Math/exp (- (aget r-buf di) top))))))))))))
                    cost-cache (volatile! {})
                    cost-mask (fn ^double [^long mask]
                                (if-let [c (get @cost-cache mask)]
                                  (double c)
                                  (let [c (do
                                            (when has-known? (dotimes [j u] (aset b-buf j 0)))
                                            (when has-outs? (dotimes [j u] (aset a-buf j 0)))
                                            (let [ktot (if has-known?
                                                         (loop [i 0 tot 0]
                                                           (if (= i m)
                                                             tot
                                                             (if (bit-test mask i)
                                                               (let [off (* i u)]
                                                                 (recur (inc i)
                                                                        (loop [j 0 t tot]
                                                                          (if (= j u) t
                                                                              (let [v (aget ^longs k-arr (+ off j))]
                                                                                (if (zero? v)
                                                                                  (recur (inc j) t)
                                                                                  (do (aset b-buf j (+ (aget b-buf j) v))
                                                                                      (recur (inc j) (+ t v)))))))))
                                                               (recur (inc i) tot))))
                                                         0)
                                                  otot (if has-outs?
                                                         (loop [i 0 tot 0]
                                                           (if (= i m)
                                                             tot
                                                             (if (bit-test mask i)
                                                               (let [off (* i u)]
                                                                 (recur (inc i)
                                                                        (loop [j 0 t tot]
                                                                          (if (= j u) t
                                                                              (let [v (aget ^longs o-arr (+ off j))]
                                                                                (if (zero? v)
                                                                                  (recur (inc j) t)
                                                                                  (do (aset a-buf j (+ (aget a-buf j) v))
                                                                                      (recur (inc j) (+ t v)))))))))
                                                               (recur (inc i) tot))))
                                                         0)]
                                              (cond
                                                (and has-known? has-outs?)
                                                (+ (rc-flat nil 0 b-buf ktot) (rc-flat b-buf ktot a-buf otot))
                                                has-known?
                                                (rc-flat nil 0 b-buf ktot)
                                                :else
                                                (rc-flat nil 0 a-buf otot))))]
                                    (vswap! cost-cache assoc mask c)
                                    c)))
                    senses-info (mapv (fn [si]
                                        (let [sense (nth by si)
                                              by-look (reduce-kv (fn [acc i had]
                                                                   (let [v (get had sense)]
                                                                     (assoc acc v (bit-set (long (get acc v 0)) i))))
                                                                 {} hads)
                                              groups (mapv val (sort-by (comp str key) by-look))
                                              lk (long (nth lk-vec si))]
                                          [groups lk]))
                                      (range k-senses))
                    dep-cache (volatile! {})
                    dep (fn dep ^double [^long by-mask ^long left ^long mask]
                          (if (or (zero? left) (zero? by-mask) (zero? (bit-and mask (dec mask))))
                            (cost-mask mask)
                            (let [ck (+ mask (bit-shift-left (+ left (bit-shift-left by-mask 3)) 30))]
                              (if-let [c (get @dep-cache ck)]
                                (double c)
                                (let [n-by (long (Long/bitCount by-mask))
                                      g-div (/ guarded-d (double n-by))
                                      c-self (cost-mask mask)
                                      l' (dec left)
                                      leaf? (zero? l')
                                      terms (loop [si 0 ts [(- log-1-g c-self)]]
                                              (if (= si k-senses)
                                                ts
                                                (if-not (bit-test by-mask si)
                                                  (recur (inc si) ts)
                                                  (let [[groups lk] (nth senses-info si)
                                                        parts (loop [gi 0 acc []]
                                                                (if (= gi (count groups))
                                                                  acc
                                                                  (let [g (bit-and mask (long (nth groups gi)))]
                                                                    (recur (inc gi) (if (zero? g) acc (conj acc g))))))
                                                        n (count parts)
                                                        all (double (max n (long lk)))
                                                        by' (bit-clear by-mask si)
                                                        sub (fn ^double [^long pm] (if leaf? (cost-mask pm) (dep by' l' pm)))
                                                        add-term (fn [ts ^double p ^double sub-cost]
                                                                   (if (pos? p)
                                                                     (conj ts (- (Math/log (* g-div p)) sub-cost))
                                                                     ts))]
                                                    (recur (inc si)
                                                           (case n
                                                             1 (add-term ts 1.0 (if leaf? c-self (dep by' l' mask)))
                                                             2 (let [c-split (+ (sub (long (nth parts 0))) (sub (long (nth parts 1))))
                                                                     p2 (- 0.5 (/ 1.0 all))]
                                                                 (-> ts
                                                                     (add-term (+ 0.5 (/ 1.0 all)) c-split)
                                                                     (cond-> (pos? p2) (add-term p2 (if leaf? c-self (dep by' l' mask))))))
                                                             (let [c-all (loop [pi 0 s 0.0]
                                                                           (if (= pi n) s (recur (inc pi) (+ s (sub (long (nth parts pi)))))))
                                                                   p-same (* 0.5 (- 1.0 (/ (double n) all)))
                                                                   ts (-> ts
                                                                          (add-term 0.5 c-all)
                                                                          (cond-> (pos? p-same) (add-term p-same (if leaf? c-self (dep by' l' mask)))))
                                                                   p-one (/ 0.5 all)]
                                                               (loop [pi 0 ts ts]
                                                                 (if (= pi n)
                                                                   ts
                                                                   (let [g (long (nth parts pi))
                                                                         rest-m (bit-xor mask g)
                                                                         c-pair (+ (sub g) (sub rest-m))]
                                                                     (recur (inc pi) (add-term ts p-one c-pair))))))))))))
                                      res (- (double (fe/log-sum-exp terms)))]
                                  (vswap! dep-cache assoc ck res)
                                  res)))))]
                (dep all-by-mask left0 full-mask)))))))))

(defn- preds-of "The senses of a place (or of the agent) that come before this one in fixed order." [{:keys [its-own] :as state} sense]
  (vec (take-while #(not= % sense) (if (contains? its-own sense) (senses/of-agent state) (senses/of-place state)))))

(defn- has-preds?
  "Whether any sense precedes `sense` in `of-agent` (if in `:its-own`) or `of-place`, allocation-free."
  [{:keys [its-own senses memory] :as state} sense]
  (if (and its-own (contains? its-own sense))
    (let [ao (:agent-order-all state)]
      (if (and ao (identical? its-own (:place-order-own state)))
        (boolean (and (seq ao) (not= sense (nth ao 0))))
        (let [s-str (str sense)]
          (boolean (some #(neg? (compare (str %) s-str)) its-own)))))
    (let [po (:place-order-all state)]
      (if (and po
               (contains? senses sense)
               (identical? senses (:place-order-senses state))
               (identical? its-own (:place-order-own state))
               (identical? (:sense-order memory) (:place-order-src state)))
        (boolean (and (seq po) (not= sense (nth po 0))))
        (let [ord (:sense-order memory)]
          (if (empty? ord)
            (let [s-str (str sense)]
              (boolean (some (fn [k]
                               (and (not (and its-own (contains? its-own k)))
                                    (neg? (compare (str k) s-str))))
                             (keys senses))))
            (let [n (count ord)]
              (loop [i 0 saw-place? false]
                (if (= i n)
                  (if saw-place?
                    true
                    (let [s-str (str sense)]
                      (boolean (some (fn [k]
                                       (and (not (and its-own (contains? its-own k)))
                                            (neg? (compare (str k) s-str))))
                                     (keys senses)))))
                  (let [k (nth ord i)]
                    (cond (= k sense) saw-place?
                          (and (contains? senses k) (not (and its-own (contains? its-own k))))
                          (recur (inc i) true)
                          :else (recur (inc i) saw-place?))))))))))))

(defn- place-share
  "How much a sense goes by the place itself (vs by chance or by earlier senses)."
  ^double [goes-by has-preds?]
  (max 1.0e-6 (min (- 1.0 1.0e-6) (double (get goes-by nil (if has-preds? 0.5 0.85))))))

(defn- any-prob
  "How likely a sense shows `out` anywhere, independent of place."
  ^double [usual sense ^double n out]
  (let [came (get usual [::any sense])]
    (if (empty? came)
      (/ 1.0 n)
      (/ (+ (double (get came out 0)) (/ 1.0 n)) (inc (total came))))))

(defn- by-prob
  "How likely `sense` shows `out` given earlier `other` showed `told`, using learned sharpness."
  ^double [usual by-sharp sense other told ^double n out]
  (let [came (get usual [::by sense other told])
        u (/ 1.0 n)]
    (if (empty? came)
      u
      (let [ws (if by-sharp (get by-sharp [sense other] unsure) unsure)
            tot (total came)
            had (double (get came out 0))
            w0 (double (nth ws 0))
            w1 (double (nth ws 1))
            w2 (double (nth ws 2))
            w3 (double (nth ws 3))]
        (+ (* w0 (/ (+ had (* 0.001 u)) (+ tot 0.001)))
           (* w1 (/ (+ had (* 0.01 u)) (+ tot 0.01)))
           (* w2 (/ (+ had (* 0.1 u)) (+ tot 0.1)))
           (* w3 (/ (+ had u) (+ tot 1.0))))))))

(defn- indep-prob
  "How likely `sense` shows `out` when place-independent (mixture of `:any` and present earlier senses in `had`)."
  (^double [usual [sense goes-by by-sharp] ^double n had out]
   (indep-prob usual sense goes-by by-sharp n had out))
  (^double [usual sense goes-by by-sharp ^double n had out]
   (let [p-any (any-prob usual sense n out)]
     (if (empty? had)
       p-any
       (if (== 1 (count had))
         (let [e (first had)
               as (key e)]
           (if-not (now? as)
             p-any
             (let [other (peek as)
                   p (by-prob usual by-sharp sense other (val e) n out)]
               (if goes-by
                 (let [w-any (double (get goes-by :any 0.1))
                       w (double (get goes-by other 0.4))]
                   (/ (+ (* w-any p-any) (* w p)) (+ w-any w)))
                 (/ (+ (* 0.1 p-any) (* 0.4 p)) 0.5)))))
         (if goes-by
           (let [w-any (double (get goes-by :any 0.1))]
             (loop [s (seq had) w-sum 0.0 wp-sum 0.0 def-p-sum 0.0 k-all 0.0 k-def 0.0]
               (if (nil? s)
                 (if (zero? k-all)
                   p-any
                   (if (zero? k-def)
                     (/ (+ (* w-any p-any) wp-sum) (+ w-any w-sum))
                     (let [def-other (/ 0.4 k-all)]
                       (/ (+ (* w-any p-any) wp-sum (* def-other def-p-sum))
                          (+ w-any w-sum (* k-def def-other))))))
                 (let [e (first s)
                       as (key e)]
                   (if (now? as)
                     (let [other (peek as)
                           p (by-prob usual by-sharp sense other (val e) n out)
                           w (get goes-by other)]
                       (if (some? w)
                         (let [wd (double w)]
                           (recur (next s) (+ w-sum wd) (+ wp-sum (* wd p)) def-p-sum (+ k-all 1.0) k-def))
                         (recur (next s) w-sum wp-sum (+ def-p-sum p) (+ k-all 1.0) (+ k-def 1.0))))
                     (recur (next s) w-sum wp-sum def-p-sum k-all k-def))))))
           (loop [s (seq had) k-all 0.0 p-sum 0.0]
             (if (nil? s)
               (if (zero? k-all)
                 p-any
                 (/ (+ (* 0.1 p-any) (* (/ 0.4 k-all) p-sum)) 0.5))
               (let [e (first s)
                     as (key e)]
                 (if (now? as)
                   (recur (next s) (+ k-all 1.0) (+ p-sum (by-prob usual by-sharp sense (peek as) (val e) n out)))
                   (recur (next s) k-all p-sum)))))))))))

(defn indep-tbl-for
  "Returns a per-`(ab-uid, bs-id)` volatile sense table `{sense [any-vol by-vol]}` from `:indep-cache`,
  or nil when `:indep-cache` / `:usual-id-cache` / known `by-sharp` identity are unavailable."
  [{:keys [indep-cache usual-id-cache l1-m0 l1-m1]} usual by-sharp]
  (when (and indep-cache usual-id-cache)
    (let [bs-id (cond (nil? by-sharp) 0
                      (identical? by-sharp (:by-sharp l1-m0)) 1
                      (identical? by-sharp (:by-sharp l1-m1)) 2
                      :else nil)]
      (when (some? bs-id)
        (let [ab-uid (any-by-uid usual-id-cache usual)
              tk [ab-uid bs-id]]
          (or (get @indep-cache tk)
              (let [v (volatile! {})]
                (vswap! indep-cache assoc tk v)
                v)))))))

(defn indep-sense-entry
  "Returns `[any-vol by-vol ic-vol]` for `sense` inside an `indep-tbl-for` volatile table."
  [tbl sense]
  (when tbl
    (or (get @tbl sense)
        (let [e [(volatile! {}) (volatile! {}) (volatile! {})]]
          (vswap! tbl assoc sense e)
          e))))

(defn indep-prob-prevs-entry
  "Exact `indep-prob` for `sense` showing `v-real` given ordered earlier senses `(subvec ord 0 i)`
  with real looks `(subvec prev-v 0 i)`, using pre-fetched `[any-vol by-vol]` with zero vector-key allocation."
  ^double [entry usual sense goes-by by-sharp ^double n ord prev-v ^long i v-real]
  (if-not entry
    (let [p-any (any-prob usual sense n v-real)]
      (if (zero? i)
        p-any
        (let [w-any (if goes-by (double (get goes-by :any 0.1)) 0.1)
              def-other (/ 0.4 (double i))]
          (loop [k 0 tw w-any tp (* w-any p-any)]
            (if (== k i)
              (/ tp tw)
              (let [other (nth ord k)
                    ov (nth prev-v k)
                    w (if goes-by (double (get goes-by other def-other)) def-other)]
                (recur (inc k) (+ tw w) (+ tp (* w (by-prob usual by-sharp sense other ov n v-real))))))))))
    (let [any-v (nth entry 0)
          p-any (double (or (get @any-v v-real)
                            (let [p (any-prob usual sense n v-real)]
                              (vswap! any-v assoc v-real p)
                              p)))]
      (if (zero? i)
        p-any
        (let [by-v (nth entry 1)
              w-any (if goes-by (double (get goes-by :any 0.1)) 0.1)
              def-other (/ 0.4 (double i))]
          (loop [k 0 tw w-any tp (* w-any p-any)]
            (if (== k i)
              (/ tp tw)
              (let [other (nth ord k)
                    ov (nth prev-v k)
                    w (if goes-by (double (get goes-by other def-other)) def-other)
                    bm @by-v
                    om (get bm other)
                    ovm (when om (get om ov))
                    p (if-let [c (when ovm (get ovm v-real))]
                        (double c)
                        (let [pv (by-prob usual by-sharp sense other ov n v-real)]
                          (vreset! by-v (assoc bm other (assoc (or om {}) ov (assoc (or ovm {}) v-real pv))))
                          pv))]
                (recur (inc k) (+ tw w) (+ tp (* w p)))))))))))

(defn- indep-prob-cached
  "Exact `indep-prob` with zero-vector-key nested `:indep-cache` acceleration."
  ^double [state usual sense goes-by by-sharp ^double n had out]
  (let [tbl (indep-tbl-for state usual by-sharp)]
    (if-not tbl
      (indep-prob usual sense goes-by by-sharp n had out)
      (let [entry (indep-sense-entry tbl sense)
            any-v (nth entry 0)
            p-any (double (or (get @any-v out)
                              (let [p (any-prob usual sense n out)]
                                (vswap! any-v assoc out p)
                                p)))]
        (if (empty? had)
          p-any
          (let [by-v (nth entry 1)
                by-p (fn ^double [other ov]
                       (let [bm @by-v
                             om (get bm other)
                             ovm (when om (get om ov))]
                         (if-let [c (when ovm (get ovm out))]
                           (double c)
                           (let [pv (by-prob usual by-sharp sense other ov n out)]
                             (vreset! by-v (assoc bm other (assoc (or om {}) ov (assoc (or ovm {}) out pv))))
                             pv))))]
            (if (== 1 (count had))
              (let [e (first had)
                    as (key e)]
                (if-not (now? as)
                  p-any
                  (let [other (peek as)
                        p (by-p other (val e))]
                    (if goes-by
                      (let [w-any (double (get goes-by :any 0.1))
                            w (double (get goes-by other 0.4))]
                        (/ (+ (* w-any p-any) (* w p)) (+ w-any w)))
                      (/ (+ (* 0.1 p-any) (* 0.4 p)) 0.5)))))
              (if goes-by
                (let [w-any (double (get goes-by :any 0.1))]
                  (loop [s (seq had) w-sum 0.0 wp-sum 0.0 def-p-sum 0.0 k-all 0.0 k-def 0.0]
                    (if (nil? s)
                      (if (zero? k-all)
                        p-any
                        (if (zero? k-def)
                          (/ (+ (* w-any p-any) wp-sum) (+ w-any w-sum))
                          (let [def-other (/ 0.4 k-all)]
                            (/ (+ (* w-any p-any) wp-sum (* def-other def-p-sum))
                               (+ w-any w-sum (* k-def def-other))))))
                      (let [e (first s)
                            as (key e)]
                        (if (now? as)
                          (let [other (peek as)
                                p (by-p other (val e))
                                w (get goes-by other)]
                            (if (some? w)
                              (let [wd (double w)]
                                (recur (next s) (+ w-sum wd) (+ wp-sum (* wd p)) def-p-sum (+ k-all 1.0) k-def))
                              (recur (next s) w-sum wp-sum (+ def-p-sum p) (+ k-all 1.0) (+ k-def 1.0))))
                          (recur (next s) w-sum wp-sum def-p-sum k-all k-def))))))
                (loop [s (seq had) k-all 0.0 p-sum 0.0]
                  (if (nil? s)
                    (if (zero? k-all)
                      p-any
                      (/ (+ (* 0.1 p-any) (* (/ 0.4 k-all) p-sum)) 0.5))
                    (let [e (first s)
                          as (key e)]
                      (if (now? as)
                        (recur (next s) (+ k-all 1.0) (+ p-sum (by-p (peek as) (val e))))
                        (recur (next s) k-all p-sum)))))))))))))

(defn indep-prob-prevs
  "Exact `indep-prob` for `sense` showing `v-real` given ordered earlier senses `(subvec ord 0 i)`
  with real looks `(subvec prev-v 0 i)`, avoiding `had` map allocation and using `:indep-cache`."
  ^double [state usual sense goes-by by-sharp ^double n ord prev-v ^long i v-real]
  (let [tbl (indep-tbl-for state usual by-sharp)]
    (indep-prob-prevs-entry (indep-sense-entry tbl sense) usual sense goes-by by-sharp n ord prev-v i v-real)))

(defn- indep-cost-uncached
  ^double [{:keys [usual] :as state} [sense goes-by by-sharp] by-had]
  (let [n (inc (double (senses/how-many state sense)))
        inv-n (/ 1.0 n)
        any-came (get usual [::any sense])
        any-has? (boolean (seq any-came))
        any-denom (if any-has? (inc (total any-came)) 1.0)
        w-any (if goes-by (double (get goes-by :any 0.1)) 0.1)]
    (- (double
         (reduce-kv
           (fn [^double sum had outs]
             (if (empty? had)
               (reduce-kv
                 (fn [^double s out times]
                   (let [r (if (seq? out) (senses/real-look out) out)
                         p (if any-has? (/ (+ (double (get any-came r 0)) inv-n) any-denom) inv-n)]
                     (+ s (* (long times) (Math/log p)))))
                 sum outs)
               (let [;; Scan `had` without allocating when 0 or 1 `now?` entries exist
                     res (reduce-kv (fn [st as told]
                                      (if-not (now? as)
                                        st
                                        (let [other (peek as)]
                                          (cond
                                            (nil? st) [other told]
                                            (vector? (nth st 0)) (conj st [other told])
                                            :else [st [other told]]))))
                                    nil had)]
                 (cond
                   (nil? res)
                   (reduce-kv
                     (fn [^double s out times]
                       (let [r (if (seq? out) (senses/real-look out) out)
                             p (if any-has? (/ (+ (double (get any-came r 0)) inv-n) any-denom) inv-n)]
                         (+ s (* (long times) (Math/log p)))))
                     sum outs)

                   (not (vector? (nth res 0)))
                   (let [other (nth res 0)
                         told (nth res 1)
                         bc (get usual [::by sense other told])
                         bh? (boolean (seq bc))
                         bt (if bh? (total bc) 0.0)
                         ws (when bh? (if by-sharp (get by-sharp [sense other] unsure) unsure))
                         w-raw (when goes-by (get goes-by other))
                         w (if (some? w-raw) (double w-raw) 0.4)
                         inv-wt (/ 1.0 (+ w-any w))
                         w0 (if bh? (double (nth ws 0)) 0.0)
                         w1 (if bh? (double (nth ws 1)) 0.0)
                         w2 (if bh? (double (nth ws 2)) 0.0)
                         w3 (if bh? (double (nth ws 3)) 0.0)]
                     (reduce-kv
                       (fn [^double s out times]
                         (let [r (if (seq? out) (senses/real-look out) out)
                               p-any (if any-has? (/ (+ (double (get any-came r 0)) inv-n) any-denom) inv-n)
                               p-by (if bh?
                                      (let [hd (double (get bc r 0))]
                                        (+ (* w0 (/ (+ hd (* 0.001 inv-n)) (+ bt 0.001)))
                                           (* w1 (/ (+ hd (* 0.01 inv-n)) (+ bt 0.01)))
                                           (* w2 (/ (+ hd (* 0.1 inv-n)) (+ bt 0.1)))
                                           (* w3 (/ (+ hd inv-n) (+ bt 1.0)))))
                                      inv-n)
                               p (* (+ (* w-any p-any) (* w p-by)) inv-wt)]
                           (+ s (* (long times) (Math/log p)))))
                       sum outs))

                   :else
                   (let [kn (count res)
                         def-other (/ 0.4 (double kn))
                         nows (loop [i 0 v (transient []) wt w-any]
                                (if (== i kn)
                                  [(persistent! v) (/ 1.0 wt)]
                                  (let [pair (nth res i)
                                        other (nth pair 0)
                                        told (nth pair 1)
                                        bc (get usual [::by sense other told])
                                        bh? (boolean (seq bc))
                                        bt (if bh? (total bc) 0.0)
                                        ws (when bh? (if by-sharp (get by-sharp [sense other] unsure) unsure))
                                        w-raw (when goes-by (get goes-by other))
                                        w (if (some? w-raw) (double w-raw) def-other)]
                                    (recur (inc i) (conj! v [w bh? bc bt ws]) (+ wt w)))))
                         now-v (nth nows 0)
                         inv-wt (double (nth nows 1))]
                     (reduce-kv
                       (fn [^double s out times]
                         (let [r (if (seq? out) (senses/real-look out) out)
                               p-any (if any-has? (/ (+ (double (get any-came r 0)) inv-n) any-denom) inv-n)
                               num (loop [i 0 acc (* w-any p-any)]
                                     (if (== i kn)
                                       acc
                                       (let [[w bh? bc ^double bt ws] (nth now-v i)
                                             p-by (if bh?
                                                    (let [hd (double (get bc r 0))]
                                                      (+ (* (double (nth ws 0)) (/ (+ hd (* 0.001 inv-n)) (+ bt 0.001)))
                                                         (* (double (nth ws 1)) (/ (+ hd (* 0.01 inv-n)) (+ bt 0.01)))
                                                         (* (double (nth ws 2)) (/ (+ hd (* 0.1 inv-n)) (+ bt 0.1)))
                                                         (* (double (nth ws 3)) (/ (+ hd inv-n) (+ bt 1.0)))))
                                                    inv-n)]
                                         (recur (inc i) (+ acc (* (double w) p-by))))))]
                           (+ s (* (long times) (Math/log (* num inv-wt))))))
                       sum outs))))))
           0.0 by-had)))))

(defn- indep-cost
  "How surprising all that came of a sense row is, {had outs}, if place-independent (`indep-prob`)."
  ^double [{:keys [usual l1-m0 l1-m1] :as state} [sense goes-by by-sharp :as of-sense] by-had]
  (if (empty? by-had)
    0.0
    (if-let [tbl (indep-tbl-for state usual by-sharp)]
      (let [ic-vol (nth (indep-sense-entry tbl sense) 2)
            gb-id (cond (nil? goes-by) 0
                        (identical? goes-by (get (:goes-by l1-m0) sense)) 1
                        (identical? goes-by (get (:goes-by l1-m1) sense)) 2
                        :else goes-by)
            k [gb-id by-had]]
        (if-let [c (get @ic-vol k)]
          (double c)
          (let [c (indep-cost-uncached state of-sense by-had)
                m @ic-vol]
            (vreset! ic-vol (assoc (if (>= (count m) 1024) {} m) k c))
            c)))
      (indep-cost-uncached state of-sense by-had))))

(defn- neg-lse-2 ^double [^double a ^double b]
  (let [mx (if (>= a b) a b)]
    (if (== mx ##-Inf)
      ##Inf
      (- (+ mx (Math/log (+ (Math/exp (- a mx)) (Math/exp (- b mx)))))))))

(defn- in-either-way
  "How surprising all that came of a row of a sense is: either by the place (`of-place`) or place-independent (`indep-cost`)."
  ^double [state [sense goes-by :as of-sense] of-place by-had]
  (let [w-place (place-share goes-by (has-preds? state sense))
        w-indep (- 1.0 w-place)]
    (neg-lse-2 (- (Math/log w-place) (double of-place))
               (- (Math/log w-indep) (indep-cost state of-sense by-had)))))

(defn- once-told
  "How surprising a single outcome of a row of a sense is if nothing is known of that row (`in-either-way`)."
  ^double [{:keys [usual] :as state} [sense goes-by by-sharp] had out base]
  (let [w-place (place-share goes-by (has-preds? state sense))
        p-place (double (base (if (senses/same? out) :other out)))
        n (inc (double (senses/how-many state sense)))
        p-indep (indep-prob-cached state usual sense goes-by by-sharp n had (senses/real-look out))]
    (- (Math/log (+ (* w-place p-place) (* (- 1.0 w-place) p-indep))))))

(defn place-once-prob
  "Exact place-side prior probability `p-place` for an unseen `of-place?` row `k` showing `pout`."
  ^double [{:keys [usual rules] :as state} k pout]
  (let [look (first k)
        sense (nth look 1)
        was (nth look 2 nil)
        sig (second k)
        looks (double (senses/how-many state sense))
        n (inc looks)
        pout-place (if (senses/same? pout) :other pout)]
    (if (or (nil? was) (= ::first sig))
      (/ 1.0 n)
      (let [{:keys [same other] :or {same 0 other 0}}
            (get usual (as-usual rules sig (when (:with-looks rules) (row-look k))))
            open (if (or (nil? sig) (from? sig)) 0.5 (/ 1.0 3.0))
            any (/ (+ (double other) open) (+ (double same) (double other) (* 2.0 open)))
            kinds (get usual [sense sig] {})
            changed (/ (+ (double (get kinds :other 0)) any) (+ (total kinds) 1.0))]
        (if (= was pout-place) (- 1.0 changed) (/ changed (max 1.0 looks)))))))

(defn part-once-cost
  "Exact `(guarded-cost state (as-sure level k) nil {h {pout 1}} #(anywhere state k %))`
  without allocating a `{h {pout 1}}` map, `as-sure` copy, or prior closure."
  ^double [{:keys [usual] :as state} level k h pout]
  (let [look (first k)]
    (cond
      (of-place? k)
      (let [sense (nth look 1)
            gb (get (:goes-by level) sense)
            w-place (place-share gb (has-preds? state sense))
            n (inc (double (senses/how-many state sense)))
            p-place (place-once-prob state k pout)
            p-indep (indep-prob-cached state usual sense gb (:by-sharp level) n h (senses/real-look pout))]
        (- (Math/log (+ (* w-place p-place) (* (- 1.0 w-place) p-indep)))))

      (and (of-agent? k) (contains? (:goes-by level) (nth look 1)))
      (let [sense (nth look 1)
            of-sense [sense (get (:goes-by level) sense) (:by-sharp level)]]
        (once-told state of-sense h pout #(anywhere state k %)))

      :else
      (- (Math/log (anywhere state k pout))))))

(defn- collect-now-by
  "Records `[::by sense other v] -> (get usual ...)` for every `now?` key present in `by-had`."
  [acc usual sense by-had]
  (if (empty? by-had)
    acc
    (reduce-kv (fn [m had _]
                 (if (empty? had)
                   m
                   (reduce-kv (fn [m as v]
                                (if (now? as)
                                  (let [bk [::by sense (peek as) v]]
                                    (if (contains? m bk) m (assoc m bk (get usual bk))))
                                  m))
                              m had)))
               acc by-had)))

(defn- row-usual-key
  "Minimal key capturing every `:usual` entry read by `row` (and optional `k-bh`, `o-bh`, `each-bhs`)."
  [{:keys [usual rules] :as state} row k-bh o-bh each-bhs include-way?]
  (let [look (first row)
        sig (second row)]
    (cond
      (not (vector? look))
      (if (= ::first sig)
        nil
        (let [u1 (get usual (as-usual rules sig (when (:with-looks rules) look)))]
          (if include-way? [u1 (get usual sig)] u1)))

      (= [:stay] look)
      (let [u1 (get usual (as-usual rules sig nil))]
        (if include-way? [u1 (get usual sig)] u1))

      (of-place? row)
      (let [sense (nth look 1)
            was (nth look 2 nil)
            u-any (get usual [::any sense])
            u-sig (when-not (or (nil? was) (= ::first sig))
                    [(get usual [sense sig])
                     (get usual (as-usual rules sig (when (:with-looks rules) (row-look row))))])
            u-by (let [m (collect-now-by {} usual sense k-bh)
                       m (collect-now-by m usual sense o-bh)]
                   (if (seq each-bhs)
                     (reduce (fn [m bh] (collect-now-by m usual sense bh)) m each-bhs)
                     m))]
        (if (empty? u-by)
          (if u-sig [u-any u-sig] u-any)
          [u-any u-sig u-by]))

      (brings? row)
      (let [of (peek look)]
        [(get usual [::brings of]) (get usual [::brings of sig])])

      (of-agent? row)
      (let [of (nth look 1)
            was (nth look 2)
            u-base [(get usual [of sig]) (get usual [of was sig]) (get usual [::any of])]
            u-by (let [m (collect-now-by {} usual of k-bh)
                       m (collect-now-by m usual of o-bh)]
                   (if (seq each-bhs)
                     (reduce (fn [m bh] (collect-now-by m usual of bh)) m each-bhs)
                     m))]
        (if (empty? u-by) u-base [u-base u-by]))

      :else
      (state-usual-uid state))))

(defn- open-for
  "Maps every outcome key present in `by-had` (`{had {out n}}`) to `(base out)`, extending `acc`."
  [acc by-had base]
  (reduce-kv (fn [m _ came]
               (reduce-kv (fn [m o _] (if (contains? m o) m (assoc m o (base o)))) m came))
             acc by-had))

(defn- plain-guarded-cost
  "How surprising `outs` are after `known` for a row without sense-level `of-sense` mixture."
  ^double [{:keys [priced] :as state} {:keys [guarded doubts stay-row?] :as level} known outs base]
  (let [kn (count known) on (count outs)]
    (cond
      (and (zero? kn) (zero? on)) 0.0
      (and (<= kn 1) (<= on 1)
           (or (zero? kn) (zero? on) (= (key (first known)) (key (first outs)))))
      (let [h (if (pos? on) (key (first outs)) (key (first known)))]
        (run-cost level (get known h) (get outs h) base))
      :else
      (let [hads (cond
                   (zero? kn) (vec (keys outs))
                   (zero? on) (vec (keys known))
                   :else (persistent!
                           (reduce-kv (fn [v k _] (if (contains? known k) v (conj! v k)))
                                      (reduce-kv (fn [v k _] (conj! v k)) (transient []) known)
                                      outs)))
            by (asked-by state hads)]
        (if (empty? by)
          (run-cost level (when (pos? kn) (in-one known hads)) (when (pos? on) (in-one outs hads)) base)
          (let [guarded (if (and stay-row?
                                 (some (fn [s] (and (vector? s) (= ::at (first s))
                                                    (next (into #{} (keep #(get % s)) hads))))
                                       by))
                          (max 0.5 (double guarded))
                          guarded)
                level (assoc level :guarded guarded)
                gmax (guards-at-most state (count by))
                lk (reduce (fn [m s] (assoc m s (looks-known state s))) {} by)
                open-known (when (pos? kn) (open-for {} known base))
                open (open-for (or open-known {}) outs base)
                asked [::pgc known outs open guarded doubts gmax lk]]
            (or (when priced (get @priced asked))
                (let [nats (if (zero? kn)
                             (all-cost state level nil outs open hads)
                             (let [k-key [::all-known known hads open-known guarded doubts gmax lk]
                                   c-known (or (when priced (get @priced k-key))
                                               (let [c (all-cost state level known nil open-known hads)]
                                                 (when priced (vswap! priced assoc k-key c))
                                                 c))]
                               (- (all-cost state level known outs open hads) (double c-known))))]
                  (when priced (vswap! priced assoc asked nats)) nats))))))))

(defn- by-ctx-for
  "Extracts `[::by sense prev prev-v]` entries from `usual` for every `now?` key present in `by-had`."
  [acc by-had sense usual]
  (reduce-kv (fn [m had _]
               (reduce-kv (fn [m as v]
                            (if (now? as)
                              (let [k [::by sense (peek as) v]]
                                (if (contains? m k) m (assoc m k (get usual k))))
                              m))
                          m had))
             acc by-had))

(defn- pgc-bkey
  "Place-model `usual` key for an `of-place?` row (independent of `[::any]`/`[::by]` counts)."
  [{:keys [usual rules]} row]
  (let [look (first row)
        was-l (nth look 2 nil)
        sig (second row)]
    (when-not (or (nil? was-l) (= ::first sig))
      [(get usual [(nth look 1) sig])
       (get usual (as-usual rules sig (when (:with-looks rules) (row-look row))))])))

(defn guarded-cost
  "How surprising the outcomes of rows that go together are after `known`, both {had outs}.
  What the agent had may make a difference, and how likely that is by now is told by what is
  known. If it always had the same there is nothing to ask, and it is the `run-cost`. Else that
  is much to ask, and most is asked again and again, so the state may have what was asked: `:priced`."
  (^double [state level known outs base]
   (guarded-cost state level known outs base nil nil))
  (^double [state {:keys [of-sense] :as level} known outs base row lid]
   (if-not of-sense
     (plain-guarded-cost state level known outs base)
     (let [has-known? (boolean (seq known))
           has-outs? (boolean (seq outs))]
       (cond
         (not has-outs?) 0.0
         (and (not has-known?) (== 1 (count outs))
              (let [e (first outs)
                    came (val e)]
                (and (== 1 (count came)) (== 1 (long (val (first came)))))))
         (let [e (first outs)]
           (once-told state of-sense (key e) (key (first (val e))) base))
         :else
         (let [sense (nth of-sense 0)
               w-place (place-share (nth of-sense 1) (has-preds? state sense))
               log-wp (Math/log w-place)
               log-wi (Math/log (- 1.0 w-place))
               pc (when (and row (some? lid) (of-place? row)) (:pgc-cache state))
               c-indep-outs (indep-cost state of-sense outs)]
           (if-not has-known?
             (let [c-place (if (and pc (> (count outs) 1))
                             (let [pk [::p0-raw lid (rules-key (:rules state)) (pgc-bkey state row) row outs]]
                               (if-let [c (get @pc pk)]
                                 (double c)
                                 (let [place-outs (before-now outs)
                                       c (plain-guarded-cost state level nil place-outs base)]
                                   (vswap! pc assoc pk c)
                                   c)))
                             (plain-guarded-cost state level nil (before-now outs) base))]
               (neg-lse-2 (- log-wp c-place)
                          (- log-wi c-indep-outs)))
             (let [[^double c-place-k ^double c-place-all]
                   (if pc
                     (let [rkey (rules-key (:rules state))
                           bk (pgc-bkey state row)
                           kk [::pk lid rkey bk row known]
                           [place-known ^double ck]
                           (or (get @pc kk)
                               (let [pk-m (before-now known)
                                     v [pk-m (plain-guarded-cost state level nil pk-m base)]]
                                 (vswap! pc assoc kk v)
                                 v))
                           place-outs (before-now outs)
                           ak [::pa lid rkey bk row place-known place-outs]
                           ca (double
                                (or (get @pc ak)
                                    (let [place-all (merge-with (partial merge-with +) place-known place-outs)
                                          c (plain-guarded-cost state level nil place-all base)]
                                      (vswap! pc assoc ak c)
                                      c)))]
                       [ck ca])
                     (let [place-known (before-now known)
                           place-all (merge-with (partial merge-with +) place-known (before-now outs))]
                       [(plain-guarded-cost state level nil place-known base)
                        (plain-guarded-cost state level nil place-all base)]))
                   c-indep-k (indep-cost state of-sense known)
                   c-known (neg-lse-2 (- log-wp c-place-k) (- log-wi c-indep-k))
                   c-all (neg-lse-2 (- log-wp c-place-all) (- log-wi (+ c-indep-k c-indep-outs)))]
               (- c-all c-known)))))))))

(defn- spp-place-entry
  "Caches `[place-base c-place-base c-place-known place-cache]` in `:pgc-cache` keyed only by
  place-model dependencies (independent of `[::any]` / `[::by]` counts)."
  [state level level' k known was base-m base need-known?]
  (let [pc (:pgc-cache state)
        lid (when pc (l1-level-id state level))
        ck (when lid [::spp-pl lid (rules-key (:rules state)) (pgc-bkey state k) k known was need-known?])]
    (or (when ck (get @pc ck))
        (let [place-base (when base-m (before-now base-m))
              c-place-base (if base-m (plain-guarded-cost state level' nil place-base base) 0.0)
              c-place-known (if (and need-known? (seq known))
                              (if (seq was)
                                (plain-guarded-cost state level' nil (before-now known) base)
                                c-place-base)
                              0.0)
              v [place-base c-place-base c-place-known (volatile! {})]]
          (when ck (vswap! pc assoc ck v))
          v))))

(defn sense-part-prep-total
  "Precomputes look-independent base state for incremental `of-place?` `guarded-cost` evaluation
  on `k` with optional `known` and `was` (`{had outs}` or nil) and outcome-prior `base`.
  Returns `[c-was-total eval-now-total]` where `(eval-now-total u-now h pout)` equals
  `(guarded-cost (assoc state :usual u-now) (as-sure level k) known (add-1 was h pout) base)`."
  ([state level k known was]
   (sense-part-prep-total state level k known was #(anywhere state k %)))
  ([state level k known was base]
   (let [lvl (as-sure level k)
         of-sense (:of-sense lvl)
         level' (dissoc lvl :of-sense)
         sense (first of-sense)
         w-place (place-share (second of-sense) (has-preds? state sense))
         log-wp (Math/log w-place)
         log-wi (Math/log (- 1.0 w-place))
         n (inc (double (senses/how-many state sense)))
         has-known? (boolean (seq known))
         has-was? (boolean (seq was))
         base-m (cond (and has-known? has-was?) (merge-with (partial merge-with +) known was)
                      has-known? known
                      :else was)
         [place-base ^double c-place-base ^double c-place-known place-cache]
         (spp-place-entry state level level' k known was base-m base has-known?)
         c-indep-base (if base-m (indep-cost state of-sense base-m) 0.0)
         c-base (if base-m
                  (neg-lse-2 (- log-wp c-place-base) (- log-wi c-indep-base))
                  0.0)
         c-known (cond (not has-known?) 0.0
                       (not has-was?) c-base
                       :else (neg-lse-2 (- log-wp c-place-known)
                                        (- log-wi (indep-cost state of-sense known))))
         c-was-total (if has-was? (- c-base c-known) 0.0)
         gb (second of-sense)
         by-sharp (nth of-sense 2)]
     [c-was-total
      (fn ^double [u-now h pout]
        (if (and (not has-known?) (not has-was?))
          (once-told (assoc state :usual u-now) of-sense h pout base)
          (let [h-plain (strip-now-keys h)
                pout-place (if (senses/same? pout) :other pout)
                pk [h-plain pout-place]
                c-place-now (double
                              (or (get @place-cache pk)
                                  (let [old-o (get place-base h-plain)
                                        p-now (assoc (or place-base {}) h-plain (assoc (or old-o {}) pout-place (inc (long (get old-o pout-place 0)))))
                                        c (plain-guarded-cost state level' nil p-now base)]
                                    (vswap! place-cache assoc pk c)
                                    c)))
                c-indep-now (- c-indep-base (Math/log (indep-prob-cached state u-now sense gb by-sharp n h (senses/real-look pout))))]
            (- (neg-lse-2 (- log-wp c-place-now) (- log-wi c-indep-now)) c-known))))])))

(defn sense-part-prep-direct
  "Precomputes look-independent base state for an `of-place?` row `k`, returning
  `(fn ^double [h-plain pout ^double p-indep])` that takes pre-stripped `h-plain` and
  precomputed `p-indep` directly without allocating `h` maps."
  ([state level k known was]
   (sense-part-prep-direct state level k known was #(anywhere state k %)))
  ([state level k known was base]
   (let [lvl (as-sure level k)
         of-sense (:of-sense lvl)
         level' (dissoc lvl :of-sense)
         sense (first of-sense)
         w-place (place-share (second of-sense) (has-preds? state sense))
         log-wp (Math/log w-place)
         log-wi (Math/log (- 1.0 w-place))
         has-known? (boolean (seq known))
         has-was? (boolean (seq was))
         base-m (cond (and has-known? has-was?) (merge-with (partial merge-with +) known was)
                      has-known? known
                      :else was)
         [place-base ^double c-place-base _ place-cache]
         (spp-place-entry state level level' k known was base-m base false)
         c-indep-base (if base-m (indep-cost state of-sense base-m) 0.0)
         c-base (if base-m
                  (neg-lse-2 (- log-wp c-place-base) (- log-wi c-indep-base))
                  0.0)]
     (fn ^double [h-plain pout ^double p-indep]
       (if-not base-m
         (let [p-place (double (base (if (senses/same? pout) :other pout)))]
           (- (Math/log (+ (* w-place p-place) (* (- 1.0 w-place) p-indep)))))
         (let [pout-place (if (senses/same? pout) :other pout)
               pk [h-plain pout-place]
               c-place-now (double
                             (or (get @place-cache pk)
                                 (let [old-o (get place-base h-plain)
                                       p-now (assoc (or place-base {}) h-plain (assoc (or old-o {}) pout-place (inc (long (get old-o pout-place 0)))))
                                       c (plain-guarded-cost state level' nil p-now base)]
                                   (vswap! place-cache assoc pk c)
                                   c)))
               c-indep-now (- c-indep-base (Math/log p-indep))]
           (- (neg-lse-2 (- log-wp c-place-now) (- log-wi c-indep-now)) c-base)))))))

(defn sense-part-prep
  "Precomputes look-independent base state for incremental `of-place?` `guarded-cost` deltas
  on `k` with optional `known` and `was` (`{had outs}`), separating `before-now` place cost
  (cached by `[h-plain pout-place]`) from O(1) additive `indep-cost` updates."
  ([state level k was]
   (sense-part-prep state level k nil was #(anywhere state k %)))
  ([state level k known was]
   (sense-part-prep state level k known was #(anywhere state k %)))
  ([{:keys [usual] :as state} level k known was base]
   (let [lvl (as-sure level k)
         of-sense (:of-sense lvl)
         level' (dissoc lvl :of-sense)
         sense (first of-sense)
         gb (second of-sense)
         by-sharp (nth of-sense 2)
         w-place (place-share gb (has-preds? state sense))
         log-wp (Math/log w-place)
         log-wi (Math/log (- 1.0 w-place))
         n (inc (double (senses/how-many state sense)))
         has-known? (boolean (seq known))
         has-was? (boolean (seq was))
         base-m (cond (and has-known? has-was?) (merge-with (partial merge-with +) known was)
                      has-known? known
                      :else was)
         [place-base ^double c-place-base _ place-cache]
         (spp-place-entry state level level' k known was base-m base false)
         c-indep-base (if base-m (indep-cost state of-sense base-m) 0.0)
         c-base (if base-m
                  (neg-lse-2 (- log-wp c-place-base) (- log-wi c-indep-base))
                  0.0)]
     (fn ^double [h pout]
       (if-not base-m
         (once-told state of-sense h pout base)
         (let [h-plain (strip-now-keys h)
               pout-place (if (senses/same? pout) :other pout)
               pk [h-plain pout-place]
               c-place-now (double
                             (or (get @place-cache pk)
                                 (let [old-o (get place-base h-plain)
                                       p-now (assoc (or place-base {}) h-plain (assoc (or old-o {}) pout-place (inc (long (get old-o pout-place 0)))))
                                       c (plain-guarded-cost state level' nil p-now base)]
                                   (vswap! place-cache assoc pk c)
                                   c)))
               c-indep-now (- c-indep-base (Math/log (indep-prob-cached state usual sense gb by-sharp n h (senses/real-look pout))))]
           (- (neg-lse-2 (- log-wp c-place-now) (- log-wi c-indep-now)) c-base)))))))

(defn- minus-counts [table sub]
  (reduce-kv (fn [t k n] (let [left (- (long (get t k 0)) (long n))] (if (pos? left) (assoc t k left) (dissoc t k)))) table sub))

(defn- learn-sharpness
  "Posterior over `doubts` sharpness for each active `[sense other]` conditional table in `usual`."
  [state usual]
  (let [preds-cache (volatile! {})
        pred-set (fn [sense]
                   (or (get @preds-cache sense)
                       (let [s (set (preds-of state sense))]
                         (vswap! preds-cache assoc sense s)
                         s)))
        by-pair (reduce-kv (fn [m k came]
                             (if (and (vector? k) (= ::by (first k))
                                      (contains? (pred-set (nth k 1)) (nth k 2)))
                               (update m [(nth k 1) (nth k 2)] (fnil conj []) came)
                               m))
                           {} usual)
        priced (:priced state)]
    (into {} (for [[[sense other] tables] by-pair
                   :let [u (/ 1.0 (inc (double (senses/how-many state sense))))
                         base (constantly u)
                         evs (reduce (fn [acc came]
                                       (let [rs (if priced
                                                  (let [k [::ls came u]]
                                                    (or (get @priced k)
                                                        (let [r (runs-of doubts nil came base)]
                                                          (vswap! priced assoc k r)
                                                          r)))
                                                  (runs-of doubts nil came base))]
                                         (mapv + acc rs)))
                                     (vec (repeat (count doubts) 0.0)) tables)]]
               [[sense other] (fe/belief evs)]))))

(defonce ^:private order-place-cache (atom {}))

(defn- place-order-contrib
  "Per-place `[vo pm pc ms-local]` stats for `order-place-senses`, cached by `[senses rows]`."
  [senses rows]
  (let [ck [senses rows]]
    (or (get @order-place-cache ck)
        (let [ns (count senses)
              [vo pm pc ms]
              (reduce-kv
                (fn [acc [look signal] outs]
                  (if (= ::left signal)
                    acc
                    (let [base-ctx (if (or (nil? signal) (= ::first signal)) :at nil)
                          lm? (map? look)]
                      (reduce-kv
                        (fn [[vo pm pc ms :as a] out n]
                          (if-not (map? out)
                            a
                            (let [present (loop [i 0 p []]
                                            (if (= i ns)
                                              p
                                              (let [s (nth senses i)]
                                                (recur (inc i) (if (contains? out s) (conj p s) p)))))
                                  np (count present)
                                  n (long n)
                                  vo (loop [i 0 m vo]
                                       (if (= i np) m
                                           (let [s (nth present i)]
                                             (recur (inc i) (update m s (fnil conj #{}) (senses/real-look (get out s)))))))
                                  ms (loop [i 0 m ms]
                                       (if (= i np) m
                                           (let [s (nth present i)
                                                 v (senses/real-look (get out s))
                                                 ctx (or base-ctx [(when lm? (get look s)) signal])
                                                 [tot marg by-ctx] (get m s [0 {} {}])]
                                             (recur (inc i)
                                                    (assoc m s [(+ (long tot) n)
                                                                (update marg v (fnil + 0) n)
                                                                (update-in by-ctx [ctx v] (fnil + 0) n)])))))
                                  [pm pc] (loop [i 0 pm pm pc pc]
                                            (if (= i np)
                                              [pm pc]
                                              (let [s1 (nth present i)
                                                    v1 (senses/real-look (get out s1))
                                                    [pm pc] (loop [j 0 pm pm pc pc]
                                                              (if (= j np)
                                                                [pm pc]
                                                                (if (= i j)
                                                                  (recur (inc j) pm pc)
                                                                  (let [s2 (nth present j)]
                                                                    (recur (inc j)
                                                                           (update-in pm [s1 s2 v1 (senses/real-look (get out s2))] (fnil + 0) n)
                                                                           (update-in pc [s1 s2] (fnil + 0) n))))))]
                                                (recur (inc i) pm pc))))]
                              [vo pm pc ms])))
                        acc outs))))
                [{} {} {} {}] rows)
              ms-v (reduce-kv (fn [m s [tot marg by-ctx]]
                                (assoc m s [tot marg (mapv val (sort-by (comp str key) by-ctx))]))
                              {} ms)
              res [vo pm pc ms-v]]
          (swap! order-place-cache (fn [m] (assoc (if (> (count m) 512) {} m) ck res)))
          res))))

(defn- sense-mi-from-vecs
  "Normalized smoothed mutual information I_0.5(sense; place/row) / H_0.5(sense) from `[tot marg ctx-vecs]`."
  ^double [[tot marg ctx-vecs]]
  (if (<= (long tot) 1)
    0.0
    (let [tot (double tot)
          k (double (max 1 (count marg)))
          alpha 0.5
          ak (* alpha k)
          ll-marg (reduce-kv (fn [^double sum _ c]
                               (let [cd (double c)]
                                 (+ sum (* cd (Math/log (/ (+ cd alpha) (+ tot ak)))))))
                             0.0 marg)
          ll-cond (reduce (fn [^double sum vc]
                            (let [ctot (double (reduce-kv (fn [^long s _ c] (+ s (long c))) 0 vc))]
                              (reduce-kv (fn [^double s2 _ c]
                                           (let [cd (double c)]
                                             (+ s2 (* cd (Math/log (/ (+ cd alpha) (+ ctot ak)))))))
                                         sum vc)))
                          0.0 ctx-vecs)
          h-marg (max 0.0 (/ (- ll-marg) tot))
          mi (max 0.0 (/ (- ll-cond ll-marg) tot))]
      (if (> h-marg 1.0e-6) (/ mi h-marg) 0.0))))

(defn- merge-order-contrib
  "Merges a single `[vo1 pm1 pc1 ms1]` contribution into `[vo pm pc ms]`."
  [[vo pm pc ms] [vo1 pm1 pc1 ms1]]
  [(reduce-kv (fn [m s vs] (assoc m s (into (get m s #{}) vs))) vo vo1)
   (reduce-kv (fn [m s1 sub1]
                (assoc m s1
                       (reduce-kv (fn [m2 s2 sub2]
                                    (assoc m2 s2
                                           (reduce-kv (fn [m3 v1 sub3]
                                                        (assoc m3 v1 (merge-with + (get m3 v1 {}) sub3)))
                                                      (get m2 s2 {}) sub2)))
                                  (get m s1 {}) sub1)))
              pm pm1)
   (reduce-kv (fn [m s1 sub]
                (assoc m s1 (reduce-kv (fn [m2 s2 c] (assoc m2 s2 (+ (long (get m2 s2 0)) (long c))))
                                       (get m s1 {}) sub)))
              pc pc1)
   (reduce-kv (fn [m s [t1 mg1 cv1]]
                (if-let [[t0 mg0 cv0] (get m s)]
                  (assoc m s [(+ (long t0) (long t1)) (merge-with + mg0 mg1) (into cv0 cv1)])
                  (assoc m s [t1 mg1 cv1])))
              ms ms1)])

(defn- order-place-senses
  "Canonical order of place senses: starts alphabetical and promotes `a` before `b` only when
  `a` is place-informative while `b` is noisy (by normalized `sense-mi`), or `a` strictly and
  deterministically refines `b` with zero collisions and sufficient repeated evidence."
  ([state groups] (order-place-senses state groups nil))
  ([state groups ord-meta]
   (let [senses (vec (sort-by str (remove (or (:its-own state) #{}) (keys (:senses state)))))]
     (if (<= (count senses) 1)
       []
       (let [[vals-of pair-map pair-cnt mi-stats]
             (if ord-meta
               (let [[all-entries ord-cache-atom filed-map] ord-meta
                     dirty-filed (into #{} (keep (fn [[place _ _ _ unch?]]
                                                   (when (and (not unch?) (contains? filed-map place)) place)))
                                       all-entries)
                     ok [senses dirty-filed]
                     base (or (get @ord-cache-atom ok)
                              (let [b (reduce (fn [acc [_ _ _ rows unch?]]
                                                (if unch?
                                                  (merge-order-contrib acc (place-order-contrib senses rows))
                                                  acc))
                                              [{} {} {} {}] all-entries)]
                                (swap! ord-cache-atom (fn [m] (assoc (if (>= (count m) 64) {} m) ok b)))
                                b))]
                 (reduce (fn [acc [_ _ _ rows unch?]]
                           (if unch?
                             acc
                             (merge-order-contrib acc (place-order-contrib senses rows))))
                         base all-entries))
               (reduce (fn [acc [_ _ rows]]
                         (merge-order-contrib acc (place-order-contrib senses rows)))
                       [{} {} {} {}] groups))
             mi (into {} (map (fn [s] [s (sense-mi-from-vecs (get mi-stats s [0 {} []]))])) senses)
             max-mi (double (reduce max 0.0 (vals mi)))
             refines? (fn [a b]
                        (let [ca (count (get vals-of a))
                              cb (count (get vals-of b))
                              mab (get-in pair-map [a b])
                              cnt (long (get-in pair-cnt [a b] 0))]
                          (and (> ca cb) (seq mab)
                               (every? #(= 1 (count %)) (vals mab))
                               (or (>= ca 6)
                                   (and (>= ca 4)
                                        (>= cnt (* 7 ca))
                                        (every? #(>= (long (val (first %))) 5) (vals mab)))))))
             cleaner? (fn [a b]
                        (and (> max-mi 0.35)
                             (>= (double (mi a)) (* 0.5 max-mi))
                             (< (double (mi b)) (* 0.5 max-mi))))
             before? (fn [a b]
                       (or (cleaner? a b)
                           (and (not (cleaner? b a)) (refines? a b) (not (refines? b a)))))]
         (loop [rem senses out []]
           (if (empty? rem)
             out
             (let [ready (first (filter (fn [b] (not-any? #(before? % b) rem)) rem))
                   pick (or ready (first rem))]
               (recur (filterv #(not= % pick) rem) (conj out pick))))))))))

(defn going-by
  "The memory with how much each sense of a place goes by the place (`nil`), by chance (`:any`),
  or by earlier senses (`other`), `:goes-by` {sense {way p}}, `:by-sharp` {[sense other] ws},
  and `:sense-order` ordering refining or cleaner place senses before coarser or noisier ones.
  Uses true leave-one-place-out counts so unique looks never overfit."
  ([state level groups] (going-by state level groups nil))
  ([{:keys [usual] :as state} level groups place-meta]
   (let [ord-meta (when place-meta
                    [(nth place-meta 0) (nth place-meta 2) (nth place-meta 3)])
         place-ord (if (senses/several? state) (order-place-senses state groups ord-meta) [])
         state (assoc-in state [:memory :sense-order] place-ord)
         by-sharp (learn-sharpness state usual)
         level (assoc level :sense-order place-ord :by-sharp by-sharp)
         pre-togs (when place-meta
                    (let [[all-entries filed-tog-atom _ filed-map tog-out] place-meta
                          sev? (senses/several? state)
                          has-ties? (boolean (seq (:ties state)))
                          tk [sev? place-ord has-ties?]
                          ft-map (or (get @filed-tog-atom tk)
                                     (let [m (reduce-kv (fn [acc place rows]
                                                          (assoc acc place (together state rows)))
                                                        {} filed-map)]
                                       (swap! filed-tog-atom (fn [cm] (assoc (if (>= (count cm) 8) {} cm) tk m)))
                                       m))
                          togs (mapv (fn [[place _ _ rows unch?]]
                                       (if unch? (get ft-map place) (together state rows)))
                                     all-entries)]
                      (when tog-out (vreset! tog-out togs))
                      togs))
         gb-bs-atom (when (and place-meta (>= (count place-meta) 6)) (nth place-meta 5))
         gb-bs-key (when gb-bs-atom [(senses/several? state) place-ord (boolean (seq (:ties state))) (:its-own state)])
         gb-bs-map (when gb-bs-atom
                     (or (get @gb-bs-atom gb-bs-key)
                         (let [all-entries (nth place-meta 0)
                               m (reduce-kv
                                   (fn [acc idx [place _ _ _ unch?]]
                                     (if-not unch?
                                       acc
                                       (let [tog (nth pre-togs idx)
                                             bs (group-by #(nth (ffirst %) 1)
                                                          (filter (fn [[row]] (or (of-place? row) (and (of-agent? row) (seq (preds-of state (nth (first row) 1))))))
                                                                  tog))]
                                         (assoc acc place bs))))
                                   {} all-entries)]
                           (swap! gb-bs-atom (fn [cm] (assoc (if (>= (count cm) 8) {} cm) gb-bs-key m)))
                           m)))
         all-entries-v (when place-meta (nth place-meta 0))
         lc-map (or (:known-looks state)
                    (update-vals (:senses state) (comp count :looks)))
         sense-meta (volatile! {})
         get-sense-meta (fn [sense]
                          (or (get @sense-meta sense)
                              (let [preds (preds-of state sense)
                                    np (count preds)
                                    m-cols (inc np)
                                    n (inc (double (senses/how-many state sense)))
                                    inv-n (/ 1.0 n)
                                    place-sense? (not (contains? (:its-own state) sense))
                                    pred-idx (when (and place-sense? (pos? np)) (zipmap preds (range np)))
                                    ws-arr (when (and place-sense? (pos? np))
                                             (let [a (double-array (* 4 np))]
                                               (dotimes [j np]
                                                 (let [ws (if by-sharp (get by-sharp [sense (nth preds j)] unsure) unsure)
                                                       off (* 4 j)]
                                                   (aset a off (double (nth ws 0)))
                                                   (aset a (+ off 1) (double (nth ws 1)))
                                                   (aset a (+ off 2) (double (nth ws 2)))
                                                   (aset a (+ off 3) (double (nth ws 3)))))
                                               a))
                                    info [preds np m-cols n inv-n place-sense? pred-idx ws-arr]]
                                (vswap! sense-meta assoc sense info)
                                info)))
         rows (for [[idx [rules to rows]] (map-indexed vector groups)
                    :let [st (assoc state :rules rules)
                          by-sense (or (when gb-bs-map
                                         (let [e (nth all-entries-v idx)]
                                           (when (nth e 4) (get gb-bs-map (nth e 0)))))
                                       (let [tog (if pre-togs (nth pre-togs idx) (together st rows))]
                                         (group-by #(nth (ffirst %) 1)
                                                   (filter (fn [[row]] (or (of-place? row) (and (of-agent? row) (seq (preds-of state (nth (first row) 1))))))
                                                           tog))))]
                    [sense place-rows] by-sense
                    :let [[preds np m-cols n inv-n place-sense? pred-idx ws-arr] (get-sense-meta sense)
                          [c-place obs-data]
                          (if place-sense?
                            (let [[any-sub by-sub prepped-rows ^long total-obs]
                                  (let [priced (:priced state)
                                        gk (when priced [::gb-pl place-rows preds])]
                                    (or (when gk (get @priced gk))
                                        (let [ordered (sort-by (fn [[row]] (cond (= ::first (second row)) 0 (nil? (second row)) 1 :else 2)) place-rows)
                                              [asub bsub]
                                             (reduce (fn [[asub bsub] [row came]]
                                                       (let [s (second row)
                                                             all? (or (nil? s) (= ::first s))
                                                             all-outs (in-one came (keys came))
                                                             asub' (reduce-kv (fn [m o c] (assoc m o (+ (long (get m o 0)) (if all? (long c) 1)))) asub all-outs)
                                                             bsub' (if (zero? np)
                                                                     bsub
                                                                     (let [raw-by (reduce-kv (fn [m had outs]
                                                                                               (reduce-kv (fn [m as told]
                                                                                                            (if (now? as)
                                                                                                              (let [bk [(peek as) told]]
                                                                                                                (assoc m bk (merge-with + (get m bk {}) outs)))
                                                                                                              m))
                                                                                                          m had))
                                                                                             {} came)]
                                                                       (reduce-kv (fn [m bk outs]
                                                                                    (assoc m bk (reduce-kv (fn [mm o c] (assoc mm o (+ (long (get mm o 0)) (if all? (long c) 1))))
                                                                                                           (get m bk {}) outs)))
                                                                                  bsub raw-by)))]
                                                         [asub' bsub']))
                                                     [{} {}] place-rows)
                                             [prows ^long tobs]
                                             (reduce (fn [[v ^long tot] [row came]]
                                                       (let [bn (before-now came)
                                                             entries (persistent!
                                                                       (reduce-kv (fn [ev had outs]
                                                                                    (let [avail (when (pos? np)
                                                                                                  (reduce-kv (fn [av as told]
                                                                                                               (if (now? as)
                                                                                                                 (let [other (peek as)]
                                                                                                                   (if-let [j (get pred-idx other)]
                                                                                                                     (conj av [j [other told]])
                                                                                                                     av))
                                                                                                                 av))
                                                                                                             [] had))]
                                                                                      (conj! ev [avail outs])))
                                                                                  (transient []) came))
                                                             rtot (long (reduce-kv (fn [^long s _ outs]
                                                                                     (reduce-kv (fn [^long s2 _ tm] (+ s2 (long tm))) s outs))
                                                                                   0 came))]
                                                         [(conj v [row came bn entries]) (+ tot rtot)]))
                                                     [[] 0] ordered)
                                             res [asub bsub prows tobs]]
                                         (when gk (vswap! priced assoc gk res))
                                         res)))
                                 any-m0 (minus-counts (get usual [::any sense] {}) any-sub)
                                 any-t0 (long (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 any-m0))
                                 [by-m0 by-t0]
                                 (if (zero? np)
                                   [{} {}]
                                   (reduce-kv (fn [[bm bt] [other told :as bk] sub]
                                                (let [m (minus-counts (get usual [::by sense other told] {}) sub)
                                                      t (long (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 m))]
                                                  [(assoc bm bk m) (assoc bt bk t)]))
                                              [{} {}] by-sub))
                                 p-buf (when (pos? np) (double-array (* total-obs m-cols)))
                                 js (when (pos? np) (long-array np))
                                 bc0s (when (pos? np) (long-array np))
                                 bt0s (when (pos? np) (long-array np))
                                 pos-box (when (pos? np) (long-array 1))
                                 [cp ci-zero]
                                 (reduce
                                   (fn [[cp ^double ci-z any-m ^long any-t by-m by-t] [row _ bn entries]]
                                     (let [level-k (dissoc (as-sure level row) :of-sense)
                                           s (second row)
                                           first-s? (= ::first s)
                                           multi-bn? (boolean (next bn))
                                           asked-st (when multi-bn? (:asked state))
                                           c-row (if (and first-s? (:priced state))
                                                   (let [ck (if multi-bn?
                                                              [::gb-cr (:doubts level-k) (:guarded level-k) bn inv-n lc-map asked-st]
                                                              [::gb-cr (:doubts level-k) (:guarded level-k) bn inv-n])]
                                                     (or (get @(:priced state) ck)
                                                         (let [c (plain-guarded-cost st level-k nil bn (constantly inv-n))]
                                                           (vswap! (:priced state) assoc ck c)
                                                           c)))
                                                   (if first-s?
                                                     (plain-guarded-cost st level-k nil bn (constantly inv-n))
                                                     (let [look-r (first row)
                                                           was-l (nth look-r 2 nil)]
                                                       (if (nil? was-l)
                                                         (if (:priced state)
                                                           (let [ck (if multi-bn?
                                                                      [::gb-cr (:doubts level-k) (:guarded level-k) bn inv-n lc-map asked-st]
                                                                      [::gb-cr (:doubts level-k) (:guarded level-k) bn inv-n])]
                                                             (or (get @(:priced state) ck)
                                                                 (let [c (plain-guarded-cost st level-k nil bn (constantly inv-n))]
                                                                   (vswap! (:priced state) assoc ck c)
                                                                   c)))
                                                           (plain-guarded-cost st level-k nil bn (constantly inv-n)))
                                                         (let [looks-d (double (senses/how-many st sense))
                                                               u-sig (get usual (as-usual rules s (when (:with-looks rules) (row-look row))))
                                                               sm (double (long (if u-sig (get u-sig :same 0) 0)))
                                                               ot (double (long (if u-sig (get u-sig :other 0) 0)))
                                                               open (if (or (nil? s) (from? s)) 0.5 (/ 1.0 3.0))
                                                               any (/ (+ ot open) (+ sm ot (* 2.0 open)))
                                                               kinds (get usual [sense s])
                                                               changed (/ (+ (double (long (if kinds (get kinds :other 0) 0))) any) (+ (total kinds) 1.0))
                                                               p-s (- 1.0 changed)
                                                               p-o (/ changed (max 1.0 looks-d))]
                                                           (if (:priced state)
                                                             (let [ck (if multi-bn?
                                                                        [::gb-cr (:doubts level-k) (:guarded level-k) bn was-l p-s p-o lc-map asked-st]
                                                                        [::gb-cr (:doubts level-k) (:guarded level-k) bn was-l p-s p-o])]
                                                               (or (get @(:priced state) ck)
                                                                   (let [c (plain-guarded-cost st level-k nil bn (fn ^double [o] (if (= was-l o) p-s p-o)))]
                                                                     (vswap! (:priced state) assoc ck c)
                                                                     c)))
                                                             (plain-guarded-cost st level-k nil bn (fn ^double [o] (if (= was-l o) p-s p-o)))))))))
                                           all? (or (nil? s) (= ::first s))
                                           [^double ci-z' cur-any cur-at cur-by cur-bt]
                                           (reduce
                                             (fn [acc [avail outs]]
                                               (let [na (if avail (count avail) 0)]
                                                 (reduce-kv
                                                   (fn [[^double cz ca ^long cat cb cbt] out times]
                                                     (let [tm (long times)
                                                           ac0 (long (get ca out 0))]
                                                       (if (zero? np)
                                                         (let [ci' (loop [t 0 acc-ci cz]
                                                                     (if (== t tm)
                                                                       acc-ci
                                                                       (let [tot (+ cat t)
                                                                             p-any (if (zero? tot) inv-n (/ (+ (double (+ ac0 t)) inv-n) (double (inc tot))))]
                                                                         (recur (inc t) (- acc-ci (Math/log (if (> p-any 1.0e-300) p-any 1.0e-300)))))))]
                                                           [ci' (assoc ca out (+ ac0 tm)) (+ cat tm) cb cbt])
                                                         (let [base-pos (aget ^longs pos-box 0)
                                                               _ (dotimes [k na]
                                                                   (let [[j bk] (nth avail k)]
                                                                     (aset ^longs js k (long j))
                                                                     (aset ^longs bc0s k (long (get (get cb bk) out 0)))
                                                                     (aset ^longs bt0s k (long (get cbt bk 0)))))
                                                               _ (dotimes [t tm]
                                                                   (let [off (+ base-pos (* t m-cols))
                                                                         tot (+ cat t)
                                                                         p-any (if (zero? tot) inv-n (/ (+ (double (+ ac0 t)) inv-n) (double (inc tot))))]
                                                                     (dotimes [j np] (aset ^doubles p-buf (+ off j) -1.0))
                                                                     (aset ^doubles p-buf (+ off np) p-any)
                                                                     (dotimes [k na]
                                                                       (let [j (aget ^longs js k)
                                                                             bt (+ (aget ^longs bt0s k) t)
                                                                             p-by (if (zero? bt)
                                                                                    inv-n
                                                                                    (let [hd (double (+ (aget ^longs bc0s k) t))
                                                                                          td (double bt)
                                                                                          wo (* 4 j)]
                                                                                      (+ (* (aget ws-arr wo) (/ (+ hd (* 0.001 inv-n)) (+ td 0.001)))
                                                                                         (* (aget ws-arr (+ wo 1)) (/ (+ hd (* 0.01 inv-n)) (+ td 0.01)))
                                                                                         (* (aget ws-arr (+ wo 2)) (/ (+ hd (* 0.1 inv-n)) (+ td 0.1)))
                                                                                         (* (aget ws-arr (+ wo 3)) (/ (+ hd inv-n) (+ td 1.0))))))]
                                                                         (aset ^doubles p-buf (+ off j) p-by)))))
                                                               _ (aset ^longs pos-box 0 (+ base-pos (* tm m-cols)))
                                                               [cb' cbt'] (loop [k 0 cb cb cbt cbt]
                                                                            (if (== k na)
                                                                              [cb cbt]
                                                                              (let [[_ bk] (nth avail k)
                                                                                    prev (get cb bk)]
                                                                                (recur (inc k)
                                                                                       (assoc cb bk (assoc prev out (+ (aget ^longs bc0s k) tm)))
                                                                                       (assoc cbt bk (+ (aget ^longs bt0s k) tm))))))]
                                                           [cz (assoc ca out (+ ac0 tm)) (+ cat tm) cb' cbt']))))
                                                   acc outs)))
                                             [ci-z any-m any-t by-m by-t] entries)
                                           [any-m' any-t' by-m' by-t']
                                           (if all?
                                             [cur-any cur-at cur-by cur-bt]
                                             (reduce
                                               (fn [acc [avail outs]]
                                                 (reduce-kv
                                                   (fn [[am ^long at bm bt] out _]
                                                     (let [am' (assoc am out (inc (long (get am out 0))))
                                                           [bm' bt'] (if (seq avail)
                                                                       (reduce (fn [[bm bt] [_ bk]]
                                                                                 (let [prev (get bm bk)]
                                                                                   [(assoc bm bk (assoc prev out (inc (long (get prev out 0)))))
                                                                                    (assoc bt bk (inc (long (get bt bk 0))))]))
                                                                               [bm bt] avail)
                                                                       [bm bt])]
                                                       [am' (inc at) bm' bt']))
                                                   acc outs))
                                               [any-m any-t by-m by-t] entries))]
                                       [(+ (double cp) (double c-row)) ci-z' any-m' any-t' by-m' by-t']))
                                   [0.0 0.0 any-m0 any-t0 by-m0 by-t0]
                                   prepped-rows)]
                             [cp (if (zero? np) ci-zero [p-buf])])
                           (let [ordered (sort-by (fn [[row]] (cond (= ::first (second row)) 0 (nil? (second row)) 1 :else 2)) place-rows)
                                 usual-loo (reduce (fn [u [row came]]
                                                     (let [s (second row)
                                                           all? (or (nil? s) (= ::first s))
                                                           sub-of (fn [outs] (if all? outs (update-vals outs (constantly 1))))
                                                           all-outs (sub-of (in-one came (keys came)))
                                                           by-sub (reduce-kv (fn [m had outs]
                                                                               (reduce-kv (fn [m as told]
                                                                                            (if (now? as)
                                                                                              (update m [::by sense (peek as) told] #(merge-with + (or % {}) outs))
                                                                                              m))
                                                                                          m had))
                                                                             {} came)
                                                           u (reduce-kv (fn [u k outs] (update u k #(minus-counts (or % {}) (sub-of outs))))
                                                                        (update u [::any sense] #(minus-counts (or % {}) all-outs))
                                                                        by-sub)
                                                           was (nth (first row) 2)
                                                           ks (reduce-kv (fn [m out n] (update m (if (= was out) :same :other) (fnil + 0) n)) {} all-outs)]
                                                       (-> u
                                                           (update [sense was s] #(minus-counts (or % {}) all-outs))
                                                           (update [sense s] #(minus-counts (or % {}) ks)))))
                                                   usual place-rows)
                                 [cp obs _]
                                 (reduce
                                   (fn [[cp obs u-place] [row came]]
                                     (let [level-k (dissoc (as-sure level row) :of-sense)
                                           st-p (assoc st :usual u-place)
                                           c-row (plain-guarded-cost st-p level-k nil (before-now came) #(usually st-p to row %))
                                           s (second row)
                                           all? (or (nil? s) (= ::first s))
                                           [row-obs _]
                                           (reduce-kv
                                             (fn [acc had outs]
                                               (let [avail (into [] (comp (filter now?) (map peek)) (keys had))]
                                                 (reduce-kv
                                                   (fn [[o u] out times]
                                                     (let [tm (long times)
                                                           chunk (when (pos? np) (double-array (* tm m-cols)))]
                                                       (loop [t 0 o o u u]
                                                         (if (== t tm)
                                                           [(if (pos? np) (conj! o chunk) o) u]
                                                           (let [p-any (any-prob u sense n out)
                                                                 o' (if (zero? np)
                                                                      (- (double o) (Math/log (if (> p-any 1.0e-300) p-any 1.0e-300)))
                                                                      (let [off (* t m-cols)]
                                                                        (dotimes [j np] (aset chunk (+ off j) -1.0))
                                                                        (aset chunk (+ off np) p-any)
                                                                        (doseq [other avail]
                                                                          (let [j (long (.indexOf preds other))]
                                                                            (when (>= j 0)
                                                                              (aset chunk (+ off j) (by-prob u by-sharp sense other (get had [::now other]) n out)))))
                                                                        o))
                                                                 u' (reduce (fn [u other] (update-in u [[::by sense other (get had [::now other])] out] (fnil inc 0)))
                                                                            (update-in u [[::any sense] out] (fnil inc 0))
                                                                            avail)]
                                                             (recur (inc t) o' u'))))))
                                                   acc outs)))
                                             [obs u-place] came)
                                           u-next (reduce-kv
                                                    (fn [u had outs]
                                                      (let [avail (into [] (comp (filter now?) (map peek)) (keys had))]
                                                        (reduce-kv
                                                          (fn [u out times]
                                                            (let [add (if all? (long times) 1)
                                                                  u (reduce (fn [u other] (update-in u [[::by sense other (get had [::now other])] out] (fnil + 0) add))
                                                                            (update-in u [[::any sense] out] (fnil + 0) add)
                                                                            avail)
                                                                  was (nth (first row) 2)]
                                                              (-> u
                                                                  (update-in [[sense was s] out] (fnil + 0) add)
                                                                  (update-in [[sense s] (if (= was out) :same :other)] (fnil + 0) add))))
                                                          u outs)))
                                                    u-place came)]
                                       [(+ (double cp) (double c-row)) row-obs u-next]))
                                   [0.0 (if (zero? np) 0.0 (transient [])) usual-loo] ordered)]
                             [cp (if (zero? np) obs (persistent! obs))]))]]
               [sense preds c-place obs-data])]
    (assoc level :goes-by
           (into {} (for [[sense items] (group-by first rows)
                          :let [preds (vec (second (first items)))
                                np (count preds)
                                w-nil0 (if (zero? np) 0.85 0.5)
                                [w-ind c-indep-all]
                                (if (zero? np)
                                  [{:any 1.0}
                                   (double (reduce (fn [^double s item] (+ s (double (nth item 3)))) 0.0 items))]
                                  (let [m (inc np)
                                        total-len (long (reduce (fn [^long tot item]
                                                                  (reduce (fn [^long t ^doubles ch] (+ t (alength ch))) tot (nth item 3)))
                                                                0 items))
                                        n-obs (quot total-len m)
                                        w-arr (double-array m)
                                        prior-arr (double-array m)
                                        acc-arr (double-array m)
                                        w-p0 (/ 0.8 (double np))
                                        _ (do (aset w-arr np 0.2)
                                              (aset prior-arr np 0.02)
                                              (dotimes [j np]
                                                (aset w-arr j w-p0)
                                                (aset prior-arr j (* 0.1 w-p0))))
                                        p-mat (double-array total-len)
                                        t-arr (double-array n-obs)
                                        _ (dotimes [i n-obs] (aset t-arr i 1.0))
                                        _ (reduce (fn [^long pos item]
                                                    (reduce (fn [^long p ^doubles ch]
                                                              (let [cl (alength ch)]
                                                                (dotimes [k cl] (aset p-mat (+ p k) (aget ch k)))
                                                                (+ p cl)))
                                                            pos (nth item 3)))
                                                  0 items)
                                        ci (native ^:hold-gc [^long n-obs ^long np ^long m ^doubles w-arr ^doubles prior-arr ^doubles acc-arr ^doubles p-mat ^doubles t-arr]
                                             (dotimes [_ 20]
                                               (dotimes [j m] (aset acc-arr j (aget prior-arr j)))
                                               (dotimes [i n-obs]
                                                 (let [off (* i m)
                                                       tm (aget t-arr i)
                                                       wa (aget w-arr np)
                                                       pa (aget p-mat (+ off np))
                                                       num-any (* wa pa)
                                                       denom (loop [j 0 num-tot num-any]
                                                               (if (== j np)
                                                                 num-tot
                                                                 (let [pj (aget p-mat (+ off j))]
                                                                   (if (>= pj 0.0)
                                                                     (recur (inc j) (+ num-tot (* (aget w-arr j) pj)))
                                                                     (recur (inc j) num-tot)))))]
                                                   (aset acc-arr np (+ (aget acc-arr np) (* tm (/ num-any denom))))
                                                   (dotimes [k np]
                                                     (let [pk (aget p-mat (+ off k))]
                                                       (when (>= pk 0.0)
                                                         (aset acc-arr k (+ (aget acc-arr k) (* tm (/ (* (aget w-arr k) pk) denom)))))))))
                                               (let [tot (loop [j 0 s 0.0] (if (== j m) s (recur (inc j) (+ s (aget acc-arr j)))))]
                                                 (dotimes [j m] (aset w-arr j (/ (aget acc-arr j) tot)))))
                                             (loop [i 0 ci 0.0]
                                               (if (== i n-obs)
                                                 ci
                                                 (let [off (* i m)
                                                       tm (aget t-arr i)
                                                       wa (aget w-arr np)
                                                       pa (aget p-mat (+ off np))
                                                       s-ind (loop [j 0 si wa]
                                                               (if (== j np)
                                                                 si
                                                                 (if (>= (aget p-mat (+ off j)) 0.0)
                                                                   (recur (inc j) (+ si (aget w-arr j)))
                                                                   (recur (inc j) si))))
                                                       num-tot (loop [j 0 nt (* wa pa)]
                                                                 (if (== j np)
                                                                   nt
                                                                   (let [pj (aget p-mat (+ off j))]
                                                                     (if (>= pj 0.0)
                                                                       (recur (inc j) (+ nt (* (aget w-arr j) pj)))
                                                                       (recur (inc j) nt)))))
                                                       p-obs (/ num-tot s-ind)
                                                       p-clamped (if (> p-obs 1.0e-300) p-obs 1.0e-300)]
                                                   (recur (inc i) (- ci (* tm (Math/log p-clamped))))))))
                                        wm (loop [j 0 res {:any (aget w-arr np)}]
                                             (if (= j np)
                                               res
                                               (recur (inc j) (assoc res (nth preds j) (aget w-arr j)))))]
                                    [wm ci]))
                                c-place-all (double (reduce + 0.0 (map #(nth % 2) items)))
                                [w-place w-indep] (fe/belief [(- (Math/log w-nil0) c-place-all) (- (Math/log (- 1.0 w-nil0)) (double c-indep-all))])]]
                      [sense (assoc (update-vals w-ind #(* (double w-indep) (double %))) nil w-place)]))))))

(defn- by-place-itself
  "How much of what came of a row is told by the place, and not by another sense or by chance, by what is learned of that."
  [state {:keys [goes-by by-sharp]} [look :as row] came of-place]
  (if-not (or (of-place? row) (and (of-agent? row) (contains? goes-by (nth look 1)))) 1.0
          (let [sense (nth look 1)
                of-sense [sense (get goes-by sense) by-sharp]
                w-place (place-share (get goes-by sense) (has-preds? state sense))
                c-place (double (of-place))
                c-both (double (in-either-way state of-sense c-place came))]
            (Math/exp (- c-both (- c-place (Math/log w-place)))))))

(defn- all-cost-priced
  "Cached `all-cost` for nil `known` keyed by `[::ac outs open guarded doubts gmax lk]` in `:priced`."
  ^double [{:keys [priced] :as state} {:keys [guarded doubts] :as level} outs base]
  (if-not (next outs)
    (if (empty? outs) 0.0 (run-cost level nil (val (first outs)) base))
    (if-not priced
      (all-cost state level nil outs base (keys outs))
      (let [hads (keys outs)
            by (asked-by state hads)
            gmax (guards-at-most state (count by))
            lk (into {} (map (juxt identity (partial looks-known state))) by)
            open (open-for {} outs base)
            k [::ac outs open guarded doubts gmax lk]]
        (if-let [c (get @priced k)]
          (double c)
          (let [c (all-cost state level nil outs open hads)]
            (vswap! priced assoc k c)
            c))))))

(defn guarding
  "The memory with how often it makes a difference what the agent shows, by the rows of
  places, [[rules to rows] ..], `to` telling how likely a way leads to a place of a frame with
  those rules."
  ([state level groups] (guarding state level groups nil))
  ([state level groups pre-togs]
   (let [no-ties? (empty? (:ties state))
         not-alone? (not (alone? state))
         groups (for [[idx [rules to rows]] (map-indexed vector groups)
                      :let [st (assoc state :rules rules)
                            bh (if (and no-ties? not-alone?)
                                 (if pre-togs (nth pre-togs idx) (together st rows))
                                 (by-had (parted st rows)))]
                      [row by-had] bh
                      :when (next by-had)
                      :let [base #(usually st to row %)
                            sure-row (as-sure level row)]]
                  [sure-row by-had base (by-place-itself st level row by-had #(all-cost-priced st sure-row by-had base))])
         tells (mapv (fn [guarded] (- (double (reduce (fn [sum [sure-row by-had base much]] (+ (double sum) (* (double much) (all-cost-priced state (assoc sure-row :guarded guarded) by-had base)))) 0.0 groups)))) guards)]
     (assoc level :guarded (reduce + (map * guards (fe/belief tells)))))))

(defn told-apart
  "What was `known` to come of a signal and what came of it since, `outs`, both {had outs}, by
  each way in which it may depend on what the agent had, [[how-likely guard known outs] ..]. A
  guard is {sense #{look ..}}: each of these senses had one of these looks. Of those that hold
  for what the agent had one is right. Of what it never had when the signal came no guard tells."
  [state level known outs base]
  (letfn [(apart [cost by left hads]
            (if (alike? by left hads) [[1.0 {} hads]]
                (let [ways (each-way state level cost by left hads)]
                  (for [[odds [_ sense parts]] (map vector (fe/belief (map (comp - first) ways)) ways) part parts [p guard within] (if sense (apart cost (disj by sense) (dec (long left)) part) [[1.0 {} part]])]
                    [(* (double odds) (double p)) (if (= (count part) (count hads)) guard (assoc guard sense (into #{} (map #(get % sense)) part))) within]))))]
    ;; the same may be told apart in more than one order
    (for [hads [(distinct (concat (keys known) (keys outs)))] [[guard hads] ways] (group-by (fn [[_ guard hads]] [guard (set hads)]) (apart (in-part level known outs base hads) (asked-by state hads) (guards-at-most state (count (asked-by state hads))) hads))]
      [(double (reduce + (map first ways))) guard (in-one known hads) (in-one outs hads)])))

(defn- foretelling
  "What comes of a signal next, in parts that add up to that: [[guard out how-likely] ..], each
  that what came before comes again, if it depends on what this guard tells and that holds. What
  is missing to one is what never came. How likely a part is, is a delay."
  [state level known outs base]
  (for [[p guard known outs] (told-apart state level known outs base) :let [so-far (delay (run-cost level known outs base))] out (into (set (keys known)) (keys outs))]
    [guard out (delay (* (double p) (Math/exp (- (double @so-far) (run-cost level known (update outs out (fnil inc 0)) base)))))]))

(defn as-rule
  "That an outcome comes of a row, if what the agent had is as the guard asks, {sense #{look ..}},
  read as a rule: which signal it is, and that it changes something, {:signal :guard :effects},
  opens a way, with `:to`, the outcome, instead of effects, or brings something, with `:brings`, {what
  value}. Its `:guard` tells what has to be shown
  when the signal comes, {:shows {sense #{look ..}} :agent {sense #{look ..}}}, any of the looks by
  all of the senses, and `:there` what other places show. An effect takes what its `:target` shows
  from `:before` to `:after`, and what no effect tells of stays. nil if nothing changes."
  [state [look signal :as row] guard out]
  (when-not (= :same (kind row out))
    (let [[at sense was] (cond (of-agent? row) look (brings? row) [(first look)] :else [look]) before (senses/shown state at) {others true mine false} (update-vals (group-by (comp of-other? key) guard) (partial into {}))]
      (merge {:signal signal :guard (cond-> {:shows (update-vals before hash-set)} sense (assoc :agent {sense #{was}}) mine (update :agent merge mine) others (assoc :there others))}
             (cond (brings? row) {:brings {(peek look) (get-in state [:outcomes (peek look) :values out])}}
                   (gone? out) {:to out}
                   sense {:effects [{:target :agent :before #{[sense was]} :after #{[sense out]}}]}
                   :else (let [after (senses/shown state out) changed (filter #(not= (get before %) (get after %)) (keys before)) those (fn [shown] (into #{} (map #(vector % (get shown %))) changed))]
                           {:effects [{:target :current-place :before (those before) :after (those after)}]}))))))

(defn holds?
  "Whether a guard holds where a place and the agent show this, {sense look}, and other places
  what is `there`, {place {sense look}} or a function. `:unknown` if it asks for what is not told,
  unless what is told is against it already. If nil is one of the looks that it asks for it holds as well where
  that sense is known to have told nothing."
  [guard {:keys [at shows agent there]}]
  (let [all (concat (when (:at guard) [(if at (contains? (:at guard) at) :unknown)])
                    (for [[asked told] (list* [(:shows guard) shows] [(:agent guard) agent] (map (fn [[place asked]] [asked (when there (or (there place) {}))]) (:there guard))) [sense looks] asked :let [look (get told sense)]] (if (or look (and told (contains? looks nil))) (contains? looks look) :unknown)))]
    (cond (some false? all) false (some #{:unknown} all) :unknown :else true)))

(defn- by-doubt
  "How likely all that came of a row is, {had outs}, for each of the `doubts`, as logarithms. What the
  agent had may have made a difference or not."
  [{:keys [priced] :as state} {:keys [guarded] :as level} doubts by-had base]
  (if (next by-had)
    (let [nd (count doubts)
          zeros (vec (repeat nd 0.0))]
      (if-not priced
        (mapv (fn [k] (- (all-cost state (assoc level :doubts (assoc zeros k 1.0)) nil by-had base (keys by-had)))) (range nd))
        (let [hads (keys by-had)
              by (asked-by state hads)
              gmax (guards-at-most state (count by))
              lk (into {} (map (juxt identity (partial looks-known state))) by)
              open (open-for {} by-had base)]
          (mapv (fn [k]
                  (let [ds (assoc zeros k 1.0)
                        ck [::ac by-had open guarded ds gmax lk]]
                    (- (double (or (get @priced ck)
                                   (let [c (all-cost state (assoc level :doubts ds) nil by-had open hads)]
                                     (vswap! priced assoc ck c)
                                     c))))))
                (range nd)))))
    (runs-of doubts nil (val (first by-had)) base)))

(defn- runs-from-doubt-vec
  "Exact `run-cost` from already-computed `runs-of` log-likelihood vector `by` and weights `ws`."
  ^double [ws by]
  (let [top (double (reduce max by))]
    (if (== top ##-Inf)
      ##Inf
      (let [n (count by)]
        (loop [i 0 sum 0.0]
          (if (= i n)
            (- (+ top (Math/log sum)))
            (recur (inc i) (+ sum (* (double (nth ws i)) (Math/exp (- (double (nth by i)) top)))))))))))

(defn doubting
  "The memory with how likely each doubt is by all that came of rows, [[state row {had outs} base]
  ..], and for each thing that signals bring or each sense of a place, `:by-chance`. The state is asked
  for the senses of the agent."
  [level rows]
  (let [tell (reduce (fn [tell [state row by-had base]]
                       (if (< 1.0 (double (reduce + (map total (vals by-had)))))
                         (let [[what ds] (if (brings? row) [(peek (first row)) of-chance] [nil doubts])
                               by-plain (before-now by-had)
                               single-h? (not (next by-plain))
                               by (if (and single-h? (:priced state) (of-place? row))
                                    (let [outs (val (first by-plain))
                                          look-r (first row)
                                          sense (nth look-r 1)
                                          was (nth look-r 2 nil)
                                          sig (second row)
                                          looks-d (double (senses/how-many state sense))
                                          [was-k p-s p-o]
                                          (if (or (nil? was) (= ::first sig))
                                            [nil (/ 1.0 (inc looks-d)) (/ 1.0 (inc looks-d))]
                                            (let [usual (:usual state)
                                                  rules (:rules state)
                                                  u-sig (get usual (as-usual rules sig (when (:with-looks rules) (row-look row))))
                                                  sm (double (long (if u-sig (get u-sig :same 0) 0)))
                                                  ot (double (long (if u-sig (get u-sig :other 0) 0)))
                                                  open (if (or (nil? sig) (from? sig)) 0.5 (/ 1.0 3.0))
                                                  any (/ (+ ot open) (+ sm ot (* 2.0 open)))
                                                  kinds (get usual [sense sig])
                                                  changed (/ (+ (double (long (if kinds (get kinds :other 0) 0))) any) (+ (total kinds) 1.0))]
                                              [was (- 1.0 changed) (/ changed (max 1.0 looks-d))]))
                                          ck [::db-runs ds outs was-k p-s p-o]]
                                      (or (get @(:priced state) ck)
                                          (let [r (runs-of ds nil outs (if (nil? was-k) (constantly p-s) (fn ^double [o] (if (= was-k o) p-s p-o))))]
                                            (vswap! (:priced state) assoc ck r)
                                            r)))
                                    (by-doubt state level ds by-plain base))
                               much (double (by-place-itself state level row by-had
                                                             (if single-h?
                                                               #(runs-from-doubt-vec (:doubts (as-sure level row)) by)
                                                               #(all-cost-priced state (dissoc (as-sure level row) :of-sense) by-plain base))))]
                           (update tell what (fn [sums] (mapv + (or sums (repeat 0.0)) (if (= 1.0 much) by (map #(* much (double %)) by))))))
                         tell)) ; once tells nothing
                     {nil (mapv (constantly 0.0) doubts)} rows)]
    (assoc level :doubts (fe/belief (tell nil)) :by-chance (update-vals (dissoc tell nil) (fn [sums] (fe/belief (mapv (fn [sum p] (+ (double sum) (Math/log (double p)))) sums rather-sure)))))))

(defn tried
  "How often a row of a place was tried by who has what the agent has now, [[how-likely times] ..], by the
  rows `known` of the place and those since, `outs`. If what comes depends on something that the agent shows
  only those tries count that had it (`told-apart`), and else all do."
  [state level known outs row]
  (if (alone? state) [[1.0 (+ (total (get known row)) (total (get outs row)))]]
      (let [parted? (and (senses/several? state) (or (map? (first row)) (and (vector? (first row)) (map? (ffirst row)))))
            row (if parted? (ffirst (in-parts state row nil)) row)
            b-row (bare row)
            no-ties? (empty? (:ties state))
            of-row (fn [rows]
                     (when (seq rows)
                       (get (if no-ties? (together state rows) (by-had (parted state rows))) b-row)))
            k-row (of-row known)
            o-raw (of-row outs)
            had (nth row 2 nil)
            o-row (update o-raw had #(or % {}))]
        (if (and (<= (count k-row) 1) (<= (count o-row) 1)
                 (or (empty? k-row) (contains? k-row had)))
          [[1.0 (+ (total (get k-row had)) (total (get o-row had)))]]
          (let [l1 (:l1-priced state)
                lid (when l1 (l1-level-id state level))
                ck (when lid [::tried lid (row-usual-key state b-row k-row o-row nil false) (rules-key (:rules state)) b-row k-row o-row had])]
            (or (when ck (get @l1 ck))
                (let [holds? (partial every? (fn [[sense looks]] (contains? looks (get had sense))))
                      res (vec (for [[p guard known outs] (told-apart state (as-sure level row) k-row o-row #(anywhere state b-row %)) :when (holds? guard)]
                                 [p (+ (total known) (total outs))]))]
                  (when ck (vswap! l1 assoc ck res))
                  res)))))))

(defn to-learn-tries
  "Computes `[(to-learn level row tried groups 0), ..., (to-learn level row tried groups (dec tries))]`
  in a single pass over `of-chance` weights."
  [level row tried groups ^long tries]
  (if (<= tries 0)
    []
    (let [gs (filterv (fn [[p]] (pos? (double p))) groups)
          ds (:doubts (as-sure level row))
          nd (min (count ds) (count of-chance))
          tried-d (double tried)
          acc (double-array tries)]
      (loop [i 0]
        (if (= i nd)
          (vec (for [k (range tries)] (aget acc k)))
          (let [w (double (nth ds i))]
            (when (pos? w)
              (let [all (+ tried-d (double (nth of-chance i)))
                    counts (mapv (fn [[p many]] [(* all (double p)) many]) gs)
                    vals (fe/to-learn-seq counts tries)]
                (dotimes [k tries]
                  (aset acc k (+ (aget acc k) (* w (double (nth vals k))))))))
            (recur (inc i))))))))

(defn to-learn
  "What it would teach to see once more what comes of a row of a place, in nats, if that came
  `tried` times so far and is foretold as `groups` tell, [[p how-many] ..] for so many outcomes that
  are as likely as each other. If it was never tried there that is all that is uncertain about it.
  Once it was, what the place does by itself is known, or it is by chance, and more tries tell how
  likely that is, but not what will come. With `before` it is the one after so many more that are
  only thought of, on average over all that may come of those."
  (^double [level row tried groups] (to-learn level row tried groups 0))
  (^double [level row tried groups before]
   (let [groups (filter (fn [[p]] (pos? (double p))) groups)]
     (double (reduce + 0.0 (map (fn [weight doubt] (let [all (+ (double tried) (double doubt)) counts (map (fn [[p many]] [(* all (double p)) many]) groups)]
                                                     (* (double weight) (if (zero? (long before)) (fe/to-learn counts) (fe/to-learn counts before)))))
                                (:doubts (as-sure level row)) of-chance))))))

(defn first-only-cost
  "Exact cost of seeing `look` for the first time at a new place (`rows` empty, `table` nil), when several senses tell of places."
  ^double [{:keys [usual] :as state} {:keys [goes-by by-sharp]} look]
  (let [ord (senses/place-order-of-map state look)
        ord (if (vector? ord) ord (vec ord))
        m (count ord)
        tbl (indep-tbl-for state usual by-sharp)]
    (loop [i 0 sum 0.0 prev-v []]
      (if (= i m)
        sum
        (let [s (nth ord i)
              out (get look s)
              v-real (senses/real-look out)
              n (inc (double (senses/how-many state s)))
              gb (get goes-by s)
              w-place (place-share gb (has-preds? state s))
              p-place (/ 1.0 n)
              p-indep (indep-prob-prevs-entry (indep-sense-entry tbl s) usual s gb by-sharp n ord prev-v i v-real)]
          (recur (inc i)
                 (- sum (Math/log (+ (* w-place p-place) (* (- 1.0 w-place) p-indep))))
                 (conj prev-v v-real)))))))

(defn prep-first-look-parts
  "Returns `(fn ^double [parts])` computing exact `first-look-parts` over `known` using
  cached `sense-part-prep` per sense row."
  [state level known]
  (let [prep-cache (volatile! {})]
    (fn ^double [parts]
      (Math/exp (- (double (reduce (fn [^double sum [prow pout]]
                                     (let [k (bare prow)
                                           h (nth prow 2 nil)
                                           kk (get known k)]
                                       (+ sum (cond
                                                (nil? kk) (part-once-cost state level k h pout)
                                                (of-place? k)
                                                (let [sp (or (get @prep-cache k)
                                                             (let [f (sense-part-prep state level k kk nil #(anywhere state k %))]
                                                               (vswap! prep-cache assoc k f)
                                                               f))]
                                                  (double (sp h pout)))
                                                :else
                                                (guarded-cost state (as-sure level k) kk {h {pout 1}} #(anywhere state k %))))))
                                   0.0 parts)))))))

(defn first-look-parts
  "Exact `first-look` given precomputed `known` (`(by-had (parted state {[nil ::first] first-rows}))`) and `parts` (`(in-parts state [nil ::first] look)`)."
  ^double [state level known parts]
  (let [lid (when (:pgc-cache state) (l1-level-id state level))]
    (Math/exp (- (double (reduce (fn [^double sum [prow pout]]
                                   (let [k (bare prow)
                                         h (nth prow 2 nil)
                                         kk (get known k)]
                                     (+ sum (if (nil? kk)
                                              (part-once-cost state level k h pout)
                                              (guarded-cost state (as-sure level k) kk {h {pout 1}} #(anywhere state k %) k lid)))))
                                 0.0 parts))))))

(defn first-look "How likely a place of a frame shows the look when the agent comes for the first time." ^double [state level rows look]
  (if (senses/several? state)
    (if (map? look)
      (let [first-rows (when rows (get rows [nil ::first]))]
        (if (empty? first-rows)
          (Math/exp (- (first-only-cost state level look)))
          (first-look-parts state level (by-had (parted state {[nil ::first] first-rows})) (in-parts state [nil ::first] look))))
      (let [known (by-had (parted state (select-keys rows [[nil ::first]])))]
        (Math/exp (- (double (reduce-kv (fn [sum row outs] (+ (double sum) (guarded-cost state (as-sure level row) (get known row) outs #(anywhere state row %)))) 0.0 (by-had (parted state {[nil ::first] {look 1}}))))))))
    (Math/exp (- (run-cost level (get rows [nil ::first]) {look 1} #(anywhere state [nil ::first] %))))))

;; ------------------------------------------------------------ what a place costs

(defn either
  "A part of a frame is as the frame has it, as often as `alike` says, or
  something else is there. Both are given in nats."
  ^double [alike as-told other]
  (let [a (- (double as-told) (Math/log (double alike))) b (- (double other) (Math/log (- 1.0 (double alike)))) best (min a b)]
    (if (== best ##Inf) ##Inf (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b))))))))

(defn costs "What tells how surprising outcomes are after what is `known`, in a level, of rows that go `together`." [state] (if (alone? state) run-cost (partial guarded-cost state)))

(defn row-costs
  "How surprising the outcomes of a row of a place are, as mappings of the row and
  what came of it: by what the frame has `known` there, and where the ways among
  them lead if something else stands there. `to` tells how likely a way leads to a
  place. All rows are those that go `together`."
  [state level to known]
  (let [ways (fn [outs] (into {} (filter (comp gone? key)) outs))
        l1 (:l1-priced state)
        lid (when l1 (l1-level-id state level))
        use-l1? (and l1 lid (identical? to (:base-to state)))
        rkey (when use-l1? (rules-key (:rules state)))]
    (if (alone? state)
      [(fn [row outs] (run-cost (as-sure level row) (get known row) outs #(usually state to row %)))
       (fn [row outs]
         (if-not (some-gone? outs)
           0.0
           (run-cost level nil (ways outs) #(way state to row %))))]
      [(fn [row by-had]
         (let [k-row (get known row)]
           (if use-l1?
             (let [uk (row-usual-key state row k-row by-had nil true)
                   ck [::rc-k lid uk rkey row k-row by-had]]
               (if-let [c (get @l1 ck)]
                 (double c)
                 (let [c (guarded-cost state (as-sure level row) k-row by-had #(usually state to row %) row lid)]
                   (vswap! l1 assoc ck c)
                   c)))
             (guarded-cost state (as-sure level row) k-row by-had #(usually state to row %)))))
       (fn [row by-had]
         (if-not (some-gone-by-had? by-had)
           0.0
           (if use-l1?
             (let [uk (row-usual-key state row nil by-had nil true)
                   ck [::rc-l lid uk rkey row by-had]]
               (if-let [c (get @l1 ck)]
                 (double c)
                 (let [w (reduce-kv (fn [m h outs] (if (some-gone? outs) (assoc m h (ways outs)) m)) {} by-had)
                       c (guarded-cost state level nil w #(way state to row %))]
                   (vswap! l1 assoc ck c)
                   c)))
             (let [w (reduce-kv (fn [m h outs] (if (some-gone? outs) (assoc m h (ways outs)) m)) {} by-had)]
               (guarded-cost state level nil w #(way state to row %))))))])))

(defn of-all ^double [cost rows] (reduce-kv (fn [sum row outs] (+ (double sum) (double (cost row outs)))) 0.0 rows))

(defn- goes-along
  "How much of what comes of a signal goes along with what stands at a place, wherever that stands. Where
  signals lead tells more of the place, so for those that the rules name that is learned apart. What they
  bring, or do to the agent, is as all else."
  ^double [{:keys [rules]} {:keys [along]} [look signal]] (double (get along (and (not (vector? look)) (topology/names? rules signal look)))))

(defn- of-any "How surprising something is that may be so in some ways, by how surprising it is with each." ^double [nats] (if (next nats) (- (double (fe/log-sum-exp (map - nats)))) (double (first nats))))

(defn by-place
  "What came of each row at each of some places, {row [outs ..]}, `all` being the rows of each as they go `together`."
  [all] (reduce (fn [m rows] (reduce-kv (fn [m row outs] (update m row (fnil conj []) outs)) m rows)) {} all))

(def ^:private at-once "What came of a row at some places, taken as one." (partial reduce (partial merge-with +)))
(defn- mostly "What came of a row most often at a place, #{out ..}." [outs] (let [most (reduce max (vals outs))] (into #{} (keep (fn [[out n]] (when (= most n) out))) outs)))

(defn- wherever
  "What is known of a row wherever the same stands, by what came of it at `each` place where that
  stands: [[nats known] ..]. Any of them is as the others, or something else comes of it there, and then
  it tells nothing of any other, however often it was tried. So it is as at all of them, or as at those where
  mostly the same came of it, or as at those where mostly one of two things did. How much of it goes `along`,
  what came is {had outs} if it is `by-had?` and else outs, and `cost` tells how surprising it is."
  [level along cost by-had? each base]
  (let [plain (if by-had? (mapv (comp at-once vals) each) each) at-once (if by-had? (partial reduce (partial merge-with (partial merge-with +))) at-once)]
    (if (or (nil? (next each)) (nil? (next (distinct (mapcat keys plain))))) [[0.0 (at-once each)]]
        (let [joins (- (Math/log (double along))) apart (- (Math/log (- 1.0 (double along)))) places (range (count each)) usual (mapv #(+ apart (double (cost level nil % base))) each)
              most (mapv mostly plain) kinds (for [out (distinct (mapcat seq most))] (into #{} (filter #(contains? (most %) out)) places)) sets (distinct (cons (set places) (for [one kinds other kinds] (into one other))))
              ways (for [those sets :let [known (at-once (map each (sort those)))]] [(+ (* joins (count those)) (double (cost level nil known base)) (double (reduce + 0.0 (map usual (remove those places))))) known])
              all (of-any (map first ways))]
          (mapv (fn [[nats known]] [(- (double nats) all) known]) ways)))))

(defn as-stands
  "How surprising the outcomes of a row are where a frame stands, if this came of it at `each` other
  place where that stands, by those that go `together`: they are as there (`wherever`), or something else comes
  of it, that is what is usual."
  (^double [state level row each outs]
   (as-stands state level row each outs nil nil))
  (^double [state level row each outs other-cost]
   (as-stands state level row each outs other-cost nil))
  (^double [{:keys [priced] :as state} level row each outs other-cost each-id]
   (if (and (some? other-cost) (or (empty? each) (= ::first (second row))))
     (double other-cost)
     (let [no-each? (or (empty? each) (= ::first (second row)))
           alone-st? (alone? state)
           look0 (first row)
           plain-alone? (and alone-st? (not (vector? look0)))
           op? (of-place? row)
           simple-once? (and no-each? (nil? other-cost) (not op?)
                             (or (empty? (:goes-by level)) (not (of-agent? row)) (not (contains? (:goes-by level) (nth look0 1))))
                             (== 1 (count outs)))]
       (cond
         (and no-each? (nil? other-cost) op? (== 1 (count outs))
              (let [came (val (first outs))]
                (and (== 1 (count came)) (== 1 (long (val (first came)))))))
         (let [e (first outs)]
           (part-once-cost state level row (key e) (key (first (val e)))))

         (and simple-once? alone-st? (== 1 (long (val (first outs)))))
         (- (Math/log (anywhere state row (key (first outs)))))

         (and simple-once? (not alone-st?)
              (let [came (val (first outs))]
                (and (== 1 (count came)) (== 1 (long (val (first came)))))))
         (- (Math/log (anywhere state row (key (first (val (first outs)))))))

         (and plain-alone? (not no-each?) (some? other-cost) (nil? (next each)) (<= (count outs) 2))
         (let [along (double (get (:along level) (topology/names? (:rules state) (second row) look0)))]
           (if (zero? along)
             (double other-cost)
             (let [known (first each)
                   rc (if (and (== 1 (count outs))
                               (== 1 (long (val (first outs))))
                               (== 4 (count (:doubts level))))
                        (let [out (key (first outs))
                              open (anywhere state row out)
                              n (total known)
                              had (double (get known out 0))
                              ws (:doubts level)]
                          (- (Math/log (+ (* (double (nth ws 0)) (/ (+ had (* 0.001 open)) (+ n 0.001)))
                                          (* (double (nth ws 1)) (/ (+ had (* 0.01 open)) (+ n 0.01)))
                                          (* (double (nth ws 2)) (/ (+ had (* 0.1 open)) (+ n 0.1)))
                                          (* (double (nth ws 3)) (/ (+ had open) (+ n 1.0)))))))
                        (run-cost level known outs #(anywhere state row %)))]
               (either along rc (double other-cost)))))

         :else
         (let [along (if no-each? 0.0 (goes-along state level row))]
           (if (and (not no-each?) (some? other-cost) (zero? along))
             (double other-cost)
             (let [eff-no-each? (or no-each? (zero? along))
                   l1 (:l1-priced state)
                   lid (when l1 (l1-level-id state level))
                   rkey (when lid (rules-key (:rules state)))
                   ukey (when (and lid (not eff-no-each?))
                          (cond
                            plain-alone?
                            (let [sig (second row)]
                              (when (not= ::first sig)
                                (get (:usual state) (as-usual (:rules state) sig (when (:with-looks (:rules state)) look0)))))

                            (and op? (some? each-id))
                            (let [usual (:usual state)
                                  rules (:rules state)
                                  sense (nth look0 1)
                                  was (nth look0 2 nil)
                                  sig (second row)
                                  u-any (get usual [::any sense])
                                  u-sig (when-not (or (nil? was) (= ::first sig))
                                          [(get usual [sense sig])
                                           (get usual (as-usual rules sig (when (:with-looks rules) (row-look row))))])
                                  ek-k [::ek-nbs lid each-id row]
                                  ek-nbs (or (get @l1 ek-k)
                                             (let [ks (vec (keys (reduce (fn [m bh] (collect-now-by m usual sense bh)) {} each)))]
                                               (vswap! l1 assoc ek-k ks)
                                               ks))
                                  u-by (let [m (collect-now-by {} usual sense outs)]
                                         (reduce (fn [m bk] (if (contains? m bk) m (assoc m bk (get usual bk)))) m ek-nbs))]
                              (if (empty? u-by)
                                (if u-sig [u-any u-sig] u-any)
                                [u-any u-sig u-by]))

                            :else
                            (row-usual-key state row nil outs each false)))
                   as-k (when (and lid (not eff-no-each?))
                          (if (some? each-id) [::as-id lid ukey rkey each-id row outs] [::as lid ukey rkey row each outs]))]
               (if-let [cached (when as-k (get @l1 as-k))]
                 (double cached)
                 (let [level' (if plain-alone? level (as-sure level row))
                       cost (if (and (not alone-st?) lid)
                              (fn ^double [lvl kn os b] (guarded-cost state lvl kn os b row lid))
                              (costs state))
                       base #(anywhere state row %)
                       cost-nil (fn ^double []
                                  (if (some? other-cost)
                                    (double other-cost)
                                    (if lid
                                      (let [ukey-nil (if plain-alone?
                                                       (let [sig (second row)]
                                                         (when (not= ::first sig)
                                                           (get (:usual state) (as-usual (:rules state) sig (when (:with-looks (:rules state)) look0)))))
                                                       (row-usual-key state row nil outs nil false))
                                            nk [::gc-nil lid ukey-nil rkey row outs]]
                                        (if-let [c (get @l1 nk)]
                                          (double c)
                                          (let [c (double (cost level' nil outs base))]
                                            (vswap! l1 assoc nk c)
                                            c)))
                                      (double (cost level' nil outs base)))))
                       res
                       (if eff-no-each?
                         (cost-nil)
                         (let [other (cost-nil)
                               by-had? (not alone-st?)
                               uk-wh (when (and lid (next each))
                                       (if plain-alone? ukey (row-usual-key state row nil nil each false)))
                               ways (cond
                                      (and lid (next each))
                                      (let [wk (if (some? each-id) [::wh-id lid uk-wh rkey each-id row] [::wh lid uk-wh rkey row each])]
                                        (or (get @l1 wk)
                                            (let [res (wherever level' along cost by-had? each base)]
                                              (vswap! l1 assoc wk res)
                                              res)))
                                      (and priced (next each))
                                      (let [open (if by-had?
                                                   (reduce (fn [m bh] (open-for m bh base)) {} each)
                                                   (reduce (fn [m came] (reduce-kv (fn [m o _] (if (contains? m o) m (assoc m o (base o)))) m came)) {} each))
                                            hads (when by-had? (distinct (mapcat keys each)))
                                            by (when by-had? (asked-by state hads))
                                            of-sense (:of-sense level')
                                            by-ctx (when of-sense
                                                     (let [sense (first of-sense) usual (:usual state)]
                                                       (reduce (fn [m bh] (by-ctx-for m bh sense usual))
                                                               {[::any sense] (get usual [::any sense])} each)))
                                            wkey [::wherever each along (:guarded level') (:doubts level') of-sense open by-ctx
                                                  (when by-had? (guards-at-most state (count by)))
                                                  (when by-had? (reduce (fn [m s] (assoc m s (looks-known state s))) {} by))]]
                                        (or (get @priced wkey)
                                            (let [res (wherever level' along cost by-had? each open)]
                                              (vswap! priced assoc wkey res)
                                              res)))
                                      :else
                                      (wherever level' along cost by-had? each base))
                               eval-way (fn ^double [[nats known]]
                                          (+ (double nats)
                                             (if (and lid by-had?)
                                               (let [uk-gc (row-usual-key state row known outs nil false)
                                                     gk [::gc lid uk-gc rkey row known outs]]
                                                 (if-let [c (get @l1 gk)]
                                                   (double c)
                                                   (let [c (double (cost level' known outs base))]
                                                     (vswap! l1 assoc gk c)
                                                     c)))
                                               (double (cost level' known outs base)))))
                               as-known-c (if (nil? (next ways))
                                            (eval-way (first ways))
                                            (of-any (map eval-way ways)))]
                           (either along as-known-c other)))]
                   (when as-k (vswap! l1 assoc as-k res))
                   res))))))))))

(defn as-stands-prep
  "Precomputes look-independent `wherever` and `sense-part-prep-total` state for incremental
  `as-stands` deltas on an `of-place?` row `row` with non-empty `each` (`not= ::first`).
  Returns `:other-only` when `along` is zero, else `{:ek-keys #{...} :u-prep u :eval (fn ^double [u-now h pout ^double c-new-now])}`."
  ([state level row each was ^double c-new-was each-id]
   (as-stands-prep state level row each was c-new-was each-id nil))
  ([{:keys [priced] :as state} level row each was ^double c-new-was each-id cw-override]
   (let [level' (as-sure level row)
         along (goes-along state level' row)]
     (if (zero? along)
       :other-only
       (let [by-had? (not (alone? state))
             l1 (:l1-priced state)
             lid (when l1 (l1-level-id state level))
             cost (if (and by-had? lid)
                    (fn ^double [lvl kn os b] (guarded-cost state lvl kn os b row lid))
                    (costs state))
             base #(anywhere state row %)
             uk-wh (when (and lid (next each)) (row-usual-key state row nil nil each false))
             rkey (when lid (rules-key (:rules state)))
             ways (cond
                    (nil? (next each)) [[0.0 (first each)]]
                    lid
                    (let [wk (if (some? each-id) [::wh-id lid uk-wh rkey each-id row] [::wh lid uk-wh rkey row each])]
                      (or (get @l1 wk)
                          (let [res (wherever level' along cost by-had? each base)]
                            (vswap! l1 assoc wk res)
                            res)))
                    priced
                    (let [open (reduce (fn [m bh] (open-for m bh base)) {} each)
                          hads (distinct (mapcat keys each))
                          by (asked-by state hads)
                          of-sense (:of-sense level')
                          sense (first of-sense)
                          usual (:usual state)
                          by-ctx (reduce (fn [m bh] (by-ctx-for m bh sense usual))
                                         {[::any sense] (get usual [::any sense])} each)
                          wkey [::wherever each along (:guarded level') (:doubts level') of-sense open by-ctx
                                (guards-at-most state (count by))
                                (into {} (map (juxt identity (partial looks-known state))) by)]]
                      (or (get @priced wkey)
                          (let [res (wherever level' along cost by-had? each open)]
                            (vswap! priced assoc wkey res)
                            res)))
                    :else
                    (wherever level' along cost by-had? each base))
             sense (nth (first row) 1)
             sig (second row)
             rules (:rules state)
             ak (as-usual rules sig (when (:with-looks rules) (row-look row)))
             ek-keys (reduce (fn [ks bh]
                               (reduce-kv (fn [ks had _]
                                            (reduce-kv (fn [ks as v]
                                                         (if (now? as)
                                                           (conj ks [::by sense (peek as) v])
                                                           ks))
                                                       ks had))
                                          ks bh))
                             #{[::any sense] [sense sig] ak}
                             each)
             n-ways (count ways)
             way-nats (double-array n-ways)
             way-evals (mapv (fn [i]
                               (let [[wn known] (nth ways i)
                                     [c-was ev] (sense-part-prep-total state level row known was base)]
                                 (aset way-nats i (double wn))
                                 [(double c-was) ev]))
                             (range n-ways))
             cw (cond
                  (some? cw-override) (double cw-override)
                  (not was) 0.0
                  :else
                  (let [any-was (if (== n-ways 1)
                                  (+ (aget way-nats 0) (double (first (nth way-evals 0))))
                                  (let [mn (loop [i 0 mn ##Inf]
                                             (if (== i n-ways)
                                               mn
                                               (let [v (+ (aget way-nats i) (double (first (nth way-evals i))))]
                                                 (recur (inc i) (if (< v mn) v mn)))))]
                                    (- mn (Math/log (loop [i 0 s 0.0]
                                                      (if (== i n-ways)
                                                        s
                                                        (let [v (+ (aget way-nats i) (double (first (nth way-evals i))))]
                                                          (recur (inc i) (+ s (Math/exp (- mn v)))))))))))]
                    (either along any-was c-new-was)))
             eval-fns (mapv second way-evals)
             tmp (double-array n-ways)]
         {:ek-keys ek-keys
          :u-prep (:usual state)
          :eval (fn ^double [u-now h pout ^double c-new-now]
                  (let [any-now (if (== n-ways 1)
                                  (+ (aget way-nats 0) (double ((nth eval-fns 0) u-now h pout)))
                                  (let [mn (loop [i 0 mn ##Inf]
                                             (if (== i n-ways)
                                               mn
                                               (let [v (+ (aget way-nats i) (double ((nth eval-fns i) u-now h pout)))]
                                                 (aset tmp i v)
                                                 (recur (inc i) (if (< v mn) v mn)))))]
                                    (- mn (Math/log (loop [i 0 s 0.0]
                                                      (if (== i n-ways)
                                                        s
                                                        (recur (inc i) (+ s (Math/exp (- mn (aget tmp i)))))))))))]
                    (- (either along any-now c-new-now) cw)))})))))

(defn untried "The rows of a place that nothing is `known` of there, by those that go `together`." [known rows] (into {} (remove (fn [[row]] (contains? known (bare row)))) rows))

(defn- each-of [{:keys [priced] :as state} all]
  (if-not priced
    (by-place (map #(together state %) all))
    (let [k [::by-place all]]
      (or (get @priced k)
          (let [res (by-place (map #(together state %) all))]
            (vswap! priced assoc k res)
            res)))))

(defn once-came
  "What may stand at a place, `alike` [[nats all ..] ..] with how surprising each is by all that is
  known of the place, once these `rows` came there as well, that nothing was known of. `all` has the
  rows of each other place where that stands."
  [state level alike rows]
  (let [by-row (together state rows)
        other-costs (reduce-kv (fn [m r outs] (assoc m r (as-stands state level r nil outs))) {} by-row)]
    (mapv (fn [[nats all :as one]]
            (let [each (each-of state all)]
              (assoc one 0 (+ (double nats) (of-all #(as-stands state level %1 (get each %1) %2 (get other-costs %1)) by-row)))))
          alike)))

(defn as-others
  "How surprising the rows of a place are that nothing was known of there, by what other places do where
  the same may stand, `alike` (`once-came`). nil if none of those tells anything of these rows."
  [state level alike rows]
  (let [all (fn [alike] (fe/log-sum-exp (map (comp - first) alike))) kinds (into #{} (map bare) (keys (parted state rows)))]
    (when (some (fn [[_ of-each]] (let [each (each-of state of-each)] (some #(contains? each %) kinds))) alike) (- (double (all alike)) (double (all (once-came state level alike rows)))))))

(defn as-it-is
  "How surprising the rows of a place are if it is as it is `known` to be, by rows that go
  `together`, as a function of them. What was never tried there is told by what others do that may
  be the same, `alike` giving the nats of such rows, or nil if that tells nothing."
  [state level to alike known]
  (let [[as-known led] (row-costs state level to known)]
    (fn [rows]
      (let [by-row (together state rows)
            new (when (and alike (some #(not (contains? known %)) (keys by-row)))
                  (not-empty (untried known (parted state rows))))
            nats (when new (alike (plain new)))]
        (if-not nats (of-all as-known by-row)
                (let [new (together state new)] (+ (of-all as-known (reduce-kv (fn [m row _] (dissoc m row)) by-row new)) (double nats) (of-all led new))))))))

(defn place-cost
  "How surprising the rows of a place are if the frame has `known` there, by those that go
  `together` (`as-it-is`). Else something else stands there, that is a frame as any other. `other` gives
  the nats of that."
  ^double [state level to other known rows & [alike]]
  (let [[as-known led] (row-costs state level to known)
        by-row (together state rows)
        else (+ (double (other (plain rows))) (of-all led by-row))]
    (if known
      (let [new (when (and alike (some #(not (contains? known %)) (keys by-row)))
                  (not-empty (untried known (parted state rows))))
            nats (when new (alike (plain new)))
            known-c (if-not nats
                      (of-all as-known by-row)
                      (let [new-by (together state new)]
                        (+ (of-all as-known (reduce-kv (fn [m row _] (dissoc m row)) by-row new-by))
                           (double nats)
                           (of-all led new-by))))]
        (either (:alike level) known-c else))
      else)))

(defn- share "How much of what is told by `either` is told as it is known." ^double [^double alike as-told other] (/ 1.0 (inc (* (/ (- 1.0 alike) alike) (Math/exp (- (double as-told) (double other)))))))
(defn- both "What holds if two guards do, nil if they never do together." [a b] (let [guard (merge-with #(into #{} (filter %1) %2) a b)] (when (every? seq (vals guard)) guard)))

(defn- as-known-here
  "How much of what is told of a place is told as it is `known` of it, and not by what stands there (`place-cost`)."
  [state level to {:keys [other known alike]} rows]
  (if-not known 0.0
          (let [known (together state known) [_ led] (row-costs state level to known)]
            (share (:alike level) ((as-it-is state level to alike known) rows) (+ (double (other (plain rows))) (of-all led (together state rows)))))))

(defn- by-what-stands
  "What may stand at a place and tell what comes of a signal there, [[how-much of known] ..]: the
  frames that know of it, and nil for something new that knows nothing. `all`, a delay, is what they
  tell together, and `outs` came of it so far."
  [state level all standing row outs base]
  (let [cost (fn [known] (guarded-cost state level known outs base)) other (delay (cost nil)) along (goes-along state level row)
        by-it (for [[odds id rows] standing :let [each (get rows row)] :when each
                    :let [ways (wherever level along (partial guarded-cost state) true each base) nats (mapv (fn [[nats known]] (delay (+ (double nats) (double (cost known))))) ways) any (delay (of-any (map deref nats)))] [nats [_ known]] (map vector nats ways)]
                [(delay (* (double @all) (double @odds) (share along @any @other) (Math/exp (- (double @any) (double @nats))))) id known])]
    (conj by-it [(delay (- (double @all) (double (reduce + 0.0 (map (comp deref first) by-it))))) nil nil])))

(defn- led-on
  "The parts of what comes of a signal that let the agent go, with where the ways lead. What
  stands there does not tell that, the place does, by what came of them so far."
  [state level to row outs parts]
  (let [ways (into {} (remove (comp empty? val)) (update-vals outs (fn [outs] (into {} (filter (comp gone? key)) outs))))]
    (for [[_ guard out p] parts :when (= :out out) [guard' out q] (foretelling state level nil ways #(way state to row %)) :let [guard (both guard guard')] :when guard]
      [nil guard out (delay (* (double @p) (double @q)))])))

(defn- if-it-shows "What some guards ask besides what the place shows, a look of several senses, nil if that is against it." [look guard]
  (reduce-kv (fn [left sense looks] (cond (not= ::at (when (vector? sense) (first sense))) (assoc left sense looks) (contains? looks (get look (peek sense))) left :else (reduced nil))) {} guard))

(defn- as-by-others
  "What a sense tells when place-independent (`:any` and earlier senses in `now`), by what is `usual`: [[{} out how-likely] ..]."
  [{:keys [usual] :as state} [sense goes-by by-sharp] now]
  (let [n (inc (double (senses/how-many state sense)))
        w-indep (- 1.0 (place-share goes-by (boolean (seq (preds-of state sense)))))
        known (or goes-by {})
        avail (vec (keys now))
        k (count avail)
        w-any (double (get known :any (if (zero? k) 1.0 0.1)))
        def-other (if (zero? k) 0.0 (/ 0.4 k))
        all (+ w-any (double (reduce (fn [s o] (+ (double s) (double (get known o def-other)))) 0.0 avail)))
        cands (into (set (keys (get usual [::any sense])))
                    (mapcat #(keys (get usual [::by sense % (get now %)]))) avail)]
    (for [out cands]
      [{} out (delay (* w-indep (/ (+ (* w-any (any-prob usual sense n out))
                                      (double (reduce (fn [s o] (+ (double s) (* (double (get known o def-other))
                                                                                 (by-prob usual by-sharp sense o (get now o) n out))))
                                                      0.0 avail)))
                                   all)))])))

(defn- collapse-ways
  "Merges `[of guard out p]` entries with identical `[of guard out]` by lazily summing their weights."
  [ways]
  (let [grouped (reduce (fn [m [of guard out p]]
                          (let [k [of guard out]]
                            (assoc! m k (conj (get m k []) p))))
                        (transient {}) ways)]
    (reduce-kv (fn [acc [of guard out] ps]
                 (conj acc [of guard out (if (next ps)
                                           (delay (reduce + 0.0 (map deref ps)))
                                           (first ps))]))
               [] (persistent! grouped))))

(defn- all-senses
  "What comes of a signal where several senses `told` the look, in ways that exclude each other, [[of guard out how-likely] ..]. `tell` gives
  that for each row that it is told in, whether the agent stays and what each sense shows then."
  [state {:keys [goes-by by-sharp]} [look signal :as row] tell]
  (let [asked (fn [ways] (collapse-ways (keep (fn [[of guard out p]] (when-let [guard (if-it-shows look guard)] [of guard out p])) ways)))
        one (fn [a b] (when (= a b) a))]
    (if (vector? look) (let [look (first look)] (collapse-ways (keep (fn [[of guard out p]] (when-let [guard (if-it-shows look guard)] [of guard out p])) (tell (ffirst (in-parts state row nil))))))
        (let [stays (asked (tell [[:stay] signal]))]
          (concat (filter (fn [[_ _ out]] (gone? out)) stays)
                  (reduce (fn [ways [sense was]]
                            (let [ways-of-it (asked (tell [[::at sense was] signal]))
                                  w-place (place-share (get goes-by sense) (boolean (seq (preds-of state sense))))
                                  of-sense [sense (get goes-by sense) by-sharp]
                                  placed (mapv (fn [[of guard out q]] [of guard out (delay (* w-place (double @q)))]) ways-of-it)]
                              (collapse-ways
                                (for [[of guard now p] ways
                                      [of' guard' out q] (concat placed (map (partial cons of) (as-by-others state of-sense now)))
                                      :let [guard (both guard guard')] :when guard]
                                  [(one of of') guard (assoc now sense out) (delay (* (double @p) (double @q)))]))))
                          (for [[of guard out p] stays :when (= :stay out)] [of guard {} p]) (map (fn [s] [s (get look s)]) (senses/place-order state (keys look)))))))))

(defn place-rules
  "What the rows of a place foretell of each signal that is `asked?` for, read as rules, [{:signal
  :guard :effects|:to :weight :of} ..]. As in `place-cost` it is as `:known` of the place, or by
  what stands there, that is one of the frames that may, `:standing` [[odds id all] ..] with the rows of each place where that stands, or
  something new, `:other` telling the nats of that. What was never tried at a place that is known is told
  by the frames that may stand there by all that is known of it, `:likes` as `:standing`, `:alike`
  telling the nats (`as-it-is`). `:of` is the frame that tells it, nil for what is known by this place alone. The `:weight`, a delay, is how much of all that may come if the
  guard holds is told by the rule. No two tell of the same, so together it is one at most, and the
  rest is what never came."
  [state level {:keys [to standing likes known] :as may-be} rows asked?]
  (let [by-row (comp by-had (partial parted state)) known-here (by-row known) now (by-row rows) plain-now (by-row (plain rows))
        stand-each (when-not (alone? state) (:standing-each (:before-mem state)))
        with-had (partial map (fn [[odds id all]] [odds id (if (and stand-each (not= :new id)) (stand-each id) (by-place (map by-row all)))]))
        standing-raw standing likes-raw likes standing (with-had standing) likes (with-had likes) here (delay (as-known-here state level to may-be rows)) else (delay (- 1.0 (double @here)))
        part (fn [level [how-much of known] outs base] (for [[guard out p] (foretelling state level known outs base)] [of guard out (delay (* (double @how-much) (double @p)))]))
        parts (fn [row]
                (let [level (as-sure level row) outs (get now row) plain-outs (get plain-now row) base #(anywhere state row %) new? (and known (not (contains? known-here row)))
                      whatever-stands (mapcat #(part level % plain-outs base) (concat (by-what-stands state level else standing row plain-outs base) (when new? (by-what-stands state level here likes row plain-outs base))))]
                  (concat (when (and known (not new?)) (part level [here nil (get known-here row)] outs #(usually state to row %))) (remove (fn [[_ _ out]] (= :out out)) whatever-stands) (led-on state level to row outs whatever-stands))))
        ;; one by one what may be so of the place as a whole, as what several senses tell then goes together
        memo-parts (memoize parts)
        by-each (fn [row] (all-senses state level row memo-parts))
        parts (if (senses/several? state) by-each parts) raw (if (senses/several? state) (fn [rows] (map bare (keys rows))) nil)]
    (for [[look signal :as row] (distinct (if raw (mapcat raw (list* known rows (mapcat peek (concat standing-raw likes-raw)))) (mapcat keys (list* known-here now (map peek (concat standing likes)))))) :when (and look (not (contains? #{nil ::first ::left} signal)) (asked? signal))
          [of guard out p] (parts row) :let [rule (as-rule state row guard out)] :when rule]
      (assoc rule :weight p :of of))))

(defn- wherever-knowns
  "All `known` merged subsets that `wherever` yields for `each`, without evaluating costs."
  [by-had? each]
  (let [plain (if by-had? (mapv (comp at-once vals) each) each)
        at-once-fn (if by-had? (partial reduce (partial merge-with (partial merge-with +))) at-once)]
    (if (or (nil? (next each)) (nil? (next (distinct (mapcat keys plain)))))
      [(at-once-fn each)]
      (let [places (range (count each))
            most (mapv mostly plain)
            kinds (for [out (distinct (mapcat seq most))] (into #{} (filter #(contains? (most %) out)) places))
            sets (distinct (cons (set places) (for [one kinds other kinds] (into one other))))]
        (mapv #(at-once-fn (map each (sort %))) sets)))))

(defn- set-apart-parts
  "Partitions produced by `set-apart` (`[sense parts] ..`), without cost weights."
  [state by hads]
  (for [sense by
        :let [by-look (group-by #(get % sense) hads)
              n (count by-look)
              all (double (max n (looks-known state sense)))]
        [p parts] (case n
                    1 [[1.0 [hads]]]
                    2 [[(+ 0.5 (/ 1.0 all)) (vals by-look)] [(- 0.5 (/ 1.0 all)) [hads]]]
                    (concat [[0.5 (vals by-look)] [(* 0.5 (- 1.0 (/ (double n) all))) [hads]]]
                            (for [[look with] by-look] [(/ 0.5 all) [with (remove #(= look (get % sense)) hads)]])))
        :when (pos? (double p))]
    [sense parts]))

(defn- told-apart-guards
  "Exact `[guard known-part outs-part]` triples from `told-apart`, without computing costs or weights."
  [state known outs]
  (let [hads (distinct (concat (keys known) (keys outs)))
        by0 (asked-by state hads)
        left0 (guards-at-most state (count by0))]
    (if (alike? by0 left0 hads)
      [[{} (in-one known hads) (in-one outs hads)]]
      (letfn [(apart [by left hads]
                (if (alike? by left hads)
                  [[{} hads]]
                  (concat [[{} hads]]
                          (for [[sense parts] (set-apart-parts state by hads)
                                part parts
                                [guard within] (apart (disj by sense) (dec (long left)) part)]
                            [(if (= (count part) (count hads))
                               guard
                               (assoc guard sense (into #{} (map #(get % sense)) part)))
                             within]))))]
        (for [[guard hs] (distinct (map (fn [[g hs]] [g (set hs)]) (apart by0 left0 hads)))]
          [guard (in-one known hs) (in-one outs hs)])))))

(defn- foretelling-eff
  "Unweighted `[guard out]` pairs yielded by `foretelling`."
  [state known outs]
  (for [[guard k-part o-part] (told-apart-guards state known outs)
        out (into (set (keys k-part)) (keys o-part))]
    [guard out]))

(defn- as-by-others-outs
  "Distinct candidate outcomes yielded by `as-by-others` for `sense` given `now`."
  [{:keys [usual]} sense now]
  (into (set (keys (get usual [::any sense])))
        (mapcat #(keys (get usual [::by sense % (get now %)])))
        (keys now)))

(defn- all-senses-eff
  "Unweighted `[of guard out]` triples yielded by `all-senses` for `:effects` rules."
  [state [look signal :as row] tell]
  (let [asked (fn [ways] (distinct (keep (fn [[of guard out]] (when-let [g (if-it-shows look guard)] [of g out])) ways)))
        one (fn [a b] (when (= a b) a))]
    (if (vector? look)
      (let [l0 (first look)]
        (distinct (keep (fn [[of guard out]] (when-let [g (if-it-shows l0 guard)] [of g out])) (tell (ffirst (in-parts state row nil))))))
      (let [stays (asked (tell [[:stay] signal]))
            stay-ways (vec (distinct (keep (fn [[of guard out]] (when (= :stay out) [of guard {}])) stays)))]
        (if (empty? stay-ways)
          ()
          (reduce (fn [ways [sense was]]
                    (let [placed (asked (tell [[::at sense was] signal]))]
                      (vec (distinct
                             (for [[of guard now] ways
                                   [of' guard' out] (concat placed (for [o (as-by-others-outs state sense now)] [of {} o]))
                                   :let [g (both guard guard')] :when g]
                               [(one of of') g (assoc now sense out)])))))
                  stay-ways
                  (map (fn [s] [s (get look s)]) (senses/place-order-of-map state look))))))))

(defn place-effect-rules
  "Exact unweighted `:effects` rules matching `(filter :effects (place-rules ...))` without
  computing `:weight` delays, `standing`, `wherever` costs, or `told-apart` costs."
  [state {:keys [standing likes known taken-id]} rows asked?]
  (let [want-row? (fn [[look signal :as row]]
                    (and look (not (contains? #{nil ::first ::left} signal)) (asked? signal) (not (brings? row))))
        filter-rows (fn [rs]
                      (when (seq rs)
                        (reduce-kv (fn [m r outs] (if (want-row? r) (assoc m r outs) m)) {} rs)))
        known-f (filter-rows known)
        rows-f (filter-rows rows)
        any-group? (fn [gs]
                     (boolean (some (fn [[_ all]]
                                      (some (fn [rs]
                                              (reduce-kv (fn [_ r _] (if (want-row? r) (reduced true) false)) false rs))
                                            all))
                                    gs)))]
    (if (and (empty? known-f) (empty? rows-f) (not (any-group? standing)) (not (any-group? likes)))
      []
      (let [by-row (comp by-had (partial parted state))
            known-here (if (seq known-f) (by-row known-f) {})
            now (if (seq rows-f) (by-row rows-f) {})
            plain-now (if (seq rows-f) (by-row (plain rows-f)) {})
            stand-each (when-not (alone? state) (:standing-each (:before-mem state)))
            with-had (fn [skip-id xs]
                       (map (fn [[id all]]
                              [id (if (and stand-each (not= :new id) (not= skip-id id))
                                    (stand-each id)
                                    (by-place (map (fn [rs]
                                                     (let [rf (filter-rows rs)]
                                                       (if (seq rf) (by-row rf) {})))
                                                   all)))])
                            xs))
            standing-h (with-had nil standing)
            likes-h (with-had taken-id likes)
            bws-eff (fn [groups row]
                      (conj (vec (for [[id rmap] groups
                                       :let [each (get rmap row)] :when each
                                       k (wherever-knowns true each)]
                                   [id k]))
                            [nil nil]))
            part-eff (fn [[of k] outs]
                       (for [[guard out] (foretelling-eff state k outs)]
                         [of guard out]))
            parts-one (fn [row]
                        (let [outs (get now row)
                              plain-outs (get plain-now row)
                              new? (and known (not (contains? known-here row)))
                              whatever-stands (mapcat #(part-eff % plain-outs)
                                                      (concat (bws-eff standing-h row)
                                                              (when new? (bws-eff likes-h row))))]
                          (distinct
                            (concat (when (and known (not new?)) (part-eff [nil (get known-here row)] outs))
                                    (remove (fn [[_ _ out]] (= :out out)) whatever-stands)))))
            memo-parts (memoize parts-one)
            sev? (senses/several? state)
            parts-fn (if sev? (fn [row] (all-senses-eff state row memo-parts)) parts-one)
            raw (when sev? (fn [rs] (map bare (keys rs))))]
        (vec
          (for [row (distinct (if raw
                                (mapcat raw (list* known-f rows-f (mapcat second (concat standing likes))))
                                (mapcat keys (list* known-here now (map second (concat standing-h likes-h))))))
                :when (want-row? row)
                [of guard out] (parts-fn row)
                :let [rule (as-rule state row guard out)]
                :when (and rule (:effects rule))]
            (assoc rule :of of)))))))
