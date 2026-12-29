(ns holon.columns.frame-inference
  "Where the agent is, by many guesses at once, and how likely each is. A guess is a way through frames, and
  what it takes for that. How places are called by a guess is told here as well."
  (:require [holon.columns.composition :as composition]
            [holon.columns.frame-memory :refer [alikes as-there at-each counts-as dest into-filed lays links-only news remembering resolved row-there rules-of spot
                      standing standing-cost taken-out there which-rules within]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.place-rules :as place]
            [holon.columns.senses :as senses]
            [holon.free-energy :as fe]))

;; -------------------------------------------------------------------- guesses

;; A guess is a way through frames: at which place of which `:frame` the agent is,
;; what each place told in this visit, `:rows` {[frame place] rows}, and the
;; `:pieces` it is cut into, a new one wherever a way led elsewhere: [frame rows
;; shift], with the places as the piece has them, and how it lies in the frame. Where
;; the agent is in the last one is its `:own`. A frame that is new to it is [:new k] after
;; the first piece in it, until it is filed. Its `:way` has the piece and the place of each
;; moment.
;; What usually comes of a signal, `:usual`, is counted by each for itself. Were it
;; told by the best one, that would make itself more likely than the others.

(defn known-at
  "What is filed of a place."
  [{:keys [memory]} [id at]]
  (some->> (get-in memory [:frames id :table at]) (resolved memory)))

(declare numbers met-there)

(defn may-stand
  "What may stand at a place that is known, by all that was known of it before the visit: [[nats rows id] ..] with
  what each does at other places. `names` tells which signals the rules name there (`topology/naming`)."
  [{:keys [before] :as state} names place]
  (let [level (taken-out (:memory before) place)]
    (mapv (fn [[nats id]] [nats (at-each level id) id]) (standing (assoc state :usual (:usual before) :rules names) level nil (place/plain (known-at state place))))))

(defn asking
  "The state for as long as nothing is learned. What is filed of a place is asked
  once, and so is what may stand at places that tell the same, in which frames
  the agent has been, `:been`: it may be led there again, and what all places
  are called, `:first-at`. What was never tried at a known place is told by what stands `:alike` places. What rows cost may be known from the steps before, `:priced`, if
  all is gone through again (`lived`)."
  [{:keys [before memory known priced] :as state}]
  (if known state
      (let [known (memoize #(known-at state %))
            state (assoc state :priced (or priced (volatile! {})))
            before-mem (let [m (:memory before)]
                         (assoc m :standing-each (memoize (fn [id] (place/by-place (map #(place/together state %) (at-each m id)))))))
            stand (memoize (fn [names usual rows] (standing (assoc state :usual usual :rules names) before-mem nil rows)))]
        (assoc (remembering state)
               :before-mem before-mem
               :stand stand
               :alike (let [may-stand (memoize (partial may-stand state))
                            place-stands (memoize (fn [place] (keys (alikes before-mem :stands {spot (place/plain (known-at state place))}))))]
                        (memoize (fn [names usual place rows]
                                   (let [st (assoc state :usual usual :rules names)
                                         kinds (into #{} (comp (map place/bare) (remove #(= ::place/first (second %)))) (keys (place/parted st rows)))]
                                     (when (and (seq kinds)
                                                (some (fn [id]
                                                        (let [each ((:standing-each before-mem) id)]
                                                          (some #(contains? each %) kinds)))
                                                      (place-stands place)))
                                       (place/as-others st before-mem (may-stand names place) rows))))))
               :been (into [] (comp (filter (comp :met :size val)) (map key)) (:frames memory))
               :known known
               :together (memoize #(place/together state (known-at state %)))
               :first-at (numbers (assoc state :known known))
               :has-lying? (boolean (some #(next (:looks %)) (vals (:frames memory))))
               :dearer-cache (volatile! {})
               :shows-cache (volatile! {})
               :rules-cache (volatile! {})
               :along-cache (volatile! {})
               :way-from-cache (volatile! {})
               :nats (memoize (fn [names usual rows] (standing-cost (assoc state :usual usual :rules names) before-mem nil rows))))))) ; of the rules only which signals they name counts there

(defn led-to
  "How likely a way leads to a place, by what was `said` when it was taken. If a guess did not
  take it, that is what it takes to say it now."
  [{:keys [memory]} said place] (fn [row [_ id :as out]] (or (get said [place (place/led-by row) out]) (into-filed memory id))))

(defn- guess-cost
  "How surprising it is what a guess has of a place, by what was known before
  the visit. What was filed since is taken from the best guess, which would
  prove itself right. What another frame lying there foretold of a place that is
  new to its frame, `:foretold`, is taken off."
  ^double [{:keys [memory nats alike together] :as state} {:keys [said usual foretold]} [id :as place] rows]
  (let [as-filed (together place) rules (rules-of state id) names (topology/naming rules) counts (place/usual-of state usual rules rows)]
    (- (place/place-cost (assoc state :usual usual :rules rules) memory (led-to state said place) #(nats names counts %) as-filed rows #(alike names counts place %)) (if as-filed 0.0 (double (get foretold place 0.0))))))

(defn- so-far
  "How surprising it is what the guess has of a place, by what is known now. More
  may be known than when it came, and that is no news."
  ^double [state guess place]
  (if-let [rows (get-in guess [:rows place])] (double (guess-cost state guess place rows)) 0.0))

(def few "How many guesses do if it is told where the agent was, or if all is only asked roughly." 4)

(defn- delta-parts
  "Difference in sum of `cost-fn` over `base-by-row` when adding `parts` (from `in-parts`)."
  ^double [base-by-row cost-fn parts]
  (let [touched (reduce (fn [m [prow pout]]
                          (let [k (place/bare prow) h (nth prow 2 nil)]
                            (update-in m [k h pout] (fnil inc 0))))
                        {} parts)]
    (reduce-kv (fn [sum k added]
                 (let [was (get base-by-row k)
                       now (merge-with (partial merge-with +) (or was {}) added)]
                   (+ (double sum) (- (double (cost-fn k now)) (if was (double (cost-fn k was)) 0.0)))))
               0.0 touched)))

(defn- dearer-by-senses
  "The same (`dearer`) if several senses tell what the place shows. What comes is told in parts then, and which these are is told by it."
  [{:keys [before memory nats together usual rules] ask :alike :as state} {:keys [said] :as guess} place row]
  (let [rows (get-in guess [:rows place] {}) table (together place) before-mem (:memory before)]
    (cond
      (and (nil? table) (empty? rows) (= ::place/first (second row)))
      (fn [out _]
        (if (map? out)
          (place/first-only-cost state before-mem out)
          (let [more {row {out 1}}]
            (double (nats (topology/naming rules) (place/usual-of state usual rules more) (place/plain more))))))

      (and (nil? table)
           (or (empty? (:frames before-mem))
               (and (not= ::place/first (second row))
                    (empty? (alikes before-mem :stands {spot (place/plain rows)})))))
      (let [plain-rows (place/plain rows)
            plain-by-row (place/together state plain-rows)
            raw-by-row (if (= plain-rows rows) plain-by-row (place/together state rows))
            to (led-to state said place)
            as-new (memoize (fn [k by-had]
                              (place/guarded-cost state (place/as-sure before-mem k) nil by-had #(place/anywhere state k %))))
            gone-base (delay (memoize (second (place/row-costs state memory to nil))))
            plain-delta (memoize (fn [plain-out]
                                   (delta-parts plain-by-row as-new (place/in-parts state row plain-out))))]
        (fn [out p]
          (if (place/gone? out)
            (let [parts (place/in-parts state row out)
                  state-to (if p (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out))) to)
                  gone (if p (second (place/row-costs state memory state-to nil)) @gone-base)]
              (+ (double (plain-delta :out)) (delta-parts raw-by-row gone parts)))
            (double (plain-delta out)))))

      :else
      (let [names (topology/naming rules) to (led-to state said place)
            bmem (or (:before-mem state) before-mem)
            [as-known-base gone-base] (mapv memoize (place/row-costs state memory to table))
            base-by-row (place/together state rows)
            base-parted (when table (place/parted state rows))
            base-known-total (when table (place/of-all as-known-base base-by-row))
            base-gone-total (if (empty? base-by-row) 0.0 (place/of-all gone-base base-by-row))
            base-untried? (and table (boolean (seq (place/untried table base-parted))))
            base-usual (place/usual-of state usual rules rows)
            inc-standing? (and (not= ::place/first (second row)) (seq rows) (not (place/several? row)))
            base-plain (delay (place/plain rows))
            base-plain-by-row (delay (place/together state @base-plain))
            base-cands (delay (if-let [st-fn (:stand state)]
                                (st-fn names base-usual @base-plain)
                                (standing (assoc state :usual base-usual :rules names) bmem nil @base-plain)))
            base-standing-cost (delay (cond (empty? rows) 0.0
                                            (every? #(= ::place/first (second %)) (keys @base-plain))
                                            (double (nats names base-usual @base-plain))
                                            :else
                                            (let [cs (mapv first @base-cands) best (double (reduce min cs))]
                                              (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) cs))))))))
            standing-of (memoize (fn [plain-out plain-parts]
                                   (let [more-usual (merge base-usual (place/usual-of-parts usual rules plain-parts))]
                                     (if-not inc-standing?
                                       (let [more-plain (place/plain (update-in rows [row plain-out] (fnil inc 0)))]
                                         (double (nats names more-usual more-plain)))
                                       (let [st-out (assoc state :usual more-usual :rules names)
                                             bpr @base-plain-by-row
                                             by-id (:standing-each bmem)
                                             costs (mapv (fn [[base-c id]]
                                                           (let [each (when (not= :new id) (if by-id (by-id id) (place/by-place (map #(place/together state %) (at-each bmem id)))))]
                                                             (+ (double base-c) (delta-parts bpr #(place/as-stands st-out bmem %1 (get each %1) %2) plain-parts))))
                                                         @base-cands)
                                             best (double (reduce min costs))]
                                         (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) costs))))))))))
            without (delay (let [else (+ (double @base-standing-cost) (double base-gone-total))]
                             (cond (nil? table) else
                                   base-untried? (place/either (:alike memory) ((place/as-it-is state memory to #(ask names base-usual place %) table) rows) else)
                                   :else (place/either (:alike memory) (double base-known-total) else))))]
        (fn [out p]
          (let [parts (place/in-parts state row out)
                gone? (place/gone? out)
                state-to (if p (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out))) to)
                [as-known gone] (if p (place/row-costs state memory state-to table) [as-known-base gone-base])
                gone-total (if (not gone?) base-gone-total (+ (double base-gone-total) (delta-parts base-by-row (if p gone gone-base) parts)))
                else (+ (double (standing-of (if gone? :out out) (if gone? (place/in-parts state row :out) parts))) (double gone-total))
                untried? (and table (or base-untried? (some (fn [[prow]] (not (contains? table (place/bare prow)))) parts)))
                with (cond (nil? table) else
                           untried? (let [more (update-in rows [row out] (fnil inc 0))
                                          more-usual (merge base-usual (place/usual-of-parts usual rules parts))]
                                      (place/either (:alike memory) ((place/as-it-is state memory state-to #(ask names more-usual place %) table) more) else))
                           :else (place/either (:alike memory) (+ (double base-known-total) (delta-parts base-by-row as-known parts)) else))]
            (- (double with) (double @without))))))))

(defn- dearer-single
  [{:keys [before memory nats together] ask :alike :as state} {:keys [said usual] :as guess} [id :as place] row]
  (let [rules (rules-of state id) names (topology/naming rules) state (assoc state :usual usual :rules rules)
        rows (get-in guess [:rows place] {}) outs (get rows row {}) others (dissoc rows row)
        table (together place) usual-base (place/usual-of state usual rules (assoc others row {}))
        before-mem (or (:before-mem state) (:memory before))]
    (if (and (nil? table) (empty? (:frames before-mem)) (not (place/several? row)))
      (let [st-u (assoc state :usual usual-base :rules names)
            kind (place/bare row) alone? (place/alone? state) hkey (nth row 2 nil)
            to (led-to state said place)
            [_ gone-base] (place/row-costs state memory to nil)
            by-row (place/together state rows) alike (get by-row kind)
            all-raw (if alone? identity #(cond-> (or alike {}) (seq %) (assoc hkey %)))
            to-plain (fn [os] (if (some place/gone? (keys os))
                                (reduce-kv (fn [m o n] (update m (if (place/gone? o) :out o) (fnil + 0) n)) {} os)
                                os))
            plain-outs (to-plain outs)
            plain-alike (when (and (not alone?) alike) (update-vals alike to-plain))
            all-plain (if alone? identity #(cond-> (or plain-alike {}) (seq %) (assoc hkey %)))
            plain-cost (fn [po] (let [bh (all-plain po)] (if (empty? bh) 0.0 (double (place/as-stands st-u before-mem kind nil bh)))))
            base-plain-c (double (plain-cost plain-outs))
            base-gone-c (double (gone-base kind (all-raw outs)))
            base-total (+ base-plain-c base-gone-c)
            plain-out-c (delay (double (plain-cost (update plain-outs :out (fnil inc 0)))))]
        (fn [out p]
          (let [gone? (place/gone? out)
                pc (if gone? @plain-out-c (double (plain-cost (update plain-outs out (fnil inc 0)))))
                gc (if-not gone? base-gone-c
                           (let [gone (if p (second (place/row-costs state memory (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out))) nil)) gone-base)]
                             (double (gone kind (all-raw (update outs out (fnil inc 0)))))))]
            (- (+ pc gc) base-total))))
      (let [by-row (place/together state rows) kind (place/bare row) alike (get by-row kind)
            all (if (place/alone? state) identity #(cond-> (or alike {}) (seq %) (assoc (nth row 2 nil) %)))
            by (fn [to] (place/row-costs state memory to table)) to (led-to state said place)
            [as-known-base gone-base] (by to)
            [told led] (mapv #(place/of-all % (dissoc by-row kind)) [as-known-base gone-base])
            untried? (and table (seq (place/untried table (assoc others row outs))))
            cost (fn [outs to [as-known gone]]
                   (let [now (all outs) rows (if (empty? outs) others (assoc others row outs))
                         else (+ (double (nats names usual-base (place/plain rows))) (double led) (double (gone kind now)))]
                     (cond (nil? table) else
                           untried? (place/either (:alike memory) ((place/as-it-is state memory to #(ask names usual-base place %) table) rows) else)
                           :else (place/either (:alike memory) (+ (double told) (double (as-known kind now))) else))))
            without (double (cost outs to [as-known-base gone-base]))]
        (fn [out p]
          (let [to' (if p (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out))) to)
                akg (if p (by to') [as-known-base gone-base])]
            (- (double (cost (update outs out (fnil inc 0)) to' akg)) without)))))))

(defn dearer
  "How much more surprising a place of a guess is with one more outcome of a row,
  as a function of that outcome and of how likely a way leads there. It is the
  `guess-cost` with it less that without it, both by what is known now. What the
  other rows cost stays the same and is asked once."
  [{:keys [together dearer-cache] :as state} {:keys [said usual] :as guess} [id :as place] row]
  (if (senses/several? state)
    (dearer-by-senses (assoc state :usual usual :rules (rules-of state id)) guess place row)
    (if (or (nil? dearer-cache) (and (seq said) (some #(= place (first %)) (keys said))))
      (dearer-single state guess place row)
      (let [t (together place) rows (get-in guess [:rows place] {}) rules (rules-of state id)
            others (dissoc rows row)
            u (if (and (nil? t) (empty? others))
                (select-keys usual [(place/as-usual rules (second row) (first row))])
                (place/usual-of (assoc state :usual usual :rules rules) usual rules (assoc others row {})))
            k [id (when t place) rows u row]]
        (or (get @dearer-cache k)
            (let [f (dearer-single state guess place row) m (volatile! {})
                  mf (fn [out p]
                       (if p (f out p)
                           (if-let [e (find @m out)]
                             (val e)
                             (let [v (f out nil)] (vswap! m assoc out v) v))))]
              (vswap! dearer-cache assoc k mf)
              mf))))))

(defn- once-more
  "The guess with one more outcome of a row of a place. That a signal does what it did there
  before says nothing of other places, so what is usual counts it once. When the agent comes back
  something may have changed each time. What several signals did together is not what is usual for
  any of them."
  [{:keys [known] :as state} guess [id :as place] [look signal :as row] out]
  (if (and (senses/several? state) (or look (= ::place/first signal)) (not (place/several? row)))
    (let [of-it (memoize (fn [_] (map (partial place/parted state) [(get-in guess [:rows place]) (known place)]))) all (delay [(get-in guess [:rows place]) (known place)]) known? (fn [[was signal :as row] out] (and (some? signal) (not= ::place/first signal) (some #(get (place/came % row) out) (if (vector? was) (of-it nil) @all))))]
      (-> guess (update-in [:rows place row out] (fnil inc 0)) (update :usual #(place/noted-in-parts state % (rules-of state id) row out known?))))
   (let [new? (or (nil? signal) (not (or (get (place/came (get-in guess [:rows place]) row) out) (get (place/came (known place) row) out))))]
    (-> guess (update-in [:rows place row out] (fnil inc 0)) (cond-> (and new? look (not (place/several? row))) (update :usual place/noted (rules-of state id) row out))))))

(defn told "The guess once this outcome came of a row where it is, for so many nats. `own-row` and `as` are how its last piece has both."
  [state {:keys [frame at own pieces] :as guess} row out [own-row as] nats]
  (-> (once-more state guess [frame at] row out) (update :cost + nats) (update-in [:pieces (dec (count pieces)) 1 own own-row as] (fnil inc 0))))

(defn paid "The guess for so many nats more that no row tells of." [guess nats] (-> guess (update :cost + nats) (update :prior + nats)))

;; A sense of the agent may be missing. What signals did to what it told last nobody saw then, so a
;; guess has how likely each is that the agent may have by now, `:mine` [[{sense look} how-likely
;; {sense #{look ..}}] ..], the last telling which looks an `:other` one is none of. It is nil if all
;; that ever told something in this visit tell it now.

(defn- likely-in-all [ways] (double (reduce + 0.0 (map second ways))))
(defn- most-of "The few most likely of such ways, as likely as they are among each other."
  [ways]
  (let [ways (sort-by (fn [[_ p]] (- (Math/round (* 1.0e9 (Math/log (double p)))))) (filter #(pos? (double (second %))) ways)) ways (take few ways) all (likely-in-all ways)] (mapv #(update % 1 (fn [p] (/ (double p) all))) ways)))
(defn- as-one-way "Such ways with those as one that have the same." [ways]
  (map (fn [[[has not-these] p]] [has p not-these]) (reduce (fn [m [has p not-these]] (update m [has not-these] (fnil + 0.0) p)) {} ways)))

(defn- has-now "The guess with what the agent may have, once this came of a signal where it was." [{:keys [may-have]} guess out & [p]]
  (if may-have (let [mine (may-have out p)] (if mine (assoc guess :mine mine) (dissoc guess :mine))) guess))

(defn- gave
  "The guess once this came of the signal that was given where it is, for so many nats by all that
  it depends on. If some of that is only supposed the row does not have it. What came takes
  as much as it does then, `:by-seen`, by itself, and only the rest was foretold by what is supposed.
  If nobody `saw?` what the place showed, or what came of it, no row has it."
  [{:keys [by-seen saw?] :as state} guess row out as-own nats & [p]]
  (let [guess (has-now state guess out p)]
    (if-not saw? (paid guess nats) (cond-> (told state guess row out as-own nats) by-seen (update :prior + (- (double nats) (double (by-seen out p))))))))

(defn- showing
  "The guess with what its place shows now, which is seen."
  [{:keys [frame at own pieces] :as guess} look]
  (let [k (dec (count pieces))] (-> guess (assoc-in [:last [frame at]] look) (assoc-in [:pieces k 1 own [nil ::place/left]] {look 1}) (update :way conj [k own]))))

(defn that-may-stand
  "What is known of each frame that may stand at a place by what it showed first, in this visit or before: its rows."
  [{:keys [before known]} guess place]
  (let [{:keys [frames] :as mem} (:memory before)
        ids (distinct (mapcat #(keys (alikes mem :stands {spot %})) (remove nil? [(get-in guess [:rows place]) (known place)])))]
    (map #(get-in frames [% :table spot]) ids)))

(defn told-of
  "The looks that something tells of for a row of a place: what came of it there, in
  this visit and before, and wherever that stands which may stand there by what it showed first. All others
  are as likely as each other. If it shows one never met it is none of those that were."
  [{:keys [known before] :as state} guess place row]
  (let [rows (get-in guess [:rows place]) was (first row)]
    (if (and (nil? (known place)) (empty? (get-in before [:memory :frames])))
      (let [base (cond (or (senses/unmet? was) (map? was)) (conj (place/shown rows) was) was #{was} :else #{})]
        (if-let [came (place/came rows row)]
          (into base (remove place/gone?) (keys came))
          base))
      (let [looks (fn [table] (remove place/gone? (keys (place/came table row))))]
        (into (cond (or (senses/unmet? was) (map? was)) (conj (met-there state guess place) was) was #{was} :else #{}) (mapcat looks) (list* rows (known place) (that-may-stand state guess place)))))))

(defn spread
  "How likely which of `n` looks comes, or one never met, by what each takes. Those that nothing
  is `told` of are as likely as each other, together they are the `:other`. Where it shows one
  that was never met that is `:other` as well, and told."
  [n told nats]
  (let [p (fn [look] (Math/exp (- (double (nats look))))) others (- (inc (long n)) (count told))]
    (reduce (fn [m look] (update m look (fnil + 0.0) (p look))) {:other (* others (double (p ::other)))} told)))

(defn likely-looks
  "How likely which look of a place comes, {look p}, as `spread` has it. If several senses tell it that is asked for one
  after the other: each tells what something is `told` of, or an `:other` one, whatever that takes together. If those are too
  many what is least likely is one of the `:other`."
  [state told nats]
  (if-not (senses/several? state) (spread (senses/how-many state) told nats)
          (let [p (memoize (fn [shown] (Math/exp (- (double (nats shown))))))
                base-p (double (p {}))
                cutoff (* base-p 1.0e-4)]
            (reduce (fn [ways sense]
                      (let [looks (disj (into #{} (keep #(get % sense)) told) :other) [some-ways others] (split-at 64 (sort-by (comp - val) ways))
                            as-other (fn [ways shown p] (if (pos? (double p)) (update ways (assoc shown sense :other) (fnil + 0.0) p) ways))]
                        (reduce (fn [ways [shown q]]
                                  (let [q (double q)]
                                    (if (<= q cutoff)
                                      (as-other ways shown q)
                                      (let [so (double (p shown))
                                            each (for [look looks :let [now (assoc shown sense look) p (* q (/ (double (p now)) so))] :when (< cutoff p)] [now p])]
                                        (as-other (into ways each) shown (- q (double (reduce + 0.0 (map second each)))))))))
                                (reduce (fn [ways [shown q]] (as-other ways shown q)) {} others) some-ways)))
                    {{} base-p} (senses/of-place state)))))

(defn in-groups "What may be shown, {look p}, as looks that are as likely as each other, [[p how-many] ..], if `n` are known." [n looks]
  (let [others (max 1 (- (inc (long n)) (count (dissoc looks :other))))] (map (fn [[look p]] (if (= :other look) [(/ (double p) others) others] [p 1])) looks)))

(defn to-learn
  "What it would teach once more what comes of a row of a place by a guess, that being foretold in
  `groups`, and what to do so again and again, for as many `tries` as are asked for (`place/to-learn`)."
  [{:keys [known memory tries] :as state} {:keys [rows usual]} [id :as place] row groups]
  (if (zero? (long tries))
    []
    (let [ways (place/tried (assoc state :usual usual :rules (rules-of state id)) memory (known place) (get rows place) row)]
      (mapv (fn [before] (reduce + 0.0 (map (fn [[p times]] (* (double p) (place/to-learn memory row times groups before))) ways))) (range tries)))))

(defn lies "How the piece where the agent is lies in its frame, by a guess." [{:keys [pieces]}] (peek (peek pieces)))
(defn was-at "Where the agent was at a moment, as the pieces of the guess lie now, nil if nobody saw it." [state {:keys [pieces way]} moment]
  (when-let [[k at] (way moment)] (let [[frame _ shift] (pieces k)] [frame (topology/on (rules-of state frame) at shift)])))

(defn piece-at
  "Of which frame the piece is where the agent was at any moment, where in it that was, and how
  it lies, [frame own shift]: as all is filed now, or by a guess if that was in this visit."
  [{:keys [moments memory]} {:keys [pieces way]} moment]
  (if-let [[key own] (get moments moment)]
    (let [[id shift] (get-in memory [:where key])] [id own shift])
    (when-let [[k own] (get way (- (long moment) (count moments)))] (let [[frame _ shift] (pieces k)] [frame own shift]))))

(defn at-moment "Where the agent was at any moment." [state guess moment]
  (when-let [[id own shift] (piece-at state guess moment)] [id (topology/on (rules-of state id) own shift)]))

(defn first-moments
  "When the agent was for the first time in each frame and at each place, {[frame] moment
  [frame place] moment}, as a function of which guess that is by, nil for none."
  [{:keys [moments guesses] :as state}]
  (let [on (fn [known from places] (reduce-kv (fn [known i place] (reduce (fn [known of] (if (contains? known of) known (assoc known of (+ (long from) (long i))))) known (when place [(subvec place 0 1) place]))) known places))
        filed (delay (on {} 0 (mapv #(at-moment state nil %) (range (count moments)))))]
    (memoize (fn [k] (if k (let [guess (nth guesses k)] (on @filed (count moments) (mapv #(was-at state guess %) (range (count (:way guess)))))) @filed)))))

(defn- by-pieces
  "What a place tells by the pieces of a guess that were there, one after the
  other, and what it shows at last: [rows look]."
  [state pieces id at]
  (let [rules (rules-of state id) [rows look] (reduce (fn [[rows was :as so-far] [frame piece shift]] (if-let [own (when (= frame id) (there rules piece at shift))] [(place/plus rows (place/after own was) 1) (place/left own)] so-far)) [{} nil] pieces)]
    [(counts-as rows (fn [[_ k to]] (let [[frame _ shift] (nth pieces k)] [:to frame (topology/on (rules-of state frame) to shift)]))) look]))

(defn weighed
  "The guesses by all that is known now: each is a piece as any other. What was
  thought of a step when it was taken counts no more."
  [state guesses]
  (let [state (asking state)] (mapv (fn [{:keys [rows prior] :as g}]
                                       (assoc g :cost (reduce-kv (fn [sum place rows] (+ (double sum) (guess-cost state g place rows))) (double prior) rows)))
                                     guesses)))

(defn- last-senses-at
  "For `missing` senses not in the last look at `place`, finds what each last showed at `place` earlier
  in this visit, skipping the most recent visit (whose accepted senses are already in `:last`) and
  ignoring any value not accepted into `guess`'s rows at `place` (such as a rejected bad look)."
  [{:keys [trail moments] :as state} {:keys [way rows] as-map :as :as guess} place missing]
  (when (and state (seq trail) (seq way))
    (let [n (min (count trail) (count way))
          base-m (count moments)
          accepted (place/shown (get rows place))]
      (when (seq accepted)
        (let [accepted-by (reduce (fn [m l]
                                    (if (map? l)
                                      (reduce-kv (fn [m s v] (update m s (fnil conj #{}) v)) m l)
                                      m))
                                  {} accepted)]
          (loop [i (dec n) skipped-last? false left (set missing) found {}]
            (if (or (neg? i) (empty? left))
              found
              (if (= place (was-at state guess i))
                (if-not skipped-last?
                  (recur (dec i) true left found)
                  (let [shown-i (second (nth trail i))]
                    (if (map? shown-i)
                      (let [hit (reduce (fn [m s]
                                          (let [v (or (when as-map (get as-map [(+ base-m i) s])) (get shown-i s))]
                                            (if (and (some? v) (contains? (get accepted-by s) v))
                                              (assoc m s v)
                                              m)))
                                        {} left)]
                        (recur (dec i) true (reduce disj left (keys hit)) (merge found hit)))
                      (recur (dec i) true left found))))
                (recur (dec i) skipped-last? left found)))))))))

(defn coming
  "The row of a place that tells what is shown when the agent comes there. When `state` and `senses`
  are given and some were missing on the last visit to `place`, restores their last-seen values at
  `place` in this visit without introducing absent senses."
  ([{:keys [last]} place] (place/coming (get last place)))
  ([state {:keys [last] :as guess} place senses]
   (let [was (get last place)
         base (if (place/since was) (:was was) was)
         missing (when (and (map? base) (seq senses)) (remove #(contains? base %) senses))
         sl (when (seq missing) (last-senses-at state guess place missing))]
     (if (empty? sl)
       (place/coming was)
       (place/coming (if (place/since was) (update was :was #(merge sl %)) (merge sl was)))))))

(defn- arriving "How much it takes that a place shows the look when the agent comes there, by the row that tells it. What came of several signals together takes nothing by itself, that is all paid for by `found-now`." ^double [state guess place look]
  (double ((dearer state guess place (if (map? look) (coming state guess place (keys look)) (coming guess place))) look nil)))

(defn- last-there "Which piece of a guess the agent was in when it was at a place last, and where in that: [k own]." [state {:keys [pieces]} [id at]]
  (first (for [k (range (dec (count pieces)) -1 -1) :let [[frame piece shift] (nth pieces k)] :when (= frame id) own (keys piece) :when (= at (topology/on (rules-of state id) own shift))] [k own])))

(defn- left-as "The guess with how a place was left, as that is told by now." [state guess place was]
  (let [[k own] (last-there state guess place)] (cond-> (assoc-in guess [:last place] was) k (assoc-in [:pieces k 1 own [nil ::place/left]] {was 1}))))

(defn tied-by
  "What the `:ties` say by a guess: [[kind place signal there by] ..]. A signal that is given at a
  place `:does` something where another one is, `there`, and in the rows of that it is called `by`.
  Or it `:asks` what is there, and that is what the agent had `by` then. The signal that is learned
  from now, `:given`, is not in the log yet."
  [{:keys [ties log given] :as state} guess]
  (for [[kind then there] ties :let [[id own shift] (piece-at state guess then) done (if (= then (dec (count log))) given (first (get log (inc (long then))))) to (at-moment state guess there)] :when (and id done to)
        :let [place [id (topology/on (rules-of state id) own shift)]] :when (not= place to)]
    [kind place (topology/called shift done) to (if (= :does kind) [::place/from then] [::place/there there])]))

(defn reaches "Which other places have to do with a signal that is given where a guess has the agent, in this kind of way, {place by}." [state {:keys [frame at] :as guess} kind signal]
  (into {} (for [[as place done there by] (tied-by state guess) :when (and (= kind as) (= place [frame at]) (= done (topology/called (lies guess) signal)))] [there by])))

(defn- met-there "All looks that a guess knows of a place." [{:keys [known]} guess place] (into (place/shown (get-in guess [:rows place])) (place/shown (known place))))

(defn unseen? "Whether nobody saw what a place shows now: a signal did something there since the agent left it, or it was not there in this visit." [{:keys [last]} place]
  (let [was (get last place)] (or (nil? was) (some? (place/since was)))))

(defn- seen-at
  "What a guess knows a place to show now, #{look}: what the agent saw there last, or what is `:supposed`. If it was not there in
  this visit, or something was done there since, that may be all that it ever saw there. nil if it only shows what was never met there."
  [state {:keys [last supposed] :as guess} place]
  (cond (contains? supposed place) (let [look (first (supposed place))] (when-not (or (senses/unmet? look) (and (map? look) (not (senses/several? state)))) #{look})) (unseen? guess place) (met-there state guess place) :else #{(get last place)}))

(defn showing-by "The rules of a frame as they hold if `looks-at` tells which looks a place may have (`topology/showing`). Too few senses may have told of it to say that (`senses/as-asked`)." [rules looks-at]
  (if-not (topology/guarded? rules) rules
          (let [asked (into #{} (comp (map :guard) (filter set?) (mapcat identity)) (topology/rules-of rules))] (topology/showing rules (fn [at] (some->> (looks-at at) (senses/as-asked asked)))))))

(defn as-shown
  "The rules of a frame as they hold by what a guess knows its places to show (`topology/showing`), or by what is said of some `besides`, {place #{look}}."
  [state guess id & [besides]]
  (showing-by (rules-of state id) #(if (contains? besides %) (besides %) (seen-at state guess [id %]))))

(defn step-to
  "Where a signal leads by the rules from where a guess has the agent, [place own], as the frame calls it and as its last piece
  does. The place is nil or `:unknown` as `topology/leads` has it. If rules hold with some looks only, and go by what was shown
  before the piece began, it can not tell where that is, and then that is `:unknown`."
  [state {:keys [frame at own] :as guess} signal]
  (let [by (lies guess) rules (rules-of state frame) to (topology/leads (as-shown state guess frame) at (topology/called by signal))]
    (if (or (nil? by) (not (vector? to))) [to to]
        (let [own (topology/leads (showing-by (topology/rules-in rules by) #(seen-at state guess [frame (topology/on rules % by)])) own signal)]
          (if (and (vector? own) (or (not (topology/guarded? rules)) (= to (topology/on rules own by)))) [to own] [:unknown nil])))))

(defn- supposing "The guess as if this had come of a row of a place, which nobody saw: what the place shows then, after how many signals, and all that was supposed for that." [state guess place [_ signal :as row] look]
  (-> (once-more state guess place row look) (update-in [:supposed place] (fn [[_ n so-far]] [look (if (= ::place/first signal) 0 (inc (long (or n 0)))) (conj (or so-far []) [row look])]))))

(defn shows-now "What a place shows by a guess now, which may only be supposed." [{:keys [last supposed] :as guess} place] (if (unseen? guess place) (first (get supposed place)) (get last place)))

(defn likelier "The ways [guess how-likely] from which it is asked on: a few." [ways] (take few (sort-by (comp - peek) ways)))

(defn by-now
  "What a place that is `unseen?` may show by now, [[guess how-likely] ..], each guess with that
  `:supposed`: by how it was left and by what each signal did that came there since, one after the
  other, or by what it showed when the agent came there at other times. It may be one that it never
  showed, `:other`. What a signal did there once it may do again, so each guess has all that it
  supposes as if it had been seen. Nothing of that is ever filed. If these signals came there together
  before, that tells more. If it turns out to show the `look`, that is one of those that are asked,
  whether it ever did or not."
  [{:keys [memory known] :as state} guess place & [look]]
  (let [met (met-there state guess place) looks (cond-> met look (conj look)) was (get-in guess [:last place]) row (coming guess place) [from asked so-far :as before] (get-in guess [:supposed place])
        shows (fn [[guess]] (first (get-in guess [:supposed place])))
        after (fn [[guess p] [was :as row]] (let [nats (dearer state guess place row)] (for [[look q] (likely-looks state (cond-> looks (senses/unmet? was) (conj was)) #(nats % nil)) :when (pos? (double q))] [(supposing state guess place row look) (* (double p) (double q))])))
        along-ways (when (and before look) (senses/all-along-ways state from look met))
        begin (reduce (fn [guess [row look]] (once-more state guess place row look)) guess so-far)
        ways (reduce (fn [ways signal] (into [] (mapcat (fn [way] (after way [(shows way) signal]))) (likelier ways)))
                     (cond along-ways (mapv (fn [[along _ p]] [(assoc-in begin [:supposed place 0] along) p]) along-ways)
                           before [[begin 1.0]]
                           (nil? (:was was)) (after [begin 1.0] [nil ::place/first])
                           :else [[(assoc-in begin [:supposed place] [(:was was) 0 []]) 1.0]])
                     (drop (or asked 0) (place/since was)))
        came (when (and (place/several? row) (not before)) (merge-with + (get-in guess [:rows place row]) (get (known place) row)))]
    (if (empty? came) ways
        (let [odds (reduce (fn [odds [_ p :as way]] (update odds (shows way) (fnil + 0.0) p)) {} ways) again (memoize (fn [look] (/ (Math/exp (- (place/run-cost memory came {look 1} odds))) (double (odds look)))))]
          (mapv (fn [[guess p :as way]] [guess (* (double p) (double (again (shows way))))]) ways)))))

(defn as-of-now
  "What a guess may be if it is asked what those places show by now that a signal `:asks` for. Where
  nobody saw that each way that it may be is `:supposed`. What the signal does then tells which
  of them is right, but that is no evidence of what is there."
  [state guess signal]
  (reduce (fn [guesses there]
            (into [] (mapcat (fn [guess] (for [[as-if p] (likelier (by-now state guess there))] (-> guess (paid (- (Math/log (double p)))) (assoc-in [:supposed there] (get-in as-if [:supposed there])))))) guesses))
          [guess] (filter #(unseen? guess %) (keys (reaches state guess :asks signal)))))

(defn had-by
  "What the agent `had` when a signal comes, and what those places show that this `:asks` for: all
  of it, and so much as was seen."
  [{:keys [had seen] :as state} guess signal]
  (reduce-kv (fn [[all so-much] there by] (let [look (shows-now guess there)] [(assoc all by look) (if (unseen? guess there) so-much (assoc so-much by look))])) [had (if seen (peek seen) had)] (reaches state guess :asks signal)))

(defn reaching
  "The guess with what a signal does at other places. Nobody sees that, so it is only told that
  it came there. If the agent was not there in this visit it is what the place showed when a visit came
  there first that is changed. Of a place that nobody knows there is nothing to tell."
  [state guess signal]
  (reduce-kv (fn [{:keys [last supposed] :as guess} place signal] (let [was (get last place)] (if (or was (get supposed place) (known-at state place)) (left-as state guess place (place/reached was signal)) guess)))
             guess (reaches state guess :does signal)))

(defn- found-now
  "The guess when the agent comes to a place and sees what it shows, if nobody knew that
  (`by-now`). It pays for all that it might have been, and that may be more or less than what is
  told then takes by itself (`arriving`)."
  [state guess place look]
  (if-not (or (place/since (get-in guess [:last place])) (get-in guess [:supposed place])) guess
          (let [likely (fn [[guess p]] (- (Math/log (double p)) (double ((dearer state guess place [(first (get-in guess [:supposed place])) nil]) look nil))))
                more (- (+ (double (fe/log-sum-exp (mapv likely (by-now state guess place look)))) (arriving state guess place look)))]
            (-> guess (paid more) (update :supposed dissoc place)))))

(defn- arrived
  "The guess once it sees what its place shows, for so many nats. That something was done there in the dark
  tells nothing of what a signal does, so no row has it."
  [state {:keys [frame at own pieces] :as guess} look nats]
  (let [row (if (map? look) (coming state guess [frame at] (keys look)) (coming guess [frame at]))
        own-row (if (or (get-in (peek pieces) [1 own]) (place/never-seen? row)) row [nil ::place/first])]
    (-> (if (place/unseen? row) (paid guess nats) (told state guess row look [own-row look] nats)) (showing look) (update-in [:places frame] (fnil conj #{}) at))))

(defn met
  "The places a guess knows of a frame."
  [{:keys [memory]} {:keys [places]} id]
  (into (get places id #{}) (keys (get-in memory [:frames id :table]))))

(defn- valid-shifts
  "The shifts by which `frame` and `other` can merge at `at` without colliding any earlier place of `frame` with `other`."
  [state guess frame other at inverted?]
  (let [rules (rules-of state frame) ats (met state guess other) earlier (disj (met state guess frame) at)]
    (vec (distinct (for [to ats
                         shift (topology/origins rules at to ats)
                         :let [back (when inverted? (topology/inverse rules shift))]
                         :when (and (or (not inverted?) back)
                                    (not-any? #(contains? ats (topology/on rules % shift)) earlier))]
                     (if inverted? back shift))))))

(defn unmet
  "The guess at a place that is new to its frame. A new frame may be a part of
  another one that was not seen yet, `:open` tells how likely of which. This might
  have been any place that is known of that one, or one more if that one can have more."
  [state {:keys [frame at open] :as guess}]
  (if-not (senses/several? state)
    (reduce-kv (fn [guess part odds]
                 (let [other (fn [id] (cond (nil? id) nil (= part frame) id (= id frame) part))
                       left (into {} (map (fn [[id p]] [id (if-let [o (other id)] (let [n (count (met state guess o))] (if (topology/more? (rules-of state o) n) (/ (double p) (inc n)) 0.0)) p)])) odds)
                       all (double (reduce + 0.0 (vals left))) nats (- (Math/log all))]
                   (-> guess (assoc-in [:open part] (update-vals left #(/ (double %) all))) (paid nats))))
               guess open)
    (reduce-kv (fn [guess part odds]
                 (if-not (or (= part frame) (contains? odds frame))
                   guess
                   (let [left (into {} (map (fn [[id p]]
                                              [id (if (and id (or (= part frame) (= id frame)))
                                                    (let [other (if (= part frame) id part)
                                                          k (count (valid-shifts state guess frame other at (= id frame)))
                                                          more? (topology/more? (rules-of state other) (count (met state guess other)))]
                                                      (if more? (/ (double p) (inc k)) 0.0))
                                                    p)]))
                                    odds)
                         all (double (reduce + 0.0 (vals left))) nats (- (Math/log all))]
                     (-> guess (assoc-in [:open part] (update-vals left #(/ (double %) all))) (paid nats)))))
               guess open)))

(defn- laid
  "The guess with one of its frames laid on another, for as much as it takes to
  say so. The pieces stay what they are, so what leads to them does too, and what
  was said stays said. What is known there, or was found by both, is weighed
  again."
  [state {:keys [frame at pieces last rows said sizes places open supposed] :as guess} from to shift nats & [pre-usual]]
  (let [rules (rules-of state to) from? (comp #{from} first) over (fn [[id at :as place]] (if (= id from) [to (topology/on rules at shift)] place)) as-over (fn [[id] rows] (if (= id from) (as-there rows shift) rows)) led (fn [out] (if (vector? out) (into [:to] (over (subvec out 1))) out))
        pieces' (mapv (fn [[id piece own :as all]] (if (= id from) [to piece (topology/then rules own shift)] all)) pieces)
        both (into {} (for [[id :as place] (keys rows) :when (= id from) :let [there (over place)] :when (rows there)] [there (apply by-pieces state pieces' there)]))
        rows' (merge (into {} (map (fn [[place rows]] [(over place) (update-vals (as-over place rows) (fn [outs] (reduce-kv (fn [o out n] (update o (led out) (fnil + 0) n)) {} outs)))])) rows) (update-vals both first))
        last' (merge (update-keys last over) (update-vals both peek))
        ;; what was supposed of a place is over if it was seen since, and what is now goes by the one that the agent is in
        supposed' (into {} (remove (fn [[p [_ n]]]
                                     (let [l (get last' p) s (place/since l)]
                                       (or (and l (not s)) (< (count s) (long n))))))
                        (merge (reduce dissoc (into {} (remove (comp from? key)) supposed) (map over (filter from? (keys rows))))
                               (update-keys (into {} (filter (comp from? key)) supposed) over)))
        new (merge guess {:rows rows' :last last' :supposed supposed' :said (into {} (map (fn [[[[id :as place] row out] p]] [[(over place) (if (= id from) (row-there row shift) row) (led out)] p])) said)
                          :pieces pieces' :foretold (into {} (comp (map (fn [[place nats]] [(over place) nats])) (remove #(known-at state (first %)))) (:foretold guess))
                          :sizes (-> (dissoc sizes from) (update to (fnil + 0) (sizes from))) :places (-> (dissoc places from) (update to (fnil into #{}) (map #(topology/on rules % shift)) (places from)))
                          :open (update-vals (dissoc open from) (fn [odds] (if-let [p (get odds from)] (-> (dissoc odds from) (update to (fnil + 0.0) p)) odds)))
                          :frame (first (over [frame at])) :at (peek (over [frame at]))})
        other (filter #(not (and (= % (over %)) (= (rows %) (rows' %)))) (keys rows))
        sum (fn [g places] (let [g (if pre-usual (assoc g :usual pre-usual) g)] (double (reduce + 0.0 (map #(so-far state g %) places)))))
        extra (double (reduce (fn [acc [place there]]
                                (let [check (fn [p came-rows]
                                              (if-let [came (when (or (place/since (get last p)) (get supposed p))
                                                              (place/found came-rows))]
                                                (let [g (if pre-usual (assoc guess :usual pre-usual) guess)
                                                      likely (fn [[g w]] (- (Math/log (double w)) (double ((dearer state g p [(first (get-in g [:supposed p])) nil]) came nil))))]
                                                  (- (+ (double (fe/log-sum-exp (mapv likely (by-now state g p came)))) (arriving state g p came))))
                                                0.0))]
                                  (+ (double acc) (double (check there (rows place))) (double (check place (rows there))))))
                              0.0 (for [[id :as place] (keys rows) :when (= id from) :let [there (over place)] :when (rows there)] [place there])))
        nats (+ (double nats) extra)]
    (-> new (update :prior + nats) (update :cost + nats (- (sum new (distinct (map over other))) (sum guess other))))))

(defn- known-again
  "What a guess may become at a place that is new to its frame: that a new frame
  is a part of another one, as this place is known of that. Only the first place
  that is known of both tells, later ones were possible then as well.
  `before` is the guess prior to `unmet` so exact merge priors hold on factored senses."
  [{:keys [memory] :as state} before {:keys [frame at last rows open] :as there}]
  (if-not (senses/several? state)
    (let [look (get last [frame at]) with (get-in memory [:with look] #{}) rules (rules-of state frame)]
      (for [[part odds] open [id p] odds :when (and id (or (= part frame) (= id frame)))
            :let [other (if (= part frame) id part) own (get-in there [:places other])] :when (or own (with other))
            :let [there-looks (reduce (fn [m p] (update m p (fnil into #{}) (place/shown (get rows [other p])))) (get-in memory [:frames other :looks] {}) own)]
            shift (lays rules there-looks {at {[nil ::place/first] {look 1}}}) :let [back (topology/inverse rules shift)]
            :when (and (or back (= part frame)) (let [ats (met state there other)] (not-any? #(and (not= at %) (contains? ats (topology/on rules % shift))) (met state there frame))))]
        (if (= part frame) (laid state there frame id shift (- (Math/log (double p)))) (laid state there part frame back (- (Math/log (double p)))))))
    (for [[part odds] (:open before)
          :when (or (= part frame) (contains? odds frame))
          :let [all (double (reduce-kv (fn [s id p]
                                         (+ (double s)
                                            (if (and id (or (= part frame) (= id frame)))
                                              (let [other (if (= part frame) id part)
                                                    k (count (valid-shifts state before frame other at (= id frame)))
                                                    more? (topology/more? (rules-of state other) (count (met state before other)))]
                                                (if more? (/ (double p) (inc k)) 0.0))
                                              (double p))))
                                       0.0 odds))]
          [id p] odds
          :when (and id (or (= part frame) (= id frame)) (pos? (double p)))
          :let [other (if (= part frame) id part)
                inverted? (= id frame)
                shifts (valid-shifts state before frame other at inverted?)
                k (count shifts)]
          :when (pos? k)
          :let [more? (topology/more? (rules-of state other) (count (met state before other)))
                denom (double (if more? (inc k) k))
                nats (- (Math/log all) (Math/log (/ (double p) denom)))]
          shift shifts]
      (if (= part frame)
        (laid state there frame id shift nats (:usual before))
        (laid state there part frame shift nats (:usual before))))))

(defn- lying-there "The frames that may lie at a place that is new to its frame, with how much each tells of what is there and the rows it has there: [[so-much rows] ..]. What the places showed first tells which." [{:keys [memory lying tells] :as state} {:keys [rows]} known [id at]]
  (let [rules (rules-of state id) shown (reduce (fn [m q] (if-let [look (or (place/found (get rows [id q])) (place/found (get-in memory [:frames id :table q])))] (assoc m q look) m)) {} known)
        these (for [[_ _ other shift _ one] (lying (within state id) memory id shown)] [one (get-in memory [:frames other :table (topology/on rules at shift)])])]
    (when (some peek these) (map vector ((or tells composition/tells) (mapv (fn [[one rows]] (cond-> one rows (assoc-in [:more at] 1.0))) these) at) (map peek these)))))

(defn- foreseen
  "What a place shows that is new to its frame, as far as other frames that may
  lie there tell, {look how likely}. All that lie there tell it together (`composition`), by what the places
  showed first: what became of one since hides nothing."
  [{:keys [memory] :as state} guess known place]
  (reduce (fn [m [so-much rows]] (reduce (fn [m look] (update m look (fnil + 0.0) (* (double so-much) (double (place/first-look state memory rows look))))) m (keys (get rows [nil ::place/first])))) {}
          (lying-there state guess known place)))

(defn- told-ahead "The same if several senses tell of a place: [left tells looks], how much no other frame tells, how likely a look is by all that do, and which looks these know." [{:keys [memory] :as state} guess known place]
  (let [those (filter peek (lying-there state guess known place))]
    [(- 1.0 (double (reduce + 0.0 (map first those)))) (fn [look] (reduce (fn [p [so-much rows]] (+ (double p) (* (double so-much) (double (place/first-look state memory rows look))))) 0.0 those))
     (into #{} (mapcat #(keys (get (peek %) [nil ::place/first]))) those)]))

(defn arrival
  "What it takes that a place shows a look when the agent comes there, `:nats` as a
  function of the look, and which looks something is `:told` of there. If the place is
  new to its frame, other frames that may lie there tell what it shows, `:gain` is
  what that saves."
  [state guess [id at :as place]]
  (let [known (met state guess id)
        row (if (senses/several? state) (coming state guess place (senses/of-place state)) (coming guess place))
        nats (dearer state guess place row)]
    (if (contains? known at)
      {:nats #(nats % nil) :gain (constantly 0.0) :told (delay (told-of state guess place row))}
     (if (senses/several? state)
      (let [[left tells looks] (told-ahead state guess known place)
            gain (if (empty? looks) (constantly 0.0)
                     (fn [look] (let [base (Math/exp (- (double (nats look nil))))]
                                  (Math/log (+ (double left) (/ (double (tells look)) base))))))]
        {:nats #(- (double (nats % nil)) (double (gain %))) :gain gain :told (delay looks)})
      (let [others (foreseen state guess known place) left (- 1.0 (double (reduce + 0.0 (vals others))))
            gain (fn [look] (if (empty? others) 0.0 (Math/log (+ left (/ (double (get others look 0.0)) (place/anywhere state [nil ::place/first] look))))))]
        {:nats #(- (double (nats % nil)) (double (gain %))) :gain gain :told (delay (set (keys others)))})))))

(defn shows-there "How likely a place shows each look when the agent comes there, {look p}."
  [{:keys [together shows-cache has-lying?] :as state} {:keys [said usual last] :as guess} [id at :as place]]
  (if (or (nil? shows-cache) (senses/several? state)
          (and (seq said) (some #(= place (first %)) (keys said)))
          (and has-lying? (not (contains? (met state guess id) at))))
    (let [{:keys [nats told]} (arrival state guess place)] (likely-looks state @told nats))
    (let [t (together place) rows (get-in guess [:rows place] {}) last-v (get last place)
          k (if (and (nil? t) (empty? rows) (nil? last-v) (not has-lying?))
              [:empty id]
              (let [row (coming guess place) rules (rules-of state id)
                    u (place/usual-of (assoc state :usual usual :rules rules) usual rules (assoc (dissoc rows row) row {}))]
                [id (when t place) rows u last-v]))]
      (if-let [e (find @shows-cache k)]
        (val e)
        (let [{:keys [nats told]} (arrival state guess place)
              v (likely-looks state @told nats)]
          (vswap! shows-cache assoc k v)
          v)))))

(defn- sense-since
  "If `sense` was seen at `place` earlier in this visit, returns [was-v signals] where `signals` are the
  signals given while staying at `place` since that moment (or `[nil]` if the agent left and came back).
  nil if `sense` was never seen at `place` in this visit."
  [{:keys [trail] :as state} {:keys [way] :as guess} place sense]
  (let [n (min (count trail) (count way))]
    (loop [i (- n 2) sigs [] left? false]
      (when (>= i 0)
        (let [at-i (was-at state guess i)]
          (if (= at-i place)
            (let [shown-i (second (nth trail i))]
              (if (and (map? shown-i) (contains? shown-i sense))
                [(get shown-i sense) (if left? [nil] (vec (rseq sigs)))]
                (recur (dec i) (if left? sigs (conj sigs (first (nth trail (inc i))))) left?)))
            (recur (dec i) sigs true)))))))

(defn- evolve-sense
  "Distribution {v p} for a missing `sense` that was `was-v` at `place` before `signals`."
  [state guess place sense was-v signals]
  (let [met-v (disj (into #{was-v} (keep #(get % sense)) (met-there state guess place)) :other)
        others (max 1 (- (inc (long (senses/how-many state sense))) (count met-v)))
        step-dist (fn [dist sig]
                    (let [acc (reduce-kv
                                (fn [m cur p]
                                  (let [row (row-there (place/row {sense cur} sig nil) (lies guess))
                                        nats (dearer state guess place row)
                                        cands (conj met-v :other)
                                        raw (mapv (fn [v] [v (* (double p) (if (= :other v) others 1.0) (Math/exp (- (double (nats {sense v} nil)))))]) cands)
                                        tot (double (reduce + 0.0 (map second raw)))]
                                    (if (pos? tot)
                                      (reduce (fn [m [v w]] (update m v (fnil + 0.0) (* (double p) (/ (double w) tot)))) m raw)
                                      (update m cur (fnil + 0.0) p))))
                                {} dist)]
                      acc))]
    (reduce step-dist {was-v 1.0} signals)))

(defn filled-in
  "How likely what is there shows each look now that the guess has the agent at a place, {look p}. If some senses told
  nothing of it that is as they tell of it since they were last seen there in this visit, or at other times, and as what the others tell now goes with it."
  [state {:keys [last] :as guess} place]
  (let [look (get last place) missing (when (map? look) (remove (partial contains? look) (senses/of-place state)))]
    (if (empty? missing) {look 1.0}
        (let [row [nil ::place/first] told (delay (told-of state guess place row)) nats (memoize (let [nats (dearer state guess place row)] #(nats % nil)))]
          (reduce (fn [ways sense]
                    (if-let [[was-v sigs] (sense-since state guess place sense)]
                      (let [dist (evolve-sense state guess place sense was-v sigs)
                            all (for [[shown p] ways [v q] dist :when (pos? (double q))] [(assoc shown sense v) (* (double p) (double q))])
                            whole (double (reduce + 0.0 (map second all)))]
                        (into {} (map (fn [[l p]] [l (/ (double p) whole)])) (take 64 (sort-by (comp - second) all))))
                      (let [looks (disj (into #{} (keep #(get % sense)) @told) :other) others (max 1 (- (inc (long (senses/how-many state sense))) (count looks)))
                            all (for [[shown p] ways look (conj looks :other) :let [now (assoc shown sense look)]] [now (* (double p) (if (= :other look) others 1.0) (Math/exp (- (double (nats shown)) (double (nats now)))))])
                            whole (double (reduce + 0.0 (map second all)))]
                        (into {} (map (fn [[look p]] [look (/ (double p) whole)])) (take 64 (sort-by (comp - second) all))))))
                  {look 1.0} missing)))))

;; In the dark a guess goes on where a signal leads as it does in thought. What the place shows
;; where the agent is then is only asked once another signal is given there, or if somebody wants
;; to know: that is `:supposed`, and paid for. No row ever tells of it.

(defn may-show
  "The looks that a sense of the agent may tell after a signal by a guess, for what it `was`, {look p}, by
  a `row` of that as the frame calls it, `nats` telling what each takes."
  [{:keys [known] :as state} {:keys [frame at usual] :as guess} sense was [_ as-called :as row] nats]
  (let [place [frame at]] ; what anything tells that it may be, and all others as one
    (spread (senses/how-many state sense) (into #{was} (mapcat keys) (list* (place/came-of state (get-in guess [:rows place]) row) (place/came-of state (known place) row) (get usual [sense was as-called]) (map #(place/came-of state % row) (that-may-stand state guess place))))
            #(nats % nil))))

(defn- so-likely
  "How likely it is that a sense of the agent tells a look after a signal that it was not known to be
  able to, if it told an `:other` one before: none of `these`. That may be it, and then it stayed."
  [state sense look these nats]
  (let [by #(Math/exp (- (double (nats % nil)))) is (if (contains? these look) 0.0 (/ 1.0 (max 1.0 (- (inc (double (senses/how-many state sense))) (count these)))))]
    (+ (* is (by :other)) (* (- 1.0 is) (by look)))))

(defn goes-on
  "What the agent may have after a signal and what it had then, by a guess that supposes what it `has`,
  if not all that it ever had is told: [[all {sense look} how-likely {sense #{look ..}}] ..], `all` being
  all that this signal may go by. How likely each is counts in what it `:gets` and what is `:brought`."
  [{:keys [had gets brought] :as state} {:keys [frame at mine] :as guess} signal]
  (let [place [frame at] shows (shows-now guess place) sev? (senses/several-own? state)
        row-of (fn [of had] (row-there (place/row (into [shows] of) signal had) (lies guess)))]
    (for [[has p these] (or mine [[had 1.0 {}]]) :let [[all] (had-by (assoc state :had has) guess signal)
                                                      ordered (vec (senses/in-order (keys has)))
                                                      by-chance (reduce-kv (fn [p what value] (* (double p) (Math/exp (- (double ((dearer state guess place (row-of [what] all)) value nil)))))) p brought)]
          [now p these] (reduce (fn [ways sense]
                                  (let [was (get has sense) now (get gets sense)]
                                    (if-not sev?
                                      (let [row (row-of [sense was] (dissoc all sense)) nats (dearer state guess place row)]
                                        (if now (let [q (if (= :other was) (so-likely state sense now (get these sense #{}) nats) (Math/exp (- (double (nats now nil)))))] (map (fn [[has p these]] [(assoc has sense now) (* (double p) (double q)) (dissoc these sense)]) ways))
                                            (let [shows (may-show state guess sense was row nats) told (disj (set (keys shows)) :other)]
                                              (for [[has p these] ways [look q] shows]
                                                [(assoc has sense look) (* (double p) (double q)) (cond (not= :other look) (dissoc these sense) (= :other was) these :else (assoc these sense told))]))))
                                      (let [prevs (vec (take-while #(not= % sense) ordered))]
                                        (mapcat (fn [[has-after p these]]
                                                  (let [now-own (reduce (fn [m prev] (let [v (get has-after prev)] (if (and (some? v) (not= :other v)) (assoc m [::place/now prev] v) m))) {} prevs)
                                                        row (row-of [sense was] (merge (dissoc all sense) now-own))
                                                        nats (dearer state guess place row)]
                                                    (if now
                                                      (let [q (if (= :other was) (so-likely state sense now (get these sense #{}) nats) (Math/exp (- (double (nats now nil)))))]
                                                        [[(assoc has-after sense now) (* (double p) (double q)) (dissoc these sense)]])
                                                      (let [shows (may-show state guess sense was row nats) told (disj (set (keys shows)) :other)]
                                                        (for [[look q] shows]
                                                          [(assoc has-after sense look) (* (double p) (double q)) (cond (not= :other look) (dissoc these sense) (= :other was) these :else (assoc these sense told))])))))
                                                ways)))))
                                [[(reduce dissoc gets (keys has)) by-chance these]] ordered)]
      [all now p these])))

(defn once-gone-on
  "How surprising an outcome of the signal is where it was given, and what the agent may have then, as
  functions of the outcome, by the ways in which it `goes-on` and what `by` tells for each that the
  signal may go by. If nothing is `missing?` any more nothing is supposed."
  [ways by missing?]
  (let [whole (double (reduce + 0.0 (map #(nth % 2) ways))) by (into {} (map (fn [all] [all (by all)])) (distinct (map first ways)))
        with (fn [out p] (let [so (update-vals by (fn [nats] (Math/exp (- (double (nats out p))))))] (map (fn [[all has q these]] [has (* (/ (double q) whole) (double (so all))) these]) ways)))]
    [(if (next by) (fn [out p] (- (Math/log (likely-in-all (with out p))))) (val (first by)))
     (fn [out p] (when missing? (most-of (as-one-way (with out p)))))]))

(defn in-the-dark? "Whether a guess has it that nobody saw what the place shows where the agent is: nothing told of that, or only some senses, or what they told is not so." [{:keys [way]}] (nil? (peek way)))

(def unseen-too "What the row is called by that tells what a place shows once a signal was given there in the dark." [::place/from ::place/unseen])

(defn- as-if
  "The guess as if the place where it is shows this look now, which is so likely. A signal is given there, and nobody sees what for."
  [state {:keys [frame at last] :as guess} look p]
  (let [here [frame at] was (get last here) {:keys [last] :as now} (if (= unseen-too (peek (place/since was))) guess (left-as state guess here (place/reached was unseen-too)))]
    (-> now (paid (- (Math/log (double p)))) (assoc-in [:supposed here] [look (count (place/since (get last here))) []]))))

(defn from-the-dark "What a guess may be once a signal is given where it is in the dark." [state {:keys [frame at supposed] :as guess}]
  (let [here [frame at]] (mapv (fn [[look p]] (as-if state guess look p)) (if-let [[look] (get supposed here)] {look 1.0} (likelier (shows-there state guess here))))))

(defn- into-the-dark
  "What a guess may be once it came to a place in the dark. That is one, unless something may have changed
  there before that nobody saw."
  [state {:keys [frame at last supposed] :as guess}]
  (let [here [frame at]]
    (if-not (or (place/since (get last here)) (get supposed here)) [guess]
            (for [[was p] (likelier (by-now state guess here)) :let [[look n] (get-in was [:supposed here]) row [look nil] nats (dearer state was here row)]
                  [look q] (likelier (likely-looks state (told-of state was here row) #(nats % nil)))]
              (-> guess (paid (- (Math/log (* (double p) (double q))))) (assoc-in [:supposed here] [look n []]))))))

(defn- finding
  "What a guess may become once it sees what the place shows where it is. How much that takes is told
  by when it was there last. But it may be what a signal did that was given there in the dark, for so many `nats`."
  [state {:keys [frame at] :as guess} look may? & [nats]]
  (let [here [frame at] known (met state guess frame) as-told (fn [guess told] (cond-> (arrived state guess look told) nats (paid (- (double nats) (double told))) (get-in guess [:supposed here]) (update :supposed dissoc here)))]
    (if (or (contains? known at) (empty? known))
      (when (may? guess here) (let [guess (if nats guess (found-now state guess here look))] [(as-told guess (arriving state guess here look))]))
      (let [{told :nats :keys [gain]} (arrival state guess here) gain (double (gain look))
            there (cond-> (as-told (unmet state guess) (told look)) (not (zero? gain)) (assoc-in [:foretold here] gain))]
        (concat (when (may? guess here) [there]) (filter (fn [{:keys [frame at] :as laid}] (may? laid [frame at])) (known-again state guess there)))))))

(defn- still-the-other
  "What it takes that a place shows the look after a signal of a row, `nats` telling what an outcome takes. If only
  that it is some look that was never met there was `:supposed`, it may have been this one all along on any subset of senses."
  [state guess place [was] look nats]
  (let [ways (when (senses/unmet? was) (senses/all-along-ways state was look (met-there state guess place)))]
    (if-not (seq ways) (double (nats look nil))
            (- (double (fe/log-sum-exp (mapv (fn [[_ as-if p]] (- (Math/log (double p)) (double (nats as-if nil)))) ways)))))))

(defn- staying
  "What a guess may become if the signal let the agent stay, and it shows the look, or any if nobody
  sees that. `row` tells what came of the signal, `own-row` as its last piece has that, and `nats` what an outcome takes."
  [{:keys [saw?] :as state} {:keys [frame at] :as guess} [row own-row] nats look may?]
  (cond saw? (when (may? guess [frame at]) [(-> (gave state guess row look [own-row look] (nats look nil)) (showing look))])
        look (finding state (has-now state guess look) look may? (still-the-other state guess [frame at] row look nats))
        :else (map (fn [[look p]] (as-if state (has-now state guess look) look p)) (likelier (likely-looks state (told-of state guess [frame at] row) #(nats % nil))))))

(defn onward
  "What a guess may become if `signal` was followed by the look within the frame.
  `nats` tells what an outcome takes, and `may?` whether a guess may have the
  agent at a place now. Without a look nobody saw where it is."
  [{:keys [had] :as state} {:keys [at frame] :as guess} nats signal look may?]
  (let [own-row (place/row (shows-now guess [frame at]) signal had) row (row-there own-row (lies guess)) [to own] (step-to state guess signal)]
    (into [] (concat (staying state guess [row own-row] nats look may?)
                     (when (vector? to) (let [went (assoc (gave state guess row :step [own-row :step] (nats :step nil)) :at to :own own)] (if look (finding state went look may?) (into-the-dark state went))))))))

(defn- begins
  "The guess with the next piece, at a place. `open` tells what a new frame may
  be a part of."
  [guess frame at open]
  (cond-> (-> guess (assoc :frame frame :at at :own at) (update :pieces conj [frame {} nil]) (update-in [:sizes frame] (fnil inc 0)))
    open (assoc-in [:open frame] open)))

(defn- by-news
  "The memory with how often something new comes as a guess tells it by now: so
  many of its pieces are in frames that were new."
  [{:keys [size] :as memory} {:keys [sizes pieces]}]
  (let [n (double (get size :met 0)) times (count pieces) fresh (count (filter vector? (keys sizes)))]
    (update-in memory [:news :met] (fn [odds] (fe/belief (mapv (fn [p new] (- (+ (Math/log (double p)) (* fresh (Math/log (double new)))) (place/rising (+ n (double new)) times))) odds news))))))

(defn- choices
  "Where a way may lead that nothing is known of: `:each` {frame [places, how
  likely each]}, and `:new` how likely to none that is known, for each of the rules
  it may have. That is a frame of its own for now, `:open` tells how likely it is a
  part of which one, nil for none."
  [{:keys [memory rulesets been] :as state} {:keys [sizes pieces] :as guess}]
  (let [memory (by-news memory guess) n (+ (long (get-in memory [:size :met] 0)) (count pieces))
        each (into {} (for [id (distinct (concat (keys sizes) been))]
                        (let [ats (met state guess id)] [id [ats (dest (rules-of state id) memory n (+ (long (get-in memory [:frames id :size :met] 0)) (long (get sizes id 0))) (count ats))]])))
        had (frequencies (map #(:shape (rules-of state %)) (keys each)))]
    {:each each
     :new (mapv (fn [{:keys [names] :as rules}]
                  (let [parts (into {nil (* (dest links-only memory n nil 0) (Math/exp (- (which-rules state had rules))))} (when (seq names) (keep (fn [[id [_ p]]] (when (topology/same? rules (rules-of state id)) [id p])) each))) new (double (reduce + 0.0 (vals parts)))]
                    {:likely new :open (when (next parts) (update-vals parts #(/ (double %) new)))})) rulesets)}))

(defn- fresh
  "The frames that are new to a guess, one for all rules it may have: [[frame origin
  how-likely open] ..]."
  [{:keys [rulesets]} {:keys [pieces]} {:keys [new]}]
  (map-indexed (fn [i {:keys [likely open]}] [[:new (count pieces) i] (topology/origin (nth rulesets i)) likely open]) new))

(defn ways-on
  "Where a signal may lead if no step does, which leads `to` that place: the `choices`, with what came of the `row`
  so far, `:known`, and how much is `:left` for each place that no way was said to lead to.
  What leads back `here` did not lead on, and where a step leads it was the step, so these
  are `:none`. What was said of ways from here stays said, the others share the rest."
  [state {:keys [at frame said] :as guess} row to]
  (let [here [frame at] gone (place/came-of state (get-in guess [:rows here]) row) none (cond-> #{here} (vector? to) (conj [frame to]))
        {:keys [each] :as may-be} (choices state guess) before (filter vector? (keys gone)) now (fn [[id to]] (let [[ats p] (each id)] (if (contains? ats to) (double p) 0.0)))]
    (assoc may-be :known (merge (place/came-of state ((:known state) here) row) gone) :none none
           :left (/ (- 1.0 (double (reduce + 0.0 (map #(get said [here (place/led-by row) %] 0.0) before)))) (- 1.0 (double (reduce + 0.0 (map now (into none (map #(subvec % 1)) before)))))))))

(defn elsewhere
  "What a guess may become if the signal led to a place no step leads to, in this
  or another frame or in a new one. Those that cost more than `most` are left
  out. Without a look nobody saw where it is."
  [{:keys [had saw?] :as state} {:keys [at frame pieces cost] :as guess} nats signal look may? most]
  (when (< (double cost) (double most))
    (let [here [frame at] own-row (place/row (shows-now guess here) signal had) row (row-there own-row (lies guess)) most (double most) {:keys [each known none left] :as may-be} (ways-on state guess row (first (step-to state guess signal))) left (double left)
          ends (fn [[id [ats p] open]]
                 (let [p (* (double p) left) any (double (nats [:to id nil] p))] ; as any place that no way led to yet
                   (for [to ats :let [place [id to] out [:to id to]] :when (and (not (contains? none place)) (may? guess place))
                         :let [by-it (double (if (contains? known out) (nats out p) any)) so (+ (double cost) by-it)] :when (<= so most)
                         :let [went (if look (found-now state guess place look) guess) seen (if look (arriving state went place look) 0.0)] :when (<= (+ (- so (double cost)) (double (:cost went)) seen) most)
                         :let [there (begins (gave state (cond-> went saw? (update-in [:said [here (place/led-by row) out]] #(or % p))) row out [own-row [:to (count pieces) to]] by-it p) id to open)]
                         there (if look [(arrived state there look seen)] (into-the-dark state there))]
                     there)))]
      (mapcat ends (concat (for [[id at likely open] (fresh state guess may-be)] [id [[at] likely] open]) each)))))

(defn evidence
  "How surprising all guesses together are."
  ^double [guesses]
  (let [best (double (reduce min (map :cost guesses)))] (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double (:cost %)))) guesses)))))))

(defn both
  "What two that exclude each other cost together, in nats."
  ^double [a b]
  (let [a (double a) b (double b) best (min a b)] (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

(defn what-counts "All of a guess that later prices are made of. Most have nothing `:supposed` or `:as`." [{:keys [supposed] as-map :as :as guess}]
  (cond-> ((juxt :rows :pieces :sizes :places :last :frame :at :own :said :open :foretold) guess)
    (seq supposed) (conj supposed)
    (seq as-map) (conj as-map)))

(defn- merged
  "The guesses with those as one that are the same in all that later prices are
  made of. They came about in different ways, so each counts: together they are
  as likely as all of them."
  [guesses]
  (let [has (fn [{:keys [mine cost]} least] (map (fn [way] (update way 1 #(* (double %) (Math/exp (- (double least) (double cost)))))) mine))
        one (fn [guesses] (reduce (fn [a b] (let [{:keys [cost mine] :as best} (if (<= (double (:cost a)) (double (:cost b))) a b)]
                                              (cond-> (assoc best :cost (both (:cost a) (:cost b)) :prior (both (:prior a) (:prior b))) mine (assoc :mine (most-of (as-one-way (mapcat #(has % cost) [a b]))))))) guesses))]
    ;; few are at the same place after as many pieces, so few are looked at closely
    (into [] (mapcat (fn [some] (if (next some) (map one (vals (group-by what-counts some))) some)))
          (vals (group-by (juxt :frame :at (comp count :pieces) (comp count :rows)) guesses)))))

(def far "How far behind the best one a guess may be, in nats: one in 20 000." 10.0)

(defn likeliest [guesses most]
  (let [guesses (merged guesses) best (double (reduce min (map :cost guesses)))]
    (->> guesses (filter #(< (- (double (:cost %)) best) (double far))) (sort-by #(Math/round (* 1.0e9 (double (:cost %))))) ; rounding is not to tell which of two alike is kept
         (take most) (mapv #(update % :cost - best)))))

(defn found-at
  "The guesses when the agent finds itself somewhere, if what is told is so: at any place of any frame,
  or in a new one. It may have been in the dark for `so-long` before that, and still is if only the agent shows something."
  [state look so-long]
  (let [[took usual] (place/found-with state (:gets state)) none {:rows {} :last {} :pieces [] :way (vec (repeat so-long nil)) :sizes {} :places {} :said {} :usual usual} s state {:keys [each] :as may-be} (choices s none)
        at (fn [id at p open] (let [nats (- (double took) (Math/log (double p))) guess (begins (assoc none :cost nats :prior nats) id at open)] (if look [(arrived s guess look (arriving s guess [id at] look))] [(update guess :way conj nil)])))]
    (into [] cat (concat (for [[id to likely open] (fresh s none may-be)] (at id to likely open)) (for [[id [ats p]] each to ats] (at id to p nil))))))

;; ------------------------------------------------------------ what places are called

;; A place is called by its frame and a number that it keeps (`topology/no-cells`), and a frame by
;; the oldest number in it. Which place a number is of is read off what is filed and goes with all
;; that is found out later: what turns out to be one place has the older of two names, and by the
;; other one, or by any moment there, it is found as well. Where the agent never was, a place is
;; called by a number and the way from there, [number signals]. That is no name, only what is asked for.

(defn- led-by "Where signals lead from a place by what a guess knows places to show, nil if the rules do not lead there any more."
  [{:keys [along-cache] :as state} guess [frame at] way]
  (when frame
    (let [rules (rules-of state frame)
          to (if (or (nil? along-cache) (topology/guarded? rules))
               (topology/along (as-shown state guess frame) at way)
               (let [k [(:shape rules) (:rules rules) at way]]
                 (if-let [e (find @along-cache k)]
                   (val e)
                   (let [v (topology/along rules at way)]
                     (vswap! along-cache assoc k v)
                     v))))]
      (when to [frame to]))))

(defn place-of "The place that a number is of by a guess, nil if it is not known any more." [{:keys [cells] :as state} guess id]
  (if-let [[from way] (get-in cells [:ways id])] (led-by state guess (place-of state guess from) way) (at-moment state guess id)))

(defn numbers
  "What all frames and places are called, {[frame] number [frame place] number}, as a function of which guess
  that is by, nil for none."
  [{:keys [cells guesses] :as state}]
  (memoize (fn [k] (let [guess (when k (nth guesses k)) {:keys [cell->key key->cell]} (topology/corresponding cells (partial place-of state guess))]
                     (reduce (fn [called id] (let [frame (some-> (cell->key id) (subvec 0 1))] (cond-> called (and frame (not (called frame))) (assoc frame id)))) key->cell (topology/all-ids cells))))))

(defn name-of
  "What a place is called, `first-at` telling all numbers there are. `reached` is a
  way there, if the rules tell of none from where the frame began."
  [{:keys [way-from-cache] :as state} guess first-at [frame at :as place] reached]
  (let [began (first-at [frame])]
    [began (or (first-at place)
               (if-let [way (when began
                              (let [rules (rules-of state frame)
                                    from-at (peek (place-of state guess began))]
                                (if (or (nil? way-from-cache) (topology/guarded? rules))
                                  (topology/way-from rules from-at at)
                                  (let [k [(:shape rules) (:rules rules) from-at at]]
                                    (if-let [e (find @way-from-cache k)]
                                      (val e)
                                      (let [v (topology/way-from rules from-at at)]
                                        (vswap! way-from-cache assoc k v)
                                        v))))))]
                 [began way]
                 reached))]))

(defn named "The place that has a name, as a moment or as `name-of` gives it, nil if it is not known any more." [state guess name]
  (let [cell (if (vector? name) (peek name) name)]
    (cond (vector? cell) (let [[from way] cell] (led-by state guess (place-of state guess from) way))
          (vector? name) (place-of state guess cell)
          :else (at-moment state guess name))))

(defn name-now "What a place that has a name (`named`) is called by a guess, `first-at` telling all numbers there are." [state guess first-at name]
  (when-let [place (named state guess name)] (name-of state guess first-at place (when (vector? name) (peek name)))))
