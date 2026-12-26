(ns holon.columns.frames
  "The world as frames and nothing else (#166). A room, a door, a called
  function: each is a frame, kept as what came of signals at its places.

  What a place tells is a table {[look signal] {outcome times}}: while it showed
  this look the signal came, and then the agent had gone on, `:went`, or was at
  a place of some frame no step leads to, `[:to piece place]`, or was still
  there and the place showed that look. `[nil :first]` is what it showed
  when the agent came for the first time in a visit, `[look nil]` what it showed
  when the agent came back to it.

  A frame is {coordinates table}. What stands at a place is a frame as well,
  whose places are the looks. It has no grid, so there is one table, at `nil`.
  Nothing else tells the two apart, and all that is done to frames is done to
  both by the same functions.

  One question decides everything: in which frame is this least surprising, or
  in a new one (`filed`). It is asked of a visit and of what a place tells.
  What a place does not tell yet, the frame that stands there does, and what
  that does not tell, all frames together do (`chance`).

  Where a signal leads into another frame, one piece ends and the next begins.
  The way there names the piece that began and where, not the frame, so it stays
  true when that piece is filed elsewhere (`resolved`). What stands at a place
  only tells that the agent was gone, not where to: the next one like it may
  lead somewhere else."
  (:require [holon.columns.looks :as looks]
            [holon.columns.relations :as relations]))

(def ^:private room "How many guesses there is room for." 64)

(defn- none [] {:frames {} :with {} :where {} :next 0 :size 0 :alike 0.85 :doubts [0.25 0.25 0.25 0.25] :news [0.9 0.09 0.009 0.001]})

(def nothing
  {:looks looks/nothing :moves {}
   :rooms (none) ; visits in frames with a grid
   :things (none) ; what places tell, in frames without one
   :before (none) ; the same as it was before the visit
   :usual {} ; {signal {kind times}}
   :guesses [] :visit 0
   :surprise 0.0 ; of all steps, one after the other
   :log [] :next-fit 16})

;; ------------------------------------------------------------------- tables

(defn- plus
  "The table with what `rows` tell, or without it if `sign` is -1."
  [table rows sign]
  (reduce-kv (fn [table row outs]
               (let [now (reduce-kv (fn [o out n] (let [c (+ (long (get o out 0)) (* (long sign) (long n)))] (if (zero? c) (dissoc o out) (assoc o out c)))) (get table row {}) outs)]
                 (if (empty? now) (dissoc table row) (assoc table row now))))
             table rows))

(defn- total ^double [outs] (double (reduce-kv (fn [sum _ n] (+ (long sum) (long n))) 0 (or outs {}))))

(defn- gone? "Whether the agent was at another place then." [out] (or (= out :went) (vector? out)))

(defn- kind
  "What an outcome is, whatever the look."
  [[look _] out]
  (cond (= out :went) :went (vector? out) :link (= out look) :same :else :other))

(defn- anywhere
  "How likely an outcome is as far as nothing is known but what usually comes of
  the signal. Where the agent went if it is gone, is another question (`how`)."
  ^double [{:keys [usual] :as state} [_ signal :as row] out]
  (let [known (double (count (get-in state [:looks :looks])))]
    (if (= signal :first)
      (/ 1.0 (inc known)) ; as any look, or one never met
      (let [came (get usual signal {}) kinds (if signal 3.0 2.0) k (kind row out)
            n (if (gone? out) (+ (long (get came :went 0)) (long (get came :link 0))) (long (get came k 0)))
            p (/ (+ (double n) (/ 1.0 kinds)) (+ (total came) 1.0))]
        (if (= k :other) (/ p (max 1.0 known)) p))))) ; as any but the one it was, or one never met

(defn- how
  "How likely it was a step on the grid, or a way to somewhere else, given that
  the agent was gone."
  ^double [{:keys [usual moves]} signal out]
  (let [link? (vector? out) {:keys [went link] :or {went 0 link 0}} (get usual signal)]
    (cond (not (contains? moves signal)) (if link? 1.0 0.0)
          :else (/ (+ (double (if link? link went)) 0.5) (+ (double went) (double link) 1.0)))))

(def ^:private doubts "How much a first time may leave open. How likely each is, is learned." [0.001 0.01 0.1 1.0])

(defn- rising
  "log of x (x + 1) .. for so many."
  ^double [x times]
  (let [times (long times) x (double x)] (loop [i 0 p 1.0 sum 0.0] (if (= i times) (+ sum (Math/log p)) (if (< p 1.0e200) (recur (inc i) (* p (+ x i)) sum) (recur i 1.0 (+ sum (Math/log p))))))))

(defn- run-of
  "How likely the outcomes of a row are, one after the other, if `known` came of
  it before."
  [known outs base doubt]
  (let [doubt (double doubt)]
    (Math/exp (first (reduce-kv (fn [[sum n] out times]
                                  (let [open (* doubt (double (base out))) had (double (get known out 0)) n (double n)]
                                    [(+ (double sum) (rising (+ had open) times) (- (rising (+ n doubt) times))) (+ n (long times))]))
                                [0.0 (total known)] outs)))))

(defn- run-cost
  "How surprising the outcomes of a row are after `known`, in a level. `base`
  tells how likely one is if nothing is known."
  ^double [level known outs base]
  (let [base (memoize base)]
    (- (Math/log (max 1.0e-300 (double (reduce + 0.0 (map #(* (double %2) (run-of known outs base %1)) doubts (:doubts level)))))))))

(def ^:private news "How often something new may come, against one that came once." [0.1 1.0 10.0 100.0])

(defn- naming
  "What it takes to say which frame of a level it is, of `size` pieces, or a new
  one. `n` pieces are in frames that it may be. If there are none it is new, and
  nothing has to be said."
  ^double [level n size]
  (if (zero? (long n)) 0.0
      (- (Math/log (double (reduce + 0.0 (map (fn [w new] (* (double w) (/ (double (or size new)) (+ (double n) (double new))))) (:news level) news)))))))

(defn- likely
  "How likely each of some is, by the logarithms."
  [logs]
  (let [best (double (reduce max logs)) odds (mapv #(Math/exp (- (double %) best)) logs) all (double (reduce + odds))] (mapv #(/ (double %) all) odds)))

(defn- doubting
  "The level with how likely each doubt is by all runs of outcomes, [[outs base]
  ..]. Places of a room hardly ever contradict themselves, but things that are
  alike may."
  [level runs]
  (assoc level :doubts
         (likely (reduce (fn [sums [outs base]]
                           (if (< 1.0 (total outs))
                             (let [base (memoize base)] (mapv (fn [sum doubt] (+ (double sum) (Math/log (max 1.0e-300 (run-of nil outs base doubt))))) sums doubts))
                             sums)) ; once tells nothing
                         (mapv (constantly 0.0) doubts) runs))))

(defn- either
  "A part of a frame is as the frame has it, as often as `alike` says, or
  something else is there. Both are given in nats."
  ^double [alike as-told other]
  (let [a (- (double as-told) (Math/log (double alike))) b (- (double other) (Math/log (- 1.0 (double alike)))) best (min a b)]
    (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

;; ------------------------------------------------------------- one way to file

(defn- on [at shift] (if shift (mapv + at shift) at))
(defn- off [at shift] (if shift (mapv - at shift) at))
(defn- moved [piece shift] (if shift (update-keys piece #(on % shift)) piece))
(defn- with [frame piece sign] (reduce-kv (fn [f at rows] (let [t (plus (get f at {}) rows sign)] (if (empty? t) (dissoc f at) (assoc f at t)))) frame piece))

(defn- shown
  "All looks in a table: the places of a frame without a grid."
  [table]
  (reduce-kv (fn [s [look _] outs] (into (if look (conj s look) s) (remove gone?) (keys outs))) #{} table))

;; ------------------------------------------------------------- where ways lead

(defn- counts-as [rows as] (update-vals rows (fn [outs] (if (some vector? (keys outs)) (reduce-kv (fn [m out n] (if-let [out (if (vector? out) (as out) out)] (update m out (fnil + 0) n) m)) {} outs) outs))))

(defn- plain "The rows as what stands there tells them: the agent was gone, wherever it went." [rows] (counts-as rows (constantly :went)))

(defn- resolved
  "The rows with where ways lead by what is filed now, `[:to frame place]`. A way
  into a piece that is not filed tells nothing."
  [{:keys [where whole]} rows]
  (counts-as rows (fn [[_ key at]] (when-let [[id shift] (get (or whole where) key)] [:to id (on at shift)]))))

(defn- dest
  "How likely a way leads to a certain place of a frame, if nothing is known of
  it: by how many of all `n` pieces the frame has, `size`, and to any of the
  places that are `known` of it or to one more, if it can have more."
  ^double [{:keys [moves]} level n size known]
  (/ (Math/exp (- (naming level n size))) (max 1.0 (+ (double known) (if (empty? moves) 0.0 1.0)))))

(defn- into-filed
  "How likely a way leads to a certain place of a frame, as all is filed now. The
  piece it comes from is one more than there are."
  ^double [state level id]
  (let [{:keys [table size]} (get-in level [:frames id])] (dest state level (inc (long (:size level))) size (count table))))

(defn- way
  "How likely it is that the agent went like that, once it is gone. `to` tells
  how likely a place is."
  ^double [state to [_ signal :as row] out]
  (if (vector? out) (* (how state signal out) (double (to row out))) (how state signal out)))

(defn- usually
  "How likely an outcome is at a place in a frame with a grid if nothing is
  known."
  ^double [state to row out]
  (if (gone? out) (* (anywhere state row out) (way state to row out)) (anywhere state row out)))

(defn- lays
  "The ways to lay a piece on a frame, those that agree in most places first. A
  frame holds together, so they have to have a place in common. Without a grid
  there is only one."
  [frame looks-of piece]
  (if (contains? frame nil)
    (when (some (get looks-of nil) (shown (get piece nil))) [nil])
    (let [at-look (reduce-kv (fn [m at looks] (reduce (fn [m look] (update m look (fnil conj []) at)) m looks)) {} looks-of)]
      (->> (for [[at rows] piece look (shown rows) to (at-look look)] (mapv - to at))
           frequencies (sort-by (comp - val)) (take 4) (mapv key)))))

(defn- row-parts
  "How surprising what a place tells is in a frame without a grid. Its parts are
  the signals at its looks. What it has not got, or has otherwise, goes as is
  usual. What is seen first calls up the frames that have it, so it is told
  before it is asked which one it is."
  ^double [state level table rows]
  (reduce-kv (fn [sum row outs]
               (let [base #(anywhere state row %) other (run-cost level nil outs base) known (get table row)]
                 (+ (double sum) (if (and known (not= :first (peek row))) (either (:alike level) (run-cost level known outs base) other) other))))
             0.0 rows))

(defn- fits
  "The frames a piece may belong to, and how it lies there: [[nats id shift] ..],
  with `:new` for a new one. `cost` tells how surprising the piece is in a frame,
  and `said` what it takes to say that it is there, if a way led to it."
  [{:keys [frames size with] :as level} cost piece & [said]]
  (let [some-of (into #{} (comp (mapcat (comp shown val)) (mapcat with)) piece) all (reduce + 0 (map #(get-in frames [% :size]) some-of))]
    (into [[(+ (double (cost level {} piece)) (double (if said (said :new nil) (naming level all nil)))) :new nil]]
          (for [id some-of :let [{:keys [table size looks]} (frames id)] shift (lays table looks piece)]
            [(+ (double (cost level table (moved piece shift))) (double (if said (said id shift) (+ (naming level all size) (Math/log (count table)))))) id shift]))))

(defn- in-things
  "How surprising a piece without a grid is in a frame."
  [state]
  (fn [level table piece] (row-parts state level (get table nil) (get piece nil))))

(declare taken-out)

(defn- standing-cost
  "How surprising what a place tells is if nothing is known but the things there
  are. `key` is what it was filed as itself, which is no proof."
  ^double [state things key rows]
  (let [costs (map first (fits (taken-out things key) (in-things state) {nil rows})) best (double (reduce min costs))]
    (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) costs)))))))

(defn- place-cost
  "How surprising the rows of a place are if the frame has `known` there. Else
  something else stands there, that is a thing as any other. `other` gives the
  nats of that, `to` tells how likely a way leads to a place."
  ^double [state level to other known rows]
  (let [sum (fn [cost] (reduce-kv (fn [sum row outs] (+ (double sum) (double (cost row outs)))) 0.0 rows))
        went (fn [row outs] (let [ways (into {} (filter (comp gone? key)) outs)] (if (empty? ways) 0.0 (run-cost level nil ways #(way state to row %)))))
        else (+ (double (other (plain rows))) (double (sum went)))]
    (if known (either (:alike level) (sum (fn [row outs] (run-cost level (get known row) outs #(usually state to row %)))) else) else)))

(defn- in-rooms
  "How surprising a visit is in a frame with a grid. Its parts are the places."
  [state other]
  (fn [level table piece]
    (let [to (memoize (fn [_ [_ id]] (into-filed state level id)))]
      (reduce-kv (fn [sum at rows] (+ (double sum) (place-cost state level to (partial other at) (when-let [known (get table at)] (resolved level known)) (resolved level rows)))) 0.0 piece))))

(defn- indexed
  "The level with which frames have a look, `:with` {look #{id}}."
  [level id was now]
  (update level :with (fn [with]
                        (let [was (into #{} (mapcat val) was) now (into #{} (mapcat val) now)]
                          (as-> with w
                            (reduce (fn [w look] (let [ids (disj (get w look) id)] (if (empty? ids) (dissoc w look) (assoc w look ids)))) w (remove now was))
                            (reduce (fn [w look] (update w look (fnil conj #{}) id)) w (remove was now)))))))

(defn- changed [level id piece sign]
  (let [{:keys [table looks size]} (get-in level [:frames id]) now (with (or table {}) piece sign)
        looks' (reduce (fn [m at] (if-let [t (get now at)] (assoc m at (shown t)) (dissoc m at))) (or looks {}) (keys piece))]
    (-> level (assoc-in [:frames id] {:table now :size size :looks looks'}) (indexed id looks looks'))))

(defn- taken-out [{:keys [where] :as level} key]
  (if-let [[id shift piece] (get where key)]
    (let [level (-> level (update :where dissoc key) (update :size dec))]
      (if (= 1 (get-in level [:frames id :size]))
        (-> level (indexed id (get-in level [:frames id :looks]) {}) (update :frames dissoc id))
        (-> level (changed id (moved piece shift) -1) (update-in [:frames id :size] dec))))
    level))

(defn- put-in [level key id shift piece]
  (let [id' (if (= id :new) (:next level) id)]
    (-> level (assoc-in [:where key] [id' shift piece]) (update :size inc) (cond-> (= id :new) (update :next inc))
        (changed id' (moved piece shift) 1) (update-in [:frames id' :size] (fnil inc 0)))))

(defn- entries
  "From where a way led into pieces: {piece [piece place row place-in-it]}."
  [where]
  (into {} (for [[from [_ _ piece]] where [at rows] piece [row outs] rows out (keys outs) :when (vector? out) :let [[_ key to] out]] [key [from at row to]])))

(defn- way-in
  "The row of the place a way led from into a piece, as it is filed now."
  [level [from at row]]
  (let [[id shift] (get-in level [:where from])] (get (resolved level (select-keys (get-in level [:frames id :table (on at shift)]) [row])) row)))

(defn- said
  "What it takes to say where a piece is that a way led into: that this is where
  the way leads."
  [{:keys [state entry]} level key]
  (when-let [[_ _ row to :as from] (get entry key)]
    (let [known (way-in level from)]
      (fn [id shift] (run-cost level known {[:to id (on to shift)] 1} #(usually state (fn [_ [_ id]] (into-filed state level id)) row %))))))

(defn- filed
  "Files a piece in the frame that is least surprised by it, or in a new one.
  `asks` has the `:cost` for each piece, and the `:entry` of those that a way led
  into."
  [asks level key piece]
  (let [level (taken-out level key) [_ id shift] (apply min-key first (fits level ((:cost asks) key) piece (said asks level key)))] (put-in level key id shift piece)))

(defn- together
  "How much less surprising all is with two frames as one, the second laid on
  the first. `came` tells how many pieces of a frame no way led into."
  ^double [cost level came [i a] [j b] shift]
  (let [ways (fn [^long n] (reduce + 0.0 (map #(Math/log (double %)) (range 1 n)))) n (long (came i)) m (long (came j))]
    (- (+ (double (cost level {} (:table b))) (double (ways (+ n m))))
       (+ (double (cost level (:table a) (moved (:table b) shift))) (double (ways n)) (double (ways m)) (Math/log (count (:table a))) (Math/log (double (reduce + (map * (:news level) news))))))))

(defn- one-by-one
  "What each piece found when it was filed where it is, one after the other:
  [piece, level by then, what may tell of it, how it lies there, pieces in frames
  it might have been, those in its own]. If a way was known to lead there,
  nothing was left to say."
  [{:keys [entry]} {:keys [where] :as level}]
  (loop [[[key [id shift piece]] & more] (sort-by (comp str first) where) level (assoc (merge (none) (select-keys level [:alike :doubts :news])) :whole where) out []]
    (if (nil? key) out
        (let [{:keys [table size] :or {table {}}} (get-in level [:frames id]) laid (moved piece shift) [_ _ _ to :as from] (get entry key)
              n (cond (nil? from) (reduce + 0 (map #(get-in level [:frames % :size]) (into (if size #{id} #{}) (comp (mapcat (comp shown val)) (mapcat (:with level))) piece)))
                      (< 1 (long (get (way-in level from) [:to id (on to shift)] 0))) 0
                      :else (:size level))]
          (recur more (put-in level key id shift piece) (conj out [key level table laid n size]))))))

(defn- all-surprise
  "How surprising all pieces are where they are filed, one after the other."
  ^double [{:keys [cost entry] :as asks} level]
  (reduce (fn [sum [key by-then table laid n size]] (+ (double sum) (double ((cost key) by-then table laid)) (if (entry key) 0.0 (+ (naming level n size) (Math/log (max 1 (count table))))))) 0.0 (one-by-one asks level)))

(defn- learned
  "The level with how much holds of what is alike, and how often there was a new
  one where it might have been a known one, as far as what is filed tells. The
  fewer frames the better, until that tells otherwise."
  [{:keys [cost] :as asks} level]
  (let [found (one-by-one asks level) shares [0.5 0.9 0.99 0.999]
        costs (fn [alike] (- (double (reduce (fn [sum [key by-then table laid]] (if (empty? table) sum (+ (double sum) (double ((cost key) (assoc by-then :alike alike) table laid))))) 0.0 found))))]
    (assoc level :alike (reduce + (map * shares (likely (map costs shares))))
           :news (likely (map (fn [new] (reduce (fn [sum [_ _ _ _ n size]] (if (zero? (long n)) sum (+ (double sum) (Math/log (/ (if size 1.0 (double new)) (+ (double n) (double new))))))) (- (Math/log (double new))) found)) news)))))

(defn- joined
  "Frames that are one after all are made one, as long as that helps."
  [{:keys [cost entry] :as asks} level]
  (let [frames (:frames level) one-of (into {} (map (fn [[key [id]]] [id key])) (:where level)) came (frequencies (map (comp first val) (remove (comp entry key) (:where level)))) came #(get came % 0)
        ways (for [[i a] frames [j b] frames :when (and (not= i j) (<= (long (:size b)) (long (:size a)))) shift (lays (:table a) (:looks a) (:table b))] [(together (cost (one-of j)) level came [i a] [j b] shift) i j shift])
        [gain i j shift] (when (seq ways) (apply max-key first ways))]
    (if-not (and gain (< 1.0e-9 (double gain)))
      level
      (let [now (reduce (fn [level [key [_ own piece]]] (put-in (taken-out level key) key i (if own (on own shift) shift) piece))
                        level (filter #(= j (first (val %))) (:where level)))]
        (if (< (all-surprise asks now) (- (all-surprise asks level) 1.0e-9)) (recur asks now) level)))))

(defn- settled
  "Asks for each piece again where it belongs, as if it had not been filed, for
  the frames whether they are one, and how much what is alike is alike. All is
  filed from nothing as well, and from each in a frame of its own: what was
  mixed up does not come apart one by one."
  [asks level]
  (let [pieces (sort-by (comp str key) (update-vals (:where level) peek))
        pass (fn [level] (joined asks (reduce (fn [level [key piece]] (filed asks level key piece)) level pieces)))
        same (fn [level] (into #{} (map set) (vals (group-by #(first (get-in level [:where %])) (keys (:where level))))))
        from (fn [level] (loop [level (learned asks level) n 0] (let [now (learned asks (pass level))] (if (or (= n 5) (= (same now) (same level))) now (recur now (inc n))))))
        empty (merge level (select-keys (none) [:frames :with :where :size]))
        apart (joined asks (learned asks (reduce (fn [level [key piece]] (put-in level key :new nil piece)) empty pieces)))]
    (second (reduce (fn [[best _ :as a] level] (let [cost (double (all-surprise asks level))] (if (< cost (- (double best) 1.0e-9)) [cost level] a))) [##Inf level] (map from [level empty apart])))))

;; ------------------------------------------------------- what stands at a place

(defn- standing
  "What may stand at a place that tells `rows`, [[table probability] ..]. The
  place itself is not asked, it has told already."
  [state key rows]
  (let [things (taken-out (:things state) key) all (fits things (in-things state) {nil rows}) best (double (reduce min (map first all)))
        odds (mapv (fn [[c id]] [id (Math/exp (- best (double c)))]) all) sum (double (reduce + (map second odds)))]
    (mapv (fn [[id w]] [(get-in things [:frames id :table nil] {}) (/ (double w) sum)]) odds)))

(defn- chance
  "How likely an outcome is at a place that tells `rows`. `to` tells how likely a
  way leads to a place."
  ^double [state to rows stands row out]
  (let [any (anywhere state row out) alike (double (get-in state [:things :alike])) left (if (gone? out) (way state to row out) 1.0) told (if (gone? out) :went out)
        ;; the doubts as likely as they are by what came of the row
        of (fn [outs out base usual] (let [n (total outs) ws (map #(* (double %2) (run-of nil (or outs {}) usual %1)) doubts (get-in state [:things :doubts])) all (double (reduce + 0.0 ws))]
                                       (reduce + 0.0 (map (fn [d w] (* (/ (double w) all) (/ (+ (double (get outs out 0)) (* (double d) (double base))) (+ n (double d))))) doubts ws))))]
    (of (get rows row) out
        (* left (double (reduce (fn [sum [table w]] (+ (double sum) (* (double w) (+ (* alike (double (of (get table row) told any #(anywhere state row %)))) (* (- 1.0 alike) any))))) 0.0 stands)))
        #(usually state to row %))))

;; -------------------------------------------------------------------- guesses

;; A guess is a way through frames: at which place of which `:frame` the agent is,
;; what each place told in this visit, `:rows` {[frame place] rows}, and the
;; `:pieces` it is cut into, a new one wherever a way led elsewhere: [frame rows
;; shift], with the places as the piece has them, and how it lies in the frame. A
;; frame that is new to it is [:new k] after the first piece in it, until it is filed.
;; What usually comes of a signal, `:usual`, is counted by each for itself. Were it
;; told by the best one, that would make itself more likely than the others.

(defn- known-at
  "What is filed of a place."
  [{:keys [rooms]} [id at]]
  (some->> (get-in rooms [:frames id :table at]) (resolved rooms)))

(defn- guess-cost
  "How surprising it is what a guess has of a place, by what was known before
  the visit. What was filed since is taken from the best guess, which would
  prove itself right."
  ^double [{:keys [rooms before nats known] :as state} {:keys [said usual]} place rows]
  (let [usual (select-keys usual (map peek (keys rows))) state (assoc state :usual usual) ways (into {} (for [[row outs] rows out (keys outs) :when (vector? out)] [[row out] (get said [place row out])])) told (if known (known place) (known-at state place))
        cost (fn [told rows ways] (place-cost state rooms (fn [row out] (get ways [row out])) (if nats #(nats usual %) #(standing-cost state before nil %)) told rows))]
    (if-let [asked (:asked state)] (asked cost usual told rows ways) (cost told rows ways))))

(defn- more
  "What the guess has of a place with one more outcome: [rows nats]."
  [state guess place row out]
  (let [rows (update-in (get-in guess [:rows place] {}) [row out] (fnil inc 0))] [rows (guess-cost state guess place rows)]))

(defn- so-far
  "How surprising it is what the guess has of a place, by what is known now. More
  may be known than when it came, and that is no news."
  ^double [state guess place]
  (if-let [rows (get-in guess [:rows place])] (double (guess-cost state guess place rows)) 0.0))

(defn- told
  "The guess once this came where it is. `as` is how the piece has it."
  [state {:keys [frame at pieces] :as guess} row out as]
  (let [place [frame at] [rows cost] (more state guess place row out)]
    (-> guess (update :cost + (- (double cost) (so-far state guess place))) (assoc-in [:rows place] rows) (cond-> (not= :first (peek row)) (update-in [:usual (peek row) (kind row out)] (fnil inc 0)))
        (update-in [:pieces (dec (count pieces)) 1 (off at (peek (peek pieces))) row as] (fnil inc 0)))))

(defn- asking
  "The state for as long as nothing is learned: what may stand at places that
  tell the same is asked once, and so is what guesses agree on."
  [{:keys [before] :as state}]
  (let [asked (volatile! {})]
    (assoc state :nats (memoize (fn [usual rows] (standing-cost (assoc state :usual usual) before nil rows))) :known (memoize #(known-at state %))
           :asked (fn [cost usual & rest] (let [key [usual rest]] (or (get @asked key) (let [c (apply cost rest)] (vswap! asked assoc key c) c)))))))

(defn- weighed
  "The guesses by all that is known now: each is a piece as any other. What was
  thought of a step when it was taken counts no more."
  [state guesses]
  (let [state (asking state)] (mapv (fn [{:keys [rows prior] :as g}]
                                       (assoc g :cost (reduce-kv (fn [sum place rows] (+ (double sum) (guess-cost state g place rows))) (double prior) rows)))
                                     guesses)))

(defn- coming "The row of a place that tells what is shown when the agent comes there." [{:keys [last]} place] (if-let [was (get last place)] [was nil] [nil :first]))

(defn- arrived [state {:keys [frame at] :as guess} look]
  (-> (told state guess (coming guess [frame at]) look look) (assoc-in [:last [frame at]] look) (update-in [:places frame] (fnil conj #{}) at)))

(defn- met
  "The places a guess knows of a frame."
  [{:keys [rooms]} {:keys [places]} id]
  (into (get places id #{}) (keys (get-in rooms [:frames id :table]))))

(defn- unmet
  "The guess at a place that is new to its frame. A new frame may be a part of
  another one that was not seen yet, `:open` tells how likely of which. This might
  have been any place that is known of that one, or one more. Here it is one more."
  [state {:keys [frame open] :as guess}]
  (reduce-kv (fn [guess part odds]
               (let [other (fn [id] (cond (nil? id) nil (= part frame) id (= id frame) part)) left (into {} (map (fn [[id p]] [id (if-let [o (other id)] (/ (double p) (inc (count (met state guess o)))) p)])) odds)
                     all (double (reduce + 0.0 (vals left))) nats (- (Math/log all))]
                 (-> guess (assoc-in [:open part] (update-vals left #(/ (double %) all))) (update :cost + nats) (update :prior + nats))))
             guess open))

(defn- laid
  "The guess with one of its frames laid on another, for as much as it takes to
  say so. The pieces stay what they are, so what leads to them does too, and what
  was said stays said. What is known there, or was found by both, is weighed
  again."
  [state {:keys [frame at pieces last rows said sizes places open] :as guess} from to shift nats]
  (let [over (fn [[id at :as place]] (if (= id from) [to (on at shift)] place)) led (fn [out] (if (vector? out) (into [:to] (over (subvec out 1))) out))
        rows' (reduce-kv (fn [m place rows] (update m (over place) #(plus (or % {}) (update-vals rows (fn [outs] (reduce-kv (fn [o out n] (update o (led out) (fnil + 0) n)) {} outs))) 1))) {} rows)
        latest (fn [[id at]] (reduce-kv (fn [n k [frame piece own]] (if (and (= id frame) (contains? piece (off at own))) k n)) -1 pieces))
        last' (reduce-kv (fn [m [id :as place] look] (if (= id from) (let [there (over place)] (if (< (long (latest there)) (long (latest place))) (assoc m there look) m)) m))
                         (into {} (remove #(= from (first (key %)))) last) last)
        new (merge guess {:rows rows' :last last' :said (into {} (map (fn [[[place row out] p]] [[(over place) row (led out)] p])) said)
                          :pieces (mapv (fn [[id piece own :as all]] (if (= id from) [to piece (if own (on own shift) shift)] all)) pieces)
                          :sizes (-> (dissoc sizes from) (update to (fnil + 0) (sizes from))) :places (-> (dissoc places from) (update to (fnil into #{}) (map #(on % shift)) (places from)))
                          :open (update-vals (dissoc open from) (fn [odds] (if-let [p (get odds from)] (-> (dissoc odds from) (update to (fnil + 0.0) p)) odds)))
                          :frame (first (over [frame at])) :at (peek (over [frame at]))})
        other (filter #(not (and (= % (over %)) (= (rows %) (rows' %)))) (keys rows)) sum (fn [guess places] (double (reduce + 0.0 (map #(so-far state guess %) places))))]
    (-> new (update :prior + nats) (update :cost + nats (- (sum new (distinct (map over other))) (sum guess other))))))

(defn- known-again
  "What a guess may become at a place that is new to its frame: that a new frame
  is a part of another one, as this place is known of that. Only the first place
  that is known of both tells, later ones were possible then as well."
  [{:keys [rooms] :as state} {:keys [frame at last rows open] :as guess}]
  (let [look (get last [frame at]) with (get-in rooms [:with look] #{})]
    (for [[part odds] open [id p] odds :when (and id (or (= part frame) (= id frame)))
          :let [other (if (= part frame) id part) own (get-in guess [:places other])] :when (or own (with other))
          :let [there (reduce (fn [m at] (update m at (fnil into #{}) (shown (get rows [other at])))) (get-in rooms [:frames other :looks] {}) own)]
          shift (lays {} there {at {[nil :first] {look 1}}})
          :when (let [ats (met state guess other)] (not-any? #(and (not= at %) (contains? ats (on % shift))) (met state guess frame)))]
      (if (= part frame) (laid state guess frame id shift (- (Math/log (double p)))) (laid state guess part frame (mapv #(- 0.0 (double %)) shift) (- (Math/log (double p))))))))

(defn- onward
  "What a guess may become if `signal` was followed by the look within the frame."
  [{:keys [moves] :as state} {:keys [at frame last] :as guess} signal look]
  (let [row [(last [frame at]) signal] stays (-> (told state guess row look look) (assoc-in [:last [frame at]] look))]
    (if-not (moves signal) [stays]
      (let [to (mapv + at (moves signal)) went (assoc (told state guess row :went :went) :at to)]
        (if (contains? (met state guess frame) to) [stays (arrived state went look)]
            (let [there (arrived state (unmet state went) look)] (into [stays there] (known-again state there))))))))

(defn- begins
  "The guess with the next piece, at a place. `open` tells what a new frame may
  be a part of."
  [guess frame at open]
  (cond-> (-> guess (assoc :frame frame :at at) (update :pieces conj [frame {} nil]) (update-in [:sizes frame] (fnil inc 0)))
    open (assoc-in [:open frame] open)))

(defn- choices
  "Where a way may lead that nothing is known of: `:each` {frame [places, how
  likely each]}, and `:new` how likely to none that is known. That is a frame of
  its own for now, `:open` tells how likely it is a part of which one, nil for
  none."
  [{:keys [rooms moves] :as state} {:keys [sizes pieces] :as guess}]
  (let [n (+ (long (:size rooms)) (count pieces))
        each (into {} (for [id (distinct (concat (keys sizes) (keys (:frames rooms))))]
                        (let [ats (met state guess id)] [id [ats (dest state rooms n (+ (long (get-in rooms [:frames id :size] 0)) (long (get sizes id 0))) (count ats))]])))
        parts (assoc (if (empty? moves) {} (update-vals each peek)) nil (dest state rooms n nil 0)) new (double (reduce + 0.0 (vals parts)))]
    {:each each :new new :open (when (next parts) (update-vals parts #(/ (double %) new)))}))

(defn- elsewhere
  "What a guess may become if the signal led to a place no step leads to, in this
  or another frame or in a new one. Those that cost more than `most` are left
  out."
  [{:keys [moves] :as state} {:keys [at frame last pieces cost said] :as guess} signal look most]
  (when (< (double cost) (double most))
    (let [here [frame at] row [(last here) signal] step (when (moves signal) [frame (mapv + at (moves signal))]) most (double most) fresh [:new (count pieces)] gone (get-in guess [:rows here row])
          known (merge (get (known-at state here) row) gone) {:keys [each new open]} (choices state guess)
          ;; what leads back here did not lead on, and where a step leads it was the step. What was said of ways from here stays said, the others share the rest
          before (filter vector? (keys gone)) now (fn [[id to]] (let [[ats p] (each id)] (if (contains? ats to) (double p) 0.0)))
          left (/ (- 1.0 (double (reduce + 0.0 (map #(get said [here row %] 0.0) before)))) (- 1.0 (double (reduce + 0.0 (map now (distinct (concat [here step] (map #(subvec % 1) before))))))))
          saying (fn [out p] (update-in guess [:said [here row out]] #(or % p)))
          led (fn [out p] (+ (double cost) (- (double (peek (more state (saying out p) here row out))) (so-far state guess here))))
          ends (fn [[id [ats p]]]
                 (let [p (* (double p) left) any (led [:to id nil] p)] ; as any place that no way led to yet
                   (for [to ats :let [place [id to] out [:to id to]] :when (not (or (= here place) (= step place)))
                         :let [so (if (contains? known out) (led out p) any)] :when (<= (double so) most)
                         :when (<= (+ (double so) (- (double (peek (more state guess place (coming guess place) look))) (so-far state guess place))) most)]
                     (arrived state (begins (told state (saying out p) row out [:to (count pieces) to]) id to (when (= id fresh) open)) look))))]
      (mapcat ends (cons [fresh [[(mapv (constantly 0.0) at)] new]] each)))))

(defn- evidence
  "How surprising all guesses together are."
  ^double [guesses]
  (let [best (double (reduce min (map :cost guesses)))] (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double (:cost %)))) guesses)))))))

(defn- both
  "What two that exclude each other cost together, in nats."
  ^double [a b]
  (let [a (double a) b (double b) best (min a b)] (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

(defn- merged
  "The guesses with those as one that are the same in all that later prices are
  made of. They came about in different ways, so each counts: together they are
  as likely as all of them."
  [guesses]
  (let [future (juxt :rows :pieces :sizes :places :last :frame :at :said :open)
        one (fn [guesses] (reduce (fn [a b] (assoc (if (<= (double (:cost a)) (double (:cost b))) a b) :cost (both (:cost a) (:cost b)) :prior (both (:prior a) (:prior b)))) guesses))]
    ;; few are at the same place after as many pieces, so few are looked at closely
    (into [] (mapcat (fn [some] (if (next some) (map one (vals (group-by future some))) some)))
          (vals (group-by (juxt :frame :at (comp count :pieces) (comp count :rows)) guesses)))))

(defn- likeliest [guesses]
  (let [guesses (merged guesses) best (double (reduce min (map :cost guesses)))]
    (->> guesses (filter #(< (- (double (:cost %)) best) 20.0)) (sort-by #(Math/round (* 1.0e9 (double (:cost %))))) ; the rest is less likely than one in 10^8, and rounding is not to tell which of two alike is kept
         (take room) (mapv #(update % :cost - best)))))

(defn- begun
  "The guesses when the agent finds itself somewhere: at any place of any frame,
  or in a new one."
  [{:keys [moves] :as state} look]
  (let [none {:rows {} :last {} :pieces [] :sizes {} :places {} :said {} :usual (:usual state)} {:keys [each new open]} (choices state none) o (vec (repeat (count (some-> (first moves) val)) 0.0))
        at (fn [id at p open] (let [nats (- (Math/log (double p)))] (arrived state (begins (assoc none :cost nats :prior nats) id at open) look)))]
    (vec (cons (at [:new 0] o new open) (for [[id [ats p]] each to ats] (at id to p nil))))))

(defn- doubted
  "The state with how much doubt is due by now, among rooms and among things."
  [{:keys [best rooms things] :as state}]
  (let [tables (fn [level] (mapcat (comp vals :table) (vals (:frames level)))) of-rooms (fn [to rows] (for [[row outs] rows] [outs #(usually state to row %)]))
        things (doubting things (for [rows (tables things) [row outs] rows] [outs #(anywhere state row %)]))
        rooms (doubting rooms (concat (mapcat #(of-rooms (fn [_ [_ id]] (into-filed state rooms id)) (resolved rooms %)) (tables rooms)) (mapcat (fn [[place rows]] (of-rooms (fn [row out] (get-in best [:said [place row out]])) rows)) (:rows best))))]
    (-> state (assoc :things things :rooms rooms) (update :before merge (select-keys things [:doubts :news])))))

;; ----------------------------------------------------------------------- steps

(defn- of-things [state] {:cost (constantly (in-things state)) :entry {}})

(defn- retold
  "Files again what stands at places that tell something else now."
  [{:keys [things] :as state} places]
  (assoc state :things (reduce (fn [things [key rows]]
                                 (let [rows (plain rows)]
                                   (cond (= rows (get (peek (get-in things [:where key])) nil)) things
                                         (empty? rows) (taken-out things key)
                                         :else (filed (of-things state) things key {nil rows}))))
                               things places)))

(defn- noted
  "Files again what the places on the way tell by the best guess, and takes from it
  what usually comes of signals."
  [{:keys [guesses best] :as state}]
  (let [now (first guesses) before (:rows best) after (:rows now)
        places (filter #(not= (get before %) (get after %)) (distinct (concat (keys before) (keys after))))
        state (assoc state :usual (:usual now))]
    (assoc (retold state (map (fn [place] [place (plus (or (known-at state place) {}) (get after place {}) 1)]) places)) :best now)))

(defn- kept
  "The rooms with the pieces of a guess filed."
  [rooms visit {:keys [pieces]}]
  (first (reduce (fn [[rooms ids] [k [frame piece shift]]]
                   (let [id (get ids frame (if (vector? frame) :new frame)) piece (update-vals piece (fn [rows] (counts-as rows (fn [[_ k at]] [:to [visit k] at]))))]
                     [(put-in rooms [visit k] id shift piece) (assoc ids frame (if (= id :new) (:next rooms) id))]))
                 [rooms {}] (map-indexed vector pieces))))

(defn- ended
  "Files the visit that is over, and asks again about all others."
  [{:keys [visit] :as state}]
  (if-not (:best state)
    state
    (let [state (doubted state) state (noted (assoc state :guesses (likeliest (weighed state (:guesses state))))) {:keys [pieces] :as best} (:best state) things (:things state) filed-as (kept (:rooms state) visit best) where (:where filed-as)
          ;; what each place was filed as, which is no proof for the visit it comes from
          key-of (fn [[v k] at] (if (= v visit) (let [[frame _ shift] (pieces k)] [frame (on at shift)]) (let [[id shift] (where [v k])] [id (on at shift)])))
          nats (memoize (fn [key rows] (standing-cost state things key rows)))
          rooms (settled {:state state :entry (entries where)
                          :cost (memoize (fn [v] (let [back (into {} (map (fn [[at rows]] [(plain rows) (key-of v at)])) (peek (where v)))] (in-rooms state (fn [_ rows] (nats (get back rows) rows))))))} filed-as)
          places (into {} (for [[id {:keys [table]}] (:frames rooms) [at rows] table] [[id at] rows]))
          state (assoc state :rooms rooms :visit (inc (long visit)) :best nil :guesses [] :here [[visit (dec (count pieces))] (off (:at best) (peek (peek pieces)))])
          state (retold state (into places (map #(vector % {})) (remove #(contains? places %) (keys (get-in state [:things :where])))))]
      (let [things (settled (of-things state) (:things state))] (assoc state :things things :before things)))))

(defn- step
  "`signal` led to a place that shows the look."
  [state signal look]
  (let [state (if signal state (ended state)) on? (and signal (seq (:guesses state)))
        now (if on? (let [s (asking state) on (into [] (mapcat #(onward s % signal look)) (:guesses s)) costs (sort (map :cost on)) most (+ 1.0e-9 (min (+ 20.0 (double (first costs))) (double (nth costs room ##Inf))))]
                      (into on (mapcat #(elsewhere s % signal look most)) (:guesses s)))
                (begun state look))
        state (-> state (update :surprise + (- (evidence now) (if on? (evidence (:guesses state)) 0.0))) (assoc :guesses (likeliest now)) (update :steps #(if on? (inc (long %)) 0)) (cond-> (not on?) (assoc :again 1)) noted)]
    ;; twice as much is known as when that was asked last
    (if (< (long (:steps state)) (long (:again state))) state
        (noted (assoc (doubted state) :again (* 2 (max 1 (long (:steps state)))) :guesses (likeliest (weighed state (:guesses state))))))))

(defn- lived
  "All that was sensed gone through again, had the signals moved like this from
  the start. How much is alike, new and in doubt is known by now. As long as
  nothing came back, that a signal led on and that all changed on the spot say
  the same. `leads?` is the belief to begin with that it led on."
  [state moves leads?]
  (let [level (fn [k] (merge (none) (select-keys (k state) [:alike :doubts :news]))) things (level :things)]
    (reduce (fn [s [signal _ look]] (step s signal look))
            (merge nothing (select-keys state [:looks :log :next-fit]) {:moves moves :usual (if leads? (update-vals moves (constantly {:went 1 :same 1})) {}) :rooms (level :rooms) :things things :before things}) (:log state))))

(defn- again
  "Goes through all once more when there is twice as much: what was taken for one
  look may be two, and how the signals move may show by now."
  [{:keys [log] :as state}]
  (let [[known names] (looks/reconsider (:looks state) (mapv second log) (mapv peek log)) log (mapv (fn [[signal sensed] look] [signal sensed look]) log names)
        signals (mapv first log) state (assoc state :looks known :log log :next-fit (* 2 (count log)))
        ;; what a relation takes to say is paid once, so all that was sensed has to make up for it
        surprise (memoize #(:surprise (lived state % true)))
        grids (relations/search (relations/ranked (vec names) signals) (distinct (remove nil? signals)) surprise)]
    (apply min-key :surprise (for [moves (distinct (cons (:moves state) (take 2 grids))) leads? (if (seq moves) [true false] [false])] (lived state moves leads?)))))

(defn observe
  "`signal` led to `sensed`. Without a signal the agent finds itself somewhere."
  [state signal sensed]
  (let [[known look] (looks/learn (:looks state) sensed) state (-> state (assoc :looks known) (step signal look) (update :log conj [signal sensed look]))]
    (if (< (count (:log state)) (long (:next-fit state))) state (again state))))

(defn expected
  "What will most likely be sensed after the signal, nil if that is something
  never met there."
  [{:keys [guesses moves rooms] :as state} signal]
  (let [all (keys (get-in state [:looks :looks]))
        votes (reduce (fn [votes {:keys [at frame last cost said] :as guess}]
                        (let [w (Math/exp (- (double cost)))
                              asked (fn [votes place row w signal]
                                      (let [rows (plus (or (known-at state place) {}) (get-in guess [:rows place] {}) 1) stands (standing state place (plain rows)) to (fn [row [_ id :as out]] (or (get said [place row out]) (into-filed state rooms id)))
                                            ps (into {} (keep (fn [look] (when (or (get-in rows [row look]) (some #(get-in (first %) [row look]) stands) (= look (first row))) [look (chance state to rows stands row look)]))) all)
                                            outs (when signal (cond->> (filter vector? (keys (get rows row))) (moves signal) (cons :went)))]
                                        [(reduce-kv (fn [v look p] (update v look (fnil + 0.0) (* (double w) (double p)))) votes ps)
                                         (map (fn [out] [out (chance state to rows stands row out)]) outs) (double (reduce + 0.0 (vals ps)))]))
                              [votes ways ps] (asked votes [frame at] [(last [frame at]) signal] w signal)]
                          (reduce (fn [votes [out p]]
                                    (let [place (if (vector? out) (subvec out 1) [frame (mapv + at (moves signal))]) w (* w (double p))
                                          [votes _ ps] (asked votes place (coming guess place) w nil)]
                                      (update votes :unseen + (* w (max 0.0 (- 1.0 (double ps)))))))
                                  (update votes :unseen + (* w (max 0.0 (- 1.0 (double ps) (double (reduce + 0.0 (map second ways))))))) ways)))
                      {:unseen 0.0} guesses)
        look (key (apply max-key val votes))]
    (when-not (= :unseen look) (looks/pattern (:looks state) look))))

(defn outline
  "How many places each frame has: those with a grid, and those that stand at
  places and have more than one."
  [state]
  (let [state (ended state)]
    {:rooms (sort (map (comp count :table) (vals (get-in state [:rooms :frames]))))
     :things (sort (remove #{1} (map (comp count shown #(get % nil) :table) (vals (get-in state [:things :frames])))))}))

(defn shows
  "What each frame with a grid shows, #{sensed ..} for each."
  [state]
  (let [state (ended state)] (mapv (fn [{:keys [looks]}] (into #{} (comp (mapcat val) (map #(looks/pattern (:looks state) %))) looks)) (vals (get-in state [:rooms :frames])))))

(defn links
  "What leads from one place to another that no step leads to: [[from signal to
  times] ..], each end as the `:frame`, the place `:at` in it and what it
  `:shows`."
  [state]
  (let [{:keys [rooms] :as state} (ended state) end (fn [id at look] {:frame id :at at :shows (looks/pattern (:looks state) look)})
        first-shown (fn [id at] (let [looks (get-in rooms [:frames id :table at [nil :first]])] (when (seq looks) (key (apply max-key val looks)))))]
    (vec (for [[id {:keys [table]}] (:frames rooms) [at rows] table [[look signal] outs] (resolved rooms rows) [out n] outs :when (vector? out) :let [[_ to there] out]]
           [(end id at look) signal (end to there (first-shown to there)) n]))))

(defn ways
  "The map as it leads: where the agent is, `:here`, and `:ways` [[from signal to]
  ..], one for each row that has it, by a step on the grid or by a link. A place
  is [frame coordinates]. What is shown there is not told."
  [state]
  (let [{:keys [rooms moves here]} (ended state) [id shift] (get-in rooms [:where (first here)])]
    {:here [id (on (second here) shift)]
     :ways (vec (for [[id {:keys [table]}] (:frames rooms) [at rows] table [[_ signal] outs] (resolved rooms rows) out (keys outs) :when (gone? out)]
                  [[id at] signal (if (vector? out) (subvec out 1) [id (mapv + at (moves signal))])]))}))
