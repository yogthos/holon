(ns holon.columns.frames
  "The world as frames and nothing else (#166). A room, a door, a called
  function: each is a frame, kept as what came of signals at its places.

  What a place tells is a table {[look signal] {outcome times}}: while it showed
  this look the signal came, and then the agent had gone on, `:went`, or was
  still there and the place showed that look. `[nil :first]` is what it showed
  when the agent came for the first time in a visit, `[look nil]` what it showed
  when the agent came back to it.

  A frame is {coordinates table}. What stands at a place is a frame as well,
  whose places are the looks. It has no grid, so there is one table, at `nil`.
  Nothing else tells the two apart, and all that is done to frames is done to
  both by the same functions.

  One question decides everything: in which frame is this least surprising, or
  in a new one (`filed`). It is asked of a visit and of what a place tells.
  What a place does not tell yet, the frame that stands there does, and what
  that does not tell, all frames together do (`chance`)."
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

(defn- kind
  "What an outcome is, whatever the look."
  [[look _] out]
  (cond (= out :went) :went (= out look) :same :else :other))

(defn- anywhere
  "How likely an outcome is as far as nothing is known but what usually comes of
  the signal."
  ^double [{:keys [usual moves] :as state} [_ signal :as row] out]
  (let [each (/ 1.0 (inc (double (count (get-in state [:looks :looks])))))]
    (if (= signal :first)
      each
      (let [came (get usual signal {}) kinds (if (contains? moves signal) 3.0 2.0) k (kind row out)
            p (/ (+ (double (get came k 0)) (/ 1.0 kinds)) (+ (total came) 1.0))]
        (if (= k :other) (* p each) p)))))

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
  "How surprising the outcomes of a row are after `known`, in a level."
  ^double [state level known row outs]
  (let [ps (reduce-kv (fn [m out _] (assoc m out (anywhere state row out))) {} outs) base #(get ps %)]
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
  "The level with how likely each doubt is by all that is filed in it, and by
  what is `more`. Places of a room hardly ever contradict themselves, but things
  that are alike may."
  [state level more]
  (assoc level :doubts
         (likely (reduce (fn [sums [row outs]]
                           (if (< 1.0 (total outs))
                             (let [base (memoize #(anywhere state row %))] (mapv (fn [sum doubt] (+ (double sum) (Math/log (max 1.0e-300 (run-of nil outs base doubt))))) sums doubts))
                             sums)) ; once tells nothing
                         (mapv (constantly 0.0) doubts) (concat (mapcat (fn [{:keys [table]}] (mapcat val table)) (vals (:frames level))) (mapcat val more))))))

(defn- either
  "A part of a frame is as the frame has it, as often as `alike` says, or
  something else is there. Both are given in nats."
  ^double [alike as-told other]
  (let [a (- (double as-told) (Math/log (double alike))) b (- (double other) (Math/log (- 1.0 (double alike)))) best (min a b)]
    (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

;; ------------------------------------------------------------- one way to file

(defn- on [at shift] (if shift (mapv + at shift) at))
(defn- moved [piece shift] (if shift (update-keys piece #(on % shift)) piece))
(defn- with [frame piece sign] (reduce-kv (fn [f at rows] (let [t (plus (get f at {}) rows sign)] (if (empty? t) (dissoc f at) (assoc f at t)))) frame piece))

(defn- shown
  "All looks in a table: the places of a frame without a grid."
  [table]
  (reduce-kv (fn [s [look _] outs] (into (if look (conj s look) s) (remove #{:went}) (keys outs))) #{} table))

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
               (let [other (run-cost state level nil row outs) known (get table row)]
                 (+ (double sum) (if (and known (not= :first (peek row))) (either (:alike level) (run-cost state level known row outs) other) other))))
             0.0 rows))

(defn- fits
  "The frames a piece may belong to, and how it lies there: [[nats id shift] ..],
  with `:new` for a new one. `cost` tells how surprising the piece is in a frame."
  [{:keys [frames size with] :as level} cost piece]
  (let [some-of (into #{} (comp (mapcat (comp shown val)) (mapcat with)) piece) all (reduce + 0 (map #(get-in frames [% :size]) some-of))]
    (into [[(+ (double (cost level {} piece)) (naming level all nil)) :new nil]]
          (for [id some-of :let [{:keys [table size looks]} (frames id)] shift (lays table looks piece)]
            [(+ (double (cost level table (moved piece shift))) (naming level all size) (Math/log (count table))) id shift]))))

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

(defn- in-rooms
  "How surprising a visit is in a frame with a grid. Its parts are the places. If
  something else stands at one, that is a thing as any other. `other` gives the
  nats of that."
  [state other]
  (fn [level table piece]
    (reduce-kv (fn [sum at rows]
                 (let [else (double (other at rows)) known (get table at)]
                   (+ (double sum) (if known (either (:alike level) (reduce-kv (fn [sum row outs] (+ (double sum) (run-cost state level (get known row) row outs))) 0.0 rows) else) else))))
               0.0 piece)))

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

(defn- filed
  "Files a piece in the frame that is least surprised by it, or in a new one."
  [cost-of level key piece]
  (let [level (taken-out level key) [_ id shift] (apply min-key first (fits level (cost-of key) piece))] (put-in level key id shift piece)))

(defn- together
  "How much less surprising all is with two frames as one, the second laid on
  the first."
  ^double [cost level a b shift]
  (let [ways (fn [^long n] (reduce + 0.0 (map #(Math/log (double %)) (range 1 n)))) n (long (:size a)) m (long (:size b))]
    (- (+ (double (cost level {} (:table b))) (double (ways (+ n m))))
       (+ (double (cost level (:table a) (moved (:table b) shift))) (double (ways n)) (double (ways m)) (Math/log (count (:table a))) (Math/log (double (reduce + (map * (:news level) news))))))))

(defn- one-by-one
  "What each piece found when it was filed where it is, one after the other:
  [what may tell of it, pieces in frames it might have been, those in its own]."
  [{:keys [where]}]
  (loop [[[key [id shift piece]] & more] (sort-by (comp str first) where) level (none) out []]
    (if (nil? key) out
        (let [{:keys [table size] :or {table {}}} (get-in level [:frames id]) laid (moved piece shift)]
          (recur more (put-in level key id shift piece)
                 (conj out [key table laid (reduce + 0 (map #(get-in level [:frames % :size]) (into (if size #{id} #{}) (comp (mapcat (comp shown val)) (mapcat (:with level))) piece))) size]))))))

(defn- all-surprise
  "How surprising all pieces are where they are filed, one after the other."
  ^double [cost-of level]
  (reduce (fn [sum [key table laid n size]] (+ (double sum) (double ((cost-of key) level table laid)) (naming level n size) (Math/log (max 1 (count table))))) 0.0 (one-by-one level)))

(defn- learned
  "The level with how much holds of what is alike, and how often there was a new
  one where it might have been a known one, as far as what is filed tells. The
  fewer frames the better, until that tells otherwise."
  [cost-of level]
  (let [found (one-by-one level) shares [0.5 0.9 0.99 0.999]
        costs (fn [alike] (let [level (assoc level :alike alike)] (- (double (reduce (fn [sum [key table laid]] (if (empty? table) sum (+ (double sum) (double ((cost-of key) level table laid))))) 0.0 found)))))]
    (assoc level :alike (reduce + (map * shares (likely (map costs shares))))
           :news (likely (map (fn [new] (reduce (fn [sum [_ _ _ n size]] (if (zero? (long n)) sum (+ (double sum) (Math/log (/ (if size 1.0 (double new)) (+ (double n) (double new))))))) (- (Math/log (double new))) found)) news)))))

(defn- joined
  "Frames that are one after all are made one, as long as that helps."
  [cost-of level]
  (let [frames (:frames level) one-of (into {} (map (fn [[key [id]]] [id key])) (:where level))
        ways (for [[i a] frames [j b] frames :when (and (not= i j) (<= (long (:size b)) (long (:size a)))) shift (lays (:table a) (:looks a) (:table b))] [(together (cost-of (one-of j)) level a b shift) i j shift])
        [gain i j shift] (when (seq ways) (apply max-key first ways))]
    (if-not (and gain (< 1.0e-9 (double gain)))
      level
      (let [now (reduce (fn [level [key [_ own piece]]] (put-in (taken-out level key) key i (if own (on own shift) shift) piece))
                        level (filter #(= j (first (val %))) (:where level)))]
        (if (< (all-surprise cost-of now) (- (all-surprise cost-of level) 1.0e-9)) (recur cost-of now) level)))))

(defn- settled
  "Asks for each piece again where it belongs, as if it had not been filed, for
  the frames whether they are one, and how much what is alike is alike. All is
  filed from nothing as well, and from each in a frame of its own: what was
  mixed up does not come apart one by one."
  [cost-of level]
  (let [pieces (sort-by (comp str key) (update-vals (:where level) peek))
        pass (fn [level] (joined cost-of (reduce (fn [level [key piece]] (filed cost-of level key piece)) level pieces)))
        same (fn [level] (into #{} (map set) (vals (group-by #(first (get-in level [:where %])) (keys (:where level))))))
        from (fn [level] (loop [level (learned cost-of level) n 0] (let [now (learned cost-of (pass level))] (if (or (= n 5) (= (same now) (same level))) now (recur now (inc n))))))
        empty (merge level (select-keys (none) [:frames :with :where :size]))
        apart (joined cost-of (learned cost-of (reduce (fn [level [key piece]] (put-in level key :new nil piece)) empty pieces)))]
    (second (reduce (fn [[best _ :as a] level] (let [cost (double (all-surprise cost-of level))] (if (< cost (- (double best) 1.0e-9)) [cost level] a))) [##Inf level] (map from [level empty apart])))))

;; ------------------------------------------------------- what stands at a place

(defn- standing
  "What may stand at a place that tells `rows`, [[table probability] ..]. The
  place itself is not asked, it has told already."
  [state key rows]
  (let [things (taken-out (:things state) key) all (fits things (in-things state) {nil rows}) best (double (reduce min (map first all)))
        odds (mapv (fn [[c id]] [id (Math/exp (- best (double c)))]) all) sum (double (reduce + (map second odds)))]
    (mapv (fn [[id w]] [(get-in things [:frames id :table nil] {}) (/ (double w) sum)]) odds)))

(defn- chance
  "How likely an outcome is at a place that tells `rows`."
  ^double [state rows stands row out]
  (let [any (anywhere state row out) alike (double (get-in state [:things :alike]))
        ;; the doubts as likely as they are by what came of the row
        of (fn [outs base] (let [n (total outs) ws (map #(* (double %2) (run-of nil (or outs {}) (fn [o] (anywhere state row o)) %1)) doubts (get-in state [:things :doubts])) all (double (reduce + 0.0 ws))]
                             (reduce + 0.0 (map (fn [d w] (* (/ (double w) all) (/ (+ (double (get outs out 0)) (* (double d) (double base))) (+ n (double d))))) doubts ws))))]
    (of (get rows row) (reduce (fn [sum [table w]] (+ (double sum) (* (double w) (+ (* alike (double (of (get table row) any))) (* (- 1.0 alike) any))))) 0.0 stands))))

;; -------------------------------------------------------------------- guesses

(defn- place
  "A place as a guess has it: [key, what is known of it]."
  [state {:keys [id shift rows]} at]
  (let [there (on at shift)] [[id there] (plus (get-in state [:rooms :frames id :table there] {}) (get rows at {}) 1)]))

(defn- guess-cost
  "How surprising it is what a guess has of a place, by what was known before
  the visit. What was filed since is taken from the best guess, which would
  prove itself right."
  ^double [{:keys [rooms before] :as state} {:keys [id shift]} at rows]
  (double ((in-rooms state (or (:nats state) (fn [_ rows] (standing-cost state before nil rows)))) rooms (get-in rooms [:frames id :table] {}) {(on at shift) rows})))

(defn- told
  "The guess once this came at a place."
  [state guess at row out]
  (let [rows (update-in (get-in guess [:rows at] {}) [row out] (fnil inc 0)) cost (guess-cost state guess at rows)]
    (-> guess (update :cost + (- cost (double (get-in guess [:nats at] 0.0)))) (assoc-in [:rows at] rows) (assoc-in [:nats at] cost))))

(defn- asking
  "The state for as long as nothing is learned: what may stand at places that
  tell the same is asked once."
  [{:keys [before] :as state}]
  (assoc state :nats (let [ask (memoize (fn [rows] (standing-cost state before nil rows)))] (fn [_ rows] (ask rows)))))

(defn- weighed
  "The guesses by all that is known now: each is a piece as any other. What was
  thought of a step when it was taken counts no more."
  [state guesses]
  (let [state (asking state)] (mapv (fn [{:keys [rows prior] :as g}]
                                       (let [nats (reduce-kv (fn [m at rows] (assoc m at (guess-cost state g at rows))) {} rows)] (assoc g :nats nats :cost (reduce + (double prior) (vals nats)))))
                                     guesses)))

(defn- arrived [state {:keys [last] :as guess} at look]
  (-> (told state guess at (if-let [was (get last at)] [was nil] [nil :first]) look) (assoc :at at) (assoc-in [:last at] look)))

(defn- after
  "What a guess may become when `signal` was followed by the look."
  [{:keys [moves] :as state} {:keys [at last] :as guess} signal look]
  (let [row [(last at) signal]]
    (cond-> [(-> (told state guess at row look) (assoc-in [:last at] look))]
      (moves signal) (conj (arrived state (told state guess at row :went) (mapv + at (moves signal)) look)))))

(defn- evidence
  "How surprising all guesses together are."
  ^double [guesses]
  (let [best (double (reduce min (map :cost guesses)))] (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double (:cost %)))) guesses)))))))

(defn- likeliest [guesses]
  (let [best (double (reduce min (map :cost guesses)))]
    (->> guesses (filter #(< (- (double (:cost %)) best) 20.0)) (sort-by :cost) ; the rest is less likely than one in 10^8
         (reduce (fn [[out seen] {:keys [id at shift] :as g}] (let [k [id (mapv + at shift) (when (= id :new) (:last g))]] (if (seen k) [out seen] [(conj out g) (conj seen k)]))) [[] #{}])
         first (take room) (mapv #(update % :cost - best)))))

(defn- begun
  "The guesses when the agent finds itself somewhere: at any place of any frame,
  or in a new one."
  [{:keys [rooms moves] :as state} look]
  (let [{:keys [frames size]} rooms all size o (vec (repeat (count (some-> (first moves) val)) 0.0)) fresh {:at o :rows {} :last {} :shift o}]
    (vec
     (cons (arrived state (let [c (naming rooms all nil)] (assoc fresh :id :new :cost c :prior c)) o look)
           (for [[id {:keys [table size]}] frames at (keys table)]
             (arrived state (let [c (+ (naming rooms all size) (Math/log (count table)))] (assoc fresh :id id :shift at :cost c :prior c)) o look))))))

(defn- doubted
  "The state with how much doubt is due by now, among rooms and among things."
  [{:keys [best] :as state}]
  (let [things (doubting state (:things state) nil)]
    (-> state (assoc :things things :rooms (doubting state (:rooms state) (:rows best))) (update :before merge (select-keys things [:doubts :news])))))

;; ----------------------------------------------------------------------- steps

(defn- retold
  "Files again what stands at places that tell something else now."
  [{:keys [things] :as state} places]
  (assoc state :things (reduce (fn [things [key rows]]
                                 (cond (= rows (get (peek (get-in things [:where key])) nil)) things
                                       (empty? rows) (taken-out things key)
                                       :else (filed (constantly (in-things state)) things key {nil rows})))
                               things places)))

(defn- noted
  "Files again what the places on the way tell by the best guess, and counts what
  comes of signals anywhere."
  [{:keys [guesses best] :as state}]
  (let [now (first guesses) same? (= (:id best) (:id now)) before (:rows best) after (:rows now)
        ats (filter #(not= (get before %) (get after %)) (distinct (concat (keys before) (keys after))))
        usual (fn [state rows sign] (reduce-kv (fn [state [_ signal :as row] outs] (if (= signal :first) state (reduce-kv (fn [state out n] (update-in state [:usual signal (kind row out)] #(+ (long (or % 0)) (* (long sign) (long n))))) state outs))) state rows))
        state (reduce (fn [state at] (-> state (usual (get before at {}) -1) (usual (get after at {}) 1))) state ats)
        known (fn [guess at] (place state guess at)) left (when-not (and same? (= (:shift best) (:shift now))) (map #(let [[[id at] _] (known best %)] [[id at] (get-in state [:rooms :frames id :table at] {})]) (keys before)))]
    (assoc (retold state (into (into {} left) (map #(known now %)) (if left (keys after) ats))) :best now)))

(defn- ended
  "Files the visit that is over, and asks again about all others."
  [{:keys [visit] :as state}]
  (if-not (:best state)
    state
    (let [state (doubted state) state (noted (assoc state :guesses (likeliest (weighed state (:guesses state))))) best (:best state) things (:things state) filed-as (put-in (:rooms state) visit (:id best) (:shift best) (:rows best))
          ;; what each place was filed as, which is no proof for the visit it comes from
          key-of (into {} (for [[v [id shift rows]] (:where filed-as) at (keys rows)] [[v at] [(if (= v visit) (:id best) id) (on at shift)]]))
          nats (memoize (fn [key rows] (standing-cost state things key rows)))
          rooms (settled (fn [v] (let [back (into {} (map (fn [at] [(get-in filed-as [:where v 2 at]) (key-of [v at])])) (keys (get-in filed-as [:where v 2])))] (in-rooms state (fn [_ rows] (nats (get back rows) rows))))) filed-as)
          places (into {} (for [[id {:keys [table]}] (:frames rooms) [at rows] table] [[id at] rows]))
          state (assoc state :rooms rooms :visit (inc (long visit)) :best nil :guesses [])
          state (retold state (into places (map #(vector % {})) (remove #(contains? places %) (keys (get-in state [:things :where])))))]
      (let [things (settled (constantly (in-things state)) (:things state))] (assoc state :things things :before things)))))

(defn- step
  "`signal` led to a place that shows the look."
  [state signal look]
  (let [state (if signal state (ended state)) on? (and signal (seq (:guesses state)))
        now (if on? (let [s (asking state)] (into [] (mapcat #(after s % signal look)) (:guesses s))) (begun state look))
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
        ;; what came lately is enough to find what may be better, all of it decides
        lately (memoize #(:surprise (lived (assoc state :log (subvec log (quot (count log) 2))) % true)))
        grids (relations/search (relations/ranked (vec names) signals) (distinct (remove nil? signals)) lately)]
    (apply min-key :surprise (for [moves (distinct (cons (:moves state) (take 2 grids))) leads? (if (seq moves) [true false] [false])] (lived state moves leads?)))))

(defn observe
  "`signal` led to `sensed`. Without a signal the agent finds itself somewhere."
  [state signal sensed]
  (let [[known look] (looks/learn (:looks state) sensed) state (-> state (assoc :looks known) (step signal look) (update :log conj [signal sensed look]))]
    (if (< (count (:log state)) (long (:next-fit state))) state (again state))))

(defn expected
  "What will most likely be sensed after the signal, nil if that is something
  never met there."
  [{:keys [guesses moves] :as state} signal]
  (let [all (keys (get-in state [:looks :looks]))
        votes (reduce (fn [votes {:keys [at last cost] :as guess}]
                        (let [w (Math/exp (- (double cost)))
                              asked (fn [votes at row w] (let [[key rows] (place state guess at) stands (standing state key rows)
                                                               ps (into {} (keep (fn [look] (when (or (get-in rows [row look]) (some #(get-in (first %) [row look]) stands) (= look (first row))) [look (chance state rows stands row look)]))) all)]
                                                           [(reduce-kv (fn [v look p] (update v look (fnil + 0.0) (* (double w) (double p)))) votes ps) (chance state rows stands row :went) (double (reduce + 0.0 (vals ps)))]))
                              [votes went ps] (asked votes at [(last at) signal] w) went (if (moves signal) (double went) 0.0)]
                          (if (zero? went) (update votes :unseen + (* w (max 0.0 (- 1.0 (double ps)))))
                              (let [to (mapv + at (moves signal)) [votes _ ps'] (asked votes to (if-let [was (get last to)] [was nil] [nil :first]) (* w went))]
                                (update votes :unseen + (* w (+ (max 0.0 (- 1.0 went (double ps))) (* went (max 0.0 (- 1.0 (double ps')))))))))))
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
