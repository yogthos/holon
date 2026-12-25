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
  (:require [holon.columns.looks :as looks]))

(def ^:private room "How many guesses there is room for." 64)

(defn- none [] {:frames {} :where {} :next 0 :size 0})

(def nothing
  {:looks looks/nothing :moves {} :doubt 0.1
   :rooms (none) ; visits in frames with a grid
   :things (none) ; what places tell, in frames without one
   :usual {} ; {signal {kind times}}
   :guesses [] :visit 0})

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

(defn- surprise
  "How surprising the rows are for one who knows the table, one after the other."
  ^double [state table rows]
  (let [doubt (double (:doubt state))]
    (reduce-kv (fn [sum row outs]
                 (let [known (get table row)]
                   (first (reduce-kv (fn [[sum n] out times]
                                       (let [base (* doubt (anywhere state row out)) had (double (get known out 0))]
                                         (loop [i 0 sum (double sum) n (double n)]
                                           (if (= i (long times)) [sum n]
                                               (recur (inc i) (- sum (Math/log (/ (+ had i base) (+ n doubt)))) (inc n))))))
                                     [(double sum) (total known)] outs))))
               0.0 rows)))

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
  frame holds together, so they have to have a place in common."
  [frame looks-of piece]
  (let [at-look (reduce-kv (fn [m at looks] (reduce (fn [m look] (update m look (fnil conj []) at)) m looks)) {} looks-of)]
    (->> (for [[at rows] piece look (shown rows) to (at-look look)] (when at (mapv - to at)))
         frequencies (sort-by (comp - val)) (take 4) (mapv key))))

(defn- astonished ^double [state frame piece] (reduce-kv (fn [sum at rows] (+ (double sum) (surprise state (get frame at) rows))) 0.0 piece))

(defn- fits
  "The frames a piece may belong to, and how it lies there: [[nats id shift] ..],
  with `:new` for a new one."
  [state {:keys [frames size]} piece]
  (let [all (inc (double size))]
    (into [[(+ (astonished state {} piece) (Math/log all)) :new nil]]
          (for [[id {:keys [table size looks]}] frames shift (lays table looks piece)]
            [(+ (astonished state table (moved piece shift)) (Math/log (/ all (double size))) (Math/log (count table))) id shift]))))

(defn- changed [level id piece sign]
  (update-in level [:frames id] (fn [{:keys [table looks size]}]
                                  (let [table (with (or table {}) piece sign)]
                                    {:table table :size size :looks (reduce (fn [m at] (if-let [t (get table at)] (assoc m at (shown t)) (dissoc m at))) (or looks {}) (keys piece))}))))

(defn- taken-out [{:keys [where] :as level} key]
  (if-let [[id shift piece] (get where key)]
    (let [level (-> level (update :where dissoc key) (update :size dec))]
      (if (= 1 (get-in level [:frames id :size]))
        (update level :frames dissoc id)
        (-> level (changed id (moved piece shift) -1) (update-in [:frames id :size] dec))))
    level))

(defn- put-in [level key id shift piece]
  (let [id' (if (= id :new) (:next level) id)]
    (-> level (assoc-in [:where key] [id' shift piece]) (update :size inc) (cond-> (= id :new) (update :next inc))
        (changed id' (moved piece shift) 1) (update-in [:frames id' :size] (fnil inc 0)))))

(defn- filed
  "Files a piece in the frame that is least surprised by it, or in a new one."
  [state level key piece]
  (let [level (taken-out level key) [_ id shift] (apply min-key first (fits state level piece))] (put-in level key id shift piece)))

(defn- together
  "How much less surprising all is with two frames as one, the second laid on
  the first."
  ^double [state a b shift]
  (let [ways (fn [^long n] (reduce + 0.0 (map #(Math/log (double %)) (range 1 n)))) n (long (:size a)) m (long (:size b))]
    (- (+ (astonished state {} (:table b)) (double (ways (+ n m))))
       (+ (astonished state (:table a) (moved (:table b) shift)) (double (ways n)) (double (ways m)) (Math/log (count (:table a)))))))

(defn- joined
  "Frames that are one after all are made one, as long as that helps."
  [state level]
  (let [frames (:frames level)
        ways (for [[i a] frames [j b] frames :when (and (not= i j) (<= (long (:size b)) (long (:size a)))) shift (lays (:table a) (:looks a) (:table b))] [(together state a b shift) i j shift])
        [gain i j shift] (when (seq ways) (apply max-key first ways))]
    (if-not (and gain (< 1.0e-9 (double gain)))
      level
      (recur state (reduce (fn [level [key [_ own piece]]] (put-in (taken-out level key) key i (if own (on own shift) shift) piece))
                           level (filter #(= j (first (val %))) (:where level)))))))

(defn- settled
  "Asks for each piece again where it belongs, as if it had not been filed, and
  for the frames whether they are one."
  [state level]
  (loop [level level n 0]
    (let [now (joined state (reduce (fn [level key] (filed state level key (peek (get-in level [:where key])))) level (sort-by str (keys (:where level)))))
          same (fn [level] (into #{} (map set) (vals (group-by #(first (get-in level [:where %])) (keys (:where level))))))]
      (if (or (= n 5) (= (same now) (same level))) now (recur now (inc n))))))

;; ------------------------------------------------------- what stands at a place

(defn- standing
  "What may stand at a place that tells `rows`, [[table probability] ..]. The
  place itself is not asked, it has told already."
  [state key rows]
  (let [things (taken-out (:things state) key) all (fits state things {nil rows}) best (double (reduce min (map first all)))
        odds (mapv (fn [[c id]] [id (Math/exp (- best (double c)))]) all) sum (double (reduce + (map second odds)))]
    (mapv (fn [[id w]] [(get-in things [:frames id :table nil] {}) (/ (double w) sum)]) odds)))

(defn- chance
  "How likely an outcome is at a place that tells `rows`."
  ^double [state rows stands row out]
  (let [doubt (double (:doubt state)) of (fn [table base] (let [outs (get table row)] (/ (+ (double (get outs out 0)) (* doubt (double base))) (+ (total outs) doubt))))
        any (anywhere state row out)]
    (of rows (reduce (fn [sum [table w]] (+ (double sum) (* (double w) (double (of table any))))) 0.0 stands))))

;; -------------------------------------------------------------------- guesses

(defn- place
  "A place as a guess has it: [key, what is known of it]."
  [state {:keys [id shift rows]} at]
  (let [there (on at shift)] [[id there] (plus (get-in state [:rooms :frames id :table there] {}) (get rows at {}) 1)]))

(defn- told
  "The guess once this came at a place. What stands there has no say in it: that
  is taken from the best guess, which would prove itself right."
  [state guess at row out]
  (-> guess (update :cost + (surprise state {row (get (second (place state guess at)) row {})} {row {out 1}}))
      (update-in [:rows at row out] (fnil inc 0))))

(defn- weighed
  "The guesses by all that is known now: each is a piece as any other, and asked
  the same (see `fits`). What was thought of a step when it was taken counts no
  more."
  [{:keys [rooms] :as state} guesses]
  (mapv (fn [{:keys [id shift rows prior] :as g}] (assoc g :cost (+ (double prior) (astonished state (get-in rooms [:frames id :table] {}) (moved rows shift))))) guesses))

(defn- arrived [state {:keys [last] :as guess} at look]
  (-> (told state guess at (if-let [was (get last at)] [was nil] [nil :first]) look) (assoc :at at) (assoc-in [:last at] look)))

(defn- after
  "What a guess may become when `signal` was followed by the look."
  [{:keys [moves] :as state} {:keys [at last] :as guess} signal look]
  (let [row [(last at) signal]]
    (cond-> [(-> (told state guess at row look) (assoc-in [:last at] look))]
      (moves signal) (conj (arrived state (told state guess at row :went) (mapv + at (moves signal)) look)))))

(defn- likeliest [guesses]
  (let [best (double (reduce min (map :cost guesses)))]
    (->> guesses (sort-by :cost)
         (reduce (fn [[out seen] {:keys [id at shift] :as g}] (let [k [id (mapv + at shift) (when (= id :new) (:last g))]] (if (seen k) [out seen] [(conj out g) (conj seen k)]))) [[] #{}])
         first (take room) (mapv #(update % :cost - best)))))

(defn- begun
  "The guesses when the agent finds itself somewhere: at any place of any frame,
  or in a new one."
  [{:keys [rooms moves] :as state} look]
  (let [{:keys [frames size]} rooms all (inc (double size)) o (vec (repeat (count (val (first moves))) 0)) fresh {:at o :rows {} :last {} :shift o}]
    (likeliest
     (cons (arrived state (let [c (Math/log all)] (assoc fresh :id :new :cost c :prior c)) o look)
           (for [[id {:keys [table size]}] frames at (keys table)]
             (arrived state (let [c (+ (Math/log (/ all (double size))) (Math/log (count table)))] (assoc fresh :id id :shift at :cost c :prior c)) o look))))))

;; ----------------------------------------------------------------------- steps

(defn- retold
  "Files again what stands at places that tell something else now."
  [{:keys [things] :as state} places]
  (assoc state :things (reduce (fn [things [key rows]]
                                 (cond (= rows (get (peek (get-in things [:where key])) nil)) things
                                       (empty? rows) (taken-out things key)
                                       :else (filed state things key {nil rows})))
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
    (let [state (noted (assoc state :guesses (likeliest (weighed state (:guesses state))))) best (:best state) rooms (settled state (put-in (:rooms state) visit (:id best) (:shift best) (:rows best)))
          places (into {} (for [[id {:keys [table]}] (:frames rooms) [at rows] table] [[id at] rows]))
          state (assoc state :rooms rooms :visit (inc (long visit)) :best nil :guesses [])
          state (retold state (into places (map #(vector % {})) (remove #(contains? places %) (keys (get-in state [:things :where])))))]
      (assoc state :things (settled state (:things state))))))

(defn observe
  "`signal` led to `sensed`. Without a signal the agent finds itself somewhere."
  [state signal sensed]
  (let [state (if signal state (ended state)) [known look] (looks/learn (:looks state) sensed) state (assoc state :looks known)]
    (if (and signal (seq (:guesses state)))
      (let [state (-> state (update :steps inc) (as-> s (noted (assoc s :guesses (likeliest (mapcat #(after s % signal look) (:guesses s)))))))]
        ;; twice as much is known as when that was asked last
        (if (< (long (:steps state)) (long (:again state))) state (noted (assoc state :again (* 2 (long (:steps state))) :guesses (likeliest (weighed state (:guesses state)))))))
      (noted (assoc state :steps 0 :again 1 :guesses (begun state look))))))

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
