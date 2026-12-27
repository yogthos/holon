(ns holon.columns.frames
  "The world as frames and nothing else (#166). A room, a called function, the
  statements that rules lead to, what stands somewhere: each is a frame, and
  nothing here asks which of them it is. What is known is

  - frames, all in one `:memory`, a frame being {place what-is-there}. A place is
    where it lies on the grid of the frame;
  - what is at a place and comes of signals there, {[look signal] {outcome
    times}} (`place-rules`);
  - which frame stands there, and how it lies: what is at one place behaves as
    what is at others, and is the same frame then, wherever it stands;
  - where signals lead. Each outcome is a place: a look is the place of the frame
    that stands here which shows it, `:step` the one the grid foresees, `[:to
    frame place]` any other. A frame that stands somewhere is only told that the
    agent was gone, `:out`, and not where to: the next one like it may lead
    somewhere else.

  A piece of a way only tells what it found at a place, and how it left it. That
  it came back shows once it is known where all pieces are filed (`counted`).

  One question decides everything: to which frame does this piece belong, and how
  does it lie there, that it is least surprising, or is it a new one (`filed`). It
  is asked of what was met on a way and of what is at a place, by the same
  functions.

  A frame may lie in another one at several of its places, as a table does in a
  hall. That is not kept anywhere, it follows from what both show (`lying`), and
  tells what to expect at places that were not seen yet.

  Where a signal leads into another frame, one piece ends and the next begins.
  The way there names the piece that began and where, not the frame, so it stays
  true when that piece is filed elsewhere (`resolved`).

  Where the agent is, is a guess, and what tells two places apart that look the
  same comes later, when the right guess may be gone. So a visit is read again now
  and then by what followed (`read-again`). That is one more guess, for the same
  prices as all others."
  (:require [holon.columns.frame-topology :as topology]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.readings :as readings]
            [holon.columns.rule-proposals :as proposals]
            [holon.free-energy :as fe]))

(defn- none [] {:frames {} :with {} :where {} :next 0 :size {} :alike 0.85 :doubts [0.25 0.25 0.25 0.25] :news [0.9 0.09 0.009 0.001]})

(def ^:private links-only "The rules of a frame of which no rules are known. It has one place, and all that leads on is a link." (topology/by-rules nil))

(def nothing
  {:looks looks/nothing
   :rulesets [links-only] ; the rules that a new frame may begin with. A signal that they do not name is a link
   :held [] ; those of them that some frame has, which is what was paid for
   :memory (none) ; all frames there are
   :usual {} ; {signal {kind times}}
   :before {:memory (none) :usual {} :cost 0.0} ; all when the visit began: what was filed since is no proof
   :guesses [] :visit 0
   :most 64 ; as many guesses are kept, if as many are likely enough
   :trail [] ; what was sensed in this visit, [[signal look] ..]
   :surprise 0.0 ; of all steps, one after the other
   :hindsight 0.0 ; how much less it would have been with what was only found out later
   :log [] ; all that was sensed, and what it costs by what is known now, [[signal sensed look nats] ..]
   :moments [] ; where that was, for all visits that are over: [[piece place-in-it] ..]
   :next-fit 16})

(def ^:private news "How often something new may come, against one that came once." [0.1 1.0 10.0 100.0])

(defn- naming
  "What it takes to say which frame of a level it is, of `size` pieces, or a new
  one. `n` pieces are in frames that it may be. If there are none it is new, and
  nothing has to be said."
  ^double [level n size]
  (if (zero? (long n)) 0.0
      (- (Math/log (double (reduce + 0.0 (map (fn [w new] (* (double w) (/ (double (or size new)) (+ (double n) (double new))))) (:news level) news)))))))

(def ^:private shares "How much may hold of what is alike." [0.5 0.9 0.99 0.999])

;; ------------------------------------------------------------- one way to file

(defn- row-there "A row of what lies in a frame, with the signal as it is called there." [[look signal :as row] shift] (if (nil? look) row [look (topology/called shift signal)]))
(defn- as-there "The rows of what lies in a frame, as `row-there`." [rows shift] (if (topology/renames? shift) (update-keys rows #(row-there % shift)) rows))
(defn- moved "A piece as it lies in a frame. Places of it that are one there tell what both do." [rules piece shift]
  (if shift (reduce-kv (fn [m at rows] (let [to (topology/on rules at shift) rows (as-there rows shift)] (assoc m to (if-let [was (get m to)] (place/plus was rows 1) rows)))) {} piece) piece))
(defn- there "What a piece that lies in a frame tells of a place there." [rules piece at shift]
  (some-> (if-let [own (topology/off rules at shift)] (get piece own) (some (fn [[own rows]] (when (= at (topology/on rules own shift)) rows)) piece)) (as-there shift)))
(def ^:private spot "Where all is in the frame that stands at a place: that has no other." [])

(defn- rules-of
  "The rules of a frame. One that is new to a guess is called by which of all it has."
  [{:keys [memory rulesets]} id] (if (vector? id) (nth rulesets (peek id)) (get-in memory [:frames id :rules])))

(defn- within "The state with the rules of a frame." [state id] (assoc state :rules (rules-of state id)))

(defn- which-rules
  "What it takes to say which rules a new frame has: those that many have are likely.
  `had` tells how many have each."
  ^double [{:keys [rulesets]} had {:keys [shape]}]
  (- (Math/log (/ (+ (double (get had shape 0)) (/ 1.0 (count rulesets))) (+ (double (reduce + 0 (vals had))) 1.0)))))

(defn- rules-had "How many frames the agent has been in have which rules." [{:keys [frames]}] (frequencies (keep (fn [[_ {:keys [size rules]}]] (when (:met size) (:shape rules))) frames)))
(defn- role
  "Where a piece is, by its key: `:met` on the way of the agent, [visit piece],
  or it `:stands` at a place of a frame, [frame place]. That makes no two kinds
  of frames: what the agent met has places where others stand, and lies in others
  itself (`lying`). But what a piece tells is filed once. What a frame knows is
  asked from everywhere, by the same prices, and never told it a second time."
  [key] (if (vector? (peek key)) :stands :met))
(defn- with [frame piece sign] (reduce-kv (fn [f at rows] (let [t (place/plus (get f at {}) rows sign)] (if (empty? t) (dissoc f at) (assoc f at t)))) frame piece))

;; ------------------------------------------------------------- where ways lead

(defn- counts-as [rows as] (update-vals rows (fn [outs] (if (some vector? (keys outs)) (reduce-kv (fn [m out n] (if-let [out (if (vector? out) (as out) out)] (update m out (fnil + 0) n) m)) {} outs) outs))))

(defn- resolved
  "The rows with where ways lead by what is filed now, `[:to frame place]`. A way
  into a piece that is not filed tells nothing."
  [level rows]
  (let [{:keys [where frames]} (get level :whole level)]
    (counts-as rows (fn [[_ key at]] (when-let [[id shift] (get where key)] [:to id (topology/on (get-in frames [id :rules]) at shift)])))))

(defn- dest
  "How likely a way leads to a certain place of a frame, if nothing is known of
  it: by how many of all `n` pieces the frame has, `size`, and to any of the
  places that are `known` of it or to one more, if it can have more."
  ^double [rules level n size known]
  (/ (Math/exp (- (naming level n size))) (max 1.0 (+ (double known) (if (topology/more? rules known) 1.0 0.0)))))

(defn- into-filed
  "How likely a way leads to a certain place of a frame, as all is filed now. The
  piece it comes from is one more than there are."
  ^double [level id]
  (let [{:keys [table size rules]} (get-in level [:frames id])] (dest rules level (inc (long (get-in level [:size :met] 0))) (:met size) (count table))))

(defn- agreeing
  "At how many places something that shows `looks`, {place looks}, is like a frame
  with the same `rules` for each way to lay it there, {shift places}."
  [rules looks-of looks]
  (let [at-look (reduce-kv (fn [m at looks] (reduce (fn [m look] (update m look (fnil conj []) at)) m looks)) {} looks-of)]
    (frequencies (for [[at some-looks] looks look some-looks to (at-look look) shift (topology/origins rules at to (keys looks-of))] shift))))

(defn- lays
  "The ways to lay a piece on a frame, those that agree in most places first. A
  frame holds together, so they have to have a place in common."
  [rules looks-of piece]
  (->> (agreeing rules looks-of (update-vals piece place/shown)) (sort-by (comp - val)) (take 4) (mapv key)))

(defn- lying
  "Which other frames may lie in one that shows `looks` at its places, {place
  look}, and how: [[odds share id shift places] ..], best first and against that
  none does. It has to be said that one begins there, which is as rare as that
  something new stands at a place, which one, and at which of its places. Then
  each of the `places` that both have is as the other one has it, or something
  else is there. How much of it holds, the `share`, each tells for itself. Two
  that look the same are the least to be asked. Both have the same `:rules`. `:but`
  is a frame of the level that is left out."
  [{:keys [rules] :as state} {:keys [frames size but] :as level} id looks]
  (let [alike (frequencies (mapcat (:with level) (vals looks))) ; how many looks each has in common with it
        others (when (next looks) (filterv (fn [[other frame]] (and (next (:looks frame)) (topology/same? rules (:rules frame)) (not= other id) (not= other but))) frames)) all (reduce + 0 (map (comp :met :size val) others))
        begins (naming level (get size :stands 0) nil) looks' (update-vals looks vector)]
    (sort-by (comp - first)
             (for [[other {:keys [table size] :as frame}] others :when (< 1 (long (alike other 0))) :let [odds (/ (Math/exp (- (+ begins (naming level all (:met size))))) (* (count shares) (count table)))]
                   [shift alike] (agreeing rules (:looks frame) looks') :when (< 1 (long alike))
                   :let [places (filterv #(contains? table (topology/on rules % shift)) (keys looks))
                         by-share (reduce (fn [by-share at]
                                            (let [look (looks at) more (/ (place/first-look state level (table (topology/on rules at shift)) look) (place/anywhere state [nil ::place/first] look))]
                                              (mapv (fn [odds share] (* (double odds) (+ (- 1.0 (double share)) (* (double share) more)))) by-share shares)))
                                          (mapv (constantly odds) shares) places)
                         odds (double (reduce + by-share))]]
               [odds (/ (double (reduce + (map * by-share shares))) odds) other shift places]))))

(defn- remembering
  "The state with `:lying` as a function that asks only once what may lie in a
  frame of a level."
  [state]
  (let [ask (memoize (fn [rules level id looks] (lying (assoc state :rules rules) level id looks)))] (assoc state :lying (fn [{:keys [rules]} level id looks] (ask rules (select-keys level [:frames :with :size :doubts :news :but]) id looks)))))

(defn- arranged
  "How much less surprising the places are that a frame shows for the first time,
  `now` {place look}, as other frames may lie there, by what it showed before. Two
  that lie at the same place exclude each other."
  ^double [{:keys [lying] :as state} level id before now]
  (let [all (fn [looks]
              (loop [sum 0.0 [[odds _ _ _ places] & more] (lying state level id looks) taken #{}]
                (cond (or (nil? odds) (< (double odds) 0.01)) sum
                      (some taken places) (recur sum more taken)
                      :else (recur (+ sum (Math/log (+ 1.0 (double odds)))) more (into taken places)))))]
    (if (empty? now) 0.0 (- (double (all (merge before now))) (double (all before))))))

(defn- alikes
  "The frames that a piece may belong to by what its places showed first, {id how
  many pieces of it are where this one is}. What came of signals there tells how
  well it fits. Did it name more frames as well, it would count twice."
  [{:keys [frames with]} role piece]
  (into {} (comp (mapcat (fn [[_ rows]] (keys (get rows [nil ::place/first])))) (mapcat with) (distinct) (keep (fn [id] (when-let [size (get-in frames [id :size role])] [id size])))) piece))

(defn- fits
  "The frames a piece may belong to, and how it lies there: [[nats id shift] ..],
  with `:new` for a new one. They have the `rules` of the piece. `cost` tells how
  surprising the piece is in a frame, `laid` how it counts there, `said` what it
  takes to say that it is there, if a way led to it, and `ruled` which rules a new
  one has. How it `lies` by now is one of the ways."
  [{:keys [frames] :as level} rules cost role piece & [{:keys [said laid ruled lies]}]]
  (let [some-of (alikes level role piece) all (reduce + 0 (vals some-of)) laid (or laid (constantly piece))]
    (into [[(+ (double (cost level :new (laid :new nil) nil)) (double (if said (said :new nil) (naming level all nil))) (double (or ruled 0.0))) :new nil]]
          (for [[id size] some-of :let [{:keys [table looks] :as frame} (frames id)] shift (distinct (concat (when (= id (first lies)) [(second lies)]) (when (topology/same? rules (:rules frame)) (lays rules looks piece))))]
            [(+ (double (cost level id (laid id shift) shift)) (double (if said (said id shift) (+ (naming level all size) (Math/log (count table)))))) id shift]))))

(declare in-frame taken-out)

(defn- standing-cost
  "How surprising what a place tells is if nothing is known but the frames there
  are, any of which may stand there. `key` is what it was filed as itself, which
  is no proof."
  ^double [state level key rows]
  (let [costs (map first (fits (taken-out level key) links-only (in-frame state nil) :stands {spot rows})) best (double (reduce min costs))]
    (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) costs)))))))

(defn- in-frame
  "How surprising a piece is in a frame. Each part of it is as the frame has it,
  or something else is there. The parts of what was met on a way are its places,
  and `other` tells how surprising it is if any frame may stand there, by which
  signals the rules name, the place and its rows. Those of
  what stands at a place are what came of a signal while a look was shown, and
  something else is what is usual. What is shown first calls up the frames that
  have it, so it is told before it is asked which one it is. `shift` tells how the
  piece lies in the frame, `id`, and what other frames may lie at places that are
  new to it (`arranged`). That saves no more than what these places show, as if it
  might have been any look. If it is dearer than `most` even so, that is enough."
  [state other]
  (fn [level id piece shift & [most]]
    (let [{:keys [table rules]} (get-in level [:frames id]) state (if (and other rules) (assoc state :rules rules) state) to (memoize (fn [_ [_ id]] (into-filed level id)))
          part (fn [known row outs]
                 (let [base #(place/anywhere state row %) other (place/run-cost level nil outs base)]
                   (if (and known (not= ::place/first (peek row))) (place/either (:alike level) (place/run-cost level known outs base) other) other)))
          told (double (reduce-kv (fn [sum at rows]
                                    (let [known (get table (topology/on rules at shift)) rows (as-there rows shift)]
                                      (+ (double sum)
                                         (if other (double (place/place-cost state level to (partial other (:names (:rules state)) at) (some->> known (resolved level)) (resolved level rows)))
                                             (place/of-all #(part (get known %1) %1 %2) rows)))))
                                  0.0 piece))
          new (when other (place/all-found (reduce-kv (fn [m at rows] (let [at (topology/on rules at shift)] (if (contains? table at) m (assoc m at rows)))) {} piece)))]
      (if (or (empty? new) (and most (<= (double most) (- told (* (count new) (Math/log (inc (double (count (get-in state [:looks :looks])))))))))) told
          (- told (arranged state level id (place/all-found table) new))))))

(defn- indexed
  "The memory with which frames have a look, `:with` {look #{id}}."
  [level id was now]
  (update level :with (fn [with]
                        (let [was (into #{} (mapcat val) was) now (into #{} (mapcat val) now)]
                          (as-> with w
                            (reduce (fn [w look] (let [ids (disj (get w look) id)] (if (empty? ids) (dissoc w look) (assoc w look ids)))) w (remove now was))
                            (reduce (fn [w look] (update w look (fnil conj #{}) id)) w (remove was now)))))))

(defn- changed [level id piece sign]
  (let [{:keys [table looks size rules]} (get-in level [:frames id]) now (with (or table {}) piece sign)
        looks' (reduce (fn [m at] (if-let [t (get now at)] (assoc m at (place/shown t)) (dissoc m at))) (or looks {}) (keys piece))]
    (-> level (assoc-in [:frames id] {:table now :size size :looks looks' :rules rules}) (indexed id looks looks'))))

(defn- as-left
  "What a place of a frame showed when the agent left it last in the visit,
  before this piece, nil if it was not there."
  [{:keys [where frames]} [visit k] id at]
  (loop [k (dec (long k))]
    (when-not (neg? k)
      (let [[of shift piece] (get where [visit k])] (if-let [rows (when (= of id) (there (get-in frames [id :rules]) piece at shift))] (place/left rows) (recur (dec k)))))))

(defn- counted
  "The piece as it counts where it is laid."
  [level key id shift piece]
  (if (= :stands (role key)) piece
      (reduce-kv (fn [m at rows] (assoc m at (place/after rows (when-not (= :new id) (as-left level key id (topology/on (get-in level [:frames id :rules]) at shift)))))) {} piece)))

(defn- taken-out [{:keys [where] :as level} key]
  (if-let [[id shift _ piece] (get where key)]
    (let [less (fn [size] (if (= 1 (long (size (role key)))) (dissoc size (role key)) (update size (role key) dec))) level (-> level (update :where dissoc key) (update :size less)) left (less (get-in level [:frames id :size]))]
      (if (empty? left)
        (-> level (indexed id (get-in level [:frames id :looks]) {}) (update :frames dissoc id))
        (-> level (changed id (moved (get-in level [:frames id :rules]) piece shift) -1) (assoc-in [:frames id :size] left))))
    level))

(defn- put-in "The level with a piece in a frame. If that is new it begins with these rules, and goes its own way from then on." [level key id shift piece rules]
  (let [id' (if (= id :new) (:next level) id) level (update-in level [:frames id' :rules] #(or % (topology/for-frame rules id'))) now (counted level key id shift piece)]
    (-> level (assoc-in [:where key] [id' shift piece now]) (update-in [:size (role key)] (fnil inc 0)) (cond-> (= id :new) (update :next inc))
        (changed id' (moved (get-in level [:frames id' :rules]) now shift) 1) (update-in [:frames id' :size (role key)] (fnil inc 0)))))

(defn- entries
  "From where a way led into pieces: {piece [piece place row place-in-it]}."
  [where]
  (into {} (for [[from [_ _ piece]] where [at rows] piece [row outs] rows out (keys outs) :when (vector? out) :let [[_ key to] out]] [key [from at row to]])))

(defn- way-in
  "The row of the place a way led from into a piece, as it is filed now."
  [level [from at row]]
  (let [[id shift] (get-in level [:where from]) row (row-there row shift)] (get (resolved level (select-keys (get-in level [:frames id :table (topology/on (get-in level [:frames id :rules]) at shift)]) [row])) row)))

(defn- said
  "What it takes to say where a piece is that a way led into: that this is where
  the way leads."
  [{:keys [state entry]} level key]
  (when-let [[_ _ row to :as from] (get entry key)]
    (let [known (way-in level from)]
      (fn [id shift] (place/run-cost level known {[:to id (topology/on (get-in level [:frames id :rules]) to shift)] 1} #(place/usually state (fn [_ [_ id]] (into-filed level id)) row %))))))

(defn- ruled "What it takes to say which rules a piece has that is in a new frame. What stands at a place has none." ^double [{:keys [state rules]} level key] (if (= :stands (role key)) 0.0 (which-rules state (rules-had level) (rules key))))

(defn- filed
  "Files a piece in the frame that is least surprised by it, or in a new one.
  `asks` has the `:cost` for each piece, the `:rules` by which its own places are
  called, and the `:entry` of those that a way led into."
  [{:keys [cost rules] :as asks} level key piece]
  (let [lies (get-in level [:where key]) level (taken-out level key) own (rules key) [_ id shift] (apply min-key first (fits level own (cost key) (role key) piece {:said (said asks level key) :laid (fn [id shift] (counted level key id shift piece)) :ruled (ruled asks level key) :lies lies}))] (put-in level key id shift piece own)))

(defn- together
  "How much less surprising all is with two frames as one, the second laid on
  the first. `alone` is how surprising the second is by itself. `came` tells how
  many pieces of a frame no way led into."
  ^double [cost level came alone [i a] [j b] shift]
  (let [ways (fn [^long n] (reduce + 0.0 (map #(Math/log (double %)) (range 1 n)))) n (long (came i)) m (long (came j))
        most (- (+ (double alone) (double (ways (+ n m)))) (+ (double (ways n)) (double (ways m)) (Math/log (count (:table a))) (Math/log (double (reduce + (map * (:news level) news))))))]
    (- most (double (cost (assoc level :but j) i (:table b) shift most)))))

(defn- in-order "Filed pieces, those met on the way as they came." [filed]
  (let [{:keys [met stands]} (group-by (comp role key) filed)] (concat (sort-by key met) (sort-by (comp str key) stands))))

(defn- one-by-one
  "What each piece found when it was filed where it is, one after the other as
  they came: [key, level by then, the frame, the piece as it counts, how
  it lies there, pieces in frames it might have been, those in its own]. If a way
  was known to lead there, nothing was left to say."
  [{:keys [entry mine?]} {:keys [where frames] :as level}]
  (loop [[[key [id shift piece]] & more] (in-order (filter (comp mine? key) where)) level (assoc (merge (none) (select-keys level [:alike :doubts :news])) :whole level) out []]
    (if (nil? key) out
        (let [size (get-in level [:frames id :size (role key)]) rules (get-in frames [id :rules]) [_ _ _ to :as from] (get entry key)
              n (cond (nil? from) (reduce + 0 (vals (cond-> (alikes level (role key) piece) size (assoc id size))))
                      (< 1 (long (get (way-in level from) [:to id (topology/on rules to shift)] 0))) 0
                      :else (get-in level [:size (role key)] 0))]
          (recur more (put-in level key id shift piece rules) (conj out [key level id (counted level key id shift piece) shift n size]))))))

(defn- all-surprise
  "How surprising all pieces are where they are filed, one after the other."
  ^double [{:keys [cost entry] :as asks} level]
  (reduce (fn [sum [key by-then id piece shift n size]] (+ (double sum) (double ((cost key) by-then id piece shift)) (if (entry key) 0.0 (+ (naming level n size) (Math/log (max 1 (count (get-in by-then [:frames id :table])))))) (if size 0.0 (ruled asks by-then key)))) 0.0 (one-by-one asks level)))

(defn- telling
  "What some pieces tell of how much holds of what is alike, and of how often
  there was a new frame where it might have been a known one: the logarithm of
  how likely they are, for each of the `shares` and of the `news`."
  [{:keys [cost] :as asks} level]
  (let [found (one-by-one asks level)]
    [(mapv (fn [alike] (- (double (reduce (fn [sum [key by-then id piece shift]] (+ (double sum) (double ((cost key) (assoc by-then :alike alike) id piece shift)))) 0.0 found)))) shares)
     (mapv (fn [new] (reduce (fn [sum [_ _ _ _ _ n size]] (if (zero? (long n)) sum (+ (double sum) (Math/log (/ (if size 1.0 (double new)) (+ (double n) (double new))))))) 0.0 found)) news)]))

(defn- learned
  "The level with the odds that all pieces tell. The fewer frames the better,
  until that tells otherwise."
  [level tells]
  (let [[alike new] (apply map #(apply mapv + %&) tells)]
    (assoc level :alike (reduce + (map * shares (fe/belief alike))) :news (fe/belief (map (fn [sum new] (- (double sum) (Math/log (double new)))) new news)))))

(defn- told-again
  "The level with some pieces as they count one after the other. Where a piece is
  filed says how it left its places, and so what later ones found there."
  [{:keys [mine?]} {:keys [frames where] :as level}]
  (let [mine (in-order (filter (comp mine? key) where))]
    (if (every? (fn [[key [_ _ piece now]]] (identical? piece now)) mine) level
        (reduce (fn [level [key [id shift piece]]] (put-in level key id shift piece (get-in frames [id :rules]))) (reduce taken-out level (map first mine)) mine))))

(defn- joined
  "Frames that are one after all are made one, as long as that helps. They have the
  same rules."
  [{:keys [cost entry mine?] :as asks} level]
  (let [mine (filter (comp mine? key) (:where level)) one-of (into {} (map (fn [[key [id shift]]] [id [key shift]])) mine) frames (select-keys (:frames level) (keys one-of)) size (fn [frame] (long (reduce + 0 (vals (:size frame)))))
        came (frequencies (map (comp first val) (remove (comp entry key) mine))) came #(get came % 0)
        ways (for [[j b] frames :let [[key own] (one-of j) cost (cost key own (:rules b)) alone (delay (cost (assoc level :but j) :new (:table b) nil))] [i a] frames :when (and (not= i j) (topology/same? (:rules a) (:rules b)) (<= (long (size b)) (long (size a)))) shift (lays (:rules a) (:looks a) (:table b))
                   :let [gain (together cost level came @alone [i a] [j b] shift)] :when (< 1.0e-9 (double gain))] [gain i j shift])
        all (delay (- (all-surprise asks level) 1.0e-9))
        now (first (for [[_ i j shift] (sort-by (comp - first) ways)
                         :let [now (told-again asks (reduce (fn [level [key [_ own piece]]] (put-in (taken-out level key) key i (topology/then (get-in frames [i :rules]) own shift) piece nil)) level (filter #(= j (first (val %))) (:where level))))] :when (< (all-surprise asks now) (double @all))]
                     now))]
    (if now (recur asks now) level)))

(defn- settled
  "Asks for each of some pieces, those that are `:mine?`, where it belongs, as if
  it had not been filed, for their frames whether they are one, and how much what
  is alike is alike, which all others tell too. All is filed from nothing as well,
  and from each in a frame of its own: what was mixed up does not come apart one
  by one."
  [{:keys [mine? rules] :as asks} level]
  (let [asks (update asks :cost memoize) others (telling (assoc asks :mine? (complement mine?)) level) learned (fn [level] (learned level [others (telling asks level)]))
        pieces (map (fn [[key [_ _ piece]]] [key piece]) (in-order (filter (comp mine? key) (:where level))))
        pass (fn [level] (joined asks (told-again asks (reduce (fn [level [key piece]] (filed asks level key piece)) level pieces))))
        same (fn [level] (into #{} (map set) (vals (group-by #(first (get-in level [:where %])) (map first pieces)))))
        from (fn [level] (loop [level (learned level) n 0] (let [now (learned (pass level))] (if (or (= n 5) (= (same now) (same level))) now (recur now (inc n))))))
        empty (reduce taken-out level (map first pieces))
        apart (joined asks (learned (reduce (fn [level [key piece]] (put-in level key :new nil piece (rules key))) empty pieces)))]
    (second (reduce (fn [[best _ :as a] level] (let [cost (double (all-surprise asks level))] (if (< cost (- (double best) 1.0e-9)) [cost level] a))) [##Inf level] (map from [level empty apart])))))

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

(defn- known-at
  "What is filed of a place."
  [{:keys [memory]} [id at]]
  (some->> (get-in memory [:frames id :table at]) (resolved memory)))

(declare first-moments)

(defn- asking
  "The state for as long as nothing is learned. What is filed of a place is asked
  once, and so is what may stand at places that tell the same, in which frames
  the agent has been, `:been`: it may be led there again, and when it was where
  for the first time, `:first-at`."
  [{:keys [before memory known] :as state}]
  (if known state
      (assoc (remembering state) :been (into [] (comp (filter (comp :met :size val)) (map key)) (:frames memory)) :known (memoize #(known-at state %)) :first-at (first-moments state)
             :nats (memoize (fn [names usual rows] (standing-cost (assoc state :usual usual :rules {:names names}) (:memory before) nil rows)))))) ; of the rules only which signals they name counts there

(defn- usual-of "What usually comes of the signals of some rows by a guess." [{:keys [usual]} rules rows] (select-keys usual (map #(place/as-usual rules (peek %)) (keys rows))))

(defn- guess-cost
  "How surprising it is what a guess has of a place, by what was known before
  the visit. What was filed since is taken from the best guess, which would
  prove itself right. What another frame lying there foretold of a place that is
  new to its frame, `:foretold`, is taken off."
  ^double [{:keys [memory nats known] :as state} {:keys [said usual foretold] :as guess} [id :as place] rows]
  (let [as-filed (known place) {:keys [names] :as rules} (rules-of state id)]
    (- (place/place-cost (assoc state :usual usual :rules rules) memory #(get said [place %1 %2]) #(nats names (usual-of guess rules rows) %) as-filed rows) (if as-filed 0.0 (double (get foretold place 0.0))))))

(defn- so-far
  "How surprising it is what the guess has of a place, by what is known now. More
  may be known than when it came, and that is no news."
  ^double [state guess place]
  (if-let [rows (get-in guess [:rows place])] (double (guess-cost state guess place rows)) 0.0))

(defn- dearer
  "How much more surprising a place of a guess is with one more outcome of a row,
  as a function of that outcome and of how likely a way leads there. It is the
  `guess-cost` with it less that without it, both by what is known now. What the
  other rows cost stays the same and is asked once."
  [{:keys [memory nats known] :as state} {:keys [said usual] :as guess} [id :as place] row]
  (let [{:keys [names] :as rules} (rules-of state id) state (assoc state :usual usual :rules rules) rows (get-in guess [:rows place] {}) outs (get rows row {}) others (dissoc rows row) table (known place) usual (usual-of guess rules (assoc others row {}))
        by (fn [to] (place/row-costs state memory to table)) to #(get said [place %1 %2]) [told led] (mapv #(place/of-all % others) (by to))
        cost (fn [outs to] (let [[as-known gone] (by to) else (+ (double (nats names usual (place/plain (if (empty? outs) others (assoc others row outs))))) (double led) (double (gone row outs)))]
                             (if table (place/either (:alike memory) (+ (double told) (double (as-known row outs))) else) else)))
        without (double (cost outs to))]
    (fn [out p] (- (double (cost (update outs out (fnil inc 0)) (fn [row to-out] (or (to row to-out) (when (= out to-out) p))))) without))))

(defn- told
  "The guess once this came where it is, for so many nats. `own-row` and `as` are how
  the piece has the row and what came of it. That a signal does what it did there
  before says nothing of other places, so what is usual counts it once. When the
  agent comes back something may have changed each time."
  [{:keys [known] :as state} {:keys [frame at own pieces] :as guess} [_ signal :as row] out [own-row as] nats]
  (let [place [frame at] new? (or (nil? signal) (not (or (get-in guess [:rows place row out]) (get-in (known place) [row out]))))]
    (-> guess (update :cost + nats) (update-in [:rows place row out] (fnil inc 0)) (cond-> (and new? (not= ::place/first signal)) (update-in [:usual (place/as-usual (rules-of state frame) signal) (place/kind row out)] (fnil inc 0)))
        (update-in [:pieces (dec (count pieces)) 1 own own-row as] (fnil inc 0)))))

(defn- showing
  "The guess with what its place shows now."
  [{:keys [frame at own pieces] :as guess} look]
  (let [k (dec (count pieces))]
    (-> guess (assoc-in [:last [frame at]] look) (assoc-in [:pieces k 1 own [nil ::place/left]] {look 1}) (update :way conj [k own]))))

(defn- told-of
  "The looks that something tells of for a row of a place: what came of it there, in
  this visit and before, and wherever that stands which may stand there. All others
  are as likely as each other."
  [{:keys [before known]} guess place row]
  (let [rows (get-in guess [:rows place]) {:keys [with frames]} (:memory before) looks (fn [table] (remove place/gone? (keys (get table row))))]
    (into (if (first row) #{(first row)} #{}) (mapcat looks) (list* rows (known place) (map #(get-in frames [% :table spot]) (distinct (mapcat with (keys (get rows [nil ::place/first])))))))))

(defn- lies "How the piece where the agent is lies in its frame, by a guess." [{:keys [pieces]}] (peek (peek pieces)))
(defn- was-at "Where the agent was at a moment, as the pieces of the guess lie now." [state {:keys [pieces way]} moment]
  (let [[k at] (way moment) [frame _ shift] (pieces k)] [frame (topology/on (rules-of state frame) at shift)]))

(defn- at-moment "Where the agent was at any moment: as all is filed now, or by a guess if that was in this visit." [{:keys [moments memory] :as state} guess moment]
  (if-let [[key own] (get moments moment)]
    (let [[id shift] (get-in memory [:where key])] [id (topology/on (get-in memory [:frames id :rules]) own shift)])
    (when (< -1 (- (long moment) (count moments)) (count (:way guess))) (was-at state guess (- (long moment) (count moments))))))

(defn- first-moments
  "When the agent was for the first time in each frame and at each place, {[frame] moment
  [frame place] moment}, as a function of which guess that is by, nil for none."
  [{:keys [moments guesses] :as state}]
  (let [on (fn [known from places] (reduce-kv (fn [known i place] (reduce (fn [known of] (if (contains? known of) known (assoc known of (+ (long from) (long i))))) known [(subvec place 0 1) place])) known places))
        filed (delay (on {} 0 (mapv #(at-moment state nil %) (range (count moments)))))]
    (memoize (fn [k] (if k (let [guess (nth guesses k)] (on @filed (count moments) (mapv #(was-at state guess %) (range (count (:way guess)))))) @filed)))))

(defn- by-pieces
  "What a place tells by the pieces of a guess that were there, one after the
  other, and what it shows at last: [rows look]."
  [state pieces id at]
  (let [rules (rules-of state id) [rows look] (reduce (fn [[rows was :as so-far] [frame piece shift]] (if-let [own (when (= frame id) (there rules piece at shift))] [(place/plus rows (place/after own was) 1) (place/left own)] so-far)) [{} nil] pieces)]
    [(counts-as rows (fn [[_ k to]] (let [[frame _ shift] (nth pieces k)] [:to frame (topology/on (rules-of state frame) to shift)]))) look]))

(defn- weighed
  "The guesses by all that is known now: each is a piece as any other. What was
  thought of a step when it was taken counts no more."
  [state guesses]
  (let [state (asking state)] (mapv (fn [{:keys [rows prior] :as g}]
                                       (assoc g :cost (reduce-kv (fn [sum place rows] (+ (double sum) (guess-cost state g place rows))) (double prior) rows)))
                                     guesses)))

(defn- coming "The row of a place that tells what is shown when the agent comes there." [{:keys [last]} place] (if-let [was (get last place)] [was nil] [nil ::place/first]))

(defn- arriving "How much it takes that a place shows the look when the agent comes there." ^double [state guess place look] ((dearer state guess place (coming guess place)) look nil))

(defn- arrived [state {:keys [frame at own pieces] :as guess} look nats]
  (let [row (coming guess [frame at]) own-row (if (get-in (peek pieces) [1 own]) row [nil ::place/first])]
    (-> (told state guess row look [own-row look] nats) (showing look) (update-in [:places frame] (fnil conj #{}) at))))

(defn- met
  "The places a guess knows of a frame."
  [{:keys [memory]} {:keys [places]} id]
  (into (get places id #{}) (keys (get-in memory [:frames id :table]))))

(defn- unmet
  "The guess at a place that is new to its frame. A new frame may be a part of
  another one that was not seen yet, `:open` tells how likely of which. This might
  have been any place that is known of that one, or one more. Here it is one more, if
  that one can have more."
  [state {:keys [frame open] :as guess}]
  (reduce-kv (fn [guess part odds]
               (let [other (fn [id] (cond (nil? id) nil (= part frame) id (= id frame) part)) left (into {} (map (fn [[id p]] [id (if-let [o (other id)] (let [n (count (met state guess o))] (if (topology/more? (rules-of state o) n) (/ (double p) (inc n)) 0.0)) p)])) odds)
                     all (double (reduce + 0.0 (vals left))) nats (- (Math/log all))]
                 (-> guess (assoc-in [:open part] (update-vals left #(/ (double %) all))) (update :cost + nats) (update :prior + nats))))
             guess open))

(defn- laid
  "The guess with one of its frames laid on another, for as much as it takes to
  say so. The pieces stay what they are, so what leads to them does too, and what
  was said stays said. What is known there, or was found by both, is weighed
  again."
  [state {:keys [frame at pieces last rows said sizes places open] :as guess} from to shift nats]
  (let [rules (rules-of state to) over (fn [[id at :as place]] (if (= id from) [to (topology/on rules at shift)] place)) as-over (fn [[id] rows] (if (= id from) (as-there rows shift) rows)) led (fn [out] (if (vector? out) (into [:to] (over (subvec out 1))) out))
        pieces' (mapv (fn [[id piece own :as all]] (if (= id from) [to piece (topology/then rules own shift)] all)) pieces)
        both (into {} (for [[id :as place] (keys rows) :when (= id from) :let [there (over place)] :when (rows there)] [there (apply by-pieces state pieces' there)]))
        rows' (merge (into {} (map (fn [[place rows]] [(over place) (update-vals (as-over place rows) (fn [outs] (reduce-kv (fn [o out n] (update o (led out) (fnil + 0) n)) {} outs)))])) rows) (update-vals both first))
        last' (merge (update-keys last over) (update-vals both peek))
        new (merge guess {:rows rows' :last last' :said (into {} (map (fn [[[[id :as place] row out] p]] [[(over place) (if (= id from) (row-there row shift) row) (led out)] p])) said)
                          :pieces pieces' :foretold (into {} (comp (map (fn [[place nats]] [(over place) nats])) (remove #(known-at state (first %)))) (:foretold guess))
                          :sizes (-> (dissoc sizes from) (update to (fnil + 0) (sizes from))) :places (-> (dissoc places from) (update to (fnil into #{}) (map #(topology/on rules % shift)) (places from)))
                          :open (update-vals (dissoc open from) (fn [odds] (if-let [p (get odds from)] (-> (dissoc odds from) (update to (fnil + 0.0) p)) odds)))
                          :frame (first (over [frame at])) :at (peek (over [frame at]))})
        other (filter #(not (and (= % (over %)) (= (rows %) (rows' %)))) (keys rows)) sum (fn [guess places] (double (reduce + 0.0 (map #(so-far state guess %) places))))]
    (-> new (update :prior + nats) (update :cost + nats (- (sum new (distinct (map over other))) (sum guess other))))))

(defn- known-again
  "What a guess may become at a place that is new to its frame: that a new frame
  is a part of another one, as this place is known of that. Only the first place
  that is known of both tells, later ones were possible then as well."
  [{:keys [memory] :as state} {:keys [frame at last rows open] :as guess}]
  (let [look (get last [frame at]) with (get-in memory [:with look] #{}) rules (rules-of state frame)]
    (for [[part odds] open [id p] odds :when (and id (or (= part frame) (= id frame)))
          :let [other (if (= part frame) id part) own (get-in guess [:places other])] :when (or own (with other))
          :let [there (reduce (fn [m at] (update m at (fnil into #{}) (place/shown (get rows [other at])))) (get-in memory [:frames other :looks] {}) own)]
          shift (lays rules there {at {[nil ::place/first] {look 1}}}) :let [back (topology/inverse rules shift)]
          :when (and (or back (= part frame)) (let [ats (met state guess other)] (not-any? #(and (not= at %) (contains? ats (topology/on rules % shift))) (met state guess frame))))]
      (if (= part frame) (laid state guess frame id shift (- (Math/log (double p)))) (laid state guess part frame back (- (Math/log (double p))))))))

(defn- foreseen
  "What a place shows that is new to its frame, as far as other frames that may
  lie there tell, {look how likely}. They are told by what the places showed
  first: what became of one since hides nothing."
  [{:keys [memory lying] :as state} {:keys [rows]} known [id at]]
  (let [rules (rules-of state id) shown (reduce (fn [m q] (if-let [look (or (place/found (get rows [id q])) (place/found (get-in memory [:frames id :table q])))] (assoc m q look) m)) {} known)
        here (for [[odds share other shift] (lying (within state id) memory id shown) :let [rows (get-in memory [:frames other :table (topology/on rules at shift)])] :when rows] [odds share rows]) all (double (reduce + 1.0 (map first here)))]
    (reduce (fn [m [odds share rows]] (reduce (fn [m look] (update m look (fnil + 0.0) (* (/ (double odds) all) (double share) (place/first-look state memory rows look)))) m (keys (get rows [nil ::place/first])))) {} here)))

(defn- arrival
  "What it takes that a place shows a look when the agent comes there, `:nats` as a
  function of the look, and which looks something is `:told` of there. If the place is
  new to its frame, other frames that may lie there tell what it shows, `:gain` is
  what that saves."
  [state guess [id at :as place]]
  (let [known (met state guess id) row (coming guess place) nats (dearer state guess place row)]
    (if (contains? known at)
      {:nats #(nats % nil) :gain (constantly 0.0) :told (delay (told-of state guess place row))}
      (let [others (foreseen state guess known place) left (- 1.0 (double (reduce + 0.0 (vals others))))
            gain (fn [look] (if (empty? others) 0.0 (Math/log (+ left (/ (double (get others look 0.0)) (place/anywhere state [nil ::place/first] look))))))]
        {:nats #(- (double (nats % nil)) (double (gain %))) :gain gain :told (delay (set (keys others)))}))))

(defn- onward
  "What a guess may become if `signal` was followed by the look within the frame.
  `nats` tells what an outcome takes, and `may?` whether a guess may have the
  agent at a place now."
  [state {:keys [at own frame last] :as guess} nats signal look may?]
  (let [rules (rules-of state frame) by (lies guess) own-row [(last [frame at]) signal] row (row-there own-row by) to (topology/leads rules at (peek row)) stays (when (may? guess [frame at]) [(-> (told state guess row look [own-row look] (nats look nil)) (showing look))])]
    (into (or stays [])
          (when to
            (let [went (assoc (told state guess row :step [own-row :step] (nats :step nil)) :at to :own (topology/leads (topology/rules-in rules by) own signal))]
              (if (contains? (met state guess frame) to) (when (may? guess [frame to]) [(arrived state went look (arriving state went [frame to] look))])
                  (let [{:keys [nats gain]} (arrival state went [frame to]) gain (double (gain look))
                        there (cond-> (arrived state (unmet state went) look (nats look)) (not (zero? gain)) (assoc-in [:foretold [frame to]] gain))]
                    (concat (when (may? guess [frame to]) [there]) (filter (fn [{:keys [frame at] :as laid}] (may? laid [frame at])) (known-again state there))))))))))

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
    (update memory :news (fn [odds] (fe/belief (mapv (fn [p new] (- (+ (Math/log (double p)) (* fresh (Math/log (double new)))) (place/rising (+ n (double new)) times))) odds news))))))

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

(defn- ways-on
  "Where a signal may lead if no step does: the `choices`, with what came of the `row`
  so far, `:known`, and how much is `:left` for each place that no way was said to lead to.
  What leads back `here` did not lead on, and where a step leads it was the step, so these
  are `:none`. What was said of ways from here stays said, the others share the rest."
  [state {:keys [at frame said] :as guess} row]
  (let [here [frame at] gone (get-in guess [:rows here row]) none (into #{here} (when-let [to (topology/leads (rules-of state frame) at (peek row))] [[frame to]]))
        {:keys [each] :as may-be} (choices state guess) before (filter vector? (keys gone)) now (fn [[id to]] (let [[ats p] (each id)] (if (contains? ats to) (double p) 0.0)))]
    (assoc may-be :known (merge (get ((:known state) here) row) gone) :none none
           :left (/ (- 1.0 (double (reduce + 0.0 (map #(get said [here row %] 0.0) before)))) (- 1.0 (double (reduce + 0.0 (map now (into none (map #(subvec % 1)) before)))))))))

(defn- elsewhere
  "What a guess may become if the signal led to a place no step leads to, in this
  or another frame or in a new one. Those that cost more than `most` are left
  out."
  [state {:keys [at frame last pieces cost] :as guess} nats signal look may? most]
  (when (< (double cost) (double most))
    (let [here [frame at] own-row [(last here) signal] row (row-there own-row (lies guess)) most (double most) {:keys [each known none left] :as may-be} (ways-on state guess row) left (double left)
          ends (fn [[id [ats p] open]]
                 (let [p (* (double p) left) any (double (nats [:to id nil] p))] ; as any place that no way led to yet
                   (for [to ats :let [place [id to] out [:to id to]] :when (and (not (contains? none place)) (may? guess place))
                         :let [by-it (double (if (contains? known out) (nats out p) any)) so (+ (double cost) by-it)] :when (<= so most)
                         :let [seen (arriving state guess place look)] :when (<= (+ so seen) most)]
                     (arrived state (begins (told state (update-in guess [:said [here row out]] #(or % p)) row out [own-row [:to (count pieces) to]] by-it) id to open) look seen))))]
      (mapcat ends (concat (for [[id at likely open] (fresh state guess may-be)] [id [[at] likely] open]) each)))))

(defn- evidence
  "How surprising all guesses together are."
  ^double [guesses]
  (let [best (double (reduce min (map :cost guesses)))] (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double (:cost %)))) guesses)))))))

(defn- both
  "What two that exclude each other cost together, in nats."
  ^double [a b]
  (let [a (double a) b (double b) best (min a b)] (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

(def ^:private what-counts "All of a guess that later prices are made of." (juxt :rows :pieces :sizes :places :last :frame :at :own :said :open :foretold))

(defn- merged
  "The guesses with those as one that are the same in all that later prices are
  made of. They came about in different ways, so each counts: together they are
  as likely as all of them."
  [guesses]
  (let [one (fn [guesses] (reduce (fn [a b] (assoc (if (<= (double (:cost a)) (double (:cost b))) a b) :cost (both (:cost a) (:cost b)) :prior (both (:prior a) (:prior b)))) guesses))]
    ;; few are at the same place after as many pieces, so few are looked at closely
    (into [] (mapcat (fn [some] (if (next some) (map one (vals (group-by what-counts some))) some)))
          (vals (group-by (juxt :frame :at (comp count :pieces) (comp count :rows)) guesses)))))

(def ^:private far "How far behind the best one a guess may be, in nats: one in 20 000." 10.0)

(defn- likeliest [guesses most]
  (let [guesses (merged guesses) best (double (reduce min (map :cost guesses)))]
    (->> guesses (filter #(< (- (double (:cost %)) best) (double far))) (sort-by #(Math/round (* 1.0e9 (double (:cost %))))) ; rounding is not to tell which of two alike is kept
         (take most) (mapv #(update % :cost - best)))))

(defn- begun
  "The guesses when the agent finds itself somewhere: at any place of any frame,
  or in a new one."
  [state look]
  (let [none {:rows {} :last {} :pieces [] :way [] :sizes {} :places {} :said {} :usual (:usual state)} s state {:keys [each] :as may-be} (choices s none)
        at (fn [id at p open] (let [nats (- (Math/log (double p))) guess (begins (assoc none :cost nats :prior nats) id at open)] (arrived s guess look (arriving s guess [id at] look))))]
    (vec (concat (for [[id to likely open] (fresh s none may-be)] (at id to likely open)) (for [[id [ats p]] each to ats] (at id to p nil))))))

;; ----------------------------------------------------------------------- steps

(defn- retold
  "Files again what stands at places that tell something else now."
  [{:keys [memory] :as state} places]
  (let [asks {:cost (fn [[id]] (in-frame (within state id) nil)) :rules (constantly links-only) :entry {}}]
    (assoc state :memory (reduce (fn [memory [key rows]]
                                  (let [rows (place/plain rows)]
                                    (cond (= rows (get (peek (get-in memory [:where key])) spot)) memory
                                          (empty? rows) (taken-out memory key)
                                          :else (filed asks memory key {spot rows}))))
                                memory places))))

(defn- noted
  "Files again what the places on the way tell by the best guess, and takes from it
  what usually comes of signals."
  [{:keys [guesses best] :as state}]
  (let [now (first guesses) before (:rows best) after (:rows now)
        places (filter #(not= (get before %) (get after %)) (distinct (concat (keys before) (keys after))))
        state (assoc state :usual (:usual now))]
    (assoc (retold state (map (fn [place] [place (place/plus (or (known-at state place) {}) (get after place {}) 1)]) places)) :best now)))

(defn- kept
  "The memory with the pieces of a guess filed."
  [{:keys [memory visit] :as state} {:keys [pieces]}]
  (first (reduce (fn [[memory ids] [k [frame piece shift]]]
                   (let [id (get ids frame (if (vector? frame) :new frame)) piece (update-vals piece (fn [rows] (counts-as rows (fn [[_ k at]] [:to [visit k] at]))))]
                     [(put-in memory [visit k] id shift piece (rules-of state frame)) (assoc ids frame (if (= id :new) (:next memory) id))]))
                 [memory {}] (map-indexed vector pieces))))

(defn- followed
  "What the guesses may become if the signal was followed by the look, with the
  agent where it `may?` be. What is far less likely than the best is left out."
  [{:keys [most] :as state} guesses signal look may?]
  (let [asked (mapv (fn [{:keys [frame at last] :as guess}] [guess (dearer state guess [frame at] (row-there [(last [frame at]) signal] (lies guess)))]) guesses)
        on (into [] (mapcat (fn [[guess nats]] (onward state guess nats signal look may?))) asked) costs (sort (map :cost on)) most (+ 1.0e-9 (min (+ (double far) (double (or (first costs) ##Inf))) (double (nth costs most ##Inf))))]
    (into on (mapcat (fn [[guess nats]] (elsewhere state guess nats signal look may? most))) asked)))

(defn- as-told
  "Whether a guess may have the agent at a place at a moment by a reading of the
  visit, as far as that tells (`readings/places`): at the `:same` place as before,
  or not at that of others, `apart?`, told by when the agent was there first."
  [state {:keys [same]} apart?]
  (let [firsts (vec (distinct (remove nil? same))) others (mapv (fn [now] (filterv #(and (< % now) (apart? % now)) firsts)) (range (count same)))]
    (fn [guess now place]
      (let [was (same now)]
        (cond (nil? was) true
              (< was now) (= place (was-at state guess was))
              :else (not-any? #(= place (was-at state guess %)) (others now)))))))

(def ^:private few "How many guesses do if it is told where the agent was, or if all is only asked roughly." 4)

(defn- in-hindsight "How surprising all was, by what is known of it now." ^double [{:keys [surprise hindsight]}] (- (double surprise) (double hindsight)))

(defn- gone-through
  "The guesses that are left of the visit if they have the agent only where it
  `may?` be at each moment, and how surprising all was for them by each: [guesses
  [nats ..]]. They come about by the same steps, for the same prices."
  [{:keys [before trail] :as state} may?]
  (let [state (asking (assoc state :usual (:usual before) :most few))
        from (fn [off costs on] (let [guesses (likeliest on few) off (+ (double off) (double (reduce min (map :cost on))))] [guesses off (conj costs (+ off (evidence guesses)))]))
        [guesses _ costs] (reduce (fn [[guesses off costs] now]
                                    (let [[signal look] (trail now) on (followed state guesses signal look (fn [guess place] (may? guess now place)))] (if (seq on) (from off costs on) (reduced nil))))
                                  (from 0.0 [] (begun state (peek (first trail)))) (range 1 (count trail)))]
    (when guesses [guesses costs])))

(defn- read-again
  "Guesses for the visit by what followed, which was not known when the agent went
  there: the right one may be gone since. What shows something else is taken for
  another place as well. If the best guess has it like that there are no others,
  nor if it only takes some for one that changes and no two look the same: then
  what followed tells nothing new. With how surprising all is by each moment if it is
  known from the start, by these or by the best one, whichever is less: [guesses
  [nats ..]]."
  [{:keys [trail best] :as state}]
  (let [{:keys [apart] :as reading} (readings/places trail) looks (mapv peek trail) ats (mapv #(was-at state best %) (range (count trail)))
        told (fn [others?] (as-told state reading (fn [was now] (or (contains? apart [was now]) (and others? (not= (looks was) (looks now))))))) has? (fn [may?] (every? #(may? best % (ats %)) (range (count trail))))
        followed (when-not (has? (told (boolean (seq apart)))) (gone-through state (told true)))
        known (gone-through state (as-told state {:same (mapv (reduce-kv (fn [m now at] (if (m at) m (assoc m at now))) {} ats) ats)} (constantly true)))]
    [(first followed) (when-let [costs (seq (keep peek [followed known]))] (apply min-key peek costs))]))

(defn- cheaper
  "The state with the visit as it is known now, `costs` being how surprising all of it
  was by each moment, if that is less than it was. What it cost to find that out is
  held against nothing."
  [{:keys [log before] :as state} costs]
  (let [less (- (in-hindsight state) (double (:cost before)) (double (peek costs))) over (- (count log) (count costs))]
    (if (pos? less)
      (-> state (update :hindsight + less) (assoc :log (into (subvec log 0 over) (map (fn [moment from to] (assoc moment 3 (- (double to) (double from)))) (subvec log over) (cons 0.0 costs) costs))))
      state)))

(defn- doubted
  "The state with how much doubt is due by now. The guesses are weighed again by
  that, and so is what the visit looks like by what followed (`cheaper`)."
  [{:keys [best memory most rulesets] :as state}]
  (if-not best state ; nothing was sensed yet
    (let [runs (fn [rules to rows] (let [state (assoc state :rules rules)] (for [[row outs] rows] [outs (if (contains? outs :out) #(place/anywhere state row %) #(place/usually state to row %))])))
          ;; what stands somewhere may do so in frames with any rules
          any {:names (into #{} (mapcat :names) rulesets)}
          memory (place/doubting memory (concat (for [{:keys [table size rules]} (vals (:frames memory)) rows (vals table) run (runs (if (:met size) rules any) (fn [_ [_ id]] (into-filed memory id)) (resolved memory rows))] run)
                                        (for [[[id :as place] rows] (:rows best) run (runs (rules-of state id) (fn [row out] (get-in best [:said [place row out]])) rows)] run)))
          state (-> state (assoc :memory memory) (update-in [:before :memory] merge (select-keys memory [:doubts :news])))
          [others costs] (read-again state) guesses (weighed state (:guesses state)) more (weighed state others)
          ;; one that was there already is none more
          all (vals (reduce (fn [all guess] (update all (what-counts guess) (fn [is] (if (and is (<= (double (:cost is)) (double (:cost guess)))) is guess)))) (into {} (map (juxt what-counts identity)) guesses) more))]
      (noted (cond-> (assoc state :guesses (likeliest all most) :again (* 2 (count (:trail state))))
               costs (cheaper costs))))))

(defn- reconsidered
  "The state, doubted again if twice as much is known of the visit as last time."
  [{:keys [trail again] :as state}]
  (if (< (count trail) (long again)) state (doubted state)))

(defn- ended
  "Files the visit that is over, and asks again about all others: first where
  each piece belongs that was met on a way, and then what is at each place."
  [{:keys [visit] :as state}]
  (if-not (:best state)
    state
    (let [state (doubted state) {:keys [pieces] :as best} (:best state) known (:memory state) filed-as (kept state best) where (:where filed-as)
          ;; what each place was filed as, which is no proof for the visit it comes from
          key-of (fn [[v k] at] (if (= v visit) (let [[frame _ shift] (pieces k)] [frame (topology/on (rules-of state frame) at shift)]) (let [[id shift] (where [v k])] [id (topology/on (get-in filed-as [:frames id :rules]) at shift)])))
          nats (memoize (fn [names key rows] (standing-cost (assoc state :rules {:names names}) known key rows)))
          stands? #(= :stands (role %)) asked (remembering state)
          asks (fn [memory]
                 (let [around (fn [key] (get-in memory [:frames (first (if (stands? key) key (get-in memory [:where key]))) :rules])) ; of the frame it is in, or that it stands in
                       own-rules (fn [key] (topology/rules-in (around key) (second (get-in memory [:where key]))))]
                   {:state state :entry (entries where) :rules #(if (stands? %) links-only (own-rules %))
                    ;; of a whole frame it is asked by one of its pieces, and how that lies in it by the rules of the frame
                    :cost (fn [key & [own rules]] (if (stands? key) (in-frame (assoc asked :rules (around key)) nil)
                                                      (in-frame (assoc asked :rules (or rules (own-rules key))) (fn [names at rows] (nats names (key-of key (if rules (topology/off rules at own) at)) rows)))))}))
          memory (settled (assoc (asks filed-as) :mine? (complement stands?)) filed-as)
          places (into {} (for [[id {:keys [table size]}] (:frames memory) :when (:met size) [at rows] table] [[id at] rows]))
          state (assoc state :memory memory :visit (inc (long visit)) :best nil :guesses [] :moments (into (:moments state) (map (fn [[k own]] [[visit k] own])) (:way best)) :here [[visit (dec (count pieces))] (:own best)])
          state (retold state (into places (map #(vector % {})) (remove #(or (contains? places %) (not (stands? %))) (keys (:where memory)))))
          memory (settled (assoc (asks memory) :mine? stands?) (:memory state))]
      (assoc state :memory memory :before {:memory memory :usual (:usual state) :cost (in-hindsight state)}))))

(defn- step
  "`signal` led to a place that shows the look."
  [{:keys [most] :as state} signal look]
  (let [state (if signal state (ended state)) on? (and signal (seq (:guesses state)))
        asked (asking state) now (if on? (followed asked (:guesses state) signal look (constantly true)) (begun asked look))]
    (-> state (update :surprise + (- (evidence now) (if on? (evidence (:guesses state)) 0.0))) (assoc :guesses (likeliest now most)) (update :trail #(conj (if on? % []) [signal look])) (cond-> (not on?) (assoc :again 2)) noted)))

(defn- logged
  "The state after a step, with what was sensed and how surprising it was."
  [state signal sensed look]
  (let [now (step state signal look)] (update now :log conj [signal sensed look (- (double (:surprise now)) (double (:surprise state)))])))

(defn- in-use
  "The shapes of the rules that some frame has where the agent has been: of those
  that are filed, and of those in this visit by the best guess. If its doubts are
  weighed that is the same once the visit is filed, as a piece is only put to
  others with its own rules."
  [{:keys [memory best] :as state}]
  (into (set (keys (rules-had memory))) (map (fn [[id]] (:shape (rules-of state id)))) (:pieces best)))

(defn- lived
  "All that was sensed gone through again, had new frames begun with these rulesets
  from the start. How much is alike, new and in doubt is known by now. As long as
  nothing came back, that a signal led on and that all changed on the spot say
  the same. `leads?` is the belief to begin with that it led on. A visit that is
  over never costs less later. So once those cost more than `most` the rest is
  left out, and `:log` is what was gone through. That is no reading of the visit it
  breaks off in, so nothing is asked again of it."
  [{:keys [log] :as state} rulesets leads? & [most]]
  (let [memory (merge (none) (select-keys (:memory state) [:alike :doubts :news])) usual (if leads? (zipmap (mapcat :names rulesets) (repeat {:step 1 :same 1})) {})
        now (reduce (fn [state [signal sensed look]]
                      (let [now (logged state signal sensed look)] (if (and most (nil? signal) (< (double most) (double (:cost (:before now))))) (reduced (update now :log pop)) now)))
                    (merge nothing (select-keys state [:looks :next-fit :most]) {:rulesets rulesets :usual usual :memory memory :before {:memory memory :usual usual :cost 0.0}}) log)]
    (if (< (count (:log now)) (count log)) now (doubted now))))

(defn- again
  "Goes through all once more when there is twice as much: what was taken for one
  look may be two, and what leads back may show by now. Rules that may hold are
  known from the start then, and each frame has them or not. What they take to say
  is paid once, so all that was sensed has to make up for it. One set comes after
  the other, as long as that helps."
  [{:keys [log held] :as state}]
  (let [[known names] (looks/reconsider (:looks state) (mapv second log) (mapv #(nth % 2) log)) state (assoc state :looks known :log (mapv (fn [[signal sensed] look] [signal sensed look]) log names) :next-fit (* 2 (count log)))
        n (count (distinct (keep first log))) said (fn [some] (proposals/price (map topology/says some) n)) shapes (partial map :shape)
        ;; what is held, or all with these rules if that costs less. Those that no frame has are not paid for, so all is gone through without them, unless that is what is held
        better (fn better [[most {was :held} :as best] some new]
                 (let [now (lived state (into [links-only] some) true (when most (- (double most) (said (if new [new] []))))) had (in-use now) some-have (filterv (comp had :shape) some)]
                   (cond (< (count (:log now)) (count log)) best
                         (= (shapes some) (shapes some-have)) (let [nats (+ (in-hindsight now) (said some-have))] (if (or (nil? most) (< nats (- (double most) 1.0e-9))) [nats (assoc now :held some-have)] best))
                         (and most (= (shapes was) (shapes some-have))) best
                         :else (better best some-have nil))))]
    (loop [[_ {:keys [held log] :as now} :as best] (better nil held nil)]
      (let [found (map :rules (take 3 (proposals/proposed (mapv (fn [[signal _ look nats]] [signal look nats]) log) n held)))
            ;; they may be the rules of one more frame, or what a frame has and more
            next (reduce (fn [best [others new]] (better best (conj others new) new)) best (for [new found others (distinct [(filterv #(not (topology/adds-to? new %)) held) held])] [others new]))]
        (if (identical? next best) now (recur next))))))

(defn observe-transition
  "Learns from what was sensed after a signal, {:signal s :shows {:look sensed}}. Without
  a signal the agent finds itself somewhere. Nothing else learns. Gives the next `:state`,
  the `:log-likelihood` of what came, by all that was known until then, and what is kept
  of it as `:evidence`: at which `:moment` which look it `:shows`. A `budget` may say how
  many `:guesses` are kept. So far there is one channel, and what else comes with it is
  not left out silently."
  [{:keys [most] :as state} {:keys [signal shows] :as transition} budget]
  (when-not (and (= #{:look} (set (keys shows))) (every? empty? (vals (dissoc transition :signal :shows)))) (throw (ex-info "Only {:signal s :shows {:look sensed}} can be learned from so far" {:transition transition})))
  (let [sensed (:look shows) [known look] (looks/learn (:looks state) sensed) now (logged (assoc state :looks known :most (:guesses budget most)) signal sensed look) log (:log now)]
    {:state (assoc (if (< (count log) (long (:next-fit now))) (reconsidered now) (again now)) :most most) :log-likelihood (- (double (peek (peek log)))) :evidence {:moment (dec (count log)) :signal signal :shows {:look look}}}))

(defn observe
  "`signal` led to `sensed`. Without a signal the agent finds itself somewhere."
  [state signal sensed]
  (:state (observe-transition state {:signal signal :shows {:look sensed}} {})))

;; ------------------------------------------------------------ what places are called

;; A frame is called by the first moment in it, and a place by the frame and the first
;; moment there. Moments are what is in the `:log`, so these names are read off what is
;; filed and go with all that is found out later: what turns out to be one place has the
;; earlier of two names, and by any other moment there it is found as well. Where the agent
;; never was, a place is called by a moment and the way from there, [moment signals].

(defn- name-of
  "What a place is called, `first-at` being when the agent was where first. `reached` is a
  way there, if the rules tell of none from where the frame began."
  [state guess first-at [frame at :as place] reached]
  (let [began (first-at [frame])]
    [began (or (first-at place) (if-let [way (when began (topology/way-from (rules-of state frame) (peek (at-moment state guess began)) at))] [began way] reached))]))

(defn- named "The place that has a name, as a moment or as `name-of` gives it, nil if the rules do not lead there any more." [state guess name]
  (let [[moment way] (let [cell (if (vector? name) (peek name) name)] (if (vector? cell) cell [cell []])) [frame at] (at-moment state guess moment)]
    (when-let [to (when frame (reduce (fn [at signal] (or (topology/leads (rules-of state frame) at signal) (reduced nil))) at way))] [frame to])))

(defn place-ref
  "What a place is called now, that is told by any moment there or by an earlier name:
  [frame place]. nil if it is not known any more."
  [{:keys [guesses] :as state} name]
  (let [{:keys [first-at] :as state} (asking state) guess (first guesses)]
    (when-let [place (named state guess name)] (name-of state guess (first-at (when guess 0)) place (when (vector? name) (peek name))))))

;; ------------------------------------------------------------------ what is foretold

(defn place-belief
  "Where the agent may be, [{:place :weight :reading :features :overlay} ..], the weights
  adding up to one. There is one for each guess, its `:reading`, as two of them may have the
  agent at one place and not think the same of it. `:features` tells how likely the place
  shows what by now, {channel {look p}}, and `:overlay` what it is that others show since
  something changed there that was not sensed yet."
  [{:keys [guesses log] :as state}]
  (let [{:keys [first-at] :as state} (asking state)]
    (if (empty? guesses) [{:place nil :weight 1.0 :features {} :overlay {}}]
        (mapv (fn [k weight {:keys [frame at last] :as guess}] {:place (name-of state guess (first-at k) [frame at] nil) :weight weight :reading [(dec (count log)) k] :features {:look {(last [frame at]) 1.0}} :overlay {}})
              (range) (fe/belief (map (comp - :cost) guesses)) guesses))))

(defn- spread
  "How likely a place shows which look, by what each takes. The looks that nothing is told
  of are as likely as each other, together they are the `:other`."
  [{{:keys [looks]} :looks} told nats]
  (let [p (fn [look] (Math/exp (- (double (nats look))))) others (- (inc (count looks)) (count told))]
    (reduce (fn [m look] (update m look (fnil + 0.0) (p look))) {:other (* others (double (p ::other)))} told)))

(defn- imagined
  "A guess with the agent at a place that shows a look, and with what is `changed`
  elsewhere, {place look}. That is not counted, as nothing was sensed. Where the agent was
  not in this visit it is there for the first time, and what may stand there is told by the
  look."
  [guess [frame at :as place] afresh? changed look]
  (-> guess (assoc :frame frame :at at) (update :last #(assoc (merge % changed) place look)) (update-in [:rows place] #(or % {[nil ::place/first] {look 1}})) (cond-> afresh? (update :pieces conj [frame {} nil]))))

(defn- foretold
  "What may come of a signal by a guess: [[place looks afresh? signal] ..], with how likely
  the agent is there while the place shows each look, and whether it went there by a link.
  Those are the ways that it knows of. What is missing to one is left open, and all is
  `:told?` unless the rules name a signal and do not tell where it leads."
  [state {:keys [frame at last] :as guess} signal]
  (let [place [frame at] own-row [(last place) signal] [_ signal :as row] (row-there own-row (lies guess)) nats (dearer state guess place row) rules (rules-of state frame) to (topology/leads rules at signal)
        by (fn [nats looks] (update-vals looks #(* (Math/exp (- (double nats))) (double %)))) seen (fn [guess place] (let [{:keys [nats told]} (arrival state guess place)] (spread state @told nats)))
        on (when to (let [went (assoc (told state guess row :step [own-row :step] 0.0) :at to) there [frame to]]
                      [[there (by (+ (double (nats :step nil)) (if (contains? (met state guess frame) to) 0.0 (- (double (:cost (unmet state went))) (double (:cost went))))) (seen went there)) false signal]]))
        links (when (some vector? (concat (keys (get ((:known state) place) row)) (keys (get-in guess [:rows place row]))))
                (let [{:keys [each known none left]} (ways-on state guess row)]
                  (for [[_ id at :as out] (filter vector? (keys known)) :let [[ats p] (each id) there [id at]] :when (and (contains? ats at) (not (none there)))]
                    [there (by (nats out (* (double p) (double left))) (seen guess there)) true signal])))]
    {:ways (concat [[place (spread state (told-of state guess place row) #(nats % nil)) nil signal]] on links) :told? (or (some? to) (not (topology/names? rules signal)))}))

(defn- left-behind
  "What is changed once the agent leaves a place that shows a look. What the place is known
  to show, as it did last in this visit or whenever the agent came, need not be told."
  [state guess changed place look]
  (let [was (get-in guess [:last place]) told (when-not was @(:told (arrival state guess place)))]
    (if (or (= look was) (and (nil? was) (= told (if (= :other look) #{} #{look})))) (dissoc changed place) (assoc changed place look))))

(defn generative-step
  "What comes of a signal by a `belief` where the agent is (`place-belief`), and what is
  known. Nothing is learned from it, so the `:hypotheses` it gives are such a belief as well
  and can be asked for what comes next. What was changed at a place is in the `:overlay` of
  those that left it, {:places {place {:look look}}}, and is so when they come back. What
  comes to the same is one. All that may come and that nothing is told of has no `:place`, and
  its weight is what is missing to one.

  `budget` tells how many `:hypotheses` with a place there may be. If some were left out, or
  the rules did not tell where a signal leads, it is not `:complete?`."
  [{:keys [guesses log] :as state} belief signal {:keys [hypotheses]}]
  (let [{:keys [first-at] :as state} (asking state) names (volatile! {}) now (dec (count log))
        all (reduce + 0.0 (map :weight belief))
        ways (for [{:keys [place weight reading features overlay]} belief :when place
                   :let [[moment k afresh?] reading _ (when-not (= moment now) (throw (ex-info "This belief is of another moment" {:reading reading :now now}))) base (nth guesses k) at (named state base place)
                         changed (into {} (map (fn [[ref {:keys [look]}]] [(named state base ref) look])) (:places overlay))]
                   :when at [look p] (:look features) :when (pos? (double p))
                   :let [{:keys [ways told?]} (foretold state (imagined base at afresh? changed look) signal)]
                   [there looks link? signal] ways
                   :let [stays? (nil? link?) afresh? (or afresh? (and link? (topology/renames? (lies base)))) sum (double (reduce + (vals looks)))]]
               (do (when-not stays? (vswap! names update [k there] #(or % (let [cell (peek place)] (if (vector? cell) (update cell 1 conj signal) [cell [signal]])))))
                   [[k (boolean afresh?) there (if stays? changed (left-behind state base changed at look))] (* (double weight) (double p) sum) (update-vals looks #(/ (double %) sum)) told?]))
        same (reduce (fn [m [is weight looks]] (update m is (fn [[w known]] [(+ (double (or w 0.0)) (double weight)) (merge-with + (or known {}) (update-vals looks #(* (double weight) (double %))))]))) {} (filter (fn [[_ weight]] (pos? (double weight))) ways))
        kept (cond->> (sort-by (fn [[_ [weight]]] (- (double weight))) same) hypotheses (take hypotheses))
        ref (fn [k place] (name-of state (nth guesses k) (first-at k) place (get @names [k place])))]
    {:hypotheses (conj (mapv (fn [[[k afresh? place changed] [weight looks]]]
                               {:place (ref k place) :weight (/ (double weight) (double all)) :reading (cond-> [now k] afresh? (conj true)) :features {:look (update-vals looks #(/ (double %) (double weight)))}
                                :overlay (if (empty? changed) {} {:places (into {} (map (fn [[place look]] [(ref k place) {:look look}])) changed)})}) kept)
                       {:place nil :weight (max 0.0 (- 1.0 (/ (double (reduce + 0.0 (map (comp first val) kept))) (double all)))) :features {} :overlay {}})
     :complete? (and (= (count kept) (count same)) (every? peek ways))}))

(defn expected
  "What will most likely be sensed after the signal, nil if that is something
  never met there."
  [state signal]
  (let [votes (reduce (fn [votes {:keys [weight features]}] (merge-with + votes (update-vals (:look features {:other 1.0}) #(* (double weight) (double %))))) {} (:hypotheses (generative-step state (place-belief state) signal {}))) look (key (apply max-key val votes))]
    (when-not (= :other look) (looks/pattern (:looks state) look))))

(defn outline
  "How many places each frame has, if it has more than one. If all is at one
  place, those are the looks it shows."
  [state]
  (vec (sort (remove #{1} (for [{:keys [looks]} (vals (get-in (ended state) [:memory :frames]))] (if (next looks) (count looks) (count (first (vals looks)))))))))

(defn shows
  "What each frame shows where the agent has been, #{sensed ..} for each."
  [state]
  (let [state (ended state)] (vec (for [{:keys [looks size]} (vals (get-in state [:memory :frames])) :when (:met size)] (into #{} (comp (mapcat val) (map #(looks/pattern (:looks state) %))) looks)))))

(defn rulesets
  "The rules of each frame that the agent has been in, {id ruleset}."
  [state]
  (into {} (for [[id {:keys [size rules]}] (get-in (ended state) [:memory :frames]) :when (:met size)] [id rules])))

(defn grids
  "The grid of each frame that the agent has been in, {id {signal how far it leads}}.
  What it does not name is a link there, or there are no coordinates for it."
  [state]
  (update-vals (rulesets state) #(:moves (topology/grid %) {})))

(defn links
  "What leads from one place to another that no step leads to: [[from signal to
  times] ..], each end as the `:frame`, the place `:at` in it and what it
  `:shows`."
  [state]
  (let [{:keys [memory] :as state} (ended state) end (fn [id at look] {:frame id :at at :shows (looks/pattern (:looks state) look)})
        first-shown (fn [id at] (place/found (get-in memory [:frames id :table at] {})))]
    (vec (for [[id {:keys [table]}] (:frames memory) [at rows] table [[look signal] outs] (resolved memory rows) [out n] outs :when (vector? out) :let [[_ to there] out]]
           [(end id at look) signal (end to there (first-shown to there)) n]))))

(defn parts
  "Which frames lie in one another, and how: each as a `:frame`, the `:part` of it
  that is a frame as well, the place `:at` of the frame where the part has its
  origin, and how `:likely` that is, if it is at all. Of those that would lie at
  the same place only one can. If one lies in another, that one lies around it, so
  this is told of both."
  [state]
  (let [{:keys [memory] :as state} (ended state)]
    (vec (for [[id {:keys [table rules]}] (:frames memory) :let [all (lying (within state id) memory id (place/all-found table))] [odds _ other shift places] all
               :let [here (set places) likely (/ (double odds) (double (reduce + 1.0 (map first (filter #(some here (peek %)) all)))))] :when (< 0.01 likely)]
           {:frame id :part other :at (topology/off rules (topology/origin rules) shift) :likely likely}))))

(defn ways
  "The map as it leads: where the agent is, `:here`, and `:ways` [[from signal to]
  ..], one for each row that has it, by a step or by a link. A place is [frame
  coordinates], or a word if its rules know no coordinates. What is shown there is not
  told."
  [state]
  (let [{:keys [memory here]} (ended state) [id shift] (get-in memory [:where (first here)])]
    {:here [id (topology/on (get-in memory [:frames id :rules]) (second here) shift)]
     :ways (vec (for [[id {:keys [table rules]}] (:frames memory) [at rows] table [[_ signal] outs] (resolved memory rows) out (keys outs) :when (or (= :step out) (vector? out))]
                  [[id at] signal (if (vector? out) (subvec out 1) [id (topology/leads rules at signal)])]))}))
