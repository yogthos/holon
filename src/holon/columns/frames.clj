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
  hall, and more than one at the same place, as a tray that is half on the table.
  That is not kept anywhere, it follows from what both show (`lying`), and tells
  what to expect at places that were not seen yet. What several tell of a place
  they tell together (`composition`).

  A signal may do something at a place where the agent is not, and what it does
  may depend on what another place shows. That such places have to do with each
  other is all that is kept, `:ties`. What it did is learned as all else is, by what
  the agent saw: what that place showed before, and what it shows when the agent
  comes back (`found-now`). Until then each look that it may show by now is believed
  (`by-now`), and none of that counts for anything that is known.

  A signal may bring something besides, as a meal, or the end of all. That is one more
  outcome of it, at the place where it was given, and nothing here asks what it is good for
  (`bringing`). If nobody saw where the signal led that is all there is to tell (`cut-off`).

  Where a signal leads into another frame, one piece ends and the next begins.
  The way there names the piece that began and where, not the frame, so it stays
  true when that piece is filed elsewhere (`resolved`).

  Where the agent is, is a guess, and what tells two places apart that look the
  same comes later, when the right guess may be gone. So a visit is read again now
  and then by what followed (`read-again`). That is one more guess, for the same
  prices as all others."
  (:require [holon.columns.composition :as composition]
            [holon.columns.frame-topology :as topology]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.readings :as readings]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.senses :as senses]
            [holon.free-energy :as fe]))

(def ^:private shares "How much may hold of what is alike." composition/shares)
(def ^:private along
  "How much of what comes of a signal may go along with what stands at a place wherever that stands, [[share p] ..],
  and how likely that is to begin with, by whether the rules name the signal. Nothing does if all is of the
  place itself. Where the rules lead somewhere it is rather that, and for all else it rather goes along."
  (let [each (fn [none] (into [[0.0 none]] (map #(vector % (/ (- 1.0 (double none)) (count shares)))) shares))] {true (each 0.9) false (each 0.1)}))
(defn- on-average "Which of some shares, [[share p] ..], is to be expected, if `told` has the logarithm of how likely each makes what came."
  [shares told] (reduce + 0.0 (map (fn [[share] p] (* (double share) (double p))) shares (fe/belief (map (fn [[_ p] nats] (+ (Math/log (double p)) (double nats))) shares told)))))

(def ^:private news "How often something new may come, against one that came once." [0.1 1.0 10.0 100.0])
(defn- so-often "How likely each of the `news` is if this is `told` of them, how likely each makes what came as a logarithm. The fewer frames the better, until that tells otherwise."
  [told] (fe/belief (map (fn [sum new] (- (double sum) (Math/log (double new)))) told news)))
(defn- none [] {:frames {} :with {} :where {} :next 0 :size {} :alike 0.85 :along (update-vals along #(on-average % (repeat 0.0))) :doubts place/unsure :by-chance {} :guarded 0.1 :news (let [rarely (so-often (repeat 0.0))] {:met rarely :stands rarely})})
(defn- odds "What is known of how much is alike, new, in doubt and depends on what the agent shows." [memory] (select-keys memory [:alike :along :doubts :by-chance :guarded :news]))

(def ^:private links-only "The rules of a frame of which no rules are known. It has one place, and all that leads on is a link." (topology/by-rules nil))

(def nothing
  {:senses {} ; what is known of what comes by each of them
   :looks looks/nothing ; which of that places show
   :outcomes {} ; what signals brought so far, {what {:numbers {value number} :values [value ..]}}
   :its-own #{} ; the senses that tell of the agent and not of the place
   :others [] ; all as it is by other ways to explain what was sensed (`way`), as long as they are likely enough
   :given-up {} ; which senses are the agent's own and which places have to do with each other by those that are not followed any more: how much dearer that was than the best one when it was asked last, and at which moment
   :hints {} ; how likely each does, before anything was sensed
   :told 0.0 ; what it takes to say so, and which rules there are
   :rulesets [links-only] ; the rules that a new frame may begin with. A signal that they do not name is a link
   :held [] ; those of them that some frame has, which is what was paid for
   :ties [] ; which places have to do with each other, [[kind given there] ..]: the signal after the one moment `:does` something where the agent was at the other, or `:asks` for what is there
   :shares [] ; what each visit that is over may have been: [[what-it-is-taken-for {[[frame place] ..] nats}] ..], where the agent was at each moment of it, both told by the first moment there, and how surprising that is among all
   :filed {} ; what some of them are taken for whatever is likeliest, {visit [[frame place] ..]}
   :against {} ; what others take some of them for, and how surprising that was, {visit {[[frame place] ..] nats}}
   :gone {} ; what some of them are not, as what came later spoke against it, and when that was found: {visit {[[frame place] ..] moment}}
   :apart 0.0 ; what it takes to take them for that, next to the `:others` that take them for something else
   :ways 3 ; how many more ways to take them are followed than the best one of each kind
   :memory (none) ; all frames there are
   :usual {} ; {signal {kind times}}
   :before {:memory (none) :usual {} :cost 0.0} ; all when the visit began: what was filed since is no proof
   :guesses [] :visit 0
   :most 64 ; as many guesses are kept, if as many are likely enough
   :enough 4 ; and as many do to ask roughly, as that was found out the last time (`roughly`)
   :asked {:rules 3 :ties 3 :readings 1 :views 7} ; as many rules are asked for at a time that may hold as well, as many ties, as many other readings of visits, and as many other ways to take what the senses tell for the agent's own. If none are, what is held is left as it is
   :left-out {} ; how many of each were not when all was gone through again, as they seemed to save less
   :parts {} ; what only some senses told of the place at a moment of this visit, {moment {sense look}}
   :trail [] ; what was sensed in this visit, and what each signal brought, [[signal look brought had] ..], without a look if nobody saw what the place shows then
   :surprise 0.0 ; of all steps, one after the other
   :hindsight 0.0 ; how much less it would have been with what was only found out later
   :log [] ; all that was sensed, what the signals brought, and what it costs by what is known now, [[signal sensed looks brought nats] ..]
   :moments [] ; where that was, for all visits that are over: [[piece place-in-it] ..], nil if nobody saw it
   :cells topology/no-cells ; what places are called
   :kept nil ; all as it was before a visit that is not learned from, and is to be again once that is over
   :next-fit 16})

(defn- naming
  "What it takes to say which frame of a level it is, of `size` pieces, or a new
  one. `n` pieces are in frames that it may be. If there are none it is new, and
  nothing has to be said. How often one is new is another question for those that the
  agent meets than for those that stand at places, so it is asked by the `role`."
  ^double [level role n size]
  (if (zero? (long n)) 0.0
      (- (Math/log (double (reduce + 0.0 (map (fn [w new] (* (double w) (/ (double (or size new)) (+ (double n) (double new))))) (get-in level [:news role]) news)))))))

;; ------------------------------------------------------------- one way to file

(defn- row-there "A row of what lies in a frame, with the signal as it is called there." [[look signal :as row] shift] (if (nil? look) row (assoc row 1 (topology/called shift signal))))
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
  (/ (Math/exp (- (naming level :met n size))) (max 1.0 (+ (double known) (if (topology/more? rules known) 1.0 0.0)))))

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
  look}, and how: [[odds share id shift places one] ..], best first, each against that
  it does not lie there and as if there were no others. One look in common is enough,
  and each way to lay it that explains one is told for itself. What has a single place
  does not lie there, it stands there (`standing`). It has to be said that
  one begins there, which is as rare as such frames are among all places that are known, which
  one, and at which of its places. Then each place that both have is as the other
  one has it, or something else is there, and how much of it holds is the `share`.
  The `places` that correspond are {place place-there}, and of `one` the `composition`
  tells what it makes of it with others. Both have the same `:rules`. `:but` is a frame
  of the level that is left out."
  [{:keys [rules] :as state} {:keys [frames size but with] :as level} id looks]
  (let [alike (into #{} (mapcat with) (vals looks))
        others (filterv (fn [[other frame]] (and (next (:looks frame)) (topology/same? rules (:rules frame)) (not= other id) (not= other but))) frames) all (reduce + 0 (map (comp :met :size val) others))
        begins (- (Math/log (/ (+ (double (count others)) 0.5) (+ (double (get size :stands 0)) 1.0)))) looks' (update-vals looks vector)]
    (sort-by (comp - first)
             (for [[other {:keys [table size] :as frame}] others :when (alike other) :let [prior (/ (Math/exp (- (+ begins (naming level :met all (:met size))))) (count table))]
                   shift (keys (agreeing rules (:looks frame) looks'))
                   :let [places (into {} (keep (fn [at] (let [there (topology/on rules at shift)] (when (contains? table there) [at there])))) (keys looks))
                         more (into {} (map (fn [[at there]] [at (/ (place/first-look state level (table there) (looks at)) (place/anywhere state [nil ::place/first] (looks at)))])) places)
                         one {:prior prior :more more} [odds share] (composition/alone one)]]
               [odds share other shift places one]))))

(defn- remembering
  "The state with `:lying` as a function that asks only once what may lie in a
  frame of a level, and `:saved` as one that asks only once what that saves."
  [state]
  (let [ask (memoize (fn [rules level id looks] (lying (assoc state :rules rules) level id looks)))]
    (assoc state :saved (memoize composition/saved) :lying (fn [{:keys [rules]} level id looks] (ask rules (select-keys level [:frames :with :size :doubts :news :but]) id looks)))))

(defn- arranged
  "How much less surprising the places are that a frame shows for the first time,
  `now` {place look}, as other frames may lie there, by what it showed before. All
  that lie there tell it together (`composition`)."
  ^double [{:keys [lying saved] :as state} level id before now]
  (if (empty? now) 0.0 (double (first (saved (map peek (lying state level id (merge before now))) (set (keys now)))))))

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
    (into [[(+ (double (cost level :new (laid :new nil) nil)) (double (if said (said :new nil) (naming level role all nil))) (double (or ruled 0.0))) :new nil]]
          (for [[id size] some-of :let [{:keys [table looks] :as frame} (frames id)] shift (distinct (concat (when (= id (first lies)) [(second lies)]) (when (topology/same? rules (:rules frame)) (lays rules looks piece))))]
            [(+ (double (cost level id (laid id shift) shift)) (double (if said (said id shift) (+ (naming level role all size) (Math/log (count table)))))) id shift]))))

(declare in-frame taken-out)

(defn- at-each "What came of signals at each place where a frame stands, the rows of each." [{:keys [where frames]} id] (map #(get-in where [% 3 spot]) (get-in frames [id :at])))

(defn- standing
  "What may stand at a place that tells these rows if nothing is known but the frames there
  are, [[nats id] ..], and `:new` for what is none of them. `key` is what it was filed as
  itself, which is no proof."
  [state level key rows]
  (fits (taken-out level key) links-only (in-frame state nil) :stands {spot rows}))

(defn- standing-cost "How surprising that is, whichever it is." ^double [state level key rows]
  (let [costs (map first (standing state level key rows)) best (double (reduce min costs))]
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
  might have been any look. If it is dearer than `most` even so, that is enough.
  A frame that is yet to begin, of the `:whole` level, has its rules already."
  [state other]
  (fn [{:keys [whole] :as level} id piece shift & [most]]
    (let [table (get-in level [:frames id :table]) rules (some #(get-in % [:frames id :rules]) [level whole]) state (if (and other rules) (assoc state :rules rules) state) to (memoize (fn [_ [_ id]] (into-filed level id)))
          told (double (reduce-kv (fn [sum at rows]
                                    (let [known (get table (topology/on rules at shift)) rows (as-there rows shift)]
                                      (+ (double sum)
                                         (if other (double (place/place-cost state level to (partial other (:names (:rules state)) at) (some->> known (resolved level) (place/together state)) (resolved level rows)))
                                             (let [each (place/by-place (map #(place/together state %) (at-each level id)))] (place/of-all #(place/as-stands state level %1 (get each %1) %2) (place/together state rows)))))))
                                  0.0 piece))
          new (when other (place/all-found (reduce-kv (fn [m at rows] (let [at (topology/on rules at shift)] (if (contains? table at) m (assoc m at rows)))) {} piece)))]
      (if (or (empty? new) (and most (<= (double most) (- told (* (count new) (Math/log (inc (double (senses/how-many state))))))))) told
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
    (-> level (update-in [:frames id] merge {:table now :size size :looks looks' :rules rules}) (indexed id looks looks'))))

(defn- stands-at "The level with the places where a frame stands, `:at`, once it is or is no more at one, if that is what the `key` is of." [level id key change]
  (if-not (= :stands (role key)) level
          (update-in level [:frames id] (fn [{:keys [at] :as frame}] (let [at (change at key)] (if (empty? at) (dissoc frame :at) (assoc frame :at at)))))))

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
        (-> level (changed id (moved (get-in level [:frames id :rules]) piece shift) -1) (assoc-in [:frames id :size] left) (stands-at id key disj))))
    level))

(defn- put-in "The level with a piece in a frame. If that is new it begins with these rules, and goes its own way from then on." [level key id shift piece rules]
  (let [id' (if (= id :new) (:next level) id) level (update-in level [:frames id' :rules] #(or % (topology/for-frame rules id'))) now (counted level key id shift piece)]
    (-> level (assoc-in [:where key] [id' shift piece now]) (update-in [:size (role key)] (fnil inc 0)) (cond-> (= id :new) (update :next inc))
        (changed id' (moved (get-in level [:frames id' :rules]) now shift) 1) (update-in [:frames id' :size (role key)] (fnil inc 0)) (stands-at id' key (fnil conj #{})))))

(defn- entries
  "From where a way led into pieces: {piece [piece place row place-in-it]}."
  [where]
  (into {} (for [[from [_ _ piece]] where [at rows] piece [row outs] rows out (keys outs) :when (vector? out) :let [[_ key to] out]] [key [from at row to]])))

(defn- way-in
  "The row of the place a way led from into a piece, and all rows of that place, as they are
  filed now: [row rows]."
  [level [from at row]]
  (let [[id shift] (get-in level [:where from])] [(row-there row shift) (resolved level (get-in level [:frames id :table (topology/on (get-in level [:frames id :rules]) at shift)]))]))

(defn- said
  "What it takes to say where a piece is that a way led into: that this is where
  the way leads."
  [{:keys [state entry]} level key]
  (when-let [[_ _ row to :as from] (get entry key)]
    (let [[row' rows] (way-in level from) came (fn [rows] (get (place/together state rows) (place/bare row'))) known (came rows) cost (place/costs state)]
      (fn [id shift] (cost level known (came {row' {[:to id (topology/on (get-in level [:frames id :rules]) to shift)] 1}}) #(place/usually state (fn [_ [_ id]] (into-filed level id)) row %))))))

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
  many pieces of a frame no way led into, and `often` how often one like them is new."
  ^double [cost level often came alone [i a] [j b] shift]
  (let [ways (fn [^long n] (reduce + 0.0 (map #(Math/log (double %)) (range 1 n)))) n (long (came i)) m (long (came j))
        ;; one that is new after those of the first, against one that is as another that came once
        after (map (fn [p new] (/ (double p) (+ n (double new)))) often news) rate (/ (double (reduce + (map * after news))) (double (reduce + after)))
        most (- (+ (double alone) (double (ways (+ n m)))) (+ (double (ways n)) (double (ways m)) (Math/log (count (:table a))) (Math/log rate)))]
    (- most (double (cost (assoc level :but j) i (:table b) shift most)))))

(defn- in-order "Filed pieces, those met on the way as they came." [filed]
  (let [{:keys [met stands]} (group-by (comp role key) filed)] (concat (sort-by key met) (sort-by (comp str key) stands))))

(defn- one-by-one
  "What each piece found when it was filed where it is, one after the other as
  they came: [key, level by then, the frame, the piece as it counts, how
  it lies there, pieces in frames it might have been, those in its own]. If a way
  was known to lead there, nothing was left to say."
  [{:keys [entry mine?]} {:keys [where frames] :as level}]
  (loop [[[key [id shift piece]] & more] (in-order (filter (comp mine? key) where)) level (assoc (merge (none) (odds level)) :whole level) out []]
    (if (nil? key) out
        (let [size (get-in level [:frames id :size (role key)]) rules (get-in frames [id :rules]) [_ _ _ to :as from] (get entry key)
              n (cond (nil? from) (reduce + 0 (vals (cond-> (alikes level (role key) piece) size (assoc id size))))
                      (< 1 (long (get (let [[row rows] (way-in level from)] (place/came rows row)) [:to id (topology/on rules to shift)] 0))) 0
                      :else (get-in level [:size (role key)] 0))]
          (recur more (put-in level key id shift piece rules) (conj out [key level id (counted level key id shift piece) shift n size]))))))

(defn- all-surprise
  "How surprising all pieces are where they are filed, one after the other."
  ^double [{:keys [cost entry] :as asks} level]
  (reduce (fn [sum [key by-then id piece shift n size]] (+ (double sum) (double ((cost key) by-then id piece shift)) (if (entry key) 0.0 (+ (naming level (role key) n size) (Math/log (max 1 (count (get-in by-then [:frames id :table])))))) (if size 0.0 (ruled asks by-then key)))) 0.0 (one-by-one asks level)))

(defn- telling
  "What some pieces tell of how much holds of what is alike, and of how often
  there was a new frame where it might have been a known one, on the way and at a
  place: the logarithm of how likely they are, for each of the `shares` and of the `news`."
  [{:keys [cost] :as asks} level]
  (let [found (one-by-one asks level) {stands true met false} (group-by (comp boolean #(= :stands %) role first) found)
        by-share (fn [found with shares] (mapv (fn [share] (- (double (reduce (fn [sum [key by-then id piece shift]] (+ (double sum) (double ((cost key) (with by-then share) id piece shift)))) 0.0 found)))) shares))
        goes (fn [named?] (by-share stands #(assoc-in %1 [:along named?] %2) (map first (along named?))))
        new-ones (fn [found] (mapv (fn [new] (reduce (fn [sum [_ _ _ _ _ n size]] (if (zero? (long n)) sum (+ (double sum) (Math/log (/ (if size 1.0 (double new)) (+ (double n) (double new))))))) 0.0 found)) news))]
    [(by-share met #(assoc %1 :alike %2) shares) (goes true) (goes false) (new-ones met) (new-ones stands)]))

(defn- learned
  "The level with the odds that all pieces tell."
  [level tells]
  (let [[alike on by met stands] (apply map #(apply mapv + %&) tells)]
    (assoc level :alike (reduce + (map * shares (fe/belief alike))) :along {true (on-average (along true) on) false (on-average (along false) by)} :news {:met (so-often met) :stands (so-often stands)})))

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
                   :let [gain (together cost level (get-in level [:news (role key)]) came @alone [i a] [j b] shift)] :when (< 1.0e-9 (double gain))] [gain i j shift])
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
  by one. What `stays?` is not asked where it belongs. It counts as all others do. If all of
  that is dearer, all stays where it was. How much holds is told by where all is then, every time."
  [{:keys [mine? stays? rules] :or {stays? #{}} :as asks} level]
  (let [asks (update asks :cost memoize) others (telling (assoc asks :mine? (complement mine?)) level) learned (fn [level] (learned level [others (telling asks level)]))
        pieces (map (fn [[key [_ _ piece]]] [key piece]) (in-order (filter (fn [[key]] (and (mine? key) (not (stays? key)))) (:where level))))
        pass (fn [level] (joined asks (told-again asks (reduce (fn [level [key piece]] (filed asks level key piece)) level pieces))))
        same (fn [level] (into #{} (map set) (vals (group-by #(first (get-in level [:where %])) (map first pieces)))))
        from (fn [level] (loop [level level n 0] (let [now (learned (pass level))] (if (or (= n 5) (= (same now) (same level))) now (recur now (inc n))))))
        as-it-is (learned level) empty (reduce taken-out level (map first pieces))
        apart (joined asks (learned (reduce (fn [level [key piece]] (put-in level key :new nil piece (rules key))) empty pieces)))]
    (second (reduce (fn [[best _ :as a] level] (let [cost (double (all-surprise asks level))] (if (< cost (- (double best) 1.0e-9)) [cost level] a))) [(all-surprise asks as-it-is) as-it-is] (map from [as-it-is (learned empty) (learned apart)])))))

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

(declare numbers met-there)

(defn- may-stand
  "What may stand at a place that is known, by all that was known of it before the visit: [[nats rows id] ..] with
  what each does at other places. `names` are the signals that the rules name there."
  [{:keys [before] :as state} names place]
  (let [level (taken-out (:memory before) place)]
    (mapv (fn [[nats id]] [nats (at-each level id) id]) (standing (assoc state :usual (:usual before) :rules {:names names}) level nil (place/plain (known-at state place))))))

(defn- asking
  "The state for as long as nothing is learned. What is filed of a place is asked
  once, and so is what may stand at places that tell the same, in which frames
  the agent has been, `:been`: it may be led there again, and what all places
  are called, `:first-at`. What was never tried at a known place is told by what stands `:alike` places. What rows cost may be known from the steps before, `:priced`, if
  all is gone through again (`lived`)."
  [{:keys [before memory known priced] :as state}]
  (if known state
      (let [known (memoize #(known-at state %))] (assoc (remembering state) :alike (let [may-stand (memoize (partial may-stand state))] (memoize (fn [names usual place rows] (place/as-others (assoc state :usual usual :rules {:names names}) (:memory before) (may-stand names place) rows)))) :priced (or priced (volatile! {})) :been (into [] (comp (filter (comp :met :size val)) (map key)) (:frames memory)) :known known :together (memoize #(place/together state (known-at state %))) :first-at (numbers (assoc state :known known))
             :nats (memoize (fn [names usual rows] (standing-cost (assoc state :usual usual :rules {:names names}) (:memory before) nil rows))))))) ; of the rules only which signals they name counts there

(defn- led-to
  "How likely a way leads to a place, by what was `said` when it was taken. If a guess did not
  take it, that is what it takes to say it now."
  [{:keys [memory]} said place] (fn [row [_ id :as out]] (or (get said [place (place/bare row) out]) (into-filed memory id))))

(defn- guess-cost
  "How surprising it is what a guess has of a place, by what was known before
  the visit. What was filed since is taken from the best guess, which would
  prove itself right. What another frame lying there foretold of a place that is
  new to its frame, `:foretold`, is taken off."
  ^double [{:keys [memory nats alike together] :as state} {:keys [said usual foretold]} [id :as place] rows]
  (let [as-filed (together place) {:keys [names] :as rules} (rules-of state id) counts (place/usual-of usual rules rows)]
    (- (place/place-cost (assoc state :usual usual :rules rules) memory (led-to state said place) #(nats names counts %) as-filed rows #(alike names counts place %)) (if as-filed 0.0 (double (get foretold place 0.0))))))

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
  [{:keys [memory nats together] ask :alike :as state} {:keys [said usual] :as guess} [id :as place] row]
  (let [{:keys [names] :as rules} (rules-of state id) state (assoc state :usual usual :rules rules) rows (get-in guess [:rows place] {}) outs (get rows row {}) others (dissoc rows row) table (together place) usual (place/usual-of usual rules (assoc others row {}))
        ;; those that go together with the row are asked together
        by-row (place/together state rows) kind (place/bare row) alike (get by-row kind) all (if (place/alone? state) identity #(cond-> (or alike {}) (seq %) (assoc (nth row 2 nil) %)))
        by (fn [to] (place/row-costs state memory to table)) to (led-to state said place) [told led] (mapv #(place/of-all % (dissoc by-row kind)) (by to))
        ;; what was never tried there is told by other places, and that together
        untried? (and table (seq (place/untried table (assoc others row outs))))
        cost (fn [outs to] (let [[as-known gone] (by to) now (all outs) rows (if (empty? outs) others (assoc others row outs)) else (+ (double (nats names usual (place/plain rows))) (double led) (double (gone kind now)))]
                             (cond (nil? table) else
                                   untried? (place/either (:alike memory) ((place/as-it-is state memory to #(ask names usual place %) table) rows) else)
                                   :else (place/either (:alike memory) (+ (double told) (double (as-known kind now))) else))))
        without (double (cost outs to))]
    (fn [out p] (- (double (cost (update outs out (fnil inc 0)) (if p (fn [row to-out] (if (= out to-out) (get said [place row to-out] p) (to row to-out))) to))) without))))

(defn- once-more
  "The guess with one more outcome of a row of a place. That a signal does what it did there
  before says nothing of other places, so what is usual counts it once. When the agent comes back
  something may have changed each time. What several signals did together is not what is usual for
  any of them."
  [{:keys [known] :as state} guess [id :as place] [look signal :as row] out]
  (let [new? (or (nil? signal) (not (or (get (place/came (get-in guess [:rows place]) row) out) (get (place/came (known place) row) out))))]
    (-> guess (update-in [:rows place row out] (fnil inc 0)) (cond-> (and new? look (not (place/several? row))) (update :usual place/noted (rules-of state id) row out)))))

(defn- told "The guess once this outcome came of a row where it is, for so many nats. `own-row` and `as` are how its last piece has both."
  [state {:keys [frame at own pieces] :as guess} row out [own-row as] nats]
  (-> (once-more state guess [frame at] row out) (update :cost + nats) (update-in [:pieces (dec (count pieces)) 1 own own-row as] (fnil inc 0))))

(defn- paid "The guess for so many nats more that no row tells of." [guess nats] (-> guess (update :cost + nats) (update :prior + nats)))

(defn- gave
  "The guess once this came of the signal that was given where it is, for so many nats by all that
  it depends on. If some of that is only supposed the row does not have it. What came takes
  as much as it does then, `:by-seen`, by itself, and only the rest was foretold by what is supposed.
  If nobody `saw?` what the place showed, or what came of it, no row has it."
  [{:keys [by-seen saw?] :as state} guess row out as-own nats & [p]]
  (if-not saw? (paid guess nats) (cond-> (told state guess row out as-own nats) by-seen (update :prior + (- (double nats) (double (by-seen out p)))))))

(defn- showing
  "The guess with what its place shows now, which is seen."
  [{:keys [frame at own pieces] :as guess} look]
  (let [k (dec (count pieces))] (-> guess (assoc-in [:last [frame at]] look) (assoc-in [:pieces k 1 own [nil ::place/left]] {look 1}) (update :way conj [k own]))))

(defn- that-may-stand
  "What is known of each frame that may stand at a place by what it showed first, in this visit or before: its rows."
  [{:keys [before known]} guess place]
  (let [{:keys [with frames]} (:memory before)]
    (map #(get-in frames [% :table spot]) (distinct (mapcat with (mapcat #(keys (get % [nil ::place/first])) [(get-in guess [:rows place]) (known place)]))))))

(defn- told-of
  "The looks that something tells of for a row of a place: what came of it there, in
  this visit and before, and wherever that stands which may stand there by what it showed first. All others
  are as likely as each other. If it shows one never met it is none of those that were."
  [{:keys [known] :as state} guess place row]
  (let [rows (get-in guess [:rows place]) looks (fn [table] (remove place/gone? (keys (place/came table row)))) was (first row)]
    (into (cond (senses/unmet? was) (conj (met-there state guess place) was) was #{was} :else #{}) (mapcat looks) (list* rows (known place) (that-may-stand state guess place)))))

(defn- spread
  "How likely which of `n` looks comes, or one never met, by what each takes. Those that nothing
  is `told` of are as likely as each other, together they are the `:other`. Where it shows one
  that was never met that is `:other` as well, and told."
  [n told nats]
  (let [p (fn [look] (Math/exp (- (double (nats look))))) others (- (inc (long n)) (count told))]
    (reduce (fn [m look] (update m look (fnil + 0.0) (p look))) {:other (* others (double (p ::other)))} told)))

(defn- in-groups "What may be shown, {look p}, as looks that are as likely as each other, [[p how-many] ..], if `n` are known." [n looks]
  (let [others (max 1 (- (inc (long n)) (count (dissoc looks :other))))] (map (fn [[look p]] (if (= :other look) [(/ (double p) others) others] [p 1])) looks)))

(defn- to-learn
  "What it would teach once more what comes of a row of a place by a guess, that being foretold in
  `groups`, and what to do so again and again, for as many `tries` as are asked for (`place/to-learn`)."
  [{:keys [known memory tries] :as state} {:keys [rows usual]} [id :as place] row groups]
  (let [ways (place/tried (assoc state :usual usual :rules (rules-of state id)) memory (known place) (get rows place) row)]
    (mapv (fn [before] (reduce + 0.0 (map (fn [[p times]] (* (double p) (place/to-learn memory row times groups before))) ways))) (range tries))))

(defn- lies "How the piece where the agent is lies in its frame, by a guess." [{:keys [pieces]}] (peek (peek pieces)))
(defn- was-at "Where the agent was at a moment, as the pieces of the guess lie now, nil if nobody saw it." [state {:keys [pieces way]} moment]
  (when-let [[k at] (way moment)] (let [[frame _ shift] (pieces k)] [frame (topology/on (rules-of state frame) at shift)])))

(defn- piece-at
  "Of which frame the piece is where the agent was at any moment, where in it that was, and how
  it lies, [frame own shift]: as all is filed now, or by a guess if that was in this visit."
  [{:keys [moments memory]} {:keys [pieces way]} moment]
  (if-let [[key own] (get moments moment)]
    (let [[id shift] (get-in memory [:where key])] [id own shift])
    (when-let [[k own] (get way (- (long moment) (count moments)))] (let [[frame _ shift] (pieces k)] [frame own shift]))))

(defn- at-moment "Where the agent was at any moment." [state guess moment]
  (when-let [[id own shift] (piece-at state guess moment)] [id (topology/on (rules-of state id) own shift)]))

(defn- first-moments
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

(defn- weighed
  "The guesses by all that is known now: each is a piece as any other. What was
  thought of a step when it was taken counts no more."
  [state guesses]
  (let [state (asking state)] (mapv (fn [{:keys [rows prior] :as g}]
                                       (assoc g :cost (reduce-kv (fn [sum place rows] (+ (double sum) (guess-cost state g place rows))) (double prior) rows)))
                                     guesses)))

(defn- coming "The row of a place that tells what is shown when the agent comes there." [{:keys [last]} place] (place/coming (get last place)))

(defn- arriving "How much it takes that a place shows the look when the agent comes there, by the row that tells it. What came of several signals together takes nothing by itself, that is all paid for by `found-now`." ^double [state guess place look]
  (double ((dearer state guess place (coming guess place)) look nil)))

(def ^:private few "How many guesses do if it is told where the agent was, or if all is only asked roughly." 4)

(defn- last-there "Which piece of a guess the agent was in when it was at a place last, and where in that: [k own]." [state {:keys [pieces]} [id at]]
  (first (for [k (range (dec (count pieces)) -1 -1) :let [[frame piece shift] (nth pieces k)] :when (= frame id) own (keys piece) :when (= at (topology/on (rules-of state id) own shift))] [k own])))

(defn- left-as "The guess with how a place was left, as that is told by now." [state guess place was]
  (let [[k own] (last-there state guess place)] (cond-> (assoc-in guess [:last place] was) k (assoc-in [:pieces k 1 own [nil ::place/left]] {was 1}))))

(defn- tied-by
  "What the `:ties` say by a guess: [[kind place signal there by] ..]. A signal that is given at a
  place `:does` something where another one is, `there`, and in the rows of that it is called `by`.
  Or it `:asks` what is there, and that is what the agent had `by` then. The signal that is learned
  from now, `:given`, is not in the log yet."
  [{:keys [ties log given] :as state} guess]
  (for [[kind then there] ties :let [[id own shift] (piece-at state guess then) done (if (= then (dec (count log))) given (first (get log (inc (long then))))) to (at-moment state guess there)] :when (and id done to)
        :let [place [id (topology/on (rules-of state id) own shift)]] :when (not= place to)]
    [kind place (topology/called shift done) to (if (= :does kind) [::place/from then] [::place/there there])]))

(defn- reaches "Which other places have to do with a signal that is given where a guess has the agent, in this kind of way, {place by}." [state {:keys [frame at] :as guess} kind signal]
  (into {} (for [[as place done there by] (tied-by state guess) :when (and (= kind as) (= place [frame at]) (= done (topology/called (lies guess) signal)))] [there by])))

(defn- met-there "All looks that a guess knows of a place." [{:keys [known]} guess place] (into (place/shown (get-in guess [:rows place])) (place/shown (known place))))

(defn- unseen? "Whether nobody saw what a place shows now: a signal did something there since the agent left it, or it was not there in this visit." [{:keys [last]} place]
  (let [was (get last place)] (or (nil? was) (some? (place/since was)))))

(defn- seen-at
  "What a guess knows a place to show now, #{look}: what the agent saw there last, or what is `:supposed`. If it was not there in
  this visit, or something was done there since, that may be all that it ever saw there. nil if it only shows what was never met there."
  [state {:keys [last supposed] :as guess} place]
  (cond (contains? supposed place) (let [look (first (supposed place))] (when-not (senses/unmet? look) #{look})) (unseen? guess place) (met-there state guess place) :else #{(get last place)}))

(defn- as-shown
  "The rules of a frame as they hold by what a guess knows its places to show (`topology/showing`), or by what is said of some `besides`, {place #{look}}."
  [state guess id & [besides]]
  (topology/showing (rules-of state id) #(if (contains? besides %) (besides %) (seen-at state guess [id %]))))

(defn- step-to
  "Where a signal leads by the rules from where a guess has the agent, [place own], as the frame calls it and as its last piece
  does. The place is nil or `:unknown` as `topology/leads` has it. If rules hold with some looks only, and go by what was shown
  before the piece began, it can not tell where that is, and then that is `:unknown`."
  [state {:keys [frame at own] :as guess} signal]
  (let [by (lies guess) rules (rules-of state frame) to (topology/leads (as-shown state guess frame) at (topology/called by signal))]
    (if (or (nil? by) (not (vector? to))) [to to]
        (let [own (topology/leads (topology/showing (topology/rules-in rules by) #(seen-at state guess [frame (topology/on rules % by)])) own signal)]
          (if (and (vector? own) (or (not (topology/guarded? rules)) (= to (topology/on rules own by)))) [to own] [:unknown nil])))))

(defn- supposing "The guess as if this had come of a row of a place, which nobody saw: what the place shows then, after how many signals, and all that was supposed for that." [state guess place [_ signal :as row] look]
  (-> (once-more state guess place row look) (update-in [:supposed place] (fn [[_ n so-far]] [look (if (= ::place/first signal) 0 (inc (long (or n 0)))) (conj (or so-far []) [row look])]))))

(defn- shows-now "What a place shows by a guess now, which may only be supposed." [{:keys [last supposed] :as guess} place] (if (unseen? guess place) (first (get supposed place)) (get last place)))

(defn- likelier "The ways [guess how-likely] from which it is asked on: a few." [ways] (take few (sort-by (comp - peek) ways)))

(defn- by-now
  "What a place that is `unseen?` may show by now, [[guess how-likely] ..], each guess with that
  `:supposed`: by how it was left and by what each signal did that came there since, one after the
  other, or by what it showed when the agent came there at other times. It may be one that it never
  showed, `:other`. What a signal did there once it may do again, so each guess has all that it
  supposes as if it had been seen. Nothing of that is ever filed. If these signals came there together
  before, that tells more. If it turns out to show the `look`, that is one of those that are asked,
  whether it ever did or not."
  [{:keys [memory known] :as state} guess place & [look]]
  (let [n (senses/how-many state) met (met-there state guess place) looks (cond-> met look (conj look)) was (get-in guess [:last place]) row (coming guess place) [from asked so-far :as before] (get-in guess [:supposed place])
        shows (fn [[guess]] (first (get-in guess [:supposed place])))
        after (fn [[guess p] [was :as row]] (let [nats (dearer state guess place row)] (for [[look q] (spread n (cond-> looks (senses/unmet? was) (conj was)) #(nats % nil)) :when (pos? (double q))] [(supposing state guess place row look) (* (double p) (double q))])))
        begin (reduce (fn [guess [row look]] (once-more state guess place row look)) guess so-far)
        ways (reduce (fn [ways signal] (into [] (mapcat (fn [way] (after way [(shows way) signal]))) (likelier ways)))
                     (cond (and before look (senses/unmet? from) (not (contains? met look))) (let [[is else] (senses/as-one state from look met)] (cond->> [[begin else]] (pos? (double is)) (cons [(assoc-in begin [:supposed place 0] look) is])))
                           before [[begin 1.0]]
                           (nil? (:was was)) (after [begin 1.0] [nil ::place/first])
                           :else [[(assoc-in begin [:supposed place] [(:was was) 0 []]) 1.0]])
                     (drop (or asked 0) (place/since was)))
        came (when (and (place/several? row) (not before)) (merge-with + (get-in guess [:rows place row]) (get (known place) row)))]
    (if (empty? came) ways
        (let [odds (reduce (fn [odds [_ p :as way]] (update odds (shows way) (fnil + 0.0) p)) {} ways) again (memoize (fn [look] (/ (Math/exp (- (place/run-cost memory came {look 1} odds))) (double (odds look)))))]
          (mapv (fn [[guess p :as way]] [guess (* (double p) (double (again (shows way))))]) ways)))))

(defn- as-of-now
  "What a guess may be if it is asked what those places show by now that a signal `:asks` for. Where
  nobody saw that each way that it may be is `:supposed`. What the signal does then tells which
  of them is right, but that is no evidence of what is there."
  [state guess signal]
  (reduce (fn [guesses there]
            (into [] (mapcat (fn [guess] (for [[as-if p] (likelier (by-now state guess there))] (-> guess (paid (- (Math/log (double p)))) (assoc-in [:supposed there] (get-in as-if [:supposed there])))))) guesses))
          [guess] (filter #(unseen? guess %) (keys (reaches state guess :asks signal)))))

(defn- had-by
  "What the agent `had` when a signal comes, and what those places show that this `:asks` for: all
  of it, and so much as was seen."
  [{:keys [had seen] :as state} guess signal]
  (reduce-kv (fn [[all so-much] there by] (let [look (shows-now guess there)] [(assoc all by look) (if (unseen? guess there) so-much (assoc so-much by look))])) [had (if seen (peek seen) had)] (reaches state guess :asks signal)))

(defn- reaching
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

(defn- arrived [state {:keys [frame at own pieces] :as guess} look nats]
  (let [row (coming guess [frame at]) own-row (if (or (get-in (peek pieces) [1 own]) (place/never-seen? row)) row [nil ::place/first])]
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
                 (-> guess (assoc-in [:open part] (update-vals left #(/ (double %) all))) (paid nats))))
             guess open))

(defn- laid
  "The guess with one of its frames laid on another, for as much as it takes to
  say so. The pieces stay what they are, so what leads to them does too, and what
  was said stays said. What is known there, or was found by both, is weighed
  again."
  [state {:keys [frame at pieces last rows said sizes places open supposed] :as guess} from to shift nats]
  (let [rules (rules-of state to) from? (comp #{from} first) over (fn [[id at :as place]] (if (= id from) [to (topology/on rules at shift)] place)) as-over (fn [[id] rows] (if (= id from) (as-there rows shift) rows)) led (fn [out] (if (vector? out) (into [:to] (over (subvec out 1))) out))
        pieces' (mapv (fn [[id piece own :as all]] (if (= id from) [to piece (topology/then rules own shift)] all)) pieces)
        both (into {} (for [[id :as place] (keys rows) :when (= id from) :let [there (over place)] :when (rows there)] [there (apply by-pieces state pieces' there)]))
        rows' (merge (into {} (map (fn [[place rows]] [(over place) (update-vals (as-over place rows) (fn [outs] (reduce-kv (fn [o out n] (update o (led out) (fnil + 0) n)) {} outs)))])) rows) (update-vals both first))
        last' (merge (update-keys last over) (update-vals both peek))
        ;; what was supposed of a place is over if it was seen since, and what is now goes by the one that the agent is in
        supposed' (merge (reduce dissoc (into {} (remove (comp from? key)) supposed) (map over (filter from? (keys rows)))) (update-keys (into {} (filter (comp from? key)) supposed) over))
        new (merge guess {:rows rows' :last last' :supposed supposed' :said (into {} (map (fn [[[[id :as place] row out] p]] [[(over place) (if (= id from) (row-there row shift) row) (led out)] p])) said)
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
  lie there tell, {look how likely}. All that lie there tell it together (`composition`), by what the places
  showed first: what became of one since hides nothing."
  [{:keys [memory lying] :as state} {:keys [rows]} known [id at]]
  (let [rules (rules-of state id) shown (reduce (fn [m q] (if-let [look (or (place/found (get rows [id q])) (place/found (get-in memory [:frames id :table q])))] (assoc m q look) m)) {} known)
        these (for [[_ _ other shift _ one] (lying (within state id) memory id shown)] [one (get-in memory [:frames other :table (topology/on rules at shift)])])]
    (if (not-any? peek these) {}
        (reduce (fn [m [so-much [_ rows]]] (reduce (fn [m look] (update m look (fnil + 0.0) (* (double so-much) (double (place/first-look state memory rows look))))) m (keys (get rows [nil ::place/first])))) {}
                (map vector (composition/tells (for [[one rows] these] (cond-> one rows (assoc-in [:more at] 1.0))) at) these)))))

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

(defn- shows-there "How likely a place shows each look when the agent comes there, {look p}." [state guess place]
  (let [{:keys [nats told]} (arrival state guess place)] (spread (senses/how-many state) @told nats)))

;; In the dark a guess goes on where a signal leads as it does in thought. What the place shows
;; where the agent is then is only asked once another signal is given there, or if somebody wants
;; to know: that is `:supposed`, and paid for. No row ever tells of it.

(defn- in-the-dark? "Whether a guess has it that nobody saw what the place shows where the agent is: nothing told of that, or only some senses, or what they told is not so." [{:keys [way]}] (nil? (peek way)))

(def ^:private unseen-too "What the row is called by that tells what a place shows once a signal was given there in the dark." [::place/from ::place/unseen])

(defn- as-if
  "The guess as if the place where it is shows this look now, which is so likely. A signal is given there, and nobody sees what for."
  [state {:keys [frame at last] :as guess} look p]
  (let [here [frame at] was (get last here) {:keys [last] :as now} (if (= unseen-too (peek (place/since was))) guess (left-as state guess here (place/reached was unseen-too)))]
    (-> now (paid (- (Math/log (double p)))) (assoc-in [:supposed here] [look (count (place/since (get last here))) []]))))

(defn- from-the-dark "What a guess may be once a signal is given where it is in the dark." [state {:keys [frame at supposed] :as guess}]
  (let [here [frame at]] (mapv (fn [[look p]] (as-if state guess look p)) (if-let [[look] (get supposed here)] {look 1.0} (likelier (shows-there state guess here))))))

(defn- into-the-dark
  "What a guess may be once it came to a place in the dark. That is one, unless something may have changed
  there before that nobody saw."
  [state {:keys [frame at last supposed] :as guess}]
  (let [here [frame at]]
    (if-not (or (place/since (get last here)) (get supposed here)) [guess]
            (for [[was p] (likelier (by-now state guess here)) :let [[look n] (get-in was [:supposed here]) row [look nil] nats (dearer state was here row)]
                  [look q] (likelier (spread (senses/how-many state) (told-of state was here row) #(nats % nil)))]
              (-> guess (paid (- (Math/log (* (double p) (double q))))) (assoc-in [:supposed here] [look n []]))))))

(defn- in-part
  "What a guess may be if only some senses told what the place shows where it is in the dark, `part`: [guess ..], each with what it
  shows then: a look that was met there and has that part, or another one that does."
  [state {:keys [frame at supposed] :as guess} part]
  (let [here [frame at] [look :as before] (get supposed here) shows (if before {look 1.0} (shows-there state guess here)) met (if before (met-there state guess here) (set (remove senses/unmet? (keys shows))))]
    (mapv (fn [[look p]] (as-if state guess look p)) (senses/in-part state shows part met))))

(defn- finding
  "What a guess may become once it sees what the place shows where it is. How much that takes is told
  by when it was there last. But it may be what a signal did that was given there in the dark, for so many `nats`."
  [state {:keys [frame at] :as guess} look may? & [nats]]
  (let [here [frame at] known (met state guess frame) as-told (fn [guess told] (cond-> (arrived state guess look told) nats (paid (- (double nats) (double told))) (get-in guess [:supposed here]) (update :supposed dissoc here)))]
    (if (or (contains? known at) (empty? known))
      (when (may? guess here) (let [guess (if nats guess (found-now state guess here look))] [(as-told guess (arriving state guess here look))]))
      (let [{told :nats :keys [gain]} (arrival state guess here) gain (double (gain look))
            there (cond-> (as-told (unmet state guess) (told look)) (not (zero? gain)) (assoc-in [:foretold here] gain))]
        (concat (when (may? guess here) [there]) (filter (fn [{:keys [frame at] :as laid}] (may? laid [frame at])) (known-again state there)))))))

(defn- still-the-other
  "What it takes that a place shows the look after a signal of a row, `nats` telling what an outcome takes. If only
  that it is some look that was never met there was `:supposed`, it may have been this one all along."
  [state guess place [was] look nats]
  (let [met (when (senses/unmet? was) (met-there state guess place)) by (double (nats look nil))]
    (if (or (nil? met) (contains? met look)) by
        (let [[is else] (senses/as-one state was look met)]
          (- (double (fe/log-sum-exp [(- (Math/log (double is)) (double (nats was nil))) (- (Math/log (double else)) by)])))))))

(defn- staying
  "What a guess may become if the signal let the agent stay, and it shows the look, or any if nobody
  sees that. `row` tells what came of the signal, `own-row` as its last piece has that, and `nats` what an outcome takes."
  [{:keys [saw?] :as state} {:keys [frame at] :as guess} [row own-row] nats look may?]
  (cond saw? (when (may? guess [frame at]) [(-> (gave state guess row look [own-row look] (nats look nil)) (showing look))])
        look (finding state guess look may? (still-the-other state guess [frame at] row look nats))
        :else (map (fn [[look p]] (as-if state guess look p)) (likelier (spread (senses/how-many state) (told-of state guess [frame at] row) #(nats % nil))))))

(defn- onward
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

(defn- ways-on
  "Where a signal may lead if no step does, which leads `to` that place: the `choices`, with what came of the `row`
  so far, `:known`, and how much is `:left` for each place that no way was said to lead to.
  What leads back `here` did not lead on, and where a step leads it was the step, so these
  are `:none`. What was said of ways from here stays said, the others share the rest."
  [state {:keys [at frame said] :as guess} row to]
  (let [here [frame at] gone (place/came (get-in guess [:rows here]) row) none (cond-> #{here} (vector? to) (conj [frame to]))
        {:keys [each] :as may-be} (choices state guess) before (filter vector? (keys gone)) now (fn [[id to]] (let [[ats p] (each id)] (if (contains? ats to) (double p) 0.0)))]
    (assoc may-be :known (merge (place/came ((:known state) here) row) gone) :none none
           :left (/ (- 1.0 (double (reduce + 0.0 (map #(get said [here (place/bare row) %] 0.0) before)))) (- 1.0 (double (reduce + 0.0 (map now (into none (map #(subvec % 1)) before)))))))))

(defn- elsewhere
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
                         :let [there (begins (gave state (cond-> went saw? (update-in [:said [here (place/bare row) out]] #(or % p))) row out [own-row [:to (count pieces) to]] by-it p) id to open)]
                         there (if look [(arrived state there look seen)] (into-the-dark state there))]
                     there)))]
      (mapcat ends (concat (for [[id at likely open] (fresh state guess may-be)] [id [[at] likely] open]) each)))))

(defn- evidence
  "How surprising all guesses together are."
  ^double [guesses]
  (let [best (double (reduce min (map :cost guesses)))] (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double (:cost %)))) guesses)))))))

(defn- both
  "What two that exclude each other cost together, in nats."
  ^double [a b]
  (let [a (double a) b (double b) best (min a b)] (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

(defn- what-counts "All of a guess that later prices are made of. Most have nothing `:supposed`." [{:keys [supposed] :as guess}]
  (cond-> ((juxt :rows :pieces :sizes :places :last :frame :at :own :said :open :foretold) guess) (seq supposed) (conj supposed)))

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

(defn- found-at
  "The guesses when the agent finds itself somewhere, if what is told is so: at any place of any frame,
  or in a new one. It may have been in the dark for `so-long` before that. If only some senses
  tell what is there it still is, and has that `part` (`in-part`), or none if only the agent shows something."
  [{:keys [usual] :as state} look part so-long]
  (let [[took usual] (place/found-with state (:gets state)) none {:rows {} :last {} :pieces [] :way (vec (repeat so-long nil)) :sizes {} :places {} :said {} :usual usual} s state {:keys [each] :as may-be} (choices s none)
        at (fn [id at p open] (let [nats (- (double took) (Math/log (double p))) guess (begins (assoc none :cost nats :prior nats) id at open)] (cond look [(arrived s guess look (arriving s guess [id at] look))] part (in-part s (update guess :way conj nil) part) :else [(update guess :way conj nil)])))]
    (into [] cat (concat (for [[id to likely open] (fresh s none may-be)] (at id to likely open)) (for [[id [ats p]] each to ats] (at id to p nil))))))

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
  (first (reduce (fn [[memory ids :as so-far] [k [frame piece shift]]]
                   (if (empty? piece) so-far ; the agent was there, but nobody saw anything
                   (let [id (get ids frame (if (vector? frame) :new frame)) piece (update-vals piece (fn [rows] (counts-as rows (fn [[_ k at]] [:to [visit k] at]))))]
                     [(put-in memory [visit k] id shift piece (rules-of state frame)) (assoc ids frame (if (= id :new) (:next memory) id))])))
                 [memory {}] (map-indexed vector pieces))))

(defn- by-itself
  "The guess with what came of a signal, where it is, of something that a row of its own tells of:
  that has `of` while the place shows its look. It may depend on `all` that the agent had, and is told
  by what was `seen` of that, unless nobody `saw?` when the signal was given what this is a row of."
  [state {:keys [frame at] :as guess} of signal all seen out saw?]
  (let [place [frame at] own-row (fn [had] (place/row (into [(shows-now guess place)] of) signal had)) there #(row-there (own-row %) (lies guess)) nats (fn [had] (double ((dearer state guess place (there had)) out nil))) by-all (nats all)]
    (if-not saw? (paid guess by-all) (cond-> (told state guess (there seen) out [(own-row seen) out] by-all) (not= all seen) (update :prior + (- by-all (double (nats seen))))))))

(defn- on-the-agent
  "The guess with what the signal did to what the agent `had`, by where it was: what it
  `gets` is what it shows since. What a sense shows that told nothing yet in this visit is as when one begins."
  [{:keys [had gets] [look so-much] :seen :as state} {:keys [usual] :as guess} signal all seen]
  (let [new (reduce dissoc gets (keys had)) guess (reduce-kv (fn [guess sense was] (if-let [now (get gets sense)] (by-itself state guess [sense was] signal (dissoc all sense) (dissoc seen sense) now (and look (contains? so-much sense))) guess)) guess had)]
    (if (empty? new) guess (let [[nats usual] (place/found-with (assoc state :usual usual) new)] (assoc (paid guess nats) :usual usual)))))

(defn- bringing "The guess with what the signal `brought`, by where it was given, {what number}." [{:keys [brought] [look] :seen :as state} guess signal all seen]
  (reduce-kv (fn [guess what value] (by-itself state guess [what] signal all seen value (some? look))) guess brought))

(defn- told-last "What the agent shows by what each of its senses told last, {sense look}." [{:keys [its-own]} trail]
  (let [had (peek (peek trail))] (if (= (count had) (count its-own)) had (not-empty (reduce #(merge %1 (peek %2)) {} trail)))))

(defn- as-it-came
  "The state with what is told of a step, the last of a `trail` going on as `entry`: what was `:seen` when the signal came,
  [look had], what the agent `:had`, as far as anything told of that, what it `:gets`, and what the signal `:brought`."
  [state trail [_ _ brought gets]]
  (let [[_ look _ had] (peek trail)] (assoc state :seen [look had] :had (told-last state trail) :gets gets :brought brought)))

(defn- followed
  "What the guesses may become if the signal was followed by the look, if that is so, with the
  agent where it `may?` be. What is far less likely than the best is left out. Without a look
  the agent is in the dark. It may have been led anywhere then, and as nobody saw that it is no surprise.
  What came of the signal besides is, and tells where that was given."
  [{:keys [most] [was] :seen :as state} guesses signal look may?]
  (let [state (assoc state :given signal)
        asked (vec (for [guess guesses :let [saw? (and was (not (in-the-dark? guess))) state (cond-> (assoc state :saw? (and saw? look)) (not saw?) (assoc-in [:seen 0] nil))]
                         guess (if saw? [guess] (from-the-dark state guess)) guess (as-of-now state guess signal)
                         :let [[all seen] (had-by state guess signal) {:keys [frame at] :as guess} (reaching state (bringing state (on-the-agent state guess signal all seen) signal all seen) signal)
                               by (fn [had] (dearer state guess [frame at] (row-there (place/row (shows-now guess [frame at]) signal had) (lies guess))))]]
                     [(cond-> (assoc state :had seen) (not= all seen) (assoc :by-seen (by seen))) guess (by all)]))
        on (into [] (mapcat (fn [[state guess nats]] (onward state guess nats signal look may?))) asked) costs (sort (map :cost on)) most (+ 1.0e-9 (min (+ (double far) (double (or (first costs) ##Inf))) (double (nth costs most ##Inf))))
        all (into on (mapcat (fn [[state guess nats]] (elsewhere state guess nats signal look may? most))) asked)]
    (if look all (let [left-out (- (evidence (map second asked)) (evidence all))] (mapv #(update (paid % left-out) :way conj nil) all)))))

(def ^:private hardly "How far behind it may be that a sense told what is not so, in nats, to be followed: less than one in 100." 5.0)

(defn- but-for
  "The guesses if of what was `told` of the place all is so but for what these senses tell, which were `wrong`."
  [state guesses told wrong]
  (mapv (fn [guess] (let [[nats usual] (senses/believed-of state (:usual guess) told wrong)] (assoc (paid guess nats) :usual usual))) guesses))

(defn- together-as "The guesses as likely together as so many `nats`." [guesses nats]
  (let [more (- (double nats) (evidence guesses))] (if (zero? more) guesses (mapv #(paid % more) guesses))))

(defn- misled
  "What it takes that these senses were `wrong` in what was `told`, `rough` so many nats by that alone, and the guesses then, if
  that is near enough to be followed: [nats guesses], nil if it cannot be. If nothing else was told it is the guesses before that tell, `unseen`."
  [state told unseen on near? [rough wrong]]
  (let [part (not-empty (reduce dissoc told wrong)) nats (when (and unseen (nil? part)) (evidence (but-for state unseen told wrong)))]
    (if (and nats (not (near? nats))) [nats nil]
        (let [guesses (but-for state (on nil part) told wrong)]
          (cond (empty? guesses) (when nats [nats nil])
                nats [nats (together-as guesses nats)]
                :else (let [nats (evidence guesses)] [nats (when (near? nats) guesses)]))))))

(defn- so-or-not
  "What the guesses may be once something was told of the place where the agent is, a look or `part` of one. That may be so. But some
  senses may have told what is not so there. Then nothing is known by them, as if they told nothing, and nothing is learned from that.
  What is `hardly` likely is not followed, but counts with the rest: it may have come like that as well.
  `on` tells what the guesses are by a look and a part, and `usual` is what was usual before. If it is no surprise that nothing
  is told of the place, the guesses before that are `unseen`, and tell how likely that is without asking on."
  [state look part usual unseen on]
  (let [told (if look (senses/shown state look) part) so (cond-> (on look part) (seq told) (as-> guesses (but-for state guesses told #{})))]
    (if (or (empty? told) (empty? so)) so
        (let [all (evidence so) near? (fn [nats] (< (- (double nats) all) (double hardly)))
              ways (keep (partial misled state told unseen on near?) (senses/may-be-wrong state usual told (+ all (double far))))]
          (into (together-as so (reduce both all (for [[nats guesses] ways :when (nil? guesses)] nats))) (mapcat second) ways)))))

(defn- led-on
  "What the guesses may become by a signal (`followed`), if this look was told of what is there, or only a `part` of one (`so-or-not`)."
  [{:keys [gets brought] :as state} guesses signal look part may?]
  (so-or-not state look part (:usual (first guesses)) (when (and (empty? gets) (empty? brought)) guesses)
             (fn [look part] (cond->> (followed state guesses signal look may?) part (into [] (mapcat #(in-part state % part)))))))

(defn- begun "The guesses when the agent finds itself somewhere (`found-at`), and some of what it is told there may not be so (`so-or-not`)." [{:keys [usual] :as state} look part so-long]
  (so-or-not state look part usual nil (fn [look part] (found-at state look part so-long))))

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


(defn- in-hindsight "How surprising all was, by what is known of it now." ^double [{:keys [surprise hindsight]}] (- (double surprise) (double hindsight)))

(defn- told? "Whether anything was told at a moment, as the trail has it, of the place, maybe a `part` only, or of the agent." [[_ look _ had] part] (or (some? look) (some? part) (some? had)))

(defn- gone-through
  "The guesses that are left of the visit if they have the agent only where it
  `may?` be at each moment, and how surprising all was for them by each: [guesses
  [nats ..]]. They come about by the same steps, for the same prices."
  [{:keys [before trail parts] :as state} may?]
  (let [so-long (count (take-while #(not (told? (trail %) (get parts %))) (range (count trail)))) state (asking (assoc state :usual (:usual before) :most few))
        from (fn [off costs on] (let [guesses (likeliest on few) off (+ (double off) (double (reduce min (map :cost on))))] [guesses off (conj costs (+ off (evidence guesses)))]))
        [guesses off costs] (reduce (fn [[guesses off costs] now]
                                      (let [[signal look :as entry] (trail now) on (led-on (as-it-came state (subvec trail 0 now) entry) guesses signal look (get parts now) (fn [guess place] (may? guess now place)))] (if (seq on) (from off costs on) (reduced nil))))
                                    (let [[_ look _ gets] (trail so-long)] (from 0.0 [] (begun (assoc state :gets gets) look (get parts so-long) so-long))) (range (inc so-long) (count trail)))]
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
  (let [{:keys [apart] :as reading} (readings/places (map (fn [[signal look] had] [(if (and signal had) [signal had] signal) look]) trail (cons nil (map peek trail)))) looks (mapv second trail) ats (mapv #(was-at state best %) (range (count trail)))
        told (fn [others?] (as-told state reading (fn [was now] (or (contains? apart [was now]) (and others? (not= (looks was) (looks now))))))) has? (fn [may?] (every? #(may? best % (ats %)) (range (count trail))))
        followed (when-not (has? (told (boolean (seq apart)))) (gone-through state (told true)))
        known (gone-through state (as-told state {:same (mapv (reduce-kv (fn [m now at] (if (or (nil? at) (m at)) m (assoc m at now))) {} ats) ats)} (constantly true)))]
    [(first followed) (when-let [costs (seq (keep peek [followed known]))] (apply min-key peek costs))]))

(defn- cheaper
  "The state with the visit as it is known now, `costs` being how surprising all of it
  was by each moment, if that is less than it was. What it cost to find that out is
  held against nothing."
  [{:keys [log before] :as state} costs]
  (let [less (- (in-hindsight state) (double (:cost before)) (double (peek costs))) over (- (count log) (count costs))]
    (if (pos? less)
      (-> state (update :hindsight + less) (assoc :log (into (subvec log 0 over) (map (fn [moment from to] (assoc moment 4 (- (double to) (double from)))) (subvec log over) (cons 0.0 costs) costs))))
      state)))

(defn- doubted
  "The state with how much doubt is due by now. The guesses are weighed again by
  that, and so is what the visit looks like by what followed (`cheaper`)."
  [{:keys [best memory most] :as state}]
  (if-not best state ; nothing was sensed yet
    (let [;; the rows of all places, [rules to rows], as they were filed and as they went on in this visit. What stands at several of them has what came at all as one, and if one does something else that is not by chance.
          ;; Nor is it if something else stands at a place when the agent comes again. How often that is so is learned for itself (`learned`), so what is shown then tells nothing here
          filed (into {} (for [[id {:keys [table size]}] (:frames memory) :when (:met size) [at rows] table] [[id at] (resolved memory rows)]))
          all (for [[[id :as place] rows] (reduce-kv (fn [all place rows] (update all place #(place/plus (or % {}) rows 1))) filed (:rows best))] [(rules-of state id) (led-to state (:said best) place) rows])
          runs (for [[rules to rows] all :let [state (assoc state :rules rules)] [row came] (place/by-had rows) :when (not (or (place/several? row) (= ::place/first (second row))))] [state row came #(place/usually state to row %)])
          memory (cond-> (place/doubting memory runs) (not (place/alone? state)) (as-> memory (place/guarding state memory all)))
          state (-> state (assoc :memory memory) (update-in [:before :memory] merge (select-keys memory [:doubts :by-chance :guarded :news])))
          [others costs] (read-again state) guesses (weighed state (:guesses state)) more (weighed state others)
          ;; one that was there already is none more
          all (vals (reduce (fn [all guess] (update all (what-counts guess) (fn [is] (if (and is (<= (double (:cost is)) (double (:cost guess)))) is guess)))) (into {} (map (juxt what-counts identity)) guesses) more))]
      (noted (cond-> (assoc state :guesses (likeliest all most) :again (* 2 (count (:trail state))))
               costs (cheaper costs))))))

(defn- reconsidered
  "The state, doubted again if twice as much is known of the visit as last time."
  [{:keys [trail again] :as state}]
  (if (< (count trail) (long again)) state (doubted state)))

(defn- as-filed
  "The state with the visit that is over taken for what it is told to have been, `:filed`, or for
  what the best guess makes of it. What else it may have been is kept, with how surprising each is
  among all, its `:shares`. If no guess has it any more like it is told it is the best one."
  [{:keys [guesses visit filed] :as state}]
  (let [first-at (first-moments state) all (evidence guesses)
        read (fn [k guess] (let [first-at (first-at k)] (mapv (fn [i] (when-let [place (was-at state guess i)] [(first-at (subvec place 0 1)) (first-at place)])) (range (count (:way guess))))))
        by (group-by first (map-indexed (fn [k guess] [(read k guess) guess]) guesses)) best (read 0 (first guesses)) told (get filed visit best) lost? (not (contains? by told)) is (if lost? best told)]
    (cond-> (assoc-in state [:shares visit] [is (update-vals by #(- (evidence (map peek %)) all))])
      lost? (update :filed dissoc visit)
      (not= is best) (-> (assoc :guesses [(peek (first (by is)))]) noted))))

(defn- disputed
  "The moments of a visit that others take for something else than a state does, and what they are
  by each: [[[moment is other] ..] ..], for each of the others."
  [{:keys [shares against]} visit]
  (let [begin (long (reduce + 0 (map (comp count first) (take visit shares)))) [is] (get shares visit)]
    (for [other (when is (keys (against visit)))] (remove (fn [[_ is other]] (= is other)) (map vector (iterate inc begin) is other)))))

(defn- likeliest?
  "Whether what a state takes a visit for is likelier than what others take it for." [{:keys [shares against]} visit]
  (let [[is may-be] (shares visit)] (every? (fn [[other nats]] (neg? (compare [(may-be is) is] [nats other]))) (against visit))))

(defn- as-said?
  "Whether by what is filed the visits are what the state says that they were. Only what others take for something
  else is asked, and what they do not agree on tells: is it in the frame, and at the place, that is said, both
  told by a moment there, or where the agent never was before? The likeliest reading of a visit stands for all
  that nobody follows, so there it may turn out to be anything but what others take it for."
  [{:keys [against] :as state}]
  (let [first-at (delay ((first-moments state) nil)) at (memoize #(at-moment state nil %))
        there? (fn [moment [frame place :as told]] ; without a place nobody saw what there was
                 (let [[id :as is] (at moment)] (if (nil? told) (nil? is) (and is (= id (first (at frame))) (= is (at place)) (or (not= moment frame) (= moment (@first-at [id]))) (or (not= moment place) (= moment (@first-at is)))))))]
    (every? (fn [visit] (every? (fn [apart] (or (every? (fn [[moment is]] (there? moment is)) apart) (and (likeliest? state visit) (not-every? (fn [[moment _ other]] (there? moment other)) apart)))) (disputed state visit))) (keys against))))

(defn- put-away
  "Files a visit that is over, and asks again about all others: first where
  each piece belongs that was met on a way, and then what is at each place. But what a visit is
  taken for by others is left to them (`as-said?`)."
  [{:keys [visit shares against moments] :as state}]
  (let [{:keys [pieces way] :as best} (:best state) known (:memory state) filed-as (kept state best) where (:where filed-as)
        ;; what each place was filed as, which is no proof for the visit it comes from
        key-of (fn [[v k] at] (if (= v visit) (let [[frame _ shift] (pieces k)] [frame (topology/on (rules-of state frame) at shift)]) (let [[id shift] (where [v k])] [id (topology/on (get-in filed-as [:frames id :rules]) at shift)])))
        nats (memoize (fn [names key rows] (standing-cost (assoc state :rules {:names names}) known key rows)))
        stands? #(= :stands (role %)) asked (remembering state) moments (into moments (map (fn [at] (when-let [[k own] at] [[visit k] own]))) way)
        asks (fn [memory]
               (let [around (fn [key] (get-in memory [:frames (first (if (stands? key) key (get-in memory [:where key]))) :rules])) ; of the frame it is in, or that it stands in
                     own-rules (fn [key] (topology/rules-in (around key) (second (get-in memory [:where key]))))]
                 {:state state :entry (entries where) :rules #(if (stands? %) links-only (own-rules %))
                  ;; of a whole frame it is asked by one of its pieces, and how that lies in it by the rules of the frame
                  :cost (fn [key & [own rules]] (if (stands? key) (in-frame (assoc asked :rules (around key)) nil)
                                                    (in-frame (assoc asked :rules (or rules (own-rules key))) (fn [names at rows] (nats names (key-of key (if rules (topology/off rules at own) at)) rows)))))}))
        settle (fn [stays] (let [now (settled (assoc (asks filed-as) :mine? (complement stands?) :stays? stays) filed-as)] (when (as-said? (assoc state :memory now :moments moments)) now)))
        open (filter #(contains? shares %) (keys against)) stay (fn [visits] (into #{} (for [visit visits apart (disputed state visit) [moment] apart :let [[key] (moments moment)] :when key] key)))
        memory (or (some settle (distinct [(stay (remove #(likeliest? state %) open)) (stay open)])) filed-as)
        places (into {} (for [[id {:keys [table size]}] (:frames memory) :when (:met size) [at rows] table] [[id at] rows]))
        state (assoc state :memory memory :visit (inc (long visit)) :best nil :guesses [] :trail [] :parts {} :moments moments :here (if (seq (second (peek pieces))) [[visit (dec (count pieces))] (:own best)] (peek (filterv some? moments))))
        state (retold state (into places (map #(vector % {})) (remove #(or (contains? places %) (not (stands? %))) (keys (:where memory)))))
        memory (settled (assoc (asks memory) :mine? stands?) (:memory state))]
    (assoc state :memory memory :before {:memory memory :usual (:usual state) :cost (in-hindsight state)})))

(defn- ended
  "The state with the visit filed, that is over. There is nothing to file of one that was in the dark
  from beginning to end, and of what is not learned from only what was before (`gone-back`)."
  [{:keys [best trail visit kept] :as state}]
  (cond kept (recur kept)
        best (put-away (as-filed (doubted state)))
        (seq trail) (let [none (mapv (constantly nil) trail)] (-> state (update :moments into none) (assoc-in [:shares visit] [none {none 0.0}]) (assoc :visit (inc (long visit)) :trail [] :parts {})))
        :else state))

(defn- step
  "`signal` led to a place that shows the look, and the agent shows its `own`. It `brought` something.
  Without a look nobody saw where it led, or only a `part` of what is there. As long as nothing was seen in a visit there is nothing to tell of."
  [{:keys [most] :as state} signal look brought own part]
  (let [{:keys [guesses trail] :as state} (if signal state (ended state)) entry [signal look brought own] on? (seq guesses) state (cond-> state (not on?) (assoc :again (+ 2 (count trail))) part (assoc-in [:parts (count trail)] part))]
    (if-not (or on? (told? entry part)) (update state :trail conj entry)
            (let [asked (asking (as-it-came state trail entry)) now (if on? (led-on asked guesses signal look part (constantly true)) (begun asked look part (count trail)))]
              (-> state (update :surprise + (- (evidence now) (if on? (evidence guesses) 0.0))) (assoc :guesses (likeliest now most)) (update :trail conj entry) noted)))))

(defn- unsensed? "Whether nothing was sensed at a moment, as the log has it." [[_ sensed]] (empty? sensed))

(defn- logged
  "The state after a step, [signal sensed seen brought ..]: with what was `sensed`, what was `seen` in
  that, both by sense, what the signal `brought`, and how surprising all that was."
  [state [signal sensed seen brought :as entry]]
  (let [now (let [[state look own part] (senses/as-view state seen)] (step state signal look brought own part))]
    (-> now (dissoc :known-looks) (update :log conj [signal sensed seen brought (- (double (:surprise now)) (double (:surprise state)))]))))

(defn- in-use
  "The shapes of the rules that some frame has where the agent has been: of those
  that are filed, and of those in this visit by the best guess. If its doubts are
  weighed that is the same once the visit is filed, as a piece is only put to
  others with its own rules."
  [{:keys [memory best] :as state}]
  (into (set (keys (rules-had memory))) (map (fn [[id]] (:shape (rules-of state id)))) (:pieces best)))

(defn- lived
  "All that was sensed gone through again, had new frames begun with these rulesets
  from the start. Which looks there are, and how much is alike, new and in doubt, is known by now. As long as
  nothing came back, that a signal led on and that all changed on the spot say
  the same. `leads?` is the belief to begin with that it led on. A visit that is
  over never costs less later. So once those cost more than `most` the rest is
  left out, and `:log` is what was gone through. That is no reading of the visit it
  breaks off in, so nothing is asked again of it."
  [{:keys [log] :as state} rulesets leads? & [most]]
  (let [memory (merge (none) (odds (:memory state))) usual (if leads? (zipmap (mapcat :names rulesets) (repeat {:step 1 :same 1})) {})
        now (reduce (fn [state [signal :as entry]]
                      (let [now (logged state entry)] (if (and most (nil? signal) (< (double most) (double (:cost (:before now))))) (reduced (update now :log pop)) now)))
                    (merge nothing (select-keys state [:senses :looks :outcomes :its-own :given-up :hints :told :ties :next-fit :most :enough :asked :left-out :ways :filed :against :gone]) {:rulesets rulesets :usual usual :memory memory :before {:memory memory :usual usual :cost 0.0} :priced (volatile! {})}) log)]
    (dissoc (if (< (count (:log now)) (count log)) now (doubted now)) :priced)))

(defn- to-say "What it takes to say some rules, if the signals are those that came, and the looks those that places are known to show." ^double [{:keys [log] :as state} rulesets]
  (double (proposals/price (map topology/says rulesets) (count (distinct (keep first log))) (senses/how-many state))))

(defn- tie-price "What it takes to say which places have to do with each other, by how many are told apart." ^double [{:keys [ties log best] :as state}]
  (if (empty? ties) 0.0 (double (proposals/price-of-ties (count ties) (count (distinct (keep first log))) (count (into #{} (keep #(at-moment state best %)) (range (count log))))))))

(defn- says "What a state says of all that was sensed, and has not from that." [state] (select-keys state [:ties :filed :against :gone]))
(defn- all-of "What was gone through if that is all that was sensed (`lived`), else nil." [{:keys [log]} now] (when (= (count (:log now)) (count log)) now))

(defn- at-this-rate
  "How surprising all was if the rest is as what was gone through, `now`, until that was too dear." ^double [{:keys [log]} {gone :log :as now}]
  (let [all (count log) through (count gone)] (if (= all through) (in-hindsight now) (* (double (:cost (:before now))) (/ (double all) (max 1.0 (double through)))))))

(defn- like "What a state says of the senses and of the places that have to do with each other." [{:keys [its-own ties]}] [its-own ties])
(defn- way "How a state explains what was sensed: [its-own ties filed]." [{:keys [its-own ties filed]}] [its-own ties filed])
(defn- taken "What a state takes the visits for that are over." [{:keys [shares]}] (mapv first shares))

(defn- parted
  "The first visit that two states take for something else, nil if they take all for the same, or
  do not say the same of the senses and of the ties."
  [a b]
  (when (= (like a) (like b)) (some (fn [[visit is other]] (when (not= is other) visit)) (map vector (range) (taken a) (taken b)))))

(defn- beside
  "What others take the visits for where they part from a state, and how surprising that was, {visit {reading nats}}."
  [state others]
  (reduce (fn [found other] (if-let [visit (parted state other)] (let [[is may-be] (get-in other [:shares visit])] (update-in found [visit is] (fnil min ##Inf) (may-be is))) found)) {} others))

(defn- stands-for
  "What it takes to take a visit for what a state does, and how much else it may have been that nobody asked for."
  [{:keys [shares against gone] :as state} visit]
  (let [[is may-be] (shares visit) others (dissoc (merge (gone visit) (against visit)) is) share (fn [readings] (reduce + 0.0 (map #(Math/exp (- (double (get may-be % ##Inf)))) readings)))]
    (cond (not (likeliest? state visit)) [(may-be is) 0]
          (empty? others) [0.0 (dec (count may-be))]
          :else [(- (Math/log (max (double (share [is])) (- 1.0 (double (share (keys others))))))) (count (remove others (keys (dissoc may-be is))))])))

(defn- told-apart
  "Some states that explain what was sensed in other ways, each with what it takes to take the visits
  for what it does, `:apart`, and how much else they may have been that nobody asked for, `:unread`.
  Those that take all the same until some visit share what that may have been: each has its own
  share, and the one with the largest has the share of all that nobody follows as well. What came
  later spoke against what is `:gone`, that is nobody's. So one alone pays nothing, and if all are
  followed they are as likely together as all was. What they take that visit for is told from then on,
  and that it is `:against` what the others do."
  [states]
  (mapv (fn [{:keys [shares] :as state}]
          (let [others (beside state states) state (reduce (fn [state visit] (assoc-in state [:filed visit] (get-in shares [visit 0]))) (assoc state :against others) (keys others)) each (map #(stands-for state %) (range (count shares)))]
            (assoc state :apart (reduce + 0.0 (map first each)) :unread (reduce + 0 (map second each)))))
        states))

(defn- in-all
  "How surprising all was by a way to explain it, with what it takes to say which senses are the
  agent's own, which rules there are, which places have to do with each other, what the visits were that are
  over, and what places show."
  ^double [{:keys [told looks apart] :as state}] (+ (in-hindsight state) (double told) (double apart) (double (:cost looks 0.0))))

(defn- each-once "Some states that explain what was sensed, the likeliest first, those that say the same but once." [states]
  (sort-by (juxt in-all (comp count :ties) :ties (comp vec sort :filed)) (told-apart (map (partial apply min-key in-all) (vals (group-by (juxt like taken) states))))))

(defn- spoken-against
  "The states with what they do not take a visit for any more as what came later spoke against it:
  that is what those did that are `dead`, [[like taken] ..], unless another one still does."
  [states dead moment]
  (reduce (fn [states [[its-own ties] taken]]
            (let [dead {:its-own its-own :ties ties :shares (mapv vector taken)} visits (map #(parted % dead) states)
                  still? (fn [visit] (some (fn [[state apart]] (and (= (like state) (like dead)) (or (nil? apart) (< (long visit) (long apart))))) (map vector states visits)))]
              (map (fn [state visit] (if (or (nil? visit) (still? visit)) state (assoc-in state [:gone visit (taken visit)] moment))) states visits)))
          states dead))

(defn- relived
  "Goes through all once more with what is known of how signals lead on and what they do
  elsewhere, and by the `rivals` that say something else of that, [[says as] ..]. Those dearer than `most` tell how `:dear` they are."
  [{:keys [held rulesets told] :as state} most rivals]
  (let [price (to-say state held)]
    (map (fn [[said]] (let [now (assoc (lived (merge state said) rulesets true (when most (- (double most) price))) :held held)] (if (all-of state now) (assoc now :told (+ (double told) price (tie-price now))) (assoc now :dear (+ price (at-this-rate state now)))))) (cons [(says state)] rivals))))

(defn- as-read
  "What the best guess makes of each moment, as `proposals/tied` asks for it. A signal that
  leads the agent to a place should have led it where a step does, if that is known and it does not
  stay where it was. Nobody saw what those did that led it into the dark, or that were given there."
  [{:keys [log best] :as state}]
  (let [at (mapv #(at-moment state best %) (range (count log))) known (set at)]
    (mapv (fn [moment [signal _ seen] place]
            (let [signal (when (and signal place (at (dec (long moment)))) signal) before (when signal (dec (long moment))) signal (when signal (topology/called (peek (piece-at state best before)) signal)) [id own :as was] (when before (at before))
                  to (when signal [id (topology/leads (as-shown (assoc state :known (partial known-at state)) best id {own (some-> (second (senses/as-view state (nth (log before) 2))) hash-set)}) own signal)])]
              (cond-> (zipmap [:signal :at :shows :had] (list* signal place (rest (senses/as-view state seen)))) (and signal (known to) (not= place was) (not= place to)) (assoc :due to))))
          (range) log at)))

(defn- so-many-guesses "How many guesses a way to explain it gets that is so many nats dearer than the best one: as many as it is likely, and at least those that are `:enough`. If all `:ways` are followed each gets all." [{:keys [most enough ways]} behind]
  (let [most (double most)] (long (if (= :all ways) most (max (min most (double enough)) (Math/ceil (* most (min 1.0 (Math/exp (- (double behind)))))))))))

(defn- by-saying
  "All gone through again with the same rules, by so many `guesses`, if this is `said` of it (`says`).
  It begins with what was known in the `memory`. None if it is dearer than `limit`."
  [{:keys [told held rulesets] :as state} memory said guesses & [limit]]
  (some-> (all-of state (lived (merge state said {:memory memory :most guesses}) rulesets true limit)) (as-> now (assoc now :held held :told (+ (- (double told) (tie-price state)) (tie-price now))))))

(defn- roughly
  "The same with no more guesses than are `:enough`. With too few of them the right one is lost early, and
  then all that was sensed seems to be dear, whatever explains it. So it is asked with twice as many as
  long as that is more than a nat dearer than it is."
  [{:keys [most] :as state} memory]
  (loop [guesses (min few (long most))]
    (let [now (by-saying state memory (says state) guesses)] (if (or (= guesses (long most)) (< (- (in-all now) (in-all state)) 1.0)) (assoc now :enough guesses) (recur (min (* 2 guesses) (long most)))))))

(def ^:private as "What a state says of the senses and the ties, and what it takes the visits for: no two that say the same are asked." (juxt like taken))

(defn- with-found
  "The states found by more guesses, and those found before by fewer that say something else, but what is
  `dead` by more, [[like taken] ..]. A visit may turn out to be something else by more of them, and if that is
  dearer it is no reason to forget what it was."
  [states before & [dead]] (into (vec states) (remove (comp (into (set dead) (map as) states) as)) before))

(defn- at-most "The first of some, all if that is `:all`, and the others." [n some] (if (= :all n) [some []] (split-at n some)))

(defn- sight "How much dearer than the best one another way to explain it may be, if so many are followed." ^double [ways] (if (= :all ways) ##Inf (double far)))

(defn- next-to
  "What is asked for next to a way to explain it, [[says as] ..], but what was `asked?`, and how many
  more there are. Those are the few ties that seem to save most (`proposals/tied`), next to what
  is held, and instead of any of it, as that may only be what goes along with it, and what is held
  without any of it, as it may not pay any more. And it is what else a visit may have been: first
  what is likely and was not asked yet, and then what was found not to be the longest ago."
  [{:keys [its-own ties shares gone asked] :as state} asked?]
  (let [n (:ties asked) [some others] (at-most n (proposals/tied (as-read state) ties)) without (when (not= 0 n) (map (fn [tie] (filterv #(not= tie %) ties)) ties)) said (says state) taken (taken state)
        else (for [[_ _ visit reading] (sort (for [[visit [is may-be]] (map vector (range) shares) [reading nats] (dissoc may-be is)] [(get-in gone [visit reading] -1) nats visit reading])) :let [[is may-be] (shares visit)]] [(-> said (assoc-in [:filed visit] reading) (assoc-in [:against visit] (select-keys may-be [is])) (update-in [:gone visit] dissoc reading)) [[its-own ties] (assoc taken visit reading)]])
        new (partial remove (comp asked? peek))]
    [(concat (new (for [ties (concat without (for [tie some ties (cons ties without)] (vec (sort (conj ties tie)))))] [(assoc said :ties ties) [[its-own ties] taken]])) (first (at-most (:readings asked) (new else)))) {:ties (count others)}]))

(defn- tied
  "The state by each way to say which places have to do with each other, and what the visits were
  that are over, that was asked, the likeliest first. That is what is `next-to` it, and the
  `rivals`, which were followed until now. It goes on from the best one as long as there is a
  better one, and how many were not asked for is told. Each is asked `roughly` to begin with, and then
  by as many guesses as it is likely. All begin with what was known in the `memory` that the state
  itself began with, so none is cheaper only for what was learned since."
  [{:keys [log ways] :as state} memory rivals]
  (let [[more others] (next-to state #{(as state)})]
    (if (and (empty? rivals) (empty? more)) [(update state :left-out merge others)]
        (let [{:keys [enough] :as rough} (roughly state memory) behind (sight ways)
              try-out (fn [[[best :as found] asked dead :as all] [said is]]
                        (if (contains? asked is) all
                            (if-let [now (by-saying state memory said enough (+ (in-hindsight best) (tie-price best) behind))] [(each-once (cons now found)) (conj asked is (as now)) dead] [found (conj asked is) (conj dead is)])))
              [[best :as found] dead others] (loop [[[best] :as all] (reduce try-out [[rough] #{(as rough)} []] rivals) more more others others]
                                               (let [[[now :as found] asked dead :as all] (reduce try-out all more)]
                                                 (if (= (as best) (as now)) [found dead others] (let [[more others] (next-to now asked)] (recur all more others)))))
              ;; roughly asked they are compared with each other
              for-good (fn [rough] (let [guesses (long (so-many-guesses (assoc state :enough enough) (- (in-all rough) (in-all best))))] (cond (= (as rough) (as state)) [state] (<= guesses (long enough)) [rough] :else (with-found [(by-saying state memory (says rough) guesses)] [rough]))))
              ;; two whose ties turn out to say the same are one, unless they read a visit in another way
              once (mapcat (fn [same] (let [{:keys [ties]} (first (sort-by in-all same))] (filter #(= ties (:ties %)) same))) (vals (group-by #(proposals/named (as-read %) (:ties %)) (mapcat for-good found))))]
          (map #(-> % (assoc :enough enough) (update :left-out merge others)) (spoken-against (each-once once) dead (dec (count log))))))))

(defn- with-rules
  "What is held so far, [nats state], or all gone through with `some` rules if that costs less.
  What it takes to say one that is `new` is paid by all that was sensed. Those that no frame has
  are not paid for, so all is gone through without them, unless that is what is held. As long as
  all is too dear, [nats nil gone], it is the least dear of that, and how `:dear`."
  [{:keys [log told] :as state} [most {was :held :as found} gone :as best] some new]
  (let [now (lived state (into [links-only] some) true (when most (- (double most) (to-say state (if new [new] []))))) some-have (filterv (comp (in-use now) :shape) some) shapes (partial map :shape)
        too-dear (fn [nats] (if (or found (<= (double (:dear gone ##Inf)) (double nats))) best [most nil (assoc now :held some :dear nats)]))]
    (cond (< (count (:log now)) (count log)) (too-dear (+ (to-say state some) (at-this-rate state now)))
          (= (shapes some) (shapes some-have)) (let [say (+ (double (to-say state some-have)) (tie-price now)) nats (+ (in-hindsight now) say)] (if (or (nil? most) (< nats (- (double most) 1.0e-9))) [nats (assoc now :held some-have :told (+ (double told) say))] (too-dear nats)))
          (and was (= (shapes was) (shapes some-have))) best
          :else (recur state best some-have nil))))

(defn- in-the-light "What was seen, [[signal look nats] ..], without what was not. A signal that was given in the dark led from nowhere that is known." [log]
  (first (reduce (fn [[seen dark?] [signal look nats]] (if look [(conj seen [(when-not dark? signal) look nats]) false] [seen true])) [[] false] log)))

(defn- as-walked
  "What was gone through as `proposals/proposed` asks for it, [walk guesses]: each signal that led somewhere, [signal
  look nats] (`in-the-light`), and where the agent was then by the few likeliest guesses, as far as each is likely, [[share [place ..]] ..]."
  [{:keys [log guesses] :as state}]
  (let [all (mapv (fn [[signal _ shown _ nats]] [signal (second (senses/as-view state shown)) nats]) log) moments (filterv #(second (all %)) (range (count all))) likely (take few (sort-by :cost guesses))]
    [(in-the-light all) (mapv (fn [share guess] [share (mapv #(at-moment state guess %) moments)]) (fe/belief (map (comp - :cost) likely)) likely)]))

(defn- searched
  "Goes through all once more, with rules that may hold known from the start, and each
  frame has them or not. What they take to say is paid once, so all that was sensed has
  to make up for it. One set comes after the other, as long as that helps, and what does not
  pay any more is dropped. With these it is asked which places have to do with each other, by
  the `rivals` as well (`tied`). What is dearer than `most` by the rules that were known may have
  others, as what those were known by is another way to explain it. If all that is too dear
  the least of it is told, and how `:dear`."
  [{:keys [log held asked] :as state} most rivals]
  (let [all (count log) n (count (distinct (keep first log))) better (partial with-rules state)
        ;; a frame has them as well if they save less there than was paid for them. So may one thing that is said of them, and the others pay
        as-held? (zero? (long (:rules asked)))
        less (fn [best] (reduce (fn [[_ {:keys [held]} :as best] [shape instead]] (better best (into (filterv #(not= shape (:shape %)) held) instead) nil)) best
                                (for [{:keys [shape] :as known} (when-not as-held? (:held (second best))) instead (cons [] (map vector (proposals/with-less known)))] [shape instead])))
        needed (fn [best] (let [now (less best)] (if (identical? now best) best (recur now))))
        [_ now :as start] (better (when most [most]) held nil)]
    (loop [[_ now gone :as best] (needed (if (or now as-held? (empty? held)) start (better start [] nil)))]
      (let [{:keys [held log dear] :as seen} (or now gone) enough? (fn [{:keys [gain]}] (or now (< (- (double dear) (* (double gain) (/ (double all) (count log)))) (double most))))
            may-hold (when (seq log) (let [[walk guesses] (as-walked seen)] (proposals/proposed walk n held guesses (senses/how-many seen)))) [found others] (split-at (:rules asked) may-hold)
            ;; they may be the rules of one more frame, or what a frame has and more
            [_ better-one least :as next] (reduce (fn [best [others new]] (better best (conj others new) new)) best (for [new (map :rules (filter enough? found)) others (distinct [(filterv #(not (topology/may-replace? new %)) held) held])] [others new]))]
        (cond (nil? better-one) [least]
              (identical? next best) (tied (assoc-in now [:left-out :rules] (+ (count others) (long (:left-out (meta may-hold) 0)))) (:memory state) rivals)
              :else (recur (needed next)))))))

;; ------------------------------------------------------ the ways to explain it all

;; What was sensed may be explained in more than one way. They differ in which senses tell of the
;; agent itself, in which places have to do with each other, and in what a visit was that is over. Nobody
;; says which is right, so each goes on for itself, and counts all that is sensed once.

(defn- by-each "The state by each way to explain what was sensed." [{:keys [others] :as state}] (cons (assoc state :others []) others))
(defn- in-each "The state with something that is the same by each way to explain it." [state known] (let [with #(merge % known)] (update (with state) :others (partial mapv with))))

(defn- among
  "The likeliest of some states that explain what was sensed in other ways. The `:others` that are
  not far less likely are kept: the best one of each kind, and those many more `:ways` to take the
  visits that are over. What is known of the rest is what they were `:given-up` for, and what a visit
  was not, `:gone`. So it is of what was `broken-off`, [[like taken] ..]. The share of what there is no
  room for has the likeliest one that parted from it."
  [states & [broken-off]]
  (let [[{:keys [given-up log ways] :as best} :as states] (each-once states) moment (dec (count log)) behind (fn [state] (- (in-all state) (in-all best)))
        [near dead] (split-with #(< (double (behind %)) (sight ways)) states) best-of (fn [states] (update-vals (group-by like states) first)) firsts (best-of near) first? #(= (as %) (as (firsts (like %)))) more (into #{} (map as) (first (at-most ways (remove first? near))))
        kept (filter #(or (first? %) (contains? more (as %))) near) [best & others] (sort-by in-all (told-apart (spoken-against kept (concat (map as dead) broken-off) moment)))]
    (in-each (assoc best :others (mapv #(assoc % :others []) others)) {:given-up (into (reduce dissoc given-up (keys firsts)) (map (fn [[like state]] [like [(behind state) moment]])) (reduce dissoc (best-of dead) (keys firsts)))})))

(defn- ways-asked
  "What is known of each way to explain what was sensed that was asked: how much dearer it was than
  the best one, and at which moment, {way [nats moment]}. Of those that are not followed any more
  only which senses are the agent's own and which ties there are is told (`like`)."
  [{:keys [given-up log] :as state}]
  (let [ways (by-each state) nats (map in-all ways) least (double (reduce min nats)) moment (dec (count log))] (into given-up (map (fn [state nats] [(way state) [(- (double nats) least) moment]]) ways nats))))

(defn- views-asked
  "What is known of each way to take the senses for the agent's own, by all ways to explain what was
  sensed that were `asked` (`ways-asked`) and take them so: {own [nats moment]}."
  [asked]
  (update-vals (group-by ffirst asked) (fn [all] (let [all (map val all)] [(- (double (fe/log-sum-exp (map (comp - first) all)))) (reduce max (map second all))]))))

(defn- as-own
  "The state to who takes the senses of a view for the agent's own (`senses/views`): what each
  moment shows then, and nothing gone through yet."
  [{:keys [log] :as state} [told own]]
  (reduce (fn [state [_ _ seen]] (first (senses/as-view state seen))) (assoc state :its-own own :told told :looks nil) (remove unsensed? log)))

(defn- seen-as
  "The log with what else was seen each time that something was sensed, [{sense look} ..], and
  nothing told of what it cost."
  [log seen]
  (first (reduce (fn [[log [looks & more :as seen]] [signal sensed was brought :as entry]] (if (unsensed? entry) [(conj log [signal {} {} brought]) seen] [(conj log [signal sensed (merge was looks) brought]) more])) [[] seen] log)))

(defn- said-of "The state with its rules that hold with some looks only said of others, that `f` makes out of these." [{:keys [held rulesets] :as state} f]
  (if-not (some topology/guarded? (concat held rulesets)) state
          (let [say (partial mapv #(proposals/with-looks % f))] (assoc state :held (say held) :rulesets (say rulesets)))))

(defn- looks-then "The look that the place showed at each moment, nil where nothing was sensed." [{:keys [log] :as state}] (mapv #(second (senses/as-view state (nth % 2))) log))

(defn- by-moments
  "The state with its rules said of when it was shown what they ask for, #{moment ..}, and not of which looks that is. Another view of the
  senses has other looks, and so they are called otherwise once all is reconsidered."
  [state]
  (let [then (delay (looks-then state))] (said-of state (fn [looks] (into #{} (filter #(contains? looks (@then %))) (range (count @then)))))))

(defn- by-looks "The state with such rules said of those looks again that were mostly shown at these moments (`by-moments`)." [state]
  (let [when-shown (delay (dissoc (group-by (looks-then state) (range (count (:log state)))) nil))]
    (said-of state (fn [moments] (into #{} (keep (fn [[look all]] (when (< (count all) (* 2 (count (filter moments all)))) look))) @when-shown)))))

(defn- by-ways
  "Goes through all once more by each way to explain what was sensed, also by some that take
  something else for the agent's own and were given up, or were never asked for (`senses/views`).
  `through` does that for a state and its `rivals`, that only differ in which places have to do with
  each other, and gives those that are not dearer than so much, or how `:dear` they are. Of a view that
  has none that is not, only that is known from then on. What is taken for the agent's own
  by now is gone through for good. All else is asked `roughly` to begin with, and then by as many
  guesses as it is likely. How many views were not asked is told. What rules the state and the `:others`
  hold is said `by-moments`."
  [{:keys [its-own hints memory ways asked log] :as state} through]
  (let [views (senses/views hints (views-asked (ways-asked state)) (into #{} (map :its-own) (by-each state)) (:views asked)) [view & others] (sort-by #(not= its-own (second %)) views) best-of (fn [states] (first (sort-by in-all states)))
        ;; what is followed, told by the first moments that are known now
        followed (group-by first (for [{:keys [its-own ties most] :as state} (sort-by in-all (by-each state)) :let [ties (proposals/named (as-read state) ties)]] [its-own [(assoc (says state) :ties ties) [[its-own ties] (taken state)]] (select-keys state [:held :rulesets]) most]))
        by (fn [state [_ own :as view] some limit]
             (let [now (followed own) known (into {} (map (fn [[_ [_ is] by]] [is by])) (reverse now)) as-likely (into {} (map (fn [[_ [_ is] _ most]] [is most])) now) {:keys [told looks asked enough most] :as state} (as-own state view)
                   all (or (seq (distinct (concat some (map second now)))) [[(says state) (as state)]]) best-ones (set (map first (vals (group-by (comp first peek) all))))
                   limit (when limit (- (double limit) (double told) (double (:cost looks 0.0))))
                   on (fn [state [[said is] & rivals] limit] (through (by-looks (merge state (known is) said)) limit rivals))
                   found (on state (filter best-ones all) limit) best (when-let [found (seq (remove :dear found))] (reduce min (map in-all found)))
                   ;; those that read a visit in another way look for rules of their own, by as many guesses as they are likely by now
                   found (into (vec found) (mapcat (fn [[_ is :as one]] (on (assoc state :most (min (long most) (long (as-likely is enough))) :asked (assoc asked :ties 0 :readings 0)) [one] (or limit (when best (- (+ (double best) (sight ways)) (double told) (double (:cost looks 0.0)))))))) (remove best-ones all)) {states false dear true} (group-by (comp some? :dear) found)]
               [states (when (empty? states) (into {} (map (fn [state] [(like state) [(+ (sight ways) (max 0.0 (- (double (:dear state)) (double limit)))) (dec (count log))]])) dear)) (map as dear)]))
        [found _ off] (by state view nil nil)
        [found given-up off] (if (empty? others) [found {} off]
                                 (let [{:keys [enough] :as rough} (roughly (best-of found) memory)
                                       held-by (comp :held by-moments)
                                       [best tried given-up off] (reduce (fn [[best tried given-up off] view]
                                                                           (let [[states dear more] (by (merge state (says best) {:most enough :enough enough :held (held-by best)}) view nil (+ (in-all best) (sight ways)))]
                                                                             [(best-of (cons best states)) (conj tried [view states]) (into given-up dear) (into off more)]))
                                                                         [rough [] {} (vec off)] others)
                                       for-good (map (fn [[view states]]
                                                       (let [likely (best-of states) guesses (when likely (so-many-guesses (assoc state :enough enough) (- (in-all likely) (in-all best))))]
                                                         (if (< (long enough) (long (or guesses 0))) (let [[found given-up off] (by (assoc state :most guesses :held (held-by likely)) view (map (juxt says as) (sort-by in-all states)) nil)] [(with-found found states off) given-up off]) [states]))) tried)]
                                   [(into found (mapcat first) for-good) given-up (into off (mapcat #(nth % 2 nil)) for-good)]))
        now (among found off) told #(assoc-in % [:left-out :views] (- (long (senses/ways-to-take (count hints))) (count views)))]
    (-> now (in-each {:given-up (into (:given-up now) given-up)}) told (update :others (partial mapv told)))))

(defn- again
  "Goes through all once more when there is twice as much: what was taken for one look may be
  two, and what leads back may show by now (`searched`). So may what is the agent's own."
  [{:keys [senses log] :as state}]
  (let [state (update (by-moments state) :others (partial mapv by-moments)) those (filterv (complement unsensed?) log) [senses seen] (senses/reconsider senses (mapv second those) (mapv #(nth % 2) those))]
    (cond-> (assoc state :senses senses :log (seen-as log seen) :next-fit (* 2 (count log))) (seq those) (by-ways searched)))) ; nothing to go through if nobody ever sensed anything

(defn- with-senses
  "The state with what comes by some senses for the first time. Those that `shows` tells are
  likely to tell of the place, and those of the `agent` of it, but that is only what is
  believed to begin with. Nothing came by them until now, and by that all is gone through once
  more. It is no reason to look for other rules."
  [{:keys [hints log asked] :as state} shows agent]
  (let [new (remove hints (concat (keys shows) (keys agent))) hints (into hints (map (fn [sense] [sense (if (contains? agent sense) 0.9 0.1)])) new)]
    (cond (empty? new) state
          (every? unsensed? log) (let [views (senses/views hints {} #{} (:views asked)) left-out {:views (- (long (senses/ways-to-take (count hints))) (count views))} [mine & others] (map (fn [[told own]] (assoc state :hints hints :its-own own :told told :left-out left-out)) views)] (assoc mine :others (vec others)))
          :else (let [none (zipmap new (repeat [])) [senses seen] (reduce (fn [[senses seen] _] (let [[senses look] (senses/learn (merge (zipmap new (repeat looks/nothing)) senses) none)] [senses (conj seen look)])) [{} []] (remove unsensed? log))]
                  (by-ways (-> (by-moments state) (update :others (partial mapv by-moments)) (assoc :hints hints) (update :senses merge senses) (update :log seen-as seen)) relived)))))

(defn- how-likely
  "How likely each way to explain what was sensed is, {way p}. One that is not followed any more is
  as likely as it was when it was asked last. If some ways to take the senses for the agent's own
  never were (`senses/never-asked`) nil has how likely it is any of them."
  [{:keys [hints] :as state}]
  (let [asked (ways-asked state) [open] (senses/never-asked hints (views-asked asked)) nats (cond-> (update-vals asked first) open (assoc nil open))] (zipmap (keys nats) (fe/belief (map - (vals nats))))))

(defn- if-never-asked "How likely each sense tells of the agent itself, if that is in a way that was never asked for, {sense p}." [{:keys [hints] :as state}] (second (senses/never-asked hints (views-asked (ways-asked state)))))

(defn carried
  "How likely each of the senses tells of the agent itself and not of the place where it is. That
  also has what was never asked for (`explanations`)."
  [{:keys [senses] :as state}]
  (let [likely (how-likely state) else (if-never-asked state)]
    (into {} (map (fn [sense] [sense (reduce-kv (fn [sum [own :as way] p] (+ (double sum) (* (double p) (double (cond (nil? way) (else sense) (own sense) 1.0 :else 0.0))))) 0.0 likely)])) (keys senses))))

(defn- as-may-have-been
  "Each of some ways to explain it once the visit is over, filed, and as many more as are followed by
  what else that may have been, the likeliest first: [[way filed] ..]."
  [[{:keys [ways visit]} :as states]]
  (let [least (double (reduce min (map in-all states))) over (mapv doubted states) filed (mapv as-filed over) may-be #(get-in filed [% :shares visit 1])
        else (for [[k state] (map vector (range) states) [reading nats] (dissoc (may-be k) (get-in filed [k :shares visit 0])) :let [nats (+ (in-all state) (double nats))] :when (< (- nats least) (sight ways))] [nats k reading])
        more (group-by second (first (at-most ways (sort-by first else))))]
    (vec (for [[k state] (map vector (range) states) :let [others (map peek (more k)) is (get-in filed [k :shares visit 0]) all (cons is others)] reading all
               :let [now (if (= reading is) (filed k) (as-filed (assoc-in (over k) [:filed visit] reading)))]]
           [state (put-away (cond-> now (seq others) (assoc-in [:against visit] (select-keys (may-be k) (remove #{reading} all)))))]))))

(defn- gone-back
  "What a step goes on from, and all as it is to be again once the visit is over if nothing is learned
  from that, nil if it is: [state kept]. A visit that was not learned from its beginning is not learned to its
  end either, as nobody could tell how it came to be there."
  [{:keys [kept] :as state} signal learn?]
  (let [state (if signal state (or kept state)) kept (when (or (not learn?) (and signal kept)) (or (:kept state) state))] [(assoc state :kept nil) kept]))

(defn- refused "Why something can not be learned from, nil if it can." [{:keys [signal shows agent outcome] :as transition}]
  (cond (some seq (vals (dissoc transition :signal :shows :agent :outcome))) "Only {:signal s :shows {sense sensed} :agent {sense sensed} :outcome {what value}} can be learned from"
        (some (set (keys shows)) (keys agent)) "A sense tells of the agent or of the place, and not of both at once"
        (and (nil? signal) (seq outcome)) "What came of a signal needs that signal"))

(defn- guards-left-out "On how many more senses together it may depend what comes of a signal than are asked for, those of the agent and other places." [{:keys [its-own ties] :as state}]
  (let [n (+ (count its-own) (count (filter #(= :asks (first %)) ties)))] (- n (long (place/guards-at-most state n)))))

(declare with-cells)

(defn observe-transition
  "Learns from what was sensed after a signal, {:signal s :shows {sense sensed} :agent {sense
  sensed} :outcome {what value}}. Without a signal the agent finds itself somewhere. What is told of
  the `:agent` is what comes by senses that are likely to tell of it. Whether they do is learned
  (`carried`). The `:outcome` is all that the signal brought besides, for each such thing any value.
  That is learned where the signal was given, and if there is nothing to tell of something nothing
  is told by that.

  A sense that tells nothing, that is nil or not named, is missing, and nothing is learned of it. That
  there is nothing is something else, []. If all that tell of places are missing the agent is in the dark:
  it goes on as signals lead there, and that surprises nobody. No row tells of what it did unseen. A visit
  may end like that, and begin like that as well, and as long as nothing was seen of it nothing is known.

  Nothing else learns. Gives the next `:state`, the `:log-likelihood` of what came, by all that
  was known until then, and what is kept of it as `:evidence`: at which `:moment` which looks
  it had. What else comes with it is not left out silently.

  A `budget` may say how many `:guesses` are kept, and by how many more `:ways` than the best one of
  each kind it is followed what the visits were that are over. How many are `:asked` for at a time whenever
  all is gone through again is said for each: of the `:rules` that may hold, of the `:ties` between places that
  may have to do with each other, of other `:readings` of visits that are over, and of the `:views`, which
  senses are the agent's own. On how many senses together what comes of a signal may depend is asked as `:guards`, and that
  is for the state to say, as all is told by it. `:all` is no limit, and if all `:ways` are followed none is ever given up. How many of each were `:left-out` is told, and if
  there were none all were asked, `:all-asked?`. That only tells of what seemed to save something. It
  does not say that nothing else can explain what was sensed.

  If the budget says not to `:learn?` the visit is only followed. It is known as well as ever where the
  agent is and what comes next, but nothing is looked for, there is no `:evidence`, and once the visit is over
  all is as it was before it. What moments of it are the names of is nothing then."
  [{:keys [most asked ways] :as state} {:keys [signal shows agent outcome] :as transition} budget]
  (when-let [why (refused transition)] (throw (ex-info why {:transition transition})))
  (let [[state kept] (gone-back state signal (:learn? budget true)) told (fn [sensed] (into {} (filter (comp some? val)) sensed)) shows (told shows) agent (told agent) sensed (merge shows agent) state (with-senses (in-each (dissoc state :thought) {:asked (merge asked (:asked budget)) :ways (:ways budget ways)}) shows agent)
        [senses seen] (if (empty? sensed) [(:senses state) {}] (senses/learn (:senses state) sensed)) [outcomes brought] (senses/numbered (:outcomes state) outcome)
        ;; a way to explain it has as many guesses as it is likely
        before (let [best (in-all state)] (mapv (fn [state] (assoc state :most (so-many-guesses (assoc state :most (:guesses budget most)) (- (in-all state) best)))) (by-each state)))
        on (if (or signal (nil? (:best state))) (mapv #(vector % %) before) (as-may-have-been before))
        after (told-apart (mapv (fn [[_ state]] (logged (senses/just-learned state senses outcomes) [signal sensed seen brought])) on))
        nats (mapv (fn [[was] {:keys [log looks apart]}] (+ (double (peek (peek log))) (- (double (:cost looks 0.0)) (double (:cost (:looks was) 0.0))) (- (double apart) (double (:apart was))))) on after)
        now (among (if (or kept (< (count (:log (first after))) (long (:next-fit state)))) (map reconsidered after) (by-each (again (assoc (among after) :most (:guesses budget most))))))
        left-out (assoc (:left-out now) :readings (reduce + (map :unread (by-each now)))) deeper (reduce max 0 (map guards-left-out (by-each now))) left-out (cond-> (dissoc left-out :guards) (pos? (long deeper)) (assoc :guards deeper)) now (in-each now {:most most :asked asked :ways ways}) of (fn [some] (not-empty (select-keys seen (keys some))))]
    {:state (assoc (with-cells state now) :kept kept) :left-out left-out :all-asked? (every? zero? (vals left-out))
     :log-likelihood (if (next nats) (let [all (double (fe/log-sum-exp (map (comp - in-all) before))) likely (zipmap (map way before) (map #(- (- (double (in-all %))) all) before))] (double (fe/log-sum-exp (map (fn [[was] nats] (- (double (likely (way was))) (double nats))) on nats)))) (- (double (first nats))))
     :evidence (when-not kept (cond-> {:moment (dec (count (:log now))) :signal signal :shows (or (of shows) {})} (of agent) (assoc :agent (of agent)) (seq outcome) (assoc :outcome outcome)))}))

(defn observe
  "`signal` led to `sensed`. Without a signal the agent finds itself somewhere."
  [state signal sensed]
  (:state (observe-transition state {:signal signal :shows {:look sensed}} {})))

;; ------------------------------------------------------------ what places are called

;; A place is called by its frame and a number that it keeps (`topology/no-cells`), and a frame by
;; the oldest number in it. Which place a number is of is read off what is filed and goes with all
;; that is found out later: what turns out to be one place has the older of two names, and by the
;; other one, or by any moment there, it is found as well. Where the agent never was, a place is
;; called by a number and the way from there, [number signals]. That is no name, only what is asked for.

(defn- led-by "Where signals lead from a place by what a guess knows places to show, nil if the rules do not lead there any more." [state guess [frame at] way]
  (when-let [to (when frame (topology/along (as-shown state guess frame) at way))] [frame to]))

(defn- place-of "The place that a number is of by a guess, nil if it is not known any more." [{:keys [cells] :as state} guess id]
  (if-let [[from way] (get-in cells [:ways id])] (led-by state guess (place-of state guess from) way) (at-moment state guess id)))

(defn- numbers
  "What all frames and places are called, {[frame] number [frame place] number}, as a function of which guess
  that is by, nil for none."
  [{:keys [cells guesses] :as state}]
  (memoize (fn [k] (let [guess (when k (nth guesses k)) {:keys [cell->key key->cell]} (topology/corresponding cells (partial place-of state guess))]
                     (reduce (fn [called id] (let [frame (some-> (cell->key id) (subvec 0 1))] (cond-> called (and frame (not (called frame))) (assoc frame id)))) key->cell (topology/all-ids cells))))))

(defn- name-of
  "What a place is called, `first-at` telling all numbers there are. `reached` is a
  way there, if the rules tell of none from where the frame began."
  [state guess first-at [frame at :as place] reached]
  (let [began (first-at [frame])]
    [began (or (first-at place) (if-let [way (when began (topology/way-from (rules-of state frame) (peek (place-of state guess began)) at))] [began way] reached))]))

(defn- named "The place that has a name, as a moment or as `name-of` gives it, nil if it is not known any more." [state guess name]
  (let [cell (if (vector? name) (peek name) name)]
    (cond (vector? cell) (let [[from way] cell] (led-by state guess (place-of state guess from) way))
          (vector? name) (place-of state guess cell)
          :else (at-moment state guess name))))

(defn- name-now "What a place that has a name (`named`) is called by a guess, `first-at` telling all numbers there are." [state guess first-at name]
  (when-let [place (named state guess name)] (name-of state guess first-at place (when (vector? name) (peek name)))))

;; ------------------------------------------------------- what signals do, as rules


(defn- as-reached
  "What all is called (`numbers`), and the way to where the agent is in the dark, if that has no number: from one that has.
  What goes by a look is told by what it did there, as that place may show something else later on."
  [{:keys [guesses trail] :as state} first-at]
  (memoize (fn [k]
             (let [known (first-at k) {:keys [frame at] :as guess} (when k (nth guesses k)) rules (when guess (as-shown state guess frame))]
               (if (or (nil? guess) (known [frame at]) (not (known [frame]))) known
                   (let [on (fn [ways [signal]] (merge (into {} (for [[at [moment way]] ways :let [signal (topology/called (lies guess) signal) to (topology/leads rules at signal)] :when (vector? to)] [to [moment (into way (or (when (topology/guarded? rules) (topology/way-from rules at to)) [signal]))]])) ways))
                         ways (reduce on (into {} (for [at (met state guess frame) :let [moment (known [frame at])] :when moment] [at [moment []]])) (take-last (count (take-while nil? (rseq (:way guess)))) trail))]
                     (assoc known [frame at] (peek (name-of state guess known [frame at] (ways at))))))))))

(defn- uncalled
  "The numbers there are and those that are missing for where a guess has the agent now, or for all places where it
  has it at any time, of a state that is told as `asking`."
  [{:keys [guesses moments log] :as state} k all? cells]
  (let [now (dec (count log)) state (assoc state :cells cells) {:keys [frame at] :as guess} (when k (nth guesses k)) dark? (and guess (in-the-dark? guess)) place [frame at]
        been? (fn [place] (some #(= place (at-moment state guess %)) (range (count moments) now)))]
    (cond all? (let [cells (first (reduce (fn [[cells called :as so-far] moment] (let [place (at-moment state guess moment)] (if (or (nil? place) (called place)) so-far [(topology/new-cell cells moment) (assoc called place moment)]))) [cells ((numbers state) k)] (range (inc now))))]
                 (if dark? (recur state k false cells) cells))
          (or (nil? guess) (some #{now} (if dark? [] (topology/all-ids cells)))) cells
          ;; what is filed has its numbers, and what was there before in this visit
          (or (known-at state place) (been? place) (some #(= place (place-of state guess %)) (keys (:ways cells)))) cells
          dark? (let [way (get ((as-reached state (numbers state)) k) place)] (cond-> cells (vector? way) (topology/new-cell nil way)))
          :else (topology/new-cell cells now))))

(defn- guess-at "A guess of a state by its number, nil if there is none." [{:keys [guesses]} k] (when k (nth guesses k)))

(defn- likely-each
  "How likely each guess of each of the `states` is, for `each`, [[state k] ..], nil where there is no guess."
  [states each]
  (let [likely (memoize (fn [{:keys [guesses]}] (fe/belief (map (comp - :cost) guesses)))) of-each (zipmap (map way states) (fe/belief (map (comp - in-all) states)))]
    (mapv (fn [[state k]] (when k (* (double (of-each (way state))) (double (nth (likely state) k))))) each)))

(defn- found-again
  "The numbers as they are once the agent sees where it is, `seen` being [[state guess place how-likely] ..]: where it only was in the
  dark is found by this `moment` from then on, if it is more likely than not that it is there. What is learned now is learned by
  that name, so it means this place whatever is found out later of the way there."
  [cells seen moment]
  (let [in-the-dark (for [[id [_ way]] (:ways cells) :when (seq way)] id)
        there? (fn [cells id] (< 0.5 (double (reduce + 0.0 (for [[state guess place p] seen :when (= place (place-of (assoc state :cells cells) guess id))] p)))))]
    (if (or (empty? in-the-dark) (empty? seen)) cells
        (reduce (fn [cells id] (cond-> cells (there? cells id) (assoc-in [:ways id] [moment []]))) cells in-the-dark))))

(defn- numbered
  "The numbers with one for wherever the agent may be by `each` way to explain it, [[state k] ..], or for all places of the states
  that are `anew?`. Those are loose at first."
  [cells each anew?]
  (let [given (count (:ids cells)) cells (reduce (fn [cells [state k]] (uncalled state k (anew? state) cells)) cells each)]
    (-> cells (update :loose into (subvec (:ids cells) given)) (update :ids subvec 0 given))))

(defn- likeliest-names
  "What the place is called where the agent is most likely, by all guesses that call it so, if `each` of them is so likely (`likely-each`)
  and calls the places as `called` says. There are several if they are as likely."
  [each likely called]
  (let [told (reduce (fn [told [[state k] p called]]
                       (let [{:keys [frame at] :as guess} (guess-at state k) name (when guess (called [frame at]))] (cond-> told name (update name (fnil + 0.0) p))))
                     {} (map vector each likely called))
        most (reduce max 0.0 (vals told))]
    (for [[name p] told :when (<= (- (double most) 1.0e-9) (double p))] name)))

(defn- called-for-good
  "The numbers with those `names` settled that were loose. No place that was `seen` is told by a way that something else made up, so
  that is called by this `moment`."
  [cells names seen moment]
  (reduce (fn [cells id]
            (cond (not (some #{id} (:loose cells))) cells
                  (and (neg? (long id)) (seq seen) (not (some #{moment} (topology/all-ids cells)))) (topology/new-cell cells moment)
                  :else (topology/settled-cell cells id)))
          cells (sort names)))

(defn- with-cells
  "The state with a number for each place where the agent may be, by any way to explain it, those first that have it that the
  agent saw something. If something was filed since it `was` so far, or a visit gone through again, all places are asked, as what
  was one may be two now. What the place is called where the agent is most likely may be learned by, so that number stays.
  Others go once none needs them."
  [was now]
  (let [moment (dec (count (:log now))) before (by-each was) states (mapv asking (by-each now))
        anew? (memoize (fn [{:keys [memory again]}] (not-any? #(and (identical? memory (:memory %)) (= again (:again %))) before)))
        dark? (fn [[state k]] (boolean (some-> (guess-at state k) in-the-dark?)))
        each (sort-by dark? (for [state states k (if (seq (:guesses state)) (range (count (:guesses state))) [nil])] [state k]))
        likely (likely-each states each) seen (for [[[state k] p] (map vector each likely) :let [guess (guess-at state k) place (at-moment state guess moment)] :when place] [state guess place p])
        cells (-> (:cells was) (found-again seen moment) (numbered each anew?))]
    (if (empty? (:loose cells)) (in-each now {:cells cells})
        (let [called (mapv (fn [[state k]] ((numbers (assoc state :cells cells)) k)) each)
              cells (called-for-good cells (likeliest-names each likely called) seen moment)]
          (in-each now {:cells (cond-> cells (some anew? states) (topology/without-cells (remove (into #{} (mapcat vals) called) (:loose cells))))})))))

(defn- up-to-now
  "The state with what other places show by now that nobody saw, each way that it may be being a
  guess (`by-now`), with what was seen there last, `:unseen`, and all that was `:seen` at all. How
  likely it is none of those that are asked is `:unsaid`. If the agent is in the dark each has what it `:shows` there."
  [{:keys [guesses most] :as state}]
  (let [here? (fn [{:keys [frame at] :as guess} place] (and (in-the-dark? guess) (= [frame at] place))) dark? (boolean (some in-the-dark? guesses))
        open (fn [{:keys [last supposed] :as guess}] (filter #(and (unseen? guess %) (not (here? guess %))) (distinct (concat (keys last) (keys supposed)))))
        seen-last (fn [guess place] (let [was (get-in guess [:last place])] (if (map? was) (:was was) was))) as-seen (fn [guess place look] (update guess :last #(if look (assoc % place look) (dissoc % place))))
        ;; where the agent only was in the dark there is nothing to tell if that shows what it is known to
        as-ever? (fn [guess place look] (let [{:keys [since] :as was} (get-in guess [:last place]) was (:was was)] (and (= [unseen-too] since) (= #{look} (if was #{was} @(:told (arrival state (as-seen guess place nil) place)))))))
        as (fn [guess place] (for [[then p] (likelier (by-now state guess place)) :let [was (seen-last guess place) look (first (get-in then [:supposed place])) then (-> then (update :cost - (Math/log (double p))) (update :supposed dissoc place))]]
                               (if (as-ever? guess place look) (as-seen then place was) (-> then (assoc-in [:unseen place] was) (as-seen place look) (cond-> (not= [unseen-too] (place/since (get-in guess [:last place]))) (update :reached (fnil conj #{}) place))))))
        shows (fn [{:keys [frame at supposed] :as guess}] (let [here [frame at]] (-> guess (assoc :shows (if-let [[look] (get supposed here)] {look 1.0} (shows-there state guess here))) (as-seen here (seen-last guess here)) (update :supposed dissoc here))))]
    (if-not (or dark? (some (comp seq open) guesses)) state
            (let [now (vec (take most (sort-by :cost (mapcat (fn [guess] (reduce (fn [ways place] (take most (sort-by :cost (mapcat #(as % place) ways)))) [(assoc guess :seen (select-keys guess [:rows :usual]))] (open guess))) guesses)))) state (assoc state :guesses (mapv #(cond-> % (in-the-dark? %) shows) now)) first-at (numbers state)]
              (assoc state :first-at first-at :unsaid (max 0.0 (- 1.0 (Math/exp (- (evidence guesses) (evidence now))))))))))

(defn- as-asked
  "The state by each way to explain what was sensed that is followed, {way state}, as it takes to
  ask what may be the case: what may have changed out of sight is weighed as of now (`up-to-now`)."
  [{:keys [thought] :as state}] (or thought (into {} (map (juxt way (comp up-to-now asking))) (by-each state))))

(defn in-thought
  "The state to think ahead from. All is told as without it. But what may have changed out of
  sight is weighed once, and not for each signal that is asked for, and that takes long. It is only
  good for that: once something is sensed (`observe-transition`) nothing is left of it."
  [state]
  (assoc state :thought (as-asked state)))

(defn- guess-of
  "What a `:reading` of the `place-belief` is by now: [state guess k], the state by its way to explain
  what was sensed, and which of the guesses there."
  [{:keys [log] :as state} [moment k by :as reading]]
  (let [asked (get (as-asked state) by) guess (get-in asked [:guesses k])]
    (when-not (and guess (= moment (dec (count log)))) (throw (ex-info "This reading is of another moment" {:reading reading :now (dec (count log))})))
    [asked guess k]))

(defn- by-likeliest "As `guess-of`, by the likeliest guess of the likeliest way to explain it." [{:keys [guesses] :as state}] [(asking state) (first guesses) (when (seq guesses) 0)])

(defn- place-by [[{:keys [first-at] :as state} guess k] name] (name-now state guess (first-at k) name))

(defn place-ref
  "What a place is called now, that is told by any moment there or by an earlier name:
  [frame place]. nil if it is not known any more. By another `reading` of the `place-belief` the
  agent may have been elsewhere at that moment, so it may be called something else there. Without one
  it is told by the likeliest."
  ([state name] (place-by (by-likeliest state) name))
  ([state reading name] (place-by (guess-of state reading) name)))

(defn cells
  "Which place each number is of now, `:cell->key` {number [frame at]}, the other way round `:key->cell`, and which are one with
  an older one, `:merged` {number older}, by a `reading` of the `place-belief` or by the likeliest. What is
  a key here is told by the rules and is another one once these are compiled again."
  ([state] (cells state nil))
  ([state reading] (let [[state guess] (if reading (guess-of state reading) (by-likeliest state))] (topology/corresponding (:cells state) (partial place-of state guess)))))

(defn own-senses "Which senses tell of the agent itself and not of the place, by a `reading` of the `place-belief`." [state reading] (:its-own (first (guess-of state reading))))

(defn explanations
  "The ways to explain what was sensed, the likeliest first, [{:own :ties :weight :asked} ..]: which
  senses tell of the agent itself, its `:own`, and which places have to do with each other, `:ties`
  #{[kind signal place there] ..}. The signal at the one place `:does` something at the other, or it
  `:asks` for what is there. How likely each is adds up to one. One that is not followed any more is
  as likely as it was at the moment when it was `:asked` last. If some ways to take the senses for the
  agent's own never were, one without `:own` tells how likely it is any of them, and by `:hints` how
  likely each sense tells of the agent then. Nobody knows how well those explain what was sensed."
  [{:keys [log] :as state}]
  (let [states (into {} (map (juxt like identity)) (reverse (sort-by in-all (by-each state)))) asked (ways-asked state) kind (fn [[own ties]] [own ties]) {open nil :as likely} (how-likely state)]
    (vec (sort-by (comp - :weight) (concat (when open [{:own nil :weight open :hints (if-never-asked state)}])
                                           (for [[[own ties :as is] all] (group-by (comp kind key) (dissoc likely nil)) :let [called (partial place-ref (get states is state))]]
                                             {:own own :ties (into #{} (map (fn [[kind given there]] [kind (first (log (inc (long given)))) (called given) (called there)])) ties) :weight (reduce + (map val all)) :asked (reduce max (map (comp second asked key) all))}))))))

(defn- readings
  "All that may be the case as long as nothing is learned: each guess by each way to explain what
  was sensed, [{:reading :weight :state :guess :called} ..], the weights adding up to one. `:called`
  tells what a place is called by it. Nothing is known of what has no `:guess`: that is what was too
  unlikely to be asked (`up-to-now`), the ways to explain it that are not followed any more or
  were never asked for, and frames that the agent may have come to in the dark and never saw."
  [{:keys [log] :as state}]
  (if (every? (comp empty? :guesses) (by-each state)) [{:weight 1.0}]
      (let [likely (how-likely state) states (as-asked state) open (reduce + 0.0 (vals (reduce dissoc likely (keys states))))
            all (for [[by {:keys [guesses first-at unsaid] :or {unsaid 0.0} :as state}] states :let [p (likely by) unsaid (double unsaid)]
                      [k share guess] (if (empty? guesses) [[nil 1.0 nil]] (cons [nil unsaid nil] (map (fn [k share guess] [k (* (- 1.0 unsaid) (double share)) guess]) (range) (fe/belief (map (comp - :cost) guesses)) guesses)))]
                  (if (and guess (or (nil? (:shows guess)) ((first-at k) [(:frame guess)]))) {:reading [(dec (count log)) k by] :weight (* (double p) (double share)) :state state :guess guess :called #(name-of state guess (first-at k) % nil)} {:weight (* (double p) (double share))}))
            {asked true others false} (group-by (comp some? :guess) all) unsaid (double (reduce + open (map :weight others)))]
        (cond-> (vec asked) (pos? unsaid) (conj {:weight unsaid})))))

(defn- steps-by [[{:keys [first-at log] :as state} guess k] moments]
  (let [at (memoize #(some-> (at-moment state guess %) (as-> place (name-of state guess (first-at k) place nil)))) entry #(get log %)]
    (vec (for [moment moments :let [[signal _ shows brought] (entry moment) before (dec (long moment)) [_ _ shown] (entry before) [_ _ by :as there] (piece-at state guess before)] :when (and shown shows)]
           (cond-> {:moment moment :from (at before) :shown shown :given signal :signal (if (and there (topology/named? by signal)) (topology/called by signal) :unknown) :to (at moment) :shows shows} (seq brought) (assoc :outcome (senses/outcome-of state brought)))))))

(defn steps
  "What came at some moments, as that is known now by a `:reading` of the `place-belief`, or by the
  likeliest one, [{:moment
  :from :shown :given :signal :to :shows} ..]: from which place the signal led to which, what the
  place and the agent showed when it came, {sense look}, and what they showed then, with what else it
  brought, `:outcome` {what value}, if that was told. Nobody saw where that was if it is nil. The agent calls
  it what was `:given`, and `:signal` is what it is called in the frame where it came, `:unknown` if
  others are called otherwise there and nothing tells of this one. Those moments of which nothing is
  filed are left out."
  ([state moments] (steps-by (by-likeliest state) moments))
  ([state reading moments] (steps-by (guess-of state reading) moments)))

(defn- rules-there
  "What the signals that are `asked?` for do at a place by a guess, as rules
  (`place/place-rules`). What is known by what came there tells of no other place, and that is
  asked by its guard. If the agent was not there in this visit it shows what it mostly did when it
  came. Of what another place shows there is one rule for each look,
  and one that asks for nil if nobody had seen it."
  [{:keys [memory before nats alike] :as state} {:keys [said usual rows] :as guess} [id :as place] asked?]
  (let [{:keys [names] :as rules} (rules-of state id) state (assoc state :usual usual :rules rules) known (known-at state place) rows (or (get rows place) (when-let [look (some-> known place/found)] {[nil ::place/first] {look 1}}))
        usual (place/usual-of usual rules rows) named (assoc state :usual usual :rules {:names names}) by-odds (fn [all ids] (zipmap ids (fe/belief (map (comp - first) all)))) may-stand-now (delay (let [all (standing named (:memory before) nil (place/plain rows))] (by-odds all (map second all))))
        likes (when known (may-stand state names place)) may-be (delay (by-odds (place/once-came named (:memory before) likes (place/plain (place/untried (into #{} (map place/bare) (keys known)) rows))) (map peek likes)))]
    (for [{:keys [of] :as rule} (place/place-rules state memory {:to (led-to state said place) :other #(nats names usual %) :known known :alike #(alike names usual place %) :likes (for [[_ rows id] likes :when (not= :new id)] [(delay (@may-be id)) id rows])
                                                                       :standing (for [id (keys (alikes (:memory before) :stands {spot rows}))] [(delay (@may-stand-now id)) id (at-each (:memory before) id)])} rows asked?)
          rule (reduce-kv (fn [rules [_ moment] looks] (for [rule rules look looks] (assoc-in rule [:guard :there (at-moment state guess moment)] (update-vals (senses/shown state look) hash-set)))) [(update rule :guard dissoc :there)] (get-in rule [:guard :there]))]
      (cond-> rule (nil? of) (assoc-in [:guard :at] #{place})))))

(defn- rules-given
  "What the signals that are given at a place do by a guess, or one of them if it is named, as
  rules: there, and at other places. That asks for what is `:there`, and tells of no place but
  these two. It goes by what was `:seen`, and not by what is only supposed."
  [state guess place & [signal]]
  (let [guess (merge guess (:seen guess)) asked? #(if signal (= signal %) (not (place/from? %)))]
    (concat (rules-there state guess place asked?)
            (for [[kind at done there by] (tied-by state guess) :when (and (= :does kind) (= at place) (asked? done)) rule (rules-there state guess there #{by})]
              (-> rule (assoc :signal done) (update :guard #(-> (dissoc % :shows) (assoc :at #{place}) (assoc-in [:there there] (:shows %)))) (dissoc :of) (update :effects (partial mapv #(assoc % :target there))))))))

(defn- called-by "A rule with its places as others call them, and the `:rule-id`, which is all that it says." [rule called]
  (let [{:keys [signal guard effects to brings] :as rule} (cond-> rule (get-in rule [:guard :at]) (update-in [:guard :at] #(into #{} (map called) %)) (get-in rule [:guard :there]) (update-in [:guard :there] update-keys called) (:to rule) (update :to called)
                                                           (:effects rule) (update :effects (partial mapv (fn [{:keys [target] :as effect}] (cond-> effect (vector? target) (assoc :target (called target)))))))]
    (assoc rule :rule-id [signal guard (or effects to brings)])))

(defn- signals-given
  "What came of each signal, one after the other, as all is known now: at which `:place`, what
  that showed and what the agent `:had`, what all `:others` showed of which that is known, where the agent was
  `:then`, what that place shows, and what the agent does, `:gets`. What a signal did at another place
  is seen if the agent comes there and it is all that was done to it since it was left. That is told
  as well, with what was `:left` there. What else it `:brought` is told if it brought something.
  `:moments` are when that was."
  [{:keys [log] :as state} guess]
  (let [at (mapv #(at-moment state guess %) (range (count log))) seen (mapv #(vec (rest (senses/as-view state (nth % 2)))) log) shown (fn [moment] (senses/shown state (first (seen moment)))) ties (group-by (juxt second #(nth % 2)) (filter #(= :does (first %)) (tied-by state guess)))]
    (peek (reduce (fn [[left since all] moment]
                    (let [[signal _ _ brought] (log moment) place (at (dec moment)) then (at moment) now (shown moment)]
                      (if-not (and signal place) [{} {} all]
                              (let [signal (topology/called (peek (piece-at state guess (dec moment))) signal) left (assoc left place (shown (dec moment))) since (reduce (fn [since [_ _ _ there]] (update since there (fnil conj []) [moment place signal])) (if (= place then) since (dissoc since place)) (ties [place signal]))
                                    [[given-at from given] & more] (since then)]
                                [left (dissoc since then)
                                 (cond-> (conj all {:moments #{moment} :place place :signal signal :shows (left place) :others (reduce dissoc left (keys since)) :had (peek (seen (dec moment))) :then then :now now :gets (peek (seen moment)) :brought (senses/outcome-of state brought)})
                                   (and given-at (empty? more) (left then) (not= place then)) (conj {:moments #{given-at moment} :place from :signal given :others {then (left then)} :left then :now now}))]))))
                  [{} {} []] (range 1 (count log))))))

(defn- did? "Whether a signal did what a rule says, at one of some places." [{:keys [signal guard effects to brings]} places {:keys [place shows had others left then now gets brought] :as given}]
  (and (contains? places place) (= signal (:signal given)) (= left (some #(when (vector? %) %) (map :target effects))) (true? (place/holds? (dissoc guard :at) {:shows shows :agent had :there others}))
       (cond to (= to then)
             brings (= brings (select-keys brought (keys brings)))
             :else (every? (fn [{:keys [target after]}] (let [found (cond (= :agent target) gets (or left (= place then)) now)] (every? (fn [[sense look]] (= look (get found sense))) after))) effects))))

(defn- rules-by
  "The rules of a place by a reading, {rule-id [rule evidence]}, those of which `some?` is asked
  for: how much of all that may come each tells of, `:weight`, and where and when it was seen."
  [{:keys [weight state guess called]} [id at :as place] some?]
  (let [given (delay (signals-given state guess)) stands (group-by (comp first val) (filter #(= :stands (role (key %))) (get-in state [:memory :where])))
        ;; where a step leads may go by what the place shows, and that is what the guard asks for
        such (fn [{:keys [shows]}] (into #{} (filter #(true? (place/holds? {:shows shows} {:shows (senses/shown state %)}))) (range (senses/how-many state))))
        leading (fn [{:keys [signal to guard] :as rule}]
                  (cond (vector? to) (assoc rule :to (subvec to 1))
                        (= :step to) (let [there (topology/leads (as-shown state guess id (when (:shows guard) {at (such guard)})) at signal)] (assoc rule :to (when (vector? there) [id there])))
                        :else rule))]
    (reduce (fn [all {:keys [of] :as rule}]
              (let [seen (filter #(did? rule (if of (into #{place} (map key) (stands of)) #{place}) %) @given) {:keys [rule-id] :as rule} (called-by rule called)]
                (update all rule-id (fn [[_ told]] [(dissoc rule :weight :of) (merge-with (fn [a b] (if (set? a) (into a b) (+ (double a) (double b)))) told {:weight (* (double weight) (double @(:weight rule))) :place-refs (into #{} (map (comp called :place)) seen) :provenance (into #{} (mapcat :moments) seen)})]))))
            {} (map leading (filter some? (rules-given state guess place))))))

(defn- rules-at
  "The rules of a place that has a name, those of which `some?` is asked for, the likeliest
  first. Each is told once, with all `:readings` that have it. How likely it is that the place is
  not known by that name is told without a `:rule-id`."
  [kind state name some?]
  (let [all (for [{:keys [state guess reading weight] :as by} (readings state) :let [place (when guess (named state guess name))]] [reading weight (when place (rules-by by place some?))])
        unknown (keep (fn [[_ weight rules]] (when (nil? rules) weight)) all)]
    (cond-> (vec (sort-by (comp - :weight) (vals (reduce (fn [told [reading [id [rule by-it]]]] (-> told (update id #(or % (assoc rule :kind kind :weight 0.0))) (update-in [id :weight] + (:weight by-it)) (assoc-in [id :readings reading] by-it)))
                                                         {} (for [[reading _ rules] all rule rules] [reading rule])))))
      (seq unknown) (conj {:kind kind :rule-id nil :weight (reduce + unknown)}))))

(defn feature-rules
  "What signals change at a place that is told by its name (`place-ref`), or by a moment there, and
  of the agent there, [{:kind :feature :rule-id :signal :guard :effects :weight :readings} ..], the
  likeliest first. If its guard names the place, `:at`, a rule tells of no other. If not it tells of
  all places where the same stands, those as well where the signal never came. What a signal does
  at another place, which is the `:target` then, depends on what is `:there`.

  Nobody knows for sure where the agent was when, and which of its senses tell of itself. So each
  of the `:readings` has rules of its own, {reading {:weight :place-refs :provenance}}, the readings
  being those of the `place-belief`: at which places it was seen, and at which moments. The
  `:weight` is how much of all that may come the rule tells of, if its guard holds: by a reading,
  and by all of them together. No two rules tell of the same part of that, so those whose guards
  hold add up to one at most. If some readings do not know the place there is one more, without a
  `:rule-id`, and its `:weight` is how likely those are. All are read off what is filed, so there is
  nothing to take back but that."
  [state name]
  (rules-at :feature state name :effects))

(defn guarded-links
  "Where signals lead from a place that is told by its name, and what the agent has to have for
  that, as `feature-rules` but with the place that it leads `:to`. That tells of no other place."
  [state name]
  (rules-at :link state name :to))

(defn outcome-rules
  "What signals bring at a place that is told by its name, and what the agent has to have for that,
  as `feature-rules` but with `:brings` {what value}."
  [state name]
  (rules-at :outcome state name :brings))

;; ------------------------------------------------------------------ what is foretold

(def belief-keys
  "What it takes of a hypothesis to ask what comes next (`generative-step`). All else only tells
  how it came about. What is `:recalled` is only there if something is."
  [:place :weight :reading :features :overlay :recalled])

(defn- apart "What a place may show, {look p}, as so many as it takes to tell each, [{look p} ..]: if several senses tell the look no two can be told together." [state looks] (if (:ids (:looks state)) (map (partial into {}) (partition 1 looks)) [looks]))

(defn place-belief
  "Where the agent may be, [{:place :weight :reading :features :overlay} ..], the weights
  adding up to one. There is one for each guess, its `:reading`, as two of them may have the
  agent at one place and not think the same of it, and for each way to explain what was sensed
  (`explanations`). `:features` tells how likely what is shown now, {sense {look p}}, by the
  place or by the agent. If the agent is in the dark that is what the place would show, and if several senses tell of that there is one
  for each look. The `:overlay` has what has changed since that was not sensed yet: what
  other `:places` show, {place {sense look}}, which of them are `:unseen` since something was done
  there, #{place ..}, and what the `:agent` shows. Where the agent only was in the dark there may be no way to call it,
  then nothing is told of it. What was too unlikely
  to be asked, or to be followed, has no `:place`. Nor has anything as long as nothing was seen in a visit."
  [state]
  (vec (for [{:keys [reading weight state called] {:keys [frame at last unseen reached shows] :as guess} :guess} (readings state)
             looks (if guess (apart state (or shows {(last [frame at]) 1.0})) [{}]) :let [p (double (reduce + 0.0 (vals looks)))] :when (or (nil? guess) (pos? p))]
         (if-not guess {:place nil :weight weight :features {} :overlay {}}
                 (let [with-name (fn [place] (let [name (called place)] (when (every? some? name) name))) reached (into #{} (keep with-name) reached)
                       changed (into {} (keep (fn [[place was]] (when-let [name (when (not= was (get last place)) (with-name place))] [name (senses/shown state (last place))]))) unseen)]
                   {:place (called [frame at]) :weight (* (double weight) p) :reading reading
                    :features (merge (senses/features state (update-vals looks #(/ (double %) p))) (update-vals (peek (peek (:trail state))) #(hash-map % 1.0)))
                    :overlay (cond-> {} (seq changed) (assoc :places changed) (seq reached) (assoc :unseen reached))})))))

(defn- imagined
  "A guess with the agent at a place that shows a look, and with what is `changed`
  elsewhere, {place look}. That is not counted, as nothing was sensed. Where the agent was
  not in this visit it is there for the first time, and what may stand there is told by the
  look."
  [guess [frame at :as place] afresh? changed look]
  (-> guess (assoc :frame frame :at at) (update :last #(assoc (merge % changed) place look)) (update-in [:rows place] #(or % {[nil ::place/first] {look 1}})) (cond-> afresh? (update :pieces conj [frame {} nil]))))

(defn- with-recalled
  "The guess with what `:places` are recalled to show, {name {sense look}}, as if that was seen
  before anything else in this visit. It has to tell a look that places are known to show."
  [{:keys [its-own senses looks] :as state} guess places]
  (let [of-place (remove its-own (keys senses))
        found (for [[name shown] places :let [shown (select-keys shown of-place) look (when (= (count shown) (count of-place)) (senses/look-of state shown))] :when (get-in looks [:looks look])
                    :let [place (named state guess name)] :when place] [place look])]
    (cond-> guess (seq found) (update :last #(into (into {} found) %)))))

(defn- links-recalled
  "Where signals are recalled to have led from a place, {signal {place p}}, while all senses told
  what they do now, `shown`."
  [state guess links place shown]
  (reduce (fn [led [[from then signal to] p]]
            (if-let [there (when (and (= then shown) (= place (named state guess from))) (named state guess to))] (update-in led [signal there] (fnil + 0.0) p) led))
          {} links))

(defn- led-as-recalled
  "The `ways` of a signal that is recalled to have led there, {place p}: it does with that p, and
  what is missing to one goes by what is known. `shown` tells the looks of a place that no way is
  known to. That it is recalled is no evidence, so to go there teaches as much as before."
  [ways there shown]
  (let [sum (fn [ps] (double (reduce + 0.0 ps))) all (max 1.0 (sum (vals there))) there (update-vals there #(/ (double %) all)) left (- 1.0 (sum (vals there)))
        known (reduce (fn [known [place looks]] (let [p (sum (vals looks))] (cond-> known (pos? p) (update place (fnil + 0.0) p)))) {} ways)]
    (concat (for [[place looks link? signal teaches] ways :let [by (+ left (if-let [p (known place)] (/ (double (get there place 0.0)) (double p)) 0.0))]] [place (update-vals looks #(* by (double %))) link? signal teaches])
            (for [[place p] there :when (not (known place))] [place (update-vals (shown place) #(* (double p) (double %))) true (peek (first ways))]))))

(defn- foretold
  "What may come of a signal by a guess: [[place looks afresh? signal teaches] ..], with how likely
  the agent is there while the place shows each look, whether it went there by a link, and what it
  teaches to see what is shown there. Those are the ways that it knows of, and those that are
  `recalled` (`links-recalled`) unless the signal came there in this visit. What is missing to one is
  left open, and all is `:told?` unless the rules name a signal and do not tell where it leads. Which
  of them it is `:teaches` something as well."
  [{:keys [had] :as state} {:keys [frame at last] :as guess} signal recalled]
  (let [place [frame at] own-row (place/row (last place) signal had) [to] (step-to state guess signal) [_ signal :as row] (row-there own-row (lies guess)) nats (dearer state guess place row) n (senses/how-many state)
        by (fn [nats looks] (update-vals looks #(* (Math/exp (- (double nats))) (double %))))
        leading (fn [guess place nats link?] (let [shows (shows-there state guess place)] [place (by nats shows) link? signal (to-learn state guess place (coming guess place) (in-groups n shows))]))
        on (when (vector? to) (let [went (assoc (told state guess row :step [own-row :step] 0.0) :at to)]
                      [(leading went [frame to] (+ (double (nats :step nil)) (if (contains? (met state guess frame) to) 0.0 (- (double (:cost (unmet state went))) (double (:cost went))))) false)]))
        links (when (some vector? (concat (keys (place/came ((:known state) place) row)) (keys (place/came (get-in guess [:rows place]) row))))
                (let [{:keys [each known none left]} (ways-on state guess row to)]
                  (for [[_ id at :as out] (filter vector? (keys known)) :let [[ats p] (each id) there [id at]] :when (and (contains? ats at) (not (none there)))]
                    (leading guess there (nats out (* (double p) (double left))) true))))
        stays (spread n (told-of state guess place row) #(nats % nil)) sum (fn [looks] (double (reduce + 0.0 (vals looks)))) went (mapv (comp sum second) (concat on links))]
    {:teaches (to-learn state guess place row (concat (in-groups n stays) (map #(vector % 1) (conj went (- 1.0 (sum stays) (double (reduce + 0.0 went)))))))
     :ways (cond-> (concat [[place stays nil signal]] on links)
             (and (recalled signal) (empty? (place/came (get-in guess [:rows place]) row))) (led-as-recalled (recalled signal) #(shows-there state guess %)))
     :told? (not= :unknown to)}))

(defn- as-may-be
  "What the agent may show after a signal by a guess, one after the other as each depends on
  what it had, and on what else is asked for, in `all`: [[guess {sense look} how-likely teaches] ..],
  with what it teaches to see that."
  [{:keys [had known senses] :as state} {:keys [frame at last] :as guess} signal all]
  (reduce-kv (fn [ways sense was]
               (for [[{:keys [usual] :as guess} gets p teaches] ways
                     :let [place [frame at] own-row (place/row [(last place) sense was] signal (dissoc all sense)) [_ as-called :as row] (row-there own-row (lies guess)) nats (dearer state guess place row) rows (get-in guess [:rows place])
                           may-be (into #{was} (mapcat keys) (list* (place/came rows row) (place/came (known place) row) (get usual [sense was as-called]) (map #(place/came % row) (that-may-stand state guess place))))]
                     :let [n (senses/how-many state sense) shows (spread n may-be #(nats % nil)) more (to-learn state guess place row (in-groups n shows))]
                     [look likely] shows :when (pos? (double likely))]
                 [(told state guess row look [own-row look] 0.0) (assoc gets sense look) (* (double p) (double likely)) (mapv + teaches more)]))
             [[guess {} 1.0 (vec (repeat (:tries state) 0.0))]] had))

(defn- left-behind
  "What is changed once the agent leaves a place that shows a look. What the place is known
  to show, as it did last in this visit or whenever the agent came, need not be told, unless that
  was not seen."
  [state {:keys [unseen] :as guess} changed place look]
  (let [was (get-in guess [:last place]) told (when-not was @(:told (arrival state guess place)))]
    (if (or (= look was (get unseen place look)) (and (nil? was) (= told (if (senses/unmet? look) #{} #{look})))) (dissoc changed place) (assoc changed place look))))

(defn- asked-for
  "What those places may show that the signal asks for, if the agent was not there in this visit, after
  what is `changed` already: [[guess changed how-likely] ..]."
  [state guess changed signal]
  (reduce (fn [ways there] (for [[guess changed p] ways [as-if q] (likelier (by-now state guess there)) :let [look (first (get-in as-if [:supposed there]))]] [(assoc-in as-if [:last there] look) (assoc changed there look) (* (double p) (double q))]))
          [[guess changed 1.0]] (filter #(nil? (get-in guess [:last %])) (keys (reaches state guess :asks signal)))))

(defn- done-elsewhere
  "What the signal may do at those other places that it `reaches` by a guess, each as it does alone, after what is `changed` there already: [[guess changed how-likely] ..].
  Where the agent was not in this visit it is done to what the place shows when a visit comes there first."
  [{:keys [known] :as state} base guess changed reaches]
  (reduce-kv (fn [ways place signal]
               (for [[guess changed p] ways
                     [was q] (if-let [was (get-in guess [:last place])] {was 1.0} (if (known place) (shows-there state guess place) {nil 1.0}))
                     [look r] (if was (spread (senses/how-many state) (conj (into (place/shown (get-in guess [:rows place])) (place/shown (known place))) was) (let [nats (dearer state guess place [was signal])] #(nats % nil))) {nil 1.0})]
                 [(cond-> guess was (assoc-in [:last place] look)) (if was (left-behind state base changed place look) changed) (* (double p) (double q) (double r))]))
             [[guess changed 1.0]] reaches))

(defn- will-bring
  "What a signal may bring by a guess, for each thing that any ever brought, {what {number p}}. What
  is missing to one is something that it never was. With [n] is what it teaches to see that after n
  tries in thought."
  [{:keys [outcomes] :as state} {:keys [frame at last] :as guess} signal had]
  (into {} (for [[what {:keys [values]}] outcomes :let [place [frame at] row (row-there (place/row [(last place) what] signal had) (lies guess)) nats (dearer state guess place row) likely (mapv #(Math/exp (- (double (nats % nil)))) (range (count values)))]]
             [what (into (zipmap (range) likely) (map-indexed (fn [n nats] [[n] nats])) (to-learn state guess place row (map #(vector % 1) (conj likely (- 1.0 (double (reduce + 0.0 likely)))))))])))

(defn- by-usual "What a signal brings by what is usual, as `will-bring` tells it, if nothing is known of where it is given." [{:keys [outcomes] :as state} signal]
  (into {} (map (fn [[what {:keys [values]}]] [what (into {} (map (fn [n] [n (place/anywhere state [[nil what] signal] n)])) (range (count values)))])) outcomes))

(defn- mixed "What a signal brings by some of its ways, [[weight {what {number p}}] ..], each counting as much as its weight." [ways]
  (reduce (fn [all [weight brings]] (merge-with (partial merge-with +) all (update-vals brings (fn [likely] (update-vals likely #(* (double weight) (double %))))))) {} ways))

(defn- as-brought "What is told of what a signal brings, if that is `mixed` by so much in all." [{:keys [outcomes tries]} all brings]
  (let [part (fn [x] (max 0.0 (/ (double x) (double all))))]
    {:outcome-dist (into {} (map (fn [[what likely]] [what (into {} (keep (fn [[n p]] (when-not (vector? n) [(get-in outcomes [what :values n]) (part p)]))) likely)])) brings)
     :parameter-novelty (update-vals brings (fn [likely] (mapv #(part (get likely [%] 0.0)) (range tries))))}))

(defn- applied "Those rules that tell of what came: what the agent `gets`, that the place where it `stays?` changed, and what other places show by now, `there`." [rules gets stays? there]
  (filter (fn [{[{:keys [target after]}] :effects}] (if (= :current-place target) stays? (let [shown (if (= :agent target) gets (there target))] (every? (fn [[sense look]] (= look (get shown sense))) after)))) rules))

(defn- ahead
  "What comes of a signal by what is believed, `belief`, by one way to explain what was sensed:
  [[[way k afresh? place changed unseen gets look recalled] weight looks told? name rules brings teaches whole] ..]. What is done to a
  place that is `unseen` since something else was done to it may not be what the signal does alone, so then
  not all is `told?`. What the signal `brings` and what it `teaches` is so wherever it leads, also if nothing
  tells where that is. With that the weight is `whole` times as much."
  [{:keys [guesses log trail] :as state} belief signal]
  (let [now (told-last state trail) by (way state)]
    (for [{:keys [place weight reading features overlay recalled]} belief
          :let [[moment k _ afresh?] reading _ (when-not (= moment (dec (count log))) (throw (ex-info "This belief is of another moment" {:reading reading :now (dec (count log))}))) base (with-recalled state (nth guesses k) (:places recalled)) at (named state base place)
                had (merge now (:agent overlay)) state (assoc state :had had) changed (into {} (map (fn [[ref shown]] [(named state base ref) (senses/look-of state shown)])) (:places overlay)) unseen (into #{} (map #(named state base %)) (:unseen overlay))]
          :when at [look p] (senses/looks-of state features) :when (pos? (double p))
          [guess changed o] (asked-for state (imagined base at afresh? changed look) changed signal) :let [[all] (had-by state guess signal) brings (will-bring state guess signal all)]
          [before gets q more] (as-may-be state guess signal all) reached [(reaches state before :does signal)] [guess changed r] (done-elsewhere state base before changed reached)
          :let [alone? (not-any? unseen (keys reached)) {:keys [ways told? teaches]} (foretold (assoc state :had all) guess signal (links-recalled state base (:links recalled) at (merge (senses/shown state look) had))) others (fn [{:keys [last]}] (fn [place] (some->> (last place) (senses/shown state))))
                whole (/ 1.0 (max 1.0e-9 (double (reduce + 0.0 (mapcat (comp vals second) ways)))))
                holding (delay (filterv #(true? (place/holds? (:guard %) {:at at :shows (senses/shown state look) :agent had :there (others before)})) (filter :effects (rules-given state base at (nth (first ways) 3)))))]
          [there looks link? signal then] ways
          :let [stays? (nil? link?) afresh? (or afresh? (and link? (topology/renames? (lies base)))) changed (if stays? changed (left-behind state base changed at look)) unseen (disj (into unseen (keys reached)) there) cell (peek place)]
          looks (apart state looks) :let [look (when (:ids (:looks state)) (key (first looks))) sum (double (reduce + (vals looks)))] :when (pos? sum)]
      [(cond-> [by k (boolean afresh?) there changed unseen gets look] recalled (conj recalled)) (* (double weight) (double p) (double o) (double q) (double r) sum) (update-vals looks #(/ (double %) sum)) (and told? alone?) (cond (not stays?) (if (vector? cell) (update cell 1 conj signal) [cell [signal]]) (vector? cell) cell)
       (applied @holding gets stays? (others guess)) brings (cond->> (mapv #(* whole (+ (double %1) (double %2))) teaches more) then (mapv + then)) whole])))

(defn generative-step
  "What comes of a signal by a `belief` where the agent is (`place-belief`), and what is
  known. Nothing is learned from it, so the `:hypotheses` it gives are such a belief as well
  and can be asked for what comes next, by their `belief-keys`. What was changed at a place is
  in the `:overlay` of those that left it, {:places {place {sense look}}}, and is so when they
  come back, and so is what the `:agent` shows if that is not what it does now. Those places that
  something was done to from elsewhere and that nobody saw since are `:unseen` #{place ..}. The
  `:applied-rules` are those of the place where the signal came that told of a change
  (`feature-rules`). And the `:outcome-dist` {what {value p}} tells what the signal brings besides if this
  comes of it, what is missing to one being something that it never was. What comes to the same is one. All that may come and that nothing is told
  of has no `:place`, and its weight is what is missing to one.

  What it would teach is told as well, in nats: the `:parameter-novelty` {what [nats ..]} of each of them
  by what the signal brings, and the `:transition-novelty` [nats ..] by where it leads, what is shown
  there and what the agent shows then. The first is for the next try, and those after it for as many
  more, as if all of them led to the same: whoever imagines to give a signal there again learns less.

  A hypothesis may have what is `:recalled` and hands it on. What `:places` showed, {place {sense
  look}}, is what they show, unless they were seen in this visit or are changed. And `:links`,
  {[from {sense look} signal to] p}, tell where a signal, as it is called there, led while all
  senses told that. It leads there with that p, unless it came there in this visit.

  `:untold` is how likely it is that something may come that is not told: that the rules name a
  signal and do not say where it leads, or that it does something to a place that is `:unseen`. What
  it does there alone is told then, and what comes of several together may be something else.

  `budget` tells how many `:hypotheses` with a place there may be, and of how many `:tries` it is told
  what they teach, of the next one if that is not given. If none were left out, and
  nothing is `:untold`, it is `:complete?`. That is said of this step alone. It does not say that the
  `belief` has all that may be the case."
  [{:keys [log] :as state} belief signal {:keys [hypotheses tries] :or {tries 1}}]
  (let [state (assoc state :tries tries) states (update-vals (as-asked state) #(assoc % :tries tries)) all (reduce + 0.0 (map :weight belief))
        ways (for [[by belief] (group-by (comp #(nth % 2) :reading) (filter :place belief)) way (ahead (or (states by) (throw (ex-info "This belief explains what was sensed in a way that is not followed any more" {:way by}))) belief signal)] way)
        by-name (memoize (fn [by k place] (let [{:keys [first-at guesses] :as state} (states by)] (name-of state (nth guesses k) (first-at k) place nil))))
        names (reduce (fn [names [[by k _ there] _ _ _ name]] (if (and name (not (names [by k there]))) (assoc names [by k there] name) names)) {} ways)
        by-weight (fn [weight likely] (update-vals likely #(* (double weight) (double %)))) sum (fn [some] (double (reduce + 0.0 some)))
        same (reduce (fn [m [[by k :as is] weight looks _ _ rules brings]]
                       (update m is (fn [[w known applied brought]] [(+ (double (or w 0.0)) (double weight)) (merge-with + (or known {}) (by-weight weight looks)) (into (or applied #{}) (map #(:rule-id (called-by % (partial by-name by k)))) rules) (mixed [[1.0 (or brought {})] [weight brings]])])))
                     {} (filter (fn [[_ weight]] (pos? (double weight))) ways))
        kept (cond->> (sort-by (fn [[_ [weight]]] (- (Math/round (* 1.0e9 (Math/log (double weight)))))) same) hypotheses (take hypotheses)) ; rounding is not to tell which of two alike comes first
        untold (sum (map second (remove #(nth % 3) ways)))
        ;; what nothing tells of where it leads is what is missing of all that the signal brings
        whole (map (fn [[_ weight _ _ _ _ brings _ whole]] [(* (double weight) (double whole)) brings]) ways) open (- (double all) (sum (map (comp first val) kept))) usual (by-usual state signal)
        brings-then (if (< open (* 1.0e-9 (double all))) [1.0 usual] [open (mixed (concat whole [[(- (double all) (sum (map first whole))) usual]] (map (fn [[_ [_ _ _ brought]]] [-1.0 brought]) kept)))])]
    {:hypotheses (conj (mapv (fn [[[by k afresh? place changed unseen gets _ recalled] [weight looks rules brought]]]
                               (let [{:keys [first-at trail] :as state} (states by) now (told-last state trail) ref (fn [place] (name-of state (nth (:guesses state) k) (first-at k) place (names [by k place]))) gets-new (into {} (remove (fn [[sense look]] (= look (get now sense)))) gets)]
                                 (cond-> (merge {:place (ref place) :weight (/ (double weight) (double all)) :reading (cond-> [(dec (count log)) k by] afresh? (conj true))
                                  :features (merge (senses/features state (update-vals looks #(/ (double %) (double weight)))) (update-vals gets #(hash-map % 1.0)))
                                  :overlay (cond-> {} (seq changed) (assoc :places (into {} (map (fn [[place look]] [(ref place) (senses/shown state look)])) changed)) (seq unseen) (assoc :unseen (into #{} (map ref) unseen)) (seq gets-new) (assoc :agent gets-new)) :applied-rules rules}
                                          (as-brought state weight brought))
                                   recalled (assoc :recalled recalled)))) kept)
                       (merge {:place nil :applied-rules #{} :weight (max 0.0 (/ open (double all))) :features {} :overlay {}} (apply as-brought state brings-then)))
     :transition-novelty (mapv (fn [n] (/ (sum (map (fn [[_ weight _ _ _ _ _ teaches]] (* (double weight) (double (nth teaches n)))) ways)) (double all))) (range tries))
     :untold (/ (double untold) (double all)) :complete? (and (= (count kept) (count same)) (zero? (double untold)))}))

(defn available-links
  "Where signals lead from where a hypothesis has the agent, by what is shown there then and what
  the agent has, {[signal place] how-likely}. That takes a `generative-step` for each of the
  `signals`, those of all that were given if none are named, so it is only told if it is asked."
  [{:keys [log] :as state} {:keys [place] :as hypothesis} & [signals]]
  (into {} (for [signal (or signals (distinct (keep first log))) [to ways] (group-by :place (:hypotheses (generative-step state [(assoc hypothesis :weight 1.0)] signal {}))) :when (and to (not= to place))]
             [[signal to] (reduce + (map :weight ways))])))

(defn expected
  "What will most likely be sensed after the signal, nil if that is something never met
  there: by the only sense there is, or {sense sensation}."
  [{:keys [senses] :as state} signal]
  (let [hypotheses (:hypotheses (generative-step state (place-belief state) signal {}))
        by (fn [sense] (let [votes (reduce (fn [votes {:keys [weight features]}] (merge-with + votes (update-vals (get features sense {:other 1.0}) #(* (double weight) (double %))))) {} hypotheses) look (key (apply max-key val votes))]
                         (when-not (= :other look) (looks/pattern (senses sense) look))))]
    (if (next senses) (into {} (map (fn [sense] [sense (by sense)])) (keys senses)) (by (key (first senses))))))

(defn outline
  "How many places each frame has, if it has more than one. If all is at one
  place, those are the looks it shows."
  [state]
  (vec (sort (remove #{1} (for [{:keys [looks]} (vals (get-in (ended state) [:memory :frames]))] (if (next looks) (count looks) (count (first (vals looks)))))))))

(defn shows
  "What each frame shows where the agent has been, #{sensed ..} for each."
  [state]
  (let [state (ended state)] (vec (for [{:keys [looks size]} (vals (get-in state [:memory :frames])) :when (:met size)] (into #{} (comp (mapcat val) (map #(senses/pattern state %))) looks)))))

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
  `:shows`, and what the `:agent` had then if it shows something."
  [state]
  (let [{:keys [memory] :as state} (ended state) end (fn [id at look] {:frame id :at at :shows (senses/pattern state look)})
        first-shown (fn [id at] (place/found (get-in memory [:frames id :table at] {})))]
    (vec (for [[id {:keys [table]}] (:frames memory) [at rows] table [[look signal had] outs] (resolved memory rows) [out n] outs :when (vector? out) :let [[_ to there] out]]
           [(cond-> (end id at look) had (assoc :agent had)) signal (end to there (first-shown to there)) n]))))

(defn parts
  "Which frames lie in one another, and how: each as a `:frame`, the `:part` of it
  that is a frame as well, the place `:at` of the frame where the part has its
  origin, and how `:likely` that is, give or take what is `:left-out`. Several may lie
  at the same place, only what says otherwise of one excludes. `:places` tells which
  places correspond and `:signals` what the signals are called, {of-the-frame
  of-the-part}: the moments when the agent was there say so. If one lies in another, that
  one lies around it, so this is told of both."
  [state]
  (let [{:keys [memory] :as state} (ended state)]
    (vec (for [[id {:keys [table rules]}] (:frames memory) :let [all (lying (within state id) memory id (place/all-found table))
                                                                 says (fn [[_ _ other shift _ one]] (assoc one :says (into {} (keep (fn [[at look]] (when-let [here (topology/off rules at shift)] [here look]))) (place/all-found (get-in memory [:frames other :table])))))]
               [[_ _ other shift places] [likely left-out]] (map vector all (composition/likelihoods (map says all)))]
           {:frame id :part other :at (topology/off rules (topology/origin rules) shift) :likely likely :left-out left-out
            :places places :signals (into {} (map (fn [signal] [signal (topology/called shift signal)])) (:names rules))}))))

(defn ways
  "The map as it leads: where the agent is, `:here`, and `:ways` [[from signal to]
  ..], one for each row that has it, by a step or by a link. A place is [frame
  coordinates], or a word if its rules know no coordinates. What is shown there is not
  told. The agent is nowhere on it if it is in a frame that it does not learn."
  [state]
  (let [{:keys [memory here]} (ended state) [id shift] (get-in memory [:where (first here)]) {:keys [frame at]} (when (:kept state) (first (:guesses state)))]
    {:here (if frame (when (get-in memory [:frames frame]) [frame at]) [id (topology/on (get-in memory [:frames id :rules]) (second here) shift)])
     :ways (vec (for [[id {:keys [table rules]}] (:frames memory) [at rows] table [[look signal] outs] (resolved memory rows) out (keys outs) :when (or (= :step out) (vector? out))
                      :let [shown #(if (= at %) #{look} (place/shown (get table %))) to (if (vector? out) (subvec out 1) [id (topology/leads (topology/showing rules shown) at signal)])]]
                  [[id at] signal (when (vector? (peek to)) to)]))}))
