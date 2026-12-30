(ns holon.columns.frame-memory
  "What is known of the world as frames (`holon.columns.frame-api`), and what it takes to say so: the frames
  with what is at their places, how they lie, where ways lead, and what is filed as what. Nothing here
  asks where the agent is."
  (:require [holon.columns.composition :as composition]
            [holon.columns.frame-topology :as topology]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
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

(def news "How often something new may come, against one that came once." [0.1 1.0 10.0 100.0])
(defn- so-often "How likely each of the `news` is if this is `told` of them, how likely each makes what came as a logarithm. The fewer frames the better, until that tells otherwise."
  [told] (fe/belief (map (fn [sum new] (- (double sum) (Math/log (double new)))) told news)))
(defn none [] {:frames {} :with {} :where {} :next 0 :size {} :alike 0.85 :along (update-vals along #(on-average % (repeat 0.0))) :doubts place/unsure :by-chance {} :goes-by {} :by-sharp {} :sense-order [] :guarded 0.1 :news (let [rarely (so-often (repeat 0.0))] {:met rarely :stands rarely})})
(defn odds "What is known of how much is alike, new, in doubt and depends on what the agent shows." [memory] (select-keys memory [:alike :along :doubts :by-chance :guarded :news :sense-order]))

(def links-only "The rules of a frame of which no rules are known. It has one place, and all that leads on is a link." (topology/by-rules nil))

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

(defn row-there "A row of what lies in a frame, with the signal as it is called there." [[look signal :as row] shift] (if (nil? look) row (assoc row 1 (topology/called shift signal))))
(defn as-there "The rows of what lies in a frame, as `row-there`." [rows shift] (if (topology/renames? shift) (update-keys rows #(row-there % shift)) rows))
(defn- moved "A piece as it lies in a frame. Places of it that are one there tell what both do." [rules piece shift]
  (if shift (reduce-kv (fn [m at rows] (let [to (topology/on rules at shift) rows (as-there rows shift)] (assoc m to (if-let [was (get m to)] (place/plus was rows 1) rows)))) {} piece) piece))
(defn there "What a piece that lies in a frame tells of a place there." [rules piece at shift]
  (some-> (if-let [own (topology/off rules at shift)] (get piece own) (some (fn [[own rows]] (when (= at (topology/on rules own shift)) rows)) piece)) (as-there shift)))
(def spot "Where all is in the frame that stands at a place: that has no other." [])

(defn rules-of
  "The rules of a frame. One that is new to a guess is called by which of all it has."
  [{:keys [memory rulesets]} id] (if (vector? id) (nth rulesets (peek id)) (get-in memory [:frames id :rules])))

(defn within "The state with the rules of a frame." [state id] (assoc state :rules (rules-of state id)))

(defn which-rules
  "What it takes to say which rules a new frame has: those that many have are likely.
  `had` tells how many have each."
  ^double [{:keys [rulesets]} had {:keys [shape]}]
  (- (Math/log (/ (+ (double (get had shape 0)) (/ 1.0 (count rulesets))) (+ (double (reduce + 0 (vals had))) 1.0)))))

(defn rules-had "How many frames the agent has been in have which rules." [{:keys [frames]}] (frequencies (keep (fn [[_ {:keys [size rules]}]] (when (:met size) (:shape rules))) frames)))
(defn role
  "Where a piece is, by its key: `:met` on the way of the agent, [visit piece],
  or it `:stands` at a place of a frame, [frame place]. That makes no two kinds
  of frames: what the agent met has places where others stand, and lies in others
  itself (`lying`). But what a piece tells is filed once. What a frame knows is
  asked from everywhere, by the same prices, and never told it a second time."
  [key] (if (vector? (peek key)) :stands :met))
(defn- with [frame piece sign] (reduce-kv (fn [f at rows] (let [t (place/plus (get f at {}) rows sign)] (if (empty? t) (dissoc f at) (assoc f at t)))) frame piece))

;; ------------------------------------------------------------- where ways lead

(defn counts-as [rows as] (update-vals rows (fn [outs] (if (some vector? (keys outs)) (reduce-kv (fn [m out n] (if-let [out (if (vector? out) (as out) out)] (update m out (fnil + 0) n) m)) {} outs) outs))))

(defn resolved
  "The rows with where ways lead by what is filed now, `[:to frame place]`. A way
  into a piece that is not filed tells nothing."
  [level rows]
  (let [{:keys [where frames]} (get level :whole level)]
    (counts-as rows (fn [[_ key at]] (when-let [[id shift] (get where key)] [:to id (topology/on (get-in frames [id :rules]) at shift)])))))

(defn dest
  "How likely a way leads to a certain place of a frame, if nothing is known of
  it: by how many of all `n` pieces the frame has, `size`, and to any of the
  places that are `known` of it or to one more, if it can have more."
  ^double [rules level n size known]
  (/ (Math/exp (- (naming level :met n size))) (max 1.0 (+ (double known) (if (topology/more? rules known) 1.0 0.0)))))

(defn into-filed
  "How likely a way leads to a certain place of a frame, as all is filed now. The
  piece it comes from is one more than there are."
  ^double [level id]
  (let [{:keys [table size rules]} (get-in level [:frames id])] (dest rules level (inc (long (get-in level [:size :met] 0))) (:met size) (count table))))

(defn- active-look
  "Projects a map look to senses that go by the place (`goes-by[s][nil] >= 0.5`)."
  [goes-by look]
  (if (and (map? look) (seq goes-by))
    (let [active (into {} (filter (fn [[s]] (<= 0.5 (double (get-in goes-by [s nil] 1.0))))) look)]
      (if (seq active) active look))
    look))

(defn- maximal-looks
  "Projects looks to active place senses and drops partial looks strictly subsumed by fuller looks."
  [goes-by looks]
  (let [proj (distinct (map (partial active-look goes-by) looks))]
    (if-not (and (next proj) (some map? proj))
      (vec proj)
      (filterv (fn [a]
                 (not (and (map? a)
                           (some (fn [b]
                                   (and (map? b) (< (count a) (count b))
                                        (every? (fn [[k v]] (= v (get b k))) a)))
                                 proj))))
               proj))))

(defn- place-keys-of
  "Keys of a look for frame matching, ignoring senses learned not to go by the place (`goes-by[s][nil] < 0.5`)."
  [goes-by look]
  (senses/keys-of (active-look goes-by look)))

(defn- agreeing
  "At how many places something that shows `looks`, {place looks}, is like a frame
  with the same `rules` for each way to lay it there, {shift places}."
  ([rules looks-of looks] (agreeing rules looks-of looks nil))
  ([rules looks-of looks goes-by]
   (if-not (or (some map? (mapcat val looks-of)) (some map? (mapcat val looks)))
     (let [at-look (reduce-kv (fn [m at some-looks] (reduce (fn [m look] (update m look (fnil conj #{}) at)) m some-looks)) {} looks-of)]
       (frequencies (for [[at some-looks] looks look some-looks to (get at-look look) shift (topology/origins rules at to (keys looks-of))] shift)))
     (let [max-fn (partial maximal-looks goes-by)
           proj-of (update-vals looks-of max-fn)
           at-look (reduce-kv (fn [m at some-looks]
                                (reduce (fn [m k] (update m k (fnil conj #{}) at))
                                        m (mapcat senses/keys-of some-looks)))
                              {} proj-of)]
       (frequencies (for [[at some-looks] looks
                          :let [here (max-fn some-looks)
                                cands (into #{} (comp (mapcat senses/keys-of) (mapcat #(get at-look %))) here)]
                          to cands
                          :let [there (get proj-of to)]
                          :when (some (fn [a] (some #(senses/agree? a %) there)) here)
                          shift (topology/origins rules at to (keys looks-of))]
                      shift))))))

(defn lays
  "The ways to lay a piece on a frame, those that agree in most places first. A
  frame holds together, so they have to have a place in common."
  ([rules looks-of piece] (lays rules looks-of piece nil))
  ([rules looks-of piece goes-by]
   (->> (agreeing rules looks-of (update-vals piece place/shown) goes-by) (sort-by (comp - val)) (take 4) (mapv key))))

(defn lying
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
  [{:keys [rules] :as state} {:keys [frames size but with goes-by] :as level} id looks]
  (let [alike (into #{} (mapcat (fn [look] (mapcat #(get with %) (place-keys-of goes-by look)))) (vals looks))
        others (filterv (fn [[other frame]] (and (next (:looks frame)) (topology/same? rules (:rules frame)) (not= other id) (not= other but))) frames) all (reduce + 0 (map (comp :met :size val) others))
        begins (- (Math/log (/ (+ (double (count others)) 0.5) (+ (double (get size :stands 0)) 1.0)))) looks' (update-vals looks vector)]
    (sort-by (comp - first)
             (for [[other {:keys [table size] :as frame}] others :when (alike other) :let [prior (/ (Math/exp (- (+ begins (naming level :met all (:met size))))) (count table))]
                   shift (keys (agreeing rules (:looks frame) looks' goes-by))
                   :let [places (into {} (keep (fn [at] (let [there (topology/on rules at shift)] (when (contains? table there) [at there])))) (keys looks))
                         more (into {} (map (fn [[at there]] [at (/ (place/first-look state level (table there) (looks at)) (place/first-look state level nil (looks at)))])) places)]
                   :when (some #(> (double %) 1.0) (vals more))
                   :let [one {:prior prior :more more} [odds share] (composition/alone one)]]
               [odds share other shift places one]))))

(defn remembering
  "The state with `:lying` as a function that asks only once what may lie in a
  frame of a level, and `:saved` as one that asks only once what that saves."
  [state]
  (let [ask (memoize (fn [rules level id looks] (lying (assoc state :rules rules) level id looks)))]
    (assoc state :saved (memoize composition/saved) :tells (memoize composition/tells) :lying (fn [{:keys [rules]} level id looks] (ask rules (select-keys level [:frames :with :size :doubts :by-chance :goes-by :by-sharp :news :but]) id looks)))))

(defn- arranged
  "How much less surprising the places are that a frame shows for the first time,
  `now` {place look}, as other frames may lie there, by what it showed before. All
  that lie there tell it together (`composition`)."
  ^double [{:keys [lying saved] :as state} level id before now]
  (if (empty? now) 0.0 (double (first (saved (map peek (lying state level id (merge before now))) (set (keys now)))))))

(defn- first-looks-of
  "Active looks a place showed first (enriched by any missing sense present in row input looks, never row outcomes)."
  [goes-by rows]
  (let [firsts (keys (get rows [nil ::place/first]))]
    (if-not (some map? firsts)
      firsts
      (let [seen (into #{} (mapcat keys) firsts)
            extra (into {}
                        (for [[row] rows
                              :when (not= ::place/first (second row))
                              :let [l (first row)]
                              :when (map? l)
                              [s v] l
                              :when (and (not (contains? seen s))
                                         (<= 0.5 (double (get-in goes-by [s nil] 1.0))))]
                          [s v]))]
        (maximal-looks goes-by (if (seq extra) (map #(if (map? %) (merge extra %) %) firsts) firsts))))))

(defn alikes
  "The frames that a piece may belong to by what its places showed first, {id how
  many pieces of it are where this one is}. What came of signals there tells how
  well it fits. Did it name more frames as well, it would count twice."
  [{:keys [frames with goes-by]} role piece]
  (let [looks (into [] (mapcat (fn [[_ rows]] (first-looks-of goes-by rows))) piece)
        maps? (some map? looks)
        cands (into #{} (comp (mapcat senses/keys-of) (mapcat #(get with %))) looks)]
    (into {}
          (keep (fn [id]
                  (when-let [size (get-in frames [id :size role])]
                    (when (or (not maps?)
                              (let [there (mapcat (partial maximal-looks goes-by) (vals (get-in frames [id :looks])))]
                                (some (fn [a] (some #(senses/agree? a %) there)) looks)))
                      [id size]))))
          cands)))

(defn- fits
  "The frames a piece may belong to, and how it lies there: [[nats id shift] ..],
  with `:new` for a new one. They have the `rules` of the piece. `cost` tells how
  surprising the piece is in a frame, `laid` how it counts there, `said` what it
  takes to say that it is there, if a way led to it, and `ruled` which rules a new
  one has. How it `lies` by now is one of the ways."
  [{:keys [frames] :as level} rules cost role piece & [{:keys [said laid ruled lies]}]]
  (let [some-of (alikes level role piece) all (reduce + 0 (vals some-of)) laid (or laid (constantly piece))]
    (into [[(+ (double (cost level :new (laid :new nil) nil)) (double (if said (said :new nil) (naming level role all nil))) (double (or ruled 0.0))) :new nil]]
          (for [[id size] some-of :let [{:keys [table looks] :as frame} (frames id)]
                shift (if (= :stands role)
                        [nil]
                        (distinct (concat (when (= id (first lies)) [(second lies)]) (when (topology/same? rules (:rules frame)) (lays rules looks piece (:goes-by level))))))]
            [(+ (double (cost level id (laid id shift) shift)) (double (if said (said id shift) (+ (naming level role all size) (Math/log (count table)))))) id shift]))))

(declare in-frame taken-out)

(defn at-each "What came of signals at each place where a frame stands, the rows of each." [{:keys [where frames]} id] (map #(get-in where [% 3 spot]) (get-in frames [id :at])))

(defn standing
  "What may stand at a place that tells these rows if nothing is known but the frames there
  are, [[nats id] ..], and `:new` for what is none of them. `key` is what it was filed as
  itself, which is no proof."
  [state level key rows]
  (fits (taken-out level key) links-only (in-frame state nil) :stands {spot rows}))

(defn standing-cost "How surprising that is, whichever it is." ^double [state level key rows]
  (cond (empty? rows) 0.0
        (every? #(= ::place/first (second %)) (keys rows))
        (let [outs (when (= 1 (count rows)) (get rows [nil ::place/first]))
              [once times] (when (and outs (= 1 (count outs))) (first outs))]
          (if (and (= 1 times) (map? once) (senses/several? state))
            (place/first-only-cost state level once)
            (double ((in-frame state nil) level :new {spot rows} nil))))
        :else
        (let [costs (map first (standing state level key rows)) best (double (reduce min costs))]
          (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) costs))))))))

(defn in-frame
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
                                         (if other (double (place/place-cost state level to (partial other (topology/naming (:rules state)) at) (some->> known (resolved level) (place/together state)) (resolved level rows)))
                                             (let [each (if-let [by-id (:standing-each level)] (by-id id) (place/by-place (map #(place/together state %) (at-each level id))))] (place/of-all #(place/as-stands state level %1 (get each %1) %2) (place/together state rows)))))))
                                  0.0 piece))
          new (when other (place/all-found (reduce-kv (fn [m at rows] (let [at (topology/on rules at shift)] (if (contains? table at) m (assoc m at rows)))) {} piece)))]
      (if (or (empty? new) (and most (<= (double most) (- told (* (count new) (if (senses/several? state)
                                                                                 (reduce + 0.0 (map #(Math/log (inc (double (senses/how-many state %)))) (senses/of-place state)))
                                                                                 (Math/log (inc (double (senses/how-many state)))))))))) told
          (- told (arranged state level id (place/all-found table) new))))))

(defn- indexed
  "The memory with which frames have a look, `:with` {key #{id}}."
  [level id was now]
  (update level :with (fn [with]
                        (let [was (into #{} (comp (mapcat val) (mapcat senses/keys-of)) was)
                              now (into #{} (comp (mapcat val) (mapcat senses/keys-of)) now)]
                          (as-> with w
                            (reduce (fn [w k] (let [ids (disj (get w k) id)] (if (empty? ids) (dissoc w k) (assoc w k ids)))) w (remove now was))
                            (reduce (fn [w k] (update w k (fnil conj #{}) id)) w (remove was now)))))))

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

(defn taken-out [{:keys [where] :as level} key]
  (if-let [[id shift _ piece] (get where key)]
    (let [level (dissoc level :standing-each)
          less (fn [size] (if (= 1 (long (size (role key)))) (dissoc size (role key)) (update size (role key) dec))) level (-> level (update :where dissoc key) (update :size less)) left (less (get-in level [:frames id :size]))]
      (if (empty? left)
        (-> level (indexed id (get-in level [:frames id :looks]) {}) (update :frames dissoc id))
        (-> level (changed id (moved (get-in level [:frames id :rules]) piece shift) -1) (assoc-in [:frames id :size] left) (stands-at id key disj))))
    level))

(defn put-in "The level with a piece in a frame. If that is new it begins with these rules, and goes its own way from then on." [level key id shift piece rules]
  (let [id' (if (= id :new) (:next level) id) level (update-in level [:frames id' :rules] #(or % (topology/for-frame rules id'))) now (counted level key id shift piece)]
    (-> level (assoc-in [:where key] [id' shift piece now]) (update-in [:size (role key)] (fnil inc 0)) (cond-> (= id :new) (update :next inc))
        (changed id' (moved (get-in level [:frames id' :rules]) now shift) 1) (update-in [:frames id' :size (role key)] (fnil inc 0)) (stands-at id' key (fnil conj #{})))))

(defn entries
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
    (let [[row' rows] (way-in level from) came (fn [rows] (get (place/together state rows) (place/led-by row'))) known (came rows) cost (place/costs state)]
      (fn [id shift] (cost level known (came {row' {[:to id (topology/on (get-in level [:frames id :rules]) to shift)] 1}}) #(place/usually state (fn [_ [_ id]] (into-filed level id)) row %))))))

(defn- ruled "What it takes to say which rules a piece has that is in a new frame. What stands at a place has none." ^double [{:keys [state rules]} level key] (if (= :stands (role key)) 0.0 (which-rules state (rules-had level) (rules key))))

(defn filed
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
  (loop [[[key [id shift piece]] & more] (in-order (filter (comp mine? key) where)) level (assoc (merge (none) (odds level) (select-keys level [:goes-by :by-sharp :sense-order])) :whole level) out []]
    (if (nil? key) out
        (let [size (get-in level [:frames id :size (role key)]) rules (get-in frames [id :rules]) [_ _ _ to :as from] (get entry key)
              n (cond (nil? from) (reduce + 0 (vals (cond-> (alikes level (role key) piece) size (assoc id size))))
                      (< 1 (long (get (let [[row rows] (way-in level from)] (if (map? (first row)) (reduce-kv (fn [m [l s] outs] (if (and (map? l) (= s (second row))) (merge-with + m outs) m)) {} rows) (place/came rows row))) [:to id (topology/on rules to shift)] 0))) 0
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
    (if (every? (fn [[_key [_ _ piece now]]] (identical? piece now)) mine) level
        (reduce (fn [level [key [id shift piece]]] (put-in level key id shift piece (get-in frames [id :rules]))) (reduce taken-out level (map first mine)) mine))))

(defn- joined
  "Frames that are one after all are made one, as long as that helps. They have the
  same rules."
  [{:keys [cost entry mine?] :as asks} level]
  (let [mine (filter (comp mine? key) (:where level)) one-of (into {} (map (fn [[key [id shift]]] [id [key shift]])) mine) frames (select-keys (:frames level) (keys one-of)) size (fn [frame] (long (reduce + 0 (vals (:size frame)))))
        came (frequencies (map (comp first val) (remove (comp entry key) mine))) came #(get came % 0)
        ways (for [[j b] frames :let [[key own] (one-of j) cost (cost key own (:rules b)) alone (delay (cost (assoc level :but j) :new (:table b) nil))] [i a] frames :when (and (not= i j) (topology/same? (:rules a) (:rules b)) (<= (long (size b)) (long (size a)))) shift (lays (:rules a) (:looks a) (:table b) (:goes-by level))
                   :let [gain (together cost level (get-in level [:news (role key)]) came @alone [i a] [j b] shift)] :when (< 1.0e-9 (double gain))] [gain i j shift])
        all (delay (- (all-surprise asks level) 1.0e-9))
        now (first (for [[_ i j shift] (sort-by (comp - first) ways)
                         :let [now (told-again asks (reduce (fn [level [key [_ own piece]]] (put-in (taken-out level key) key i (topology/then (get-in frames [i :rules]) own shift) piece nil)) level (filter #(= j (first (val %))) (:where level))))] :when (< (all-surprise asks now) (double @all))]
                     now))]
    (if now (recur asks now) level)))

(defn- affected-component
  "Exact provenance-reachable connected component `[active-keys active-ids]` of `mine?` pieces
  from `dirty` (`{:keys #{...} :ids #{...} :looks #{...}}`), closed under frame membership,
  `:with` look overlap, and bidirectional `entry` link edges. Unrelated clean frames stay
  untouched and bitwise `identical?` through `settled`."
  [{:keys [where frames with]} entry mine? dirty]
  (let [all-mine (into #{} (filter mine?) (keys where))
        by-frame (reduce (fn [m k] (update m (first (get where k)) (fnil conj #{}) k)) {} all-mine)
        out-links (reduce-kv (fn [m to-k [from-k]]
                               (if (and (all-mine from-k) (all-mine to-k))
                                 (update m from-k (fnil conj #{}) to-k)
                                 m))
                             {} entry)
        seed-keys (into #{} (filter all-mine) (:keys dirty))
        seed-ids (-> (into #{} (filter #(contains? by-frame %)) (:ids dirty))
                     (into (map #(first (get where %))) seed-keys)
                     (into (for [lk (:looks dirty) id (get with lk) :when (contains? by-frame id)] id)))]
    (if (and (empty? seed-keys) (empty? seed-ids))
      [#{} #{}]
      (loop [ak seed-keys ai seed-ids seen-looks #{}]
        (let [ak1 (reduce (fn [s id] (into s (get by-frame id))) ak ai)
              ak2 (reduce (fn [s k]
                            (let [s (if-let [[from-k] (get entry k)]
                                      (if (all-mine from-k) (conj s from-k) s)
                                      s)]
                              (into s (get out-links k))))
                          ak1 ak1)
              ai1 (reduce (fn [s k] (conj s (first (get where k)))) ai ak2)
              new-looks (into #{}
                              (remove seen-looks)
                              (concat
                                (for [id ai1
                                      looks-at (vals (get-in frames [id :looks]))
                                      l looks-at
                                      lk (senses/keys-of l)]
                                  lk)
                                (for [k ak2
                                      :let [[_ _ piece] (get where k)]
                                      rows (vals piece)
                                      l (place/shown rows)
                                      lk (senses/keys-of l)]
                                  lk)))
              ai2 (reduce (fn [s lk]
                            (reduce (fn [s2 id] (if (contains? by-frame id) (conj s2 id) s2))
                                    s (get with lk)))
                          ai1 new-looks)]
          (if (and (= (count ak2) (count ak)) (= (count ai2) (count ai)))
            [ak2 ai2]
            (recur ak2 ai2 (into seen-looks new-looks))))))))

(defn settled
  "Asks for each of some pieces, those that are `:mine?`, where it belongs, as if
  it had not been filed, for their frames whether they are one, and how much what
  is alike is alike, which all others tell too. All is filed from nothing as well,
  and from each in a frame of its own: what was mixed up does not come apart one
  by one. What `stays?` is not asked where it belongs. It counts as all others do. If all of
  that is dearer, all stays where it was. How much holds is told by where all is then, every time.
  When `:dirty` is provided, restricts re-filing and merging strictly to the provenance-reachable
  connected component so unrelated frames stay bitwise `identical?`."
  [{:keys [mine? stays? rules entry dirty] :or {stays? #{}} :as asks} level]
  (let [asks (update asks :cost memoize)
        all-mine-cnt (if dirty (count (filter mine? (keys (:where level)))) 0)
        [active-keys _active-ids] (when dirty (affected-component level entry mine? dirty))]
    (cond
      (and dirty (empty? active-keys))
      (if (and (empty? (:ids dirty)) (empty? (:looks dirty)))
        level
        (let [others (telling (assoc asks :mine? (complement mine?)) level)]
          (learned level [others (telling asks level)])))

      (and dirty (< (count active-keys) all-mine-cnt))
      (let [active-mine? (fn [k] (and (mine? k) (contains? active-keys k)))
            clean-mine? (fn [k] (and (mine? k) (not (contains? active-keys k))))
            active-asks (assoc asks :mine? active-mine?)
            others (telling (assoc asks :mine? (complement mine?)) level)
            clean-tells (telling (assoc asks :mine? clean-mine?) level)
            learn-odds (fn [lvl] (learned lvl [others clean-tells (telling active-asks lvl)]))
            pieces (map (fn [[key [_ _ piece]]] [key piece])
                        (in-order (filter (fn [[key]] (and (active-mine? key) (not (stays? key)))) (:where level))))
            as-it-is (learn-odds level)]
        (if (empty? pieces)
          as-it-is
          (let [pass (fn [lvl] (joined active-asks (told-again active-asks (reduce (fn [lvl [key piece]] (filed active-asks lvl key piece)) lvl pieces))))
                same (fn [lvl] (into #{} (map set) (vals (group-by #(first (get-in lvl [:where %])) (map first pieces)))))
                from (fn [lvl] (loop [lvl lvl n 0] (let [now (learn-odds (pass lvl))] (if (or (= n 5) (= (same now) (same lvl))) now (recur now (inc n))))))
                empty-lvl (reduce taken-out level (map first pieces))
                apart (joined active-asks (learn-odds (reduce (fn [lvl [key piece]] (put-in lvl key :new nil piece (rules key))) empty-lvl pieces)))
                cands (mapv from [as-it-is (learn-odds empty-lvl) (learn-odds apart)])
                base-active (double (all-surprise active-asks as-it-is))
                better-cands (filterv (fn [cand]
                                        (and (not= (:where cand) (:where as-it-is))
                                             (< (double (all-surprise active-asks cand)) (- base-active 1.0e-9))))
                                      cands)]
            (if (empty? better-cands)
              as-it-is
              (second (reduce (fn [[best _ :as a] cand]
                                (let [cost (double (all-surprise asks cand))]
                                  (if (< cost (- (double best) 1.0e-9)) [cost cand] a)))
                              [(all-surprise asks as-it-is) as-it-is]
                              better-cands))))))

      :else
      (let [others (telling (assoc asks :mine? (complement mine?)) level)
            learn-odds (fn [lvl] (learned lvl [others (telling asks lvl)]))
            pieces (map (fn [[key [_ _ piece]]] [key piece]) (in-order (filter (fn [[key]] (and (mine? key) (not (stays? key)))) (:where level))))
            pass (fn [lvl] (joined asks (told-again asks (reduce (fn [lvl [key piece]] (filed asks lvl key piece)) lvl pieces))))
            same (fn [lvl] (into #{} (map set) (vals (group-by #(first (get-in lvl [:where %])) (map first pieces)))))
            from (fn [lvl] (loop [lvl lvl n 0] (let [now (learn-odds (pass lvl))] (if (or (= n 5) (= (same now) (same lvl))) now (recur now (inc n))))))
            as-it-is (learn-odds level)
            empty-lvl (reduce taken-out level (map first pieces))
            apart (joined asks (learn-odds (reduce (fn [lvl [key piece]] (put-in lvl key :new nil piece (rules key))) empty-lvl pieces)))]
        (second (reduce (fn [[best _ :as a] lvl] (let [cost (double (all-surprise asks lvl))] (if (< cost (- (double best) 1.0e-9)) [cost lvl] a)))
                        [(all-surprise asks as-it-is) as-it-is]
                        (map from [as-it-is (learn-odds empty-lvl) (learn-odds apart)])))))))
