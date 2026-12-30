(ns holon.columns.frame-generative
  "What a model of the world tells: the rules it has by now, where the agent may be, and what comes of a
  signal in thought (`generative-step`). Nothing here learns."
  (:require [holon.columns.composition :as composition]
            [holon.columns.frame-filing :refer [by-each ended how-likely if-never-asked in-all like told-last way ways-asked]]
            [holon.columns.frame-inference :refer [arrival as-shown asking at-moment by-now coming dearer evidence filled-in had-by in-groups in-the-dark? known-at led-to
                      lies likelier likely-looks may-show may-stand met name-now name-of named numbers piece-at place-of reaches shows-there step-to
                      tied-by to-learn told told-of unmet unseen-too unseen? ways-on]]
            [holon.columns.frame-memory :refer [alikes at-each lying resolved role row-there rules-of spot standing within]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.senses :as senses]
            [holon.free-energy :as fe]))

;; ------------------------------------------------------- what signals do, as rules

(defn- up-to-now
  "The state with what other places show by now that nobody saw, each way that it may be being a
  guess (`by-now`), with what was seen there last, `:unseen`, and all that was `:seen` at all. How
  likely it is none of those that are asked is `:unsaid`. If the agent is in the dark each has what it `:shows` there."
  [{:keys [guesses most] :as state}]
  (if-not (some (fn [{:keys [frame at last supposed] :as guess}]
                  (or (in-the-dark? guess) (seq supposed)
                      (some (fn [[place v]]
                              (and (or (nil? v) (place/since v))
                                   (not (and (in-the-dark? guess) (= [frame at] place)))))
                            last)))
                guesses)
    state
    (let [here? (fn [{:keys [frame at] :as guess} place] (and (in-the-dark? guess) (= [frame at] place)))
          open (fn [{:keys [last supposed] :as guess}] (filter #(and (unseen? guess %) (not (here? guess %))) (distinct (concat (keys last) (keys supposed)))))
          seen-last (fn [guess place] (let [was (get-in guess [:last place])] (if (place/since was) (:was was) was))) as-seen (fn [guess place look] (update guess :last #(if look (assoc % place look) (dissoc % place))))
          ;; where the agent only was in the dark there is nothing to tell if that shows what it is known to
          as-ever? (fn [guess place look]
                     (let [{:keys [since] :as was} (get-in guess [:last place]) was (:was was)
                           known (when-not was (not-empty (set (keys (get (known-at state place) [nil ::place/first])))))]
                       (and (= [unseen-too] since)
                            (= #{look} (cond was #{was} known known :else @(:told (arrival state (as-seen guess place nil) place)))))))
          as (fn [guess place] (for [[then p] (likelier (by-now state guess place)) :let [was (seen-last guess place) look (first (get-in then [:supposed place])) then (-> then (update :cost - (Math/log (double p))) (update :supposed dissoc place))]]
                                 (if (as-ever? guess place look) (as-seen then place was) (-> then (assoc-in [:unseen place] was) (as-seen place look) (cond-> (not= [unseen-too] (place/since (get-in guess [:last place]))) (update :reached (fnil conj #{}) place))))))
          shows (fn [{:keys [frame at supposed] :as guess}] (let [here [frame at]] (-> guess (assoc :shows (if-let [[look] (get supposed here)] {look 1.0} (shows-there state guess here))) (as-seen here (seen-last guess here)) (update :supposed dissoc here))))
          now (vec (take most (sort-by :cost (mapcat (fn [guess] (reduce (fn [ways place] (take most (sort-by :cost (mapcat #(as % place) ways)))) [(assoc guess :seen (select-keys guess [:rows :usual]))] (open guess))) guesses))))
          state (assoc state :guesses (mapv #(cond-> % (in-the-dark? %) shows) now))
          first-at (numbers state)]
      (assoc state :first-at first-at :unsaid (max 0.0 (- 1.0 (Math/exp (- (evidence guesses) (evidence now)))))))))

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
  (let [rules (rules-of state id) names (topology/naming rules) state (assoc state :usual usual :rules rules) known (known-at state place) rows (or (get rows place) (when-let [look (some-> known place/found)] {[nil ::place/first] {look 1}}))
        usual (place/usual-of state usual rules rows) named (assoc state :usual usual :rules names) by-odds (fn [all ids] (zipmap ids (fe/belief (map (comp - first) all)))) may-stand-now (delay (let [all (standing named (:memory before) nil (place/plain rows))] (by-odds all (map second all))))
        likes (when known (may-stand state names place)) may-be (delay (by-odds (place/once-came named (:memory before) likes (place/plain (place/untried (into #{} (map place/bare) (keys (place/parted state known))) (place/parted state rows)))) (map peek likes)))]
    (for [{:keys [of] :as rule} (place/place-rules state memory {:to (led-to state said place) :other #(nats names usual %) :known known :alike #(alike names usual place %) :likes (for [[_ rows id] likes :when (not= :new id)] [(delay (@may-be id)) id rows])
                                                                       :standing (for [id (keys (alikes (:memory before) :stands {spot rows}))] [(delay (@may-stand-now id)) id (at-each (:memory before) id)])} rows asked?)
          rule (reduce-kv (fn [rules [_ moment] looks] (for [rule rules look looks] (assoc-in rule [:guard :there (at-moment state guess moment)] (update-vals (senses/shown state look) hash-set)))) [(update rule :guard dissoc :there)] (get-in rule [:guard :there]))]
      (cond-> rule (nil? of) (assoc-in [:guard :at] #{place})))))

(defn- rules-given
  "What the signals that are given at a place do by a guess, or one of them if it is named, as
  rules: there, and at other places. That asks for what is `:there`, and tells of no place but
  these two. It goes by what was `:seen`, and not by what is only supposed."
  [{:keys [together ties rules-cache] :as state} guess [id :as place] & [signal]]
  (if (or (nil? rules-cache) (seq ties) (some? (:seen guess)))
    (let [guess (merge guess (:seen guess)) asked? #(if signal (= signal %) (not (place/from? %)))]
      (concat (rules-there state guess place asked?)
              (for [[kind at done there by] (tied-by state guess) :when (and (= :does kind) (= at place) (asked? done)) rule (rules-there state guess there #{by})]
                (-> rule (assoc :signal done) (update :guard #(-> (dissoc % :shows) (assoc :at #{place}) (assoc-in [:there there] (:shows %)))) (dissoc :of) (update :effects (partial mapv #(assoc % :target there)))))))
    (let [t (together place) rows (get-in guess [:rows place])
          k [id (when t place) rows (:usual guess) signal]]
      (if-let [e (find @rules-cache k)]
        (val e)
        (let [asked? #(if signal (= signal %) (not (place/from? %)))
              v (vec (rules-there state guess place asked?))]
          (vswap! rules-cache assoc k v)
          v)))))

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
        such (fn [{:keys [shows]}] (into #{} (filter #(true? (place/holds? {:shows shows} {:shows (senses/shown state %)}))) (if (senses/several? state) (keys (get-in state [:looks :looks])) (range (senses/how-many state)))))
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

(defn- apart "What a place may show, {look p}, as so many as it takes to tell each, [{look p} ..]: if several senses tell the look no two can be told together." [state looks] (if (senses/several? state) (map (partial into {}) (partition 1 looks)) [looks]))

(defn place-belief
  "Where the agent may be, [{:place :weight :reading :features :overlay} ..], the weights
  adding up to one. There is one for each guess, its `:reading`, as two of them may have the
  agent at one place and not think the same of it, and for each way to explain what was sensed
  (`explanations`). `:features` tells how likely what is shown now, {sense {look p}}, by the
  place or by the agent. If the agent is in the dark that is what the place would show, and if several senses tell of that there is one
  for each look. If a sense of the agent tells nothing now there is one for each that it may have. The `:overlay` has what has changed since that was not sensed yet: what
  other `:places` show, {place {sense look}}, which of them are `:unseen` since something was done
  there, #{place ..}, and what the `:agent` shows. Where the agent only was in the dark there may be no way to call it,
  then nothing is told of it. What was too unlikely
  to be asked, or to be followed, has no `:place`. Nor has anything as long as nothing was seen in a visit."
  [state]
  (vec (for [{:keys [reading weight state called] {:keys [frame at last unseen reached shows] :as guess} :guess} (readings state)
             looks (if guess (apart state (or shows (filled-in state guess [frame at]))) [{}]) [has q] (or (:mine guess) [[nil 1.0]]) :let [p (* (double q) (double (reduce + 0.0 (vals looks))))] :when (or (nil? guess) (pos? p))]
         (if-not guess {:place nil :weight weight :features {} :overlay {}}
                 (let [with-name (fn [place] (let [name (called place)] (when (every? some? name) name))) reached (into #{} (keep with-name) reached)
                       changed (into {} (keep (fn [[place was]] (when-let [name (when (not= was (get last place)) (with-name place))] [name (senses/shown state (last place))]))) unseen)]
                   {:place (called [frame at]) :weight (* (double weight) p) :reading reading
                    :features (merge (senses/features state (update-vals looks #(/ (* (double q) (double %)) p))) (update-vals (or has (peek (peek (:trail state)))) #(hash-map % 1.0)))
                    :overlay (cond-> {} has (into (when-let [other (not-empty (into {} (remove (partial contains? (set (told-last state (:trail state))))) has))] {:agent other})) (seq changed) (assoc :places changed) (seq reached) (assoc :unseen reached))})))))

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

(defn- touches-met?
  "Whether `to` is a known place of `frame`, or one step by its rules from one."
  [state guess frame met-set to]
  (or (contains? met-set to)
      (let [rules (rules-of state frame) shown (as-shown state guess frame)]
        (boolean (some (fn [sig]
                         (let [nxt (topology/leads shown to sig)]
                           (and (vector? nxt) (contains? met-set nxt))))
                       (:names rules))))))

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
        leading (fn [guess place nats link?] (let [shows (shows-there state guess place) row (if (senses/several? state) (coming state guess place (senses/of-place state)) (coming guess place))] [place (by nats shows) link? signal (to-learn state guess place row (in-groups n shows))]))
        met-set (met state guess frame)
        track-to? (and (vector? to) (or (contains? met-set to) (contains? met-set at) (touches-met? state guess frame met-set to)))
        on (when track-to? (let [went (assoc (told state guess row :step [own-row :step] 0.0) :at to)]
                             [(leading went [frame to] (+ (double (nats :step nil)) (if (contains? met-set to) 0.0 (- (double (:cost (unmet state went))) (double (:cost went))))) false)]))
        links (when (some vector? (concat (keys (place/came-of state ((:known state) place) row)) (keys (place/came-of state (get-in guess [:rows place]) row))))
                (let [{:keys [each known none left]} (ways-on state guess row to)]
                  (for [[_ id at :as out] (filter vector? (keys known)) :let [[ats p] (each id) there [id at]] :when (and (contains? ats at) (not (none there)))]
                    (leading guess there (nats out (* (double p) (double left))) true))))
        stays (likely-looks state (told-of state guess place row) #(nats % nil)) sum (fn [looks] (double (reduce + 0.0 (vals looks)))) went (mapv (comp sum second) (concat on links))]
    {:teaches (to-learn state guess place row (concat (in-groups n stays) (map #(vector % 1) (conj went (- 1.0 (sum stays) (double (reduce + 0.0 went)))))))
     :ways (cond-> (concat [[place stays nil signal]] on links)
             (and (recalled signal) (empty? (place/came-of state (get-in guess [:rows place]) row))) (led-as-recalled (recalled signal) #(shows-there state guess %)))
     :told? (not= :unknown to)}))

(defn- as-may-be
  "What the agent may show after a signal by a guess, one after the other as each depends on
  what it had, and on what else is asked for, in `all`: [[guess {sense look} how-likely teaches] ..],
  with what it teaches to see that."
  [{:keys [had] :as state} {:keys [frame at last] :as guess} signal all]
  (let [sev? (senses/several-own? state)]
    (reduce (fn [ways sense]
              (let [was (get had sense)]
                (for [[guess gets p teaches] ways
                      :let [place [frame at]
                            now-own (when sev? (into {} (for [[s v] gets :when (not= :other v)] [[::place/now s] v])))
                            own-row (place/row [(last place) sense was] signal (merge (dissoc all sense) now-own))
                            row (row-there own-row (lies guess))
                            shows (may-show state guess sense was row (dearer state guess place row))
                            more (to-learn state guess place row (in-groups (senses/how-many state sense) shows))]
                      [look likely] shows :when (pos? (double likely))]
                  [(told state guess row look [own-row look] 0.0) (assoc gets sense look) (* (double p) (double likely)) (mapv + teaches more)])))
            [[guess {} 1.0 (vec (repeat (:tries state) 0.0))]] (senses/in-order (keys had)))))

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
                     [look r] (if was (likely-looks state (conj (into (place/shown (get-in guess [:rows place])) (place/shown (known place))) was) (let [nats (dearer state guess place [was signal])] #(nats % nil))) {nil 1.0})]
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
  [{:keys [guesses log trail outcomes ties its-own] :as state} belief signal]
  (let [now (told-last state trail) by (way state)
        no-outcomes? (empty? outcomes) no-ties? (empty? ties) no-own? (empty? its-own)
        tries (long (:tries state)) empty-teaches (vec (repeat tries 0.0))
        effect-rules (memoize (fn [k at sig] (vec (filter :effects (rules-given state (nth guesses k) at sig)))))]
    (for [{:keys [place weight reading features overlay recalled]} belief
          :let [[moment k _ afresh?] reading _ (when-not (= moment (dec (count log))) (throw (ex-info "This belief is of another moment" {:reading reading :now (dec (count log))})))
                base (if recalled (with-recalled state (nth guesses k) (:places recalled)) (nth guesses k))
                at (named state base place)
                had (if (seq (:agent overlay)) (merge now (:agent overlay)) now)
                state (assoc state :had had)
                ov-places (:places overlay)
                changed (if (seq ov-places) (into {} (map (fn [[ref shown]] [(named state base ref) (senses/look-of state shown)])) ov-places) {})
                ov-unseen (:unseen overlay)
                unseen (if (seq ov-unseen) (into #{} (map #(named state base %)) ov-unseen) #{})]
          :when at [look p] (senses/looks-of state features) :when (pos? (double p))
          [guess changed o] (let [img (imagined base at afresh? changed look)] (if no-ties? [[img changed 1.0]] (asked-for state img changed signal)))
          :let [[all] (if (and no-ties? no-own?) [had] (had-by state guess signal)) brings (if no-outcomes? {} (will-bring state guess signal all))]
          [before gets q more] (if (empty? had) [[guess {} 1.0 empty-teaches]] (as-may-be state guess signal all))
          :let [reached (if no-ties? {} (reaches state before :does signal))]
          [guess changed r] (if (empty? reached) [[before changed 1.0]] (done-elsewhere state base before changed reached))
          :let [alone? (or (empty? reached) (not-any? unseen (keys reached)))
                lr (if (:links recalled) (links-recalled state base (:links recalled) at (merge (senses/shown state look) had)) {})
                {:keys [ways told? teaches]} (foretold (assoc state :had all) guess signal lr)
                others (fn [{:keys [last]}] (fn [place] (some->> (last place) (senses/shown state))))
                whole (/ 1.0 (max 1.0e-9 (double (reduce + 0.0 (mapcat (comp vals second) ways)))))
                holding (delay (let [er (effect-rules k at (nth (first ways) 3))]
                                 (if (empty? er) []
                                     (filterv #(true? (place/holds? (:guard %) {:at at :shows (senses/shown state look) :agent had :there (others before)})) er))))]
          [there looks link? signal then] ways
          :let [stays? (nil? link?) afresh? (or afresh? (and link? (topology/renames? (lies base)))) changed (if stays? changed (left-behind state base changed at look)) unseen (if (empty? reached) (disj unseen there) (disj (into unseen (keys reached)) there)) cell (peek place)]
          looks (apart state looks) :let [look (when (senses/several? state) (key (first looks))) sum (double (reduce + (vals looks)))] :when (pos? sum)]
      [(cond-> [by k (boolean afresh?) there changed unseen gets look] recalled (conj recalled)) (* (double weight) (double p) (double o) (double q) (double r) sum) (update-vals looks #(/ (double %) sum)) (and told? alone?) (cond (not stays?) (if (vector? cell) (update cell 1 conj signal) [cell [signal]]) (vector? cell) cell)
       (if (and (not stays?) (empty? gets) (empty? reached)) () (applied @holding gets stays? (others guess)))
       brings (if (zero? tries) [] (cond->> (mapv #(* whole (+ (double %1) (double %2))) teaches more) then (mapv + then))) whole])))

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
  [{:keys [log outcomes] :as state} belief signal {:keys [hypotheses tries] :or {tries 1}}]
  (let [tries (long tries) no-outcomes? (empty? outcomes) asked (as-asked state) all (reduce + 0.0 (map :weight belief))
        ways (if (and (= 1 (count belief)) (:place (first belief)))
               (let [h (first belief) by (nth (:reading h) 2)
                     st-by (or (asked by) (throw (ex-info "This belief explains what was sensed in a way that is not followed any more" {:way by})))]
                 (vec (ahead (assoc st-by :tries tries) belief signal)))
               (let [states (update-vals asked #(assoc % :tries tries))]
                 (vec (for [[by belief] (group-by (comp #(nth % 2) :reading) (filter :place belief))
                            way (ahead (or (states by) (throw (ex-info "This belief explains what was sensed in a way that is not followed any more" {:way by}))) belief signal)]
                        way))))
        by-name (memoize (fn [by k place] (let [{:keys [first-at guesses] :as st} (asked by)] (name-of st (nth guesses k) (first-at k) place nil))))
        names (reduce (fn [names [[by k _ there] _ _ _ name]] (if (and name (not (names [by k there]))) (assoc names [by k there] name) names)) {} ways)
        by-weight (fn [weight likely] (update-vals likely #(* (double weight) (double %)))) sum (fn [some] (double (reduce + 0.0 some)))
        same (reduce (fn [m [[by k :as is] weight looks _ _ rules brings]]
                       (update m is (fn [[w known applied brought]]
                                      [(+ (double (or w 0.0)) (double weight))
                                       (if known (merge-with + known (by-weight weight looks)) (by-weight weight looks))
                                       (if (seq rules) (into (or applied #{}) (map #(:rule-id (called-by % (partial by-name by k)))) rules) (or applied #{}))
                                       (if no-outcomes? {} (mixed [[1.0 (or brought {})] [weight brings]]))])))
                     {} (filter (fn [[_ weight]] (pos? (double weight))) ways))
        kept (cond->> (sort-by (fn [[_ [weight]]] (- (Math/round (* 1.0e9 (Math/log (double weight)))))) same) hypotheses (take hypotheses)) ; rounding is not to tell which of two alike comes first
        untold (sum (map second (remove #(nth % 3) ways)))
        open (- (double all) (sum (map (comp first val) kept)))
        empty-brought {:outcome-dist {} :parameter-novelty {}}
        st-t (assoc state :tries tries)
        ;; what nothing tells of where it leads is what is missing of all that the signal brings
        brings-then (when-not no-outcomes?
                      (let [whole (map (fn [[_ weight _ _ _ _ brings _ whole]] [(* (double weight) (double whole)) brings]) ways)
                            usual (by-usual st-t signal)]
                        (if (< open (* 1.0e-9 (double all))) [1.0 usual]
                            [open (mixed (concat whole [[(- (double all) (sum (map first whole))) usual]] (map (fn [[_ [_ _ _ brought]]] [-1.0 brought]) kept)))])))]
    {:hypotheses (conj (mapv (fn [[[by k afresh? place changed unseen gets _ recalled] [weight looks rules brought]]]
                               (let [{:keys [first-at trail] :as st} (asked by) now (told-last st trail) ref (fn [place] (name-of st (nth (:guesses st) k) (first-at k) place (names [by k place])))
                                     gets-new (if (seq gets) (into {} (remove (fn [[sense look]] (= look (get now sense)))) gets) {})]
                                 (cond-> (merge {:place (ref place) :weight (/ (double weight) (double all)) :reading (cond-> [(dec (count log)) k by] afresh? (conj true))
                                                 :features (merge (senses/features st (update-vals looks #(/ (double %) (double weight)))) (update-vals gets #(hash-map % 1.0)))
                                                 :overlay (cond-> {} (seq changed) (assoc :places (into {} (map (fn [[place look]] [(ref place) (senses/shown st look)])) changed)) (seq unseen) (assoc :unseen (into #{} (map ref) unseen)) (seq gets-new) (assoc :agent gets-new)) :applied-rules rules}
                                                (if no-outcomes? empty-brought (as-brought st-t weight brought)))
                                   recalled (assoc :recalled recalled)))) kept)
                       (merge {:place nil :applied-rules #{} :weight (max 0.0 (/ open (double all))) :features {} :overlay {}}
                              (if no-outcomes? empty-brought (apply as-brought st-t brings-then))))
     :transition-novelty (if (zero? tries) [] (mapv (fn [n] (/ (sum (map (fn [[_ weight _ _ _ _ _ teaches]] (* (double weight) (double (nth teaches n)))) ways)) (double all))) (range tries)))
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

(defn- place-senses
  "The senses that tell of places in `state` when several do: those present at most moments in `:log`
  and going by the place (`nil >= 0.5` in `:goes-by`). Falls back to all place senses if none qualify."
  [{:keys [log memory] :as state}]
  (let [all (senses/of-place state)
        told (keep #(not-empty (select-keys (nth % 2) all)) log)
        freq (frequencies (mapcat keys told))
        n (count told)
        goes-by (:goes-by memory)
        active (filterv (fn [s]
                          (and (or (zero? n) (<= n (* 2 (long (get freq s 0)))))
                               (<= 0.5 (double (get-in goes-by [s nil] 1.0)))))
                        all)]
    (if (seq active) active all)))

(defn outline
  "How many places each frame has, if it has more than one. If all is at one
  place, those are the looks it shows."
  [state]
  (let [state (ended state)
        several? (senses/several? state)
        active (when several? (place-senses state))
        shown-count (fn [looks-set]
                      (if-not (and several? (some map? looks-set))
                        (count looks-set)
                        (let [proj (into #{} (keep #(not-empty (select-keys % active))) looks-set)
                              sub? (fn [a] (some (fn [b] (and (< (count a) (count b)) (every? (fn [[k v]] (= v (get b k))) a))) proj))]
                          (count (remove sub? proj)))))]
    (vec (sort (remove #{1} (for [{:keys [looks]} (vals (get-in state [:memory :frames]))]
                              (if (next looks) (count looks) (shown-count (first (vals looks))))))))))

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
