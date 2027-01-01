(ns holon.columns.frame-generative
  "What a model of the world tells: the rules it has by now, where the agent may be, and what comes of a
  signal in thought (`generative-step`). Nothing here learns."
  (:require [holon.columns.composition :as composition]
            [holon.columns.frame-filing :refer [by-each ended how-likely if-never-asked in-all like told-last way ways-asked]]
            [holon.columns.frame-inference :refer [arrival as-shown asking at-moment by-now coming dearer evidence filled-in had-by in-groups in-the-dark? known-at led-to
                      lies likelier likely-looks may-show may-stand met name-now name-of named numbers piece-at place-of reaches shows-there step-to
                      tied-by to-learn told told-of unmet unseen-too unseen? ways-on]]
            [holon.columns.frame-memory :refer [alikes at-each lying resolved role row-there rules-of spot standing taken-out within]]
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
  [{:keys [guesses most up-to-now-cache] :as state}]
  (if-not (some (fn [{:keys [frame at last supposed] :as guess}]
                  (or (in-the-dark? guess) (seq supposed)
                      (some (fn [[place v]]
                              (and (or (nil? v) (place/since v))
                                   (not (and (in-the-dark? guess) (= [frame at] place)))))
                            last)))
                guesses)
    state
    (let [hit (when up-to-now-cache
                (let [c @up-to-now-cache]
                  (when (and c
                             (identical? guesses (nth c 0))
                             (= most (nth c 1))
                             (identical? (:cells state) (nth c 2))
                             (identical? (:moments state) (nth c 3))
                             (identical? (:trail state) (nth c 4)))
                    (nth c 5))))]
      (if hit
        (assoc state :guesses (nth hit 0) :first-at (nth hit 1) :unsaid (nth hit 2))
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
              gs' (mapv #(cond-> % (in-the-dark? %) shows) now)
              state (assoc state :guesses gs')
              first-at (numbers state)
              unsaid (max 0.0 (- 1.0 (Math/exp (- (evidence guesses) (evidence now)))))]
          (when up-to-now-cache
            (vreset! up-to-now-cache [guesses most (:cells state) (:moments state) (:trail state) [gs' first-at unsaid]]))
          (assoc state :first-at first-at :unsaid unsaid))))))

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

(defn- rules-there-effects
  "Unweighted `:effects` rules matching `(filter :effects (rules-there ...))` without running
  `standing`, `may-stand`, `once-came`, or `told-apart` cost evaluations."
  [{:keys [before rules-cache] :as state} {:keys [usual rows] :as guess} [id :as place] asked?]
  (let [rules (rules-of state id)
        state (assoc state :usual usual :rules rules)
        known (known-at state place)
        rows (or (get rows place) (when-let [look (some-> known place/found)] {[nil ::place/first] {look 1}}))
        bm (:memory before)
        taken-id (when known (first (get-in bm [:where place])))
        likes (when known
                (if rules-cache
                  (let [lk [::eff-likes place]]
                    (if-let [e (find @rules-cache lk)]
                      (val e)
                      (let [likes-lvl (taken-out bm place)
                            v (vec (for [lid (keys (alikes likes-lvl :stands {spot (place/plain known)}))]
                                     [lid (vec (at-each likes-lvl lid))]))]
                        (vswap! rules-cache assoc lk v)
                        v)))
                  (let [likes-lvl (taken-out bm place)]
                    (for [lid (keys (alikes likes-lvl :stands {spot (place/plain known)}))]
                      [lid (at-each likes-lvl lid)]))))
        st-groups (for [sid (keys (alikes bm :stands {spot rows}))]
                    [sid (at-each bm sid)])]
    (for [{:keys [of] :as rule} (place/place-effect-rules state {:known known :likes likes :standing st-groups :taken-id taken-id} rows asked?)
          rule (reduce-kv (fn [rules [_ moment] looks]
                            (for [rule rules look looks]
                              (assoc-in rule [:guard :there (at-moment state guess moment)] (update-vals (senses/shown state look) hash-set))))
                          [(update rule :guard dissoc :there)]
                          (get-in rule [:guard :there]))]
      (cond-> rule (nil? of) (assoc-in [:guard :at] #{place})))))

(defn- effect-rules-given
  "Unweighted `:effects` rules for `ahead` (`:applied-rules`), matching `(filter :effects (rules-given ...))`."
  [{:keys [together ties rules-cache] :as state} guess place signal]
  (if (or (nil? rules-cache) (seq ties) (some? (:seen guess)))
    (let [guess (merge guess (:seen guess)) asked? #(= signal %)]
      (vec (concat (rules-there-effects state guess place asked?)
                   (for [[kind at done there by] (tied-by state guess) :when (and (= :does kind) (= at place) (asked? done))
                         rule (rules-there-effects state guess there #{by})]
                     (-> rule (assoc :signal done) (update :guard #(-> (dissoc % :shows) (assoc :at #{place}) (assoc-in [:there there] (:shows %)))) (dissoc :of) (update :effects (partial mapv #(assoc % :target there))))))))
    (let [[id] place t (together place) rows (get-in guess [:rows place])
          uk (when (senses/several? state) (place/any-by-keys (:usual guess)))
          k [::eff id (when t place) rows uk signal]]
      (if-let [e (find @rules-cache k)]
        (val e)
        (let [v (vec (rules-there-effects state guess place #(= signal %)))]
          (vswap! rules-cache assoc k v)
          v)))))

(defn- rules-given
  "What the signals that are given at a place do by a guess, or one of them if it is named, as
  rules: there, and at other places. That asks for what is `:there`, and tells of no place but
  these two. It goes by what was `:seen`, and not by what is only supposed."
  [{:keys [together ties rules-cache] :as state} guess place & [signal]]
  (if (or (nil? rules-cache) (seq ties) (some? (:seen guess)))
    (let [guess (merge guess (:seen guess)) asked? #(if signal (= signal %) (not (place/from? %)))]
      (concat (rules-there state guess place asked?)
              (for [[kind at done there by] (tied-by state guess) :when (and (= :does kind) (= at place) (asked? done)) rule (rules-there state guess there #{by})]
                (-> rule (assoc :signal done) (update :guard #(-> (dissoc % :shows) (assoc :at #{place}) (assoc-in [:there there] (:shows %)))) (dissoc :of) (update :effects (partial mapv #(assoc % :target there)))))))
    (let [[id] place t (together place) rows (get-in guess [:rows place])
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
  ([state guess signal recalled] (foretold state guess signal recalled nil nil))
  ([{:keys [had] :as state} {:keys [frame at last] :as guess} signal recalled pre-to pre-met]
   (let [place [frame at] own-row (place/row (last place) signal had) [to] (or pre-to (step-to state guess signal)) [_ signal :as row] (row-there own-row (lies guess)) nats (dearer state guess place row) n (senses/how-many state)
         learn? (pos? (long (:tries state 1)))
         by (fn [nats looks] (update-vals looks #(* (Math/exp (- (double nats))) (double %))))
         leading (fn [guess place nats link?]
                   (let [shows (shows-there state guess place)]
                     [place (by nats shows) link? signal
                      (when learn?
                        (let [row (if (senses/several? state) (coming state guess place (senses/of-place state)) (coming guess place))]
                          (to-learn state guess place row (in-groups n shows))))]))
         met-set (or pre-met (met state guess frame))
         track-to? (and (vector? to) (or (contains? met-set to) (contains? met-set at) (touches-met? state guess frame met-set to)))
         on (when track-to? (let [went (assoc (told state guess row :step [own-row :step] 0.0) :at to)]
                              [(leading went [frame to] (+ (double (nats :step nil)) (if (contains? met-set to) 0.0 (- (double (:cost (unmet state went))) (double (:cost went))))) false)]))
         links (when (some vector? (concat (keys (place/came-of state ((:known state) place) row)) (keys (place/came-of state (get-in guess [:rows place]) row))))
                 (let [{:keys [each known none left]} (ways-on state guess row to)]
                   (for [[_ id at :as out] (filter vector? (keys known)) :let [[ats p] (each id) there [id at]] :when (and (contains? ats at) (not (none there)))]
                     (leading guess there (nats out (* (double p) (double left))) true))))
         stays (likely-looks state (told-of state guess place row) #(nats % nil)) sum (fn [looks] (double (reduce + 0.0 (vals looks)))) went (mapv (comp sum second) (concat on links))]
     {:teaches (if learn? (to-learn state guess place row (concat (in-groups n stays) (map #(vector % 1) (conj went (- 1.0 (sum stays) (double (reduce + 0.0 went))))))) [])
      :ways (cond-> (concat [[place stays nil signal]] on links)
              (and (recalled signal) (empty? (place/came-of state (get-in guess [:rows place]) row))) (led-as-recalled (recalled signal) #(shows-there state guess %)))
      :told? (not= :unknown to)})))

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
  ([state guess changed place look] (left-behind state guess changed place look nil))
  ([state {:keys [last unseen] :as guess} changed place look told-cache]
   (let [was (get last place)
         told (when-not was
                (if told-cache
                  (if-let [e (find @told-cache place)]
                    (val e)
                    (let [t @(:told (arrival state guess place))]
                      (vswap! told-cache assoc place t)
                      t))
                  @(:told (arrival state guess place))))]
     (if (or (= look was (if unseen (get unseen place look) look))
             (and (nil? was) (= told (if (senses/unmet? look) #{} #{look}))))
       (if (contains? changed place) (dissoc changed place) changed)
       (assoc changed place look)))))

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

(defn- ahead-link-targets [rows]
  (when (seq rows)
    (reduce-kv (fn [s _ outs]
                 (reduce-kv (fn [s o _]
                              (if (vector? o)
                                (let [t (subvec o 1)]
                                  (if s (conj s t) #{t}))
                                s))
                            s outs))
               nil rows)))

(defn- ahead-ft-box
  "Gets or initializes the per-`guesses` cache box for `ahead`, hoisting helper fns across calls."
  [{:keys [guesses ties foretold-cache its-own usual-id-cache] :as state} sev?]
  (when foretold-cache
    (let [c @foretold-cache]
      (if (and c (identical? guesses (:guesses c)))
        c
        (let [no-ties? (empty? ties)
              nm-cache (volatile! {})
              tb-cache (when-not no-ties? (volatile! {}))
              rc-cache (when-not no-ties? (volatile! {}))
              lk-cache (volatile! {})
              er-cache (volatile! {})
              st-cache (volatile! {})
              l0-cache (volatile! {})
              ki-cache (volatile! {})
              known-fn (:known state)
              together-fn (:together state)
              single-s0 (when (and (not sev?) (empty? its-own))
                          (let [po (:place-order-all state)]
                            (if (seq po) (nth po 0) (first (senses/of-place state)))))
              named-at (fn [k base ref]
                         (let [nk [k ref]]
                           (if-let [e (find @nm-cache nk)]
                             (val e)
                             (let [v (named state base ref)]
                               (when (> (count @nm-cache) 8192) (vreset! nm-cache {}))
                               (vswap! nm-cache assoc nk v)
                               v))))
              tied-by-of (when-not no-ties?
                           (fn [k]
                             (if-let [e (find @tb-cache k)]
                               (val e)
                               (let [v (vec (tied-by state (nth guesses k)))]
                                 (vswap! tb-cache assoc k v)
                                 v))))
              reaches-map-of (when-not no-ties?
                               (fn [k]
                                 (if-let [e (find @rc-cache k)]
                                   (val e)
                                   (let [v (reduce (fn [m [as place done there by]]
                                                     (assoc-in m [[as place done] there] by))
                                                   {} (tied-by-of k))]
                                     (vswap! rc-cache assoc k v)
                                     v))))
              reaches-at (when-not no-ties?
                           (fn [k _afresh? g kind sig]
                             (let [rm (reaches-map-of k)]
                               (if (empty? rm)
                                 {}
                                 (or (get rm [kind [(:frame g) (:at g)] (topology/called (lies g) sig)]) {})))))
              k-info-of (fn [k]
                          (if-let [e (find @ki-cache k)]
                            (val e)
                            (let [g (nth guesses k)
                                  u-uid (if usual-id-cache
                                          (place/usual-uid usual-id-cache (:usual g))
                                          (:usual g))
                                  [asks-by-at does-by-at]
                                  (if no-ties?
                                    [nil nil]
                                    (let [rm (reaches-map-of k)]
                                      (if (empty? rm)
                                        [nil nil]
                                        (reduce-kv
                                          (fn [[am dm] [kind pl done] m]
                                            (cond (= :asks kind) [(assoc-in (or am {}) [pl done] m) dm]
                                                  (= :does kind) [am (assoc-in (or dm {}) [pl done] m)]
                                                  :else [am dm]))
                                          [nil nil] rm))))
                                  info {:base g :u-uid u-uid
                                        :asks-by-at asks-by-at :does-by-at does-by-at
                                        :met-c (volatile! {}) :glks-c (volatile! {})
                                        :uh-c (volatile! {}) :told-c (volatile! {})}]
                              (vswap! ki-cache assoc k info)
                              info)))
              known-link-targets (fn [at]
                                   (let [m @lk-cache]
                                     (if-let [e (find m at)]
                                       (val e)
                                       (let [v (ahead-link-targets (when known-fn (known-fn at)))]
                                         (vswap! lk-cache assoc at v)
                                         v))))
              effect-rules (fn [k at sig]
                             (let [g (nth guesses k)
                                   g-eff (if (:seen g) (merge g (:seen g)) g)
                                   id (first at)
                                   t (when together-fn (together-fn at))
                                   rows (get-in g-eff [:rows at])
                                   uk (when sev? (place/any-by-keys (:usual g-eff)))
                                   does-t (when-not no-ties?
                                            (let [rm (reaches-map-of k)
                                                  rs (when (seq rm) (get rm [:does at sig]))]
                                              (when (seq rs)
                                                (reduce-kv (fn [v there by]
                                                             (conj v [there by (get-in g-eff [:rows there])]))
                                                           [] rs))))
                                   ek [id (when t at) rows uk does-t sig]]
                               (if-let [e (find @er-cache ek)]
                                 (val e)
                                 (let [v (effect-rules-given state g at sig)]
                                   (when (> (count @er-cache) 4096) (vreset! er-cache {}))
                                   (vswap! er-cache assoc ek v)
                                   v))))
              nb {:guesses guesses :sev? sev? :single-s0 single-s0
                  :m (volatile! {}) :lk lk-cache :st st-cache :l0 l0-cache
                  :wb (volatile! {}) :amb (volatile! {}) :er er-cache :bu (volatile! {})
                  :rc rc-cache :nm nm-cache :nf (volatile! {}) :tb tb-cache
                  :k-info-of k-info-of
                  :named-at named-at :tied-by-of tied-by-of :reaches-at reaches-at
                  :known-link-targets known-link-targets :effect-rules effect-rules}]
          (vreset! foretold-cache nb)
          nb)))))

(defn- unmet-cost-single
  "Exact `(- (:cost (unmet state guess)) (:cost guess))` for single-sense states without copying `guess`."
  ^double [state guess frame]
  (reduce-kv (fn [^double c part odds]
               (let [all (double (reduce-kv (fn [^double s id p]
                                              (let [o (cond (nil? id) nil (= part frame) id (= id frame) part)]
                                                (+ s (if o
                                                       (let [n (count (met state guess o))]
                                                         (if (topology/more? (rules-of state o) n)
                                                           (/ (double p) (inc n))
                                                           0.0))
                                                       (double p)))))
                                            0.0 odds))]
                 (- c (Math/log all))))
             0.0 (:open guess)))

(defn- foretold-cached
  "Cached `foretold` lookup used by `ahead`."
  [state guess k recalled at afresh? look g-rows-at u-key all lr signal tries sev? n-place-senses cache known-link-targets k-info st-cache]
  (let [frame (first at)
        rules (rules-of state frame)
        can-share? (and (empty? lr)
                        (not (topology/guarded? rules)))]
    (if can-share?
      (let [base-g (when k-info (:base k-info))
            base-rows (when base-g (:rows base-g))
            k-lks (known-link-targets at)
            g-lks (cond
                    (and k-info (identical? g-rows-at (get base-rows at)))
                    (let [gc (:glks-c k-info)]
                      (if-let [e (find @gc at)]
                        (val e)
                        (let [v (ahead-link-targets g-rows-at)]
                          (vswap! gc assoc at v)
                          v)))
                    (and (== 1 (count g-rows-at)) (contains? g-rows-at [nil ::place/first]))
                    nil
                    :else (ahead-link-targets g-rows-at))
            has-links? (or (some? k-lks) (some? g-lks))
            lie (lies guess)
            [to :as step-res] (if st-cache
                                (let [sk (if (nil? lie)
                                           [frame (second at) signal]
                                           [frame (second at) lie (:own guess) signal])]
                                  (if-let [e (find @st-cache sk)]
                                    (val e)
                                    (let [v (step-to state guess signal)]
                                      (when (> (count @st-cache) 8192) (vreset! st-cache {}))
                                      (vswap! st-cache assoc sk v)
                                      v)))
                                (step-to state guess signal))
            to-place (when (vector? to) [frame to])
            to-last (when to-place (get (:last guess) to-place))
            met-set (if (and k-info (identical? (:places guess) (:places base-g)))
                      (let [mc (:met-c k-info)]
                        (if-let [e (find @mc frame)]
                          (val e)
                          (let [v (met state guess frame)]
                            (vswap! mc assoc frame v)
                            v)))
                      (met state guess frame))
            in-met-to? (and to-place (contains? met-set to))
            g-said (:said guess)
            said-rel (fn [p1 p2 more-ps]
                       (when (seq g-said)
                         (reduce-kv (fn [m k v]
                                      (let [fp (first k)]
                                        (if (or (= fp p1) (= fp p2) (and more-ps (contains? more-ps fp)))
                                          (assoc (or m {}) k v)
                                          m)))
                                    nil g-said)))
            no-supp-rec? (and (empty? (:supposed guess)) (nil? (:places recalled)))
            clean-g? (and (empty? (:open guess)) no-supp-rec?)
            simple-u? (and (not has-links?) (not sev?) (nil? all))
            ft-k (if-not has-links?
                   (let [track-to? (and to-place (or in-met-to? (contains? met-set (second at)) (touches-met? state guess frame met-set to)))
                         to-rows (when track-to? (get-in guess [:rows to-place]))
                         rel-u (if simple-u?
                                 (let [u (:usual guess)
                                       same-u? (and k-info (identical? u (:usual base-g)))
                                       uh-c (when same-u? (:uh-c k-info))
                                       rsig (topology/called lie signal)
                                       u-sig (get u rsig)
                                       u-as (get u (place/as-usual rules rsig (when (:with-looks rules) look)))
                                       u-here (when (seq g-rows-at)
                                                (if (and uh-c (identical? g-rows-at (get base-rows at)))
                                                  (if-let [e (find @uh-c at)]
                                                    (val e)
                                                    (let [v (place/usual-of u rules g-rows-at)]
                                                      (vswap! uh-c assoc at v)
                                                      v))
                                                  (place/usual-of u rules g-rows-at)))
                                       u-nil (when track-to? (get u nil))
                                       u-to (when (and track-to? (seq to-rows))
                                              (if (and uh-c (identical? to-rows (get base-rows to-place)))
                                                (if-let [e (find @uh-c to-place)]
                                                  (val e)
                                                  (let [v (place/usual-of u rules to-rows)]
                                                    (vswap! uh-c assoc to-place v)
                                                    v))
                                                (place/usual-of u rules to-rows)))]
                                   [u-sig u-as u-here u-nil u-to])
                                 u-key)
                         to-coming (when (and track-to? sev? (map? to-last) (< (count to-last) (long n-place-senses)))
                                     (coming state guess to-place (senses/of-place state)))]
                     (cond
                       (not track-to?)
                       [::s0 lie at look g-rows-at rel-u all signal tries]

                       (and in-met-to?
                            (nil? (get (:supposed guess) to-place))
                            (not (place/since to-last))
                            (nil? (said-rel at to-place nil)))
                       [::s1 lie at look to to-last to-coming to-rows g-rows-at rel-u all signal tries]

                       (and simple-u? no-supp-rec? (not (:has-lying? state)) (not (place/since to-last)))
                       (let [uc (if (empty? (:open guess)) 0.0 (unmet-cost-single state guess frame))]
                         [::s2-o lie at look to to-last to-rows g-rows-at rel-u (said-rel at to-place nil) uc signal tries])

                       (and clean-g? (not (:has-lying? state)) (not (place/since to-last)))
                       [::s2-s lie at look to to-last to-coming to-rows g-rows-at rel-u (:places guess) (said-rel at to-place nil) all signal tries]

                       :else
                       [::s2 k (:places recalled) at (boolean afresh?) look to-last g-rows-at u-key all signal tries]))
                   (let [all-lks (cond (nil? k-lks) g-lks
                                       (nil? g-lks) k-lks
                                       :else (into k-lks g-lks))
                         lk-lasts (reduce (fn [m p] (assoc m p (get (:last guess) p))) {} all-lks)]
                     (if (and clean-g? (not sev?)
                              (not (place/since to-last))
                              (not-any? place/since (vals lk-lasts))
                              (or (not (:has-lying? state)) (nil? to-place) in-met-to?))
                       (let [lk-rows (reduce (fn [m p] (assoc m p (get (:rows guess) p))) {} all-lks)]
                         [::lk-s lie at look to to-last (when to-place (get-in guess [:rows to-place]))
                          lk-lasts lk-rows g-rows-at u-key (:sizes guess) (:places guess) (count (:pieces guess)) (said-rel at to-place all-lks) all signal tries])
                       [::lk k (:places recalled) at (boolean afresh?) look to-last lk-lasts g-rows-at u-key all signal tries])))]
        (or (get @cache ft-k)
            (let [st-f (cond-> state
                         (not= all (:had state)) (assoc :had all)
                         (not= tries (long (or (:tries state) -1))) (assoc :tries tries))
                  v (foretold st-f guess signal lr step-res met-set)]
              (when (> (count @cache) 16384) (vreset! cache {}))
              (vswap! cache assoc ft-k v)
              v)))
      (let [ft-k [::gen k (:places recalled) at (boolean afresh?) (:last guess) (:supposed guess) (:rows guess) u-key all lr signal tries]]
        (or (get @cache ft-k)
            (let [st-f (cond-> state
                         (not= all (:had state)) (assoc :had all)
                         (not= tries (long (or (:tries state) -1))) (assoc :tries tries))
                  v (foretold st-f guess signal lr)]
              (when (> (count @cache) 16384) (vreset! cache {}))
              (vswap! cache assoc ft-k v)
              v))))))

(defn- ahead
  "What comes of a signal by what is believed, `belief`, by one way to explain what was sensed:
  [[[way k afresh? place changed unseen gets look recalled] weight looks told? name rules brings teaches whole ab] ..]. What is done to a
  place that is `unseen` since something else was done to it may not be what the signal does alone, so then
  not all is `told?`. What the signal `brings` and what it `teaches` is so wherever it leads, also if nothing
  tells where that is. With that the weight is `whole` times as much."
  [{:keys [guesses log trail outcomes ties its-own usual-id-cache] :as state} belief signal tries]
  (let [no-outcomes? (empty? outcomes) no-ties? (empty? ties) no-own? (empty? its-own)
        tries (long tries)
        sev? (senses/several? state)
        by (way state)
        ft-box (ahead-ft-box state sev?)
        cache (if ft-box (:m ft-box) (volatile! {}))
        st-cache (when ft-box (:st ft-box))
        l0-cache (when ft-box (:l0 ft-box))
        k-info-of (when ft-box (:k-info-of ft-box))
        wb-cache (when-not no-outcomes? (if ft-box (:wb ft-box) (volatile! {})))
        named-at (if ft-box (:named-at ft-box) (fn [_ base ref] (named state base ref)))
        known-link-targets (if ft-box
                             (:known-link-targets ft-box)
                             (let [known-fn (:known state)]
                               (fn [at] (ahead-link-targets (when known-fn (known-fn at))))))
        effect-rules (if ft-box
                       (:effect-rules ft-box)
                       (memoize (fn [k at sig] (effect-rules-given state (nth guesses k) at sig))))
        now-idx (dec (count log))]
    (if (and no-own? (not sev?))
      (let [out (volatile! (transient []))
            reaches-at (if ft-box
                         (:reaches-at ft-box)
                         (fn [_ _ g kind sig] (reaches state g kind sig)))
            state-had (if (nil? (:had state)) state (assoc state :had nil))
            st-out-t (when-not no-outcomes? {:outcomes outcomes :tries tries})
            nb (count belief)]
        (loop [bi 0]
          (when (< bi nb)
            (let [{:keys [place weight reading features overlay recalled]} (nth belief bi)
                  moment (nth reading 0)
                  k (nth reading 1)
                  afresh? (boolean (nth reading 3 nil))]
              (when-not (== (long moment) now-idx)
                (throw (ex-info "This belief is of another moment" {:reading reading :now now-idx})))
              (let [k-info (when k-info-of (k-info-of k))
                    base0 (if k-info (:base k-info) (nth guesses k))
                    base (if recalled (with-recalled state-had base0 (:places recalled)) base0)
                    at (named-at k base place)]
                (when at
                  (let [ov-places (:places overlay)
                        empty-ch? (empty? ov-places)
                        changed0 (if empty-ch?
                                   {}
                                   (persistent!
                                     (reduce-kv (fn [m ref shown]
                                                  (assoc! m (named-at k base ref) (val (first shown))))
                                                (transient {}) ov-places)))
                        ov-unseen (:unseen overlay)
                        unseen0 (if (empty? ov-unseen)
                                  #{}
                                  (persistent!
                                    (reduce (fn [s ref] (conj! s (named-at k base ref))) (transient #{}) ov-unseen)))
                        one-look? (and (map? features) (== 1 (count features))
                                       (let [lm (val (first features))]
                                         (and (map? lm) (== 1 (count lm)) (== 1.0 (double (val (first lm)))))))
                        look-pairs (if one-look?
                                     nil
                                     (senses/looks-of state-had features))
                        weight-d (double weight)
                        cell (peek place)
                        rec-links (:links recalled)
                        asks-by-at (when k-info (:asks-by-at k-info))
                        does-by-at (when k-info (:does-by-at k-info))
                        asks-at (when asks-by-at (get asks-by-at at))
                        does-at (when does-by-at (get does-by-at at))
                        told-c (when (and k-info (nil? recalled)) (:told-c k-info))
                        base-u (:usual base0)
                        base-u-uid (when k-info (:u-uid k-info))
                        run-look
                        (fn [look ^double p-d]
                          (let [img-v (volatile! nil)
                                get-img (fn []
                                          (or @img-v
                                              (let [v (imagined base at afresh? changed0 look)]
                                                (vreset! img-v v)
                                                v)))
                                asks-m (cond
                                         no-ties? nil
                                         k-info (when asks-at (get asks-at (topology/called (if afresh? nil (lies base)) signal)))
                                         :else (not-empty (reaches-at k afresh? (get-img) :asks signal)))
                                no-asks? (empty? asks-m)
                                run-before
                                (fn [before ch1 ^double o-d]
                                  (let [all (if no-asks? nil (first (had-by state-had before signal)))
                                        does-m (cond
                                                 no-ties? nil
                                                 k-info (when does-at (get does-at (topology/called (if afresh? nil (lies base)) signal)))
                                                 :else (not-empty (reaches-at k afresh? before :does signal)))
                                        no-does? (empty? does-m)
                                        [brings ab]
                                        (if no-outcomes?
                                          [{} nil]
                                          (let [g-rows-at0 (get-in before [:rows at])
                                                u-key-pre (if (and k-info (identical? (:usual before) base-u))
                                                            base-u-uid
                                                            (if usual-id-cache (place/usual-uid usual-id-cache (:usual before)) (:usual before)))
                                                wk [k (:places recalled) at afresh? (get (:last before) at) g-rows-at0 u-key-pre all signal tries]]
                                            (or (get @wb-cache wk)
                                                (let [st-wb (if (= tries (long (or (:tries state-had) -1))) state-had (assoc state-had :tries tries))
                                                      v (will-bring st-wb before signal all)
                                                      pair [v (as-brought st-out-t 1.0 v)]]
                                                  (when (> (count @wb-cache) 4096) (vreset! wb-cache {}))
                                                  (vswap! wb-cache assoc wk pair)
                                                  pair))))
                                        alone? (or no-does? (not-any? unseen0 (keys does-m)))
                                        un-reached (if no-does? unseen0 (into unseen0 (keys does-m)))
                                        run-guess
                                        (fn [guess ch-d ^double r-d]
                                          (let [ft-res (if (and l0-cache (nil? recalled) empty-ch? no-asks? no-does?)
                                                         (let [l0k [k at afresh? look signal tries]]
                                                           (or (get @l0-cache l0k)
                                                               (let [g (or guess (get-img))
                                                                     g-rows-at (get (:rows g) at)
                                                                     u-key (if (and k-info (identical? (:usual g) base-u))
                                                                             base-u-uid
                                                                             (if usual-id-cache (place/usual-uid usual-id-cache (:usual g)) (:usual g)))
                                                                     v (foretold-cached state-had g k nil at afresh? look g-rows-at u-key nil {} signal tries false nil cache known-link-targets k-info st-cache)]
                                                                 (when (> (count @l0-cache) 16384) (vreset! l0-cache {}))
                                                                 (vswap! l0-cache assoc l0k v)
                                                                 v)))
                                                         (let [g (or guess (get-img))
                                                               g-rows-at (get (:rows g) at)
                                                               u-key (if (and k-info (identical? (:usual g) base-u))
                                                                       base-u-uid
                                                                       (if usual-id-cache (place/usual-uid usual-id-cache (:usual g)) (:usual g)))
                                                               lr (if rec-links (links-recalled state-had base rec-links at (senses/shown state-had look)) {})]
                                                           (foretold-cached state-had g k recalled at afresh? look g-rows-at u-key all lr signal tries false nil cache known-link-targets k-info st-cache)))
                                                ways (:ways ft-res)
                                                told? (:told? ft-res)
                                                teaches (:teaches ft-res)
                                                tot-w (double (reduce (fn [^double acc way]
                                                                        (reduce-kv (fn [^double s _ v] (+ s (double v))) acc (nth way 1)))
                                                                      0.0 ways))
                                                whole (/ 1.0 (max 1.0e-9 tot-w))
                                                holding-v (volatile! ::unset)
                                                get-holding (fn [w-sig]
                                                              (let [hv @holding-v]
                                                                (if-not (identical? ::unset hv)
                                                                  hv
                                                                  (let [er (effect-rules k at w-sig)
                                                                        h (if (empty? er)
                                                                            []
                                                                            (let [l-map (:last (or before (get-img)))
                                                                                  there-fn (fn [pl] (some->> (get l-map pl) (senses/shown state-had)))]
                                                                              (filterv #(true? (place/holds? (:guard %) {:at at :shows (senses/shown state-had look) :agent nil :there there-fn})) er)))]
                                                                    (vreset! holding-v h)
                                                                    h))))
                                                w-base (* weight-d p-d o-d r-d)
                                                base-teaches (when (pos? tries)
                                                               (let [nt (count teaches)]
                                                                 (loop [i 0 tv (transient [])]
                                                                   (if (== i nt)
                                                                     (persistent! tv)
                                                                     (recur (inc i) (conj! tv (* whole (double (nth teaches i)))))))))
                                                told-ok? (and told? alone?)]
                                            (doseq [[there looks link? w-sig then] ways]
                                              (let [sum (double (reduce-kv (fn [^double s _ v] (+ s (double v))) 0.0 looks))]
                                                (when (pos? sum)
                                                  (let [stays? (nil? link?)
                                                        af2 (boolean (or afresh? (and link? (topology/renames? (lies base)))))
                                                        ch2 (if stays? ch-d (left-behind state-had base ch-d at look told-c))
                                                        un2 (if (empty? un-reached) un-reached (disj un-reached there))
                                                        norm-looks (if (== 1.0 sum)
                                                                     looks
                                                                     (let [inv-s (/ 1.0 sum)]
                                                                       (reduce-kv (fn [m lk lv] (assoc m lk (* (double lv) inv-s))) {} looks)))
                                                        key-v (if recalled
                                                                [by k af2 there ch2 un2 {} nil recalled]
                                                                [by k af2 there ch2 un2 {} nil])
                                                        name-v (cond (not stays?) (if (vector? cell) (update cell 1 conj w-sig) [cell [w-sig]])
                                                                     (vector? cell) cell)
                                                        rules-v (if (and (not stays?) no-does?)
                                                                  ()
                                                                  (let [h (get-holding w-sig)]
                                                                    (if (empty? h)
                                                                      ()
                                                                      (applied h {} stays? (fn [pl] (some->> (get (:last (or guess (get-img))) pl) (senses/shown state-had)))))))
                                                        teaches-v (if (zero? tries)
                                                                    []
                                                                    (if then
                                                                      (mapv + base-teaches then)
                                                                      base-teaches))]
                                                    (vswap! out conj! [key-v (* w-base sum) norm-looks told-ok? name-v rules-v brings teaches-v whole ab])))))))]
                                    (if no-does?
                                      (run-guess before ch1 1.0)
                                      (doseq [[guess ch-d r] (done-elsewhere state-had base before ch1 does-m)]
                                        (run-guess guess ch-d (double r))))))]
                            (if no-asks?
                              (if (and l0-cache no-outcomes? (nil? recalled) empty-ch? (empty? does-at))
                                (run-before nil changed0 1.0)
                                (run-before (get-img) changed0 1.0))
                              (doseq [[before ch1 o] (asked-for state-had (get-img) changed0 signal)]
                                (run-before before ch1 (double o))))))]
                    (if one-look?
                      (run-look (key (first (val (first features)))) 1.0)
                      (doseq [[look p] look-pairs]
                        (let [p-d (double p)]
                          (when (pos? p-d)
                            (run-look look p-d)))))))))
            (recur (inc bi))))
        (persistent! @out))
      (let [state-t (if (= tries (long (or (:tries state) -1))) state (assoc state :tries tries))
            st-out-t (when-not no-outcomes? {:outcomes outcomes :tries tries})
            now (when-not no-own? (told-last state-t trail))
            n-place-senses (when sev? (count (senses/of-place state-t)))
            empty-teaches (vec (repeat tries 0.0))
            amb-cache (when-not no-own? (if ft-box (:amb ft-box) (volatile! {})))
            reaches-at (if ft-box
                         (:reaches-at ft-box)
                         (fn [_ _ g kind sig] (reaches state-t g kind sig)))]
        (for [{:keys [place weight reading features overlay recalled]} belief
              :let [[moment k _ afresh?] reading _ (when-not (= moment now-idx) (throw (ex-info "This belief is of another moment" {:reading reading :now now-idx})))
                    k-info (when k-info-of (k-info-of k))
                    base0 (if k-info (:base k-info) (nth guesses k))
                    base (if recalled (with-recalled state-t base0 (:places recalled)) base0)
                    at (named-at k base place)
                    had (if (seq (:agent overlay)) (merge now (:agent overlay)) now)
                    state (if (= had (:had state-t)) state-t (assoc state-t :had had))
                    ov-places (:places overlay)
                    changed (if (seq ov-places) (into {} (map (fn [[ref shown]] [(named-at k base ref) (senses/look-of state shown)])) ov-places) {})
                    ov-unseen (:unseen overlay)
                    unseen (if (seq ov-unseen) (into #{} (map #(named-at k base %)) ov-unseen) #{})]
              :when at [look p] (senses/looks-of state features) :when (pos? (double p))
              [guess changed o] (let [img (imagined base at afresh? changed look)]
                                  (if (or no-ties? (empty? (reaches-at k afresh? img :asks signal)))
                                    [[img changed 1.0]]
                                    (asked-for state img changed signal)))
              :let [[all] (if (or no-ties? (empty? (reaches-at k afresh? guess :asks signal)))
                            [had]
                            (had-by state guess signal))
                    g-rows-at (get-in guess [:rows at])
                    u-key-pre (when (or (not no-outcomes?) (seq had))
                                (if (and k-info (identical? (:usual guess) (:usual base0)))
                                  (:u-uid k-info)
                                  (if usual-id-cache (place/usual-uid usual-id-cache (:usual guess)) (:usual guess))))
                    [brings ab] (if no-outcomes? [{} nil]
                                    (let [wk [k (:places recalled) at (boolean afresh?) (get (:last guess) at) g-rows-at u-key-pre all signal tries]]
                                      (or (get @wb-cache wk)
                                          (let [v (will-bring state guess signal all)
                                                pair [v (as-brought st-out-t 1.0 v)]]
                                            (when (> (count @wb-cache) 4096) (vreset! wb-cache {}))
                                            (vswap! wb-cache assoc wk pair)
                                            pair))))]
              [before gets q more] (if (empty? had)
                                     [[guess {} 1.0 empty-teaches]]
                                     (let [ak (if no-ties?
                                                [k (:places recalled) at (boolean afresh?) changed look had g-rows-at u-key-pre all signal tries]
                                                [::t k (:places recalled) at (boolean afresh?) (:last guess) (:rows guess) changed look had u-key-pre all signal tries])]
                                       (or (get @amb-cache ak)
                                           (let [v (vec (as-may-be state guess signal all))]
                                             (when (> (count @amb-cache) 4096) (vreset! amb-cache {}))
                                             (vswap! amb-cache assoc ak v)
                                             v))))
              :let [reached (if no-ties? {} (reaches-at k afresh? before :does signal))]
              [guess changed r] (if (empty? reached) [[before changed 1.0]] (done-elsewhere state base before changed reached))
              :let [alone? (or (empty? reached) (not-any? unseen (keys reached)))
                    lr (if (:links recalled) (links-recalled state base (:links recalled) at (merge (senses/shown state look) had)) {})
                    g-rows-at (if (identical? guess before) g-rows-at (get-in guess [:rows at]))
                    u-key (if (and u-key-pre (identical? (:usual guess) (:usual before)))
                            u-key-pre
                            (if (and k-info (identical? (:usual guess) (:usual base0)))
                              (:u-uid k-info)
                              (if usual-id-cache (place/usual-uid usual-id-cache (:usual guess)) (:usual guess))))
                    {:keys [ways told? teaches]} (foretold-cached state guess k recalled at afresh? look g-rows-at u-key all lr signal tries sev? n-place-senses cache known-link-targets k-info st-cache)
                    others (fn [{:keys [last]}] (fn [place] (some->> (last place) (senses/shown state))))
                    whole (/ 1.0 (max 1.0e-9 (double (reduce + 0.0 (mapcat (comp vals second) ways)))))
                    holding (delay (let [er (effect-rules k at (nth (first ways) 3))]
                                     (if (empty? er) []
                                         (filterv #(true? (place/holds? (:guard %) {:at at :shows (senses/shown state look) :agent had :there (others before)})) er))))]
              [there looks link? signal then] ways
              :let [stays? (nil? link?) afresh? (or afresh? (and link? (topology/renames? (lies base)))) changed (if stays? changed (left-behind state base changed at look)) unseen (if (empty? reached) (disj unseen there) (disj (into unseen (keys reached)) there)) cell (peek place)]
              looks (apart state looks) :let [look (when sev? (key (first looks))) sum (double (reduce + (vals looks)))] :when (pos? sum)]
          [(cond-> [by k (boolean afresh?) there changed unseen gets look] recalled (conj recalled)) (* (double weight) (double p) (double o) (double q) (double r) sum) (update-vals looks #(/ (double %) sum)) (and told? alone?) (cond (not stays?) (if (vector? cell) (update cell 1 conj signal) [cell [signal]]) (vector? cell) cell)
           (if (and (not stays?) (empty? gets) (empty? reached)) () (applied @holding gets stays? (others guess)))
           brings (if (zero? tries) [] (cond->> (mapv #(* whole (+ (double %1) (double %2))) teaches more) then (mapv + then))) whole ab])))))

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
  (let [tries (long tries) no-outcomes? (empty? outcomes) asked (as-asked state)
        all-d (if (== 1 (count belief)) (double (:weight (first belief))) (double (reduce (fn [^double s h] (+ s (double (:weight h)))) 0.0 belief)))
        ways (if (and (== 1 (count belief)) (:place (first belief)))
               (let [h (first belief) by (nth (:reading h) 2)
                     st-by (or (asked by) (throw (ex-info "This belief explains what was sensed in a way that is not followed any more" {:way by})))
                     res (ahead st-by belief signal tries)]
                 (if (vector? res) res (vec res)))
               (vec (for [[by belief] (group-by (comp #(nth % 2) :reading) (filter :place belief))
                          way (ahead (or (asked by) (throw (ex-info "This belief explains what was sensed in a way that is not followed any more" {:way by}))) belief signal tries)]
                      way)))
        log-idx (dec (count log))
        nw (count ways)]
    (if (and (pos? nw) (<= nw 4)
             (or (nil? hypotheses) (>= (long hypotheses) nw))
             (loop [i 0]
               (if (== i nw)
                 true
                 (let [wi (nth ways i)]
                   (if (and (pos? (double (nth wi 1))) (empty? (nth wi 5)))
                     (recur (inc i))
                     false))))
             (or (== 1 nw)
                 (loop [i 0]
                   (if (== i nw)
                     true
                     (let [ki (nth (nth ways i) 0)]
                       (if (loop [j (inc i)]
                             (if (== j nw)
                               true
                               (if (= ki (nth (nth ways j) 0))
                                 false
                                 (recur (inc j)))))
                         (recur (inc i))
                         false))))))
      (let [order (cond
                    (== 1 nw) [0]
                    (== 2 nw) (let [w0 (double (nth (nth ways 0) 1))
                                    w1 (double (nth (nth ways 1) 1))]
                                (if (or (>= w0 w1)
                                        (== (Math/round (* 1.0e9 (Math/log w0)))
                                            (Math/round (* 1.0e9 (Math/log w1)))))
                                  [0 1]
                                  [1 0]))
                    :else (sort-by (fn [i] (- (Math/round (* 1.0e9 (Math/log (double (nth (nth ways i) 1))))))) (range nw)))
            names (loop [i 0 m nil]
                    (if (== i nw)
                      m
                      (let [wi (nth ways i)
                            nm (nth wi 4)]
                        (if (nil? nm)
                          (recur (inc i) m)
                          (let [kv (nth wi 0)
                                nk [(nth kv 0) (nth kv 1) (nth kv 3)]]
                            (if (and m (contains? m nk))
                              (recur (inc i) m)
                              (recur (inc i) (assoc (or m {}) nk nm))))))))
            ref-of (fn [st nf-cache by k p]
                     (let [reached (when names (get names [by k p]))]
                       (if nf-cache
                         (let [nk [k p]
                               base-n (if-let [e (find @nf-cache nk)]
                                        (val e)
                                        (let [v (name-of st (nth (:guesses st) k) ((:first-at st) k) p nil)]
                                          (when (> (count @nf-cache) 8192) (vreset! nf-cache {}))
                                          (vswap! nf-cache assoc nk v)
                                          v))]
                           (if (or (some? (peek base-n)) (nil? reached))
                             base-n
                             [(nth base-n 0) reached]))
                         (name-of st (nth (:guesses st) k) ((:first-at st) k) p reached))))
            [hs ^double sum-kept ^double untold]
            (loop [oi 0 hs (transient []) sk 0.0 ut 0.0]
              (if (== oi nw)
                [hs sk ut]
                (let [wi (nth ways (long (nth order oi)))
                      [by k afresh? place changed unseen gets _ recalled] (nth wi 0)
                      weight (double (nth wi 1))
                      looks (nth wi 2)
                      told? (nth wi 3)
                      ab (when-not no-outcomes? (nth wi 9))
                      {:keys [trail foretold-cache] :as st} (asked by)
                      fc (when foretold-cache @foretold-cache)
                      nf-cache (when fc (:nf fc))
                      single-s0 (if fc
                                  (:single-s0 fc)
                                  (when (and (not (senses/several? st)) (empty? (:its-own st)))
                                    (let [po (:place-order-all st)]
                                      (if (seq po) (nth po 0) (first (senses/of-place st))))))
                      gets-new (when (seq gets)
                                 (let [now (told-last st trail)]
                                   (not-empty (into {} (remove (fn [[sense look]] (= look (get now sense)))) gets))))
                      feats (if (and single-s0 (empty? gets) (seq looks))
                              {single-s0 looks}
                              (let [f (senses/features st looks)]
                                (if (seq gets) (merge f (update-vals gets #(hash-map % 1.0))) f)))
                      ov (cond-> {}
                           (seq changed)
                           (assoc :places
                                  (persistent!
                                    (reduce-kv (fn [m pl lk]
                                                 (assoc! m (ref-of st nf-cache by k pl)
                                                         (if single-s0 {single-s0 lk} (senses/shown st lk))))
                                               (transient {}) changed)))
                           (seq unseen)
                           (assoc :unseen
                                  (persistent!
                                    (reduce (fn [s pl] (conj! s (ref-of st nf-cache by k pl)))
                                            (transient #{}) unseen)))
                           gets-new (assoc :agent gets-new))
                      base-h {:place (ref-of st nf-cache by k place) :weight (/ weight all-d)
                              :reading (cond-> [log-idx k by] afresh? (conj true))
                              :features feats :overlay ov :applied-rules #{}
                              :outcome-dist (if ab (:outcome-dist ab) {})
                              :parameter-novelty (if ab (:parameter-novelty ab) {})}
                      h (if recalled (assoc base-h :recalled recalled) base-h)]
                  (recur (inc oi) (conj! hs h) (+ sk weight) (if told? ut (+ ut weight))))))
            open (- all-d sum-kept)
            open-ab (when-not no-outcomes?
                      (let [get-usual-pair
                            (fn []
                              (let [bu-cache (when-let [fc (:foretold-cache (val (first asked)))]
                                               (:bu @fc))
                                    bk [signal tries]]
                                (if bu-cache
                                  (let [m @bu-cache
                                        same-uo? (and (identical? (:usual state) (::bu-u m))
                                                      (identical? outcomes (::bu-o m)))
                                        hit (when same-uo? (get m bk))]
                                    (or hit
                                        (let [st-t (assoc state :tries tries)
                                              u (by-usual st-t signal)
                                              pair [u (as-brought st-t 1.0 u)]]
                                          (vreset! bu-cache (if same-uo?
                                                              (assoc m bk pair)
                                                              {::bu-u (:usual state) ::bu-o outcomes bk pair}))
                                          pair)))
                                  (let [st-t (assoc state :tries tries)
                                        u (by-usual st-t signal)]
                                    [u (as-brought st-t 1.0 u)]))))]
                        (if (< open (* 1.0e-9 all-d))
                          (nth (get-usual-pair) 1)
                          (let [b0 (nth (nth ways 0) 6)
                                [all-same-b? ^double sum-ww]
                                (loop [i 0 sb? true sww 0.0]
                                  (if (== i nw)
                                    [sb? sww]
                                    (let [wi (nth ways i)]
                                      (recur (inc i)
                                             (and sb? (identical? b0 (nth wi 6)))
                                             (+ sww (* (double (nth wi 1)) (double (nth wi 8))))))))
                                rem-u (- all-d sum-ww)]
                            (if (and all-same-b? (<= (Math/abs rem-u) (* 1.0e-14 open)))
                              (nth (nth ways 0) 9)
                              (let [[usual] (get-usual-pair)
                                    st-t (assoc state :tries tries)
                                    terms (if all-same-b?
                                            [[(- sum-ww sum-kept) b0] [rem-u usual]]
                                            (loop [i 0 tv (transient [])]
                                              (if (== i nw)
                                                (persistent! (conj! tv [rem-u usual]))
                                                (let [wi (nth ways i)
                                                      w (double (nth wi 1))
                                                      wh (double (nth wi 8))]
                                                  (recur (inc i) (conj! tv [(* w (- wh 1.0)) (nth wi 6)]))))))]
                                (as-brought st-t open (mixed terms))))))))
            hs-final (persistent! (conj! hs {:place nil :applied-rules #{} :weight (max 0.0 (/ open all-d)) :features {} :overlay {}
                                             :outcome-dist (if open-ab (:outcome-dist open-ab) {})
                                             :parameter-novelty (if open-ab (:parameter-novelty open-ab) {})}))
            tn (if (zero? tries)
                 []
                 (loop [n 0 tv (transient [])]
                   (if (== n tries)
                     (persistent! tv)
                     (let [s (loop [i 0 acc 0.0]
                               (if (== i nw)
                                 acc
                                 (let [wi (nth ways i)]
                                   (recur (inc i) (+ acc (* (double (nth wi 1)) (double (nth (nth wi 7) n))))))))]
                       (recur (inc n) (conj! tv (/ s all-d)))))))]
        {:hypotheses hs-final
         :transition-novelty tn
         :untold (/ untold all-d)
         :complete? (zero? untold)})
      (let [by-name (delay (memoize (fn [by k place] (let [{:keys [first-at guesses] :as st} (asked by)] (name-of st (nth guesses k) (first-at k) place nil)))))
            names (reduce (fn [names [[by k _ there] _ _ _ name]] (if (and name (not (names [by k there]))) (assoc names [by k there] name) names)) {} ways)
            by-weight (fn [weight likely] (update-vals likely #(* (double weight) (double %)))) sum (fn [some] (double (reduce + 0.0 some)))
            same (reduce (fn [m [[by k :as is] weight looks _ _ rules brings]]
                           (if-not (pos? (double weight))
                             m
                             (let [prev (get m is)]
                               (if-not prev
                                 (assoc m is [(double weight) looks false
                                              (if (seq rules) (into #{} (map #(:rule-id (called-by % (partial @by-name by k)))) rules) #{})
                                              (if no-outcomes? {} brings)])
                                 (let [[w known scaled? applied brought] prev
                                       k-scaled (if scaled? known (by-weight w known))]
                                   (assoc m is [(+ (double w) (double weight))
                                                (merge-with + k-scaled (by-weight weight looks))
                                                true
                                                (if (seq rules) (into applied (map #(:rule-id (called-by % (partial @by-name by k)))) rules) applied)
                                                (if no-outcomes? {} (mixed [[(if scaled? 1.0 w) brought] [weight brings]]))]))))))
                         {} ways)
            kept (if (and (nil? hypotheses) (<= (count same) 1))
                   (seq same)
                   (cond->> (sort-by (fn [[_ [weight]]] (- (Math/round (* 1.0e9 (Math/log (double weight)))))) same) hypotheses (take hypotheses))) ; rounding is not to tell which of two alike comes first
            untold (sum (map second (remove #(nth % 3) ways)))
            open (- all-d (sum (map (comp first val) kept)))
            st-t (when-not no-outcomes? (assoc state :tries tries))
            ;; what nothing tells of where it leads is what is missing of all that the signal brings
            brings-then (when-not no-outcomes?
                          (let [whole (map (fn [[_ weight _ _ _ _ brings _ whole]] [(* (double weight) (double whole)) brings]) ways)
                                bu-cache (when-let [fc (:foretold-cache (val (first asked)))]
                                           (:bu @fc))
                                usual (if bu-cache
                                        (let [m @bu-cache
                                              same-uo? (and (identical? (:usual state) (::bu-u m))
                                                            (identical? outcomes (::bu-o m)))
                                              hit (when same-uo? (get m signal))]
                                          (or hit
                                              (let [v (by-usual st-t signal)]
                                                (vreset! bu-cache (if same-uo?
                                                                    (assoc m signal v)
                                                                    {::bu-u (:usual state) ::bu-o outcomes signal v}))
                                                v)))
                                        (by-usual st-t signal))]
                            (if (< open (* 1.0e-9 all-d)) [1.0 usual]
                                [open (mixed (concat whole [[(- all-d (sum (map first whole))) usual]] (map (fn [[_ [w _ scaled? _ brought]]] [(if scaled? -1.0 (- (double w))) brought]) kept)))])))
            ]
        {:hypotheses (conj (mapv (fn [[[by k afresh? place changed unseen gets _ recalled] [weight looks scaled? rules brought]]]
                                   (let [{:keys [first-at trail foretold-cache guesses] :as st} (asked by)
                                         nf-cache (when foretold-cache (:nf @foretold-cache))
                                         ref (fn [p]
                                               (let [reached (names [by k p])]
                                                 (if nf-cache
                                                   (let [nk [k p]
                                                         base-n (if-let [e (find @nf-cache nk)]
                                                                  (val e)
                                                                  (let [v (name-of st (nth guesses k) (first-at k) p nil)]
                                                                    (when (> (count @nf-cache) 8192) (vreset! nf-cache {}))
                                                                    (vswap! nf-cache assoc nk v)
                                                                    v))]
                                                     (if (or (some? (peek base-n)) (nil? reached))
                                                       base-n
                                                       [(nth base-n 0) reached]))
                                                   (name-of st (nth guesses k) (first-at k) p reached))))
                                         gets-new (when (seq gets)
                                                    (let [now (told-last st trail)]
                                                      (not-empty (into {} (remove (fn [[sense look]] (= look (get now sense)))) gets))))
                                         norm-looks (if scaled? (update-vals looks #(/ (double %) (double weight))) looks)
                                         feats (let [f (senses/features st norm-looks)]
                                                 (if (seq gets) (merge f (update-vals gets #(hash-map % 1.0))) f))
                                         ov (cond-> {}
                                              (seq changed) (assoc :places (into {} (map (fn [[place look]] [(ref place) (senses/shown st look)])) changed))
                                              (seq unseen) (assoc :unseen (into #{} (map ref) unseen))
                                              gets-new (assoc :agent gets-new))
                                         base-h (if no-outcomes?
                                                  {:place (ref place) :weight (/ (double weight) all-d)
                                                   :reading (cond-> [log-idx k by] afresh? (conj true))
                                                   :features feats :overlay ov :applied-rules rules
                                                   :outcome-dist {} :parameter-novelty {}}
                                                  (merge {:place (ref place) :weight (/ (double weight) all-d)
                                                          :reading (cond-> [log-idx k by] afresh? (conj true))
                                                          :features feats :overlay ov :applied-rules rules}
                                                         (as-brought st-t (if scaled? weight 1.0) brought)))]
                                     (cond-> base-h recalled (assoc :recalled recalled)))) kept)
                           (if no-outcomes?
                             {:place nil :applied-rules #{} :weight (max 0.0 (/ open all-d)) :features {} :overlay {}
                              :outcome-dist {} :parameter-novelty {}}
                             (merge {:place nil :applied-rules #{} :weight (max 0.0 (/ open all-d)) :features {} :overlay {}}
                                    (apply as-brought st-t brings-then))))
         :transition-novelty (if (zero? tries) [] (mapv (fn [n] (/ (sum (map (fn [[_ weight _ _ _ _ _ teaches]] (* (double weight) (double (nth teaches n)))) ways)) all-d)) (range tries)))
         :untold (/ (double untold) all-d) :complete? (and (= (count kept) (count same)) (zero? (double untold)))}))))

(defn available-links
  "Where signals lead from where a hypothesis has the agent, by what is shown there then and what
  the agent has, {[signal place] how-likely}. That takes a `generative-step` for each of the
  `signals`, those of all that were given if none are named, so it is only told if it is asked."
  [{:keys [log] :as state} {:keys [place] :as hypothesis} & [signals]]
  (into {} (for [signal (or signals (distinct (keep first log))) [to ways] (group-by :place (:hypotheses (generative-step state [(assoc hypothesis :weight 1.0)] signal {}))) :when (and to (not= to place))]
             [[signal to] (reduce + (map :weight ways))])))

(defn- expected-single
  "Fast exact `expected` for single-sense states without ties or agent senses, avoiding
  `place-belief` naming, `overlay`, `effect-rules`, `to-learn`, and `same` aggregation.
  Returns `::fallback` when any hypothesis needs the general path."
  [{:keys [senses] :as state} signal]
  (let [asked (as-asked state)
        fast? (every? (fn [[_ {:keys [guesses ties its-own]}]]
                        (and (empty? ties) (empty? its-own)
                             (every? (fn [g]
                                       (and (not (in-the-dark? g))
                                            (nil? (:shows g))
                                            (empty? (:unseen g))
                                            (empty? (:supposed g))
                                            (nil? (:mine g))
                                            (let [l (get (:last g) [(:frame g) (:at g)])]
                                              (and (some? l) (not (place/since l)) (not (map? l))))))
                                     guesses)))
                      asked)]
    (if-not fast?
      ::fallback
      (let [likely (how-likely state)
            open (double (reduce + 0.0 (vals (reduce dissoc likely (keys asked)))))
            votes (volatile! {:other open})
            add-vote! (fn [lk ^double w]
                        (when (pos? w)
                          (vswap! votes (fn [m] (assoc m lk (+ (double (get m lk 0.0)) w))))))]
        (doseq [[by {:keys [guesses unsaid] :or {unsaid 0.0} :as st}] asked
                :let [p (double (likely by))
                      unsaid (double unsaid)]]
          (if (empty? guesses)
            (add-vote! :other p)
            (let [_ (add-vote! :other (* p unsaid))
                  shares (fe/belief (map (comp - :cost) guesses))
                  st-t (assoc st :tries 0 :had nil)
                  scale (* p (- 1.0 unsaid))]
              (loop [i 0 ng (count guesses)]
                (when (< i ng)
                  (let [g (nth guesses i)
                        w (* scale (double (nth shares i)))]
                    (when (pos? w)
                      (let [here [(:frame g) (:at g)]
                            look (get (:last g) here)
                            g' (if (get (:rows g) here) g (imagined g here false {} look))
                            {:keys [ways]} (foretold st-t g' signal {})
                            seen-sum (double
                                       (reduce (fn [^double s [_ looks]]
                                                 (reduce-kv (fn [^double s2 lk lp]
                                                              (let [lpd (double lp)]
                                                                (when (pos? lpd)
                                                                  (add-vote! lk (* w lpd)))
                                                                (+ s2 lpd)))
                                                            s looks))
                                               0.0 ways))
                            rem-w (* w (max 0.0 (- 1.0 seen-sum)))]
                        (add-vote! :other rem-w))))
                  (recur (inc i) ng))))))
        (let [vs @votes
              look (key (apply max-key val vs))]
          (when-not (= :other look) (looks/pattern (val (first senses)) look)))))))

(defn expected
  "What will most likely be sensed after the signal, nil if that is something never met
  there: by the only sense there is, or {sense sensation}."
  [{:keys [senses] :as state} signal]
  (let [state (in-thought state)]
    (if (and (nil? (next senses)) (empty? (:ties state)) (empty? (:its-own state))
             (not (every? (comp empty? :guesses) (by-each state))))
      (let [res (expected-single state signal)]
        (if-not (= ::fallback res)
          res
          (let [hypotheses (:hypotheses (generative-step state (place-belief state) signal {:tries 0}))
                sense (key (first senses))
                votes (reduce (fn [votes {:keys [weight features]}] (merge-with + votes (update-vals (get features sense {:other 1.0}) #(* (double weight) (double %))))) {} hypotheses)
                look (key (apply max-key val votes))]
            (when-not (= :other look) (looks/pattern (senses sense) look)))))
      (let [hypotheses (:hypotheses (generative-step state (place-belief state) signal {:tries 0}))
            by (fn [sense] (let [votes (reduce (fn [votes {:keys [weight features]}] (merge-with + votes (update-vals (get features sense {:other 1.0}) #(* (double weight) (double %))))) {} hypotheses) look (key (apply max-key val votes))]
                             (when-not (= :other look) (looks/pattern (senses sense) look))))]
        (if (next senses) (into {} (map (fn [sense] [sense (by sense)])) (keys senses)) (by (key (first senses))))))))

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
