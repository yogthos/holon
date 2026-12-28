(ns holon.columns.senses
  "Several senses at once. What comes by each is known again by looks of its own (`looks`).

  Some of it tells of the place where the agent is, and some of the agent itself, which takes
  it along wherever it goes: what it holds, or the mode it is in. Nobody says which. So each
  way to take it is a hypothesis for all there is to know, a view: which senses are the
  agent's, `:its-own`. What a place shows is told by all others. If they are several, their looks
  together are numbered, and are a look like any other to those who ask.

  There are so many ways to take several senses that not all can be asked at once. What was not is
  not known to be wrong, so how likely that is stays open (`never-asked`), and each is asked at
  last (`views`)."
  (:require [holon.columns.looks :as looks]
            [holon.free-energy :as fe]))

(defn- in-order [senses] (sort-by str senses))

(defn learn
  "Learns what is `sensed` by some of the `senses` as the look it is, [senses {sense look}]. One that
  tells that there is nothing, [], tells something. Of one that tells nothing nothing is learned."
  [senses sensed]
  (reduce (fn [[senses seen] sense] (let [[known look] (looks/learn (get senses sense looks/nothing) (sensed sense))] [(assoc senses sense known) (assoc seen sense look)]))
          [senses {}] (in-order (keys sensed))))

(defn reconsider
  "Goes through all that was `sensed` again, [{sense sensation} ..], which was `seen` as those
  looks, [{sense look} ..]: [senses seen], as `looks/reconsider` has it for each of them, by all
  that it told."
  [senses sensed seen]
  (reduce (fn [[senses seen] sense]
            (let [told (filterv #(contains? (seen %) sense) (range (count seen))) [known names] (looks/reconsider (senses sense) (mapv #(get-in sensed [% sense]) told) (mapv #(get-in seen [% sense]) told))]
              [(assoc senses sense known) (reduce (fn [seen [at look]] (assoc-in seen [at sense] look)) seen (map vector told names))]))
          [senses seen] (in-order (keys senses))))

;; --------------------------------------------------------- whose what is sensed is

(defn ways-to-take "In how many ways so many senses may be taken for the agent's own. One has to tell the places apart." [n] (dec (long (reduce *' (repeat n 2)))))

(defn believed
  "What it takes to say that those senses are the agent's `own`, to who has sensed nothing yet.
  `hints` has how likely each sense tells of the agent."
  ^double [hints own]
  (reduce-kv (fn [nats sense p] (- (double nats) (Math/log (if (own sense) (double p) (- 1.0 (double p)))))) (Math/log (- 1.0 (double (reduce * 1.0 (vals hints))))) hints))

(defn- explained "How much dearer than by the best way what was sensed is by some that were `asked`, {own nats}, but for what it takes to say each." [hints asked]
  (into {} (map (fn [[own [nats]]] [own (- (double nats) (believed hints own))])) asked))

(defn never-asked
  "How likely it is that the agent's own senses are none of those that were `asked`, {own [nats
  moment]}: how much dearer that is than what the best one is told by, and how likely each sense
  tells of the agent then, [nats {sense p}]. nil if all were asked.

  Nobody knows how well one that never was explains what was sensed. It is taken to do that as well
  as the best one, and the more were asked the more as those do on average."
  [hints asked]
  (when (< (count asked) (long (ways-to-take (count hints))))
    (let [none (double (reduce * 1.0 (vals hints))) shares (map (fn [own] [own (Math/exp (- (believed hints own)))]) (keys asked))
          without (fn [p shares] (- (double p) (double (reduce + 0.0 (map second shares))))) left (double (without 1.0 shares)) known (explained hints asked) best (double (reduce min ##Inf (vals known)))
          as-well (/ (+ 1.0 (double (reduce + 0.0 (map #(Math/exp (- best (double %))) (vals known))))) (+ 1.0 (count known)))]
      (when (pos? left)
        [(- (if (seq known) best 0.0) (Math/log (* left as-well)))
         (into {} (map (fn [[sense p]] [sense (max 0.0 (min 1.0 (/ (double (without (/ (- (double p) none) (- 1.0 none)) (filter #((first %) sense) shares))) left)))])) hints)]))))

(defn- cheapest
  "All sets that can be made of what costs so much each, {what nats}, and what each costs, the
  cheapest first, one at a time: [[nats set] ..]. Each comes from one other: that with the next one
  as well, or with the next one instead of its last."
  [costs]
  (let [all (vec (sort-by (juxt val (comp str key)) costs)) cost (fn [i] (double (val (all i))))
        after (fn [[nats picked]] (let [i (long (peek picked)) j (inc i)] (when (< j (count all)) [[(+ (double nats) (double (cost j))) (conj picked j)] [(+ (- (double nats) (double (cost i))) (double (cost j))) (conj (pop picked) j)]])))
        more (fn more [open] (lazy-seq (when-let [[nats picked :as now] (first open)] (cons [nats (into #{} (map (comp key all)) picked)] (more (into (disj open now) (after now)))))))]
    (cons [0.0 #{}] (more (into (sorted-set) (when (seq all) [[(cost 0) [0]]]))))))

(defn- turned "The agent's `own` senses with one of all taken in the other way." [own sense] (if (own sense) (disj own sense) (conj own sense)))

(defn- to-turn
  "What it takes to take each sense in the other way than the `best` one of those that were `asked`
  does, {sense nats}: to say so, and how much dearer that made what was sensed at least, whenever two
  were asked that only differ in that."
  [hints asked best]
  (let [by (explained hints asked)]
    (into {} (map (fn [[sense p]]
                    (let [p (double (if (best sense) p (- 1.0 (double p)))) dearer (for [[own nats] by :let [other (by (turned own sense))] :when (and other (= (contains? own sense) (contains? best sense)))] (- (double other) (double nats)))]
                      [sense (max 0.0 (+ (Math/log (/ p (- 1.0 p))) (if (seq dearer) (max 0.0 (double (reduce min dearer))) 0.0)))])))
          hints)))

(defn views
  "The ways to take what the senses tell for the agent's own that are to be asked now, and what it
  takes to say each: [[nats own] ..], the best so far first. Those are all that are `followed`,
  #{own ..}, and so many `more`, or `:all`.

  Of those that were `asked` it is known how much dearer each was than the best one, and at which
  moment: {own [nats moment]}. One that never was is taken to explain all as well as the best one,
  but for what it takes to say it, and for what it cost at least, whenever that was asked, to take
  one of the senses in another way. The least dear by that are asked. But a quarter are those that
  were asked the longest ago, if ever, as much may have shown since. So each is asked again and
  again, however dear it seems."
  [hints asked followed more]
  (let [senses (in-order (keys hints)) n (long (ways-to-take (count senses))) more (long (if (= :all more) n more)) by-name (comp str vec in-order) valid? #(< (count %) (count senses)) hinted (into #{} (filter #(< 0.5 (double (hints %)))) senses)
        known (sort-by pop (for [[own [nats moment]] asked] [nats moment (by-name own) own])) best (cond (seq known) (peek (first known)) (valid? hinted) hinted :else (disj hinted (apply min-key hints senses)))
        first-ones (conj followed best) never (when (< (count asked) n) (take (inc more) (for [[nats turns] (cheapest (to-turn hints asked best)) :let [own (reduce turned best turns)] :when (and (valid? own) (not (contains? asked own)))] [nats -1 (by-name own) own])))
        others (sort-by pop (remove (comp first-ones peek) (concat never known))) late (quot (+ more 3) 4)
        near (into #{} (map peek) (take (- more late) others)) late (take late (map peek (sort-by (juxt second first) (remove (comp near peek) others))))]
    (mapv (juxt (partial believed hints) identity) (sort-by (juxt #(not= best %) (partial believed hints) by-name) (concat first-ones near late)))))

;; ----------------------------------------------------------- what places show then

(def ^:private news "How often something new may come, against one that came once." [0.1 1.0 10.0 100.0])

(defn- new-together
  "What it takes to say which looks it is that never came together, of all that never did: they
  are new to a sense, as often as something new came there, or came with others. That a sense told
  nothing is as one more of its looks."
  ^double [met together]
  (let [n (double (count met))
        by-sense (into {} (map (fn [sense]
                                 (let [came (frequencies (map #(get % sense) met)) odds (fe/belief (mapv (fn [new] (- (* (double (count came)) (Math/log (double new))) (fe/rising new n))) news))
                                       part (fn [c] (reduce + 0.0 (map (fn [p new] (* (double p) (/ (double (or c new)) (+ n (double new))))) odds news)))]
                                   [sense (fn [look] (part (came look)))])) (distinct (mapcat keys (cons together met)))))
        likely (fn [looks] (reduce (fn [p [sense likely]] (* (double p) (double (likely (get looks sense))))) 1.0 by-sense))
        it (double (likely together)) left (- 1.0 (double (reduce + 0.0 (map likely met))))]
    (- (Math/log (/ it (max it left))))))

(defn as-view
  "What came at a moment to who takes the senses of the state that are `:its-own` for the agent's:
  [state look had], the look that the place shows and {sense look} of the agent. The `:looks` of
  the state are those that places are known to show. If it takes several senses to tell, their
  `:cost` is what it took to say which of them come together. If none of those told anything there
  is no look, nobody saw what the place shows then."
  [{:keys [senses its-own] :as state} seen]
  (let [of-place (reduce dissoc seen its-own) had (not-empty (select-keys seen its-own))]
    (cond
      (empty? of-place) [state nil had]
      (nil? (next (remove its-own (keys senses)))) (let [[sense look] (first of-place)] [(assoc state :looks (senses sense)) look had])
      :else
      (let [{:keys [ids] :or {ids {}} :as met} (if (get-in state [:looks :ids]) (:looks state) {:looks {} :ids {} :cost 0.0})]
        (if-let [look (ids of-place)] [state look had]
                (let [look (count ids)] [(assoc state :looks (-> met (assoc-in [:looks look] of-place) (assoc-in [:ids of-place] look) (update :cost + (new-together (keys ids) of-place)))) look had]))))))

(defn numbered
  "What a signal brought, {what value}, with a number for each value that something had: [outcomes
  {what number}]. The `outcomes` have all that came so far, {what {:numbers {value number} :values
  [value ..]}}. No value is like another one."
  [outcomes brought]
  (reduce-kv (fn [[outcomes seen] what value]
               (let [{:keys [numbers values] :or {numbers {} values []}} (get outcomes what)]
                 (if-let [n (numbers value)] [outcomes (assoc seen what n)] [(assoc outcomes what {:numbers (assoc numbers value (count values)) :values (conj values value)}) (assoc seen what (count values))])))
             [(or outcomes {}) {}] brought))

(defn just-learned
  "The state whose `senses` and `outcomes` have what came just now (`learn`, `numbered`). Nobody knew
  that when it came, so as long as it is asked how likely it was only that counts that was known until
  then, `:known-looks`: how many looks of each sense, and of places by nil, and how many values of
  all that signals bring, by [::brought what]."
  [{was :senses :keys [looks] :as state} senses outcomes]
  (assoc state :senses senses :outcomes outcomes :known-looks (into (assoc (update-vals was (comp count :looks)) nil (count (:looks looks))) (map (fn [[what {:keys [values]}]] [[::brought what] (count values)])) (:outcomes state))))

(defn how-many
  "How many looks there are of places, or of what the agent shows by a `sense`. What comes next may
  be any of these, or one that is not known yet."
  [{:keys [senses looks known-looks]} & [sense]] (if known-looks (get known-looks sense 0) (count (:looks (if sense (get senses sense) looks)))))

(defn outcome-of "What was brought, {what value}, by the numbers that `numbered` gave it." [{:keys [outcomes]} brought] (into {} (map (fn [[what n]] [what (get-in outcomes [what :values n])])) brought))

(defn values-known "How many values something had that signals bring. It may have another one next." [{:keys [outcomes known-looks]} what] (if known-looks (get known-looks [::brought what] 0) (count (get-in outcomes [what :values]))))

(defn pattern
  "What is usually sensed of a place that shows the look: by its sense, or {sense sensation} if
  it takes several to tell."
  [{:keys [senses looks]} look]
  (if (:ids looks) (when-let [together (get-in looks [:looks look])] (into {} (map (fn [[sense look]] [sense (looks/pattern (senses sense) look)])) together)) (looks/pattern looks look)))

;; What a place shows, by sense and back. What was never met is `:other`.

(defn shown "What a place shows as this look, {sense look}." [{:keys [senses its-own looks]} look]
  (or (when (:ids looks) (get-in looks [:looks look])) (into {} (comp (remove its-own) (map (fn [sense] [sense look]))) (keys senses))))

(defn look-of "The look of a place that shows this, {sense look}." [{:keys [looks]} shown] (if (:ids looks) (get-in looks [:ids shown] :other) (val (first shown))))

(defn features "How likely each sense tells what of a place, {sense {look p}}, by how likely the place has each look, {look p}." [{:keys [looks] :as state} likely]
  (reduce-kv (fn [all look p] (reduce-kv (fn [all sense look] (update-in all [sense look] (fnil + 0.0) p)) all (shown state look))) {} likely))

(defn looks-of
  "How likely a place has each look, {look p}, by what is told of it, {sense {look p}}. If it
  takes several senses to tell a look, what each tells has to be certain."
  [{:keys [its-own looks] :as state} features]
  (let [of-place (reduce dissoc features its-own)] (if (:ids looks) {(look-of state (update-vals of-place (comp key first))) 1.0} (val (first of-place)))))
