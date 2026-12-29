(ns holon.columns.senses
  "Several senses at once. What comes by each is known again by looks of its own (`looks`).

  Some of it tells of the place where the agent is, and some of the agent itself, which takes
  it along wherever it goes: what it holds, or the mode it is in. Nobody says which. So each
  way to take it is a hypothesis for all there is to know, a view: which senses are the
  agent's, `:its-own`. What a place shows is told by all others. If they are several, a look of a
  place is what each of them told, {sense look}, but for those that told nothing then. How likely it
  is goes by each sense for itself, and by what those before it told (`place-rules`), so to tell
  the same again counts for nothing, and no sense has to wait for another one.

  There are so many ways to take several senses that not all can be asked at once. What was not is
  not known to be wrong, so how likely that is stays open (`never-asked`), and each is asked at
  last (`views`)."
  (:require [holon.columns.looks :as looks]
            [holon.free-energy :as fe]))

(defn in-order [senses] (sort-by str senses))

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

(defn of-place "The senses that tell what a place shows, in order." [{:keys [senses its-own]}] (in-order (remove (or its-own #{}) (keys senses))))
(defn of-agent "The senses that tell what the agent shows, in order." [{:keys [its-own]}] (in-order its-own))
(defn several? "Whether it takes several senses to tell what a place shows." [state] (some? (next (of-place state))))
(defn several-own? "Whether it takes several senses to tell what the agent shows." [{:keys [its-own]}] (some? (next its-own)))

(defn as-view
  "What came at a moment to who takes the senses of the state that are `:its-own` for the agent's:
  [state look had], the look that the place shows and {sense look} of the agent. The `:looks` of
  the state are those that places are known to show. If several senses tell of places a look is {sense look},
  of all that told something, and only those that all of them told count as known. If none
  of them told anything there is no look, nobody saw what the place shows then."
  [{:keys [senses its-own] :as state} seen]
  (let [shown (reduce dissoc seen its-own) had (not-empty (select-keys seen its-own)) all (of-place state)]
    (cond
      (empty? shown) [state nil had]
      (nil? (next all)) (let [[sense look] (first shown)] [(assoc state :looks (senses sense)) look had])
      :else [(let [{:keys [together] :as known} (if (get-in state [:looks :together]) (:looks state) {:together true :looks {}})]
               (assoc state :looks (if (or (not together) (< (count shown) (count all)) (get-in known [:looks shown])) known (assoc-in known [:looks shown] shown))))
             shown had])))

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
  (if (map? look) (into {} (map (fn [[sense look]] [sense (looks/pattern (senses sense) look)])) look) (looks/pattern looks look)))

;; A sense may tell what is not so. How often each does, and what it tells then, goes by how often that was, `usual`: by
;; [::wrong sense] {whether times}, and by [::instead sense] {look times}.

(def ^:private at-times "How often a sense may tell what is not so. Each is as likely to begin with." [0.0001 0.001 0.01 0.1])

(defn- wrong "How likely a sense tells what is not so." ^double [usual sense]
  (let [{fails true holds false :or {fails 0 holds 0}} (get usual [::wrong sense])]
    (double (reduce + 0.0 (map (fn [p rate] (* (double p) (double rate))) (fe/belief (map (fn [rate] (+ (* (long fails) (Math/log (double rate))) (* (long holds) (Math/log (- 1.0 (double rate)))))) at-times)) at-times)))))

(defn- instead "How likely a sense tells this look if it tells what is not so: what it told then before, or any look, or one that is not known." ^double [state usual sense look]
  (let [came (get usual [::instead sense]) known (count (:looks (get-in state [:senses sense]))) known (long (or (get-in state [:known-looks sense]) known))]
    (/ (+ (double (get came look 0)) (/ 1.0 (inc known))) (+ (double (reduce + 0 (vals came))) 1.0))))

(defn believed-of
  "What it takes that of what is `told` of a place, {sense look}, this is so but for what those senses tell that are `wrongly`
  in it, and what is `usual` then: [nats usual]."
  [state usual told wrongly]
  (reduce-kv (fn [[nats now] sense look]
               (let [p (wrong usual sense) fails? (contains? wrongly sense) more (fn [now by out] (update-in now [by out] (fnil inc 0)))]
                 [(- (double nats) (Math/log (if fails? (* p (instead state usual sense look)) (- 1.0 p)))) (cond-> (more now [::wrong sense] fails?) fails? (more [::instead sense] look))]))
             [0.0 usual] told))

(defn may-be-wrong
  "Which senses may tell what is not so of what is `told`, and what that takes, [[nats #{sense ..}] ..], the likeliest first, but for those that take more than `most`."
  [state usual told most]
  (let [so (into {} (map (fn [sense] [sense (- (Math/log (- 1.0 (wrong usual sense))))])) (keys told)) all (double (reduce + 0.0 (vals so)))]
    (take-while #(<= (double (first %)) (double most))
                (map (fn [[nats senses]] [(+ (double nats) all) senses])
                     (rest (cheapest (into {} (map (fn [[sense look]] [sense (- (- (Math/log (* (wrong usual sense) (instead state usual sense look)))) (double (so sense)))])) told)))))))

;; What a place shows, by sense and back. What was never met is `:other`.

(defn shown "What a place shows as this look, {sense look}, as far as anything told it." [state look]
  (if (or (map? look) (several? state)) (or look {}) (into {} (map (fn [sense] [sense look])) (of-place state))))

(defn look-of "The look of a place that shows this, {sense look}." [state shown] (if (several? state) shown (val (first shown))))

(defn unmet? "Whether this is no look that is known, but `:other`, one that was never met there. Of several senses that may be so for any." [look] (or (= :other look) (and (map? look) (some #{:other} (vals look)) true)))

(defn keys-of "The keys by which a look is indexed: [sense look] for each sense if several tell it, else [look]." [look]
  (if (map? look) (mapv vec look) [look]))

(defn agree? "Whether two looks may be the same: no sense tells one thing in one of them and another in the other, and some sense tells of both." [a b]
  (if (and (map? a) (map? b)) (and (some #(contains? b %) (keys a)) (every? (fn [[sense look]] (= look (get b sense look))) a)) (= a b)))
(defn found-by "All that is kept `by-look`, {key #{..}}, for any sense of a look." [by-look look]
  (if (map? look) (into #{} (mapcat #(get by-look %)) (keys-of look)) (get by-look look)))

(defn one-of? "Whether one of some looks that are asked for is this one, as far as it asks." [looks look]
  (if (map? look) (boolean (some (fn [asked] (every? (fn [[sense is]] (= is (get look sense))) asked)) looks)) (contains? looks look)))

(defn as-asked
  "Which of the looks that some rules are said of a place may show, by all that it `shows`, #{look ..}. If too
  few senses told anything to say that is not known, nil."
  [asked shows]
  (if-not (and (some map? shows) (some map? asked)) shows
          (reduce (fn [all look] (let [is (filter (fn [of] (and (map? of) (every? (fn [[sense is]] (= is (get look sense))) of))) asked)]
                                   (cond (seq is) (into all is) (some (partial agree? look) asked) (reduced nil) :else (conj all look)))) #{} shows)))

(defn to-compare
  "The looks of some moments as they can be compared: each by those senses that told something at most of them,
  and nil if one of these told nothing then."
  [looks]
  (if-not (some map? looks) looks
          (let [told (filter some? looks) often (frequencies (mapcat keys told)) by (or (seq (for [[sense n] often :when (<= (count told) (* 2 (long n)))] sense)) (keys often))]
            (mapv (fn [look] (when (every? #(contains? look %) by) (select-keys look by))) looks))))

(defn same-as "Marker that a sense stayed equal to its hidden `:other` look, which was `look`." [look] (list ::same look))
(defn same? "Whether `look` is a `same-as` marker." [look] (and (seq? look) (= ::same (first look))))
(defn real-look "The actual look value, unwrapping any `same-as` marker." [look] (if (same? look) (second look) look))

(defn all-along-ways
  "All ways a supposed `was` (with `:other` on some senses) may have been `look` all along on a subset
  of those senses, [[along as-if p] ..] with probabilities summing to 1. nil if none."
  [state was look met]
  (if (map? was)
    (let [by (fn [sense] (into #{} (keep #(get % sense)) met))
          those (filterv (fn [sense]
                           (let [now (get look sense)]
                             (and (= :other (was sense)) now (not= :other now) (not (contains? (by sense) now)))))
                         (keys was))]
      (when (seq those)
        (reduce (fn [ways sense]
                  (let [p (/ 1.0 (max 1.0 (double (- (inc (long (how-many state sense))) (count (disj (by sense) :other))))))
                        q (- 1.0 p)
                        v (get look sense)]
                    (into [] (mapcat (fn [[along as-if prob]]
                                       (cond-> []
                                         (pos? p) (conj [(assoc along sense v) (assoc as-if sense (same-as v)) (* (double prob) p)])
                                         (pos? q) (conj [along as-if (* (double prob) q)]))))
                          ways)))
                [[was look 1.0]] those)))
    (when (and (= :other was) (not (contains? met look)))
      (let [p (/ 1.0 (double (- (inc (long (how-many state))) (count met)))) q (- 1.0 p)]
        (cond-> [[look was p]] (pos? q) (conj [was look q]))))))

(defn all-along
  "What a place may have shown all along, if by what is supposed it `was` one that was never `met` there, and now tells
  this look: [look as-if how-likely], `as-if` being that it still shows what was never met. nil if it tells nothing of that."
  [state was look met]
  (first (all-along-ways state was look met)))

(defn features "How likely each sense tells what of a place, {sense {look p}}, by how likely the place has each look, {look p}." [state likely]
  (reduce-kv (fn [all look p] (reduce-kv (fn [all sense look] (update-in all [sense look] (fnil + 0.0) p)) all (shown state look))) {} likely))

(defn looks-of
  "How likely a place has each look, {look p}, by what is told of it, {sense {look p}}, each sense for itself."
  [{:keys [its-own] :as state} features]
  (let [told (reduce dissoc features its-own)]
    (if (several? state) (reduce-kv (fn [likely sense looks] (into {} (for [[shown p] likely [look q] looks :when (pos? (double q))] [(assoc shown sense look) (* (double p) (double q))]))) {{} 1.0} told) (val (first told)))))
