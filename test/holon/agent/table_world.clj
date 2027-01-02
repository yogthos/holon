(ns holon.agent.table-world
  "Small worlds that are written down, for tests of whoever plans with
  `frames/generative-step`. `step` answers for them as that does for what was
  learned, by the letter of what was agreed on, and fills in all that an answer
  may hold.

  A world is {reading version}. An agent that does not know which version holds
  has one hypothesis for each. A version is

    :shows     {place {channel look}}. If it is not known which look that is, it
               is {look p}. Then it is one of them for good, and whoever finds
               out knows it from then on.
    :agent     {channel look}, what the agent has about it.
    :leads     {place {signal way}}. A way is a place, or [[p place] ..], or
               [[p place reading] ..]. The place is nil if nothing is known of
               it. A signal without a way can not be given there.
    :needs     {place {signal guard}}. Unless that holds the signal leads nowhere,
               or the way that :else has for it, {place {signal way}}.
    :changes   [{:by signal :at place :if guard :then {where {channel look}}} ..],
               what a signal does besides, `where` being a place, :agent or
               :here. Without :at it does so wherever it is given.
    :outcomes  {place {modality {value p}}}, what comes of arriving there, also
               by a signal that leads nowhere. What comes where nothing is known of
               goes by nil.
    :teaches   {place {signal {modality [nats ..]}}}, how much there is to learn of what
               comes of giving the signal there, by the next try, the one after it and
               so on. Those that are not named teach nothing.
    :leaving   {place {signal [nats ..]}}, the same of where the signal leads.
    :untold    {place {signal p}}, how likely something else may come of a signal
               there than what is told of it.

  A guard is {:shows {channel looks} :agent {channel looks} :there {place {channel
  looks}}}, each with the set of looks one of which it has to be: what is shown
  where the agent is, what it has about it, and what another place shows. All of
  it has to hold, and it is asked before anything changes. `links` answers for
  `frames/guarded-links`."
  (:require [holon.agent.distill :as distill]
            [holon.agent.efe-math :as efe-math]))

(defn- chances "A look as {look p}." [look] (if (map? look) look {look 1.0}))

(defn every-way
  "All that {key {value p}} may turn out to be, [[p {key value}] ..]."
  [unknown]
  (reduce (fn [all [k values]]
            (for [[p found] all [value q] values :when (pos? (double q))]
              [(* (double p) (double q)) (assoc found k value)]))
          [[1.0 {}]] unknown))

(defn- holds? [{:keys [shows agent there]} here about at]
  (and (every? (fn [[channel looks]] (contains? looks (here channel))) shows)
       (every? (fn [[channel looks]] (contains? looks (about channel))) agent)
       (every? (fn [[place wanted]] (every? (fn [[channel looks]] (contains? looks (at place channel))) wanted)) there)))

(defn- overlay
  "What differs from what a version tells of `places` and of the agent."
  [{:keys [shows agent]} places about]
  (let [new (fn [known looks] (into {} (remove (fn [[channel look]] (= look (get known channel)))) looks))
        places (into {} (for [[place looks] places :let [n (new (get shows place) looks)] :when (seq n)] [place n]))
        about (new agent about)]
    (cond-> {} (seq places) (assoc :places places) (seq about) (assoc :agent about))))

(defn- found-out
  "The looks of other places, once for each way in which those that `guards` ask
  for and that are not known may turn out: [[p {place {channel look}}] ..]."
  [{:keys [shows]} places here guards]
  (let [unknown (into {} (for [{:keys [there]} guards [place wanted] there channel (keys wanted)
                               :let [look (get-in shows [place channel])]
                               :when (and (not= place here) (map? look) (not (get-in places [place channel])))]
                           [[place channel] look]))]
    (for [[p found] (every-way unknown)] [p (reduce-kv assoc-in (or places {}) found)])))

(defn- rule-id
  "What a rule says, [signal guard effects], as `frames/feature-rules` have it."
  [{:keys [by at then] guard :if}]
  [by (cond-> (or guard {}) at (assoc :at #{at}))
   (vec (for [[where looks] then] {:target (if (= :here where) :current-place where) :after (set looks)}))])

(defn- ends
  "What comes of a signal at `place` while that shows `here`, [[p hypothesis] ..],
  the hypothesis having no place if nothing is known of it. nil if it can not be given."
  [world {:keys [place reading overlay]} here signal]
  (let [version (world reading)
        about (merge (:agent version) (:agent overlay))
        here (apply dissoc here (keys about))
        needs (get-in version [:needs place signal] {})
        rules (filterv (fn [{:keys [by at]}] (and (= by signal) (or (nil? at) (= at place)))) (:changes version))]
    (when-let [way (get-in version [:leads place signal])]
      (for [[p places] (found-out version (:places overlay) place (cons needs (map :if rules)))
            :let [at (fn [there channel]
                       (if (= there place) (here channel) (get-in places [there channel] (get-in version [:shows there channel]))))
                  so? #(holds? % here about at)
                  applied (filterv (comp so? :if) rules)
                  done (apply merge-with merge {} (for [{:keys [then]} applied] (update-keys then #(if (= :here %) place %))))
                  here (merge here (done place))
                  about (merge about (done :agent))
                  places (merge-with merge places (dissoc done place :agent))]
            :let [way (if (so? needs) way (get-in version [:else place signal] place))]
            [q to on] (if (and (vector? way) (vector? (first way))) way [[1.0 way]])
            :let [on (or on reading) then (world on) stays? (= to place)]
            :when (pos? (double q))]
        [(* (double p) (double q))
         (if-not to
           {:place nil :outcome-dist (get-in version [:outcomes nil] {}) :parameter-novelty (get-in version [:teaches place signal] {})}
           {:place to :reading on
            ;; what is left behind stays as it is, and what is shown here is in :features
            :overlay (holon.agent.table-world/overlay then (cond-> (dissoc places to) (not stays?) (assoc place here)) about)
            :features (merge (if stays?
                               (update-vals here chances)
                               (into {} (for [[channel look] (get-in then [:shows to])] [channel (chances (get-in places [to channel] look))])))
                             (update-vals about chances))
            :outcome-dist (get-in then [:outcomes to] {})
            :parameter-novelty (get-in version [:teaches place signal] {})
            :applied-rules (into #{} (map rule-id) applied)})]))))

(defn- mixed
  "What {k {v p}} is to be expected, given several of them with their weights."
  [weighted]
  (let [all (double (reduce + 0.0 (map first weighted)))]
    (apply merge-with (partial merge-with +)
           (for [[w m] weighted] (update-vals m (fn [ps] (update-vals ps #(/ (* (double w) (double %)) all))))))))

(defn- lessons
  "How much so many `tries` teach on average, [nats ..], given several of [weight nats] and what these weigh `all` in all."
  [tries all weighted]
  (mapv (fn [n] (/ (double (reduce + 0.0 (for [[w nats] weighted] (* (double w) (double (nth nats n 0.0)))))) (double all))) (range tries)))

(defn- of-each "`lessons` for each thing that any of [weight {what nats}] tells of." [tries all weighted]
  (into {} (for [what (distinct (mapcat (comp keys second) weighted))] [what (lessons tries all (for [[w novelty] weighted] [w (get novelty what)]))])))

(defn- as-one
  "Hypotheses that are at one place, by one reading, with the same changed."
  [tries weighted]
  (let [mix (fn [k] (mixed (for [[w h] weighted] [w (k h)])))
        all (double (reduce + 0.0 (map first weighted)))
        [_ {:keys [place reading overlay]}] (first weighted)]
    {:place place :reading reading :overlay overlay :weight all
     :features (mix :features) :outcome-dist (mix :outcome-dist)
     :parameter-novelty (of-each tries all (for [[w h] weighted] [w (:parameter-novelty h)]))
     :applied-rules (into #{} (mapcat (comp :applied-rules second)) weighted)}))

(defn step
  "`frames/generative-step` for a world that is written down. A signal that can
  not be given anywhere that the agent may be has no hypotheses."
  [world belief signal {:keys [hypotheses tries] :or {tries 1}}]
  (let [all (double (reduce + 0.0 (map :weight belief)))
        somewhere (filter :place belief)
        came (for [{:keys [weight features] :as h} somewhere
                   [p here] (every-way features)
                   [q end] (ends world h here signal)]
               [(/ (* (double weight) (double p) (double q)) all) end])
        same (sort-by (comp - :weight) (map (partial as-one tries) (vals (group-by (comp (juxt :place :reading :overlay) second) (filter (comp :place second) came)))))
        kept (vec (cond->> same hypotheses (take hypotheses))) left (max 0.0 (- 1.0 (double (reduce + 0.0 (map :weight kept)))))
        ;; what is learned by a signal is so wherever it leads
        lost (remove (comp :place second) came) others (concat lost (map (juxt :weight identity) (drop (count kept) same)))
        nowhere (if (pos? left)
                  {:parameter-novelty (of-each tries left (for [[w h] others] [w (:parameter-novelty h)]))
                   :outcome-dist (apply merge-with (partial merge-with +) {} (for [[w h] lost] (update-vals (:outcome-dist h) (fn [ps] (update-vals ps #(/ (* (double w) (double %)) left))))))} {})
        untold (/ (double (reduce + 0.0 (for [{:keys [weight place reading]} somewhere] (* (double weight) (double (get-in world [reading :untold place signal] 0.0)))))) all)]
    (if (and (seq somewhere) (not-any? #(get-in world [(:reading %) :leads (:place %) signal]) somewhere))
      {:hypotheses [] :untold 0.0 :complete? true}
      {:hypotheses (conj kept (merge {:place nil :weight left :features {} :overlay {}} nowhere))
       :transition-novelty (lessons tries all (for [{:keys [weight place reading]} somewhere] [weight (get-in world [reading :leaving place signal])]))
       :untold untold :complete? (and (= (count kept) (count same)) (zero? untold))})))

(defn- otherwise
  "Guards one of which holds if this one of `here` does not, by all looks that are written down."
  [{:keys [shows agent changes]} here guard]
  (let [place-looks (fn [place channel]
                      (into (set (keys (chances (get-in shows [place channel]))))
                            (for [{:keys [at then]} changes [where looks] then :when (= place (if (= :here where) at where))] (looks channel))))
        agent-looks (fn [channel] (into #{(get agent channel)} (map #(get-in % [:then :agent channel])) changes))
        left (fn [looks asked] (into #{} (remove (some-fn nil? asked)) looks))]
    (for [[path looks asked] (concat (for [[channel asked] (:shows guard)] [[:shows channel] (place-looks here channel) asked])
                                     (for [[channel asked] (:agent guard)] [[:agent channel] (agent-looks channel) asked])
                                     (for [[place wanted] (:there guard) [channel asked] wanted] [[:there place channel] (place-looks place channel) asked]))
          :let [left (left looks asked)] :when (seq left)]
      (assoc-in {} path left))))

(defn links
  "`frames/guarded-links` for a world that is written down: where signals lead from
  `place`, each with the guard that has to hold, nil if there is none. The way that
  :else has is one for each part of the guard that may not hold."
  [world place]
  (vec (for [[reading {:keys [leads needs else] :as version}] world
             [signal way] (get leads place)
             :let [guard (get-in needs [place signal])]
             [guard way] (cons [guard way] (for [guard (otherwise version place guard) :let [way (get-in else [place signal])] :when way] [guard way]))
             [p to] (if (and (vector? way) (vector? (first way))) way [[1.0 way]]) :when to]
         {:kind :link :rule-id [signal guard to] :signal signal :guard guard :to to :weight (double p) :readings {reading {:weight (double p)}}})))

(defn belief
  "An agent that may be at several places, [[p place] ..] or [[p place reading]
  ..], where nothing has changed yet."
  [world places]
  (mapv (fn [[p place reading]]
          {:place place :reading reading :weight p :overlay {}
           :features (update-vals (merge (get-in world [reading :shows place]) (get-in world [reading :agent])) chances)})
        places))

;; ---- worlds as the cases of `cutover-planning` have them ----

(defn- alike? [a b]
  (let [shared (count (filter (set b) a))] (<= 0.8 (/ (double shared) (max (count a) (count b))))))

(defn- counted
  "What came of arriving at what looks like `look`, {modality {value times}}. Looks
  that are only alike count as one, unless what came of them says otherwise."
  [by-look sizes look]
  (reduce-kv (fn [known other counts]
               (if (and (not= other look) (alike? other look)
                        (>= 0.0 (double (reduce + 0.0 (for [[m size] sizes] (distill/apart (get known m {}) (get counts m {}) size))))))
                 (merge-with (partial merge-with +) known counts)
                 known))
             (get by-look look {}) by-look))

(defn written
  "The world of a case. Of `outcomes` nothing is expected beforehand, which counts
  as much as one that was met."
  [{:keys [places outcomes met]}]
  (let [sizes (if (map? outcomes) outcomes {:outcome outcomes})
        by-look (reduce (fn [m [place outcome times]]
                          (reduce-kv (fn [m modality value] (update-in m [(:sensed (places place)) modality value] (fnil + 0) times))
                                     m (if (map? outcome) outcome {:outcome outcome})))
                        {} met)
        alphas (into {} (for [[place {:keys [sensed]}] places :let [counts (counted by-look sizes sensed)]]
                          [place (into {} (for [[m size] sizes]
                                            [m (mapv #(+ (/ 1.0 (double size)) (double (get-in counts [m %] 0))) (range size))]))]))
        share (fn [xs] (let [all (reduce + 0.0 xs)] (zipmap (range) (map #(/ (double %) all) xs))))]
    {nil {:shows (update-vals places (fn [{:keys [sensed]}] {:look sensed}))
          :leads (update-vals places (fn [{:keys [next]}] (update-vals next #(if (= :unmapped %) [[1.0 nil]] %))))
          :outcomes (update-vals alphas #(update-vals % share))
          :teaches (update-vals places (fn [{:keys [next]}] (into {} (for [[action to] next :when (alphas to)] [action (update-vals (alphas to) (comp vector efe-math/dirichlet-novelty))]))))}}))
