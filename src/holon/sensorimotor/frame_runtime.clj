(ns holon.sensorimotor.frame-runtime
  "An agent that knows its world as places. It has columns. Each has a patch of the senses, a
  pooler and a sequence memory that make codes of what comes by that, and a map (`frames`) that
  learns from the codes. What the columns believe of where they are is put to a vote. What the
  agent does follows from what they agree on and from what it needs (`place-plan`).

  `make-runtime` gives what never changes, and `start` an agent. That is data, but for the pooler
  and the sequence memory of each column. These belong to the state that `step` gave last, and to
  step an older one is an error once more was learned. `snapshot` and `restored` make copies.

  A step goes through the stages below, and each takes the runtime and the state and gives the
  state. All that was done is told by the end of it, so nothing is open between two steps:

    decide         what to do, by what is agreed and by the needs
    act            tells the world, and then each column what was done and what is agreed
    perceive       runs the sensors
    encode-htm     makes codes of what each column has in its patch
    observe-local  tells each map what was done and what came of it
    vote           asks what is agreed by now
    record         writes down what the step came to

  Only `observe-local` tells a map anything. What is agreed, and what a sequence memory expects,
  is not told to it: that comes of what the maps know, and would count twice.

  Nothing takes the attention elsewhere yet. What recalls goes between `vote` and `decide`,
  and what proposes a signal in another way, as a habit does, goes to the policy."
  (:require [holon.agent.inference-policy :as policy]
            [holon.agent.place-plan :as plan]
            [holon.canonical :as canonical]
            [holon.columns.column :as column]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames]
            [holon.sensory :as sensory]))

;; ---- the options ----

(defn each-by-itself
  "What is agreed if nobody knows how the columns go together: each goes on believing what it
  does, and counts as much as any other. With one column that is what this believes."
  [{:keys [heard links]}]
  (let [share (/ 1.0 (count heard))]
    {:agreed (update-vals heard (fn [{:keys [belief]}] (mapv #(update % :weight * share) belief))) :links links}))

(def a-column
  "What makes the codes of a column, by what each function is called in the options."
  {:make column/make :begin column/begin :encode column/encode :expect column/expect
   :snapshot column/snapshot :restored column/restored :cell->sdr topology/cell->sdr})

(def ^:private needed #{:env :sensors :columns :signals})

(def ^:private defaults
  {:htm a-column :vote each-by-itself :outcomes (constantly {}) :preferences {}
   :budget {:guesses 16 :ways 1 :asked {:rules 1 :ties 1 :readings 0}}
   :plan {} :policy {} :learn? true :seed 42})

(def ^:private functions "What it takes of what does the work elsewhere."
  {:env [:observe :step] :htm [:make :begin :encode :expect :snapshot :restored :cell->sdr]})

(defn- widths-of "Every width that columns say a sense has." [columns sense] (into #{} (keep #(get-in % [:senses sense])) (vals columns)))

(defn make-runtime
  "What an agent goes by, of these options. Any other is an error.

    :env          {:initial :observe :step}. (observe env) tells the `:inputs` {sensor input}, and the
                  `:need-values` if there are any. (step env {:action n :action-vector signal}) tells
                  the `:env` after it, whether that is `:terminal?` or was `:truncated?`, and then may
                  tell the `:final-observation`. The next episode begins with the `:env` it gave
    :sensors      [{:id :adapter :opts} ..], see `sensory/make-pipeline`. A block is a sense, `:sensor/block`
    :columns      {id {:senses {sense width} :own [sense ..]}}, the patch of each, and which of its senses
                  are likely to tell of the agent itself. A sense may be in several patches
    :htm          the functions of a column, `a-column` if not given: `:make`, `:begin`, `:encode`, `:expect`,
                  `:snapshot` and `:restored`, and `:cell->sdr`, that tells the code of a place
    :signals      all that can be done, a signal being what the map and the world get, [2] or [1 0]
    :vote         tells what the columns agree on, `each-by-itself` if not given. It is asked once in each
                  step for {:agreed {column [hypothesis ..]} :links l}, the weights adding up to one, by
                  {:heard {column {:belief :sensed?}} :links :attention :learn?}. What it learned
                  is in the `:links`, and it gets those that it gave the last time. The plan goes by them
                  if they are {#{[column place] [column place]} p}, how likely the two are together
    :outcomes     (outcomes needs answer) tells what a step brought, {what n}, by the needs before and
                  what the world answered. The maps learn that, and besides whether the episode was
                  `:over` by it. So nothing else can be called that
    :preferences  {what [nats ..]}, how good each n is, or a function of the needs that tells that
    :budget       for the maps, see `frames/observe-transition`
    :plan         more options for `place-plan/rollout`. It knows without them that nothing follows what is `:over`
    :policy       for `inference-policy/policy-posterior`, what it calls `:combine`
    :learn?       false for an agent that learns nothing more
    :seed         for all that it draws by chance"
  [options]
  (let [{:keys [sensors columns signals] :as runtime} (merge defaults options)]
    (when-let [unknown (seq (remove (into needed (keys defaults)) (keys options)))]
      (sensory/fail! "The runtime has no such option" {:unknown (vec unknown)}))
    (when-let [missing (seq (concat (remove options needed) (for [[option ks] functions k ks :when (not (fn? (get-in runtime [option k])))] [option k])))]
      (sensory/fail! "The runtime needs these options" {:missing (vec missing)}))
    (when-not (and (seq signals) (apply distinct? signals))
      (sensory/fail! "There have to be signals, and no two alike" {:signals signals}))
    (doseq [[id {:keys [senses own]}] columns]
      (when-not (and (seq senses) (every? senses own))
        (sensory/fail! "A column needs senses, and only those can be its own" {:column id :senses senses :own own})))
    (assoc runtime
           :signals (vec signals)
           :sensors (into {} (map (juxt :id :instance)) (:sensors (sensory/make-pipeline sensors)))
           :widths (into {} (map (juxt identity (partial widths-of columns))) (mapcat (comp keys :senses) (vals columns))))))

;; ---- names ----

;; What several columns believe has to say whose it is. So each name in it, of a place, a sense or a
;; reading, is [column name] there. `f` puts the column to a name, or takes it off.

(defn- looks-called [f looks] (update-keys looks f))
(defn- places-called [f places] (into {} (map (fn [[place looks]] [(f place) (looks-called f looks)])) places))

(defn- guard-called [f guard]
  (cond-> guard
    (:at guard) (update :at #(into #{} (map f) %))
    (:shows guard) (update :shows (partial looks-called f))
    (:agent guard) (update :agent (partial looks-called f))
    (:there guard) (update :there (partial places-called f))))

(defn- recalled-called [f {:keys [places links] :as recalled}]
  (cond-> recalled
    places (update :places (partial places-called f))
    links (assoc :links (into {} (map (fn [[[from looks signal to] p]] [[(f from) (looks-called f looks) signal (f to)] p])) links))))

(defn- called "A hypothesis with all its names by `f`." [f {:keys [place reading overlay recalled applied-rules] :as hypothesis}]
  (cond-> (update hypothesis :features (partial looks-called f))
    place (update :place f)
    reading (update :reading f)
    (:places overlay) (update-in [:overlay :places] (partial places-called f))
    (:unseen overlay) (update-in [:overlay :unseen] #(into #{} (map f) %))
    (:agent overlay) (update-in [:overlay :agent] (partial looks-called f))
    recalled (update :recalled (partial recalled-called f))
    applied-rules (assoc :applied-rules (into #{} (map (fn [rule-id] (update rule-id 1 (partial guard-called f)))) applied-rules))))

;; ---- one world ----

(defn- in-order "The columns in an order that does not change, as the first of several that are as good is taken." [columns]
  (sort-by (comp str key) columns))

;; All columns are in the same world at once. So the plan goes by what may be the case for all of them together: one
;; hypothesis of each, whose place is {column place}, of those that know it. A column that does not is left out of that

(defn- as-world
  "What `each` of some columns believes, {column hypothesis}, as one hypothesis, without how likely that is."
  [each]
  (let [known (for [[column h] each :when (:place h)] (called (partial vector column) h)) recalled (keep :recalled known)]
    (cond-> {:place (not-empty (into {} (map :place) known)) :features (into {} (mapcat :features) known) :overlay (or (apply merge-with into (map :overlay known)) {})}
      (seq known) (assoc :reading (into {} (keep :reading) known))
      (seq recalled) (assoc :recalled (apply merge-with into recalled))
      (some :applied-rules (vals each)) (assoc :applied-rules (into #{} (mapcat :applied-rules) known)))))

(defn- as-column
  "What such a hypothesis says of a `column`, in the names of that. If it does not know where it is that is all."
  [{:keys [place reading features overlay recalled]} column]
  (if-not (contains? place column)
    {:place nil :weight 1.0 :features {} :overlay {}}
    (let [own? (fn [name] (= column (first name))) looks (partial into {} (filter (comp own? key))) {:keys [places unseen agent]} overlay]
      (called peek (cond-> {:place [column (place column)] :weight 1.0 :features (looks features)
                            :overlay (into {} (filter (comp seq val)) {:places (looks places) :unseen (into #{} (filter own?) unseen) :agent (looks agent)})}
                     (contains? reading column) (assoc :reading [column (reading column)])
                     recalled (assoc :recalled (cond-> recalled (:places recalled) (update :places looks) (:links recalled) (update :links (partial into {} (filter (comp own? first key)))))))))))

(defn- in-looks
  "The hypotheses of a column as [[weight hypothesis] ..], one for each way in which what is shown may turn out, the weights
  adding up to one. The order is that of what they say, so it does not hang on that in which they come."
  ([hypotheses]
   (in-looks hypotheses nil))
  ([hypotheses ce-caches]
   (let [each (vec (for [{:keys [place weight features] :as h} hypotheses
                         [p shown] (if place (plan/each-look features) [[1.0 {}]])
                         :let [w (* (double weight) (double p))]
                         :when (pos? w)]
                     [w (assoc (dissoc h :weight) :features shown)]))
         n (count each)]
     (if (<= n 1)
       (if (zero? n) [] [[1.0 (second (nth each 0))]])
       (let [all (double (reduce + 0.0 (sort (map first each))))
             [ce-place ce-reading ce-feat ce-full] (or ce-caches [(volatile! {}) (volatile! {}) (volatile! {}) (volatile! {})])
             edn-of (fn [cache x]
                      (if-let [e (find @cache x)]
                        (val e)
                        (let [s (canonical/canonical-edn x)]
                          (when (> (count @cache) 4096) (vreset! cache {}))
                          (vswap! cache assoc x s)
                          s)))
             cmp (fn [[_ a] [_ b]]
                   (let [pa (:place a) pb (:place b)
                         c (if (or (identical? pa pb) (= pa pb))
                             0
                             (compare (edn-of ce-place pa) (edn-of ce-place pb)))]
                     (if-not (zero? c)
                       c
                       (let [ra (:reading a) rb (:reading b)
                             c2 (if (or (identical? ra rb) (= ra rb))
                                  0
                                  (compare (edn-of ce-reading ra) (edn-of ce-reading rb)))]
                         (if-not (zero? c2)
                           c2
                           (if (and (identical? (:applied-rules a) (:applied-rules b))
                                    (identical? (:outcome-dist a) (:outcome-dist b))
                                    (identical? (:overlay a) (:overlay b))
                                    (identical? (:parameter-novelty a) (:parameter-novelty b))
                                    (identical? (:recalled a) (:recalled b)))
                             (compare (edn-of ce-feat (:features a)) (edn-of ce-feat (:features b)))
                             (compare (edn-of ce-full a) (edn-of ce-full b))))))))]
         (mapv (fn [[w h]] [(/ (double w) all) h]) (sort cmp each)))))))

(def ^:private hardly "A weight that only comes of rounding." 1.0e-12)

(defn- fitted
  "How likely pairs [i j] are together by what `links` tell, {[i j] p}, so that no more than `these` and `those` come of it, the
  weights of all i and of all j."
  [links these those]
  (let [sums (fn [side pairs] (reduce (fn [m [pair p]] (update m (nth pair side) (fnil + 0.0) p)) {} pairs))
        scaled (fn [side weights most pairs] (let [all (sums side pairs)] (into (sorted-map) (for [[pair p] pairs :let [i (nth pair side)]] [pair (* (double p) (min (double most) (/ (double (nth weights i)) (double (all i)))))]))))]
    ;; to make the one side right makes the other a little wrong again, and less so each time if there is a way at all
    (scaled 0 these 1.0 (nth (iterate #(scaled 1 those Double/POSITIVE_INFINITY (scaled 0 these Double/POSITIVE_INFINITY %)) (into (sorted-map) links)) 100))))

(defn- paired
  "How likely each of `these` weights goes with each of `those`, {[i j] p}, so that both stay what they are: first by what `links`
  tell of a pair, and what is left of them the likeliest with the likeliest. Of those that are as likely the first is taken."
  [links these those]
  (let [so-far (if (seq links) (fitted links these those) (sorted-map))
        less (fn [side weights] (reduce (fn [left [pair p]] (update left (nth pair side) - p)) weights so-far))
        rounded (fn [w] (Math/round (/ (double w) (double hardly)))) most (fn [left] (reduce (fn [best i] (if (< (rounded (nth left best)) (rounded (nth left i))) i best)) (range (count left))))]
    (loop [these (less 0 these) those (less 1 those) pairs so-far]
      (let [i (most these) j (most those) p (min (double (nth these i)) (double (nth those j)))]
        (if (<= p (double hardly))
          (into (sorted-map) (filter (fn [[_ p]] (< (double hardly) (double p)))) pairs)
          (recur (update these i - p) (update those j - p) (update pairs [i j] (fnil + 0.0) p)))))))

(defn- together
  "What may be the case for several columns at once, [[weight {column hypothesis}] ..], by what each believes by itself, {column
  [[weight hypothesis] ..]} (`in-looks`). Every column goes on believing just that. These are no more than all their hypotheses
  together, if the links tell nothing.

  Which hypothesis of one goes with which of another nobody told if there are no `links`, {#{[column place] [column place]} how
  likely these are together}. Then the likeliest are taken to go together. THAT IS AN ASSUMPTION, AND IT ERRS TO ONE SIDE: of all
  that may be so it leaves about the least doubt. So columns that each know something else seem to know more together than they do, and
  to find out where the agent is seems worth too little, but never too much. To take them for independent would err to the other
  side: what several columns know alike would count once for each."
  [links beliefs]
  (let [[[column belief] & more] (in-order beliefs) told (if (map? links) links {})]
    (reduce (fn [so-far [column belief]]
              (let [tells (fn [each {:keys [place]}] (when place (seq (for [[other {there :place}] each :let [p (when there (told #{[other there] [column place]}))] :when p] p))))
                    links (when (seq told) (into {} (for [[i [_ each]] (map-indexed vector so-far) [j [_ h]] (map-indexed vector belief) :let [p (some->> (tells each h) (reduce *))] :when (and p (pos? (double p)))] [[i j] (double p)])))]
                (vec (for [[[i j] p] (paired links (mapv first so-far) (mapv first belief))] [p (assoc (second (nth so-far i)) column (second (nth belief j)))]))))
            (mapv (fn [[w h]] [w {column h}]) belief) more)))

(defn- mean-weighted
  "Weighted mean of `xs` by `^doubles shares` (same length `n`), recursively over maps, vectors, and numbers."
  [^doubles shares xs]
  (let [n (alength shares)]
    (if (= 1 n)
      (nth xs 0)
      (let [x (loop [i 0]
                (when (< i n)
                  (let [v (nth xs i)]
                    (if (some? v) v (recur (inc i))))))]
        (cond
          (map? x)
          (let [ks (loop [i 0 ks (transient #{})]
                     (if (= i n)
                       (persistent! ks)
                       (let [m (nth xs i)]
                         (recur (inc i) (if (seq m) (reduce-kv (fn [s k _] (conj! s k)) ks m) ks)))))]
            (persistent!
              (reduce (fn [acc k]
                        (let [sub (loop [i 0 v (transient [])]
                                    (if (= i n)
                                      (persistent! v)
                                      (let [m (nth xs i)]
                                        (recur (inc i) (conj! v (when m (get m k)))))))]
                          (assoc! acc k (mean-weighted shares sub))))
                      (transient {}) ks)))

          (vector? x)
          (let [mx (loop [i 0 mx 0]
                     (if (= i n)
                       mx
                       (let [v (nth xs i) c (if v (count v) 0)]
                         (recur (inc i) (if (> c mx) c mx)))))]
            (loop [j 0 out (transient [])]
              (if (= j mx)
                (persistent! out)
                (let [s (loop [i 0 acc 0.0]
                          (if (= i n)
                            acc
                            (let [v (nth xs i) elem (when (and v (< j (count v))) (nth v j))]
                              (recur (inc i) (+ acc (* (aget shares i) (double (or elem 0.0))))))))]
                  (recur (inc j) (conj! out s))))))

          :else
          (loop [i 0 acc 0.0]
            (if (= i n)
              acc
              (recur (inc i) (+ acc (* (aget shares i) (double (or (nth xs i) 0.0))))))))))))

(defn- believed
  "Where the agent may be by what is `agreed`, as hypotheses of one world, and how much each column `:counts`. That goes for what
  they tell of what a signal brings, as there is only one of it, and not for where they take themselves to be."
  [links agreed]
  (let [counts (into {} (for [[column belief] agreed :let [all (reduce + 0.0 (sort (map :weight belief)))] :when (pos? (double all))] [column all]))]
    {:counts counts
     :belief (if (next counts)
               (mapv (fn [[weight each]] (assoc (as-world each) :weight weight)) (together links (into {} (for [column (keys counts)] [column (in-looks (agreed column))]))))
               (vec (for [column (keys counts) h (agreed column)] (assoc (as-world {column h}) :weight (:weight h)))))}))

(defn- telling
  "What tells what comes of a signal by a hypothesis of one world: a function of the maps, the belief, the signal and the budget, as
  the plan asks it. Those columns tell it that know where they are by that, or all if none does, each once for the same."
  [links counts maps]
  (let [several? (next counts)
        ce-caches (when several? [(volatile! {}) (volatile! {}) (volatile! {}) (volatile! {})])
        tell (memoize (fn [column h signal budget]
                        (cond-> (frames/generative-step (maps column) [h] signal budget) several? (update :hypotheses in-looks ce-caches))))]
    (fn [_ [{:keys [place] :as here}] signal budget]
      (let [columns (mapv key (in-order (or place counts)))
            n-cols (count columns)
            answers (into {} (for [column columns] [column (tell column (as-column here column) signal budget)]))
            all (double (reduce + 0.0 (map counts columns)))
            shares (double-array n-cols)
            _ (dotimes [i n-cols] (aset shares i (/ (double (counts (nth columns i))) all)))
            of-all (fn [f] (mean-weighted shares (mapv f columns)))
            od-cache (volatile! {})
            pn-cache (volatile! {})
            lessons (map (comp :transition-novelty answers) columns)
            as-told (fn [each]
                      (let [od (if (= 1 n-cols)
                                 (:outcome-dist (get each (nth columns 0)))
                                 (let [xs (mapv #(:outcome-dist (get each %)) columns)]
                                   (or (get @od-cache xs)
                                       (let [r (mean-weighted shares xs)] (vswap! od-cache assoc xs r) r))))
                            pn (if (= 1 n-cols)
                                 (:parameter-novelty (get each (nth columns 0)))
                                 (let [xs (mapv #(:parameter-novelty (get each %)) columns)]
                                   (or (get @pn-cache xs)
                                       (let [r (mean-weighted shares xs)] (vswap! pn-cache assoc xs r) r))))]
                        (assoc (as-world each) :outcome-dist od :parameter-novelty pn)))
            ends (if several? (together links (update-vals answers :hypotheses)) (for [[column {:keys [hypotheses]}] answers h hypotheses] [(:weight h) {column h}]))]
        (when-not (and (every? some? lessons) (apply = (map count lessons)))
          (sensory/fail! "Each column has to tell of as many tries what they teach" {:tries (mapv #(some-> % count) lessons)}))
        {:hypotheses (mapv (fn [[weight each]] (assoc (as-told each) :weight weight)) ends)
         :transition-novelty (of-all (comp :transition-novelty answers)) :complete? (every? :complete? (vals answers))
         ;; what one of them did not look for the others may not know of
         :untold (reduce + (reduce max (map :untold (vals answers)))
                         (for [[weight each] ends :when (and (some :place (vals each)) (some (fn [[column h]] (not (or (:place h) (:complete? (answers column))))) each))] weight))}))))

(defn- links-from "How signals lead on from a place, as its column tells it. Nobody can tell that of where nothing is known." [maps [column place]]
  (let [f (partial vector column)]
    (for [link (when place (frames/guarded-links (maps column) place))] (cond-> (update link :guard (partial guard-called f)) (:to link) (update :to f)))))

;; ---- the stages ----

(defn- learns?
  "Whether anything is learned now. If a map only follows an episode, as nothing was learned of some step in it, nothing else
  learns from the rest of that either. The next one can be learned from, and a map only says so once it has begun."
  [{:keys [learn?]} {:keys [columns now]}]
  (boolean (and learn? (or (and now (nil? (:signal now))) (not-any? (comp :kept :map) (vals columns))))))

(defn- decide
  "Takes the signal that the policy draws by how good each is by the plan. That knows that all is over if the
  world says so, and there is nothing to find out of the world for who does not learn."
  [{:keys [signals preferences plan policy] :as runtime} {:keys [columns agreed links needs random] :as state}]
  (let [known (update-vals columns (comp frames/in-thought :map)) {:keys [belief counts]} (believed links agreed)
        {:keys [scores focus] :as planned}
        (plan/rollout known belief signals
                      (cond-> (assoc plan :step (telling links counts known) :links links-from :ending (assoc (:ending plan) :over #{true})
                                     :preferences (if (fn? preferences) (preferences needs) preferences))
                        ;; what it is told of where it is counts all the same, as that is nothing learned
                        (not (learns? runtime state)) (assoc :parameter-novelty-weight 0.0 :transition-novelty-weight 0.0)))
        by-number (into {} (keep-indexed (fn [n signal] (when-let [score (scores signal)] [n score]))) signals)
        {:keys [action rng-state] likely :scores}
        (policy/policy-posterior {:efe {:scores by-number} :combine (assoc policy :rng-state random)})]
    (assoc state :random (or rng-state random)
           :decision (assoc (select-keys planned [:chosen :efes :left-out :stopped])
                            :signal (signals action) :likely (update-keys likely signals) :way focus))))

(defn- act
  "Gives the signal to the world, and keeps what that answers until it is told. A column only gets
  to know of it once it was done: where it was then by itself, and by all of them."
  [{:keys [env signals outcomes htm] :as runtime} {:keys [decision needs agreed] :as state}]
  (let [{:keys [signal]} decision {:keys [expect cell->sdr]} htm
        answer ((:step env) (:env state) {:action (.indexOf signals signal) :action-vector signal}) brought (outcomes needs answer)
        expecting (fn [[id {known :map :as column}]]
                    (let [likely #(some-> (column/likeliest %) (update :place cell->sdr))]
                      [id (update column :htm expect signal (assoc (likely (frames/place-belief known)) :agreed (:place (likely (agreed id)))) {:learn? (learns? runtime state)})]))]
    (when-not (contains? answer :env)
      (sensory/fail! "The step of the :env has to tell the :env after it" {:answer answer}))
    (when (contains? brought :over)
      (sensory/fail! "Whether the episode is :over is told by the world, so no other outcome can be called that" {:outcome brought}))
    (-> state
        (assoc :env (:env answer) :needs (or (:need-values answer) needs)
               :now {:signal signal :outcome (assoc brought :over (true? (:terminal? answer))) :ends (first (filter answer [:terminal? :truncated?])) :look (:final-observation answer)})
        (update :columns #(into {} (map expecting) %)))))

(defn- sensed
  "What the sensors make of the `inputs`: how far each is by now, and what is there by all of them,
  {sense block}. A sensor without an input stays as it was."
  [{:keys [sensors widths]} so-far inputs]
  (when-let [unknown (seq (remove sensors (keys inputs)))]
    (sensory/fail! "There is an input, but no such sensor" {:unknown (vec unknown)}))
  (let [ran (for [[id input] inputs :when (some? input)] (into [id] (sensory/observe (merge (sensors id) (so-far id)) input)))
        blocks (into {} (remove (comp :change? val)) (:blocks (sensory/fuse-observations (into {} (map (fn [[id _ observation]] [id observation])) ran))))]
    (when-let [others (seq (for [[sense {:keys [width]}] blocks :when (not= #{width} (widths sense))] {:sense sense :width width :told (widths sense)}))]
      (sensory/fail! "Each sense has to be in a patch, with its width" {:senses (vec others)}))
    [(into so-far (map (fn [[id instance]] [id (select-keys instance [:state :step])])) ran) blocks]))

(defn- perceive
  "Runs the sensors, on the last look if the episode is over and there was one. What is covered is
  left out, as that does not tell that nothing is there: a sensor without an input, and a block that
  is not `:visible?`."
  [{:keys [env] :as runtime} {:keys [now needs sensors] :as state}]
  (let [{:keys [inputs need-values] :as look} (if (:ends now) (:look now) ((:observe env) (:env state)))
        _ (when-not (or (contains? look :inputs) (and (:ends now) (nil? look)))
            (sensory/fail! "A look has to tell the :inputs, {} if there are none" {:look look}))
        [sensors blocks] (sensed runtime sensors inputs)
        told (into {} (for [[sense {:keys [sdr visible?] :or {visible? true}}] blocks :when visible?] [sense (vec sdr)]))]
    (assoc state :sensors sensors :needs (or need-values needs) :now (assoc (dissoc now :look) :sensed told))))

(defn- encode-htm
  "Has each column make codes of what there is of its patch, and keeps which of its senses were `:covered`."
  [{:keys [columns htm] :as runtime} {:keys [now] :as state}]
  (reduce (fn [state [id {:keys [senses]}]]
            (let [patch (select-keys (:sensed now) (keys senses))
                  [column codes] ((:encode htm) (get-in state [:columns id :htm]) patch {:learn? (learns? runtime state)})]
              (-> state
                  (assoc-in [:columns id :htm] column)
                  (assoc-in [:now :columns id] (assoc codes :covered (into #{} (remove patch) (keys senses)))))))
          state columns))

(defn- observe-local
  "Tells each map what was done, what that brought, and the codes of what its column sensed then. If
  the world ended the episode by that, it brought that it is `:over`. Without a signal an episode
  begins."
  [{:keys [columns budget learn?]} {:keys [now] :as state}]
  (reduce (fn [state [id {:keys [own]}]]
            (let [{agent true place false} (group-by (comp boolean (set own) key) (get-in now [:columns id :shows]))
                  told (cond-> (select-keys now [:signal :outcome]) place (assoc :shows (into {} place)) agent (assoc :agent (into {} agent)))
                  {learned :state :as came} (frames/observe-transition (get-in state [:columns id :map]) told (assoc budget :learn? learn?))]
              (-> state
                  (assoc-in [:columns id :map] learned)
                  (update-in [:now :columns id] merge (select-keys came [:log-likelihood :left-out])))))
          state columns))

(defn- vote
  "Asks what is agreed. A column that sensed nothing says so, and what it believes all the same."
  [{agree :vote :as runtime} {:keys [columns links attention now] :as state}]
  (let [heard (fn [[id {known :map}]] [id {:belief (frames/place-belief known) :sensed? (boolean (seq (get-in now [:columns id :shows])))}])
        {:keys [agreed links]} (agree {:heard (into {} (map heard) columns) :links links :attention attention :learn? (learns? runtime state)})]
    (when-not (and (some seq (vals agreed)) (every? columns (keys agreed)))
      (sensory/fail! "A vote has to tell what is agreed, {column [hypothesis ..]}" {:agreed agreed}))
    (assoc state :agreed agreed :links links)))

(defn- record
  "Writes down what the look or the step came to, and whether another episode begins now."
  [_ {{:keys [signal ends] :as now} :now :as state}]
  (cond-> (-> state (dissoc :now) (assoc :last (dissoc now :sensed)))
    signal (update :steps inc)
    ends (-> (assoc :begins? true) (update :episodes inc))))

(defn- looked "What an agent makes of what there is to be sensed." [runtime state]
  (reduce (fn [state stage] (stage runtime state)) state [perceive encode-htm observe-local vote record]))

;; ---- the agent ----

(defn start
  "An agent that has learned nothing and has not looked yet:

    :columns    {id {:htm :map}}, a handle and a state of `frames`
    :agreed     where the agent is by the last vote, {column [hypothesis ..]}, and what that has learned
                of how the columns go together, `:links`
    :attention  where the focus is
    :sensors    how far each sensor is, {id {:state :step}}
    :needs      what was told of them last
    :random     where its random numbers are
    :steps      how many it took, and in how many `:episodes` that are over
    :begins?    whether the next look is the first one of an episode
    :decision   what it did last and why: the `:signal`, how `:likely` each was, which one was `:chosen` by the
                plan alone, the `:efes`, how much of what may come was `:left-out` and why it `:stopped`, and
                the `:way` that is meant (the `:focus` of `rollout`). The names in that are [column name]
    :last       what came of it: `:signal`, `:outcome` as it was told to the maps, how it `:ends` the episode, and
                for each of the `:columns` which senses were `:covered`, the codes, and what the map made of them
    :env        where the world is"
  [{:keys [env columns htm signals seed]}]
  {:columns (into {} (map-indexed (fn [n [id {:keys [senses]}]]
                                    [id {:htm ((:make htm) {:senses senses :signals signals :seed (+ (long seed) (inc (long n)))}) :map frames/nothing}])
                                  (in-order columns)))
   :agreed {} :links nil :attention nil :sensors {} :needs nil :random seed :steps 0 :episodes 0 :begins? true :env (:initial env)})

(defn begin
  "The agent once it has looked for the first time in an episode. `step` does that where it was not
  done. The sensors and the sequence memories begin anew."
  [{:keys [sensors htm] :as runtime} {:keys [begins?] :as state}]
  (if-not begins? state
          (looked runtime (-> state
                              (assoc :begins? false :sensors (update-vals sensors #(select-keys (sensory/reset %) [:state :step])))
                              (update :columns update-vals #(update % :htm (:begin htm)))))))

(defn step "The agent one step later." [runtime state]
  (->> (begin runtime state) (decide runtime) (act runtime) (looked runtime)))

(defn snapshot
  "The agent as data, also what its columns have learned. What the way that is meant asks for is looked
  up by that, if nobody did before."
  [{:keys [htm]} {:keys [decision] :as state}]
  (cond-> (update state :columns update-vals #(update % :htm (:snapshot htm)))
    decision (update-in [:decision :way :way] vec)))

(defn restored
  "An agent from a `snapshot`, that goes on as the one that this was taken of. There may be any number
  of them, and a runtime that says so makes one that learns nothing more."
  [{:keys [htm]} data]
  (update data :columns update-vals #(update % :htm (:restored htm))))
