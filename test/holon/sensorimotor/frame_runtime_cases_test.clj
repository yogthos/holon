(ns holon.sensorimotor.frame-runtime-cases-test
  "What has to hold of any agent in the worlds of the cutover, asked of the runtime on places.
  What the engine can not do yet is `waiting`: that has to fail until it can, and only there."
  (:require [clojure.test :as test :refer [deftest is testing]]
            [holon.columns.frames :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.senses :as senses]
            [holon.columns.walks :as walks]
            [holon.sensorimotor.cutover-places :as cases]
            [holon.sensorimotor.cutover-transitions :as steps]
            [holon.sensorimotor.frame-runtime :as rt]
            [holon.sensorimotor.told-sensor :as sensor]))

;; --- the worlds of `cutover-places` as those of a runtime ---------------------

(defn- by-sense "What a look is to each sense. If there is only one that is all of it." [look] (if (map? look) look {:look look}))
(defn- senses-of [{:keys [looks]}] (keys (by-sense (or (first (filter map? (vals looks))) :any))))
(defn- bits [what] (if (nil? what) [] (walks/pattern what)))

(defn- signals-of "What is done, as signals. An action that is a number has only one part." [{:keys [actions] :or {actions [0 1]}}]
  (mapv #(if (sequential? %) % [%]) actions))

(defn- env
  "Such a world as the environment of a runtime. It keeps what it was given as :did."
  [{:keys [actions by] :or {actions [0 1]} :as world}]
  (let [see (fn [{:keys [step] :as now}]
              (let [look (@#'cases/look world now) shown (by-sense (if (= :spoiled look) [:spoiled step] look))]
                {:inputs {:eye (into {} (for [sense (senses-of world)] [sense (if (contains? shown sense) (bits (shown sense)) :hidden)]))}}))]
    {:initial (@#'cases/begun world 0 0)
     :observe see
     :step (fn [now {:keys [action action-vector]}]
             (let [did (if (= :parts by) action-vector (nth actions action))
                   {:keys [to brings ends then]} (@#'cases/led world now did)]
               (cond-> {:env (assoc then :did did) :events (if brings [brings] [])}
                 ends (assoc ends true :final-observation (see {:at to :step (inc (:step now))})))))}))

(defn- coder
  "What tells the code of what one sense of the only column senses: a column that is new, as codes do
  not change by what is learned."
  [runtime]
  (let [fresh (get-in (rt/start runtime) [:columns :only :htm])]
    (memoize (fn [sense bits] (get-in ((:encode rt/a-column) fresh {sense bits} {:learn? false}) [1 :shows sense])))))

(def ^:private what-it-brings {nil 0 :goal 1 :hazard 2})
(def ^:private wanting "What a step brings, and how good that is."
  {:outcomes (fn [_ {[brings] :events}] {:brings (what-it-brings brings)}) :preferences {:brings [0.0 2.0 -2.0]}})

(defn- agent-in [world {:keys [hurried?]}]
  (let [widths (zipmap (senses-of world) (repeat 150))
        options (merge wanting {:env (env world) :sensors [(sensor/told :eye widths)]
                                :columns {:only {:senses (update-keys widths #(keyword "eye" (name %)))}}
                                :signals (signals-of world) :policy {:selection-mode :argmax} :plan {:budget {:nodes 32}}})
        ;; what it does if nothing is said is to hurry
        runtime (rt/make-runtime (cond-> options (false? hurried?) (assoc :budget {:guesses 16 :ways 1 :asked {:rules 3 :ties 1 :readings 1}})))]
    {:world world :runtime runtime :code (coder runtime) :state (rt/start runtime)}))

(defn- told-to "The runtime for one step in which the agent is told what to do. That is a proposal which outweighs all others." [{:keys [signals] :as runtime} act]
  (assoc runtime
         :plan {:budget {:nodes 2 :least 2 :beam 1 :steps 1}}
         :policy {:selection-mode :argmax :extra-proposals {:told {(.indexOf signals (if (sequential? act) act [act])) 1000.0}} :log-extra-weights {:told 1.0}}))

(defn- foretold
  "How likely each look is after an action, by what an agent `knew` when it decided."
  [{:keys [knew world code]} action]
  (let [{known :map} (get-in knew [:columns :only]) named (fn [sense] (keyword "eye" (name sense))) signal (if (sequential? action) action [action])
        all (distinct (map #(get (:looks world) % %) (concat (:starts world) (keep :to (concat (vals (:leads world)) (vals (:instead world)))))))
        number (memoize (fn [sense what] (looks/recognize (get-in known [:senses (named sense)]) (code (named sense) (bits what)))))]
    (reduce (fn [likely {:keys [weight features]}]
              (reduce (fn [likely look]
                        (let [p (reduce * weight (for [[sense what] (by-sense look)] (get-in features [(named sense) (number sense what)] 0.0)))]
                          (cond-> likely (pos? p) (update look (fnil + 0.0) p))))
                      likely all))
            {} (filter :place (:hypotheses (frames/generative-step known (frames/place-belief known) signal {}))))))

(def ^:private on-places
  {:start agent-in
   :step (fn [{:keys [world runtime state] :as agent}]
           (let [act (nth (:acts world) (:steps state)) knew (rt/begin runtime state)]
             (assoc agent :knew knew :state (rt/step (cond-> runtime (some? act) (told-to act)) knew))))
   :restored (fn [{:keys [runtime] :as agent}] (update agent :state #(rt/restored runtime (rt/snapshot runtime %))))
   :frozen (fn [agent] (assoc-in agent [:runtime :learn?] false))
   :did (comp :did :env :state)
   :planned (fn [{:keys [world runtime state]}] (nth (:actions world [0 1]) (.indexOf (:signals runtime) (get-in state [:decision :chosen]))))
   :foretells foretold})

;; --- those of `cutover-transitions` --------------------------------------------

(def ^:private camera "Has a pattern for each picture." {:id :cam :adapter {:id :cam :observe (fn [_ picture] {:blocks {:look {:modality :cam :width 150 :sdr (walks/pattern picture)}}})}})
(defn- seen-at "The code of what is seen at a place of that name." [{:keys [code]} name] (code :cam/look (walks/pattern (@#'steps/pictures name))))

(defn- walker-in "An agent that does what the world has it do, over and over." [{:keys [leads] :as world} how]
  (let [runtime (rt/make-runtime (merge wanting {:env (steps/env world how) :sensors [camera] :columns {:only {:senses {:cam/look 150}}}
                                                 :signals (mapv vector (sort (distinct (map second (keys leads)))))}))]
    {:world (update world :acts cycle) :runtime runtime :code (coder runtime) :state (rt/start runtime)}))

(defn- known [{:keys [columns]}] (get-in columns [:only :map]))
(defn- most "What there is most of, nil if there is nothing." [amounts] (when (seq amounts) (key (apply max-key val amounts))))

;; One place can show several looks, one after the other. So what the cases call a place is a place
;; together with what it shows

(defn- shown-there [{:keys [place features]}] [place (most (:cam/look features))])
(defn- likeliest "What a belief holds for most likely of `f`, by all that know where the agent is." [f belief]
  (most (reduce (fn [sums {:keys [weight] :as h}] (update sums (f h) (fnil + 0.0) weight)) {} (filter :place belief))))

(defn- places "Where a map has the agent at each moment, nil if nothing was seen then." [{:keys [log] :as known}]
  (vec (map-indexed (fn [moment [_ _ {look :cam/look}]] (when look [(frames/place-ref known moment) look])) log)))

(defn- gone
  "The steps in a map, [{:from :action :to :brought} ..]. It is `:over` to where the world ended all and
  showed nothing, and nil if nobody knows where that was."
  [{:keys [log] :as known}]
  (let [at (places known)]
    (for [[moment [signal _ _ brought]] (map-indexed vector log) :when signal :let [brought (senses/outcome-of known brought)]]
      {:from (at (dec moment)) :action (first signal) :to (or (at moment) (when (:over brought) :over)) :brought brought})))

(defn- table "What a map has counted, {[from action to] times}." [known]
  (frequencies (map (juxt :from :action :to) (filter :to (gone known)))))

(defn- place-of "Where a map has what is seen at a place of that name. If that is at several places it is where it was most often." [agent {:keys [log] :as known} name]
  (most (frequencies (keep (fn [[place [_ {seen :cam/look}]]] (when (= (seen-at agent name) seen) place)) (map vector (places known) log)))))

(defn- maps-in
  "What all maps that there are in an agent have learned, wherever they are. One that only follows a
  visit has that as `:kept`."
  [x]
  (cond (and (map? x) (:log x)) [(or (:kept x) x)]
        (map? x) (mapcat maps-in (vals x))
        (sequential? x) (mapcat maps-in x)))

(defn- told-of "The agent, told of a step that it did not take. That is a visit of its own, with a look at either end." [agent {:keys [from action to]}]
  (update-in agent [:state :columns :only :map]
             (fn [known] (reduce (fn [known told] (:state (frames/observe-transition known told {}))) known
                                 [{:shows {:cam/look (seen-at agent from)}} {:signal [action] :shows {:cam/look (seen-at agent to)}}]))))

(def ^:private on-steps
  (merge on-places
         {:start walker-in
          :learned told-of
          :place (fn [{:keys [state] :as agent} name] (place-of agent (known state) name))
          :transitions (comp table known :state)
          :stays (fn [{:keys [state]}]
                   (reduce (fn [stays [[from action to] times]] (update stays [from action] (fnil (partial mapv +) [0 0]) (if (= from to) [times 0] [0 times]))) {} (table (known state))))
          :outcomes (fn [{:keys [state]}] (frequencies (keep (comp {1 :goal 2 :hazard} :brings :brought) (gone (known state)))))
          :kept (comp frequencies (partial map table) maps-in :state)}))

(def ^:private as-it-decided
  "Where the agent took itself to be when it acted, by what the plan was given, and what it took the
  places for by then. It may have changed its mind since, and take two of them for one."
  (merge on-steps {:from (fn [{:keys [knew]}] (likeliest shown-there (get-in knew [:agreed :only])))
                   :place (fn [{:keys [knew] :as agent} name] (place-of agent (known knew) name))}))

;; --- the cases -------------------------------------------------------------

(defn- missed "What `case` finds wrong with the agent of `path`, [{:where [..] :expected form} ..]. What ends it is :thrown." [case path]
  (let [found (atom []) note (fn [what] (swap! found conj (assoc what :where (vec (reverse test/*testing-contexts*)))))]
    (binding [test/report (fn [{:keys [type] :as told}] (when (#{:fail :error} type) (note (select-keys told [:expected]))))]
      (try (case path) (catch Exception e (note {:thrown (ex-message e)}))))
    @found))

(defn- in-brief
  "The path, but its agent asks for no rules and no ties, and keeps few guesses. With all that the
  runtime does if nothing is said these cases hold as well, and take up to three times as long."
  [path]
  (update path :start (fn [start] (fn [world how] (assoc-in (start world how) [:runtime :budget] {:guesses 4 :ways 0 :asked {:rules 0 :ties 0 :readings 0}})))))

(deftest a-step-counts-once (steps/a-step-counts-once (in-brief on-steps)))
(deftest a-step-keeps-its-places-when-room-is-made (steps/a-step-keeps-its-places-when-room-is-made (in-brief on-steps)))
(deftest an-ending-is-learned (steps/an-ending-is-learned (in-brief on-steps)))
(deftest it-acts-from-where-it-is (steps/it-acts-from-where-it-is (in-brief as-it-decided)))
(deftest what-is-learned-is-kept-once (steps/what-is-learned-is-kept-once (in-brief on-steps)))

(deftest what-is-right-is-done-at-each-place (cases/what-is-right-is-done-at-each-place (in-brief on-places)))
(deftest what-is-planned-learned-and-done-is-one-action
  ;; There is no habit yet, so there is only the plan to ask
  (cases/what-is-planned-learned-and-done-is-one-action (assoc (in-brief on-places) :habit (:planned on-places))))
(deftest restored-it-goes-on-as-it-was (cases/restored-it-goes-on-as-it-was on-places))

(def ^:private with-a-false-short-cut
  "Something good is eight steps away, and at each place there is a way to end it for nothing. The last look
  then shows the place next to what is good, so it would be a short cut if it went on from there. The agent has
  tried all of it once, and then may do what it likes."
  (let [world (fn [places]
                (let [n (count places) down (for [i (range n)] (concat (repeat i 0) [1]))]
                  {:starts [(first places)] :acts (concat (apply concat (repeat n 0) down) (repeat n nil))
                   :leads (into {} (for [[at to] (partition-all 2 1 places) [action led] {0 (if to {:to to} {:brings :goal :ends :terminal?}) 1 {:to (peek places) :ends :terminal?}}] [[at action] led]))}))]
    {"rooms" (world [:porch :hall :stairs :landing :kitchen :pantry :yard :gate]) "algebra" (world [1 2 4 8 16 32 64 128])}))

(deftest it-does-not-go-on-in-thought-from-where-it-is-over
  (doseq [[domain world] with-a-false-short-cut]
    (testing domain
      (let [path (in-brief on-places) chosen (map (comp :action first) (@#'cases/of-its-own world (@#'cases/walked path world {})))]
        (is (= (repeat 8 0) chosen) "nothing follows the last look, so only the long way leads to what is good")))))

(def ^:private waiting
  "What does not hold yet, and why, [case path where], `where` being all that is wrong, so nothing else can go wrong unnoticed. The
  runtime does not work around it: it tells the maps what was sensed, and leaves out what was covered."
  {"a look that was never seen before leaves nothing to go by"
   [cases/a-bad-look-is-not-learned-as-seen on-places (set (for [domain ["rooms" "algebra"] step (range 60 86 5)] [domain (str "step " step)]))]
   "a sense that the map takes for the agent's own is missing, and it is taken to be what it was, though the signal changes it"
   [cases/what-is-missing-is-not-what-is-there on-places #{["algebra" "step 50, without above"]}]
   "the same if all are, and what was done in the dark counts for nothing once all is gone through again, so less is known then"
   [cases/what-is-covered-is-only-gone-past on-places #{["algebra" "step 26, without above and odd"] ["rooms"] ["algebra"]}]
   "a place that was come to once by each of two ways is taken for two"
   [steps/a-step-between-unseen-places-is-learned on-steps #{["4 steps, room for 4"]}]})

(deftest what-waits-for-the-engine
  (doseq [[why [case path where]] waiting :let [wrong (set (map :where (missed case path)))]]
    (testing why
      (is (= where wrong) "If this is wrong no more it is to be asked like all that holds"))))
