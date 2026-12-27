(ns holon.sensorimotor.cutover-transitions
  "What has to hold of the steps an agent takes, whatever keeps what it learns
  from them. The tables of states and actions give way to one model of places,
  and these cases are for both. So they compare what happened in a world with
  what the agent counted, and know nothing of how that is kept.

  A case is a function of a path, a map of the functions that ask it:

  :start [world how]    an agent at the start of `world`. `how` has
                          :room   how many places it can hold
                          :told?  the world says where a step leads. Otherwise the
                                  agent sees that when it looks next
                          :names  who names the places. {:look? true} if each look
                                  does, which is so without :names. A source of
                                  the agent's own names the places in :own, and
                                  with :late? only when it is time to decide
  :step [agent]         the agent after its next step. The world says which
  :restored [agent]     the agent from a snapshot of it
  :frozen [agent]       the agent, but it learns nothing more
  :learned [agent step] the agent once it was told of a step it did not take
  :place [agent name]   what it takes the place of that name for. Two names may
                        be one place to it if it has no room for both
  :from [agent]         the place where it took itself to be when it last acted
  :transitions [agent]  {[place action place'] times}, with :over for place' if
                        the world ended the episode and showed nothing more
  :stays [agent]        {[place action] [times it stayed, times it left]}
  :outcomes [agent]     {outcome times}
  :kept [agent]         {table copies} for all tables of transitions that there
                        are in the agent, each as :transitions has it. To be
                        found by looking through the agent, not at the owner

  Times are whole numbers. A path that shares a step among several guesses adds
  them up for each place.

  The suite does not run this file, as the runtime does not pass yet. The tests
  at the end show where it fails. They go away with the tables they ask, and the
  path that replaces those gets tests of its own for the same cases."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.features :as features]
            [holon.agent.grounding :as grounding]
            [holon.region.belief :as belief]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]
            [holon.sensory :as sensory]))

;; --- worlds ----------------------------------------------------------------

;; Episodes begin at the :starts in turn. :leads has what an action does at a
;; place, {[place action] {:to place, :brings outcome, :ends how}}. An end
;; without :to is one where the agent does not see any more where it got. The
;; agent does what is in :acts, over and over, which makes whole episodes.

(defn- row
  "Three places in a row. Action 0 goes on, and action 1 stays."
  [ends]
  {:starts [:a]
   :leads {[:a 0] {:to :b} [:a 1] {:to :a}
           [:b 0] {:to :c} [:b 1] {:to :b}
           [:c 0] {:ends ends} [:c 1] {:to :c}}
   :acts [1 0 1 1 0 1 0]})

(defn- fork
  "Two ways to end at the second place. One is good and one is bad."
  [ends shown?]
  {:starts [:a]
   :leads {[:a 0] {:to :b}
           [:b 0] (cond-> {:brings :goal :ends ends} shown? (assoc :to :c))
           [:b 1] (cond-> {:brings :hazard :ends ends} shown? (assoc :to :d))}
   :acts [0 0 0 1 0 0]})

(defn- ring
  "Six places in a ring, without an end."
  []
  (let [places [:a :b :c :d :e :f]]
    {:starts [:a]
     :leads (into {} (map (fn [at to] [[at 0] {:to to}]) places (rest (cycle places))))
     :acts [0]}))

(defn- ways-through
  "Each of `ways` is an episode, and the world ends it at the last place."
  [ways ends]
  {:starts (mapv first ways)
   :leads (into {} (for [way ways [at to] (partition-all 2 1 way)]
                     [[at 0] (if to {:to to} {:ends ends})]))
   :acts (vec (repeat (reduce + (map count ways)) 0))})

(defn- lived
  "The first `n` steps in `world`."
  [{:keys [starts leads acts]} n]
  (loop [[at & starts] (cycle starts) actions (take n (cycle acts)) steps []]
    (if-let [[action & actions] (seq actions)]
      (let [{:keys [to ends] :as led} (leads [at action])]
        (recur (if ends starts (cons to starts)) actions
               (conj steps (assoc led :from at :action action))))
      steps)))

(def ^:private pictures
  "Each place has a look of its own: four quarters, dark or bright. Any two of
  them differ in two quarters or more."
  (zipmap [:a :b :c :d :e :f :g :h]
          (for [quarters [3 12 5 10 6 9 0 15]]
            (vec (for [y (range 4) x (range 4)]
                   (if (bit-test quarters (+ (* 2 (quot y 2)) (quot x 2))) 0.9 0.1))))))

(defn env
  "`world` as the environment of a runtime."
  [{:keys [starts leads]} {:keys [told? names] :or {names {:look? true}}}]
  (let [look (fn [at] (cond-> {:inputs {:cam (pictures at)}}
                        (:look? names) (assoc :state-id at)))
        begin (fn [episode] {:episode episode :at (nth starts (mod episode (count starts)))})]
    {:initial (begin 0)
     :observe (comp look :at)
     :step (fn [{:keys [at episode]} {:keys [action]}]
             (let [{:keys [to brings ends]} (leads [at action])]
               (cond-> {:env (if ends (begin (inc episode)) {:episode episode :at to})
                        :reward 0.0 :events (if brings [brings] [])
                        :transition {:action action}}
                 ends (assoc ends true)
                 (and ends to) (assoc :final-observation (look to))
                 (and told? to) (assoc-in [:transition :next-state-id] to))))}))

;; --- what to expect --------------------------------------------------------

(defn- ways
  "How often each action led from where to where, in the places of the agent.
  What nobody saw is left out."
  [{:keys [place]} agent steps]
  (frequencies (for [{:keys [from action to ends]} steps
                     :when (or to (= :terminal? ends))]
                 [(place agent from) action (if to (place agent to) :over)])))

(defn- stays-in [ways]
  (reduce-kv (fn [stays [from action to] n]
               (update stays [from action] (fnil (partial mapv +) [0 0])
                       (if (= from to) [n 0] [0 n])))
             {} ways))

(defn- along
  "[agent, the steps so far] after each of `n` steps in `world`. With :restored?
  the agent comes from a snapshot before each of them."
  [{:keys [start step restored]} world {:keys [restored?] :as how} n]
  (map vector
       (rest (iterate (if restored? (comp step restored) step) (start world how)))
       (rest (reductions conj [] (lived world n)))))

(defn- so-far
  "What `known` may say after `steps`. Where the last one led may still be open,
  unless the episode ended with it."
  [known steps]
  (cond-> #{(known steps)}
    (not (:ends (peek steps))) (conj (known (pop steps)))))

(defn- tried
  "The value of `f`, or what went wrong."
  [f]
  (try (f) (catch Exception e (or (ex-message e) (str (class e))))))

;; --- cases -----------------------------------------------------------------

(defn a-step-counts-once
  "A step counts once, and once for staying or leaving, whether the world tells
  where it leads or the agent sees it one step later. If a time limit cuts it
  off, nobody knows where the last step led, and it did not stay either."
  [{:keys [transitions stays] :as path}]
  (doseq [ends [:terminal? :truncated?] told? [true false] restored? [false true]
          :let [world (row ends)
                seen (along path world {:room 8 :told? told? :restored? restored?}
                            (* 3 (count (:acts world))))
                [agent steps] (last seen)]]
    (testing (str ends (if told? ", told" ", seen later") (when restored? ", restored"))
      (doseq [[agent steps] seen]
        (testing (str "after " (count steps))
          (is (contains? (so-far #(ways path agent %) steps) (transitions agent)))))
      (is (= (stays-in (ways path agent steps)) (stays agent))))))

(defn a-step-keeps-its-places-when-room-is-made
  "The same with more places than there is room for. Some may become one, and
  what was counted for them counts for that one, but no step goes to another."
  [{:keys [transitions] :as path}]
  (doseq [through [[[:a :b :c :d]] [[:b :c :a :d :e]] [[:a :b :c] [:d :e :f]]]
          ends [:terminal? :truncated?] told? [true false] restored? [false true]
          :let [world (ways-through through ends)]
          [agent steps] (along path world {:room 4 :told? told? :restored? restored?}
                               (* 3 (count (:acts world))))]
    (testing (str through ", " ends (if told? ", told" ", seen later")
                  (when restored? ", restored") ", after " (count steps))
      (is (contains? (so-far #(ways path agent %) steps) (transitions agent))))))

(defn an-ending-is-learned
  "What the last action of an episode brings is learned like all else, also if
  the agent sees nothing more. Where the next episode begins is not where it
  led. An agent that a time limit cut off still knows what the action brought."
  [{:keys [transitions outcomes] :as path}]
  (doseq [ends [:terminal? :truncated?] shown? [true false] told? [true false]
          restored? [false true]
          :let [world (fork ends shown?)]
          [agent steps] (along path world {:room 8 :told? told? :restored? restored?}
                               (inc (* 2 (count (:acts world)))))]
    (testing (str ends (if shown? " with" " without") " a last look"
                  (if told? ", told" ", seen later") (when restored? ", restored")
                  ", after " (count steps))
      (is (contains? (so-far #(ways path agent %) steps) (transitions agent)))
      (is (contains? (so-far #(frequencies (keep :brings %)) steps) (outcomes agent))))))

(defn what-is-learned-is-kept-once
  "There is one table of what was learned, and it is up to date. A restored agent
  has the same, and so has one that learns nothing more, after any step."
  [{:keys [kept step restored frozen] :as path}]
  (doseq [[shape world room] [["ring" (ring) 8] ["ring" (ring) 4] ["row" (row :terminal?) 8]]
          told? [true false]
          [agent steps] (along path world {:room room :told? told?} 9)]
    (testing (str shape ", room for " room (if told? ", told" ", seen later")
                  ", after " (count steps))
      (is (contains? (so-far (fn [steps] {(ways path agent steps) 1}) steps) (kept agent)))
      (is (= (kept agent) (kept (restored agent))))
      (is (= [(kept agent)] (distinct (map kept (take 4 (iterate step (frozen agent))))))))))

(defn it-acts-from-where-it-is
  "The agent plans from the place that it learns for. If one source does not know
  the name of a place, or not yet, another may. Neither that nor too little room
  for all places makes it stop, or take itself to be elsewhere."
  [{:keys [place from] :as path}]
  (doseq [names [{:look? true}
                 {:look? true :own #{:a :b :c :d :e :f}}
                 {:look? true :own #{:b :c :e :f}}
                 {:look? true :own #{}}
                 {:own #{:a :b :c :d :e :f} :late? true}]
          ends [:terminal? :truncated?] told? [true false] restored? [false true]
          :let [world (ways-through [[:a :b :c] [:d :e :f]] ends)
                how {:room 4 :told? told? :restored? restored? :names names}]]
    (testing (str "names " names ", " ends (if told? ", told" ", seen later")
                  (when restored? ", restored"))
      (is (= (mapv :from (lived world 12))
             (tried #(vec (for [[agent steps] (along path world how 12)
                                :let [at (:from (peek steps))]]
                            (if (= (place agent at) (from agent)) at (from agent))))))))))

(defn a-step-between-unseen-places-is-learned
  "An agent that is told of a step between places where it never was knows them
  from then on, also if it has to make room for them."
  [{:keys [start learned transitions] :as path}]
  (doseq [[room steps] [[8 [{:from :a :action 0 :to :b}]]
                        [8 [{:from :a :action 0 :to :b} {:from :b :action 1 :to :c}
                            {:from :d :action 0 :to :d} {:from :a :action 0 :to :b}]]
                        [4 [{:from :a :action 0 :to :b} {:from :c :action 0 :to :d}
                            {:from :e :action 1 :to :f} {:from :a :action 0 :to :f}]]]]
    (testing (str (count steps) " steps, room for " room)
      (is (= :as-it-happened
             (tried #(let [agent (reduce learned (start (ring) {:room room}) steps)
                           happened (ways path agent steps)]
                       (if (= happened (transitions agent))
                         :as-it-happened
                         {:happened happened :counted (transitions agent)}))))))))

;; --- the runtime as it is --------------------------------------------------

(def ^:private events [:goal :hazard])

(defn- event-key [event] (keyword "event" (name event)))

(defn- start-runtime [{:keys [acts] :as world} {:keys [room names tracker] :as how}]
  (let [{:keys [own late?]} names
        schema (grounding/make-outcome-schema [] events {:factored? true})
        options ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        runtime (rt/make-runtime
                 (-> options
                     (assoc :env (env world how))
                     (assoc-in [:initial :regions :action-model]
                               (belief/make-action-model {:actions 2 :states room :outcome-schema schema
                                                          :prior 1.0 :forget 1.0}))
                     (cond-> tracker (assoc-in [:initial :frame-tracker] tracker))
                     (update :config dissoc :preferences)
                     (update :config assoc
                             :grounding (cond-> {:max-active room :outcome-schema schema}
                                          own (assoc :state-fn
                                                     (fn [ctx]
                                                       (when (or (not late?) (:inference-decision ctx))
                                                         (own (:at (:env ctx)))))))
                             :consolidation {:enabled? true}
                             ;; no shock, which would undo what was counted
                             :regions-event-fn (constantly {}))))]
    ;; it decides as always, and then does what the world has it do
    (update-in runtime [:holon.sensorimotor.runtime/collaborators :decision]
               (fn [decide]
                 (fn [ctx]
                   (let [action (nth acts (mod (:step ctx) (count acts)))
                         likely (get-in ctx [:inference-decision :state-belief])
                         slot (apply max-key likely (range (count likely)))]
                     (assoc (decide ctx) :action action :action-vector [action]
                            :decision {:from (grounding/state-id (get-in ctx [:grounding :registry])
                                                                 slot)})))))))

(defn- place [runtime id]
  (grounding/canonical-id (get-in runtime [:grounding :registry]) id))

(defn- counted
  "The steps in a table of the runtime, which also has the end lead to itself."
  [runtime {:keys [states transition-counts]}]
  (let [n (long states)
        at (fn [slot]
             (let [id (grounding/slot-name (get-in runtime [:grounding :registry]) slot)]
               (if (= grounding/terminal-state-id id) :over id)))]
    (into {} (for [[i times] transition-counts
                   :let [i (long i) from (at (rem (quot i n) n)) to (at (rem i n))]
                   :when (not= :over from to)]
               [[from (quot i (* n n)) to] (long times)]))))

(defn- tables-in [x]
  (cond (and (map? x) (:transition-counts x)) [x]
        (map? x) (mapcat tables-in (vals x))
        (vector? x) (mapcat tables-in x)))

(defn- learned-directly [runtime {:keys [from action to]}]
  (let [[model registry] (grounding/learn-grounded-transition
                          (get-in runtime [:beliefs :action-model])
                          (get-in runtime [:grounding :registry])
                          {:state from :action action :next-state to
                           :outcome (zipmap (map event-key events) (repeat 0))})]
    (-> runtime
        (assoc-in [:beliefs :action-model] model)
        (assoc-in [:grounding :registry] registry))))

(def tables-now
  "What the runtime plans with: numbered states and tables of them."
  {:start start-runtime
   :step rt/step
   :restored (comp rt/restore rt/snapshot)
   :frozen rt/freeze
   :learned learned-directly
   :place place
   :from (fn [runtime] (place runtime (get-in runtime [:decision :from])))
   :transitions (fn [runtime] (counted runtime (get-in runtime [:beliefs :action-model])))
   :stays (fn [runtime]
            (apply merge-with (partial mapv +)
                   (for [[[_ action] by-place] (get-in runtime [:consolidation :prior-evidence :stay-counts])
                         [id times] by-place]
                     {[(place runtime id) action] (mapv long times)})))
   :kept (fn [runtime]
           (frequencies (map (partial counted runtime)
                             (tables-in (dissoc runtime :holon.sensorimotor.runtime/config
                                                :holon.sensorimotor.runtime/collaborators)))))})

(defn- place-with-look [runtime bits]
  (let [{:keys [adapters feature-space]} (:holon.sensorimotor.runtime/config runtime)]
    (some (fn [[at picture]]
            (let [[_ seen] (sensory/pipeline-observe (sensory/make-pipeline adapters) {:cam picture})
                  look (features/lasting feature-space (sensory/observation->features seen feature-space))]
              (when (= (vec bits) (vec look)) at)))
          pictures)))

(def frames-now
  "What the runtime learns beside that: a map of frames, which goes by looks, and
  what followed when it looked like that."
  (assoc tables-now
         :start (fn [world how]
                  (start-runtime world (assoc how :tracker
                                              @(requiring-resolve 'holon.columns.models/nothing))))
         :place (fn [_ at] at)
         :transitions (fn [runtime]
                        (frequencies (for [[[_ before] [action after]]
                                           (partition 2 1 (get-in runtime [:frame-tracker :log]))
                                           :when action]
                                       [(place-with-look runtime before) (first action)
                                        (place-with-look runtime after)])))
         :outcomes (fn [runtime]
                     (frequencies (for [{:keys [counts]} (vals (get-in runtime [:frame-outcomes :looks]))
                                        event events
                                        _ (range (get-in counts [(event-key event) 1] 0))]
                                    event)))))

(deftest a-step-counts-once-now (a-step-counts-once tables-now))

(deftest a-step-keeps-its-places-when-room-is-made-now
  (a-step-keeps-its-places-when-room-is-made tables-now))

(deftest an-ending-is-learned-now (an-ending-is-learned frames-now))

(deftest what-is-learned-is-kept-once-now (what-is-learned-is-kept-once tables-now))

(deftest it-acts-from-where-it-is-now (it-acts-from-where-it-is tables-now))

(deftest a-step-between-unseen-places-is-learned-now
  (a-step-between-unseen-places-is-learned tables-now))
