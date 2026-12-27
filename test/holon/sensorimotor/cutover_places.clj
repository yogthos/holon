(ns holon.sensorimotor.cutover-places
  "What an agent does, foretells and is reminded of at the place where it is,
  whatever it keeps its places in. What it counts of a step is asked in
  `cutover-transitions`.

  A case is a function of a path, a map of the functions that ask it:

  :start [world how]  an agent at the start of `world` that knows nothing. `how` has
                        :hurried?    it has no time to find out all that follows
                                     from what it knows
                        :remembers?  it keeps episodes and is reminded of them
                        :replays?    it goes through its steps again when it is quiet
  :step [agent]       the agent after its next step. The world says what it does,
                      or leaves that to the agent
  :restored [agent]   the agent from a snapshot of it
  :frozen [agent]     the agent, but it learns nothing more
  :did [agent]        what it did last, as the world was given it

  What it knew when it decided to do that:

  :planned [agent]    what is best by looking ahead alone
  :habit [agent]      what is best by habit alone, nil if it has none there
  :foretells [agent action]
                      {look p}, what it will look like after `action`
  :reminded [agent]   #{step ..}, what it was reminded of that it lived at the place
                      where it took itself to be

  And what came of its steps:

  :trust [agent]      how much it goes by what it is reminded of, from 0 to 1
  :replayed [agent]   {step times}, how often it went through each again as a new one.
                      Later on it may do so with old ones as well
  :taken-in [agent]   {step times}, how often its habit was given each to learn from

  Steps are counted from 0. Each case tells which of these it takes beside the
  first two and :did, so a path can be asked before it has them all.

  The suite asks an agent that only counts (`cutover-places-test`), which shows
  that all this can be met. It does not run this file, as the runtime does not
  pass yet. The tests at the end show where it fails. They go away with what they
  ask, and the path that takes its place gets tests of its own for the same cases."
  (:require [clojure.set :as set]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.consolidation :as consolidation]
            [holon.agent.episodic :as episodic]
            [holon.agent.features :as features]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy-runtime :as hierarchy-runtime]
            [holon.bench.learning :as learning]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensory :as sensory]))

;; --- worlds ----------------------------------------------------------------

;; :starts   where episodes begin, in turn
;; :leads    {[place action] {:to place, :brings :goal or :hazard, :ends how}}
;; :acts     what the agent does at each step, nil where it may do what it likes
;; :actions  all that can be done, [0 1] if nothing is said. An action has its
;;           place there for a number
;; :looks    {place look} for places that share one. All others look like themselves.
;;           If there are several senses a look is {sense what}, nil for nothing there
;; :spoiled  #{step ..} before which it sees badly, and nothing that it saw before
;; :missing  {step #{sense ..}} before which these senses tell it nothing at all
;; :instead  {step led} where a step leads for once, as :leads has it
;; :cut      #{step ..} after which a time limit ends the episode
;; :within   {place [frame ..]} which frames a place is in, the smallest first
;; :by       :parts for a world that goes by what each part of the body does, and
;;           not by the number of an action

(defn- begun [{:keys [starts]} episode step]
  {:at (nth starts (mod episode (count starts))) :episode episode :step step})

(defn- led
  "What comes of an action, and the world after it as :then."
  [{:keys [leads instead cut] :as world} {:keys [at episode step] :as now} action]
  (let [{:keys [to ends] :as led} (or (get instead step) (leads [at action]))
        ends (or ends (when (contains? cut step) :truncated?))]
    (assoc led :ends ends
           :then (if ends (begun world (inc episode) (inc step)) (assoc now :at to :step (inc step))))))

(defn- look [{:keys [looks spoiled missing]} {:keys [at step]}]
  (if (contains? spoiled step) :spoiled (reduce dissoc (get looks at at) (get missing step))))

(defn lived
  "The steps of an agent that does these `actions`: {:n step, :from place, :sees look,
  :action a, :to place, :shows look, :brings what, :ends how}."
  [world actions]
  (first (reduce (fn [[steps now] action]
                   (let [{:keys [to then] :as led} (led world now action)]
                     [(conj steps (-> (dissoc led :then)
                                      (assoc :n (:step now) :from (:at now) :sees (look world now) :action action
                                             :shows (look world {:at to :step (inc (:step now))}))))
                      then]))
                 [[] (begun world 0 0)] actions)))

(def ^:private good {:brings :goal :ends :terminal?})
(def ^:private bad {:brings :hazard :ends :terminal?})

(def alike
  "Two places look the same in each. What is right at one of them is wrong at the
  other, and only the way there tells which it is."
  {"rooms" {:starts [:red-hall :blue-hall]
            :leads {[:red-hall 0] {:to :left} [:blue-hall 0] {:to :right}
                    [:left 0] (assoc good :to :kitchen) [:left 1] (assoc bad :to :cellar)
                    [:right 0] (assoc bad :to :cellar) [:right 1] (assoc good :to :kitchen)}
            :looks {:left :closet :right :closet} :known 32
            :acts (concat (take 32 (cycle [0 0 0 0 0 1 0 1])) (take 8 (cycle [0 nil])))}
   ;; numbers without their sign. 0 adds one and 1 takes one away, and it is good
   ;; to get back to where it began
   "algebra" {:starts [0]
              :leads {[0 0] {:to 1} [0 1] {:to -1}
                      [1 1] (assoc good :to 0) [1 0] (assoc bad :to 2)
                      [-1 0] (assoc good :to 0) [-1 1] (assoc bad :to -2)}
              :looks {1 1 -1 1 2 2 -2 2} :known 32
              :acts (concat (take 32 (cycle [0 0 1 0 0 1 1 1])) (take 8 (cycle [0 nil 1 nil])))}})

(def ^:private with-parts
  "It takes two things together: what the hand does and what the foot does, or an
  operation and a number."
  (let [all (vec (for [one [0 1] other [0 1 2]] [one other]))
        world (fn [starts led]
                {:starts starts :actions all
                 :leads (into {} (for [at starts action all] [[at action] (led at action)]))
                 ;; everything at each of three places, twice
                 :acts (concat (take 36 (cycle (mapcat #(repeat 3 %) all))) (repeat 6 nil))})]
    {"rooms" (let [opens {:hall [0 2] :cellar [1 1] :loft [1 0]}]
               (world [:hall :cellar :loft]
                      (fn [at action] (if (= action (opens at)) (assoc good :to :garden) (assoc bad :to at)))))
     ;; to add or multiply by 1, 2 or 3 so that it makes 6
     "algebra" (world [3 4 6]
                      (fn [n [operation by]]
                        (let [made (([+ *] operation) n (inc by))]
                          (assoc (if (= 6 made) good bad) :to made))))}))

(defn- visits
  "The part of a world that leads the agent these ways, each a place and what it
  does from there on, until its time is up."
  [& ways]
  {:starts (mapv first ways)
   :acts (mapcat rest ways)
   :cut (set (rest (reductions + -1 (map (comp count rest) ways))))})

(defn- wandering
  "`n` steps from `at` to one place after the other in `part`, on or back at random.
  Every second time that this leads to `worth`, 2 is done there."
  [r to part at n worth]
  (loop [at at n n times 0 acts []]
    (let [act (rng/next-int! r 2) there (to at act) times' (cond-> times (= worth there) inc)]
      (cond (zero? n) acts
            (or (= at there) (not (part there))) (recur at n times acts)
            :else (recur there (dec n) times'
                         (cond-> (conj acts act) (and (= worth there) (even? times')) (conj 2)))))))

(def from-both-ends
  "Eight places. 0 goes on, 1 goes back, and 2 is good to do at the fifth, which is
  :worth it. The agent wanders through the first five. Then it comes from the other
  end, wanders through the last five, and finds what is good. Only after that it goes
  all the way, and from step :known on it has seen that what it met from both ends is
  one row, or one round. Then it comes to the good place from either end."
  (let [world (fn [places to all-the-way]
                (let [r (rng/make-rng 3) worth (nth places 4)
                      front (into [(first places)] (wandering r to (set (take 5 places)) (first places) 24 nil))
                      back (into [(peek places)] (wandering r to (set (drop 3 places)) (peek places) 24 worth))]
                  (assoc (visits front back (into [(first places)] all-the-way)
                                 [(first places) 0 0 0 0 2] [(peek places) 1 1 1 2])
                         :actions [0 1 2] :worth worth :known (count (concat (rest front) (rest back) all-the-way))
                         :leads (into {} (for [at places act [0 1]]
                                           {[at act] {:to (to at act)}
                                            [at 2] (cond-> {:to at} (= worth at) (assoc :brings :goal))})))))]
    {"rooms" (let [row [:porch :hall :stairs :landing :kitchen :pantry :yard :gate]]
               (world row (fn [at act] (get row (+ (.indexOf row at) ([1 -1] act)) at))
                      (concat (repeat 7 0) (repeat 7 1))))
     ;; one more and one less, where 8 is 0 again
     "algebra" (world (vec (range 8)) (fn [n act] (mod (([inc dec] act) n) 8))
                      (concat (repeat 8 0) (repeat 8 1)))}))

(def ^:private slips
  "A step that hurts and leads elsewhere, but only :once, and the same where it does
  :always."
  (let [world (fn [[a b c elsewhere]]
                (let [slip {:to elsewhere :brings :hazard}
                      leads {[a 0] {:to b} [b 0] {:to c} [c 0] {:to a} [elsewhere 0] {:to a}}]
                  {:once {:starts [a] :acts (repeat 40 0) :leads leads :instead {1 slip}}
                   :always {:starts [a] :acts (repeat 40 0) :leads (assoc leads [b 0] slip)}}))]
    {"rooms" (world [:landing :stairs :hall :cellar])
     ;; to count on, and to get it wrong
     "algebra" (world [1 2 3 7])}))

(defn- nested
  "A way through frames within frames, that `ends` so. It goes into a frame inside of
  the first one, comes back, and goes on to one beside it. Something good comes last
  in each."
  [ends]
  (let [world (fn [way]
                {:starts [(ffirst way)]
                 :within (into {} way)
                 :leads (into {} (for [[[at in] [to beyond]] (partition-all 2 1 way)]
                                   [[at 0] (cond-> {:to (or to :outside)}
                                             (not= in beyond) (assoc :brings :goal)
                                             (nil? to) (assoc :ends ends))]))
                 :acts (repeat (* 3 (count way)) 0)})]
    {"rooms" (world [[:door [:study :house]] [:desk [:study :house]]
                     [:drawer [:drawers :study :house]] [:shelf [:study :house]]
                     [:stove [:kitchen :house]] [:table [:kitchen :house]]])
     ;; what there is to do in 1 + 2 * 3 + 4 = 11, one after the other
     "algebra" (world [[:one [:sum :line]] [:plus [:sum :line]]
                       [:times [:product :sum :line]] [:plus-again [:sum :line]]
                       [:equals [:check :line]] [:eleven [:check :line]]])}))

(defn- round
  "Places that come round again and again, until the agent is once more where it was
  before step `last-one`."
  [places last-one]
  {:starts [(first places)] :acts (repeat (+ last-one (count places)) 0)
   :leads (into {} (map (fn [at to] [[at 0] {:to to}]) places (rest (cycle places))))})

(def ^:private murky
  "Once the agent knows its way round it sees badly at every fifth step."
  (let [world (fn [places] (assoc (round places 85) :spoiled (set (range 25 86 5))))]
    {"rooms" (world [:cellar :hall :kitchen :landing])
     ;; to double, where 7 is 0 again
     "algebra" (world [1 2 4])}))

(defn- by-two-senses
  "It takes two senses to tell these places apart, and to either there is nothing at some
  of them. Once the agent knows its way round it does without some of what they tell, as
  `missing` has it for the two."
  [missing]
  (let [world (fn [looks senses]
                (assoc (round (vec (keys looks)) 60) :looks looks :missing (missing senses)))]
    {"rooms" (world (array-map :cellar {:light nil :sound :drip} :hall {:light :lamp :sound nil}
                               :kitchen {:light :lamp :sound :hum} :landing {:light nil :sound :hum})
                    [:light :sound])
     ;; to count, where 4 is 0 again. Of a number it comes to know whether it is odd and
     ;; whether it is above one
     "algebra" (world (array-map 0 {:odd nil :above nil} 1 {:odd :yes :above nil}
                                 2 {:odd nil :above :yes} 3 {:odd :yes :above :yes})
                      [:odd :above])}))

(def ^:private half-seen
  "One of the two is missing at every fifth step, at each place first the one and later
  the other."
  (by-two-senses (fn [senses] (zipmap (range 25 61 5) (mapcat #(repeat 4 #{%}) senses)))))

(def ^:private covered
  "Something covers both at every fifth step, at each place twice. The first time it does so
  for two steps."
  (by-two-senses (fn [senses] (zipmap (concat (range 25 61 5) (range 26 42 5)) (repeat (set senses))))))

(def ^:private grids
  "Four signals each, of which much can be told by a few rules. In a room with walls two
  steps can be taken in either order, and what one does another undoes. With numbers up
  to 6, where 7 is 0 again, 0 adds one, 1 takes one away, 2 doubles and 3 halves."
  (let [wandering (fn [seed] (let [r (rng/make-rng seed)]
                               (concat (vec (repeatedly 40 #(rng/next-int! r 4))) (repeat 8 nil))))
        world (fn [places to seed]
                {:starts [(first places)] :actions [0 1 2 3] :acts (wandering seed)
                 :leads (into {} (for [at places action [0 1 2 3]] [[at action] {:to (to at action)}]))})]
    {"rooms" (let [places (vec (for [x (range 4) y (range 2)] [x y]))]
               (world places
                      (fn [at action] (let [to (mapv + at ([[0 1] [0 -1] [1 0] [-1 0]] action))]
                                        (if (some #{to} places) to at)))
                      3))
     "algebra" (world (vec (range 7)) (fn [n action] (mod (([inc dec #(* 2 %) #(* 4 %)] action) n) 7)) 5)}))

;; --- what the cases go by ----------------------------------------------------

(defn- walked
  "[what it lived, the agent] for each step that it takes in `world`. From where it
  may do what it likes it learns nothing more."
  [{:keys [start step frozen did]} {:keys [acts] :as world} how]
  (let [agents (vec (rest (reductions (fn [agent act] (step (if (nil? act) (frozen agent) agent)))
                                      (start world how) acts)))]
    (map vector (lived world (map did agents)) agents)))

(defn- of-its-own
  "Those steps of a walk that it chose itself."
  [{:keys [acts]} walk]
  (keep-indexed (fn [n pair] (when (nil? (nth acts n)) pair)) walk))

(defn- likeliest [foretold] (when (seq foretold) (key (apply max-key val foretold))))

;; --- cases -----------------------------------------------------------------

(defn what-is-right-is-done-at-each-place
  "At either of two places that look the same the agent does what is right there.
  Takes :frozen."
  [path]
  (doseq [[domain world] alike
          :let [chosen (map first (of-its-own world (walked path world {})))]]
    (testing domain
      (is (= 2 (count (distinct (map :from chosen)))) "it was at both")
      (is (= [] (remove (comp #{:goal} :brings) chosen))))))

(defn what-is-planned-learned-and-done-is-one-action
  "An action of several parts has a number too. What the agent plans, what its habit
  learned by, and what the world is given mean the same, by the number as well as
  by the parts. Takes :planned, :habit and :frozen."
  [{:keys [planned habit] :as path}]
  (doseq [[domain world] with-parts by [:number :parts]
          :let [world (assoc world :by by)]
          [{:keys [n from action]} agent] (of-its-own world (walked path world {}))]
    (testing (str domain ", by " (name by) ", step " n " from " from)
      (is (= {:planned :goal :habit :goal :did :goal}
             (update-vals {:planned (planned agent) :habit (habit agent) :did action}
                          #(:brings ((:leads world) [from %]))))))))

(defn a-habit-holds-when-its-place-is-called-otherwise
  "What was good to do at a place is what the habit does there, by whatever way the
  agent comes, and also once the place turned out to be another one as well. Takes
  :habit."
  [{:keys [habit] :as path}]
  (doseq [[domain {:keys [known worth] :as world}] from-both-ends]
    (testing domain
      (is (= #{2} (set (for [[{:keys [n from]} agent] (walked path world {})
                             :when (and (<= known n) (= worth from))]
                         (habit agent))))))))

(defn what-was-kept-at-a-place-is-recalled-there
  "The agent is reminded of what was good and what was bad at the place where it is,
  also if it was called otherwise then, and of nothing at another one that looks the
  same. Takes :reminded."
  [{:keys [reminded] :as path}]
  (doseq [[what worlds] {"two that look the same" alike "two that are one" from-both-ends}
          [domain {:keys [known] :as world}] worlds
          :let [walk (walked path world {:remembers? true}) steps (map first walk)]
          [{:keys [n from]} agent] (drop known walk)
          :let [there (filter #(and (< (:n %) n) (= from (:from %))) steps)
                told (reminded agent)]]
    (testing (str domain ", " what ", step " n " from " from)
      (is (= #{} (set/difference (set told) (set (map :n there)))))
      (is (= (set (keep :brings there)) (set (keep :brings (filter (comp (set told) :n) there))))))))

(defn what-misleads-is-trusted-less
  "What came once and never again is recalled at its place all the same, and foretells
  worse than what is known by now. So the agent goes less by what it recalls. It does
  not where all comes as recalled. Takes :reminded and :trust."
  [{:keys [reminded trust] :as path}]
  (doseq [[domain worlds] slips
          :let [{:keys [once always]} (update-vals worlds #(map second (walked path % {:remembers? true})))]]
    (testing domain
      (is (every? #(some (comp seq reminded) %) [once always]) "it is reminded in both")
      (is (< (trust (last once)) (trust (first once))))
      (is (<= (trust (first always)) (trust (last always))))
      (is (< (trust (last once)) (trust (last always)))))))

(defn each-step-is-gone-through-once
  "When all is over the agent went through each step once as a new one, and its habit
  was given each once, whether the frame of the step was left before that or not, and
  however the episode ended. Takes :replayed and :taken-in."
  [{:keys [replayed taken-in] :as path}]
  (doseq [ends [:terminal? :truncated?] [domain world] (nested ends)
          :let [walk (walked path world {:replays? true})
                each (zipmap (map (comp :n first) walk) (repeat 1))]
          [what gone-through] {"replayed" replayed "taken in" taken-in}]
    (testing (str domain ", " ends ", " what)
      (is (= #{1} (set (mapcat (comp vals gone-through second) walk))) "at no time twice")
      (is (= each (gone-through (second (last walk))))))))

(defn a-bad-look-is-not-learned-as-seen
  "Who saw badly what came knows less of it than who saw it well. But who knows the way
  still knows where it is, and foretells what comes next. Takes :foretells."
  [{:keys [foretells] :as path}]
  (doseq [[domain {:keys [spoiled] :as world}] murky
          :let [badly (walked path world {})
                well (walked path (update world :spoiled disj (apply max spoiled)) {})
                ;; at the place from where one saw it well and the other did not
                sure (fn [walk] (let [[{:keys [shows]} agent] (last walk)] (get (foretells agent 0) shows 0)))]]
    (testing domain
      (is (< (sure badly) (sure well)))
      (doseq [[{:keys [n shows]} agent] badly :when (and (<= 60 n) (contains? spoiled n))]
        (testing (str "step " n)
          (is (= shows (likeliest (foretells agent 0)))))))))

(defn- passes-by-what-is-missing
  "Who knows the way still knows where it is when senses are missing, and foretells what
  comes next. It knows no less than before of what comes there, and no more than who missed
  nothing."
  [worlds {:keys [foretells] :as path}]
  (doseq [[domain {:keys [missing] :as world}] worlds
          :let [last-one (apply max (keys missing))
                walk (walked path world {})
                [{:keys [shows]}] (last walk)
                sure (fn [[_ agent]] (get (foretells agent 0) shows 0))
                ;; more may be known by then that makes even this one less sure
                missed-nothing (sure (last (walked path (update world :missing dissoc last-one) {})))]]
    (testing domain
      (is (<= (min (sure (nth walk (dec last-one))) missed-nothing) (sure (last walk)) missed-nothing))
      (doseq [[{:keys [n shows]} agent] walk :when (and (missing n) (not (missing (inc n))))]
        (testing (str "step " n ", without " (str/join " and " (sort (map name (missing n)))))
          (is (= shows (likeliest (foretells agent 0)))))))))

(defn what-is-missing-is-not-what-is-there
  "If one of two senses is missing for a step, that is no new look, nor that of a place
  where there is nothing to it. Takes :foretells."
  [path]
  (passes-by-what-is-missing half-seen path))

(defn what-is-covered-is-only-gone-past
  "If all senses are, nothing at all is sensed there. The step was taken all the same, so
  the way goes on, and nothing else is to be learned of it. Takes :foretells."
  [path]
  (passes-by-what-is-missing covered path))

(defn restored-it-goes-on-as-it-was
  "An agent from a snapshot does and foretells what the one does that it was taken of,
  also if that had no time to find out all that follows from what it knows. Takes
  :restored, :foretells and :frozen."
  [{:keys [restored foretells did] :as path}]
  (doseq [[domain {:keys [actions] :as world}] grids hurried? [false true]
          :let [shown (fn [path] (vec (for [[_ agent] (walked path world {:hurried? hurried?})]
                                        [(did agent) (mapv (partial foretells agent) actions)])))
                [original copy] (map shown [path (update path :step #(comp % restored))])]]
    (testing (str domain (when hurried? ", hurried"))
      (is (= [] (keep-indexed (fn [n [one other]] (when (not= one other) [n one other]))
                              (map vector original copy)))))))

;; --- the runtime as it is ----------------------------------------------------

(defn- pictures
  "Each look that `world` has as a picture of the learning bench."
  [{:keys [starts leads instead looks]}]
  (let [places (concat starts (keep :to (concat (vals leads) (vals instead))))]
    (zipmap (sort-by str (set (map #(get looks % %) places))) (map #'learning/picture (range)))))

(defn- env
  "`world` as the environment of a runtime. It keeps what it was given as :did."
  [{:keys [actions by] :or {actions [0 1]} :as world}]
  (let [shown (pictures world)
        need (fn [brings] {:energy (get {:goal learning/fed :hazard learning/starved} brings learning/hungry)})
        ;; a quarter of the picture is spoiled, in another way each time. If there was
        ;; less left of it the runtime would not fill it in
        see (fn [{:keys [step brings] :as now}]
              {:inputs {:frame (cond-> (shown (look (dissoc world :spoiled) now))
                                 (= :spoiled (look world now)) (#'learning/spoil (+ (mod step 4) (* 148 step))))}
               :need-values (need brings)})]
    {:initial (begun world 0 0)
     :observe see
     :step (fn [now {:keys [action action-vector]}]
             (let [did (if (= :parts by) action-vector (nth actions action))
                   {:keys [to brings ends then]} (led world now did)]
               (cond-> {:env (cond-> (assoc then :did did) (not ends) (assoc :brings brings))
                        :reward (get {:goal 1.0 :hazard -1.0} brings 0.0)
                        :need-values (need brings)
                        :transition {:action action}}
                 ends (assoc ends true
                             :final-observation (see {:at to :step (inc (:step now)) :brings brings})))))}))

(defn begin
  "An agent of the learning bench with the map of today, and more in its `:config` if
  need be. It decides as always, and then does what the world has it do."
  [{:keys [actions acts within] :or {actions [0 1]} :as world} {:keys [remembers? replays? config]}]
  (let [parts? (sequential? (first actions))
        groups (if parts?
                 (for [[id n] (map vector [:hand :foot] (apply map (comp inc max) actions))] {:id id :actions n})
                 [{:id :act :actions (count actions)}])
        aspace (sm/action-space groups)
        options (-> (#'learning/agent-opts {:actions (count actions)} 3 {:frames? true})
                    (assoc :env (env world) :action-space aspace)
                    (update-in [:initial :htm]
                               #(tm/sequence-memory (assoc (:params %) :action-input-size (:n aspace))))
                    (update :config merge config)
                    (cond-> remembers? (assoc-in [:config :episodic-store] (episodic/memory-episodic-store))
                            replays? (assoc-in [:config :consolidation] {:enabled? true})
                            within (assoc-in [:config :reference-frames-fn] (comp within :at :env))))]
    (update-in (rt/make-runtime options) [::rt/collaborators :decision]
               (fn [decide]
                 (fn [ctx]
                   (let [act (nth acts (:step ctx))
                         n (first (keep-indexed (fn [n action] (when (= act action) n)) actions))]
                     (-> (decide ctx)
                         (cond-> n (assoc :action n :action-vector (if parts? act [n])))
                         (update :decision assoc :asked-at (hierarchy-runtime/observation-state-id ctx)
                                 :known (get-in ctx [:frame-tracker :log])
                                 :given (vec (features/lasting (:feature-space options) (:features ctx)))))))))))

(defn- sensed
  "What the map is given for each look of `world`, {bits look}."
  [{:keys [adapters feature-space]} world]
  (into {} (for [[look picture] (pictures world)
                 :let [[_ seen] (sensory/pipeline-observe (sensory/make-pipeline adapters) {:frame picture})]]
             [(vec (features/lasting feature-space (sensory/observation->features seen feature-space))) look])))

(defn- noting
  "The runtime one step later, and in its ::notes what it went through in that one."
  [runtime]
  (let [new (atom #{}) found (atom {:replayed [] :taken-in []})
        save consolidation/consolidate! replay tm/replay-trajectory distill consolidation/distill-trajectory
        note (fn [what trajectory] (swap! found update what into (map :tick (or (:steps trajectory) [trajectory]))))
        after (with-redefs [consolidation/consolidate!
                            (fn [{:keys [state] :as components}]
                              (reset! new (set (map :trajectory-id (:pending state))))
                              (save components))
                            tm/replay-trajectory
                            (fn [memory trajectory & more]
                              (when (@new (:trajectory-id trajectory)) (note :replayed trajectory))
                              (apply replay memory trajectory more))
                            consolidation/distill-trajectory
                            (fn [habit trajectory options]
                              (note :taken-in trajectory)
                              (distill habit trajectory options))]
                (rt/step runtime))]
    (assoc after ::notes (merge-with (partial merge-with +) (::notes runtime) (update-vals @found frequencies)))))

(def runtime-now
  "Numbered states, tables and a map that goes by looks. What the map foretells is how
  often it was given each look after that action, where it took what it was given for
  the same as now."
  (let [asked (fn [f] (fn [runtime] (merge (f runtime) (select-keys runtime [::world ::looks]))))
        action (fn [runtime n] (when n (nth (:actions (::world runtime) [0 1]) n)))]
    {:start (fn [world how]
              (let [runtime (begin world how)]
                (assoc runtime ::world world ::looks (sensed (::rt/config runtime) world))))
     :step (asked noting)
     :restored (asked (comp rt/restore rt/snapshot))
     :frozen (asked rt/freeze)
     :did (comp :did :env)
     :planned (fn [runtime] (action runtime (get-in runtime [:decision :efe :chosen])))
     :habit (fn [runtime]
              (let [{:keys [greedy-action values]} (get-in runtime [:decision :habitual-proposal])]
                (when (and (seq values) (not (apply = values))) (action runtime greedy-action))))
     :foretells (fn [{::keys [looks] :as runtime} act]
                  (let [known (get-in runtime [:decision :known])
                        now (some (fn [[_ sensed look]] (when (= (vec sensed) (get-in runtime [:decision :given])) look))
                                  (rseq known))
                        came (for [[[_ _ before] [did after]] (partition 2 1 known)
                                   :when (and (= now before) (= did (if (sequential? act) act [act])))]
                               (looks (vec after)))]
                    (update-vals (dissoc (frequencies came) nil) #(/ % (inc (count came))))))
     :reminded (fn [runtime]
                 (let [same (partial grounding/canonical-id (get-in runtime [:grounding :registry]))
                       at (same (get-in runtime [:decision :asked-at]))]
                   (set (for [{:keys [state-id end-tick]} (get-in runtime [:working-context :entries])
                              :when (= at (same state-id))]
                          end-tick))))
     :trust (fn [runtime] (get-in runtime [:working-context :weight-scale] 1.0))
     :replayed (comp :replayed ::notes)
     :taken-in (comp :taken-in ::notes)}))

;; Three of these fail. Once the map calls a place otherwise the habit has nothing for it
;; any more, and what was kept there is not recalled when the agent comes back to it for
;; the first time. And what was filled in for a bad look counts as seen.
;; `what-is-missing-is-not-what-is-there` is not asked of it, as it stops with an error if
;; a sensor has no input.

(deftest what-is-right-is-done-at-each-place-now (what-is-right-is-done-at-each-place runtime-now))

(deftest what-is-planned-learned-and-done-is-one-action-now
  (what-is-planned-learned-and-done-is-one-action runtime-now))

(deftest a-habit-holds-when-its-place-is-called-otherwise-now
  (a-habit-holds-when-its-place-is-called-otherwise runtime-now))

(deftest what-was-kept-at-a-place-is-recalled-there-now
  (what-was-kept-at-a-place-is-recalled-there runtime-now))

(deftest what-misleads-is-trusted-less-now (what-misleads-is-trusted-less runtime-now))

(deftest each-step-is-gone-through-once-now (each-step-is-gone-through-once runtime-now))

(deftest a-bad-look-is-not-learned-as-seen-now (a-bad-look-is-not-learned-as-seen runtime-now))

(deftest restored-it-goes-on-as-it-was-now (restored-it-goes-on-as-it-was runtime-now))
