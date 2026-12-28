(ns holon.sensorimotor.cutover-folding
  "What has to hold when names are folded together, and when the agent stops
  going by one of its senses, whatever it keeps its knowledge in.

  A case asks a path, which is a map of functions:

    :start   [world]          an agent that knows nothing yet, in that world
    :step    [agent]          the agent one step later
    :fold    [agent from to]  the agent once the name `from` stands for `to`
    :without [agent sense]    the agent once it no longer goes by that sense
    :folded  [agent]          {name folded away, name that stands for it now}
    :kept    [agent]          all it knows and is busy with, as data, without
                              the records that :folded is read from
    :known   [agent]          how many places it knows by what it sensed there
    :came?   [agent]          whether the last thing sensed was what it clearly
                              expected, nil if it expected nothing clearly

  The runtime as it is now is asked through `runtime-now`, and fails. It gets no
  repair, because the tables it fails on are to be replaced. What replaces them
  has to pass, asked through a path of its own. Then this becomes a test like
  the others, and `runtime-now` goes. Until then the name does not end in -test,
  so that no runner takes it up: (clojure.test/run-tests this-namespace) does."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.grounding :as grounding]
            [holon.bench.learning :as learning]
            [holon.region.belief :as belief]
            [holon.sensorimotor.cutover-places :as places]
            [holon.sensorimotor.runtime :as rt]
            [holon.spatial.online :as online]))

;; --- worlds, in the form of the learning bench --------------------------------

(defn rooms
  "The agent is led through six rooms again and again, whatever it does. The
  world calls each by a `:name`, and the agent has space for `names` of them."
  [names]
  (let [way [0 1 2 3 4 5 1 0]
        room #(nth way (mod % (count way)))]
    {:actions 2 :max-steps 1000 :start (constantly 0)
     :picture room
     :name #(nth [:room/a :room/b :room/c :room/d :room/e :room/f] (room %))
     :names names
     :move (fn [t _] {:state (inc t) :ended? false :energy learning/hungry})}))

(def corridor
  "Four cells in a row, and behind the last one food. They differ to the eye.
  What the skin feels has nothing to do with it: nearly always the same, and
  something else now and then."
  {:actions 2 :max-steps 8 :start #(mod % 4)
   :sight {:active-bits 1 :change-threshold 1.0}
   :picture identity
   :feel (fn [_ roll] (if (zero? (mod roll 5)) 2 0))
   :move (fn [cell action]
           (let [to (max 0 (+ cell (if (zero? action) -1 1)))]
             (if (= 4 to)
               {:state cell :ended? true :energy learning/fed}
               {:state to :ended? false :energy learning/hungry})))})

;; --- what the cases look for ----------------------------------------------------

(defn- where
  "The paths in `x` at which one of `names` stands, as a key or as a value.
  Arrays are passed over, they hold numbers."
  [names x]
  (letfn [(look [path x]
            (cond
              (contains? names x) [path]
              (map? x) (mapcat (fn [[k v]] (concat (look (conj path :key) k) (look (conj path k) v))) x)
              (sequential? x) (mapcat #(look (conj path :*) %) x)
              (set? x) (mapcat #(look (conj path :*) %) x)
              (instance? clojure.lang.IDeref x) (look path (deref x))))]
    (look [] x)))

(defn- outline
  "The path without what differs from one entry of a table to the next."
  [path]
  (mapv #(if (and (keyword? %) (nil? (namespace %))) % :*) path))

(defn- leftovers
  "Where one of `agents` still uses a name that was folded away. Names that are
  numbers are left out, a number that is found may count anything."
  [{:keys [folded kept]} agents]
  (->> agents
       (mapcat #(where (into #{} (remove integer?) (keys (folded %))) (kept %)))
       (into #{} (map outline))
       (sort-by str)))

(defn- run
  "The agent after each of the next `n` steps."
  [{:keys [step]} agent n]
  (vec (take n (rest (iterate step agent)))))

;; --- cases ----------------------------------------------------------------------

(defn a-name-folded-away-is-used-nowhere
  "Once a name stands for another one, all that was known by it is known by that
  other one, and nothing uses it any more.

  An agent that goes by places comes to that by itself. What it saw on two ways is
  two pieces to it, each with names of its own, until a way leads from one into the
  other. Then the pieces are laid on each other, and where they meet two names are
  one place. Or it goes through all that it lived once more, and reads a visit that
  is over in another way, as one to places that it had met before. `from-both-ends`
  has both, as the agent finds only later that what it met from one end is what it
  met from the other. The earlier name stays, and the later one stands for it."
  [{:keys [start fold without folded kept] :as path}]
  (testing "when there are more names than there is space for"
    (let [agents (run path (start (rooms 4)) 40)]
      (is (<= 2 (count (folded (peek agents)))))
      (is (every? #(not-any? (folded %) (vals (folded %))) agents)
          "what a name stands for was not folded away itself")
      (is (= [] (leftovers path agents)))))
  (testing "when two names turn out to be one"
    (let [agent (peek (run path (start (rooms 6)) 30))
          tables (fn [name agent] (set (map first (where #{name} (kept agent)))))
          after (fold agent :room/b :room/a)]
      (is (= {:room/b :room/a} (folded after)))
      (is (= [] (leftovers path [after])))
      (is (empty? (remove (tables :room/a after) (tables :room/b agent)))
          "nothing that was known is dropped with the name")
      (testing "and the world goes on using it"
        (is (= [] (leftovers path (run path after 12)))))))
  (testing "when the agent finds out by itself that two places are one"
    (doseq [[domain {:keys [acts] :as world}] places/from-both-ends]
      (testing domain
        (let [agents (run path (start world) (count acts))]
          (is (seq (folded (peek agents))))
          (is (= [] (leftovers path agents)))))))
  (testing "when a sense does not count any more"
    (let [agent (without (start corridor) :touch)]
      (is (seq (folded agent)))
      (is (= [] (leftovers path (cons agent (run path agent 12))))))))

(defn what-was-expected-can-be-met-without-a-sense
  "What was learned with all senses can be compared with what is sensed once the
  agent no longer goes by one of them. That sense told nothing and the world is
  the same as before. So no place is new, and what is clearly expected comes
  more often than not."
  [{:keys [start without known came?] :as path}]
  (let [learned (run path (start corridor) 40)
        agent (without (peek learned) :touch)
        later (run path agent 24)
        {met true other false} (frequencies (map came? later))]
    (is (some true? (map came? learned)) "it had learned what comes next")
    (is (<= (apply max (map known later)) (known agent)) "no place is taken for a new one")
    (is (< (or other 0) (or met 0)) "what it expects comes")))

;; --- the runtime as it is now -----------------------------------------------------

(defn- named
  "The environment also tells the names that `world` has for its states."
  [{:keys [observe step] :as env} world]
  (let [name-in (comp (:name world) :state)]
    (assoc env
           :observe #(assoc (observe %) :state-id (name-in %))
           :step (fn [before act]
                   (let [result (step before act)]
                     (update result :transition assoc
                             :state-id (name-in before) :next-state-id (name-in (:env result))))))))

(defn- begin [{:keys [names actions] :as world}]
  (let [opts (-> (#'learning/agent-opts world 3 {})
                 (assoc :env (#'learning/env-spec world 3 0))
                 (update :config merge {:curiosity {} :credit {} :consolidation {:enabled? true}
                                        :episodic-store (episodic/memory-episodic-store)}))]
    (rt/make-runtime
     (if-not names
       opts
       (-> opts
           (update :env named world)
           (assoc :spatial-layout (online/make-map {:n-max 16 :initial-features {:room/a {:u [1.0 0.0 0.0]}}}))
           (assoc-in [:initial :regions :action-model]
                     (belief/make-action-model
                      {:actions actions :states names :prior 1.0 :forget 0.99
                       :outcome-schema (grounding/make-outcome-schema
                                        learning/needs [] {:factored? true :threshold 0.05})}))
           (update-in [:config :grounding] assoc
                      :max-active names :state-fn (comp :state-id :env-observation))
           (assoc-in [:config :hierarchy]
                     {:enabled? true :max-levels 2 :max-basins 4 :min-basin-size 1
                      :min-clusters 2 :max-clusters 2 :min-timescale-separation 1.2
                      :min-dwell-ratio 0.4 :max-boundary-flux 0.65 :min-edge-count 1.0
                      :consolidation-interval 4 :min-evidence-observations 4 :level-horizon 2}))))))

(def runtime-now
  "What it keeps in its tables of states, looks and basins. An agent is a runtime
  together with how the last expectation came out."
  (letfn [(expectations [runtime]
            (let [{:keys [clear looks]} (:fill-in runtime)]
              [(or clear 0) (reduce + 0 (map :confirmed (vals looks)))]))
          (step [{:keys [runtime]}]
            (let [after (rt/step runtime)
                  [expected met] (map - (expectations after) (expectations runtime))]
              {:runtime after :came? (when (pos? expected) (pos? met))}))
          (registry [agent] (get-in agent [:runtime :grounding :registry]))]
    {:start (fn [{:keys [leads] :as world}]
              {:runtime (if leads
                          (places/begin world {:remembers? true :replays? true :config {:curiosity {} :credit {}}})
                          (begin world))})
     :step step
     :fold (fn [agent from to] (update agent :runtime @#'rt/fold-states {from to}))
     ;; it finds out by itself that a sense tells nothing
     :without (fn [agent sense]
                (let [counts? (fn [{:keys [runtime]}]
                                (let [relevant (get-in runtime [:relevance :relevant])]
                                  (or (nil? relevant) (relevant sense))))]
                  (or (first (drop-while counts? (take 300 (iterate step agent))))
                      (throw (ex-info "The sense is still used" {:sense sense})))))
     :folded (fn [agent]
               (let [reg (registry agent)]
                 (into {} (map (fn [name] [name (grounding/canonical-id reg name)]))
                       (keys (:redirects reg)))))
     ;; a few records only tell which names there were, some of them so that no
     ;; name is given twice
     :kept (fn [{:keys [runtime]}]
             (letfn [(without-former [reg] (dissoc reg :redirects :redirect-order :archived))]
               (-> (dissoc runtime :holon.sensorimotor.runtime/config
                           :holon.sensorimotor.runtime/collaborators :telemetry :env)
                   (update :grounding dissoc :retired-id)
                   (update-in [:grounding :registry] without-former)
                   (cond->
                    (:hierarchy runtime)
                     (update-in [:hierarchy :levels 0 :registry] without-former)
                     (:relevance runtime)
                     (update :relevance #(-> (dissoc % :retired)
                                             (update :rows update-vals (fn [row] (dissoc row :sensed)))))))))
     :known (fn [{:keys [runtime]}] (count (get-in runtime [:fill-in :looks])))
     :came? :came?}))

(deftest names-in-the-runtime-now
  (a-name-folded-away-is-used-nowhere runtime-now))

(deftest senses-in-the-runtime-now
  (what-was-expected-can-be-met-without-a-sense runtime-now))
