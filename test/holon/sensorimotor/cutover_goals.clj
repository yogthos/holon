(ns holon.sensorimotor.cutover-goals
  "Which places recall has to get for the goal of the agent, whatever keeps its
  places and its goals.

  A goal is a place, or several places that belong together. The agent has got to
  those as soon as it is at one of them, so what happened at any of them tells
  what to expect. Recall gets just these places, wherever the agent is by then,
  and beside them the place where it is.

  A case is a function of a path, a map of the functions that ask it:

  :start [way]          an agent that was led along `way` until it knew the places
                        and which of them belong together. From then on it is led
                        along it again and again, from the beginning
  :toward [agent goal]  the agent when it wants to get to `goal`, which is the
                        name of a place, or a set of names that belong together
  :step [agent]         the agent once it was at the next place, and has gone on
  :place [agent name]   what it takes the place of that name for
  :asked [agent]        {:here place, :goal #{place ..}}, what recall got from it
                        at the place where it was last

  The suite does not run this file, as the runtime does not pass yet. It makes a
  place of the group that the agent is in, not of its target. And it asks its map
  by the name of that group, but the map only has the names of states. So recall
  gets the place where the agent is if the goal is a state, and no place at all if
  it is a basin. It gets no repair, as the map is to be replaced. The path that
  replaces it has to pass. Then this becomes a test like the others, and
  `runtime-now` goes."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.semimarkov :as semimarkov]
            [holon.agent.spacetime :as spacetime]
            [holon.region.belief :as belief]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]
            [holon.spatial.online :as online]))

(def groups [#{:a :b :c} #{:d :e :f}])

(def way
  "To and fro among three places for a while, then among three others."
  (into [] (mapcat #(take 12 (cycle %))) [[:a :b :c :b] [:d :e :f :e]]))

(defn- gets-the-places-of
  "Whether recall gets each of `goals` right, from every place."
  [{:keys [start toward step place asked]} goals]
  (reduce (fn [agent [goal here]]
            (let [agent (step (toward agent goal))
                  places (fn [names] (set (map #(place agent %) names)))
                  got (asked agent)]
              (testing (str "at " here ", on the way to " goal)
                (is (= 6 (count (disj (places way) nil))) "it can tell the places apart")
                (is (= (place agent here) (:here got)))
                (is (= (places (if (set? goal) goal [goal])) (:goal got))))
              agent))
          (start way)
          (for [goal goals here way] [goal here])))

(defn a-goal-that-is-a-state-is-its-place [path]
  (gets-the-places-of path (distinct way)))

(defn a-goal-that-is-a-basin-is-all-of-its-places [path]
  (gets-the-places-of path groups))

;; --- the runtime as it is now -------------------------------------------------

(defn- now-at [{:keys [way t]}] (nth way (mod t (count way))))

(def ^:private a-map
  "As far apart as can be, and it stays like that. On the map that the runtime
  makes itself of this way, all six lie in two cells, and one level up in one."
  (online/make-map
   {:n-max 8 :frozen? true
    :initial-features {:a {:u [1.0 0.0 0.0]} :b {:u [0.0 1.0 0.0]} :c {:u [0.0 0.0 1.0]}
                       :d {:u [-1.0 0.0 0.0]} :e {:u [0.0 -1.0 0.0]} :f {:u [0.0 0.0 -1.0]}}}))

(defn- start-runtime [way]
  (let [options ((var-get (resolve 'holon.sensorimotor.runtime-test/hierarchy-runtime-opts)))
        look (get-in options [:env :observe])
        env {:initial {:way way :t 0}
             :observe #(assoc (look %) :state-id (now-at %) :decision-state (now-at %))
             :step (fn [env _]
                     (let [next-env (update env :t inc)]
                       {:env next-env :reward 0.0 :outcome 0
                        :transition {:action 0 :outcome 0 :reward 0.0
                                     :state-id (now-at env) :next-state-id (now-at next-env)}}))}]
    (-> options
        (assoc :env env :spatial-layout a-map)
        (assoc-in [:initial :regions :action-model]
                  (belief/make-action-model {:actions 2 :states 8 :outcomes 2 :prior 1.0 :forget 0.99}))
        (assoc-in [:config :grounding :max-active] 8)
        (assoc-in [:config :episodic-store] (episodic/memory-episodic-store))
        rt/make-runtime
        (rt/advance (count way)))))

(defn- wanting
  "As if a level had chosen `goal` by itself. In the lowest level each state is a
  group of its own, and the next one has the basins."
  [runtime goal]
  (let [{:keys [micro->basin basin->micros]} (get-in runtime [:hierarchy :levels 1 :basin-map])
        here (now-at (:env runtime))
        [level from to] (if (set? goal)
                          [1 (micro->basin here) (some (fn [[basin states]] (when (= goal (set states)) basin)) basin->micros)]
                          [0 here goal])
        _ (when-not to (throw (ex-info "It has no such basin" {:goal goal :basins basin->micros})))
        stay? (= from to)]
    (-> runtime
        (update-in [:hierarchy :levels] (partial mapv #(assoc-in % [:current :option] nil)))
        (update-in [:hierarchy :levels level :current] assoc
                   :basin from :target to :kind (if stay? :stay :reach)
                   :option (if stay? (semimarkov/stay-option-id from) (semimarkov/reach-option-id from to))))))

(def runtime-now
  "It has a map of states, and goals in levels of basins."
  {:start start-runtime
   :toward wanting
   :step rt/step
   ;; What happened in a state is kept in its finest cell, and in those that this
   ;; one is a part of. A level may well find another cell for the same state.
   :place (fn [runtime state]
            (:cell-p1 (spacetime/level-frame {:level 0 :layout (:spatial-layout runtime) :state-id state})))
   :asked (fn [runtime]
            (let [{:keys [frame goal-frames]} (get-in runtime [:working-context :signature])]
              {:here (:cell-p1 frame) :goal (into #{} (keep :cell-p1) goal-frames)}))})

(deftest a-goal-that-is-a-state-now (a-goal-that-is-a-state-is-its-place runtime-now))

(deftest a-goal-that-is-a-basin-now (a-goal-that-is-a-basin-is-all-of-its-places runtime-now))
