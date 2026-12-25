(ns holon.columns.atlas
  "What the models know, as an agent needs it to plan: a graph of the places it
  can get to from where it may be, and what is there.

  A place that showed several looks is several entries, one for each. An action
  that changes what is there leads from one to the other, as a step leads to
  the next place, and a way into something else to a place on another map."
  (:require [holon.columns.looks :as looks]
            [holon.columns.models :as models]))

(defn- likeliest [counts] (when (seq counts) (key (apply max-key val counts))))

(defn- place
  "One entry of the graph: where each action leads from the place `at` of a
  thing that is turned like this, while it shows `look`."
  [{:keys [moves models]} {:keys [wall-of ways leaves changes-of tells does]} actions {:keys [id turn model last]} at look]
  (let [told (fn [to] (when-not (get-in model [:places to]) (likeliest (:shows (tells {:id id :model model} to)))))
        ;; how likely what the others tell of a place does not hold for this one
        unsure (fn [to] (if (told to) (- 1.0 (double (reduce max (vals (:shows (tells {:id id :model model} to)))))) 0.0))
        key-of (fn [to] (when-let [look (or (get last to) (likeliest (get-in model [:places to])) (told to))] [id turn to look]))]
    (reduce (fn [entry action]
              (let [a (get turn action) here [id turn at look]
                    ;; what came of it here before, if it left the agent where it was
                    stays (let [came (likeliest (does {:id id :model model} [look (or a action)]))] (if came [id turn at came] here))
                    gone (double (leaves {:id id :turn turn :at at :model model} action))
                    [[other to between] _] (when (< 0.5 gone) (first (sort-by (comp - val) (get ways [id at (or a action)]))))
                    [blocked free] (get-in model [:ways [at look a]]) tried (+ (long (or blocked 0)) (long (or free 0)))
                    p (if a (double (wall-of {:id id :model model} at look a)) 1.0) ahead (when a (or (key-of (mapv + at (moves a))) :unmapped))]
                (cond
                  (and other (get-in models [other :places to]))
                  (assoc-in entry [:next action] [other (update-vals turn between) to (likeliest (get-in models [other :places to]))])
                  (nil? a) (cond-> (assoc-in entry [:next action] stays)
                             ;; what did nothing so far may do something here
                             (= stays here) (assoc-in [:perhaps action] [:unmapped (changes-of {:id id :model model} look action)]))
                  (< 0.5 p) (cond-> (assoc-in entry [:next action] stays) (< p 1.0) (assoc-in [:perhaps action] [ahead (- 1.0 p)]))
                  :else (cond-> (assoc-in entry [:next action] ahead) (zero? tried) (assoc-in [:untried action] (max p (double (unsure (mapv + at (moves a))))))))))
            {:at at :next {}} actions)))

(defn chart
  "`:here` {key probability}, the places the agent may be at, what is `:sensed`
  now, and `:places` {key {:at place, :sensed what is there, :next {action
  key}}}. A blocked action leads back to the same place, and one that leads off
  the map to `:unmapped`. For each blocked one, `:perhaps` has {action [key
  p]}: where it leads if there is no wall after all, and how likely that is.
  `:untried` has {action p} for the steps that were never taken: how likely
  they do not lead there. An action that did nothing here so far may lead to
  something new, as likely as such a thing happened before. What a thing does
  not know of a place is taken from those that agree with it. nil
  while it does not know yet what its actions do."
  [{:keys [hypotheses looks models moves log] :as state}]
  (when (and moves (seq hypotheses))
    (let [weights (map #(Math/exp (- (double (:cost %)))) hypotheses) all (double (reduce + weights))
          known (models/known state)
          actions (vec (sort (distinct (keep first log))))
          here (reduce (fn [m [{:keys [id turn at look]} w]] (update m [id turn at look] (fnil + 0.0) (/ (double w) all))) {} (map vector hypotheses weights))
          maps (reduce (fn [m {:keys [id turn] :as h}] (if (m [id turn]) m (assoc m [id turn] h))) {} hypotheses)
          of (fn [id turn] (or (maps [id turn]) {:id id :turn turn :model (models id)}))
          places (loop [front (vec (keys here)) places {}]
                   (if-let [[id turn at look :as k] (peek front)]
                     (if (places k)
                       (recur (pop front) places)
                       (let [entry (assoc (place state known actions (of id turn) at look) :sensed (looks/pattern looks look))
                             on (remove #(or (= :unmapped %) (places %)) (concat (vals (:next entry)) (map first (vals (:perhaps entry)))))]
                         (recur (into (pop front) on) (assoc places k entry))))
                     places))]
      {:here here :sensed (looks/pattern looks (:look (first hypotheses))) :places places})))

(defn whereabouts
  "The frames the agent is in, [[thing]], nil while that is not sure."
  [state]
  (let [[id p] (models/recognized state)]
    (when (and id (< 0.95 (double p))) [[(if (= :new id) (:next state) id)]])))
