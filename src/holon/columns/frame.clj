(ns holon.columns.frame
  "One algorithm that is applied again inside of itself.

  A frame has places, knows what actions do between them, and where the agent
  is in it. A place holds what is sensed there, or a frame. So a frame is all
  there is: a room, a thing in it, and a part of that thing.

  A step goes from the outside in. If the action is a move in a frame, it
  leads to another place there. If not, it is handed to the frame at the place
  where the agent is, that does the same with it. If there is none, and
  something else is sensed than before, there is one now: the place was no
  mere feature.

  What actions do is learned by each frame from the steps taken in it (see
  `displacement`). Until it knows, its places are only known by what is sensed
  there and by which action led from one to the other. Once it does, they are
  put on its grid.

  Where the agent is belongs to the frame, and stays when it leaves. So a
  thing is expected to be as it was left."
  (:require [holon.columns.displacement :as displacement]))

(def defaults
  {:first-fit 48    ; steps after which a frame tries to find out what actions do
   :history 2048})  ; and most of them it keeps

(defn make-frame
  "A frame of which nothing is known."
  ([] (make-frame {}))
  ([opts] {:config (merge defaults opts) :places {} :links {} :at nil :moves nil
           :record [] :steps 0 :next-fit (:first-fit (merge defaults opts))}))

(defn- place-key [at] (if (vector? at) (mapv #(Math/round (* 100.0 (double %))) at) at))

(declare observe expected)

(defn- place-at [{:keys [places]} at] (get places (place-key at)))

(defn- seen-at
  "What is to be sensed at a place as it is now."
  [{:keys [look inside]}] (if inside (expected inside) look))

(defn expected
  "What the agent would sense in this frame where it is, or after `action`.
  nil if that is not known."
  ([{:keys [at] :as frame}] (seen-at (place-at frame at)))
  ([{:keys [at links moves inward] :as frame} action]
   (let [{:keys [inside walls] :as here} (place-at frame at)
         to (when (and moves (not (displacement/way? moves action))) (displacement/after moves at action))]
     (cond
       (nil? here) nil
       (and to (not= (place-key to) (place-key at)))
       (if (contains? walls action) (seen-at here) (seen-at (place-at frame to)))
       (and (contains? links [(place-key at) action]) (not (contains? inward action))) (seen-at (place-at frame (get links [(place-key at) action])))
       inside (expected inside action)
       ;; it does nothing in this frame, and there is no other here
       (or moves (contains? inward action)) (seen-at here)))))

(defn- sense-at
  "The agent is at the place `at` and senses `sensed` there, after `action` if
  that did not bring it there. What does not look as it did becomes a frame."
  [{:keys [config] :as frame} at action sensed]
  (let [k (place-key at) {:keys [look inside] :as place} (get-in frame [:places k])
        frame (assoc frame :at at)]
    (cond
      (nil? place) (assoc-in frame [:places k] {:at at :look sensed})
      inside (assoc-in frame [:places k :inside] (observe inside action sensed))
      (= look sensed) frame
      :else (assoc-in frame [:places k] {:at at :walls (:walls place)
                                         :inside (-> (make-frame config) (observe nil look) (observe action sensed))}))))

(defn- step
  "Where `action` led in this frame."
  [{:keys [at moves inward] :as frame} action sensed]
  (let [k (place-key at)
        to (when (and moves at action (not (displacement/way? moves action))) (displacement/after moves at action))]
    (cond
      ;; it does not know yet what actions do: a place is what it looks like
      (and (nil? moves) (not (and (some? at) (contains? inward action))))
      (let [to (or (some (fn [[k p]] (when (= sensed (seen-at p)) k)) (sort-by (comp str key) (:places frame))) (count (:places frame)))]
        (cond-> (sense-at frame to nil sensed)
          (and action (some? at)) (assoc-in [:links [k action]] to)))

      (or (nil? to) (= (place-key to) k)) (sense-at frame (if (some? at) at (displacement/origin moves)) action sensed)

      ;; nothing changed, and that is not what is there: the way is blocked
      (and (= sensed (seen-at (place-at frame at))) (not= sensed (some-> (place-at frame to) seen-at)))
      (assoc-in frame [:places k :walls] (conj (or (:walls (place-at frame at)) #{}) action))

      :else (-> (sense-at frame to nil sensed) (update-in [:places k :walls] (fnil disj #{}) action)))))

(defn- replayed
  "The frame, had it known from the start that actions do `moves`, and how
  surprising what it sensed would have been then: the sum of -log p. What it
  has no place for yet could be anything it knows. A map that has to learn the
  same thing more than once is surprised more often."
  [{:keys [record] :as frame} moves inward]
  (let [looks (double (inc (count (set (map second record))))) hit 0.97]
    (reduce (fn [[f surprise] [action sensed]]
              (let [guess (when action (expected f action))]
                [(step f action sensed)
                 (+ (double surprise)
                    (cond (nil? action) 0.0
                          (nil? guess) (Math/log looks)
                          (= guess sensed) (- (Math/log hit))
                          :else (- (Math/log looks) (Math/log (- 1.0 hit)))))]))
            [(assoc frame :moves moves :inward inward :places {} :links {} :at (when moves (displacement/origin moves))) 0.0]
            record)))

(defn- along
  "The actions of `moves` in groups that go along the same line, or round."
  [{:keys [displacements turns headings]}]
  (let [move-of (if (< 1 (long (or headings 1)))
                  (into {} (for [[k v] displacements :when (and (vector? k) (= 0 (second k)))] [(first k) v]))
                  displacements)
        dot (fn [u v] (reduce + 0.0 (map * u v)))
        same-line? (fn [a b] (let [u (move-of a) v (move-of b)]
                               (and u v (let [uv (double (dot u v))] (< (Math/abs (- (* uv uv) (* (double (dot u u)) (double (dot v v))))) 1.0e-6)))))]
    (reduce (fn [groups a] (if-let [g (first (filter #(same-line? a (first %)) groups))] (conj (disj groups g) (conj g a)) (conj groups #{a})))
            (into #{} (map hash-set) (keys turns))
            (sort-by str (keys (apply dissoc move-of (keys turns)))))))

(defn- understand
  "Tries to find out what actions do from the steps so far. Which of them are
  moves in this frame, and which belong to frames at its places, is not said
  by anything but the result: of the ways to divide them, takes the one with
  which it would have been surprised least."
  [{:keys [record steps next-fit config] :as frame}]
  (if (< (long steps) (long next-fit))
    frame
    (let [sensed (mapv second record) actions (mapv #(if-some [a (first %)] a ::displacement/gap) (rest record))
          fit-without (fn [inward] (displacement/fit sensed (mapv #(if (contains? inward %) ::displacement/gap %) actions) {}))
          judge (memoize (fn [inward] (when-let [moves (fit-without inward)] (let [[f surprise] (replayed frame moves inward)] {:frame f :surprise surprise :inward inward :moves moves}))))
          ;; one group after the other goes, down to none: that two have to go may
          ;; only show when both have
          thinned (fn [inward]
                    (loop [now (judge inward) tried []]
                      (if (nil? now)
                        tried
                        (let [others (keep #(judge (into (:inward now) %)) (along (:moves now)))]
                          (recur (when (seq others) (apply min-key :surprise others)) (conj tried now))))))
          ;; begins with all of them, with what it believes now, and with what
          ;; seems to move here taken for the inside instead of the outside
          all (thinned #{})
          tried (concat all (thinned (:inward frame #{})) (mapcat thinned (distinct (map #(reduce into #{} (along (:moves %))) all))))
          best (when (seq tried) (apply min-key :surprise tried))
          ;; the same without a grid, where places are known by what is sensed
          loose (loop [inward #{} left (set (remove #{::displacement/gap} actions)) tried []]
                  (let [[f surprise] (replayed frame nil inward) tried (conj tried {:frame f :surprise surprise :inward inward})
                        others (for [a (sort-by str left) :let [[_ surprise] (replayed frame nil (conj inward a))]] [surprise a])
                        [other a] (when (next left) (apply min-key first others))]
                    (if (and other (< (double other) (double surprise))) (recur (conj inward a) (disj left a) tried) tried)))
          best (:frame (apply min-key :surprise (cond->> loose best (cons best))))]
      (assoc best :next-fit (* 2 (long next-fit))))))

(defn observe
  "`action` led to `sensed`. Without an action the agent just came here, and
  may find it as it was or not."
  [{:keys [config] :as frame} action sensed]
  (-> frame
      (step action sensed)
      (update :record #(let [r (conj % [action sensed])] (if (< (* 2 (long (:history config))) (count r)) (vec (take-last (:history config) r)) r)))
      (update :steps inc)
      understand))

(defn outline
  "The frame as places and what is inside of them."
  [{:keys [places moves]}]
  {:places (count places) :dimensions (:dimensions moves) :inside (vec (keep (comp #(some-> % outline) :inside) (vals places)))})
