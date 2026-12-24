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
  ([{:keys [at links moves] :as frame} action]
   (let [{:keys [inside walls] :as here} (place-at frame at)
         to (when (and moves (not (displacement/way? moves action))) (displacement/after moves at action))]
     (cond
       (nil? here) nil
       (and to (not= (place-key to) (place-key at)))
       (if (contains? walls action) (seen-at here) (seen-at (place-at frame to)))
       (contains? links [(place-key at) action]) (seen-at (place-at frame (get links [(place-key at) action])))
       inside (expected inside action)
       ;; it does nothing in this frame, and there is no other here
       moves (seen-at here)))))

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
  [{:keys [at moves links] :as frame} action sensed]
  (let [k (place-key at)
        to (when (and moves at action (not (displacement/way? moves action))) (displacement/after moves at action))]
    (cond
      ;; it does not know yet what actions do: a place is what it looks like
      (nil? moves)
      (let [to (or (some (fn [[k p]] (when (= sensed (seen-at p)) k)) (sort-by (comp str key) (:places frame))) (count (:places frame)))]
        (cond-> (sense-at frame to nil sensed)
          (and action (some? at)) (assoc-in [:links [k action]] to)))

      (or (nil? to) (= (place-key to) k)) (sense-at frame (or at (displacement/origin moves)) action sensed)

      ;; nothing changed, and that is not what is there: the way is blocked
      (and (= sensed (seen-at (place-at frame at))) (not= sensed (some-> (place-at frame to) seen-at)))
      (assoc-in frame [:places k :walls] (conj (or (:walls (place-at frame at)) #{}) action))

      :else (-> (sense-at frame to nil sensed) (update-in [:places k :walls] (fnil disj #{}) action)))))

(defn- understand
  "Tries to find out what actions do from the steps so far. If that is news,
  goes through them once more."
  [{:keys [record moves steps next-fit config] :as frame}]
  (if (< (long steps) (long next-fit))
    frame
    (let [found (displacement/fit (mapv second record) (mapv #(or (first %) ::displacement/gap) (rest record)) {})
          frame (assoc frame :next-fit (* 2 (long next-fit)))
          shape (juxt :dimensions :headings :turns :ways)]
      (if (or (nil? found) (= (shape found) (some-> moves shape)))
        frame
        (reduce (fn [f [action sensed]] (step f action sensed))
                (assoc frame :moves found :places {} :links {} :at (displacement/origin found))
                record)))))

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
