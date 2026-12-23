(ns holon.columns.frame-tracker
  "Keeps track of which reference frame the agent is in and where in it, and
  maps the frame as it goes. It is given only the actions and what is sensed.

  What each action does is learned first (`displacement`). After that every
  step compares what the map expects at the new place with what is sensed:

  - as expected: the position is confirmed;
  - nothing known there: the place is added to the map;
  - nothing changed although the action moves: it was blocked, or the next
    place looks the same. If the map cannot tell, both are kept as possible
    positions until one is refuted or clearly the better. Each notes what it
    passes, and only the notes of the one that is left are added to the map;
  - something else: either the agent is not where it thought, or this place
    has changed or was mapped wrongly. It goes on. If what follows fits, the
    map is corrected here, and if not, the agent is lost and searches.

  While searching it narrows down the known frames, and keeps a small map of
  its own of what it passes. A known frame is accepted once it has predicted
  enough that chance would not have. If nothing fits for long enough, this is
  a new frame. Either way the small map is added to it, so what was seen while
  searching is not lost, and a part of a known frame that was never visited is
  not taken for another frame.

  Every place in the map has a place cell. It holds the exact position in the
  frame, what was sensed there, and which actions were blocked. Without the
  exact position, rounding to grid cells adds up along a path, and a place
  reached by another path is taken for a new one.

  Where an action was blocked is part of the map. What was sensed before the
  effect of the actions was known is gone through once more when it is.

  `imagine` says what an action would lead to, without changing anything.

  Limits: nothing is mapped if some actions change the orientation (see
  `displacement`). A frame ends only where movement does not explain what is sensed, as
  after a jump. Two rooms joined by a door become one frame."
  (:require [holon.columns.column-pooler :as cp]
            [holon.columns.displacement :as displacement]
            [holon.columns.frame-column :as fc]
            [holon.columns.location-column :as lc]))

(def defaults
  {:minicolumns 150  ; how many there are to sense
   :modules 20 :cells-per-axis 10
   :scale 4.0        ; period of the grid, in steps of average length
   :fit 0.8          ; share of what is sensed that was expected
   :same-frame 0.9   ; share of a frame's cells that names it
   :hit 0.97         ; how often a place in a map looks as expected
   :sure 4.6         ; log odds that settle where the agent is, 100 to 1
   :recent 20        ; steps before a place counts as evidence again
   :positions 8      ; most positions kept in mind at once
   :new-after 20     ; places that make a frame, if there are as many
   :replay 512       ; steps gone through again once actions are understood
   :seed 42})

(defn- new-column [{:keys [minicolumns modules cells-per-axis scale seed column]}]
  (fc/make-frame-column
   (merge {:location {:modules (lc/grid-configs {:modules modules :cells-per-axis cells-per-axis
                                                 :scale scale})
                       ;; What is no longer found at a place is forgotten there.
                       ;; That needs no better match than expecting it does.
                       :feature-params {:column-count minicolumns
                                        :min-threshold (long (Math/ceil (* 0.8 (double modules))))
                                        :basal-predicted-segment-decrement 0.6}}
           :seed seed}
          column)))

(defn- blank
  "Without any map."
  [tracker]
  (assoc tracker :column (new-column (:config tracker))
         :frames {} :origins {} :places {} :extent {} :frame nil :search nil :positions nil))

(defn make-tracker
  "Options: see `defaults`; `:column` goes to `frame-column/make-frame-column`
  and `:displacement` to `displacement/make-learner`."
  ([] (make-tracker {}))
  ([opts]
   (let [config (merge defaults opts)]
     (blank {:config config
             :learner (displacement/make-learner (:displacement config))
             :actions [] :tried 0 :unchanged 0 :next-frame 1 :sensed nil}))))

(defn- fits? [tracker expected sensed]
  (and (seq expected)
       (>= (count (filter (set expected) sensed))
           (* (double (get-in tracker [:config :fit])) (count sensed)))))

(defn- expected [column] (lc/expected-features (:column column)))

(defn- recognized
  "The only known frame that what was sensed so far belongs to, or nil."
  [{:keys [column frames config]}]
  (when (lc/one-place? (:column column))
    (let [found (keep (fn [[id cells]]
                        (when (<= (double (:same-frame config))
                                  (double (cp/overlap (:things column) cells)))
                          id))
                      frames)]
      (when (= 1 (count found)) (first found)))))

(defn- moves? [move] (boolean (some #(< 1.0e-6 (Math/abs (double %))) move)))

;; ---------------------------------------------------------------- positions

(defn- place-key [at] (mapv #(Math/round (* 100.0 (double %))) at))

(defn- shifted [at move] (mapv + at move))

(defn- column-at
  "The column at a position in a known frame."
  [{:keys [column frames origins]} id at]
  (-> column
      (update :column lc/at-phases (get origins id) at)
      (assoc-in [:things :active-cells] (get frames id))))

(defn- place-of
  "The position of the place in frame `id` that was just recognized."
  [{:keys [column places config]} id]
  (let [here (set (lc/sensed-location-cells (:column column)))
        shared (fn [{:keys [cells]}] (count (filter here cells)))
        best (when (seq (get places id)) (apply max-key shared (vals (get places id))))]
    (when (and best (<= (* 0.8 (long (:modules config))) (shared best)))
      (:at best))))

(defn- learn-place
  "Store what is sensed at `at` in frame `id`."
  [tracker id at sensed]
  (let [column (fc/sense (column-at tracker id at) sensed {:learn? true})]
    (-> tracker
        (assoc :column column)
        (update-in [:places id (place-key at)] merge
                   {:at at :sensed sensed
                    :cells (vec (lc/learning-location-cells (:column column)))}))))

(defn- chance
  "How often something would fit `expected` anyway, from what was sensed so
  far."
  ^double [tracker expected]
  (let [past (take-last 256 (get-in tracker [:learner :sensed]))
        n (count past)]
    (/ (+ 0.5 (count (filter #(fits? tracker expected %) past))) (+ 1.0 n))))

(defn- known-wall?
  [{:keys [frame places]} {:keys [at walls]} action]
  (let [k (place-key at) noted (get walls [k action])]
    (boolean (if noted
               (:blocked? noted)
               (get-in places [frame k :walls action])))))

(defn- note-wall [{:keys [at] :as position} action blocked?]
  (assoc-in position [:walls [(place-key at) action]] {:at at :action action :blocked? blocked?}))

(defn- blocked-rate
  "How often nothing changes although the action moves."
  ^double [{:keys [tried unchanged]}]
  (/ (+ 1.0 (double unchanged)) (+ 2.0 (double tried))))

(defn- next-positions
  "Where the agent may be after `move`, given that it may have been at
  `position`. Two counts say how much what is sensed speaks for each: `:odds`
  against being somewhere else altogether, and `:lead` against the other
  positions. Both are log likelihoods relative to how common the sensation is,
  so finding something at a place not known yet counts nothing either way.
  While the frame is not known there are only the notes."
  [{:keys [frame] :as tracker} {:keys [at fitted notes] :as position} action move sensed]
  (let [hit (double (get-in tracker [:config :hit]))
        to (shifted at move)
        ahead (when frame (column-at tracker frame to))
        k (place-key to)
        noted (get-in notes [k :sensed])
        there (or noted (when ahead (expected ahead)))
        still? (and (moves? move) (= sensed (:sensed tracker)))
        wall? (and (moves? move) (known-wall? tracker position action))
        blocked (blocked-rate tracker)
        ;; only what is still possible needs weighing
        moved (cond-> (assoc position :column ahead :at to)
                (and still? (not wall?)) (update :lead + (Math/log (- 1.0 blocked)))
                ;; it went where the map has a wall
                wall? (-> (assoc-in [:walls [(place-key at) action]] {:at at :action action :blocked? false})
                          (update :odds + (Math/log (- 1.0 hit)))
                          (update :lead + (Math/log (- 1.0 hit)))))
        stayed (when still?
                 (cond-> (update position :lead + (- (Math/log (chance tracker sensed))))
                   (not wall?) (-> (note-wall action true)
                                   (update :lead + (Math/log blocked)))))]
    (cond
      (and still? wall?) [stayed]

      (fits? tracker there sensed)
      (let [evidence (Math/log (/ hit (chance tracker there)))]
        (cond-> [(cond-> (if noted
                           moved
                           (update moved :column
                                   #(update % :column lc/sense sensed false
                                            (get-in tracker [:frames frame]))))
                   true (update :lead + evidence)
                   ;; A place that was just visited is no proof that the agent
                   ;; is where it thinks: it may think so because of that place.
                   (not (some #{k} fitted)) (update :odds + evidence))]
          still? (conj stayed)))

      (empty? there)
      (cond-> [(assoc-in moved [:notes k] {:at to :sensed sensed})]
        still? (conj stayed))

      still? [stayed]

      :else (let [evidence (Math/log (/ (- 1.0 hit) (- 1.0 (chance tracker there))))]
              [(-> moved
                   (update :odds + evidence)
                   (update :lead + evidence)
                   (assoc-in [:notes k] {:at to :sensed sensed :instead? true}))]))))

(defn- likely
  "Best first, without positions that are clearly worse than the best, or than
  being somewhere else altogether, which has odds of zero. Confidence is
  limited, so that a jump is noticed however long all went well."
  [{:keys [config]} positions]
  (when (seq positions)
    (let [sure (double (:sure config))
          best (double (reduce max (map :lead positions)))
          excess (max 0.0 (- (double (reduce max (map :odds positions))) sure))
          kept (->> positions
                    (map #(update % :odds - excess))
                    (remove #(or (neg? (double (:odds %))) (< (double (:lead %)) (- best sure))))
                    (sort-by (fn [p] [(- (double (:lead p))) (place-key (:at p))]))
                    (reduce (fn [[seen out] p]
                              (let [k (place-key (:at p))]
                                (if (seen k) [seen out] [(conj seen k) (conj out p)])))
                            [#{} []])
                    second
                    (take (:positions config))
                    (mapv (fn [p] (update p :fitted #(vec (take-last (:recent config)
                                                                     (conj % (place-key (:at p)))))))))]
      (if (next kept) kept (mapv #(assoc % :lead 0.0) kept)))))

(defn- position-at [config column at]
  {:column column :at at :odds (:sure config) :lead 0.0 :fitted [] :notes {} :walls {}})

(defn- settled?
  "Whether the first of `positions` is the only one, and beyond doubt."
  [{:keys [config]} [best rival]]
  (boolean (and best (nil? rival)
                (<= (- (double (:sure config)) 1.0e-6) (double (:odds best))))))

(defn located?
  "Whether the agent knows its frame and its place there."
  [tracker]
  (boolean (and (:frame tracker) (settled? tracker (:positions tracker)))))

(defn- advance
  "All positions that are possible after a move, best first."
  [tracker positions action move sensed]
  (likely tracker (mapcat #(next-positions tracker % action move sensed) positions)))

(defn- established?
  "Whether this much experience makes a frame: many places, or all there are.
  Wandering along a line takes n^2 steps to find the end of n places, so that
  many `:steps` without a new one mean there are no more."
  [{:keys [config]} {:keys [places steps]}]
  (or (<= (long (:new-after config)) (long places))
      (<= (* (long places) (long places)) (long steps))))

(defn- in-frame
  "Settle in a known frame, at a position in it."
  [{:keys [config] :as tracker} id at]
  (let [column (column-at tracker id at)]
    (assoc tracker :frame id :search nil :column column
           :positions [(position-at config column at)])))

(defn- absorb
  "Add what was noted on the way to the frame the agent now knows it is in.
  `offset` is where the notes began in this frame."
  [{:keys [frame] :as tracker} {:keys [at notes walls]} offset]
  (if (and (empty? notes) (empty? walls))
    tracker
    (let [placed (fn [t to] (get-in t [:places frame (place-key to)]))
          tracker (reduce (fn [t {:keys [at sensed instead?]}]
                            (let [to (shifted offset at) new? (nil? (placed t to))]
                              (cond-> t
                                (or instead? new?) (learn-place frame to sensed)
                                new? (assoc-in [:extent frame :steps] 0))))
                          tracker (sort-by :at (vals notes)))
          tracker (reduce (fn [t {:keys [at action blocked?]}]
                            (let [to (shifted offset at)]
                              (cond-> t
                                (placed t to)
                                (assoc-in [:places frame (place-key to) :walls action] blocked?))))
                          tracker (sort-by (juxt :at :action) (vals walls)))]
      (in-frame tracker frame (shifted offset at)))))

;; ---------------------------------------------------------------- search

(defn- start-frame
  "Begin a new frame, with its origin here. Frames that never got established
  are given up: the agent lost its way before there was a map to speak of."
  [tracker origin sensed]
  (let [id (:next-frame tracker)
        kept (filter #(established? tracker {:places (count (get-in tracker [:places %]))
                                             :steps (get-in tracker [:extent % :steps])})
                     (keys (:frames tracker)))
        column (fc/start-thing (:column tracker))
        tracker (-> tracker
                    (update :frames #(assoc (select-keys % kept) id (fc/thing-cells column)))
                    (update :origins #(assoc (select-keys % kept) id (lc/phases (:column column))))
                    (update :places select-keys kept)
                    (update :extent #(assoc (select-keys % kept) id {:steps 0}))
                    (update :next-frame inc)
                    (assoc :column column))
        tracker (learn-place tracker id origin sensed)]
    (-> tracker
        (assoc-in [:frames id] (fc/thing-cells (:column tracker)))
        (in-frame id origin))))

(defn- search
  "Narrow down which known frame this is. `move` is nil if it is not known how
  the agent got here."
  [{:keys [column config] :as tracker} action move sensed learn?]
  (let [still? (= sensed (:sensed tracker))
        {:keys [for-known for-new positions tries at seen steps places]}
        (or (when move (:search tracker)) {:for-known 0.0 :for-new 0.0 :tries 1 :steps 0})
        ;; a map of its own, from here on
        positions (or (when positions (seq (advance tracker positions action move sensed)))
                      (let [here (when move (mapv (constantly 0.0) move))]
                        [(cond-> (position-at config nil here)
                           here (assoc :notes {(place-key here) {:at here :sensed sensed}}))]))
        {:keys [notes] :as position} (first positions)
        certain? (settled? tracker positions)
        hit (double (:hit config))
        blocked? (and move still? (moves? move))
        going? (and move (pos? (count (lc/location-cells (:column column)))))
        column (cond (and going? blocked?) column
                     going? (fc/move column move)
                     :else (fc/reset column))
        there (when (and going? (not blocked?)) (expected column))
        ;; A part of a frame that is not mapped yet contradicts nothing. That
        ;; excuse is only open to candidates that have fitted before.
        unmapped? (and there (empty? there) (pos? (double for-known)))
        there (when-not unmapped? there)
        fitted? (or (nil? there) (fits? tracker there sensed))
        by-chance (if there (chance tracker there) 1.0)
        column (if unmapped?
                 column
                 (fc/sense (if fitted? column (fc/reset column)) sensed {:learn? false}))
        strange? (and (not unmapped?) (zero? (count (lc/sensed-location-cells (:column column)))))
        ;; Going back and forth shows the same places again, which says
        ;; nothing new. Every new attempt is another chance to be fooled.
        at (cond (or (not going?) (not fitted?)) nil
                 blocked? at
                 :else (shifted (or at (mapv (constantly 0.0) move)) move))
        origin? (or (nil? at) (every? #(< (Math/abs (double %)) 1.0e-3) at))
        seen (if (nil? at) #{} seen)
        new? (not (or origin? (contains? seen (place-key at))))
        seen (if new? (conj seen (place-key at)) seen)
        tries (if fitted? tries (inc (long tries)))
        for-known (cond (not fitted?) 0.0
                        (and there new?) (+ (double for-known) (Math/log (/ hit by-chance)))
                        :else for-known)
        ;; a known frame would rarely lead to something it does not expect
        for-new (cond (not fitted?) (+ (double for-new) (Math/log (/ (- 1.0 by-chance) (- 1.0 hit))))
                      strange? (+ (double for-new) (Math/log (/ 1.0 (- 1.0 hit))))
                      :else for-new)
        sure (double (:sure config))
        tracker (assoc tracker :column column :frame nil :positions nil
                       :search {:for-known for-known :for-new for-new
                                :positions (when (:at position) positions)
                                :tries tries :at at :seen seen :places (count notes)
                                :steps (if (= places (count notes)) (inc (long steps)) 0)})]
    (if-let [[id found] (when (and (not unmapped?)
                                   (>= (double for-known) (+ sure (Math/log (double tries)))))
                          (when-let [id (recognized tracker)]
                            (when-let [found (place-of tracker id)] [id found])))]
      (cond-> (in-frame tracker id found)
        (and learn? certain?) (absorb position (mapv - found (:at position))))
      (if (and learn?
               (or (empty? (:frames tracker))
                   (and (>= (double for-new) sure) certain?
                        (established? tracker {:places (count notes) :steps steps}))))
        (absorb (start-frame tracker (mapv (constantly 0.0) move) sensed)
                position (mapv - (:at position)))
        tracker))))

;; ---------------------------------------------------------------- follow

(defn- follow
  "One step inside a known frame. What is noted on the way goes into the map.
  Without learning it is kept with the position instead, until the agent
  leaves the frame: it still knows what it just ran into."
  [{:keys [positions frame] :as tracker} action move sensed learn?]
  (let [after (advance tracker positions action move sensed)
        best (first after)
        certain? (settled? tracker after)]
    (cond
      (nil? best) (search tracker nil nil sensed learn?)
      certain? (cond-> (-> tracker
                           (assoc :column (:column best)
                                  :positions [(cond-> best learn? (assoc :notes {} :walls {}))])
                           (update-in [:extent frame :steps] inc))
                 learn? (absorb best (mapv (constantly 0.0) move)))
      :else (assoc tracker :column (:column best) :positions after))))

(defn- place
  "Find out where `action` led, and add to the map."
  [tracker action sensed learn?]
  (let [move (when (some? action) (displacement/displacement (:learner tracker) action))
        tracker (cond-> tracker
                  (and (some? action) (not (some #{action} (:actions tracker))))
                  (update :actions conj action)
                  (and learn? move (moves? move))
                  (-> (update :tried inc)
                      (update :unchanged + (if (= sensed (:sensed tracker)) 1 0))))]
    (-> (if (and (:frame tracker) move)
          (follow tracker action move sensed learn?)
          (search tracker action move sensed learn?))
        (assoc :sensed sensed))))

(defn observe
  "`action` led to `sensed`, the active minicolumns. Without an action it is
  not known how the agent got here, as at the start of an episode."
  ([tracker action sensed] (observe tracker action sensed true))
  ([{:keys [config learner] :as tracker} action sensed learn?]
   (when-let [bad (first (remove #(< -1 (long %) (long (:minicolumns config))) sensed))]
     (throw (ex-info "the frame tracker senses a minicolumn it does not have"
                     {:minicolumn bad :minicolumns (:minicolumns config)})))
   (let [sensed (vec sensed)
         learner' (if learn? (displacement/observe learner action sensed) learner)
         tracker (assoc tracker :learner learner')]
     (cond
       (not (displacement/sure? learner')) (assoc tracker :sensed sensed)
       ;; positions have no orientation yet: better no map than a wrong one
       (displacement/oriented? learner') (assoc (blank tracker) :sensed sensed)
       (= (:revision learner) (:revision learner')) (place tracker action sensed learn?)
       ;; any places were stored under other displacements: map them again
       :else (reduce (fn [t [a s]] (place t a s true))
                     (assoc (blank tracker) :sensed nil)
                     (displacement/record learner' (:replay config)))))))

(defn- here [tracker] (:at (first (:positions tracker))))

(defn imagine
  "What the agent would sense after `actions` from here, as minicolumns, one
  entry per action. nil where the map has nothing, or if it does not know where
  it is. Uses the map only, including where actions are known to be blocked."
  [{:keys [learner frame positions] :as tracker} actions]
  (if-not (located? tracker)
    (mapv (constantly nil) actions)
    (loop [at (here tracker) actions (seq actions) out []]
      (if-not actions
        out
        (let [action (first actions)
              move (when at (displacement/displacement learner action))
              at (when move
                   (if (known-wall? tracker (assoc (first positions) :at at) action) at (shifted at move)))]
          (recur at (next actions)
                 (conj out (when at (not-empty (expected (column-at tracker frame at)))))))))))

(defn- as-noted
  "The places of the current frame, with what was noted on the way."
  [{:keys [places frame positions]}]
  (let [{:keys [notes walls]} (first positions)
        noted (reduce-kv (fn [ps k {:keys [at sensed]}] (update ps k merge {:at at :sensed sensed}))
                         (get places frame) notes)]
    (reduce-kv (fn [ps [k action] {:keys [blocked?]}]
                 (cond-> ps (contains? ps k) (assoc-in [k :walls action] blocked?)))
               noted walls)))

(defn- belief
  "How likely the agent is at each mapped place it may be at."
  [positions places]
  (let [best (double (:lead (first positions)))
        weights (into {} (for [{:keys [at lead]} positions
                               :let [k (place-key at)]
                               :when (contains? places k)]
                           [k (Math/exp (- (double lead) best))]))
        total (reduce + 0.0 (vals weights))]
    (update-vals weights #(/ (double %) total))))

(defn chart
  "The map of the current frame as a graph: `:here` {key probability}, the
  places the agent may be at, and `:places` {key {:at position, :sensed
  minicolumns, :next {action key}}}. A blocked action leads back to the same
  place, and one that leads off the map to `:unmapped`. Actions that do not
  move are left out. nil if the agent does not know the frame, or is at none of
  its mapped places."
  [{:keys [learner frame actions positions] :as tracker}]
  (when-let [[places here] (when (and frame (seq positions))
                             (let [places (as-noted tracker) here (belief positions places)]
                               (when (seq here) [places here])))]
    (let [moves (for [a actions
                      :let [m (displacement/displacement learner a)]
                      :when (and m (moves? m))]
                  [a m])]
      {:here here
       :places (into {}
                     (map (fn [[k {:keys [at sensed walls]}]]
                            [k {:at at :sensed sensed
                                :next (into {}
                                            (map (fn [[a m]]
                                                   (let [to (place-key (shifted at m))]
                                                     [a (cond (get walls a) k
                                                              (contains? places to) to
                                                              :else :unmapped)])))
                                            moves)}]))
                     places)})))

(defn route
  "The shortest series of actions that leads to a place where `goal?` holds for
  what was sensed there, found on the map. nil if there is none, or if the
  agent does not know where it is. An empty route means it is there already."
  [tracker goal?]
  (when-let [{:keys [here places]} (when (located? tracker) (chart tracker))]
    (loop [front (mapv #(vector % []) (keys here)) seen (set (keys here))]
      (when (seq front)
        (or (some (fn [[k path]] (when (goal? (get-in places [k :sensed])) path)) front)
            (let [[front seen]
                  (reduce (fn [[out seen] [to path]]
                            (if (or (= :unmapped to) (seen to))
                              [out seen]
                              [(conj out [to path]) (conj seen to)]))
                          [[] seen]
                          (for [[k path] front
                                [action to] (get-in places [k :next])]
                            [to (conj path action)]))]
              (recur front seen)))))))
