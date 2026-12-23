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

  Where an action was blocked is part of the map. What was sensed before the
  effect of the actions was known is gone through once more when it is.

  `imagine` says what an action would lead to, without changing anything.

  Limit: a frame ends only where movement does not explain what is sensed, as
  after a jump. Two rooms joined by a door become one frame."
  (:require [holon.columns.column-pooler :as cp]
            [holon.columns.displacement :as displacement]
            [holon.columns.frame-column :as fc]
            [holon.columns.location-column :as lc]
            [holon.columns.temporal-memory :as tm]))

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
   :max-actions 64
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

(def ^:private wall-bits 8)

(defn- new-walls
  "Remembers at which places which action is blocked: a pair memory from
  location cells to a few minicolumns per action."
  [{:keys [modules cells-per-axis max-actions seed]}]
  (let [n (long modules) threshold (long (Math/ceil (* 0.8 (double n))))]
    (tm/pair-memory {:column-count (* (long wall-bits) (long max-actions)) :cells-per-column 4
                     :basal-input-size (* n (long cells-per-axis) (long cells-per-axis))
                     :initial-permanence 1.0 :activation-threshold threshold
                     :reduced-basal-threshold threshold :min-threshold threshold
                     :sample-size n :basal-predicted-segment-decrement 0.6 :seed seed})))

(defn- blank
  "Without any map."
  [tracker]
  (assoc tracker :column (new-column (:config tracker)) :walls (new-walls (:config tracker))
         :frames {} :extent {} :frame nil :search nil :positions nil))

(defn make-tracker
  "Options: see `defaults`; `:column` goes to `frame-column/make-frame-column`
  and `:displacement` to `displacement/make-learner`."
  ([] (make-tracker {}))
  ([opts]
   (let [config (merge defaults opts)]
     (blank {:config config
             :learner (displacement/make-learner (:displacement config))
             :action-numbers {} :next-frame 1 :sensed nil}))))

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

(defn- in-frame
  "Settle in a known frame, at the place found."
  [tracker id]
  (-> tracker
      (assoc :frame id :search nil :positions nil)
      (assoc-in [:column :things :active-cells] (get-in tracker [:frames id]))))

(defn- learn-place [tracker sensed]
  (update tracker :column fc/sense sensed {:learn? true}))

(defn- moves? [move] (boolean (some #(< 1.0e-6 (Math/abs (double %))) move)))

;; ---------------------------------------------------------------- positions

(defn- place-key [at] (mapv #(Math/round (* 100.0 (double %))) at))

(defn- shifted [at move] (mapv + at move))

(defn- chance
  "How often something would fit `expected` anyway, from what was sensed so
  far."
  ^double [tracker expected]
  (let [past (take-last 256 (get-in tracker [:learner :sensed]))
        n (count past)]
    (/ (+ 0.5 (count (filter #(fits? tracker expected %) past))) (+ 1.0 n))))

(defn- blocked-actions
  "Numbers of the actions known to be blocked at the place of `column`."
  [walls column]
  (->> (:predicted-cells (tm/compute-pair walls (long-array 0) (lc/location-cells (:column column))
                                          (long-array 0) false))
       (map #(quot (long %) (* 4 (long wall-bits))))
       frequencies
       (keep (fn [[action n]] (when (<= (long wall-bits) (long n)) action)))
       set))

(defn- set-wall
  "Remember, or forget, that `action` is blocked at the place of `column`."
  [walls column action blocked?]
  (let [known (blocked-actions walls column)
        ;; what is not among the active ones is forgotten
        actions ((if blocked? conj disj) known action)
        bits (mapcat #(range (* (long wall-bits) (long %)) (* (long wall-bits) (inc (long %))))
                     (sort actions))]
    (tm/compute-pair walls (long-array bits) (lc/location-cells (:column column)) (long-array 0)
                     (lc/learning-location-cells (:column column)) nil true)))

(defn- known-wall?
  [tracker {:keys [column at walls]} action]
  (let [noted (get walls [(place-key at) action])]
    (if noted
      (:blocked? noted)
      (boolean (and column (contains? (blocked-actions (:walls tracker) column) action))))))

(defn- note-wall [{:keys [at] :as position} action blocked?]
  (assoc-in position [:walls [(place-key at) action]] {:at at :action action :blocked? blocked?}))

(defn- next-positions
  "Where the agent may be after `move`, given that it may have been at
  `position`, with how much what is sensed speaks for each: `:odds` against
  being somewhere else, and `:lead` against other positions since there are
  any. Without a `:column` there are only the notes."
  [tracker {:keys [column at fitted shown notes] :as position} action move sensed]
  (let [hit (double (get-in tracker [:config :hit]))
        ahead (when column (fc/move column move))
        to (shifted at move)
        k (place-key to)
        noted (get-in notes [k :sensed])
        there (or noted (when ahead (expected ahead)))
        still? (and (moves? move) (= sensed (:sensed tracker)))
        wall? (and (moves? move) (known-wall? tracker position action))
        moved (cond-> (assoc position :column ahead :at to)
                wall? (merge (select-keys (note-wall position action false) [:walls])))]
    (cond
      (and still? wall?) [position]

      (fits? tracker there sensed)
      (let [evidence (Math/log (/ hit (chance tracker there)))]
        [(cond-> (if noted
                   moved
                   (update moved :column
                           #(update % :column lc/sense sensed false
                                    (get-in tracker [:frames (:frame tracker)]))))
           ;; A place that was just visited is no proof that the agent is where
           ;; it thinks, since it may have thought so because of that place. It
           ;; still speaks against other positions, once.
           (not (some #{k} fitted)) (update :odds + evidence)
           (not (contains? shown k)) (-> (update :lead + evidence)
                                         (update :shown (fnil conj #{}) k)))])

      still?
      (cond-> [(note-wall position action true)]
        (empty? there) (conj (assoc-in moved [:notes k] {:at to :sensed sensed})))

      (empty? there) [(assoc-in moved [:notes k] {:at to :sensed sensed})]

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
      (if (next kept)
        ;; where the doubt begins shows nothing
        (mapv (fn [p] (update p :shown #(or % #{(place-key (:at p))}))) kept)
        (mapv #(assoc % :lead 0.0 :shown nil) kept)))))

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
  (boolean (and (:frame tracker) (or (nil? (:positions tracker))
                                    (settled? tracker (:positions tracker))))))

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

(defn- absorb
  "Add what was noted on the way to the frame the agent now knows it is in."
  [tracker {:keys [at notes walls]} sensed]
  (if (and (empty? notes) (empty? walls))
    tracker
    (let [[tracker here]
          (reduce (fn [[t here] {to :at seen :sensed instead? :instead?}]
                    (let [t (update t :column fc/move (mapv - to here))]
                      [(cond
                         instead? (learn-place t seen)
                         (empty? (expected (:column t)))
                         (-> (learn-place t seen)
                             (update-in [:extent (:frame t)]
                                        (fn [{:keys [places]}] {:places (inc (long (or places 0))) :steps 0})))
                         :else t)
                       to]))
                  [tracker at] (sort-by :at (vals notes)))
          [tracker here]
          (reduce (fn [[t here] {to :at :keys [action blocked?]}]
                    (let [t (update t :column fc/move (mapv - to here))]
                      [(assoc t :walls (set-wall (:walls t) (:column t) action blocked?)) to]))
                  [tracker here] (sort-by (juxt :at :action) (vals walls)))]
      (update tracker :column
              #(update (fc/move % (mapv - at here)) :column lc/sense sensed false
                       (get-in tracker [:frames (:frame tracker)]))))))

;; ---------------------------------------------------------------- search

(defn- start-frame
  "Begin a new frame here. Frames that never got established are given up:
  the agent lost its way before there was a map to speak of."
  [tracker sensed]
  (let [id (:next-frame tracker)
        kept (filter #(established? tracker (get-in tracker [:extent %])) (keys (:frames tracker)))
        tracker (-> tracker
                    (update :frames select-keys kept)
                    (update :extent #(assoc (select-keys % kept) id {:places 1 :steps 0}))
                    (update :column fc/start-thing)
                    (learn-place sensed))]
    (-> tracker
        (assoc-in [:frames id] (fc/thing-cells (:column tracker)))
        (update :next-frame inc)
        (in-frame id))))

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
    (if-let [id (when (and (not unmapped?)
                           (>= (double for-known) (+ sure (Math/log (double tries)))))
                  (recognized tracker))]
      (cond-> (in-frame tracker id) (and learn? certain?) (absorb position sensed))
      (if (and learn?
               (or (empty? (:frames tracker))
                   (and (>= (double for-new) sure) certain?
                        (established? tracker {:places (count notes) :steps steps}))))
        (absorb (start-frame tracker sensed) position sensed)
        tracker))))

;; ---------------------------------------------------------------- follow

(defn- follow
  "One step inside a known frame."
  [{:keys [column positions config] :as tracker} action move sensed learn?]
  (let [positions (or positions [(position-at config column (mapv (constantly 0.0) move))])
        after (advance tracker positions action move sensed)
        best (first after)
        certain? (settled? tracker after)]
    (cond
      (nil? best) (search tracker nil nil sensed learn?)
      certain? (cond-> (-> tracker
                           (assoc :column (:column best)
                                  :positions [(assoc best :notes {} :walls {})])
                           (update-in [:extent (:frame tracker) :steps] (fnil inc 0)))
                 learn? (absorb best sensed)
                 ;; adding places can shift the column onto what was learned
                 true (as-> t (assoc-in t [:positions 0 :column] (:column t))))
      :else (assoc tracker :column (:column best) :positions after))))

(defn- place
  "Find out where `action` led, and add to the map."
  [tracker action sensed learn?]
  (let [move (when (some? action) (displacement/displacement (:learner tracker) action))
        tracker (cond-> tracker
                  (and (some? action) (not (get-in tracker [:action-numbers action])))
                  (assoc-in [:action-numbers action] (count (:action-numbers tracker))))
        number (get-in tracker [:action-numbers action])]
    (when (and number (<= (long (get-in tracker [:config :max-actions])) (long number)))
      (throw (ex-info "more actions than the frame tracker has room for"
                      {:max-actions (get-in tracker [:config :max-actions])})))
    (-> (if (and (:frame tracker) move)
          (follow tracker number move sensed learn?)
          (search tracker number move sensed learn?))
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
       (= (:revision learner) (:revision learner')) (place tracker action sensed learn?)
       ;; any places were stored under other displacements: map them again
       :else (reduce (fn [t [a s]] (place t a s true))
                     (assoc (blank tracker) :sensed nil)
                     (displacement/record learner' (:replay config)))))))

(defn- imagined-move
  "Move, and sense what is expected there. As with real sensations, that keeps
  the position from drifting over a long way."
  [tracker column move]
  (let [ahead (fc/move column move) there (expected ahead)]
    [(if (seq there)
       (update ahead :column lc/sense there false (get-in tracker [:frames (:frame tracker)]))
       ahead)
     there]))

(defn- blocked? [{:keys [walls action-numbers]} column action]
  (contains? (blocked-actions walls column) (action-numbers action)))

(defn imagine
  "What the agent would sense after `actions` from here, as minicolumns, one
  entry per action. nil where the map has nothing, or if it does not know where
  it is. Uses the map only, including where actions are known to be blocked."
  [{:keys [column learner] :as tracker} actions]
  (if-not (located? tracker)
    (mapv (constantly nil) actions)
    (loop [column column here (expected column) actions (seq actions) out []]
      (if-not actions
        out
        (let [action (first actions)
              move (when column (displacement/displacement learner action))
              [column here] (cond (nil? move) nil
                                  (blocked? tracker column action) [column here]
                                  :else (imagined-move tracker column move))]
          (recur column here (next actions) (conj out (not-empty here))))))))

(defn- place-cells
  "What identifies a place, however the agent got there."
  [column]
  (vec (lc/sensed-location-cells (:column column))))

(defn route
  "The shortest series of actions that leads to a place where `goal?` holds for
  what the map expects to be sensed, found by imagining. Goes through mapped
  places only. nil if there is none, or if the agent does not know where it is.
  An empty route means it is there already."
  [{:keys [column learner action-numbers] :as tracker} goal?]
  (when (located? tracker)
    (let [moves (for [[a _] (sort-by val action-numbers)
                      :let [m (displacement/displacement learner a)]
                      :when (and m (moves? m))]
                  [a m])]
      (if (goal? (expected column))
        []
        (loop [front [[column []]] seen #{}]
          (when (seq front)
            (let [[found next-front seen]
                  (reduce
                   (fn [[_ out seen :as acc] [column path action move]]
                     (if (blocked? tracker column action)
                       acc
                       (let [[ahead there] (imagined-move tracker column move)
                             k (place-cells ahead) path (conj path action)]
                         (cond
                           (or (empty? there) (seen k)) acc
                           (goal? there) (reduced [path])
                           :else [nil (conj out [ahead path]) (conj seen k)]))))
                   [nil [] seen]
                   (for [place front [action move] moves] (conj place action move)))]
              (or found (recur next-front seen)))))))))
