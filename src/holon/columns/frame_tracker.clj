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

  When lost it recalls every place it knows that looks like this one, all at
  once, and follows them as candidates. What comes next refutes most of them.
  One is accepted once it has predicted enough that chance would not have.
  Meanwhile the agent keeps a small map of its own of what it passes. If
  nothing fits for long enough, this is a new frame. Either way the small map
  is added to it, so what was seen while searching is not lost. If the agent
  is put somewhere else before that, the small map is kept as an unfinished
  frame, as long as it is among the most telling ones. It becomes part of
  another once they are found to show the same places.

  A position is a pose: where the agent is, and its orientation as the last
  element (see `displacement`). What is sensed depends on both. As with cells
  that respond to a place only while facing one way, each orientation has grid
  cells of its own in a frame.

  Two maps that turn out to show the same places are merged.

  Some ways fit no map: stairs, a passage to another building, a call from one
  file to another. What an action does there is not the move it is elsewhere.
  Such a way is kept as a link from a place and an action to another place, in
  this frame or in another. Frames and links make up an outer map, on which a
  frame is a place and a link a move, and which stays the same while the inner
  frame changes. The agent notices one in two ways: it seems to discover new
  places, but they are ones it knows; or it got lost, and then finds itself
  somewhere that the last steps from where it was do not lead to. Positions,
  `imagine`, `chart` and `route` go across links.

  Every place in the map has a place cell. It holds the exact position in the
  frame, what was sensed there, and which actions were blocked. Without the
  exact position, rounding to grid cells adds up along a path, and a place
  reached by another path is taken for a new one.

  Where an action was blocked is part of the map. What was sensed before the
  effect of the actions was known is gone through once more when it is.

  Time is a dimension of every frame. It goes on by itself, and no path leads
  back in it, so it is not used to recognize a place: that is known at any
  time. But every place holds when it was seen last, and how long what is
  there tends to last is learned, for each place, from coming back to it. So
  finding something else at a place that often changes, or was not seen for
  long, hardly speaks against being there, and where nothing ever changes it
  does. See `lasts`.

  `imagine` says what an action would lead to, without changing anything.

  A frame may hold others that no action leads into: a house is one map, and
  has rooms. Those are parts of the map with few ways between them (see
  `parts`). The map stays whole, and a place is in the room and in the house
  at once. `whereabouts` names all frames the agent is in."
  (:require [holon.columns.displacement :as displacement]
            [holon.columns.frame-column :as fc]
            [holon.columns.likeness :as likeness]
            [holon.columns.evidence :as evidence]
            [holon.columns.location-column :as lc]
            [holon.columns.parts :as parts]))

(def defaults
  {:minicolumns 150  ; how many there are to sense
   :modules 20 :cells-per-axis 10
   :scale 4.0        ; period of the grid, in steps of average length
   :fit 0.8          ; share of what the sensation tells that was expected
   :hit 0.97         ; how often a place in a map looks as expected
   :sure 4.6         ; log odds that settle where the agent is, 100 to 1
   :likely 0.0       ; and that do when it cannot find out any more, even
   :recent 20        ; steps before a place counts as evidence again
   :positions 8      ; most positions kept in mind at once
   :candidates 256   ; and most of those recalled while lost
   :new-after 20     ; places that make a frame, if there are as many
   :trail 24         ; steps remembered to find where a link began
   :unfinished 16    ; maps kept that may turn out to be part of others
   :replay 512       ; steps gone through again once actions are understood
   :seed 42})

(defn- new-column
  "`size` is how many minicolumns the sparsest sensation activates. A place is
  recalled by most of what was sensed there, however little that is."
  [{:keys [minicolumns modules cells-per-axis scale seed column]} size]
  (fc/make-frame-column
   (merge {:location {:modules (mapv #(cond-> %
                                        size (merge (lc/recalled-by size)))
                                     (lc/grid-configs {:modules modules :cells-per-axis cells-per-axis
                                                       :scale scale}))
                       ;; What is no longer found at a place is forgotten there.
                       ;; That needs no better match than expecting it does.
                       :feature-params {:column-count minicolumns
                                        :min-threshold (long (Math/ceil (* 0.8 (double modules))))
                                        :basal-predicted-segment-decrement 0.6}}
           :seed seed}
          column)))

(defn- blank
  "Without any map."
  [{:keys [config learner] :as tracker}]
  (assoc tracker :column (new-column config (some->> (seq (:sensed learner)) (map count) (filter pos?) seq (reduce min)))
         :frames {} :origins {} :places {} :extent {} :frame nil :search nil :positions nil
         :links {} :things {} :trail [] :found-by {} :branch nil :taken-off #{} :outer () :moves {} :times {}))

(defn make-tracker
  "Options: see `defaults`; `:column` goes to `frame-column/make-frame-column`
  and `:displacement` to `displacement/make-learner`."
  ([] (make-tracker {}))
  ([opts]
   (let [config (merge defaults opts)]
     (blank {:config config
             :learner (displacement/make-learner (:displacement config))
             :actions [] :tried {} :unchanged {} :next-frame 1 :sensed nil :now 0}))))

(defn- fits?
  "Whether `sensed` is what was `expected`: neither has much that the other
  lacks. Something that is missing tells as much as something that is new."
  [{:keys [telling config]} expected sensed]
  (or (= expected sensed)
      (and (seq expected) (seq sensed)
           (<= (double (:fit config))
               (min (likeness/share telling expected sensed)
                    (likeness/share telling sensed expected))))))

(defn- place-key [at] (conj (mapv #(Math/round (* 100.0 (double %))) (pop at)) (peek at)))

(defn- quorum
  "Grid modules that must agree on a place."
  ^double [tracker] (* 0.8 (long (get-in tracker [:config :modules]))))

;; ---------------------------------------------------------------- the map

(defn- column-at
  "The column at a pose in a known frame."
  [{:keys [column frames origins]} id at]
  (-> column
      (update :column lc/at-phases (get-in origins [id (peek at)]) (pop at))
      (assoc-in [:things :active-cells] (get frames id))))

(defn- predicted
  "What the column expects at a pose of a known frame, or nil."
  [tracker id at]
  ;; the column may still expect what was taken off the map. What it expects at
  ;; other places that are not on it does count: it speaks against being there
  (when-not (and (contains? (:taken-off tracker) [id (place-key at)])
                 (not (contains? (get-in tracker [:places id]) (place-key at))))
    (not-empty (lc/expected-features (:column (column-at tracker id at))))))

(declare moves-in)

;; A place may be connected to a frame in which some actions lead round while
;; the agent stays where it is: a door that is opened and closed from there.
;; `:inner` of the place names it, as `:thing`, with what is seen from here at
;; each of its places, `:looks`, and what is blocked then, `:blocks`. Several
;; places may be connected to one, each seeing it its own way: `:from` is how
;; they lie to it. `:things` has where each of them stands now, and it stays
;; there while the agent is elsewhere.

(defn- standing
  "Where the frame at a place stands, as seen from there. `turned` has those
  that are taken to have moved."
  [{:keys [things learner]} {:keys [thing from]} turned]
  (mod (+ (long (or (get turned thing) (get-in things [thing :now]) 0)) (long from))
       (long (get-in learner [:inside :headings] 1))))

(defn- supposed
  "What is expected at a pose, given which connected frames have moved: by the
  column, or by the place cell if `recalled?`, which holds what was seen last."
  [tracker turned id at & [recalled?]]
  (let [inner (get-in tracker [:places id (place-key at) :inner])]
    (or (when inner (get-in inner [:looks (standing tracker inner turned)]))
        (if recalled? (get-in tracker [:places id (place-key at) :sensed]) (predicted tracker id at)))))

(defn- turns-inside
  "How far `action` leads round in a frame connected to the place."
  ^long [learner action] (long (get-in learner [:inside :turns action] 0)))

(defn- stand
  "The connected frame `thing` stands at `now`. What is seen and blocked at the
  places connected to it is as it was when it stood there before. What was
  never tried since then is not known to be blocked."
  [{:keys [places] :as tracker} thing now]
  (if (= now (get-in tracker [:things thing :now]))
    tracker
    (reduce (fn [t [id k {:keys [inner walls bumps]}]]
              (let [before (standing tracker inner nil) after (standing tracker inner {thing now})]
                (update-in t [:places id k]
                           (fn [place]
                             (let [place (-> place (assoc-in [:inner :blocks before] walls) (assoc-in [:inner :bumps before] bumps))]
                               (assoc place
                                      :sensed (get-in inner [:looks after] (:sensed place))
                                      :walls (get-in place [:inner :blocks after] {})
                                      :bumps (get-in place [:inner :bumps after] {})))))))
            (assoc-in tracker [:things thing :now] now)
            (for [[id ps] places [k {:keys [inner] :as place}] ps :when (= thing (:thing inner))] [id k place]))))

(defn- lasts
  "How likely a place still looks as it did when it was seen last, at `now`.
  Changes come at a rate. It is taken to be that of all places together, until
  the place itself was seen to change more or less often than that."
  ^double [{:keys [changes]} {:keys [when changed watched]} now]
  (if (nil? when)
    1.0
    (let [[all steps] (or changes [0 0])
          usual (/ (+ 0.5 (double all)) (+ 1000.0 (double steps)))
          rate (/ (+ 1.0 (double (or changed 0))) (+ (/ 1.0 usual) (double (or watched 0))))]
      (Math/exp (- (* rate (Math/max 0.0 (- (double now) (double when)))))))))

(defn- witness
  "A place of a frame was seen at time `t`, and had changed since, or not."
  [tracker id k t changed?]
  (let [{before :when} (get-in tracker [:places id k])
        passed (if before (max 0 (- (long t) (long before))) 0)]
    (cond-> tracker
      before (update-in [:places id k] #(cond-> (assoc % :when (max (long t) (long before)))
                                          true (update :watched (fnil + 0) passed)
                                          changed? (update :changed (fnil inc 0))))
      before (update :changes (fn [[n steps]] [(+ (long (or n 0)) (if changed? 1 0)) (+ (long (or steps 0)) passed)])))))

(defn- learn-place
  "Store what is sensed at `at` in frame `id`, at time `t`."
  [tracker id at sensed t]
  (let [column (fc/sense (column-at tracker id at) sensed {:learn? true})]
    (-> tracker
        (assoc :column column)
        (update-in [:places id (place-key at)] merge
                   {:at at :sensed sensed :when t
                    :cells (vec (lc/learning-location-cells (:column column)))}))))

(defn- recall
  "Every place that is known to look like this, as [frame place]. The column
  activates the grid cells of all of them at once, and a place cell answers if
  enough of its own are among them."
  [{:keys [column places] :as tracker} sensed]
  (let [column (fc/sense (fc/reset column) sensed {:learn? false})
        active (set (lc/sensed-location-cells (:column column)))
        needed (quorum tracker)]
    (for [[id in-frame] (sort-by key places)
          [_ {:keys [cells] :as place}] (sort-by key in-frame)
          :when (and (<= needed (count (filter active cells)))
                     (fits? tracker (:sensed place) sensed))]
      [id place])))

(defn- recall-turned
  "The places that would look like this if the frame connected to them stood
  somewhere else, as [frame place turned]."
  [{:keys [places learner] :as tracker} sensed]
  (for [[id in-frame] (sort-by key places)
        [_ {:keys [inner] :as place}] (sort-by key in-frame)
        :when inner
        [h look] (sort-by key (:looks inner))
        :when (and (not= h (standing tracker inner nil)) (fits? tracker look sensed) (not (fits? tracker (:sensed place) sensed)))]
    [id place {(:thing inner) (mod (- (long h) (long (:from inner))) (long (get-in learner [:inside :headings] 1)))}]))

;; ---------------------------------------------------------------- positions

(defn- chance
  "How often something would fit `expected` anyway, from what was sensed so
  far."
  ^double [{:keys [common] :as tracker} expected]
  (let [n (reduce + 0 (vals common))
        k (reduce-kv (fn [k look c] (if (fits? tracker expected look) (+ (long k) (long c)) k)) 0 common)]
    (/ (+ 0.5 (double k)) (+ 1.0 (double n)))))

(defn- position-at
  "The agent may be at `at` in `frame`, or only in its own notes if that is nil."
  [frame at odds]
  {:frame frame :at at :odds (double odds) :lead 0.0 :fitted [(place-key at)] :notes {} :walls {}})

(defn- moves-in
  "What actions do in frame `id`, or while it is not known in which one."
  [{:keys [moves everywhere learner]} id]
  (or (get moves id) everywhere learner))

(defn- comparable?
  "Whether actions do the same in two frames, so that one may be the other."
  [tracker a b]
  (or (= a b) (displacement/alike? (moves-in tracker a) (moves-in tracker b))))

(defn- in-moves
  "`:learner` is always that of the current frame `id`, nil if there is none."
  [tracker id]
  (assoc tracker :frame id :learner (moves-in tracker id)))

(defn- link-id
  "The key of the link of `action` at a place. Where a frame is connected to
  the place, a link begins at the place where that stands, `turned` as in
  `standing`: a way through a door is there while it is open."
  ([tracker frame k action] (link-id tracker frame k action nil))
  ([{:keys [places] :as tracker} frame k action turned]
   (if-let [inner (get-in places [frame k :inner])]
     [frame k action (standing tracker inner turned)]
     [frame k action])))

(defn- connected
  "The link with that key, as {:to [frame pose], :evidence}, however often it
  held."
  [{:keys [links places]} id]
  (when-let [{:keys [to] :as known} (get links id)]
    (when (contains? places (first to)) known)))

(defn- link-of
  "Where the link with that key leads, as [frame pose], if it is likelier than
  not that it leads there."
  [tracker id]
  (when-let [{:keys [to evidence]} (connected tracker id)]
    (when (< 0.5 (evidence/likely evidence)) to)))

(defn- link
  "The same for `action` at a place, as things stand."
  [tracker frame k action]
  (link-of tracker (link-id tracker frame k action)))

(defn- stood
  "Where the frame connected to the place `k` stands for an agent at
  `position`, or nil if there is none."
  [{:keys [places] :as tracker} {:keys [frame turned]} k]
  (when-let [inner (when frame (get-in places [frame k :inner]))] (standing tracker inner turned)))

(defn- known-wall?
  "Whether `action` is blocked at `position`, as the frame connected there
  stands for it."
  [{:keys [places] :as tracker} {:keys [frame at walls] :as position} action]
  (let [k (place-key at) h (stood tracker position k) noted (get walls [k action h])]
    (boolean (cond
               noted (:blocked? noted)
               (and h (not= h (standing tracker (get-in places [frame k :inner]) nil))) (get-in places [frame k :inner :blocks h action])
               :else (get-in places [frame k :walls action])))))

(defn- note-wall
  "What is blocked may depend on where a connected frame stood by then, so that
  is noted as well."
  [tracker {:keys [at] :as position} action blocked?]
  (let [k (place-key at) h (stood tracker position k)]
    (assoc-in position [:walls [k action h]] {:at at :action action :blocked? blocked? :stood h})))

(defn- map-wall
  "Put on the map that `action` was `blocked?` at a place, or was not. Tallies
  how often a wall on the map turned out wrong when it was met again."
  [{:keys [walls-met] :as tracker} frame k action blocked? & [stood]]
  (let [inner (get-in tracker [:places frame k :inner])]
   (if (and stood inner (not= stood (standing tracker inner nil)))
    (-> tracker
        (assoc-in [:places frame k :inner :blocks stood action] blocked?)
        (update-in [:places frame k :inner :bumps stood action] (fn [n] (if blocked? (inc (long (or n 0))) 0))))
  (let [known? (get-in tracker [:places frame k :walls action])
        tracker (update-in tracker [:places frame k]
                           #(-> %
                                (assoc-in [:walls action] blocked?)
                                (update-in [:bumps action] (fn [n] (if blocked? (inc (long (or n 0))) 0)))))]
    (if known?
      (assoc tracker :walls-met [(inc (long (nth walls-met 0 0))) (+ (long (nth walls-met 1 0)) (if blocked? 0 1))])
      tracker)))))

(defn- doubt
  "How likely a wall that was met `bumps` times is not there. The agent may
  have been wrong about where it was, and things change. How often that is so
  is learned."
  ^double [{:keys [walls-met]} bumps]
  (let [[met wrong] (or walls-met [0 0])]
    (Math/pow (/ (+ 1.0 (double wrong)) (+ 2.0 (double met))) (double (or bumps 1)))))

(defn- note-place [position at sensed & [instead?]]
  (assoc-in position [:notes (place-key at)] {:at at :sensed sensed :instead? (boolean instead?) :when (:now position)}))

(defn- blocked-rate
  "How often this action changes nothing."
  ^double [{:keys [tried unchanged]} action]
  (/ (+ 1.0 (double (get unchanged action 0))) (+ 2.0 (double (get tried action 0)))))

(defn- news
  "Log probability that a frame still has places that are not on its map, by
  how long nothing new was found there. Once off the map all is new."
  ^double [{:keys [extent places]} {:keys [frame at]}]
  (if (contains? (get places frame) (place-key at))
    (- (Math/log (+ 2.0 (double (get-in extent [frame :steps] 0)))))
    0.0))

(defn- positions-by
  "Where the agent may be after `action`, given that it may have been at
  `position`. `expect` says what the map has at a pose of a frame. Two counts
  say how much what is sensed speaks for each: `:odds` against being somewhere
  else altogether, and `:lead` against the other positions. Both are log
  likelihoods relative to how common the sensation is, so finding something at
  a place not known yet counts nothing either way. `across` is the link taken,
  or nil for what the action does elsewhere."
  [tracker expect {:keys [frame at fitted] :as position} action sensed across]
  (let [learner (moves-in tracker frame)
        stay position
        position (assoc position :now (:now tracker))
        hit (double (get-in tracker [:config :hit]))
        [frame to] (or across [frame (displacement/after learner at action)])
        ;; notes and walls are about the frame that is left
        {:keys [notes] :as position} (cond-> position
                                       (and across (or (nil? frame) (not= frame (:frame position)))) (assoc :notes {} :walls {} :fitted []))
        k (place-key to)
        noted (get-in notes [k :sensed])
        there (or noted (when frame (expect frame to)))
        ;; what is there may have changed since it was seen
        same (cond noted (lasts tracker (get notes k) (:now tracker))
                   :else (lasts tracker (get-in tracker [:places frame k]) (:now tracker)))
        as-expected (fn [by-chance] (+ (* same hit) (* (- 1.0 same) (double by-chance))))
        leads-away? (or (some? across) (not= k (place-key at)))
        still? (and leads-away? (= sensed (:sensed tracker)))
        wall? (and leads-away? (not across) (known-wall? tracker position action))
        miss (Math/log (- 1.0 hit))
        moved (cond-> position
                (and still? (not wall?)) (update :lead + (Math/log (- 1.0 (blocked-rate tracker action))))
                ;; it went where the map has a wall
                wall? (-> (as-> p (note-wall tracker p action false))
                          (update :odds + miss)
                          (update :lead + miss))
                true (assoc :at to :frame frame))
        stayed (when still?
                 (cond-> (-> (note-wall tracker (assoc stay :now (:now tracker)) action true)
                             (update :lead - (Math/log (chance tracker sensed))))
                   (not wall?) (update :lead + (Math/log (blocked-rate tracker action)))))]
    (cond
      ;; a wall may have been learned by mistake, between places that look alike
      (and still? wall? (not (and (seq there) (fits? tracker there sensed)))) [stayed]

      (fits? tracker there sensed)
      (let [by-chance (chance tracker there) evidence (Math/log (/ (double (as-expected by-chance)) by-chance))]
        (cond-> [(cond-> (update moved :lead + evidence)
                   ;; A place that was just visited is no proof that the agent
                   ;; is where it thinks: it may think so because of that place.
                   ;; Nor does finding its own notes again speak for a frame:
                   ;; they would be the same in any other.
                   (and (not (some #{k} fitted)) (not (and frame noted)))
                   (update :odds + evidence))]
          still? (conj stayed)))

      (empty? there)
      (cond-> [(note-place moved to sensed)] still? (conj stayed))

      still? [stayed]

      :else (let [by-chance (chance tracker there)
                  evidence (Math/log (/ (- 1.0 (double (as-expected by-chance))) (- 1.0 by-chance)))]
              [(-> moved
                   (update :odds + evidence)
                   (update :lead + evidence)
                   (note-place to sensed true))]))))

(defn- likely
  "Best first, without positions that are clearly worse than the best, or than
  being somewhere else altogether, which has odds of zero. Confidence is
  limited to `most`, so that a jump is noticed however long all went well."
  [{:keys [config] :as tracker} positions most limit]
  (when (seq positions)
    (let [best (double (reduce max (map :lead positions)))
          excess (max 0.0 (- (double (reduce max (map :odds positions))) (double most)))
          where (fn [{:keys [frame at]}] [frame (place-key at)])
          kept (->> positions
                    (map #(update % :odds - excess))
                    (remove #(or (neg? (double (:odds %))) (< (double (:lead %)) (- best (double (:sure config))))))
                    (sort-by (fn [p] [(- (double (:lead p))) (or (:frame p) 0) (place-key (:at p))]))
                    (reduce (fn [[seen out] p]
                              (let [k (where p)]
                                (if (seen k) [seen out] [(conj seen k) (conj out p)])))
                            [#{} []])
                    second
                    (take limit)
                    (mapv (fn [p] (update p :fitted #(vec (take-last (:recent config)
                                                                     (conj % (place-key (:at p)))))))))]
      (if (next kept) kept (mapv #(assoc % :lead 0.0) kept)))))

(defn- settled?
  "Whether the first of `positions` is the only one, and beyond doubt."
  [{:keys [config]} [best rival]]
  (boolean (and best (nil? rival)
                (<= (- (double (:sure config)) 1.0e-6) (double (:odds best))))))

(defn located?
  "Whether the agent knows its frame and its place there."
  [tracker]
  (boolean (and (:frame tracker) (settled? tracker (:positions tracker)))))

(defn- undoing
  "How often `action` went back over a connection, of the times it led anywhere
  from where that leads to, as [held all]. A link is one connection that can be
  used in both directions, so what undoes it is learned with it. `known` are
  links, all of them if it is not given: what holds for connections in general
  is what to expect of a new one."
  ([{:keys [links]} action] (undoing nil action (vals links)))
  ([_ action known]
   (reduce (fn [[held all] {:keys [undone]}]
             (let [[h a] (get undone action [0.0 0.0])] [(+ (double held) (double h)) (+ (double all) (double a))]))
           [0.0 0.0] known)))

(defn- connection
  "The key of the link by which the agent came into `frame` from the place
  [id at]."
  [{:keys [links actions learner]} frame [id at]]
  (when id
    (let [k (place-key at) n (long (get-in learner [:inside :headings] 1))]
      (first (filter #(= frame (first (:to (get links %))))
                     (for [a actions h (cons nil (range n))] (cond-> [id k a] h (conj h))))))))

(defn- returns?
  "Whether `action` leads out of a frame, to the place it was entered from. It
  has to be beyond doubt that it usually does, 3 times in 4, and not just
  seldom, 1 in 4: a place may look like the one outside by chance."
  [{:keys [learner config] :as tracker} action]
  (and (displacement/way? learner action)
       (let [[held all] (undoing tracker action)]
         (<= (double (:sure config)) (* (Math/log 3.0) (- (* 2.0 (double held)) (double all)))))))

(defn- leads-to
  "Where `action` may lead from `position`, each as {:to [frame pose], :p how
  likely, :outer the places around it}. Every action leads to a place on the
  grid of some frame: by a link, back to a place the agent came in from, by
  what the action does in this frame, or to the origin of a frame that is not
  known, which has nil for its id. How likely each is was learned: whether it
  leads anywhere, which is certain if what is sensed `changed?`, and if so,
  where."
  [{:keys [links learner places] :as tracker} {:keys [frame at] :as position} action changed?]
  (let [outer (filter (fn [[id at]] (contains? (get places id) (place-key at))) (get position :outer (:outer tracker)))
        way? (or (= action (:led-away tracker)) (displacement/way? (moves-in tracker frame) action))
        ;; a frame that has no name yet cannot be gone back to
        inside (if frame (doall (take 32 (cons [frame at] outer))) outer)
        share (fn [n all] (/ (+ 1.0 (double (or n 0))) (+ 2.0 (double (or all 0)))))
        ;; one that mostly fails is known as well, and says that
        {linked :to by-now :evidence} (when frame (connected tracker (link-id tracker frame (place-key at) action (:turned position))))
        p-link (if linked (evidence/likely by-now) 0.0)
        left (- 1.0 p-link)
        gone (if changed? 1.0 (- 1.0 (blocked-rate tracker action)))
        back (when way? (seq outer))
        far (reduce + (map #(Math/pow 0.5 (double %)) (range (count outer))))
        p-back (if back (let [[n all] (undoing nil action (keep links [(when frame (connection tracker frame (first outer)))]))
                           [held tries] (undoing tracker action)]
                       (/ (+ (double n) (* 2.0 (double (share held tries)))) (+ 2.0 (double all)))) 0.0)]
    (concat
     (when linked [{:to linked :p p-link :outer (if way? inside outer) :across? true}])
     ;; usually to the innermost one
     (map-indexed (fn [i to] {:to to :p (* left gone p-back (/ (Math/pow 0.5 (double i)) far)) :outer (drop (inc (long i)) outer) :across? true}) back)
     (when-not (and way? changed?)
       [{:p (if way? (* left (- 1.0 gone)) left) :outer outer}])
     (when way?
       [{:to [nil (displacement/origin learner)] :p (* left gone (- 1.0 p-back)) :outer inside :across? true}]))))

(defn- stand-as
  "The agent is sure of its position. So the frames connected to places stand
  as they do for it. That is where it is in them, and nothing to be learned."
  [{:keys [things] :as tracker} {:keys [turned]}]
  (reduce-kv (fn [t thing now] (if (contains? things thing) (stand t thing now) t)) tracker (or turned {})))

(defn- standings
  "How the frame connected to the place `to` may stand after `action`, each as
  {:turned, :p}: where it was left, or led on from there if the action does
  that, or somewhere else, as something may have moved it unseen. How often
  that is so was learned. Only what is known to look different can be told. If
  no frame is known there, and the action changed what is sensed though it does
  not lead away, there is one."
  [{:keys [unseen learner] :as tracker} {:keys [at turned]} [id to] action changed?]
  (let [{:keys [thing from looks] :as inner} (get-in tracker [:places id (place-key to) :inner])
        here? (= (place-key at) (place-key to)) by (if here? (turns-inside learner action) 0)]
    (cond
      inner (let [n (long (get-in learner [:inside :headings] 1)) now (mod (+ (standing tracker inner turned) by) n)
                  [met moved] (or unseen [0 0]) p (/ (+ 1.0 (double moved)) (+ 2.0 (double met)))
                  as #(assoc turned thing (mod (- (long %) (long from)) n))
                  others (when (get looks now) (filter #(and (not= now %) (get looks %) (not (fits? tracker (get looks now) (get looks %)))) (range n)))]
              (if (seq others)
                (cons {:turned (as now) :p (- 1.0 p) :look (get looks now)}
                      (for [o others] {:turned (as o) :p (/ p (count others)) :look (get looks o) :unseen? true}))
                [{:turned (as now) :p 1.0 :look (get looks now)}]))
      (and here? changed? (pos? by) (contains? (get-in tracker [:places id]) (place-key to)))
      [{:turned turned :p 1.0 :look nil :fresh {:place [id (place-key to)] :by by :before (:sensed tracker)}}])))

(defn- next-positions
  "Where the agent may be after `action`, given that it may have been at
  `position`, see `leads-to`. What was noted in a frame that is not known is
  kept with it when it leaves."
  [tracker {:keys [frame at notes] :as position} action sensed & [recalled?]]
  (let [here [frame (place-key at)] changed? (not= sensed (:sensed tracker))]
    (for [{:keys [to p outer across?]} (leads-to tracker position action changed?)
          :let [[id there :as target] (or to [frame (displacement/after (moves-in tracker frame) at action)])
                known? (fn [id' at'] (and (= id id') (= (place-key there) (place-key at'))))]
          {:keys [turned look fresh unseen?] stands :p :as standing} (or (when (and id there) (seq (standings tracker position target action changed?))) [nil])
          next (positions-by tracker (fn [id' at'] (if (and standing (known? id' at')) look (supposed tracker (:turned position) id' at' recalled?)))
                             (cond-> position standing (update :notes dissoc (place-key there))) action sensed to)
          ;; an action that may have been blocked did not get there
          :let [{:keys [frame at] :as next} (if (and standing (known? (:frame next) (:at next)))
                                              (cond-> (-> (assoc next :turned turned) (update :lead + (Math/log (double stands))) (dissoc :fresh :unseen?))
                                                fresh (assoc :fresh fresh) unseen? (assoc :unseen? true))
                                              (dissoc next :fresh :unseen?))]
          :let [there [frame (place-key at)]]]
      (cond-> (update next :lead + (Math/log (max 1.0e-9 (double p))))
        (and across? (or (nil? frame) (not= there here))) (assoc :outer outer)
        (and across? (nil? (:frame position)) (seq notes)) (update :left (fnil conj []) {:notes notes :at (:at position) :now (:now tracker)})))))

(defn- advance
  "All positions that are possible after an action, best first."
  [{:keys [config] :as tracker} positions action sensed]
  (likely tracker (mapcat #(next-positions tracker % action sensed) positions)
          (:sure config) (:positions config)))

(defn- likeliest?
  "Whether the first of `positions` is likelier than all others together. That
  has to do when the agent cannot find out any more."
  [{:keys [config]} [best & others]]
  (boolean (and best (<= (double (reduce + 0.0 (map #(Math/exp (- (double (:lead %)) (double (:lead best)))) others)))
                         (Math/exp (- (double (:likely config))))))))

(defn- established?
  "Whether this much experience makes a frame: many places, or all there are.
  Wandering along a line takes n^2 steps to find the end of n places, so that
  many `:steps` without a new one mean there are no more. To begin a frame it
  is counted as if there were `margin` places more, as a few steps say
  nothing."
  [{:keys [config]} {:keys [places steps]} margin]
  (let [n (+ (long margin) (long places))]
    (or (<= (long (:new-after config)) (long places))
        (<= (* n n) (long steps)))))

(defn- in-frame
  "Settle in a known frame, at a pose in it."
  [{:keys [config] :as tracker} id at]
  (assoc (in-moves tracker id) :search nil :positions [(position-at id at (:sure config))]))

;; ---------------------------------------------------------------- two maps of one place

(defn- agreement
  "Log odds that the places `shown` are those of frame `a`, if they lie to it
  like `relation`."
  ^double [{:keys [places config] :as tracker} a shown relation]
  (let [learner (moves-in tracker a) hit (double (:hit config)) in-a (get places a)]
    (reduce (fn [acc {:keys [at sensed]}]
              (let [there (:sensed (get in-a (place-key (displacement/related learner relation at))))
                    by-chance (when there (chance tracker there))]
                (+ (double acc)
                   (cond (nil? there) 0.0
                         (fits? tracker there sensed) (Math/log (/ hit (double by-chance)))
                         :else (Math/log (/ (- 1.0 hit) (- 1.0 (double by-chance))))))))
            0.0 shown)))

(defn- how-related
  "How frame `b` lies to frame `a`, if they show the same places beyond doubt."
  [{:keys [places config] :as tracker} a b]
  (let [learner (moves-in tracker a)
        in-a (group-by :sensed (vals (get places a)))
        relations (->> (for [{:keys [at sensed]} (when (comparable? tracker a b) (vals (get places b))) there (get in-a sensed)
                             :let [r (displacement/relation learner at (:at there))] :when r]
                         r)
                       (group-by (fn [[offset by]] (place-key (conj offset by)))))
        ;; Every relation that could be tried is a chance to be fooled. Those in
        ;; which nothing matched are not counted. Counting them made it worse:
        ;; two thirds of the right merges, and no fewer wrong ones.
        needed (+ (double (:sure config)) (Math/log (max 1.0 (double (count relations)))))
        [_ [best]] (first (sort-by (fn [[k rs]] [(- (count rs)) k]) relations))]
    (when (and best (< needed (agreement tracker a (vals (get places b)) best))) best)))

(defn- moved
  "Links and discoveries, after the places for which `gone?` holds, as
  [frame key], went to `there` of their pose. `before` are the places that were
  on that map already: how those were discovered stays as it is."
  [{:keys [links found-by places] :as tracker} gone? there before]
  (let [to-there (fn [[id at :as place]] (if (gone? [id (place-key at)]) (there at) place))
        named (fn [[id at]] [id (place-key at)])
        held (fn [{:keys [evidence]}] (* (evidence/likely evidence) (evidence/experience evidence)))]
    (assoc tracker
           :outer (map to-there (:outer tracker))
           :links (reduce (fn [m [[id _ action & where] {:keys [from to] :as l}]]
                            (let [[id' at'] (to-there [id from])
                                  to' (to-there to)
                                  l (assoc l :from at' :to to')]
                              (if (= (named to') (named [id' (displacement/after (moves-in tracker id') at' action)]))
                                ;; the action does there what it does elsewhere after all
                                m
                                ;; two copies of one way: keep the one that held more often
                                (update m (into [id' (place-key at') action] where)
                                        #(if (and % (<= (double (held l)) (double (held %)))) % l)))))
                          {} (sort-by (comp str key) links))
           :found-by (reduce (fn [m [[id _ :as place] {:keys [at from] :as by}]]
                               (let [to (to-there [id at])]
                                 (cond
                                   (not (gone? place)) (assoc m place (assoc by :from (to-there from)))
                                   (contains? before (second (named to))) m
                                   ;; poses that were rounded apart
                                   (not (contains? (get places (first to)) (second (named to)))) m
                                   :else (assoc m (named to) (assoc by :at (second to) :from (to-there from))))))
                             {} found-by))))

(defn- merge-frames
  "Add the map of `b` to that of `a`."
  [{:keys [frame positions places] :as tracker} a b relation]
  (let [learner (moves-in tracker a)
        there #(displacement/related learner relation %)
        tracker (cond-> tracker
                  (get-in tracker [:moves b])
                  (-> (update-in [:moves a] displacement/join (get-in tracker [:moves b]))
                      (update-in [:times a] #(into (vec (get-in tracker [:times b])) %))))
        tracker (reduce (fn [t {:keys [at sensed walls changed watched] seen :when}]
                          (let [to (there at) k (place-key to) other (get-in t [:places a k])]
                            (cond-> t
                              ;; of two times a place was seen, the later one counts
                              (or (nil? other) (< (long (:when other 0)) (long (or seen 0)))) (learn-place a to sensed (or seen 0))
                              true (update-in [:places a k] #(-> % (update :changed (fnil + 0) (or changed 0))
                                                                 (update :watched (fnil + 0) (or watched 0))))
                              (seq walls) (update-in [:places a k :walls] #(merge walls %)))))
                        tracker (map val (sort-by key (get-in tracker [:places b]))))
        tracker (moved tracker #(= b (first %)) (fn [at] [a (there at)]) (get places a))
        tracker (reduce (fn [t k] (update t k dissoc b)) tracker [:frames :origins :places :extent :moves :times])]
    (cond-> (assoc tracker :search nil)
      (= b frame) (in-frame a (there (:at (first positions)))))))

(defn- merge-same
  "Merge frame `id` with another one that shows the same places."
  [{:keys [places] :as tracker} id]
  (let [size #(count (get places %))]
    (or (some (fn [other]
                (let [[a b] (sort-by (juxt (comp - size) identity) [id other])]
                  (when-let [relation (how-related tracker a b)]
                    (merge-frames tracker a b relation))))
              (sort (remove #{id} (keys places))))
        tracker)))

(defn- discovered-together
  "The places `ks` came onto the map at once, from notes. Each is taken to have
  been discovered from a place next to it, those next to older places first.
  That is a guess, so no link is made of such a step."
  [{:keys [frame learner actions] :as tracker} ks]
  (let [at-of #(get-in tracker [:places frame % :at])]
    (loop [tracker tracker left (set ks) front (sort (remove (set ks) (keys (get-in tracker [:places frame]))))]
      (let [[tracker left found]
            (reduce (fn [[t left found] [k action]]
                      (let [from (at-of k) to (some-> (displacement/after learner from action) place-key)]
                        (if (contains? left to)
                          [(assoc-in t [:found-by [frame to]] {:at (at-of to) :from [frame from] :action action :guessed? true})
                           (disj left to) (conj found to)]
                          [t left found])))
                    [tracker left []] (for [k front action actions] [k action]))]
        (if (and (seq found) (seq left)) (recur tracker left found)
            tracker)))))

(defn- absorb
  "Add what was noted on the way to the frame the agent now knows it is in.
  `relation` is how the notes lie to the frame."
  [{:keys [frame learner] :as tracker} {:keys [at notes walls]} relation learn?]
  (if (or (not learn?) (nil? relation) (and (empty? notes) (empty? walls)))
    tracker
    (let [there #(displacement/related learner relation %)
          placed (fn [t to] (get-in t [:places frame (place-key to)]))
          known (get-in tracker [:places frame])
          before (count known)
          tracker (reduce (fn [t [_ {:keys [at sensed instead?] seen :when}]]
                            (let [to (there at) before (placed t to) new? (nil? before) seen (or seen (:now t))]
                              (cond-> t
                                (and (not new?) (or instead? (fits? t (:sensed before) sensed))) (witness frame (place-key to) seen (boolean instead?))
                                (or instead? new?) (learn-place frame to sensed seen)
                                new? (assoc-in [:extent frame :steps] 0))))
                          tracker (sort-by key notes))
          ;; notes of a map that is not known do not say where a connected frame
          ;; stood, but what was sensed there does
          seen-as (fn [t to at]
                    (when-let [inner (:inner (placed t to))]
                      (when-let [look (get-in notes [(place-key at) :sensed])]
                        (let [as (filterv (fn [[_ l]] (fits? t l look)) (:looks inner))]
                          (when (= 1 (count as)) (ffirst as))))))
          tracker (reduce (fn [t [_ {:keys [at]}]]
                            (let [to (there at) {:keys [inner]} (placed t to) h (when inner (seen-as t to at))]
                              (if h
                                (stand t (:thing inner) (mod (- (long h) (long (:from inner))) (long (get-in learner [:inside :headings] 1))))
                                t)))
                          tracker (sort-by (comp #(or % 0) :when val) notes))
          tracker (reduce (fn [t [_ {:keys [at action blocked? stood]}]]
                            (let [to (there at) place (placed t to) stood (or stood (seen-as t to at))]
                              ;; if that can not be told, it says nothing
                              (if (and place (or stood (not (:inner place)))) (map-wall t frame (place-key to) action blocked? stood) t)))
                          tracker (sort-by (comp str key) walls))
          grown (count (get-in tracker [:places frame]))
          together (remove (set (keys known)) (keys (get-in tracker [:places frame])))
          tracker (cond-> (in-frame tracker frame (there at))
                    (seq together) (discovered-together together))]
      ;; now and then, see whether this is a frame that is known already
      (if (and (< before grown) (or (< grown 10) (not= (quot before 10) (quot grown 10))))
        (merge-same tracker frame)
        tracker))))

;; ---------------------------------------------------------------- links

(defn- tried
  "The link `id` was tried, and held with probability `p`."
  [tracker id p]
  (update-in tracker [:links id] #(-> % (update :evidence evidence/observe p) (assoc :tried (:now tracker)))))

(defn- add-link
  "`action` at pose `from` of a frame led to the place `to`, a [frame pose].
  No link is needed where the action does what it does elsewhere. One that led
  elsewhere before stays until it is likelier that it no longer does."
  [tracker [frame from] action [to-frame to-pose :as to]]
  (let [learner (moves-in tracker frame)
        id (link-id tracker frame (place-key from) action)
        known (get-in tracker [:links id])
        same? (fn [[f p]] (and (= f to-frame) (= (place-key p) (place-key to-pose))))]
    (cond
      (same? [frame (displacement/after learner from action)]) tracker
      (and known (= (:tried known) (:now tracker)) (or (same? (:to known)) (< 0.5 (evidence/likely (:evidence known))))) tracker
      (and known (or (same? (:to known)) (< 0.5 (evidence/likely (:evidence known)))))
      (tried tracker id (if (same? (:to known)) 1.0 0.0))
      :else (assoc-in tracker [:links id] {:from from :to to :tried (:now tracker) :evidence (evidence/observe evidence/nothing 1.0)}))))

(defn- walked
  "Poses reached by the steps of `trail`, starting at the origin of a map of
  their own. A step that changed nothing is taken to have been blocked."
  [{:keys [learner]} trail]
  (rest (reductions (fn [at {:keys [action sensed before]}]
                      (if (= sensed before) at (displacement/after learner at action)))
                    (displacement/origin learner) trail)))

(defn- link-back
  "The agent just found out where it is, after losing track. Goes back over the
  last steps to the one that took it from a place it was sure of to another
  that fits as well, and links the two. A way that seemed to change nothing,
  because the place it leads to looks the same, may be where it began."
  [{:keys [learner trail places frame positions] :as tracker}]
  (let [start (last (keep-indexed (fn [i step] (when (:from step) i)) trail))
        silent (when start
                 (let [{:keys [action before sensed]} (get trail (dec (long start)))]
                   (when (and (= before sensed) (:from (get trail (dec (long start)))) (displacement/way? learner action)
                              (not (returns? tracker action)))
                     (dec (long start)))))
        start (or silent start)
        steps (when start (subvec trail start))]
    (or (when (and (seq steps) (located? tracker))
          (let [poses (vec (walked tracker steps))
                relation (displacement/relation learner (peek poses) (:at (first positions)))]
            (when relation
              (let [there (displacement/related learner relation (first poses))
                    {:keys [from action sensed before]} (first steps)]
                (when (and (or silent (not= sensed before))
                           (fits? tracker (get-in places [frame (place-key there) :sensed]) sensed)
                           (contains? (get places (first from)) (place-key (second from))))
                  (cond-> (add-link tracker from action [frame there])
                    silent (assoc :outer (cons from (:outer tracker)))))))))
        tracker)))

(defn- discovered-beyond
  "The places of a frame that were discovered beyond `place`, itself included,
  as keys. `children` holds what was discovered from each place."
  [children place]
  (loop [seen #{} front [place]]
    (if-let [place (peek front)]
      (recur (conj seen (second place)) (into (pop front) (remove #(seen (second %))) (get children place)))
      seen)))

(defn- known-elsewhere
  "The agent just discovered the place `k`. If it and others discovered beyond
  some step are ones that were known already, elsewhere on this map or on
  another: takes them off the map, and links that step to where it led. It does
  not matter in how many visits they were discovered."
  [{:keys [frame places positions config learner found-by] :as tracker} k]
  (let [mine (get places frame)
        ;; the steps by which the agent once got here, the last one first
        chain (->> (iterate (fn [place] (let [[id at] (:from (get found-by place))] (when id [id (place-key at)]))) [frame k])
                   (take-while #(and (= frame (first %)) (contains? found-by %)))
                   (take (:trail config)) vec)
        children (reduce (fn [m [place {[id at] :from}]] (update m [id (place-key at)] (fnil conj []) place))
                         {} (sort-by key (filter (fn [[[id k]]] (and (= id frame) (contains? mine k))) found-by)))
        ;; a map this could be a copy of has to agree close by already
        near (keep #(get mine (second %)) (take 8 chain))
        {:keys [at sensed]} (get mine k)
        options (for [a (sort (keys places)) :when (comparable? tracker frame a) there (map val (sort-by key (get places a)))
                      :when (and (= sensed (:sensed there)) (not (and (= a frame) (= k (place-key (:at there))))))
                      :let [relation (displacement/relation learner at (:at there))]
                      :when (and relation true
                                 (<= 2 (count (filter (fn [p] (= (:sensed p) (:sensed (get-in places [a (place-key (displacement/related learner relation (:at p)))])))) near))))]
                  [a relation])
        groups (when (seq options)
                 (filter #(<= 3 (count (second %))) (map (juxt identity #(discovered-beyond children %)) chain)))
        ;; taking places off the map takes more than recognizing one
        needed (+ (* 2.0 (double (:sure config))) (Math/log (max 1.0 (double (* (count options) (count groups))))))
        ;; of groups that say as much the smallest: the others hold places that are not known elsewhere
        rated (for [[place ks] groups
                    :let [without (update-in tracker [:places frame] #(apply dissoc % ks))]
                    [a relation] options]
                {:odds (agreement without a (map mine ks) relation) :place place :ks ks :a a :relation relation :without without})
        {:keys [odds place ks a relation without]} (first (sort-by (juxt (comp - :odds) (comp count :ks)) rated))]
    (if (and odds (< needed (double odds)))
      (let [there #(displacement/related learner relation %)
            {:keys [from action guessed?]} (get found-by place)
            before (get-in without [:places a])
            ;; what does not look like the place it would become is not a copy of it, and stays
            other? (fn [k] (when-let [old (get before (place-key (there (:at (get mine k)))))]
                             (not (fits? tracker (:sensed old) (:sensed (get mine k))))))
            stay (into #{} (filter other?) (disj ks (second place) k))
            ks (reduce disj ks stay)
            without (update-in without [:places frame] merge (select-keys mine stay))
            tracker (reduce (fn [t {:keys [at sensed walls] seen :when}]
                              (let [to (there at)]
                                (cond-> t
                                  (not (contains? before (place-key to))) (learn-place a to sensed seen)
                                  (seq walls) (update-in [:places a (place-key to) :walls] #(merge walls %)))))
                            without (map mine (sort ks)))
            tracker (-> (update tracker :found-by dissoc place)
                        (update :taken-off (fnil into #{}) (map (fn [k] [frame k])) ks)
                        (moved #(and (= frame (first %)) (contains? ks (second %))) (fn [at] [a (there at)]) before)
                        (cond-> (not guessed?) (add-link from action [a (there (:at (get mine (second place))))])))]
        (in-frame tracker a (there (:at (first positions)))))
      tracker)))

(defn- leads
  "Where `action` was seen to lead from a place, as [frame key], if the agent
  went that way or was stopped."
  [{:keys [places] :as tracker} [id k] action]
  (if-let [[to-frame at] (link tracker id k action)]
    [to-frame (place-key at)]
    (cond
      (get-in places [id k :walls action]) [id k]
      (contains? (get-in places [id k :ways]) action)
      [id (some-> (displacement/after (moves-in tracker id) (get-in places [id k :at]) action) place-key)])))

(defn- same-region
  "The places around `k` of the current frame that look like those of frame `a`
  that lie to them like `relation`, as {key key-there}. None is on both sides."
  [{:keys [frame places learner actions] :as tracker} k a relation]
  (let [mine (get places frame) theirs (get places a)
        image (fn [k] (let [{:keys [at sensed]} (get mine k)
                            to (some->> at (displacement/related learner relation) place-key)
                            there (get theirs to)]
                        (when (and there (fits? tracker (:sensed there) sensed)) to)))]
    (loop [region {} used #{} seen #{k} front [k]]
      (if-let [k (peek front)]
        (let [to (image k) front (pop front)]
          (if (or (nil? to) (and (= a frame) (or (= to k) (contains? region to) (contains? used k))))
            (recur region used seen front)
            (let [beside (remove seen (keep #(some-> (displacement/after learner (:at (get mine k)) %) place-key) actions))
                  beside (filterv #(contains? mine %) (distinct beside))]
              (recur (assoc region k to) (conj used to) (into seen beside) (into front beside)))))
        region))))

(defn- same-places
  "Log odds that every place of `region` is the one it looks like. It speaks
  against it if the agent took the same step from both and found something
  else. If it did not take both, places that lie next to them and differ speak
  against it less, as they may not be next to them at all. They have to count,
  or a region that is grown from what matches would always seem to match."
  ^double [{:keys [frame places config] :as tracker} a region]
  (let [hit (double (:hit config)) look (fn [[id k]] (get-in places [id k :sensed]))
        beside (fn [id k action] [id (some-> (displacement/after (moves-in tracker id) (get-in places [id k :at]) action) place-key)])]
    (reduce-kv (fn [odds k to]
                 (let [sensed (:sensed (get-in places [a to]))]
                   (reduce (fn [odds action]
                             (let [from-here (leads tracker [frame k] action) from-there (leads tracker [a to] action)
                                   x (look (or from-here (beside frame k action))) y (look (or from-there (beside a to action)))]
                               (cond (or (nil? x) (nil? y) (fits? tracker x y)) odds
                                     (and from-here from-there) (+ (double odds) (Math/log (- 1.0 hit)))
                                     :else (- (double odds) (Math/log 2.0)))))
                           (+ (double odds) (Math/log (/ hit (chance tracker sensed))))
                           (:actions tracker))))
               0.0 region)))

(defn- fold
  "Takes the places of `region` off the current frame, as they are those of
  frame `a` that they look like. Steps the agent took between them and the
  places around become links."
  [{:keys [frame places learner positions] :as tracker} a relation region]
  (let [mine (get places frame)
        there #(displacement/related learner relation %)
        gone? (fn [[id k]] (and (= id frame) (contains? region k)))
        now-at (fn [[id k :as place]] (if (gone? place) [a (there (:at (get mine k)))] [id (get-in places [id k :at])]))
        ;; steps over the edge of the region, either way
        steps (for [[k {:keys [ways]}] (sort-by key mine) action (sort-by str ways)
                    :when (not (link tracker frame k action))
                    :let [to (leads tracker [frame k] action)]
                    :when (and to (contains? mine (second to)) (not= (gone? to) (gone? [frame k])))]
                [(now-at [frame k]) action (now-at to) (gone? [frame k])])
        folded (reduce-kv (fn [t k to]
                            (let [{:keys [walls ways] seen :when} (get mine k)]
                              (update-in t [:places a to]
                                         #(cond-> (update % :when (fnil max 0) (or seen 0))
                                            (seq walls) (update :walls (fn [w] (merge walls w)))
                                            (seq ways) (update :ways (fnil into #{}) ways)))))
                          (update-in tracker [:places frame] #(apply dissoc % (keys region))) region)
        folded (-> (update folded :taken-off (fnil into #{}) (map (fn [k] [frame k])) (keys region))
                   (moved gone? (fn [at] [a (there at)]) (get places a)))
        folded (reduce (fn [t [[id at :as from] action to out?]]
                         ;; the place it is already knows where that step leads
                         (if (and out? (contains? (get-in places [a (place-key at) :ways]) action)) t (add-link t from action to)))
                       folded steps)
        at (:at (first positions))]
    (if (contains? region (place-key at)) (in-frame folded a (there at)) folded)))

(defn- fold-copy
  "Folds two copies on the current map, `region` onto its image or the other
  way round. Steps to the places around become links, so the way that needs
  fewer of them is the one that takes off the scrap. Otherwise the room the
  scrap is a copy of would be torn, and drawn again from there."
  [{:keys [frame places learner positions] :as tracker} relation region]
  (let [mine (get places frame) [k to] (first (sort region))
        onto (fold tracker frame relation region)
        back (when-let [relation (displacement/relation learner (:at (get mine to)) (:at (get mine k)))]
               (let [region (into {} (map (fn [[k to]] [to k])) region)]
                 ;; poses are rounded: it has to be the same the other way round
                 (when (every? (fn [[to k]] (= k (some-> (displacement/related learner relation (:at (get mine to))) place-key))) region)
                   [(fold tracker frame relation region) region])))
        [folded off] (if (and back (< (count (:links (first back))) (count (:links onto)))) back [onto region])
        left (filterv #(not (and (= frame (:frame %)) (contains? off (place-key (:at %))))) positions)]
    ;; the agent was at one of the two, or is still finding out at which
    (cond-> folded (seq left) (assoc :positions left))))

(defn- shifted-copy
  "Whether the place `k` and those around it are on this map a second time,
  somewhere else on it. That happens when a way that fits no map was drawn on
  it. `known-elsewhere` finds most of them by how they were discovered; this
  one needs no such record. It grows the region in which both look the same,
  and folds the one onto the other if that is beyond doubt."
  [{:keys [frame places config learner] :as tracker} k]
  (let [mine (get places frame)
        {:keys [at sensed]} (get mine k)
        options (for [[to there] (sort-by key mine)
                      :when (and (not= k to) (= sensed (:sensed there)))
                      :let [relation (displacement/relation learner at (:at there))]
                      :when relation
                      :let [region (same-region tracker k frame relation)]
                      :when (< 2 (count region))]
                  {:relation relation :patch region :odds (same-places tracker frame region)})
        ;; taking places off the map takes more than recognizing one
        needed (+ (* 2.0 (double (:sure config))) (Math/log (max 1.0 (double (count options)))))
        {:keys [relation patch odds]} (first (sort-by (comp - :odds) options))]
    (if (and odds (< needed (double odds))) (fold-copy tracker relation patch) tracker)))

(defn- same-rivals
  "The agent may be at two places of one map that are the same place, mapped
  twice. Both fit whatever it does, so it would never find out where it is,
  and `check-again` waits for that. If the places around them match beyond
  doubt, folds the one onto the other."
  [{:keys [frame places positions config learner] :as tracker}]
  (let [[best & rivals] positions
        mine (get places frame) k (some-> (:at best) place-key)]
    (or (when (and rivals frame (= frame (:frame best)) (contains? mine k))
          (some (fn [{:keys [at] :as rival}]
                  (let [k' (place-key at)]
                    (when (and (= frame (:frame rival)) (not= k k') (contains? mine k'))
                      (when-let [relation (displacement/relation learner at (:at best))]
                        (let [region (same-region tracker k' frame relation)]
                          ;; not as much as in `shifted-copy`: that these two may
                          ;; be the same was not found by looking for it
                          (when (and (contains? region k')
                                     (< (+ (double (:sure config)) (Math/log (double (count positions))))
                                        (same-places tracker frame region)))
                            (fold-copy tracker relation region)))))))
                rivals))
        tracker)))

(defn- check-again
  "What a place is a copy of may have been mapped only after it. So when the
  agent is back at a place, and more is mapped than when that was looked at
  last, looks again."
  [{:keys [frame positions places] :as tracker}]
  (let [k (when (located? tracker) (place-key (:at (first positions))))
        mapped (reduce + (map count (vals places)))]
    (if (and k (contains? (get places frame) k) (not= mapped (get-in places [frame k :checked])))
      (let [tracker (assoc-in tracker [:places frame k :checked] mapped)
            checked (if (contains? (:found-by tracker) [frame k]) (known-elsewhere tracker k) tracker)]
        (if (identical? checked tracker) (shifted-copy tracker k) checked))
      tracker)))

(defn- discovered
  "Remembers by which step a place was discovered: `action` from `from`."
  [{:keys [frame positions] :as tracker} from action]
  (let [at (:at (first positions)) k (place-key at)]
    (if (contains? (get-in tracker [:places frame]) k)
      (assoc-in tracker [:found-by [frame k]] {:at at :from from :action action})
      tracker)))

;; ---------------------------------------------------------------- search

(defn- telling
  "Log odds that a map could be known again by, if all of it was found."
  ^double [{:keys [config] :as tracker} shown]
  (let [hit (double (:hit config))]
    (reduce (fn [acc {:keys [sensed]}] (+ (double acc) (Math/log (/ hit (chance tracker sensed))))) 0.0 shown)))

(defn- worth-keeping
  "The frames to keep: all that are established, and of the others those that
  could best be known again. An unfinished map may be a part of another one."
  [{:keys [config frames places extent] :as tracker}]
  (let [size #(count (get places %))
        {done true unfinished false} (group-by #(boolean (established? tracker {:places (size %) :steps (get-in extent [% :steps])} 0))
                                               (keys frames))]
    ;; the frames around this one are still in use
    (into (vec (distinct (concat done (filter #(contains? places %) (map first (:outer tracker))))))
          (->> unfinished
               (remove (set (map first (:outer tracker))))
               (map (fn [id] [(telling tracker (vals (get places id))) id]))
               (filter (fn [[odds _]] (<= (double (:sure config)) (double odds))))
               (sort-by (fn [[odds id]] [(- (double odds)) (- (long id))]))
               (take (:unfinished config))
               (map second)))))

(defn- start-frame
  "Begin a new frame, with its origin here, where `sensed` was found at time
  `t`."
  [{:keys [learner] :as tracker} sensed t]
  (let [id (:next-frame tracker)
        kept (worth-keeping tracker)
        column (fc/start-thing (:column tracker))
        starts (take (or (:headings learner) 1) (iterate lc/start-frame (:column column)))
        here (displacement/origin learner)
        tracker (-> tracker
                    (update :frames #(assoc (select-keys % kept) id (fc/thing-cells column)))
                    ;; what is known of the frame it was noticed from is the first guess
                    (update :moves #(assoc (select-keys % kept) id (displacement/heir learner)))
                    (update :times select-keys kept)
                    (update :origins #(assoc (select-keys % kept) id (mapv lc/phases starts)))
                    (update :places select-keys kept)
                    (update :links (fn [links] (into {} (filter (fn [[[from] {[to] :to}]] (and (some #{from} kept) (some #{to} kept)))) links)))
                    (update :found-by (fn [by] (into {} (filter (fn [[[id] {[from] :from}]] (and (some #{id} kept) (some #{from} kept)))) by)))
                    (update :extent #(assoc (select-keys % kept) id {:steps 0}))
                    (update :next-frame inc)
                    (assoc :column (assoc column :column (last starts))))
        tracker (learn-place tracker id here sensed t)]
    (-> tracker
        (assoc-in [:frames id] (fc/thing-cells (:column tracker)))
        (in-frame id here))))

(defn- leave-map
  "The agent lost track, or was put somewhere else, while making a map of its
  own that fits no known frame yet. Keep it if it could be known again. If the
  agent was not sure of its way, the likeliest is taken, as in `leave-frame`.
  How it got there is kept too, or no way would lead to that map. If it is not
  known yet how orientations lie to each other, it can not be drawn."
  [tracker [{:keys [notes at] :as mine} :as own]]
  (if-not (and (likeliest? tracker own)
               (displacement/relation (:learner tracker) at (displacement/origin (:learner tracker)))
               (<= (double (get-in tracker [:config :sure])) (telling tracker (vals notes))))
    tracker
    (let [begin (displacement/origin (:learner tracker))
          tracker (let [{:keys [sensed] seen :when} (get notes (place-key at))] (start-frame tracker sensed (or seen (dec (long (:now tracker))))))
          id (:frame tracker)
          tracker (absorb tracker mine (displacement/relation (:learner tracker) at begin) true)
          ;; the last step is the one by which it left, and is no part of this
          {:keys [trail outer]} tracker
          tracker (assoc (link-back (update tracker :trail #(vec (butlast %)))) :trail trail :outer outer)
          tracker (if (= id (:frame tracker)) (merge-same tracker id) tracker)]
      (assoc (in-moves tracker nil) :positions nil :search nil))))

(defn- keep-left
  "The agent is at `best`, and sure of it now. So what it noted on the way in
  frames that are not known, and has left since, are maps of their own.
  Returns the tracker and `best`: maps may be joined, and then it is on
  another one."
  [{:keys [trail now search] :as tracker} {:keys [frame left] :as best}]
  (if-not (and frame (seq left))
    [tracker best]
    (let [positions (:positions tracker)
          {[[frame at] & outer] :outer :as tracker}
          (reduce (fn [t {:keys [notes] :as mine}]
                    ;; what it did up to the step by which it left
                    (let [then (vec (drop-last (- (long now) (long (:now mine))) trail))]
                      (leave-map (assoc (in-moves t nil) :trail then) [(dissoc mine :now)])))
                  ;; its place goes along with those around it if maps are joined
                  (update tracker :outer #(cons [frame (:at best)] %)) left)]
      [(assoc (in-moves tracker frame) :positions positions :search search :trail trail :outer outer)
       (assoc best :frame frame :at at)])))

(declare search-from)

(defn- search
  "Find out which known frame this is, and where in it, see `search-from`."
  [tracker action sensed learn?]
  (search-from (assoc tracker :learner (moves-in tracker nil)) action sensed learn?))

(defn- search-from
  "Find out which known frame this is, and where in it. `action` is nil if it
  is not known how the agent got here."
  [{:keys [config learner frames] :as tracker} action sensed learn?]
  (let [sure (double (:sure config))
        before (:search tracker)
        {:keys [candidates recalled tries steps places]}
        (or (when action before) {:tries 0 :steps 0 :recalled 1})
        moved (when (and action (:own before)) (seq (advance tracker (:own before) action sensed)))
        ;; by a way it left the map it was making, for another new one or for
        ;; a frame it came in from
        [entered went] (map vec ((juxt filter remove) :frame moved))
        gone? (some #(contains? % :outer) moved)
        continued (seq (map #(dissoc % :outer) went))
        around (some :outer went)
        tracker (if (and learn? (:own before) (or gone? (nil? continued))) (leave-map tracker (:own before)) tracker)
        tracker (cond-> tracker around (assoc :outer around))
        ;; a map of its own, from here on
        own (or continued
                (let [here (displacement/origin learner)]
                  [(note-place (assoc (position-at nil here sure) :now (:now tracker)) here sensed)]))
        {:keys [notes] :as mine} (first own)
        certain? (settled? tracker own)
        needed (fn [tries recalled] (+ sure (Math/log (double (max 1 tries))) (Math/log (double recalled))))
        step (fn [c]
               (let [leaving (news tracker c)]
                 (for [{:keys [frame at] :as p} (next-positions tracker c action sensed true)]
                   (if (contains? (get-in tracker [:places frame]) (place-key at))
                     p
                     (-> p (update :odds + leaving) (update :lead + leaving))))))
        followed (when (or (seq candidates) (seq entered))
                   ;; a frame that is not known is what its own map is for
                   (likely tracker (filter :frame (concat entered (mapcat step candidates)))
                           (needed tries recalled) (:candidates config)))
        lost? (empty? followed)
        fresh (when lost? (mapv (fn [[id {:keys [at]} turned]] (cond-> (position-at id at 0.0) turned (assoc :turned turned)))
                                 (concat (recall tracker sensed) (recall-turned tracker sensed))))
        candidates (if lost? fresh followed)
        tries (if lost? (inc (long tries)) tries)
        recalled (if lost? (max 1 (count fresh)) recalled)
        [best rival] candidates
        ;; what was noted in a frame that it has left since says nothing about this one
        relation (when (and best certain? (not (:left best)) (comparable? tracker nil (:frame best))) (displacement/relation learner (:at mine) (:at best)))
        ;; everything noted since it got lost has to agree, also what came
        ;; before this place was recalled
        agrees? (or (nil? relation)
                    (<= (- (double (needed tries recalled)) 1.0e-6)
                        (agreement tracker (:frame best) (remove :instead? (vals notes)) relation)))
        found (when (and best (nil? rival) agrees?
                         (<= (- (double (needed tries recalled)) 1.0e-6) (double (:odds best))))
                best)
        tracker (assoc (in-moves tracker nil) :positions nil
                       :search {:own own :candidates candidates :recalled recalled :tries tries
                                :places (count notes)
                                :steps (if (= places (count notes)) (inc (long steps)) 0)})]
    (cond
      found
      (let [tracker (cond-> tracker (contains? found :outer) (assoc :outer (:outer found)))
            [tracker found] (if learn? (keep-left tracker found) [tracker found])
            tracker (in-frame tracker (:frame found) (:at found))
            learner (:learner tracker)
            tracker (stand-as tracker found)
            ;; what was noted against the frame while following it
            tracker (absorb tracker found [(pop (displacement/origin learner)) 0] learn?)
            relation (when (and certain? (not (:left found)) (comparable? tracker nil (:frame tracker))) (displacement/relation learner (:at mine) (:at (first (:positions tracker)))))]
        (cond-> (if relation (absorb tracker mine relation learn?) tracker)
          learn? link-back))

      (and learn?
           ;; if this is a known frame after all, the two are merged later
           (or (empty? frames)
               (and certain?
                    (or (<= (long (:new-after config)) (count notes))
                        ;; a small one, unless a known frame still fits
                        (and (or (empty? candidates) (< 1 (long tries)))
                             (established? tracker {:places (count notes) :steps steps} 2))))))
      (let [tracker (start-frame tracker sensed (:now tracker))]
        (cond-> (absorb tracker mine (displacement/relation learner (:at mine) (displacement/origin learner)) learn?)
          ;; entered by a way: that is where it leads
          (some->> (last (filter :from (:trail tracker))) :action (displacement/way? learner)) link-back))

      :else tracker)))

;; ---------------------------------------------------------------- follow

(defn- leads-elsewhere?
  "Whether it is likelier that `odd` ways led somewhere else than that all
  these places of the map, where something else was found, changed since they
  were seen. Both are learned: how long places last here, and how many of the ways
  taken so far needed a link."
  [{:keys [places links now] :as tracker} odd clashing]
  (let [ways (reduce + (for [ps (vals places) p (vals ps)] (count (:ways p))))
        elsewhere (/ (+ 1.0 (count links)) (+ 20.0 (double ways)))
        all (fn [f] (reduce * 1.0 (map #(double (f (lasts tracker % now))) clashing)))]
    (< (double (all #(- 1.0 (double %)))) (* (double (all identity)) (Math/pow elsewhere odd)))))

(defn- fits-no-map?
  "Whether the step just taken, which seems to lead to `at`, goes somewhere
  else: it was never taken before, and what is there is not what the map has.
  Or the place changed since it was seen, see `leads-elsewhere?`."
  [{:keys [frame places] :as tracker} from action at sensed]
  (let [k (place-key at) known (get-in places [frame k]) start (get-in places [frame (place-key from)])]
    (boolean (and known start (not= k (place-key from))
                  (not (contains? (:ways start) action))
                  (not (fits? tracker (:sensed known) sensed))
                  (leads-elsewhere? tracker 1 [known])))))

(defn- branch-off
  "Begins a frame where `action` led, and links it. Drawn on the same map, the
  places there would lie on top of others. It may still have been the place
  that changed, see `settle-branch`."
  [{:keys [frame learner] :as tracker} from action sensed]
  (let [tracker (update (start-frame tracker sensed (:now tracker)) :first-steps
                        (fn [[taken wrong]] [(inc (long (or taken 0))) (inc (long (or wrong 0)))]))
        at (displacement/after learner from action)
        relation (displacement/relation learner (displacement/origin learner) at)]
    (cond-> tracker
      (contains? (:places tracker) frame)
      (-> (add-link [frame from] action [(:frame tracker) (displacement/origin learner)])
          (cond-> relation (assoc :branch {:frame (:frame tracker) :of frame :at at :relation relation}))))))

(defn- forget-frame [tracker id]
  (-> (reduce (fn [t k] (update t k dissoc id)) tracker [:frames :origins :places :extent :moves :times])
      (update :taken-off (fn [off] (into #{} (remove #(= id (first %))) off)))
      (update :links (fn [links] (into {} (remove (fn [[[from] {[to] :to}]] (or (= id from) (= id to)))) links)))
      (update :found-by (fn [by] (into {} (remove (fn [[[in] {[from] :from}]] (or (= id in) (= id from)))) by)))))

(defn- settle-branch
  "If only the place had changed, the new frame would lie on the old one in a
  way that is known, and the places around would look as they do there. The
  first that tell decide: then the two are merged, or stay apart. If the agent
  is gone before that, the new frame is kept if it could be known again.

  Rooms can overlap when drawn on one map, so that some places are the same and
  others clash. If that is likelier than that all of those changed, only what
  is the same goes to the old map. The rest stays where it is, linked to it,
  and nothing is written over. It takes two ways that lead elsewhere: the one
  just taken, and one by which a part of that room came to be on the old map."
  [{:keys [branch frame learner places config now] :as tracker}]
  (let [{:keys [of at relation]} branch origin (place-key (displacement/origin learner))]
    (cond
      (nil? branch) tracker
      (not (contains? places of)) (dissoc tracker :branch)
      ;; it may still find out that it is there
      (nil? frame) tracker
      (not= frame (:frame branch))
      (dissoc (if (<= (double (:sure config)) (telling tracker (vals (get places (:frame branch)))))
                tracker
                (forget-frame tracker (:frame branch)))
              :branch)
      :else
      (let [mine (get places frame) there #(displacement/related learner relation %)
            odds (agreement tracker of (vals (dissoc mine origin)) relation)
            clashing (for [[_ {:keys [at sensed]}] mine
                           :let [known (get-in places [of (place-key (there at))])]
                           :when (and known (not (fits? tracker (:sensed known) sensed)))]
                       known)]
        (cond
          (and (< (double (:sure config)) odds) (next clashing) (leads-elsewhere? tracker 2 clashing))
          (-> (fold tracker of relation (into {} (for [[k {:keys [at sensed]}] mine
                                                       :let [to (place-key (there at)) known (get-in places [of to])]
                                                       :when (and known (fits? tracker (:sensed known) sensed))]
                                                   [k to])))
              (dissoc :branch))
          (< (double (:sure config)) odds)
          (-> (witness tracker of (place-key at) now true)
              (merge-frames of frame relation)
              (dissoc :branch))
          (< odds (- (double (:sure config)))) (dissoc tracker :branch)
          :else tracker)))))

(defn- leave-frame
  "The agent was put somewhere else while it was not sure yet where in the
  frame it was. It will not find out now. What it noted goes into the map if
  one position was likelier than all others together: if that is wrong it will
  be noticed and corrected later, while notes that are dropped have to be made
  again. It is also time to see whether this frame is known twice."
  [{:keys [positions learner] :as tracker}]
  (let [[best & others] positions
        tracker (if (and (seq others) (= (:frame tracker) (:frame best)) (likeliest? tracker positions))
                  (absorb (assoc tracker :positions [best]) best [(pop (displacement/origin learner)) 0] true)
                  tracker)]
    (merge-same tracker (:frame tracker))))

(defn- in-notes
  "The agent is at `position`, which is on no map but its own notes."
  [{:keys [config] :as tracker} {:keys [notes] :as position}]
  (assoc (in-moves tracker nil)
         :positions nil
         :search {:own [(assoc (dissoc position :outer) :odds (double (:sure config)) :lead 0.0)]
                  :candidates [] :recalled 1 :tries 0 :steps 0 :places (count notes)}))

(defn- learn-ways
  "The agent was at `from`, a [frame pose], and now is at one of `after`. Each
  counts by how likely it is: it need not be certain where the agent is, or it
  would never get certain. Learns how often the link from there holds, and how often
  `action` goes back over the connection by which it came."
  [{:keys [outer learner links] :as tracker} [id at] after action changed?]
  (let [best (double (:lead (first after)))
        weigh (fn [ps] (reduce + 0.0 (map #(Math/exp (- (double (:lead %)) best)) ps)))
        ;; how likely it is at one of these places
        at-one-of (fn [places]
                    (let [places (into #{} (map (fn [[id at]] [id (place-key at)])) places)]
                      (/ (double (weigh (filter #(places [(:frame %) (place-key (:at %))]) after))) (double (weigh after)))))
        known (link-id tracker id (place-key at) action)
        came-by (connection tracker id (first outer))]
    (cond-> tracker
      (contains? links known)
      (tried known (at-one-of [(:to (get links known))]))
      (and changed? came-by (displacement/way? learner action))
      (update-in [:links came-by :undone action]
                 (fn [[n all]] [(+ (double (or n 0)) (double (at-one-of outer))) (inc (double (or all 0)))])))))

(defn- same-thing
  "`thing` was met again at `now`, and stood at `before` when it was seen last.
  Others moved since then. One that is the same moved as this one did, and one
  that has nothing to do with it leaves it alone. Beyond doubt, the two are
  one. This is how both sides of a door come to be one door."
  [{:keys [things places learner config] :as tracker} thing before now]
  (let [n (long (get-in learner [:inside :headings] 1)) hit (double (:hit config)) by (mod (- (long now) (long before)) n)
        tracker (reduce-kv (fn [t other {then :now}]
                             (let [seen (get-in things [thing :others other]) moved (when seen (mod (- (long then) (long seen)) n))]
                               (if (or (= other thing) (nil? moved) (zero? (long moved)))
                                 t
                                 (update-in t [:things thing :same other] (fnil + 0.0)
                                            (cond (= by moved) (Math/log (/ hit (- 1.0 hit))) (zero? (long by)) (Math/log (/ (- 1.0 hit) hit)) :else 0.0)))))
                           tracker things)
        [other odds] (first (sort-by (comp - val) (get-in tracker [:things thing :same])))]
    (if (and other (contains? things other) (< (double (:sure config)) (double odds)))
      (let [onto (get-in things [other :now]) shift (- (long now) (long onto))]
        (-> (reduce (fn [t [id k from]] (update-in t [:places id k :inner] assoc :thing other :from (mod (+ (long from) shift) n)))
                    tracker (for [[id ps] places [k {{:keys [from] :as inner} :inner}] ps :when (= thing (:thing inner))] [id k from]))
            (update :things dissoc thing)))
      tracker)))

(defn- learn-inner
  "The agent is sure to be at the place `k` of frame `id`. Learns what the frame
  connected there looks like as it stands now."
  [tracker {:keys [fresh unseen?]} [id k] sensed]
  (let [tracker (if-let [{:keys [place by before]} (when (and fresh (contains? (get-in tracker [:places (first (:place fresh))]) (second (:place fresh)))) fresh)]
                  (let [thing (:now tracker)]
                    (-> tracker
                        ;; those of places that are no longer on a map are gone
                        (update :things select-keys (for [ps (vals (:places tracker)) p (vals ps) :when (:inner p)] (:thing (:inner p))))
                        ;; which of the two a link was there in will show
                        (update :links (fn [links] (reduce (fn [m [[id k a & more] l]] (if (and (nil? more) (= place [id k]))
                                                                                       (-> (dissoc m [id k a]) (assoc [id k a 0] l [id k a by] l)) m))
                                                           links links)))
                        (assoc-in [:things thing] {:now by})
                        ;; the walls known so far were met while it stood where it did before
                        (update-in (into [:places] place)
                                   #(assoc % :sensed sensed :walls {} :bumps {} :inner {:thing thing :from 0 :looks {0 before by sensed}
                                                                                        :blocks {0 (or (:walls %) {})} :bumps {0 (or (:bumps %) {})}}))))
                  tracker)
        {:keys [thing] :as inner} (get-in tracker [:places id k :inner])]
    (if-not inner
      tracker
      (let [now (get-in tracker [:things thing :now]) here (standing tracker inner nil)
            before (get-in tracker [:things thing :seen])
            others (fn [t thing] (assoc-in t [:things thing :others] (into {} (for [[other {:keys [now]}] (:things t) :when (not= other thing)] [other now]))))
            tracker (cond-> (assoc-in tracker [:places id k :inner :looks here] sensed)
                      true (assoc-in [:places id k :sensed] sensed)
                      (< 1 (count (:looks inner))) (update :unseen (fn [[met n]] [(inc (long (or met 0))) (+ (long (or n 0)) (if unseen? 1 0))])))
            tracker (cond-> tracker before (same-thing thing before now))
            thing (get-in tracker [:places id k :inner :thing])]
        ;; what this place saw itself since is no news of the others
        (others (assoc-in tracker [:things thing :seen] (get-in tracker [:things thing :now])) thing)))))

(defn- follow
  "One step inside a known frame. What is noted on the way goes into the map.
  Without learning it is kept with the position instead, until the agent
  leaves the frame: it still knows what it just ran into."
  [{:keys [positions frame learner] :as tracker} action sensed learn?]
  (let [after (advance tracker positions action sensed)
        best (first after)
        gone? (and (contains? best :outer) (nil? (next after)))
        tracker (cond-> tracker
                  (and learn? best (settled? tracker positions)) (learn-ways [(:frame tracker) (:at (first positions))] after action (not= sensed (:sensed tracker)))
                  gone? (assoc :outer (:outer best)))
        [tracker best] (if (and learn? (settled? tracker after)) (keep-left tracker best) [tracker best])
        from [frame (:at (first positions))]
        known-link (when best (link tracker frame (place-key (second from)) action))
        crossed (when (and known-link (= [(first known-link) (place-key (second known-link))] [(:frame best) (place-key (:at best))]))
                  known-link)
        ;; a link may lead to another frame
        frame (or (:frame best) frame)
        tracker (cond-> tracker best (in-moves frame))
        there (:learner tracker)
        new? (and best (not (contains? (get-in tracker [:places frame]) (place-key (:at best)))))]
    (cond
      ;; it was sure of its place before this step
      (and learn? (not (link tracker (first from) (place-key (second from)) action)) (settled? tracker positions)
           (not= sensed (:sensed tracker))
           (fits-no-map? (in-moves tracker (first from)) (second from) action
                         (displacement/after learner (second from) action) sensed))
      (branch-off (in-moves tracker (first from)) (second from) action sensed)
      (nil? best) (search tracker nil sensed learn?)
      ;; in a frame that is not known, or not recognized yet
      (and (nil? (:frame best)) (nil? (next after)))
      (let [before (first (filter #(nil? (:frame %)) positions))
            ;; leaving may merge frames, and move the places around
            tracker (cond-> (in-moves tracker (first from)) learn? leave-frame)]
        (if before
          (search (in-notes tracker before) action sensed learn?)
          (search (in-notes tracker best) nil sensed learn?)))
      (settled? tracker after)
      (-> tracker
          (assoc :positions [(cond-> (dissoc best :outer :left :turned :fresh :unseen?) learn? (assoc :notes {} :walls {}))])
          (update-in [:extent frame :steps] inc)
          (absorb best [(pop (displacement/origin there)) 0] learn?)
          (stand-as best)
          (as-> t (if (and learn? (= frame (:frame t))) (learn-inner t best [frame (place-key (:at best))] sensed) t))
          (as-> t
                ;; the map it was on may just have been merged with another
                (cond-> t
                  (and learn? (not crossed) (not new?) (settled? tracker positions)
                       (not= (place-key (:at best)) (place-key (second from)))
                       (contains? (get-in t [:places (first from)]) (place-key (second from)))
                       (not (contains? (get-in t [:places (first from) (place-key (second from)) :ways]) action)))
                  (update :first-steps (fn [[taken wrong]] [(inc (long (or taken 0))) (long (or wrong 0))]))
                  (and learn? (not crossed) (settled? tracker positions)
                       (not= (place-key (:at best)) (place-key (second from)))
                       (contains? (get-in t [:places (first from)]) (place-key (second from))))
                  (update-in [:places (first from) (place-key (second from)) :ways] (fnil conj #{}) action)))
          (as-> t (let [k (place-key (:at best))]
                    ;; a place found as it was
                    (if (and learn? (:frame t) (not (contains? (:notes best) k)) (= frame (:frame t)))
                      (witness t frame k (:now t) false)
                      t)))
          (cond-> (and learn? new? (not crossed) (settled? tracker positions)) (discovered from action)))
      :else (assoc tracker :positions after))))

(defn- crossing?
  "Whether `action` led to another frame: it is no move of this one, and what
  is sensed changed. An action that hardly ever does anything is not known to
  be a way yet. Then it has to be likelier than that the place itself changed."
  [{:keys [learner frame positions places] :as tracker} action sensed]
  (and (not= sensed (:sensed tracker))
       (zero? (turns-inside learner action))
       (or (displacement/way? learner action)
           (and (located? tracker)
                (let [at (:at (first positions)) k (place-key at) to (displacement/after learner at action)]
                  (and to (= k (place-key to))
                       (when-let [known (get-in places [frame k])]
                         (and (not (fits? tracker (:sensed known) sensed))
                              (leads-elsewhere? tracker 1 [known])))))))))

(defn- not-inside
  "If a way out changed nothing, though the place it should lead to looks
  different, the agent is not in the frames it thought it was in."
  [{:keys [outer places] :as tracker} action sensed]
  (let [[id at] (first outer) expected (when id (get-in places [id (place-key at) :sensed]))]
    (cond-> tracker
      (and expected (= sensed (:sensed tracker)) (returns? tracker action) (not (fits? tracker expected sensed)))
      (assoc :outer ()))))

(defn- place
  "Find out where `action` led, and add to the map."
  [{:keys [learner] :as tracker} action sensed learn?]
  (let [tracker (not-inside tracker action sensed)
        known (when (some? action) (displacement/after learner (displacement/origin learner) action))
        ;; standing somewhere does not make it look more common
        common (frequencies (dedupe (take-last 256 (:sensed (or (:everywhere tracker) learner)))))
        tracker (cond-> (assoc tracker :common common :telling (likeness/weights common))
                  (and (some? action) (not (some #{action} (:actions tracker))))
                  (update :actions conj action)
                  (and learn? known)
                  (-> (update-in [:tried action] (fnil inc 0))
                      (update-in [:unchanged action] (fnil + 0) (if (= sensed (:sensed tracker)) 1 0))))
        action (when known action)
        here (when (located? tracker) [(:frame tracker) (:at (first (:positions tracker)))])
        sure? (and here (fits? tracker (get-in tracker [:places (first here) (place-key (second here)) :sensed]) (:sensed tracker)))
        tracker (assoc tracker
                       :trail (if action
                                (vec (take-last (get-in tracker [:config :trail])
                                                (conj (or (:trail tracker) []) {:from (when sure? here) :action action :before (:sensed tracker) :sensed sensed})))
                                []))]
    (-> (cond
          (and (:frame tracker) action)
          (follow (cond-> tracker (crossing? tracker action sensed) (assoc :led-away action)) action sensed learn?)
          :else (search (cond-> tracker (and learn? (:frame tracker)) leave-frame) action sensed learn?))
        (cond-> learn? (-> settle-branch same-rivals check-again))
        (assoc :sensed sensed)
        (dissoc :led-away))))

(defn- linked-again
  "The map `id` of `old` was drawn again, and its places now lie elsewhere on
  the maps of `drawn`. `went` says where the agent was at each time, so a place
  is known by when it was seen. Ways into it and out of it lead to the same
  places as before."
  [drawn old id went]
  (let [;; where it was not sure at the time, but the place got on a map later
        went (into went (for [[to places] (:places drawn) :when (not (contains? (:places old) to)) [_ {:keys [at] seen :when}] places] [seen [to at]]))
        ;; or else by what is sensed there, if only one place is like that
        alike (group-by first (for [[to places] (:places drawn) :when (not (contains? (:places old) to)) [_ {:keys [at sensed]}] places] [sensed [to at]]))
        there (fn [[frame at :as place]]
                (let [{:keys [sensed] seen :when} (get-in old [:places frame (place-key at)])
                      [[_ only] & more] (get alike sensed)
                      [to pose :as now] (if (= id frame) (or (get went seen) (when-not more only)) place)
                      found (when now (get-in drawn [:places to (place-key pose) :sensed]))]
                  (when (and found (or (not= id frame) (fits? drawn sensed found))) now)))]
    (-> (reduce (fn [t [[_ _ action & where] {:keys [from to] :as link}]]
                  (let [[a at] (there from) b (there to)]
                    (cond-> t
                      (and a b (not (contains? (:links t) [a (place-key at) action]))
                           (not= [(first b) (place-key (second b))] [a (some-> (displacement/after (moves-in t a) at action) place-key)]))
                      (assoc-in [:links (into [a (place-key at) action] where)] (assoc link :from at :to b)))))
                drawn
                (for [[[frame :as k] {:keys [from to] :as link}] (sort-by (comp str key) (:links old))
                      :when (or (= id frame) (= id (first to)))]
                  [k (assoc link :from [frame from])]))
        (assoc :outer (keep there (:outer old))))))

(defn- redraw
  "The steps in frame `id` turned out to do something else than was thought, so
  its places are not where they were drawn. Goes through what is remembered of
  it once more. What does not fit on one map then was not of this frame."
  [{:keys [frame everywhere now moves times config] :as tracker} id]
  (let [mine (get moves id)
        steps (displacement/record mine (:replay config))
        steps (map vector steps (take-last (count steps) (get times id)))
        ;; where it went by a way is another frame
        steps (remove (fn [[[a s] _]] (and a (::left (meta s)))) steps)
        before (set (keys (:places tracker)))
        [drawn went] (reduce (fn [[t went] [[a s] at]]
                               (let [t (place (assoc t :now at) a s true)]
                                 [t (if (located? t) (assoc went at [(:frame t) (:at (first (:positions t)))]) went)]))
                             [(assoc (forget-frame tracker id) :everywhere mine :frame nil :learner mine :positions nil :search nil :branch nil :sensed nil) {}]
                             steps)
        [largest & scraps] (sort-by (fn [id] [(- (count (get-in drawn [:places id]))) id]) (remove before (keys (:places drawn))))
        at (:frame drawn)
        drawn (cond-> (reduce forget-frame drawn scraps)
                largest (-> (assoc-in [:moves largest] mine) (assoc-in [:times largest] (get times id))))
        drawn (merge (linked-again drawn tracker id went) (select-keys tracker [:sensed :trail :now :everywhere]))]
    (cond
      ;; it was elsewhere, or looking for its place. The old map is gone, and
      ;; others may have become one with the new one
      (and (not= id frame) (or (nil? frame) (contains? (:places drawn) frame)))
      (let [there? #(contains? (:places drawn) %) {:keys [positions search branch]} tracker]
        (in-moves (assoc drawn :positions positions
                         :search (some-> search (update :candidates (fn [cs] (filterv (comp there? :frame) cs))))
                         :branch (when (and (there? (:frame branch)) (there? (:of branch))) branch))
                  frame))
      (and at (= at largest)) (in-moves drawn at)
      :else (assoc (in-moves drawn nil) :positions nil :search nil :branch nil))))

(defn- learn-moves
  "The frame learns what actions do in it from the steps taken in it. `before`
  is the tracker before the step. A step that led out of the frame is one of
  its steps as well."
  [{:keys [frame now] :as tracker} before action sensed]
  (let [note (fn [t id action sensed]
               (-> t
                   (update-in [:moves id] #(displacement/observe (displacement/learn-from % (:everywhere t)) action sensed))
                   (update-in [:times id] #(let [ts (conj (vec %) now) n (count (get-in t [:moves id :sensed]))]
                                             (if (< (+ n 512) (count ts)) (vec (take-last (inc n) ts)) ts)))))
        ;; it may have been in another frame meanwhile
        unsure? (some #(not= frame (:frame %)) (:positions tracker))
        stayed? (and frame action (= frame (:frame before)) (= frame (:last-in tracker)))
        left (:frame before)
        tracker (cond-> tracker
                  (and action left (not= left frame) (get-in tracker [:moves left]) (= left (:last-in tracker)))
                  (note left action (with-meta sensed {::left true})))]
    (if-not (and frame (not unsure?) (get-in tracker [:moves frame]))
      (assoc tracker :last-in nil)
      (let [revision (get-in tracker [:moves frame :revision])
            tracker (assoc (note tracker frame (when stayed? action) sensed) :last-in frame)]
        (if (= revision (get-in tracker [:moves frame :revision]))
          (in-moves tracker frame)
          (redraw tracker frame))))))

(defn- steps-between
  "The steps between places of map `id` that the agent knows of, as
  {[place other] whether it is open}."
  [{:keys [places actions] :as tracker} id]
  (let [learner (moves-in tracker id) mine (get places id)]
    (reduce (fn [m [pair open?]] (update m pair #(or % open?)))
            {}
            (for [[k {:keys [at walls ways]}] mine action actions
                  :when (not (link tracker id k action))
                  :let [to (some-> (displacement/after learner at action) place-key)]
                  :when (and to (not= to k) (contains? mine to))
                  :let [open? (cond (contains? ways action) true (get walls action) false)]
                  :when (some? open?)]
              [(if (neg? (compare k to)) [k to] [to k]) open?]))))

(defn- look-inside
  "Finds the frames inside the current one again, each time the agent has
  been on that map half as long again. One that is mostly the same as before
  keeps its name. A map that was drawn anew is looked at anew."
  [{:keys [frame now inner looks] :as tracker}]
  (let [{:keys [steps due] :or {steps 0 due 64}} (get looks frame)
        steps (inc (long steps))]
    (cond
      (nil? frame) tracker
      (< steps (long due)) (assoc-in tracker [:looks frame] {:steps steps :due due})
      :else
      (let [old (get inner frame)
            found (parts/parts (steps-between tracker frame) {:seed (get-in tracker [:config :seed])})
            name-of (reduce (fn [names [part ps]]
                              (let [before (dissoc (frequencies (map #(get old (key %)) ps)) nil)
                                    [was n] (when (seq before) (apply max-key val (sort before)))]
                                (assoc names part (if (and n (< (count ps) (* 2 (long n))) (not (some #{was} (vals names)))) was [now part]))))
                            {} (sort-by key (group-by val found)))
            known (keys (:places tracker))]
        (assoc tracker
               :looks (assoc (select-keys looks known) frame {:steps steps :due (+ steps (quot steps 2))})
               :inner (assoc (select-keys inner known) frame (update-vals (or found {}) name-of)))))))

(defn whereabouts
  "All frames the agent is in, from the smallest to the largest: the part of
  the map it is on, [map part], that map, [map], and the same for the frames
  around it. It is in all of them at once. nil while it does not know where it
  is."
  [{:keys [inner outer positions] :as tracker}]
  (when (located? tracker)
    (for [[id at] (cons [(:frame tracker) (:at (first positions))] outer)
          frame (if-let [part (get-in inner [id (place-key at)])] [[id part] [id]] [[id]])]
      frame)))

(defn observe
  "`action` led to `sensed`, the active minicolumns. Without an action it is
  not known how the agent got here, as at the start of an episode."
  ([tracker action sensed] (observe tracker action sensed true))
  ([{:keys [config learner] :as tracker} action sensed learn?]
   (when-let [bad (first (remove #(< -1 (long %) (long (:minicolumns config))) sensed))]
     (throw (ex-info "the frame tracker senses a minicolumn it does not have"
                     {:minicolumn bad :minicolumns (:minicolumns config)})))
   (let [sensed (vec sensed)
         tracker (cond-> (update tracker :now (fnil inc 0)) (nil? action) (assoc :outer ()))
         common (or (:everywhere tracker) learner)
         common' (if learn? (displacement/observe common action sensed) common)
         tracker (assoc tracker :everywhere common')
         tracker (in-moves tracker (:frame tracker))]
     (cond
       (not (displacement/sure? common')) (assoc tracker :sensed sensed)
       (= (:revision common) (:revision common'))
       (cond-> (place tracker action sensed learn?) learn? (-> (learn-moves tracker action sensed) look-inside))
       ;; Actions do something else than was thought. Frames whose own steps
       ;; say otherwise are not concerned, and the others are drawn again
       (and (= (:ways common) (:ways common')) (some #(displacement/differs? % common') (vals (:moves tracker))))
       (let [others (remove #(displacement/differs? (get-in tracker [:moves %]) common') (keys (:moves tracker)))
             tracker (reduce (fn [t id] (if (get-in t [:moves id]) (redraw (update-in t [:moves id] displacement/take-from common') id) t))
                             tracker (sort others))]
         (learn-moves (place tracker action sensed true) tracker action sensed))
       ;; any places were stored under other displacements: map them again
       :else (let [record (displacement/record common' (:replay config))
                 now (long (:now tracker))]
             (reduce (fn [t [a s]] (let [t (update t :now inc)] (learn-moves (place t a s true) t a s)))
                     (assoc (blank tracker) :learner common' :sensed nil :changes nil :last-in nil :now (- now (count record)))
                     record))))))

;; ---------------------------------------------------------------- using the map

(defn- way-on
  "Where `action` leads from the pose `at` of frame `id` by a way or a link, as
  [[frame pose] outer], if known. `outer` is where the agent is in the frames
  around that one, the innermost first. This is all there is to going from
  frame to frame, whether the step is taken, imagined or planned."
  [{:keys [learner] :as tracker} [id at] outer turned action]
  (if (and (seq outer) (returns? tracker action))
    [(first outer) (rest outer)]
    (when-let [to (link-of tracker (link-id tracker id (place-key at) action turned))]
      [to (if (displacement/way? learner action) (cons [id at] outer) outer)])))

(defn imagine
  "What the agent would sense after `actions` from here, as minicolumns, one
  entry per action. nil where the map has nothing, or if it does not know where
  it is. Uses the map only, including where actions are known to be blocked."
  [{:keys [frame positions outer learner] :as tracker} actions]
  (if-not (located? tracker)
    (mapv (constantly nil) actions)
    (loop [frame frame at (:at (first positions)) outer outer turned {} actions (seq actions) out []]
      (if-not actions
        out
        (let [action (first actions)
              [[frame at] outer] (or (when at (way-on tracker [frame at] outer turned action))
                                     [[frame (when at
                                               (when-let [to (displacement/after (moves-in tracker frame) at action)]
                                                 (if (known-wall? tracker (assoc (first positions) :at at :frame frame :turned turned) action) at to)))]
                                      outer])
              {:keys [thing] :as inner} (when at (get-in tracker [:places frame (place-key at) :inner]))
              by (turns-inside learner action)
              turned (if (and inner (pos? by)) (update turned thing #(+ (long (or % (get-in tracker [:things thing :now]))) by)) turned)]
          (recur frame at outer turned (next actions) (conj out (when at (supposed tracker turned frame at)))))))))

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

(defn- misled
  "How often a step that was never taken before led somewhere else than the map
  said. Two places can lie side by side on it with no way between them."
  ^double [{:keys [first-steps]}]
  (let [[taken wrong] (or first-steps [0 0])]
    (/ (+ 1.0 (double wrong)) (+ 20.0 (double taken)))))

(defn- as-graph
  "`places` of frame `id` with where every action leads from them, each named by
  `k->name`. `far` names a place of any frame, or gives nil."
  [{:keys [actions] :as tracker} id places k->name far]
  (into {}
        (map (fn [[k {:keys [at sensed walls bumps ways inner]}]]
               (let [learner (moves-in tracker id)
                     step (fn [a] (some-> (displacement/after learner at a) place-key))
                     ;; it never went from here to there, nor back
                     untried? (fn [a]
                                (let [to (when-not (link tracker id k a) (step a)) there (get places to)]
                                  (and there (not= to k) (not (contains? ways a))
                                       (not-any? #(= k (some-> (displacement/after learner (:at there) %) place-key)) (:ways there)))))
                     beyond (into {}
                                  (keep (fn [a]
                                          (if-let [[to-frame to] (link tracker id k a)]
                                            [a (or (far to-frame (place-key to)) :unmapped)]
                                            (when-let [to (step a)]
                                              (when (not= to k)
                                                [a (if (contains? places to) (k->name to) :unmapped)])))))
                                  actions)
                     ;; a wall on the map says nothing about a link
                     walls (into {} (remove (fn [[a _]] (link tracker id k a))) walls)
                     ;; what the frame connected here changes, by where it stands
                     n (long (get-in tracker [:learner :inside :headings] 1))
                     stands (when inner
                              (let [now (long (standing tracker inner nil))]
                                {:thing (:thing inner) :now (get-in tracker [:things (:thing inner) :now])
                                 :leads (get-in tracker [:learner :inside :turns])
                                 :size n
                                 :at (into {} (for [[h look] (:looks inner)
                                                    :let [blocked (if (= h now) walls (get-in inner [:blocks h] {}))]]
                                                [(mod (- (long h) (long (:from inner))) n)
                                                 {:sensed look
                                                  :perhaps (into {} (for [[a blocked?] blocked :when (and blocked? (not (link-of tracker [id k a h])))
                                                                          :let [to (step a)] :when (and to (not= to k))]
                                                                      [a [(if (contains? places to) (k->name to) :unmapped)
                                                                          (doubt tracker (get (if (= h now) bumps (get-in inner [:bumps h])) a))]]))
                                                  :next (into {} (keep (fn [a]
                                                                         (if-let [[to-frame to] (link-of tracker [id k a h])]
                                                                           [a (or (far to-frame (place-key to)) :unmapped)]
                                                                           (when-let [to (step a)]
                                                                             (when (not= to k)
                                                                               [a (cond (get blocked a) (k->name k) (contains? places to) (k->name to) :else :unmapped)])))))
                                                              actions)}]))}))]
                 [(k->name k)
                  {:at at :sensed sensed :stands stands :lasts (lasts tracker (get places k) (:now tracker))
                   ;; what moves the agent in connected frames leaves it here
                   :next (into (zipmap (keys (get-in tracker [:learner :inside :turns])) (repeat (k->name k)))
                               (map (fn [[a to]] [a (if (get walls a) (k->name k) to)])) beyond)
                   :perhaps (into {} (keep (fn [[a to]]
                                             (when (get walls a) [a [to (doubt tracker (get bumps a))]])))
                                  beyond)
                   :untried (let [p (misled tracker)]
                              (into {} (keep (fn [a] (when (and (not (get walls a)) (untried? a)) [a p]))) (keys beyond)))}])))
        places))

(def ^:private charted
  "Most places a lost agent plans for at once."
  32)

(defn- hypotheses
  "Where a lost agent may be, the likeliest first: at a place of a frame it
  knows, or in none of them (`:own`), of which it has only the map it made
  since it got lost."
  [{:keys [search]}]
  (let [{:keys [candidates own recalled]} search
        prior (Math/log (double (or recalled 1)))]
    (concat (for [c (take charted candidates)] (assoc c :weight (- (double (:odds c)) prior)))
            (for [c (take 1 own)] (assoc c :frame :own :weight 0.0)))))

(defn- noted-in
  "`places` with what was noted on the way. What the agent just ran into
  matters most while it does not know where it is."
  [tracker places {:keys [notes walls]}]
  (let [noted (reduce-kv (fn [ps k {:keys [at sensed]}] (update ps k merge {:at at :sensed sensed})) places notes)]
    (reduce-kv (fn [ps [k action] {:keys [blocked? stood]}]
                 (cond-> ps
                   (and stood (contains? ps k)) (assoc-in [k :inner :blocks stood action] blocked?)
                   (and (contains? ps k) (or (nil? stood) (= stood (standing tracker (get-in ps [k :inner]) nil))))
                   (-> (assoc-in [k :walls action] blocked?)
                       ;; what it just ran into is not worth trying again now
                       (assoc-in [k :bumps action] Double/POSITIVE_INFINITY))))
               noted walls)))

(defn- chart-lost
  "One graph of all frames the agent may be in. Of two hypotheses in one frame
  the likelier has the last word on what is there."
  [{:keys [places] :as tracker}]
  (let [found (hypotheses tracker)
        maps (reduce (fn [m {:keys [frame] :as h}]
                       (update m frame #(noted-in tracker (or % (get places frame {})) h)))
                     {} (sort-by :weight found))
        best (reduce max 0.0 (map :weight found))
        here (reduce (fn [m {:keys [frame at weight]}]
                       (let [k (place-key at)]
                         (cond-> m
                           (contains? (get maps frame) k)
                           (update [frame k] (fnil + 0.0) (Math/exp (- (double weight) (double best)))))))
                     {} found)
        total (reduce + 0.0 (vals here))]
    (when (seq here)
      {:here (update-vals here #(/ (double %) (double total)))
       :sensed (:sensed tracker)
       :places (let [far (fn [id k] (when (contains? (get maps id) k) [id k]))]
                 (into {} (for [[id ps] maps] (as-graph tracker id ps (fn [k] [id k]) far))))})))

(defn- as-noted
  "The places of the current frame, with what was noted on the way."
  [{:keys [places frame positions] :as tracker}]
  (noted-in tracker (get places frame) (first positions)))

(defn context
  "The frames that links join to the current one, itself included. It stays the
  same while the agent goes from one of them to another. nil while lost."
  [{:keys [frame links] :as tracker}]
  (when frame
    (let [beside (reduce (fn [m [[a :as id] {[b] :to}]]
                           (if (link-of tracker id) (-> m (update a (fnil conj #{}) b) (update b (fnil conj #{}) a)) m))
                         {} links)]
      (loop [seen #{frame} front [frame]]
        (if-let [more (seq (remove seen (distinct (mapcat beside front))))] (recur (into seen more) more) seen)))))

(defn- chart-now
  "See `chart`, for things as they stand."
  [{:keys [frame positions outer actions] :as tracker}]
  (if frame
    (when (seq positions)
      (let [places (as-noted tracker) here (when-let [ps (seq (filter #(= frame (:frame %)) positions))] (belief ps places))]
        (when (seq here)
          (let [maps (identity (assoc (select-keys (:places tracker) (mapcat #(context (assoc tracker :frame %)) (distinct (cons frame (map first outer))))) frame places))
                named (fn [id k] (if (= id frame) k [id k]))
                far (fn [id k] (when (contains? (get maps id) k) (named id k)))]
            {:here here :sensed (:sensed tracker) :frames (count maps)
             :outer (for [[id at] outer] (far id (place-key at)))
             :back (filterv #(returns? tracker %) actions)
             :ways (set (filter #(displacement/way? (:learner tracker) %) actions))
             :places (into {} (for [[id ps] maps] (as-graph tracker id ps #(named id %) far)))}))))
    (chart-lost tracker)))

(defn chart
  "The map of the current frame as a graph: `:here` {key probability}, the
  places the agent may be at, what is `:sensed` now, and `:places` {key {:at pose, :sensed
  minicolumns, :next {action key}}}. A place facing another way is another
  entry, and turning leads from one to the other. A blocked action leads back
  to the same place, and one that leads off the map to `:unmapped`. For each
  blocked one, `:perhaps` has {action [key p]}: where it leads if there is no
  wall after all, and how likely that is. `:untried` has {action p} for the
  steps that were never taken: how likely they lead somewhere else. Actions
  that change nothing are left out, unless they do something in frames that
  are connected to places: `:stands` says where the one here stands, and what
  is sensed and where actions lead at each of its places. Places of other frames that links lead to
  have keys [frame key]. While the agent is lost, these are the
  maps of all frames it may be in, and of what it passed since, with keys
  [frame key]. `:outer` are the places where the agent is in the frames around
  this one, the innermost first. The actions in `:back` lead from anywhere to
  the first of them. Those in `:ways` lead into a frame. `:frames` is how many
  maps there are. nil if it does not know yet what its actions do."
  [{:keys [frame positions search] :as tracker}]
  ;; frames connected to places stand as they do for the likeliest position
  (chart-now (stand-as tracker (first (if frame positions (sort-by (comp - double :odds) (:candidates search)))))))

(defn- steps-into
  "The steps of a `chart` by where they lead, as {place [{:from place, :action,
  :cost, :needs}]}. Some are there only while the frame connected to a place
  stands somewhere: `:needs` is that, as [thing place]."
  [{:keys [places]}]
  (let [size (count places)]
    (reduce (fn [m {:keys [to] :as step}] (update m to (fnil conj []) step))
            {}
            (for [[k {:keys [next untried stands]}] places
                  [needs next] (if stands (for [[now {:keys [next]}] (:at stands)] [[(:thing stands) now] next]) [[nil next]])
                  [action to] next
                  :when (not (or (= to k) (= to :unmapped)))]
              {:to to :from k :action action :needs needs
               :cost (+ 1.0 (* size (double (get untried action 0.0))))}))))

(defn route
  "The series of actions that takes the fewest steps to a place where `goal?`
  holds for what is sensed there. Points at the place cells of such places and
  goes from them back to that of the agent, over the connections between
  places, in this frame and any other. Where a connection is there only while
  another frame stands at some place, as the way through a door, that is one
  more place to get to, from where that frame stands now. So of all doors only
  those on the way come into it.

  A step that was never taken may lead somewhere else, and then the agent may
  have to look all over the map, so it counts for more. Starts from where the
  agent most likely is: it need not be sure, as the next step will tell. nil
  if there is no route, or if it does not know at all where it is. An empty
  route means it is there already."
  [tracker goal?]
  (when-let [{:keys [here places outer back] :as chart} (chart tracker)]
    (let [into-place (steps-into chart)
          agent (ffirst (sort-by (fn [[k p]] [(- (double p)) (str k)]) here))
          now (into {} (keep (fn [[_ {:keys [stands]}]] (when stands [(:thing stands) (:now stands)]))) places)
          as-now? (fn [needs] (every? (fn [[thing at]] (= at (now thing))) needs))
          ;; the frames around the agent are left the same way from anywhere in them
          leaving (when (seq back) (into {} (map-indexed (fn [i k] [k (vec (repeat (inc (long i)) (first back)))]) outer)))
          goals (for [[k {:keys [sensed stands]}] (sort-by (comp str key) places)
                      needs (if stands (for [[at {:keys [sensed]}] (:at stands) :when (goal? sensed)] {(:thing stands) at})
                                (when (goal? sensed) [{}]))]
                  [k needs])]
      (loop [front (into (sorted-map) (map-indexed (fn [i [k needs]] [[0.0 i] [k needs ()]])) goals) n (count goals) done #{}]
        (when-let [[[cost _ :as entry] [k needs path]] (first front)]
          (let [front (dissoc front entry)]
            (cond
              (done [k needs]) (recur front n done)
              (= k ::agent) (vec path)
              :else
              (let [{:keys [stands]} (get places k) {:keys [thing leads size]} stands
                    before (concat
                            (when (as-now? needs)
                              (concat (when (= k agent) [[0.0 ::agent {} path]])
                                      (when-let [out (get leaving k)] [[(count out) ::agent {} (into path (reverse out))]])))
                            (for [{:keys [from action cost] [thing at] :needs} (get into-place k)
                                  :when (or (nil? thing) (= at (get needs thing at)))]
                              [cost from (cond-> needs thing (assoc thing at)) (conj path action)])
                            ;; the connected frame is led to where it has to stand
                            (when (contains? needs thing)
                              (for [[action by] leads]
                                [1.0 k (assoc needs thing (mod (- (long (get needs thing)) (long by)) (long size))) (conj path action)])))
                    before (vec (remove (fn [[_ k needs _]] (done [k needs])) before))]
                (recur (into front (map-indexed (fn [i [c k needs path]] [[(+ (double cost) (double c)) (+ n (long i))] [k needs path]])) before)
                       (+ n (count before)) (conj done [k needs]))))))))))
