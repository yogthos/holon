(ns holon.columns.frame
  "One algorithm that is applied again inside of itself.

  A frame has places, knows what actions do between them, and where the agent
  is in it. At a place something is sensed, or the place shows another frame.
  So a frame is all there is: a room, a thing in it, and a part of that thing.

  A step goes from the outside in. If the action is a move in a frame, it
  leads to another place there. If not, it is handed to the frame that the
  place shows, that does the same with it. If there is none, and something
  else is sensed than before, there is one now: the place was no mere feature.

  Several places may show one frame, as both sides of a door do. What is
  sensed in a frame depends on the place in it and on where it is seen from.

  What actions do is learned by each frame from the steps taken in it (see
  `displacement`). Until it knows, its places are only known by what is sensed
  there and by which action led from one to the other. Once it does, they are
  put on its grid.

  Where the agent is belongs to the frame, and stays when it leaves. So a
  thing is expected to be as it was left.

  A frame has one grid. An action that is no move may still lead to another
  place, as stairs do. That place is known by the frame, but has no position
  on its grid. So what is a move elsewhere can be none from there, and is
  handed on like anything else: upstairs is a frame of its own, shown by the
  place where one comes in. As long as the agent is not back there, all it does
  is done in that frame. A function that is called is the same.

  Nothing says which actions are moves in which frame, or which places show
  the same one. Of the ways to see it, a frame takes the one with which it
  would have been surprised least by what it sensed."
  (:require [holon.columns.displacement :as displacement]))

(def defaults
  {:first-fit 48    ; steps after which a frame tries to find out what actions do
   :ahead 1         ; levels of frames inside that are thought through to judge a view. Each thinks for itself later
   :history 2048})  ; and most of them it keeps

(defn make-frame
  "A frame of which nothing is known. `:things` are the frames its places
  show, `:as` says of a place whose frame it shows, if not its own.
  `:home` is where the agent came in."
  ([] (make-frame {}))
  ([opts] {:config (merge defaults opts) :places {} :links {} :things {} :as {} :at nil :home nil :moves nil :inward #{}
           :record [] :steps 0 :next-fit (:first-fit (merge defaults opts))}))

(defn- place-key
  "The name of a place: where it is on the grid, or else its number."
  [at] (if (vector? at) (mapv #(Math/round (* 100.0 (double %))) at) at))

(declare observe)

(defn- seen
  "What is to be sensed at the place `k` of a frame that is seen `from` a
  place of the one around it. nil if that is not known."
  [{:keys [places things]} k from]
  (let [{:keys [looks thing]} (get places k)]
    (if thing
      (let [inner (get things thing)] (seen inner (place-key (:at inner)) [from k]))
      (get looks from))))

(defn- blocked?
  "Whether `action` leads nowhere from here, or nil if it was never tried. The
  innermost place knows best: it may depend on how a thing stands there."
  [{:keys [places things at]} from action]
  (let [k (place-key at) {:keys [thing walls]} (get places k) inner (when thing (blocked? (get things thing) [from k] action))]
    (if (some? inner) inner (get walls [from action]))))

(defn- remember [{:keys [config] :as frame} entry]
  (update frame :record #(let [r (conj % entry) n (long (:history config))]
                           ;; the first one is where the agent came in
                           (if (< (* 2 n) (count r)) (into [(first r)] (take-last n r)) r))))

(defn- note-wall
  "Whether `action` was blocked here. How a thing stands may decide that, so
  the innermost frame is told, and remembers it like what it sensed itself."
  [{:keys [places at] :as frame} from action wall?]
  (let [k (place-key at)]
    (if-let [thing (:thing (get places k))]
      (update-in frame [:things thing] #(-> % (note-wall [from k] action wall?) (remember {:from [from k] :action action :wall? wall?})))
      (assoc-in frame [:places k :walls [from action]] wall?))))

(defn- sensed-in [record] (filterv vector? record))

(defn- move?
  "Whether the action is a move of this frame, wherever the agent is."
  [{:keys [moves]} action]
  (and moves (some? action) (not (displacement/way? moves action)) (some? (displacement/displacement moves action))))

(defn- handed-on?
  "Whether `action` does what it does in the frame that the place shows."
  [{:keys [at places things inward moves] :as frame} action]
  (or (contains? inward action)
      ;; from a place that is not on the grid
      (and (some? moves) (some? at) (not (vector? at))
           (or (move? frame action)
               (when-let [inner (get things (:thing (get places at)))] (not= (:home inner) (place-key (:at inner))))))))

(defn- move-to
  "The place `action` leads to if it is a move in this frame, or nil."
  [{:keys [at moves] :as frame} action]
  (when (and (vector? at) (move? frame action) (not (handed-on? frame action)))
    (let [to (displacement/after moves at action)] (when (not= (place-key to) (place-key at)) to))))

(defn expected
  "What the agent would sense after `action`. nil if that is not known."
  ([frame action] (expected frame action nil))
  ([{:keys [at links moves places things] :as frame} action from]
   (let [k (place-key at) here (get places k) to (move-to frame action) on? (handed-on? frame action) link (when-not on? (get links [k action]))]
     (cond
       (nil? here) nil
       to (if (blocked? frame from action) (seen frame k from) (seen frame (place-key to) from))
       link (seen frame link from)
       (:thing here) (expected (get things (:thing here)) action [from k])
       ;; it does nothing in this frame, and there is no other here
       (or moves on?) (seen frame k from)))))

(defn- sense-at
  "The agent is at the place `at` and senses `sensed` there, after `action` if
  that did not bring it there. What does not look as it did shows a frame."
  [{:keys [config as things moves inward] :as frame} at action sensed from]
  (let [k (place-key at) {:keys [looks thing] :as place} (get-in frame [:places k]) look (get looks from)
        frame (-> frame (assoc :at at) (update :home #(if (some? %) % k)))]
    (cond
      ;; what several places show is no feature of one of them, from the first look
      (or thing (contains? as k))
      (let [id (or thing (get as k))]
        (-> frame
            (assoc-in [:places k] (assoc place :at at :thing id))
            (update-in [:things id] #(observe (or % (make-frame config)) action sensed [from k]))))
      (nil? look) (assoc-in frame [:places k] (-> (assoc place :at at) (assoc-in [:looks from] sensed)))
      (= look sensed) frame
      :else (let [id (get as k k)]
              (-> frame
                  (update-in [:places k] #(-> (dissoc % :looks) (assoc :thing id)))
                  (assoc-in [:things id] (-> (or (get things id) (-> (make-frame config)
                                                                     ;; the first guess is that moves do there what they do here
                                                                     (cond-> (and moves (not (vector? at))) (assoc :moves moves :inward inward))
                                                                     (observe nil look [from k])))
                                             (observe action sensed [from k]))))))))

(defn- recognized
  "The place where `action` led, if it is no move: where it led before, or
  else one that looks like this. One that was never seen from here
  could be it if it is the only one. nil if it is a new place."
  [{:keys [places links at moves] :as frame} action sensed from]
  (let [fits? (fn [k] (when k (let [look (seen frame k from)] (or (nil? look) (= look sensed)))))
        k (place-key at) usual (if action (get links [k action]) (when (some? at) k)) ks (sort-by str (keys places))
        unseen (filter #(nil? (seen frame % from)) ks)]
    (cond (and (some? usual) (fits? usual)) usual
          :else (or (first (filter #(= sensed (seen frame % from)) ks))
                    (when-not (next unseen) (first unseen))))))

(defn- step
  "Where `action` led in this frame."
  [{:keys [at moves places] :as frame} action sensed from]
  (let [k (place-key at) to (move-to frame action) known (seen frame k from)
        ;; no move here, and it did something: it may be known where that leads
        leaps? (and (nil? to) (not (and (some? at) (handed-on? frame action)))
                    (or (nil? moves) (nil? at) (and (some? action) (not= sensed known))))]
    (cond
      leaps?
      (let [there (recognized frame action sensed from)
            to (cond (some? there) (:at (get places there))
                     (and moves (empty? places)) (displacement/origin moves)
                     :else (count places))]
        (cond-> (sense-at frame to nil sensed from)
          (and action (some? at)) (assoc-in [:links [k action]] (place-key to))))

      (nil? to) (sense-at frame at action sensed from)

      ;; nothing changed, and that is not what is there: the way is blocked
      (and (= sensed known) (not= sensed (seen frame (place-key to) from))) (note-wall frame from action true)

      :else (-> (note-wall frame from action false) (sense-at to nil sensed from)))))

(def ^:private hit "How sure a frame is of what it expects." 0.97)

(defn- vocabulary [record] (double (inc (count (set (map second (sensed-in record)))))))

(defn- unavoidable
  "How surprised a frame is at least, however it is seen: nothing can be
  expected that was never sensed before."
  [{:keys [record]}]
  (let [record (sensed-in record) new (count (set (map rest record)))]
    (+ (* new (Math/log (vocabulary record))) (* (- (count record) new) (- (Math/log hit))))))

(defn- replayed
  "The frame, had it been seen like this from the start, and how surprising
  what it sensed would have been then: the sum of -log p. What it has no place
  for yet could be anything it knows. A map that has to learn the same thing
  more than once is surprised more often. A view that was surprised more than
  `enough` is given up, and taken to go on like that."
  [{:keys [record] :as frame} {:keys [moves inward as]} enough]
  (let [unknown (Math/log (vocabulary record)) wrong (- unknown (Math/log (- 1.0 (double hit)))) right (- (Math/log hit))
        steps (count (sensed-in record))]
    (loop [f (assoc frame :moves moves :inward inward :as (or as {}) :places {} :links {} :things {} :at nil :home nil)
           surprise 0.0 n 0 [entry & more] record]
      (cond
        (nil? entry) [f surprise]
        (map? entry) (recur (note-wall f (:from entry) (:action entry) (:wall? entry)) surprise n more)
        (and enough (< (double enough) surprise)) [f (/ (* surprise steps) n)]
        :else (let [[action sensed from] entry
                    guess (if action (expected f action from) (seen f (place-key (:at f)) from))]
                (recur (step f action sensed from)
                       (+ surprise (cond (nil? guess) unknown (= guess sensed) right :else wrong))
                       (inc n) more))))))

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

(defn- least [seen] (when (seq seen) (apply min-key :surprise seen)))

(defn- divisions
  "Ways to divide the actions into moves of this frame and those handed on,
  each tried. One group after the other goes, down to none: that two have to
  go may only show when both have. Begins with all of them, with what is
  believed now, and with what seems to move here taken for the inside instead
  of the outside. The same without a grid, and what that finds with one."
  [{:keys [record] :as frame} try-it]
  (let [record (sensed-in record) actions (distinct (keep first (rest record)))
        ;; What is done inside of a place leaves the agent there. So what it
        ;; sensed before and after are faces of one place, and the path goes on.
        path (fn [inward]
               (let [face (fn [[_ s from]] [from s])
                     same (reduce (fn [same [before [action :as after]]]
                                    (let [a (get same (face before) (face before)) b (get same (face after) (face after))]
                                      (if (or (= a b) (not (contains? inward action))) same
                                          (assoc (update-vals same #(if (= b %) a %)) (face before) a (face after) a a a b a))))
                                  {} (partition 2 1 record))]
                 (into [] (comp (remove #(contains? inward (first %))) (map (fn [entry] [(first entry) (get same (face entry) (face entry))]))) record)))
        judge (memoize (fn [inward]
                         ;; also whether some actions change what others do is a way to see it
                         (let [path (path inward) sensed (mapv second path)
                               done (mapv #(if-some [a (first %)] a ::displacement/gap) (rest path))]
                         (least (for [rings [0 (:rings displacement/defaults)]
                                      :let [moves (displacement/fit sensed done {:rings rings})]
                                      :when (and moves (or (zero? rings) (displacement/oriented? moves)))]
                                  (try-it {:moves moves :inward inward}))))))
        others (fn [{:keys [moves inward]}] (sort-by str (remove (into (set inward) (reduce into #{} (along moves))) actions)))
        thinned (fn [inward]
                  (loop [now (judge inward) tried []]
                    (if (nil? now)
                      tried
                      (recur (least (keep #(judge (into (:inward now) %)) (concat (along (:moves now)) (map hash-set (others now))))) (conj tried now)))))
        all (thinned #{})
        loose (loop [now (try-it {:moves nil :inward #{}}) left (set actions) tried []]
            (let [other (when (next left) (least (map #(try-it {:moves nil :inward (conj (:inward now) %)}) (sort-by str left))))]
              (if (and other (< (double (:surprise other)) (double (:surprise now))))
                (recur other (reduce disj left (:inward other)) (conj tried now))
                (conj tried now))))]
    (concat all (mapcat #(thinned (into (:inward %) (others %))) (take 1 all)) (thinned (:inward frame)) (mapcat thinned (distinct (map #(reduce into #{} (along (:moves %))) all)))
            (mapcat (comp thinned :inward) loose) loose)))

(defn- view-of [seen] (select-keys seen [:moves :inward :as]))

(defn- shared
  "Lets two of the frames that places show be the same, one pair after the
  other, as long as that would have been less surprising."
  [{:keys [as frame] :as best} try-it]
  (let [ids (sort-by str (keys (:things frame)))
        other (least (for [a ids b ids :when (neg? (compare (str a) (str b)))]
                       (try-it (assoc (view-of best) :as (assoc (update-vals (or as {}) #(if (= b %) a %)) a a b a)))))]
    (if (and other (< (double (:surprise other)) (double (:surprise best)))) (recur other try-it) best)))

(declare best-view)

(defn- gain
  "How much less surprised the frame is with its best view. `known` holds what
  was found before: the same steps are the same frame, wherever it is seen from."
  [{:keys [record] :as frame} ahead known]
  (let [froms (zipmap (distinct (map #(if (map? %) (:from %) (nth % 2)) record)) (range))
        k [ahead (view-of frame) (mapv #(if (map? %) (update % :from froms) (update % 2 froms)) record)]]
    (or (get @known k) (let [g (:gain (best-view frame ahead known))] (swap! known assoc k g) g))))

(defn- best-view
  "The way to see this frame with which it would have been surprised least,
  and `:gain`, how much less than with the present one. The frames in it count
  with their own best view: what a thing is in itself must not speak against
  the way it was told apart from what is around it."
  [{:keys [record] :as frame} ahead known]
  (let [try-it (fn [view enough] (let [[f surprise] (replayed (assoc-in frame [:config :trying?] true) view enough)] (assoc view :frame f :surprise surprise)))
        now (try-it (view-of frame) nil)
        ;; to tell things apart has to be better than not to, by what it takes to say how
        plain (:surprise (try-it {:moves nil :inward #{}} nil))
        named (Math/log (inc (count (set (map first (sensed-in record))))))
        try-it (memoize #(try-it % plain))
        inner (fn [seen] (when (pos? (long ahead)) (filter #(<= (long (:first-fit (:config %))) (long (:steps %))) (vals (:things (:frame seen))))))
        at-best (fn [seen] (reduce - (:surprise seen) (map #(- (double (second (replayed % (view-of %) nil))) (unavoidable %)) (inner seen))))
        views (distinct (cons now (divisions frame try-it)))
        deep (fn [seen] (assoc seen :deep (reduce - (:surprise seen) (map #(gain % (dec (long ahead)) known) (inner seen)))))
        best (reduce (fn [best seen]
                       (if (and best (<= (double (:deep best)) (double (at-best seen))))
                         best
                         (let [seen (deep seen)] (if (and best (<= (double (:deep best)) (double (:deep seen)))) best seen))))
                     nil (sort-by :surprise (filter #(<= (+ (double (:surprise %)) (* (count (:inward %)) named)) (double plain)) views)))
        together (shared best try-it)]
    (assoc together :gain (- (double (:surprise now)) (- (double (:deep best)) (- (double (:surprise best)) (double (:surprise together))))))))

(defn- understand
  "Now and then, sees whether the steps so far would have been less surprising
  if things were seen another way."
  [{:keys [steps next-fit config] :as frame}]
  (if (or (:trying? config) (< (long steps) (long next-fit)))
    frame
    (assoc (first (replayed frame (best-view frame (:ahead config) (atom {})) nil)) :next-fit (* 2 (long next-fit)))))

(defn observe
  "`action` led to `sensed`. Without an action the agent just came here, and
  may find it as it was or not. `from` is the place of the frame around this
  one from which it is seen."
  ([frame action sensed] (observe frame action sensed nil))
  ([frame action sensed from]
   (-> frame
       (step action sensed from)
       (remember [action sensed from])
       (update :steps inc)
       understand)))

(defn outline
  "The frame as places and the frames they show, `:shown-at` how many."
  [{:keys [places moves things]}]
  {:places (count places) :dimensions (:dimensions moves)
   :inside (vec (for [[id thing] (sort-by (comp str key) things)]
                  (assoc (outline thing) :shown-at (count (filter #(= id (:thing %)) (vals places))))))})
