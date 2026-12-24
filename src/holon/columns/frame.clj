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

  What a step did is often open: it was blocked, or led to a place that looks
  the same, one that is known or a new one. So a step has several outcomes,
  each a frame of its own with how surprising it is, and those that stay
  likely are kept side by side (`:rivals`). Being lost is nothing else: a step
  of which nothing is known. What is sensed next decides. That whole maps
  compete and not only positions is from Ranganathan and Dellaert (2006), that
  one look stands for several places from George et al. (2021).

  Nothing says which actions are moves in which frame, or which places show
  the same one. Of the ways to see it, a frame takes the one with which it
  would have been surprised least by what it sensed."
  (:require [holon.columns.displacement :as displacement]
            [holon.columns.looks :as looks]
            [holon.free-energy :as fe]))

(def defaults
  {:first-fit 48    ; steps after which a frame tries to find out what actions do
   :rivals 8        ; most outcomes that are kept side by side
   :margin 12.0     ; and how much more surprising than the best they may be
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

(declare outcomes)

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

(defn- added [{:keys [config]} kept entry]
  (let [kept (conj kept entry) n (long (:history config))]
    ;; the first one is where the agent came in
    (if (< (* 2 n) (count kept)) (into [(first kept)] (take-last n kept)) kept)))

(defn- remember [frame entry] (update frame :record #(added frame % entry)))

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

(defn- guess
  "What the agent would sense after `action`, if the frame is right. nil if
  that is not known."
  [{:keys [at links moves places things] :as frame} action from]
  (let [k (place-key at) here (get places k) to (move-to frame action) on? (handed-on? frame action) link (when-not on? (get links [k action]))]
    (cond
      (nil? here) nil
      to (if (blocked? frame from action) (seen frame k from) (seen frame (place-key to) from))
      link (seen frame link from)
      (:thing here) (guess (get things (:thing here)) action [from k])
      ;; it does nothing in this frame, and there is no other here
      (or moves on?) (seen frame k from))))

(def ^:private hit "How sure a frame is of what it knows." 0.97)

(defn- cost ^double [p] (- (Math/log (double p))))

(defn- vocabulary [record] (double (inc (count (set (map second (sensed-in record)))))))

(defn- unavoidable
  "How surprised a frame is at least, however it is seen: nothing can be
  expected that was never sensed before."
  [{:keys [record]}]
  (let [record (sensed-in record) new (count (set (map (fn [[_ look from]] [look from]) record)))]
    (+ (* new (Math/log (vocabulary record))) (* (- (count record) new) (- (Math/log hit))))))

(defn- further
  "The outcomes that `more` finds, a function of the memory, each `c` more
  surprising. All that comes of it is at least as surprising as that. So what
  is beyond the `:limit`, where nothing is kept any more, is not looked for."
  [c {:keys [limit] :as memory} more]
  (let [c (double c) left (- (double limit) c)]
    (when (<= -1.0e-6 left) (map (fn [[frame c']] [frame (+ c (double c'))]) (more (assoc memory :limit left))))))

(defn- weigh [p memory more] (further (cost p) memory more))

(defn- everything
  "The frames in `things`, and those in them."
  [things] (mapcat (fn [thing] (cons thing (everything (vals (:things thing))))) things))

(defn- kinds
  "Of the frames that are known, one of each kind, the one known best. None is
  of a kind that it is a part of."
  [known part-of]
  (->> (everything known) (remove #(contains? part-of (:kind %))) (group-by :kind)
       (sort-by (comp str key)) (map (fn [[_ alike]] (apply max-key :steps alike)))))

(defn- seen-from
  "All places a frame was seen from."
  [{:keys [places things]}]
  (into (set (mapcat (comp keys :looks) (vals places)))
        ;; what is in it was seen from a place of it, seen from there
        (comp (mapcat seen-from) (map first)) (vals things)))

(defn- history
  "All that is remembered of a frame, first of all what it has from the one it
  is like."
  [{:keys [before record]}] (if before (into @before record) record))

(defn- brought
  "What is known of a frame that was seen `from` somewhere, for another one
  like it that is seen from `to`."
  [frame from to]
  (let [now (fn now [x] (cond (= x from) to (vector? x) (let [[outer k] x outer' (now outer)] (when (some? outer') [outer' k]))))
        bring (fn bring [{:keys [places things] :as frame}]
                (assoc frame
                       :places (update-vals places (fn [place] (-> place
                                                                   (update :looks #(into {} (keep (fn [[x look]] (when-let [x (now x)] [x look]))) %))
                                                                   (update :walls #(into {} (keep (fn [[[x a] wall?]] (when-let [x (now x)] [[x a] wall?]))) %)))))
                       :things (update-vals things bring)
                       :before (delay (mapv #(if (map? %) (update % :from (fn [x] (or (now x) x))) (update % 2 (fn [x] (or (now x) x)))) (history frame)))
                       :record []))]
    (bring frame)))

(defn- looks-like?
  "Whether a frame shows `look` somewhere, from wherever it is seen."
  [{:keys [places things]} look]
  (or (some (fn [place] (some #(= look %) (vals (:looks place)))) (vals places)) (some #(looks-like? % look) (vals things))))

(defn- another
  "The frames `known` that look like `look` at some place, brought to where the
  agent sees that `from`, as [frame cost]. It may stand anywhere else than the
  one it is like: it has a state of its own."
  [known look from]
  (for [known known :when (looks-like? known look)
        x (sort-by str (seen-from known))
        :let [ks (filter #(= look (seen known % x)) (sort-by str (keys (:places known))))]
        k ks]
    [(-> (brought known x from) (assoc :at (get-in known [:places k :at])) (remember [nil look from nil]) (assoc :next-fit (* 2 (max (long (:next-fit known)) (long (:steps known))))))
     (Math/log (max 1 (count (:places known))))]))

(defn- misread
  "How much more surprising it is that the look is `look` and not the `sensed`
  one it was taken for. nil if that is out of the question."
  [{:keys [doubts]} look sensed] (if (= look sensed) 0.0 (get doubts look)))

(defn- sense-at
  "The outcomes if the agent is at the place `at` and senses `sensed` there,
  after `action` if that did not bring it there. What was never sensed there
  is as surprising as anything new (`:unknown`), unless it is another one of
  the frames that are `:known`. What does not look as it did shows a frame."
  [{:keys [config as places things moves inward] :as frame} at action sensed from {:keys [unknown known part-of] :as memory}]
  (let [k (place-key at) {:keys [looks thing] :as place} (get places k) look (get looks from)
        frame (-> frame (assoc :at at) (update :home #(if (some? %) % k)))
        fresh #(cond-> (assoc (make-frame config) :kind [from k])
                 ;; the first guess is that moves do there what they do here
                 (and moves (not (vector? at))) (assoc :moves moves :inward inward))
        shows (fn [id inner] (-> frame (assoc-in [:places k] (-> (dissoc place :looks) (assoc :at at :thing id))) (assoc-in [:things id] inner)))
        within (fn [id inner memory]
                 (for [[inner c] (outcomes inner action sensed [from k] (assoc memory :known (into (vec known) (vals (dissoc things id))) :part-of (conj (or part-of #{}) (:kind inner))))]
                   [(shows id inner) c]))
        like (fn [look] (let [known (into (vec known) (vals things))]
                          (when (some #(looks-like? % look) known) (another (kinds known (or part-of #{})) look [from k]))))]
    (cond
      ;; what several places show is no feature of one of them, from the first look
      (or thing (contains? as k)) (let [id (or thing (get as k))] (within id (or (get things id) (fresh)) memory))
      (nil? look) (let [others (like sensed) plain [[(assoc-in frame [:places k] (-> (assoc place :at at) (assoc-in [:looks from] sensed))) unknown]]]
                    (if (empty? others)
                      plain
                      (let [n (count (everything (vals things))) p (/ (inc n) (+ 2.0 n (count places)))]
                        (concat (weigh (- 1.0 p) memory (constantly plain)) (for [[inner c] others] [(shows k inner) (+ (double c) (cost (/ p (max 1 n))))])))))
      (= look sensed) [[frame (cost hit)]]
      :else (let [others (like look) p (/ (- 1.0 (double hit)) (inc (count others)))
                  ;; if a thing is there, it is because this was not the same look
                  sure (update memory :doubts dissoc look)]
              (concat (when-let [more (misread memory look sensed)] [[frame (+ (double more) (cost hit))]])
                      (weigh p sure #(within k (ffirst (outcomes (fresh) nil look [from k] (assoc % :limit ##Inf))) %))
                      (mapcat (fn [[inner c]] (further (+ (double c) (cost p)) sure #(within k inner %))) others))))))

(defn- outcomes
  "All that may have happened if `action` led to `sensed`, as [frame cost].
  Without an action nothing is known but what is sensed: the agent may still
  be where it was, or anywhere."
  [{:keys [at moves places links] :as frame} action sensed from memory]
  (let [k (place-key at) to (move-to frame action) here (when (some? at) (seen frame k from))
        fits? (fn [k] (let [look (seen frame k from)] (or (nil? look) (misread memory look sensed))))]
    (for [[f c] (cond
                  (nil? at) (sense-at frame (if moves (displacement/origin moves) 0) nil sensed from memory)

                  to (let [wall? (blocked? frame from action) p (case wall? true hit false (- 1.0 (double hit)) 0.5)]
                       (concat (weigh (- 1.0 (double p)) memory #(sense-at (note-wall frame from action false) to nil sensed from %))
                               (when-let [more (when (some? here) (misread memory here sensed))] (weigh p memory (constantly [[(note-wall frame from action true) (+ (double more) (cost hit))]])))))

                  (and action (handed-on? frame action)) (sense-at frame at action sensed from memory)

                  :else
                  (let [link (when action (get links [k action])) usual (cond (some? link) link (or moves (nil? action)) k)
                        usual? (and (some? usual) (fits? usual))
                        other (/ (if (some? usual) (- 1.0 (double hit)) 1.0) (inc (count places)))
                        go (fn [k'] (cond-> (assoc frame :at (get-in places [k' :at] k')) action (assoc-in [:links [k action]] k')))]
                    (concat
                     (when usual? (weigh hit memory #(sense-at frame (get-in places [usual :at]) (when (nil? link) action) sensed from %)))
                     (for [k' (sort-by str (keys places)) :when (and (not= k' usual) (fits? k')) o (weigh other memory #(sense-at (go k') (get-in places [k' :at]) nil sensed from %))] o)
                     (let [k' (count places)] (weigh other memory #(sense-at (go k') k' nil sensed from %))))))]
      [(-> f (remember [action sensed from (:doubts memory)]) (update :steps inc)) c])))

(defn- likely
  "The outcomes that are kept, the best one first."
  [{:keys [rivals margin]} outcomes]
  (let [sorted (sort-by second outcomes) most (+ (double (second (first sorted))) (double margin))]
    (vec (take rivals (take-while #(<= (double (second %)) most) sorted)))))

(defn- together
  "How surprising it is that one of the outcomes happened: their free energy."
  ^double [outcomes]
  (- (double (fe/log-sum-exp (map (comp - second) outcomes)))))

(defn- unlearned
  "The frame as it was `before`, only that the agent is where it is `after`."
  [before after]
  (assoc before :at (:at after)
         :things (into {} (map (fn [[id thing]] [id (if-let [now (get-in after [:things id])] (unlearned thing now) thing)])) (:things before))))

(defn- whereat
  "The place of the agent in the frame, in the one that shows, and so on."
  [{:keys [at places things]}]
  (let [k (place-key at) thing (:thing (get places k))] (if thing (into [k] (whereat (get things thing))) [k])))

(defn- next-outcomes [{:keys [rivals margin] :as config} believed [action sensed from doubts] unknown learn?]
  (reduce (fn [kept [frame c]]
            (let [limit (if (empty? kept) ##Inf
                            (min (+ (double (second (first kept))) (double margin)) (if (< (count kept) (long rivals)) ##Inf (double (second (peek kept))))))]
              (likely config (concat kept (further c {:unknown unknown :doubts doubts :limit limit}
                                                   #(for [[f c'] (outcomes frame action sensed from %)] [(if learn? (update f :trail #(added f (or % []) (whereat f))) (unlearned frame f)) c']))))))
          [] believed))

(defn- price
  "What it takes to say what a view claims: which actions belong to the frames
  inside, how far each of the others leads in every dimension and orientation,
  and which places show the same as another. Of two views that explain as much, the simpler one is better."
  [{:keys [record]} {:keys [moves inward as]} places]
  (+ (* (count (remove (fn [[a b]] (= a b)) as)) (Math/log (max 1 places)))
  (* (Math/log (inc (count (set (map first (sensed-in record))))))
     (+ (count inward)
        (* (long (or (:dimensions moves) 0)) (count (remove (fn [[_ v]] (every? #(< (Math/abs (double %)) 0.01) v)) (:displacements moves))))))))

(defn- replayed
  "The frame, had it been seen like this from the start, with its `:rivals`,
  and how surprising what it sensed would have been then: the sum of -log p. A
  map that has to learn the same thing more than once is surprised more often.
  A view that was surprised more than `enough` is given up, and taken to go on
  like that."
  [{:keys [config record] :as frame} {:keys [moves inward as]} enough]
  (let [unknown (Math/log (vocabulary record)) steps (count (sensed-in record))]
    (loop [believed [[(assoc frame :moves moves :inward inward :as (or as {}) :places {} :links {} :things {} :at nil :home nil :record [] :trail [] :steps 0 :rivals nil) 0.0]]
           n 0 [entry & more] record]
      (let [surprise (together believed)]
        (cond
          (nil? entry) [(assoc (ffirst believed) :record record :steps (:steps frame) :rivals believed) surprise]
          (map? entry) (recur (mapv (fn [[f c]] [(remember (note-wall f (:from entry) (:action entry) (:wall? entry)) entry) c]) believed) n more)
          (and enough (< (double enough) surprise)) [(ffirst believed) (/ (* surprise steps) n)]
          :else (recur (next-outcomes config believed entry unknown true) (inc n) more))))))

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
  (let [try-it (fn [view enough] (let [[f surprise] (replayed frame view enough)] (assoc view :frame f :surprise (+ (double surprise) (double (price frame view (count (:places f))))))))
        now (try-it (view-of frame) nil)
        ;; to tell things apart has to be better than not to
        plain (:surprise (try-it {:moves nil :inward #{}} nil))
        try-it (memoize #(try-it % plain))
        inner (fn [seen] (when (pos? (long ahead)) (filter #(<= (long (:first-fit (:config %))) (count (:record %))) (vals (:things (:frame seen))))))
        at-best (fn [seen] (reduce - (:surprise seen) (map #(- (+ (double (second (replayed % (view-of %) nil))) (double (price % (view-of %) (count (:places %))))) (unavoidable %)) (inner seen))))
        views (distinct (cons now (divisions frame try-it)))
        deep (fn [seen] (assoc seen :deep (reduce - (:surprise seen) (map #(gain % (dec (long ahead)) known) (inner seen)))))
        best (reduce (fn [best seen]
                       (if (and best (<= (double (:deep best)) (double (at-best seen))))
                         best
                         (let [seen (deep seen)] (if (and best (<= (double (:deep best)) (double (:deep seen)))) best seen))))
                     nil (sort-by :surprise (filter #(<= (double (:surprise %)) (double plain)) views)))
        together (shared best try-it)]
    (assoc together :gain (- (double (:surprise now)) (- (double (:deep best)) (- (double (:surprise best)) (double (:surprise together))))))))

(defn- understand
  "Now and then, sees whether the steps so far would have been less surprising
  if things were seen another way. The frames in it do the same."
  [{:keys [steps next-fit config] :as frame}]
  (let [due? (<= (long next-fit) (long steps))
        frame (if due? (-> frame (assoc :record (history frame)) (dissoc :before)) frame)
        frame (if due? (assoc (merge (select-keys frame [:sensed :known :sensations]) (first (replayed frame (best-view frame (:ahead config) (atom {})) nil))) :next-fit (* 2 (long steps))) frame)
        inner (update-vals (:things frame) #(dissoc (understand %) :rivals))]
    (cond-> (assoc frame :things inner)
      (:rivals frame) (update :rivals (fn [[[f c] & others]] (into [[(assoc f :things inner :next-fit (:next-fit frame)) c]] (map (fn [[f c]] [(assoc f :next-fit (:next-fit frame)) c])) others))))))

(defn expected
  "What the agent would sense after `action`: what most of what it believes
  speaks for. nil if that is not known."
  [{:keys [rivals known]} action]
  (when (seq rivals)
    (let [votes (reduce (fn [votes [look p]] (update votes look (fnil + 0.0) p)) {}
                        (map (fn [[f _] p] [(guess f action nil) p]) rivals (fe/belief (map (comp - second) rivals))))
          [look p] (apply max-key val votes)]
      (when (< 0.5 (double p)) (looks/pattern known look)))))

(defn- think-again
  "`understand`, but before that it goes through what it sensed once more: what
  it took for different looks may be one, or the other way round."
  [{:keys [next-fit steps known sensations record config] :as frame}]
  (if (< (long steps) (long next-fit))
    (understand frame)
    (let [[known names] (looks/reconsider known sensations (mapv second record) (mapv first (:trail frame)))]
      (understand (assoc frame :known known :record (mapv (fn [[action _ from] sensed look] [action look from (looks/doubts (looks/surprises known sensed) look (:margin config))]) record sensations names))))))

(defn observe
  "`action` led to `sensed`, the inputs that are active. Without an action
  nothing is known of how the agent came here. If it is not to `learn?` it only
  finds out where it is.

  No two sensations need to be the same. The frame goes by the look that is
  behind them (see `looks`)."
  ([frame action sensed] (observe frame action sensed true))
  ([{:keys [config rivals known sensations] :or {known looks/nothing sensations []} :as frame} action sensed learn?]
   (let [costs (looks/surprises known sensed) alone (looks/recognize costs) look (if (= :new alone) (:next known) alone) doubts (looks/doubts costs look (:margin config))
         believed (next-outcomes config (or rivals [[frame 0.0]]) [action look nil doubts] (Math/log (+ (if (= :new alone) 2 1) (count (:looks known)))) learn?)
         least (double (second (first believed)))
         ;; it is what is to be seen where the agent is, if it can be that
         best (ffirst believed) there (seen best (place-key (:at best)) nil) look (if (contains? doubts there) there look)
         believed (if learn? (mapv (fn [[f c]] [(update f :record #(conj (pop %) (assoc (peek %) 1 look))) c]) believed) believed)
         known' (if learn? (first (looks/learn known sensed (if (= look (:next known)) :new look))) known)]
     (-> (ffirst believed)
         (assoc :rivals (mapv (fn [[f c]] [f (- (double c) least)]) believed) :sensed sensed :known known'
                :sensations (if learn? (added frame sensations sensed) sensations))
         (cond-> learn? think-again)))))

;; ------------------------------------------------------------------- thinking

(defn- imagined
  "The frame after `action`, as far as is known, without doing it: as
  {:frame, :wall how likely it is blocked}. nil if it is not known where that
  leads. It is the same step as a real one, only that nothing is sensed."
  [{:keys [at places links things moves] :as frame} action from]
  (let [k (place-key at) {:keys [thing]} (get places k) to (move-to frame action)
        on? (handed-on? frame action) link (when-not on? (get links [k action]))]
    (cond
      to {:frame (assoc frame :at to) :wall (case (blocked? frame from action) true 1.0 false 0.0 0.5)}
      link {:frame (assoc frame :at (get-in places [link :at])) :wall 0.0}
      thing (when-let [step (imagined (get things thing) action [from k])] (update step :frame #(assoc-in frame [:things thing] %)))
      (or moves on?) {:frame frame :wall 0.0})))

(defn- known? [{:keys [at places things]}]
  (when-let [{:keys [thing]} (get places (place-key at))] (or (nil? thing) (known? (get things thing)))))

(defn- arrived
  "`imagined` when it is thought of from `frame`: what is at other places than
  where something was done is as it is now, or else every way that all things
  together may stand would be a place of its own."
  [{:keys [places things] :as frame} before after]
  (let [thing #(:thing (get places (place-key (:at %)))) id (thing after)]
    (if (= id (thing before)) after (assoc after :things things))))

(defn- graph
  "All places of a frame, and those in the frames they show, with where every
  one of `actions` leads: {place {:at :sensed :next :perhaps :untried}}."
  [{:keys [places] :as frame} actions named]
  (loop [[here & more] (map #(assoc frame :at (:at %)) (vals places)) done {}]
    (cond
      (nil? here) done
      (contains? done (named (whereat here))) (recur more done)
      :else
      (let [me (named (whereat here))
            steps (map (fn [a] (if-let [{:keys [wall] :as step} (imagined here a nil)] [a (arrived frame here (:frame step)) (double wall)] [a nil 0.0])) actions)
            leads (fn [f] (if (and f (known? f)) (named (whereat f)) :unmapped))]
        (recur (into more (keep (fn [[_ f _]] (when (and f (known? f)) f)) steps))
               (assoc done me {:at (:at here) :sensed (seen here (place-key (:at here)) nil)
                               :next (into {} (map (fn [[a f wall]] [a (if (= 1.0 wall) me (leads f))])) steps)
                               ;; a step never taken, onto what is known: a wall may be there
                               :untried (into {} (keep (fn [[a f wall]] (when (= 0.5 wall) [a (if (and f (known? f)) 0.0 0.5)]))) steps)}))))))

(defn- believed
  "Every possibility that is still open with how likely it is, best first."
  [{:keys [rivals]}]
  (when (seq rivals) (filter #(< 0.01 (double (second %))) (map vector (map first rivals) (fe/belief (map (comp - second) rivals))))))

(defn located? [frame] (let [[[_ p]] (believed frame)] (boolean (and p (< 0.95 (double p))))))

(defn whereabouts
  "All frames the agent is in, from the smallest to the largest. nil while it
  does not know where it is."
  [frame]
  (when (located? frame)
    (loop [{:keys [at places things]} (ffirst (believed frame)) path [:world] all (list [:world])]
      (if-let [thing (:thing (get places (place-key at)))]
        (let [path (conj path thing)] (recur (get things thing) path (conj all path)))
        all))))

(defn chart
  "What it knows as a graph to plan on: `:here` {place probability}, what is
  `:sensed`, and all `:places` (see `graph`), of every possibility that is
  still open. nil without a grid: planning on nothing but the ways it has gone
  made one world better and another one much worse, and it is not known why."
  [{:keys [record known] :as frame}]
  (let [open (filter (comp known? first) (believed frame)) one? (= 1 (count open)) actions (distinct (keep first (sensed-in record)))]
    (when (and (seq open) (:moves (ffirst open)))
      (let [named (fn [i] (fn [path] (let [k (if (next path) path (first path))] (if one? k [i k]))))]
        {:here (into {} (map-indexed (fn [i [f p]] [((named i) (whereat f)) p]) open))
         :sensed (:sensed frame) :frames (count open) :outer () :back [] :ways #{}
         :places (into {} (comp (mapcat (fn [[i [f _]]] (graph f actions (named i)))) (map (fn [[k place]] [k (update place :sensed #(looks/pattern known %))]))) (map-indexed vector open))}))))

(defn outline
  "The frame as places and the frames they show, `:shown-at` how many."
  [{:keys [places moves things]}]
  {:places (count places) :dimensions (:dimensions moves)
   :inside (vec (for [[id thing] (sort-by (comp str key) things)]
                  (assoc (outline thing) :shown-at (count (filter #(= id (:thing %)) (vals places))))))})
