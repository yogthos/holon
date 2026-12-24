(ns holon.columns.nested-frames-test
  "What frames within frames have to do, whatever they describe.

  Every world here is the same kind of thing: frames with places, and moves
  that lead from place to place. A state is a stack of [frame place], the
  innermost first. The tracker is told neither which world it is in, nor what
  its actions do: they are numbers, dealt out anew for every seed. If one of
  these worlds needs a rule of its own, the design is wrong."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-tracker :as ft]
            [holon.rng :as rng]))

;; ---------------------------------------------------------------- worlds

(defn- one-of [r xs] (nth xs (rng/next-int! r (count xs))))

(def ^:private plane {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})
(def ^:private line {:a [2] :b [-2] :c [1] :d [-1]})

(defn- grid [w h] (for [x (range w) y (range h)] [x y]))

(defn- side-by-side
  "Four rooms of 4 x 4 in a square, with one door in each shared wall."
  [r]
  (into {} (mapcat (fn [[f a g]]
                     (let [k (rng/next-int! r 4)
                           [p q] (if (= a :c) [[3 k] [0 k]] [[k 3] [k 0]])]
                       [[[f p a] [g q]] [[g q ({:c :d :a :b} a)] [f p]]]))
                   [[0 :c 1] [2 :c 3] [0 :a 2] [1 :a 3]])))

(defn- anywhere
  "The same, but doors come out anywhere, as if the rooms did not lie next to
  each other."
  [r]
  (let [some-place #(vector (rng/next-int! r 4) (rng/next-int! r 4))]
    (into {} (mapcat (fn [f] [[[f [3 (rng/next-int! r 4)] :c] [(mod (inc f) 4) (some-place)]]
                              [[f [(rng/next-int! r 4) 3] :a] [(mod (+ f 3) 4) (some-place)]]])
                     (range 4)))))

(defn- world
  "`:places` and `:moves` of each frame, `:doors` {[frame place action] state}
  that lead from one frame to another by a move, and `:holds` {[frame place]
  state}, the frames that can be entered at a place, and left again."
  [kind r]
  (let [four (vec (repeat 4 {:places (grid 4 4) :moves plane}))
        pick (fn [frames f] (one-of r (vec (:places (frames f)))))
        holds (fn [frames pairs] (into {} (for [[f g] pairs] [[f (pick frames f)] [g (pick frames g)]])))]
    (case kind
      :house {:frames four :doors (side-by-side r)}
      :anywhere {:frames four :doors (anywhere r)}
      :open {:frames [{:places (grid 8 8) :moves plane}]}
      ;; a table with things on it, two of which hold the same thing
      :things {:frames four :holds (holds four [[0 1] [0 2] [1 3] [2 3]])}
      ;; functions are lines of steps. Two of them call the third
      :calls (let [frames (vec (for [n [12 10 14]] {:places (map vector (range n)) :moves line}))]
               {:frames frames :holds (holds frames [[0 1] [0 2] [1 2]])})
      ;; a plane that holds a line, which can be entered at four places. With
      ;; one, the agent would hardly ever be on the line, and could not learn it
      :mixed (let [frames [{:places (grid 4 4) :moves plane} {:places (map vector (range 14)) :moves line}]]
               {:frames frames :holds (holds frames (repeat 4 [0 1]))}))))

(defn- go
  "Where `action` leads from a state."
  [{:keys [frames doors holds]} [[f p :as here] & outer :as at] action]
  (case action
    :in (if-let [to (get holds here)] (cons to at) at)
    :out (or outer at)
    (if-let [to (get doors [f p action])]
      (cons to outer)
      (let [{:keys [places moves]} (frames f) q (mapv + p (moves action))]
        (if (some #{q} places) (cons [f q] outer) at)))))

;; ---------------------------------------------------------------- a life

(defn- live
  "An agent acting at random. Gives the tracker, the state it was in at each
  time, and for each step what it did and whether it knew its place after."
  [kind seed {:keys [steps rare] :or {steps 3000 rare 1}}]
  (let [r (rng/make-rng seed)
        {:keys [frames holds] :as w} (world kind r)
        looks (vec (repeatedly 60 #(vec (sort (rng/sample-indices r 150 10)))))
        shown (into {} (for [[f {:keys [places]}] (map-indexed vector frames) p places] [[f p] (looks (rng/next-int! r 60))]))
        see #(shown (first %))
        ;; moves come up `rare` times as often as the other actions
        actions (into (vec (mapcat #(repeat rare %) [:a :b :c :d])) (when holds [:in :out]))
        names (zipmap (distinct actions) (map #(+ 100 (long %)) (sort-by (fn [_] (rng/next-double! r)) (range (count (distinct actions))))))
        start (list [0 (first (:places (frames 0)))])
        t0 (ft/observe (ft/make-tracker) nil (see start))]
    (loop [i 0 at start t t0 was {(:now t0) (first start)} log []]
      (if (= i steps)
        {:kind kind :seed seed :world w :see see :names names :tracker t :was was :log log :at at}
        (let [action (actions (rng/next-int! r (count actions)))
              to (go w at action)
              t (ft/observe t (names action) (see to))
              was (assoc was (:now t) (first to))
              ;; the place it is most likely at
              likeliest (first (:positions t))
              here (when (:frame likeliest)
                     (get-in t [:places (:frame likeliest) (@#'ft/place-key (:at likeliest)) :when]))
              right? (boolean (and here (= (was here) (first to))))]
          (recur (inc i) to t was
                 (conj log {:step i :action action :from (first at) :to (first to)
                            :guess? right? :knows? (and right? (ft/located? t)) :wrong? (and (ft/located? t) (not right?))})))))))

(def ^:private lived (memoize (fn [kind seed opts] (live kind seed opts))))

;; ---------------------------------------------------------------- measures

(defn- share [ok? xs] (if (seq xs) (/ (double (count (filter ok? xs))) (count xs)) 0.0))

(defn- later
  "The second half of a life, once there was time to learn."
  [{:keys [log]}]
  (drop (quot (count log) 2) log))

(defn- mapped
  "[map place-in-the-world pose] for all places of all maps."
  [{:keys [tracker was]}]
  (for [[id places] (:places tracker) [_ {:keys [at when]}] places] [id (was when) at]))

(defn- framed
  "[frame place-in-the-world pose] for all places, with the smallest frame that
  the agent has them in: a part of a map if it has any, or else the map."
  [{:keys [tracker was]}]
  (for [[id places] (:places tracker) [k {:keys [at when]}] places] [[id (get-in tracker [:inner id k])] (was when) at]))

(defn- apart
  "Of the pairs of places in one frame of the agent, the share that are of one
  frame of the world."
  [life]
  (let [ps (vec (framed life))]
    (share (fn [[[_ a] [_ b]]] (= (first a) (first b)))
           (for [i (range (count ps)) j (range i) :let [x (ps i) y (ps j)] :when (= (first x) (first y))] [x y]))))

(defn- together
  "Of the pairs of places of one frame of the world, the share that are in one
  frame of the agent."
  [life]
  (let [ps (vec (framed life))]
    (share (fn [[[a] [b]]] (= a b))
           (for [i (range (count ps)) j (range i) :let [x (ps i) y (ps j)] :when (= (first (second x)) (first (second y)))] [x y]))))

(defn- spread
  "The number of dimensions that these poses take up."
  [poses]
  (let [points (map #(mapv double (pop %)) poses) from (first points)
        dot #(reduce + 0.0 (map * %1 %2))]
    (count (reduce (fn [axes p]
                     (let [v (reduce (fn [v axis] (let [k (dot v axis)] (mapv #(- %1 (* k %2)) v axis))) (mapv - p from) axes)
                           size (Math/sqrt (dot v v))]
                       (if (< 0.05 size) (conj axes (mapv #(/ % size) v)) axes)))
                   [] (rest points)))))

(defn- dimensions-of
  "Of each frame of the world, the dimensions on the map that has most of it.
  Frames of which the agent has seen less than half are left out."
  [{:keys [world was] :as life}]
  (into (sorted-map)
        (for [[f ps] (group-by (comp first second) (mapped life))
              :let [seen (count (filter #(= f (first %)) (set (vals was))))]
              :when (<= (count (:places ((:frames world) f))) (* 2 seen))]
          [f (spread (map peek (val (apply max-key (comp count val) (group-by first ps)))))])))

(defn- report [kind seed life]
  (let [steps (later life) crossing (filter #(not= (first (:from %)) (first (:to %))) steps)]
    (println "frames" kind "seed" seed "maps" (mapv count (vals (:places (:tracker life)))) "parts" (mapv #(vec (vals (frequencies (vals %)))) (vals (:inner (:tracker life))))
             "apart" (format "%.2f" (apart life)) "together" (format "%.2f" (together life)) "dimensions" (dimensions-of life)
             "knows" (format "%.2f" (share :knows? steps)) "after crossing" (format "%.2f" (share :knows? crossing)) "of" (count crossing)
             "| guesses" (format "%.2f" (share :guess? steps)) "after crossing" (format "%.2f" (share :guess? crossing)) "| sure and wrong" (count (filter :wrong? steps)))))

(def ^:private seeds [31 32 33])

(def ^:private not-yet
  "What does not work yet, as {behaviour #{[kind seed]}}. These have to fail:
  one that starts to work has to come off the list."
  {:own-map #{[:anywhere 31] [:anywhere 32] [:anywhere 33] [:calls 32] [:house 32] [:mixed 31] [:things 33]}
   :scales #{[:house 32]}
   :place-known #{[:house 32] [:mixed 31]}
   :rare-ways #{[:things 31] [:things 33]}
   :thought #{[:mixed 31]}
   :own-dimensions #{[:mixed 33]}
   :sent #{[:calls 32] [:house 32]}})

(defn- outcome
  "What `check` reports, without reporting it."
  [check]
  (let [seen (atom [])]
    (binding [clojure.test/report #(swap! seen conj %)] (check))
    (filter (comp #{:pass :fail :error} :type) @seen)))

(defn- each
  "Checks that `behaviour` holds, by `check`, in the lives of these kinds of
  world."
  [behaviour kinds opts check]
  (doseq [kind kinds seed seeds]
    (let [life (lived kind seed opts) results (outcome #(check life))
          works? (every? #(= :pass (:type %)) results)]
      (report kind seed life)
      (testing (str (name behaviour) ", " (name kind) " seed " seed)
        (if (contains? (get not-yet behaviour) [kind seed])
          (is (not works?) "works now: take it off the list `not-yet`")
          (do (when-not works? (println "FAILS" behaviour [kind seed]))
              (doseq [result results] (clojure.test/do-report result))))))))

;; ---------------------------------------------------------------- behaviours

(deftest every-frame-has-a-map-of-its-own
  (each :own-map [:things :calls :mixed :house :anywhere] {}
        (fn [life]
          (is (<= 0.95 (apart life)) "a frame of the agent is one of the world")
          (is (<= 0.95 (together life)) "and the other way round"))))

(deftest one-frame-is-not-cut-up
  ;; the control: what tells rooms apart must not cut a room that is open
  (each :whole [:open] {} (fn [life] (is (<= 0.95 (together life))))))

(defn- walked
  "Goes on from a life at random. For each step: whether the agent changed
  room, whether it thinks it did, and whether it thinks it is still in the
  same house. Steps after which it is not sure where it is are left out."
  [{:keys [world see names tracker at]} steps]
  (let [r (rng/make-rng 7) actions (vec (sort (keys names)))]
    (loop [i 0 t tracker at at out []]
      (if (= i steps)
        out
        (let [a (actions (rng/next-int! r (count actions))) to (go world at a)
              before (ft/whereabouts t) t (ft/observe t (names a) (see to)) after (ft/whereabouts t)]
          (recur (inc i) t to
                 (cond-> out
                   (and before after) (conj [(not= (first (first at)) (first (first to))) (not= (first before) (first after)) (= (last before) (last after))]))))))))

(deftest the-agent-is-in-a-room-and-in-the-house
  ;; at the same time. Going to another room changes the one and not the other
  (each :scales [:house] {}
        (fn [life]
          ;; learning changes a model in place, so this one is not shared
          (let [steps (walked (live (:kind life) (:seed life) {}) 1000)]
            (println "  room" (:seed life) "changes" (count (filter first steps)) "noticed" (count (filter (fn [[is thinks]] (and is thinks)) steps))
                     "imagined" (count (filter (fn [[is thinks]] (and thinks (not is))) steps)) "of" (count steps))
            (is (= 2 (count (ft/whereabouts (:tracker life)))) "a room, and the house")
            (is (< 10 (count (filter first steps))))
            (is (<= 0.95 (share second (filter first steps))) "it notices going to another room")
            (is (<= (count (filter (fn [[is thinks]] (and thinks (not is))) steps)) 10) "and does not imagine it")
            (is (every? peek steps) "the house stays the same"))))
  ;; one room is not a room in a house
  (is (= 1 (count (ft/whereabouts (:tracker (lived :open 31 {})))))))

(deftest a-frame-is-left-only-by-going-out-of-it
  ;; into a frame inside another: the outer one stays. Out again, or to one
  ;; beside it: the one the agent was in is gone, those around both stay
  (doseq [kind [:things :calls :house]]
    (let [{:keys [world see names tracker at]} (live kind 31 {})
          r (rng/make-rng 7) actions (vec (sort (keys names)))
          left? (fn [before after] (boolean (some #(not-any? #{%} after) before)))
          steps (loop [i 0 t tracker at at out []]
                  (if (= i 600)
                    out
                    (let [a (actions (rng/next-int! r (count actions))) to (go world at a)
                          before (ft/whereabouts t) t (ft/observe t (names a) (see to)) after (ft/whereabouts t)]
                      (recur (inc i) t to
                             (cond-> out
                               (and before after)
                               (conj [(left? (map first at) (map first to)) (left? before after) (< (count at) (count to))]))))))]
      (println "  left" kind "really" (count (filter first steps)) "noticed" (count (filter second steps)) "went deeper" (count (filter peek steps)) "of" (count steps))
      (testing (str kind)
        (is (< 500 (count steps)))
        (is (< 5 (count (filter first steps))))
        (is (every? (fn [[really thinks]] (= really thinks)) steps))))))

(defn- tried-a-lot
  "Goes on from a life of `things`, and tries again and again to go in at one
  place, which now works at a `rate`. `elsewhere` says whether it leads to
  another frame than before. For each try from a place the agent was sure of:
  whether it went in, and how likely it took that to be."
  [seed {:keys [rate elsewhere?]} tries]
  (let [{:keys [see names tracker was at] w :world} (live :things seed {})
        r (rng/make-rng 11) q (rng/make-rng 12) actions (vec (sort (keys names)))
        [[gate goal] [_ other]] (sort-by first (filter (fn [[[f] _]] (= 0 f)) (:holds w)))
        goal (if elsewhere? other goal)]
    (loop [i 0 t tracker was was at at out []]
      (if (or (= i 6000) (= tries (count out)))
        out
        (let [here? (= gate (first at))
              a (if (and here? (< (rng/next-double! r) 0.5)) :in (one-of r actions))
              to (if (and here? (= a :in)) (if (< (rng/next-double! q) rate) (cons goal at) at) (go w at a))
              expected (when (and here? (= a :in) (ft/located? t))
                         (let [ways (@#'ft/leads-to t (first (:positions t)) (names :in) false)
                               there? (fn [{[f pose :as to] :to}] (and f (= goal (was (get-in t [:places f (@#'ft/place-key pose) :when])))))]
                           (/ (reduce + 0.0 (map :p (filter there? ways))) (reduce + 0.0 (map :p ways)))))
              t (ft/observe t (names a) (see to))]
          (recur (inc i) t (assoc was (:now t) (first to)) to
                 (cond-> out expected (conj [(not= to at) expected]))))))))

(deftest what-fails-is-learned-as-well-as-what-holds
  (doseq [rate [0.3 0.7]]
    (let [tries (tried-a-lot 31 {:rate rate} 80)
          late (drop 40 tries)
          expected (/ (reduce + (map second late)) (count late))]
      (println "  holds" rate "of the time, expected" expected "experience of" (count tries))
      (is (= 80 (count tries)))
      (is (< (abs (- expected rate)) 0.2) "it knows how often it holds")
      (is (every? #(< (abs (- (double (second %)) rate)) 0.4) late) "and does not jump from one belief to another"))))

(deftest a-way-that-leads-elsewhere-now-is-learned-anew
  (doseq [seed [31 32 33]]
    (let [tries (tried-a-lot seed {:rate 1.0 :elsewhere? true} 60)
          late (count (take-while #(< (double (second %)) 0.5) tries))]
      (println "  leads elsewhere," seed "expected after" late "tries, in the end" (second (peek tries)))
      (is (<= late 12) "it believed the old for years")
      (is (< 0.9 (double (second (peek tries))))))))

(deftest a-frame-has-the-dimensions-of-its-own-relations
  (each :own-dimensions [:things] {} (fn [life] (is (every? #{2} (vals (dimensions-of life))))))
  (each :own-dimensions [:calls] {} (fn [life] (is (every? #{1} (vals (dimensions-of life))))))
  (each :own-dimensions [:mixed] {:rare 3 :steps 5000} (fn [life] (is (= {0 2 1 1} (dimensions-of life))))))

(deftest the-place-is-known-after-changing-frame
  ;; the likeliest place has to be right, and it must never be sure of a wrong
  ;; one. It may take a step until it is sure, see #131
  (each :place-known [:things :calls :mixed :house :anywhere] {}
        (fn [life]
          (let [crossing (filter #(not= (first (:from %)) (first (:to %))) (later life))]
            (is (< 10 (count crossing)))
            (is (<= 0.9 (share :guess? crossing)))
            (is (<= 0.9 (share :guess? (later life))))
            (is (not-any? :wrong? (later life)))))))

(deftest ways-that-are-seldom-used-are-found-as-well
  (each :rare-ways [:things :calls] {:rare 3 :steps 4000}
        (fn [life] (is (<= 0.9 (share :guess? (filter #(not= (first (:from %)) (first (:to %))) (later life)))))
          (is (not-any? :wrong? (later life))))))

(deftest a-thought-goes-through-frames-as-a-walk-does
  ;; Into a frame, about in it, and out again, without a step taken. What it
  ;; expects on the way is what it would sense.
  (each :thought [:things :calls :mixed] {}
        (fn [{:keys [world tracker at see names]}]
          (let [r (rng/make-rng 7)
                gates (for [[from to] (:holds world)] [from to])
                actions [:a :b :c :d]
                ;; walk to a place where a frame can be entered, sensing on the way
                [tracker at] (loop [i 0 t tracker at at]
                               (if (or (= i 2000) (and (ft/located? t) (some #(= (first at) (first %)) gates)))
                                 [t at]
                                 (let [a (one-of r (conj actions :out)) to (go world at a)]
                                   (recur (inc i) (ft/observe t (names a) (see to)) to))))
                some-moves (fn [n] (vec (repeatedly n #(one-of r actions))))
                thoughts (vec (repeatedly 40 #(into (into [:in] (some-moves 4)) (into [:out] (some-moves 2)))))
                compared (for [thought thoughts
                               [expected state] (map vector (ft/imagine tracker (mapv names thought)) (rest (reductions (partial go world) at thought)))]
                           (= (set expected) (set (see state))))]
            (is (some #(= (first at) (first %)) gates))
            (is (<= 0.9 (share true? compared)))))))

(defn- shortest
  "The fewest steps from a state to a place that looks like `goal`."
  [{:keys [world see]} at goal]
  (loop [front [at] seen #{at} n 0]
    (cond (some #(= goal (see %)) front) n
          (or (empty? front) (< 60 n)) nil
          :else (let [front (distinct (for [s front a [:a :b :c :d :in :out] :let [to (go world s a)] :when (not (seen to))] to))]
                  (recur front (into seen front) (inc n))))))

(defn- sent
  "Sends the agent 30 times to something it has seen, that is found only in
  other frames than the one it is in. Whether it got there each time, in at
  most three times the steps that are needed, and ten more."
  [{:keys [world see names tracker at] :as life}]
  (let [r (rng/make-rng 99) frames (:frames world)
        action-of (into {} (map (fn [[k v]] [v k])) names)
        looks (vec (for [[f {:keys [places]}] (map-indexed vector frames)] (set (map #(see [[f %]]) places))))
        step (fn [[t at] a] (let [to (go world at a)] [(ft/observe t (names a) (see to)) to]))
        about (fn [now] (first (drop-while (fn [[t _]] (not (ft/located? t)))
                                           (drop 13 (take 200 (iterate #(step % (one-of r (vec (sort (keys names))))) now))))))]
    (loop [n 0 now [tracker at] arrived []]
      (if (= n 30)
        arrived
        (let [[t at :as now] (or (about now) now)
              seen (into #{} (map (comp vec :sensed)) (mapcat vals (vals (:places t))))
              goals (vec (sort (filter seen (reduce disj (reduce into #{} looks) (looks (first (first at)))))))
              goal (when (seq goals) (one-of r goals)) best (when goal (shortest life at goal))]
          (if (nil? best)
            (recur (inc n) now arrived)
            (let [end (first (drop-while (fn [[[t at] left]] (and (pos? left) (not= goal (see at)) (seq (ft/route t #(= goal (vec %))))))
                                         (iterate (fn [[[t _ :as now] left]] [(step now (action-of (first (ft/route t #(= goal (vec %)))))) (dec left)])
                                                  [now (+ 10 (* 3 best))])))
                  [_ at :as now] (first end)]
              (recur (inc n) now (conj arrived (= goal (see at)))))))))))

(deftest a-way-is-found-to-what-is-in-another-frame
  (doseq [kind [:things :calls :mixed :house :anywhere] seed seeds]
    ;; learning changes a model in place, so none is shared
    (let [arrived (sent (live kind seed {})) works? (and (< 10 (count arrived)) (<= 0.9 (share true? arrived)))]
      (println "sent" kind seed (count (filter true? arrived)) "of" (count arrived))
      (testing (str (name kind) " seed " seed)
        (if (contains? (:sent not-yet) [kind seed])
          (is (not works?) "works now: take it off the list `not-yet`")
          (is works?))))))

(deftest nothing-points-at-a-map-that-was-drawn-again
  ;; drawn again, a map is a new one, also if the agent was looking for its
  ;; place on it, or was on another one
  (doseq [looking? [true false]]
    (let [{:keys [tracker]} (live :things 31 {:steps 1200}) ; learning changes a model in place, so none is shared
          size #(count (get-in tracker [:places %]))
          [id other] (sort-by (juxt (comp - size) identity) (keys (:places tracker)))
          at (:at (val (first (get-in tracker [:places id]))))
          before (if looking?
                   (assoc tracker :frame nil :positions nil :branch {:frame id :of other}
                          :search {:candidates [{:frame id :at at}]})
                   (assoc tracker :frame other))
          {:keys [places search branch frame]} (@#'ft/redraw before id)]
      (is (some? other))
      (is (not (contains? places id)))
      (is (every? #(contains? places (:frame %)) (:candidates search)))
      (is (nil? branch))
      (is (if looking? (nil? frame) (or (nil? frame) (contains? places frame)))))))

(deftest a-map-that-is-drawn-again-keeps-the-ways-into-it-and-out-of-it
  ;; only the drawing was wrong. Which place a way leads from, and to, was not
  (doseq [seed [31 32]]
    (let [{:keys [tracker was]} (live :things seed {}) ; learning changes a model in place, so none is shared
          size #(count (get-in tracker [:places %]))
          id (first (sort-by (juxt (comp - size) identity) (keys (:places tracker))))
          ;; ways as [place action place] in the world
          ways (fn [{:keys [places links]}]
                 (set (for [[[from k action] {[to at] :to}] links]
                        [(was (get-in places [from k :when])) action (was (get-in places [to (@#'ft/place-key at) :when]))])))
          before (ways tracker) after (ways (@#'ft/redraw tracker id))]
      (testing (str "seed " seed)
        (is (seq before))
        (is (<= 0.8 (share after before)) "the ways are still known")
        (is (every? before after) "and lead to where they did")))))

(deftest a-first-guess-may-be-odd
  ;; with little to go by it takes some action for a turn, and does not know
  ;; yet how the headings lie to each other. Nothing can be drawn from that
  (is (seq (:log (live :things 113 {:steps 100})))))
