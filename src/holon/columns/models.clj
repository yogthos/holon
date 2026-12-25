(ns holon.columns.models
  "Knows the things it met, by where moves lead on them and what is there.

  Long-term memory holds models: places on a grid, what each place showed and
  where moves are blocked. The working context holds hypotheses: this is that
  model, turned like this, and the agent is at that place of it, or it is a
  model not known yet. Each action moves all of them, and each sensation is
  evidence for or against them. When a thing is left, its most likely model is
  what is remembered.

  The steps follow the evidence based learning module of Monty
  (thousandbrainsproject/tbp.monty, evidence_matching, MIT license), with other
  means: evidence is log probability, learned from counts instead of set
  tolerances, and how an action moves is found out instead of told.

  A turn is any way to take the actions for each other that keeps how they
  relate, so it needs no space to turn in."
  (:require [holon.columns.displacement :as displacement]
            [holon.columns.looks :as looks]))

(def nothing
  {:looks looks/nothing :models {} :next 0 :moves nil :turns nil :turned {} :log [] :past [] :hypotheses [] :steps 0 :next-fit 48})

(def ^:private config
  ;; what there is room for, not what is likely. It is only reached where nothing fits
  {:room 64})

(defn- never
  "How likely something is that did not happen in so many steps."
  ^double [steps]
  (/ 0.5 (inc (double steps))))

(defn- cost ^double [p] (- (Math/log (double p))))

;; ------------------------------------------------------------------ the grid

(defn- solve
  "The coordinates of `v` along the vectors of `basis`, nil if they do not span."
  [basis v]
  (let [n (count basis)]
    (loop [rows (mapv (fn [i] (conj (mapv #(double (nth % i)) basis) (double (nth v i)))) (range n)) c 0]
      (if (= c n)
        (mapv peek rows)
        (let [p (apply max-key #(Math/abs (double (get-in rows [% c]))) (range c n)) big (double (get-in rows [p c]))]
          (when (< 1.0e-6 (Math/abs big))
            (let [rows (assoc rows c (rows p) p (rows c)) row (mapv #(/ (double %) big) (rows c))]
              (recur (into [] (map-indexed (fn [i r] (if (= i c) row (let [f (double (r c))] (mapv #(- (double %1) (* f (double %2))) r row))))) rows) (inc c)))))))))

(defn- ways
  "How each action moves, in whole steps of some of them: {action coordinates}."
  [{:keys [displacements dimensions]}]
  (let [moving (into (sorted-map) (filter (fn [[a v]] (and (not (vector? a)) (some #(< 1.0e-3 (Math/abs (double %))) v)))) displacements)
        pick (fn pick [chosen left] (cond (= dimensions (count chosen)) (when (solve chosen (first chosen)) chosen)
                                          (seq left) (or (pick (conj chosen (first left)) (rest left)) (pick chosen (rest left)))))
        basis (when (and dimensions (pos? (long dimensions))) (pick [] (vals moving)))]
    (when basis
      (update-vals moving (fn [v] (mapv #(/ (Math/round (* 1000.0 (double %))) 1000.0) (solve basis v)))))))

(defn- turns-of
  "All ways to take the moves for each other that keep how they relate."
  [moves]
  (let [actions (keys moves) unit? (fn [v] (= 1.0 (reduce + (map #(Math/abs (double %)) v)) (reduce max (map #(Math/abs (double %)) v))))
        n (count (val (first moves))) axis (fn [i] (first (filter #(let [v (moves %)] (and (unit? v) (= 1.0 (double (v i))))) actions)))
        axes (mapv axis (range n)) named (into {} (map (fn [[a v]] [(mapv #(Math/round (* 100.0 (double %))) v) a])) moves)
        choices (fn choices [i] (if (zero? i) [[]] (for [c (choices (dec i)) a actions :when (not (some #{a} c))] (conj c a))))]
    (vec (for [images (choices n)
               :let [turn (into {} (map (fn [[a v]] [a (named (apply mapv (fn [& xs] (Math/round (* 100.0 (double (reduce + xs))))) (map (fn [x b] (mapv #(* (double x) (double %)) (moves b))) v images)))])) moves)]
               :when (and (every? some? axes) (every? some? (vals turn)) (= (count turn) (count (set (vals turn)))))]
           turn))))

;; ------------------------------------------------------------------ evidence

(defn- likelihoods
  "How much better than chance each look explains what is sensed: {look p}."
  [{:keys [looks]} sensed]
  (into {} (map (fn [[id c]] [id (Math/exp (- (+ (double c) (if (= :new id) 0.0 (Math/log (double (get-in looks [:looks id :n])))))))])) (looks/surprises looks sensed)))

(defn- reading
  "What is sensed if the agent is at a place that showed `names`, {look times}:
  [surprise look]. A place that never showed anything shows a look as likely as
  that is met anywhere."
  [{:keys [looks]} likely names]
  (let [all (inc (double (:n looks))) n (double (reduce + 0 (vals names)))
        ps (map (fn [[look p]] [look (* (double p) (/ (+ (double (get names look 0)) (/ (double (if (= :new look) 1 (get-in looks [:looks look :n]))) all)) (inc n)))]) likely)]
    [(cost (reduce + (map second ps))) (let [look (first (apply max-key second ps))] (if (= :new look) (:next looks) look))]))

(defn- habits
  "How ways behave, by all ways gone so far: [how often one is blocked, how much
  that is worth against having tried it, how often the agent went another way
  than it meant to]. The less often a way did something else than before, the
  more one try tells."
  [{:keys [models hypotheses steps]}]
  (let [h (first hypotheses) known (vals (cond-> models h (assoc (:id h) (:model h))))
        [ways blocked again other] (reduce (fn [tally model]
                                             (reduce (fn [[ways blocked again other] [b f]]
                                                       (let [b (long b) f (long f) n (+ b f)]
                                                         (if (zero? n) [ways blocked again other]
                                                             [(inc (long ways)) (+ (long blocked) (if (< f b) 1 0)) (+ (long again) (dec n)) (+ (long other) (min b f))])))
                                                     tally (vals (:walls model))))
                                           [0 0 0 0] known)]
    [(/ (+ 0.5 (double blocked)) (inc (double ways))) (* 2.0 (/ (+ 0.5 (double other)) (inc (double again))))
     (/ (+ 0.5 (double (reduce + 0 (map #(:slips % 0) known)))) (inc (double steps)))]))

(defn- wall
  "How likely the way is blocked."
  [[often worth] {:keys [walls]} at a]
  (let [[blocked free] (get walls [at a] [0 0]) often (double often) worth (double worth)]
    (/ (+ (* worth often) (double blocked)) (+ worth (double blocked) (double free)))))

(defn- shown
  "Takes note of what `:then` tells: the place `at` shows the look. `wall` is
  what the way there told, if it did: [[place action] 0 if it was blocked,
  else 1]. `slip?` says that the agent went another way than it meant to."
  [{[at look wall slip?] :then :as h}]
  (let [[way i] wall]
    (cond-> (-> h (dissoc :then) (assoc :at at :look look) (update-in [:model :places at look] (fnil inc 0))
                (update :path (fnil conj []) {:at at :look look :wall wall :slip? slip?}))
      slip? (update-in [:model :slips] (fnil inc 0))
      wall (update-in [:model :walls way] #(update (or % [0 0]) i inc)))))

(defn- best-first
  "The hypotheses worth keeping. Two that say the same are one: at the same
  place of the same map. Maps still being drawn may differ.

  To drop some adds log (1 + dropped / kept) to the free energy. That is
  nothing once all that is dropped is less likely than what never happened in
  as many steps as there were: more than that can not be told from them. So few
  are kept where it is clear, and many where it is not. Only those kept take
  note of what they were shown."
  [hypotheses steps]
  (let [says (juxt :id :turn :at :model) sorted (sort-by :cost hypotheses) least (double (:cost (first sorted)))
        weight (fn [h] (Math/exp (- least (double (:cost h)))))
        nothing (never steps)]
    (loop [[h & more] sorted open (double (reduce + 0.0 (map weight sorted))) kept 0.0 seen #{} out []]
      (if (or (nil? h) (< open (* nothing kept)) (= (:room config) (count out)))
        out
        (let [w (double (weight h)) h (shown h) says (says h)]
          (if (seen says) (recur more (- open w) kept seen out) (recur more (- open w) (+ kept w) (conj seen says) (conj out h))))))))

(defn- moved
  "What may have come of an action if a hypothesis holds. It did what it does,
  or, as rarely as that was so far, the agent went as any other action leads,
  or not at all."
  [{:keys [moves]} [_ _ slip :as habits] read {:keys [turn at model] :as h} action]
  (let [a (get turn action) here (read (get-in model [:places at])) slip (double slip)
        then (fn [p [c look] place wall slip?] (assoc h :cost (+ (double (:cost h)) (double (cost p)) (double c)) :then [place look wall slip?]))]
    (if (nil? a)
      [(then 1.0 here at nil false)]
      (let [others (disj (set (keys moves)) a) each (/ slip (inc (count others)))
            goes (fn [a p slip?] (let [to (mapv + at (moves a))] (then (* (double p) (- 1.0 (double (wall habits model at a)))) (read (get-in model [:places to])) to [[at a] 1] slip?)))]
        (into [(goes a (- 1.0 slip) false)
               (then (* (- 1.0 slip) (double (wall habits model at a))) here at [[at a] 0] false)
               (then (* each (reduce + 1.0 (map #(wall habits model at %) others))) here at nil true)]
              (map #(goes % each true)) others)))))

(defn- following
  "How likely each thing is to come now, by its id: how often it came after the
  one before, and, as far as that does not tell, how often it was met at all
  (a hierarchical Dirichlet prior, as in the COIN model of Heald, Lengyel and
  Wolpert 2021). How much the order tells is counted: how often something came
  that had come after the same thing before, against how often another did.
  `:after` are visits known to come later, when one in between is sorted out."
  [{:keys [models next past after]}]
  (let [ids (mapv :id past) visits (inc (double (reduce + 0 (map :visits (vals models)))))
        [follows same other] (reduce (fn [[follows same other] [a b]]
                                       (let [came (get follows a)]
                                         [(update-in follows [a b] (fnil inc 0))
                                          (if (get came b) (inc (long same)) same)
                                          (if (and came (not (get came b))) (inc (long other)) other)]))
                                     [{} 0 0] (concat (partition 2 1 ids) (partition 2 1 (map :id after))))
        came (get follows (peek ids)) n (double (reduce + 0 (vals came)))
        doubt (/ (+ 0.5 (double other)) (+ 0.5 (double same)))]
    (fn [id]
      (let [met (/ (if (= id next) 1.0 (double (:visits (models id)))) visits)]
        (/ (+ (double (get came id 0)) (* doubt met)) (+ n doubt))))))

(defn- begun
  "The hypotheses at the first look at something."
  [{:keys [models next moves turns turned] :as state} read]
  (let [likely (following state) n (count (val (first moves))) all (double (reduce + 0 (vals turned)))
        fresh {:id next :turn (first turns) :model {:places {} :walls {} :visits 0} :cost (+ (cost (likely next)) (double (first (read nil))))}]
    (cons (assoc fresh :then [(vec (repeat n 0.0)) (second (read nil)) nil])
          (for [[id model] models
                :let [prior (cost (/ (double (likely id)) (count (:places model))))]
                [at names] (:places model)
                :let [[c look] (read names) c (+ prior (double c))]
                turn turns]
            {:id id :turn turn :model model :then [at look nil] :cost (+ c (cost (/ (+ (double (get turned turn 0)) (/ 1.0 (count turns))) (inc all))))}))))

(defn- left
  "Remembers what the agent was at."
  [{:keys [hypotheses next] :as state}]
  (if-let [{:keys [id turn model path]} (first hypotheses)]
    (cond-> (-> state (assoc-in [:models id] (update model :visits inc)) (assoc :hypotheses []) (update :past conj {:id id :turn turn :known? (not= id next) :path path}))
      (= id next) (update :next inc)
      (not= id next) (update-in [:turned turn] (fnil inc 0)))
    state))

(defn- known-by
  "The state once a hypothesis is all there is: what it says has ended is
  remembered, and what the agent is at now as well."
  [state h]
  (reduce (fn [state h] (left (assoc state :hypotheses [h]))) state (conj (:ended h []) (dissoc h :ended))))

(defn- elsewhere
  "What may be if the agent is somewhere else all of a sudden, which costs
  `price`: at something it knows, or at something new."
  [state read h price]
  (let [ended (when h (conj (:ended h []) (dissoc h :ended))) price (+ (double price) (double (:cost h 0.0)))]
    (map #(cond-> (assoc % :cost (+ price (double (:cost %)))) h (assoc :ended ended)) (begun (if h (known-by state h) state) read))))

(defn- price-of-leaving
  "How rarely a step led somewhere else so far."
  [{:keys [models steps]}]
  (cost (/ (+ 0.5 (double (reduce + 0 (map :visits (vals models))))) (+ 1.0 (double steps)))))

(defn- agreed
  "What all hypotheses take for ended is over, and is remembered. They have to
  agree on when it ended, too, or their stories would no longer fit what
  happened."
  [{:keys [hypotheses] :as state}]
  (let [over (fn [h] (when-let [e (first (:ended h))] [(:id e) (:turn e) (:at e) (count (:path e))])) end (over (first hypotheses))]
    (if (and end (every? #(= end (over %)) hypotheses))
      (recur (assoc (left (assoc state :hypotheses [(first (:ended (first hypotheses)))]))
                    :hypotheses (mapv #(let [more (subvec (:ended %) 1)] (if (seq more) (assoc % :ended more) (dissoc % :ended))) hypotheses)))
      state)))

(defn- follow
  "One step of the hypotheses. The action moved the agent, or it is somewhere
  else now. Without an action only the latter can be."
  [{:keys [hypotheses] :as state} action sensed]
  (let [likely ((:likely state #(likelihoods state %)) sensed) read (memoize (fn [names] (reading state likely names)))
        habits (habits state)
        here (when action (mapcat #(moved state habits read % action) hypotheses))
        there (elsewhere state read (first hypotheses) (if (seq here) (price-of-leaving state) 0.0))
        hs (best-first (concat here there) (:steps state)) least (double (:cost (first hs)))]
    (agreed (assoc state :steps (inc (long (:steps state))) :hypotheses (mapv #(update % :cost - least) hs) :surprise (+ least (double (:surprise state 0.0)))))))

;; ------------------------------------------------------------------ learning

(defn- trail
  "At which place of which model the agent was at each step, as far as is known
  by now. What came later tells about it as well."
  [{:keys [past hypotheses]}]
  (into [] (mapcat (fn [{:keys [id path]}] (map (fn [{:keys [at]}] [id at]) path))) (cond-> past (seq hypotheses) (-> (into (:ended (first hypotheses))) (conj (first hypotheses))))))

(defn- went [state steps] (reduce (fn [state [action sensed]] (follow state action sensed)) state steps))

(defn- replayed
  "All that happened gone through again, had the actions moved like this from
  the start. `:surprise` is how surprising that would have been."
  [state moves]
  (went (assoc state :moves moves :turns (turns-of moves) :turned {} :models {} :next 0 :hypotheses [] :past [] :steps 0 :surprise 0.0) (:log state)))

(defn- without
  "The models as if a visit had not been."
  [{:keys [models] :as state} {:keys [id turn known? path]}]
  (let [less (fn [m k] (let [n (dec (long (get m k)))] (if (zero? n) (dissoc m k) (assoc m k n))))
        model (reduce (fn [model {:keys [at look wall]}]
                        (let [shown (less (get-in model [:places at]) look) [way i] wall]
                          (cond-> (if (empty? shown) (update model :places dissoc at) (assoc-in model [:places at] shown))
                            wall (update-in [:walls way] update i dec))))
                      (-> (models id) (update :visits dec) (update :slips (fnil - 0) (count (filter :slip? path)))) path)]
    (cond-> (if (zero? (long (:visits model))) (update state :models dissoc id) (assoc-in state [:models id] model))
      known? (update-in [:turned turn] dec))))

(defn- apart
  "Places no visit leads between are not on one map. If the visits to a thing
  fall into groups that share no place, each group was to a thing of its own.
  `:past` and `:after` hold all visits. The one that is still `:open?` is not
  part of the model yet."
  [{:keys [models next past after] :as state} id]
  (let [groups (reduce (fn [groups visit]
                         (let [places (into #{} (map :at) (:path visit)) touches? #(some places %)]
                           (conj (filterv (complement touches?) groups) (reduce into places (filter touches? groups)))))
                       [] (filter #(and (= id (:id %)) (not (:open? %))) (concat past after)))]
    (if (< (count groups) 2)
      state
      (let [ids (into [id] (range next (+ (long next) (dec (count groups))))) named (map vector ids groups)
            rename (fn [visit] (if (= id (:id visit)) (assoc visit :id (or (some (fn [[id places]] (when (some places (map :at (:path visit))) id)) named) id)) visit))
            past (mapv rename past) after (map rename after) {:keys [places walls]} (models id)]
        (assoc state :past past :after after :next (+ (long next) (dec (count groups)))
               :models (reduce (fn [models [id on]]
                                 (let [mine (filter #(and (= id (:id %)) (not (:open? %))) (concat past after))]
                                   (assoc models id {:places (into {} (filter #(on (key %))) places) :walls (into {} (filter #(on (first (key %)))) walls)
                                                     :visits (count mine) :slips (count (filter :slip? (mapcat :path mine)))})))
                               (dissoc models id) named))))))

(defn- sorted-out
  "Goes through the visits once more, each as if it had not been, with all that
  is known from the others. What was taken for two things may be one, or the
  other way round. As long as that makes all of it less surprising."
  [{:keys [log] :as state}]
  (let [all (count log)
        ended (fn [state] (if-let [h (first (:hypotheses state))] (known-by state h) state))
        once (fn [state]
               (loop [state (assoc state :surprise 0.0) [visit & more] (:past state) from 0 done []]
                 (let [to (+ from (count (:path visit))) [[_ sensed] & steps] (subvec log from to)
                       state (-> (if more (without state visit) state) (assoc :hypotheses [] :past done :after more :steps (- all (count (:path visit)))))
                       {more :after :as state} (if (contains? (:models state) (:id visit)) (apart state (:id visit)) state)
                       seen (went state (cons [nil sensed] steps))]
                   (if (seq more)
                     (let [seen (ended seen)] (recur seen more to (:past seen)))
                     (dissoc seen :after)))))
        ;; the last visit still goes on
        whole (fn [state] (let [h (first (:hypotheses state))] (-> (reduce (fn [state h] (left (assoc state :hypotheses [h]))) state (:ended h)) (update :past conj (assoc h :open? true)))))]
    (loop [state (once (whole state))]
      (let [other (once (whole state))]
        (if (< (double (:surprise other)) (- (double (:surprise state)) 1.0e-6)) (recur other) state)))))

(defn- again
  "Goes through all that happened once more, with what is known by now. How the
  actions move is what makes all of it least surprising."
  [{:keys [log looks moves] :as state}]
  (let [names (mapv peek log) sensations (mapv second log)
        [looks names] (if moves (looks/reconsider looks sensations names (trail state)) (looks/reconsider looks sensations names))
        n (count log) starts (set (reductions + 0 (map #(count (:path %)) (concat (:past state) (:ended (first (:hypotheses state)))))))
        actions (vec (map-indexed (fn [i [a]] (if (or (nil? a) (and moves (starts i))) ::displacement/gap a)) log))
        fit (fn [from to] (ways (displacement/fit (subvec names from to) (subvec actions (inc (long from)) to) {:rings 0})))
        state (assoc state :looks looks :log (mapv (fn [entry name] (assoc entry 2 name)) log names) :next-fit (* 2 n))
        ;; what much of it hides a part of it may show
        ways (distinct (keep identity [moves (fit 0 n) (fit 0 (quot n 2)) (fit (quot n 2) n)]))]
    (if (empty? ways)
      state
      ;; the looks stay as they are meanwhile, so each sensation is weighed once
      (let [state (assoc state :likely (memoize #(likelihoods state %)))]
        (dissoc (sorted-out (apply min-key :surprise (map #(replayed state %) ways))) :likely)))))

(defn observe
  "`action` led to `sensed`. Without an action the agent is somewhere, at
  something it knows or does not know."
  [{:keys [moves] :as state} action sensed]
  (let [state (if moves (follow state action sensed) state) h (first (:hypotheses state))
        [looks look] (if h (let [look (:look h)] (looks/learn (:looks state) sensed (if (= look (:next (:looks state))) :new look))) (looks/learn (:looks state) sensed))
        state (-> state (assoc :looks looks) (update :log conj [action sensed look]))]
    (if (<= (long (:next-fit state)) (count (:log state))) (again state) state)))

(defn expected
  "What the agent will most likely sense after an action, nil if that is
  something at a place it has not seen."
  [{:keys [hypotheses moves looks] :as state} action]
  (let [habits (habits state)
        votes (reduce (fn [votes {:keys [turn at model cost]}]
                        (let [w (Math/exp (- (double cost))) a (get turn action) p (if a (double (wall habits model at a)) 1.0)
                              vote (fn [votes place w] (let [names (get-in model [:places place]) n (inc (double (reduce + 0 (vals names))))]
                                                         (if (empty? names)
                                                           (update votes :unseen + w)
                                                           (reduce (fn [v [look c]] (update v look (fnil + 0.0) (* (double w) (/ (double c) n)))) votes names))))]
                          (cond-> (vote votes at (* w p)) a (vote (mapv + at (moves a)) (* w (- 1.0 p))))))
                      {:unseen 0.0} hypotheses)
        look (key (apply max-key val votes))]
    (when-not (= :unseen look) (looks/pattern looks look))))

(defn recognized
  "What the agent is at, and how sure that is: [model, or :new, probability]."
  [{:keys [hypotheses models]}]
  (when (seq hypotheses)
    (let [odds (reduce (fn [m {:keys [id cost]}] (update m (if (contains? models id) id :new) (fnil + 0.0) (Math/exp (- (double cost))))) {} hypotheses)
          [id w] (apply max-key val odds)]
      [id (/ (double w) (double (reduce + (vals odds))))])))

(defn- entropy ^double [weights]
  (let [all (double (reduce + 0.0 weights))]
    (- (double (reduce (fn [e w] (let [p (/ (double w) all)] (if (pos? p) (+ (double e) (* p (Math/log p))) e))) 0.0 weights)))))

(defn telling
  "The action to take to find out what the agent is at, nil if nothing would
  tell. It leads to where the hypotheses, as likely as they are, disagree most
  about what is there, for each step it takes. After Monty's goal generator,
  which compares the two best and jumps there."
  [{:keys [hypotheses moves] :as state}]
  (let [habits (habits state) weights (mapv #(Math/exp (- (double (:cost %)))) hypotheses) actions (keys moves)
        ;; where each would be, nil where it was never seen
        goes (fn [{:keys [turn model]} at action]
               (when at
                 (let [a (get turn action) to (mapv + at (moves a))]
                   (cond (< 0.5 (double (wall habits model at a))) at (contains? (:places model) to) to))))
        shows (fn [{:keys [model]} at] (if at (key (apply max-key val (get-in model [:places at]))) :unseen))
        gain (fn [places] (entropy (vals (reduce (fn [m [h at w]] (update m (shows h at) (fnil + 0.0) w)) {} (map vector hypotheses places weights)))))
        ;; no place tells more than there is to know
        most (entropy weights) start (mapv :at hypotheses)]
    (when (< 1 (count hypotheses))
      (loop [steps 1 edge [[start nil]] seen #{start} best 0.0 choice nil]
        (let [next-edge (reduce (fn [[out seen] [places first-action]]
                                  (reduce (fn [[out seen] action]
                                            (let [to (mapv #(goes %1 %2 action) hypotheses places)]
                                              (if (seen to) [out seen] [(conj out [to (or first-action action)]) (conj seen to)])))
                                          [out seen] actions))
                                [[] seen] edge)
              [edge seen] next-edge
              [best choice] (reduce (fn [[best choice] [places action]]
                                      (let [g (/ (gain places) steps)] (if (< (double best) g) [g action] [best choice])))
                                    [best choice] edge)]
          (if (or (empty? edge) (<= (/ most (inc steps)) (+ (double best) 1.0e-9))) choice (recur (inc steps) edge seen best choice)))))))

(defn outline [{:keys [models next hypotheses moves turns log]}]
  {:things (count models) :places (sort (map (comp count :places) (vals models))) :moves moves :turns (count turns) :steps (count log)})
