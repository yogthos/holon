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
  (:require [holon.columns.looks :as looks]
            [holon.columns.relations :as relations]))

(def nothing
  {:looks looks/nothing :models {} :next 0 :moves nil :turns nil :turned {} :log [] :past [] :hypotheses [] :steps 0 :next-fit 1 :firm [0 0]})

(def ^:private config
  ;; what there is room for, not what is likely. Not for the first look at
  ;; something: what it is may be any place of any thing, and nothing tells yet
  {:room 64})

(defn- never
  "How likely something is that did not happen in so many steps."
  ^double [steps]
  (/ 0.5 (inc (double steps))))

(defn- cost ^double [p] (- (Math/log (double p))))

;; ------------------------------------------------------------------ the grid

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
  "What is sensed if the agent is at a place: [surprise look]. `names` is what
  the place showed so far, {look times}. A place that never showed anything
  shows a look as likely as that is met anywhere. How much that counts at a
  place seen before, `doubt`, is how rarely places kept to their look so far.

  If the agent was there already, it still shows what it showed `last`, but for
  how rarely that is not so, `change`, or what came of it before when this was
  done there, `came` {look times}. If it did change, how firmly it kept to its
  look says nothing about what it shows now."
  [{:keys [looks]} {:keys [doubt change changes]} likely [names last came]]
  (let [doubt (double doubt) change (double change) changes (double changes) all (inc (double (:n looks))) n (double (reduce + 0 (vals names))) times (double (reduce + 0 (vals came)))
        ps (map (fn [[look p]]
                  (let [doubt (if last 1.0 doubt) ever (/ (+ (double (get names look 0)) (* doubt (/ (double (if (= :new look) 1 (get-in looks [:looks look :n]))) all))) (+ n doubt))]
                    [look (* (double p) (if last
                                          (/ (+ (double (get came look 0)) (* changes (+ (* change ever) (if (= look last) (- 1.0 change) 0.0)))) (+ times changes))
                                          ever))]))
                likely)]
    [(cost (reduce + (map second ps))) (let [look (first (apply max-key second ps))] (if (= :new look) (:next looks) look))]))

(defn- there
  "What tells what a place shows, for `reading`. `action` is what was done if
  the agent did not get there just now, but stayed."
  [{:keys [model last]} at action]
  (let [was (get last at)] [(get-in model [:places at]) was (when was (get-in model [:changes [at was action]]))]))

(defn- habits
  "How ways behave, by all ways gone so far: [how often one is blocked, how much
  that is worth against having tried it, how often the agent went another way
  than it meant to, what `reading` needs]. The less often a way did something
  else than before, or a place showed something else, the more one time tells.
  `:firm` is how many times places are taken to have been as they were before
  anything was seen: [in another visit, in the same one]."
  [{:keys [models hypotheses steps] [across within] :firm}]
  (let [h (first hypotheses) known (vals (cond-> models h (assoc (:id h) (:model h))))
        [ways blocked again other] (reduce (fn [tally model]
                                             (reduce (fn [[ways blocked again other] [b f]]
                                                       (let [b (long b) f (long f) n (+ b f)]
                                                         (if (zero? n) [ways blocked again other]
                                                             [(inc (long ways)) (+ (long blocked) (if (< f b) 1 0)) (+ (long again) (dec n)) (+ (long other) (min b f))])))
                                                     tally (vals (:walls model))))
                                           [0 0 0 0] known)]
    [(/ (+ 0.5 (double blocked)) (inc (double ways))) (* 2.0 (/ (+ 0.5 (double other)) (inc (double again))))
     (/ (+ 0.5 (double (reduce + 0 (map #(:slips % 0) known)))) (inc (double steps)))
     (let [[again other] (reduce (fn [tally {:keys [places]}]
                                   (reduce (fn [[again other] names]
                                             (let [times (vals names) n (long (reduce + 0 times))] [(+ (long again) (dec n)) (+ (long other) (- n (long (reduce max times))))]))
                                           tally (vals places)))
                                 [0 0] known)
           ;; the same for what a place shows after what it showed last
           [stays goes again* other*] (reduce (fn [tally {:keys [changes]}]
                                                (reduce (fn [[stays goes again other] [[_ was _] came]]
                                                          (let [n (long (reduce + 0 (vals came))) same (long (get came was 0))]
                                                            [(+ (long stays) same) (+ (long goes) (- n same)) (+ (long again) (dec n)) (+ (long other) (- n (long (reduce max (vals came)))))]))
                                                        tally changes))
                                              [0 0 0 0] known)]
       {:holds (let [[same other] (reduce (fn [tally {:keys [ways]}]
                                            (reduce (fn [[same other] tried]
                                                      (let [blocked (count (filter (fn [[b f]] (< (long f) (long b))) tried)) n (count tried)]
                                                        [(+ (long same) (dec (max blocked (- n blocked)))) (+ (long other) (min blocked (- n blocked)))]))
                                                    tally (vals (reduce (fn [m [[at _ a] times]] (if (= [0 0] times) m (update m [at a] conj times))) {} ways))))
                                          [0 0] known)]
                 (/ (+ 0.5 (double same)) (+ 1.0 (double same) (double other))))
        :doubt (* 2.0 (/ (+ 0.5 (double other)) (+ 1.0 (double across) (double again))))
        :change (/ (+ 0.5 (double goes)) (+ 1.0 (double within) (double stays) (double goes)))
        :changes (* 2.0 (/ (+ 0.5 (double other*)) (inc (double again*))))})]))

(defn- wall
  "How likely the way is blocked: as often as it was while the place showed
  `look`. As far as that does not tell, as often as it was at all, if ways stay
  as they were when a place looks different, which `holds` says how often. What
  opens a door changes how it looks, and what else leads from there stays."
  [[often worth _ {:keys [holds]}] {:keys [walls ways]} at look a]
  (let [worth (double worth) holds (double holds) often (double often)
        weigh (fn [often [blocked free]] (/ (+ (* worth (double often)) (double blocked)) (+ worth (double blocked) (double free))))
        ever (get walls [at a] [0 0]) here (get ways [at look a] [0 0]) usual (double (weigh often ever))]
    (weigh (if (= ever here) usual (+ (* holds usual) (* (- 1.0 holds) often))) here)))

(defn- shown
  "Takes note of what `:then` tells: the place `at` shows the look. `wall` is
  what the way there told, if it did: [[place action] 0 if it was blocked,
  else 1]. `slip?` says that the agent went another way than it meant to, and
  `action` is what was done if it stayed."
  [{[at look wall slip? action] :then :as h}]
  (let [[way i] wall was (get-in h [:last at]) from (when wall (conj (vec (butlast way)) (:look h) (peek way))) change (when was [at was action])]
    (cond-> (-> h (dissoc :then) (assoc :at at :look look) (assoc-in [:last at] look) (update-in [:model :places at look] (fnil inc 0))
                (update :path (fnil conj []) {:at at :look look :wall wall :slip? slip? :from from :change change}))
      change (update-in [:model :changes change look] (fnil inc 0))
      from (update-in [:model :ways from] #(update (or % [0 0]) i inc))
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
  [hypotheses steps room]
  (let [says (juxt :id :turn :at) sorted (sort-by :cost hypotheses) least (double (:cost (first sorted)))
        weight (fn [h] (Math/exp (- least (double (:cost h)))))
        nothing (never steps)]
    (loop [[h & more] sorted open (double (reduce + 0.0 (map weight sorted))) kept 0.0 seen {} out []]
      (if (or (nil? h) (< open (* nothing kept)) (= room (count out)))
        out
        (let [w (double (weight h)) h (shown h) says (says h) model (:model h)]
          (if (some #(= model %) (seen says)) (recur more (- open w) kept seen out) (recur more (- open w) (+ kept w) (update seen says conj model) (conj out h))))))))

(defn- moved
  "What may have come of an action if a hypothesis holds. It did what it does,
  or, as rarely as that was so far, the agent went as any other action leads,
  or not at all."
  [{:keys [moves]} [_ _ slip :as habits] read {:keys [turn at model look] :as h} action]
  (let [a (get turn action) here (read (there h at (or a action))) slip (double slip) blocked? (fn [a] (double (wall habits model at look a)))
        then (fn [p [c look] place wall slip? done] (assoc h :cost (+ (double (:cost h)) (double (cost p)) (double c)) :then [place look wall slip? done]))]
    (if (nil? a)
      [(then 1.0 here at nil false action)]
      (let [others (disj (set (keys moves)) a) each (/ slip (inc (count others)))
            goes (fn [a p slip?] (let [to (mapv + at (moves a))] (then (* (double p) (- 1.0 (double (blocked? a)))) (read (there h to nil)) to [[at a] 1] slip? nil)))]
        (into [(goes a (- 1.0 slip) false)
               (then (* (- 1.0 slip) (double (blocked? a))) here at [[at a] 0] false a)
               (then (* each (reduce + 1.0 (map blocked? others))) here at nil true a)]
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

(defn- between
  "How the map of one is turned against that of another: which action there does
  what this one does here."
  [turn other]
  (into {} (map (fn [[action here]] [here (get other action)])) turn))

(defn- counted
  "What came of each of the `pairs` [from to]: {from {to times}}, and how much
  what is usual counts against one time: how often another came of the same
  than before, against how often it was the same again."
  [pairs]
  (let [[came same other] (reduce (fn [[came same other] [a b]]
                                    (let [before (get came a)]
                                      [(update-in came [a b] (fnil inc 0))
                                       (if (get before b) (inc (long same)) same)
                                       (if (and before (not (get before b))) (inc (long other)) other)]))
                                  [{} 0 0] pairs)]
    {:came came :doubt (/ (+ 0.5 (double other)) (+ 0.5 (double same)))}))

(defn- way
  "The way that leaves a visit with `action`: [thing place action], as the map
  of the thing has it. An action that moves nothing is itself on any map, and
  no action is none."
  [{:keys [id turn path]} action]
  [id (:at (peek path)) (get turn action action)])

(defn- links
  "Where ways out of one thing led in another, and where things were entered.
  An action that leads into something, and out of it, is no other than one that
  leads to the next place, only that the place is on another map."
  [{:keys [past after]}]
  (let [into-it (fn [{:keys [id path]}] [id (:at (first path))])
        ways (fn [visits] (map (fn [[a b]] [(way a (:came b)) (conj (into-it b) (between (:turn a) (:turn b)))]) (partition 2 1 visits)))]
    {:ways (counted (concat (ways past) (ways after))) :entered (counted (map into-it (concat past after)))}))

(defn- share
  "How likely `b` comes of `a`, as far as counted, else as `usual`."
  [{:keys [came doubt]} a b usual]
  (let [came (get came a)] (/ (+ (double (get came b 0)) (* (double doubt) (double usual))) (+ (double (reduce + 0 (vals came))) (double doubt)))))

(defn- begun
  "The hypotheses at the first look at something. `action` led there."
  [{:keys [models next moves turns turned past] :as state} read action]
  (let [likely (following state) n (count (val (first moves))) all (double (reduce + 0 (vals turned)))
        {:keys [ways entered]} (links state) from (peek past) out (when from (way from action))
        ;; the way tells what it leads to, as far as it was gone
        prior (fn [id at turn usual] (cost (if from (share ways out [id at (when (get-in ways [:came out]) (between (:turn from) turn))] usual) usual)))
        fresh {:id next :turn (first turns) :model {:places {} :walls {} :visits 0} :came action :cost (+ (double (prior next nil (first turns) (likely next))) (double (first (read [nil]))))}]
    (cons (assoc fresh :then [(vec (repeat n 0.0)) (second (read [nil])) nil])
          (for [[id model] models
                :let [there (likely id) size (double (count (:places model)))]
                [at names] (:places model)
                :let [[c look] (read [names]) here (* (double there) (double (share entered id at (/ 1.0 size))))]
                turn turns]
            {:id id :turn turn :model model :came action :then [at look nil]
             :cost (+ (double c) (double (prior id at turn (* here (/ (+ (double (get turned turn 0)) (/ 1.0 (count turns))) (inc all))))))}))))

(defn- left
  "Remembers what the agent was at."
  [{:keys [hypotheses next] :as state}]
  (if-let [{:keys [id turn model path came]} (first hypotheses)]
    (cond-> (-> state (assoc-in [:models id] (update model :visits inc)) (assoc :hypotheses []) (update :past conj {:id id :turn turn :came came :known? (not= id next) :path path}))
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
  [state read h price action]
  (let [ended (when h (conj (:ended h []) (dissoc h :ended))) price (+ (double price) (double (:cost h 0.0)))]
    (map #(cond-> (assoc % :cost (+ price (double (:cost %)))) h (assoc :ended ended)) (begun (if h (known-by state h) state) read action))))

(defn- leaving
  "How likely each way leads to something else: as often as it did so far, and
  as far as that does not tell, as often as any step did. How much one time
  tells is counted: whether ways that led out once did so again. Stairs do,
  where something was put in place of another it does not."
  [{:keys [models steps past] :as state}]
  (let [ever (/ (+ 0.5 (double (reduce + 0 (map :visits (vals models))))) (+ 1.0 (double steps)))
        out (into {} (map (fn [[way to]] [way (long (reduce + (vals to)))])) (get-in (links state) [:ways :came]))
        ;; how often it was taken and led nowhere else. One that moves nothing has no walls
        stayed (memoize (fn [{:keys [walls changes]} at a]
                          (if-let [[blocked free] (get walls [at a])]
                            (+ (long blocked) (long free))
                            (reduce-kv (fn [n [on _ action] came] (if (and (= on at) (= action a)) (+ (long n) (long (reduce + (vals came)))) n)) 0 changes))))
        [same other] (reduce (fn [[same other] [[id at a] n]] [(+ (long same) (dec (long n))) (+ (long other) (long (stayed (models id) at a)))]) [0 0] out)
        doubt (/ (+ 0.5 (double other)) (+ 0.5 (double same)))]
    (fn [{:keys [id turn at model]} action]
      (let [a (get turn action action) gone (double (get out [id at a] 0))]
        (/ (+ gone (* doubt ever)) (+ gone doubt (double (stayed model at a))))))))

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
  (let [likely ((:likely state #(likelihoods state %)) sensed) habits (habits state) read (memoize (fn [shown] (reading state (peek habits) likely shown)))
        best (first hypotheses) leaves (memoize (leaving (update state :past into (:ended best))))
        here (when action (mapcat (fn [h] (let [stays (cost (- 1.0 (double (leaves h action))))] (map #(update % :cost + stays) (moved state habits read h action)))) hypotheses))
        there (elsewhere state read best (if (seq here) (cost (leaves best action)) 0.0) action)
        hs (best-first (concat here there) (:steps state) (when (seq here) (:room config))) least (double (:cost (first hs)))]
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
        model (reduce (fn [model {:keys [at look wall from change]}]
                        (let [shown (less (get-in model [:places at]) look) [way i] wall came (when change (less (get-in model [:changes change]) look))]
                          (cond-> (if (empty? shown) (update model :places dissoc at) (assoc-in model [:places at] shown))
                            wall (update-in [:walls way] update i dec)
                            from (update-in [:ways from] update i dec)
                            change (update :changes #(if (empty? came) (dissoc % change) (assoc % change came))))))
                      (-> (models id) (update :visits dec) (update :slips (fnil - 0) (count (filter :slip? path)))) path)]
    (cond-> (if (zero? (long (:visits model))) (update state :models dissoc id) (assoc-in state [:models id] model))
      known? (update-in [:turned turn] dec))))

(defn- drawn
  "The model of a thing as these visits to it showed it."
  [visits]
  (reduce (fn [model {:keys [at look wall slip? from change]}]
            (let [[way i] wall tally #(update (or % [0 0]) i inc)]
              (cond-> (update-in model [:places at look] (fnil inc 0))
                wall (update-in [:walls way] tally)
                from (update-in [:ways from] tally)
                change (update-in [:changes change look] (fnil inc 0))
                slip? (update :slips inc))))
          {:places {} :walls {} :visits (count visits) :slips 0} (mapcat :path visits)))

(defn- renamed
  "The state had each visit been to the thing that `named` says, for all visits
  to `id`. The one that is still `:open?` is not part of a model yet."
  [{:keys [past after] :as state} id named]
  (let [rename (fn [visit] (if (= id (:id visit)) (assoc visit :id (named visit)) visit)) past (mapv rename past) after (map rename after)
        now (group-by :id (remove :open? (concat past after))) ids (distinct (map named (filter #(= id (:id %)) (concat (:past state) (:after state)))))]
    (assoc state :past past :after after :next (reduce max (:next state) (map inc ids))
           :models (into (dissoc (:models state) id) (keep #(when-let [visits (now %)] [% (drawn visits)])) ids))))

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
      (let [named (map vector (cons id (iterate inc next)) groups)]
        (renamed state id (fn [{:keys [path]}] (or (some (fn [[id places]] (when (some places (map :at path)) id)) named) id)))))))

(defn- mixture
  "How surprising it is which of its looks a place shows, all times together."
  ^double [names]
  (let [n (double (reduce + 0 (vals names)))] (reduce (fn [s c] (- (double s) (* (double c) (Math/log (/ (double c) n))))) 0.0 (vals names))))

(defn- splits
  "Each thing taken for two, where visits to it differ most, those that differ
  most first: [what is tried, the state then]. It is where the same led to this
  in one visit and to that in another: to get to a place, or to do something
  there while it showed a look."
  [{:keys [models past next] :as state}]
  (let [came (fn [{:keys [path]}] (into {} (keep (fn [[on entries]] (let [looks (distinct (map :look entries))] (when (= 1 (count looks)) [on (first looks)]))))
                                        (group-by #(or (:change %) [(:at %)]) path)))]
    (->> (keys models)
         (keep (fn [id]
                 (let [mixed (for [[on looks] (update-vals (group-by first (mapcat came (filter #(and (= id (:id %)) (not (:open? %))) past))) #(frequencies (map second %))) :when (< 1 (count looks))]
                               [(mixture looks) on (key (apply max-key val (sort-by key looks)))])]
                   (when (seq mixed)
                     (let [[much on usual] (last (sort-by first mixed))]
                       [much [[:split id on usual] (renamed state id #(if (and (not (:open? %)) (not= usual (get (came %) on usual))) next id))]])))))
         (sort-by (comp - first)) (map second))))

(defn- stitched
  "The state with visits made one where the second only goes on with the first:
  it starts where the action that led there leads to on the same map."
  [{:keys [past moves] :as state}]
  (let [goes-on (fn [done {:keys [id turn came path] :as visit}]
                  (let [before (peek done) at (:at (first path)) {was :at shown :look} (peek (:path before)) a (get turn came)
                        i (when (and came before (= [id turn] [(:id before) (:turn before)]))
                            (cond (= at was) 0 (and a (= at (mapv + was (moves a)))) 1))]
                    (if-not i
                      (conj done visit)
                      (conj (pop done)
                            (assoc before :open? (:open? visit)
                                   :path (-> (:path before)
                                             (conj (assoc (first path) :wall (when a [[was a] i]) :from (when a [was shown a]) :change (when (zero? (long i)) [at shown (or a came)])))
                                             (into (rest path))))))))
        now (reduce goes-on [] past)]
    (if (= (count now) (count past))
      state
      (reduce (fn [state id] (renamed state id (constantly id)))
              (assoc state :past now :models {} :turned (frequencies (map :turn (filter #(and (:known? %) (not (:open? %))) now))))
              (distinct (map :id now))))))

(defn- joins
  "What was taken for a way into something else taken for a step to the next
  place, for each kind of such ways, those gone most first: all that lead from
  one map to another one laid over it the same way, or to elsewhere on the same.
  Either what came after was at the thing before, or the other way round. That
  saves the price of the ways. What costs more than that, as places would show
  now this and now that, is left out. Gives [what is tried, the state then]."
  [{:keys [models past moves log] :as state}]
  (let [kind (fn [a {:keys [came turn] :as b}]
               (when (and came (= turn (:turn a)) (models (:id a)) (models (:id b)))
                 (let [was (:at (peek (:path a))) step (moves (get turn came))] [(:id a) (:id b) (mapv - (if step (mapv + was step) was) (:at (first (:path b))))])))
        laid (fn [visit id by]
               (let [on #(mapv + % by) move #(when % (update % 0 on))]
                 (assoc visit :id id :known? true
                        :path (mapv #(-> % (update :at on) (update :wall (fn [w] (when w (update w 0 move)))) (update :from move) (update :change move)) (:path visit)))))
        ;; each goes on where the one before is by now
        along (fn [wanted visits kind by-of]
                (first (reduce (fn [[done before by] visit]
                                 (if (and before (= wanted (kind before visit)))
                                   (let [by (mapv + by (by-of wanted))] [(conj done (laid visit (:id (peek done)) by)) visit by])
                                   [(conj done visit) visit (mapv (constantly 0.0) (peek wanted))]))
                               [[] nil nil] visits)))
        mixed (fn [state] (reduce + 0.0 (mapcat #(map mixture (vals (:places %))) (vals (:models state))))) now (double (mixed state))]
    (for [[wanted n] (sort-by (fn [[kind n]] [(- (long n)) kind]) (frequencies (keep (fn [[a b]] (kind a b)) (partition 2 1 past))))
          [way past] [[:on (along wanted past kind peek)]
                      [:back (vec (rseq (along wanted (rseq past) #(kind %2 %1) #(mapv - (peek %)))))]]
          :let [joined (stitched (assoc state :past past))]
          :when (< (- (double (mixed joined)) now) (* (double n) (cost (never (count log)))))]
      [[way wanted] joined])))

(defn- sorted-out
  "Goes through the visits once more, each as if it had not been, with all that
  is known from the others. What was taken for two things may be one, or the
  other way round. As long as that makes all of it less surprising.

  No visit alone gains by leaving what was mixed up of two things, so each
  thing is tried as two as well, and what led elsewhere as a step on the same
  map (split and merge as in Jain and Neal 2004)."
  [{:keys [log] :as state}]
  (let [all (count log)
        ended (fn [state] (if-let [h (first (:hypotheses state))] (known-by state h) state))
        once (fn [state]
               (loop [state (assoc state :surprise 0.0) [visit & more] (:past state) from 0 done []]
                 (let [to (+ from (count (:path visit))) [[action sensed] & steps] (subvec log from to)
                       state (-> (if more (without state visit) state) (assoc :hypotheses [] :past done :after more :steps (- all (count (:path visit)))))
                       {more :after :as state} (if (contains? (:models state) (:id visit)) (apart state (:id visit)) state)
                       seen (went state (cons [action sensed] steps))]
                   (if (seq more)
                     (let [seen (ended seen)] (recur seen more to (:past seen)))
                     (dissoc seen :after)))))
        ;; the last visit still goes on
        whole (fn [state] (let [h (first (:hypotheses state))] (-> (reduce (fn [state h] (left (assoc state :hypotheses [h]))) state (:ended h)) (update :past conj (assoc h :open? true)))))
        less? (fn [a b] (< (double (:surprise a)) (- (double (:surprise b)) 1.0e-6)))
        settled (fn [state] (loop [state (once state)] (let [other (once (whole state))] (if (less? other state) (recur other) state))))]
    ;; one time through tells whether a try is any good, and one that was not
    ;; is not made again
    (loop [state (settled (whole state)) better? false refused #{}]
      (let [now (whole state)
            [other refused] (reduce (fn [[_ refused] [what other]]
                                      (if (refused what)
                                        [nil refused]
                                        (let [other (once other)] (if (less? other state) (reduced [other refused]) [nil (conj refused what)]))))
                                    [nil refused] (concat (joins now) (splits now)))]
        (cond other (recur other true refused) better? (settled now) :else state)))))

(defn- named-as-before
  "Gives things the names they had: each the one it mostly had `before`, if no
  other had it more. What else is remembered goes by those names."
  [before {:keys [models next] :as state}]
  (let [had (frequencies (filter (fn [[now old]] (and now old)) (map vector (map first (trail state)) (map first (trail before)))))
        ;; what is not known yet is always called the next
        [names] (reduce (fn [[names taken] [[now old] _]] (if (or (names now) (taken old) (= now next)) [names taken] [(assoc names now old) (conj taken old)]))
                        [{} #{}] (sort-by (fn [[pair times]] [(- (long times)) pair]) had))
        fresh (reduce max (long (:next before)) (map inc (vals names))) others (sort (remove #(or (names %) (= next %)) (keys models)))
        names (into names (map vector (concat others [next]) (iterate inc fresh)))
        rename (fn [visit] (update visit :id names))]
    (assoc state :next (names next) :models (update-keys models names) :past (mapv rename (:past state))
           :hypotheses (mapv #(cond-> (rename %) (:ended %) (update :ended (partial mapv rename))) (:hypotheses state)))))

(defn- again
  "Goes through all that happened once more, with what is known by now. How the
  actions move is looked for each time: what does not show clearly may hold
  nevertheless."
  [{:keys [log looks moves] :as before}]
  (let [state before names (mapv peek log) sensations (mapv second log)
        [looks names] (if moves (looks/reconsider looks sensations names (trail state)) (looks/reconsider looks sensations names))
        n (count log) starts (set (reductions + 0 (map #(count (:path %)) (concat (:past state) (:ended (first (:hypotheses state)))))))
        ranked (relations/ranked names (vec (map-indexed (fn [i [a]] (when-not (and moves (starts i)) a)) log)))
        state (assoc state :looks looks :log (mapv (fn [entry name] (assoc entry 2 name)) log names) :next-fit (* 2 n))
        ;; the looks stay as they are meanwhile, so each sensation is weighed once
        state (assoc state :likely (memoize #(likelihoods state %)))
        ;; Early on nothing tells yet whether places keep to their look, and a
        ;; view that began with doubt confirms itself. So how actions move is
        ;; judged as if they did, and only then whether they do. What came since
        ;; the last time is enough to find what may be better, all of it decides
        view (memoize (fn [moves firm] (replayed (assoc state :firm firm) moves)))
        actions (distinct (keep first log))
        lately (memoize #(:surprise (replayed (assoc state :firm [n n] :log (subvec (:log state) (quot n 2))) %)))
        found (relations/search ranked actions lately)
        least #(when (seq %) (apply min-key :surprise %))
        best (least (for [moves (distinct (if moves (cons moves found) found)) firm [[n n] [0 0]]] (view moves firm)))
        ;; a place may change while the agent is there, as a door does. That it
        ;; shows something else in another visit speaks for another thing
        best (when best (least (map #(view (:moves best) %) [[n n] [n 0]])))]
    (dissoc (if best (cond->> (sorted-out best) moves (named-as-before before)) state) :likely)))

(defn- mistaken?
  "Whether what was sensed so far makes more looks than are known, or fewer,
  now that all of what was left can be compared."
  [{:keys [log looks] :as state}]
  (not= (count (:looks looks)) (count (:looks (first (looks/reconsider looks (mapv second log) (mapv peek log) (trail state)))))))

(defn observe
  "`action` led to `sensed`. Without an action the agent is somewhere, at
  something it knows or does not know. Without `learn?` it finds its way, but
  knows no more than before afterwards.

  When a thing was left, what was sensed at it is gone through, as two looks
  may have been taken for one. All else takes longer, and is gone through when
  there is twice as much of it."
  ([state action sensed] (observe state action sensed true))
  ([{:keys [moves past] :as state} action sensed learn?]
   (let [followed (if moves (follow state action sensed) state)]
     (if-not learn?
       (merge followed (select-keys state [:models :past :turned :next :steps]))
       (let [h (first (:hypotheses followed))
             [looks look] (if h (let [look (:look h)] (looks/learn (:looks followed) sensed (if (= look (:next (:looks followed))) :new look))) (looks/learn (:looks followed) sensed))
             state (-> followed (assoc :looks looks) (update :log conj [action sensed look]))]
         (if (or (<= (long (:next-fit state)) (count (:log state))) (and (< (count past) (count (:past state))) (mistaken? state))) (again state) state))))))

(defn expected
  "What the agent will most likely sense after an action, nil if that is
  something at a place it has not seen."
  [{:keys [hypotheses moves looks models past] :as state} action]
  (let [habits (habits state) {:keys [change changes]} (peek habits) change (double change) changes (double changes) best (first hypotheses)
        leaves (leaving (update state :past into (:ended best)))
        shows (fn [votes [names was came] w]
                (let [w (double w) n (double (reduce + 0 (vals names))) times (double (reduce + 0 (vals came))) of (fn [votes counts n w] (reduce (fn [v [look c]] (update v look (fnil + 0.0) (* (double w) (/ (double c) (double n))))) votes counts))]
                  (cond (zero? n) (update votes :unseen + w)
                        was (let [usual (/ changes (+ times changes))]
                              (-> votes (of came (+ times changes) w) (update was (fnil + 0.0) (* w usual (- 1.0 change))) (of names n (* w usual change))))
                        :else (of votes names (inc n) w))))
        votes (reduce (fn [votes {:keys [turn at look model cost] :as h}]
                        (let [gone (double (leaves h action)) w (* (- 1.0 gone) (Math/exp (- (double cost)))) a (get turn action) p (if a (double (wall habits model at look a)) 1.0)
                              ;; where the way led before
                              out (get-in (links (update state :past into (:ended h))) [:ways :came (way h action)]) n (double (reduce + 0 (vals out)))]
                          (reduce (fn [votes [[id to] times]] (if-let [names (get-in models [id :places to])] (shows votes [names] (* gone (Math/exp (- (double cost))) (/ (double times) n))) votes))
                                  (cond-> (shows votes (there h at (or a action)) (* w p)) a (shows (there h (mapv + at (moves a)) nil) (* w (- 1.0 p))))
                                  out)))
                      {:unseen 0.0} hypotheses)
        look (key (apply max-key val votes))]
    (when-not (= :unseen look) (looks/pattern looks look))))

(defn known
  "What the ways tell, for those who plan: how likely one is blocked, what came
  of each that led to something else, how likely it does so again, and how
  likely an action that moves nothing changes a place that shows `look`. Where
  it was not tried yet, that is as likely as it did so at any of the places
  where it was, however often that was."
  [{:keys [models moves] :as state}]
  (let [habits (habits state) best (first (:hypotheses state)) {:keys [changes]} (peek habits) state (update state :past into (:ended best))
        [did tried] (reduce-kv (fn [[did tried] [_ was action] came] (if (moves action) [did tried] [(if (some #(not= was %) (keys came)) (inc (long did)) did) (inc (long tried))]))
                               [0 0] (into {} (mapcat (fn [[id model]] (map (fn [[[at was action] came]] [[[id at] was action] came]) (:changes model)))) (assoc models (:id best) (:model best))))
        usual (/ (+ 0.5 (double did)) (+ 1.0 (double tried)))]
    {:wall-of (partial wall habits) :ways (get-in (links state) [:ways :came]) :leaves (leaving state)
     :changes-of (fn [model at look action]
                   (let [came (get-in model [:changes [at look action]]) n (double (reduce + 0 (vals came)))]
                     (/ (+ (- n (double (get came look 0))) (* (double changes) usual)) (+ n (double changes)))))}))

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
        goes (fn [{:keys [turn model last]} at action]
               (when at
                 (let [a (get turn action) to (mapv + at (moves a))]
                   (cond (< 0.5 (double (wall habits model at (get last at) a))) at (contains? (:places model) to) to))))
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
