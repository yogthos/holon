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
  {:looks looks/nothing :models {} :next 0 :moves nil :turns nil :turned {} :log [] :past [] :hypotheses [] :next-fit 48})

(def ^:private config {:margin 12.0 :most 64 :history 4096})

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

(defn- best-first
  "The hypotheses worth keeping. Two that say the same are one: at the same
  place of the same map. Maps still being drawn may differ."
  [hypotheses]
  (let [says (juxt :id :turn :at :model)
        sorted (sort-by :cost hypotheses) least (double (:cost (first sorted) 0.0))]
    (loop [[h & more] sorted seen #{} out []]
      (cond (or (nil? h) (< (+ least (double (:margin config))) (double (:cost h))) (= (:most config) (count out))) out
            (seen (says h)) (recur more seen out)
            :else (recur more (conj seen (says h)) (conj out h))))))

(defn- wall [model at a] (let [[blocked free] (get-in model [:walls [at a]] [0 0])] (/ (+ 0.5 (double blocked)) (+ 1.0 (double blocked) (double free)))))

(defn- shown
  "The place `at` shows the look. `wall` is what the way there told, if it did:
  [[place action] 0 if it was blocked, else 1]."
  [h at look wall]
  (let [[way i] wall]
    (cond-> (-> h (assoc :at at :look look) (update-in [:model :places at look] (fnil inc 0))
                (update :path (fnil conj []) {:at at :look look :wall wall}))
      wall (update-in [:model :walls way] #(update (or % [0 0]) i inc)))))

(defn- moved
  "What may have come of an action if a hypothesis holds."
  [{:keys [moves] :as state} read {:keys [turn at model] :as h}  action]
  (let [a (get turn action) here (read (get-in model [:places at])) stay (fn [c wall] (shown (update h :cost + (double c) (double (first here))) at (second here) wall))]
    (if (nil? a)
      [(stay 0.0 nil)]
      (let [to (mapv + at (moves a)) p (double (wall model at a)) [c look] (read (get-in model [:places to]))]
        [(-> h (update :cost + (cost (- 1.0 p)) (double c)) (shown to look [[at a] 1]))
         (stay (cost p) [[at a] 0])]))))

(defn- begun
  "The hypotheses at the first look at something."
  [{:keys [models next moves turns turned]} read]
  (let [visits (double (reduce + 0 (map :visits (vals models)))) n (count (val (first moves))) all (double (reduce + 0 (vals turned)))
        fresh {:id next :turn (first turns) :model {:places {} :walls {} :visits 0} :cost (+ (cost (/ 1.0 (inc visits))) (double (first (read nil))))}]
    (cons (shown fresh (vec (repeat n 0.0)) (second (read nil)) nil)
          (for [[id model] models
                :let [prior (cost (/ (double (:visits model)) (inc visits) (count (:places model))))]
                [at names] (:places model)
                :let [[c look] (read names) c (+ prior (double c))]
                :when (< c (+ (double (:cost fresh)) (double (:margin config))))
                turn turns]
            (shown {:id id :turn turn :model model :cost (+ c (cost (/ (+ (double (get turned turn 0)) (/ 1.0 (count turns))) (inc all))))} at look nil)))))

(defn- left
  "Remembers what the agent was at."
  [{:keys [hypotheses next] :as state}]
  (if-let [{:keys [id turn model path]} (first hypotheses)]
    (cond-> (-> state (assoc-in [:models id] (update model :visits inc)) (assoc :hypotheses []) (update :past conj {:id id :turn turn :known? (not= id next) :path path}))
      (= id next) (update :next inc)
      (not= id next) (update-in [:turned turn] (fnil inc 0)))
    state))

(defn- follow
  "One step of the hypotheses. Returns the state, with the look it was."
  [state action sensed]
  (let [likely (likelihoods state sensed) read (memoize (fn [names] (reading state likely names)))]
    (if (nil? action)
      (let [state (left state) hs (best-first (begun state read)) least (double (:cost (first hs)))]
        (assoc state :hypotheses (mapv #(update % :cost - least) hs) :surprise (+ least (double (:surprise state 0.0)))))
      (let [hs (best-first (mapcat #(moved state read % action) (:hypotheses state))) least (double (:cost (first hs)))]
        (assoc state :hypotheses (mapv #(update % :cost - least) hs) :surprise (+ least (double (:surprise state 0.0))))))))

;; ------------------------------------------------------------------ learning

(defn- trail
  "At which place of which model the agent was at each step, as far as is known
  by now. What came later tells about it as well."
  [{:keys [past hypotheses]}]
  (into [] (mapcat (fn [{:keys [id path]}] (map (fn [{:keys [at]}] [id at]) path))) (cond-> past (seq hypotheses) (conj (first hypotheses)))))

(defn- went [state steps] (reduce (fn [state [action sensed]] (follow state action sensed)) state steps))

(defn- replayed
  "All that happened gone through again, had the actions moved like this from
  the start. `:surprise` is how surprising that would have been."
  [state moves]
  (went (assoc state :moves moves :turns (turns-of moves) :turned {} :models {} :next 0 :hypotheses [] :past [] :surprise 0.0) (:log state)))

(defn- without
  "The models as if a visit had not been."
  [{:keys [models] :as state} {:keys [id turn known? path]}]
  (let [less (fn [m k] (let [n (dec (long (get m k)))] (if (zero? n) (dissoc m k) (assoc m k n))))
        model (reduce (fn [model {:keys [at look wall]}]
                        (let [shown (less (get-in model [:places at]) look) [way i] wall]
                          (cond-> (if (empty? shown) (update model :places dissoc at) (assoc-in model [:places at] shown))
                            wall (update-in [:walls way] update i dec))))
                      (update (models id) :visits dec) path)]
    (cond-> (if (zero? (long (:visits model))) (update state :models dissoc id) (assoc-in state [:models id] model))
      known? (update-in [:turned turn] dec))))

(defn- sorted-out
  "Goes through the visits once more, each as if it had not been, with all that
  is known from the others. What was taken for two things may be one, or the
  other way round. As long as that makes all of it less surprising."
  [{:keys [log] :as state}]
  (let [visits (reduce (fn [visits [action :as step]] (if (nil? action) (conj visits [step]) (conj (pop visits) (conj (peek visits) step)))) [] log)
        once (fn [state]
               (reduce (fn [state [i steps]]
                         (if (= i (dec (count visits)))
                           (went (assoc state :hypotheses []) steps)
                           (let [past (:past state) seen (-> state (without (past i)) (assoc :hypotheses []) (went steps) left)]
                             (assoc seen :past (assoc past i (peek (:past seen)))))))
                       (assoc state :surprise 0.0) (map-indexed vector visits)))]
    (loop [state (once state)]
      (let [other (once state)]
        (if (< (double (:surprise other)) (- (double (:surprise state)) 1.0e-6)) (recur other) state)))))

(defn- again
  "Goes through all that happened once more, with what is known by now. How the
  actions move is what makes all of it least surprising."
  [{:keys [log looks moves] :as state}]
  (let [names (mapv peek log) sensations (mapv second log)
        [looks names] (if moves (looks/reconsider looks sensations names (trail state)) (looks/reconsider looks sensations names))
        n (count log) actions (mapv #(if-some [a (first %)] a ::displacement/gap) log)
        fit (fn [from to] (ways (displacement/fit (subvec names from to) (subvec actions (inc (long from)) to) {:rings 0})))
        state (assoc state :looks looks :log (mapv (fn [entry name] (assoc entry 2 name)) log names) :next-fit (* 2 n))
        ;; what much of it hides a part of it may show
        ways (distinct (keep identity [moves (fit 0 n) (fit 0 (quot n 2)) (fit (quot n 2) n)]))]
    (if (empty? ways) state (sorted-out (apply min-key :surprise (map #(replayed state %) ways))))))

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
  [{:keys [hypotheses moves looks]} action]
  (let [votes (reduce (fn [votes {:keys [turn at model cost]}]
                        (let [w (Math/exp (- (double cost))) a (get turn action) p (if a (double (wall model at a)) 1.0)
                              vote (fn [votes place w] (let [names (get-in model [:places place]) n (inc (double (reduce + 0 (vals names))))]
                                                         (if (empty? names)
                                                           (update votes :unseen + w)
                                                           (reduce (fn [v [look c]] (update v look (fnil + 0.0) (* (double w) (/ (double c) n)))) votes names))))]
                          (cond-> (vote votes at (* w p)) a (vote (mapv + at (moves a)) (* w (- 1.0 p))))))
                      {:unseen 0.0} hypotheses)
        look (key (apply max-key val votes))]
    (when-not (= :unseen look) (looks/pattern looks look))))

(defn outline [{:keys [models next hypotheses moves turns log]}]
  {:things (count models) :places (sort (map (comp count :places) (vals models))) :moves moves :turns (count turns) :steps (count log)})
