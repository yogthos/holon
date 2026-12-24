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
  {:looks looks/nothing :models {} :next 0 :moves nil :turns nil :turned {} :log [] :hypotheses [] :next-fit 48})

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
  "The hypotheses worth keeping. Two that say the same are one."
  [hypotheses]
  (let [sorted (sort-by :cost hypotheses) least (double (:cost (first sorted) 0.0))]
    (loop [[h & more] sorted seen #{} out []]
      (cond (or (nil? h) (< (+ least (double (:margin config))) (double (:cost h))) (= (:most config) (count out))) out
            (seen [(:id h) (:turn h) (:at h)]) (recur more seen out)
            :else (recur more (conj seen [(:id h) (:turn h) (:at h)]) (conj out h))))))

(defn- wall [model at a] (let [[blocked free] (get-in model [:walls [at a]] [0 0])] (/ (+ 0.5 (double blocked)) (+ 1.0 (double blocked) (double free)))))

(defn- shown [h at look] (-> h (assoc :at at :look look) (update-in [:model :places at look] (fnil inc 0))))

(defn- moved
  "What may have come of an action if a hypothesis holds."
  [{:keys [moves] :as state} read {:keys [turn at model] :as h}  action]
  (let [a (get turn action) here (read (get-in model [:places at])) stay (fn [h c] (shown (update h :cost + (double c) (double (first here))) at (second here)))]
    (if (nil? a)
      [(stay h 0.0)]
      (let [to (mapv + at (moves a)) p (double (wall model at a)) [c look] (read (get-in model [:places to]))
            note (fn [h i] (update-in h [:model :walls [at a]] #(update (or % [0 0]) i inc)))]
        [(-> h (update :cost + (cost (- 1.0 p)) (double c)) (note 1) (shown to look))
         (stay (note h 0) (cost p))]))))

(defn- begun
  "The hypotheses at the first look at something."
  [{:keys [models next moves turns turned]} read]
  (let [visits (double (reduce + 0 (map :visits (vals models)))) n (count (val (first moves))) all (double (reduce + 0 (vals turned)))
        fresh {:id next :turn (first turns) :model {:places {} :walls {} :visits 0} :cost (+ (cost (/ 1.0 (inc visits))) (double (first (read nil))))}]
    (cons (shown fresh (vec (repeat n 0.0)) (second (read nil)))
          (for [[id model] models
                :let [prior (cost (/ (double (:visits model)) (inc visits) (count (:places model))))]
                [at names] (:places model)
                :let [[c look] (read names) c (+ prior (double c))]
                :when (< c (+ (double (:cost fresh)) (double (:margin config))))
                turn turns]
            (shown {:id id :turn turn :model model :cost (+ c (cost (/ (+ (double (get turned turn 0)) (/ 1.0 (count turns))) (inc all))))} at look)))))

(defn- left
  "Remembers what the agent was at."
  [{:keys [hypotheses next] :as state}]
  (if-let [{:keys [id turn model]} (first hypotheses)]
    (cond-> (-> state (assoc-in [:models id] (update model :visits inc)) (assoc :hypotheses []))
      (= id next) (update :next inc)
      (not= id next) (update-in [:turned turn] (fnil inc 0)))
    state))

(defn- follow
  "One step of the hypotheses. Returns the state, with the look it was."
  [state action sensed]
  (let [likely (likelihoods state sensed) read (memoize (fn [names] (reading state likely names)))]
    (if (nil? action)
      (let [state (left state)] (assoc state :hypotheses (best-first (begun state read))))
      (let [hs (best-first (mapcat #(moved state read % action) (:hypotheses state))) least (double (:cost (first hs)))]
        (assoc state :hypotheses (mapv #(update % :cost - least) hs))))))

;; ------------------------------------------------------------------ learning

(defn- again
  "Goes through all that happened once more, with what is known by now."
  [{:keys [log looks moves trail] :as state}]
  (let [names (mapv peek log) sensations (mapv second log)
        [looks names] (if (every? some? trail) (looks/reconsider looks sensations names trail) (looks/reconsider looks sensations names))
        found (or (ways (displacement/fit names (mapv #(if-some [a (first %)] a ::displacement/gap) (rest log)) {:rings 0})) moves)
        state (assoc state :looks looks :log (mapv (fn [entry name] (assoc entry 2 name)) log names) :next-fit (* 2 (count log)))]
    (if (nil? found)
      state
      (reduce (fn [state [action sensed]] (let [state (follow state action sensed) h (first (:hypotheses state))] (update state :trail conj [(:id h) (:at h)])))
              (assoc state :moves found :turns (turns-of found) :turned {} :models {} :next 0 :hypotheses [] :trail [])
              log))))

(defn observe
  "`action` led to `sensed`. Without an action the agent is somewhere, at
  something it knows or does not know."
  [{:keys [moves] :as state} action sensed]
  (let [state (if moves (follow state action sensed) state) h (first (:hypotheses state))
        [looks look] (if h (let [look (:look h)] (looks/learn (:looks state) sensed (if (= look (:next (:looks state))) :new look))) (looks/learn (:looks state) sensed))
        state (-> state (assoc :looks looks) (update :log conj [action sensed look]) (update :trail (fnil conj []) (when h [(:id h) (:at h)])))]
    (if (<= (long (:next-fit state)) (count (:log state))) (again state) state)))

(defn expected
  "What the agent will sense after an action, nil if it is not sure."
  [{:keys [hypotheses moves looks]} action]
  (let [votes (reduce (fn [votes {:keys [turn at model cost]}]
                        (let [w (Math/exp (- (double cost))) a (get turn action) p (if a (double (wall model at a)) 1.0)
                              vote (fn [votes place w] (let [names (get-in model [:places place]) n (inc (double (reduce + 0 (vals names))))]
                                                         (reduce (fn [v [look c]] (update v look (fnil + 0.0) (* (double w) (/ (double c) n)))) votes names)))]
                          (cond-> (-> votes (update :all + w) (vote at (* w p))) a (vote (mapv + at (moves a)) (* w (- 1.0 p))))))
                      {:all 0.0} hypotheses)
        [look w] (when (next votes) (apply max-key val (dissoc votes :all)))]
    (when (and look (< (* 0.5 (double (:all votes))) (double w))) (looks/pattern looks look))))

(defn outline [{:keys [models next hypotheses moves turns log]}]
  {:things (count models) :places (sort (map (comp count :places) (vals models))) :moves moves :turns (count turns) :steps (count log)})
