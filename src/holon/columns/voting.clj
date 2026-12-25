(ns holon.columns.voting
  "Several columns, each with models of its own of what it senses, that agree on
  what they are at. After the voting of Monty (tbp.monty, evidence_matching,
  MIT license) and the lateral connections of Hawkins et al. 2017.

  In Monty columns have the same names for the same things, and know how far
  their sensors are from each other. Here neither is given. What a hypothesis
  of one column means for those of another is learned from what both held at
  the same time.

  A vote does not become evidence of the column that hears it. All columns
  sense apart from each other, so what each found out by itself is weighed
  together only when it is asked for. Otherwise a column would hear its own
  opinion come back as if it were news."
  (:require [holon.columns.models :as models]))

(defn columns [n] {:columns (vec (repeat n models/nothing)) :held nil :meant {}})

(defn- held
  "What a column took itself to be at in each step so far: [thing turn place]."
  [{:keys [past hypotheses]}]
  (let [h (first hypotheses)]
    (into [] (mapcat (fn [{:keys [id turn path]}] (map (fn [{:keys [at]}] [id turn at]) path))) (cond-> (vec past) h (-> (into (:ended h)) (conj h))))))

(defn- told
  "How often each went with each: {what one held {what the other held times}}.
  With it, how much one time tells: how often the other was as it had been
  before with the same, against how often it was not."
  [ones others]
  (let [[counts same other] (reduce (fn [[counts same other] [a b]]
                                      (let [came (get counts a)]
                                        [(assoc counts a (update came b (fnil inc 0)))
                                         (if (get came b) (inc (long same)) same)
                                         (if (and came (not (get came b))) (inc (long other)) other)]))
                                    [{} 0 0] (map vector ones others))]
    {:counts counts :sums (update-vals counts #(double (reduce + 0 (vals %)))) :doubt (/ (+ 0.5 (double other)) (+ 0.5 (double same)))}))

(defn- between
  "How the map of one is turned against that of another: which action there does
  what this one does here. That stays the same however the thing is turned."
  [turn other]
  (into {} (map (fn [[action here]] [here (get other action)])) turn))

(defn- meaning
  "What column `a` held says about column `b`: which thing it is, how its map is
  turned against this one, and which place it is. A visit tells once which
  things go together, however long it was."
  [a b]
  (let [visits (map (fn [[thing turn other to]] [thing other (between turn to)]) (dedupe (map (fn [[thing turn] [other to]] [thing turn other to]) a b))) n (double (count visits))]
    {:things (told (map first visits) (map second visits))
     :turns (told (map (juxt first second) visits) (map peek visits))
     :places (told (map (fn [[thing _ at] [other]] [thing other at]) a b) (map peek b))
     :usual (update-vals (frequencies (map second visits)) #(/ (double %) n))}))

(defn observe
  "All columns are moved by the same action, and each has a sensation of its
  own. Without `learn?` they know no more than before afterwards."
  ([state action sensations] (observe state action sensations true))
  ([{:keys [columns] :as state} action sensations learn?]
   (let [columns (mapv #(models/observe %1 action %2 learn?) columns sensations)
         ;; what is held for good only changes when something was left or sorted out
         stamp (mapv (juxt #(count (:past %)) :next-fit) columns)]
     (if (= stamp (:held state))
       (assoc state :columns columns)
       (let [held (mapv #(delay (held %)) columns) n (range (count columns))]
         {:columns columns :held stamp
          ;; worked out when it is asked for
          :meant (into {} (for [a n b n :when (not= a b)] [[a b] (delay (meaning @(held a) @(held b)))]))})))))

(defn- share
  "How likely `b` is given `a`, falling back on `usual`."
  [{:keys [counts sums doubt]} a b usual]
  (/ (+ (double (get-in counts [a b] 0)) (* (double doubt) (double usual))) (+ (double (get sums a 0.0)) (double doubt))))

(defn- heard
  "How much more likely than without it the vote of a column makes a hypothesis.
  `places` and `turns` are how many there are to choose from."
  [means votes between {:keys [id turn at]} places turns]
  (let [met (double (get-in means [:usual id] 0.0))]
    (if (zero? met)
      1.0
      (reduce (fn [sum [[thing to there] p]]
                (+ (double sum)
                   (* (double p) (/ (double (share (:things means) thing id met)) met)
                      (double turns) (double (share (:turns means) [thing id] (between to turn) (/ 1.0 (double turns))))
                      (double places) (double (share (:places means) [thing id there] at (/ 1.0 (double places)))))))
              0.0 votes))))

(defn- odds [{:keys [hypotheses]}]
  (let [weights (mapv #(Math/exp (- (double (:cost %)))) hypotheses) all (double (reduce + 0.0 weights))]
    (mapv #(/ (double %) all) weights)))

(defn agreed
  "Column `i` with its hypotheses weighed by what all columns found out."
  [{:keys [columns meant]} i]
  (let [column (columns i) votes (for [j (range (count columns)) :when (and (not= i j) (meant [j i]) (seq (:hypotheses (columns j))))]
                                   [@(meant [j i]) (reduce (fn [m [{:keys [id turn at]} p]] (update m [id turn at] (fnil + 0.0) p)) {} (map vector (:hypotheses (columns j)) (odds (columns j))))])]
    (if (or (empty? votes) (empty? (:hypotheses column)))
      column
      (let [between (memoize between)
            places (memoize (fn [id] (max 1 (count (get-in column [:models id :places])))))
            weighed (sort-by :cost (map (fn [h] (reduce (fn [h [means vote]] (update h :cost - (Math/log (double (heard means vote between h (places (:id h)) (max 1 (count (:turns column)))))))) h votes)) (:hypotheses column)))
            least (double (:cost (first weighed)))]
        (assoc column :hypotheses (mapv #(update % :cost - least) weighed))))))

(defn recognized
  "What column `i` calls the thing all are at, and how sure that is."
  [state i]
  (models/recognized (agreed state i)))

(defn expected
  "What column `i` will most likely sense after an action."
  [state i action]
  (models/expected (agreed state i) action))
