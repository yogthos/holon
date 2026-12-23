(ns holon.agent.relevance
  "Which senses matter, learned from what follows.

  A state per combination of everything sensed has to learn each combination
  from scratch, also when one sense says nothing. Here is counted what followed
  each action, by the look of every sense. A sense matters if results are more
  probable when told apart by it, or if it tells what a sense that matters will
  be like next. Looks that differ only in senses that do not matter are one
  state, and a look never seen before is known by those that do.

  Until some sense is shown to matter, all are kept: that nothing has happened
  yet is no evidence that nothing matters. Counts are kept by all senses, so a
  sense that starts to matter is taken back.

  A sense is the modality its adapter declares. What it means is not known
  here."
  (:require [clojure.set :as set]))

(def defaults
  {:concentration 0.5   ; Dirichlet prior on each kind of result
   :min-log-odds 3.0    ; about 20 to 1, to drop a sense or to take it back
   :same 0.9            ; shared inputs that make two looks of a sense the same
   :max-looks 256       ; per sense
   :max-rows 512        ; combinations of looks
   :every 8})           ; steps between two comparisons

;; :rows {key {:sensed id, :n, :at, :after {action {[outcome next-key] count}}}},
;; where a key is {sense look}. :relevant nil means all. :names {key name} for
;; keys with the relevant senses only.
(defn make-state
  ([] (make-state {}))
  ([opts] {:config (merge defaults opts) :looks {} :next-look 0 :rows {} :clock 0
           :relevant nil :generation 0 :names {}}))

(defn parts
  "The features of each sense, given a feature space whose blocks have a
  `:modality`."
  [space features]
  (reduce-kv (fn [m _ {:keys [modality offset width]}]
               (update m modality (fnil into #{})
                       (filter #(< -1 (- (long %) (long offset)) (long width))) features))
             {} (:blocks space)))

(defn- look-of
  "The look of one sense that these features have, a new one if none is alike."
  [st sense features]
  (let [{:keys [same max-looks]} (:config st)
        looks (get-in st [:looks sense])
        alike (fn [other]
                (if (and (empty? features) (empty? other))
                  1.0
                  (/ (double (count (filter other features)))
                     (double (max 1 (count features) (count other))))))
        [id most] (reduce-kv (fn [[_ most :as best] id other]
                               (let [a (double (alike other))]
                                 (if (or (nil? best) (> a (double most))) [id a] best)))
                             nil looks)]
    (if (and id (<= (double same) (double most)))
      [st id]
      (let [id (:next-look st)
            looks (if (< (count looks) (long max-looks)) looks (dissoc looks (reduce min (keys looks))))]
        [(assoc st :next-look (inc (long id)) :looks (assoc (:looks st) sense (assoc looks id features)))
         id]))))

(defn- relevant-part [st k] (if-let [r (:relevant st)] (select-keys k r) k))

(defn- name-of
  "[state name] for what is sensed. The first look of a kind lends it the name
  `sensed`. That one was given for all inputs together, and a small sense may
  change without changing it, so others get a name of their own."
  [st k sensed]
  (let [part (relevant-part st k)]
    (if-let [known (get-in st [:names part])]
      [st known]
      (let [taken? (or (contains? (:retired st) sensed) (some #{sensed} (vals (:names st))))
            new (if taken?
                  [:look (:generation st) (vec (sort-by (comp str key) part))]
                  sensed)
            names (:names st)
            ;; nothing is lost with the names of looks that are forgotten
            names (if (< (count names) (* 2 (long (get-in st [:config :max-rows]))))
                    names
                    (select-keys names (map #(relevant-part st %) (keys (:rows st)))))]
        [(assoc st :names (assoc names part new)) new]))))

(defn perceive
  "Returns [state' key name] for the `parts` of a sensation."
  [st parts sensed]
  (if (< (count parts) 2)
    [st nil sensed]
    (let [[st k] (reduce (fn [[st k] [sense features]]
                           (let [[st id] (look-of st sense features)] [st (assoc k sense id)]))
                         [st {}] parts)
          [st name] (name-of st k sensed)]
      [st k name])))

(defn- log-evidence
  "Log probability of counts under a Dirichlet prior."
  ^double [counts ^double alpha ^long kinds]
  (let [rising (fn ^double [^double start ^long n]
                 (loop [i 0 acc 0.0]
                   (if (< i n) (recur (inc i) (+ acc (Math/log (+ start i)))) acc)))
        total (long (reduce + 0 (vals counts)))]
    (- (double (reduce + 0.0 (map #(rising alpha (long %)) (vals counts))))
       (rising (* alpha (double kinds)) total))))

(defn- score
  "How well `senses` tell `target` of the results. `cases` are
  [key action result count]."
  ^double [cases senses target alpha]
  (let [kinds (reduce (fn [m [_ a result _]] (update m a (fnil conj #{}) (target result))) {} cases)
        tables (reduce (fn [m [k a result n]]
                         (update-in m [[(select-keys k senses) a] (target result)] (fnil + 0) n))
                       {} cases)]
    (reduce-kv (fn [acc [_ a] counts]
                 (+ (double acc) (log-evidence counts alpha (count (kinds a)))))
               0.0 tables)))

(defn- needed
  "The senses that `target` depends on, by leaving out one after the other.
  Whatever is the case now needs clear evidence to be changed."
  [cases senses current target {:keys [concentration min-log-odds]}]
  (let [alpha (double concentration) margin (double min-log-odds)
        value #(score cases % target alpha)]
    (loop [kept (set senses) now (value kept)]
      (let [without (for [s (sort-by str kept)
                          :let [v (double (value (disj kept s)))]]
                      [(- v (double now) (if (current s) margin (- margin))) s v])
            [gain s v] (when (seq without) (apply max-key first without))]
        (if (and s (<= 0.0 (double gain)))
          (recur (disj kept s) v)
          {:senses kept
           :shown? (and (seq kept) (<= margin (- (double now) (double (value #{})))))})))))

(defn relevant-senses
  "The senses that tell the outcome, and those that tell what these will be
  like next, and so on. Nil if no sense is shown to tell the outcome."
  [st]
  (let [cases (for [[k row] (:rows st) [a results] (:after row) [result n] results] [k a result n])
        going-on (filter (fn [[_ _ [_ next-key] _]] (map? next-key)) cases)
        senses (set (mapcat keys (keys (:rows st))))
        current (or (:relevant st) senses)
        cfg (:config st)
        {found :senses shown? :shown?} (needed cases senses current first cfg)]
    (when shown?
      ;; episodes of one step have no next look, and nothing to tell about it
      (loop [all found todo (when (seq going-on) (seq found))]
        (if-let [s (first todo)]
          (let [more (set/difference
                      (:senses (needed going-on senses current #(get (second %) s) cfg)) all)]
            (recur (into all more) (concat (rest todo) more)))
          all)))))

(defn- use-senses
  "Go by these senses from now on. Returns [state' {retired name survivor}]."
  [st relevant]
  (let [senses (set (mapcat keys (keys (:rows st))))
        all? (= relevant senses)
        before (or (:relevant st) senses)
        rows (sort-by (fn [[k row]] [(- (long (:n row))) (str (:sensed row))]) (:rows st))]
    (if (set/subset? relevant before)
      ;; fewer: the state seen most stands for all that are alike now
      (let [st' (assoc st :relevant (when-not all? relevant) :names {})
            old-name (fn [[k row]] (or (get-in st [:names (relevant-part st k)]) (:sensed row)))
            names (reduce (fn [names [k _ :as row]]
                            (let [part (select-keys k relevant) old (old-name row)]
                              (if (or (names part) (some #{old} (vals names)))
                                names
                                (assoc names part old))))
                          {} rows)
            used (set (vals names))
            folded (into {} (for [[k _ :as row] rows
                                  :let [old (old-name row) new (names (select-keys k relevant))]
                                  :when (and new (not (used old)))]
                              [old new]))]
        [(assoc st' :names names :retired (into (or (:retired st) #{}) (keys folded))) folded])
      ;; more: old names stand for mixtures, so these are new states
      [(assoc st :relevant (when-not all? relevant) :names {}
              :retired (into (or (:retired st) #{}) (map (comp :sensed val)) rows)
              :generation (inc (long (:generation st)))) {}])))

(defn- forget-rows [rows cap]
  (if (<= (count rows) (long cap))
    rows
    (dissoc rows (key (apply min-key (comp :at val) rows)))))

(defn observe
  "Count that `action` after the look `k`, named `sensed`, was followed by
  `outcome` and the look `next-key`, or :end. Returns [state' renamed], where
  `renamed` tells which states are taken for which others from now on."
  [st {:keys [sensed action outcome next-key] k :key}]
  (if (nil? k)
    [st {}]
    (let [clock (inc (long (:clock st)))
          st (-> st
                 (assoc :clock clock)
                 (update-in [:rows k] (fn [row] (-> (assoc (or row {:n 0}) :sensed sensed)
                                                    (update :n inc)
                                                    (assoc :at clock)
                                                    (update-in [:after action [outcome next-key]]
                                                               (fnil inc 0)))))
                 (update :rows forget-rows (get-in st [:config :max-rows])))
          senses (set (keys k))
          relevant (when (zero? (mod clock (long (get-in st [:config :every]))))
                     (relevant-senses st))]
      (if (or (nil? relevant) (= relevant (or (:relevant st) senses)))
        [st {}]
        (use-senses st relevant)))))
