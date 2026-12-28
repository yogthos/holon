(ns holon.agent.fill-in
  "What is predicted stands in for what is sensed badly.

  Sometimes a sensation contradicts a clear prediction of the sequence memory.
  Then either the agent is somewhere it did not expect, or it is where it
  expected and did not see well. What happens next tells the two apart: if
  things go on as they always did from the predicted place, it was only a bad
  look. From such cases the agent learns how much its senses are to be
  believed, in general and for this very sensation. Once bad looks are the
  likelier explanation, the predicted sensation takes the place of the sensed
  one for what the agent does. What it learns is what it sensed.

  In a world where the senses never fail, a misfit is never followed by what
  was expected from the predicted place, and nothing is ever filled in. Places
  that differ in looks only, and are always followed by the same things, are
  taken for one: nothing the agent has seen depends on the difference.")

(def defaults
  {:looks 512       ; how many different sensations to remember
   :same 0.9        ; shared inputs that make two sensations the same
   :predicted 0.8   ; share of a sensation's columns that must be predicted
   :clear 0.8       ; how probable the look that is predicted has to be
   ;; log odds for one more predicted column. Little, as columns of a look come
   ;; and go together and codes drift.
   :column-evidence 1.0
   :sure 0.8        ; how likely a bad look has to be
   :pooling 2.0})   ; how many cases of its own outweigh the general rule

;; Per look: `:seen` in all, `:as-expected` if nothing else was predicted,
;; `:confirmed` if this was, `:bad` and `:real` as judged by what came next, and
;; `:after` {action {result count}}. `:rates` {likeness [bad real]}, `:clear` how
;; often something was predicted clearly.
(defn make-state
  ([] (make-state {}))
  ([opts] {:config (merge defaults opts) :looks {} :next-id 0 :rates {} :clear 0 :pending nil}))

(defn- overlap
  "Shared inputs relative to the larger of the two."
  ^double [a b]
  (if (or (empty? a) (empty? b))
    0.0
    (/ (double (count (filter a b))) (double (max (count a) (count b))))))

(defn- find-look
  "[id overlap] of the known look most like `features`."
  [{:keys [looks]} features]
  (when (seq looks)
    (reduce-kv (fn [[_ most :as best] id look]
                 (let [o (overlap features (:features look))]
                   (if (or (nil? best) (> o (double most))) [id o] best)))
               nil looks)))

(defn- expected-look
  "The one look that a prediction stands for, or nil if there is none or it is
  not clear which. A look is as probable as it is usual, times how well the
  prediction fits: similar looks share most columns, and one column more or
  less must not outweigh a lot of experience."
  [{:keys [looks config]} predicted]
  (when (seq predicted)
    (let [predicted (set predicted)
          {:keys [column-evidence clear]} config
          fits (into [] (keep (fn [[id {:keys [columns as-expected]}]]
                                (let [hits (count (filter predicted columns))]
                                  (when (and (pos? (long as-expected))
                                             (<= (* (double (:predicted config)) (count columns)) hits))
                                    [id hits as-expected]))))
                     looks)]
      (when (seq fits)
        (let [most (reduce max (map second fits))
              weights (map (fn [[id hits usual]]
                             [id (* (double usual)
                                    (Math/exp (* (double column-evidence) (double (- hits most)))))])
                           fits)
              [id weight] (apply max-key second weights)]
          (when (<= (* (double clear) (double (reduce + 0.0 (map second weights)))) (double weight))
            id))))))

(defn- likeness
  "Bad looks may spoil much or little, and that may say how likely they are."
  [a b]
  (min 3 (long (* 4 (overlap a b)))))

(defn- too-common?
  "Whether `look` is seen more often than bad looks at `expected` explain."
  [{:keys [rates clear]} expected look]
  (let [bad (reduce + 0 (map first (vals rates)))
        spoiled (/ (+ 1.0 bad) (+ 2.0 clear))]
    (< (* spoiled (:seen expected)) (:seen look))))

(defn- bad-look-odds
  "How likely it is that `look`, or a new one if nil, is `expected` seen badly."
  ^double [{:keys [rates config] :as st} kind expected look]
  (let [[bad real] (get rates kind [0 0])
        general (/ (+ 1.0 bad) (+ 2.0 bad real))
        weight (double (:pooling config))
        own-bad (double (:bad look 0)) own-real (double (+ (:real look 0) (:confirmed look 0)))]
    (if (and look (too-common? st expected look))
      0.0
      (/ (+ own-bad (* weight general)) (+ own-bad own-real weight)))))

(defn- remember
  "Adds a look, dropping the least seen one if there are too many."
  [{:keys [looks next-id config] :as st} features columns]
  (let [looks (if (< (count looks) (long (:looks config)))
                looks
                (dissoc looks (key (apply min-key (fn [[id l]] (+ (* 1e6 (:as-expected l)) id)) looks))))]
    [(assoc st :next-id (inc next-id)
            :looks (assoc looks next-id {:features features :columns columns
                                         :seen 0 :as-expected 0 :confirmed 0 :bad 0 :real 0
                                         :after {}}))
     next-id]))

(defn- judge
  "A misfit was followed by `result`. Is that what follows the expected look?
  A result that resembles the usual one may be a bad look too, and says nothing."
  [{:keys [pending] :as st} action [outcome id :as result]]
  (let [{:keys [expected sensed kind]} pending
        usual (get-in st [:looks expected :after action])
        features #(get-in st [:looks % :features])
        unclear? (and (not (contains? usual result))
                      (some (fn [[usual-outcome usual-id]]
                              (and (= outcome usual-outcome)
                                   (<= 0.5 (overlap (features id) (features usual-id)))))
                            (keys usual)))]
    (if (or (nil? kind) (empty? usual) unclear?)
      st
      (let [verdict (if (contains? usual result) :bad :real)]
        (cond-> (update-in st [:rates kind] (fn [[bad real]]
                                              (if (= :bad verdict)
                                                [(inc (or bad 0)) (or real 0)]
                                                [(or bad 0) (inc (or real 0))])))
          (get-in st [:looks sensed]) (update-in [:looks sensed verdict] inc))))))

(defn- follow
  "Counts what came after the last step, or judges it if that was a misfit."
  [{:keys [pending] :as st} action result]
  (cond (nil? pending) st
        (:kind pending) (judge st action result)
        (get-in st [:looks (:expected pending)])
        (update-in st [:looks (:expected pending) :after action result] (fnil inc 0))
        :else st))

(defn perceive
  "Takes in a sensation, given as `:features` and the `:columns` they activate.
  `:predicted` are the columns expected after `:action`, which had `:outcome`.
  Returns [state' {:features :columns :filled?}]."
  [st {:keys [features columns predicted action outcome learn?]}]
  (let [seen (set features)
        [near likeness-of-near] (find-look st seen)
        known (when (and near (<= (double (get-in st [:config :same])) (double likeness-of-near))) near)
        expected (when (some? action) (expected-look st predicted))
        misfit? (and expected (not= expected known))
        kind (when misfit? (likeness seen (get-in st [:looks expected :features])))
        filled? (boolean
                 (and misfit?
                      (< (double (get-in st [:config :sure]))
                         (bad-look-odds st kind (get-in st [:looks expected]) (get-in st [:looks known])))))
        taken-for (if filled? expected known)
        result {:features (if filled? (vec (sort (get-in st [:looks expected :features]))) features)
                :columns (if filled? (get-in st [:looks expected :columns]) columns)
                :filled? filled?}]
    (if-not learn?
      [st result]
      (let [;; what came next counts only if it is beyond doubt itself
            st (if (and (some? action) known (not misfit?))
                 (follow st action [outcome known])
                 st)
            [st id] (if (or known filled?) [st taken-for] (remember st seen (vec columns)))]
        [(-> (if misfit?
               (cond-> st (not filled?) (update-in [:looks id :seen] inc))
               (-> st
                   (update-in [:looks id :seen] inc)
                   (update-in [:looks id :as-expected] inc)
                   (cond-> expected (update-in [:looks id :confirmed] inc))
                   ;; codes drift while the columns learn
                   (assoc-in [:looks id :columns] (vec columns))))
             (cond-> expected (update :clear inc))
             (assoc :pending (if misfit?
                               {:expected expected :sensed (or known (when-not filled? id)) :kind kind}
                               {:expected id})))
         result]))))

(defn finish
  "The episode ended with `action`, which had `outcome`."
  [st action outcome learn?]
  (assoc (if learn? (follow st action [outcome :end]) st) :pending nil))
