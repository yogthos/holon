(ns holon.columns.column
  "What a column makes of its patch: codes, and what of them nothing foretold.

  Each sense of the patch has a pooler of its own and a memory of its own, so no sense
  changes what comes of another. A code is a sorted vector of active columns, and the
  codes are all that the map of the column (`frames`) is told of a look.

  The pooler learns nothing. It keeps the likeness of what comes in, from the first look
  on, and it neither learns what is alike nor gives more columns to what tells more. What
  is noise and what belongs together is learned from the codes, by `looks` and `frames`.

  The memory learns what comes of a signal at a place, whatever the way there was. It is
  the input layer of a column whose basal input is the location (Hawkins, Ahmad and Cui
  2017). How much it learns goes by how likely the place is. What comes from above is its apical input, which is read and never learned. The
  place is where the map has the agent. The memory foretells and proposes, no more: what it
  says is a hint where to look for rules and where to turn the attention. Nothing is counted
  as seen by it and no rule is true by it, as the map knows the place and the signal already.
  That it is not surprised says nothing at all.

  The arrays of the memories belong to the column that came last. Once more was learned,
  every function refuses the ones before."
  (:require [holon.canonical :as canonical]
            [holon.columns.checkpoint :as checkpoint]
            [holon.columns.frame-topology :as topology]
            [holon.columns.spatial-pooler :as pooler]
            [holon.columns.temporal-memory :as memory]))

(def ^:private usual "What a column is like if nothing else is said." {:seed 42 :columns 1024 :active 40 :cells 8 :lasts 10})
(def ^:private above "What may come from above, each part with bits of its own." [:agreed :attention :goals])

(defn- fail! [message data] (throw (ex-info message data)))

(defn- bits "Active bits, sorted and each once. Whatever is not one of so many is an error." [what width active]
  (let [active (vec (sort (distinct active)))]
    (when-let [wrong (seq (remove #(and (int? %) (< -1 % width)) active))]
      (fail! "Of that there are not so many bits" {:of what :width width :wrong (vec wrong)}))
    active))

(defn- laid-out "What follows of the options: which number each sense has, and which bit each signal." [{:keys [senses signals columns active] :as options}]
  (when-let [wrong (cond (seq (remove (conj (set (keys usual)) :senses :signals) (keys options))) "A column has no such option"
                         (or (empty? senses) (not-every? pos-int? (vals senses))) "A column needs senses, each with its width"
                         (or (empty? signals) (not (apply distinct? signals))) "A column needs signals, each of them once"
                         (not-every? pos-int? (map options (keys (dissoc usual :seed)))) "There has to be one of each at least"
                         (< columns active) "No more columns can be active than there are")]
    (fail! wrong options))
  {:options options :number (zipmap (sort-by canonical/canonical-edn (keys senses)) (range)) :bit (zipmap signals (range))})

(defn- new-memory
  "A memory of one sense. What came of a signal at a place is known at once, and it is
  forgotten when for `:lasts` times that the signal was given there something else came.
  That is if the place was sure. If not, each time counts for as much as it was likely."
  [{:keys [signals seed columns cells lasts]} number]
  (let [{:keys [width active]} topology/code-size most (quot (* 2 active) 3) connected 0.5]
    (memory/pair-memory {:column-count columns :cells-per-column cells :basal-input-size width :action-input-size (count signals) :apical-input-size (* width (count above)) :seed (+ seed number)
                         :sample-size active :activation-threshold most :min-threshold most
                         :connected-permanence connected :initial-permanence 1.0 :permanence-increment 1.0
                         ;; half a step less, so that no rounding decides whether the last time was one too many
                         :basal-predicted-segment-decrement (/ (- 1.0 connected) (- lasts 0.5))})))

(defn make
  "A column that has learned nothing. `:senses` tells how many inputs each has, {sense
  width}, and `:signals` are all that may be done. Each sense has so many `:columns`, of
  which so many are `:active` if there is anything, and each of those so many `:cells`:
  one column stands for different places as long as it has cells for them, and forgets
  what it did not see for longest if there are 64 times more. What did not come for
  `:lasts` times is not foretold any more. All that is drawn comes of the `:seed`."
  [options]
  (let [options (merge usual options) {:keys [number] :as column} (laid-out options)]
    (assoc column :memories (update-vals number (partial new-memory options)))))

(defn- owned "The column, if it is the one that learned last." [{:keys [memories] :as column}] (run! memory/check-gen! (vals memories)) column)

(defn- coded
  "The code of some inputs of a sense, and how many of them it does not tell of. This is
  the one place that says which pooler makes the codes."
  [{:keys [columns active seed]} inputs]
  [(pooler/fixed-columns {:columns columns :active active :seed seed} inputs) (max 0 (- (count inputs) active))])

(defn begin "The column as an episode begins. It expects nothing then, and what it learned stays." [column] (dissoc (owned column) :lit? :expects))

(defn- told
  "What a memory makes of a code: [memory what columns context], `columns` being those that it did
  not foretell. `what` is `:surprised` if it foretold anything, and else `:new`."
  [known {:keys [place signal above from]} code {:keys [cells learn?]}]
  (let [now (memory/compute-pair-action known {:active-columns code :basal-input place :action-sdr [signal] :apical-input above :apical-growth [] :learn? learn? :weight (min 1.0 (:weight from))})
        foretold (into #{} (map #(quot (long %) cells)) (memory/get-predicted-cells now))]
    [(if learn? now known) (if (seq foretold) :surprised :new) (into [] (remove foretold) code) (if learn? (memory/get-winner-cells now) (memory/context-cells now))]))

(defn- looked-at
  "What there is of each sense that is not covered: its `:code`, how many inputs were `:cut` from that,
  and what its memory knows it by. That is the code, and one of its own if nothing was found."
  [{:keys [options number]} sensed]
  (when-let [unknown (seq (remove number (keys sensed)))] (fail! "The column has no such sense" {:unknown (vec unknown)}))
  (when-let [unclear (seq (filter #(nil? (val %)) sensed))] (fail! "A sense that is covered is left out, and one that finds nothing has []" {:unclear (mapv key unclear)}))
  (vec (for [sense (sort-by number (keys sensed)) :let [width (get-in options [:senses sense]) inputs (bits sense width (sensed sense)) [code cut] (coded options inputs)]]
         {:sense sense :code code :cut cut :known-as (if (seq inputs) code (first (coded options [width])))})))

(defn- proposed
  "What is worth a look, by what `surprised` each sense after the signal that was given. nil if
  nothing did."
  [{:keys [signals]} {:keys [signal place from]} surprised]
  (when-let [others (not-empty (into {} (filter (comp seq val)) surprised))]
    {:surprised others :signal (nth (seq signals) signal) :from (assoc from :place place)}))

(defn encode
  "Makes codes of what is `sensed`, {sense [input ..]}: [column told]. A sense that is
  covered is left out, and one that finds nothing has `[]`. What is `told`:

    :shows      {sense code}, for the map. The code of nothing is `[]`
    :cut        {sense n}, how many inputs of a sense its code does not tell of, as there
                were more of them than `:active` columns
    :surprised  {sense code}, what came though something else was foretold. `[]` says that
                all of it was
    :new        {sense code}, what came where nothing was foretold: that signal was not
                given there before, or the place was never sure enough, or it was
                forgotten. A sense is in one of the two
    :from       how likely the place was from which that was foretold, `:weight`, and by
                which `:reading` of the map as it was then
    :context    the cells that were chosen: from which place by which signal the agent
                came to what is sensed, and not the way before that
    :proposes   where it may be worth looking for a rule or turning the attention to, missing
                if nothing came other than foretold: the senses that were `:surprised` and by
                what, which `:signal` was given, and `:from` where, the code of the `:place`
                with its `:weight` and `:reading`

  What is proposed may be asked before other things and nothing more. It takes no rule and no
  place out of question, and no likelihood is multiplied by it or by its `:weight`, which says
  how far to trust the place. That there is none is no evidence of anything.

  The last five are missing if nothing was expected. A surprise says that there is
  something else now, or that the agent was not where the map had it, then or when that was
  learned. The column can not tell which. The map can once it has learned the look: by how
  likely the place was, by where it has the agent at that moment now (`place-ref`), and by
  how surprising the look was to itself. That nothing is found can be foretold as well, so
  in `:surprised` and `:new` it has a code of its own.

  Codes are numbered throughout the senses. If all is covered nothing is learned, and
  nothing is expected of the look after it, as after `begin`. With `:learn?` false nothing
  is learned either."
  ([column sensed] (encode column sensed {}))
  ([{:keys [options number memories expects] :as column} sensed {:keys [learn?] :or {learn? true}}]
   (let [{:keys [columns cells]} options seen (looked-at (owned column) sensed)
         numbered (fn [sense size code] (mapv #(+ (* (long (number sense)) (long size)) (long %)) code))
         column (dissoc column :lit? :expects) shows (into {} (for [{:keys [sense code]} seen] [sense (numbered sense columns code)]))
         cut (into {} (for [{:keys [sense cut]} seen :when (pos? cut)] [sense cut])) expects (when (seq seen) expects)
         [column now] (reduce (fn [[column now] {:keys [sense known-as]}]
                                (let [[known what others context] (told (memories sense) expects known-as (assoc options :learn? learn?))]
                                  [(assoc-in column [:memories sense] known)
                                   (-> now (assoc-in [what sense] (numbered sense columns others)) (update :context (fnil into []) (numbered sense (* columns cells) context)))]))
                              [(cond-> column (seq seen) (assoc :lit? true)) (cond-> {:shows shows} (seq cut) (assoc :cut cut) expects (assoc :from (:from expects)))]
                              (when expects seen))
         proposes (proposed options expects (:surprised now))]
     [column (cond-> now proposes (assoc :proposes proposes))])))

(defn- foremost
  "The one with the most `:weight`. Of those that have as much it is always the same one, in
  whatever order they come: the first by its text at `k`."
  [k all]
  (let [most (reduce max (map :weight all)) [one & others :as best] (filter #(== most (:weight %)) all)]
    (if others (first (sort-by (comp canonical/canonical-edn k) best)) one)))

(defn likeliest
  "The `:place` where the agent most likely is by the `place-belief` of a map, with the `:weight`
  that all readings have together which have it there, and the likeliest `:reading` of them. The same
  belief has always the same one, also if others are as likely. nil if nothing is known of that."
  [belief]
  (when-let [there (seq (group-by :place (filter :place belief)))]
    ;; what is added up in another order may differ in the last bit
    (let [{:keys [place weight readings]} (foremost :place (for [[place readings] there] {:place place :weight (reduce + (sort (map :weight readings))) :readings readings}))]
      {:place place :reading (:reading (foremost :reading readings)) :weight weight})))

(defn expect
  "The column once a `signal` was given, so that the next `encode` can tell what is new.
  `:place` is the code of where the agent was then, by its map and by nothing else: the
  `likeliest` place (`topology/cell->sdr`). With it comes how likely that is, its `:weight`,
  and by which `:reading`. The memories learn by as much as it is likely, so one step from an
  unsure place leaves little, and many add up. Without a place, or if nothing was seen there, the column expects
  nothing. From above may come what is `:agreed`, the `:attention` and the `:goals`, as codes of
  places too, any of them missing. The memories read it and learn nothing of it, so what the
  column tells and what it learns is the same with it and without. A place and a signal
  leave nothing open that it could decide: they have one cell in each column. All this is
  only noted, so there is nothing that `:learn?` could change."
  ([column signal from] (expect column signal from {}))
  ([{:keys [bit lit?] :as column} signal {:keys [place weight reading] :as from} _]
   (let [{:keys [width]} topology/code-size code (fn [what] (bits what width (get from what)))]
     (when-not (contains? bit signal) (fail! "The column has no such signal" {:signal signal}))
     (when-let [unknown (seq (remove (into #{:place :weight :reading} above) (keys from)))] (fail! "Nothing like that is told to a column" {:unknown (vec unknown)}))
     ;; the weights of all readings may add up to a little more than one
     (when-not (or (empty? place) (and (number? weight) (< 0.0 weight 1.001) (some? reading))) (fail! "With a place comes how likely it is, and by which reading" {:weight weight :reading reading}))
     (let [expects {:signal (bit signal) :place (code :place) :from {:weight weight :reading reading} :above (vec (mapcat (fn [i what] (map #(+ (* i width) %) (code what))) (range) above))}]
       (cond-> (dissoc (owned column) :expects) (and lit? (seq place)) (assoc :expects expects))))))

(defn snapshot
  "The column as plain data that can be written as text, with a copy of all that it learned."
  [column]
  (-> (select-keys (owned column) [:options :lit? :expects])
      (assoc :memories (update-vals (:memories column) (fn [known] (update (checkpoint/encode-tm known) :data #(.encodeToString (java.util.Base64/getEncoder) %)))))))

(defn restored
  "A column from a `snapshot`, with arrays of its own. There can be any number of them, and
  each goes on as the first one would have."
  [{:keys [options memories] :as data}]
  (merge (laid-out options) (select-keys data [:lit? :expects])
         {:memories (update-vals memories (fn [{:keys [meta data]}] (checkpoint/decode-tm meta (.decode (java.util.Base64/getDecoder) data))))}))

;; --------------------------------------------- calibrated localized signal contract (#179)

(defn make-calibrator
  "Pure, EDN-safe per-sense rolling-tail prequential anomaly calibrator.
  Each sense tracks its own realized `:surprised` burst-rate window (`:recent`),
  `:history` count, and `:realized` step count without broadcasting across senses."
  ([] (make-calibrator {}))
  ([{:keys [min-samples window] :or {min-samples 20 window 200} :as options}]
   (when-not (and (pos-int? min-samples) (pos-int? window))
     (fail! "Calibrator needs positive :min-samples and :window" options))
   {:min-samples (long min-samples) :window (long window) :senses {}}))

(defn calibrate-sense
  "Prequential calibration step for one `sense` given a realized `:surprised` `burst-rate`
  in [0.0, 1.0]: `[calibrator' readout]`. Predicts strictly before updating, using only past
  realized observations of that sense. Abstains during warm-up (`history < min-samples`).
  When `:learn?` is false, returns the readout without mutating `calibrator`."
  ([calibrator sense burst-rate] (calibrate-sense calibrator sense burst-rate {:learn? true}))
  ([{:keys [min-samples window] :as calibrator} sense burst-rate {:keys [learn?] :or {learn? true}}]
   (let [r (max 0.0 (min 1.0 (double burst-rate)))
         {:keys [recent history realized] :or {recent [] history 0 realized 0}} (get-in calibrator [:senses sense])
         h (long history)
         n (count recent)
         ready? (and (>= h (long min-samples)) (pos? n))
         readout (if-not ready?
                   {:calibrated? false :abstain? true :anomaly-p nil :anomaly-score nil :precision 0.0 :n-history h}
                   (let [cnt (reduce (fn [^long acc ^double x] (if (>= x r) (inc acc) acc)) 0 recent)
                         p (/ (+ (double cnt) 1.0) (+ (double n) 2.0))
                         mean-r (/ (double (reduce + 0.0 recent)) (double n))
                         prec (max 0.0 (min 1.0 (- 1.0 mean-r)))]
                     {:calibrated? true :abstain? false :anomaly-p p :anomaly-score (- (Math/log p)) :precision prec :n-history h}))
         cal' (if-not learn?
                calibrator
                (let [rec' (let [v (conj recent r)] (if (> (count v) (long window)) (subvec v 1) v))]
                  (assoc-in calibrator [:senses sense] {:recent rec' :history (inc h) :realized (inc (long realized))})))]
     [cal' readout])))

(defn localized-candidates
  "Produces bounded, calibrated localized candidates from `told` (output of `encode`) without
  broadcasting burst or prediction error across senses: `[calibrator' report]`.

  Preserves strict semantics:
  - `:surprised` means an issued prediction existed (`:prediction-issued? true`); quiet
    realized steps (`burst-rate = 0.0`) still update that sense's prequential calibrator so
    learned predictability raises reliability (`:precision`), and emit no candidate unless
    `:include-quiet?` is true.
  - `:new` means no prediction existed (`:prediction-issued? false`, `:open-uncertainty? true`);
    it never feeds `1.0` into the `:surprised` error history and is never reported as a
    contradicted prediction.
  - Missing/occluded senses (absent from `told`) emit no candidate and mutate no calibrator.
  - Episode resets or missing expectations (no `:surprised` and no `:new`) abstain with
    `:reason :no-expectation` and mutate no calibrator.
  - Non-realized provenance (`:provenance` other than `:realized`) emits no candidates and
    mutates no calibrator (`:reason :non-realized`).
  - Truncation by `:max-candidates` uses deterministic tie-breaking and reports `:dropped`,
    `:incomplete?`, and `:total-candidates` explicitly."
  ([calibrator told] (localized-candidates calibrator told {}))
  ([{:keys [min-samples] :as calibrator} {:keys [shows surprised new from proposes cut]}
    {:keys [column-id frame-ref place-ref signal log-surprise time-interval model-version
            max-candidates learn? provenance include-quiet?]
     :or {max-candidates 8 learn? true provenance :realized include-quiet? false}}]
   (when-not (pos-int? max-candidates)
     (fail! "Candidate bound :max-candidates must be a positive integer" {:max-candidates max-candidates}))
   (cond
     (not= :realized provenance)
     [calibrator {:candidates [] :dropped 0 :incomplete? false :total-candidates 0 :abstain? true :reason :non-realized}]

     (and (empty? surprised) (empty? new))
     [calibrator {:candidates [] :dropped 0 :incomplete? false :total-candidates 0 :abstain? true :reason :no-expectation}]

     :else
     (let [sig (if (some? signal) signal (:signal proposes))
           frame-r (or frame-ref (when (vector? place-ref) (first place-ref)))
           loc-weight (:weight from)
           reading (:reading from)
           sense-ls (fn [sense] (if (map? log-surprise) (get log-surprise sense) log-surprise))
           active-len (fn [sense u-cnt] (let [c (count (get shows sense))] (if (pos? c) c (max 1 (long u-cnt)))))
           [cal1 surp-cands]
           (reduce (fn [[cal acc] sense]
                     (let [unexpected (get surprised sense)
                           u-cnt (count unexpected)
                           a-cnt (active-len sense u-cnt)
                           br (if (zero? u-cnt) 0.0 (min 1.0 (/ (double u-cnt) (double a-cnt))))
                           [cal' cal-out] (calibrate-sense cal sense br {:learn? learn?})
                           emit? (or (pos? u-cnt) include-quiet?)]
                       [cal' (if-not emit?
                               acc
                               (conj acc (merge {:candidate-id [column-id sense :surprised time-interval]
                                                 :column-id column-id
                                                 :frame-ref frame-r
                                                 :place-ref place-ref
                                                 :reading reading
                                                 :sense sense
                                                 :signal sig
                                                 :time-interval time-interval
                                                 :kind :surprised
                                                 :prediction-issued? true
                                                 :open-uncertainty? false
                                                 :unexpected-count u-cnt
                                                 :active-count a-cnt
                                                 :burst-rate br
                                                 :log-surprise (sense-ls sense)
                                                 :localization-weight loc-weight
                                                 :model-version model-version
                                                 :provenance :realized}
                                                (when-let [c (get cut sense)] {:cut c})
                                                cal-out)))]))
                   [calibrator []] (sort-by canonical/canonical-edn (keys surprised)))
           [cal2 all-cands]
           (reduce (fn [[cal acc] sense]
                     (let [u-cnt (count (get new sense))
                           a-cnt (active-len sense u-cnt)
                           {:keys [recent history realized] :or {recent [] history 0 realized 0}} (get-in cal [:senses sense])
                           r-cnt (long realized)
                           ready? (>= r-cnt (long min-samples))
                           cal' (if-not learn?
                                  cal
                                  (assoc-in cal [:senses sense] {:recent recent :history (long history) :realized (inc r-cnt)}))]
                       [cal' (conj acc (merge {:candidate-id [column-id sense :new time-interval]
                                               :column-id column-id
                                               :frame-ref frame-r
                                               :place-ref place-ref
                                               :reading reading
                                               :sense sense
                                               :signal sig
                                               :time-interval time-interval
                                               :kind :new
                                               :prediction-issued? false
                                               :open-uncertainty? true
                                               :unexpected-count u-cnt
                                               :active-count a-cnt
                                               :burst-rate nil
                                               :anomaly-p nil
                                               :anomaly-score nil
                                               :precision 0.0
                                               :calibrated? ready?
                                               :abstain? (not ready?)
                                               :n-history (long history)
                                               :log-surprise (sense-ls sense)
                                               :localization-weight loc-weight
                                               :model-version model-version
                                               :provenance :realized}
                                              (when-let [c (get cut sense)] {:cut c})))]))
                   [cal1 surp-cands] (sort-by canonical/canonical-edn (keys new)))
           ranked (vec (sort-by (fn [{:keys [calibrated? kind anomaly-score burst-rate localization-weight sense]}]
                                  [(if calibrated? 0 1)
                                   (if (= :surprised kind) 0 1)
                                   (- (double (or anomaly-score 0.0)))
                                   (- (double (or burst-rate 0.0)))
                                   (- (double (or localization-weight 0.0)))
                                   (canonical/canonical-edn sense)])
                                all-cands))
           total (count ranked)
           kept (if (> total (long max-candidates)) (subvec ranked 0 (long max-candidates)) ranked)
           dropped (- total (count kept))]
       [cal2 {:candidates kept
              :dropped dropped
              :incomplete? (pos? dropped)
              :total-candidates total
              :abstain? (or (empty? kept) (every? :abstain? kept))}]))))
