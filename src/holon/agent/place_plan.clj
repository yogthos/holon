(ns holon.agent.place-plan
  "Looks ahead on what `frames/generative-step` foretells.

  That tells what comes of a signal: where the agent will be, what is shown there,
  what came of it, and what has changed, there, elsewhere or about the agent. All
  that the next step hangs on is a situation here. What was foretold can be asked
  for what comes next, so there is no other model than that.

  Situations are the rows of a table. It grows from where the agent may be, what
  is likely and soon first, and asks for each row once, however many ways lead
  there. As long as nothing changes these are the places. A change leads to other
  rows, the same places with something changed, and only those that can be reached
  are asked for.

  Values are found by sweeping backwards over the table (Paul et al. 2023,
  arXiv:2307.00504). That takes for granted that the agent always knows its
  situation, which is right where what it senses tells apart all that may have come
  of a step. Where it does not, the plan goes on with what the agent will believe
  then. A belief is one more row that the sweep goes over, and beliefs that are the
  same are one.

  What a step is worth is its expected free energy: risk and ambiguity of what
  comes of it, and its price. While the agent learns there is also what it is told
  of the situation it was in, and what is left to learn where it goes. To be told
  what chance made of a step is worth nothing by itself.

  What nothing is known of, the hypothesis without a place, is a row like the
  others: one stays there, and any outcome is as likely as any other if the step
  does not tell what is usual. What is not looked at is taken for that, or for known
  if it is a belief. The result tells how much of all that is to come that is, at the
  most and along the way that is best. Where the step says that something else may
  come than it tells, the plan goes by what it tells, but that counts as not looked at.

  It looks at no more than it takes. It begins with a few rows, and goes on with twice
  as many until what is best would be the same if all the others were as good as
  anything can be, as LAO* does (Hansen and Zilberstein 2001), or the budget is used up.

  Limits: in thought nothing is learned. So a try that failed is as likely to work
  the next time, unless the step tells what is found out by it, and what there is to
  learn at a place counts on every visit. Preferences stay as they are now during
  the whole look-ahead."
  (:require [clojure.set :as set]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.preference :as preference]
            [holon.columns.frames :as frames]
            [holon.columns.place-rules :as place]
            [holon.free-energy :as fe]
            [holon.numeric :as numeric]
            [jolt.native :refer [defnative native]]))

(set! *unchecked-math* true)

(def defaults
  {:nodes 128        ; how many situations are asked for at the most, and how many beliefs weighed
   :least 8          ; how many that are to begin with
   :settled 0.1      ; more is looked at as long as more than this of the best way there could be leads there
   :beam 8           ; how many situations a belief tells apart
   :certain 0.9      ; from here on the agent counts as knowing its situation, as in `efe-sweep`
   :sweeps 1000 :tolerance 1.0e-6})

(defn- sum ^double [xs] (double (reduce + 0.0 xs)))

(defn- added "Shares by what they are of, {k p}, given [[k p] ..]." [shares]
  (reduce (fn [m [k p]] (assoc m k (+ (double (get m k 0.0)) (double p)))) {} shares))

;; ---- what comes of arriving ----

(defn- modalities
  "What there are preferences for. A vector is for the only modality, whatever that
  is called."
  [{:keys [preferences beta] :as opts}]
  (let [each (if (map? preferences) preferences {::only preferences})
        weights (if (map? preferences)
                  (efe-math/modality-weights {:modalities (map #(hash-map :id %) (keys each))} opts)
                  {::only 1.0})]
    (vec (for [[id preferred] each
               :let [wanted (efe-math/preference-distribution preferred beta)
                     scores (mapv #(* (double beta) (double %)) preferred)]]
           {:id id :weight (double (weights id)) :size (count scores)
            :wanted wanted :scores scores :surprise (mapv #(- (double %)) (fe/log-belief scores))}))))

(defn- in-shape "What there is for `each` modality, in the shape of the preferences." [modalities each]
  (if (= ::only (:id (first modalities))) (first each) (zipmap (map :id modalities) each)))

(defn- of-modality [{:keys [id]} told]
  (cond (not= ::only id) (get told id)
        (next told) (throw (ex-info "Several modalities need preferences for each"
                                    {:error :invalid-efe-input :modalities (keys told)}))
        :else (some-> (first told) val)))

(defn- likely
  "How likely each outcome of a modality is, given {outcome p}. Those that it does
  not tell of are as likely as each other."
  [{:keys [size]} told]
  (when-let [outcome (first (remove #(or (not (integer? %)) (< -1 (long %) (long size))) (keys told)))]
    (throw (ex-info "There is no preference for this outcome" {:error :invalid-efe-input :outcome outcome :preferences size})))
  (let [named (filterv #(contains? told %) (range size))
        each (/ (max 0.0 (- 1.0 (sum (map told named)))) (double (max 1 (- (long size) (count named)))))]
    (mapv #(double (get told % each)) (range size))))

(defn- arrival
  "What comes of being led somewhere, `:rows` with a distribution for each modality,
  and what that costs, less what it teaches."
  [{:keys [modalities rw pw]} outcome-dist novelty]
  (let [rows (mapv #(likely % (of-modality % outcome-dist)) modalities)
        teaches (mapv (fn [{:keys [weight] :as m}] (* (double weight) (double (or (of-modality m novelty) 0.0)))) modalities)]
    {:rows rows :teaches teaches
     :cost (- (* (double rw) (sum (map (fn [{:keys [weight surprise]} row] (* (double weight) (sum (map * row surprise)))) modalities rows)))
              (* (double pw) (sum teaches)))}))

;; ---- the table ----

(def ^:private unknown "Where nothing is known of." {:place nil :features {} :overlay {}})

;; Situations go by number, and three are always there. The agent can not tell one from
;; the other, that is only for telling what was left out
(def ^:private nowhere "The number of `unknown`." 0)
(def ^:private unseen "The number of all that is there if it looks at more." 1)
(def ^:private hidden "The number of what is not told however much it looks at." 2)
(def ^:private no-situation #{nowhere unseen hidden})

(defn- as-sensed
  "A hypothesis as situations, one for each way in which what is shown there may
  turn out, [[p situation] ..], with all that the next step is asked with."
  [{:keys [place features] :as hypothesis}]
  (if-not place
    [[1.0 unknown]]
    (let [here (dissoc (select-keys hypothesis frames/belief-keys) :weight)]
      (for [[p shown] (reduce (fn [all [channel looks]]
                                (for [[p shown] all [look q] looks :when (pos? (double q))]
                                  [(* (double p) (double q)) (assoc shown channel {look 1.0})]))
                              [[1.0 {}]] features)]
        [p (assoc here :features shown)]))))

(defn- number-of [{:keys [numbers situations sensed]} {:keys [features overlay] :as situation}]
  (or (@numbers situation)
      (let [n (count @situations)]
        (vswap! numbers assoc situation n)
        (vswap! situations conj situation)
        ;; the agent also senses what it has about it, but not what others show
        (vswap! sensed conj [features (:agent overlay)])
        n)))

(defn- grouped
  "`ends` by where they lead, [[p to] ..], the likeliest first."
  [ends]
  (vec (sort-by (fn [[p to]] [(- (double p)) to]) (map (fn [[to p]] [p to]) (added (map (fn [[_ to p]] [to p]) ends))))))

(defn- all-told?
  "Whether the agent knows where it is in most cases, if it takes the likeliest of
  each of `groups`, what may have come of a step by what is sensed."
  [groups certain]
  (<= (sum (mapcat #(map first (next %)) groups)) (- 1.0 (double certain))))

(defn- as-told
  "Where `groups` lead for who always knows what came of it, [[p to cut?] ..].
  `cut?` is what is more than one can know."
  [groups told?]
  (vec (for [group groups [i [p to]] (map-indexed vector group)]
         [p to (if told? (pos? (long i)) (some? (next group)))])))

(defn- answered
  "What comes of a signal: `:ends` are [from to p arrival rules], from and to which
  situation, and by which rules. The `:ways` that it leads go by what is sensed then, and are `:told?` if
  that is enough to know which it was. Something else may come of it, `:untold` is how
  likely that is."
  [{:keys [sensed certain tw]} ends novelty untold]
  (let [groups (mapv grouped (vals (group-by (fn [[_ to]] (nth @sensed to)) ends))) told? (all-told? groups certain)]
    {:ends ends :ways (as-told groups told?) :told? told? :transition-novelty novelty :untold untold
     :cost (- (sum (map (fn [[_ _ p {:keys [cost]}]] (* (double p) (double cost))) ends)) (* (double tw) (double novelty)))}))

(defn- answer
  "What comes of a signal in the situation `n`, nil if it can not be given there."
  [{:keys [state step budget arrive situations] :as plan} n signal]
  (let [{:keys [hypotheses complete? untold transition-novelty]} (step state [(assoc (nth @situations n) :weight 1.0)] signal budget)
        ;; the step tells what is not known, but not how much of that it did not look for
        left (if complete? nowhere hidden)
        ends (vec (for [{:keys [place weight outcome-dist parameter-novelty applied-rules] :as h} hypotheses
                        :when (pos? (double weight))
                        :let [came (arrive outcome-dist parameter-novelty)]
                        [p to] (as-sensed h)]
                    [n (if place (number-of plan to) left) (* (double weight) (double p)) came applied-rules]))]
    (when (seq hypotheses)
      (answered plan ends (double (or transition-novelty 0.0)) (double (or untold 0.0))))))

(defn- led-nowhere
  "What comes of the signal `k` in the situation `n` if it is not known where that
  leads: the same as where nothing is known. It leads `to` one of those that are none."
  [{:keys [arrive rows] :as plan} n k to]
  (let [usual (for [[_ _ p came] (get-in rows [nowhere k :ends])] [n to p came])]
    (answered plan (if (seq usual) (vec usual) [[n to 1.0 (arrive nil nil)]]) 0.0 0.0)))

(defn- row
  "What comes of each signal in the situation `n`. That is asked once for all tables."
  [{:keys [signals asked] :as plan} n]
  (or (@asked n)
      (let [answers (mapv #(answer plan n %) signals)
            answers (if (some some? answers) answers (mapv #(led-nowhere plan n % nowhere) (range (count signals))))]
        (vswap! asked assoc n answers)
        answers)))

(defn- grown
  "Opens what can be reached from `begin`, {node weight}, as far as `nodes` and
  `steps` allow, what is likely and soon first, as {node (open node)}. `onward`
  tells where an opened one leads, [[weight node] ..]."
  [begin open onward {:keys [nodes steps]}]
  (let [steps (long (or steps Long/MAX_VALUE)) nodes (long nodes)]
    (loop [waiting (into (sorted-set) (map-indexed (fn [i [node weight]] [(- (double weight)) i node])) begin)
           reached (update-vals begin (fn [weight] [(double weight) 0]))
           n (count begin)
           opened {}]
      (if-let [[_ _ node :as next-one] (first waiting)]
        (let [waiting (disj waiting next-one)
              [weight depth] (reached node)
              known (opened node)]
          (if (or (<= steps (long depth)) (and (nil? known) (<= nodes (count opened))))
            (recur waiting reached n opened)
            (let [found (or known (open node))
                  [waiting reached n]
                  (reduce (fn [[waiting reached n :as so-far] [share to]]
                            ;; what is rounded may add up to more than all, and would go round for ever
                            (let [w (* (double weight) (min 1.0 (double share))) d (inc (long depth))
                                  [w0 d0] (reached to)]
                              (if (or (zero? w) (and w0 (<= w (double w0)) (<= (long d0) d)))
                                so-far
                                (let [w (max w (double (or w0 0.0))) d (min d (long (or d0 d)))]
                                  [(conj waiting [(- w) n to]) (assoc reached to [w d]) (inc (long n))]))))
                          [waiting reached n] (onward found))]
              (recur waiting reached n (assoc opened node found)))))
        opened))))

(defn- unsettled
  "The rows from which the agent may come not to know its situation."
  [rows]
  (let [from (reduce (fn [m [to n]] (update m to (fnil conj #{}) n)) {}
                     (for [[n answers] rows {:keys [ways]} answers [_ to cut?] ways :when (not cut?)] [to n]))]
    (loop [front (set (for [[n answers] rows :when (some #(and % (not (:told? %))) answers)] n)) found #{}]
      (if (empty? front)
        found
        (let [found (into found front)]
          (recur (into #{} (comp (mapcat from) (remove found)) front) found))))))

;; ---- beliefs ----

(defn- doubt
  "How unsure it is which situation `ends` come from, times how likely they are."
  ^double [ends]
  (let [shares (vals (added (map (fn [[from _ p]] [from p]) ends))) all (sum shares)]
    (if (next shares) (- (sum (map #(* (double %) (Math/log (/ (double %) all))) shares))) 0.0)))

(defn- by-outcome
  "`ends` once for each outcome of the modality `m`, if that tells them apart."
  [ends m]
  (let [row (fn [[_ _ _ came]] (nth (:rows came) m))]
    (if (apply = (map row ends))
      [ends]
      (for [outcome (range (count (row (first ends))))
            :let [so (vec (for [[_ _ p :as end] ends
                                :let [q (* (double p) (double (nth (row end) outcome)))] :when (pos? q)]
                            (assoc end 2 q)))]
            :when (seq so)]
        so))))

(defn- told-apart
  "`ends` by what is sensed and then by what came of it, as `:groups`, and as `:told`
  how much each of these says of where they come from. Unless it is asked what it
  `tells`, only what makes a difference later is told apart."
  [{:keys [modalities sensed]} ends tells?]
  (let [unsure (fn [groups] (if tells? (sum (map doubt groups)) 0.0))
        ;; what was left out goes its own way, though nothing tells it from the unknown
        kept-apart (fn [[[_ to] :as group]] (if (no-situation to) (vals (group-by second group)) [group]))
        shown (vals (group-by (fn [[_ to]] (nth @sensed to)) ends))]
    (loop [m 0 groups shown before (unsure shown) told [(max 0.0 (- (double (unsure [ends])) (double (unsure shown))))]]
      (if (= m (count modalities))
        {:groups (mapcat kept-apart groups) :told told}
        (let [groups (into [] (mapcat #(if (or tells? (apply not= (map second %))) (by-outcome % m) [%])) groups)
              after (unsure groups)]
          (recur (inc m) groups after
                 (conj told (* (double (:weight (nth modalities m))) (max 0.0 (- (double before) (double after)))))))))))

(defn- as-belief
  "Situations by likelihood as a row, [[situation p] ..]. What differs only by
  rounding is the same."
  [group]
  (let [all (sum (map first group))]
    (vec (sort (for [[p to] group :let [p (/ (double (Math/round (* 1.0e12 (/ (double p) all)))) 1.0e12)] :when (pos? p)] [to p])))))

(defn- weighed
  "What comes of the signal `k` for an agent that may be in several situations, nil
  if it can not be given in any that is known. Its `:ways` are [[p to cut?] ..], to a
  situation if all is told from there on, or else to a belief."
  [{:keys [rows settled? iw certain budget] :as plan} belief k tells?]
  (let [answers (for [[n p] belief] [p (if-let [row (rows n)] (nth row k) (led-nowhere plan n k (if (= hidden n) hidden unseen))) n])]
    (when (some second (or (seq (remove (comp no-situation peek) answers)) answers))
      (let [answers (for [[p a n] answers] [p (or a (led-nowhere plan n k nowhere))])
            mean (fn [f] (sum (for [[p a] answers] (* (double p) (double (f a))))))
            ends (vec (for [[p {:keys [ends]}] answers [_ _ q :as end] ends] (assoc end 2 (* (double p) (double q)))))
            {:keys [groups told]} (told-apart plan ends tells?)
            groups (map grouped groups)
            sure? (all-told? groups certain)
            alone (fn [[p to]] [p (if (settled? to) to [[to 1.0]]) false])
            known (fn [[p to]] [p to true])]
        {:ends ends :told told :transition-novelty (mean :transition-novelty) :untold (mean :untold)
         :cost (- (mean :cost) (* (double iw) (sum told)))
         :ways (for [group groups
                     way (if (or sure? (nil? (next group)))
                           (cons (alone (first group)) (map known (rest group)))
                           (let [[kept others] (split-at (:beam budget) group)]
                             (cons [(sum (map first kept)) (as-belief kept) false] (map known others))))]
                 way)}))))

;; ---- sweeping ----

(defn- in-table
  "An answer by where that `lands` in the table: its `:ways` are [p to seen known], by which node
  that goes on, and by which one how much of it is not looked at. That is `:lost` at once if it
  is not known what arriving costs, or if it is `untold`. Nobody knows of which way that is a
  part, so each of them may be `known` but for that, and no further than all that is told."
  [lands {:keys [ways untold]}]
  (let [ways (vec (mapcat lands ways)) untold (double (or untold 0.0))
        known (sum (map peek ways)) told (max 0.0 (- known untold))]
    {:lost (+ (- (sum (map first ways)) known) untold)
     :ways (mapv (fn [way] (update way 3 #(min told (double %)))) ways)}))

(defn- laid-out
  "All rows and beliefs as arrays: what every signal costs there, `:cost`, how likely it
  leads where, `:p` and `:to`, and `:from` where on these tell of it. What was not opened
  is `unseen`, and a belief is what it consists of. What was not looked at goes by the
  same ways: how much of a signal is `:lost` at once, and how much of each way is `:known`
  and to where, `:seen`, as those that are cut lead to `unseen` there. Where an answer
  itself leads to what was not looked at it is not even known what arriving costs, so that
  is lost at once. `:now` are the answers to what may be given now, by the same nodes, and
  `:at` tells which node a row or a belief is."
  [{:keys [signals prices discounts rows beliefs now]}]
  (let [nodes (vec (concat [nowhere unseen] (sort (remove #{nowhere} (keys rows))) (keys beliefs)))
        at (zipmap nodes (range))
        lands (fn lands [[p to cut?]]
                (cond (= hidden to) [[p nowhere unseen 0.0]]
                      (= unseen to) [[p unseen unseen 0.0]]
                      (not (vector? to)) (let [i (get at to unseen)] [[p i (if cut? unseen i) p]])
                      (at to) [[p (at to) (at to) p]]
                      :else (mapcat (fn [[n q]] (lands [(* (double p) (double q)) n true])) to)))
        answers (vec (for [node nodes [k price] (map-indexed vector prices)
                           :let [{:keys [cost] :as answer} (nth (cond (vector? node) (beliefs node) (= unseen node) (rows nowhere) :else (rows node)) k)]]
                       (assoc (in-table lands answer) :cost (if cost (+ (double price) (double cost)) Double/POSITIVE_INFINITY))))
        ways (vec (mapcat :ways answers)) share (fn [k] (double-array (map #(nth % k) ways))) node (fn [k] (long-array (map #(nth % k) ways)))]
    {:nodes (count nodes) :at at :signals (count signals)
     :counts (double-array (for [_ nodes discount discounts] discount))
     :from (long-array (reductions + 0 (map (comp count :ways) answers)))
     :cost (double-array (map :cost answers)) :p (share 0) :to (node 1)
     :lost (double-array (map :lost answers)) :known (share 3) :seen (node 2)
     :now (mapv #(when % (in-table lands %)) now)}))

(defn- in-the-end
  "What it comes to to stay for ever where nothing was looked at, if it comes to anything."
  ^double [{:keys [signals ^doubles cost ^doubles counts]}]
  (let [each (for [k (range signals) :let [j (+ (* unseen (long signals)) (long k))]] [(aget cost j) (aget counts j)])]
    (if (every? (fn [[_ d]] (< (double d) 1.0)) each)
      (double (reduce min (map (fn [[cost d]] (/ (double cost) (- 1.0 (double d)))) each)))
      0.0)))

(defnative ^:private follows
  "What is `there` where the ways from `way` on up to `end` lead, by how much of each."
  [way end p to there]
  (loop [way way sum 0.0]
    (if (< way end) (recur (inc way) (+ sum (* (aget p way) (aget there (aget to way))))) sum)))

(defnative ^:private put
  "Puts `is` in the place of `was`, and tells how much of a difference that makes to any
  of them at the most."
  [was is]
  (loop [i 0 most 0.0]
    (if (< i (alength was))
      (let [x (aget is i) off (- x (aget was i)) off (if (< off 0.0) (- off) off)]
        (aset was i x)
        (recur (inc i) (if (> off most) off most)))
      most)))

(defn- sweep
  "Works out `values`, what there is at each node by what there is where its ways lead:
  the least that one of its signals comes to, which is what it costs, and what follows by
  how much that counts. So it does with `left`, how much of that was not looked at, the
  most of any signal, but not more than all. That is done until neither changes by more
  than `enough`, but no more than `sweeps` times. Which signal came to the least is put in
  `best`, that has a row for each sweep, and if there are fewer the last one is for all that
  are left. All three are changed in place. Tells how often it was done."
  ^long [{:keys [nodes signals ^doubles counts ^longs from ^doubles cost ^doubles p ^longs to ^doubles lost ^doubles known ^longs seen]}
         sweeps enough ^doubles values ^doubles left ^longs best]
  (let [nodes (long nodes) signals (long signals) unseen (long unseen) sweeps (long sweeps) enough (double enough)
        last-row (dec (quot (alength best) nodes))]
    (native [^long nodes ^long signals ^long unseen ^long sweeps ^double enough ^long last-row ^doubles counts ^longs from
             ^doubles cost ^doubles p ^longs to ^doubles lost ^doubles known ^longs seen ^doubles values ^doubles left ^longs best]
      (let [values' (double-array nodes) left' (double-array nodes)]
        (loop [h 0 changed 1.0e300]
          (if (or (<= changed enough) (== h sweeps))
            h
            (let [row (* nodes (if (< h last-row) h last-row))]
              (dotimes [i nodes]
                (loop [k 0 least 1.0e300 most 0.0 chosen 0]
                  (if (< k signals)
                    (let [j (+ (* i signals) k) way (aget from j) end (aget from (inc j))
                          comes-to (+ (aget cost j) (* (aget counts j) (follows way end p to values)))
                          missed (+ (aget lost j) (* (aget counts j) (follows way end known seen left))) missed (if (< missed 1.0) missed 1.0)]
                      (recur (inc k) (if (< comes-to least) comes-to least) (if (> missed most) missed most) (if (< comes-to least) k chosen)))
                    (do (aset values' i least) (aset left' i most) (aset best (+ row i) chosen)))))
              (aset left' unseen 1.0)
              (let [a (put values values') b (put left left')]
                (recur (inc h) (if (> a b) a b))))))))))

(defn- sweep-along
  "Works out `there`, how much there is at each node of what is `lost`, there and where its ways
  are `known` to lead, if what is best is done from there on. `best` tells that for so many `rows`,
  the first for the last step. If there are more to go the last one holds for them, and that is
  done as long as something changes, as in `sweep`. Tells how often it was done."
  ^long [{:keys [nodes signals ^doubles counts ^longs from]} ^doubles lost ^doubles known ^longs seen
         {:keys [^longs best rows sweeps enough]} ^doubles there]
  (let [nodes (long nodes) signals (long signals) unseen (long unseen) rows (long rows) sweeps (long sweeps) enough (double enough)]
    (native [^long nodes ^long signals ^long unseen ^long rows ^long sweeps ^double enough ^doubles counts ^longs from
             ^doubles lost ^doubles known ^longs seen ^longs best ^doubles there]
      (let [there' (double-array nodes)]
        (loop [h 0 changed 1.0e300]
          (if (or (== h sweeps) (and (>= h rows) (<= changed enough)))
            h
            (let [row (* nodes (if (< h rows) h (dec rows)))]
              (dotimes [i nodes]
                (let [j (+ (* i signals) (aget best (+ row i)))
                      missed (+ (aget lost j) (* (aget counts j) (follows (aget from j) (aget from (inc j)) known seen there)))]
                  (aset there' i (if (< missed 1.0) missed 1.0))))
              (aset there' unseen 1.0)
              (recur (inc h) (put there there')))))))))

(defn- swept
  "What is still to come at each node, once the first step is done, `:values`, and how much
  of it was not looked at, whatever is done, `:left`. Both discounted. If it is asked for ever
  it goes on until all sweeps to come would change less than the `:tolerance`. If it does
  not come to that, what comes `:after` the last sweep was not looked at."
  [{:keys [nodes] :as laid} {:keys [budget discounts]}]
  (let [steps (some-> (:steps budget) long dec)
        sweeps (long (or steps (:sweeps defaults))) rows (max 1 (long (or steps 1)))
        slowest (double (reduce max discounts)) enough (if steps 0.0 (* (double (:tolerance defaults)) (- 1.0 slowest)))
        values (double-array nodes (if steps 0.0 (in-the-end laid))) left (double-array nodes) best (long-array (* (long nodes) rows))
        done (sweep laid sweeps enough values left best)
        after (if (or steps (< done sweeps)) 0.0 (Math/pow slowest sweeps))]
    {:values values :left (double-array (map #(min 1.0 (+ after (double %))) left)) :after after
     :best best :rows (min done rows) :sweeps sweeps :enough enough :done done}))

(defn- along
  "How much of what is `lost` there is at each node if what is best is done from there on."
  ^doubles [{:keys [nodes] :as laid} {:keys [after] :as swept} lost known seen]
  (let [there (double-array nodes)]
    (sweep-along laid lost known seen swept there)
    (double-array (map #(min 1.0 (+ (double after) (double %))) there))))

(defn- led
  "What is `there` where `ways` lead, [[p to seen known] ..], by which node and how much of each that goes."
  ^double [^doubles there ways node share]
  (sum (map (fn [way] (* (double (nth way share)) (aget there (long (nth way node))))) ways)))

;; ---- how much to look at ----

(defn- finest
  "What a step can cost at the least, but for its price: what comes of it is what is preferred
  the most, and it teaches as much as what nothing is known of. There is the most to learn from that,
  so if something that was met teaches more nobody knows how much there can be, and it is nil."
  [{:keys [rows modalities rw pw tw]}]
  (let [most (fn [answers] [(reduce max 0.0 (for [{:keys [ends]} answers [_ _ _ {:keys [teaches]}] ends] (sum teaches)))
                            (reduce max 0.0 (map :transition-novelty answers))])
        met (most (remove nil? (mapcat val (dissoc rows nowhere)))) [arriving leaving :as unknown] (most (rows nowhere))]
    (when (every? true? (map (fn [weight met unknown] (or (zero? (double weight)) (<= (double met) (double unknown)))) [pw tw] met unknown))
      (- (* (double rw) (sum (map (fn [{:keys [weight surprise]}] (* (double weight) (double (reduce min surprise)))) modalities)))
         (* (double pw) (double arriving)) (* (double tw) (double leaving))))))

(defn- hopeful
  "`laid` as it is if all that was not looked at were as good as anything can be, for ever."
  [{:keys [signals ^longs from] :as laid} {:keys [prices]} finest]
  (let [begin (* unseen (long signals)) cost (aclone ^doubles (:cost laid)) to (aclone ^longs (:to laid))]
    (dotimes [k signals] (aset ^doubles cost (+ begin k) (+ (double finest) (double (nth prices k)))))
    (doseq [way (range (aget from begin) (aget from (+ begin (long signals))))] (aset ^longs to (long way) (long unseen)))
    (assoc laid :cost cost :to to)))

(defn- settled?
  "Whether to look at more would change nothing. If all that was not looked at were as good as
  anything can be, the best way would still not lead there. Or it would hardly, and gain
  no more by that than the best signal is better than the worst, as it is `swept`. As long as all
  signals are as good as each other nothing is settled."
  [laid swept-as-it-is {:keys [now at-first] :as plan}]
  (when-let [finest (finest plan)]
    (let [{:keys [nodes signals p to] :as hopeful} (hopeful laid plan finest) swept (swept hopeful plan)
          there (along hopeful swept (double-array (* (long nodes) (long signals))) p to)
          given (for [[[price discount] {:keys [cost]} {:keys [ways]}] (map vector at-first now (:now laid)) :when ways]
                  (fn [values] [(+ (double price) (double cost) (* (double discount) (led values ways 1 0))) (* (double discount) (led there ways 1 0))]))
          [[best share]] (sort (map #(% (:values swept)) given)) as-it-is (map #(first (% (:values @swept-as-it-is))) given) least (reduce min as-it-is)]
      (or (zero? (double share))
          (and (<= (double share) (double (:settled defaults)))
               (<= (- (double least) (double best)) (- (double (reduce max as-it-is)) (double least))))))))

;; ---- scoring ----

(defn- mixture [weighted] (apply mapv + (for [[p row] weighted] (mapv #(* (double p) (double %)) row))))

(defn- first-step
  "The expected free energy of taking a signal now, in the terms of `efe-math`."
  [{:keys [modalities opts situations believed]} signal belief {:keys [ends told transition-novelty]}]
  (let [ends-of (group-by first ends)
        shares (mapv second belief)
        each (map-indexed
              (fn [m {:keys [weight wanted scores]}]
                (let [rows (vec (for [[n p] belief] (mixture (for [[_ _ q came] (ends-of n)] [(/ (double q) (double p)) (nth (:rows came) m)]))))
                      q (mixture (map vector shares rows))
                      weigh (fn [x] (* (double weight) (double x)))
                      utility (preference/expected-utility q scores)]
                  {:weight weight :q-o q :rows rows
                   :expected-utility (weigh utility) :pragmatic (weigh (- utility))
                   :risk (weigh (fe/divergence q wanted)) :ambiguity (weigh (sum (map #(* (double %1) (fe/entropy %2)) shares rows)))
                   :entropy (weigh (fe/entropy q)) :info-gain (nth told (inc (long m)))
                   :parameter-novelty (sum (for [[_ _ p came] ends] (* (double p) (double (nth (:teaches came) m)))))}))
              modalities)
        of (fn [k] (sum (map k each)))
        by-id (fn [k] (in-shape modalities (map k each)))
        next-belief (vec (for [[p to] (grouped ends)] (assoc (nth @situations to) :weight p)))]
    (-> (efe-math/assemble-step
         {:action signal :b believed :b-next next-belief :rows (by-id :rows) :q-o (by-id :q-o)
          :pv {:exp-util (of :expected-utility) :pragmatic (of :pragmatic) :risk (of :risk) :ambiguity (of :ambiguity) :entropy-q (of :entropy)}
          :info (sum told) :pn-raw (of :parameter-novelty) :tn-raw transition-novelty
          :modality-terms (when-not (= ::only (:id (first modalities))) (by-id #(dissoc % :rows)))
          ;; a fallback only if nothing at all is known
          :observations (if (= [nowhere] (map first belief)) 0 1)
          :opts (efe-math/root-options opts signal)})
        (assoc-in [:terms :recognition-gain] (first told)))))

(defn- candidate
  "A signal that is given now, scored with what comes after it, in the shape of
  `efe/rollout`. How much of that is `lost` at once, and how much is `left` of it later,
  whatever is done, or `along` the way that is best."
  [{:keys [opts evaluated]} signal {:keys [terms method fallback?] :as step} {:keys [ahead lost left along]}]
  (let [discount (double (or (:duration-discount step) (:gamma opts)))
        efe (+ (double (:total-efe terms)) (* discount (double ahead)))
        out (fn [later] (min 1.0 (+ (double lost) (* discount (double later)))))]
    {:action signal :efe efe :score (- efe) :terms terms
     :step-terms [(select-keys terms [:expected-utility :pragmatic-cost :risk :ambiguity :info-gain :recognition-gain
                                      :parameter-novelty :outcome-novelty :transition-novelty
                                      :outcome-novelty-weight :transition-novelty-weight :cost :efe :total-efe
                                      :expected-duration :duration-discount :duration-cost])]
     :continuation [signal] :method method :fallback? fallback? :step-methods [method]
     :rollout-depth 1 :evaluated-steps evaluated :left-out (out left) :left-along (out along)
     :trace [(select-keys step [:action :terms :state-belief :next-state-belief :outcome-dist :duration :duration-discount])]}))

(defn- selection
  "The best of `candidates`, [[signal candidate] ..], the first of them if several
  are as good, and how sure that is."
  [candidates temperature]
  (let [efes (mapv (comp :efe second) candidates)
        [chosen] (reduce (fn [best one] (if (< (double (:efe (second one))) (double (:efe (second best)))) one best)) candidates)
        [least following] (sort efes)
        n (count efes)
        probs (vec (numeric/softmax-region n (double-array (map #(/ (- (double %)) (double temperature)) efes))))
        entropy (fe/entropy probs)]
    {:chosen chosen :action chosen
     :margin (if following (- (double following) (double least)) 0.0)
     :entropy entropy :uncertainty (if following (max 0.0 (min 1.0 (/ entropy (Math/log (double n))))) 0.0)
     :action-probs (zipmap (map first candidates) probs)}))

;; ---- the way that is meant ----

(defn- shown "What shows in a situation, by the place and by the agent, {sense look}." [{:keys [features]}]
  (update-vals features #(key (apply max-key val %))))

(defn- likeliest
  "What most likely comes of a signal in the situation `n`, by the answer to who believes what it does: `:to`
  which situation, how likely that is, `:p`, what `:came` of arriving and by which `:rules`. The agent believes
  `:then`, and that is how `:sure` it is to be there."
  [{:keys [ends ways]} n]
  (let [mine (filter #(= n (first %)) ends) [[p to]] (grouped mine) [_ _ _ came rules] (first (filter #(= to (second %)) mine))
        [_ sure then] (apply max-key first (for [[p there cut?] ways [m q] (if (vector? there) there [[there 1.0]]) :when (= m to)]
                                             [(* (double p) (double q)) (if cut? 0.0 q) there]))]
    {:to to :p (/ (double p) (sum (map #(nth % 2) mine))) :came came :rules rules :then then :sure sure}))

(defn- wanted?
  "Whether what is preferred the most comes of arriving, more likely than not, by all modalities that prefer something."
  [{:keys [modalities]} {:keys [rows]}]
  (let [likely (for [[{:keys [weight wanted]} row] (map vector modalities rows) :let [most (reduce max wanted)] :when (and (pos? (double weight)) (not-every? #(= most %) wanted))]
                 (sum (map (fn [preferred p] (if (= most preferred) p 0.0)) wanted row)))]
    (and (seq likely) (every? #(< 0.5 (double %)) likely))))

(defn- told-by "What a situation tells to who asks whether a guard holds (`place/holds?`)." [{:keys [place overlay] :as situation}]
  (let [shown (shown situation)] {:at place :shows shown :agent shown :there (assoc (:places overlay) place shown)}))

(defn- both "What two guards ask for together." [a b] (if (set? a) (set/intersection a b) (merge-with both a b)))

(defn- asks
  "What a step asks for: the guard of the link that it goes by, and those of the rules that tell what it changes. nil if there is none."
  [links {:keys [place] :as here} signal {to :place} rules]
  (let [now (told-by here) by? (fn [link] (and (= [signal to] [(:signal link) (:to link)]) (not (false? (place/holds? (:guard link) now)))))]
    (not-empty (reduce both (:guard (when (and to (not= place to)) (first (filter by? (links place))))) (map second rules)))))

(defn- held-back
  "What a signal may want for to lead on: the guard of the likeliest link that it has there, unless one is known to hold."
  [links {:keys [place] :as here} signal]
  (let [now (told-by here) guards (for [link (links place) :when (and (= signal (:signal link)) (not= place (:to link)))] (:guard link))]
    (when (not-any? #(true? (place/holds? % now)) guards) (first guards))))

(defn- why-over
  "Why a way goes no further than its last step, nil if it does. So many steps are `left`, nil if there is no end
  to that, and `before?` tells whether it was there already. The `answers` tell what comes from there on."
  [{:keys [certain] :as plan} {:keys [to came sure asks]} left before? answers]
  (cond (no-situation to) :unknown
        (wanted? plan came) :goal
        (< (double sure) (double certain)) :unsure
        asks :guard
        (and (nil? left) before?) :nothing-better
        (or (nil? answers) (= 0 left)) :view))

(defn- meant
  "The `:steps` of the way that the values lead from `belief` on once the signal `k` is given, by what is the `likeliest`
  each time, `:at` which situation and `:by` which signal, why it `:ended`, and how likely it is as a whole, `:weight`."
  [{:keys [now rows beliefs budget certain laid swept links situations signals] :as plan} belief k]
  (let [{:keys [nodes at]} laid {:keys [^longs best]} swept most (long (:rows swept))
        [[begins n]] (grouped (map (fn [[n p]] [nil n p]) belief))
        ;; Most likely it stays there, but it may get on
        wants (fn [n k {:keys [to p]}] (when (and (= n to) (< (double p) (double certain))) (held-back links (nth @situations n) (nth signals k))))]
    (loop [done [] n n answer (nth now k) k k left (:steps budget) met #{(if (next belief) belief n)}]
      (let [{:keys [to then] :as step} (likeliest answer n) step (assoc step :at n :by k :asks (wants n k step)) done (conj done step)
            left (when left (dec (long left))) node (if (beliefs then) then to) answers (or (beliefs node) (rows node)) again (if (and (vector? node) (next node)) node to)]
        (if-let [ended (why-over plan step left (met again) answers)]
          {:steps done :ended ended :weight (reduce * begins (map :p done))}
          (let [k (aget best (+ (* (long nodes) (dec (min most (long (or left 1))))) (long (at node))))]
            (recur done to (nth answers k) k left (conj met again))))))))

(defn- by-names
  "The `steps` of a way as `frames/steps` tells those that were taken. What one `:asks` for is looked up when it is
  read, as that takes longer than all the rest."
  [links situations signals steps]
  (lazy-seq
   (when-let [[{:keys [at by to p rules] :as step} & more] (seq steps)]
     (let [here (nth situations at) there (nth situations to) signal (nth signals by)]
       (cons {:place (:place here) :signal signal :guard (or (:asks step) (asks links here signal there rules)) :to (:place there) :shows (shown there) :weight p}
             (by-names links situations signals more))))))

(defn- focus
  "The way that is meant if the signal `k` is given, as `rollout` tells it."
  [{:keys [state links situations signals modalities] :as plan} belief k]
  (let [links (memoize (partial links state)) {:keys [steps ended weight]} (meant (assoc plan :links links) belief k)
        {:keys [to came]} (peek steps) there (nth @situations to)]
    {:way (by-names links @situations signals steps) :ended ended :weight weight
     :for {:place (:place there) :shows (shown there) :outcome (in-shape modalities (:rows came)) :teaches (sum (:teaches came))}}))

(defn- asks-otherwise?
  "Whether some step of a way asks for something else than what a place and the agent have `shown` there, where
  they were `told` to show it. What was told holds until the way itself changes it."
  [way at told shown]
  (loop [way way here told had told]
    (when-let [{:keys [place guard to shows]} (first way)]
      (let [against? (fn [asked by-now]
                       (some (fn [[sense looks]]
                               (and (contains? shown sense) (= (get told sense) (get by-now sense)) (not= (get told sense) (shown sense)) (not (contains? looks (shown sense)))))
                             asked))]
        (or (against? (:agent guard) had) (against? (get-in guard [:there at]) here) (and (= at place) (against? (:shows guard) here))
            (recur (rest way) (if (= at to) shows here) shows))))))

(defn follow
  "How the way goes on that a `rollout` told as its `:focus`, once its first step was done and the agent takes
  `place-belief` to be true: that without this step, if all came as it was told. Then the next signal can be given
  without planning anew. If its `:way` is empty that is over, for the reason that `:ended` tells. It ends where
  something else came, and then that is

    :elsewhere  that the agent is not where the way leads,
    :guard      that something shows that a step to come does not allow, by its `:guard`,
    :otherwise  that something else shows, that no step asks for,
    :unsure     that it does not know that for certain.

  Looks go by the names that they had when it was planned. If the engine calls them otherwise by then,
  something else shows, and so it does where something was foretold that nobody had seen before.

  The options are `:certain`, how sure it has to be, as in `rollout`, and `:place-ref`, what tells how a place is
  called by now, `frames/place-ref` if not given."
  [state place-belief {:keys [way] :as focus} & [{:keys [certain place-ref] :or {certain (:certain defaults)}}]]
  (let [{:keys [to shows]} (first way) all (sum (map :weight place-belief)) known (filter :place place-belief)
        as-told (fn [{:keys [weight features]}] (double (reduce * weight (for [[sense look] shows] (get-in features [sense look] 0.0)))))
        off (fn [h] (- (double (:weight h)) (double (as-told h))))
        mostly? (fn [share hypotheses] (<= (double certain) (/ (sum (map share hypotheses)) all)))
        ;; To ask how places are called by now takes what may have changed out of sight, which takes long
        thought (delay (frames/in-thought state)) called (if place-ref (partial place-ref state) #(frames/place-ref @thought %1 %2))
        there? (fn [{:keys [place reading]}] (or (= to place) (= place (called reading to))))]
    ;; Where it was not told what comes that is whatever comes
    (if (or (nil? to) (mostly? as-told (filter #(= to (:place %)) known)))
      (assoc focus :way (rest way))
      (let [{here true elsewhere false} (group-by there? known)]
        (cond (mostly? as-told here) (assoc focus :way (rest way))
              (mostly? off here) (assoc focus :way () :ended (if (asks-otherwise? (rest way) to shows (shown (apply max-key off here))) :guard :otherwise))
              (mostly? :weight elsewhere) (assoc focus :way () :ended :elsewhere)
              :else (assoc focus :way () :ended :unsure))))))

;; ---- a rollout ----

(defn- checked [k x valid?]
  (when-not (valid? x)
    (throw (ex-info (str "Place plan " k " is not valid") {:error :invalid-efe-input k x})))
  x)

(defn- preferred
  "The preferences from `now` on. If there are functions that tell them, they are
  asked this once, with what is so now."
  [{:keys [preferences preferences-fn modality-preferences-fns]} now]
  (let [ask (fn [f] ((checked :preferences-fn f fn?) now))
        each (if (some? preferences-fn) (ask preferences-fn) preferences)]
    (doseq [id (keys modality-preferences-fns)]
      (checked :modality-preferences-fns id #(or (nil? each) (and (map? each) (contains? each %)))))
    (cond-> each modality-preferences-fns (merge (update-vals modality-preferences-fns ask)))))

(defn- prepared
  "The options of who believes this, with nothing left out and nothing that is not
  used here."
  [opts place-belief]
  (let [share? (fn [x] (and (efe-math/finite-number? x) (<= 0.0 (double x) 1.0)))
        many? (fn [x] (and (integer? x) (pos? (long x))))
        {:keys [pw iw]} (efe-math/term-weights opts)
        gamma (checked :gamma (or (:gamma opts) efe-math/default-gamma) share?)
        budget (merge (select-keys defaults [:nodes :least :beam]) (:budget opts))]
    (doseq [k [:nodes :least :beam]] (checked k (k budget) many?))
    (checked :steps (:steps budget) #(or (nil? %) (many? %)))
    (-> (select-keys opts [:beta :risk-weight :parameter-novelty-weight :transition-novelty-weight :modality-weights
                           :cost-weight :costs :root-costs :intrinsic-weight :intrinsic-bonus
                           :action-durations :root-action-durations :duration-discount-mode :duration-cost-mode :duration-cost-weight])
        (assoc :budget budget
               :gamma gamma
               :preferences (preferred opts {:depth 0 :state-belief place-belief :gamma gamma :horizon (:steps budget)})
               :beta (or (:beta opts) efe-math/default-beta)
               :info-gain-weight (if (zero? (double pw)) 0.0 iw)
               :by (checked :by (:by opts) #(contains? #{nil :sweep :search} %))
               :certain (case (:by opts) :sweep 0.0 (checked :certain (:certain opts (:certain defaults)) share?))
               :temperature (checked :planning-temperature (or (:planning-temperature opts) efe-math/default-planning-temperature)
                                     #(and (efe-math/finite-number? %) (pos? (double %))))))))

(defn- planned
  "What a rollout goes by, and the numbers that situations get on the way."
  [state place-belief signals step links {:keys [budget certain gamma info-gain-weight] :as opts}]
  (let [{:keys [rw pw tw]} (efe-math/term-weights opts)
        each (fn [opts signal] [(efe-math/action-price opts signal) (double (or (get-in (efe-math/step-cost-duration opts signal) [:dp :duration-discount]) gamma))])
        priced (mapv #(each opts %) signals)
        plan {:state state :believed place-belief :signals signals :step step :links (or links frames/guarded-links)
              :opts opts :budget budget :certain certain
              :modalities (modalities opts) :rw rw :pw pw :tw tw :iw info-gain-weight
              :prices (mapv first priced) :discounts (mapv second priced) :at-first (mapv #(each (efe-math/root-options opts %) %) signals)
              :numbers (volatile! {unknown nowhere}) :situations (volatile! [unknown unknown unknown]) :sensed (volatile! [nowhere nowhere nowhere])
              :asked (volatile! {})}]
    (assoc plan :arrive (memoize (partial arrival plan)))))

(defn- as-now
  "Where the agent may be, as a belief. What it takes to be somewhere, but does not
  tell where, was not looked at, unless that is all."
  [{:keys [believed] :as plan}]
  (let [believed (filter (comp pos? double :weight) believed)
        all (sum (map :weight believed))
        elsewhere (if (some :place believed) hidden nowhere)]
    (vec (sort (added (for [{:keys [place weight] :as h} believed [p situation] (as-sensed h)]
                        [(if place (number-of plan situation) elsewhere) (/ (* (double weight) (double p)) all)]))))))

(defn- onward
  "Where the answers to all signals lead, [[weight to] ..], by how much that counts
  from here. `ways` gives those of one answer."
  [{:keys [discounts]} ways answers]
  (for [[answer discount] (map vector answers discounts) :when answer [p to] (ways answer)]
    [(* (double p) (double discount)) to]))

(defn- with-table
  "Adds the `:rows` of the situations that may be met, as many as `nodes` allows, and
  whether from one on all is told, `:settled?`."
  [{:keys [budget opts] :as plan} belief nodes]
  (let [places (fn [{:keys [ways]}] (remove (comp no-situation second) ways))
        plan (assoc plan :rows {nowhere (row plan nowhere)})
        rows (merge (:rows plan) (grown (apply dissoc (into {} belief) no-situation) #(row plan %) #(onward plan places %) (assoc budget :nodes nodes)))]
    (assoc plan :rows rows
           :settled? (case (:by opts)
                       :sweep (constantly true)
                       :search no-situation
                       (complement (unsettled rows))))))

(defn- with-beliefs
  "Adds what comes of every signal `:now`, and of those given later by what the agent
  will believe then, for as many beliefs as `nodes` allows."
  [{:keys [signals budget iw] :as plan} belief nodes]
  (let [{:keys [steps]} budget
        weigh (fn [belief tells?] (mapv #(weighed plan belief % tells?) (range (count signals))))
        beliefs (fn [{:keys [ways]}] (filter (comp vector? second) ways))
        now (weigh belief true)
        begin (added (for [[weight to] (onward plan beliefs now) :when (pos? (double weight))] [to weight]))]
    (assoc plan :now now
           :beliefs (grown begin #(weigh % (pos? (double iw))) #(onward plan beliefs %)
                           {:nodes nodes :steps (some-> steps long dec)}))))

(defn- looked
  "Adds what may come, a little of it first and then twice as much each time, until to
  look at more would change nothing or the budget is used up. That is also added as arrays,
  `:laid`, and what these come to, `:swept`, and why it `:stopped`."
  [{:keys [budget] :as plan} belief]
  (let [most (long (:nodes budget))]
    (loop [nodes (min most (long (:least budget)))]
      (let [{:keys [rows beliefs] :as plan} (-> plan (with-table belief nodes) (with-beliefs belief nodes))
            laid (laid-out plan) swept (delay (swept laid plan))
            stopped (cond (< (max (dec (count rows)) (count beliefs)) nodes) :all-seen
                          (settled? laid swept plan) :settled
                          (= nodes most) :budget)]
        (if stopped (assoc plan :laid laid :swept @swept :stopped stopped) (recur (min most (* 2 nodes))))))))

(defn- scored
  "All signals that can be given now, [[signal candidate] ..], with what comes after them."
  [{:keys [signals now rows laid swept] :as plan} belief]
  (let [{:keys [values left]} swept {:keys [lost known seen]} laid along (along laid swept lost known seen) plan (assoc plan :evaluated (* (count signals) (count rows)))]
    (vec (for [[signal answer {:keys [ways lost]}] (map vector signals now (:now laid)) :when answer]
           [signal (candidate plan signal (first-step plan signal belief answer)
                              {:ahead (led values ways 1 0) :lost lost :left (led left ways 2 3) :along (led along ways 2 3)})]))))

(defn rollout
  "Scores every one of `signals` by the expected free energy of giving it now and of
  all that comes after, for an agent that takes `place-belief` to be true, see
  `frames/place-belief`. What it gives has the shape of `efe/rollout`.

  It also tells how much of all that may come was not looked at. The most of that,
  whatever the agent does, is `:left-out`, and no score is off by more than what may come
  of as much. If it is nothing they are exact and it is `:complete?`, but for the
  `:tolerance` if it looks ahead for ever. How much there is `:left-along` the way that is
  best, with the signal that is `:chosen` first, tells how far that can be relied on. Both
  are told of each candidate too. A share of the belief that has no `:place`, next to
  others that do, was not looked at either, nor what the step leaves `:untold`. No budget
  makes that less.

  How many `:situations` were asked for is told, and why it `:stopped`: `:all-seen`, there
  were no more, `:settled`, to look at more would change nothing, or `:budget`, that is
  used up. Who learns wants to go where there is the most to learn, and only knows that
  nothing teaches more if the step tells how much the unknown does. Else it uses up the budget.

  The way that is meant with the signal that is `:chosen`, by what most likely comes each
  time, is the `:focus`. That is only told, for who goes by it without planning anew
  (`follow`) or learns from it. It has

    :way     its steps, [{:place :signal :guard :to :shows :weight} ..]: from where and by which
             signal, what that asks for, where it leads, what the place and the agent show then,
             {sense look}, and how likely it is that this comes. The `:guard` is that of the
             link and of the rules by which it does. It is nil if they ask for nothing, or if no
             link is known that may hold, as where nobody went that way yet. It is looked up
             once the step is read, which takes longer than to tell the rest.
    :ended   why it goes no further. `:goal`, what is preferred the most comes then, more likely
             than not. `:unknown`, nothing is known of what comes. `:unsure`, the agent would not
             know where it is. `:guard`, most likely the last step leads nowhere, and there it is
             not known that what it asks for is so. `:nothing-better`, what follows is no better
             than to be where it was before. `:view`, it was not looked any further.
    :weight  how likely the whole way is.
    :for     what comes at its end, {:place :shows :outcome :teaches}, `:outcome` in the shape of
             the preferences, and how many nats that teaches.

  The options are those of `efe/rollout`: `:preferences`, a vector or {modality
  vector}, `:gamma`, `:beta`, the weights, `:costs` and `:intrinsic-bonus`, that count
  on every step, durations, and what counts for the first step only, `:root-costs`
  and `:root-action-durations`. What is given for each signal goes by the signal.
  A `:preferences-fn`, and those of the `:modality-preferences-fns`, are asked once at
  the start, with `place-belief` as the `:state-belief`. What they tell holds for the
  whole look-ahead, and is given back as the `:preferences`. Besides there are

    :budget   {:nodes :least :beam :steps}, how many situations are asked for and how many
              beliefs are weighed at the most, and how many to begin with, how many situations
              a belief tells apart, and how many steps it looks ahead, for ever if that is
              not given. If `:nodes` and `:least` are the same it asks for so many at once,
              if there are. The step gets it as well.
    :certain  how sure the agent has to be of its situation to count as knowing it.
    :step     what tells what comes of a signal, `frames/generative-step` if not given.
              Then what may have changed out of sight is weighed once for all that is asked
              (`frames/in-thought`). Who gives a step that asks for that does so before.
              It is asked for what comes next with the `frames/belief-keys` of what it gave,
              for one situation at a time. A signal without any hypotheses can not be given
              there. A hypothesis, also the one without a place, may tell the outcomes with
              `:outcome-dist` {modality {outcome p}}. Those not named there are as likely as
              each other. `:parameter-novelty` {modality nats} tells what is left to learn of
              them. In the answer, `:transition-novelty` nats tell what is left to learn of
              where the signal leads, and `:untold` how likely something may come of it
              that is not among the hypotheses. By which rules one came, `:applied-rules`, is
              only used to tell the `:focus`.
    :links    what tells how signals lead on from a place, by the state and its name, for the
              `:focus` as well, `frames/guarded-links` if not given.
    :by       :sweep, as if the agent always knew its situation, or :search, on beliefs
              only. That is for comparing the two ways to work it out."
  [state place-belief signals {:keys [step links] :as opts}]
  (let [[state step] (if step [state step] [(frames/in-thought state) frames/generative-step])
        signals (checked :signals (vec (distinct signals)) seq)
        place-belief (checked :place-belief place-belief #(pos? (sum (map :weight %))))
        {:keys [budget gamma temperature] :as opts} (prepared opts place-belief)
        plan (planned state place-belief signals step links opts)
        belief (as-now plan)
        {:keys [rows beliefs swept stopped] :as plan} (looked plan belief)
        candidates (scored plan belief) by-signal (into {} candidates)
        {:keys [chosen] :as selected} (selection candidates temperature)
        left-out (double (reduce max (map :left-out (vals by-signal))))]
    (merge {:method :place-plan :fallback? (boolean (some :fallback? (vals by-signal)))
            :step-methods (vec (sort (distinct (map :method (vals by-signal)))))
            :horizon (inc (long (:done swept))) :beam-width (:beam budget) :evaluated-steps (* (count signals) (count rows))
            :situations (dec (count rows)) :beliefs (count beliefs) :stopped stopped
            :gamma gamma :preferences (:preferences opts) :state-belief place-belief
            :complete? (zero? left-out) :left-out left-out :left-along (:left-along (by-signal chosen)) :focus (focus plan belief (.indexOf signals chosen))
            :candidate-scores by-signal :scores (update-vals by-signal :score) :efes (update-vals by-signal :efe)}
           selected)))
