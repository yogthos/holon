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
  does not tell what is usual. What is not looked at because the budget is used up
  is taken for that, or for known if it is a belief. The result tells how much of
  all that is to come that is, at the most. Where the step says that something else
  may come than it tells, the plan goes by what it tells, but that counts as not
  looked at.

  Limits: in thought nothing is learned. So a try that failed is as likely to work
  the next time, unless the step tells what is found out by it, and what there is to
  learn at a place counts on every visit. Preferences stay as they are now during
  the whole look-ahead."
  (:require [holon.agent.efe-math :as efe-math]
            [holon.agent.preference :as preference]
            [holon.columns.frames :as frames]
            [holon.free-energy :as fe]
            [holon.numeric :as numeric]
            [jolt.native :refer [defnative native]]))

(set! *unchecked-math* true)

(def defaults
  {:nodes 64         ; how many situations are asked for, and how many beliefs weighed. More hardly changes what is chosen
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

;; Situations go by number, and two are always there. The agent can not tell one from
;; the other, that is only for telling what was left out
(def ^:private nowhere "The number of `unknown`." 0)
(def ^:private unseen "The number of all that was not looked at." 1)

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
  "What comes of a signal: `:ends` are [from to p arrival], from and to which
  situation. The `:ways` that it leads go by what is sensed then, and are `:told?` if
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
        left (if complete? nowhere unseen)
        ends (vec (for [{:keys [place weight outcome-dist parameter-novelty] :as h} hypotheses
                        :when (pos? (double weight))
                        :let [came (arrive outcome-dist parameter-novelty)]
                        [p to] (as-sensed h)]
                    [n (if place (number-of plan to) left) (* (double weight) (double p)) came]))]
    (when (seq hypotheses)
      (answered plan ends (double (or transition-novelty 0.0)) (double (or untold 0.0))))))

(defn- led-nowhere
  "What comes of the signal `k` in the situation `n` if it is not known where that
  leads: the same as where nothing is known. It leads `to` one of those two."
  [{:keys [arrive rows] :as plan} n k to]
  (let [usual (for [[_ _ p came] (get-in rows [nowhere k :ends])] [n to p came])]
    (answered plan (if (seq usual) (vec usual) [[n to 1.0 (arrive nil nil)]]) 0.0 0.0)))

(defn- row [{:keys [signals] :as plan} n]
  (let [answers (mapv #(answer plan n %) signals)]
    (if (some some? answers) answers (mapv #(led-nowhere plan n % nowhere) (range (count signals))))))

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
            :let [so (vec (for [[from to p came :as end] ends
                                :let [q (* (double p) (double (nth (row end) outcome)))] :when (pos? q)]
                            [from to q came]))]
            :when (seq so)]
        so))))

(defn- told-apart
  "`ends` by what is sensed and then by what came of it, as `:groups`, and as `:told`
  how much each of these says of where they come from. Unless it is asked what it
  `tells`, only what makes a difference later is told apart."
  [{:keys [modalities sensed]} ends tells?]
  (let [unsure (fn [groups] (if tells? (sum (map doubt groups)) 0.0))
        ;; what was left out goes its own way, though nothing tells it from the unknown
        kept-apart (fn [[[_ to] :as group]] (if (#{nowhere unseen} to) (vals (group-by second group)) [group]))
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
  (let [answers (for [[n p] belief] [p (if-let [row (rows n)] (nth row k) (led-nowhere plan n k unseen)) n])]
    (when (some second (or (seq (remove (comp #{nowhere unseen} peek) answers)) answers))
      (let [answers (for [[p a n] answers] [p (or a (led-nowhere plan n k nowhere))])
            mean (fn [f] (sum (for [[p a] answers] (* (double p) (double (f a))))))
            ends (vec (for [[p {:keys [ends]}] answers [from to q came] ends] [from to (* (double p) (double q)) came]))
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

(defn- missing
  "How much of an answer that leads `ways`, [[p to seen known] ..], is not looked at. That
  is `:lost` at once if it is not known what arriving costs, or if it is `untold`. Nobody
  knows of which way that is a part, so each of them may be `:known` but for that, and no
  further than all that is told."
  [ways untold]
  (let [known (sum (map peek ways)) told (max 0.0 (- known (double untold)))]
    {:lost (+ (- (sum (map first ways)) known) (double untold)) :known (mapv #(min told (double (peek %))) ways)}))

(defn- laid-out
  "All rows and beliefs as arrays: what every signal costs there, `:cost`, how likely it
  leads where, `:p` and `:to`, and `:from` where on these tell of it. What was not opened
  is `unseen`, and a belief is what it consists of. What was not looked at goes by the
  same ways: how much of a signal is `:lost` at once, and how much of each way is `:known`
  and to where, `:seen`, as those that are cut lead to `unseen` there. Where an answer
  itself leads to `unseen` it is not even known what arriving costs, so that is lost at once."
  [{:keys [signals prices discounts rows beliefs]}]
  (let [nodes (vec (concat [nowhere unseen] (sort (remove #{nowhere} (keys rows))) (keys beliefs)))
        at (zipmap nodes (range))
        lands (fn lands [[p to cut?]]
                (cond (= unseen to) [[p to to 0.0]]
                      (not (vector? to)) (let [i (get at to unseen)] [[p i (if cut? unseen i) p]])
                      (at to) [[p (at to) (at to) p]]
                      :else (mapcat (fn [[n q]] (lands [(* (double p) (double q)) n true])) to)))
        answers (vec (for [node nodes [k price] (map-indexed vector prices)
                           :let [{:keys [cost ways untold]} (nth (cond (vector? node) (beliefs node) (= unseen node) (rows nowhere) :else (rows node)) k) ways (vec (mapcat lands ways))]]
                       (assoc (missing ways (or untold 0.0)) :ways ways :cost (if cost (+ (double price) (double cost)) Double/POSITIVE_INFINITY))))
        ways (mapcat :ways answers)]
    {:lands lands :nodes (count nodes) :signals (count signals)
     :counts (double-array (for [_ nodes discount discounts] discount))
     :from (long-array (reductions + 0 (map (comp count :ways) answers)))
     :cost (double-array (map :cost answers)) :p (double-array (map first ways)) :to (long-array (map second ways))
     :lost (double-array (map :lost answers)) :known (double-array (mapcat :known answers)) :seen (long-array (map #(nth % 2) ways))}))

(defn- in-the-end
  "What it comes to to stay for ever where nothing is known, if it comes to anything."
  ^double [{:keys [rows prices discounts]}]
  (if (every? #(< (double %) 1.0) discounts)
    (double (reduce min (map (fn [a price d] (/ (+ (double (:cost a)) (double price)) (- 1.0 (double d)))) (rows nowhere) prices discounts)))
    0.0))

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
  most of any signal, but not more than all. That is done until neither changes by more than `enough`, but no
  more than `sweeps` times. Both are changed in place. Tells how often it was done."
  ^long [{:keys [nodes signals ^doubles counts ^longs from ^doubles cost ^doubles p ^longs to ^doubles lost ^doubles known ^longs seen]}
         sweeps enough ^doubles values ^doubles left]
  (let [nodes (long nodes) signals (long signals) unseen (long unseen) sweeps (long sweeps) enough (double enough)]
    (native [^long nodes ^long signals ^long unseen ^long sweeps ^double enough ^doubles counts ^longs from
             ^doubles cost ^doubles p ^longs to ^doubles lost ^doubles known ^longs seen ^doubles values ^doubles left]
      (let [values' (double-array nodes) left' (double-array nodes)]
        (loop [h 0 changed 1.0e300]
          (if (or (<= changed enough) (== h sweeps))
            h
            (do (dotimes [i nodes]
                  (loop [k 0 least 1.0e300 most 0.0]
                    (if (< k signals)
                      (let [j (+ (* i signals) k) way (aget from j) end (aget from (inc j))
                            comes-to (+ (aget cost j) (* (aget counts j) (follows way end p to values)))
                            missed (+ (aget lost j) (* (aget counts j) (follows way end known seen left))) missed (if (< missed 1.0) missed 1.0)]
                        (recur (inc k) (if (< comes-to least) comes-to least) (if (> missed most) missed most)))
                      (do (aset values' i least) (aset left' i most)))))
                (aset left' unseen 1.0)
                (let [a (put values values') b (put left left')]
                  (recur (inc h) (if (> a b) a b))))))))))

(defn- swept
  "What is still to come at each node, once the first step is done, and how much of
  it was not looked at, whatever is done. Both discounted. If it is asked for ever it
  goes on until all sweeps to come would change less than the `:tolerance`. If it does
  not come to that, what comes after the last sweep was not looked at."
  [{:keys [nodes] :as laid} {:keys [budget discounts] :as plan}]
  (let [steps (some-> (:steps budget) long dec)
        sweeps (long (or steps (:sweeps defaults)))
        slowest (double (reduce max discounts))
        values (double-array nodes (if steps 0.0 (in-the-end plan))) left (double-array nodes)
        done (sweep laid sweeps (if steps 0.0 (* (double (:tolerance defaults)) (- 1.0 slowest))) values left)
        after (if (or steps (< done sweeps)) 0.0 (Math/pow slowest sweeps))]
    {:values values :left (double-array (map #(min 1.0 (+ after (double %))) left)) :sweeps done}))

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
        flat? (= ::only (:id (first modalities)))
        by-id (fn [k] (if flat? (k (first each)) (zipmap (map :id modalities) (map k each))))
        next-belief (vec (for [[p to] (grouped ends)] (assoc (if (= unseen to) unknown (nth @situations to)) :weight p)))]
    (-> (efe-math/assemble-step
         {:action signal :b believed :b-next next-belief :rows (by-id :rows) :q-o (by-id :q-o)
          :pv {:exp-util (of :expected-utility) :pragmatic (of :pragmatic) :risk (of :risk) :ambiguity (of :ambiguity) :entropy-q (of :entropy)}
          :info (sum told) :pn-raw (of :parameter-novelty) :tn-raw transition-novelty
          :modality-terms (when-not flat? (zipmap (map :id modalities) (map #(dissoc % :rows) each)))
          ;; a fallback only if nothing at all is known
          :observations (if (= [nowhere] (map first belief)) 0 1)
          :opts (efe-math/root-options opts signal)})
        (assoc-in [:terms :recognition-gain] (first told)))))

(defn- candidate
  "A signal that is given now, scored with what comes after it, in the shape of
  `efe/rollout`."
  [{:keys [opts asked]} signal {:keys [terms method fallback?] :as step} ahead lost left]
  (let [discount (double (or (:duration-discount step) (:gamma opts)))
        efe (+ (double (:total-efe terms)) (* discount (double ahead)))]
    {:action signal :efe efe :score (- efe) :terms terms
     :step-terms [(select-keys terms [:expected-utility :pragmatic-cost :risk :ambiguity :info-gain :recognition-gain
                                      :parameter-novelty :outcome-novelty :transition-novelty
                                      :outcome-novelty-weight :transition-novelty-weight :cost :efe :total-efe
                                      :expected-duration :duration-discount :duration-cost])]
     :continuation [signal] :method method :fallback? fallback? :step-methods [method]
     :rollout-depth 1 :evaluated-steps asked :left-out (min 1.0 (+ (double lost) (* discount (double left))))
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
        budget (merge (select-keys defaults [:nodes :beam]) (:budget opts))]
    (doseq [k [:nodes :beam]] (checked k (k budget) many?))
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
  [state place-belief signals step {:keys [budget certain gamma info-gain-weight] :as opts}]
  (let [{:keys [rw pw tw]} (efe-math/term-weights opts)
        plan {:state state :believed place-belief :signals signals :step step
              :opts opts :budget budget :certain certain
              :modalities (modalities opts) :rw rw :pw pw :tw tw :iw info-gain-weight
              :prices (mapv #(efe-math/action-price opts %) signals)
              :discounts (mapv #(double (or (get-in (efe-math/step-cost-duration opts %) [:dp :duration-discount]) gamma)) signals)
              :numbers (volatile! {unknown nowhere}) :situations (volatile! [unknown unknown]) :sensed (volatile! [nowhere nowhere])}]
    (assoc plan :arrive (memoize (partial arrival plan)))))

(defn- as-now
  "Where the agent may be, as a belief. What it takes to be somewhere, but does not
  tell where, was not looked at, unless that is all."
  [{:keys [believed] :as plan}]
  (let [believed (filter (comp pos? double :weight) believed)
        all (sum (map :weight believed))
        elsewhere (if (some :place believed) unseen nowhere)]
    (vec (sort (added (for [{:keys [place weight] :as h} believed [p situation] (as-sensed h)]
                        [(if place (number-of plan situation) elsewhere) (/ (* (double weight) (double p)) all)]))))))

(defn- onward
  "Where the answers to all signals lead, [[weight to] ..], by how much that counts
  from here. `ways` gives those of one answer."
  [{:keys [discounts]} ways answers]
  (for [[answer discount] (map vector answers discounts) :when answer [p to] (ways answer)]
    [(* (double p) (double discount)) to]))

(defn- with-table
  "Adds the `:rows` of the situations that may be met, as far as the budget goes, and
  whether from one on all is told, `:settled?`."
  [{:keys [budget opts] :as plan} belief]
  (let [places (fn [{:keys [ways]}] (remove (comp #{nowhere unseen} second) ways))
        plan (assoc plan :rows {nowhere (row plan nowhere)})
        rows (merge (:rows plan) (grown (dissoc (into {} belief) nowhere unseen) #(row plan %) #(onward plan places %) budget))]
    (assoc plan :rows rows
           :settled? (case (:by opts)
                       :sweep (constantly true)
                       :search #{nowhere unseen}
                       (complement (unsettled rows))))))

(defn- with-beliefs
  "Adds what comes of every signal `:now`, and of those given later by what the agent
  will believe then, as far as the budget goes."
  [{:keys [signals budget iw] :as plan} belief]
  (let [{:keys [steps]} budget
        weigh (fn [belief tells?] (mapv #(weighed plan belief % tells?) (range (count signals))))
        beliefs (fn [{:keys [ways]}] (filter (comp vector? second) ways))
        now (weigh belief true)
        begin (added (for [[weight to] (onward plan beliefs now) :when (pos? (double weight))] [to weight]))]
    (assoc plan :now now
           :beliefs (grown begin #(weigh % (pos? (double iw))) #(onward plan beliefs %)
                           (cond-> budget steps (assoc :steps (dec (long steps))))))))

(defn rollout
  "Scores every one of `signals` by the expected free energy of giving it now and of
  all that comes after, for an agent that takes `place-belief` to be true, see
  `frames/place-belief`. What it gives has the shape of `efe/rollout`, and tells how
  much of all that may come was not looked at, `:left-out`, at the most, whatever the
  agent does. If that is nothing the scores are exact and it is `:complete?`, but for
  the `:tolerance` if it looks ahead for ever. A share of the belief that has no
  `:place`, next to others that do, was not looked at either, nor what the step leaves
  `:untold`. No budget makes that less.

  The options are those of `efe/rollout`: `:preferences`, a vector or {modality
  vector}, `:gamma`, `:beta`, the weights, `:costs` and `:intrinsic-bonus`, that count
  on every step, durations, and what counts for the first step only, `:root-costs`
  and `:root-action-durations`. What is given for each signal goes by the signal.
  A `:preferences-fn`, and those of the `:modality-preferences-fns`, are asked once at
  the start, with `place-belief` as the `:state-belief`. What they tell holds for the
  whole look-ahead, and is given back as the `:preferences`. Besides there are

    :budget   {:nodes :beam :steps}, how many situations are asked for and how many
              beliefs are weighed, how many situations a belief tells apart, and how
              many steps it looks ahead, for ever if that is not given. The step gets
              it as well.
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
              that is not among the hypotheses.
    :by       :sweep, as if the agent always knew its situation, or :search, on beliefs
              only. That is for comparing the two ways to work it out."
  [state place-belief signals {:keys [step] :as opts}]
  (let [[state step] (if step [state step] [(frames/in-thought state) frames/generative-step])
        signals (checked :signals (vec (distinct signals)) seq)
        place-belief (checked :place-belief place-belief #(pos? (sum (map :weight %))))
        {:keys [budget gamma temperature] :as opts} (prepared opts place-belief)
        plan (planned state place-belief signals step opts)
        belief (as-now plan)
        {:keys [rows beliefs now] :as plan} (-> plan (with-table belief) (with-beliefs belief))
        {:keys [lands] :as laid} (laid-out plan)
        {:keys [^doubles values ^doubles left sweeps]} (swept laid plan)
        asked (* (count signals) (count rows))
        candidates (vec (for [[signal answer] (map vector signals now) :when answer
                              :let [ways (mapcat lands (:ways answer)) {:keys [lost known]} (missing ways (:untold answer))]]
                          [signal (candidate (assoc plan :asked asked) signal (first-step plan signal belief answer)
                                             (sum (for [[p to] ways] (* (double p) (aget values to))))
                                             lost (sum (map (fn [[_ _ seen] known] (* (double known) (aget left seen))) ways known)))]))
        left-out (double (reduce max (map (comp :left-out second) candidates)))]
    (merge {:method :place-plan :fallback? (boolean (some (comp :fallback? second) candidates))
            :step-methods (vec (sort (distinct (map (comp :method second) candidates))))
            :horizon (inc (long sweeps)) :beam-width (:beam budget) :evaluated-steps asked
            :situations (dec (count rows)) :beliefs (count beliefs)
            :gamma gamma :preferences (:preferences opts) :state-belief place-belief
            :complete? (zero? left-out) :left-out left-out
            :candidate-scores (into {} candidates)
            :scores (into {} (map (fn [[signal c]] [signal (:score c)])) candidates)
            :efes (into {} (map (fn [[signal c]] [signal (:efe c)])) candidates)}
           (selection candidates temperature))))
