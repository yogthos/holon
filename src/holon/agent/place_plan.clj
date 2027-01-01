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
  comes of it, its price, and what the agent is told of the situation it was in. While
  it learns there is also what is left to learn of what comes of it. Both are
  in nats, whatever is preferred, and nothing is in both: together they are all that the
  step tells of what is not known. To be told what chance made of a step is worth
  nothing by itself.

  To try the same again teaches less, so along each way it counts what was tried
  on it. Whoever learns meets a situation as another one if something was tried before
  that taught anything. These have no end, and if there are too many some of what may be
  learned does not count. So who learns may find a way better than it is told to be,
  never worse, and how much that is at the most is told.

  Where an outcome ends it all, as `:ending` tells, what that step brought counts
  once more for each step that would have followed. Otherwise it would be best to end
  it as soon as possible, as every step costs something.

  What nothing is known of, the hypothesis without a place, is a row like the
  others: one stays there, and any outcome is as likely as any other if the step
  does not tell what is usual. What there may be to learn there does not count, as nobody
  knows whether the next step is something new or the same once more. What is not looked at is taken for that, or for known
  if it is a belief. The result tells how much of all that is to come that is, at the
  most and along the way that is best. Where the step says that something else may
  come than it tells, the plan goes by what it tells, but that counts as not looked at.
  Nor does it tell where the agent was that it came to something that nothing is known of, as
  that may show anything.

  An agent may read what it sensed in many ways that agree on where it is and on what it will sense, and differ in how likely that is. It
  can not choose by which of these is so, so that is one situation: the whole belief with all its readings, each of which goes on by itself in it. None is dropped
  or put together with another one. What comes next makes each of them a little more or less likely, so hardly a belief is ever met twice. One that was not
  looked at goes by that which it has the most in common with, and only what they do not have in common counts as not looked at. Whatever is done, the two
  can not differ by more than what may come of that, and what it is worth to be told which part it was.

  It looks at no more than it takes. It begins with a few rows, and goes on with twice
  as many until what is best would be the same if all the others were as good as
  anything can be, as LAO* does (Hansen and Zilberstein 2001), or the budget is used up.
  What was not looked at may also tell where the agent is, no more than it does not know when it comes
  there, and by each step after that no more than a belief can be unsure of. So it is seldom settled before all
  was looked at or the budget is used up, unless that does not count, or what is preferred matters more.

  Limits: in thought nothing is learned, but how much there still is. So a try that
  failed is as likely to work the next time, unless the step tells what is found out by
  it. Preferences stay as they are now during the whole look-ahead. The outcomes of
  several modalities are taken as if none depended on another, once it is known where a
  signal led."
  (:require [clojure.set :as set]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.preference :as preference]
            [holon.columns.frame-api :as frames]
            [holon.columns.place-rules :as place]
            [holon.free-energy :as fe]
            [holon.numeric :as numeric]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(def defaults
  {:nodes 128        ; how many situations are asked for at the most, and how many beliefs weighed
   :least 8          ; how many that are to begin with
   :settled 0.1      ; more is looked at as long as more than this of the best way there could be leads there
   :beam 8           ; how many situations a belief tells apart, by each reading of what was sensed that the agent has
   :tries 3          ; how often to try the same on one way may teach something, for who learns
   :histories 512    ; how many of them are told apart at the most by what was tried on the way there, besides those where nothing was, for who learns
   :apart 512        ; how much of what may be sensed after a signal is told apart by what comes of it
   :certain 0.9      ; from here on the agent counts as knowing its situation, as in `efe-sweep`
   :sweeps 1000 :tolerance 1.0e-6})

(defn- sum ^double [xs]
  (if (vector? xs)
    (let [n (count xs)]
      (cond (== 0 n) 0.0
            (== 1 n) (double (nth xs 0))
            (== 2 n) (+ (double (nth xs 0)) (double (nth xs 1)))
            (== 3 n) (let [a (double (nth xs 0)) b (double (nth xs 1)) c (double (nth xs 2))
                           t1 (if (<= a b) a b) t2 (if (<= a b) b a)
                           t3 (if (<= t2 c) t2 c) t4 (if (<= t2 c) c t2)
                           t5 (if (<= t1 t3) t1 t3) t6 (if (<= t1 t3) t3 t1)]
                       (+ (+ t5 t6) t4))
            :else (double (reduce + 0.0 (sort xs)))))
    (let [s (seq xs)]
      (cond (nil? s) 0.0
            (nil? (next s)) (double (first s))
            (nil? (nnext s)) (+ (double (first s)) (double (second s)))
            :else (double (reduce + 0.0 (sort s)))))))

(defn- nats "What a try teaches if there were `before` as many of it, by what the next one and those after it do." ^double [lessons before]
  (double (nth lessons before 0.0)))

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

(defn- parted
  "What comes of a step, {what {value p}}, once as far as that ends it all and once as far as it goes on
  from there, [[p over? outcomes] ..]. The `ending` tells which values of what do, {what #{value ..}}. As the
  step tells of each modality by itself, all others are as likely either way."
  [ending outcomes]
  (loop [[[what values] & more] (seq ending) left 1.0 outcomes outcomes parts []]
    (if (or (nil? what) (zero? left))
      (cond-> parts (pos? left) (conj [left false outcomes]))
      (let [{lasts true others false} (group-by #(contains? values (key %)) (get outcomes what))
            q (sum (map val lasts)) q (if (< (- 1.0 q) 1.0e-12) 1.0 q) of (fn [each p] (map (fn [[value x]] [value (/ (double x) (double p))]) each))]
        (if (< q 1.0e-12)
          (recur more left outcomes parts)
          (recur more (* left (- 1.0 q))
                 (if (= 1.0 q) outcomes (assoc outcomes what (into (update-vals (into {} lasts) (constantly 0.0)) (of others (- 1.0 q)))))
                 (conj parts [(* left q) true (assoc outcomes what (into {} (of lasts q)))])))))))

(defn- arrival
  "What comes of being led somewhere, [[p over? came] ..], as `parted`. What `came` has a distribution for
  each modality as its `:rows`, and tells what these cost, `:cost`. What there are no preferences for is told
  `:besides`, {what {value p}}. And it tells what is left to learn of all that, by the next try and by those after it:
  as the step `:teaches` it, {what [nats ..]}, and of all together, the `:lessons`. That is not about what is preferred, so nothing weighs it."
  [{:keys [modalities rw ending tries]} outcomes novelty]
  (let [ids (set (map :id modalities)) by-name? (not (ids ::only)) lessons (mapv (fn [n] (sum (map #(nats % n) (vals novelty)))) (range tries))
        ;; what is preferred ends it as well if it does not tell of that, by how likely it may be
        outcomes (into (or outcomes {}) (for [{:keys [id] :as modality} modalities :when (contains? ending id)] [id (into {} (map-indexed vector) (likely modality (get outcomes id)))]))]
    (when (and (not by-name?) (seq outcomes) (every? (partial contains? ending) (keys outcomes)))
      (throw (ex-info "What ends it all needs preferences for each modality" {:error :invalid-efe-input :ending ending :modalities (keys outcomes)})))
    (vec (for [[p over? outcomes] (parted ending outcomes)
               :let [valued (if by-name? (select-keys outcomes ids) (apply dissoc outcomes (keys ending))) rows (mapv #(likely % (of-modality % valued)) modalities)]]
           [p over? {:rows rows :besides (apply dissoc outcomes (keys valued)) :teaches novelty :lessons lessons
                     :cost (* (double rw) (sum (map (fn [{:keys [weight surprise]} row] (* (double weight) (sum (map * row surprise)))) modalities rows)))}]))))

;; ---- the table ----

(def ^:private unknown "Where nothing is known of." {:place nil :features {} :overlay {}})

;; Situations go by number, and four are always there. The agent can not tell those from each
;; other that are none, that is only for telling what was left out
(def ^:private nowhere "The number of `unknown`." 0)
(def ^:private unseen "The number of all that is there if it looks at more." 1)
(def ^:private over "The number of what comes after the end." 2)
(def ^:private hidden "The number of what is not told however much it looks at." 3)

(defn each-look
  "The ways in which what is shown may turn out, [[p features] ..], by `features` {sense {look p}}. Each of them is sure."
  [features]
  (if (and (map? features)
           (if (== 1 (count features))
             (let [looks (val (first features))]
               (and (== 1 (count looks)) (== 1.0 (double (val (first looks))))))
             (reduce-kv (fn [_ _ looks]
                          (if (and (== 1 (count looks)) (== 1.0 (double (val (first looks)))))
                            true
                            (reduced false)))
                        true features)))
    [[1.0 features]]
    (reduce (fn [all [channel looks]]
              (for [[p shown] all [look q] looks :when (pos? (double q))]
                [(* (double p) (double q)) (assoc shown channel {look 1.0})]))
            [[1.0 {}]] features)))

(def ^:private default-belief-keys frames/belief-keys)

(defn- as-sensed
  "A hypothesis as situations, one for each way in which what is shown there may
  turn out, [[p situation] ..], with all that the next step is asked with."
  [{:keys [place features] :as hypothesis}]
  (if-not place
    [[1.0 unknown]]
    (let [here (if (and (identical? default-belief-keys frames/belief-keys)
                        (contains? hypothesis :reading)
                        (contains? hypothesis :overlay)
                        (not (contains? hypothesis :recalled)))
                 {:place place :reading (:reading hypothesis) :features features :overlay (:overlay hypothesis)}
                 (dissoc (select-keys hypothesis frames/belief-keys) :weight))]
      (if (and (map? features) (== 1 (count features))
               (let [looks (val (first features))]
                 (and (== 1 (count looks)) (== 1.0 (double (val (first looks)))))))
        [[1.0 here]]
        (let [els (each-look features)]
          (if (and (vector? els) (== 1 (count els)) (identical? features (nth (nth els 0) 1)))
            [[(nth (nth els 0) 0) here]]
            (mapv (fn [[p shown]] [p (assoc here :features shown)]) els)))))))

(defn- names-of "What a place goes by: its name, or if several call it by names of their own, {who name}, each [who name]." [place]
  (if (map? place) (mapv vec place) [place]))

(defn- numbered
  "The number of what goes by `as`, a `situation` with what is `sensed` there. What it is by itself, if not
  that, and what makes it another one, is its `history`."
  [{:keys [numbers situations sensed histories]} as situation senses history]
  (or (@numbers as)
      (let [n (count @situations)]
        (vswap! numbers assoc as n)
        (vswap! situations conj situation)
        (vswap! sensed conj senses)
        (vswap! histories conj (or history [n nil]))
        n)))

(defn- number-of [plan situation]
  ;; the agent also senses what it has about it, but not what others show
  (or (@(:numbers plan) situation)
      (numbered plan situation situation [(:features situation) (:agent (:overlay situation))] nil)))

(defn- last-of
  "The number of a situation in which it is all over, by what it `cost` to come there. That is sensed as well."
  [plan {:keys [features overlay] :as situation} cost]
  (numbered plan [situation cost] situation [features (:agent overlay) over] [over cost]))

(defn- itself "What a situation is if it makes no difference how it was come to, by number." [{:keys [histories]} n] (first (nth @histories n)))
(defn- whatever "The number of what a situation is whichever reading of what was sensed it goes by, and what was tried on the way. That is one situation to go through, by each of its readings." [{:keys [alike]} n] (alike n))
(defn- none? "Whether nothing is known of where that is." [plan n] (contains? #{nowhere unseen hidden} (itself plan n)))
(defn- goes-on? "Whether it is known where that is, and that there is more to come." [plan n] (not (contains? #{nowhere unseen hidden over} (itself plan n))))

(defn- doubt
  "How unsure it is which situation `ends` come from, times how likely they are."
  ^double [ends]
  (let [s (seq ends)]
    (if (or (nil? s) (nil? (next s)))
      0.0
      (let [f0 (nth (first s) 0)]
        (if (every? #(= f0 (nth % 0)) (next s))
          0.0
          (let [shares (vals (reduce (fn [m [from _ p]] (assoc m from (+ (double (get m from 0.0)) (double p)))) {} s))
                all (sum shares)]
            (if (next shares) (- (sum (map #(* (double %) (Math/log (/ (double %) all))) shares))) 0.0)))))))

(defn- doubt-of "How unsure a belief is, [[situation p] ..], in nats." ^double [belief] (doubt (map (fn [[n p]] [n nil p]) belief)))

(defn- grouped
  "`ends` by where they lead, [[p to] ..], the likeliest first."
  [ends]
  (if (and (vector? ends) (== 1 (count ends)))
    (let [e (nth ends 0)] [[(double (nth e 2)) (nth e 1)]])
    (let [s (seq ends)]
      (cond
        (nil? s) []
        (nil? (next s)) (let [e (first s)] [[(double (nth e 2)) (nth e 1)]])
        :else
        (let [m (reduce (fn [acc e]
                          (let [to (nth e 1) p (double (nth e 2))]
                            (assoc acc to (+ (double (get acc to 0.0)) p))))
                        {} s)]
          (if (== 1 (count m))
            (let [e (first m)] [[(double (val e)) (key e)]])
            (vec (sort-by (fn [[p to]] [(- (double p)) to])
                          (reduce-kv (fn [v to p] (conj v [p to])) [] m)))))))))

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
  "What comes of a signal: `:ends` are [from to p came rules], from and to which
  situation, what comes of that and by which rules. The `:ways` that it leads go by what is sensed then, and are
  `:told?` if that is enough to know which it was. If not, it leaves so much `:doubt`, in nats. Something else may come
  of it, `:untold` is how likely that is. What the next try teaches and those after it, `:lessons`, is not in the
  `:cost`. It is `:leaving` that teaches where it leads."
  [{:keys [sensed certain pw tw tries] :as plan} ends novelty untold]
  (let [ne (count ends)
        tries (long tries)
        pw-d (double pw)
        tw-d (double tw)
        untold-d (double (or untold 0.0))]
    (cond
      (== 1 ne)
      (let [e (nth ends 0)
            to (nth e 1)
            p (double (nth e 2))
            came (nth e 3)
            lessons (if (zero? tries)
                      []
                      (let [cl (:lessons came)]
                        (loop [i 0 lv (transient [])]
                          (if (== i tries)
                            (persistent! lv)
                            (recur (inc i) (conj! lv (max 0.0 (+ (* tw-d (nats novelty i)) (* pw-d (* p (nats cl i)))))))))))]
        {:ends ends :ways [[p to false]] :told? true :doubt 0.0 :untold untold-d
         :cost (* p (double (:cost came))) :leaving novelty :lessons lessons})

      (== 2 ne)
      (let [sensed-v @sensed
            e0 (nth ends 0) e1 (nth ends 1)
            to0 (nth e0 1) to1 (nth e1 1)
            p0 (double (nth e0 2)) p1 (double (nth e1 2))
            c0 (nth e0 3) c1 (nth e1 3)
            k0 (if (= over (itself plan to0)) [to0] (nth sensed-v (long to0)))
            k1 (if (= over (itself plan to1)) [to1] (nth sensed-v (long to1)))
            mean-cost (+ (* p0 (double (:cost c0))) (* p1 (double (:cost c1))))
            lessons (if (zero? tries)
                      []
                      (let [l0 (:lessons c0) l1 (:lessons c1)]
                        (loop [n 0 lv (transient [])]
                          (if (== n tries)
                            (persistent! lv)
                            (let [ml (+ (* p0 (nats l0 n)) (* p1 (nats l1 n)))]
                              (recur (inc n) (conj! lv (max 0.0 (+ (* tw-d (nats novelty n)) (* pw-d ml))))))))))]
        (if (not= k0 k1)
          {:ends ends :ways [[p0 to0 false] [p1 to1 false]] :told? true :doubt 0.0
           :untold untold-d :cost mean-cost :leaving novelty :lessons lessons}
          (if (= to0 to1)
            {:ends ends :ways [[(+ p0 p1) to0 false]] :told? true :doubt 0.0
             :untold untold-d :cost mean-cost :leaving novelty :lessons lessons}
            (let [first0? (or (> p0 p1) (and (== p0 p1) (< (long to0) (long to1))))
                  hi-p (if first0? p0 p1) hi-to (if first0? to0 to1)
                  lo-p (if first0? p1 p0) lo-to (if first0? to1 to0)
                  told? (<= lo-p (- 1.0 (double certain)))
                  ways (if told? [[hi-p hi-to false] [lo-p lo-to true]] [[hi-p hi-to true] [lo-p lo-to true]])
                  dbt (if told?
                        0.0
                        (let [all (+ hi-p lo-p)]
                          (- (+ (* hi-p (Math/log (/ hi-p all)))
                                (* lo-p (Math/log (/ lo-p all)))))))]
              {:ends ends :ways ways :told? told? :doubt dbt
               :untold untold-d :cost mean-cost :leaving novelty :lessons lessons}))))

      :else
      (let [sensed-v @sensed
            groups (mapv grouped
                         (vals (loop [i 0 m {}]
                                 (if (== i ne)
                                   m
                                   (let [e (nth ends i)
                                         to (nth e 1)
                                         k (if (= over (itself plan to)) [to] (nth sensed-v (long to)))]
                                     (recur (inc i) (assoc m k (conj (get m k []) e))))))))
            told? (all-told? groups certain)
            mean-cost (sum (mapv (fn [e] (* (double (nth e 2)) (double (:cost (nth e 3))))) ends))
            lessons (if (zero? tries)
                      []
                      (loop [n 0 lv (transient [])]
                        (if (== n tries)
                          (persistent! lv)
                          (let [ml (sum (mapv (fn [e] (* (double (nth e 2)) (nats (:lessons (nth e 3)) n))) ends))]
                            (recur (inc n) (conj! lv (max 0.0 (+ (* tw-d (nats novelty n)) (* pw-d ml)))))))))]
        {:ends ends :ways (as-told groups told?) :told? told?
         :doubt (if told? 0.0 (sum (mapv (fn [g] (doubt (mapv (fn [[p to]] [to nil p]) g))) groups)))
         :untold untold-d :cost mean-cost :leaving novelty :lessons lessons}))))

(defn- answer
  "What comes of a signal in the situation `n`, nil if it can not be given there."
  [{:keys [state step asks arrive empty-arrive situations] :as plan} n signal]
  (let [{:keys [hypotheses complete? untold transition-novelty]} (step state [(assoc (nth @situations n) :weight 1.0)] signal asks)]
    (when (seq hypotheses)
      ;; the step tells what is not known, but not how much of that it did not look for
      (let [left (if complete? nowhere hidden)
            nh (count hypotheses)
            ea (when empty-arrive @empty-arrive)
            ends (loop [i 0 acc (transient [])]
                   (if (== i nh)
                     (persistent! acc)
                     (let [{:keys [place weight outcome-dist parameter-novelty applied-rules] :as h} (nth hypotheses i)
                           w (double weight)]
                       (if-not (pos? w)
                         (recur (inc i) acc)
                         (let [arrs (if (and ea (empty? outcome-dist) (empty? parameter-novelty))
                                      ea
                                      (arrive outcome-dist parameter-novelty))
                               sensed-ls (as-sensed h)
                               na (count arrs)
                               ns (count sensed-ls)]
                           (if (and (== 1 na) (== 1 ns))
                             (let [[q over? {:keys [cost] :as came}] (nth arrs 0)
                                   [p to] (nth sensed-ls 0)
                                   dest (cond over? (last-of plan to cost)
                                              place (number-of plan to)
                                              :else left)]
                               (recur (inc i) (conj! acc [n dest (* (* w (double q)) (double p)) came applied-rules])))
                             (let [acc' (loop [ai 0 a1 acc]
                                          (if (== ai na)
                                            a1
                                            (let [[q over? {:keys [cost] :as came}] (nth arrs ai)
                                                  wq (* w (double q))
                                                  a2 (loop [si 0 a2 a1]
                                                       (if (== si ns)
                                                         a2
                                                         (let [[p to] (nth sensed-ls si)
                                                               dest (cond over? (last-of plan to cost)
                                                                          place (number-of plan to)
                                                                          :else left)]
                                                           (recur (inc si) (conj! a2 [n dest (* wq (double p)) came applied-rules])))))]
                                              (recur (inc ai) a2))))]
                               (recur (inc i) acc'))))))))]
        (answered plan ends transition-novelty untold)))))

(defn- led-nowhere
  "What comes of the signal `k` in the situation `n` if it is not known where that
  leads: the same as where nothing is known. It leads `to` one of those that are none, and
  nobody knows what that teaches."
  [{:keys [arrive asked] :as plan} n k to]
  (let [usual (for [[_ there p came] (get-in @asked [nowhere k :ends])] [n (if (= over (itself plan there)) there to) p came])
        usual (if (seq usual) usual (for [[p over? {:keys [cost] :as came}] (arrive nil nil)] [n (if over? (last-of plan unknown cost) to) p came]))]
    (answered plan (mapv (fn [end] (update end 3 dissoc :teaches :lessons)) usual) nil 0.0)))

(defn- row
  "What comes of each signal in the situation `n`. That is asked once for all tables."
  [{:keys [signals asked] :as plan} n]
  (or (@asked n)
      (let [answers (mapv #(answer plan n %) signals)
            answers (if (some some? answers) answers (mapv #(led-nowhere plan n % nowhere) (range (count signals))))]
        (vswap! asked assoc n answers)
        answers)))

(defn- but-for-rounding "A share as a number that is the same if it only differs by rounding." ^double [p] (/ (double (Math/round (* 1.0e12 (double p)))) 1.0e12))

(defn- grown
  "Opens what can be reached from `begin`, {node weight} or [[node weight] ..], as far as `nodes` and
  `steps` allow, what is likely and soon first, as {node (open node)}. `onward`
  tells where an opened one leads, [[weight node] ..]. How much of
  a node is `new` to those that were opened may change that order, never what is opened if all fit."
  [begin open onward {:keys [nodes steps new]}]
  (let [steps (long (or steps Long/MAX_VALUE)) nodes (long nodes)
        entries (if (map? begin) (seq begin) begin)
        begin-map (if (map? begin) begin (into {} begin))
        ;; if there is less new in it than it was put down for, others may come first
        later (fn [[was i node] others weight]
                (when (and new (seq others))
                  (let [now (- (but-for-rounding (* (double weight) (double (new node)))))] (when (and (> now (double was)) (> now (double (ffirst others)))) [now i node]))))]
    (loop [waiting (into (sorted-set) (map-indexed (fn [i [node weight]] [(- (double weight)) i node])) entries)
           reached (update-vals begin-map (fn [weight] [(double weight) 0]))
           n (count entries)
           opened {}]
      (if-let [[_ _ node :as next-one] (first waiting)]
        (let [waiting (disj waiting next-one)
              [weight depth] (reached node)
              known (opened node)]
          (if (or (<= steps (long depth)) (and (nil? known) (<= nodes (count opened))))
            (recur waiting reached n opened)
            (if-let [put-off (when-not known (later next-one waiting weight))]
              (recur (conj waiting put-off) reached n opened)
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
                (recur waiting reached n (assoc opened node found))))))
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

;; ---- what was tried on the way ----

;; To try the same once more teaches less. So for who learns a situation is another one by what was tried on the way
;; there, {try times}, and each hypothesis that the agent has goes by its own. There is no end to these, and where one is
;; not told apart what is learned from there on does not count. If there are too many, each signal can also be given as if
;; nobody noticed what it teaches, which leads to no other one. As all are told apart where nothing was tried yet, one
;; lesson counts at least, wherever it is. What comes of all this is never better than it is, and `:spare` is what a step
;; may teach besides what counts

(defn- once-more
  "The number of the situation `n` for who `tried` so much on the way there."
  [{:keys [situations sensed] :as plan} n tried]
  (if (goes-on? plan n) (numbered plan [n tried] (nth @situations n) (nth @sensed n) [n tried]) n))

(defn- a-try
  "What it is to give the signal `k` in a situation, by number. It is the same try if that is the same place, what
  that and the agent show is the same, and the same comes of it, by the same rules. So what was changed elsewhere makes
  it another one if that makes a difference to it, but not if it only looks otherwise where it leads."
  [{:keys [spots signals situations sensed asked] :as plan} n k]
  (let [as-it-is (itself plan n) as-one (+ (* (long as-it-is) (count signals)) (long k)) answers (@asked as-it-is)]
    (cond (not answers) as-one ; nobody tried it yet
          (@spots as-one) (@spots as-one)
          :else (let [{:keys [ends lessons leaving]} (nth answers k)
                      comes (into #{} (map (fn [[what p]] [what (Math/round (* 1.0e9 (double p)))])) (added (for [[_ to p came rules] ends] [[[(:place (nth @situations to)) (= over (itself plan to))] (:rows came) (:besides came) rules] p])))
                      as [(:place (nth @situations n)) (nth @sensed n) k comes lessons leaving] first-one (get @spots as as-one)]
                  (vswap! spots assoc as first-one as-one first-one)
                  first-one))))

(defn- before
  "How often the signal `k` was tried in the situation `n` on the way there, nil if nobody counts what it teaches."
  [{:keys [histories] :as plan} n k]
  (when (goes-on? plan n) (when-let [tried (second (nth @histories n))] (get tried (a-try plan n k) 0))))

(defn- counted
  "What comes of the signal `k` in the situation `n` if what it teaches counts, which is `:taught` then, or, with `not-noticed?`, as if
  nobody noticed that, nil if that is the same. It leads to who `:tried` that as well."
  [{:keys [bases histories] :as plan} n not-noticed? k]
  (when-let [{:keys [ways cost lessons] :as answer} (nth (bases (itself plan n)) k)]
    (let [tried (second (nth @histories n)) times (long (before plan n k)) taught (nats lessons times)
          then (if (or not-noticed? (zero? taught)) tried (assoc tried (a-try plan n k) (inc times)))]
      (when-not (and not-noticed? (zero? taught))
        (assoc answer :tried then :ways (mapv (fn [[p to cut?]] [p (once-more plan to then) cut?]) ways)
               :cost (if not-noticed? cost (- (double cost) taught)) :taught (if not-noticed? 0.0 taught)
               :spare (cond not-noticed? taught (< times (count lessons)) 0.0 :else (or (peek lessons) 0.0)))))))

(defn- spare "What an answer may teach besides what counts, at the most." ^double [{:keys [spare lessons]}] (double (or spare (nats lessons 0))))

(defn- ends-of
  "The `:ends` of an answer to who is in the situation `n`."
  [plan n {:keys [ends tried]}]
  (if tried (mapv (fn [[_ to p came rules]] [n (once-more plan to tried) p came rules]) ends) ends))

(defn- stand-in
  "What tells what follows in the situation `n`: itself, or if there were too many the same for who does not learn, or `unseen`."
  [{:keys [rows] :as plan} n]
  (let [as-it-is (itself plan n)] (cond (contains? rows n) n (contains? rows as-it-is) as-it-is :else unseen)))

;; ---- beliefs ----

(defn- by-outcome
  "`ends` once for each outcome of a modality, by the `rows` that tell for each of them how likely those are, if that tells them apart."
  [ends rows]
  (if (apply = rows)
    [ends]
    (for [outcome (range (count (first rows)))
          :let [so (vec (for [[[_ _ p :as end] row] (map vector ends rows)
                              :let [q (* (double p) (double (nth row outcome)))] :when (pos? q)]
                          (assoc end 2 q)))]
          :when (seq so)]
      so)))

(defn- as-told-besides
  "How likely each outcome is of `what`, a modality that has no preferences, for each of `ends`: those that any tells of, and
  one for all others. Those that one of them does not tell of are as likely as each other for it."
  [what ends]
  (let [told (mapv #(get-in % [3 :besides what]) ends)
        t0 (nth told 0)]
    (if (every? #(or (identical? t0 %) (= t0 %)) told)
      (repeat (count told) nil)
      (let [values (distinct (mapcat keys told))]
        (for [likely told :let [each (/ (max 0.0 (- 1.0 (sum (vals likely)))) (double (inc (count (remove #(contains? likely %) values)))))]]
          (conj (mapv #(double (get likely % each)) values) each))))))

(defn- known-to
  "Who knows where some of what may come is, by the names of that place, nil if nobody does. What shows there who does not know it can not tell."
  [{:keys [situations]} [_ to]]
  (when-let [place (:place (nth @situations to))] (if (map? place) (set (keys place)) :all)))

(defn- finer
  "`groups` of ends, told apart by an outcome as `split` does with one of them, but no more than `apart` in all. If that is not
  enough for all of them those come first that are the likeliest, and what is left as it was is `:blurred`, as its meta tells."
  [groups split apart]
  (let [each (mapv split groups) free (- (long apart) (count groups)) blurred? (fn [group] (:blurred (meta group)))
        handed-on (fn [group parts] (if (blurred? group) (map #(with-meta % {:blurred true}) parts) parts))]
    (if (<= (- (long (reduce + 0 (map count each))) (count groups)) (max 0 free))
      (vec (mapcat handed-on groups each))
      (let [likely (fn [i] (sum (map #(nth % 2) (nth groups i))))
            [split-up] (reduce (fn [[split-up free] i] (let [more (dec (count (nth each i)))] (if (<= more (long free)) [(conj split-up i) (- (long free) more)] [split-up free])))
                               [#{} (max 0 free)] (sort-by (fn [i] [(- (double (likely i))) i]) (range (count groups))))]
        (vec (mapcat (fn [i group parts] (if (split-up i) (handed-on group parts) [(with-meta group {:blurred true})])) (range) groups each))))))

(defn- group-ends-by
  "Eager `vals` of `(group-by f ends)` with zero map allocation when all ends share the first key."
  [f ends]
  (let [n (count ends)]
    (cond
      (zero? n) []
      (== 1 n) [ends]
      :else
      (let [k0 (f (nth ends 0))
            same? (loop [i 1]
                    (if (== i n)
                      true
                      (if (= k0 (f (nth ends i)))
                        (recur (inc i))
                        false)))]
        (if same?
          [ends]
          (vec (vals (loop [i 0 m {}]
                       (if (== i n)
                         m
                         (let [e (nth ends i)
                               k (f e)]
                           (recur (inc i) (assoc m k (conj (get m k []) e)))))))))))))

(defn- several-at?
  "Whether elements of `group` do not all share the same `(nth e idx)`."
  [group ^long idx]
  (let [n (count group)]
    (if (<= n 1)
      false
      (let [v0 (nth (nth group 0) idx)]
        (loop [i 1]
          (if (== i n)
            false
            (if (= v0 (nth (nth group i) idx))
              (recur (inc i))
              true)))))))

(defn- told-apart
  "`ends` by what is sensed and then by the outcomes, one modality after the other, as `:groups`, and as `:told`
  how much each of these says of where they come from that those before did not, in nats. Unless it is asked what it
  `tells`, only what makes a difference later is told apart. If more may come than there is to tell apart, `:apart` of the
  budget, `:blurred` is how likely it is something that was not, and `:besides` how many nats that may tell at the most."
  [{:keys [modalities sensed budget] :as plan} ends tells?]
  (let [n-ends (count ends)
        nm (count modalities)
        apart (long (:apart budget))
        sensed-v @sensed
        besides-keys (loop [i 0 seen #{} ks []]
                       (if (== i n-ends)
                         ks
                         (let [bs (:besides (nth (nth ends i) 3))]
                           (if (empty? bs)
                             (recur (inc i) seen ks)
                             (let [[s' k'] (reduce-kv (fn [[s k] what _]
                                                        (if (contains? s what) [s k] [(conj s what) (conj k what)]))
                                                      [seen ks] bs)]
                               (recur (inc i) s' k'))))))]
    (if (<= n-ends 1)
      {:groups (if (zero? n-ends) [] [ends])
       :told (vec (repeat (+ 1 nm (count besides-keys)) 0.0))
       :blurred 0.0 :besides 0.0}
      (let [unsure (fn ^double [groups]
                     (if-not tells?
                       0.0
                       (let [ng (count groups)]
                         (cond (== 0 ng) 0.0
                               (== 1 ng) (doubt (nth groups 0))
                               :else (sum (mapv doubt groups))))))
            shown (group-ends-by (fn [e] (nth sensed-v (long (nth e 1)))) ends)
            before0 (unsure shown)
            told0 (if tells?
                    (let [at-first (group-ends-by (partial known-to plan) ends)]
                      [(max 0.0 (- (unsure at-first) before0))])
                    [0.0])
            step-split (fn [groups before told likely-fn]
                         (let [any-split? (loop [i 0 ng (count groups)]
                                            (if (== i ng)
                                              false
                                              (let [g (nth groups i)]
                                                (if (and (> (count g) 1) (or (several-at? g 1) (and tells? (several-at? g 0))))
                                                  true
                                                  (recur (inc i) ng)))))]
                           (if-not any-split?
                             [groups before (conj told 0.0)]
                             (let [groups' (finer groups
                                                  (fn [g]
                                                    (if (and (> (count g) 1) (or (several-at? g 1) (and tells? (several-at? g 0))))
                                                      (by-outcome g (likely-fn g))
                                                      [g]))
                                                  apart)
                                   after (unsure groups')]
                               [groups' after (conj told (max 0.0 (- (double before) after)))]))))
            [groups before told]
            (loop [m 0 groups shown before before0 told told0]
              (if (== m nm)
                [groups before told]
                (let [[g' b' t'] (step-split groups before told
                                             (fn [g] (mapv #(nth (:rows (nth % 3)) m) g)))]
                  (recur (inc m) g' b' t'))))
            [groups _ told]
            (if (empty? besides-keys)
              [groups before told]
              (loop [bi 0 nb (count besides-keys) groups groups before before told told]
                (if (== bi nb)
                  [groups before told]
                  (let [what (nth besides-keys bi)
                        [g' b' t'] (step-split groups before told #(as-told-besides what %))]
                    (recur (inc bi) nb g' b' t')))))
            final-groups (let [ng (count groups)]
                           (loop [i 0 out (transient [])]
                             (if (== i ng)
                               (persistent! out)
                               (let [g (nth groups i)
                                     to0 (nth (nth g 0) 1)]
                                 (if (goes-on? plan to0)
                                   (recur (inc i) (conj! out g))
                                   (recur (inc i) (reduce conj! out (group-ends-by #(nth % 1) g))))))))
            blurred (filterv (comp :blurred meta) groups)]
        {:groups final-groups
         :told told
         :blurred (if (empty? blurred)
                    0.0
                    (sum (mapv (fn [group] (sum (mapv #(nth % 2) group))) blurred)))
         :besides (if (empty? blurred) 0.0 (unsure blurred))}))))

(defn- as-belief
  "Situations by likelihood as a row, [[situation p] ..]. What differs only by
  rounding is the same."
  [group]
  (let [all (sum (map first group))]
    (vec (sort (for [[p to] group :let [p (but-for-rounding (/ (double p) all))] :when (pos? p)] [to p])))))

(defn- told-too
  "Adds a `belief`, [[situation p] ..], to those of which `in-common` tells.
  Stores per-situation parallel primitive arrays `[idxs qs len]` for fast native `in-common`."
  [{:keys [beliefs in] :as known} belief]
  (let [i (long (count beliefs))
        beliefs' (conj (or beliefs []) belief)
        in' (reduce (fn [in-m [n p]]
                      (let [p (double p)]
                        (if-let [entry (get in-m n)]
                          (let [^longs idxs (nth entry 0)
                                ^doubles qs (nth entry 1)
                                len (long (nth entry 2))
                                cap (alength idxs)]
                            (if (< len cap)
                              (do (aset idxs len i)
                                  (aset qs len p)
                                  (assoc in-m n [idxs qs (inc len)]))
                              (let [ncap (* 2 cap)
                                    idxs' (long-array ncap)
                                    qs' (double-array ncap)]
                                (dotimes [k len]
                                  (aset idxs' k (aget idxs k))
                                  (aset qs' k (aget qs k)))
                                (aset idxs' len i)
                                (aset qs' len p)
                                (assoc in-m n [idxs' qs' (inc len)]))))
                          (let [idxs (long-array 8)
                                qs (double-array 8)]
                            (aset idxs 0 i)
                            (aset qs 0 p)
                            (assoc in-m n [idxs qs 1])))))
                    (or in {}) belief)]
    (assoc known :beliefs beliefs' :in in')))

(defn- add-share-entries!
  "Accumulates `min(p, qs[j])` into `shares[idxs[j]]` for `j = 0..(len-1)`. Returns true if any positive delta was added."
  [^doubles shares ^longs idxs ^doubles qs ^long len ^double p]
  (native ^:hold-gc [^doubles shares ^longs idxs ^doubles qs ^long len ^double p]
    (loop [j 0 any false]
      (if (< j len)
        (let [q (aget qs j)
              d (if (< p q) p q)]
          (if (> d 0.0)
            (let [idx (aget idxs j)]
              (aset shares idx (+ (aget shares idx) d))
              (recur (inc j) true))
            (recur (inc j) any)))
        any))))

(defn- best-share-idx
  "Index of the first belief with maximum rounded share in `shares[0..nb)`, or `-1` if none positive."
  ^long [^doubles shares ^long nb]
  (native ^:hold-gc [^doubles shares ^long nb]
    (loop [i 0 best-i -1 best-r -1]
      (if (< i nb)
        (let [s (aget shares i)]
          (if (> s 0.0)
            (let [r (long (+ (* 1.0e12 s) 0.5))]
              (if (> r best-r)
                (recur (inc i) i r)
                (recur (inc i) best-i best-r)))
            (recur (inc i) best-i best-r)))
        best-i))))

(defn- in-common
  "Which one of those that are `known` (`told-too`) a belief has the most in common with, [share belief], the first of them if there are several, nil if there is
  none. The share is how much of both is the same, each situation by itself: as likely it makes no difference which of the two it is."
  [{:keys [beliefs in]} belief]
  (let [nb (long (count beliefs))]
    (when (pos? nb)
      (let [shares (double-array nb)
            m (count belief)
            any? (loop [k 0 hit? false]
                   (if (== k m)
                     hit?
                     (let [pair (nth belief k)
                           entry (get in (nth pair 0))]
                       (if entry
                         (let [h (add-share-entries! shares (nth entry 0) (nth entry 1) (long (nth entry 2)) (double (nth pair 1)))]
                           (recur (inc k) (or hit? h)))
                         (recur (inc k) hit?)))))]
        (when any?
          (let [best-i (best-share-idx shares nb)]
            (when (>= best-i 0)
              [(min 1.0 (but-for-rounding (aget shares best-i))) (nth beliefs best-i)])))))))

(defn- weighed
  "What comes of a signal for an agent that may be in several situations, nil
  if it can not be given in any that is known. Its `:ways` are [[p to cut?] ..], to a
  situation if all is told from there on, or else to a belief. The `slot` tells which signal it is, and if there are two
  for each the second ones are as if nobody noticed what it teaches, nil if that is the same. If some of these situations were
  not looked at, it is `:blind` with [p nats], how likely it is one of them and what is reckoned for that, though it may be anything."
  [{:keys [rows settled? iw certain budget signals] :as plan} belief slot tells?]
  (let [nsigs (count signals)
        slot (long slot)
        k (mod slot nsigs)
        second-one? (not= slot k)
        nb (count belief)
        answers (loop [i 0 acc (transient [])]
                  (if (== i nb)
                    (persistent! acc)
                    (let [pair (nth belief i)
                          n (nth pair 0)
                          p (double (nth pair 1))
                          m (stand-in plan n)
                          row (get rows m)]
                      (recur (inc i)
                             (conj! acc (if row
                                          [p (or (nth row slot nil) (nth row k)) m]
                                          [p (led-nowhere plan n k (if (= hidden n) hidden unseen)) n]))))))
        has-known-non-none? (loop [i 0]
                              (if (== i nb)
                                false
                                (if (none? plan (nth (nth answers i) 2))
                                  (recur (inc i))
                                  true)))
        any-answer? (if has-known-non-none?
                      (loop [i 0]
                        (if (== i nb)
                          false
                          (let [a (nth answers i)]
                            (if (and (not (none? plan (nth a 2))) (some? (nth a 1)))
                              true
                              (recur (inc i))))))
                      (loop [i 0]
                        (if (== i nb)
                          false
                          (if (some? (nth (nth answers i) 1))
                            true
                            (recur (inc i))))))]
    (when (and any-answer?
               (or (not second-one?)
                   (loop [i 0]
                     (if (== i nb)
                       false
                       (if (some? (nth (get rows (nth (nth answers i) 2)) slot nil))
                         true
                         (recur (inc i)))))))
      (let [answers (loop [i 0 acc (transient [])]
                      (if (== i nb)
                        (persistent! acc)
                        (let [[p a n :as entry] (nth answers i)]
                          (recur (inc i) (conj! acc (if a entry [p (led-nowhere plan n k nowhere) n]))))))
            ends (loop [i 0 ev (transient [])]
                   (if (== i nb)
                     (persistent! ev)
                     (let [[p a n] (nth answers i)
                           pd (double p)
                           es (ends-of plan n a)
                           ne (count es)
                           ev' (loop [j 0 acc ev]
                                 (if (== j ne)
                                   acc
                                   (let [end (nth es j)]
                                     (recur (inc j) (conj! acc (assoc end 2 (* pd (double (nth end 2)))))))))]
                       (recur (inc i) ev'))))
            {:keys [groups told blurred besides]} (told-apart plan ends tells?)
            groups (mapv grouped groups)
            sure? (all-told? groups certain)
            iw-d (double iw)
            told-sum (sum told)
            beam (long (:beam budget))
            ways (let [ng (count groups)]
                   (loop [i 0 wv (transient [])]
                     (if (== i ng)
                       (persistent! wv)
                       (let [group (nth groups i)
                             g0 (nth group 0)
                             gl (count group)]
                         (if (or (== 1 gl) (and sure? (settled? (nth g0 1))))
                           (let [to0 (nth g0 1)
                                 wv1 (conj! wv [(nth g0 0) (if (settled? to0) to0 [[to0 1.0]]) false])
                                 wv2 (loop [j 1 acc wv1]
                                       (if (== j gl)
                                         acc
                                         (let [gj (nth group j)]
                                           (recur (inc j) (conj! acc [(nth gj 0) (nth gj 1) true])))))]
                             (recur (inc i) wv2))
                           (let [lim (min beam gl)
                                 kept (subvec group 0 lim)
                                 wv1 (conj! wv [(sum (mapv #(nth % 0) kept)) (as-belief kept) false])
                                 wv2 (loop [j lim acc wv1]
                                       (if (== j gl)
                                         acc
                                         (let [gj (nth group j)]
                                           (recur (inc j) (conj! acc [(nth gj 0) (nth gj 1) true])))))]
                             (recur (inc i) wv2)))))))
            not-seen (loop [i 0 ns nil]
                       (if (== i nb)
                         ns
                         (let [entry (nth answers i)
                               n (nth entry 2)]
                           (if (and (goes-on? plan n) (not (contains? rows (stand-in plan n))))
                             (recur (inc i) (conj (or ns []) entry))
                             (recur (inc i) ns)))))
            mean-of (fn ^double [f]
                      (if (== 1 nb)
                        (let [[p a] (nth answers 0)]
                          (* (double p) (double (or (f a) 0.0))))
                        (sum (mapv (fn [[p a]] (* (double p) (double (or (f a) 0.0)))) answers))))
            leaving (loop [i 0 lv (transient [])]
                      (if (== i nb)
                        (sum (persistent! lv))
                        (let [[p a n] (nth answers i)]
                          (if-let [times (before plan n k)]
                            (recur (inc i) (conj! lv (* (double p) (nats (:leaving a) times))))
                            (recur (inc i) lv)))))]
        {:blind (when not-seen
                  [(sum (mapv #(nth % 0) not-seen))
                   (+ (sum (mapv (fn [[p a]] (* (double p) (double (:cost a)))) not-seen))
                      (* iw-d (max 0.0 (- (doubt-of belief) told-sum))))])
         :ends ends :told told
         :untold (+ (mean-of :untold) (double blurred))
         :taught (mean-of :taught)
         :spare (+ (mean-of spare) (* iw-d (double besides)))
         :blurred blurred
         :leaving leaving
         :cost (- (mean-of :cost) (* iw-d told-sum))
         :ways ways}))))

;; ---- sweeping ----

(defn- in-table
  "An answer by where that `lands` in the table: its `:ways` are [p to seen known closed? unlike?], by which node
  that goes on, and by which one how much of it is not looked at, which is all if none is `known`. With `closed?` it leads to a belief
  that was not opened, by one of its parts. That is `:lost` at once if it
  is not known what arriving costs, or if it is `untold`. Nobody knows of which way that is a
  part, so each of them may be `known` but for that, and no further than all that is told. With `unlike?` it leads to a belief
  that was not opened and goes by another one, and this is what they do not have in common."
  ([lands answer] (in-table lands answer true))
  ([lands {:keys [ways untold doubt]} need-doubt?]
   (let [untold (double (or untold 0.0))]
     (if (and (== 1 (count ways)) (not (vector? (nth (nth ways 0) 1))))
       (let [res (lands (nth ways 0))
             w0 (nth res 0)
             k (double (nth w0 3))
             lost-w (if (zero? k) (double (nth w0 0)) 0.0)
             told (max 0.0 (- k untold))]
         {:lost (+ lost-w untold)
          :doubt (or doubt 0.0) :closed 0.0
          :ways (if (< told k) [(assoc w0 3 (min told k))] res)})
       (let [closed-v (volatile! 0.0)
             raw-ways (persistent!
                        (reduce (fn [acc w]
                                  (let [res (lands w)]
                                    (when (and need-doubt? (vector? (nth w 1)) (:closed? (meta res)))
                                      (vreset! closed-v (+ (double @closed-v) (* (double (nth w 0)) (double (doubt-of (nth w 1)))))))
                                    (if (== 1 (count res))
                                      (conj! acc (nth res 0))
                                      (reduce conj! acc res))))
                                (transient []) ways))
             ways (if (> (count raw-ways) 8)
                    (let [[order acc]
                          (reduce (fn [[order m] [p to seen kn cl un]]
                                    (let [k [to seen (boolean cl) (boolean un)]]
                                      (if-let [[p0 k0] (get m k)]
                                        [order (assoc m k [(+ (double p0) (double p)) (+ (double k0) (double kn))])]
                                        [(conj order k) (assoc m k [(double p) (double kn)])])))
                                  [[] {}] raw-ways)]
                      (mapv (fn [k] (let [[to seen cl un] k [p kn] (get acc k)] [p to seen kn cl un])) order))
                    raw-ways)
             n-w (count ways)
             [known lost-w] (loop [i 0 kn-s 0.0 ls-s 0.0]
                              (if (= i n-w)
                                [kn-s ls-s]
                                (let [w (nth ways i)
                                      k (double (nth w 3))]
                                  (recur (inc i) (+ kn-s k) (if (zero? k) (+ ls-s (double (nth w 0))) ls-s)))))
             told (max 0.0 (- (double known) untold))]
         {:lost (+ (double lost-w) untold)
          :doubt (or doubt 0.0) :closed @closed-v
          :ways (if (< told (double known)) (mapv (fn [way] (update way 3 #(min told (double %)))) ways) ways)})))))

(defn- better
  "How much less an answer may cost than it does if what is `:blind` in it comes to no more than the `finest`."
  ^double [{[p nats] :blind} finest]
  (if p (max 0.0 (- (double nats) (* (double p) (double finest)))) 0.0))

(defn- laid-out
  "All rows and beliefs as arrays: what every signal costs there, `:cost`, how likely it
  leads where, `:p` and `:to`, and `:from` where on these tell of it. What was not opened
  is `unseen`, and a belief is what it consists of. What was not looked at goes by the
  same ways: how much of a signal is `:lost` at once, and how much of each way is `:known`
  and to where, `:seen`, as those that are cut lead to `unseen` there. Where an answer
  itself leads to what was not looked at it is not even known what arriving costs, so that
  is lost at once. What it cost to come to the end counts for each step after it. If something may teach
  more than what counts, `:at-least` is what signals cost if it does, and `:to-tell` what there may be to know at the most in beliefs
  that were not opened, `:closed` telling which ways lead to those. `:now` are the answers to what may
  be given now, by the same nodes, `:answers` are all as they were before, and `:at` tells which node a row or a belief is."
  [{:keys [signals slots prices discounts rows beliefs near now histories exact? iw] {:keys [gamma]} :opts :as plan}]
  (let [near (when near (memoize near))
        need-doubt? (pos? (double iw))
        hists @histories
        nodes (let [targets (fn [ans]
                              (when ans
                                (mapcat (fn [[_ to]]
                                          (cond (or (= hidden to) (= unseen to)) nil
                                                (vector? to) (if (contains? beliefs to) [to]
                                                                 (if-let [[_ other] (when near (near to))] [other]
                                                                         (for [[n _] to :let [[a] (nth hists n)] :when (not= over a)] (stand-in plan n))))
                                                :else (let [[a] (nth hists to)] (when (not= over a) [(stand-in plan to)]))))
                                        (:ways ans))))
                    reach (loop [front (into #{nowhere unseen} (mapcat targets) now) seen #{over}]
                            (let [fresh (remove seen front)]
                              (if (empty? fresh) seen
                                  (let [seen (into seen fresh)]
                                    (recur (into #{} (mapcat (fn [node]
                                                               (mapcat targets (cond (vector? node) (beliefs node) (= unseen node) (rows nowhere) :else (rows node)))))
                                                 fresh) seen)))))]
                (vec (concat [nowhere unseen over]
                             (sort (filter #(and (not (vector? %)) (not (#{nowhere unseen over} %)) (contains? rows %)) reach))
                             (filter #(contains? reach %) (keys beliefs)))))
        at (zipmap nodes (range)) nsigs (count signals)
        lands (fn lands [[p to cut?]]
                (cond (= hidden to) [[p nowhere unseen 0.0 false false]]
                      (= unseen to) [[p unseen unseen 0.0 false false]]
                      (vector? to) (if-let [i (at to)]
                                     [[p i i p false false]]
                                     (if-let [[share other] (when near (near to))]
                                       (let [i (at other) share (double share) rest (- 1.0 share) p (double p)]
                                         (cond-> [[(* p share) i i (* p share) false false]] (pos? rest) (conj [(* p rest) i unseen (* p rest) false true])))
                                       (with-meta (mapv #(assoc % 4 true) (mapcat (fn [[n q]] (lands [(* (double p) (double q)) n true])) to)) {:closed? true})))
                      :else (let [[as-it-is cost] (nth hists to)]
                              (if (= over as-it-is)
                                [[(* (double p) (double cost)) over over p false false]]
                                (let [i (at (stand-in plan to))] [[p i (if cut? unseen i) p false false]])))))
        nnodes (count nodes) nans (* nnodes (long slots))
        ways-v (volatile! (transient [])) blinds-v (volatile! (transient []))
        spare-arr (double-array nans) counts (double-array nans) cost-arr (double-array nans)
        lost-arr (double-array nans) from-arr (long-array (inc nans))
        to-tell-arr (when need-doubt? (double-array nans))
        any-to-tell (volatile! false) any-spare (volatile! false) total-ways (volatile! 0)]
    (loop [ni 0 idx 0]
      (when (< ni nnodes)
        (let [node (nth nodes ni) is-over? (= over node) is-bel? (vector? node)
              node-row (cond is-over? nil is-bel? (beliefs node) (= unseen node) (rows nowhere) :else (rows node))]
          (dotimes [slot slots]
            (let [j (+ idx slot) sig (mod slot nsigs) cnt (double (if is-over? gamma (nth discounts sig)))
                  ans (when-not is-over? (nth node-row slot nil))
                  [c sp ls ws]
                  (cond is-over? [1.0 0.0 0.0 [[1.0 over over 1.0 false false]]]
                        ans (let [t (in-table lands ans need-doubt?) sp (double (spare ans))]
                              (when (pos? sp) (vreset! any-spare true))
                              (when-let [b (:blind ans)] (vswap! blinds-v conj! [j b]))
                              (when need-doubt?
                                (let [tt (* (double iw) cnt (+ (double (or (:doubt t) 0.0)) (double (or (:closed t) 0.0))))]
                                  (when (pos? tt) (vreset! any-to-tell true)) (aset ^doubles to-tell-arr j tt)))
                              [(+ (double (nth prices sig)) (double (:cost ans))) sp (double (:lost t)) (:ways t)])
                        :else [Double/POSITIVE_INFINITY 0.0 0.0 []])]
              (vswap! ways-v conj! ws) (aset counts j cnt) (aset cost-arr j (double c)) (aset spare-arr j (double sp)) (aset lost-arr j (double ls))
              (let [nw (count ws) prev @total-ways] (aset from-arr j prev) (vreset! total-ways (+ prev nw)))))
          (recur (inc ni) (+ idx (long slots))))))
    (aset from-arr nans @total-ways)
    (let [ways-vec (persistent! @ways-v)
          nw (long @total-ways) p-arr (double-array nw) to-arr (long-array nw) known-arr (double-array nw)
          seen-arr (long-array nw) closed-arr (boolean-array nw) unlike-arr (boolean-array nw)]
      (loop [j 0 w 0]
        (when (< j nans)
          (let [ws (nth ways-vec j) c (count ws)
                w' (loop [k 0 w w]
                     (if (= k c) w
                         (let [way (nth ws k)]
                           (aset p-arr w (double (nth way 0))) (aset to-arr w (long (nth way 1)))
                           (aset seen-arr w (long (nth way 2))) (aset known-arr w (double (nth way 3)))
                           (aset closed-arr w (boolean (nth way 4))) (aset unlike-arr w (boolean (nth way 5 false)))
                           (recur (inc k) (inc w)))))]
            (recur (inc j) w'))))
      (let [at-least (when-not (or exact? (and (not @any-spare) (every? (comp zero? spare) (remove nil? now))))
                       (let [al (double-array nans)] (dotimes [j nans] (aset al j (- (aget cost-arr j) (aget spare-arr j)))) al))]
        {:nodes nnodes :at at :signals slots :counts counts :from from-arr
         :cost cost-arr :p p-arr :to to-arr :lost lost-arr :known known-arr :seen seen-arr
         :at-least at-least :to-tell (when @any-to-tell to-tell-arr) :closed closed-arr
         :blinds (persistent! @blinds-v) :now (mapv #(when % (in-table lands % need-doubt?)) now) :unlike unlike-arr}))))

(defn- in-the-end
  "What it comes to to stay for ever where nothing was looked at, if it comes to anything."
  ^double [{:keys [signals ^doubles cost ^doubles counts]}]
  (let [each (for [k (range signals) :let [j (+ (* unseen (long signals)) (long k))]] [(aget cost j) (aget counts j)])]
    (if (every? (fn [[_ d]] (< (double d) 1.0)) each)
      (double (reduce min (map (fn [[cost d]] (/ (double cost) (- 1.0 (double d)))) each)))
      0.0)))

(defn- sweep
  "Works out `values`, what there is at each node by what there is where its ways lead:
  the least that one of its signals comes to, which is what it costs, and what follows by
  how much that counts. So it does with `left`, how much of that was not looked at, the
  most of any signal, but not more than all. That is done until neither changes by more
  than `enough`, but no more than `sweeps` times. Which signal came to the least is put in
  `best`, that has a row for each sweep, and if there are fewer the last one is for all that
  are left. All three are changed in place. Tells how often it was done."
  ^long [{:keys [nodes signals values-only? ^doubles counts ^longs from ^doubles cost ^doubles p ^longs to ^doubles lost ^doubles known ^longs seen]}
         sweeps enough ^doubles values ^doubles left ^longs best]
  (let [nodes (long nodes) signals (long signals) unseen (long unseen) sweeps (long sweeps) enough (double enough)
        last-row (dec (quot (alength best) nodes))]
    (if values-only?
      (native [^long nodes ^long signals ^long sweeps ^double enough ^long last-row ^doubles counts ^longs from
               ^doubles cost ^doubles p ^longs to ^doubles values ^longs best]
        (let [values' (double-array nodes)
              from-c (aclone from)
              to-c (aclone to)]
          (loop [h 0 changed 1.0e300]
            (if (or (<= changed enough) (== h sweeps))
              h
              (let [row (* nodes (if (< h last-row) h last-row))]
                (loop [i 0 j 0 way (aget from-c 0)]
                  (when (< i nodes)
                    (let [end-i (+ j signals)
                          next-w (loop [k 0 jj j w0 way least 1.0e300 chosen 0]
                                   (if (< k signals)
                                     (let [w1 (aget from-c (inc jj))
                                           c0 (aget cost jj)]
                                       (if (== w0 w1)
                                         (let [better? (< c0 least)]
                                           (recur (inc k) (inc jj) w1 (if better? c0 least) (if better? k chosen)))
                                         (let [sv (if (== (inc w0) w1)
                                                    (* (aget p w0) (aget values (aget to-c w0)))
                                                    (loop [w w0 s 0.0]
                                                      (if (< w w1)
                                                        (recur (inc w) (+ s (* (aget p w) (aget values (aget to-c w)))))
                                                        s)))
                                               comes-to (+ c0 (* (aget counts jj) sv))
                                               better? (< comes-to least)]
                                           (recur (inc k) (inc jj) w1 (if better? comes-to least) (if better? k chosen)))))
                                     (do (aset values' i least)
                                         (aset best (+ row i) chosen)
                                         w0)))]
                      (recur (inc i) end-i next-w))))
                (let [chg (loop [i 0 mx 0.0]
                            (if (< i nodes)
                              (let [xv (aget values' i)
                                    dv (- xv (aget values i))
                                    dv (if (< dv 0.0) (- dv) dv)]
                                (aset values i xv)
                                (recur (inc i) (if (> dv mx) dv mx)))
                              mx))]
                  (recur (inc h) chg)))))))
      (native [^long nodes ^long signals ^long unseen ^long sweeps ^double enough ^long last-row ^doubles counts ^longs from
               ^doubles cost ^doubles p ^longs to ^doubles lost ^doubles known ^longs seen ^doubles values ^doubles left ^longs best]
        (let [values' (double-array nodes)
              left' (double-array nodes)
              from-c (aclone from)
              to-c (aclone to)
              seen-c (aclone seen)
              acc (double-array 2)]
          (loop [h 0 changed 1.0e300]
            (if (or (<= changed enough) (== h sweeps))
              h
              (let [row (* nodes (if (< h last-row) h last-row))]
                (loop [i 0 j 0 way (aget from-c 0)]
                  (when (< i nodes)
                    (let [end-i (+ j signals)
                          next-w (loop [k 0 jj j w0 way least 1.0e300 most 0.0 chosen 0]
                                   (if (< k signals)
                                     (let [w1 (aget from-c (inc jj))
                                           cnt (aget counts jj)
                                           c0 (aget cost jj)
                                           l0 (aget lost jj)]
                                       (if (== w0 w1)
                                         (let [better? (< c0 least)
                                               m (if (< l0 1.0) l0 1.0)]
                                           (recur (inc k) (inc jj) w1 (if better? c0 least) (if (> m most) m most) (if better? k chosen)))
                                         (do
                                           (if (== (inc w0) w1)
                                             (do
                                               (aset acc 0 (* (aget p w0) (aget values (aget to-c w0))))
                                               (aset acc 1 (* (aget known w0) (aget left (aget seen-c w0)))))
                                             (loop [w w0 sv 0.0 sl 0.0]
                                               (if (< w w1)
                                                 (recur (inc w)
                                                        (+ sv (* (aget p w) (aget values (aget to-c w))))
                                                        (+ sl (* (aget known w) (aget left (aget seen-c w)))))
                                                 (do (aset acc 0 sv) (aset acc 1 sl)))))
                                           (let [comes-to (+ c0 (* cnt (aget acc 0)))
                                                 missed (+ l0 (* cnt (aget acc 1)))
                                                 missed (if (< missed 1.0) missed 1.0)
                                                 better? (< comes-to least)]
                                             (recur (inc k) (inc jj) w1
                                                    (if better? comes-to least)
                                                    (if (> missed most) missed most)
                                                    (if better? k chosen))))))
                                     (do (aset values' i least)
                                         (aset left' i most)
                                         (aset best (+ row i) chosen)
                                         w0)))]
                      (recur (inc i) end-i next-w))))
                (aset left' unseen 1.0)
                (let [chg (loop [i 0 mx 0.0]
                            (if (< i nodes)
                              (let [xv (aget values' i) dv (- xv (aget values i)) dv (if (< dv 0.0) (- dv) dv)
                                    xl (aget left' i) dl (- xl (aget left i)) dl (if (< dl 0.0) (- dl) dl)
                                    d (if (> dv dl) dv dl)]
                                (aset values i xv)
                                (aset left i xl)
                                (recur (inc i) (if (> d mx) d mx)))
                              mx))]
                  (recur (inc h) chg))))))))))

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
      (let [there' (double-array nodes)
            from-c (aclone from)
            seen-c (aclone seen)
            best-c (aclone best)]
        (loop [h 0 changed 1.0e300]
          (if (or (== h sweeps) (and (>= h rows) (<= changed enough)))
            h
            (let [row (* nodes (if (< h rows) h (dec rows)))]
              (dotimes [i nodes]
                (let [j (+ (* i signals) (aget best-c (+ row i)))
                      w0 (aget from-c j)
                      w1 (aget from-c (inc j))
                      sl (loop [w w0 s 0.0]
                           (if (< w w1)
                             (recur (inc w) (+ s (* (aget known w) (aget there (aget seen-c w)))))
                             s))
                      missed (+ (aget lost j) (* (aget counts j) sl))]
                  (aset there' i (if (< missed 1.0) missed 1.0))))
              (aset there' unseen 1.0)
              (let [chg (loop [i 0 mx 0.0]
                          (if (< i nodes)
                            (let [x (aget there' i)
                                  d (- x (aget there i))
                                  d (if (< d 0.0) (- d) d)]
                              (aset there i x)
                              (recur (inc i) (if (> d mx) d mx)))
                            mx))]
                (recur (inc h) chg)))))))))

(defn- swept
  "What is still to come at each node, once the first step is done, `:values`, and how much
  of it was not looked at, whatever is done, `:left`. Both discounted. If it is asked for ever
  it goes on until all sweeps to come would change less than the `:tolerance`. If it does
  not come to that, what comes `:after` the last sweep was not looked at."
  [{:keys [nodes] :as laid} {:keys [budget discounts] {:keys [gamma]} :opts}]
  (let [steps (some-> (:steps budget) long dec)
        sweeps (long (or steps (:sweeps defaults))) rows (max 1 (long (or steps 1)))
        slowest (double (reduce max discounts)) enough (if steps 0.0 (* (double (:tolerance defaults)) (- 1.0 slowest)))
        values (double-array nodes (if steps 0.0 (in-the-end laid))) left (double-array nodes) best (long-array (* (long nodes) rows))
        _ (when-not (or steps (= 1.0 (double gamma))) (aset values over (/ 1.0 (- 1.0 (double gamma)))))
        done (sweep laid sweeps enough values left best)
        after (double (if (or steps (< done sweeps)) 0.0 (Math/pow slowest sweeps)))]
    (when (pos? after)
      (dotimes [i (long nodes)]
        (let [v (+ after (aget left i))]
          (aset left i (if (< v 1.0) v 1.0)))))
    {:values values :left left :after after
     :best best :rows (min done rows) :sweeps sweeps :enough enough :done done}))

(defn- along
  "How much of what is `lost` there is at each node if what is best is done from there on."
  ^doubles [{:keys [nodes] :as laid} {:keys [after] :as swept} lost known seen]
  (let [there (double-array nodes)
        after (double after)]
    (sweep-along laid lost known seen swept there)
    (when (pos? after)
      (dotimes [i (long nodes)]
        (let [v (+ after (aget there i))]
          (aset there i (if (< v 1.0) v 1.0)))))
    there))

(defn- led
  "What is `there` where `ways` lead, [[p to seen known] ..], by which node and how much of each that goes."
  ^double [^doubles there ways node share]
  (sum (map (fn [way] (* (double (nth way share)) (aget there (long (nth way node))))) ways)))

;; ---- how much to look at ----

(defn- finest
  "What a step can cost at the least, but for its price: what comes of it is what is preferred
  the most, and it teaches as much as what nothing is known of. There is the most to learn from that,
  so if something that was met teaches more nobody knows how much there can be, and it is nil. Chance may
  leave open which situation each step there leads to, and the next one may tell that, which is no more than a belief can be unsure of. What
  the agent is unsure of before it comes there is not in this, as each belief has that by itself."
  [{:keys [bases modalities rw iw budget] {:keys [by]} :opts}]
  (let [to-tell (if (= :sweep by) 0.0 (* (double iw) (Math/log (double (:beam budget)))))
        most (fn [answers] (reduce max 0.0 (map #(nats (:lessons %) 0) answers))) met (most (remove nil? (mapcat val (dissoc bases nowhere)))) unknown (most (bases nowhere))]
    (when (<= (double met) (double unknown))
      (- (* (double rw) (sum (map (fn [{:keys [weight surprise]}] (* (double weight) (double (reduce min surprise)))) modalities))) (double unknown) to-tell))))

(defn- by-others? "Whether some belief that was not opened goes by another one." [{:keys [unlike now]}]
  (boolean (or (some true? unlike) (some #(nth % 5 nil) (mapcat :ways now)))))

(defn- hopeful
  "`laid` as it is if all that was not looked at were as good as anything can be, for ever, and all taught and told as much as it may."
  [{:keys [signals ^longs from at-least to-tell blinds] :as laid} {:keys [prices]} finest]
  (let [begin (* unseen (long signals)) cost (aclone ^doubles (or at-least (:cost laid))) to (aclone ^longs (:to laid))]
    (when to-tell (dotimes [j (alength ^doubles to-tell)] (aset ^doubles cost j (- (aget ^doubles cost j) (aget ^doubles to-tell j)))))
    (doseq [[j blind] blinds] (aset ^doubles cost (long j) (- (aget ^doubles cost (long j)) (better {:blind blind} finest))))
    (dotimes [k (count prices)] (aset ^doubles cost (+ begin k) (+ (double finest) (double (nth prices k)))))
    (doseq [way (range (aget from begin) (aget from (+ begin (long signals))))] (aset ^longs to (long way) (long unseen)))
    (assoc laid :cost cost :to to :values-only? true)))

(defn- slots-of "Which of the answers `now` are those to the signal `k`, one, or two if there are two ways to count it." [{:keys [signals now]} k]
  (filter #(nth now %) (range k (count now) (count signals))))

(defn- from-now
  "What one of the answers `now`, by its `slot`, comes to with what follows by `values`, but for the price. With `hoped?`
  it teaches as much as it may."
  ^double [{:keys [now]} laid values discount hoped? slot]
  (let [{:keys [cost] :as answer} (nth now slot)]
    (+ (- (double cost) (if hoped? (spare answer) 0.0)) (* (double discount) (led values (:ways (nth (:now laid) slot)) 1 0)))))

(defn- at-best
  "What each signal that can be given comes to at the least if all that was not looked at were as good as anything can be, by the
  `finest`, and how much of that would lead there, [[k comes-to share] ..]."
  [laid {:keys [signals at-first iw now] :as plan} finest]
  ;; At best the agent will know at once where it is in a belief that was not opened, whichever other one that goes by
  (let [laid (if (by-others? laid) (laid-out (assoc plan :near nil)) laid) {:keys [nodes p to-tell] slots :signals :as hopeful} (hopeful laid plan finest) swept (swept hopeful plan)
        ;; a belief that was not opened was not looked at either, if there is something to know in it
        tells? (pos? (double iw)) to (if (and tells? to-tell) (long-array (map (fn [to closed?] (if closed? unseen to)) (:to hopeful) (:closed laid))) (:to hopeful))
        there (along hopeful swept (double-array (* (long nodes) (long slots))) p to)
        still (fn [slot] (let [{:keys [closed ways]} (nth (:now laid) slot)] (if (and tells? (pos? (double closed))) [closed (mapv (fn [[_ _ _ _ closed? :as way]] (if closed? (assoc way 1 unseen) way)) ways)] [0.0 ways])))]
    (vec (for [k (range (count signals)) :let [[price discount] (nth at-first k) each (slots-of plan k)] :when (seq each)]
           (into [k] (first (sort (for [slot each :let [[closed ways] (still slot)]]
                                    [(- (+ (double price) (from-now plan laid (:values swept) discount true slot)) (* (double iw) (double discount) (double closed)) (better (nth now slot) finest)) (* (double discount) (led there ways 1 0))]))))))))

(defn- strays?
  "Whether more than the `:settled` share of the best way, by a signal that is given now by its `slot`, goes by a belief that was not opened
  or what it does not have in common with another one. It is followed for as long as that may still be."
  [{:keys [nodes signals now ^doubles counts ^longs from ^doubles p ^longs to closed unlike] :as laid} {:keys [^longs best rows]} {{:keys [steps]} :budget} discount slot]
  (when (or (by-others? laid) (some true? closed) (some #(nth % 4 nil) (mapcat :ways now)))
    (let [nodes (long nodes) signals (long signals) most (double (:settled defaults))
          onward (fn [node w left]
                   (let [j (+ (* (long node) signals) (aget best (+ (long node) (* nodes (dec (min (long rows) (long (or left 1))))))))]
                     (for [way (range (aget from j) (aget from (inc j)))]
                       [(* (double w) (aget counts j) (aget p (long way)))
                        (aget to (long way))
                        (or (aget ^booleans unlike (long way)) (aget ^booleans closed (long way)))])))]
      (loop [ways (for [[p to _ _ closed? unlike?] (:ways (nth now slot))] [(* (double discount) (double p)) to (or unlike? closed?)]) strayed 0.0 left (some-> steps long dec) n 0]
        (let [{off true on false} (group-by (comp boolean peek) ways) strayed (+ strayed (sum (map first off))) there (added (map (fn [[w to]] [to w]) on))]
          (cond (> strayed most) true
                (or (<= (+ strayed (sum (vals there))) most) (= 0 left) (= n (:sweeps defaults))) false
                :else (recur (mapcat (fn [[node w]] (onward node w left)) there) strayed (some-> left long dec) (inc n))))))))

(defn- settled?
  "Whether to look at more would change nothing. If all that was not looked at were as good as
  anything can be, no way that leads there would be better than the best one is, `as-it-is`. Or the best way would hardly lead there, and gain
  no more by that than the best signal is better than the worst. As long as all
  signals are as good as each other nothing is settled, nor as long as too much of the best way there is goes by beliefs that are not what others are."
  [laid as-it-is {:keys [at-first] :as plan}]
  (when-let [finest (finest plan)]
    (let [given (at-best laid plan finest) [best share] (first (sort (map (comp vec rest) given)))
          comes-to (for [[k] given slot (slots-of plan k) :let [[price discount] (nth at-first k)]] [(+ (double price) (from-now plan laid (:values @as-it-is) discount false slot)) k slot discount])
          each (map (fn [[_ all]] (reduce min (map first all))) (group-by second comes-to)) [least _ slot discount] (first (sort-by first comes-to))]
      (and (not (strays? laid @as-it-is plan discount slot))
           (or (and (nil? (:at-least laid)) (every? (fn [[_ hoped share]] (or (zero? (double share)) (<= (double least) (double hoped)))) given))
               (and (<= (double share) (double (:settled defaults)))
                    (<= (- (double least) (double best)) (- (double (reduce max each)) (double least)))))))))
;; ---- scoring ----

(defn- mixture [weighted] (apply mapv + (for [[p row] weighted] (mapv #(* (double p) (double %)) row))))

(defn- first-step
  "The expected free energy of taking a signal now, in the terms of `efe-math`, by the answer that is best. If that is as if nobody
  `noticed?` what it teaches it does not teach anything that counts."
  [{:keys [modalities opts situations believed] :as plan} signal k noticed? belief {:keys [ends told leaving]}]
  (let [ends-of (group-by first ends)
        shares (mapv second belief)
        ;; what is left to learn of an outcome where nobody counts that is not known
        teaches (fn [f] (sum (for [[n _ p came] ends :let [times (when noticed? (before plan n k))] :when times] (* (double p) (nats (f came) times)))))
        each (map-indexed
              (fn [m {:keys [id weight wanted scores]}]
                (let [rows (vec (for [[n p] belief] (mixture (for [[_ _ q came] (ends-of n)] [(/ (double q) (double p)) (nth (:rows came) m)]))))
                      q (mixture (map vector shares rows))
                      weigh (fn [x] (* (double weight) (double x)))
                      utility (preference/expected-utility q scores)]
                  {:weight weight :q-o q :rows rows
                   :expected-utility (weigh utility) :pragmatic (weigh (- utility))
                   :risk (weigh (fe/divergence q wanted)) :ambiguity (weigh (sum (map #(* (double %1) (fe/entropy %2)) shares rows)))
                   :entropy (weigh (fe/entropy q)) :info-gain (nth told (inc (long m)))
                   :parameter-novelty (teaches #(get (:teaches %) id))}))
              modalities)
        of (fn [k] (sum (map k each)))
        by-id (fn [k] (in-shape modalities (map k each)))
        next-belief (vec (for [[p to] (grouped (map (fn [[from to p]] [from (if (goes-on? plan to) (itself plan to) to) p]) ends))] (assoc (nth @situations to) :weight p)))]
    (-> (efe-math/assemble-step
         {:action signal :b believed :b-next next-belief :rows (by-id :rows) :q-o (by-id :q-o)
          :pv {:exp-util (of :expected-utility) :pragmatic (of :pragmatic) :risk (of :risk) :ambiguity (of :ambiguity) :entropy-q (of :entropy)}
          :info (sum told) :pn-raw (teaches :lessons) :tn-raw (if noticed? leaving 0.0)
          :modality-terms (when-not (= ::only (:id (first modalities))) (by-id #(dissoc % :rows)))
          ;; a fallback only if nothing at all is known
          :observations (if (= [nowhere] (map first belief)) 0 1)
          :opts (efe-math/root-options opts signal)})
        (assoc-in [:terms :recognition-gain] (first told)))))

(defn- candidate
  "A signal that is given now, scored with what comes after it, `later`, in the shape of
  `efe/rollout`. How much of that is not looked at whatever is done, is `:left-out`, and along the way that is
  best `:left-along`. It may teach `:uncounted` nats more than what counts."
  [{:keys [evaluated]} signal {:keys [terms method fallback?] :as step} {:keys [later] :as known}]
  (let [efe (+ (double (:total-efe terms)) (double later))]
    (merge {:action signal :efe efe :score (- efe) :terms terms
            :step-terms [(select-keys terms [:expected-utility :pragmatic-cost :risk :ambiguity :info-gain :recognition-gain
                                             :parameter-novelty :outcome-novelty :transition-novelty
                                             :outcome-novelty-weight :transition-novelty-weight :cost :efe :total-efe
                                             :expected-duration :duration-discount :duration-cost])]
            :continuation [signal] :method method :fallback? fallback? :step-methods [method]
            :rollout-depth 1 :evaluated-steps evaluated
            :trace [(select-keys step [:action :terms :state-belief :next-state-belief :outcome-dist :duration :duration-discount])]}
           (select-keys known [:left-out :left-along :uncounted]))))

(defn- selection
  "The best of `candidates`, [[signal candidate] ..], the first of them if several
  are as good but for rounding, and how sure that is."
  [candidates temperature]
  (let [efes (mapv (comp :efe second) candidates)
        [least following] (sort efes)
        [chosen] (first (filter (fn [[_ {:keys [efe]}]] (<= (double efe) (+ (double least) 1.0e-9))) candidates))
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
  `:then`, and that is how `:sure` it is to be there. By which reading of what was sensed it is there makes no difference to that."
  [plan {:keys [ends ways]} n]
  (let [as (memoize (partial whatever plan)) alike? (fn [a b] (= (as a) (as b))) mine (filter #(alike? n (first %)) ends)
        leads (group-by (comp as second) (grouped mine)) [p [[_ to]]] (apply max-key first (for [ways (vals leads)] [(sum (map first ways)) ways]))
        [_ _ _ came rules] (first (filter #(= to (second %)) mine))
        [_ sure then] (apply max-key first (for [[p there cut?] ways :let [q (if (vector? there) (sum (keep (fn [[m q]] (when (alike? m to) q)) there)) (if (= there to) 1.0 0.0))] :when (pos? (double q))]
                                             [(* (double p) (double q)) (if cut? 0.0 q) there]))]
    {:to to :p (/ (double p) (sum (map #(nth % 2) mine))) :came came :rules rules :then then :sure sure}))

(defn- wanted?
  "Whether what is preferred the most comes of arriving, more likely than not, by all modalities that prefer something."
  [{:keys [modalities]} {:keys [rows]}]
  (let [likely (for [[{:keys [weight wanted]} row] (map vector modalities rows) :let [most (reduce max wanted)] :when (and (pos? (double weight)) (not-every? #(= most %) wanted))]
                 (sum (map (fn [preferred p] (if (= most preferred) p 0.0)) wanted row)))]
    (and (seq likely) (every? #(< 0.5 (double %)) likely))))

(defn- told-by "What a situation tells to who asks by a `name` of the place whether a guard holds (`place/holds?`)." [{:keys [place overlay] :as situation} name]
  (let [shown (shown situation)] {:at name :shows shown :agent shown :there (into (or (:places overlay) {}) (map #(vector % shown)) (names-of place))}))

(defn- both "What two guards ask for together." [a b] (if (set? a) (set/intersection a b) (merge-with both a b)))

(defn- asks
  "What a step asks for: the guard of the link that it goes by, and those of the rules that tell what it changes. nil if there is none.
  If the place goes by several names there is a link by each. Which places they ask for is told by those names, and this is the one that all mean."
  [links {:keys [place] :as here} signal {to :place} rules]
  (let [several? (map? place) names (names-of place)
        by (fn [name]
             (let [to (if several? (some->> (get to (first name)) (vector (first name))) to) now (told-by here name)
                   by? (fn [link] (and (= [signal to] [(:signal link) (:to link)]) (not (false? (place/holds? (:guard link) now)))))]
               (when (and to (not= name to)) (first (filter by? (links name))))))
        asked (reduce both nil (concat (keep (comp :guard by) names) (map second rules)))]
    (not-empty (cond-> asked (and (next names) (:at asked)) (assoc :at #{place})))))

(defn- held-back
  "What a signal may want for to lead on: the guard of the likeliest link that it has there, unless one is known to hold, by each name of the place."
  [links {:keys [place] :as here} signal]
  (reduce both nil (for [name (names-of place)
                         :let [now (told-by here name) guards (for [link (links name) :when (and (= signal (:signal link)) (not= name (:to link)))] (:guard link))]
                         :when (not-any? #(true? (place/holds? % now)) guards)]
                     (first guards))))

(defn- why-over
  "Why a way goes no further than its last step, nil if it does. So many steps are `left`, nil if there is no end
  to that, and `before?` tells whether it was there already. The `answers` tell what comes from there on."
  [{:keys [certain] :as plan} {:keys [to came sure asks]} left before? answers]
  (cond (none? plan to) :unknown
        (wanted? plan came) :goal
        (not (goes-on? plan to)) :over
        (< (double sure) (double certain)) :unsure
        asks :guard
        (and (nil? left) before?) :nothing-better
        (or (nil? answers) (= 0 left)) :view))

(defn- to-the-point
  "The `steps` of a way up to the one that teaches the most, unless something better comes of those after it."
  [steps]
  (let [most (double (reduce max 0.0 (map :taught steps))) [until [there & more]] (split-with #(< (double (:taught %)) most) steps) costs (fn [step] (double (get-in step [:came :cost])))]
    (if (and (pos? most) (every? #(<= (- (costs there) 1.0e-9) (costs %)) more)) (conj (vec until) there) steps)))

(defn- meant
  "The `:steps` of the way that the values lead from `belief` on once a signal is given, by its `slot`, and by what is the `likeliest`
  each time, `:at` which situation and `:by` which signal, why it `:ended`, and how likely it is as a whole, `:weight`."
  [{:keys [now rows beliefs budget certain laid swept links situations signals near] :as plan} belief slot]
  (let [{:keys [nodes at]} laid {:keys [^longs best]} swept most (long (:rows swept))
        ;; the likeliest situation by all its readings, and the likeliest of these
        alike (vals (group-by (comp (partial whatever plan) second) (grouped (map (fn [[n p]] [nil n p]) belief))))
        [begins [[_ n]]] (first (sort-by (comp - first) (map (fn [readings] [(sum (map first readings)) readings]) alike)))
        as-it-is (comp (partial whatever plan) (partial itself plan))
        ;; Most likely it stays there, but it may get on
        wants (fn [n k {:keys [to p]}] (when (and (= (as-it-is n) (as-it-is to)) (< (double p) (double certain))) (held-back links (nth @situations n) (nth signals k))))
        ;; a belief that was not opened goes on by what is best in the one that it goes by
        opened (fn [then to] (if (beliefs then) then (let [other (when (vector? then) (second (near then)))] (if (some #(= to (first %)) other) other to))))]
    (loop [done [] n n answer (nth now slot) slot (long slot) left (:steps budget) met #{(if (next belief) belief n)}]
      (let [k (mod slot (count signals)) {:keys [to then] :as step} (likeliest plan (assoc answer :ends (ends-of plan n answer)) n) step (assoc step :at n :by k :asks (wants n k step) :taught (or (:taught answer) 0.0)) done (conj done step)
            left (when left (dec (long left))) by (if (goes-on? plan to) (stand-in plan to) to) to (if (= unseen by) to by) node (opened then to) answers (or (beliefs node) (rows node)) again (if (and (vector? node) (next node)) node to)]
        (if-let [ended (why-over plan step left (met again) answers)]
          (let [steps (if (#{:nothing-better :view} ended) (to-the-point done) done)]
            {:steps steps :ended (if (= steps done) ended :nothing-better) :weight (reduce * begins (map :p steps))})
          (let [slot (aget best (+ (* (long nodes) (dec (min most (long (or left 1))))) (long (at node))))]
            (recur done to (nth answers slot) slot left (conj met again))))))))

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
  "The way that is meant if a signal is given, by its `slot`, as `rollout` tells it."
  [{:keys [state links situations signals modalities] :as plan} belief slot]
  (let [links (memoize (fn [place] (when (some? place) (links state place)))) {:keys [steps ended weight]} (meant (assoc plan :links links) belief slot)
        {:keys [at by to came]} (peek steps) there (nth @situations to)]
    {:way (by-names links @situations signals steps) :ended ended :weight weight
     :for {:place (:place there) :shows (shown there) :outcome (in-shape modalities (:rows came)) :teaches (if-let [times (before plan at by)] (nats (:lessons came) times) 0.0)}}))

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
        (or (against? (:agent guard) had) (some #(against? (get-in guard [:there %]) here) (names-of at)) (and (= at place) (against? (:shows guard) here))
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
        {:keys [iw]} (efe-math/term-weights opts)
        gamma (checked :gamma (or (:gamma opts) efe-math/default-gamma) share?)
        counts [:nodes :least :beam :tries :histories :apart] readings (max 1 (count (distinct (map :reading (filter :place place-belief)))))
        ;; so many situations, each by all the readings that it may go by
        budget (merge (update (select-keys defaults counts) :beam * readings) (:budget opts))]
    (doseq [k counts] (checked k (k budget) many?))
    (checked :steps (:steps budget) #(or (nil? %) (many? %)))
    (-> (select-keys opts [:beta :risk-weight :parameter-novelty-weight :transition-novelty-weight :modality-weights
                           :cost-weight :costs :root-costs :intrinsic-weight :intrinsic-bonus
                           :action-durations :root-action-durations :duration-discount-mode :duration-cost-mode :duration-cost-weight])
        (assoc :budget budget
               :ending (checked :ending (or (:ending opts) {}) #(and (map? %) (every? set? (vals %))))
               :gamma gamma
               :preferences (preferred opts {:depth 0 :state-belief place-belief :gamma gamma :horizon (:steps budget)})
               :beta (or (:beta opts) efe-math/default-beta)
               ;; who learns nothing still wants to know where it is
               :info-gain-weight iw
               :by (checked :by (:by opts) #(contains? #{nil :sweep :search} %))
               :certain (case (:by opts) :sweep 0.0 (checked :certain (:certain opts (:certain defaults)) share?))
               :temperature (checked :planning-temperature (or (:planning-temperature opts) efe-math/default-planning-temperature)
                                     #(and (efe-math/finite-number? %) (pos? (double %))))))))

(defn- planned
  "What a rollout goes by, and the numbers that situations get on the way."
  [state place-belief signals step links {:keys [budget certain gamma info-gain-weight ending] :as opts}]
  (let [{:keys [rw pw tw]} (efe-math/term-weights opts) learns? (or (pos? (double pw)) (pos? (double tw))) tries (if learns? (:tries budget) 0)
        each (fn [opts signal] [(efe-math/action-price opts signal) (double (or (get-in (efe-math/step-cost-duration opts signal) [:dp :duration-discount]) gamma))])
        priced (mapv #(each opts %) signals)
        mods (modalities opts)
        min-mod-cost (* (double rw) (sum (mapv (fn [{:keys [weight surprise]}] (* (double weight) (double (reduce min surprise)))) mods)))
        plan {:state state :believed place-belief :signals signals :step step :links (or links frames/guarded-links)
              :opts opts :budget budget :certain certain :ending ending
              ;; who does not learn has no use for what a try teaches
              :learns? learns? :tries tries :asks (assoc (dissoc budget :apart) :tries tries) :slots (count signals) :exact? true
              :modalities mods :min-mod-cost min-mod-cost :rw rw :pw pw :tw tw :iw info-gain-weight
              :prices (mapv first priced) :discounts (mapv second priced) :at-first (mapv #(each (efe-math/root-options opts %) %) signals)
              :numbers (volatile! {unknown nowhere}) :situations (volatile! [unknown unknown unknown unknown]) :sensed (volatile! [nowhere nowhere nowhere nowhere])
              :histories (volatile! [[nowhere] [unseen] [over 1.0] [hidden]]) :spots (volatile! {}) :asked (volatile! {})}]
    (assoc plan :arrive (memoize (partial arrival plan))
           :empty-arrive (delay (arrival plan {} {}))
           :alike (let [{:keys [situations histories]} plan numbers (volatile! {})]
                    (memoize (fn [n] (let [as [(dissoc (nth @situations n) :reading) (if (goes-on? plan n) (second (nth @histories n)) (nth @histories n))]] (or (@numbers as) (let [i (count @numbers)] (vswap! numbers assoc as i) i)))))))))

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
  from here. `ways` gives those of one answer. What is only another situation as something
  was learned on the way there counts no more than what that taught."
  [{:keys [discounts]} ways answers]
  (for [[{:keys [taught] :as answer} discount] (map vector answers (cycle discounts)) :when answer [p to] (ways answer)]
    [(* (double p) (double discount) (if (and taught (pos? (double taught))) (min 1.0 (double taught)) 1.0)) to]))

(defn- with-table
  "Adds the `:bases`, the rows of the situations that may be met, as many as `nodes` allows, and
  whether from one on all is told, `:settled?`. For who does not learn, each reading of the belief
  also grows up to `nodes` situations into `:rows` so minority readings are not starved."
  [{:keys [budget opts learns? situations] :as plan} belief nodes]
  (let [places (fn [{:keys [ways]}] (filter (comp (partial goes-on? plan) second) ways))
        begin (into {} (keep (fn [[n p]] (when (goes-on? plan n) [(itself plan n) p]))) belief) unknown {nowhere (row plan nowhere)}
        bases (merge unknown (grown begin #(row plan %) #(onward plan places %) (assoc budget :nodes nodes)))
        sits @situations
        rdg-order (distinct (keep (fn [[n]] (when (goes-on? plan n) (:reading (nth sits (itself plan n))))) belief))
        by-rdg (group-by (fn [[n _]] (:reading (nth sits n))) begin)
        all-rows (if (or learns? (<= (count rdg-order) 1))
                   bases
                   (reduce (fn [rows rdg]
                             (let [entries (get by-rdg rdg)
                                   tot (double (reduce + 0.0 (map second entries)))
                                   r-begin (into {} (map (fn [[n p]] [n (/ (double p) tot)])) entries)]
                               (merge rows (grown r-begin #(row plan %) #(onward plan places %) (assoc budget :nodes nodes)))))
                           bases rdg-order))]
    (assoc plan :bases bases :rows all-rows
           :settled? (case (:by opts)
                       :sweep (constantly true)
                       :search (complement (partial goes-on? plan))
                       (complement (comp (unsettled all-rows) (partial itself plan)))))))

(defn- counted-each
  "What comes of each signal in the situation `n` for who learns, for as many `slots` as there are."
  [{:keys [signals] :as plan} n slots]
  (mapv (fn [slot] (counted plan n (<= (count signals) (long slot)) (mod slot (count signals)))) (range slots)))

(defn- with-histories
  "Adds the `:rows` of those situations once more for each way there that is told apart by what was tried on it, for
  who learns. If there are more than `:histories` allows, those come first that are likely and soon and
  where the most was learned on the way, and each signal has two `:slots`: one that counts what it teaches, and one as if
  nobody noticed. All `:bases` are among them as they are to who learned nothing yet, so wherever something may be
  learned first that counts. If there are not, and there is nothing to learn from a try that was not told, nor where
  nothing is known of, it is `:exact?`."
  [{:keys [bases budget signals learns?] :as plan} belief]
  (if-not learns?
    plan
    (let [known? (fn [n] (contains? bases (itself plan n))) known (fn [{:keys [ways]}] (filter (fn [[_ to]] (and (goes-on? plan to) (known? to))) ways))
          begin (into {} (filter (fn [[n]] (and (goes-on? plan n) (known? n)))) belief) most (long (:histories budget))
          open (fn [slots] #(counted-each plan % slots))
          all (fn [open besides] (let [opened (grown begin open #(onward plan known %) (assoc budget :nodes most))] (into opened (for [n (distinct (concat (keys begin) besides)) :when (not (opened n))] [n (open n)]))))
          each (all (open (count signals)) nil)]
      (if (< (count each) most)
        (assoc plan :rows (merge bases each) :exact? (every? (fn [answers] (every? (comp zero? spare) (remove nil? answers))) (cons (bases nowhere) (vals each))))
        (let [slots (* 2 (count signals)) at-first (for [n (keys bases) :when (goes-on? plan n)] (once-more plan n {}))] (assoc plan :rows (merge bases (all (open slots) at-first)) :slots slots :exact? false))))))

(defn- onward-by-cost
  "Like `onward`, weighting signals in natural nats by both their gap to the best signal there and
  their gap to the lowest possible step surprise, so beliefs along better ways are opened first and
  high-cost branches do not starve them."
  [{:keys [discounts min-mod-cost]} ways answers]
  (let [min-cost (double min-mod-cost)
        least (double (reduce (fn [^double mn a] (if a (min mn (double (:cost a))) mn)) ##Inf answers))
        least (if (= least ##Inf) min-cost least)
        nd (count discounts)
        na (count answers)]
    (persistent!
      (loop [i 0 out (transient [])]
        (if (== i na)
          out
          (let [answer (nth answers i)]
            (if-not answer
              (recur (inc i) out)
              (let [discount (double (nth discounts (rem i nd)))
                    cost (double (:cost answer))
                    taught (:taught answer)
                    d-rel (max 0.0 (double (but-for-rounding (- cost least))))
                    d-abs (max 0.0 (double (but-for-rounding (- cost min-cost))))
                    diff (+ d-rel d-abs)
                    worth (if (<= diff 1.0e-9) 1.0 (but-for-rounding (Math/exp (- diff))))
                    scale (* worth discount (if (and taught (pos? (double taught))) (min 1.0 (double taught)) 1.0))]
                (recur (inc i)
                       (reduce (fn [acc [p to]] (conj! acc [(* scale (double p)) to])) out (ways answer)))))))))))

(defn- ordered-added
  "Like `added`, returning [[k p] ..] in first-seen order so tie-breaking does not depend on hash order."
  [pairs]
  (let [[order m] (reduce (fn [[ord m] [k v]]
                            (if (contains? m k)
                              [ord (assoc m k (+ (double (m k)) (double v)))]
                              [(conj ord k) (assoc m k (double v))]))
                          [[] {}] pairs)]
    (mapv (fn [k] [k (m k)]) order)))

(defn- with-beliefs
  "Adds what comes of every signal `:now`, and of those given later by what the agent
  will believe then, for as many beliefs as `nodes` allows. A belief is one of these with all the readings that may be so in it. If the `:rows` tell of one of them
  the same situation is asked for by all others as well, as nobody can choose by which it is."
  [{:keys [slots budget iw exact? learns? situations] :as plan} belief nodes]
  (let [{:keys [steps]} budget rows (volatile! (:rows plan)) met (into #{} (map (partial whatever plan)) (keys (:rows plan)))
        ;; as for all others there is a row for who learned nothing yet
        lacking? (fn [n other-rdg?]
                   (and (not (contains? @rows n))
                        (or other-rdg? (met (whatever plan n))
                            (and (= {} (second (nth @(:histories plan) n))) (contains? @rows (itself plan n))))))
        with-all (fn [belief]
                   (let [sits @situations
                         met-rdgs (into #{} (keep (fn [[n]]
                                                    (when (and (goes-on? plan n) (met (whatever plan (itself plan n))))
                                                      (:reading (nth sits n)))))
                                        belief)
                         has-met? (boolean (seq met-rdgs))]
                     (doseq [[n] belief :when (goes-on? plan n)
                             :let [as-it-is (itself plan n)
                                   other-rdg? (and has-met? (not (contains? met-rdgs (:reading (nth sits n)))))]]
                       (when (lacking? as-it-is other-rdg?) (vswap! rows assoc as-it-is (row plan as-it-is)))
                       (when (lacking? n (and other-rdg? (or (not learns?) (= {} (second (nth @(:histories plan) n))))))
                         (vswap! rows assoc n (counted-each (assoc plan :bases {as-it-is (row plan as-it-is)}) n slots)))))
                   (assoc plan :rows @rows))
        weigh (fn [belief tells?] (let [plan (with-all belief)] (mapv #(weighed plan belief % tells?) (range slots))))
        beliefs (fn [{:keys [ways]}] (filter (comp vector? second) ways))
        now (weigh belief true)
        begin (ordered-added (for [[weight to] (onward-by-cost plan beliefs now) :when (pos? (double weight))] [to weight]))
        known (volatile! {})
        open (fn [belief] (vswap! known told-too belief) (weigh belief (pos? (double iw))))
        new (fn [belief] (if-let [[share] (in-common @known belief)] (- 1.0 (double share)) 1.0))
        opened (grown begin open #(onward-by-cost plan beliefs %)
                      {:nodes nodes :steps (some-> steps long dec) :new new})]
    (assoc plan :now now :beliefs opened :near (partial in-common @known) :rows @rows
           :exact? (and exact? (or (not learns?) (= (count @rows) (count (:rows plan)))) (not-any? #(pos? (double (:blurred % 0.0))) (remove nil? (apply concat now (vals opened))))))))

(defn- looked
  "Adds what may come, a little of it first and then twice as much each time, until to
  look at more would change nothing or the budget is used up. That is also added as arrays,
  `:laid`, and what these come to, `:swept`, and what they would, `:hoped`, if more may be learned than what counts, and why it `:stopped`."
  [{:keys [budget learns?] :as plan} belief]
  (let [most (long (:nodes budget)) belief (if learns? (mapv (fn [[n p]] [(once-more plan n {}) p]) belief) belief) plan (assoc plan :belief belief)]
    (loop [nodes (min most (long (:least budget)))]
      (let [{:keys [bases] :as plan} (with-table plan belief nodes) further (min most (* 2 nodes))]
        (if (and learns? (< nodes most) (<= nodes (dec (count bases))) (nil? (finest plan)))
          (recur further)
          (let [{:keys [beliefs] :as plan} (-> plan (with-histories belief) (with-beliefs belief nodes))
                laid (laid-out plan) as-it-is (delay (swept laid plan))
                stopped (cond (< (max (dec (count bases)) (count beliefs)) nodes) :all-seen
                              (settled? laid as-it-is plan) :settled
                              (= nodes most) :budget)]
            (if stopped
              (assoc plan :laid laid :swept @as-it-is :hoped (when-let [cost (:at-least laid)] (swept (assoc laid :cost cost :values-only? true) plan)) :stopped stopped)
              (recur further))))))))

(defn- scored
  "All signals that can be given now, [[signal candidate slot] ..], with what comes after them, by the better way to count it, its `slot`."
  [{:keys [signals now bases belief laid swept hoped at-first] :as plan}]
  (let [{:keys [values left]} swept {:keys [lost known seen]} laid along (along laid swept lost known seen) plan (assoc plan :evaluated (* (count signals) (count bases)))]
    (vec (for [[k signal] (map-indexed vector signals) :when (nth now k)]
           (let [[_ discount] (nth at-first k) discount (double discount)
                 best (fn [values hoped?] (first (sort (for [slot (slots-of plan k)] [(from-now plan laid values discount hoped? slot) slot]))))
                 [comes-to slot] (best values false) {:keys [lost ways]} (nth (:now laid) slot) {:keys [cost] :as answer} (nth now slot)
                 step (first-step plan signal k (< (long slot) (count signals)) belief answer)
                 ;; situations are numbered as they are asked for, and what is added up in another order differs by rounding. As little as that is not nothing
                 out (fn [there] (let [much (min 1.0 (+ (double lost) (* discount (led there ways 2 3)))) told (but-for-rounding much)] (if (zero? told) much told)))
                 more (if hoped (- (double comes-to) (double (first (best (:values hoped) true)))) 0.0)]
             [signal
              (candidate plan signal step {:later (- (double comes-to) (double cost)) :left-out (out left) :left-along (out along)
                                           :uncounted (if (<= more (double (:tolerance defaults))) 0.0 more)})
              slot])))))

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

  Who learns is told for each candidate how many nats it may be better at the most, as it
  may teach more than what counts, `:uncounted`, and the most of these. That is so if there are more
  ways than `:histories` that differ in what was tried on them, if the same may be tried more
  often than the step tells what it teaches, or if it may come to where nothing is known of. No
  score is better than it should be for that.

  How many `:situations` were asked for is told, how often the step was `:asked` for that, as each reading of what was sensed is asked for by itself, and why it `:stopped`: `:all-seen`, there
  were no more, `:settled`, to look at more would change nothing, or `:budget`, that is
  used up. Who learns wants to go where there is something new to learn, and what was not looked
  at may teach as much as the unknown does, each time. So it mostly uses up the budget, unless
  something else matters more, and always if the step does not tell how much the unknown teaches.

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
             than not. `:over`, the last step ends it all. `:unknown`, nothing is known of what
             comes. `:unsure`, the agent would not know where it is. `:guard`, most likely the last
             step leads nowhere, and there it is not known that what it asks for is so.
             `:nothing-better`, what follows is no better than to be where it was before, or than
             what was just learned. `:view`, it was not looked any further.
    :weight  how likely the whole way is.
    :for     what comes at its end, {:place :shows :outcome :teaches}, `:outcome` in the shape of
             the preferences, and how many nats that teaches, if anything does.

  The options are those of `efe/rollout`: `:preferences`, a vector or {modality
  vector}, `:gamma`, `:beta`, the weights, `:costs` and `:intrinsic-bonus`, that count
  on every step, durations, and what counts for the first step only, `:root-costs`
  and `:root-action-durations`. What is given for each signal goes by the signal.
  A `:preferences-fn`, and those of the `:modality-preferences-fns`, are asked once at
  the start, with `place-belief` as the `:state-belief`. What they tell holds for the
  whole look-ahead, and is given back as the `:preferences`. Besides there are

    :budget   {:nodes :least :beam :steps :tries :histories}, how many situations are asked for and
              how many beliefs are weighed at the most, and how many to begin with, how many
              situations a belief tells apart, each reading for itself, and if that is not given 8 by all readings, and how many steps it looks ahead, for ever if that
              is not given. If `:nodes` and `:least` are the same it asks for so many at once,
              if there are. For who learns there is also how often it may teach anything to
              try the same on one way, and how many situations are told apart at the most by what
              was tried on the way there, besides those where nothing was. The step gets it as well.
    :ending   {modality #{outcome ..}}, the outcomes that end it all. If one of these modalities is
              preferred as well `:preferences` have to be for each modality, not only a vector.
    :certain  how sure the agent has to be of its situation to count as knowing it.
    :step     what tells what comes of a signal, `frames/generative-step` if not given.
              Then what may have changed out of sight is weighed once for all that is asked
              (`frames/in-thought`). Who gives a step that asks for that does so before.
              It is asked for what comes next with the `frames/belief-keys` of what it gave,
              for one situation at a time. A signal without any hypotheses can not be given
              there. A hypothesis, also the one without a place, may tell the outcomes with
              `:outcome-dist` {modality {outcome p}}. Those not named there are as likely as
              each other. A modality may be told that has no preferences. It still tells where
              the agent is. `:parameter-novelty` {modality [nats ..]} tells what is left to
              learn of them by giving the signal there, once, once more and so on, for as many
              `:tries` as the budget it gets asks for, none if the agent does not learn. In the
              answer, `:transition-novelty` [nats ..] tells the same of where the signal leads,
              and `:untold` how likely something may come of it that is not among the hypotheses.
              By which rules one came, `:applied-rules`, is only used to tell the `:focus`.
              If several call a place by names of their own the `:place` is {who name}, of those who
              know it, and a name is [who name] wherever else it is told of
    :links    what tells how signals lead on from a place, by the state and each name, for the
              `:focus` as well, `frames/guarded-links` if not given.
    :by       :sweep, as if the agent always knew its situation, or :search, on beliefs
              only. That is for comparing the two ways to work it out."
  [state place-belief signals {:keys [step links] :as opts}]
  (let [[state step] (if step [state step] [(frames/in-thought state) frames/generative-step])
        signals (checked :signals (vec (distinct signals)) seq)
        place-belief (checked :place-belief place-belief #(pos? (sum (map :weight %))))
        {:keys [budget gamma temperature] :as opts} (prepared opts place-belief)
        plan (planned state place-belief signals step links opts)
        {:keys [bases rows beliefs belief swept stopped] :as plan} (looked plan (as-now plan))
        candidates (scored plan) by-signal (into {} (map (fn [[signal scored]] [signal scored])) candidates)
        {:keys [chosen] :as selected} (selection candidates temperature)
        most (fn [k] (double (reduce max (map k (vals by-signal))))) left-out (most :left-out) uncounted (most :uncounted)]
    (merge {:method :place-plan :fallback? (boolean (some :fallback? (vals by-signal)))
            :step-methods (vec (sort (distinct (map :method (vals by-signal)))))
            :horizon (inc (long (:done swept))) :beam-width (:beam budget) :evaluated-steps (* (count signals) (count bases))
            :situations (dec (count bases)) :asked (* (count signals) (count (into #{} (map (partial itself plan)) (keys rows)))) :histories (- (count rows) (count bases)) :beliefs (count beliefs) :stopped stopped
            :gamma gamma :preferences (:preferences opts) :state-belief place-belief
            :complete? (and (zero? left-out) (zero? uncounted)) :left-out left-out :left-along (:left-along (by-signal chosen)) :uncounted uncounted
            :focus (focus plan belief (some (fn [[signal _ slot]] (when (= chosen signal) slot)) candidates))
            :candidate-scores by-signal :scores (update-vals by-signal :score) :efes (update-vals by-signal :efe)}
           selected)))
