(ns holon.columns.rule-proposals
  "Which rules a frame may have, by what led back on the way and by which ways led to the
  same place. The rules are not given: words that led back to what was shown before may do
  so from everywhere in a frame, and two that led to one place from many others may do so
  from all. That is worth to be asked if much of what was sensed could have been told by
  it. How much it saves is told by reading the walk by the rules.

  This is no proof. It only tells what to ask, by what was sensed, and what it says
  is held once all that was sensed is less surprising with it, by the prices of the
  frames themselves."
  (:require [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.grid-compiler :as compiler]
            [holon.free-energy :as fe]))

;; ---------------------------------------------------- what it takes to say rules

(defn- so-many
  "How many words there are with `n` signals, whatever their order, in which some are as often as in this one."
  ^double [word n]
  (let [often (vals (frequencies word))] (/ (double (reduce * 1.0 (map #(max 0.0 (- (double n) (double %))) (range (count often))))) (double (reduce * 1.0 (mapcat #(range 1 (inc (long %))) (vals (frequencies often))))))))

(defn- so-many-alike
  "How many rules there are with `n` signals like one that is told by some words, whatever the signals
  are called, and what they have in common: [kind so-many]. `ways` are all ways to say this one."
  [ways n]
  (let [numbered (fn [words] (let [numbers (zipmap (distinct (apply concat words)) (range))] (mapv #(mapv numbers %) words))) alike (map numbered ways) kind (first (sort-by pr-str alike)) signals (count (distinct (apply concat (first ways))))]
    [kind (/ (double (reduce * 1.0 (map #(max 0.0 (- (double n) (double %))) (range signals)))) (double (count (filter #(= kind %) alike))))]))

(defn- so-many-looks "In how many ways a rule may hold where `some` of so many looks are shown." ^double [looks some] (reduce * 1.0 (map (fn [i] (/ (- (double looks) (double i)) (inc (double i)))) (range some))))

(defn- as-rare-with "How much rarer a rule is if it holds with `some` of so many looks only: any number of them is as likely as any other." ^double [looks some] (* (inc (double looks)) (so-many-looks looks some)))

(defn- as-rare
  "How often a rule holds to begin with that has so many signals, of `n` that there are: as seldom as it takes to say that
  there is one more, how long both of its words are, and which signals are in them, and so many times `rarer`."
  ^double [size n & [rarer]]
  (/ 1.0 (inc (* (double (or rarer 1.0)) (Math/pow 2.0 (+ 3.0 (double size))) (Math/pow (double n) (double size))))))

(defn- at-least "What it takes to say one rule of so many signals about, whichever it is, while none is held." ^double [size n & [rarer]] (- (Math/log (as-rare size n rarer))))

(def ^:private tries "After how many tries what came of them counts as much as what it takes to say a rule." [0.1 1.0 10.0 100.0])

(defn- as-forms
  "What is said of a frame, each thing by its form, [form size so-many-there-are]: that a word leads back in any
  order, or in one order only, that no order matters for a pair of signals, whichever of all pairs that is, or that two words lead to the same place,
  everywhere or with some looks only, whichever looks these are."
  [{:keys [back round same guarded either]} n]
  (let [either (long (or either 0)) alike (fn [form words ways] (let [[kind many] (so-many-alike ways n)] [[form kind] (reduce + (map count words)) many]))]
    (concat (for [word back] [[:back (sort > (vals (frequencies word)))] (count word) (so-many word n)])
            (for [word round] (alike :round [word] (map vector (rules/ways-round word))))
            (repeat either [[:either] 4 (* 0.5 (double n) (dec (double n)))])
            (for [[form pairs] [[:same same] [:guarded guarded]] [u v] pairs] (alike form [u v] (distinct [[u v] [v u]]))))))

(defn- with-which-each
  "How surprising it is with which of all `looks` each of some rules holds that tell of one word where it leads, `-ln P`. That a word leads as
  two others do with one look says more of these than of it, so in one half of the cases each look is of one rule or of none. Then it is as
  likely that there are so many of each as that there are any others, and so is each way to choose them. In the other half each rule has any looks, whichever the others have."
  ^double [looks guards]
  (let [some (map count guards) each (reduce + 0.0 (map #(Math/log (as-rare-with looks %)) some))]
    (if-not (next guards) each
      (let [so-many (count guards) of-none (reductions - looks some)
            sorted (reduce + 0.0 (concat (map #(Math/log (/ (+ (double looks) (double %)) (double %))) (range 1 (inc so-many))) (map #(Math/log (so-many-looks %1 %2)) of-none some)))]
        (- (Math/log 2.0) (fe/log-sum-exp (cond-> [(- each)] (= (reduce + some) (count (reduce into #{} guards))) (conj (- sorted)))))))))

(defn- with-which
  "What it takes to say with which of all `looks` rules hold, [nats ..] for rules [[u v looks] ..] of one frame: one after the other, and those that
  tell of the same word together (`with-which-each`). That is the word of which most of them tell, then of what is left the one of which most do,
  and so on. If there are several, each of them is as likely to be the one: that is what it follows from, and not which word is called first. That two words lead back is
  no such word."
  [looks rules]
  (let [words (fn [[u v]] (distinct (remove empty? [u v]))) of? (fn [word rule] (boolean (some #{word} (words rule)))) alone (fn [rules] (map (fn [[_ _ guard]] (with-which-each looks [guard])) rules))
        most-told (fn [rules] (let [often (frequencies (mapcat words rules)) most (reduce max 0 (vals often))] (when (< 1 (long most)) (map key (filter #(= most (val %)) often)))))
        ;; what has no word to do with that is told for itself
        linked (fn [rules word] (loop [near #{word}] (let [more (into near (mapcat words) (filter (fn [rule] (some near (words rule))) rules))] (if (= more near) near (recur more)))))
        nats (volatile! {})
        told (fn told [rules]
               (or (@nats rules)
                   (let [often (most-told rules) all (if-not often (reduce + 0.0 (alone rules))
                                                       (let [near (linked rules (first often)) often (filter near often)]
                                                         (- (Math/log (count often)) (fe/log-sum-exp (mapv (fn [word] (- (+ (with-which-each looks (map peek (filter (partial of? word) rules))) (double (told (remove (partial of? word) rules)))))) often)))))]
                     (vswap! nats assoc rules all) all)))]
    (if (most-told rules) [(told rules)] (alone rules))))

(def ^:private in-a-list "Up to which size the forms are gone through one by one that no rule has. All that are longer are less than a fortieth of a nat." 6)

(defn- forms
  "All forms that rules of up to so many signals may have if there are `n`, as `as-forms` tells them, by how many are as long and as
  many: {[size so-many-there-are] forms}. Rules that hold with some looks only have forms of their own, if there are looks."
  [n looks?]
  (let [on (fn [words] (for [word words signal (range (min (long n) (+ 2 (long (reduce max -1 word)))))] (conj word signal)))
        in-any-order? (fn [word] (= (count (rules/ways-round word)) (reduce / (reduce * (range 1 (inc (count word)))) (mapcat #(range 1 (inc (long %))) (vals (frequencies word))))))
        pairs (fn [words] (for [word words i (range (inc (quot (count word) 2))) :let [[v u] [(subvec word 0 i) (subvec word i)]] :when (not= u v)] [u v]))
        told (fn [words] (let [all (pairs words)] {:back words :round (remove in-any-order? words) :either 1 :guarded (when looks? all) :same (remove (fn [[u v]] (or (empty? v) (= v (rseq u) [0 1]))) all)}))]
    (frequencies (vals (into {} (map (fn [[form size many]] [form [size many]])) (as-forms (told (into [] cat (rest (take (inc (long in-a-list)) (iterate on [[]]))))) n))))))

(defn- none-of "How surprising it is that so many rules do not hold that are that rare, if that counts as much as so many `tries`: `-ln P`." ^double [tries size n so-many]
  (let [rare (as-rare size n)] (- (fe/log-evidence-of 0.0 so-many (* (double tries) rare) (* (double tries) (- 1.0 rare))))))

(def ^:private none-at-all
  "How surprising it is that none of all rules there may be holds in any of so many frames, for each of the `tries`. Those that are longer
  than `in-a-list` are taken for dearer than they are: as if to try one of them told nothing of the others."
  (memoize (fn [n frames looks?]
             (let [size (double in-a-list) half (Math/pow 2.0 (- size)) longer (* (/ frames 8.0) half (+ 2.0 (* (if looks? 1.0 0.5) (+ size 3.0)))) all (forms n looks?)]
               (mapv (fn [weight] (reduce + longer (map (fn [[[size many] so-many-forms]] (* (double so-many-forms) (none-of weight size n (* (double frames) (double many))))) all))) tries)))))

(defn price
  "What it takes to say some sets of rules, as `topology/says` tells them, one for all frames
  that have it: `-ln P(rules)`. First how many sets there are, one more being as likely as no more. Of the rules of
  a form that there are with so many signals, `n`, some hold in a frame and all others do not. How often one of that
  form does, nobody knows to begin with. Then it is as rare as it is long: that there is one more rule,
  how long both of its words are, and which signals are in them. The more of them held where they were tried, the
  less one more costs, and the more did not, the dearer it is. If one holds with some looks only it takes besides to say which of all
  `looks` these are, any number of them being as likely as any other. Where other rules tell of the same word that is chosen from those that are left (`with-which`).

  What no rule holds of is said as well, by all forms that there are (`none-at-all`). So there is a share for each set of rules that may be,
  and all shares together are no more than 1. Rules may name signals and looks that never came. They count as well then."
  ^double [sets n & [looks]]
  (let [n (max (long n) (count (into #{} (mapcat (fn [{:keys [back round same guarded]}] (concat (mapcat identity (concat back round)) (mapcat (fn [[u v]] (concat u v)) (concat same guarded))))) sets)))
        looks (max (long (or looks 0)) (count (into #{} (mapcat peek) (mapcat :guarded sets)))) frames (count sets)
        held (map (fn [[_ [[_ size many] :as alike]]] [(count alike) size (* frames (double many))]) (group-by first (mapcat #(as-forms % n) sets)))]
    (- (+ (* (inc frames) (Math/log 2.0)) (Math/log (double (count tries))) (reduce + 0.0 (mapcat #(with-which looks (:guarded %)) sets)))
       (fe/log-sum-exp (mapv (fn [weight none] (reduce + (- (double none)) (map (fn [[held size many]] (let [rare (as-rare size n)] (+ (none-of weight size n many) (fe/log-evidence-of held many (* (double weight) rare) (* (double weight) (- 1.0 rare)))))) held)))
                             tries (none-at-all n frames (pos? looks)))))))

;; ------------------------------------------------------------- what led back

(def ^:private longest "Of how many signals a word is at most." 6)

(defn- parts-of
  "The words that a word without order is several times over: [:a :b] is there twice in [:a :a :b :b]."
  [word]
  (let [often (frequencies word) most (reduce min (vals often))]
    (for [times (range 2 (inc (long most))) :when (every? #(zero? (rem (long %) (long times))) (vals often))] (vec (mapcat (fn [[signal n]] (repeat (quot (long n) (long times)) signal)) (sort-by key rules/by-name often))))))

(defn- led-back
  "What led back to what was shown before, as words without order, and when it did so,
  {word {moment nats}}: how surprising that was, as far as it did so wherever it was gone.
  `walk` is [[signal look nats] ..], without a signal where the agent found itself
  somewhere. A signal that changed nothing may have been blocked, so it does not count.
  What leads back if it is gone several times is no news where it does so at once: that
  it does not has to be seen there."
  [walk]
  (let [n (count walk) told (fn [so-far word how place moment] (-> so-far (update-in [how word] (fnil conj #{}) place) (cond-> (= how :back) (assoc-in [:tells word moment] (peek (walk moment))))))
        from (fn [so-far i]
               (let [look (second (walk i))]
                 (loop [k (inc (long i)) word [] was look so-far so-far]
                   (let [[signal to] (when (< k n) (walk k)) word (if (or (nil? signal) (= to was)) word (conj word signal))]
                     (if (or (nil? signal) (< (long longest) (count word)) (< 10 (- k (long i)))) so-far
                         (recur (inc k) word to (if (= to was) so-far (told so-far (vec (sort rules/by-name word)) (if (= to look) :back :away) [look (first word)] k))))))))
        {:keys [back away tells]} (reduce from {} (range n)) looks (fn [places] (into #{} (map first) places))]
    (into {} (for [[word places] back :when (not (apply = word))
                   :let [parts (map #(looks (get away %)) (parts-of word)) same (count (filter (fn [[look]] (every? #(contains? % look) parts)) places))] :when (pos? same)]
               [word (update-vals (tells word) #(* (double %) (/ (double same) (+ same (count (get away word))))))]))))

;; ------------------------------------------------- what rules save of what a walk cost

;; The rules may hold in some places only. Elsewhere all is as surprising as it was. So a reading has the agent `:at` a place
;; [part place] where they hold, or out of these, nil. It has what is known of the places where they hold, `:shows` {place
;; look}, `:where` {look #{place}} and `:rows` {[place signal] {what times}}, also while the agent is out, and how much less
;; surprising all was by it, `:nats`. A signal may have changed nothing or have led to a place that looks the same, and many
;; places may show what is seen, so there are several. What the best of them saves is what the rules are worth.
;;
;; A signal that no rule names is a link, and tells as much as it did. Where it leads to a place that is known the agent is
;; there. Else the rules may hold from there on, in a part of its own, as nothing tells how it lies to the others: in so many
;; parts, `:apart`, of all the times it was `:asked`. And a signal that the rules name may lead out of the places where they
;; hold. That has to be said once for each way, and `:led` tells how many of these did not, and how many did. Where it had the
;; agent at each moment is `:been`.

(def ^:private few "How many readings are kept with the agent where the rules hold, and how many with it out of there." [32 6])
(def ^:private behind "How far one may be behind the best, in nats." 8.0)
(def ^:private near "How much too dear rules may look by what they save here and be asked still, in nats." 5.0)
(def ^:private ends "How often a signal that the rules name leads out, to begin with: so many of so many." [0.5 10.0])

(defn- at-new "The reading with the agent at a place that nothing is known of yet." [reading at look] (-> reading (assoc-in [:shows at] look) (update-in [:where look] (fnil conj #{}) at) (assoc :at at)))

(defn- begins
  "The reading if the rules hold from here on, in a part of its own. So this is a new
  place, for what that costs and not for what was paid."
  [known {:keys [apart asked] :as reading} {:keys [look nats looks owed]}]
  (let [part (inc (long apart)) often (/ (+ (double apart) 0.5) (double asked))]
    (-> (at-new reading [part (topology/origin known)] look) (assoc :apart part) (update :nats + (min 0.0 (+ (double nats) (double owed) (Math/log (/ often (inc (double looks))))))))))

(defn- out-of
  "What a reading may be with the agent out of the places where the rules hold, now
  that it sees the look: out of them still, or at one that is known to show it."
  [{:keys [where] :as reading} {:keys [look]}]
  (let [places (get where look) nats (- (double (:nats reading)) (Math/log (max 1.0 (double (count places)))))] (cons (-> reading (assoc :at nil) (update :asked inc)) (map #(assoc reading :at % :nats nats) places))))

(defn- as-shown
  "Where signals lead by the rules, by what is shown, {[part place] look}. What was told before is told again if all places that
  were asked for what they show do show the same: the same places come again, and most rules ask for none."
  [known]
  (let [g (:grid known)
        names (:names known)]
    (cond
      (not (topology/guarded? known))
      (if g
        (fn [_ [_ at] signal] (when (contains? names signal) (compiler/step g at signal)))
        (let [told (volatile! {})]
          (fn [_ [_ at] signal]
            (let [k [at signal]
                  m @told]
              (if-let [e (find m k)]
                (val e)
                (let [to (topology/leads known at signal)]
                  (vswap! told assoc k to)
                  to))))))

      (and g (:by-look g))
      (fn [shows [part at] signal]
        (when (contains? names signal)
          (let [lk (get shows [part at])]
            (compiler/step g at signal (when (some? lk) #{lk})))))

      :else
      (let [told (volatile! {})]
        (fn [shows [part at] signal]
          (let [look-of (fn [place] (get shows [part place]))
                before (some (fn [[asked to]] (when (every? (fn [[place look]] (= look (look-of place))) asked) [to])) (get @told [at signal]))]
            (if before (peek before)
                (let [asked (volatile! {})
                      to (topology/leads (topology/showing known (fn [place] (let [look (look-of place)] (vswap! asked assoc place look) (when (some? look) #{look})))) at signal)]
                  (vswap! told update [at signal] (fnil conj []) [@asked to])
                  to))))))))

(defn- begun "Before the first step. If the rules take the place of those that are held, what these `:told` is `owed?` wherever they do not tell it." [known & [owed?]]
  {:known known :owed? owed? :leads (as-shown known) :readings [{:at nil :nats 0.0 :shows {} :where {} :rows {} :led [0 0] :apart 0 :asked 0 :been []}]})

(defn- went-on!
  "Emits readings after a signal that the rules name directly into `add-one!` without
  intermediate lazy sequences."
  [add-one! to {:keys [at shows rows led] :as reading} {:keys [signal was look nats stay owed] :as step} ^double log-looks]
  (let [stay (double stay)
        rk [at signal]
        row (get rows rk)
        times (if row (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 row)) 0.0)
        denom (+ times 0.1)
        to [(first at) to]
        there (get shows to)
        on (double (nth led 0))
        out (double (nth led 1))
        leaves (/ (+ out (double (nth ends 0))) (+ on out (double (nth ends 1))))
        nats-d (double nats)
        same-look? (= look was)
        came (fn [what ^double base]
               (let [cnt (double (long (if row (get row what 0) 0)))
                     row' (assoc (or row {}) what (inc (long cnt)))
                     r (-> reading
                           (assoc :nats (+ (double (:nats reading)) (Math/log (/ (+ cnt (* 0.1 base)) denom)))
                                  :rows (assoc rows rk row')))]
                 (if (and (zero? times) (not= what :stay))
                   (if (= what :on)
                     (assoc r :led [(inc (long on)) (long out)])
                     (assoc r :led [(long on) (inc (long out))]))
                   r)))
        went (* (- 1.0 stay) (- 1.0 leaves))]
    (when same-look?
      (let [r (came :stay stay)]
        (add-one! (assoc r :nats (+ (double (:nats r)) nats-d)))))
    (cond
      (nil? there)
      (let [r (came :on went)]
        (add-one! (at-new (assoc r :nats (+ (- (double (:nats r)) log-looks) nats-d)) to look)))
      (= look there)
      (let [r (came :on went)]
        (add-one! (assoc r :at to :nats (+ (double (:nats r)) nats-d)))))
    (when-not same-look?
      (let [r (came :out (* (- 1.0 stay) leaves))
            r (assoc r :nats (- (double (:nats r)) (double owed)))]
        (doseq [o (out-of r step)] (add-one! o))))))

(defn- in-order "Readings, the one that saves most first." [readings] (sort-by (comp - :nats) readings))

(defn- best-ones
  "Readings that are worth to go on with, best first. Of those that have the agent at one
  place and know the same of others the best one is enough. Of those that have it out of
  the places where the rules hold each has to know more than those that are better."
  [readings]
  (let [sorted (in-order readings) best (double (:nats (first sorted))) [many some-out] few]
    (loop [rs sorted in-t (transient []) out-t (transient []) seen-in {} n-in 0 most-out -1 n-out 0]
      (if (empty? rs)
        (persistent! (reduce conj! in-t (persistent! out-t)))
        (let [{:keys [at shows nats] :as r} (first rs)]
          (if-not (< (- best (double nats)) (double behind))
            (persistent! (reduce conj! in-t (persistent! out-t)))
            (if (some? at)
              (if (< n-in (long many))
                (let [bk [at (count shows)]
                      prev (get seen-in bk)]
                  (if (and prev (loop [i 0 n (count prev)]
                                  (if (== i n)
                                    false
                                    (if (= shows (nth prev i))
                                      true
                                      (recur (inc i) n)))))
                    (recur (next rs) in-t out-t seen-in n-in most-out n-out)
                    (recur (next rs) (conj! in-t r) out-t (assoc seen-in bk (if prev (conj prev shows) [shows])) (inc n-in) most-out n-out)))
                (recur (next rs) in-t out-t seen-in n-in most-out n-out))
              (if (< n-out (long some-out))
                (let [cnt (count shows)]
                  (if (< most-out cnt)
                    (recur (next rs) in-t (conj! out-t r) seen-in n-in cnt (inc n-out))
                    (recur (next rs) in-t out-t seen-in n-in most-out n-out)))
                (recur (next rs) in-t out-t seen-in n-in most-out n-out)))))))))

(defn- read-on
  "All readings after one step: `signal` led from a place that showed `was` to one
  that shows `look`, for so many `nats` as all was held. `stay` is how often the
  signal changed nothing so far, `looks` how many there are, and `told` how much the rules
  told that are held. That the rules hold from here on is asked if no reading that has the
  agent at a known place is as good."
  [{:keys [known leads readings owed?] :as so-far} {:keys [signal was look told looks] :as step}]
  (let [owed (if owed? (double told) 0.0) step (assoc step :owed owed)
        log-looks (Math/log (inc (double looks)))
        named? (and signal (topology/names? known signal))
        same-look? (= look was)
        next-v (volatile! (transient []))
        best-in (volatile! nil)
        best-out (volatile! nil)
        add-one! (fn [r]
                   (vswap! next-v conj! r)
                   (if (some? (:at r))
                     (let [cur @best-in]
                       (when (or (nil? cur) (> (double (:nats r)) (double (:nats cur))))
                         (vreset! best-in r)))
                     (let [cur @best-out]
                       (when (or (nil? cur) (> (double (:nats r)) (double (:nats cur))))
                         (vreset! best-out r)))))]
    (doseq [{:keys [at shows] :as reading} readings]
      (let [to (when (and named? at) (leads shows at signal))]
        (cond (and (some? to) (not= :unknown to))
              (went-on! add-one! to reading step log-looks)
              (and signal same-look?)
              (add-one! (if (zero? owed) reading (update reading :nats - owed)))
              :else
              (let [owes (if (zero? owed) reading (update reading :nats - owed))]
                (doseq [r (out-of owes step)] (add-one! r))))))
    (let [in @best-in
          out @best-out
          fresh (when out (begins known out step))
          _ (when (and fresh (or (nil? in) (< (double (:nats in)) (double (:nats fresh)))))
              (vswap! next-v conj! fresh))
          kept (best-ones (persistent! @next-v))]
      (assoc so-far :readings (mapv (fn [{:keys [at] :as reading}] (update reading :been conj at)) kept)))))

(defn- saved "How much less surprising a walk was by the rules." ^double [{:keys [readings]}] (double (reduce max (map :nats readings))))

(defn- in-steps
  "A walk [[signal look nats] ..] with what was known of each signal by then, for `read-on`.
  All looks are known from the start, as they were for what it cost. If each signal was a link it would have
  to be said to which of the `places` it leads, and what a new one shows. As far as a step was less surprising
  than that it was `:told` by the rules that are held."
  [walk places]
  (let [looks (count (distinct (map second walk)))]
    (first (reduce (fn [[steps {:keys [was from rates came seen]}] [[signal look nats] at]]
                     (let [[same all] (get rates signal [0 0]) stay (/ (+ 0.5 (double same)) (+ 1.0 (double all)))
                           alone (when (and signal from at (not (contains? came [from signal at])))
                                   (- (if (= from at) (Math/log stay) (- (Math/log (- 1.0 stay)) (Math/log (inc (count seen))) (if (contains? seen at) 0.0 (Math/log (inc looks)))))))]
                       [(conj steps {:signal signal :was was :look look :nats nats :stay stay :looks looks :told (if alone (max 0.0 (- (double alone) (double nats))) 0.0)})
                        {:was look :from at :rates (cond-> rates signal (assoc signal [(if (= look was) (inc (long same)) same) (inc (long all))])) :came (conj came [from signal at]) :seen (cond-> seen at (conj at))}]))
                   [[] {:rates {} :came #{} :seen #{}}] (map vector walk (concat places (repeat nil)))))))

;; ------------------------------------------------- which ways led to one place

;; What rules there may be is told by ways that led to the same place, where two did so from many places and never led to two. Where
;; the agent was is told by a few guesses, each as far as it is likely, [[share [place ..]] ..], a place for each moment. If there are
;; none a place is what it shows. By each of them there is a table of where the signals led, from each place while it showed the same.

(def ^:private so-many-words "How many words are looked at for that at most." 40000)
(def ^:private plenty "What is spent on what follows from some rules." 3000)

(defn- led-from
  "Where each signal led from each place by a guess and since when that is known, {place {signal [place moment]}}, if it
  was the same one nearly each time. One that changed nothing may have been blocked, so only if it never led on from
  there it leads to the place itself."
  [signals places]
  (let [came (reduce (fn [came [moment signal from to]] (if (and signal from to) (update-in came [from signal to] (fn [[times since]] [(inc (long (or times 0))) (or since moment)])) came))
                     {} (map vector (rest (range)) (rest signals) places (rest places)))]
    (into {} (for [[from by] came]
               [from (into {} (for [[signal ends] by :let [on (or (not-empty (dissoc ends from)) ends) [to [times since]] (apply max-key (comp first val) on)] :when (<= (* 0.8 (reduce + (map first (vals on)))) times)] [signal [to since]]))]))))

(defn- gone
  "Where a word leads from a place by such a table and since when that is known, [place moment]. nil if nobody saw it, or
  if one of its signals changed nothing, as it may have been blocked."
  [table from word]
  (reduce (fn [[at last] signal] (let [[to since] (get (get table at) signal)] (if (or (nil? to) (= to at)) (reduced nil) [to (max (long last) (long since))]))) [from 0] word))

(defn- both
  "Where two words lead from a place, [[place moment] [place moment]], nil unless both were seen. Where a signal changes
  nothing after it was given it leads to the same place twice as once, [x x] = [x], if it never did otherwise there."
  [table from u v]
  (when-let [[to :as once] (gone table from v)] (when-let [also (if (= u (conj v (peek v))) (get (get table to) (peek v)) (gone table from u))] [also once])))

(defn- ended
  "What came of two words from each place where both were seen, by each guess, [[share [[from same-place? moment] ..]] ..]: the
  moment when the last step of the two was new."
  [tables u v]
  (mapv (fn [[share table]] [share (vec (keep (fn [from] (when-let [[[to since] [there before]] (both table from u v)] [from (= to there) (max (long since) (long before))])) (keys table)))]) tables))

(defn- summed
  "From how many places two words led to the same one, `:same`, and from how many not, `:other`, by each guess as far as
  it is likely, and what the one `:tells` of the other, {moment share}: when the last step of the two was new, as that is
  what could have been told by all others."
  [ends]
  (reduce (fn [sums [share ends]]
            (let [same (filter second ends)]
              (-> sums (update :same + (* share (count same))) (update :other + (* share (- (count ends) (count same)))) (update :tells (partial merge-with +) (zipmap (distinct (map peek same)) (repeat share))))))
          {:same 0.0 :other 0.0 :tells {}} ends))

(defn- compared "What two words tell of each other (`summed`)." [tables u v] (summed (ended tables u v)))

(defn- as-told? "Whether two words led to the same place nearly each time." [{:keys [same other]}] (<= (double other) (* 0.1 (double same))))

(defn- ends-in? [word part]
  (let [nw (count word)
        np (count part)
        before (- nw np)]
    (and (<= 0 before)
         (loop [i 0]
           (if (= i np)
             true
             (if (= (nth word (+ before i)) (nth part i))
               (recur (inc i))
               false))))))

(defn- by-last-signal [parts]
  (reduce (fn [m part]
            (if (seq part)
              (let [k (peek part)]
                (assoc m k (conj (get m k []) part)))
              m))
          {} parts))

(defn- ends-in-any? [by-last word]
  (when-let [cands (when (seq word) (get by-last (peek word)))]
    (let [nc (count cands)]
      (loop [i 0]
        (if (= i nc)
          false
          (if (ends-in? word (nth cands i))
            true
            (recur (inc i))))))))

(defn- words-step [table ends by-last]
  (let [out (transient [])]
    (reduce
      (fn [_ [word at]]
        (when-let [edges (get table at)]
          (reduce-kv
            (fn [_ signal [to]]
              (when (not= to at)
                (let [w (conj word signal)]
                  (when-not (ends-in-any? by-last w)
                    (conj! out [w to]))))
              nil)
            nil edges))
        nil)
      nil ends)
    (persistent! out)))

(defn- words-from
  "All words of up to so many signals that led somewhere from a place, [[word place] ..], but for those that can be said
  shorter, as they have one of the `longer` in them."
  [table from most by-last]
  (loop [all [[[] from]] ends all left (long most)]
    (let [on (when (pos? left) (words-step table ends by-last))]
      (if (seq on) (recur (into all on) on (dec left)) [all ends]))))

(defn- add-meet!
  "Accumulates `share` into `met` for every pair `[u v]` in `words` meeting at the same place with total length `size`."
  [met share words ^long size]
  (let [by (reduce (fn [m [word to]]
                     (let [len (count word)
                           tm (get m to)
                           lv (get tm len)]
                       (assoc m to (assoc (or tm {}) len (conj (or lv []) word)))))
                   {} words)
        sh (double share)]
    (reduce-kv
      (fn [met _ by-len]
        (reduce-kv
          (fn [met longer-len us]
            (let [ll (long longer-len)]
              (if (<= size (* 2 ll))
                (if-let [vs (get by-len (- size ll))]
                  (reduce (fn [met v]
                            (reduce (fn [met u]
                                      (if (neg? (rules/simpler v u))
                                        (let [pair [u v]]
                                          (assoc met pair (+ sh (double (get met pair 0.0)))))
                                        met))
                                    met us))
                          met vs)
                  met)
                met)))
          met by-len))
      met by)))

(defn- says-more?
  "Whether two words say more than what is left of them without what they begin or end with alike: whether that led to two places from somewhere."
  [tables u v]
  (every? (fn [[u v]] (pos? (double (:other (compared tables u v)))))
          (when (and (seq u) (seq v)) (cond-> [] (= (peek u) (peek v)) (conj [(pop u) (pop v)]) (= (first u) (first v)) (conj [(subvec u 1) (subvec v 1)])))))

(defn- where-shown
  "What two words tell of each other `:where` some looks are shown, if they led to the same place with each of these and not
  with others, else nil. With a look they did if that was so more often than not, as a guess may have had the agent elsewhere
  once. One with which nobody saw both is not one of them."
  [tables {:keys [u v] :as one}]
  (let [both? (fn [end] (and (seq u) (seq v) (= (end u) (end v)))) with (fn [looks ends] (summed (mapv (fn [[share ends]] [share (filterv (comp looks peek first) ends)]) ends)))]
    (when-not (both? first)
      (let [ends (ended tables u v) mostly? (fn [look] (let [{:keys [same other]} (with #{look} ends)] (< (double other) (double same))))
            {same true other false} (group-by mostly? (distinct (map (comp peek first) (mapcat second ends)))) where (set same)]
        (when (and (seq same) (seq other) (or (not (both? peek)) (pos? (:other (with where (ended tables (pop u) (pop v)))))))
          (assoc (merge one (with where ends)) :where where))))))

(defn- worth-it?
  "Whether it might save about what it takes to say that two words of so many signals together lead to one place, if they did from
  so many places and each time one of so many looks that were `seen` was foreseen. It may be so many times `rarer`."
  [size n seen places & [rarer]] (< (- (at-least size n rarer) near) (* (double places) (Math/log (inc (double seen))))))

(defn- of-one-size
  "Which two words of so many signals together may lead to the same place, [{:u :v :where :same :other :tells} ..], those first
  that never did not, and of these those that did from the most places. `words` are those from each place, with the share of the
  guess. So many looks were `seen`, and if it is told how many `looks` there may be it is asked with which of them two words do."
  [tables words size n seen looks]
  (let [enough? (fn [places & [where]] (worth-it? size n seen places (when where (as-rare-with looks (count where)))))
        met (reduce (fn [met [share ws]] (add-meet! met share ws size)) {} words)
        ;; what changes nothing leads to no other place, so nothing meets there
        again (when (= size 3) (for [signal (distinct (mapcat keys (mapcat (comp vals second) tables)))] [[signal signal] [signal]]))]
    (->> (concat (filter (partial apply says-more? tables) (keys (filter (comp enough? val) met))) again)
         (mapcat (fn [[u v]] (let [one (assoc (compared tables u v) :u u :v v)] (cons one (when (and looks (pos? (long looks)) (not (as-told? one))) (some-> (where-shown tables one) list))))))
         (filter (fn [{:keys [same other where]}] (and (pos? (double same)) (enough? (/ (* (double same) (double same)) (+ (double same) (double other))) where))))
         (sort-by (fn [{:keys [u v same other]}] [other (- (double same)) (pr-str u v)])))))

(defn- to-ask
  "The rules that are asked for if two words led to the same place: that they do so everywhere. If one leads back that
  may be so wherever in it one begins, if nothing speaks against that, or in any order, as a `:word`."
  [tables {:keys [u v where] :as one}]
  (let [turned (rules/ways-round u)]
    (merge one (if (and (nil? where) (empty? v) (or (next turned) (apply = u)) (every? #(as-told? (compared tables % [])) turned)) {:word (vec (sort rules/by-name u)) :rules (vec (rules/back u))} {:rules [(rules/same u v (or where :all))]}))))

(defn- alike? "Whether two words lead to the same place by what is known to follow from some rules." [known u v] (let [to (fn [word] (:out (rules/worked-on known word plenty nil)))] (= (to u) (to v))))

(defn- with-all "What follows if some more rules hold, or without them if a signal would lead nowhere by that." [known more signals]
  (let [all (reduce #(rules/with-rule %1 %2 plenty) known more)] (if (some #(alike? all [%] []) signals) known all)))

(defn- follows-there?
  "Whether two words lead to one place by some rules wherever the looks are shown with which they did, by what each table tells that is shown on the way."
  [known tables {:keys [u v where]}]
  (every? (fn [[_ table]]
            (every? (fn [from] (or (nil? (both table from u v)) (alike? (rules/showing known (fn [word] (some-> (gone table from word) first peek hash-set))) u v)))
                    (cond->> (keys table) where (filter (comp where peek))))) tables))

(defn- ways-alike
  "Rules that may hold as two ways led to one place, [{:rules :word :same :other :tells} ..], and how many words were not
  gone on with, as there were too many. Those that follow from shorter ones that hold are left out. Words are as long as it
  could be worth to say so if two of them led to one place from wherever the agent was."
  [tables signals n seen & [looks]]
  (let [entries (vec (for [[share table] tables from (keys table)] [share table from]))
        places (reduce max 0 (map (comp count second) tables))]
    (loop [size 1 known (rules/ruleset nil) shown known found [] prev-longer nil prev-states nil]
      (let [longer-v (mapv :left (vals (:rewrites known)))
            by-last (by-last-signal longer-v)
            states (if (and prev-states (= longer-v prev-longer))
                     (mapv (fn [[_ table _] [all ends]]
                             (let [on (words-step table ends by-last)]
                               [(if (seq on) (into all on) all) on]))
                           entries prev-states)
                     (mapv (fn [[_ table from]] (words-from table from size by-last)) entries))
            words (mapv (fn [[share] [all]] [share all]) entries states)
            [known shown found] (reduce (fn [[known shown found :as so-far] {:keys [u v where] :as one}]
                                          (if (if where (follows-there? shown tables one) (alike? known u v)) so-far
                                              (let [{:keys [rules] :as one} (to-ask tables one) holds? (as-told? one)] [(if (and holds? (nil? where)) (with-all known rules signals) known) (if (and holds? (or where (not (follows-there? shown tables one)))) (with-all shown rules signals) shown) (conj found one)])))
                                        [known shown found] (of-one-size tables words size n seen looks))
            all (reduce + 0 (map (comp count second) words))
            longer-after (mapv :left (vals (:rewrites known)))
            by-last-after (if (= longer-after longer-v) by-last (by-last-signal longer-after))
            open (if (= longer-after longer-v)
                   (reduce + 0 (map (comp count second) states))
                   (let [short? (memoize (fn short? [word] (or (empty? word) (and (not (ends-in-any? by-last-after word)) (short? (pop word))))))]
                     (reduce + 0 (map (fn [[_ ends]] (count (filter (fn [[word]] (short? word)) ends))) states))))]
        (cond (or (zero? open) (not (worth-it? (inc size) n seen places))) [found 0]
              (< (long so-many-words) (+ (long all) (* (long n) (long open)))) [found open]
              :else (recur (inc size) known shown found longer-v states))))))

;; ------------------------------------------------------------ what is asked for

(def ^:private so-many-asked "How many of the rules that may hold are asked for at most, together with others." 20)
(def ^:private so-short "Of how many others a word is at most that is compared with one signal, by what a place shows." 3)
(def ^:private so-often "How often it is asked at most what one signal does as its place shows, each time by what was found before." 6)
(def ^:private at-once "How many of them are tried as the next one: those that tell most of what the ones before do not." 6)

(defonce ^:private made-of-cache (atom {}))

(defn- made-of
  "The topology of a frame by some forms of what may hold: `:words` lead back and no order of their signals matters, and
  `:rules` hold as they are."
  [forms]
  (let [rs (into [] (concat (compiler/in-any-order (mapcat :words forms)) (mapcat :rules forms)))
        k (set rs)]
    (or (get @made-of-cache k)
        (let [res (topology/by-rules nil rs plenty)]
          (swap! made-of-cache (fn [m] (assoc (if (> (count m) 2048) {} m) k res)))
          res))))

(defn- news "How much more something tells than was `told` by others." ^double [told {:keys [tells]}]
  (double (reduce-kv (fn [sum moment nats] (+ (double sum) (max 0.0 (- (double nats) (double (get told moment 0.0)))))) 0.0 tells)))
(defn- more-told "The same, less what it costs to say it." ^double [told {:keys [costs] :as one}] (- (news told one) (double costs)))
(defn- told-by "What some tell together, {moment nats}." [some] (reduce (partial merge-with max) {} (map :tells some)))

(defn- most-told "Those that tell most first, next to what was `told` by others, [[nats one] ..]." [told some]
  (sort-by (fn [[nats {:keys [forms]}]] [(- (Math/round (* 1.0e6 (double nats)))) (pr-str (map (juxt :words (comp (partial map (juxt :left :right)) :rules)) forms))]) (map (juxt (partial more-told told) identity) some)))

(defn- tables-of "Where signals led by each of some guesses, while a place showed the same (`led-from`): [[share table] ..]." [walk guesses]
  (mapv (fn [[share places]] [share (led-from (mapv first walk) (mapv (fn [place [_ look]] (when (some? place) [place look])) places walk))]) guesses))

(defn- may-hold
  "All that may be asked for, those first that seem to save most, [[{:forms :tells :costs} ..] left-out]: words without
  order that led back to what was shown (`led-back`), and any two that led to the same place (`ways-alike`), as far as
  the walk would have been less surprising by them. That is counted once for each moment, whichever of them tells it."
  [walk tables n & [looks]]
  (let [signals (mapv first walk) back (led-back walk) [alike left] (ways-alike tables (distinct (filter some? signals)) n (count (distinct (map second walk))) looks)
        by-places (map (fn [{:keys [u v word where rules same other tells]}]
                         {:costs (at-least (+ (count u) (count v)) n (when where (as-rare-with looks (count where)))) :forms (cond-> [] word (conj {:words [word]}) true (conj {:rules rules}))
                          :tells (merge-with max (get back word {}) (into {} (for [[moment share] tells] [moment (* (double share) (double (peek (walk moment))) (/ (double same) (+ (double same) (double other))))])))})
                       alike)
        by-looks (for [[word tells] (apply dissoc back (keep :word alike))] {:costs (at-least (count word) n) :forms [{:words [word]}] :tells tells})
        ;; what it takes to say them for sure is asked of twice as many as are asked for in the end
        [some others] (split-at (* 2 so-many-asked) (most-told {} (concat by-places by-looks))) [asked more] (split-at so-many-asked (most-told {} (map (fn [[_ {:keys [forms] :as one}]] (assoc one :costs (price [(topology/says (made-of [(peek forms)]))] n looks))) some)))]
    [(mapv peek asked) (+ (long left) (count (filter #(< (- near) (double (first %))) (concat more others))))]))

(defn- one-by-one
  "Some that may hold together, each time with one more of those `asked`, but for those by which a signal would lead
  nowhere: [[[one form] ..] ..], each in the `form` that is told."
  [gain form asked]
  (rest (reductions (fn [taken one] (let [with (conj taken [one (form (:forms one))])] (if (gain with) with taken))) [] asked)))

(defn- says-of? "Whether a form of what may hold names a signal." [{:keys [words rules]} signal] (boolean (some #(= signal %) (apply concat (concat words (mapcat (juxt :left :right) rules))))))

(defn- grown
  "What some save together, [[taken nats] ..], and then with one more of those `asked`, as long as that is more: one of the
  few that seem to tell most of what those before do not, in the first of its forms that saves more. If none does, all that is
  said of one signal may be said otherwise, `by-look`: [taken ..]. If that saves no more either, it may do so with one less."
  [gain by-look asked taken]
  (loop [taken taken best (or (gain taken) ##-Inf) all []]
    (let [others (map peek (most-told (told-by (map first taken)) (remove (fn [one] (some #(identical? one (first %)) taken)) asked)))
          better (fn [[_ most :as found] taken] (let [nats (gain taken)] (if (and nats (< (double most) (double nats))) [taken nats] found)))
          more (fn [found {:keys [forms] :as one}] (reduce (fn [_ form] (let [now (better found (conj taken [one form]))] (if (identical? now found) found (reduced now)))) found forms))
          less (when (next taken) (map (fn [one] (filterv #(not= one %) taken)) taken))
          found (fn [[with :as one]] (when with one))
          [with nats] (or (found (reduce more [nil best] (take at-once others))) (found (reduce better [nil best] (by-look taken))) (found (reduce better [nil best] less)))
          all (cond-> all (< ##-Inf (double best)) (conj [taken best]))]
      (if with (recur with nats all) all))))

(defn- in-short "The form in which some rules are told by as few and as short ones as can be, if there are coordinates." [{:keys [grid] :as known}]
  (if grid (let [{:keys [back guarded]} (topology/says known)] {:words back :rules (map (partial apply rules/same) guarded)}) {:rules (topology/rules-of known)}))

(defn- piecewise "What a form says, each piece as a form of its own, so that one may go or be said otherwise." [{:keys [words rules]}]
  (into (mapv #(hash-map :words [%]) words) (map #(hash-map :rules (vec %))) (vals (group-by :provenance rules))))

(defn- both-ways
  "The forms in which it is asked what may be held next to some rules: as they are, and as if no order mattered in what
  leads back. By the rules that are held two ways lead to two places unless they tell that it is one, so if an order seems
  to matter where it does not, nobody saw them meet."
  [{:keys [grid] :as known}]
  (let [{:keys [rules] :as as-held} (in-short known) back (:back (topology/says known))]
    (cond-> [as-held] (and (nil? grid) (seq back)) (conj {:words back :rules (remove (fn [{:keys [left right] :as rule}] (and (rules/everywhere? rule) (empty? right) (some #{(vec (sort rules/by-name left))} back))) rules)}))))

(defn- short-ways "The simplest word to each other place that so few signals lead to by some rules, wherever they are gone from." [known most]
  (loop [[[word at] & more] [[[] (topology/origin known)]] seen #{(topology/origin known)} words []]
    (if (or (nil? word) (= most (count word))) words
        (let [on (reduce (fn [on signal] (let [to (topology/leads known at signal)] (if (or (contains? #{nil :unknown} to) (seen to) (some #(= to (peek %)) on)) on (conj on [(conj word signal) to])))) [] (sort rules/by-name (:names known)))]
          (recur (into (vec more) on) (into seen (map peek) on) (into words (map first) on))))))

(defn- as-it-leads
  "What a signal may do as its place shows, by a walk that was read by rules that say nothing of it (`read-on`): [[rule ..] ..],
  each time with one more. Where the agent was when it gave the signal is told by the reading, and with that what is shown
  where a few others lead from there. If it saw the same more often than not when a look was shown, the signal may lead where they do
  with that look. The word that tells most of what was seen that way comes first, then the one that tells most with the looks that are left."
  [{:keys [known leads readings]} steps signal]
  (let [{:keys [been shows]} (apply max-key :nats readings)
        there (fn [at word] (get shows (reduce (fn [at one] (let [to (leads shows at one)] (if (contains? #{nil :unknown} to) (reduced nil) [(first at) to]))) at word)))
        given (group-by (comp :was peek) (filter (fn [[at {:keys [was look] :as step}]] (and at (= signal (:signal step)) (not= was look))) (map vector been (rest steps))))
        told (for [word (short-ways known so-short)]
               [word (into {} (for [[look some] given :let [{same true other false} (frequencies (keep (fn [[at {:keys [look]}]] (when-let [seen (there at word)] (= look seen))) some)) more (- (long (or same 0)) (long (or other 0)))] :when (pos? more)] [look more]))])]
    (loop [left (set (keys given)) some [] all []]
      (let [[most word with] (reduce (fn [[most :as best] [word by]] (let [with (select-keys by left) all (reduce + (vals with))] (if (< (long most) (long all)) [all word (set (keys with))] best))) [0 nil nil] told)]
        (if (zero? (long most)) all
            (let [some (conj some (rules/same [signal] word (if (= with (set (keys given))) :all with)))] (recur (reduce disj left with) some (conj all some))))))))

(defn- said-otherwise
  "What is said `beside` a signal and then of what that does as its place shows, so that it saves most, nil if nothing is told. What
  is said of the others tells where the agent was when it gave the signal, and so what that does, and then where it was after that. So
  it is asked again by what was found, each time by the best that was not asked by yet. `gain` tells what some forms save and `read` how
  the walk is read by them."
  [gain read steps beside signal]
  (loop [by beside found {} asked #{}]
    (let [asked (conj asked by) best (fn [some] (when (seq some) (key (apply max-key val some))))
          found (into found (for [some (as-it-leads (read by) steps signal) :let [with (conj beside {:rules some})] :when (not (contains? found with)) :let [nats (gain with)] :when nats] [with nats]))
          next (when (< (count asked) (long so-often)) (best (remove (comp asked key) found)))]
      (if next (recur next found asked) (best found)))))

(defn with-looks
  "Some rules with those that hold with some looks only said of others, `f` makes these out of a guard. One that is left with none is no rule."
  [known f]
  (if-not (topology/guarded? known) known
          (made-of [(update (in-short known) :rules (partial keep (fn [{:keys [guard left right] :as rule}] (if (rules/everywhere? rule) rule (when-let [looks (not-empty (f guard))] (rules/same left right looks))))))])))

(defn with-less
  "The rules of a frame, each time with a bit less said of them, but not without any: one of the words that lead back or one of
  the other rules is left out, also of those that hold with some looks only, or that no order matters."
  [{:keys [grid shape] :as known}]
  (let [{:keys [words rules] :as short} (in-short known) all (piecewise short) less (when (next all) (map (fn [one] (filterv #(not= one %) all)) all))]
    (into [] (comp (map made-of) (remove #(= shape (:shape %)))) (cond->> less grid (cons [{:rules (concat (mapcat rules/back words) rules)}])))))

(defn proposed
  "Rules that may make a walk [[signal look nats] ..] less surprising than it was by
  about as much as it takes to say them or more, [{:rules :gain} ..], best first.
  What is `held` by now is no news. They may hold in some places only. `n` is how many
  signals there are, and the `guesses` tell where the agent was, [[share [place ..]] ..], each
  as far as it is likely, or a place is what it shows. Rules that hold with some looks only are
  asked for if it is told how many `looks` there may be. How much seemed to save something and
  was not asked for is told as `:left-out` with what this is."
  [walk n held & [guesses looks]]
  (let [walk (vec walk) guesses (or guesses [[1.0 (mapv second walk)]]) steps (in-steps walk (peek (apply max-key first guesses))) held-says (mapv topology/says held) paid (price held-says n looks) worth (atom {}) made (memoize made-of)
        read-cache (volatile! {})
        read-for (fn [known owed?]
                   (let [k [(:shape known) (boolean owed?)]]
                     (or (get @read-cache k)
                         (let [r (reduce read-on (begun known owed?) steps)]
                           (vswap! read-cache assoc k r)
                           r))))
        ;; they come next to those that are held, or take the place of some, and then they have to tell what these told
        less (fn [known others owed?] (- (saved (read-for known owed?)) (- (price (conj others (topology/says known)) n looks) paid)))
        gain (fn [taken]
               (let [{:keys [shape names] :as known} (made (mapv peek taken))]
                 (when (every? names (distinct (mapcat (fn [{:keys [left right]}] (concat left right)) (topology/rules-of known))))
                   (or (get @worth shape)
                       (let [others (into [] (keep (fn [[one says]] (when-not (topology/may-replace? known one) says))) (map vector held held-says)) nats (cond-> (less known held-says false) (< (count others) (count held)) (max (less known others true)))]
                         (swap! worth assoc shape nats) nats)))))
        otherwise (memoize (partial said-otherwise #(gain (mapv (partial vector nil) %)) #(read-for (made %) true) steps))
        by-look (fn [taken]
                  (when (and looks (pos? (long looks)))
                    (let [named (fn [forms] (:names (made forms))) all (named (mapv peek taken))]
                      (for [signal (sort rules/by-name (distinct (keep first walk))) :let [beside (filterv #(not (says-of? (peek %) signal)) taken) forms (mapv peek beside)]
                            :when (and (seq beside) (= (disj all signal) (named forms))) :let [with (otherwise forms signal)] :when with]
                        (conj beside [{:tells {} :costs 0.0} (peek with)])))))
        tables (tables-of walk guesses) [asked left] (may-hold walk tables n looks) likely (take-while #(< (- near) (more-told {} %)) asked)
        stages (filter seq (mapcat #(one-by-one gain % likely) [first peek]))
        starts (concat (when (seq stages) [(apply max-key gain stages)]) (map (fn [one] [[one (first (:forms one))]]) (take 2 asked)) (map (fn [form] (mapv (partial vector {:tells {} :costs 0.0}) (piecewise form))) (mapcat both-ways held)))]
    (with-meta (->> (concat (map (juxt identity gain) stages) (mapcat (partial grown gain by-look asked) starts)) (filter #(< (- near) (double (second %)))) (sort-by (comp - second))
                    (reduce (fn [[all seen] [taken nats]] (let [{:keys [shape] :as known} (made [(in-short (made (mapv peek taken)))])] (if (contains? seen shape) [all seen] [(conj all {:rules known :gain nats}) (conj seen shape)]))) [[] (into #{} (map :shape) held)]) first)
      {:left-out left})))

;; ------------------------------------------------ which places have to do with each other

(defn price-of-ties
  "What it takes to say that so many signals have to do with another place, if there are `signals`
  and `places` to choose from. One is as rare to begin with as it takes to say which signal, given
  where, which other place, and if it does something there or asks for what is there. How often
  that is so by now, of all that might have been, makes one more as much cheaper."
  ^double [ties signals places]
  (let [ties (double ties) places (double places) all (max ties (* 2.0 (double signals) places (max 1.0 (dec places)))) rare (/ 1.0 (inc (* 8.0 all)))]
    (if (zero? ties) 0.0
        (- (Math/log (double (count tries)))
           (fe/log-sum-exp (mapv (fn [weight] (let [weight (* (double weight) all)] (fe/log-evidence-of ties all (* weight rare) (* weight (- 1.0 rare))))) tries))))))

(defn- returns
  "Each time the agent came back to a place, {place [[left found done] ..]}: what that showed when
  it left and when it came back, and what it did in between, {[place signal] times}. If a step
  leads to a place that is known, `:due`, and the agent is taken to be elsewhere, it may as well
  have come there and found it changed."
  [reading]
  (peek (reduce (fn [[was last done out] {:keys [signal at due shows]}]
                  (if (nil? signal) [[at] {at shows} {} out] ; nothing is known to have been before
                      (let [given [(first was) signal] done (reduce (fn [done place] (update-in done [place given] (fnil inc 0))) done (keys (apply dissoc last was))) now (cond-> [at] due (conj due))]
                        [now (merge last (zipmap now (repeat shows))) (apply dissoc done now)
                         (reduce (fn [out place] (if (and (contains? last place) (not-any? #{place} was)) (update out place (fnil conj []) [(last place) shows (get done place {})]) out)) out now)])))
                [[] {} {} {}] reading)))

(defn- led-to
  "What came of each signal by where it was given, what that showed and what the agent had,
  {[place signal look had] [[came shown] ..]}: where the agent was then, with what that shows if it
  is the same place, and what all others `shown` last, {place look}."
  [reading]
  (peek (reduce (fn [[last out] [{:keys [at shows had]} {:keys [signal] :as now}]]
                  (if (nil? signal) [{} out]
                      (let [last (assoc last at shows)] [last (update out [at signal shows had] (fnil conj []) [[(:at now) (when (= at (:at now)) (:shows now))] last])])))
                [{} {}] (partition 2 1 reading))))

(defn- surprising
  "How surprising what was found is by what was left, [[left found] ..], if it is one of `n`. That
  it stays is as likely to begin with as all else."
  ^double [ways n]
  (let [other (/ 0.5 (max 1.0 (dec (double n))))]
    (reduce + 0.0 (for [[left some] (group-by first ways) :let [came (frequencies (map second some))]]
                    (- (double (fe/rising 1.0 (count some))) (double (reduce + 0.0 (map (fn [[found times]] (fe/rising (if (= left found) 0.5 other) times)) came))))))))

(defn- doing
  "Which signals may do something at another place, [[saves [place signal] there] ..]. A place that
  shows something else when the agent comes back may have been changed by any signal it gave since.
  Those that tell when it did and when not are worth to be asked. How often such a signal came is
  asked up to once: what several did one after the other nobody saw."
  [reading]
  (for [[there came] (returns reading) :let [n (count (distinct (mapcat (partial take 2) came)))] :when (some (fn [[left found]] (not= left found)) came)
        done (distinct (mapcat (comp keys peek) came)) :let [some (filter #(< (long (get (peek %) done 0)) 2) came) [with without] ((juxt filter remove) #(contains? (peek %) done) some)]]
    [(- (surprising some n) (surprising with n) (surprising without n)) done there]))

(defn- asking
  "Which signals may ask for what another place shows, [[saves [place signal] there] ..]: if not the
  same comes of it each time, while all that is told there is the same, and it goes with that."
  [reading]
  (for [[[place signal] came] (led-to reading) :let [n (inc (count (distinct (map first came))))] :when (< 2 n)
        there (distinct (mapcat (comp keys second) came)) :when (and (not= there place) (next (distinct (map #(get (second %) there) came))))]
    [(- (surprising (map (fn [[out]] [nil out]) came) n) (surprising (map (fn [[out shown]] [(get shown there) out]) came) n)) [place signal] there]))

(defn- first-moments "When each of some was there first, {key moment}." [keyed] (reduce (fn [m [i key]] (if (or (nil? key) (contains? m key)) m (assoc m key i))) {} (map-indexed vector keyed)))
(defn- given-at "Where and which signal came after each moment, [[place signal] ..]." [reading] (map (fn [[{:keys [at]} {:keys [signal]}]] (when signal [at signal])) (partition 2 1 reading)))
(defn- by-place "A tie, told by moments, as [kind [place signal] there]." [reading [kind given there]] [kind [(:at (reading given)) (:signal (reading (inc (long given))))] (:at (reading there))])

(defn named
  "Ties by the first moments of all at which that signal was given there, and the agent was there, in
  order. By a `reading` two that say the same are the same then."
  [reading ties]
  (let [given (first-moments (given-at reading)) at (first-moments (map :at reading))] (vec (sort (distinct (map (fn [tie] (let [[kind here there] (by-place reading tie)] [kind (given here) (at there)])) ties))))))

(defn tied
  "Which places may have to do with each other, [[kind given there] ..], told by moments as the
  `:ties` of the frames are: the signal that came after a moment `:does` something where the agent
  was at another one, or it `:asks` for what is there. The one that saves most comes first. The
  `reading` has for each moment the :signal that led there, where that was, :at, or should have
  been, :due (`returns`), what it :shows and what the agent :had."
  [reading held]
  (let [first-at (first-moments (map :at reading)) first-given (first-moments (given-at reading)) held (into #{} (map (partial by-place reading)) held)]
    (map peek (sort-by (juxt (comp - first) peek)
                       (for [[kind all] [[:does (doing reading)] [:asks (asking reading)]] [saves given there] all :when (and (pos? (double saves)) (not (held [kind given there])))]
                         [saves [kind (first-given given) (first-at there)]])))))
