(ns holon.columns.rule-proposals
  "Which rules a frame may have, by what led back on the way. The rules are not
  given: words that led back to what was shown before may do so from everywhere in
  a frame, and that is worth to be asked if many ways lead to places that are known
  then. How much that saves is told by reading the walk by the rules.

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

(defn- in-an-order
  "Those rules that have to be said with their signals in an order: that a word leads back if one begins
  anywhere in it, but in no other order, and that two words lead to the same place, everywhere or with
  some of so many looks. Each as [kind size so-many-there-are and-so-many-times-rarer], for the looks."
  [{:keys [round same guarded]} n looks]
  (concat (for [word round :let [[kind many] (so-many-alike (map vector (rules/ways-round word)) n)]] [[:round kind] (count word) many 1.0])
          (for [[u v some] (concat same guarded) :let [[kind many] (so-many-alike (distinct [[u v] [v u]]) n) size (+ (count u) (count v))]]
            (if (nil? some) [[:same kind] size many 1.0]
                (let [ways (so-many-looks looks (count some))] [[:guarded kind (count some)] size (* (double many) ways) (* (inc (double looks)) ways)])))))

(def ^:private tries "After how many tries what came of them counts as much as what it takes to say a rule." [0.1 1.0 10.0 100.0])

(defn price
  "What it takes to say some sets of rules, as `topology/says` tells them, one for all frames
  that have it. Of the rules of a form that there are with so many signals, `n`,
  some hold in a frame and all others do not. How often one of that form does, nobody
  knows to begin with. Then it is as rare as it is long: that there is one more rule,
  how long both of its words are, and which signals are in them. If it holds with some looks only it
  is as much rarer as it takes to say which of all `looks` these are, any number of them being as likely
  as any other. The more of them held where they were tried, the less one more costs, and the more did
  not, the dearer it is.

  So it tells how much less likely these are than none, `-ln P(rules) / P(none)`, by odds that all sets of
  rules there may be share. To say some in full takes `-ln P(none)` more, less than half a nat for one
  frame. That is the same for all of them, also for none, so where two are compared it makes no difference."
  ^double [sets n & [looks]]
  (let [n (double n) as-rare (fn [size & [rarer]] (/ 1.0 (inc (* (double (or rarer 1.0)) (Math/pow 2.0 (+ 3.0 (double size))) (Math/pow n (double size)))))) [held pairs] (reduce (fn [[a b] {[held pairs] :either}] [(+ (long a) (long held)) (+ (long b) (long pairs))]) [0 0] sets)
        words (group-by (fn [word] (sort > (vals (frequencies word)))) (mapcat :back sets)) of-each (cons [held pairs (as-rare 4)] (map (fn [[_ [word :as words]]] [(count words) (* (count sets) (so-many word n)) (as-rare (count word))]) words))
        others (map (fn [[_ [[_ size many rarer] :as some]]] [(count some) (* (count sets) (double many)) (as-rare size rarer)]) (group-by first (mapcat #(in-an-order % n looks) sets)))]
    (if (empty? sets) 0.0
        (- (Math/log (double (count tries)))
           (fe/log-sum-exp (mapv (fn [weight] (reduce + 0.0 (map (fn [[held of rare]] (fe/log-evidence-of held of (* (double weight) (double rare)) (* (double weight) (- 1.0 (double rare))))) (concat of-each others)))) tries))))))

;; ------------------------------------------------------------- what led back

(def ^:private longest "Of how many signals a word is at most." 6)

(defn- parts-of
  "The words that a word without order is several times over: [:a :b] is there twice in [:a :a :b :b]."
  [word]
  (let [often (frequencies word) most (reduce min (vals often))]
    (for [times (range 2 (inc (long most))) :when (every? #(zero? (rem (long %) (long times))) (vals often))] (vec (mapcat (fn [[signal n]] (repeat (quot (long n) (long times)) signal)) (sort-by key rules/by-name often))))))

(defn- led-back
  "What led back to what was shown before, as words without order, those first that
  did so from the most places. `walk` is [[signal look nats] ..], without a signal
  where the agent found itself somewhere. A signal that changed nothing may have
  been blocked, so it does not count. What leads back if it is gone several times is
  no news where it does so at once: that it does not has to be seen there."
  [walk]
  (let [n (count walk)
        from (fn [so-far i]
               (let [look (second (walk i))]
                 (loop [k (inc (long i)) word [] was look so-far so-far]
                   (let [[signal to] (when (< k n) (walk k)) word (if (or (nil? signal) (= to was)) word (conj word signal))]
                     (if (or (nil? signal) (< (long longest) (count word)) (< 10 (- k (long i)))) so-far
                         (recur (inc k) word to (if (= to was) so-far (update-in so-far [(if (= to look) :back :away) (vec (sort rules/by-name word))] (fnil conj #{}) [look (first word)]))))))))
        {:keys [back away]} (reduce from {} (range n)) looks (fn [places] (into #{} (map first) places))
        back (reduce-kv (fn [m word places] (let [parts (map #(looks (get away %)) (parts-of word)) places (if (empty? parts) places (into #{} (filter (fn [[look]] (every? #(contains? % look) parts))) places))] (cond-> m (seq places) (assoc word places)))) {} back)]
    (->> back (remove #(apply = (key %))) (sort-by (fn [[word places]] [(- (/ (count places) (+ 1.0 (* 0.2 (count word))))) (count word)])) (mapv key))))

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
;; hold. That has to be said once for each way, and `:led` tells how many of these did not, and how many did.

(def ^:private few "How many readings are kept with the agent where the rules hold, and how many with it out of there." [32 6])
(def ^:private behind "How far one may be behind the best, in nats." 8.0)
(def ^:private near "How much too dear rules may look by what they save here and be asked still, in nats." 5.0)
(def ^:private ends "How often a signal that the rules name leads out, to begin with: so many of so many." [0.5 10.0])

(defn- at-new "The reading with the agent at a place that nothing is known of yet." [reading at look] (-> reading (assoc-in [:shows at] look) (update-in [:where look] (fnil conj #{}) at) (assoc :at at)))

(defn- begins
  "The reading if the rules hold from here on, in a part of its own. So this is a new
  place, for what that costs and not for what was paid."
  [known {:keys [apart asked] :as reading} {:keys [look nats looks]}]
  (let [part (inc (long apart)) often (/ (+ (double apart) 0.5) (double asked))]
    (-> (at-new reading [part (topology/origin known)] look) (assoc :apart part) (update :nats + (min 0.0 (+ (double nats) (Math/log (/ often (inc (double looks))))))))))

(defn- out-of
  "What a reading may be with the agent out of the places where the rules hold, now
  that it sees the look: out of them still, or at one that is known to show it."
  [{:keys [where] :as reading} look]
  (let [places (get where look) nats (- (double (:nats reading)) (Math/log (max 1.0 (double (count places)))))] (cons (-> reading (assoc :at nil) (update :asked inc)) (map #(assoc reading :at % :nats nats) places))))

(defn- begun "Before the first step." [known] {:known known :readings [{:at nil :nats 0.0 :shows {} :where {} :rows {} :led [0 0] :apart 0 :asked 0}]})

(defn- went-on
  "What a reading may be after a signal that the rules name. What came of it at the
  place before comes again, but for one time in ten. The first time it changes nothing
  as often as it does elsewhere, or leads to where the rules say. If nothing is known of
  that place it may show any look. Or they do not hold there, and then it is as
  surprising as it was. Else it is `nats` less than that."
  [known {:keys [at shows rows led] :as reading} {:keys [signal was look nats stay looks]}]
  (let [stay (double stay) row (get rows [at signal]) times (double (reduce + 0 (vals row))) to (when-let [to (topology/leads known (peek at) signal)] [(first at) to]) there (get shows to)
        [on out] led [few all] ends leaves (/ (+ (double out) (double few)) (+ (double on) (double out) (double all)))
        came (fn [what base] (-> reading (update :nats + (Math/log (/ (+ (double (get row what 0)) (* 0.1 (double base))) (+ times 0.1)))) (update-in [:rows [at signal] what] (fnil inc 0))
                                 (cond-> (and (zero? times) (not= what :stay)) (update-in [:led (if (= what :on) 0 1)] inc))))
        less #(update % :nats + (double nats)) went (* (- 1.0 stay) (- 1.0 leaves))]
    (concat (when (= look was) [(less (came :stay stay))])
            (cond (nil? to) nil
                  (nil? there) [(less (at-new (update (came :on went) :nats - (Math/log (inc (double looks)))) to look))]
                  (= look there) [(less (assoc (came :on went) :at to))])
            (when (not= look was) (out-of (came :out (* (- 1.0 stay) leaves)) look)))))

(defn- in-order "Readings, the one that saves most first." [readings] (sort-by (comp - :nats) readings))

(defn- best-ones
  "Readings that are worth to go on with, best first. Of those that have the agent at one
  place and know the same of others the best one is enough. Of those that have it out of
  the places where the rules hold each has to know more than those that are better."
  [readings]
  (let [sorted (in-order readings) best (double (:nats (first sorted))) {in true out false} (group-by (comp some? :at) (take-while #(< (- best (double (:nats %))) (double behind)) sorted)) [many some] few
        in (first (reduce (fn [[all seen] {:keys [at shows] :as reading}]
                            (let [key [at (count shows)] others (get seen key)] (if (some? (first (filter #(= shows %) others))) [all seen] [(conj all reading) (assoc seen key (conj (or others []) shows))])))
                          [[] {}] in))
        out (first (reduce (fn [[all most] {:keys [shows] :as reading}] (if (< (long most) (count shows)) [(conj all reading) (count shows)] [all most])) [[] -1] out))]
    (into (into [] (take many) in) (take some) out)))

(defn- read-on
  "All readings after one step: `signal` led from a place that showed `was` to one
  that shows `look`, for so many `nats` as all was held. `stay` is how often the
  signal changed nothing so far, `looks` how many there are. That the rules hold from
  here on is asked if no reading that has the agent at a known place is as good."
  [{:keys [known readings] :as so-far} {:keys [signal was look] :as step}]
  (let [next (into [] (mapcat (fn [{:keys [at] :as reading}]
                                (cond (and signal at (topology/names? known signal)) (went-on known reading step)
                                      (and signal (= look was)) [reading]
                                      :else (out-of reading look)))) readings)
        {[in] true [out] false} (update-vals (group-by (comp some? :at) next) in-order) fresh (when out (begins known out step))]
    (assoc so-far :readings (best-ones (cond-> next (and fresh (or (nil? in) (< (double (:nats in)) (double (:nats fresh))))) (conj fresh))))))

(defn- saved "How much less surprising a walk was by the rules." ^double [{:keys [readings]}] (double (reduce max (map :nats readings))))

(defn- in-steps
  "A walk [[signal look nats] ..] with what was known of each signal by then, for `read-on`.
  All looks are known from the start, as they were for what it cost."
  [walk]
  (let [looks (count (distinct (map second walk)))]
    (first (reduce (fn [[steps was rates] [signal look nats]]
                     (let [[same all] (get rates signal [0 0])]
                       [(conj steps {:signal signal :was was :look look :nats nats :stay (/ (+ 0.5 (double same)) (+ 1.0 (double all))) :looks looks}) look (cond-> rates signal (assoc signal [(if (= look was) (inc (long same)) same) (inc (long all))]))]))
                   [[] nil {}] walk))))

(defn proposed
  "Rules that may make a walk [[signal look nats] ..] less surprising than it was by
  about as much as it takes to say them or more, [{:rules :gain} ..], best first.
  What is `held` by now is no news. They may hold in some places only. `n` is how many
  signals there are."
  [walk n held]
  (let [walk (vec walk) steps (in-steps walk) words (vec (take 14 (led-back walk))) held-says (mapv topology/says held) paid (price held-says n)
        made (memoize (fn [words] (compiler/grid-of words))) worth (atom {})
        ;; what leads nowhere any more has lost its way, so these rules do not go together
        gain (fn [words]
               (let [grid (made (set words))]
                 (when (every? (set (keys (:moves grid))) (distinct (apply concat words)))
                   (or (get @worth grid) (let [nats (- (saved (reduce read-on (begun {:grid grid :names (set (keys (:moves grid)))}) steps)) (- (price (conj held-says (compiler/said-of words)) n) paid))] (swap! worth assoc grid nats) nats)))))
        ;; one word after the other, as long as that helps, and each stage of it: the last one may be one too many. What holds
        ;; in one frame may hold in another as well, and more
        more (fn [begun] (loop [said begun best (gain begun) all []]
                           (if (nil? best) all
                               (let [all (conj all [said best]) [with nats] (reduce (fn [[_ most :as found] word] (let [with (conj said word) nats (when-not (some #{word} said) (gain with))] (if (and nats (< (double most) (double nats))) [with nats] found))) [nil best] words)]
                                 (if with (recur with nats all) all)))))]
    (->> (mapcat more (concat (map vector (take 6 words)) (map :back held-says))) (filter #(< (- near) (double (second %)))) (sort-by (comp - second))
         (reduce (fn [[all seen] [words nats]] (let [grid (made (set words))] (if (contains? seen grid) [all seen] [(conj all [words nats]) (conj seen grid)]))) [[] (into #{} (map :shape) held)]) first
         (map (fn [[words nats]] {:rules (topology/by-rules nil (compiler/in-any-order (:back (compiler/said-of words))) 1000) :gain nats})))))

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
