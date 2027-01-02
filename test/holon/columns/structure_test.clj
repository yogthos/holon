(ns holon.columns.structure-test
  "What the core may hold, by the world model of #166: reference frames, where
  signals lead from one to another, the grid of a frame, what is at its places,
  and the agent, a pointer to one of them. If it holds anything else that is
  wrong, whatever it is called and whichever test it passes."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.column]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-memory :as memory]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.rng :as rng]))

(defn- words-in "All words in the names of a form, but not what it says in strings." [form]
  (into #{} (comp (filter #(or (symbol? %) (keyword? %))) (mapcat #(re-seq #"[a-z]+" (name %)))) (tree-seq coll? seq form)))

(deftest the-core-has-no-word-for-what-a-frame-is-of
  (doseq [file ["frame-memory" "frame-inference" "frame-filing" "frame-generative" "frame-api" "frame-rules" "grid-compiler" "frame-topology" "rule-proposals" "place-rules" "composition" "senses" "readings" "looks" "column"]
          :let [text (slurp (str "src/holon/columns/" (str/replace file "-" "_") ".clj")) core (the-ns (symbol (str "holon.columns." file)))]]
    (is (= [] (sort (filter #(re-matches #"(room|space|thing|object|door|stair|wall|floor|call|function|statement|power)s?" %) (words-in (binding [*ns* core] (read-string (str "[" text "\n]"))))))) file)))

;; --------------------------------------------------------------- two domains

(def ^:private walk {:a [0.0 1.0] :b [0.0 -1.0] :c [1.0 0.0] :d [-1.0 0.0]})

(def ^:private house
  ;; two rooms with stairs from [1 1] to [0 2], and a lamp at [0 1] of the first that :e turns on and off
  (let [rooms [(set (for [x (range 3) y (range 2)] [x y])) (set (for [x (range 2) y (range 3)] [x y]))]]
    {:from {:in 0 :at [0 0] :on 0} :signals [:a :b :c :d :e] :grid walk
     :see (fn [{:keys [in at on]}] (if (= [0 [0 1]] [in at]) [:lamp on] [in at]))
     :go (fn [{:keys [in at] :as w} signal]
           (if (= :e signal)
             (case [in at] [0 [0 1]] (update w :on #(- 1 %)) [0 [1 1]] (assoc w :in 1 :at [0 2]) [1 [0 2]] (assoc w :in 0 :at [1 1]) w)
             (let [to (mapv (comp long +) at (walk signal))] (if ((rooms in) to) (assoc w :at to) w))))}))

(def ^:private powers
  ;; x^m y^n, multiplied or divided by one of both
  {:from [0 0] :signals [:times-x :over-x :times-y :over-y] :grid {:times-x [1.0 0.0] :over-x [-1.0 0.0] :times-y [0.0 1.0] :over-y [0.0 -1.0]}
   :see identity
   :go (fn [[m n :as at] signal] (let [[m n :as to] (case signal :times-x [(inc m) n] :over-x [(dec m) n] :times-y [m (inc n)] :over-y [m (dec n)])] (if (and (<= 0 m 2) (<= 0 n 2)) to at)))})

(def ^:private pattern "What is sensed of something." (memoize (fn [seen] (vec (sort (rng/sample-indices (rng/make-rng (hash seen)) 150 10))))))

(defn- walked
  "The states along so many random signals from `state`, one for each."
  [{:keys [from signals see go]} state r steps]
  (loop [n 0 w from states [(frames/observe state nil (pattern (see from)))]]
    (if (= n steps) states
        (let [signal (nth signals (rng/next-int! r (count signals))) w (go w signal)]
          (recur (inc n) w (conj states (frames/observe (peek states) signal (pattern (see w)))))))))

(defn- rng-after
  "An RNG from `seed` advanced by `n` draws of `(rng/next-int! r bound)`."
  [seed bound n]
  (let [r (rng/make-rng seed)]
    (dotimes [_ n] (rng/next-int! r bound))
    r))

(def ^:private walked-64
  "Memoized 64-step walk from `frames/nothing` with `:rulesets [(ruled/by-moves moves)] :next-fit 1000000`."
  (memoize (fn [domain moves seed]
             (let [start (assoc frames/nothing :rulesets [(ruled/by-moves moves)] :next-fit 1000000)]
               (walked domain start (rng/make-rng seed) 64)))))

;; The same two, but the agent shows something itself, a `:sign` that one signal changes wherever it is: the
;; lamp is one that it carries, and what is written of a number may be the number or what is missing to nothing
(def ^:private carrying {"house" (assoc house :see (juxt :in :at) :changes :e) "powers" (assoc powers :changes :turn)})

(defn- walked-with-from
  "Continues `walked-with` from step `n0`, world state `w0`, and `states0`."
  [{:keys [signals see go changes]} r steps missing n0 w0 states0]
  (let [signals (vec (distinct (conj signals changes)))
        go (fn [[at on] signal] [(if (= :turn signal) at (go at signal)) (if (= changes signal) (- 1 on) on)])
        seen (fn [state signal [at on] n] (:state (frames/observe-transition state {:signal signal :shows (reduce dissoc {:look (pattern (see at)) :sign (pattern [:sign on])} (get missing n))} {})))]
    (loop [n n0 w w0 states states0]
      (if (= n steps) states
          (let [signal (when-not (= n (quot (* 2 steps) 3)) (nth signals (rng/next-int! r (count signals)))) w (if signal (go w signal) w)]
            (recur (inc n) w (conj states (seen (peek states) signal w (inc n)))))))))

(defn- walked-with
  "As `walked`, by one that carries something. After two thirds of the way it finds itself where it is.
  `missing` has which of the senses tell nothing after so many steps, {n #{sense ..}}."
  [{:keys [from see] :as domain} state r steps & [missing]]
  (let [seen0 (:state (frames/observe-transition state {:signal nil :shows (reduce dissoc {:look (pattern (see from)) :sign (pattern [:sign 0])} (get missing 0))} {}))]
    (walked-with-from domain r steps missing 0 [from 0] [seen0])))

(def ^:private walked-with-prefix-33
  "Memoized 33-step prefix (before the two-thirds break at 33 for 50-step or 42 for 64-step runs) with `:enough 64`."
  (memoize (fn [{:keys [from signals see go changes grid]} seed]
             (let [signals (vec (distinct (conj signals changes)))
                   go (fn [[at on] signal] [(if (= :turn signal) at (go at signal)) (if (= changes signal) (- 1 on) on)])
                   seen (fn [state signal [at on]] (:state (frames/observe-transition state {:signal signal :shows {:look (pattern (see at)) :sign (pattern [:sign on])}} {})))
                   state (assoc frames/nothing :rulesets [(ruled/by-moves grid)] :next-fit 1000000 :enough 64)
                   r (rng/make-rng seed)]
               (loop [n 0 w [from 0] states [(seen state nil [from 0])]]
                 (if (= n 33)
                   [w states (count signals)]
                   (let [signal (nth signals (rng/next-int! r (count signals))) w (go w signal)]
                     (recur (inc n) w (conj states (seen (peek states) signal w))))))))))

(defn- walked-with-enough-64 [domain seed steps]
  (let [[w33 states33 n-sigs] (walked-with-prefix-33 domain seed)]
    (walked-with-from domain (rng-after seed n-sigs 33) steps nil 33 w33 states33)))

;; Places that look the same, in both domains. A ring of four rooms, two of them alike, and numbers of which only
;; the square is seen, modulo 5, so that 1 looks like 4 and 2 like 3
(def ^:private ring {:from 0 :signals [:on :back] :grid {:on [1.0] :back [-1.0]} :see [:a :b :a :c] :go (fn [at signal] (mod (+ at (case signal :on 1 :back 3)) 4))})
(def ^:private squares {:from 1 :signals [:next :double] :see #(mod (* % %) 5) :go (fn [x signal] (mod (case signal :next (inc x) :double (* 2 x)) 5))})

;; ------------------------------------------------------------ what is allowed

(def ^:private place-by? "A place is what the rules of its frame make of the way there." (memoize (fn [known at] (and (vector? at) (= at (topology/again known known at 1000))))))

(defn- strange
  "All that a state holds and that is not allowed, [what, that]."
  [{:keys [memory before rulesets held guesses best here its-own others given-up ties asked left-out log visit moments shares filed against gone apart ways outcomes trail kept] :as state}]
  (let [before (:memory before) word? (fn [word] (and (vector? word) (every? some? word)))
        ;; rules only say of words of signals that they lead to the same place, and where that holds
        rules? (fn [known frame] (every? (fn [{:keys [frame-id guard left right provenance] :as rule}] (and (= #{:frame-id :guard :left :right :provenance} (set (keys rule))) (= frame frame-id) (or (= :all guard) (set? guard)) (word? left) (word? right) (set? provenance))) (topology/rules-of known)))
        place? place-by?
        ;; it lies with its origin on that, or at a place, and if its signals are called otherwise there it is told what they are, by its own rules
        lies? (fn [known by] (or (nil? by) (place? known by)
                                 (and (map? by) (= #{:source :origin :signals} (set (keys by))) (place? known (:origin by)) (rules? (:source by) (topology/whose (:source by))) (= (set (keys (:signals by))) (:names (:source by))) (every? (:names known) (vals (:signals by))))))
        piece? (fn [key] (and (vector? key) (= 2 (count key)) (every? int? key)))
        by-now (fn [frames] (into (set (keys (:rows best))) (for [[id {:keys [table]}] frames at (keys table)] [id at]))) ; places of frames that are filed, and those of this visit
        look? (if (senses/several? state)
                #(and (map? %) (seq %) (every? (:senses state) (keys %)) (every? int? (vals %)))
                int?)
        leads? (fn [{:keys [frames where]}] (fn [out] (or (look? out) (= :step out) (and (vector? out) (= 3 (count out)) (= :to (first out)) (piece? (second out)) (place? (get-in frames [(first (where (second out))) :rules]) (peek out))))))
        ;; places have to do with each other by a signal that was given at one of them, and the other is named by a moment when the agent was there
        moment? (fn [m] (and (int? m) (<= 0 m))) tied? (fn [kind i m] (some #(and (= kind (first %)) (= m (nth % i))) ties))
        did? (fn [signal] (and (vector? signal) (next signal) (= ::place/from (first signal)) (every? #(or (= ::place/unseen %) (tied? :does 1 %)) (rest signal)))) ; what a signal did that was given elsewhere, or there but in the dark, or some of them together
        asks? (fn [sense] (and (vector? sense) (= 2 (count sense)) (= ::place/there (first sense)) (tied? :asks 2 (second sense)))) ; what another place showed then
        since? (fn [look? was] (and (map? was) (= #{:was :since} (set (keys was))) (or (nil? (:was was)) (look? (:was was))) (seq (:since was)) (every? #(and (did? %) (not (place/several? [nil %]))) (:since was)))) ; how a place was left, and what came there since
        ;; what a place is taken to show after some of that, as what each of these signals did there. No row has it, and nothing is said of a place that was seen since. It is not told what for if the agent was there in the dark
        dark? (fn [{:keys [way]}] (boolean (some nil? way))) ; what was told there may not be so, that is for each guess to say
        supposed? (fn [{:keys [last] :as guess} place [look n so-far :as it]]
                    (and (= 3 (count it)) (every? #(or (int? %) (= :other %) (and (map? %) (seq %) (every? (:senses state) (keys %)) (every? (fn [v] (or (int? v) (= :other v))) (vals %)))) (cons look (map peek so-far))) (nat-int? n) (<= n (count (place/since (last place)))) (if (seq so-far) (= look (peek (peek so-far))) (dark? guess))
                         (every? (fn [[[was signal :as row]]] (and (= 2 (count row)) (if (= ::place/first signal) (nil? was) (did? signal)))) so-far)))
        ;; what the agent shows by those senses that are its own, or by some of them
        had? (fn [had] (and (map? had) (seq had) (every? (fn [[sense look]] (and (or (its-own sense) (asks? sense) (and (vector? sense) (= ::place/now (first sense)) (its-own (second sense)))) (int? look))) had)))
        ;; a row tells what came of a signal while a look was shown and the agent had something, or what is shown when the agent comes for the first time or, in a piece, when it ends
        row? (fn [out? ends] (fn [[[look signal had :as row] outs]]
                               (and (or (= 2 (count row)) (and (= 3 (count row)) (had? had))) (seq outs) (every? pos-int? (vals outs))
                                    (cond (place/brings? row) ; what a signal brought where a look was shown, any of what came so far
                                          (let [[there what] look] (and (look? there) (every? #(and (int? %) (< -1 % (count (get-in outcomes [what :values])))) (keys outs))))
                                          (vector? look) ; what a signal did to what the agent shows, where a look was shown
                                          (let [[there sense was] look] (and (= 3 (count look)) (look? there) (had? {sense was}) (not (contains? had sense)) (every? int? (keys outs))))
                                          (vector? signal) (and (did? signal) (or (look? look) (place/never-seen? row)) (every? look? (keys outs))) ; one from elsewhere changes what a place shows, also before the agent saw it in that visit, and leads nobody away
                                          (= [nil ::place/left] row) (and (contains? ends row) (every? #(or (nil? %) (look? %) (since? look? %)) (keys outs))) ; nil if nobody saw what became of it
                                          :else (and (or (look? look) (contains? ends row)) (every? out? (keys outs)))))))
        ;; each frame has rules of its own
        frame? (fn [id frame] (and (map? frame) (= #{:table :size :looks :rules} (disj (set (keys frame)) :at)) (= id (topology/whose (:rules frame))) (rules? (:rules frame) id)))]
    (concat
     (for [key (keys state) :when (not (#{:memory ; frames, each with its links and its rules
                                          :rulesets :held ; which rules a new one may begin with, and which of them some frame has
                                          :guesses :best :here :before :usual ; where the agent is, as far as that is known
                                          :its-own :hints :told ; which senses tell of the agent itself
                                          :ties ; which places have to do with each other
                                          :others :given-up ; all this by other ways to explain what was sensed, and which are not followed any more
                                          :shares :filed :against :gone :apart ; what each visit that is over may have been, and what it is taken for here and by the others
                                          :asked :ways :enough :left-out :unread ; how much is asked for at a time and followed, by how many guesses, and how much is not
                                          :outcomes ; what signals brought
                                          :cells ; what places are called
                                          :kept ; all this as it was before, if this visit is only followed
                                          :senses :looks :soft :log :moments :trail :parts :visit :again :next-fit :surprise :hindsight :most} key))] ; what was sensed and where, and clocks
       ["not told of the memory" key])
     (for [[moment by-s] (:soft state) [sense cands] by-s
           :when (not (and (nat-int? moment) (< moment (count log)) (contains? (:senses state) sense)
                           (map? cands) (next cands) (every? int? (keys cands))
                           (< (abs (- 1.0 (reduce + 0.0 (vals cands)))) 1.0e-6)))]
       ["not soft looks" moment sense cands])
     ;; what only some senses told, of a moment of this visit of which the trail tells no look
     (for [[moment part :as it] (:parts state) :when (not (and (< -1 moment (count trail)) (nil? (second (nth trail moment))) (seq part) (every? (fn [[sense look]] (and ((:senses state) sense) (not (its-own sense)) (int? look))) part)))] ["no part" it])
     (for [known (concat rulesets held) :when (not (rules? known nil))] ["no rules" known])
     (for [[what {:keys [numbers values]}] outcomes :when (not (and (seq values) (= numbers (into {} (map-indexed (fn [n value] [value n])) values))))] ["not told by numbers" what numbers values])
     (for [[kind given there :as tie] ties :when (not (and (vector? tie) (= 3 (count tie)) (#{:does :asks} kind) (moment? given) (moment? there)))] ["ties no places" tie])
     (when-not (and (= #{:rules :ties :readings :views} (set (keys asked))) (every? #(or (= :all %) (nat-int? %)) (cons ways (vals asked))) (every? (fn [[what n]] (and (#{:rules :ties :readings :views} what) (nat-int? n))) left-out)) [["no numbers" asked ways left-out]])
     ;; a visit that is over may have been at other places. Each reading of it tells where the agent was at each moment, by a frame and a place there, both named by a moment when it was at them, and all of them are as likely together as one
     ;; where it was in the dark is not told
     (let [spans (frequencies (take (count moments) (rest (reductions (fn [visit [signal]] (if signal visit (inc (long visit)))) -1 log)))) seen? (mapv (fn [[_ _ looks]] (some? (second (senses/as-view state looks)))) log)
           reading? (fn [visit reading] (and (vector? reading) (= (spans visit) (count reading)) (every? (fn [[frame at :as place]] (or (nil? place) (and (= 2 (count place)) (moment? frame) (moment? at) (<= frame at (dec (count log)))))) reading)))]
       (concat
        (when-not (and (vector? shares) (= visit (count shares) (count spans)) (<= 0.0 apart)) [["not told of each visit once" visit (count shares) apart]])
        (for [[moment at seen] (map vector (range) moments seen?) :when (and at (not seen))] ["it was not seen where, and yet told" moment at]) ; if it was seen it may not have been so
        (for [[visit [reading]] (map vector (range) shares) :when (not-every? true? (map (fn [place seen] (or seen (nil? place))) reading (drop (reduce + 0 (map spans (range visit))) seen?)))] ["read otherwise than it was sensed" visit])
        (for [[visit [is may-be]] (map vector (range) shares) :when (not (and (contains? may-be is) (every? #(reading? visit %) (keys may-be)) (every? #(<= 0.0 %) (vals may-be)) (< (abs (- 1.0 (reduce + (map #(Math/exp (- (double %))) (vals may-be))))) 1.0e-6)))] ["not what a visit may have been" visit])
        (for [[visit is] filed :when (not (and (reading? visit is) (= is (first (get shares visit)))))] ["is not taken for what is told" visit])
        (for [[visit readings] (concat against gone) [reading x] readings :when (not (and (reading? visit reading) (not= reading (first (get shares visit))) (number? x) (<= 0 x)))] ["is no other reading of it" visit])))
     ;; each way to explain what was sensed is there once, and has no others in it. Of those that are not followed it is known how much dearer they were, and when
     (let [ways (map (juxt :its-own :ties (comp (partial mapv first) :shares)) (cons state others))]
       (for [[what so?] {"a way is there twice" (apply distinct? ways) "a way is followed and given up" (not-any? #(contains? given-up (pop %)) ways) "others in others" (every? (comp empty? :others) others) "not all know the same" (apply = (map #(select-keys % [:most :asked :ways :hints :next-fit :given-up]) (cons state others)))
                         "not known what for" (every? (fn [[[own ties :as way] [nats moment]]] (and (= 2 (count way)) (set? own) (vector? ties) (<= 0.0 nats) (< -1 moment (count log)))) given-up)} :when (not so?)] [what ways given-up]))
     (for [{:keys [frames with where size] :as memory} [memory before]
           :let [places (by-now frames) leads? (leads? memory) place? (fn [id at] (place? (get-in frames [id :rules]) at))]
           it (concat (for [key (keys memory) :when (not (#{:frames :with :where :next :size :alike :along :doubts :by-chance :goes-by :by-sharp :sense-order :guarded :news} key))] ["not a part of a memory" key])
                      (when-let [ord (:sense-order memory)]
                        (when-not (and (vector? ord) (every? #(contains? (:senses state) %) ord) (or (empty? ord) (apply distinct? ord)))
                          [["not a sense order" ord]]))
                      (for [[what doubts] (:by-chance memory) :when (not (and (contains? outcomes what) (< (abs (- 1.0 (reduce + doubts))) 1.0e-9)))] ["is by chance, and never came" what doubts])
                      (for [[sense ways] (:goes-by memory) :when (not (and (contains? (:senses state) sense) (every? #(or (nil? %) (= :any %) (contains? (:senses state) %)) (keys ways)) (< (abs (- 1.0 (reduce + (vals ways)))) 1.0e-6)))] ["goes by no sense" sense ways])
                      (for [[pair ws] (:by-sharp memory) :when (not (and (= 2 (count pair)) (every? #(contains? (:senses state) %) pair) (< (abs (- 1.0 (reduce + ws))) 1.0e-6)))] ["sharp of no senses" pair ws])
                      (for [[id frame] frames :when (not (and (int? id) (frame? id frame)))] ["not like the other frames" id (keys frame)])
                      (for [[id {:keys [table]}] frames at (keys table) :when (not (place? id at))] ["not a place" id at])
                      (for [[id {:keys [table]}] frames [at rows] table row rows :when (not ((row? #(or (= :out %) (leads? %)) #{[nil ::place/first]}) row))] ["leads to no place" id at row])
                      (for [[key [id shift piece]] where :let [known (get-in frames [id :rules])]
                            it (concat (when-not (or (piece? key) (places key)) [["stands at no place" key]])
                                       (when-not (and (contains? frames id) (lies? known shift) (every? #(place-by? (topology/rules-in known shift) %) (keys piece))) [["is of no frame, or does not lie in it" key id shift]])
                                       (for [[at rows] piece row rows :when (not ((if (piece? key) (row? leads? #{[nil ::place/first] [nil ::place/left]}) (row? #(or (look? %) (= :out %)) #{[nil ::place/first]})) row))] ["leads to no place" key at row]))]
                        it)
                      (let [many (reduce (fn [m [key [id]]] (-> m (update-in [id (if (piece? key) :met :stands)] (fnil inc 0)))) {} where)]
                        (concat (when-not (= many (update-vals frames :size)) [["counted wrong" many (update-vals frames :size)]])
                                (when-not (= (apply merge-with + {} (vals many)) (into {} (remove (comp zero? val)) size)) [["counted wrong in all" size]])))
                      (let [stand (reduce (fn [m [key [id]]] (if (piece? key) m (update m id (fnil conj #{}) key))) {} where)] (when-not (= stand (into {} (keep (fn [[id {:keys [at]}]] (when at [id at]))) frames)) [["does not stand where it is said to" stand]]))
                      (let [shown (reduce (fn [m [id {:keys [looks]}]] (reduce (fn [m k] (update m k (fnil conj #{}) id)) m (mapcat senses/keys-of (mapcat val looks)))) {} frames)] (when-not (= shown with) [["found by a look that it does not show" (remove (set shown) with)]])))]
       it)
     ;; a guess is a way through frames, what it told, and what it is worth
     (for [guess guesses key (keys guess) :when (not (#{:frame :at :own :pieces :rows :last :places :sizes :way :said :open :usual :cost :prior :foretold :supposed :mine :as} key))] ["not told of a way" key])
     (for [guess guesses [[m s] v] (:as guess) :when (not (and (nat-int? m) (contains? (:senses state) s) (int? v)))] ["not as a look" [m s] v])
     ;; what several signals did together is not what is usual for any of them
     (for [by (mapcat (comp keys :usual) (list* state before guesses)) :when (and (vector? by) (place/several? [nil (first by)]))] ["is usual for none" by])
     ;; what its places showed when they were seen last, with what was done since, and what some of them are taken to show by now
     (for [{:keys [last supposed] :as guess} guesses [what all so?] [[:last last (fn [place was] (or (look? was) (since? (if (get supposed place) #(or (nil? %) (look? %)) look?) was)))] [:supposed supposed (partial supposed? guess)]]
           [[frame at :as place] x] all :when (not (and (= 2 (count place)) (place? (@#'memory/rules-of state frame) at) (so? place x)))] ["is not of a place" what place x])
     ;; the agent is at a place of a frame, one that is filed or one of its way
     (for [{:keys [frame at own pieces]} guesses :let [known (@#'memory/rules-of state frame)] :when (not (and (place? known at) (= at (topology/on known own (peek (peek pieces)))) (every? (fn [[id _ by]] (lies? (@#'memory/rules-of state id) by)) pieces) (or (contains? (:frames memory) frame) (and (vector? frame) (some #(= frame (first %)) pieces)))))] ["the agent is at no place" frame at])
     (mapcat strange others)
     (let [{:keys [ids loose ways led] :as cells} (:cells state) all (topology/all-ids cells)]
       (for [[what so?] {"a number is given twice" (or (empty? all) (apply distinct? all)) "no moment, and nothing leads there" (every? #(or (contains? ways %) (< -1 % (count log))) all)
                         "a way of no number" (every? (fn [[id [from way]]] (and (<= (- led) id -1) (some #{id} all) (int? from) (vector? way))) ways) "others call it otherwise" (every? #(= cells (:cells %)) others)} :when (not so?)] [what cells]))
     (for [state (cons kept others) :when (:kept state)] ["kept in what is one of several, or kept itself" (:kept state)])
     (when kept (strange kept))
     (when-let [[key at] here] (when-not (place? (get-in memory [:frames (first (get-in memory [:where key])) :rules]) at) [["the agent was at no place" here]])))))

(def ^:private ended @#'filing/ended)

(defn- of-pieces
  "Whether all that is filed says what was sensed, no more and no less, and in the
  order it came: [what, that] for all that is not so."
  [{:keys [memory log] :as state}]
  (let [{:keys [frames where]} memory met (into {} (filter (comp int? peek key)) where)
        ;; which pieces of a visit were at a place of a frame, [frame place] {visit [[k rows] ..]}, in the order they came
        been (reduce (fn [m [[v k] [id shift piece]]] (reduce-kv (fn [m at rows] (update-in m [[id (topology/on (get-in frames [id :rules]) at shift)] v] (fnil conj (sorted-map)) [k rows])) m piece)) {} met)
        told (into {} (for [[[id at] _] been] [[id at] (get-in frames [id :table at])]))
        ;; what the place showed at each moment, and what the agent did, that is told by rows of their own, where it was seen from what that came
        seen (map #(rest (senses/as-view state (nth % 2))) log) looks (dissoc (frequencies (map first seen)) nil) steps (for [[[was had] [signal _ _ brought] [look gets]] (map vector seen (rest log) (rest seen)) :when (and signal was)] {:signal signal :had had :look look :gets gets :brought brought})
        dark-returns (dissoc (frequencies (for [[was [signal] [look]] (map vector (map first seen) (rest log) (rest seen)) :when (and signal (nil? was) look)] look)) nil)
        look-out? (if (senses/several? state) map? int?)
        own (frequencies (for [{:keys [had gets]} steps [sense :as shown] gets :when (contains? had sense)] shown))
        {gets 3 brings 2 outs nil} (group-by (fn [[[look]]] (when (vector? look) (count look))) (for [[_ rows] told [row outs] rows [out n] outs] [row out n]))
        counted (reduce (fn [m [_ out n]] (if (look-out? out) (update m out (fnil + 0) n) m)) {} outs)
        led (filter :look steps)]
    (concat
     (for [[place visits] been :let [n (reduce + 0 (vals (get-in told [place [nil ::place/first]])))] :when (not= n (count visits))] ["came for the first time more or less than once in a visit" place n (count visits)])
     (when-not (and (every? (fn [[l n]] (<= (long n) (long (get looks l 0)))) counted)
                    (every? (fn [[l n]] (<= (- (long n) (long (get counted l 0))) (long (get dark-returns l 0)))) looks))
       [["a look is told twice or not at all" looks counted dark-returns]])
     (when-not (= own (reduce (fn [m [[[_ sense]] out n]] (update m [sense out] (fnil + 0) n)) {} gets)) [["what the agent shows is told twice or not at all" own]])
     (when-not (= (frequencies (for [{:keys [signal brought]} steps it brought] [signal it])) (reduce (fn [m [[[_ what] signal] out n]] (update m [signal [what out]] (fnil + 0) n)) {} brings)) [["what a signal brought is told twice or not at all"]])
     (when-not (= (count led) (reduce + 0 (for [[[_ signal] _ n] outs :when (not (or (contains? #{nil ::place/first} signal) (place/from? signal)))] n))) [["a signal is told twice or not at all"]])
     ;; what a place showed when the agent came back is told by how it was left, and by what was done there since
     (for [[place visits] been [visit pieces] visits [[_ before] [k rows]] (partition 2 1 pieces)
           :let [was (key (first (get before [nil ::place/left]))) came (key (first (get rows [nil ::place/first])))] :when (and (not (place/unseen? (place/coming was))) (not (pos? (get-in told [place (place/coming was) came] 0))))] ["not told by how it was left" place visit k was came]))))

(deftest all-that-is-known-is-frames
  (doseq [[name {:keys [grid] :as domain}] {"house" house "powers" powers} [way moves] {"by its grid" grid "by links alone" {}}]
    (testing (str name " " way)
      (let [first-time (subvec (walked-64 domain moves 1) 0 41)
            again (walked domain (peek first-time) (rng-after 1 (count (:signals domain)) 40) 25)
            all (concat first-time again)]
        (is (= [] (into [] (comp (mapcat strange) (take 3)) all)) "on the way")
        (is (= [] (take 3 (strange (@#'filing/ended (peek again))))) "and when a visit is over")
        (is (= #{:met :stands} (into #{} (mapcat (comp keys :size)) (vals (get-in (@#'filing/ended (peek again)) [:memory :frames])))) "what the agent has been in, and what stands somewhere")))))

;; ------------------------------------------------- whose the rules are

(deftest that-the-agent-shows-something-itself-adds-no-other-kind
  (doseq [[name domain] carrying]
    (testing name
      (let [states (walked-with-enough-64 domain 1 50)]
        (is (= [] (into [] (comp (mapcat strange) (take 3)) states)) "on the way")
        (is (= [] (take 3 (strange (@#'filing/ended (peek states))))) "and when a visit is over")
        (is (= #{#{} #{:sign} #{:look}} (into #{} (mapcat (fn [{:keys [its-own others]}] (cons its-own (map :its-own others)))) states)) "each way to take it was one of those")
        (is (= #{:sign} (:its-own (peek states))))))))

(def ^:private now-and-then "When which of the two senses told nothing: both, for two steps, at the beginning of a visit and at its end, or only one of them."
  {5 #{:look :sign} 6 #{:look :sign} 11 #{:look} 12 #{:look} 15 #{:sign} 20 #{:look :sign} 21 #{:look :sign} 25 #{:look :sign} 26 #{:look} 30 #{:look :sign}})

(deftest who-is-in-the-dark-holds-nothing-else
  ;; the agent goes on where nobody sees it. That adds no place that was not seen, and nothing that tells of the dark but that something was done there
  (doseq [[name {:keys [grid] :as domain}] carrying]
    (testing name
      (let [states (walked-with domain (assoc frames/nothing :rulesets [(ruled/by-moves grid)] :next-fit 1000000) (rng/make-rng 1) 30 now-and-then) over (@#'filing/ended (peek states))]
        (is (= [] (into [] (comp (mapcat strange) (take 3)) states)) "on the way")
        (is (= [] (take 3 (strange over))) "and when a visit is over")
        (is (= [] (take 3 (of-pieces over))) "what was seen is told once")
        (is (some #(= #{:sign} (:its-own %)) (cons over (:others over))) "the agent-own view stays live")))))

(deftest each-frame-has-rules-of-its-own
  (doseq [[name {:keys [grid] :as domain} signal more] [["house" house :a [[:a :a] []]] ["powers" powers :times-x [[:times-x :times-x] []]]]]
    (testing name
      (let [known (ruled/by-moves grid) state (@#'filing/ended (nth (walked-64 domain grid 1) 60)) all (get-in state [:memory :frames])
            ids (map key (filter (comp :met :size val) all)) [id] ids [left right] more
            other (update-in state [:memory :frames id :rules] topology/with-rule {:frame-id id :left left :right right :provenance #{:more}} 1000)]
        (is (seq ids))
        (is (= (count all) (count (distinct (map (comp topology/whose :rules val) all)))) "not two have the same")
        (is (nil? (topology/whose known)) "what it began with is no one's")
        (is (every? #(= id (:frame-id %)) (topology/rules-of (get-in all [id :rules]))))
        (testing "what one learns no other one knows, nor what it began with"
          (is (not= (get-in all [id :rules :shape]) (get-in other [:memory :frames id :rules :shape])))
          (is (= (dissoc all id) (dissoc (get-in other [:memory :frames]) id)))
          (is (= [known] (:rulesets state) (:rulesets other))))
        (is (thrown? Exception (topology/with-rule (get-in all [id :rules]) {:frame-id (inc id) :left left :right right} 1000)) "and none takes a rule of another one")))))

(deftest what-was-known-once-stays-as-it-was
  ;; a state is a value: whoever goes on from it, and wherever to, what it says is the same afterwards, and so is what comes of it
  (doseq [[name domain] {"house" house "powers" powers}]
    (testing name
      (let [state (peek (walked domain frames/nothing (rng/make-rng 2) 20)) told (juxt :guesses :best :memory :log :surprise :rulesets frames/ways frames/links) before (pr-str (told state))
            on (fn [seed] (peek (walked domain state (rng/make-rng seed) 20))) once (on 3) _ (on 4) twice (on 3)]
        (is (= before (pr-str (told state))))
        (is (= (pr-str (told once)) (pr-str (told twice))))))))

(deftest the-search-for-a-grid-adds-nothing-else
  (is (= [] (into [] (comp (mapcat strange) (take 3)) (walked powers frames/nothing (rng/make-rng 1) 33)))))

;; ------------------------------------------- what is filed counts as it came

(deftest what-is-filed-counts-as-it-came
  (doseq [[name domain moves] [["ring by links alone" ring {}] ["squares by links alone" squares {}] ["ring on a line" ring (:grid ring)] ["house by its grid" house walk] ["house by links alone" house {}] ["powers by links alone" powers {}]] seed [1 3]]
    (testing (str name ", " seed)
      (let [once (ended (peek (walked-64 domain moves seed)))
            twice (ended (peek (walked domain once (rng-after seed (count (:signals domain)) 64) 32)))]
        (is (= [] (take 2 (of-pieces once))) "after a visit")
        (is (= [] (take 2 (of-pieces twice))) "and after the next one"))))
  (doseq [[name domain] carrying seed [1 3]]
    (testing (str name " with what it carries, " seed)
      (let [state (ended (peek (walked-with-enough-64 domain seed 64)))]
        (is (= #{:sign} (:its-own state)))
        (is (= [] (take 2 (of-pieces state))) "after two visits")))))

(defn- round
  "What is known after so many random steps, and whether each was foreseen."
  [{:keys [signals go see from]} r pattern state steps]
  (loop [n 0 at from state (frames/observe state nil (pattern (see from))) right []]
    (if (= n steps) [state right]
        (let [signal (signals (rng/next-int! r 2)) to (go at signal) said (frames/expected state signal)]
          (recur (inc n) to (frames/observe state signal (pattern (see to))) (conj right (= said (pattern (see to)))))))))

(defn- patterns [r] (into {} (map (fn [look] [look (vec (sort (rng/sample-indices r 150 10)))])) [:a :b :c]))

(deftest what-was-foreseen-stays-foreseen-when-a-visit-ends
  ;; the two rooms that look the same were told apart by what comes of them, and that is not lost by filing them
  (let [r (rng/make-rng 3) pattern (patterns r) [state right] (round ring r pattern (assoc frames/nothing :next-fit 1000000) 128) [_ again] (round ring r pattern state 64)]
    (is (every? true? (drop 96 right)) "known by the end of the first visit")
    (is (= 4 (count (filter (comp :met :size) (vals (get-in (ended state) [:memory :frames]))))) "as four places")
    (is (every? true? (drop 8 again)) "and in the next one")))

(deftest what-was-mixed-up-is-told-apart-once-it-shows
  ;; what tells two places apart that look the same comes later than what they show, and by then the right guess may be
  ;; gone. So it was in three of these rings, and in all of the squares
  (doseq [[name domain places] [["ring" ring 4] ["squares" squares 5]] seed [1 2 3 4]]
    (testing (str name ", " seed)
      (let [r (rng/make-rng seed) known (peek (walked domain (assoc frames/nothing :next-fit 1000000) r 128)) [_ again] (round domain r pattern known 64)]
        (is (= places (count (:rows (first (:guesses known))))) "all places, and none twice")
        (is (<= 0.0 (:hindsight known)) "what is found out later makes nothing dearer")
        (is (every? true? (drop 12 again)) "so in the next visit all is foreseen")))))

(deftest the-log-tells-what-each-moment-costs-by-what-is-known-now
  ;; what was only found out later is not held against a moment any more, so all moments together cost what all does in hindsight
  (let [found-out (atom 0)]
    (doseq [[name domain steps] [["ring" ring 40] ["squares" squares 40] ["a house" house 30]] seed [1 2 3]]
      (let [state (reduce (fn [state seed] (peek (walked domain state (rng/make-rng seed) steps))) (assoc frames/nothing :next-fit 1000000) [seed (+ seed 10)])]
        (when (< 0.1 (:hindsight (ended state))) (swap! found-out inc))
        (doseq [[what state] [["as it came" state] ["with the visit over" (ended state)] ["gone through again" (@#'filing/lived state [ruled/links-only] true)]]]
          (is (< (abs (- (@#'filing/in-hindsight state) (reduce + (map peek (:log state))))) 1.0e-6) (str name ", " seed ", " what)))))
    (is (< 2 @found-out) "and in some there was something to find out")))

(deftest a-visit-that-is-over-never-costs-less-later
  ;; so if those that are over are dearer on a grid than it may be, it need not be gone through to its end
  (doseq [[name world grids] [["a house" house [walk {} {:a [1.0] :b [-1.0]}]] ["squares" squares [{} {:next [1.0] :double [2.0]}]]]
          :let [state (reduce (fn [state seed] (peek (walked world state (rng/make-rng seed) 20))) (assoc frames/nothing :next-fit 1000000) (range 1 6))] moves grids
          :let [lived (partial @#'filing/lived state [(ruled/by-moves moves)] true) price @#'filing/in-hindsight whole (lived) left-out (atom 0)]]
    (testing (str name " on " moves)
      (is (= (mapv #(subvec % 0 3) (:log state)) (mapv #(subvec % 0 3) (:log whole))))
      (doseq [part [0.2 0.5 0.8 1.1] :let [most (* (double part) (double (price whole))) now (lived most)]]
        (if (= (count (:log now)) (count (:log whole)))
          (is (= (price whole) (price now)) "all is gone through, and it costs the same")
          (do (swap! left-out inc) (is (< most (:cost (:before now)) (price whole)) "what is over costs too much, and no more than all of it"))))
      (is (< 1 @left-out)))))

(deftest what-is-left-early-changes-nothing
  ;; a life with other rules is left once the visits that are over cost too much. What is found is the same as if each was
  ;; gone through to its end
  (doseq [[name moves cells truth] [["powers" {:times-x [1 0] :over-x [-1 0] :times-y [0 1] :over-y [0 -1]} (for [x (range 4) y (range 4)] [x y]) [[:over-x :times-x] [:over-y :times-y]]]
                                    ["hexagons" {:a [1 0] :b [0 1] :c [-1 1] :d [-1 0] :e [0 -1] :f [1 -1]} (for [x (range 4) y (range 4) :when (<= 1 (+ x y) 5)] [x y]) [[:a :d] [:b :e] [:c :f] [:a :c :e]]]]
          from [1 11]
          :let [world {:from [1 1] :signals (vec (sort (keys moves))) :see identity :go (fn [at signal] (let [to (mapv + at (moves signal))] (if (some #{to} cells) to at)))}
                state (reduce (fn [state seed] (peek (walked world state (rng/make-rng seed) 20))) (assoc frames/nothing :next-fit 1000000) (range from (+ from 4)))
                lived @#'filing/lived truth (ruled/in-any-order (:signals world) truth)
                search (fn [whole?] (let [passes (atom [])
                                          found (with-redefs-fn {#'filing/lived (fn [state rulesets leads? & [most]] (let [now (lived state rulesets leads? (when-not whole? most))] (swap! passes conj {:steps (count (:log now)) :over (:cost (:before now)) :most most}) now))}
                                                  #(@#'filing/again state))]
                                      [(map :shape (:held found)) (@#'filing/in-hindsight found) @passes]))
                [shapes nats passes] (search false) [whole whole-nats all] (search true) left (filter #(< (:steps %) (count (:log state))) passes)]]
    (testing (str name " from " from)
      (is (= [(:shape truth)] shapes) "the true rules are found")
      (is (= [whole whole-nats] [shapes nats]) "with the same rules and at the same price as with nothing left out")
      (is (every? #(= (count (:log state)) (:steps %)) all))
      (is (every? #(< (:most %) (:over %)) left) "each that was left was too dear by what was over"))))

(defn- shapes-of "What the rules say of the frames that the agent went through, by its best guess." [{:keys [best] :as state}] (into #{} (comp (map first) (map #(:shape (@#'memory/rules-of state %)))) (:pieces best)))

(deftest what-hides-behind-looks-that-are-alike-is-found
  ;; a room of 4 x 3 places with 4 or 5 looks, and the squares, where doubling is no way of going on. As long as
  ;; the agent takes a few places for one that changes, all looks doubtful to it. That counts for no grid and against none
  (let [room (fn [seed] (let [r (rng/make-rng (+ 100 seed)) looks (into {} (for [x (range 4) y (range 3)] [[x y] (rng/next-int! r 5)]))]
                          {:from [0 0] :signals [:a :b :c :d] :see looks :go (fn [at signal] (let [to (mapv (comp long +) at (walk signal))] (if (looks to) to at)))}))]
    (doseq [seed [7 12] :let [{:keys [best] :as state} (peek (walked (room seed) frames/nothing (rng/make-rng seed) 128))]]
      (testing (str "room " seed)
        (is (= #{(:shape (ruled/by-moves walk))} (shapes-of state)) "by the rules as they are")
        (is (= 12 (count (:rows best))) "all places, and none twice")))
    (doseq [[seed steps] [[2 64] [3 64] [4 64] [14 64] [7 128]] :let [{:keys [best] :as state} (peek (walked squares frames/nothing (rng/make-rng seed) steps))]]
      (testing (str "squares " seed)
        (is (= #{(:shape ruled/links-only)} (shapes-of state)) "by links alone")
        (is (= 5 (count (:rows best))))))))

(deftest two-that-are-not-one-cost-more-as-one
  ;; the four rooms as they are, against the two that look the same as one, and the two next to them as one: that would
  ;; have to say each time which of the two is seen
  (let [r (rng/make-rng 1) seen (atom nil) settled @#'memory/settled [state] (round ring r (patterns r) (assoc frames/nothing :next-fit 1000000) 128)]
    (with-redefs-fn {#'memory/settled (fn [asks level] (let [now (settled asks level)] (swap! seen #(or % [asks now])) now))} (fn [] (ended state)))
    (let [[asks level] @seen cost (fn [level] (@#'memory/all-surprise asks level)) mine (filter (comp int? peek key) (:where level)) looks (fn [id] (into #{} (mapcat val) (get-in level [:frames id :looks])))
          ids (distinct (map (comp first val) mine)) twins (filter next (vals (group-by looks ids))) others (remove (set (flatten twins)) ids)
          one (fn [level ids] (reduce (fn [level [key [_ shift piece]]] (@#'memory/put-in (@#'memory/taken-out level key) key (first ids) shift piece ruled/links-only)) level (filter #((set (rest ids)) (first (val %))) mine)))]
      (is (= [4 1 2] [(count ids) (count twins) (count others)]) "four places are known, two of them look the same")
      (is (< (+ (cost level) (* 0.4 64 (Math/log 2.0))) (cost (one (one level (first twins)) others))) "what is seen at every other step would have to be guessed"))))
