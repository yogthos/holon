(ns holon.columns.elsewhere-test
  "What a signal does at a place where the agent is not. It finds out once it comes
  there, and what it then finds is told by what it did since it left. And what a signal does
  here may depend on what another place shows."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.walk :refer [postwalk]]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-generative :as generative] [holon.columns.frame-inference :as inference] [holon.columns.frame-memory :as memory]
            [holon.columns.generative-test :as generative-test]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

;; ---------------------------------------------------------------- two domains

;; Each has six places. A signal at one of them changes another one, and changes it back, and one of
;; both states of that opens a way to a seventh. Nothing is to be seen of it where the signal is given.
;; In the `levers` it is the other way round: it is seen where the signal is given, and where the way
;; opens nothing is to be seen. In the `chains` it is only seen at a third place. `:tied` tells which
;; signals these are, given where, and which other place each of them has to do with.

(def ^:private gate
  "Two rows of three places. At [0 0] is a button for the gate at [2 1], that :e presses. If
  it is open :c leads on from there to [3 1]."
  (let [ats (set (for [x (range 3) y (range 2)] [x y])) moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}]
    {:from {:at [1 0] :on 0} :signals [:a :b :c :d :e] :moves moves :gives [[0 0] :e] :opens [[2 1] :c [3 1]] :tied [[:does [[0 0] :e] [2 1]]]
     :see (fn [{:keys [at on]}] (if (= [2 1] at) [:gate on] at))
     :leads (fn [{:keys [at on] :as w} signal]
              (if (= :e signal) (if (= [0 0] at) (assoc w :on (- 1 on)) w)
                  (let [to (mapv + at (moves signal))] (if (or (ats to) (and (= [[2 1] [3 1]] [at to]) (= 1 on))) (assoc w :at to) w))))}))

(def ^:private powers
  "Numbers with no other factors than 2 and 3, up to 12. At 3 :turn changes how 4 is
  written. Only as a power it can be doubled once more."
  (let [ats #{1 2 4 3 6 12}]
    {:from {:at 1 :on 0} :signals [:double :halve :triple :third :turn] :moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]} :gives [3 :turn] :opens [4 :double 8] :tied [[:does [3 :turn] 4]]
     :see (fn [{:keys [at on]}] (if (= 4 at) [:four on] at))
     :leads (fn [{:keys [at on] :as w} signal]
              (if (= :turn signal) (if (= 3 at) (assoc w :on (- 1 on)) w)
                  (let [to (case signal :double (* 2 at) :halve (/ at 2) :triple (* 3 at) :third (/ at 3))] (if (or (ats to) (and (= [4 8] [at to]) (= 1 on))) (assoc w :at to) w))))}))

(def ^:private worlds {"rooms" gate "algebra" powers})
(def ^:private levers
  {"rooms" (assoc gate :tied [[:asks [[2 1] :c] [0 0]]] :see (fn [{:keys [at on]}] (if (= [0 0] at) [:lever on] at)))
   "algebra" (assoc powers :tied [[:asks [4 :double] 3]] :see (fn [{:keys [at on]}] (if (= 3 at) [:three on] at)))})
(def ^:private chains
  {"rooms" (assoc gate :tied [[:does [[0 0] :e] [0 1]] [:asks [[2 1] :c] [0 1]]] :see (fn [{:keys [at on]}] (if (= [0 1] at) [:lamp on] at)))
   "algebra" (assoc powers :tied [[:does [3 :turn] 1] [:asks [4 :double] 1]] :see (fn [{:keys [at on]}] (if (= 1 at) [:one on] at)))})

(def ^:private around "From where the button of the `chains` is to where the way opens, and not past the lamp." {"rooms" [:c :c :a] "algebra" [:double :double :third]})
(def ^:private back "From behind that way to where it opens." {"rooms" :d "algebra" :halve})

(def ^:private carriers
  "As the `chains`, but the way leads nowhere. The agent has something of its own since, `:has`, and
  what that is depends on what the third place shows."
  (update-vals chains (fn [{:keys [leads] [there way] :opens :as world}]
                        (assoc-in (assoc world :leads (fn [{:keys [at on] :as w} signal] (if (= [there way] [at signal]) (assoc w :has on) (leads w signal)))) [:from :has] 0))))

(defn- sensed [{:keys [see]} w] (walks/pattern (see w)))
(defn- close? [a b] (< (abs (- (double a) (double b))) 1.0e-9))
(defn- rounded "The same with all numbers rounded, as sums may be added up in another order." [told] (postwalk #(if (float? %) (/ (Math/round (* 1.0e9 (double %))) 1.0e9) %) told))
(defn- route "The signals by which it goes from one state of the world to one that is `done?`." [{:keys [signals leads]} from done?]
  (loop [[[w path] & more] [[from []]] seen #{from}]
    (cond (nil? w) nil (done? w) path
          :else (let [on (for [signal signals :let [to (leads w signal)] :when (not (seen to))] [to (conj path signal)])] (recur (into (vec more) on) (into seen (map first on)))))))

(defn- walked
  "A walk [[signal world] ..] to and fro between where the signal is given, where it does
  something, and if it is not `:keen` anywhere. There it gives the signal that matters every other
  time, or any."
  [{:keys [from signals leads gives opens keen] :as world} seed steps]
  (let [r (rng/make-rng seed) any (fn [some] (nth some (rng/next-int! r (count some)))) [here given] gives [there way] opens]
    (loop [walk [[nil from]]]
      (if (< steps (count walk)) (vec (take (inc steps) walk))
          (let [w (second (peek walk)) goal (any (cond-> [here there] (not keen) (conj (:at (second (any walk))))))
                path (concat (remove #{given} (route world w #(= goal (:at %)))) [(any [(cond (= goal here) given (= goal there) way :else (any signals)) (any signals)])])]
            (recur (reduce (fn [walk signal] (conj walk [signal (leads (second (peek walk)) signal)])) walk path)))))))

(defn- knowing
  "One that knows how signals lead on, and if it is `tied?` which places have to do with each
  other, told by the moments when it will be there for the first time."
  [{:keys [moves tied]} walk tied?]
  (let [first-time (fn [so?] (first (keep-indexed (fn [i steps] (when (so? steps) i)) (partition-all 2 1 walk))))]
    (cond-> (ruled/known-to (ruled/by-moves moves))
      tied? (assoc :ties (vec (for [[kind given there] tied] [kind (first-time (fn [[[_ w] [signal]]] (= given [(:at w) signal]))) (first-time (fn [[[_ w]]] (= there (:at w))))]))))))

(def ^:private orig-observe frames/observe)

(defn- lived "The states along a walk, one for each moment." [world state walk]
  (vec (rest (reductions (fn [state [signal w]] (frames/observe state signal (sensed world w))) state walk))))

(def ^:private lived-walk-store (atom {}))

(defn- lived-walk [world seed steps tied?]
  (if-not (identical? frames/observe orig-observe)
    (let [walk (walked world seed steps)]
      [walk (lived world (knowing world walk tied?) walk)])
    (let [k [world seed tied?]
          walk (walked world seed steps)
          init (knowing world walk tied?)
          [cwalk cstates cinit :as cached] (get @lived-walk-store k)]
      (cond
        (and cached (= cinit init) (>= (count cwalk) (count walk)))
        [walk (subvec cstates 0 (count walk))]

        (and cached (= cinit init) (< (count cwalk) (count walk)))
        (let [more (lived world (peek cstates) (subvec walk (count cwalk)))
              all-states (into cstates more)]
          (swap! lived-walk-store assoc k [walk all-states init])
          [walk all-states])

        :else
        (let [states (lived world init walk)]
          (when (or (nil? cached) (> (count walk) (count cwalk)))
            (swap! lived-walk-store assoc k [walk states init]))
          [walk states])))))

(defn- goes "A walk that goes on by some signals." [{:keys [leads]} walk signals] (reduce (fn [walk signal] (conj walk [signal (leads (second (peek walk)) signal)])) walk signals))
(defn- goes-to "A walk that goes on to a place." [world walk at] (goes world walk (route world (second (peek walk)) #(= at (:at %)))))

(defn- unseen
  "When the agent came where the signal does something and that had changed since it left: the
  moments, but for the first time that it changed in each direction."
  [{[there] :opens} walk]
  (loop [[[moment [_ {:keys [at on]}]] & more] (map-indexed vector walk) left nil moments []]
    (cond (nil? moment) (let [[once [other]] (split-with (fn [[_ on]] (= on (second (first moments)))) moments) before (first other)] (mapv first (remove #(<= (first %) (or before 0)) moments)))
          (not= there at) (recur more left moments)
          :else (recur more on (cond-> moments (and left (not= left on) (not= there (:at (second (nth walk (dec moment)))))) (conj [moment on]))))))

;; What the agent saw of it. To see what a signal does elsewhere it has to come there

(defn- of-ties "What the first of its ties is by kind, {kind [[here given] there]}." [{:keys [tied]}] (into {} (map (fn [[kind given there]] [kind [given there]])) (reverse tied)))

(defn- seen-by
  "What the agent saw in a visit until each of its moments, [[was n told] ..]. What the other place `was`
  when it left, how often the signal that does something there came since, and what it saw of both kinds:
  what it found by that when it came back, {[was n now] times}, and what the place showed when a signal
  asked for it, {look times}, if it had seen that, and else nil. If it is `known?` from other visits it finds
  something as well where it was not yet in this one, and then it is nil what it was."
  [world look visit & [known?]]
  (let [{[given goal] :does [asking asked] :asks} (of-ties world) [_ from] (first visit)]
    (vec (reductions (fn [[was n told] [[_ from] [signal to]]]
                       (let [by [(:at from) signal] n (if (= given by) (inc n) n) at (:at to)
                             told (cond-> told
                                    (and goal (= goal at) (or was known?) (pos? n)) (update-in [:does [was n (look to)]] (fnil inc 0))
                                    (= asking by) (update-in [:asks (when (zero? n) was)] (fnil inc 0)))]
                         (if (= (or goal asked) at) [(look to) 0 told] [was n told])))
                     [(when (= (or goal asked) (:at from)) (look from)) 0 {}] (partition 2 1 visit)))))
(defn- as-seen "What it saw in all of a visit." [world look visit & [known?]] (peek (peek (seen-by world look visit known?))))

(defn- could-tell?
  "Whether that is enough to know what the other place shows: nothing came since it was seen, or it was seen
  before what comes of so many, or what one does by either of both."
  [[was n {:keys [does]}]]
  (let [seen? (fn [was n] (boolean (some (fn [[[was' n']]] (= [was n] [was' n'])) does)))] (and was (or (zero? n) (seen? was n) (and (seen? 0 1) (seen? 1 1))))))

;; --------------------------------------------------------- what is found there then

(deftest what-may-have-changed-is-weighed-once-to-think-ahead
  ;; after something may have changed out of sight it is asked again how likely each guess is, before anything is foretold.
  ;; That is the same for all signals and for all that comes after them, so who asks for many has it done once
  (doseq [[name seed] {"rooms" 3 "algebra" 1}]
    (testing name
      (let [{:keys [signals gives] :as world} (worlds name) begun (walked world seed 60) walk (goes world (goes-to world begun (first gives)) [(second gives)])
            state (peek (lived world (knowing world begun true) walk)) next-one {:signal (first signals) :shows {:look (sensed world ((:leads world) (second (peek walk)) (first signals)))}}
            by @#'generative/up-to-now weighed (atom 0) counted (fn [ask state] (reset! weighed 0) [(with-redefs-fn {#'generative/up-to-now (fn [state] (swap! weighed inc) (by state))} #(ask state)) @weighed])
            think (fn [state] (let [belief (frames/place-belief state) steps (mapv #(frames/generative-step state belief % {}) signals)]
                                [belief steps (vec (for [{:keys [hypotheses]} steps signal signals] (frames/generative-step state hypotheses signal {}))) (frames/feature-rules state (:place (first belief)))]))
            [told often] (counted think state) [told-in-thought once] (counted (comp think frames/in-thought) state)]
        (is (seq (:unseen (first (:guesses (by (@#'inference/asking state)))))) "it was not there since")
        (is (= (rounded told) (rounded told-in-thought)))
        (is (= (count (@#'filing/by-each state)) once))
        (is (< (* 20 once) often))
        (is (= (frames/observe-transition state next-one {}) (frames/observe-transition (frames/in-thought state) next-one {})) "nothing of that is kept once something is sensed")))))

(deftest a-visit-is-filed-whichever-places-have-to-do-with-each-other
  ;; to file it takes to say where the ways lead that go from frame to frame, by what the signal asked for or if it asked for nothing
  (doseq [[name world] @#'generative-test/worlds ties [[[:asks 0 10]] [[:does 0 10]]]]
    (testing (str name " " ties)
      (let [walk (into (walks/wandered world 4 90) (walks/wandered world 5 40)) state (peek (lived world (assoc frames/nothing :ties ties :next-fit 1000000) walk))
            {:keys [log visit memory] :as over} (@#'filing/ended state)]
        (is (= [(count walk) 2] [(count log) visit]))
        (is (< 1 (count (filter (comp :met :size) (vals (:frames memory))))) "several frames")
        (is (= [] (take 3 (@#'structure-test/strange over))))))))

(deftest what-a-signal-did-elsewhere-is-found-there
  (doseq [[name world] worlds seed [1 3 6]]
    (testing (str name " " seed)
      (let [[walk states] (lived-walk world seed 120 true) [_ without-states] (lived-walk world seed 120 false) without (peek without-states) seen (seen-by world :on walk)
            moments (filter (fn [moment] (let [[was n told] (seen (dec moment))] (and was (pos? n) (not= (:does told) (:does (peek (seen moment)))) (could-tell? (seen (dec moment)))))) (range 1 (count walk)))]
        (is (< 1 (count moments)))
        (is (every? (fn [moment] (let [[signal w] (walk moment)] (= (sensed world w) (frames/expected (states (dec moment)) signal)))) moments) "it is as it has to be by what was done since")
        (is (= [2 7] (frames/outline (peek states))) "in one map, with one that shows two looks in it")
        (is (< (+ 10.0 (:surprise (peek states))) (:surprise without)) "which costs less than not to know it")))))

(defn- when-given
  "When the agent gave the signal that opens the way where that is, once it had led on twice and
  had not twice."
  [{[there way] :opens} walk]
  (peek (reduce (fn [[seen moments] [moment [[_ {:keys [at on]}] [signal]]]]
                  (if (not= [there way] [at signal]) [seen moments] [(update seen on inc) (cond-> moments (every? #(< 1 %) (vals seen)) (conj (inc moment)))]))
                [{0 0 1 0} []] (map-indexed vector (partition 2 1 walk)))))

(deftest what-a-signal-does-may-depend-on-what-another-place-shows
  (doseq [[name world] levers seed [1 2 10]]
    (testing (str name " " seed)
      (let [[walk states] (lived-walk world seed 120 true) [_ without-states] (lived-walk world seed 120 false) without (peek without-states) moments (when-given world walk)]
        (is (< 1 (count moments)))
        (is (every? (fn [moment] (let [[signal w] (walk moment)] (= (sensed world w) (frames/expected (states (dec moment)) signal)))) moments) "whether the way is open is told by what is there")
        (is (= [2 7] (frames/outline (peek states))) "in one map, with one that shows two looks in it")
        (is (< (+ 5.0 (:surprise (peek states))) (:surprise without)) "which costs less than not to know it")))))

(deftest what-is-asked-for-may-have-been-changed-from-elsewhere
  (doseq [[name seeds] {"rooms" [1 3] "algebra" [11 38]} :let [{[there way] :opens :as world} (chains name)] seed seeds]
    (testing (str name " " seed)
      (let [[walk states] (lived-walk world seed 130 true) seen (seen-by world :on walk)
            ;; when it gave the signal that asks for it, and what it was then
            moments (for [[moment [[_ {:keys [at on]}] [signal]]] (map-indexed (fn [i both] [(inc i) both]) (partition 2 1 walk)) :let [[_ _ {:keys [asks]} :as was] (seen (dec moment))]
                          :when (and (= [there way] [at signal]) (could-tell? was) (< 1 (get asks on 0)))] [moment on])]
        (is (= #{0 1} (set (map peek moments))))
        (is (some (fn [[moment]] (pos? (second (seen (dec moment))))) moments) "it did not always go and see")
        (is (every? (fn [[moment]] (let [[signal w] (walk moment)] (= (sensed world w) (frames/expected (states (dec moment)) signal)))) moments) "and it need not")
        (is (= [2 7] (frames/outline (peek states))))))))

;; ------------------------------------------------------------------------ in thought

(defn- went [world state w signals] (reduce (fn [[state w] signal] (let [w ((:leads world) w signal)] [(frames/observe state signal (sensed world w)) w])) [state w] signals))

(def ^:private ready-base-cache
  (memoize (fn [world seed]
             (let [{[here] :gives [there] :opens} world
                   [walk states] (lived-walk world seed 120 true)
                   state (peek states)
                   to (fn [[state w] at] (went world state w (route world w #(= at (:at %)))))
                   [state w] (went world state (second (peek walk)) [])
                   [state w] (to (to [state w] there) here)]
               [state w walk]))))

(defn- ready
  "An agent that knows such a world, where the signal is given, and has just been where that does
  something, [state world names]. The names are those by which the agent calls the places."
  [name seed & [presses worlds']]
  (let [{[here given] :gives [there] :opens :as world} ((or worlds' worlds) name)
        [state w walk] (if (identical? frames/observe orig-observe)
                         (ready-base-cache world seed)
                         (let [walk (walked world seed 120)
                               state (peek (lived world (knowing world walk true) walk))
                               to (fn [[state w] at] (went world state w (route world w #(= at (:at %)))))
                               [state w] (went world state (second (peek walk)) [])
                               [state w] (to (to [state w] there) here)]
                           [state w walk]))
        [state w] (went world state w (repeat (or presses 0) given))]
    [state w (into {} (map-indexed (fn [moment [_ {:keys [at]}]] [at (frames/place-ref state moment)])) walk)]))

(defn- think "What the agent believes after some signals that it only thinks of." [state belief signals]
  (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) belief signals))
(defn- likely [belief so?] (reduce + 0.0 (map :weight (filter so? belief))))
(defn- shown-as "The look that the agent has for what is shown." [world state w] (second (looks/learn (get-in state [:senses :look]) (sensed world w))))
(defn- elsewhere? "Whether a hypothesis has the place that it is not at show this." [place look] (fn [{:keys [overlay]}] (= {:look look} (get-in overlay [:places place]))))

(deftest what-a-signal-will-do-elsewhere-is-thought-of
  (doseq [name (keys worlds) seed [1 6]]
    (let [{[here given] :gives [there way] :opens :keys [leads] :as world} (worlds name) [state w names] (ready name seed) belief (frames/place-belief state)
          other (shown-as world state {:at there :on (- 1 (:on w))}) by (route world w #(= there (:at %)))]
      (testing (str name " " seed)
        (is (every? (comp empty? :places :overlay) belief) "all is as it was seen")
        (is (< 0.9 (likely (think state belief [given]) (elsewhere? (names there) other))) "it knows what is changed there without going")
        (is (< (likely (think state belief [given given]) (elsewhere? (names there) other)) 0.1) "and that it changes back")
        (doseq [presses [0 1 2 3] :let [signals (concat (repeat presses given) by) after (think state belief signals) end (reduce leads w signals)]]
          (testing presses
            (is (< 0.9 (likely after #(and (= (names there) (:place %)) (< 0.9 (get-in % [:features :look (shown-as world state end)] 0.0))))) "what it will find when it comes there")
            (is (< 0.9 (likely (think state after [way]) #(= (names (:at (leads end way))) (:place %)))) "and whether the way leads on from there")))))))

(deftest what-may-have-changed-is-believed-before-it-is-seen
  (doseq [name (keys worlds) seed [1 6] presses [1 2]]
    (let [{[there way] :opens :keys [leads] :as world} (worlds name) [state w names] (ready name seed presses) belief (frames/place-belief state)]
      (testing (str name " " seed " " presses)
        (is (< (abs (- 1.0 (reduce + (map :weight belief)))) 1e-9))
        (is (if (= 1 presses) (< 0.9 (likely belief (elsewhere? (names there) (shown-as world state {:at there :on (:on w)})))) (< (likely belief (comp seq :places :overlay)) 0.1)))
        (let [signals (concat (route world w #(= there (:at %))) [way]) end (reduce leads w signals)]
          (is (< 0.9 (likely (think state belief signals) #(= (names (:at end)) (:place %)))) "and so it knows whether there is a way on"))))))

(defn- new-visit
  "An agent that knows such a world from some visits that all began alike, and is where the signal is given in the next one. It
  was not where that does something in this visit: [state world names]."
  [name seed]
  (let [{[here] :gives [there] :opens :keys [from] :as world} (worlds name) visits (map #(walked world (+ (long seed) (long %)) 40) (range 5)) walk (vec (apply concat visits)) state (peek (lived world (knowing world (first visits) true) walk))
        path (route (update world :leads (fn [leads] (fn [w signal] (let [to (leads w signal)] (if (= there (:at to)) w to))))) from #(= here (:at %))) [state w] (went world (frames/observe state nil (sensed world from)) from path)]
    [state w (into {} (map-indexed (fn [moment [_ {:keys [at]}]] [at (frames/place-ref state moment)])) (rseq walk))]))

(deftest what-a-signal-does-where-the-agent-was-not-yet-is-known
  ;; each visit begins with it as it was. Whoever knows that knows what a signal makes of it before ever going there
  (doseq [name (keys worlds) seed [1 6]]
    (testing (str name " " seed)
      (let [{[here given] :gives [there] :opens :keys [leads] :as world} (worlds name) [state w names] (new-visit name seed) by (route world w #(= there (:at %))) belief (frames/place-belief state)
            shows (fn [belief w] (reduce + 0.0 (map #(* (:weight %) (get-in % [:features :look (shown-as world state w)] 0.0)) belief)))]
        (doseq [presses [0 1 2] :let [signals (concat (repeat presses given) by) end (reduce leads w signals)]]
          (testing presses
            (is (< 0.7 (shows (think state belief signals) end)) "in thought")
            (let [[pressed w'] (went world state w (repeat presses given))]
              (is (< 0.7 (shows (think pressed (frames/place-belief pressed) by) end)) "once it did it")
              (is (= (sensed world end) (frames/expected (first (went world pressed w' (butlast by))) (last by))) "and when it comes there"))))
        ;; so what it finds then is not how a visit begins
        (let [[after] (went world state w (cons given by)) firsts (fn [state] (let [state (@#'filing/ended state) [frame at] (@#'inference/at-moment state nil (dec (count (:moments state))))] (get-in state [:memory :frames frame :table at [nil ::place/first]])))
              [plain] (went world state w by)]
          (is (= (inc (reduce + (vals (firsts after)))) (reduce + (vals (firsts plain))))))))))

(deftest what-several-signals-do-together-is-not-said-to-be-known
  ;; in thought each does there what it does alone. If something was done there before and nobody saw what came of it that may be
  ;; otherwise, so then it is said that not all is told. It is the same if that was done for real
  (doseq [name (keys worlds) seed [1 6]]
    (testing (str name " " seed)
      (let [{[here given] :gives [there] :opens :keys [leads] :as world} (worlds name)
            asked (fn [presses more] (let [[state w names] (ready name seed presses) goes (route world w #(= there (:at %))) and-back (route world (reduce leads w goes) #(= here (:at %)))
                                           {:keys [hypotheses untold complete?]} (reduce (fn [{:keys [hypotheses]} signal] (frames/generative-step state hypotheses signal {})) {:hypotheses (frames/place-belief state)} (more goes and-back))]
                                       (is (= complete? (zero? (or untold 1.0))))
                                       [untold (into #{} (map #(get-in % [:overlay :unseen])) (filter #(< 0.1 (:weight %)) hypotheses)) (names there)]))]
        (doseq [[presses more all? seen?] [[0 (fn [_ _] [given]) true false] [0 (fn [_ _] [given given]) false false] [0 (fn [goes _] (cons given goes)) true true]
                                           [0 (fn [goes and-back] (concat [given] goes and-back [given])) true false] [1 (fn [_ _] [given]) false false] [1 (fn [goes and-back] (concat goes and-back [given])) true false]]
                :let [[untold unseen place] (asked presses more)]]
          (testing [presses (more [:goes] [:and-back])]
            (is (if all? (< untold 0.1) (< 0.9 untold)) "each does what it does alone, as long as it is seen in between")
            (is (= (if seen? #{nil} #{#{place}}) unseen) "and what nobody saw since is told")))))))

(defn- asked-for "What comes by each signal and each look, as it is foretold and as it costs once it comes, with all guesses for each way to explain it." [{:keys [signals]} state]
  (let [state (@#'filing/in-each state {:next-fit 1000000 :again 1000000 :enough 64}) belief (frames/place-belief state) all (keys (get-in state [:senses :look :looks]))]
    (for [signal signals :let [{:keys [hypotheses]} (frames/generative-step state belief signal {})] look all
          :let [comes (Math/exp (:log-likelihood (frames/observe-transition state {:signal signal :shows {:look (looks/pattern (get-in state [:senses :look]) look)}} {}))) [named open] (walks/look-told state hypotheses all look)]]
      {:signal signal :look look :foretold named :costs comes :open open :all (reduce + (map :weight hypotheses)) :unseen? (< 0.1 (reduce + (map :weight (filter (comp seq :places :overlay) belief))))})))
(defn- otherwise "What costs something else than was foretold." [asked] (vec (take 3 (remove (fn [{:keys [foretold costs open]}] (<= (- foretold 1e-6) costs (+ foretold open 1e-6))) asked))))

(deftest what-a-signal-does-to-what-nobody-knows-adds-up-to-one
  ;; it may stay as it is as well, and that is likelier than any other look
  (let [known (for [[kind worlds] {:opens worlds :levers levers :chains chains} [name {[_ given] :gives}] worlds
                    :let [[state] (ready name 1 0 worlds) state (@#'inference/asking state) guess (first (:guesses state)) reaches (@#'inference/reaches state guess :does given)] :when (seq reaches)]
                [[kind name] state guess reaches])]
    (is (= #{"rooms" "algebra"} (set (map (comp second first) known))))
    (is (<= 4 (count known)) "in some it is not known yet that the signal does something there")
    (doseq [[name state guess reaches] known :let [[place] (keys reaches)] was [:other 0 1]
            :let [ways (@#'generative/done-elsewhere state guess (assoc-in guess [:last place] was) {} reaches) shown (into {} (map (fn [[guess _ p]] [(get-in guess [:last place]) p])) ways)]]
      (testing [name place was]
        (is (< (abs (- 1.0 (reduce + (vals shown)))) 1.0e-9))
        (is (= (count ways) (count shown)))
        (is (contains? shown was) "that it stays is told")))))

(deftest what-is-foretold-is-what-it-costs
  ;; at some moments of a walk, among them those at which it was not seen yet what a signal did elsewhere
  (doseq [worlds [worlds levers chains] name (keys worlds)]
    (let [world (worlds name) [_ states] (lived-walk world 1 70 true) asked (mapcat #(asked-for world (states %)) (range 40 71 3))]
      (is (= (not= levers worlds) (boolean (some :unseen? asked))))
      (is (= [] (take 3 (remove #(< (abs (- 1.0 (:all %))) 1e-9) asked))) "all that may come adds up to one, also what was never met there")
      (is (= [] (otherwise asked)) name))))

(defn- lived-with "What `lived` gives for one that shows what it has as well." [world state walk]
  (vec (rest (reductions (fn [state [signal {:keys [has] :as w}]] (:state (frames/observe-transition state {:signal signal :shows {:look (sensed world w)} :agent {:sign (walks/pattern [:sign has])}} {}))) state walk))))

(deftest what-comes-for-the-first-time-was-not-known
  ;; its look is learned before it is asked how likely that was, and may not be more likely by that. So it has to cost the
  ;; same as if nobody had learned it. That is asked at the place where the agent is, of what it shows itself, and of a place
  ;; that something was done to since it was there. Where a place tells by several senses their looks together are numbered then, so that is left out
  (doseq [[worlds with] [[worlds lived] [levers lived] [chains lived] [worlds lived-with]] name (keys worlds)]
    (testing name
      (let [{:keys [signals] :as world} (worlds name)
            states (if (= with lived)
                     (second (lived-walk world 1 70 true))
                     (let [walk (walked world 1 70)] (with world (knowing world walk true) walk)))
            asked (for [all (take-nth 9 (drop 25 states)) :let [unseen? (boolean (some (comp seq :unseen :overlay) (frames/place-belief all)))] {:keys [senses its-own] :as state} (@#'filing/by-each all) :when (= 1 (count (remove its-own (keys senses))))
                        signal signals sensed (reduce (fn [all [sense {:keys [looks] :as known}]] (for [sensed all look [(looks/pattern known (first (keys looks))) (walks/pattern [:never-met sense])]] (assoc sensed sense look))) [{}] senses)
                        :let [[learned seen] (senses/learn senses sensed) nats (fn [state] (- (:surprise (@#'filing/logged state [signal sensed seen nil])) (:surprise state)))]]
                    [(nats state) (nats (senses/just-learned state learned (:outcomes state))) unseen?])]
        (is (= [] (take 3 (remove (fn [[before since]] (= before since)) asked))) "[not-learned learned]")
        (is (= (not= levers worlds) (boolean (some peek asked))) "something may have changed out of sight")))))

(deftest what-the-agent-gets-may-depend-on-it-as-well
  ;; the way gives it what the third place shows, and that may have been changed since the agent was there
  (doseq [[name seeds] {"rooms" [6 30] "algebra" [24 36]} seed seeds]
    (testing (str name " " seed)
      (let [{[there way] :opens :as world} (carriers name) walk (walked world seed 130) states (lived-with world (knowing world walk true) walk) state (peek states) seen (seen-by world :on walk)
            sign (fn [state on] (second (looks/learn (get-in state [:senses :sign]) (walks/pattern [:sign on])))) from (fn [moment] (second (walk (dec moment)))) gave (filter (fn [moment] (= [there way] [(:at (from moment)) (first (walk moment))])) (range 1 (count walk)))
            looked? (fn [moment] (let [[was n] (seen (dec moment))] (and was (zero? n)))) alike? (fn [a b] (= ((juxt :has :on) (from a)) ((juxt :has :on) (from b))))
            ;; when it had seen twice before what comes of that by what it has, and what the other place shows
            moments (filter (fn [moment] (and (could-tell? (seen (dec moment))) (< 1 (count (filter #(and (< % moment) (looked? %) (alike? % moment)) gave))))) gave)
            gets (fn [moment] (let [state (states (dec moment)) {:keys [hypotheses]} (frames/generative-step state (frames/place-belief state) way {})] (likely hypotheses #(= {(sign state (:has (second (walk moment)))) 1.0} (get-in % [:features :sign])))))
            rows (for [frame (filter (comp :met :size) (vals (get-in (@#'filing/ended state) [:memory :frames]))) [_ rows] (:table frame) [[look signal had] outs] rows :when (and (vector? look) (= [(shown-as world state {:at there :on 0}) way] [(first look) signal])) out outs] [had out])]
        (is (= #{:sign} (:its-own state)))
        (is (some #(pos? (second (seen (dec %)))) moments) "it did not always go and see")
        (is (= [] (remove #(< 0.5 (gets %)) moments)) "it foretells what it gets")
        (is (= (let [shown (fn [on] (shown-as world state {:at (second (:asks (of-ties world))) :on on}))]
                 (frequencies (for [moment gave] [(when (looked? moment) (shown (first (seen (dec moment))))) (sign state (:has (second (walk moment))))])))
               (reduce (fn [m [had [out n]]] (update m [(first (keep (fn [[sense look]] (when (vector? sense) look)) had)) out] (fnil + 0) n)) {} rows))
            "and what it got counts by what was seen of the other place, or by nothing if nobody saw that")))))

(deftest what-was-paid-is-what-it-costs
  ;; whenever all is gone through again the guesses are weighed by what is filed, and what was only supposed is not. So what that took has to be kept.
  ;; It may be cheaper by then, as what came makes other things usual, but it does not get dearer
  (let [evidence @#'inference/evidence again (fn [state] (evidence (@#'inference/weighed state (:guesses state)))) steady #(assoc % :again 1000000 :next-fit 1000000)]
    (doseq [[worlds live] [[chains lived] [carriers lived-with]] name (keys worlds) seed [1 2]]
      (testing (str name " " seed)
        (let [{[given lamp] :does [[there way]] :asks} (of-ties (worlds name)) world (worlds name) walk (walked world seed 120) state (peek (live world (steady (knowing world walk true)) walk))
              went (fn [[state w] signals] (let [on (goes world [[nil w]] signals)] [(peek (live world state (subvec on 1))) (second (peek on))])) to (fn [[_ w :as now] at] (if (= at (:at w)) now (went now (route world w #(= at (:at %))))))
              dearer (fn [[state :as now] signal] (let [[after] (went now [signal])] (- (- (again after) (again state)) (- (:surprise after) (:surprise state)))))
              begun (to (to [state (second (peek walk))] lamp) (first given))]
          (doseq [presses [1 2 3] :let [[_ w :as quiet] (went begun (concat (repeat presses (peek given)) (around name))) at-gate (if (= there (:at w)) quiet (to quiet there)) path (route world w #(= lamp (:at %)))]]
            (is (< (dearer at-gate way) 0.3) "what the signal does tells which of the ways it was")
            (is (< (dearer (went quiet (butlast path)) (last path)) 0.3) "and there it is seen")))))))

(deftest a-belief-always-has-something-to-go-on-from
  ;; whatever is asked, and however little of it, all that may come has its share
  (doseq [worlds [worlds levers chains] name (keys worlds)]
    (let [{[here given] :gives [there way] :opens :keys [signals] :as world} (worlds name) [state] (ready name 1 1 worlds)]
      (doseq [budget [{} {:hypotheses 1} {:hypotheses 0}] asked [[given] [way] [::never] [given way (first signals)]]]
        (let [belief (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal budget))) (frames/place-belief state) asked)]
          (is (seq belief))
          (is (< (abs (- 1.0 (reduce + (map :weight belief)))) 1e-9)))))))

;; ------------------------------------------------------------- what was seen of it

(defn- as-counted "The same as it is filed once the visit is over. What a signal that asks for something finds is told by all of its rows." [world state]
  (let [{[[_ way]] :asks} (of-ties world) looks (fn [{:keys [table]}] (into #{} (mapcat place/shown) (vals table))) met (filter (comp :met :size) (vals (get-in (@#'filing/ended state) [:memory :frames])))
        rows (for [frame met [_ rows] (:table frame) [[look signal had] outs] rows] [look signal had outs]) add (partial merge-with +)
        there (into #{} (comp (filter (fn [[_ signal had]] (and (= way signal) (some vector? (keys had))))) (map first)) rows)] ; what the place shows where it asks
    (cond-> {}
      (some (comp place/from? second) rows) (assoc :does (reduce (fn [m [look signal _ outs]] (if (place/from? signal) (add m (update-keys outs #(vector look (dec (count signal)) %))) m)) {} rows))
      way (assoc :asks (reduce (fn [m [look signal had outs]] (if (and (= way signal) (there look)) (add m {(first (keep (fn [[sense look]] (when (vector? sense) look)) had)) (reduce + (vals outs))}) m)) {} rows)))))

(deftest only-what-was-seen-is-counted
  ;; what a signal did elsewhere shows once the agent comes back there. If it came more than once by then it only shows what came of that.
  ;; What was made of it before is no proof: that a way is open tells what the lamp shows, but nobody saw it
  (doseq [[kind by-name] {:gates worlds :levers levers :chains chains} [name world] by-name seed [1 3]]
    (testing (str kind " " name " " seed)
      (let [[v1 states1] (lived-walk world seed 120 true)
            v2 (walked world (inc seed) 40)
            visits [v1 v2]
            state (peek (lived world (peek states1) v2))
            [first-seen then-seen] (map (partial as-seen world (partial shown-as world state)) visits [false true])]
        (is (some (comp (partial < 1) val) (or (:does first-seen) (:asks first-seen))))
        (is (= (merge-with (partial merge-with +) first-seen then-seen) (as-counted world state)))))))

(deftest what-another-place-shows-by-then-is-thought-of
  ;; as far as it was seen what comes of it by either of both, and what changes that. In the last two walks the agent knows as well what the
  ;; place shows then, but saw at most once what the signal does by one of both, as it had not looked in time. So nobody can tell
  (doseq [[worlds seeds enough?] [[levers {"rooms" [1 2] "algebra" [1 2]} true] [chains {"rooms" [2 3] "algebra" [11 50]} true] [chains {"algebra" [1 2]} false]] [name some] seeds seed some]
    (let [{[here given] :gives [there way] :opens :keys [leads] :as world} (worlds name) [state w names] (ready name seed 0 worlds) belief (frames/place-belief state) by (route world w #(= there (:at %)))
          {:keys [asks does]} (as-seen world :on (walked world seed 120)) times (fn [on] (get asks on 0))]
      (doseq [presses [0 1 2 3] :let [signals (concat (repeat presses given) by) after (think state belief signals) end (reduce leads w signals) on (likely (think state after [way]) #(= (names (:at (leads end way))) (:place %))) at-there (likely after #(= (names there) (:place %)))]]
        (testing (str name " " seed " " presses)
          (is (= enough? (every? #(< 2 (times %)) [0 1])))
          (is (every? #(< 1 (get does % 2)) [[0 1 1] [1 1 0]]))
          (is (< 0.9 at-there))
          (cond (= [chains "algebra" 50 2] [worlds name seed presses]) nil ; `what-is-thought-comes-to-what-the-rows-say` has that one
                enough? (is (< 0.95 (/ on at-there)) "whether the way leads on from there is told by what it did before")
                (< 2 (times (:on end))) (is (< 0.6 on))
                :else (is (< 0.3 on 0.7) "nobody knows")))))))

(defn- sees "The agent once it was shown the place where it is as it would be in this state of the world." [world [state] w signal] [(frames/observe state signal (sensed world w)) w])

;; ---- the same by hand ----

;; What an agent knew that was in the second of the `chains` for 120 steps (algebra, 50), and what follows from that if one try is
;; counted after the other. Nothing here is asked of the engine

(def ^:private rows
  "How often each row of a place came, always the same, and how likely that is if nothing is known, [times open]."
  [[2 5/48] [4 85/86] [3 39/80] [2 11/16] [4 39/80] [3 11/16] [4 85/86] [2 11/16] [10 85/86] [8 247/378] [4 247/378] [6 85/86] [2 39/80] [3 7/9] [3 39/80] [7 85/86] [5 11/16] [2 247/378] [5 85/86] [4 39/80]
   [2 39/80] [6 85/86] [4 11/16]])
(def ^:private one-by-lever "And the one of which something else came as well: what, by what the lever showed." {:came {0 {:stay 3} 4 {:on 1}} :open {:stay 7/30 :on 11/16}})
(def ^:private gate-by-lever "The same row in the end. At times the lever was not seen, nil." {:came {0 {:stay 5} 4 {:on 3} nil {:on 2 :stay 1}} :open {:stay 5/18 :on 25/36}})
(def ^:private doubts-asked [0.001 0.01 0.1 1.0])
(def ^:private all-looks "How many things may be shown." 8)

(defn- after-another "How likely outcomes are, {what times}, one after the other, with so much doubt." [doubt open outs]
  (first (reduce (fn [[p had n] what] [(* p (/ (+ (get had what 0) (* doubt (double (open what)))) (+ n doubt))) (update had what (fnil inc 0)) (inc n)]) [1.0 {} 0] (mapcat (fn [[what times]] (repeat times what)) outs))))
(defn- what-came [came shown] (reduce (partial merge-with +) {} (map came shown)))
(defn- by-lever
  "The ways in which it may depend on the lever, that being so `often`, for all that it showed: [[how-likely parts] ..]. It does not, or each look is another
  thing, or one of all looks is. That may be one that was never there, and then it makes no difference."
  [often shown]
  (concat [[(- 1.0 often) [shown]] [(* often 0.5) (map vector shown)]]
          (for [look (concat shown (repeat (- all-looks (count shown)) ::never))] [(/ (* often 0.5) all-looks) (remove empty? [(filter #{look} shown) (remove #{look} shown)])])))
(defn- share [weights] (let [all (reduce + weights)] (mapv #(/ % all) weights)))
(defn- doubt-by "How likely each doubt is by all rows, if it depends on the lever in these `ways`." [ways {:keys [came open]}]
  (share (for [doubt doubts-asked]
           (* (reduce * (for [[times open] rows] (after-another doubt {:same open} {:same times})))
              (reduce + (for [[p parts] ways] (* p (reduce * (map #(after-another doubt open (what-came came %)) parts)))))))))
(defn- next-by "How likely `what` comes next if the lever shows a look." [doubts often {:keys [came open]} look what]
  (let [shown (distinct (cons look (keys came))) likely (fn [outs] (reduce + (map #(* %1 (after-another %2 open outs)) doubts doubts-asked)))
        ways (for [[p parts] (by-lever often shown) :let [here (what-came came (first (filter #(some #{look} %) parts)))]] [(* p (reduce * (map #(likely (what-came came %)) parts))) (/ (likely (update here what (fnil inc 0))) (likely here))])]
    (/ (reduce + (map (partial apply *) ways)) (reduce + (map first ways)))))
(defn- pressed "What the lever shows after a signal, {look p}, by what it showed. From 4 it went to 0 twice, and from 0 to 4 three times." [doubts showed]
  (reduce (partial merge-with +)
          (for [[look p] showed :let [[to times] ({4 [0 2] 0 [4 3]} look [nil 0])
                                      likely (fn [open outs] (reduce + (map #(* %1 (after-another %2 open outs)) doubts doubts-asked))) so-far (if to {to times} {})
                                      gives (fn [out open] (/ (likely #(if (= out %) open 5/48) (update so-far out (fnil inc 0))) (likely (constantly 5/48) so-far)))
                                      there (into {} (for [out [0 4] :when (not= out look)] [out (gives out 5/48)])) stays (gives look 1/6)]]
            (update-vals (merge-with + (assoc there look stays) {:other (- 1.0 stays (reduce + (vals there)))}) #(* p %)))))

(deftest what-is-thought-comes-to-what-the-rows-say
  ;; `what-another-place-shows-by-then-is-thought-of` asked for .95 here as well. It was .9503 as long as the doubt was learned as if it were certain that the lever matters,
  ;; which was held to be likely by .15 then. If that may be so or not it is .9484
  (let [name "algebra" {[here given] :gives [there way] :opens :keys [leads] :as world} (chains name) [state w names] (ready name 50 0 chains) belief (frames/place-belief state) by (route world w #(= there (:at %)))
        often 0.14865434503062794 later 0.21798637087247338 ; how often anything depends on something, by what was learned before that and with it
        doubts (doubt-by (by-lever often [0 4]) one-by-lever) far (fn [other] (reduce max (map (comp abs -) doubts other))) near? (fn [a b most] (< (abs (- a b)) most))
        ratio (fn [doubts presses] (let [end (reduce leads w (repeat presses given)) what (if (= 1 (:on end)) :on :stay)] (reduce + (for [[look p] (nth (iterate (partial pressed doubts) {4 1.0}) presses)] (* p (next-by doubts later gate-by-lever look what))))))]
    (is (near? later (:guarded (:memory state)) 1.0e-9))
    (is (every? true? (map #(near? %1 %2 1.0e-6) doubts (:doubts (:memory state)))) "the doubt")
    (testing "it would be told if that were learned otherwise"
      (is (every? true? (map #(near? %1 %2 1.0e-4) [0.4430 0.4008 0.1559 0.0004] (doubt-by [[1.0 [[0] [4]]]] one-by-lever))) "the lever matters for sure, as it was")
      (doseq [[what ways came] [["it never matters" [[1.0 [[0 4]]]] one-by-lever] ["it is one of these looks" [[(- 1.0 often) [[0 4]]] [often [[0] [4]]]] one-by-lever] ["it matters for sure" [[1.0 [[0] [4]]]] one-by-lever]
                                ["one look counts twice" (by-lever often [0 4]) (update-in one-by-lever [:came 0 :stay] * 2)] ["and the other" (by-lever often [0 4]) (update-in one-by-lever [:came 4 :on] * 2)]]]
        (is (< 1.0e-3 (far (doubt-by ways came))) what)))
    ;; of those that are there: from elsewhere it may come there by that signal too
    (doseq [presses [0 1 2 3 4] :let [signals (concat (repeat presses given) by) there-by-now (filter #(= (names there) (:place %)) (think state belief signals)) all (reduce + (map :weight there-by-now))
                                    end (reduce leads w signals) goes-on (likely (think state (map #(update % :weight / all) there-by-now) [way]) #(= (names (:at (leads end way))) (:place %)))]]
      (is (near? (ratio doubts presses) goes-on 1.0e-3) [presses (ratio doubts presses) goes-on]))
    (testing "what the lever shows by then"
      (doseq [presses [0 1 2 3 4] :let [showed (fn [hs] (update-vals (group-by #(let [look (get-in % [:overlay :places [0 0] :look])] (if (some? look) look 4)) hs) (comp (partial reduce +) (partial map :weight))))
                                        thought (showed (think state belief (repeat presses given))) all (reduce + (vals thought)) by-hand (nth (iterate (partial pressed doubts) {4 1.0}) presses)]]
        (is (= (set (keys by-hand)) (set (keys thought))))
        (is (every? (fn [[look p]] (near? p (/ (thought look 0.0) all) 1.0e-3)) by-hand) [presses by-hand thought])))
    (is (near? 0.9484 (ratio doubts 2) 1.0e-3))
    (is (< 1.0e-3 (- (ratio (doubt-by [[1.0 [[0] [4]]]] one-by-lever) 2) (ratio doubts 2))) "that was the .95")))

(deftest what-was-only-inferred-is-no-evidence
  ;; one looks whether the way is open, and knows by that what the lamp shows. Another one does not look. Both have seen the same of the lamp.
  ;; Then it is as it was thought, or it is not. Who looked has more against that, and may think first that this is some other place
  (doseq [name (keys chains) seed [1 2] presses [1 2] on? [true false]]
    (testing (str name " " seed ", " presses " times, " (if on? "as it was thought" "not as it was thought"))
      (let [{:keys [leads] :as world} (chains name) {[[here given] lamp] :does [[there way]] :asks} (of-ties world) [walk states] (lived-walk world seed 120 true) state (peek states)
            to (fn [[state w] at] (went world state w (route world w #(= at (:at %))))) ref (fn [state] (frames/place-ref state (first (keep-indexed (fn [i [_ w]] (when (= lamp (:at w)) i)) walk))))
            [state w :as begun] (to (to [state (second (peek walk))] lamp) here) before (as-counted world state) look (fn [on] (shown-as world state {:at lamp :on on})) was (look (:on w))
            [_ w :as quiet] (went world state w (concat (repeat presses given) (around name)))
            asked (reduce (fn [[state w] _] (let [[state w :as now] (went world state w [way])] (if (= there (:at w)) now (went world state w [(back name)])))) quiet (range 2))
            home (fn [[state w]] (let [path (route world w #(= lamp (:at %))) [state w'] (went world state w (butlast path)) end (leads w' (last path))] (sees world [state] (if on? end (update end :on #(- 1 %))) (last path))))
            [knew saw] (map home [asked quiet]) now (look (:on (second knew))) counts (fn [[state]] (:does (as-counted world state)))
            thought (reduce (fn [m {:keys [weight overlay place]}] (update m (if place (get-in overlay [:places (ref (first asked)) :look] was) :nowhere) (fnil + 0.0) weight)) {} (frames/place-belief (first asked)))
            there? (fn [[state]] (likely (frames/place-belief state) #(= (ref state) (:place %))))
            ;; what the signal does at the lamp, as rules
            rules (fn [[state]] (into #{} (comp (filter (fn [{:keys [effects]}] (some #(= (ref state) (:target %)) effects))) (map :rule-id)) (frames/feature-rules state (first (keep-indexed (fn [i [_ w]] (when (= here (:at w)) i)) walk)))))
            all-of (fn [[{:keys [guesses]}]] (into {} (filter (fn [[by]] (and (vector? by) (place/from? (first by))))) (:usual (first guesses))))]
        (is (< 0.9 (thought (look (mod (+ (:on (second begun)) presses) 2))) 1.0) "it is believed, and it might be otherwise")
        (is (= (:does before) (counts quiet) (counts asked)) "but it does not count")
        (is (= (all-of begun) (all-of quiet) (all-of asked)))
        (is (= (rules begun) (rules quiet) (rules asked)) "nor does it make a rule")
        (is (every? #(< (if on? 0.99 0.05) (there? %)) [knew saw]) "that it is there stays open, whatever is shown")
        (let [[knew saw] (map (fn [now] (to (to now here) lamp)) [knew saw])]
          (is (every? #(< 0.8 (there? %)) [knew saw]) "and it shows by what follows")
          (is (= (update (:does before) [was presses now] (fnil inc 0)) (counts saw) (counts knew)) "it counts once, now that it was seen, and whatever was thought")
          (is (= (all-of saw) (all-of knew))))))))

(deftest what-several-did-together-is-not-in-doubt
  ;; how often something else comes than before is learned from all that is filed. What several signals did together is paid for
  ;; by what each of them does, so that would count twice
  (doseq [[name seed] {"rooms" 6 "algebra" 1} :let [world (chains name)]]
    (testing name
      (let [[_ states] (lived-walk world seed 120 true) state (peek states) several? (fn [[row]] (place/several? row)) without (fn [table] (update-vals table #(into {} (remove several?) %)))
            others (-> state (update-in [:memory :frames] update-vals #(update % :table without)) (update-in [:best :rows] without)) known (fn [state] (select-keys (:memory (@#'filing/doubted state)) [:doubts :guarded :news]))]
        (is (some #(< 1 (reduce + (vals (val %)))) (filter several? (mapcat val (:rows (:best state))))))
        (is (= (known others) (known state)))))))

(deftest what-it-was-found-to-show-is-changed-as-well
  ;; it is put somewhere and never goes to see the lamp in this visit. By whether the way is open it knows what that shows. Then
  ;; it gives the signal, and knows that it is the other way round. In the visits before it saw the lamp each time before it gave the signal
  (doseq [[name start] {"rooms" [1 0] "algebra" 2} on [0 1]]
    (testing (str name " " on)
      (let [{:keys [leads] :as world} (chains name) {[[here given] lamp] :does [[there way]] :asks} (of-ties world)
            untouched? (fn [visit] (nil? (some #{[here given]} (map (fn [[[_ w] [signal]]] [(:at w) signal]) (partition 2 1 (take-while #(not= lamp (:at (second %))) visit))))))
            visits (for [i (range 4)] (first (filter untouched? (map #(walked (assoc-in world [:from :on] (mod i 2)) % 60) (iterate inc (* 100 (inc i))))))) walk (vec (apply concat visits)) known (peek (lived world (knowing world (first visits) true) walk))
            blind (assoc world :leads (fn [w signal] (let [to (leads w signal)] (if (= lamp (:at to)) w to)))) to (fn [[state w] at] (went world state w (route blind w #(= at (:at %))))) beyond (peek (:opens world))
            leads-on (fn [[state]] (likely (think state (frames/place-belief state) [way]) #(= (frames/place-ref state (first (keep-indexed (fn [i [_ w]] (when (= beyond (:at w)) i)) walk))) (:place %))))
            begun {:at start :on on} [state w :as at-gate] (to [(frames/observe known nil (sensed world begun)) begun] there) [state w :as asked] (went world state w [way]) back-there (to asked there)
            [state w] (to back-there here) changed (to (went world state w [given]) there)]
        (is (< 0.2 (leads-on at-gate) 0.8) "nobody can tell")
        (is (if (= 1 on) (< 0.8 (leads-on back-there)) (< (leads-on back-there) 0.2)) "now it knows")
        (is (if (= 1 on) (< (leads-on changed) 0.2) (< 0.8 (leads-on changed))) "and what it is after the signal")))))

(deftest what-was-never-seen-is-not-kept
  ;; it does something to the lamp for the first time, and by the way that is open then it can tell that the lamp shows something new. It does not go to see, and is put somewhere else
  (doseq [[name {:keys [from leads tied] [here given] :gives [there way] :opens :as world}] chains]
    (testing name
      (let [lamp (peek (first tied)) blind (assoc world :leads (fn [w signal] (let [to (leads w signal)] (if (= lamp (:at to)) w to))))
            goes (fn [walk world at & signals] (reduce (fn [walk signal] (conj walk [signal (leads (second (peek walk)) signal)])) walk (concat (route world (second (peek walk)) #(= at (:at %))) signals)))
            walk (-> [[nil from]] (goes world lamp) (goes world there way way) (goes world here) (goes blind there way) (goes world here given) (goes blind there way) (goes blind there way)) state (peek (lived world (knowing world walk true) walk))
            before (frames/place-belief state) state (frames/observe state nil (sensed world from)) looks (set (keys (get-in state [:senses :look :looks]))) rows (for [{:keys [table]} (vals (get-in state [:memory :frames])) rows (vals table)] rows)]
        (is (= [{:look :other}] (vals (:places (:overlay (first (sort-by (comp - :weight) (filter :place before))))))) "it knows that something is there that it never saw")
        (is (= #{} (into #{} (comp (mapcat place/shown) (remove looks)) rows)) "but only what was sensed is known of a place")
        (is (= #{} (into #{} (comp (mapcat keys) (mapcat (comp vals #(nth % 2 nil))) (remove looks)) rows)) "and of what came where that was asked for")
        (let [shown (into #{} (comp (filter #(= there (:at %))) (map #(second (looks/learn (get-in state [:senses :look]) (sensed world %))))) (map second walk))]
          (is (= (count (filter (fn [[[_ w] [signal]]] (= [there way] [(:at w) signal])) (partition 2 1 walk)))
                 (reduce + (for [{:keys [table size]} (vals (get-in state [:memory :frames])) :when (:met size) rows (vals table) [[look signal] outs] rows :when (and (= way signal) (shown look))] (reduce + (vals outs)))))
              "what came of it was seen, and that is known, if not by what"))))))

(deftest what-a-signal-does-there-it-may-do-each-time
  ;; nobody ever saw what it does. If it did nothing at first it does nothing later as well. So that all is as it was
  ;; does not get less likely each time the signal comes
  (doseq [name (keys worlds)]
    (testing name
      (let [{:keys [tied leads] :as world} (worlds name) [[_ [here given] there]] tied walk (walked world 1 120) at? (fn [place [_ w]] (= place (:at w)))
            n (first (filter (fn [n] (let [some-of (take n walk)] (and (some (partial at? there) some-of) (at? here (last some-of))))) (range 2 120))) w (second (nth walk (dec n)))
            state (peek (lived world (assoc (knowing world walk false) :ties [[:does (dec n) (first (keep-indexed (fn [i now] (when (at? there now) i)) walk))]]) (take n walk)))
            [once thrice often] (map (fn [times] (let [[state] (went world state w (repeat times given)) belief (frames/place-belief state)] (likely belief #(and (:place %) (empty? (:places (:overlay %))))))) [1 3 12])]
        (is (= {} (as-seen world :on (take n walk))))
        (is (< 0.4 often (+ 0.05 thrice)) (pr-str once thrice often))
        (is (< (abs (- thrice often)) 0.05))))))

(deftest what-nobody-saw-stays-open
  ;; it was at the lamp once, and gave the signal so many times since. It never saw what that does
  (doseq [name (keys chains) presses [1 2 3]]
    (testing (str name " " presses)
      (let [{:keys [from] :as world} (update (chains name) :tied #(take 1 %)) {[[here given] lamp] :does} (of-ties world) walk (goes world (goes-to world (goes-to world [[nil from]] lamp) here) (repeat presses given))
            state (peek (lived world (knowing world walk true) walk)) belief (frames/place-belief state)
            shown (reduce (fn [m {:keys [weight overlay place]}] (if place (update m (get (first (vals (:places overlay))) :look :as-it-was) (fnil + 0.0) weight) m)) {} belief)]
        (is (= 0 (reduce + 0 (vals (:does (as-counted world state))))))
        (is (< (abs (- 1.0 (reduce + (map :weight belief)))) 1e-9))
        (is (every? #(< 0.1 (get shown % 0.0) 0.9) [:as-it-was :other]) "it may be as it was, or something that it never saw")))))

(deftest what-was-not-seen-in-this-visit-is-open-as-well
  ;; when it came there the lever was sometimes on and sometimes off. So whether the way leads on is open until it has been there
  (doseq [[name {:keys [from leads] :as world}] levers]
    (testing name
      (let [{[[there way] lever] :asks} (of-ties world) visits (for [[seed on] [[1 0] [2 1] [3 0] [4 1]]] (walked (assoc-in world [:from :on] on) seed 60)) walk (vec (apply concat visits)) known (peek (lived world (knowing world (first visits) true) walk))
            to-gate (fn [on] (let [from (assoc from :on on)] (reductions (fn [[_ w] signal] [signal (leads w signal)]) [nil from] (route (assoc world :leads (fn [w signal] (let [to (leads w signal)] (if (= lever (:at to)) w to)))) from #(= there (:at %))))))
            names (into {} (map-indexed (fn [moment [_ {:keys [at]}]] [at moment])) walk)]
        (doseq [on [0 1] :let [state (peek (lived world known (to-gate on))) belief (frames/place-belief state) ref #(frames/place-ref state (names %)) beyond (ref (peek (:opens world))) leads-on (likely (think state belief [way]) #(= beyond (:place %)))]]
          (is (< 0.2 leads-on 0.8) "nobody can tell")
          (let [before (:asks (as-counted world state)) [state w] (went world state {:at there :on on} [way]) after (:asks (as-counted world state)) lever-shows (fn [on] (likely (frames/place-belief state) (elsewhere? (frames/place-ref state (names lever)) (shown-as world state {:at lever :on on}))))]
            (is (= (update before nil (fnil inc 0)) after) "what comes of it is counted, and not by what it was, as nobody saw that")
            (is (< (lever-shows (- 1 on)) 0.1 0.8 (lever-shows on)) "but by that it is known")))))))

;; -------------------------------------------------------------------- read as rules

(defn- one-alone
  "When the signal that matters was given and what it did was found, if it came once and no more
  in between: {what was left there #{moment ..}}."
  [{[here given] :gives [there] :opens} walk]
  (peek (reduce (fn [[was before since told] [moment [signal {:keys [at on]}]]]
                  (let [since (cond-> since (= [here given] [before signal]) (conj moment))]
                    (if (= there at) [on at [] (cond-> told (and was (not= there before) (= 1 (count since))) (update was (fnil into #{}) (conj since moment)))] [was at since told])))
                [nil nil [] {}] (map-indexed vector walk))))

(deftest what-a-signal-does-elsewhere-is-a-rule-of-where-it-is-given
  (doseq [[name {[here given] :gives [there] :opens :keys [signals] :as world}] worlds seed [1 6]]
    (testing (str name " " seed)
      (let [[walk states] (lived-walk world seed 120 true) state (peek states) ref (fn [place] (frames/place-ref state (first (keep-indexed (fn [i [_ w]] (when (= place (:at w)) i)) walk))))
            looks (mapv #(shown-as world state {:at there :on %}) [0 1]) seen (one-alone world walk) sure (:reading (first (sort-by (comp - :weight) (frames/place-belief state))))
            far (filter #(= [(ref there)] (map :target (:effects %))) (frames/feature-rules state (ref here)))]
        (doseq [was [0 1] :let [[told & more] (filter #(= #{(looks was)} (get-in % [:guard :there (ref there) :look])) (filter #(< 0.1 (:weight %)) far))]]
          (is (empty? more) "it is told once")
          (is (= [given {:at #{(ref here)} :there {(ref there) {:look #{(looks was)}}}}] ((juxt :signal :guard) told)) "it asks for what stands there, and tells of no other place")
          (is (= [{:target (ref there) :before #{[:look (looks was)]} :after #{[:look (looks (- 1 was))]}}] (:effects told)))
          (is (< 0.9 (:weight told)))
          (is (= [(seen was) #{(ref here)}] ((juxt :provenance :place-refs) (get-in told [:readings sure]))) "it was seen when it was given and when it was found, if nothing else came in between"))
        (is (every? (set signals) (keep :signal (frames/feature-rules state (ref there)))) "where it does something it is not given")
        (is (empty? (filter #(= given (:signal %)) (frames/guarded-links state (ref there)))))))))

(deftest a-rule-tells-what-it-asks-of-another-place
  (doseq [[name {[here] :gives [there way to] :opens :as world}] levers seed [1 2]]
    (testing (str name " " seed)
      (let [[walk states] (lived-walk world seed 120 true) state (peek states) moments (fn [so?] (into #{} (keep-indexed (fn [i steps] (when (so? steps) i))) (partition-all 2 1 walk))) ref (fn [place] (frames/place-ref state (reduce min (moments (fn [[[_ w]]] (= place (:at w)))))))
            [off on] (mapv #(shown-as world state {:at here :on %}) [0 1]) sure (:reading (first (sort-by (comp - :weight) (frames/place-belief state))))
            links (filter #(= way (:signal %)) (frames/guarded-links state (ref there))) if-so (fn [look] (filter #(true? (place/holds? (select-keys (:guard %) [:there]) {:there {(ref here) {:look look}}})) links)) told (first (if-so on))]
        (is (= {(ref here) {:look #{on}}} (get-in told [:guard :there])))
        (is (= #{(ref there)} (get-in told [:guard :at])))
        (is (= (ref to) (:to told)))
        (is (< 0.9 (:weight told)))
        (is (= (into #{} (map inc) (moments (fn [[[_ w] [signal w']]] (and (= [there way] [(:at w) signal]) (= to (:at w')))))) (get-in told [:readings sure :provenance])) "each time that it led on, and no other")
        (is (< (reduce + 0.0 (map :weight (if-so off))) 0.1) "if it is off there is no way")))))

(deftest a-rule-tells-what-comes-if-the-other-place-was-not-seen
  ;; in half of the visits the agent tries the way before it saw the lever. What came of that then is known as well
  (doseq [[name {[here] :gives [there way beyond] :opens :keys [from leads] :as world}] levers]
    (testing name
      (let [visits (for [i (range 6)] (let [from (assoc from :on (if (= i 4) 1 0)) blind (assoc world :leads (fn [w signal] (let [to (leads w signal)] (if (= here (:at to)) w to)))) begun [[nil from]]]
                                        (goes world (if (even? i) (goes world begun (conj (route blind from #(= there (:at %))) way)) begun) (map first (rest (walked (assoc world :from (second (peek (if (even? i) (goes world begun (conj (route blind from #(= there (:at %))) way)) begun)))) (+ 5 i) 40))))))
            walk (vec (apply concat visits)) state (peek (lived world (knowing world (vec (apply concat (reverse visits))) false) walk))
            moments (fn [so?] (keep-indexed (fn [i steps] (when (so? steps) i)) (partition-all 2 1 walk))) tie [:asks (last (moments (fn [[[_ w] [signal]]] (= [there way] [(:at w) signal])))) (last (moments (fn [[[_ w]]] (= here (:at w)))))]
            state (peek (lived world (assoc (ruled/known-to (ruled/by-moves (:moves world))) :ties [tie]) walk)) ref (fn [place] (frames/place-ref state (first (moments (fn [[[_ w]]] (= place (:at w)))))))
            blind (assoc world :leads (fn [w signal] (let [to (leads w signal)] (if (= here (:at to)) w to)))) [state] (went world (frames/observe state nil (sensed world from)) from (route blind from #(= there (:at %))))
            ;; by the likeliest reading, whatever that calls the place
            {:keys [place reading] :as sure} (first (sort-by (comp - :weight) (frames/place-belief state))) foretold (likely (think state [(assoc sure :weight 1.0)] [way]) #(and (:place %) (not= place (:place %))))
            links (filter #(and (= way (:signal %)) (true? (place/holds? (dissoc (:guard %) :at) {:shows {:look (shown-as world state {:at there :on 0})} :agent {} :there (constantly {})}))) (frames/guarded-links state place)) weight (fn [links] (reduce + 0.0 (keep #(get-in % [:readings reading :weight]) links)))]
        (is (< 0.01 foretold 0.95) "nobody can tell")
        (is (< (abs (- foretold (weight links))) 0.05) "and the rules say so"))))
  (testing "each look that the other place had by then has a rule, and so has that nobody saw it"
    (with-redefs [place/place-rules (fn [& _] [{:signal :open :to :beyond :weight 0.3 :guard {:there {[::place/there 3] #{nil 5}}}}]) inference/at-moment (constantly :lever) inference/known-at (constantly nil)]
      (is (= [{:lever {:look #{nil}}} {:lever {:look #{5}}}] (map #(get-in % [:guard :there]) (@#'generative/rules-there (assoc frames/nothing :senses {:look nil} :nats (constantly 0.0) :alike (constantly 0.0) :before {:memory (@#'memory/none)} :memory (@#'memory/none)) {:rows {} :said {} :usual {}} [0 []] (constantly true))))))))

(deftest what-is-done-elsewhere-keeps-all-that-its-rule-asks-for
  (with-redefs [inference/tied-by (fn [& _] [[:does :here :press :far [::place/from 3]]]) generative/rules-there (fn [_ _ place _] (when (= :far place) [{:signal [::place/from 3] :of 7 :weight 0.5 :guard {:at #{:far} :shows {:look #{1}} :agent {:hand #{2}} :there {:third {:look #{4}}}} :effects [{:target :current-place}]}]))]
    (is (= [{:signal :press :weight 0.5 :guard {:at #{:here} :agent {:hand #{2}} :there {:third {:look #{4}} :far {:look #{1}}}} :effects [{:target :far}]}]
           (@#'generative/rules-given {} {} :here)))))

(deftest a-rule-tells-of-what-was-seen-and-not-of-what-came-since
  ;; the lamp was seen on, and the signal that changes it came since. That the way is open then does not tell what comes of it with the lamp on
  (doseq [[name seeds] {"rooms" [1 3] "algebra" [11 38]} seed seeds]
    (testing (str name " " seed)
      (let [{[there way to] :opens :as world} (chains name) {[_ lamp] :asks} (of-ties world) [walk states] (lived-walk world seed 120 true) state (peek states) seen (seen-by world :on walk)
            first-at (fn [place] (first (keep-indexed (fn [i [_ w]] (when (= place (:at w)) i)) walk))) ref #(frames/place-ref state (first-at %)) sure (:reading (first (sort-by (comp - :weight) (frames/place-belief state))))
            gave (for [moment (range 1 (count walk)) :let [[[_ w] [signal now]] [(walk (dec moment)) (walk moment)] [was n] (seen (dec moment))] :when (and (= [there way] [(:at w) signal]) was)] {:moment moment :was was :since n :on? (= to (:at now))})
            told (fn [on] (into #{} (comp (filter #(and (= way (:signal %)) (= {:look #{(shown-as world state {:at lamp :on on})}} (get-in % [:guard :there (ref lamp)])))) (mapcat #(get-in % [:readings sure :provenance]))) (frames/guarded-links state (ref there))))]
        (is (some #(and (pos? (:since %)) (:on? %)) gave) "it led on as well when nobody had seen the lamp since")
        (is (= (into #{} (comp (filter #(and (zero? (:since %)) (= 1 (:was %)) (:on? %))) (map :moment)) gave) (told 1)))
        (is (= #{} (told 0)))))))

(deftest what-is-foretold-tells-which-rules-reach-elsewhere
  (doseq [name (keys worlds) seed [1 6]]
    (let [{[here given] :gives [there] :opens :keys [signals] :as world} (worlds name) [state w names] (ready name seed) looks (mapv #(shown-as world state {:at there :on %}) [0 1])
          rule (fn [was] (:rule-id (first (filter #(= [given #{(looks was)}] [(:signal %) (get-in % [:guard :there (names there) :look])]) (frames/feature-rules state (names here)))))) likeliest (fn [belief] (first (sort-by (comp - :weight) belief)))
          once (think state (frames/place-belief state) [given]) twice (think state once [given])]
      (testing (str name " " seed)
        (is (contains? (:applied-rules (likeliest once)) (rule (:on w))))
        (is (= [true false] (map (partial contains? (:applied-rules (likeliest twice))) [(rule (- 1 (:on w))) (rule (:on w))])) "by what it is like there by then")
        (is (not-any? #{(rule 0) (rule 1)} (:applied-rules (likeliest (think state (frames/place-belief state) [(first (remove #{given} signals))])))) "no other signal does that")
        (doseq [{:keys [reading weight] :as one} (frames/place-belief state) :when (< 0.001 weight)
                :let [after (think state [(assoc one :weight 1.0)] [given]) comes (/ (likely after (elsewhere? (names there) (looks (- 1 (:on w))))) (likely after :place)) ; of all that is told of the place itself
                      told (reduce + 0.0 (for [{:keys [effects readings] :as rule} (frames/feature-rules state (names here)) :when (and (= given (:signal rule)) (= #{(looks (:on w))} (get-in rule [:guard :there (names there) :look])) (= #{[:look (looks (- 1 (:on w)))]} (:after (first effects))))] (/ (get-in readings [reading :weight] 0.0) weight)))]]
          (is (<= -1.0e-9 (- comes told) 0.01) (pr-str "as each reading has it" reading comes told)))))))

;; ----------------------------------------------------------------- and it is found out

(defn- looking "One that was told how signals lead on, and looks for what else there is to know." [world]
  (let [{:keys [rulesets] :as state} (knowing world nil false)] (assoc state :held rulesets :next-fit (:next-fit frames/nothing) :asked {:rules 0 :ties 3 :readings 1 :views 7})))

(defn- as-told "Which places an agent takes to have to do with each other, as which signal it is, given where, and which other place." [{:keys [ties log] :as state}]
  (set (for [[kind given there] ties] [kind (first (log (inc given))) (frames/place-ref state given) (frames/place-ref state there)])))

(defn- all-costs "What all that was sensed costs one that knows which places have to do with each other, and to say so." [{:keys [rulesets] :as state} ties]
  (let [now (@#'filing/lived (assoc state :ties ties) rulesets true)] (+ (@#'filing/in-hindsight now) (@#'filing/tie-price now))))

(deftest which-places-have-to-do-with-each-other-is-found-out
  ;; nobody tells it, and how signals lead on it knows. In some of these walks there is not enough to see to make up for what
  ;; it takes to say so, or only later. As long as it is not clear both is followed: that there is such a thing, and that there is none
  (let [found (for [[kind worlds] {:gates worlds :levers levers} [name {:keys [tied] :as world}] worlds seed ({"rooms" [1 2] "algebra" [1 5]} name)]
                (let [world (assoc world :keen (= :levers kind)) walk (walked world seed 150) states (lived world (looking world) walk) state (peek states) at (fn [place] (frames/place-ref state (first (keep-indexed (fn [i [_ w]] (when (= place (:at w)) i)) walk))))
                      truth (:ties (knowing world walk true)) told (into #{} (map (fn [[kind [place signal] there]] [kind signal (at place) (at there)])) tied)
                      more (- (double (all-costs state truth)) (double (all-costs state []))) pays? (= told (as-told state))
                      since (count (take-while #(not= (:ties state) (:ties %)) states))
                      then (filter #(< since %) (if (= :levers kind) (when-given world walk) (unseen world walk)))]
                  (testing (str kind " " name " " seed)
                    (is (contains? (cond (< more -3.0) #{told} (< 3.0 more) #{#{}} :else #{told #{}}) (as-told state)) "that if it pays, and nothing else")
                    (when (< (abs more) 3.0) (is (every? (set (map :ties (@#'filing/by-each state))) [truth []]) "and as long as that is not clear the other as well"))
                    (when pays?
                      (is (every? (fn [moment] (let [[signal w] (walk moment)] (= (sensed world w) (frames/expected (states (dec moment)) signal)))) then) "so it is foretold right from then on")))
                  [kind name (and pays? (count then))]))]
    (is (= #{[:gates "rooms"] [:gates "algebra"] [:levers "rooms"] [:levers "algebra"]} (into #{} (comp (filter (comp pos? #(or % 0) peek)) (map pop)) found)) "each is found in one of them, and in time to tell")))

;; Two signals of which one does something elsewhere, and the other one came as often between any two times that this was seen, for the first 64 steps
(def ^:private together {"rooms" [299 [[1 0] :d]] "algebra" [151 [1 :triple]]})

(def ^:private together-65
  (memoize (fn [name seed]
             (let [world (worlds name)
                   walk (walked world seed 130)]
               (peek (lived world (looking world) (subvec walk 0 65)))))))

(defn- by-ties "How likely it is by each of the `:ties` that explain what was sensed, and nil by all that is not followed, as a belief has it." [belief]
  (reduce (fn [m {:keys [reading weight]}] (update m (second (peek reading)) (fnil + 0.0) weight)) {} belief))
(defn- without "The world if a signal that is given somewhere leads nowhere, to find a way that does without it." [world [place signal]] (update world :leads (fn [leads] (fn [w given] (if (= [place signal] [(:at w) given]) w (leads w given))))))

(deftest what-explains-it-as-well-is-held-as-well
  ;; two signals were always given both. Nobody can tell which of them does it, so the agent may not take either for certain
  (doseq [[name [seed other]] together]
    (testing name
      (let [{:keys [tied leads] :as world} (worlds name) [[kind given there]] tied walk (walked world seed 130) all-ties (fn [tied] (:ties (knowing (assoc world :tied tied) walk true))) [right wrong] (map (comp all-ties vector) [[kind given there] [kind other there]])
            w (second (walk 64)) state (together-65 name seed) belief (frames/place-belief state) held (by-ties belief) alone (into {} (map (juxt identity #(all-costs state %))) (remove nil? (keys held)))
            least (reduce min (vals alone)) sum (reduce + (map #(Math/exp (- least %)) (vals alone))) ref (fn [state at] (frames/place-ref state (first (keep-indexed (fn [i [_ w]] (when (= at (:at w)) i)) walk))))
            to (fn [[state w] at & avoided] (went world state w (route (reduce without world avoided) w #(= at (:at %)))))]
        (is (= [] (take 3 (@#'structure-test/strange state))))
        (is (close? 1.0 (reduce + (vals held))))
        (is (< 0.8 (+ (held right) (held wrong))) (pr-str held))
        (doseq [[ties nats] alone] (is (< (abs (- (held ties) (* (- 1.0 (get held nil 0.0)) (/ (Math/exp (- least nats)) sum)))) 0.02) (pr-str "each is as likely as it is if it is asked alone" ties held alone)))
        (let [told (frames/explanations state)]
          (is (= [#{} #{}] (map :own (take 2 told))))
          (is (= (into #{} (map (fn [ties] (into #{} (map (fn [[kind given there]] [kind (first (walk (inc given))) (frames/place-ref state given) (frames/place-ref state there)])) ties))) [right wrong]) (into #{} (map :ties) (take 2 told))) "and that is told")
          (is (every? true? (map close? (map :weight told) (sort > (map held [right wrong])))))
          (is (close? 1.0 (reduce + (map :weight told)))))
        (doseq [[ties signal] {right given wrong other} :let [world (assoc world :tied [[kind signal there]])]]
          (is (= (as-seen world (partial shown-as world state) (subvec walk 0 65)) (as-counted world (first (filter #(= ties (:ties %)) (cons state (:others state)))))) "each counts what was seen, and once"))
        (testing "in thought"
          (let [[state w] (to [state w] there) before (shown-as world state {:at there :on (:on w)}) after (shown-as world state {:at there :on (- 1 (:on w))})]
            (doseq [[[at signal] ties] {given right other wrong}]
              (let [[state w] (to [state w] at given other) belief (frames/place-belief state) all (think state belief [signal]) p ((by-ties belief) ties)
                    mine (filter #(and (= signal (:signal %)) (= (ref state there) (:target (first (:effects %)))) (= {:look #{before}} (get-in % [:guard :there (ref state there)]))) (frames/feature-rules state (ref state at)))]
                (is (= before (shown-as world state {:at there :on (:on w)})) "on the way neither of them was given")
                (is (close? 1.0 (reduce + (map :weight all))))
                (is (< (* 0.8 p) (likely all (elsewhere? (ref state there) after)) (* 1.05 p)) "it does something there as far as that is held, and does not as far as the other is")
                (is (< (* 0.8 p) (reduce + (map :weight mine)) (* 1.05 p)))
                (is (= #{ties} (into #{} (mapcat (comp (partial map (comp second peek)) keys :readings)) mine)) "so it is a rule by that alone")))))
        (testing "what shows it"
          ;; only one of them is given, and it goes to see
          (doseq [[at signal :as one] [given other] :let [others (remove #{one} [given other]) [_ w :as begun] (to (apply to [state w] there others) at (first others))]]
            (let [[state w] (went world (first begun) w [signal]) way (vec (route (reduce without world [given other]) w #(= there (:at %)))) [before at-last] (went world state w (pop way))
                  ;; what two of them do together is asked by what each does as long as it is only thought of
                  asked (asked-for world (update before :others (partial filterv #(= 1 (count (:ties %)))))) seen (went world before at-last [(peek way)]) held (by-ties (frames/place-belief (first seen)))]
              (is (= [] (otherwise asked)) "what comes is as likely as all ways to explain it have it, each as far as it is held")
              (is (< 0.2 (Math/exp (:log-likelihood (frames/observe-transition before {:signal (peek way) :shows {:look (sensed world (second seen))}} {}))) 0.7) "so it is no surprise, whichever it is")
              (is (< 0.9 (held right)) (pr-str signal held))
              (is (< (get held wrong 0.0) 0.1)))))))))

(deftest it-is-asked-with-as-many-guesses-as-it-takes
  ;; what may explain it is asked with few guesses first. In these walks the right one is lost early with so few, and then all that was sensed seems to be dear, whatever explains it
  (doseq [[name seed] {"rooms" 8 "algebra" 65}]
    (testing name
      (let [world (worlds name) walk (walked world seed 64) state (peek (lived world (looking world) walk)) right (:ties (knowing world walk true))
            dearer (fn [state guesses] (- (double (@#'filing/in-hindsight (@#'filing/lived (assoc state :most guesses) (:rulesets state) true))) (double (@#'filing/in-hindsight state))))]
        (is (< 1.0 (dearer (assoc state :ties []) 4)) "few are not enough")
        (is (some #{right} (map :ties (@#'filing/by-each state))) "what a signal does elsewhere is found all the same")))))

(deftest what-is-not-followed-any-more-has-its-share
  ;; once something tells them apart the one that is far less likely is not gone on with. How likely it was by then stays open
  (doseq [[name [seed]] together]
    (testing name
      (let [world (worlds name) walk (walked world seed 126) states (lived world (together-65 name seed) (subvec walk 65)) state (peek states) told (frames/explanations state) belief (frames/place-belief state)
            now (dec (count (:log state))) {followed true gone false} (group-by #(= now (:asked %)) told) left (:given-up state)]
        (is (seq gone))
        (is (= (inc (count (:others state))) (count followed)))
        (is (every? (fn [[nats moment]] (and (<= 10.0 nats) (< 0 moment now))) (vals left)) "each was ten nats behind when it was given up")
        (is (every? (fn [{:keys [weight]}] (<= 0.0 weight (Math/exp -10.0))) gone))
        (is (<= (reduce + (map :weight gone)) (+ (likely belief (comp nil? :place)) 1.0e-12)) "nothing is known of what that would be")
        (is (close? 1.0 (reduce + (map :weight told))))
        (is (= (set (map @#'filing/way (cons state (:others state)))) (disj (set (map (comp peek :reading) belief)) nil)) "and what is believed is by those that are followed")))))

(deftest what-is-followed-is-asked-again
  ;; whenever all is gone through once more, though nothing new is asked for and nothing says that it would be a good idea.
  ;; Each goes on with as many guesses as it is likely, and by whatever moments it is called it is there once
  (doseq [[name [seed]] together]
    (testing name
      (let [world (worlds name) state (together-65 name seed) ways (fn [state] (sort-by @#'filing/in-all (@#'filing/by-each state))) [one other :as followed] (ways state)
            nothing-new (assoc state :asked {:rules 0 :ties 0 :readings 0 :views 0}) again (ways (@#'filing/again nothing-new)) read (@#'filing/as-read state)
            ;; the last time that the signal was given there
            otherwise (fn [[kind given there]] (let [of (fn [moment] [(:at (read moment)) (:signal (read (inc moment)))])] [kind (last (filter #(= (of given) (of %)) (range (dec (count read))))) there]))]
        (is (= (set (map :ties followed)) (set (map :ties again))))
        (is (< 1 (count followed)))
        (is (every? (fn [[a b]] (< (abs (- (@#'filing/in-all a) (@#'filing/in-all b))) 1.0)) (map vector (take 2 followed) (take 2 again))) "and it costs what it did")
        (is (< 4 (count (:guesses other)) (* 2 (count (:guesses one)))) "both are as likely")
        (doseq [ties (map :ties [one other]) :let [called (mapv otherwise ties) rivals (map (juxt @#'filing/says @#'filing/as) (map #(assoc nothing-new :ties %) [ties called]))]]
          (is (not= ties called))
          (is (= 1 (count (filter #(= ties (proposals/named read (:ties %))) (@#'filing/tied nothing-new (:memory state) rivals))))))))))

(deftest however-dear-it-is-it-is-held-if-none-is-given-up
  ;; in these walks it saves a lot to say what a signal does elsewhere. That it does nothing is ten nats dearer once the visit is over, and is only gone on with if all is
  (doseq [[name world] worlds]
    (testing name
      (let [[w1 states1] (lived-walk world 1 160 true)
            w2 (vec (take 5 (walked world 2 20)))
            walk (into w1 w2)
            base (if (= (knowing world w1 true) (knowing world walk true))
                   (peek (lived world (peek states1) w2))
                   (peek (lived world (knowing world walk true) walk)))
            {:keys [ties] :as state} (assoc base :asked {:rules 0 :ties 0 :readings 0 :views 0}) rival (assoc state :ties [])
            followed (fn [ways] (map :ties (@#'filing/tied (assoc state :ways ways) (:memory state) [[(@#'filing/says rival) (@#'filing/as rival)]])))]
        (is (seq ties))
        (is (< 10.0 (- (all-costs state []) (all-costs state ties))))
        (is (= [ties] (followed 3)))
        (is (= #{ties []} (set (followed :all))))))))

(deftest what-only-goes-along-with-it-is-given-up
  ;; for half of the walk another signal came whenever this one did, and explains all as well. Whoever holds
  ;; that one finds out, though it still explains a lot, and to hold both would never pay
  (doseq [[name seed other] [["rooms" 8 [:does [[2 0] :d] [2 1]]] ["algebra" 121 [:does [1 :triple] 4]]]]
    (testing name
      (let [{:keys [tied] :as world} (worlds name) walk (walked world seed 130) [right wrong] (map #(:ties (knowing (assoc world :tied %) walk true)) [tied [other]])
            state (peek (lived world (looking world) (subvec walk 0 64))) later (peek (lived world (assoc state :ties wrong) (subvec walk 64)))]
        (is (< (abs (- (all-costs state right) (all-costs state wrong))) 0.01) "nobody can tell yet")
        (is (= right (:ties later)))
        (is (< (all-costs later right) (all-costs later wrong) (all-costs later [])))))))

(deftest all-that-is-asked-begins-with-the-same
  ;; how much is alike, new or in doubt is learned whenever all is gone through. If one was asked with what was
  ;; learned by another one it would be cheaper for that alone
  (doseq [[name seed] {"rooms" 3 "algebra" 5}]
    (testing name
      (let [world (worlds name) state (peek (lived world (looking world) (walked world seed 100))) whole @#'filing/lived began (atom [])]
        (with-redefs-fn {#'filing/lived (fn [state rulesets leads? & [most]] (swap! began conj [(count (:ties state)) (@#'memory/odds (:memory state))]) (whole state rulesets leads? most))}
          #(@#'filing/again state))
        (is (< 1 (count (distinct (map first @began)))) "with ties and without them")
        (is (= 1 (count (distinct (map second @began)))))))))

(deftest it-takes-nothing-that-frames-do-not-have
  ;; which places have to do with each other is told by moments when the agent was there, and what was done
  ;; there by rows of that place, in this visit and in the next one
  (doseq [[kind by-name] {:gates worlds :levers levers :chains chains} [name {:keys [tied] :as world}] by-name]
    (testing (str kind " " name)
      (let [visits [(walked world 3 60) (walked world 4 40)] states (lived world (knowing world (first visits) true) (apply concat visits)) over (@#'filing/ended (peek states))
            rows (for [[_ {:keys [table size]}] (get-in over [:memory :frames]) :when (:met size) [_ rows] table [[_ signal had]] rows] [signal had])]
        (is (= [] (into [] (comp (mapcat @#'structure-test/strange) (take 3)) states)) "on the way")
        (is (= [] (take 3 (@#'structure-test/strange over))) "and when the visit is over")
        (is (= [] (take 3 (@#'structure-test/of-pieces over))) "all that is filed says what was sensed, no more and no less")
        (is (= (contains? (set (map first tied)) :does) (boolean (some (comp place/from? first) rows))) "what a signal does elsewhere is told there")
        (is (= (contains? (set (map first tied)) :asks) (boolean (some (fn [[_ had]] (some vector? (keys had))) rows))) "what a signal asks for is told where it was given")))))

(deftest what-may-hold-and-was-not-asked-is-told
  (doseq [[name {:keys [from leads] [here given] :gives [there] :opens :as world}] worlds]
    (testing name
      (let [through (fn [asked] (reduce (fn [{:keys [state]} [signal w]] (frames/observe-transition state {:signal signal :shows {:look (sensed world w)}} {:asked {:rules asked :ties asked}})) {:state frames/nothing} (walked world 3 63)))
            few (through 1) all (through 1000) next (frames/observe-transition (:state few) {:signal given :shows {:look (sensed world from)}} {})]
        (is (= [false true] (map :all-asked? [few all])) "all was gone through again just now, and there were more rules to ask for than one")
        (is (< 0 (:rules (:left-out few))))
        (is (= {:rules 0 :ties 0 :readings 0 :views 0} (:left-out all)))
        (is (= [false (:left-out few)] ((juxt :all-asked? :left-out) next)) "that is so until all is gone through again"))
      ;; it changed once since the agent left, and twice it did not. Each signal that came only then may have done it
      (let [goes (fn [walk at & signals] (reduce (fn [walk signal] (conj walk [signal (leads (second (peek walk)) signal)])) walk (concat (route world (second (peek walk)) #(= at (:at %))) signals)))
            there-first (goes [[nil from]] there) away (:at (second (peek (pop there-first)))) walk (-> there-first (goes here given) (goes there) (goes away) (goes there) (goes away) (goes there))
            state (peek (lived world (knowing world walk false) walk)) may-be (count (proposals/tied (@#'filing/as-read state) [])) tied (fn [asked] (first (@#'filing/tied (assoc-in state [:asked :ties] asked) (:memory state) [])))]
        (is (< 3 may-be))
        (is (= [(dec may-be) (- may-be 3) 0] (map #(get-in (tied %) [:left-out :ties]) [1 3 may-be])))
        (is (= [] (:ties (tied may-be))) "once is not enough to say which it was")))))

(deftest nothing-is-made-up-where-nothing-changes-elsewhere
  (doseq [[name {[here given] :gives :keys [from leads] :as world}] worlds]
    (testing name
      (let [quiet (assoc world :leads (fn [w signal] (if (= [here given] [(:at w) signal]) w (leads w signal)))) walk (walked quiet 1 130)]
        (is (empty? (:ties (peek (lived quiet (looking quiet) walk)))))))))
