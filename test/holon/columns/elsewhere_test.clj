(ns holon.columns.elsewhere-test
  "What a signal does at a place where the agent is not. It finds out once it comes
  there, and what it then finds is told by what it did since it left. And what a signal does
  here may depend on what another place shows."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frames :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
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

(defn- sensed [{:keys [see]} w] (walks/pattern (see w)))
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

(defn- lived "The states along a walk, one for each moment." [world state walk]
  (vec (rest (reductions (fn [state [signal w]] (frames/observe state signal (sensed world w))) state walk))))

(defn- unseen
  "When the agent came where the signal does something and that had changed since it left: the
  moments, but for the first time that it changed in each direction."
  [{[there] :opens} walk]
  (loop [[[moment [_ {:keys [at on]}]] & more] (map-indexed vector walk) left nil moments []]
    (cond (nil? moment) (let [[once [other]] (split-with (fn [[_ on]] (= on (second (first moments)))) moments) before (first other)] (mapv first (remove #(<= (first %) (or before 0)) moments)))
          (not= there at) (recur more left moments)
          :else (recur more on (cond-> moments (and left (not= left on) (not= there (:at (second (nth walk (dec moment)))))) (conj [moment on]))))))

;; --------------------------------------------------------- what is found there then

(deftest what-a-signal-did-elsewhere-is-found-there
  (doseq [[name world] worlds seed [1 3 6]]
    (testing (str name " " seed)
      (let [walk (walked world seed 120) states (lived world (knowing world walk true) walk) without (peek (lived world (knowing world walk false) walk)) moments (unseen world walk)]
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
      (let [walk (walked world seed 120) states (lived world (knowing world walk true) walk) without (peek (lived world (knowing world walk false) walk)) moments (when-given world walk)]
        (is (< 1 (count moments)))
        (is (every? (fn [moment] (let [[signal w] (walk moment)] (= (sensed world w) (frames/expected (states (dec moment)) signal)))) moments) "whether the way is open is told by what is there")
        (is (= [2 7] (frames/outline (peek states))) "in one map, with one that shows two looks in it")
        (is (< (+ 5.0 (:surprise (peek states))) (:surprise without)) "which costs less than not to know it")))))

(deftest what-is-asked-for-may-have-been-changed-from-elsewhere
  (doseq [[name {[other] :tied :as world}] chains]
    (is (some true? (for [seed [1 2]]
                      (testing (str name " " seed)
                        (let [lamp (peek other) walk (walked world seed 130) states (lived world (knowing world walk true) walk) moments (when-given world walk)
                              ;; when it was not there since it changed
                              unseen? (fn [moment] (let [before (take moment walk) [_ {:keys [on]}] (last before)] (not= on (:on (second (last (filter #(= lamp (:at (second %))) before)))))))]
                          (is (every? (fn [moment] (let [[signal w] (walk moment)] (= (sensed world w) (frames/expected (states (dec moment)) signal)))) moments) "it need not go and see")
                          (is (= [2 7] (frames/outline (peek states))))
                          (boolean (some unseen? moments))))))
        (str name ": in one of the walks it did not go and see"))))

;; ------------------------------------------------------------------------ in thought

(defn- went [world state w signals] (reduce (fn [[state w] signal] (let [w ((:leads world) w signal)] [(frames/observe state signal (sensed world w)) w])) [state w] signals))

(defn- ready
  "An agent that knows such a world, where the signal is given, and has just been where that does
  something, [state world names]. The names are those by which the agent calls the places."
  [name seed & [presses worlds']]
  (let [{[here given] :gives [there] :opens :as world} ((or worlds' worlds) name) walk (walked world seed 120) state (peek (lived world (knowing world walk true) walk))
        to (fn [[state w] at] (went world state w (route world w #(= at (:at %))))) [state w] (went world state (second (peek walk)) []) [state w] (to (to [state w] there) here)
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

(deftest what-another-place-shows-by-then-is-thought-of
  (doseq [worlds [levers chains] name (keys worlds) seed [1 2]]
    (let [{[here given] :gives [there way] :opens :keys [leads] :as world} (worlds name) [state w names] (ready name seed 0 worlds) belief (frames/place-belief state) by (route world w #(= there (:at %)))]
      (doseq [presses [0 1 2 3] :let [signals (concat (repeat presses given) by) after (think state belief signals) end (reduce leads w signals)]]
        (testing (str name " " seed " " presses)
          (is (< 0.9 (likely after #(= (names there) (:place %)))))
          (is (< 0.9 (likely (think state after [way]) #(= (names (:at (leads end way))) (:place %)))) "whether the way leads on is told by what it did there before"))))))

(deftest what-may-have-changed-is-believed-before-it-is-seen
  (doseq [name (keys worlds) seed [1 6] presses [1 2]]
    (let [{[there way] :opens :keys [leads] :as world} (worlds name) [state w names] (ready name seed presses) belief (frames/place-belief state)]
      (testing (str name " " seed " " presses)
        (is (< (abs (- 1.0 (reduce + (map :weight belief)))) 1e-9))
        (is (if (= 1 presses) (< 0.9 (likely belief (elsewhere? (names there) (shown-as world state {:at there :on (:on w)})))) (< (likely belief (comp seq :places :overlay)) 0.1)))
        (let [signals (concat (route world w #(= there (:at %))) [way]) end (reduce leads w signals)]
          (is (< 0.9 (likely (think state belief signals) #(= (names (:at end)) (:place %)))) "and so it knows whether there is a way on"))))))

(deftest what-is-foretold-is-what-it-costs
  ;; by each signal and each look, at some moments of a walk, among them those at which it was not seen yet what a signal did elsewhere
  (doseq [worlds [worlds levers chains] name (keys worlds)]
    (let [{:keys [signals] :as world} (worlds name) walk (walked world 1 70) states (mapv #(assoc % :next-fit 1000000 :again 1000000) (lived world (knowing world walk true) walk))
          asked (for [moment (range 40 71 3) signal signals :let [state (states moment) belief (frames/place-belief state) {:keys [hypotheses]} (frames/generative-step state belief signal {}) all (keys (get-in state [:senses :look :looks]))] look all
                      :let [comes (Math/exp (:log-likelihood (frames/observe-transition state {:signal signal :shows {:look (looks/pattern (get-in state [:senses :look]) look)}} {}))) [named open] (walks/likely hypotheses all look)]]
                  {:moment moment :signal signal :look look :foretold named :costs comes :open open :unseen? (boolean (some (comp seq :places :overlay) belief))})]
      (is (= (not= levers worlds) (boolean (some :unseen? asked))))
      ;; in thought it is asked as well what comes if that place shows a look which it never did. Nobody lives through that
      (is (= [] (take 3 (remove (fn [{:keys [foretold costs open unseen?]}] (let [near (if unseen? 2e-3 1e-6)] (<= (- foretold near) costs (+ foretold open near)))) asked))) name))))

(deftest a-belief-always-has-something-to-go-on-from
  ;; whatever is asked, and however little of it, all that may come has its share
  (doseq [worlds [worlds levers chains] name (keys worlds)]
    (let [{[here given] :gives [there way] :opens :keys [signals] :as world} (worlds name) [state] (ready name 1 1 worlds)]
      (doseq [budget [{} {:hypotheses 1} {:hypotheses 0}] asked [[given] [way] [::never] [given way (first signals)]]]
        (let [belief (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal budget))) (frames/place-belief state) asked)]
          (is (seq belief))
          (is (< (abs (- 1.0 (reduce + (map :weight belief)))) 1e-9)))))))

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
      (let [walk (walked world seed 120) state (peek (lived world (knowing world walk true) walk)) ref (fn [place] (frames/place-ref state (first (keep-indexed (fn [i [_ w]] (when (= place (:at w)) i)) walk))))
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
      (let [walk (walked world seed 120) state (peek (lived world (knowing world walk true) walk)) moments (fn [so?] (into #{} (keep-indexed (fn [i steps] (when (so? steps) i))) (partition-all 2 1 walk))) ref (fn [place] (frames/place-ref state (reduce min (moments (fn [[[_ w]]] (= place (:at w)))))))
            [off on] (mapv #(shown-as world state {:at here :on %}) [0 1]) sure (:reading (first (sort-by (comp - :weight) (frames/place-belief state))))
            links (filter #(= way (:signal %)) (frames/guarded-links state (ref there))) if-so (fn [look] (filter #(true? (place/holds? (select-keys (:guard %) [:there]) {:there {(ref here) {:look look}}})) links)) told (first (if-so on))]
        (is (= {(ref here) {:look #{on}}} (get-in told [:guard :there])))
        (is (= #{(ref there)} (get-in told [:guard :at])))
        (is (= (ref to) (:to told)))
        (is (< 0.9 (:weight told)))
        (is (= (into #{} (map inc) (moments (fn [[[_ w] [signal w']]] (and (= [there way] [(:at w) signal]) (= to (:at w')))))) (get-in told [:readings sure :provenance])) "each time that it led on, and no other")
        (is (< (reduce + 0.0 (map :weight (if-so off))) 0.1) "if it is off there is no way")))))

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
  (let [{:keys [rulesets] :as state} (knowing world nil false)] (assoc state :held rulesets :next-fit (:next-fit frames/nothing) :asked {:rules 0 :ties 3})))

(defn- as-told "Which places an agent takes to have to do with each other, as which signal it is, given where, and which other place." [{:keys [ties log] :as state}]
  (set (for [[kind given there] ties] [kind (first (log (inc given))) (frames/place-ref state given) (frames/place-ref state there)])))

(defn- all-costs "What all that was sensed costs one that knows which places have to do with each other, and to say so." [{:keys [rulesets] :as state} ties]
  (let [now (@#'frames/lived (assoc state :ties ties) rulesets true)] (+ (@#'frames/in-hindsight now) (@#'frames/tie-price now))))

(deftest which-places-have-to-do-with-each-other-is-found-out
  ;; nobody tells it, and how signals lead on it knows. In some of these walks there is not enough to see to make up for what
  ;; it takes to say so. In others two of them explain all as well for a while, and until it shows one of them is held
  (let [found (for [[kind worlds] {:gates worlds :levers levers} [name {:keys [tied] :as world}] worlds seed ({"rooms" [1 2] "algebra" [1 5]} name)]
                (let [world (assoc world :keen (= :levers kind)) walk (walked world seed 150) states (lived world (looking world) walk) state (peek states) at (fn [place] (frames/place-ref state (first (keep-indexed (fn [i [_ w]] (when (= place (:at w)) i)) walk))))
                      truth (:ties (knowing world walk true)) pays? (let [then (states (dec (quot (:next-fit state) 2)))] (< (all-costs then truth) (all-costs then []))) ; when all was gone through last
                      since (count (take-while #(not= (:ties state) (:ties %)) states))
                      then (filter #(< since %) (if (= :levers kind) (when-given world walk) (unseen world walk)))]
                  (testing (str kind " " name " " seed)
                    (is (= (if pays? (into #{} (map (fn [[kind [place signal] there]] [kind signal (at place) (at there)])) tied) #{}) (as-told state)) "that if it pays, and nothing else")
                    (when pays?
                      (is (every? (fn [moment] (let [[signal w] (walk moment)] (= (sensed world w) (frames/expected (states (dec moment)) signal)))) then) "so it is foretold right from then on")))
                  [kind name (and pays? (count then))]))]
    (is (= #{[:gates "rooms"] [:gates "algebra"] [:levers "rooms"] [:levers "algebra"]} (into #{} (comp (filter (comp pos? #(or % 0) peek)) (map pop)) found)) "each is found in one of them, and in time to tell")))

(deftest what-only-goes-along-with-it-is-given-up
  ;; for half of the walk another signal came whenever this one did, and explains all as well. Whoever holds
  ;; that one finds out, though it still explains a lot, and to hold both would never pay
  (doseq [[name seed other] [["rooms" 8 [:does [[2 0] :d] [2 1]]] ["algebra" 6 [:does [1 :triple] 4]]]]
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
      (let [world (worlds name) state (peek (lived world (looking world) (walked world seed 100))) whole @#'frames/lived began (atom [])]
        (with-redefs-fn {#'frames/lived (fn [state rulesets leads? & [most]] (swap! began conj [(count (:ties state)) (@#'frames/odds (:memory state))]) (whole state rulesets leads? most))}
          #(@#'frames/again state))
        (is (< 1 (count (distinct (map first @began)))) "with ties and without them")
        (is (= 1 (count (distinct (map second @began)))))))))

(defn- came-to-know
  "How often the agent came to know in a visit what the signal had done elsewhere. It had been
  there, gave the signal, and later was there again or gave one that asks for what is there."
  [{:keys [tied]} visit]
  (let [{[[_ [here given] goal]] :does [[_ [there way] asked]] :asks} (group-by first tied) visit (vec visit) at #(:at (second (visit %))) by #(first (visit %))
        knows? (fn [i] (or (= goal (at i)) (and (= goal asked) (= [there way] [(at (dec i)) (by i)]))))]
    (count (filter (fn [i] (and (= [here given] [(at (dec i)) (by i)]) (some #(= goal (at %)) (range i)) (some knows? (range i (count visit))))) (range 1 (count visit))))))

(deftest it-takes-nothing-that-frames-do-not-have
  ;; which places have to do with each other is told by moments when the agent was there, and what was done
  ;; there by rows of that place, in this visit and in the next one
  (doseq [[kind by-name] {:gates worlds :levers levers :chains chains} [name {:keys [tied] :as world}] by-name]
    (testing (str kind " " name)
      (let [visits [(walked world 3 60) (walked world 4 40)] states (lived world (knowing world (first visits) true) (apply concat visits)) over (@#'frames/ended (peek states))
            rows (for [[_ {:keys [table size]}] (get-in over [:memory :frames]) :when (:met size) [_ rows] table [[_ signal had] outs] rows] [signal had (reduce + (vals outs))])]
        (is (= [] (into [] (comp (mapcat @#'structure-test/strange) (take 3)) states)) "on the way")
        (is (= [] (take 3 (@#'structure-test/strange over))) "and when the visit is over")
        (is (= [] (take 3 (@#'structure-test/of-pieces over))) "all that is filed says what was sensed, no more and no less")
        (is (= (reduce + (map #(came-to-know world %) visits)) (reduce + (keep (fn [[signal _ n]] (when (place/from? signal) n)) rows))) "and what was done there, once for each time that the agent came to know")
        (is (= (contains? (set (map first tied)) :asks) (boolean (some (fn [[_ had]] (some vector? (keys had))) rows))) "what a signal asks for is told where it was given")))))

(deftest what-may-hold-and-was-not-asked-is-told
  (doseq [[name {:keys [from leads] [here given] :gives [there] :opens :as world}] worlds]
    (testing name
      (let [through (fn [asked] (reduce (fn [{:keys [state]} [signal w]] (frames/observe-transition state {:signal signal :shows {:look (sensed world w)}} {:asked {:rules asked :ties asked}})) {:state frames/nothing} (walked world 3 63)))
            few (through 1) all (through 1000) next (frames/observe-transition (:state few) {:signal given :shows {:look (sensed world from)}} {})]
        (is (= [false true] (map :complete? [few all])) "all was gone through again just now, and there were more rules to ask for than one")
        (is (< 0 (:rules (:left-out few))))
        (is (= {:rules 0 :ties 0} (:left-out all)))
        (is (= [false (:left-out few)] ((juxt :complete? :left-out) next)) "that is so until all is gone through again"))
      ;; it changed once since the agent left, and twice it did not. Each signal that came only then may have done it
      (let [goes (fn [walk at & signals] (reduce (fn [walk signal] (conj walk [signal (leads (second (peek walk)) signal)])) walk (concat (route world (second (peek walk)) #(= at (:at %))) signals)))
            there-first (goes [[nil from]] there) away (:at (second (peek (pop there-first)))) walk (-> there-first (goes here given) (goes there) (goes away) (goes there) (goes away) (goes there))
            state (peek (lived world (knowing world walk false) walk)) may-be (count (proposals/tied (@#'frames/as-read state) [])) tied (fn [asked] (@#'frames/tied (assoc-in state [:asked :ties] asked) (:memory state)))]
        (is (< 3 may-be))
        (is (= [(dec may-be) (- may-be 3) 0] (map #(get-in (tied %) [:left-out :ties]) [1 3 may-be])))
        (is (= [] (:ties (tied may-be))) "once is not enough to say which it was")))))

(deftest nothing-is-made-up-where-nothing-changes-elsewhere
  (doseq [[name {[here given] :gives :keys [from leads] :as world}] worlds]
    (testing name
      (let [quiet (assoc world :leads (fn [w signal] (if (= [here given] [(:at w) signal]) w (leads w signal)))) walk (walked quiet 1 130)]
        (is (empty? (:ties (peek (lived quiet (looking quiet) walk)))))))))
