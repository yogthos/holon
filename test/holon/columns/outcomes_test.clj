(ns holon.columns.outcomes-test
  "What a signal brings, besides where it leads and what it changes: something to eat, or how
  long it took. It is learned where the signal was given, once for each time, by the same rows
  as all else, so it may depend on the same, and tells where the agent is as well."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing]
            [holon.columns.looks :as looks]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.walks :as walks]
            [holon.free-energy :as fe]
            [holon.rng :as rng]))

;; ---------------------------------------------------------------- two domains

;; In both one signal leads nowhere and only brings something, and what it brings is another thing
;; at two places that look the same

(def ^:private feeders
  "Three rows of three places, three of them bare. :use brings something at two of those, and
  nothing anywhere else."
  (let [ats (set (for [x (range 3) y (range 3)] [x y])) moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}]
    {:from [1 1] :signals [:a :b :c :d :use] :moves moves :use :use :alike [[2 0] [0 2]] :seed 6
     :look (fn [at] (if (#{[2 0] [1 1] [0 2]} at) :bare at))
     :leads (fn [at signal] (let [to (mapv + at (moves signal [0 0]))] (if (ats to) to at)))
     :brings (fn [at signal] (if (= :use signal) (get {[2 0] 1 [0 2] 3} at 0) 0))}))

(def ^:private powers
  "Numbers with no other factors than 2 and 3, up to 36, of which only the rest by 7 is seen, so
  that 1 looks like 36. :root brings the root of those that have one."
  (let [ats #{1 2 4 3 6 12 9 18 36} moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]}]
    {:from 1 :signals [:double :halve :triple :third :root] :moves moves :use :root :alike [1 36] :seed 10
     :look (fn [at] (mod at 7))
     :leads (fn [at signal] (let [to (case signal :double (* 2 at) :halve (/ at 2) :triple (* 3 at) :third (/ at 3) at)] (if (ats to) to at)))
     :brings (fn [at signal] (if (= :root signal) (get {1 1 4 2 9 3 36 6} at 0) 0))}))

(def ^:private worlds {"rooms" feeders "algebra" powers})

(defn- came "What comes of a walk, one transition for each moment, with what each signal brought." [{:keys [look brings]} walk]
  (into [{:shows {:look (walks/pattern (look (second (first walk))))}}]
        (map (fn [[[_ from] [signal to]]] (cond-> {:signal signal :shows {:look (walks/pattern (look to))}} signal (assoc :outcome {:got (brings from signal)})))) (partition 2 1 walk)))
(defn- lived [state transitions] (reduce (fn [state transition] (:state (frames/observe-transition state transition {}))) state transitions))
(defn- knowing "One that knows nothing yet but how signals lead on in this world." [{:keys [moves]}] (ruled/known-to (ruled/by-moves moves)))

(def ^:private walked "A walk through one of the worlds, and what is known after it by one that knew how signals lead on."
  (memoize (fn [name steps] (let [world (worlds name) walk (walks/wandered world (:seed world) steps)] [walk (lived (knowing world) (came world walk))]))))

(defn- way-to "The signals from one place to another." [{:keys [signals leads]} from to]
  (loop [[[at path] & more] [[from []]] seen #{from}]
    (if (= at to) path (let [on (for [signal signals :let [next (leads at signal)] :when (not (seen next))] [next (conj path signal)])] (recur (into (vec more) on) (into seen (map first on)))))))
(defn- walk-to "As a walk." [{:keys [leads] :as world} from to] (vec (rest (reductions (fn [[_ at] signal] [signal (leads at signal)]) [nil from] (way-to world from to)))))

(defn- foretold "How likely a signal brings what, as far as some belief tells, {value p}." [state belief signal]
  (reduce (fn [all {:keys [weight outcome-dist]}] (merge-with + all (update-vals (:got outcome-dist) #(* weight %)))) {} (:hypotheses (frames/generative-step state belief signal {}))))
(defn- close? [a b] (< (abs (- (double a) (double b))) 1.0e-9))
(defn- sum [some] (reduce + 0.0 some))

(defn- rows-of "What the frames that the agent met tell of what signals brought: [[look signal modality value times] ..]." [{:keys [memory]}]
  (for [{:keys [table size]} (vals (:frames memory)) :when (:met size) rows (vals table) [[look signal] outs] rows :when (and (vector? look) (= 2 (count look))) [value n] outs] [(first look) signal (peek look) value n]))
(defn- times "How often something was brought by all that is filed." [state] (reduce + 0 (map peek (rows-of state))))

;; ------------------------------------------------------------ where it was given

(deftest places-that-look-the-same-bring-what-each-does
  (doseq [[name {:keys [alike use brings leads signals] :as world}] worlds]
    (testing name
      (let [[walk state] (walked name 120) here (second (peek walk)) tried (frequencies (map (fn [[[_ from] [signal]]] [from signal]) (partition 2 1 walk)))]
        (is (every? #(< 1 (tried [% use] 0)) alike) "both were tried")
        (doseq [at (distinct (map second walk)) signal signals :when (< 1 (tried [at signal] 0))
                :let [there (lived state (rest (came world (into [[nil here]] (walk-to world here at))))) told (foretold there (frames/place-belief there) signal)]]
          (testing [at signal]
            (is (< 0.9 (told (brings at signal) 0.0) (sum (vals told)) 1.0))))
        (testing "and in thought as well"
          (doseq [at alike :let [belief (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (frames/place-belief state) (way-to world here at))]]
            (is (< 0.9 ((foretold state belief use) (brings at use) 0.0)) (str at))))))))

(deftest what-is-foretold-is-what-it-costs-when-it-comes
  ;; what a signal brings is as likely in thought as it is taken to be once it comes, whatever is seen then or if nothing is.
  ;; What is missing to one is something that it never was. What was too unlikely to be followed is open
  (doseq [[name {:keys [signals look use] :as world}] worlds]
    (testing name
      (let [walk (walks/wandered world 7 40) state (assoc (lived (assoc (knowing world) :most 256) (came world walk)) :next-fit 1000000) {:keys [values]} (get-in state [:outcomes :got]) looks (conj (distinct (map (comp look second) walk)) :never-met)
            comes (fn [transition] (Math/exp (:log-likelihood (frames/observe-transition state transition {}))))]
        (is (< 1 (count values)))
        (doseq [signal signals :let [belief (frames/place-belief state) told (foretold state belief signal) nowhere (fn [belief] (sum (map :weight (remove :place belief)))) [open then] (map nowhere [belief (:hypotheses (frames/generative-step state belief signal {}))])]
                value (conj values :new) :let [likely (if (= :new value) (- 1.0 (sum (vals told))) (told value)) transition {:signal signal :outcome {:got value}} as-likely? (fn [paid open] (<= (abs (- likely paid)) (+ open 1.0e-9)))]]
          (testing [signal value]
            (is (< open 0.001))
            (is (< 0.0 likely 1.0))
            (is (as-likely? (comes transition) open))
            (when (= use signal) (is (as-likely? (sum (map #(comes (assoc transition :shows {:look (walks/pattern %)})) looks)) then)))))))))

(deftest what-it-brings-tells-where-the-agent-is
  (doseq [[name {:keys [alike use brings look] :as world}] worlds at alike]
    (testing (str name " " at)
      (let [[walk state] (walked name 120) moment (fn [at] (first (keep-indexed (fn [i [_ to]] (when (= at to) i)) walk))) same (filter #(= (look at) (look %)) (distinct (map second walk)))
            ;; how likely it is there, of all places that it knows and that look like that
            there (fn [state] (let [by-place (reduce (fn [m {:keys [place weight]}] (update m place (fnil + 0.0) weight)) {} (frames/place-belief state)) of (fn [at] (get by-place (frames/place-ref state (moment at)) 0.0))] (/ (of at) (sum (map of same)))))
            found (lived state [{:shows {:look (walks/pattern (look at))}}]) told (lived found [{:signal use :shows {:look (walks/pattern (look at))} :outcome {:got (brings at use)}}]) untold (lived found [{:signal use :shows {:look (walks/pattern (look at))}}])]
        (is (< (abs (- (/ 1.0 (count same)) (there found))) 0.01) "it may be at any of them")
        (is (< (there untold) 0.6) "nor does it tell that nothing changed")
        (is (< 0.9 (there told)) "but what that brought does")))))

(deftest each-is-counted-once
  (doseq [[name world] worlds]
    (testing name
      (let [[walk state] (walked name 120) steps (count (filter first walk)) before (:memory state)]
        (is (= steps (times (lived state [{:shows {:look (walks/pattern :new)}}]))) "of all visits")
        (is (every? (fn [[_ _ _ n]] (pos? n)) (map rest (rows-of state))))
        (testing "and what is only thought is not"
          (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (frames/place-belief state) (:signals world))
          (is (= before (:memory state))))
        (testing "nor is it twice if all is gone through again"
          (let [again (lived (assoc state :next-fit (count (:log state)) :asked {:rules 0 :ties 0 :readings 0 :views 0}) [{:shows {:look (walks/pattern :new)}}])]
            (is (= steps (times (lived again [{:shows {:look (walks/pattern :new)}}]))))))
        (is (= [] (into [] (comp (mapcat #'structure-test/strange) (take 3)) [state])))
        (is (= [] (take 2 (#'structure-test/of-pieces (@#'filing/ended state)))))))))

(deftest nothing-is-told-by-what-is-not
  ;; who is told of nothing that came of a signal knows as much as one that is told that there is nothing to tell
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world 5 60) with (fn [f] (lived (knowing world) (map f (came world walk)))) [none empty] (map with [#(dissoc % :outcome) #(cond-> % (:signal %) (assoc :outcome {}))])]
        (is (= (:surprise none) (:surprise empty)))
        (is (= (:memory none) (:memory empty)))
        (is (= {} (:outcome-dist (first (:hypotheses (frames/generative-step none (frames/place-belief none) (first (:signals world)) {}))))))))))

;; ------------------------------------------------------- what is told now and then

(deftest what-is-told-from-some-time-on
  ;; steps of which it was not told say nothing of it
  (doseq [[name {:keys [alike use brings] :as world}] worlds]
    (testing name
      (let [walk (walks/wandered world 5 200) all (came world walk) state (lived (knowing world) (map-indexed (fn [i transition] (if (< i 60) (dissoc transition :outcome) (cond-> transition (:outcome transition) (assoc-in [:outcome :took] 2)))) all)) steps (count (filter :outcome (drop 60 all)))
            here (second (peek walk))]
        (is (= (* 2 steps) (times (lived state [{:shows {:look (walks/pattern :new)}}]))) "two things were told of each of the others")
        (doseq [at alike :let [there (lived state (rest (came world (into [[nil here]] (walk-to world here at)))))]]
          (is (< 0.9 ((foretold there (frames/place-belief there) use) (brings at use) 0.0)) (str at)))
        (is (< 0.95 (sum (map (fn [{:keys [weight outcome-dist]}] (* weight (get-in outcome-dist [:took 2] 0.0))) (:hypotheses (frames/generative-step state (frames/place-belief state) use {}))))))))))

(deftest only-what-can-be-learned-is-taken
  ;; what is brought is learned where the signal was given, if that was seen
  (let [look (walks/pattern :a) begun {:shows {:look look}} given {:signal :a :outcome {:got 1}} state (lived frames/nothing [begun]) many (fn [state] (times (lived state [begun])))]
    (is (thrown? clojure.lang.ExceptionInfo (frames/observe-transition state (assoc begun :outcome {:got 1}) {})) "nothing is brought by nothing")
    (is (= 1 (many (lived state [given])) (many (lived state [given (merge given begun)]))) "nobody saw where that led, and from where it went on then")
    (is (= 0 (many (lived frames/nothing [given])) (many (lived frames/nothing [given (merge given begun)]))) "where nothing was seen yet nothing is learned")
    (is (= 2 (many (lived state [given (merge given begun) given]))) "and once it is that goes on")))

;; ------------------------------------------------------------------- by chance

(defn- by-chance "What comes of a walk, where how long a signal `takes` is told by chance." [{:keys [look]} walk seed takes]
  (let [r (rng/make-rng seed)]
    (vec (cons {:shows {:look (walks/pattern (look (second (first walk))))}}
               (map (fn [[[_ from] [signal to]]] {:signal signal :shows {:look (walks/pattern (look to))} :outcome {:took (if (< (rng/next-double! r) (takes from signal)) 3 1)}}) (partition 2 1 walk))))))

(deftest what-comes-by-chance-is-as-likely-as-it-came
  ;; at one place a signal takes longer half of the time, which does not make places of it that are none
  (doseq [[name at signal] [["rooms" [1 1] :use] ["algebra" 4 :root]] :let [{:keys [from] :as world} (worlds name)]]
    (testing name
      (let [walk (walks/wandered world 7 400) takes #(if (= [at signal] [%1 %2]) 0.5 0.0) transitions (by-chance world walk 3 takes) state (lived (knowing world) transitions) here (second (peek walk))
            those (for [[[_ from] [given]] (partition 2 1 walk) :when (= [at signal] [from given])] 1) n (count those) long-ones (count (filter #(= {:took 3} (:outcome %)) transitions))
            told (fn [at signal] (let [there (lived (assoc state :next-fit 1000000) (map #(dissoc % :outcome) (rest (came world (into [[nil here]] (walk-to world here at))))))] (reduce (fn [all {:keys [weight outcome-dist]}] (merge-with + all (update-vals (:took outcome-dist) #(* weight %)))) {} (:hypotheses (frames/generative-step there (frames/place-belief there) signal {})))))]
        (is (< 8 n))
        (is (< (abs (- (/ long-ones (double n)) ((told at signal) 3 0.0))) 0.1) (pr-str n long-ones (told at signal)))
        (is (< ((told from (first (:signals world))) 3 0.0) 0.05) "and not elsewhere")
        (is (= [(count (distinct (map second walk)))] (frames/outline state)) "in one map with as many places as there are")))))

(def ^:private tossed
  "A walk in one of the worlds where it is by chance how long one signal takes, wherever it is given: [world signal state here tries],
  the `tries` being what it took at each place, one after the other."
  (memoize (fn [name seed]
             (let [world (worlds name) signal (:use world) walk (walks/wandered world seed 100) transitions (by-chance world walk 3 (fn [_ given] (if (= given signal) 0.5 0.0)))]
               [world signal (lived (knowing world) transitions) (second (peek walk))
                (reduce (fn [m [[[_ from] [given]] {:keys [outcome]}]] (cond-> (update m from #(or % [])) (= given signal) (update from conj (:took outcome)))) {} (map vector (partition 2 1 walk) (rest transitions)))]))))
(defn- gone-to "The agent at a place, and nothing learned on the way there that would be told of the signals." [[world _ state here] at]
  (lived (assoc state :next-fit 1000000) (map #(dissoc % :outcome) (rest (came world (into [[nil here]] (walk-to world here at)))))))
(defn- come-back "The agent there in another visit." [[{:keys [from] :as world} _ state] at]
  (lived (assoc state :next-fit 1000000) (map #(dissoc % :outcome) (came world (into [[nil from]] (walk-to world from at))))))
(defn- time-taken "How long a signal is foretold to take, {time p}, and what it teaches to see that." [state signal]
  (reduce (fn [[all teaches] {:keys [weight outcome-dist parameter-novelty]}] [(merge-with + all (update-vals (:took outcome-dist) #(* weight %))) (+ teaches (* weight (first (:took parameter-novelty))))]) [{} 0.0] (:hypotheses (frames/generative-step state (frames/place-belief state) signal {}))))

(deftest what-comes-by-chance-everywhere-does-so-where-it-was-hardly-tried
  ;; where it was given once or twice, and took as long each time, the next time may well be otherwise. Of all else a first
  ;; time tells nearly all, and that is so as ever
  (doseq [name (keys worlds) seed [5 7]]
    (testing (str name " " seed)
      (let [[world signal state _ tries :as all] (tossed name seed) alike (filter (fn [[_ took]] (and (< 0 (count took) 3) (apply = took))) tries)]
        (is (seq alike) (pr-str tries))
        (doseq [[at [took]] alike :let [there (gone-to all at) [now] (time-taken there signal)]]
          (is (< 0.2 (now (- 4 took) 0.0) 0.55) (pr-str at took now))
          (let [[later] (time-taken (come-back all at) signal)] (is (< 0.2 (later (- 4 took) 0.0) 0.55) (pr-str "in a later visit" at took later)))
          (testing "and the rules of that place say as much of what came there"
            (let [{:keys [place weight]} (first (frames/place-belief there)) said (reduce (fn [m {:keys [brings weight] given :signal}] (cond-> m (= given signal) (update (:took brings) (fnil + 0.0) weight))) {} (frames/outcome-rules there place))]
              (is (< 0.8 weight))
              (is (< (abs (- (said took 0.0) (now took))) 0.05) (pr-str said now)))))
        (doseq [other (remove #{signal} (:signals world))] (is (< 0.95 ((first (time-taken state other)) 1 0.0)) (str "always short: " other)))))))

(deftest where-it-is-by-chance-there-is-little-to-learn
  ;; also at a place where it was never tried: how likely each is, is known from the others
  (doseq [[name seed] [["rooms" 7] ["algebra" 5]]]
    (testing (str name " " seed)
      (let [[_ signal _ _ tries :as all] (tossed name seed) never (keep (fn [[at took]] (when (empty? took) at)) tries)]
        (is (seq never) (pr-str tries))
        (doseq [at never :let [[now teaches] (time-taken (gone-to all at) signal)]]
          (is (< 0.5 (fe/entropy (vals now))) "it is as uncertain as anywhere")
          (is (< teaches (* 0.3 (fe/entropy (vals now)))) (pr-str at now teaches)))))))

(deftest what-nobody-tried-brings-what-signals-bring
  ;; no signal ever brought anything, and one was never given
  (doseq [[name {:keys [use] :as world}] worlds]
    (testing name
      (let [state (lived (knowing world) (came world (walks/wandered (update world :signals #(remove #{use} %)) 7 40)))]
        (is (= [0] (get-in state [:outcomes :got :values])))
        (is (< 0.9 ((foretold state (frames/place-belief state) use) 0) 1.0))))))

(deftest from-nowhere-a-signal-brings-what-is-usual
  ;; as after an ending, when nobody knows where the agent is
  (doseq [[name {:keys [use signals brings] :as world}] worlds]
    (testing name
      (let [walk (walks/wandered world 7 100) state (lived (knowing world) (came world walk)) nowhere {:place nil :weight 1.0} values (into #{} (keep (fn [[[_ from] [signal]]] (when (= use signal) (brings from use)))) (partition 2 1 walk)) told (foretold state [nowhere] use)]
        (is (< 1 (count (disj values 0))) "it brought one thing at one place and another at another")
        (is (every? #(< 0.02 (told % 0.0) 0.5) (disj values 0)) (pr-str told))
        (is (< 0.3 (told 0) 0.95) (pr-str told))
        (doseq [signal (remove #{use} signals)] (is (< 0.95 ((foretold state [nowhere] signal) 0)) (str signal)))
        (testing "and as far as it is not known"
          (let [belief (frames/place-belief state) known (foretold state belief use) half (foretold state (conj (mapv #(update % :weight * 0.5) belief) (assoc nowhere :weight 0.5)) use)]
            (is (< 0.99 (sum (map :weight belief))))
            (is (every? #(< (abs (- (half % 0.0) (* 0.5 (+ (known % 0.0) (told % 0.0))))) 0.01) (conj values 0)) (pr-str known told half))))))))

;; ------------------------------------------------------ what it would teach

(defn- uncertain "How uncertain it is what a hypothesis has something bring, with all that it never was as one." [{:keys [outcome-dist]} what] (let [told (vals (outcome-dist what))] (fe/entropy (conj told (max 0.0 (- 1.0 (sum told)))))))

(def ^:private walked-by
  (memoize (fn [name seed steps]
             (let [world (worlds name)
                   walk (walks/wandered world seed steps)]
               [walk (lived (knowing world) (came world walk))]))))

(deftest what-was-tried-has-less-to-teach
  ;; at each place it is told by how often the signal was given there. To give one where it was tried teaches next to nothing, and
  ;; to give it where it never was as much as is uncertain about it
  (doseq [[name {:keys [use look] :as world}] worlds]
    (testing name
      (let [[walk state] (walked-by name 7 40) here (second (peek walk)) tried (frequencies (map (fn [[[_ from] [signal]]] [from signal]) (partition 2 1 walk)))
            told (for [at (distinct (map second walk)) :let [there (lived state (rest (came world (into [[nil here]] (walk-to world here at))))) {:keys [hypotheses]} (frames/generative-step there (frames/place-belief there) use {}) {:keys [parameter-novelty] :as best} (first hypotheses)]]
                   [(tried [at use] 0) (first (:got parameter-novelty)) (uncertain best :got)])
            at-most (fn [from to] (for [[n teaches] told :when (<= from n to)] teaches))]
        (is (every? (fn [[_ teaches uncertain]] (<= 0.0 teaches (+ uncertain 1.0e-9))) told) "no more than is uncertain")
        (is (every? seq [(at-most 0 0) (at-most 2 100)]))
        (is (< (* 3.0 (reduce max (at-most 2 100))) (reduce min (at-most 0 0))) (pr-str told))))))

(deftest what-comes-by-chance-soon-teaches-nothing
  ;; however often it came, nobody knows what comes next. How likely it is, is known by then, so that is no reason to go on trying
  (doseq [[name at signal] [["rooms" [1 1] :use] ["algebra" 4 :root]] :let [{:keys [look] :as world} (worlds name) shows {:look (walks/pattern (look at))}]]
    (testing name
      (let [first-one (lived (knowing world) (by-chance world (walks/wandered world 7 200) 3 #(if (= [at signal] [%1 %2]) 0.5 0.0)))
            there (lived first-one (map #(dissoc % :outcome) (rest (came world (into [[nil (second (peek (walks/wandered world 7 200)))]] (walk-to world (second (peek (walks/wandered world 7 200))) at))))))
            states (iterate (fn [state] (lived state (map (fn [n] {:signal signal :shows shows :outcome {:took n}}) [1 3 3 1]))) (assoc there :next-fit 1000000))
            [few more many] (map (fn [n] (first (:hypotheses (frames/generative-step (nth states n) (frames/place-belief (nth states n)) signal {})))) [1 4 10])]
        (is (every? #(< 0.5 (uncertain % :took)) [few more many]))
        (is (apply > (map (comp first :took :parameter-novelty) [few more many])))
        (is (< (first (:took (:parameter-novelty many))) 0.03))))))

(deftest where-it-never-was-has-most-to-teach
  ;; a step to a place that it never saw, against one back to where it was
  (doseq [[name on back walk] [["rooms" :a :b [[nil [0 0]] [:a [0 1]] [:b [0 0]] [:c [1 0]] [:d [0 0]] [:c [1 0]] [:a [1 1]] [:b [1 0]] [:a [1 1]]]]
                               ["algebra" :triple :third [[nil 1] [:double 2] [:halve 1] [:double 2] [:triple 6] [:third 2] [:triple 6] [:third 2] [:triple 6]]]]]
    (testing name
      (let [state (lived (knowing (worlds name)) (came (worlds name) walk)) teaches (fn [signal] (first (:transition-novelty (frames/generative-step state (frames/place-belief state) signal {}))))]
        (is (< (* 5.0 (teaches back)) (teaches on)) (pr-str (teaches back) (teaches on)))
        (is (< 1.0 (teaches on)) "what is shown there may be anything")))))

(deftest each-further-try-teaches-less
  ;; who only thinks of trying again and again is told what each of these would teach once the others came. Where nobody
  ;; tried it the first one tells most of what there is, and less than half as much is left for the second
  (doseq [[name {:keys [use] :as world}] worlds]
    (testing name
      (let [[walk state] (walked-by name 7 40) here (second (peek walk)) tried (frequencies (map (fn [[[_ from] [signal]]] [from signal]) (partition 2 1 walk)))
            asked (for [at (distinct (map second walk)) :let [there (lived state (rest (came world (into [[nil here]] (walk-to world here at))))) step (fn [budget] (frames/generative-step there (frames/place-belief there) use budget))]] [(tried [at use] 0) (step {:tries 3}) (step {}) (step {:tries 0})])
            lists (fn [{:keys [transition-novelty hypotheses]}] (cons transition-novelty (map (comp :got :parameter-novelty) hypotheses))) got (fn [step] (:got (:parameter-novelty (first (:hypotheses step)))))]
        (doseq [[n thought next-one none] asked]
          (is (= #{3} (set (map count (lists thought)))))
          (is (= (map (comp vector first) (lists thought)) (lists next-one)) "without more to ask for it is told of the next one")
          (is (every? empty? (lists none)) "and who does not learn asks for none")
          (is (every? (fn [teaches] (apply >= (conj (vec teaches) 0.0))) (lists thought)) (pr-str n (lists thought))))
        (let [never (keep (fn [[n thought]] (when (zero? n) (got thought))) asked)]
          (is (seq never))
          (is (every? (fn [[one two]] (< two (* 0.5 one))) never) (pr-str never)))))))

(deftest where-it-is-by-chance-more-than-half-is-left-for-the-second-try
  (doseq [[name seed] [["rooms" 7] ["algebra" 5]]]
    (testing (str name " " seed)
      (let [[_ signal _ _ tries :as all] (tossed name seed) never (keep (fn [[at took]] (when (empty? took) at)) tries)]
        (doseq [at never :let [there (gone-to all at) [one two] (:took (:parameter-novelty (first (:hypotheses (frames/generative-step there (frames/place-belief there) signal {:tries 2})))))]]
          (is (< (* 0.5 one) two one) (pr-str at one two)))))))

;; -------------------------------------------------------- what else it depends on

(def ^:private with-key
  "What the agent has makes a difference. In rooms :use takes something with it at [0 0] and hangs it
  back, and brings something at [2 0] only with that. In algebra :root changes a mode at 3, and in one
  of the modes 36 has no root."
  {"rooms" (let [{:keys [look leads]} feeders]
             (assoc feeders :from [[1 1] 0] :alike nil :walk [14 300] :takes [0 0] :gives [2 0] :look (comp look first)
                    :leads (fn [[at has] signal] [(leads at signal) (if (= [[0 0] :use] [at signal]) (- 1 has) has)]) :brings (fn [state signal] (if (= [[[2 0] 1] :use] [state signal]) 1 0))))
   "algebra" (let [{:keys [look leads]} powers]
               (assoc powers :from [1 0] :alike nil :walk [3 200] :takes 3 :gives 36 :look (comp look first)
                      :leads (fn [[at has] signal] [(leads at signal) (if (= [3 :root] [at signal]) (- 1 has) has)]) :brings (fn [state signal] (if (= [[36 1] :root] [state signal]) 6 0))))})

(def ^:private lived-with-key
  (memoize (fn [name]
             (let [{[seed steps] :walk :keys [brings look] :as world} (with-key name)
                   walk (walks/wandered world seed steps)
                   of (fn [[_ has :as state]] {:look (walks/pattern (look state)) :has (walks/pattern [:has has])})
                   told (fn [walk] (into [{:shows (of (second (first walk)))}] (map (fn [[[_ from] [signal to]]] {:signal signal :shows (of to) :outcome {:got (brings from signal)}})) (partition 2 1 walk)))
                   state (lived (knowing world) (told walk))]
               [walk told state]))))

(deftest it-may-depend-on-what-the-agent-has
  (doseq [[name {:keys [use gives brings] :as world}] with-key]
    (testing name
      (let [[walk told state] (lived-with-key name) here (second (peek walk))
            tried (frequencies (keep (fn [[[_ [at has]] [signal]]] (when (= [gives use] [at signal]) has)) (partition 2 1 walk)))]
        (is (every? #(< 1 (tried % 0)) [0 1]) (pr-str tried))
        (doseq [has [0 1] :let [there (lived (assoc state :next-fit 1000000) (rest (told (into [[nil here]] (walk-to world here [gives has])))))]]
          (is (< 0.85 ((foretold there (frames/place-belief there) use) (brings [gives has] use) 0.0)) (str "with " has)))))))

(deftest what-becomes-of-what-the-agent-has-is-to-be-learned-too
  ;; what the place does is known, as the signal was given there with the other thing. What becomes of this one is not.
  ;; On rooms seed 14, :has only flips once at [0 0] on step 146 and immediately back on step 147 before moving,
  ;; so 180 steps are needed for the agent to actually carry :has = 1 across places and make it identifiable as :its-own.
  (doseq [[name seed steps] [["rooms" 14 180] ["algebra" 3 140]]]
    (testing name
      (let [{:keys [use look] :as world} (with-key name) walk (walks/wandered world seed steps) told (fn [walk] (into [] (map (fn [[signal [_ has :as to]]] (cond-> {:shows {:look (walks/pattern (look to)) :has (walks/pattern [:has has])}} signal (assoc :signal signal)))) walk))
            state (lived (knowing world) (told walk)) here (second (peek walk)) tried (frequencies (keep (fn [[[_ from] [signal]]] (when (= use signal) from)) (partition 2 1 walk)))
            [never often] (for [ask [(fn [n other] (and (zero? n) (<= 3 other))) (fn [n _] (<= 3 n))]]
                            (vec (for [at (distinct (map (comp first second) walk)) has [0 1] :when (ask (tried [at has] 0) (tried [at (- 1 has)] 0))
                                       :let [there (lived (assoc state :next-fit 1000000) (rest (told (into [[nil here]] (walk-to world here [at has]))))) {:keys [transition-novelty hypotheses]} (frames/generative-step there (frames/place-belief there) use {})]]
                                   [[at has] (first transition-novelty) (fe/entropy (vals (reduce (fn [m {:keys [weight overlay]}] (update m (:agent overlay) (fnil + 0.0) weight)) {} hypotheses)))])))]
        (is (= #{:has} (:its-own state)))
        (is (every? seq [never often]))
        (doseq [[from teaches uncertain] never]
          (is (< 0.3 uncertain) (pr-str from))
          (is (< (* 0.5 uncertain) teaches) (pr-str from teaches uncertain)))
        (doseq [[from teaches] often] (is (< teaches 0.05) (pr-str from teaches)))))))

(deftest what-is-by-chance-does-not-depend-on-what-the-agent-has
  ;; how long each step takes is by chance. The agent has now this and now that, and both came with both. That is no sign that one makes the other
  (doseq [[name seed] [["rooms" 1] ["rooms" 8] ["algebra" 3]]]
    (testing (str name " " seed)
      (let [{:keys [look] :as world} (with-key name) walk (walks/wandered world seed 120) r (rng/make-rng 9) of (fn [[_ has :as state]] {:look (walks/pattern (look state)) :has (walks/pattern [:has has])})
            told (into [{:shows (of (second (first walk)))}] (map (fn [[signal to]] {:signal signal :shows (of to) :outcome {:took (if (< (rng/next-double! r) 0.5) 3 1)}})) (rest walk)) state (vary-meta (lived (knowing world) told) assoc :told told)]
        (is (= #{:has} (:its-own state)))
        (is (< (get-in state [:memory :guarded]) 0.15) "it is taken to depend on that no more often than to begin with")
        (testing "nor in a later visit"
          (let [{:keys [from use]} world came (reduce (fn [m [[_ before] [[signal] {:keys [outcome]}]]] (cond-> m (= use signal) (update before (fnil conj []) (:took outcome)))) {} (map vector walk (rest (map vector walk (:told (meta state))))))
                alike (filter (fn [[_ took]] (and (< (count took) 3) (apply = took))) came)]
            (is (seq alike) (pr-str came))
            (doseq [[at [took]] alike :let [there (lived (assoc state :next-fit 1000000) (map (fn [[signal to]] (cond-> {:shows (of to)} signal (assoc :signal signal))) (into [[nil from]] (walk-to world from at)))) [now] (time-taken there use)]]
              (is (< 0.2 (now (- 4 took) 0.0) 0.75) (pr-str at took now)))))))))

(deftest a-rule-was-seen-where-it-held
  ;; it takes now so long and now so long, by chance. Each of both is a rule, and has only those times to show for it
  (doseq [name (keys worlds)]
    (testing name
      (let [[world signal state] (tossed name 5) walk (walks/wandered world 5 100) transitions (by-chance world walk 3 (fn [_ given] (if (= given signal) 0.5 0.0)))
            moments (reduce (fn [m [i [_ from] [given] {:keys [outcome]}]] (cond-> m (= given signal) (update-in [from (:took outcome)] (fnil conj #{}) i))) {} (map vector (rest (range)) walk (rest walk) (rest transitions))) both (filter (fn [[_ took]] (= 2 (count took))) moments)]
        (is (seq both) (pr-str moments))
        (doseq [[at took] both :let [place (frames/place-ref state (first (keep-indexed (fn [i [_ to]] (when (= at to) i)) walk)))]]
          (is (= took (reduce (fn [m {given :signal :keys [brings readings]}] (if-let [seen (when (= given signal) (:provenance (get readings (:reading (first (frames/place-belief state))))))] (update m (:took brings) (fnil into #{}) seen) m)) {} (frames/outcome-rules state place))) (pr-str at)))))))

(deftest what-a-signal-brings-is-a-rule-of-that-place
  ;; read off what is filed: which signal, what it takes, what it brings, where it was seen and when
  (doseq [[name {:keys [alike use brings] :as world}] worlds at alike]
    (testing (str name " " at)
      (let [[walk state] (walked name 120) moments (keep-indexed (fn [i [[_ from] [signal]]] (when (= [at use] [from signal]) (inc i))) (partition 2 1 walk)) place (frames/place-ref state (first (keep-indexed (fn [i [_ to]] (when (= at to) i)) walk)))
            [{:keys [guard weight readings] :as rule} & others] (filter #(= use (:signal %)) (frames/outcome-rules state place))]
        (is (= [:outcome use {:got (brings at use)}] ((juxt :kind :signal :brings) rule)))
        (is (< 0.8 weight))
        (is (every? #(< (:weight %) 0.1) others) (pr-str (map (juxt :brings :weight) others)))
        (is (= {:look 1} (update-vals (:shows guard) count)) "it takes the look, and the agent has nothing to make a difference")
        (is (= [#{place} (set moments)] ((juxt :place-refs :provenance) (get readings (:reading (first (frames/place-belief state)))))))
        (is (= [] (filter :brings (concat (frames/feature-rules state place) (frames/guarded-links state place)))) "it is no change, and leads nowhere"))))
  (doseq [[name {:keys [use gives brings]}] with-key]
    (testing (str name " with what the agent has")
      (let [[walk _ state] (lived-with-key name)
            place (frames/place-ref state (first (keep-indexed (fn [i [_ [at]]] (when (= gives at) i)) walk))) has (fn [n] (looks/recognize (get-in state [:senses :has]) (walks/pattern [:has n])))
            by-has (fn [n] (filter (fn [{:keys [signal guard weight]}] (and (= use signal) (< 0.5 weight) (= #{(has n)} (get-in guard [:agent :has])))) (frames/outcome-rules state place)))]
        (is (= [{:got (brings [gives 0] use)}] (map :brings (by-has 0))))
        (is (= [{:got (brings [gives 1] use)}] (map :brings (by-has 1))))))))

;; ------------------------------------------------------------------- how it ends

(defn- ended "A walk of the world that is over with its last signal, in each of the ways in which that can be told." [world walk brought]
  (let [all (came world walk) before (pop all) {:keys [signal shows]} (peek all)]
    {:seen (conj before {:signal signal :shows shows :outcome brought}) :unseen (conj before {:signal signal :outcome brought})}))

(def ^:private ending-prefix-5-40
  (memoize (fn [name]
             (let [world (worlds name)
                   walk (walks/wandered world 5 40)
                   before (pop (came world walk))]
               [walk (lived (knowing world) before)]))))

(deftest an-ending-is-something-that-a-signal-brings
  ;; with and without a last look, once for each time it came. No signal leads from there to where the agent is next, and
  ;; one that is only cut off is told of as what it is
  (doseq [[name {:keys [from brings] :as world}] worlds]
    (testing name
      (let [[walk prefix-state] (ending-prefix-5-40 name) [_ [last-signal _] :as last-two] (take-last 2 walk) source (second (first last-two)) next-one {:shows {:look (walks/pattern ((:look world) from))}}
            leads-on (fn [state] (into {} (for [{:keys [table size]} (vals (:frames (:memory state))) :when (:met size) [at rows] table [[look signal :as row] outs] rows :when (int? look)] [[at row] outs])))]
        (doseq [[over how] [[true :seen] [true :unseen] [false :seen] [false :unseen]]]
          (testing (str how (if over " and over" " and cut off"))
            (let [brought {:got (brings source last-signal) :over over} all (get (ended world walk brought) how) state (lived prefix-state [(peek all)]) after (lived state [next-one]) without (lived prefix-state (concat (when (= :seen how) [(dissoc (peek all) :outcome)]) [next-one]))]
              (is (= [[((:look world) source) last-signal over 1]] (for [[look signal modality value n] (rows-of after) :when (= :over modality)] [(some (fn [[_ at]] (when (= look (looks/recognize (:looks after) (walks/pattern ((:look world) at)))) ((:look world) at))) walk) signal (get-in after [:outcomes :over :values value]) n])) "it is counted once, where the signal was given")
              (is (= 41 (times after)) "as is all else that came")
              (is (= (leads-on without) (leads-on after)) "and that is all: where signals lead is what it was")
              (is (= 2 (:visit (lived after [next-one]))) "what comes next is another visit")
              (is (< 0.5 (sum (map :weight (filter :place (frames/place-belief state))))) "it is known where it is then as well as where that signal leads")
              (is (= [] (into [] (comp (mapcat #'structure-test/strange) (take 3)) [state after])))
              (is (= [] (take 2 (#'structure-test/of-pieces (@#'filing/ended after))))))))))))

(deftest what-is-over-is-gone-through-again-as-it-was
  ;; also if that is due just then, and if something else is told of after it
  (doseq [[name {:keys [from look] :as world}] worlds how [:seen :unseen]]
    (testing (str name " " how)
      (let [walk (walks/wandered world 5 40) all (get (ended world walk {:over true}) how) begun {:shows {:look (walks/pattern (look from))}} {:keys [rulesets] :as knowing} (knowing world)
            by-then (fn [due all] (lived (assoc knowing :held rulesets :next-fit due :asked {:rules 0 :ties 0 :readings 0 :views 0}) all)) at-last #(by-then % all) told (fn [state] (let [state (@#'filing/ended state)] [(frames/outline state) (sort-by pr-str (map rest (rows-of state))) (set (frames/links state))])) ; looks may have other numbers then
            strange (fn [state] (into [] (comp (mapcat #'structure-test/strange) (take 3)) [state])) once (at-last 1000000) again (at-last 41) on (lived again [begun])]
        (is (= 82 (:next-fit again)) "it was gone through as the last one came")
        (is (= (told once) (told again)))
        (is (= (told (lived once [begun])) (told on)))
        (is (= [] (strange again) (strange on)))
        (testing "with what came after it"
          (let [all (into all (came world (walks/wandered world 7 20))) again (by-then 62 all)]
            (is (= 124 (:next-fit again)))
            (is (= (told (by-then 1000000 all)) (told again)))
            (is (= [] (strange again)))))
        (testing "with a sense that nothing came by before"
          (let [state (lived on [(assoc-in (second all) [:agent :sign] (walks/pattern :sign))])]
            (is (= [] (strange state)))
            (is (= (inc (times (lived on [begun]))) (times (lived state [begun]))))))))))

(deftest no-rule-is-proposed-by-what-nobody-saw
  ;; two ways that end unseen do not end at the same place by that
  (doseq [[name {:keys [from] :as world}] worlds]
    (testing name
      (let [visits (mapcat (fn [seed] (:unseen (ended world (walks/wandered world seed 12) {:over true}))) [5 7]) asked (atom []) proposed proposals/proposed]
        (with-redefs [proposals/proposed (fn [walk & more] (swap! asked conj walk) (apply proposed walk more))]
          (lived (assoc frames/nothing :next-fit 26) visits))
        (is (= [24] (map count (take 1 @asked))) "of 26 moments the last one of each visit is left out")
        (is (every? (fn [walk] (every? (comp some? second) walk)) @asked))))))

(deftest what-is-proposed-goes-by-ways-that-were-seen
  ;; a signal that was given in the dark led from nowhere that is known
  (is (= [[nil 1 2.0] [:on 2 1.0] [nil 1 1.5] [:back 2 0.5]] (@#'filing/in-the-light [[nil 1 2.0] [:on 2 1.0] [:on nil 0.0] [:back nil 0.0] [:on 1 1.5] [:back 2 0.5]]))))

(deftest no-place-is-tied-by-what-nobody-saw
  ;; a signal that led elsewhere than it did before may do so by what was done at another place. If nobody saw where it led it did not
  (doseq [[name {:keys [from signals] :as world}] worlds]
    (testing name
      (let [visits (mapcat (fn [seed] (:unseen (ended world (walks/wandered world seed 20) {:over true}))) [5 7 9]) asked (atom []) tied proposals/tied]
        (with-redefs [proposals/tied (fn [moments & more] (swap! asked conj moments) (apply tied moments more))]
          (lived (assoc (knowing world) :next-fit 63) visits))
        (is (= [63] (distinct (map count @asked))))
        (doseq [{:keys [at signal due] :as moment} (mapcat identity @asked) :when (nil? at)]
          (is (= [nil nil] [signal due]) (pr-str moment)))
        (is (= [3] (distinct (map (fn [moments] (count (remove :at moments))) @asked))) "the last one of each visit")))))

(deftest how-it-ends-is-foretold-where-it-ends
  (doseq [[name {:keys [alike use look from] :as world}] worlds how [:seen :unseen]]
    (testing (str name " " how)
      (let [[at other] alike way (walk-to world from at) there (into [[nil from]] way) back (into [[nil from]] (walk-to world from other))
            visit (fn [walk over] (let [all (mapv #(cond-> % (:signal %) (assoc-in [:outcome :over] false)) (came world walk)) shows {:look (walks/pattern (look (second (peek walk))))}] (conj all (if (and over (= :unseen how)) {:signal use :outcome {:got 0 :over over}} {:signal use :shows shows :outcome {:got 0 :over over}}))))
            state (lived (knowing world) (mapcat (fn [_] (concat (visit there true) (visit back false))) (range 3))) over (fn [walk] (let [state (lived state (map #(dissoc % :outcome) (came world walk)))] (sum (map (fn [{:keys [weight outcome-dist]}] (* weight (get-in outcome-dist [:over true] 0.0))) (:hypotheses (frames/generative-step state (frames/place-belief state) use {}))))))]
        (is (< 0.8 (over there)))
        (is (< (over back) 0.2) "though it looks the same")))))

;; --------------------------------------------------------------------- as steps

(deftest steps-tell-what-they-brought
  (doseq [[name world] worlds]
    (testing name
      (let [[walk prefix-state] (ending-prefix-5-40 name) all (ended world walk {:got 7 :over true})
            seen-s (lived prefix-state [(peek (:seen all))])
            unseen-s (lived prefix-state [(peek (:unseen all))])
            of (fn [how] (let [state (if (= :seen how) seen-s unseen-s)
                               state (lived state [{:shows {:look (walks/pattern ((:look world) (:from world)))}}])]
                           (frames/steps state (:reading (first (frames/place-belief state))) (range 1 41))))
            seen-steps (of :seen)
            unseen-steps (of :unseen)]
        (is (= (map :outcome (rest (:seen all))) (map :outcome seen-steps)))
        (is (= (map :outcome (rest (:unseen all))) (map :outcome unseen-steps)))
        (is (= (map #(dissoc % :moment) (pop (vec seen-steps))) (map #(dissoc % :moment) (pop (vec unseen-steps)))) "all that came before is the same")
        (let [[seen unseen] (map (comp peek vec) [seen-steps unseen-steps])]
          (is (= (dissoc seen :to :shows) (dissoc unseen :to :shows)))
          (is (= [nil {}] ((juxt :to :shows) unseen)) "nobody saw where the last one led"))
        (testing "by the likeliest reading, also if nobody knows where the agent is by now"
          (let [moments (range 1 41)]
            (is (= (frames/steps seen-s (:reading (first (frames/place-belief seen-s))) moments) (frames/steps seen-s moments)))
            (is (= (map #(dissoc % :to :shows) (frames/steps seen-s moments)) (map #(dissoc % :to :shows) (frames/steps unseen-s moments))))
            (is (= (map (partial frames/place-ref unseen-s) (range 40)) (map :from (frames/steps unseen-s moments))))))))))

(deftest it-is-kept-with-all-else
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world 5 80) [before since] (split-at 50 (came world walk)) state (lived (knowing world) before) kept (dissoc state :rulesets :held :memory :before :best :guesses :others) again (merge state (edn/read-string (pr-str (select-keys kept [:outcomes :log :trail :usual]))))
            [a b] (map #(lived % since) [state again])]
        (is (= (:surprise a) (:surprise b)))
        (is (= (:memory a) (:memory b)))))))
