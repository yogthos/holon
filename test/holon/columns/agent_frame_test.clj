(ns holon.columns.agent-frame-test
  "What the agent shows itself goes where it goes. Nobody tells it which of its senses
  tell of that: what costs least is right. And what a signal does may depend on it,
  which is learned where it is needed and nowhere else."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frames :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.columns.walks :as walks]))

;; ---------------------------------------------------------------- two domains

;; Both have ten places, some of which look the same. At one of them a signal changes what the
;; agent shows, and there and back again. One of two states of it opens the way to the tenth.

(def ^:private key-and-door
  "Three rows of three places, three of them bare. At [0 0] hangs a key, that :e takes and
  hangs back. With it :c leads from [2 1] to [3 1]."
  (let [ats (set (for [x (range 3) y (range 3)] [x y])) moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}]
    {:from {:at [1 1] :has :nothing} :signals [:a :b :c :d :e] :moves moves :takes [[0 0] :e] :opens [[2 1] :c [3 1]] :has [:nothing :key]
     :place (fn [{:keys [at]}] (if (#{[2 0] [1 1] [0 2]} at) :bare at)) :sound (fn [{[x y] :at}] (mod (+ x (* 2 y)) 3))
     :leads (fn [{:keys [at has] :as w} signal]
              (if (= :e signal)
                (if (= [0 0] at) (assoc w :has ({:nothing :key :key :nothing} has)) w)
                (let [to (mapv + at (moves signal))] (if (or (ats to) (and (= [[2 1] [3 1]] [at to]) (= :key has))) (assoc w :at to) w))))}))

(def ^:private powers
  "Numbers with no other factors than 2 and 3, up to 36, of which only the rest by 7 is seen,
  so that 1 looks like 8 and 36. There are two modes, which :flip changes at 3. In one of
  them 4 can be doubled once more."
  (let [ats #{1 2 4 3 6 12 9 18 36}]
    {:from {:at 1 :has 0} :signals [:double :halve :triple :third :flip] :moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]} :takes [3 :flip] :opens [4 :double 8] :has [0 1]
     :place (fn [{:keys [at]}] (mod at 7)) :sound (fn [{:keys [at]}] (mod at 5))
     :leads (fn [{:keys [at has] :as w} signal]
              (if (= :flip signal)
                (if (= 3 at) (assoc w :has (- 1 has)) w)
                (let [to (case signal :double (* 2 at) :halve (/ at 2) :triple (* 3 at) :third (/ at 3))] (if (or (ats to) (and (= [4 8] [at to]) (= 1 has))) (assoc w :at to) w))))}))

(def ^:private worlds {"rooms" key-and-door "algebra" powers})

(defn- sensed "What some senses tell, {sense pattern}. Each is of the `:place`, its `:sound`, or what the agent `:has`." [world of w]
  (into {} (map (fn [[sense what]] [sense (walks/pattern [what (if (= :has what) (:has w) ((what world) w))])])) of))

(defn- lived "The states along a walk through senses of these, one for each moment. `as` may say in which way they are told." [world of state walk & [as]]
  (vec (rest (reductions (fn [state [signal w]] (:state (frames/observe-transition state (assoc ((or as #(hash-map :shows %)) (sensed world of w)) :signal signal) {}))) state walk))))

(defn- knowing "One that knows nothing yet but how signals lead on in this world." [{:keys [moves]}] (ruled/known-to (ruled/by-moves moves)))

(def ^:private tried "Walks on which the way was tried with and without what it takes, more than once, and that was taken and put back." {"rooms" 9 "algebra" 52})
(def ^:private walked
  "Such a walk and the states along it, of one that knows how signals lead on."
  (memoize (fn [name] (let [world (worlds name) walk (walks/wandered world (tried name) 160)] [walk (lived world {:p :place :q :has} (knowing world) walk)]))))

(defn- own "The senses that most likely tell of the agent itself." [state] (set (keep (fn [[sense p]] (when (< 0.5 p) sense)) (frames/carried state))))
(defn- certain? "Whether next to nothing is left open of which these are." [state] (every? (fn [[_ p]] (or (< p 0.01) (< 0.99 p))) (frames/carried state)))
(defn- close? [a b] (< (abs (- (double a) (double b))) 1.0e-6))

(defn- route "The signals by which it goes from one state of the world to one that is `done?`." [{:keys [signals leads]} from done?]
  (loop [[[w path] & more] [[from []]] seen #{from}]
    (cond (nil? w) nil (done? w) path
          :else (let [on (for [signal signals :let [to (leads w signal)] :when (not (seen to))] [to (conj path signal)])] (recur (into (vec more) on) (into seen (map first on)))))))

(defn- looks-of "The looks of what is sensed, {sense look}." [{:keys [senses]} sensed] (into {} (map (fn [[sense pattern]] [sense (second (looks/learn (senses sense) pattern))])) sensed))
(defn- ahead "What is believed after some signals, in thought." [state signals]
  (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {:hypotheses 60}))) (frames/place-belief state) signals))
(defn- best [hypotheses] (apply max-key :weight (filter :place hypotheses)))

(defn- likely
  "How likely it is by some hypotheses that this is sensed, {sense look}, and how much more it
  may be: [named open]. What is `:other` is none of what those tell that are at the same place
  by the same reading."
  [hypotheses looks]
  (let [by (fn [features else] (reduce-kv (fn [p sense look] (let [shown (features sense)] (* p (get shown look (get shown else 0.0))))) 1.0 looks))
        told (into #{} (comp (filter #(and (:place %) (pos? (by (:features %) nil)))) (map (juxt :place :reading))) hypotheses)]
    (reduce (fn [[named open] {:keys [place reading weight features]}]
              (let [p (by features nil)]
                (cond (nil? place) [named (+ open weight)] (pos? p) [(+ named (* weight p)) open] (told [place reading]) [named open] :else [named (+ open (* weight (by features :other)))])))
            [0.0 0.0] hypotheses)))

;; --------------------------------------------------------- what the agent's own is

(deftest what-goes-with-the-agent-is-learned
  ;; which rules there are is not known either, and what the senses are called says nothing
  (doseq [[name of its-own seed steps] [["rooms" {:p :place :q :has} #{:q} 1 100] ["algebra" {:q :place :p :has} #{:p} 2 100] ["rooms" {:q :place :p :sound} #{} 1 40] ["algebra" {:p :place :q :sound} #{} 1 40]]]
    (testing (str name " " of)
      (let [world (worlds name) state (peek (lived world of frames/nothing (walks/wandered world seed steps)))]
        (is (= its-own (own state)))
        (is (certain? state) (pr-str (frames/carried state)))))))

(deftest it-is-learned-whatever-the-senses-are-called
  (doseq [name (keys worlds) [of its-own] [[{:p :place :q :has} #{:q}] [{:q :place :p :has} #{:p}] [{:p :place :q :sound} #{}] [{:q :place :p :sound} #{}]]]
    (testing (str name " " of)
      (let [world (worlds name) state (peek (lived world of (knowing world) (walks/wandered world (tried name) 60)))]
        (is (= its-own (own state)))
        (is (certain? state) (pr-str (frames/carried state)))))))

(deftest as-long-as-it-may-be-either-both-are-kept
  (doseq [[name world] worlds]
    (testing name
      (let [state (peek (lived world {:p :place :q :has} frames/nothing (walks/wandered world 1 3))) belief (frames/place-belief state)]
        (is (= #{#{} #{:p} #{:q}} (into #{} (map (comp first peek :reading)) belief)) "none, the one or the other is of the agent")
        (is (close? 1.0 (reduce + (map :weight belief))))
        (is (every? (fn [[_ p]] (< 0.001 p 0.5)) (frames/carried state)) "what is told of what is there is of the place, to begin with")
        (is (every? (fn [[sense p]] (close? p (reduce + 0.0 (map :weight (filter #(contains? (frames/own-senses state (:reading %)) sense) (filter :reading belief)))))) (frames/carried state)) "that is how the guesses are divided")))))

(deftest each-of-them-has-as-many-guesses-as-it-is-likely
  ;; when all is gone through again they are asked roughly, and what is likely then is asked for good
  (doseq [[name seed] {"rooms" 2 "algebra" 6}]
    (testing name
      (let [world (worlds name) state (peek (lived world {:p :place :q :has} (knowing world) (walks/wandered world seed 16))) [one other] (sort-by @#'frames/in-all (@#'frames/by-each (@#'frames/again (assoc state :asked {:rules 0 :ties 0 :readings 0}))))]
        (is (= #{#{:p} #{:q}} (set (map :its-own [one other]))))
        (is (<= 0.0 (- (@#'frames/in-all other) (@#'frames/in-all one)) 3.0))
        (is (= 4 (:enough other)) "so many it had at least")
        (is (< 4 (count (:guesses other))))))))

(deftest a-wrong-word-about-it-is-given-up
  ;; one is told of the place as if it were of the agent, and the other way round
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world (tried name) 90) states (lived world {:p :place :q :has} (knowing world) walk (fn [{:keys [p q]}] {:shows {:q q} :agent {:p p}}))]
        (is (= #{:p} (own (first states))) "at first it believes what it is told")
        (is (= #{:q} (own (peek states))))
        (is (certain? (peek states)))))))

(deftest a-sense-that-comes-later-told-nothing-until-then
  ;; it is asked for all that was as well, and is the same as if it had been there and silent
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world (tried name) 90) [before since] (split-at 25 walk) all {:p :place :q :has}
            late (lived world all (peek (lived world {:p :place} (knowing world) before)) since)
            silent (lived world all (peek (lived world all (knowing world) before (fn [sensed] {:shows (assoc sensed :q [])}))) since)
            alike (fn [state sense] (let [looks (map #(get-in % [2 sense]) (:log state))] (map #(.indexOf looks %) looks)))] ; which moments look the same, whatever its number
        (is (= #{:p :q} (set (keys (frames/carried (first late))))))
        (is (= (count walk) (count (:log (peek late)))) "no moment is lost")
        (doseq [sense [:p :q]] (is (= (alike (peek late) sense) (alike (peek silent) sense)) sense))
        (doseq [state [(peek late) (peek silent)]]
          (is (= #{:q} (own state)))
          (is (certain? state) (pr-str (frames/carried state)))
          (is (= [(count (distinct (map (comp :at second) walk)))] (frames/outline state)) "one map, with the places from before"))))))

;; ------------------------------------------------- what depends on what the agent has

(deftest there-is-one-map-whatever-the-agent-has
  (doseq [name (keys worlds)]
    (let [[walk states] (walked name)] (is (= [(count (distinct (map (comp :at second) walk)))] (frames/outline (peek states))) name))))

(deftest a-way-is-open-to-who-has-what-it-takes
  ;; in thought it goes to the way, with what opens it and without, and takes it or puts it back before if it has to
  (doseq [[name {:keys [leads opens has] :as world}] worlds]
    (testing name
      (let [[walk states] (walked name) state (peek states) here (second (peek walk)) [door signal beyond] opens]
        (doseq [with has :let [path (route world here #(and (= door (:at %)) (= with (:has %)))) there (reduce leads here path) after (leads there signal) belief (ahead state path)]]
          (testing (str "with " with " by " path)
            (is (= (= with (second has)) (= beyond (:at after))) "in the world")
            (is (< 0.5 (first (likely belief (looks-of state (sensed world {:p :place :q :has} there))))) "it is there, and has it")
            (is (< 0.5 (first (likely (ahead state (conj path signal)) (looks-of state (sensed world {:p :place :q :has} after))))) "and from there it goes as in the world")
            (is (= (= with (second has)) (< 0.5 (reduce + 0.0 (vals (frames/available-links state (best belief) [signal]))))) "which is a link that is there or not")))))))

(deftest what-the-agent-has-is-its-own-in-thought-as-well
  ;; what it takes in thought it has from then on, wherever it goes, and only in that branch
  (doseq [[name {:keys [leads takes has] :as world}] worlds]
    (testing name
      (let [[walk states] (walked name) state (peek states) {had :has :as here} (second (peek walk)) [hook signal] takes other (first (remove #{had} has)) look (fn [has] (:q (looks-of state (sensed world {:q :has} {:has has}))))
            taken (conj (route world here #(= hook (:at %))) signal) away (route world (reduce leads here taken) #(and (not= hook (:at %)) (= other (:has %)) (not= (:at here) (:at %))))
            changed (fn [signals] (:overlay (best (ahead state signals))))]
        (is (= {} (changed (pop taken))) "as long as nothing is changed")
        (is (= {:agent {:q (look other)}} (changed taken)))
        (is (= {:agent {:q (look other)}} (changed (into taken away))) "no place is told to be changed, only the agent")
        (is (= {} (changed (conj taken signal))) "and if it is put back all is as it was")))))

;; ------------------------------------------------------- what that is, said as rules

(deftest what-a-signal-does-to-the-agent-is-a-rule-in-one-direction
  (doseq [[name {:keys [takes has] :as world}] worlds]
    (testing name
      (let [[walk states] (walked name) state (peek states) [hook signal] takes moment (.indexOf (mapv (comp :at second) walk) hook) ref (frames/place-ref state moment) rules (frames/feature-rules state ref)
            look (fn [has] (:q (looks-of state (sensed world {:q :has} {:has has})))) given (fn [with] (set (keep-indexed (fn [i [[_ was] [by]]] (when (= [hook with signal] [(:at was) (:has was) by]) (inc i))) (partition 2 1 walk))))
            of (fn [from to] (filter #(= [signal [{:target :agent :before #{[:q (look from)]} :after #{[:q (look to)]}}]] [(:signal %) (:effects %)]) rules))]
        (doseq [[from to] [has (reverse has)] :let [[told & more] (of from to) readings (frames/place-belief state) sure (:reading (first (sort-by (comp - :weight) readings)))]]
          (is (empty? more) "it is told once")
          (is (= #{ref} (get-in told [:guard :at])) "of the only place where it came")
          (is (< 0.9 (:weight told)))
          (is (= #{(look from)} (get-in told [:guard :agent :q])) "for who has this")
          (is (= (into #{} (keep :reading) readings) (set (keys (:readings told)))) "whatever else is not sure")
          (is (= [(given from) #{ref}] ((juxt :provenance :place-refs) (get-in told [:readings sure]))) "each time that it was done, and no other"))
        (is (every? #(= :feature (:kind %)) rules))
        (is (= (count rules) (count (set (map :rule-id rules)))) "each has a name of its own")
        (is (not-any? #(some #{signal} (concat (:left %) (:right %))) (mapcat topology/rules-of (vals (frames/rulesets state)))) "that it undoes itself is no way that leads back")))))

(deftest what-is-foretold-tells-by-which-rules
  (doseq [[name {:keys [takes opens has] :as world}] worlds]
    (testing name
      (let [[walk states] (walked name) [hook signal] takes [from to] has state (:state (frames/observe-transition (peek states) {:shows (sensed world {:p :place :q :has} {:at hook :has from})} {})) look (fn [has] (:q (looks-of state (sensed world {:q :has} {:has has}))))
            ref (frames/place-ref state (.indexOf (mapv (comp :at second) walk) hook)) there (filter #(= ref (:place %)) (frames/place-belief state)) all (fn [signal] (:hypotheses (frames/generative-step state there signal {}))) step (comp best all)
            known (into {} (map (juxt :rule-id identity)) (frames/feature-rules state ref)) applied (map known (:applied-rules (step signal)))]
        (is (seq there))
        (is (seq applied))
        (is (every? #(= [signal #{(look from)} [{:target :agent :before #{[:q (look from)]} :after #{[:q (look to)]}}]] [(:signal %) (get-in % [:guard :agent :q]) (:effects %)]) applied))
        (let [{changed true as-it-was false} (group-by #(contains? (get-in % [:overlay :agent] {}) :q) (all signal))]
          (is (seq as-it-was) "it may be that nothing is changed this time")
          (is (every? #(= #{} (:applied-rules %)) as-it-was) "and then no rule was")
          (is (every? (fn [{:keys [applied-rules overlay]}] (every? #(= #{[:q (get-in overlay [:agent :q])]} (get-in (known %) [:effects 0 :after])) applied-rules)) changed) "nor one that tells of something else"))
        (doseq [other (:signals world) :when (not= other signal)] (is (= #{} (:applied-rules (step other))) "nothing is changed by going elsewhere"))))))

(deftest a-guard-is-only-there-where-it-is-needed
  (doseq [[name {:keys [opens takes has] :as world}] worlds]
    (testing name
      (let [[walk states] (walked name) state (peek states) moment (fn [at] (.indexOf (mapv (comp :at second) walk) at)) look (fn [has] (:q (looks-of state (sensed world {:q :has} {:has has}))))
            tried (reduce (fn [m [[_ w] [signal to]]] (if (= (:at w) (:at to)) m (update m [(:at w) signal] (fnil conj #{}) (:has w)))) {} (partition 2 1 walk)) asked (sort-by str (remove #{(pop opens)} (keep (fn [[way had]] (when (= 2 (count had)) way)) tried)))
            links (fn [[at signal] with] (filter #(and (= signal (:signal %)) (true? (place/holds? (select-keys (:guard %) [:agent]) {:agent {:q (look with)}}))) (frames/guarded-links state (moment at)))) weigh (fn [links] (reduce + 0.0 (map :weight links))) guarded? #(contains? (:guard %) :agent)]
        (is (< 5 (count asked)) "many ways were gone with the one and with the other")
        (doseq [way asked with has :let [links (links way with)]]
          (is (< (weigh (filter guarded? links)) 0.3 0.6 (weigh (remove guarded? links))) (str way " leads on whatever it has")))
        (let [[without with] (map #(links (pop opens) %) has) [open] (sort-by (comp - :weight) with)]
          (is (= #{(look (second has))} (get-in open [:guard :agent :q])) "this one only to who has that")
          (is (= (frames/place-ref state (moment (peek opens))) (:to open)))
          (is (< (weigh (remove guarded? with)) 0.1 0.6 (weigh (filter guarded? with))))
          (is (< (weigh without) 0.1)))))))

;; ------------------------------------------------------- one mechanic for both

(deftest what-is-foretold-is-what-it-costs-when-it-comes
  (doseq [[name {:keys [signals] :as world}] worlds of [{:p :place :q :has} {:p :place :q :sound}]]
    (testing (str name " " of)
      (let [states (lived world of (assoc (knowing world) :again 1000000) (walks/wandered world 3 70)) ; only what the step itself costs is asked
            asked (for [moment (range 4 70 13) signal signals :let [state (states moment) all (update-vals (:senses state) (comp vec keys :looks)) pattern (fn [sense look] (looks/pattern (get-in state [:senses sense]) look))]]
                    (let [{:keys [hypotheses]} (frames/generative-step state (frames/place-belief state) signal {})]
                      [hypotheses (for [p (all :p) q (all :q) :let [comes (Math/exp (:log-likelihood (frames/observe-transition state {:signal signal :shows {:p (pattern :p p) :q (pattern :q q)}} {}))) [named open] (likely hypotheses {:p p :q q})]]
                                    [moment signal [p q] named comes open])]))]
        (is (every? (fn [[hypotheses]] (close? 1.0 (reduce + (map :weight hypotheses)))) asked) "all that may come together")
        (is (every? (fn [[_ each]] (< (reduce + (map #(nth % 4) each)) 1.000001)) asked) "what was ever sensed is no more than all there is")
        (is (< (reduce max (map (comp :weight peek first) (take-last (count signals) asked))) 0.1) "in the end little is left open")
        (is (= [] (take 3 (remove (fn [[_ _ _ named comes open]] (<= (- named 1.0e-6) comes (+ named open 1.0e-6))) (mapcat second asked)))) "[moment signal looks foretold costs left-open]")))))

(deftest what-the-agent-never-showed-may-come-as-well
  ;; in thought that is as likely as it costs once it comes. It is one of those that nothing tells of, where it is known that this sense is the agent's own
  (doseq [[name {:keys [signals] :as world}] worlds of [{:p :place :q :has} {:p :place :q :sound}]]
    (testing (str name " " of)
      (with-redefs [senses/views (fn [& _] [[0.0 #{:q}]])]
        (let [states (lived world of (knowing world) (walks/wandered world 3 31)) sum #(reduce + 0.0 %)
              asked (for [moment [4 17 30] signal signals :let [{:keys [senses] :as state} (states moment) {:keys [hypotheses]} (frames/generative-step state (frames/place-belief state) signal {}) looks (update-vals senses (comp keys :looks)) there (group-by (juxt :place :reading) (filter :place hypotheses))
                          ;; what is told of none of the others at the same place by the same reading they share with it
                          foretold (sum (for [some (vals there)] (/ (sum (map #(* (:weight %) (get-in % [:features :q :other] 0.0)) some)) (inc (count (remove (into #{} (mapcat (comp keys :q :features)) some) (:q looks)))))))
                          costs (sum (for [p (cons (walks/pattern :never-met) (map #(looks/pattern (:p senses) %) (:p looks)))] (Math/exp (:log-likelihood (frames/observe-transition state {:signal signal :shows {:p p :q (walks/pattern :nor-this)}} {})))))]]
                      [moment signal foretold costs (sum (map :weight (remove :place hypotheses)))])]
          (is (= [] (take 3 (remove (fn [[_ _ foretold costs open]] (<= (- foretold 1.0e-6) costs (+ foretold open 1.0e-6))) asked))) "[moment signal foretold costs left-open]"))))))

(deftest what-senses-are-called-says-nothing
  ;; it only tells in which order they are gone through
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world (tried name) 50) end (fn [of] (peek (lived world of (knowing world) walk))) one (end {:p :place :q :has}) other (end {:y :place :b :has}) round #(Math/round (* 1.0e6 %))]
        (is (close? (:surprise one) (:surprise other)))
        (is (= (update-vals (frames/carried one) round) (update-vals (update-keys (frames/carried other) {:y :p :b :q}) round)))
        (is (= (frames/outline one) (frames/outline other)))))))
