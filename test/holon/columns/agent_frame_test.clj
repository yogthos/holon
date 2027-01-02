(ns holon.columns.agent-frame-test
  "What the agent shows itself goes where it goes. Nobody tells it which of its senses
  tell of that: what costs least is right. And what a signal does may depend on it,
  which is learned where it is needed and nowhere else."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-memory :as memory]
            [holon.columns.grid-compiler :as compiler]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.walks :as walks]
            [holon.free-energy :as fe]
            [holon.rng :as rng]))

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

(defn- numbers
  "Numbers that are so many `twos` and `threes` multiplied, of which only the rest by 7 is seen,
  so that 1 looks like 8 and 36. There are two modes, which :flip changes at 3. In one of
  them the highest one without a 3 can be doubled once more."
  [twos threes]
  (let [times (fn [n by] (reduce * (repeat n by))) ats (set (for [i (range (inc twos)) j (range (inc threes))] (* (times i 2) (times j 3)))) last-one (times twos 2) one-more (* 2 last-one)]
    {:from {:at 1 :has 0} :signals [:double :halve :triple :third :flip] :moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]} :takes [3 :flip] :opens [last-one :double one-more] :has [0 1]
     :place (fn [{:keys [at]}] (mod at 7)) :sound (fn [{:keys [at]}] (mod at 5))
     :leads (fn [{:keys [at has] :as w} signal]
              (if (= :flip signal)
                (if (= 3 at) (assoc w :has (- 1 has)) w)
                (let [to (case signal :double (* 2 at) :halve (/ at 2) :triple (* 3 at) :third (/ at 3))] (if (or (ats to) (and (= [last-one one-more] [at to]) (= 1 has))) (assoc w :at to) w))))}))
(def ^:private powers "Up to 36, and 8." (numbers 2 2))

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
      (let [world (worlds name)
            state (if (= {:p :place :q :has} of)
                    (nth (second (walked name)) 60)
                    (peek (lived world of (knowing world) (walks/wandered world (tried name) 60))))]
        (is (= its-own (own state)))
        (is (certain? state) (pr-str (frames/carried state)))))))

(deftest as-long-as-it-may-be-either-both-are-kept
  (doseq [[name world] worlds]
    (testing name
      (let [state (peek (lived world {:p :place :q :has} frames/nothing (walks/wandered world 1 3))) belief (frames/place-belief state)]
        (is (= #{#{} #{:p} #{:q}} (into #{} (comp (filter :place) (map (comp first peek :reading))) belief)) "none, the one or the other is of the agent")
        (is (close? 1.0 (reduce + (map :weight belief))))
        (is (every? (fn [[_ p]] (< 0.001 p 0.5)) (frames/carried state)) "what is told of what is there is of the place, to begin with")
        (is (every? (fn [[sense p]] (close? p (reduce + 0.0 (map :weight (filter #(contains? (frames/own-senses state (:reading %)) sense) (filter :reading belief)))))) (frames/carried state)) "that is how the guesses are divided")))))

(deftest each-of-them-has-as-many-guesses-as-it-is-likely
  ;; when all is gone through again they are asked roughly, and what is likely then is asked for good
  (doseq [[name seed] {"rooms" 2 "algebra" 3}]
    (testing name
      (let [world (worlds name) state (peek (lived world {:p :place :q :has} (knowing world) (walks/wandered world seed 16))) [one other] (sort-by @#'filing/in-all (@#'filing/by-each (@#'filing/again (assoc state :asked {:rules 0 :ties 0 :readings 0 :views 0}))))]
        (is (= #{#{} #{:q}} (set (map :its-own [one other]))))
        (is (<= 0.0 (- (@#'filing/in-all other) (@#'filing/in-all one)) 3.0))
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

;; ------------------------------------------------ what is left open of that

(defn- all-ways "All ways to take some senses for the agent's own. One has to tell the places apart." [of]
  (remove #(= (count of) (count %)) (reduce (fn [ways sense] (into ways (map #(conj % sense)) ways)) [#{}] of)))
(defn- some-hints [r n] (into {} (map (fn [i] [(keyword (str "s" i)) (+ 0.02 (* 0.9 (rng/next-double! r)))])) (range n)))
(defn- sum [some] (reduce + 0.0 some))

(deftest all-ways-to-take-it-are-known-from-the-hints
  ;; how likely all are to begin with that were never asked follows from those that were, and nobody has to go through them
  (let [r (rng/make-rng 1)]
    (doseq [n (range 1 7) _ (range 4) :let [hints (some-hints r n) all (all-ways (keys hints)) p (fn [own] (Math/exp (- (senses/believed hints own))))]]
      (testing hints
        (is (= (count all) (senses/ways-to-take n)))
        (is (close? 1.0 (sum (map p all))))
        ;; they explain what was sensed as well as each other, so the one is only dearer than the other for what it takes to say it
        (doseq [asked [[] (take 1 all) (filter (fn [_] (< (rng/next-double! r) 0.5)) all)] :let [others (remove (set asked) all) left (sum (map p others)) [nats carried] (senses/never-asked hints (into {} (map (fn [own] [own [(senses/believed hints own) 0]])) asked))] :when (seq others)]
          (is (close? left (Math/exp (- nats))))
          (doseq [sense (keys hints)] (is (close? (/ (sum (map p (filter #(% sense) others))) left) (carried sense)))))
        (is (nil? (senses/never-asked hints (into {} (map (fn [own] [own [0.0 0]])) all))) "nothing is open once all were asked")
        (is (every? true? (map close? (sort (map #(senses/believed hints %) all)) (map first (senses/views hints {} #{} :all)))) "if all are asked the likeliest comes first")
        (is (= (set all) (set (map second (senses/views hints {} #{} :all)))))))))

(deftest the-less-the-others-explain-the-less-is-open
  ;; what was never asked is taken to be as good as the best one, and with each that was asked and is not more like that one
  (let [hints {:a 0.1 :b 0.1 :c 0.1 :d 0.1} all (all-ways (keys hints)) asked (fn [nats] (into {} (map (fn [own] [own [(+ (senses/believed hints own) (if (= #{:a} own) 0.0 nats)) 0]])) (take 8 all))) nats (fn [asked] (first (senses/never-asked hints asked)))]
    (is (contains? (asked 0.0) #{:a}))
    (is (close? (+ (nats (asked 0.0)) (Math/log 4.5)) (nats (asked 1000.0))) "one of eight that explains it, and one more to begin with: two of nine")
    (is (apply < (map (comp nats asked) [0.0 1.0 2.0 5.0])))
    (is (close? (- (nats (asked 5.0)) 3.0) (nats (update-vals (asked 5.0) (fn [[nats moment]] [(- nats 3.0) moment])))) "that is told by the same as all else")))

(deftest each-way-to-take-it-is-asked-again-and-again
  ;; however dear it seemed, as that was some time ago. What is followed and the best one so far are asked each time
  (let [r (rng/make-rng 2)]
    (doseq [n [4 5] more [1 4 7] :let [hints (some-hints r n) all (all-ways (keys hints)) dear (into {} (map (fn [own] [own (* 30.0 (rng/next-double! r))])) all) held (set (take 2 all))]]
      (testing (str n " senses, " more " more at a time")
        (is (= (conj held (second (first (senses/views hints {} held 0)))) (set (map second (senses/views hints {} held 0)))))
        (loop [asked {} rounds []]
          (let [now (map second (senses/views hints asked #{} more))]
            (is (= (inc more) (count (distinct now))))
            (when (seq asked) (is (= (key (apply min-key (comp first val) asked)) (first now))))
            (if (< (count rounds) (* 5 (count all)))
              (let [known (into asked (map (fn [own] [own [(dear own) (count rounds)]])) now) least (reduce min (map first (vals known)))] (recur (update-vals known (fn [[nats moment]] [(- nats least) moment])) (conj rounds now)))
              (let [times (frequencies (apply concat rounds))]
                (is (= (set all) (set (keys times))))
                (is (every? #(< 1 %) (vals times)))))))))))

(def ^:private threefold "What the agent has is told by three senses at once." {:p :place :q :has :r :has :s :has})
(defn- from-scratch "One that is told how signals lead on in this world, and looks for what else holds." [world]
  (let [{:keys [rulesets] :as state} (knowing world)] (assoc state :held rulesets :next-fit (:next-fit frames/nothing))))
(defn- open "How likely it is by some explanations that it is one that was never asked for." [told] (sum (map :weight (remove :own told))))

(defn- tried-out "A walk that gives the signal that was given the least often, wherever it is and whatever it has." [{:keys [from leads signals]} steps]
  (loop [walk [[nil from]] given {}]
    (if (= steps (count walk)) walk
        (let [w (second (peek walk)) signal (first (sort-by #(get given [w %] 0) signals))] (recur (conj walk [signal (leads w signal)]) (update given [w signal] (fnil inc 0)))))))

(def ^:private in-order "What the signals of `powers` do, and that no order matters or only what undoes what."
  (let [pairs [[:double :halve] [:triple :third]]] {:any (topology/by-rules nil (compiler/in-any-order pairs) 3000) :as-given (topology/by-rules nil (mapcat rules/back pairs) 3000)}))
(defn- in-two-ways "How many numbers a walk reached in one more way: as many as it went more ways between two of them than it takes to reach each once." [walk]
  (let [ats (map (comp :at second) walk)] (- (inc (count (into #{} (comp (map set) (filter next)) (partition 2 1 ats)))) (count (distinct ats)))))

(deftest what-was-never-asked-stays-open
  ;; to take one of the three, or two, for the agent's own helps nothing as long as the place still shows the third. That it is all
  ;; three is not likely to begin with, and not asked for until all is gone through again. By then it shows
  ;;
  ;; That the order of :double and :triple does not matter takes 12.03 nats to say. If that is not known, each number that is reached in one
  ;; more way is taken for a new one, and what that shows is one of 6 looks. In `powers` the walk reaches 4 numbers so, that is 7.2 nats, and
  ;; the map without an order is the cheaper one. The larger algebra has 25 numbers and the walk reaches 15 so, that is 26.9 nats, more
  ;; than twice what it takes to say. In 173 steps it tries the same share of all that can be tried as in the smaller one, two of three
  (doseq [[name steps world] [["rooms" 72 key-and-door] ["algebra" 72 powers] ["larger algebra" 173 (numbers 3 5)]]]
    (testing name
      (let [walk (tried-out world steps) truth #{:q :r :s} budget {:guesses 4 :asked {:rules 3 :ties 0 :readings 0}}
            states (vec (rest (reductions (fn [state [signal w]] (:state (frames/observe-transition state {:signal signal :shows (sensed world threefold w)} budget))) (assoc (from-scratch world) :next-fit steps) walk)))
            [before now] [(pop states) (peek states)] told (frames/explanations now) weights (into {} (map (juxt :own :weight)) told)]
        (doseq [state before :let [told (frames/explanations state) carried (frames/carried state)]]
          (is (not-any? #(= truth (:own %)) told) "it is not asked")
          (is (< 1.0e-3 (open told)) "so something is open")
          (is (every? (fn [sense] (< (* 0.5 (open told)) (carried sense))) truth) "and nobody says that it is not so")
          (is (<= (open told) (+ 1.0e-9 (sum (map :weight (remove :place (frames/place-belief state)))))) "nor where the agent is, as if that was all")
          (is (every? (fn [[sense p]] (close? p (sum (map (fn [{:keys [own weight hints]}] (* weight (cond (nil? own) (hints sense) (own sense) 1.0 :else 0.0))) told)))) carried) "both tell the same of that")
          (is (close? 1.0 (sum (map :weight told)))))
        (is (not (truth (first (own (peek before))))) "what was held takes something else for the agent's own, or nothing")
        (is (= truth (own now)) "and then it is found, with all three")
        (is (< (sum (vals (dissoc weights truth nil))) 0.01 0.8 (weights truth)) "nothing else that was asked explains it")
        (is (<= 0.0 (double (get weights nil 0.0)) 0.2) "and what was not asked yet is told, or all 15 views were asked")
        (if (= name "algebra")
          (testing "in a map without an order, as long as that is cheaper"
            (let [in-all (fn [known] (double (first (@#'filing/with-rules (assoc now :others []) nil [known] nil)))) held (:held now)]
              (is (= [(:shape (:as-given in-order))] (map :shape held)))
              (is (< (in-all (:as-given in-order)) (in-all (:any in-order))) "if not, all is to be in one map here as well")))
          (is (= [(count (distinct (map (comp :at second) walk)))] (frames/outline now)) "in one map"))
        (when-not (= name "rooms")
          (let [said (fn [known] (@#'filing/to-say now [(known in-order)])) looks (count (distinct (map (comp (:place world) second) walk))) saves (* (in-two-ways walk) (Math/log looks)) costs (- (said :any) (said :as-given))]
            (is (= (= name "larger algebra") (< (* 2.0 costs) saves) (< costs saves)) [name saves costs])))
        (is (= [] (into [] (comp (mapcat @#'structure-test/strange) (take 3)) (conj (vec (take-nth 16 before)) now))))))))

(deftest each-way-to-take-it-has-rules-of-its-own
  ;; the one that is held may have no use for any, or for others, so another one has to find them by itself before it is said to be
  ;; too dear. Whoever takes the senses in one way only finds them, and then all together are to be as sure of it
  (let [budget {:guesses 8 :asked {:rules 3 :ties 0 :readings 0}}
        hints {:p 0.9 :q 0.1}
        step-with (fn [world] (fn [state [signal w]] (let [{:keys [p q]} (sensed world {:p :place :q :has} w)] (:state (frames/observe-transition state {:signal signal :shows {:q q} :agent {:p p}} budget)))))
        with-next-fit (fn [state n] (cond-> (assoc state :next-fit n) (:kept state) (assoc-in [:kept :next-fit] n) (seq (:others state)) (update :others #(mapv (fn [o] (assoc o :next-fit n)) %))))
        alg-walk (tried-out (worlds "algebra") 48)
        alg-step (step-with (worlds "algebra"))
        alg-prefix (fn [own]
                     (let [run #(reduce alg-step (assoc frames/nothing :next-fit 48) (subvec alg-walk 0 39))]
                       (if own
                         (with-redefs [senses/views (fn [& _] [[(senses/believed hints own) own]])] (run))
                         (run))))
        alg-prefixes (delay (into {nil (alg-prefix nil)} (for [own (all-ways (keys hints))] [own (alg-prefix own)])))]
    (doseq [[name steps] [["rooms" 40] ["algebra" 40] ["algebra" 48]]
            :let [world (worlds name)
                  walk (if (= name "algebra") (subvec alg-walk 0 steps) (tried-out world steps))
                  step (step-with world)
                  through (fn [own]
                            (let [run #(if (= name "algebra")
                                         (reduce step (with-next-fit (@alg-prefixes own) steps) (subvec walk 39))
                                         (reduce step (assoc frames/nothing :next-fit steps) walk))]
                              (if own
                                (with-redefs [senses/views (fn [& _] [[(senses/believed hints own) own]])] (run))
                                (run))))]]
      (testing (str name " " steps)
        (let [weights (into {} (map (juxt :own :weight)) (frames/explanations (through nil)))
              nats (into {} (for [own (all-ways (keys hints))] [own (@#'filing/in-all (through own))]))
              all (fe/log-sum-exp (map - (vals nats)))]
          (doseq [[own nats] nats :let [alone (- (- nats) all)] :when (< -7.0 alone)] (is (< (abs (- (Math/log (max 1.0e-300 (double (weights own 0.0)))) alone)) 1.0) (str own " " (weights own) " " (Math/exp alone)))))))))

(deftest what-was-broken-off-is-taken-to-go-on-like-that
  ;; so one that is dear from the beginning and one that was gone through to the end can be told apart
  (let [log (vec (range 12)) dear (fn [through] (@#'filing/at-this-rate {:log log} {:log (subvec log 0 through) :before {:cost 10.0} :surprise 14.0 :hindsight 1.0}))]
    (is (close? 30.0 (dear 4)) "a third of all took ten")
    (is (close? 13.0 (dear 12)) "it took what it took, by what is known of it now")))

(deftest to-ask-all-is-to-ask-each-alone
  ;; one that takes the senses in one way only, for each of them, is as sure of it as all are together, if none is left out. Once all is
  ;; gone through again they begin with what the likeliest had learned by then of how much is alike and in doubt, so each alone is given that as well
  (doseq [[name world] worlds]
    (testing name
      (let [walk (tried-out world 17) hints (zipmap (keys threefold) (repeat 0.1)) all {:ways :all :guesses 8 :asked {:views :all :rules 1 :ties 0 :readings 0}} odds @#'memory/odds begins (atom #{})
            through (fn [] (vec (rest (reductions (fn [{:keys [state]} [signal w]] (frames/observe-transition state {:signal signal :shows (sensed world threefold w)} all)) {:state (from-scratch world)} walk))))
            in-all (fn [state] (- (fe/log-sum-exp (map (comp - @#'filing/in-all) (@#'filing/by-each state))))) together (with-redefs [memory/odds (fn [memory] (let [begin (odds memory)] (swap! begins conj begin) begin))] (through))
            alone (into {} (for [own (all-ways (keys threefold))] [own (mapv (comp in-all :state) (with-redefs [memory/odds (fn [_] (first @begins)) senses/views (fn [& _] [[(senses/believed hints own) own]])] (through)))]))]
        (is (= 15 (count alone))) (is (= 1 (count @begins)))
        (doseq [[moment off] {2 1.0e-6 9 1.0e-6 14 1.0e-6 16 1.0e-6} :let [{:keys [state left-out]} (together moment) told (frames/explanations state) nats (update-vals alone #(nth % moment)) least (reduce min (vals nats)) likely (sum (map #(Math/exp (- least %)) (vals nats)))]]
          (testing (str "after " moment)
            (is (= [0 0] ((juxt :views :readings) left-out)))
            (is (= (set (keys nats)) (set (map :own told))) "none is given up, and nothing is open")
            (is (< (abs (- (in-all state) (- least (Math/log likely)))) off) "it is as surprising as by each of them")
            (doseq [{:keys [own weight]} told] (is (< (abs (- (Math/log weight) (- least (nats own) (Math/log likely)))) (* 2 off)) (str own)))))))))

(deftest what-is-not-asked-is-told
  (doseq [[name world] worlds]
    (testing name
      (let [walk (tried-out world 17) through (fn [views] (reduce (fn [{:keys [state]} [signal w]] (frames/observe-transition state {:signal signal :shows (sensed world threefold w)} {:guesses 8 :asked {:views views :rules 0 :ties 0}})) {:state (from-scratch world)} walk))
            [few all] (map through [1 :all]) followed #(count (into #{} (map :its-own) (@#'filing/by-each (:state %))))]
        (is (< 0 (:views (:left-out few)) 14) "of fifteen")
        (is (= 0 (:views (:left-out all))))
        (is (false? (:all-asked? few)))
        (is (<= (followed few) (followed all)))))))

(deftest what-is-open-is-kept
  ;; what was asked when, how dear it was, and what was not are data like all else, so whoever goes on from there comes to the same
  (doseq [[name world] worlds]
    (testing name
      (let [walk (tried-out world 34) [before since] (split-at 20 walk) state (peek (lived world threefold (from-scratch world) before)) kept (edn/read-string (pr-str (select-keys state [:hints :given-up :asked :left-out :ways]))) again (merge state kept) told (fn [state] (mapv frames/explanations (lived world threefold state since)))]
        (is (seq (:given-up kept)))
        (is (every? (fn [[[own ties] [nats moment]]] (and (set? own) (vector? ties) (<= 0.0 nats) (<= 0 moment 19))) (:given-up kept)) "by how much, and when")
        (is (= (frames/explanations state) (frames/explanations again)))
        (is (= (frames/carried state) (frames/carried again)))
        (is (= (told state) (told again)))))))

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
                      [hypotheses (for [p (all :p) q (all :q) :let [comes (Math/exp (:log-likelihood (frames/observe-transition state {:signal signal :shows {:p (pattern :p p) :q (pattern :q q)}} {}))) [named open wrong] (walks/as-told state hypotheses {:p p :q q} likely)]]
                                    [moment signal [p q] (- named wrong) comes (+ open wrong)])]))] ; to say which looks came together for the first time is paid as well if one of them is not so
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
  ;; it only tells in which order they are gone through; under factored chain order P(S1)P(S2|S1), early #{}-view surprise differs slightly (~0.3 nats) while carried and outline agree
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world (tried name) 50)
            one (nth (second (walked name)) 50)
            other (peek (lived world {:y :place :b :has} (knowing world) walk))
            c1 (frames/carried one) c2 (update-keys (frames/carried other) {:y :p :b :q})]
        (is (< (abs (- (double (:surprise one)) (double (:surprise other)))) 0.5))
        (is (every? (fn [k] (< (abs (- (double (c1 k)) (double (c2 k)))) 1.0e-3)) (keys c1)) (pr-str [c1 c2]))
        (is (= (frames/outline one) (frames/outline other)))))))
