(ns holon.columns.rule-views-test
  "What is filed can be read as rules, but nobody knows for sure where the agent is and
  which of its senses tell of itself. Each reading has rules of its own, and what one of
  them tells is neither lost nor taken for what another one does."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]))

;; ---------------------------------------------------------------- two domains

;; Two rows of three places. Those in the middle look the same, and so do the last ones. One
;; signal changes what the ones in the middle show, but each to something of its own, and one
;; more leads on to the first place of the row.

(def ^:private lamps
  "In the middle of each row stands a lamp. :e turns one red and the other one green, and off
  again. :f runs on to the wall."
  (let [moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} ats (set (for [x (range 3) y (range 2)] [x y]))]
    {:from {:at [0 0] :on #{}} :signals [:a :b :c :d :e :f] :moves moves :alike [[1 0] [1 1]] :change :e :lead :f
     :look (fn [{:keys [at on]}] (if (on at) ({[1 0] 8 [1 1] 9} at) ({[0 0] 1 [1 0] 2 [2 0] 0 [0 1] 3 [1 1] 2 [2 1] 0} at)))
     :leads (fn [{:keys [at on] :as w} signal]
              (case signal :e (if (= 1 (first at)) (assoc w :on (if (on at) (disj on at) (conj on at))) w) :f (assoc w :at [0 (second at)])
                    (let [to (mapv + at (moves signal))] (if (ats to) (assoc w :at to) w))))}))

(def ^:private powers
  "The numbers 1, 2 and 4, and 3 times each. Only the rest by 4 is seen, so 2 looks like 6 and
  4 like 12. :turn writes 2 and 6 as one over it, which is seen, and back again. :odd takes all
  twos out."
  (let [ats #{1 2 4 3 6 12}]
    {:from {:at 1 :on #{}} :signals [:double :halve :triple :third :turn :odd] :moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]} :alike [2 6] :change :turn :lead :odd
     :look (fn [{:keys [at on]}] (if (on at) (+ 3 at) (mod at 4)))
     :leads (fn [{:keys [at on] :as w} signal]
              (case signal :turn (if (#{2 6} at) (assoc w :on (if (on at) (disj on at) (conj on at))) w) :odd (assoc w :at (if (zero? (mod at 3)) 3 1))
                    (let [to (case signal :double (* 2 at) :halve (/ at 2) :triple (* 3 at) :third (/ at 3))] (if (ats to) (assoc w :at to) w))))}))

(def ^:private worlds {"rooms" lamps "algebra" powers})

(defn- lived [{:keys [look]} state walk] (reduce (fn [state [signal w]] (frames/observe state signal (walks/pattern (look w)))) state walk))
(defn- knowing "One that knows nothing yet but how signals lead on in this world." [{:keys [moves]}] (ruled/known-to (ruled/by-moves moves)))

(def ^:private put-back
  "One that knows all places, and is put to one of the two in the middle that look the same. It
  can not know which: [state walk here], the moment being the last one."
  (memoize (fn [name] (let [{:keys [alike] :as world} (worlds name) walk (vec (walks/wandered world 2 120)) here {:at (first alike) :on #{}}]
                        [(lived world (knowing world) (conj walk [nil here])) (conj walk [nil here]) here]))))

(defn- look-of [state sensed] (second (looks/learn (get-in state [:senses :look]) (walks/pattern sensed))))
(defn- moment-at "When the agent was at a place last, before it was put somewhere." [walk at] (last (keep-indexed (fn [i [_ w]] (when (= at (:at w)) i)) (butlast walk))))
(defn- told "How likely what some rules tell is, all together." [rules] (reduce + 0.0 (map :weight rules)))
(defn- to-look "What a rule makes of the place." [rule] (some (fn [{:keys [target after]}] (when (= :current-place target) (second (first after)))) (:effects rule)))
(defn- close? [a b] (< (abs (- (double a) (double b))) 1.0e-6))

;; ------------------------------------------------------- what each reading tells

(deftest what-either-reading-tells-of-a-place-is-told
  (doseq [[name {:keys [alike change lead look] :as world}] worlds]
    (testing name
      (let [[state walk here] (put-back name) now (dec (count walk)) belief (filter :place (frames/place-belief state)) by-place (group-by :place belief)
            ref #(frames/place-ref state (moment-at walk %)) shown (fn [at on] (look-of state (look {:at at :on on})))
            ;; by some the agent is there now, but was elsewhere when the signal was given
            given-there (fn [at signal] (into #{} (comp (map :reading) (filter (fn [reading] (some #(= [signal (ref at)] [(:given %) (:from %)]) (frames/steps state reading (range 1 now)))))) (by-place (ref at))))]
        (is (every? #(< 0.2 (reduce + (map :weight (by-place (ref %))))) alike) "it may be at the one or at the other")
        (is (every? #(< 2 (count (given-there % lead))) alike) "more than one reading had it there")
        (let [rules (frames/feature-rules state now)]
          (doseq [at alike :let [mine (filter #(and (get-in % [:guard :at]) (= change (:signal %)) (= (shown at #{}) (first (get-in % [:guard :shows :look]))) (= (shown at #{at}) (to-look %))) rules) readings (into #{} (mapcat (comp keys :readings)) mine)]]
            (is (seq mine) (str "what it does at " at))
            (is (= (given-there at change) readings) "is told by those that have it there, and by no other")
            (is (every? #(= #{(ref at)} (get-in % [:guard :at])) mine))
            (is (every? (fn [[_ {:keys [provenance]}]] (and (seq provenance) (every? #(= [at change] [(:at (second (walk (dec %)))) (first (walk %))]) provenance))) (mapcat :readings mine)) "and by what was seen there")
            (is (< 0.1 (told mine) (reduce + (map :weight (by-place (ref at))))) "it is as likely as that the agent is there, at most")))
        (let [links (filter #(and (= lead (:signal %)) (< 0.01 (:weight %))) (frames/guarded-links state now)) ends (fn [at] (ref (:at ((:leads world) {:at at :on #{}} lead))))]
          (is (= (set (map ends alike)) (set (map :to links))) "it leads here or there. That the first visit was something else is hardly likely")
          (doseq [at alike :let [mine (filter #(= #{(ref at)} (get-in % [:guard :at])) links)]]
            (is (= #{(ends at)} (set (map :to mine))))
            (is (= (given-there at lead) (into #{} (mapcat (comp keys :readings)) mine)))
            (is (every? #(< 0.1 (told %) (reduce + (map :weight (by-place (ref at))))) (vals (group-by (comp :shows :guard) mine))) "whatever the place shows")))))))

(deftest what-comes-next-leaves-one-of-them
  (doseq [[name {:keys [alike change lead leads look] :as world}] worlds]
    (testing name
      (let [[state walk here] (put-back name) now (dec (count walk)) state (lived world state [[change (leads here change)]]) [at other] alike
            rules (filter #(= change (:signal %)) (frames/feature-rules state now)) to (fn [at] (filter #(= (look-of state (look {:at at :on #{at}})) (to-look %)) rules))
            links (filter #(= lead (:signal %)) (frames/guarded-links state now))]
        (is (< 0.5 (told (to at))))
        (is (< (told (to other)) 0.02) "it is known now where that was")
        (is (= #{(frames/place-ref state (moment-at walk (:at (leads {:at at :on #{}} lead))))} (into #{} (comp (filter #(< 0.02 (:weight %))) (map :to)) links)))))))

(deftest an-exception-stays-where-it-is
  ;; by its name each reading knows the one as well as the other
  (doseq [[name {:keys [alike change look]}] worlds]
    (testing name
      (let [[state walk] (put-back name)]
        (doseq [[at other] [alike (reverse alike)] :let [ref (frames/place-ref state (moment-at walk at)) rules (filter #(= change (:signal %)) (frames/feature-rules state ref)) own (filter (comp :at :guard) rules)]]
          (is (seq own))
          (is (every? #(= #{ref} (get-in % [:guard :at])) own))
          (is (every? #(not= (look-of state (look {:at other :on #{other}})) (to-look %)) own) "what only the other one does is not told of it")
          (is (= (into #{} (comp (filter :place) (map :reading)) (frames/place-belief state)) (into #{} (mapcat (comp keys :readings)) own)) "wherever the agent is"))))))

(deftest a-place-is-told-with-the-frame-it-is-in
  ;; where it has been for two steps only is in the frame where it began by one reading, and in one of its own by another
  (doseq [[name {:keys [alike change moves] [from] :alike :as world}] worlds [signal by] moves :let [w {:at from :on #{}} to ((:leads world) w signal)] :when (not= w to)]
    (testing (str name " " signal)
      (let [walk (reduce (fn [walk signal] (conj walk [signal ((:leads world) (second (peek walk)) signal)])) [[nil to]] [(some (fn [[back at]] (when (= w ((:leads world) to back)) back)) moves) change change])
            state (lived world (knowing world) walk) belief (filter :place (frames/place-belief state)) rules (filter #(= change (:signal %)) (frames/feature-rules state 1))]
        (is (= #{[0 1] [1 1]} (into #{} (comp (map :place) (filter #(= 1 (peek %)))) belief)) "the same moment names a place in two frames")
        (is (seq rules))
        (doseq [{:keys [readings]} rules [reading {:keys [place-refs provenance]}] readings]
          (is (seq provenance))
          (is (= (into #{} (map :from) (frames/steps state reading provenance)) place-refs) "it was seen where that reading has it"))
        (is (= #{[0 1] [1 1]} (into #{} (comp (mapcat (comp vals :readings)) (mapcat :place-refs) (filter #(= 1 (peek %)))) rules)) "and the rules tell of both")))))

(deftest what-is-the-agents-own-may-be-read-both-ways
  ;; after two steps nothing tells whether the signal changed the place or the agent
  (doseq [[name {:keys [change alike look leads]}] worlds]
    (testing name
      (let [w {:at (first alike) :on #{}} sensed (fn [w] {:p (walks/pattern [:there (:at w)]) :q (walks/pattern (look w))}) step (fn [state signal w] (:state (frames/observe-transition state {:signal signal :shows (sensed w)} {})))
            state (-> frames/nothing (step nil w) (step change (leads w change))) rules (filter #(= change (:signal %)) (frames/feature-rules state 0)) by (group-by (comp :target first :effects) rules)]
        (is (= #{:agent :current-place} (set (keys by))))
        (doseq [[target rules] by [own] (map peek (mapcat (comp keys :readings) rules))] (is (= (= :agent target) (contains? own :q)) "each by those who take it like that"))
        (is (< (told (by :agent)) (told (by :current-place))) "it was told as something of the place")
        (is (< (told rules) 1.0))))))

;; --------------------------------------------------- and that is what it foretells

(deftest the-rules-of-a-reading-tell-what-it-foretells
  (doseq [[name {:keys [signals] :as world}] worlds]
    (testing name
      (let [[state walk] (put-back name) walks [[state (dec (count walk))] (let [walk (vec (take 41 walk))] [(lived world (knowing world) walk) 40])]]
        (doseq [[state now] walks :let [rules (frames/feature-rules state now) links (frames/guarded-links state now)] {:keys [place reading weight features] :as here} (filter :place (frames/place-belief state)) signal signals
                :let [{:keys [hypotheses]} (frames/generative-step state [(assoc here :weight 1.0)] signal {}) look (key (first (:look features)))
                      in-it (fn [rules] (for [{:keys [readings] :as rule} rules :let [{by-it :weight} (get readings reading)] :when (and by-it (= signal (:signal rule)) (= #{look} (get-in rule [:guard :shows :look])))] (assoc rule :weight (/ by-it weight))))
                      stays (filter #(= place (:place %)) hypotheses)]]
          (doseq [[to told-of] (group-by to-look (in-it rules)) :let [comes (reduce + 0.0 (map #(* (:weight %) (get-in % [:features :look to] 0.0)) stays))]]
            (is (<= (told told-of) (+ comes 1.0e-6)) "no more than what is foretold")
            (is (< (- comes (told told-of)) 0.1) (pr-str [now reading signal look to comes (told told-of)]))) ; the rest is that it comes though this one knows nothing of it
          (doseq [[to told-of] (group-by :to (in-it links)) :let [of (fn [place] (reduce + 0.0 (map :weight (filter #(= place (:place %)) hypotheses)))) comes (of to)]]
            (is (<= (told told-of) (+ comes (of nil) 1.0e-3)) "or it is told that it is open")
            (is (< (- comes (told told-of)) 0.1) (pr-str [now reading signal look to comes (told told-of)]))))))))

(deftest nothing-is-told-twice
  (doseq [[name {:keys [signals] :as world}] worlds]
    (testing name
      (let [[state walk] (put-back name) now (dec (count walk)) weights (into {} (map (juxt :reading :weight)) (frames/place-belief state))]
        (doseq [name [now (moment-at walk (first (:alike world))) 0] :let [rules (concat (frames/feature-rules state name) (frames/guarded-links state name))]]
          (is (= (count rules) (count (set (map :rule-id rules)))) "each is told once")
          (is (every? (fn [{:keys [weight readings]}] (close? weight (reduce + (map :weight (vals readings))))) rules) "with all readings that have it")
          (doseq [[[signal looks] rules] (group-by (juxt :signal (comp :shows :guard)) rules)]
            (is (<= (told rules) 1.000001) (pr-str [signal looks]))
            (doseq [[reading weight] weights] (is (<= (reduce + 0.0 (keep #(get-in % [:readings reading :weight]) rules)) (+ weight 1.0e-6)) "none tells of more than it is likely"))))))))

(deftest that-a-place-is-not-known-is-told
  (doseq [[name world] worlds]
    (testing name
      (let [[state walk] (put-back name)]
        (doseq [asked [frames/feature-rules frames/guarded-links]]
          (is (= [[nil 1.0]] (map (juxt :rule-id #(/ (Math/round (* 1.0e9 (:weight %))) 1.0e9)) (asked state 100000))) "no reading knows it")
          (is (every? :rule-id (asked state 0)) "and here each does"))))))
