(ns holon.columns.covered-test
  "Senses that tell nothing for a while. That is not that there is nothing: of what is missing
  nothing is known, and nothing is learned. If all are the agent goes on in the dark."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frames :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.walks :as walks]))

;; ---------------------------------------------------------------- two domains

;; Both have nine places, and it takes two senses to tell them apart. One signal changes at some of
;; them what one of the senses tells, and back again.

(def ^:private lids
  "Three rows of three places, three of them bare. Two have a lid, that :use opens and shuts."
  (let [moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} ats (set (for [x (range 3) y (range 3)] [x y]))]
    {:from {:at [0 0] :on #{}} :moves moves :use :use :alike #{[1 0] [2 2]} :go (fn [at signal] (let [to (mapv + at (moves signal))] (if (ats to) to at)))
     :senses {:look (fn [{:keys [at on]}] [(if (#{[2 0] [1 1] [0 2]} at) :bare at) (contains? on at)]) :sound (fn [{[x y] :at}] (mod (+ x (* 2 y)) 3))}}))

(def ^:private numbers
  "Products of up to two twos and two threes, of which only the rest by 7 and by 4 is told. :turn writes some of them as one over it, and back."
  (let [moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]}]
    {:from {:at 1 :on #{}} :moves moves :use :turn :alike #{2 36}
     :go (fn [n signal] (let [to (case signal :double (* 2 n) :halve (/ n 2) :triple (* 3 n) :third (/ n 3))] (if (and (integer? to) (zero? (mod 36 to))) to n)))
     :senses {:by-seven (fn [{:keys [at on]}] [(mod at 7) (contains? on at)]) :by-four (fn [{:keys [at]}] (mod at 4))}}))

(defn- world [{:keys [use alike go moves] :as all}]
  (assoc all :signals (into [use] (sort (keys moves)))
         :leads (fn [{:keys [at on] :as w} signal] (cond (not= use signal) (assoc w :at (go at signal)) (alike at) (assoc w :on ((if (on at) disj conj) on at)) :else w))))

(def ^:private worlds {"rooms" (world lids) "algebra" (world numbers)})
(defn- senses-of [{:keys [senses]}] (vec (sort (keys senses))))

(defn- sensed "What the senses tell of a state of the world, but for those that are `missing`." [{:keys [senses]} w missing]
  (into {} (for [[sense what] senses :when (not (contains? missing sense))] [sense (walks/pattern [sense (what w)])])))

(defn- step "What comes of one step, [signal w missing]." [world state [signal w missing] & [budget]]
  (frames/observe-transition state {:signal signal :shows (sensed world w (set missing))} (or budget {})))
(defn- lived "The state after a walk." [world state walk] (reduce (fn [state now] (:state (step world state now))) state walk))

(defn- visit "A walk from where all begin, [[signal w missing] ..]. `missing` tells for some moments which senses are." [world seed steps & [missing]]
  (vec (map-indexed (fn [i [signal w]] [signal w (get missing i)]) (walks/wandered world seed steps))))

(def ^:private seeds "Three visits in which the agent comes to all places, and never tries the signal that changes something at one of those where it does." {"rooms" [1 2 4] "algebra" [1 2 11]})
(def ^:private known
  "What was lived in these visits, and the state then, of one that knows how signals lead on."
  (memoize (fn [name] (let [{:keys [moves] :as world} (worlds name) walk (vec (mapcat #(visit world % 24) (seeds name)))] [walk (lived world (ruled/known-to (ruled/by-moves moves)) walk)]))))

(defn- called "What a place is called by who took all for one frame: by the moments when the agent was there first." [walk at] [0 (first (keep-indexed (fn [i [_ w]] (when (= at (:at w)) i)) walk))])
(defn- close? [a b & [by]] (< (abs (- (double a) (double b))) (double (or by 1.0e-6))))
(defn- by-place "How likely each place is by some hypotheses, {place p}." [hypotheses] (reduce (fn [m {:keys [place weight]}] (update m place (fnil + 0.0) weight)) {} hypotheses))
(defn- at "How likely the agent is at a place." [state place] (get (by-place (frames/place-belief state)) place 0.0))
(defn- thought "What is believed after some signals, in thought." [state signals]
  (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (frames/place-belief state) signals))

(defn- look-of "The look of what a sense tells, {sense look}." [{:keys [senses]} sensed] (into {} (map (fn [[sense pattern]] [sense (second (looks/learn (senses sense) pattern))])) sensed))
(defn- likely
  "How likely it is by some hypotheses that this is sensed, {sense look}, and how much more it may be, if that is something of which nothing is told: [named open]."
  [hypotheses looks]
  (reduce (fn [[named open] {:keys [place weight features]}]
            (let [by (fn [else] (reduce-kv (fn [p sense look] (* p (let [shown (get features sense {})] (get shown look (get shown else 0.0))))) 1.0 looks)) p (by nil)]
              (cond (nil? place) [named (+ open weight)] (pos? p) [(+ named (* weight p)) open] :else [named (+ open (* weight (by :other)))])))
          [0.0 0.0] hypotheses))
(defn- foretold "How likely a signal is to show a state of the world by all senses." [world state signal w] (first (likely (:hypotheses (frames/generative-step state (frames/place-belief state) signal {})) (look-of state (sensed world w #{})))))

(def ^:private dark-at "Both are at some, once for two steps." (fn [world] (let [all (set (senses-of world))] {2 all 5 all 6 all 9 all})))

;; ----------------------------------------------------------- none tells anything

(deftest in-the-dark-the-agent-is-where-it-would-be-in-thought
  ;; thought leaves something open that it can not tell where to, `open`. In the dark that is told
  (doseq [[name {:keys [leads signals] :as world}] worlds seed [5 6] steps [1 2 3]]
    (testing (str name " " seed " " steps)
      (let [[walk state] (known name) all (set (senses-of world)) [before after] (split-at 4 (visit world seed 12)) begun (lived world state before) dark (map #(assoc % 2 all) (take steps after)) given (mapv first dark)
            in-the-dark (lived world begun dark) belief (frames/place-belief in-the-dark) [believed foretold'] (map by-place [belief (thought begun given)]) open (get foretold' nil 0.0) as-thought? (fn [p by] (<= (- by 0.02) p (+ by open 0.02)))]
        (doseq [[place p] foretold' :when place] (is (as-thought? (get believed place 0.0) p) (pr-str place)))
        (is (< (get believed nil 0.0) (+ open 0.01)))
        (is (close? 1.0 (reduce + (vals believed))))
        (is (every? (fn [{:keys [features reading]}] (and (= (reduce disj all (frames/own-senses in-the-dark reading)) (set (keys features))) (every? #(close? 1.0 (reduce + (vals %)) 1.0e-3) (vals features)))) (filter :place belief)) "what the place would show is foretold")
        (doseq [signal signals :let [w (leads (second (last dark)) signal) looks (look-of state (sensed world w #{})) [by left] (likely (thought begun (conj given signal)) looks) as-thought? (fn [p] (<= (- by 0.02) p (+ by left 0.02)))]]
          (is (as-thought? (first (likely (:hypotheses (frames/generative-step in-the-dark belief signal {})) looks))) (str "and what comes next of " signal))
          (is (as-thought? (Math/exp (double (:log-likelihood (step world in-the-dark [signal w]))))) (str "which is as surprising as that is unlikely, " signal)))
        (let [[now] (drop steps after) at-now (called walk (:at (second now)))] (is (< (- (at (lived world begun (concat (take steps after) [now])) at-now) 0.05) (at (lived world in-the-dark [now]) at-now)) "once it sees again it knows where"))))))

(deftest nothing-that-is-sensed-surprises-nobody
  (doseq [[name world] worlds seed [5 6]]
    (testing (str name " " seed)
      (let [[_ state] (known name) all (set (senses-of world))]
        (reduce (fn [state now] (is (close? 0.0 (:log-likelihood (step world state (assoc now 2 all))) 1.0e-3) (pr-str (first now))) (:state (step world state now))) state (visit world seed 8))))))

(deftest what-was-done-in-the-dark-is-not-known
  ;; there the agent uses what it never used at that place, and sees what came of that later. It does know what is there now
  (doseq [[name {:keys [use alike leads go from moves] :as world}] worlds]
    (testing name
      (let [[walk state] (known name) all (set (senses-of world)) used (into #{} (keep (fn [[[_ {:keys [at]}] [signal]]] (when (= use signal) at))) (partition 2 1 walk)) never (first (remove used alike)) [there near] (some (fn [signal] (some (fn [at] (when (= never (go at signal)) (when (not= at never) [signal at]))) (map (comp :at second) walk))) (keys moves))
            begins (assoc from :at near) w (leads begins there) open (leads w use) opens? (fn [state] (foretold world (lived world state [[nil w]]) use open)) seen (lived world state [[nil begins] [there w all] [use open]])]
        (is (some? never) "there is one")
        (is (< (opens? state) 0.5))
        (is (close? (opens? state) (opens? seen) 0.05) "nobody saw what it was like before")
        (is (< (+ 0.1 (opens? state)) (opens? (lived world state [[nil begins] [there w] [use open]]))) "else it would be known")
        (is (< (- (at (lived world state [[nil begins] [there w all]]) (called walk never)) 0.05) (at seen (called walk never))) "nor is it less sure where it is")
        (is (< 0.9 (first (likely (frames/place-belief seen) (look-of seen (sensed world open #{}))))))))))

(deftest what-a-signal-brings-in-the-dark-is-learned-where-it-was-given
  ;; if that place was seen
  (doseq [[name {:keys [leads signals from] :as world}] worlds]
    (testing name
      (let [[_ state] (known name) all (set (senses-of world)) signal (second signals) given (fn [missing] (:state (frames/observe-transition (lived world state [[nil from]]) {:signal signal :shows (sensed world (leads from signal) missing) :outcome {:food true}} {})))
            brings (fn [state] (reduce + (map (fn [{:keys [weight outcome-dist]}] (* weight (get-in outcome-dist [:food true] 0.0))) (:hypotheses (let [state (lived world state [[nil from]])] (frames/generative-step state (frames/place-belief state) signal {}))))))]
        (is (< 0.5 (brings (given #{}))))
        (is (close? (brings (given #{})) (brings (given all)) 0.02))))))

(deftest a-visit-may-begin-in-the-dark
  ;; nothing is known until something is seen, and that is then as if the agent had begun there
  (doseq [[name {:keys [leads signals from] :as world}] worlds]
    (testing name
      (let [[walk state] (known name) all (set (senses-of world)) [_ one other] signals w (leads from one) to (leads w other) dark (lived world state [[nil from all]]) later (lived world dark [[one w all]]) [seen begun] [(lived world later [[other to]]) (lived world state [[nil to]])]]
        (doseq [state [dark later]]
          (is (= [[nil 1.0]] (map (juxt :place :weight) (frames/place-belief state))))
          (is (= [] (take 3 (@#'structure-test/strange state)))))
        (is (close? (at begun (called walk (:at to))) (at seen (called walk (:at to))) 0.01))
        (is (= (frames/outline begun) (frames/outline seen)))
        (is (close? (:log-likelihood (step world later [other to])) (:log-likelihood (step world state [nil to])) 0.01) "no signal is known to have led there")))))

(deftest who-sees-nothing-until-the-end-learned-nothing-new
  ;; the visit ends in the dark, and the next one is as if that had been left out
  (doseq [[name world] worlds]
    (testing name
      (let [[_ state] (known name) all (set (senses-of world)) [seen dark] (split-at 6 (visit world 5 9)) after (visit world 9 6) then (fn [state] (map :log-likelihood (rest (reductions (fn [{:keys [state]} now] (step world state now)) {:state state} after))))
            [a b] (map then [(lived world state (concat seen (map #(assoc % 2 all) dark))) (lived world state seen)])]
        (is (every? true? (map #(close? %1 %2 0.02) a b)) (pr-str (map vector a b)))))))

(deftest a-state-that-was-written-down-goes-on-the-same-in-the-dark
  (doseq [[name world] worlds]
    (testing name
      (let [[_ state] (known name) [begun more] (split-at 6 (visit world 5 12 (dark-at world))) state (lived world state begun) copy (binding [*read-eval* false] (read-string (pr-str state)))]
        (is (= (lived world state more) (lived world copy more)))))))

(defn- to-and-fro "A signal that leads away from a place, and one that leads back." [{:keys [go moves]} at]
  (first (for [away (sort (keys moves)) :let [to (go at away)] :when (not= to at) back (sort (keys moves)) :when (= at (go to back))] [away back])))

(deftest what-was-done-in-the-dark-counts-when-it-comes-back
  ;; the agent uses something that nobody sees, goes, and comes back in the dark. What is there is believed as it was foretold
  (doseq [[name {:keys [use alike leads from] :as world}] worlds]
    (testing name
      (let [[walk state] (known name) all (set (senses-of world)) used (into #{} (keep (fn [[[_ {:keys [at]}] [signal]]] (when (= use signal) at))) (partition 2 1 walk)) spot (first (filter used alike))
            [away back] (to-and-fro world spot) w (assoc from :at spot) open (leads w use) gone (leads open away) looks (look-of state (sensed world open #{})) how-likely (fn [hypotheses] (first (likely hypotheses looks)))
            begun (lived world state [[nil w] [use open all] [away gone]]) foretold' (how-likely (:hypotheses (frames/generative-step begun (frames/place-belief begun) back {})))]
        (is (< 0.4 foretold'))
        (is (close? foretold' (how-likely (frames/place-belief (lived world begun [[back open all]]))) 0.005))))))

(deftest where-it-only-passed-in-the-dark-nothing-is-said-to-have-changed
  (doseq [[name {:keys [leads signals from] :as world}] worlds :let [[away back] (to-and-fro world (:at from))]]
    (testing name
      (let [[walk state] (known name) now (lived world state [[nil from] [away (leads from away) (set (senses-of world))] [back from]]) [{:keys [place weight overlay]}] (frames/place-belief now)]
        (is (= (called walk (:at from)) place))
        (is (< 0.7 weight))
        (is (= {} overlay))))))

(deftest what-has-no-name-is-not-told-of
  ;; it may have been led into something new in the dark, and out again. Nobody can say what place that was
  (doseq [[name {:keys [alike use leads from] :as world}] worlds spot alike]
    (testing (str name " " spot)
      (let [[_ state] (known name) [away back] (to-and-fro world spot) w (assoc from :at spot) open (leads w use) now (lived world state [[nil w] [use open (set (senses-of world))] [away (leads open away)]]) belief (frames/place-belief now)]
        (is (every? #(every? some? %) (mapcat (fn [{:keys [place overlay]}] (concat (when place [place]) (keys (:places overlay)) (:unseen overlay))) belief)))
        (is (seq (:hypotheses (frames/generative-step now belief back {}))) "and so it can be asked what comes next")))))

;; ------------------------------------------------ two frames, one signal between them

(def ^:private lines
  "Two rows of four places each, and one signal leads from the third of the one to the second of the other. In algebra these are powers of two and of three."
  (let [go (fn [{:keys [on back over line]} [w x :as at] signal]
             (cond (= on signal) (if (< x 3) [w (inc x)] at) (= back signal) (if (pos? x) [w (dec x)] at) (and (= over signal) (= 2 x)) [(first (remove #{w} line)) 1] :else at))]
    (into {} (map (fn [[name world]] [name (assoc world :go (partial go world))]))
          {"rooms" {:from [:inner 0] :line [:inner :outer] :over :through :on :right :back :left :say identity}
           "algebra" {:from [2 0] :line [2 3] :over :other-base :on :multiply :back :divide :say (fn [[base power :as at]] (if (= [3 0] at) :one (reduce * (repeat power base))))}})))
(defn- told "[state nats] after each [signal place] of a walk, no place if nobody sees it." [{:keys [say]} state walk]
  (reduce (fn [[state sum] [signal at]] (let [{:keys [state log-likelihood]} (frames/observe-transition state {:signal signal :shows (if at {:look (walks/pattern [:is (say at)])} {})} {})] [state (- sum (double log-likelihood))])) [state 0.0] walk))
(defn- along [{:keys [go from]} signals] (map vector (cons nil signals) (reductions go from signals)))
(defn- one-way [{:keys [on back]}] (ruled/known-to (ruled/by-moves {on [1] back [-1]})))

(deftest what-may-come-after-the-dark-adds-up-to-one
  ;; hardly anything is known yet. Whatever a place turns out to show that nobody saw, it may have been that all along. What is missing to one is what
  ;; was too unlikely to be asked for, and that is as much if all is seen
  (doseq [[name {:keys [on back over] :as world}] lines dark [nil over on back] signal [on back over]]
    (testing (str name ", " signal " after " (or dark "all was seen"))
      (let [begun (along world [on]) [state] (told world (assoc (one-way world) :most 1000) (cond-> begun dark (concat [[dark nil]]))) p (fn [at] (Math/exp (- (second (told world state [[signal at]])))))]
        (is (<= 0.975 (reduce + (map p (conj (mapv second begun) [:elsewhere 1]))) 1.000001))))))

(deftest what-it-only-came-to-in-the-dark-is-not-known
  ;; that the way leads there is told, and how often it is something new, only by who saw it
  (doseq [[name {:keys [on back over] :as world}] lines]
    (testing name
      (let [[state] (told world (one-way world) (apply concat (repeat 3 (along world [on on over on on back back back on on over on back])))) visit (along world [on on]) known-of (fn [walk] (let [{:keys [memory]} (@#'frames/ended (first (told world state walk)))] [(:size memory) (update-vals (:frames memory) :size) (set (keys (:where memory)))]))]
        (is (= [3 4] (frames/outline state)))
        (is (= (known-of visit) (known-of (concat visit [[over nil]])) (known-of (concat visit [[over nil] [on nil]]))))))))

(deftest a-place-in-the-dark-is-called-as-in-thought
  ;; the signals only lead one way, and the agent was never where they lead from here, nor does a way lead there from where all began
  (doseq [[name {:keys [begin before moves go]}] {"rooms" {:begin [5 0] :before [4 0] :moves {:on [1 0] :up [0 1]} :go (fn [at signal] (mapv + at ({:on [1 0] :up [0 1]} signal)))}
                                                  "algebra" {:begin 24 :before 12 :moves {:double [1 0] :triple [0 1]} :go (fn [n signal] (* n ({:double 2 :triple 3} signal)))}}]
    (testing name
      (let [[one other] (sort (keys moves)) tell (fn [state [signal at]] (:state (frames/observe-transition state {:signal signal :shows (if at {:look (walks/pattern at)} {})} {}))) way (fn [from] (map vector [nil one one other] (reductions go from [one one other])))
            state (reduce tell (ruled/known-to (ruled/by-moves moves)) (concat (way begin) (way before) [[nil before]])) names (fn [hypotheses] (into #{} (comp (filter #(< 0.1 (:weight %))) (keep :place)) hypotheses))]
        (is (= (names (frames/place-belief (tell state [other nil]))) (names (:hypotheses (frames/generative-step state (frames/place-belief state) other {})))))
        (is (contains? (names (frames/place-belief (tell state [other nil]))) [0 [4 [other]]]))))))
