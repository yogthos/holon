(ns holon.columns.two-senses
  "Two worlds, rooms and algebra, in which it takes two senses to tell the places apart, and what
  an agent makes of them if a sense tells nothing for a while, or what is not so."
  (:require [holon.columns.frame-api :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]))

;; ---------------------------------------------------------------- two domains

;; Both have nine places, and it takes two senses to tell them apart. One signal changes at some of
;; them what one of the senses tells, and back again.

(def lids
  "Three rows of three places, three of them bare. Two have a lid, that :use opens and shuts."
  (let [moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} ats (set (for [x (range 3) y (range 3)] [x y]))]
    {:from {:at [0 0] :on #{}} :moves moves :use :use :alike #{[1 0] [2 2]} :go (fn [at signal] (let [to (mapv + at (moves signal))] (if (ats to) to at)))
     :senses {:look (fn [{:keys [at on]}] [(if (#{[2 0] [1 1] [0 2]} at) :bare at) (contains? on at)]) :sound (fn [{[x y] :at}] (mod (+ x (* 2 y)) 3))}}))

(def numbers
  "Products of up to two twos and two threes, of which only the rest by 7 and by 4 is told. :turn writes some of them as one over it, and back."
  (let [moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]}]
    {:from {:at 1 :on #{}} :moves moves :use :turn :alike #{2 36}
     :go (fn [n signal] (let [to (case signal :double (* 2 n) :halve (/ n 2) :triple (* 3 n) :third (/ n 3))] (if (and (integer? to) (zero? (mod 36 to))) to n)))
     :senses {:by-seven (fn [{:keys [at on]}] [(mod at 7) (contains? on at)]) :by-four (fn [{:keys [at]}] (mod at 4))}}))

(defn world [{:keys [use alike go moves] :as all}]
  (assoc all :signals (into [use] (sort (keys moves)))
         :leads (fn [{:keys [at on] :as w} signal] (cond (not= use signal) (assoc w :at (go at signal)) (alike at) (assoc w :on ((if (on at) disj conj) on at)) :else w))))

(def worlds {"rooms" (world lids) "algebra" (world numbers)})
(def by-one-sense "The same if one sense tells all of it." (update-vals worlds (fn [{:keys [senses] :as world}] (assoc world :senses {:sight (fn [w] (mapv (fn [[_ what]] (what w)) (sort-by key senses)))}))))
(defn senses-of [{:keys [senses]}] (vec (sort (keys senses))))

(defn sensed
  "What the senses tell of a state of the world, but for those that are `missing`. If that is a map it has what some
  tell instead, {sense what}."
  [{:keys [senses]} w missing]
  (into {} (for [[sense what] senses :when (or (map? missing) (not (contains? missing sense)))] [sense (walks/pattern (if (map? missing) (get missing sense [sense (what w)]) [sense (what w)]))])))

(defn step "What comes of one step, [signal w missing]." [world state [signal w missing] & [budget]]
  (frames/observe-transition state {:signal signal :shows (sensed world w (if (map? missing) missing (set missing)))} (or budget {})))
(defn lived "The state after a walk." [world state walk] (reduce (fn [state now] (:state (step world state now))) state walk))

(defn visit "A walk from where all begin, [[signal w missing] ..]. `missing` tells for some moments which senses are." [world seed steps & [missing]]
  (vec (map-indexed (fn [i [signal w]] [signal w (get missing i)]) (walks/wandered world seed steps))))

(def seeds "Three visits in which the agent comes to all places, and never tries the signal that changes something at one of those where it does." {"rooms" [1 2 4] "algebra" [1 2 11]})
(def known
  "What was lived in these visits, and the state then, of one that knows how signals lead on."
  (memoize (fn [name {:keys [moves] :as world}] (let [walk (vec (mapcat #(visit world % 24) (seeds name)))] [walk (lived world (ruled/known-to (ruled/by-moves moves)) walk)]))))

(defn called "What a place is called by who took all for one frame: by the moments when the agent was there first." [walk at] [0 (first (keep-indexed (fn [i [_ w]] (when (= at (:at w)) i)) walk))])
(defn close? [a b & [by]] (< (abs (- (double a) (double b))) (double (or by 1.0e-6))))
(defn by-place "How likely each place is by some hypotheses, {place p}." [hypotheses] (reduce (fn [m {:keys [place weight]}] (update m place (fnil + 0.0) weight)) {} hypotheses))
(defn at "How likely the agent is at a place." [state place] (get (by-place (frames/place-belief state)) place 0.0))
(defn thought "What is believed after some signals, in thought." [state signals]
  (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (frames/place-belief state) signals))

(defn look-of "The look of what a sense tells, {sense look}." [{:keys [senses]} sensed] (into {} (map (fn [[sense pattern]] [sense (second (looks/learn (senses sense) pattern))])) sensed))
(defn likely
  "How likely it is by some hypotheses that this is sensed, {sense look}, and how much more it may be, if that is something of which nothing is told: [named open]."
  [hypotheses looks]
  (reduce (fn [[named open] {:keys [place weight features]}]
            (let [by (fn [else] (reduce-kv (fn [p sense look] (* p (let [shown (get features sense {})] (get shown look (get shown else 0.0))))) 1.0 looks)) p (by nil)]
              (cond (nil? place) [named (+ open weight)] (pos? p) [(+ named (* weight p)) open] :else [named (+ open (* weight (by :other)))])))
          [0.0 0.0] hypotheses))
(defn exp-of "How likely what came was." [{:keys [log-likelihood]}] (Math/exp (double log-likelihood)))
(defn foretold "How likely a signal is to show a state of the world by all senses." [world state signal w] (first (likely (:hypotheses (frames/generative-step state (frames/place-belief state) signal {})) (look-of state (sensed world w #{})))))

(def dark-at "Both are at some, once for two steps." (fn [world] (let [all (set (senses-of world))] {2 all 5 all 6 all 9 all})))

(def now-and-then "Of the two senses one is missing at some moments, and later the other." (fn [world] (let [[one other] (senses-of world)] {2 #{one} 4 #{other} 5 #{one} 8 #{other} 9 #{other}})))
