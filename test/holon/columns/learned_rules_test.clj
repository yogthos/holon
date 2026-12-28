(ns holon.columns.learned-rules-test
  "Rules with an order are learned from a walk alone, no rule is given: in a world of places and in one of algebra each.
  One is held if it saves more than it takes to say it, and not if links are cheaper."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.any-topology-test :as any-topology-test]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing]
            [holon.columns.ordered :as ordered]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.rule-proposals-test :as rule-proposals-test]
            [holon.columns.walks :as walks]))

(defn- known-by [pairs] (@#'any-topology-test/of pairs))
(defn- small "A world of a few places, with the rules that hold in it." [what] (@#'any-topology-test/worlds what))

;; ------------------------------------------------------------- how large a world has to be

(defn- copies "So many worlds of a kind. From where the agent begins in one a signal leads to the next." [n {:keys [from signals leads] :as world}]
  (assoc world :from [0 from] :signals (conj (vec signals) :over) :leads (fn [[k at] signal] (cond (not= signal :over) [k (leads at signal)] (= at from) [(mod (inc k) n) at] :else [k at]))))

(def ^:private ring-with-a-gate "Five places. One way back is shut."
  {:from 0 :signals [:on :back] :leads (fn [at signal] (cond (= signal :on) (mod (inc at) 5) (= at 2) at :else (mod (dec at) 5))) :rules (:rules (small "a ring"))})
(def ^:private torus "Five places in each of two directions."
  {:from [0 0] :signals [:a :b :c :d] :leads (fn [at signal] (mapv #(mod (+ %1 %2) 5) at ({:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} signal)))
   :rules [[[:a :b] []] [[:b :a] []] [[:c :d] []] [[:d :c] []] [[:a :c] [:c :a]] [[:a :a :a :a :a] []] [[:c :c :c :c :c] []]]})
(def ^:private powers "Powers of one number up to the ninth, and a signal that makes a one of each. That it does so once more says nothing of any other place, so it takes more to say than it saves."
  {:from 0 :signals [:times-x :over-x :clear] :leads (fn [n signal] (case signal :times-x (min 9 (inc n)) :over-x (max 0 (dec n)) :clear 0))
   :rules [[[:times-x :over-x] []] [[:over-x :times-x] []] [[:times-x :clear] [:clear]] [[:over-x :clear] [:clear]]]})

(def ^:private large-enough
  "Of each kind the smallest world in which each rule saves twice what it takes to say it. That is counted by `needed`, and the engine is not asked."
  {"a ring" (copies 7 (small "a ring")) "a ring with a gate" (copies 7 ring-with-a-gate) "all orders of three letters" (copies 4 (small "all orders of three letters"))
   "powers, and one signal that makes a one of all" powers "closed in two directions" torus})

(defn- needed
  "How many links a walk needs if so much is known: steps that were not tried yet, lead to a place where the agent was, and that the rules do not
  name. A place may have two names, as nobody knows that one to which a signal leads from everywhere is where the agent began. It is given a
  second one each time, or never, whichever takes less."
  [known walk]
  (let [start [0 (topology/origin known)]
        links (fn [second-names?]
                (loop [[[_ at] [signal to] :as walk] walk names {(second (first walk)) #{start}} here start seen #{} n 0]
                  (if (nil? signal) n
                      (let [by (topology/leads known (peek here) signal) there (when (vector? by) [(first here) by]) new? (not (seen [at signal])) seen (conj seen [at signal]) on (rest walk)]
                        (cond (= at to) (recur on names here seen n)
                              (contains? (names to) there) (recur on names there seen n)
                              (names to) (recur on (cond-> names (and there second-names?) (update to conj there)) (or (when second-names? there) (first (names to))) seen (if new? (inc n) n))
                              :else (let [there (or there [(count names) (topology/origin known)])] (recur on (assoc names to #{there}) there seen n)))))))]
    (min (links true) (links false))))

(defn- worth
  "Of each thing that is said by the rules of a world what it takes to say it, and what that saves on a walk: as many links as are needed without it, each to one of all places, [[nats saved] ..]."
  [{:keys [signals rules] :as world} walk]
  (let [known (known-by rules) price #(proposals/price [(topology/says %)] (count signals)) links #(needed % walk)]
    (for [less (proposals/with-less known) :let [nats (- (price known) (price less))] :when (pos? nats)] [nats (* (- (links less) (links known)) (Math/log (count (ordered/places world))))])))

;; ------------------------------------------------------------------- what the engine holds

(defn- learned "A walk that tries all of a world once, and the state after it. It is asked for rules at the end." [world]
  (let [walk (ordered/explored world)] [walk (walks/lived (assoc frames/nothing :next-fit (count walk)) walk)]))
(defn- in-all "What all costs if so much is held." [state held] (double (first (@#'filing/with-rules (assoc state :others []) nil held nil))))
(defn- follow? "Whether all of these are known by the rules of one frame." [held pairs] (boolean (some (fn [known] (every? (fn [[u v]] (true? (topology/equivalent? known u v 3000))) pairs)) held)))

(defn- all-learned
  "That nothing is held that is not so, and that nothing is missing, or `but` what follows if this is added. Each place is one place, but the one where the
  agent began may have a second name."
  [{:keys [from] :as world} & [but]]
  (let [[walk {:keys [held] :as state}] (learned world) found (mapv #(@#'rule-proposals-test/judged world %) held)
        names (reduce (fn [names [moment [_ at]]] (update names at (fnil conj #{}) (frames/place-ref state moment))) {} (map-indexed vector walk))]
    (is (= [] (mapcat first found)))
    (is (= 1 (count held)))
    (when-not but (is (some (comp empty? peek) found) "nothing is missing"))
    (when but (is (empty? (peek (@#'rule-proposals-test/judged world (topology/by-rules nil (concat (topology/rules-of (first held)) but) 3000)))) "all else is there"))
    (is (< (in-all state held) (in-all state [])))
    (is (every? #(= 1 (count %)) (vals (dissoc names from))))
    (is (= (count names) (count (distinct (map first (vals names))))))))

(defn- paid-for "That the rules of a world are learned which is as large as it takes, and nothing that is not so." [what]
  (let [{:keys [rules] :as world} (large-enough what) [walk {:keys [held]}] (learned world)]
    (testing what
      (doseq [[nats saved] (worth world walk)] (is (< (* 2.0 nats) saved) "the world is large enough"))
      (is (follow? held rules))
      (is (= [] (mapcat (comp first #(@#'rule-proposals-test/judged world %)) held))))))

(deftest a-ring-is-learned (paid-for "a ring"))
(deftest a-ring-with-a-gate-is-learned (paid-for "a ring with a gate"))
(deftest orders-of-letters-are-learned (paid-for "all orders of three letters"))
(deftest powers-and-what-clears-them-are-learned (paid-for "powers, and one signal that makes a one of all"))
(deftest what-is-closed-in-two-directions-is-learned (paid-for "closed in two directions") (all-learned (get-in ordered/worlds ["closed in two directions" :algebra])))

(deftest what-does-not-pay-is-not-held
  ;; the rules are true in each of these, but there are so few places that links are cheaper
  (doseq [what ["a ring" "a ring with a gate, that leads through it one way only" "all orders of three letters" "powers, and one signal that makes a one of all" "statements that are rewritten" "closed in two directions"]
          :let [{:keys [rules] :as world} (small what) [walk {:keys [held] :as state}] (learned world)]]
    (testing what
      (is (some (fn [[nats saved]] (< saved nats)) (worth world walk)) "by the count as well")
      (is (not (follow? held rules)))
      (is (= [] (mapcat (comp first #(@#'rule-proposals-test/judged world %)) held)) "what is held is so")
      (is (< (in-all state held) (in-all state [(known-by rules)])))
      (is (<= (in-all state held) (in-all state []))))))

(deftest heading-and-going-ahead-is-learned (doseq [[kind world] (ordered/worlds "heading and ahead")] (testing kind (all-learned world))))
(deftest turning-is-learned (doseq [[kind world] (ordered/worlds "turning")] (testing kind (all-learned world))))
(deftest ways-that-part-are-learned (doseq [[kind world] (ordered/worlds "ways that part")] (testing kind (all-learned world))))
(deftest what-lies-the-other-way-round-is-learned (testing "two floors" (all-learned (get-in ordered/worlds ["rewriting" :places]))))
(deftest what-clears-all-is-learned
  (testing :algebra (all-learned (get-in ordered/worlds ["one that clears all" :algebra])))
  ;; to clear twice is to clear once, but it takes more to say that of :home than it saves: it is so at one place only
  (testing :places (all-learned (get-in ordered/worlds ["one that clears all" :places]) [{:guard :all :left [:home :home] :right [:home]}])))
