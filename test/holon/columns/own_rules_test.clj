(ns holon.columns.own-rules-test
  "Each frame has rules of its own, by what the agent met there, and what changes
  them is only what it meets there. The same is asked of rooms and of algebra."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-inference :as inference] [holon.columns.frame-memory :as memory]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]))

(defn- cells [w h] (set (for [x (range w) y (range h)] [x y])))

;; Frames, each as its places and how the signals lead on there, and by which signal and between which places the agent
;; comes from the first to the second and back
(def ^:private rooms
  ;; in one :a undoes :b, in the other :c does
  {:frames [[(cells 3 3) {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}] [(cells 3 3) {:a [0 1] :c [0 -1] :b [1 0] :d [-1 0]}]]
   :door [:e [1 1] [1 1]] :from [0 [0 0]]})

(def ^:private algebra
  ;; x^m y^n, multiplied or divided by one of both, and what becomes of it once y is known to be 1/x: then times y undoes times x
  {:frames [[(cells 4 4) {:times-x [1 0] :over-x [-1 0] :times-y [0 1] :over-y [0 -1]}] [(set (map vector (range -3 4))) {:times-x [1] :over-x [-1] :times-y [-1] :over-y [1]}]]
   :door [:set-y [0 0] [0]] :from [0 [2 1]]})

(defn- leads "Where a signal leads from a place, [frame place]." [{:keys [frames door]} [id at] signal]
  (let [[places moves] (frames id) [by & doors] door]
    (if (= signal by) (if (= at (nth doors id)) [(- 1 id) (nth doors (- 1 id))] [id at])
        (let [to (mapv + at (moves signal))] [id (if (places to) to at)]))))

(defn- world-of [{:keys [frames door from] :as of}] {:from from :signals (vec (sort (cons (first door) (keys (second (first frames)))))) :leads (partial leads of)})
(def ^:private walked (memoize (fn [of seed steps] (let [walk (walks/wandered (world-of of) seed steps)] [walk (walks/lived frames/nothing walk)]))))

(def ^:private some-walks "In these the agent was not led by each signal from each place, in none of the two frames." [["rooms" rooms 10] ["algebra" algebra 4] ["algebra" algebra 10]])

(deftest what-was-never-tried-is-known-by-the-rules-of-each-frame
  (doseq [[name world seed] some-walks]
    (testing (str name " " seed)
      (let [[walk state] (walked world seed 256) told (reduce (fn [told [[id] _ said]] (update-in told [id said] (fnil inc 0))) {} (walks/never-tried (world-of world) walk state))]
        (println " " name seed told)
        (is (every? #(= [nil nil] ((juxt :wrong :stays) %)) (vals told)))
        (is (= [0 1] (sort (keys told))))
        (is (every? #(< (* 4 (get % :unsure 0)) (get % :right 0)) (vals told)) "nearly all of it")))))

(defn- next-visit "The agent finds itself in one more frame, or in one that it knows: so many places, where the signals lead like this." [id [places moves] seed]
  (walks/wandered {:from [id (first (sort places))] :signals (vec (sort (keys moves))) :leads (fn [[id at] signal] (let [to (mapv + at (moves signal))] [id (if (places to) to at)]))} seed 40))
(defn- takes "How surprising it is." [state walk] (- (:surprise (walks/lived state walk)) (:surprise state)))
(defn- of-frame "The frame that holds the places of one of the first two, as it is filed." [state walk id]
  (let [best (first (:guesses state)) where (:where (@#'filing/kept state best)) at (first (keep-indexed (fn [moment [_ [of]]] (when (= of id) moment)) walk)) [k] ((:way best) at)] (first (where [(:visit state) k]))))

(deftest what-was-learned-in-one-frame-is-tried-in-the-next-and-not-forced-on-it
  (doseq [[name {:keys [frames]} seed :as of] some-walks]
    (testing (str name " " seed)
      (let [[_ state] (walked (second of) seed 256) state (@#'filing/ended state) none (merge (@#'memory/none) (select-keys (:memory state) [:alike :doubts :news]))
            ;; it has sensed as much, and knows no frame. If it knew one it would go on in that beyond what it knows of it, by its rules
            without-any (assoc state :rulesets [ruled/links-only] :memory none :before (assoc (:before state) :memory none)) [[_ one] [_ other]] frames places (cells 4 3) flat? (fn [moves] (= 1 (count (val (first moves)))))
            [a b c d] (sort (keys one)) as-known (if (flat? other) one other) neither {a [1 0] b [0 1] c [-1 0] d [0 -1]} neither (if (some #(= (:shape (ruled/by-moves %)) (:shape (ruled/by-moves neither))) [one other]) {a [1 0] b [0 1] c [0 -1] d [-1 0]} neither)
            [with without] (map #(takes % (next-visit 2 [places as-known] 1)) [state without-any]) [with' without'] (map #(takes % (next-visit 2 [places neither] 1)) [state without-any])]
        (println " " name seed "as known" with without "neither" with' without')
        (is (< (+ 5.0 with) without) "a third frame where the rules of one of them hold is known sooner")
        ;; that it has none of the three takes ln 9 to say, as both that it has met had some, and a little more that it is none of these
        (is (< with' (+ 5.0 without')) "and one where they do not takes hardly more than if none were known")
        (let [{:keys [guesses] :as state} (walks/lived state (next-visit 2 [places neither] 1))]
          (is (= (:shape ruled/links-only) (:shape (@#'memory/rules-of state (:frame (first guesses))))) "its rules are not known yet, and none of others are taken for them"))))))

(deftest what-changes-in-one-frame-changes-no-other
  (doseq [[name {:keys [frames] :as world} seed] some-walks]
    (testing (str name " " seed)
      (let [[walk state] (walked world seed 256) over (@#'filing/ended state) [[places moves]] frames ids (map (partial of-frame state walk) [0 1]) all (fn [state] (get-in state [:memory :frames]))
            ;; there all signals lead the other way now
            against (update-vals moves #(mapv - %)) on (fn [moves] (@#'filing/ended (walks/lived over (next-visit 0 [places moves] 2))))]
        (is (apply distinct? ids))
        (doseq [moves [moves against] :let [now (on moves)]]
          (is (= (get (all over) (second ids)) (get (all now) (second ids))) "not in what is known of it, nor in its rules")
          (is (= (get-in (all over) [(first ids) :rules]) (get-in (all now) [(first ids) :rules])) "and what once held there is not forgotten, that it holds no more is told by another frame"))
        (is (< (get-in (all over) [(first ids) :size :met]) (get-in (all (on moves)) [(first ids) :size :met])) "the agent was there again")
        (is (= (get-in (all over) [(first ids) :table]) (get-in (all (on against)) [(first ids) :table])) "and here it was not, by what it met")))))

(deftest each-frame-has-its-own-rules
  (doseq [[name world seed] some-walks]
    (testing (str name " " seed)
      (let [[walk state] (walked world seed 256) {:keys [guesses] :as state} state best (first guesses)
            places (distinct (map second walk)) ats (map (fn [moment] (@#'inference/was-at state best moment)) (range (count walk))) at-of (zipmap (map second walk) ats)
            of (fn [id] (set (map (comp first at-of) (filter #(= id (first %)) places))))]
        (doseq [id [0 1] :let [[_ moves] (nth (:frames world) id)]]
          (is (= 1 (count (of id))) "it is one frame")
          (is (= (:shape (ruled/by-moves moves)) (:shape (@#'memory/rules-of state (first (of id))))) "by its own rules"))
        (is (= (count places) (count (distinct (vals at-of)))) "no two places are one")))))

(deftest which-rules-are-in-use-is-known-before-a-visit-is-filed
  ;; that is asked each time all was gone through again, and to file a visit takes long
  (doseq [[name {:keys [frames]} seed] some-walks]
    (testing (str name " " seed)
      (let [walk (mapcat #(next-visit % (nth frames %) seed) [0 1 0]) had (fn [state] (set (keys (@#'memory/rules-had (:memory state)))))
            [_ asked] (reduce (fn [[state asked] [n [signal at]]]
                                (let [state (frames/observe state signal (walks/pattern at)) weighed (@#'filing/doubted state)] ; as all is that was gone through again
                                  [state (cond-> asked (zero? (rem n 6)) (conj [(@#'filing/in-use weighed) (had (@#'filing/ended weighed)) (had state)]))]))
                              [(apply ruled/known-to ruled/links-only (map (comp ruled/by-moves second) frames)) []] (map-indexed vector walk))]
        (is (every? (fn [[now filed]] (= now filed)) asked))
        (is (some (fn [[now _ before]] (not= now before)) asked) "some rules were in use for the first time")
        (is (some (fn [[now]] (< 1 (count now))) asked) "and more than one set of them at once")))))

(deftest rules-that-cost-more-than-all-that-was-sensed-are-not-held
  ;; there and back between two places tells so little that any rule is dearer, also before anything was gone through with it
  (doseq [[name [on back] ways] [["rooms" [:c :d] 1] ["algebra" [:times-x :over-x] 2]]]
    (testing name
      (let [walk (take 40 (cons [nil [0 0]] (cycle (concat (repeat ways [on [0 1]]) (repeat ways [back [0 0]]))))) state (walks/lived frames/nothing walk)]
        (is (= 0 (count (:held state))) "nothing is held")
        (is (= (walks/pattern [0 1]) (frames/expected (walks/lived state [[back [0 0]]]) on)) "and it is known where the signal leads")))))
