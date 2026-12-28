(ns holon.columns.filing-test
  "What the agent met is filed again after each visit. If that leaves all where it was it costs
  what it did, and what all of it tells of how much holds is learned every time."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-memory :as memory]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.free-energy :as fe]))

(def ^:private worlds
  "Three frames of 16 places, that have a corner of four in common. In one domain they are rooms, in the other what
  divides 216, by how often it can be halved and divided by three. `by` tells some ways for one to lie in another."
  {"rooms" {:moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} :by [[0 0] [3 2]]} "algebra" {:moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]} :by [[0 0] [-1 -2]]}})

(defn- filed
  "What is known once the agent was in these frames, one after the other, and saw all places of each: [level asks].
  A place hardly ever shows something else by chance. How `often` a frame is new was told by something else before."
  [{:keys [moves]} which & [often]]
  (let [known (ruled/by-moves moves) shows (fn [k] (into {} (for [x (range 4) y (range 4)] [[x y] {[nil ::place/first] {(if (and (< x 2) (< y 2)) (+ x (* 2 y)) (+ (* 20 (inc k)) x (* 4 y))) 1}}])))
        [level] (reduce (fn [[level ids] [visit k]] (let [now (@#'memory/put-in level [visit 0] (get ids k :new) nil (shows k) known)] [now (assoc ids k (first (get-in now [:where [visit 0]])))])) [(cond-> (assoc (@#'memory/none) :doubts [1.0 0.0 0.0 0.0]) often (assoc-in [:news :met] often)) {}] (map-indexed vector which))
        state (assoc frames/nothing :rulesets [known] :memory level :before {:memory level :usual {}} :looks {:looks (zipmap (range 100) (range 100))}) cost (@#'memory/in-frame (@#'memory/remembering (assoc state :rules known)) (constantly (Math/log 101.0)))]
    [level {:state state :entry {} :rules (constantly known) :cost (constantly cost) :mine? any?}]))

(defn- by-frames "Which visits were to the same frame." [level] (set (vals (group-by #(first (get-in level [:where [% 0]])) (map first (keys (:where level)))))))

(deftest how-often-a-frame-is-new-is-told-by-all-that-is-filed
  ;; each may be any that was met before, as they have something in common. What was believed before tells nothing, even if all would be less surprising by that
  (doseq [[name world] worlds n (range 1 9) often [nil [0.0 1.0 0.0 0.0]] :let [which (take n [0 1 2 0 1 2 2 1]) [level asks] (filed world which often) now (@#'memory/settled asks level)]]
    (testing (str name " after " n (when often " if something else was believed"))
      (let [told (fe/belief (for [new [0.1 1.0 10.0 100.0]] (reduce + (- (Math/log new)) (for [k (range 1 n) :let [before (count (filter #{(nth which k)} (take k which)))]] (- (Math/log (if (zero? before) new before)) (Math/log (+ k new)))))))]
        (is (= (by-frames level) (by-frames now)) "each is where it was")
        (is (every? #(< (abs (double %)) 1.0e-9) (map - told (get-in now [:news :met]))) (pr-str told (get-in now [:news :met])))))))

(deftest how-it-lies-in-the-frame-that-it-begins-costs-nothing
  ;; that has the places of what begins it, wherever these lie in it, and others may lie there as well
  (doseq [[name {:keys [by] :as world}] worlds :let [[level {:keys [cost]}] (filed world [0 1 2 0 1 2])] [id {:keys [rules table]}] (:frames level)]
    (testing (str name " " id)
      (let [by-then (assoc (reduce @#'memory/taken-out level (filter #(= id (first (get-in level [:where %]))) (keys (:where level)))) :whole level) as-new ((cost nil) by-then :new table nil)
            costs (for [shift (cons nil by)] ((cost nil) by-then id (update-keys table #(topology/off rules % shift)) shift))]
        (is (every? #(< (abs (- (double as-new) (double %))) 1.0e-9) costs) (pr-str as-new costs))
        (is (< (+ 1.0 (double as-new)) ((cost nil) (assoc by-then :with {}) :new table nil)) "it is less surprising as these are known")))))

(deftest what-two-frames-save-as-one-is-what-all-of-it-says
  ;; the same nine places were taken for two frames, that the agent met so many times each. What a place tells one after the other is a little less surprising than at once
  (doseq [[name {:keys [moves]}] worlds [n m] [[1 1] [2 1] [4 1] [2 2] [4 2]] often [nil [0.0 1.0 0.0 0.0]]]
    (testing (str name " " n " and " m " " often)
      (let [known (ruled/by-moves moves) [level {:keys [cost] :as asks}] (filed (worlds name) [0] often) piece (get-in level [:where [0 0] 2]) put (fn [id] (fn [level visit] (@#'memory/put-in level [visit 0] id nil piece known)))
            first-one (reduce (put 0) level (range 1 n)) as-one (reduce (put 0) first-one (range n (+ n m))) as-two (let [begun ((put :new) first-one n)] (reduce (put (first (get-in begun [:where [n 0]]))) begun (range (inc n) (+ n m)))) [other] (get-in as-two [:where [n 0]])
            {:keys [frames news]} as-two saved (- (@#'memory/all-surprise asks as-two) (@#'memory/all-surprise asks as-one)) told (@#'memory/together (cost nil) as-two (:met news) {0 n other m} ((cost nil) (assoc as-two :but other) :new (get-in frames [other :table]) nil) (find frames 0) (find frames other) nil)]
        (is (<= -1.0e-9 (- saved told) (+ 1.0e-9 (* 0.02 (dec m)))) (pr-str told saved))
        (when (and often (pos? saved))
          (is (= 1 (count (:frames (@#'memory/joined asks (assoc-in as-two [:news :stands] [0.0 0.0 0.0 1.0]))))) "so they are one, however often something new stands at a place"))))))

(deftest it-is-learned-as-well-if-nothing-may-be-filed-otherwise
  ;; as others take the visits for something else, and what comes of asking again is not what is said here. The agent goes to and fro in two frames
  (doseq [[name {:keys [moves]}] worlds]
    (testing name
      (let [visit (fn [state k] (walks/lived state (map-indexed (fn [i signal] [signal [:only-in k (even? i)]]) (cons nil (take 5 (cycle (take 2 (sort (keys moves))))))))) after (fn [] (@#'filing/ended (reduce visit (assoc (ruled/known-to (ruled/by-moves moves)) :next-fit 1000000) [0 1 0 1])))
            [as-ever as-was] [(after) (with-redefs [filing/as-said? (constantly false)] (after))]]
        (is (= [2 2] (map (comp count frames/outline) [as-ever as-was])))
        (is (= (get-in as-ever [:memory :news]) (get-in as-was [:memory :news])))))))
