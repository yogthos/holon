(ns holon.columns.turned-test
  "What is known already may be met again with its signals leading otherwise: turned,
  or called by other names. How it lies then is found from places that are known in
  both (`topology/align`). Who proposes that is not asked here, it is given. But then
  it is a way to lie as any other: what is known there is foretold, what is met is
  filed there, by the same prices."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-inference :as inference] [holon.columns.frame-memory :as memory]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.walks :as walks]))

(def ^:private places (set (for [x (range 4) y (range 3)] [x y])))
(def ^:private domains
  ;; how signals lead when it is met first, and then what each of them does that is met the second time
  {"a room, turned by a quarter" [{:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} {:a :c :c :b :b :d :d :a}]
   "a room seen in a mirror" [{:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} {:a :b :b :a :c :c :d :d}]
   "powers of x and y, with y for x and 1/x for y" [{:times-x [1 0] :over-x [-1 0] :times-y [0 1] :over-y [0 -1]} {:times-x :times-y :over-x :over-y :times-y :over-x :over-y :times-x}]
   "a room where the signals have other names" [{:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} {:in :a :out :b :up :c :down :d}]})

(defn- world [moves from] {:from from :signals (vec (sort (keys moves))) :leads (fn [at signal] (let [to (mapv + at (moves signal))] (if (places to) to at)))})

(defn- laid
  "The state with one more guess: that all of the visit so far lies in the frame that
  is known, as those places tell that show the same in both. Nil if they do not. It
  has to be said which way round that is, of all that there are."
  [{:keys [guesses] :as state}]
  (let [[id {:keys [table rules]}] (first (filter (fn [[_ {:keys [size]}]] (:met size)) (get-in state [:memory :frames]))) shows (fn [table] (into {} (keep (fn [[at rows]] (when-let [look (@#'place/found rows)] [look at]))) table)) known (shows table)
        guess (first (sort-by #(- (count (:places %)) (count (get-in % [:pieces 0 1]))) (filter #(vector? (:frame %)) guesses))) [new piece] (first (:pieces guess)) own (@#'memory/rules-of state new)
        {:keys [complete? all]} (topology/align {:rules own :table piece} {:rules rules :table table} (into {} (keep (fn [[look at]] (when-let [there (known look)] [at there]))) (shows piece)) 3000)]
    (when complete?
      (let [lie (dissoc (first all) :target :seeds) asked (@#'inference/asking state)]
        [lie id (@#'filing/noted (assoc state :guesses (@#'inference/likeliest (conj guesses (@#'inference/laid asked guess new id lie (Math/log (* 8 (count table))))) 64)))]))))

(defn- went-on "A walk gone on with: [state [[place signal foretold?] ..]] for each step to another place." [state walk]
  (let [[state said] (reduce (fn [[state said was] [signal at]] [(frames/observe state signal (walks/pattern at)) (cond-> said (not= at was) (conj [at signal (= (walks/pattern at) (frames/expected state signal))])) at]) [state [] nil] walk)] [state said]))

(defn- met-again
  "The room is known, and then met again: [state-with-it-laid state-without lie id walk]."
  [moves names]
  (let [then (into {} (map (fn [[signal does]] [signal (moves does)])) names) rulesets (distinct (map ruled/by-moves [moves then]))
        known (walks/lived (apply ruled/known-to rulesets) (walks/wandered (world moves [0 0]) 3 90)) again (walks/wandered (world then [1 1]) 5 60)]
    ;; from when on that is told by what was seen
    (loop [state known [step & more] again]
      (when step (let [state (walks/lived state [step])] (if-let [[lie id with] (laid state)] {:with with :without state :lie lie :id id :walk more} (recur state more)))))))

(deftest what-is-known-is-foretold-however-it-lies
  (doseq [[what [moves names]] domains]
    (testing what
      (let [{:keys [with without lie id walk]} (met-again moves names) [state said] (went-on with walk) [other] (went-on without walk) {:keys [guesses]} state]
        (is (= names (:signals lie)) "what each signal does is told by what was seen")
        (is (= id (:frame (first guesses))) "the agent knows where it is")
        (is (every? peek (rest said)) (str "and where each way leads " (vec said)))
        (is (< (+ 10.0 (:surprise state)) (:surprise other)) "so it is less surprising, with what it takes to say how it lies")))))

(deftest what-was-only-supposed-is-over-once-it-was-seen
  ;; what is known of a frame may be supposed to show something by now. Then the agent is in one that seems new, and that turns out to be the same: what it saw there is no longer supposed
  (doseq [[what [moves names]] domains]
    (testing what
      (let [{:keys [without id]} (met-again moves names) known (for [at (keys (get-in without [:memory :frames id :table]))] [id at]) [lie _ {:keys [guesses]}] (laid (update without :guesses (partial mapv #(assoc % :supposed (zipmap known (repeat [0 0 []]))))))
            {:keys [supposed last]} (first (filter #(= lie (get-in % [:pieces 0 2])) guesses)) seen (set (keys last))]
        (is (< 0 (count (filter seen known)) (count known)))
        (is (= (set (remove seen known)) (set (keys supposed))))))))

(deftest what-is-met-is-filed-there-however-it-lies
  (doseq [[what [moves names]] domains]
    (testing what
      (let [{:keys [with id walk]} (met-again moves names) [state] (went-on with walk) {:keys [memory]} (@#'filing/ended state) met (filter (fn [[_ {:keys [size]}]] (:met size)) (:frames memory)) {:keys [table rules]} (get-in memory [:frames id])]
        (is (= [id] (map key met)) "it is one frame, and no other one is new")
        (is (= (count places) (count table)) "with as many places as there are")
        (is (every? (fn [signal] (or (nil? signal) (topology/names? rules signal))) (for [[_ rows] table [look signal] (keys rows) :when look] signal)) "all signals are called as they are there")
        ;; what it says of each way is so, also of those that were only gone when it lay otherwise
        (is (= 2 (get-in memory [:frames id :size :met])) "both visits are in it")
        (let [ways (:ways (frames/ways state))] (is (= (count (distinct (map (juxt first second) ways))) (count (distinct ways))) "and no signal leads to two places"))))))

(deftest it-goes-on-as-if-it-had-never-been-turned
  ;; the same walk through the same room, once by the signals as they are now, and once by those they stand for
  (doseq [[what [moves names]] (dissoc domains "a room where the signals have other names")]
    (testing what
      (let [{:keys [with walk]} (met-again moves names) [state] (went-on with walk) told (fn [state walk] (map (fn [[a b]] (- (:surprise b) (:surprise a))) (partition 2 1 (reductions (fn [state step] (walks/lived state [step])) state walk))))
            as-known (walks/lived (ruled/known-to (ruled/by-moves moves)) (walks/wandered (world moves [0 0]) 3 90))
            before (- 61 (count walk)) then (into {} (map (fn [[signal does]] [signal (moves does)])) names) again (map (fn [[signal at]] [(get names signal) at]) (walks/wandered (world then [1 1]) 5 60))
            straight (walks/lived as-known (take before again))]
        (is (every? (fn [[a b]] (< (abs (- a b)) 0.1)) (map vector (drop 10 (told with walk)) (drop 10 (told straight (drop before again))))) "once it is sure, each step costs the same")))))

(deftest a-step-tells-what-the-agent-did-and-what-that-is-called-there
  ;; whoever learns from it what to do has to find the same again where it is called otherwise
  (doseq [[what [moves names]] domains]
    (testing what
      (let [{:keys [with walk]} (met-again moves names) [state] (went-on with walk) now (count (:log with)) {:keys [reading]} (apply max-key :weight (frames/place-belief state))
            [before since] (map (fn [moments] (into {} (map (juxt :given :signal)) (frames/steps state reading moments))) [(range 1 91) (range now (count (:log state)))])]
        (is (= (set (keys moves)) (set (keys before)) (set (vals before))) "as it was met first it is known")
        (is (every? (fn [[given signal]] (= given signal)) before))
        (is (= names since) "and then the agent did the same by other names")
        (testing "what no rule names may be called anything there"
          (let [other (fn [state at] (let [state (frames/observe state :other (walks/pattern at)) moment (dec (count (:log state)))] (map (juxt :given :signal) (frames/steps state (:reading (apply max-key :weight (frames/place-belief state))) [moment]))))]
            (is (= [[:other :unknown]] (other state (second (last walk)))))
            (is (= [[:other :other]] (other (walks/lived (ruled/known-to (ruled/by-moves moves)) [[nil [0 0]]]) [0 0])) "unless it lies as it is called")))))))

(deftest it-takes-nothing-that-frames-do-not-have
  (doseq [[what [moves names]] domains]
    (testing what
      (let [{:keys [with walk]} (met-again moves names) all (reductions (fn [state step] (walks/lived state [step])) with (take 25 walk)) over (@#'filing/ended (peek (vec all)))]
        (is (= [] (into [] (comp (mapcat @#'structure-test/strange) (take 3)) all)) "on the way")
        (is (= [] (take 3 (@#'structure-test/strange over))) "and when the visit is over")
        (is (= [] (take 3 (@#'structure-test/of-pieces over))) "all that is filed says what was sensed, no more and no less")))))
