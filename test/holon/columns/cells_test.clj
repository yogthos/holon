(ns holon.columns.cells-test
  "A place has one name for as long as it is known: it stays when the agent sees at last what it came to in the
  dark, when the rules are found and the places get other coordinates, and when little is left of the log. Two that turn out to be one have the older name."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frames :as frames]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]))

(def ^:private worlds
  "Signals that lead somewhere, whatever there is: steps to the sides, and what is written and taken off again."
  {"rooms" {:rules (ruled/by-moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}) :from [0 0] :leads (fn [at signal] (mapv + at ({:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} signal)))
            :seen (take 24 (cycle [:a :c :b :d])) :on [:c :c] :back [:d :d] :there [2 0]}
   "algebra" {:rules (topology/by-rules nil [{:left [:x :off] :right []} {:left [:y :off] :right []}] 1000) :from [] :leads (fn [at signal] (if (= :off signal) (pop at) (conj at signal)))
              :seen (take 24 (cycle [:x :y :off :off :y :off])) :on [:x :x] :back [:off :off] :there [:x :x]}})

(defn- gone "[state at], each step seen or not." [{:keys [leads]} now signals seen?]
  (reduce (fn [[state at] signal] (let [to (leads at signal)] [(:state (frames/observe-transition state {:signal signal :shows (if seen? {:look (walks/pattern to)} {})} {})) to])) now signals))

(defn- begun [{:keys [rules from on back seen] :as world}]
  (gone world [(frames/observe (assoc (ruled/known-to rules) :usual (zipmap (distinct (concat on back)) (repeat {:step 100 :same 1}))) nil (walks/pattern from)) from] seen true))

(defn- here "What the place is called where the agent is most likely." [state] (:place (apply max-key :weight (frames/place-belief state))))

(deftest what-it-came-to-in-the-dark-keeps-its-name
  (doseq [[name {:keys [on back there] :as world}] worlds]
    (testing name
      (let [now (begun world) dark (gone world now on false) called (here (first dark)) back-again (gone world (gone world dark back true) on true) state (first back-again)]
        (is (= there (peek dark) (peek back-again)))
        (is (int? (peek called)) "it is a name of its own, and not a way there")
        (is (= called (here state) (frames/place-ref state called)) "it is seen now")
        (is (= (topology/cell->sdr called) (topology/cell->sdr (here state))) "so what was learned by its code holds on")
        (is (= called (frames/place-ref (frames/observe state nil (walks/pattern there)) called)) "the visit is over")
        (is (= called (here (first (gone world [(edn/read-string (pr-str (first dark))) there] [] true)))) "and it was stored in between")))))

(deftest what-was-seen-is-called-so-however-it-came-there
  ;; in the dark a place is known by the way there. Once the agent sees it the way is not needed any more, whatever is found out later of where the signals lead
  (doseq [[name {:keys [on back] :as world}] worlds]
    (testing name
      (let [now (begun world) dark (gone world now on false) id (peek (here (first dark))) [seen] (gone world (gone world dark back true) on true)
            place (fn [state] (let [state (@#'frames/asking state) {:keys [frame at] :as guess} (first (:guesses state))
                                    stays (topology/by-rules nil [{:left (vec (take 1 on)) :right []}] 1000)
                                    otherwise (if (vector? frame) (update state :rulesets (partial mapv (constantly stays))) (assoc-in state [:memory :frames frame :rules] stays))]
                                [(= [frame at] (@#'frames/place-of state guess id)) (= [frame at] (@#'frames/place-of otherwise guess id))]))]
        (is (= [true false] (place (first dark))) "by the way, and that led elsewhere if the signal did nothing")
        (is (= [true true] (place seen)))))))

(deftest each-guess-tells-for-itself-what-a-name-means
  ;; what a name is tied to is a moment, and no place. So nothing is decided by it: a guess that has the agent elsewhere then goes on, and has the name mean that
  (doseq [[name {:keys [on back] :as world}] worlds]
    (testing name
      (let [now (begun world) [dark] (gone world now on false) id (peek (here dark)) [seen] (gone world (gone world (gone world now on false) back true) on true)
            {:keys [guesses log] :as asked} (@#'frames/asking seen) moment (dec (count log)) then (fn [guess] (@#'frames/at-moment asked guess moment)) by-way (assoc asked :cells (:cells dark))
            {there true elsewhere false} (group-by #(= (then %) (@#'frames/place-of by-way % id)) (filter then guesses)) [one other] (map first [there elsewhere])
            found? (fn [p q] (= [moment []] (get-in (@#'frames/found-again (:cells dark) [[by-way one (then one) p] [by-way other (then other) q]] moment) [:ways id])))]
        (is (and one other) "they do not agree")
        (is (= [true false] [(found? 0.51 0.49) (found? 0.49 0.51)]) "it is tied to that by what is more likely than not")
        (is (every? #(= (then %) (@#'frames/place-of asked % id)) (filter then guesses)))
        (is (= (count guesses) (count (:guesses (edn/read-string (pr-str seen))))) "all guesses are still there")
        (doseq [state [seen (edn/read-string (pr-str seen))] :let [turned (update state :guesses (fn [guesses] (vec (sort-by :cost (map #(assoc % :cost (if (= (select-keys % [:frame :at :way]) (select-keys other [:frame :at :way])) 0.0 (+ 30.0 (:cost %)))) guesses)))))]]
          (is (= [0 id] (here state)))
          (is (= (here turned) (frames/place-ref turned [0 id])) "whichever of them turns out to be right, by this name one finds where it was then. If that was known before it has the older name")
          (is (not= (then one) (then other))))))))

(deftest a-way-there-is-no-name
  ;; where the agent never was may be asked for, by the way there. That has no code, and once the agent comes there it is told by it
  (doseq [[name {:keys [on] :as world}] worlds]
    (testing name
      (let [[state :as now] (begun world) ways (reductions conj [] on) foretold (:place (apply max-key :weight (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (frames/place-belief state) on)))]
        (is (vector? (peek foretold))) (is (thrown? Exception (topology/cell->sdr foretold)))
        (doseq [seen? [true false] :let [[there] (gone world now on seen?)]]
          (is (= (here there) (frames/place-ref there foretold))) (is (seq (topology/cell->sdr (here there)))))
        (is (= 3 (count ways)))))))

(deftest a-name-does-not-need-the-log
  (doseq [[name {:keys [on back from] :as world}] worlds]
    (testing name
      (let [[state] (gone world (gone world (gone world (begun world) on false) back true) on true) over (frames/observe state nil (walks/pattern from))
            {:keys [cell->key merged]} (frames/cells over) needed (into (set (keys cell->key)) (map first) (vals (get-in over [:cells :ways]))) less (update over :moments (partial into [] (map-indexed (fn [moment at] (when (needed moment) at)))))
            names (keys cell->key) ref (fn [state id] (frames/place-ref state [0 id]))]
        (is (< (count (filter some? (:moments less))) (* 0.7 (count (filter some? (:moments over))))) "some of it can go")
        (is (= (map (partial ref over) names) (map (partial ref less) names)))
        (is (= (frames/cells over) (frames/cells less))) (is (= {} (into {} (filter (fn [[id to]] (= id to))) merged)))))))

(def ^:private unknown
  "Worlds of which nothing is known at first, some places of which look the same."
  {"rooms" {:from [0 0] :signals [:a :b :c :d] :leads (fn [at signal] (let [to (mapv + at ({:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} signal))] (if (every? #{0 1 2} to) to at))) :look (fn [[x y :as at]] (if (= 2 x) [:bare (mod y 2)] at))}
   "algebra" {:from 1 :signals [:next :before :twice] :leads (fn [n signal] (mod (case signal :next (inc n) :before (dec n) :twice (* 2 n)) 9)) :look (fn [n] (mod (* n n) 7))}})

(deftest two-that-are-one-have-the-older-name
  ;; no grid is known at first, so where a signal leads is new until it is seen. Whatever was called something then is found by the older name later on, and no two places by one
  (doseq [[name {:keys [look] :as world}] unknown]
    (testing name
      (let [walk (walks/wandered world 1 200) states (vec (rest (reductions (fn [state [signal at]] (frames/observe state signal (walks/pattern (look at)))) frames/nothing walk))) state (peek states) at (mapv peek walk)
            {:keys [cell->key key->cell merged]} (frames/cells state)]
        (is (some (fn [then] (some (fn [[id key]] (and (cell->key id) (not= key (cell->key id)))) (:cell->key (frames/cells (nth states then))))) (range 20 200 20)) "coordinates changed, and the numbers did not")
        (is (seq merged) "some were two") (is (every? (fn [[id to]] (= (cell->key id) (cell->key to))) merged))
        (is (= key->cell (into {} (for [[id key] cell->key :when (not (merged id))] [key id]))) "there and back")
        (is (= (count (distinct at)) (count key->cell)))
        (doseq [then (range 160 200 13) :let [old (nth states then)] moment (range (inc (long then))) :let [name (frames/place-ref old moment)] :when name]
          (is (= (at moment) (at (peek (frames/place-ref state name)))) [then moment]))
        (is (< (count (get-in (frames/observe state nil (walks/pattern (look (first at)))) [:cells :ids])) 60) "not each moment is a name")))))
