(ns holon.columns.structure-test
  "What the core may hold, by the world model of #166: reference frames, where
  signals lead from one to another, the grid of a frame, what is at its places,
  and the agent, a pointer to one of them. If it holds anything else that is
  wrong, whatever it is called and whichever test it passes."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frames :as frames]
            [holon.rng :as rng]))

(defn- words-in "All words in the names of a form, but not what it says in strings." [form]
  (into #{} (comp (filter #(or (symbol? %) (keyword? %))) (mapcat #(re-seq #"[a-z]+" (name %)))) (tree-seq coll? seq form)))

(deftest the-core-has-no-word-for-what-a-frame-is-of
  (doseq [file ["frames" "relations"]]
    (is (= [] (sort (filter #(re-matches #"(room|space|thing|object|door|stair|wall|floor|call|function|statement|power)s?" %) (words-in (read-string (str "[" (slurp (str "src/holon/columns/" file ".clj")) "\n]")))))) file)))

;; --------------------------------------------------------------- two domains

(def ^:private walk {:a [0.0 1.0] :b [0.0 -1.0] :c [1.0 0.0] :d [-1.0 0.0]})

(def ^:private house
  ;; two rooms with stairs from [1 1] to [0 2], and a lamp at [0 1] of the first that :e turns on and off
  (let [rooms [(set (for [x (range 3) y (range 2)] [x y])) (set (for [x (range 2) y (range 3)] [x y]))]]
    {:from {:in 0 :at [0 0] :on 0} :signals [:a :b :c :d :e] :grid walk
     :see (fn [{:keys [in at on]}] (if (= [0 [0 1]] [in at]) [:lamp on] [in at]))
     :go (fn [{:keys [in at] :as w} signal]
           (if (= :e signal)
             (case [in at] [0 [0 1]] (update w :on #(- 1 %)) [0 [1 1]] (assoc w :in 1 :at [0 2]) [1 [0 2]] (assoc w :in 0 :at [1 1]) w)
             (let [to (mapv (comp long +) at (walk signal))] (if ((rooms in) to) (assoc w :at to) w))))}))

(def ^:private powers
  ;; x^m y^n, multiplied or divided by one of both
  {:from [0 0] :signals [:times-x :over-x :times-y :over-y] :grid {:times-x [1.0 0.0] :over-x [-1.0 0.0] :times-y [0.0 1.0] :over-y [0.0 -1.0]}
   :see identity
   :go (fn [[m n :as at] signal] (let [[m n :as to] (case signal :times-x [(inc m) n] :over-x [(dec m) n] :times-y [m (inc n)] :over-y [m (dec n)])] (if (and (<= 0 m 2) (<= 0 n 2)) to at)))})

(defn- walked
  "The states along so many random signals from `state`, one for each."
  [{:keys [from signals see go]} state r steps]
  (let [pattern (memoize (fn [seen] (vec (sort (rng/sample-indices (rng/make-rng (hash seen)) 150 10)))))]
    (loop [n 0 w from states [(frames/observe state nil (pattern (see from)))]]
      (if (= n steps) states
          (let [signal (nth signals (rng/next-int! r (count signals))) w (go w signal)]
            (recur (inc n) w (conj states (frames/observe (peek states) signal (pattern (see w))))))))))

;; ------------------------------------------------------------ what is allowed

(defn- strange
  "All that a state holds and that is not allowed, [what, that]."
  [{:keys [world before moves guesses best here] :as state}]
  (let [axes (count (some-> (first moves) val)) place? (fn [at] (and (vector? at) (= axes (count at)) (every? number? at)))
        piece? (fn [key] (and (vector? key) (= 2 (count key)) (every? int? key)))
        by-now (fn [frames] (into (set (keys (:rows best))) (for [[id {:keys [table]}] frames at (keys table)] [id at]))) ; places of frames that are filed, and those of this visit
        leads? (fn [out] (or (int? out) (= :step out) (and (vector? out) (= 3 (count out)) (= :to (first out)) (piece? (second out)) (place? (peek out)))))
        row? (fn [out?] (fn [[[look signal :as row] outs]] (and (= 2 (count row)) (or (int? look) (= [nil :first] row)) (seq outs) (every? (fn [[out n]] (and (out? out) (pos-int? n))) outs))))
        frame? (fn [frame] (and (map? frame) (= #{:table :size :looks} (set (keys frame)))))]
    (concat
     (for [key (keys state) :when (not (#{:world :moves :rules ; frames with their links, the grid, and the rules it follows from
                                          :guesses :best :here :before :usual ; where the agent is, as far as that is known
                                          :looks :log :visit :steps :again :next-fit :surprise} key))] ; what was sensed, and clocks
       ["not told of the world" key])
     (for [{:keys [frames with where size] :as world} [world before] 
           :let [places (by-now frames)]
           it (concat (for [key (keys world) :when (not (#{:frames :with :where :next :size :alike :doubts :news} key))] ["not a part of a world" key])
                      (for [[id frame] frames :when (not (and (int? id) (frame? frame)))] ["not like the other frames" id (keys frame)])
                      (for [[id {:keys [table]}] frames at (keys table) :when (not (place? at))] ["not a place" id at])
                      (for [[key [id shift piece]] where
                            it (concat (when-not (or (piece? key) (places key)) [["stands at no place" key]])
                                       (when-not (and (contains? frames id) (or (nil? shift) (place? shift)) (every? place? (keys piece))) [["is of no frame, or does not lie in it" key id shift]])
                                       (for [[at rows] piece row rows :when (not ((row? (if (piece? key) leads? #(or (int? %) (= :out %)))) row))] ["leads to no place" key at row]))]
                        it)
                      (let [many (reduce (fn [m [key [id]]] (-> m (update-in [id (if (piece? key) :met :stands)] (fnil inc 0)))) {} where)]
                        (concat (when-not (= many (update-vals frames :size)) [["counted wrong" many (update-vals frames :size)]])
                                (when-not (= (apply merge-with + {} (vals many)) (into {} (remove (comp zero? val)) size)) [["counted wrong in all" size]])))
                      (let [shown (reduce (fn [m [id {:keys [looks]}]] (reduce (fn [m look] (update m look (fnil conj #{}) id)) m (mapcat val looks))) {} frames)] (when-not (= shown with) [["found by a look that it does not show" (remove (set shown) with)]])))]
       it)
     ;; the agent is at a place of a frame, one that is filed or one of its way
     (for [{:keys [frame at pieces]} guesses :when (not (and (place? at) (or (contains? (:frames world) frame) (and (vector? frame) (some #(= frame (first %)) pieces)))))] ["the agent is at no place" frame at])
     (when-let [[key at] here] (when-not (and (place? at) (contains? (:where world) key)) [["the agent was at no place" here]])))))

(deftest all-that-is-known-is-frames
  (doseq [[name {:keys [grid] :as domain}] {"house" house "powers" powers} [way moves] {"by its grid" grid "by links alone" {}}]
    (testing (str name " " way)
      (let [r (rng/make-rng 1) start (assoc frames/nothing :moves moves :next-fit 1000000)
            first-time (walked domain start r 40) again (walked domain (peek first-time) r 25) all (concat first-time again)]
        (is (= [] (into [] (comp (mapcat strange) (take 3)) all)) "on the way")
        (is (= [] (take 3 (strange (@#'frames/ended (peek again))))) "and when a visit is over")
        (is (= #{:met :stands} (into #{} (mapcat (comp keys :size)) (vals (get-in (@#'frames/ended (peek again)) [:world :frames])))) "what the agent has been in, and what stands somewhere")))))

(deftest the-search-for-a-grid-adds-nothing-else
  (is (= [] (into [] (comp (mapcat strange) (take 3)) (walked powers frames/nothing (rng/make-rng 1) 33)))))
