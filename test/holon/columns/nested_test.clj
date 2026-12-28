(ns holon.columns.nested-test
  "A frame may lie in another one, at several of its places, as a table does in a
  hall or a part in a term. It is no other kind of frame for that: any may lie in
  any other, whichever the agent was in first, and to any depth. What lies where
  is not kept, it follows from what the frames show."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-inference :as inference] [holon.columns.frame-memory :as memory]
            [holon.columns.place-rules :as place]
            [holon.columns.looks :as looks]
            [holon.columns.ruled :as ruled]
            [holon.free-energy :as fe]
            [holon.rng :as rng]))

;; Two domains with the same to learn: halls with tables in them, and terms x^m y^n of which some are a part of others
(def ^:private domains
  {"a table" {:a [0.0 1.0] :b [0.0 -1.0] :c [1.0 0.0] :d [-1.0 0.0]}
   "a part of a term" {:times-y [0.0 1.0] :over-y [0.0 -1.0] :times-x [1.0 0.0] :over-x [-1.0 0.0]}})

(defn- of-size "What a frame shows, {place look}." [[m n] name] (into {} (for [x (range m) y (range n)] [[x y] [name x y]])))
(defn- lying "What a frame shows if another one lies in it." [part [x y] looks] (into looks (map (fn [[[a b] look]] [[(+ x a) (+ y b)] look])) part))
(defn- patterns "What is sensed of each look. No two have anything in common: telling them apart is not asked here." [] (let [ids (atom {})] (fn [look] (let [id (get (swap! ids #(if (contains? % look) % (assoc % look (count %)))) look)] (vec (range (* 10 id) (* 10 (inc id))))))))

(defn- go [grid looks at signal] (let [to (mapv (comp long +) at (grid signal))] (if (contains? looks to) to at)))

(defn- led
  "After the agent was led through these places, one next to the other: [state
  steps], as `walked` tells them."
  [state grid pattern looks [from & places]]
  (reduce (fn [[state out] [at to]]
            (let [signal (some (fn [signal] (when (= to (mapv (comp long +) at (grid signal))) signal)) (sort (keys grid))) said (frames/expected state signal)]
              [(frames/observe state signal (pattern (looks to))) (conj out [at to (= said (pattern (looks to)))])]))
          [(frames/observe state nil (pattern (looks from))) []] (partition 2 1 (cons from places))))

(defn- walked
  "After so many random steps through a frame: [state steps], each step as [from
  to foretold?]. Where there is no place the agent stays, so that what lies in
  another frame is left by steps that did not lead on when it was alone."
  [state grid r pattern looks from steps]
  (let [signals (vec (sort (keys grid)))]
    (loop [n 0 at from state (frames/observe state nil (pattern (looks from))) out []]
      (if (= n steps) [state out]
          (let [signal (nth signals (rng/next-int! r (count signals))) to (go grid looks at signal) said (frames/expected state signal)]
            (recur (inc n) to (frames/observe state signal (pattern (looks to))) (conj out [at to (= said (pattern (looks to)))])))))))

(defn- first-times
  "Whether the looks that were met `before` were foretold when the agent came to
  them first, in that order."
  [steps looks from before]
  (loop [seen #{from} [[_ to right?] & more :as all] steps out []]
    (cond (empty? all) out
          (seen to) (recur seen more out)
          :else (recur (conj seen to) more (if (before (looks to)) (conj out right?) out)))))

(defn- met "The looks that were met on some steps." [looks from steps] (into #{(looks from)} (map (comp looks second)) steps))
(defn- been "The frames the agent was in, {id {place what-is-there}}." [state] (into {} (for [[id {:keys [size table]}] (:frames (:memory (@#'filing/ended state))) :when (:met size)] [id table])))
(defn- places "How many places each of them has." [state] (vec (sort (map count (vals (been state))))))
(defn- by-size "Their ids, the smallest one first." [state] (map key (sort-by (comp count val) (been state))))
(defn- showing "The one that shows what is sensed." [state sensed] (let [look (second (looks/learn (:looks state) sensed))] (some (fn [[id table]] (when (some #(contains? (@#'place/shown %) look) (vals table)) id)) (been state))))
(def ^:private in-world "Where a place of a frame is in the world, by how the signals move there." (memoize (fn [grid] (into {} (map (fn [[at place]] [place at])) (ruled/places grid 12)))))
(defn- lies "Where one frame most likely lies in another one, [place likely]." [grid state frame part] (when-let [all (seq (filter #(= [frame part] [(:frame %) (:part %)]) (frames/parts state)))] ((juxt (comp (in-world grid) :at) :likely) (apply max-key :likely all))))
(defn- paid "How surprising it was from one state to another, by all ways to explain it." [before after] (let [in-all (fn [state] (fe/log-sum-exp (map (comp - @#'filing/in-all) (@#'filing/by-each state))))] (- (double (in-all before)) (double (in-all after)))))
(defn- chance "How likely it is that the signal leads to what is sensed." [state signal sensed] (Math/exp (:log-likelihood (frames/observe-transition state {:signal signal :shows {:look sensed}} {}))))
(def ^:private no-frames (assoc frames/nothing :next-fit 1000000))
(defn- moving "Nothing is known yet but how signals move." [grid] (assoc no-frames :rulesets [(ruled/by-moves grid)]))

(def ^:private table (of-size [3 3] :table))
(def ^:private mixed "The same looks, no two of them lying to each other as they do there." (zipmap (sort (keys table)) (map table [[0 0] [2 0] [0 1] [0 2] [2 2] [2 1] [1 1] [1 0] [1 2]])))

(defn- mostly? "Whether nearly all but the first few were foretold." [few times] (let [later (drop few times)] (and (< 1 (count later)) (<= (count (remove true? later)) 1))))

(deftest what-the-agent-was-in-is-known-where-it-lies
  (doseq [[name grid] domains seed [1 2]]
    (testing (str name ", " seed)
      (let [pattern (patterns) hall (of-size [6 5] :hall) [alone before] (walked (moving grid) grid (rng/make-rng seed) pattern table [0 0] 80) before (met table [0 0] before)
            through (fn [part] (let [looks (lying part [2 1] hall) [state steps] (walked alone grid (rng/make-rng (+ 10 seed)) pattern looks [0 0] 150)] [state (first-times steps looks [0 0] before)]))
            [state known] (through table) [other unknown] (through mixed)]
        (is (mostly? 3 known) "three of its places foretell the others")
        (is (not-any? true? unknown) "not if the same looks lie there in another order")
        (is (< (+ 10.0 (paid alone state)) (paid alone other)) "so it is less surprising")
        (is (= [(count before)] (places alone)))
        (let [[part whole :as both] (by-size state) [at likely] (lies grid state whole part)]
          (is (= 2 (count both)) "the hall is a frame of its own")
          (is (= (val (first (been alone))) (get (been state) part)) "and the table is as it was: what is seen in the hall is told of the hall alone")
          (is (= [2 1] at) "it is known where in the hall the table lies")
          (is (< 0.99 likely))
          (is (= [-2 -1] (first (lies grid state part whole))) "and so where the hall lies around it"))
        (is (not-any? #(< 0.5 (:likely %)) (frames/parts other)) "nothing is claimed of looks that only are the same")))))

(deftest all-that-lie-at-a-place-are-told
  ;; a door has a handle, and a tray stands half on a table. In the last hall there are such a door, a table and a tray, and all were seen alone before.
  ;; The door stands free: at a wall it would go on at some of its sides only, and by one visit the hall might as well be the door's frame that goes on
  (doseq [[name grid] domains]
    (testing name
      (let [pattern (patterns) handle (of-size [2 2] :handle) door (lying handle [1 1] (of-size [3 4] :door)) tray (of-size [3 2] :tray) hall (->> (of-size [10 6] :hall) (lying door [1 1]) (lying table [5 1]) (lying tray [7 2]))
            walks [[1 handle 30] [2 door 100] [3 table 80] [4 tray 50] [12 hall 250]] states (rest (reductions (fn [state [seed looks steps]] (first (walked state grid (rng/make-rng seed) pattern looks [0 0] steps))) (moving grid) walks))
            state (@#'filing/ended (last states)) at-moment #(@#'inference/at-moment state nil %) [a-handle a-door a-table a-tray whole :as all] (map (comp first at-moment) (reductions + 0 (map (comp inc peek) (butlast walks))))
            in (fn [frame part] (let [[at likely] (lies grid state frame part)] (when (and likely (< 0.99 likely)) at)))]
        (is (= (set all) (set (keys (been state)))) "each is a frame of its own")
        (is (= [[2 2] [1 1] [5 1] [7 2]] (map #(in whole %) [a-handle a-door a-table a-tray])) "it is told of each where it lies, however many others lie there")
        (is (= [1 1] (in a-door a-handle)) "and what lies in one that lies there")
        (is (= (set (vals (been (nth states 3)))) (set (vals (dissoc (been state) whole)))) "they are only read: what they knew alone is all they know")
        ;; which places correspond is told as well, and the agent was at both of them
        (let [there? (set (map at-moment (range (count (:moments state)))))]
          (doseq [{:keys [frame part places likely]} (frames/parts state) :when (and (= whole frame) (< 0.99 likely))]
            (is (<= 4 (count places))) (is (every? (fn [[at to]] (and (there? [frame at]) (there? [part to]))) places))))))))

(deftest which-one-it-is-stays-open-until-it-shows
  ;; two tables with the same first row. As long as only that is seen in the hall, it may be either. The agent was at each of
  ;; them three times: had it been there once, it might as well be one table of which all but that row has changed, and that is
  ;; hardly dearer after two, as long as it is open whether what a place shows tells where the signals lead from there
  (doseq [[name grid] domains]
    (testing name
      (let [pattern (patterns) one (of-size [3 3] :table) other (into one (for [x [1 2] y (range 3)] [[x y] [:other x y]])) hall (lying one [2 1] (of-size [6 5] :hall))
            known (reduce (fn [state [seed looks steps]] (first (walked state grid (rng/make-rng seed) pattern looks [0 0] steps))) (moving grid) [[1 one 80] [2 other 80] [3 one 60] [4 other 60] [5 one 60] [6 other 60]])
            ;; to where there was nothing when the table was alone, and back, from each place of that row
            signal (fn [step] (some (fn [[signal by]] (when (= by step) signal)) grid)) way [[2 1] [1 1] [2 1] [2 2] [1 2] [2 2] [2 3] [1 3] [2 3]]
            after (fn [& more] (first (led known grid pattern hall (concat way more)))) candidates (fn [state] (let [hall (showing state (pattern [:hall 1 1]))] (filter #(= hall (:frame %)) (frames/parts state))))
            both (fn [state step at] (mapv #(chance state (signal step) (pattern (into [%] at))) [:table :other]))]
        (is (= [9 9] (places known)) "they are two frames")
        (let [one-place (candidates (first (led known grid pattern hall [[0 1] [1 1] [2 1] [1 1]])))] (is (= 2 (count one-place))) (is (every? #(< 0.0 (:likely %) 0.2) one-place) "one place that looks the same is hardly a table yet"))
        (is (= [[0 0] [0 0]] (map (comp (in-world grid) :at) (candidates (after)))) "three of them are, and both lie there")
        (is (every? #(< 0.4 (:likely %) 0.5) (candidates (after))) "one as likely as the other")
        (is (every? #(< 0.25 % 0.5) (both (after) [1.0 0.0] [1 2])) "so what comes next is of one or of the other")
        (let [[this that] (both (after [3 3]) [0.0 -1.0] [1 1])] (is (< 0.8 this) "until one of them shows") (is (< (* 100 that) this)))))))

(deftest two-may-lie-in-each-other
  ;; what lies in a frame follows from the places both have, so a frame may lie in one that lies in it. Here two halls
  ;; are given that have a passage in common. Each was seen where the other one was not
  (let [known (ruled/by-moves {:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]}) put (fn [level [visit shows]] (@#'memory/put-in level [visit 0] :new nil (update-vals shows (fn [look] {[nil ::place/first] {look 1}})) known)) passage (fn [xs] (for [x xs y [0 1]] [[x y] (+ 10 (* 2 x) y)]))
        one (into {[0 2] 50 [1 2] 51} (passage (range 0 4))) other (into {[4 2] 60 [5 2] 61} (passage (range 1 6)))
        world (reduce put (@#'memory/none) [[0 one] [1 other]]) state (@#'inference/asking (assoc frames/nothing :rulesets [known] :memory world :before {:memory world :usual {}} :looks {:looks (zipmap (range 100) (range 100))}))
        [i j] (sort-by (fn [id] (contains? (get-in world [:frames id :table]) [4 2])) (keys (:frames world))) told (fn [id at] (@#'inference/foreseen state {} (set (keys (get-in world [:frames id :table]))) [id at]))]
    (is (every? #(< 0.7 % 1.0) [(get (told i [5 1]) 21) (get (told j [0 0]) 10)]) "each knows from the other what it did not see itself")
    (is (= [{} {}] [(told i [6 0]) (told j [6 0])]) "but not what neither has seen")
    (let [more (put world [2 {[4 0] 18 [5 1] 21}]) [k] (remove #{i j} (keys (:frames more)))]
      (is (= (dissoc (:frames more) k) (:frames world)) "what one shows is filed there alone"))
    ;; so to see whether two are one, it is enough to know what they show if that is too dear with this off
    (is (< 1.0 (@#'memory/arranged (@#'memory/within state i) world i (@#'place/all-found (get-in world [:frames i :table])) {[4 0] 18 [5 0] 20 [5 1] 21}) (* 3 (Math/log 101.0))) "it saves no more than three of a hundred looks cost")))

(deftest how-rare-a-part-is-goes-by-the-frames-there-are
  ;; a frame begins at a place as often as there are frames for each place. That what stands at places was hardly ever new, or always, makes no difference to that
  (let [known (ruled/by-moves {:a [1 0] :b [-1 0]}) put (fn [level [visit shows]] (@#'memory/put-in level [visit 0] :new nil (update-vals shows (fn [look] {[nil ::place/first] {look 1}})) known)) row (fn [looks] (into {} (map-indexed (fn [x look] [[x] look])) looks))
        world (-> (reduce put (@#'memory/none) [[0 (row [0 1 2 3])] [1 (row [10 11 0 1])]]) (assoc-in [:size :stands] 8)) [part whole] (sort-by (fn [id] (contains? (get-in world [:frames id :looks [0]] #{}) 10)) (keys (:frames world)))
        told (fn [world] (get (@#'inference/foreseen (@#'inference/asking (assoc frames/nothing :rulesets [known] :memory world :before {:memory world :usual {}} :looks {:looks (zipmap (range 100) (range 100))})) {} (set (keys (get-in world [:frames whole :table]))) [whole [4]]) 2 0.0))
        by-news (fn [odds] (told (assoc-in world [:news :stands] odds)))]
    (is (< 0.7 (told world)) "two of its places tell the next one")
    (is (< (abs (- (by-news [1.0 0.0 0.0 0.0]) (by-news [0.0 0.0 0.0 1.0]))) 1.0e-9))
    (is (< (told (assoc-in world [:size :stands] 8000)) 0.3) "it is rarer the more places there are for each")
    (is (< (abs (- (told world) (told (reduce put world (for [n (range 20)] [(+ 10 n) {[0] (+ 50 n)}]))))) 1.0e-9) "what has a single place begins nowhere")))

(deftest all-that-may-come-is-one-thing
  ;; what is foretold by a frame that lies there is taken from what else may come. In a hall with a table, on the way to it, on it and off again
  (doseq [[name grid] domains]
    (testing name
      (let [pattern (patterns) hall (lying table [2 1] (of-size [6 5] :hall)) _ (run! pattern (sort-by str (vals hall))) [alone] (walked (moving grid) grid (rng/make-rng 1) pattern table [0 0] 60)
            way [[1 0] [2 0] [2 1] [3 1] [3 2] [2 2] [2 3] [3 3] [4 3] [5 3] [5 2] [4 2]]]
        (doseq [n (range 2 (inc (count way))) :let [[state] (led alone grid pattern hall (take (dec n) way)) [at to] (take-last 2 (take n way)) signal (some (fn [s] (when (= to (go grid hall at s)) s)) (sort (keys grid)))]]
          (is (< 0.8 (reduce + (chance state signal [999]) (for [look (keys (get-in state [:looks :looks]))] (chance state signal (looks/pattern (:looks state) look)))) 1.000001) (str at " to " to)))))))

(deftest what-the-agent-changes-there-hides-nothing
  ;; a lamp on the table, that a signal turns on and off. In the hall the table is known by what its places showed
  ;; first, so it is still known once the agent has turned the lamp on
  (doseq [[name grid] domains]
    (testing name
      (let [pattern (patterns) hall (lying table [2 1] (of-size [6 5] :hall)) see (fn [state steps] (reduce (fn [state [signal look]] (frames/observe state signal (pattern look))) state steps))
            signal (fn [by] (some (fn [[signal to]] (when (= by to) signal)) grid)) up (signal [0.0 1.0]) down (signal [0.0 -1.0])
            [seen] (walked (moving grid) grid (rng/make-rng 1) pattern table [0 0] 80) [at-lamp] (led seen grid pattern table [[0 0] [1 0]])
            alone (see at-lamp (take 12 (cycle [[:turn [:lit]] [up [:table 1 1]] [down [:lit]] [:turn [:table 1 0]]])))
            [there] (led alone grid pattern hall [[2 1] [1 1] [2 1] [2 2] [1 2] [2 2] [2 1] [3 1] [3 0] [3 1]]) next-one #(chance % up (pattern (hall [3 2])))]
        (is (< 0.4 (next-one there)))
        (is (< (* 0.9 (next-one there)) (next-one (see there [[:turn [:lit]]]))))))))

(deftest what-stands-alone-is-known-in-a-frame-and-the-other-way-round
  ;; a lamp that a signal turns on and off, met at a place of a row and by itself
  (let [pattern (patterns) see (fn [state steps] (reduce (fn [state [signal look]] (frames/observe state signal (pattern look))) state steps)) said (fn [state signal] (frames/expected state signal))
        turned (take 9 (cycle [[:turn :on] [:turn :off]])) row (concat [[nil :door] [:c :off]] turned [[:c :window]]) alone (concat [[nil :off]] turned) moves {:c [1.0] :d [-1.0]}]
    (doseq [[where first-time then] [["in a row and then alone" row [[nil :off]]] ["alone and then in a row" alone [[nil :bed] [:c :off]]]]]
      (testing where
        (is (= (pattern :on) (said (see (see (moving moves) first-time) then) :turn)) "it does what it did")))))

(deftest what-the-agent-was-in-later-is-known-as-well
  ;; first the hall and then the table alone: the other way round it is the same
  (doseq [[name grid] domains]
    (testing name
      (let [pattern (patterns) hall (lying table [2 1] (of-size [6 5] :hall)) [inside before] (walked (moving grid) grid (rng/make-rng 1) pattern hall [0 0] 250)
            [state steps] (walked inside grid (rng/make-rng 2) pattern table [0 0] 120)]
        (is (<= 5 (count (filter true? (first-times steps table [0 0] (met hall [0 0] before))))) "what lies around a place there does here")
        (is (= 2 (count (places state))) "though it is not the hall")
        (is (= (count (met hall [0 0] before)) (peek (places state))))))))

(deftest a-frame-lies-in-one-that-lies-in-another
  ;; a plate on the table in the hall. The plate was met alone, then the table with it, then the hall with both
  (doseq [[name grid] domains]
    (testing name
      (let [pattern (patterns) plate (of-size [3 2] :plate) table (lying plate [1 1] (of-size [5 3] :table)) hall (lying table [1 1] (of-size [7 5] :hall))
            run (fn [state seed looks steps] (walked state grid (rng/make-rng seed) pattern looks [0 0] steps))
            ;; many looks are known already, so that it tells something if two of them lie as before
            [start _] (run (moving grid) 7 (of-size [5 4] :yard) 100) [alone a] (run start 1 plate 60) [with-table b] (run alone 2 table 250) [state c] (run with-table 3 hall 250) sizes (places state)]
        (is (mostly? 3 (first-times b table [0 0] (met plate [0 0] a))) "the plate is known on the table")
        (is (mostly? 3 (first-times c hall [0 0] (met table [0 0] b))) "the table is known in the hall, with what lies on it")
        (is (= 4 (count sizes)) "each is a frame of its own")
        (is (= (count (met plate [0 0] a)) (first sizes)))
        (is (= (count (met table [0 0] b)) (second sizes)))))))

(deftest a-frame-may-lie-in-several-and-twice-in-one
  (doseq [[name grid] domains]
    (testing name
      (let [pattern (patterns) table (of-size [3 2] :table) hall (lying table [1 1] (of-size [5 4] :hall)) other (lying table [5 1] (lying table [1 1] (of-size [9 4] :other)))
            run (fn [state seed looks steps] (walked state grid (rng/make-rng seed) pattern looks [0 0] steps))
            [alone _] (run (moving grid) 1 table 60) [first-hall a] (run alone 2 hall 200) [state b] (run first-hall 3 other 400)
            again (first-times b other [0 0] (set (vals table)))]
        (is (= [6 (count (met hall [0 0] a))] (places first-hall)))
        (is (= 3 (count (places state))) "a hall like none before, and no table is a frame anew")
        (is (= 6 (first (places state))))
        (is (< 8 (count again)) "both were seen")
        (is (<= (count (remove true? again)) 6) "some places of each foretell the others")))))
