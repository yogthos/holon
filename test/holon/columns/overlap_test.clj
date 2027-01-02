(ns holon.columns.overlap-test
  "Several frames may lie at the same place: a handle on a door in a wall, a tray half
  on a table. Only what contradicts excludes. Each that may lie there is told with its
  own likelihood, however many others do, and what the places show is told by all of
  them together: the frames are given here as they show, and what they save is
  compared with the sum over all sets of them (`all-sets`)."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.all-sets :as all-sets]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-inference :as inference] [holon.columns.frame-memory :as memory]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]))

;; The same to tell in two domains: things in rooms, and terms x^m y^n of which some are a part of others
(def ^:private domains
  {"rooms" {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}
   "algebra" {:times-y [0 1] :over-y [0 -1] :times-x [1 0] :over-x [-1 0]}})

(defn- of-size "What a frame shows, {place look}." [[m n] name] (into {} (for [x (range m) y (range n)] [[x y] [name x y]])))
(defn- put "What a frame shows if another one lies in it." [in thing [dx dy]] (into in (map (fn [[[x y] look]] [[(+ dx x) (+ dy y)] look])) thing))

(def ^:private handle (of-size [2 2] :handle))
(def ^:private door (put (of-size [3 4] :door) handle [1 1]))
(def ^:private table (of-size [3 3] :table))
(def ^:private tray (of-size [3 2] :tray))
(def ^:private hall (of-size [7 5] :hall))
(def ^:private stripes "Every other column is the same." (into {} (for [x (range 4) y (range 2)] [[x y] [:stripe (mod x 2) y]])))
(def ^:private plain "Looks the same all over." (into {} (for [x (range 3)] [[x 0] [:plain]])))
(def ^:private dots "The same look at six places." (into {[0 0] [:corner]} (for [x (range 1 4) y (range 2)] [[x y] [:dot]])))

(def ^:private worlds
  "What the agent was in, and which others lie in the last of them where, {name [frames {other #{place}}]}.
  The stripes go on as they are, so the ones at the edges may be of one that is half out of sight. What
  looks the same all over may lie in more ways on one another than are gone through for a price, which is told."
  {"one in one in one" [{:handle handle :door door :whole (put (of-size [6 5] :wall) door [2 1])} {:door #{[2 1]} :handle #{[3 2]}}]
   "one half on another" [{:table table :tray tray :whole (-> hall (put table [1 1]) (put tray [3 2]))} {:table #{[1 1]} :tray #{[3 2]}}]
   "one that looks the same all over" [{:plain plain :whole (put hall plain [2 2])} {:plain #{[2 2]}}]
   "two alike side by side" [{:table table :whole (-> hall (put table [0 1]) (put table [4 1]))} {:table #{[0 1] [4 1]}}]
   "the same twice, alike where both lie" [{:stripes stripes :whole (-> hall (put stripes [0 1]) (put stripes [2 1]))} {:stripes #{[0 1] [2 1] [-2 1] [4 1]}}]
   "the same twice, one on the other" [{:table table :whole (-> hall (put table [1 0]) (put table [2 1]))} {:table #{[1 0] [2 1]}}]})

(defn- known
  "An agent that was in frames that show this, {name {place look}}, that knows so many looks, and
  so many things that stand somewhere, one at each place if nothing else is said: the state, the
  frames by name, what the places are called and how the looks are numbered."
  [moves shows & [looks stand]]
  (let [rules (ruled/by-moves moves) place-of (ruled/places moves 40) number (zipmap (distinct (mapcat vals (vals shows))) (range)) rows (fn [looks] (into {} (map (fn [[at look]] [(place-of at) {[nil ::place/first] {(number look) 1}}])) looks))
        [level ids] (reduce (fn [[level ids] [i [name looks]]] [(@#'memory/put-in level [i 0] :new nil (rows looks) rules) (assoc ids name (:next level))]) [(@#'memory/none) {}] (map-indexed vector (sort-by (comp str key) shows)))]
    {:state (assoc frames/nothing :rulesets [rules] :memory (assoc-in level [:size :stands] (or stand (reduce + (map count (vals shows))))) :before {:memory level :usual {}} :looks {:looks (into {} (map (juxt identity identity)) (range (max (count number) (or looks 100))))})
     :ids ids :place-of place-of :number number}))

(defn- shown [{:keys [state ids]} name] (place/all-found (get-in state [:memory :frames (ids name) :table])))

(defn- may-lie
  "All others that may lie in one that shows these looks, each way to lay them that has a look in
  common, as `all-sets` takes them. This is how they are defined, one place after the other."
  [state id looks]
  (let [{:keys [memory] :as state} (@#'memory/within state id) {:keys [frames size]} memory rules (:rules state) naming @#'memory/naming ; as often as there are frames for each place that is known
        others (dissoc frames id) all (reduce + (map (comp :met :size) (vals others))) found (fn [[_ {:keys [table]}]] (place/all-found table))]
    (for [[other {:keys [table]} :as frame] others :let [has (found frame)]
          shift (distinct (for [[at look] looks [there look'] has :when (= look look')] (topology/between rules at there)))]
      {:frame other :shift shift
       :prior (/ (* (/ (+ (count others) 0.5) (+ (get size :stands 0) 1.0)) (Math/exp (- (naming memory :met all (get-in frames [other :size :met]))))) (count table))
       :more (into {} (for [[at look] looks :let [there (topology/on rules at shift)] :when (has there)]
                        [at (/ (place/first-look state memory (table there) look) (place/anywhere state [nil ::place/first] look))]))})))

(defn- saves "What it saves that others may lie in a frame, `now` being new to it." [state id before now]
  (@#'memory/arranged (@#'memory/within (@#'inference/asking state) id) (:memory state) id before now))

(defn- near? [a b nats] (< (abs (- (double a) (double b))) nats))
(defn- parts-of "What lies in a frame, as [name place-in-the-world likely]." [{:keys [state ids place-of]} name]
  (let [names (into {} (map (fn [[name id]] [id name])) ids) world (into {} (map (fn [[at place]] [place at])) place-of)]
    (for [{:keys [frame part at likely]} (frames/parts state) :when (= frame (ids name))] [(names part) (world at) likely])))

(deftest what-places-show-is-told-by-all-that-lie-there
  ;; the more places are known the rarer it is that a frame begins at one. A price leaves out a hundredth of a nat at most, and more only if it takes too long
  (doseq [[domain moves] domains [what [shows]] worlds times [1 10] :let [stand (* times (reduce + (map count (vals shows))))]]
    (testing (str domain ", " what ", " stand)
      (let [{:keys [state ids] :as agent} (known moves shows 100 stand) id (ids :whole) looks (shown agent :whole) these (may-lie state id looks) places (sort (keys looks))]
        (is (<= 2 (count these) 5))
        (doseq [n [(count places) 20 7 1] :let [now (take-last n places)]]
          (is (near? (all-sets/saved these now) (saves state id (apply dissoc looks now) (select-keys looks now)) (if (= plain (:plain shows)) 0.02 0.01)) (str n " of " (count places) " places after the others")))))))

(deftest what-comes-next-is-foretold-by-all-that-lie-there
  ;; what is foretold of a place on the way is what the same frames save there once all is filed. If each of several took from the others it would be less
  (doseq [[domain moves] domains [what [shows]] worlds]
    (testing (str domain ", " what)
      (let [{:keys [state ids] :as agent} (known moves shows) id (ids :whole) looks (shown agent :whole) {:keys [memory] :as asking} (@#'memory/within (@#'inference/asking state) id) rules (:rules asking)]
        (doseq [at (take-last 8 (sort (keys looks))) :let [before (dissoc looks at) told (@#'inference/foreseen asking {} (set (keys before)) [id at])
                                                           these (for [{:keys [frame shift] :as one} (may-lie state id before) :let [there (get-in memory [:frames frame :table (topology/on rules at shift)])]]
                                                                   [there one])
                                                           by-all (fn [look] (Math/exp (all-sets/saved (for [[there one] these] (cond-> one there (assoc-in [:more at] (/ (place/first-look state memory there look) (place/anywhere state [nil ::place/first] look))))) [at])))]]
          (is (<= 0.0 (reduce + 0.0 (vals told)) 1.0))
          (doseq [look (conj (keys told) (looks at))]
            (is (near? (Math/log (by-all look)) (Math/log (+ (- 1.0 (reduce + 0.0 (vals told))) (/ (get told look 0.0) (place/anywhere state [nil ::place/first] look)))) 0.02) (str at look))))))))

(deftest each-is-told-with-its-own-likelihood
  (doseq [[domain moves] domains [what [shows lie]] worlds]
    (testing (str domain ", " what)
      (let [agent (known moves shows) told (parts-of agent :whole)]
        (is (= lie (reduce (fn [m [name at likely]] (cond-> m (< 0.95 likely) (update name (fnil conj #{}) at))) {} told)) "each that lies there is told, whatever else does")
        (doseq [[name ats] lie :let [around (into {} (for [[other at likely] (parts-of agent name) :when (= other :whole)] [at likely]))]]
          (is (< 0.95 (reduce + (for [[x y] ats] (around [(- x) (- y)] 0.0))) 1.05) "and that the whole lies around it, in one of these ways"))))))

(deftest what-nobody-saw-excludes-nothing-and-what-is-seen-counts-once
  ;; two frames tell different places, and at the one place where both would lie they do not show the same. Until the agent has seen that both may lie
  ;; there, each as if there were no other. Once it is seen that speaks once against the one that shows something else, by the sum over all sets of them
  (doseq [[domain moves] domains looks [6 20]]
    (testing (str domain ", " looks " looks")
      (let [left (of-size [2 2] :left) right (of-size [2 2] :right) here {:left [1 1] :right [0 0]} open (dissoc (put left right [1 1]) [1 1])
            told (fn [shows] (let [{:keys [state ids place-of] :as agent} (known moves {:left left :right right :whole shows} looks 100) id (ids :whole) names (into {} (map (fn [[name id]] [id name])) ids)
                                   {:keys [memory rules]} (@#'memory/within (@#'inference/asking state) id) these (vec (may-lie state id (shown agent :whole)))
                                   says (mapv (fn [{:keys [frame shift]}] (into {} (keep (fn [[at look]] (when-let [there (topology/off rules at shift)] [there look]))) (place/all-found (get-in memory [:frames frame :table])))) these)
                                   sets (all-sets/sets (range (count these))) weight (fn [those] (all-sets/weight (map these those))) all (reduce + (map weight sets)) at (zipmap (map (comp place-of {:left [0 0] :right [1 1]}) [:left :right]) [:left :right])]
                               [(into {} (for [[name place likely] (parts-of agent :whole) :when (= place ({:left [0 0] :right [1 1]} name))] [name likely]))
                                (into {} (for [i (range (count these)) :let [{:keys [frame shift]} (these i) name (names frame)] :when (= name (at (topology/off rules (topology/origin rules) shift)))
                                               :let [denies (set (filter (fn [j] (some (fn [[at look]] (not= look (get-in says [j at] look))) (says i))) (range (count these)))) odds (all-sets/weight [(these i)])]]
                                           [name (/ (reduce + (map (fn [those] (cond (not-any? denies those) (* (/ odds (+ 1.0 odds)) (weight those)) (some #{i} those) (weight those) :else 0.0)) sets)) all)]))]))
            [before by-sets] (told open) after (into {} (for [name [:left :right]] [name (told (assoc open [1 1] (get (if (= :left name) left right) (here name))))]))]
        (is (= #{:left :right} (set (keys before)) (set (keys by-sets))))
        (doseq [[name other] [[:left :right] [:right :left]] :let [[for-it its-sets] (after name) [against sets] (after other)]]
          (is (every? (fn [[told by-sets]] (near? (told name) (by-sets name) 0.01)) [[before by-sets] [for-it its-sets] [against sets]]) (str name))
          (is (near? (before name) (first (vals (select-keys (first (told (into {} (filter (comp #{name} first val)) open))) [name]))) 0.02) "whatever the other one shows")
          (is (< (against name) (before name) (for-it name))))))))

(deftest one-that-tells-the-same-saves-nothing
  (doseq [[domain moves] domains]
    (testing domain
      (let [saved (fn [shows now] (let [{:keys [state ids place-of number]} (known moves shows)] (saves state (ids :whole) {} (into {} (map (fn [[at look]] [(place-of at) (number look)])) now))))
            in-wall (fn [others] (saved (assoc others :whole (of-size [6 5] :wall)) (put {} door [2 1]))) in-hall (partial saved {:table table :tray tray :whole hall})
            ;; two places of the tray are on the table, so of that only seven show
            on-top (put {} tray [3 2]) under (into {} (remove (comp on-top key)) (put {} table [1 1]))]
        (is (near? (in-wall {:door door}) (in-wall {:door door :handle handle}) 0.7) "the door has told of its handle")
        (is (= [6 7] [(count on-top) (count under)]))
        (is (< (- (+ (in-hall under) (in-hall on-top)) 3.0) (in-hall (into under on-top))) "but what only one of them explains it saves, though they have places in common")))))

(deftest one-look-in-common-is-enough
  (doseq [[domain moves] domains]
    (testing domain
      (let [{:keys [state ids place-of number] :as agent} (known moves {:table table :whole (assoc hall [2 2] [:table 1 1])}) id (ids :whole) looks (shown agent :whole) these (may-lie state id looks) [[name at likely] :as told] (parts-of agent :whole)
            odds (all-sets/weight these)]
        (is (= 1 (count these) (count told))) (is (= [:table [1 1]] [name at]))
        (is (near? (/ odds (+ 1.0 odds)) likely 1.0e-3) "it is told how likely that is, which is not much") (is (< 0.0 likely 0.05))
        (is (near? (all-sets/saved these (keys looks)) (saves state id {} looks) 1.0e-3))
        (let [now {(place-of [2 2]) (number [:table 1 1])}]
          (is (near? (all-sets/saved (may-lie state id now) (keys now)) (saves state id {} now) 1.0e-3) "also if that is all there is") (is (< 0.05 (saves state id {} now))))))))

(deftest each-way-that-explains-it-is-kept
  ;; six places of the one look like the only one that the other has of it
  (doseq [[domain moves] domains]
    (testing domain
      (let [{:keys [state ids] :as agent} (known moves {:dots dots :whole (assoc hall [6 4] [:dot])}) looks (shown agent :whole) told (parts-of agent :whole)]
        (is (= (set (for [[x y] (keys (dissoc dots [0 0]))] [:dots [(- 6 x) (- 4 y)]])) (set (map pop told))))
        (is (every? #(< 0.0 % 0.1) (map peek told)))
        (is (near? (all-sets/saved (may-lie state (ids :whole) looks) (keys looks)) (saves state (ids :whole) {} looks) 0.002))))))

(deftest what-says-otherwise-is-open
  ;; two with the same first row, and of what they show else nothing was seen yet. The more that shows of one the less it is the other
  (doseq [[domain moves] domains]
    (testing domain
      (let [other (into table (for [x [1 2] y (range 3)] [[x y] [:other x y]])) unseen (apply dissoc hall (for [x [1 2 3] y [1 2 3]] [x y]))
            told (fn [seen] (into {} (map (fn [[name at likely]] [[name at] likely])) (parts-of (known moves {:table table :other other :whole (put unseen (select-keys table seen) [1 1])}) :whole)))
            [none one more] (map (comp #(map % [[:table [1 1]] [:other [1 1]]]) told) [[[0 0] [0 1] [0 2]] [[0 0] [0 1] [0 2] [1 0]] [[0 0] [0 1] [0 2] [1 0] [1 1]]])]
        (is (every? #(< 0.4 % 0.51) none) "one as likely as the other") (is (< 0.95 (reduce + none) 1.01) "and hardly both")
        (is (< 0.9 (first one) (first more))) (is (<= (first more) 1.0)) (is (< 0.0 (second more) (second one) 0.05))))))

(deftest it-goes-for-any-number-of-places
  ;; a hall that the agent has been in lies in one that shows the same and a bit more
  (doseq [[domain moves] domains]
    (testing domain
      (let [large (of-size [20 12] :large) {:keys [state ids] :as agent} (known moves {:before large :whole (assoc large [20 0] [:door])} 300) looks (shown agent :whole) id (ids :whole) saved (saves state id {} looks)
            [{:keys [prior more]} & others] (may-lie state id looks)]
        (is (= [nil 240] [others (count more)]))
        (is (near? (+ (Math/log prior) (- (Math/log 4.0)) (reduce + (map #(Math/log (+ 0.001 (* 0.999 %))) (vals more)))) saved 0.5) "nearly all of it holds")
        (is (= [[:before [0 0] 1.0]] (map #(update % 2 (fn [likely] (/ (Math/round (* 1.0e6 likely)) 1.0e6))) (parts-of agent :whole))))))))

(deftest it-is-told-what-corresponds
  (doseq [[domain moves] domains [what [shows]] worlds]
    (testing (str domain ", " what)
      (let [{:keys [state ids] :as agent} (known moves shows)]
        (doseq [{:keys [frame part places signals likely]} (frames/parts state) :let [[here there] (map #(place/all-found (get-in state [:memory :frames % :table])) [frame part])]]
          (is (seq places)) (is (every? (fn [[at to]] (and (here at) (there to))) places) "places that both have")
          (is (some (fn [[at to]] (= (here at) (there to))) places)) (is (= (zipmap (keys moves) (keys moves)) signals)))))))

(deftest what-lies-elsewhere-is-only-read
  (doseq [[domain moves] domains [what [shows]] worlds]
    (testing (str domain ", " what)
      (let [{:keys [state ids place-of number]} (known moves (dissoc shows :whole)) rows (into {} (map (fn [[at look]] [(place-of at) {[nil ::place/first] {(get number look 99) 1}}])) (:whole shows)) level (:memory state) asked (@#'inference/asking state) rules (first (:rulesets state))
            cost ((@#'memory/in-frame (assoc asked :rules rules) (fn [_ _ rows] (reduce + 0.0 (map (fn [[_ outs]] (* 5.0 (reduce + (vals outs)))) rows)))) level :new rows nil) filed (@#'memory/put-in level [9 0] :new nil rows rules)]
        (is (< cost (* 5.0 (count rows))) "it saves something that they are known")
        (is (= #{(:next level)} (set (remove (set (keys (:frames level))) (keys (:frames filed)))))) (is (= (:frames level) (dissoc (:frames filed) (:next level))) "what the whole shows is filed there alone")))))
