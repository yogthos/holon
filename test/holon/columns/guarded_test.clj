(ns holon.columns.guarded-test
  "What a signal does may go by what its place shows. The engine learns that from a walk, tells by it
  what comes where nothing was tried yet, and holds none of it where links are cheaper."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-inference :as inference]
            [holon.columns.ordered :as ordered]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
            [holon.columns.rules-by-look-test :as rules-by-look-test]
            [holon.columns.senses :as senses]
            [holon.columns.walks :as walks]))

(defn- sensed [{:keys [shows]} at] (walks/pattern (shows at)))
(defn- through "The state after a walk." [state world walk] (reduce (fn [state [signal at]] (frames/observe state signal (sensed world at))) state walk))
(defn- looks-of "What the engine calls each look of the places of a walk, {shown look}." [{:keys [log] :as state} {:keys [shows]} walk]
  (into {} (map (fn [[_ at] entry] [(shows at) (second (senses/as-view state (nth entry 2)))]) walk log)))
(defn- truth-as-seen "What holds in one of the worlds, said of the looks as the engine calls them." [kind state walk]
  (proposals/with-looks (@#'rules-by-look-test/true-by-look kind) #(into #{} (keep (looks-of state (ordered/by-look kind) walk)) %)))

(def ^:private kinds [:algebra :places])
(def ^:private not-tried "Where the signal that goes by what is shown is not given. All else is tried once at each place."
  {:places #{[[1 2] :follow] [[3 1] :follow]} :algebra #{[6 :other-one] [15 :other-one]}})
(def ^:private learned "Such a walk and the state after it. It is asked for rules once, at the end."
  (memoize (fn [kind] (let [world (ordered/by-look kind) walk (ordered/explored world (not-tried kind))] [world walk (through (assoc frames/nothing :next-fit (count walk)) world walk)]))))

(defn- way-to "The signals by which the agent gets from one place to another on ways that it went, [[signal place] ..]." [walk from to]
  (let [ways (reduce (fn [ways [[_ at] step]] (update ways at (fnil conj []) step)) {} (partition 2 1 walk))]
    (loop [[[at way] & more] [[from []]] seen #{from}]
      (if (= at to) way (let [on (for [[_ there :as step] (ways at) :when (not (seen there))] [there (conj way step)])] (recur (into (vec more) on) (into seen (map first) on)))))))

(deftest what-a-signal-does-as-its-place-shows-is-learned-from-a-walk
  (doseq [kind kinds :let [[{:keys [signals leads shows] :as world} walk {:keys [held] :as state}] (learned kind) truth (truth-as-seen kind state walk)]]
    (testing kind
      (is (some topology/guarded? held))
      (is (= [(topology/says truth)] (map topology/says held)))
      (is (= [(count (ordered/places world))] (frames/outline state)) "all is in one map")
      (testing "that takes as much to say as there are looks to choose from"
        (let [price (fn [looks] (proposals/price (map topology/says held) (count signals) looks))]
          (is (= (price (count (distinct (map (comp shows second) walk)))) (@#'filing/to-say state held)))
          ;; there are at least as many as the rules name, 6 or 8
          (is (= (price 1) (price (count (reduce into #{} (keep #(when-not (rules/everywhere? %) (:guard %)) (mapcat topology/rules-of held)))))))
          (is (< (price 8) (price 12) (price 60)))))
      (doseq [[at signal] (not-tried kind) :let [to (leads at signal) here (through (assoc state :next-fit 1000000) world (way-to walk (second (peek walk)) at))]]
        (testing [at signal]
          (is (not= (shows at) (shows to)))
          (is (= (sensed world to) (frames/expected here signal)) "it tells what comes where that was never tried")
          (let [first-there (first (keep-indexed (fn [i [_ place]] (when (= to place) i)) walk)) {:keys [hypotheses]} (frames/generative-step here (frames/place-belief here) signal {})]
            (is (= (frames/place-ref here first-there) (:place (apply max-key :weight (filter :place hypotheses)))) "and which place that is")))))))

(def ^:private by-look {:algebra :other-one :places :follow})

(deftest what-goes-by-a-look-is-told-where-it-led
  (doseq [kind kinds :let [signal (by-look kind) [{:keys [leads] :as world} walk state] (learned kind) moments (keep-indexed (fn [i [[_ at] [given to]]] (when (and (= given signal) (not= at to)) [i to])) (partition 2 1 walk))]]
    (testing kind
      (doseq [[moment to] (take-nth 4 moments)]
        (is (= (frames/place-ref state (first (keep-indexed (fn [i [_ at]] (when (= at to) i)) walk))) (:to (first (filter (comp #{signal} :signal) (frames/guarded-links state moment))))) "by the likeliest of the rules that hold there"))
      (testing "and on the map"
        (let [{:keys [here ways]} (frames/ways state) by (into {} (map (fn [[from signal to]] [[from signal] to])) ways)
              called (loop [[at & more] [(second (peek walk))] called {(second (peek walk)) here}]
                       (if (nil? at) called (let [new (into {} (for [[[from signal] to] by :when (= from (called at)) :let [there (leads at signal)] :when (and (not= there at) (not (called there)))] [there to]))] (recur (into (vec more) (keys new)) (into called new)))))]
          (is (= (count (ordered/places world)) (count called) (count (distinct (vals called)))))
          (is (= [] (for [[[from given] to] by [at name] called :when (and (= name from) (not= to (called (leads at given))))] [at given to]))))))))

(deftest what-goes-by-a-look-is-not-known-where-that-is-not
  (doseq [kind kinds :let [signal (by-look kind)] :let [[world walk {:keys [guesses] :as state}] (learned kind) {:keys [frame at] :as guess} (apply min-key :cost guesses) here [frame at] state (@#'inference/asking state)
                         to (fn [supposed] (first (@#'inference/step-to state (assoc guess :supposed (if supposed {here [supposed 1 []]} {})) signal))) looks (vals (looks-of state world walk))]]
    (testing kind
      (is (= #{true} (set (map (comp vector? to) looks))) "each look that was met tells where it leads")
      (is (= 2 (count (distinct (map to looks)))) "to one of two places")
      (is (= (to (get-in guess [:last here])) (to nil)) "it goes by what is seen there")
      (is (= (map to looks) (map #(topology/leads (@#'inference/as-shown state guess frame {at #{%}}) at signal) looks)) "or by what it is said to have shown at another time")
      (is (= [:unknown :unknown] (map to [:other {:shows 0}])) "but if it is one that was never met, nobody knows"))))

(deftest who-goes-on-in-the-dark-from-where-nobody-knows-has-a-way-there-or-none
  ;; nothing leads back. The last signal but one goes by what its place shows, and in the dark at a place that is new nobody knows what that is
  (doseq [[name [on up by-look]] {"places" [:east :north :follow] "algebra" [:double :triple :other-one]}
          :let [known (topology/by-rules nil [(rules/same [on up] [up on] :all) (rules/same [by-look] [on] #{0}) (rules/same [by-look] [up] #{1})] 3000)
                go (fn [state [signal look]] (:state (frames/observe-transition state {:signal signal :shows (if look {:look (walks/pattern look)} {})} {})))
                seen (reduce go (ruled/known-to known) [[nil 0] [on 1] [on 0] [on 1] [up 0]])]
          dark [[by-look] [on] [by-look on] [by-look by-look] [by-look up by-look]]
          :let [belief (frames/place-belief (reduce go seen (map vector dark)))]]
    (testing [name dark]
      (is (< 0.999 (reduce + (map :weight belief)) 1.001))
      (is (every? (some-fn nil? vector?) (map :place belief))))))

(deftest what-goes-by-a-look-stays-if-the-looks-are-called-otherwise
  (doseq [kind kinds :let [[_ walk {:keys [held] :as state}] (learned kind) by-moments (@#'filing/by-moments state) guards (fn [{:keys [held]}] (set (map :guard (remove (comp #{:all} :guard) (mapcat topology/rules-of held)))))]]
    (testing kind
      (is (= (map topology/says held) (map topology/says (:held (@#'filing/by-looks by-moments)))))
      (is (= #{(count walk)} (into #{} (map #(count (reduce into #{} %))) [(guards by-moments)])) "each moment is one of when that was shown")
      (is (= (into #{} (map (fn [guard] (into #{} (keep-indexed (fn [moment look] (when (contains? guard look) moment))) (@#'filing/looks-then state)))) (guards state)) (guards by-moments)) "all moments when that was shown")
      (let [once (first (keep (fn [[_ all]] (when (< 2 (count all)) (first all))) (dissoc (group-by (@#'filing/looks-then state) (range (count walk))) nil))) mixed (@#'filing/said-of by-moments #(conj % once))]
        (is (= (map topology/says held) (map topology/says (:held (@#'filing/by-looks mixed))))) "a look that was mostly shown when it did not hold is none of them"))))

(deftest what-chance-does-with-some-looks-is-not-held
  ;; with half of the looks the signal does what a rule tells, and with the others it leads anywhere. That something was said of it already makes the rest cheaper, but no truer
  (doseq [kind kinds :let [{:keys [shows] :as world} (ordered/by-look kind) walk (@#'rules-by-look-test/walked-by-chance kind 1 256) {:keys [held] :as state} (through (assoc frames/nothing :next-fit (count walk)) world walk)
                           [_ half] (@#'rules-by-look-test/half-by-chance kind) others (into #{} (keep (fn [[shown look]] (when (= half (first shown)) look))) (looks-of state world walk))]]
    (testing kind
      (is (seq held)) (is (seq others))
      (is (= [] (filter #(and (not (rules/everywhere? %)) (some others (:guard %))) (mapcat topology/rules-of held)))))))

(deftest a-sense-that-is-new-leaves-what-goes-by-a-look
  (let [[world walk state] (learned :algebra) [signal at] [:less (dec (second (peek walk)))]
        now (:state (frames/observe-transition (assoc state :next-fit 1000000) {:signal signal :shows {:shows (sensed world at) :more (walks/pattern :new)}} {}))]
    (is (= [(count (ordered/places world))] (frames/outline now)))
    (is (= [(topology/says (truth-as-seen :algebra now walk))] (map topology/says (:held now))))))

(deftest what-goes-by-a-look-is-not-held-if-links-are-cheaper
  ;; by chance the agent stayed among eight numbers. That the other one of a pair comes there is true, but takes more to say than it saves
  (let [world (:algebra ordered/by-look) walk (walks/wandered world 2 128) state (through (assoc frames/nothing :next-fit 128) world walk) in-all (fn [known] (double (first (@#'filing/with-rules (assoc state :others []) nil [known] nil))))]
    (is (= 8 (count (distinct (map second walk)))))
    (is (not-any? topology/guarded? (:held state)))
    (is (< (in-all (first (:held state))) (in-all (truth-as-seen :algebra state walk))))))
