(ns holon.columns.guarded-test
  "What a signal does may go by what its place shows. The engine learns that from a walk, tells by it
  what comes where nothing was tried yet, and holds none of it where links are cheaper."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-generative :as generative] [holon.columns.frame-inference :as inference] [holon.columns.frame-memory :as memory]
            [holon.columns.looks :as looks]
            [holon.columns.ordered :as ordered]
            [holon.columns.place-rules :as place]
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
      (doseq [[moment to] (take-nth 4 moments)
              :let [target (frames/place-ref state (first (keep-indexed (fn [i [_ at]] (when (= at to) i)) walk)))
                    from-ref (frames/place-ref state moment)]]
        (is (= target (:to (first (filter (comp #{signal} :signal) (frames/guarded-links state moment))))) "by the likeliest of the rules that hold there")
        (is (= target (frames/place-ref state [(first from-ref) [(peek from-ref) [signal]]])) "a way using a guarded signal resolves by what its place shows"))
      (testing "and on the map"
        (let [{:keys [here ways]} (frames/ways state) by (into {} (map (fn [[from signal to]] [[from signal] to])) ways)
              called (loop [[at & more] [(second (peek walk))] called {(second (peek walk)) here}]
                       (if (nil? at) called (let [new (into {} (for [[[from signal] to] by :when (= from (called at)) :let [there (leads at signal)] :when (and (not= there at) (not (called there)))] [there to]))] (recur (into (vec more) (keys new)) (into called new)))))]
          (is (= (count (ordered/places world)) (count called) (count (distinct (vals called)))))
          (is (= [] (for [[[from given] to] by [at name] called :when (and (= name from) (not= to (called (leads at given))))] [at given to]))))))))

(deftest what-goes-by-a-look-is-a-link-with-the-others
  ;; with look 1 the rules tell where a signal leads, with look 2 it is a link. What usually comes of the one says nothing of the other
  (doseq [[a b x there] [[:east :west :follow [:west]] [:more :less :other-one [:less]]]]
    (testing x
      (let [rules (topology/by-rules nil (concat (rules/back [a b]) [(rules/same [x] [a] #{1})]) 3000) state {:rules rules :looks {:looks {0 nil 1 nil 2 nil}} :usual (reduce (fn [usual [row out n]] (nth (iterate #(place/noted % rules row out) usual) n)) {} [[[1 x] :step 6] [[2 x] [:to 7 there] 3] [[2 x] 2 5]])}
            likely (fn [look out] (place/anywhere state [look x] out)) sum (fn [look] (+ (likely look look) (likely look :step) (* 3.0 (likely look (if (= look 0) 1 0)))))]
        (is (= {x {:step 6} [x] {:link 3 :same 5}} (:usual state)))
        (is (= (:usual state) (place/usual-of (:usual state) rules {[1 x] {} [2 x] {}})))
        (is (= [[x] [[x]]] (map #(keys (place/usual-of (:usual state) rules {[% x] {}})) [1 2])))
        (is (< 0.8 (likely 1 :step)))
        (is (< 0.5 (likely 2 2)))
        (doseq [look [0 1 2]] (is (< (abs (- 1.0 (sum look))) 1.0e-9) "one of them comes"))
        (is (= [1.0 0.0 0.0 1.0] (map (fn [[look out]] (@#'place/how state [look x] out)) [[2 [:to 7 there]] [2 :step] [0 :step] [0 [:to 7 there]]])))
        (is (< 0.8 (@#'place/how state [1 x] :step)))
        (is (= [0.25 0.75 0.75] (map #(@#'place/goes-along state {:along {true 0.25 false 0.75}} [% x]) [1 2 [:other x]])))))))

(def ^:private half-known
  "The states along a walk of an agent that knows from the start what holds with the first half of the looks, and is not to look for more, and the signal that goes by these."
  (memoize (fn [kind]
             (let [[one half] (@#'rules-by-look-test/half-by-chance kind) world (ordered/by-look kind) walk (ordered/explored world) [_ _ seen] (learned kind) looks (looks-of seen world walk)
                   rules (remove (fn [{:keys [guard]}] (and (not= :all guard) (some (comp #{half} first) guard))) (topology/rules-of (@#'rules-by-look-test/true-by-look kind)))
                   known (ruled/known-to (proposals/with-looks (topology/by-rules nil rules 3000) #(into #{} (keep looks) %)))]
               [(vec (rest (reductions (fn [state [signal at]] (frames/observe state signal (sensed world at))) (assoc known :again 1000000) walk))) one]))))

(deftest what-a-signal-usually-does-is-learned-apart-where-it-is-a-link
  (doseq [kind kinds :let [[states one] (half-known kind) {:keys [usual]} (peek states) all (fn [counts] (reduce + 0 (vals counts)))]]
    (testing kind
      (is (< 5 (all (usual one))) "with the looks that the rules tell of. It may lead elsewhere than they say")
      (is (< 5 (all (usual [one]))) "and with the others")
      (is (nil? (:step (usual [one]))) "it is a link"))))

(deftest what-is-foretold-of-a-link-with-some-looks-is-what-it-costs
  ;; whoever asks how likely something is, all go by the same: whether the rules name the signal with the look that is shown
  (doseq [kind kinds :let [[states one] (half-known kind) other (first (remove #{one} (:signals (ordered/by-look kind))))] moment [20 45 70] signal [one other]
          :let [state (states moment) all (keys (:looks (:looks state))) {:keys [hypotheses]} (frames/generative-step state (frames/place-belief state) signal {})]]
    (testing [kind moment signal]
      (is (< (abs (- 1.0 (reduce + (map :weight hypotheses)))) 1.0e-6))
      (is (= [] (for [look (conj (vec all) :never-met)
                      :let [comes (Math/exp (:log-likelihood (frames/observe-transition state {:signal signal :shows {:look (if (= :never-met look) (walks/pattern :never-met) (looks/pattern (:looks state) look))}} {}))) [named open] (walks/look-told state hypotheses all look)]
                      :when (not (<= (- named 1.0e-6) comes (+ named open 1.0e-6)))] [look named comes open]))))))

(deftest what-goes-by-a-look-is-not-known-where-that-is-not
  (doseq [kind kinds :let [signal (by-look kind)] :let [[world walk {:keys [guesses] :as state}] (learned kind) {:keys [frame at] :as guess} (apply min-key :cost guesses) here [frame at] state (@#'inference/asking state)
                         to (fn [supposed] (first (@#'inference/step-to state (assoc guess :supposed (if supposed {here [supposed 1 []]} {})) signal))) looks (vals (looks-of state world walk))]]
    (testing kind
      (is (= #{true} (set (map (comp vector? to) looks))) "each look that was met tells where it leads")
      (is (= 2 (count (distinct (map to looks)))) "to one of two places")
      (is (= (to (get-in guess [:last here])) (to nil)) "it goes by what is seen there")
      (is (= (map to looks) (map #(topology/leads (@#'inference/as-shown state guess frame {at #{%}}) at signal) looks)) "or by what it is said to have shown at another time")
      (is (= [:unknown :unknown] (map to [:other {:shows 0}])) "but if it is one that was never met, nobody knows")
      (let [rules (@#'memory/rules-of state (:frame guess))
            shift (first (topology/origins rules (:at guess) (:at guess) [(:at guess)]))
            shifted (assoc-in (assoc guess :supposed {here [:other 1 []]}) [:pieces (dec (count (:pieces guess))) 2] shift)]
        (is (= [:unknown :unknown] (@#'inference/step-to state shifted signal)) "unknown stays unknown on a shifted piece too")))))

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

(deftest standing-and-filing-also-go-by-what-is-shown
  ;; guess-cost, dearer, rules-there, and in-frame all pass (topology/naming rules) so standing costs keep :with-looks
  (doseq [[a b x] [[:east :west :follow] [:more :less :other-one]]]
    (testing x
      (let [rules (topology/by-rules nil (concat (rules/back [a b]) [(rules/same [x] [a] #{1})]) 3000)
            usual {x {:step 20} [x] {:same 20}}
            rows {[nil ::place/first] {2 1} [2 x] {2 1}}
            state (@#'inference/asking (assoc frames/nothing :rulesets [rules] :looks {:looks {0 nil 1 nil 2 nil}} :usual usual :before {:memory (memory/none) :usual usual :cost 0.0}))
            place [[:new 0 0] [0 0]]
            guess {:frame [:new 0 0] :at [0 0] :own [0 0] :pieces [[[:new 0 0] {} nil]] :rows {place rows} :last {place 2} :usual usual :said {} :foretold {}}
            base-rows {[nil ::place/first] {2 1}}]
        (is (< (- (@#'inference/guess-cost state guess place rows)
                  (@#'inference/guess-cost state guess place base-rows)) 0.5) "guess-cost uses [x] for unguarded look 2")
        (is (< (double ((@#'inference/dearer state (assoc-in guess [:rows place] base-rows) place [2 x]) 2 nil)) 0.5) "dearer uses [x] for unguarded look 2")
        (let [seen (atom nil)]
          ((memory/in-frame (assoc state :rules rules) (fn [names _ _] (reset! seen names) 0.0)) (:memory state) :new {[0 0] rows} nil)
          (is (= (topology/naming rules) @seen) "in-frame passes full naming with :with-looks"))
        (let [seen (atom nil)
              rows' {[nil ::place/first] {2 1} [2 x] {0 1}}
              mem (assoc (:memory state) :frames {0 {:table {[0 0] rows'} :rules rules :size {:met 1} :looks {[0 0] #{2 0}}}})
              st (assoc (@#'inference/asking (assoc frames/nothing :rulesets [rules] :memory mem :looks {:looks {0 nil 1 nil 2 nil}} :usual usual :before {:memory mem :usual usual :cost 0.0}))
                        :nats (fn [names _ _] (reset! seen names) 0.0))
              g (assoc guess :frame 0 :rows {[0 [0 0]] rows'} :last {[0 [0 0]] 2})
              rs (vec (@#'generative/rules-there st g [0 [0 0]] #{x}))]
          (is (seq rs))
          (doseq [r rs] (when-let [w (:weight r)] @w))
          (is (= (topology/naming rules) @seen) "rules-there passes full naming with :with-looks"))))))
