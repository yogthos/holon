(ns holon.columns.any-topology-test
  "A frame may be of any kind that rules can say: with more axes than a room has,
  closed in itself, where the order of signals matters, or where some can never be
  undone. Its rules are given here, and the agent goes about in it as in any other."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [holon.columns.algebra-test :as algebra-test]
            [holon.columns.grid-compiler]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-inference :as inference]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]))

(defn- undo "Two signals that undo each other." [a b] [[[a b] []] [[b a] []]])
(defn- swap "Their order does not matter." [a b] [[[a b] [b a]]])
(defn- of [pairs] (topology/by-rules nil (map (fn [[left right]] {:left left :right right :provenance #{[left right]}}) pairs) 3000))
(defn- cells [& sizes] (set (reduce (fn [all size] (for [at all x (range size)] (conj at x))) [[]] sizes)))
(defn- within "What leads out of these places changes nothing." [places go] (fn [at signal] (let [to (go at signal)] (if (places to) to at))))
(defn- by [moves] (fn [at signal] (mapv + at (moves signal))))

(def ^:private four {:a [1 0 0 0] :b [-1 0 0 0] :c [0 1 0 0] :d [0 -1 0 0] :e [0 0 1 0] :f [0 0 -1 0] :g [0 0 0 1] :h [0 0 0 -1]})
(def ^:private letters {:times-x [1 0] :over-x [-1 0] :times-y [0 1] :over-y [0 -1]})
(def ^:private plane (concat (undo :a :b) (undo :c :d) (swap :a :c)))

(def ^:private worlds
  {"four axes"
   {:from [0 0 0 0] :signals (vec (sort (keys four))) :leads (within (cells 3 2 2 2) (by four))
    :rules (concat (mapcat (partial apply undo) [[:a :b] [:c :d] [:e :f] [:g :h]]) (for [[[a & _] & more] [[[:a] [:c] [:e] [:g]] [[:c] [:e] [:g]] [[:e] [:g]]] [b] more] [[a b] [b a]]))}
   "a ring" {:from 0 :signals [:on :back] :leads (fn [at signal] (mod (+ at (case signal :on 1 :back -1)) 5)) :rules (concat (undo :on :back) [[(vec (repeat 5 :on)) []]])}
   "a ring with a gate, that leads through it one way only"
   {:from 0 :signals [:on :back] :leads (fn [at signal] (if (= [at signal] [3 :back]) 3 (mod (+ at (case signal :on 1 :back -1)) 9))) :rules (concat (undo :on :back) [[(vec (repeat 9 :on)) []]])}
   "closed in two directions"
   {:from [0 0] :signals [:a :b :c :d] :leads (fn [at signal] (mapv mod ((by {:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]}) at signal) [4 3])) :rules (concat plane [[[:a :a :a :a] []] [[:c :c :c] []]])}
   "one that turns by a quarter, and goes on ahead"
   {:from [[0 0] 0] :signals [:on :back :turn]
    :leads (fn [[at facing] signal] (let [ahead ([[1 0] [0 1] [-1 0] [0 -1]] facing)] (if (= signal :turn) [at (mod (inc facing) 4)] [(let [to (mapv (if (= signal :on) + -) at ahead)] (if ((cells 3 3) to) to at)) facing])))
    :rules (concat (undo :on :back) [[[:turn :turn :turn :turn] []] [[:turn :turn :on] [:back :turn :turn]] [[:turn :on :turn :turn :turn :on] [:on :turn :on :turn :turn :turn]]])}
   "all orders of three letters"
   {:from [:x :y :z] :signals [:first-two :round] :leads (fn [[a b c] signal] (case signal :first-two [b a c] :round [b c a])) :rules [[[:first-two :first-two] []] [[:round :round :round] []] [[:first-two :round :first-two :round] []]]}
   "powers, and one signal that makes a one of all"
   {:from [0 0] :signals (conj (vec (sort (keys letters))) :clear) :leads (fn [at signal] (if (= signal :clear) [0 0] ((within (cells 3 3) (by letters)) at signal)))
    :rules (concat (undo :times-x :over-x) (undo :times-y :over-y) (swap :times-x :times-y) (for [signal (conj (keys letters) :clear)] [[signal :clear] [:clear]]))}
   "what is only ever added to, until all is taken away"
   {:from [0 0] :signals [:add-a :add-b :empty] :leads (fn [at signal] (if (= signal :empty) [0 0] ((within (cells 4 4) (by {:add-a [1 0] :add-b [0 1]})) at signal)))
    :rules (concat (swap :add-a :add-b) (for [signal [:add-a :add-b :empty]] [[signal :empty] [:empty]]))}
   "statements that are rewritten"
   (let [{:keys [from step rules]} @#'algebra-test/rewriting]
     {:from from :signals rules :leads step
      :rules (concat (undo :expand :collect) [[[:swap :swap] []] [[:inside :inside] []]] (swap :swap :inside) [[[:expand :swap] [:inside :expand]]])})})

(defn- reached "All places there are." [{:keys [from signals leads]}] (loop [seen #{from} [at & more] [from]] (if (nil? at) seen (let [on (remove seen (distinct (map (partial leads at) signals)))] (recur (into seen on) (into (vec more) on))))))
(defn- gone "Where a way leads if each signal of it leads somewhere, else nil." [{:keys [leads]} from way] (reduce (fn [at signal] (let [to (leads at signal)] (if (= to at) (reduced nil) to))) from way))

(deftest the-rules-that-are-given-are-true
  (doseq [[what {:keys [rules] :as world}] worlds [u v] rules]
    (is (every? (fn [at] (let [ends (map (partial gone world at) [u v])] (or (some nil? ends) (apply = ends)))) (reached world)) [what u v])))

(def ^:private walked (memoize (fn [what steps & [seed]] (let [{:keys [rules] :as world} (worlds what) walk (walks/wandered world (or seed 1) steps)] [walk (walks/lived (ruled/known-to (of rules)) walk)]))))
(defn- ats "Where the best guess has the agent at each moment." [{:keys [guesses] :as state} walk] (mapv #(@#'inference/was-at state (first guesses) %) (range (count walk))))

(def ^:private held-twice
  "Here a signal leads to one place from everywhere, and the agent began there. That
  these are one is no rule, so what it knows from before it does not know of the places
  it comes to later."
  #{"powers, and one signal that makes a one of all" "what is only ever added to, until all is taken away"})

(deftest each-place-is-one-place-of-one-frame
  (doseq [what (remove held-twice (keys worlds))]
    (testing what
      (let [[walk state] (walked what 150) at-of (map vector (map second walk) (ats state walk))]
        (is (= 1 (count (distinct (map (comp first second) at-of)))) "one frame")
        (is (= (count (distinct (map first at-of))) (count (distinct (map second at-of))) (count (distinct at-of))) "as many places as there are")))))

(deftest what-was-never-tried-there-is-known
  (doseq [[what {:keys [signals] :as world}] worlds]
    (testing what
      ;; as many steps as there are ways, up to a point: then about a third was not tried yet
      (let [said (frequencies (mapcat (fn [seed] (let [[walk state] (walked what (min 90 (* (count (reached world)) (count signals))) seed)] (map peek (walks/never-tried world walk state)))) [1 2 3]))]
        (println " " what said)
        (is (nil? (:wrong said)) "no place is named that it does not lead to")
        (is (pos? (get said :right 0)))
        ;; along four axes nearly every second signal leads out of the frame, so that it does is the likelier guess
        (when-not (or (held-twice what) (= "four axes" what)) (is (< (+ (get said :stays 0) (get said :unsure 0)) (get said :right 0))))))))

(deftest a-frame-with-such-rules-is-less-surprising-than-links-alone
  (doseq [what (keys worlds)]
    (testing what
      (let [[walk {:keys [surprise]}] (walked what 150) by-links (walks/lived (ruled/known-to ruled/links-only) walk)]
        (is (< surprise (:surprise by-links)) (str surprise " against " (:surprise by-links)))))))

;; ------------------------------------------------------- places by words or by coordinates

(defn- in-words "The same rules, without coordinates for what they allow to have some." [known] (with-redefs-fn {(ns-resolve 'holon.columns.grid-compiler 'commuting) (constantly {:known #{} :undone #{}})} #(topology/by-rules nil (map (fn [rule] (dissoc rule :frame-id)) (topology/rules-of known)) 3000)))

(deftest by-coordinates-or-by-words-the-world-is-the-same
  (doseq [what ["four axes" "a ring" "closed in two directions"]]
    (testing what
      (let [{:keys [rules] :as world} (worlds what) known (of rules) [walk state] (walked what 100) other (walks/lived (ruled/known-to (in-words known)) walk)]
        (is (seq (:moves (topology/grid known)))) (is (= {} (topology/grid (in-words known))))
        (is (< (abs (- (:surprise state) (:surprise other))) 0.01) "of guesses that cost the same, which are the last to be kept is not told") (is (= (frames/outline state) (frames/outline other)))
        (is (= (count (distinct (ats state walk))) (count (distinct (ats other walk))) (count (distinct (map vector (ats state walk) (ats other walk))))))
        (is (= (map peek (walks/never-tried world walk state)) (map peek (walks/never-tried world walk other)))))))
  (testing "if none is left out it is exactly the same"
    (doseq [[what steps] {"a ring" 30 "closed in two directions" 12}]
      (let [{:keys [rules] :as world} (worlds what) known (of rules) walk (walks/wandered world 1 steps)
            [state other] (map (fn [known] (reductions (fn [state [signal at]] (frames/observe state signal (walks/pattern at))) (assoc (ruled/known-to known) :most 1000000) walk)) [known (in-words known)])]
        (is (every? (fn [[a b]] (< (abs (- (:surprise a) (:surprise b))) 1.0e-9)) (map vector state other)) what)
        (is (= (map (comp count :guesses) state) (map (comp count :guesses) other)) what))))
  (testing "one that lies in another one"
    (let [moves {:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} known (ruled/by-moves moves) table (cells 3 3) world (fn [see places from] {:from from :signals [:a :b :c :d] :leads (within places (by moves)) :see see})
          alone (map (fn [[signal at]] [signal [:table at]]) (walks/wandered (world nil table [0 0]) 1 60)) hall (map (fn [[signal [x y :as at]]] [signal (if (table [(- x 2) (- y 1)]) [:table [(- x 2) (- y 1)]] [:hall at])]) (walks/wandered (world nil (cells 6 5) [0 0]) 2 150))
          [state other] (map (fn [known] (walks/lived (ruled/known-to known) (concat alone hall))) [known (in-words known)])
          where (fn [state known] (set (for [{:keys [at likely]} (frames/parts state) :when (< 0.5 likely)] (reduce (fn [at signal] (mapv + at (moves signal))) [0 0] (topology/way known at)))))]
      (is (< (abs (- (:surprise state) (:surprise other))) 0.01))
      (is (= #{[2 1] [-2 -1]} (where state known) (where other (in-words known))) "and it lies at the same place"))))

;; ------------------------------------------------------ signals by any name

(def ^:private rooms "Two rooms of which each shows some looks of the other. :e leads from one to the other."
  (let [walk (by {:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]}) looks {[0 [0 2]] :lamp [1 [0 0]] :lamp [0 [2 0]] :chair [1 [1 1]] :chair}]
    {:from [0 [0 0]] :signals [:a :b :c :d :e] :see (fn [at] (looks at at))
     :leads (fn [[id at] signal] (if (= signal :e) (get {[0 [1 1]] [1 [1 2]] [1 [1 2]] [0 [1 1]]} [id at] [id at]) [id ((within (cells 3 3) walk) at signal)]))}))

(deftest what-signals-are-called-is-no-matter
  ;; also if a name is one that the engine has a use for itself, or if they are not of one kind
  (let [walk (map (fn [[signal at]] [signal ((:see rooms) at)]) (walks/wandered rooms 3 140)) told (fn [names] (let [state (walks/lived frames/nothing (map (fn [[signal at]] [(get names signal) at]) walk))] [(:surprise state) (frames/outline state) (count (:held state)) (map #(count (:names %)) (vals (frames/rulesets state)))]))
        [surprise & more] (told (zipmap [:a :b :c :d :e] [:a :b :c :d :e]))]
    (is (= 1 (second more)) "rules were found")
    (doseq [names [[:first :left :step :out :to] [1 "b" :c 'd [:e 2]] [::frames/one ::frames/two :same :link :met]] :let [[other & others] (told (zipmap [:a :b :c :d :e] names))]]
      (testing names
        (is (= more others))
        (is (< (abs (- surprise other)) 0.01) [surprise other])))))

;; ----------------------------------------------- a rule that is taken back

(defn- by-value "All of a state, and of its rules what they say: how they were found out is no matter." [state]
  (walk/prewalk (fn [x] (if (and (map? x) (contains? x :normal-forms)) [:says (topology/whose x) (set (map #(select-keys % [:frame-id :guard :left :right]) (topology/rules-of x))) (:shape x) (:names x) (:undone x) (:closed x)] x)) state))

(defn- as-had "All gone through again with these rules. What is known of how much is in doubt, as `by` has it, is known from the start." [state known by] (@#'filing/lived (update state :memory merge (select-keys (:memory by) [:alike :along :doubts :news])) [known] true))
(defn- places-of "The places where the agent has been, by the best guess." [state] (set (mapcat val (:places (first (:guesses state))))))

(deftest a-rule-that-is-taken-back-leaves-nothing-behind
  (walks/never-wrong (fn []
  ;; with one more rule places become one, or are called otherwise. All comes from what was sensed, so without it all is as it was
  (doseq [[what name pairs [left right :as more]] [["places become one" "a ring" (undo :on :back) [(vec (repeat 5 :on)) []]]
                                                   ["and by words" "all orders of three letters" [[[:first-two :first-two] []] [[:round :round :round] []]] [[:first-two :round :first-two :round] []]]
                                                   ["words become coordinates" "closed in two directions" (concat (undo :a :b) (undo :c :d) [[[:a :a :a :a] []] [[:c :c :c] []]]) [[:a :c] [:c :a]]]
                                                   ["a rule that is wrong" "a ring" (undo :on :back) [[:on :on :on] []]]
                                                   ["and by words" "statements that are rewritten" (undo :expand :collect) [[:swap] []]]]]
    (testing (str what ", " name)
      (let [known (of pairs) one-more (topology/with-rule known {:left left :right right :provenance #{more}} 3000) back (topology/without one-more more 3000)
            walk (walks/wandered (worlds name) 1 40) start (assoc (walks/lived (ruled/known-to known) walk) :most 16) before (as-had start known start) with (as-had before one-more before) after (as-had with back start)
            told (juxt :guesses :best :here :trail :log :surprise :hindsight frames/links frames/ways frames/outline)]
        (is (= (map (partial take 3) (:log before)) (map (partial take 3) (:log with))) "what was sensed is no matter of rules")
        (is (not= (places-of before) (places-of with)) "with it the places are others")
        (is (= (map by-value (told before)) (map by-value (told after))) "where the agent is, where ways lead, and what all of it costs")
        (is (= (by-value before) (by-value after)) "and all else")
        ;; gone on from what was in doubt with that rule, it takes a little more or less this once. What is in doubt by then is what it is without, and so is all if it is asked again
        (let [on (as-had with back with) [once-more on-once-more] [(as-had before known before) (as-had on back on)] near? (fn [a b] (< (abs (- (double a) (double b))) 1.0e-6)) in-doubt (fn [{:keys [memory]}] (into [(:alike memory)] (concat (vals (:along memory)) (:doubts memory) (mapcat val (:news memory)))))]
          (is (every? true? (map near? (in-doubt before) (in-doubt on))))
          (is (near? (:surprise once-more) (:surprise on-once-more)))
          (is (apply = (map #(select-keys (first (:guesses %)) [:frame :at :pieces :rows :places]) [before on on-once-more])) "the agent is where it was")
          (is (apply = (map (fn [state] (let [{[_ at] :here ways :ways} (frames/ways state)] [at (set (map (fn [[[_ at] signal [_ to]]] [at signal to]) ways))])) [before on on-once-more])) "and ways lead where they led"))))))))

(deftest rules-that-do-not-pay-are-dropped-as-if-they-had-never-been-there
  (doseq [[name more] {"a ring" [[:on :on :on] []] "statements that are rewritten" [[:expand :swap] [:swap :expand]]}]
    (testing name
      (let [[left right] more wrong (of [[left right]]) walk (walks/wandered (worlds name) 1 40) state (walks/lived (assoc frames/nothing :next-fit 1000000) walk) again (fn [held] (@#'filing/again (assoc state :held held)))
            [never dropped] [(again []) (again [wrong])]]
        (is (not-any? #(= (:shape wrong) (:shape %)) (concat (:held dropped) (vals (frames/rulesets dropped)))))
        (is (= (by-value never) (by-value dropped)))))))

(deftest rules-that-hold-and-do-not-pay-are-dropped-too
  ;; a frame has them if that takes nothing, as they save something there. But after a short walk that is less than what it took to say them
  (doseq [name ["a ring" "four axes" "closed in two directions"]]
    (testing name
      (let [{:keys [rules] :as world} (worlds name) known (of rules) walk (walks/wandered world 1 32) state (walks/lived (assoc frames/nothing :next-fit 1000000) walk) again (fn [held asked] (@#'filing/again (assoc state :held held :asked asked)))
            [never dropped] (map #(again % (:asked state)) [[] [known]])]
        (is (contains? (@#'filing/in-use (@#'filing/lived state [ruled/links-only known] true)) (:shape known)))
        (is (= [] (:held dropped)))
        (is (= (by-value never) (by-value dropped)))
        (is (= [known] (:held (again [known] (assoc (:asked state) :rules 0 :readings 0)))) "unless nobody is to ask")))))
