(ns holon.columns.frame-topology-test
  "Where signals lead and how one frame lies in another, in frames of any kind: what
  the rules give coordinates for, and what they do not."
  (:require [clojure.edn :as edn]
            [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.grid-compiler :as compiler]
            [holon.rng :as rng]))

(def ^:private plenty 3000)
(defn- undo [a b] [[[a b] []] [[b a] []]])
(defn- swap [a b] [[[a b] [b a]]])
(defn- of "The rules of a frame, [[left right] ..]." [pairs] (topology/by-rules :here (map (fn [[left right]] {:left left :right right :provenance #{[left right]}}) pairs) plenty))
(defn- where-shown "A frame with rules that hold in some places only, [[left right looks] ..], next to others." [pairs guarded]
  (topology/by-rules :here (concat (map (fn [[left right]] {:left left :right right :provenance #{[left right]}}) pairs) (map (fn [[left right looks :as rule]] {:left left :right right :guard looks :provenance #{rule}}) guarded)) plenty))
(defn- gone "Where a way leads." [known way] (reduce #(topology/leads known %1 %2) (topology/origin known) way))
(defn- ways "All words of these signals up to a length." [signals most] (vec (mapcat identity (take (inc most) (iterate (fn [some] (for [w some s signals] (conj w s))) [[]])))))

(def ^:private plane (concat (undo :a :b) (undo :c :d) (swap :a :c)))
(def ^:private four-axes (let [axes [[:a :b] [:c :d] [:e :f] [:g :h]]] (concat (mapcat (partial apply undo) axes) (for [[[a] & more] (take 3 (iterate rest axes)) [b] more] [[a b] [b a]]))))
(def ^:private torus (concat plane [[[:a :a :a :a] []] [[:c :c :c] []]]))
(def ^:private turning "To go on, and to turn by a quarter: what comes first matters." (concat (undo :on :back) [[[:turn :turn :turn :turn] []] [[:turn :turn :on] [:back :turn :turn]] [[:turn :on :turn :turn :turn :on] [:on :turn :on :turn :turn :turn]]]))
(def ^:private clearing "One more signal that leads to the same place from everywhere." (concat plane (for [s [:a :b :c :d :clear]] [[s :clear] [:clear]])))
(def ^:private rewriting (concat (undo :expand :collect) [[[:swap :swap] []] [[:inside :inside] []]] (swap :swap :inside) [[[:expand :swap] [:inside :expand]]]))

;; ------------------------------------------------------------------ places

(deftest a-place-is-what-the-rules-make-of-the-way-there
  (testing "four axes"
    (let [known (of four-axes) moves {:a [1 0 0 0] :b [-1 0 0 0] :c [0 1 0 0] :d [0 -1 0 0] :e [0 0 1 0] :f [0 0 -1 0] :g [0 0 0 1] :h [0 0 0 -1]} some (ways (vec (keys moves)) 3)]
      (is (= (map (partial gone known) some) (map (fn [way] (reduce #(mapv + %1 (moves %2)) [0 0 0 0] way)) some)))))
  (testing "a ring, and one round in two directions"
    (let [ring (of (concat (undo :a :b) [[[:a :a :a] []]])) known (of torus)]
      (is (= (gone ring []) (gone ring [:a :a :a]) (gone ring [:b :b :b])))
      (is (= 3 (count (distinct (map (partial gone ring) [[] [:a] [:b]])))) "but no signal leads nowhere")
      (is (= 12 (count (distinct (map (partial gone known) (ways [:a :b :c :d] 5))))) "four times three places")
      (is (= (gone known [:a :c]) (gone known [:b :b :b :d :d])))))
  (testing "where the order matters"
    (let [known (of turning)]
      (is (not= (gone known [:on :turn]) (gone known [:turn :on])))
      (is (= (gone known []) (gone known [:on :turn :turn :on :turn :turn])) "there, turn round, and back")
      (is (= (gone known []) (gone known (take 8 (cycle [:on :turn])))) "four times on and to the side")))
  (testing "what can not be undone"
    (let [known (of clearing)] (is (= (gone known [:clear]) (gone known [:a :a :c :clear]) (gone known [:a :clear :c :clear]))) (is (= (gone known [:clear :a]) (gone known [:c :clear :c :a :d]))) (is (not= (gone known []) (gone known [:clear])))))
  (testing "no rule names it, so it is a link" (is (nil? (topology/leads (of plane) [0 0] :door)))))

(deftest what-leads-nowhere-by-the-rules-is-a-link
  ;; one that changed nothing was no step, so rules that make a signal lead nowhere do not tell where it leads, with coordinates or without
  (doseq [[what pairs on] [["by itself" [[[:x] []]] #{}] ["by what follows" [[[:x :x] []] [[:x :x :x] []]] #{}] ["beside a plane" (conj (vec plane) [[:x] []]) #{:a :b :c :d}] ["on it" (conj (vec plane) [[:a :a] [:a]]) #{:c :d}]
                           ["beside what has no coordinates" (conj (vec turning) [[:x] []]) #{:on :back :turn}] ["among these" (conj (vec clearing) [[:a :a] [:a]]) #{:c :d :clear}]]
          :let [known (of pairs)]]
    (testing what
      (is (= on (:names known)))
      (is (= on (set (filter #(topology/leads known (topology/origin known) %) (distinct (flatten pairs)))))))))

(deftest what-follows-from-other-rules-names-no-signal
  ;; that :a and :b lead back says all that [:a :b :x] = [:x] does, whatever :x is. So nothing is told of :x: it is a link, as if nobody had said that,
  ;; the others keep their coordinates, and there is no more to say
  (doseq [[what pairs more] [["a line" (undo :a :b) [[[:a :b :x] [:x]]]] ["a plane" plane [[[:x :b :a] [:x]] [[:x :a :c] [:x :c :a]]]] ["to turn and go on" turning [[[:x :on :back] [:x]]]] ["one that does it alone" plane [[[:x :x] [:x :x]]]]
                             ["to add and to take off" (undo :add :take-off) [[[:empty :add :take-off] [:empty]]]] ["factors" (concat (undo :times-2 :over-2) (undo :times-3 :over-3) (swap :times-2 :times-3)) [[[:negate :times-2 :times-3] [:negate :times-3 :times-2]]]]
                             ["statements" rewriting [[[:x :expand :swap] [:x :inside :expand]] [[:y :x :swap :swap] [:y :x]]]] ["nothing" [] [[[:x :y] [:x :y]]]]]
          :let [known (of pairs) others (remove (:names known) (distinct (flatten more)))]
          [how with] {"at last" (of (concat pairs more)) "at first" (of (concat more pairs)) "one after the other" (reduce #(topology/with-rule %1 {:left (first %2) :right (second %2) :provenance #{%2}} plenty) (of more) pairs)}]
    (testing [what how]
      (is (seq others))
      (is (= (:names known) (:names with)))
      (is (= (repeat (count others) nil) (map #(topology/leads with (topology/origin with) %) others)))
      (when (:complete? known) (is (topology/same? known with)))
      (is (apply = (map #(count (distinct (map % (ways (vec (:names known)) 4)))) [(partial gone known) (partial gone with) (juxt (partial gone known) (partial gone with))])) "the same ways lead to one place")
      (is (= (topology/grid known) (topology/grid with)))
      (is (= (topology/says known) (topology/says with)))
      (is (= (:closed known) (:closed with)))
      (is (= (map :left (topology/rules-of known)) (filter (set (map first pairs)) (map :left (topology/rules-of with)))) "and none of the rules has it")))
  (testing "once it does not follow any more it tells something again"
    (doseq [[[a b] x] [[[:a :b] :x] [[:add :take-off] :empty]] :let [known (of (conj (vec (undo a b)) [[x a b] [x]])) less (topology/without known [[a b] []] plenty)]]
      (is (= #{a b} (:names known)))
      (is (= #{a b x} (:names less)))
      (is (= (:shape (of [[[b a] []] [[x a b] [x]]])) (:shape less)))
      (is (= [(gone less [x]) false] [(gone less [x a b]) (= (gone less []) (gone less [a b]))]))
      (is (= #{a b} (:names (topology/with-rule (topology/for-frame less :there) {:left [a b] :right [] :provenance #{:again}} plenty))) "in a frame of its own as well"))))

(deftest by-coordinates-or-by-words-it-is-the-same-place
  (doseq [[what pairs signals] [["a plane" plane [:a :b :c :d]] ["a torus" torus [:a :b :c :d]] ["swap and inside" (concat [[[:swap :swap] []] [[:inside :inside] []]] (swap :swap :inside)) [:swap :inside]]]
          ;; one more rule that has nothing to do with the others, and there are no coordinates for all
          :let [known (of pairs) words (of (conj (vec pairs) [[:x :x] []])) some (ways signals 5)]]
    (testing what
      (is (seq (:grid known))) (is (empty? (:grid words)))
      (is (= (count (distinct (map (partial gone known) some))) (count (distinct (map (partial gone words) some))) (count (distinct (map (juxt (partial gone known) (partial gone words)) some))))))))

(deftest a-frame-that-is-closed-has-so-many-places
  (doseq [[what pairs n] [["no rules" [] 1] ["a plane" plane nil] ["a tube" (concat plane [[[:c :c :c] []]]) nil] ["a torus" torus 12] ["to turn and go on" turning nil] ["to clear" clearing nil]
                          ["a ring" (concat (undo :a :b) [[(vec (repeat 7 :a)) []]]) 7] ["all orders of three" [[[:a :a] []] [[:b :b :b] []] [[:a :b :a :b] []]] 6]
                          ["two that have nothing to do with each other" [[[:a :a] []] [[:b :b] []]] nil] ["swap and inside" (concat [[[:swap :swap] []] [[:inside :inside] []]] (swap :swap :inside)) 4]
                          ["once is as good as twice" [[[:a :a] [:a]]] 2] ["never undone" (swap :a :b) nil] ["statements" rewriting nil] ["a longer ring" (concat (undo :a :b) [[(vec (repeat 60 :a)) []]]) 60]]
          :let [known (of pairs)]]
    (testing what
      (is (= n (:closed known)))
      (is (= [true (nil? n) (nil? n)] (map #(topology/more? known %) [0 (or n 500) (inc (or n 500))])))
      (when n (is (= n (count (distinct (map (partial gone known) (if (= n 60) (map #(vec (repeat % :a)) (range 130)) (ways (vec (:names known)) (min n 6))))))))))))

(deftest a-frame-that-was-written-down-goes-on-as-one-that-was-not
  (doseq [[what [id :as pairs]] {"a torus" torus "to turn and go on" turning "to clear" clearing "statements" rewriting} before [0 40 160]
          :let [known (topology/by-rules :here (:rules (:normal-forms (of pairs))) before) read-again (edn/read-string (pr-str known))]]
    (testing [what before]
      (is (= known read-again))
      (doseq [after [20 80 320] [how go-on] {"with one more" #(topology/with-rule % {:left [:x :x] :right [] :provenance #{:more}} after) "with one less" #(topology/without % id after)}]
        (is (= (go-on known) (go-on read-again)) [after how])))))

(deftest what-came-of-a-signal-at-a-place-counts-more-than-the-rules
  (let [frame (fn [rows] {:rules (of plane) :table {[0 0] rows}}) step (fn [rows signal] (dissoc (topology/step (frame rows) [0 0] signal {} plenty) :proof))]
    (is (= {:place [1 0] :status :moved} (step {} :a)) "by the rules")
    (is (= {:place [1 0] :status :moved} (step {[1 :a] {:step 3 1 1}} :a)) "as it did mostly")
    (is (= {:place [0 0] :status :blocked} (step {[1 :a] {1 2}} :a)) "it was a wall")
    (is (= {:place [3] :frame 7 :status :moved} (step {[1 :door] {[:to 7 [3]] 1}} :door)) "a way into another frame")
    (is (= {:place nil :status :unknown} (step {} :door)))
    (is (= #{[[:a :b] []] [[:b :a] []]} (set/intersection (:from (:proof (topology/step (frame {}) [0 0] :a {} plenty))) (set (undo :a :b)))) "which rules it rests on"))
  (testing "a rule that holds only where something is shown"
    (let [known (topology/by-rules :here [{:guard #{:door} :left [:e :e] :right []}] plenty) at (fn [shown] (dissoc (topology/step {:rules known :table {}} [:e] :e shown plenty) :proof))]
      (is (= [{:place [] :status :moved} {:place [:e :e] :status :moved} {:place nil :status :unknown}] (map at [{[] #{:door}} {[] #{:wall}} {}]))))))

;; ------------------------------------------------------ what has to be said of the rules

(defn- turns "That a word leads back, wherever in it one begins." [word] (map (fn [i] [(into (subvec word i) (subvec word 0 i)) []]) (range (count word))))
(def ^:private in-other-words
  "Frames where the order matters, or where some signals can not be undone, each by rules
  that say the same in other ways, and what has to be said of them."
  {"three in a row, and two pairs of them that change places"
   [[[[[:a :a] []] [[:b :b] []] [[:a :b :a] [:b :a :b]]]
     (concat [[[:a :a] []] [[:b :b] []]] (turns [:a :b :a :b :a :b]))
     (concat (turns [:a :b :a :b :a :b]) [[[:b :b] []] [[:a :b :a :a] [:b :a :b :a]]])]
    {:back [[:a :a] [:b :b]] :same [[[:b :a :b] [:a :b :a]]] :either 0}]
   "four, and three pairs"
   [[[[[:a :a] []] [[:b :b] []] [[:c :c] []] [[:a :c] [:c :a]] [[:a :b :a] [:b :a :b]] [[:b :c :b] [:c :b :c]]]
     (concat [[[:c :c] []] [[:b :b] []] [[:a :a] []]] (turns [:a :c :a :c]) (turns [:b :c :b :c :b :c]) (turns [:b :a :b :a :b :a]))]
    {:back [[:a :a] [:b :b] [:c :c]] :same [[[:b :a :b] [:a :b :a]] [[:c :b :c] [:b :c :b]]] :either 1}]
   "to turn by a sixth, and to turn over"
   [[(concat (turns [:t :t :t :t :t :t]) [[[:o :o] []] [[:o :t :o] [:t :t :t :t :t]]])
     (concat [[[:o :o] []]] (turns [:t :o :t :o]) (turns [:t :t :t :t :t :t]))]
    {:back [[:o :o] [:t :t :t :t :t :t]] :same [[[:t :o :t] [:o]]] :either 0}]
   "to go on, and to turn by a quarter"
   [[turning
     (concat (undo :on :back) (turns [:turn :turn :turn :turn]) (turns (vec (take 8 (cycle [:on :turn])))) [[[:turn :turn :back] [:on :turn :turn]]])]
    {:back [[:back :on] [:turn :turn :turn :turn]] :same [[[:turn :turn :back] [:on :turn :turn]] [[:turn :back :turn :back] [:on :turn :back :turn]]] :either 0}]
   "statements that are rewritten"
   [[rewriting
     (concat (undo :collect :expand) [[[:inside :inside] []] [[:swap :swap] []]] (turns [:inside :swap :inside :swap]) [[[:collect :inside] [:swap :collect]]])]
    ;; if the order of :inside and :collect did not matter either, :inside would do what :swap does, and no order would matter
    {:back [[:collect :expand] [:inside :inside] [:swap :swap]] :same [[[:inside :expand] [:expand :swap]]] :either 1}]
   "three signals that only lead back one after the other"
   [[(turns [:a :b :c]) (concat (turns [:c :a :b]) (turns [:a :b :c :a :b :c]))] {:back [] :round [[:a :b :c]] :either 0}]
   "one that clears all"
   [[(concat (undo :a :b) [[[:a :c] [:c]] [[:b :c] [:c]] [[:c :c] [:c]]]) (concat (undo :a :b) [[[:b :c] [:c]] [[:c :c] [:a :c]] [[:c :c] [:c]]])]
    {:back [[:a :b]] :same [[[:a :c] [:c]] [[:c :c] [:c]]] :either 0}]
   "twice is once"
   [[[[[:c :c] [:c]]] [[[:c :c] [:c]] [[:c :c :c] [:c]]]] {:back [] :same [[[:c :c] [:c]]] :either 0}]
   "two that do the same"
   [(for [[a c] [[:a :c] [:c :a]]] [[[a a] []] [[:b :b] []] [[a :b a] [:b a :b]] [[c] [a]]]) {:back [[:a :a] [:b :b]] :same [[[:c] [:a]] [[:b :a :b] [:a :b :a]]] :either 0}]})

(deftest it-takes-as-much-to-say-whichever-rules-led-there
  ;; what holds is said one after the other, the shortest first, and what follows from that is not said again
  (doseq [[what [all told]] in-other-words pairs all]
    (testing [what pairs]
      (is (= told (topology/says (of pairs))))))
  (testing "where no order matters it is said as before"
    ;; one that does the same as another one is undone by what undoes that
    (doseq [[pairs told] [[(concat (undo :a :b) [[[:c] [:a]]]) {:back [[:a :b] [:b :c]] :either 0}] [(concat (undo :c :b) [[[:a] [:c]]]) {:back [[:a :b] [:b :c]] :either 0}] [[] {:back [] :either 0}] [plane {:back [[:a :b] [:c :d]] :either 1}] [torus {:back [[:a :b] [:c :d] [:c :c :c] [:a :a :a :a]] :either 1}]]]
      (is (= told (topology/says (of pairs)))))))

(deftest what-has-to-be-said-is-enough
  ;; by what was said all that the rules say is known, and to say it once more takes nothing else
  (doseq [[what [[pairs]]] in-other-words :let [known (of pairs) {:keys [back round same either] :as told} (topology/says known) signals (vec (:names known)) order (for [a signals b signals :when (true? (topology/equivalent? known [a b] [b a] plenty))] [[a b] [b a]])
                                                by-that (of (concat (mapcat turns (concat back round)) same (when (pos? either) order)))]]
    (testing what
      (is (every? (fn [[u v]] (true? (topology/equivalent? by-that u v plenty))) pairs))
      (is (every? (fn [[u v]] (true? (topology/equivalent? known u v plenty))) (map (juxt :left :right) (topology/rules-of by-that))))
      (is (= told (topology/says by-that))))))

(deftest what-holds-in-some-places-only-is-said-with-what-is-shown-there
  (testing "it is said once, of all the places where it is so"
    (is (= {:back [] :guarded [[[:e :e] [] #{1 2}]] :either 0} (topology/says (where-shown [] [[[:e :e] [] #{1 2}]])) (topology/says (where-shown [] [[[:e :e] [] #{1}] [[:e :e] [] #{2}]])) (topology/says (where-shown [] [[[:e :e] [] #{2}] [[:e :e :e :e] [] #{1 2}] [[:e :e] [] #{1}]])))))
  (testing "if it holds everywhere there is nothing more to say"
    (is (= {:back [[:e :e]] :either 0} (topology/says (where-shown [[[:e :e] []]] [[[:e :e] [] #{1}] [[:e :e :e] [:e] #{2}]])))))
  (testing "all else is said as if there were no such rule"
    ;; what follows is said if it is shorter. If a a leads where c does, on a torus c leads nowhere there and a leads where b does
    (doseq [[pairs rule more] [[plane [[:a :a] [:c] #{3}]] [torus [[:a :a] [:c] #{3}] [[[:c] [] #{3}] [[:b] [:a] #{3}]]] [turning [[:turn :turn] [] #{3}]] [rewriting [[:swap :expand] [:expand] #{3}] [[[:swap] [] #{3}]]]] :let [told (topology/says (where-shown pairs [rule]))]]
      (is (= (topology/says (of pairs)) (dissoc told :guarded)))
      (is (= (or more [rule]) (:guarded told))))))

;; ---------------------------------------------------- how one lies in another

(def ^:private kinds {"a plane" [plane [:a :b :c :d]] "a torus" [torus [:a :b :c :d]] "turning" [turning [:on :back :turn]] "statements" [rewriting [:expand :collect :swap :inside]]})

(deftest a-place-lies-where-its-way-leads-from-where-the-origin-lies
  (doseq [[what [pairs signals]] kinds :let [known (of pairs) places (distinct (map (partial gone known) (ways signals 3)))] by (take 12 places)]
    (testing [what by]
      (is (every? (fn [way] (= (topology/on known (gone known way) by) (reduce #(topology/leads known %1 %2) by way))) (ways signals 2)) "the same way leads there")
      (is (every? #(= % (topology/off known (topology/on known % by) by)) places) "and back")
      (is (= (count places) (count (distinct (map #(topology/on known % by) places)))) "no two become one")
      (is (every? #(= by (topology/between known % (topology/on known % by))) places) "each place tells it")
      (is (every? (fn [more] (= (topology/on known (topology/on known (second places) by) more) (topology/on known (second places) (topology/on known by more)))) (take 5 places)) "one after the other"))))

(deftest what-can-not-be-undone-does-not-tell-where-the-origin-lies
  (let [known (of clearing) cleared (gone known [:clear :a])]
    (is (nil? (topology/between known cleared cleared)) "it lies there from wherever one comes")
    (is (= cleared (topology/on known cleared (gone known [:a]))))
    (is (= (gone known [:clear :a :c]) (topology/on known (gone known [:c]) cleared)))))

(defn- frame [pairs known-ways] (let [known (of pairs)] {:rules known :table (into {} (map (fn [way] [(gone known way) {}])) known-ways)}))
(defn- seeds [source target & ways] (into {} (map (fn [[way there]] [(gone (:rules source) way) (gone (:rules target) there)])) ways))

(deftest a-frame-lies-in-another-as-what-is-known-of-both-tells
  (let [here (frame plane (ways [:a :c] 2)) there (frame plane (ways [:a :b :c :d] 4)) at (partial gone (:rules there))]
    (testing "shifted"
      (let [{:keys [places signals complete?] :as told} (topology/align here there (seeds here there [[] [:b :c]] [[:a] [:c]] [[:c] [:b :c :c]]) plenty)]
        (is complete?) (is (= {:a :a :b :b :c :c :d :d} signals))
        (is (= (at [:a :c :c]) (topology/apply-alignment told (gone (:rules here) [:a :a :c]))) "also what is known in neither")
        (is (= (set (keys (:table here))) (set (keys places))))))
    (testing "turned by a quarter, so that signals are called otherwise there"
      (let [{:keys [signals complete?] :as told} (topology/align here there (seeds here there [[] [:a]] [[:a] [:a :c]] [[:c] []]) plenty)]
        (is complete?) (is (= {:a :c :b :d :c :b :d :a} signals))
        (is (= (at [:c :c]) (topology/apply-alignment told (gone (:rules here) [:a :a :c]))))))
    (testing "seen in a mirror"
      (is (= {:a :b :b :a :c :c :d :d} (:signals (topology/align here there (seeds here there [[] []] [[:a] [:b]] [[:c] [:c]]) plenty)))))))

(deftest what-is-not-told-stays-open
  (let [here (frame plane (ways [:a :c] 2)) there (frame plane (ways [:a :b :c :d] 4)) lies (fn [told way] (topology/apply-alignment told (gone (:rules here) way)))]
    (testing "one place tells where it lies, but not which way round"
      (let [told (topology/align here there (seeds here there [[] [:a]]) plenty)]
        (is (not (:complete? told))) (is (= [(gone (:rules there) [:a]) :unknown :unknown] (map (partial lies told) [[] [:a] [:c :c]])))
        (is (= 8 (count (topology/alignments here there (seeds here there [[] [:a]]) plenty))) "as many as a square has")))
    (testing "two on a line leave a mirror open"
      (let [told (topology/align here there (seeds here there [[] []] [[:a] [:c]]) plenty)]
        (is (not (:complete? told))) (is (= [(gone (:rules there) [:c :c]) :unknown] (map (partial lies told) [[:a :a] [:a :c]])))))
    (testing "nothing in common"
      (is (= [{} false] ((juxt :places :complete?) (topology/align here there {} plenty)))))
    (testing "what does not go together"
      (let [both (seeds here there [[] []] [[:a] [:a]] [[:c] [:c]] [[:a :a] [:c :c :c]]) all (topology/alignments here there both plenty)]
        (is (= 3 (count (:seeds (first all))))) (is (< 1 (count all)) "each stays by itself, by how much speaks for it")
        (is (not (:complete? (topology/align here there both plenty))))))))

(deftest signals-may-have-other-names-in-the-other-frame
  (let [here (frame plane (ways [:a :b :c :d] 2)) there (frame (concat (undo :up :down) (undo :in :out) (swap :up :in)) (ways [:up :in] 3))
        told (topology/align here there (seeds here there [[] [:up]] [[:a] [:up :in]] [[:c] [:up :up]]) plenty)]
    (is (= {:a :in :b :out :c :up :d :down} (:signals told)))
    (is (= (gone (:rules there) [:up :out :up]) (topology/apply-alignment told (gone (:rules here) [:b :c]))))))

(deftest a-frame-lies-only-where-its-rules-hold
  (let [ring (frame (concat (undo :a :b) [[[:a :a :a] []]]) (ways [:a] 2)) line (frame (undo :a :b) (ways [:a :b] 3)) wide (frame plane (ways [:a :c] 3))]
    (is (empty? (topology/alignments ring line {[0] [0]} plenty)) "a ring is no part of a line")
    (is (= 2 (count (topology/alignments line ring {[0] [0]} plenty))) "but a line may turn out to be one")
    (is (= #{{:a :a :b :b} {:a :c :b :d} {:a :b :b :a} {:a :d :b :c}} (set (map :signals (topology/alignments line wide {[0] [0 0]} plenty)))) "it may lie in a plane, along either axis")))

(deftest where-the-order-matters-frames-lie-in-one-another-too
  (doseq [[what [pairs signals]] (select-keys kinds ["turning" "statements"]) :let [here (frame pairs (ways signals 2)) there (frame pairs (ways signals 3)) by [(first signals) (peek signals)] known (:rules there)]]
    (testing what
      (let [pairs (map (fn [way] [way (into by way)]) [[] [(first signals)] [(peek signals)] [(second signals) (peek signals)]]) told (topology/align here there (apply seeds here there pairs) plenty)]
        (is (:complete? told)) (is (every? (fn [[a b]] (= a b)) (:signals told)))
        (is (every? (fn [way] (= (gone known (into by way)) (topology/apply-alignment told (gone (:rules here) way)))) (ways signals 2)))))))

(deftest what-lies-in-a-part-lies-in-the-whole
  (let [[small middle large] (map #(frame plane (ways [:a :b :c :d] %)) [1 2 3]) first-one (topology/align small middle (seeds small middle [[] [:a]] [[:a] [:a :c]] [[:c] []]) plenty) then (topology/align middle large (seeds middle large [[] [:c :c]] [[:a] [:c]] [[:c] [:c :c :a]]) plenty)
        both (topology/followed-by first-one then)]
    (is (every? (fn [way] (let [at (gone (:rules small) way)] (= (topology/apply-alignment both at) (topology/apply-alignment then (topology/apply-alignment first-one at))))) (ways [:a :b :c :d] 2)))
    (is (= (topology/apply-alignment then (topology/apply-alignment first-one [0 0])) (:origin both)))))

(deftest a-place-is-found-again-once-more-is-known
  ;; two ways that may lead elsewhere until a rule says that they do not. A place is only another name for the way there then
  (let [few (of (concat (undo :a :b) (undo :c :d))) more (topology/with-rule few {:left [:a :c] :right [:c :a] :provenance #{:order}} plenty) ats (map (partial gone few) [[:a :c] [:c :a]])]
    (is (apply not= ats))
    (is (apply = (map #(topology/again few more % plenty) ats)))
    (is (= (gone more [:a :c]) (topology/again few more (first ats) plenty)))
    (is (apply not= (map (partial gone (topology/without more :order plenty)) [[:a :c] [:c :a]])) "and without the rule the ways tell them apart again, not the place")))

;; ------------------------------------- what is told without a proof is the same

(deftest a-place-is-not-found-again-if-nothing-tells-where-its-way-leads-now
  ;; x was a way of its own. Now nothing is told of it, or that it moves nothing, or that it goes by what is shown there
  (let [before (of [[[:x :x] [:x]] [[:a :b] []] [[:b :a] []]]) at (gone before [:a :x]) again #(topology/again before % at plenty)]
    (is (nil? (again (of (undo :a :b)))))
    (doseq [none [[[:x] []] [[:a :x] [:a]]] :let [now (of (conj (vec (undo :a :b)) none))]] (is (= (gone now [:a]) (again now))))
    (is (= [2] (again (of (conj (vec (undo :a :b)) [[:x] [:a]])))))
    (is (nil? (again (where-shown (undo :a :b) [[[:x] [:a] #{1}]]))))))

(deftest without-a-proof-a-step-leads-to-the-same-place
  (doseq [[what [pairs signals]] (assoc kinds "clearing" [clearing [:a :b :c :d :clear]] "one way" [[[[:a :b] []]] [:a :b]]) :let [known (of pairs)] budget [plenty 3 0]]
    (testing [what budget]
      (doseq [way (ways signals 2) :let [at (gone known way)] signal (conj signals :door)
              rows [{} {[1 signal] {1 2}} {[1 signal] {2 1 1 3}} {[1 signal] {:step 2 1 1}} {[1 signal] {[:to 7 [3]] 1}} {[2 signal] {1 5}} {[1 :other] {1 5}}] shown [{} {at #{1}} {at #{1 2}}]
              :let [frame {:rules known :table {at rows}} step (topology/step frame at signal shown budget)]]
        (is (= (dissoc step :proof) (topology/went frame at signal shown budget)))
        (when (and (= plenty budget) (empty? rows)) (is (= (:place step) (topology/leads known at signal)) "and that is what the frames themselves ask")))))
  (testing "where a rule holds only as something is shown"
    (let [known (topology/by-rules :here [{:guard #{5} :left [:e :e] :right [:e] :provenance #{:door}} {:left [:a :b] :right [] :provenance #{:undone}}] plenty)]
      (doseq [way (ways [:a :b :e] 3) shown [{} {[] #{5}} {[] #{6}} {[] #{5 6}} {[:e] #{5}}] signal [:a :b :e] budget [plenty 2] :let [frame {:rules known :table {}} here (topology/way known way)]]
        (is (= (dissoc (topology/step frame here signal shown budget) :proof) (topology/went frame here signal shown budget)) [way shown signal budget])))))

(deftest what-the-budget-did-not-reach-is-no-place
  ;; to go on after turning round is to go back and turn round: what comes of the rule has to be read as well
  (let [known (of turning) at (gone known [:turn :turn]) frame {:rules known :table {}}]
    (is (= {:place nil :status :unknown} (topology/went frame at :on {} 1) (dissoc (topology/step frame at :on {} 1) :proof)))
    (is (= {:place (gone known [:back :turn :turn]) :status :moved} (topology/went frame at :on {} plenty)))
    (is (= :unknown (topology/leads known at :on 1)) "so the rules do not tell where it leads, and not that it leads nowhere")
    (is (= :unknown (topology/leads (of plane) [0 0] :a 0)) "with coordinates or without")
    (is (nil? (topology/along known at [:back :on :door])) "nor then where a way leads that goes on by a link")))

;; ------------------------------------------- where it goes by what a place shows

(def ^:private as-shown
  "x leads as its place shows: as an arrow on the floor points, to the other one of a pair of numbers, or on or round by a quarter. The last one has no coordinates."
  {"arrows on a plane" [plane [[[:x] [:a] #{1 2}] [[:x] [:c] #{3}]]]
   "the other one of a pair" [(undo :a :b) [[[:x] [:a] #{1 2}] [[:x] [:b] #{3}]]]
   "on or round" [(concat (undo :a :b) [[[:c :c :c :c] []] [[:c :c :a] [:b :c :c]] [[:c :a :c :c :c :a] [:a :c :a :c :c :c]]]) [[[:x] [:a] #{1 2}] [[:x] [:c] #{3}]]]})

(deftest where-a-signal-leads-as-its-place-shows-is-not-known-in-the-dark
  (doseq [[what [pairs guarded]] as-shown :let [known (where-shown pairs guarded) here (gone known [:a :a]) seen (fn [looks] (topology/showing known {here looks})) to (fn [looks] (topology/leads (seen looks) here :x))]]
    (testing what
      (is (topology/guarded? known))
      (is (contains? (:names known) :x) "the rules name it, so it is no link")
      (is (= (repeat 3 (gone known [:a :a :a])) (map to [#{1} #{2} #{1 2}])) "it leads there")
      (is (= (gone known (into [:a :a] (second (second guarded)))) (to #{3})) "or elsewhere, by another look")
      (is (= [:unknown :unknown :unknown :unknown] [(to nil) (to #{}) (to #{1 3}) (topology/leads known here :x)]) "but it is not known where if that is not, and nobody says that it leads nowhere")
      (is (= [(to #{1}) nil] [(topology/along (seen #{1}) here [:x]) (topology/along (seen nil) here [:x])]))
      (is (= (gone known [:a :a :a :b]) (topology/along (seen #{1}) here [:x :b])) "it is gone on from there")
      (is (= (gone known [:a]) (topology/leads (seen nil) here :b)) "all others lead where they did")
      (doseq [[shown told] {{here #{1}} {:place (to #{1}) :status :moved} {here #{1 3}} {:place nil :status :unknown} {} {:place nil :status :unknown}} :let [frame {:rules known :table {}}]]
        (is (= told (topology/went frame here :x shown plenty) (dissoc (topology/step frame here :x shown plenty) :proof)) shown))))
  (testing "where no rule tells of one like this"
    (let [[grid by-side] (for [more [[] [[[:y :y] []]]]] (where-shown (into (vec plane) more) (second (as-shown "arrows on a plane")))) told (fn [known] (let [here (gone known [:a])] (topology/leads (topology/showing known {here #{4}}) here :x)))]
      (is (= [true false] (map (comp some? :grid) [grid by-side])))
      (is (= [nil nil] (map told [grid by-side])) "it is a link there, and may lead anywhere")
      (is (= {:place nil :status :unknown} (topology/went {:rules grid :table {}} [1 0] :x {[1 0] #{4}} plenty) (dissoc (topology/step {:rules grid :table {}} [1 0] :x {[1 0] #{4}} plenty) :proof)))))
  (testing "if all rules hold everywhere it does not matter what is shown" (let [known (of plane)] (is (identical? known (topology/showing known {}))) (is (not (topology/guarded? known))))))

(deftest a-signal-is-a-link-where-no-rule-tells-of-what-is-shown
  (doseq [[what [pairs guarded]] as-shown :let [known (where-shown pairs guarded) here (gone known [:a :a])]]
    (testing what
      (is (every? #(topology/names? known %) [:x :a]) "the rules name them")
      (is (not-any? #(topology/names? known :y %) [nil 1 4]) "and not this one")
      (doseq [signal [:x :a :b :y] look [1 2 3 4] :let [to (topology/leads (topology/showing known {here #{look}}) here signal)]]
        (is (= (some? to) (topology/names? known signal look)) [signal look])
        (is (= (topology/names? known signal look) (topology/names? (topology/naming known) signal look)) "that is told by what they name alone"))))
  (is (= [true true true false] (map #(topology/names? (apply where-shown (as-shown "arrows on a plane")) :x %) [1 2 3 4]))))

(deftest what-holds-with-some-looks-may-replace-what-is-held-everywhere
  (doseq [[what [pairs [[x here] [_ there] :as guarded]]] as-shown :let [known (where-shown pairs guarded) also (fn [& more] (of (concat pairs more)))]]
    (testing what
      (is (every? #(topology/may-replace? known (also [x %])) [here there]) "that it is so everywhere is half of the truth")
      (is (topology/may-replace? known (of pairs)) "it says more than that")
      (is (topology/may-replace? known (where-shown pairs [[x here #{1 2 4}]])) "that it is so with one more look as well")
      (is (not (topology/may-replace? known (also [x [:a :a]]))) "it does not say that of any look")
      (is (not (topology/may-replace? known (also [x here] [[:y :y] []]))) "nor anything of this one")
      (let [undone (fn [y] (topology/by-rules :here (concat (topology/rules-of (of pairs)) (map (fn [[left right]] {:guard :all :left left :right right :provenance #{:both}}) (undo (peek x) y))) plenty)) y (some (fn [[left right]] (when (= [] right) (let [[one other] left] (when (= [one] here) other)))) pairs)]
        (is (topology/may-replace? known (undone y)) "of two that undo each other it is enough if it says one, as after the other it is not known what is shown"))
      (is (not (topology/may-replace? known known)) "it is the same")
      (is (not (topology/may-replace? (also [x here]) known)) "and what holds everywhere does not replace it"))))

(deftest what-a-place-is-called-does-not-go-by-what-another-one-shows-later
  ;; where b leads to a place with 1 it leads where x does. Who goes there does not know that yet, and calls the place by the way that was gone
  ;; if x undoes itself a can not lead on where the place that it leads to shows the same, and that is only known there
  (doseq [[what [pairs guarded]] (assoc as-shown "x undoes itself" [(conj (vec (undo :a :b)) [[:x :x] []]) [[[:x] [:a] #{1 2}] [[:x] [:b] #{3}]]]) :let [known (where-shown pairs guarded)]]
    (testing what
      (doseq [way (ways [:a (if (#{"arrows on a plane" "on or round"} what) :c :b) :x] 3) look [1 3]
              :let [;; what each place shows is known once the agent is there, and then all is known
                    [names _] (reduce (fn [[names shown] signal] (let [to (topology/leads (topology/showing known shown) (peek names) signal)] [(conj names to) (update shown to #(or % #{(if (even? (count names)) look 1)}))])) [[(topology/origin known)] {(topology/origin known) #{look}}] way)
                    shown (reduce (fn [shown [i at]] (update shown at #(or % #{(if (zero? i) look (if (even? i) look 1))}))) {} (map-indexed vector names))]]
        (is (= names (reductions #(topology/leads (topology/showing known shown) %1 %2) (topology/origin known) way)) [way look])))))

(deftest rules-that-hold-with-some-looks-are-among-those-that-hold-with-more
  (let [with (fn [& guarded] (where-shown plane guarded)) x-is (fn [to & looks] [[:x] [to] (set looks)]) all (of (conj (vec plane) [[:x] [:a]]))]
    (is (topology/adds-to? (with (x-is :a 1 2)) (with (x-is :a 1))))
    (is (not (topology/adds-to? (with (x-is :a 1)) (with (x-is :a 1 2)))))
    (is (topology/adds-to? (with (x-is :a 1) (x-is :c 3)) (with (x-is :c 3))))
    (is (not (topology/adds-to? (with (x-is :a 1)) (with (x-is :c 1)))))
    (is (topology/adds-to? (with (x-is :a 1)) (of plane)))
    (is (= [true false] [(topology/adds-to? all (with (x-is :a 1))) (topology/adds-to? (with (x-is :a 1)) all)]) "and what holds everywhere holds there")))

;; ------------------------------------------ nothing is told that no rule tells

(deftest no-place-is-made-up-where-no-rule-tells-of-what-is-shown
  ;; the same rule next to coordinates, next to words, and next to both. Without a rule for this look it is a link
  (doseq [[what pairs] {"on a grid" (undo :a :b) "among words" [[[:a :a] [:a]]] "both, apart" (concat (undo :g :h) [[[:a :a] [:a]]]) "a grid next to words" (concat (undo :a :b) [[[:s :s] [:s]]])}
          :let [known (where-shown pairs [[[:x] [:a] #{1}] [[:x] [:a :a] #{2}]])] way [[] [:a] [:a :a]] :let [here (gone known way) frame {:rules known :table {}}]]
    (testing [what way]
      (doseq [[look to] {1 (gone known (conj way :a)) 2 (gone known (into way [:a :a])) 3 nil} :let [shown {here #{look}} told {:place to :status (if to :moved :unknown)}]]
        (is (= to (topology/leads (topology/showing known shown) here :x)) look)
        (is (= (some? to) (topology/names? known :x look)) look)
        (is (= [told told] [(topology/went frame here :x shown plenty) (dissoc (topology/step frame here :x shown plenty) :proof)]) look))))
  (testing "it leads to a place of its own where a rule tells what comes next"
    (let [known (where-shown [[[:a :a] [:a]]] [[[:x :b] [:c] #{1}]])]
      (is (= [[:a :x] nil :unknown :unknown] (map #(topology/leads (topology/showing known {[:a] %}) [:a] :x) [#{1} #{3} #{1 3} nil])))
      (is (= [:c] (topology/along (topology/showing known {[] #{1}}) [] [:x :b]))))))

(deftest who-is-asked-by-steps-and-who-is-asked-with-a-proof-tell-the-same
  ;; three to five rules by chance, and each place shows a look that goes by its name
  (let [asked (atom 0)]
    (is (= [] (for [seed (range 60) :let [r (rng/make-rng seed) pick (fn [some] (nth some (rng/next-int! r (count some)))) by-chance (fn [least more] (vec (repeatedly (+ least (rng/next-int! r more)) #(pick [:a :b :x]))))
                                          known (where-shown (remove (partial apply =) [[(by-chance 1 3) (by-chance 0 2)]]) (for [_ (range (+ 1 (rng/next-int! r 3))) :let [u (by-chance 1 2) v (by-chance 0 2)] :when (not= u v)] [u v (pick [#{0} #{1} #{0 1}])]))
                                          look (fn [at] #{(mod (reduce + 0 (map #(if (number? %) % (count (pr-str %))) (flatten [at]))) 3)}) seen (topology/showing known look)]
                    way (ways [:a :b :x] 3) :let [at (topology/along seen (topology/origin known) way)] :when at signal [:a :b :x]
                    :let [frame {:rules seen :table {}} to (topology/leads seen at signal) told (if (contains? #{nil :unknown} to) {:place nil :status :unknown} {:place to :status :moved})]
                    :when (do (swap! asked inc) (not= [told told] [(topology/went frame at signal {} plenty) (dissoc (topology/step frame at signal {} plenty) :proof)]))]
                [seed at signal to])))
    (is (< 1000 @asked))))

(deftest a-rule-holds-with-some-look
  (is (thrown-with-msg? clojure.lang.ExceptionInfo #"look" (where-shown (undo :a :b) [[[:x] [:a] #{}]]))))

(deftest what-undoes-a-signal-may-follow
  ;; that a signal can be undone need not be said of itself. If it can there is a way back from each place that it leads to
  (doseq [[what [pairs grid? undone]] {"two at once" [(concat (undo :a :b) (undo :c :d) (swap :a :c) [[[:a :c] [:z]]]) true [:a :b :c :d :z]]
                                       "by what undoes both" [(concat (swap :a :c) (swap :a :w) (swap :c :w) (undo :z :w) [[[:a :c] [:z]]]) true [:a :c :w :z]]
                                       "among words" [[[[:a :a :a] []] [[:b :b] []] [[:b :a] [:z]]] false [:a :b :z]]
                                       "told of one that is told later" [[[[:p] [:q]] [[:q :r :r] []] [[:r :q :r] []] [[:r :r :q] []] [[:s :s] [:s]]] false [:p :q :r]]
                                       "on one side only" [(concat (undo :a :b) [[[:c :d] []]]) false [:a :b]]
                                       "not all" [(concat (undo :a :b) (swap :a :c) (swap :b :c)) true [:a :b]]
                                       "once is as good as twice" [(concat (undo :a :b) [[[:c :c] [:c]]]) false [:a :b]]}
          :let [known (of pairs)]]
    (testing what
      (is (= grid? (some? (:grid known))))
      (is (= undone (sort rules/by-name (keys (:undone known)))))
      (doseq [way (ways undone 3) :let [at (gone known way)]]
        (is (= at (gone known (topology/way known at))) "each place has a way there")
        (is (= (topology/origin known) (topology/along known at (topology/way-from known at (topology/origin known)))) "and one back")))))

(deftest a-place-before-the-origin-is-one-from-where-it-can-be-reached
  ;; nothing leads back. With coordinates it is known where a place lies that leads to the origin, as that is only where the frame was begun, but there is no way there
  (doseq [[what pairs signals] [["on a plane" (swap :a :c) [:a :c]] ["one can be undone" (concat (undo :a :b) (swap :a :c) (swap :b :c)) [:a :b :c]] ["among words" [[[:a :a] [:a]] [[:c :c] [:c]]] [:a :c]]]
          :let [known (of pairs) origin (topology/origin known) some-ways (ways signals 2) some (into #{} (map (partial gone known)) some-ways)]]
    (testing what
      (doseq [at some to some :let [by (topology/between known at to) off (topology/off known at to)]]
        (is (or (nil? by) (= to (topology/on known at by) (topology/along known by (topology/way known at)))) [at to])
        (is (or (nil? off) (= at (topology/on known off to))) [at to]))
      (is (= (some? (:grid known)) (some? (topology/between known (gone known [:c]) origin))))
      (when (:grid known) (is (= (count some) (count (distinct (map #(topology/between known (gone known [:c]) %) some)))) "no two of them are one"))
      (is (nil? (topology/way-from known (gone known [:c]) origin)) "and none leads back"))))

(deftest a-frame-is-closed-only-if-all-that-follows-is-known
  (doseq [[what pairs places] [["all orders of three" [[[:a :a] []] [[:b :b] []] [[:a :b :a] [:b :a :b]]] 6] ["four" [[[:a :b] [:c]] [[:b :b] []] [[:a :a] []] [[:c :c] []] [[:c :a] [:b]]] 4]] budget (range 0 200 3)
          :let [{:keys [closed complete?]} (topology/by-rules :here (map (fn [[left right]] {:guard :all :left left :right right :provenance #{left}}) pairs) budget)]]
    (is (= (when complete? places) closed) [what budget])))

(deftest a-name-of-which-nobody-knows-whether-it-fits-stays-open
  ;; x y y x leads where y x x y does, as with c and d, whose order does not matter. Whether that is so with a and b as well never comes to an end
  (let [frame (fn [pairs] {:rules (topology/by-rules (gensym) (map (fn [[left right]] {:guard :all :left left :right right :provenance #{left}}) pairs) 100) :table {}}) braid [[:a :b :a] [:b :a :b]] source (frame [[[:x :y :y :x] [:y :x :x :y]]])
        told (fn [& more] (let [target (frame (into [[[:c :d] [:d :c]]] more))] (topology/align source target (seeds source target [[] []] [[:x] [:c]]) 100000)))]
    (is (= :unknown (topology/equivalent? (:rules (frame [braid])) [:a :b :b :a] [:b :a :a :b] 1000)))
    (is (= [{:x :c :y :d} {:x :c :y :d}] (map :signals [(told [[:e :e] []]) (told braid)])))
    (is (= [true false] (map :complete? [(told [[:e :e] []]) (told braid)])))
    (testing "but one of which counting tells that it does not fit is out"
      (is (:complete? (topology/align (frame [[[:x :x] [:y]]]) (frame [[[:c :c] [:d]] braid]) {[] []} 100000))))))

(deftest what-may-be-one-place-is-no-reason-against-it
  ;; p t leads where r s does. That follows, but in the other frame it was not looked at yet, and there the ways go by the other name
  (let [frame (fn [id budget to door] (let [known (topology/by-rules id (map (fn [[left right]] {:guard :all :left left :right right :provenance #{left}}) [[[:p :q] [:r]] [[:q :s] [:t]]]) budget)] {:rules known :table {(topology/origin known) (if door {[5 :door] {[:to id to] 1}} {}) to {}}}))
        here (frame 1 plenty [:p :t] true) names {:p :p :q :q :r :r :s :s :t :t} by-name (fn [there seeds] (filter #(= names (:signals %)) (topology/alignments here there seeds 100000)))]
    (doseq [[what budget to kept] [["all is known" plenty [:p :t] 1] ["not all is known" 0 [:r :s] 1] ["it leads elsewhere" plenty [:q :q] 0]] :let [there (frame 2 budget to true)]]
      (is (= kept (count (by-name there {[] []}))) what))
    (let [there (frame 2 0 [:r :s] false)]
      (is (= [{[] [] [:p :t] [:r :s]} {[] []}] (mapcat #(map :seeds (by-name there %)) [{[] [] [:p :t] [:r :s]} {[] [] [:p :t] [:q :q]}])) "once it is asked it shows"))))

;; -------------------------------------- places once the rules are other ones

(deftest places-go-with-the-version-of-the-rules
  ;; two signals that undo each other are a run of steps in a word. Once their order does not matter to two others
  ;; either, all four are one run, and places have other names
  (let [apart (concat (undo :a :b) (undo :c :d) [[[:e :e] []]]) before (of apart) joined (topology/with-rule before {:left [:a :c] :right [:c :a] :provenance #{:order}} plenty) after (topology/without joined :order plenty) all (ways [:a :b :c :d :e] 4)]
    (is (= [nil nil nil] (map :grid [before joined after])) "there are no coordinates for all of it")
    (is (not= (gone before [:a :c]) (gone joined [:a :c])))
    (is (every? #(= (gone joined %) (topology/again before joined (gone before %) plenty)) all) "what was known by a place is found by the way there")
    (is (every? #(= (gone before %) (gone after %)) all) "gone once more after the rule was taken back all is called as before")
    (is (every? #(let [at (gone joined %)] (= at (topology/again after joined (topology/again joined after at plenty) plenty))) all) "a place that was two is one of them then")
    (is (< (count (distinct (map (partial gone joined) all))) (count (distinct (map (partial gone before) all)))))
    (testing "what lies there does so by any version"
      (let [frame-of (fn [known n] {:rules known :table (into {} (map (fn [way] [(gone known way) {}])) (ways [:a :b :c :d :e] n))}) by [:e :a]]
        (doseq [[here there] [[before joined] [after joined] [before after] [joined joined]]
                :let [source (frame-of here 2) target (frame-of there 3) told (topology/align source target (into {} (for [way [[] [:a] [:c] [:e] [:a :e]]] [(gone here way) (gone there (into by way))])) plenty)]]
          (is (:complete? told)) (is (every? (fn [way] (= (gone there (into by way)) (topology/apply-alignment told (gone here way)))) (ways [:a :b :c :d :e] 2))))
        (is (empty? (topology/alignments (frame-of joined 2) (frame-of before 3) {(gone joined []) (gone before by)} plenty)) "where one rule more holds than there, it does not lie there")))))

;; ------------------------------------------------- what is seen of ways counts

(deftest where-ways-were-seen-they-lead-to-the-same-place
  ;; :door is named by no rule. It was seen to lead from one place to another one, or into another frame
  (let [known (topology/by-rules 1 (compiler/in-any-order [[:a :b] [:c :d]]) plenty) at (partial gone known) other (topology/for-frame known 2)
        frame (fn [known doors] {:rules known :table (merge (into {} (map (fn [way] [(at way) {}])) (ways [:a :b :c :d] 2)) (into {} (map (fn [[way out]] [(at way) {[5 :door] {out 1}}])) doors))})
        here (frame known {[:a] [:to 1 (at [:c])]}) seeds {(at []) (at [:c]) (at [:a]) (at [:c :a]) (at [:c]) (at [:c :c])} lies? (fn [here doors] (boolean (some #(= 3 (count (:seeds %))) (topology/alignments here (frame other doors) seeds plenty))))]
    (is (lies? here {}) "nothing is known of it there")
    (is (lies? here {[:c :a] [:to 2 (at [:c :c])]}) "it leads to the same place there")
    (is (not (lies? here {[:c :a] [:to 2 (at [])]})) "it leads elsewhere")
    (is (lies? here {[:a] [:to 2 (at [])]}) "it does so at another place")
    (is (not (lies? here {[:c :a] [:to 7 (at [:c :c])]})) "it leads into another frame")
    (let [here (frame known {[:a] [:to 7 [3]]})]
      (is (lies? here {[:c :a] [:to 7 [3]]}) "both lead into a third one") (is (not (lies? here {[:c :a] [:to 7 [4]]}))))
    (testing "turned"
      (let [seeds {(at []) (at [:c]) (at [:a]) (at [:c :c]) (at [:c]) (at [:c :b])}]
        (is (= [{:a :c :b :d :c :b :d :a}] (map :signals (filter #(= 3 (count (:seeds %))) (topology/alignments here (frame other {[:c :c] [:to 2 (at [:c :b])]}) seeds plenty)))))
        (is (not-any? #(= 3 (count (:seeds %))) (topology/alignments here (frame other {[:c :c] [:to 2 (at [:c :c :a])]}) seeds plenty)))))))

;; ---------------------------------------------- how it lies, as one tells it

(deftest what-lies-somewhere-by-other-names-goes-there-and-back
  (let [known (of plane) here (frame plane (ways [:a :c] 2)) there (frame plane (ways [:a :b :c :d] 4)) all (map (partial gone known) (ways [:a :b :c :d] 3)) at (partial gone known)
        turned (first (topology/alignments here there (seeds here there [[] [:a]] [[:a] [:a :c]] [[:c] []]) plenty)) shifted (at [:b :d :d])]
    (is (= {:a :c :b :d :c :b :d :a} (:signals turned)))
    (is (= [(at [:a]) (at [:a :c]) (at [])] (map #(topology/on known (at %) turned) [[] [:a] [:c]])))
    (doseq [by [nil shifted turned]]
      (is (every? #(= % (topology/off known (topology/on known % by) by)) all) "there and back")
      (is (every? #(= (topology/on known % (topology/inverse known by)) (topology/off known % by)) all) "back is a way to lie as well")
      (is (every? (fn [[at signal]] (= (topology/on known (topology/leads known at signal) by) (topology/leads known (topology/on known at by) (topology/called by signal)))) (for [at all signal [:a :b :c :d]] [at signal])) "each signal leads to the same place by its name there")
      (doseq [more [nil shifted turned] :let [both (topology/then known by more)]]
        (is (every? #(= (topology/on known (topology/on known % by) more) (topology/on known % both)) all) "one after the other")
        (is (every? #(= (topology/called more (topology/called by %)) (topology/called both %)) [:a :b :c :d]))))))

;; ------------------------------------------------------------------ places as codes

(deftest the-code-of-a-place-is-made-of-its-number-alone
  (let [names (for [at (concat (range -4 20) [130 1000])] [0 at]) codes (map topology/cell->sdr names)]
    (is (every? #(and (= 20 (count %)) (= % (sort (distinct %))) (every? (fn [bit] (< -1 bit 1024)) %)) codes) "always so many bits")
    (is (= codes (map topology/cell->sdr (edn/read-string (pr-str names)))) "the same whenever it is asked, and after it was stored")
    (is (= codes (map (fn [[_ at]] (topology/cell->sdr [7 at])) names)) "and if its frame is found to be a part of another one")
    (is (apply distinct? codes))
    (is (every? #(< (count %) 6) (for [[i a] (map-indexed vector codes) b (drop (inc i) codes)] (set/intersection (set a) (set b)))) "two of them share what comes by chance")
    (is (= [49 69 259 268 270 356 366 470 496 502 508 763 806 807 817 818 869 882 885 904] (topology/cell->sdr [0 3])) "and it is that for good, or all that was learned by it is lost")
    (doseq [way [[3 [:a]] [3 []] nil]] (is (thrown? Exception (topology/cell->sdr [0 way])) "a way there is no number"))))

(deftest numbers-lead-to-places-and-back
  (let [cells (reduce topology/new-cell topology/no-cells [0 1 4]) cells (topology/new-cell (topology/new-cell cells nil [1 [:a]]) 9) at {0 :p 1 :q 4 :p -1 :r 9 :r}]
    (is (= {:ids [0 1 4 -1 9] :ways {-1 [1 [:a]]}} (select-keys cells [:ids :ways])))
    (is (= [0 1 4 -1] (:ids (topology/without-cells cells [9])) (:ids (topology/without-cells cells [1 9]))) "one that another is found from stays")
    (is (= [0 4 -2] (:ids (topology/new-cell (topology/without-cells cells [1 9 -1]) nil [4 [:a]]))) "no number is given twice")
    (is (= {:cell->key at :key->cell {:p 0 :q 1 :r -1} :merged {4 0 9 -1}} (topology/corresponding cells at)))
    (is (= {:cell->key {0 :p 1 :q 4 :s} :key->cell {:p 0 :q 1 :s 4} :merged {}} (topology/corresponding cells {0 :p 1 :q 4 :s})) "two that were one, and some that nothing leads to")))
