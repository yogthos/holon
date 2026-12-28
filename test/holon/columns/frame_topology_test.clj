(ns holon.columns.frame-topology-test
  "Where signals lead and how one frame lies in another, in frames of any kind: what
  the rules give coordinates for, and what they do not."
  (:require [clojure.edn :as edn]
            [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.grid-compiler :as compiler]))

(def ^:private plenty 3000)
(defn- undo [a b] [[[a b] []] [[b a] []]])
(defn- swap [a b] [[[a b] [b a]]])
(defn- of "The rules of a frame, [[left right] ..]." [pairs] (topology/by-rules :here (map (fn [[left right]] {:left left :right right :provenance #{[left right]}}) pairs) plenty))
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
      (doseq [way (ways [:a :b :e] 3) :let [at (gone (of []) [])] shown [{} {[] #{5}} {[] #{6}} {[] #{5 6}} {[:e] #{5}}] signal [:a :b :e] budget [plenty 2] :let [frame {:rules known :table {}} here (topology/way known way)]]
        (is (= (dissoc (topology/step frame here signal shown budget) :proof) (topology/went frame here signal shown budget)) [way shown signal budget])))))

(deftest what-the-budget-did-not-reach-is-no-place
  ;; to go on after turning round is to go back and turn round: what comes of the rule has to be read as well
  (let [known (of turning) at (gone known [:turn :turn]) frame {:rules known :table {}}]
    (is (= {:place nil :status :unknown} (topology/went frame at :on {} 1) (dissoc (topology/step frame at :on {} 1) :proof)))
    (is (= {:place (gone known [:back :turn :turn]) :status :moved} (topology/went frame at :on {} plenty)))
    (is (nil? (topology/leads known at :on 1)) "so the rules do not tell where it leads")))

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
