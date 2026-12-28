(ns holon.columns.place-rules-test
  "What is known of a place, how likely that makes what comes of a signal there, and
  that it is told apart from where the signals lead in the frame."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-inference :as inference] [holon.columns.frame-memory :as memory]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.free-energy :as fe]
            [holon.rng :as rng]))

(defn- close? [a b] (< (abs (- (double a) (double b))) 1.0e-11))

(deftest what-came-costs-the-same-in-any-order
  (testing "worked out by hand"
    ;; only the doubt of 1 is likely, and of two outcomes each is as likely if nothing is known.
    ;; 1/2, then (1 + 1/2) / 2, then (0 + 1/2) / 3, which is 1/16
    (let [level {:doubts [0.0 0.0 0.0 1.0]} half (constantly 0.5)]
      (is (close? (Math/log 16.0) (place/run-cost level nil {:p 2 :q 1} half)))
      (is (close? (- (Math/log (/ 2.5 4.0))) (place/run-cost level {:p 2 :q 1} {:p 1} half)) "and if it comes once more, (2 + 1/2) / 4")))
  (testing "one after the other, for each doubt"
    (let [base {:p 0.5 :q 0.3 :r 0.2} level {:doubts [0.1 0.2 0.3 0.4]}
          orders (distinct (for [a (range 4) b (range 4) c (range 4) d (range 4) :when (distinct? a b c d)] (mapv [:p :p :q :r] [a b c d])))
          by-hand (fn [order] (- (Math/log (reduce + (map (fn [doubt likely]
                                                            (* likely (first (reduce (fn [[p before] out] [(* p (/ (+ (get before out 0) (* doubt (base out))) (+ (count (mapcat val (update-vals before #(range %)))) doubt))) (update before out (fnil inc 0))]) [1.0 {}] order))))
                                                          [0.001 0.01 0.1 1.0] (:doubts level))))))]
      (is (= 12 (count orders)))
      (doseq [order orders] (is (close? (by-hand order) (place/run-cost level nil {:p 2 :q 1 :r 1} base)) order)))))

(deftest what-is-taken-back-leaves-nothing-behind
  (let [rows {[:p :a] {:step 2 :q 1} [:p nil] {:p 1}} more {[:p :a] {:step 1} [:q :b] {:out 1}} both (place/plus rows more 1)]
    (is (= {[:p :a] {:step 3 :q 1} [:p nil] {:p 1} [:q :b] {:out 1}} both))
    (is (= rows (place/plus both more -1)))
    (is (= {} (place/plus rows rows -1)))))

(deftest what-stands-at-a-place-is-not-told-where-the-agent-went
  (is (= {[:p :a] {:out 4 :q 1} [:q :b] {:q 1}} (place/plain {[:p :a] {:step 1 [:to 2 []] 3 :q 1} [:q :b] {:q 1}})))
  (is (= #{:p :q} (place/shown {[:p :a] {:step 1 :q 2 [:to 1 []] 1} [nil ::place/first] {:p 1}}))))

(deftest what-a-place-shows-is-told-by-what-it-showed-when-the-agent-left
  (let [rows {[nil ::place/first] {:q 1} [:q :a] {:step 1} [nil ::place/left] {:q 1}}]
    (is (= :q (place/left rows)))
    (is (= {[:p nil] {:q 1} [:q :a] {:step 1}} (place/after rows :p)) "it was there before in the visit")
    (is (= {[nil ::place/first] {:q 1} [:q :a] {:step 1}} (place/after rows nil)) "it comes for the first time")
    (testing "signals that were given elsewhere did something there since"
      (let [once (place/reached :p [::place/from 3]) twice (place/reached once [::place/from 7]) after #(dissoc (place/after rows %) [:q :a])]
        (is (= [nil [[::place/from 3]] [[::place/from 3] [::place/from 7]]] (map place/since [:p once twice])))
        (is (= {[:p [::place/from 3]] {:q 1}} (after once)) "one of them did it")
        (is (= {[:p [::place/from 3 7]] {:q 1}} (after twice)) "or they did it together, and nobody saw which of them")
        (is (= {[nil [::place/from 3]] {:q 1}} (after (place/reached nil [::place/from 3]))) "if it was not there before, that is no first look but what was done to what nobody saw")
        (is (= {[nil ::place/first] {:q 1}} (after nil)) "if nothing was done to it, it comes for the first time")
        (is (= [false false true false] (map place/several? [[:p nil] [:p [::place/from 3]] [:p [::place/from 3 7]] [:p [:a :b :c]]])))))))

(deftest what-several-signals-did-together-is-not-what-any-of-them-did
  ;; so it says nothing of how likely it is what one of them does, and is no news of what stands there
  (let [rows {[:p [::place/from 3]] {:q 1} [:p nil] {:p 1}} more (assoc rows [:p [::place/from 3 7]] {:p 2}) tied {:ties [[:does 2 0] [:does 6 0]]}]
    (is (= rows (place/plain more) (place/plain rows)))
    (is (= rows (place/together tied more) (place/together tied rows)))
    (is (= #{:p :q} (place/shown more)))))

;; --------------------------------------------------------- what more tries would teach

(deftest what-a-second-try-teaches-is-told-after-the-first-one-came
  ;; It was never tried, and there are two that may come. If a place mostly does the same it has
  ;; shown by the first try what that is. Who took the second one for as open as the first would
  ;; expect to learn 0.3066753849 from it, and go back for that
  (let [half [[0.5 2]] near? (fn [a b] (< (abs (- a b)) 1.0e-9))]
    (doseq [[what row level] [["what comes of it" [:p :a] (fn [doubts] {:doubts (subvec doubts 0 4)})]
                              ["what it brings" [[:p :got] :a] (fn [doubts] {:doubts [0.0 0.0 0.0 1.0] :by-chance {:got doubts}})]]
            :let [teaches (fn [doubts before] (place/to-learn (level doubts) row 0 half before)) sure [1.0 0.0 0.0 0.0 0.0 0.0] unsure [0.0 0.0 0.0 1.0 0.0 0.0]]]
      (testing what
        (is (every? true? (map near? [0.6923256141 0.0034749631 0.0018459458] (map (partial teaches sure) (range 3)))))
        (is (near? 0.0034749631 (fe/to-learn [[1.0005 1] [0.0005 1]])) "as it is once one of them came")
        (is (near? (teaches sure 1) (place/to-learn (level sure) row 1 [[(/ 1.0005 1.001) 1] [(/ 0.0005 1.001) 1]])) "in thought as it is after it was tried")
        (is (near? 0.3066753849 (fe/to-learn [[0.5005 2]])))
        (is (every? true? (map near? [0.3068528194 0.1760407835 0.1249133407] (map (partial teaches unsure) (range 3)))))
        (is (every? true? (map near? [0.4995892168 0.0897578733] (map (partial teaches [0.5 0.0 0.0 0.5 0.0 0.0]) (range 2)))) "each doubt by how likely it is")))
    (testing "by chance the second teaches as much as the first, which is next to nothing"
      (is (every? true? (map near? [0.0049750012 0.0049259856] (map #(place/to-learn {:doubts [1.0 0.0 0.0 0.0] :by-chance {:got [0.0 0.0 0.0 0.0 0.0 1.0]}} [[:p :got] :a] 0 half %) (range 2))))))))

;; ------------------------------------------------ what depends on what the agent had

;; What the agent had is {sense look}, by the senses that are its own. Of a signal :p, :q or :r comes
(def ^:private level {:doubts [0.1 0.2 0.3 0.4] :guarded 0.1})
(def ^:private base {:p 0.5 :q 0.3 :r 0.2})
(def ^:private one {:its-own #{:hand} :senses {:hand {:looks {0 nil 1 nil 2 nil}}}})
(def ^:private two {:its-own #{:hand :mode} :senses {:hand {:looks {0 nil 1 nil}} :mode {:looks {0 nil 1 nil 2 nil}}}})
(def ^:private three {:its-own #{:hand :mode :mood} :senses (zipmap [:hand :mode :mood] (repeat {:looks {0 nil 1 nil}}))})
(defn- by "What came by what the agent had, told by the looks of its senses in order." [senses came] (update-keys came #(zipmap senses %)))
(defn- likely [state known had out] (Math/exp (- (place/guarded-cost state level known {had {out 1}} base))))

(deftest who-always-had-the-same-asks-for-no-guard
  (doseq [[known outs] [[nil {:p 2 :q 1}] [{:p 3} {:q 1}] [{:p 2 :q 1} {:p 1}]] had [{:hand 1} {:hand 1 :mode 0}]]
    (is (= (place/run-cost level known outs base) (place/guarded-cost two level (when known {had known}) {had outs} base)))))

(deftest something-comes-whatever-the-agent-has
  ;; what is `known` is of former visits, and `came` since. All that may come next is one in all, and that also for
  ;; who has what was never tried, by which there are more ways to tell it apart
  (doseq [[state hads known came] [[one (for [a (range 3)] {:hand a}) (by [:hand] {[0] {:p 3 :q 1} [1] {:q 2}}) nil]
                                   [one (for [a (range 3)] {:hand a}) (by [:hand] {[0] {:p 3 :q 1}}) (by [:hand] {[1] {:q 2}})]
                                   [one (for [a (range 3)] {:hand a}) nil (by [:hand] {[0] {:p 1} [1] {:q 2}})]
                                   [two (for [a (range 2) b (range 3)] {:hand a :mode b}) (by [:hand :mode] {[0 0] {:p 2} [1 0] {:p 1} [0 1] {:q 3}}) (by [:hand :mode] {[0 1] {:q 1} [1 1] {:r 1}})]
                                   [three (for [a (range 2) b (range 2) c (range 2)] {:hand a :mode b :mood c}) (by [:hand :mode :mood] {[0 0 0] {:p 2} [1 1 0] {:p 1}}) (by [:hand :mode :mood] {[0 1 1] {:q 1} [1 0 1] {:r 1}})]]
          had hads :let [cost #(place/guarded-cost state level known % base) before (cost came)]]
    (is (close? 1.0 (reduce + (map #(Math/exp (- before (cost (update-in came [had %] (fnil inc 0))))) (keys base)))) (pr-str known came had))))

(deftest whether-it-matters-is-told-by-what-came
  (let [apart (by [:hand] {[0] {:p 6} [1] {:q 6}}) alike (by [:hand] {[0] {:p 6} [1] {:p 6}}) guarded (fn [state known] (reduce + 0.0 (keep (fn [[p guard]] (when (seq guard) p)) (place/told-apart state level known nil base))))]
    (testing "if it does, each is told by its own"
      (is (< 0.9 (likely one apart {:hand 1} :q)))
      (is (< (likely one apart {:hand 0} :q) 0.1))
      (is (< 0.1 (likely one apart {:hand 2} :q) 0.9) "and nothing is certain for who has what was never tried"))
    (testing "if it does not, what came of the one tells of all"
      (is (< 0.9 (likely one alike {:hand 2} :p))))
    (is (< (guarded one alike) 0.1 0.9 (guarded one apart)))
    (testing "of two senses it is the one that matters"
      (let [ways (filter (fn [[_ guard]] (true? (place/holds? {:agent guard} {:agent {:hand 0 :mode 0}}))) (place/told-apart two level (by [:hand :mode] {[0 0] {:p 3} [1 0] {:p 3} [0 1] {:q 3} [1 1] {:q 3}}) nil base)) of (fn [sense] (reduce + 0.0 (keep (fn [[p guard]] (when (contains? guard sense) p)) ways)))]
        (is (< (of :hand) 0.1 0.9 (of :mode)))))
    (testing "it may take two"
      (let [both (by [:hand :mode] {[0 0] {:p 6} [1 0] {:p 6} [0 1] {:p 6} [1 1] {:q 6}})]
        (is (< 0.9 (likely two both {:hand 1 :mode 1} :q)))
        (doseq [other [{:hand 0 :mode 0} {:hand 1 :mode 0} {:hand 0 :mode 1}]] (is (< 0.9 (likely two both other :p))))))))

(deftest it-depends-on-as-many-as-are-asked-for
  ;; something else comes only if all three are as they never were before
  (let [state (fn [n] (cond-> three n (assoc :asked {:guards n}))) hads (for [a [0 1] b [0 1] c [0 1]] [a b c]) known (by [:hand :mode :mood] (into {} (map (fn [had] [had (if (= [1 1 1] had) {:q 12} {:p 12})])) hads)) in-all (fn [state] (place/guarded-cost state level nil known base))
        deepest (fn [state] (reduce max (map (comp count second) (place/told-apart state level known nil base))))]
    (is (= (in-all (state nil)) (in-all (state 2)))) (is (= (in-all (state 3)) (in-all (state :all))))
    (is (= [0 1 2 3 3] (map (comp deepest state) [0 1 2 3 :all])))
    (is (apply > (map (comp in-all state) [0 1 2 3])) "the more it may depend on the better it is told")
    (let [kept (volatile! {})] (doseq [n [2 3]] (is (= (in-all (state n)) (in-all (assoc (state n) :priced kept))))))
    (is (= [1 0 0] (map #(@#'filing/guards-left-out (state %)) [nil 3 :all])) "what is not asked is told")))

(deftest the-ways-to-tell-it-apart-are-one-in-all
  (doseq [[state known] [[one (by [:hand] {[0] {:p 3 :q 1} [1] {:q 2} [2] {:p 1}})] [two (by [:hand :mode] {[0 0] {:p 2} [1 0] {:p 1} [0 1] {:q 3} [1 2] {:r 1}})]] had (keys known)]
    (let [ways (filter (fn [[_ guard]] (true? (place/holds? {:agent guard} {:agent had}))) (place/told-apart state level known nil base))]
      (is (close? 1.0 (reduce + (map first ways))) (pr-str had))
      (is (every? (fn [[_ _ outs]] (every? (fn [[out n]] (<= n (get outs out 0))) (known had))) ways) "each counts at least what came of that"))))

(deftest what-was-tried-counts-whatever-else-the-agent-had
  ;; the row tells what the agent had as well. If that makes no difference it was tried as often by who has something else
  (let [state (assoc two :usual {} :looks {:looks {0 nil 1 nil}} :rules {:names #{}}) tried (fn [known had & [outs]] (place/tried state level (into {} (map (fn [[had outs]] [[:x :a had] outs])) known) (or outs {}) [:x :a had])) often (fn [ways] (reduce + (map (fn [[p n]] (* p n)) ways)))
        same (by [:hand :mode] {[0 0] {:p 6} [1 0] {:p 6}}) apart (by [:hand :mode] {[0 0] {:p 6} [1 0] {:q 6}})]
    (doseq [had [{:hand 0 :mode 0} {:hand 0 :mode 1}] known [same apart nil]] (is (close? 1.0 (reduce + (map first (tried known had))))))
    (is (< 11.0 (often (tried same {:hand 0 :mode 0})) 12.0))
    (is (< 11.0 (often (tried same {:hand 0 :mode 2})) 12.0) "nobody had that, and it is hardly new")
    (is (< 5.9 (often (tried apart {:hand 0 :mode 0})) 7.0) "if it does make a difference only those count that had the same")
    (is (= [[1.0 0.0]] (tried nil {:hand 0 :mode 0})))
    (is (= [[1.0 3.0]] (place/tried (assoc state :its-own #{}) level {[:x :a] {:p 2}} {[:x :a] {:q 1}} [:x :a])))
    (let [teaches (fn [known had] (first (@#'inference/to-learn (assoc state :known (constantly (into {} (map (fn [[had outs]] [[:x :a had] outs])) known)) :memory (assoc level :frames {}) :tries 1) {:usual {} :rows {}} [7 []] [:x :a had] [[0.9 1] [0.1 1]])))]
      (is (< (teaches same {:hand 0 :mode 1}) (* 0.3 (teaches nil {:hand 0 :mode 1}))) "so there is as little to learn as if nothing had changed")
      (is (< (* 1.5 (teaches same {:hand 1 :mode 0})) (teaches apart {:hand 2 :mode 0})) "but there is for who has what may matter"))))

(deftest what-is-in-doubt-is-told-whatever-else-the-agent-had
  ;; each of twenty places was tried twice, once with each of two things in hand. Who takes that for two first times learns nothing from it
  (let [state (assoc two :usual {} :looks {:looks {0 nil 1 nil}} :rules {:names #{}}) doubts (fn [state by-had] (:doubts (place/doubting level (for [look (range 20)] [state [look :a] by-had (constantly 0.1)])))) sure #(+ (% 0) (% 1))]
    (is (= (doubts one {nil {:p 2}}) (doubts state {{:hand 0 :mode 0} {:p 2}})))
    (is (< 0.9 (sure (doubts state (by [:hand :mode] {[0 0] {:p 1} [0 1] {:p 1}})))) "it does the same each time")
    (is (< (sure (doubts state (by [:hand :mode] {[0 0] {:p 1} [0 1] {:q 1}}))) 0.6) "or not, and then it is either that or by what the agent had")
    (is (= [0.25 0.25 0.25 0.25] (mapv double (doubts state (by [:hand :mode] {[0 0] {:p 1}})))) "once tells nothing")))

(deftest what-was-asked-before-is-not-worked-out-again
  ;; as long as the state has what was `:priced`. That is asked with all that it depends on: what came before and since, what is
  ;; likely if nothing is known, how often it matters, and how sure one may be of what came
  (let [cases [[one nil (by [:hand] {[0] {:p 1} [1] {:q 2}})] [one (by [:hand] {[0] {:p 1} [1] {:q 2}}) (by [:hand] {[2] {:q 1}})] [one (by [:hand] {[0] {:p 1}}) (by [:hand] {[1] {:q 2} [2] {:q 1}})]
               [two (by [:hand :mode] {[0 0] {:p 2} [1 0] {:p 1} [0 1] {:q 3}}) (by [:hand :mode] {[0 1] {:q 1} [1 1] {:r 1}})] [three nil (by [:hand :mode :mood] {[0 1 1] {:q 1} [1 0 1] {:r 1} [1 1 0] {:p 4}})]]
        run-cost place/run-cost worked-out (atom 0)]
    (doseq [[state :as all] (vals (group-by first cases)) :let [kept (assoc (first state) :priced (volatile! {})) questions (for [[_ known came] all level [level (assoc level :guarded 0.3) (assoc level :doubts [0.4 0.3 0.2 0.1])] base [base {:p 0.2 :q 0.7 :r 0.1}]] [level known came base])
                                                                 ask (fn [state] (mapv (fn [[level known came base]] (place/guarded-cost state level known came base)) questions)) plain (ask (first state))]]
      (is (= (count questions) (count (distinct plain))) "each is another question")
      (is (= plain (ask kept)) "to the last digit")
      (with-redefs [place/run-cost (fn [& asked] (swap! worked-out inc) (apply run-cost asked))]
        (is (= plain (ask kept)))
        (is (= 0 @worked-out))))))

(deftest what-was-asked-of-another-agent-is-asked-again
  ;; what the state has `:priced` goes by the senses that are the agent's own, and by how many looks each of them knows
  (let [known (by [:hand :mode] {[0 0] {:p 3} [1 1] {:q 2}}) came (by [:hand :mode] {[0 1] {:p 1}}) more (assoc-in two [:senses :mode :looks] (zipmap (range 9) (repeat nil))) cost (fn [state] (place/guarded-cost state level known came base)) kept (volatile! {})]
    (is (apply distinct? (map cost [one two more])))
    (doseq [state [one two more one]] (is (= (cost state) (cost (assoc state :priced kept)))))))

(deftest a-long-run-is-as-surprising-as-its-parts
  ;; what came so often is less likely than any number can tell, but not how surprising it is
  (let [sure {:doubts [0.0 0.0 0.0 1.0]} run {:p 40 :q 30 :r 30} cost (fn [known outs] (place/run-cost sure known outs base)) times (fn [n] (update-vals run #(* n %)))]
    (is (close? 1.0 (/ (cost nil (times 40)) (reduce + (map #(cost (times %) run) (range 40))))))
    (is (< 3000.0 (cost nil (times 40)) 5000.0)))
  (testing "and it tells how much is in doubt"
    (let [doubts (fn [n] (:doubts (place/doubting {} [[one [:x :a] {nil {:p n :q n}} (constantly 0.5)]])))]
      (is (< 0.8 (peek (doubts 100)) (peek (doubts 2000)))))))

(deftest how-often-it-matters-is-learned
  (let [state (assoc one :usual {} :looks {:looks {0 nil 1 nil}} :rules {:names #{}}) rows (fn [outs] (into {} (for [look (range 20) hand [0 1]] [[look :a {:hand hand}] {(outs hand) 3}]))) told #(:guarded (place/guarding state level [[{:names #{}} (constantly 0.5) (rows %)]]))]
    (is (< (told {0 0 1 0}) 0.05 0.25 (told {0 0 1 1})))))

(deftest rows-are-read-as-rules
  (let [state (assoc one :senses {:hand {:looks {0 nil 1 nil 2 nil}} :eye {:looks {0 nil 1 nil 2 nil}}} :usual {} :looks {:looks {0 nil 1 nil 2 nil}} :rules {:names #{}}) far [:to 7 [:b]]
        read-off (fn [rows] (sort-by (comp - :weight) (map #(update % :weight deref) (place/place-rules state (assoc level :alike 0.9 :along {true 0.1 false 0.9}) {:to (constantly 0.5) :other (constantly 1.0) :known rows} nil any?))))
        likeliest (fn [rows] (dissoc (first (read-off rows)) :weight :of))]
    (testing "what changes a place"
      (is (= {:signal :a :guard {:shows {:eye #{0}}} :effects [{:target :current-place :before #{[:eye 0]} :after #{[:eye 1]}}]} (likeliest {[0 :a {:hand 1}] {1 6}})) "who always had the same is told of no guard")
      (is (= {:signal :a :guard {:shows {:eye #{0}} :agent {:hand #{1}}} :effects [{:target :current-place :before #{[:eye 0]} :after #{[:eye 1]}}]} (likeliest {[0 :a {:hand 0}] {0 6} [0 :a {:hand 1}] {1 6}}))))
    (testing "what changes the agent asks what it had, and is no change of the place"
      (is (= {:signal :a :guard {:shows {:eye #{2}} :agent {:hand #{0}}} :effects [{:target :agent :before #{[:hand 0]} :after #{[:hand 1]}}]} (likeliest {[[2 :hand 0] :a] {1 4}}))))
    (testing "a way that is open to one and not to the other"
      (is (= {:signal :b :guard {:shows {:eye #{0}} :agent {:hand #{1}}} :to far} (likeliest {[0 :b {:hand 0}] {0 6} [0 :b {:hand 1}] {far 6}}))))
    (testing "what changes nothing is no rule, nor is how the agent came"
      (is (= [] (read-off {[0 :a {:hand 0}] {0 3} [0 :a {:hand 1}] {0 2} [[0 :hand 1] :a] {1 5} [nil ::place/first] {0 1} [0 nil] {1 2} [nil ::place/left] {0 1}}))))
    (testing "how sure it is goes with how often it was so"
      (let [weight (fn [n] (:weight (first (read-off {[0 :a {:hand 1}] {1 n}}))))] (is (< (weight 1) (weight 3) (weight 9) 1.0))))))

(defn- by-chance "So much came of the rows, by a roll." [r rows outs most]
  (into {} (keep (fn [row] (let [came (into {} (keep (fn [out] (let [n (rng/next-int! r (inc most))] (when (pos? n) [out n])))) (outs row))] (when (seq came) [row came])))) rows))

(deftest rules-tell-of-all-that-comes-again
  ;; each tells of a part of what is foretold. What came of a row in this visit is known whatever tells of
  ;; the place, so there they make up all of it, to who has what was had then
  (doseq [[own hads] [[#{:hand} [{:hand 0} {:hand 1}]] [#{} [nil]]] seed (range 12)]
    (let [r (rng/make-rng seed) far [:to 7 [:b]] farther [:to 8 [:c]] ways [:step far farther] state {:its-own own :senses (zipmap (conj own :eye) (repeat {:looks {0 nil 1 nil 2 nil}})) :usual {:a {:step 3 :link 1 :same 2}} :looks {:looks {0 nil 1 nil 2 nil}} :rules {:names #{:a :b}}}
          level {:doubts [0.1 0.2 0.3 0.4] :guarded 0.2 :alike 0.8 :along {true 0.3 false 0.7}} to (constantly 0.1) at (for [look [0 1] signal [:a :b] had hads] (place/row look signal had)) of-hand (when (seq own) (for [look [0 1] was [0 1]] [[look :hand was] :a]))
          roll (fn [places] (merge {[nil ::place/first] {0 1}} (by-chance r at (constantly places) 2) (by-chance r of-hand (constantly [0 1 2]) 2)))
          known (when (even? seed) (roll (into [0 1 2] ways))) rows (roll (into [0 1 2] ways)) places (fn [n] (vec (repeatedly n #(roll [0 1 2 :out])))) may-stand [[0.5 (places (inc (mod seed 3)))] [0.2 (places 1)] [0.3 nil]] ; at each of so many places that stands
          by-it (fn [there rows] (reduce + (for [[row outs] (place/together state rows)] (place/as-stands state level row (into [] (keep #(get (place/together state %) row)) there) outs))))
          each (fn [rows] (map (fn [[p there]] (* p (Math/exp (- (by-it there rows))))) may-stand)) whichever (fn [rows] (- (Math/log (reduce + (each rows))))) odds (let [all (each (place/plain rows))] (map #(/ % (reduce + all)) all))
          cost #(place/place-cost state level to whichever (place/together state known) %)
          rules (place/place-rules state level {:to to :other whichever :known known :standing (map (fn [i p [_ there]] [(delay p) i there]) (range) (butlast odds) may-stand)} rows any?)]
      (is (not-any? #(= :out (:to %)) rules) "one that tells of a way tells where to")
      (is (every? seq (mapcat (comp vals :agent :guard) rules)) "none asks for what can not be")
      (doseq [[[look signal had :as row] outs] rows :when look out (keys outs) :let [[at sense was] (if (vector? look) look [look]) had (if sense {sense was} had)] :when (not= out (or was at))
              :let [comes (Math/exp (- (cost rows) (cost (update-in rows [row out] inc))))
                    told (filter (fn [{:keys [guard effects to] :as rule}]
                                   (and (= signal (:signal rule)) (= (boolean sense) (= :agent (:target (first effects)))) (true? (place/holds? guard {:shows {:eye at} :agent had})) (= out (or to (second (first (:after (first effects)))))))) rules)]]
        (is (close? comes (reduce + 0.0 (map (comp deref :weight) told))) (pr-str own seed row out))))))

(deftest a-guard-that-asks-for-what-is-not-told-is-unknown
  (let [guard {:at #{[0 0]} :shows {:look #{1 2}} :agent {:hand #{0}}} here {:at [0 0] :shows {:look 1} :agent {:hand 0}}]
    (is (true? (place/holds? guard here)))
    (is (true? (place/holds? {} {})) "one that asks for nothing holds everywhere")
    (is (= [true false] (map #(place/holds? {:there {[7 []] {:look #{nil}}}} {:there {[7 []] %}}) [{} {:look 3}])) "one may ask that nothing is known of another place")
    (is (= [true :unknown] (map #(place/holds? {:there {[7 []] {:look %}}} {:there {[8 []] {:look 3}}}) [#{nil} #{3}])) "it is not among those that are known of")
    (is (= :unknown (place/holds? {:there {[7 []] {:look #{nil}}}} {})) "but it has to be told")
    (doseq [other [(assoc here :at [0 1]) (assoc here :shows {:look 3}) (assoc here :agent {:hand 1})]] (is (false? (place/holds? guard other))))
    (doseq [part [:at :shows :agent]] (is (= :unknown (place/holds? guard (dissoc here part))) part))
    (is (false? (place/holds? guard {:shows {:look 3}})) "what is told is against it already")))

;; ---------------------------------------------- what changes at a place is no way in the frame

(defn- cells [w h] (set (for [x (range w) y (range h)] [x y])))
(def ^:private worlds
  "In each something changes at one place by a signal, and back by the same: what opens
  and closes, and a product that is written the one way round or the other. Everywhere
  else that signal does nothing."
  {"rooms" {:places (cells 3 3) :moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} :by :e :at [1 1]}
   "algebra" {:places (cells 4 3) :moves {:times-x [1 0] :over-x [-1 0] :times-y [0 1] :over-y [0 -1]} :by :the-other-way-round :at [1 1]}})

(defn- wandered "A walk [[signal [place changed?]] ..]. Only the one place looks different once it is changed." [{:keys [places moves by at]} seed steps]
  (map (fn [[signal [place changed?]]] [signal (if (= place at) [place changed?] [place])])
       (walks/wandered {:from [[0 0] false] :signals (vec (sort (conj (keys moves) by)))
                        :leads (fn [[place changed?] signal] (if (= signal by) [place (if (= place at) (not changed?) changed?)] (let [to (mapv + place (moves signal))] [(if (places to) to place) changed?])))} seed steps)))

(defn- tried-both-ways?
  "Whether the agent changed it and changed it back, each more than once: what it saw only once may not have been so."
  [{:keys [by at]} walk]
  (let [tried (frequencies (keep (fn [[[_ from] [signal]]] (when (and (= signal by) (= at (first from))) from)) (partition 2 1 walk)))] (every? #(< 1 (get tried [at %] 0)) [true false])))

(deftest what-changes-at-a-place-is-no-way-in-the-frame
  (doseq [[name {:keys [places moves by at] :as world}] worlds seed (take 2 (filter #(tried-both-ways? world (wandered world % 200)) (range 1 50)))]
    (testing (str name " " seed)
      (let [walk (wandered world seed 200) state (walks/lived frames/nothing walk) best (first (:guesses state))
            ats (map #(@#'inference/was-at state best %) (range (count walk))) of (fn [place] (set (keep (fn [[was [_ [there]]]] (when (= place there) was)) (map vector ats walk)))) rules (@#'memory/rules-of state (:frame best))]
        (is (every? #(topology/names? rules %) (keys moves)) "where it leads on is known by rules")
        (is (not (topology/names? rules by)) "that it is back after twice is none of them")
        (is (= 1 (count (of at))) "it is one place that shows both")
        (is (= (count places) (count (distinct ats)) (count (distinct (mapcat of places)))) "as many places as there are")
        (doseq [changed? [true false] :let [there (walks/lived (assoc state :next-fit 1000000) [[nil [at changed?]]])]]
          (is (= (walks/pattern [at (not changed?)]) (frames/expected there by)) "it leads from each to the other"))))))
