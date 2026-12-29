(ns holon.columns.column-test
  "What a column makes of its patch. Its codes are asked for what they have to do, whatever
  pooler makes them: the first tests hold for any. What the memory foretells is asked in worlds
  where it is known what was there before, and then where a map tells the place."
  (:require [clojure.edn :as edn]
            [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.column :as column]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frame-api :as frames]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

;; ------------------------------------------------------------------ two domains

(def ^:private worlds
  "A room of four by four, where what would lead out of it changes nothing, and sums in a round of thirteen."
  {"rooms" {:from [0 0] :places (for [x (range 4) y (range 4)] [x y]) :signals [:a :b :c :d]
            :leads (fn [at signal] (let [to (mapv + at ({:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} signal))] (if (every? #(< -1 % 4) to) to at)))}
   "algebra" {:from 1 :places (range 13) :signals [:next :before :twice] :leads (fn [n signal] (mod (case signal :next (inc n) :before (dec n) :twice (* 2 n)) 13))}})

(defn- ways "From where by which signal one comes to a place." [{:keys [places signals leads]} place] (set (for [from places signal signals :when (= place (leads from signal))] [from signal])))
(defn- look "What is seen and heard at a place: ten of 150 inputs, and one of eight." [at] {:eye (walks/pattern at) :ear [(mod (reduce + (walks/pattern at)) 8)]})
(defn- noisy "Each of these inputs of `width` is another one once in ten times." [r width inputs] (vec (distinct (map #(if (zero? (rng/next-int! r 10)) (rng/next-int! r width) %) inputs))))
(defn- made [{:keys [signals]} & [more]] (column/make (merge {:senses {:eye 150 :ear 8} :signals signals :seed 5} more)))
(defn- tells "What a column tells of some looks, one after the other, and the column then." [column looks] (reduce (fn [[column told] look] (let [[column now] (column/encode column look)] [column (conj told now)])) [column []] looks))
(defn- codes [world looks] (mapv :shows (second (tells (made world) looks))))
(defn- both "How many of one are in the other as well." [a b] (/ (count (set/intersection (set a) (set b))) (double (count a))))
(defn- instead "The same inputs of `width`, but for so many of them others are on." [r width others inputs] (into (vec (drop others inputs)) (take others (remove (set inputs) (rng/sample-indices r width (+ others (count inputs)))))))

;; --------------------------------------------------------------- codes, by any pooler

(deftest what-is-sensed-has-a-code-at-once
  (doseq [[name {:keys [places] :as world}] worlds]
    (testing name
      (let [{eyes :eye ears :ear} (apply merge-with into (map #(update-vals % vector) (codes world (map look places))))]
        (is (apply distinct? eyes) "each look has one of its own, the first time that it comes")
        (is (every? #(and (seq %) (every? nat-int? %) (apply < %)) (concat eyes ears)))
        (is (empty? (set/intersection (set (apply concat eyes)) (set (apply concat ears)))) "no column is of two senses"))
      (let [[one other nothing covered] (codes world [{:eye [3] :ear []} {:eye [70] :ear []} {:eye [] :ear [0]} {:ear [0]}])]
        (is (every? seq [(:eye one) (:eye other)]) "one input is not nothing")
        (is (not= (:eye one) (:eye other)))
        (is (= [] (:ear one) (:eye nothing)))
        (is (= [:ear] (keys covered)) "what is covered is not told of")))))

(deftest a-code-stays-whatever-came-between
  (doseq [[name {:keys [places] :as world}] worlds]
    (testing name
      (let [r (rng/make-rng 7) looks (map look places) [column before] (tells (made world) looks)
            [column] (tells column (map (fn [[_ at]] (update (look at) :eye (partial noisy r 150))) (walks/wandered world 5 2000))) [_ after] (tells column looks)]
        (is (= (map :shows before) (map :shows after)))))))

(deftest what-is-alike-shares-as-much
  (doseq [[name {:keys [places] :as world}] worlds others [1 2 5 10]]
    (testing (str name ", " others " of ten inputs are others")
      (let [r (rng/make-rng 11) sees (map walks/pattern places) as-much (- 1.0 (/ others 10.0))
            [these those] (split-at (count places) (map :eye (codes world (map #(hash-map :eye %) (concat sees (map (partial instead r 150 others) sees)))))) shares (map both these those)]
        (is (every? #(< -0.2 (- % as-much) 0.2) shares) (pr-str shares))
        (is (< -0.1 (- (/ (reduce + shares) (count shares)) as-much) 0.1))))))

(deftest no-sense-changes-the-code-of-another
  (doseq [[name {:keys [places] :as world}] worlds]
    (testing name
      (let [looks (map look places) eyes (fn [looks] (map :eye (codes world looks)))]
        (is (= (eyes looks) (eyes (map #(assoc % :ear (:ear %2)) looks (rest (cycle looks)))) (eyes (map #(assoc % :ear []) looks)) (eyes (map #(dissoc % :ear) looks))))
        (is (= (map :ear (codes world looks)) (map :ear (codes world (map #(dissoc % :eye) looks)))))))))

(deftest what-is-cut-is-told
  (doseq [[name {:keys [places] :as world}] worlds :let [cuts (fn [more] (set (map :cut (second (tells (made world more) (map look places))))))]]
    (testing name
      (is (= #{{:eye 2}} (cuts {:active 8})) "ten inputs, and eight columns for them")
      (is (= #{nil} (cuts {:active 10}) (cuts {}))))))

(def ^:private budget {:guesses 8 :ways 0 :asked {:rules 1 :ties 0 :readings 0}})

(defn- mapped
  "What a map makes of a walk that knows of nothing before: how surprising all of it was, and which
  moments it takes for the same look and for the same place."
  [walk shown]
  (let [[state nats] (reduce (fn [[state nats] [[signal] shows]] (let [{:keys [state log-likelihood]} (frames/observe-transition state {:signal signal :shows shows} budget)] [state (- nats log-likelihood)])) [frames/nothing 0.0] (map vector walk shown))
        looks (mapv #(nth % 2) (:log state)) first-one (into {} (reverse (map-indexed (fn [i look] [look i]) looks)))]
    {:nats nats :looks (mapv first-one looks) :places (mapv #(frames/place-ref state %) (range (count walk)))}))

(deftest the-map-by-codes-is-the-map-by-what-is-sensed
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world 3 64) looks (map (comp look second) walk) [raw coded] (map (partial mapped walk) [looks (codes world looks)])]
        (is (= (:looks raw) (:looks coded)) "the same looks")
        (is (apply = (map (fn [{:keys [places]}] (mapv #(.indexOf places %) places)) [raw coded])) "at the same places, whatever they are called")))))

(defn- twenty "What is seen at a place: twenty of 200 inputs." [at] (rng/sample-indices (rng/make-rng (reduce + 1 (walks/pattern at))) 200 20))

(deftest with-wrong-inputs-the-map-by-codes-foretells-as-much
  ;; one input in ten is a wrong one, and it goes by the first steps, so nothing had time to be learned
  (doseq [[name world] worlds seed [9 10 11]]
    (testing (str name " " seed)
      (let [r (rng/make-rng (+ 100 seed)) walk (walks/wandered world seed 60) looks (mapv (fn [[_ at]] {:eye (noisy r 200 (twenty at))}) walk)
            [raw coded] (map (partial mapped walk) [looks (mapv :shows (second (tells (made world {:senses {:eye 200}}) looks)))])]
        (is (= (:looks raw) (:looks coded)))
        (is (< (:nats coded) (+ 1.0 (:nats raw))) (str (:nats coded) " nats, and " (:nats raw) " by what was sensed"))))))

;; ----------------------------------------------------------------- what was foretold

(defn- seen "A walk with what is sensed on it, [[signal place look] ..], and some places may show something `else`." [world seed steps & [else]] (mapv (fn [[signal at]] [signal at (merge (look at) (get else at))]) (walks/wandered world seed steps)))
(defn- known-to-be "What a column is told of a place by a map that is sure of it. All maps here have the same number for it." [at] {:place (topology/cell->sdr [0 (if (int? at) at (hash at))]) :weight 1.0 :reading 0})
(defn- pairs "From where by which signal each moment of a walk came, nil where an episode begins." [walk] (mapv (fn [[_ from] [signal]] (when signal [from signal])) (cons nil walk) walk))
(defn- times "How often each was there before." [xs] (second (reduce (fn [[n out] x] [(update n x (fnil inc 0)) (conj out (n x 0))]) [{} []] xs)))
(def ^:private as-it-was "Of both senses something was foretold, and it came." {:eye [] :ear []})
(defn- as-learned? "Whether two columns learned the same. That is megabytes of text, so nothing is to print it." [one other] (= (:memories (column/snapshot one)) (:memories (column/snapshot other))))
(defn- refused "What is told of an error that was foreseen, nil if there is none or it is of another kind." [f] (try (f) nil (catch Exception e (ex-data e))))
(defn- unforetold "What came that nothing had foretold, whether anything else was or not." [told] (select-keys told [:new :surprised]))

(defn- went
  "Goes a walk with a column whose map makes no mistake, and with what comes from `above`, that is
  asked for at each step: [column told]. The walk begins an episode."
  [column walk & [{:keys [above how]}]]
  (let [[column told] (reduce (fn [[column told from] [signal at look]]
                                (let [column (if signal (column/expect column signal (merge (when above (above)) (known-to-be from)) how) (column/begin column)) [column now] (column/encode column look how)] [column (conj told now) at]))
                              [column [] nil] walk)]
    [column told]))

(deftest what-came-once-is-foretold-and-nothing-else
  (doseq [[name {:keys [places] :as world}] worlds]
    (testing name
      (let [walk (seen world 3 400) [_ told] (went (made world) walk) came (pairs walk)]
        (is (= (set (mapcat (partial ways world) places)) (set (remove nil? came))) "it went each signal from each place")
        (is (= (map (fn [pair n {:keys [shows]}] (cond (nil? pair) {} (zero? n) {:new shows} :else {:surprised as-it-was})) came (times came) told) (map unforetold told)) "the first time all of it is new, and then nothing, whatever the way there was")
        (is (= (map some? came) (map (comp some? :context) told)))))))

(deftest what-changes-is-a-surprise-once-by-each-way-there
  (doseq [[name {:keys [places] :as world}] worlds [what before after] [["another look" nil (walks/pattern :another)] ["it is gone" nil []] ["there was nothing" [] (walks/pattern :another)]]]
    (testing (str name ", " what)
      (let [place (nth places 6) [column] (went (made world) (seen world 3 400 (when before {place {:eye before}}))) on (seen world 5 250 {place {:eye after}}) [_ told] (went column on)
            [_ & moments] (map (fn [pair n [_ at] told] {:pair pair :other? (and (= place at) (zero? n)) :told (unforetold told)}) (pairs on) (times (pairs on)) on told) {other true known false} (group-by :other? moments)]
        (is (= #{{:surprised as-it-was}} (set (map :told known))) "all else is as it was, and so is this once it came")
        (is (= (ways world place) (set (map :pair other))))
        (is (every? (fn [{{:keys [new surprised]} :told}] (and (nil? new) (< 30 (count (:eye surprised))) (= [] (:ear surprised)))) other) "only what is seen is another, also if that is nothing")))))

(deftest what-does-not-come-so-many-times-is-forgotten
  (doseq [[name {:keys [signals] :as world}] worlds lasts [1 2 3 7 10] [misses foretold?] [[(dec lasts) true] [lasts false]]]
    (testing (str name ", " misses " of " lasts " times")
      (let [here (look 5) other (look 6) again (fn [column look] (column/encode (column/expect (first (column/encode (column/begin column) here)) (first signals) (known-to-be 5)) look))
            column (nth (iterate #(first (again % other)) (first (again (made world {:lasts lasts}) here))) misses) {:keys [surprised new]} (second (again column here))]
        (is (nil? new))
        (is (= foretold? (= as-it-was surprised)))))))

(defn- up-to-chance
  "What is seen where that is up to chance, for each time that a place was come to by a way known before: which
  columns are a `:surprise`, and which are of nothing that came the last ten times (`:rare`), or fewer if it was
  not there as often (`:often`). With the chance `p` it is something else: always the same, or never twice."
  [world p same?]
  (let [r (rng/make-rng 17) walk (mapv (fn [[signal at look]] [signal at (if (< (rng/next-double! r) p) (assoc look :eye (if same? (walks/pattern [:else at]) (rng/sample-indices r 2000 10))) look)]) (seen world 3 1500))
        [_ told] (went (made world {:senses {:eye 2000 :ear 8}}) walk) codes (map (comp :eye :shows) told)
        last-ten (second (reduce (fn [[came out] [pair code]] [(update came pair #(take 10 (cons code %))) (conj out (came pair))]) [{} []] (map vector (pairs walk) codes)))]
    (for [[pair code before {:keys [surprised]}] (map vector (pairs walk) codes last-ten told) :when (and pair before)]
      {:surprise (:eye surprised) :rare (remove (set (apply concat before)) code) :often (count before)})))

(deftest in-a-world-of-chance-it-is-surprised-as-often-as-chance-has-it
  (doseq [[name world] worlds p [0.05 0.2 0.5] same? [false true]]
    (testing (str name ", " (if same? "one other look" "always another look") " with the chance " p)
      (let [moments (up-to-chance world p same?) often (filter #(= 10 (:often %)) moments) share (/ (count (filter #(< 20 (count (:surprise %))) often)) (double (count often)))
            not-for-ten (fn [p] (* p (Math/pow (- 1.0 p) 10.0))) by-chance (if same? (+ (not-for-ten p) (not-for-ten (- 1.0 p))) (+ p (not-for-ten (- 1.0 p))))]
        (is (= (map :rare moments) (map :surprise moments)) "a surprise is what did not come the last ten times, and nothing else")
        (is (< (Math/abs (- share by-chance)) (+ 0.005 (* 3.0 (Math/sqrt (/ (* by-chance (- 1.0 by-chance)) (count often)))))) (str share " of " (count often) ", by chance " by-chance))))))

(deftest it-goes-by-the-place-and-the-signal-and-not-by-the-way
  (doseq [[name world] worlds]
    (testing name
      (let [walk (seen world 3 400) [_ told] (went (made world) walk) cells (dissoc (update-vals (group-by first (map vector (pairs walk) (map :context told))) (fn [all] (distinct (map second all)))) nil)]
        (is (every? #(= 1 (count %)) (vals cells)) "the same cells however it came there")
        (is (apply distinct? (vals cells)) "and others for each pair, also if they lead to the same look")))))

(deftest what-is-covered-changes-nothing
  (doseq [[name {:keys [signals] :as world}] worlds]
    (testing name
      (let [walk (seen world 3 150) [column] (went (made world) walk) before (column/snapshot column) on (seen world 4 60) from (second (peek walk)) at (fn [column from look] (column/encode (column/expect column (first signals) (known-to-be from)) look))]
        (testing "all of it"
          (let [[dark told] (at column from {}) after (:memories (column/snapshot dark)) [lit told-then] (at dark from (look from)) [_ told-later] (at lit from (look from))]
            (is (= {:shows {}} told))
            (is (true? (= (:memories before) after)))
            (is (= [:shows] (keys told-then)) "nothing was seen where it came from")
            (is (some? (:surprised told-later)))))
        (testing "one sense"
          (let [[all told] (went (column/restored before) on) [blind told-blind] (went (column/restored before) (map (fn [[signal at look]] [signal at (dissoc look :eye)]) on))
                memory (fn [column sense] (get-in column [:memories sense])) ear (fn [told] (map (juxt (comp :ear :shows) (comp :ear :new) (comp :ear :surprised)) told))]
            (is (= (ear told) (ear told-blind)))
            (is (not-any? :eye (mapcat vals (map #(dissoc % :context) told-blind))))
            (is (true? (= [(memory before :eye) (memory (column/snapshot all) :ear)] (map (partial memory (column/snapshot blind)) [:eye :ear]))))))))))

(deftest what-comes-from-above-is-neither-seen-nor-a-surprise
  (doseq [[name {:keys [signals] :as world}] worlds]
    (testing name
      (let [r (rng/make-rng 5) walk (seen world 3 200 {(nth (:places world) 2) {:eye []}}) somewhere #(:place (known-to-be [:goal (rng/next-int! r 9)])) [column as-it-is] (went (made world) walk)]
        (is (= (map :shows as-it-is) (codes world (map peek walk))) "the codes are the same if nothing was expected")
        (doseq [[what above] {"always the same is agreed" (constantly {:agreed (somewhere)})
                              "all of it, and something else each time" (fn [] {:agreed (somewhere) :attention (somewhere) :goals (distinct (concat (somewhere) (somewhere)))})}]
          (testing what
            (let [[other told] (went (made world) walk {:above above})]
              (is (= as-it-is told))
              (is (true? (as-learned? column other)) "it leaves nothing behind")
              (is (= [:shows] (keys (second (column/encode (column/expect other (first signals) (above)) (look 3))))) "alone it foretells nothing"))))))))

;; ------------------------------------------------------------- where a map has the agent

(deftest a-place-is-the-likeliest-by-all-readings
  (let [belief [{:place [0 3] :weight 0.375 :reading :a} {:place [0 4] :weight 0.25 :reading :b} {:place [0 4] :weight 0.1875 :reading :c} {:place nil :weight 0.1875}]]
    (is (= {:place [0 4] :weight 0.4375 :reading :b} (column/likeliest belief) (column/likeliest (reverse belief)))))
  (is (= [nil nil] (map column/likeliest [[] [{:place nil :weight 1.0}]]))))

(deftest of-places-as-likely-it-is-always-the-same-one
  (doseq [[name {:keys [places]}] worlds]
    (testing name
      (let [r (rng/make-rng 13) names (map (partial vector 0) places) orders (fn [belief] (repeatedly 20 #(mapv (vec belief) (rng/permutation r (count belief))))) chosen (fn [belief] (distinct (map column/likeliest (orders belief))))]
        (doseq [names [(take 4 names) names]] (is (= 1 (count (chosen (map-indexed (fn [i place] {:place place :weight 0.0625 :reading i}) names)))) "each place by one reading"))
        (is (= 1 (count (chosen (for [[i place] (map-indexed vector (take 3 names)) [k weight] [[:a 0.1] [:b 0.2] [:c 0.03]]] {:place place :weight weight :reading [i k]}))))
            "nor does it matter in what order the weights are added")
        (is (= 1 (count (chosen (for [i (range 12)] {:place (first names) :weight 0.0625 :reading [i :a]})))) "nor which of its readings comes first")))))

(defn- came "The column once a signal led from a `place` that the map had the agent at so `sure`ly, and what it tells of the `look` that came." [column signal place sure look & [how]]
  (column/encode (column/expect (first (column/encode (column/begin column) {:eye (walks/pattern :before)} {:learn? false})) signal (assoc (known-to-be place) :weight sure)) look how))
(defn- foretells? "Whether that look is foretold there, all of it." [column signal place look] (= {:surprised {:eye []}} (unforetold (second (came column signal place 1.0 look {:learn? false})))))

(deftest what-is-learned-goes-by-how-sure-the-place-is
  ;; the agent was somewhere else than its map had it, so what came there is not what comes at that place
  (doseq [[name {:keys [places signals] :as world}] worlds [sure speaks] [[1.0 10] [0.8 6] [0.6 2] [0.5 1] [0.4 0] [0.2 0] [0.01 0]]]
    (testing (str name ", a place that is as sure as " sure)
      (let [signal (first signals) place (nth places 6) [wrong right] (map #(hash-map :eye (walks/pattern [:came %])) [:wrong :right])
            mistaken #(first (came (made world) signal place sure wrong)) foretold? #(foretells? %1 signal place %2)]
        (is (= speaks (loop [column (mistaken) n 0] (if (and (< n 12) (foretold? column wrong)) (recur (first (came column signal place 1.0 right)) (inc n)) n)))
            "so many visits it speaks for what never came there")
        (is (foretold? (first (came (mistaken) signal place 1.0 right)) right) "and where the place is sure one visit is enough")))))

(deftest what-came-at-unsure-places-adds-up
  (doseq [[name {:keys [places signals] :as world}] worlds [sure visits] [[1.0 1] [0.6 1] [0.3 2] [0.2 3]]]
    (testing (str name ", as sure as " sure)
      (let [signal (first signals) place (nth places 6) here {:eye (walks/pattern [:came :here])} columns (iterate #(first (came % signal place sure here)) (made world))]
        (is (= visits (count (take-while #(not (foretells? % signal place here)) (take 5 columns)))))))))

(deftest what-is-known-is-forgotten-by-how-sure-the-place-is
  (doseq [[name {:keys [places signals] :as world}] worlds [sure lasts] [[1.0 2] [0.4 4]]]
    (testing (str name ", as sure as " sure)
      (let [signal (first signals) place (nth places 6) [right wrong] (map #(hash-map :eye (walks/pattern [:came %])) [:right :wrong])
            known (first (came (made world {:lasts 2}) signal place 1.0 right))]
        (is (= lasts (loop [column known n 0] (if (and (< n 9) (foretells? column signal place right)) (recur (first (came column signal place sure wrong)) (inc n)) n))))))))

(deftest what-is-foretold-says-how-likely-the-place-was
  (doseq [[name {:keys [signals] :as world}] worlds]
    (testing name
      (let [signal (first signals) from (fn [place weight reading] (assoc (known-to-be place) :weight weight :reading reading)) at (fn [column from look] (column/encode (column/expect column signal from) look))
            [column] (column/encode (made world) (look 3)) [column first-time] (at column (from 3 0.7 [2 :b]) (look 4))
            [column known] (at column (from 3 0.6 [3 :a]) (look 4)) [column changed] (at column (from 3 0.5 [4 :a]) (look 5))]
        (is (= [{:weight 0.7 :reading [2 :b]} {:weight 0.6 :reading [3 :a]} {:weight 0.5 :reading [4 :a]}] (map :from [first-time known changed])) "of what is new, what came as foretold, and what did not")
        (is (nil? (:from (second (at column nil (look 4))))) "nothing was foretold from nowhere")
        (doseq [[what missing] {"how likely it is" {:reading 0} "which reading it is from" {:weight 1.0}
                                "a weight that is none" {:weight 0.0 :reading 0} "a weight above all" {:weight 2.0 :reading 0} "a weight that is no number" {:weight ##NaN :reading 0}}]
          (testing what (is (= [:weight :reading] (keys (refused #(column/expect column signal (assoc missing :place (:place (known-to-be 3))))))))))))))

(deftest what-surprised-it-is-proposed-with-the-place-it-went-by
  (doseq [[name {:keys [places signals] :as world}] worlds]
    (testing name
      (let [signal (second signals) place (nth places 6) here {:eye (walks/pattern [:came :here]) :ear [1]} other {:eye (walks/pattern [:came :other]) :ear [1]}
            [column] (came (made world) signal place 1.0 here) from (fn [sure reading] (assoc (known-to-be place) :weight sure :reading reading))
            lit (first (column/encode (column/begin column) here {:learn? false})) asked (fn [from look & [signal']] (second (column/encode (column/expect lit (or signal' signal) from) look {:learn? false})))
            {:keys [surprised proposes] :as told} (asked (from 0.7 [2 :b]) other)]
        (is (= {:surprised (select-keys surprised [:eye]) :signal signal :from (from 0.7 [2 :b])} proposes) "of the ear all was foretold")
        (is (< 20 (count (:eye (:surprised proposes)))))
        (is (= proposes (edn/read-string (pr-str proposes))) "it is plain data")
        (testing "how sure the place is goes with it and changes nothing else"
          (doseq [sure [0.01 0.4 1.0]]
            (is (= (-> told (assoc-in [:proposes :from :weight] sure) (assoc-in [:from :weight] sure)) (asked (from sure [2 :b]) other)))))
        (is (= told (asked (assoc (from 0.7 [2 :b]) :agreed (:place (known-to-be :there)) :goals (:place (known-to-be :goal))) other)) "nor does what comes from above")
        (is (:transition (refused #(frames/observe-transition frames/nothing {:signal nil :shows (:shows told) :proposes proposes} {}))) "no map takes it for something that was sensed")
        (testing "nothing is proposed"
          (doseq [[what told] {"if all came as it was foretold" (asked (from 1.0 0) here) "if nothing was foretold" (asked (from 1.0 0) other (first signals))
                               "if nothing was expected" (second (column/encode lit other {:learn? false})) "of what is covered" (asked (from 1.0 0) (dissoc other :eye)) "if all is covered" (asked (from 1.0 0) {})}]
            (testing what (is (not (contains? told :proposes))))))))))

(defn- goes
  "Goes on with a walk, and the map tells the column where it is: the column and the `:state` of the map then. Of
  each moment it has where it was `:told` that the agent came from, how `:sure`ly, and where the map has that
  `:then`, the `:signal` and where it came `:at`, what the column tells, `:now`, and how surprised the map was, in `:nats`."
  [agent walk]
  (reduce (fn [{:keys [column state moments]} [signal at look]]
            (let [{:keys [place weight] :as from} (when signal (column/likeliest (frames/place-belief state)))
                  [column {:keys [shows] :as now}] (column/encode (if signal (column/expect column signal (update from :place topology/cell->sdr)) (column/begin column)) look)
                  {learned :state nats :log-likelihood} (frames/observe-transition state {:signal signal :shows shows} {:asked {:rules 0 :ties 0 :readings 0}})]
              {:column column :state learned
               :moments (conj moments {:told place :sure weight :then (when signal (frames/place-ref learned (dec (count (:log state))))) :signal signal :at at :now now :nats (- nats)})}))
          agent walk))

(defn- undo [a b] [[[a b] []] [[b a] []]])
(defn- grid [a b c d] (concat (undo a b) (undo c d) [[[a c] [c a]]]))
(defn- round [on back n] (concat (undo on back) [[(vec (repeat n on)) []]]))
(defn- rules-of [pairs] (topology/by-rules nil (map (fn [[left right]] {:left left :right right :provenance #{[left right]}}) pairs) 3000))
(defn- in-words "The same rules, but no coordinates are found for them." [pairs] (with-redefs-fn {(ns-resolve 'holon.columns.grid-compiler 'commuting) (constantly {:known #{} :undone #{}})} #(rules-of pairs)))
(def ^:private numbers
  "What divides 216."
  {:from 1 :signals [:double :halve :triple :third] :leads (fn [n signal] (let [to (* n ({:double 2 :halve 1/2 :triple 3 :third 1/3} signal))] (if (and (integer? to) (zero? (mod 216 to))) to n)))})
(defn- in-a-round
  "So many places in a round. It goes on more often than back."
  [n] {:from 0 :signals [:on :back] :drawn [:on :on :back] :leads (fn [at signal] (mod (if (= :on signal) (inc at) (dec at)) n))})
(defn- doubled
  "Numbers that are doubled, and what is left of them by an odd one. By 5 it takes four times to come back, by 9 six and by 17 eight."
  [by] {:from 1 :signals [:double :halve] :drawn [:double :double :halve] :leads (fn [n signal] (mod (* n (if (= :double signal) 2 (quot (inc by) 2))) by))})

(deftest a-wrong-place-spoils-nothing-that-was-known
  (doseq [[name {:keys [places signals leads] :as world}] worlds]
    (testing name
      (let [[column] (went (made world) (seen world 3 400)) signal (first signals) here (nth places 6) elsewhere (nth places 2)
            goes-there (fn [column signal told how] (let [[column] (column/encode (column/begin column) (look here) how)] (column/encode (column/expect column signal told) (look (leads here signal)) how)))
            told (assoc (known-to-be elsewhere) :weight 0.4 :reading 1) [_ mistaken] (goes-there column signal told {:learn? false}) column (nth (iterate #(first (goes-there % signal told {})) column) 9)]
        (is (= {:weight 0.4 :reading 1} (:from mistaken)))
        (is (< 20 (count (:eye (:surprised mistaken)))))
        (is (= #{{:surprised as-it-was}} (set (for [from places signal signals :let [to (leads from signal)]] (unforetold (peek (second (went column [[nil from (look from)] [signal to (look to)]] {:how {:learn? false}})))))))
            "after nine such mistakes all is still foretold, where it was and where it was not")))))

(deftest a-surprise-where-the-agent-was-not-can-be-told-from-a-change
  ;; two places look alike. A visit begins at the one that is taken for the other, and with the next look it shows. Then the
  ;; other visit, where it is known where the agent is, and there something has changed
  (doseq [[what {:keys [signals drawn leads] :as world} [one other]] [["a corridor that goes round" (in-a-round 6) [1 4]] ["numbers that are doubled" (doubled 9) [2 7]]]]
    (testing what
      (let [[on back] signals shows #(look (if (= other %) one %)) way (take 4 (iterate #(leads % on) one))
            known (goes {:column (made world) :state (ruled/known-to (rules-of (round on back 6))) :moments []} (seen (assoc world :signals drawn) 3 40 {other (look one)}))
            kept (column/snapshot (:column known)) visit (fn [looks] (peek (:moments (goes (assoc known :column (column/restored kept)) looks))))
            mistaken (visit [[nil one (shows one)] [on (second way) (shows (second way))]])
            changed (visit (concat [[nil one (shows one)]] (for [at (butlast (rest way))] [on at (shows at)]) [[on (last way) (assoc (shows (last way)) :eye (walks/pattern :another))]]))]
        (is (every? #(< 20 (count (:eye (:surprised (:now %))))) [mistaken changed]) "both are told")
        (is (= [(:sure mistaken) (:sure changed)] (map (comp :weight :from :now) [mistaken changed])))
        (is (< (:sure mistaken) 0.5 0.9 (:sure changed)) "with how likely the place was")
        (is (not= (:told mistaken) (:then mistaken)) "the map has it elsewhere then")
        (is (= (:told changed) (:then changed)))
        (is (< (* 2 (:nats mistaken)) (:nats changed)) "and only the change is news to it")))))

(def ^:private compiled-again
  "Frames whose rules are compiled again: the world, the rules before and after, and whether the places
  that it has been to are as many then."
  {"a room gets its grid late" [(worlds "rooms") (in-words (grid :a :b :c :d)) (rules-of (grid :a :b :c :d)) =]
   "numbers get their grid late" [numbers (in-words (grid :double :halve :triple :third)) (rules-of (grid :double :halve :triple :third)) =]
   "two ends of a corridor turn out to be one" [(in-a-round 4) (rules-of (undo :on :back)) (rules-of (round :on :back 4)) >]
   "two numbers turn out to be one" [(doubled 5) (rules-of (undo :double :halve)) (rules-of (round :double :halve 4)) >]
   "a corridor turns out to be longer" [(in-a-round 6) (rules-of (round :on :back 2)) (rules-of (round :on :back 6)) <]
   "more numbers turn out to be others" [(doubled 17) (rules-of (round :double :halve 4)) (rules-of (round :double :halve 8)) <]})

(deftest what-was-learned-is-kept-when-rules-are-compiled-again
  (doseq [[what [{:keys [signals drawn] :as world} before after as-many?]] compiled-again]
    (testing what
      (let [walk (seen (assoc world :signals (or drawn signals)) 3 70) [first-part second-part] (split-at 41 walk)
            names (fn [{:keys [state]}] (count (distinct (map #(frames/place-ref state %) (range 41)))))
            known (goes {:column (made world) :state (ruled/known-to before) :moments []} first-part)
            ;; with the next look all is gone through once more by the other rules
            {:keys [moments] :as now} (goes (update known :state #(assoc % :held [after] :next-fit (count (:log %)))) second-part)
            ;; the column knows a place by its frame-invariant cell number (`topology/cell->sdr`), not by its frame id
            cell-of (comp second :told)
            pairs (map (juxt cell-of :signal) moments)
            sure-so-far (second (reduce (fn [[acc out] [pair {:keys [sure]}]]
                                          [(update acc pair (fnil + 0.0) (double (or sure 0.0)))
                                           (conj out (double (get acc pair 0.0)))])
                                        [{} []] (map vector pairs moments)))
            [learned later] (split-at 41 (map (fn [moment pair w] (assoc moment :pair pair :met? (and (:signal moment) (<= 0.5 (double w))))) moments pairs sure-so-far))
            ;; a name may have stood for several places as long as the rules were wrong
            stood-for (update-vals (group-by first (map vector (rest (map cell-of learned)) (map :at learned))) #(count (distinct (map second %))))
            {mixed true clear false} (group-by #(< 1 (stood-for (cell-of %) 1)) later) other? (fn [{:keys [now]}] (some seq (vals (:surprised now))))]
        (println " " what (names known) "places, then" (names now) "|" (count (filter (comp (set (map :pair learned)) :pair) later)) "of" (count later) "by a name and a signal from before |"
                 (count (filter other? later)) "surprises, of" (count mixed) "by a name that stood for more")
        (is (as-many? (names known) (names now)))
        (is (= (map #(if (:met? %) {:surprised as-it-was} {:new (:shows (:now %))}) clear) (map (comp unforetold :now) clear)) "what was learned by a name is foretold by it")
        (is (every? #(= 1 %) (vals (frequencies (map :pair (filter other? mixed))))) "and where that was of several places it is learned anew at once")))))

(deftest nothing-that-is-foretold-counts-as-seen
  (doseq [[name rules] {"rooms" (grid :a :b :c :d) "algebra" (undo :next :before)} :let [{:keys [signals] :as world} (worlds name)]]
    (testing name
      (let [walk (seen world 3 40) on (goes {:column (made world) :state (ruled/known-to (rules-of rules)) :moments []} walk) state (:state on) here (look 3)
            by-codes (reduce (fn [state [[signal] shows]] (:state (frames/observe-transition state {:signal signal :shows shows} {:asked {:rules 0 :ties 0 :readings 0}}))) (ruled/known-to (rules-of rules)) (map vector walk (codes world (map peek walk))))
            now (-> (:column on) (column/expect (first signals) (update (column/likeliest (frames/place-belief state)) :place topology/cell->sdr)) (column/encode here) second)]
        (is (some (comp seq :context :now) (:moments on)))
        (is (= by-codes state) "a map is the same whatever was foretold")
        (is (:transition (refused #(frames/observe-transition state (assoc now :signal (first signals)) {}))) "and takes nothing of it")))))

;; ------------------------------------------------------- seeds that nothing was chosen by

(deftest codes-keep-what-they-promise-for-seeds-that-nothing-was-chosen-by
  ;; the bounds are those of `what-is-alike-shares-as-much`. If a pooler does not keep them for these seeds, others are no way out
  (doseq [[name {:keys [places] :as world}] worlds seed [31 32 33]]
    (testing (str name " " seed)
      (let [r (rng/make-rng seed) fresh (fn [& [more]] (made world (merge {:senses {:eye 200 :ear 8} :seed seed} more)))
            codes (fn [column looks] (map (comp :eye :shows) (second (tells column (map #(hash-map :eye %) looks)))))
            looks (into (mapv twenty places) (for [n [1 2 5 10 20 40] _ (range 5)] (rng/sample-indices r 200 n))) at-first (codes (fresh) looks)]
        (testing "the same seed makes the same codes, and another one makes others"
          (is (= at-first (codes (fresh) looks)))
          (is (not-any? true? (map = at-first (codes (fresh {:seed (+ 100 seed)}) looks)))))
        (is (= #{40} (set (map (comp count distinct) at-first))) "always so many columns")
        (doseq [[n others] [[2 1] [5 1] [10 1] [10 5] [20 2] [20 10] [40 4]]]
          (testing (str "what is alike shares as much, " others " of " n " inputs being others")
            (let [these (repeatedly 10 #(rng/sample-indices r 200 n)) as-much (- 1.0 (/ others (double n)))
                  shares (map both (codes (fresh) these) (codes (fresh) (map (partial instead r 200 others) these)))]
              (is (every? #(< -0.2 (- % as-much) 0.2) shares) (pr-str shares))
              (is (< -0.1 (- (/ (reduce + shares) 10) as-much) 0.1)))))
        (testing "after all that happened, after it was stored, and when it all happens again"
          (let [sees (fn [at] (cond-> {:eye (noisy r 200 (twenty at)) :ear [(rng/next-int! r 8)]} (zero? (rng/next-int! r 10)) (dissoc :eye)))
                walk (mapv (fn [[signal at]] [signal at (sees at)]) (walks/wandered world seed 400))
                [column told] (went (fresh) walk) kept (column/snapshot column) [again told-again] (went (fresh) walk)]
            (is (= at-first (codes column looks) (codes (column/restored kept) looks)))
            (is (= told told-again))
            (is (true? (= kept (column/snapshot again))))))))))

;; ---------------------------------------------------------------------- who has it

(deftest only-the-column-that-learned-last-is-good
  (doseq [[name {:keys [signals] :as world}] worlds]
    (testing name
      (let [walk (seen world 3 40) [old] (went (made world) walk) from (known-to-be (second (peek walk))) here (peek (peek walk)) signal (first signals) [column] (column/encode (column/expect old signal from) here)]
        (doseq [[what f] {"begin" column/begin "expect" #(column/expect % signal from) "snapshot" column/snapshot
                          "encode" #(column/encode % here) "encode what is covered" #(column/encode % {}) "encode and learn nothing" #(column/encode % here {:learn? false})}]
          (testing what
            (is (= {:stale true} (refused #(f old))))
            (is (some? (f column)))))))))

(deftest copies-go-on-alike-and-each-by-itself
  (doseq [[name world] worlds]
    (testing name
      (let [[column] (went (made world) (seen world 3 120)) column (column/expect column (first (:signals world)) (assoc (known-to-be 3) :goals (:place (known-to-be 4))))
            kept (column/snapshot column) text (pr-str kept) on (seen world 4 60) here (look 5)
            on-from (fn [column] (let [[column now] (column/encode column here) [column told] (went column on)] [now told (column/snapshot column)]))]
        (is (true? (= kept (edn/read-string text))))
        (let [[one other] (repeatedly 2 #(column/restored (edn/read-string text))) gone (on-from one)]
          (is (true? (= gone (on-from column) (on-from other))) "also from where it expected something")
          (is (true? (= kept (column/snapshot (column/restored kept))))))))))

(deftest one-that-learns-nothing-stays-as-it-is
  (doseq [[name world] worlds]
    (testing name
      (let [[column] (went (made world) (seen world 3 60)) before (column/snapshot (column/begin column))
            on (seen world 4 60 {(nth (:places world) 2) {:eye []}}) ask #(went column on {:how {:learn? false}}) [after told] (ask)]
        (is (true? (= before (column/snapshot (column/begin after)) (column/snapshot (column/begin column)))))
        (is (= told (second (ask))) "it can be asked from anywhere, and as often as one likes")
        (is (some seq (mapcat (comp vals :surprised) told)))
        (is (= (first (keep :surprised told)) (first (keep :surprised (second (went column on))))) "and knows as much as one that learns")))))

(deftest what-it-tells-is-plain-data
  (doseq [[name world] worlds]
    (testing name
      (let [[_ told] (went (made world) (seen world 3 60 {(nth (:places world) 2) {:eye []}}))]
        (is (= told (edn/read-string (pr-str told))) "no array of a memory is in it")))))

(deftest what-is-not-of-the-column-is-an-error
  (doseq [[name {:keys [signals] :as world}] worlds :let [signal (first signals) here (look 3) [column] (went (made world) (seen world 3 20))]]
    (testing name
      (doseq [[what f] {"no senses" #(column/make {:senses {} :signals signals}) "a sense without a width" #(column/make {:senses {:eye nil} :signals signals})
                        "no signals" #(column/make {:senses {:eye 5} :signals []}) "a signal twice" #(column/make {:senses {:eye 5} :signals [signal signal]})
                        "an option that there is not" #(made world {:colums 9}) "more active columns than there are" #(made world {:columns 30})
                        "another sense" #(column/encode column (assoc here :nose [1])) "an input that there is not" #(column/encode column (update here :eye conj 150))
                        "one below nothing" #(column/encode column (assoc here :ear [-1])) "half an input" #(column/encode column (assoc here :ear [0.5]))
                        "a sense that is neither covered nor finds nothing" #(column/encode column (assoc here :ear nil))
                        "another signal" #(column/expect column :jump (known-to-be 3)) "a place that is no code" #(column/expect column signal (assoc (known-to-be 3) :place [3 5000]))
                        "a goal that is none" #(column/expect column signal (assoc (known-to-be 3) :goals [-1])) "something else from above" #(column/expect column signal (assoc (known-to-be 3) :wish [1 2]))}]
        (testing what (is (seq (refused f)))))
      (is (some? (:surprised (peek (second (went column (seen world 3 20)))))) "and nothing was learned by half"))))
