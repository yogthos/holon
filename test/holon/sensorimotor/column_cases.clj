(ns holon.sensorimotor.column-cases
  "What the runtime on places wants of the pooler and the sequence memory of a column. A case takes
  the functions of a column, as `frame-runtime/make-runtime` has them for `:htm`, whatever makes
  the codes. The worlds are walks through rooms and through sums."
  (:require [clojure.test :refer [is testing]]
            [holon.columns.looks :as looks]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

;; What is seen and heard at each place of a round, one after the other, always by the same signal
(def ^:private rounds
  {"rooms" {:eye [:hall :stairs :landing :hall :cellar] :ear [:steps :steps :rain :clock :rain]}
   "algebra" {:eye [1 2 4 1 7] :ear [:odd :even :even :odd :odd]}})

(def ^:private learning {:learn? true})
(def ^:private frozen {:learn? false})
(defn- looks-of [round] (let [{:keys [eye ear]} (rounds round)] (mapv (fn [seen heard] {:eye (walks/pattern [:eye seen]) :ear (walks/pattern [:ear heard])}) eye ear)))
(defn- made [{:keys [make]} & [senses]] (make {:senses (or senses {:eye 150 :ear 150}) :signals [[0] [1]] :seed 5}))

(defn- through
  "[column told] after these looks, {sense bits}, with all that it told of each. Between two of them
  the signal is given, and what comes from `above` with it. The places are as many as the looks, so
  the map tells it that the agent was where the last one was. Where one is nil an episode is over."
  [{:keys [begin encode expect cell->sdr]} column looks & [{:keys [above how] :or {above {} how learning}}]]
  (loop [column (begin column) from nil [look & more :as looks] (seq looks) told []]
    (cond (empty? looks) [column told]
          (nil? look) (recur (begin column) nil more told)
          :else (let [[column codes] (encode (if from (expect column [0] (merge {:place (cell->sdr [0 (hash from)]) :weight 1.0 :reading 0} above) how) column) look how)]
                  (recur column look more (conj told codes))))))

(defn- shown [told] (mapv :shows told))
(defn- fails? [f] (try (f) false (catch Exception _ true)))

(defn- noisy "A look with one bit in ten elsewhere." [r look]
  (update-vals look (fn [bits] (let [at (rng/next-int! r (count bits))] (vec (sort (distinct (assoc bits at (rng/next-int! r 150)))))))))

(defn what-is-sensed-has-a-code-of-its-own
  "Whatever comes by a sense has a code, however little it is, and no other sense changes that. What
  is empty has an empty one, and what is covered has none."
  [functions]
  (let [codes (fn [& looks] (shown (second (through functions (made functions) looks))))]
    (testing "a single bit is not nothing"
      (let [[one other nothing covered] (codes {:eye [3] :ear []} {:eye [70] :ear []} {:eye [] :ear []} {:ear []})]
        (is (every? seq (map :eye [one other])))
        (is (not= (:eye one) (:eye other)))
        (is (= [[] [] {:ear []}] [(:ear one) (:eye nothing) covered]))))
    (doseq [round (keys rounds) :let [looks (looks-of round)]]
      (testing round
        (is (= (map :eye (apply codes looks)) (map :eye (apply codes (map (fn [look other] (assoc look :ear (:ear other))) looks (reverse looks))))
               (map :eye (apply codes (map #(dissoc % :ear) looks)))))
        (is (every? (fn [code] (and (= code (sort (distinct code))) (every? nat-int? code))) (mapcat vals (apply codes looks))))))))

(defn it-is-steady-from-the-start
  "What was met keeps its code, from the first time on, and what is nearly the same is the same look
  to a map."
  [functions]
  (doseq [round (keys rounds)
          :let [looks (looks-of round) n (count looks) r (rng/make-rng 3)
                [column told] (through functions (made functions) looks)
                [column later] (through functions column (apply concat (repeat 40 looks)))
                [_ again] (through functions column (map (partial noisy r) (apply concat (repeat 8 looks))))]]
    (testing round
      (is (= (shown told) (shown (take n later)) (shown (take-last n later))))
      (doseq [sense [:eye :ear]
              :let [[known names] (reduce (fn [[known names] code] (let [[known look] (looks/learn known code)] [known (conj names look)])) [looks/nothing []] (map sense (shown told)))]]
        (is (= (take (* 8 n) (cycle names)) (map (comp (partial looks/recognize known) sense) (shown again))) sense)))))

(defn what-was-expected-is-no-surprise
  "It tells which part of a code it did not expect, and nothing where it expected nothing: as an
  episode begins, and after all was covered. What always came after the same is no surprise."
  [functions]
  (doseq [round (keys rounds) :let [looks (looks-of round) part (fn [{:keys [new surprised shows]}] (when (or new surprised) (/ (count (mapcat val (merge new surprised))) (count (mapcat val shows)))))]]
    (testing round
      (let [[column told] (through functions (made functions) (apply concat (repeat 30 looks)))]
        (is (nil? (:surprised (first told))))
        (is (= [1 nil] [(part (second told)) (:surprised (second told))]) "it was never there before, so nothing else was foretold")
        (is (every? (fn [{:keys [surprised shows]}] (every? (fn [[sense code]] (every? (set (shows sense)) code)) surprised)) told) "it is a part of what shows")
        (is (every? #(> 1/4 (part %)) (take-last (count looks) told)))
        (let [[_ [_ covered after then]] (through functions column [(first looks) {} (nth looks 2) (nth looks 3)])]
          (is (= [{} nil nil] [(:shows covered) (:surprised covered) (:surprised after)]))
          (is (some? (:surprised then))))))))

(defn what-comes-from-above-is-not-seen
  "The code of what is sensed is the same whatever was expected."
  [functions]
  (doseq [round (keys rounds) :let [looks (apply concat (repeat 6 (looks-of round)))]]
    (testing round
      (let [codes (fn [above] (shown (second (through functions (made functions) looks {:above above}))))]
        (is (= (codes {}) (codes {:place [1 4]}) (codes {:place [1 4] :agreed [2 9] :attention [5] :goals [7 8]})))))))

(defn it-has-one-owner
  "Once it learned more, what was there before is an error to every function. Copies go on alike, and
  each by itself. One that learns nothing stays as it is, and can be asked from anywhere."
  [{:keys [begin encode expect snapshot restored] :as functions}]
  (doseq [round (keys rounds) :let [looks (looks-of round) old (made functions) [column] (through functions old (concat looks looks)) data (snapshot column)]]
    (testing round
      (doseq [[what f] {"begin" begin "encode" #(encode % (first looks) learning) "encode, learning nothing" #(encode % (first looks) frozen)
                        "expect" #(expect % [0] {} learning) "snapshot" snapshot}]
        (is (fails? #(f old)) what))
      (let [on (fn [column how] (let [[column told] (through functions column (concat looks [nil] looks) {:how how})] [told (snapshot (begin column))])) copy (restored data)]
        (testing "one that learns nothing"
          (is (= (on copy frozen) (on copy frozen)))
          (is (= (snapshot (begin copy)) (peek (on copy frozen)))))
        (is (apply = (mapv #(on % learning) [column copy (restored data) (restored data)])))))))

(def all [what-is-sensed-has-a-code-of-its-own it-is-steady-from-the-start what-was-expected-is-no-surprise what-comes-from-above-is-not-seen it-has-one-owner])
