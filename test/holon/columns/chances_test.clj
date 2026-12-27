(ns holon.columns.chances-test
  "Which reading is kept, and which grid, is decided by how likely all was that
  came. So of all looks that may come next, and one never met, one comes: together
  they are as likely as that, and never more. Else what counts something twice
  would win by it."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.algebra-test :as algebra-test]
            [holon.columns.frames :as models]
            [holon.columns.links-test :as links-test]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.rng :as rng]))

(defn- numbered "The walk with a number for each look." [walk] (let [looks (zipmap (distinct (map second walk)) (range))] (mapv (fn [[signal look]] [signal (looks look)]) walk)))

(defn- in-rooms
  "What a random walk in a world of rooms is, [[signal look] ..], and how the
  signals move there."
  [world seed steps]
  (let [{:keys [state names]} (@#'links-test/wander world seed steps {:nothing [] :observe (fn [walk signal look] (conj walk [signal look])) :expected (constantly nil)})]
    [(numbered state) (ruled/in-any-order (map names [:a :b :c :d]) [[(names :a) (names :b)] [(names :c) (names :d)]])]))

(defn- in-algebra
  "The same if the signals are rules and the looks are statements."
  [{:keys [from step rules]} undone seed steps]
  (let [r (rng/make-rng seed)] [(numbered (reductions (fn [[_ at] rule] [rule (step at rule)]) [nil from] (repeatedly steps #(rules (rng/next-int! r (count rules)))))) (ruled/in-any-order rules undone)]))

(defn- of-length "The walks of so many steps, with how the signals move there." [steps]
  {"stairs" (in-rooms (partial @#'links-test/inside :stairs) 16 steps) "doors" (in-rooms @#'links-test/doors 5 steps)
   "powers" (in-algebra @#'algebra-test/powers [[:times-x :over-x] [:times-y :over-y]] 1 steps) "rewriting" (in-algebra @#'algebra-test/rewriting [[:expand :collect]] 2 steps)})

(def ^:private walks (of-length 24))

(defn- step "The state after the signal led to the look, by the one sense there is." [state signal look] (@#'models/step (assoc state :looks (get-in state [:senses :look])) signal look nil nil))

(defn- before
  "What is known before the walk, had these rules been known from the start."
  [walk known]
  (let [looks (distinct (map second walk))] (@#'models/lived (assoc models/nothing :senses {:look {:looks (zipmap looks (map vector looks))}}) [known] true)))

(defn- on [state [signal look]] (@#'models/reconsidered (@#'models/logged state [signal {:look look} {:look look} nil])))

(defn- chances
  "How likely all looks are together at each step of the walk."
  [walk known]
  (map (fn [state [signal _]] (reduce + (for [look (conj (keys (get-in state [:senses :look :looks])) :unmet)] (Math/exp (- (:surprise state) (:surprise (step state signal look)))))))
       (reductions on (before walk known) walk) walk))

(deftest what-is-learned-of-a-signal-is-no-gain-for-what-it-did-before
  ;; more is known of a signal each time it comes, so what it did before is less
  ;; surprising by now. That says nothing of the look that comes
  (doseq [[what [walk]] walks]
    (testing what
      (is (every? #(< % 1.000001) (chances walk ruled/links-only))))))

(deftest one-of-all-looks-comes
  (doseq [[what [walk true-rules]] walks [how known] [["by links alone" ruled/links-only] ["each signal its own way" (ruled/in-any-order (distinct (keep first walk)) [])] ["as they do" true-rules]]
          :let [[start & more] (chances walk known)]]
    (testing (str what ", " how)
      (is (< (abs (- 1.0 start)) 1e-9) "it may find itself anywhere")
      (is (every? #(< % 1.000001) more) "nothing counts twice")
      (is (every? #(< (if (= known ruled/links-only) 0.999 0.8) %) more) "and only what is too unlikely to be kept is left out"))))

(deftest one-of-all-looks-comes-in-the-next-visit-too
  ;; after 40 steps the agent does not know any more where it is, and goes on. By
  ;; now frames are known that a place may be, and what came of signals there
  (doseq [[what [walk known]] (of-length 64) :let [walk (map-indexed (fn [i [signal look]] [(when (not= i 40) signal) look]) walk) [start & more] (drop 40 (chances walk known))]]
    (testing what
      (is (< (abs (- 1.0 start)) 1e-9) "it may find itself anywhere")
      (is (every? #(< 0.8 % 1.000001) more) "and nothing that came decides what it might have been"))))

(deftest which-reading-is-ahead-is-nothing-to-the-others
  ;; another look came of the signal: it changed what is there, or it led on. What
  ;; it does next is one thing by the first reading, and another by the second
  (let [walk [[nil 0] [:e 1] [:e 2]] state (assoc (reduce on (before walk ruled/links-only) (pop walk)) :again 100) [here gone :as both] (map #(assoc % :cost 0.0) (:guesses state))
        after (fn [guesses look] (let [now (on (@#'models/noted (assoc state :guesses (vec guesses))) [:e look])] [(:surprise now) (into {} (map (juxt (juxt :rows :frame :at) :cost)) (:guesses now))]))]
    (is (= [1 2] (map (comp count :pieces) both)) "one is where it was, one went on")
    (doseq [look [0 1 2] :let [[surprise costs] (after [here gone] look) [surprise' costs'] (after [gone here] look)]]
      (testing look
        (is (= (set (keys costs)) (set (keys costs'))))
        (is (every? (fn [[guess cost]] (< (abs (- cost (get costs' guess ##Inf))) 1e-9)) costs) "each goes on as likely as before")
        (is (< (abs (- surprise surprise')) 1e-9) "and so does the look")))))

(deftest nothing-that-came-was-held-to-be-impossible
  ;; How much is left open is learned by how likely all that came was if nothing else was known. Some
  ;; of it tells only that the agent was gone, and then it is not asked how likely the place is where it went
  (doseq [what ["doors" "powers" "rewriting"] :let [[walk] (walks what)]]
    (testing what
      (let [all (atom []) doubting place/doubting]
        (with-redefs [place/doubting (fn [memory runs] (swap! all into runs) (doubting memory runs))]
          (reduce on (before walk ruled/links-only) walk))
        (is (some (fn [[_ outs]] (contains? outs :out)) @all) "some of it tells only that")
        (is (empty? (for [[row outs base] @all out (keys outs) :when (not (< 1.0e-6 (base out) 1.0))] [row out (base out)])))))))

(deftest how-much-doubt-is-due-by-now-counts-for-all-that-came
  ;; it is asked again when twice as much is known, and the guesses are weighed again then
  (doseq [[what [walk true-rules]] walks known [ruled/links-only true-rules] :let [{:keys [guesses] :as state} (reduce on (before walk known) (take 16 walk)) costs (map :cost (@#'models/weighed state guesses)) best (reduce min costs)]]
    (testing (str what (when (= known true-rules) ", as they do"))
      (is (= 32 (:again state)) "it was asked just now")
      (is (every? #(< (abs %) 1e-9) (map #(- %1 best (:cost %2)) costs guesses)) "so to weigh them once more changes nothing"))))
