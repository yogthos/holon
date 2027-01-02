(ns holon.columns.readings-test
  "Which moments were at one place is told by what followed, in a ring of rooms
  and in arithmetic alike."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.readings :as readings]
            [holon.rng :as rng]))

(def ^:private worlds
  ;; in each there are places that look the same: two of four rooms in a ring, two pairs of six, and numbers of which
  ;; only the square is seen, modulo 5 and 7
  {"a ring" {:from 0 :signals [:on :back] :see [:a :b :a :c] :go (fn [at signal] (mod (+ at (case signal :on 1 :back 3)) 4))}
   "a larger ring" {:from 0 :signals [:on :back] :see [:a :b :a :c :b :d] :go (fn [at signal] (mod (+ at (case signal :on 1 :back 5)) 6))}
   "squares modulo 5" {:from 1 :signals [:next :double] :see #(mod (* % %) 5) :go (fn [x signal] (mod (case signal :next (inc x) :double (* 2 x)) 5))}
   "squares modulo 7" {:from 1 :signals [:next :double] :see #(mod (* % %) 7) :go (fn [x signal] (mod (case signal :next (inc x) :double (* 2 x)) 7))}})

(defn- walked "[places trail] of so many signals, at random or as given." [{:keys [from signals see go]} seed steps]
  (let [r (rng/make-rng seed) signals (if (number? steps) (repeatedly steps #(nth signals (rng/next-int! r (count signals)))) steps)
        places (vec (reductions go from signals))]
    [places (mapv vector (cons nil signals) (map see places))]))

(deftest what-followed-tells-which-places-were-one
  (doseq [[name world] worlds seed [1 2 3 4 5] :let [[places trail] (walked world seed 128) {:keys [same apart]} (readings/places trail)]]
    (testing (str name ", " seed)
      (is (every? (fn [[at first-there]] (or (nil? first-there) (= at (places first-there)))) (map vector places same)) "what it takes for one place is one")
      (is (not-any? (fn [[a b]] (= (places a) (places b))) apart) "and what it tells apart is not")
      (is (<= 120 (count (remove nil? same))) "it tells so of nearly all"))))

(deftest what-the-look-foretells-is-no-sign
  ;; 1 looks like 4 and 2 like 3. Twice each is of the other look every time, whichever it was
  (let [[_ trail] (walked (worlds "squares modulo 5") 1 (repeat 12 :double))]
    (is (empty? (:apart (readings/places trail))) "so nothing is told apart by it")))

(deftest what-is-not-told-stays-open
  (is (= [nil] (:same (readings/places [[nil :a]]))) "one moment")
  (is (= [nil nil nil nil] (:same (readings/places [[nil :a] [:on :b] [:on :c] [:on :d]]))) "nothing came back")
  (let [[places trail] (walked (worlds "a ring") 1 128) {:keys [same]} (readings/places (conj trail [:never :a]))]
    (is (= 4 (count (distinct (butlast same)))) "all is told of the way")
    (is (nil? (peek same)) "and not where a signal leads that was never tried")))

(deftest where-nothing-was-seen-nothing-is-told
  (doseq [[name world] worlds seed [1 2 3] :let [[places trail] (walked world seed 256) dark? #(zero? (mod (inc %) 9)) trail (vec (map-indexed (fn [i [signal look]] [signal (when-not (dark? i) look)]) trail)) {:keys [same apart]} (readings/places trail)]]
    (testing (str name ", " seed)
      (is (every? nil? (keep-indexed (fn [i first-there] (when (dark? i) first-there)) same)) "not of those moments")
      (is (every? (fn [[at first-there]] (or (nil? first-there) (= at (places first-there)))) (map vector places same)) "what it takes for one place is one")
      (is (not-any? (fn [[a b]] (= (places a) (places b))) apart) "and what it tells apart is not")))
  (let [ways @#'readings/news]
    (is (= {} (ways [nil :on :on] [:a nil :a])) "nor is it told what comes of a signal")
    (is (= (ways [nil :on :on :on] [:a :b :a :b]) (ways [nil :on :on :on :on :on] [:a :b :a :b nil nil]) (ways [:on nil :on :on :on] [nil :a :b :a :b])))))
