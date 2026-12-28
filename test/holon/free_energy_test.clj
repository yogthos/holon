(ns holon.free-energy-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe-sweep]
            [holon.columns.parts]
            [holon.free-energy :as fe]
            [holon.numeric :as numeric]
            [holon.rng :as rng]))

(defn- near? [a b] (< (Math/abs (- (double a) (double b))) 1.0e-9))
(def ^:private ln #(Math/log (double %)))

(deftest one-of-several-possibilities
  (is (near? 0.0 (fe/log-sum-exp [(ln 0.25) (ln 0.75)])) "one of them is true for certain")
  (is (near? (- (ln 2) 1000.0) (fe/log-sum-exp [-1000.0 -1000.0])) "also far below what exp can tell from zero")
  (is (= Double/NEGATIVE_INFINITY (fe/log-sum-exp []) (fe/log-sum-exp [Double/NEGATIVE_INFINITY])) "none is possible")
  (is (every? true? (map near? [0.2 0.8] (fe/belief [-1000.0 (+ -1000.0 (ln 4))]))) "only the differences count")
  (is (every? true? (map near? [(ln 0.2) (ln 0.8)] (fe/log-belief [3.0 (+ 3.0 (ln 4))]))))
  (is (= [1.0 0.0] (fe/belief [0.0 Double/NEGATIVE_INFINITY]))))

(deftest uncertainty
  (is (zero? (fe/entropy [1.0 0.0])))
  (is (near? (ln 4) (fe/entropy (repeat 4 0.25))))
  (is (zero? (fe/divergence [0.5 0.5] [0.5 0.5])))
  (is (near? (+ (* 0.5 (ln 2)) (* 0.5 (ln (/ 2 3)))) (fe/divergence [0.5 0.5] [0.25 0.75])))
  (is (< (* 0.4 fe/impossible) (fe/divergence [0.5 0.5] [1.0 0.0])))
  (is (near? 0.0 (fe/divergence [1.0 0.0] [1.0 0.0])) "what is not believed costs nothing"))

(deftest evidence-of-counts
  (testing "by hand: twice this and once that, of two, all rates being as likely before"
    (is (near? (ln (/ 1 12)) (fe/log-evidence [2 1] [1.0 1.0]))))
  (is (near? 0.0 (fe/log-evidence [0 0] [1.0 1.0])))
  (is (near? (fe/log-evidence [2 1 0] [0.5 0.5 0.5]) (fe/log-evidence-alike [2 1] 0.5 3)) "what never happened need not be given")
  (is (< (fe/log-evidence [5 5] [1.0 1.0]) (+ (fe/log-evidence [5 0] [1.0 1.0]) (fe/log-evidence [0 5] [1.0 1.0]))) "two things that differ are better told apart")
  (is (> (fe/log-evidence [6 6] [1.0 1.0]) (+ (fe/log-evidence [3 3] [1.0 1.0]) (fe/log-evidence [3 3] [1.0 1.0]))) "and two alike are not"))

(deftest fast-versions-say-the-same
  (let [r (rng/make-rng 5)]
    (dotimes [_ 50]
      (let [n (inc (rng/next-int! r 6)) logs (vec (repeatedly n #(* 20.0 (- (rng/next-double! r) 0.5)))) ps (fe/belief logs)]
        (is (every? true? (map near? ps (numeric/softmax-region n (double-array logs)))))
        (is (near? (* 3.0 (fe/entropy ps)) (@#'holon.agent.efe-sweep/entropy-of (double-array (map #(* 3.0 %) ps)))) "scaled by its sum")
        (let [open (rng/next-int! r 20) shut (rng/next-int! r 20) n (+ open shut)]
          (is (near? (fe/log-evidence-alike [open shut] 1.0 2) (@#'holon.columns.parts/evidence (@#'holon.columns.parts/log-factorials (+ 2 n)) open n))))))))

(deftest what-is-left-to-learn-is-what-it-would-save-to-know-the-rates
  ;; of two outcomes the rate is one number, so how uncertain they are to who knows it can be summed up over all that it may be
  (let [known (fn [a b] (let [at (fn [i] (/ (+ i 0.5) 20000.0)) likely (fn [x] (* (Math/pow x (dec a)) (Math/pow (- 1.0 x) (dec b))))
                              [all sum] (reduce (fn [[all sum] i] (let [x (at i) p (likely x)] [(+ all p) (+ sum (* p (fe/entropy [x (- 1.0 x)])))])) [0.0 0.0] (range 20000))]
                          (/ sum all)))]
    (doseq [[a b] [[1.0 1.0] [2.0 1.0] [2.0 5.0] [12.0 3.0]]]
      (is (< (abs (- (fe/to-learn [[a 1] [b 1]]) (- (fe/entropy [(/ a (+ a b)) (/ b (+ a b))]) (known a b)))) 1.0e-6) (str [a b]))))
  (testing "so many that are alike are as if each was told"
    (is (< (abs (- (fe/to-learn [[0.3 5] [2.0 1]]) (fe/to-learn (conj (vec (repeat 5 [0.3 1])) [2.0 1])))) 1.0e-12)))
  (testing "who knows next to nothing learns all that is uncertain, and what is left to chance teaches less and less"
    (is (< 0.99 (/ (fe/to-learn [[0.001 2]]) (Math/log 2.0)) 1.0))
    (is (apply > (map #(fe/to-learn [[% 2]]) [0.1 1.0 10.0 100.0])))
    (is (< 0.95 (* 4.0 50.0 (fe/to-learn [[50.0 2]])) 1.05))))

(deftest what-a-later-draw-teaches-is-what-it-would-by-all-that-may-come-before-it
  ;; Of two values as likely as each other the first draw teaches log 2 - 1/2. Then one of them came,
  ;; 2 to 1, and the next one is entropy (2/3 1/3) - 1/2 = 0.6365141683 - 0.5
  (doseq [[before teaches] (map-indexed vector [0.1931471806 0.1365141683 0.1059391566 0.0867070453])]
    (is (< (abs (- teaches (fe/to-learn [[1.0 2]] before))) 1.0e-9) before))
  (let [alone (fn [alphas] (map #(vector % 1) alphas))
        ;; everything that so many draws can show, one by one, as likely as it is
        by-all (fn by-all [alphas draws]
                 (if (zero? draws)
                   (fe/to-learn (alone alphas))
                   (reduce + (map-indexed (fn [i a] (* (/ a (reduce + alphas)) (by-all (update alphas i inc) (dec draws)))) alphas))))]
    (doseq [alphas [[0.5 0.5] [0.0005 0.0005] [2.0 1.0 0.3] [12.0 3.0] [0.001 40.0 0.2 0.2]] before (range 6)]
      (is (< (abs (- (by-all alphas before) (fe/to-learn (alone alphas) before))) 1.0e-9) (str alphas before)))
    (is (< (abs (- (by-all [0.3 0.3 0.3 2.0] 3) (fe/to-learn [[0.3 3] [2.0 1]] 3))) 1.0e-9) "so many that are alike are as if each was told"))
  (is (= [0.0 0.0] (map #(fe/to-learn [[3.0 1]] %) [0 2])) "where there is only one there is nothing to learn")
  (testing "also after many draws, and by who has seen one value all the time"
    (doseq [[a b before] [[1.0 1.0 1500] [500.0 1.0 1500] [4000.0 30.0 2500] [0.001 700.0 1200]]
            :let [ways (reductions (fn [nats i] (+ nats (Math/log (/ (- before i) (inc i))))) 0.0 (range before))
                  by-all (reduce + (map-indexed (fn [came nats] (* (Math/exp (+ nats (fe/log-evidence-of came before a b))) (fe/to-learn [[(+ a came) 1] [(+ b (- before came)) 1]]))) ways))]]
      (is (< (abs (- by-all (fe/to-learn [[a 1] [b 1]] before))) (* 1.0e-6 by-all)) (str [a b before])))))
