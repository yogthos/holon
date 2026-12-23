(ns holon.agent.distill-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.distill :as distill]))

(defn- share [xs i] (/ (nth xs i) (reduce + xs)))
(defn- expects
  "Probability of outcome `i` for a thing with these counts of its own."
  [rule own i]
  (share (mapv + rule own) i))

(deftest things-count-not-visits
  (let [once (distill/general [[0 1] [1 0] [1 0] [1 0]])
        often (distill/general [[0 90] [1 0] [1 0] [1 0]])]
    (is (< (Math/abs (- (share once 0) (share often 0))) 1e-9))))

(deftest how-much-things-differ-is-learned
  (let [same (distill/general (repeat 20 [3 3]))
        opposite (distill/general (concat (repeat 10 [6 0]) (repeat 10 [0 6])))]
    (is (< (Math/abs (- (share same 0) (share opposite 0))) 1e-9) "the same on average")
    (is (> (expects opposite [1 0] 0) 0.8) "one look tells which kind it is")
    (is (< (expects same [1 0] 0) 0.6) "one look tells little")))

(deftest a-new-thing-is-expected-to-be-like-the-others
  (let [rule (distill/general (repeat 20 [0 5 0]))]
    (is (< 0.95 (share rule 1)))))

(deftest only-exceptions-surprise
  (let [rule (distill/general (cons [0 0 1] (repeat 30 [0 10 0])))]
    (is (< 1.0 (distill/surprise [0 0 1] rule)))
    (is (neg? (distill/surprise [0 10 0] rule)))
    (is (neg? (distill/surprise [0 1 0] rule)))))

(deftest what-behaves-alike-is-taken-for-the-same
  (is (neg? (distill/apart {:a 5.0} {:a 3.0} 4)))
  (is (pos? (distill/apart {:a 5.0} {:b 3.0} 4)))
  (is (< (distill/apart {:a 5.0} {:a 9.0} 4) (distill/apart {:a 5.0} {:a 2.0} 4))
      "the more there is to go by, the surer")
  (is (= 0.0 (distill/apart {} {:a 3.0} 4)) "nothing is known to be unlike"))

(deftest nothing-counted-tells-nothing
  (is (nil? (distill/general [])))
  (is (nil? (distill/general [[0 0] [0.0 0.0]])))
  (testing "counts that have faded still count"
    (is (< 0.5 (share (distill/general [[0.4 0.0] [0.0 0.1]]) 0)))))
