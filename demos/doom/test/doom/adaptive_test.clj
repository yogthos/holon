(ns doom.adaptive-test
  (:require [clojure.test :refer [deftest is]]
            [doom.adaptive :as adaptive]
            [holon.agent.policy :as policy]))

(deftest only-adaptive-applies-detector-reductions
  (doseq [arm adaptive/arms]
    (let [{:keys [alarms reductions observe!]} (adaptive/monitor arm)
          pol (policy/make-policy [3 2] 1)
          ^doubles weights (get-in pol [:groups 0 :weights])]
      (aset weights 0 10.0)
      ;; Four good blocks, three bad ones, then recovery.
      (dotimes [i 400]
        (observe! (assoc pol :step (inc i)) (if (<= 200 i 349) -1.0 1.0)))
      (is (= [300] @alarms))
      (is (= [10 10] @reductions))
      (is (< (Math/abs (- (if (= :adaptive arm) 8.1 10.0)
                          (aget weights 0))) 1e-10)))))

(deftest detector-rejects-missing-policy-updates
  (let [{:keys [observe!]} (adaptive/monitor :none)]
    (is (thrown? Exception (observe! {:step 2} 1.0)))))
