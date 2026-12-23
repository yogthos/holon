(ns holon.columns.likeness-test
  (:require [clojure.test :refer [deftest is]]
            [holon.columns.likeness :as likeness]))

(deftest what-is-always-there-tells-nothing
  (let [always (range 100 120)
        look (fn [& own] (vec (concat own always)))
        telling (likeness/weights {(look 1 2 3 4) 5 (look 1 2 5 6) 5 (look 7 8 5 6) 5 (look 7 8 3 4) 5})]
    (is (= 1.0 (likeness/share telling (look 1 2 3 4) (look 1 2 3 4))))
    (is (< 0.4 (likeness/share telling (look 1 2 3 4) (look 1 2 5 6)) 0.6)
        "22 of 24 inputs are shared, but only half of what tells")
    (is (> 0.01 (likeness/share telling (look 1 2 3 4) (look 7 8 5 6))))))

(deftest without-experience-inputs-are-counted
  (is (= 0.5 (likeness/share (likeness/weights {}) [1 2] [1 2 3 4])))
  (is (= 0.5 (likeness/share (likeness/weights {[1 2 3 4] 3}) [1 2] [1 2 3 4])))
  (is (= 1.0 (likeness/share (likeness/weights {[1] 1}) [] []))))
