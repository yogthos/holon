(ns doom.skill-report-test
  (:require [clojure.test :refer [deftest is]]
            [doom.skill-report :as report]))

(deftest visible-directions-only
  (is (= [nil :left :center :center :right]
         (mapv report/sector [nil -0.2 -0.15 0.15 0.2])))
  (let [obs {:items {:a {:tile 0 :salience 1.0} :b {:tile 15 :salience 2.0}}}]
    (is (= :right (report/direction obs)))
    (is (= :left (report/direction (assoc obs :targets {:enemy-sector :left})))))
  (let [choose (:choose (report/intervention {:left 0 :center nil}))]
    (is (= 0 (choose 1 {:targets {:enemy-sector :left}} 3)))
    (is (= 3 (choose 1 {:targets {:enemy-sector :center}} 3)))
    (is (= 3 (choose 1 {} 3)))))

(deftest scramble-only-when-visible
  (let [choose (:choose (report/scrambled {:left 1 :center 3 :right 5} 100))
        same (:choose (report/scrambled {:left 1 :center 3 :right 5} 100))]
    (is (= 2 (choose 0 {} 2)))
    (dotimes [i 8]
      (is (= (choose i {:targets {:enemy-sector :left}} 2)
             (same i {:targets {:enemy-sector :right}} 2))))))
