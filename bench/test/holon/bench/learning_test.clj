(ns holon.bench.learning-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.learning :as learning]))

(def ^:private make-world (var-get (resolve 'holon.bench.learning/make-world)))
(def ^:private env-spec (var-get (resolve 'holon.bench.learning/env-spec)))

(defn- play-policy [id seed episodes policy]
  (let [spec (env-spec (make-world id seed) seed 0)]
    (loop [env (:initial spec) left episodes wins 0]
      (if (zero? left)
        (/ wins episodes)
        (let [res ((:step spec) env {:action (policy (:state env))})
              over? (or (:terminal? res) (:truncated? res))]
          (recur (:env res) (if over? (dec left) left)
                 (if (and over? (:success? (:env res))) (inc wins) wins)))))))

(deftest every-world-can-be-solved
  (doseq [id (keys learning/worlds) seed (range 4)]
    (let [policies (case id
                     :cue [identity #(- 1 %)]
                     :corridor [(constantly 0) (constantly 1)]
                     (:memory :feel) [:cue #(- 1 (:cue %))])
          rates (map #(play-policy id seed 40 %) policies)]
      (is (= 1 (apply max rates)) (str id " has a perfect policy"))
      (is (> 1/2 (apply min rates)) (str id " punishes the opposite one")))))

(deftest the-agent-is-told-nothing-but-what-it-senses
  (doseq [id (keys learning/worlds)]
    (let [spec (env-spec (make-world id 3) 3 0)
          seen ((:observe spec) (:initial spec))
          res ((:step spec) (:initial spec) {:action 0})]
      (is (= #{:inputs :need-values} (set (keys seen))))
      (is (= {:action 0} (:transition res)) "no state IDs, no outcome labels"))))

(deftest the-memory-world-looks-the-same-at-the-choice
  (let [world (make-world :memory 1)]
    (is (= ((:picture world) {:cue 0 :at 2}) ((:picture world) {:cue 1 :at 2})))
    (is (not= ((:picture world) {:cue 0 :at 0}) ((:picture world) {:cue 1 :at 0})))))

(deftest learning-counts-only-when-it-beats-both-controls
  (let [rows (fn [t u r] (repeat 6 {:trained t :untrained u :random r}))]
    (is (:learns? (learning/summarize (rows 0.9 0.5 0.5))))
    (is (not (:learns? (learning/summarize (rows 0.9 0.9 0.5)))))
    (is (not (:learns? (learning/summarize (rows 0.5 0.4 0.5)))))))

(deftest a-run-is-reproducible
  (let [run #(learning/run {:seeds [2] :train 3 :test 3 :only [:memory]})]
    (is (= (run) (run)))))

(deftest remembering-the-first-picture-comes-from-the-sequence-memory
  (let [score (fn [predictions?]
                (:trained (learning/run-seed :memory 424 {:train 60 :test 20
                                                          :predictions? predictions?})))]
    (is (< 0.9 (score true)))
    (is (> 0.7 (score false)) "without predictions the choice is a guess")))
