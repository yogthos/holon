(ns holon.bench.learning-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.learning :as learning]
            [holon.sensorimotor.runtime :as rt]))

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
                     (:corridor :touched-corridor) [(constantly 0) (constantly 1)]
                     :both [#(bit-xor (:cue %) (:view %)) #(- 1 (bit-xor (:cue %) (:view %)))]
                     (:memory :feel :murky :touched-memory) [:cue #(- 1 (:cue %))])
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

(deftest what-is-predicted-stands-in-for-what-is-seen-badly
  ;; half of the choices are right if spoiled views are taken as they are
  (is (< 0.85 (:trained (learning/run-seed :murky 571 {:train 240 :test 48})))))

(deftest the-agent-believes-it-is-where-it-is
  ;; also in a state it meets for the first time, which nothing known fits
  (doseq [id [:memory :corridor]]
    (let [world (#'learning/make-world id 520)
          start (rt/make-runtime (assoc (#'learning/agent-opts world 520 {})
                                        :env (#'learning/env-spec world 520 0)))
          beliefs (loop [r start i 0 known 0 out {:new [] :known []}]
                    (if (= i 100)
                      out
                      (let [r (rt/step r) inf (:inference r)
                            m (ffirst [(get-in inf [:learner :last-result :marginals])])
                            k (.indexOf (vec (first (:level-ids inf))) (get-in r [:grounding :current-id]))
                            states (count (get-in r [:grounding :registry :active]))]
                        (recur r (inc i) states
                               (if (and m (<= 0 k))
                                 (update out (if (< known states) :new :known) conj (nth m k))
                                 out)))))]
      (is (seq (:new beliefs)))
      (is (every? #(< 0.9 %) (:new beliefs)) (str id " " (:new beliefs)))
      (is (< 0.95 (/ (reduce + (:known beliefs)) (count (:known beliefs))))))))

(deftest the-agent-finds-out-which-sense-matters
  (testing "only touch does: pictures never seen make no difference"
    (let [{:keys [trained states]} (learning/run-seed :feel 710 {:train 48 :test 32})]
      (is (= 1.0 trained))
      (is (<= states 4))))
  (testing "both do: neither is dropped"
    (is (= 1.0 (:trained (learning/run-seed :both 710 {:train 60 :test 32}))))))

(deftest a-sense-without-meaning-does-not-spoil-memory
  (is (= 1.0 (:trained (learning/run-seed :touched-memory 730 {:train 60 :test 32})))))

(deftest a-map-of-the-world-leads-to-the-food
  ;; most places look like others, so only an agent that knows where it is can
  ;; go to where it found food before
  (doseq [seed [36 40]]
    (let [opts {:train 30 :test 16}
          {:keys [trained random]} (learning/run-seed :rooms seed (assoc opts :frames? true))
          without (learning/run-seed :rooms seed opts)]
      (println "two rooms" seed "with a map" trained "without" (:trained without) "random" random)
      (is (<= 0.8 trained))
      (is (<= (:trained without) (- trained 0.4))))))
