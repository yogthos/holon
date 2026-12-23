(ns doom.senses-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [doom.senses :as senses]
            [holon.sensory :as sensory]))

(def raw {:picture "00ff80" :sound [0 16384 -32768 0] :turned 0.25 :health 100.0})

(deftest a-picture-is-numbers
  (is (= [0.0 1.0 (/ 128.0 255.0)] (senses/picture "00ff80"))))

(deftest pain-is-health-lost
  (let [well (senses/sensed raw nil)
        hurt (senses/sensed (assoc raw :health 92.0) well)
        badly (senses/sensed (assoc raw :health 60.0) hurt)
        healed (senses/sensed (assoc raw :health 80.0) badly)]
    (is (= [0 1 2 0] (map #(get-in % [:inputs :skin]) [well hurt badly healed])))
    (is (= [1.0 0.92 0.6 0.8] (map :health [well hurt badly healed])))))

(deftest own-turning-adds-up
  (let [a (senses/sensed (assoc raw :turned 0.0) nil) b (senses/sensed raw a) c (senses/sensed raw b)]
    (is (= [0.0 0.25 0.5] (map #(get-in % [:inputs :ears :yaw]) [a b c])))
    (is (= [true false false] (map #(get-in % [:inputs :ears :elsewhere?]) [a b c])))
    (is (= [0.0 0.5 -1.0 0.0] (get-in a [:inputs :ears :samples])))))

(deftest each-sense-can-be-left-out
  (let [body {:width 80 :height 60 :channels 3 :sample-rate 11025}]
    (doseq [some-senses [#{:sight} #{:skin :ears} #{:sight :skin :ears}]]
      (is (= some-senses (set (map :id (senses/adapters body {:senses some-senses}))))))))

(deftest every-sense-has-its-own-modality
  (let [body {:width 4 :height 4 :channels 1 :sample-rate 11025}
        now (senses/sensed (assoc raw :picture (apply str (repeat 16 "80"))
                                  :sound (vec (take 512 (cycle [100 -100 300 200])))) nil)
        [_ seen] (sensory/pipeline-observe
                  (sensory/make-pipeline (senses/adapters body {:sight {:grid [2 2]} :ears {:binaural {}}}))
                  (:inputs now))]
    (is (= #{:visual :touch :audio} (set (map :modality (sensory/observation->feature-blocks seen)))))))

(deftest the-simulator-sends-senses-only
  ;; needs ViZDoom
  (when (System/getenv "DOOM_PYTHON")
  (testing "only senses are sent as senses, and a seed gives the same play again"
    (let [body (senses/open! {:scenario "defend_the_center" :seed 1})
          ask @#'senses/ask!
          play #(vec (cons (ask body {:cmd "reset" :seed 7})
                           (for [a [0 0 1 2 2 0 0 0]] (ask body {:cmd "step" :action a}))))]
      (try
        (let [a (play) b (play)]
          (is (= a b))
          (is (every? #(= #{:picture :sound :turned :health} (set (keys (:senses %)))) a))
          (is (= [0.0 true] [(:turned (:senses (first a))) (neg? (double (:turned (:senses (nth a 2)))))])
              "a turn to the left is felt as one, and none before moving")
          (is (= #{:kills :reward} (set (keys (:score (first a)))))))
        (let [spec (senses/env-spec body {:first-seed 7})
              seen ((:observe spec) (:initial spec))]
          (is (= #{:sight :skin :ears} (set (keys (:inputs seen)))))
          (is (= {:health 1.0} (:need-values seen)))
          (is (empty? (set/intersection #{:kills :reward :score} (set (keys seen))))))
        (finally (senses/close! body)))))))
