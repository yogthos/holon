(ns holon.columns.sensory-regions-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.features :as features]
            [holon.columns.sensory-regions :as regions]
            [holon.columns.spatial-pooler :as sp]
            [holon.rng :as rng]))

;; a big sense, 64 tiles that each always show one of 4 looks, and a small one with 8 levels
(def ^:private space
  (features/make-space [{:id :field :width 256 :modality :sight}
                        {:id :level :width 10 :modality :touch}]))

(defn- inputs [r]
  (into {} (for [view (range 4)
                 :let [tiles (vec (for [t (range 64)] (+ (* 4 t) (rng/next-int! r 4))))]
                 level (range 8)]
             [[view level] (long-array (concat tiles (map #(+ 256 level %) (range 3))))])))

(defn- codes [step! pooler inputs]
  (update-vals inputs #(set (:active-columns (second (step! pooler % false))))))

(defn- train [step! pooler inputs r steps]
  (let [all (vec (map val (sort-by key inputs)))]
    (nth (iterate #(first (step! % (all (rng/next-int! r (count all))) true)) pooler) steps)))

(def ^:private pooler {:ff-potential-radius 1.0 :ff-init-frac 0.5 :proximal {:stimulus-threshold 1}})

(deftest a-small-sense-is-not-drowned-by-a-big-one
  (doseq [seed [11 12]]
    (let [r (rng/make-rng seed) inputs (inputs r) pooler (assoc pooler :random-seed seed)
          apart (train regions/step! (regions/make-regions space {:columns 256 :active 16 :pooler pooler}) inputs r 1000)
          shared (train sp/step! (sp/make-sp (assoc pooler :column-dimensions [256] :input-size 266 :activation-level 0.0625))
                        inputs r 1000)
          [apart' shared'] [(codes regions/step! apart inputs) (codes sp/step! shared inputs)]
          distinct-codes #(count (set (vals %)))
          later (codes regions/step! (train regions/step! apart inputs r 300) inputs)]
      (println "sensory regions: codes for 32 inputs, one region per sense" (distinct-codes apart') "shared" (distinct-codes shared'))
      (is (<= 20 (distinct-codes apart')))
      (is (> 8 (distinct-codes shared')) "the reason for this namespace; drop it if this no longer holds")
      (is (every? (fn [[k code]] (<= (* 0.9 (count code)) (count (filter code (later k))))) apart')
          "and codes stay as they are"))))

(deftest regions-keep-to-themselves
  (let [r (rng/make-rng 5) state (regions/make-regions space {:columns 256 :active 16 :pooler pooler})
        [a b] ((juxt #(get % [0 0]) #(get % [0 7])) (inputs r))
        code (fn [x] (:by-sense (second (regions/step! state x false))))]
    (is (= (:sight (code a)) (:sight (code b))) "sight does not notice touch")
    (is (not= (:touch (code a)) (:touch (code b))))
    (is (= 256 (:n-columns state)))
    (is (every? #(< -1 % 256) (mapcat val (code a))))
    (testing "a sense that is silent has no columns, and the other is unaffected"
      (let [sight-only (long-array (filter #(< % 256) a))]
        (is (empty? (:touch (code sight-only))))
        (is (= (:sight (code a)) (:sight (code sight-only))))))))
