(ns holon.region.sparse-transitions-test
  "What the sparse store says has to be what a full table would say."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.efe-model :as efe-model]
            [holon.agent.grounding :as grounding]
            [holon.region.belief :as b]))

(defn- close? [xs ys]
  (and (= (count xs) (count ys))
       (every? true? (map #(< (Math/abs (- (double %1) (double %2))) 1e-12) xs ys))))

(defn- full-row
  "The same probabilities, worked out cell by cell."
  [{:keys [states prior novelty-prior active-state-indices transition-counts prior-table]} a s]
  (let [counts (mapv #(double (get transition-counts (+ (* (+ (* a states) s) states) %) 0.0))
                     (range states))
        bias (when active-state-indices
               (get-in prior-table [:stay-bias (get-in prior-table [:group-of s]) a]))
        known (cond-> (into (set active-state-indices)
                            (remove #(zero? (counts %)) (range states)))
                bias (conj s))
        known (if active-state-indices known (set (range states)))
        unseen (- states (count known))
        k (when bias (/ (* prior (count known)) (reduce + bias)))
        bias (when bias [(* k (first bias)) (/ (* k (second bias)) (dec (count known)))])
        alphas (mapv (fn [i]
                       (if (known i)
                         (+ (counts i) (if bias (nth bias (if (= i s) 0 1)) prior))
                         (/ (or novelty-prior prior) (double unseen))))
                     (range states))
        total (reduce + alphas)]
    (mapv #(/ % total) alphas)))

(defn- experienced [seed opts]
  (let [rng (java.util.Random. seed)
        S (:states opts)]
    (nth (iterate (fn [m]
                    (b/action-model-update m (.nextInt rng 3) (.nextInt rng (quot S 2))
                                           (.nextInt rng (quot S 2)) (.nextInt rng 2)))
                  (b/make-action-model (merge {:actions 3 :outcomes 2 :prior 0.5} opts)))
         60)))

(deftest sparse-rows-equal-a-full-table
  (doseq [seed (range 4)
          opts [{:states 12}
                {:states 12 :active-state-indices [0 1 2 3 4 5]}
                {:states 12 :active-state-indices [0 9 11] :novelty-prior 0.1 :forget 0.9}
                {:states 12 :active-state-indices [0 1 2]
                 :prior-table {:group-of {0 :g 4 :g} :stay-bias {:g {0 [3.0 0.2] 1 [0.5 0.5]}}}}]
          :let [m (experienced seed opts)
                saved (update m :transition-counts
                              (fn [c] (mapv #(get c % 0.0) (range (* 3 12 12)))))
                prep (efe/prepare-model (b/reset-prepared-cache m))
                belief (let [ws (map #(inc (mod (* 7 (+ seed %)) 5)) (range 12))]
                         (mapv #(/ % (double (reduce + ws))) ws))]
          a (range 3)]
    (is (map? (:transition-counts m)))
    (is (close? (:next-state-belief (efe/step-efe m a belief [0.0 0.0] {}))
                (apply mapv + (map (fn [q row] (map #(* q %) row)) belief
                                   (map #(full-row m a %) (range 12))))))
    (doseq [s (range 12)]
      (is (close? (full-row m a s) (b/transition-probs m a s)))
      (is (close? (full-row m a s) (b/transition-probs saved a s)) "also from a saved vector")
      (is (close? (full-row m a s) (b/row-probs m (get-in prep [:transition-rows a s]))))
      (is (close? [(efe-math/dirichlet-novelty (b/transition-row-alphas m a s))]
                  [(get-in prep [:transition-novelty a s])])))))

(deftest the-planner-cache-says-what-the-model-says
  (doseq [spec [{:outcomes 2} {:modalities [{:id :x :K 2} {:id :y :K 3 :type :count}]}]
          table [nil {:group-of {1 :g} :outcomes {:g {0 [3.0 1.0]}}
                      :modalities {:g {:x {0 [3.0 1.0]}}}}]
          :let [opts (merge {:actions 2 :states 6 :prior 0.5 :prior-table table
                             :active-state-indices [0 1 2]} spec)
                seen (fn [i] (if (:outcomes spec) (mod i 2) {:x (mod i 2) :y (mod i 3)}))
                taught (fn [m] (reduce (fn [m i] (b/action-model-update m (mod i 2) (mod i 3) (mod (* i i) 3) (seen i)))
                                       m (range 20)))
                m (taught (b/make-action-model opts))
                prep (efe/prepare-model (b/reset-prepared-cache m))
                refreshed (efe/prepare-model (taught (doto (b/make-action-model opts) efe/prepare-model)))]
          a (range 2) s (range 6)]
    (doseq [path (cons [:transition-lessons a s]
                       (if (:outcomes spec) [[:outcome-lessons a s]] [[:outcome-lessons :x a s] [:outcome-lessons :y a s]]))]
      (is (close? (get-in prep path) (get-in refreshed path)) "refreshed with every step it says the same")
      (is (apply > (get-in prep path)) "every try teaches less than the one before"))
    (if (:outcomes spec)
      (do (is (close? (b/outcome-probs m a s) (get-in prep [:outcome-likelihoods a s])))
          (is (close? [(efe-model/dirichlet-row-novelty m a s)] [(get-in prep [:parameter-novelty a s])])))
      (doseq [id [:x :y]]
        (is (close? (b/modality-outcome-probs m id a s)
                    (get-in prep [:modality-outcome-likelihoods id a s])))
        (is (close? [(efe-model/modality-dirichlet-row-novelty m id a s)]
                    [(get-in prep [:parameter-novelty id a s])]))))))

(deftest merging-forgetting-and-adding-work-on-sparse-counts
  (let [m (experienced 9 {:states 8})
        full (fn [m] (mapv #(double (get (:transition-counts m) % 0.0)) (range (* 3 64))))
        saved (update m :transition-counts (fn [_] (full m)))
        reg (reduce #(first (grounding/ensure-state %1 %2)) (grounding/make-state-registry) (range 8))]
    (is (close? (full (b/forget-action-model m 0.5)) (mapv #(* 0.5 %) (full m))))
    (is (close? (full (first (b/combine-action-models m saved))) (mapv #(* 2.0 %) (full m))))
    (is (close? (full (b/action-model-update m 1 2 3 0))
                (full (b/action-model-update saved 1 2 3 0))))
    (let [[merged _] (grounding/merge-states m reg 1 3)
          at (fn [m a s s'] (double (get (:transition-counts m) (+ (* (+ (* a 8) s) 8) s') 0.0)))]
      (is (close? [(reduce + (full m))] [(reduce + (full merged))]) "nothing is lost")
      (doseq [a (range 3)]
        (is (close? [(+ (at m a 1 1) (at m a 1 3) (at m a 3 1) (at m a 3 3))] [(at merged a 1 1)]))
        (is (zero? (at merged a 3 1)))))))

(deftest storage-follows-experience
  (let [ring (fn [capacity]
               (reduce (fn [m i] (b/action-model-update m (mod i 6) (mod i 32) (mod (inc i) 32) 0))
                       (b/make-action-model {:actions 6 :states capacity :outcomes 2
                                             :active-state-indices (range 32)})
                       (range 2000)))]
    (is (= (count (:transition-counts (ring 64))) (count (:transition-counts (ring 1024)))))
    (testing "and so does the planner's cache"
      (let [cells (fn [m] (reduce + (for [rows (:transition-rows (efe/prepare-model m)) row rows]
                                      (count (:to row)))))]
        (is (= (cells (ring 64)) (cells (ring 1024))))))))
