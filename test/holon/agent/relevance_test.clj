(ns holon.agent.relevance-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.context-split :as cs]
            [holon.agent.relevance :as rel]
            [holon.rng :as rng]))

(defn- live
  "Steps through a world of two senses. `result` gives the outcome of an action
  in a situation, `move` the next situation, or nil at the end of an episode."
  [st n seed {:keys [start result move]}]
  (let [r (rng/make-rng seed)
        roll (fn [k] (rng/next-int! r k))
        look (fn [st [a b]] (rel/perceive st {:a #{a (+ 100 a)} :b #{b (+ 100 b)}} [:raw a b]))]
    (loop [i 0 st st at (start roll) changes []]
      (if (= i n)
        [st changes]
        (let [[st k id] (look st at)
              act (roll 2) nxt (when move (move at act roll))
              [st next-key] (if nxt (look st nxt) [st :end])
              [st' renamed] (rel/observe st {:key k :sensed id :action act
                                             :outcome (result at act) :next-key next-key})]
          (recur (inc i) st' (or nxt (start roll))
                 (cond-> changes (seq renamed) (conj renamed))))))))

(def ^:private by-touch
  {:start (fn [roll] [(roll 12) (roll 2)]) :result (fn [[_ b] act] (= b act))})

(deftest a-sense-that-tells-nothing-is-dropped
  (doseq [seed (range 5)]
    (let [[st changes] (live (rel/make-state) 80 seed by-touch)
          name-at (fn [a b] (peek (rel/perceive st {:a #{a (+ 100 a)} :b #{b (+ 100 b)}} [:raw a b])))]
      (is (= #{:b} (:relevant st)))
      (is (= 1 (count (set (map #(name-at % 0) (range 40))))) "also for looks never seen")
      (is (not= (name-at 3 0) (name-at 3 1)))
      (is (= (set (map #(name-at 0 %) [0 1])) (set (vals (apply merge changes))))))))

(deftest nothing-is-dropped-while-nothing-is-told
  (doseq [[label result] {"nothing ever happens" (constantly 0)
                          "it takes both senses" (fn [[a b] act] (= (mod (+ a b) 2) act))}
          seed (range 5)]
    (let [[st changes] (live (rel/make-state) 200 seed
                             {:start (fn [roll] [(roll 4) (roll 2)]) :result result})]
      (is (nil? (:relevant st)) label)
      (is (empty? changes)))))

(deftest a-sense-that-tells-where-one-goes-is-kept
  (testing "the outcome depends on :a only, but :b tells what :a will be next"
    (doseq [seed (range 5)]
      (let [[st _] (live (rel/make-state) 300 seed
                         {:start (fn [roll] [(roll 2) (roll 2)])
                          :result (fn [[a _] act] (= a act))
                          :move (fn [[_ b] _ roll] [b (roll 2)])})]
        (is (nil? (:relevant st))))))
  (testing "not if :a comes at random"
    (is (= #{:a} (:relevant (first (live (rel/make-state) 300 1
                                         {:start (fn [roll] [(roll 2) (roll 2)])
                                          :result (fn [[a _] act] (= a act))
                                          :move (fn [_ _ roll] [(roll 2) (roll 2)])})))))))

(deftest a-dropped-sense-is-taken-back-when-it-starts-to-matter
  (let [[st _] (live (rel/make-state) 60 1 (assoc by-touch :start (fn [roll] [(roll 3) (roll 2)])))
        before (set (vals (:names st)))
        [st _] (live st 400 2 {:start (fn [roll] [(roll 3) (roll 2)])
                               :result (fn [[a b] act] (= (mod (+ a b) 2) act))})]
    (is (= 2 (count before)))
    (is (nil? (:relevant st)))
    (is (= 6 (count (set (vals (:names st))))))
    (is (not-any? before (vals (:names st))) "the old names stand for mixtures")))

(deftest memory-stays-bounded
  (let [[st _] (live (rel/make-state {:max-rows 20 :max-looks 10}) 300 1
                     (assoc by-touch :start (fn [roll] [(roll 500) (roll 2)])))]
    (is (<= (count (:rows st)) 20))
    (is (<= (reduce max (map count (vals (:looks st)))) 10))
    (is (<= (count (:names st)) 41))))

(deftest contexts-of-folded-sensations-are-kept
  (let [cells {:x (range 0 10) :y (range 20 30)}
        see (fn [st sensed ctx noise]
              (cs/observe st {:sensed sensed :cells (concat (cells ctx) noise) :action 0
                              :result [(if (= ctx :x) 1 0) sensed]}))
        st (reduce (fn [st i] (-> st (see :s :x (range 100 110)) (see :s :y (range 100 110))
                                  (see :t :x (range 200 210)) (see :t :y (range 200 210))))
                   (cs/make-state) (range 8))
        at (fn [st s c] (cs/resolve st s (cells c)))
        old (into {} (for [s [:s :t] c [:x :y]] [[s c] (cs/resolve st s (concat (cells c) (if (= s :s) (range 100 110) (range 200 210))))]))
        [st' renamed] (cs/fold st {:t :s} #(< % 100))]
    (is (every? vector? (vals old)))
    (is (= [:s] (keys (:states st'))))
    (is (not= (at st' :s :x) (at st' :s :y)))
    (doseq [[[_ c] id] old]
      (is (= (at st' :s c) (get renamed id id)) "each keeps its context"))
    (is (every? #{:s} (for [c (vals (get-in st' [:states :s :contexts])) [_ row] (:counts c) [[_ id] _] row] id)))))
