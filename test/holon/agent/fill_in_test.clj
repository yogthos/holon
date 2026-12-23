(ns holon.agent.fill-in-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.fill-in :as fill-in]))

;; Looks are 20 inputs; the columns are the same numbers here. A walk goes
;; round four places, and the sequence memory predicts the next one.
(defn- place [i] (vec (range (* 100 i) (+ 20 (* 100 i)))))
(defn- spoiled
  "A quarter of the inputs is something else."
  [look roll]
  (into (vec (drop 5 look)) (range (+ 5000 (* 10 roll)) (+ 5005 (* 10 roll)))))

(defn- walk
  "Rounds through the places. `sense` gives what is sensed for a step, `then`
  what comes after a spoiled look. Returns the state and what was filled in."
  [st rounds {:keys [sense]}]
  (reduce (fn [[st filled] step]
            (let [at (mod step 4)
                  sensed (sense step at)
                  [st seen] (fill-in/perceive st {:features sensed :columns sensed
                                                  :predicted (when (pos? step) (set (place at)))
                                                  :action (when (pos? step) 0) :outcome 0 :learn? true})]
              [st (conj filled (when (:filled? seen) (= (:features seen) (place at))))]))
          [st []] (range (* 4 rounds))))

(defn- roll [step n] (mod (* 7919 (+ 3 (* step step))) n))

(deftest learns-that-its-senses-fail-sometimes
  (let [bad? (fn [step] (and (< 8 step) (zero? (roll step 4))))
        [st filled] (walk (fill-in/make-state) 40
                          {:sense (fn [step at] (cond-> (place at) (bad? step) (spoiled step)))})
        late (drop 80 (map vector (range) filled))]
    (is (< 10 (count (filter bad? (map first late)))))
    (is (every? (fn [[step right?]] (= right? (when (bad? step) true))) late)
        "every spoiled look is replaced by the right place, and nothing else is")
    (is (not-any? some? (take 12 filled)) "but not before there is reason to")
    (testing "a frozen agent uses it and learns nothing"
      (let [st (assoc st :pending nil)
            [st' seen] (fill-in/perceive st {:features (spoiled (place 1) 999) :columns (spoiled (place 1) 999)
                                             :predicted (set (place 1)) :action 0 :outcome 0 :learn? false})]
        (is (:filled? seen))
        (is (= (place 1) (:features seen)))
        (is (= st st'))))))

(deftest a-world-that-is-seen-well-is-left-alone
  (let [[_ filled] (walk (fill-in/make-state) 40 {:sense (fn [_ at] (place at))})]
    (is (not-any? some? filled))))

(deftest believes-in-a-place-that-is-really-new
  ;; Now and then the way leads somewhere else, from where things go on
  ;; differently, though it looks similar.
  (let [other (spoiled (place 1) 0)
        elsewhere (place 9)
        step! (fn [st sensed predicted]
                (fill-in/perceive st {:features sensed :columns sensed :predicted (some-> predicted set)
                                      :action 0 :outcome 0 :learn? true}))
        round (fn [[st filled] i]
                (let [new? (zero? (roll i 5))
                      [st _] (step! st (place 0) (place 3))
                      [st seen] (step! st (if new? other (place 1)) (place 1))
                      [st _] (step! st (if new? elsewhere (place 2)) (when-not new? (place 2)))
                      [st _] (step! st (place 3) (when-not new? (place 3)))]
                  [st (conj filled (:filled? seen))]))
        [_ filled] (reduce round [(fill-in/make-state) []] (range 60))]
    (is (not-any? true? filled))))

(deftest says-nothing-if-the-prediction-is-not-clear
  (let [[st _] (walk (fill-in/make-state) 40
                     {:sense (fn [step at] (cond-> (place at) (and (< 8 step) (zero? (roll step 4))) (spoiled step)))})
        odd (spoiled (place 1) 999)
        filled? (fn [predicted]
                  (:filled? (second (fill-in/perceive st {:features odd :columns odd :predicted predicted
                                                          :action 0 :outcome 0 :learn? false}))))]
    (is (true? (filled? (set (place 1)))))
    (is (false? (filled? (set (concat (place 1) (place 2))))) "either of two places")
    (is (false? (filled? #{})))
    (is (false? (filled? (set (take 10 (place 1))))))))

(deftest a-rare-look-is-not-expected-for-one-column
  ;; the usual place shares 19 of 20 columns with one that was seen twice
  (let [usual (place 1)
        rare (conj (vec (rest usual)) 7777)
        see (fn [st columns features]
              (first (fill-in/perceive st {:features features :columns columns :predicted nil
                                           :action nil :outcome 0 :learn? true})))
        st (as-> (fill-in/make-state) st
             (reduce (fn [st _] (see st usual usual)) st (range 50))
             (reduce (fn [st _] (see st rare (place 2))) st (range 2)))
        expected (fn [predicted] (get-in st [:looks (#'fill-in/expected-look st predicted) :features]))]
    (is (= (set usual) (expected rare)))
    (is (= (set usual) (expected usual)))))

(deftest remembers-a-bounded-number-of-looks
  (let [[st _] (walk (fill-in/make-state {:looks 8}) 30
                     {:sense (fn [step at] (cond-> (place at) (and (< 8 step) (zero? (roll step 4))) (spoiled step)))})]
    (is (<= (count (:looks st)) 8))
    (is (every? (set (map (comp set :features) (vals (:looks st)))) (map (comp set place) (range 4))))))
