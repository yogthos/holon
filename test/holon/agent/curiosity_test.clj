(ns holon.agent.curiosity-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.agenda :as ag]
            [holon.agent.curiosity :as cur]
            [holon.agent.goals :as goals]
            [holon.sensorimotor :as sm]))

(deftest curiosity-count-decays-and-survival-gating
  (let [c0 (cur/make-curiosity {:decay 1.0 :beta 0.8})
        u0 (cur/count-novelty c0 :untried)
        c1 (reduce (fn [c _] (cur/observe-count c :seen)) c0 (range 20))
        b-seen (cur/count-novelty c1 :seen)
        c2 (cur/observe-count c0 :seen)]
    (is (= 1.0 u0) "untried gets max bonus")
    (is (< b-seen 1.0) "bonus decays with visits")
    (is (<= (cur/count-novelty (reduce (fn [c _] (cur/observe-count c :seen)) c2 (range 50))
                               :seen)
            b-seen))
    (is (= 0.0 (cur/intrinsic-bonus c0 :untried {:drive 0.9}))
        "critical drive gates exploration bonus")
    (is (> (cur/intrinsic-bonus c0 :untried {:drive 0.1}) 0.0))
    (testing "noisy-TV constant surprise does not create learning progress"
      (let [c (reduce (fn [c _] (cur/observe-prediction-error c :tv 5.0))
                      (cur/make-curiosity {}) (range 30))]
        (is (= 0.0 (cur/learning-progress-bonus c :tv))
            "constant noisy error yields no progress bonus")))
    (testing "homeostatic drive features and survival/agenda cooperation"
      (let [need {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                  :exponent 1.0 :floor 0.1}
            ammo {:id :ammo :setpoint 1.0 :range [0.3 1.0] :weight 1.0
                  :exponent 1.0 :floor 0.0}
            healthy (goals/drive-features [need ammo] {:health 0.8 :ammo 0.8}
                                          {:health 0.9 :ammo 0.8})
            critical (goals/drive-features [need ammo] {:health 0.1 :ammo 0.8}
                                           {:health 0.5 :ammo 0.8})
            agenda (ag/update-agenda (ag/make-agenda {:hysteresis 0.0})
                                     {:health {:drive (:total-drive critical)}
                                      :curiosity {:curiosity (:total-drive healthy)}})]
        (is (> (get-in critical [:needs :health :deficit]) 0.0))
        (is (> (get-in critical [:needs :health :floor-proximity]) 0.0))
        (is (= 0.0 (get-in healthy [:needs :health :floor-proximity])))
        (is (= :health (:active agenda))
            "critical health outranks curiosity in the shared agenda"))))
    (let [x (cur/make-curiosity {:decay 1.0 :beta 0.8})]
      (is (= x (edn/read-string (pr-str x)))
          "curiosity state is EDN-safe snapshot material")))


(deftest curiosity-memory-bounds-keys-and-visits
  (let [c0 (cur/make-curiosity {:max-keys 4 :beta 0.8})
        c1 (reduce (fn [c i] (cur/observe-count c [:k i])) c0 (range 12))
        c2 (reduce (fn [c _] (cur/observe-count c :same)) c0 (range 20))]
    (is (= 4 (count (:visits c1)))
        "visit memory is bounded by :max-keys")
    (is (<= (count (:key-order c1)) 4))
    (is (= 12 (:total-visits c1)))
    (is (< (cur/count-novelty c2 :same) 1.0)
        "repeated state/action visits decay novelty")
    (is (= 1 (count (:visits c2))))
    (is (every? #(contains? (:visits c1) %) [[:k 8] [:k 9] [:k 10] [:k 11]])
        "most recent keys are retained deterministically")
    (is (= c1 (edn/read-string (pr-str c1))))))

(deftest drive-block-descriptors-are-graded
  (let [needs [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1}]
        desc (goals/drive-block-descriptors needs)
        norm-block (first (filter #(= :drive-health-normalized (:id %)) desc))
        low (goals/drive-features needs {:health 0.01})
        high (goals/drive-features needs {:health 0.99})
        bits-low (goals/drive-lane-bits (get-in low [:needs :health :normalized])
                                        (:width norm-block))
        bits-high (goals/drive-lane-bits (get-in high [:needs :health :normalized])
                                         (:width norm-block))]
    (is (> (long (:width norm-block)) 1)
        "drive lane blocks have graded width > 1")
    (is (every? #(> (long (:width %)) 1) desc))
    (is (not= bits-low bits-high)
        "1% and 99% health produce distinct drive SDR bits")
    (is (<= (count bits-high) (:width norm-block)))))


(deftest curiosity-touch-fast-path-lru-and-bounded-eviction
  (let [c0 (cur/make-curiosity {:max-keys 2})
        c1 (cur/observe-count c0 :a)
        c2 (cur/observe-prediction-error c1 :a 1.0)
        c3 (cur/observe-count c2 :b)
        c4 (cur/observe-count c3 :a)
        c5 (cur/observe-count c4 :c)
        c6 (cur/observe-prediction-error c5 :c 0.5)
        c7 (cur/observe-prediction-error c6 :d 0.2)]
    (is (identical? (:visits c2) (:visits c1))
        "no-eviction touch fast path does not rebuild maps")
    (is (= [:a] (vec (:key-order c2))))
    (is (= [:a :b] (vec (:key-order c3))))
    (is (= [:b :a] (vec (:key-order c4)))
        "touch moves known key to most-recent end")
    (is (= 2 (long (get-in c4 [:visits :a]))))
    (is (identical? (:errors c4) (:errors c3))
        "LRU reorder fast path preserves error map identity")
    (is (identical? (:progress c4) (:progress c3)))
    (is (= [:a :c] (vec (:key-order c5)))
        "new key at capacity evicts oldest key")
    (is (= #{:a :c} (set (keys (:visits c5)))))
    (is (= #{:a} (set (keys (:errors c5))))
        "evicted key removed from error memory")
    (is (= #{:a} (set (keys (:progress c5)))))
    (is (= 2 (long (get-in c5 [:visits :a])))
        "surviving key keeps visit count")
    (is (= 1 (long (get-in c5 [:visits :c]))))
    (is (identical? (:visits c6) (:visits c5)))
    (is (= [:c :d] (vec (:key-order c7))))
    (is (= #{:c} (set (keys (:visits c7))))
        "error-only key does not fabricate a visit entry")
    (is (= #{:c :d} (set (keys (:errors c7)))))
    (is (= #{:c :d} (set (keys (:progress c7)))))
    (is (= c7 (edn/read-string (pr-str c7)))
        "bounded curiosity state remains EDN-safe snapshot material")
    (is (= c7 (cur/restore (cur/snapshot c7))))))

(deftest exploration-coverage-good-turing-and-chao1
  (testing "Good-Turing coverage and bias-corrected Chao1 track unseen state mass accurately"
    (let [c0 (cur/make-curiosity {:max-keys 256})
          empty-cov (cur/exploration-coverage c0)]
      (is (= 0 (:observed empty-cov)))
      (is (== 1.0 (:missing-mass empty-cov)))
      (is (== 0.0 (:good-turing-coverage empty-cov))))
    (let [;; 10 states: 8 seen >= 3 times, 2 seen once -> f1=2, f2=0, N=26
          c1 (reduce (fn [c k] (cur/observe-count c k))
                     (cur/make-curiosity {:max-keys 256})
                     (concat (mapcat #(repeat 3 %) (range 8)) [8 9]))
          cov (cur/exploration-coverage c1)]
      (is (= 10 (:observed cov)))
      (is (= 2 (:f1 cov)))
      (is (= 0 (:f2 cov)))
      (is (< (Math/abs (- (:missing-mass cov) (/ 2.0 26.0))) 1e-12))
      (is (< (Math/abs (- (:good-turing-coverage cov) (- 1.0 (/ 2.0 26.0)))) 1e-12))
      (is (< (Math/abs (- (:chao1-richness cov) 11.0)) 1e-12))
      (is (< (Math/abs (- (:estimated-unseen cov) 1.0)) 1e-12)))))
