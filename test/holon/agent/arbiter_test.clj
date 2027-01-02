(ns holon.agent.arbiter-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.arbiter :as arb]
            [holon.rng :as rng]))

(defn- approx?
  ([a b] (approx? a b 1e-12))
  ([a b tol] (< (Math/abs (- (double a) (double b))) (double tol))))

(defn- vec-approx? [xs ys]
  (and (= (count xs) (count ys))
       (every? true? (map #(approx? %1 %2) xs ys))))

(deftest arbiter-defaults-validation-and-construction
  (testing "defaults and initial prior state"
    (let [a (arb/add-candidate (arb/make-arbiter {:feature-width 4 :seed 11}) 0)
          st (arb/candidate-state a 0)]
      (is (= 4 (:feature-width a)))
      (is (= 0.01 (:prior-var a)))
      (is (= 0.02 (:sigma2 a)))
      (is (= 0.999 (:forget a)))
      (is (= :thompson (:explore a)))
      (is (= 1.0 (:tau a)))
      (is (= [0.0 0.0 0.0 0.0] (:mu st)))
      (is (vec-approx? (:var st) [0.01 0.01 0.01 0.01]))
      (is (true? (:active? st)))))
  (testing "invalid options rejected"
    (is (thrown? Exception (arb/make-arbiter {:feature-width 0})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :prior-var -0.1})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :prior-var 0.0})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :sigma2 0.0})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :forget 0.0})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :forget 1.1})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :explore :other})))
    (is (thrown? Exception (arb/make-arbiter {:feature-width 4 :tau -1.0})))))

(deftest select-math-greedy-tie-and-thompson-determinism
  (testing "greedy scores, variance/precision outputs, lowest-id tie"
    (let [a (-> (arb/make-arbiter {:feature-width 4 :prior-var 0.04
                                   :sigma2 0.02 :explore :greedy})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          [a1 info] (arb/select a {0 [0 1] 1 [1 2]})]
      (is (= 0 (:chosen info)))
      (is (= {0 0.0 1 0.0} (:means info)))
      (is (every? true? (map #(approx? %1 %2) [(get (:vars info) 0) (get (:vars info) 1)] [0.08 0.08])))
      (is (approx? (get-in info [:sds 0]) (Math/sqrt 0.08)))
      (is (approx? (get-in info [:precisions 0]) (/ 1.0 (+ 0.08 1e-12))))
      (is (= {0 0.0 1 0.0} (:scores info)))
      (is (= a a1) "greedy select does not update state or RNG")
      (let [[_ info-k] (arb/select (-> a
                                      (arb/observe 1 [0] 1.0)
                                      (arb/observe 0 [0] 1.0))
                                  {0 [0] 1 [0]})]
        (is (= 0 (:chosen info-k)) "equal observed means tie lowest id"))))
  (testing "Thompson scores use Box-Muller RNG and deterministic seed"
    (let [opts {:feature-width 3 :prior-var 0.04 :sigma2 0.02
                :explore :thompson :tau 1.0 :seed 123}
          a (-> (arb/make-arbiter opts)
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          [a1 i1] (arb/select a {0 [0] 1 [1]})
          [a2 i2] (arb/select a1 {0 [0] 1 [1]})
          [a3 i3] (arb/select
                   (-> (arb/make-arbiter opts)
                       (arb/add-candidate 0)
                       (arb/add-candidate 1))
                   {0 [0] 1 [1]})]
      (is (= (:chosen i1) (:chosen i3)))
      (is (= (:scores i1) (:scores i3)))
      (is (= i1 i3) "same seed same scores/chosen")
      (is (not= (:scores i1) (:scores i2)) "RNG advances across selects")
      (is (not= (rng/state (:rng a1)) (rng/state (:rng a))))
      (doseq [[id m] (:means i1)
              :let [pv (get-in i1 [:vars id])
                    sc (get-in i1 [:scores id])
                    sd (Math/sqrt (max pv 1e-12))]]
        (is (<= (Math/abs (- sc m)) (+ (* 1.0 sd 8.0) 1e-9))))))
  (testing "selection is deterministic for zero tau and single candidate"
    (let [a (-> (arb/make-arbiter {:feature-width 2 :prior-var 0.04
                                   :tau 0.0 :seed 1 :explore :thompson})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          [_ info] (arb/select a {0 [0] 1 [1]})
          b (-> (arb/make-arbiter {:feature-width 2 :prior-var 0.04
                                   :explore :thompson :seed 99})
                (arb/add-candidate 7))]
      (is (= 0 (:chosen info)))
      (is (= {0 0.2 1 0.2} (:sds info)))
      (is (= {0 0.0 1 0.0} (:scores info)))
      (is (= 7 (:chosen (second (arb/select b {7 [0]})))))))
  (testing "Thompson exploration visits equal candidates both ways"
    (let [a (-> (arb/make-arbiter {:feature-width 2 :prior-var 0.01
                                   :explore :thompson :tau 1.0 :seed 42})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          counts (loop [i 0 aa a c0 0 c1 0]
                   (if (< i 400)
                     (let [[aa' info] (arb/select aa {0 [0] 1 [1]})]
                       (recur (inc i) aa'
                              (if (= 0 (:chosen info)) (inc c0) c0)
                              (if (= 1 (:chosen info)) (inc c1) c1)))
                     [c0 c1]))]
      (is (every? #(and (> (long %) 100) (< (long %) 300)) counts))
      (is (= 400 (reduce + counts))))))

(deftest observe-math-inflation-and-errors
  (testing "exact Bayesian linear observation update"
    (let [a (-> (arb/make-arbiter {:feature-width 3 :prior-var 0.04
                                   :sigma2 0.02 :forget 1.0})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          a1 (arb/observe a 0 [0 2] 1.0)
          st0 (arb/candidate-state a1 0)
          st1 (arb/candidate-state a1 1)]
      (is (vec-approx? (:mu st0) [0.4 0.0 0.4]))
      (is (vec-approx? (:var st0) [0.024 0.04 0.024]))
      (is (vec-approx? (:mu st1) [0.0 0.0 0.0]))
      (is (vec-approx? (:var st1) [0.04 0.04 0.04]))
      (let [a2 (arb/observe a1 0 [1] -0.5)
            st2 (arb/candidate-state a2 0)
            ;; v=0.04, denom=.06, err=-.5 -> mu=-.333333..., v=.04-.0016/.06
            exp-mu (/ (* 0.04 -0.5) 0.06)
            exp-v (- 0.04 (/ 0.0016 0.06))]
        (is (approx? (nth (:mu st2) 1) exp-mu))
        (is (approx? (nth (:var st2) 1) exp-v))
        (is (approx? (nth (:mu st2) 0) 0.4) "inactive feature mean unchanged")
        (is (approx? (nth (:var st2) 0) 0.024) "inactive feature var unchanged when forget=1"))))
  (testing "forget returns variances toward prior for all active candidates"
    (let [a (-> (arb/make-arbiter {:feature-width 3 :prior-var 0.04
                                   :sigma2 0.02 :forget 0.5})
                (arb/add-candidate 0)
                (arb/add-candidate 1))
          a1 (arb/observe a 0 [0 2] 1.0)
          st (arb/candidate-state a1 0)
          other (arb/candidate-state a1 1)
          infl 0.04
          denom (+ 0.02 infl infl)
          exp-mu (/ infl denom)
          exp-v (- infl (/ (* infl infl) denom))]
      (is (approx? (nth (:mu st) 0) exp-mu))
      (is (approx? (nth (:var st) 0) exp-v))
      (is (approx? (nth (:var st) 1) 0.04) "inactive feature returns to prior variance")
      (is (vec-approx? (:var other) [0.04 0.04 0.04])))
    (let [a (-> (arb/make-arbiter {:feature-width 3 :prior-var 0.01
                                   :sigma2 0.02 :forget 0.999})
                (arb/add-candidate 0))
          a1 (arb/observe a 0 [0] 0.0)
          st (arb/candidate-state a1 0)]
      (is (approx? (nth (:var st) 1) 0.01)
          "unobserved feature variance is bounded by prior variance")))
  (testing "long runs keep sparse feature variances bounded and finite"
    (let [prior 0.01
          a0 (-> (arb/make-arbiter {:feature-width 2 :prior-var prior
                                    :sigma2 0.02 :forget 0.999
                                    :explore :greedy})
                 (arb/add-candidate 0))
          a (loop [a a0 i 0]
              (if (< i 10000)
                (recur (arb/observe a 0 [0] (if (even? i) 1.0 -1.0)) (inc i))
                a))
          st (arb/candidate-state a 0)
          [_ info] (arb/select a {0 [0 1]})]
      (doseq [v (:var st)]
        (is (>= (double v) 0.0))
        (is (<= (double v) (+ prior 1e-12)))
        (is (not (or (Double/isNaN (double v)) (Double/isInfinite (double v))))))
      (is (every? #(and (>= (double %) 0.0)
                        (not (Double/isNaN (double %)))
                        (not (Double/isInfinite (double %))))
                  (vals (:sds info))))
      (is (= 0 (:chosen info)))))
  (testing "unobserved active candidate uncertainty grows toward prior"
    (let [prior 0.04
          a0 (-> (arb/make-arbiter {:feature-width 2 :prior-var prior
                                    :sigma2 0.02 :forget 0.5
                                    :explore :greedy})
                 (arb/add-candidate 0)
                 (arb/add-candidate 1))
          a1 (arb/observe a0 1 [0] 0.0)
          st1 (arb/candidate-state a1 1)
          v1 (double (nth (:var st1) 0))
          a2 (arb/observe a1 0 [0] 0.0)
          st2 (arb/candidate-state a2 1)
          v2 (double (nth (:var st2) 0))
          a3 (loop [a a2 i 0]
               (if (< i 20)
                 (recur (arb/observe a 0 [0] 0.0) (inc i))
                 a))
          v3 (double (nth (:var (arb/candidate-state a3 1)) 0))]
      (is (< v1 prior))
      (is (> v2 v1) "unobserved candidate variance grows when forget < 1")
      (is (<= v2 prior))
      (is (> v3 v2))
      (is (<= v3 prior))
      (is (approx? v3 prior 1e-3))))
  (testing "variance update cannot cancel negative and sds stay non-NaN"
    (let [a (-> (arb/make-arbiter {:feature-width 3 :prior-var 1e12
                                   :sigma2 1e-3 :forget 1.0
                                   :explore :thompson :seed 7})
                (arb/add-candidate 0)
                (arb/observe 0 [0 1 2] 1e6))
          st (arb/candidate-state a 0)
          [_ info] (arb/select a {0 [0 1 2]})]
      (doseq [v (:var st)]
        (is (>= (double v) 0.0))
        (is (not (or (Double/isNaN (double v))
                     (Double/isInfinite (double v))))))
      (doseq [sd (vals (:sds info))]
        (is (>= (double sd) 0.0))
        (is (not (or (Double/isNaN (double sd))
                     (Double/isInfinite (double sd))))))))
  (testing "invalid observations and feature specs error"
    (let [a (-> (arb/make-arbiter {:feature-width 3})
                (arb/add-candidate 0))]
      (is (thrown? Exception (arb/observe a 99 [0] 1.0)))
      (is (thrown? Exception (arb/observe a 0 [3] 1.0)))
      (is (thrown? Exception (arb/observe a 0 [0 0] 1.0)))
      (is (thrown? Exception (arb/select a {})))
      (is (thrown? Exception (arb/select a {0 [0 5]}))))))

(deftest dynamic-candidates-identity-retention-drop-and-no-fixed-k
  (let [a0 (arb/make-arbiter {:feature-width 3 :prior-var 0.04
                              :sigma2 0.02 :forget 1.0 :explore :greedy})
        a1 (reduce arb/add-candidate a0 [0 1 2 3 4 5])]
    (is (= [0 1 2 3 4 5] (arb/active-candidates a1)))
    (is (= 6 (count (get-in (arb/select a1 {0 [0] 1 [1] 2 [2]
                                             3 [0] 4 [1] 5 [2]})
                             [1 :means]))))
    (testing "active duplicate add errors and unknown retire errors"
      (is (thrown? Exception (arb/add-candidate a1 2)))
      (is (thrown? Exception (arb/retire-candidate a1 99))))
    (testing "retire archives exact state and re-add restores it"
      (let [a2 (arb/observe a1 2 [0] 1.0)
            st-before (arb/candidate-state a2 2)
            a3 (arb/retire-candidate a2 2)
            a4 (arb/add-candidate a3 2)]
        (is (= [0 1 3 4 5] (arb/active-candidates a3)))
        (is (= [2] (arb/archived-candidates a3)))
        (is (false? (:active? (arb/candidate-state a3 2))))
        (is (= st-before (arb/candidate-state a4 2)))
        (is (= (arb/candidate-state a2 2) (arb/candidate-state a4 2)))
        (is (= (arb/candidate-state (arb/observe a2 2 [1] 0.5) 2)
               (arb/candidate-state (arb/observe a4 2 [1] 0.5) 2)))))
    (testing "drop discards state and fresh add resets to prior"
      (let [a2 (arb/observe a1 3 [0] 1.0)
            a3 (arb/retire-candidate a2 3 {:drop? true})
            a4 (arb/add-candidate a3 3)
            st (arb/candidate-state a4 3)]
        (is (= [] (arb/archived-candidates a3)))
        (is (= [0.0 0.0 0.0] (:mu st)))
        (is (vec-approx? (:var st) [0.04 0.04 0.04]))
        (is (= [0 1 2 3 4 5] (arb/active-candidates a4)))))
    (testing "keyword ids sort deterministically and tie lowest"
      (let [ak (-> (arb/make-arbiter {:feature-width 2 :prior-var 0.04
                                      :explore :greedy})
                   (arb/add-candidate :b)
                   (arb/add-candidate :a))]
        (is (= [:a :b] (arb/active-candidates ak)))
        (is (= :a (:chosen (second (arb/select ak {:a [0] :b [0]})))))))))

;; --- differential parity vs the original dense-array arbiter reference ----------------

(defn- ref-forget-var [v gamma prior]
  (cond
    (== gamma 1.0) (double v)
    (<= prior 0.0) 0.0
    (<= v 0.0) 0.0
    :else (/ (* v prior)
             (+ (* gamma prior) (* (- 1.0 gamma) v)))))

(defn- ref-decay-mu [mu v gamma prior]
  (cond
    (== gamma 1.0) (double mu)
    (<= prior 0.0) (double mu)
    (<= v 0.0) (double mu)
    :else (let [nv (ref-forget-var v gamma prior)]
            (* (double mu) gamma (/ nv v)))))

(defn- ref-fresh [arb]
  (let [w (long (:feature-width arb))
        pv (double (:prior-var arb))
        mu (double-array w)
        var (double-array w)]
    (dotimes [j w] (aset var j pv))
    {:mu mu :var var}))

(defn- ref-make [opts]
  (let [o (merge arb/defaults opts)]
    {:feature-width (long (:feature-width o))
     :prior-var (double (:prior-var o))
     :sigma2 (double (:sigma2 o))
     :forget (double (:forget o))
     :explore (:explore o)
     :tau (double (:tau o))
     :seed (long (:seed o))
     :rng (rng/make-rng (long (:seed o)))
     :active {} :archived {}}))

(defn- ref-add [arb id]
  (if-let [st (get (:archived arb) id)]
    (-> arb
        (assoc-in [:active id] st)
        (update :archived dissoc id))
    (assoc-in arb [:active id] (ref-fresh arb))))

(defn- ref-retire [arb id]
  (let [st (get-in arb [:active id])]
    (-> arb
        (update :active dissoc id)
        (assoc-in [:archived id] st))))

(defn- ref-observe [arb id features y]
  (let [w (long (:feature-width arb))
        fs (vec features)
        forget (double (:forget arb))
        prior (double (:prior-var arb))
        s2 (double (:sigma2 arb))
        yy (double y)
        active (if (== forget 1.0)
                 (:active arb)
                 (into {}
                       (for [[cid st] (:active arb)]
                         (let [^doubles oldv (:var st)
                               ^doubles oldmu (:mu st)
                               nv (double-array w)
                               nmu (double-array w)]
                           (dotimes [j w]
                             (let [vj (aget oldv j)]
                               (aset nv j (ref-forget-var vj forget prior))
                               (aset nmu j (ref-decay-mu (aget oldmu j) vj forget prior))))
                           [cid (assoc st :var nv :mu nmu)]))))
        st (get active id)
        ^doubles mu (:mu st)
        ^doubles var (:var st)
        mu (double-array mu)
        var (double-array var)
        m (loop [i 0 acc 0.0]
            (if (< i (count fs))
              (recur (inc i) (+ acc (aget mu (long (nth fs i)))))
              acc))
        sum-v (loop [i 0 acc 0.0]
                (if (< i (count fs))
                  (recur (inc i) (+ acc (aget var (long (nth fs i)))))
                  acc))
        denom (+ s2 sum-v)
        err (- yy m)]
    (doseq [j fs]
      (let [jj (long j)
            v (aget var jj)]
        (aset mu jj (+ (aget mu jj) (* (/ v denom) err)))
        (aset var jj (max 0.0 (* v (/ (+ s2 (- sum-v v)) denom))))))
    (-> arb
        (assoc :active active)
        (assoc-in [:active id] {:mu mu :var var}))))

(defn- ref-candidate-state [arb id]
  (let [active? (contains? (:active arb) id)
        st (or (get (:active arb) id) (get (:archived arb) id))]
    {:id id
     :active? active?
     :mu (vec (:mu st))
     :var (vec (:var st))}))

(defn- cand-state-approx? [a b tol]
  (and (= (:id a) (:id b))
       (= (:active? a) (:active? b))
       (every? true? (map #(approx? %1 %2 tol) (:mu a) (:mu b)))
       (every? true? (map #(approx? %1 %2 tol) (:var a) (:var b)))))

(defn- ref-means-vars [arb id fs]
  (let [st (get-in arb [:active id])
        ^doubles mu (:mu st)
        ^doubles var (:var st)
        m (reduce + 0.0 (map (fn [f] (aget mu (long f))) fs))
        pv (max 0.0 (reduce + 0.0 (map (fn [f] (aget var (long f))) fs)))]
    [m pv]))

(deftest lazy-forgetting-matches-dense-reference-parity
  (doseq [[label forget] [["forget-0999" 0.999] ["forget-05" 0.5]
                          ["forget-09" 0.9]]]
    (testing label
      (let [opts {:feature-width 6 :prior-var 0.04 :sigma2 0.02
                  :forget forget :explore :greedy :tau 1.0 :seed 9}
            a0 (reduce arb/add-candidate (arb/make-arbiter opts) [0 1 2])
            r0 (reduce ref-add (ref-make opts) [0 1 2])
            fr (rng/make-rng 321)]
        (loop [i 0 a a0 r r0]
          (when (< i 80)
            (let [phase (mod i 17)
                  [a r]
                  (cond
                    (= phase 5)
                    (let [a' (arb/retire-candidate a 1)
                          r' (ref-retire r 1)]
                      (is (cand-state-approx? (arb/candidate-state a' 1)
                                              (ref-candidate-state r' 1) 1e-9))
                      [a' r'])
                    (= phase 11)
                    (let [a' (arb/add-candidate a 1)
                          r' (ref-add r 1)]
                      (is (cand-state-approx? (arb/candidate-state a' 1)
                                              (ref-candidate-state r' 1) 1e-9))
                      [a' r'])
                    :else [a r])
                  _ (if (contains? (:active a) 1) nil (is (not (contains? (:active r) 1))))
                  ids (arb/active-candidates a)
                  nid (nth ids (mod i (count ids)))
                  fs (vec (sort (distinct (repeatedly 2 #(rng/next-int! fr 6)))))
                  y (- (* 2.0 (rng/next-double! fr)) 1.0)
                  a2 (arb/observe a nid fs y)
                  r2 (ref-observe r nid fs y)]
              (doseq [cid (concat (arb/active-candidates a2)
                                  (arb/archived-candidates a2))]
                (let [ra (arb/candidate-state a2 cid)
                      rr (ref-candidate-state r2 cid)]
                  (is (= (:active? ra) (:active? rr))
                      (str label " active flag step " i " cand " cid))
                  (is (every? true?
                              (map (fn [x z] (approx? x z 1e-9))
                                   (:mu ra) (:mu rr)))
                      (str label " mu step " i " cand " cid))
                  (is (every? true?
                              (map (fn [x z] (approx? x z 1e-9))
                                   (:var ra) (:var rr)))
                      (str label " var step " i " cand " cid))))
              (when (contains? (:active a2) nid)
                (let [[m pv] (ref-means-vars r2 nid fs)
                      fby (into {} (for [cid (arb/active-candidates a2)]
                                     [cid fs]))
                      info (second (arb/select a2 fby))]
                  (is (approx? (get-in info [:means nid]) m 1e-9))
                  (is (approx? (get-in info [:vars nid]) pv 1e-9))))
              (recur (inc i) a2 r2))))))))

(deftest closed-form-lazy-forgetting-tracks-repeated-transform
  (let [prior 0.01
        gamma 0.5
        a0 (-> (arb/make-arbiter {:feature-width 4 :prior-var prior
                                  :sigma2 0.02 :forget gamma :explore :greedy})
               (arb/add-candidate 0)
               (arb/add-candidate 1))
        a1 (arb/observe a0 0 [0] 1.0)
        v0 (first (:var (arb/candidate-state a1 0)))
        ;; Advance clock with candidate 1 untouched-feature observes while
        ;; candidate 0 feature 0 is not touched.
        a2 (loop [a a1 i 0]
             (if (< i 25)
               (recur (arb/observe a 1 [1] 0.0) (inc i))
               a))
        v-closed (first (:var (arb/candidate-state a2 0)))
        v-repeat (loop [i 0 v v0]
                   (if (< i 25)
                     (recur (inc i) (ref-forget-var v gamma prior))
                     v))]
    (is (< v0 prior))
    (is (> v-closed v0))
    (is (<= v-closed prior))
    (is (approx? v-closed v-repeat 1e-12))
    (testing "huge dt stays bounded/finite (pow underflow -> prior)"
      (let [a3 (loop [a a1 i 0]
                 (if (< i 2000)
                   (recur (arb/observe a 1 [1] 0.0) (inc i))
                   a))
            st (arb/candidate-state a3 0)]
        (doseq [v (:var st)]
          (is (>= (double v) 0.0))
          (is (<= (double v) (+ prior 1e-12)))
          (is (not (or (Double/isNaN (double v))
                       (Double/isInfinite (double v))))))))))

(deftest arbiter-lazy-forgetting-long-run-bounded
  (doseq [[label opts]
          [["default" {:feature-width 64 :prior-var 0.01 :sigma2 0.02
                       :forget 0.999 :explore :greedy}]
           ["fast-forget" {:feature-width 32 :prior-var 1e-9 :sigma2 1e-3
                           :forget 0.5 :explore :thompson :seed 4}]
           ["no-forget" {:feature-width 32 :prior-var 0.04 :sigma2 0.02
                         :forget 1.0 :explore :greedy}]
           ["tiny-prior" {:feature-width 8 :prior-var 1.0e-300 :sigma2 0.02
                          :forget 0.9 :explore :greedy}]
           ["tiny-forget" {:feature-width 16 :prior-var 0.01 :sigma2 0.02
                           :forget 1e-6 :explore :greedy}]
           ["wide-lazy" {:feature-width 4096 :prior-var 0.01 :sigma2 0.02
                         :forget 0.999 :explore :greedy}]]]
    (testing label
      (let [a0 (reduce arb/add-candidate (arb/make-arbiter opts) [0 1 2])
            w (long (:feature-width a0))
            prior (double (:prior-var a0))
            steps (if (> w 1000) 300 1200)
            a (loop [a a0 i 0]
                (if (< i steps)
                  (let [cid (mod i 3)
                        fs [(mod (* i 3) (min w 12))
                            (mod (+ (* i 5) 7) (min w 12))]
                        y (if (even? i) 1.0 -1.0)]
                    (recur (arb/observe a cid fs y) (inc i)))
                  a))]
        (doseq [cid [0 1 2]]
          (let [st (arb/candidate-state a cid)]
            (doseq [v (:var st)]
              (is (>= (double v) 0.0))
              (is (<= (double v) (+ prior 1e-12)))
              (is (not (or (Double/isNaN (double v))
                           (Double/isInfinite (double v))))))
            (doseq [m (:mu st)]
              (is (not (or (Double/isNaN (double m))
                           (Double/isInfinite (double m))))))))
        (let [[_ info] (arb/select a {0 [0 1] 1 [2 3] 2 [4 5]})]
          (doseq [sd (vals (:sds info))]
            (is (>= (double sd) 0.0))
            (is (not (or (Double/isNaN (double sd))
                         (Double/isInfinite (double sd)))))))))))

;; --- read purity / immutability / aliasing contract tests ------------------------------

(deftest arbiter-read-purity-and-immutability
  (let [a0 (-> (arb/make-arbiter {:feature-width 4 :prior-var 0.04
                                  :sigma2 0.02 :forget 0.5
                                  :explore :thompson :tau 1.0 :seed 19})
               (arb/add-candidate 0)
               (arb/add-candidate 1))
        a1 (arb/observe a0 0 [0 2] 1.0)
        st0 (arb/candidate-state a1 0)
        st1 (arb/candidate-state a1 1)
        rng1 (rng/state (:rng a1))
        [a2 _] (arb/select a1 {0 [0 2] 1 [1 2]})
        rng2 (rng/state (:rng a2))
        [a-greedy info-g] (arb/select (assoc a1 :explore :greedy)
                                      {0 [0 2] 1 [1 2]})]
    (is (= st0 (arb/candidate-state a1 0))
        "select must not mutate input candidate state")
    (is (= st1 (arb/candidate-state a1 1)))
    (is (= rng1 (rng/state (:rng a1)))
        "select must not mutate input arbiter RNG array")
    (is (not= rng1 rng2) "Thompson select returns advanced RNG state")
    (is (= (assoc a1 :explore :greedy) a-greedy)
        "greedy select returns the input arbiter state unchanged")
    (is (= a1 (assoc a2 :rng (:rng a1))) "select preserves candidate maps")
    (is (= st0 (arb/candidate-state a1 0))
        "observed/returned arbiter is independent of old snapshot")
    (testing "observe returns a new arbiter; old arbs remain valid snapshots"
      (let [a3 (arb/observe a1 0 [0] -1.0)
            a4 (arb/observe a3 1 [1] 2.0)]
        (is (= st0 (arb/candidate-state a1 0)))
        (is (= st1 (arb/candidate-state a1 1)))
        (is (not= st0 (arb/candidate-state a4 0)))
        (is (not= st1 (arb/candidate-state a4 1)))
        (is (= (arb/candidate-state a3 0) (arb/candidate-state a3 0)))))
    (testing "archived candidates freeze at retirement and restore exactly"
      (let [b1 (arb/retire-candidate a1 1)
            arch-before (arb/candidate-state b1 1)
            b2 (loop [a b1 i 0]
                 (if (< i 40)
                   (recur (arb/observe a 0 [0 2] 0.5) (inc i))
                   a))
            arch-after (arb/candidate-state b2 1)
            b3 (arb/add-candidate b2 1)]
        (is (false? (:active? arch-before)))
        (is (= arch-before arch-after)
            "archived state is frozen while other candidates observe")
        (is (= (:var arch-before) (:var (arb/candidate-state b2 1))))
        (is (= (select-keys arch-before [:mu :var])
               (select-keys (arb/candidate-state b3 1) [:mu :var]))
            "re-adding archived candidate restores frozen state exactly")
        (is (true? (:active? (arb/candidate-state b3 1))))
        (let [react (arb/add-candidate b2 1)]
          (is (= (arb/candidate-state (arb/observe react 1 [1] 0.25) 1)
                 (arb/candidate-state (arb/observe b3 1 [1] 0.25) 1))
              "reactivated forgetting resumes identically"))))))

(deftest arbiter-internal-state-stays-sparse
  (let [a (-> (arb/make-arbiter {:feature-width 10000 :prior-var 0.01
                                 :sigma2 0.02 :forget 0.5 :explore :greedy})
              (arb/add-candidate 0)
              (arb/add-candidate 1)
              (arb/observe 0 [3 7] 1.0)
              (arb/observe 1 [2] -1.0)
              (arb/observe 0 [3] 0.5))
        st0 (get-in a [:active 0])
        st1 (get-in a [:active 1])]
    (is (<= (count (:feat st0)) 2)
        "candidate stores only features touched by observations")
    (is (<= (count (:feat st1)) 1))
    (is (not (contains? st0 :mu))
        "no dense W-length state arrays in candidate maps")
    (is (not (contains? st0 :var)))
    (let [[_ info] (arb/select a {0 [3 7] 1 [2]})]
      (is (number? (get-in info [:means 1])))
      (is (every? #(and (number? %) (>= (double %) 0.0)
                        (<= (double %) (+ 0.02 1e-12))
                        (not (Double/isNaN (double %))))
                  (vals (:vars info))))
      (is (= [0 1] (arb/active-candidates a))))))

(defn- dense-legacy-arbiter [arb]
  (let [dense-of (fn [id]
                   (let [cs (arb/candidate-state arb id)]
                     {:mu (double-array (:mu cs))
                      :var (double-array (:var cs))}))]
    (-> (dissoc arb :clock)
        (assoc :active (into {} (for [[id _] (:active arb)] [id (dense-of id)])))
        (assoc :archived (into {} (for [[id _] (:archived arb)] [id (dense-of id)]))))))

(deftest legacy-dense-arbiter-migrates-to-sparse
  (let [a0 (-> (arb/make-arbiter {:feature-width 8 :prior-var 0.01 :sigma2 0.02
                                  :forget 0.9 :seed 7})
               (arb/add-candidate 0)
               (arb/add-candidate 1))
        [a1 _] (arb/select a0 {0 [0 1] 1 [1 2]})
        a2 (arb/observe a1 0 [0 1] 1.5)
        legacy (dense-legacy-arbiter a2)
        migrated (arb/migrate-legacy-state legacy)]
    (is (not (contains? legacy :clock)))
    (is (= 0 (:clock migrated)))
    (doseq [id [0 1]]
      (is (= (arb/candidate-state a2 id)
             (arb/candidate-state migrated id))))
    (is (= (arb/active-candidates a2) (arb/active-candidates migrated)))
    (let [[a3 info3] (arb/select a2 {0 [0 1] 1 [1 2]})
          [a4 info4] (arb/select migrated {0 [0 1] 1 [1 2]})]
      (is (= (:chosen info3) (:chosen info4)))
      (let [a5 (arb/observe a3 1 [1 2] -0.5)
            a6 (arb/observe a4 1 [1 2] -0.5)]
        (doseq [id [0 1]]
          (let [c5 (arb/candidate-state a5 id)
                c6 (arb/candidate-state a6 id)]
            (is (every? true?
                        (map (fn [x y] (< (Math/abs (- (double x) (double y))) 1e-12))
                             (:mu c5) (:mu c6))))
            (is (every? true?
                        (map (fn [x y] (< (Math/abs (- (double x) (double y))) 1e-12))
                             (:var c5) (:var c6))))))))))

(deftest stale-posterior-means-decay-with-forgetting
  (let [prior 0.04 sigma2 0.02 gamma 0.5
        a0 (-> (arb/make-arbiter {:feature-width 2 :prior-var prior
                                  :sigma2 sigma2 :forget gamma :explore :greedy})
               (arb/add-candidate 0)
               (arb/add-candidate 1))
        a1 (arb/observe a0 0 [0] 1.0)
        st1 (arb/candidate-state a1 0)
        mu0 (double (first (:mu st1)))
        v0 (double (first (:var st1)))
        a2 (loop [a a1 i 0]
             (if (< i 25) (recur (arb/observe a 1 [1] 0.0) (inc i)) a))
        st2 (arb/candidate-state a2 0)
        mu25 (double (first (:mu st2)))
        v25 (double (first (:var st2)))
        gp (Math/pow gamma 25.0)
        tau0 (/ 1.0 v0)
        tau25 (+ (* gp tau0) (/ (- 1.0 gp) prior))
        exp-v (/ 1.0 tau25)
        exp-mu (* mu0 (/ (* gp tau0) tau25))
        info (second (arb/select a2 {0 [0] 1 [1]}))
        a3 (loop [a a2 i 0]
             (if (< i 2000) (recur (arb/observe a 1 [1] 0.0) (inc i)) a))
        mu-long (double (first (:mu (arb/candidate-state a3 0))))]
    (is (> mu0 0.0))
    (is (> mu25 0.0))
    (is (< (Math/abs mu25) (Math/abs mu0))
        "stale posterior mean decays together with precision forgetting")
    (is (approx? mu25 exp-mu 1e-12))
    (is (approx? v25 exp-v 1e-12))
    (is (approx? (get-in info [:means 0]) mu25 1e-12)
        "greedy select reports the lazily decayed mean")
    (is (< (Math/abs mu-long) 1e-12)
        "mean decays to the zero prior mean after a long untouched gap")))
