(ns holon.region.belief-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.belief :as b]
            [holon.agent.efe-model :as efe-model]
            [holon.region.schema :as schema]
            [holon.region.state :as st]
            [holon.region.checkpoint :as cp]
            [holon.lattice.ledger :as ledger]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-12))

(defn- sch
  ([id type K] (sch id type K (if (= type :count)
                                {:alpha 1.0 :beta 1.0}
                                (vec (repeat K 1.0)))))
  ([id type K prior]
   {:channel-id id :type type :K K :prior prior
    :support-bins (if (= type :count)
                    [{:lo 0 :hi :inf}]
                    (mapv (fn [i] {:outcome i}) (range K)))}))

(deftest all-v1-channel-types-and-priors
  (testing "Gamma-Poisson count prior Gamma(1,1), additive sufficient stats"
    (let [n0 (b/make-channel-node (sch :c :count 1))
          p0 (b/predictive n0)]
      (is (= schema/schema-version (get-in n0 [:schema :schema-version])))
      (is (= :negative-binomial (:type p0)))
      (is (= {:alpha 1.0 :beta 1.0} (:prior n0)))
      (is (approx= 1.0 (:mean p0)))
      (is (approx= 2.0 (:variance p0)))
      (let [n1 (b/update-node n0 3)
            p1 (b/predictive n1)
            n2 (b/update-node n1 2)
            p2 (b/predictive n2)]
        (is (= 3.0 (:sum-counts n1)))
        (is (= 1.0 (:exposure n1)))
        (is (approx= 2.0 (:mean p1)))
        (is (approx= 3.0 (:variance p1)))
        (is (= 5.0 (:sum-counts n2)))
        (is (= 2.0 (:exposure n2)))
        (is (approx= 2.0 (:mean p2)))
        (is (approx= (/ 8.0 3.0) (:variance p2)))
        (is (thrown? Exception (b/update-node n2 -1))))
      (testing "custom prior"
        (let [nc (b/make-channel-node (assoc (sch :c :count 1) :prior {:alpha 2.0 :beta 3.0}))
              p (b/predictive nc)
              nc1 (b/update-node nc 4)]
          (is (approx= (/ 2.0 3.0) (:mean p)))
          (is (approx= (+ (/ 2.0 3.0) (/ 2.0 9.0)) (:variance p)))
          (is (approx= 4.0 (:sum-counts nc1)))
          (is (approx= 1.0 (:exposure nc1)))
          (is (approx= 1.5 (:mean (b/predictive nc1))))
          (is (approx= 1.875 (:variance (b/predictive nc1))))))))
  (testing "Beta-Binomial binary prior Beta(1,1)"
    (let [n0 (b/make-channel-node (sch :p :binary 2))
          p0 (b/predictive n0)
          n1 (b/update-node n0 1)
          p1 (b/predictive n1)
          n2 (b/update-node n1 0)
          p2 (b/predictive n2)]
      (is (= {:alpha 1.0 :beta 1.0} (:prior n0)))
      (is (approx= 0.5 (:mean p0)))
      (is (approx= (/ 1.0 12.0) (:variance p0)))
      (is (= 1 (:successes n1)) (= 0 (:failures n1)))
      (is (approx= (/ 2.0 3.0) (:mean p1)))
      (is (approx= (/ 1.0 18.0) (:variance p1)))
      (is (= 1 (:successes n2)) (= 1 (:failures n2)))
      (is (approx= 0.5 (:mean p2)))
      (is (approx= 0.05 (:variance p2)))
      (is (thrown? Exception (b/update-node n2 2)))
      (testing "custom prior"
        (let [nc (b/make-channel-node (assoc (sch :p :binary 2) :prior {:alpha 2.0 :beta 3.0}))]
          (is (approx= 0.4 (:mean (b/predictive nc))))
          (is (approx= 0.04 (:variance (b/predictive nc))))))))
  (testing "Dirichlet-Multinomial categorical K=4"
    (let [n0 (b/make-channel-node (sch :k :categorical 4))
          p0 (b/predictive n0)
          n1 (b/update-node (b/update-node n0 2) 2)
          p1 (b/predictive n1)]
      (is (= [1.0 1.0 1.0 1.0] (:prior n0)))
      (is (= [0.25 0.25 0.25 0.25] (:probs p0)))
      (is (approx= 1.5 (:mean p0)))
      (is (approx= 1.25 (:variance p0)))
      (is (= [0 0 2 0] (:counts n1)))
      (is (= 4 (count (:probs p1))))
      (doseq [[got exp] (map vector (:probs p1)
                                  [0.16666666666666666 0.16666666666666666
                                   0.5 0.16666666666666666])]
        (is (approx= exp got)))
      (is (approx= (/ 5.0 3.0) (:mean p1)))
      (is (approx= (/ 8.0 9.0) (:variance p1)))
      (is (= (:probs (b/predictive n1)) (b/predictive-probs n1)))
      (is (thrown? Exception (b/update-node n1 4)))
      (testing "custom prior"
        (let [nc (b/make-channel-node (assoc (sch :k :categorical 3) :prior [2.0 1.0 1.0]))
              p (b/predictive nc)]
          (is (= [0.5 0.25 0.25] (:probs p)))))))
  (testing "binned categorical K<=64"
    (let [spec (assoc (sch :b :binned 5)
                      :support-bins (mapv (fn [i] {:lo i :hi (inc i)}) (range 5))
                      :bin-edges [1.0 2.0 3.0 4.0])
          n0 (b/make-channel-node spec)
          p0 (b/predictive n0)
          n1 (b/update-node n0 3)
          p1 (b/predictive n1)]
      (is (= :binned (:type n0)))
      (is (= :binned (get-in n0 [:schema :type])))
      (is (= 5 (get-in n0 [:schema :K])))
      (is (= (:support-bins spec) (:support p0)))
      (is (approx= 2.0 (:mean p0)))
      (is (= 1 (get-in n1 [:counts 3])))
      (is (= 5 (count (:probs p1))))
      (doseq [[got exp] (map vector (:probs p1)
                                  [0.16666666666666666 0.16666666666666666
                                   0.16666666666666666 0.3333333333333333
                                   0.16666666666666666])]
        (is (approx= exp got)))
      (is (approx= (/ 13.0 6.0) (:mean p1)))
      (is (thrown? Exception (b/update-node n1 5))))))

(deftest predictive-props-precision-regime-uncertainty
  (let [n0 (b/make-channel-node (sch :k :categorical 4))
        peaked (assoc (b/make-channel-node (sch :k :categorical 4))
                      :counts [1000 0 0 0])
        bin0 (b/make-channel-node (sch :p :binary 2))
        cnt (b/make-channel-node (sch :c :count 1))]
    (is (= [0.5 0.5] (b/predictive-probs bin0)))
    (is (= [1.0] (b/predictive-probs cnt)))
    (is (approx= 0.0 (b/precision-norm n0)))
    (is (approx= 0.0 (b/precision-norm bin0)))
    (is (= 1.0 (b/precision-norm cnt)))
    (let [probs (b/predictive-probs peaked)
          H (- (reduce + 0.0 (for [q probs :when (> q 0.0)] (* q (Math/log q)))))
          exp (max 0.0 (min 1.0 (- 1.0 (/ H (Math/log 4.0)))))]
      (is (approx= exp (b/precision-norm peaked)))
      (is (approx= 0.9829500781515211 (b/precision-norm peaked)))
      (is (> (b/precision-norm peaked) 0.98))
      (is (<= (b/precision-norm peaked) 1.0)))
    (is (= (:variance (b/predictive n0)) (b/uncertainty n0)))
    (is (= {} (b/source-weights n0)))
    (is (= {:flag :stable :probability 1.0} (b/regime n0)))
    (is (= {:flag :rising :probability 0.7}
           (b/regime (assoc n0 :regime {:flag :rising :probability 0.7}))))
    (is (= (:schema n0) (b/schema-of n0)))
    (is (= {:src 1.0} (b/source-weights (assoc n0 :source-weights {:src 1.0}))))))

(deftest lazy-attach-same-map-and-idempotent
  (let [spec (sch :new :binary 2)
        ch0 {}
        ch1 (b/lazy-attach ch0 spec)
        n1 (get ch1 :new)
        ch2 (b/lazy-attach ch1 spec)
        existing (b/update-node n1 1)
        ch3 (b/lazy-attach (assoc ch1 :new existing) spec)]
    (is (= {} ch0))
    (is (contains? ch1 :new))
    (is (= :new (:channel-id n1)))
    (is (= 0 (:successes n1) (:failures n1)))
    (is (= ch1 ch2))
    (is (= existing (get ch3 :new)))
    (is (= 1 (:successes (get ch3 :new))))))

(deftest combine-nodes-sufficient-stats-transfer-and-guards
  (testing "count additive stats and recomputed posterior from prior"
    (let [a (-> (b/make-channel-node (sch :c :count 1))
                (b/update-node 3))
          b (-> (b/make-channel-node (sch :c :count 1))
                (b/update-node 2))
          [m st] (b/combine-nodes a b)]
      (is (= :combined st))
      (is (= 5.0 (:sum-counts m)))
      (is (= 2.0 (:exposure m)))
      (is (approx= 2.0 (:mean (b/predictive m))))
      (is (approx= (/ 8.0 3.0) (:variance (b/predictive m))))
      (is (= a (-> (b/make-channel-node (sch :c :count 1)) (b/update-node 3))))))
  (testing "binary additive successes/failures"
    (let [x (b/make-channel-node (sch :p :binary 2))
          x1 (b/update-node x 1)
          x2 (b/update-node (b/make-channel-node (sch :p :binary 2)) 0)
          [comb st] (b/combine-nodes x1 x2)]
      (is (= :combined st))
      (is (= 1 (:successes comb)))
      (is (= 1 (:failures comb)))
      (is (approx= 0.5 (:mean (b/predictive comb))))))
  (testing "categorical and binned counts add"
    (let [a (b/update-node (b/make-channel-node (sch :k :categorical 4)) 1)
          c (b/update-node (b/make-channel-node (sch :k :categorical 4)) 2)
          [m st] (b/combine-nodes a c)]
      (is (= :combined st))
      (is (= [0 1 1 0] (:counts m))))
    (let [a (b/update-node (b/make-channel-node (sch :b :binned 3)) 0)
          c (b/update-node (b/make-channel-node (sch :b :binned 3)) 2)
          [m st] (b/combine-nodes a c)]
      (is (= :combined st))
      (is (= [1 0 1] (:counts m)))))
  (testing "incompatibility on type/channel/K/prior/support-bins"
    (let [base (b/make-channel-node (sch :k :categorical 4))
          variants [(b/make-channel-node (sch :k :binary 2))
                    (b/make-channel-node (sch :other :categorical 4))
                    (b/make-channel-node (sch :k :categorical 5))
                    (b/make-channel-node (assoc (sch :k :categorical 4) :prior [2.0 1.0 1.0 1.0]))
                    (b/make-channel-node (assoc (sch :k :categorical 4)
                                                :support-bins [{:outcome 0} {:outcome 1}
                                                               {:outcome 2} {:outcome 3 :extra 1}]))]]
      (doseq [v variants]
        (is (= [nil :incompatible] (b/combine-nodes base v)))
        (is (false? (b/compatible? base v)))))
    (testing "SHA-256 digest collision guard uses full canonical schema equality"
      (let [a (b/make-channel-node (sch :k :categorical 4))
            c (b/make-channel-node (sch :k :categorical 5))]
        (with-redefs [schema/digest (constantly "same-digest")]
          (is (= "same-digest" (schema/digest (:schema a)) (schema/digest (:schema c))))
          (is (false? (b/compatible? a c)))
          (is (= [nil :incompatible] (b/combine-nodes a c)))))))
  (testing "archive keeps state inspectable"
    (let [n (b/update-node (b/make-channel-node (sch :p :binary 2)) 1)
          a (b/archive-node n)]
      (is (true? (:archived? a)))
      (is (false? (:active? a)))
      (is (= (:successes n) (:successes a)))
      (is (= (:schema n) (:schema a)))
      (is (false? (:archived? n)))))
  (testing "forecast ledger hooks"
    (let [node (b/make-channel-node (sch :p :binary 2))
          [n l id] (b/issue-forecast node 0.5 nil)]
      (is (= id (:forecast-ledger-id n)))
      (is (= 2 (:next-id l)))
      (is (= 1 (count (:entries l))))
      (let [[n2 l2] (b/resolve-forecast n l id 1)]
        (is (nil? (:forecast-ledger-id n2)))
        (is (= 1 (count (ledger/resolved l2))))
        (is (= 1 (:outcome (first (ledger/resolved l2)))))
        (is (= id (:id (first (ledger/resolved l2)))))))))

(deftest belief-state-checkpoint-and-continuation
  (let [p-schema (sch :p :binary 2)
        c-schema (sch :c :count 1)
        s0 (st/make-state
            {:seed 777
             :belief-forget 1.0 :belief-shock-discount 1.0
             :initial-columns [{:id :col:0 :atom :a}]
             :initial-regions
             [{:id :region:0 :members [:col:0]
               :channels {:p p-schema :c c-schema}}]})
        s1 (st/commit s0 {:channels {:p 1 :c 3}})
        s2 (st/commit s1 {:channels {:p 0 :c 2}})
        text (cp/encode (cp/checkpoint s2))
        r (cp/restore text)]
    (is (= (cp/encode (cp/checkpoint s2)) (cp/encode (cp/checkpoint r))))
    (is (= (get-in s2 [:regions :region:0 :channels])
           (get-in r [:regions :region:0 :channels])))
    (is (= 1 (get-in s2 [:regions :region:0 :channels :p :successes])))
    (is (= 1 (get-in s2 [:regions :region:0 :channels :p :failures])))
    (is (= 5.0 (get-in s2 [:regions :region:0 :channels :c :sum-counts])))
    (is (= 2.0 (get-in s2 [:regions :region:0 :channels :c :exposure])))
    (let [next-ev {:channels {:p 1 :c 1}}
          orig (st/commit s2 next-ev)
          cont (st/commit r next-ev)]
      (is (= (cp/encode (cp/checkpoint orig))
             (cp/encode (cp/checkpoint cont))))
      (is (= 2 (get-in orig [:regions :region:0 :channels :p :successes])))
      (is (= 6.0 (get-in orig [:regions :region:0 :channels :c :sum-counts]))))))

(deftest forgetting-and-shock-discount-node-statistics
  (testing "forget-node decays every sufficient statistic toward the prior"
    (let [c (-> (b/make-channel-node (sch :c :count 1))
                (b/update-node 3) (b/update-node 2))
          cf (b/forget-node c 0.5)
          p (-> (b/make-channel-node (sch :p :binary 2))
                (b/update-node 1) (b/update-node 1) (b/update-node 0))
          pf (b/forget-node p 0.5)
          k (-> (b/make-channel-node (sch :k :categorical 4))
                (b/update-node 2) (b/update-node 2))
          kf (b/forget-node k 0.5)]
      (is (approx= 2.5 (:sum-counts cf)))
      (is (approx= 1.0 (:exposure cf)))
      (is (approx= 1.75 (:mean (b/predictive cf))))
      (is (approx= 1.0 (:successes pf)))
      (is (approx= 0.5 (:failures pf)))
      (is (approx= (/ 2.0 3.5) (:mean (b/predictive pf))))
      (is (= [0.0 0.0 1.0 0.0] (mapv double (:counts kf))))
      (is (approx= (/ 1.0 5.0) (first (:probs (b/predictive kf)))))
      (is (thrown? Exception (b/forget-node c -0.1)))
      (is (thrown? Exception (b/forget-node c 1.1)))))
  (testing "update-node 3-arity forgets old evidence before adding the outcome"
    (let [c0 (b/make-channel-node (sch :c :count 1))
          c1 (b/update-node c0 3 0.5)
          c2 (b/update-node c1 2 0.5)
          p0 (b/make-channel-node (sch :p :binary 2))
          p1 (b/update-node p0 1 0.5)
          p2 (b/update-node p1 0 0.5)
          k0 (b/make-channel-node (sch :k :categorical 4))
          k1 (b/update-node k0 1 0.5)
          k2 (b/update-node k1 2 0.5)]
      (is (= 3.0 (:sum-counts c1)))
      (is (= 1.0 (:exposure c1)))
      (is (approx= 3.5 (:sum-counts c2)))
      (is (approx= 1.5 (:exposure c2)))
      (is (approx= 1.0 (:successes p1)))
      (is (approx= 0.0 (:failures p1)))
      (is (approx= 0.5 (:successes p2)))
      (is (approx= 1.0 (:failures p2)))
      (is (= [0.0 1.0 0.0 0.0] (mapv double (:counts k1))))
      (is (= [0.0 0.5 1.0 0.0] (mapv double (:counts k2))))
      (is (thrown? Exception (b/update-node c0 1 1.5)))))
  (testing "shock-discount tempers the posterior toward the prior"
    (let [c (-> (b/make-channel-node (sch :c :count 1))
                (b/update-node 10) (b/update-node 10))
          before (b/predictive c)
          d (b/shock-discount c 0.25)
          after (b/predictive d)]
      (is (approx= 5.0 (:sum-counts d)))
      (is (approx= 0.5 (:exposure d)))
      (is (< (:mean after) (:mean before)))
      (is (> (:mean after) 1.0))
      (is (approx= 20.0 (:sum-counts c)) "input node unchanged")))
  (testing "binary predictive accepts fractional sufficient statistics"
    (let [n0 (b/make-channel-node (sch :p :binary 2))
          n1 (b/update-node (b/update-node n0 1 1.0) 0 0.5)]
      (is (approx= 0.5 (:successes n1)))
      (is (approx= 1.0 (:failures n1)))
      (is (approx= (/ 1.5 3.5) (:mean (b/predictive n1)))))))

(deftest action-conditioned-transition-and-outcome-likelihoods
  (let [m0 (b/make-action-model {:actions 2 :states 2 :outcomes 2
                                 :prior 1.0 :forget 0.5})
        m1 (-> m0
               (b/action-model-update 0 0 1 1)
               (b/action-model-update 0 0 1 1)
               (b/action-model-update 1 0 0 0))
        p0 (b/transition-probs m1 0 0)
        p1 (b/transition-probs m1 1 0)
        o0 (b/outcome-probs m1 0 0)
        o1 (b/outcome-probs m1 1 0)
        rows (b/action-outcome-likelihood m1 0)
        mat (b/action-transition-matrix m1 1)]
    (is (= 3 (:observations m1)))
    (is (approx= 1.0 (reduce + p0)))
    (is (approx= 1.0 (reduce + p1)))
    (is (> (nth p0 1) (nth p0 0)) "action 0 transitions toward state 1")
    (is (> (nth p1 0) (nth p1 1)) "action 1 stays in state 0")
    (is (> (nth o0 1) (nth o0 0)) "action 0 predicts outcome 1")
    (is (> (nth o1 0) (nth o1 1)) "action 1 predicts outcome 0")
    (is (= 2 (count rows)))
    (is (approx= 1.0 (reduce + (first rows))))
    (is (= 2 (count mat)))
    (let [tc (:transition-counts m1)
          idx (fn [a s s'] (+ (* (+ (* a 2) s) 2) s'))
          oc (:outcome-counts m1)
          oidx (fn [a s o] (+ (* (+ (* a 2) s) 2) o))]
      (is (approx= 1.5 (get tc (idx 0 0 1) 0.0))
          "forgetting decays only the visited (action,state) rows")
      (is (approx= 0.0 (get tc (idx 0 0 0) 0.0)))
      (is (approx= 1.5 (nth oc (oidx 0 0 1))))
      (is (approx= 0.0 (nth oc (oidx 0 0 0))))
      (is (approx= 1.0 (get tc (idx 1 0 0) 0.0))))
    (testing "shock discount and combine"
      (let [d (b/shock-discount-action-model m1 0.25)]
        (is (approx= (* 0.25 1.5)
                     (get (:transition-counts d) (+ (* (+ (* 0 2) 0) 2) 1) 0.0)))
        (is (= m1 (b/forget-action-model m1 1.0))))
      (let [[c st] (b/combine-action-models m1 m1)]
        (is (= :combined st))
        (is (= 6 (:observations c)))
        (is (approx= (+ (get (:transition-counts m1) 0 0.0)
                        (get (:transition-counts m1) 0 0.0))
                     (get (:transition-counts c) 0 0.0))))
      (let [bad (b/make-action-model {:actions 2 :states 3 :outcomes 2})]
        (is (= [nil :incompatible] (b/combine-action-models m1 bad)))))
    (testing "validation"
      (is (thrown? Exception (b/make-action-model {:actions 0 :states 2 :outcomes 2})))
      (is (thrown? Exception (b/make-action-model {:actions 1 :states 2 :outcomes 2
                                                   :forget 1.5})))
      (is (thrown? Exception (b/action-model-update m1 2 0 0 0)))
      (is (thrown? Exception (b/action-model-update m1 0 2 0 0)))
      (is (thrown? Exception (b/action-model-update m1 0 0 0 2)))
      (is (thrown? Exception (b/transition-probs m1 0 2))))))


(deftest action-model-rowwise-forgetting-and-targeted-shock
  (let [m0 (b/make-action-model {:actions 2 :states 2 :outcomes 2
                                 :prior 1.0 :forget 0.5})
        m1 (-> m0
               (b/action-model-update 0 0 1 1)
               (b/action-model-update 0 0 1 1)
               (b/action-model-update 1 1 0 0))
        tc (:transition-counts m1)
        row-index (fn [a s sp] (+ (* (+ (* a 2) s) 2) sp))
        m2 (b/action-model-update m1 0 0 1 1)
        tc2 (:transition-counts m2)]
    (is (approx= 1.5 (get tc (row-index 0 0 1) 0.0)))
    (is (approx= 1.0 (get tc (row-index 1 1 0) 0.0)))
    (is (approx= 1.75 (get tc2 (row-index 0 0 1) 0.0)))
    (is (approx= 1.0 (get tc2 (row-index 1 1 0) 0.0))
        "unvisited rows are untouched by tabular Dirichlet forgetting")
    (let [shocked (b/shock-discount-action-model-row m2 0.25 0 0)
          tcs (:transition-counts shocked)]
      (is (approx= (* 0.25 1.75) (get tcs (row-index 0 0 1) 0.0)))
      (is (approx= 1.0 (get tcs (row-index 1 1 0) 0.0))
          "row shock discount leaves unrelated room/action rows intact"))
    (testing "validation"
      (is (thrown? Exception (b/shock-discount-action-model-row m1 2.0 0 0)))
      (is (thrown? Exception (b/shock-discount-action-model-row m1 0.5 5 0))))))


(deftest a-saved-tendency-to-move-does-not-grow-with-the-map
  (let [plain (fn [n] (-> (b/make-action-model {:actions 1 :states 40 :outcomes 2 :prior 1.0
                                                :forget 1.0 :active-state-indices (range n)})
                          (as-> m (reduce (fn [m _] (b/action-model-update m 0 0 1 0)) m (range 10)))))
        saved (fn [n] (assoc (plain n) :prior-table
                             {:group-of {0 :g} :stay-bias {:g {0 [0.4 1.6]}}}))
        seen (fn [m] (nth (b/transition-probs m 0 0) 1))
        stays (fn [m] (first (b/transition-probs m 0 0)))]
    (doseq [n [2 5 12 30]]
      (is (< (Math/abs (- (/ (stays (saved n)) (stays (plain n))) (* 0.2 n))) 1e-9)
          "a fifth of the prior weight is on staying")
      (is (<= (* 0.9 (seen (plain n))) (seen (saved n)))
          "what was seen ten times is not drowned"))))

(deftest structured-prior-tables-drive-predictions-and-novelty
  (let [opts {:actions 1 :states 2 :outcomes 2 :prior 1.0 :forget 1.0}
        scalar (b/make-action-model opts)
        table {:group-of {0 :wing}
               :outcomes {:wing {0 [1.5 0.5]}}
               :modalities {:wing {:signal {0 [0.5 1.5]}}}
               :stay-bias {:wing {0 [1.5 0.5]}}}
        model (b/make-action-model
               (assoc opts :active-state-indices [0] :prior-table table))]
    (is (= scalar (b/make-action-model (assoc opts :prior-table nil))))
    (is (= [1.5 0.5] (b/outcome-row-alphas model 0 0)))
    (is (approx= 0.75 (first (b/outcome-probs model 0 0))))
    (is (approx= (/ 3.0 7.0) (first (b/transition-probs model 0 0))))
    (is (approx= (/ 4.0 7.0) (second (b/transition-probs model 0 0)))
        "unseen state retains its separate novelty allowance")
    (let [with-exit (b/set-active-state-indices model [0 1])]
      (is (approx= 0.75 (first (b/transition-probs with-exit 0 0))))
      (is (approx= 0.25 (second (b/transition-probs with-exit 0 0)))))
    (is (not= (efe-model/dirichlet-parameter-novelty scalar 0 0)
              (efe-model/dirichlet-parameter-novelty model 0 0)))
    (is (nil? @(b/prepared-cache-holder model))))
  (let [table {:group-of {0 :wing}
               :modalities {:wing {:signal {0 [0.5 1.5]}}}}
        scalar (b/make-action-model
                {:actions 1 :states 1 :prior 1.0
                 :modalities [{:id :signal :type :categorical :K 2}]})
        model (b/make-action-model
               {:actions 1 :states 1 :prior 1.0 :prior-table table
                :modalities [{:id :signal :type :categorical :K 2}]})]
    (is (= [0.5 1.5] (b/modality-row-alphas model :signal 0 0)))
    (is (approx= 0.25 (first (b/modality-outcome-probs model :signal 0 0))))
    (is (not= (efe-model/modality-dirichlet-row-novelty scalar :signal 0 0)
              (efe-model/modality-dirichlet-row-novelty model :signal 0 0)))))
