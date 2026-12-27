(ns holon.agent.emission-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.emission :as em]
            [holon.region.belief :as belief]
            [holon.rng :as rng]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- bit-rate [model node j]
  (let [a (double (:alpha0 model))
        b (double (:beta0 model))
        n (double (:n node))]
    (/ (+ a (double (get (:counts node) (long j) 0.0)))
       (+ a b n))))

(defn- dense-log-likelihood [model state bits]
  (let [node (em/state-node model state)
        active (set (map long bits))]
    (reduce + 0.0
            (for [j (range (long (:width model)))
                  :let [p (double (bit-rate model node j))]]
              (Math/log (if (contains? active j) p (- 1.0 p)))))))

(deftest log-likelihood-matches-dense-product-and-novelty
  (let [model (em/make-model
               {:width 16 :alpha0 1.0 :beta0 3.0
                :states {:a {:n 5.0 :counts {1 3.0 4 1.0 9 2.0}}
                         :b {:n 2.0 :counts {2 2.0}}}})
        bits [1 4 7 15]
        ll-a (em/log-likelihood model :a bits)
        ll-b (em/log-likelihood model :b bits)
        ll-c (em/log-likelihood model :c bits)
        nov (em/novelty-log-likelihood model bits)
        all (em/log-likelihoods model [:a :b :c] bits)]
    (is (approx? (dense-log-likelihood model :a bits) ll-a 1e-10))
    (is (approx? (dense-log-likelihood model :b bits) ll-b 1e-10))
    (is (approx? (dense-log-likelihood model :c bits) ll-c 1e-10))
    (is (approx? (dense-log-likelihood model :c bits) nov 1e-10))
    (is (approx? 0.25 (em/prior-rate model) 1e-12))
    (is (approx? ll-a (get all :a) 1e-12))
    (is (approx? ll-c (get all :c) 1e-12))
    (is (approx? (em/baseline-Z model 5.0 {1 3.0 4 1.0 9 2.0})
                 (get-in (em/state-node model :a) [:Z]) 1e-12))
    (testing "wide sparse universe remains O(|x|) and finite"
      (let [wide (em/make-model
                  {:width 100000 :alpha0 1.0 :beta0 9.0
                   :states {:s {:n 4.0 :counts {3 2.0 99999 1.0}}}})
            ll (em/log-likelihood wide :s [3 50 99999])]
        (is (and (== (double ll) (double ll))
                 (< (Math/abs (double ll)) Double/POSITIVE_INFINITY))))
      (is (thrown? Exception (em/log-likelihood model :a [16])))
      (is (thrown? Exception (em/log-likelihood model :a [-1]))))))

(deftest redundancy-scaled-sdr-precision-and-channel-potentials
  (let [model (em/make-model {:width 8 :pi-emit 2.4 :kbar 3.0})
        default-pi-model (em/make-model {:width 8 :pi-emit 1.5})]
    (is (approx? 0.8 (em/sdr-precision model [0 1 2]) 1e-12))
    (is (approx? 0.5 (em/sdr-precision default-pi-model [0 1 2]) 1e-12))
    (is (approx? 1.5 (em/sdr-precision default-pi-model [0]) 1e-12)))
  (let [bnode (reduce (fn [n o] (belief/update-node n o))
                      (belief/make-channel-node
                       {:channel-id :bin :type :binary :K 2
                        :prior {:alpha 1.0 :beta 1.0}
                        :support-bins [{:outcome 0} {:outcome 1}]})
                      [1 1 0])
        cnode (reduce (fn [n o] (belief/update-node n o))
                      (belief/make-channel-node
                       {:channel-id :cat :type :categorical :K 3
                        :prior [1.0 1.0 1.0]
                        :support-bins [{:outcome 0} {:outcome 1}
                                       {:outcome 2}]})
                      [0 2 2])
        binned (reduce (fn [n o] (belief/update-node n o))
                       (belief/make-channel-node
                        {:channel-id :binned :type :binned :K 2
                         :prior [1.0 1.0]
                         :bin-edges [0.0 1.0 2.0]
                         :support-bins [{:outcome 0} {:outcome 1}]})
                       [0 1 1])
        channels {:bin bnode :cat cnode :binned binned}
        observations {:bin 1 :cat 2 :binned 1}
        weights {:bin 2.0 :cat 1.0 :binned 0.5}
        expected (+ (* 2.0 (Math/log (double (get (belief/predictive-probs bnode) 1))))
                    (* 1.0 (Math/log (double (get (belief/predictive-probs cnode) 2))))
                    (* 0.5 (Math/log (double (get (belief/predictive-probs binned) 1)))))
        ch-pot (em/channel-potential channels observations weights)
        model (em/make-model {:width 8 :alpha0 1.0 :beta0 2.0
                              :pi-emit 1.6 :kbar 4.0})]
    (is (approx? (Math/log (double (get (belief/predictive-probs bnode) 1)))
                 (em/channel-log-prob bnode 1) 1e-12))
    (is (approx? expected ch-pot 1e-12))
    (is (approx? (+ (* (em/sdr-precision model [0 1 2 3])
                       (em/log-likelihood model :s [0 1 2 3]))
                    ch-pot)
                 (em/local-potential model :s [0 1 2 3]
                                     {:channels channels
                                      :observations observations
                                      :weights weights})
                 1e-12))
    (is (thrown? Exception (em/channel-log-prob bnode 2)))))

(deftest cumulative-responsibility-preserves-evidence-and-caps
  (let [model (em/make-model {:width 8 :alpha0 1.0 :beta0 2.0 :forget 1.0
                              :support-threshold 1e-6 :count-prune 1e-8})
        u1 (em/update model [0 1 4] {:s 1.0 :zero 0.0 :tiny 1e-9})
        s1 (em/state-node u1 :s)]
    (is (= 1.0 (double (:n s1))))
    (is (= {0 1.0 1 1.0 4 1.0} (:counts s1)))
    (is (not (contains? (:states u1) :zero)))
    (is (not (contains? (:states u1) :tiny)))
    (let [u2 (em/update u1 [1 2] {:s 0.25})
          s2 (em/state-node u2 :s)]
      (is (approx? 1.25 (:n s2) 1e-12))
      (is (= {0 1.0 1 1.25 2 0.25 4 1.0} (:counts s2)))
      (is (approx? (em/baseline-Z u2 (:n s2) (:counts s2)) (:Z s2) 1e-12))
      (is (= u2 (em/update u2 [2] {:s 0.0}))
          "zero responsibility leaves the complete model untouched"))
    (testing "constant high and low responsibilities have different ESS"
      (let [train (fn [q]
                    (reduce (fn [m _] (em/update m [0] {:s q}))
                            model (range 10)))]
        (is (approx? 10.0 (get-in (train 1.0) [:states :s :n]) 1e-12))
        (is (approx? 1.0 (get-in (train 0.1) [:states :s :n]) 1e-12))))
    (testing "two full visits produce two effective observations"
      (let [m2 (reduce (fn [m _] (em/update m [0] {:s 1.0}))
                       model (range 2))]
        (is (approx? 2.0 (get-in m2 [:states :s :n]) 1e-12))))
    (testing "unvisited rooms retain identical evidence"
      (let [seeded (em/make-model
                    {:width 8 :states {:b {:n 2.0 :counts {7 2.0}}}})
            after (reduce (fn [m _] (em/update m [0] {:a 1.0}))
                          seeded (range 200))]
        (is (= (get-in seeded [:states :b])
               (get-in after [:states :b])))))
    (testing "only states above their ESS cap rescale"
      (let [capped (em/make-model {:width 8 :max-effective-count 2.0})
            final (reduce (fn [m _] (em/update m [0] {:s 1.0}))
                          capped (range 3))
            node (em/state-node final :s)]
        (is (approx? 2.0 (:n node) 1e-12))
        (is (approx? 2.0 (get-in node [:counts 0]) 1e-12))
        (is (approx? (em/baseline-Z final (:n node) (:counts node))
                     (:Z node) 1e-12))))
    (is (thrown? Exception (em/update model [8] {:s 1.0})))
    (is (thrown? Exception (em/update model [0] {:s -0.1})))))

(deftest a-visit-discounts-what-was-counted-before-it
  ;; With forget 1/2 a visit of responsibility q keeps 1 - q (1 - 1/2) of what
  ;; was there and adds q to n and to each bit that is on.
  ;;   q = 1    bits 1 2   keeps 1/2   n = 0 / 2 + 1 = 1
  ;;                                   c1 = c2 = 1
  ;;   q = 1    bits 2 3   keeps 1/2   n = 1 / 2 + 1 = 1.5
  ;;                                   c1 = 0.5, c2 = 0.5 + 1 = 1.5, c3 = 1
  ;;   q = 1/2  bit 1      keeps 3/4   n = 0.75 * 1.5 + 0.5 = 1.625
  ;;                                   c1 = 0.75 * 0.5 + 0.5 = 0.875
  ;;                                   c2 = 0.75 * 1.5 = 1.125, c3 = 0.75
  (let [made (em/make-model {:width 8 :forget 0.5})
        visits [[[1 2] 1.0] [[2 3] 1.0] [[1] 0.5]]
        nodes (map #(dissoc (em/state-node % :s) :Z)
                   (rest (reductions (fn [m [bits q]] (em/update m bits {:s q}))
                                     made visits)))]
    (is (= [{:n 1.0 :counts {1 1.0 2 1.0}}
            {:n 1.5 :counts {1 0.5 2 1.5 3 1.0}}
            {:n 1.625 :counts {1 0.875 2 1.125 3 0.75}}]
           nodes)))
  (testing "full visits count up to 1 / (1 - forget), or to the cap below that"
    (let [n-after (fn [opts visits]
                    (:n (em/state-node
                         (nth (iterate #(em/update % [0] {:s 1.0})
                                       (em/make-model (merge {:width 8 :forget 0.9} opts)))
                              visits)
                         :s)))]
      (is (approx? 2.71 (n-after {} 3) 1e-12) "1 + 0.9 + 0.81")
      (is (approx? 10.0 (n-after {} 400) 1e-9))
      (is (approx? 4.0 (n-after {:max-effective-count 4.0} 400) 1e-12))))
  (testing "how a state looks now outweighs how it looked before"
    (let [look (fn [m bits times]
                 (nth (iterate #(em/update % bits {:s 1.0}) m) times))
          rates (fn [forget]
                  (let [m (-> (em/make-model {:width 8 :forget forget})
                              (look [0] 20) (look [1] 10))]
                    (map #(em/bit-rate m (em/state-node m :s) %) [0 1])))]
      (is (apply > (rates 1.0)))
      (is (apply < (rates 0.9))))))

(deftest a-state-that-is-not-visited-keeps-what-was-learned-of-it
  ;; a posterior leaves a little for every state, at every tick
  (let [learned (nth (iterate #(em/update % [5 6] {:there 1.0})
                              (em/make-model {:width 8 :forget 0.98}))
                     15)
        away (nth (iterate #(em/update % [0 1] {:here 0.999 :there 0.001}) learned)
                  200)
        known (fn [m] (- (em/log-likelihood m :there [5 6])
                         (em/novelty-log-likelihood m [5 6])))]
    (is (approx? (/ (- 1.0 (Math/pow 0.98 15)) 0.02)
                 (get-in learned [:states :there :n]) 1e-9))
    (is (approx? (get-in learned [:states :there :counts 5])
                 (get-in away [:states :there :counts 5]) 0.1))
    (is (approx? (known learned) (known away) 0.1))))

(defn- left-of-each-visit
  "What still counts of visits with responsibilities `qs`: each its own, times
  the part 1 - q (1 - forget) that every later one leaves."
  [qs forget]
  (map-indexed (fn [i q]
                 (reduce * q (map #(- 1.0 (* % (- 1.0 forget)))
                                  (drop (inc i) qs))))
               qs))

(deftest every-way-to-the-counts-agrees-with-what-is-left-of-each-visit
  (let [r (rng/make-rng 20)
        states [:a :b :c]
        visits (vec (repeatedly
                     60 (fn [] [(rng/sample-indices r 12 4)
                                (zipmap states (repeatedly 3 #(rng/next-double! r)))])))
        options {:width 12 :forget 0.8}
        play (fn play
               ([model visits] (play model visits nil))
               ([model visits opts]
                (reduce (fn [m [bits qs]] (em/update m bits qs opts)) model visits)))
        whole (play (em/make-model options) visits)]
    (doseq [state states
            :let [node (em/state-node whole state)
                  left (left-of-each-visit (map #(get (second %) state) visits) 0.8)
                  counts (apply merge-with +
                                (map (fn [w [bits _]] (zipmap bits (repeat w)))
                                     left visits))
                  bits [0 3 7]
                  likelihood (em/log-likelihood whole state bits)]]
      (is (approx? (reduce + left) (:n node) 1e-9))
      (is (= (set (keys counts)) (set (keys (:counts node)))))
      (is (every? (fn [[j c]] (approx? c (get-in node [:counts j]) 1e-9)) counts)
          (pr-str counts (:counts node)))
      (is (approx? (dense-log-likelihood whole state bits) likelihood 1e-9))
      (is (approx? likelihood
                   (reduce + (vals (em/block-log-likelihoods
                                    whole state [{:id :l :offset 0 :width 5}
                                                 {:id :r :offset 5 :width 7}]
                                    bits)))
                   1e-9)))
    (testing "forget as an option of the call"
      (doseq [k [:forget :rho]]
        (is (= (:states whole)
               (:states (play (em/make-model (assoc options :forget 1.0)) visits
                              {k 0.8})))
            (str k))))
    (testing "one state after the other"
      (is (= (:states whole)
             (:states (play (em/make-model options)
                            (for [[bits qs] visits [state q] qs] [bits {state q}]))))))
    (testing "saved and restored on the way"
      (let [saved (em/snapshot (play (em/make-model options) (take 30 visits)))]
        (is (= whole (play (em/restore (edn/read-string (pr-str saved)))
                           (drop 30 visits))))))
    (is (thrown? Exception (em/update whole [0] {:a 1.0} {:forget 1.5})))
    (is (thrown? Exception (em/update whole [0] {:a 1.0} {:forget -0.1})))))

(deftest edn-snapshot-roundtrip-and-validation
  (let [model (em/make-model {:width 6 :alpha0 1.0 :beta0 2.0})
        updated (-> model
                    (em/update [0 3] {:s 1.0})
                    (em/update [3 5] {:s 0.5 :t 0.5}))
        snap (em/snapshot updated)
        restored (em/restore (edn/read-string (pr-str snap)))]
    (is (= snap (em/snapshot restored)))
    (is (= updated restored))
    (is (= updated (edn/read-string (pr-str updated))))
    (is (= (em/log-likelihood updated :s [0 3]) (em/log-likelihood restored :s [0 3])))
    (is (thrown? Exception (em/restore (assoc snap :format-version 99))))
    (is (thrown? Exception (em/make-model {:width 0})))
    (is (thrown? Exception (em/make-model {:width 4 :alpha0 0.0})))
    (is (thrown? Exception (em/make-model {:width 4 :forget 1.5})))))


(deftest sparse-block-likelihood-covers-missing-and-false-bits
  (let [model (em/make-model
               {:width 8 :alpha0 1.0 :beta0 1.0
                :states {:s {:n 4.0 :counts {1 3.0}}}})
        blocks [{:id :a :offset 0 :width 4}
                {:id :b :offset 4 :width 4}]
        p (/ 2.0 3.0)
        pbg (/ 1.0 6.0)
        missing-ll (+ (* 3 (Math/log (- 1.0 pbg))) (Math/log (- 1.0 p)))
        present-ll (+ (* 3 (Math/log (- 1.0 pbg))) (Math/log p))
        false-ll (+ (* 2 (Math/log (- 1.0 pbg)))
                    (Math/log pbg)
                    (Math/log (- 1.0 p)))
        missing (em/block-log-likelihoods model :s blocks [])
        present (em/block-log-likelihoods model :s blocks [1])
        false-bit (em/block-log-likelihoods model :s blocks [2])]
    (is (approx? missing-ll (get missing :a) 1e-12)
        "all expected bits absent contributes their negative log likelihood")
    (is (approx? (* 4 (Math/log (- 1.0 pbg))) (get missing :b) 1e-12)
        "an untouched block contributes its background likelihood")
    (is (approx? present-ll (get present :a) 1e-12))
    (is (approx? false-ll (get false-bit :a) 1e-12)
        "a false activation contributes its Bernoulli likelihood")
    (testing "block computation does not recompute full-width baselines"
      (with-redefs [em/baseline-Z
                    (fn [& _]
                      (throw (ex-info "full-width baseline recomputed" {})))]
        (is (map? (em/block-log-likelihoods model :s blocks [1]))))))
)

(deftest merge-states-relabels-retired-node-when-survivor-is-missing
  (let [model (em/make-model
               {:width 4 :states {1 {:n 3.0 :counts {1 2.0}}}})
        merged (em/merge-states model 0 1)]
    (is (= 3.0 (get-in merged [:states 0 :n])))
    (is (= {1 2.0} (get-in merged [:states 0 :counts])))
    (is (not (contains? (:states merged) 1)))))

(deftest sparse-block-likelihood-matches-dense-likelihood
  (let [model (em/make-model
               {:width 8 :alpha0 1.0 :beta0 1.0
                :states {:s {:n 4.0 :counts {1 3.0}}}})
        blocks [{:id :a :offset 0 :width 4}
                {:id :b :offset 4 :width 4}]
        check (fn [observed]
                (let [parts (em/block-log-likelihoods
                             model :s blocks observed)]
                  (is (approx? (em/log-likelihood model :s observed)
                               (reduce + 0.0 (vals parts)) 1.0e-12))))]
    (check [])
    (check [1])
    (check [1 2])
    (check [2 7])))
