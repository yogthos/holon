(ns holon.agent.inference-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.inference :as inf]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- lse [xs]
  (let [m (apply max xs)]
    (+ m (Math/log (reduce + 0.0 (map #(Math/exp (- (double %) m)) xs))))))

(defn- brute-tempered [model]
  (mapv (fn [lg pi]
          (let [{:keys [log-Gtilde]} (inf/temper-coupling lg pi)]
            log-Gtilde))
        (:log-G model) (:precisions model)))

(defn- assignments [sizes]
  (reduce (fn [acc k]
            (vec (for [prefix acc s (range k)] (conj prefix s))))
          [[]] sizes))

(defn- state-log-weight [psi tempered as]
  (+ (reduce + 0.0
             (map (fn [l c] (double (nth (nth psi l) c)))
                  (range (count as)) as))
     (reduce + 0.0
             (for [l (range (dec (count psi)))
                   :let [p (nth as (inc l))
                         c (nth as l)]]
               (double (get-in tempered [l p c]))))))

(defn- blank-marginals [sizes]
  (mapv #(vec (repeat % 0.0)) sizes))

(defn- blank-joints [sizes]
  (vec (for [l (range (dec (count sizes)))]
         (vec (repeat (nth sizes (inc l))
                      (vec (repeat (nth sizes l) 0.0)))))))

(defn- add-joint! [joints l p c q]
  (update-in joints [l p c] + q))

(defn- accumulate-assignment [state as q]
  (let [marginals (vec (map-indexed
                        (fn [l c]
                          (update (nth (:marginals state) l) (long c) + q))
                        as))
        joints (reduce (fn [js l]
                         (add-joint! js l (nth as (inc l)) (nth as l) q))
                       (:joints state) (range (dec (count as))))]
    (assoc state :marginals marginals :joints joints)))

(defn- brute-force [model psi]
  (let [sizes (:sizes model)
        tempered (brute-tempered model)
        as (assignments sizes)
        lw (mapv #(state-log-weight psi tempered %) as)
        logZ (lse lw)
        ws (mapv #(Math/exp (- (double %) logZ)) lw)
        state (reduce (fn [st [a q]] (accumulate-assignment st a q))
                      {:marginals (blank-marginals sizes)
                       :joints (blank-joints sizes)}
                      (map vector as ws))]
    (assoc state :log-Z logZ)))

(defn- approx-vec? [a b tol]
  (every? true? (map #(approx? %1 %2 tol) a b)))

(defn- approx-matrix? [a b tol]
  (every? true? (map (fn [ra rb] (approx-vec? ra rb tol)) a b)))

(deftest tempered-conditionals-normalize-with-explicit-logz
  (let [log-g [[(Math/log 0.8) (Math/log 0.2)]
               [(Math/log 0.1) (Math/log 0.9)]]
        {:keys [log-Gtilde log-Z]} (inf/temper-coupling log-g 1.5)]
    (is (= 2 (count log-Z)))
    (doseq [[p row] (map-indexed vector log-g)]
      (let [scaled (mapv #(* 1.5 (double %)) row)
            expected-z (lse scaled)]
        (is (approx? expected-z (nth log-Z p) 1e-12))
        (is (approx? 0.0 (lse (nth log-Gtilde p)) 1e-12)
            "normalized conditional row sums to one in log space")
        (is (approx-vec? (mapv #(- (double %) expected-z) scaled)
                         (nth log-Gtilde p) 1e-12))))
    (let [p1 (mapv #(Math/exp (double %)) (first log-Gtilde))
          {:keys [log-Gtilde log-Z]} (inf/temper-coupling log-g 1.0)
          p0 (mapv #(Math/exp (double %)) (first log-Gtilde))]
      (is (approx? 1.0 (reduce + 0.0 p1) 1e-12))
      (is (not (approx-vec? p0 p1 1e-6)))
      (is (< (apply max (first log-Gtilde)) (apply max log-Z) 1e-12)
          "logZ is explicit and finite"))
    (testing "deterministic zero-probability support entries stay -inf"
      (let [lg [[0.0 Double/NEGATIVE_INFINITY]
                [Double/NEGATIVE_INFINITY 0.0]]
            {:keys [log-Gtilde]} (inf/temper-coupling lg 1.0)]
        (is (= [0.0 Double/NEGATIVE_INFINITY] (first log-Gtilde)))
        (is (= [Double/NEGATIVE_INFINITY 0.0] (second log-Gtilde)))))))

(deftest tree-bp-matches-brute-force-enumeration
  (doseq [[label sizes G psi]
          [["2-level" [2 2]
            [[[0.8 0.2] [0.1 0.9]]]
            [[0.4 -0.3] [-0.2 0.5]]]
           ["3-level uneven" [2 3 2]
            [[[0.7 0.3] [0.2 0.8] [0.4 0.6]]
             [[0.6 0.3 0.1] [0.1 0.2 0.7]]]
            [[0.2 -0.4] [0.1 0.5 -0.2] [-0.3 0.4]]]]]
    (let [model (inf/make-model {:sizes sizes :G G})
          psis (mapv #(mapv double %) psi)
          got (inf/tree-bp model psis)
          brute (brute-force model psis)]
      (testing label
        (is (approx? (:log-Z brute) (:log-Z got) 1e-10))
        (is (approx? (- (:log-Z brute)) (:free-energy got) 1e-10))
        (doseq [l (range (count sizes))]
          (is (approx-vec? (nth (:marginals brute) l)
                           (nth (:marginals got) l) 1e-10)
              (str label " marginal level " l)))
        (doseq [l (range (dec (count sizes)))]
          (is (approx-matrix? (nth (:joints brute) l)
                              (nth (:joints got) l) 1e-10)
              (str label " pairwise joint " l)))
        (doseq [l (range (count sizes))]
          (is (approx? 1.0 (reduce + 0.0 (nth (:marginals got) l)) 1e-10))
          (when (pos? l)
            (doseq [[p q] (map-indexed vector (nth (:marginals got) l))]
              (is (approx? (double q)
                           (reduce + 0.0 (nth (nth (:joints got) (dec l)) p))
                           1e-10)
                  (str "parent marginal consistency at level " l " state " p)))))))))

(deftest precision-gradient-matches-finite-difference
  (let [model (inf/make-model
               {:sizes [2 3 2]
                :G [[[0.7 0.3] [0.2 0.8] [0.4 0.6]]
                    [[0.6 0.3 0.1] [0.1 0.2 0.7]]]
                :precisions [0.8 1.3]
                :pi0 1.0 :lambda 0.4})
        psi [[0.2 -0.4] [0.1 0.5 -0.2] [-0.3 0.4]]
        res (inf/tree-bp model psi)
        grad (inf/precision-gradient model res)
        h 1.0e-6]
    (doseq [l (range 2)]
      (let [m+ (inf/make-model (assoc (select-keys model
                                                   [:sizes :log-G :precisions
                                                    :pi0 :lambda :min-pi :max-pi])
                                      :precisions
                                      (assoc (:precisions model) l
                                             (+ (nth (:precisions model) l) h))))
            m- (inf/make-model (assoc (select-keys model
                                                   [:sizes :log-G :precisions
                                                    :pi0 :lambda :min-pi :max-pi])
                                      :precisions
                                      (assoc (:precisions model) l
                                             (- (nth (:precisions model) l) h))))
            f+ (inf/regularized-free-energy m+ (inf/tree-bp m+ psi))
            f- (inf/regularized-free-energy m- (inf/tree-bp m- psi))
            numeric (/ (- f+ f-) (* 2.0 h))]
        (is (approx? numeric (nth grad l) 1.0e-5)
            (str "gradient edge " l " analytic " (nth grad l)
                 " numeric " numeric))))))

(defn- update-run [G psi opts]
  (let [model (inf/make-model
               {:sizes [2 2]
                :G G
                :precisions [1.0]
                :pi0 1.0 :lambda 0.2
                :min-pi 0.05 :max-pi 20.0})
        out (inf/update-precisions model psi
                                   (merge {:step-size 0.5 :max-sweeps 40
                                           :grad-tol 1.0e-8} opts))
        hist (get-in out [:telemetry :f-reg-history])]
    (is (seq hist))
    (is (every? true? (map <= (map double (rest hist))
                           (map double hist)))
        "F_reg is non-increasing across outer precision sweeps")
    (is (<= (long (get-in out [:telemetry :outer-sweeps]))
            (long (get-in out [:model :max-sweeps]))))
    (is (contains? (get-in out [:telemetry]) :converged?))
    (is (contains? (get-in out [:telemetry]) :accepted-steps))
    (is (contains? (get-in out [:telemetry]) :backtracks))
    (is (every? true?
                (map #(and (== (double %) (double %))
                           (< (Math/abs (double %)) Double/POSITIVE_INFINITY))
                     (get-in out [:model :precisions]))))
    (is (every? true? (map #(<= 0.05 (double %) 20.0)
                           (get-in out [:model :precisions]))))
    out))

(deftest outer-precision-updates-monotone-bounded-and-directional
  (let [G [[[0.9 0.1] [0.1 0.9]]]
        match-psi [[0.5 -5.0] [0.5 -5.0]]
        conflict-psi [[0.5 -5.0] [-5.0 0.5]]
        match (update-run G match-psi {})
        conflict (update-run G conflict-psi {})]
    (is (< (double (get-in match [:telemetry :final-f-reg]))
           (double (get-in match [:telemetry :initial-f-reg])))
        "initial gradient step reduces F_reg for matching evidence")
    (is (< (double (get-in conflict [:telemetry :final-f-reg]))
           (double (get-in conflict [:telemetry :initial-f-reg])))
        "initial gradient step reduces F_reg for conflicting evidence")
    (is (> (double (first (get-in match [:model :precisions]))) 1.0)
        "pure matching evidence raises precision above Pi0=1")
    (is (< (double (first (get-in conflict [:model :precisions]))) 1.0)
        "pure conflicting evidence lowers precision below Pi0=1")
    (testing "bounds and sweep budget hold under extreme evidence"
      (let [out0 (update-run G match-psi {:max-sweeps 0})
            extreme (update-run G [[20.0 -20.0] [20.0 -20.0]]
                                 {:max-sweeps 200 :max-pi 5.0 :min-pi 0.1})]
        (is (= 0 (long (get-in out0 [:telemetry :outer-sweeps]))))
        (is (= [1.0] (get-in out0 [:model :precisions])))
        (is (<= 0.1 (double (first (get-in extreme [:model :precisions]))) 5.0))))
    (testing "1-level chain is exact and has no precision parameters"
      (let [m (inf/make-model {:sizes [3]})
            r (inf/tree-bp m [[0.0 0.0 0.0]])
            out (inf/update-precisions m [[0.0 0.0 0.0]])]
        (is (approx? (Math/log 3.0) (:log-Z r) 1e-12))
        (is (approx-vec? [0.3333333333333333 0.3333333333333333 0.3333333333333333]
                         (first (:marginals r)) 1e-12))
        (is (= [] (get-in out [:model :precisions])))
        (is (= 0 (long (get-in out [:telemetry :outer-sweeps]))))))))

(deftest coupling-counts-sparse-innovation-weighted-update
  (let [model (inf/make-model
               {:sizes [2 2]
                :G [[[0.8 0.2] [0.1 0.9]]]
                :coupling-counts [{[0 1] 0.5}]})
        res (inf/tree-bp model [[0.4 -0.3] [-0.2 0.5]])
        updated (inf/update-coupling-counts
                 model res {:forgetting 0.5 :innovation 2.0 :prune 0.1})
        counts (first (:coupling-counts updated))]
    (doseq [p (range 2) c (range 2)]
      (let [visit (* 2.0 (reduce + 0.0 (map double (get-in res [:joints 0 p]))))
            expected (+ (* (- 1.0 (* visit 0.5))
                           (double (get (first (:coupling-counts model))
                                        [p c] 0.0)))
                        (* 2.0 (double (get-in res [:joints 0 p c]))))]
        (if (> expected 0.1)
          (is (approx? expected (double (get counts [p c] 0.0)) 1e-12))
          (is (not (contains? counts [p c]))
              "pruned coupling counts stay sparse"))))
    (is (every? #(< 0.1 (double %)) (vals counts)))
    (is (= updated (inf/update-coupling-counts
                    model res {:forgetting 0.5 :innovation 2.0 :prune 0.1}))
        "coupling update is deterministic zero-RNG")
    (testing "per-edge innovation weights update multi-level counts"
      (let [m3 (inf/make-model
                {:sizes [2 2 2]
                 :G [[[0.7 0.3] [0.2 0.8]] [[0.6 0.4] [0.1 0.9]]]})
            r3 (inf/tree-bp m3 [[0.2 -0.4] [0.1 0.5] [-0.3 0.4]])
            u3 (inf/update-coupling-counts
                m3 r3 {:forgetting 0.0 :innovation-weights [2.0 0.5]
                       :prune 0.0})
            [c0 c1] (:coupling-counts u3)]
        (is (= 2 (count (:coupling-counts u3))))
        (doseq [p (range 2) c (range 2)]
          (is (approx? (* 2.0 (get-in r3 [:joints 0 p c]))
                       (get c0 [p c] 0.0) 1e-12))
          (is (approx? (* 0.5 (get-in r3 [:joints 1 p c]))
                       (get c1 [p c] 0.0) 1e-12)))))))

(deftest deterministic-edn-snapshot-roundtrip
  (let [model (inf/make-model
               {:sizes [2 3]
                :G [[[0.7 0.3] [0.2 0.8] [0.4 0.6]]]
                :precisions [1.2]
                :pi0 1.0 :lambda 0.5
                :coupling-counts [{[0 1] 0.5 [1 1] 0.25}]})
        psi [[0.2 -0.4] [-0.3 0.4 0.1]]
        res (inf/tree-bp model psi)
        learned (inf/update-coupling-counts model res
                                            {:forgetting 0.9 :innovation 1.5})
        snap (inf/snapshot learned)
        restored (inf/restore (edn/read-string (pr-str snap)))]
    (is (= (inf/snapshot restored) snap))
    (is (= learned restored))
    (is (= (inf/tree-bp learned psi) (inf/tree-bp restored psi)))
    (is (= (inf/tree-bp learned psi) (inf/tree-bp learned psi))
        "repeated inference is deterministic with no RNG state")
    (is (not (contains? learned :rng)))
    (is (thrown? Exception (inf/restore (assoc snap :format-version 99))))
    (is (thrown? Exception (inf/restore {:not-a-snapshot true})))
    (testing "invalid model dimensions and precision are rejected"
      (is (thrown? Exception (inf/make-model {:sizes [2 2]
                                              :G [[[1.0]]]})))
      (is (thrown? Exception (inf/make-model {:sizes [2 2]
                                              :G [[[0.5 0.5] [0.5 0.5]]]
                                              :precisions [0.0]})))
      (is (thrown? Exception (inf/tree-bp model [[0.0] [0.0]]))))))
