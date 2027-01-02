(ns holon.agent.inference-fisher-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.inference :as inf]
            [holon.agent.inference-learning :as learn]
            [holon.rng :as rng]))

(defn- random-G [r parents children sharp]
  (vec (for [_ (range parents)]
         (let [raw (mapv (fn [_] (Math/exp (* sharp (- (rng/next-double! r) 0.5)))) (range children))
               tot (reduce + 0.0 raw)]
           (mapv #(/ % tot) raw)))))

(deftest chentsov-fisher-rao-invariance-and-contraction
  (testing "Fisher-Rao metric is invariant under sufficient congruent Markov embeddings and contracts under coarse kernels"
    (let [p [0.4 0.3 0.2 0.1]
          u [0.06 -0.04 -0.03 0.01]
          ;; Sufficient congruent embedding: split state 0 into two equal sub-states (5x4 col-stochastic)
          M [[0.5 0.0 0.0 0.0]
             [0.5 0.0 0.0 0.0]
             [0.0 1.0 0.0 0.0]
             [0.0 0.0 1.0 0.0]
             [0.0 0.0 0.0 1.0]]
          ;; Coarse lossy kernel: merge {0,1} and {2,3} (2x4 col-stochastic)
          K [[1.0 1.0 0.0 0.0]
             [0.0 0.0 1.0 1.0]]
          suff (inf/fisher-rao-contraction M p u)
          coarse (inf/fisher-rao-contraction K p u)]
      (is (< (Math/abs (- 1.0 (double (:ratio suff)))) 1e-12) "sufficient embedding preserves Fisher-Rao norm")
      (is (< (double (:after coarse)) (double (:before coarse))) "coarse projection strictly contracts")
      (is (<= 0.0 (double (:ratio coarse)) 1.0)))))

(defn- gd-update-precisions
  "Reference unpreconditioned gradient descent baseline (previous default)
  used solely in tests to verify Fisher-Rao natural-gradient superiority."
  [model psi max-sweeps]
  (let [step-size (double (:step-size model 0.5))
        lo (double (:min-pi model 0.05))
        hi (double (:max-pi model 20.0))
        bt-fac (double (:backtrack-factor model 0.5))
        max-bt (long (:max-backtracks model 8))
        tol (double (:grad-tol model 1e-6))
        r0 (inf/tree-bp model psi)
        f0 (inf/regularized-free-energy model r0)]
    (loop [m model r r0 f f0 sw 0]
      (let [g (inf/precision-gradient m r)
            gn (Math/sqrt (reduce + 0.0 (map #(* (double %) (double %)) g)))]
        (cond
          (<= gn tol) {:model m :converged? true :sweeps sw :initial-f f0 :final-f f}
          (>= sw (long max-sweeps)) {:model m :converged? false :sweeps sw :initial-f f0 :final-f f}
          :else
          (let [cand (loop [a step-size bt 0]
                       (let [pis (mapv #(Math/min hi (Math/max lo (- (double %1) (* a (double %2)))))
                                       (:precisions m) g)
                             m' (assoc m :precisions pis)
                             r' (inf/tree-bp m' psi)
                             f' (inf/regularized-free-energy m' r')]
                         (cond
                           (<= (double f') (double f)) {:ok? true :m m' :r r' :f f'}
                           (>= bt max-bt) {:ok? false}
                           :else (recur (* a bt-fac) (inc bt)))))]
            (if (:ok? cand)
              (recur (:m cand) (:r cand) (:f cand) (inc sw))
              {:model m :converged? false :sweeps (inc sw) :initial-f f0 :final-f f})))))))

(deftest fisher-rao-precision-update-monotone-and-faster-than-gd
  (testing "default Fisher-Rao update-precisions preserves monotone F_reg and beats unpreconditioned GD in convergence and 1-sweep F-drop"
    (let [sizes [6 4 3 2]
          runs (for [seed (range 1 16)
                     :let [r (rng/make-rng (+ 6000 seed))
                           Gs (mapv #(random-G r (nth sizes (inc %)) (nth sizes %) 4.5) (range 3))
                           psi (mapv (fn [k] (vec (for [_ (range k)] (* 3.0 (- (rng/next-double! r) 0.5))))) sizes)
                           m (inf/make-model {:sizes sizes :G Gs :precisions [1.0 1.0 1.0]
                                              :pi0 1.0 :lambda 0.1 :min-pi 0.05 :max-pi 12.0
                                              :step-size 0.5 :backtrack-factor 0.5 :max-backtracks 8
                                              :max-sweeps 40 :grad-tol 1e-6})
                           r-gd (gd-update-precisions m psi 40)
                           r-fr (inf/update-precisions m psi)
                           r-gd1 (gd-update-precisions m psi 1)
                           r-fr1 (inf/update-precisions m psi {:max-sweeps 1})]]
                 (do
                   ;; Check strict monotonicity on every run
                   (let [h (get-in r-fr [:telemetry :f-reg-history])]
                     (is (every? (fn [[a b]] (<= (double b) (+ (double a) 1e-12))) (partition 2 1 h))
                         "Fisher-Rao precision sweeps are monotone non-increasing in F_reg"))
                   {:gd-conv (:converged? r-gd)
                    :fr-conv (get-in r-fr [:telemetry :converged?])
                    :gd-sw (:sweeps r-gd)
                    :fr-sw (get-in r-fr [:telemetry :outer-sweeps])
                    :gd-f1 (- (double (:initial-f r-gd1)) (double (:final-f r-gd1)))
                    :fr-f1 (- (double (get-in r-fr1 [:telemetry :initial-f-reg]))
                              (double (get-in r-fr1 [:telemetry :final-f-reg])))}))
          n (double (count runs))
          gd-conv (/ (count (filter :gd-conv runs)) n)
          fr-conv (/ (count (filter :fr-conv runs)) n)
          gd-f1 (/ (reduce + 0.0 (map :gd-f1 runs)) n)
          fr-f1 (/ (reduce + 0.0 (map :fr-f1 runs)) n)]
      (is (> fr-conv (+ gd-conv 0.3))
          (str "Fisher-Rao should converge far more often than GD: FR=" fr-conv " GD=" gd-conv))
      (is (> fr-f1 (* 1.5 gd-f1))
          (str "1-sweep Fisher-Rao should drop F_reg >1.5x more than GD: FR=" fr-f1 " GD=" gd-f1)))))

(deftest inference-learning-fisher-rao-nonstationary-recovery
  (testing "Stage 3 nonstationary context switch recovers rapidly under default Fisher-Rao precision updates"
    (let [base-m (inf/make-model {:sizes [2 2] :G [[[0.5 0.5] [0.5 0.5]]] :precisions [1.0]
                                  :pi0 1.0 :lambda 0.2 :min-pi 0.05 :max-pi 5.0
                                  :step-size 0.2 :max-sweeps 1 :max-backtracks 4
                                  :coupling-forget 0.9 :coupling-prune 1.0e-12})
          psi-a [[2.0 0.0] [2.0 0.0]]
          psi-b [[0.0 2.0] [0.0 2.0]]
          l0 (learn/make-learner {:model base-m :coupling-forget 0.9
                                  :dwell-innovation 0.1 :precision-sweeps 1})
          la (reduce (fn [l _] (:learner (learn/observe-step l {:log-psi psi-a}))) l0 (range 120))
          frozen (:model la)
          gaps (loop [i 0 l la gs []]
                 (if (< i 80)
                   (let [out (learn/observe-step l {:log-psi psi-b})
                         ff (double (:free-energy (inf/tree-bp frozen psi-b)))
                         fa (double (:free-energy (:result out)))]
                     (recur (inc i) (:learner out) (conj gs (- ff fa))))
                   gs))
          rec (first (keep-indexed (fn [idx g] (when (> (double g) 0.08) (inc idx))) gaps))
          mean-gap (/ (reduce + 0.0 gaps) (double (count gaps)))]
      (is (<= (long rec) 2))
      (is (> (double mean-gap) 0.35)))))

(deftest fisher-rao-validation-and-centered-variance
  (testing "fisher-rao-inner rejects negative simplex weights and fisher-rao-contraction validates kernel shape"
    (is (thrown? Exception (inf/fisher-rao-inner [-0.1 1.1] [0.1 -0.1] [0.1 -0.1])))
    (is (thrown? Exception (inf/fisher-rao-contraction [] [0.5 0.5] [0.1 -0.1])))
    (is (thrown? Exception (inf/fisher-rao-contraction [[1.0 0.0 0.0]] [0.5 0.5] [0.1 -0.1])))
    (is (thrown? Exception (inf/fisher-rao-contraction [[1.0 0.0]] [0.5 0.5] [0.1])))))
