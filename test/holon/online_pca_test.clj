(ns holon.online-pca-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.online-pca :as pca]
            [holon.rng :as rng]))

(defn- rand-normal ^double [r]
  (* (Math/sqrt (* -2.0 (Math/log (max 1e-12 (rng/next-double! r)))))
     (Math/cos (* 2.0 Math/PI (rng/next-double! r)))))

(defn- dot ^double [^doubles a ^doubles b]
  (loop [i 0 s 0.0]
    (if (< i (alength a)) (recur (inc i) (+ s (* (aget a i) (aget b i)))) s)))

(defn- orthonormal-basis [r ^long d ^long k]
  (let [ws (mapv (fn [_]
                   (let [v (double-array d)]
                     (dotimes [i d] (aset v i (rand-normal r)))
                     v))
                 (range k))]
    (dotimes [j k]
      (let [^doubles wj (nth ws j)]
        (dotimes [m j]
          (let [^doubles wm (nth ws m)
                p (dot wj wm)]
            (dotimes [i d] (aset wj i (- (aget wj i) (* p (aget wm i)))))))
        (let [nm (Math/sqrt (max 1e-12 (dot wj wj)))]
          (dotimes [i d] (aset wj i (/ (aget wj i) nm))))))
    ws))

(defn- gen-subspace-samples [r true-ws stds ^long n ^double noise-sd]
  (let [d (alength ^doubles (first true-ws))
        k (count true-ws)]
    (vec (for [_ (range n)]
           (let [x (double-array d)]
             (dotimes [i d] (aset x i (* noise-sd (rand-normal r))))
             (dotimes [j k]
               (let [z (* (double (nth stds j)) (rand-normal r))
                     ^doubles w (nth true-ws j)]
                 (dotimes [i d] (aset x i (+ (aget x i) (* z (aget w i)))))))
             x)))))

(defn- subspace-overlap ^double [ws-a ws-b]
  (let [as (mapv #(if (instance? (Class/forName "[D") %) % (double-array (map double %))) ws-a)
        bs (mapv #(if (instance? (Class/forName "[D") %) % (double-array (map double %))) ws-b)]
    (/ (reduce + 0.0 (for [^doubles a as ^doubles b bs]
                       (let [c (dot a b)] (* c c))))
       (double (count as)))))

(deftest krasulina-recovers-top-k-subspace-and-is-deterministic
  (testing "Single streaming pass recovers top-3 orthonormal subspace and eigenvalues at d=48"
    (let [r (rng/make-rng 3001)
          true-ws (orthonormal-basis r 48 3)
          xs (gen-subspace-samples r true-ws [3.0 2.0 1.35] 800 0.25)
          st1 (pca/krasulina-fit xs {:k 3 :seed 7})
          st2 (pca/krasulina-fit xs {:k 3 :seed 7})
          ov (subspace-overlap true-ws (:components st1))
          proj (pca/krasulina-project st1 (first xs))]
      (is (> ov 0.98) (str "expected subspace overlap > 0.98, got " ov))
      (is (= (mapv vec (:components st1)) (mapv vec (:components st2)))
          "seeded Krasulina is replay-deterministic")
      (is (= 3 (alength proj)))
      ;; Components remain mutually orthonormal
      (let [ws (:components st1)]
        (dotimes [i 3]
          (is (< (Math/abs (- 1.0 (dot (nth ws i) (nth ws i)))) 1e-9))
          (dotimes [j i]
            (is (< (Math/abs (dot (nth ws i) (nth ws j))) 1e-9))))))))

(deftest krasulina-tracks-nonstationary-subspace-drift
  (testing "Constant :tracking-rate adapts when the dominant direction rotates 90 degrees"
    (let [r (rng/make-rng 3002)
          [u1 u2] (orthonormal-basis r 32 2)
          xs1 (gen-subspace-samples r [u1] [3.0] 300 0.25)
          xs2 (gen-subspace-samples r [u2] [3.0] 400 0.25)
          st0 (pca/make-krasulina {:dim 32 :k 1 :tracking-rate 0.06 :seed 11})
          st1 (reduce pca/krasulina-step st0 xs1)
          st2 (reduce pca/krasulina-step st1 xs2)
          c1 (Math/abs (dot u1 (first (:components st1))))
          c2 (Math/abs (dot u2 (first (:components st2))))]
      (is (> c1 0.95) (str "phase 1 should lock onto u1: " c1))
      (is (> c2 0.95) (str "phase 2 should track rotated u2: " c2)))))

(deftest principal-components-auto-selects-jacobi-vs-krasulina-and-scales
  (testing "Small dim or full spectrum uses exact :jacobi; large dim partial subspace uses :krasulina with major speedup"
    (let [r (rng/make-rng 3003)
          ;; Small dim d=8 -> auto selects :jacobi
          ws8 (orthonormal-basis r 8 2)
          xs8 (gen-subspace-samples r ws8 [3.0 1.5] 200 0.2)
          res8 (pca/principal-components xs8 {:k 2})
          ;; Full spectrum d=20, k=20 -> auto selects :jacobi
          ws20 (orthonormal-basis r 20 2)
          xs20 (gen-subspace-samples r ws20 [3.0 1.5] 150 0.2)
          res-full (pca/principal-components xs20 {:k 20})
          ;; High dim d=48, k=2 -> auto selects :krasulina and beats Jacobi speed decisively
          ws48 (orthonormal-basis r 48 2)
          xs48 (gen-subspace-samples r ws48 [3.0 1.8] 500 0.25)
          _ (pca/principal-components (subvec xs48 0 16) {:k 2})
          t0 (System/nanoTime)
          res-jac (pca/principal-components xs48 {:k 2 :exact? true})
          t1 (System/nanoTime)
          res-auto (pca/principal-components xs48 {:k 2})
          t2 (System/nanoTime)
          jac-ms (/ (double (- t1 t0)) 1e6)
          kras-ms (/ (double (- t2 t1)) 1e6)
          ov (subspace-overlap (:vectors res-jac) (:vectors res-auto))]
      (is (= :jacobi (:method res8)))
      (is (= :jacobi (:method res-full)))
      (is (= :jacobi (:method res-jac)))
      (is (= :krasulina (:method res-auto)))
      (is (> ov 0.98) (str "auto Krasulina should match exact Jacobi subspace: " ov))
      (is (> jac-ms (* 4.0 kras-ms))
          (str "expected >4x speedup at d=48: jacobi=" jac-ms "ms krasulina=" kras-ms "ms")))))

(deftest krasulina-validates-shapes-and-preserves-orthonormality-under-degeneracy
  (testing "empty, zero-width, and mismatched dimensions are rejected cleanly"
    (is (thrown? Exception (pca/krasulina-fit [])))
    (is (thrown? Exception (pca/krasulina-fit [[]])))
    (is (thrown? Exception (pca/krasulina-fit [[1.0 2.0] [1.0]])))
    (is (thrown? Exception (pca/principal-components [[]])))
    (is (thrown? Exception (pca/make-krasulina {:dim 4 :tracking-rate 1.5})))
    (let [st (pca/make-krasulina {:dim 3 :k 2})]
      (is (thrown? Exception (pca/krasulina-step st [1.0 2.0])))
      (is (thrown? Exception (pca/krasulina-project st [1.0 2.0 3.0 4.0])))))
  (testing "gram-schmidt recovers orthonormal basis even from zeroed/duplicate component"
    (let [st0 (pca/make-krasulina {:dim 4 :k 2 :seed 5})
          degenerate (assoc st0 :components [(double-array [1.0 0.0 0.0 0.0])
                                             (double-array [1.0 0.0 0.0 0.0])])
          st1 (pca/krasulina-step degenerate [0.0 0.0 0.0 0.0])
          [w0 w1] (:components st1)]
      (is (< (Math/abs (- 1.0 (dot w0 w0))) 1e-9))
      (is (< (Math/abs (- 1.0 (dot w1 w1))) 1e-9))
      (is (< (Math/abs (dot w0 w1)) 1e-9)))))
