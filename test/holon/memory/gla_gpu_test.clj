(ns holon.memory.gla-gpu-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.memory.gla :as gla]
            [holon.memory.gla-gpu-test-utils :as test-utils]))

(def ^:private model-spec
  {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :conv-kernel 4 :seed 3})

(def ^:private tokens [1 2 0 4])

(def ^:private cache-array-keys
  [:emb :e :q :k :v :z :g :zg :sil :S :rgate
   :o-pre :o-gated :o :logits :probs])

(def ^:private double-array-class (Class/forName "[D"))
(def ^:private long-array-class (Class/forName "[J"))

(defn- without-native-forward [f]
  (with-redefs-fn
    {#'holon.memory.gla/forward-flat-buffer
     (fn [& _]
       (throw (ex-info "unresolved GPU forward fell back to native" {})))}
    f))

(deftest base-forward-matches-native
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)
          expected (gla/forward native-model tokens)
          actual (without-native-forward #(gla/forward gpu-model tokens))
          gpu-buffer? (requiring-resolve 'jolt.gpu/buffer?)]
      (testing "GPU dispatch and public array ownership"
        (is (= :gpu (:backend gpu-model)))
        (is (= double-array-class (class (:final-state actual))))
        (is (= double-array-class (class (:holon.memory.gla/buffers (meta actual)))))
        (is (= long-array-class (class (:holon.memory.gla/tokens (meta actual)))))
        (is (= long-array-class (class (:holon.memory.gla/targets (meta actual)))))
        (is (not-any? gpu-buffer?
                      (tree-seq coll? seq (meta actual)))))
      (testing "loss and prediction count"
        (test-utils/assert-close "loss" (:loss actual) (:loss expected) 1e-4 1e-4)
        (is (= (:n-pred expected) (:n-pred actual))))
      (testing "final recurrent state"
        (dotimes [i (alength ^doubles (:final-state expected))]
          (test-utils/assert-close (str "final-state[" i "]")
                                   (aget ^doubles (:final-state actual) i)
                                   (aget ^doubles (:final-state expected) i)
                                   1e-4 1e-4)))
      (testing "every cache activation"
        (is (= (count (:cache expected)) (count (:cache actual))))
        (doseq [[t expected-step] (map-indexed vector (:cache expected))
                :let [actual-step (nth (:cache actual) t)]]
          (is (= (set (keys expected-step)) (set (keys actual-step))))
          (is (= (:token expected-step) (:token actual-step)))
          (is (= (:target expected-step) (:target actual-step)))
          (test-utils/assert-close (str "cache[" t "].rms")
                                   (:rms actual-step) (:rms expected-step)
                                   1e-4 1e-4)
          (doseq [k cache-array-keys]
            (let [expected-array (get expected-step k)
                  actual-array (get actual-step k)]
              (is (= double-array-class (class actual-array))
                  (str "cache[" t "]." k " must be a double array"))
              (is (= (alength ^doubles expected-array)
                     (alength ^doubles actual-array)))
              (dotimes [i (alength ^doubles expected-array)]
                (test-utils/assert-close (str "cache[" t "]." k "[" i "]")
                                         (aget ^doubles actual-array i)
                                         (aget ^doubles expected-array i)
                                         1e-4 1e-4)))))))))

(deftest public-forward-consumers-preserve-result-shapes
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)
          sequences [tokens [2 4 1]]
          expected-probs (gla/next-probs native-model tokens)
          expected-eval (gla/evaluate native-model sequences)
          expected-score (gla/score-stream native-model tokens)
          {:keys [probs evaluation score]}
          (without-native-forward
            (fn []
              {:probs (gla/next-probs gpu-model tokens)
               :evaluation (gla/evaluate gpu-model sequences)
               :score (gla/score-stream gpu-model tokens)}))]
      (is (= double-array-class (class probs)))
      (is (= (alength ^doubles expected-probs) (alength ^doubles probs)))
      (dotimes [i (alength ^doubles expected-probs)]
        (test-utils/assert-close (str "next-probs[" i "]")
                                 (aget ^doubles probs i)
                                 (aget ^doubles expected-probs i)
                                 1e-4 1e-4))
      (doseq [[label actual expected] [[:evaluate-loss (:loss evaluation) (:loss expected-eval)]
                                       [:evaluate-accuracy (:accuracy evaluation) (:accuracy expected-eval)]
                                       [:score-loss (:loss score) (:loss expected-score)]
                                       [:score-accuracy (:accuracy score) (:accuracy expected-score)]]]
        (test-utils/assert-close (name label) actual expected 1e-4 1e-4))
      (is (= #{:n :loss :correct :accuracy :bpb} (set (keys score)))))))

(def ^:private training-sequences
  [[0 1 2 3 4 0 1 2 3 4]
   [1 3 0 2 4 1 3 0 2 4]
   [4 2 1 0 3 4 2 1 0 3]])

(defn- trained-models []
  (let [[native gpu] (test-utils/native-gpu-models model-spec)
        trained (reduce (fn [m _]
                          (reduce (fn [m s]
                                    (:model (gla/train-step! m s {:lr 0.05})))
                                  m training-sequences))
                        native (range 20))]
    [trained (assoc gpu :params (:params trained))]))

(defn- without-native-backward [f]
  (with-redefs-fn
    {#'holon.memory.gla/backward-into!
     (fn [& _]
       (throw (ex-info "unresolved GPU backward fell back to native" {})))}
    f))

(defn- mean-loss [model tokens]
  (let [fwd (gla/forward model tokens)]
    (/ (double (:loss fwd)) (double (max 1 (long (:n-pred fwd)))))))

(defn- central-difference [model tokens ^doubles p ^long i ^double eps]
  (let [orig (aget p i)
        lp (try
             (aset p i (+ orig eps))
             (mean-loss model tokens)
             (finally (aset p i orig)))
        lm (try
             (aset p i (- orig eps))
             (mean-loss model tokens)
             (finally (aset p i orig)))]
    (/ (- lp lm) (* 2.0 eps))))

(deftest gpu-base-gradients-match-native
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (trained-models)
          native-fwd (gla/forward native-model tokens)
          gpu-fwd (gla/forward gpu-model tokens)
          expected (gla/backward native-model native-fwd)
          [actual actual-again]
          (without-native-backward
            (fn []
              (let [g (gla/backward gpu-model gpu-fwd)]
                [g (gla/backward gpu-model gpu-fwd)])))]
      (is (= (set (keys expected)) (set (keys actual))))
      (doseq [k (sort (keys expected))
              :let [^doubles expected-array (get expected k)
                    ^doubles actual-array (get actual k)]]
        (testing (str "fresh public double-array gradient " k)
          (is (= double-array-class (class actual-array)))
          (is (not (identical? actual-array (get actual-again k)))))
        (is (= (alength expected-array) (alength actual-array)))
        (dotimes [i (alength expected-array)]
          (test-utils/assert-close (str (name k) "[" i "]")
                                   (aget actual-array i)
                                   (aget expected-array i)
                                   1e-4 5e-3))))))

(deftest gpu-base-gradients-match-finite-differences
  (when (test-utils/require-gpu!)
    (let [[_ gpu-model] (trained-models)
          fwd (gla/forward gpu-model tokens)
          grads (without-native-backward #(gla/backward gpu-model fwd))
          eps 1e-2
          mismatches
          (vec
           (for [k (sort (keys (:params gpu-model)))
                 :let [^doubles p (get (:params gpu-model) k)
                       ^doubles g (get grads k)]
                 i (range (alength p))
                 :let [numeric (central-difference gpu-model tokens p i eps)
                       analytic (aget g i)
                       tolerance (+ 1e-4 (* 5e-3 (Math/abs analytic)))]
                 :when (> (Math/abs (- numeric analytic)) tolerance)]
             [k i analytic numeric tolerance]))]
      (is (empty? mismatches)
          (str "GPU finite-difference mismatches (first 5): "
               (pr-str (take 5 mismatches))))
      (doseq [k (sort (keys grads))
              :let [^doubles g (get grads k)
                    max-gradient (loop [i 0 m 0.0]
                                   (if (< i (alength g))
                                     (recur (inc i)
                                            (max m (Math/abs (aget g i))))
                                     m))]]
        (is (> max-gradient 1e-3)
            (str "GPU gradient array " k " is effectively zero: " max-gradient))))))

(deftest gpu-backward-closes-owning-buffers
  (when (test-utils/require-gpu!)
    (let [buffer-var (requiring-resolve 'jolt.gpu/buffer)
          release-var (resolve 'jolt.gpu/release!)
          gpu-buffer @buffer-var
          original-release @release-var
          gpu-reshape (requiring-resolve 'jolt.gpu/reshape)
          closes (atom 0)
          count-close (fn [& args]
                        (when (nth args 2) (swap! closes inc))
                        (apply original-release args))]
      (testing "closing a reshaped view does not close its owning buffer"
        (with-redefs-fn {release-var count-close}
          (fn []
            (let [owner (gpu-buffer :float 2)
                  view (gpu-reshape owner 1 2)]
              (.close ^java.io.Closeable view)
              (is (zero? @closes))
              (.close ^java.io.Closeable owner)
              (is (= 1 @closes))))))
      (testing "backward closes every owning allocation"
        (let [[_ gpu-model] (trained-models)
              fwd (gla/forward gpu-model tokens)
              allocations (atom 0)]
          (reset! closes 0)
          (with-redefs-fn {buffer-var (fn [& args]
                                        (swap! allocations inc)
                                        (apply gpu-buffer args))
                           release-var count-close}
            #(without-native-backward
              (fn []
                (gla/backward gpu-model fwd)
                (is (pos? @allocations))
                (is (= @allocations @closes)
                    "every owning GPU buffer must be closed directly; reshaped views are non-owning")))))))))
