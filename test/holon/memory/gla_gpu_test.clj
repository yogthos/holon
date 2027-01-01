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
