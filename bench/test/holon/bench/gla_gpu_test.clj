(ns holon.bench.gla-gpu-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.gla-gpu :as bench]
            [holon.memory.gla :as gla]))

(def ^:private test-workload
  {:name :test-t4
   :seed 3
   :tokens 4
   :model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :conv-kernel 3
           :d-ff 4 :swa-window 2 :seed 3}})

(defn- assert-close [label actual expected abs rel]
  (is (<= (Math/abs (- (double actual) (double expected)))
          (+ (double abs) (* (double rel) (Math/abs (double expected)))))
      (str label ": expected " expected ", got " actual)))

(defn- assert-train-models-close [actual expected]
  (assert-close "loss" (:loss actual) (:loss expected) 1e-4 1e-4)
  (assert-close "accuracy" (:accuracy actual) (:accuracy expected) 1e-4 1e-4)
  (is (= (get-in actual [:model :step]) (get-in expected [:model :step])))
  (doseq [k (keys (get-in expected [:model :params]))]
    (let [^doubles a (get-in actual [:model :params k])
          ^doubles e (get-in expected [:model :params k])]
      (is (= (alength a) (alength e)))
      (dotimes [i (alength e)]
        (assert-close (str "param " k "[" i "]") (aget a i) (aget e i) 1e-4 5e-3))
      (doseq [state [:m :v]]
        (let [^doubles a (get-in actual [:model :opt k state])
              ^doubles e (get-in expected [:model :opt k state])]
          (dotimes [i (alength e)]
            (assert-close (str (name state) " " k "[" i "]")
                          (aget a i) (aget e i) 1e-4 5e-3)))))))

(deftest deterministic-workloads-and-tokens
  (let [[t48 t256] bench/target-workloads]
    (testing "combined release target shapes"
      (is (= 48 (:tokens t48)))
      (is (= 256 (:tokens t256)))
      (doseq [workload [t48 t256]]
        (is (= {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :d-ff 32 :swa-window 32}
               (select-keys (:model workload)
                            [:vocab :d-in :d-k :d-v :d-ff :swa-window])))))
    (testing "token streams repeat exactly and stay in vocabulary range"
      (let [tokens (bench/tokens-for-workload t48)]
        (is (= [237 137 1 207 150 7 184 22 122 114 204 127]
               (vec (take 12 tokens))))
        (is (= 48 (count tokens)))
        (is (= tokens (bench/tokens-for-workload t48)))
        (is (every? #(<= 0 % 255) tokens)))
      (is (= 256 (count (bench/tokens-for-workload t256)))))))

(deftest native-comparison-schema-and-synchronization
  (let [native-train @#'gla/train-step!
        rows (with-redefs-fn
               {#'gla/train-step!
                (fn [model tokens opts]
                  (Thread/sleep 2)
                  (native-train model tokens opts))}
               #(bench/run-comparison
                  {:backend :native :workload test-workload
                   :operations [:train-step] :warmup 0 :runs 2 :interleave? true}))]
    (is (= 1 (count rows)))
    (let [{:keys [backend device min-us median-us cold-us speedup workload]}
          (first rows)]
      (is (= :native backend))
      (is (= :native (:backend device)))
      (is (string? (:name device)))
      (is (= :test-t4 (:name workload)))
      (is (= :train-step (:operation (first rows))))
      (is (integer? min-us))
      (is (integer? median-us))
      (is (number? cold-us))
      (is (>= min-us 1500) "timing must include the whole synchronized public call")
      (is (<= min-us median-us))
      (is (= 1.0 speedup))
      (is (string? (:runtime-revision (first rows))))
      (is (= [:public-call :native-computation :result-materialization]
             (:costs-included (first rows)))))))

(deftest speedup-is-native-time-divided-by-gpu-time
  (is (= 2.0 (bench/speedup 200.0 100.0)))
  (is (= 0.5 (bench/speedup 50.0 100.0)))
  (is (thrown? IllegalArgumentException (bench/speedup 100.0 0.0))))

(deftest native-gpu-pairing-and-device-info
  (when (= "1" (System/getenv "HOLON_GPU_TEST"))
    (let [rows (bench/run-comparison
                 {:backend :gpu-boundary :workload test-workload
                  :operations [:train-step] :warmup 0 :runs 2 :interleave? true})
          native (first (filter #(= :native (:backend %)) rows))
          gpu (first (filter #(= :gpu-boundary (:backend %)) rows))]
      (is (= [:native :gpu-boundary] (mapv :backend rows)))
      (is (= :native (:backend (:device native))))
      (is (= :gpu (:actual-backend (:device gpu))))
      (is (keyword? (:backend (:device gpu))))
      (is (string? (:name (:device gpu))))
      (is (= (bench/speedup (:median-us native) (:median-us gpu))
             (:median-speedup gpu)))
      (is (= (bench/speedup (:min-us native) (:min-us gpu))
             (:speedup gpu)))
      (let [profile (:cost-profile gpu)]
        (is (map? profile))
        (is (pos? (:dispatch-count profile)))
        (is (every? #(number? (get profile %))
                    [:pack-us :buffer-allocation-upload-us :forward-record-us
                     :backward-record-us :submit-wait-us :download-us
                     :cpu-materialization-us]))))))

(deftest ffn-bias-backward-covers-dv-greater-than-dff
  (when (= "1" (System/getenv "HOLON_GPU_TEST"))
    (let [spec {:vocab 5 :d-in 6 :d-k 3 :d-v 4 :conv-kernel 3
                :d-ff 2 :swa-window 2 :seed 3}
          native-model (gla/init-model (assoc spec :backend :native))
          gpu-model (gla/init-model (assoc spec :backend :gpu))
          expected (gla/train-step! native-model [1 2 0 4]
                                    {:lr 0.03 :weight-decay 0.01})
          actual (gla/train-step! gpu-model [1 2 0 4]
                                  {:lr 0.03 :weight-decay 0.01})]
      (is (= :gpu (:backend gpu-model))
          (str "GPU required, got " (:backend-info gpu-model)))
      (assert-train-models-close actual expected))))

(deftest gpu-batching-does-not-change-results
  (when (= "1" (System/getenv "HOLON_GPU_TEST"))
    (let [batch-var (requiring-resolve 'jolt.gpu/__batch)
          original-batch @batch-var
          run-items-var (requiring-resolve 'jolt.gpu/run-items!)
          original-run-items @run-items-var
          native-calls (atom 0)
          tripwire (fn [& args]
                     (swap! native-calls inc)
                     (throw (ex-info "unexpected native retry" {:args args})))
          run (fn [submission]
                (let [model (gla/init-model (assoc (:model test-workload) :backend :gpu))]
                  (is (= :gpu (:backend model))
                      (str "GPU required, got " (:backend-info model)))
                  (with-redefs-fn
                    {#'holon.memory.gla/forward-flat-buffer tripwire
                     #'holon.memory.gla/backward-into! tripwire
                     batch-var (fn [f]
                                 (case submission
                                   :batched (original-batch f)
                                   :immediate (f)
                                   :submission-error (original-batch f)))
                     run-items-var (fn [& args]
                                     (if (= :submission-error submission)
                                       (throw (ex-info "injected submission failure"
                                                       {:submission submission}))
                                       (apply original-run-items args)))}
                    #(try
                       (gla/train-step! model [1 2 0 4] {:lr 0.03 :weight-decay 0.01})
                       (catch Throwable error error)))))
          batched (run :batched)
          immediate (run :immediate)
          failure (run :submission-error)]
      (assert-train-models-close immediate batched)
      (is (= "injected submission failure" (ex-message failure)))
      (is (= :submission-error (:submission (ex-data failure))))
      (is (zero? @native-calls)
          "different GPU submission groupings and failures must not invoke native train helpers"))))

(deftest comparison-isolates-models-across-operations-and-validates-multi-steps
  (is (thrown? IllegalArgumentException
               (bench/run-comparison {:backend :native :workload test-workload
                                      :operations [:multi-step] :warmup 0 :runs 1
                                      :multi-steps 0})))
  (let [seen-params (atom [])
        orig @#'gla/train-step!]
    (with-redefs-fn
      {#'gla/train-step!
       (fn [model tokens opts]
         (swap! seen-params conj [(:step model) (aget ^doubles (get-in model [:params :E]) 0)])
         (orig model tokens opts))}
      #(bench/run-comparison {:backend :native :workload test-workload
                              :operations [:train-step :multi-step]
                              :warmup 0 :runs 1 :multi-steps 1}))
    (let [[[step0 e0] _ [step-multi0 e-multi0]] @seen-params]
      (is (= 0 step0))
      (is (= 0 step-multi0))
      (is (= e0 e-multi0)
          "multi-step must start from a fresh model, not arrays mutated by :train-step"))))
