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

(defn- without-native-train [f]
  (let [native-calls (atom 0)
        native-tripwire (fn [operation]
                          (fn [& _]
                            (swap! native-calls inc)
                            (throw (ex-info (str "GPU train invoked native " operation)
                                            {:native-operation operation}))))
        public-gpu-tripwire (fn [operation]
                              (fn [& _]
                                (throw (ex-info (str "GPU train composed public " operation)
                                                {:public-gpu-operation operation}))))]
    (with-redefs-fn
      {#'holon.memory.gla/forward-flat-buffer (native-tripwire :forward)
       #'holon.memory.gla/backward-into! (native-tripwire :backward)
       #'holon.memory.gla/adam-step! (native-tripwire :adam)
       (requiring-resolve 'holon.memory.gla.gpu/forward-flat-buffer)
       (public-gpu-tripwire :forward)
       (requiring-resolve 'holon.memory.gla.gpu/backward-into!)
       (public-gpu-tripwire :backward)}
      (fn []
        (let [result (f)]
          {:result result :native-calls @native-calls})))))

(defn- assert-model-close [label actual expected]
  (is (= (:step expected) (:step actual)))
  (doseq [k (keys (:params expected))]
    (let [^doubles expected-array (get-in expected [:params k])
          ^doubles actual-array (get-in actual [:params k])]
      (is (= double-array-class (class actual-array)))
      (is (= (alength expected-array) (alength actual-array)))
      (dotimes [i (alength expected-array)]
        (test-utils/assert-close (str label ".params." (name k) "[" i "]")
                                 (aget actual-array i) (aget expected-array i)
                                 1e-4 5e-3))
      (doseq [state [:m :v]]
        (let [^doubles expected-opt (get-in expected [:opt k state])
              ^doubles actual-opt (get-in actual [:opt k state])]
          (is (= double-array-class (class actual-opt)))
          (is (= (alength expected-opt) (alength actual-opt)))
          (dotimes [i (alength expected-opt)]
            (test-utils/assert-close (str label ".opt." (name k) "." (name state) "[" i "]")
                                     (aget actual-opt i) (aget expected-opt i)
                                     1e-4 5e-3)))))))

(defn- assert-train-result-close [label actual expected]
  (test-utils/assert-close (str label ".loss") (:loss actual) (:loss expected)
                           1e-4 5e-3)
  (test-utils/assert-close (str label ".accuracy") (:accuracy actual) (:accuracy expected)
                           1e-4 5e-3)
  (assert-model-close label (:model actual) (:model expected)))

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

(deftest gpu-train-step-matches-native-after-one-and-twenty-steps
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)
          opts {:lr 0.03 :weight-decay 0.01}]
      (loop [step 1 native native-model gpu gpu-model]
        (let [expected (gla/train-step! native tokens opts)
              {:keys [result native-calls]}
              (without-native-train #(gla/train-step! gpu tokens opts))]
          (is (zero? native-calls))
          (when (contains? #{1 20} step)
            (assert-train-result-close (str "step-" step) result expected))
          (when (< step 20)
            (recur (inc step) (:model expected) (:model result))))))))

(deftest gpu-adam-honors-decay-key-mask
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)
          no-decay-model (gla/init-model (assoc model-spec :backend :gpu))
          opts {:lr 0.03 :weight-decay 0.01}
          expected (gla/train-step! native-model tokens opts)
          {:keys [result native-calls]}
          (without-native-train #(gla/train-step! gpu-model tokens opts))
          {no-decay-result :result no-decay-native-calls :native-calls}
          (without-native-train
            #(gla/train-step! no-decay-model tokens (assoc opts :weight-decay 0.0)))]
      (is (zero? native-calls))
      (is (zero? no-decay-native-calls))
      (assert-train-result-close "decay-mask" result expected)
      (doseq [k [:conv-b :bg :bz :br :rms-g :bo]]
        (let [^doubles actual (get-in result [:model :params k])
              ^doubles no-decay (get-in no-decay-result [:model :params k])]
          (dotimes [i (alength actual)]
            (test-utils/assert-close (str "non-decayed " k "[" i "]")
                                     (aget actual i) (aget no-decay i) 0.0 0.0))))
      (let [^doubles decayed (get-in result [:model :params :E])
            ^doubles no-decay (get-in no-decay-result [:model :params :E])]
        (is (some #(> (Math/abs (double %)) 1e-7)
                  (map - (seq decayed) (seq no-decay)))
            "weight matrices must receive decoupled weight decay")))))

(deftest gpu-train-errors-do-not-trigger-native-retry
  (when (test-utils/require-gpu!)
    (let [[_ gpu-model] (test-utils/native-gpu-models model-spec)
          kernel-var (requiring-resolve 'holon.memory.gla.gpu.kernels/bias-grad!)
          original-kernel @kernel-var
          injections (atom 0)
          {:keys [result native-calls]}
          (without-native-train
            (fn []
              (with-redefs-fn
                {kernel-var (fn [& args]
                              (apply original-kernel args)
                              (swap! injections inc)
                              (throw (ex-info "injected GPU kernel failure"
                                              {:injected :after-gpu-write})))}
                (fn []
                  (try
                    (gla/train-step! gpu-model tokens {:lr 0.03 :weight-decay 0.01})
                    (catch Throwable error error))))))]
      (is (= "injected GPU kernel failure" (ex-message result)))
      (is (= :after-gpu-write (:injected (ex-data result))))
      (is (= 1 @injections))
      (is (zero? native-calls)))))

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

(defn- trained-architecture-models [spec]
  (let [[native gpu] (test-utils/native-gpu-models spec)
        trained (reduce (fn [m _]
                          (reduce (fn [m s]
                                    (:model (gla/train-step! m s {:lr 0.05})))
                                  m training-sequences))
                        native (range 20))]
    [trained (assoc gpu
                    :params (into {} (for [[k a] (:params trained)]
                                       [k (double-array a)]))
                    :opt (into {} (for [[k states] (:opt trained)]
                                    [k {:m (double-array (:m states))
                                        :v (double-array (:v states))}]))
                    :step (:step trained))]))

(defn- assert-forward-close [label actual expected]
  (test-utils/assert-close (str label ".loss") (:loss actual) (:loss expected)
                           1e-4 1e-3)
  (is (= (:n-pred expected) (:n-pred actual)))
  (dotimes [i (alength ^doubles (:final-state expected))]
    (test-utils/assert-close (str label ".final-state[" i "]")
                             (aget ^doubles (:final-state actual) i)
                             (aget ^doubles (:final-state expected) i)
                             1e-4 1e-3))
  (is (= (count (:cache expected)) (count (:cache actual))))
  (doseq [[t expected-step] (map-indexed vector (:cache expected))
          :let [actual-step (nth (:cache actual) t)]]
    (is (= (set (keys expected-step)) (set (keys actual-step))))
    (test-utils/assert-close (str label ".cache[" t "].rms")
                             (:rms actual-step) (:rms expected-step) 1e-4 1e-3)
    (doseq [k cache-array-keys]
      (let [^doubles expected-array (get expected-step k)
            ^doubles actual-array (get actual-step k)]
        (is (= double-array-class (class actual-array)))
        (is (= (alength expected-array) (alength actual-array)))
        (dotimes [i (alength expected-array)]
          (test-utils/assert-close (str label ".cache[" t "]." k "[" i "]")
                                   (aget actual-array i) (aget expected-array i)
                                   1e-4 1e-3))))))

(deftest gpu-ffn-qk-and-branch-norm-architecture-matrix
  (when (test-utils/require-gpu!)
    (doseq [qk [:none :relu :sigmoid]
            branch-norm [false true]
            :let [label (str "qk=" (name qk) ", branch-norm=" branch-norm)
                  spec (assoc model-spec
                              :d-ff 4
                              :swa-window 0
                              :qk-activation qk
                              :branch-norm branch-norm)
                  added-param-keys (cond-> [:Wup :bup :Wgate :bgate :Wdown :bdown]
                                     branch-norm (conj :norm-gla-g))]]
      (testing label
        (let [[native-model gpu-model] (trained-architecture-models spec)
              expected (gla/forward native-model tokens)
              actual (without-native-forward #(gla/forward gpu-model tokens))
              expected-grads (gla/backward native-model expected)
              actual-grads (without-native-backward
                             #(gla/backward gpu-model actual))]
          (testing "forward and backward match native"
            (assert-forward-close label actual expected)
            (is (= (set (keys expected-grads)) (set (keys actual-grads))))
            (doseq [k (sort (keys expected-grads))
                    :let [^doubles expected-array (get expected-grads k)
                          ^doubles actual-array (get actual-grads k)]]
              (is (= double-array-class (class actual-array)))
              (is (= (alength expected-array) (alength actual-array)))
              (dotimes [i (alength expected-array)]
                (test-utils/assert-close (str label ".grad." (name k) "[" i "]")
                                         (aget actual-array i) (aget expected-array i)
                                         1e-4 5e-3))))
          (testing "every FFN and branch-norm parameter has a non-trivial gradient"
            (doseq [k added-param-keys
                    :let [^doubles native-gradient (get expected-grads k)
                          ^doubles gpu-gradient (get actual-grads k)]]
              (is (> (reduce max 0.0 (map #(Math/abs (double %)) (seq native-gradient)))
                     1e-3)
                  (str label " native gradient " k))
              (is (> (reduce max 0.0 (map #(Math/abs (double %)) (seq gpu-gradient)))
                     1e-3)
                  (str label " GPU gradient " k))))
          (testing "direct CPU edits are observed by the next GPU forward"
            (doseq [k added-param-keys]
              (let [^doubles native-param (get-in native-model [:params k])
                    ^doubles gpu-param (get-in gpu-model [:params k])
                    native-original (aget native-param 0)
                    gpu-original (aget gpu-param 0)]
                (try
                  (aset native-param 0 (+ native-original 0.25))
                  (aset gpu-param 0 (+ gpu-original 0.25))
                  (let [edited-native (gla/forward native-model tokens)
                        edited-gpu (without-native-forward
                                     #(gla/forward gpu-model tokens))]
                    (is (> (Math/abs (- (:loss edited-native) (:loss expected))) 1e-7)
                        (str label " native edit " k " changed loss"))
                    (is (> (Math/abs (- (:loss edited-gpu) (:loss actual))) 1e-7)
                        (str label " GPU edit " k " changed loss"))
                    (assert-forward-close (str label ".edit." (name k))
                                          edited-gpu edited-native))
                  (finally
                    (aset native-param 0 native-original)
                    (aset gpu-param 0 gpu-original))))))
          (testing "full GPU train step matches native without native retry"
            (let [opts {:lr 0.03 :weight-decay 0.01}
                  expected-train (gla/train-step! native-model tokens opts)
                  {:keys [result native-calls]}
                  (without-native-train #(gla/train-step! gpu-model tokens opts))]
              (is (zero? native-calls))
              (assert-train-result-close label result expected-train))))))))
