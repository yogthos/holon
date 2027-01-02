(ns holon.memory.gla-gpu-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.memory.gla :as gla]
            [holon.memory.gla-gpu-test-utils :as test-utils]))

(def ^:private model-spec
  {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :conv-kernel 4 :seed 3})

(def ^:private tokens [1 2 0 4])

(def ^:private cache-array-keys
  [:emb :e :q :k :v :z :g :zg :sil :S :rgate
   :o-pre :o-gated :o :logits :probs])

(def ^:private swa-cache-array-keys [:q-swa :k-swa :v-swa])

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
    (doseq [k (into cache-array-keys
                    (when (:q-swa expected-step) swa-cache-array-keys))]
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


(defn- attention-masses [model fwd]
  (let [W (long (:swa-window model))
        dswa (long (:d-swa model))
        ns (long (or (:swa-sinks model) 0))
        inv (/ 1.0 (Math/sqrt (double dswa)))
        ^doubles b-lag (get-in model [:params :b_lag])
        ^doubles sink-k (get-in model [:params :swa-sink-k])
        cache (:cache fwd)]
    (mapv
      (fn [t]
        (let [nwin (min W (inc t))
              ^doubles qa (:q-swa (nth cache t))
              raw (double-array (+ nwin ns))]
          (dotimes [lag nwin]
            (let [^doubles ks (:k-swa (nth cache (- t lag)))
                  dot (loop [j 0 acc 0.0]
                        (if (< j dswa)
                          (recur (inc j) (+ acc (* (aget qa j) (aget ks j))))
                          acc))]
              (aset raw lag (+ (* inv dot) (aget b-lag lag)))))
          (dotimes [s ns]
            (let [off (* s dswa)
                  dot (loop [j 0 acc 0.0]
                        (if (< j dswa)
                          (recur (inc j)
                                 (+ acc (* (aget qa j) (aget sink-k (+ off j)))))
                          acc))]
              (aset raw (+ nwin s) (* inv dot))))
          (let [mx (reduce max (seq raw))
                exps (mapv #(Math/exp (- (double %) mx)) raw)
                total (reduce + 0.0 exps)
                probs (mapv #(/ (double %) total) exps)
                window (reduce + 0.0 (take nwin probs))
                sink (reduce + 0.0 (drop nwin probs))]
            {:window window :sink sink :total (+ window sink)})))
      (range (count cache)))))

(defn- assert-attention-masses-close [label ns native-model native-fwd gpu-model gpu-fwd]
  (let [expected (attention-masses native-model native-fwd)
        actual (attention-masses gpu-model gpu-fwd)]
    (is (= (count expected) (count actual)))
    (doseq [[t expected-mass] (map-indexed vector expected)
            :let [actual-mass (nth actual t)]]
      (if (zero? ns)
        (is (= 0.0 (:sink actual-mass)) (str label " step " t " has no sink slots"))
        (is (pos? (:sink actual-mass)) (str label " step " t " sink mass must be positive")))
      (test-utils/assert-close (str label ".mass[" t "].sink")
                               (:sink actual-mass) (:sink expected-mass) 2e-5 1e-4)
      (test-utils/assert-close (str label ".mass[" t "].window")
                               (:window actual-mass) (:window expected-mass) 2e-5 1e-4)
      (test-utils/assert-close (str label ".mass[" t "].total")
                               (:total actual-mass) 1.0 2e-5 0.0))))

(deftest gpu-swa-sink-architecture-matrix
  (when (test-utils/require-gpu!)
    (doseq [ns [0 1 4]
            [dff branch-norm] [[0 false] [4 false] [0 true] [4 true]]
            qk [:none :relu :sigmoid]
            :let [label (str "ns=" ns ", dff=" dff ", branch-norm=" branch-norm
                             ", qk=" (name qk))
                  spec (assoc model-spec
                              :d-ff dff :branch-norm branch-norm :qk-activation qk
                              :swa-window 4 :d-swa 3 :swa-sinks ns)
                  added-param-keys (cond-> [:Wqa :Wka :Wva :b_lag]
                                     branch-norm (conj :norm-swa-g)
                                     (pos? ns) (into [:swa-sink-k :swa-sink-v]))]]
      (testing label
        (let [[native-model gpu-model] (trained-architecture-models spec)]
          (doseq [sequence [tokens [1 2]]]
            (let [sequence-label (str label ", T=" (count sequence))
                  expected (gla/forward native-model sequence)
                  actual (without-native-forward #(gla/forward gpu-model sequence))
                  expected-grads (gla/backward native-model expected)
                  actual-grads (without-native-backward
                                #(gla/backward gpu-model actual))]
              (testing "all activations and gradients match native"
                (assert-forward-close sequence-label actual expected)
                (assert-attention-masses-close sequence-label ns
                                               native-model expected gpu-model actual)
                (is (= (set (keys expected-grads)) (set (keys actual-grads))))
                (doseq [k (sort (keys expected-grads))
                        :let [^doubles expected-array (get expected-grads k)
                              ^doubles actual-array (get actual-grads k)]]
                  (is (= double-array-class (class actual-array)))
                  (is (= (alength expected-array) (alength actual-array)))
                  (dotimes [i (alength expected-array)]
                    (test-utils/assert-close
                      (str sequence-label ".grad." (name k) "[" i "]")
                      (aget actual-array i) (aget expected-array i) 1e-4 5e-3))))
              (when (= sequence tokens)
                (testing "every SWA and sink parameter has a non-trivial gradient"
                  (doseq [k added-param-keys
                          :let [^doubles native-gradient (get expected-grads k)
                                ^doubles gpu-gradient (get actual-grads k)]]
                    (is (> (reduce max 0.0 (map #(Math/abs (double %)) (seq native-gradient)))
                           1e-6)
                        (str label " native gradient " k))
                    (is (> (reduce max 0.0 (map #(Math/abs (double %)) (seq gpu-gradient)))
                           1e-6)
                        (str label " GPU gradient " k)))))))
          (testing "Adam state and three full train steps match native"
            (loop [step 1 native native-model gpu gpu-model]
              (let [expected (gla/train-step! native tokens {:lr 0.03 :weight-decay 0.01})
                    {:keys [result native-calls]}
                    (without-native-train
                      #(gla/train-step! gpu tokens {:lr 0.03 :weight-decay 0.01}))]
                (is (zero? native-calls))
                (assert-train-result-close (str label ", train step " step) result expected)
                (when (< step 3)
                  (recur (inc step) (:model expected) (:model result)))))))))))

(deftest gpu-swa-sink-gradients-match-finite-differences
  (when (test-utils/require-gpu!)
    (let [[_ gpu-model] (trained-architecture-models
                         (assoc model-spec
                                :d-ff 4 :branch-norm true :qk-activation :sigmoid
                                :swa-window 4 :d-swa 3 :swa-sinks 4))
          fwd (gla/forward gpu-model tokens)
          grads (without-native-backward #(gla/backward gpu-model fwd))
          eps 5e-3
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
          (str "SWA GPU finite-difference mismatches (first 5): "
               (pr-str (take 5 mismatches)))))))


(def ^:private float-array-class (Class/forName "[F"))

(defn- cpu-value [x]
  (cond
    (instance? double-array-class x) (vec ^doubles x)
    (instance? long-array-class x) (vec ^longs x)
    (instance? float-array-class x) (vec ^floats x)
    (map? x) (into {} (map (fn [[k v]] [k (cpu-value v)]) x))
    (sequential? x) (mapv cpu-value x)
    :else x))

(defn- assert-double-arrays-close [label actual expected abs rel]
  (is (= double-array-class (class actual)) label)
  (is (= (alength ^doubles expected) (alength ^doubles actual)) label)
  (dotimes [i (alength ^doubles expected)]
    (test-utils/assert-close (str label "[" i "]")
                             (aget ^doubles actual i)
                             (aget ^doubles expected i)
                             abs rel)))

(defn- assert-forward-maps-close [label actual expected]
  (is (= #{:cache :loss :n-pred :final-state} (set (keys actual))) label)
  (is (= (:n-pred expected) (:n-pred actual)) label)
  (test-utils/assert-close (str label ".loss") (:loss actual) (:loss expected)
                           1e-4 1e-4)
  (assert-double-arrays-close (str label ".final-state")
                              (:final-state actual) (:final-state expected)
                              1e-4 1e-4)
  (is (= (count (:cache expected)) (count (:cache actual))) label)
  (doseq [[t expected-step] (map-indexed vector (:cache expected))
          :let [actual-step (nth (:cache actual) t)]]
    (is (= (set (keys expected-step)) (set (keys actual-step)))
        (str label ".cache[" t "]"))
    (doseq [[k expected-value] expected-step]
      (let [actual-value (get actual-step k)]
        (if (instance? double-array-class expected-value)
          (assert-double-arrays-close (str label ".cache[" t "]." (name k))
                                      actual-value expected-value 1e-4 1e-4)
          (if (= :rms k)
            (test-utils/assert-close (str label ".cache[" t "].rms")
                                     actual-value expected-value 1e-4 1e-4)
            (is (= expected-value actual-value))))))))

(defn- assert-gradient-maps-close [label actual expected]
  (is (= (set (keys expected)) (set (keys actual))) label)
  (doseq [[k expected-array] expected]
    (assert-double-arrays-close (str label "." (name k))
                                (get actual k) expected-array 1e-4 5e-3)))

(defn- error-summary [f]
  (try
    (f)
    nil
    (catch Exception e
      {:message (ex-message e) :data (ex-data e)})))

(deftest phase1-observes-direct-cpu-array-edits
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)
          baseline (cpu-value (gla/forward gpu-model tokens))]
      (doseq [model [native-model gpu-model]]
        (let [^doubles Wo (get-in model [:params :Wo])
              ^doubles bo (get-in model [:params :bo])]
          (aset Wo 0 (+ (aget Wo 0) 0.375))
          (aset bo 0 (+ (aget bo 0) 0.25)))
        (doseq [[_ states] (:opt model)]
          (doseq [state [:m :v]
                  :let [^doubles a (get states state)]]
            (when (pos? (alength a))
              (aset a 0 (if (= state :m) 0.03125 0.0625))))))
      (let [expected-forward (gla/forward native-model tokens)
            actual-forward (without-native-forward #(gla/forward gpu-model tokens))
            expected-backward (gla/backward native-model expected-forward)
            actual-backward (without-native-backward
                              #(gla/backward gpu-model actual-forward))
            expected-probs (gla/next-probs native-model tokens)
            actual-probs (gla/next-probs gpu-model tokens)
            expected-evaluation (gla/evaluate native-model [tokens [2 4 1]])
            actual-evaluation (gla/evaluate gpu-model [tokens [2 4 1]])
            expected-score (gla/score-stream native-model tokens)
            actual-score (gla/score-stream gpu-model tokens)
            expected-train (gla/train-step! native-model tokens
                                            {:lr 0.03 :weight-decay 0.01})
            {actual-train :result native-calls :native-calls}
            (without-native-train
              #(gla/train-step! gpu-model tokens {:lr 0.03 :weight-decay 0.01}))
            gpu-buffer? (requiring-resolve 'jolt.gpu/buffer?)]
        (is (not= baseline (cpu-value actual-forward))
            "direct Wo/bo edits must change the next GPU forward result")
        (assert-forward-maps-close "edited-forward" actual-forward expected-forward)
        (assert-gradient-maps-close "edited-backward" actual-backward expected-backward)
        (assert-double-arrays-close "edited-next-probs" actual-probs expected-probs
                                    1e-4 1e-4)
        (is (= #{:loss :accuracy} (set (keys actual-evaluation))))
        (doseq [k [:loss :accuracy]]
          (test-utils/assert-close (str "edited-evaluate." (name k))
                                   (get actual-evaluation k) (get expected-evaluation k)
                                   1e-4 1e-4))
        (is (= #{:n :loss :correct :accuracy :bpb} (set (keys actual-score))))
        (doseq [k [:n :correct]]
          (is (= (get expected-score k) (get actual-score k))))
        (doseq [k [:loss :accuracy :bpb]]
          (test-utils/assert-close (str "edited-score." (name k))
                                   (get actual-score k) (get expected-score k)
                                   1e-4 1e-4))
        (is (= #{:model :loss :accuracy} (set (keys actual-train))))
        (is (zero? native-calls))
        (assert-train-result-close "directly-edited-optimizer" actual-train expected-train)
        (is (not-any? gpu-buffer? (tree-seq coll? seq (meta actual-forward)))
            "forward metadata must contain only CPU-owned values")))))

(deftest evaluate-uploads-parameters-once-per-call
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)
          buffer-var (requiring-resolve 'jolt.gpu/buffer)
          gpu-buffer @buffer-var
          uploads (atom 0)
          expected (gla/evaluate native-model [tokens [2 4 1]])
          actual (with-redefs-fn
                   {buffer-var (fn [& args]
                                 (when (and (instance? float-array-class (second args))
                                            (= (gla/param-count gpu-model)
                                               (alength ^floats (second args))))
                                   (swap! uploads inc))
                                 (apply gpu-buffer args))}
                   #(without-native-forward
                      (fn [] (gla/evaluate gpu-model [tokens [2 4 1]]))))]
      (is (= 1 @uploads) "evaluate must upload packed parameters once for its whole collection")
      (doseq [k [:loss :accuracy]]
        (test-utils/assert-close (str "single-upload-evaluate." (name k))
                                 (get actual k) (get expected k) 1e-4 1e-4)))))

(deftest gpu-empty-single-token-and-zero-width-optional-branches
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model]
          (test-utils/native-gpu-models
            (assoc model-spec :d-ff 0 :swa-window 0))]
      (doseq [xs [[] [2]]]
        (let [expected-forward (gla/forward native-model xs)
              actual-forward (gla/forward gpu-model xs)
              expected-backward (gla/backward native-model expected-forward)
              actual-backward (gla/backward gpu-model actual-forward)
              expected-train (gla/train-step! native-model xs)
              actual-train (gla/train-step! gpu-model xs)]
          (assert-forward-maps-close (str "degenerate-" (count xs))
                                     actual-forward expected-forward)
          (assert-gradient-maps-close (str "degenerate-backward-" (count xs))
                                      actual-backward expected-backward)
          (assert-train-result-close (str "degenerate-train-" (count xs))
                                     actual-train expected-train)
          (is (= (select-keys (gla/score-stream native-model xs) [:n :correct])
                 (select-keys (gla/score-stream gpu-model xs) [:n :correct]))
              "prediction counts must match exactly")
          (assert-double-arrays-close (str "degenerate-next-probs-" (count xs))
                                      (gla/next-probs gpu-model xs)
                                      (gla/next-probs native-model xs)
                                      1e-4 1e-4)))
      (is (= {:loss 0.0 :accuracy 0.0} (gla/evaluate gpu-model [])))
      (let [expected (gla/evaluate native-model [[] [2] tokens])
            actual (gla/evaluate gpu-model [[] [2] tokens])]
        (doseq [k [:loss :accuracy]]
          (test-utils/assert-close (str "mixed-empty-evaluate." (name k))
                                   (get actual k) (get expected k) 1e-4 1e-4))))))

(deftest gpu-validation-errors-match-native
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)
          operations [(fn [m xs] (gla/forward m xs))
                      (fn [m xs] (gla/train-step! m xs))
                      (fn [m xs] (gla/evaluate m [xs]))
                      (fn [m xs] (gla/next-probs m xs))
                      (fn [m xs] (gla/score-stream m xs))]]
      (doseq [bad [[5 1] [-1 1] [1 5]]
              operation operations]
        (let [native-error (error-summary #(operation native-model bad))
              gpu-error (error-summary #(operation gpu-model bad))]
          (is (some? native-error) (str "native validation did not reject " bad))
          (is (= native-error gpu-error)
              (str "validation mismatch for " bad))))
      (doseq [[k invalid] [[:token 9] [:target 9]]]
        (let [invalidate (fn [fwd]
                           (update fwd :cache
                                   (fn [cache]
                                     (assoc cache 0 (assoc (first cache) k invalid)))))
              native-error (error-summary
                             #(gla/backward native-model
                                            (invalidate (into {} (gla/forward native-model tokens)))))
              gpu-error (error-summary
                          #(gla/backward gpu-model
                                         (invalidate (into {} (gla/forward gpu-model tokens)))))]
          (is (some? native-error) (str "native backward did not reject invalid " k))
          (is (= native-error gpu-error)
              (str "backward " k " validation mismatch")))))))

(deftest gpu-copied-forward-maps-reconstruct-cpu-buffers
  (when (test-utils/require-gpu!)
    (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)
          native-forward (into {} (gla/forward native-model tokens))
          gpu-forward (into {} (gla/forward gpu-model tokens))]
      (is (nil? (meta gpu-forward)))
      (assert-gradient-maps-close "copied-forward"
                                  (without-native-backward
                                    #(gla/backward gpu-model gpu-forward))
                                  (gla/backward native-model native-forward)))))

(deftest gpu-non-finite-propagation-is-characterized
  (when (test-utils/require-gpu!)
    (doseq [[param value] [[:bo Double/NaN]
                           [:bo Double/POSITIVE_INFINITY]
                           [:Wo Double/NEGATIVE_INFINITY]
                           [:Wo Double/NaN]]]
      (let [[native-model gpu-model] (test-utils/native-gpu-models model-spec)]
        (aset ^doubles (get-in native-model [:params param]) 0 (double value))
        (aset ^doubles (get-in gpu-model [:params param]) 0 (double value))
        (let [native-forward (gla/forward native-model tokens)
              gpu-forward (gla/forward gpu-model tokens)
              native-probs (:probs (last (:cache native-forward)))
              gpu-probs (:probs (last (:cache gpu-forward)))]
          (is (Double/isNaN (double (:loss native-forward))))
          (is (Double/isNaN (double (:loss gpu-forward))))
          (is (every? #(Double/isNaN (double %)) (seq native-probs)))
          (is (every? #(Double/isNaN (double %)) (seq gpu-probs)))
          (is (Double/isNaN
                (aget ^doubles (:rms-g (gla/backward native-model native-forward)) 0)))
          (is (Double/isNaN
                (aget ^doubles (:rms-g (gla/backward gpu-model gpu-forward)) 0))))))))

(deftest gpu-kernel-wrapper-rejects-read-write-alias
  (when (test-utils/require-gpu!)
    (let [gpu-buffer (requiring-resolve 'jolt.gpu/buffer)
          gpu-reshape (requiring-resolve 'jolt.gpu/reshape)
          residual-add! (requiring-resolve 'holon.memory.gla.gpu.kernels/residual-add!)]
      (with-open [owner (gpu-buffer :float (float-array [1.0 2.0]))]
        (let [x (gpu-reshape owner 1 2)
              residual (gpu-reshape owner 1 2)
              error (try
                      (residual-add! x residual)
                      nil
                      (catch IllegalArgumentException e e))]
          (is (and error (.contains (ex-message error) "cannot share memory"))
              (ex-message error)))))))

(deftest gpu-repeated-calls-are-deterministic-on-one-device
  (when (test-utils/require-gpu!)
    (let [[_ gpu-model] (test-utils/native-gpu-models model-spec)
          fwd (gla/forward gpu-model tokens)
          repeated (fn []
                     {:forward (gla/forward gpu-model tokens)
                      :backward (gla/backward gpu-model fwd)
                      :evaluate (gla/evaluate gpu-model [tokens [2 4 1]])
                      :next-probs (gla/next-probs gpu-model tokens)
                      :score-stream (gla/score-stream gpu-model tokens)})]
      (is (= (cpu-value (repeated)) (cpu-value (repeated))))
      (let [[_ other-gpu-model] (test-utils/native-gpu-models model-spec)
            first-result (gla/train-step! gpu-model tokens {:lr 0.03})
            second-result (gla/train-step! other-gpu-model tokens {:lr 0.03})]
        (is (= (cpu-value first-result) (cpu-value second-result))
            "identical initial models must train deterministically on one backend/device")))))


(deftest evaluate-does-not-download-activation-buffer
  (when (test-utils/require-gpu!)
    (let [[_ gpu-model] (test-utils/native-gpu-models model-spec)
          read-var (requiring-resolve 'jolt.gpu/read)
          original-read @read-var
          reads (atom [])
          expected (gla/evaluate (gla/init-model model-spec) [tokens [2 4 1]])
          actual (with-redefs-fn
                   {read-var (fn [buffer]
                               (let [values (original-read buffer)]
                                 (swap! reads conj (alength values))
                                 values))}
                   #(gla/evaluate gpu-model [tokens [2 4 1]]))]
      (doseq [k [:loss :accuracy]]
        (test-utils/assert-close (str "activation-read-evaluate." (name k))
                                 (get actual k) (get expected k) 1e-4 1e-4))
      (is (every? #{2 3 4 6 8} @reads)
          (str "evaluation must read only loss/statistics, not full activations: " @reads)))))

(deftest gpu-forward-and-backward-scratch-specs-are-disjoint
  (when (test-utils/require-gpu!)
    (let [forward-specs ((requiring-resolve 'holon.memory.gla.gpu/forward-scratch-specs)
                         4 2 4 2)
          backward-specs ((requiring-resolve 'holon.memory.gla.gpu/backward-scratch-specs)
                          5 4 3 2 4 4 2 3)
          forward-keys (set (map first forward-specs))
          backward-keys (set (map first backward-specs))]
      (is (empty? (set/intersection forward-keys backward-keys))
          "forward and backward scratch arenas must not collide on buffer keys"))))
