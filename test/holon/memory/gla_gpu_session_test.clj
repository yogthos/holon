(ns holon.memory.gla-gpu-session-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.gla-gpu :as bench]
            [holon.memory.gla :as gla]
            [holon.memory.gla-gpu-test-utils :as test-utils]
            [holon.memory.gla.gpu.session :as session]))

(def ^:private model-spec
  {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :conv-kernel 3
   :d-ff 4 :swa-window 2 :seed 3})

(def ^:private tokens [1 2 0 4])
(def ^:private longer-tokens [2 4 1 0 3])
(def ^:private train-opts {:lr 0.03 :weight-decay 0.01})
(def ^:private double-array-class (Class/forName "[D"))

(defn- gpu-model []
  (let [model (gla/init-model (assoc model-spec :backend :gpu))]
    (is (= :gpu (:backend model))
        (str "GPU execution required, got fallback: " (pr-str (:backend-info model))))
    model))

(defn- without-native-train [f]
  (let [native-calls (atom 0)
        tripwire (fn [operation]
                   (fn [& _]
                     (swap! native-calls inc)
                     (throw (ex-info (str "resident GPU session invoked native " operation)
                                     {:native-operation operation}))))]
    (with-redefs-fn
      {#'holon.memory.gla/forward-flat-buffer (tripwire :forward)
       #'holon.memory.gla/backward-into! (tripwire :backward)
       #'holon.memory.gla/adam-step! (tripwire :adam)}
      (fn []
        (let [result (f)]
          {:result result :native-calls @native-calls})))))

(defn- assert-model-close [label actual expected]
  (is (= (:step expected) (:step actual)))
  (doseq [k (keys (:params expected))]
    (let [^doubles a (get-in actual [:params k])
          ^doubles e (get-in expected [:params k])]
      (is (= double-array-class (class a)))
      (is (= (alength e) (alength a)))
      (dotimes [i (alength e)]
        (test-utils/assert-close (str label ".params." (name k) "[" i "]")
                                 (aget a i) (aget e i) 1e-4 5e-3))
      (doseq [state [:m :v]]
        (let [^doubles a (get-in actual [:opt k state])
              ^doubles e (get-in expected [:opt k state])]
          (is (= double-array-class (class a)))
          (is (= (alength e) (alength a)))
          (dotimes [i (alength e)]
            (test-utils/assert-close
              (str label ".opt." (name k) "." (name state) "[" i "]")
              (aget a i) (aget e i) 1e-4 5e-3)))))))

(defn- assert-metrics-close [label actual expected]
  (test-utils/assert-close (str label ".loss") (:loss actual) (:loss expected)
                           1e-4 5e-3)
  (test-utils/assert-close (str label ".accuracy") (:accuracy actual) (:accuracy expected)
                           1e-4 5e-3))

(deftest resident-train-matches-boundary-gpu-without-per-step-sync
  (when (test-utils/require-gpu!)
    (let [boundary (gpu-model)
          resident (gpu-model)
          read-var (requiring-resolve 'jolt.gpu/read)
          original-read @read-var
          ptotal (gla/param-count resident)
          state-downloads (atom 0)]
      (with-open [s (session/open resident {:max-seq-len (count tokens)})]
        (loop [step 1 boundary boundary]
          (let [expected (gla/train-step! boundary tokens train-opts)
                {:keys [result native-calls]}
                (without-native-train
                  #(with-redefs-fn
                     {read-var (fn [buffer]
                                 (when (= ptotal (count buffer))
                                   (swap! state-downloads inc))
                                 (original-read buffer))}
                     #(session/train-step! s tokens train-opts)))]
            (is (identical? s (:session result)))
            (is (= #{:session :loss :accuracy} (set (keys result))))
            (is (zero? native-calls))
            (assert-metrics-close (str "resident-step-" step) result expected)
            (if (< step 3)
              (recur (inc step) (:model expected))
              (assert-model-close "resident-materialized-step-3"
                                  (session/materialize s) (:model expected))))))
      (is (zero? @state-downloads)
          "resident train may read only loss and accuracy buffers, never model/optimizer state"))))

(deftest resident-materialize-and-sync-in-are-explicit
  (when (test-utils/require-gpu!)
    (let [model (gpu-model)
          sequences [tokens [2 4 1]]
          initial (with-open [s (session/open model {:max-seq-len (count tokens)})]
                    (session/materialize s))]
      (with-open [s (session/open model {:max-seq-len (count tokens)})]
        (let [before (session/evaluate s sequences)
              ^doubles Wo (get-in model [:params :Wo])
              ^doubles bo (get-in model [:params :bo])]
          (aset Wo 0 (+ (aget Wo 0) 0.375))
          (aset bo 0 (+ (aget bo 0) 0.25))
          (doseq [[_ states] (:opt model)
                  state [:m :v]
                  :let [^doubles a (get states state)]]
            (when (pos? (alength a))
              (aset a 0 (if (= state :m) 0.03125 0.0625))))
          (is (= before (session/evaluate s sequences))
              "old CPU arrays are not authoritative inside a resident session")
          (is (identical? s (session/sync-in! s model)))
          (assert-metrics-close "after-sync-in" (session/evaluate s sequences)
                                (gla/evaluate model sequences))
          (let [snapshot (session/materialize s)]
            (assert-model-close "synced-model" snapshot model)
            (let [^doubles a (get-in snapshot [:params :Wo])
                  original (aget a 0)]
              (aset a 0 (+ original 10.0))
              (is (= original (aget ^doubles (get-in (session/materialize s) [:params :Wo]) 0))
                  "materialization returns an independent current CPU snapshot")))))
      (testing "initial materialization does not retain session-owned arrays"
        (is (= double-array-class (class (get-in initial [:params :Wo]))))))))

(deftest native-fallback-session-has-same-contract
  (let [model (assoc (gla/init-model (assoc model-spec :backend :native))
                     :requested-backend :gpu
                     :backend-info {:requested-backend :gpu :actual-backend :native
                                    :reason :test-fallback})
        sequences [tokens [2 4 1]]]
    (with-open [s (session/open model {:max-seq-len 1})]
      (is (= :native (:actual-backend (session/backend-info s))))
      (is (= :gpu (:requested-backend (session/backend-info s))))
      (is (= :test-fallback (:reason (session/backend-info s))))
      (let [before (session/evaluate s sequences)
            ^doubles Wo (get-in model [:params :Wo])]
        (aset Wo 0 (+ (aget Wo 0) 0.375))
        (is (= before (session/evaluate s sequences)))
        (session/sync-in! s model)
        (assert-metrics-close "native-after-sync" (session/evaluate s sequences)
                              (gla/evaluate model sequences)))
      (let [result (session/train-step! s tokens train-opts)
            snapshot (session/materialize s)]
        (is (identical? s (:session result)))
        (assert-model-close "native-resident-train" snapshot
                            (:model (gla/train-step! model tokens train-opts)))
        (is (= double-array-class (class (get-in snapshot [:params :Wo]))))
        (is (= double-array-class (class (get-in snapshot [:opt :Wo :m]))))))))

(defn- ownership-counts [f]
  (let [buffer-var (requiring-resolve 'jolt.gpu/buffer)
        release-var (resolve 'jolt.gpu/release!)
        gpu-buffer @buffer-var
        original-release @release-var
        allocations (atom 0)
        closes (atom 0)]
    (with-redefs-fn
      {buffer-var (fn [& args]
                    (swap! allocations inc)
                    (apply gpu-buffer args))
       release-var (fn [& args]
                     (when (nth args 2)
                       (swap! closes inc))
                     (apply original-release args))}
      (fn []
        (let [result (f)]
          (merge {:allocations @allocations :closes @closes}
                 (when (map? result) result)))))))

(deftest session-close-is-idempotent
  (when (test-utils/require-gpu!)
    (dotimes [_ 3]
      (let [{:keys [allocations closes]}
            (ownership-counts
              #(let [s (session/open (gpu-model) {:max-seq-len (count tokens)})]
                 (is (instance? java.io.Closeable s))
                 (session/train-step! s tokens train-opts)
                 (session/materialize s)
                 (is (nil? (session/close! s)))
                 (is (nil? (session/close! s)))
                 (.close ^java.io.Closeable s)))]
        (is (pos? allocations))
        (is (= allocations closes)
            "repeated open/train/materialize/close cycles release every owner exactly once")))))

(deftest session-with-open-closes-on-kernel-error
  (when (test-utils/require-gpu!)
    (let [run-items-var (requiring-resolve 'jolt.gpu/run-items!)
          {:keys [allocations closes result native-calls]}
          (ownership-counts
            #(without-native-train
               (fn []
                 (try
                   (with-open [s (session/open (gpu-model) {:max-seq-len (count tokens)})]
                     (with-redefs-fn
                       {run-items-var (fn [& _]
                                        (throw (ex-info "injected resident submission failure"
                                                        {:after-gpu-write true})))}
                       #(session/train-step! s tokens train-opts)))
                   (catch Throwable error error)))))]
      (is (= "injected resident submission failure" (ex-message result)))
      (is (true? (:after-gpu-write (ex-data result))))
      (is (zero? native-calls) "a resident execution error must not retry on native")
      (is (pos? allocations))
      (is (= allocations closes)
          "with-open closes all resident owners after a kernel error"))))

(deftest session-capacity-growth-preserves-state
  (when (test-utils/require-gpu!)
    (let [{:keys [allocations closes]}
          (ownership-counts
            #(let [boundary (gpu-model)
                   resident (gpu-model)]
               (with-open [s (session/open resident {:max-seq-len 1})]
                 (is (= 1 (:max-seq-len (session/backend-info s))))
                 (let [first-expected (gla/train-step! boundary tokens train-opts)
                       first-actual (session/train-step! s tokens train-opts)]
                   (assert-metrics-close "before-growth" first-actual first-expected)
                   (is (= (count tokens) (:max-seq-len (session/backend-info s))))
                   (let [second-expected (gla/train-step! (:model first-expected)
                                                          longer-tokens train-opts)
                         second-actual (session/train-step! s longer-tokens train-opts)]
                     (assert-metrics-close "after-growth" second-actual second-expected)
                     (is (= (count longer-tokens) (:max-seq-len (session/backend-info s))))
                     (assert-model-close "grown-resident-state" (session/materialize s)
                                         (:model second-expected)))))))]
      (is (= allocations closes)
          "growth closes replaced arenas and close releases the current arenas exactly once"))))

(deftest closed-session-rejects-work
  (when (test-utils/require-gpu!)
    (let [model (gpu-model)
          s (session/open model {:max-seq-len 1})]
      (session/close! s)
      (doseq [[label operation]
              [[:train #(session/train-step! s tokens train-opts)]
               [:evaluate #(session/evaluate s [tokens])]
               [:sync-in #(session/sync-in! s model)]
               [:materialize #(session/materialize s)]
               [:backend-info #(session/backend-info s)]]]
        (let [error (try (operation) nil (catch IllegalStateException e e))]
          (is (some? error) (str label " must reject a closed session"))
          (is (.contains (ex-message error) "closed")))))))


(deftest resident-benchmark-reports-synchronization-separately
  (when (test-utils/require-gpu!)
    (let [workload {:name :session-test :seed 3 :tokens 4 :model model-spec}
          rows (bench/run-comparison
                 {:backend :gpu-resident :workload workload
                  :operations [:train-step] :warmup 0 :runs 2 :interleave? true})
          native (first (filter #(= :native (:backend %)) rows))
          boundary (first (filter #(= :gpu-boundary (:backend %)) rows))
          resident (first (filter #(= :gpu-resident (:backend %)) rows))]
      (is (= [:native :gpu-boundary :gpu-resident] (mapv :backend rows)))
      (is (= 2 (count (:samples resident))))
      (is (number? (:open-us resident)))
      (is (= [:session-train :gpu-dispatch :public-synchronization :metric-download]
             (:costs-included resident)))
      (is (every? #(number? (get (:synchronization resident) %))
                  [:materialize-us :sync-in-us]))
      (is (= (bench/speedup (:min-us native) (:min-us resident))
             (:speedup resident)))
      (is (= (bench/speedup (:min-us boundary) (:min-us resident))
             (:phase1-speedup resident)))
      (is (= (bench/speedup (:median-us boundary) (:median-us resident))
             (:phase1-median-speedup resident))))))


(deftest resident-empty-after-nonempty-does-not-reuse-gradients
  (when (test-utils/require-gpu!)
    (let [model (gpu-model)]
      (with-open [s (session/open model {:max-seq-len (count tokens)})]
        (session/train-step! s tokens train-opts)
        (let [before-empty (session/materialize s)
              actual (session/train-step! s [] train-opts)
              expected-result (gla/train-step! before-empty [] train-opts)]
          (assert-metrics-close "resident-empty-after-nonempty" actual expected-result)
          (assert-model-close "resident-empty-after-nonempty"
                              (session/materialize s) (:model expected-result)))))))

(deftest resident-post-adam-read-failure-is-terminal
  (when (test-utils/require-gpu!)
    (let [model (gpu-model)
          read-var (requiring-resolve 'jolt.gpu/read)
          calls (atom 0)]
      (with-open [s (session/open model {:max-seq-len (count tokens)})]
        (with-redefs-fn
          {read-var (fn [buffer]
                      (swap! calls inc)
                      (throw (ex-info "injected post-Adam metric read failure"
                                      {:post-adam true :buffer buffer})))}
          #(try
             (session/train-step! s tokens train-opts)
             nil
             (catch Throwable error error)))
        (is (pos? @calls))
        (doseq [operation [#(session/train-step! s tokens train-opts)
                           #(session/materialize s)
                           #(session/evaluate s [tokens])
                           #(session/backend-info s)]]
          (let [error (try (operation) nil (catch IllegalStateException e e))]
            (is (some? error) "failed resident session must reject further work")))
        (is (nil? (session/close! s)))))))

(deftest resident-sync-in-upload-failure-is-terminal
  (when (test-utils/require-gpu!)
    (let [model (gpu-model)
          write-var (requiring-resolve 'jolt.gpu/write!)
          original-write @write-var
          writes (atom 0)
          s (session/open model {:max-seq-len (count tokens)})
          failure (with-redefs-fn
                    {write-var (fn [buffer values]
                                (if (= 2 (swap! writes inc))
                                  (throw (ex-info "injected sync-in upload failure"
                                                  {:partial-upload true}))
                                  (original-write buffer values)))}
                    #(try
                       (session/sync-in! s model)
                       nil
                       (catch Throwable error error)))]
      (is (some? failure))
      (is (= "injected sync-in upload failure" (ex-message failure)))
      (is (= 2 @writes) "the first upload completes before the injected failure")
      (let [error (try (session/materialize s) nil (catch IllegalStateException e e))]
        (is (some? error) "failed sync-in must reject materialization"))
      (session/close! s))))

(deftest fallback-session-reports-requested-backend
  (let [model (assoc (gla/init-model (assoc model-spec :backend :native))
                     :requested-backend :gpu
                     :backend-info {:reason :no-device})]
    (with-open [s (session/open model {:max-seq-len 1})]
      (is (= :gpu (:requested-backend (session/backend-info s))))
      (is (= :native (:actual-backend (session/backend-info s)))))))

(deftest close-failure-releases-all-owners-and-closes-session
  (when (test-utils/require-gpu!)
    (let [closed (atom 0)
          failing (proxy [java.io.Closeable] []
                    (close [] (throw (ex-info "injected close failure" {}))))
          model (gpu-model)
          s (session/open model {:max-seq-len 1})
          other (proxy [java.io.Closeable] []
                  (close [] (swap! closed inc)))
          error (try
                  ((resolve 'holon.memory.gla.gpu.session/close-buffers!)
                   [failing other])
                  nil
                  (catch Throwable error error))]
      (is (some? error) "close failure must be reported")
      (is (= 1 @closed) "all owners must be attempted after one close fails")
      (session/close! s)
      (let [work-error (try (session/train-step! s tokens train-opts)
                            nil
                            (catch IllegalStateException e e))]
        (is (some? work-error) "closed session rejects work after cleanup failure")))))

(deftest growth-close-failure-closes-session
  (when (test-utils/require-gpu!)
    (let [model (gpu-model)
          s (session/open model {:max-seq-len 1})
          closed (atom [])
          failing (proxy [java.io.Closeable] []
                    (close []
                      (swap! closed conj :float)
                      (throw (ex-info "injected growth close failure" {}))))
          other (proxy [java.io.Closeable] []
                  (close [] (swap! closed conj :long)))]
      (reset! (:operations (.-state ^holon.memory.gla.gpu.session.Session s))
              {:capacity 1 :float-owner failing :long-owner other})
      (let [error (try (session/train-step! s tokens train-opts)
                       nil
                       (catch Throwable error error))]
        (is (some? error) "growth close failure must be reported")
        (is (= "injected growth close failure" (ex-message error)))
        (is (= [:float :long] @closed) "growth must attempt every replaced owner")
        (let [work-error (try (session/materialize s) nil
                              (catch IllegalStateException e e))]
          (is (some? work-error) "failed growth cleanup must reject further work"))
        (is (nil? (session/close! s)))))))

(deftest native-sync-in-validates-architecture-and-preserves-backend
  (let [fallback (assoc (gla/init-model (assoc model-spec :backend :native))
                        :requested-backend :gpu
                        :backend-info {:reason :no-device})
        wrong-vocab (gla/init-model (assoc model-spec :vocab 7 :backend :native))
        gpu-tagged (assoc (gla/init-model (assoc model-spec :backend :native))
                          :backend :gpu
                          :requested-backend :gpu
                          :backend-info {:available? true :device {:backend :metal}})]
    (with-open [s (session/open fallback {:max-seq-len 4})]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"architecture differs"
                            (session/sync-in! s wrong-vocab)))
      (is (= :native (:actual-backend (session/backend-info s)))
          "failed sync-in! validation must not close the session")
      (session/sync-in! s gpu-tagged)
      (is (= :native (:actual-backend (session/backend-info s))))
      (is (= :gpu (:requested-backend (session/backend-info s))))
      (is (= :no-device (:reason (session/backend-info s))))
      (let [snapshot (session/materialize s)]
        (is (= :native (:backend snapshot)))
        (is (= :gpu (:requested-backend snapshot)))
        (is (= {:reason :no-device} (:backend-info snapshot))))
      (is (number? (:loss (session/train-step! s tokens train-opts)))))))

(defn- fake-gpu-stub []
  (let [store (atom {})
        next-id (atom 0)
        make-buf (fn [kind init]
                   (let [id (swap! next-id inc)
                         data (cond
                                (integer? init) (if (= kind :float)
                                                  (float-array (long init))
                                                  (long-array (long init)))
                                :else init)
                         buf (reify java.io.Closeable
                               (close [_] (swap! store assoc-in [id :closed?] true)))]
                     (swap! store assoc id {:kind kind :data data :closed? false :buf buf})
                     {:id id :buf buf :kind kind}))
        fake-api
        {:buffer (fn [kind init]
                   (let [{:keys [buf id]} (make-buf kind init)]
                     (reify java.io.Closeable
                       (close [_] (.close ^java.io.Closeable buf))
                       clojure.lang.IDeref
                       (deref [_] id))))
         :write! (fn [buf values]
                   (let [id (if (map? buf) (:id buf) @buf)]
                     (swap! store assoc-in [id :data] values)))
         :read (fn [buf]
                 (let [id (if (map? buf) (:id buf) @buf)]
                   (get-in @store [id :data])))
         :buffer-view (fn [owner offset shape]
                        {:id @owner :offset offset :shape shape})
         :packed-scratch-views (fn [owner base specs]
                                 (into {} (map (fn [[k n]] [k {:id @owner :base base :n n}]) specs)))
         :scratch-size (fn [specs] (reduce + 0 (map second specs)))
         :forward-scratch-specs (fn [T dv dff W] [[:f (* T (+ dv dff W 1))]])
         :backward-scratch-specs (fn [_V _di dk dv T _dff _W _dswa]
                                   [[:dS0 (* dk dv)] [:b (* T dv)]])
         :forward-buffers! (fn [{:keys [T]} _]
                             {:loss 0.0 :stats (long-array [0 (max 0 (dec T))]) :n-pred (max 0 (dec T))})
         :train-step-buffers! (fn [{:keys [T]} _]
                                {:loss 0.0 :stats (long-array [0 (max 0 (dec T))]) :n-pred (max 0 (dec T))})}]
    {:store store
     :gp (fn [k] (get fake-api k))}))

(deftest gpu-session-validation-errors-do-not-brick-session-and-empty-seq-works
  (let [{:keys [gp]} (fake-gpu-stub)
        gpu-like (assoc (gla/init-model (assoc model-spec :backend :native))
                        :backend :gpu
                        :requested-backend :gpu
                        :backend-info {:available? true
                                       :device {:backend :metal :name "Fake GPU"}})
        native-same (gla/init-model (assoc model-spec :backend :native))
        wrong-arch (gla/init-model (assoc model-spec :d-ff 0 :backend :native))]
    (with-redefs-fn {#'holon.memory.gla.gpu.session/gp gp}
      (fn []
        (with-open [s (session/open gpu-like)]
          (is (= 0 (:max-seq-len (session/backend-info s))))
          (is (= {:loss 0.0 :accuracy 0.0} (session/evaluate s [[]])))
          (let [res (session/train-step! s [] train-opts)]
            (is (identical? s (:session res)))
            (is (= 0.0 (:loss res)))
            (is (= 1 (:step (session/materialize s)))))
          (is (thrown-with-msg? clojure.lang.ExceptionInfo #"token id out of range"
                                (session/train-step! s [-1 0] train-opts)))
          (is (thrown-with-msg? clojure.lang.ExceptionInfo #"token id out of range"
                                (session/evaluate s [tokens [99 0]])))
          (is (thrown-with-msg? clojure.lang.ExceptionInfo #"architecture differs"
                                (session/sync-in! s wrong-arch)))
          (is (= :gpu (:actual-backend (session/backend-info s)))
              "input validation failures must leave GPU session alive")
          (session/sync-in! s native-same)
          (let [info (session/backend-info s)
                snap (session/materialize s)]
            (is (= :gpu (:requested-backend info)))
            (is (= :gpu (:actual-backend info)))
            (is (= {:backend :metal :name "Fake GPU"} (:device info)))
            (is (= :gpu (:backend snap)))
            (is (= {:backend :metal :name "Fake GPU"} (get-in snap [:backend-info :device])))))))))
