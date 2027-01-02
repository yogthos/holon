(ns holon.memory.gla-backend-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.memory.gla :as gla]
            [holon.memory.gla.backend :as backend]))

(def ^:private base-model
  {:vocab 5
   :d-in 4
   :d-k 3
   :d-v 2
   :conv-kernel 3
   :d-ff 0
   :swa-window 0
   :d-swa 2
   :swa-sinks 0
   :branch-norm false
   :qk-activation :none
   :gate-mode :independent
   :tied-gate-activation :sigmoid})

(defn- capability-fixture [overrides]
  (merge {:available? false
          :architecture-supported? true
          :reason nil
          :missing []
          :device nil}
         overrides))

(deftest native-default-skips-gpu-capabilities
  (let [calls (atom 0)
        capabilities (fn [_]
                       (swap! calls inc)
                       (capability-fixture {:reason :unsupported-jolt}))]
    (doseq [model [base-model (assoc base-model :backend :native)]]
      (is (= {:requested-backend :native :backend :native :backend-info nil}
             (select-keys (backend/resolve-backend model capabilities)
                          [:requested-backend :backend :backend-info]))))
    (is (zero? @calls)))
  (let [spec (dissoc base-model :d-swa)
        default-model (gla/init-model spec)
        native-model (gla/init-model (assoc spec :backend :native))]
    (is (= :native (:requested-backend default-model)))
    (is (= :native (:backend default-model)))
    (is (nil? (:backend-info default-model)))
    (is (= (keys (:params default-model)) (keys (:params native-model))))
    (doseq [k (keys (:params default-model))]
      (is (= (vec ^doubles (get (:params default-model) k))
             (vec ^doubles (get (:params native-model) k)))
          (str "parameter array changed for " k)))))

(deftest invalid-backend-is-rejected
  (doseq [invalid [:auto false]]
    (let [error (try
                  (backend/resolve-backend (assoc base-model :backend invalid)
                                           (fn [_] (capability-fixture {})))
                  nil
                  (catch Exception e e))]
      (is (some? error) (str "backend " (pr-str invalid)))
      (is (= {:backend invalid :supported-backends [:native :gpu]}
             (ex-data error))))
    (is (thrown? Exception (gla/init-model (assoc base-model :backend invalid))))))

(deftest gpu-fallback-reasons-are-reported
  (doseq [capabilities [(capability-fixture
                         {:reason :unsupported-jolt
                          :missing ['jolt.gpu.matrix/mm!]})
                        (capability-fixture {:reason :no-device})]]
    (testing (str (:reason capabilities))
      (let [model (backend/resolve-backend (assoc base-model :backend :gpu)
                                           (fn [_] capabilities))]
        (is (= :gpu (:requested-backend model)))
        (is (= :native (:backend model)))
        (is (= capabilities (:backend-info model)))))))

(deftest gpu-selection-records-device
  (let [capabilities (capability-fixture
                      {:available? true
                       :device {:backend :metal :name "Apple M1 Max"}})
        model (backend/resolve-backend (assoc base-model :backend :gpu)
                                       (fn [_] capabilities))]
    (is (= :gpu (:requested-backend model)))
    (is (= :gpu (:backend model)))
    (is (= {:backend :metal :name "Apple M1 Max"}
           (get-in model [:backend-info :device])))
    (is (= capabilities (:backend-info model)))))

(deftest unsupported-architecture-falls-back
  (let [capabilities (capability-fixture
                      {:architecture-supported? false
                       :reason :unsupported-architecture
                       :device {:backend :metal :name "Apple M1 Max"}})
        model (backend/resolve-backend
               (assoc base-model :backend :gpu :d-ff 4)
               (fn [actual]
                 (is (= 4 (:d-ff actual)))
                 capabilities))]
    (is (= :gpu (:requested-backend model)))
    (is (= :native (:backend model)))
    (is (= :unsupported-architecture
           (get-in model [:backend-info :reason])))
    (is (false? (get-in model [:backend-info :architecture-supported?])))))


(deftest native-evaluate-reduces-each-forward-before-the-next-sequence
  (let [model (gla/init-model (assoc base-model :backend :native))
        flats [{:id 0 :stats (long-array [1 3]) :loss 6.0}
               {:id 1 :stats (long-array [2 4]) :loss 8.0}]
        forward-var #'holon.memory.gla/forward-flat-packed
        metrics-var #'holon.memory.gla/flat-metrics
        original-metrics @metrics-var
        calls (atom 0)
        events (atom [])
        result (with-redefs-fn
                 {forward-var (fn [& _]
                                (let [i @calls]
                                  (swap! calls inc)
                                  (swap! events conj [:forward i])
                                  (nth flats i)))
                  metrics-var (fn [flat]
                                (swap! events conj [:metrics (:id flat)])
                                (original-metrics flat))}
                 #(gla/evaluate model [[1 2] [3 4]]))]
    (is (= [[:forward 0] [:metrics 0] [:forward 1] [:metrics 1]] @events)
        "native evaluation must release each flat result before starting the next sequence")
    (is (= 2.0 (:loss result)))
    (is (= (/ 3.0 7.0) (:accuracy result)))))

(deftest gpu-support-rejects-out-of-range-swa-and-negative-dims
  (let [arch-ok? @(requiring-resolve 'holon.memory.gla.gpu-support/architecture-supported?)]
    (is (true? (arch-ok? base-model)))
    (is (true? (arch-ok? (assoc base-model :d-ff 4 :swa-window 2 :swa-sinks 4 :branch-norm true))))
    (is (false? (arch-ok? (assoc base-model :gate-mode :tied))))
    (is (false? (arch-ok? (assoc base-model :swa-window 2 :swa-sinks 5))))
    (is (false? (arch-ok? (assoc base-model :swa-window 2 :swa-sinks -1))))
    (is (false? (arch-ok? (assoc base-model :swa-window 0 :swa-sinks 1))))
    (is (false? (arch-ok? (assoc base-model :d-ff -1))))
    (is (false? (arch-ok? (assoc base-model :swa-window -1))))))

(deftest score-stream-requests-metrics-only-forward
  (let [model (gla/init-model (assoc base-model :backend :native))
        seen (atom nil)
        orig @#'holon.memory.gla/forward-flat-packed]
    (with-redefs-fn
      {#'holon.memory.gla/forward-flat-packed
       (fn [& args]
         (reset! seen (count args))
         (is (false? (nth args 5)))
         (apply orig args))}
      #(let [res (gla/score-stream model [1 2 0 4])]
         (is (= 6 @seen))
         (is (= 3 (:n res)))))))
