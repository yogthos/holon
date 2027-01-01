(ns holon.gla-gpu-smoke
  (:require [holon.memory.gla :as gla]
            [holon.memory.gla.gpu.session :as session]
            [jolt.gpu :as gpu]
            [jolt.gpu.matrix :as matrix]
            [jolt.gpu.backprop :as backprop]))

(def required-gpu-vars
  [gpu/available? gpu/device matrix/mm!
   backprop/rmsnorm-forward! backprop/rmsnorm-backward!
   backprop/matmul-grad-a! backprop/matmul-grad-b!])

(def tokens [1 2 0 4])
(def train-opts {:lr 0.03 :weight-decay 0.01})
(def base-spec
  {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :conv-kernel 3 :seed 3})
(def combined-spec
  {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :conv-kernel 3 :seed 3
   :d-ff 4 :swa-window 2 :d-swa 3 :swa-sinks 1
   :branch-norm true :qk-activation :sigmoid})

(defn- close-enough? [actual expected]
  (let [delta (Math/abs (- (double actual) (double expected)))
        allowance (+ 1e-4 (* 5e-3 (Math/abs (double expected))))]
    (<= delta allowance)))

(defn- assert-gpu [model]
  (when-not (= :gpu (:backend model))
    (throw (ex-info "GPU execution required in built binary"
                    {:requested-backend :gpu
                     :actual-backend (:backend model)
                     :backend-info (:backend-info model)})))
  model)

(defn- check-result [actual expected]
  (when-not (and (close-enough? (:loss actual) (:loss expected))
                 (close-enough? (:accuracy actual) (:accuracy expected)))
    (throw (ex-info "native and GPU train metrics differ beyond tolerance"
                    {:actual actual :expected expected})))
  actual)

(defn- double-params? [model]
  (every? (fn [[_ a]] (= (Class/forName "[D") (class a)))
          (:params model)))

(defn- run-train [spec]
  (let [model (assert-gpu (gla/init-model (assoc spec :backend :gpu)))
        expected-model (gla/init-model (assoc spec :backend :native))
        actual (gla/train-step! model tokens train-opts)
        expected (gla/train-step! expected-model tokens train-opts)]
    (assert-gpu (:model actual))
    (check-result actual expected)
    (when-not (double-params? (:model actual))
      (throw (ex-info "GPU train returned non-double parameters" {})))
    {:loss (:loss actual)
     :accuracy (:accuracy actual)
     :backend-info (:backend-info (:model actual))}))

(defn- run-resident []
  (let [model (assert-gpu (gla/init-model (assoc combined-spec :backend :gpu)))
        expected-model (gla/init-model (assoc combined-spec :backend :native))
        expected (gla/train-step! expected-model tokens train-opts)]
    (with-open [s (session/open model {:max-seq-len (count tokens)})]
      (let [result (session/train-step! s tokens train-opts)
            snapshot (session/materialize s)]
        (check-result result expected)
        (when-not (= :gpu (:actual-backend (session/backend-info s)))
          (throw (ex-info "resident session selected unexpected backend"
                          (session/backend-info s))))
        (when-not (double-params? snapshot)
          (throw (ex-info "resident materialization returned non-double parameters" {})))
        (select-keys result [:loss :accuracy])))))

(defn -main [& _]
  (let [result {:base (run-train base-spec)
                :combined (run-train combined-spec)
                :resident (run-resident)
                :device (when (gpu/available?) (gpu/device))}]
    (prn result)
    result))
