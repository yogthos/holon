(ns holon.agent.hierarchical-inference-config
  "Validation and defaults for the unified hierarchical active-inference config."
  (:require [holon.agent.inference-model :as im]))

(set! *unchecked-math* true)

(def schema-version 1)
(def defaults
  {:emission {:alpha0 1.0 :beta0 9.0 :forget 0.98 :count-prune 1.0e-12
              :support-threshold 1.0e-9 :pi-emit 1.0 :kbar nil
              :prob-floor 1.0e-12 :max-bits-per-state 256
              :max-effective-count 50.0}
   :learner {:dwell-innovation 0.25 :coupling-prior 1.0
             :precision-sweeps 1 :update-precisions? true
             :update-coupling? true :coupling-forget 0.99
             :coupling-prune 1.0e-12 :max-effective-count 100.0
             :max-sweeps 1 :min-pi 0.05
             :max-pi 5.0 :step-size 0.2 :backtracks 4 :lambda 0.2
             :grad-tol 1.0e-8}
   :learn? true
   :max-coupling-entries 256 :max-observe-bits 64
   :novelty-prior 0.05 :channel-weights {}
   :state-id-reliability 0.95
   :diffusion-steps 8 :diffusion-decay 0.85
   :control {:target-weight 1.0 :portal-weight 0.5
             :shock-gate 0.05 :negative-recovery-weight 1.0}
   :combine {:log-habitual-weight 1.0 :log-habitual-warmup 0.0
             :log-efe-precision 1.0 :log-efe-temperature 1.0
             :log-prob-floor 1.0e-12
             :selection-mode :argmax}
   :ablate {:emission? true :coupling? true :precision? true
            :goal? true :shuffle-goal? false :control? true
            :learn-coupling? true :tree-bp? true
            :shuffle-coupling? false :free-energy-growth? true}})

(defn invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-hierarchical-inference} data))))

(defn check-int! [k v lo hi]
  (when-not (and (integer? v) (<= (long lo) (long v) (long hi)))
    (invalid! (str k " out of bounds")
              {:field k :value v :min lo :max hi}))
  (long v))

(defn- check-bool! [k v]
  (when-not (boolean? v)
    (invalid! (str k " must be boolean") {:field k :value v}))
  v)

(defn- merge-nested [base over]
  (reduce-kv (fn [m k v]
               (if (and (map? v) (map? (get m k)))
                 (assoc m k (merge-nested (get m k) v))
                 (assoc m k v)))
             base (or over {})))

(defn- check-emission-opts [e]
  (check-int! :max-bits-per-state (:max-bits-per-state e) 1 1000000)
  (im/validate-hyper-number :forget (:forget e) #(<= 0.0 % 1.0))
  (im/validate-hyper-number :alpha0 (:alpha0 e) pos?)
  (im/validate-hyper-number :beta0 (:beta0 e) pos?)
  (im/validate-hyper-number :count-prune (:count-prune e) #(>= % 0.0))
  (im/validate-hyper-number :support-threshold
                            (:support-threshold e) #(>= % 0.0))
  (im/validate-hyper-number :pi-emit (:pi-emit e) pos?)
  (im/validate-hyper-number :prob-floor (:prob-floor e) pos?)
  (im/validate-hyper-number :max-effective-count (:max-effective-count e) pos?)
  (when (some? (:kbar e))
    (im/validate-hyper-number :kbar (:kbar e) pos?))
  e)

(defn- check-learner-opts [l]
  (im/validate-hyper-number :dwell-innovation
                            (:dwell-innovation l) #(<= 0.0 % 1.0))
  (im/validate-hyper-number :coupling-prior (:coupling-prior l) pos?)
  (when-not (and (integer? (:precision-sweeps l))
                 (not (neg? (long (:precision-sweeps l)))))
    (invalid! ":precision-sweeps must be a non-negative integer"
              {:value (:precision-sweeps l)}))
  (check-int! :max-sweeps (:max-sweeps l) 1 8)
  (im/validate-hyper-number :coupling-forget
                            (:coupling-forget l) #(<= 0.0 % 1.0))
  (im/validate-hyper-number :coupling-prune (:coupling-prune l) #(>= % 0.0))
  (im/validate-hyper-number :max-effective-count (:max-effective-count l) pos?)
  (im/validate-hyper-number :min-pi (:min-pi l) pos?)
  (im/validate-hyper-number :max-pi (:max-pi l)
                            #(>= % (double (:min-pi l))))
  l)

(defn- check-caps [cfg]
  (doseq [[k lo hi] [[:max-coupling-entries 1 100000]
                     [:max-observe-bits 1 4096]
                     [:diffusion-steps 0 64]]]
    (check-int! k (get cfg k) lo hi))
  cfg)

(defn- check-control [cfg]
  (let [c (:control cfg)]
    (im/validate-hyper-number :target-weight (:target-weight c) #(>= % 0.0))
    (im/validate-hyper-number :portal-weight (:portal-weight c) #(>= % 0.0))
    (im/validate-hyper-number :shock-gate (:shock-gate c) #(<= 0.0 % 1.0))
    (im/validate-hyper-number :negative-recovery-weight
                              (:negative-recovery-weight c) #(>= % 0.0))
    (im/validate-hyper-number :diffusion-decay
                              (:diffusion-decay cfg) #(<= 0.0 % 1.0))
    (im/validate-hyper-number :novelty-prior
                              (:novelty-prior cfg) #(<= 0.0 % 1.0))
    (im/validate-hyper-number :state-id-reliability
                              (:state-id-reliability cfg) #(< 0.0 % 1.0))
    cfg))

(defn- check-ablate [cfg]
  (doseq [k [:emission? :coupling? :precision? :goal?
             :shuffle-goal? :control? :learn-coupling? :tree-bp?
             :shuffle-coupling? :free-energy-growth?]]
    (check-bool! k (get-in cfg [:ablate k])))
  cfg)

(defn- learner-flags [cfg l]
  (assoc l
         :update-precisions?
         (and (boolean (:learn? cfg))
              (boolean (:update-precisions? l))
              (boolean (get-in cfg [:ablate :precision?])))
         :update-coupling?
         (and (boolean (:learn? cfg))
              (boolean (:update-coupling? l))
              (boolean (get-in cfg [:ablate :coupling?]))
              (boolean (get-in cfg [:ablate :learn-coupling?]))
              (not (boolean (get-in cfg [:ablate :shuffle-coupling?]))))))

(defn normalize-config
  "Validate hierarchical-inference config merged from runtime cfg over defaults."
  [cfg]
  (let [over (:hierarchical-inference (or cfg {}))]
    (when-not (or (nil? over) (map? over))
      (invalid! ":hierarchical-inference must be a map" {:value over}))
    (let [m (merge-nested defaults over)]
      (when-not (map? (:emission m))
        (invalid! ":emission must be a map" {}))
      (when-not (map? (:combine m))
        (invalid! ":combine must be a map" {}))
      (check-caps m)
      (check-emission-opts (:emission m))
      (check-learner-opts (:learner m))
      (check-control m)
      (check-ablate m)
      (update m :learner #(learner-flags m %)))))
