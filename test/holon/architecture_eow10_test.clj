(ns holon.architecture-eow10-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.grounding :as grounding]
            [holon.region.belief :as belief]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-9))

(defn- e10-synthetic-opts []
  ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))))

(deftest active-transition-probs-normalizes-active-partition
  (let [m0 (belief/make-action-model
            {:actions 1 :states 4 :outcomes 2 :prior 1.0
             :active-state-indices [0] :novelty-prior 1.0})
        m1 (belief/action-model-update m0 0 0 2 1)
        p1 (belief/transition-probs m1 0 0)
        stale (assoc m0 :transition-counts (vec [3.0 0.0 5.0 0.0]))
        p2 (belief/transition-probs stale 0 0)]
    (is (= [0 2] (:active-state-indices m1)))
    (is (approx= 1.0 (reduce + 0.0 p1)))
    (is (> (nth p1 2) (nth p1 0)))
    (is (approx= 1.0 (reduce + 0.0 p2))
        "denominator uses exactly the active/unseen counts in numerator")
    (is (> (nth p2 2) (reduce + 0.0 [(nth p2 1) (nth p2 3)]))
        "counted next-state mass is never dropped")
    (is (approx= 6/11 (nth p2 2)))))

(deftest action-model-update-unions-active-states-and-cache-lifecycle
  (let [m0 (belief/make-action-model
            {:actions 2 :states 4 :outcomes 2 :prior 1.0
             :active-state-indices [0] :novelty-prior 1.0})
        prep0 (efe/prepare-model m0)
        holder0 (belief/prepared-cache-holder m0)
        same (belief/set-active-state-indices m0 [0])
        m-no-key (belief/make-action-model
                  {:actions 1 :states 3 :outcomes 2 :active-state-indices nil})
        m-no-key (dissoc m-no-key :active-state-indices)
        m-no-key' (belief/action-model-update m-no-key 0 0 1 1)]
    (is (some? holder0))
    (is (identical? holder0 (belief/prepared-cache-holder same))
        "unchanged active set preserves the prepared-cache holder")
    (is (identical? prep0 (efe/prepare-model same))
        "unchanged active set keeps cached prepared matrices")
    (testing "updating state/next-state unions active indices and resets cache"
      (let [m1 (belief/action-model-update m0 0 0 3 1)]
        (is (= [0 3] (:active-state-indices m1)))
        (is (nil? (some-> (belief/prepared-cache-holder m1) deref))
            "active-set change invalidates cached prepared matrices")
        (let [prep1 (efe/prepare-model m1)]
          (is (= (get-in prep1 [:transition-rows 0 0])
                 (belief/transition-row m1 0 0)))
          (is (approx= 1.0 (reduce + 0.0 (belief/row-probs m1 (get-in prep1 [:transition-rows 0 0]))))))
        (let [m2 (belief/action-model-update m1 0 0 3 1)
              prep2 (efe/prepare-model m2)]
          (is (= [0 3] (:active-state-indices m2)))
          (is (= (get-in prep2 [:transition-rows 0 0])
                 (belief/transition-row m2 0 0)))
          (is (identical? (get-in (efe/prepare-model m1)
                                  [:outcome-likelihoods 1 1])
                          (get-in prep2 [:outcome-likelihoods 1 1]))
              "unchanged active set keeps incremental cache sharing"))))
    (testing "models without active-state-indices remain untouched"
      (is (not (contains? m-no-key' :active-state-indices)))
      (is (approx= 1.0 (reduce + 0.0
                               (belief/transition-probs m-no-key' 0 0))))
      (is (= m-no-key' (edn/read-string (pr-str m-no-key')))))))

(deftest runtime-syncs-action-model-active-indices
  (let [base (e10-synthetic-opts)
        schema (grounding/make-outcome-schema [] [:e1 :e2])
        am (belief/make-action-model
            {:actions 2 :states 4 :outcomes 2 :prior 1.0 :forget 1.0
             :active-state-indices [] :novelty-prior 1.0})
        env (:env base)
        orig-observe (:observe env)
        orig-step (:step env)
        env' (assoc env
                    :observe (fn [e]
                               (assoc (orig-observe e)
                                      :decision-state (long (:state e 0))))
                    :step (fn [e a]
                            (let [r (orig-step e a)
                                  n (- 1 (long (:state e 0)))]
                              (assoc r :env
                                     (assoc (:env r) :state n)))))
        cfg (assoc (:config base)
                   :grounding {:max-active 4 :threshold 0.05
                               :state-fn (fn [ctx]
                                           (get-in ctx
                                                   [:env-observation :decision-state]))
                               :outcome-schema schema})
        opts (-> base
                 (assoc :env env' :config cfg)
                 (assoc-in [:initial :regions :action-model] am))
        r1 (rt/step (rt/make-runtime opts))
        r2 (rt/step r1)]
    (is (= [0] (:active-state-indices
                (get-in r1 [:regions :action-model]))))
    (is (= [0] (:active-state-indices
                (get-in r1 [:beliefs :action-model]))))
    (is (= [0 1] (:active-state-indices
                  (get-in r2 [:regions :action-model]))))
    (is (= [0 1] (:active-state-indices
                  (get-in r2 [:beliefs :action-model]))))
    (is (approx= 1.0 (reduce + 0.0
                             (belief/transition-probs
                              (get-in r2 [:regions :action-model]) 0 0))))))

(deftest prepared-cache-reattaches-after-clone-and-restore
  (let [base (e10-synthetic-opts)
        am0 (get-in base [:initial :regions :action-model])
        prep0 (efe/prepare-model am0)
        rt (rt/make-runtime base)
        am-rt (get-in rt [:regions :action-model])]
    (is (some? (belief/prepared-cache-holder am-rt))
        "make-runtime reattaches prepared cache metadata after clone")
    (is (identical? prep0 (efe/prepare-model am-rt))
        "make-runtime preserves cached prepared matrices")
    (let [am-now (get-in rt [:regions :action-model])
          prep-now (efe/prepare-model am-now)
          snap (rt/snapshot rt)
          restored (rt/restore snap)
          am-restored (get-in restored [:regions :action-model])]
      (is (some? (belief/prepared-cache-holder am-restored))
          "restore reattaches prepared cache metadata after clone")
      (is (identical? prep-now (efe/prepare-model am-restored))
          "restored model reuses cached prepared matrices")
      (is (identical? (get-in prep-now [:transition-rows 0 0])
                      (get-in (efe/prepare-model am-restored)
                              [:transition-rows 0 0])))
      (is (= am-now am-restored))
      (is (= am-restored (edn/read-string (pr-str am-restored)))))))
