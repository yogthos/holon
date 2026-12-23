(ns holon.agent.factored-modalities-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.grounding :as gr]
            [holon.agent.hierarchy-levels :as hlevels]
            [holon.agent.hierarchy-model :as hmodel]
            [holon.agent.hierarchy-runtime :as hruntime]
            [holon.agent.semimarkov :as sm]
            [holon.region.belief :as belief]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensorimotor.runtime-test]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- approx-vec? [a b tol]
  (every? true? (map #(approx? %1 %2 tol) a b)))

(defn- need [id]
  {:id id :setpoint 1.0 :range [0.5 1.0] :weight 1.0
   :exponent 1.0 :floor 0.1})

(defn- test-schema []
  (gr/make-outcome-schema
   [(need :health) (need :ammo)]
   [:hit :kill {:id :damage :type :count :max-count 3}]
   {:factored? true :threshold 0.05}))

(defn- modality [schema id]
  (first (filter #(= id (:id %)) (:modalities schema))))

(defn- factored-model []
  (let [schema (test-schema)]
    (belief/make-action-model
     {:actions 2 :states 2
      :outcome-schema schema :prior 1.0 :forget 1.0})))

(deftest legacy-flat-schema-is-unchanged
  (let [needs [(need :health) (need :ammo)]
        schema (gr/make-outcome-schema needs [:hit] {:threshold 0.05})]
    (is (= 1 (:schema-version schema)))
    (is (not (contains? schema :mode)))
    (is (not (gr/factored-schema? schema)))
    (is (= 7 (:size schema)))
    (is (integer? (gr/encode-outcome schema {:health 0.2} #{})))
    (let [m (belief/make-action-model
             {:actions 2 :states 3 :outcomes 4 :prior 1.0 :forget 1.0})]
      (is (= 1 (:schema-version m)))
      (is (not (belief/factored-action-model? m)))
      (is (vector? (belief/outcome-probs m 0 0)))
      (is (not (contains? m :modalities)))
      (is (not (contains? m :modality-counts))))))

(deftest factored-schema-encodes-independent-modalities-and-cooccurrence
  (let [schema (test-schema)
        health (modality schema :need/health)
        hit (modality schema :event/hit)
        kill (modality schema :event/kill)
        damage (modality schema :event/damage)
        encoded (gr/encode-outcome
                 schema {:health 0.2 :ammo -0.1}
                 {:hit 1 :kill 2 :damage 3})
        pickup-hit (gr/encode-outcome
                    schema {:health 0.9 :ammo 0.9} #{:hit :kill})]
    (is (= 2 (:schema-version schema)))
    (is (= :factored (:mode schema)))
    (is (gr/factored-schema? schema))
    (is (= [:need/health :need/ammo :event/hit :event/kill :event/damage]
           (mapv :id (:modalities schema))))
    (is (= 3 (:K health)))
    (is (= :categorical (:type health)))
    (is (= 2 (:K hit)))
    (is (= :binary (:type hit)))
    (is (= 4 (:K damage)))
    (is (= :count (:type damage)))
    (is (= 3 (:max-count damage)))
    (is (= {:need/health 2 :need/ammo 0
            :event/hit 1 :event/kill 1 :event/damage 3}
           encoded)
        "gain+loss and simultaneous hit+kill+count all encoded independently")
    (is (= 1 (:event/hit pickup-hit)))
    (is (= 1 (:event/kill pickup-hit)))
    (is (= 2 (:need/health pickup-hit)))
    (is (= 2 (:need/ammo pickup-hit)))
    (is (= 3 (:event/damage (gr/encode-outcome
                             schema {} {:damage 99}))))
    (is (= 0 (:event/damage (gr/encode-outcome
                             schema {} {:damage -4}))))
    (is (= 1 (:need/health (gr/encode-outcome schema {} #{})))
        "missing need delta is stable")
    (is (= schema (edn/read-string (pr-str schema))))
    (let [limited (gr/make-outcome-schema
                   [(need :health)] [:hit]
                   {:factored? true :threshold 0.05
                    :modality-weights {:need/health 2.5 :event/hit 0.25}})]
      (is (= 2.5 (:precision (modality limited :need/health))))
      (is (= 0.25 (:precision (modality limited :event/hit))))
      (is (thrown? Exception
                   (gr/make-outcome-schema
                    [(need :health)] []
                    {:factored? true
                     :modality-weights {:need/missing 1.0}}))))))

(deftest factored-utilities-and-preferences-are-per-modality
  (let [schema (test-schema)
        needs [(need :health) (need :ammo)]
        values {:health 0.3 :ammo 0.9}
        opts {:event-utilities {:hit -2.0 :kill 4.0 :damage -1.0}
              :sojourn-cost-weight 0.5}
        legacy (gr/make-outcome-schema needs [:hit :kill] {:threshold 0.05})
        legacy-u (gr/outcome-utilities legacy needs values opts)
        legacy-by (fn [need-id]
                    (vec (for [bin [-1 0 1]]
                           (let [i (first (keep-indexed
                                           (fn [idx e]
                                             (when (and (= need-id (:need e))
                                                        (= bin (long (:bin e))))
                                               idx))
                                           (:entries legacy)))]
                             (double (nth legacy-u i))))))
        legacy-event (fn [ev]
                       (let [i (first (keep-indexed
                                       (fn [idx e]
                                         (when (= ev (:event e)) idx))
                                       (:entries legacy)))]
                         (double (nth legacy-u i))))
        utils (gr/outcome-utilities schema needs values opts)
        prefs (gr/preferences-from-needs
               schema needs values (assoc opts :beta 2.0))
        log-prefs (gr/log-preferences prefs)
        hit-u (get utils :event/hit)
        damage-u (get utils :event/damage)]
    (is (map? utils))
    (is (= #{:need/health :need/ammo :event/hit :event/kill :event/damage}
           (set (keys utils))))
    (is (approx-vec? (legacy-by :health) (get utils :need/health) 1e-12))
    (is (approx-vec? (legacy-by :ammo) (get utils :need/ammo) 1e-12))
    (is (= 2 (count hit-u)))
    (is (= 4 (count damage-u)))
    (is (approx? 0.0 (double (nth hit-u 0)) 1e-12))
    (is (approx? (legacy-event :hit) (double (nth hit-u 1)) 1e-12))
    (is (approx? (legacy-event :kill) (double (nth (get utils :event/kill) 1)) 1e-12))
    (is (approx-vec? [0.0 -1.0 -2.0 -3.0] damage-u 1e-12))
    (doseq [[mid p] prefs]
      (is (approx? 1.0 (reduce + 0.0 p) 1e-12) (str "normalized " mid))
      (is (every? #(>= (double %) 0.0) p))
      (is (= (count p) (:K (modality schema mid)))))
    (is (= :need/health (:id (first (:modalities schema)))))
    (is (> (double (get-in prefs [:event/kill 1]))
           (double (get-in prefs [:event/kill 0])))
        "positive kill utility raises present preference")
    (doseq [[mid p] prefs]
      (is (approx-vec? (mapv #(Math/log (max 1.0e-12 %)) p)
                       (get log-prefs mid) 1e-12)))
    (testing "legacy utilities/preferences remain vectors"
      (is (vector? legacy-u))
      (is (vector? (gr/preferences-from-needs legacy needs values
                                              (assoc opts :beta 2.0)))))
    (testing "invalid beta rejected"
      (is (thrown? Exception
                   (gr/preferences-from-needs
                    schema needs values {:beta -1.0}))))))

(deftest factored-action-model-validation-likelihoods-and-updates
  (let [schema (test-schema)
        m0 (factored-model)
        modalities (:modalities m0)
        S 2 A 2]
    (is (= 2 (:schema-version m0)))
    (is (= :factored (:mode m0)))
    (is (belief/factored-action-model? m0))
    (is (= (:modalities schema) modalities))
    (is (= #{:need/health :need/ammo :event/hit :event/kill :event/damage}
           (set (keys (:modality-counts m0)))))
    (doseq [mod modalities]
      (is (= (* A S (:K mod))
             (count (get-in m0 [:modality-counts (:id mod)])))))
    (is (= m0 (belief/validate-action-model m0)))
    (is (thrown? Exception
                 (belief/make-action-model
                  {:actions 1 :states 1
                   :outcome-schema (gr/make-outcome-schema
                                    [(need :health)] []
                                    {:threshold 0.05})}))
        "legacy flat schema is not accepted as factored input")
    (is (thrown? Exception
                 (belief/make-action-model
                  {:actions 1 :states 1
                   :modalities [{:id :m :type :categorical :K 2}
                                {:id :m :type :binary :K 2}]})))
    (is (thrown? Exception
                 (belief/make-action-model
                  {:actions 1 :states 1
                   :modalities [{:id :m :type :binary :K 3}]})))
    (is (thrown? Exception
                 (belief/make-action-model
                  {:actions 1 :states 1
                   :modalities [{:id :m :type :categorical :K 2
                                 :precision -1.0}]})))
    (let [obs {:need/health 2 :need/ammo 0
               :event/hit 1 :event/kill 1 :event/damage 2}
          m1 (belief/action-model-update m0 0 0 1 obs)
          m2 (belief/action-model-update m1 0 0 1 obs)]
      (is (= 2 (long (:observations m2))))
      (is (= 2.0 (get-in m2 [:transition-counts
                             (+ (* (+ (* 0 S) 0) S) 1)])))
      (doseq [mid [:need/health :need/ammo :event/hit :event/kill :event/damage]]
        (let [vecm (get-in m2 [:modality-counts mid])
              oc (get obs mid)]
          (is (= 2.0 (reduce + 0.0 vecm)))
          (is (= 2.0 (double (nth vecm (long oc)))))))
      (let [probs (belief/outcome-probs m2 0 0)
            health-probs (belief/modality-outcome-probs
                          m2 :need/health 0 0)
            likelihoods (belief/action-outcome-likelihood m2 0)
            expected-product (reduce * 1.0
                                     (for [mod modalities
                                           :let [mid (:id mod)
                                                 o (get obs mid)
                                                 p (nth (get probs mid) o)]]
                                       (double p)))]
        (is (map? probs))
        (is (= (set (keys probs)) (set (keys (belief/outcome-probs m0 0 0)))))
        (doseq [[mid p] probs]
          (is (approx? 1.0 (reduce + 0.0 p) 1e-12) (str "normalized " mid)))
        (is (= (vec health-probs) (vec (get probs :need/health))))
        (is (= (set (keys likelihoods)) (set (keys probs))))
        (is (approx? expected-product
                     (belief/factored-outcome-likelihood m2 0 0 obs)
                     1e-12))
        (is (approx? (/ 3.0 5.0) (nth health-probs 2) 1e-12)
            "Dirichlet predictive (prior+count)/(K*prior+sum counts)")
        (is (approx? (/ 1.0 5.0) (nth health-probs 0) 1e-12)))
      (is (thrown? Exception
                   (belief/action-model-update m1 0 0 1
                                               (dissoc obs :event/hit))))
      (is (thrown? Exception
                   (belief/action-model-update m1 0 0 1
                                               (assoc obs :event/hit 2))))
      (is (thrown? Exception
                   (belief/action-model-update m1 0 0 1
                                               (assoc obs :unknown 0))))
      (is (thrown? Exception
                   (belief/action-model-update m1 2 0 1 obs)))
      (is (= m2 (edn/read-string (pr-str m2))))
      (is (= (belief/validate-action-model
              (edn/read-string (pr-str m2))) m2))
      (is (= (belief/outcome-probs m2 0 0)
             (belief/outcome-probs (edn/read-string (pr-str m2)) 0 0))))
    (testing "forgetting, shock row discount and combine keep modalities independent"
      (let [m0f (belief/make-action-model
                 {:actions 1 :states 1 :outcome-schema schema
                  :prior 1.0 :forget 0.5})
            obs {:need/health 2 :need/ammo 1
                 :event/hit 1 :event/kill 0 :event/damage 0}
            m1 (belief/action-model-update m0f 0 0 0 obs)
            m2 (belief/action-model-update m1 0 0 0 obs)
            health (belief/modality-outcome-probs m2 :need/health 0 0)
            hit (belief/modality-outcome-probs m2 :event/hit 0 0)
            forgotten (belief/forget-action-model m2 0.5)
            shocked (belief/shock-discount-action-model-row m2 0.5 0 0)
            [comb status] (belief/combine-action-models m2 m2)
            total-health (reduce + 0.0 (get-in m2 [:modality-counts :need/health]))]
        (is (= :combined status))
        (is (= (mapv #(* 2.0 (double %))
                     (get-in m2 [:modality-counts :need/health]))
               (get-in comb [:modality-counts :need/health])))
        (is (approx? (/ 2.5 4.5) (nth health 2) 1e-12))
        (is (approx? (/ 2.5 3.5) (nth hit 1) 1e-12))
        (is (approx? (* 0.5 total-health)
                     (reduce + 0.0
                             (get-in forgotten [:modality-counts :need/health]))
                     1e-12))
        (is (= (get-in forgotten [:modality-counts])
               (get-in shocked [:modality-counts])))))))

(deftest factored-grounding-models-and-state-merge
  (let [schema (test-schema)
        reg0 (gr/make-state-registry {:max-active 4})
        [reg1 i0] (gr/ensure-state reg0 :a)
        [reg2 i1] (gr/ensure-state reg1 :b)
        [reg3 i2] (gr/ensure-state reg2 :c)
        m0 (gr/grounded-action-model
            reg3 {:actions 2 :outcome-schema schema
                  :prior 1.0 :forget 1.0})
        obs1 {:need/health 2 :need/ammo 1
              :event/hit 1 :event/kill 0 :event/damage 0}
        obs2 {:need/health 0 :need/ammo 1
              :event/hit 1 :event/kill 1 :event/damage 1}
        [m1 reg4] (gr/learn-grounded-transition
                   m0 reg3 {:state :a :next-state :b :action 0 :outcome obs1})
        [m2 reg5] (gr/learn-grounded-transition
                   m1 reg4 {:state :c :next-state :b :action 0 :outcome obs2})
        [merged reg6] (gr/merge-states m2 reg5 :a :c)
        k-mid (fn [mid] (:K (modality schema mid)))
        row (fn [model mid a s]
              (let [K (k-mid mid)
                    S (long (:states model))
                    base (* (+ (* a S) s) K)]
                (subvec (get-in model [:modality-counts mid])
                        base (+ base K))))
        tidx (fn [a s t] (+ (* (+ (* a 4) s) 4) t))]
    (is (= [0 1 2] [i0 i1 i2]))
    (is (= 2 (:schema-version m0)))
    (is (= (:modalities m0) (:modalities m2)))
    (is (= [0 1 2] (:active-state-indices m0)))
    (is (nil? (gr/state-index reg6 :c)))
    (is (= (:modalities m0) (:modalities merged)))
    (is (= [1.0 0.0 1.0] (row merged :need/health 0 0))
        "health survivor keeps obs1 gain plus retired obs2 loss")
    (is (approx? 2.0 (reduce + 0.0 (row merged :event/hit 0 0)) 1e-12))
    (is (= [1.0 1.0] (row merged :event/kill 0 0)))
    (is (= [1.0 1.0 0.0 0.0] (row merged :event/damage 0 0)))
    (is (every? zero? (row merged :need/health 0 2)))
    (is (= merged (edn/read-string (pr-str merged))))
    (is (= merged (belief/validate-action-model
                   (edn/read-string (pr-str merged)))))
    (is (= 2.0 (double (get (:transition-counts merged) (tidx 0 0 1) 0.0))))
    (is (zero? (double (get (:transition-counts merged) (tidx 0 2 1) 0.0))))))

(defn- deterministic-factored-model [action-outcomes]
  (let [schema (gr/make-outcome-schema
                [(need :health)] [:hit]
                {:factored? true :threshold 0.05})
        m0 (belief/make-action-model
            {:actions (count action-outcomes) :states 1
             :modalities (:modalities schema)
             :prior 0.0001 :forget 1.0})]
    (assoc m0
           :modality-counts
           (into {}
                 (for [mod (:modalities schema)
                       :let [mid (:id mod) K (:K mod)]]
                   [mid (vec (mapcat (fn [a]
                                       (assoc (vec (repeat K 0.0))
                                              (long (get-in action-outcomes [a mid]))
                                              1000.0))
                                     (range (count action-outcomes))))]))
           :transition-counts (vec (repeat (count action-outcomes) 1000.0))
           :observations 1000)))

(defn- simple-factored-model []
  (deterministic-factored-model
   [{:need/health 2 :event/hit 0}
    {:need/health 0 :event/hit 1}]))

(defn- static-prefs [health-log hit-log]
  {:need/health (vec health-log)
   :event/hit (vec hit-log)})

(deftest factored-efe-additive-terms-weights-and-signs
  (let [model (simple-factored-model)
        prefs (static-prefs [-10.0 -10.0 0.0] [-5.0 0.0])
        base {:state 0 :preferences prefs :horizon 2
              :gamma 0.9 :costs [0.0 0.0]}
        s0 (efe/step-efe model 0 [1.0] prefs {})
        s1 (efe/step-efe model 1 [1.0] prefs {})
        terms0 (:terms s0)
        terms1 (:terms s1)
        mt0 (:modality-terms s0)]
    (is (= #{:need/health :event/hit} (set (keys mt0))))
    (is (map? (:outcome-dist s0)))
    (is (= #{:need/health :event/hit} (set (keys (:outcome-dist s0)))))
    (is (= 2 (count (:outcome-likelihood s0))))
    (doseq [[_mid t] mt0]
      (is (= 1.0 (double (:weight t)))))
    (is (approx? (reduce + 0.0 (map :expected-utility (vals mt0)))
                 (:expected-utility terms0) 1e-10))
    (is (approx? (reduce + 0.0 (map :pragmatic (vals mt0)))
                 (:pragmatic-cost terms0) 1e-10))
    (is (approx? (reduce + 0.0 (map :risk (vals mt0)))
                 (:risk terms0) 1e-10))
    (is (approx? (reduce + 0.0 (map :ambiguity (vals mt0)))
                 (:ambiguity terms0) 1e-10))
    (is (approx? (reduce + 0.0 (map :info-gain (vals mt0)))
                 (:info-gain terms0) 1e-10))
    (is (approx? (reduce + 0.0 (map :parameter-novelty (vals mt0)))
                 (:parameter-novelty terms0) 1e-10))
    (is (approx? (- (double (:expected-utility terms0)))
                 (double (:pragmatic-cost terms0)) 1e-10))
    (is (approx? (+ (double (:kl terms0)) (double (:entropy terms0)))
                 (double (:pragmatic-cost terms0)) 1e-10))
    (is (approx? (:risk terms0) (:kl terms0) 1e-12))
    (is (approx? (+ (double (:risk terms0)) (double (:ambiguity terms0)))
                 (double (:efe terms0)) 1e-10))
    (is (approx? (- (double (:pragmatic-cost terms0))
                    (double (:info-gain terms0)))
                 (double (:efe terms0)) 1e-10))
    (is (> (double (:parameter-novelty terms0)) 0.0))
    (is (approx? (+ (double (:efe terms0))
                    (- (double (:parameter-novelty terms0))))
                 (double (:total-efe terms0)) 1e-10)
        "parameter novelty enters total EFE as an epistemic bonus")
    (is (approx? 0.0 (double (:ambiguity terms0)) 1e-3))
    (is (approx? 0.0 (double (:info-gain terms0)) 1e-9))
    (is (> (double (:risk terms0)) 0.0))
    (let [wopts (assoc base :modality-weights {:need/health 2.0
                                               :event/hit 0.5})
          w0 (efe/step-efe model 0 [1.0] prefs wopts)
          wmt (:modality-terms w0)
          wterms (:terms w0)]
      (is (= 2.0 (double (get-in wmt [:need/health :weight]))))
      (is (= 0.5 (double (get-in wmt [:event/hit :weight]))))
      (is (approx? (+ (* 2.0 (double (get-in mt0 [:need/health :expected-utility])))
                      (* 0.5 (double (get-in mt0 [:event/hit :expected-utility]))))
                   (double (:expected-utility wterms)) 1e-10))
      (is (approx? (+ (* 2.0 (double (get-in mt0 [:need/health :risk])))
                      (* 0.5 (double (get-in mt0 [:event/hit :risk]))))
                   (double (:risk wterms)) 1e-10))
      (is (thrown? Exception
                   (efe/step-efe model 0 [1.0] prefs
                                 (assoc base :modality-weights
                                        {:need/health -1.0}))))
      (is (thrown? Exception
                   (efe/step-efe model 0 [1.0] prefs
                                 (assoc base :modality-weights
                                        {:unknown 1.0})))))
    (testing "weights flip action preference across modalities"
      (let [health-win (efe/rollout model base)
            hit-win (efe/rollout model (assoc base :modality-weights
                                              {:need/health 0.05
                                               :event/hit 5.0}))]
        (is (= 0 (:chosen health-win))
            "health gain action preferred when health weighted")
        (is (= 1 (:chosen hit-win))
            "hit action preferred when event modality weighted")))
    (is (approx? 0.0 (double (:ambiguity terms1)) 1e-3))))

(defn- informative-factored-model []
  (let [schema (gr/make-outcome-schema
                [(need :health)] [:hit]
                {:factored? true :threshold 0.05})
        m0 (belief/make-action-model
            {:actions 2 :states 2 :modalities (:modalities schema)
             :prior 0.0001 :forget 1.0})
        health-counts (vec (for [a (range 2) s (range 2) o (range 3)]
                             (* 1000.0
                                (cond
                                  (and (= a 1) (= s 0)) (if (= o 0) 1.0 0.0)
                                  (and (= a 1) (= s 1)) (if (= o 2) 1.0 0.0)
                                  :else (if (= o 1) 1.0 0.0)))))
        hit-counts (vec (for [a (range 2) s (range 2) o (range 2)]
                          (* 1000.0
                             (cond
                               (and (= a 1) (= s 0)) (if (= o 0) 1.0 0.0)
                               (and (= a 1) (= s 1)) (if (= o 1) 1.0 0.0)
                               :else (if (= o 0) 1.0 0.0)))))]
    (assoc m0
           :modality-counts {:need/health health-counts
                             :event/hit hit-counts}
           :transition-counts (vec (repeat (* 2 2 2) 0.0))
           :observations 1000)))

(deftest factored-efe-information-gain-and-rollout
  (let [model (informative-factored-model)
        prefs (static-prefs [0.0 0.0 0.0] [0.0 0.0])
        opts {:state-belief [0.5 0.5] :preferences prefs
              :horizon 2 :gamma 0.9 :costs [0.0 0.0] :open-loop? true}
        uniform (efe/rollout model opts)
        s0 (efe/step-efe model 0 [0.5 0.5] prefs {})
        s1 (efe/step-efe model 1 [0.5 0.5] prefs {})]
    (is (> (double (get-in s1 [:terms :info-gain])) 0.0))
    (is (> (double (get-in s1 [:terms :info-gain]))
           (double (get-in s0 [:terms :info-gain]))))
    (is (approx? (reduce + 0.0 (map :info-gain
                                    (vals (:modality-terms s1))))
                 (double (get-in s1 [:terms :info-gain])) 1e-10))
    (is (approx? (+ (double (get-in s1 [:terms :risk]))
                    (double (get-in s1 [:terms :ambiguity])))
                 (double (get-in s1 [:terms :efe])) 1e-10))
    (is (= 1 (:chosen uniform))
        "informative modality action has lower EFE under equal preferences")
    (is (= 2 (count (:step-terms (get-in uniform [:candidate-scores 1])))))
    (is (map? (:outcome-dist (get-in uniform [:candidate-scores 1 :trace 0]))))
    (is (thrown? Exception
                 (efe/rollout model (assoc opts :preferences {:need/health [0.0]})))
        "missing/ill-sized modality preferences rejected")
    (is (thrown? Exception
                 (efe/rollout model (assoc opts :preferences
                                           {:need/health [0 0 0]
                                            :event/hit [0 0]
                                            :extra [0]})))
        "unknown preference modality rejected")
    (is (thrown? Exception
                 (efe/step-efe model 0 [0.5 0.5]
                               (static-prefs [0.0 0.0] [0.0 0.0]) {})))))

(defn- depth-model []
  (let [schema (gr/make-outcome-schema
                [(need :health)] []
                {:factored? true :threshold 0.05})
        m0 (belief/make-action-model
            {:actions 2 :states 2 :modalities (:modalities schema)
             :prior 0.0001 :forget 1.0})
        health-counts (vec (for [a (range 2) s (range 2) o (range 3)]
                             (* 1000.0
                                (if (= s 0)
                                  (if (= o 0) 1.0 0.0)
                                  (if (= o 2) 1.0 0.0)))))
        transition-counts (vec (for [a (range 2) s (range 2) sp (range 2)]
                                 (* 1000.0
                                    (cond
                                      (and (= s 0) (= a 0) (= sp 0)) 1.0
                                      (and (= s 0) (= a 1) (= sp 1)) 1.0
                                      (and (= s 1) (= sp 1)) 1.0
                                      :else 0.0))))]
    (assoc m0
           :modality-counts {:need/health health-counts}
           :transition-counts transition-counts
           :observations 1000)))

(deftest dynamic-per-depth-and-per-modality-preference-providers
  (let [model (depth-model)
        prefs-depth (fn [depth]
                      (if (< (long depth) 1)
                        {:need/health [5.0 0.0 0.0]}
                        {:need/health [0.0 0.0 5.0]}))
        calls (atom [])
        provider (fn [ctx]
                   (swap! calls conj (select-keys ctx [:depth :action :horizon
                                                       :gamma :state-belief
                                                       :next-state-belief]))
                   (prefs-depth (:depth ctx)))
        roll (efe/rollout model {:state-belief [1.0 0.0]
                                 :preferences-fn provider
                                 :horizon 2 :gamma 0.9
                                 :costs [0.0 0.0]})
        frozen (efe/rollout model {:state-belief [1.0 0.0]
                                   :preferences (prefs-depth 0)
                                   :horizon 2 :gamma 0.9
                                   :costs [0.0 0.0]})]
    (is (= 1 (:chosen roll))
        "depth-1 preference for state-1 outcome makes action 1 optimal")
    (is (= 0 (:chosen frozen))
        "frozen step-0 preference would choose staying action")
    (is (= #{0 1} (set (map :depth @calls))))
    (is (every? #(contains? % :action) @calls))
    (is (every? #(contains? % :horizon) @calls))
    (is (every? #(contains? % :gamma) @calls))
    (is (every? #(= 2 (count (:state-belief %))) @calls))
    (is (every? #(= 2 (count (:next-state-belief %))) @calls))
    (testing "per-modality dynamic providers override static modality only"
      (let [fm (simple-factored-model)
            static (static-prefs [5.0 0.0 0.0] [0.0 0.0])
            seen (atom [])
            provider (fn [ctx]
                       (swap! seen conj (:depth ctx))
                       (if (< (long (:depth ctx)) 1)
                         [10.0 0.0]
                         [0.0 10.0]))
            r2 (efe/rollout fm {:state 0 :preferences static
                                :modality-preferences-fns
                                {:event/hit provider}
                                :horizon 2 :gamma 0.9
                                :costs [0.0 0.0]})
            without-provider
            (efe/rollout fm {:state 0 :preferences static
                             :horizon 2 :gamma 0.9 :costs [0.0 0.0]})]
        (is (seq @seen))
        (is (= #{0 1} (set @seen)))
        (is (= 1 (:chosen without-provider)))
        (is (= 0 (:chosen r2))
            "dynamic event provider flips action choice")
        (is (thrown? Exception
                     (efe/rollout fm {:state 0 :preferences static
                                      :modality-preferences-fns
                                      {:unknown (fn [_] [0.0 0.0])}
                                      :horizon 2})))
        (is (thrown? Exception
                     (efe/rollout fm {:state 0 :preferences static
                                      :modality-preferences-fns
                                      {:event/hit (fn [_] [0.0])}
                                      :horizon 2})))))
    (testing "state-dependent provider sees predicted next-state belief"
      (let [im (informative-factored-model)
            seen (atom [])
            provider (fn [ctx]
                       (swap! seen conj (:next-state-belief ctx))
                       [0.0 0.0 0.0])
            pref-map (static-prefs [0.0 0.0 0.0] [0.0 0.0])]
        (efe/step-efe im 1 [1.0 0.0] pref-map
                      {:modality-preferences-fns {:need/health provider}})
        (is (seq @seen))
        (is (every? #(= 2 (count %)) @seen))
        (is (every? #(approx? 1.0 (reduce + 0.0 %) 1e-9) @seen))))
    (testing "missing static modality without provider fails"
      (let [fm (simple-factored-model)]
        (is (thrown? Exception
                     (efe/step-efe fm 0 [1.0]
                                   {:need/health [0.0 0.0 5.0]} {})))))))

(deftest prepared-cache-factored-and-legacy-parity
  (let [m0 (factored-model)
        prep0 (efe/prepare-model m0)
        prep0b (efe/prepare-model m0)
        obs {:need/health 2 :need/ammo 0
             :event/hit 1 :event/kill 1 :event/damage 2}
        m1 (belief/action-model-update m0 0 0 1 obs)
        prep1 (efe/prepare-model m1)]
    (is (= 2 (:schema-version prep0)))
    (is (= :factored (:mode prep0)))
    (is (identical? prep0 prep0b))
    (is (= (:modalities m0) (:modalities prep0)))
    (is (= (set (keys (:modality-outcome-likelihoods prep0)))
           (set (map :id (:modalities m0)))))
    (is (= (get-in prep1 [:modality-outcome-likelihoods :need/health 0 0])
           (vec (belief/modality-outcome-probs m1 :need/health 0 0))))
    (is (= (get-in prep1 [:modality-outcome-likelihoods :event/hit 0 0])
           (vec (belief/modality-outcome-probs m1 :event/hit 0 0))))
    (is (= (get-in prep1 [:transition-rows 0 0])
           (belief/transition-row m1 0 0)))
    (is (identical? (get-in prep0 [:transition-rows 1])
                    (get-in prep1 [:transition-rows 1])))
    (is (identical? (get-in prep0 [:modality-outcome-likelihoods
                                   :need/ammo 0 1])
                    (get-in prep1 [:modality-outcome-likelihoods
                                   :need/ammo 0 1])))
    (is (not (identical? (get-in prep0 [:modality-outcome-likelihoods
                                        :need/health 0 0])
                         (get-in prep1 [:modality-outcome-likelihoods
                                        :need/health 0 0]))))
    (testing "legacy prepared model shape and cache remain bit-compatible"
      (let [lm (belief/make-action-model
                {:actions 2 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
            lp (efe/prepare-model lm)]
        (is (= 1 (:schema-version lp)))
        (is (not (contains? lp :modalities)))
        (is (= 2 (:outcomes lp)))
        (is (= 2 (count (:outcome-likelihoods lp))))
        (is (= (vec (belief/outcome-probs lm 0 0))
               (get-in lp [:outcome-likelihoods 0 0])))))))

(deftest runtime-factored-grounding-and-efe-path
  (let [base ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        need {:id :energy :setpoint 1.0 :range [0.0 1.0]
              :weight 1.0 :exponent 1.0 :floor 0.0}
        schema (gr/make-outcome-schema [need] [] {:factored? true :threshold 0.05})
        am (belief/make-action-model
            {:actions 2 :states 2 :outcome-schema schema
             :prior 1.0 :forget 0.99})
        opts (-> base
                 (assoc :initial
                        (assoc (:initial base) :regions
                               (assoc-in (get-in base [:initial :regions])
                                         [:action-model] am)))
                 (assoc-in [:config :needs] [need])
                 (assoc-in [:config :preferences]
                           {:need/energy [0.0 0.0 1.0]})
                 (assoc-in [:config :grounding]
                           {:max-active 4 :threshold 0.05
                            :outcome-schema schema
                            :state-fn (fn [ctx]
                                        (get-in ctx [:env-observation :decision-state]))}))
        r0 (rt/make-runtime opts)
        r1 (rt/step r0)
        r2 (rt/step r1)]
    (is (map? (get-in r2 [:grounding :last-grounded :outcome])))
    (is (contains? (get-in r2 [:grounding :last-grounded :outcome])
                   :need/energy))
    (is (pos? (long (get-in r2 [:regions :action-model :observations]))))
    (is (= (:modalities schema)
           (get-in r2 [:regions :action-model :modalities])))))

(deftest runtime-forwards-factored-outcome-schema-options
  (let [base ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        opts (assoc-in base [:config :grounding]
                       {:factored? true :threshold 0.05 :events [:hit]
                        :modality-weights {:event/hit 2.5}})
        r0 (rt/make-runtime opts)
        schema (get-in r0 [:grounding :outcome-schema])
        hit (first (filter #(= :event/hit (:id %)) (:modalities schema)))]
    (is (gr/factored-schema? schema)
        "runtime constructs a factored schema when requested")
    (is (= 2.5 (double (:precision hit)))
        "runtime forwards modality weights into the default schema"))
  (testing "hierarchy accepts factored schema through the shared core"
    (let [base ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
          opts (-> base
                   (assoc-in [:config :grounding]
                             {:factored? true :events [:hit]})
                   (assoc-in [:config :hierarchy] {:enabled? true}))
          r0 (rt/make-runtime opts)]
      (is (= :factored
             (get-in r0 [:hierarchy :levels 0 :semimarkov :mode])))
      (is (= (mapv :id (get-in r0 [:grounding :outcome-schema :modalities]))
             (mapv :id (get-in r0 [:hierarchy :levels 0 :semimarkov
                                  :modalities])))))))

(deftest factored-schema-connects-hierarchy-and-semimarkov
  (let [schema (test-schema)
        pref (var-get (resolve 'holon.agent.hierarchy-runtime/prefs-for))]
    (is (map? (hlevels/encode-outcome
               {:outcome-schema schema}
               {:need-deltas {:health 0.2} :events []})))
    (is (sm/factored? (sm/make-model {:outcome-schema schema})))
    (is (= :factored
           (get-in (hlevels/level0
                    {:outcome-schema schema
                     :registry (gr/make-state-registry {:max-active 4})
                     :actions 2}
                    {})
                   [:semimarkov :mode])))
    (let [prefs (pref nil {:config {:needs [(need :health)]}
                           :grounding {:outcome-schema schema}
                           :next-need-values {:health 0.8}})]
      (is (map? prefs))
      (is (= (set (map :id (:modalities schema))) (set (keys prefs)))))
    (testing "factored planning preferences validate and default"
      (let [sm-model (sm/make-model {:outcome-schema schema})
            full {:need/health [0.0 0.0 1.0]
                  :need/ammo [0.0 0.0 1.0]
                  :event/hit [0.0 1.0]
                  :event/kill [0.0 1.0]
                  :event/damage [0.0 0.0 0.0 1.0]}]
        (is (= (set (map :id (:modalities schema)))
               (set (keys (hmodel/planning-preferences
                           {:preferences full} sm-model)))))
        (is (map? (hmodel/planning-preferences {} sm-model)))
        (is (thrown? Exception
                     (hmodel/factored-preferences
                      {:need/health [0.0 0.0 1.0]} (:modalities schema))))))))


(deftest signed-reward-modality-roundtrip
  (let [schema (gr/make-outcome-schema
                [] [] {:factored? true
                       :reward {:id :external :bin-edges [-0.001 0.001]}})
        negative (gr/encode-observation-outcome schema {:reward -5.0})
        neutral (gr/encode-observation-outcome schema {:reward 0.0})
        positive (gr/encode-observation-outcome schema {:reward 5.0})
        model0 (belief/make-action-model
                {:actions 2 :states 2 :outcome-schema schema
                 :prior 1.0 :forget 1.0})
        model (-> model0
                  (belief/action-model-update 0 0 1 positive)
                  (belief/action-model-update 1 0 1 negative))
        prefs (gr/preferences-from-needs
               schema [] {} {:outcome-utilities {:reward/external [-2.0 0.0 2.0]}})
        good (efe/select-action
          model {:state 0 :preferences (gr/log-preferences prefs) :horizon 2})
        flipped (efe/select-action
                 model {:state 0 :preferences {:reward/external [2.0 0.0 -2.0]}
                        :horizon 2})
        sm0 (-> (sm/make-model {:outcome-schema schema :states [:a :b]
                                :prior 1.0 :forget 1.0})
                (sm/set-local-options :a [:b])
                (sm/set-local-options :b [:a]))
        sm1 (sm/observe-option sm0 :a (sm/stay-option-id :a) :a positive 1)
        sm2 (sm/observe-option sm1 :a (sm/reach-option-id :a :b) :b negative 2)
        merged (sm/merge-models sm1 sm2)
        restored (sm/validate-model (edn/read-string (pr-str merged)))]
    (is (= :reward/external (first (map :id (:modalities schema))))
        "reward is a first-class factored modality")
    (is (= 0 (:reward/external negative)))
    (is (= 1 (:reward/external neutral)))
    (is (= 2 (:reward/external positive)))
    (is (= 1.0 (get-in model [:modality-counts :reward/external 2]))
        "positive reward increments the positive outcome bin")
    (is (= 1.0 (get-in model [:modality-counts :reward/external 6]))
        "negative reward increments the negative outcome bin")
    (is (= 0 (:action good)))
    (is (= 1 (:action flipped))
        "reversing reward preferences reverses EFE action selection")
    (is (= #{:reward/external} (set (keys (sm/outcome-probs
                                            sm2 :a (sm/stay-option-id :a)))))
        "semi-Markov likelihoods preserve the reward modality")
    (is (= merged restored)
        "semi-Markov reward counts survive merge and snapshot restore")))

(deftest corrupt-counts-are-rejected-before-planning
  (let [model (belief/make-action-model
               {:actions 2 :states 3 :prior 1.0 :forget 1.0
                :modalities [{:id :seen :type :binary :K 2}]})
        reject? (fn [bad] (try (efe/prepare-model bad) false
                               (catch Exception e
                                 (= :invalid-action-model (:error (ex-data e))))))]
    (is (map? (efe/prepare-model model)))
    (doseq [value [-1.0 Double/NaN]]
      (is (reject? (belief/reset-prepared-cache
                    (assoc-in model [:transition-counts 4] value))))
      (is (reject? (belief/reset-prepared-cache
                    (assoc-in model [:modality-counts :seen 1] value)))))))
