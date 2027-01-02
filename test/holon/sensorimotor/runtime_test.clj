(ns holon.sensorimotor.runtime-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.attention :as attention]
            [holon.agent.consolidation :as consolidation]
            [holon.agent.credit :as credit]
            [holon.agent.decision :as decision]
            [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.agent.goals :as goals]
            [holon.agent.grounding :as grounding]
            [holon.agent.emission :as emission]
            [holon.agent.inference-model :as inference-model]
            [holon.region.belief :as belief]
            [holon.agent.habitual :as habitual]
            [holon.agent.skill :as skill]
            [holon.agent.hierarchical-inference :as hinf]
            [holon.agent.graph :as graph]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-runtime :as hierarchy-runtime]
            [holon.agent.state :as agent-state]
            [holon.agent.working-context :as working-context]
            [holon.columns.atlas :as atlas]
            [holon.columns.checkpoint :as ck]
            [holon.columns.models :as models]
            [holon.columns.spatial-pooler :as sp]
            [holon.rng :as rng]
            [holon.columns.temporal-memory :as tm]
            [holon.region.checkpoint :as rcp]
            [holon.region.decision :as region-decision]
            [holon.region.state :as rst]
            [holon.scope.runtime :as srt]
            [holon.telemetry :as telemetry]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensory :as sensory]
            [holon.sensory.audio :as audio]
            [holon.sensory.binaural :as binaural]
            [holon.sensory.network :as network]
            [holon.sensory.visual :as visual]
            [holon.spatial.online :as online]
            [holon.store :as store]))

(defn- slice-frame [kind]
  (vec (for [y (range 4) x (range 4)]
         (case kind
           :a 0.2
           :b (if (< y 2) 0.9 0.1)))))

(defn- slice-pipeline []
  (sensory/make-pipeline
   [{:id :cam :adapter (visual/adapter {:width 4 :height 4 :grid [2 2]
                                        :buckets 4 :event-threshold 1.0})}]))

(defn- cols-for [space frame]
  (let [[_ obs] (sensory/pipeline-observe (slice-pipeline) {:cam (slice-frame frame)})
        sm-obs (sm/encode-observation obs {})]
    (sensory/observation->features (:sensory sm-obs) space)))

(defn- synthetic-opts []
  (let [space (let [[_ obs] (sensory/pipeline-observe (slice-pipeline)
                                                      {:cam (slice-frame :a)})]
                (holon.agent.features/make-space
                 (sensory/observation->feature-blocks obs)))
        nf (long (:n space))
        cols-a (cols-for space :a)
        cols-b (cols-for space :b)
        as (sm/action-space [{:id :act :actions 2}])
        desc (sm/feature-space-descriptor
              [{:id :htm :width 16 :modality :htm}
               {:id :region :width 4 :modality :region}
               {:id :drive :width 1 :kind :scalar :modality :drive}])
        sp0 (sp/make-sp {:column-dimensions [16] :input-size nf
                         :activation-level 0.25
                         :ff-potential-radius 1.0 :ff-init-frac 0.5
                         :proximal {:stimulus-threshold 2 :learn-threshold 2}})
        tm0 (tm/sequence-memory
             {:column-count 16 :cells-per-column 1
              :min-threshold 4 :activation-threshold 4
              :reduced-basal-threshold 4 :sample-size 4
              :initial-permanence 0.5 :connected-permanence 0.6
              :permanence-increment 0.1 :permanence-decrement 0.02
              :basal-predicted-segment-decrement 0.05
              :apical-input-size 0 :action-input-size (:n as) :seed 42})
        c-a :col:0 c-b :col:1
        cnt {:channel-id :reward :type :count :K 1
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:lo 0 :hi :inf}]}
        bin {:channel-id :seen :type :binary :K 2
             :prior {:alpha 1.0 :beta 1.0}
             :support-bins [{:outcome 0} {:outcome 1}]}
        rs0 (rst/make-state
             {:seed 101
              :initial-columns [{:id c-a :atom :frame-a :slice (vec cols-a)}
                                {:id c-b :atom :frame-b :slice (vec cols-b)}]
              :initial-regions
              [{:id :region:0 :members [c-a c-b]
                :channels {:reward cnt :seen bin}}]
              :action-model {:actions 2 :states 2 :outcomes 2
                             :prior 1.0 :forget 0.99}})
        pretrain [{:action-transition {:action 0 :state 0 :next-state 1 :outcome 1}}
                  {:action-transition {:action 0 :state 1 :next-state 0 :outcome 1}}
                  {:action-transition {:action 1 :state 0 :next-state 0 :outcome 0}}
                  {:action-transition {:action 1 :state 1 :next-state 1 :outcome 0}}]
        rs-pre (reduce rst/commit rs0 pretrain)
        scope-opts {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
        lat-cfg {:channels 1 :decays [0.5 0.93] :forget 0.98
                 :level-discount 0.95 :prior-weight 1.0
                 :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                         :parent-same 0.05 :parent-cross 0.002
                         :neighbor-same 0.08 :neighbor-cross 0.001}
                 :scale-split [0.6 0.4] :max-branching 0.95
                 :action-count 2 :action-forget 0.9 :action-prior-weight 1.0}
        scope0 (srt/make-runtime scope-opts lat-cfg)
        arb0 (reduce arbiter/add-candidate
                     (arbiter/make-arbiter {:feature-width (:n desc)
                                            :prior-var 0.04 :sigma2 0.02
                                            :forget 0.99 :explore :greedy
                                            :tau 1.0 :seed 7})
                     [0 1])
        hab0 (habitual/make-habitual {:actions 2 :n-inputs (:n desc)
                                      :alpha 0.2 :eta 0.2 :gamma 0.9})
        env {:initial {:state 0}
             :observe (fn [{:keys [state]}]
                        {:inputs {:cam (slice-frame (if (zero? (long state)) :a :b))}
                         :needs {:energy 0.5}
                         :drives {:drive 0.8}
                         :attention {:focus []}
                         :decision-state (long state)})
             :step (fn [env {:keys [action]}]
                     (let [s (long (:state env))
                           a (long action)
                           next-state (if (zero? a) (if (zero? s) 1 0) (if (zero? s) 0 1))
                           reward (if (zero? a) 1.0 -0.2)
                           outcome (if (zero? a) 1 0)]
                       {:env (assoc env :state next-state)
                        :reward reward
                        :terminal? false
                        :outcome outcome
                        :drive-reduction (if (zero? a) 0.3 -0.1)
                        :transition {:action a :state s :next-state next-state
                                     :outcome outcome :reward reward}}))}
        cfg {:learn? true
             :preferences [0.0 2.0]
             :combine {:selection-mode :argmax}
             :efe-opts {:horizon 2 :gamma 0.9 :costs [0.0 0.5]}
             :scope-observation-fn
             (fn [ctx] (double-array [(max 0.0 (double (or (:last-reward ctx) 0.0)))]))
             :regions-event-fn
             (fn [ctx]
               (let [s (long (get-in ctx [:env :state] 0))
                     r (double (or (:last-reward ctx) 0.0))]
                 {:observations [{:entity-id (if (zero? s) :col:0 :col:1)
                                  :features (vec (:features ctx)) :value 1.0}]
                  :channels {:reward (max 0.0 r)
                             :seen (if (>= r 0.0) 1 0)}}))}]
    {:adapters [{:id :cam :adapter (visual/adapter {:width 4 :height 4
                                                    :grid [2 2] :buckets 4
                                                    :event-threshold 1.0})}]
     :env env
     :action-space as
     :feature-space space
     :descriptor desc
     :config cfg
     :initial {:htm tm0
               :spatial-pooler sp0
               :scope scope0
               :regions rs-pre
               :decision {:head (region-decision/make-head {:option-values [0.0 0.0]})
                          :selection nil :efe nil :action nil}
               :habitual hab0
               :attention (attention/make-attention [:htm :region :action
                                                      :drive :reward] {})
               :credit (credit/make-credit {})
               :arbiter arb0}}))

(defn- runtime-key [rt-state]
  (let [tm-enc (ck/encode-tm (:htm rt-state))
        sp-enc (sp/encode-sp (:spatial-pooler rt-state))
        sc (:scope rt-state)
        m (:model sc)
        zero (holon.lattice.model/action-transition m 0)]
    {:observation (agent-state/encode (:observation rt-state))
     :decision (agent-state/encode (:decision rt-state))
     :telemetry (:telemetry rt-state)
     :habitual (:habitual rt-state)
     :habitual-pending (:habitual-pending rt-state)
     :attention (:attention rt-state)
     :credit (:credit rt-state)
     :regions (rcp/encode (rcp/checkpoint (:regions rt-state)))
     :tm [(:meta tm-enc) (vec (:data tm-enc))]
     :sp [(:meta sp-enc) (vec (:data sp-enc))]
     :scope {:observations (get-in sc [:scope :observations])
             :fine (get-in sc [:scope :fine :count])
             :coarse (get-in sc [:scope :coarse :count])
             :model {:bin (:bin m) :index (:index m)
                     :node-ids (mapv :id (:nodes m))
                     :rates-0 (into {} (for [[k v] zero] [k (vec v)]))}}
     :env (:env rt-state)
     :prev-action (:prev-action rt-state)
     :last-reward (:last-reward rt-state)
     :pending-transition (:pending-transition rt-state)
     :pipeline-step (get-in rt-state [:pipeline :step])
     :pipeline-state (mapv #(get-in % [:instance :state]) (:sensors (:pipeline rt-state)))
     :need-values (:need-values rt-state)
     :prev-need-values (:prev-need-values rt-state)
     :drive-features (:drive-features rt-state)
     :agenda (:agenda rt-state)
     :curiosity (:curiosity rt-state)
     :curiosity-bonus (:curiosity-bonus rt-state)
     :grounding (:grounding rt-state)
     :skill (:skill rt-state)
     :credit-channels (:credit-channels rt-state)
     :credit-reward (:credit-reward rt-state)}))

(deftest the-runtime-requires-each-namespace-once
  (let [ns-form (read-string (slurp "src/holon/sensorimotor/runtime.clj"))
        required (for [part ns-form :when (and (seq? part) (= :require (first part)))
                       [name] (rest part)]
                   name)]
    (is (< 20 (count required)))
    (is (= (distinct required) required))))

(deftest scope-preserves-negative-reward
  (let [opts (update-in (synthetic-opts) [:env :step]
                        (fn [step-fn]
                          (fn [e action]
                            (assoc (step-fn e action) :reward -0.7))))
        opts (update opts :config dissoc :scope-observation-fn)
        opts (assoc-in opts [:initial :scope]
                       (srt/make-runtime
                        {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
                        {:channels 2 :decays [0.5 0.93] :forget 0.98
                         :level-discount 0.95 :prior-weight 1.0 :action-count 2
                         :action-forget 0.9 :action-prior-weight 1.0}))
        seen (atom nil)
        original srt/observe!]
    (with-redefs [srt/observe!
                  (fn [runtime bits observation opts]
                    (reset! seen (aget ^doubles observation 1))
                    (original runtime bits observation opts))]
      (rt/advance (rt/make-runtime opts) 2))
    (is (= 0.7 @seen))))

(deftest single-channel-scope-retains-signed-reward-metadata
  (let [opts (update-in (synthetic-opts) [:env :step]
                        (fn [step-fn]
                          (fn [e action]
                            (assoc (step-fn e action) :reward -0.7))))
        opts (update opts :config dissoc :scope-observation-fn)
        result (rt/advance (rt/make-runtime opts) 2)]
    (is (= -0.7 (get-in result [:stage-info :scope :signed-reward])))))

(deftest configured-credit-scales-online-habitual-learning
  (let [opts (update-in (synthetic-opts) [:env :step]
                        (fn [step-fn]
                          (fn [e action]
                            (assoc (step-fn e action)
                                   :reward -1.0 :drive-reduction 0.0))))
        opts (assoc opts :config
                    (merge (:config opts)
                           {:credit {:w-env 0.5 :w-drive 0.0 :w-curiosity 0.0}
                            :curiosity {}}))
        result (rt/advance (rt/make-runtime opts) 2)]
    (is (some? (:credit result)))
    (is (some? (:curiosity result)))
    (is (< (Math/abs (double (:last-td (:habitual result)))) 1.0))))

(deftest optional-arbiter-and-skill-close-fusion-and-learning-loops
  (let [opts (assoc-in (synthetic-opts) [:initial :regions :action-model :forget] 1.0)
        opts (assoc opts :config
                    (merge (:config opts)
                           {:credit {:w-env 0.5 :w-drive 0.0 :w-curiosity 0.0}
                            :curiosity {}
                            :arbiter {:feature-width 64 :prior-var 0.04
                                      :sigma2 0.01 :explore :greedy :tau 1.0}
                            :skill {:width 64 :actions 2 :mode :lags :horizon 1}}))
        trained (reduce (fn [sk [action reward]]
                          (skill/observe! sk [0] action reward))
                        (skill/make-skill 64 2 {:mode :lags :horizon 1})
                        [[0 1.0] [1 0.0]])
        opts (assoc-in opts [:config :skill-state] {:default trained})
        seen (atom nil)
        original decision/decide
        result (with-redefs [decision/decide
                             (fn [call-opts]
                               (reset! seen call-opts)
                               (original call-opts))]
                 (rt/step (rt/make-runtime opts)))]
    (is (true? (get-in @seen [:arbiter-proposal :normalized?])))
    (is (= 0.04 (get-in @seen [:arbiter-proposal :prior-var])))
    (is (map? (:skill-proposal @seen)))
    (is (some? (:arbiter result)))
    (is (some? (:skill result)))
    (is (pos? (long (get-in result [:skill :default :counts 0]))))))

(deftest scope-alarms-reach-inference-shock-channel
  (let [opts (synthetic-opts)
        seen (atom nil)
        original hierarchy-runtime/attach-inference]
    (with-redefs [srt/regime-alarms (fn [_] [{:id "scope/f0" :strength 0.75}])
                  hierarchy-runtime/attach-inference
                  (fn [ctx runtime]
                    (reset! seen (:shock-residual ctx))
                    (original ctx runtime))]
      (rt/step (rt/make-runtime opts)))
    (is (= 0.75 @seen))))

(deftest optional-attention-cycles-and-focus-close-loop
  (let [opts (assoc-in (synthetic-opts) [:config :attention]
                       {:items [:cam/tile-mean]})
        calls (atom 0)
        original attention/cycle
        result (with-redefs [attention/cycle
                             (fn [state inputs]
                               (swap! calls inc)
                               (original state inputs))]
                 (rt/step (rt/make-runtime opts)))]
    (is (= 1 @calls))
    (is (some #{:cam/tile-mean} (get-in result [:attention :prev-focus])))))

(deftest prediction-error-reaches-curiosity
  (let [opts (assoc-in (synthetic-opts) [:config :curiosity] {})
        r (rt/advance (rt/make-runtime opts) 3)
        errors (vals (get-in r [:curiosity :errors]))]
    (is (seq errors))
    (is (some pos? errors) "an untrained HTM is surprised by its input")))

(deftest an-arbiter-votes-without-drawing
  (let [states (fn [explore]
                 (let [opts (assoc-in (synthetic-opts) [:config :arbiter]
                                      {:actions 2 :feature-width 64 :prior-var 0.04 :sigma2 0.02
                                       :explore explore :tau 1.0 :seed 7})]
                   (vec (take 8 (iterate #(rt/step (rt/restore (rt/snapshot %)))
                                         (rt/make-runtime opts))))))
        selections (fn [states] (map #(select-keys (get-in % [:decision :selection]) [:chosen :scores])
                                     (rest states)))
        sampling (states :thompson)]
    (is (= [[7]] (distinct (map #(vec (get-in % [:arbiter :rng])) sampling))))
    (is (some #(seq (:feat %)) (vals (get-in (peek sampling) [:arbiter :active]))) "it has learned")
    (is (= (selections (states :greedy)) (selections sampling)))))

(deftest enabled-auxiliary-stack-integrates-end-to-end
  (let [trained (reduce (fn [sk [action reward]]
                          (skill/observe! sk [0] action reward))
                        (skill/make-skill 64 2 {:mode :lags :horizon 1})
                        [[0 1.0] [1 0.0]])
        opts (-> ((var-get (resolve 'holon.sensorimotor.runtime-test/integration-opts)))
                 (update :env update :step
                         (var-get (resolve 'holon.sensorimotor.runtime-test/drop-next-state-id)))
                 (update-in [:config :grounding] dissoc :next-state-fn)
                 (assoc-in [:config :credit]
                           {:w-env 0.5 :w-drive 0.0 :w-curiosity 0.0})
                 (assoc-in [:config :curiosity] {})
                 (assoc-in [:config :arbiter]
                           {:feature-width 64 :prior-var 0.04
                            :sigma2 0.01 :explore :greedy :tau 1.0})
                 (assoc-in [:config :skill]
                           {:width 64 :actions 2 :mode :lags :horizon 1})
                 (assoc-in [:config :skill-state] {:default trained})
                 (assoc-in [:config :attention] {:items [:cam/tile-mean]})
                 (assoc-in [:config :consolidation :enabled?] true))
        opts (update opts :env
                     (fn [env]
                       (update env :step
                               (fn [step-fn]
                                 (fn [e action]
                                   (assoc (step-fn e action)
                                          :reward -1.0 :terminal? true))))))
        calls (atom 0)
        original decision/decide
        step (fn [runtime]
               (with-redefs [decision/decide
                             (fn [call-opts]
                               (swap! calls inc)
                               (original call-opts))
                             srt/regime-alarms
                             (fn [_] [{:id "scope/f0" :strength 0.75}])]
                 (rt/step runtime)))
        r1 (step (rt/make-runtime opts))
        snapshot (rt/snapshot r1)
        direct (step r1)
        restored (step (rt/restore snapshot))]
    (is (= (runtime-key direct) (runtime-key restored)))
    (is (= (get-in direct [:credit :last-raw])
           (get-in restored [:credit :last-raw])))
    (is (= (get-in direct [:curiosity :visits])
           (get-in restored [:curiosity :visits])))
    (is (= (get-in direct [:arbiter :clock])
           (get-in restored [:arbiter :clock])))
    (is (= (get-in direct [:skill :default :counts])
           (get-in restored [:skill :default :counts])))
    (is (= (get-in direct [:attention :prev-focus])
           (get-in restored [:attention :prev-focus])))
    (is (= 3 @calls) "one policy decision per enabled runtime step")
    (is (neg? (get-in direct [:credit :last-raw])))
    (is (some? (get-in direct [:attention :prev-focus])))
    (is (empty? (get-in direct [:skill :default :pending]))
        "terminal step flushes short-term skill state")))

(deftest inference-uses-pre-transition-model
  (let [opts (assoc-in (synthetic-opts) [:initial :regions :action-model :forget] 1.0)
        r1 (rt/step (rt/make-runtime opts))
        model (get-in r1 [:beliefs :action-model])
        {:keys [action state next-state outcome]} (:pending-transition r1)
        S (long (:states model))
        O (long (:outcomes model))
        transition-index (+ (* (+ (* (long action) S) (long state)) S) (long next-state))
        outcome-index (+ (* (+ (* (long action) S) (long state)) O) (long outcome))
        before [(get-in model [:transition-counts transition-index] 0.0)
                (get-in model [:outcome-counts outcome-index])]
        seen (atom nil)
        original hierarchy-runtime/attach-inference
        r2 (with-redefs [hierarchy-runtime/attach-inference
                         (fn [ctx runtime]
                           (let [m (get-in ctx [:beliefs :action-model])]
                             (reset! seen [(get-in m [:transition-counts transition-index] 0.0)
                                           (get-in m [:outcome-counts outcome-index])]))
                           (original ctx runtime))]
             (rt/step r1))
        after-model (get-in r2 [:beliefs :action-model])
        after-tr (:pending-transition r2)
        after-action (long (:action after-tr))
        after-state (long (:state after-tr))
        after-next (long (:next-state after-tr))
        after-outcome (long (:outcome after-tr))
        after-ti (+ (* (+ (* after-action S) after-state) S) after-next)
        after-oi (+ (* (+ (* after-action S) after-state) O) after-outcome)
        before-current [(get-in model [:transition-counts after-ti] 0.0)
                        (get-in model [:outcome-counts after-oi])]
        after [(get-in after-model [:transition-counts after-ti] 0.0)
               (get-in after-model [:outcome-counts after-oi])]]
    (is (= before @seen)
        "inference sees the model before the current transition is committed")
    (is (= (mapv inc before-current) after)
        "the completed step commits the newly realized transition exactly once")))

(defn- drop-next-state-id [step-fn]
  (fn [env action]
    (update (step-fn env action) :transition dissoc :next-state-id)))

(deftest deferred-commits-match-explicit-destination
  (let [ordinary ((var-get (resolve 'holon.sensorimotor.runtime-test/integration-opts)))
        deferred (-> ordinary
                     (update :env update :step drop-next-state-id)
                     (update-in [:config :grounding] dissoc :next-state-fn))
        expected (rt/advance (rt/make-runtime ordinary) 2)
        actual (rt/advance (rt/make-runtime deferred) 3)]
    (is (= (select-keys (get-in expected [:beliefs :action-model])
                        [:transition-counts :outcome-counts])
           (select-keys (get-in actual [:beliefs :action-model])
                        [:transition-counts :outcome-counts])))))

(deftest deferred-snapshot-continues-bit-exactly
  (let [opts (-> ((var-get (resolve 'holon.sensorimotor.runtime-test/integration-opts)))
                 (update :env update :step drop-next-state-id)
                 (update-in [:config :grounding] dissoc :next-state-fn))
        r1 (rt/step (rt/make-runtime opts))
        snapshot (rt/snapshot r1)
        direct (rt/step r1)
        restored (rt/step (rt/restore snapshot))]
    (is (= (runtime-key direct) (runtime-key restored)))))

(deftest terminal-transition-commits-once-for-every-owner
  (let [opts (update (synthetic-opts) :env
                     (fn [env]
                       (update env :step
                               (fn [step-fn]
                                 (fn [e action]
                                   (assoc (step-fn e action) :terminal? true))))))
        opts (assoc-in opts [:config :consolidation :enabled?] true)
        opts (assoc-in opts [:initial :regions :action-model :forget] 1.0)
        before-runtime (rt/make-runtime opts)
        before-model (get-in before-runtime [:beliefs :action-model])
        result (rt/step before-runtime)
        {:keys [action state next-state outcome]} (:pending-transition result)
        S (long (:states before-model))
        O (long (:outcomes before-model))
        ti (+ (* (+ (* (long action) S) (long state)) S) (long next-state))
        oi (+ (* (+ (* (long action) S) (long state)) O) (long outcome))
        before [(get-in before-model [:transition-counts ti] 0.0)
                (get-in before-model [:outcome-counts oi])]
        after-model (get-in result [:beliefs :action-model])
        after [(get-in after-model [:transition-counts ti] 0.0)
               (get-in after-model [:outcome-counts oi])]]
    (is (:terminal? result))
    (is (= (mapv inc before) after))
    (is (= (get-in result [:beliefs :action-model])
           (get-in result [:regions :action-model])))
    (is (= :terminal (get-in result [:consolidation :quiet-reason])))))

(defn- terminal-at [opts terminal-step]
  (update-in opts [:env :step]
             (fn [step-fn]
               (fn [env action]
                 (let [t (inc (long (:t env 0)))
                       result (step-fn env action)]
                   (-> result
                       (assoc-in [:env :t] t)
                       (assoc :terminal? (= t terminal-step))))))))

(defn- terminal-opts [{:keys [deferred? capacity]}]
  (let [base ((var-get (resolve 'holon.sensorimotor.runtime-test/integration-opts)))
        schema (grounding/make-outcome-schema (get-in base [:config :needs]) []
                                              {:factored? true :threshold 0.05})
        capacity (long (or capacity 4))
        opts (-> base
                 (assoc-in [:initial :regions :action-model]
                           (belief/make-action-model
                            {:actions 2 :states capacity :outcome-schema schema
                             :prior 1.0 :forget 1.0}))
                 (assoc-in [:config :grounding :max-active] capacity)
                 (update-in [:config :grounding] dissoc :next-state-fn)
                 (terminal-at 3))]
    (if deferred?
      (update opts :env update :step
              (fn [step-fn]
                (fn [env action]
                  (update (step-fn env action) :transition dissoc :next-state-id))))
      opts)))

(defn- total-transitions [model]
  (reduce + 0.0 (vals (:transition-counts model))))

(deftest deferred-terminal-commits-the-closing-and-the-terminal-transition
  (let [r (rt/advance (rt/make-runtime (terminal-opts {:deferred? true})) 3)
        model (get-in r [:beliefs :action-model])
        registry (get-in r [:grounding :registry])
        terminal (grounding/state-index registry grounding/terminal-state-id)
        {:keys [action state next-state]} (:pending-transition r)
        S (long (:states model))
        at (fn [a s s'] (get-in model [:transition-counts
                                       (+ (* (+ (* (long a) S) (long s)) S) (long s'))] 0.0))]
    (is (:terminal? r))
    (is (some? terminal) "episode end is its own latent state")
    (is (= terminal next-state) "ending an episode is not staying put")
    (is (= 1.0 (at action state terminal)))
    (testing "the terminal state is absorbing under every action"
      (is (= [1.0 1.0] (mapv #(at % terminal terminal) [0 1]))))
    (is (= 5.0 (total-transitions model))
        "three realized transitions plus one absorbing row per action")
    (is (= model (get-in r [:regions :action-model])))))

(deftest a-full-registry-makes-room-for-the-terminal-state
  (let [rooms [:r1 :r2 :r3 :r4 :r5 :r6 :r7]
        opts (-> (terminal-opts {:deferred? true :capacity 3})
                 (update-in [:env :step]
                            (fn [step-fn]
                              (fn [env action]
                                (let [t (long (:t env 0))]
                                  (assoc-in (step-fn env action) [:env :room]
                                            (nth rooms (mod t 7))))))))
        states (vec (take 8 (iterate #(rt/step (rt/restore (rt/snapshot %)))
                                     (rt/make-runtime opts))))
        ended (nth states 3)]
    (is (:terminal? ended))
    (is (some? (grounding/state-index (get-in ended [:grounding :registry])
                                      grounding/terminal-state-id)))
    (is (every? #(<= (count (get-in % [:grounding :registry :active])) 3) states))
    (is (some? (grounding/state-index (get-in (peek states) [:grounding :registry])
                                      grounding/terminal-state-id))
        "ordinary states never displace the terminal state")))

(deftest terminal-state-does-not-leak-into-the-next-episode
  (let [r3 (rt/advance (rt/make-runtime (terminal-opts {:deferred? true})) 3)
        snapshot (rt/snapshot r3)
        r4 (rt/step r3)
        terminal (grounding/state-index (get-in r4 [:grounding :registry])
                                        grounding/terminal-state-id)
        belief (get-in r4 [:inference :last-decision :state-belief])]
    (is (not= grounding/terminal-state-id (get-in r4 [:grounding :current-id])))
    (is (zero? (double (nth belief terminal)))
        "a live observation is never evidence for the terminal state")
    (is (= (get-in (rt/advance r4 2) [:beliefs :action-model])
           (get-in (rt/advance (rt/restore snapshot) 3)
                   [:beliefs :action-model])))))

(deftest explicit-terminal-destination-is-respected
  (let [r (rt/advance (rt/make-runtime (terminal-opts {})) 3)]
    (is (nil? (grounding/state-index (get-in r [:grounding :registry])
                                     grounding/terminal-state-id)))))

(deftest runtime-step-advance-telemetry-and-domain-generic-loop
  (let [opts (synthetic-opts)
        r0 (rt/make-runtime opts)
        r1 (rt/step (rt/restore (rt/snapshot r0)))]
    (is (= rt/runtime-schema-version 1))
    (is (= sm/state-schema-version (:schema-version r0)))
    (is (= 0 (:step r0)))
    (is (sm/validate-state (dissoc r0 :holon.sensorimotor.runtime/config
                                   :holon.sensorimotor.runtime/collaborators)))
    (is (= 1 (:step r1)))
    (is (= 1 (long (get-in r1 [:pipeline :step]))))
    (is (= 1 (long (get-in r1 [:spatial-pooler :timestep]))))
    (is (pos? (long (get-in r1 [:htm :lru-step]))))
    (is (= 1 (long (get-in r1 [:scope :scope :observations])))
        "scope/lattice stage invoked")
    (is (= 5 (long (:observations (:action-model (:regions r1)))))
        "first step commits observation channels and the realized transition after inference")
    (is (= 1 (long (get-in r1 [:decision :head :visits]))))
    (is (= #{0 1} (set (keys (get-in r1 [:decision :selection :scores])))))
    (is (= 2 (count (get-in r1 [:decision :efe :candidate-scores]))))
    (is (= 0 (get-in r1 [:decision :action])))
    (is (= [0] (:prev-action r1)))
    (is (= [0] (get-in r1 [:decision :action-vector])))
    (is (= 1 (get-in r1 [:env :state])))
    (is (= 1.0 (:last-reward r1)))
    (is (= 0 (long (:step (:habitual r1))))
        "the first value update waits for the state it leads to")
    (is (= 1.3 (:reward (:habitual-pending r1)))
        "the drive that fell by 0.3 counts beside the reward")
    (let [habit (:habitual (rt/step (rt/restore (rt/snapshot r1))))]
      (is (= 1 (long (:step habit))))
      (is (seq (:weights habit))
          "online habitual TD learning writes weights from the realized reward")
      (is (number? (:last-td habit))))
    (is (not (contains? r1 :attention)))
    (is (not (contains? r1 :credit)))
    (is (not (contains? r1 :arbiter)))
    (is (= #{:efe :habitual}
           (set (keys (get-in r1 [:decision :selection :proposal-scores])))))
    (is (= #{:efe :habitual}
           (set (keys (get-in r1 [:decision :selection :weights])))))
    (is (= 1 (:step (:telemetry r1))))
    (is (= :state-snapshot (:source (:telemetry r1))))
    (is (= [0 1] (:candidates (:telemetry r1))))
    (is (= 1.0 (:last-reward (:telemetry r1))))
    (is (= (:step r1) (:step (rt/telemetry r1))))
    (testing "advance matches repeated step deterministically"
      (let [a (rt/advance (rt/make-runtime opts) 3)
            b (rt/step (rt/step (rt/step (rt/make-runtime opts))))]
        (is (= (runtime-key a) (runtime-key b)))))
    (testing "collaborator overrides and telemetry hooks are honored"
      (let [calls (atom 0)
            opts2 (assoc opts
                         :collaborators
                         {:spatial-pooler
                          (fn [sp-state ctx]
                            (swap! calls inc)
                            (sp/step! sp-state (:features ctx) true))
                          :telemetry (fn [state base]
                                       (assoc base :custom true :derived-step (:step state)))})
            rc (rt/step (rt/make-runtime opts2))]
        (is (= 1 @calls))
        (is (true? (:custom (:telemetry rc))))
        (is (true? (:custom (rt/telemetry rc))))
        (is (= 1 (:derived-step (:telemetry rc))))))
    (testing "invalid config/args fail deterministically"
      (is (thrown? Exception (rt/make-runtime (dissoc opts :env))))
      (is (thrown? Exception (rt/make-runtime (assoc opts :env {:initial {} :observe (fn [_] {})}))))
      (is (thrown? Exception (rt/make-runtime (dissoc opts :action-space))))
      (is (thrown? Exception (rt/make-runtime (dissoc opts :descriptor))))
      (is (thrown? Exception (rt/advance r0 -1)))
      (is (thrown? Exception (rt/step (assoc r0 :observation {:schema-version 99})))))))

(deftest terminal-quiet-boundary-prunes-episodic-store
  (let [inner (episodic/memory-episodic-store)
        calls (atom 0)
        episodic-store (reify store/EpisodicStore
                         (append-episodes! [_ episodes]
                           (store/append-episodes! inner episodes))
                         (query-episodes [_ query]
                           (store/query-episodes inner query))
                         (update-episode-stats! [_ updates]
                           (store/update-episode-stats! inner updates))
                         (prune-episodes! [_ opts]
                           (swap! calls inc)
                           (store/prune-episodes! inner opts)))
        opts (-> ((var-get (resolve 'holon.sensorimotor.runtime-test/soft-reset-opts)))
                 (assoc-in [:config :consolidation :enabled?] true)
                 (assoc-in [:config :episodic-store] episodic-store))]
    (rt/advance (rt/make-runtime opts) 2)
    (is (= 1 @calls))))

(deftest working-context-scoring-resolves-observation-state-id
  (let [score (var-get (resolve 'holon.sensorimotor.runtime/score-working-context))
        model (belief/make-action-model
               {:actions 1 :states 1 :outcomes 2 :prior 1.0 :forget 1.0})
        registry (first (grounding/ensure-state
                         (grounding/make-state-registry {:max-active 2}) :room))
        working {:entries [{:ep-id "early" :state-id :room :action-or-option 0
                            :outcome 0 :salience 1.0}]
                 :overlays {:outcomes {[:room 0] {0 1.0}}}
                 :blend-log-weights [0.0 0.0]}
        result (score {} {:working-context working
                          :env-observation {:state-id :room}
                          :grounding {:registry registry}
                          :beliefs {:action-model model}}
                      0 {:outcome 0} 0)]
    (is (contains? result :prequential-scores))
    (is (number? (:context-gain result)))))

(deftest runtime-updates-agenda-once-per-step
  (let [opts ((var-get (resolve 'holon.sensorimotor.runtime-test/integration-opts)))
        calls (atom 0)
        opts (assoc-in opts [:config :agenda-candidates-fn]
                       (fn [_] (swap! calls inc) {}))]
    (rt/step (rt/make-runtime opts))
    (is (= 1 @calls))))

(deftest realized-transition-overrides-stale-deferred-grounding
  (let [realized (var-get (resolve 'holon.sensorimotor.runtime/realized-trajectory))
        item (realized {:action 1 :reward 1.0
                        :grounding {:last-grounded {:state 9 :next-state 8
                                                    :state-id :old :next-state-id :older}}
                        :realized-transition {:state 2 :next-state 3
                                              :state-id :current :next-state-id :next
                                              :outcome 1}
                        :unaided {} :env-result {}} 4)]
    (is (= 2 (:state-index item)))
    (is (= 3 (:next-state-index item)))
    (is (= :current (:state-id item)))
    (is (= :next (:next-state-id item)))
    (is (= 1 (:outcome item)))))

(deftest runtime-forwards-configured-efe-options
  (let [opts (synthetic-opts)
        seen (atom nil)
        original decision/decide]
    (with-redefs [decision/decide
                  (fn [call-opts]
                    (reset! seen (:efe-opts call-opts))
                    (original call-opts))]
      (rt/step (rt/make-runtime opts)))
    (is (= 2 (:horizon @seen)))
    (is (= 0.9 (:gamma @seen)))
    (is (= [0.0 0.5] (:costs @seen)))))

(deftest realized-trajectory-reads-efe-candidate-and-margin
  (let [realized (var-get (resolve 'holon.sensorimotor.runtime/realized-trajectory))
        item (realized {:action 1
                        :unaided {:selection {:scores {0 0.25 1 0.75}}
                                  :efe {:margin 0.4
                                        :candidate-scores {1 {:terms {:expected-utility 2.5}}}}}
                        :env-result {}}
                       7)]
    (is (= 2.5 (:expected-utility item)))
    (is (= 0.4 (:margin item)))
    (is (= {0 0.25 1 0.75} (:target-probs item)))))

(deftest joint-sdr-preserves-active-cell-burst-density
  (let [descriptor (sm/feature-space-descriptor
                    [{:id :htm :width 4 :modality :htm}])
        predicted (rt/standard-joint-sdr
                   descriptor {}
                   {:htm {:active-cells [0 1] :winner-cells [0]}})
        bursting (rt/standard-joint-sdr
                  descriptor {}
                  {:htm {:active-cells [0 1 2 3] :winner-cells [0]}})]
    (is (= [0 1] (vec predicted)))
    (is (= [0 1 2 3] (vec bursting))
        "bursting columns expose every active cell rather than one winner per column")))

(deftest runtime-snapshot-restore-reset-whole-loop
  (let [opts (synthetic-opts)
        r0 (rt/make-runtime opts)
        r1 (rt/step (rt/restore (rt/snapshot r0)))
        r2 (rt/advance (rt/restore (rt/snapshot r0)) 2)
        snap (rt/snapshot r2)
        r3a (rt/step r2)
        r3b (rt/step (rt/restore snap))
        reset0 (rt/reset r3a)
        reset1 (rt/step reset0)]
    (is (= 2 (:step r2)))
    (is (= 6 (long (:observations (:action-model (:regions r2)))))
        "each realized transition commits once after its inference step")
    (is (= 3 (:step r3a)))
    (is (= (runtime-key r3a) (runtime-key r3b))
        "snapshot/restore continues all stages bit-exactly")
    (is (= 0 (:step reset0)))
    (is (= 0 (get-in reset0 [:env :state])))
    (is (= 0 (long (get-in reset0 [:decision :head :visits]))))
    (is (= 0 (long (get-in reset0 [:habitual :step]))))
    (is (= {} (:weights (:habitual reset0))))
    (is (= 0 (long (get-in reset0 [:pipeline :step])))
        "reset rebuilds fresh adapters, which take in the first frame with the first step")
    (is (= (runtime-key r1) (runtime-key reset1)))
    (testing "reset does not share mutable state with prior runtime"
      (is (not (identical? (:htm reset0) (:htm r3a))))
      (is (not (identical? (:spatial-pooler reset0) (:spatial-pooler r3a))))
      (is (= 0 (long (get-in reset0 [:spatial-pooler :timestep]))))
      (is (= 0.0 (:last-reward reset0))))))


(defn- integration-opts []
  (let [base (synthetic-opts)
        health {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1 :floor-penalty 1.0}
        ammo {:id :ammo :setpoint 1.0 :range [0.8 1.0] :weight 1.0
              :exponent 1.0 :floor 0.1 :floor-penalty 1.0}
        needs [health ammo]
        schema (grounding/make-outcome-schema needs [] {:factored? true
                                                        :threshold 0.05})
        health-counts (vec (for [a (range 2) _ (range 2) o (range 3)]
                             (* 100.0 (if (= o (if (zero? a) 2 1)) 1.0 0.0))))
        ammo-counts (vec (for [a (range 2) _ (range 2) o (range 3)]
                           (* 100.0 (if (= o (if (zero? a) 1 2)) 1.0 0.0))))
        am (-> (belief/make-action-model
                {:actions 2 :states 2 :outcome-schema schema
                 :prior 1.0 :forget 1.0})
               (assoc :transition-counts
                      (vec (for [a (range 2) st (range 2) sp (range 2)]
                             (* 100.0 (if (= st sp) 1.0 0.0)))))
               (assoc :modality-counts {:need/health health-counts
                                        :need/ammo ammo-counts}))
        rs (assoc-in (get-in base [:initial :regions]) [:action-model] am)
        env {:initial {:room :scope/a :health 0.1 :ammo 0.6}
             :observe (fn [{:keys [room health ammo]}]
                        {:inputs {:cam (slice-frame :a)}
                         :need-values {:health health :ammo ammo}
                         :decision-state 0
                         :needs {:energy 0.5} :drives {:drive 0.8}})
             :step (fn [env {:keys [action]}]
                     (let [a (long action)
                           h0 (double (:health env 0.1))
                           am0 (double (:ammo env 0.6))
                           h1 (if (zero? a) (min 1.0 (+ h0 0.9)) h0)
                           am1 (if (= 1 a) (min 1.0 (+ am0 0.3)) am0)
                           room1 (if (zero? a) :scope/a :scope/b)]
                       {:env (assoc env :health h1 :ammo am1 :room room1)
                        :reward 0.0 :terminal? false
                        :need-deltas {:health (- h1 h0) :ammo (- am1 am0)}
                        :need-values {:health h1 :ammo am1}
                        :transition {:action a :state 0 :next-state 0 :outcome 0
                                     :state-id (:room env) :next-state-id room1
                                     :reward 0.0}}))}
        cfg (merge (:config base)
                   {:needs needs
                    :grounding {:max-active 2 :threshold 0.05 :beta 1.0
                                :state-fn (fn [ctx] (get-in ctx [:env :room]))
                                :next-state-fn (fn [ctx]
                                                 (get-in ctx [:env-result :env :room]))}
                    :agenda {:max-entries 8 :hysteresis 0.05 :ttl 100
                             :floor 0.01 :decay-rate 0.0}
                    :efe-opts {:horizon 2 :gamma 0.9 :costs [0.0 0.0]}
                    :combine {:log-habitual-weight 1.0
                              :log-efe-precision 1.0
                              :selection-mode :argmax}})]
    (assoc base :env env :initial (assoc (:initial base) :regions rs)
           :config cfg)))

(deftest runtime-plans-on-what-it-will-see
  (let [runtime (rt/make-runtime (integration-opts))
        snapshot (rt/snapshot runtime)
        direct (rt/step runtime)
        restored (rt/step (rt/restore snapshot))
        efe (get-in direct [:decision :efe])
        terms (get-in efe [:candidate-scores (:chosen efe) :terms])]
    (is (= :efe-sweep (:method efe)))
    (is (<= 0.0 (double (:recognition-gain terms))))
    (is (<= 0.0 (double (:outcome-novelty terms))))
    (is (<= 0.0 (double (:transition-novelty terms))))
    (is (= (runtime-key direct) (runtime-key restored)))))

(deftest runtime-tries-fixed-sequences-if-asked
  (is (= :recursive-efe-rollout
         (get-in (rt/step (rt/make-runtime (assoc-in (integration-opts)
                                                     [:config :efe-opts :open-loop?] true)))
                 [:decision :efe :method]))))

(defn- capacity-integration-opts [{:keys [deferred? terminal-step rooms]}]
  (let [base (integration-opts)
        rooms (vec (or rooms [:scope/b :scope/c]))
        original-step (get-in base [:env :step])
        step-fn (fn [env action]
                  (let [result (original-step env action)
                        t (inc (long (:step env 0)))
                        next-room (nth rooms (min (dec t) (dec (count rooms))))
                        terminal? (= t terminal-step)
                        result (-> result
                                   (assoc :env (assoc (:env result) :room next-room :step t)
                                          :terminal? terminal?)
                                   (assoc-in [:transition :next-state-id] next-room))]
                    (if deferred?
                      (update result :transition dissoc :next-state-id)
                      result)))
        env (assoc (:env base)
                   :initial (assoc (get-in base [:env :initial]) :step 0)
                   :step step-fn)
        opts (assoc base :env env)]
    (if deferred?
      (update-in opts [:config :grounding] dissoc :next-state-fn)
      opts)))

(defn- assert-capacity-model-consistency [result]
  (let [registry (get-in result [:grounding :registry])
        slots (set (vals (:id->state registry)))
        action (get-in result [:regions :action-model])]
    (is (<= 1 (count (:active registry)) 2))
    (is (= slots (set (keys (:state->id registry)))))
    (is (= action (get-in result [:beliefs :action-model])))
    (is (= slots (set (:active-state-indices action))))
    (is (every? slots (keys (get-in result [:inference :emission :states]))))
    (is (some? (get-in result [:decision :action])))))

(deftest runtime-capacity-merge-propagates-complete-models
  (let [captured (atom nil)
        original hierarchy-runtime/attach-inference
        result (with-redefs [hierarchy-runtime/attach-inference
                             (fn [ctx runtime]
                               (let [res (original ctx runtime)]
                                 (when (= 1 (long (get-in ctx [:runtime :step] 0)))
                                   (reset! captured (:inference res)))
                                 res))]
                 (rt/advance (rt/make-runtime (capacity-integration-opts {})) 2))
        expected-emission (emission/merge-states (:emission @captured) 1 0)
        expected-model (inference-model/merge-state-evidence
                        (get-in @captured [:learner :model]) 1 0
                        {0 {0 1} 1 {}})]
    (is (some? @captured))
    (is (= #{:scope/b :scope/c}
           (set (get-in result [:grounding :registry :active]))))
    (is (= expected-emission (get-in result [:inference :emission])))
    (is (= (:coupling-counts expected-model)
           (get-in result [:inference :learner :model :coupling-counts])))
    (is (= (:log-G expected-model)
           (get-in result [:inference :learner :model :log-G])))
    (assert-capacity-model-consistency result)))

(deftest runtime-capacity-merge-propagates-through-deferred-closure
  (let [result (rt/advance
                (rt/make-runtime (capacity-integration-opts {:deferred? true})) 3)]
    (is (= #{:scope/b :scope/c}
           (set (get-in result [:grounding :registry :active]))))
    (is (= :scope/c (get-in result [:grounding :current-id])))
    (is (= :scope/c (get-in result [:grounding-pending :state-id])))
    (assert-capacity-model-consistency result)))

(deftest runtime-capacity-merge-propagates-through-terminal-commit
  (let [result (rt/advance
                (rt/make-runtime (capacity-integration-opts {:terminal-step 2})) 2)]
    (is (:terminal? result))
    (is (= #{:scope/b :scope/c}
           (set (get-in result [:grounding :registry :active]))))
    (is (nil? (get-in result [:grounding :current-id])))
    (is (= :scope/c (get-in result [:grounding :last-grounded :next-state-id])))
    (assert-capacity-model-consistency result)))

(deftest runtime-capacity-limited-combinatorial-integration
  (let [rooms (vec (for [x (range 3) y (range 3)] [:room x y]))
        scenarios [{:rooms rooms}
                   {:rooms rooms :deferred? true}
                   {:rooms rooms :terminal-step 9}]]
    (doseq [scenario scenarios]
      (let [runtime (rt/make-runtime (capacity-integration-opts scenario))
            states (vec (reductions (fn [state _] (rt/step state)) runtime (range 4)))
            midpoint (last states)
            snapshot (rt/snapshot midpoint)
            direct (rt/advance midpoint 5)
            restored (rt/advance (rt/restore snapshot) 5)]
        (doseq [state (rest states)]
          (is (some? (get-in state [:decision :action])))
          (assert-capacity-model-consistency state))
        (is (= 10 (count (distinct (cons (get-in runtime [:env :room])
                                         (take 9 rooms))))))
        (is (= (runtime-key direct) (runtime-key restored)))
        (is (= (get-in direct [:beliefs :action-model])
               (get-in restored [:beliefs :action-model])))
        (is (= (get-in direct [:inference :emission])
               (get-in restored [:inference :emission])))
        (is (= (get-in direct [:inference :learner :model])
               (get-in restored [:inference :learner :model])))))))

(deftest new-episode-in-an-unseen-state-fits-a-full-registry
  (doseq [deferred? [false true]]
    (let [r (rt/advance (rt/make-runtime
                         (capacity-integration-opts
                          {:deferred? deferred? :terminal-step 2
                           :rooms [:scope/b :scope/a]})) 2)
          r' (rt/step (assoc-in r [:env :room] :scope/new))]
      (is (:terminal? r))
      (is (some? (grounding/state-index (get-in r' [:grounding :registry])
                                        :scope/new)))
      (assert-capacity-model-consistency r'))))

(deftest a-folded-state-answers-to-its-survivor
  (let [rooms (vec (take 30 (cycle [:scope/b :scope/c :scope/a])))
        states (vec (take 30 (iterate #(rt/step (rt/restore (rt/snapshot %)))
                                      (rt/make-runtime
                                       (capacity-integration-opts {:rooms rooms})))))
        bindings (map #(get-in % [:grounding :registry :id->state]) states)
        registry (get-in (peek states) [:grounding :registry])]
    (is (= 1 (count (distinct (drop 6 bindings))))
        "returning states do not keep displacing one another")
    (doseq [room [:scope/a :scope/b :scope/c]]
      (is (some? (grounding/state-index
                  registry (grounding/canonical-id registry room)))))
    (assert-capacity-model-consistency (peek states))))

(deftest habitual-value-bootstraps-from-the-next-state
  (let [seen (atom [])
        original habitual/learn
        states (with-redefs [habitual/learn
                             (fn [h phi action reward next-phi done? opts]
                               (swap! seen conj {:phi phi :next next-phi :done? done?
                                                 :action action :reward reward})
                               (original h phi action reward next-phi done? opts))]
                 (vec (take 6 (iterate rt/step (rt/make-runtime
                                                (terminal-opts {:deferred? false}))))))
        phis (mapv #(vec (get-in % [:decision :phi])) (rest states))
        first-ending (inc (count (take-while (complement :terminal?) (rest states))))]
    (is (nil? (:habitual-pending (nth states first-ending))))
    (is (= (take (dec first-ending) (map vector phis (rest phis)))
           (->> @seen (remove :done?) (take (dec first-ending))
                (map (juxt :phi :next))))
        "each update looks at the features that actually followed")
    (is (= 1 (count (filter :done? (take first-ending @seen))))
        "the final step settles without waiting")))

(declare hierarchy-runtime-opts)

(defn- on-a-map
  "An agent after each step of a way. Its map tells for each of them how likely
  the agent is at which place, or nil if it has no idea."
  [opts way]
  (with-redefs [atlas/chart (fn [tracker]
                              (when-let [here (nth way (dec (count (:log tracker))))]
                                {:here here :places {}}))]
    (vec (rest (reductions (fn [r _] (rt/step (rt/restore (rt/snapshot r))))
                           (rt/make-runtime (assoc-in opts [:initial :frame-tracker] models/nothing))
                           way)))))

(defn- habit-went-by [runtime]
  (get-in runtime [:decision :habitual-proposal :phi]))

(def ^:private here [0 {[0] [0] [1] [1]} [1.0 2.0] 5])
(def ^:private there [0 {[0] [0] [1] [1]} [1.0 3.0] 5])

(deftest the-habit-goes-by-the-place-the-agent-is-at-if-that-is-known
  (let [seen (atom [])
        original habitual/learn
        steps (with-redefs [habitual/learn (fn [h phi action reward next-phi done? opts]
                                             (swap! seen conj [phi next-phi])
                                             (original h phi action reward next-phi done? opts))]
                (on-a-map (assoc-in (synthetic-opts) [:config :consolidation] {:enabled? true})
                          [nil {here 1.0} {here 0.4 there 0.6} {here 0.5 there 0.5} {here 0.1 there 0.9}]))
        went-by (mapv habit-went-by steps)
        joint (mapv #(vec (get-in % [:decision :phi])) steps)
        kept (get-in (peek steps) [:consolidation :pending 0 :steps])]
    (is (every? seq joint))
    (is (every? integer? (flatten joint)) "whatever else learns goes by the joint features")
    (is (= [(joint 0) [[here :drive nil]] [[there :drive nil]] (joint 3) [[there :drive nil]]] went-by)
        "a place counts if it is likelier than all others together")
    (is (= (map vector went-by (rest went-by)) @seen)
        "each update looks at what the habit went by, before and after")
    (is (= went-by (map :phi kept)) "and so does what is learned later from what is kept")))

(deftest what-the-agent-is-after-has-a-habit-of-its-own
  (is (= [[[here :health nil]] [[here :ammo nil]] [[here nil nil]]]
         (dedupe (map habit-went-by (on-a-map (integration-opts) (repeat 4 {here 1.0})))))
      "first health is low, then ammo, and then nothing is needed")
  (let [steps (on-a-map (hierarchy-runtime-opts) (repeat 8 {here 1.0}))
        ;; those it had when it decided, new ones come at the end of a step
        goals (cons {} (map #(get-in % [:hierarchy :goal-sdrs]) (butlast steps)))]
    (is (< 2 (count (distinct goals))))
    (is (= (map #(vector [here :drive %]) goals) (map habit-went-by steps)))))

(deftest two-places-that-look-the-same-have-habits-of-their-own
  ;; the agent is led to and fro between two places, and tries each action at
  ;; both. At one of them the first pays, at the other the second
  (let [opts (-> (synthetic-opts)
                 (update-in [:env :observe] (fn [observe] #(observe (assoc % :state 0))))
                 (assoc-in [:env :step]
                           (fn [{:keys [state] :as env} {:keys [action]}]
                             {:env (assoc env :state (- 1 (long state))) :outcome 0
                              :reward (if (= state action) 1.0 0.0)})))
        decide (:decision (rt/standard-collaborators (select-keys opts [:action-space :descriptor :config])))
        opts (assoc-in opts [:collaborators :decision]
                       (fn [ctx] (let [a (mod (quot (long (:step ctx)) 2) 2)]
                                   (assoc (decide ctx) :action a :action-vector [a]))))
        way (take 40 (cycle [here there]))
        best-at (fn [steps]
                  (for [r (take-last 2 steps)]
                    (:greedy-action (habitual/propose (:habitual (peek steps)) (habit-went-by r)))))]
    (is (= [0 1] (best-at (on-a-map opts (map #(hash-map % 1.0) way)))))
    (is (apply = (best-at (on-a-map opts (map (constantly nil) way))))
        "without a map both are one to it")))

;; What is new is called the next by the map, and that name is given back if it was
;; something known after all.

(deftest a-place-has-a-habit-once-the-thing-has-a-name-that-lasts
  (doseq [[domain [known new]] {"rooms" [[0 {[0] [0] [1] [1]} [1.0 2.0] 5] [1 {[0] [0] [1] [1]} [1.0 2.0] 5]]
                                "algebra" [[0 {[0] [1] [1] [0]} [3.0] 7] [1 {[0] [1] [1] [0]} [3.0] 7]]}]
    (testing domain
      (let [;; the second thing is left after four steps, and is met again after that
            observe (fn [{:keys [log] :as tracker} action sensed & _]
                      (assoc tracker :log (conj log [action sensed])
                             :models (if (< (count log) 4) {0 {}} {0 {} 1 {}})
                             :next (if (< (count log) 4) 1 2)))
            steps (with-redefs [models/observe observe]
                    (on-a-map (synthetic-opts) (map #(hash-map % 1.0) [known new new known new new new])))
            speaks (fn [step place] (vals (:scores (habitual/propose (:habitual step) [[place :drive nil]]))))]
        (is (= [[[known :drive nil]] [] [] [[known :drive nil]]] (mapv habit-went-by (take 4 steps)))
            "what is new has no habit yet, though the same place of the other thing has one")
        (is (every? zero? (speaks (steps 4) new)) "nor was anything learned under its name")
        (is (= (repeat 3 [[new :drive nil]]) (map habit-went-by (drop 4 steps))) "it has one once it is known by name")
        (is (some pos? (speaks (peek steps) new)) "and what is done there is learned")
        (is (some pos? (get-in (peek steps) [:decision :habitual-proposal :values])) "and counts there")))))

(defn- led
  "The agent after each step of `visits` to a world, each as the place it begins at and what
  is done there, with the `::map` it decided by. All that it does pays. `looks` are those of
  the places, and `go` tells where an action leads."
  [{:keys [looks go visits]}]
  (let [decided-by (atom nil)
        begin (fn [visit] {:visit visit :t 0 :at (first (get visits visit [0]))})
        see (fn [{:keys [at]}]
              {:inputs {:cam (vec (for [y (range 4) x (range 4)]
                                    (if (or (and (< y 2) (odd? (looks at))) (and (< x 2) (< 1 (looks at)))) 0.9 0.1)))}
               :drives {:drive 0.8}})
        opts (-> (synthetic-opts)
                 (assoc-in [:initial :frame-tracker] models/nothing)
                 (update :env assoc :initial (begin 0) :observe see
                         :step (fn [{:keys [visit t at] :as env} {:keys [action]}]
                                 (let [there (assoc env :at (go at action) :t (inc t))
                                       over? (= (inc t) (count (second (visits visit))))]
                                   {:env (if over? (begin (inc visit)) there) :reward 1.0 :outcome 1
                                    :terminal? false :truncated? over? :final-observation (when over? (see there))
                                    :transition {:action action :state 0 :next-state 0 :outcome 1}}))))
        decide (:decision (rt/standard-collaborators (select-keys opts [:action-space :descriptor :config])))
        opts (assoc-in opts [:collaborators :decision]
                       (fn [{:keys [env] :as ctx}]
                         (let [a (get-in visits [(:visit env) 1 (:t env)])]
                           (reset! decided-by (:frame-tracker ctx))
                           (assoc (decide ctx) :action a :action-vector [a]))))]
    (vec (rest (reductions (fn [r _] (let [r (rt/step r)] (assoc r ::map @decided-by)))
                           (rt/make-runtime opts) (mapcat second visits))))))

(deftest what-was-learned-on-something-new-does-not-speak-at-another-place
  (doseq [[domain {:keys [visits go first-time again] :as world}]
          {"rooms" {:looks [1 0 0 1 0 2] :go (fn [at a] (max 0 (min 5 (+ at ([-1 1] a)))))
                    :visits [[4 [0 0 1 0 0 0 0 1]] [1 [1 0 1 0 0 1 0 0]] [4 [1 0 1 0 1 1 0 1]]
                             [4 [1 1 1 0 1 0 0 1]] [1 [1 0 0 0 0 1 0 0]]]
                    :first-time [1 1] :again [2 4]}
           ;; 1 2 4 8 7 5, doubled or halved, where 9 is 0. It only sees whether that is less than 5
           "algebra" {:looks [0 0 0 1 1 1] :go (fn [at a] (mod (+ at ([-1 1] a)) 6))
                      :visits [[1 [0 1 1 0 0]] [0 [1 1 0 1 0]] [3 [0 0 0 1 0]] [4 [0 0 0 0 1]] [0 [1 1 0 0 1]]]
                      :first-time [2 3] :again [2 4]}}]
    (testing domain
      (let [steps (led world)
            moments (for [[visit [_ acts]] (map-indexed vector visits) t (range (count acts))] [visit t])
            at (zipmap moments steps)
            really (fn [[visit t]] (let [[from acts] (visits visit)] (reduce go from (take t acts))))
            place (fn [step] (some (fn [[k p]] (when (< 0.5 p) k)) (:here (atlas/chart (::map step)))))
            lasting? (fn [step] (contains? (:models (::map step)) (first (place step))))
            placed (filter place steps)]
        (testing "the map has one name for two places"
          (is (some? (place (at first-time))))
          (is (= (place (at first-time)) (place (at again))))
          (is (not= (really first-time) (really again)))
          (is (not (lasting? (at again)))))
        (is (every? zero? (get-in (at again) [:decision :habitual-proposal :values]))
            "what was done at the first says nothing about the second")
        (is (every? #(= (place %) (ffirst (habit-went-by %))) (filter lasting? placed)) "what has its name has its habit")
        (is (some (fn [step] (and (lasting? step) (some pos? (get-in step [:decision :habitual-proposal :values])))) placed)
            "and that is learned and used")))))

(deftest what-the-environment-says-will-follow-is-no-place
  (let [seen (atom [])
        original habitual/learn
        opts (update-in (synthetic-opts) [:env :step]
                        (fn [step] (fn [env action] (assoc (step env action) :next-phi [1 2]))))
        learned (fn [way]
                  (reset! seen [])
                  (with-redefs [habitual/learn (fn [h phi action reward next-phi done? opts]
                                                 (swap! seen conj [phi next-phi])
                                                 (original h phi action reward next-phi done? opts))]
                    [(mapv habit-went-by (on-a-map opts way)) @seen]))]
    (let [[went-by updates] (learned [nil nil])]
      (is (= (map #(vector % [1 2]) went-by) updates) "no need to wait for it"))
    (let [[went-by updates] (learned [{here 1.0} {there 1.0}])]
      (is (= [went-by] updates) "a habit that goes by places waits for the next one"))))

(defn- with-env-step [opts f]
  (update-in opts [:env :step]
             (fn [step-fn] (fn [env action] (f (step-fn env action))))))

(deftest a-time-limit-is-not-an-ending
  (let [truncate #(if (:terminal? %) (assoc % :terminal? false :truncated? true) %)
        run (fn [opts] (->> (rt/make-runtime opts) (iterate rt/step)
                            (drop 1) (drop-while (complement rt/episode-end?))
                            first))
        ended (run (terminal-opts {:deferred? true}))
        cut (run (with-env-step (terminal-opts {:deferred? true}) truncate))
        terminal-index #(grounding/state-index (get-in % [:grounding :registry])
                                               grounding/terminal-state-id)]
    (is (:terminal? ended))
    (is (some? (terminal-index ended)))
    (is (:truncated? cut))
    (is (not (:terminal? cut)))
    (is (nil? (terminal-index cut)) "running out of time is not a place")
    (is (nil? (:grounding-pending cut)) "nothing leaks into the next episode")
    (is (nil? (:habitual-pending cut)))
    (is (nil? (:prev-action cut)))
    (is (= 2.0 (total-transitions (get-in cut [:beliefs :action-model])))
        "the unseen last transition is not invented")
    (is (rt/step (rt/restore (rt/snapshot cut))))))

(deftest the-htm-learns-the-final-frame
  (let [final (atom nil)
        with-final (with-env-step
                     (terminal-opts {:deferred? false})
                     #(cond-> %
                        (:terminal? %)
                        (assoc :final-observation {:inputs {:cam (slice-frame :b)}})))
        calls (atom 0)
        original tm/activate-step
        run (fn [opts]
              (reset! calls 0)
              (with-redefs [tm/activate-step
                            (fn [& args] (swap! calls inc)
                              (reset! final (second args))
                              (apply original args))]
                (->> (rt/make-runtime opts) (iterate rt/step) (drop 1)
                     (drop-while (complement :terminal?)) first)))
        plain (run (terminal-opts {:deferred? false}))
        plain-calls @calls
        seen (run with-final)]
    (is (= (inc plain-calls) @calls))
    (is (:learn? @final))
    (is (some? (:action-sdr @final)) "the frame is seen as the action's result")
    (is (= (:step plain) (:step seen)))
    (is (empty? (vec (:active-cells (:htm seen)))) "activity is still reset")))

(deftest a-reward-is-heard-with-the-look-that-it-led-to
  (doseq [end [:terminal? :truncated?]
          final? [false true]
          [how frozen? next-step] [["learning" false rt/step]
                                   ["frozen" true rt/step]
                                   ["restored" false #(rt/step (rt/restore (rt/snapshot %)))]]]
    (testing (str end (when final? " with the final frame") ", " how)
      (let [heard (atom [])
            look (fn [t] {:inputs {:cam (slice-frame (if (even? t) :a :b))} :decision-state 0 :at t})
            reward (fn [t action] (+ t (* 10.0 action)))
            opts (-> (synthetic-opts)
                     (assoc :env
                            {:initial {:t 0 :got []}
                             :observe (comp look :t)
                             :step (fn [{:keys [t got]} {:keys [action]}]
                                     (let [t (inc t) over? (= 3 t) reward (reward t action)]
                                       (cond-> {:env {:t (if over? 0 t) :got (conj got reward)}
                                                :reward reward
                                                :transition {:action action :state 0 :next-state 0
                                                             :outcome 0 :reward reward}}
                                         over? (assoc end true)
                                         (and over? final?) (assoc :final-observation (look t)))))})
                     (assoc-in [:config :scope-observation-fn]
                               (fn [{:keys [env-observation prev-action last-reward]}]
                                 (swap! heard conj [(:at env-observation) (first prev-action) last-reward])
                                 (double-array [last-reward]))))
            states (take 10 (iterate next-step (cond-> (rt/make-runtime opts) frozen? rt/freeze)))]
        (is (= (:got (:env (last states))) (map :last-reward (rest states))))
        (is (= (flatten (repeat 3 (range (if final? 4 3)))) (map first @heard)))
        (is (= (for [[at action] @heard] (if (zero? at) 0.0 (reward at action)))
               (map peek @heard)))
        (is (every? (fn [[at action]] (= (zero? at) (nil? action))) @heard))
        (is (= (if frozen? 0 (count @heard))
               (get-in (last states) [:scope :scope :observations])))))))

(def ^:private senses-with-a-memory
  "Senses that go by what came before, each with the frames of an episode. The
  last one is what it ends on. Clocks start over with every episode."
  (let [hum (fn [at]
              {:samples (binaural/hear (mapv #(* 0.4 (Math/sin (* 0.7 (+ (long at) (long %)))))
                                             (range 40))
                                       16000.0 1.2 {})})]
    {:cam [(visual/adapter {:width 4 :height 4 :grid [2 2] :buckets 4
                            :event-threshold 0.1})
           (mapv slice-frame [:a :b :b :a])]
     :ears [(audio/adapter {:channels 2 :binaural {:directions 12}
                            :frame-size 64 :hop 64 :bands 4 :buckets 4})
            (mapv hum [0 40 80 120])]
     :load [(network/sample-adapter {:buckets 4}) [[0.1] [0.4] [0.8] [0.9]]]
     :calls [(network/event-adapter {:buckets 4})
             [[{:time 1 :bytes 10}] [{:time 3 :bytes 10} {:time 4 :bytes 90}]
              [{:time 9 :bytes 20}] [{:time 10 :bytes 20}]]]}))

(defn- sensed-alone
  "What a new sense takes in, frame by frame."
  [[adapter frames]]
  (->> (reductions (fn [[pipeline _] frame]
                     (sensory/pipeline-observe pipeline {:sense frame}))
                   [(sensory/make-pipeline [{:id :sense :adapter adapter}])] frames)
       rest (map second) agent-state/encode))

(defn- sensed-by-agent
  "What an agent with this sense takes in, frame by frame, during three
  episodes. It is told of the last frame of each only if `final?`."
  [[adapter frames] {:keys [end final? frozen? next-step]}]
  (let [looks (atom [])
        adapters [{:id :sense :adapter adapter}]
        blocks (sensory/observation->feature-blocks
                (second (sensory/pipeline-observe (sensory/make-pipeline adapters)
                                                  {:sense (first frames)})))
        steps (dec (count frames))
        opts (-> (synthetic-opts)
                 (assoc :adapters adapters
                        :feature-space (holon.agent.features/make-space blocks)
                        :collaborators {:spatial-pooler
                                        (fn [state ctx]
                                          (swap! looks conj (:sensory-observation ctx))
                                          [state {:active-columns []}])}
                        :env {:initial {:t 0}
                              :observe (fn [{:keys [t]}]
                                         {:inputs {:sense (frames t)} :decision-state 0})
                              :step (fn [{:keys [t]} {:keys [action]}]
                                      (let [t (inc t) over? (= t steps)]
                                        (cond-> {:env {:t (if over? 0 t)} :reward 0.0 :outcome 0
                                                 :transition {:action action :state 0 :next-state 0
                                                              :outcome 0 :reward 0.0}}
                                          over? (assoc end true)
                                          (and over? final?)
                                          (assoc :final-observation
                                                 {:inputs {:sense (frames t)}}))))})
                 (assoc-in [:config :regions-event-fn] (constantly {})))]
    (nth (iterate next-step (cond-> (rt/make-runtime opts) frozen? rt/freeze)) (* 3 steps))
    (agent-state/encode @looks)))

(deftest an-episode-is-sensed-as-if-none-came-before
  (doseq [[id sense] senses-with-a-memory
          end [:terminal? :truncated?]
          final? [false true]
          [how frozen? next-step] [["learning" false rt/step]
                                   ["frozen" true rt/step]
                                   ["restored" false #(rt/step (rt/restore (rt/snapshot %)))]]
          :let [alone (cond-> (sensed-alone sense) (not final?) butlast)]]
    (testing (str id " " end (when final? " with the final frame") ", " how)
      (is (= (repeat 2 alone)
             (rest (partition (count alone)
                              (sensed-by-agent sense {:end end :final? final? :frozen? frozen?
                                                      :next-step next-step}))))))))

(defn- starting-over
  "An episode ends after every three steps, and the world is as it was at first."
  [opts end]
  (let [start (get-in opts [:env :initial])]
    (update-in opts [:env :step]
               (fn [act]
                 (fn [env action]
                   (cond-> (act env action)
                     (= 2 (mod (:step action) 3)) (assoc end true :env start)))))))

(deftest an-episode-starts-without-the-focus-of-the-one-before
  (doseq [end [:terminal? :truncated?]
          [how next-step] [["learning" rt/step]
                           ["restored" #(rt/step (rt/restore (rt/snapshot %)))]
                           ["frozen on the way" #(rt/step (cond-> % (= 2 (:step %)) rt/freeze))]]]
    (testing (str end ", " how)
      (let [seen (atom [])
            opts (-> (starting-over (synthetic-opts) end)
                     (assoc-in [:config :attention] {})
                     (assoc-in [:config :focus-gating?] true))
            hear (:regions (::rt/collaborators (rt/make-runtime opts)))
            opts (assoc opts :collaborators
                        {:regions (fn [state ctx]
                                    (swap! seen conj {:features (vec (:features ctx))
                                                      :precisions (:observation-precisions ctx)
                                                      :focus (get-in ctx [:observation :attention :focus])
                                                      :kept (vec (get-in ctx [:attention :prev-focus]))})
                                    (hear state ctx))})
            _ (nth (iterate next-step (rt/make-runtime opts)) 9)
            episodes (partition 3 @seen)]
        (is (= [[] []] ((juxt :focus :kept) (ffirst episodes))))
        (is (= (repeat 2 (ffirst episodes)) (map first (rest episodes))))
        (is (every? (comp seq :focus) (mapcat rest episodes)) "within an episode it lasts")))))

(deftest the-first-frame-is-taken-in-once
  (doseq [[id sense] (update-in senses-with-a-memory [:calls 1 0] conj {:time 2 :bytes 10})
          :let [alone (butlast (sensed-alone sense))]]
    (testing id
      (is (= alone (take (count alone)
                         (sensed-by-agent sense {:end :terminal? :next-step rt/step})))))))

(defn- learned-state [runtime]
  (let [snapshot (rt/snapshot runtime)]
    {:models (select-keys snapshot [:spatial-pooler :scope :regions :beliefs
                                    :habitual :curiosity :credit
                                    :spatial-layout :consolidation])
     :registry (get-in snapshot [:grounding :registry])
     :inference (mapv #(get-in snapshot (into [:inference] %))
                      [[:learner :model] [:emission] [:state-discovery]])
     :hierarchy (mapv #(select-keys % [:registry :basin-map :semimarkov])
                      (get-in snapshot [:hierarchy :levels]))
     :htm (ck/encode-tm (tm/reset (:htm snapshot)))}))

(defn- readable [x]
  (walk/prewalk #(cond (and (some? %) (.isArray (class %))) (vec %)
                        (instance? clojure.lang.IDeref %) nil
                        :else %)
                 x))

(deftest a-frozen-agent-learns-nothing
  (doseq [make [#(synthetic-opts) #(integration-opts)
                #(terminal-opts {:deferred? true})
                #(terminal-opts {:deferred? false})]]
    (let [frozen (rt/make-runtime (assoc-in (make) [:config :learn?] false))
          before (readable (learned-state frozen))
          after (rt/advance frozen 9)]
      (is (= 9 (:step after)))
      (doseq [k (keys before)]
        (is (= (get before k) (get (readable (learned-state after)) k))
            (str k " unchanged")))
      (is (not= before (readable (learned-state (rt/advance (rt/make-runtime (make)) 9))))
          "the same run does learn when allowed to"))))

(deftest a-trained-agent-can-be-frozen
  (let [trained (rt/advance (rt/make-runtime (integration-opts)) 5)
        frozen (rt/freeze (rt/restore (rt/snapshot trained)))
        before (readable (learned-state frozen))
        after (rt/advance frozen 6)]
    (is (= 11 (:step after)))
    (is (= before (readable (learned-state after))))
    (is (not= before (readable (learned-state (rt/advance trained 6)))))))

(deftest a-frozen-agent-is-not-curious-about-what-it-cannot-learn
  (let [trained (rt/advance (rt/make-runtime (integration-opts)) 5)
        weights (fn [r]
                  (set (map #(select-keys (:terms %) [:outcome-novelty-weight
                                                      :transition-novelty-weight])
                            (vals (get-in (rt/step r)
                                          [:decision :efe :candidate-scores])))))]
    (is (= #{{:outcome-novelty-weight 0.0 :transition-novelty-weight 0.0}}
           (weights (rt/freeze (rt/restore (rt/snapshot trained))))))
    (is (= #{{:outcome-novelty-weight 1.0 :transition-novelty-weight 1.0}}
           (weights trained)))))

(def ^:private beside-the-habit
  "Everything that can learn beside the habit."
  {:credit {} :curiosity {}
   :arbiter {:actions 4 :feature-width 64 :prior-var 0.04
             :sigma2 0.01 :explore :greedy :tau 1.0}
   :skill {:width 64 :actions 4 :mode :lags :horizon 1}
   :attention {:items [:cam/tile-mean]}})

(defn- learned-beside-the-habit [runtime]
  (update-vals (select-keys runtime (keys beside-the-habit)) readable))

(defn- two-groups-opts
  "An agent with the `learners` beside its habit, that takes the `decisions`
  given, over an action in each of two groups."
  [learners decisions]
  (let [left (atom decisions)]
    (-> (synthetic-opts)
        (assoc :action-space
               (sm/action-space [{:id :act :actions 2} {:id :gaze :actions 2}]
                                {:bits-per-action 6}))
        (assoc-in [:env :step]
                  (fn [env _] {:env (update env :state #(- 1 (long %)))
                               :reward 1.0 :outcome 1 :drive-reduction 0.3}))
        (update :config merge (select-keys beside-the-habit learners))
        (assoc :collaborators
               {:decision (fn [_] (assoc (ffirst (swap-vals! left rest)) :phi [0 1 2]))}))))

(deftest without-a-habit-all-else-still-learns
  (let [start #(rt/make-runtime (two-groups-opts (keys beside-the-habit)
                                                 (repeat {:action 1 :action-vector [0 1]})))
        with-habit (rt/advance (start) 2)
        without (rt/advance (assoc (start) :habitual nil) 2)]
    (doseq [[k learned] (learned-beside-the-habit with-habit)]
      (is (not= (get (learned-beside-the-habit (start)) k) learned) (str k " learns"))
      (is (= learned (get (learned-beside-the-habit without) k))
          (str k " learns the same without a habit")))
    (is (nil? (:habitual without)) "no habit is made up")
    (is (nil? (:habitual-pending without)))))

(deftest all-that-learns-learns-the-same-from-an-action-given-per-group
  (doseq [learners [[:credit :curiosity :attention] (keys beside-the-habit)]
          action [[0 1] {:act 0 :gaze 1}]
          :let [start #(rt/make-runtime (two-groups-opts learners (repeat %)))
                ;; the same joint action by its number
                numbered (rt/advance (start {:action 1 :action-vector [0 1]}) 2)
                after (rt/advance (start {:action action}) 2)]]
    (doseq [[k learned] (learned-beside-the-habit numbered)]
      (is (not= (get (learned-beside-the-habit (start {})) k) learned) (str k " learns"))
      (is (= learned (get (learned-beside-the-habit after) k))
          (str k " learns the same from " action)))
    (is (not= (:habitual (start {})) (:habitual numbered)))
    (is (= (:habitual numbered) (:habitual after)))
    (is (= (:habitual-pending numbered) (:habitual-pending after)))))

(deftest an-action-given-per-group-is-the-joint-action-of-its-number
  (let [;; the agent after some steps, and which actions its world was told of
        run (fn [opts action]
              (let [told (atom [])
                    by-its-parts (fn [step]
                                   (fn [env {:keys [action-vector] :as given}]
                                     (swap! told conj (:action given))
                                     (step env (assoc given :action (peek action-vector)))))
                    r (-> opts
                          (assoc :action-space
                                 (sm/action-space [{:id :act :actions 2} {:id :gaze :actions 2}]
                                                  {:bits-per-action 6})
                                 :collaborators {:decision (constantly (assoc action :phi [0 1 2]))})
                          (update-in [:env :step] by-its-parts)
                          rt/make-runtime
                          (rt/advance 3))]
                [@told (dissoc (runtime-key r) :telemetry)]))]
    (doseq [[label opts] {"plain" (synthetic-opts), "grounded" (integration-opts)}
            :let [[told :as by-number] (run opts {:action 1 :action-vector [0 1]})]]
      (is (= [1 1 1] told))
      (doseq [action [[0 1] {:act 0 :gaze 1}]]
        (is (= by-number (run opts {:action action})) (str label " " action)))))
  (let [space (sm/action-space (map #(hash-map :id %1 :actions %2) [:act :gaze :grip] [2 3 2])
                               {:bits-per-action 1})]
    (is (= (range 12)
           (map #(@#'rt/joint-action-number space (sm/decode-joint-action space %)) (range 12))))))

(deftest what-an-action-was-worth-is-learned-whatever-is-done-next
  (let [run (fn [& actions]
              (-> (two-groups-opts [] (map #(hash-map :action % :action-vector [0 1]) actions))
                  rt/make-runtime
                  (rt/advance (count actions))
                  :habitual))]
    (is (= [1] (keys (:weights (run 1 1)))))
    (is (= (run 1 1) (run 1 [0 1])))
    (is (= (run 1 1 1) (run 1 [0 1] 1)) "one that is given per group as well")))

(deftest what-a-need-gained-is-learned-from-with-or-without-credit
  (let [learned-from (comp :reward :habitual-pending)]
    (doseq [learners [{} {:credit {}} {:curiosity {}} {:credit {} :curiosity {}}]]
      (is (= 1.3 (learned-from (rt/step (rt/make-runtime
                                         (update (synthetic-opts) :config merge learners)))))
          (str "the reward of 1.0 and the 0.3 that a drive fell, with " learners)))
    (testing "the agent feels it itself if the environment says nothing"
      (let [start #(rt/make-runtime
                    (with-env-step (integration-opts) (fn [res] (dissoc res :reward :drive-reduction))))
            {:keys [needs-config prev-need-values need-values] :as after} (rt/step (start))
            gained (goals/goal-reward needs-config prev-need-values need-values)]
        (is (pos? gained))
        (is (= gained (learned-from after)))
        (is (seq (:weights (:habitual (rt/advance (start) 2))))
            "a habit forms from needs alone")))))

(deftest runtime-homeostatic-agenda-grounding-integration
  (let [opts (integration-opts)
        r0 (rt/make-runtime opts)
        r1 (rt/step (rt/restore (rt/snapshot r0)))
        key-r1 (runtime-key r1)
        r2 (rt/step r1)
        snap (rt/snapshot r2)
        r3 (rt/step r2)
        r3b (rt/step (rt/restore snap))
        reset1 (rt/step (rt/reset r2))]
    (is (some? (:agenda r0)))
    (is (some? (:grounding r0)))
    (is (= 2 (count (:needs (:outcome-schema (:grounding r0))))))
    (testing "critical health dominates and drives grounded EFE choice"
      (is (= :health (:agenda-active (:telemetry r1))))
      (is (= [0] (:action-vector (:decision r1))))
      (is (pos? (double (get-in r1 [:drive-features :total-drive]))))
      (is (= #{:efe :habitual}
             (set (keys (get-in r1 [:decision :selection :proposal-scores])))))
      (is (nil? (:skill r1)))
      (is (nil? (:curiosity r1)))
      (is (nil? (:credit r1)))
      (is (some? (get-in r1 [:observation :drive-features])))
      (is (= (double (get-in r1 [:drive-features :total-drive]))
             (double (:total-drive (:telemetry r1)))))
      (is (sm/validate-state (dissoc r1 :holon.sensorimotor.runtime/config
                                     :holon.sensorimotor.runtime/collaborators))))
    (testing "after health resolves ammo promotes and drives the next choice"
      (is (= :ammo (:agenda-active (:telemetry r2))))
      (is (= [1] (:action-vector (:decision r2))))
      (is (= 0.0 (double (get-in r2 [:drive-features :needs :health :drive])))))
    (testing "grounding binds dynamic rooms and snapshot/restore is whole-loop"
      (is (some? (get-in r2 [:grounding :registry :id->state :scope/b])))
      (is (= (runtime-key r3) (runtime-key r3b))
          "whole-loop snapshot/restore includes agenda, grounding and hierarchy")
      (let [b (vec (get-in r3 [:decision :efe :state-belief]))]
        (is (= 2 (count b)))
        (is (< (Math/abs (- 1.0 (reduce + 0.0 b))) 1e-8))
        (is (= b (vec (get-in r3 [:inference :last-decision :state-belief])))))
      (is (= key-r1 (runtime-key reset1))
          "reset rebuilds all integrated component state deterministically"))))

(deftest decision-combines-skill-proposal-over-shared-action-space
  (let [as (sm/action-space [{:id :act :actions 2}])
        sel {:scores {0 -0.1 1 -2.0} :uncertainty 0.9}
        skill {:scores {0 -5.0 1 5.0}}
        res (decision/combine-proposals
             sel {:skill skill
                  :action-space as
                  :log-habitual-weight 0.0
                  :log-arbiter-precision 0.0
                  :log-efe-precision 0.1
                  :log-skill-weight 1.0
                  :planning-uncertainty 0.1
                  :selection-mode :argmax})
        res-efe (decision/combine-proposals
                 sel {:skill skill
                      :action-space as
                      :log-habitual-weight 0.0
                      :log-arbiter-precision 0.0
                      :log-efe-precision 1.0
                      :log-skill-weight 0.1
                      :planning-uncertainty 0.1
                  :selection-mode :argmax})]
    (is (= 1 (:action res)) "strong skill weight can select its preferred action")
    (is (= [1] (:action-vector res)))
    (is (= 0 (:action res-efe)) "EFE dominates when its precision is higher")
    (is (= {0 -5.0 1 5.0} (:skill (:proposal-scores res))))
    (is (= :log-linear (:combination-mode res)))
    (is (< (get-in res [:weights :efe]) (get-in res-efe [:weights :efe])))
    (is (> (get-in res [:weights :skill])
           (get-in res-efe [:weights :skill])))))


(deftest joint-sdr-encodes-drive-feature-block-lanes
  (let [needs [{:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1 :floor-penalty 1.0}
               {:id :ammo :setpoint 1.0 :range [0.8 1.0] :weight 1.0
                :exponent 1.0 :floor 0.1 :floor-penalty 1.0}]
        df (goals/drive-features needs {:health 0.3 :ammo 1.0})
        blocks (vec (concat [{:id :htm :width 4 :modality :htm}
                             {:id :region :width 2 :modality :region}]
                            (goals/drive-block-descriptors needs)))
        desc (sm/feature-space-descriptor blocks)
        bits (vec (rt/standard-joint-sdr desc {} {:drive-features df
                                                  :htm {} :regions {}}))
        norm-block (get-in desc [:blocks :drive-health-normalized])
        def-block (get-in desc [:blocks :drive-health-deficit])
        drive-block (get-in desc [:blocks :drive-health-drive])
        off-norm (:offset norm-block)
        off-deficit (:offset def-block)
        norm-range (set (range off-norm (+ off-norm (:width norm-block))))
        def-range (set (range off-deficit (+ off-deficit (:width def-block))))
        healthy (vec (rt/standard-joint-sdr
                      desc {}
                      {:drive-features (goals/drive-features
                                        needs {:health 1.0 :ammo 1.0})
                       :htm {} :regions {}}))
        low (vec (rt/standard-joint-sdr
                  desc {}
                  {:drive-features (goals/drive-features needs {:health 0.01 :ammo 1.0})
                   :htm {} :regions {}}))
        high (vec (rt/standard-joint-sdr
                   desc {}
                   {:drive-features (goals/drive-features needs {:health 0.99 :ammo 1.0})
                    :htm {} :regions {}}))]
    (is (> (long (:width norm-block)) 1) "drive blocks are graded width > 1")
    (is (some def-range bits)
        "positive deficit lane activates bits inside its own graded block")
    (is (not-any? norm-range bits)
        "zero normalized lane stays inactive")
    (is (some norm-range healthy) "healthy value activates normalized block bits")
    (is (not-any? (set (range (:offset def-block)
                              (+ (:offset def-block) (:width def-block))))
                  healthy)
        "healthy drive produces no active deficit bits")
    (is (not= (set (filter norm-range high))
              (set (filter norm-range low)))
        "99% and 1% health activate distinct graded bits")))


(deftest runtime-default-scope-observation-clamps-negative-reward
  (let [base (synthetic-opts)
        opts (-> base
                 (update :config dissoc :scope-observation-fn)
                 (assoc :env (update (:env base) :step
                                     (fn [f]
                                       (fn [env action]
                                         (assoc (f env action) :reward -0.2))))))]
    (is (= 2 (:step (rt/advance (rt/make-runtime opts) 2)))
        "negative env rewards are clamped for non-negative scope observations")))


(deftest runtime-tm-activation-precedes-decision-and-depolarize-follows-action
  (let [order (atom [])
        opts (synthetic-opts)
        as (:action-space opts)
        cfg (:config opts)
        std (rt/standard-collaborators {:action-space as
                                        :descriptor (:descriptor opts)
                                        :config cfg})
        wrapped (assoc std
                       :temporal-memory
                       (fn [tm ctx]
                         (swap! order conj [:tm (:step ctx) (:prev-action ctx)])
                         ((:temporal-memory std) tm ctx))
                       :decision
                       (fn [ctx]
                         (swap! order conj [:decision (:step ctx)])
                         ((:decision std) ctx))
                       :efference-copy
                       (fn [tm ctx]
                         (swap! order conj [:efference (:step ctx)
                                            (:action-vector ctx)])
                         ((:efference-copy std) tm ctx)))
        r0 (rt/make-runtime (assoc opts :collaborators wrapped))
        r1 (rt/step r0)
        av (get-in r1 [:decision :action-vector])
        chosen (sm/encode-action-sdr as av)]
    (is (= [[:tm 0 nil] [:decision 0] [:efference 0 av]] @order)
        "TM activates/learns before decision and depolarizes after action selection")
    (is (= (vec chosen) (vec (get-in r1 [:htm :prev-action-input])))
        "TM efference copy stores the action chosen this tick")
    (is (some? (get-in r1 [:htm :predicted-cells]))
        "post-decision prediction updates TM predicted cells for next tick")))


(deftest runtime-urgency-and-focus-gating
  (testing "urgency uses prior observed needs and changes across ticks"
    (let [opts (integration-opts)
          r0 (rt/make-runtime opts)
          r1 (rt/step r0)
          r2 (rt/step (rt/restore (rt/snapshot r1)))]
      (is (pos? (double (get-in r2 [:observation :drive-features :needs :health
                                    :urgency])))
          "decision-time drive features show nonzero urgency after a need change")))
  (testing "focus gating is opt-in and preserves sensory by default"
    (let [base (synthetic-opts)
          env (:env base)
          env' (update env :observe
                       (fn [f]
                         (fn [e]
                           (assoc (f e) :attention {:focus [:cam/tile-mean]}))))
          capture-features
          (fn [opts]
            (let [std (rt/standard-collaborators
                       {:action-space (:action-space opts)
                        :descriptor (:descriptor opts)
                        :config (:config opts)})
                  seen (atom nil)
                  collab (assoc std :spatial-pooler
                                (fn [sp-state ctx]
                                  (reset! seen (vec (:features ctx)))
                                  ((:spatial-pooler std) sp-state ctx)))]
              (rt/step (rt/make-runtime
                        (assoc opts :collaborators collab)))
              @seen))
          default-fs (capture-features (assoc base :env env'))
          optin-fs (capture-features
                    (assoc base :env env'
                           :config (assoc (:config base) :focus-gating? true)))
          custom-fs (capture-features
                     (assoc base :env env'
                            :config (assoc (:config base)
                                           :focus-gate-fn
                                           (fn [{:keys [features]}]
                                             (vec (take 1 features))))))
          r-full (rt/step (rt/make-runtime (assoc base :env env')))
          full-features (vec (sensory/observation->features
                              (:sensory (:observation r-full))
                              (:feature-space base)))]
      (is (seq default-fs))
      (is (= (set full-features) (set default-fs))
          "default attention focus never zeroes sensory features")
      (is (= (set full-features) (set optin-fs))
          "focus down-weights inference precision without starving the spatial pooler")
      (is (= [(first full-features)] custom-fs)
          "custom :focus-gate-fn hook is honored"))))


(deftest runtime-preserves-region-id-in-action-transitions
  (let [base (synthetic-opts)
        env (:env base)
        env' (update env :step
                     (fn [f]
                       (fn [e a]
                         (let [r (f e a)]
                           (assoc r :transition
                                  (assoc (:transition r) :region-id :region:custom))))))
        opts (assoc base :env env')
        r1 (rt/step (rt/make-runtime opts))
        r2 (rt/step (rt/restore (rt/snapshot r1)))
        last-transitions (:region-last-transitions (:regions r2))]
    (is (= :region:custom (:region-id (:pending-transition r1)))
        "pending action transition keeps region-id")
    (is (contains? last-transitions :region:custom)
        "region shock lookup state keys the transition by region-id")
    (is (not (contains? last-transitions :holon.region.state/default))
        "multi-region fallback key is not used when region-id is present")))


(deftest runtime-recurring-concern-aging-and-health-to-ammo-promotion
  (let [base (integration-opts)
        env (:env base)
        env' (assoc env
                    :initial {:room :scope/a :health 0.1 :ammo 0.5 :tick 0}
                    :observe (fn [{:keys [room health ammo tick]}]
                               {:inputs {:cam (slice-frame :a)}
                                :need-values {:health health :ammo ammo}
                                :curiosity-key :shared
                                :decision-state 0
                                :needs {:energy 0.5} :drives {:drive 0.8}})
                    :step (fn [env {:keys [action]}]
                            (let [t (inc (long (:tick env 0)))
                                  h0 (double (:health env 0.1))
                                  am0 (double (:ammo env 0.5))
                                  am1 (+ 0.5 (if (even? t) 0.01 0.0))
                                  h1 (if (>= t 5) 1.0 h0)
                                  room1 :scope/a]
                              {:env (assoc env :health h1 :ammo am1 :room room1 :tick t)
                               :reward 0.0 :terminal? false
                               :need-deltas {:health (- h1 h0) :ammo (- am1 am0)}
                               :need-values {:health h1 :ammo am1}
                               :outcome-signals {:health 0.0 :ammo 0.0}
                               :drive-reduction 0.0
                               :signals {:drive-reduction 0.0 :env-reward 0.0
                                         :feedback 0.0 :curiosity 0.0}
                               :transition {:action 0 :state 0 :next-state 0 :outcome 0
                                            :state-id (:room env) :next-state-id room1
                                            :reward 0.0}})))
        cfg (assoc (:config base)
                   :agenda {:max-entries 8 :hysteresis 0.05 :ttl 1000
                            :floor 0.001 :decay-rate 0.0 :aging-rate 0.1
                            :aging-cap 2.0
                            :weights {:drive 1.0 :magnitude 0.0 :surprise 0.0
                                      :assoc 0.0 :curiosity 0.0 :cost 0.0}})
        r1 (rt/step (rt/make-runtime (assoc base :env env' :config cfg)))
        r3 (rt/advance (rt/restore (rt/snapshot r1)) 2)
        r5 (rt/advance (rt/restore (rt/snapshot r3)) 2)
        r6 (rt/step (rt/restore (rt/snapshot r5)))
        ea1 (get-in r1 [:agenda :entries :ammo])
        ea3 (get-in r3 [:agenda :entries :ammo])
        ea5 (get-in r5 [:agenda :entries :ammo])]
    (is (= :health (:agenda-active (:telemetry r1))))
    (is (= :health (:agenda-active (:telemetry r5)))
        "unserved health stays active while ammo waits")
    (is (= 0 (long (:age ea1))))
    (is (= 2 (long (:age ea3)))
        "recurring ammo candidate keeps accumulating waiting age")
    (is (= 1 (long (:age-base-tick ea3)))
        "candidate field changes do not reset ammo waiting baseline")
    (is (> (double (:score ea5)) (double (:score ea1)))
        "recurring pending ammo receives aging lift across ticks")
    (is (= :ammo (:agenda-active (:telemetry r6)))
        "healthy health resolves and ammo promotes")
    (let [ea6 (get-in r6 [:agenda :entries :ammo])]
      (is (zero? (long (:age ea6)))
          "promoted active concern resets waiting age for its active tenure")
      (is (= (long (get-in r6 [:agenda :tick])) (long (:age-base-tick ea6)))))))


(deftest runtime-focus-gating-maps-agenda-need-ids-to-drive-blocks
  (let [base (synthetic-opts)
        aux-spec {:id :aux
                  :observe (fn [state _]
                             [state {:blocks
                                     {:drive-health-normalized
                                      {:modality :drive :width 4 :sdr [1 2]}}
                                     :scalars {}}])}
        hud-spec {:id :hud
                  :observe (fn [state _]
                             [state {:blocks
                                     {:health {:modality :hud :width 4
                                               :sdr [0 2 3]}}
                                     :scalars {}}])}
        adapters (into (:adapters base)
                       [{:id :aux :adapter aux-spec}
                        {:id :hud :adapter hud-spec}])
        [pipe obs] (sensory/pipeline-observe
                    (sensory/make-pipeline adapters)
                    {:cam (slice-frame :a) :aux {} :hud {}})
        space (holon.agent.features/make-space
               (sensory/observation->feature-blocks obs))
        need {:id :health :setpoint 1.0 :range [0.5 1.0] :weight 1.0
              :exponent 1.0 :floor 0.1}
        env (:env base)
        orig-observe (:observe env)
        orig-step (:step env)
        env' (assoc env
                    :observe (fn [e]
                               (assoc (orig-observe e)
                                      :inputs {:cam (slice-frame :a)
                                               :aux {} :hud {}}
                                      :need-values {:health 0.2}))
                    :step (fn [e a]
                            (let [r (orig-step e a)]
                              (assoc r :need-values {:health 0.2}
                                     :need-deltas {:health 0.0}))))
        cfg (assoc (:config base)
                   :needs [need]
                   :agenda {:max-entries 4 :floor 0.001 :decay-rate 0.0
                            :hysteresis 0.0 :weights {:drive 1.0}})
        run-with (fn [config]
                   (let [std (rt/standard-collaborators
                              {:action-space (:action-space base)
                               :descriptor (:descriptor base)
                               :config config})
                         seen (atom nil)
                         collab (assoc std :spatial-pooler
                                       (fn [sp-state ctx]
                                         (reset! seen (vec (:features ctx)))
                                         ((:spatial-pooler std) sp-state ctx)))
                         opts (-> base
                                  (assoc :adapters adapters
                                         :feature-space space
                                         :env env' :config config)
                                  (assoc :collaborators collab))
                         r (rt/step (rt/make-runtime opts))]
                     {:r r :fs @seen}))
        default-run (run-with cfg)
        optin-run (run-with (assoc cfg :focus-gating? true))
        r (:r default-run)
        fs (:fs default-run)
        optin-fs (:fs optin-run)
        full-features (vec (sensory/observation->features
                            (:sensory (:observation r)) space))
        cam-block (get-in space [:blocks :cam/tile-mean])
        cam-lo (long (:offset cam-block))
        cam-hi (+ cam-lo (long (:width cam-block)))
        aux-block (get-in space [:blocks :aux/drive-health-normalized])
        aux-lo (long (:offset aux-block))
        aux-hi (+ aux-lo (long (:width aux-block)))
        hud-block (get-in space [:blocks :hud/health])
        hud-lo (long (:offset hud-block))
        hud-hi (+ hud-lo (long (:width hud-block)))]
    (is (= [:health] (vec (:agenda-focus (:telemetry r))))
        "agenda produces health focus without env attention block ids")
    (is (= (set full-features) (set fs))
        "agenda health focus retains visual, HUD and drive features by default")
    (is (some #(and (>= (long %) cam-lo) (< (long %) cam-hi)) fs)
        "visual tile features remain active under health focus")
    (is (some #(and (>= (long %) aux-lo) (< (long %) aux-hi)) fs))
    (is (some #(and (>= (long %) hud-lo) (< (long %) hud-hi)) fs))
    (is (= (set full-features) (set optin-fs))
        "even opt-in need focus does not black out unrelated sensory modalities")))

(deftest runtime-validation-flag-gates-state-validation
  (let [base (synthetic-opts)
        unvalidated (rt/make-runtime base)
        validated (rt/make-runtime (assoc base :validate? true))
        calls (atom 0)
        orig sm/validate-state
        wrapped (fn [state] (swap! calls inc) (orig state))]
    (let [r-unval (rt/restore (rt/snapshot unvalidated))
          r-val (rt/restore (rt/snapshot validated))]
      (reset! calls 0)
      (with-redefs [sm/validate-state wrapped]
        (rt/step r-unval))
      (is (= 0 @calls)
          "default production path skips full state validation per tick")
      (reset! calls 0)
      (with-redefs [sm/validate-state wrapped]
        (rt/step r-val))
      (is (= 3 @calls)
          "debug :validate? runtime validates input and output states each tick"))
    (testing "public step contract errors stay deterministic with validation"
      (is (thrown? Exception (rt/step (assoc (rt/restore (rt/snapshot validated))
                                             :observation {:schema-version 99})))))
    (testing "validation flag survives snapshot/restore/reset"
      (let [snap (rt/snapshot validated)
            restored (rt/restore snap)
            reset (rt/reset validated)]
        (is (true? (get-in restored [:holon.sensorimotor.runtime/config :validate?])))
        (is (true? (get-in reset [:holon.sensorimotor.runtime/config :validate?])))
        (let [r-restored (rt/restore (rt/snapshot restored))]
          (reset! calls 0)
          (with-redefs [sm/validate-state wrapped]
            (rt/step r-restored))
          (is (= 3 @calls)))))))

(deftest runtime-reuses-canonical-observation-without-revalidation
  (let [base (synthetic-opts)
        runtime (rt/make-runtime base)
        calls (atom 0)
        orig sensory/canonical-observation
        wrapped (fn [& args] (swap! calls inc) (apply orig args))]
    (reset! calls 0)
    (with-redefs [sensory/canonical-observation wrapped]
      (rt/step (rt/restore (rt/snapshot runtime))))
    (is (= 2 @calls)
        "one step canonicalizes only the sensor observation and fused observation")
    (let [r (rt/step (rt/restore (rt/snapshot runtime)))]
      (is (= sm/observation-schema-version (get-in r [:observation :schema-version])))
      (is (vector? (get-in r [:observation :sensory :block-order])))
      (is (every? keyword? (vec (:features (:telemetry r))))))))


(deftest runtime-step-perf-hook
  (let [base (synthetic-opts)
        n 40
        measure (fn [opts]
                  (let [r0 (rt/make-runtime opts)
                        r1 (rt/advance r0 5)
                        t0 (System/nanoTime)
                        _ (rt/advance r1 n)]
                    (/ (- (System/nanoTime) t0) 1.0e6 (double n))))
        unvalidated (measure base)
        validated (measure (assoc base :validate? true))]
    (println (format "runtime step: %.3f ms/step (validate? false), %.3f ms/step (validate? true)"
                     (double unvalidated) (double validated)))
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< unvalidated 50.0)
          (str "unvalidated runtime step should stay under 50ms, was " unvalidated))
      (is (< validated 60.0)
          (str "validated runtime step should stay under 60ms, was " validated)))))


(defn- fake-htm-state [active-cols pred-cols]
  {:params {:cells-per-column 1 :mode :sequence}
   :active-cells (long-array (vec active-cols))
   :winner-cells (long-array (vec active-cols))
   :predicted-cells (long-array (vec pred-cols))
   :prev-predicted-cells (long-array (vec pred-cols))
   :predicted-active-cells (long-array [])
   :lru-step 0})

(defn- curiosity-timing-opts
  ([bursts] (curiosity-timing-opts bursts nil))
  ([bursts explicit-error]
   (let [base (synthetic-opts)
         env (:env base)
         env' (-> env
                  (assoc :initial (assoc (:initial env) :tick 0))
                  (update :observe
                          (fn [f]
                            (fn [e]
                              (assoc (f e)
                                     :curiosity-key (keyword (str "key-" (:tick e 0)))))))
                  (update :step
                          (fn [f]
                            (fn [e a]
                              (let [r (f e a)]
                                (cond-> (assoc r :env (assoc (:env r)
                                                             :tick (inc (long (:tick e 0)))))
                                  (some? explicit-error)
                                  (assoc :prediction-error explicit-error)))))))
         cfg (assoc (:config base)
                    :curiosity {:beta 0.5 :max-bonus 1.0 :critical-drive 0.75
                                :uncertainty-weight 0.0 :progress-rate 1.0
                                :max-keys 16})
         std (rt/standard-collaborators
              {:action-space (:action-space base)
               :descriptor (:descriptor base)
               :config cfg})
         collab (assoc std
                       :temporal-memory
                       (fn [tm ctx]
                         (fake-htm-state [0 1 2 3]
                                         (nth bursts (long (:step ctx)) [])))
                       :efference-copy
                       (fn [tm ctx]
                         [(fake-htm-state [0 1 2 3] []) nil]))]
     (assoc base :env env' :config cfg :collaborators collab))))

(defn- soft-reset-opts []
  (let [base (integration-opts)
        env (:env base)
        env' (assoc env
                    :initial {:room :scope/a :health 0.1 :ammo 1.0 :step 0}
                    :observe (fn [{:keys [health ammo]}]
                               {:inputs {:cam (slice-frame :a)}
                                :need-values {:health health :ammo ammo}
                                :curiosity-key :soft-reset
                                :decision-state 0
                                :needs {:energy 0.5} :drives {:drive 0.8}})
                    :step (fn [env {:keys [action]}]
                            (let [step (inc (long (:step env 0)))
                                  terminal? (= step 2)
                                  h0 (double (:health env 0.1))
                                  a0 (double (:ammo env 1.0))
                                  h1 (if terminal? 1.0 h0)
                                  a1 (if terminal? 1.0 a0)]
                              {:env (assoc env :step step :health h1 :ammo a1)
                               :reward (if terminal? 1.0 0.0)
                               :terminal? terminal?
                               :need-values {:health h1 :ammo a1}
                               :need-deltas {:health (- h1 h0) :ammo (- a1 a0)}
                               :outcome-signals {:health (if terminal? 0.9 0.0)
                                                 :ammo 0.0}
                               :drive-reduction (if terminal? 0.9 0.0)
                               :signals {:drive-reduction (if terminal? 0.9 0.0)
                                         :env-reward (if terminal? 1.0 0.0)
                                         :feedback 0.0 :curiosity 0.0}
                               :transition {:action action :state 0 :next-state 0
                                            :outcome 0 :state-id (:room env)
                                            :next-state-id (:room env)
                                            :reward (if terminal? 1.0 0.0)}})))]
    (assoc base :env env')))


(defn- with-external-reward [opts]
  (let [schema (grounding/make-outcome-schema
                (get-in opts [:config :needs]) []
                {:factored? true :reward {:id :external}})
        old (get-in opts [:initial :regions :action-model])
        model (assoc (belief/make-action-model
                      {:actions (:actions old) :states (:states old)
                       :outcome-schema schema :prior (:prior old) :forget (:forget old)})
                     :transition-counts (:transition-counts old))]
    (-> opts
        (assoc-in [:initial :regions :action-model] model)
        (update :config dissoc :preferences)
        (assoc-in [:config :grounding :reward] {:id :external}))))

(deftest the-agent-knows-itself-when-a-need-was-met
  (let [opts (-> (soft-reset-opts)
                 with-external-reward
                 (assoc-in [:config :consolidation :enabled?] true))
        saved (fn [opts]
                (let [r (rt/step (rt/step (rt/make-runtime opts)))
                      state (:consolidation r)
                      t (last (concat (:baseline state) (:pending state)))]
                  (mapv :drive-reduction (:steps t))))
        step (get-in opts [:env :step])
        [quiet met] (saved (assoc-in opts [:env :step]
                                     (fn [env action] (dissoc (step env action) :drive-reduction))))]
    (is (== 0.0 quiet) "nothing changed in the first step")
    (is (pos? met) "health went from 0.1 to 1.0")
    (is (= [0.0 0.9] (saved opts)) "what the environment says goes first")))

(deftest runtime-terminal-soft-episode-reset
  (let [opts (-> (soft-reset-opts)
                 with-external-reward
                 (assoc-in [:config :consolidation :enabled?] true))
        r1 (rt/step (rt/make-runtime opts))
        r2 (rt/step (rt/restore (rt/snapshot r1)))
        r2-snap (rt/snapshot r2)
        r3 (rt/step r2)
        r3-restored (rt/step (rt/restore r2-snap))
        htm2 (:htm r2)
        htm3 (:htm r3)
        attn2 (:attention r2)
        reset0 (rt/reset r2)]
    (is (false? (:terminal? r1)))
    (is (true? (:terminal? r2)))
    (is (= 2 (get-in r2 [:grounding :last-grounded :outcome :reward/external])))
    (is (nil? (:prev-action r2))
        "terminal soft reset clears prev-action")
    (is (= {} (:prev-need-values r2))
        "terminal soft reset clears prev-need-values to avoid cross-episode urgency")
    (is (zero? (alength ^longs (:active-cells htm2)))
        "terminal TM active activity reset via tm/reset")
    (is (zero? (alength ^longs (:winner-cells htm2))))
    (is (zero? (alength ^longs (:predicted-cells htm2))))
    (is (zero? (alength ^longs (:prev-action-input htm2)))
        "terminal TM action context cleared for next episode")
    (is (pos? (long (get-in htm2 [:basal :seg-count])))
        "TM learned connections preserved across soft reset")
    (is (nil? attn2))
    (is (seq (:weights (:habitual r2)))
        "habitual learned prior weights exist at terminal")
    (is (seq (:weights (:habitual r3)))
        "habitual learned prior persists into next episode")
    (is (pos? (long (get-in htm3 [:basal :seg-count]))))
    (is (zero? (alength ^longs (:prev-predicted-cells htm3)))
        "first spawn activation has no prior prediction from terminal frame")
    (is (zero? (double (get-in r3 [:observation :drive-features :needs
                                   :health :urgency])))
        "no urgency spike across health reset into new episode")
    (is (= (runtime-key r3) (runtime-key r3-restored))
        "snapshot/restore parity across terminal soft reset")
    (is (= {} (:weights (:habitual reset0)))
        "full runtime reset still wipes learned weights")
    (is (= 0 (long (get-in reset0 [:htm :basal :seg-count])))
        "full runtime reset still wipes TM learned connections")))


(defn- grounding-state-env
  [{:keys [room health ammo step]}]
  {:room room :health health :ammo ammo :step step})

(deftest runtime-resolves-current-grounded-state-before-planning
  (testing "step 0 resolves observation-derived state instead of prior index 0"
    (let [base (integration-opts)
          [reg0 _] (grounding/ensure-state
                    (grounding/make-state-registry {:max-active 2})
                    :scope/other)
          cfg (assoc-in (:config base) [:grounding :registry] reg0)
          env (:env base)
          step (fn [env _]
                 (let [h0 (double (:health env 0.1))
                       a0 (double (:ammo env 0.6))
                       h1 (min 1.0 (+ h0 0.4))]
                   {:env (assoc env :health h1 :ammo a0 :step (inc (long (:step env 0))))
                    :reward 0.0 :terminal? false
                    :need-values {:health h1 :ammo a0}
                    :need-deltas {:health (- h1 h0) :ammo 0.0}
                    :outcome-signals {:health 0.4 :ammo 0.0}
                    :drive-reduction 0.4
                    :signals {:drive-reduction 0.4 :env-reward 0.0
                              :feedback 0.0 :curiosity 0.0}
                    :transition {:action 0 :state 0 :next-state 0 :outcome 0
                                 :state-id :scope/a :next-state-id :scope/a
                                 :reward 0.0}}))
          env' (assoc env
                      :initial {:room :scope/a :health 0.1 :ammo 0.6 :step 0}
                      :observe (fn [{:keys [room health ammo]}]
                                 {:inputs {:cam (slice-frame :a)}
                                  :need-values {:health health :ammo ammo}
                                  :curiosity-key :g
                                  :decision-state 0
                                  :needs {:energy 0.5} :drives {:drive 0.8}})
                      :step step)
          r1 (rt/step (rt/make-runtime (assoc base :env env' :config cfg)))]
      (is (= (vec (get-in r1 [:inference :last-decision :state-belief]))
             (vec (get-in r1 [:decision :efe :state-belief])))
          "EFE plans from the tree-BP state belief for grounded :scope/a index 1")
      (is (= 1 (get-in r1 [:grounding :registry :id->state :scope/a])))
      (is (= 0 (get-in r1 [:grounding :registry :id->state :scope/other])))
      (is (= :scope/a (get-in r1 [:grounding :current-id])))))

  (testing "state changes and post-soft-reset state are reflected in EFE state"
    (let [base (integration-opts)
          cfg (update-in (:config base) [:grounding]
                         (fn [g] (dissoc g :next-state-fn)))
          env (:env base)
          step (fn [env {:keys [action]}]
                 (let [t (inc (long (:step env 0)))
                       terminal? (= t 2)
                       room1 (cond (= t 1) :scope/b
                                   terminal? :scope/a
                                   :else :scope/a)
                       h1 1.0 a1 1.0]
                   {:env (assoc env :room room1 :health h1 :ammo a1 :step t)
                    :reward (if terminal? 1.0 0.0)
                    :terminal? terminal?
                    :need-values {:health h1 :ammo a1}
                    :need-deltas {:health 0.9 :ammo 0.0}
                    :outcome-signals {:health (if terminal? 0.9 0.0) :ammo 0.0}
                    :drive-reduction (if terminal? 0.9 0.0)
                    :signals {:drive-reduction (if terminal? 0.9 0.0)
                              :env-reward (if terminal? 1.0 0.0)
                              :feedback 0.0 :curiosity 0.0}
                    :transition {:action action :state 0 :next-state 0
                                 :outcome 0 :state-id (:room env)
                                 :reward (if terminal? 1.0 0.0)}}))
          env' (assoc env
                      :initial {:room :scope/a :health 0.1 :ammo 0.6 :step 0}
                      :observe (fn [{:keys [room health ammo]}]
                                 {:inputs {:cam (slice-frame :a)}
                                  :need-values {:health health :ammo ammo}
                                  :curiosity-key :g
                                  :decision-state 0
                                  :needs {:energy 0.5} :drives {:drive 0.8}})
                      :step step)
          r1 (rt/step (rt/make-runtime (assoc base :env env' :config cfg)))
          r2 (rt/step (rt/restore (rt/snapshot r1)))
          r3 (rt/step (rt/restore (rt/snapshot r2)))
          r3b (rt/step (rt/restore (rt/snapshot r2)))]
      (is (= 0 (get-in r1 [:grounding :registry :id->state :scope/a])))
      (is (= (vec (get-in r2 [:inference :last-decision :state-belief]))
             (vec (get-in r2 [:decision :efe :state-belief])))
          "tick 2 room :scope/b updates the inferred state belief")
      (is (= 1 (get-in r2 [:grounding :registry :id->state :scope/b])))
      (is (nil? (get-in r2 [:grounding :current-id]))
          "terminal soft reset clears stale current-id")
      (is (true? (:terminal? r2)))
      (is (= (vec (get-in r3 [:inference :last-decision :state-belief]))
             (vec (get-in r3 [:decision :efe :state-belief])))
          "new episode after terminal reset updates the inferred state belief")
      (is (= :scope/a (get-in r3 [:grounding :current-id])))
      (is (= (runtime-key r3) (runtime-key r3b))
          "snapshot/restore preserves grounding resolution parity")))

  (testing "grounding disabled keeps decision-state fallback behavior"
    (let [base (synthetic-opts)
          env (:env base)
          env' (update env :observe
                       (fn [f] (fn [e] (assoc (f e) :decision-state 1))))
          r (rt/step (rt/make-runtime (assoc base :env env')))]
      (is (nil? (:grounding r)))
      (is (= (vec (get-in r [:inference :last-decision :state-belief]))
             (vec (get-in r [:decision :efe :state-belief])))
          "no grounding config still drives the unified tree-BP belief"))))


(deftest runtime-terminal-soft-reset-clears-prev-need-values
  (let [base (integration-opts)
        env {:initial {:room :scope/a :health 1.0 :ammo 1.0 :tick 0}
             :observe (fn [{:keys [health ammo]}]
                        {:inputs {:cam (slice-frame :a)}
                         :need-values {:health health :ammo ammo}
                         :curiosity-key :terminal
                         :decision-state 0
                         :needs {:energy 0.5} :drives {:drive 0.8}})
             :step (fn [env _]
                     (let [t (inc (long (:tick env 0)))
                           terminal? (= t 1)
                           h1 (if terminal? 1.0 0.8)
                           am 1.0]
                       {:env (assoc env :tick t :health h1 :ammo am)
                        :reward 0.0 :terminal? terminal?
                        :need-values (if terminal?
                                       {:health 0.0 :ammo 0.0}
                                       {:health h1 :ammo am})
                        :need-deltas {:health 0.0 :ammo 0.0}
                        :outcome-signals {:health 0.0 :ammo 0.0}
                        :drive-reduction 0.0
                        :signals {:drive-reduction 0.0 :env-reward 0.0
                                  :feedback 0.0 :curiosity 0.0}
                        :transition {:action 0 :state 0 :next-state 0 :outcome 0
                                     :state-id (:room env)
                                     :next-state-id (:room env) :reward 0.0}}))}
        opts (assoc base :env env)
        r1 (rt/step (rt/make-runtime opts))
        snap1 (rt/snapshot r1)
        r2 (rt/step (rt/restore snap1))
        r2-restored (rt/step (rt/restore snap1))
        r3 (rt/step (rt/restore (rt/snapshot r2)))]
    (is (true? (:terminal? r1)))
    (is (= {} (:prev-need-values r1))
        "terminal soft reset clears prior needs instead of storing terminal-frame values")
    (is (= {:health 0.0 :ammo 0.0} (:need-values r1)))
    (is (sm/validate-state (dissoc r1 :holon.sensorimotor.runtime/config
                                   :holon.sensorimotor.runtime/collaborators)))
    (is (sm/validate-state (dissoc r2 :holon.sensorimotor.runtime/config
                                   :holon.sensorimotor.runtime/collaborators)))
    (is (zero? (double (get-in r2 [:observation :drive-features :needs
                                   :health :urgency])))
        "episode-start frame has zero need urgency after terminal reset")
    (is (zero? (double (get-in r2 [:observation :drive-features :needs
                                   :ammo :urgency])))
        "episode-start frame has zero secondary need urgency after terminal reset")
    (is (= {:health 1.0 :ammo 1.0} (:prev-need-values r2))
        "non-terminal step stores observed need values as before")
    (is (pos? (double (get-in r3 [:observation :drive-features :needs
                                  :health :urgency])))
        "later ticks still compute urgency against prior needs")
    (is (= (runtime-key r2) (runtime-key r2-restored))
        "snapshot/restore preserves terminal soft-reset state")))


(def ^:private hierarchy-micro-seq [1 0 2 3 2 3 0 1])

(defn- hierarchy-next-micro [tick]
  (long (nth hierarchy-micro-seq (mod (dec (long tick))
                                     (count hierarchy-micro-seq)))))

(defn- hierarchy-runtime-opts []
  (let [base (synthetic-opts)
        env {:initial {:micro 0 :tick 0}
             :observe (fn [{:keys [micro]}]
                        {:inputs {:cam (slice-frame :a)}
                         :state-id micro :decision-state micro
                         :needs {:energy 0.5} :drives {:drive 0.8}
                         :attention {:focus []}})
             :step (fn [env _]
                     (let [t (inc (long (:tick env 0)))
                           next-micro (hierarchy-next-micro t)
                           m (long (:micro env 0))]
                       {:env (assoc env :micro next-micro :tick t)
                        :reward 0.0 :terminal? false
                        :outcome 0
                        :transition {:action 0 :state m :next-state next-micro
                                     :outcome 0 :reward 0.0
                                     :state-id m :next-state-id next-micro}}))}
        ground {:max-active 4 :threshold 0.05
                :outcome-schema (grounding/make-outcome-schema [] [:e1 :e2])
                :state-fn (fn [ctx] (get-in ctx [:env-observation :state-id]))}
        hcfg {:enabled? true :max-levels 2 :max-basins 4
              :min-basin-size 1 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.4
              :max-boundary-flux 0.65 :min-edge-count 1.0
              :consolidation-interval 4 :min-evidence-observations 4
              :partition-hysteresis {:cadences 1 :min-overlap 0.5}
              :level-horizon 2 :option-exploration-weight 1.0}
        am (belief/make-action-model {:actions 2 :states 4 :outcomes 2
                                      :prior 1.0 :forget 0.99})]
    (-> base
        (assoc :env env)
        (assoc-in [:config :grounding] ground)
        (assoc-in [:config :hierarchy] hcfg)
        (assoc-in [:initial :regions :action-model] am))))

(deftest runtime-default-off-has-no-hierarchy-state
  (let [r (rt/advance (rt/make-runtime (synthetic-opts)) 2)]
    (is (not (contains? r :hierarchy)))
    (is (not (contains? (:telemetry r) :hierarchy)))
    (is (not (contains? (:observation r) :hierarchy)))))

(deftest runtime-opt-in-hierarchy-discovers-level-and-persists
  (let [opts (hierarchy-runtime-opts)
        r0 (rt/make-runtime opts)
        r4 (rt/advance r0 4)
        h4 (:hierarchy r4)
        l1 (get-in h4 [:levels 1])]
    (is (some? h4))
    (is (= 1 (count (:levels (:hierarchy r0))))
        "starts with primitive level 0 only")
    (is (= 2 (count (:levels h4)))
        "consolidation cadence attaches level 1 after observed transitions")
    (is (= :relational (:kind l1)))
    (is (= 1 (:source-level (:top-down h4))))
    (is (> (double (get-in h4 [:top-down :precision-raw])) 0.0))
    (is (sm/validate-state (dissoc r4 :holon.sensorimotor.runtime/config
                                   :holon.sensorimotor.runtime/collaborators)))
    (is (contains? (:telemetry r4) :hierarchy))
    (is (= 2 (:level-count (:hierarchy (:telemetry r4)))))
    (is (= (:active-option (:hierarchy (:telemetry r4)))
           (get-in h4 [:levels 1 :current :option])))
    (let [r6 (rt/advance r4 2)
          effe-cands (vals (get-in r6 [:decision :efe :candidate-scores]))]
      (is (some #(contains? (:terms %) :top-down) effe-cands)
          "lower-level EFE receives the projected top-down state-prior term")
      (is (some #(not (zero? (double (:top-down (:terms %))))) effe-cands))
      (is (> (long (get-in r6 [:hierarchy :clock :event-clock])) 0)
          "hierarchy event clock advances on boundary crossings")
      (testing "snapshot/restore/reset include hierarchy deterministically"
        (let [snap (rt/snapshot r6)
              restored (rt/restore snap)
              reset (rt/reset r6)]
          (is (= (runtime-key r6) (runtime-key restored)))
          (is (= (:hierarchy r6) (:hierarchy restored)))
          (is (= 1 (count (:levels (:hierarchy reset))))
              "full runtime reset rebuilds hierarchy from config")
          (is (= (:hierarchy (rt/make-runtime opts)) (:hierarchy reset)))))
      (testing "malformed hierarchy state is rejected by validation"
        (is (thrown? Exception
                     (sm/validate-state
                      (dissoc (assoc-in r6 [:hierarchy :levels] [])
                              :holon.sensorimotor.runtime/config
                              :holon.sensorimotor.runtime/collaborators))))))))


(deftest the-coordinator-knows-which-action-leads-where
  (let [spread (atom [])
        original graph/diffuse-potential
        opts (assoc-in (hierarchy-runtime-opts) [:config :hierarchy :top-down] {:portal-diffusion-steps 2})]
    (with-redefs [graph/diffuse-potential (fn [rows & more] (swap! spread conj rows) (apply original rows more))]
      (rt/advance (rt/make-runtime opts) 8))
    (is (seq @spread))
    (doseq [rows @spread]
      (is (seq rows))
      (is (every? #(and (vector? %) (every? (fn [row] (< (Math/abs (- 1.0 (reduce + (vals row)))) 1.0e-9)) %))
                  (vals rows))
          "a row for each action tried"))))

(defn- hierarchy-threat-opts [health]
  (let [base (hierarchy-runtime-opts)
        base-observe (:observe (:env base))]
    (-> base
        (assoc-in [:config :needs]
                  [{:id :health :setpoint 1.0 :range [0.5 1.0]
                    :weight 1.0 :exponent 1.0 :floor 0.1}])
        (update :env
                (fn [env]
                  (assoc env
                         :observe
                         (fn [e]
                           (assoc (base-observe e)
                                  :need-values {:health (double @health)}
                                  :needs {:health (double @health)}))))))))

(deftest runtime-opt-in-hierarchy-validate-flag-and-config-validation
  (testing "invalid or disabled hierarchy configs are handled deterministically"
    (doseq [h ["bad" {:max-levels 0} {:level-gamma 2.0}
               {:duration-discount-mode :bad}]]
      (let [err (try (rt/make-runtime
                      (assoc-in (synthetic-opts) [:config :hierarchy] h))
                     nil (catch Exception e (ex-data e)))]
        (is (= :invalid-hierarchy (:error err)) (pr-str h))))
    (let [r (rt/advance
             (rt/make-runtime
              (assoc-in (synthetic-opts) [:config :hierarchy] false)) 1)]
      (is (not (contains? r :hierarchy)))
      (is (not (contains? (:telemetry r) :hierarchy)))))
  (testing ":validate? gates full state validation while hierarchy is active"
    (let [opts (assoc-in (hierarchy-runtime-opts) [:config :validate?] true)
          r4 (rt/advance (rt/make-runtime opts) 4)
          restored (rt/restore (rt/snapshot r4))]
      (is (= 2 (count (:levels (:hierarchy r4)))))
      (is (sm/validate-state
           (dissoc r4 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)))
      (is (= (:hierarchy r4) (:hierarchy restored)))
      (is (= (:telemetry r4) (:telemetry restored))))))

(deftest runtime-hierarchy-top-down-threat-attenuation-and-recovery
  (let [health (atom 0.5)
        opts (hierarchy-threat-opts health)
        r4 (rt/advance (rt/make-runtime opts) 4)
        raw4 (double (get-in r4 [:hierarchy :top-down :precision-raw]))
        eff4 (double (get-in r4 [:hierarchy :top-down :precision-effective]))]
    (is (= 2 (count (:levels (:hierarchy r4)))))
    (is (pos? raw4))
    (is (< (Math/abs (- raw4 eff4)) 1.0e-8))
    (reset! health 0.0)
    (let [r5 (rt/advance r4 1)
          h5 (:hierarchy r5)
          cands5 (vals (get-in r5 [:decision :efe :candidate-scores]))]
      (is (= 0.0 (double (get-in h5 [:top-down :precision-effective])))
          "floor/drive threat vetoes top-down precision smoothly")
      (is (some #(contains? (:terms %) :top-down) cands5)
          "state-prior term remains wired at zero precision")
      (is (every? #(zero? (double (:top-down (:terms %)))) cands5)
          "low-level threat removes top-down bias without mode switch")
      (reset! health 0.5)
      (let [r6 (rt/advance r5 2)
            h6 (:hierarchy r6)
            raw6 (double (get-in h6 [:top-down :precision-raw]))
            eff6 (double (get-in h6 [:top-down :precision-effective]))]
        (is (pos? raw6))
        (is (< (Math/abs (- raw6 eff6)) 1.0e-8)
            "top-down bias resumes when the local threat clears")
        (is (sm/validate-state
             (dissoc r6 :holon.sensorimotor.runtime/config
                     :holon.sensorimotor.runtime/collaborators)))))))


(defn- hierarchy-shock-opts [shock-atom]
  (let [base (hierarchy-runtime-opts)
        base-step (:step (:env base))]
    (update base :env
            (fn [env]
              (assoc env
                     :step
                     (fn [e action-ctx]
                       (cond-> (base-step e action-ctx)
                         @shock-atom (assoc :shock? true))))))))

(deftest runtime-hierarchy-shock-signal-interrupts-option
  (let [shock? (atom false)
        opts (hierarchy-shock-opts shock?)
        r4 (rt/advance (rt/make-runtime opts) 4)]
    (is (= 2 (count (:levels (:hierarchy r4)))))
    (is (= 0 (long (get-in r4 [:hierarchy :shock :shock-count]))))
    (reset! shock? true)
    (let [r5 (rt/advance r4 1)
          h5 (:hierarchy r5)
          ev (first (filter #(= :option-interrupted (:kind %))
                            (:events h5)))]
      (is (= 1 (long (get-in h5 [:shock :shock-count]))))
      (is (= :shock (:cause ev)))
      (is (= 1 (long (get-in h5 [:stats :interrupts]))))
      (is (sm/validate-state
           (dissoc r5 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)))
      (is (= (:hierarchy r5) (:hierarchy (rt/restore (rt/snapshot r5))))))))


(deftest runtime-hierarchy-goal-blocks-habitual-and-default-off-parity
  (let [base (synthetic-opts)
        env (:env (hierarchy-runtime-opts))
        opts (-> (hierarchy-runtime-opts)
                 (assoc-in [:env]
                           (assoc env :step
                                  (fn [e action-ctx]
                                    (let [result ((:step env) e action-ctx)]
                                      (assoc result :reward 1.0
                                             :terminal? (== 4 (long (:tick e 0))))))))
                 (assoc-in [:config :consolidation :enabled?] true))
        r10 (rt/advance (rt/make-runtime opts) 5)
        cfg (get-in r10 [:holon.sensorimotor.runtime/config])
        desc (:descriptor cfg)
        space (:feature-space cfg)
        goal1 (get-in desc [:blocks :goal/level-1])
        goal2 (get-in desc [:blocks :goal/level-2])
        phi (vec (get-in r10 [:decision :phi]))
        block-bits (fn [b]
                     (filter #(and (>= (long %) (long (:offset b)))
                                   (< (long %) (+ (long (:offset b))
                                                  (long (:width b)))))
                             phi))
        off (rt/make-runtime base)
        off-cfg (get-in off [:holon.sensorimotor.runtime/config])]
    (testing "default-off descriptor, feature space and state widths unchanged"
      (is (= (:descriptor base) (:descriptor off-cfg)))
      (is (= (:feature-space base) (:feature-space off-cfg)))
      (is (= (:n-inputs (get-in base [:initial :habitual]))
             (:n-inputs (:habitual off))))
      (is (not (contains? (:blocks (:descriptor off-cfg))
                          (hierarchy-runtime/goal-block-id 0)))))
    (testing "hierarchy-enabled shared descriptor/space goal blocks and widths"
      (is (= :goal (:modality goal1)))
      (is (= 64 (long (:width goal1))))
      (is (= 64 (long (:width goal2))))
      (doseq [lvl [0 1 2]]
        (let [bid (hierarchy-runtime/goal-block-id lvl)]
          (is (= 64 (long (get-in desc [:blocks bid :width]))))
          (is (= 64 (long (get-in space [:blocks bid :width]))))
          (is (= :goal (get-in desc [:blocks bid :modality])))))
      (is (= (long (:n desc)) (long (:n-inputs (:habitual r10)))))
      (is (every? #(contains? (:blocks space) %)
                  [(hierarchy-runtime/goal-block-id 0)
                   (hierarchy-runtime/goal-block-id 1)
                   (hierarchy-runtime/goal-block-id 2)])
          "shared observation feature space adds matching goal blocks")
      (is (seq (block-bits goal1))
          "joint SDR includes sparse active goal block bits"))
    (testing "goal-conditioned habitual prior learns goal-block feature weights"
      (let [goal-feature? (fn [f] (and (>= (long f) (long (:offset goal1)))
                                       (< (long f) (+ (long (:offset goal1))
                                                      (long (:width goal1))))))]
        (is (some (fn [[_ row]] (some goal-feature? (keys row)))
                  (get-in r10 [:habitual :weights]))
            "policy posterior distillation accumulates on goal-block features")
        (is (= (long (:n desc)) (long (:n-inputs (:habitual r10)))))))
    (testing "telemetry exposes goal SDRs, active option and habitual info"
      (let [tel (:telemetry r10)
            htel (:hierarchy tel)]
        (is (= (get-in r10 [:hierarchy :goal-sdrs]) (:goal-sdrs htel)))
        (is (= (get-in r10 [:hierarchy :active :option])
               (:active-option htel)))
        (is (contains? htel :habitual-confidence))
        (is (contains? htel :habitual-proposal))
        (is (contains? tel :habitual-confidence))
        (is (contains? tel :habitual-proposal))))
    (testing "snapshot/restore preserves widened learner and goal context"
      (let [snap (rt/snapshot r10)
            restored (rt/restore snap)]
        (is (= (:habitual r10) (:habitual restored)))
        (is (= (:hierarchy r10) (:hierarchy restored)))
        (is (= (:telemetry r10) (:telemetry restored)))
        (is (= (:n-inputs (:habitual restored))
               (long (:n desc))))))))

(defn- hierarchy-apical-opts []
  (let [base (hierarchy-runtime-opts)
        as (:action-space base)
        tm0 (tm/sequence-memory
             {:column-count 16 :cells-per-column 1
              :min-threshold 4 :activation-threshold 4
              :reduced-basal-threshold 4 :sample-size 4
              :initial-permanence 0.5 :connected-permanence 0.6
              :permanence-increment 0.1 :permanence-decrement 0.02
              :basal-predicted-segment-decrement 0.05
              :apical-input-size 256 :action-input-size (:n as) :seed 42})]
    (assoc-in base [:initial :htm] tm0)))

(deftest runtime-hierarchy-feeds-goal-sdr-into-tm-apical-input
  (let [opts (hierarchy-apical-opts)
        r5 (rt/advance (rt/make-runtime opts) 5)
        h5 (:hierarchy r5)
        ap (vec (get-in r5 [:htm :prev-apical-input]))
        mapped (fn [sdrs]
                 (vec (sort (distinct
                             (for [[lvl bits] sdrs b bits]
                               (mod (+ (* 64 (long lvl)) (long b)) 256))))))
        want (mapped (:goal-sdrs h5))]
    (is (seq (:goal-sdrs h5)))
    (is (seq ap))
    (is (= want ap) "active goal SDR bits mapped into TM apical range")
    (is (every? #(and (>= (long %) 0) (< (long %) 256)) ap))
    (is (empty? (vec (get-in opts [:initial :htm :prev-apical-input])))
        "TM starts without apical context")
    (testing "changing active goal SDR changes the fed apical input next step"
      (let [r4 (rt/advance (rt/make-runtime opts) 4)
            changed (assoc-in r4 [:hierarchy :goal-sdrs 1] [4 5 6 7])
            r5b (rt/step changed)]
        (is (= (mapped (:goal-sdrs (:hierarchy r5b)))
               (vec (get-in r5b [:htm :prev-apical-input]))))
        (is (not= ap (vec (get-in r5b [:htm :prev-apical-input]))))))
    (testing "snapshot/restore preserves TM apical context and hierarchy"
      (let [restored (rt/restore (rt/snapshot r5))]
        (is (= (vec (get-in r5 [:htm :prev-apical-input]))
               (vec (get-in restored [:htm :prev-apical-input]))))
        (is (= (:hierarchy r5) (:hierarchy restored)))))))

(deftest runtime-hierarchy-agenda-and-attention-goal-concern
  (let [agenda-cfg {:max-entries 8 :floor 0.001 :decay-rate 0.0
                    :aging-rate 0.0 :hysteresis 0.0
                    :weights {:drive 1.0 :magnitude 1.0 :surprise 0.0
                              :assoc 0.0 :curiosity 0.0 :cost 0.0}}
        opts (assoc-in (hierarchy-runtime-opts) [:config :agenda] agenda-cfg)
        r (rt/advance (rt/make-runtime opts) 6)
        ag (:agenda r)
        focus (:agenda-focus (:telemetry r))
        attn-focus (vec (get-in r [:attention :prev-focus]))]
    (is (contains? (:entries ag) :hierarchy/goal))
    (is (contains? #{:hierarchy/goal} (:active ag)))
    (is (some #{:hierarchy/goal} focus))
    (is (= :hierarchy (get-in ag [:entries :hierarchy/goal :kind])))
    (is (pos? (double (get-in ag [:entries :hierarchy/goal :confidence]))))
    (is (contains? (get-in r [:telemetry :hierarchy]) :active-option))
    (is (pos? (double (get-in r [:telemetry :inference :free-energy]))))
    (is (vector? attn-focus))
    (testing "focus gating via goal concern keeps sensory features usable"
      (let [opts2 (-> opts
                      (assoc-in [:config :focus-gating?] true)
                      (update :env
                              (fn [env]
                                (update env :observe
                                        (fn [f]
                                          (fn [e]
                                            (assoc (f e)
                                                   :attention
                                                   {:focus [:hierarchy/goal]})))))))
            r2 (rt/step (rt/make-runtime opts2))]
        (is (sm/validate-state
             (dissoc r2 :holon.sensorimotor.runtime/config
                     :holon.sensorimotor.runtime/collaborators)))))))


(defn- hierarchy-episode-opts []
  (let [base (hierarchy-runtime-opts)
        ground (-> (get-in base [:config :grounding])
                   (dissoc :state-fn)
                   (assoc :next-state-fn
                          (fn [ctx] (get-in ctx [:env-result :env :micro]))))
        env {:initial {:micro 0 :tick 0}
             :observe (fn [{:keys [micro]}]
                        {:inputs {:cam (slice-frame :a)}
                         :state-id micro :decision-state micro
                         :needs {:energy 0.5} :drives {:drive 0.8}
                         :attention {:focus []}})
             :step (fn [env _]
                     (let [t (inc (long (:tick env 0)))
                           m (long (:micro env 0))
                           terminal? (= t 5)
                           next-micro (if (or terminal? (> t 5))
                                        1
                                        (hierarchy-next-micro t))]
                       {:env (assoc env :tick t :micro next-micro)
                        :reward 0.0 :terminal? terminal?
                        :outcome 0
                        :transition {:action 0 :state m :next-state next-micro
                                     :outcome 0 :reward 0.0
                                     :state-id m :next-state-id next-micro}}))}]
    (-> base
        (assoc-in [:config :grounding] ground)
        (assoc :env env))))

(deftest runtime-hierarchy-terminal-soft-reset-clears-episode-state
  (let [opts (hierarchy-episode-opts)
        r4 (rt/advance (rt/make-runtime opts) 4)
        h4 (:hierarchy r4)
        model-before (get-in h4 [:levels 1 :semimarkov])
        conf-before (get-in h4 [:levels 1 :confidence])
        part-before (get-in h4 [:consolidation :partitioner])
        crossings-before (long (get-in h4 [:levels 1 :stats :boundary-crossings]))
        r5 (rt/step r4)
        h5 (:hierarchy r5)
        model-term (get-in h5 [:levels 1 :semimarkov])
        r6 (rt/step (rt/restore (rt/snapshot r5)))
        h6 (:hierarchy r6)
        model6 (get-in h6 [:levels 1 :semimarkov])
        part6 (get-in h6 [:consolidation :partitioner])]
    (is (= 2 (count (:levels h4))))
    (is (true? (:terminal? r5)))
    (testing "terminal frame clears grounding current-id and transient hierarchy"
      (is (nil? (:current-id (:grounding r5))))
      (is (nil? (get-in h5 [:levels 1 :current :basin])))
      (is (nil? (get-in h5 [:levels 1 :current :option])))
      (is (nil? (get-in h5 [:active :option])))
      (is (= part-before (get-in h5 [:consolidation :partitioner]))
          "terminal frame records no cross-episode transition")
      (is (> (long (:observations model-term 0))
             (long (:observations model-before 0)))
          "terminal frame records terminal transition/outcome/sojourn")
      (is (= conf-before (get-in h5 [:levels 1 :confidence]))
          "confidence/visits survive terminal episode reset")
      (is (= 1 (get-in r5 [:grounding :last-grounded :next-state-id]))
          "last-grounded retains terminal next external state id"))
    (testing "fresh episode resolves new state without phantom transition"
      (is (= 1 (:current-id (:grounding r6))))
      (is (= 1 (get-in r6 [:env :micro])))
      (is (some? (get-in h6 [:levels 1 :current :basin])))
      (is (some? (get-in h6 [:levels 1 :current :option]))
          "fresh option selected on episode-start frame")
      (is (= model-term model6)
          "learned semimarkov stats preserved until a boundary crossing")
      (is (= (inc (long (:tick part-before))) (long (:tick part6)))
          "fresh-episode first transition is counted by the partitioner")
      (is (= (inc (long (get-in part-before [:counts 1 1] 0)))
             (long (get-in part6 [:counts 1 1]))))
      (is (= (long (get-in part-before [:counts 0 1] 0))
             (long (get-in part6 [:counts 0 1])))
          "no phantom previous-episode to fresh-state partitioner edge")
      (is (= crossings-before
             (long (get-in h6 [:levels 1 :stats :boundary-crossings])))
          "no spurious boundary crossing on episode-start frame")
      (is (sm/validate-state
           (dissoc r6 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)))
      (is (= (runtime-key r6) (runtime-key (rt/restore (rt/snapshot r6))))))))


(defn- hierarchy-region-shock-opts []
  (let [base (hierarchy-runtime-opts)
        base-observe (:observe (:env base))]
    (-> base
        (update :config dissoc :regions-event-fn)
        (update :env
                (fn [env]
                  (assoc env
                         :observe
                         (fn [e]
                           (let [obs (base-observe e)
                                 t (inc (long (:tick e 0)))]
                             (assoc obs :channels
                                    {:reward (case t 1 2.0 2 1.0 5 1000.0 1.0)})))))))))

(deftest runtime-hierarchy-region-action-model-shock-propagates
  (let [opts (hierarchy-region-shock-opts)
        r4 (rt/advance (rt/make-runtime opts) 4)
        h4 (:hierarchy r4)]
    (is (= 2 (count (:levels h4))))
    (let [r5 (rt/step r4)
          h5 (:hierarchy r5)
          cal (:channel-calibration (:regions r5))
          intr (first (filter #(= :option-interrupted (:kind %))
                              (:events h5)))]
      (is (some #(= :shock (:regime %)) (vals cal))
          "region channel calibration persists a shock regime")
      (is (= 1 (long (get-in h5 [:shock :shock-count])))
          "persistent region shock reaches hierarchy CUSUM")
      (is (= :shock (:cause intr)))
      (is (>= (long (get-in h5 [:stats :interrupts])) 1))
      (is (= 1 (long (get-in r5 [:telemetry :hierarchy :shock :shock-count]))))
      (is (sm/validate-state
           (dissoc r5 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)))
      (is (= (runtime-key r5) (runtime-key (rt/restore (rt/snapshot r5))))))))

(deftest runtime-hierarchy-decision-uses-inference-control-precision
  (let [opts (-> (hierarchy-runtime-opts)
                 (assoc-in [:config :hierarchy :top-down :surprise-scale] 0.5)
                 (update :env
                         (fn [env]
                           (update env :observe
                                   (fn [f]
                                     (fn [e]
                                       (assoc (f e) :uncertainty 0.5)))))))
        r4 (rt/advance (rt/make-runtime opts) 4)
        r5 (rt/step r4)
        cands (vals (get-in r5 [:decision :efe :candidate-scores]))
        cand (first (filter #(not (zero? (double (get-in % [:terms
                                                            :state-prior-scalar] 0.0))))
                            cands))
        scalar (double (get-in cand [:terms :state-prior-scalar]))
        actual (- (/ (double (get-in cand [:terms :top-down])) scalar))
        control (double (get-in r5 [:inference :last-decision
                                    :state-prior-precision]))
        tel (double (get-in r5 [:telemetry :inference :pi-control]))]
    (is (= 2 (count (:levels (:hierarchy r5)))))
    (is (pos? (double (get-in r5 [:hierarchy :top-down :precision-raw]))))
    (is (< (Math/abs (- control actual)) 1.0e-8)
        "EFE state-prior precision equals unified control precision")
    (is (< (Math/abs (- control tel)) 1.0e-8)
        "inference telemetry reports the same control precision")
    (is (contains? (:terms cand) :top-down))))

(deftest hierarchy-runtime-prefs-fallback-to-level0-outcome-schema
  (let [need {:id :energy :setpoint 1.0 :range [0.7 1.0]
              :weight 1.0 :exponent 1.0}
        A [:basin :a] B [:basin :b]
        part {:schema-version 1 :type :partition
              :micro->basin {0 A 1 B}
              :basin->micros {A [0] B [1]}
              :basins {A {:id A :members [0] :size 1 :confidence 1.0}
                       B {:id B :members [1] :size 1 :confidence 1.0}}
              :adjacency {A #{B} B #{A}}
              :portals {}
              :metrics {:n-micro 2 :n-basins 2 :micro-diameter 1
                        :basin-diameter 1 :internal-dwell-ratio 0.9
                        :boundary-flux 0.1 :spectral-gap 0.2
                        :timescale-separation 2.0}
              :status :partition :canonical-order [0 1]}
        schema (grounding/make-outcome-schema [need] [])
        hcfg {:enabled? true :max-levels 2 :max-basins 4
              :min-basin-size 1 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.4
              :max-boundary-flux 0.65 :min-edge-count 1.0
              :consolidation-interval 100 :level-horizon 2 :forget 1.0}
        coord (-> (h/make-coordinator
                   {:config hcfg :outcome-schema schema
                    :registry (grounding/make-state-registry {:max-active 4})
                    :actions 2 :needs [need]})
                  (h/attach-partition part {:current-micro 0}))
        ctx {:config {:needs [need]}
             :next-need-values {:energy 0.6}
             :grounding nil :runtime nil
             :env-observation {:state-id 0}
             :env-result {:reward 0.0
                          :transition {:state-id 0 :next-state-id 1}}
             :action 0 :terminal? false
             :drive-features nil :uncertainty 0.0}
        next (hierarchy-runtime/step-coordinator coord ctx)
        prefs (get-in next [:levels 1 :cache :efe :preferences])
        expected-p (grounding/preferences-from-needs
                    schema [need] {:energy 0.6} 1.0)
        expected (mapv #(Math/log (max 1.0e-12 (double %))) expected-p)]
    (is (= 3 (long (:size schema))))
    (is (= 3 (count prefs)))
    (is (> (count (set (map double prefs))) 1)
        "preferences are grounded, not flat zero defaults")
    (is (every? true?
                (map (fn [a b] (< (Math/abs (- (double a) (double b)))
                                  1.0e-8))
                     prefs expected))
        "preferences match level0 need-derived schema utilities")
    (is (some? (get-in next [:levels 1 :current :option])))
    (is (h/validate-coordinator next))
    (is (= next (h/restore (h/snapshot next))))))


(deftest a-full-spatial-map-does-not-stop-the-agent
  (let [layout (online/make-map {:n-max 1 :L 1})
        rooms [:scope/b :scope/a :scope/b]
        r (rt/advance (rt/make-runtime (assoc (capacity-integration-opts {:rooms rooms})
                                              :spatial-layout layout)) 3)]
    (is (= 3 (:step r)))
    (is (= 1 (count (online/tracked-ids (:spatial-layout r)))))))

(defn- walk-opts
  "Six rooms in turn for an agent with four state slots."
  []
  (let [walk (vec (take 60 (cycle [:a :b :c :d :e :f :b :a])))]
    (-> (hierarchy-runtime-opts)
        (assoc :env {:initial {:t 0}
                     :observe (fn [{:keys [t]}]
                                {:inputs {:cam (slice-frame :a)}
                                 :state-id (nth walk t) :decision-state (nth walk t)
                                 :needs {:energy 0.5} :drives {:drive 0.8}
                                 :attention {:focus []}})
                     :step (fn [{:keys [t] :as env} _]
                             {:env (assoc env :t (inc t)) :reward 0.0
                              :terminal? false :outcome 0
                              :transition {:action 0 :outcome 0 :reward 0.0
                                           :state-id (nth walk t)
                                           :next-state-id (nth walk (inc t))}})})
        (assoc-in [:config :consolidation] {:enabled? true}))))

(deftest a-state-that-was-folded-away-keeps-no-place-from-others
  (let [runs (vec (take 30 (iterate rt/step (rt/make-runtime
                                             (assoc (walk-opts) :spatial-layout (online/make-map {:n-max 4}))))))
        registry (get-in (peek runs) [:grounding :registry])]
    (is (seq (:redirects registry)))
    (is (= (set (:active registry)) (set (online/tracked-ids (:spatial-layout (peek runs))))))
    (doseq [[before after] (partition 2 1 runs)
            :let [seen (grounding/canonical-id (get-in after [:grounding :registry])
                                               (:state-id ((get-in (walk-opts) [:env :observe]) (:env before))))]]
      (is (online/feature-state (:spatial-layout after) seen) "what is seen has a place"))))

(deftest what-waits-to-be-saved-follows-merged-states
  (doseq [r (take-nth 5 (take 30 (iterate rt/step (rt/make-runtime (walk-opts)))))
          :let [registry (get-in r [:grounding :registry])
                {:keys [pending baseline]} (:consolidation r)
                steps (mapcat #(or (:steps %) [%]) (concat pending baseline))
                counts (get-in r [:hierarchy :consolidation :partitioner :counts])]]
    (doseq [step steps [id slot] [[:state-id :state-index] [:next-state-id :next-state-index]]]
      (is (some? (get step slot)))
      (is (= (get step id) (grounding/state-id registry (get step slot)))
          "a slot given to another state is not credited with this step"))
    (is (not-any? (set (keys (:redirects registry)))
                  (concat (keys counts) (mapcat keys (vals counts))))
        "basins are made of live states")
    (when (< 10 (:step r)) (is (seq (:redirects registry))))))

(deftest what-happens-is-kept-as-episodes
  (doseq [deferred? [false true]]
    (let [store (episodic/memory-episodic-store)
          opts (-> (walk-opts)
                   (assoc-in [:config :episodic-store] store)
                   (assoc-in [:config :consolidation :enabled?] false)
                   ;; the first acts of all, and later the painful ones
                   (update-in [:env :step]
                              (fn [step]
                                (fn [{:keys [t] :as env} act]
                                  (cond-> (assoc (step env act)
                                                 :damage (if (= 9 t) 0.5 0.0)
                                                 :reward (if (= 9 t) -1.0 0.0))
                                    deferred? (update :transition dissoc :next-state-id))))))
          r (rt/advance (rt/make-runtime opts) 12)
          rows (sort-by :end-tick (store/query-episodes store {:level 0}))
          hurt (filter #(pos? (:damage %)) rows)]
      (is (= [:a :b :c] (map :state-id (take 3 rows))))
      (is (= [:b :c :d] (map #(get-in % [:payload :to-micro]) (take 3 rows))))
      (is (= [0 1 2] (map :end-tick (take 3 rows))))
      (is (every? #(some? (:action-or-option %)) rows))
      (is (= [[9 :b -1.0]] (map (juxt :end-tick :state-id :reward) hurt)))
      ;; the place it led to had been folded into another by then
      (is (= #{(grounding/canonical-id (get-in r [:grounding :registry]) :c)}
             (set (map #(get-in % [:payload :to-micro]) hurt))))
      (is (seq (:cue-sdr (first rows))))
      (when deferred? (is (some #(pos? (:surprise %)) rows)))
      (testing "a frozen agent remembers but adds nothing"
        (let [before (count (store/query-episodes store {}))]
          (rt/advance (rt/freeze r) 5)
          (is (= before (count (store/query-episodes store {}))))))
      (testing "for a later run it is the past"
        (let [r2 (rt/step (rt/make-runtime opts))]
          (is (= 0 (dec (:step r2))))
          (is (= [] (get-in r2 [:working-context :entries]))
              "all places look the same, so nothing tells which of them it was")
          (is (<= 11 (:memory-offset r2) 12)))))))

(deftest a-step-with-a-shock-is-kept-as-an-episode
  (doseq [deferred? [false true]]
    (let [store (episodic/memory-episodic-store)
          shock (fn [step now] (when (= step now) {:shock? true}))
          opts (-> (hierarchy-runtime-opts)
                   (assoc-in [:config :episodic-store] store)
                   (assoc-in [:config :regions-event-fn] (constantly {}))
                   ;; one action, which is soon nothing new
                   (assoc-in [:config :efe-opts :costs] [0.0 100.0])
                   (update-in [:env :step]
                              (fn [act] (fn [env action]
                                          (merge (act env action) (shock 12 (:step action))))))
                   (update-in [:env :observe]
                              (fn [look] (fn [env] (merge (look env) (shock 15 (:tick env))))))
                   (cond-> deferred? (update :env update :step drop-next-state-id)))
          learn (:regions (::rt/collaborators (rt/make-runtime opts)))
          opts (assoc opts :collaborators
                      {:regions (fn [state ctx]
                                  (cond-> (learn state ctx)
                                    (= 18 (:step ctx))
                                    (assoc-in [:channel-calibration :c] {:regime :shock})))})
          r (rt/advance (rt/make-runtime opts) 24)
          kept (sort (map :end-tick (store/query-episodes store {:level 0})))]
      (is (= 3 (get-in r [:hierarchy :shock :shock-count])))
      (is (= [12 15 18] (drop-while #(< % 10) kept))
          "whether it came with the result, with the look, or in a region"))))

(deftest a-step-is-dated-by-the-clock-of-the-store-it-is-kept-in
  (doseq [deferred? [false true]]
    (let [store (episodic/memory-episodic-store)
          opts (-> (hierarchy-runtime-opts)
                   (update-in [:env :step]
                              (fn [act] (fn [env action] (assoc (act env action) :damage 0.5))))
                   (cond-> deferred? (update :env update :step drop-next-state-id)))
          r (rt/advance (rt/make-runtime opts) 5)]
      (episodic/append-event! store {:level 0 :state-id 0 :action 0 :damage 0.5 :tick 500})
      (rt/advance (rt/attach-episodic-store r store) 3)
      (is (= (if deferred? [500 500 501 502] [500 501 502 503])
             (sort (map :end-tick (store/query-episodes store {:level 0}))))
          "also the step that waited for the next look when the store was attached"))))

(deftest options-are-kept-as-episodes-too
  (let [store (episodic/memory-episodic-store)]
    (rt/advance (rt/make-runtime (assoc-in (hierarchy-runtime-opts)
                                           [:config :episodic-store] store)) 30)
    (let [rows (store/query-episodes store {:level 1})]
      (is (seq rows))
      (is (every? #(<= 0 (:start-tick %) (:end-tick %) 30) rows)))))

(defn- room-look [room]
  (vec (for [y (range 4) x (range 4)]
         (if (= room (+ (quot x 2) (* 2 (quot y 2)))) 0.9 0.1))))

(defn- rooms-opts
  "The walk of `hierarchy-runtime-opts` through rooms that look different and are
  called what `room-name` says. If `ending` is :terminal? or :truncated?, episodes
  of `length` steps end with a reward. Only with `named?` does the environment say
  where a step led, and without `look-named?` it doesn't say in which room the
  agent looks around. There is a slot for each room and for the end, unless there
  are fewer `slots`."
  [{:keys [room-name ending length named? look-named? store slots]
    :or {length 9 slots 5 look-named? true}}]
  (-> (hierarchy-runtime-opts)
      (assoc :spatial-layout (online/make-map {:n-max 8 :L 2}))
      (assoc-in [:config :episodic-store] store)
      (assoc-in [:config :grounding :max-active] slots)
      (assoc-in [:initial :regions :action-model]
                (belief/make-action-model {:actions 2 :states slots :outcomes 2 :prior 1.0 :forget 0.99}))
      ;; one action
      (assoc-in [:config :efe-opts :costs] [0.0 100.0])
      (update-in [:env :observe]
                 (fn [observe]
                   (fn [{:keys [micro] :as env}]
                     (let [id (when look-named? (room-name micro))]
                       (assoc (observe env) :state-id id :decision-state id
                              :inputs {:cam (room-look micro)})))))
      (update-in [:env :step]
                 (fn [act]
                   (fn [{:keys [micro] :as env} action]
                     (let [{next-env :env :as result} (act env action)
                           ends? (and ending (zero? (mod (inc (:step action)) length)))]
                       (cond-> (assoc result :transition
                                      (cond-> {:action 0 :outcome 0 :reward 0.0 :state-id (room-name micro)}
                                        named? (assoc :next-state-id (room-name (:micro next-env)))))
                         ends? (assoc ending true :reward 1.0))))))))

(deftest what-is-recalled-of-a-room-is-scored-alike-whatever-it-is-called
  (let [scores (fn [names]
                 (->> (rooms-opts {:room-name names :named? true :store (episodic/memory-episodic-store)})
                      rt/make-runtime
                      (iterate rt/step)
                      (take 21)
                      (keep #(get-in % [:working-context :prequential-scores]))
                      vec))
        expected (scores [:d :c :b :a])]
    (is (< 10 (count expected)))
    (doseq [numbers [[3 2 1 0] [13 12 11 10]]]
      (is (= expected (scores numbers)) (str "called " numbers)))))

(deftest what-was-done-last-says-nothing-of-where-the-next-episode-starts
  (doseq [end [:terminal? :truncated?]]
    (let [;; it knows well that either action leads to a room of its own
          known (for [action [0 1] room (range 4) _ (range 9)]
                  {:action action :state room :next-state (inc action) :outcome 0})
          opts (-> (starting-over (rooms-opts {:room-name identity :named? true}) end)
                   (update-in [:env :step]
                              (fn [act]
                                (fn [env action]
                                  (assoc-in (act env action) [:transition :action] (:action action)))))
                   (update-in [:initial :regions :action-model]
                              #(reduce belief/update-action-model % known)))
          decide (:decision (::rt/collaborators (rt/make-runtime opts)))
          believed-after (fn [last-action]
                           (let [believed (atom nil)
                                 decide (fn [ctx]
                                          (reset! believed (first (get-in ctx [:inference :learner :last-result :marginals])))
                                          (cond-> (decide ctx)
                                            (= 5 (:step ctx)) (assoc :action last-action)))
                                 agent (rt/make-runtime (assoc opts :collaborators {:decision decide}))]
                             (rt/advance (rt/freeze (rt/advance agent 3)) 4)
                             @believed))]
      (is (= (believed-after 0) (believed-after 1)) (str end)))))

(deftest an-agent-can-be-frozen-when-its-hierarchy-has-just-grown
  (let [levels #(count (get-in % [:hierarchy :levels]))
        inferred (fn [{:keys [inference]}]
                   (map #(count (get-in inference %))
                        [[:level-ids] [:learner :model :sizes] [:learner :last-result :marginals]]))
        grown (->> (rt/make-runtime (rooms-opts {:room-name identity :named? true}))
                   (iterate rt/step) (drop-while #(= 1 (levels %))) first)
        frozen (rest (take 4 (iterate rt/step (rt/freeze grown))))]
    (is (= [2 [1 1 1]] ((juxt levels inferred) grown)) "the inference follows in the next step")
    (is (= (repeat 3 [2 [2 2 2]]) (map (juxt levels inferred) frozen)))))

(deftest a-frozen-agent-keeps-the-levels-that-it-has
  (let [trained (rt/advance (rt/make-runtime (rooms-opts {:room-name identity :named? true})) 12)
        ;; now the rooms 0 and 2 belong together, and the rooms 1 and 3
        elsewhere (update-in trained [::rt/config :env :step]
                             (fn [act]
                               (fn [env action]
                                 (let [next-room (nth [2 0 2 0 1 3 1 3] (mod (:tick env) 8))]
                                   (-> (act env action)
                                       (assoc-in [:env :micro] next-room)
                                       (assoc-in [:transition :next-state] next-room)
                                       (assoc-in [:transition :next-state-id] next-room))))))
        divided #(map (comp :micro->basin :basin-map) (rest (get-in % [:hierarchy :levels])))
        at-home? (fn [{:keys [basin-map current semimarkov]}]
                   (and (contains? (set (vals (:micro->basin basin-map))) (:basin current))
                        (contains? (:options semimarkov) (:option current))))
        walk #(take 41 (iterate rt/step %))
        frozen (walk (rt/freeze (rt/restore (rt/snapshot elsewhere))))]
    (is (= 1 (count (set (map divided frozen)))))
    (is (= 1 (count (set (map #(get-in % [:hierarchy :consolidation :partitioner]) frozen)))))
    (is (every? at-home? (mapcat #(rest (get-in % [:hierarchy :levels])) frozen)))
    (is (< 1 (count (set (map divided (walk elsewhere))))) "it divides them anew if it may learn")))

(defn- options-kept [store]
  (store/query-episodes store {:level 1 :limit 256}))

(defn- walk-rooms
  "Runs `steps` steps and tells of each in which room it began, what was sensed
  there and what was recalled there: the episodes and the tables made of them.
  The names in :retired were given up until it was over."
  [opts steps]
  (let [seen (atom [])
        hear (:regions (::rt/collaborators (rt/make-runtime opts)))
        opts (assoc opts :collaborators
                    {:regions (fn [state ctx]
                                (swap! seen conj {:room (get-in ctx [:env :micro])
                                                  :look (vec (sort (:features ctx)))
                                                  :retired (set (keys (get-in ctx [:grounding :registry :redirects])))
                                                  :tables (get-in ctx [:working-context :overlays])})
                                (hear state ctx))})
        recalled (atom []) rebuild working-context/rebuild-overlay]
    (with-redefs [working-context/rebuild-overlay (fn [entries opts]
                                                    (swap! recalled conj entries)
                                                    (rebuild entries opts))]
      (rt/advance (rt/make-runtime opts) steps))
    (mapv #(assoc %1 :recalled %2) @seen @recalled)))

(deftest an-option-is-kept-under-the-place-where-it-began
  (doseq [ending [nil :terminal? :truncated?]
          [look-named? named?] [[true true] [true false] [false true]]]
    (testing (str "ending " ending " look named " look-named? " next named " named?)
      (let [store (episodic/memory-episodic-store)
            steps (walk-rooms (rooms-opts {:room-name identity :ending ending :look-named? look-named?
                                           :named? named? :store store})
                              40)
            room #(get-in steps [% :room])
            led-to (fn [tick]
                     (if (and ending (not named?) (= 8 (mod tick 9)))
                       ;; nobody saw where a time limit left the agent
                       (when (= :terminal? ending) grounding/terminal-state-id)
                       (room (inc tick))))
            options (options-kept store)
            to #(get-in % [:payload :to-micro])]
        (is (< 8 (count options)))
        (is (= (if ending #{:boundary-crossing :shock :terminal-episode-end} #{:boundary-crossing :shock})
               (set (map #(get-in % [:payload :cause]) options))))
        (doseq [{:keys [start-tick end-tick duration reward repeat-count state-id cue-sdr] :as option} options]
          (when (= 1 repeat-count)
            (is (= (inc (- end-tick start-tick)) (long duration)) "both steps count")
            (is (= (if (and ending (= 8 (mod end-tick 9))) 1.0 0.0) reward)))
          (is (= (room start-tick) state-id))
          (is (= (get-in steps [start-tick :look]) cue-sdr))
          (is (= (led-to end-tick) (to option))))
        (is (some #(not= (:state-id %) (to %)) options))
        (testing "and is recalled so"
          (let [truth (set (map (juxt :state-id :action-or-option to) options))
                recalled (for [{:keys [tables]} steps
                               [[state act] row] (:transitions tables)
                               :when (vector? act) to (keys row)]
                           [state act to])]
            (is (< 20 (count recalled)))
            (is (empty? (remove truth recalled)))))))))

(deftest a-shock-in-its-first-step-breaks-off-the-option-an-episode-starts-with
  (let [store (episodic/memory-episodic-store)
        opts (update-in (rooms-opts {:room-name identity :ending :terminal? :named? true :store store})
                        [:env :step]
                        (fn [act] (fn [env action]
                                    (cond-> (act env action)
                                      (= 9 (:step action))
                                      (assoc :shock? true :need-deltas {:health -0.5})))))]
    (walk-rooms opts 12)
    (is (= [[9 9 1.0 :shock {:health -0.5}]]
           (for [{:keys [start-tick end-tick duration need-deltas payload]} (options-kept store)
                 :when (= 9 start-tick)]
             [start-tick end-tick duration (:cause payload) need-deltas])))))

(deftest an-option-is-recalled-under-the-names-that-its-ends-have-now
  (let [ends (juxt :state-id #(get-in % [:payload :to-micro]))
        ;; no slot is left for the end, so with the first one two rooms become one
        recalled (vec (for [length [9 18]
                            :let [store (episodic/memory-episodic-store)
                                  steps (walk-rooms (rooms-opts {:room-name [:a :b :c :d] :ending :terminal?
                                                                 :length length :store store :slots 4})
                                                    40)
                                  kept (into {} (map (juxt :ep-id ends)) (options-kept store))]
                            [{:keys [retired]} {:keys [recalled]}] (partition 2 1 steps)
                            {:keys [ep-id action-or-option] :as entry} recalled :when (vector? action-or-option)]
                        {:retired retired :before (kept ep-id) :now (ends entry)}))]
    (doseq [end [first second]]
      (is (some (fn [{:keys [retired before]}] (retired (end before))) recalled)
          "it was kept under a name that was given up since"))
    (is (not-any? (fn [{:keys [retired now]}] (some retired now)) recalled))))

(deftest another-run-recalls-an-option-by-the-look-of-where-it-began
  (doseq [ending [nil :terminal? :truncated?] named? [true false]]
    (testing (str "ending " ending " named " named?)
      (let [store (episodic/memory-episodic-store)
            opts {:ending ending :named? named? :store store}
            _ (walk-rooms (rooms-opts (assoc opts :room-name identity)) 40)
            before (into {} (map (juxt :ep-id identity)) (options-kept store))
            about (juxt :state-id :action-or-option)
            ;; it walks the same way, but there all rooms have other names
            steps (walk-rooms (rooms-opts (assoc opts :room-name [:a :b :c :d])) 20)
            recalled (for [{:keys [recalled] :as step} steps, entry recalled
                           :let [kept (before (:ep-id entry))] :when kept]
                       (assoc step :entry entry :kept kept))
            seen (set (map :look steps))
            known (set (for [{:keys [cue-sdr] :as option} (vals before) :when (seen cue-sdr)]
                         (about option)))]
        (is (< 3 (count known)))
        (is (empty? (remove (set (map (comp about :kept) recalled)) known)))
        (doseq [{:keys [room look entry kept]} recalled]
          (is (= room (:state-id kept)))
          (is (every? (set look) (:cue-sdr entry)))
          (is (= ([:a :b :c :d] room) (:state-id entry)))
          (is (nil? (get-in entry [:payload :to-micro])) "what it led to has no name here"))
        (when ending
          (is (some #(and (= :terminal-episode-end (get-in % [:payload :cause]))
                          (= 1.0 (:reward %)))
                    (map :entry recalled))
              "also the one that the reward came with"))))))

(deftest a-look-that-was-several-places-does-not-tell-another-run-which-it-is
  (let [store (episodic/memory-episodic-store)
        ;; the last room looks like the second, and from where it came is not seen
        eye (visual/adapter {:width 4 :height 4 :grid [2 2] :buckets 4
                             :event-threshold 1.0 :change-threshold 1.0})
        opts (fn [room-name]
               (-> (rooms-opts {:room-name room-name :named? true :store store})
                   (assoc :adapters [{:id :cam :adapter eye}])
                   (update-in [:env :observe]
                              (fn [observe]
                                (fn [{:keys [micro] :as env}]
                                  (cond-> (observe env)
                                    (= 3 micro) (assoc-in [:inputs :cam] (room-look 1))))))))
        _ (walk-rooms (opts identity) 40)
        before (set (map :ep-id (store/query-episodes store {:limit 256})))
        steps (walk-rooms (opts [:a :b :c :d]) 20)
        told-in (set (for [{:keys [room recalled]} steps :when (some (comp before :ep-id) recalled)]
                       room))]
    (is (= [1 1 1 1] (for [room (range 4)]
                       (count (set (map :look (filter #(= room (:room %)) steps)))))))
    (is (= #{0 2} told-in))))

(deftest another-run-does-not-hide-what-this-one-found
  (let [opts (fn [store room-name]
               (update-in (rooms-opts {:room-name room-name :named? true :store store}) [:env :step]
                          (fn [act] (fn [env action]
                                      (cond-> (act env action)
                                        (= 9 (:step action)) (assoc :shock? true))))))
        own (fn [store]
              (let [others (set (map :ep-id (store/query-episodes store {:limit 256})))
                    began (inc (reduce max -1 (map :end-tick (store/query-episodes store {:limit 256}))))]
                (for [{:keys [room recalled]} (walk-rooms (opts store identity) 24)]
                  [room (set (for [{:keys [ep-id state-id action-or-option end-tick]} recalled
                                   :when (not (others ep-id))]
                               [state-id action-or-option (- end-tick began)]))])))
        alone (own (episodic/memory-episodic-store))
        ;; there the same names meant other rooms
        shared (episodic/memory-episodic-store)
        _ (walk-rooms (opts shared [1 2 3 0]) 40)]
    (is (some (comp seq second) alone))
    (is (= alone (own shared)))))

(deftest another-run-knows-a-look-by-what-is-kept-of-it
  (doseq [most [64 12 10]]
    (testing (str "at most " most " features")
      (let [store (episodic/memory-episodic-store)
            opts (fn [room-name]
                   (-> (rooms-opts {:room-name room-name :named? true :store store})
                       (dissoc :spatial-layout)
                       (assoc-in [:config :hierarchical-inference :max-observe-bits] most)))
            _ (walk-rooms (opts identity) 24)
            before (into {} (map (juxt :ep-id :state-id)) (store/query-episodes store {:limit 256}))
            recalled (for [{:keys [room look recalled]} (walk-rooms (opts [:a :b :c :d]) 12)
                           {:keys [ep-id state-id cue-sdr]} recalled :when (before ep-id)]
                       {:rooms [room (before ep-id) state-id] :all? (= look cue-sdr)})]
        (is (= #{[0 0 :a] [1 1 :b] [2 2 :c] [3 3 :d]} (set (map :rooms recalled))))
        (is (every? #(= (= 64 most) (:all? %)) recalled))))))

(deftest episodes-of-merged-states-are-asked-for
  (let [asked (atom []) inner (episodic/memory-episodic-store)
        store (reify store/EpisodicStore
                (append-episodes! [_ es] (store/append-episodes! inner es))
                (query-episodes [_ q] (swap! asked conj (:state-id q)) (store/query-episodes inner q))
                (update-episode-stats! [_ u] (store/update-episode-stats! inner u))
                (prune-episodes! [_ o] (store/prune-episodes! inner o)))
        r (rt/advance (rt/make-runtime (assoc-in (walk-opts) [:config :episodic-store] store)) 24)]
    (is (every? (set @asked) (keys (get-in r [:grounding :registry :redirects]))))))

(deftest spatial-layout-reaches-apical-context-and-survives-snapshot
  (let [layout (online/make-map
                {:n-max 4 :initial-features {:a {:u [1.0 0.0 0.0]}}})
        seen (atom nil)
        opts ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        runtime (rt/make-runtime
                 (-> opts
                     (assoc :spatial-layout layout)
                     (assoc-in [:collaborators :efference-copy]
                               (fn [tm-state ctx]
                                 (reset! seen (:spatial-layout ctx))
                                 [tm-state {}]))))
        stepped (rt/step runtime)
        restored (rt/restore (rt/snapshot stepped))]
    (is (some? (:spatial-layout runtime)))
    (is (= 1 (long (:stream-event-count @seen))))
    (is (= (online/feature-state (:spatial-layout stepped) :a)
           (online/feature-state (:spatial-layout restored) :a)))))

(deftest quiet-boundary-consolidates-spatial-layout
  (let [layout (online/make-map
                {:n-max 4 :initial-features {:a {:u [1.0 0.0 0.0]}}})
        opts (-> ((var-get (resolve 'holon.sensorimotor.runtime-test/soft-reset-opts)))
                 (assoc :spatial-layout layout)
                 (assoc-in [:config :consolidation :enabled?] true))
        result (rt/advance (rt/make-runtime opts) 2)]
    (is (= 1 (long (get-in result [:spatial-layout :consolidations]))))))


(deftest episodic-context-runs-after-scope-and-scores-before-learning
  (let [episodic-store (episodic/memory-episodic-store)
        episode {:ep-id "runtime-context" :level 1
                 :layout-epoch 0 :regime-epoch 0 :episode-number 0
                 :start-tick 0 :end-tick 0 :time-bucket 0
                 :state-id 0 :action-or-option 0 :outcome 1
                 :need-deltas {} :duration 1.0 :reward 1.0 :damage 0.0
                 :salience 2.0 :cue-sdr [] :payload {:to-micro 1}}
        _ (store/append-episodes! episodic-store [episode])
        opts ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        runtime (rt/make-runtime
                 (assoc-in opts [:config :episodic-store] episodic-store))
        seen (atom nil)
        original hierarchy-runtime/attach-inference
        stepped (with-redefs [hierarchy-runtime/attach-inference
                              (fn [ctx rt]
                                (reset! seen ctx)
                                (original ctx rt))]
                  (rt/step runtime))
        context @seen
        recalled (first (store/query-episodes
                         episodic-store {:ep-id "runtime-context"}))]
    (is (some? (:scope context)))
    (is (seq (get-in context [:working-context :entries])))
    (is (= 1.0 (get-in context [:working-context :overlays
                                :transitions [0 0] 1])))
    (is (vector? (get-in context [:working-context :blend-log-weights])))
    (is (pos? (double (get-in stepped [:retrieval :blend-weight]))))
    (is (number? (get-in stepped [:retrieval :latency-p99-ms])))
    (is (pos? (double (get-in stepped [:retrieval :context-gain]))))
    (is (= 1 (:recall-count recalled)))
    (is (> (:salience recalled) 2.0))
    (is (not (contains? (rt/snapshot stepped) :episodic-store)))
    (is (not (contains? (:working-context (rt/snapshot stepped)) :store)))))


(defn- recalling-opts
  "An agent with no experience of its own that recalls what came of each action
  where it is now: `recalled`, by the parts of an outcome. What does come of it
  is that both needs stay as they were, that an alarm sounds, and no reward.
  `recorded` is what else is special about these episodes."
  [recalled weights & [recorded]]
  (let [base (integration-opts)
        schema (grounding/make-outcome-schema
                (get-in base [:config :needs]) [:alarm]
                {:factored? true :reward {:id :external} :modality-weights weights})
        store (episodic/memory-episodic-store)]
    (store/append-episodes!
     store (for [action [0 1]]
             (merge {:ep-id (str "recalled-" action) :level 0 :layout-epoch 0 :regime-epoch 0
                     :episode-number 0 :start-tick 0 :end-tick 0 :time-bucket 0
                     :state-id :scope/a :action-or-option action :outcome recalled
                     :need-deltas {} :duration 1.0 :reward 0.0 :damage 0.0
                     :salience 2.0 :cue-sdr [] :payload {:to-micro :scope/a}}
                    recorded)))
    (-> base
        (update :config dissoc :preferences)
        (assoc-in [:config :episodic-store] store)
        (assoc-in [:config :grounding :outcome-schema] schema)
        (assoc-in [:initial :regions :action-model]
                  (belief/make-action-model {:actions 2 :states 2 :outcome-schema schema
                                             :prior 1.0 :forget 1.0}))
        (with-env-step #(assoc % :need-deltas {} :need-values {:health 0.1 :ammo 0.6}
                               :events [:alarm])))))

(deftest recalling-is-judged-by-all-parts-of-an-outcome
  (let [came {:need/health 1 :need/ammo 1 :event/alarm 1 :reward/external 1}
        gain (fn [recalled weights]
               (let [r (rt/step (rt/make-runtime (recalling-opts recalled weights {:payload {}})))]
                 (is (= came (get-in r [:grounding :last-grounded :outcome])))
                 (get-in r [:working-context :context-gain])))
        rounded #(/ (Math/round (* 1.0e6 (double %))) 1.0e6)
        three (Math/log 3.0) two (Math/log 2.0)]
    (testing "a part that was recalled right was one of three or two without that"
      (is (= (rounded (+ three three two three)) (rounded (gain came {})))))
    (testing "each counts by the weight it was given"
      (is (= (rounded (+ (* 0.5 three) (* 2.0 three) (* 3.0 two)))
             (rounded (gain came {:need/health 0.5 :need/ammo 2.0 :event/alarm 3.0
                                  :reward/external 0.0})))))
    (testing "and one that was recalled wrong is held against it"
      (doseq [part (keys came)]
        (is (neg? (gain (assoc came part 0) {})) part)))
    (testing "but not if nothing was recalled about it"
      (is (= (rounded (+ three three))
             (rounded (gain (select-keys came [:need/ammo :reward/external]) {})))))))

(deftest recalling-is-judged-by-where-an-action-led
  ;; Of the two states of this model both are in use, so a place is one of two. What
  ;; was recalled of it is all that is told apart here. An open step is judged as soon
  ;; as it is known where it led.
  (let [came {:need/health 1 :need/ammo 1 :event/alarm 1 :reward/external 1}
        opts (fn [open? leads-to]
               (let [stay (fn [env] (assoc env :room :scope/a))]
                 (-> (recalling-opts came {} {:outcome nil :payload (if leads-to {:to-micro leads-to} {})})
                     (update-in [:env :step] (fn [step] (fn [env action]
                                                          (let [r (update (step env action) :env stay)]
                                                            (if open?
                                                              (update r :transition dissoc :state-id :next-state-id)
                                                              (assoc-in r [:transition :next-state-id] :scope/a))))))
                     (assoc-in [:config :grounding :registry]
                               (reduce (fn [reg id] (first (grounding/ensure-state reg id)))
                                       (grounding/make-state-registry {:max-active 2}) [:scope/a :scope/b]))
                     (cond-> open? (update-in [:config :grounding] dissoc :next-state-fn)))))
        weights (fn [open? leads-to]
                  (let [r (cond-> (rt/step (rt/make-runtime (opts open? leads-to))) open? rt/step)]
                    (get-in r [:working-context :blend-log-weights])))
        lead (fn [[without with]] (- (double with) (double without)))]
    (doseq [open? [false true]]
      (testing (if open? "a step that is still open" "a step that is closed at once")
        (is (= [0.0 0.0] (weights open? nil)) "nothing was recalled about it")
        (is (pos? (lead (weights open? :scope/a))))
        (is (neg? (lead (weights open? :scope/b))))))))

(deftest what-was-recalled-under-another-schema-is-not-judged
  ;; However little it is trusted, or the score would pass over it in silence
  (doseq [outcome [{:need/health 7 :need/ammo 1 :event/alarm 1 :reward/external 1} 1]
          trust [0.0 -3000.0]]
    (is (thrown-with-msg? Exception #"another outcome schema"
                          (rt/step (assoc (rt/make-runtime (recalling-opts outcome {}))
                                          :working-context {:blend-log-weights [0.0 trust]})))
        [outcome trust])))

(deftest recalling-is-judged-whatever-the-place-was-called
  (let [came {:need/health 1 :need/ammo 1 :event/alarm 1 :reward/external 1}
        looks (vec (cols-for (:feature-space (synthetic-opts)) :a))
        ;; the gain, and what was recalled about the action that was taken
        judged (fn [recorded change]
                 (let [opts (change (recalling-opts came {} recorded))
                       r (rt/step (rt/make-runtime opts))]
                   [(get-in r [:working-context :context-gain])
                    (into #{} (comp (filter #(pos? (long (:recall-count % 0)))) (map :ep-id))
                          (store/query-episodes (get-in opts [:config :episodic-store]) {}))]))
        [gain counted :as as-usual] (judged {} identity)]
    (is (pos? gain))
    (is (= 1 (count counted)))
    (testing "by a name that stands for another one by now"
      (is (= as-usual
             (judged {:state-id :scope/before}
                     #(assoc-in % [:config :grounding :registry]
                                (assoc (first (grounding/ensure-state
                                               (grounding/make-state-registry {:max-active 2}) :scope/a))
                                       :redirects {:scope/before :scope/a}
                                       :redirect-order [:scope/before]))))))
    (testing "in another run, where it looked the same, but for where it led, as names mean nothing here"
      (is (= (judged {:payload {}} identity) (judged {:state-id 7 :cue-sdr looks :payload {:named-by 0}} identity))))
    (testing "but not what another run says about another place of this name"
      (is (= as-usual
             (judged {} (fn [opts]
                          (let [store (get-in opts [:config :episodic-store])]
                            (store/append-episodes!
                             store (map #(-> (assoc % :ep-id (str "elsewhere, " (:ep-id %))
                                                    :cue-sdr [(inc (long (apply max looks)))])
                                             (assoc-in [:payload :named-by] 0))
                                        (store/query-episodes store {})))
                            opts))))))))

(deftest how-well-it-recalled-does-not-depend-on-how-much-that-is-trusted
  (let [came {:need/health 1 :need/ammo 1 :event/alarm 1 :reward/external 1}
        gain (fn [recalled trust]
               (let [r (rt/step (assoc (rt/make-runtime (recalling-opts recalled {}))
                                       :working-context {:blend-log-weights [0.0 trust]}))]
                 (get-in r [:working-context :context-gain])))
        gains (fn [recalled] (mapv #(gain recalled %) [0.0 -3.0 -30.0]))
        right (gains came)
        wrong (gains (update came :event/alarm dec))]
    (is (pos? (first right)))
    (is (= (repeat 3 (first right)) right) "trust that was lost can be earned again")
    (is (neg? (first wrong)))
    (is (= (repeat 3 (first wrong)) wrong) "what misleads is noticed though hardly trusted")))

(deftest what-misled-is-checked-by-inferring-the-present-without-it
  (let [came {:need/health 1 :need/ammo 1 :event/alarm 1 :reward/external 1}
        ;; most of what is recalled is that something else came of it
        misled (fn [leads-to]
                 (let [opts (recalling-opts (update-vals came dec) {}
                                            {:repeat-count 3 :duration 3.0
                                             :payload {:to-micro leads-to}})
                       memory (get-in opts [:config :episodic-store])]
                   (store/append-episodes!
                    memory (mapv #(assoc % :ep-id (str "right, " (:ep-id %)) :outcome came
                                         :repeat-count 1 :duration 1.0)
                                 (store/query-episodes memory {})))
                   [(rt/step (rt/make-runtime opts)) memory]))
        ;; the next step, and how often the present was inferred in it. It adds to
        ;; the memory, and what it adds is not for the other steps to recall
        next-step (fn [runtime memory]
                    (let [passes (atom 0)
                          infer hinf/step
                          own (doto (episodic/memory-episodic-store)
                                (store/append-episodes! (store/query-episodes memory {})))
                          runtime (rt/attach-episodic-store (rt/restore (rt/snapshot runtime)) own)]
                      [(with-redefs [hinf/step (fn [inf ctx] (swap! passes inc) (infer inf ctx))]
                         (rt/step runtime))
                       @passes]))
        sure #(update % :working-context dissoc :rerun?)
        nothing-recalled #(update % :working-context dissoc :entries)
        [there there-memory] (misled :scope/b)
        [here here-memory] (misled :scope/a)]
    (is (neg? (double (get-in there [:working-context :context-gain]))))
    (is (true? (get-in there [:working-context :rerun?])))
    (testing "it said that the action leads elsewhere, and is left out"
      (let [[doubting passes] (next-step there there-memory)
            [trusting trusting-passes] (next-step (sure there) there-memory)
            [forgetful forgetful-passes] (next-step (nothing-recalled there)
                                                    (episodic/memory-episodic-store))]
        (is (not= (:inference trusting) (:inference forgetful)))
        (is (= (:inference forgetful) (:inference doubting)))
        (is (= [2 1 1] [passes trusting-passes forgetful-passes]))
        (is (= 2 (get-in doubting [:working-context :passes])))
        (is (not (get-in forgetful [:working-context :rerun?]))
            "the doubt does not outlast the step")))
    (testing "it said rightly where the action leads, and stays"
      (let [[doubting passes] (next-step here here-memory)
            [trusting] (next-step (sure here) here-memory)
            [forgetful] (next-step (nothing-recalled here) (episodic/memory-episodic-store))]
        (is (not= (:inference trusting) (:inference forgetful)))
        (is (= (:inference trusting) (:inference doubting)))
        (is (= 2 passes))))
    (testing "a frozen agent goes on as if there were no doubt"
      (let [[frozen passes] (next-step (rt/freeze there) there-memory)
            [trusting] (next-step (rt/freeze (sure there)) there-memory)]
        (is (= 1 passes))
        (is (= (:inference trusting) (:inference frozen)))
        (is (= (agent-state/encode (:decision trusting))
               (agent-state/encode (:decision frozen))))))))

(deftest canonical-runtime-samples-and-restores-one-rng-stream
  (let [clamp-scope (fn [ctx]
                      (double-array [(max 0.0 (double (or (:last-reward ctx) 0.0)))]))
        make-opts (var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))
        opts (-> (make-opts)
                 (assoc-in [:config :scope-observation-fn] clamp-scope)
                 (assoc-in [:config :combine :selection-mode] :sample))
        runtime (rt/make-runtime opts)
        first-step (rt/step runtime)
        snapshot (rt/snapshot first-step)
        second-step (rt/step first-step)
        restored-next (rt/step (rt/restore snapshot))
        argmax-opts ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        argmax-step (rt/step
                     (rt/make-runtime
                      (-> argmax-opts
                          (assoc-in [:config :combine :selection-mode] :argmax)
                          (assoc-in [:config :scope-observation-fn] clamp-scope))))]
    (is (= :sample (get-in first-step [:decision :selection :selection-mode])))
    (is (integer? (get-in first-step [:decision :action-rng-state])))
    (is (= (get-in second-step [:decision :action])
           (get-in restored-next [:decision :action])))
    (is (= (get-in second-step [:decision :action-rng-state])
           (get-in restored-next [:decision :action-rng-state])))
    (is (not (contains? (:habitual runtime) :epsilon)))
    (is (= :argmax
           (get-in argmax-step [:decision :selection :selection-mode]))))
)

(deftest consolidation-captures-realized-evidence-without-recalled-contamination
  (let [make-opts (var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts))
        opts ((var-get (resolve 'holon.sensorimotor.runtime-test/synthetic-opts)))
        runtime (rt/make-runtime
                 (assoc-in opts [:config :consolidation :enabled?] true))
        stepped (rt/step runtime)
        state (:consolidation stepped)
        entries (:pending state)
        default-runtime (rt/make-runtime (make-opts))]
    (is (seq entries))
    (is (every? #(= :realized (:provenance %)) entries))
    (is (every? #(contains? % :active-columns) entries))
    (is (= (vec (get-in stepped [:decision :action-sdr]))
           (vec (:action-sdr (last entries)))))
    (is (every? #(contains? % :target-probs) entries))
    (is (every? #(contains? % :priors-consolidated?) entries))
    (is (= 0 (get-in state [:counters :consolidations] 0)))
    (is (= state (clojure.edn/read-string (pr-str state))))
    (is (not (contains? stepped :episodic-store)))
    (is (nil? (:consolidation default-runtime)))))


(deftest terminal-quiet-replay-is-deterministic-and-clears-live-activity
  (let [opts (soft-reset-opts)
        runtime (rt/make-runtime
                 (assoc-in opts [:config :consolidation :enabled?] true))
        replayed (atom [])
        original tm/replay-trajectory]
    (with-redefs [tm/replay-trajectory
                  (fn [tm-state trajectory opts]
                    (swap! replayed conj (count (:steps trajectory)))
                    (original tm-state trajectory opts))]
      (let [r1 (rt/step runtime)
            snapshot (rt/snapshot r1)
            r2 (rt/step r1)
            restored-r2 (rt/step (rt/restore snapshot))]
    (is (= :terminal (get-in r2 [:consolidation :quiet-reason])))
    (is (= 1 (get-in r2 [:consolidation :counters :consolidations])))
    (is (seq @replayed))
    (is (every? #{2} @replayed) "terminal HTM replay receives both realized steps")
    (is (empty? (get-in r2 [:consolidation :pending])))
    (is (zero? (alength ^longs (get-in r2 [:htm :active-cells]))))
    (is (zero? (alength ^longs (get-in r2 [:htm :winner-cells]))))
    (is (zero? (alength ^longs (get-in r2 [:htm :predicted-cells]))))
    (is (= (runtime-key r2) (runtime-key restored-r2)))
    (is (= (:consolidation r2) (:consolidation restored-r2)))))))

(deftest nothing-is-saved-if-saving-is-off
  (let [opts (soft-reset-opts)
        runtime (rt/make-runtime
                 (assoc-in opts [:config :consolidation]
                           {:enabled? true :save? false}))
        r2 (rt/advance runtime 2)]
    (is (nil? (get-in r2 [:consolidation :quiet-reason])))
    (is (zero? (long (get-in r2 [:consolidation :counters :consolidations]))))
    (is (= 1 (count (get-in r2 [:consolidation :pending]))))
    (is (= 2 (count (get-in r2 [:consolidation :pending 0 :steps]))))))


(deftest terminal-consolidation-does-not-distill-worse-than-expected-outcome
  (let [opts (soft-reset-opts)
        env (update (:env opts) :step
                    (fn [step-fn]
                      (fn [env action]
                        (let [result (step-fn env action)]
                          (if (:terminal? result)
                            (assoc result :reward -1.0 :drive-reduction -1.0)
                            result)))))
        runtime (rt/make-runtime
                 (-> opts
                     (assoc :env env)
                     with-external-reward
                     (assoc-in [:config :consolidation :enabled?] true)))
        terminal (rt/advance runtime 2)]
    (is (true? (:terminal? terminal)))
    (is (zero? (long (get-in terminal [:grounding :last-grounded :outcome
                                      :reward/external]))))
    (is (zero? (long (or (get-in terminal [:habitual :distill-step]) 0))))))


(deftest every-episode-end-is-saved
  (let [opts (soft-reset-opts)
        opts (update opts :env
                     (fn [env]
                       (update env :step
                               (fn [step-fn]
                                 (fn [e action-ctx]
                                   (let [result (step-fn e action-ctx)
                                         terminal? (odd? (long (:step action-ctx)))]
                                     (cond-> (assoc result :terminal? terminal?)
                                       terminal? (assoc :env (assoc (:env result) :step 0)))))))))
        opts (assoc-in opts [:config :consolidation :enabled?] true)
        runtime (rt/make-runtime opts)
        r2 (rt/advance runtime 2)
        r3 (rt/step r2)
        r4 (rt/step r3)]
    (is (= [1 1 2] (map #(get-in % [:consolidation :counters :consolidations]) [r2 r3 r4])))
    (is (nil? (get-in r3 [:consolidation :quiet-reason])))))


(deftest snapshot-excludes-nested-episodic-store-and-restores-by-reattachment
  (let [store (holon.agent.episodic/memory-episodic-store)
        opts (assoc-in (synthetic-opts) [:config :episodic-store] store)
        runtime (rt/make-runtime opts)
        snapshot (rt/snapshot runtime)
        restored (rt/restore snapshot)]
    (is (nil? (get-in snapshot [:holon.sensorimotor.runtime/config
                                :config :episodic-store])))
    (is (nil? (get-in restored [:holon.sensorimotor.runtime/config
                                :config :episodic-store])))
    (let [reattached (rt/attach-episodic-store restored store)]
      (is (identical? store
                      (get-in reattached [:holon.sensorimotor.runtime/config
                                          :config :episodic-store]))
      (is (map? (rt/step reattached))))))
)

(deftest terminal-replay-does-not-learn-recalled-apical-context
  (let [motor (fn [] (tm/sequence-memory
                      {:column-count 2 :cells-per-column 1 :min-threshold 1
                       :activation-threshold 1 :reduced-basal-threshold 1
                       :apical-input-size 512 :action-input-size 2}))
        saved (fn [recalled]
                (#'rt/realized-trajectory
                 {:htm (motor) :spatial-columns [0] :action-sdr [0]
                  :hierarchy {:goal-sdrs {0 [0 1 2 3]}}
                  :working-context {:recall-bits recalled}} 0))
        replayed (fn [step]
                   (let [{:keys [meta data]}
                         (ck/encode-tm (tm/replay-trajectory
                                        (motor) {:steps [step step step]}
                                        {:create-new-segments? true}))]
                     [meta (vec data)]))
        [plain recalled] (map saved [[] [3 4 5]])]
    (is (= [0 1 2 3] (:macro-apical-bits plain)) "what it is after itself is learned")
    (is (= plain recalled))
    (is (= (replayed plain) (replayed recalled)))
    (is (not= (replayed plain) (replayed (update recalled :macro-apical-bits conj 200)))
        "one more bit would be learned")))


(deftest poor-prequential-score-reduces-context-influence-and-is-checked-by-one-rerun
  (let [episodic-store (episodic/memory-episodic-store)
        episode {:ep-id "bad-runtime-context" :level 1
                 :layout-epoch 0 :regime-epoch 0 :episode-number 0
                 :start-tick 0 :end-tick 0 :time-bucket 0
                 :state-id 0 :action-or-option 0 :outcome 0
                 :need-deltas {} :duration 1.0 :reward 0.0 :damage 0.0
                 :salience 2.0 :cue-sdr [] :payload {:to-micro 1}}
        _ (store/append-episodes! episodic-store [episode])
        opts (assoc-in (synthetic-opts) [:config :episodic-store] episodic-store)
        runtime (rt/make-runtime opts)
        first-step (rt/step runtime)
        scale (working-context/blend-context-scale
               (get-in first-step [:working-context :blend-log-weights]))
        seen (atom nil)
        original hierarchy-runtime/attach-inference
        second-step (with-redefs [hierarchy-runtime/attach-inference
                                  (fn [ctx rt]
                                    (let [result (original ctx rt)]
                                      (reset! seen result)
                                      result))]
                      (rt/step first-step))
        second-context @seen]
    (is (neg? (double (get-in first-step [:working-context :context-gain]))))
    (is (true? (get-in first-step [:working-context :rerun?])))
    (is (< scale 1.0))
    (is (false? (get-in second-context [:working-context :rerun?])))
    (is (= 2 (get-in second-context [:working-context :passes])))))


(deftest retrieval-request-uses-current-and-active-goal-spacetime-frames
  (let [layout (online/make-map
                {:n-max 4 :initial-features {:a {:u [1.0 0.0 0.0]}
                                             :b {:u [0.0 1.0 0.0]}}})
        ctx {:spatial-layout layout :scope-fine-id :a
             :hierarchy {:shock {:shock-count 2}
                         :levels {0 {:level 0 :current {:basin :a}}
                                  1 {:level 1 :current {:basin :b :option :reach-b}}}}}
        framed ((var-get #'holon.sensorimotor.runtime/with-spacetime-frames) ctx 7)
        request ((var-get #'holon.sensorimotor.runtime/retrieval-request) framed 7)
        goal-frame (first (:goal-frames request))]
    (is (some? (get-in request [:frame :cell-id])))
    (is (= 7 (get-in request [:frame :tick])))
    (is (= 2 (get-in request [:frame :regime-epoch])))
    (is (some? (:cell-id goal-frame)))
    (is (= 1 (:level goal-frame)))
    (is (= 7 (:tick goal-frame)))))


(deftest realized-trajectory-uses-grounded-outcome-and-option-kind
  (let [outcome {:reward/external 2}
        option-id [:option :reach :a :b]
        ctx {:grounding {:last-grounded {:outcome outcome}}
             :outcome nil
             :hierarchy {:active {:top-level 1 :option option-id}
                         :levels {1 {:options {option-id {:kind :reach}}}}
             :working-context {:recall-bits [3 4 5]}}}
        item ((var-get #'holon.sensorimotor.runtime/realized-trajectory) ctx 0)]
    (is (= outcome (:outcome item)))
    (is (= :reach (:kind item)))))

(defn- two-room-opts
  "Four steps in room A, then three in room B, without an end."
  [consolidation]
  (-> (soft-reset-opts)
      (assoc-in [:env :step]
                (fn [env {:keys [action]}]
                  {:env (update env :step (fnil inc 0)) :reward 0.0
                   :need-values {:health 0.1 :ammo 1.0}
                   :transition {:action action :state 0 :next-state 0 :outcome 0}}))
      (assoc-in [:config :consolidation] (merge {:enabled? true} consolidation))
      (assoc-in [:config :reference-frames-fn]
                (fn [ctx] (if (<= (get-in ctx [:env-result :env :step]) 4) [:room-a] [:room-b])))))

(deftest leaving-a-reference-frame-saves-what-was-learned-there
  (let [replayed (atom [])
        original tm/replay-trajectory]
    (with-redefs [tm/replay-trajectory
                  (fn [tm trajectory opts]
                    (swap! replayed conj (map :reference-frame (:steps trajectory)))
                    (original tm trajectory opts))]
      (let [steps (vec (take 8 (iterate rt/step (rt/make-runtime (two-room-opts {})))))
            state (fn [i] (:consolidation (steps i)))]
        (is (= 4 (count (get-in (state 4) [:pending 0 :steps]))))
        (is (= :frame-change (:quiet-reason (state 5))))
        (is (= [(repeat 4 :room-a)] @replayed) "all of room A, nothing of room B")
        (is (= 1 (get-in (state 5) [:counters :consolidations])))
        (is (= [:room-b] (map :reference-frame (:pending (state 5))))
            "the first step in room B starts the new context")
        (is (nil? (:quiet-reason (state 6))))
        (is (= 3 (count (get-in (state 7) [:pending 0 :steps]))))))))

(deftest only-the-frames-that-were-left-are-saved
  ;; three steps in the room, two in its cupboard, two in the room again, and
  ;; then another room of the same house
  (let [frames (fn [i] (cond (<= i 3) [:room :house] (<= i 5) [:cupboard :room :house] (<= i 7) [:room :house] :else [:other-room :house]))
        replayed (atom [])
        original tm/replay-trajectory
        opts (assoc-in (two-room-opts {}) [:config :reference-frames-fn] (fn [ctx] (frames (get-in ctx [:env-result :env :step]))))]
    (with-redefs [tm/replay-trajectory
                  (fn [tm trajectory opts]
                    (swap! replayed conj [(:reference-frame trajectory) (count (:steps trajectory))])
                    (original tm trajectory opts))]
      (let [steps (vec (reductions (fn [runtime _]
                                     (reset! replayed [])
                                     (let [runtime (rt/step runtime)] (assoc runtime ::replayed @replayed)))
                                   (rt/make-runtime opts) (range 9)))
            state (fn [i] (:consolidation (steps i)))
            waiting (fn [i] (mapv (fn [t] [(:reference-frame t) (count (or (:steps t) [t]))]) (:pending (state i))))
            closed (keep-indexed (fn [i r] (when (= :frame-change (get-in r [:consolidation :quiet-reason])) i)) steps)]
        (is (= [6 8] closed) "going into the cupboard is not leaving the room")
        (is (= [[:room 3] [:cupboard 2]] (waiting 5)))
        (is (= [[:cupboard 2]] (::replayed (steps 6))) "coming out closes the cupboard only")
        (is (= [[:room 3] [:room 2]] (waiting 7)) "steps before and after it did not follow each other")
        (is (= #{:room :other-room} (set (map first (concat (waiting 7) (waiting 8))))))
        (is (= [[:other-room 1]] (waiting 8)))
        (is (= #{[:room 2] [:room 3]} (set (remove #(= :cupboard (first %)) (::replayed (steps 8))))) "the whole visit to the room")))))

(deftest saving-a-frame-does-not-disturb-the-running-sequence
  (let [run (fn [consolidation]
              (nth (iterate rt/step (rt/make-runtime (two-room-opts consolidation))) 5))
        saved (run {}) unsaved (run {:save? false})
        activity (fn [r] (mapv #(vec (get-in r [:htm %])) [:active-cells :winner-cells]))]
    (is (= 1 (get-in saved [:consolidation :counters :consolidations])))
    (is (= 0 (get-in unsaved [:consolidation :counters :consolidations])))
    (is (seq (first (activity saved))))
    (is (= (activity unsaved) (activity saved)))
    (is (map? (rt/step saved)) "and it goes on from there")))

(deftest a-world-without-episodes-is-saved-too
  (let [replayed (atom 0) orig tm/replay-trajectory
        opts (assoc-in (hierarchy-runtime-opts) [:config :consolidation]
                       {:enabled? true :min-interval 10 :max-replay-steps 8})
        states (with-redefs [tm/replay-trajectory
                             (fn [tm t opts] (swap! replayed inc) (orig tm t opts))]
                 (vec (take 80 (iterate rt/step (rt/make-runtime opts)))))
        reasons (keep-indexed (fn [i r] (when (= :macro-option (get-in r [:consolidation :quiet-reason])) i))
                              states)
        steps (fn [r] (mapcat :steps (get-in r [:consolidation :pending])))]
    (is (< 3 (count reasons)) "more often than the three times it used to be")
    (is (every? #(<= 10 %) (map - (rest reasons) reasons)))
    (is (pos? @replayed))
    (is (every? #(<= (count (:steps %)) 8)
                (mapcat #(concat (get-in % [:consolidation :pending])
                                 (get-in % [:consolidation :baseline])) states)))
    ;; a shock comes with the ninth step
    (is (= (range 8) (map :tick (steps (states 8)))) "the beginning of a long way is kept")
    (is (some #{:reach} (map second (keys (get-in (peek states) [:consolidation :wing-statistics])))))))

(deftest consolidation-keeps-working-over-many-frames
  (let [opts (-> (two-room-opts {})
                 ;; a shock would leave nothing to save
                 (assoc-in [:config :regions-event-fn] (constantly {}))
                 (assoc-in [:config :reference-frames-fn]
                           (fn [ctx] [(quot (get-in ctx [:env-result :env :step]) 3)])))
        reasons (map #(get-in % [:consolidation :quiet-reason])
                     (take 31 (iterate rt/step (rt/make-runtime opts))))]
    (is (= 10 (count (filter #{:frame-change} reasons))))))

(defn- route-opts
  "An agent that is led along `route` again and again, whatever it does. `end`,
  if any, is how each round ends, and nobody tells where that led. With
  :deferred? no other step tells it either: the agent sees it when it looks."
  [route {:keys [deferred? end consolidation]}]
  (-> (hierarchy-runtime-opts)
      (update :config dissoc :hierarchy)
      ;; one action, and nothing that comes as a shock
      (assoc-in [:config :efe-opts :costs] [0.0 100.0])
      (assoc-in [:config :regions-event-fn] (constantly {}))
      (assoc-in [:config :consolidation] (merge {:enabled? true} consolidation))
      (assoc :env {:initial {:t 0}
                   :observe (fn [{:keys [t]}]
                              {:inputs {:cam (slice-frame :a)}
                               :state-id (route t) :decision-state (route t)
                               :needs {:energy 0.5} :drives {:drive 0.8}
                               :attention {:focus []}})
                   :step (fn [{:keys [t]} _]
                           (let [to (mod (inc t) (count route))
                                 over? (and (some? end) (zero? to))]
                             (cond-> {:env {:t to} :reward 0.0 :outcome 0
                                      :transition {:action 0 :outcome 0 :reward 0.0}}
                               over? (assoc end true)
                               (not (or over? deferred?))
                               (assoc-in [:transition :next-state-id] (route to)))))})))

(deftest a-step-is-the-same-evidence-if-it-shows-later-where-it-led
  (let [learned (fn [runtime]
                  {:evidence (select-keys (:consolidation runtime) [:prior-evidence :wing-statistics])
                   :model (get-in runtime [:beliefs :action-model])
                   :habits (select-keys (:habitual runtime) [:weights :choice-weights])})
        ;; how often each room was left alone, and how often left
        rooms {:a [2.0 2.0] :b [4.0 2.0] :c [0.0 2.0]}]
    (doseq [[route end stays] [[[:a :a :b :b :b :c :a] :truncated? rooms]
                               [[:a :a :b :b :b :c :a] :terminal? (assoc rooms :a [2.0 4.0])]
                               ;; more rooms than the agent has states for
                               [[:a :b :c :d :e :f :b :a] :truncated? nil]]
            consolidation [{} {:min-interval 1 :idle-interval 3}]
            :let [rounds (* 2 (count route))
                  start (fn [deferred?]
                          (rt/make-runtime (route-opts route {:deferred? deferred? :end end
                                                              :consolidation consolidation})))
                  told (rt/advance (start false) rounds)
                  seen (rt/advance (start true) rounds)
                  again (nth (iterate #(rt/step (rt/restore (rt/snapshot %))) (start true)) rounds)
                  stay-counts (get-in seen [:consolidation :prior-evidence :stay-counts])]]
      (testing (str route " " end " " consolidation)
        (if stays
          (is (= {[:global 0] stays} stay-counts))
          (is (= (double (- rounds 2)) (reduce + 0.0 (mapcat val (stay-counts [:global 0]))))))
        (is (= (learned told) (learned seen)))
        (is (= (:consolidation seen) (:consolidation again)))
        (is (= (learned seen) (learned again)))))))

(deftest a-step-is-saved-once-it-shows-where-it-led
  (let [steps (fn [r k] (mapcat #(or (:steps %) [%]) (get-in r [:consolidation k])))
        runs (vec (take 13 (iterate rt/step (rt/make-runtime
                                             (route-opts [:a :b :c :d :e :f :b :a]
                                                         {:deferred? true
                                                          :consolidation {:idle-interval 3}})))))]
    (is (< 2 (get-in (peek runs) [:consolidation :counters :consolidations])))
    (is (seq (get-in (peek runs) [:grounding :registry :redirects])))
    (doseq [r (rest runs)
            :let [open (last (steps r :pending))]]
      (is (= (dec (:step r)) (:tick open)))
      (is (nil? (:next-state-id open)))
      (doseq [step (concat (steps r :baseline) (butlast (steps r :pending)))
              [id slot] [[:state-id :state-index] [:next-state-id :next-state-index]]]
        (is (some? (get step id)))
        (is (= (get step slot) (grounding/state-index (get-in r [:grounding :registry]) (get step id))))))))

(deftest an-option-ends-with-the-step-that-led-out-of-it
  (doseq [deferred? [false true]
          :let [opts (cond-> (assoc-in (hierarchy-runtime-opts) [:config :consolidation]
                                       {:enabled? true :min-interval 10})
                       deferred? (update :env update :step drop-next-state-id))
                ;; after each step and at each saving, as a step can be closed,
                ;; saved and forgotten all in one
                states (atom [])
                save consolidation/consolidate!
                runs (with-redefs [consolidation/consolidate! (fn [components]
                                                                (swap! states conj (:state components))
                                                                (save components))]
                       (vec (take 41 (iterate #(let [r (rt/step %)]
                                                 (swap! states conj (:consolidation r))
                                                 r)
                                              (rt/make-runtime opts)))))
                ;; as they were seen last, before they were saved or forgotten
                steps (into {} (for [{:keys [baseline pending]} @states
                                     waiting (concat baseline pending)
                                     step (or (:steps waiting) [waiting])]
                                 [(:tick step) step]))
                ;; the hierarchy counts from one
                ended (into {} (for [{:keys [kind tick duration option-kind]} (get-in (peek runs) [:hierarchy :events])
                                     :when (#{:option-terminated :option-interrupted} kind)]
                                 [(dec tick) [option-kind (when (= :option-terminated kind) duration)]]))
                ;; what was known of durations before the shock is gone
                shocked (get-in (peek runs) [:consolidation :shock-step])]]
    (testing (if deferred? "deferred" "immediate")
      (is (= (range 40) (sort (keys steps))))
      (is (< 5 (count (filter second (vals ended)))))
      (is (some (comp nil? second) (vals ended)) "one was cut short")
      (is (= ended (into {} (for [[tick {:keys [kind duration]}] steps :when (or duration (ended tick))]
                              [tick [kind duration]]))))
      (is (= (frequencies (map first (filter second (vals (remove (comp (partial >= shocked) key) ended)))))
             (into {} (for [[[_ kind] {:keys [n]}] (get-in (peek runs) [:consolidation :wing-statistics])]
                        [kind n])))))))

(deftest an-option-is-saved-before-the-surprise-that-follows-it
  (let [bias (fn [model] (get-in model [:prior-table :stay-bias]))
        run (fn [deferred?]
              (let [saved (atom [])
                    save consolidation/consolidate!
                    opts (-> (hierarchy-runtime-opts)
                             (assoc-in [:config :regions-event-fn] (constantly {}))
                             (update-in [:env :step]
                                        (fn [step-fn]
                                          (fn [env action]
                                            ;; the first option ends with step 6
                                            (cond-> (step-fn env action)
                                              (= 7 (:step action)) (assoc :shock? true)))))
                             (assoc-in [:config :consolidation] {:enabled? true :min-interval 1}))]
                [(with-redefs [consolidation/consolidate!
                               (fn [components]
                                 (let [after (save components)]
                                   (when-not (:shock? components) (swap! saved conj (bias (:action-model after))))
                                   after))]
                   (vec (take 11 (iterate rt/step (rt/make-runtime
                                                   (cond-> opts
                                                     deferred? (update :env update :step drop-next-state-id)))))))
                 @saved]))
        [[told told-saved] [seen seen-saved]] (map run [false true])
        bias (fn [r] (bias (get-in r [:beliefs :action-model])))]
    (is (some? (bias (told 7))))
    (is (nil? (bias (seen 7))) "it shows only now that the option ended")
    (is (= [(bias (told 7))] told-saved seen-saved))
    (doseq [i [8 9 10]]
      (is (= nil (bias (told i)) (bias (seen i))) "the shock makes it doubtful")
      (is (empty? (get-in (seen i) [:consolidation :prior-evidence])) i)
      (is (= 1 (get-in (seen i) [:consolidation :counters :consolidations])) i))))

(deftest a-shock-is-handled-in-the-regime-of-the-present-step
  ;; the agent sees a shock at step 3, and with that step the regime changes
  (doseq [[quiet deferred? after] [[:idle true 5] [:frame-change false 5] [:frame-change true 5]]
          :let [opts (-> (route-opts [:a :b :c :a :b :c :a :b]
                                     {:deferred? deferred?
                                      :consolidation (when (= :idle quiet) {:min-interval 1 :idle-interval 4})})
                         (assoc-in [:config :hierarchy] (get-in (hierarchy-runtime-opts) [:config :hierarchy]))
                         (cond-> (= :frame-change quiet)
                           (assoc-in [:config :reference-frames-fn]
                                     (fn [{:keys [step]}] [(if (< step after) :here :there)])))
                         (update-in [:env :observe]
                                    (fn [observe]
                                      (fn [{:keys [t] :as env}]
                                        (cond-> (observe env) (= 3 t) (assoc :shock? true))))))
                {:keys [quiet-reason baseline pending]}
                (:consolidation (rt/advance (rt/make-runtime opts) (inc after)))]]
    (testing (str quiet (when deferred? " deferred"))
      (is (= quiet quiet-reason))
      (is (= [[4 1] [after 1]] (map (juxt :tick :regime-epoch) (concat baseline pending)))
          "nothing is left of what was before, and what came after it is saved"))))

;; The names of the places are all that a domain is here
(def ^:private rounds
  {"rooms" [:porch :hall :kitchen :stairs :cellar] "algebra" [1 2 4 8 7 5]})

(defn- shocked-opts
  "An agent that is led round `route`. `shocks`, {step what}, come with the :result of
  the step, with the :look or in a :region. It has a map, a :hierarchy, or :neither."
  [route {:keys [has from deferred? shocks consolidation]}]
  (let [came (fn [at m step] (cond-> m (= at from) (merge (shocks step))))
        opts (-> (route-opts route {:deferred? deferred? :consolidation consolidation})
                 (cond-> (= :map has) (assoc :spatial-layout (online/make-map {:n-max 8}))
                         (= :hierarchy has) (assoc-in [:config :hierarchy]
                                                      (get-in (hierarchy-runtime-opts) [:config :hierarchy])))
                 (update-in [:env :initial] assoc :now 0)
                 (update-in [:env :observe] (fn [look] (fn [env] (came :look (look env) (:now env)))))
                 (update-in [:env :step]
                            (fn [act] (fn [env action]
                                        (-> (came :result (act env action) (:step action))
                                            (assoc-in [:env :now] (inc (:now env))))))))
        learn (:regions (::rt/collaborators (rt/make-runtime opts)))]
    (cond-> opts
      (= :region from)
      (assoc :collaborators
             {:regions (fn [state ctx]
                         (cond-> (learn state ctx)
                           (shocks (:step ctx)) (assoc-in [:channel-calibration :c] {:regime :shock :at (:step ctx)})))}))))

(deftest a-shock-is-handled-once
  (doseq [[domain route] rounds
          has [:map :hierarchy :neither]
          deferred? [false true]
          [from what] [[:result {:shock? true}] [:look {:shock? true}] [:region {:shock? true}]
                       [:result {:damage 0.5}] [:result {:shock-residual 100.0}] [:look {:shock-residual 100.0}]
                       [:result {:shock? true :damage 0.5}]]
          [steps left] [[[5] 4.0] [[5 6] 2.0] [[4 7] 2.0]]
          :let [start (rt/make-runtime (shocked-opts route {:has has :from from :deferred? deferred?
                                                            :shocks (zipmap steps (repeat what))}))
                r (rt/advance (assoc-in start [:inference :learner :model :pi0] 16.0) 11)]]
    (testing (str domain ", " has (when deferred? ", deferred") ", " from " " what " at " steps)
      (is (= left (get-in r [:inference :learner :model :pi0])) "what is trusted is halved once for each, in logarithms")
      (is (= [] (filter #(<= % (peek steps))
                        (for [t (get-in r [:consolidation :pending]) step (or (:steps t) [t])] (:tick step))))
          "nothing that waited is left"))))

(deftest a-regime-begins-with-what-the-shock-brought
  (doseq [[domain route] rounds
          deferred? [false true]
          [from asks-from] [[:look 5] [:result 6]]]
    (testing (str domain (when deferred? ", deferred") ", with the " from)
      (let [store (episodic/memory-episodic-store)
            asked (atom [])
            retrieve retrieval/retrieve-context]
        (with-redefs [retrieval/retrieve-context
                      (fn [store state {:keys [tick frame regime-epoch] :as request}]
                        (swap! asked conj [tick (:regime-epoch frame) regime-epoch])
                        (retrieve store state request))]
          (rt/advance (rt/make-runtime
                       (assoc-in (shocked-opts route {:has :hierarchy :from from :deferred? deferred?
                                                      :shocks {5 {:shock? true}}})
                                 [:config :episodic-store] store))
                      9))
        (is (= (for [tick (range 9) :let [epoch (if (< tick asks-from) 0 1)]] [tick epoch epoch]) @asked))
        (let [kept (into (sorted-map) (map (juxt :end-tick :regime-epoch)) (store/query-episodes store {:level 0}))]
          (is (= 1 (kept 5)) "the step with the shock")
          (is (= #{0} (set (vals (dissoc (into {} (take-while #(< (key %) 5) kept)) 5))))))))))

(deftest a-shock-takes-back-what-was-saved
  (doseq [[domain route] rounds
          has [:map :hierarchy :neither]
          deferred? [false true]]
    (testing (str domain ", " has (when deferred? ", deferred"))
      (let [opts (shocked-opts route {:has has :from :result :deferred? deferred? :shocks {12 {:shock? true}}
                                      :consolidation {:min-interval 1 :idle-interval 4}})
            told (juxt #(get-in % [:beliefs :action-model :prior-table])
                       #(not-empty (get-in % [:consolidation :wing-statistics])))
            runs (vec (take 14 (iterate rt/step (rt/make-runtime opts))))]
        (is (some? (first (told (runs 12)))))
        (is (= [nil nil] (told (runs 13))))))))

(deftest a-shock-does-the-same-to-steps-however-they-wait
  ;; In one trajectory, as they do, or each by itself. With a layout each was in a
  ;; wing, and without one in a regime. What came after the shock is not doubtful
  (doseq [[wings? deferred? left] (for [wings? [true false] deferred? [false true]] [wings? deferred? [6 7]])
          :let [run (fn [at-most]
                      (rt/advance
                       (rt/make-runtime
                        (-> (route-opts [:a :b :c :a :b :c :a :b]
                                        {:deferred? deferred? :consolidation {:max-replay-steps at-most}})
                            (cond-> wings? (assoc :spatial-layout (online/make-map {:n-max 4}))
                                    (not wings?) (assoc-in [:config :hierarchy]
                                                           (get-in (hierarchy-runtime-opts) [:config :hierarchy])))
                            (update-in [:env :step]
                                       (fn [act] (fn [env action]
                                                   (cond-> (act env action)
                                                     (= 5 (:step action)) (assoc :shock? true)))))))
                       8))
                waiting (fn [r] (for [t (get-in r [:consolidation :pending]) step (or (:steps t) [t])] (:tick step)))
                model (fn [r] (get-in r [:beliefs :action-model]))
                [single in-one] (map run [0 64])]]
    (testing (str (if wings? "wings" "regimes") (when deferred? ", deferred"))
      (is (= left (waiting single) (waiting in-one)))
      (is (= (model single) (model in-one))))))

(deftest a-deferred-step-tells-the-hierarchy-what-an-ordinary-one-does
  (let [;; by step: what came of the action, the alarm of the scope, and the look.
        ;; Now and then a channel of the regions has a shock as well
        results {2 {:reward 0.5 :damage 0.25 :shock-residual 0.9 :drive-residual 1.5}
                 6 {:shock? true} 18 {:shock-residual 0.3} 20 {:shock? true} 21 {:terminal? true}}
        alarms {15 0.85 16 0.72 17 0.61 18 0.52 19 0.44}
        looks {4 {:uncertainty 0.2 :shock-residual 0.7 :drive-residual 0.8
                  :critic-residual 2.5 :td-residual 3.5}
               11 {:shock? true} 19 {:shock-residual 0.1}}
        run (fn [deferred?]
              (let [opts (-> (hierarchy-runtime-opts)
                             (assoc :spatial-layout (online/make-map {:n-max 8 :L 2}))
                             ;; one action
                             (assoc-in [:config :efe-opts :costs] [0.0 100.0])
                             (update-in [:env :observe]
                                        (fn [look] (fn [{:keys [micro tick] :as env}]
                                                     (-> (merge (look env) (looks tick))
                                                         (assoc-in [:inputs :cam] (room-look micro))))))
                             (update-in [:env :step]
                                        (fn [act] (fn [env action]
                                                    (merge (act env action) (results (:step action))))))
                             (cond-> deferred? (update :env update :step drop-next-state-id)))
                    steps (atom -1)
                    told (atom [])
                    hear h/step]
                (with-redefs [srt/regime-alarms
                              (fn [_]
                                (when-let [strength (alarms (swap! steps inc))]
                                  [{:id "scope/f0" :strength strength}]))
                              h/step
                              (fn [state data]
                                (let [state (hear state data)]
                                  (swap! told conj (assoc data :detector (:shock state)))
                                  state))]
                  (let [runs (vec (take 23 (iterate rt/step (rt/make-runtime opts))))]
                    {:told @told
                     :surprise (map #(get-in % [:inference :last-metrics :tree-free-energy])
                                    (rest runs))}))))
        [ordinary deferred] (map run [false true])
        shocks (fn [{:keys [told]}] (keep-indexed #(when (:shock? %2) %1) told))]
    (is (= [0.85 0.72 0.61 0.3 0.44] (map :shock-residual (subvec (:told ordinary) 15 20))))
    (is (seq (remove #{6 11 20} (shocks ordinary))) "a region had one")
    (is (= (shocks ordinary) (shocks deferred)))
    (is (= 22 (count (:told ordinary)) (count (:told deferred))))
    (doseq [[step a b] (map vector (range) (:told ordinary) (:told deferred))
            fact [:shock? :shock-residual :drive-residual :critic-residual :td-residual :detector
                  :prev-state-id :action :next-state-id :reward :need-deltas :damage :uncertainty
                  :terminal? :tick-offset :spacetime-frame :active-columns]]
      (is (= (fact a) (fact b)) (str fact " of step " step)))
    ;; the models differ, as one of the agents learns a step later
    (doseq [{:keys [told surprise]} [ordinary deferred]]
      (is (= surprise (map :tree-free-energy told)) "how surprising each look was, once"))))

(deftest the-agent-notices-by-itself-that-it-is-in-another-frame
  (let [r (rng/make-rng 11)
        width (:n (:feature-space (two-room-opts {})))
        looks (vec (repeatedly 15 #(vec (sort (rng/sample-indices r width 10)))))
        halls (vec (repeatedly 2 (fn [] (vec (repeatedly 30 #(looks (rng/next-int! r 15)))))))
        move {[0] 1 [1] -1}
        ;; to one end, to the other one, and half of the way back
        walk (fn [tracker hall]
               (first (reduce (fn [[t at] a]
                                (let [to (max 0 (min 29 (+ at (move a))))]
                                  [(models/observe t a (get-in halls [hall to])) to]))
                              [(models/observe tracker nil (get-in halls [hall 5])) 5]
                              (concat (repeat 30 [0]) (repeat 30 [1]) (repeat 15 [0])))))
        began (System/nanoTime)
        after-one (walk models/nothing 0)
        trained (walk after-one 1)
        _ (println "learned the halls in" (count (:log trained)) "steps and"
                   (quot (- (System/nanoTime) began) 1000000) "ms")
        first-hall (atlas/whereabouts after-one)
        second-hall (atlas/whereabouts trained)
        opts (-> (two-room-opts {})
                 (update :config dissoc :reference-frames-fn)
                 (assoc-in [:initial :frame-tracker] trained)
                 (update-in [:initial :htm] (fn [{:keys [params]}]
                                              (tm/sequence-memory (assoc params :column-count 150))))
                 ;; one sense that shows where in the hall the agent is
                 (assoc :adapters [{:id :cam :adapter {:id :cam :modalities [:touch]
                                                       :observe (fn [_ look] {:blocks {:look {:modality :touch :width width
                                                                                              :bits look}}})}}]
                        :feature-space (holon.agent.features/make-space [{:id :cam/look :width width :modality :touch}]))
                 (assoc-in [:env :observe]
                           (fn [{:keys [hall at health ammo]}]
                             {:inputs {:cam (get-in halls [hall at])} :need-values {:health health :ammo ammo}}))
                 (assoc-in [:env :initial] {:hall 0 :at 8 :step 0 :health 0.1 :ammo 1.0})
                 (assoc-in [:env :step]
                           (fn [env {:keys [action]}]
                             (let [env (update env :step inc)
                                   env (if (= 12 (:step env))
                                         (assoc env :hall 1 :at 15)
                                         (update env :at #(max 0 (min 29 (+ % (move [action]))))))]
                               {:env env :reward 0.0 :need-values {:health 0.1 :ammo 1.0}
                                :transition {:action action :state 0 :next-state 0 :outcome 0}})))
                 (assoc-in [:collaborators :spatial-pooler]
                           (fn [state ctx] [state {:active-columns
                                                   (get-in halls [(get-in ctx [:env :hall]) (get-in ctx [:env :at])])}]))
                 ;; the scope of this test has 16 columns
                 ((fn [opts]
                    (let [std (rt/standard-collaborators
                               {:action-space (:action-space opts) :feature-space (:feature-space opts)
                                :descriptor (:descriptor opts) :config (:config opts)})]
                      (update opts :collaborators merge
                         (into {} (for [k [:scope]]
                                    [k (fn [state ctx]
                                         ((std k) state
                                          (update ctx :spatial-columns
                                                  (fn [cols] (vec (sort (distinct (map #(mod % 16) cols))))))))])))))))
        steps (vec (take 26 (iterate rt/step (rt/make-runtime opts))))
        frames (mapv :reference-frames steps)
        saved (keep-indexed (fn [i s] (when (= :frame-change (get-in s [:consolidation :quiet-reason])) i)) steps)]
    (println "runtime frames" frames "saved at" (vec saved))
    (is (some? first-hall))
    (is (some? second-hall))
    (is (not= first-hall second-hall))
    (is (= [first-hall nil second-hall] (take 3 (dedupe (subvec frames 11))))
        "sure of the first hall, then not sure, then sure of the other")
    (is (= second-hall (peek frames)))
    (is (= [(.indexOf frames second-hall)] saved) "the first hall was saved once, when the second was recognized")
    (testing "decisions look ahead on the map, also while the agent finds out where it is"
      (let [method #(get-in % [:decision :efe :method])]
        (is (= :frame-efe-sweep (method (steps 11))))
        (is (= :frame-efe-sweep
               (method (first (filter #(and (:decision %) (pos? (:step %))
                                            (nil? (:reference-frames %)))
                                      steps)))))
        (is (seq (get-in (steps 11) [:frame-outcomes :looks])))))
    (testing "a snapshot goes on the same"
      (let [copy (rt/restore (rt/snapshot (steps 25)))
            ahead (fn [runtime]
                    (mapv (juxt :reference-frames :frame-tracker :env #(get-in % [:decision :action]))
                          (take 4 (iterate rt/step runtime))))
            of-copy (ahead copy)]
        (is (= second-hall (first (second of-copy))))
        (is (= of-copy (ahead (steps 25))))))))

(deftest map-habit-certainty-and-uniform-transitions-gate-decisions
  (let [gate @#'rt/map-habit-certainty
        uniform? @#'rt/uniform-map-transitions?
        k0 [0 {[0] [0]} [1.0] 2]
        d0 [0 {[0] [0]} [2.0] 8]
        d1 [1 {[0] [0]} [0.0] 8]
        d2 [0 {[0] [0]} [2.0] 9]]
    (is (= {:log-habitual-weight 0.0} (gate {:here {k0 0.6 d0 0.4}} {:log-habitual-weight 1.0})))
    (is (= {:log-habitual-weight 1.0} (gate {:here {k0 0.9 d0 0.1}} {:log-habitual-weight 1.0})))
    (is (= {:log-habitual-weight 1.0} (gate {:here {}} {:log-habitual-weight 1.0})))
    (is (true? (uniform? {:moves {[0] [1.0] [1] [-1.0]}}
                         {:here {k0 1.0} :places {k0 {:next {[0] d0 [1] d0}}}}))
        "identical mapped non-self destinations cannot distinguish actions")
    (is (true? (uniform? {:moves {[0] [1.0]}}
                         {:here {k0 1.0} :places {k0 {:next {[0] d0 [1] d1}}}}))
        "single-move tracker landing on the same destination look across models")
    (is (false? (uniform? {:moves {[0] [1.0] [1] [-1.0]}}
                          {:here {k0 1.0} :places {k0 {:next {[0] d0 [1] d1}}}}))
        "multi-move spatial frames preserve distinct places sharing a look")
    (is (false? (uniform? {:moves {[0] [1.0]}}
                          {:here {k0 1.0} :places {k0 {:next {[0] d0 [1] k0}}}}))
        "self-loops distinguish moving from staying")
    (is (false? (uniform? {:moves {[0] [1.0]}}
                          {:here {k0 1.0} :places {k0 {:next {[0] d0 [1] d1} :untried {[0] 0.5}}}}))
        "untried actions retain epistemic outlook")
    (is (false? (uniform? {:moves {[0] [1.0]}}
                          {:here {k0 1.0} :places {k0 {:next {[0] d0 [1] d2}}}}))
        "distinct destination looks remain distinguishable")))
