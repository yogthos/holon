(ns holon.agent.consolidation
  "Provenance-safe realized-trajectory queue, quiet-boundary scheduler, and
  deterministic HTM replay for complementary-learning consolidation."
  (:require [clojure.edn :as edn]
            [holon.agent.distill :as distill]
            [holon.agent.habitual :as habitual]
            [holon.agent.semimarkov :as semimarkov]
            [holon.canonical :as canon]
            [holon.columns.temporal-memory :as tm]
            [holon.region.belief-action-model :as belief]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(declare update-wing-statistics!)

(def defaults
  {:enabled? false :queue-cap 64 :baseline-cap 16
   :save? true         ; false collects steps but never saves them
   :min-interval 64    ; ticks between saves within one context
   :idle-interval 500  ; saves at least that often
   :max-replay-steps 64  ; longest trajectory
   :replay-steps 64      ; replayed at one consolidation
   :max-instances 256  ; states whose own evidence is kept per action
   :max-visits 64      ; visits to one of them that count, the latest
   :pi0-sample-cap 64 :pi0-eta 0.1 :pi0-ratio-clamp 1.25
   :duration-prior-cap 2.0 :distill-rate 0.15 :distill-discount 0.9
   :min-confidence 0.75 :min-margin 0.1 :max-uncertainty 0.25 :max-delta 0.1
   :shock-factor 0.5 :seed 20261221})

(defn make-state
  ([] (make-state {}))
  ([opts]
   (let [cfg (merge defaults opts)]
     {:schema-version 1 :type :consolidation :config cfg
      :pending [] :baseline [] :layout-epoch 0 :regime-epoch 0
      :wing-statistics {} :prior-evidence {} :seen-at {} :pi0-samples [] :rng-state (long (:seed cfg))
      :priors-consolidated? false :last-quiet-tick nil
      :counters {:realized-enqueued 0 :rejected-recalled 0
                 :consolidations 0 :last-tick nil}})))

(defn enqueue-realized!
  "Append one direct realized trajectory; recalled provenance is rejected.
  A trajectory that is still going on replaces its earlier version."
  [state trajectory]
  (if (not= :realized (:provenance trajectory))
    (update-in state [:counters :rejected-recalled] (fnil inc 0))
    (let [queue-cap (long (get-in state [:config :queue-cap]))
          sequence (long (get-in state [:counters :realized-enqueued] 0))
          item (assoc trajectory
                      :trajectory-id (or (:trajectory-id trajectory)
                                         [:realized (long (:tick trajectory 0)) sequence])
                      :consolidated-count (get-in state [:counters :consolidations] 0)
                      :priors-consolidated? (boolean (:priors-consolidated? state)))]
      (cond-> (-> state
                  (update :pending
                          (fn [pending]
                            (vec (take-last queue-cap
                                            (conj (filterv #(not= (:trajectory-id item)
                                                                  (:trajectory-id %))
                                                           pending)
                                                  item)))))
                  (update-in [:counters :realized-enqueued] (fnil inc 0)))
        ;; how long something takes does not depend on whether it went well
        (and (canon/finite-number? (:duration item))
             (>= (double (:duration item)) 1.0))
        (update-wing-statistics! [(or (:wing item) :global) (:kind item :stay)]
                                 (double (:duration item)))))))

(def context-boundaries
  "Boundaries after which the current context is gone. What was learned in it
  has to be saved then, however recent the last save was."
  #{:terminal :frame-change})

(defn quiet-boundary?
  "Return :terminal, :frame-change, :macro-option, :idle, or nil when no quiet
  consolidation is allowed. The last two come no more often than every
  :min-interval ticks. :idle comes when nothing else did for :idle-interval."
  [state {:keys [terminal? frame-changed? kind tick]}]
  (let [cfg (:config state)
        tick (long (or tick 0))
        since (- tick (long (or (:last-quiet-tick state) 0)))]
    (when (and (:enabled? cfg) (:save? cfg) (seq (:pending state)))
      (cond
        terminal? :terminal
        frame-changed? :frame-change
        (and (= :option-terminated kind)
             (>= since (long (:min-interval cfg)))) :macro-option
        (>= since (long (:idle-interval cfg))) :idle))))

(defn mark-consolidated!
  "Record one quiet consolidation. What was pending joins the bounded baseline
  that later replays mix in, so that new things do not wash out the old."
  [state tick]
  (-> state
      (update :baseline #(vec (take-last (long (get-in state [:config :baseline-cap]))
                                         (concat % (:pending state)))))
      (assoc :pending [] :last-quiet-tick (long tick))
      (update-in [:counters :consolidations] (fnil inc 0))
      (assoc-in [:counters :last-tick] (long tick))))

(defn update-wing-statistics!
  "Update bounded Welford statistics for one named wing value."
  [state wing value]
  (let [old (get-in state [:wing-statistics wing] {:n 0 :mean 0.0 :m2 0.0})
        n (inc (long (:n old)))
        x (double value)
        delta (- x (double (:mean old)))
        mean (+ (double (:mean old)) (/ delta (double n)))
        m2 (+ (double (:m2 old)) (* delta (- x mean)))]
    (assoc-in state [:wing-statistics wing] {:n n :mean mean :m2 m2})))

(defn record-pi0-sample!
  "Append one quiet-consolidation precision-prior sample with a hard cap."
  [state value]
  (let [cap (long (get-in state [:config :pi0-sample-cap] 64))]
    (update state :pi0-samples
            (fn [xs] (vec (take-last cap (conj (vec xs) (double value))))))))

(defn- trajectory-steps [trajectory]
  (let [steps (:steps trajectory)]
    (if (seq steps)
      (mapv #(merge (dissoc trajectory :steps) %) steps)
      [trajectory])))

(defn- eligible-trajectory? [trajectory]
  (let [steps (trajectory-steps trajectory)
        total (fn [k] (reduce + 0.0 (map #(double (get % k 0.0)) steps)))
        clean? (every? #(and (= :realized (:provenance %))
                             (not (:failure? %)) (not (:shock? %))
                             (<= (double (:damage % 0.0)) 0.0)) steps)
        positive? (or (pos? (total :drive-reduction))
                      (pos? (total :reward))
                      (pos? (total :realized-utility)))]
    (and clean? positive?
         (>= (total :realized-utility) (total :expected-utility)))))

(defn distill-trajectory
  [habitual-state trajectory opts]
  (let [cfg (merge defaults opts)
        steps (trajectory-steps trajectory)
        n (count steps)]
    (if-not (eligible-trajectory? trajectory)
      habitual-state
      (reduce (fn [h [i step]]
                (let [rate (* (double (:distill-rate cfg))
                              (Math/pow (double (:distill-discount cfg))
                                        (double (- n i 1))))]
                  (habitual/distill
                   h (:phi step)
                   {:action-probs (:target-probs step)
                    :margin (:margin step 0.0)
                    :uncertainty (:uncertainty step 0.0)}
                   {:rate rate
                    :min-confidence (:min-confidence cfg)
                    :min-margin (:min-margin cfg)
                    :max-uncertainty (:max-uncertainty cfg)
                    :max-delta (:max-delta cfg)})))
              habitual-state (map-indexed vector steps)))))

(defn- trimmed-median [xs]
  (let [xs (vec (sort (map double xs)))
        trim (long (Math/floor (* 0.1 (count xs))))
        kept (subvec xs trim (- (count xs) trim))
        n (count kept)
        mid (quot n 2)]
    (if (odd? n)
      (nth kept mid)
      (/ (+ (nth kept (dec mid)) (nth kept mid)) 2.0))))

(defn update-pi0-edge
  [pi0 samples opts]
  (let [cfg (merge defaults opts)
        old (double pi0)
        lo (double (:min-pi opts 0.05))
        hi (double (:max-pi opts 20.0))]
    (when-not (and (canon/finite-number? old) (pos? old)
                   (every? #(and (canon/finite-number? %) (pos? (double %))) samples))
      (throw (ex-info "pi0 and its samples must be positive finite"
                      {:pi0 pi0 :samples samples})))
    (if (< (count samples) 5)
      old
      (let [samples (take-last (long (:pi0-sample-cap cfg)) samples)
            med (trimmed-median samples)
            eta (double (:pi0-eta cfg))
            ratio (double (:pi0-ratio-clamp cfg))
            raw (Math/exp (+ (* (- 1.0 eta) (Math/log old))
                             (* eta (Math/log med))))
            target (min (* ratio old) (max (/ old ratio) raw))]
        (min hi (max lo target))))))

(defn update-wing-duration-prior
  [model wing kind {:keys [n mean m2]}]
  (if (< (long (or n 0)) 2)
    model
    (let [n (long n)
          mean (double mean)
          m2 (double m2)
          mu (max 1.0e-3 (- mean 1.0))
          variance (max 1.0e-3 (/ m2 (double (dec n))))
          cap (double (:duration-prior-cap model 2.0))
          raw-shape (/ (* mu mu) variance)
          raw-rate (/ mu variance)
          scale (min 1.0 (/ cap (max raw-shape raw-rate)))
          shape (* scale raw-shape)
          rate (* scale raw-rate)]
      (assoc-in model [:group-duration-priors :priors wing kind]
                {:shape shape :rate rate}))))

(defn snapshot [state]
  (edn/read-string (pr-str state)))


(defn- replay-batch
  "What to replay: the trajectories that are new, the latest first, then kept
  ones at random, up to :replay-steps. Which ones are chosen made no measurable
  difference, but how many did."
  [state]
  (let [steps (fn [t] (max 1 (count (:steps t))))
        fresh (vec (rseq (vec (:pending state))))
        known (set (map :trajectory-id fresh))
        kept (vec (sort-by (comp str :trajectory-id) (remove (comp known :trajectory-id) (:baseline state))))
        rng-state (long-array [(:rng-state state)])
        order (vec (rng/permutation rng-state (count kept)))
        budget (long (get-in state [:config :replay-steps] (:replay-steps defaults)))]
    {:trajectories
     (loop [out [] left budget todo (concat fresh (map kept order))]
       (if-let [t (first todo)]
         (let [left (- left (long (steps t)))]
           (if (and (seq out) (neg? left)) out (recur (conj out t) left (rest todo))))
         out))
     :rng-state (rng/state rng-state)}))

(defn select-replay-trajectories
  "The trajectories that the next consolidation replays, in order. The same
  state always gives the same ones."
  [state]
  (:trajectories (replay-batch state)))

(defn replay-consolidation
  "Replay the selected trajectories with gentle HTM learning and persistent
  deterministic baseline selection, then mark the quiet consolidation complete."
  ([tm state] (replay-consolidation tm state tm/replay-trajectory))
  ([tm state replay-fn]
   (if (empty? (:pending state))
     {:tm tm :state state}
     (let [{:keys [trajectories rng-state]} (replay-batch state)
           tm' (reduce (fn [tm trajectory]
                         (replay-fn tm trajectory {:perm-scale 0.35}))
                       tm trajectories)
           tick (long (or (:tick (last (:pending state))) 0))
           state' (-> state
                      (assoc :rng-state rng-state)
                      (mark-consolidated! tick))]
       {:tm tm' :state state'})))
)

(defn- bump-index [v i n]
  (let [v (or v (vec (repeat n 0.0)))]
    (update v (long i) (fnil inc 0.0))))

(defn- prior-evidence-step
  "Counts by state, so that what holds in general can be told from what is so
  in the state that was visited most."
  [acc step]
  (let [instance (or (:state-id step) (:state-index step) :unknown)
        wing (or (:wing step) :global)
        action (:action step)
        state (:state-index step)
        next-state (:next-state-index step)
        outcome (:outcome step)]
    (if-not (integer? action)
      acc
      (let [acc (cond-> acc
                  (some? state) (assoc-in [:group-of state] wing)
                  (some? next-state) (assoc-in [:group-of next-state] wing))
            acc (if (and (integer? state) (integer? next-state))
                  (update-in acc [:stay-counts [wing action] instance]
                             bump-index (if (= state next-state) 0 1) 2)
                  acc)]
        (cond
          (and (integer? outcome) (:flat-K acc))
          (update-in acc [:outcomes wing action instance] bump-index outcome
                     (long (:flat-K acc 2)))

          (map? outcome)
          (reduce (fn [a [mid o]]
                    (if (integer? o)
                      (update-in a [:modalities wing mid action instance] bump-index o
                                 (long (get-in acc [:modality-K mid] 2)))
                      a))
                  acc outcome)
          :else acc)))))

(defn- evidence-prior-table
  "What to expect of a state not known yet, from all states of its kind."
  [evidence]
  (let [by-action (fn [rows] (update-vals rows (comp distill/general vals)))]
    {:group-of (:group-of evidence)
     :outcomes (update-vals (:outcomes evidence) by-action)
     :modalities (update-vals (:modalities evidence) #(update-vals % by-action))
     :stay-bias (reduce-kv (fn [table [wing action] by-state]
                             (assoc-in table [wing action] (distill/general (vals by-state))))
                           {} (:stay-counts evidence))}))

(defn- each-table
  "Apply `f` to every table {state counts} in the evidence."
  [evidence f]
  (cond-> evidence
    (:outcomes evidence) (update :outcomes update-vals #(update-vals % f))
    (:modalities evidence) (update :modalities update-vals
                                   (fn [ms] (update-vals ms #(update-vals % f))))
    (:stay-counts evidence) (update :stay-counts update-vals f)))

(defn- limit-instances
  "What is so now counts, not what was so once. Of the states, those seen
  latest are kept: if the most visited were, nothing new could ever get in.
  And of the visits to one state, about the last `:max-visits` count."
  [evidence seen-at {:keys [max-instances max-visits]}]
  (let [fade (fn [counts]
               (let [n (double (reduce + 0.0 counts))]
                 (if (<= n (double max-visits)) counts (mapv #(* (double %) (/ (double max-visits) n)) counts))))]
    (each-table evidence
                (fn [by-state]
                  (update-vals
                   (if (<= (count by-state) (long max-instances))
                     by-state
                     (into {} (take max-instances
                                    (sort-by (fn [[id counts]]
                                               [(- (long (seen-at id 0))) (- (double (reduce + counts))) (str id)])
                                             by-state))))
                   fade)))))

(defn- instances
  "The states that `evidence` tells of."
  [evidence]
  (let [seen (volatile! #{})]
    (each-table evidence (fn [by-state] (vswap! seen into (keys by-state)) by-state))
    @seen))

(defn rename-states
  "Evidence of states that are folded into others belongs to those."
  [state canonical]
  (cond-> state
    (seq (:seen-at state))
    (update :seen-at (partial reduce-kv (fn [m id at] (update m (canonical id) (fnil max 0) at)) {}))
    (seq (:prior-evidence state))
    (update :prior-evidence each-table
            (fn [by-state]
              (reduce-kv (fn [m id counts]
                           (update m (canonical id) #(if % (mapv + % counts) counts)))
                         {} by-state)))))

(defn- merge-prior-evidence [old new]
  (cond
    (and (map? old) (map? new)) (merge-with merge-prior-evidence old new)
    (and (sequential? old) (sequential? new)) (mapv + old new)
    (and (number? old) (number? new)) (+ old new)
    :else (or new old)))

(defn- consolidate-action-priors [model state]
  (if (nil? model)
    [model state]
    (let [new-evidence (reduce (fn [acc trajectory]
                                 (reduce prior-evidence-step acc (trajectory-steps trajectory)))
                               {:flat-K (:outcomes model)
                                :modality-K (into {}
                                                  (for [m (:modalities model)]
                                                    [(:id m) (:K m)]))}
                               (:pending state))
          new-evidence (dissoc new-evidence :flat-K :modality-K)
          now (inc (long (reduce max 0 (vals (:seen-at state)))))
          seen-at (into (or (:seen-at state) {}) (map #(vector % now)) (instances new-evidence))
          evidence (limit-instances (merge-prior-evidence (:prior-evidence state {}) new-evidence)
                                    seen-at (merge defaults (:config state)))]
      (if (empty? evidence)
        [model state]
        [(belief/reset-prepared-cache
          (assoc model :prior-table (evidence-prior-table evidence)))
         (assoc state :priors-consolidated? true :prior-evidence evidence
                :seen-at (select-keys seen-at (instances evidence)))]))))

(defn- consolidate-duration-priors [model state]
  (if (nil? model)
    model
    (let [external-groups (reduce (fn [groups trajectory]
                                    (reduce (fn [groups step]
                                              (cond-> groups
                                                (:state-id step)
                                                (assoc (:state-id step) (or (:wing step) :global))
                                                (:next-state-id step)
                                                (assoc (:next-state-id step) (or (:wing step) :global))))
                                            groups (trajectory-steps trajectory)))
                                  {} (:pending state))
          model (update model :group-duration-priors
                        (fn [table]
                          (-> (or table {})
                              (update :group-of #(merge % external-groups))
                              (assoc :duration-prior-cap
                                     (:duration-prior-cap model 2.0)))))]
      (reduce (fn [m [[wing kind] stats]]
                (update-wing-duration-prior m wing kind stats))
              model (:wing-statistics state)))))

(defn- relax-pi0 [pi0]
  (if (sequential? pi0)
    (mapv #(Math/sqrt (double %)) pi0)
    (Math/sqrt (double pi0))))

(defn- update-inference-prior [model state]
  (if (or (nil? model) (empty? (:pi0-samples state)))
    model
    (let [opts (merge (:config state)
                      (select-keys model [:min-pi :max-pi]))
          update-edge #(update-pi0-edge % (:pi0-samples state) opts)]
      (update model :pi0
              (fn [pi0]
                (if (sequential? pi0)
                  (mapv update-edge pi0)
                  (update-edge pi0)))))))

(defn- wing-of [step] (or (:wing step) :global))

(defn- shock-affected? [shock-wings current-epoch step]
  (or (and (:wing step) (contains? shock-wings (:wing step)))
      (and (nil? (:wing step))
           (< (long (:regime-epoch step 0)) (long current-epoch)))))

(defn- without
  "What is left of `trajectory` without the steps that are `affected?`, in pieces:
  what came before such a step and what came after it did not follow each other."
  [affected? trajectory]
  (let [steps (trajectory-steps trajectory)]
    (if (not-any? affected? steps)
      [trajectory]
      (map-indexed (fn [i piece]
                     (assoc (last piece) :trajectory-id [(:trajectory-id trajectory) i]
                            :steps (vec piece)))
                   (remove (comp affected? first) (partition-by affected? steps))))))

(defn- scale-habitual-weights [table factor]
  (if (map? table)
    (reduce-kv (fn [m a row]
                 (assoc m a (reduce-kv (fn [rm f w] (assoc rm f (* (double w) (double factor)))) {} row)))
               {} table)
    {}))

(defn- discount-habitual [habitual factor]
  (when habitual
    (-> habitual
        (update :weights scale-habitual-weights factor)
        (update :choice-weights scale-habitual-weights factor)
        (assoc :traces {} :trace-shares {}))))

(defn- shock-sweep
  "Drops what is known of the wings with a shock, and of all steps without a wing from
  before `:regime-epoch`. Each step is asked by itself: what a trajectory says of itself
  is only so of the last one. What was made of the evidence goes with it."
  [components cfg]
  (let [state (:state components)
        current-epoch (long (:regime-epoch components 0))
        steps (fn [trajectories] (mapcat trajectory-steps trajectories))
        shock-wings (into #{} (comp (filter :shock?) (map wing-of)) (steps (:pending state)))
        affected? #(shock-affected? shock-wings current-epoch %)
        removed (filter affected? (steps (concat (:pending state) (:baseline state))))
        left (fn [trajectories] (vec (mapcat #(without affected? %) trajectories)))
        doubtful (into shock-wings (map wing-of) removed)
        of-other-wings (fn [wing-kinds] (into {} (remove (comp doubtful ffirst)) wing-kinds))
        state' (-> state
                   (update :pending left)
                   (update :baseline left)
                   (assoc :pi0-samples [] :quiet-reason :shock
                          :prior-evidence {} :seen-at {} :priors-consolidated? false)
                   (update :wing-statistics of-other-wings))
        factor (double (:shock-factor cfg))
        action-rows (distinct
                     (keep (fn [step]
                             (when (and (integer? (:action step))
                                        (integer? (:state-index step)))
                               [(:action step) (:state-index step)]))
                           removed))
        semimarkov-states (distinct (keep :state-id removed))
        action-model (reduce (fn [model [action state]]
                               (if model
                                 (belief/discount-model-row
                                  model {:factor factor :action action :state state})
                                 model))
                             (:action-model components) action-rows)
        action-model (if (:prior-table action-model)
                       (belief/reset-prepared-cache (dissoc action-model :prior-table))
                       action-model)
        semimarkov-model (reduce (fn [model state]
                                   (if model
                                     (semimarkov/shock-discount-state model state factor)
                                     model))
                                 (:semimarkov components) semimarkov-states)
        semimarkov-model (cond-> semimarkov-model
                           (get-in semimarkov-model [:group-duration-priors :priors])
                           (update-in [:group-duration-priors :priors] #(reduce dissoc % doubtful)))
        inference-model (some-> (:inference-model components)
                                (update :pi0 relax-pi0))
        habitual-state (discount-habitual (:habitual components) factor)]
    (cond-> (assoc components
                   :state state' :action-model action-model :semimarkov semimarkov-model
                   :inference-model inference-model)
      (contains? components :habitual) (assoc :habitual habitual-state))))

(defn consolidate!
  "Save what is waiting into the models and the sequence memory. If nothing
  waits, `components` come back as they were. A shock saves nothing: it drops
  what it makes doubtful, waiting or saved before."
  [components]
  (let [state (:state components)
        cfg (merge defaults (:config state) (:options components))]
    (cond
      (nil? state)
      components

      (:shock? components)
      (shock-sweep components cfg)

      (empty? (:pending state))
      components

      :else
      (let [[action-model state] (consolidate-action-priors
                                  (:action-model components) state)
            semimarkov-model (consolidate-duration-priors
                              (:semimarkov components) state)
            ;; What happened is replayed whether it went well or not. Habits
            ;; are made only of what went well (`distill-trajectory`), and once
            ;; of each, since replaying something does not make it more common.
            batch (replay-batch state)
            habitual-state (when (:habitual components)
                             (reduce (fn [h trajectory]
                                       (distill-trajectory h trajectory cfg))
                                     (:habitual components) (:pending state)))
            replay-fn (or (:replay-fn components) tm/replay-trajectory)
            replayed (if (not= false (:replay? components))
                       (update (replay-consolidation (:tm components) state replay-fn)
                               :tm #(cond-> %
                                      (:keep-activity? components)
                                      (tm/with-activity-of (:tm components))))
                       {:tm (:tm components)
                        :state (-> (mark-consolidated!
                                    state (long (or (:tick (last (:pending state))) 0)))
                                   (assoc :rng-state (:rng-state batch)))})
            inference-model (update-inference-prior
                             (:inference-model components) state)]
        (assoc components
               :tm (:tm replayed)
               :state (assoc (:state replayed) :pi0-samples [])
               :action-model action-model :semimarkov semimarkov-model
               :inference-model inference-model :habitual habitual-state)))))
