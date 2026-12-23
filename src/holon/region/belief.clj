(ns holon.region.belief
  "Per-region Bayesian belief channel nodes with frozen v1 conjugate
  likelihoods/priors, O(1) updates, predictive statistics, schema-safe combine,
  transfer/archive, and forecast-ledger hooks."
  (:require [holon.canonical :as canon]
            [holon.region.schema :as schema]
            [holon.region.input :as input]
            [holon.region.calibration :as cal]
            [holon.lattice.ledger :as ledger]
            [holon.region.belief-action-model :as am]))

(def default-forget 0.99)
(def default-shock-discount 0.25)

(defn- valid-rho [rho]
  (let [r (double rho)]
    (when-not (and (number? rho) (== r r) (<= 0.0 r 1.0))
      (throw (ex-info "belief forgetting factor must be in [0,1]"
                      {:forget rho})))
    r))

(defn forget-node
  "Exponentially discount a channel node's sufficient statistics toward its
  prior by factor `rho` in [0,1] (1 = unchanged). Does not add an outcome."
  [node rho]
  (let [r (valid-rho rho)]
    (if (== r 1.0)
      node
      (case (:type node)
        :count
        (if (and (zero? (double (get node :sum-counts 0.0)))
                 (zero? (double (get node :exposure 0.0))))
          node
          (assoc node
                 :sum-counts (* r (double (get node :sum-counts 0.0)))
                 :exposure (* r (double (get node :exposure 0.0)))))
        :binary
        (if (and (zero? (double (get node :successes 0)))
                 (zero? (double (get node :failures 0))))
          node
          (assoc node
                 :successes (* r (double (get node :successes 0)))
                 :failures (* r (double (get node :failures 0)))))
        (:categorical :binned)
        (if (every? zero? (:counts node))
          node
          (assoc node :counts (mapv #(* r (double %)) (:counts node))))
        (throw (ex-info "cannot forget non-channel node" {:error :invalid-node}))))))

(defn shock-discount
  "Temper a channel node's accumulated posterior evidence toward the prior
  after a calibration shock; returns the discounted node."
  [node factor]
  (forget-node node factor))

(defn make-channel-node
  "Create a channel node from a channel schema map (or schema record)."
  [{:keys [channel-id type K prior support-bins bin-edges] :as ch}]
  (let [K (long (or K 1))
        sch (schema/channel-schema (assoc ch :channel-id (or channel-id (:channel-id ch))))
        sch (update sch :support-bins #(vec (or % [{:lo 0 :hi :inf}])))]
    (case type
      :count {:schema sch :type :count :channel-id (:channel-id sch) :K K
              :prior {:alpha (double (or (:alpha prior) 1.0))
                      :beta (double (or (:beta prior) 1.0))}
              :sum-counts 0.0 :exposure 0.0
              :source-weights {} :forecast-ledger-id nil :archived? false}
      :binary {:schema sch :type :binary :channel-id (:channel-id sch) :K K
               :prior {:alpha (double (or (:alpha prior) 1.0))
                       :beta (double (or (:beta prior) 1.0))}
               :successes 0 :failures 0
               :source-weights {} :forecast-ledger-id nil :archived? false}
      (:categorical :binned)
      {:schema sch :type type :channel-id (:channel-id sch) :K K
       :prior (vec (or (when (sequential? prior) prior)
                       (when (map? prior) nil)
                       (repeat K 1.0)))
       :counts (vec (repeat K 0))
       :source-weights {} :forecast-ledger-id nil :archived? false}
      (throw (ex-info "unsupported channel type" {:error :invalid-channel :type type})))))

(defn meta-node
  [region-id]
  {:type :meta :region-id region-id :schema {:schema-version 1 :kind :meta}
   :n-samples 0 :source-weights {}})

(defn update-node
  "Observe one outcome on a channel node; returns updated node. O(1).
  3-arity applies exponential forgetting factor `rho` in [0,1] to the old
  sufficient statistics before adding the new outcome; 2-arity is additive
  (rho=1) for the frozen v1 conjugate contract."
  ([node outcome] (update-node node outcome 1.0))
  ([node outcome rho]
   (let [r (valid-rho rho)
         o outcome
         base (if (== r 1.0) node (forget-node node r))]
     (case (:type node)
       :count
       (do
         (when-not (and (number? o) (>= (double o) 0.0))
           (throw (ex-info "count outcome must be non-negative" {:error :invalid-outcome :outcome o})))
         (let [c (double o)]
           (assoc base
                  :sum-counts (+ (double (get base :sum-counts 0.0)) c)
                  :exposure (+ (double (get base :exposure 0.0)) 1.0))))
       :binary
       (let [b (cond
                 (or (= o true) (= o 1) (= o 1.0)) 1
                 (or (= o false) (= o 0) (= o 0.0)) 0
                 :else nil)]
         (when (nil? b)
           (throw (ex-info "binary outcome must be 0/1" {:error :invalid-outcome :outcome o})))
         (if (= b 1)
           (assoc base :successes (inc (get base :successes 0)))
           (assoc base :failures (inc (get base :failures 0)))))
       (:categorical :binned)
       (let [k (long o)]
         (when-not (and (>= k 0) (< k (long (:K node))))
           (throw (ex-info "outcome outside declared support"
                           {:error :invalid-outcome :outcome o :K (:K node)})))
         (assoc base :counts (update (:counts base) k inc)))
       (throw (ex-info "cannot update non-channel node" {:error :invalid-node}))))))

(defn predictive
  "Posterior predictive distribution over declared outcomes/bins."
  [node]
  (case (:type node)
    :count
    (let [a (+ (double (:sum-counts node)) (double (get-in node [:prior :alpha] 1.0)))
          b (+ (double (:exposure node)) (double (get-in node [:prior :beta] 1.0)))
          mean (/ a b)
          var (+ mean (/ mean (max b 1e-12)))]
      {:type :negative-binomial :params {:alpha a :beta b}
       :support (vec (:support-bins (:schema node)))
       :mean mean :variance var})
    :binary
    (let [a (+ (double (get node :successes 0)) (double (get-in node [:prior :alpha] 1.0)))
          b (+ (double (get node :failures 0)) (double (get-in node [:prior :beta] 1.0)))
          p (/ a (+ a b))]
      {:type :beta-binomial :params {:alpha a :beta b}
       :support [{:outcome 0 :prob (- 1.0 p)} {:outcome 1 :prob p}]
       :mean p :variance (/ (* p (- 1.0 p)) (+ a b 1.0))})
    (:categorical :binned)
    (let [K (long (:K node))
          cs (mapv (fn [i] (+ (double (get-in node [:counts i] 0))
                              (double (get-in node [:prior i] 1.0)))) (range K))
          tot (reduce + 0.0 cs)
          qs (mapv #(/ (double %) tot) cs)
          mean (reduce + 0.0 (map * qs (range K)))
          ex2 (reduce + 0.0 (map (fn [i q] (* q i i)) (range K) qs))
          var (- ex2 (* mean mean))]
      {:type :dirichlet-multinomial :params {:alpha cs}
       :support (vec (or (:support-bins (:schema node))
                         (mapv (fn [i] {:outcome i}) (range K))))
       :mean mean :variance var :probs qs})
    (throw (ex-info "unknown node type" {:error :invalid-node}))))

(defn predictive-probs
  "Probability vector over declared discrete outcomes/bins for K>=2."
  [node]
  (case (:type node)
    :binary (let [p (:mean (predictive node))] [(- 1.0 p) p])
    (:categorical :binned) (:probs (predictive node))
    :count (let [{:keys [mean variance]} (predictive node)] [1.0])
    [1.0]))

(defn precision-norm [node]
  (let [K (long (:K node))]
    (if (<= K 1)
      1.0
      (cal/precision-norm (predictive-probs node) K))))

(defn uncertainty [node] (:variance (predictive node)))
(defn source-weights [node] (or (:source-weights node) {}))
(defn regime [node] (or (:regime node) {:flag :stable :probability 1.0}))
(defn schema-of [node] (:schema node))

(defn compatible?
  "Digest equality plus full canonical schema equality (collision guard)."
  [a b]
  (let [sa (:schema a) sb (:schema b)
        ha (schema/digest sa) hb (schema/digest sb)]
    (and (= ha hb) (schema/full-equal? sa sb))))

(defn combine-nodes
  "Combine two compatible nodes additively; returns [combined-node or nil, status]."
  [a b]
  (if-not (and (= (:type a) (:type b)) (= (:channel-id a) (:channel-id b))
               (compatible? a b))
    [nil :incompatible]
    (case (:type a)
      :count
      (let [n (assoc a :sum-counts (+ (double (:sum-counts a)) (double (:sum-counts b)))
                     :exposure (+ (double (:exposure a)) (double (:exposure b)))
                     :source-weights (merge-with + (or (:source-weights a) {})
                                                 (or (:source-weights b) {})))]
        [n :combined])
      :binary
      [(assoc a :successes (+ (:successes a) (:successes b))
              :failures (+ (:failures a) (:failures b))) :combined]
      (:categorical :binned)
      [(assoc a :counts (mapv + (:counts a) (:counts b))) :combined])))

(defn archive-node [node]
  (assoc node :archived? true :active? false))

(defn issue-forecast
  "Issue a forecast-ledger entry for binary prediction prob; returns [node ledger id]."
  [node ledger-prob ledger]
  (let [[ledger' id] (ledger/issue! (or ledger (ledger/make-ledger))
                                    {:prob (double ledger-prob)
                                     :node (:channel-id node)
                                     :channel (:channel-id node)
                                     :meta {:node-type (:type node)}})]
    [(assoc node :forecast-ledger-id id) ledger' id]))

(defn resolve-forecast [node ledger id outcome]
  [(assoc node :forecast-ledger-id nil) (ledger/resolve! ledger id outcome)])

(defn lazy-attach
  "Attach a fresh prior node to channels map at first observation (same epoch)."
  [channels channel-schema-map]
  (let [cid (:channel-id channel-schema-map)]
    (if (contains? channels cid)
      channels
      (assoc channels cid (make-channel-node channel-schema-map)))))

;; --- action-conditioned transition/outcome belief model ---------------------
;; Flat legacy v1 counts and opt-in factored v2 modalities live in
;; holon.region.belief-action-model; these aliases preserve the public
;; holon.region.belief action-model API.

(def action-model-schema-version am/action-model-schema-version)
(def prepared-cache-key am/prepared-cache-key)
(def prepared-cache-holder am/prepared-cache-holder)
(def with-prepared-cache am/with-prepared-cache)
(def reset-prepared-cache am/reset-prepared-cache)
(def set-active-state-indices am/set-active-state-indices)
(def update-action-model am/update-action-model)
(def make-action-model am/make-action-model)
(def factored-action-model? am/factored-action-model?)
(def validate-action-model am/validate-action-model)
(def forget-action-model am/forget-action-model)
(def shock-discount-action-model am/shock-discount-action-model)
(def compatible-action-models? am/compatible?)
(def combine-action-models am/combine-action-models)
(def transition-probs am/transition-probs)
(def transition-row am/transition-row)
(def transition-table am/transition-table)
(def transition-alphas am/transition-alphas)
(def row-probs am/row-probs)
(def sparse-counts am/sparse-counts)
(def transition-row-alphas am/transition-row-alphas)
(def outcome-probs am/outcome-probs)
(def outcome-table am/outcome-table)
(def modality-outcome-probs am/modality-outcome-probs)
(def action-outcome-likelihood am/action-outcome-likelihood)
(def action-transition-matrix am/action-transition-matrix)
(def factored-outcome-likelihood am/factored-outcome-likelihood)
(def outcome-row-alphas am/outcome-row-alphas)
(def modality-row-alphas am/modality-row-alphas)

(defn action-model-update
  "Observe one action-conditioned transition and outcome (legacy flat index or
  factored modality outcome map)."
  [model action state next-state outcome]
  (am/update-action-model model {:action action :state state
                                 :next-state next-state :outcome outcome}))

(defn shock-discount-action-model-row
  "Shock-discount only the visited (action, state) transition/outcome rows."
  [model factor action state]
  (am/discount-model-row model {:factor factor :action action
                                :state state}))
