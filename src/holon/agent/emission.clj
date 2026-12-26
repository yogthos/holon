(ns holon.agent.emission
  "Sparse factorized Bernoulli emissions over SDR bit sets, indexed by grounded
  state. Pure, deterministic, EDN-safe, opt-in. Per state s, n_s is the
  effective visit count and sparse c_{s,j} positive bit counts (pruned); the
  posterior predictive rate is p_{s,j}=(alpha0+c_{s,j})/(alpha0+beta0+n_s),
  background p_bg=alpha0/(alpha0+beta0+n_s), and cached Z_s is the sum of
  log(1-p_{s,j}) over the full bit width. Log-likelihood over active bits x is
  Z_s + sum_{j in x} log(p_{s,j}/(1-p_{s,j})) in O(|x|). Optional discrete
  channel log predictive probabilities add weighted local potentials; count
  channels (K=1) contribute log(1)=0. A virtual novelty state stays at prior
  rate p0=alpha0/(alpha0+beta0)."
  (:refer-clojure :exclude [update])
  (:require [holon.agent.inference-model :as im]))

(set! *unchecked-math* true)

(def schema-version 1)

(def defaults
  {:width 64
   :alpha0 1.0
   :beta0 9.0
   :forget 0.99
   :count-prune 1.0e-12
   :support-threshold 1.0e-9
   :pi-emit 1.0
   :kbar nil
   :prob-floor 1.0e-12
   :max-effective-count 50.0})

(def ^:private snapshot-keys
  [:width :alpha0 :beta0 :forget :count-prune :support-threshold
   :pi-emit :kbar :prob-floor :max-effective-count :states :observations])

(def ^:private predictive-fn
  (delay (requiring-resolve 'holon.region.belief/predictive-probs)))

(defn- opt [opts k]
  (get opts k (get defaults k)))

(defn- opt-kbar [raw]
  (when-not (or (nil? raw) (and (im/finite-number? raw) (pos? (double raw))))
    (im/fail! "emission :kbar must be nil or positive finite" {:kbar raw}))
  (when (some? raw) (double raw)))

(defn- base-config [opts]
  (let [width (opt opts :width)]
    (when-not (im/positive-int? width)
      (im/fail! "emission :width must be a positive integer" {:width width}))
    {:schema-version schema-version
     :width (long width)
     :alpha0 (im/validate-hyper-number "alpha0" (opt opts :alpha0) pos?)
     :beta0 (im/validate-hyper-number "beta0" (opt opts :beta0) pos?)
     :forget (im/validate-hyper-number "forget" (opt opts :forget)
                                       #(and (>= % 0.0) (<= % 1.0)))
     :count-prune (im/validate-hyper-number "count-prune"
                                            (opt opts :count-prune) #(>= % 0.0))
     :support-threshold (im/validate-hyper-number
                         "support-threshold" (opt opts :support-threshold)
                         #(>= % 0.0))
     :pi-emit (im/validate-hyper-number "pi-emit" (opt opts :pi-emit) pos?)
     :kbar (opt-kbar (opt opts :kbar))
     :prob-floor (im/validate-hyper-number "prob-floor" (opt opts :prob-floor)
                                           pos?)
     :max-effective-count
     (im/validate-hyper-number "max-effective-count"
                               (opt opts :max-effective-count) pos?)}))

(defn prior-rate
  "Virtual novelty prior rate p0=alpha0/(alpha0+beta0)."
  [model]
  (/ (double (:alpha0 model))
     (+ (double (:alpha0 model)) (double (:beta0 model)))))

(defn background-rate
  "Background predictive rate p_bg=alpha0/(alpha0+beta0+n)."
  [model n]
  (/ (double (:alpha0 model))
     (+ (double (:alpha0 model)) (double (:beta0 model)) (double n))))

(defn bit-rate
  "Per-bit posterior predictive rate p_{s,j} for state node and bit j."
  [model node j]
  (let [n (double (:n node))]
    (/ (+ (double (:alpha0 model))
          (double (get (:counts node) (long j) 0.0)))
       (+ (double (:alpha0 model)) (double (:beta0 model)) n))))

(defn baseline-Z
  "Cached baseline log P(empty bits) = sum_j log(1-p_{s,j}) over width."
  [model n counts]
  (let [pb (background-rate model n)
        denom (+ (double (:alpha0 model)) (double (:beta0 model)) (double n))
        unseen (- (long (:width model)) (count counts))
        base (* (double unseen) (Math/log (- 1.0 (double pb))))]
    (reduce-kv (fn [acc _ c]
                 (let [p (/ (+ (double (:alpha0 model)) (double c)) denom)]
                   (+ acc (Math/log (- 1.0 (double p))))))
               base counts)))

(defn- zero-node [model]
  {:n 0.0 :counts {}
   :Z (* (double (:width model)) (Math/log (- 1.0 (prior-rate model))))})

(defn state-node
  "Emission node for state id, or zero-count prior node when unseen."
  [model state]
  (get-in model [:states state] (zero-node model)))

(defn- active-bits [model bits]
  (let [bs (vec (distinct bits))]
    (doseq [b bs]
      (when-not (and (integer? b) (<= 0 (long b)) (< (long b) (long (:width model))))
        (im/fail! "emission bit out of range" {:bit b :width (:width model)})))
    (mapv long bs)))

(defn- node-log-likelihood [model node bits]
  (let [n (double (:n node))
        pbg (background-rate model n)
        bg-ratio (Math/log (/ pbg (- 1.0 pbg)))
        counts (:counts node)]
    (+ (double (:Z node))
       (reduce + 0.0
               (map (fn [j]
                      (if (contains? counts j)
                        (let [p (bit-rate model node j)]
                          (Math/log (/ p (- 1.0 p))))
                        bg-ratio))
                    bits)))))

(defn log-likelihood
  "O(|bits|) log P_sdr(bits | state)."
  [model state bits]
  (node-log-likelihood model (state-node model state) (active-bits model bits)))

(defn log-likelihoods
  "Map state-id -> log-likelihood for all requested states."
  [model states bits]
  (let [bs (active-bits model bits)]
    (into {} (map (fn [s] [s (node-log-likelihood model (state-node model s) bs)])
                  states))))

(defn- first-at-least
  "Index of the first of the sorted `bits` that is not below `at`."
  ^long [^longs bits ^long at]
  (loop [lo 0 hi (alength bits)]
    (if (< lo hi)
      (let [mid (quot (+ lo hi) 2)]
        (if (< (aget bits mid) at) (recur (inc mid) hi) (recur lo mid)))
      lo)))

(defn- block-log-likelihood
  "`candidates` are all bits that are on or that the state has seen, sorted."
  [model node pbg block ^longs candidates observed]
  (let [counts (:counts node)
        from (long (:offset block 0))
        until (+ from (long (:width block 0)))
        n (alength candidates)
        off (- 1.0 (double pbg))]
    (loop [i (first-at-least candidates from)
           ll (* (long (:width block 0)) (Math/log off))]
      (if (or (>= i n) (>= (aget candidates i) until))
        ll
        (let [j (aget candidates i)
              p (double (bit-rate model node j))]
          (recur (inc i)
                 (+ (double ll)
                    (Math/log (/ (if (contains? observed j) p (- 1.0 p)) off)))))))))

(defn block-log-likelihoods
  "Exact per-block Bernoulli log likelihood over observed and sparse touched
  bits. Computation is O(active + touched) for all blocks together, so ask for
  them in one call."
  [model state blocks bits]
  (let [node (state-node model state)
        pbg (background-rate model (:n node))
        observed (set (active-bits model bits))
        candidates (long-array (sort (into observed (keys (:counts node)))))]
    (into {}
          (for [block blocks]
            [(:id block)
             (block-log-likelihood model node pbg block candidates observed)]))))

(defn novelty-log-likelihood
  "Virtual novelty-state log-likelihood at prior rate p0."
  [model bits]
  (node-log-likelihood model (zero-node model) (active-bits model bits)))

(defn sdr-precision
  "Redundancy-scaled SDR local precision pi_sdr=Pi_emit/max(1,kbar); kbar is
  :kbar when configured else distinct active bit count."
  [model bits]
  (let [k (or (:kbar model) (count (active-bits model bits)))]
    (/ (double (:pi-emit model)) (double (max 1.0 (double k))))))

(defn precision-gain
  "Bounded gain for a normalized prediction-error/surprise signal."
  [surprise]
  (let [s (max 0.0 (min 1.0 (double surprise)))]
    (+ 1.0 (- 1.0 (Math/exp (- s))))))

(defn channel-log-prob
  "Log posterior predictive probability for a discrete belief channel node
  (binary/categorical/binned; count K=1 returns log1=0) at outcome index."
  [node outcome]
  (let [probs ((deref predictive-fn) node)
        o (when (integer? outcome) (long outcome))]
    (when-not (and o (<= 0 o) (< o (count probs)))
      (im/fail! "channel outcome outside predictive support"
                {:outcome outcome :support (count probs)}))
    (Math/log (Math/max (double (:prob-floor defaults))
                        (double (nth probs o))))))

(defn channel-potential
  "Sum weighted discrete channel log predictive probabilities."
  [channels observations weights]
  (reduce + 0.0
          (for [[cid outcome] observations
                :let [node (get channels cid)
                      w (double (get weights cid 1.0))]]
            (do
              (when-not node
                (im/fail! "missing channel node for observation" {:channel cid}))
              (* w (channel-log-prob node outcome))))))

(defn local-potential
  "Weighted SDR likelihood plus optional weighted channel log potentials."
  [model state bits {:keys [channels observations weights]}]
  (let [sdr (* (sdr-precision model bits) (log-likelihood model state bits))
        ch (channel-potential (or channels {}) (or observations {})
                              (or weights {}))]
    (+ sdr ch)))

(defn- normalize-counts-map [width raw]
  (when-not (map? raw)
    (im/fail! "emission counts must be a map" {:counts raw}))
  (reduce (fn [m [j c]]
            (when-not (and (integer? j) (<= 0 (long j)) (< (long j) (long width))
                           (im/finite-number? c) (>= (double c) 0.0))
              (im/fail! "invalid emission bit count" {:bit j :count c}))
            (if (pos? (double c)) (assoc m (long j) (double c)) m))
          {} raw))

(defn- normalize-state-node [model node]
  (when-not (map? node)
    (im/fail! "emission state node must be a map" {:node node}))
  (let [n (:n node 0.0)]
    (when-not (and (im/finite-number? n) (>= (double n) 0.0))
      (im/fail! "emission state visit count invalid" {:n n}))
    (let [counts (normalize-counts-map (:width model) (:counts node {}))
          n (double n)]
      (when (some #(> (double %) (+ n 1.0e-9)) (vals counts))
        (im/fail! "emission bit count exceeds visit count" {:n n :counts counts}))
      {:n n :counts counts :Z (baseline-Z model n counts)})))

(defn make-model
  "Create sparse emission model with :width, :alpha0/:beta0, :forget,
  :count-prune, :support-threshold, :pi-emit, optional :kbar, :prob-floor,
  optional :states {state-id {:n .. :counts {bit ..}}} and :observations."
  [opts]
  (when-not (map? opts)
    (im/fail! "emission make-model expects a map" {:opts opts}))
  (let [base (base-config opts)
        states0 (or (:states opts) {})]
    (when-not (map? states0)
      (im/fail! "emission :states must be a map" {:states states0}))
    (let [states (reduce (fn [m [sid node]]
                           (assoc m sid (normalize-state-node base node)))
                         {} states0)
          obs (:observations opts 0)]
      (when-not (and (integer? obs) (>= (long obs) 0))
        (im/fail! "emission :observations must be non-negative integer"
                  {:observations obs}))
      (assoc base :states states :observations (long obs)))))

(defn- validate-responsibilities [responsibilities]
  (when-not (map? responsibilities)
    (im/fail! "emission responsibilities must be a map"
              {:responsibilities responsibilities}))
  (doseq [[state q] responsibilities]
    (when-not (and (im/finite-number? q) (<= 0.0 (double q) 1.0))
      (im/fail! "emission responsibility must be in [0,1]"
                {:state state :responsibility q})))
  (vec (sort-by (comp pr-str first) responsibilities)))

(defn- update-options [model opts]
  (let [opts (or opts {})
        raw-forget (or (:forget opts) (:rho opts) (:forget model))
        raw-support (or (:support-threshold opts)
                        (:support-threshold model))
        raw-prune (or (:count-prune opts) (:count-prune model))
        raw-cap (or (:max-effective-count opts) (:max-effective-count model))]
    {:forget (im/validate-hyper-number "forget" raw-forget
                                       #(and (>= % 0.0) (<= % 1.0)))
     :support-threshold (im/validate-hyper-number
                         "support-threshold" raw-support #(>= % 0.0))
     :count-prune (im/validate-hyper-number "count-prune" raw-prune
                                            #(>= % 0.0))
     :max-effective-count (im/validate-hyper-number
                           "max-effective-count" raw-cap pos?)}))

(defn- updated-counts [node bits q kept]
  (reduce (fn [m j]
            (update-in m [j] (fnil + 0.0) (double q)))
          (update-vals (:counts node) #(* (double kept) (double %)))
          bits))

(defn- prune-count-map [counts prune]
  (reduce-kv (fn [m j c]
               (if (> (double c) (double prune))
                 (assoc m j c)
                 m))
             {} counts))

(defn- updated-node [{:keys [model node bits q opts]}]
  (let [cap (double (:max-effective-count opts))
        kept (- 1.0 (* (double q) (- 1.0 (double (:forget opts)))))
        n0 (+ (* kept (double (:n node))) (double q))
        counts0 (updated-counts node bits q kept)
        scale (if (> n0 cap) (/ cap n0) 1.0)
        n (if (> n0 cap) cap n0)
        counts (prune-count-map
                (if (= 1.0 scale)
                  counts0
                  (reduce-kv (fn [m j c]
                               (assoc m j (* scale (double c))))
                             {} counts0))
                (:count-prune opts))]
    {:n n :counts counts :Z (baseline-Z model n counts)}))

(defn- update-one-state
  [{:keys [model states state q bits opts]}]
  (if (<= (double q) (double (:support-threshold opts)))
    states
    (let [node (get states state (zero-node model))
          node' (updated-node {:model model :node node :bits bits
                               :q q :opts opts})]
      (assoc states state node'))))

(defn- apply-responsibilities [model bits responsibilities opts]
  (reduce (fn [states [state q]]
            (update-one-state {:model model :states states :state state
                               :q (double q) :bits bits :opts opts}))
          (:states model) responsibilities))

(defn update
  "Update sparse emission counts from post-update responsibilities q(s):
  supported states (q > support-threshold) keep the part r = 1-q*(1-forget) of
  what they counted before, n <- r*n+q and c_j <- r*c_j+q*1[j in bits]. A full
  visit discounts by :forget. The trace of belief that every state has at every
  tick is next to no visit, so what was learned elsewhere is kept. When n
  exceeds :max-effective-count, scale only that state's n and counts back to the
  cap, prune tiny counts, and refresh Z_s. Unsupported states are untouched.
  opts may override :forget (also as :rho), :support-threshold, :count-prune and
  :max-effective-count. Returns the next pure emission model."
  ([model bits responsibilities]
   (update model bits responsibilities nil))
  ([model bits responsibilities opts]
   (let [bs (active-bits model bits)
         reps (validate-responsibilities responsibilities)
         opts (update-options model opts)
         states (apply-responsibilities model bs reps opts)]
     (if (= states (:states model))
       model
       (assoc model
              :states states
              :observations (inc (long (:observations model 0))))))))

(defn snapshot
  "EDN-safe deterministic snapshot of emission state."
  [model]
  {:format-version 1
   :schema-version schema-version
   :emission (select-keys model snapshot-keys)})

(defn- check-snapshot [snap]
  (if (map? snap)
    (if (and (= 1 (:format-version snap))
             (= schema-version (:schema-version snap)))
      snap
      (im/fail! "unsupported emission snapshot" {:snapshot snap}))
    (im/fail! "emission snapshot must be a map" {:snapshot snap})))

(defn restore
  "Validate and restore an EDN emission snapshot."
  [snap]
  (let [snap (check-snapshot snap)
        emission (:emission snap)]
    (if (map? emission)
      (make-model emission)
      (im/fail! "emission snapshot missing model" {:snapshot snap}))))


(defn merge-states
  "Fold retired emission evidence into survivor and remove the retired node."
  [model survivor retired]
  (let [a (get-in model [:states survivor])
        b (get-in model [:states retired])]
    (cond
      (= (long survivor) (long retired)) model
      (and a b)
      (let [n (+ (double (:n a)) (double (:n b)))
            counts (merge-with + (:counts a) (:counts b))]
        (assoc model :states
               (-> (:states model)
                   (dissoc retired)
                   (assoc survivor
                          {:n n :counts counts :Z (baseline-Z model n counts)}))))
      b
      (assoc model :states
             (-> (:states model) (dissoc retired) (assoc survivor b)))
      a
      (assoc model :states (dissoc (:states model) retired))
      :else model)))
