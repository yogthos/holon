(ns holon.agent.inference-perception
  "Perception-side wiring between sparse emission likelihoods, hierarchical
  action-model transition priors and the exact tree-BP kernel. Level 0 builds
  log psi0(s) = ell0(s) + log(sum_s' P(s|s',a_prev) q0_prev(s')) with optional
  discrete channel potentials; Level 1+ temporal priors use Gamma-Poisson
  sojourn hazards mixed with symmetric-Dirichlet exit distributions; coupling
  counts can be seeded from an existing metastable partition. Pure,
  deterministic and EDN-safe."
  (:require [holon.agent.emission :as em]
            [holon.agent.inference-model :as im]
            [holon.agent.semimarkov :as sm]
            [holon.agent.semimarkov-validation :as sval]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(defn- validate-floor [floor]
  (let [f (if (nil? floor) 1.0e-12 (double floor))]
    (when-not (and (im/finite-number? (or floor 1.0e-12)) (pos? f) (<= f 1.0))
      (im/fail! "probability floor must be in (0,1]" {:floor floor}))
    f))

(defn- state-seq [states]
  (when-not (and (sequential? states) (seq states))
    (im/fail! "states must be a non-empty sequence" {:states states}))
  (let [v (vec states)]
    (when-not (= (count v) (count (distinct v)))
      (im/fail! "states must be distinct" {:states states}))
    v))

(defn- validate-prev-entry [v]
  (when-not (and (im/finite-number? v) (>= (double v) 0.0))
    (im/fail! "prev-q entries must be finite non-negative" {:value v}))
  (double v))

(defn- prev-q-vector [states prev-q]
  (let [n (count states)
        raw (cond
              (map? prev-q) (mapv #(get prev-q % 0.0) states)
              (sequential? prev-q)
              (do (when-not (= n (count prev-q))
                    (im/fail! "prev-q length mismatch"
                              {:expected n :got (count prev-q)}))
                  (vec prev-q))
              :else (im/fail! "prev-q must be a map or vector"
                              {:prev-q prev-q}))
        vals (mapv validate-prev-entry raw)
        total (reduce + 0.0 vals)]
    (when-not (pos? total)
      (im/fail! "prev-q must have positive mass" {:prev-q prev-q}))
    (mapv #(/ (double %) total) vals)))

(defn- effective-channels [state opts]
  (merge (or (:channels opts) {})
         (get (or (:channels-by-state opts) {}) state {})))

(defn- channel-term [state opts]
  (let [channels (effective-channels state opts)]
    (if (empty? channels)
      0.0
      (let [observations (or (:observations opts) {})
            weights (or (:weights opts) {})
            used (select-keys observations (keys channels))]
        (em/channel-potential channels used
                              (select-keys weights (keys used)))))))

(defn- transition-log-prior [{:keys [action-model action states prev-q floor]}]
  (if-not action-model
    (vec (repeat (count states) 0.0))
    (let [n (count states)]
      (when-not (= n (long (:states action-model)))
        (im/fail! "states must match action-model state count"
                  {:states n :model-states (:states action-model)}))
      (when (nil? action)
        (im/fail! "action is required with an action-model" {}))
      (let [prev (prev-q-vector states prev-q)
            rows (mapv #(belief/transition-probs action-model action %)
                       (range n))
            pred (reduce (fn [acc [q row]]
                           (mapv (fn [a b]
                                   (+ (double a) (* (double q) (double b))))
                                 acc row))
                         (vec (repeat n 0.0))
                         (map vector prev rows))]
        (mapv #(Math/log (Math/max (double floor) (double %))) pred)))))

(defn- emission-key [opts state idx]
  (let [ek (:emission-keys opts)]
    (cond
      (map? ek) (get ek state state)
      (sequential? ek) (nth ek idx state)
      :else state)))

(defn- weighted-block-log-likelihood
  [emission state blocks bits observation-precision precisions]
  (reduce-kv
   (fn [acc block-id ll]
     (let [weight (double (get precisions block-id observation-precision))]
       (+ acc (* weight (double ll)))))
   0.0
   (em/block-log-likelihoods
    emission state blocks bits)))

(defn- emission-base [opts state ekey]
  (let [emission (:emission opts)
        bits (:bits opts)
        blocks (:blocks opts)
        precision (em/sdr-precision emission bits)
        observation-precision
        (double (or (:observation-precision opts) 1.0))
        _ (when-not (and (im/finite-number? observation-precision)
                         (<= 0.0 observation-precision 1.0))
            (im/fail! "observation precision must be in [0,1]"
                      {:observation-precision observation-precision}))
        ll (if (seq blocks)
             (weighted-block-log-likelihood
              emission ekey blocks bits observation-precision
              (:observation-precisions opts))
             (* observation-precision
                (em/log-likelihood emission ekey bits)))]
    (+ (* precision ll) (channel-term state opts))))

(defn level0-log-psi
  "Compute Level-0 unary log potentials over `:states` from sparse emissions
  (:emission :bits), optional shared/state-specific channel potentials
  (:channels/:channels-by-state :observations :weights) and action-model
  transition prior (:action-model :action :prev-q). Uses
  log psi0(s) = pi_sdr*ell(s) + channel(s) + log(sum_s' P(s|s',a) q0_prev(s'))."
  [opts]
  (when-not (map? opts)
    (im/fail! "level0-log-psi expects an options map" {:opts opts}))
  (when-not (map? (:emission opts))
    (im/fail! "level0-log-psi requires an :emission model" {:opts opts}))
  (let [states (state-seq (:states opts))
        floor (validate-floor (:floor opts))
        base (mapv (fn [i state]
                     (emission-base opts state (emission-key opts state i)))
                   (range) states)
        prior (transition-log-prior {:action-model (:action-model opts)
                                     :action (:action opts)
                                     :states states
                                     :prev-q (:prev-q opts)
                                     :floor floor})]
    (mapv + base prior)))

(defn sojourn-hazard
  "Gamma-Poisson sojourn exit hazard h = rate/(shape+rate), the plug-in
  geometric hazard matching predictive duration mean 1 + shape/rate = 1/h."
  [node]
  (when-not (map? node)
    (im/fail! "sojourn-hazard expects a duration node map" {:node node}))
  (let [shape (double (:shape node 0.0))
        rate (double (:rate node 0.0))]
    (when-not (and (im/finite-number? shape) (pos? shape)
                   (im/finite-number? rate) (pos? rate))
      (im/fail! "duration node requires positive finite :shape/:rate"
                {:node node}))
    (/ rate (+ shape rate))))

(defn- stay-duration-node [model state]
  (let [oid (sm/stay-option-id state)]
    (if (contains? (:options model) oid)
      (sm/duration-node model state oid)
      (:duration-prior model))))

(defn- reach-transition-counts [model state]
  (reduce (fn [m [oid opt]]
            (if (and (= state (:source opt)) (= :reach (:kind opt)))
              (merge-with + m (get-in model [:transition-counts [state oid]] {}))
              m))
          {} (:options model)))

(defn- exit-targets [model state states]
  (let [option-targets (for [[_ opt] (:options model)
                             :when (and (= state (:source opt))
                                        (= :reach (:kind opt)))]
                         (:target opt))
        tagged (set (concat option-targets
                            (keys (reach-transition-counts model state))))]
    (vec (filter #(and (not= % state) (contains? tagged %)) states))))

(defn- hazard-row [model state states hazard]
  (let [targets (exit-targets model state states)]
    (if (empty? targets)
      (assoc (into {} (for [s states] [s 0.0])) state 1.0)
      (let [counts (reach-transition-counts model state)
            exit (canon/dirichlet-map counts (double (:prior model)) targets)
            zeros (into {} (for [s states] [s 0.0]))
            row (into zeros (for [t targets]
                              [t (* (double hazard)
                                    (double (get exit t 0.0)))]))]
        (assoc row state (- 1.0 (double hazard)))))))

(defn- validate-sm-states [model states]
  (sm/validate-model model)
  (doseq [s states]
    (when-not (sval/state-known? model s)
      (im/fail! "unknown semimarkov state" {:state s})))
  states)

(defn- option-duration-node [model state oid]
  (if (and (some? oid) (contains? (:options model) oid))
    (sm/duration-node model state oid)
    (stay-duration-node model state)))

(defn- option-targets [model state states oid]
  (let [opt (get-in model [:options oid])
        counts (get-in model [:transition-counts [state oid]] {})
        tgt (:target opt)
        targets (filter #(contains? counts %) states)
        base (if (and (= :reach (:kind opt)) (some #(= tgt %) states))
               [tgt] [])]
    (vec (distinct (concat base targets)))))

(defn- option-hazard-row [model state states oid]
  (let [hazard (sojourn-hazard (option-duration-node model state oid))
        targets (option-targets model state states oid)]
    (if (empty? targets)
      (assoc (into {} (for [s states] [s 0.0])) state 1.0)
      (let [counts (get-in model [:transition-counts [state oid]] {})
            exit (canon/dirichlet-map counts (double (:prior model)) targets)
            zeros (into {} (for [s states] [s 0.0]))
            row (into zeros (for [t targets]
                              [t (* (double hazard)
                                    (double (get exit t 0.0)))]))]
        (assoc row state (- 1.0 (double hazard)))))))

(defn- active-options-map [model active-option]
  (cond
    (and (map? active-option) (contains? active-option :active-option))
    (active-options-map model (:active-option active-option))
    (map? active-option) active-option
    (some? active-option)
    (when-let [opt (get-in model [:options active-option])]
      {(:source opt) active-option})
    :else {}))

(defn semimarkov-hazard-matrix
  "Return {:hazards {state h} :phi {state {target prob}}} over `states`.
  When `active-option` (option id, map state->option, or {:active-option}
  map) is supplied, its source state uses that option's duration node and
  transition kernel; other states keep the stay-hazard fallback."
  ([model states] (semimarkov-hazard-matrix model states nil))
  ([model states active-option]
   (let [states (validate-sm-states model (state-seq states))
         active (active-options-map model active-option)
         hazards (into {}
                       (for [s states]
                         [s (sojourn-hazard
                             (option-duration-node model s (get active s)))]))
         phi (into {}
                   (for [s states]
                     (if-let [oid (get active s)]
                       [s (option-hazard-row model s states oid)]
                       [s (hazard-row model s states (get hazards s))])))]
     {:hazards hazards :phi phi})))

(defn semimarkov-log-prior
  "Log temporal prior over `:states` from the semi-Markov hazard/sojourn
  Markov matrix: log max(floor, sum_p q_prev(p)*phi(p->s))."
  [{:keys [semimarkov states prev-q floor active-option]}]
  (let [states (state-seq states)
        floor (validate-floor floor)
        {:keys [phi]} (semimarkov-hazard-matrix semimarkov states active-option)
        prev (prev-q-vector states prev-q)
        pred (reduce (fn [acc [q row]]
                       (mapv (fn [a target]
                               (+ (double a)
                                  (* (double q)
                                     (double (get row target 0.0)))))
                             acc states))
                     (vec (repeat (count states) 0.0))
                     (map vector prev (mapv #(get phi %) states)))]
    (mapv #(Math/log (Math/max floor (double %))) pred)))

(defn- coupling-row-total [micro row]
  (if (nil? row)
    1.0
    (if (not (map? row))
      (im/fail! "coupling source counts row must be a map"
                {:micro micro :row row})
      (let [_ (doseq [v (vals row)]
                (when-not (and (im/finite-number? v) (>= (double v) 0.0))
                  (im/fail! "coupling counts must be finite non-negative"
                            {:micro micro :value v})))
            total (reduce + 0.0 (map double (vals row)))]
        (if (pos? total) total 1.0)))))

(defn- coupling-out-total [counts micro]
  (if (nil? counts) 1.0 (coupling-row-total micro (get counts micro))))

(defn seed-coupling-counts
  "Build a sparse coupling-count map N(p,c) keyed [parent-index child-index]
  from a metastable partition (:micro->basin), ordered micros and basins. Each
  micro's outgoing count total from `counts` (or 1.0 when absent) initializes
  its assigned basin row; micros outside the partition/basin list are ignored."
  ([partition micros basins]
   (seed-coupling-counts partition micros basins nil))
  ([partition micros basins counts]
   (when-not (and (map? partition) (map? (:micro->basin partition)))
     (im/fail! "partition requires :micro->basin map" {:partition partition}))
   (let [micro->basin (:micro->basin partition)
         micros (state-seq micros)
         basins (state-seq basins)
         basin-index (into {} (map-indexed (fn [i b] [b i]) basins))]
     (reduce (fn [acc [ci micro]]
               (let [basin (get micro->basin micro)]
                 (if-let [pi (get basin-index basin)]
                   (assoc acc [pi ci] (coupling-out-total counts micro))
                   acc)))
             {} (map-indexed vector micros)))))
