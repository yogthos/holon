(ns holon.growth
  "Scale-preserving upcycling/splitting helpers.

  SpikingBrain upcycling clones a dense expert into S shared experts plus N
  routed experts and rescales cloned outputs by
  alpha = (S + k/N)^(-1/3), where top-k routing is used. This namespace keeps
  the pure, deterministic parts of that rule for Holon growth points: no
  random-noise symmetry breaking is done by default.

  `split-unit` splits one linear unit into k+1 clones with identical incoming
  weights and rescaled outgoing weights so the sum of clone contributions is
  exactly the original contribution. `upcycle-expert` deep-clones a parameter
  map into S shared and N routed copies, attaches :output-scale alpha, and
  gives each active clone mixture weight 1/((S+k)*alpha) so a mixture of S+k
  active clones reproduces the pre-split output exactly.

  Wiring: scope/runtime force-grow! (through unified :growth-mode
  :scale-preserving) splits a discovered centroid by cloning the one that knows
  the pattern, and reports split-scale with it; default :fresh growth is
  unchanged. Readout, habitual Q head and GLA experts use the same pure helper
  semantics in tests; wiring those model copies to a runtime growth trigger is
  left to the consumer because those structures have no existing growth event.
  Limitation: this preserves initialization output only; after routing/cloning
  starts differentiating experts, capacity and gradients change as intended."
  (:require [holon.arrays :as arrays]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def ^:private double-array-class (Class/forName "[D"))

(defn split-scale
  "SpikingBrain upcycling scale alpha = (S + k/N)^(-1/3) for S shared
  experts, N routed experts and top-k routing. S must be finite and >= 0;
  k and N must be positive integers with k <= N."
  [scale-base k n]
  (when-not (and (canon/finite-number? scale-base)
                 (>= (double scale-base) 0.0)
                 (integer? k) (integer? n)
                 (pos? (long k)) (pos? (long n)) (<= (long k) (long n)))
    (throw (ex-info "split-scale requires finite S>=0 and integer 1<=k<=N"
                    {:S scale-base :k k :N n})))
  (Math/pow (+ (double scale-base) (/ (double k) (double n))) (/ -1.0 3.0)))

(defn- finite-array? [^doubles a]
  (let [n (alength a)]
    (every? (fn [i] (canon/finite-number? (aget a (long i)))) (range n))))

(defn- finite-tree? [x]
  (cond
    (number? x) (canon/finite-number? x)
    (instance? double-array-class x) (finite-array? x)
    (map? x) (every? (fn [[_ v]] (finite-tree? v)) x)
    (sequential? x) (every? finite-tree? x)
    (nil? x) true
    :else false))

(defn- validate-upcycle! [params S N k]
  (when-not (and (integer? S) (<= 0 (long S))
                 (integer? N) (pos? (long N))
                 (integer? k) (<= 1 (long k) (long N)))
    (throw (ex-info "upcycle-expert requires integer S>=0 and 1<=k<=N"
                    {:S S :N N :k k})))
  (when-not (and (map? params) (seq params) (finite-tree? params))
    (throw (ex-info "upcycle-expert requires a non-empty finite param map"
                    {:params-type (some-> params type)}))))

(defn upcycle-expert
  "Clone an expert parameter map into S shared and N routed clones, with
  outputs rescaled by split-scale. Returns
  {:growth-mode :scale-preserving :alpha alpha :output-scale alpha
   :mixture-weight 1/((S+k)*alpha) :S S :N N :k k :active-count (+ S k)
   :total-experts (+ S N) :shared [clones...] :routed [clones...]}.
  Params are deep-cloned per clone; no random noise is used."
  [req]
  (let [{:keys [params S N k] :or {S 1 N 8 k 1}} req]
    (validate-upcycle! params S N k)
    (let [alpha (split-scale S k N)
          s (long S) n (long N) kk (long k)
          shared (vec (for [_ (range s)] (arrays/clone-value params)))
          routed (vec (for [_ (range n)] (arrays/clone-value params)))
          mix (/ 1.0 (* (double (+ s kk)) alpha))]
      {:growth-mode :scale-preserving
       :alpha alpha
       :output-scale alpha
       :mixture-weight mix
       :S s :N n :k kk
       :active-count (+ s kk)
       :total-experts (+ s n)
       :shared shared
       :routed routed})))

(defn- finite-vec [x field]
  (let [v (cond
            (instance? double-array-class x) (vec x)
            (sequential? x) x
            :else nil)]
    (when-not (and (seq v) (every? canon/finite-number? v))
      (throw (ex-info (str "split-unit :" (name field)
                           " must be a non-empty finite sequence")
                      {:field field})))
    (mapv double v)))

(defn split-unit
  "Split one linear unit into k+1 (new-units k) cloned units preserving its
  exact output contribution. Request keys: :in-weights (incoming row),
  :out-weights (outgoing column), :n-units N, :new-units k, optional
  :scale-base S (default 0.0), :output-scale (default 1.0). Each clone keeps
  the identical incoming weights, gets output scale alpha=split-scale(S,k,N),
  and outgoing weights original*output-scale/((k+1)*alpha), so the sum of
  clone outputs equals the original unit output."
  [{:keys [in-weights out-weights n-units new-units scale-base output-scale]
    :or {scale-base 0.0 output-scale 1.0}}]
  (let [os (double output-scale)]
    (when-not (and (canon/finite-number? output-scale) (>= os 0.0))
      (throw (ex-info "split-unit :output-scale must be finite and non-negative"
                      {:output-scale output-scale})))
    (let [ins (finite-vec in-weights :in-weights)
          outs (finite-vec out-weights :out-weights)
          alpha (split-scale scale-base new-units n-units)
          m (inc (long new-units))
          factor (/ os (* (double m) alpha))]
      {:alpha alpha
       :copies m
       :in-weights (mapv (fn [_] (mapv double ins)) (range m))
       :out-weights (mapv (fn [_] (mapv #(* factor (double %)) outs)) (range m))
       :scales (vec (repeat m alpha))})))
