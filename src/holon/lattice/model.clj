(ns holon.lattice.model
  "A lattice of interacting dynamic-GLM nodes, learned online by EM with
  forgetting under Gamma priors, a generic design for arbitrary channels and
  scopes.

  Every node has C channels and predicts its next-bin counts from

      own(c) = mu(c) + sum over sources j, scales s, source channels c'
                         alpha(c, j, s, c') * h_j(s, c')

  where h_j are the source's fast and slow exponential histories. Sources
  are declared as :self, :parent (top-down context) or :neighbor (lateral
  interaction); each kind has its own prior share, so a link is bought with
  evidence. Default prior shares use a sparse hierarchical prior (:mu 0.8, :self-same 0.6, :parent-same 0.05, :neighbor-same 0.03
  with the matching cross shares) and :prior-weight 0.5; all are config
  overridable. Learning is online EM: observed counts are split among the
  baseline and sources in proportion to their contributions (E step), and
  enough statistics are discounted by :forget before mu and alpha are
  recomputed as posterior means under centred scale-free Gamma priors
  (M step). Defaults are generic posterior-predictive defaults: no L1 excitation penalty
  (:alpha-l1 0.0; set > 0 for opt-in Laplace sparsity), priors normalized
  over every source row (:prior-normalize :total; :kind opts into per-kind
  normalization), and the constant-rate dispersion rule (:disp-update
  :constant-rate, :disp-rate 0.02 on raw units with floor u; :adaptive-rate
  selects an EWMA dispersion with :disp-min/:disp-max clamps), either way of
  the residuals of the rate that was issued. A baseline level-discount keeps
  the baseline a local level. `predict-rates` caps
  excitation at :max-branching times the typical rate (excess moved to the
  baseline).

  `forecast` defaults to :forecast-mode :posterior-nb, a posterior-predictive
  sampler: stable-parameter projection, optional posterior parameter
  draws (:param-uncertainty), raw-unit negative-binomial count draws,
  persistent volume-faded :shock and :level-noise on separate streams,
  coherent bottom-up totals for kinds in :bottom-up, and fixed chunk RNG
  streams. :forecast-mode :per-channel selects a per-bin sampler
  (posterior-mean parameters, zero-inflated Gamma fractional channels and
  the outcome-driven calibration/coverage intervals below; :calib? and
  :coverage? apply only to that mode). :samples? true returns period-total
  draws; :paths? true returns per-bin path draws. Sparse observation
  (:active) updates the requested and observed nodes plus their descendants
  (absent children get zero observations) so child sums stay fresh and
  match dense blending. observe! accepts {:unit u} (default 1.0), the raw
  count unit used by the constant-rate dispersion rule and kappa prior weight;
  restructure and store preserve it.

  Forecasts learn online from realized outcomes, never from forecast samples
  or intervals. The :per-channel forecast's calibration residuals use the
  projected pre-update one-step rate from `predict-rates` (the same issued
  point rate forecast and scoring use; `:calib-pred` on each node records
  it), not the unprojected learning `:lam`. Each node/channel tracks
  quasi-Poisson dispersion (adaptive EWMA of squared pre-update residuals
  over that issued point rate, rate up to :disp-rate 0.2 falling to
  :disp-rate-min 0.005; :disp-min/:disp-max clamp it in adaptive mode), an
  exceedance calibration table of P(y>0) over :calib-edges (shrunk by
  :calib-shrink, discounted by :calib-forget), and a histogram of outcome
  log1p-residuals around the issued point rate (:cov-bins 256 over
  :cov-lo -12 to :cov-hi 4, discount :cov-forget 0.995). Integer-valued
  channels forecast discrete counts: negative binomial when dispersion > 1,
  dispersion-scaled Poisson with stochastic rounding when dispersion <= 1.
  Channels that have observed fractional values forecast zero-inflated Gamma
  with the calibrated exceedance probability and dispersion; the exceedance
  table is updated and applied only for fractional channels.
  For integer channels dispersion <= 1 uses a dispersion-scaled Poisson draw
  with stochastic rounding as an underdispersion approximation, and :p-any
  is the empirical sample exceedance fraction. With :coverage?
  true (default), :lo/:hi are the 10/90 residual quantiles (:cov-qlo 0.1,
  :cov-qhi 0.9, applied once at least :cov-min 10 effective bins are seen);
  :coverage? false restores sample quantiles, and :calib? false disables the
  exceedance table. Calibration uses only observed outcomes and the
  pre-update projected point rate, so calling forecast does not change learning
  and does not feed forecast values back into calibration. The raw P(y>0)
  used to bin fractional exceedance updates is Poisson for dispersion <= 1
  (the zero-inflated Gamma branch is then calibrated by its outcome table).

  Change detection is on by default with a smoothed baseline
  (:level-discount 0.96): each node/channel runs a two-sided CUSUM on
  Anscombe residuals of the projected pre-update prediction, standardized by
  learned dispersion ^ :cusum-disp-power (default 1.0, so noisy overdispersed
  channels keep a controlled false-alarm scale; dispersion <= 1 uses scale
  1). :cusum-k (0.5) slack, :cusum-h (4.5) alarm threshold, :cusum-warmup (10)
  observations before a channel is monitored. An alarm writes the current bin
  to that channel's timestamped regime flag (:regime-flag) and sets
  :regime-strength to 1. For the alarmed channel, :regime-strength temporarily
  moves :forget toward :cusum-forget (0.98, the default :forget, so excitation
  learning is untouched) and :level-discount toward :cusum-level-discount
  (0.3); it decays by :cusum-decay (0.85) per active bin, drops to zero below
  1e-3, and skipped sparse bins decay lazily. regime-flag, regime-strength and
  regime-active? expose the signal, and a strength is told as of the model's
  last bin even if the node was skipped. :cusum-enabled false turns detection
  off, leaving no regime arrays and unchanged learning."
  (:require [augur.math :as m]
            [augur.calibrate :as ac]
            [holon.lattice.calibrate :as hcal]
            [holon.lattice.kernels :as k]
            [holon.lattice.parallel :as parallel]))

(set! *unchecked-math* true)

(def ^:private double-array-class (Class/forName "[D"))
(def ^:private long-array-class (Class/forName "[J"))

(def defaults
  {:channels 6
   :decays [0.5 0.93]
   :forget 0.98
   :level-discount 0.96
   :prior-weight 0.5
   :pooling true
   :share {:mu 0.8
           :self-same 0.6 :self-cross 0.01
           :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.03 :neighbor-cross 0.001}
   :scale-split [0.85 0.15]
   :max-growth 20.0
   :max-branching 0.95
   :blend-forget 0.95
   :alpha-l1 0.0
   :cusum-enabled true
   :cusum-warmup 10
   :cusum-k 0.5
   :cusum-h 4.5
   :cusum-forget 0.98
   :cusum-level-discount 0.3
   :cusum-decay 0.85
   :cusum-disp-power 1.0
   :disp-rate 0.02
   :disp-rate-min 0.005
   :disp-update :constant-rate
   :disp-min 0.05
   :disp-max 100.0
   :calib? true
   :calib-edges [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.65 0.8 0.92 1.0]
   :calib-shrink 1.0
   :calib-forget 0.999
   :coverage? true
   :cov-bins 256
   :cov-lo -12.0
   :cov-hi 4.0
   :cov-forget 0.995
   :cov-qlo 0.1
   :cov-qhi 0.9
   :cov-min 10.0
   :prior-normalize :total
   :forecast-mode :posterior-nb
   :param-uncertainty false
   :bottom-up #{}
   :shock {:sd 0.0 :volume 20.0}
   :level-noise 0.0
   :action-count 0
   :action-forget 0.99
   :action-prior-weight 1.0})

(def default-level-decays
  {0 [0.5 0.93]
   1 [0.7 0.97]
   2 [0.85 0.99]})

(defn decays-for-level
  "Resolve fast/slow history decays for a hierarchy level. Explicit flat
  :decays preserve legacy models; :level-decays overrides the nearest level at
  or below the requested level, and every level >=2 uses the coarse default."
  [config level]
  (let [cfg (or (:config config) config {})
        level (long level)
        configured (:level-decays cfg)
        selected (when (map? configured)
                   (or (get configured level)
                       (some (fn [[l decays]]
                               (when (<= (long l) level) decays))
                             (sort-by (comp - key) configured))))]
    (vec (or selected (:decays cfg)
             (get default-level-decays (min 2 (max 0 level)))))))

(defn- finite? [x]
  (and (number? x) (= x x) (< (Math/abs (double x)) Double/POSITIVE_INFINITY)))

(defn- integral? [x]
  (and (finite? x) (== (double x) (Math/floor (double x)))))

(defn- validate-config [cfg]
  (let [C (:channels cfg)
        decays (:decays cfg)
        shares (:share cfg)
        split (:scale-split cfg)]
    (when-not (and (integral? C) (pos? (long C)))
      (throw (ex-info "lattice :channels must be a positive integer" {:channels C})))
    (when-not (and (sequential? decays) (seq decays))
      (throw (ex-info "lattice :decays must be a non-empty sequence" {:decays decays})))
    (doseq [d decays]
      (when-not (and (finite? d) (<= 0.0 (double d)) (< (double d) 1.0))
        (throw (ex-info "lattice decay must be in [0,1)" {:decay d}))))
    (when-not (and (sequential? split) (= (count split) (count decays)))
      (throw (ex-info "lattice :scale-split must have one entry per decay"
                      {:scale-split split :decays decays})))
    (doseq [w split]
      (when-not (and (finite? w) (>= (double w) 0.0))
        (throw (ex-info "lattice :scale-split entries must be non-negative" {:scale-split split}))))
    (when-not (pos? (reduce + (map double split)))
      (throw (ex-info "lattice :scale-split must have positive total" {:scale-split split})))
    (when-not (and (finite? (:forget cfg)) (< 0.0 (double (:forget cfg)) 1.0))
      (throw (ex-info "lattice :forget must be in (0,1)" {:forget (:forget cfg)})))
    (when-not (and (finite? (:level-discount cfg))
                   (< 0.0 (double (:level-discount cfg)) 1.0000000001))
      (throw (ex-info "lattice :level-discount must be in (0,1]" {:level-discount (:level-discount cfg)})))
    (when-not (and (finite? (:prior-weight cfg)) (pos? (double (:prior-weight cfg))))
      (throw (ex-info "lattice :prior-weight must be positive" {:prior-weight (:prior-weight cfg)})))
    (when-not (boolean? (:pooling cfg))
      (throw (ex-info "lattice :pooling must be a boolean" {:pooling (:pooling cfg)})))
    (when (and (some? (:kind-fn cfg)) (not (ifn? (:kind-fn cfg))))
      (throw (ex-info "lattice :kind-fn must be a function of node id" {:kind-fn (:kind-fn cfg)})))
    (when (and (some? (:channel-names cfg))
               (not (sequential? (:channel-names cfg))))
      (throw (ex-info "lattice :channel-names must be a sequence"
                      {:channel-names (:channel-names cfg)})))
    (when-not (and (finite? (:max-growth cfg)) (pos? (double (:max-growth cfg))))
      (throw (ex-info "lattice :max-growth must be positive" {:max-growth (:max-growth cfg)})))
    (when-not (and (finite? (:max-branching cfg)) (pos? (double (:max-branching cfg))))
      (throw (ex-info "lattice :max-branching must be positive" {:max-branching (:max-branching cfg)})))
    (when-not (and (finite? (:blend-forget cfg)) (< 0.0 (double (:blend-forget cfg)) 1.0))
      (throw (ex-info "lattice :blend-forget must be in (0,1)" {:blend-forget (:blend-forget cfg)})))
    (when-not (and (finite? (:alpha-l1 cfg)) (>= (double (:alpha-l1 cfg)) 0.0))
      (throw (ex-info "lattice :alpha-l1 must be a non-negative number" {:alpha-l1 (:alpha-l1 cfg)})))
    (when-not (and (integral? (:cusum-warmup cfg)) (>= (long (:cusum-warmup cfg)) 0))
      (throw (ex-info "lattice :cusum-warmup must be a non-negative integer"
                      {:cusum-warmup (:cusum-warmup cfg)})))
    (when-not (and (finite? (:cusum-k cfg)) (>= (double (:cusum-k cfg)) 0.0))
      (throw (ex-info "lattice :cusum-k must be a non-negative number" {:cusum-k (:cusum-k cfg)})))
    (when-not (and (finite? (:cusum-h cfg)) (pos? (double (:cusum-h cfg))))
      (throw (ex-info "lattice :cusum-h must be positive" {:cusum-h (:cusum-h cfg)})))
    (when-not (and (finite? (:cusum-forget cfg)) (< 0.0 (double (:cusum-forget cfg)) 1.0))
      (throw (ex-info "lattice :cusum-forget must be in (0,1)" {:cusum-forget (:cusum-forget cfg)})))
    (when-not (and (finite? (:cusum-level-discount cfg))
                   (< 0.0 (double (:cusum-level-discount cfg)) 1.0000000001))
      (throw (ex-info "lattice :cusum-level-discount must be in (0,1]"
                      {:cusum-level-discount (:cusum-level-discount cfg)})))
    (when-not (and (finite? (:cusum-decay cfg)) (<= 0.0 (double (:cusum-decay cfg)) 1.0))
      (throw (ex-info "lattice :cusum-decay must be in [0,1]" {:cusum-decay (:cusum-decay cfg)})))
    (when-not (and (finite? (:cusum-disp-power cfg))
                   (>= (double (:cusum-disp-power cfg)) 0.0))
      (throw (ex-info "lattice :cusum-disp-power must be non-negative"
                      {:cusum-disp-power (:cusum-disp-power cfg)})))
    (when-not (and (finite? (:disp-rate cfg)) (<= 0.0 (double (:disp-rate cfg)) 1.0))
      (throw (ex-info "lattice :disp-rate must be in [0,1]" {:disp-rate (:disp-rate cfg)})))
    (when-not (#{:adaptive-rate :constant-rate} (:disp-update cfg))
      (throw (ex-info "lattice :disp-update must be :adaptive-rate or :constant-rate"
                      {:disp-update (:disp-update cfg)})))
    (when-not (and (finite? (:disp-rate-min cfg))
                   (< 0.0 (double (:disp-rate-min cfg))
                      (inc (double (:disp-rate cfg))))
                   (<= (double (:disp-rate-min cfg)) (double (:disp-rate cfg))))
      (throw (ex-info "lattice :disp-rate-min must be in (0, disp-rate]" {:disp-rate-min (:disp-rate-min cfg)})))
    (when-not (and (finite? (:disp-min cfg)) (pos? (double (:disp-min cfg))))
      (throw (ex-info "lattice :disp-min must be positive" {:disp-min (:disp-min cfg)})))
    (when-not (and (finite? (:disp-max cfg)) (>= (double (:disp-max cfg)) (double (:disp-min cfg))))
      (throw (ex-info "lattice :disp-max must be at least :disp-min"
                      {:disp-min (:disp-min cfg) :disp-max (:disp-max cfg)})))
    (let [edges (:calib-edges cfg)]
      (when-not (and (sequential? edges) (seq edges))
        (throw (ex-info "lattice :calib-edges must be a non-empty sequence" {:calib-edges edges})))
      (let [es (mapv double edges)]
        (when-not (every? #(and (finite? %) (<= 0.0 % 1.0)) es)
          (throw (ex-info "lattice :calib-edges entries must be in [0,1]" {:calib-edges edges})))
        (when-not (apply < es)
          (throw (ex-info "lattice :calib-edges must be strictly increasing" {:calib-edges edges})))
        (when-not (== 1.0 (double (peek es)))
          (throw (ex-info "lattice :calib-edges must end at 1.0" {:calib-edges edges})))))
    (when-not (and (finite? (:calib-shrink cfg)) (>= (double (:calib-shrink cfg)) 0.0))
      (throw (ex-info "lattice :calib-shrink must be non-negative" {:calib-shrink (:calib-shrink cfg)})))
    (when-not (and (finite? (:calib-forget cfg)) (< 0.0 (double (:calib-forget cfg)) 1.0000000001))
      (throw (ex-info "lattice :calib-forget must be in (0,1]" {:calib-forget (:calib-forget cfg)})))
    (when-not (and (integral? (:cov-bins cfg)) (>= (long (:cov-bins cfg)) 2))
      (throw (ex-info "lattice :cov-bins must be an integer >= 2" {:cov-bins (:cov-bins cfg)})))
    (when-not (and (finite? (:cov-lo cfg)) (finite? (:cov-hi cfg))
                   (< (double (:cov-lo cfg)) (double (:cov-hi cfg))))
      (throw (ex-info "lattice :cov-lo must be less than :cov-hi"
                      {:cov-lo (:cov-lo cfg) :cov-hi (:cov-hi cfg)})))
    (when-not (and (finite? (:cov-forget cfg)) (< 0.0 (double (:cov-forget cfg)) 1.0000000001))
      (throw (ex-info "lattice :cov-forget must be in (0,1]" {:cov-forget (:cov-forget cfg)})))
    (when-not (and (finite? (:cov-qlo cfg)) (finite? (:cov-qhi cfg))
                   (< 0.0 (double (:cov-qlo cfg)) (double (:cov-qhi cfg)) 1.0))
      (throw (ex-info "lattice :cov-qlo and :cov-qhi must be in (0,1) with qlo < qhi"
                      {:cov-qlo (:cov-qlo cfg) :cov-qhi (:cov-qhi cfg)})))
    (when-not (and (finite? (:cov-min cfg)) (>= (double (:cov-min cfg)) 0.0))
      (throw (ex-info "lattice :cov-min must be non-negative" {:cov-min (:cov-min cfg)})))
    (when-not (and (integral? (:action-count cfg)) (>= (long (:action-count cfg)) 0))
      (throw (ex-info "lattice :action-count must be a non-negative integer"
                      {:action-count (:action-count cfg)})))
    (when-not (and (finite? (:action-forget cfg))
                   (< 0.0 (double (:action-forget cfg)) 1.0000000001))
      (throw (ex-info "lattice :action-forget must be in (0,1]"
                      {:action-forget (:action-forget cfg)})))
    (when-not (and (finite? (:action-prior-weight cfg))
                   (pos? (double (:action-prior-weight cfg))))
      (throw (ex-info "lattice :action-prior-weight must be positive"
                      {:action-prior-weight (:action-prior-weight cfg)})))
    (let [shock (:shock cfg)]
      (when-not (map? shock)
        (throw (ex-info "lattice :shock must be a map" {:shock shock})))
      (when-not (and (finite? (:sd shock)) (>= (double (:sd shock)) 0.0))
        (throw (ex-info "lattice :shock :sd must be non-negative" {:shock shock})))
      (when-not (and (finite? (:volume shock)) (pos? (double (:volume shock))))
        (throw (ex-info "lattice :shock :volume must be positive" {:shock shock}))))
    (when-not (and (finite? (:level-noise cfg)) (>= (double (:level-noise cfg)) 0.0))
      (throw (ex-info "lattice :level-noise must be non-negative" {:level-noise (:level-noise cfg)})))
    (when-not (map? shares)
      (throw (ex-info "lattice :share must be a map" {:share shares})))
    (when-not (#{:kind :total} (:prior-normalize cfg))
      (throw (ex-info "lattice :prior-normalize must be :kind or :total"
                      {:prior-normalize (:prior-normalize cfg)})))
    (when-not (#{:per-channel :posterior-nb} (:forecast-mode cfg))
      (throw (ex-info "lattice :forecast-mode must be :per-channel or :posterior-nb"
                      {:forecast-mode (:forecast-mode cfg)})))
    (when-not (boolean? (:param-uncertainty cfg))
      (throw (ex-info "lattice :param-uncertainty must be a boolean"
                      {:param-uncertainty (:param-uncertainty cfg)})))
    (when-not (or (nil? (:bottom-up cfg)) (set? (:bottom-up cfg)))
      (throw (ex-info "lattice :bottom-up must be a set of node kinds"
                      {:bottom-up (:bottom-up cfg)})))
    (doseq [k [:mu :self-same :self-cross :parent-same :parent-cross :neighbor-same :neighbor-cross]]
      (let [v (get shares k)]
        (when-not (and (finite? v) (<= 0.0 (double v) 1.0))
          (throw (ex-info "lattice share must be in [0,1]" {:key k :value v})))))
    cfg))

(defn- merge-config [config]
  (let [merged (merge-with (fn [a b] (if (and (map? a) (some? b)) (merge a b) b))
                           defaults (or config {}))
        merged (if (and (contains? config :decays)
                        (not (contains? config :scale-split))
                        (not= (count (:scale-split merged)) (count (:decays merged))))
                 (let [n (count (:decays merged))
                       raw (mapv (fn [i] (Math/pow 0.5 (double i))) (range n))
                       tot (reduce + raw)]
                   (assoc merged :scale-split (mapv (fn [w] (/ (double w) tot)) raw)))
                 merged)]
    (validate-config merged)))

(defn- kind-shares [cfg kind]
  (let [s (:share cfg)]
    (case kind
      :self [(:self-same s) (:self-cross s)]
      :parent [(:parent-same s) (:parent-cross s)]
      :neighbor [(:neighbor-same s) (:neighbor-cross s)])))

(defn node-kind
  "Resolve a node's kind generically: explicit node :kind, else the config
  :kind-fn applied to its id, else :default. Callers that want pooling by
  kind must annotate structures with :kind or supply :kind-fn."
  [cfg n]
  (or (:kind n)
      (when-let [kf (:kind-fn cfg)]
        (kf (:id n)))
      :default))

(defn- default-share
  ^double [cfg src-kind ^long s ^long c ^long c2]
  (let [sh (:share cfg)
        [same cross] (case src-kind
                       :self [(:self-same sh) (:self-cross sh)]
                       :parent [(:parent-same sh) (:parent-cross sh)]
                       :neighbor [(:neighbor-same sh) (:neighbor-cross sh)])]
    (double (* (double (nth (:scale-split cfg) s))
               (double (if (= c c2) same cross))))))

(defn- fill-prior!
  [node cfg pool ^long C ^long S ^long sc]
  (let [k (long (:k node))
        ^doubles prior (:prior node)
        ^doubles mu-share (:mu-share node)
        scale-split (:scale-split cfg)
        kinds (:kinds node)
        kind (:kind node)
        ksc (* k sc)
        sh (:share cfg)
        mu-default (double (:mu sh))
        pooled-mu (when pool (get-in pool [:mu kind]))
        pooled-shares (when pool (:shares pool))]
    ;; fill prior rows: source j outer so kind-share lookup is once per source
    (dotimes [j k]
      (let [src-kind (nth kinds j)
            shared (when pool (get pooled-shares [kind src-kind]))
            [same cross] (when-not shared (kind-shares cfg src-kind))]
        (if shared
          (dotimes [c C]
            (let [dst (+ (* (long c) ksc) (* (long j) sc))
                  srcbase (* (long c) sc)]
              (dotimes [s S]
                (System/arraycopy ^doubles shared
                                  (+ srcbase (* (long s) C))
                                  prior
                                  (+ dst (* (long s) C))
                                  C))))
          (dotimes [c C]
            (let [dst (+ (* (long c) ksc) (* (long j) sc))]
              (dotimes [s S]
                (let [sv (nth scale-split s)
                      diag (* sv same)
                      off (* sv cross)
                      base (+ dst (* (long s) C))]
                  (dotimes [c2 C]
                    (aset prior (+ base (long c2))
                          (double (if (= c c2) diag off)))))))))))
    ;; mu-share and per-channel normalization
    (dotimes [c C]
      (if pool
        (let [pv (if pooled-mu (nth pooled-mu c) nil)]
          (aset mu-share c (Math/min 0.8 (Math/max 0.02
                                                   (double (or pv mu-default))))))
        (aset mu-share c mu-default))
      (let [row-start (* (long c) ksc)
            total-kind (fn []
                         (loop [j 0 seen [] acc 0.0]
                           (if (< j k)
                             (let [kd (nth kinds j)
                                   dup? (loop [p 0]
                                          (if (< p (count seen))
                                            (if (= (nth seen p) kd) true (recur (inc p)))
                                            false))]
                               (if dup?
                                 (recur (inc j) seen acc)
                                 (let [srow (loop [q 0 a 0.0]
                                              (if (< q sc)
                                                (recur (inc q)
                                                       (+ a (aget prior (+ row-start (* (long j) sc) q))))
                                                a))]
                                   (recur (inc j) (conj seen kd) (+ acc srow)))))
                             acc)))
            total (if (if pool true (= :total (:prior-normalize cfg)))
                    (loop [i 0 acc 0.0]
                      (if (< i ksc)
                        (recur (inc i) (+ acc (aget prior (+ row-start i))))
                        acc))
                    (total-kind))
            f (/ (- 1.0 (aget mu-share c)) (Math/max 1e-12 total))]
        (dotimes [i ksc]
          (aset prior (+ row-start i) (* f (aget prior (+ row-start i)))))))
    node))

(declare refresh! refresh-node! predict-rates fill-issued!)

(defn- ones ^doubles [^long n]
  (let [a (double-array n)]
    (dotimes [i n] (aset a i 1.0))
    a))

(defn- make-node
  "Build one lattice node from a structure node description."
  [n index cfg pool ^long C ^long S ^long sc]
  (let [id (:id n)
        has? #(contains? index %)
        srcs (into [[id :self]]
                   (concat (map (fn [p] [p :parent]) (filter has? (:parents n)))
                           (map (fn [p] [p :neighbor]) (filter has? (:neighbors n)))))
        k (count srcs)
        src (long-array (map (comp index first) srcs))
        node {:id id
              :kind (node-kind cfg n)
              :perceptual? (boolean (:perceptual? n))
              :level (:level n)
              :parents (vec (filter has? (:parents n)))
              :neighbors (vec (filter has? (:neighbors n)))
              :children (vec (:children n))
              :child-idx (long-array (keep #(index %) (:children n)))
              :child-coobs (double-array (count (keep #(index %) (:children n))))
              :sources (mapv first srcs)
              :kinds (mapv second srcs)
              :src src
              :k k
              :prior (double-array (* C k sc))
              :mu-share (double-array C)
              :h (double-array sc)
              :obs (double-array C)
              :ybar (double-array C)
              :mu (double-array C)
              :smu (double-array C)
              :tmu (double-array C)
              :alpha (double-array (* C k sc))
              :sa (double-array (* C k sc))
              :ta (double-array (* C k sc))
              :r (double-array C)
              :lam-own (double-array C)
              :lam (double-array C)
              :calib-pred (double-array C)
              :lam-ch (double-array C)
              :chsum (double-array C)
              :kappa (ones C)
              :sk (double-array C)
              :tk (double-array C)
              :loss-own (ones C)
              :loss-ch (ones C)
              :disp (ones C)
              :cal-n (double-array (* C (count (:calib-edges cfg))))
              :cal-pos (double-array (* C (count (:calib-edges cfg))))
              :cal-scale (ones C)
              :frac (double-array C)
              :res-hist (double-array (* C (long (:cov-bins cfg))))
              :res-scale (ones C)
              :res-total (double-array C)}
        node (if (pos? (long (:action-count cfg 0)))
               (assoc node
                      :action-sum (double-array (* C (long (:action-count cfg))))
                      :action-exp (double-array (* C (long (:action-count cfg)))))
               node)
        node (if (:cusum-enabled cfg)
               (let [flags (long-array C)
                     lasts (long-array C)]
                 (dotimes [c C] (aset flags c -1) (aset lasts c -1))
                 (assoc node
                        :cusum-pos (double-array C)
                        :cusum-neg (double-array C)
                        :regime-flag flags
                        :regime-strength (double-array C)
                        :regime-last lasts))
               node)]
    (fill-prior! node cfg pool C S sc)
    node))

(defn- normalize-structure
  "Normalize a structure's parent/child links. An explicit :parents or
  :children collection is preserved in the given order (a parent's children
  may deliberately exclude auxiliary view nodes, and source
  order matters for deterministic learning/forecast draws); a node missing
  the :parents key gets parents inferred from the explicit :children lists,
  and a node missing :children gets children inferred from explicit :parents.
  Links to unknown node ids are ignored."
  [structure]
  (let [nodes (vec (:nodes structure))
        ids (mapv :id nodes)
        index (into {} (map-indexed (fn [i id] [id i]) ids))
        n (count nodes)
        ps0 (mapv (fn [nd]
                    (when (contains? nd :parents)
                      (vec (distinct (keep index (:parents nd))))))
                  nodes)
        cs0 (mapv (fn [nd]
                    (when (contains? nd :children)
                      (vec (distinct (keep index (:children nd))))))
                  nodes)
        ;; explicit edges contribute to the opposite side only when that
        ;; side was not given explicitly
        ps1 (vec (for [i (range n)]
                   (if (some? (nth ps0 i))
                     (nth ps0 i)
                     (vec (keep-indexed (fn [j cs]
                                          (when (and cs (some #(= i %) cs)) j))
                                        cs0)))))
        cs1 (vec (for [i (range n)]
                   (if (some? (nth cs0 i))
                     (nth cs0 i)
                     (vec (keep-indexed (fn [j ps]
                                          (when (and ps (some #(= i %) ps)) j))
                                        ps0)))))]
    (mapv (fn [i nd]
            (assoc nd
                   :parents (mapv #(nth ids %) (or (nth ps1 i) []))
                   :children (mapv #(nth ids %) (or (nth cs1 i) []))))
          (range n) nodes)))

(defn- sort-order
  "Topological order with children before parents, derived from :children
  links (not from :level). Ties break by node index. Throws on cycles."
  [nodes]
  (let [n (count nodes)
        id->idx (into {} (map-indexed (fn [i nd] [(:id nd) i]) nodes))
        children (mapv (fn [nd]
                         (distinct (keep id->idx (:children nd))))
                       nodes)
        indeg (long-array n)
        ^objects dependents (object-array n)
        _ (dotimes [p n]
            (let [ch (nth children p)]
              (aset indeg p (long (count ch)))
              (loop [xs (seq ch)]
                (when xs
                  (let [ci (long (first xs))
                        v (aget dependents ci)]
                    (aset dependents ci (conj v (long p)))
                    (recur (next xs)))))))
        heap (long-array (max 1 n))
        init-size (loop [i 0 sz 0]
                    (if (< i n)
                      (if (zero? (aget indeg i))
                        (do (aset heap sz (long i)) (recur (inc i) (inc sz)))
                        (recur (inc i) sz))
                      sz))]
    (loop [size (long init-size) order (transient []) left n]
      (if (zero? left)
        (persistent! order)
        (if (zero? size)
          (throw (ex-info "cycle in lattice structure links"
                          {:nodes (mapv :id nodes)}))
          (let [pick (long (aget heap 0))
                newsize (dec size)
                lastv (long (aget heap newsize))]
            ;; sift down lastv at root over [0,newsize)
            (loop [pos 0]
              (let [l (inc (* 2 pos))]
                (if (< l newsize)
                  (let [r (inc l)
                        best (if (and (< r newsize)
                                      (< (aget heap r) (aget heap l)))
                               r l)]
                    (if (< (aget heap best) lastv)
                      (do (aset heap pos (aget heap best))
                          (recur best))
                      (aset heap pos lastv)))
                  (aset heap pos lastv))))
            ;; release newly zero-indegree dependents onto heap
            (let [size' (loop [ps (aget dependents pick) j 0 sz (long newsize)]
                          (if (and ps (< j (count ps)))
                            (let [p (long (nth ps j))
                                  d (dec (aget indeg p))]
                              (aset indeg p d)
                              (if (zero? d)
                                ;; push p (sift up)
                                (let [sz2 (loop [pos (long sz)]
                                            (if (pos? pos)
                                              (let [par (quot (dec pos) 2)
                                                    pv (aget heap par)]
                                                (if (< p pv)
                                                  (do (aset heap pos pv) (recur par))
                                                  (do (aset heap pos p) (inc sz))))
                                              (do (aset heap 0 p) (inc sz))))]
                                  (recur ps (inc j) (long sz2)))
                                (recur ps (inc j) sz)))
                            sz))]
              (recur (long size') (conj! order pick) (dec left)))))))))

(defn- apply-order
  "Attach topological order and an index -> rank lookup to `model`."
  [model nodes]
  (let [order (sort-order nodes)
        rank (long-array (count nodes))]
    (dotimes [r (count order)] (aset rank (long (nth order r)) (long r)))
    (assoc model :nodes nodes :order order :rank rank)))

(defn- make-scratch [^long n ^long C decays cfg]
  (let [S (long (count decays))
        sc (* S C)
        K (long (count (:calib-edges cfg)))
        child-ones (double-array n)]
    (java.util.Arrays/fill child-ones 1.0)
    {:h-flat (double-array (* n sc))
     :child-ones child-ones
     :ybar-flat (double-array (* n C))
     :lam-flat (double-array (* n C))
     :calib-flat (double-array (* n C))
     :rates-flat (double-array (* n C))
     :zero-c (double-array C)
     :ip (long-array 3)
     :dp (double-array 4)
     :cusum-ip (long-array 3)
     :cusum-dp (double-array 3)
     :seen-pack (long-array n)
     :pack-gen (long-array 1)
     :flat-gen (long-array 1)
     :closure-cache (object-array 1)
     :flat-cache (object-array 1)
     :seen-active (long-array n)
     :active-gen (long-array 1)
     :stack (long-array n)
     :active-buf (long-array n)
     :slot (long-array n)
     :ys (object-array n)
     :rho-c (double-array C)
     :level-c (double-array C)
     :obs-ch (double-array C)
     :ctx-lam-own (double-array C)
     :ctx-lam (double-array C)
     :ctx-lam-ch (double-array C)
     :ctx-chsum (double-array C)
     :ctx-calib-pred (double-array C)
     :cal-edges (double-array (map double (:calib-edges cfg)))
     :pi-ip (long-array 5)
     :pi-dp (double-array 2)
     :cd-ip (long-array 3)
     :cd-dp (double-array 6)
     :disp-rel (double-array C)
     :pav-y (double-array K)
     :pav-w (double-array K)
     :pav-t (long-array K)
     :decays (double-array (map double decays))}))

(defn- ensure-scratch!
  "Return `model` with scratch buffers sized for its nodes."
  [model]
  (let [s (:scratch model)
        nodes (:nodes model)
        cfg (:config model)
        C (long (:channels cfg))
        S (long (count (:decays cfg)))
        sc (* S C)
        n (count nodes)]
    (if (and s
             (let [^doubles hf (:h-flat s)]
               (and (= (alength hf) (* n sc))
                    (= (alength ^doubles (:child-ones s)) n)
                    (= (alength ^doubles (:zero-c s)) C)
                    (= (alength ^objects (:ys s)) n)
                    (= (alength ^doubles (:rates-flat s)) (* n C)))))
      model
      (assoc model :scratch (make-scratch n C (:decays cfg) cfg)))))

(defn- pack-flats!
  "Copy histories and running means into scratch flat buffers: all nodes
  when `active-idxs` is nil (dense), otherwise the active nodes and their
  source nodes (the only histories/means the sparse kernels read)."
  [model active-idxs]
  (let [cfg (:config model)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        nodes (:nodes model)
        n (count nodes)
        s (:scratch model)
        ^doubles hf (:h-flat s)
        ^doubles yf (:ybar-flat s)
        copy! (fn [i]
                (let [node (nth nodes i)]
                  (System/arraycopy ^doubles (:h node) 0 hf (* (long i) sc) sc)
                  (System/arraycopy ^doubles (:ybar node) 0 yf (* (long i) C) C)))]
    (if (nil? active-idxs)
      (dotimes [i n] (copy! i))
      (let [^longs seen (:seen-pack s)
            ^longs gen-arr (:pack-gen s)
            gen (inc (aget gen-arr 0))]
        (aset gen-arr 0 gen)
        (doseq [i active-idxs]
          (let [i (long i)]
            (when (not= (aget seen i) gen)
              (aset seen i gen)
              (copy! i))
            (let [^longs src (:src (nth nodes i))]
              (dotimes [j (alength src)]
                (let [si (long (aget src j))]
                  (when (not= (aget seen si) gen)
                    (aset seen si gen)
                    (copy! si)))))))))
    (let [^longs fg (:flat-gen s)]
      (when fg (aset fg 0 (inc (aget fg 0)))))
    model))

(defn- pack-ybar!
  "Copy the running means of `idxs` (all nodes when nil) into ybar-flat."
  [model idxs]
  (let [C (long (get-in model [:config :channels]))
        nodes (:nodes model)
        ^doubles yf (:ybar-flat (:scratch model))
        is (or idxs (range (count nodes)))]
    (doseq [i is]
      (let [i (long i)]
        (System/arraycopy ^doubles (:ybar (nth nodes i)) 0 yf (* i C) C))))
  model)

(defn- build-model
  "Build a fresh model without the final refresh pass (callers that copy
  state into it refresh once at the end)."
  [structure config pool]
  (let [cfg (merge-config config)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (normalize-structure structure)
        index (into {} (map-indexed (fn [i n] [(:id n) i]) nodes))
        _ (when-not (= (count index) (count nodes))
            (throw (ex-info "duplicate node ids in lattice structure" {:nodes (mapv :id nodes)})))
        built (mapv (fn [i n] (make-node n index cfg pool C S sc)) (range) nodes)]
    (-> (apply-order {:config cfg :pool pool :index index :nodes built :bin -1
                      :struct-gen 0 :unit 1.0
                      :stats {:bins 0 :se 0.0 :points 0}}
                     built)
        (assoc :scratch (make-scratch (count built) C (:decays cfg) cfg)))))

(defn create
  "A fresh model over `structure`:
    {:nodes [{:id \"a\" :level 0 :parents [...] :neighbors [...] :children [...]} ...]}"
  ([structure] (create structure {}))
  ([structure config] (create structure config nil))
  ([structure config pool]
   (refresh! (build-model structure config pool))))
(defn- resized-child-coobs ^doubles [^doubles old-co ^long n]
  (let [a (double-array n)]
    (when old-co
      (System/arraycopy old-co 0 a 0 (min (alength old-co) n)))
    a))

(defn- node-with-children [node kids index]
  (assoc node
         :children kids
         :child-idx (long-array (keep #(get index %) kids))
         :child-coobs (resized-child-coobs (:child-coobs node) (count kids))))

(defn add-node
  "Add one node to an existing model at runtime. The node spec has :id, :level
  and optional :parents, :neighbors, :children. Parents already in the model
  get this node added to their :children (so bottom-up composition sees it).
  Returns the model unchanged if the id already exists."
  [model n]
  (let [id (:id n)]
    (if (contains? (:index model) id)
      model
      (let [cfg (:config model)
            C (long (:channels cfg))
            S (count (:decays cfg))
            sc (* S C)
            old-nodes (:nodes model)
            new-idx (count old-nodes)
            index' (assoc (:index model) id new-idx)
            node (let [nd (make-node n index' cfg (:pool model) C S sc)
                       u (double (or (:unit model) 1.0))]
                   (when-not (== u 1.0)
                     (java.util.Arrays/fill ^doubles (:disp nd) u))
                   nd)
            parent-set (set (:parents n))
            nodes' (mapv (fn [nd]
                           (if (contains? parent-set (:id nd))
                             (node-with-children
                              nd (conj (vec (:children nd)) id) index')
                             nd))
                         old-nodes)
            all-nodes (conj nodes' node)
            model' (-> (assoc model :index index')
                       (apply-order all-nodes)
                       (update :struct-gen (fnil inc 0))
                       (ensure-scratch!))]
        (refresh-node! model' node)
        model'))))

(defn- refresh-node-native!
  "Refresh one node with the native kernel; scratch ybar-flat must hold its
  sources' current running means."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        w (double (:prior-weight cfg))
        l1 (double (or (get-in model [:config :alpha-l1]) 0.0))
        ybarflat (:ybar-flat (:scratch model))]
    (k/refresh-node! (:mu node) (:alpha node) (:smu node) (:tmu node)
                     (:h node) (:mu-share node) (:sa node) (:ta node)
                     (:prior node) (:ybar node) ybarflat
                     (:src node) (long (:k node)) C sc w l1)
    node))

(defn- refresh-node!
  "Refresh one node, first packing its sources' running means into scratch."
  [model node]
  (let [model (ensure-scratch! model)
        cfg (:config model)
        C (long (:channels cfg))
        nodes (:nodes model)
        ^doubles yf (:ybar-flat (:scratch model))
        ^longs src (:src node)]
    (dotimes [j (alength src)]
      (let [si (long (aget src j))]
        (System/arraycopy ^doubles (:ybar (nth nodes si)) 0 yf (* si C) C)))
    (refresh-node-native! model node)))

(defn refresh!
  "Recompute every node's mu and alpha from sufficient statistics."
  [model]
  (let [model (ensure-scratch! model)
        cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        w (double (:prior-weight cfg))
        l1 (double (or (get-in model [:config :alpha-l1]) 0.0))
        nodes (:nodes model)
        ybarflat (:ybar-flat (:scratch model))]
    (pack-ybar! model nil)
    (let [n (count nodes)]
      (dotimes [i n]
        (let [node (nth nodes i)]
          (k/refresh-node! (:mu node) (:alpha node) (:smu node) (:tmu node)
                           (:h node) (:mu-share node) (:sa node) (:ta node)
                           (:prior node) (:ybar node) ybarflat
                           (:src node) (long (:k node)) C sc w l1))))
    model))

(defn- own-rate!
  "Fill :lam-own of one node from its baseline and its sources' histories;
  scratch h-flat must hold all node histories."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        hf (:h-flat (:scratch model))]
    (k/own-rate! (:lam-own node) (:mu node) (:alpha node) hf
                 (:src node) (long (:k node)) C sc)
    node))

(defn- blend-node!
  "Fill :chsum, :lam-ch and :lam for one node from its own rate and its
  children's already-computed blended rates (scratch lam-flat holds rates by
  node index)."
  [model node idx]
  (let [cfg (:config model)
        C (long (:channels cfg))
        max-growth (double (:max-growth cfg))
        lamflat (:lam-flat (:scratch model))]
    (k/blend! (:lam node) (:lam-ch node) (:chsum node) (:lam-own node)
              (:kappa node) (:loss-own node) (:loss-ch node) (:ybar node)
              lamflat (:child-idx node) (:child-ones (:scratch model))
              (long (alength ^longs (:child-idx node)))
              (long idx) C max-growth)
    node))

(defn- predict-all!
  "Fill :lam-own, :chsum, :lam-ch and :lam for every node, or only the
  active node indices in `active-idxs` (already sorted children-before-parents
  by rank), without scanning inactive nodes. Scratch h-flat/ybar-flat must be
  packed by the caller."
  ([model] (predict-all! model nil))
  ([model active-idxs]
   (let [cfg (:config model)
         C (long (:channels cfg))
         sc (* (count (:decays cfg)) C)
         max-growth (double (:max-growth cfg))
         nodes (:nodes model)
         scratch (:scratch model)
         ^doubles hf (:h-flat scratch)
         ^doubles lamflat (:lam-flat scratch)
         own! (fn [node]
                (k/own-rate! (:lam-own node) (:mu node) (:alpha node) hf
                             (:src node) (long (:k node)) C sc))
         blend! (fn [node idx]
                  (let [^longs ch (:child-idx node)]
                    (k/blend! (:lam node) (:lam-ch node) (:chsum node)
                              (:lam-own node) (:kappa node) (:loss-own node)
                              (:loss-ch node) (:ybar node) lamflat ch
                              (:child-ones scratch)
                              (long (alength ch)) (long idx) C max-growth)))]
     (if active-idxs
       (do
         (doseq [i active-idxs] (own! (nodes (long i))))
         (doseq [i active-idxs] (blend! (nodes (long i)) i)))
       (do
         (doseq [node nodes] (own! node))
         (doseq [i (:order model)] (blend! (nth nodes (long i)) i)))))))

(defn- update-cusum!
  "Update per-node/channel two-sided CUSUM accumulators on Anscombe residuals
  of the projected issued rate, standardized by max(1, dispersion) ^
  :cusum-disp-power, after predictions are made and before learning. Channels
  with fewer than :cusum-warmup prior observations are skipped. On an alarm
  set the timestamped regime flag and strength=1 for that channel and reset
  both accumulators."
  ([model active-idxs ys bin pure? unit]
   (update-cusum! model active-idxs nil ys bin pure? unit))
  ([model active-idxs update-slots ys bin pure? unit]
   (let [cfg (:config model)
        C (long (:channels cfg))
        nodes (:nodes model)
        scratch (:scratch model)
        ^longs ip (:cusum-ip scratch)
        ^doubles dp (:cusum-dp scratch)
        ^doubles drel (:disp-rel scratch)
        one! (fn [slot]
               (let [slot (long slot)
                     node (nodes (long (nth active-idxs slot)))
                     ^doubles disp (:disp node)]
                 (dotimes [c C] (aset drel c (/ (aget disp c) unit)))
                 (if pure?
                   (k/update-cusum-pure! (aget ys slot) (:calib-pred node)
                                         (:cusum-pos node) (:cusum-neg node)
                                         (:regime-strength node) (:regime-flag node)
                                         (:obs node) drel ip dp)
                   (k/update-cusum! (aget ys slot) (:calib-pred node)
                                    (:cusum-pos node) (:cusum-neg node)
                                    (:regime-strength node) (:regime-flag node)
                                    (:obs node) drel ip dp))))]
    (aset ip 0 C)
    (aset ip 1 bin)
    (aset ip 2 (long (:cusum-warmup cfg)))
    (aset dp 0 (double (:cusum-k cfg)))
    (aset dp 1 (double (:cusum-h cfg)))
    (aset dp 2 (double (:cusum-disp-power cfg)))
    (if update-slots
      (doseq [slot update-slots] (one! slot))
      (dotimes [slot (count active-idxs)] (one! slot))))))

(defn- validate-observation!
  [model obs]
  (when-not (map? obs)
    (throw (ex-info "lattice observation must be a map of node id -> double-array" {:obs obs})))
  (let [C (long (:channels (:config model)))
        index (:index model)]
    (doseq [[id arr] obs]
      (when-not (contains? index id)
        (throw (ex-info "unknown lattice node id in observation" {:id id})))
      (when-not (instance? double-array-class arr)
        (throw (ex-info "observation value must be a double-array" {:id id :type (some-> arr type)})))
      (when-not (= C (alength ^doubles arr))
        (throw (ex-info "observation array has wrong channel count"
                        {:id id :length (alength ^doubles arr) :channels C})))
      (dotimes [c C]
        (let [v (aget ^doubles arr c)]
          (when-not (and (>= v 0.0) (< (Math/abs v) Double/POSITIVE_INFINITY) (= v v))
            (throw (ex-info "observation values must be finite and non-negative"
                            {:id id :channel c :value v}))))))))

(defn- raw-p-any
  "Model P(y>0) for mean lam and quasi-Poisson dispersion phi: negative
  binomial P0 when phi > 1, Poisson otherwise."
  ^double [^double lam ^double phi]
  (if (<= lam 0.0)
    0.0
    (let [p (if (> phi (+ 1.0 1e-9))
              (let [r (/ lam (- phi 1.0))]
                (- 1.0 (Math/exp (- (* r (Math/log phi))))))
              (- 1.0 (Math/exp (- lam))))]
      (Math/min 1.0 (Math/max 0.0 p)))))

(defn- edge-bin ^long [edges ^long k ^double p]
  (loop [i 0]
    (if (< i k)
      (if (<= p (double (nth edges i))) i (recur (inc i)))
      (dec k))))

(defn- calibrated-p-any
  "Outcome-calibrated P(y>0) for one node/channel under its online
  exceedance table."
  ^double [node ^long c ^double raw-p cfg ^doubles edges ^doubles sy
           ^doubles sw ^longs st]
  (let [K (alength edges)
        shrink (double (:calib-shrink cfg))
        ^doubles caln (:cal-n node)
        ^doubles calpos (:cal-pos node)
        scale (aget ^doubles (:cal-scale node) c)
        off (* c K)]
    (k/calibrated-p! caln calpos scale off edges shrink K raw-p sy sw st)))

(defn- hist-quantile
  "Quantile `p` of a lazily-decayed residual histogram row: `hist` holds
  unscaled counts, `scale` and `total` their decayed weight and sum."
  ^double [^doubles hist ^long off ^double scale ^double total ^long nb
           ^double elo ^double ehi ^double p]
  (if (<= total 1e-9)
    Double/NaN
    (let [target (* p total)
          width (/ (- ehi elo) (double nb))]
      (loop [j 0 acc 0.0]
        (let [cj (* scale (aget hist (+ off j)))
              acc2 (+ acc cj)]
          (if (or (>= acc2 target) (= j (dec nb)))
            (let [frac (if (> cj 1e-12) (max 0.0 (min 1.0 (/ (- target acc) cj))) 0.0)]
              (+ elo (* (+ j frac) width)))
            (recur (inc j) acc2)))))))

;; --- observe! phase helpers -------------------------------------------------------------

(defn- observe-seed-idxs
  "Map `:active` node ids and observed node ids to sorted distinct node indices."
  [model active-ids obs]
  (let [idx (:index model)]
    (vec (sort (distinct
                (map long
                     (concat
                      (keep (fn [id]
                              (let [i (idx id)]
                                (when-not (some? i)
                                  (throw (ex-info "unknown active node id" {:id id})))
                                i))
                            active-ids)
                      (keep #(idx %) (keys obs)))))))))

(defn- observe-seed-stack! ^long [scratch ^long gen seed-vec]
  (let [^longs seen (:seen-active scratch)
        ^longs stack (:stack scratch)]
    (loop [xs seed-vec top 0]
      (if (seq xs)
        (let [i (long (first xs))]
          (if (= (aget seen i) gen)
            (recur (next xs) top)
            (do (aset seen i gen)
                (aset stack (long top) i)
                (recur (next xs) (inc (long top))))))
        (long top)))))

(defn- observe-push-children! ^long
  [scratch ^longs ch ^long gen ^long top]
  (let [^longs seen (:seen-active scratch)
        ^longs stack (:stack scratch)]
    (loop [j 0 top top]
      (if (< j (alength ch))
        (let [ci (aget ch j)]
          (if (= (aget seen ci) gen)
            (recur (inc j) top)
            (do (aset seen ci gen)
                (aset stack top ci)
                (recur (inc j) (inc top)))))
        top))))

(defn- observe-closure-walk! ^long
  [model scratch ^long gen ^long top]
  (let [nodes (:nodes model)
        ^longs buf (:active-buf scratch)
        ^longs stack (:stack scratch)]
    (loop [top (long top) m 0]
      (if (> top 0)
        (let [top (dec top)
              i (long (aget stack top))
              _ (aset buf (long m) i)
              top2 (observe-push-children!
                    scratch (:child-idx (nth nodes i)) gen top)]
          (recur top2 (inc (long m))))
        (long m)))))

(defn- observe-closure-idxs! [model seed-vec]
  (let [scratch (:scratch model)
        ^longs gen-arr (:active-gen scratch)
        gen (inc (aget gen-arr 0))
        _ (aset gen-arr 0 gen)
        top (observe-seed-stack! scratch gen seed-vec)
        cm (observe-closure-walk! model scratch gen top)
        ^longs buf (:active-buf scratch)
        pure-threshold (long (or (:sparse-pure-threshold (:config model)) 16))]
    (if (<= cm pure-threshold)
      (k/sort-idxs-by-rank-pure! buf cm (:rank model))
      (k/sort-idxs-by-rank! buf cm (:rank model)))
    (vec (for [j (range cm)] (aget buf (long j))))))

(defn- observe-active-idxs
  "Resolve dense active indices (all nodes) or the cached sparse closure of
  `:active` and observed node ids, ordered children-before-parents by rank."
  [model active-ids obs]
  (let [nodes (:nodes model)]
    (if (nil? active-ids)
      (vec (range (count nodes)))
      (let [seed-vec (observe-seed-idxs model active-ids obs)
            scratch (:scratch model)
            ^objects ccache (:closure-cache scratch)
            cached (aget ccache 0)
            gen (long (or (:struct-gen model) 0))]
        (if (and cached (= (:seed cached) seed-vec)
                 (= (:gen cached) gen))
          (:idxs cached)
          (let [idxs (observe-closure-idxs! model seed-vec)]
            (aset ccache 0 {:seed seed-vec :gen gen :idxs idxs})
            idxs))))))

(defn- observe-pack-flats! [model active-idxs sparse?]
  (if-not sparse?
    (pack-flats! model nil)
    (let [scratch (:scratch model)
          ^objects fcache (:flat-cache scratch)
          ^longs fg (:flat-gen scratch)
          fcached (aget fcache 0)
          struct-gen (long (or (:struct-gen model) 0))
          flat-hit? (and fcached
                         (= (:idxs fcached) active-idxs)
                         (= (:gen fcached) struct-gen)
                         (= (:flat-gen fcached) (aget fg 0)))]
      (if flat-hit?
        model
        (let [model (pack-flats! model active-idxs)]
          (aset fcache 0 {:idxs active-idxs :gen struct-gen
                          :flat-gen (aget fg 0)})
          model)))))

(defn- observe-scatter-ys!
  "Fill scratch ys slots (active nodes for sparse, all nodes for dense) from obs;
  unobserved active slots get the shared zero array."
  [model active-idxs obs sparse?]
  (let [scratch (:scratch model)
        m (count active-idxs)
        ^objects ys (:ys scratch)
        zeros (:zero-c scratch)
        ^longs slot-arr (:slot scratch)
        index (:index model)]
    (when sparse?
      (dotimes [s m]
        (aset slot-arr (long (nth active-idxs s)) (long s))))
    (dotimes [slot m] (aset ys slot zeros))
    (if sparse?
      (doseq [[id arr] obs]
        (aset ys (long (aget slot-arr (long (index id)))) arr))
      (doseq [[id arr] obs]
        (aset ys (long (index id)) arr)))))

(defn- lapsed-strength
  "What `bin` finds of a regime strength that was last updated in bin `last`:
  it decays for every bin between them."
  ^double [^double strength ^long last ^long bin ^double cusum-decay]
  (if (and (>= last 0) (> bin (inc last)))
    (* strength (Math/pow cusum-decay (double (- bin (inc last)))))
    strength))

(defn- noticeable
  "A regime strength, or 0.0 if it is too small to matter."
  ^double [^double strength]
  (if (< strength 1.0e-3) 0.0 strength))

(defn- decay-regime-node!
  [node ^long bin ^long C ^double cusum-decay]
  (let [^doubles rs (:regime-strength node)
        ^longs lasts (:regime-last node)]
    (dotimes [c C]
      (aset rs c (lapsed-strength (aget rs c) (aget lasts c) bin cusum-decay)))))

(defn- observe-decay-regimes!
  ([model active-idxs bin]
   (observe-decay-regimes! model active-idxs nil bin))
  ([model active-idxs update-slots ^long bin]
   (let [cfg (:config model)
         C (long (:channels cfg))
         nodes (:nodes model)
         cusum-decay (double (:cusum-decay cfg))]
     (if update-slots
       (doseq [slot update-slots]
         (decay-regime-node! (nodes (long (nth active-idxs (long slot)))) bin C cusum-decay))
       (doseq [i active-idxs]
         (decay-regime-node! (nodes (long i)) bin C cusum-decay))))))

(defn- observed-child-idx
  "Children of `node` present in the current observation map. Returns the
  original child array when all children are observed (or there are none)."
  [nodes obs node]
  (let [^longs ch (:child-idx node)
        nch (alength ch)
        kept (filterv (fn [j]
                        (let [ci (aget ch j)]
                          (contains? obs (:id (nth nodes (long ci))))))
                      (range nch))]
    (if (= (count kept) nch)
      ch
      (long-array (map (fn [j] (aget ch (long j))) kept)))))

(defn- observe-predict-node!
  [pctx ^long i write?]
  (let [node (nth (:nodes pctx) i)
        ^longs ch (if (:perceptual? pctx)
                    (observed-child-idx (:nodes pctx) (:obs pctx) node)
                    (:child-idx node))
        ^longs ip (:pi-ip pctx)
        C (long (:C pctx))
        sc (long (:sc pctx))
        lam-own (if write? (:lam-own node) (:ctx-lam-own pctx))
        lam (if write? (:lam node) (:ctx-lam pctx))
        lam-ch (if write? (:lam-ch node) (:ctx-lam-ch pctx))
        chsum (if write? (:chsum node) (:ctx-chsum pctx))
        calib-pred (if write? (:calib-pred node) (:ctx-calib-pred pctx))]
    (aset ip 0 (long (:k node)))
    (aset ip 1 C)
    (aset ip 2 sc)
    (aset ip 3 (long (alength ch)))
    (aset ip 4 i)
    (let [predict! (if (:small? pctx)
                     k/predict-issued-node-pure!
                     k/predict-issued-node!)]
      (predict! lam-own lam lam-ch chsum
                calib-pred (:mu node) (:alpha node) (:ybar node)
                (:kappa node) (:loss-own node) (:loss-ch node)
                (:hflat pctx) (:ybarflat pctx) (:lamflat pctx) (:calibflat pctx)
                (:src node) ch (:child-ones pctx) ip (:pi-dp pctx)))))

(defn- predict-ctx [model small? obs perceptual?]
  (let [cfg (:config model)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        scratch (:scratch model)]
    {:cfg cfg :nodes (:nodes model) :C C :sc sc :small? small?
     :obs obs :perceptual? perceptual?
     :hflat (:h-flat scratch) :ybarflat (:ybar-flat scratch)
     :child-ones (:child-ones scratch)
     :lamflat (:lam-flat scratch) :calibflat (:calib-flat scratch)
     :pi-ip (:pi-ip scratch) :pi-dp (:pi-dp scratch)
     :ctx-lam-own (:ctx-lam-own scratch)
     :ctx-lam (:ctx-lam scratch)
     :ctx-lam-ch (:ctx-lam-ch scratch)
     :ctx-chsum (:ctx-chsum scratch)
     :ctx-calib-pred (:ctx-calib-pred scratch)}))

(defn- observe-predict-sparse! [pctx active-idxs update-slots]
  (let [cfg (:cfg pctx)
        ^doubles pi-dp (:pi-dp pctx)]
    (aset pi-dp 0 (double (:max-growth cfg)))
    (aset pi-dp 1 (double (:max-branching cfg)))
    (if update-slots
      (let [m (count active-idxs)
            nu (count update-slots)]
        (loop [slot 0 ui 0]
          (when (< slot m)
            (let [upd? (and (< ui nu) (= slot (long (nth update-slots ui))))]
              (observe-predict-node! pctx (long (nth active-idxs slot)) upd?)
              (recur (inc slot) (if upd? (inc ui) ui))))))
      (doseq [i active-idxs]
        (observe-predict-node! pctx (long i) true)))))

(defn- observe-predict!
  ([model active-idxs sparse? small?]
   (observe-predict! model active-idxs nil sparse? small? nil false))
  ([model active-idxs update-slots sparse? small?]
   (observe-predict! model active-idxs update-slots sparse? small? nil false))
  ([model active-idxs update-slots sparse? small? obs perceptual?]
   (if sparse?
     (observe-predict-sparse! (predict-ctx model small? obs perceptual?)
                              active-idxs update-slots)
     (do (predict-all! model nil)
         (fill-issued! model (:order model))))))

(defn- observe-learn-kernel! [lctx node ^doubles y]
  (let [scratch (:scratch lctx)
        C (long (:C lctx))
        sc (long (:sc lctx))
        ^longs ip (:ip lctx)
        ^doubles dp (:dp lctx)]
    (aset ip 0 (long (:k node)))
    (aset ip 1 C)
    (aset ip 2 sc)
    (let [learn! (if (:small? lctx) k/learn-pure! k/learn-node!)]
      (learn! y (:lam-own node) (:r node) (:alpha node) (:sa node) (:ta node)
              (:obs node) (:frac node) (:rho-c scratch) (:level-c scratch)
              (:mu node) (:smu node) (:tmu node) (:ybar node)
              (or (:regime-strength node) (:zero-c scratch))
              (:h-flat scratch) (:src node) ip dp))))

(defn- observe-calib-disp-kernel! [lctx node ^doubles y]
  (let [^longs cd-ip (:cd-ip lctx)
        ^doubles cd-dp (:cd-dp lctx)
        calib! (if (:small? lctx) k/calib-disp-node-pure! k/calib-disp-node!)]
    (calib! y (:calib-pred node) (:disp node) (:frac node) (:cal-n node)
            (:cal-pos node) (:cal-scale node) (:cal-edges-arr lctx)
            (:obs node) cd-ip cd-dp)))

(defn- observe-calib-table-kernel! [lctx node ^doubles y]
  (let [^longs cd-ip (:cd-ip lctx)
        ^doubles cd-dp (:cd-dp lctx)
        table! (if (:small? lctx) k/calib-table-node-pure! k/calib-table-node!)]
    (table! y (:calib-pred node) (:disp node) (:frac node) (:cal-n node)
            (:cal-pos node) (:cal-scale node) (:cal-edges-arr lctx)
            cd-ip cd-dp)))

(defn- observe-const-disp-step!
  [lctx node ^doubles y]
  (let [C (long (:C lctx))
        unit (double (:unit lctx))
        eta (double (:disp-rate lctx))
        ^doubles lam (:calib-pred node)
        ^doubles disp (:disp node)]
    (dotimes [c C]
      (let [yc (aget y c)
            l (Math/max 1e-6 (aget lam c))
            dev (- yc l)
            nv (+ (* (- 1.0 eta) (aget disp c))
                  (* eta (/ (* dev dev) (Math/max unit l))))]
        (aset disp c (Math/max unit nv))))))

(defn- observe-calibrate-disp! [lctx node ^doubles y]
  (if (:const-disp? lctx)
    (do
      (when (:calib? lctx)
        (observe-calib-table-kernel! lctx node y))
      (observe-const-disp-step! lctx node y))
    (observe-calib-disp-kernel! lctx node y)))

(defn- res-hist-bin ^long [lctx ^doubles y ^doubles lam ^long c]
  (let [nb (long (:cov-nb lctx))
        elo (double (:cov-elo lctx))
        ehi (double (:cov-ehi lctx))
        yc (aget y c)
        pred (Math/max 0.0 (aget lam c))
        e (- (Math/log1p yc) (Math/log1p pred))]
    (max 0 (min (dec nb) (int (* nb (/ (- e elo) (- ehi elo))))))))

(defn- res-hist-scale! ^double
  [node ^long c ^long nb ^double rho-res]
  (let [^doubles hist (:res-hist node)
        ^doubles scales (:res-scale node)
        off (* c nb)
        s (* rho-res (aget scales c))]
    (if (< s 1e-100)
      (do (dotimes [j nb]
            (aset hist (+ off j) (* s (aget hist (+ off j)))))
          (aset scales c 1.0)
          1.0)
      (do (aset scales c s) s))))

(defn- observe-res-hist-channel!
  [lctx node ^doubles y ^long c]
  (let [^doubles lam (:calib-pred node)
        nb (long (:cov-nb lctx))
        off (* (long c) nb)
        b (res-hist-bin lctx y lam c)
        rho-res (double (:cov-rho lctx))
        s (res-hist-scale! node c nb rho-res)
        ^doubles hist (:res-hist node)
        ^doubles totals (:res-total node)]
    (aset hist (+ off b) (+ (aget hist (+ off b)) (/ 1.0 s)))
    (aset totals c (+ (* rho-res (aget totals c)) 1.0))))

(defn- observe-res-hist! [lctx node ^doubles y]
  (let [C (long (:C lctx))
        pnb? (:pnb? lctx)
        ^doubles frac (:frac node)]
    (dotimes [c C]
      (when (or (not pnb?) (> (aget frac c) 0.5))
        (observe-res-hist-channel! lctx node y c)))))

(defn- observe-child-sum-node!
  [lctx ^doubles obs-ch ^long ci ^long C]
  (let [child-id (:id (nth (:nodes lctx) ci))
        child-y (get (:obs lctx) child-id)]
    (when child-y
      (let [^doubles cy child-y]
        (dotimes [c C]
          (aset obs-ch c (+ (aget obs-ch c) (aget cy c))))))))

(defn- observe-child-sums! [lctx ^longs ch ^long nch]
  (let [^doubles obs-ch (:obs-ch (:scratch lctx))
        C (long (:C lctx))]
    (dotimes [c C] (aset obs-ch c 0.0))
    (dotimes [j nch]
      (observe-child-sum-node! lctx obs-ch (long (aget ch j)) C))
    obs-ch))

(defn- observe-blend-channel!
  [lctx node ^doubles y ^long c]
  (let [scratch (:scratch lctx)
        rb (double (:blend-rb lctx))
        wu (double (:wu lctx))
        ^doubles obs-ch (:obs-ch scratch)
        ly (Math/log1p (aget y c))
        eo (- ly (Math/log1p (Math/max 0.0 (aget ^doubles (:lam-own node) c))))
        ec (- ly (Math/log1p (Math/max 0.0 (aget ^doubles (:lam-ch node) c))))
        rc (aget ^doubles (:rho-c scratch) c)
        ^doubles lo (:loss-own node) ^doubles lc (:loss-ch node)
        ^doubles sk (:sk node) ^doubles tk (:tk node)]
    (aset lo c (+ (* rb (aget lo c)) (* eo eo)))
    (aset lc c (+ (* rb (aget lc c)) (* ec ec)))
    (aset sk c (+ (* rc (aget sk c)) (aget y c)))
    (aset tk c (+ (* rc (aget tk c)) (aget obs-ch c)))
    (aset ^doubles (:kappa node) c
          (/ (+ wu (aget sk c)) (+ wu (aget tk c))))))

(defn- active-child-lam [ctx ^longs ch ^long j ^long c]
  (let [child (nth (:nodes ctx) (long (aget ch j)))]
    (if (contains? (:obs ctx) (:id child))
      (aget ^doubles (:lam child) c)
      0.0)))

(defn- active-child-lam-ch! [lctx node]
  (let [^longs ch (:child-idx node)
        nch (alength ch)
        ctx {:nodes (:nodes lctx) :obs (:obs lctx)}
        C (long (:C lctx))
        ^doubles lam-ch (:lam-ch node)
        ^doubles chsum (:chsum node)
        ^doubles kappa (:kappa node)]
    (dotimes [c C]
      (let [cs (reduce (fn [acc j] (+ acc (active-child-lam ctx ch j c)))
                       0.0 (range nch))]
        (aset chsum c cs)
        (aset lam-ch c (* (aget kappa c) cs))))))

(defn- observe-blend-track! [lctx node ^doubles y]
  (let [^longs ch (:child-idx node)
        nch (alength ch)]
    (when (pos? nch)
      (when (:perceptual? lctx)
        (active-child-lam-ch! lctx node))
      (observe-child-sums! lctx ch nch)
      (dotimes [c (long (:C lctx))]
        (observe-blend-channel! lctx node y c)))))

(defn- observe-node-se ^double [node ^doubles y ^long C]
  (let [^doubles own (:lam-own node)]
    (loop [c 0 acc 0.0]
      (if (< c C)
        (let [diff (- (Math/log1p (aget y c))
                      (Math/log1p (Math/max 0.0 (aget own c))))]
          (recur (inc c) (+ acc (* diff diff))))
        acc))))

(defn- observe-learn-slot! [lctx ^long slot]
  (let [node (nth (:nodes lctx) (long (nth (:active-idxs lctx) slot)))
        ^doubles y (aget ^objects (:ys lctx) slot)]
    (observe-learn-kernel! lctx node y)
    (observe-calibrate-disp! lctx node y)
    (when (:cov-config? lctx) (observe-res-hist! lctx node y))
    (observe-blend-track! lctx node y)
    (observe-node-se node y (long (:C lctx)))))

(defn- observe-learn-sum! [lctx]
  (let [^doubles dp (:dp lctx)
        update-slots (:update-slots lctx)]
    (aset dp 0 (double (:rho0 lctx)))
    (aset dp 1 (double (:level0 lctx)))
    (aset dp 2 (double (:cusum-forget lctx)))
    (aset dp 3 (double (:cusum-level lctx)))
    (if update-slots
      (loop [i 0 se 0.0]
        (if (< i (count update-slots))
          (recur (inc i) (+ se (observe-learn-slot! lctx (long (nth update-slots i)))))
          se))
      (loop [slot 0 se 0.0]
        (if (< slot (count (:active-idxs lctx)))
          (recur (inc slot) (+ se (observe-learn-slot! lctx slot)))
          se)))))

(defn- observe-advance-history!
  [node ^doubles y ^doubles decays-arr ^long C]
  (let [^doubles h (:h node)
        S (alength decays-arr)]
    (dotimes [s S]
      (let [d (aget decays-arr s)
            off (* s C)]
        (dotimes [c C]
          (aset h (+ off c)
                (+ (* d (aget h (+ off c))) (* (- 1.0 d) (aget y c)))))))))

(defn- observe-advance-histories!
  ([model active-idxs ys]
   (observe-advance-histories! model active-idxs nil ys))
  ([model active-idxs update-slots ys]
   (let [cfg (:config model)
         C (long (:channels cfg))
         ^doubles decays-arr (:decays (:scratch model))
         nodes (:nodes model)]
     (if update-slots
       (doseq [slot update-slots]
         (let [slot (long slot)]
           (observe-advance-history!
            (nth nodes (long (nth active-idxs slot)))
            (aget ^objects ys slot) decays-arr C)))
       (dotimes [slot (count active-idxs)]
         (observe-advance-history!
          (nth nodes (long (nth active-idxs slot)))
          (aget ^objects ys slot) decays-arr C))))))

(defn- observe-sync-hflat!
  ([model active-idxs]
   (observe-sync-hflat! model active-idxs nil))
  ([model active-idxs update-slots]
   (let [cfg (:config model)
         sc (* (count (:decays cfg)) (long (:channels cfg)))
         nodes (:nodes model)
         ^doubles hf (:h-flat (:scratch model))
         copy! (fn [slot]
                 (let [slot (long slot)
                       i (long (nth active-idxs slot))
                       ^doubles h (:h (nth nodes i))]
                   (System/arraycopy h 0 hf (* i sc) sc)))]
     (if update-slots
       (doseq [slot update-slots] (copy! slot))
       (dotimes [slot (count active-idxs)] (copy! slot))))))

(defn- observe-refresh-node! [model node small?]
  (let [cfg (:config model)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        w (double (:prior-weight cfg))
        l1 (double (or (:alpha-l1 cfg) 0.0))
        ^doubles ybarflat (:ybar-flat (:scratch model))
        refresh-fn (if small? k/refresh-pure! k/refresh-node!)]
    (refresh-fn (:mu node) (:alpha node) (:smu node) (:tmu node)
                (:h node) (:mu-share node) (:sa node) (:ta node)
                (:prior node) (:ybar node) ybarflat
                (:src node) (long (:k node)) C sc w l1)))

(defn- observe-refresh-cusum!
  [node ^long bin ^long C cfg]
  (let [cusum-decay (double (:cusum-decay cfg))
        ^doubles rs (:regime-strength node)
        ^longs lasts (:regime-last node)]
    (dotimes [c C]
      (aset rs c (noticeable (* cusum-decay (aget rs c))))
      (aset lasts c bin))))

(defn- observe-refresh-all!
  ([model active-idxs opts]
   (observe-refresh-all! model active-idxs nil opts))
  ([model active-idxs update-slots opts]
   (pack-ybar! model active-idxs)
   (let [cfg (:config model)
         C (long (:channels cfg))
         nodes (:nodes model)
         small? (boolean (:small? opts))
         cusum? (boolean (:cusum? opts))
         bin (long (:bin opts))
         one! (fn [i]
                (let [node (nodes (long i))]
                  (observe-refresh-node! model node small?)
                  (when cusum? (observe-refresh-cusum! node bin C cfg))))]
     (if update-slots
       (doseq [slot update-slots]
         (one! (long (nth active-idxs (long slot)))))
       (doseq [i active-idxs] (one! i))))))

(defn- observe-action-update!
  [model ^long action active-idxs update-slots ys]
  (let [cfg (:config model)
        C (long (:channels cfg))
        rho (double (:action-forget cfg))
        nodes (:nodes model)]
    (letfn [(one! [slot]
              (let [slot (long slot)
                    node (nodes (long (nth active-idxs slot)))
                    ^doubles asum (:action-sum node)
                    ^doubles aexp (:action-exp node)
                    ^doubles y (aget ^objects ys slot)
                    ^doubles base (:calib-pred node)
                    off (* action C)]
                (dotimes [c C]
                  (let [i (+ off c)
                        b (Math/max 1.0e-9 (aget base c))]
                    (aset asum i (+ (* rho (aget asum i)) (aget y c)))
                    (aset aexp i (+ (* rho (aget aexp i)) b))))))]
      (if update-slots
        (doseq [slot update-slots] (one! slot))
        (dotimes [slot (count active-idxs)] (one! slot))))))

(defn- mark-mode-nodes [model active-idxs update-slots perceptual?]
  (let [idxs (if update-slots
               (mapv #(nth active-idxs (long %)) update-slots)
               active-idxs)
        mark (fn [node]
               (if (= perceptual? (:perceptual? node))
                 node (assoc node :perceptual? perceptual?)))]
    (update model :nodes
            (fn [nodes]
              (reduce (fn [ns i] (update ns (long i) mark)) nodes idxs)))))

(defn- finish-observe [model {:keys [bin unit se n-upd C]}]
  (assoc model
         :bin bin :unit unit
         :stats (-> (:stats model)
                    (update :bins inc)
                    (update :se + se)
                    (update :points + (* n-upd C)))))

(defn- bump-parent-coobs! [node updated]
  (let [^longs ch (:child-idx node)
        ^doubles co (:child-coobs node)
        nch (alength ch)]
    (when (and co (pos? nch))
      (dotimes [j nch]
        (when (or (nil? updated) (contains? updated (aget ch j)))
          (aset co j (+ (aget co j) 1.0)))))))

(defn- bump-child-coobs!
  "Increment per-edge parent-child co-observations for nodes updated in this
  bin. Perceptual mode restricts to observed nodes; calendar mode updates
  active descendants including zero-filled observations."
  [model active-idxs update-slots]
  (let [nodes (:nodes model)
        updated (when update-slots
                  (into #{} (map (fn [slot]
                                   (long (nth active-idxs (long slot)))))
                        update-slots))]
    (doseq [i (or updated active-idxs)]
      (bump-parent-coobs! (nth nodes (long i)) updated)))
  model)

(defn observe!
  "Feed one bin: `obs` maps node id -> double-array of per-channel counts
  (values for channels are normalized or raw, consistently). Nodes absent
  from `obs` saw zero. Predicts, learns by online EM, advances histories and
  refreshes. Returns the model (arrays updated in place).

  Options:
    :unit    positive raw count unit for this bin (default 1.0), used by the
             constant-rate dispersion floor and kappa prior weight.
    :active  collection of node ids to update sparsely. When omitted every
             node is updated (dense mode); when given those nodes, any node in
             `obs` (never silently dropped), and their descendant children are
             predicted and learned, with absent children fed zero observations
             so parent child sums stay fresh and match dense blending. The
             zero observations also count toward :obs for descendants, so
             routing uncertainty for a child reflects its parent-scope
             exposure.
    :observation-mode :calendar (default) or :perceptual. In :perceptual mode
             only nodes present in `obs` are learned/advanced/refreshed;
             unobserved descendants are still predicted but do not contribute
             to observed parents' bottom-up blend, and are not fed zero
             observations, preserving calendar bins and parent sums for
             mutually-exclusive scopes.
    :action  optional action index in [0, :action-count) conditioning the
             transition when action conditioning is configured; updates the
             learned per-node/channel action multipliers."
  ([model bin obs] (observe! model bin obs nil))
  ([model ^long bin obs opts]
   (validate-observation! model obs)
   (let [model (ensure-scratch! model)
         cfg (:config model)
         C (long (:channels cfg))
         S (count (:decays cfg))
         sc (* S C)
         nodes (:nodes model)
         mode (or (:observation-mode opts) :calendar)
         _ (when-not (contains? #{:calendar :perceptual} mode)
             (throw (ex-info "lattice observe :observation-mode must be :calendar or :perceptual"
                             {:observation-mode mode})))
         perceptual? (= mode :perceptual)
         active-ids (:active opts)
         unit (double (or (:unit opts) 1.0))
         _ (when-not (and (finite? unit) (pos? unit))
             (throw (ex-info "lattice observe :unit must be a positive finite number"
                             {:unit unit})))
         action (:action opts)
         acount (long (:action-count cfg 0))
         _ (when (some? action)
             (when-not (and (integral? action) (pos? acount)
                            (<= 0 (long action)) (< (long action) acount))
               (throw (ex-info "lattice observe :action out of range or actions disabled"
                               {:action action :action-count acount}))))
         sparse? (or (some? active-ids) perceptual?)
         pure-threshold (long (or (:sparse-pure-threshold cfg) 16))
         active-idxs (observe-active-idxs model
                                          (if (and perceptual? (nil? active-ids))
                                            []
                                            active-ids)
                                          obs)
         m (count active-idxs)
         update-slots (when perceptual?
                        (vec (for [slot (range m)
                                   :let [node (nth nodes (long (nth active-idxs (long slot))))]
                                   :when (contains? obs (:id node))]
                               slot)))
         small? (and sparse? (<= m pure-threshold))
         model (observe-pack-flats! model active-idxs sparse?)
         scratch (:scratch model)
         ys (:ys scratch)
         _ (observe-scatter-ys! model active-idxs obs sparse?)
         rho0 (double (:forget cfg))
         level0 (double (:level-discount cfg))
         w (double (:prior-weight cfg))
         cusum? (boolean (:cusum-enabled cfg))
         cusum-forget (double (:cusum-forget cfg))
         cusum-level (double (:cusum-level-discount cfg))
         calib? (boolean (:calib? cfg))
         cal-K (long (count (:calib-edges cfg)))
         rho-cal (double (:calib-forget cfg))
         pnb? (= :posterior-nb (:forecast-mode cfg))
         cov-config? (boolean (:coverage? cfg))
         cov-nb (long (:cov-bins cfg))
         cov-elo (double (:cov-lo cfg))
         cov-ehi (double (:cov-hi cfg))
         cov-rho (double (:cov-forget cfg))
         disp-min (double (:disp-min cfg))
         disp-max (double (:disp-max cfg))
         disp-rate (double (:disp-rate cfg))
         disp-rate-min (double (:disp-rate-min cfg))
         const-disp? (= :constant-rate (:disp-update cfg))
         blend-rb (double (:blend-forget cfg))
         cal-edges-arr (:cal-edges scratch)
         ^longs cd-ip (:cd-ip scratch)
         ^doubles cd-dp (:cd-dp scratch)
         _ (do (aset cd-ip 0 C)
               (aset cd-ip 1 cal-K)
               (aset cd-ip 2 (if calib? 1 0))
               (aset cd-dp 0 rho-cal)
               (aset cd-dp 1 disp-min)
               (aset cd-dp 2 disp-max)
               (aset cd-dp 3 disp-rate)
               (aset cd-dp 4 disp-rate-min)
               (aset cd-dp 5 unit))
         lctx {:nodes nodes :active-idxs active-idxs :obs obs :ys ys
               :update-slots update-slots :perceptual? perceptual?
               :scratch scratch :small? small? :C C :sc sc
               :ip (:ip scratch) :dp (:dp scratch) :unit unit :calib? calib?
               :cov-config? cov-config? :pnb? pnb? :const-disp? const-disp?
               :cal-edges-arr cal-edges-arr :cd-ip cd-ip :cd-dp cd-dp
               :cov-nb cov-nb :cov-elo cov-elo :cov-ehi cov-ehi
               :cov-rho cov-rho :disp-rate disp-rate :blend-rb blend-rb
               :wu (* w unit) :rho0 rho0 :level0 level0
               :cusum-forget cusum-forget :cusum-level cusum-level}]
     ;; decay regime strength for bins these nodes missed while inactive
     (when cusum?
       (observe-decay-regimes! model active-idxs update-slots bin))
     ;; predictions before update: :lam from predict-all! feeds learning/history;
     ;; calibration/CUSUM use the projected one-step rates issued by
     ;; predict-rates (same cap and recursive blend as forecast/scoring)
     (observe-predict! model active-idxs update-slots sparse? small? obs perceptual?)
     (when (some? action)
       (observe-action-update! model (long action) active-idxs update-slots ys))
     (when cusum?
       (update-cusum! model active-idxs update-slots ys bin small? unit))
     (let [se (observe-learn-sum! lctx)
           n-upd (if update-slots (count update-slots) m)]
       ;; advance histories only after every active node has learned from old ones
       (observe-advance-histories! model active-idxs update-slots ys)
       ;; keep cached packed histories current for updated nodes
       (when sparse?
         (observe-sync-hflat! model active-idxs update-slots))
       ;; refresh only active nodes; decay regime strength after using it and
       ;; record this bin so skipped updates decay lazily
       (observe-refresh-all! model active-idxs update-slots
                             {:small? small? :cusum? cusum? :bin bin})
       (bump-child-coobs! model active-idxs update-slots)
       (finish-observe
        (mark-mode-nodes model active-idxs update-slots perceptual?)
        {:bin bin :unit unit :se se :n-upd n-upd :C C})))))

(defn- project-node
  "Projected [mu-copy alpha-copy] for one node: excitation capped at
  max-branching, excess moved into the baseline."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        k (long (:k node))
        ^longs src (:src node)
        ^doubles alpha (:alpha node)
        ^doubles ybar (:ybar node)
        cap (double (:max-branching cfg))
        mu-c (double-array C)
        alpha-c (double-array alpha)]
    (System/arraycopy ^doubles (:mu node) 0 mu-c 0 C)
    (dotimes [c C]
      (let [total (loop [j 0 acc 0.0]
                    (if (< j k)
                      (let [^doubles sybar (:ybar (nodes (aget src j)))
                            base (+ (* (long c) k sc) (* (long j) sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ base q))
                                                    (aget sybar (mod q C)))))
                                   acc))))
                      acc))
            share (/ total (Math/max 1e-9 (aget ybar c)))]
        (when (> share cap)
          (let [f (/ cap share)
                row (* (long c) k sc)]
            (dotimes [i (* k sc)]
              (aset alpha-c (+ row i) (* f (aget alpha-c (+ row i)))))
            (aset mu-c c (+ (aget mu-c c) (* (- share cap) (aget ybar c))))))))
    [mu-c alpha-c]))

(defn- own-rate-projected
  "Projected own rate of one node for the next bin, from projected [mu alpha]
  and current source histories, clipped at max-growth times its typical rate."
  [model node pair ^long C ^long sc ^double max-growth]
  (let [^doubles mu-c (nth pair 0)
        ^doubles alpha-c (nth pair 1)
        k (long (:k node))
        ^longs src (:src node)
        nodes (:nodes model)
        ^doubles ybar (:ybar node)
        out (double-array C)]
    (dotimes [c C]
      (let [base (* (long c) k sc)
            v (loop [j 0 acc (aget mu-c c)]
                (if (< j k)
                  (let [^doubles sh (:h (nth nodes (aget src j)))
                        off (+ base (* (long j) sc))]
                    (recur (inc j)
                           (loop [q 0 acc acc]
                             (if (< q sc)
                               (recur (inc q) (+ acc (* (aget alpha-c (+ off q)) (aget sh q))))
                               acc))))
                  acc))]
        (aset out c (Math/min (Math/max 0.0 v)
                              (* max-growth (+ 1.0 (aget ybar c)))))))
    out))

(defn- fill-issued!
  "Write projected one-step rates for `idxs` (children-before-parents order,
  including each node's children) into node :calib-pred arrays and
  calib-flat, matching predict-rates without allocating projection copies or
  a result map. Scratch h-flat/ybar-flat must be packed by the caller."
  [model idxs]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        dpar (double-array [(double (:max-growth cfg))
                            (double (:max-branching cfg))])
        scratch (:scratch model)
        ^doubles hf (:h-flat scratch)
        ^doubles yf (:ybar-flat scratch)
        ^doubles cf (:calib-flat scratch)]
    (doseq [i idxs]
      (let [i (long i)
            node (nodes i)
            ^longs ch (:child-idx node)]
        (k/fill-issued! (:calib-pred node) (:mu node) (:alpha node) (:ybar node)
                        (:kappa node) (:loss-own node) (:loss-ch node)
                        hf yf cf (:src node) ch (:child-ones scratch)
                        (long (alength ch)) i
                        (long (:k node)) C sc dpar))))
  nil)

(defn- child-activity-share ^double [^double po ^double co]
  (if (<= po 0.0)
    1.0
    (Math/min 1.0 (Math/max 0.0 (/ co po)))))

(defn- child-activity-weights
  "Per-edge normalized child activity shares for `node`: each child weight is
  clamp(co-observations(parent,child) / observations(parent), 0, 1). Counts
  are per parent-child edge so a shared fine child does not overcount across
  multiple coarse parents. Before any parent observation all weights are 1."
  [node]
  (let [^longs ch (:child-idx node)
        nch (alength ch)]
    (if-not (:perceptual? node)
      [ch (ones nch)]
      (let [po (aget ^doubles (:obs node) 0)
            ^doubles co (:child-coobs node)
            weights (double-array nch)]
        (dotimes [j nch]
          (let [c (if (and (some? co) (< j (alength co)))
                    (aget co j)
                    0.0)]
            (aset weights j (child-activity-share po c))))
        [ch weights]))))

(defn predict-rates
  "Projected one-step-ahead rates for every node, map id -> double-array,
  blending each parent's own rate with kappa * sum of children's rates by
  recent accuracy (children before parents); in perceptual models children
  are weighted by their activity share of parent observations. With `ids`,
  only those nodes and their child closure are evaluated, so sparse streaming
  work does not scan the whole lattice."
  ([model] (predict-rates model nil))
  ([model ids]
   (let [m (ensure-scratch! model)
         cfg (:config m)
         C (long (:channels cfg))
         sc (* (count (:decays cfg)) C)
         nodes (:nodes m)
         n (count nodes)
         index (:index m)
         max-growth (double (:max-growth cfg))
         max-branching (double (:max-branching cfg))
         dpar (double-array [max-growth max-branching])
         scratch (:scratch m)
         wanted (when (some? ids)
                  (loop [xs (seq ids) acc []]
                    (if xs
                      (let [id (first xs)
                            i (or (index id)
                                  (throw (ex-info "predict-rates requested unknown node id"
                                                  {:id id})))]
                        (recur (next xs) (conj acc (long i))))
                      acc)))
         closure
         (if (nil? wanted)
           (:order m)
           (let [^longs seen (:seen-active scratch)
                 ^longs gen-arr (:active-gen scratch)
                 gen (inc (aget gen-arr 0))
                 ^longs stack (:stack scratch)
                 ^longs buf (:active-buf scratch)]
             (aset gen-arr 0 gen)
             (let [top0 (loop [xs (seq wanted) top 0]
                          (if xs
                            (let [i (long (first xs))]
                              (if (= (aget seen i) gen)
                                (recur (next xs) (long top))
                                (do (aset seen i gen)
                                    (aset stack (long top) i)
                                    (recur (next xs) (inc (long top))))))
                            top))]
               (loop [top (long top0) cnt 0]
                 (if (> (long top) 0)
                   (let [top (dec (long top))
                         i (long (aget stack top))
                         _ (aset buf (long cnt) i)
                         ^longs ch (:child-idx (nodes i))
                         nch (alength ch)
                         top2 (loop [j 0 top top]
                                (if (< j nch)
                                  (let [ci (long (aget ch j))]
                                    (if (= (aget seen ci) gen)
                                      (recur (inc j) (long top))
                                      (do (aset seen ci gen)
                                          (aset stack (long top) ci)
                                          (recur (inc j) (inc (long top))))))
                                  top))]
                     (recur (long top2) (inc (long cnt))))
                   (do
                     (k/sort-idxs-by-rank! buf (long cnt) (:rank m))
                     (loop [j 0 acc []]
                       (if (< j cnt)
                         (recur (inc j) (conj acc (aget buf (long j))))
                         acc))))))))
         m (if (nil? wanted)
             (pack-flats! m nil)
             (pack-flats! m closure))
         scratch (:scratch m)
         ^doubles ratesflat (:rates-flat scratch)
         ^doubles hf (:h-flat scratch)
         ^doubles yf (:ybar-flat scratch)]
     (loop [xs (seq closure)]
       (when xs
         (let [i (long (first xs))
               node (nodes i)
               [^longs ch weights] (child-activity-weights node)
               nch (alength ch)]
           (k/rate-node! ratesflat hf yf (:alpha node) (:mu node)
                         (:ybar node) (:kappa node) (:loss-own node)
                         (:loss-ch node) (:src node) ch weights nch i
                         (long (:k node)) C sc dpar)
           (recur (next xs)))))
     (if (nil? wanted)
       (loop [i 0 acc (transient {})]
         (if (< i n)
           (let [a (double-array C)]
             (System/arraycopy ratesflat (* i C) a 0 C)
             (recur (inc i) (assoc! acc (:id (nodes i)) a)))
           (persistent! acc)))
       (loop [xs (seq wanted) acc (transient {})]
         (if xs
           (let [i (long (first xs))
                 a (double-array C)]
             (System/arraycopy ratesflat (* i C) a 0 C)
             (recur (next xs) (assoc! acc (:id (nodes i)) a)))
           (persistent! acc)))))))

(defn emergent-features
  "Features that exist only at a parent (nodes with children), computed from
  the children's current projected rates: per channel :child-sum, :dispersion
  (std across children), :breadth (fraction of children above their own
  typical rate) and :disagreement (dispersion / mean). Returns a map node id ->
  {:child-sum double-array :dispersion .. :breadth .. :disagreement ..} for
  nodes that have children. With `ids`, only computes those parent nodes."
  ([model] (emergent-features model nil))
  ([model ids]
   (let [cfg (:config model)
         C (long (:channels cfg))
         nodes0 (:nodes model)
         index (:index model)
         nodes (if (some? ids)
                 (let [wanted (set ids)
                       idxs (loop [xs wanted acc []]
                              (if (seq xs)
                                (let [id (first xs)
                                      i (get index id)]
                                  (when-not (some? i)
                                    (throw (ex-info "emergent-features requested unknown node ids"
                                                    {:requested (vec wanted)})))
                                  (recur (next xs) (conj acc (long i))))
                                acc))]
                   (mapv (fn [^long i] (nodes0 i)) (sort idxs)))
                 nodes0)
         needed-ids (if (some? ids)
                      (let [extra (loop [ns nodes acc []]
                                    (if (seq ns)
                                      (let [^longs ch (:child-idx (first ns))
                                            nch (alength ch)
                                            acc (loop [j 0 acc acc]
                                                  (if (< j nch)
                                                    (recur (inc j)
                                                           (conj acc (:id (nodes0 (aget ch j)))))
                                                    acc))]
                                        (recur (next ns) acc))
                                      acc))]
                        (vec (distinct (concat ids extra))))
                      nil)
         rates (predict-rates model needed-ids)]
     (into {}
           (for [node nodes
                 :let [^longs ch (:child-idx node)]
                 :when (pos? (alength ch))]
            (let [nch (alength ch)
                  child-rates (object-array nch)
                  child-ybars (object-array nch)]
              (dotimes [j nch]
                (let [cnode (nodes0 (aget ch j))]
                  (aset child-rates j ^doubles (get rates (:id cnode)))
                  (aset child-ybars j ^doubles (:ybar cnode))))
              (let [sums (double-array C) disp (double-array C)
                    breadth (double-array C) disagree (double-array C)]
                (dotimes [c C]
                  (let [mean (/ (loop [j 0 s 0.0]
                                  (if (< j nch)
                                    (recur (inc j)
                                           (+ s (aget ^doubles (aget child-rates j) c)))
                                    s))
                                (double nch))
                        var (loop [j 0 s 0.0]
                              (if (< j nch)
                                (let [d (- (aget ^doubles (aget child-rates j) c) mean)]
                                  (recur (inc j) (+ s (* d d))))
                                (/ s (double nch))))
                        above (loop [j 0 cnt 0]
                                (if (< j nch)
                                  (let [r (aget ^doubles (aget child-rates j) c)
                                        yb (aget ^doubles (aget child-ybars j) c)]
                                    (recur (inc j) (if (> r yb) (inc cnt) cnt)))
                                  cnt))
                        sd (Math/sqrt (Math/max 0.0 var))]
                    (aset sums c (* mean (double nch)))
                    (aset disp c sd)
                    (aset breadth c (/ (double above) (double nch)))
                    (aset disagree c (/ sd (Math/max 1e-9 mean)))))
                [(:id node) {:child-sum sums :dispersion disp :breadth breadth :disagreement disagree}])))))))

(defn node
  "The node map for `id`."
  [model id]
  (get (:nodes model) ((:index model) id)))

(defn- add-parent-source
  "Return `node` with a new :parent source id appended, preserving old
  sufficient statistics and re-normalizing priors for the new source count."
  [model node parent-id]
  (if (some #{parent-id} (:sources node))
    node
    (let [cfg (:config model)
          C (long (:channels cfg))
          S (count (:decays cfg))
          sc (* S C)
          k0 (long (:k node))
          k1 (inc k0)
          old-row (* k0 sc)
          new-row (* k1 sc)
          ^doubles old-alpha (:alpha node)
          ^doubles old-sa (:sa node)
          ^doubles old-ta (:ta node)
          new-alpha (double-array (* C k1 sc))
          new-sa (double-array (* C k1 sc))
          new-prior (double-array (* C k1 sc))
          new-ta (double-array (* C k1 sc))
          ^longs old-src (:src node)
          new-src (long-array k1)]
      (dotimes [c C]
        (System/arraycopy old-alpha (+ (* c old-row)) new-alpha (+ (* c new-row)) old-row)
        (System/arraycopy old-sa (+ (* c old-row)) new-sa (+ (* c new-row)) old-row)
        (System/arraycopy old-ta (+ (* c old-row)) new-ta (+ (* c new-row)) old-row))
      (System/arraycopy old-src 0 new-src 0 (alength old-src))
      (aset new-src k0 (long (get (:index model) parent-id)))
      (let [node' (assoc node
                         :k k1
                         :src new-src
                         :sources (conj (vec (:sources node)) parent-id)
                         :kinds (conj (vec (:kinds node)) :parent)
                         :alpha new-alpha
                         :sa new-sa
                         :prior new-prior
                         :ta new-ta)]
        (fill-prior! node' cfg (:pool model) C S sc)
        node'))))

(defn- id-present? [ids id]
  (loop [i 0 n (count ids)]
    (if (< i n)
      (if (= (nth ids i) id) true (recur (inc i) n))
      false)))

(defn- validate-action ^long [model action]
  (let [A (long (get-in model [:config :action-count] 0))]
    (when-not (pos? A)
      (throw (ex-info "lattice action conditioning is disabled (:action-count 0)"
                      {:action action :action-count A})))
    (when-not (and (integral? action) (<= 0 (long action)) (< (long action) A))
      (throw (ex-info "lattice action out of range"
                      {:action action :action-count A})))
    (long action)))

(defn action-multiplier
  "Learned multiplicative transition effect for node/channel under `action`:
  (action-prior-weight + sum y) / (action-prior-weight + sum base), with
  exponential forgetting. Returns 1.0 before any action-conditioned update."
  [model node-id c action]
  (let [a (validate-action model action)
        C (long (get-in model [:config :channels]))
        c (long c)
        _ (when-not (and (>= c 0) (< c C))
            (throw (ex-info "lattice channel out of range" {:channel c :channels C})))
        i (get (:index model) node-id)
        _ (when-not (some? i)
            (throw (ex-info "unknown lattice node id" {:id node-id})))
        node (nth (:nodes model) (long i))
        ^doubles asum (:action-sum node)
        ^doubles aexp (:action-exp node)
        _ (when-not (and asum aexp)
            (throw (ex-info "node lacks action-conditioned arrays" {:id node-id})))
        off (+ (* a C) c)
        pw (double (:action-prior-weight (:config model)))
        v (/ (+ pw (aget asum off)) (+ pw (aget aexp off)))]
    (if (or (Double/isNaN v) (Double/isInfinite v)) 1.0 (Math/max 0.0 v))))

(defn action-transition
  "Action-conditioned one-step projected rates map id -> double-array:
  base predict-rates multiplied by the learned action multiplier. Does not
  mutate model histories or parameters. Options: :nodes to restrict ids."
  ([model action] (action-transition model action nil))
  ([model action {:keys [nodes] :as opts}]
   (let [a (validate-action model action)
         base (if (some? nodes) (predict-rates model nodes) (predict-rates model))
         C (long (get-in model [:config :channels]))
         nodes-by-id (:nodes model)
         index (:index model)]
     (into {}
           (for [[id ^doubles r] base]
             (let [node (nth nodes-by-id (long (index id)))
                   ^doubles asum (:action-sum node)
                   ^doubles aexp (:action-exp node)
                   pw (double (:action-prior-weight (:config model)))
                   out (double-array C)
                   off (* a C)]
               (dotimes [c C]
                 (let [m (/ (+ pw (aget asum (+ off c)))
                            (+ pw (aget aexp (+ off c))))
                       m (if (or (Double/isNaN m) (Double/isInfinite m))
                           1.0 (Math/max 0.0 m))]
                   (aset out c (* (aget r c) m))))
               [id out]))))))

(defn policy-transition
  "Policy-weighted expected one-step action-conditioned rates (counterfactual
  groundwork): `policy` is a map action -> probability/weight or a vector of
  weights indexed by action. Returns map id -> double-array. Does not mutate
  the model."
  ([model policy] (policy-transition model policy nil))
  ([model policy opts]
   (let [entries
         (cond
           (map? policy)
           (vec (for [[a w] policy]
                  (do
                    (when-not (and (number? w) (finite? w) (>= (double w) 0.0))
                      (throw (ex-info "policy weights must be finite non-negative numbers"
                                      {:action a :weight w})))
                    [(long (validate-action model a)) (double w)])))
           (sequential? policy)
           (vec (map-indexed (fn [i w]
                               (when-not (and (number? w) (finite? w) (>= (double w) 0.0))
                                 (throw (ex-info "policy weights must be finite non-negative numbers"
                                                 {:action i :weight w})))
                               [(long (validate-action model i)) (double w)])
                             policy))
           :else
           (throw (ex-info "policy must be a map action->weight or weight vector"
                           {:policy policy})))
         total (reduce + 0.0 (map second entries))]
     (when-not (and (seq entries) (pos? total))
       (throw (ex-info "policy must have positive total weight" {:policy policy})))
     (let [parts (vec (for [[a w] entries
                            :let [r (action-transition model a opts)
                                  pr (/ w total)]]
                        [pr r]))
           ids (keys (second (first parts)))]
       (into {}
             (for [id ids]
               (let [first-arr ^doubles (get-in (first parts) [1 id])
                     arr (double-array (alength first-arr))]
                 (doseq [[pr rs] parts
                         :let [^doubles rr (get rs id)]]
                   (dotimes [c (alength arr)]
                     (aset arr c (+ (aget arr c) (* (double pr) (aget rr c))))))
                 [id arr])))))))

(defn counterfactual-transitions
  "Map each candidate action in `actions` to its action-conditioned one-step
  rates (no model mutation), for counterfactual comparison under policies."
  ([model actions] (counterfactual-transitions model actions nil))
  ([model actions opts]
   (into {}
         (for [a actions]
           [(long (validate-action model a))
            (action-transition model a opts)]))))

(defn link-child!
  "Declare a parent -> child link in the lattice, adding both the parent's
  child entry and (if missing) the parent as a :parent source of the child.
  Idempotent: an already-linked pair returns the model unchanged without
  rebuilding the topological order. Expands the child's arrays so learned
  weights for old sources survive. Returns the updated model."
  [model parent-id child-id]
  (let [pidx (get (:index model) parent-id)
        cidx (get (:index model) child-id)]
    (when (or (nil? pidx) (nil? cidx))
      (throw (ex-info "link-child! requires existing nodes"
                      {:parent parent-id :child child-id})))
    (when (= pidx cidx)
      (throw (ex-info "a node cannot be its own child" {:id parent-id})))
    (let [nodes (:nodes model)
          pnode (nth nodes pidx)
          cnode (nth nodes cidx)]
      (if (and (id-present? (:parents cnode) parent-id)
               (id-present? (:children pnode) child-id))
        model
        (let [cnode' (if (id-present? (:parents cnode) parent-id)
                       cnode
                       (-> (add-parent-source model cnode parent-id)
                           (update :parents (fn [ps] (conj (vec ps) parent-id)))))
              pnode' (if (id-present? (:children pnode) child-id)
                       pnode
                       (node-with-children
                        pnode (conj (vec (:children pnode)) child-id)
                        (:index model)))
              nodes' (mapv (fn [i nd]
                             (cond
                               (= i pidx) pnode'
                               (= i cidx) cnode'
                               :else nd))
                           (range) nodes)
              model' (-> (apply-order model nodes')
                         (update :struct-gen (fnil inc 0)))]
          (refresh-node! model' cnode')
          model')))))

(defn source-weight
  "Total learned excitation from `source-id` to node `id` on channel pair
  (target-c, source-c), summed over time scales. For inspecting the learned
  interaction graph."
  ^double [model id source-id ^long target-c ^long source-c]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        node (get (:nodes model) ((:index model) id))
        j (.indexOf ^java.util.List (vec (:sources node)) source-id)]
    (if (neg? j)
      0.0
      (let [k (long (:k node))
            ^doubles alpha (:alpha node)]
        (loop [s 0 acc 0.0]
          (if (< s S)
            (recur (inc s)
                   (+ acc (aget alpha (+ (* (long target-c) k sc) (* (long j) sc) (* (long s) C) source-c))))
            acc))))))

(defn regime-flag
  "Last CUSUM alarm bin for node `id` channel `c`, or -1 when none/disabled."
  ^long [model id ^long c]
  (let [nd (get (:nodes model) ((:index model) id))]
    (if-let [flags (:regime-flag nd)]
      (aget ^longs flags c)
      -1)))

(defn- strength-now
  "Regime strength of channel `c` of `node` as the next bin of the model finds
  it. The array has it as of the last bin the node was observed in."
  ^double [model node ^long c]
  (let [strength (aget ^doubles (:regime-strength node) c)]
    (if (pos? strength)
      (noticeable
       (lapsed-strength strength
                        (if-let [lasts (:regime-last node)] (aget ^longs lasts c) -1)
                        (inc (long (:bin model -1)))
                        (double (:cusum-decay (:config model) (:cusum-decay defaults)))))
      0.0)))

(defn regime-strength
  "Current decaying regime adaptation strength for node `id` channel `c`
  in [0,1], or 0.0 when disabled/not adapting."
  ^double [model id ^long c]
  (let [nd (get (:nodes model) ((:index model) id))]
    (if (:regime-strength nd)
      (strength-now model nd c)
      0.0)))

(defn strongest-regime
  "Current regime adaptation strength of `node` in the channel where it is
  strongest, in [0,1], or 0.0 when disabled/not adapting."
  ^double [model node]
  (if-let [rs (:regime-strength node)]
    (let [C (alength ^doubles rs)]
      (loop [c 0 most 0.0]
        (if (< c C)
          (recur (inc c) (max most (strength-now model node c)))
          most)))
    0.0))

(defn regime-active?
  "True when node `id` channel `c` has been observed in a regime window and
  its adaptation strength is still positive."
  [model id ^long c]
  (> (regime-strength model id c) 0.0))

(defn- forecast-one-step
  "One-step Monte Carlo forecast per node: map id -> {:mean [C means]
  :p-any [C P(count>0)] :lo [..] :hi [..]}. The predictive distribution uses
  each node/channel's online quasi-Poisson dispersion learned from outcomes
  against the pre-update point prediction. Integer-valued channels draw
  discrete counts (negative binomial for dispersion > 1, dispersion-scaled
  Poisson with stochastic rounding for dispersion <= 1); channels that have
  observed fractional values draw zero-inflated Gamma with an online
  exceedance calibration table learned from outcomes. With :coverage? true
  (default) :lo/:hi are calibrated 10/90 bounds from the node/channel's
  learned outcome log-residual quantiles around the issued point rate (from
  predict-rates, matching calibration in observe!); with
  :coverage? false they are the sample 10/90 quantiles. Calibration only
  reads realized outcomes and the point prediction, never prior forecast
  samples or intervals. With :samples? true each node map also has :samples,
  a vector of C double arrays of length :sims in draw order (the same draws
  used for the summary); the default false keeps the output unchanged."
  ([model] (forecast-one-step model {}))
  ([model {:keys [sims seed nodes samples? rates] :or {sims 200 seed 1}}]
   (when-not (and (integral? sims) (pos? (long sims)))
     (throw (ex-info "forecast :sims must be a positive integer" {:sims sims})))
   (let [model (ensure-scratch! model)
         scratch (:scratch model)
         cfg (:config model)
         C (long (:channels cfg))
         cal-edges (:cal-edges scratch)
         pav-y (:pav-y scratch)
         pav-w (:pav-w scratch)
         pav-t (:pav-t scratch)
         forecast-nodes
         (if (some? nodes)
           (let [wanted (set nodes)
                 index (:index model)
                 all-nodes (:nodes model)
                 idxs (loop [xs wanted acc []]
                        (if (seq xs)
                          (let [id (first xs)
                                i (get index id)]
                            (when-not (some? i)
                              (throw (ex-info "forecast requested unknown node ids"
                                              {:requested (vec wanted)})))
                            (recur (next xs) (conj acc (long i))))
                          acc))]
             (mapv (fn [^long i] (all-nodes i)) (sort idxs)))
           (:nodes model))
         rates (or rates
                   (if (some? nodes)
                     (predict-rates model (mapv :id forecast-nodes))
                     (predict-rates model)))
         g (m/rng seed)
         sims (long sims)
         u (double (or (:unit model) 1.0))
         dmin (double (:disp-min cfg))
         dmax (double (:disp-max cfg))
         cov? (boolean (:coverage? cfg))
         cov-nb (long (:cov-bins cfg))
         cov-elo (double (:cov-lo cfg))
         cov-ehi (double (:cov-hi cfg))
         cov-qlo (double (:cov-qlo cfg))
         cov-qhi (double (:cov-qhi cfg))
         cov-cmin (double (:cov-min cfg))
         qbuf (double-array 2)
         sample-buf (when-not samples? (double-array sims))]
     (persistent!
      (reduce
       (fn [acc node]
         (let [id (:id node)
               ^doubles lam (get rates id)
               ^doubles frac (:frac node)
               ^doubles disp (:disp node)
               ^doubles hist (:res-hist node)
               ^doubles scales (:res-scale node)
               ^doubles totals (:res-total node)
               samples (when samples? (object-array C))
               means (double-array C)
               p-any (double-array C)
               lo (double-array C)
               hi (double-array C)]
           (dotimes [c C]
             (let [lam-c (Math/max 0.0 (aget lam c))
                   phi (Math/min dmax (Math/max dmin (/ (aget disp c) u)))
                   integer? (< (aget frac c) 0.5)
                   q (if (and (not integer?) (:calib? cfg))
                       (calibrated-p-any node c (raw-p-any lam-c phi) cfg
                                         cal-edges pav-y pav-w pav-t)
                       (if (not integer?) (raw-p-any lam-c phi) 0.0))
                   q (Math/min 0.999999 (Math/max 1e-6 q))
                   arr (if samples? (double-array sims) sample-buf)
                   [mode mean-p shape scale]
                   (if integer?
                     [(if (> phi (+ 1.0 1e-9)) 0 1) 0.0 0.0 0.0]
                     (if (<= lam-c 0.0)
                       [2 0.0 0.0 0.0]
                       (let [mean-p (/ lam-c q)
                             var-p (- (/ (* phi lam-c) q)
                                      (* lam-c lam-c (/ (- 1.0 q) (* q q))))
                             var-p (Math/max (* 1e-8 mean-p mean-p) var-p)]
                         (if (< var-p (* 1e-12 mean-p mean-p))
                           [3 mean-p 0.0 0.0]
                           [2 mean-p
                            (/ (* mean-p mean-p) var-p)
                            (/ var-p mean-p)]))))]
               (k/draw-samples! g arr sims mode lam-c phi q mean-p shape scale)
               (when samples? (aset samples c arr))
               (let [s (loop [k 0 acc 0.0]
                         (if (< k sims) (recur (inc k) (+ acc (aget arr k))) acc))
                     any (loop [k 0 cnt 0]
                           (if (< k sims) (recur (inc k) (if (pos? (aget arr k)) (inc cnt) cnt)) cnt))
                     off (* (long c) cov-nb)
                     sc (aget scales c)
                     tot (aget totals c)]
                 (aset means c (/ s (double sims)))
                 (aset p-any c (/ (double any) (double sims)))
                 (if (and cov? (>= tot cov-cmin))
                   (do
                     (k/hist-bounds! hist off sc tot cov-nb cov-elo cov-ehi cov-qlo cov-qhi qbuf)
                     (let [qlo (aget qbuf 0)
                           qhi (aget qbuf 1)
                           l (Math/max 0.0 (Math/expm1 (+ (Math/log1p lam-c) qlo)))
                           h (Math/max 0.0 (Math/expm1 (+ (Math/log1p lam-c) qhi)))]
                       (aset lo c (Math/min l h))
                       (aset hi c (Math/max l h))))
                   (let [sorted (java.util.Arrays/copyOf arr (int sims))]
                     (java.util.Arrays/sort sorted)
                     (aset lo c (aget sorted (quot sims 10)))
                     (aset hi c (aget sorted (quot (* 9 sims) 10))))))))
           (assoc! acc id
                   (cond-> {:mean means :p-any p-any :lo lo :hi hi}
                     samples? (assoc :samples (vec (map #(aget samples %) (range C))))))))
       (transient {}) forecast-nodes)))))


;; --- multi-step hierarchical forecast (Stage 2 D1) -------------------------------------------

(defn- forecast-select-nodes
  [model nodes]
  (if (some? nodes)
    (let [wanted (set nodes)
          index (:index model)
          all-nodes (:nodes model)
          idxs (loop [xs wanted acc []]
                 (if (seq xs)
                   (let [id (first xs)
                         i (get index id)]
                     (when-not (some? i)
                       (throw (ex-info "forecast requested unknown node ids"
                                       {:requested (vec wanted)})))
                     (recur (next xs) (conj acc (long i))))
                   acc))]
      (mapv (fn [^long i] (all-nodes i)) (sort idxs)))
    (:nodes model)))

(defn- forecast-needed-order
  "Node indices in children-before-parents order needed to simulate
  `forecast-nodes` including their descendant closures and all source
  dependencies (self, parents, neighbors), transitively."
  [model forecast-nodes]
  (let [nodes (:nodes model)
        index (:index model)
        seeds (mapv (fn [node] (long (index (:id node)))) forecast-nodes)
        needed (loop [stack seeds acc #{}]
                 (if (seq stack)
                   (let [i (long (peek stack))
                         st (pop stack)]
                     (if (contains? acc i)
                       (recur st acc)
                       (let [node (nth nodes i)
                             acc (conj acc i)
                             ^longs ch (:child-idx node)
                             ^longs src (:src node)
                             st (loop [j 0 st st]
                                  (if (< j (alength ch))
                                    (recur (inc j) (conj st (long (aget ch j))))
                                    st))
                             st (loop [j 0 st st]
                                  (if (< j (alength src))
                                    (recur (inc j) (conj st (long (aget src j))))
                                    st))]
                         (recur st acc))))
                   acc))]
    (filterv #(contains? needed (long %)) (:order model))))

(defn- sim-node-rate!
  "Projected one-step rate for node `idx` under simulated histories `hs`
  into `rates[idx]`, matching predict-rates projection and bottom-up blend."
  [model idx ^objects hs ^objects rates ^long C ^long sc
   ^double max-growth ^double max-branching]
  (let [nodes (:nodes model)
        node (nth nodes idx)
        ^doubles own-out (aget rates idx)
        k (long (:k node))
        ^longs src (:src node)
        ^doubles alpha (:alpha node)
        ^doubles mu (:mu node)
        ^doubles ybar (:ybar node)
        ^longs ch (:child-idx node)
        nch (alength ch)]
    (dotimes [c C]
      (let [total (loop [j 0 acc 0.0]
                    (if (< j k)
                      (let [^doubles sybar (:ybar (nth nodes (aget src j)))
                            base (+ (* (long c) k sc) (* (long j) sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ base q))
                                                    (aget sybar (mod q C)))))
                                   acc))))
                      acc))
            share (/ total (Math/max 1e-9 (aget ybar c)))
            over? (> share max-branching)
            f (if over? (/ max-branching share) 1.0)
            mu-c (if over?
                   (+ (aget mu c) (* (- share max-branching) (aget ybar c)))
                   (aget mu c))
            own0 (loop [j 0 acc mu-c]
                   (if (< j k)
                     (let [^doubles sh (aget hs (aget src j))
                           off (+ (* (long c) k sc) (* (long j) sc))]
                       (recur (inc j)
                              (loop [q 0 acc acc]
                                (if (< q sc)
                                  (let [fa (* f (aget alpha (+ off q)))]
                                    (recur (inc q)
                                           (+ acc (* fa (aget sh q)))))
                                  acc))))
                     acc))
            growth-cap (* max-growth (+ 1.0 (aget ybar c)))
            own (Math/min (Math/max 0.0 own0) growth-cap)]
        (aset own-out c
              (if (zero? nch)
                own
                (let [cs (loop [j 0 acc 0.0]
                           (if (< j nch)
                             (let [^doubles cr (aget rates (aget ch j))]
                               (recur (inc j) (+ acc (aget cr c))))
                             acc))
                      ^doubles lo (:loss-own node)
                      ^doubles lc (:loss-ch node)
                      ^doubles kp (:kappa node)
                      l1 (aget lo c)
                      l2 (aget lc c)
                      widx (/ l2 (+ l1 l2 1e-12))
                      b (* (aget kp c) cs)
                      v (+ (* widx own) (* (- 1.0 widx) b))]
                  (Math/min (Math/max 0.0 v) growth-cap))))))))

(defn- draw-sim-count
  "One simulated count for node/channel at effective `rate` `lam-c`; the
  stored unit-scaled dispersion is divided by `u` before clamping."
  ^double [model node ^long c ^double lam-c g ^doubles edges ^doubles sy
           ^doubles sw ^longs st ^double u]
  (let [cfg (:config model)
        ^doubles disp (:disp node)
        dmin (double (:disp-min cfg))
        dmax (double (:disp-max cfg))
        phi (Math/min dmax (Math/max dmin (/ (aget disp c) u)))
        integer? (< (aget ^doubles (:frac node) c) 0.5)
        lam-c (Math/max 0.0 lam-c)
        raw-p (raw-p-any lam-c phi)
        q (if (and (not integer?) (:calib? cfg))
            (calibrated-p-any node c raw-p cfg edges sy sw st)
            raw-p)
        q (Math/min 0.999999 (Math/max 1e-6 q))]
    (if integer?
      (if (> phi (+ 1.0 1e-9))
        (m/neg-binomial! g lam-c phi)
        (if (<= lam-c 0.0)
          0.0
          (let [base (double (m/poisson! g lam-c))
                sc (Math/sqrt phi)
                v (Math/max 0.0 (+ lam-c (* sc (- base lam-c))))
                fl (Math/floor v)
                fr (- v fl)]
            (if (> (m/next-double! g) fr) fl (inc fl)))))
      (let [u (m/next-double! g)]
        (if (> u q)
          0.0
          (if (<= lam-c 0.0)
            0.0
            (let [mean-p (/ lam-c q)
                  var-p (- (/ (* phi lam-c) q)
                           (* lam-c lam-c (/ (- 1.0 q) (* q q))))
                  var-p (Math/max (* 1e-8 mean-p mean-p) var-p)]
              (if (< var-p (* 1e-12 mean-p mean-p))
                mean-p
                (let [shape (/ (* mean-p mean-p) var-p)
                      scale (/ var-p mean-p)]
                  (Math/max 0.0 (m/gamma! g shape scale)))))))))))

;; --- forecast-multistep phase helpers ---------------------------------------------------

(defn- validate-shock-bounds!
  [shock-map shock ^double sd ^double vol]
  (when-not (map? shock-map)
    (throw (ex-info "forecast :shock must be a map" {:shock shock})))
  (when-not (and (finite? sd) (>= sd 0.0))
    (throw (ex-info "forecast :shock :sd must be non-negative" {:shock shock-map})))
  (when-not (and (finite? vol) (pos? vol))
    (throw (ex-info "forecast :shock :volume must be positive" {:shock shock-map}))))

(defn- forecast-shock-options [cfg shock]
  (when (and (some? shock) (not (map? shock)))
    (throw (ex-info "forecast :shock must be a map" {:shock shock})))
  (let [shock-map (merge (:shock cfg {:sd 0.0 :volume 20.0})
                         (when (some? shock) shock))
        sd (double (or (:sd shock-map) 0.0))
        vol (double (or (:volume shock-map) 20.0))]
    (validate-shock-bounds! shock-map shock sd vol)
    [sd vol]))

(defn- forecast-level-noise [cfg level-noise]
  (let [ln (double (if (some? level-noise) level-noise (:level-noise cfg)))]
    (when-not (and (finite? ln) (>= ln 0.0))
      (throw (ex-info "forecast :level-noise must be non-negative" {:level-noise ln})))
    ln))

(defn- forecast-noise-options [cfg shock level-noise]
  (let [[shock-sd shock-volume] (forecast-shock-options cfg shock)
        ln (forecast-level-noise cfg level-noise)]
    {:shock-sd shock-sd :shock-volume shock-volume :level-noise ln}))

(defn- forecast-output-idxs [nodes order forecast-nodes]
  (let [output-ids (set (map :id forecast-nodes))]
    (filterv (fn [idx] (contains? output-ids (:id (nth nodes idx)))) order)))

(defn- forecast-copy-node-tables! [ctx ^long idx]
  (let [node (nth (:nodes ctx) idx)
        C (long (:C ctx)) K (long (:K ctx)) u (double (:u ctx))
        b (* idx C) kb (* b K)
        ^doubles dsrc (:disp node) ^doubles dispflat (:dispflat ctx)
        ^doubles fracflat (:fracflat ctx) ^doubles calscale (:calscale ctx)
        ^doubles calnflat (:calnflat ctx) ^doubles calposflat (:calposflat ctx)]
    (dotimes [c C] (aset dispflat (+ b c) (/ (aget dsrc c) u)))
    (System/arraycopy ^doubles (:frac node) 0 fracflat b C)
    (System/arraycopy ^doubles (:cal-scale node) 0 calscale b C)
    (System/arraycopy ^doubles (:cal-n node) 0 calnflat kb (* C K))
    (System/arraycopy ^doubles (:cal-pos node) 0 calposflat kb (* C K))))

(defn- forecast-copy-fast-tables! [ctx]
  (doseq [idx (:order ctx)]
    (forecast-copy-node-tables! ctx (long idx))))

(defn- forecast-pack-node-core! [ctx ^long idx]
  (let [node (nth (:nodes ctx) idx)
        b (* idx (long (:C ctx)))
        C (long (:C ctx))]
    (System/arraycopy ^doubles (:mu node) 0 ^doubles (:muflat ctx) b C)
    (System/arraycopy ^doubles (:kappa node) 0 ^doubles (:kappaflat ctx) b C)
    (System/arraycopy ^doubles (:loss-own node) 0 ^doubles (:loflat ctx) b C)
    (System/arraycopy ^doubles (:loss-ch node) 0 ^doubles (:lcflat ctx) b C)))

(defn- forecast-pack-node-weights! [ctx ^long idx ^longs offs]
  (let [node (nth (:nodes ctx) idx)
        k (long (:k node))
        ^longs src (:src node)
        ^doubles alpha (:alpha node)
        alen (* (long (:C ctx)) k (long (:sc ctx)))
        ao (aget offs 0) so (aget offs 1)]
    (aset ^longs (:alphaoff ctx) idx ao)
    (System/arraycopy alpha 0 ^doubles (:alphaflat ctx) ao alen)
    (aset ^longs (:srcoff ctx) idx so)
    (aset ^longs (:srccnt ctx) idx k)
    (System/arraycopy src 0 ^longs (:srcflat ctx) so k)
    (aset offs 0 (+ ao alen))
    (aset offs 1 (+ so k))))

(defn- forecast-pack-node-children! [ctx ^long idx ^longs offs]
  (let [node (nth (:nodes ctx) idx)
        [^longs ch weights] (child-activity-weights node)
        nch (alength ch)
        co (aget offs 2)]
    (aset ^longs (:choff ctx) idx co)
    (aset ^longs (:chcnt ctx) idx nch)
    (System/arraycopy ch 0 ^longs (:chflat ctx) co nch)
    (System/arraycopy ^doubles weights 0 ^doubles (:wflat ctx) co nch)
    (aset offs 2 (+ co nch))))

(defn- forecast-pack-params! [ctx]
  (let [offs (long-array 3)]
    (doseq [idx (:order ctx)]
      (let [idx (long idx)]
        (forecast-pack-node-core! ctx idx)
        (forecast-pack-node-weights! ctx idx offs)
        (forecast-pack-node-children! ctx idx offs)))))

(defn- forecast-precompute! [ctx]
  (k/rate-step-precompute!
   (:ybarflat ctx) (:muflat ctx) (:loflat ctx) (:lcflat ctx)
   (:alphaflat ctx) (:alphaoff ctx) (:srcflat ctx) (:srcoff ctx)
   (:srccnt ctx) (:order-arr ctx) (long (:norder ctx))
   (:rate-ip ctx) (:rate-dpar ctx) (:mueff ctx) (:gcap ctx)
   (:widxflat ctx) (:omwflat ctx) (:effalpha ctx)))

(defn- forecast-init-node-arrays! [ctx]
  (let [C (long (:C ctx))]
    (doseq [idx (:order ctx)]
      (aset ^objects (:ys ctx) idx (double-array C))
      (aset ^objects (:shocks ctx) idx (double-array C))
      (aset ^objects (:levels ctx) idx (double-array C)))))

(defn- forecast-init-node-totals!
  [ctx ^long idx ^long C ^long sims]
  (let [tot (object-array C)]
    (dotimes [c C] (aset tot c (double-array sims)))
    (aset ^objects (:totals ctx) idx tot)))

(defn- forecast-init-node-paths!
  [ctx ^long idx ^long C ^long sims]
  (let [pp (object-array C)
        len (* sims (long (:horizon ctx)))]
    (dotimes [c C] (aset pp c (double-array len)))
    (aset ^objects (:paths ctx) idx pp)))

(defn- forecast-init-totals! [ctx]
  (let [C (long (:C ctx))
        sims (long (:sims ctx))]
    (doseq [idx (:output-idxs ctx)]
      (forecast-init-node-totals! ctx idx C sims)
      (when (:paths? ctx)
        (forecast-init-node-paths! ctx idx C sims)))))

(defn- forecast-init-path-node! [ctx ^long idx]
  (let [node (nth (:nodes ctx) idx)
        C (long (:C ctx))
        g (:g ctx)
        ^doubles lv (aget ^objects (:levels ctx) idx)
        ^doubles sh (aget ^objects (:shocks ctx) idx)
        ^doubles yb (:ybar node)
        sd-base (double (:shock-sd ctx))
        vol (double (:shock-volume ctx))]
    (dotimes [c C] (aset lv c 0.0))
    (if (pos? sd-base)
      (dotimes [c C]
        (let [sd (* sd-base
                    (Math/sqrt (/ vol (+ vol (Math/max 0.0 (aget yb c))))))]
          (aset sh c (Math/exp (- (* sd (m/normal! g)) (* 0.5 sd sd))))))
      (dotimes [c C] (aset sh c 1.0)))))

(defn- forecast-init-path! [ctx]
  (doseq [idx (:order ctx)]
    (forecast-init-path-node! ctx (long idx))))

(defn- forecast-level-node! [ctx ^long idx]
  (let [^doubles lv (aget ^objects (:levels ctx) idx)
        g (:g ctx)
        step (double (:step ctx))
        C (long (:C ctx))]
    (dotimes [c C]
      (aset lv c (+ (aget lv c) (* step (m/normal! g)))))))

(defn- forecast-level-step! [ctx]
  (when (pos? (double (:level-noise ctx)))
    (doseq [idx (:order ctx)]
      (forecast-level-node! ctx (long idx)))))

(defn- forecast-rate-node! [ctx ^long idx]
  (let [node (nth (:nodes ctx) idx)
        [^longs ch weights] (child-activity-weights node)]
    (k/rate-node! (:ratesflat ctx) (:sim-hf ctx) (:ybarflat ctx)
                  (:alpha node) (:mu node) (:ybar node) (:kappa node)
                  (:loss-own node) (:loss-ch node) (:src node) ch weights
                  (long (alength ch)) idx (long (:k node)) (long (:C ctx))
                  (long (:sc ctx)) (:rate-dpar ctx))))

(defn- forecast-rate-step! [ctx]
  (if (:fast? ctx)
    (k/rate-step-pre! (:ratesflat ctx) (:sim-hf ctx) (:mueff ctx)
                      (:gcap ctx) (:kappaflat ctx) (:widxflat ctx)
                      (:omwflat ctx) (:effalpha ctx) (:alphaoff ctx)
                      (:srcflat ctx) (:srcoff ctx) (:srccnt ctx)
                      (:chflat ctx) (:wflat ctx) (:choff ctx) (:chcnt ctx)
                      (:order-arr ctx) (:rate-ip ctx))
    (doseq [idx (:order ctx)] (forecast-rate-node! ctx (long idx)))))

(defn- forecast-draw-node! [ctx ^long idx ^double half-var]
  (let [node (nth (:nodes ctx) idx)
        ^doubles y (aget ^objects (:ys ctx) idx)
        ^doubles sh (aget ^objects (:shocks ctx) idx)
        ^doubles lv (aget ^objects (:levels ctx) idx)
        g (:g ctx)
        C (long (:C ctx))
        idx-c (* idx C)
        ^doubles ratesflat (:ratesflat ctx)]
    (dotimes [c C]
      (let [lf (if (pos? (double (:level-noise ctx)))
                 (Math/exp (- (aget lv c) half-var))
                 1.0)
            eff (* (aget ratesflat (+ idx-c c)) (aget sh c) lf)]
        (aset y c (draw-sim-count (:model ctx) node c eff g (:edges ctx)
                                  (:sy ctx) (:sw ctx) (:st ctx)
                                  (double (:u ctx))))))))

(defn- forecast-draw-nodes! [ctx ^long t]
  (let [step (double (:step ctx))
        half-var (* 0.5 step step (double (inc t)))]
    (doseq [idx (:order ctx)]
      (forecast-draw-node! ctx (long idx) half-var))))

(defn- forecast-draw-step! [ctx ^long t]
  (if (:fast? ctx)
    (k/draw-step-fast! (:g ctx) (:ratesflat ctx) (:yflat ctx)
                       (:order-arr ctx) (long (count (:order ctx)))
                       (:ip ctx) (:dpar ctx) (:dispflat ctx)
                       (:fracflat ctx) (:calnflat ctx) (:calposflat ctx)
                       (:calscale ctx) (:edges ctx) (:sy ctx) (:sw ctx) (:st ctx))
    (forecast-draw-nodes! ctx t)))

(defn- forecast-history-node! [ctx ^long idx]
  (let [^doubles y (aget ^objects (:ys ctx) idx)
        ^doubles sim-hf (:sim-hf ctx)
        decays (:decays ctx)
        C (long (:C ctx))
        hb (* idx (long (:sc ctx)))]
    (dotimes [sidx (long (:S ctx))]
      (let [d (double (nth decays sidx))
            off (* sidx C)]
        (dotimes [c C]
          (let [hi (+ hb off c)]
            (aset sim-hf hi (+ (* d (aget sim-hf hi))
                               (* (- 1.0 d) (aget y c))))))))))

(defn- forecast-history-step! [ctx]
  (if (:fast? ctx)
    (k/history-step-batch! (:sim-hf ctx) (:yflat ctx) (:order-arr ctx)
                           (long (:norder ctx)) (:hip ctx) (:decays-arr ctx))
    (doseq [idx (:order ctx)] (forecast-history-node! ctx (long idx)))))

(defn- forecast-record-path-fast! [ctx ^long s ^long t]
  (let [C (long (:C ctx))
        yflat (:yflat ctx)
        off (+ (* s (long (:horizon ctx))) t)]
    (doseq [idx (:output-idxs ctx)]
      (let [i (long idx)
            yb (* i C)
            ^objects pp (aget ^objects (:paths ctx) i)]
        (dotimes [c C]
          (aset ^doubles (aget pp c) off (aget ^doubles yflat (+ yb c))))))))

(defn- forecast-accum-fast! [ctx ^long s ^long t]
  (k/accumulate-totals! (:yflat ctx) (:totflat ctx) (:outidxs-arr ctx)
                        (:outslots-arr ctx) (long (count (:output-idxs ctx)))
                        s (long (:C ctx)) (long (:sims ctx)))
  (when (:paths? ctx)
    (forecast-record-path-fast! ctx s t)))

(defn- forecast-accum-node! [ctx ^long idx ^long s ^long t]
  (let [^doubles y (aget ^objects (:ys ctx) idx)
        ^objects tot (aget ^objects (:totals ctx) idx)
        ^objects pp (when (:paths? ctx) (aget ^objects (:paths ctx) idx))
        C (long (:C ctx))
        poff (+ (* s (long (:horizon ctx))) t)]
    (dotimes [c C]
      (let [^doubles ta (aget tot c)]
        (aset ta s (+ (aget ta s) (aget y c)))
        (when pp
          (aset ^doubles (aget pp c) poff (aget y c)))))))

(defn- forecast-accum-nodes! [ctx ^long s ^long t]
  (doseq [idx (:output-idxs ctx)]
    (forecast-accum-node! ctx (long idx) s t)))

(defn- forecast-accumulate-step! [ctx ^long s ^long t]
  (if (:fast? ctx)
    (forecast-accum-fast! ctx s t)
    (forecast-accum-nodes! ctx s t)))

(defn- forecast-simulate-path! [ctx ^long s]
  (let [^doubles base-hf (:base-hf ctx)
        ^doubles sim-hf (:sim-hf ctx)]
    (System/arraycopy base-hf 0 sim-hf 0 (alength base-hf)))
  (when-not (:fast? ctx) (forecast-init-path! ctx))
  (dotimes [t (long (:horizon ctx))]
    (forecast-level-step! ctx)
    (forecast-rate-step! ctx)
    (forecast-draw-step! ctx t)
    (forecast-history-step! ctx)
    (forecast-accumulate-step! ctx s t)))

(defn- forecast-copy-fast-node! [ctx ^long oi]
  (let [idx (long (nth (:output-idxs ctx) oi))
        ^objects tot (aget ^objects (:totals ctx) idx)
        C (long (:C ctx))
        sims (long (:sims ctx))
        ^doubles totflat (:totflat ctx)]
    (dotimes [c C]
      (let [^doubles ta (aget tot c)
            base (+ (* oi C sims) (* c sims))]
        (System/arraycopy totflat base ta 0 sims)))))

(defn- forecast-copy-fast-totals! [ctx]
  (dotimes [oi (count (:output-idxs ctx))]
    (forecast-copy-fast-node! ctx (long oi))))

(defn- forecast-sample-sum ^double [^doubles a ^long sims]
  (loop [k 0 acc 0.0]
    (if (< k sims) (recur (inc k) (+ acc (aget a k))) acc)))

(defn- forecast-sample-any ^long [^doubles a ^long sims]
  (loop [k 0 cnt 0]
    (if (< k sims)
      (recur (inc k) (if (pos? (aget a k)) (inc cnt) cnt))
      cnt)))

(defn- forecast-summary-channel! [tot ^long c ^long sims out]
  (let [^doubles a (aget ^objects tot c)
        ssum (forecast-sample-sum a sims)
        any (forecast-sample-any a sims)
        sorted (java.util.Arrays/copyOf a (int sims))]
    (java.util.Arrays/sort sorted)
    (aset ^doubles (:mean out) c (/ ssum (double sims)))
    (aset ^doubles (:p-any out) c (/ (double any) (double sims)))
    (aset ^doubles (:lo out) c (aget sorted (quot sims 10)))
    (aset ^doubles (:hi out) c (aget sorted (quot (* 9 sims) 10)))))

(defn- forecast-summary-node! [ctx node]
  (let [idx (long ((:index ctx) (:id node)))
        ^objects tot (aget ^objects (:totals ctx) idx)
        ^objects pp (when (:paths? ctx) (aget ^objects (:paths ctx) idx))
        C (long (:C ctx))
        sims (long (:sims ctx))
        out {:mean (double-array C) :p-any (double-array C)
             :lo (double-array C) :hi (double-array C)}]
    (dotimes [c C] (forecast-summary-channel! tot c sims out))
    [(:id node)
     (cond-> out
       (:samples? ctx) (assoc :samples (vec (map #(aget tot %) (range C))))
       (:paths? ctx) (assoc :paths (vec (map #(aget pp %) (range C)))))]))

(defn- forecast-summarize! [ctx]
  (into {}
        (for [node (:forecast-nodes ctx)]
          (forecast-summary-node! ctx node))))

(defn- forecast-multistep
  [model {:keys [sims seed samples? horizon paths? shock level-noise]
          requested-nodes :nodes
          :or {sims 200 seed 1 horizon 1}}]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        index (:index model)
        n (count nodes)
        forecast-nodes (forecast-select-nodes model requested-nodes)
        order (forecast-needed-order model forecast-nodes)
        sims (long sims)
        horizon (long horizon)
        noise (forecast-noise-options cfg shock level-noise)
        shock-sd-base (double (:shock-sd noise))
        shock-volume (double (:shock-volume noise))
        level-noise (double (:level-noise noise))
        max-growth (double (:max-growth cfg))
        max-branching (double (:max-branching cfg))
        u (double (or (:unit model) 1.0))
        decays (:decays cfg)
        output-idxs (forecast-output-idxs nodes order forecast-nodes)
        fast? (and (zero? shock-sd-base) (zero? level-noise))
        K (count (:calib-edges cfg))
        dmin (double (:disp-min cfg))
        dmax (double (:disp-max cfg))
        shrink (double (:calib-shrink cfg))
        order-arr (when fast? (long-array order))
        edges (double-array (map double (:calib-edges cfg)))
        dispflat (when fast? (double-array (* n C)))
        fracflat (when fast? (double-array (* n C)))
        calscale (when fast? (double-array (* n C)))
        calnflat (when fast? (double-array (* n C K)))
        calposflat (when fast? (double-array (* n C K)))
        fast-ctx {:nodes nodes :order order :C C :K K :u u :n n
                  :dispflat dispflat :fracflat fracflat :calscale calscale
                  :calnflat calnflat :calposflat calposflat}
        _ (when fast? (forecast-copy-fast-tables! fast-ctx))
        ip (when fast? (long-array [C K (count order) (if (:calib? cfg) 1 0)]))
        dpar (when fast? (double-array [shrink dmin dmax]))
        sy (double-array K)
        sw (double-array K)
        st (long-array K)
        m (-> model ensure-scratch! (pack-flats! order))
        scratch (:scratch m)
        ^doubles base-hf (:h-flat scratch)
        ^doubles ybarflat (:ybar-flat scratch)
        ^doubles ratesflat (:rates-flat scratch)
        sim-hf (double-array (alength base-hf))
        yflat (when fast? (double-array (* n C)))
        norder (count order)
        total-alpha (if fast?
                      (long (reduce + 0 (for [idx order]
                                          (* C (long (:k (nodes (long idx)))) sc))))
                      0)
        total-src (if fast?
                    (long (reduce + 0 (for [idx order] (long (:k (nodes (long idx)))))))
                    0)
        total-ch (if fast?
                   (long (reduce + 0 (for [idx order]
                                       (alength ^longs (:child-idx (nodes (long idx)))))))
                   0)
        muflat (when fast? (double-array (* n C)))
        kappaflat (when fast? (double-array (* n C)))
        loflat (when fast? (double-array (* n C)))
        lcflat (when fast? (double-array (* n C)))
        alphaflat (when fast? (double-array total-alpha))
        alphaoff (when fast? (long-array n))
        srcflat (when fast? (long-array total-src))
        srcoff (when fast? (long-array n))
        srccnt (when fast? (long-array n))
        chflat (when fast? (long-array total-ch))
        wflat (when fast? (double-array total-ch))
        choff (when fast? (long-array n))
        chcnt (when fast? (long-array n))
        rate-ip (when fast? (long-array [C sc norder]))
        rate-dpar (double-array [max-growth max-branching])
        mueff (when fast? (double-array (* n C)))
        gcap (when fast? (double-array (* n C)))
        widxflat (when fast? (double-array (* n C)))
        omwflat (when fast? (double-array (* n C)))
        effalpha (when fast? (double-array total-alpha))
        hip (when fast? (long-array [S C sc]))
        decays-arr (when fast? (double-array (map double decays)))
        totflat (when fast? (double-array (* (count output-idxs) C sims)))
        outidxs-arr (when fast? (long-array output-idxs))
        outslots-arr (when fast? (long-array (range (count output-idxs))))
        ys (when-not fast? (object-array n))
        shocks (when-not fast? (object-array n))
        levels (when-not fast? (object-array n))
        totals (object-array n)
        paths (when paths? (object-array n))
        g (m/rng seed)
        step (/ level-noise (Math/sqrt 52.0))
        ctx {:model m :C C :S S :sc sc :nodes nodes :index index
             :forecast-nodes forecast-nodes :order order :order-arr order-arr
             :sims sims :horizon horizon :samples? (boolean samples?)
             :paths? (boolean paths?) :fast? fast? :u u :K K
             :decays decays :edges edges :ip ip
             :dpar dpar :sy sy :sw sw :st st :base-hf base-hf
             :ybarflat ybarflat :ratesflat ratesflat :sim-hf sim-hf
             :yflat yflat :norder norder :muflat muflat :kappaflat kappaflat
             :loflat loflat :lcflat lcflat :alphaflat alphaflat
             :alphaoff alphaoff :srcflat srcflat :srcoff srcoff :srccnt srccnt
             :chflat chflat :wflat wflat :choff choff :chcnt chcnt :rate-ip rate-ip
             :rate-dpar rate-dpar :mueff mueff :gcap gcap :widxflat widxflat
             :omwflat omwflat :effalpha effalpha :dispflat dispflat
             :fracflat fracflat :calscale calscale :calnflat calnflat
             :calposflat calposflat :hip hip :decays-arr decays-arr
             :totflat totflat :outidxs-arr outidxs-arr
             :outslots-arr outslots-arr :output-idxs output-idxs :ys ys
             :shocks shocks :levels levels :totals totals :paths paths :g g
             :step step :level-noise level-noise :shock-sd shock-sd-base
             :shock-volume shock-volume :max-growth max-growth
             :max-branching max-branching}]
    (when fast?
      (forecast-pack-params! ctx)
      (forecast-precompute! ctx))
    (when-not fast? (forecast-init-node-arrays! ctx))
    (forecast-init-totals! ctx)
    (dotimes [s sims]
      (forecast-simulate-path! ctx s))
    (when fast?
      (forecast-copy-fast-totals! ctx))
    (forecast-summarize! ctx)))

(def ^:private forecast-sim-chunks 8)

(def ^:private forecast-parallel-min-work
  "Node-bin-simulation work below which a forecast runs inline: tiny
  forecasts should not pay pool or thread overhead."
  100000)

(defn- validate-forecast-workers!
  [raw]
  (when (some? raw)
    (when-not (and (integral? raw) (pos? (long raw)))
      (throw (ex-info "forecast :workers must be a positive integer"
                      {:workers raw}))))
  raw)

(defn- active-forecast-chunks
  "Number of non-empty deterministic sim chunks for `sims`."
  ^long [^long sims]
  (count (filter (fn [chunk]
                   (< (quot (* (long chunk) sims) forecast-sim-chunks)
                      (quot (* (long (inc chunk)) sims) forecast-sim-chunks)))
                 (range forecast-sim-chunks))))
(defn- pnb-posterior-shapes
  ^doubles [node ^long sc ^double w ^double u ^long C]
  (let [^longs src (:src node)
        k (alength src)
        ksc (* k sc)
        ^doubles prior (:prior node)
        ^doubles sa (:sa node)
        ^doubles ybar (:ybar node)
        ^doubles smu (:smu node)
        ^doubles disp (:disp node)
        ^doubles mu-share (:mu-share node)
        out (double-array (+ C (* C k)))]
    (dotimes [c C]
      (let [yb (aget ybar c)
            d (Math/max u (aget disp c))]
        (aset out c (/ (+ (* (aget mu-share c) yb w) (aget smu c)) d))
        (dotimes [j k]
          (let [base (+ (* c ksc) (* j sc))]
            (aset out (+ C (* c k) j)
                  (/ (loop [q 0 acc 0.0]
                       (if (< q sc)
                         (recur (inc q) (+ acc (* (aget prior (+ base q)) yb w)
                                            (aget sa (+ base q))))
                         acc))
                     d))))))
    out))

(defn- pnb-block-shares
  ^doubles [node src-ybars ^long sc ^long C]
  (let [k (count (:sources node))
        ^doubles alpha (:alpha node)
        ^doubles ybar (:ybar node)
        out (double-array (* C k))]
    (dotimes [c C]
      (dotimes [j k]
        (let [^doubles sy (nth src-ybars j)
              base (+ (* c k sc) (* j sc))]
          (aset out (+ (* c k) j)
                (/ (loop [q 0 acc 0.0]
                     (if (< q sc)
                       (recur (inc q) (+ acc (* (aget alpha (+ base q))
                                                 (aget sy (rem q C)))))
                       acc))
                   (Math/max 1e-9 (aget ybar c)))))))
    out))

(defn- pnb-stable-params
  "Clone and project parameters only for `needed` node indices; nodes outside
  a sparse request keep their original maps so the whole lattice is not
  copied and simulated."
  [model needed]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        cap (double (:max-branching cfg))
        orig (:nodes model)
        n (count orig)
        arr (object-array n)
        shares (double-array C)]
    (dotimes [i n] (aset arr i (nth orig i)))
    (doseq [idx needed]
      (let [i (long idx)
            node (nth orig i)
            k (long (:k node))
            ^longs src (:src node)
            alpha (aclone ^doubles (:alpha node))
            mu (aclone ^doubles (:mu node))
            ^doubles ybar (:ybar node)]
        ;; excitation shares at typical rates
        (dotimes [c C]
          (let [total (loop [j 0 acc 0.0]
                        (if (< j k)
                          (let [^doubles sy (:ybar (nth orig (aget src j)))
                                base (+ (* c k sc) (* j sc))]
                            (recur (inc j)
                                   (loop [q 0 acc acc]
                                     (if (< q sc)
                                       (recur (inc q)
                                              (+ acc (* (aget alpha (+ base q))
                                                        (aget sy (rem q C)))))
                                       acc))))
                          acc))]
            (aset shares c (/ total (Math/max 1e-9 (aget ybar c))))))
        (dotimes [c C]
          (let [t (aget shares c)]
            (when (> t cap)
              (let [f (/ cap t)
                    off (* c k sc)]
                (dotimes [i (* k sc)]
                  (aset alpha (+ off i) (* f (aget alpha (+ off i)))))
                (aset mu c (+ (aget mu c) (* (- t cap) (aget ybar c))))))))
        (aset arr i (assoc node :alpha alpha :mu mu))))
    (assoc model :nodes (vec arr))))

(defn- pnb-shock-sd ^double [^double s ^double v0 ^double raw]
  (* s (Math/sqrt (/ v0 (+ v0 (Math/max 0.0 raw))))))

(defn- forecast-posterior-nb
  "Posterior-predictive forecast sampler: stable-parameter projection,
  posterior parameter draws, exposure-scaled negative-binomial count draws
  for integer channels and zero-inflated Gamma draws (using learned
  exceedance calibration) for fractional channels, persistent volume-faded
  shocks (including learned shock scales forwarded through :spread), level
  walk, fixed chunk RNG streams, and coherent bottom-up totals for kinds in
  :bottom-up. Sparse :nodes requests simulate only their needed closure in
  forecast-needed-order instead of the whole lattice. Returns the same
  per-id summary map as the holon forecast path."
  [model {:keys [sims seed samples? horizon paths? shock level-noise workers]
          requested-nodes :nodes forecast-spread :spread
          forecast-channels :channel-names
          :or {sims 200 seed 1 horizon 1}}]
  (let [cfg (:config model)
        noise (forecast-noise-options cfg shock level-noise)
        shock-sd-base (double (:shock-sd noise))
        shock-volume (double (:shock-volume noise))
        level-noise (double (:level-noise noise))
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        horizon (long horizon)
        sims (long sims)
        seed (long seed)
        forecast-nodes (forecast-select-nodes model requested-nodes)
        order-idxs (forecast-needed-order model forecast-nodes)
        n (count (:nodes model))
        norder (count order-idxs)
        stable (pnb-stable-params model order-idxs)
        nodes (:nodes stable)
        requested-workers (validate-forecast-workers! (or workers (:workers cfg)))
        active-chunks (active-forecast-chunks sims)
        work (* (long sims) (long horizon) (long norder))
        forecast-workers (if (< work (long forecast-parallel-min-work))
                           1
                           (parallel/resolve-workers requested-workers
                                                     (long active-chunks)))
        u (double (or (:unit stable) 1.0))
        uncertain? (boolean (:param-uncertainty cfg))
        w-prior (double (:prior-weight cfg))
        cap (double (:max-branching cfg))
        max-growth (double (:max-growth cfg))
        decays (:decays cfg)
        step (/ level-noise (Math/sqrt 52.0))
        K (count (:calib-edges cfg))
        edges (double-array (map double (:calib-edges cfg)))
        nslots (* norder C)
        idx->slot (long-array n)
        _ (dotimes [i n] (aset idx->slot i -1))
        _ (dotimes [slot norder]
            (aset idx->slot (long (nth order-idxs slot)) slot))
        total-alpha (long (reduce + 0 (for [idx order-idxs]
                                        (* C (long (:k (nth nodes (long idx)))) sc))))
        total-src (long (reduce + 0 (for [idx order-idxs]
                                      (long (:k (nth nodes (long idx)))))))
        total-ch (long (reduce + 0 (for [idx order-idxs]
                                     (alength ^longs (:child-idx (nth nodes (long idx)))))))
        wflat (double-array total-ch)
        mu-base 0 kappa-base nslots lo-base (* 2 nslots) lc-base (* 3 nslots)
        ybar-base (* 4 nslots) disp-base (* 5 nslots) frac-base (* 6 nslots)
        shock-sd-layer (* 7 nslots)
        pflat (double-array (* 8 nslots))
        alphaflat (double-array total-alpha)
        lflat (long-array (+ (* 7 norder) total-src total-ch))
        calnflat (double-array (* nslots K))
        calposflat (double-array (* nslots K))
        calscale (double-array nslots)
        base-hf (double-array (* norder sc))
        shapes-by-slot (when uncertain?
                         (mapv (fn [slot]
                                 (let [node (nth nodes (long (nth order-idxs slot)))]
                                   (pnb-posterior-shapes node sc w-prior u C)))
                               (range norder)))
        bshares-by-slot (when uncertain?
                          (mapv (fn [slot]
                                  (let [node (nth nodes (long (nth order-idxs slot)))]
                                    (pnb-block-shares
                                     node
                                     (mapv #(:ybar (nth nodes %)) (:src node))
                                     sc C)))
                                (range norder)))
        total-shapes (long (reduce + 0 (map #(alength ^doubles %) shapes-by-slot)))
        total-bshares (long (reduce + 0 (map #(alength ^doubles %) bshares-by-slot)))
        auxflat (double-array (+ total-shapes total-bshares))
        _ (when uncertain?
            (loop [slot 0 sh 0 bs 0]
              (when (< slot norder)
                (let [^doubles shp (nth shapes-by-slot slot)
                      ^doubles bsh (nth bshares-by-slot slot)]
                  (aset lflat (+ (* 5 norder) slot) sh)
                  (aset lflat (+ (* 6 norder) slot) bs)
                  (System/arraycopy shp 0 auxflat sh (alength shp))
                  (System/arraycopy bsh 0 auxflat (+ total-shapes bs) (alength bsh))
                  (recur (inc slot) (+ sh (alength shp)) (+ bs (alength bsh)))))))
        spread (merge (:spread cfg) (or forecast-spread {}))
        channel-names (or forecast-channels (:channel-names cfg))
        any-shock? (volatile! false)
        _ (dotimes [slot norder]
            (let [node (nth nodes (long (nth order-idxs slot)))
                  ^doubles yb (:ybar node)
                  kind (:kind node)]
              (dotimes [c C]
                (let [ch (if (and channel-names (< c (count channel-names)))
                           (nth channel-names c)
                           (keyword (str "ch" c)))
                      s (hcal/shock-scale spread kind ch shock-sd-base)
                      sd (pnb-shock-sd (double s) shock-volume (/ (aget yb c) u))]
                  (when (pos? sd) (vreset! any-shock? true))
                  (aset pflat (+ shock-sd-layer (* slot C) c) sd)))))
        _ (loop [slot 0 ao 0 so 0 co 0]
            (when (< slot norder)
              (let [idx (long (nth order-idxs slot))
                    node (nth nodes idx)
                    cb (* slot C)
                    k (long (:k node))
                    ^longs src (:src node)
                    [^longs ch chw] (child-activity-weights node)
                    nch (alength ch)
                    alen (* C k sc)
                    ^doubles alpha (:alpha node)]
                (System/arraycopy ^doubles (:mu node) 0 pflat (+ mu-base cb) C)
                (System/arraycopy ^doubles (:kappa node) 0 pflat (+ kappa-base cb) C)
                (System/arraycopy ^doubles (:loss-own node) 0 pflat (+ lo-base cb) C)
                (System/arraycopy ^doubles (:loss-ch node) 0 pflat (+ lc-base cb) C)
                (System/arraycopy ^doubles (:ybar node) 0 pflat (+ ybar-base cb) C)
                (System/arraycopy ^doubles (:disp node) 0 pflat (+ disp-base cb) C)
                (System/arraycopy ^doubles (:frac node) 0 pflat (+ frac-base cb) C)
                (System/arraycopy ^doubles (:cal-n node) 0 calnflat (* cb K) (* C K))
                (System/arraycopy ^doubles (:cal-pos node) 0 calposflat (* cb K) (* C K))
                (System/arraycopy ^doubles (:cal-scale node) 0 calscale cb C)
                (System/arraycopy ^doubles (:h node) 0 base-hf (* slot sc) sc)
                (System/arraycopy alpha 0 alphaflat ao alen)
                (aset lflat slot ao)
                (aset lflat (+ norder slot) so)
                (aset lflat (+ (* 2 norder) slot) k)
                (aset lflat (+ (* 3 norder) slot) co)
                (aset lflat (+ (* 4 norder) slot) nch)
                (dotimes [j k]
                  (let [srcslot (aget idx->slot (long (aget src j)))]
                    (aset lflat (+ (* 7 norder) so j) srcslot)))
                (dotimes [j nch]
                  (let [cslot (aget idx->slot (long (aget ch j)))]
                    (aset lflat (+ (* 7 norder) total-src co j) cslot)
                    (aset wflat (+ co j) (aget ^doubles chw j))))
                (recur (inc slot) (+ ao alen) (+ so k) (+ co nch)))))
        stride (* horizon C)
        tot-slot (* sims C)
        path-slot (* sims stride)
        totalsflat (double-array (* norder tot-slot))
        pathsflat (if paths? (double-array (* norder path-slot)) (double-array 0))
        ip (long-array [C sc S norder sims horizon 0 0
                        (if (:calib? cfg) 1 0)
                        (if uncertain? 1 0)
                        (if @any-shock? 1 0)
                        (if paths? 1 0)
                        K total-src total-shapes total-bshares])
        dpar (double-array [u max-growth step (double (:calib-shrink cfg)) cap])
        decays-arr (double-array (map double decays))
        run-chunk
        (fn [chunk]
          (let [from (quot (* chunk sims) forecast-sim-chunks)
                to (quot (* (inc chunk) sims) forecast-sim-chunks)]
            (when (< from to)
              (let [g (m/rng (+ (* 7919 seed) chunk))
                    gs (m/rng (+ (* 7919 seed) chunk 104729))
                    sim-hf (double-array (* norder sc))
                    stateflat (double-array (* 3 nslots))
                    factors (double-array (if uncertain? total-shapes 0))
                    chip (aclone ip)]
                (aset chip 6 from)
                (aset chip 7 to)
                (k/pnb-run-chunk! g gs base-hf sim-hf stateflat pflat alphaflat
                                  calnflat calposflat calscale auxflat factors
                                  lflat wflat decays-arr edges totalsflat pathsflat
                                  chip dpar)))))]
    (parallel/run-chunks forecast-sim-chunks (long forecast-workers) run-chunk)
    ;; coherent bottom-up: a node whose kind is in :bottom-up forecasts the
    ;; sum of its children's simulated totals
    (let [kinds (set (:bottom-up cfg))]
      (when (seq kinds)
        (dotimes [slot norder]
          (let [node (nth nodes (long (nth order-idxs slot)))
                [^longs ch chw] (child-activity-weights node)
                nch (alength ch)]
            (when (and (contains? kinds (:kind node)) (pos? nch))
              (let [tb (* slot tot-slot)
                    pb (* slot path-slot)]
                (dotimes [x tot-slot] (aset totalsflat (+ tb x) 0.0))
                (dotimes [j nch]
                  (let [cslot (aget idx->slot (long (aget ch j)))
                        cb (* cslot tot-slot)
                        w (aget ^doubles chw j)]
                    (dotimes [x tot-slot]
                      (aset totalsflat (+ tb x)
                            (+ (aget totalsflat (+ tb x))
                               (* w (aget totalsflat (+ cb x))))))))
                (when paths?
                  (dotimes [x path-slot] (aset pathsflat (+ pb x) 0.0))
                  (dotimes [j nch]
                    (let [cslot (aget idx->slot (long (aget ch j)))
                          cb (* cslot path-slot)
                          w (aget ^doubles chw j)]
                      (dotimes [x path-slot]
                        (aset pathsflat (+ pb x)
                              (+ (aget pathsflat (+ pb x))
                                 (* w (aget pathsflat (+ cb x))))))))))))))
    (let [cov? (boolean (:coverage? cfg))
          cov-nb (long (:cov-bins cfg))
          cov-elo (double (:cov-lo cfg))
          cov-ehi (double (:cov-hi cfg))
          cov-qlo (double (:cov-qlo cfg))
          cov-qhi (double (:cov-qhi cfg))
          cov-cmin (double (:cov-min cfg))
          bu-kinds (set (:bottom-up cfg))
          index (:index stable)]
      (into {}
            (for [node forecast-nodes]
              (let [idx (long (index (:id node)))
                    slot (long (aget idx->slot idx))
                    tb (* slot tot-slot)
                    pb (* slot path-slot)
                    ^longs ch (:child-idx node)
                    bu-parent? (and (contains? bu-kinds (:kind node))
                                    (some? ch) (pos? (alength ch)))
                    ^doubles frac (:frac node)
                    ^doubles res-total (:res-total node)
                    ^doubles res-hist (:res-hist node)
                    ^doubles res-scale (:res-scale node)
                    means (double-array C)
                    p-any (double-array C)
                    lo (double-array C)
                    hi (double-array C)
                    samples (when samples? (object-array C))
                    paths-out (when paths? (object-array C))]
                (dotimes [c C]
                  (let [a (double-array sims)]
                    (dotimes [s sims]
                      (aset a s (aget totalsflat (+ tb (* s C) c))))
                    (let [ssum (loop [k 0 acc 0.0]
                                 (if (< k sims)
                                   (recur (inc k) (+ acc (aget a k)))
                                   acc))
                          any (loop [k 0 cnt 0]
                                (if (< k sims)
                                  (recur (inc k)
                                         (if (pos? (aget a k)) (inc cnt) cnt))
                                  cnt))
                          sorted (java.util.Arrays/copyOf a (int sims))]
                      (java.util.Arrays/sort sorted)
                      (let [mean-c (/ ssum (double sims))]
                        (aset means c mean-c)
                        (aset p-any c (/ (double any) (double sims)))
                        (let [rt (aget res-total c)
                              use-hist? (and cov?
                                             (= horizon 1)
                                             (> (aget frac c) 0.5)
                                             (>= rt cov-cmin)
                                             (>= rt 1e-9)
                                             (not bu-parent?))
                              qlo (when use-hist?
                                    (hist-quantile res-hist (* c cov-nb)
                                                   (aget res-scale c) rt
                                                   cov-nb cov-elo cov-ehi cov-qlo))
                              qhi (when use-hist?
                                    (hist-quantile res-hist (* c cov-nb)
                                                   (aget res-scale c) rt
                                                   cov-nb cov-elo cov-ehi cov-qhi))]
                          (if (and use-hist? (finite? qlo) (finite? qhi))
                            (let [l (Math/max 0.0 (Math/expm1 (+ (Math/log1p (Math/max 0.0 mean-c)) qlo)))
                                  h (Math/max 0.0 (Math/expm1 (+ (Math/log1p (Math/max 0.0 mean-c)) qhi)))]
                              (aset lo c (Math/min l h))
                              (aset hi c (Math/max l h)))
                            (do
                              (aset lo c (aget sorted (quot sims 10)))
                              (aset hi c (aget sorted (quot (* 9 sims) 10)))))))
                      (when samples? (aset samples c a))
                      (when paths?
                        (let [pout (double-array (* sims horizon))]
                          (dotimes [s sims]
                            (dotimes [t horizon]
                              (aset pout (+ (* s horizon) t)
                                    (aget pathsflat (+ pb (* s stride) (* t C) c)))))
                          (aset paths-out c pout))))))
                [(:id node)
                 (cond-> {:mean means :p-any p-any :lo lo :hi hi}
                   samples? (assoc :samples (vec (seq samples)))
                   paths? (assoc :paths (vec (seq paths-out))))])))))))

(defn forecast
  "Monte Carlo forecast per node: map id -> {:mean [C means] :p-any [C
  P(count>0)] :lo [..] :hi [..]}. With horizon 1 (default) and no optional
  shock/level noise/paths, this is the one-step forecast unchanged. With
  :horizon h > 1, simulates h bins forward per path from the current state:
  histories/baseline/excitation propagate per path, bottom-up child blends
  use the same projection/max-branching rules, draws use the node/channel
  dispersion and fractional exceedance calibration, and optional
  :shock {:sd .. :volume ..} (persistent mean-one lognormal multiplier per
  path/node/channel, volume-faded) and :level-noise (mean-one lognormal
  random walk with 52-bin sd; defaults from config, both off by default)
  widen paths. Summaries are over period totals (sum over h bins): :samples
  when true are period-total draws per simulation (C arrays of length sims),
  and :paths when true are per-bin draws per simulation (C arrays of length
  sims*horizon, indexed (+ (* s horizon) t)); summing each path's bins equals
  the totals sample. Default :shock in config is off ({:sd 0 :volume 20}),
  :level-noise 0."
  ([model] (forecast model {}))
  ([model {:keys [sims seed nodes samples? horizon paths? shock level-noise action]
           :or {sims 200 seed 1 horizon 1} :as opts}]
   (when-not (and (integral? sims) (pos? (long sims)))
     (throw (ex-info "forecast :sims must be a positive integer" {:sims sims})))
   (when-not (and (integral? horizon) (pos? (long horizon)))
     (throw (ex-info "forecast :horizon must be a positive integer" {:horizon horizon})))
   (cond
     (some? action)
     (do
       (validate-action model action)
       (when-not (and (= 1 (long horizon)) (not paths?))
         (throw (ex-info "action-conditioned forecast supports horizon 1 without :paths"
                         {:action action :horizon horizon :paths? paths?})))
       (let [rates (action-transition model action {:nodes nodes})]
         (forecast-one-step model (assoc opts :rates rates))))
     (= :posterior-nb (:forecast-mode (:config model)))
     (forecast-posterior-nb model opts)
     :else
     (let [cfg (:config model)
         _ (when (and (some? shock) (not (map? shock)))
             (throw (ex-info "forecast :shock must be a map" {:shock shock})))
         shock-map (merge (:shock cfg {:sd 0.0 :volume 20.0})
                          (when (some? shock) shock))
         shock-sd (double (or (:sd shock-map) 0.0))
         shock-volume (double (or (:volume shock-map) 20.0))
         _ (when-not (and (finite? shock-sd) (>= shock-sd 0.0))
             (throw (ex-info "forecast :shock :sd must be non-negative" {:shock shock-map})))
         _ (when-not (and (finite? shock-volume) (pos? shock-volume))
             (throw (ex-info "forecast :shock :volume must be positive" {:shock shock-map})))
         level-noise (double (if (some? level-noise) level-noise (:level-noise cfg)))
         _ (when-not (and (finite? level-noise) (>= level-noise 0.0))
             (throw (ex-info "forecast :level-noise must be non-negative" {:level-noise level-noise})))
         paths? (boolean paths?)]
     (if (and (= 1 (long horizon)) (not paths?)
              (zero? shock-sd) (zero? level-noise))
       (forecast-one-step model opts)
       (forecast-multistep model (assoc opts :horizon (long horizon))))))))


;; --- partial pooling and restructure (Stage 2 D2) -------------------------------------------

(def ^:private pool-prior-weight 1.0)

(defn learn-pool
  "Empirical-Bayes priors learned from every node's posterior: per node kind
  and channel the baseline share of its typical rate, and per [kind
  source-kind] the source share by target channel, time scale and source
  channel. Quiet nodes (no typical rate) contribute nothing; each node is
  weighted by data over prior; hand-set shares count as
  `pool-prior-weight` evidence."
  [model]
  (let [cfg (:config model)
        nodes (:nodes model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        w (double (:prior-weight cfg))
        mu-acc (java.util.HashMap.)
        sh-acc (java.util.HashMap.)
        acc! (fn [^java.util.HashMap m k n]
               (or (.get m k)
                   (let [v [(double-array n) (double-array n)]]
                     (.put m k v) v)))]
    (doseq [node nodes]
      (let [kind (:kind node)
            ^doubles ybar (:ybar node)
            ^doubles mu (:mu node)
            ^doubles tmu (:tmu node)
            ^doubles alpha (:alpha node)
            ^doubles ta (:ta node)
            ^longs src (:src node)
            k (long (:k node))
            ksc (* k sc)
            kinds (:kinds node)
            positive? (loop [c 0 pos false]
                        (if (< c C)
                          (recur (inc c) (or pos (> (aget ybar c) 1e-9)))
                          pos))]
        (when positive?
          (let [[^doubles msum ^doubles mwt] (acc! mu-acc kind C)
                ^objects ssums (object-array k)
                ^objects swts (object-array k)
                ^objects sybars (object-array k)]
            (dotimes [j k]
              (let [[^doubles ssum ^doubles swt]
                    (acc! sh-acc [kind (nth kinds j)] (* C sc))]
                (aset ssums j ssum)
                (aset swts j swt)
                (aset sybars j (:ybar (nth nodes (aget src j))))))
            (dotimes [c C]
              (let [yb (aget ybar c)]
                (when (> yb 1e-9)
                  (let [wt (/ (aget tmu c) (+ (aget tmu c) w))]
                    (aset msum c (+ (aget msum c) (* wt (/ (aget mu c) yb))))
                    (aset mwt c (+ (aget mwt c) wt)))
                  (let [floor (+ 1e-6 (* 0.1 yb))
                        cb (* (long c) ksc)
                        csc (* (long c) sc)]
                    (dotimes [j k]
                      (let [^doubles ssum (aget ssums j)
                            ^doubles swt (aget swts j)
                            ^doubles sybar (aget sybars j)
                            joff (* (long j) sc)
                            base (+ cb joff)]
                        (dotimes [q sc]
                          (let [i (+ base q)
                                sb (Math/max (aget sybar (rem q C)) floor)
                                t (aget ta i)
                                wt (/ t (+ t (* w sb)))
                                g (+ csc q)]
                            (aset ssum g (+ (aget ssum g)
                                            (* wt (/ (* (aget alpha i) sb) yb))))
                            (aset swt g (+ (aget swt g) wt))))))))))))))
    (let [w0 (double pool-prior-weight)
          dflt-mu (double (get-in cfg [:share :mu]))]
      {:mu (into {}
                 (for [[kind [^doubles msum ^doubles mwt]] mu-acc]
                   [kind (mapv (fn [c]
                                 (Math/min 0.8
                                           (Math/max 0.02
                                                     (/ (+ (aget msum c) (* w0 dflt-mu))
                                                        (+ (aget mwt c) w0)))))
                               (range C))]))
       :shares (into {}
                     (for [[[kind src-kind :as key] [^doubles ssum ^doubles swt]] sh-acc]
                       [key
                        (let [out (double-array (* C sc))]
                          (dotimes [c C]
                            (dotimes [q sc]
                              (let [g (+ (* (long c) sc) q)
                                    d (default-share cfg src-kind (quot q C) c (rem q C))]
                                (aset out g (/ (+ (aget ssum g) (* w0 d))
                                               (+ (aget swt g) w0))))))
                          out)]))})))

(defn pool->data
  "The pool as plain EDN data (`:shares` arrays as vectors)."
  [pool]
  (when pool
    (update pool :shares
            #(into {} (for [[k a] %] [k (vec a)])))))

(defn data->pool
  "Restore a pool from `pool->data`."
  [data]
  (when data
    (update data :shares
            #(into {} (for [[k v] %] [k (double-array v)])))))

(defn restructure
  "A model over `structure` carrying everything learned about nodes and
  surviving source blocks (histories, baselines, EM statistics, links,
  dispersion, exceedance/coverage calibration, CUSUM/regime state) from
  `old`; new nodes start fresh and new sources start from prior. Priors are
  recomputed from `learn-pool` over `old` unless `:pooling` is false (then
  the old pool is reused). Old arrays are not mutated."
  [old structure]
  (let [cfg (:config old)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        pool (if (:pooling cfg true) (learn-pool old) (:pool old))
        mdl (build-model structure cfg pool)
        old-index (:index old)
        old-nodes (:nodes old)
        new-nodes (:nodes mdl)
        carried-double
        [:h :ybar :mu :smu :tmu :kappa :sk :tk :loss-own :loss-ch :disp
         :obs :calib-pred :cal-n :cal-pos :cal-scale :frac :res-hist :res-scale
         :res-total :cusum-pos :cusum-neg :regime-strength
         :action-sum :action-exp]
        carried-long [:regime-flag :regime-last]]
    (doseq [node new-nodes]
      (when-let [prev-idx (get old-index (:id node))]
        (let [prev (nth old-nodes prev-idx)]
          (let [^doubles from (:child-coobs prev)
                ^doubles to (:child-coobs node)]
            (when (and from to)
              (let [old-kids (vec (:children prev))
                    old-pos (zipmap old-kids (range))]
                (doseq [j (range (min (alength to) (count (:children node))))]
                  (when-let [oj (get old-pos (nth (:children node) j))]
                    (aset to j (aget from (long oj))))))))
          (doseq [k carried-double]
            (let [from (get prev k)
                  to (get node k)]
              (when (and from to
                         (instance? double-array-class from)
                         (instance? double-array-class to)
                         (= (alength ^doubles from) (alength ^doubles to)))
                (System/arraycopy ^doubles from 0 ^doubles to 0 (alength ^doubles from)))))
          (doseq [k carried-long]
            (let [from (get prev k)
                  to (get node k)]
              (when (and from to
                         (instance? long-array-class from)
                         (instance? long-array-class to)
                         (= (alength ^longs from) (alength ^longs to)))
                (System/arraycopy ^longs from 0 ^longs to 0 (alength ^longs from)))))
          (let [k-old (long (:k prev))
                k-new (long (:k node))]
            (if (and (= k-old k-new) (= (:sources prev) (:sources node)))
              (let [n (* C k-old sc)]
                (System/arraycopy ^doubles (:alpha prev) 0 ^doubles (:alpha node) 0 n)
                (System/arraycopy ^doubles (:sa prev) 0 ^doubles (:sa node) 0 n)
                (System/arraycopy ^doubles (:ta prev) 0 ^doubles (:ta node) 0 n))
              (let [old-j (zipmap (:sources prev) (range))
                    new-srcs (:sources node)]
                (dotimes [j k-new]
                  (when-let [j0 (get old-j (nth new-srcs j))]
                    (let [j0 (long j0)
                          j (long j)]
                      (doseq [arr [:alpha :sa :ta]]
                        (let [^doubles from (get prev arr)
                              ^doubles to (get node arr)]
                          (dotimes [c C]
                            (System/arraycopy from (+ (* (long c) k-old sc) (* j0 sc))
                                              to (+ (* (long c) k-new sc) (* j sc)) sc)))))))))))))
    (let [u (double (or (:unit old) 1.0))]
      (doseq [node new-nodes
              :when (not (contains? old-index (:id node)))]
        (java.util.Arrays/fill ^doubles (:disp node) u)))
    (let [mdl' (update mdl :nodes
                       (fn [nodes]
                         (mapv (fn [node]
                                 (if-let [pidx (get old-index (:id node))]
                                   (assoc node :perceptual?
                                          (boolean (:perceptual?
                                                    (nth old-nodes (long pidx)))))
                                   node))
                               nodes)))]
      (refresh! (merge mdl' (select-keys old [:bin :stats :unit]))))))
