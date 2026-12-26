(ns holon.agent.efe-extensions
  "Duration-aware discount/cost and precision-weighted top-down state-prior
  option parsing and term helpers for Expected Free Energy planning.")

(set! *unchecked-math* true)

(defn- finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn- invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-efe-input} data))))

(defn- check-gamma [gamma]
  (when-not (and (finite-number? gamma) (<= 0.0 (double gamma) 1.0))
    (invalid! "EFE :gamma must be in [0,1]" {:gamma gamma}))
  (double gamma))

(defn- check-nonneg [label v]
  (when-not (and (finite-number? v) (>= (double v) 0.0))
    (invalid! (str "EFE " label " must be finite non-negative")
              {:field label :value v}))
  (double v))

(defn duration-opts? [opts]
  (boolean (some #(contains? opts %)
                 [:action-durations :duration-discount-mode
                  :duration-cost-mode :duration-cost-weight])))

(defn- gamma-duration [m]
  (let [a (:shape m) b (:rate m)]
    (when-not (and (finite-number? a) (pos? (double a))
                   (finite-number? b) (pos? (double b)))
      (invalid! "EFE duration metadata shape/rate must be positive finite"
                {:duration m}))
    {:mean (+ 1.0 (/ (double a) (double b)))
     :shape (double a) :rate (double b) :deterministic? false}))

(defn- mean-duration [m]
  (let [mean (:mean m)]
    (when-not (and (finite-number? mean) (>= (double mean) 1.0))
      (invalid! "EFE duration mean must be finite >= 1" {:duration m}))
    {:mean (double mean) :deterministic? true}))

(defn- parse-duration-value [v]
  (cond
    (number? v)
    (let [tau (double v)]
      (when-not (and (finite-number? tau) (>= tau 1.0))
        (invalid! "EFE action duration must be finite >= 1" {:duration v}))
      {:mean tau :deterministic? true})
    (map? v)
    (cond
      (or (contains? v :shape) (contains? v :rate)) (gamma-duration v)
      (contains? v :mean) (mean-duration v)
      :else (invalid! "EFE duration metadata requires :mean or :shape/:rate"
                      {:duration v}))
    :else (invalid! "EFE duration must be a number or metadata map"
                    {:duration v})))

(defn- resolve-duration [opts action]
  (let [d (:action-durations opts)]
    (cond
      (nil? d) {:mean 1.0 :deterministic? true}
      (number? d) (parse-duration-value d)
      (map? d)
      (do
        (doseq [[_ v] d] (parse-duration-value v))
        (if (contains? d action)
          (parse-duration-value (get d action))
          {:mean 1.0 :deterministic? true}))
      :else (invalid! "EFE :action-durations must be a scalar or map"
                      {:action-durations d}))))

(defn root-options
  "`opts` for taking `action` now. What `:root-action-durations` says of it goes
  before `:action-durations`. Those hold for an action it does not name, and for
  all actions on later steps. Both have the same form."
  [opts action]
  (let [now (:root-action-durations opts)]
    (cond-> (dissoc opts :root-action-durations)
      (if (map? now) (contains? now action) (some? now))
      (assoc :action-durations now))))

(defn- duration-discount-value [desc g mode]
  (cond
    (== g 1.0) 1.0
    (== g 0.0) 0.0
    (:deterministic? desc) (Math/pow g (double (:mean desc)))
    (= mode :mean) (Math/pow g (double (:mean desc)))
    :else (let [a (double (:shape desc))
                b (double (:rate desc))]
            (* g (Math/pow (/ b (- (+ b 1.0) g)) a)))))

(defn- duration-modes [opts]
  (let [dm (or (:duration-discount-mode opts) :expected)
        cm (or (:duration-cost-mode opts) :mean)
        weight (check-nonneg :duration-cost-weight
                             (get opts :duration-cost-weight 1.0))]
    (when-not (contains? #{:expected :mean} dm)
      (invalid! "EFE :duration-discount-mode must be :expected or :mean"
                {:duration-discount-mode dm}))
    (when-not (contains? #{:mean :none} cm)
      (invalid! "EFE :duration-cost-mode must be :mean or :none"
                {:duration-cost-mode cm}))
    {:discount-mode dm :cost-mode cm :weight weight}))

(defn duration-plan
  "Resolve per-action duration terms when duration options are present;
  returns nil when none of the duration option keys are supplied."
  [opts action gamma cost]
  (when (duration-opts? opts)
    (let [{:keys [discount-mode cost-mode weight]} (duration-modes opts)
          g (check-gamma gamma)
          desc (resolve-duration opts action)
          discount (duration-discount-value desc g discount-mode)
          dc (if (= cost-mode :none)
               (double cost)
               (* weight (double cost) (double (:mean desc))))]
      {:expected-duration (:mean desc)
       :duration-discount discount
       :duration-cost dc})))

(def anti-dwell-config-keys
  "Optional configuration keys forwarded into anti-dwell EFE opts."
  [:anti-dwell-weight :anti-dwell-scale :settle-weight])

(defn anti-dwell-config-opts
  "Select anti-dwell config keys and attach explicit drive when configured.
  Returns nil when no anti-dwell config keys are present."
  [cfg drive]
  (let [ad (select-keys cfg anti-dwell-config-keys)]
    (when (seq ad)
      (assoc ad :anti-dwell-drive (double drive)))))

(defn- anti-dwell-params [opts]
  (let [opts (or opts {})
        w (check-nonneg :anti-dwell-weight (get opts :anti-dwell-weight 0.0))
        sw (check-nonneg :settle-weight (get opts :settle-weight 0.0))
        drive (check-nonneg :anti-dwell-drive (get opts :anti-dwell-drive 0.0))
        scale (check-nonneg :anti-dwell-scale
                            (get opts :anti-dwell-scale 1.0))]
    (when-not (pos? scale)
      (invalid! "EFE :anti-dwell-scale must be finite positive"
                {:field :anti-dwell-scale :value scale}))
    {:w w :sw sw :drive drive :scale scale}))

(defn- anti-dwell-value [{:keys [w sw drive scale]} b b-next]
  (let [bs (vec b)
        bns (vec b-next)]
    (when-not (= (count bs) (count bns))
      (invalid! "anti-dwell belief vectors must have equal length"
                {:b-length (count bs) :next-length (count bns)}))
    (let [stay (reduce + 0.0
                       (map (fn [x y] (* (double x) (double y)))
                            bs bns))
          d (/ drive (+ drive scale))
          term (- (* w d stay) (* sw (- 1.0 d) stay))]
      {:p-stay stay :drive-fraction d :term term
       :anti-dwell-weight w :settle-weight sw
       :drive drive :scale scale})))

(defn anti-dwell-plan
  "Anti-dwell / settle term for a transition belief step. Returns nil when
  :anti-dwell-weight and :settle-weight are both zero/absent. Otherwise
  p-stay = dot(b,b-next), d = drive/(drive+anti-dwell-scale),
  term = anti-dwell-weight*d*p-stay - settle-weight*(1-d)*p-stay: positive
  penalizes self-transitions under unresolved high drive (escape pressure),
  negative rewards stable stays at low drive (settle stability)."
  [opts b b-next]
  (let [{:keys [w sw] :as params} (anti-dwell-params opts)]
    (when (or (pos? w) (pos? sw))
      (anti-dwell-value params b b-next))))

(defn anti-dwell-term
  "Terms-map fragment {:anti-dwell term} for an active anti-dwell plan, else
  nil so default EFE terms omit the key entirely."
  [plan]
  (when plan
    {:anti-dwell (double (:term plan))}))

(defn- prior-seq [spec S]
  (when-not (= (long S) (count spec))
    (invalid! "EFE :state-prior vector length mismatch"
              {:expected S :value spec}))
  (mapv (fn [p]
          (when-not (finite-number? p)
            (invalid! "EFE :state-prior potentials must be finite" {:value p}))
          (double p))
        spec))

(defn- prior-map [spec S]
  (reduce-kv
   (fn [v k p]
     (when-not (and (integer? k) (<= 0 (long k) (dec (long S))))
       (invalid! "EFE :state-prior key out of range" {:state k :states S}))
     (when-not (finite-number? p)
       (invalid! "EFE :state-prior potentials must be finite" {:value p}))
     (assoc v (long k) (double p)))
   (vec (repeat (long S) 0.0)) spec))

(defn- prior-vector [spec S]
  (cond
    (sequential? spec) (prior-seq spec S)
    (map? spec) (prior-map spec S)
    :else (invalid! "EFE :state-prior must be a map or vector" {:value spec})))

(defn state-prior-plan
  "Resolve top-down state-prior vector/precision when supplied; nil when both
  options are absent."
  [opts S]
  (let [prior? (and (contains? opts :state-prior)
                    (some? (:state-prior opts)))
        prec? (contains? opts :state-prior-precision)]
    (if (or prior? prec?)
      (let [precision (if prec?
                        (check-nonneg :state-prior-precision
                                      (:state-prior-precision opts))
                        0.0)
            _ (when (and prior? (not prec?))
                (invalid! "EFE :state-prior-precision required with :state-prior"
                          {}))
            potentials (if prior?
                         (prior-vector (:state-prior opts) S)
                         (vec (repeat (long S) 0.0)))]
        {:precision precision :potential potentials})
      nil)))

(defn top-down-term [plan b-next]
  (when plan
    (let [scalar (reduce + 0.0
                         (map (fn [p v] (* (double p) (double v)))
                              b-next (:potential plan)))
          precision (double (:precision plan))]
      {:top-down (if (zero? precision) 0.0 (- (* precision scalar)))
       :state-prior-scalar scalar})))
