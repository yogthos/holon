(ns holon.agent.arbiter
  "Generic opt-in Bayesian priority arbiter over sparse binary features.

  Each active candidate has a diagonal Gaussian linear payoff model over
  features in [0, :feature-width) with active weight 1: per-feature posterior
  mean mu_j and variance v_j. Candidates can be added and retired dynamically
  with stable IDs and retained/restorable state; there is no fixed-K
  assumption. Existing engine defaults are untouched when the arbiter is not
  used.

  Ownership / read-purity contract:
  - Arbiter maps are immutable values. `select` (Thompson advances a fresh RNG
    array and returns arb') and `observe` return new arbiter maps without
    mutating the input arbiter or shared candidate maps; old arbs remain valid
    snapshots. `candidate-state`, `active-candidates`, `archived-candidates`
    are read-only and never mutate the arbiter.
  - Posterior state is stored sparsely per candidate:
    `{:feat {feature [mu variance timestamp]} :offset active-clock-offset}`
    for active candidates and `{:feat ... :local frozen-local-time}` for
    archived candidates. Features never touched have mean 0 and variance
    prior-var.
  - Forgetting is lazy and exact in closed form. Precision interpolation
    tau' = gamma*tau + (1-gamma)/prior applied dt times has closed form
    tau_dt = gamma^dt*tau + (1-gamma^dt)/prior, equivalently
    v_dt = v*prior / (gamma^dt*prior + (1-gamma^dt)*v). Posterior information
    (mean*precision) fades by gamma^dt, so stale posterior means decay toward
    the prior mean 0 as mu_dt = mu * gamma^dt * tau / tau_dt = mu*gamma^dt*v_dt/v.
    It is evaluated only for touched features at observe/select/candidate-state,
    never by scanning or copying all feature-width arrays per observe."
  (:require [holon.rng :as rng]))

(set! *unchecked-math* true)

(def ^:private pi 3.141592653589793)

(def defaults
  {:prior-var 0.01
   :sigma2 0.02
   :forget 0.999
   :explore :thompson
   :tau 1.0
   :seed 20261219})

(defn- id-rank [x]
  (cond
    (number? x) 0
    (keyword? x) 1
    (string? x) 2
    :else 3))

(defn- compare-ids [a b]
  (let [ra (id-rank a) rb (id-rank b)]
    (cond
      (not= ra rb) (compare ra rb)
      (number? a) (compare (double a) (double b))
      :else (compare (pr-str a) (pr-str b)))))

(defn- sort-ids [ids]
  (vec (sort compare-ids ids)))

(defn- fresh-state [arb]
  {:feat {} :offset (long (:clock arb 0))})

(defn make-arbiter
  "Create an arbiter. Options: :feature-width (required positive integer),
  :prior-var 0.01, :sigma2 0.02, :forget 0.999, :explore :thompson or
  :greedy, :tau 1.0, :seed 20261219."
  [opts]
  (let [opts (merge defaults opts)
        fw (:feature-width opts)
        _ (when-not (and (number? fw)
                         (pos? (long fw))
                         (== (double fw) (double (long fw))))
            (throw (ex-info "arbiter :feature-width must be a positive integer"
                            {:feature-width fw})))
        w (long fw)
        pv (:prior-var opts)
        s2 (:sigma2 opts)
        forget (:forget opts)
        explore (:explore opts)
        tau (:tau opts)
        seed (:seed opts)]
    (when-not (and (number? pv) (< 0.0 (double pv) Double/POSITIVE_INFINITY))
      (throw (ex-info "arbiter :prior-var must be positive and finite"
                      {:prior-var pv})))
    (when-not (and (number? s2) (pos? (double s2)))
      (throw (ex-info "arbiter :sigma2 must be positive" {:sigma2 s2})))
    (when-not (and (number? forget)
                   (pos? (double forget))
                   (<= (double forget) 1.0))
      (throw (ex-info "arbiter :forget must be in (0,1]" {:forget forget})))
    (when-not (contains? #{:thompson :greedy} explore)
      (throw (ex-info "arbiter :explore must be :thompson or :greedy"
                      {:explore explore})))
    (when-not (and (number? tau) (>= (double tau) 0.0))
      (throw (ex-info "arbiter :tau must be non-negative" {:tau tau})))
    (when-not (number? seed)
      (throw (ex-info "arbiter :seed must be numeric" {:seed seed})))
    {:feature-width w
     :prior-var (double pv)
     :sigma2 (double s2)
     :forget (double forget)
     :explore explore
     :tau (double tau)
     :seed (long seed)
     :rng (rng/make-rng (long seed))
     :clock 0
     :active {}
     :archived {}}))

(defn active-candidates
  "Active candidate ids in deterministic lowest-id order. Read-only."
  [arb]
  (sort-ids (keys (:active arb))))

(defn archived-candidates
  "Archived candidate ids in deterministic lowest-id order. Read-only."
  [arb]
  (sort-ids (keys (:archived arb))))

(defn migrate-legacy-state
  "Upgrade a decoded legacy v1 arbiter (dense :mu/:var arrays per candidate,
  no :clock) to the sparse per-feature representation with clock 0 and
  timestamps 0. Untouched features equal to prior variance are omitted; all
  non-prior entries retain exact mu/variance values. Idempotent for current
  sparse arbiters."
  [arb]
  (if-not (map? arb)
    arb
    (let [w (long (:feature-width arb 0))
          pv (double (:prior-var arb 0.0))
          dense->sparse
          (fn [st active?]
            (if (:feat st)
              st
              (let [^doubles mu (:mu st)
                    ^doubles va (:var st)
                    m (min w (alength mu) (alength va))
                    feat (persistent!
                          (loop [j 0 acc (transient {})]
                            (if (< j m)
                              (let [muj (aget mu j)
                                    vj (aget va j)]
                                (recur (inc j)
                                       (if (or (not= muj 0.0) (not= vj pv))
                                         (assoc! acc j [muj vj 0])
                                         acc)))
                              acc)))]
                (if active?
                  {:feat feat :offset 0}
                  {:feat feat :local 0}))))]
      (if-let [active (:active arb)]
        (let [active' (into {} (for [[id st] active]
                                 [id (dense->sparse st true)]))
              archived' (into {} (for [[id st] (:archived arb {})]
                                   [id (dense->sparse st false)]))]
          (assoc arb :clock (long (or (:clock arb) 0))
                 :active active' :archived archived'))
        arb))))

(defn- forget-v-gp
  ^double [^double v ^double prior ^double gp]
  (cond
    (<= prior 0.0) 0.0
    (<= v 0.0) 0.0
    (== gp 0.0) prior
    (== v prior) prior
    :else
    (let [res (/ (* v prior) (+ (* gp prior) (* (- 1.0 gp) v)))]
      (if (or (Double/isNaN res) (Double/isInfinite res))
        prior
        (let [lo (Math/min v prior)
              hi (Math/max v prior)]
          (if (< res lo) lo (if (> res hi) hi res)))))))

(defn- forget-mean-gp
  ^double [^double mu ^double v ^double v' ^double gp]
  (if (or (<= v 0.0) (== gp 0.0))
    0.0
    (let [f (* gp (/ v' v))]
      (if (or (Double/isNaN f) (Double/isInfinite f))
        0.0
        (* mu f)))))

(defn candidate-state
  "Inspect candidate posterior state without mutating the arbiter. Returns
  {:id id :active? bool :mu [..] :var [..]}. Works for active or archived ids;
  throws for unknown ids. Archived candidates expose the frozen state at
  retirement; active untouched features expose lazily forgotten variances."
  [arb id]
  (let [active? (contains? (:active arb) id)
        st (or (get (:active arb) id) (get (:archived arb) id))]
    (when-not st
      (throw (ex-info "unknown arbiter candidate" {:id id})))
    (let [w (long (:feature-width arb))
          pv (double (:prior-var arb))
          forget (double (:forget arb))
          local (if active?
                  (- (long (:clock arb)) (long (:offset st)))
                  (long (:local st)))
          feat (:feat st)
          mu (double-array w)
          va (double-array w)]
      (dotimes [j w]
        (if-let [e (get feat j)]
          (let [dt (- local (long (nth e 2)))
                mu0 (double (nth e 0))
                v0 (double (nth e 1))]
            (if (or (== forget 1.0) (<= dt 0))
              (do (aset mu j mu0) (aset va j v0))
              (let [gp (if (== dt 1) forget (Math/pow forget (double dt)))
                    v' (forget-v-gp v0 pv gp)]
                (aset mu j (forget-mean-gp mu0 v0 v' gp))
                (aset va j v'))))
          (aset va j pv)))
      {:id id
       :active? active?
       :mu (vec mu)
       :var (vec va)})))

(defn add-candidate
  "Add an active candidate. Errors if id is already active. If id is archived,
  restore its retained posterior state exactly; otherwise initialize fresh
  mu_j=0, v_j=prior-var. Does not mutate the input arbiter."
  [arb id]
  (when (contains? (:active arb) id)
    (throw (ex-info "arbiter candidate already active" {:id id})))
  (if-let [st (get (:archived arb) id)]
    (let [clock (long (:clock arb))
          local (long (:local st))
          active-st {:feat (:feat st)
                     :offset (- clock local)}]
      (-> arb
          (assoc-in [:active id] active-st)
          (update :archived dissoc id)))
    (assoc-in arb [:active id] (fresh-state arb))))

(defn retire-candidate
  "Retire an active candidate. Default archives its state under the same id;
  option {:drop? true} discards it. Errors if id is not active. Does not
  mutate the input arbiter."
  ([arb id] (retire-candidate arb id {}))
  ([arb id opts]
   (when-not (contains? (:active arb) id)
     (throw (ex-info "arbiter candidate is not active" {:id id})))
   (let [st (get-in arb [:active id])]
     (if (:drop? opts)
       (update arb :active dissoc id)
       (let [local (- (long (:clock arb)) (long (:offset st)))
             archived-st {:feat (:feat st) :local local}]
         (-> arb
             (update :active dissoc id)
             (assoc-in [:archived id] archived-st)))))))

(defn- checked-feature [j fw]
  (when-not (and (number? j)
                 (== (double j) (double (long j)))
                 (>= (long j) 0)
                 (< (long j) fw))
    (throw (ex-info "arbiter feature index out of range"
                    {:feature j :feature-width fw})))
  (long j))

(defn- sparse-features-unordered [fs fw]
  (let [n (count fs)]
    (loop [i 0 seen #{}]
      (if (< i n)
        (let [j (checked-feature (nth fs i) fw)]
          (when (contains? seen j)
            (throw (ex-info "arbiter feature indices must be distinct"
                            {:features fs})))
          (recur (inc i) (conj seen j)))
        fs))))

(defn- sparse-features-in-order? [fs fw]
  (loop [i 0 prev -1]
    (if (< i (count fs))
      (if (> (checked-feature (nth fs i) fw) prev)
        (recur (inc i) (checked-feature (nth fs i) fw))
        false)
      true)))

(defn- sparse-features [features fw]
  (let [fw (long fw)
        fs (if (vector? features) features (vec features))]
    (if (sparse-features-in-order? fs fw)
      fs
      (sparse-features-unordered fs fw))))

(defn- box-muller! ^double [^longs r]
  (let [u1 (double (rng/next-double! r))
        u2 (double (rng/next-double! r))
        rad (Math/sqrt (* -2.0 (Math/log (max u1 1.0e-12))))]
    (* rad (Math/cos (* 2.0 pi u2)))))

(defn- feature-stat [feat f local {:keys [forget prior] :as opts}]
  (let [^doubles out (:out opts)]
    (if-let [e (get feat f)]
      (let [dt (- local (long (nth e 2)))
            mu0 (double (nth e 0))
            v0 (double (nth e 1))]
        (if (or (== forget 1.0) (<= dt 0))
          (do (aset out 0 mu0) (aset out 1 v0))
          (let [gp (if (== dt 1) forget
                       (Math/pow forget (double dt)))
                v' (forget-v-gp v0 prior gp)]
            (aset out 0 (forget-mean-gp mu0 v0 v' gp))
            (aset out 1 v'))))
      (do (aset out 0 0.0) (aset out 1 prior)))))

(defn- mean-var [fs feat local opts]
  (let [^doubles out (:out opts)]
    (loop [j 0 m 0.0 v 0.0]
      (if (< j (count fs))
        (do (feature-stat feat (long (nth fs j)) local opts)
            (recur (inc j) (+ m (aget out 0)) (+ v (aget out 1))))
        (do (aset out 0 m) (aset out 1 v))))))

(defn- feature-counts [fmap]
  (into {} (for [[id fs] fmap] [id (long (count fs))])))

(defn- candidate-features [ids features-by-id w]
  (loop [xs (seq ids) out (transient {})]
    (if xs
      (let [id (first xs)]
        (when-not (contains? features-by-id id)
          (throw (ex-info "missing features for active candidate"
                          {:id id})))
        (recur (next xs)
               (assoc! out id (sparse-features (get features-by-id id) w))))
      (persistent! out))))

(defn select
  "Select one action/candidate over all active candidates using
  features-by-id (id -> sparse distinct feature indices). Thompson scores add
  tau*sqrt(max(pv,1e-12))*z with Box-Muller z from the arbiter RNG (two draws
  per active candidate in deterministic id order); greedy scores are posterior
  means and consume no RNG. Ties choose lowest id. Returns [arb' info] with
  :chosen :means :vars :sds :precisions :scores. Read-only on the input
  arbiter (greedy returns the same arbiter; Thompson returns arb' with a fresh
  RNG state array)."
  [arb features-by-id]
  (let [ids (active-candidates arb)]
    (when (empty? ids)
      (throw (ex-info "arbiter has no active candidates" {})))
    (let [w (long (:feature-width arb))
          forget (double (:forget arb))
          prior (double (:prior-var arb))
          clock (long (:clock arb))
          thompson? (= :thompson (:explore arb))
          tau (double (:tau arb))
          r (long-array [(rng/state (:rng arb))])
          n (count ids)
          out (double-array 2)
          forget-opts {:forget forget :prior prior :out out}
          fmap (candidate-features ids features-by-id w)
          means (transient {})
          vars (transient {})
          sds (transient {})
          precisions (transient {})
          scores (transient {})
          result
          (loop [i 0 best-id nil best-score 0.0
                 ms means vs vars ss sds ps precisions scs scores]
            (if (< i n)
              (let [id (nth ids i)
                    st (get-in arb [:active id])
                    feat (:feat st)
                    local (- clock (long (:offset st)))
                    fs (get fmap id)
                    _ (mean-var fs feat local forget-opts)
                    m (aget out 0)
                    pv0 (aget out 1)
                    pv (max 0.0 pv0)
                    sd (Math/sqrt (max pv 1.0e-12))
                    sd-info (Math/sqrt (max 0.0 pv))
                    z (if thompson? (box-muller! r) 0.0)
                    score (if thompson? (+ m (* tau sd z)) m)
                    better? (or (nil? best-id) (> score best-score))]
                (recur (inc i)
                       (if better? id best-id)
                       (if better? score best-score)
                       (assoc! ms id m)
                       (assoc! vs id pv)
                       (assoc! ss id sd-info)
                       (assoc! ps id (/ 1.0 (+ pv 1.0e-12)))
                       (assoc! scs id score)))
              [best-id (persistent! ms) (persistent! vs) (persistent! ss)
               (persistent! ps) (persistent! scs)]))
          [chosen means* vars* sds* precisions* scores*] result
          arb' (if thompson? (assoc arb :rng r) arb)]
      [arb'
       {:chosen chosen
        :means means*
        :vars vars*
        :sds sds*
        :precisions precisions*
        :scores scores*
        :feature-counts (feature-counts fmap)}])))

(defn value-estimates
  "Read-only greedy posterior mean value per active candidate for sparse
  features-by-id using the same lazy forgetting as select; consumes no RNG."
  [arb features-by-id]
  (let [info (second (select (assoc arb :explore :greedy) features-by-id))]
    (:means info)))

(defn td-target
  "Bootstrapped TD target reward + gamma * max greedy posterior value on
  next-features-by-id; terminal? opts return reward directly."
  [arb reward gamma {:keys [next-features-by-id terminal?]}]
  (let [r (double reward)
        g (double gamma)]
    (when-not (and (number? reward) (== r r)
                   (< (Math/abs r) Double/POSITIVE_INFINITY))
      (throw (ex-info "arbiter TD reward must be finite" {:reward reward})))
    (when-not (and (number? gamma) (== g g) (<= 0.0 g 1.0))
      (throw (ex-info "arbiter TD gamma must be in [0,1]" {:gamma gamma})))
    (if (or terminal? (empty? (:active arb)) (empty? next-features-by-id))
      r
      (+ r (* g (reduce max (vals (value-estimates arb next-features-by-id))))))))

(defn- observe-eta-scale [opts]
  (let [raw (get opts :eta-scale 1.0)
        eta-scale (double raw)]
    (if (and (number? raw) (== eta-scale eta-scale) (pos? eta-scale)
             (< (Math/abs eta-scale) Double/POSITIVE_INFINITY))
      eta-scale
      (throw (ex-info "arbiter :eta-scale must be positive finite"
                      {:eta-scale raw})))))

(defn- observe-state [arb id features]
  (let [w (long (:feature-width arb))
        fs (sparse-features features w)
        st (get-in arb [:active id])
        new-clock (inc (long (:clock arb)))
        local (- new-clock (long (:offset st)))]
    {:fs fs :forget (double (:forget arb)) :prior (double (:prior-var arb))
     :s2 (double (:sigma2 arb)) :st st :new-clock new-clock :local local
     :feat (:feat st) :out (double-array 2)}))

(defn- gather-feature-stats [feat fs {:keys [local out mbuf vbuf] :as stat-opts}]
  (let [^doubles out out
        ^doubles mbuf mbuf
        ^doubles vbuf vbuf
        k (count fs)]
    (loop [i 0 macc 0.0 vacc 0.0]
      (if (< i k)
        (let [f (long (nth fs i))
              _ (feature-stat feat f local stat-opts)
              mu-f (aget out 0)
              v (aget out 1)]
          (aset mbuf i mu-f)
          (aset vbuf i v)
          (recur (inc i) (+ macc mu-f) (+ vacc v)))
        [macc vacc]))))

(defn- update-feature-posterior
  [feat fs {:keys [local s2 denom err eta-scale sum-v mbuf vbuf]}]
  (let [^doubles mbuf mbuf
        ^doubles vbuf vbuf
        k (count fs)]
    (loop [i 0 fm feat]
      (if (< i k)
        (let [f (long (nth fs i))
              v (aget vbuf i)
              mu-step (* (/ v denom) err)
              new-mu (+ (aget mbuf i)
                        (if (== eta-scale 1.0)
                          mu-step
                          (* eta-scale mu-step)))
              new-v (max 0.0 (* v (/ (+ s2 (- sum-v v)) denom)))]
          (recur (inc i) (assoc fm f [new-mu new-v local])))
        fm))))

(defn- observe-apply [arb id features {:keys [y eta-scale]}]
  (when-not (contains? (:active arb) id)
    (throw (ex-info "cannot observe inactive arbiter candidate" {:id id})))
  (let [{:keys [fs forget prior s2 st new-clock local feat out]}
        (observe-state arb id features)
        mbuf (double-array (count fs))
        vbuf (double-array (count fs))
        stat-opts {:forget forget :prior prior :local local :out out
                   :mbuf mbuf :vbuf vbuf}
        [m sum-v] (gather-feature-stats feat fs stat-opts)
        denom (+ s2 sum-v)
        err (- (double y) m)
        feat' (update-feature-posterior
               feat fs (assoc stat-opts :s2 s2 :denom denom :err err
                              :eta-scale eta-scale :sum-v sum-v))
        st' (assoc st :feat feat')]
    (-> arb
        (assoc :clock new-clock)
        (assoc-in [:active id] st'))))

(defn observe
  "Observe reward y for active candidate id on its sparse active features.
  If forget != 1, forgetting is applied lazily per feature in closed form only
  to the observed candidate's touched features; untouched candidates/features
  retain their stored variance+timestamp and are evaluated lazily at
  select/candidate-state (no W-length allocation/scan per observe). Then exact
  diagonal Gaussian linear update on the observed candidate's active
  features. Optional opts {:eta-scale s} scales the posterior-mean update
  gain (default 1.0 bit-identical; variance posterior update is unchanged).
  Returns a new arbiter; does not mutate input arrays or maps."
  ([arb id features y] (observe-apply arb id features {:y y :eta-scale 1.0}))
  ([arb id features y opts]
   (observe-apply arb id features {:y y :eta-scale (observe-eta-scale opts)})))
