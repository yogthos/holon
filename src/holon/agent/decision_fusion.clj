(ns holon.agent.decision-fusion
  "Log-space precision-weighted proposal fusion helpers for decision.clj and
  inference_policy.clj."
  (:require [holon.canonical :as canon]
            [holon.free-energy :as fe]))

(set! *unchecked-math* true)

(def base-slots [:efe :habitual :arbiter :skill])

(defn slot-key [slot]
  (if (keyword? slot) slot (keyword (name slot))))

(defn extra-slot-keys [scores]
  (remove (set base-slots) (keys scores)))

(defn checked-nonneg-map [label m]
  (when-not (map? m)
    (throw (ex-info (str label " must be a map")
                    {:error :invalid-decision-proposal :value m})))
  (into {}
        (for [[slot v] m]
          (let [x (when (number? v) (double v))]
            (when-not (and x (canon/finite-number? x) (>= x 0.0))
              (throw (ex-info (str label " must be non-negative finite")
                              {:error :invalid-decision-proposal
                               :slot slot :value v})))
            [(slot-key slot) x]))))

(defn checked-number [label raw default ok?]
  (let [v0 (or raw default)
        x (when (number? v0) (double v0))]
    (when-not (and x (canon/finite-number? x) (ok? x))
      (throw (ex-info (str label " invalid")
                      {:error :invalid-decision-proposal :value raw})))
    x))

(defn log-settings [props]
  (let [w-hab (checked-number "log-habitual-weight" (get props :log-habitual-weight 1.0) 1.0 (partial <= 0.0))
        warmup (checked-number "log-habitual-warmup" (get props :log-habitual-warmup 0.0) 0.0 (partial <= 0.0))
        pi-efe (checked-number "log-efe-precision" (get props :log-efe-precision 1.0) 1.0 (partial <= 0.0))
        temp (checked-number "log-efe-temperature" (get props :log-efe-temperature 1.0) 1.0 pos?)
        pi-arb (checked-number "log-arbiter-precision" (get props :log-arbiter-precision 1.0) 1.0 (partial <= 0.0))
        w-skill (checked-number "log-skill-weight" (get props :log-skill-weight 1.0) 1.0 (partial <= 0.0))
        pfloor (checked-number "log-prob-floor" (get props :log-prob-floor 1.0e-12) 1.0e-12 pos?)]
    {:w-hab w-hab :warmup warmup :pi-efe pi-efe :temp temp
     :pi-arb pi-arb :w-skill w-skill :pfloor pfloor}))

(defn habitual-ramp [warmup step]
  (let [s (max 0.0 (double step))]
    (if (pos? (double warmup))
      (/ s (+ s (double warmup)))
      1.0)))

(defn efe-precision
  "Precision gamma of expected free energy in Q(pi) = softmax(ln E - gamma G).
  How sure the planner is already shows in the differences between its G
  values, so its entropy must not discount them a second time."
  [settings]
  (:pi-efe settings))

(defn habitual-log-term [settings props actions dist-hab]
  (let [ramp (habitual-ramp (:warmup settings)
                            (or (:habitual-step props) 0))
        w (* (:w-hab settings) ramp)
        pfloor (:pfloor settings)]
    (if dist-hab
      (into {} (for [a actions]
                 [a (* w (Math/log (max pfloor
                                        (double (get dist-hab a 0.0)))))]))
      (zipmap actions (repeat 0.0)))))

(defn efe-log-term [settings actions scores-efe]
  (let [coef (efe-precision settings)
        temp (:temp settings)]
    (if scores-efe
      (into {} (for [a actions]
                 [a (* coef (/ (double (get scores-efe a 0.0)) temp))]))
      (zipmap actions (repeat 0.0)))))

(defn- arbiter-feature-count [proposal action]
  (let [fc (:feature-counts proposal)
        raw (cond
              (map? fc) (get fc action)
              (number? (:feature-count proposal)) (:feature-count proposal)
              :else 1)
        k (when (and (number? raw) (>= (double raw) 1.0)) (long raw))]
    (or k 1)))

(defn- checked-prior-var [prior-var]
  (checked-number "arbiter prior variance" prior-var 0.01 pos?))

(defn- checked-precision [precision]
  (double (checked-number "arbiter precision" precision nil (partial <= 0.0))))

(defn- relative-precision [proposal action prior-var]
  (let [precs (:precisions proposal)
        vars (:vars proposal)
        k (double (arbiter-feature-count proposal action))
        prior-total-var (* k (double prior-var))
        eps 1.0e-12]
    (cond
      (and (map? precs) (contains? precs action))
      (* (checked-precision (get precs action))
         (+ prior-total-var eps))
      (and (map? vars) (number? (get vars action)))
      (/ (+ prior-total-var eps)
         (+ (double (checked-number "arbiter variance" (get vars action) nil (partial <= 0.0))) eps)))))

(defn relative-precisions
  "How sure an arbiter is of each of `actions`, relative to how sure it was
  before it learned: `prior-var` for each active feature over the variance that
  is left. It is 1 to begin with, whatever the prior and the number of
  features. Actions the proposal does not say it of are left out."
  [proposal actions prior-var]
  (let [prior-var (checked-prior-var prior-var)]
    (into {}
          (for [a actions
                :let [precision (relative-precision proposal a prior-var)]
                :when precision]
            [a precision]))))

(defn- arbiter-weight
  "What a difference in payoff counts for `action`: one over the spread an
  arbiter sees in it, from the variance that is left and the one there was before
  it learned. That one stays, so the weight has a limit however sure the arbiter
  gets. `precisions` are the relative ones. An action they leave out is as open as
  before. Without any the proposal does not say how sure it is, and it is 1."
  [arbiter precisions action]
  (let [prior-var (checked-prior-var (:prior-var arbiter))
        eps 1.0e-12]
    (if (seq precisions)
      (let [before (* (double (arbiter-feature-count arbiter action)) prior-var)
            left (/ before (+ (checked-precision (get precisions action 1.0)) eps))]
        (/ 1.0 (Math/sqrt (+ before left eps))))
      1.0)))

(defn arbiter-score-source
  "What an arbiter expects each action to pay: its posterior `:means`. Without
  them its `:scores`, `:values` or `:probs`, or the proposal itself as a map or a
  vector."
  [arbiter]
  (cond
    (not (map? arbiter)) (if (sequential? arbiter)
                           (zipmap (range (count arbiter)) arbiter)
                           {})
    (map? (:means arbiter)) (:means arbiter)
    (map? (:scores arbiter)) (:scores arbiter)
    (map? (:values arbiter)) (:values arbiter)
    (map? (:probs arbiter)) (:probs arbiter)
    :else arbiter))

(defn centered-term [weight score-map actions]
  (let [vals (mapv #(double (get score-map % 0.0)) actions)
        center (/ (reduce + 0.0 vals) (double (max 1 (count vals))))]
    (into {} (map (fn [a v] [a (* (double weight) (- v center))])
                  actions vals))))

(defn arbiter-precision-term
  "The vote of an arbiter: how far it expects each action to pay more than all of
  them do on average, times its `arbiter-weight` and `:pi-arb`. The expected
  payoffs count and not a Thompson draw, whose noise the weight would carry into
  the decision. What is still open is tried out by sampling the posterior, and by
  what the planner expects to learn. An action the arbiter does not know gets 0."
  ([settings actions arbiter]
   (arbiter-precision-term settings actions nil arbiter))
  ([settings actions arbiter-scores arbiter]
   (if-not (or arbiter arbiter-scores)
     (zipmap actions (repeat 0.0))
     (let [payoffs (if (map? arbiter-scores) arbiter-scores (arbiter-score-source arbiter))
           ahead (centered-term (:pi-arb settings) payoffs (filter #(contains? payoffs %) actions))
           precisions (if (:normalized? arbiter)
                        (:precisions arbiter)
                        (relative-precisions arbiter actions (:prior-var arbiter)))]
       (into {} (for [a actions]
                  [a (* (arbiter-weight arbiter precisions a) (double (get ahead a 0.0)))]))))))

(defn- extra-log-term [props actions scores]
  (let [wmap (checked-nonneg-map "log-extra-weights"
                                 (or (:log-extra-weights props) {}))]
    (reduce (fn [acc slot]
              (let [w (double (get wmap slot 0.0))]
                (merge-with + acc
                            (centered-term w (get scores slot) actions))))
            (zipmap actions (repeat 0.0))
            (extra-slot-keys scores))))

(defn- sum-term-maps [terms]
  (reduce (fn [acc m] (merge-with + acc m)) {} terms))

(defn log-linear-weights [settings props scores]
  (let [ramp (habitual-ramp (:warmup settings)
                            (or (:habitual-step props) 0))
        base (cond-> {:habitual (* (:w-hab settings) ramp)
                      :efe (efe-precision settings)}
               (contains? scores :arbiter) (assoc :arbiter (:pi-arb settings))
               (contains? scores :skill) (assoc :skill (:w-skill settings)))
        wmap (checked-nonneg-map "log-extra-weights"
                                 (or (:log-extra-weights props) {}))]
    (merge base (select-keys wmap (extra-slot-keys scores)))))

(defn policy-complexity
  "KL(decision || habit), how far a decision goes from what is habit. `pfloor` is
  the least chance an action has in either. Both sum to one again after it, else
  this could come out negative."
  [combined dist-hab pfloor]
  (if-not dist-hab
    0.0
    (let [floored (fn [dist]
                    (let [ps (mapv #(max (double pfloor) (double (get dist % 0.0))) (keys combined))
                          total (double (reduce + 0.0 ps))]
                      (mapv #(/ (double %) total) ps)))]
      (max 0.0 (fe/divergence (floored combined) (floored dist-hab))))))

(defn log-linear-logits [{:keys [settings props actions scores dists]}]
  (let [skill-scores (:skill scores)
        terms [(habitual-log-term settings props actions (:habitual dists))
               (efe-log-term settings actions (:efe scores))
               (arbiter-precision-term settings actions
                                       (:arbiter scores) (:arbiter props))
               (if skill-scores
                 (centered-term (:w-skill settings) skill-scores actions)
                 (zipmap actions (repeat 0.0)))
               (extra-log-term props actions scores)]]
    (sum-term-maps terms)))
