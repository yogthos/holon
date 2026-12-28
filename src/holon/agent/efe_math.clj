(ns holon.agent.efe-math
  "Shared Expected Free Energy predictive math and step assembly for dense
  action-model rollouts and sparse option-aware predictive steps."
  (:require [holon.agent.efe-extensions :as ext]
            [holon.agent.preference :as preference]
            [holon.free-energy :as fe]
            [holon.canonical :as canon]
            [holon.numeric :as numeric]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(def min-horizon 2)
(def max-horizon 5)
(def default-horizon 3)
(def default-gamma 0.95)
(def default-beta 1.0)
(def default-planning-temperature 1.0)
(def default-beam-width 4)
(def default-parameter-novelty-weight 1.0)
(def default-transition-novelty-weight 1.0)

(def no-parameter-learning
  "Weights for an agent that cannot learn. Parameter novelty is the value of
  what an outcome would teach the model; without learning it teaches nothing,
  and the bonus would never fade."
  {:parameter-novelty-weight 0.0 :transition-novelty-weight 0.0})

(defn finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn check-vector [label v n]
  (when-not (and (sequential? v) (= (count v) (long n))
                 (every? finite-number? v))
    (throw (ex-info (str label " must be a finite numeric vector of length " n)
                    {:error :invalid-efe-input :field label
                     :value v :expected n})))
  (mapv double v))

(defn preference-distribution
  "P_g(o) = softmax(beta * log-preference C_g(o))."
  [preferences beta]
  (let [prefs (vec preferences)
        b (double beta)
        _ (when-not (and (finite-number? beta) (pos? b))
            (throw (ex-info "preference beta must be positive finite"
                            {:error :invalid-efe-input :beta beta})))
        _ (when-not (and (seq prefs) (every? finite-number? prefs))
            (throw (ex-info "preferences must be a non-empty finite numeric vector"
                            {:error :invalid-efe-input :preferences preferences})))
        n (count prefs)
        z (double-array n)]
    (dotimes [i n] (aset z i (* b (double (nth prefs i)))))
    (vec (numeric/softmax-region n z))))

(defn- cost-of-action [costs action]
  (let [c (cond
            (nil? costs) 0.0
            (number? costs) (double costs)
            (map? costs) (double (get costs action 0.0))
            (sequential? costs) (if (and (>= (long action) 0)
                                         (< (long action) (count costs)))
                                  (double (nth costs (long action)))
                                  0.0)
            :else (throw (ex-info "costs must be a number, map or vector"
                                  {:error :invalid-efe-input :costs costs})))
        c (double c)]
    (when-not (finite-number? c)
      (throw (ex-info "action cost must be finite"
                      {:error :invalid-efe-input :action action :cost c})))
    c))

(defn- digamma ^double [^double x]
  (loop [v x acc 0.0]
    (if (< v 8.0)
      (recur (+ v 1.0) (- acc (/ 1.0 v)))
      (let [iv (/ 1.0 v)
            iv2 (* iv iv)]
        (+ acc (- (Math/log v) (* 0.5 iv) (* (/ 1.0 12.0) iv2))
           (* (/ 1.0 120.0) iv2 iv2)
           (- (* (/ 1.0 252.0) iv2 iv2 iv2)))))))

(defn- dirichlet-row-alphas [model action state]
  (belief/outcome-row-alphas model action state))

(defn- grouped-novelty
  "`dirichlet-novelty` of parameters given as [value how-many]."
  ^double [groups]
  (let [total (double (reduce (fn [acc [a n]] (+ (double acc) (* (double a) (double n)))) 0.0 groups))
        psi-total (digamma (+ total 1.0))]
    (max 0.0 (double (reduce (fn [acc [a n]]
                               (let [a (double a) q (/ a total)]
                                 (+ (double acc)
                                    (* (double n) q (- (digamma (+ a 1.0)) psi-total (Math/log q))))))
                             0.0 groups)))))

(defn dirichlet-novelty
  "What one more draw is expected to teach about a Dirichlet row with these
  concentrations, all of them positive."
  [alphas]
  (let [total (reduce + 0.0 alphas)
        q (mapv #(/ (double %) total) alphas)
        h (fe/entropy q)
        psi-total (digamma (+ total 1.0))
        e-term (reduce + 0.0
                       (for [o (range (count q))
                             :let [qo (double (nth q o))
                                   ao (double (nth alphas o))]]
                         (* qo (- (digamma (+ ao 1.0)) psi-total))))]
    (max 0.0 (+ h e-term))))

(defn- novelty-after
  "`grouped-novelty` once `tries` more draws are known, on average over all that
  they may show."
  ^double [groups ^long tries]
  (let [total (double (reduce (fn [acc [a n]] (+ (double acc) (* (double a) (double n)))) 0.0 groups))
        surprise (fn ^double [^double p] (if (pos? p) (- (* p (Math/log p))) 0.0))
        ;; how unsure the draw will be of a value that has come `a` times by now
        open (fn ^double [^double a]
               (loop [came 0 ways 1.0 acc 0.0]
                 (if (< tries came)
                   acc
                   (recur (inc came) (/ (* ways (- tries came)) (inc came))
                          (+ acc (* ways (Math/exp (fe/log-evidence-of came tries a (- total a)))
                                    (double (surprise (/ (+ a came) (+ total tries))))))))))
        less (reduce (fn [acc [a n]]
                       (+ (double acc) (* (double n) (- (double (surprise (/ (double a) total))) (double (open a))))))
                     0.0 groups)]
    (max 0.0 (- (grouped-novelty groups) (double less)))))

(def most-lessons "How many tries of the same a plan tells apart by what they teach." 4)

(defn lessons
  "What the first draw from a row teaches, what the second, and so on. `groups` are
  its concentrations as [value how-many]."
  [groups]
  (into [(grouped-novelty groups)] (map #(novelty-after groups %)) (range 1 most-lessons)))

(defn dirichlet-lessons
  "`lessons` of a row with these concentrations."
  [alphas]
  (lessons (mapv #(vector % 1) alphas)))

(defn dirichlet-row-novelty
  "Expected parameter information gain about one outcome Dirichlet row from
  one additional outcome draw (closed-form expected entropy difference)."
  ^double [model action state]
  (dirichlet-novelty (dirichlet-row-alphas model action state)))

(defn transition-dirichlet-row-novelty
  "Expected parameter information gain for one transition Dirichlet row."
  ^double [model action state]
  (grouped-novelty (belief/transition-alphas model action state)))

(defn transition-row-lessons
  "`lessons` of one transition row."
  [model action state]
  (lessons (belief/transition-alphas model action state)))

(defn modality-dirichlet-row-novelty
  "Expected parameter information gain for one modality Dirichlet row."
  ^double [model modality action state]
  (dirichlet-novelty
   (belief/modality-row-alphas model modality action state)))

(defn dirichlet-parameter-novelty
  "Public helper: posterior Dirichlet parameter novelty for (action,state)."
  [model action state]
  (dirichlet-row-novelty model action state))

(defn dirichlet-lessons-from-counts
  "`lessons` of a posterior Dirichlet from dense outcome counts and a symmetric
  positive prior."
  [counts prior]
  (let [p (double prior)]
    (when-not (and (finite-number? p) (pos? p))
      (throw (ex-info "Dirichlet prior must be positive finite"
                      {:error :invalid-efe-input :prior prior})))
    (when-not (and (sequential? counts)
                   (every? #(and (finite-number? %)
                                 (>= (double %) 0.0)) counts))
      (throw (ex-info "Dirichlet counts must be finite non-negative"
                      {:error :invalid-efe-input :counts counts})))
    (dirichlet-lessons (mapv #(+ p (double %)) counts))))

(defn- check-index! [label i n]
  (let [i (long i)]
    (when-not (and (>= i 0) (< i (long n)))
      (throw (ex-info (str "EFE " label " out of range")
                      {:error :invalid-efe-input :label label
                       :value i :limit n})))
    i))

(defn normalize-belief [prep state-belief]
  (let [S (long (:states prep))
        b (check-vector :state-belief state-belief S)]
    (when-not (every? #(>= (double %) 0.0) b)
      (throw (ex-info "state-belief must be non-negative"
                      {:error :invalid-efe-input :state-belief state-belief})))
    (let [bsum (reduce + 0.0 b)]
      (when-not (> bsum 0.0)
        (throw (ex-info "state-belief must have positive mass"
                        {:error :invalid-efe-input :state-belief state-belief})))
      (mapv #(/ (double %) bsum) b))))

(defn term-weights [opts]
  (let [rw (double (or (:risk-weight opts) 1.0))
        iw (double (or (:info-gain-weight opts) 1.0))
        cw (double (or (:cost-weight opts) 1.0))
        intw (double (or (:intrinsic-weight opts) 1.0))
        pw (double (or (:parameter-novelty-weight opts)
                       default-parameter-novelty-weight))
        tw (double (or (:transition-novelty-weight opts)
                       default-transition-novelty-weight))]
    (when-not (every? #(and (finite-number? %) (>= (double %) 0.0))
                      [rw iw cw intw pw tw])
      (throw (ex-info "EFE term weights must be finite non-negative"
                      {:error :invalid-efe-input})))
    {:rw rw :iw iw :cw cw :intw intw :pw pw :tw tw}))

(defn- action-intrinsic [opts a]
  (let [ib (:intrinsic-bonus opts)
        intrinsic (cond
                    (nil? ib) 0.0
                    (map? ib) (double (get ib a 0.0))
                    (sequential? ib) (double (get (vec ib) a 0.0))
                    :else (throw (ex-info "EFE :intrinsic-bonus must be a map or vector"
                                          {:error :invalid-efe-input})))]
    (when-not (and (finite-number? intrinsic) (>= intrinsic 0.0))
      (throw (ex-info "EFE intrinsic bonus must be finite non-negative"
                      {:error :invalid-efe-input :action a :bonus intrinsic})))
    intrinsic))

(defn- outcome-dist [rows b]
  (let [O (count (first rows))
        S (count b)
        raw (vec (for [o (range O)]
                   (reduce + 0.0
                           (for [s (range S)]
                             (* (double (nth b s))
                                (double (nth (nth rows s) o)))))))
        total (reduce + 0.0 raw)]
    (mapv #(/ (double %) (if (pos? total) total 1.0)) raw)))

(defn- predictive-values [rows b prefs beta]
  (let [q-o (outcome-dist rows b)
        p-g (preference-distribution prefs beta)
        scaled (mapv #(* beta (double %)) prefs)
        exp-util (preference/expected-utility q-o scaled)
        risk (fe/divergence q-o p-g)
        ambiguity (reduce + 0.0
                          (for [s (range (count b))]
                            (* (double (nth b s))
                               (fe/entropy (nth rows s)))))
        entropy-q (fe/entropy q-o)]
    {:q-o q-o :exp-util exp-util :pragmatic (- (double exp-util))
     :risk risk :ambiguity ambiguity :entropy-q entropy-q}))

(defn- next-belief
  "Where an action leads from belief `b`. Costs what was visited, plus once the
  number of states."
  [{:keys [states known? transition-rows]} action b]
  (let [rows (nth transition-rows action)
        S (long states)
        out (double-array S)]
    (loop [s 0 to-known 0.0 to-unseen 0.0]
      (if (< s S)
        (let [q (double (nth b s))]
          (if (zero? q)
            (recur (inc s) to-known to-unseen)
            (let [{:keys [to p known unseen]} (nth rows s)
                  known (double known) unseen (double unseen)]
              (dotimes [k (count to)]
                (let [i (long (nth to k))
                      shared (if (nth known? i) known unseen)]
                  (aset out i (+ (aget out i) (* q (- (double (nth p k)) shared))))))
              (recur (inc s) (+ to-known (* q known)) (+ to-unseen (* q unseen))))))
        (dotimes [i S]
          (aset out i (Math/max 0.0 (+ (aget out i) (if (nth known? i) to-known to-unseen)))))))
    (vec out)))

(defn fallback-step?
  "Whether a step rests on too few observations to say what its outcome tells
  about the state."
  [observations opts]
  (or (true? (:fallback? opts))
      (< (long observations)
         (long (or (:min-observations opts) 1)))))

(defn- latent-efe [pv info w]
  (- (* (double (:rw w)) (double (:pragmatic pv)))
     (* (double (:iw w)) (double info))))

(defn step-cost-duration [opts action]
  (let [cost (cost-of-action (:costs opts) action)
        gamma (double (or (:gamma opts) default-gamma))
        dp (ext/duration-plan opts action gamma cost)]
    {:cost cost
     :dp dp
     :term (if dp (double (:duration-cost dp)) cost)}))

(defn root-options
  "`opts` for taking `action` now, the only step that `:root-costs` and
  `:root-action-durations` are for. A root cost comes on top of `:costs`. A root
  duration goes before `:action-durations`, which hold for an action it does not
  name. Each has the same form as the general one."
  [opts action]
  (let [costs (:root-costs opts) durations (:root-action-durations opts)]
    (cond-> (dissoc opts :root-costs :root-action-durations)
      (some? costs)
      (assoc :costs {action (+ (double (cost-of-action (:costs opts) action))
                               (double (cost-of-action costs action)))})
      (if (map? durations) (contains? durations action) (some? durations))
      (assoc :action-durations durations))))

(defn action-price
  "What `action` adds to the total of a step wherever it is taken: its cost,
  less what it is worth by itself."
  ^double [opts action]
  (let [{:keys [cw intw]} (term-weights opts)]
    (- (* (double cw) (double (:term (step-cost-duration opts action))))
       (* (double intw) (double (action-intrinsic opts action))))))

(defn- step-total [{:keys [latent w cost-term pn tn intrinsic td risk ad]}]
  (let [base (+ latent (* (double (:cw w)) (double cost-term))
                (- (* (double (:pw w)) pn))
                (- (* (double (:tw w)) tn))
                (- (* (double (:intw w)) intrinsic))
                (double (or (:risk-penalty risk) 0.0)))
        with-td (if td (+ base (double (:top-down td))) base)]
    (if ad (+ with-td (double (:term ad))) with-td)))

(defn- base-terms
  [{:keys [pv info pn tn w cost intrinsic latent-efe total-efe fallback? method]}]
  {:expected-utility (double (:exp-util pv))
   :pragmatic-cost (double (:pragmatic pv))
   :risk (double (:risk pv))
   :ambiguity (double (:ambiguity pv))
   :info-gain info
   :parameter-novelty (+ (double pn) (double tn))
   :outcome-novelty (double pn)
   :transition-novelty (double tn)
   :outcome-novelty-weight (double (:pw w))
   :transition-novelty-weight (double (:tw w))
   :kl (double (:risk pv))
   :entropy (double (:entropy-q pv))
   :cost cost
   :intrinsic-bonus intrinsic
   :efe latent-efe
   :total-efe total-efe
   :fallback? (boolean fallback?)
   :method method})

(defn- risk-terms [risk]
  (when risk
    {:failure-risk (double (:failure-risk risk 0.0))
     :expected-damage (double (:expected-damage risk 0.0))
     :risk-penalty (double (:risk-penalty risk 0.0))}))

(defn- step-terms [{:keys [dp td risk ad] :as m}]
  (cond-> (merge (base-terms m) (risk-terms risk))
    (:modality-terms m)
    (assoc :modality-terms (:modality-terms m))
    dp (assoc :expected-duration (:expected-duration dp)
              :duration-discount (:duration-discount dp)
              :duration-cost (:duration-cost dp))
    td (assoc :top-down (:top-down td)
              :state-prior-scalar (:state-prior-scalar td))
    ad (merge (ext/anti-dwell-term ad))))

(defn- step-result
  [{:keys [action b b-next rows q-o fb? method dp terms modality-terms]}]
  (cond-> {:action action :state-belief b :outcome-dist q-o
           :outcome-likelihood rows :next-state-belief b-next
           :fallback? (boolean fb?) :method method :terms terms}
    modality-terms (assoc :modality-terms modality-terms)
    dp (assoc :duration (:expected-duration dp)
              :duration-discount (:duration-discount dp))))

(defn- step-assembly
  [{:keys [action b b-next pv info pn-raw observations opts] :as ctx}]
  (let [w (term-weights opts)
        fb? (fallback-step? observations opts)
        latent (latent-efe pv info w)
        pn (double pn-raw)
        tn (double (:tn-raw ctx 0.0))
        cd (step-cost-duration opts action)
        td (ext/top-down-term (ext/state-prior-plan opts (count b)) b-next)
        ad (ext/anti-dwell-plan opts b b-next)
        intrinsic (action-intrinsic opts action)]
    {:w w :fb? fb? :latent latent :pn pn :tn tn :cd cd :td td :ad ad
     :intrinsic intrinsic}))

(defn- claiming-nothing
  "`ctx` of a step whose rows rest on too little to say what its outcome tells
  about the state. What is left to learn about them stays."
  [ctx]
  (cond-> (assoc ctx :info 0.0)
    (:modality-terms ctx) (update :modality-terms update-vals #(assoc % :info-gain 0.0))))

(defn assemble-step
  "Assemble a step result/terms map from precomputed predictive quantities."
  [{:keys [observations opts] :as ctx}]
  (let [{:keys [action b b-next rows q-o pv info] :as ctx}
        (cond-> ctx (fallback-step? observations opts) claiming-nothing)
        {:keys [w fb? latent pn tn cd td ad intrinsic]} (step-assembly ctx)
        risk (:risk ctx)
        total (step-total {:latent latent :w w :cost-term (:term cd)
                           :pn pn :tn tn :intrinsic intrinsic :td td :risk risk
                           :ad ad})
        method (if fb? :posterior-payoff
                   :latent-state-risk-ambiguity-info-gain)
        terms (step-terms {:pv pv :info info :pn pn :tn tn :w w :cost (:cost cd)
                           :intrinsic intrinsic :latent-efe latent
                           :total-efe total :fallback? fb? :method method
                           :dp (:dp cd) :td td :risk risk :ad ad
                           :modality-terms (:modality-terms ctx)})]
    (step-result {:action action :b b :b-next b-next :rows rows :q-o q-o
                  :fb? fb? :method method :dp (:dp cd) :terms terms
                  :modality-terms (:modality-terms ctx)})))

(defn factored-prep? [prep]
  (= :factored (:mode prep)))

(defn- check-pref-map-keys [mods prefs]
  (when-not (map? prefs)
    (throw (ex-info "factored preferences must be a modality map"
                    {:error :invalid-efe-input :preferences prefs})))
  (let [ids (set (map :id mods))]
    (doseq [mid (keys prefs)]
      (when-not (contains? ids mid)
        (throw (ex-info "unknown preference modality"
                        {:error :invalid-efe-input :modality mid}))))
    prefs))

(defn validate-preferences
  "Validate static EFE preferences for a legacy model (vector of length O) or
  factored model/prepared map (modality-id -> vector of length K)."
  [target prefs]
  (if (factored-prep? target)
    (let [mods (:modalities target)]
      (check-pref-map-keys mods prefs)
      (let [ids (set (map :id mods))]
        (when-not (= ids (set (keys prefs)))
          (throw (ex-info "preferences must cover every modality"
                          {:error :invalid-efe-input
                           :modalities ids :got (set (keys prefs))}))))
      (into {}
            (for [m mods
                  :let [mid (:id m)
                        p (get prefs mid)]]
              [mid (check-vector :preferences p (long (:K m)))])))
    (check-vector :preferences prefs (long (:outcomes target)))))

(defn dynamic-preferences?
  "True when opts supplies dynamic preference providers for EFE steps."
  [opts]
  (boolean (or (some? (:preferences-fn opts))
               (some? (:modality-preferences-fns opts)))))

(defn- provider-context [{:keys [opts a b b-next]}]
  {:depth (long (or (:depth opts) 0))
   :action (long a)
   :state-belief b
   :next-state-belief b-next
   :horizon (long (or (:horizon opts) default-horizon))
   :gamma (double (or (:gamma opts) default-gamma))})

(defn- invoke-pref-fn [f ctx label]
  (when-not (fn? f)
    (throw (ex-info "EFE preference provider must be a function"
                    {:error :invalid-efe-input :provider label})))
  (f ctx))

(defn- preference-fn-map [mods opts]
  (if-let [raw (:modality-preferences-fns opts)]
    (do
      (when-not (map? raw)
        (throw (ex-info "modality-preferences-fns must be a map"
                        {:error :invalid-efe-input
                         :modality-preferences-fns raw})))
      (let [ids (set (map :id mods))]
        (doseq [[mid f] raw]
          (when-not (contains? ids mid)
            (throw (ex-info "unknown preference provider modality"
                            {:error :invalid-efe-input :modality mid})))
          (when-not (fn? f)
            (throw (ex-info "EFE preference provider must be a function"
                            {:error :invalid-efe-input :modality mid}))))
        raw))
    {}))

(defn- base-preference-map [mods opts ctx prefs]
  (let [raw (if (some? (:preferences-fn opts))
              (invoke-pref-fn (:preferences-fn opts) ctx :preferences-fn)
              prefs)]
    (if (some? raw)
      (check-pref-map-keys mods raw)
      {})))

(defn- modality-preference-value [m base fns ctx]
  (let [mid (:id m)
        raw (if-let [f (get fns mid)]
              (invoke-pref-fn f ctx mid)
              (get base mid))]
    (when (nil? raw)
      (throw (ex-info "missing EFE modality preferences"
                      {:error :invalid-efe-input :modality mid})))
    (check-vector :preferences raw (long (:K m)))))

(defn- resolve-factored-preferences [target prefs opts ctx]
  (let [mods (:modalities target)
        base (base-preference-map mods opts ctx prefs)
        fns (preference-fn-map mods opts)]
    (into {}
          (for [m mods]
            [(:id m) (modality-preference-value m base fns ctx)]))))

(defn- resolve-legacy-preferences [target prefs opts ctx]
  (when (some? (:modality-preferences-fns opts))
    (throw (ex-info "per-modality preference providers require factored model"
                    {:error :invalid-efe-input})))
  (let [raw (if (some? (:preferences-fn opts))
              (invoke-pref-fn (:preferences-fn opts) ctx :preferences-fn)
              prefs)]
    (check-vector :preferences raw (long (:outcomes target)))))

(defn- resolve-preferences [{:keys [target prefs opts ctx]}]
  (if (factored-prep? target)
    (resolve-factored-preferences target prefs opts ctx)
    (resolve-legacy-preferences target prefs opts ctx)))

(defn- efe-input-fail [msg data]
  (throw (ex-info msg (assoc data :error :invalid-efe-input))))

(defn- modality-weight [m raw]
  (let [mid (:id m)
        raw-w (get raw mid (or (:precision m) 1.0))
        w (double raw-w)]
    (when-not (and (finite-number? raw-w) (>= w 0.0))
      (throw (ex-info "modality weight must be finite non-negative"
                      {:error :invalid-efe-input :modality mid :weight raw-w})))
    w))

(defn modality-weights [prep opts]
  (let [mods (:modalities prep)
        raw (or (:modality-weights opts) {})]
    (canon/check-nonneg-keyed-map (map :id mods) raw efe-input-fail)
    (into {} (for [m mods] [(:id m) (modality-weight m raw)]))))

(def ^:private together "How many combinations of outcomes are gone through." 256)

(defn told-by
  "What several outcomes are expected to tell about the state, in nats, as {id
  nats}: each what those before it have not told. So two that say the same tell it
  once, and all of them never tell more than there is to know. `rows` are the
  likelihoods, [id [state outcome]] in their order. If there are too many
  combinations, those that leave least open are taken to tell nothing further."
  [rows b]
  (let [open (filterv #(pos? (double (nth b %))) (range (count b)))
        among (fn ^double [masses]
                (let [total (double (reduce + 0.0 masses))]
                  (if (pos? total) (* total (fe/entropy (mapv #(/ (double %) total) masses))) 0.0)))]
    (loop [[[id row] & more] (when (next open) (seq rows))
           ;; how likely every state is together with what was seen before
           cells [(mapv #(double (nth b %)) open)]
           told (into {} (map (fn [[id]] [id 0.0])) rows)]
      (if (nil? row)
        told
        (let [likely (mapv #(nth row %) open)
              parts (mapv (fn [cell] (mapv (fn [o] (mapv (fn [q ps] (* (double q) (double (nth ps o)))) cell likely))
                                           (range (count (first likely)))))
                          cells)
              mass (fn ^double [cell] (double (reduce + 0.0 cell)))
              nats (- (double (reduce + 0.0 (map #(among (mapv mass %)) parts)))
                      (double (reduce + 0.0 (for [cell cells, [q ps] (map vector cell likely)]
                                              (* (double q) (fe/entropy ps))))))]
          (recur more
                 (if (< 1.0e-12 nats)
                   (into [] (comp (filter #(pos? (mass %))) (take together))
                         (cond->> (apply concat parts)
                           (< together (* (count cells) (count (first parts)))) (sort-by (comp - among))))
                   cells)
                 (assoc told id (max 0.0 nats))))))))

(defn- weighted-modality-term
  "One modality by its weight. That is about what is wished for, so what is told
  and what is left to learn go without. An outcome that others have told of in part
  is less open and the risk of it greater, by as much. Then the sums are those of
  all outcomes together."
  [{:keys [pv alone told pn]} weight]
  (let [w (double weight) told (double told) told-before (- (double alone) told)]
    {:weight w
     :expected-utility (* w (double (:exp-util pv)))
     :pragmatic (* w (double (:pragmatic pv)))
     :risk (* w (+ (double (:risk pv)) told-before))
     :ambiguity (* w (double (:ambiguity pv)))
     :info-gain told
     :parameter-novelty (double pn)
     :entropy (* w (- (double (:entropy-q pv)) told-before))
     :q-o (:q-o pv)}))

(defn- modality-terms
  "The terms of every modality in `b`, `parts` being {:id :rows :novs}."
  [{:keys [modalities parts b prefs opts]}]
  (let [weights (modality-weights {:modalities modalities} opts)
        beta (double (or (:beta opts) default-beta))
        told (told-by (mapv (juxt :id :rows) parts) b)]
    (into {}
          (for [{:keys [id rows novs]} parts]
            [id (weighted-modality-term
                 {:pv (predictive-values rows b (get prefs id) beta)
                  :alone (preference/info-gain rows b) :told (get told id)
                  :pn (reduce + 0.0 (map #(* (double %1) (double %2)) b novs))}
                 (get weights id))]))))

(defn- factored-model-terms [{:keys [prep a b prefs opts]}]
  (modality-terms
   {:modalities (:modalities prep) :b b :prefs prefs :opts opts
    :parts (for [{:keys [id]} (:modalities prep)]
             {:id id :rows (get-in prep [:modality-outcome-likelihoods id a])
              :novs (get-in prep [:parameter-novelty id a])})}))

(defn- aggregate-factored-terms [terms]
  (let [sum (fn [k]
              (reduce + 0.0 (map #(double (get % k 0.0)) (vals terms))))]
    {:pv {:q-o (into {} (map (fn [[mid t]] [mid (:q-o t)]) terms))
          :exp-util (sum :expected-utility)
          :pragmatic (sum :pragmatic)
          :risk (sum :risk)
          :ambiguity (sum :ambiguity)
          :entropy-q (sum :entropy)}
     :info (sum :info-gain)
     :pn-raw (sum :parameter-novelty)}))

(defn- factored-likelihood-rows [prep a]
  (into {}
        (for [m (:modalities prep)
              :let [mid (:id m)]]
          [mid (get-in prep [:modality-outcome-likelihoods mid a])])))

(defn- factored-predictive [ctx]
  (let [terms (factored-model-terms ctx)
        agg (aggregate-factored-terms terms)]
    (assoc agg :modality-terms terms
           :rows (factored-likelihood-rows (:prep ctx) (:a ctx)))))

(defn- legacy-prepared-row
  [{:keys [action b b-next prefs beta rows novs]}]
  (let [pv (predictive-values rows b prefs beta)
        pn-raw (reduce + 0.0
                       (for [s (range (count b))]
                         (* (double (nth b s)) (double (nth novs s)))))]
    {:action action :b b :b-next b-next :rows rows :pv pv
     :info (preference/info-gain rows b) :pn-raw pn-raw}))

(defn- prepared-row [prep a opts]
  (let [b (normalize-belief prep (:state-belief opts))
        b-next (next-belief prep a b)
        ctx (provider-context {:opts opts :a a :b b :b-next b-next})
        prefs (resolve-preferences {:target prep :prefs (:preferences opts)
                                    :opts opts :ctx ctx})
        beta (double (or (:beta opts) default-beta))]
    (if (factored-prep? prep)
      (merge (factored-predictive {:prep prep :a a :b b :prefs prefs :opts opts})
             {:action a :b b :b-next b-next})
      (legacy-prepared-row
       {:action a :b b :b-next b-next :prefs prefs :beta beta
        :rows (get-in prep [:outcome-likelihoods a])
        :novs (get-in prep [:parameter-novelty a])}))))

(defn- expected-transition-novelty [prep action b]
  (let [novs (get-in prep [:transition-novelty action] [])]
    (reduce + 0.0
            (for [s (range (count b))]
              (* (double (nth b s)) (double (get novs s 0.0)))))))

(defn step-efe-prepared
  [prep {:keys [action state-belief preferences opts]}]
  (let [a (check-index! "action" action (:actions prep))
        opts (or opts {})
        r (prepared-row prep a
                        (assoc opts :state-belief state-belief
                               :preferences preferences))]
    (assemble-step (merge r {:q-o (:q-o (:pv r)) :info (:info r)
                             :pn-raw (:pn-raw r)
                             :tn-raw (expected-transition-novelty prep a (:b r))
                             :action a
                             :observations (long (:observations prep 0))
                             :modality-terms (:modality-terms r)
                             :opts opts}))))

(defn- one-hot-belief [S s]
  (vec (for [i (range S)] (if (= i s) 1.0 0.0))))

(defn- outcome-pv [q-o prefs beta]
  (let [p-g (preference-distribution prefs beta)
        scaled (mapv #(* beta (double %)) prefs)
        exp-util (preference/expected-utility q-o scaled)
        ambiguity (fe/entropy q-o)]
    {:q-o q-o :exp-util exp-util :pragmatic (- (double exp-util))
     :risk (fe/divergence q-o p-g) :ambiguity ambiguity
     :entropy-q ambiguity}))


(defn- predictive-opts [predictive preferences opts]
  (let [b (one-hot-belief (long (:states predictive))
                          (long (:state-index predictive 0)))
        b-next (check-vector :next-state-belief
                             (:next-state-belief predictive)
                             (long (:states predictive)))
        act (long (or (:action predictive) (:action opts) 0))]
    (assoc opts :preferences preferences :action act
           :horizon (long (or (:horizon opts) default-horizon))
           :gamma (double (or (:gamma opts) default-gamma))
           :_b b :_b-next b-next)))

(defn- resolve-predictive-prefs [target preferences opts]
  (let [ctx (provider-context {:opts opts :a (long (or (:action opts) 0))
                               :b (:_b opts) :b-next (:_b-next opts)})]
    (resolve-preferences {:target target :prefs preferences
                          :opts opts :ctx ctx})))

(defn step-efe-predictive
  "One-step EFE for a known (one-hot) state from an option predictive row.
  Preferences may be static vectors or resolved through dynamic providers
  (:preferences-fn/:modality-preferences-fns) in opts. For legacy flat rows the
  preferences are a vector; for factored rows use `step-efe-factored-predictive`."
  [predictive preferences opts]
  (let [S (long (:states predictive))
        s (check-index! "predictive state" (:state-index predictive 0) S)
        probs (:outcome-probs predictive)
        O (long (or (:outcomes predictive) (count probs)))
        q-o (check-vector :outcome-probs probs O)
        b-next (check-vector :next-state-belief (:next-state-belief predictive) S)
        opts0 (predictive-opts predictive preferences (or opts {}))
        prefs (resolve-predictive-prefs {:outcomes O} preferences opts0)
        prefs (check-vector :preferences prefs O)
        beta (double (or (:beta opts0) default-beta))
        pv (outcome-pv q-o prefs beta)]
    (assemble-step {:action (long (or (:action opts0) 0))
                    :b (:_b opts0) :b-next b-next
                    :rows [q-o] :q-o q-o :pv pv :info 0.0
                    :risk (:risk predictive)
                    :pn-raw (double (:parameter-novelty predictive 0.0))
                    :tn-raw (double (:transition-novelty predictive 0.0))
                    :observations (long (or (:observations predictive) 0))
                    :opts opts0})))

(defn- factored-option-terms [{:keys [modalities probs novs b prefs opts]}]
  (modality-terms
   {:modalities modalities :b b :prefs prefs :opts opts
    :parts (for [{:keys [id]} modalities]
             {:id id :rows (vec (repeat (count b) (vec (get probs id []))))
              :novs (repeat (count b) (double (get novs id 0.0)))})}))

(defn step-efe-factored-predictive
  "One-step EFE for a known state from a factored option predictive row:
  :modalities [{:id :K :precision}], :modality-outcome-probs {mid vector},
  :modality-parameter-novelty {mid scalar}; preferences is a modality map or
  resolved through dynamic providers in opts."
  [predictive preferences opts]
  (let [mods (:modalities predictive)
        S (long (:states predictive))
        s (check-index! "predictive state" (:state-index predictive 0) S)
        probs (:modality-outcome-probs predictive)
        novs (:modality-parameter-novelty predictive)
        b (one-hot-belief S s)
        b-next (check-vector :next-state-belief (:next-state-belief predictive) S)
        opts0 (predictive-opts predictive preferences (or opts {}))
        target {:mode :factored :modalities mods}
        prefs (resolve-predictive-prefs target preferences opts0)
        prefs (validate-preferences target prefs)
        terms (factored-option-terms
               {:modalities mods :probs probs :novs novs :b b
                :prefs prefs :opts opts0})
        agg (aggregate-factored-terms terms)]
    (assemble-step {:action (long (or (:action opts0) 0))
                    :b b :b-next b-next
                    :rows probs
                    :q-o (:q-o (:pv agg)) :pv (:pv agg)
                    :info (:info agg) :pn-raw (:pn-raw agg)
                    :tn-raw (double (:transition-novelty predictive 0.0))
                    :modality-terms terms
                    :risk (:risk predictive)
                    :observations (long (or (:observations predictive) 0))
                    :opts opts0})))
