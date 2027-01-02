(ns holon.agent.inference
  "Pure opt-in hierarchical active-inference kernel.

  Vertical level-chain variables c_l (l=0 lowest .. L-1 root) have unary log
  potentials psi_l(c_l) and tempered pairwise conditionals between adjacent
  levels. For edge l parent p at level l+1 and child c at level l:
    log Gtilde_l(c|p,Pi) = Pi_l * log G_l(c|p) - log Z_l(p,Pi)
    log Z_l(p,Pi) = logsumexp_c [Pi_l * log G_l(c|p)]
  `tree-bp` performs exact single-pass upward/downward sum-product BP,
  returning normalized marginals, pairwise joints (parent row p, child column
  c = q_l(c,p)), exact logZ/free energy and explicit coupling logZ/Gtilde. No
  mean-field sweeps, damping, RNG or mutation. `update-precisions` minimizes
  regularized free energy with exact gradients and backtracking monotone
  checks; coupling counts update sparsely with innovation weights."
  (:require [holon.agent.inference-model :as im]
            [holon.free-energy :as fe]))

(set! *unchecked-math* true)

(def schema-version im/schema-version)
(def make-model im/make-model)
(def update-coupling-counts im/update-coupling-counts)
(def coupling-log-G im/coupling-log-G)
(def snapshot im/snapshot)
(def restore im/restore)

(defn temper-coupling
  "Normalize one tempered edge conditional. `log-G` rows are parent states p
  and columns child states c; precision is positive finite.
  Returns {:log-Gtilde rows :log-Z per-parent log partitions}."
  [log-G precision]
  (let [pi (im/validate-hyper-number "precision" precision pos?)]
    (when-not (and (sequential? log-G) (seq log-G))
      (im/fail! "log-G must be a non-empty matrix" {}))
    (let [rows (mapv (fn [row]
                       (when-not (and (sequential? row) (seq row)
                                      (every? im/valid-log? row))
                         (im/fail! "log-G row invalid" {}))
                       (let [scaled (mapv #(* pi (double %)) row)
                             lz (fe/log-sum-exp scaled)]
                         (when-not (im/finite-number? lz)
                           (im/fail! "coupled row has no finite partition" {}))
                         {:scaled scaled :log-Z lz}))
                     log-G)
          log-Z (mapv :log-Z rows)
          log-Gtilde (mapv (fn [{:keys [scaled log-Z]}]
                             (mapv #(- (double %) (double log-Z)) scaled))
                           rows)]
      {:log-Gtilde log-Gtilde :log-Z log-Z})))

(defn- model-tempered [model]
  (mapv (fn [lg pi] (temper-coupling lg pi))
        (:log-G model) (:precisions model)))

(defn- prepare-psi [sizes log-psi]
  (if (nil? log-psi)
    (mapv (fn [k] (vec (repeat (long k) 0.0))) sizes)
    (do
      (when-not (and (sequential? log-psi) (= (count sizes) (count log-psi)))
        (im/fail! "log-psi level count mismatch" {:sizes sizes}))
      (mapv (fn [l k] (im/log-vector (str "psi " l) (nth log-psi l) k))
            (range (count sizes)) sizes))))

(defn- upward-message [child-alpha row]
  (fe/log-sum-exp (mapv (fn [a lg] (+ (double a) (double lg)))
                     child-alpha row)))

(defn- upward-pass [psi log-Gtildes]
  (let [levels (count psi)]
    (loop [l 1 acc [(vec (first psi))]]
      (if (< l levels)
        (let [child-alpha (peek acc)
              msgs (mapv #(upward-message child-alpha %)
                         (nth log-Gtildes (dec l)))
              alpha (mapv + (map double (nth psi l)) msgs)]
          (recur (inc l) (conj acc alpha)))
        acc))))

(defn- downward-message [parent-terms log-Gtilde]
  (let [nparent (count log-Gtilde)
        nchild (count (first log-Gtilde))]
    (mapv (fn [c]
            (fe/log-sum-exp
             (mapv (fn [p]
                     (+ (double (nth parent-terms p))
                        (double (get-in log-Gtilde [p c]))))
                   (range nparent))))
          (range nchild))))

(defn- downward-pass [psi log-Gtildes]
  (let [levels (count psi)
        downs (assoc (vec (repeat levels nil))
                     (dec levels)
                     (vec (repeat (count (peek psi)) 0.0)))]
    (loop [l (- levels 2) acc downs]
      (if (neg? l)
        acc
        (let [parent-terms (mapv + (map double (nth psi (inc l)))
                                 (nth acc (inc l)))
              down-l (downward-message parent-terms (nth log-Gtildes l))]
          (recur (dec l) (assoc acc l down-l)))))))

(defn- joint-matrix [child-alpha parent-base log-Gtilde log-Z]
  (let [raw (mapv (fn [p-row p-term]
                    (mapv (fn [lg a]
                            (Math/exp (- (+ (double p-term) (double lg)
                                            (double a))
                                         (double log-Z))))
                          p-row child-alpha))
                  log-Gtilde parent-base)
        total (reduce + 0.0 (mapcat identity raw))]
    (if (pos? total)
      (mapv (fn [row] (mapv #(/ (double %) total) row)) raw)
      raw)))

(defn- compute-joints [{:keys [up psi down log-Gtildes log-Z]}]
  (vec (map (fn [l]
              (joint-matrix (nth up l)
                            (mapv + (map double (nth psi (inc l)))
                                  (nth down (inc l)))
                            (nth log-Gtildes l) log-Z))
            (range (dec (count psi))))))

(defn- row-marginals [joint]
  (mapv (fn [row] (reduce + 0.0 (map double row))) joint))

(defn- leaf-marginals [joint]
  (let [ncols (count (first joint))]
    (mapv (fn [c] (reduce + 0.0 (map #(double (nth % c)) joint)))
          (range ncols))))

(defn- normalize-probs [xs]
  (let [total (reduce + 0.0 xs)]
    (if (pos? total)
      (mapv #(/ (double %) total) xs)
      xs)))

(defn- marginals-from-joints [{:keys [joints psi log-Z]}]
  (if (= 1 (count psi))
    (let [row (mapv double (first psi))]
      [(normalize-probs (mapv #(Math/exp (- (double %) (double log-Z))) row))])
    (into [(leaf-marginals (first joints))] (mapv row-marginals joints))))

(defn- bp-result [model psi]
  (let [tempered (model-tempered model)
        log-Gtildes (mapv :log-Gtilde tempered)
        log-Z-couplings (mapv :log-Z tempered)
        up (upward-pass psi log-Gtildes)
        log-Z (fe/log-sum-exp (peek up))
        down (downward-pass psi log-Gtildes)
        joints (compute-joints {:up up :psi psi :down down
                                :log-Gtildes log-Gtildes :log-Z log-Z})
        marginals (marginals-from-joints {:joints joints :psi psi :log-Z log-Z})]
    {:log-Z log-Z
     :free-energy (- (double log-Z))
     :marginals marginals
     :joints joints
     :log-Gtilde log-Gtildes
     :log-Z-couplings log-Z-couplings
     :precisions (vec (:precisions model))
     :sizes (:sizes model)}))

(defn tree-bp
  "Exact single-pass sum-product BP over the vertical level chain for model
  and per-level unary log potentials `log-psi` (defaults uniform zero).
  Returns exact :log-Z, :free-energy = -log-Z, :marginals [q0..q_{L-1}],
  :joints [q_l(c,p) rows parent p cols child c], normalized :log-Gtilde and
  per-parent coupling :log-Z-couplings."
  ([model] (tree-bp model nil))
  ([model log-psi]
   (bp-result model (prepare-psi (:sizes model) log-psi))))

(defn regularized-free-energy
  "F_reg = -logZ_tree + sum_l lambda_l*(Pi_l - Pi0_l - Pi0_l*log(Pi_l/Pi0_l))."
  [model result]
  (let [pis (:precisions result)
        reg (reduce + 0.0
                    (for [l (range (count pis))
                          :let [pi (double (nth pis l))
                                pi0 (im/param-at (:pi0 model) l)
                                lam (im/param-at (:lambda model) l)]]
                      (* lam (- pi pi0 (* pi0 (Math/log (/ pi pi0)))))))]
    (+ (- (double (:log-Z result))) reg)))

(defn- weighted-log-dot [weights logs]
  (reduce + 0.0
          (map (fn [w lg]
                 (if (or (<= (double w) 0.0) (not (im/finite-number? lg)))
                   0.0
                   (* (double w) (double lg))))
               weights logs)))

(defn- log-dot [joint log-G]
  (reduce + 0.0
          (map (fn [jrow lrow] (weighted-log-dot jrow lrow)) joint log-G)))

(defn- edge-gradient [ctx]
  (let [e-g (reduce + 0.0
                    (map (fn [q lrow lgtrow]
                           (* (double q)
                              (weighted-log-dot
                               (mapv #(Math/exp (double %)) lgtrow) lrow)))
                         (:parent-marginal ctx) (:log-G ctx) (:log-Gtilde ctx)))
        e-q (log-dot (:joint ctx) (:log-G ctx))
        prior (* (double (:lambda ctx))
                 (- 1.0 (/ (double (:pi0 ctx)) (double (:pi ctx)))))]
    (+ (- e-g e-q) prior)))

(defn- edge-contexts [model result]
  (for [l (range (dec (count (:sizes model))))]
    {:log-G (nth (:log-G model) l)
     :log-Gtilde (nth (:log-Gtilde result) l)
     :parent-marginal (nth (:marginals result) (inc l))
     :joint (nth (:joints result) l)
     :pi (nth (:precisions result) l)
     :pi0 (im/param-at (:pi0 model) l)
     :lambda (im/param-at (:lambda model) l)}))

(defn precision-gradient
  "Exact outer gradient dF_reg/dPi_l for each edge from an inference result."
  [model result]
  (mapv edge-gradient (edge-contexts model result)))

(defn- row-log-variance ^double [qp lrow lgtrow]
  (let [ps (mapv #(Math/exp (double %)) lgtrow)
        e1 (weighted-log-dot ps lrow)
        var-sum (reduce + 0.0
                        (map (fn [p lg]
                               (if (or (<= (double p) 0.0) (not (im/finite-number? lg)))
                                 0.0
                                 (let [d (- (double lg) e1)]
                                   (* (double p) d d))))
                             ps lrow))]
    (* (double qp) (max 0.0 var-sum))))

(defn- edge-fisher-curvature [ctx]
  (let [var-term (reduce + 0.0
                         (map row-log-variance
                              (:parent-marginal ctx) (:log-G ctx) (:log-Gtilde ctx)))
        pi (double (:pi ctx))
        prior-curv (* (double (:lambda ctx)) (/ (double (:pi0 ctx)) (* pi pi)))]
    (max 1e-6 (+ var-term prior-curv))))

(defn fisher-curvature
  "Exact diagonal Fisher-Rao metric plus prior curvature for each tempered edge:
    I_l(Pi) = E_{q(p)}[Var_{Gtilde(.|p)}(log G_l(c|p))] + lambda_l * pi0_l / Pi_l^2."
  [model result]
  (mapv edge-fisher-curvature (edge-contexts model result)))

(defn fisher-rao-inner
  "Chentsov (1972) Fisher-Rao tangent inner product at simplex point `p`:
    g_p(u, v) = sum_i (u_i * v_i) / p_i."
  ^double [p u v]
  (when-not (= (count p) (count u) (count v))
    (im/fail! "fisher-rao-inner vectors must have matching length"
              {:p (count p) :u (count u) :v (count v)}))
  (reduce + 0.0
          (map (fn [pi ui vi]
                 (let [pi (double pi)]
                   (when (neg? pi)
                     (im/fail! "fisher-rao-inner simplex weights must be non-negative"
                               {:p-i pi}))
                   (if (> pi 1e-15)
                     (/ (* (double ui) (double vi)) pi)
                     0.0)))
               p u v)))

(defn- apply-kernel [K vec-x]
  (let [cols (count vec-x)]
    (when (empty? K)
      (im/fail! "Markov kernel K must be non-empty" {:rows 0}))
    (mapv (fn [row]
            (when-not (= (count row) cols)
              (im/fail! "Markov kernel K column count must match vector length"
                        {:expected cols :got (count row)}))
            (reduce + 0.0 (map #(* (double %1) (double %2)) row vec-x)))
          K)))

(defn fisher-rao-contraction
  "Chentsov (1972) information-loss diagnostic for a column-stochastic Markov
  kernel `K` (rows = output states, cols = input states, columns sum to 1)
  applied to distribution `p` and tangent vector `u`. Returns
  {:before g_p(u,u) :after g_{Kp}(Ku,Ku) :ratio after/before}, where ratio <= 1
  (and ratio == 1 for sufficient embeddings)."
  [K p u]
  (when-not (= (count p) (count u))
    (im/fail! "fisher-rao-contraction p and u must have matching length"
              {:p (count p) :u (count u)}))
  (let [kp (apply-kernel K p)
        ku (apply-kernel K u)
        before (fisher-rao-inner p u u)
        after (fisher-rao-inner kp ku ku)
        ratio (if (> before 1e-15) (/ after before) 1.0)]
    {:before before :after after :ratio ratio}))

(defn- gradient-norm [grad]
  (Math/sqrt (reduce + 0.0 (map #(* (double %) (double %)) grad))))

(defn- clamped-precisions [model direction alpha]
  (let [lo (double (:min-pi model))
        hi (double (:max-pi model))]
    (mapv (fn [pi d]
            (Math/min hi (Math/max lo
                                   (- (double pi) (* (double alpha) (double d))))))
          (:precisions model) direction)))

(defn- try-precision-step [{:keys [model psi f0 direction alpha]}]
  (loop [a (double alpha) bt 0]
    (let [pis (clamped-precisions model direction a)]
      (cond
        (= pis (:precisions model))
        {:accepted? false :backtracks bt}
        :else
        (let [m' (assoc model :precisions pis)
              r' (bp-result m' psi)
              f' (regularized-free-energy m' r')]
          (cond
            (<= (double f') (double f0))
            {:accepted? true :model m' :result r' :f-reg f' :backtracks bt}
            (>= bt (long (:max-backtracks model)))
            {:accepted? false :backtracks bt}
            :else
            (recur (* a (double (:backtrack-factor model))) (inc bt))))))))

(defn- accept-candidate [state cand gn]
  (-> state
      (assoc :model (:model cand) :res (:result cand) :f (:f-reg cand)
             :history (conj (:history state) (:f-reg cand))
             :grad-norm gn
             :accepted (inc (long (:accepted state)))
             :backtracks (+ (long (:backtracks state))
                            (long (:backtracks cand))))
      (update :sweeps inc)))

(defn- fisher-direction [model res gradient]
  (mapv (fn [g c] (/ (double g) (double c))) gradient (fisher-curvature model res)))

(defn- next-sweep [state]
  (let [{:keys [model psi res f]} state
        gradient (precision-gradient model res)
        gn (gradient-norm gradient)]
    (if (<= (double gn) (double (:grad-tol model)))
      (assoc state :done? true :converged? true :grad-norm gn)
      (let [cand (try-precision-step {:model model :psi psi :f0 f
                                      :direction (fisher-direction model res gradient)
                                      :alpha 1.0})]
        (if (:accepted? cand)
          (accept-candidate state cand gn)
          (assoc state :done? true :converged? false :stalled? true
                 :grad-norm gn
                 :backtracks (+ (long (:backtracks state))
                                (long (:backtracks cand)))
                 :sweeps (inc (long (:sweeps state)))))))))

(defn- update-result [state]
  (let [hist (:history state)]
    {:model (:model state)
     :result (:res state)
     :telemetry {:outer-sweeps (long (:sweeps state))
                 :accepted-steps (long (:accepted state))
                 :backtracks (long (:backtracks state))
                 :converged? (boolean (:converged? state))
                 :stalled? (boolean (:stalled? state))
                 :gradient-norm (double (:grad-norm state))
                 :initial-f-reg (double (first hist))
                 :final-f-reg (double (:f state))
                 :f-reg-history hist}}))

(defn update-precisions
  "Run bounded outer natural-gradient sweeps on edge precisions minimizing
  F_reg with backtracking monotone acceptance (no reward/residual heuristics),
  preconditioned by Chentsov (1972) diagonal Fisher-Rao edge curvature
  I_l(Pi) = E_q[Var_{Gtilde}(log G_l)] + lambda_l*pi0_l/Pi_l^2.
  Returns {:model updated-model :result final-tree-bp-result :telemetry {...}}."
  ([model log-psi] (update-precisions model log-psi nil))
  ([model log-psi opts]
   (let [model (im/merge-options model opts)
         psi (prepare-psi (:sizes model) log-psi)
         res0 (bp-result model psi)
         f0 (regularized-free-energy model res0)
         init {:model model :psi psi :res res0 :f f0 :history [f0]
               :grad-norm 0.0 :sweeps 0 :accepted 0 :backtracks 0
               :converged? false :stalled? false :done? false}]
     (loop [state init]
       (if (or (:done? state)
               (>= (long (:sweeps state)) (long (:max-sweeps (:model state)))))
         (update-result state)
         (recur (next-sweep state)))))))
