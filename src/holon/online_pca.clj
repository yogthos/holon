(ns holon.online-pca
  "E.12 Krasulina (1969) Online PCA for scalable O(k*d) streaming top-k
  principal subspace estimation, plus input-adaptive `principal-components`
  that automatically routes small/full-spectrum matrices to exact Jacobi
  (`holon.agent.graph/symmetric-eigen`) and higher-dimensional partial-subspace
  problems to Krasulina Online PCA as cell/feature sizes grow (issue #181)."
  (:require [holon.agent.graph :as graph]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(defn- as-doubles ^doubles [x]
  (if (instance? (Class/forName "[D") x)
    x
    (double-array (map double x))))

(defn- inner-prod ^double [^doubles a ^doubles b]
  (areduce a i s 0.0 (+ s (* (aget a i) (aget b i)))))

(defn- normalize! [^doubles v]
  (let [n (alength v)
        nm (Math/sqrt (max 0.0 (inner-prod v v)))]
    (when (> nm 1e-12)
      (dotimes [i n] (aset v i (/ (aget v i) nm))))
    v))

(defn- orthogonal-basis-vec! [^doubles wj ws ^long j]
  (let [d (alength wj)]
    (loop [basis 0]
      (when (< basis d)
        (java.util.Arrays/fill wj 0.0)
        (aset wj basis 1.0)
        (dotimes [m j]
          (let [^doubles wm (nth ws m)
                proj (inner-prod wj wm)]
            (dotimes [i d]
              (aset wj i (- (aget wj i) (* proj (aget wm i)))))))
        (let [nm (Math/sqrt (max 0.0 (inner-prod wj wj)))]
          (if (> nm 1e-12)
            (dotimes [i d] (aset wj i (/ (aget wj i) nm)))
            (recur (inc basis))))))))

(defn- gram-schmidt! [ws]
  (let [k (count ws)]
    (dotimes [j k]
      (let [^doubles wj (nth ws j)
            d (alength wj)]
        (dotimes [m j]
          (let [^doubles wm (nth ws m)
                proj (inner-prod wj wm)]
            (dotimes [i d]
              (aset wj i (- (aget wj i) (* proj (aget wm i)))))))
        (let [nm (Math/sqrt (max 0.0 (inner-prod wj wj)))]
          (if (> nm 1e-12)
            (dotimes [i d] (aset wj i (/ (aget wj i) nm)))
            (orthogonal-basis-vec! wj ws j)))))
    ws))

(defn make-krasulina
  "Create a deterministic E.12 Krasulina Online PCA tracker for dimension `dim`
  and top `k` components. Memory is O(k*dim); per-step cost is O(k^2*dim).
  Options:
    :dim           vector dimension (required, positive)
    :k             number of principal components (default 1)
    :eta0          initial decaying step numerator (default 3.0)
    :t0            initial step offset (default 25.0)
    :tracking-rate optional constant learning rate in (0, 1) for tracking
                   nonstationary/drifting subspaces online (default nil)
    :seed          deterministic holon.rng seed (default 42)"
  [{:keys [dim k eta0 t0 tracking-rate seed]
    :or {k 1 eta0 3.0 t0 25.0 seed 42}}]
  (let [d (long dim)
        e0 (double eta0)
        t0d (double t0)
        tr (when (some? tracking-rate) (double tracking-rate))]
    (when-not (pos? d)
      (throw (ex-info "krasulina :dim must be positive" {:dim dim})))
    (when-not (and (pos? e0) (pos? t0d))
      (throw (ex-info "krasulina :eta0 and :t0 must be positive" {:eta0 eta0 :t0 t0})))
    (when (and (some? tr) (not (< 0.0 (double tr) 1.0)))
      (throw (ex-info "krasulina :tracking-rate must be in (0, 1)" {:tracking-rate tracking-rate})))
    (let [kk (min d (max 1 (long k)))
          r (rng/make-rng seed)
          ws (mapv (fn [_]
                     (let [v (double-array d)]
                       (dotimes [i d] (aset v i (- (rng/next-double! r) 0.5)))
                       v))
                   (range kk))]
      (gram-schmidt! ws)
      {:dim d :k kk :eta0 e0 :t0 t0d
       :tracking-rate tr
       :t 0
       :components ws
       :eigenvalues (double-array kk)})))

(defn- step-component! [^doubles wj ^doubles resid {:keys [^doubles eigs ^long j ^double eta-base ^double decay]}]
  (let [p (inner-prod resid wj)
        p2 (* p p)
        ev (+ (* (- 1.0 decay) (aget eigs j)) (* decay p2))
        eta (/ eta-base (max 1.0 ev))
        d (alength wj)]
    (aset eigs j ev)
    (dotimes [i d]
      (aset wj i (+ (aget wj i) (* eta (- (* p (aget resid i)) (* p2 (aget wj i)))))))
    (normalize! wj)
    (let [proj (inner-prod resid wj)]
      (dotimes [i d] (aset resid i (- (aget resid i) (* proj (aget wj i))))))))

(defn- validate-samples [caller samples]
  (when (empty? samples)
    (throw (ex-info (str caller " requires at least one sample") {})))
  (let [arrs (mapv as-doubles samples)
        d (alength ^doubles (first arrs))]
    (when-not (pos? d)
      (throw (ex-info (str caller " requires positive sample dimension") {:dim d})))
    (doseq [[^long idx ^doubles a] (map-indexed vector arrs)]
      (when-not (= d (alength a))
        (throw (ex-info (str caller " sample dimension mismatch")
                        {:index idx :expected d :got (alength a)}))))
    [arrs d]))

(defn krasulina-step
  "Functional immutable E.12 Krasulina update on one sample vector `x`.
  Uses scale-normalized deflation so smaller eigenvalues converge at the same
  rate as the leading component, followed by Gram-Schmidt re-orthonormalization."
  [st x]
  (let [d (long (:dim st))
        arr (as-doubles x)
        _ (when-not (= d (alength arr))
            (throw (ex-info "krasulina-step input dimension mismatch"
                            {:expected d :got (alength arr)})))
        kk (long (:k st))
        t (long (:t st))
        rates {:eta-base (double (or (:tracking-rate st)
                                     (/ (double (:eta0 st)) (+ (double t) (double (:t0 st))))))
               :decay (double (or (:tracking-rate st) (/ 1.0 (double (inc t)))))}
        ws' (mapv (fn [^doubles w] (java.util.Arrays/copyOf w d)) (:components st))
        eigs' (java.util.Arrays/copyOf ^doubles (:eigenvalues st) kk)
        resid (java.util.Arrays/copyOf arr d)]
    (dotimes [j kk] (step-component! (nth ws' j) resid (assoc rates :eigs eigs' :j j)))
    (gram-schmidt! ws')
    (assoc st :t (inc t) :components ws' :eigenvalues eigs')))

(defn krasulina-fit
  "Fit top-k principal components over `samples` using `passes` (default 1)
  streaming Krasulina passes. Returns updated state."
  ([samples] (krasulina-fit samples {}))
  ([samples opts]
   (let [[arrs d] (validate-samples "krasulina-fit" samples)
         passes (max 1 (long (:passes opts 1)))
         st0 (make-krasulina (assoc opts :dim d))]
     (reduce (fn [st _] (reduce krasulina-step st arrs)) st0 (range passes)))))

(defn krasulina-project
  "Project vector `x` onto the tracked top-k orthonormal subspace, returning a
  double-array of length k."
  ^doubles [{:keys [dim components]} x]
  (let [arr (as-doubles x)
        d (long (or dim (if (seq components) (alength ^doubles (first components)) 0)))
        _ (when-not (= d (alength arr))
            (throw (ex-info "krasulina-project input dimension mismatch"
                            {:expected d :got (alength arr)})))
        k (count components)
        out (double-array k)]
    (dotimes [j k]
      (aset out j (inner-prod arr (nth components j))))
    out))

(defn- empirical-cov [arrs ^long d]
  (let [n (double (count arrs))
        cov (object-array d)]
    (dotimes [i d]
      (let [row (double-array d)]
        (doseq [^doubles x arrs]
          (let [xi (aget x i)]
            (dotimes [j d]
              (aset row j (+ (aget row j) (* xi (aget x j)))))))
        (dotimes [j d] (aset row j (/ (aget row j) n)))
        (aset cov i (vec row))))
    (vec cov)))

(def ^:private jacobi-dim-threshold 16)

(defn- use-krasulina? [^long d ^long kk {:keys [exact? tracking-rate]}]
  (and (not exact?)
       (or (some? tracking-rate)
           (and (> d jacobi-dim-threshold) (< kk d)))))

(defn principal-components
  "Input-adaptive principal component extraction:
  Automatically chooses between exact Jacobi (`holon.agent.graph/symmetric-eigen`)
  and E.12 Krasulina Online PCA based on input shape and options:
  - Uses :jacobi when dim <= 16, k >= dim (full spectrum required), or :exact? true.
  - Uses :krasulina when dim > 16 and k < dim (or when :tracking-rate is set),
    scaling in O(k*d) memory and time as cell/feature dimensions grow.
  Returns {:method (:jacobi|:krasulina) :values [...] :vectors [...] :dim d :k k}."
  ([samples] (principal-components samples {}))
  ([samples opts]
   (let [[arrs d] (validate-samples "principal-components" samples)
         kk (min d (max 1 (long (:k opts 1))))]
     (if (use-krasulina? d kk opts)
       (let [st (krasulina-fit arrs (assoc opts :k kk))]
         {:method :krasulina :dim d :k kk
          :values (vec (:eigenvalues st)) :vectors (mapv vec (:components st)) :state st})
       (let [{:keys [values vectors]} (graph/symmetric-eigen (empirical-cov arrs d))]
         {:method :jacobi :dim d :k kk
          :values (subvec values 0 kk) :vectors (subvec vectors 0 kk)})))))
