(ns holon.agent.graph
  "Deterministic generic graph and spectral helpers for metastable
  partitioning: edge/count normalization, weak components, stationary
  distribution via lazy power iteration, symmetric normalized transition
  matrix, Jacobi symmetric eigendecomposition and unweighted diameter."
  (:require [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(defn- graph-error! [msg data]
  (throw (ex-info msg (merge {:error :invalid-metastable} data))))

(defn- add-edge-count [counts from to w]
  (let [w (double w)]
    (when-not (and (canon/finite-number? w) (>= w 0.0))
      (graph-error! "graph edge weight must be finite and non-negative"
                    {:from from :to to :weight w}))
    (if (pos? w)
      (update counts from
              (fn [row] (update (or row {}) to (fnil + 0.0) w)))
      counts)))

(defn- parse-edge [edge]
  (let [n (count edge)]
    (when-not (or (= n 2) (= n 3))
      (graph-error! "graph edge must be [from to weight] or [from to]"
                    {:edge edge}))
    [(nth edge 0) (nth edge 1) (if (= n 3) (nth edge 2) 1.0)]))

(defn- counts-map->counts [m]
  (when-not (map? m)
    (graph-error! "graph counts must be a map" {:counts m}))
  (cond
    (every? map? (vals m))
    (reduce-kv (fn [acc from row]
                 (reduce-kv (fn [m2 to w] (add-edge-count m2 from to w))
                            acc row))
               {} m)
    (every? #(and (sequential? %) (= 2 (count %))) (keys m))
    (reduce (fn [acc [[from to] w]] (add-edge-count acc from to w)) {} m)
    :else (graph-error! "unrecognized graph counts map" {:counts m})))

(defn- edges->counts [edges]
  (if (map? edges)
    (counts-map->counts edges)
    (reduce (fn [acc edge]
              (let [[from to w] (parse-edge edge)]
                (add-edge-count acc from to w)))
            {} edges)))

(defn- dense-model-meta [model opts]
  (let [sraw (:states model)
        S (if (sequential? sraw) (count sraw) (long sraw))
        ids (vec (or (:state-ids opts) (:state-ids model)
                     (when (sequential? sraw) sraw)
                     (range S)))]
    {:A (long (:actions model)) :S S :ids ids
     :tc (:transition-counts model)}))

(defn dense-action-counts
  "Marginalize the transition counts of an action model over actions into
  nested `{from {to count}}` form using explicit state IDs or 0..S-1."
  [model opts]
  (let [{:keys [S ids tc]} (dense-model-meta model opts)
        S (long S)]
    (reduce-kv (fn [counts i c]
                 (let [i (long i)]
                   (add-edge-count counts (nth ids (rem (quot i S) S)) (nth ids (rem i S)) c)))
               {} (into (sorted-map) (belief/sparse-counts tc)))))

(defn- semimarkov-evidence? [evidence]
  (or (= :semi-markov-model (:type evidence))
      (= :semi-markov-model (:type (:model evidence)))))

(defn- evidence-model [evidence]
  (or (:action-model evidence)
      (let [m (:model evidence)]
        (when (= :action-model (:type m)) m))
      (when (and (= :action-model (:type evidence))
                 (:transition-counts evidence))
        evidence)))

(defn- evidence-direct-counts [evidence]
  (cond
    (:edges evidence) (edges->counts (:edges evidence))
    (some? (:counts evidence)) (counts-map->counts (:counts evidence))
    (and (map? (:transition-counts evidence))
         (not (semimarkov-evidence? evidence)))
    (counts-map->counts (:transition-counts evidence))
    :else nil))

(defn- evidence-counts [evidence opts]
  (let [evidence (if (map? evidence) evidence {:edges evidence})
        model (evidence-model evidence)
        dense? (and model (:transition-counts model) (some? (:actions model)))
        dense-opts (merge (select-keys evidence [:state-ids])
                          (select-keys opts [:state-ids]))
        counts (if dense? (dense-action-counts model dense-opts)
                   (or (evidence-direct-counts evidence) {}))
        dense-ids (when dense? (:ids (dense-model-meta model dense-opts)))
        explicit (concat (:states evidence) (:state-ids evidence)
                         (:state-ids opts) dense-ids)]
    {:counts counts :extra-states (vec explicit)}))

(defn- prune-counts [counts min-edge]
  (into {}
        (keep (fn [[from row]]
                (let [kept (into {}
                                 (filter (fn [[_ w]] (>= (double w) (double min-edge)))
                                         row))]
                  (when (seq kept) [from kept]))))
        counts))

(defn- normalized-rows [states counts]
  (into {}
        (for [s states]
          [s (let [row (get counts s)]
               (if (seq row)
                 (let [total (reduce + 0.0 (map (comp double val) row))]
                   (into {} (for [[to w] row] [to (/ (double w) total)])))
                 {s 1.0}))])))

(defn- undirected-neighbors [rows s]
  (into (set (keys (get rows s)))
        (for [[from row] rows :when (contains? row s)] from)))

(defn- component-from [rows start]
  (loop [stack [start] seen #{start}]
    (if-let [s (peek stack)]
      (let [fresh (remove seen (undirected-neighbors rows s))]
        (recur (into (pop stack) fresh) (into seen fresh)))
      (vec (sort-by canon/canonical-key seen)))))

(defn weak-components
  "Undirected weak components of `rows`, each sorted canonically and the
  component list ordered by its first canonical state."
  [rows states]
  (loop [remaining (vec (canon/sort-canonical states)) comps []]
    (if-let [start (first remaining)]
      (let [comp (component-from rows start)
            comp-set (set comp)]
        (recur (vec (remove comp-set remaining)) (conj comps comp)))
      comps)))

(defn- lazy-step [rows states pi]
  (reduce (fn [acc s]
            (let [half (* 0.5 (double (get pi s 0.0)))
                  acc (update acc s (fnil + 0.0) half)]
              (reduce (fn [m [to p]]
                        (update m to (fnil + 0.0) (* half (double p))))
                      acc (get rows s))))
          {} states))

(defn- stationary-component [rows states]
  (let [n (double (count states))
        init (into {} (for [s states] [s (/ 1.0 n)]))]
    (loop [iter 0 pi init]
      (let [nxt (lazy-step rows states pi)
            diff (reduce max 0.0
                         (for [s states]
                           (Math/abs (- (double (get nxt s 0.0))
                                        (double (get pi s 0.0))))))]
        (if (or (>= (long iter) 1000) (< diff 1.0e-12))
          nxt
          (recur (inc (long iter)) nxt))))))

(defn stationary-distribution
  "Deterministic stationary distribution of row-normalized transition `rows`
  over `states`, computing each weak component independently and weighting
  component mass by component size."
  [rows states]
  (let [states (canon/sort-canonical states)
        n (count states)]
    (if (zero? n)
      {}
      (reduce (fn [acc comp]
                (let [pi (stationary-component rows comp)
                      w (/ (double (count comp)) (double n))]
                  (merge acc (into {} (for [[s p] pi]
                                        [s (* w (double p))])))))
              {} (weak-components rows states)))))

(defn- transition-prob [row to]
  (double (get row to 0.0)))

(defn- flux-matrix [rows pi states]
  (vec (for [i states]
         (vec (for [j states]
                (let [pi-i (double (get pi i 0.0))
                      pi-j (double (get pi j 0.0))]
                  (if (= i j)
                    (* pi-i (transition-prob (get rows i) j))
                    (* 0.5 (+ (* pi-i (transition-prob (get rows i) j))
                              (* pi-j (transition-prob (get rows j) i)))))))))))

(defn- matrix-degrees [w]
  (mapv #(Math/sqrt (max 0.0 (reduce + 0.0 %))) w))

(defn- normalize-symmetric-row [row idx degrees]
  (vec (map-indexed
        (fn [j wij]
          (let [den (* (double (nth degrees idx))
                       (double (nth degrees j)))]
            (if (> den 1.0e-12)
              (/ (double wij) den)
              (if (= idx j) 1.0 0.0))))
        row)))

(defn- normalize-symmetric [w]
  (let [degrees (matrix-degrees w)]
    (vec (map-indexed
          (fn [i row] (normalize-symmetric-row row i degrees))
          w))))

(defn- lazy-row [i row]
  (vec (map-indexed (fn [j x]
                      (+ (if (= i j) 0.5 0.0) (* 0.5 (double x))))
                    row)))

(defn symmetric-lazy-matrix
  "Stationary-weighted symmetrized transition matrix, normalized and lazified
  (0.5 I + 0.5 S) so eigenvalues are deterministic and non-negative."
  [rows pi states]
  (let [states (vec (canon/sort-canonical states))
        sym (normalize-symmetric (flux-matrix rows pi states))]
    (vec (map-indexed lazy-row sym))))

(defn- vector-update-pair [v p q [c s]]
  (let [vp (double (nth v p))
        vq (double (nth v q))]
    (assoc v p (- (* c vp) (* s vq))
             q (+ (* s vp) (* c vq)))))

(defn- rotate-pair-rows [bp bq [c s]]
  (let [n (count bp)]
    [(vec (for [j (range n)]
            (- (* c (double (nth bp j))) (* s (double (nth bq j))))))
     (vec (for [j (range n)]
            (+ (* s (double (nth bp j))) (* c (double (nth bq j))))))]))

(defn- rotation-cs [a p q]
  (let [apq (double (get-in a [p q]))
        tau (/ (- (double (get-in a [q q])) (double (get-in a [p p])))
               (* 2.0 apq))
        t (/ (if (neg? tau) -1.0 1.0)
             (+ (Math/abs tau) (Math/sqrt (+ 1.0 (* tau tau)))))]
    [(/ 1.0 (Math/sqrt (+ 1.0 (* t t)))) (* t (/ 1.0 (Math/sqrt (+ 1.0 (* t t)))))]))

(defn- rotated-symmetric [a p q cs]
  (let [apq (double (get-in a [p q]))
        t (/ (second cs) (first cs))
        app (- (double (get-in a [p p])) (* t apq))
        aqq (+ (double (get-in a [q q])) (* t apq))
        b (vec (map-indexed
                (fn [k row]
                  (if (or (= k p) (= k q)) row
                      (vector-update-pair row p q cs)))
                a))
        [rp rq] (rotate-pair-rows (nth b p) (nth b q) cs)]
    (-> b (assoc p rp q rq)
        (assoc-in [p p] app)
        (assoc-in [q q] aqq)
        (assoc-in [p q] 0.0)
        (assoc-in [q p] 0.0))))

(defn- jacobi-rotate [a v p q]
  (let [apq (double (get-in a [p q]))]
    (if (< (Math/abs apq) 1.0e-15)
      [a v]
      (let [cs (rotation-cs a p q)
            v' (vec (for [row v] (vector-update-pair row p q cs)))]
        [(rotated-symmetric a p q cs) v']))))(defn- jacobi-sweep [a v n]
  (loop [a a v v p 0 q 1]
    (cond
      (>= (long p) (dec (long n))) [a v]
      (>= (long q) (long n)) (recur a v (inc (long p)) (+ (long p) 2))
      :else (let [[a' v'] (jacobi-rotate a v p q)]
              (recur a' v' p (inc (long q)))))))

(defn- max-offdiag [a]
  (let [n (count a)]
    (loop [i 0 j 1 mx 0.0]
      (cond
        (>= (long i) (dec (long n))) mx
        (>= (long j) (long n)) (recur (inc (long i)) (+ (long i) 2) mx)
        :else (recur i (inc (long j))
                     (max mx (Math/abs (double (get-in a [i j])))))))))

(defn- ordered-eigen-result [a v]
  (let [n (count a)
        vals (vec (for [i (range n)] (double (get-in a [i i]))))
        order (vec (sort-by (fn [i] [(- (double (nth vals i))) i]) (range n)))
        vectors (vec (for [j order]
                       (vec (for [i (range n)]
                              (double (get-in v [i j]))))))]
    {:values (mapv vals order) :vectors vectors}))

(defn symmetric-eigen
  "Deterministic Jacobi eigendecomposition of a symmetric matrix.
  Returns {:values sorted-descending :vectors [eigenvector ...]}."
  [matrix]
  (let [n (count matrix)
        a (vec (mapv vec matrix))
        v (vec (for [i (range n)]
                 (vec (for [j (range n)] (if (= i j) 1.0 0.0)))))]
    (if (zero? n)
      {:values [] :vectors []}
      (loop [a a v v sweep 0]
        (let [off (max-offdiag a)]
          (if (or (< off 1.0e-12) (>= (long sweep) 80))
            (ordered-eigen-result a v)
            (let [[a' v'] (jacobi-sweep a v n)]
              (recur a' v' (inc (long sweep))))))))))

(defn- bfs-diameter-from [adj start]
  (loop [queue [start] dist {start 0} i 0 mx 0]
    (if (>= (long i) (count queue))
      mx
      (let [s (nth queue i)
            d (long (get dist s 0))
            fresh (vec (remove #(contains? dist %)
                               (get adj s #{})))
            dist' (reduce (fn [m nb] (assoc m nb (inc d))) dist fresh)]
        (recur (into queue fresh) dist' (inc (long i))
               (if (seq fresh) (max mx (inc d)) mx))))))

(defn shortest-path-diameter
  "Maximum finite unweighted shortest-path distance over a graph given as an
  adjacency map id -> neighbor collection; isolated states/different
  components contribute their internal diameter only."
  [adjacency]
  (let [states (canon/sort-canonical
                (concat (keys adjacency) (mapcat val adjacency)))]
    (if (empty? states)
      0
      (reduce max 0 (map #(bfs-diameter-from adjacency %) states)))))

(defn- graph-adjacency [states counts]
  (reduce-kv
   (fn [m from row]
     (reduce-kv (fn [m2 to w]
                  (if (and (not= from to) (pos? (double w)))
                    (-> m2
                        (update from (fnil conj #{}) to)
                        (update to (fnil conj #{}) from))
                    m2))
                m row))
   (into {} (for [s states] [s #{}]))
   counts))

(defn- model-state-hints [evidence]
  (when (= :semi-markov-model (:type (:model evidence)))
    (let [m (:model evidence)]
      (concat (keys (:state-options m))
              (map :source (vals (:options m)))
              (map :target (vals (:options m)))
              (:state-universe m)))))

(defn- graph-evidence-states [evidence extra-states counts]
  (canon/sort-canonical
   (concat extra-states (keys counts)
           (mapcat keys (vals counts))
           (model-state-hints evidence))))

(defn- diffusion-opts [opts]
  (let [steps (get opts :steps 0)
        decay (get opts :decay 0.85)]
    (when-not (and (integer? steps) (not (neg? (long steps))))
      (graph-error! "diffusion steps must be a non-negative integer"
                    {:steps steps}))
    (when-not (and (canon/finite-number? decay)
                   (<= 0.0 (double decay) 1.0))
      (graph-error! "diffusion decay must be finite in [0,1]"
                    {:decay decay}))
    {:steps (long steps) :decay (double decay)}))

(defn- ways
  "The rows of a state: one for each action, or a single one."
  [row]
  (if (map? row) [row] (or (seq row) [{}])))

(defn- potential-states [rows V]
  (canon/sort-canonical
   (distinct (concat (keys rows) (keys V)))))

(defn- potential-step [{:keys [rows base current states decay]}]
  (into {}
        (keep (fn [s]
                (let [spread (apply max
                                    (for [row (ways (get rows s {}))]
                                      (reduce + 0.0
                                              (for [[t p] row]
                                                (* (double p)
                                                   (double (get current t 0.0)))))))
                      val (max (double (get base s 0.0))
                               (* (double decay) spread))]
                  (when (not= 0.0 val) [s val]))))
        states))

(defn- diffuse-steps [params]
  (reduce (fn [cur _]
            (potential-step (assoc params :current cur)))
          (:base params)
          (range (long (:steps params)))))

(defn diffuse-potential
  "Backward-diffuse sparse potential `V` over normalized transition `rows`
  (state -> {next prob}) with configurable `:steps` (default 0) and `:decay`
  (default 0.85, in [0,1]): Bellman-style max backup
  V_{k+1}(s) = max(V(s), decay * sum_t P(t|s)V_k(t)), so potential stays
  bounded by max V and self-looping targets/portals cannot inflate
  geometrically. A state may have several rows, [{next prob} ..], one for each
  action. Then the best of them counts, so what else can be done there takes
  nothing from the way that leads on. steps=0 returns V unchanged; nonzero states
  are emitted deterministically."
  ([rows V] (diffuse-potential rows V {}))
  ([rows V opts]
   (let [{:keys [steps decay]} (diffusion-opts opts)]
     (if (zero? steps)
       V
       (let [states (potential-states rows V)
             base (into {}
                        (keep (fn [[s v]]
                                (when (not= 0.0 (double v))
                                  [s (double v)])))
                        V)]
         (diffuse-steps {:rows rows :base base :states states
                         :decay decay :steps steps}))))))

(defn transition-graph
  "Build a normalized empirical transition graph from evidence:
  `:edges` (pairs/triples or map), `:counts` nested map, `:transition-counts`
  map, or dense/action-model evidence. Returns states/counts/rows/stationary
  distribution and undirected adjacency."
  [evidence opts]
  (let [opts (or opts {})
        min-edge (double (or (:min-edge-count opts) 1.0))
        _ (when-not (and (canon/finite-number? min-edge) (pos? min-edge))
            (graph-error! "min-edge-count must be positive finite"
                          {:min-edge-count min-edge}))
        {:keys [counts extra-states]} (evidence-counts evidence opts)
        states (graph-evidence-states evidence extra-states counts)
        counts (prune-counts counts min-edge)
        rows (normalized-rows states counts)
        pi (stationary-distribution rows states)]
    {:states states :counts counts :rows rows :stationary pi
     :adjacency (graph-adjacency states counts)}))
