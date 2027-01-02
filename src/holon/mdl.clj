(ns holon.mdl
  "Opt-in universal coding and Minimum Description Length (MDL) primitives based
  on Fitingof-Krichevsky (1966-1968) / Krichevsky-Trofimov KT(1/2) (issue #181).

  Provides:
  - `log-gamma`: double-precision Lanczos log-Gamma.
  - `kt-prob` / `kt-probs`: sequential KT(1/2) predictive distribution
    (c_j + 1/2) / (n + K/2).
  - `kt-codelength-bits`: exact KT sequence codelength -log2 P_KT(x_1^n).
  - `kt-redundancy-bound`: asymptotic redundancy ((K-1)/2)*log2(n) + C_K.
  - `kt-split-gain` / `kt-best-split` / `kt-mdl-should-grow?`: compression-gain
    MDL criterion for growth/split decisions on discrete observation streams."
  )

(set! *unchecked-math* true)

(def ^:private ln2 (Math/log 2.0))
(def ^:private ln-sqrt-pi (* 0.5 (Math/log Math/PI)))

(def ^:private lanczos-c
  (double-array [676.5203681218851
                 -1259.1392167224028
                 771.32342877765313
                 -176.61502916214059
                 12.507343278686905
                 -0.13857109526572012
                 9.9843695780195716e-6
                 1.5056327351493116e-7]))

(defn log-gamma
  "Double-precision Lanczos approximation of ln Gamma(z) for z > 0."
  ^double [^double z]
  (when-not (pos? z)
    (throw (ex-info "log-gamma requires positive z" {:z z})))
  (if (< z 0.5)
    (- (Math/log (/ Math/PI (Math/sin (* Math/PI z))))
       (log-gamma (- 1.0 z)))
    (let [z1 (- z 1.0)
          x (loop [i 0 acc 0.99999999999980993]
              (if (< i 8)
                (recur (inc i) (+ acc (/ (aget ^doubles lanczos-c i) (+ z1 (double (inc i))))))
                acc))
          t (+ z1 7.5)]
      (+ (* 0.5 (Math/log (* 2.0 Math/PI)))
         (* (+ z1 0.5) (Math/log t))
         (- t)
         (Math/log x)))))

(defn kt-prob
  "KT(1/2) predictive probability for symbol with count `c` after `n` symbols
  over an alphabet of size `K`: (c + 1/2) / (n + K/2)."
  ^double [c n K]
  (let [K (long K)]
    (when-not (pos? K)
      (throw (ex-info "alphabet size K must be positive" {:K K})))
    (/ (+ (double c) 0.5) (+ (double n) (* 0.5 (double K))))))

(defn kt-probs
  "Vector of KT(1/2) predictive probabilities from symbol count collection."
  [counts]
  (let [K (count counts)
        n (reduce + 0.0 (map double counts))
        denom (+ n (* 0.5 (double K)))]
    (when-not (pos? K)
      (throw (ex-info "counts must be non-empty" {:counts counts})))
    (mapv #(/ (+ (double %) 0.5) denom) counts)))

(defn kt-codelength-bits
  "Exact KT(1/2) sequence codelength in bits:
    L_KT(x_1^n) = [ln Gamma(n + K/2) - ln Gamma(K/2)
                   - sum_j (ln Gamma(c_j + 1/2) - ln Gamma(1/2))] / ln 2."
  ^double [counts]
  (let [K (count counts)]
    (when-not (pos? K)
      (throw (ex-info "counts must be non-empty" {:counts counts})))
    (let [half-k (* 0.5 (double K))
          [n sum-lg] (reduce (fn [[^double tot ^double acc] c]
                               (let [dc (double c)]
                                 (when (neg? dc)
                                   (throw (ex-info "symbol counts must be non-negative" {:count c})))
                                 [(+ tot dc) (+ acc (- (log-gamma (+ dc 0.5)) ln-sqrt-pi))]))
                             [0.0 0.0] counts)]
      (max 0.0 (/ (- (- (log-gamma (+ n half-k)) (log-gamma half-k)) sum-lg) ln2)))))

(defn kt-redundancy-bound
  "Asymptotic KT(1/2) worst-case redundancy (in bits) over a K-ary alphabet at
  length n:
    ((K - 1) / 2) * log2(n) + (0.5 * ln(pi) - ln Gamma(K / 2)) / ln 2."
  ^double [^long K ^long n]
  (when-not (and (pos? K) (pos? n))
    (throw (ex-info "K and n must be positive" {:K K :n n})))
  (let [dk (double K)
        ck (/ (- ln-sqrt-pi (log-gamma (* 0.5 dk))) ln2)]
    (+ (* 0.5 (- dk 1.0) (/ (Math/log (double n)) ln2)) ck)))

(defn kt-split-gain
  "MDL compression gain (in bits) of encoding two segments `counts-a` and
  `counts-b` with separate KT(1/2) models instead of one merged model, minus
  optional `overhead-bits` (default 0.0)."
  (^double [counts-a counts-b] (kt-split-gain counts-a counts-b 0.0))
  (^double [counts-a counts-b overhead-bits]
   (when-not (= (count counts-a) (count counts-b))
     (throw (ex-info "split count vectors must have matching alphabet size"
                     {:k-a (count counts-a) :k-b (count counts-b)})))
   (let [merged (mapv + counts-a counts-b)]
     (- (kt-codelength-bits merged)
        (+ (kt-codelength-bits counts-a)
           (kt-codelength-bits counts-b)
           (double overhead-bits))))))

(defn- symbol-counts ^longs [symbols ^long K]
  (let [cnts (long-array K)]
    (doseq [s symbols]
      (let [i (long s)]
        (when-not (and (>= i 0) (< i K))
          (throw (ex-info "symbol out of range" {:symbol s :K K})))
        (aset cnts i (inc (aget cnts i)))))
    cnts))

(defn- scan-best-split [syms ^long K ^long min-seg]
  (let [n (count syms)
        total (symbol-counts syms K)
        l-whole (kt-codelength-bits total)
        left (long-array K)
        right (java.util.Arrays/copyOf total K)]
    (loop [i 0 best-t nil best-raw -1e300]
      (if (< i (- n min-seg))
        (let [y (long (nth syms i))
              _ (aset left y (inc (aget left y)))
              _ (aset right y (dec (aget right y)))
              t (inc i)
              raw (when (>= t min-seg)
                    (- l-whole (+ (kt-codelength-bits left) (kt-codelength-bits right))))]
          (if (and raw (> (double raw) best-raw))
            (recur (inc i) t (double raw))
            (recur (inc i) best-t best-raw)))
        [best-t best-raw]))))

(defn kt-best-split
  "Find the split index t in [min-segment, n - min-segment] maximizing KT-MDL
  net compression gain over discrete `symbols` in [0, K).
  Overhead defaults to log2(n) bits to encode the split index.
  Returns {:split-index t :raw-gain bits :net-gain bits :overhead-bits bits :split? bool}."
  ([symbols K] (kt-best-split symbols K {}))
  ([symbols K {:keys [min-segment overhead-bits min-gain]
               :or {min-segment 8 min-gain 0.0}}]
   (let [K (long K)]
     (when-not (pos? K)
       (throw (ex-info "alphabet size K must be positive" {:K K})))
     (let [syms (vec symbols)
           n (count syms)
           min-seg (max 1 (long min-segment))
           overhead (double (or overhead-bits (if (pos? n) (/ (Math/log (double n)) ln2) 0.0)))]
       (if (< n (* 2 min-seg))
         {:split-index nil :raw-gain 0.0 :net-gain (- overhead) :overhead-bits overhead :split? false}
         (let [[best-t best-raw] (scan-best-split syms K min-seg)
               net (- (double best-raw) overhead)]
           {:split-index best-t :raw-gain best-raw :net-gain net
            :overhead-bits overhead :split? (> net (double min-gain))}))))))

(defn kt-mdl-should-grow?
  "True when splitting discrete `symbols` (alphabet size `K`) yields positive
  KT-MDL net compression gain above `min-gain` bits."
  ([symbols K] (:split? (kt-best-split symbols K)))
  ([symbols K opts] (:split? (kt-best-split symbols K opts))))
