(ns holon.spiking
  "Adaptive-threshold spiking and integer-spike coding.

  Ported from SpikingBrain (BICLab/SpikingBrain-7B, W8ASpike):

  - `adaptive-threshold`: dynamic_spikes from W8ASpike/quant_linear.py:
    vth = clamp(mean(|x|) / k, 1e-5, 1e4), spike counts = round(x / vth).
  - `binary-spikes`, `ternary-spikes`, `bitwise-spikes` and `decode`: the
    SpikeCount* nodes from W8ASpike/Int2Spike/neuron.py (binary {0,1},
    ternary {-1,0,1}, bidirectional bitwise and two's-complement bitwise).

  Spike trains are vectors of long-arrays, one per virtual timestep; a linear
  layer's output is vth * sum_t 2^(T-1-t) * W s_t for bitwise coding, or
  vth * sum_t W s_t for binary/ternary."
  (:refer-clojure :exclude [abs]))

(set! *unchecked-math* true)

(defn- abs ^double [^double x] (Math/abs x))
(defn- abs-long ^long [^long x] (if (neg? x) (- x) x))

;; --- adaptive threshold (SpikingBrain W8ASpike/quant_linear.py) -----------------------------

(defn adaptive-threshold
  "Turn real activations `x` (a double-array, one group) into integer spike
  counts. vth = clamp(mean(|x|)/k, 1e-5, 1e4); counts = round(x / vth).
  Returns {:counts long-array :vth double}. Rounding is half-to-even, as
  Python's round and Java's rint."
  ([^doubles x] (adaptive-threshold x 3.0))
  ([^doubles x ^double k]
   (when-not (pos? k)
     (throw (ex-info "k must be positive" {:k k})))
   (let [n (alength x)
         total (loop [i 0 s 0.0]
                 (if (< i n)
                   (recur (inc i) (+ s (abs (aget x i))))
                   s))
         mean (if (pos? n) (/ total (double n)) 0.0)
         vth (-> (/ mean k)
                 (max 1e-5)
                 (min 1e4))
         counts (long-array n)]
     (dotimes [i n]
       (aset counts i (long (Math/rint (/ (aget x i) vth)))))
     {:counts counts :vth vth})))

(defn dequantize
  "Reconstruct floats from integer spike counts and their threshold."
  ^doubles [^longs counts ^double vth]
  (let [n (alength counts)
        out (double-array n)]
    (dotimes [i n]
      (aset out i (* (double (aget counts i)) vth)))
    out))

;; --- spike coding (SpikingBrain Int2Spike/neuron.py) ---------------------------------------

(defn net-spikes
  "Signed sum over timesteps, for binary/ternary coding. The optional arity
  takes the element count explicitly so an empty spike train decodes to zeros."
  (^longs [spikes]
   (net-spikes spikes (if (seq spikes) (alength ^longs (first spikes)) 0)))
  (^longs [spikes ^long n]
   (let [acc (long-array n)]
     (doseq [^longs s spikes]
       (let [m (min n (alength s))]
         (dotimes [i m]
           (aset acc i (+ (aget acc i) (aget s i))))))
     acc)))

(defn binary-spikes
  "Spike-count-to-binary-spike-train: non-negative counts emit 1 each step
  until exhausted. T defaults to max count.
  Returns {:encoding :binary :T T :spikes [long-array ...]}."
  ([^longs counts] (binary-spikes counts nil))
  ([^longs counts T]
   (let [n (alength counts)
         mx (loop [i 0 m 0] (if (< i n) (recur (inc i) (max m (aget counts i))) m))]
     (dotimes [i n]
       (when (neg? (aget counts i))
         (throw (ex-info "binary coding needs non-negative counts" {:index i :x (aget counts i)}))))
     (let [T (if (nil? T) mx (long T))]
       (when (neg? T) (throw (ex-info "T must be non-negative" {:T T})))
       {:encoding :binary :T T :n n
        :spikes (mapv (fn [t]
                        (let [out (long-array n)]
                          (dotimes [i n]
                            (aset out i (if (< t (aget counts i)) 1 0)))
                          out))
                      (range T))}))))

(defn ternary-spikes
  "Spike-count-to-ternary-spike-train: each step emits sign(remaining),
  positive +1, negative -1, silent 0. T defaults to max |count|.
  Returns {:encoding :ternary :T T :spikes [long-array ...]}."
  ([^longs counts] (ternary-spikes counts nil))
  ([^longs counts T]
   (let [n (alength counts)
         mx (loop [i 0 m 0]
              (if (< i n)
                (recur (inc i) (max m (abs-long (aget counts i))))
                m))
         T (if (nil? T) mx (long T))]
     (when (neg? T) (throw (ex-info "T must be non-negative" {:T T})))
     {:encoding :ternary :T T :n n
      :spikes (mapv (fn [t]
                      (let [out (long-array n)]
                        (dotimes [i n]
                          (let [x (aget counts i)]
                            (aset out i (cond
                                          (and (pos? x) (< t x)) 1
                                          (and (neg? x) (< t (- x))) -1
                                          :else 0))))
                        out))
                    (range T))})))

(defn- bit-length ^long [^long n]
  (loop [v (abs-long n) bits 0]
    (if (zero? v) bits (recur (quot v 2) (inc bits)))))

(defn- bitwise-T ^long [^longs counts ^boolean bidirectional? ^boolean two-complement?]
  ;; The Python default is computed from a tensor's global max; this is the
  ;; single-vector equivalent.
  (let [n (alength counts)
        mx (loop [i 0 m 0]
             (if (< i n) (recur (inc i) (max m (abs-long (aget counts i)))) m))
        bl (bit-length mx)]
    (if two-complement?
      (max 2 (inc bl))
      (max 1 bl))))

(defn bitwise-spikes
  "Bitwise spike coding, one bit (MSB first) per virtual timestep.

  - default: non-negative counts, bits are 0/1.
  - :bidirectional? true: sign-magnitude bits, negative counts emit -1 for
    set bits (so the weighted sum decodes to the signed count).
  - :two-complement? true: negative counts use two's complement over T bits
    (and :bidirectional? must be false).

  Returns {:encoding :bitwise :T T :spikes [...] :bidirectional? b :two-complement? tc}."
  ([^longs counts] (bitwise-spikes counts {}))
  ([^longs counts {:keys [T bidirectional? two-complement?]
                   :or {bidirectional? false two-complement? false}}]
   (let [n (alength counts)
         T (if (nil? T) (bitwise-T counts bidirectional? two-complement?) (long T))
         b (boolean bidirectional?)
         tc (boolean two-complement?)]
     (when (<= T 0) (throw (ex-info "T must be positive" {:T T})))
     (when (and b tc)
       (throw (ex-info "bidirectional sign-magnitude and two's complement are separate codings" {})))
     (when (> T 62)
       (throw (ex-info "T too large for this port" {:T T})))
     (doseq [i (range n)]
       (let [x (aget counts i)]
         (when (and (not b) (not tc) (neg? x))
           (throw (ex-info "unsigned bitwise coding needs non-negative counts" {:index i :x x})))
         (when (and b (>= (abs-long x) (bit-shift-left 1 T)))
           (throw (ex-info "count does not fit in T bits" {:index i :x x :T T})))
         (when (and tc (or (>= x (bit-shift-left 1 (dec T))) (< x (- (bit-shift-left 1 (dec T))))))
           (throw (ex-info "count does not fit in T-bit two's complement" {:index i :x x :T T})))))
     (let [spikes (mapv (fn [t]
                          (let [weight (bit-shift-left 1 (- T 1 t))
                                out (long-array n)]
                            (dotimes [i n]
                              (let [x (aget counts i)]
                                (cond
                                  b (let [neg? (neg? x)
                                          bit (if (zero? (bit-and (quot (abs-long x) weight) 1)) 0 1)]
                                      (aset out i (if neg? (- bit) bit)))
                                  tc (let [u (if (neg? x) (+ x (bit-shift-left 1 T)) x)]
                                       (aset out i (if (zero? (bit-and (quot u weight) 1)) 0 1)))
                                  :else (aset out i (if (zero? (bit-and (quot x weight) 1)) 0 1)))))
                            out))
                        (range T))]
       {:encoding :bitwise :T T :n n :spikes spikes
        :bidirectional? b :two-complement? tc}))))

(defn decode
  "Decode a spike train returned by one of the encoding functions back to
  integer counts."
  ^longs [encoded]
  (let [{:keys [encoding T spikes two-complement? n]} encoded
        n (long (or n (if (seq spikes) (alength ^longs (first spikes)) 0)))
        out (long-array n)]
    (cond
      (or (= encoding :binary) (= encoding :ternary))
      (let [s (net-spikes spikes n)]
        (dotimes [i n] (aset out i (aget s i)))
        out)

      (= encoding :bitwise)
      (do
        (dotimes [t (long T)]
          (let [^longs st (nth spikes t)
                weight (bit-shift-left 1 (- (long T) 1 t))]
            (dotimes [i n]
              (aset out i (+ (aget out i) (* (aget st i) weight))))))
        (when two-complement?
          (let [^longs msb (first spikes)
                span (bit-shift-left 1 (long T))]
            (dotimes [i n]
              (when (= 1 (aget msb i))
                (aset out i (- (aget out i) span))))))
        out)

      :else (throw (ex-info "unknown spike encoding" {:encoding encoding})))))

(defn firing-rate
  "Average |spike| per element per timestep (Int2Spike firing_rate)."
  ^double [encoded]
  (let [{:keys [T spikes]} encoded
        total (reduce (fn [acc ^longs s]
                        (+ (long acc)
                           (loop [i 0 a 0]
                             (if (< i (alength s))
                               (recur (inc i) (+ (long a) (abs-long (aget s i))))
                               a))))
                      0 spikes)
        elems (* (max 1 (if (seq spikes) (alength ^longs (first spikes)) 1)) (max 1 (long T)))]
    (/ (double total) (double elems))))

;; --- event-driven accumulation (Int2Spike spike_matmul) -----------------------------------

(defn sparsity
  "Fraction of zero slots in a spike train."
  ^double [encoded]
  (let [{:keys [T spikes]} encoded
        slots (reduce (fn [acc ^longs s] (+ (long acc) (alength s))) 0 spikes)]
    (if (or (zero? slots) (zero? (long T)))
      1.0
      (let [nz (reduce (fn [acc ^longs s]
                         (+ (long acc)
                            (loop [i 0 c 0]
                              (if (< (long i) (alength s))
                                (recur (inc i) (if (zero? (aget s i)) c (inc c)))
                                c))))
                       0 spikes)]
        (- 1.0 (/ (double nz) (double slots)))))))

(defn linear-from-counts
  "Dense linear layer over integer spike counts: y_j = sum_i counts[i] * w[j,i].
  Weights are a flat double-array, class-major (out-dim x in-dim)."
  ^doubles [^longs counts ^doubles w ^long out-dim ^long in-dim]
  (let [y (double-array out-dim)]
    (dotimes [j out-dim]
      (let [off (* (long j) in-dim)]
        (loop [i 0 acc 0.0]
          (if (< (long i) in-dim)
            (let [c (aget counts i)]
              (recur (inc i) (if (zero? c) acc (+ acc (* (double c) (aget w (+ off i)))))))
            (aset y j acc)))))
    y))

(defn spike-accumulate
  "Event-driven equivalent of `linear-from-counts`: accumulate weighted
  synapses only for nonzero spikes,

      y_j = sum_t scale_t * sum_i s_t[i] * w[j,i],

  where scale_t is 1 for binary/ternary trains, 2^(T-1-t) for unsigned or
  bidirectional bitwise trains, and negative 2^(T-1) for the sign bit of a
  two's-complement train (then 2^(T-1-t) for the remaining bits). The decoded
  counts of `encoded` times W equals the dense result for every encoding,
  including two's complement, so the sparse path replaces multiplications by
  additions and skips silent events."
  ^doubles [encoded ^doubles w ^long out-dim ^long in-dim]
  (let [{:keys [encoding T spikes two-complement?]} encoded
        y (double-array out-dim)
        T (long T)]
    (dotimes [t T]
      (let [^longs s (nth spikes (int t))
            weight (if (= encoding :bitwise)
                     (if (and two-complement? (zero? t))
                       (- (bit-shift-left 1 (dec T)))
                       (bit-shift-left 1 (- T 1 t)))
                     1)]
        (dotimes [i in-dim]
          (let [v (aget s i)]
            (when (not= v 0)
              (let [scale (* (double weight) (double v))]
                (dotimes [j out-dim]
                  (aset y j (+ (aget y j)
                               (* scale (aget w (+ (* (long j) in-dim) i))))))))))))
    y))

(defn dequantized-linear
  "Output of a linear layer after adaptive-threshold spiking:
  vth * (dense or event-driven) accumulation of counts."
  ^doubles [encoded ^doubles w ^long out-dim ^long in-dim ^double vth]
  (let [^doubles y (spike-accumulate encoded w out-dim in-dim)
        out (double-array out-dim)]
    (dotimes [j out-dim] (aset out j (* vth (aget y j))))
    out))

;; --- E.10 Galushkin (1974): arctan surrogate gradient for hard thresholds ---

(defn heaviside
  "Hard spiking threshold H(u) = 1.0 if u >= 0 else 0.0."
  ^double [^double u]
  (if (>= u 0.0) 1.0 0.0))

(defn atan-surrogate
  "Galushkin (1974) / SpikingJelly ATan surrogate derivative for H(u):
    dH/du ~= (B / pi) / (1 + (B * u)^2),  B = (pi / 2) * alpha.
  Default alpha = 2.0 gives B = pi and derivative 1 / (1 + (pi * u)^2)."
  (^double [^double u] (atan-surrogate u 2.0))
  (^double [^double u ^double alpha]
   (when-not (and (pos? alpha) (Double/isFinite alpha))
     (throw (ex-info "atan-surrogate alpha must be finite and positive" {:alpha alpha})))
   (let [b (* 0.5 Math/PI alpha)
         bu (* b u)]
     (/ (* 0.5 alpha) (+ 1.0 (* bu bu))))))

(defn spiking-layer-forward
  "Forward pass of a hard-threshold spiking linear layer:
    u_j = b_j + sum_i W[j, i] * x_i,   h_j = H(u_j) in {0.0, 1.0}.
  `layer` is {:w double-array :b double-array :out-dim long :in-dim long}.
  Returns {:pre double-array :spikes double-array}."
  [{:keys [^doubles w ^doubles b ^long out-dim ^long in-dim]} ^doubles x]
  (when-not (and (= (alength x) in-dim)
                 (= (alength b) out-dim)
                 (= (alength w) (* out-dim in-dim)))
    (throw (ex-info "spiking-layer-forward dimension mismatch"
                    {:in-dim in-dim :out-dim out-dim
                     :x (alength x) :b (alength b) :w (alength w)})))
  (let [pre (double-array out-dim)
        spikes (double-array out-dim)]
    (dotimes [j out-dim]
      (let [off (* j in-dim)
            u (loop [i 0 acc (aget b j)]
                (if (< i in-dim)
                  (recur (inc i) (+ acc (* (aget w (+ off i)) (aget x i))))
                  acc))]
        (aset pre j u)
        (aset spikes j (heaviside u))))
    {:pre pre :spikes spikes}))

(defn spiking-layer-backward
  "Backward pass through a hard-threshold spiking layer using Galushkin's ATan
  surrogate gradient. `layer` is {:w :out-dim :in-dim :alpha (default 2.0)}.
  Returns {:d-w double-array :d-b double-array :d-x double-array :d-pre double-array}."
  [{:keys [^doubles w ^long out-dim ^long in-dim alpha] :or {alpha 2.0}}
   ^doubles x ^doubles pre ^doubles d-spikes]
  (when-not (and (= (alength x) in-dim)
                 (= (alength pre) out-dim)
                 (= (alength d-spikes) out-dim)
                 (= (alength w) (* out-dim in-dim)))
    (throw (ex-info "spiking-layer-backward dimension mismatch"
                    {:in-dim in-dim :out-dim out-dim
                     :x (alength x) :pre (alength pre)
                     :d-spikes (alength d-spikes) :w (alength w)})))
  (let [d-pre (double-array out-dim)
        d-w (double-array (* out-dim in-dim))
        d-b (double-array out-dim)
        d-x (double-array in-dim)
        a (double alpha)]
    (dotimes [j out-dim]
      (let [du (* (aget d-spikes j) (atan-surrogate (aget pre j) a))
            off (* j in-dim)]
        (aset d-pre j du)
        (aset d-b j du)
        (dotimes [i in-dim]
          (aset d-w (+ off i) (* du (aget x i)))
          (aset d-x i (+ (aget d-x i) (* du (aget w (+ off i))))))))
    {:d-w d-w :d-b d-b :d-x d-x :d-pre d-pre}))
