(ns holon.memory.gla
  "A tiny trainable Gated Linear Attention (GLA) block, the gradient-trained
  side of the compressed-memory expert (SpikingBrain eqs. 10-11), with the
  ingredients that made the Mamba-lite baseline strong:

      emb_t   = E[token_t]                                   (d-in)
      e_t     = conv1d-depthwise-causal(emb_t, kernel 3)      (d-in)
      q_t, k_t, v_t, z_t = W_q e_t, W_k e_t, W_v e_t, W_g e_t + b_g
      g_t     = sigmoid(z_t)
      S_t[j,l] = g_t[j] * S_{t-1}[j,l] + k_t[j] * v_t[l]      (dk x dv state)
      o_pre_t = q_t^T S_t                                      (dv)
      out_swa_t = causal windowed attention(W_qa e_t, W_ka e_t, W_va e_t, b_lag)
      o_t     = (o_pre_t + out_swa_t) * silu(W_z e_t + b_z)    (dv)
      up_t, gate_t = W_up o_t + b_up, W_gate o_t + b_gate      (d-ff, optional)
      o'_t    = o_t + W_down (silu(gate_t) * up_t) + b_down    (dv, d-ff > 0)
      rms_t   = RMSNorm(o'_t; rms_g)                           (dv)
      logits_t = W_o rms_t + b_o

  The optional sliding-window branch (:swa-window W, default 0 disables;
  :d-swa query/key width, default d-v) scores causal lags 0..W-1 with a
  learned per-lag bias and sums the window values into o_t before the SiLU
  gate. Streaming keeps a ring buffer of the last W keys and values.

  Forward and backward through the causal convolution, gate, recurrence and
  readout are hand-written loops (no autograd) and gradient-checked against
  finite differences. Parameters are flat double-arrays updated in place;
  Adam state lives alongside them. Sequence length is unlimited (BPTT over
  the sequence given); the state is constant-size, independent of length.
  This is the gradient glue of the proposal, not the main learner."
  (:require [holon.arrays :as arrays]
            [holon.memory.gla.backend :as backend]
            [holon.memory.gla.layout :as layout]
            [holon.memory.gla.tied :as tied]
            [holon.rng :as rng]
            [holon.spiking :as spk]
            [jolt.native :refer [native defnative]]))

(set! *unchecked-math* true)

(defn- zeros ^doubles [^long n] (double-array n))

(defn- copy-doubles ^doubles [^doubles src]
  (let [n (alength src)
        out (double-array n)]
    (System/arraycopy src 0 out 0 n)
    out))

(defn- ones ^doubles [^long n]
  (let [a (double-array n)]
    (dotimes [i n] (aset a i 1.0))
    a))

(def ^:private double-array-class (Class/forName "[D"))
(def ^:private long-array-class (Class/forName "[J"))

(defn- fill-uniform! ^doubles [^doubles a ^double scale ^longs r]
  (dotimes [i (alength a)]
    (aset a i (* scale (- (* 2.0 (rng/next-double! r)) 1.0))))
  a)

(defn- validate-init-dims!
  [{:keys [V di dk dv K dff W dswa]}]
  (when-not (and (pos? V) (pos? di) (pos? dk) (pos? dv))
    (throw (ex-info "GLA dimensions must be positive"
                    {:vocab V :d-in di :d-k dk :d-v dv})))
  (when (< K 1)
    (throw (ex-info "conv-kernel must be at least 1" {:conv-kernel K})))
  (when (< dff 0)
    (throw (ex-info "d-ff must be non-negative" {:d-ff dff})))
  (when (< W 0)
    (throw (ex-info "swa-window must be non-negative" {:swa-window W})))
  (when (< dswa 1)
    (throw (ex-info "d-swa must be positive" {:d-swa dswa}))))

(defn- validate-gate-opts! [gate-mode tied-gate-activation]
  (when-not (contains? #{:independent :tied} gate-mode)
    (throw (ex-info "gate-mode must be :independent or :tied"
                    {:gate-mode gate-mode})))
  (when-not (contains? #{:sigmoid :relu} tied-gate-activation)
    (throw (ex-info "tied-gate-activation must be :sigmoid or :relu"
                    {:tied-gate-activation tied-gate-activation}))))

(defn- validate-arch-opts! [qk-activation branch-norm]
  (when-not (contains? #{:none :relu :sigmoid} qk-activation)
    (throw (ex-info "qk-activation must be :none, :relu or :sigmoid"
                    {:qk-activation qk-activation})))
  (when (and (some? branch-norm) (not (boolean? branch-norm)))
    (throw (ex-info "branch-norm must be boolean"
                    {:branch-norm branch-norm}))))

(defn- validate-swa-opts! [^long W swa-sinks]
  (when-not (and (integer? swa-sinks) (<= 0 (long swa-sinks) 4))
    (throw (ex-info "swa-sinks must be an integer in [0, 4]"
                    {:swa-sinks swa-sinks})))
  (when (and (zero? W) (pos? (long swa-sinks)))
    (throw (ex-info "swa-sinks requires swa-window > 0"
                    {:swa-window W :swa-sinks swa-sinks}))))

(defn init-model
  "Create a GLA model. Options: :vocab :d-in :d-k :d-v :seed :conv-kernel
  (causal depthwise conv width, default 3; 1 disables the conv), :d-ff
  (SwiGLU FFN hidden width, default 0 disables the FFN), :swa-window
  (causal sliding-window width, default 0 disables SWA), :d-swa (query/key
  width of the SWA branch, default d-v), :branch-norm (default false; RMS
  normalize linear-attention and SWA branches separately with learnable gains
  before combining), :qk-activation (:none default, :relu or :sigmoid),
  :gate-mode (:independent default; :tied uses k as write gate and 1-k as
  forget gate without Wg/bg/Wr/br), :tied-gate-activation (:sigmoid default
  or :relu for the tied k gate), :swa-sinks (0 default disables; 1-4 learnable
  always-attendable SWA sink key/value slots, requires swa-window > 0), and
  :backend (:native default or :gpu, with reported native fallback when GPU
  capabilities are unavailable)."
  [{:keys [vocab d-in d-k d-v seed conv-kernel d-ff swa-window d-swa
           branch-norm qk-activation gate-mode tied-gate-activation swa-sinks
           backend]
    :or {vocab 8 d-in 8 d-k 6 d-v 4 seed 42 conv-kernel 3 d-ff 0 swa-window 0
         qk-activation :none gate-mode :independent
         tied-gate-activation :sigmoid swa-sinks 0 backend :native}}]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long d-ff)
        W (long swa-window)
        dswa (long (or d-swa dv))
        bnorm? (boolean branch-norm)
        ns (long swa-sinks)
        tied? (= :tied gate-mode)]
    (validate-init-dims! {:V V :di di :dk dk :dv dv :K K :dff dff :W W
                          :dswa dswa})
    (validate-arch-opts! qk-activation branch-norm)
    (validate-gate-opts! gate-mode tied-gate-activation)
    (validate-swa-opts! W swa-sinks)
    (let [r (rng/make-rng seed)
          sc-in (/ 1.0 (Math/sqrt (double di)))
          sc-o (/ 1.0 (Math/sqrt (double dv)))
          sc-ffn (/ 1.0 (Math/sqrt (double dv)))
          sc-ffn-down (if (pos? dff) (/ 1.0 (Math/sqrt (double dff))) 1.0)
          conv-k (double-array (* di K))]
      ;; start near an exponential-decay FIR (strong at lag 0, weaker later)
      (dotimes [i di]
        (dotimes [l K]
          (aset conv-k (+ (* (long i) K) l)
                (* (Math/pow 0.5 (double l)) (if (= l 0) 0.7 0.3)))))
      ;; Draw parameters in an explicit fixed order; drawing inside a map
      ;; literal would depend on evaluation order. FFN draws come after the
      ;; base block and SWA draws after FFN, so disabled branches do not
      ;; perturb earlier initialization.
      (let [E (fill-uniform! (zeros (* V di)) 0.3 r)
            Wq (fill-uniform! (zeros (* dk di)) sc-in r)
            Wk (fill-uniform! (zeros (* dk di)) sc-in r)
            Wv (fill-uniform! (zeros (* dv di)) sc-in r)
            Wg (fill-uniform! (zeros (* dk di)) sc-in r)
            Wz (fill-uniform! (zeros (* dv di)) sc-in r)
            Wr (fill-uniform! (zeros (* dv di)) sc-in r)
            Wo (fill-uniform! (zeros (* V dv)) sc-o r)
            Wup (when (pos? dff) (fill-uniform! (zeros (* dff dv)) sc-ffn r))
            Wgate (when (pos? dff) (fill-uniform! (zeros (* dff dv)) sc-ffn r))
            Wdown (when (pos? dff) (fill-uniform! (zeros (* dv dff)) sc-ffn-down r))
            Wqa (when (pos? W) (fill-uniform! (zeros (* dswa di)) sc-in r))
            Wka (when (pos? W) (fill-uniform! (zeros (* dswa di)) sc-in r))
            Wva (when (pos? W) (fill-uniform! (zeros (* dv di)) sc-in r))
            rms-g (let [g (double-array dv)] (dotimes [i dv] (aset g i 1.0)) g)
            base0 {:E E
                   :conv-k conv-k
                   :conv-b (zeros di)
                   :Wq Wq
                   :Wk Wk
                   :Wv Wv
                   :Wz Wz
                   :bz (zeros dv)
                   :rms-g rms-g
                   :Wo Wo
                   :bo (zeros V)}
            base-params (cond-> base0
                          (not tied?) (assoc :Wg Wg :bg (zeros dk)
                                             :Wr Wr :br (zeros dv)))
            params (cond-> base-params
                     (pos? dff) (assoc :Wup Wup :bup (zeros dff)
                                       :Wgate Wgate :bgate (zeros dff)
                                       :Wdown Wdown :bdown (zeros dv))
                     (pos? W) (assoc :Wqa Wqa :Wka Wka :Wva Wva
                                     :b_lag (zeros W))
                     bnorm? (assoc :norm-gla-g (ones dv))
                     (and bnorm? (pos? W)) (assoc :norm-swa-g (ones dv))
                     (pos? ns) (assoc :swa-sink-k (zeros (* ns dswa))
                                      :swa-sink-v (zeros (* ns dv))))]
        (backend/resolve-backend
         {:vocab V :d-in di :d-k dk :d-v dv :conv-kernel K :d-ff dff
          :swa-window W :d-swa dswa :swa-sinks ns :branch-norm bnorm?
          :qk-activation qk-activation :gate-mode gate-mode
          :tied-gate-activation tied-gate-activation :params params
          :opt (into {} (for [k (keys params)]
                          [k {:m (zeros (alength ^doubles (get params k)))
                              :v (zeros (alength ^doubles (get params k)))}]))
          :step 0 :backend backend})))))

(defn- sigmoid ^double [^double x]
  (if (>= x 0.0)
    (/ 1.0 (+ 1.0 (Math/exp (- x))))
    (let [e (Math/exp x)] (/ e (+ 1.0 e)))))

(defn- softmax ^doubles [^doubles z]
  (let [n (alength z)
        mx (loop [i 0 m (- (Double/MAX_VALUE))]
             (if (< i n) (recur (inc i) (Math/max (double m) (aget z i))) m))
        out (double-array n)
        total (loop [i 0 s 0.0]
                (if (< i n)
                  (let [e (Math/exp (- (aget z i) mx))]
                    (aset out i e)
                    (recur (inc i) (+ s e)))
                  s))]
    (dotimes [i n] (aset out i (/ (aget out i) total)))
    out))

(defn param-count
  "Total number of scalar parameters in a GLA model, matching the flat
  arrays in :params."
  ^long [{:keys [params]}]
  (reduce (fn [^long acc k]
            (+ acc (alength ^doubles (get params k))))
          0 (keys params)))

(defn- bnorm-flags ^long [branch-norm ^long ns]
  (+ (if branch-norm 1 0) (* 2 ns)))

(defn- qk-mode ^long [qk]
  (case (or qk :none)
    :none 0
    :relu 1
    :sigmoid 2
    (throw (ex-info "invalid qk-activation" {:qk-activation qk}))))

(defnative native-sigmoid [x]
  (if (not= x x)
    x
    (if (>= x 0.0)
      (/ 1.0 (+ 1.0 (Math/exp (- x))))
      (let [e (Math/exp x)]
        (/ e (+ 1.0 e))))))

(defnative ^double native-qk [x mode]
  (if (= mode 0) x
      (if (= mode 1) (if (< x 0.0) 0.0 x) (native-sigmoid x))))

(defnative native-norm-gate [dv base scratch norm-g]
  (let [out (+ base (* 4 dv))
        sq (loop [l 0 s 0.0]
             (if (< l dv)
               (let [vv (aget scratch (+ out l))]
                 (recur (inc l) (+ s (* vv vv))))
               s))
        r (Math/sqrt (+ 1e-5 (/ sq (double dv))))]
    (dotimes [l dv]
      (let [raw (aget scratch (+ out l))
            v (* raw (/ 1.0 r) (aget norm-g l))]
        (aset scratch (+ out l)
              (* v (aget scratch (+ base (* 2 dv) l))))))))

(defnative native-lin-raw [ctx B]
  (let [dv (aget ctx 0) dk (aget ctx 1) t (aget ctx 11)
        bQ (aget ctx 4) bS (aget ctx 5) bOPre (aget ctx 6)
        dkdv (* dk dv) dkoff (* t dk) dkdvoff (* t dkdv) dvoff (* t dv)]
    (dotimes [l dv]
      (aset B (+ bOPre dvoff l)
            (loop [j 0 acc 0.0]
              (if (< j dk)
                (recur (inc j)
                       (+ acc (* (aget B (+ bQ dkoff j))
                                 (aget B (+ bS dkdvoff (* j dv) l)))))
                acc))))))

(defnative ^double native-rms [dv arr off]
  (let [sq (loop [l 0 s 0.0]
             (if (< l dv)
               (let [vv (aget arr (+ off l))]
                 (recur (inc l) (+ s (* vv vv))))
               s))]
    (Math/sqrt (+ 1e-5 (/ sq (double dv))))))

(defnative native-gate-default [ctx B rctx]
  (let [dv (aget ctx 0) W (aget ctx 2) t (aget ctx 11)
        bOPre (aget ctx 6) bOGated (aget ctx 7) bSil (aget ctx 8)
        dvoff (* t dv)]
    (dotimes [l dv]
      (let [lin (aget B (+ bOPre dvoff l))
            val (if (> W 0) (+ lin (aget rctx (+ 2 l))) lin)]
        (aset B (+ bOPre dvoff l) val)
        (aset B (+ bOGated dvoff l) (* val (aget B (+ bSil dvoff l))))))))

(defnative native-gate-norm [ctx P B rctx]
  (let [dv (aget ctx 0) W (aget ctx 2) t (aget ctx 11)
        bOPre (aget ctx 6) bOGated (aget ctx 7) bSil (aget ctx 8)
        oNormGla (aget ctx 9) oNormSwa (aget ctx 10)
        dvoff (* t dv) rlin (aget rctx 0) rswa (aget rctx 1)]
    (dotimes [l dv]
      (let [lin (aget B (+ bOPre dvoff l))
            val (+ (* lin (/ 1.0 rlin) (aget P (+ oNormGla l)))
                   (if (> W 0)
                     (* (aget rctx (+ 2 l)) (/ 1.0 rswa)
                        (aget P (+ oNormSwa l)))
                     0.0))]
        (aset B (+ bOPre dvoff l) val)
        (aset B (+ bOGated dvoff l) (* val (aget B (+ bSil dvoff l))))))))


(defnative native-swa-window-score [ctx B P rctx]
  (let [t (aget ctx 11) W (aget ctx 2) dswa (aget ctx 13) dv (aget ctx 0)
        nwin (if (>= (+ t 1) W) W (+ t 1))
        inv (/ 1.0 (Math/sqrt (double dswa)))
        sbase (+ 2 dv) bQswa (aget ctx 16) bKswa (aget ctx 17)
        oBLag (aget ctx 22) qbase (* t dswa)]
    (dotimes [lag nwin]
      (let [kbase (* (- t lag) dswa)
            dotv (loop [j 0 acc 0.0]
                   (if (< j dswa)
                     (recur (inc j)
                            (+ acc (* (aget B (+ bQswa (+ qbase j)))
                                      (aget B (+ bKswa (+ kbase j))))))
                     acc))]
        (aset rctx (+ sbase lag) (+ (* dotv inv) (aget P (+ oBLag lag))))))))

(defnative native-swa-sink-score [ctx B P rctx]
  (let [t (aget ctx 11) W (aget ctx 2) ns (aget ctx 14) dswa (aget ctx 13) dv (aget ctx 0)
        nwin (if (>= (+ t 1) W) W (+ t 1))
        inv (/ 1.0 (Math/sqrt (double dswa)))
        sbase (+ 2 dv) bQswa (aget ctx 16) oSinkK (aget ctx 24)
        qbase (* t dswa)]
    (dotimes [s ns]
      (let [off (* s dswa)
            dotv (loop [j 0 acc 0.0]
                   (if (< j dswa)
                     (recur (inc j)
                            (+ acc (* (aget B (+ bQswa (+ qbase j)))
                                      (aget P (+ oSinkK (+ off j))))))
                     acc))]
        (aset rctx (+ sbase (+ nwin s)) (* dotv inv))))))

(defnative native-swa-softmax [ctx rctx]
  (let [t (aget ctx 11) W (aget ctx 2) ns (aget ctx 14) dv (aget ctx 0)
        sbase (+ 2 dv)
        nwin (if (>= (+ t 1) W) W (+ t 1))
        ntot (+ nwin ns)
        mx (loop [i 0 m (aget rctx sbase)]
             (if (< i ntot)
               (let [v (aget rctx (+ sbase i))]
                 (recur (inc i) (if (> v m) v m)))
               m))
        total (loop [i 0 s 0.0]
                (if (< i ntot)
                  (let [ev (Math/exp (- (aget rctx (+ sbase i)) mx))]
                    (aset rctx (+ sbase i) ev)
                    (recur (inc i) (+ s ev)))
                  s))]
    (dotimes [i ntot]
      (aset rctx (+ sbase i) (/ (aget rctx (+ sbase i)) total)))))

(defnative native-swa-window-values [ctx B rctx]
  (let [t (aget ctx 11) W (aget ctx 2) dv (aget ctx 0) sbase (+ 2 dv)
        nwin (if (>= (+ t 1) W) W (+ t 1)) bVswa (aget ctx 18)]
    (dotimes [l dv]
      (aset rctx (+ 2 l)
            (loop [lag 0 s 0.0]
              (if (< lag nwin)
                (let [vbase (* (- t lag) dv)]
                  (recur (inc lag)
                         (+ s (* (aget rctx (+ sbase lag))
                                 (aget B (+ bVswa (+ vbase l)))))))
                s))))))

(defnative native-swa-add-sinks [ctx rctx P]
  (let [t (aget ctx 11) W (aget ctx 2) ns (aget ctx 14) dv (aget ctx 0)
        sbase (+ 2 dv) oSinkV (aget ctx 25)
        nwin (if (>= (+ t 1) W) W (+ t 1))]
    (dotimes [l dv]
      (loop [si 0 s (aget rctx (+ 2 l))]
        (if (< si ns)
          (let [sv (aget P (+ oSinkV (+ (* si dv) l)))]
            (recur (inc si)
                   (+ s (* (aget rctx (+ sbase (+ nwin si))) sv))))
          (aset rctx (+ 2 l) s))))))

(def ^:private base-buf-keys layout/base-buf-keys)
(def ^:private buf-keys layout/buf-keys)

(defn- param-keys-for [^long dff ^long W bnorm? ^long ns]
  (layout/param-keys-for dff W bnorm? ns))

(defn- param-size ^long
  [k ^long V ^long di ^long dk ^long dv ^long K ^long dff ^long dswa ^long W ^long ns]
  (layout/param-size k V di dk dv K dff dswa W ns))

(defn- param-layout [V di dk dv K dff dswa W bnorm? ns]
  (layout/param-layout V di dk dv K dff dswa W bnorm? ns))

(defn- buf-layout [V di dk dv T W dswa]
  (layout/buf-layout V di dk dv T W dswa))

(defn- pack-params ^doubles [offsets total params]
  (layout/pack-params offsets total params))

(defn- forward-region
  "Flat-buffer GLA forward over tokens. Reads packed parameters P and writes
  activations (including logits) into B."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long T
   ^long W ^long dswa ^long bnorm ^long qkmode
   ^longs toks ^longs tgts ^doubles P ^doubles B ^longs ctx ^doubles rctx]
  (native ^{:specialize [V di dk dv K T] :max-variants 16}
           [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long T
            ^long W ^long dswa ^long bnorm ^long qkmode
            ^longs toks ^longs tgts ^doubles P ^doubles B ^longs ctx ^doubles rctx]
    (let [dkdv (* dk dv)
          bn (bit-and bnorm 1)
          ns (bit-shift-right bnorm 1)
          oE 0
          oConvK (* V di)
          oConvB (+ oConvK (* di K))
          oWq (+ oConvB di)
          oWk (+ oWq (* dk di))
          oWv (+ oWk (* dk di))
          oWg (+ oWv (* dv di))
          oBg (+ oWg (* dk di))
          oWz (+ oBg dk)
          oBz (+ oWz (* dv di))
          oWr (+ oBz dv)
          oBr (+ oWr (* dv di))
          oRms (+ oBr dv)
          oWo (+ oRms dv)
          oBo (+ oWo (* V dv))
          oWup (+ oBo V)
          oBup (+ oWup (* dff dv))
          oWgate (+ oBup dff)
          oBgate (+ oWgate (* dff dv))
          oWdown (+ oBgate dff)
          oBdown (+ oWdown (* dv dff))
          oWqa (if (> dff 0) (+ oBdown dv) (+ oBo V))
          oWka (+ oWqa (* dswa di))
          oWva (+ oWka (* dswa di))
          oBLag (+ oWva (* dv di))
          oAfterSwa (if (> W 0) (+ oBLag W) oWqa)
          oNormGla oAfterSwa
          oNormSwa (+ oNormGla dv)
          oAfterNorm (+ oNormGla (if (= bn 1) dv 0))
          oAfterNormSwa (+ oAfterNorm (if (and (= bn 1) (> W 0)) dv 0))
          oSinkK oAfterNormSwa
          oSinkV (+ oSinkK (* ns dswa))
          bEmb 0
          bE (+ bEmb (* T di))
          bQ (+ bE (* T di))
          bK (+ bQ (* T dk))
          bV (+ bK (* T dk))
          bZ (+ bV (* T dv))
          bG (+ bZ (* T dk))
          bZg (+ bG (* T dk))
          bSil (+ bZg (* T dv))
          bS (+ bSil (* T dv))
          bRgate (+ bS (* T dkdv))
          bOPre (+ bRgate (* T dv))
          bOGated (+ bOPre (* T dv))
          bONorm (+ bOGated (* T dv))
          bRms (+ bONorm (* T dv))
          bLogits (+ bRms T)
          bProbs (+ bLogits (* T V))
          bQswa (+ bProbs (* T V))
          bKswa (+ bQswa (* T (if (> W 0) dswa 0)))
          bVswa (+ bKswa (* T (if (> W 0) dswa 0)))
          ctx (do (aset ctx 0 dv) (aset ctx 1 dk) (aset ctx 2 W) (aset ctx 3 bnorm)
                  (aset ctx 4 bQ) (aset ctx 5 bS) (aset ctx 6 bOPre)
                  (aset ctx 7 bOGated) (aset ctx 8 bSil) (aset ctx 9 oNormGla)
                  (aset ctx 10 oNormSwa) (aset ctx 12 di) (aset ctx 13 dswa)
                  (aset ctx 14 ns) (aset ctx 15 bE) (aset ctx 16 bQswa)
                  (aset ctx 17 bKswa) (aset ctx 18 bVswa) (aset ctx 19 oWqa)
                  (aset ctx 20 oWka) (aset ctx 21 oWva) (aset ctx 22 oBLag)
                  (aset ctx 24 oSinkK) (aset ctx 25 oSinkV) ctx)
          ffn-up (double-array (if (> dff 0) dff 1))
          ffn-gate (double-array (if (> dff 0) dff 1))
          ffn-h (double-array (if (> dff 0) dff 1))
          ffn-o (double-array dv)]
      (loop [t 0]
        (if (< t T)
          (let [tok (aget toks t)
                _ (aset ctx 11 t)
                toff (* tok di)
                eoff (* t di)
                dkoff (* t dk)
                dvoff (* t dv)
                dkdvoff (* t dkdv)
                voff (* t V)]
            (dotimes [i di]
              (aset B (+ bEmb eoff i) (aget P (+ oE toff i))))
            (dotimes [i di]
              (let [base (* i K)]
                (loop [l 0 acc (aget P (+ oConvB i))]
                  (if (< l K)
                    (let [t2 (- t l)]
                      (if (>= t2 0)
                        (let [pt (aget toks t2)
                              pv (aget P (+ oE (* pt di) i))]
                          (recur (inc l)
                                 (+ acc (* (aget P (+ oConvK base l)) pv))))
                        (recur (inc l) acc)))
                    (aset B (+ bE eoff i) acc)))))
            (if (> W 0)
              (do
                (dotimes [j dswa]
                  (let [off (* j di)]
                    (loop [i 0 aq 0.0]
                      (if (< i di)
                        (let [ei (aget B (+ bE eoff i))]
                          (recur (inc i)
                                 (+ aq (* (aget P (+ oWqa (+ off i))) ei))))
                        (aset B (+ bQswa (+ (* t dswa) j)) aq)))))
                (dotimes [j dswa]
                  (let [off (* j di)]
                    (loop [i 0 ak 0.0]
                      (if (< i di)
                        (let [ei (aget B (+ bE eoff i))]
                          (recur (inc i)
                                 (+ ak (* (aget P (+ oWka (+ off i))) ei))))
                        (aset B (+ bKswa (+ (* t dswa) j)) ak)))))
                (dotimes [l dv]
                  (let [off (* l di)]
                    (loop [i 0 av 0.0]
                      (if (< i di)
                        (let [ei (aget B (+ bE eoff i))]
                          (recur (inc i)
                                 (+ av (* (aget P (+ oWva (+ off i))) ei))))
                        (aset B (+ bVswa (+ (* t dv) l)) av)))))
                (native-swa-window-score ctx B P rctx)
                (native-swa-sink-score ctx B P rctx)
                (native-swa-softmax ctx rctx)
                (native-swa-window-values ctx B rctx)
                (native-swa-add-sinks ctx rctx P))
              nil)
            (dotimes [j dk]
              (let [off (* j di)]
                (loop [i 0 aq 0.0 ak 0.0 aw 0.0]
                  (if (< i di)
                    (let [ei (aget B (+ bE eoff i))]
                      (recur (inc i)
                             (+ aq (* (aget P (+ oWq off i)) ei))
                             (+ ak (* (aget P (+ oWk off i)) ei))
                             (+ aw (* (aget P (+ oWg off i)) ei))))
                    (let [zval (+ aw (aget P (+ oBg j)))]
                      ;; Optional non-negative q/k activation on linear attention.
                      (aset B (+ bQ dkoff j) (native-qk aq qkmode))
                      (aset B (+ bK dkoff j) (native-qk ak qkmode))
                      (aset B (+ bZ dkoff j) zval)
                      (aset B (+ bG dkoff j) (native-sigmoid zval)))))))
            (dotimes [l dv]
              (let [off (* l di)]
                (loop [i 0 av 0.0 az 0.0 ar 0.0]
                  (if (< i di)
                    (let [ei (aget B (+ bE eoff i))]
                      (recur (inc i)
                             (+ av (* (aget P (+ oWv off i)) ei))
                             (+ az (* (aget P (+ oWz off i)) ei))
                             (+ ar (* (aget P (+ oWr off i)) ei))))
                    (let [zl (+ az (aget P (+ oBz l)))
                          sg (native-sigmoid zl)]
                      (aset B (+ bV dvoff l) av)
                      (aset B (+ bZg dvoff l) zl)
                      (aset B (+ bSil dvoff l) (* zl sg))
                      (aset B (+ bRgate dvoff l)
                            (native-sigmoid (+ ar (aget P (+ oBr l))))))))))
            (dotimes [j dk]
              (let [gj (aget B (+ bG dkoff j))
                    kj (aget B (+ bK dkoff j))
                    roff (* j dv)]
                (dotimes [l dv]
                  (let [rl (aget B (+ bRgate dvoff l))
                        old (if (> t 0)
                              (aget B (+ bS (- dkdvoff dkdv) roff l))
                              0.0)]
                    (aset B (+ bS dkdvoff roff l)
                          (+ (* (* gj rl) old)
                             (* kj (aget B (+ bV dvoff l)))))))))
            (native-lin-raw ctx B)
            (if (= bn 1)
              (do
                (aset rctx 0 (native-rms dv B (+ bOPre dvoff)))
                (aset rctx 1 (if (> W 0) (native-rms dv rctx 2) 1.0))
                (native-gate-norm ctx P B rctx))
              (native-gate-default ctx B rctx))
            (if (> dff 0)
              (do
                (dotimes [h dff]
                  (let [off (* h dv)]
                    (loop [l 0 aup (aget P (+ oBup h))
                           ag (aget P (+ oBgate h))]
                      (if (< l dv)
                        (let [ol (aget B (+ bOGated dvoff l))]
                          (recur (inc l)
                                 (+ aup (* (aget P (+ oWup (+ off l))) ol))
                                 (+ ag (* (aget P (+ oWgate (+ off l))) ol))))
                        (let [sg (native-sigmoid ag)]
                          (aset ffn-up h aup)
                          (aset ffn-gate h ag)
                          (aset ffn-h h (* ag sg aup)))))))
                (dotimes [l dv]
                  (loop [h 0 acc (aget P (+ oBdown l))]
                    (if (< h dff)
                      (recur (inc h)
                             (+ acc (* (aget P (+ oWdown (+ (* l dff) h)))
                                       (aget ffn-h h))))
                      (aset ffn-o l (+ (aget B (+ bOGated dvoff l)) acc))))))
              (dotimes [l dv]
                (aset ffn-o l (aget B (+ bOGated dvoff l)))))
            (let [sq (loop [l 0 s 0.0]
                       (if (< l dv)
                         (let [vv (aget ffn-o l)]
                           (recur (inc l) (+ s (* vv vv))))
                         s))
                  rms (Math/sqrt (+ 1e-5 (/ sq (double dv))))]
              (aset B (+ bRms t) rms)
              (dotimes [l dv]
                (aset B (+ bONorm dvoff l)
                      (* (aget P (+ oRms l))
                         (/ (aget ffn-o l) rms))))
              (dotimes [c V]
                (let [off (* c dv)]
                  (loop [l 0 acc (aget P (+ oBo c))]
                    (if (< l dv)
                      (recur (inc l)
                             (+ acc (* (aget P (+ oWo off l))
                                       (aget B (+ bONorm dvoff l)))))
                      (aset B (+ bLogits voff c) acc)))))
              (recur (inc t))))
          nil)))))
(defn- arr-slice ^doubles [^doubles buf ^long off ^long len]
  (let [a (double-array len)]
    (System/arraycopy buf off a 0 len)
    a))

(defn- validate-token! [^long tok ^long V]
  (when-not (and (>= tok 0) (< tok V))
    (throw (ex-info "token id out of range" {:token tok :vocab V}))))

(defn- validate-tokens! [^longs toks ^long V]
  (let [n (alength toks)]
    (dotimes [i n]
      (let [tok (aget toks i)]
        (when-not (and (>= tok 0) (< tok V))
          (throw (ex-info "token id out of range" {:index i :token tok :vocab V})))))))

(defn- validate-targets! [^longs tgts ^long V]
  (let [n (alength tgts)]
    (dotimes [i n]
      (let [tgt (aget tgts i)]
        (when (>= tgt V)
          (throw (ex-info "target id out of range" {:index i :target tgt :vocab V})))))))

(defn- as-tokens ^longs [tokens ^long V]
  (let [toks (if (instance? long-array-class tokens)
               ^longs tokens
               (long-array (map long tokens)))]
    (validate-tokens! toks V)
    toks))

(defn- packed-params [model]
  (layout/packed-params model))

(defn- make-targets ^longs [^longs toks ^long T]
  (let [a (long-array T)]
    (dotimes [i T]
      (aset a i (if (< (inc i) T) (aget toks (inc i)) -1)))
    a))

(defn- softmax-loss-region
  "Normalize each logits row into probs and accumulate cross-entropy loss.
  Also writes [correct n] into `stats` so callers can score directly from the
  flat buffer without materializing per-step cache maps."
  ^double [^long V ^long T ^long bLogits ^long bProbs ^longs tgts ^doubles B ^longs stats]
  (native [^long V ^long T ^long bLogits ^long bProbs ^longs tgts ^doubles B ^longs stats]
    (loop [t 0 loss 0.0 n 0 correct 0]
      (if (< t T)
        (let [voff (* t V)
              log-base (+ bLogits voff)
              prob-base (+ bProbs voff)
              mx (loop [i 0 m (aget B log-base)]
                   (if (< i V)
                     (let [v (aget B (+ log-base i))]
                       (recur (inc i) (if (> v m) v m)))
                     m))
              total (loop [i 0 s 0.0]
                      (if (< i V)
                        (let [z (- (aget B (+ log-base i)) mx)
                              ev (if (= z z) (Math/exp z) z)]
                          (aset B (+ prob-base i) ev)
                          (recur (inc i) (+ s ev)))
                        s))
              best (loop [i 0 bi 0 bv (- 1.7976931348623157E308)]
                     (if (< i V)
                       (let [p (/ (aget B (+ prob-base i)) total)]
                         (aset B (+ prob-base i) p)
                         (if (> p bv)
                           (recur (inc i) i p)
                           (recur (inc i) bi bv)))
                       bi))
              target (aget tgts t)]
          (if (>= target 0)
            (let [p (aget B (+ prob-base target))
                  loss' (if (= p p)
                          (let [clamped (if (> p 1e-300) p 1e-300)]
                            (+ loss (- (Math/log clamped))))
                          (+ loss p))
                  n' (inc n)
                  correct' (if (= best target) (inc correct) correct)]
              (aset stats 0 correct')
              (aset stats 1 n')
              (recur (inc t) loss' n' correct'))
            (recur (inc t) loss n correct)))
        loss))))

(defn- forward-flat-buffer
  "Run the flat forward kernels on already-validated token ids. Returns the
  minimal per-sequence result (raw flat buffer B, token/target arrays, loss
  and [correct n] stats); no per-timestep cache slices are materialized."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode ^longs toks ^doubles P poffs ^long ptotal]
  (let [T (alength toks)
        [boffs btotal] (buf-layout V di dk dv T W dswa)
        B (zeros btotal)
        targets (make-targets toks T)
        ctx (long-array 26)
        rctx (double-array (+ 2 dv W 4))
        _ (forward-region V di dk dv K dff T W dswa bnorm qkmode
                          toks targets P B ctx rctx)
        stats (long-array 2)
        loss (softmax-loss-region V T (long (:logits boffs)) (long (:probs boffs))
                                  targets B stats)]
    {:B B
     :toks toks
     :targets targets
     :loss loss
     :stats stats
     :n-pred (max 0 (dec T))
     :T T
     :boffs boffs
     :poffs poffs
     :ptotal ptotal}))

(defn- forward-flat-packed
  "Validate/coerce tokens and run the flat forward with packed params P."
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
           branch-norm qk-activation swa-sinks] :as model} tokens
   ^doubles P poffs ^long ptotal]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        bnorm (bnorm-flags branch-norm (long (or swa-sinks 0)))
        qkmode (qk-mode qk-activation)
        toks (as-tokens tokens V)
        forward-fn (if (= :gpu (:backend model))
                     (requiring-resolve 'holon.memory.gla.gpu/forward-flat-buffer)
                     forward-flat-buffer)]
    (forward-fn V di dk dv K dff W dswa bnorm qkmode
                toks P poffs ptotal)))

(defn- flat-metrics [flat]
  (let [^longs stats (:stats flat)
        n (long (aget stats 1))
        correct (long (aget stats 0))
        loss (double (:loss flat))]
    {:n n
     :loss (if (pos? n) (/ loss (double n)) 0.0)
     :correct correct
     :accuracy (if (pos? n) (/ (double correct) (double n)) 0.0)}))

(defn- materialize-cache
  "Slice the flat buffer B into the public per-timestep diagnostic map cache."
  [^doubles B boffs ^longs toks T ^long V ^long di ^long dk ^long dv
   ^long W ^long dswa]
  (if (pos? T)
    (let [^doubles B B]
      (loop [t 0 acc (transient [])]
        (if (< t T)
          (let [eoff (* t di) dkoff (* t dk) dvoff (* t dv)
                dkdvoff (* t dk dv) voff (* t V)
                step (cond-> {:token (aget toks t)
                              :target (if (< (inc t) T) (aget toks (inc t)) -1)
                              :emb (arr-slice B (+ (long (:emb boffs)) eoff) di)
                              :e (arr-slice B (+ (long (:e boffs)) eoff) di)
                              :q (arr-slice B (+ (long (:q boffs)) dkoff) dk)
                              :k (arr-slice B (+ (long (:k boffs)) dkoff) dk)
                              :v (arr-slice B (+ (long (:v boffs)) dvoff) dv)
                              :z (arr-slice B (+ (long (:z boffs)) dkoff) dk)
                              :g (arr-slice B (+ (long (:g boffs)) dkoff) dk)
                              :zg (arr-slice B (+ (long (:zg boffs)) dvoff) dv)
                              :sil (arr-slice B (+ (long (:sil boffs)) dvoff) dv)
                              :S (arr-slice B (+ (long (:S boffs)) dkdvoff) (* dk dv))
                              :rgate (arr-slice B (+ (long (:rgate boffs)) dvoff) dv)
                              :o-pre (arr-slice B (+ (long (:o-pre boffs)) dvoff) dv)
                              :o-gated (arr-slice B (+ (long (:o-gated boffs)) dvoff) dv)
                              :rms (aget B (+ (long (:rms boffs)) t))
                              :o (arr-slice B (+ (long (:o boffs)) dvoff) dv)
                              :logits (arr-slice B (+ (long (:logits boffs)) voff) V)
                              :probs (arr-slice B (+ (long (:probs boffs)) voff) V)}
                       (pos? W)
                       (assoc :q-swa (arr-slice B (+ (long (:q-swa boffs)) (* t dswa)) dswa)
                              :k-swa (arr-slice B (+ (long (:k-swa boffs)) (* t dswa)) dswa)
                              :v-swa (arr-slice B (+ (long (:v-swa boffs)) (* t dv)) dv)))]
            (recur (inc t) (conj! acc step)))
          (persistent! acc))))
    []))

(defn- tied-model? [model]
  (= :tied (or (:gate-mode model) :independent)))

(defn- pure-call [fname & args]
  (apply (requiring-resolve (symbol "holon.memory.gla.pure" (name fname)))
         args))

(defn forward
  "Forward pass over a token sequence. Returns {:cache :loss :n-pred
  :final-state} where :loss is the sum of next-token cross-entropies
  (t -> t+1) over the sequence."
  [{:keys [vocab d-in d-k d-v swa-window d-swa] :as model} tokens]
  (if (tied-model? model)
    (pure-call :forward model tokens)
    (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v)
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        [poffs ptotal P] (packed-params model)
        flat (forward-flat-packed model tokens P poffs ptotal)
        ^longs toks (:toks flat)
        ^doubles B (:B flat)
        boffs (:boffs flat)
        T (long (:T flat))
        cache (materialize-cache B boffs toks T V di dk dv W dswa)
        final-state (let [a (zeros (* dk dv))]
                      (when (pos? T)
                        (System/arraycopy B (+ (long (:S boffs)) (* (dec T) dk dv))
                                          a 0 (* dk dv)))
                      a)]
    (with-meta
      {:cache cache
       :loss (:loss flat)
       :n-pred (:n-pred flat)
       :final-state final-state}
      {::tokens toks ::targets (:targets flat) ::buffers B})))
)

(def ^:private empty-param-array (double-array 0))

(defn- stream-proj-region
  "Streaming causal conv and input projections over raw parameter arrays.
  Writes conv/projection activations into `scratch`."
  [^long di ^long dk ^long dv ^long K ^long tok ^long nrec
   ^longs rec ^doubles E
   ^doubles conv-k ^doubles conv-b
   ^doubles Wq ^doubles Wk ^doubles Wv ^doubles Wg ^doubles bg
   ^doubles Wz ^doubles bz ^doubles Wr ^doubles br
   ^doubles scratch]
  (native ^{:specialize [di dk dv] :max-variants 16}
           [^long di ^long dk ^long dv ^long K ^long tok ^long nrec
            ^longs rec ^doubles E
            ^doubles conv-k ^doubles conv-b
            ^doubles Wq ^doubles Wk ^doubles Wv ^doubles Wg ^doubles bg
            ^doubles Wz ^doubles bz ^doubles Wr ^doubles br
            ^doubles scratch]
    (let [sE 0
          sQ (+ sE di)
          sK (+ sQ dk)
          sG (+ sK dk)
          sV (+ sG dk)
          sZg (+ sV dv)
          sSil (+ sZg dv)
          sRgate (+ sSil dv)
          toff (* tok di)]
      ;; causal conv
      (dotimes [i di]
        (let [base (* i K)]
          (loop [l 0 acc (aget conv-b i)]
            (if (< l K)
              (let [acc (if (= l 0)
                          (+ acc (* (aget conv-k (+ base l))
                                    (aget E (+ toff i))))
                          (if (<= l nrec)
                            (let [pt (aget rec (- nrec l))]
                              (+ acc (* (aget conv-k (+ base l))
                                        (aget E (+ (* pt di) i)))))
                            acc))]
                (recur (inc l) acc))
              (aset scratch (+ sE i) acc)))))
      ;; projections
      (dotimes [j dk]
        (let [off (* j di)]
          (loop [i 0 aq 0.0 ak 0.0 aw 0.0]
            (if (< i di)
              (let [ei (aget scratch (+ sE i))]
                (recur (inc i)
                       (+ aq (* (aget Wq (+ off i)) ei))
                       (+ ak (* (aget Wk (+ off i)) ei))
                       (+ aw (* (aget Wg (+ off i)) ei))))
              (do
                (aset scratch (+ sQ j) aq)
                (aset scratch (+ sK j) ak)
                (aset scratch (+ sG j) (native-sigmoid (+ aw (aget bg j)))))))))
      (dotimes [l dv]
        (let [off (* l di)]
          (loop [i 0 av 0.0 az 0.0 ar 0.0]
            (if (< i di)
              (let [ei (aget scratch (+ sE i))]
                (recur (inc i)
                       (+ av (* (aget Wv (+ off i)) ei))
                       (+ az (* (aget Wz (+ off i)) ei))
                       (+ ar (* (aget Wr (+ off i)) ei))))
              (let [zl (+ az (aget bz l))
                    sg (native-sigmoid zl)]
                (aset scratch (+ sV l) av)
                (aset scratch (+ sZg l) zl)
                (aset scratch (+ sSil l) (* zl sg))
                (aset scratch (+ sRgate l)
                      (native-sigmoid (+ ar (aget br l)))))))))
      nil)))

(defn- stream-mix-plain-region
  "Streaming recurrence and gated write when SWA is disabled (W=0). Keeps the
  SWA parameter arrays out of the hot call entirely."
  [^long di ^long dk ^long dv ^doubles norm-gla-g
   ^doubles scratch ^doubles Sold ^doubles Snew]
  (native ^{:hold-gc true :specialize [di dk dv] :max-variants 16}
           [^long di ^long dk ^long dv ^doubles norm-gla-g
            ^doubles scratch ^doubles Sold ^doubles Snew]
    (let [bnorm (if (< di 0) 1 0)
          di2 (if (< di 0) (- di) di)
          sQ di2
          sK (+ sQ dk)
          sG (+ sK dk)
          sV (+ sG dk)
          sSil (+ sV (* 2 dv))
          sRgate (+ sSil dv)
          sOGated (+ sRgate dv)]
      (dotimes [j dk]
        (let [gj (aget scratch (+ sG j))
              kj (aget scratch (+ sK j))
              off (* j dv)]
          (dotimes [l dv]
            (aset Snew (+ off l)
                  (+ (* (* gj (aget scratch (+ sRgate l)))
                        (aget Sold (+ off l)))
                     (* kj (aget scratch (+ sV l))))))))
      (dotimes [l dv]
        (aset scratch (+ sOGated l)
              (loop [j 0 acc 0.0]
                (if (< j dk)
                  (recur (inc j)
                         (+ acc (* (aget scratch (+ sQ j))
                                   (aget Snew (+ (* j dv) l)))))
                  acc))))
      (if (= bnorm 1)
        (native-norm-gate dv (+ di2 (* 3 dk)) scratch norm-gla-g)
        (dotimes [l dv]
          (aset scratch (+ sOGated l)
                (* (aget scratch (+ sOGated l))
                   (aget scratch (+ sSil l))))))
      nil)))

(defn- stream-mix-region
  "Streaming recurrence, optional causal sliding-window attention, and the
  gated write into scratch. Reads raw parameter arrays."
  [^long di ^long dk ^long dv ^longs cfg ^long dff ^long n
   ^doubles norm-gla-g ^doubles norm-swa-g
   ^doubles scratch ^doubles Sold ^doubles Snew
   ^doubles ring-k ^doubles ring-v
   ^doubles Wqa ^doubles Wka ^doubles Wva ^doubles b_lag
   ^doubles sink-k ^doubles sink-v]
  (native ^{:hold-gc true :specialize [di dk dv] :max-variants 16}
           [^long di ^long dk ^long dv ^longs cfg ^long dff ^long n
            ^doubles norm-gla-g ^doubles norm-swa-g
            ^doubles scratch ^doubles Sold ^doubles Snew
            ^doubles ring-k ^doubles ring-v
            ^doubles Wqa ^doubles Wka ^doubles Wva ^doubles b_lag
            ^doubles sink-k ^doubles sink-v]
    (let [W (aget cfg 0)
          dswa (aget cfg 1)
          flags (aget cfg 2)
          bnorm (bit-and flags 1)
          ns (bit-shift-right flags 1)
          sE 0
          sQ (+ sE di)
          sK (+ sQ dk)
          sG (+ sK dk)
          sV (+ sG dk)
          sZg (+ sV dv)
          sSil (+ sZg dv)
          sRgate (+ sSil dv)
          sOGated (+ sRgate dv)
          ;; scratch extras: stream-out temps first (ffn-h, ffn-o), then SWA
          sSwaOut (+ di (* 3 dk) (* 6 dv) dff dv)
          sSwaQ (+ sSwaOut dv)
          sSwaScores (+ sSwaQ dswa)]
      ;; recurrence
      (dotimes [j dk]
        (let [gj (aget scratch (+ sG j))
              kj (aget scratch (+ sK j))
              off (* j dv)]
          (dotimes [l dv]
            (aset Snew (+ off l)
                  (+ (* (* gj (aget scratch (+ sRgate l)))
                        (aget Sold (+ off l)))
                     (* kj (aget scratch (+ sV l))))))))
      ;; causal sliding-window attention branch (ring buffer)
      (if (> W 0)
        (let [slot (mod n W)]
          (dotimes [j dswa]
            (let [off (* j di)]
              (loop [i 0 aq 0.0]
                (if (< i di)
                  (let [ei (aget scratch (+ sE i))]
                    (recur (inc i)
                           (+ aq (* (aget Wqa (+ off i)) ei))))
                  (aset scratch (+ sSwaQ j) aq)))))
          (dotimes [j dswa]
            (let [off (* j di)]
              (loop [i 0 ak 0.0]
                (if (< i di)
                  (let [ei (aget scratch (+ sE i))]
                    (recur (inc i)
                           (+ ak (* (aget Wka (+ off i)) ei))))
                  (aset ring-k (+ (* slot dswa) j) ak)))))
          (dotimes [l dv]
            (let [off (* l di)]
              (loop [i 0 av 0.0]
                (if (< i di)
                  (let [ei (aget scratch (+ sE i))]
                    (recur (inc i)
                           (+ av (* (aget Wva (+ off i)) ei))))
                  (aset ring-v (+ (* slot dv) l) av)))))
          (let [nwin (if (>= (+ n 1) W) W (+ n 1))
                ntot (+ nwin ns)
                inv (/ 1.0 (Math/sqrt (double dswa)))]
            (dotimes [lag nwin]
              (let [raw (- slot lag)
                    slot2 (if (< raw 0) (+ raw W) raw)
                    kbase (* slot2 dswa)
                    dotv (loop [j 0 acc 0.0]
                           (if (< j dswa)
                             (recur (inc j)
                                    (+ acc (* (aget scratch (+ sSwaQ j))
                                              (aget ring-k (+ kbase j)))))
                             acc))]
                (aset scratch (+ sSwaScores lag)
                      (+ (* dotv inv) (aget b_lag lag)))))
            (dotimes [s ns]
              (let [off (* s dswa)
                    dotv (loop [j 0 acc 0.0]
                           (if (< j dswa)
                             (recur (inc j)
                                    (+ acc (* (aget scratch (+ sSwaQ j))
                                              (aget sink-k (+ off j)))))
                             acc))]
                (aset scratch (+ sSwaScores (+ nwin s)) (* dotv inv))))
            (let [mx (loop [i 0 m (aget scratch (+ sSwaScores 0))]
                       (if (< i ntot)
                         (let [v (aget scratch (+ sSwaScores i))]
                           (recur (inc i) (if (> v m) v m)))
                         m))
                  total (loop [i 0 acc 0.0]
                          (if (< i ntot)
                            (let [ev (Math/exp (- (aget scratch (+ sSwaScores i)) mx))]
                              (aset scratch (+ sSwaScores i) ev)
                              (recur (inc i) (+ acc ev)))
                            acc))]
              (dotimes [i ntot]
                (aset scratch (+ sSwaScores i)
                      (/ (aget scratch (+ sSwaScores i)) total))))
            (dotimes [l dv]
              (let [acc (loop [lag 0 acc 0.0]
                          (if (< lag nwin)
                            (let [raw (- slot lag)
                                  slot2 (if (< raw 0) (+ raw W) raw)]
                              (recur (inc lag)
                                     (+ acc (* (aget scratch (+ sSwaScores lag))
                                               (aget ring-v (+ (* slot2 dv) l))))))
                            acc))]
                (aset scratch (+ sSwaOut l)
                      (loop [si 0 acc acc]
                        (if (< si ns)
                          (recur (inc si)
                                 (+ acc (* (aget scratch (+ sSwaScores (+ nwin si)))
                                           (aget sink-v (+ (* si dv) l)))))
                          acc)))))))
        nil)
      (dotimes [l dv]
        (aset scratch (+ sOGated l)
              (loop [j 0 acc 0.0]
                (if (< j dk)
                  (recur (inc j)
                         (+ acc (* (aget scratch (+ sQ j))
                                   (aget Snew (+ (* j dv) l)))))
                  acc))))
      (if (= bnorm 1)
        (let [sq-lin (loop [l 0 s 0.0]
                       (if (< l dv)
                         (let [vv (aget scratch (+ sOGated l))]
                           (recur (inc l) (+ s (* vv vv))))
                         s))
              sq-swa (if (> W 0)
                       (loop [l 0 s 0.0]
                         (if (< l dv)
                           (let [vv (aget scratch (+ sSwaOut l))]
                             (recur (inc l) (+ s (* vv vv))))
                           s))
                       0.0)
              rlin (Math/sqrt (+ 1e-5 (/ sq-lin (double dv))))
              rswa (if (> W 0)
                     (Math/sqrt (+ 1e-5 (/ sq-swa (double dv))))
                     1.0)]
          (dotimes [l dv]
            (let [lin (* (aget scratch (+ sOGated l)) (/ 1.0 rlin)
                         (aget norm-gla-g l))
                  swa (if (> W 0)
                        (* (aget scratch (+ sSwaOut l)) (/ 1.0 rswa)
                           (aget norm-swa-g l))
                        0.0)
                  val (+ lin swa)]
              (aset scratch (+ sOGated l)
                    (* val (aget scratch (+ sSil l)))))))
        (dotimes [l dv]
          (let [val (if (> W 0)
                      (+ (aget scratch (+ sOGated l))
                         (aget scratch (+ sSwaOut l)))
                      (aget scratch (+ sOGated l)))]
            (aset scratch (+ sOGated l)
                  (* val (aget scratch (+ sSil l)))))))
      nil)))

(defn- stream-out-region
  "Streaming SwiGLU FFN, RMSNorm and readout over raw parameter arrays.
  Writes logits into `probs`."
  [^long V ^long di ^long dk ^long dv ^long dff
   ^doubles scratch ^doubles probs
   ^doubles Wup ^doubles bup ^doubles Wgate ^doubles bgate
   ^doubles Wdown ^doubles bdown
   ^doubles rms-g ^doubles bo ^doubles Wo]
  (native ^{:specialize [V di dk dv] :max-variants 16}
           [^long V ^long di ^long dk ^long dv ^long dff
            ^doubles scratch ^doubles probs
            ^doubles Wup ^doubles bup ^doubles Wgate ^doubles bgate
            ^doubles Wdown ^doubles bdown
            ^doubles rms-g ^doubles bo ^doubles Wo]
    (let [sOGated (+ di (* 3 dk) (* 4 dv))
          sONorm (+ di (* 3 dk) (* 5 dv))
          sFfnH (+ di (* 3 dk) (* 6 dv))
          sFfnO (+ sFfnH dff)]
      (if (> dff 0)
        (do
          (dotimes [h dff]
            (let [off (* h dv)]
              (loop [l 0 aup (aget bup h)
                     ag (aget bgate h)]
                (if (< l dv)
                  (let [ol (aget scratch (+ sOGated l))]
                    (recur (inc l)
                           (+ aup (* (aget Wup (+ off l)) ol))
                           (+ ag (* (aget Wgate (+ off l)) ol))))
                  (let [sg (native-sigmoid ag)]
                    (aset scratch (+ sFfnH h) (* ag sg aup)))))))
          (dotimes [l dv]
            (loop [h 0 acc (aget bdown l)]
              (if (< h dff)
                (recur (inc h)
                       (+ acc (* (aget Wdown (+ (* l dff) h))
                                 (aget scratch (+ sFfnH h)))))
                (aset scratch (+ sFfnO l) (+ (aget scratch (+ sOGated l)) acc))))))
        (dotimes [l dv]
          (aset scratch (+ sFfnO l) (aget scratch (+ sOGated l)))))
      (let [sq (loop [l 0 s 0.0]
                 (if (< l dv)
                   (let [vv (aget scratch (+ sFfnO l))]
                     (recur (inc l) (+ s (* vv vv))))
                   s))
            rms (Math/sqrt (+ 1e-5 (/ sq (double dv))))]
        (dotimes [l dv]
          (aset scratch (+ sONorm l)
                (* (aget rms-g l)
                   (/ (aget scratch (+ sFfnO l)) rms))))
        (dotimes [c V]
          (let [off (* c dv)]
            (loop [l 0 acc (aget bo c)]
              (if (< l dv)
                (recur (inc l)
                       (+ acc (* (aget Wo (+ off l))
                                 (aget scratch (+ sONorm l)))))
                (aset probs c acc)))))
        (let [mx (loop [i 0 m (aget probs 0)]
                   (if (< i V)
                     (let [v (aget probs i)]
                       (recur (inc i) (if (> v m) v m)))
                     m))
              total (loop [i 0 s 0.0]
                      (if (< i V)
                        (let [z (- (aget probs i) mx)
                              ev (if (= z z) (Math/exp z) z)]
                          (aset probs i ev)
                          (recur (inc i) (+ s ev)))
                        s))]
          (dotimes [i V]
            (aset probs i (/ (aget probs i) total)))
          nil)))))

(defn- scratch-length ^long
  [^long di ^long dk ^long dv ^long dswa ^long dff ^long W]
  (+ di (* 3 dk) (* 6 dv) dff dv dv dswa W 4))

(defn- new-workspace [^long di ^long dk ^long dv ^long dswa ^long dff ^long W ^long K]
  (let [swa? (pos? W)]
    (cond-> {:scratch (zeros (scratch-length di dk dv dswa dff W))
             :cfg (long-array 3)
             :rec (long-array (max 1 (if (> K 1) (dec K) 0)))
             :ks-owner (volatile! nil)
             :vs-owner (volatile! nil)
             :prev-ks (volatile! nil)
             :prev-vs (volatile! nil)
             :prev-slot (volatile! 0)
             :swa-dummies {:ring-k empty-param-array
                           :ring-v empty-param-array
                           :Wqa empty-param-array
                           :Wka empty-param-array
                           :Wva empty-param-array
                           :b_lag empty-param-array}}
      swa? (assoc :ring-k (zeros (* W dswa))
                  :ring-v (zeros (* W dv))))))

(defn- ring-rows
  "Return the SWA ring as a vector of W per-slot row arrays. Legacy flat
  ring arrays are split once; a missing ring starts as shared zero rows."
  [rows ^long W ^long stride]
  (cond
    (nil? rows) (let [z (zeros stride)] (vec (repeat W z)))
    (instance? double-array-class rows)
    (let [^doubles flat rows]
      (mapv (fn [i] (arr-slice flat (* (long i) stride) stride)) (range W)))
    :else rows))

(defn- sync-rings!
  [^doubles ring-k ^doubles ring-v ks vs ^long W ^long dswa ^long dv]
  (dotimes [s W]
    (let [^doubles krow (nth ks s)
          ^doubles vrow (nth vs s)]
      (System/arraycopy krow 0 ring-k (* s dswa) dswa)
      (System/arraycopy vrow 0 ring-v (* s dv) dv)))
  nil)

(defn- restore-ring-slot!
  [^doubles ring-k ^doubles ring-v ks vs ^long slot ^long dswa ^long dv]
  (let [^doubles krow (nth ks slot)
        ^doubles vrow (nth vs slot)]
    (System/arraycopy krow 0 ring-k (* slot dswa) dswa)
    (System/arraycopy vrow 0 ring-v (* slot dv) dv))
  nil)

(defn- next-recent [recent ^long K ^long tok]
  (if (> K 1)
    (if (>= (count recent) (dec K))
      (conj (subvec recent 1) tok)
      (conj recent tok))
    []))

(defn- sink-state [params ^long W ^long ns]
  (when (and (pos? W) (pos? ns))
    {:swa-sinks ns
     :swa-sink-k (copy-doubles ^doubles (:swa-sink-k params))
     :swa-sink-v (copy-doubles ^doubles (:swa-sink-v params))}))

(defn init-stream-state
  "Fresh inference state for streaming next-token probabilities (no prefix).
  Carries the recurrent state, recent token ids for the causal conv, and the
  last token's softmax; each new token is processed once in O(1) memory.
  With :swa-window > 0 it also carries the last W SWA keys and values as
  per-slot row arrays so advancing shares the unchanged slots."
  [{:keys [^long vocab ^long d-k ^long d-v swa-window d-swa swa-sinks params]}]
  (let [V (long vocab)
        dv (long d-v)
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        ns (long (or swa-sinks 0))
        p (double-array V)
        u (/ 1.0 (double V))]
    (dotimes [i V] (aset p i u))
    (with-meta
      (merge
       (cond-> {:S (zeros (* d-k dv))
                :recent []
                :probs p}
         (pos? W) (assoc :swa-k (mapv (fn [_] (zeros dswa)) (range W))
                         :swa-v (mapv (fn [_] (zeros dv)) (range W))
                         :swa-n 0))
       (sink-state params W ns))
      {::workspace (volatile! nil)})))

(defn snapshot-stream-state
  "Deep-copy a streaming inference state, including the mutable :S, :probs
  and optional :swa-k/:swa-v rings, so later work on the original state
  cannot affect the snapshot."
  [state]
  (when-not (map? state)
    (throw (ex-info "stream state snapshot requires a state map"
                    {:type (some-> state type)})))
  (arrays/clone-value state))

(defn restore-stream-state
  "Build an independent streaming inference state from a snapshot produced
  by snapshot-stream-state (arrays are deep-copied again)."
  [snapshot]
  (arrays/clone-value snapshot))

(defn- sink-array ^doubles [state params k fallback]
  (let [s (get state k)
        p (get params k)
        ^doubles a (if (some? s) s p)]
    (if (some? a) a fallback)))

(defn- stream-advance*
  [{:keys [^long vocab ^long d-in ^long d-k ^long d-v ^long conv-kernel params d-ff
           swa-window d-swa branch-norm qk-activation swa-sinks]}
   state ^long tok]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        ns (long (or swa-sinks 0))
        bnorm (if branch-norm 1 0)
        qkmode (qk-mode qk-activation)
        _ (validate-token! tok V)
        meta-map (meta state)
        holder (::workspace meta-map)
        ws (if holder
             (or @holder
                 (let [w (new-workspace di dk dv dswa dff W K)]
                   (vreset! holder w)
                   w))
             (new-workspace di dk dv dswa dff W K))
        meta-out (if holder
                   meta-map
                   (assoc meta-map ::workspace (volatile! ws)))
        ^doubles S (:S state)
        recent (:recent state)
        nrec (count recent)
        ^longs rec (:rec ws)
        _ (dotimes [i nrec] (aset rec i (long (nth recent i))))
        swa? (pos? W)
        n (long (if swa? (or (:swa-n state) 0) 0))
        ^longs cfg (:cfg ws)
        _ (do (aset cfg 0 W)
              (aset cfg 1 dswa)
              (aset cfg 2 (+ bnorm (* 2 ns))))
        dummies (:swa-dummies ws)
        ^doubles ring-k (if swa? ^doubles (:ring-k ws) ^doubles (:ring-k dummies))
        ^doubles ring-v (if swa? ^doubles (:ring-v ws) ^doubles (:ring-v dummies))
        rows-k (:swa-k state)
        rows-v (:swa-v state)
        ks (when swa?
             (if (vector? rows-k) rows-k (ring-rows rows-k W dswa)))
        vs (when swa?
             (if (vector? rows-v) rows-v (ring-rows rows-v W dv)))
        _ (when swa?
            (cond
              (and (identical? @(:ks-owner ws) ks)
                   (identical? @(:vs-owner ws) vs))
              nil
              (and (identical? @(:prev-ks ws) ks)
                   (identical? @(:prev-vs ws) vs))
              (do
                (restore-ring-slot! ring-k ring-v ks vs
                                    (long @(:prev-slot ws)) dswa dv)
                (vreset! (:ks-owner ws) ks)
                (vreset! (:vs-owner ws) vs)
                nil)
              :else
              (do
                (sync-rings! ring-k ring-v ks vs W dswa dv)
                (vreset! (:ks-owner ws) ks)
                (vreset! (:vs-owner ws) vs)
                nil)))
        ^doubles E (:E params)
        ^doubles Wo (:Wo params)
        ^doubles conv-k (:conv-k params)
        ^doubles conv-b (:conv-b params)
        ^doubles Wq (:Wq params)
        ^doubles Wk (:Wk params)
        ^doubles Wv (:Wv params)
        ^doubles Wg (:Wg params)
        ^doubles bg (:bg params)
        ^doubles Wz (:Wz params)
        ^doubles bz (:bz params)
        ^doubles Wr (:Wr params)
        ^doubles br (:br params)
        ^doubles rms-g (:rms-g params)
        ^doubles bo (:bo params)
        ^doubles Wup (if (pos? dff) (:Wup params) empty-param-array)
        ^doubles bup (if (pos? dff) (:bup params) empty-param-array)
        ^doubles Wgate (if (pos? dff) (:Wgate params) empty-param-array)
        ^doubles bgate (if (pos? dff) (:bgate params) empty-param-array)
        ^doubles Wdown (if (pos? dff) (:Wdown params) empty-param-array)
        ^doubles bdown (if (pos? dff) (:bdown params) empty-param-array)
        ^doubles Wqa (if swa? (:Wqa params) ^doubles (:Wqa dummies))
        ^doubles Wka (if swa? (:Wka params) ^doubles (:Wka dummies))
        ^doubles Wva (if swa? (:Wva params) ^doubles (:Wva dummies))
        ^doubles b_lag (if swa? (:b_lag params) ^doubles (:b_lag dummies))
        ^doubles norm-gla-g (if (= bnorm 1)
                              ^doubles (:norm-gla-g params)
                              ^doubles rms-g)
        ^doubles norm-swa-g (if (and (= bnorm 1) swa?)
                              ^doubles (:norm-swa-g params)
                              ^doubles rms-g)
        ^doubles sink-k (if (and swa? (pos? ns))
                          (sink-array state params :swa-sink-k rms-g)
                          rms-g)
        ^doubles sink-v (if (and swa? (pos? ns))
                          (sink-array state params :swa-sink-v rms-g)
                          rms-g)
        ^doubles scratch (:scratch ws)
        Snew (zeros (* dk dv))
        probs (zeros V)
        ^long slot (if swa? (mod n W) 0)
        ^doubles k-row (when swa? (double-array dswa))
        ^doubles v-row (when swa? (double-array dv))]
    (stream-proj-region di dk dv K tok nrec rec E conv-k conv-b
                        Wq Wk Wv Wg bg Wz bz Wr br scratch)
    (when (pos? qkmode)
      (let [sQ di sK (+ di dk)]
        (dotimes [j dk]
          (aset scratch (+ sQ j)
                (if (= qkmode 1) (max 0.0 (aget scratch (+ sQ j)))
                    (sigmoid (aget scratch (+ sQ j)))))
          (aset scratch (+ sK j)
                (if (= qkmode 1) (max 0.0 (aget scratch (+ sK j)))
                    (sigmoid (aget scratch (+ sK j))))))))
    (if swa?
      (stream-mix-region di dk dv cfg dff n norm-gla-g norm-swa-g
                         scratch S Snew ring-k ring-v
                         Wqa Wka Wva b_lag sink-k sink-v)
      (stream-mix-plain-region (if (= bnorm 1) (- di) di) dk dv norm-gla-g
                               scratch S Snew))
    (when swa?
      (System/arraycopy ring-k (* slot dswa) k-row 0 dswa)
      (System/arraycopy ring-v (* slot dv) v-row 0 dv))
    (stream-out-region V di dk dv dff scratch probs
                       Wup bup Wgate bgate Wdown bdown rms-g bo Wo)
    (let [ks' (when swa? (assoc ks slot k-row))
          vs' (when swa? (assoc vs slot v-row))
          _ (when swa?
              (vreset! (:ks-owner ws) ks')
              (vreset! (:vs-owner ws) vs')
              (vreset! (:prev-ks ws) ks)
              (vreset! (:prev-vs ws) vs)
              (vreset! (:prev-slot ws) slot))
          recent' (next-recent recent K tok)
          sink-k' (when (and swa? (pos? ns))
                    (let [a (:swa-sink-k state)]
                      (if (some? a) a (copy-doubles sink-k))))
          sink-v' (when (and swa? (pos? ns))
                    (let [a (:swa-sink-v state)]
                      (if (some? a) a (copy-doubles sink-v))))
          state' (cond-> (if swa?
                           {:S Snew :recent recent' :probs probs
                            :swa-k ks' :swa-v vs' :swa-n (inc n)}
                           {:S Snew :recent recent' :probs probs})
                   (and swa? (pos? ns))
                   (assoc :swa-sinks ns :swa-sink-k sink-k' :swa-sink-v sink-v'))]
      (with-meta state' meta-out))))

(defn stream-advance
  "Process one token `tok` on streaming inference state `state`, returning
  the next state whose :probs are the next-token distribution after `tok`.
  Equivalent to `next-probs` over the accumulated prefix but without
  recomputing the prefix. States derived from the same init-stream-state
  share workspace metadata; advances sharing that workspace are
  synchronized so concurrent calls cannot corrupt scratch/ring state."
  [model state ^long tok]
  (if (tied-model? model)
    (tied/stream-advance model state tok)
    (let [holder (::workspace (meta state))]
    (if holder
      (locking holder (stream-advance* model state tok))
      (stream-advance* model state tok))))
)

(defn- backward-region
  "Backprop through the flat forward buffer B. Accumulates gradients into
  the packed gradient array G; dsA/dsB are alternating scratch buffers for
  the recurrent state gradient carry."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode ^long T ^double inv-n
   ^longs toks ^longs tgts ^doubles P ^doubles B ^doubles G ^doubles rms-g ^doubles dS-carry
   ^doubles swa-de]
  (native ^{:specialize [V di dk dv K T] :max-variants 16}
           [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
            ^long bnorm ^long qkmode ^long T ^double inv-n
            ^longs toks ^longs tgts ^doubles P ^doubles B ^doubles G ^doubles rms-g ^doubles dS-carry
            ^doubles swa-de]
    (let [dkdv (* dk dv)
          bn (bit-and bnorm 1)
          ns (bit-shift-right bnorm 1)
          oE 0
          oConvK (* V di)
          oConvB (+ oConvK (* di K))
          oWq (+ oConvB di)
          oWk (+ oWq (* dk di))
          oWv (+ oWk (* dk di))
          oWg (+ oWv (* dv di))
          oBg (+ oWg (* dk di))
          oWz (+ oBg dk)
          oBz (+ oWz (* dv di))
          oWr (+ oBz dv)
          oBr (+ oWr (* dv di))
          oRms (+ oBr dv)
          oWo (+ oRms dv)
          oBo (+ oWo (* V dv))
          oWup (+ oBo V)
          oBup (+ oWup (* dff dv))
          oWgate (+ oBup dff)
          oBgate (+ oWgate (* dff dv))
          oWdown (+ oBgate dff)
          oBdown (+ oWdown (* dv dff))
          oWqa (if (> dff 0) (+ oBdown dv) (+ oBo V))
          oWka (+ oWqa (* dswa di))
          oWva (+ oWka (* dswa di))
          oBLag (+ oWva (* dv di))
          oAfterSwa (if (> W 0) (+ oBLag W) oWqa)
          oNormGla oAfterSwa
          oNormSwa (+ oNormGla dv)
          oAfterNorm (+ oNormGla (if (= bn 1) dv 0))
          oAfterNormSwa (+ oAfterNorm (if (and (= bn 1) (> W 0)) dv 0))
          oSinkK oAfterNormSwa
          oSinkV (+ oSinkK (* ns dswa))
          bEmb 0
          bE (+ bEmb (* T di))
          bQ (+ bE (* T di))
          bK (+ bQ (* T dk))
          bV (+ bK (* T dk))
          bZ (+ bV (* T dv))
          bG (+ bZ (* T dk))
          bZg (+ bG (* T dk))
          bSil (+ bZg (* T dv))
          bS (+ bSil (* T dv))
          bRgate (+ bS (* T dkdv))
          bOPre (+ bRgate (* T dv))
          bOGated (+ bOPre (* T dv))
          bONorm (+ bOGated (* T dv))
          bRms (+ bONorm (* T dv))
          bLogits (+ bRms T)
          bProbs (+ bLogits (* T V))
          bQswa (+ bProbs (* T V))
          bKswa (+ bQswa (* T (if (> W 0) dswa 0)))
          bVswa (+ bKswa (* T (if (> W 0) dswa 0)))
          do (double-array dv)
          rgate (double-array dv)
          dS-prev (double-array dkdv)
          do-pre (double-array dv)
          dgate-z (double-array dv)
          dq (double-array dk)
          dg (double-array dk)
          dk-vec (double-array dk)
          dv-vec (double-array dv)
          dr (double-array dv)
          dz (double-array dk)
          dzr (double-array dv)
          d-e (double-array di)
          dS (double-array dkdv)
          ffn-up (double-array (if (> dff 0) dff 1))
          ffn-gate (double-array (if (> dff 0) dff 1))
          ffn-h (double-array (if (> dff 0) dff 1))
          ffn-dh (double-array (if (> dff 0) dff 1))
          ffn-dup (double-array (if (> dff 0) dff 1))
          ffn-dgate (double-array (if (> dff 0) dff 1))
          ffn-o (double-array dv)
          swa-scores (double-array (if (> W 0) (+ W 4) 1))
          swa-dalpha (double-array (if (> W 0) (+ W 4) 1))
          swa-dq (double-array (if (> W 0) dswa 1))
          lin-raw (double-array dv)
          swa-raw (double-array dv)
          d-lin (double-array dv)
          d-swa (double-array dv)
          has-targetless?
          (loop [i 0 b false]
            (if (< i T)
              (recur (inc i) (or b (< (aget tgts i) 0)))
              b))
          wo-targetless (double-array (if has-targetless? dv 1))]
      ;; For target<0 the readout gradient do[l] is sum_c 0.0*Wo[c,l]:
      ;; +0.0 unless that column holds NaN/Inf. Compute that once instead of
      ;; multiplying every targetless step by the whole readout matrix.
      (if has-targetless?
        (dotimes [c V]
          (let [off (* c dv)]
            (dotimes [l dv]
              (let [z (* 0.0 (aget P (+ oWo off l)))]
                (if (not= z z)
                  (aset wo-targetless l z)
                  nil)))))
        nil)
      (loop [t (dec T)]
        (if (>= t 0)
          (let [dkoff (* t dk)
                dvoff (* t dv)
                dkdvoff (* t dkdv)
                voff (* t V)
                eoff (* t di)
                target (aget tgts t)
                prevSoff (+ bS (- dkdvoff dkdv))]
            (dotimes [l dv]
              (aset dv-vec l 0.0)
              (aset dr l 0.0))
            (dotimes [i di]
              (aset d-e i 0.0))
            (dotimes [l dv]
              (aset rgate l (aget B (+ bRgate dvoff l))))
            ;; readout gradients
            (if (>= target 0)
              (do
                (dotimes [c V]
                  (let [p (aget B (+ bProbs voff c))
                        dl (if (= c target)
                             (* inv-n (- p 1.0))
                             (* inv-n p))]
                    (aset G (+ oBo c) (+ (aget G (+ oBo c)) dl))
                    (if (not= dl 0.0)
                      (let [off (* c dv)]
                        (dotimes [l dv]
                          (aset G (+ oWo off l)
                                (+ (aget G (+ oWo off l))
                                   (* dl (aget B (+ bONorm dvoff l)))))))
                      nil)))
                (dotimes [l dv]
                  (loop [c 0 acc 0.0]
                    (if (< c V)
                      (let [p (aget B (+ bProbs voff c))
                            dl (if (= c target)
                                 (* inv-n (- p 1.0))
                                 (* inv-n p))]
                        (recur (inc c)
                               (+ acc (* dl (aget P (+ oWo (* c dv) l))))))
                      (aset do l acc)))))
              (dotimes [l dv]
                (aset do l (aget wo-targetless l))))
            ;; SwiGLU FFN forward recompute (needed for RMSNorm input and grads)
            (if (> dff 0)
              (do
                (dotimes [h dff]
                  (let [off (* h dv)]
                    (loop [l 0 aup (aget P (+ oBup h))
                           ag (aget P (+ oBgate h))]
                      (if (< l dv)
                        (let [ol (aget B (+ bOGated dvoff l))]
                          (recur (inc l)
                                 (+ aup (* (aget P (+ oWup (+ off l))) ol))
                                 (+ ag (* (aget P (+ oWgate (+ off l))) ol))))
                        (let [sg (native-sigmoid ag)]
                          (aset ffn-up h aup)
                          (aset ffn-gate h ag)
                          (aset ffn-h h (* ag sg aup)))))))
                (dotimes [l dv]
                  (loop [h 0 acc (aget P (+ oBdown l))]
                    (if (< h dff)
                      (recur (inc h)
                             (+ acc (* (aget P (+ oWdown (+ (* l dff) h)))
                                       (aget ffn-h h))))
                      (aset ffn-o l (+ (aget B (+ bOGated dvoff l)) acc))))))
              (dotimes [l dv]
                (aset ffn-o l (aget B (+ bOGated dvoff l)))))
            ;; RMSNorm backward
            (let [rms (aget B (+ bRms t))
                  inv-r (/ 1.0 rms)
                  dot (loop [j 0 s 0.0]
                        (if (< j dv)
                          (recur (inc j)
                                 (+ s (* (aget do j) (aget rms-g j)
                                         (aget ffn-o j))))
                          s))]
              (dotimes [l dv]
                (let [og (aget ffn-o l)]
                  (aset G (+ oRms l)
                        (+ (aget G (+ oRms l)) (* (aget do l) og inv-r)))
                  (aset do l
                        (- (* (aget rms-g l) inv-r (aget do l))
                           (/ (* og dot) (* (double dv) (double rms) (double rms) (double rms))))))))
            ;; SwiGLU FFN backward
            (if (> dff 0)
              (do
                (dotimes [h dff] (aset ffn-dh h 0.0))
                (dotimes [l dv]
                  (let [dl (aget do l)]
                    (aset G (+ oBdown l) (+ (aget G (+ oBdown l)) dl))
                    (loop [h 0]
                      (if (< h dff)
                        (let [hh (aget ffn-h h)
                              off (+ oWdown (+ (* l dff) h))]
                          (aset G off (+ (aget G off) (* dl hh)))
                          (aset ffn-dh h (+ (aget ffn-dh h)
                                            (* (aget P off) dl)))
                          (recur (inc h)))
                        nil))))
                (dotimes [h dff]
                  (let [g (aget ffn-gate h)
                        sg (native-sigmoid g)
                        dh (aget ffn-dh h)
                        du (* dh (* g sg))
                        dg (* (* dh (aget ffn-up h))
                              (* sg (+ 1.0 (* g (- 1.0 sg)))))]
                    (aset ffn-dup h du)
                    (aset ffn-dgate h dg)
                    (aset G (+ oBup h) (+ (aget G (+ oBup h)) du))
                    (aset G (+ oBgate h) (+ (aget G (+ oBgate h)) dg))))
                (dotimes [h dff]
                  (let [du (aget ffn-dup h)
                        offbase (* h dv)]
                    (dotimes [l dv]
                      (let [off (+ offbase l)
                            ol (aget B (+ bOGated dvoff l))]
                        (aset G (+ oWup off) (+ (aget G (+ oWup off)) (* du ol)))
                        (aset do l (+ (aget do l) (* (aget P (+ oWup off)) du)))))))
                (dotimes [h dff]
                  (let [dg (aget ffn-dgate h)
                        offbase (* h dv)]
                    (dotimes [l dv]
                      (let [off (+ offbase l)
                            ol (aget B (+ bOGated dvoff l))]
                        (aset G (+ oWgate off) (+ (aget G (+ oWgate off)) (* dg ol)))
                        (aset do l (+ (aget do l) (* (aget P (+ oWgate off)) dg))))))))
              nil)
            ;; silu backward
            (dotimes [l dv]
              (let [zl (aget B (+ bZg dvoff l))
                    sg (native-sigmoid zl)]
                (aset do-pre l (* (aget do l) (aget B (+ bSil dvoff l))))
                (let [dzl (* (* (* (aget do l) (aget B (+ bOPre dvoff l))) sg)
                             (+ 1.0 (* zl (- 1.0 sg))))]
                  (aset dgate-z l dzl)
                  (aset G (+ oBz l) (+ (aget G (+ oBz l)) dzl)))))
            ;; branch norm backward (separate RMS normalization with gains)
            (if (= bn 1)
              (do
                (dotimes [l dv]
                  (aset lin-raw l
                        (loop [j 0 acc 0.0]
                          (if (< j dk)
                            (recur (inc j)
                                   (+ acc (* (aget B (+ bQ dkoff j))
                                             (aget B (+ bS dkdvoff (* j dv) l)))))
                            acc))))
                (let [sq (loop [l 0 s 0.0]
                           (if (< l dv)
                             (let [vv (aget lin-raw l)]
                               (recur (inc l) (+ s (* vv vv))))
                             s))
                      r (Math/sqrt (+ 1e-5 (/ sq (double dv))))
                      dot (loop [l 0 s 0.0]
                            (if (< l dv)
                              (recur (inc l)
                                     (+ s (* (aget do-pre l)
                                             (aget P (+ oNormGla l))
                                             (aget lin-raw l))))
                              s))]
                  (dotimes [l dv]
                    (let [dy (aget do-pre l)
                          gain (aget P (+ oNormGla l))
                          x (aget lin-raw l)]
                      (aset G (+ oNormGla l)
                            (+ (aget G (+ oNormGla l))
                               (* dy x (/ 1.0 r))))
                      (aset d-lin l
                            (- (* gain (/ 1.0 r) dy)
                               (/ (* x dot) (* (double dv) r r r))))))))
              (dotimes [l dv] (aset d-lin l (aget do-pre l))))
            ;; causal SWA backward
            (if (> W 0)
              (let [inv (/ 1.0 (Math/sqrt (double dswa)))
                    nwin (if (>= (+ t 1) W) W (+ t 1))
                    ntot (+ nwin ns)
                    qbase (* t dswa)]
                (dotimes [lag nwin]
                  (let [s-tok (- t lag)
                        kbase (* s-tok dswa)
                        dotv (loop [j 0 acc 0.0]
                               (if (< j dswa)
                                 (recur (inc j)
                                        (+ acc (* (aget B (+ bQswa (+ qbase j)))
                                                  (aget B (+ bKswa (+ kbase j))))))
                                 acc))]
                    (aset swa-scores lag
                          (+ (* dotv inv) (aget P (+ oBLag lag))))))
                (dotimes [s ns]
                  (let [off (* s dswa)
                        dotv (loop [j 0 acc 0.0]
                               (if (< j dswa)
                                 (let [qj (aget B (+ bQswa (+ qbase j)))
                                       kj (aget P (+ oSinkK (+ off j)))]
                                   (recur (inc j) (+ acc (* qj kj))))
                                 acc))]
                    (aset swa-scores (+ nwin s) (* dotv inv))))
                (let [mx (loop [i 0 m (aget swa-scores 0)]
                           (if (< i ntot)
                             (let [v (aget swa-scores i)]
                               (recur (inc i) (if (> v m) v m)))
                             m))
                      total (loop [i 0 s 0.0]
                              (if (< i ntot)
                                (let [ev (Math/exp (- (aget swa-scores i) mx))]
                                  (aset swa-scores i ev)
                                  (recur (inc i) (+ s ev)))
                                s))]
                  (dotimes [i ntot]
                    (aset swa-scores i (/ (aget swa-scores i) total))))
                (if (= bn 1)
                  (do
                    (dotimes [l dv]
                      (let [win (loop [lag 0 s 0.0]
                                  (if (< lag nwin)
                                    (let [s-tok (- t lag)
                                          vbase (* s-tok dv)]
                                      (recur (inc lag)
                                             (+ s (* (aget swa-scores lag)
                                                     (aget B (+ bVswa vbase l))))))
                                    s))]
                        (aset swa-raw l
                              (loop [si 0 acc win]
                                (if (< si ns)
                                  (recur (inc si)
                                         (+ acc (* (aget swa-scores (+ nwin si))
                                                   (aget P (+ oSinkV (+ (* si dv) l))))))
                                  acc)))))
                    (let [sq (loop [l 0 s 0.0]
                               (if (< l dv)
                                 (let [vv (aget swa-raw l)]
                                   (recur (inc l) (+ s (* vv vv))))
                                 s))
                          r (Math/sqrt (+ 1e-5 (/ sq (double dv))))
                          dot (loop [l 0 s 0.0]
                                (if (< l dv)
                                  (recur (inc l)
                                         (+ s (* (aget do-pre l)
                                                 (aget P (+ oNormSwa l))
                                                 (aget swa-raw l))))
                                  s))]
                      (dotimes [l dv]
                        (let [dy (aget do-pre l)
                              gain (aget P (+ oNormSwa l))
                              x (aget swa-raw l)]
                          (aset G (+ oNormSwa l)
                                (+ (aget G (+ oNormSwa l))
                                   (* dy x (/ 1.0 r))))
                          (aset d-swa l
                                (- (* gain (/ 1.0 r) dy)
                                   (/ (* x dot) (* (double dv) r r r))))))))
                  (dotimes [l dv] (aset d-swa l (aget do-pre l))))
                (let [sum (loop [i 0 s 0.0]
                            (if (< i ntot)
                              (let [da (if (< i nwin)
                                         (let [s-tok (- t i)
                                               vbase (* s-tok dv)]
                                           (loop [l 0 acc 0.0]
                                             (if (< l dv)
                                               (recur (inc l)
                                                      (+ acc (* (aget d-swa l)
                                                                (aget B (+ bVswa (+ vbase l))))))
                                               acc)))
                                         (let [s-i (- i nwin)
                                               vbase (* s-i dv)]
                                           (loop [l 0 acc 0.0]
                                             (if (< l dv)
                                               (recur (inc l)
                                                      (+ acc (* (aget d-swa l)
                                                                (aget P (+ oSinkV (+ vbase l))))))
                                               acc))))]
                                (aset swa-dalpha i da)
                                (recur (inc i) (+ s (* (aget swa-scores i) da))))
                              s))]
                  (dotimes [j dswa] (aset swa-dq j 0.0))
                  (dotimes [lag nwin]
                    (let [s-tok (- t lag)
                          ebase (* s-tok di)
                          alpha (aget swa-scores lag)
                          dscore (* alpha (- (aget swa-dalpha lag) sum))
                          scale (* dscore inv)
                          kbase (* s-tok dswa)
                          vbase (* s-tok dv)]
                      (aset G (+ oBLag lag) (+ (aget G (+ oBLag lag)) dscore))
                      (dotimes [j dswa]
                        (aset swa-dq j
                              (+ (aget swa-dq j)
                                 (* scale (aget B (+ bKswa (+ kbase j)))))))
                      (dotimes [j dswa]
                        (let [dkj (* scale (aget B (+ bQswa (+ qbase j))))
                              off (* j di)]
                          (if (not= dkj 0.0)
                            (let [goff0 (+ oWka off)]
                              (dotimes [i di]
                                (let [es (aget B (+ bE (+ ebase i)))
                                      goff (+ goff0 i)]
                                  (aset G goff (+ (aget G goff) (* dkj es)))
                                  (aset swa-de (+ ebase i)
                                        (+ (aget swa-de (+ ebase i))
                                           (* (aget P goff) dkj))))))
                            nil)))
                      (dotimes [l dv]
                        (let [dvl (* alpha (aget d-swa l))
                              off (* l di)]
                          (if (not= dvl 0.0)
                            (let [goff0 (+ oWva off)]
                              (dotimes [i di]
                                (let [es (aget B (+ bE (+ ebase i)))
                                      goff (+ goff0 i)]
                                  (aset G goff (+ (aget G goff) (* dvl es)))
                                  (aset swa-de (+ ebase i)
                                        (+ (aget swa-de (+ ebase i))
                                           (* (aget P goff) dvl))))))
                            nil)))))
                  (dotimes [s ns]
                    (let [alpha (aget swa-scores (+ nwin s))
                          dscore (* alpha (- (aget swa-dalpha (+ nwin s)) sum))
                          scale (* dscore inv)
                          kbase (* s dswa)]
                      (dotimes [l dv]
                        (let [gidx (+ oSinkV (+ (* s dv) l))]
                          (aset G gidx (+ (aget G gidx) (* alpha (aget d-swa l))))))
                      (dotimes [j dswa]
                        (let [gidx (+ oSinkK (+ kbase j))
                              qv (aget B (+ bQswa (+ qbase j)))]
                          (aset G gidx (+ (aget G gidx) (* scale qv)))
                          (aset swa-dq j
                                (+ (aget swa-dq j) (* scale (aget P gidx))))))))
                    )
                  (dotimes [j dswa]
                    (let [dqj (aget swa-dq j)
                          off (* j di)]
                      (if (not= dqj 0.0)
                        (let [goff0 (+ oWqa off)]
                          (dotimes [i di]
                            (let [et (aget B (+ bE (+ eoff i)))
                                  goff (+ goff0 i)]
                              (aset G goff (+ (aget G goff) (* dqj et)))
                              (aset swa-de (+ eoff i)
                                    (+ (aget swa-de (+ eoff i))
                                       (* (aget P goff) dqj))))))
                        nil))))
              nil)
            ;; recurrence backward
            (let [soff (+ bS dkdvoff)]
              (dotimes [j dk]
                (let [qj (aget B (+ bQ dkoff j))
                      off (* j dv)]
                  (loop [l 0 acc 0.0]
                    (if (< l dv)
                      (let [sl (aget B (+ soff off l))
                            dp (aget d-lin l)]
                        (aset dS (+ off l)
                              (+ (aget dS-carry (+ off l)) (* qj dp)))
                        (recur (inc l) (+ acc (* dp sl))))
                      (aset dq j acc))))))
              (dotimes [j dk]
                (let [off (* j dv)
                      gj (aget B (+ bG dkoff j))
                      kj (aget B (+ bK dkoff j))]
                  (loop [l 0 a-g 0.0 a-k 0.0]
                    (if (< l dv)
                      (let [ds (aget dS (+ off l))
                            rl (aget rgate l)
                            sp (if (> t 0)
                                 (aget B (+ prevSoff off l))
                                 0.0)]
                        (aset dv-vec l (+ (aget dv-vec l) (* ds kj)))
                        (aset dr l (+ (aget dr l) (* (* ds gj) sp)))
                        (recur (inc l)
                               (+ a-g (* (* ds rl) sp))
                               (+ a-k (* ds (aget B (+ bV dvoff l))))))
                      (do (aset dg j a-g)
                          (aset dk-vec j a-k))))))
              (dotimes [j dk]
                (let [off (* j dv)
                      gj (aget B (+ bG dkoff j))]
                  (dotimes [l dv]
                    (let [val (* gj (aget rgate l) (aget dS (+ off l)))]
                      (aset dS-prev (+ off l) val)))))
            ;; gate derivatives
            (dotimes [j dk]
              (let [gj (aget B (+ bG dkoff j))
                    dzj (* (* (aget dg j) gj) (- 1.0 gj))]
                (aset dz j dzj)
                (aset G (+ oBg j) (+ (aget G (+ oBg j)) dzj))))
            (dotimes [l dv]
              (let [rl (aget rgate l)
                    dzrl (* (* (aget dr l) rl) (- 1.0 rl))]
                (aset dzr l dzrl)
                (aset G (+ oBr l) (+ (aget G (+ oBr l)) dzrl))))
            ;; input projections backward (including q/k activation derivative)
            (dotimes [j dk]
              (let [off (* j di)
                    dqj0 (aget dq j)
                    dkj0 (aget dk-vec j)
                    dqj (if (= qkmode 0) dqj0
                            (let [qv (aget B (+ bQ dkoff j))
                                  dvq (if (= qkmode 1)
                                        (if (> qv 0.0) 1.0 0.0)
                                        (* qv (- 1.0 qv)))]
                              (* dqj0 dvq)))
                    dkj (if (= qkmode 0) dkj0
                            (let [kv (aget B (+ bK dkoff j))
                                  dvk (if (= qkmode 1)
                                        (if (> kv 0.0) 1.0 0.0)
                                        (* kv (- 1.0 kv)))]
                              (* dkj0 dvk)))
                    dzj (aget dz j)]
                (dotimes [i di]
                  (let [ei (aget B (+ bE eoff i))]
                    (aset G (+ oWq off i) (+ (aget G (+ oWq off i)) (* dqj ei)))
                    (aset G (+ oWk off i) (+ (aget G (+ oWk off i)) (* dkj ei)))
                    (aset G (+ oWg off i) (+ (aget G (+ oWg off i)) (* dzj ei)))
                    (aset d-e i
                          (+ (+ (+ (aget d-e i)
                                   (* (aget P (+ oWq off i)) dqj))
                                (* (aget P (+ oWk off i)) dkj))
                             (* (aget P (+ oWg off i)) dzj)))))))
            (dotimes [l dv]
              (let [off (* l di)
                    dvl (aget dv-vec l)
                    dzl (aget dgate-z l)
                    dzrl (aget dzr l)]
                (dotimes [i di]
                  (let [ei (aget B (+ bE eoff i))]
                    (aset G (+ oWv off i) (+ (aget G (+ oWv off i)) (* dvl ei)))
                    (aset G (+ oWz off i) (+ (aget G (+ oWz off i)) (* dzl ei)))
                    (aset G (+ oWr off i) (+ (aget G (+ oWr off i)) (* dzrl ei)))
                    (aset d-e i
                          (+ (+ (+ (aget d-e i)
                                   (* (aget P (+ oWv off i)) dvl))
                                (* (aget P (+ oWz off i)) dzl))
                             (* (aget P (+ oWr off i)) dzrl)))))))
            ;; causal conv backward
            (dotimes [i di]
              (let [dei (+ (aget d-e i)
                           (if (> W 0) (aget swa-de (+ eoff i)) 0.0))]
                (aset G (+ oConvB i) (+ (aget G (+ oConvB i)) dei))
                (dotimes [l K]
                  (let [t2 (- t l)]
                    (if (>= t2 0)
                      (let [past-tok (aget toks t2)
                            pv (aget P (+ oE (* past-tok di) i))]
                        (aset G (+ oConvK (* i K) l)
                              (+ (aget G (+ oConvK (* i K) l)) (* dei pv)))
                        (aset G (+ oE (* past-tok di) i)
                              (+ (aget G (+ oE (* past-tok di) i))
                                 (* dei (aget P (+ oConvK (* i K) l))))))
                      nil)))))
            (dotimes [idx dkdv]
              (aset dS-carry idx (aget dS-prev idx)))
            (recur (dec t)))
          nil)))))

(defn- buf-stride ^long [k ^long V ^long di ^long dk ^long dv ^long dswa]
  (case k
    :emb di
    :e di
    :q dk
    :k dk
    :v dv
    :z dk
    :g dk
    :zg dv
    :sil dv
    :S (* dk dv)
    :rgate dv
    :o-pre dv
    :o-gated dv
    :o dv
    :rms 1
    :logits V
    :probs V
    :q-swa dswa
    :k-swa dswa
    :v-swa dv))

(defn- reconstruct-buffers ^doubles
  [cache ^long T ^long V ^long di ^long dk ^long dv ^long W ^long dswa]
  (let [[boffs btotal] (buf-layout V di dk dv T W dswa)
        B (zeros btotal)]
    (dotimes [t T]
      (let [step (nth cache t)]
        (doseq [k (if (> W 0) buf-keys base-buf-keys)]
          (let [off (long (get boffs k))
                stride (buf-stride k V di dk dv dswa)]
            (if (= k :rms)
              (aset B (+ off t) (double (:rms step)))
              (System/arraycopy ^doubles (get step k) 0 B
                                (+ off (* t stride)) stride))))))
    B))

(defn- backward-into!
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode ^long T ^double inv-n
   ^longs toks ^longs tgts ^doubles P ^doubles B ^doubles rms-g ^doubles G]
  (let [dS-carry (zeros (* dk dv))
        swa-de (zeros (* T di))]
    (backward-region V di dk dv K dff W dswa bnorm qkmode T inv-n
                     toks tgts P B G rms-g dS-carry swa-de)
    G))

(defn backward
  "Gradients of the mean cross-entropy loss w.r.t. every parameter."
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
           branch-norm qk-activation swa-sinks params] :as model} fwd]
  (if (tied-model? model)
    (pure-call :backward model fwd)
    (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        bnorm? (boolean branch-norm)
        ns (long (or swa-sinks 0))
        bnorm (bnorm-flags bnorm? ns)
        qkmode (qk-mode qk-activation)
        cache (:cache fwd)
        T (count cache)
        toks (long-array T)
        tgts (long-array T)
        _ (dotimes [t T]
            (let [step (nth cache t)]
              (aset toks t (long (:token step)))
              (aset tgts t (long (:target step)))))
        _ (validate-tokens! toks V)
        _ (validate-targets! tgts V)
        fmeta (meta fwd)
        B (if-let [b (::buffers fmeta)]
            b
            (reconstruct-buffers cache T V di dk dv W dswa))
        inv-n (/ 1.0 (double (max 1 (long (:n-pred fwd)))))
        [poffs ptotal P] (packed-params model)
        G (zeros ptotal)
        rms-g (:rms-g params)
        backward-fn (if (= :gpu (:backend model))
                      (requiring-resolve 'holon.memory.gla.gpu/backward-into!)
                      backward-into!)]
    (backward-fn V di dk dv K dff W dswa bnorm qkmode T inv-n
                 toks tgts P B rms-g G)
    (let [grads (transient {})]
      (doseq [k (param-keys-for dff W bnorm? ns)]
        (let [sz (param-size k V di dk dv K dff dswa W ns)
              off (long (get poffs k))
              a (zeros sz)]
          (System/arraycopy G off a 0 sz)
          (conj! grads [k a])))
      (persistent! grads))))
)

(defn- adam-kernel!
  [^long n ^double lr ^double beta1 ^double beta2 ^double b1t ^double b2t
   ^double eps ^double wd ^boolean decay ^long goff ^doubles p ^doubles gr ^doubles m ^doubles v]
  (native ^:hold-gc [^long n ^double lr ^double beta1 ^double beta2 ^double b1t ^double b2t
                     ^double eps ^double wd ^boolean decay ^long goff
                     ^doubles p ^doubles gr ^doubles m ^doubles v]
    (let [om1 (- 1.0 beta1)
          om2 (- 1.0 beta2)
          lrwd (- 1.0 (* lr wd))]
      (dotimes [i n]
        (let [g (aget gr (+ goff i))
              mi (+ (* beta1 (aget m i)) (* om1 g))
              vi (+ (* beta2 (aget v i)) (* om2 g g))]
          (aset m i mi)
          (aset v i vi)
          (let [mh (/ mi b1t)
                vh (/ vi b2t)
                p1 (- (aget p i) (* lr (/ mh (+ (Math/sqrt vh) eps))))]
            (if (and decay (> wd 0.0))
              (aset p i (* p1 lrwd))
              (aset p i p1))))))))

(def ^:private adam-defaults
  {:lr 0.05 :beta1 0.9 :beta2 0.999 :eps 1e-8 :weight-decay 0.0})

(defn- adam-config [opts]
  (merge adam-defaults opts))

(def ^:private adam-decay-keys
  #{:E :conv-k :Wq :Wk :Wv :Wg :Wz :Wr :Wo :Wup :Wgate :Wdown
    :Wqa :Wka :Wva :swa-sink-k :swa-sink-v})

(defn- adam-decay? [k]
  (contains? adam-decay-keys k))

(defn- adam-step!
  [{:keys [params opt d-ff swa-window branch-norm swa-sinks] :as model} grads poffs opts]
  (let [{:keys [lr beta1 beta2 eps weight-decay]} (adam-config opts)
        t (inc (long (:step model)))
        b1 (double beta1) b2 (double beta2)
        b1t (- 1.0 (Math/pow b1 t))
        b2t (- 1.0 (Math/pow b2 t))
        lr (double lr) wd (double weight-decay) eps (double eps)
        flat? (instance? double-array-class grads)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        ns (long (or swa-sinks 0))
        bnorm? (boolean branch-norm)]
    (doseq [k (param-keys-for dff W bnorm? ns)]
      (let [^doubles p (get params k)
            ^doubles gr (if flat? ^doubles grads ^doubles (get grads k))
            goff (if flat? (long (get poffs k)) 0)
            ^doubles m (get-in opt [k :m])
            ^doubles v (get-in opt [k :v])]
        (adam-kernel! (alength p) lr b1 b2 b1t b2t eps wd
                      (adam-decay? k) goff p gr m v)))
    (assoc model :step t)))

(defn train-step!
  "One full-batch gradient step on `tokens` (a sequence): forward, backward,
  Adam. Returns {:model :loss :accuracy}."
  ([model tokens] (train-step! model tokens {}))
  ([model tokens opts]
   (if (tied-model? model)
     (pure-call :train-step! model tokens opts)
     (if (= :gpu (:backend model))
       ((requiring-resolve 'holon.memory.gla.gpu/train-step!) model tokens opts)
       (let [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
                    branch-norm qk-activation swa-sinks params]} model
             V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
             dff (long (or d-ff 0))
             W (long (or swa-window 0))
             dswa (long (or d-swa dv))
             bnorm (bnorm-flags branch-norm (long (or swa-sinks 0)))
             qkmode (qk-mode qk-activation)
             [poffs ptotal P] (packed-params model)
             flat (forward-flat-packed model tokens P poffs ptotal)
             ^longs toks (:toks flat)
             ^longs tgts (:targets flat)
             ^doubles B (:B flat)
             T (long (:T flat))
             inv-n (/ 1.0 (double (max 1 (long (:n-pred flat)))))
             G (zeros ptotal)
             _ (backward-into! V di dk dv K dff W dswa bnorm qkmode T inv-n
                               toks tgts P B ^doubles (:rms-g params) G)
             model (adam-step! model G poffs opts)
             m (flat-metrics flat)]
         {:model model :loss (:loss m) :accuracy (:accuracy m)}))))
)

(defn- forward-flat-collection-packed
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
           branch-norm qk-activation swa-sinks] :as model}
   sequences ^doubles P poffs ^long ptotal]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        bnorm (bnorm-flags branch-norm (long (or swa-sinks 0)))
        qkmode (qk-mode qk-activation)
        toks (mapv #(as-tokens % V) sequences)]
    (if (= :gpu (:backend model))
      ((requiring-resolve 'holon.memory.gla.gpu/forward-flat-collection)
       V di dk dv K dff W dswa bnorm qkmode toks P poffs ptotal)
      (mapv (fn [token-array]
              (forward-flat-buffer V di dk dv K dff W dswa bnorm qkmode
                                   token-array P poffs ptotal))
            toks))))

(defn evaluate
  "Mean loss and next-token accuracy over a collection of token sequences."
  [model sequences]
  (if (tied-model? model)
    (tied/evaluate model sequences)
    (let [[poffs ptotal P] (packed-params model)
          res (mapv flat-metrics
                    (forward-flat-collection-packed model sequences P poffs ptotal))
          total-n (reduce + (map :n res))
          total-loss (reduce + (map (fn [r] (* (:loss r) (:n r))) res))
          total-correct (reduce + (map :correct res))]
    {:loss (if (pos? total-n) (/ (double total-loss) (double total-n)) 0.0)
     :accuracy (if (pos? total-n) (/ (double total-correct) (double total-n)) 0.0)}))
)

(defn next-probs
  "Next-token probability vector after a prefix of tokens (uniform for an
  empty prefix). Runs a forward pass over the prefix and reads the last
  position's softmax."
  ^doubles [{:keys [^long vocab] :as model} prefix]
  (if (tied-model? model)
    (tied/next-probs model prefix)
    (let [V (long vocab)
          toks (vec prefix)]
    (if (empty? toks)
      (let [p (double-array V) u (/ 1.0 (double V))]
        (dotimes [i V] (aset p i u))
        p)
      (let [[poffs ptotal P] (packed-params model)
            flat (forward-flat-packed model toks P poffs ptotal)
            ^doubles B (:B flat)
            T (long (:T flat))
            probs (double-array V)
            off (+ (long (:probs (:boffs flat))) (* (dec T) V))]
        (System/arraycopy B off probs 0 V)
        probs))))
)

(defn spiking-readout
  "Run the output projection Wo of a GLA model on hidden vector `o` through
  adaptive-threshold spiking and event-driven spike accumulation instead of
  dense multiplication. Returns {:logits :vth :spikes :sparsity :dense-error
  :relative-error}; the dense reference is Wo*o + bo."
  [{:keys [^long vocab ^long d-v params]} ^doubles o]
  (let [V (long vocab) dv (long d-v)
        ^doubles Wo (:Wo params) ^doubles bo (:bo params)
        {:keys [counts vth]} (spk/adaptive-threshold o 3.0)
        enc (spk/bitwise-spikes counts {:bidirectional? true})
        accum (spk/spike-accumulate enc Wo V dv)
        logits (double-array V)
        dense (double-array V)]
    (dotimes [c V]
      (let [off (* (long c) dv)]
        (aset logits c (+ (aget bo c) (* (double vth) (aget accum c))))
        (aset dense c (+ (aget bo c) (loop [l 0 acc 0.0]
                                       (if (< l dv)
                                         (recur (inc l) (+ acc (* (aget Wo (+ off l)) (aget o l))))
                                         acc))))))
    (let [err (loop [i 0 s 0.0]
                (if (< i V)
                  (let [d (- (aget logits i) (aget dense i))]
                    (recur (inc i) (+ s (* d d))))
                  (Math/sqrt s)))
          norm (loop [i 0 s 0.0]
                 (if (< i V)
                   (let [d (aget dense i)]
                     (recur (inc i) (+ s (* d d))))
                   (Math/sqrt s)))]
      {:logits logits :vth vth :spikes enc :sparsity (spk/sparsity enc)
       :dense-error err :relative-error (/ err (Math/max 1e-12 norm))})))

(defn score-stream
  "Evaluate next-token loss and accuracy over one whole token sequence in a
  single forward pass, carrying the recurrent state across every token with
  no chunk resets. Returns {:n :loss :accuracy :bpb}."
  [{:keys [vocab] :as model} tokens]
  (if (tied-model? model)
    (tied/score-stream model tokens)
    (let [[poffs ptotal P] (packed-params model)
          m (flat-metrics (forward-flat-packed model tokens P poffs ptotal))]
      (assoc m :bpb (/ (:loss m) (Math/log 2.0))))))
