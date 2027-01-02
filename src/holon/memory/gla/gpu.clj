(ns holon.memory.gla.gpu
  (:require [holon.memory.gla.gpu.kernels :as kernels]
            [holon.memory.gla.layout :as layout]
            [jolt.gpu :as gpu]
            [jolt.gpu.backprop :as backprop]
            [jolt.gpu.matrix :as matrix]))

(defn buffer-view
  "Internal shaped view into an owning buffer."
  [buffer offset shape]
  (let [n (reduce * 1 shape)]
    (apply gpu/reshape (gpu/rows buffer offset (+ offset n)) shape)))

(defn packed-scratch-views
  "Internal scratch views at offset in an owning float buffer."
  ([buffer specs] (packed-scratch-views buffer 0 specs))
  ([buffer base specs]
   (into {}
         (second
           (reduce (fn [[offset result] [k n]]
                     [(+ offset n)
                      (conj result [k (buffer-view buffer (+ (long base) (long offset)) [n])])])
                   [0 []] specs)))))

(defn scratch-size [specs]
  (reduce + 0 (map second specs)))

(defn- call-with-packed-scratch [specs f]
  (with-open [buffer (gpu/buffer :float (scratch-size specs))]
    (f (packed-scratch-views buffer specs))))

(defn- double-array-from-floats ^doubles [^floats values]
  (let [n (alength values)
        out (double-array n)]
    (dotimes [i n]
      (aset out i (double (aget values i))))
    out))

(defn- read-metrics [^long T loss-buf stats-buf]
  (if (zero? T)
    {:loss 0.0 :stats (long-array [0 0]) :n-pred 0}
    (let [float-losses (gpu/read loss-buf)
          stat-values (gpu/read stats-buf)
          loss (reduce + 0.0 (map double float-losses))
          correct (loop [t 0 acc 0]
                    (if (< t T)
                      (recur (inc t) (+ acc (aget stat-values (* 2 t))))
                      acc))
          n (loop [t 0 acc 0]
              (if (< t T)
                (recur (inc t) (+ acc (aget stat-values (inc (* 2 t)))))
                acc))]
      {:loss loss :stats (long-array [correct n]) :n-pred (max 0 (dec T))})))

(defn forward-scratch-specs [^long T ^long dv ^long dff ^long W]
  (let [ffn-size (* T (max 1 dff))]
    [[:ffn-up ffn-size]
     [:ffn-gate ffn-size]
     [:ffn-h ffn-size]
     [:ffn-o (* T dv)]
     [:lin-raw (* T dv)]
     [:branch-rms T]
     [:swa-scores (* T (if (pos? W) (+ W 4) 1))]
     [:swa-raw (* T dv)]
     [:swa-norm (* T dv)]
     [:swa-rms T]
     [:rinv T]]))

(defn- call-with-forward-scratch [^long T ^long dv ^long dff ^long W f]
  (call-with-packed-scratch (forward-scratch-specs T dv dff W) f))

(defn- run-ffn-forward!
  [^long dff Wup bup Wgate bgate Wdown bdown o-gated up gate h ffn-o]
  (when (pos? dff)
    (matrix/mm! o-gated (gpu/trans Wup) up)
    (matrix/mm! o-gated (gpu/trans Wgate) gate)
    (kernels/swiglu! up bup gate bgate h)
    (matrix/mm! h (gpu/trans Wdown) ffn-o)
    (kernels/ffn-residual-bias! ffn-o bdown o-gated)))

(defn- run-forward!
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa ^long T
   ^long bnorm ^long qkmode
   token-buf target-buf pbuf bbuf loss-buf stats-buf poffs boffs scratch]
  (when (pos? T)
    (let [pview (fn [k shape] (buffer-view pbuf (long (get poffs k)) shape))
          bview (fn [k shape] (buffer-view bbuf (long (get boffs k)) shape))
          branch-norm? (= 1 (bit-and bnorm 1))
          ns (bit-shift-right bnorm 1)
          E (pview :E [V di])
          conv-k (pview :conv-k [di K])
          conv-b (pview :conv-b [di])
          Wq (pview :Wq [dk di])
          Wk (pview :Wk [dk di])
          Wv (pview :Wv [dv di])
          Wg (pview :Wg [dk di])
          bg (pview :bg [dk])
          Wz (pview :Wz [dv di])
          bz (pview :bz [dv])
          Wr (pview :Wr [dv di])
          br (pview :br [dv])
          rms-g (pview :rms-g [dv])
          Wo (pview :Wo [V dv])
          bo (pview :bo [V])
          Wup (when (pos? dff) (pview :Wup [dff dv]))
          bup (when (pos? dff) (pview :bup [dff]))
          Wgate (when (pos? dff) (pview :Wgate [dff dv]))
          bgate (when (pos? dff) (pview :bgate [dff]))
          Wdown (when (pos? dff) (pview :Wdown [dv dff]))
          bdown (when (pos? dff) (pview :bdown [dv]))
          norm-gla-g (when branch-norm? (pview :norm-gla-g [dv]))
          Wqa (when (pos? W) (pview :Wqa [dswa di]))
          Wka (when (pos? W) (pview :Wka [dswa di]))
          Wva (when (pos? W) (pview :Wva [dv di]))
          b-lag (when (pos? W) (pview :b_lag [W]))
          norm-swa-g (when (and branch-norm? (pos? W)) (pview :norm-swa-g [dv]))
          sink-k (when (pos? W) (if (pos? ns) (pview :swa-sink-k [(* ns dswa)]) b-lag))
          sink-v (when (pos? W) (if (pos? ns) (pview :swa-sink-v [(* ns dv)]) b-lag))
          emb (bview :emb [T di])
          e (bview :e [T di])
          q (bview :q [T dk])
          k (bview :k [T dk])
          v (bview :v [T dv])
          z (bview :z [T dk])
          g (bview :g [T dk])
          zg (bview :zg [T dv])
          sil (bview :sil [T dv])
          S (bview :S [T dk dv])
          rgate (bview :rgate [T dv])
          o-pre (bview :o-pre [T dv])
          o-gated (bview :o-gated [T dv])
          o (bview :o [T dv])
          rms (bview :rms [T])
          logits (bview :logits [T V])
          probs (bview :probs [T V])
          q-swa (when (pos? W) (bview :q-swa [T dswa]))
          k-swa (when (pos? W) (bview :k-swa [T dswa]))
          v-swa (when (pos? W) (bview :v-swa [T dv]))
          ffn-up (gpu/reshape (:ffn-up scratch) T (max 1 dff))
          ffn-gate (gpu/reshape (:ffn-gate scratch) T (max 1 dff))
          ffn-h (gpu/reshape (:ffn-h scratch) T (max 1 dff))
          ffn-o (gpu/reshape (:ffn-o scratch) T dv)
          lin-raw (gpu/reshape (:lin-raw scratch) T dv)
          branch-rms (gpu/reshape (:branch-rms scratch) T)
          swa-scores (gpu/reshape (:swa-scores scratch) T (if (pos? W) (+ W 4) 1))
          swa-raw (gpu/reshape (:swa-raw scratch) T dv)
          swa-norm (gpu/reshape (:swa-norm scratch) T dv)
          swa-rms (gpu/reshape (:swa-rms scratch) T)]
      (gpu/batch
        (kernels/causal-conv! token-buf E conv-k conv-b emb e)
        (kernels/projection-forward! e Wq Wk Wv Wg Wz Wr bg bz br
                                     q k v z g zg sil rgate qkmode)
        (when (pos? W)
          (kernels/swa-projection-forward! e Wqa Wka Wva q-swa k-swa v-swa)
          (kernels/swa-forward! q-swa k-swa v-swa b-lag sink-k sink-v
                                swa-scores swa-raw W ns))
        (kernels/recurrent-forward! k v g rgate S)
        (kernels/recurrent-readout! q S (if branch-norm? lin-raw o-pre))
        (when branch-norm?
          (kernels/rmsnorm! lin-raw norm-gla-g branch-rms o-pre)
          (when (pos? W)
            (kernels/rmsnorm! swa-raw norm-swa-g swa-rms swa-norm)))
        (if (pos? W)
          (kernels/residual-gate! o-pre (if branch-norm? swa-norm swa-raw) sil o-gated)
          (kernels/gate! o-pre sil o-gated))
        (run-ffn-forward! dff Wup bup Wgate bgate Wdown bdown
                          o-gated ffn-up ffn-gate ffn-h ffn-o)
        (kernels/rmsnorm-inv! (if (pos? dff) ffn-o o-gated) rms-g rms o (:rinv scratch))
        (matrix/mm! o (gpu/trans Wo) logits)
        (kernels/softmax-loss! logits bo probs target-buf loss-buf stats-buf)))))

(defn forward-buffers!
  "Run forward on caller-owned buffers and read only metrics."
  [{:keys [V di dk dv K dff W dswa T bnorm qkmode]}
   {:keys [token-buf target-buf pbuf bbuf loss-buf stats-buf poffs boffs scratch]}]
  (run-forward! V di dk dv K dff W dswa T bnorm qkmode
                token-buf target-buf pbuf bbuf loss-buf stats-buf
                poffs boffs scratch)
  (read-metrics T loss-buf stats-buf))

(defn- forward-flat-buffer-with-param-buffer
  ([^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
    ^long bnorm ^long qkmode ^longs toks pbuf poffs ^long ptotal]
   (forward-flat-buffer-with-param-buffer
     V di dk dv K dff W dswa bnorm qkmode toks pbuf poffs ptotal true))
  ([^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
    ^long bnorm ^long qkmode ^longs toks pbuf poffs ^long ptotal materialize-activations?]
   (let [T (alength toks)
         [boffs btotal] (layout/buf-layout V di dk dv T W dswa)
         targets (long-array T)]
     (dotimes [t T]
       (aset targets t (if (< (inc t) T) (aget toks (inc t)) -1)))
     (with-open [token-buf (gpu/buffer :long toks)
                 target-buf (gpu/buffer :long targets)
                 bbuf (gpu/buffer :float btotal)
                 loss-buf (gpu/buffer :float T)
                 stats-buf (gpu/buffer :long T 2)]
       (call-with-forward-scratch
         T dv dff W
         (fn [scratch]
           (cond->
             (forward-buffers!
               {:V V :di di :dk dk :dv dv :K K :dff dff :W W :dswa dswa
                :T T :bnorm bnorm :qkmode qkmode}
               {:token-buf token-buf :target-buf target-buf :pbuf pbuf :bbuf bbuf
                :loss-buf loss-buf :stats-buf stats-buf :poffs poffs :boffs boffs
                :scratch scratch})
             materialize-activations? (assoc :B (double-array-from-floats (gpu/read bbuf)))
             true (assoc :toks toks
                         :targets targets
                         :T T
                         :boffs boffs
                         :poffs poffs
                         :ptotal ptotal))))))))

(defn forward-flat-buffer
  "Run independent-gate GLA forward in float32 GPU buffers and materialize
  the ordinary flat double-array result at the public boundary."
  ([^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
    ^long bnorm ^long qkmode ^longs toks ^doubles P poffs ^long ptotal]
   (forward-flat-buffer V di dk dv K dff W dswa bnorm qkmode
                        toks P poffs ptotal true))
  ([^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
    ^long bnorm ^long qkmode ^longs toks ^doubles P poffs ^long ptotal
    materialize-activations?]
   (with-open [pbuf (gpu/buffer :float (float-array P))]
     (forward-flat-buffer-with-param-buffer
       V di dk dv K dff W dswa bnorm qkmode toks pbuf poffs ptotal
       materialize-activations?))))

(defn forward-flat-collection
  "Run validated token sequences with one packed-parameter upload."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode token-seqs ^doubles P poffs ^long ptotal]
  (if (empty? token-seqs)
    []
    (with-open [pbuf (gpu/buffer :float (float-array P))]
      (mapv (fn [toks]
              (forward-flat-buffer-with-param-buffer
                V di dk dv K dff W dswa bnorm qkmode toks pbuf poffs ptotal false))
            token-seqs))))

(defn backward-scratch-specs
  [^long V ^long di ^long dk ^long dv ^long T ^long dff ^long W ^long dswa]
  (let [ffn-size (* T (max 1 dff))
        swa-width (if (pos? W) dswa 1)]
    [[:dlogits (* T V)]
     [:d-o (* T dv)]
     [:d-o-gated (* T dv)]
     [:d-o-pre (* T dv)]
     [:d-zg (* T dv)]
     [:dq (* T dk)]
     [:dk (* T dk)]
     [:dv (* T dv)]
     [:dz (* T dk)]
     [:dr (* T dv)]
     [:d-e (* T di)]
     [:dS0 (* dk dv)]
     [:recurrent-partials (* 5 T dk dv)]
     [:d-ffn-h ffn-size]
     [:d-ffn-up ffn-size]
     [:d-ffn-gate ffn-size]
     [:d-swa (* T dv)]
     [:d-q-swa (* T swa-width)]
     [:d-k-swa (* T swa-width)]
     [:d-v-swa (* T dv)]
     [:d-swa-scores (* T (if (pos? W) (+ W 4) 1))]]))

(defn- call-with-backward-scratch
  [^long V ^long di ^long dk ^long dv ^long T ^long dff ^long W ^long dswa f]
  (call-with-packed-scratch
    (backward-scratch-specs V di dk dv T dff W dswa)
    (fn [backward-scratch]
      (call-with-forward-scratch
        T dv dff W
        (fn [forward-scratch]
          (f (merge forward-scratch backward-scratch)))))))

(defn- run-backward!
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa ^long T
   ^long bnorm ^long qkmode ^double inv-n
   token-buf target-buf pbuf bbuf gbuf poffs boffs scratch]
  (matrix/fill! 0.0 gbuf)
  (when (pos? T)
    (let [pview (fn [k shape] (buffer-view pbuf (long (get poffs k)) shape))
          bview (fn [k shape] (buffer-view bbuf (long (get boffs k)) shape))
          gview (fn [k shape] (buffer-view gbuf (long (get poffs k)) shape))
          branch-norm? (= 1 (bit-and bnorm 1))
          ns (bit-shift-right bnorm 1)
          E (pview :E [V di])
          conv-k (pview :conv-k [di K])
          Wq (pview :Wq [dk di])
          Wk (pview :Wk [dk di])
          Wv (pview :Wv [dv di])
          Wg (pview :Wg [dk di])
          Wz (pview :Wz [dv di])
          Wr (pview :Wr [dv di])
          rms-gain (pview :rms-g [dv])
          Wo (pview :Wo [V dv])
          Wup (when (pos? dff) (pview :Wup [dff dv]))
          bup (when (pos? dff) (pview :bup [dff]))
          Wgate (when (pos? dff) (pview :Wgate [dff dv]))
          bgate (when (pos? dff) (pview :bgate [dff]))
          Wdown (when (pos? dff) (pview :Wdown [dv dff]))
          bdown (when (pos? dff) (pview :bdown [dv]))
          norm-gla-g (when branch-norm? (pview :norm-gla-g [dv]))
          Wqa (when (pos? W) (pview :Wqa [dswa di]))
          Wka (when (pos? W) (pview :Wka [dswa di]))
          Wva (when (pos? W) (pview :Wva [dv di]))
          b-lag (when (pos? W) (pview :b_lag [W]))
          norm-swa-g (when (and branch-norm? (pos? W)) (pview :norm-swa-g [dv]))
          sink-k (when (pos? W) (if (pos? ns) (pview :swa-sink-k [(* ns dswa)]) b-lag))
          sink-v (when (pos? W) (if (pos? ns) (pview :swa-sink-v [(* ns dv)]) b-lag))
          e (bview :e [T di])
          q (bview :q [T dk])
          k (bview :k [T dk])
          v (bview :v [T dv])
          g (bview :g [T dk])
          zg (bview :zg [T dv])
          sil (bview :sil [T dv])
          S (bview :S [T dk dv])
          rgate (bview :rgate [T dv])
          o-pre (bview :o-pre [T dv])
          o-gated (bview :o-gated [T dv])
          o (bview :o [T dv])
          rms (bview :rms [T])
          probs (bview :probs [T V])
          q-swa (when (pos? W) (bview :q-swa [T dswa]))
          k-swa (when (pos? W) (bview :k-swa [T dswa]))
          v-swa (when (pos? W) (bview :v-swa [T dv]))
          gE (gview :E [V di])
          gConvK (gview :conv-k [di K])
          gConvB (gview :conv-b [di])
          gWq (gview :Wq [dk di])
          gWk (gview :Wk [dk di])
          gWv (gview :Wv [dv di])
          gWg (gview :Wg [dk di])
          gBg (gview :bg [dk])
          gWz (gview :Wz [dv di])
          gBz (gview :bz [dv])
          gWr (gview :Wr [dv di])
          gBr (gview :br [dv])
          gRms (gview :rms-g [dv])
          gWo (gview :Wo [V dv])
          gBo (gview :bo [V])
          gWup (when (pos? dff) (gview :Wup [dff dv]))
          gBup (when (pos? dff) (gview :bup [dff]))
          gWgate (when (pos? dff) (gview :Wgate [dff dv]))
          gBgate (when (pos? dff) (gview :bgate [dff]))
          gWdown (when (pos? dff) (gview :Wdown [dv dff]))
          gBdown (when (pos? dff) (gview :bdown [dv]))
          gNormGla (when branch-norm? (gview :norm-gla-g [dv]))
          gWqa (when (pos? W) (gview :Wqa [dswa di]))
          gWka (when (pos? W) (gview :Wka [dswa di]))
          gWva (when (pos? W) (gview :Wva [dv di]))
          gBLag (when (pos? W) (gview :b_lag [W]))
          gNormSwa (when (and branch-norm? (pos? W)) (gview :norm-swa-g [dv]))
          gSinkK (when (and (pos? W) (pos? ns)) (gview :swa-sink-k [ns dswa]))
          gSinkV (when (and (pos? W) (pos? ns)) (gview :swa-sink-v [ns dv]))
          dlogits (gpu/reshape (:dlogits scratch) T V)
          d-o (gpu/reshape (:d-o scratch) T dv)
          d-o-gated (gpu/reshape (:d-o-gated scratch) T dv)
          d-o-pre (gpu/reshape (:d-o-pre scratch) T dv)
          d-zg (gpu/reshape (:d-zg scratch) T dv)
          dq (gpu/reshape (:dq scratch) T dk)
          d-k (gpu/reshape (:dk scratch) T dk)
          d-v (gpu/reshape (:dv scratch) T dv)
          d-z (gpu/reshape (:dz scratch) T dk)
          d-r (gpu/reshape (:dr scratch) T dv)
          d-e (gpu/reshape (:d-e scratch) T di)
          rinv (gpu/reshape (:rinv scratch) T)
          dS0 (gpu/reshape (:dS0 scratch) dk dv)
          rpview (fn [n] (buffer-view (:recurrent-partials scratch) (* n T dk dv) [T dk dv]))
          dq-partials (rpview 0)
          dk-partials (rpview 1)
          dz-partials (rpview 2)
          dv-partials (rpview 3)
          dr-partials (rpview 4)
          ffn-up (gpu/reshape (:ffn-up scratch) T (max 1 dff))
          ffn-gate (gpu/reshape (:ffn-gate scratch) T (max 1 dff))
          ffn-h (gpu/reshape (:ffn-h scratch) T (max 1 dff))
          ffn-o (gpu/reshape (:ffn-o scratch) T dv)
          lin-raw (gpu/reshape (:lin-raw scratch) T dv)
          branch-rms (gpu/reshape (:branch-rms scratch) T)
          d-ffn-h (gpu/reshape (:d-ffn-h scratch) T (max 1 dff))
          d-ffn-up (gpu/reshape (:d-ffn-up scratch) T (max 1 dff))
          d-ffn-gate (gpu/reshape (:d-ffn-gate scratch) T (max 1 dff))
          swa-scores (gpu/reshape (:swa-scores scratch) T (if (pos? W) (+ W 4) 1))
          swa-raw (gpu/reshape (:swa-raw scratch) T dv)
          swa-norm (gpu/reshape (:swa-norm scratch) T dv)
          swa-rms (gpu/reshape (:swa-rms scratch) T)
          d-swa (gpu/reshape (:d-swa scratch) T dv)
          dq-swa (gpu/reshape (:d-q-swa scratch) T (if (pos? W) dswa 1))
          dk-swa (gpu/reshape (:d-k-swa scratch) T (if (pos? W) dswa 1))
          dv-swa (gpu/reshape (:d-v-swa scratch) T dv)
          d-swa-scores (gpu/reshape (:d-swa-scores scratch) T (if (pos? W) (+ W 4) 1))]
      (gpu/batch
        (kernels/softmax-backward! probs target-buf dlogits inv-n)
        (backprop/matmul-grad-a! dlogits (gpu/trans Wo) d-o)
        (backprop/matmul-grad-b! o dlogits (gpu/trans gWo))
        (kernels/bias-grad! dlogits gBo)
        (when (:recompute-scratch? scratch)
          (run-ffn-forward! dff Wup bup Wgate bgate Wdown bdown
                            o-gated ffn-up ffn-gate ffn-h ffn-o)
          (when (and (pos? W) branch-norm?)
            (kernels/swa-forward! q-swa k-swa v-swa b-lag sink-k sink-v
                                  swa-scores swa-raw W ns)
            (kernels/rmsnorm! swa-raw norm-swa-g swa-rms swa-norm))
          (when branch-norm?
            (kernels/recurrent-readout! q S lin-raw)
            (kernels/rmsnorm! lin-raw norm-gla-g branch-rms d-o-pre)))
        (when (and (pos? W) (:recompute-scratch? scratch))
          (kernels/swa-backward-scores! q-swa k-swa b-lag sink-k swa-scores W ns))
        (when (:recompute-scratch? scratch)
          (kernels/rms-reciprocal! rms rinv)))
      (backprop/rmsnorm-backward! (if (pos? dff) ffn-o o-gated)
                                  rms-gain d-o rinv d-o-gated gRms)
      (when (pos? dff)
        (gpu/batch
          (backprop/matmul-grad-b! ffn-h d-o-gated (gpu/trans gWdown))
          (backprop/matmul-grad-a! d-o-gated (gpu/trans Wdown) d-ffn-h)
          (kernels/swiglu-backward! ffn-up ffn-gate d-ffn-h d-ffn-up d-ffn-gate)
          (backprop/matmul-grad-b! o-gated d-ffn-up (gpu/trans gWup))
          (backprop/matmul-grad-b! o-gated d-ffn-gate (gpu/trans gWgate))
          (kernels/ffn-bias-backward! d-o-gated d-ffn-up d-ffn-gate gBdown gBup gBgate)
          (matrix/mm! 1.0 d-ffn-up Wup 1.0 d-o-gated)
          (matrix/mm! 1.0 d-ffn-gate Wgate 1.0 d-o-gated)))
      (if (and (pos? W) (not branch-norm?))
        (kernels/silu-swa-backward! o-pre sil zg d-o-gated d-o-pre d-zg d-swa)
        (kernels/silu-backward! o-pre sil zg d-o-gated d-o-pre d-zg))
      (when branch-norm?
        (gpu/batch
          (kernels/rms-reciprocal! branch-rms rinv))
        (backprop/rmsnorm-backward! lin-raw norm-gla-g d-o-pre rinv
                                    d-o-gated gNormGla))
      (when (and (pos? W) branch-norm?)
        (gpu/batch
          (kernels/rms-reciprocal! swa-rms rinv))
        (backprop/rmsnorm-backward! swa-raw norm-swa-g d-o-pre rinv
                                    d-swa gNormSwa))
      (when (pos? W)
        (gpu/batch
          (kernels/swa-softmax-backward! swa-scores v-swa sink-v d-swa
                                         d-swa-scores W ns))
        (gpu/batch
          (kernels/swa-projection-backward!
            q-swa k-swa sink-k swa-scores d-swa-scores d-swa
            dq-swa dk-swa dv-swa W ns)
          (kernels/swa-lag-grad! d-swa-scores gBLag)
          (when (pos? ns)
            (kernels/swa-sink-key-grad! q-swa d-swa-scores gSinkK W ns)
            (kernels/swa-sink-value-grad! swa-scores d-swa gSinkV W ns))))
      (let [d-lin (if branch-norm? d-o-gated d-o-pre)]
        (kernels/recurrent-backward-partials!
          q S d-lin dS0 dq-partials dk-partials dz-partials dv-partials dr-partials
          k v g rgate)
        (kernels/recurrent-backward-reduce!
          dq-partials dk-partials dz-partials dv-partials dr-partials
          q k g rgate qkmode dq d-k d-z d-v d-r))
      (gpu/batch
        (if (pos? W)
          (do
            (kernels/swa-base-weight-backward!
              e dq d-k d-v d-z d-zg d-r dq-swa dk-swa dv-swa
              gWq gWk gWv gWg gWz gWr gWqa gWka gWva)
            (kernels/swa-base-input-backward!
              Wq Wk Wv Wg Wz Wr Wqa Wka Wva
              dq d-k d-v d-z d-zg d-r dq-swa dk-swa dv-swa d-e))
          (do
            (kernels/projection-weight-backward!
              e dq d-k d-v d-z d-zg d-r gWq gWk gWv gWg gWz gWr)
            (kernels/projection-input-backward!
              Wq Wk Wv Wg Wz Wr dq d-k d-v d-z d-zg d-r d-e 0)))
        (kernels/projection-bias-backward! d-z d-zg d-r gBg gBz gBr))
      (gpu/batch
        (kernels/causal-conv-backward! d-e token-buf E conv-k gConvK)
        (kernels/bias-grad! d-e gConvB)
        (kernels/embedding-backward! d-e token-buf conv-k gE)))))

(defn backward-into!
  "Backpropagate independent-gate GLA through the CPU-materialized forward
  buffer, accumulating the packed float32 GPU gradient into the double array G."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode ^long T ^double inv-n
   ^longs toks ^longs tgts ^doubles P ^doubles B ^doubles _rms-g ^doubles G]
  (if (zero? T)
    G
    (let [[poffs ptotal] (layout/param-layout V di dk dv K dff dswa W
                                               (= 1 (bit-and bnorm 1))
                                               (bit-shift-right bnorm 1))
          [boffs _] (layout/buf-layout V di dk dv T W dswa)]
      (with-open [pbuf (gpu/buffer :float (float-array P))
                  bbuf (gpu/buffer :float (float-array B))
                  token-buf (gpu/buffer :long toks)
                  target-buf (gpu/buffer :long tgts)
                  gbuf (gpu/buffer :float (float-array ptotal))]
        (call-with-backward-scratch
          V di dk dv T dff W dswa
          (fn [scratch]
            (run-backward! V di dk dv K dff W dswa T bnorm qkmode inv-n
                           token-buf target-buf pbuf bbuf gbuf poffs boffs (assoc scratch :recompute-scratch? true))
            (let [float-G (gpu/read gbuf)]
              (dotimes [i ptotal]
                (aset G i (+ (aget G i) (double (aget float-G i)))))
              G)))))))

(defn- copy-floats! [^floats source ^long offset ^doubles target]
  (dotimes [i (alength target)]
    (aset target i (double (aget source (+ offset i))))))

(defn train-step-buffers!
  "Run the complete train step on caller-owned buffers and read only metrics."
  [{:keys [V di dk dv K dff W dswa T bnorm qkmode inv-n lr b1 b2 b1t b2t eps wd]}
   {:keys [token-buf target-buf pbuf bbuf gbuf mbuf vbuf decay-buf
           loss-buf stats-buf poffs boffs scratch]}]
  (gpu/batch
    (run-forward! V di dk dv K dff W dswa T bnorm qkmode
                  token-buf target-buf pbuf bbuf loss-buf stats-buf poffs boffs scratch)
    (run-backward! V di dk dv K dff W dswa T bnorm qkmode inv-n
                   token-buf target-buf pbuf bbuf gbuf poffs boffs
                   (assoc scratch :recompute-scratch? false))
    (kernels/adam-packed! pbuf gbuf mbuf vbuf decay-buf lr b1 b2 b1t b2t eps wd))
  (read-metrics T loss-buf stats-buf))

(defn train-step!
  "Run one complete GLA training step without materializing activations or
  gradients on the CPU. Public model and optimizer arrays are updated at return."
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
           branch-norm qk-activation swa-sinks params opt step] :as model}
   tokens opts]
  (let [V (long vocab)
        di (long d-in)
        dk (long d-k)
        dv (long d-v)
        K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        bnorm (+ (if branch-norm 1 0) (* 2 (long (or swa-sinks 0))))
        qkmode (case (or qk-activation :none)
                 :none 0
                 :relu 1
                 :sigmoid 2)
        [poffs ptotal P] (layout/packed-params model)
        M (layout/packed-opt opt :m poffs ptotal)
        V-state (layout/packed-opt opt :v poffs ptotal)
        toks ((requiring-resolve 'holon.memory.gla/as-tokens) tokens V)
        T (alength toks)
        targets (long-array T)
        [boffs btotal] (layout/buf-layout V di dk dv T W dswa)
        inv-n (/ 1.0 (double (max 1 (dec T))))
        t (inc (long step))
        {:keys [lr beta1 beta2 eps weight-decay]}
        ((requiring-resolve 'holon.memory.gla/adam-config) opts)
        lr (double lr)
        b1 (double beta1)
        b2 (double beta2)
        b1t (- 1.0 (Math/pow b1 t))
        b2t (- 1.0 (Math/pow b2 t))
        eps (double eps)
        wd (double weight-decay)
        decay? (requiring-resolve 'holon.memory.gla/adam-decay?)
        decay-mask (long-array ptotal)]
    (dotimes [i T]
      (aset targets i (if (< (inc i) T) (aget toks (inc i)) -1)))
    (doseq [k (keys poffs)]
      (let [offset (long (get poffs k))
            ^doubles p (get params k)
            mask (if (decay? k) 1 0)]
        (dotimes [i (alength p)]
          (aset decay-mask (+ offset i) mask))))
    (with-open [pbuf (gpu/buffer :float (float-array P))
                mbuf (gpu/buffer :float (float-array M))
                vbuf (gpu/buffer :float (float-array V-state))
                token-buf (gpu/buffer :long toks)
                target-buf (gpu/buffer :long targets)
                bbuf (gpu/buffer :float btotal)
                gbuf (gpu/buffer :float (float-array ptotal))
                decay-buf (gpu/buffer :long decay-mask)
                loss-buf (gpu/buffer :float T)
                stats-buf (gpu/buffer :long T 2)]
      (call-with-backward-scratch
        V di dk dv T dff W dswa
        (fn [scratch]
          (let [{:keys [loss stats]}
                (train-step-buffers!
                  {:V V :di di :dk dk :dv dv :K K :dff dff :W W :dswa dswa
                   :T T :bnorm bnorm :qkmode qkmode :inv-n inv-n
                   :lr lr :b1 b1 :b2 b2 :b1t b1t :b2t b2t :eps eps :wd wd}
                  {:token-buf token-buf :target-buf target-buf :pbuf pbuf :bbuf bbuf
                   :gbuf gbuf :mbuf mbuf :vbuf vbuf :decay-buf decay-buf
                   :loss-buf loss-buf :stats-buf stats-buf :poffs poffs :boffs boffs
                   :scratch scratch})
                new-P (gpu/read pbuf)
                new-M (gpu/read mbuf)
                new-V (gpu/read vbuf)
                n (aget stats 1)
                correct (aget stats 0)]
            (doseq [k (keys poffs)]
              (let [offset (long (get poffs k))]
                (copy-floats! new-P offset (get params k))
                (copy-floats! new-M offset (get-in opt [k :m]))
                (copy-floats! new-V offset (get-in opt [k :v]))))
            {:model (assoc model :step t)
             :loss (if (pos? n) (/ loss (double n)) 0.0)
             :accuracy (if (pos? n) (/ (double correct) (double n)) 0.0)}))))))
