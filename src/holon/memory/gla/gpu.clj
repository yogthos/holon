(ns holon.memory.gla.gpu
  (:require [holon.memory.gla.gpu.kernels :as kernels]
            [holon.memory.gla.layout :as layout]
            [jolt.gpu :as gpu]
            [jolt.gpu.backprop :as backprop]
            [jolt.gpu.matrix :as matrix]))

(defn- view [buffer offset shape]
  (let [n (reduce * 1 shape)]
    (apply gpu/reshape (gpu/rows buffer offset (+ offset n)) shape)))

(defn- double-array-from-floats ^doubles [^floats values]
  (let [n (alength values)
        out (double-array n)]
    (dotimes [i n]
      (aset out i (double (aget values i))))
    out))

(defn- read-metrics [^long T loss-buf stats-buf]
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
    {:loss loss :stats (long-array [correct n]) :n-pred (max 0 (dec T))}))

(defn- call-with-forward-scratch [^long T ^long dv ^long dff ^long W f]
  (let [ffn-size (* T (max 1 dff))]
    (with-open [ffn-up-buf (gpu/buffer :float ffn-size)
                ffn-gate-buf (gpu/buffer :float ffn-size)
                ffn-h-buf (gpu/buffer :float ffn-size)
                ffn-o-buf (gpu/buffer :float (* T dv))
                lin-raw-buf (gpu/buffer :float (* T dv))
                branch-rms-buf (gpu/buffer :float T)
                swa-scores-buf (gpu/buffer :float (* T (if (pos? W) (+ W 4) 1)))
                swa-raw-buf (gpu/buffer :float (* T dv))
                swa-norm-buf (gpu/buffer :float (* T dv))
                swa-rms-buf (gpu/buffer :float T)]
      (f {:ffn-up ffn-up-buf
          :ffn-gate ffn-gate-buf
          :ffn-h ffn-h-buf
          :ffn-o ffn-o-buf
          :lin-raw lin-raw-buf
          :branch-rms branch-rms-buf
          :swa-scores swa-scores-buf
          :swa-raw swa-raw-buf
          :swa-norm swa-norm-buf
          :swa-rms swa-rms-buf}))))

(defn- run-ffn-forward!
  [^long dff Wup bup Wgate bgate Wdown bdown o-gated up gate h ffn-o]
  (when (pos? dff)
    (matrix/mm! o-gated (gpu/trans Wup) up)
    (kernels/add-bias! up bup)
    (matrix/mm! o-gated (gpu/trans Wgate) gate)
    (kernels/add-bias! gate bgate)
    (kernels/swiglu! up gate h)
    (matrix/mm! h (gpu/trans Wdown) ffn-o)
    (kernels/add-bias! ffn-o bdown)
    (kernels/residual-add! ffn-o o-gated)))

(defn- run-forward!
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa ^long T
   ^long bnorm ^long qkmode
   token-buf target-buf pbuf bbuf loss-buf stats-buf poffs boffs scratch]
  (let [pview (fn [k shape] (view pbuf (long (get poffs k)) shape))
        bview (fn [k shape] (view bbuf (long (get boffs k)) shape))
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
    (when (pos? T)
      (gpu/batch
        (kernels/embed! token-buf E emb)
        (kernels/causal-conv! token-buf E conv-k conv-b e)
        (matrix/mm! e (gpu/trans Wq) q)
        (matrix/mm! e (gpu/trans Wk) k)
        (kernels/qk-activation! q k qkmode)
        (matrix/mm! e (gpu/trans Wv) v)
        (when (pos? W)
          (matrix/mm! e (gpu/trans Wqa) q-swa)
          (matrix/mm! e (gpu/trans Wka) k-swa)
          (matrix/mm! e (gpu/trans Wva) v-swa)
          (kernels/swa-forward! q-swa k-swa v-swa b-lag sink-k sink-v
                                swa-scores swa-raw W ns))
        (matrix/mm! e (gpu/trans Wg) z)
        (matrix/mm! e (gpu/trans Wz) zg)
        (matrix/mm! e (gpu/trans Wr) rgate)
        (kernels/forget-gate! z bg g)
        (kernels/value-gates! zg bz sil rgate br)
        (kernels/initial-state! (gpu/row k 0) (gpu/row v 0) (gpu/row S 0))
        (dotimes [t (dec T)]
          (let [t (inc t)]
            (kernels/state-step! (gpu/row k t) (gpu/row v t)
                                 (gpu/row g t) (gpu/row rgate t)
                                 (gpu/row S (dec t)) (gpu/row S t))))
        (dotimes [t T]
          (kernels/linear-readout! (gpu/row q t) (gpu/row S t)
                                   (gpu/row (if branch-norm? lin-raw o-pre) t)))
        (if branch-norm?
          (do
            (kernels/rmsnorm! lin-raw norm-gla-g branch-rms o-pre)
            (when (pos? W)
              (kernels/rmsnorm! swa-raw norm-swa-g swa-rms swa-norm)
              (kernels/residual-add! o-pre swa-norm))
            (kernels/gate! o-pre sil o-gated))
          (do
            (when (pos? W)
              (kernels/residual-add! o-pre swa-raw))
            (kernels/gate! o-pre sil o-gated)))
        (run-ffn-forward! dff Wup bup Wgate bgate Wdown bdown
                          o-gated ffn-up ffn-gate ffn-h ffn-o)
        (kernels/rmsnorm! (if (pos? dff) ffn-o o-gated) rms-g rms o)
        (matrix/mm! o (gpu/trans Wo) logits)
        (kernels/add-bias! logits bo)
        (kernels/softmax-loss! logits probs target-buf loss-buf stats-buf)))))

(defn- forward-flat-buffer-with-param-buffer
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode ^longs toks pbuf poffs ^long ptotal]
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
          (run-forward! V di dk dv K dff W dswa T bnorm qkmode
                        token-buf target-buf pbuf bbuf
                        loss-buf stats-buf poffs boffs scratch)
          (merge
            (read-metrics T loss-buf stats-buf)
            {:B (double-array-from-floats (gpu/read bbuf))
             :toks toks
             :targets targets
             :T T
             :boffs boffs
             :poffs poffs
             :ptotal ptotal}))))))

(defn forward-flat-buffer
  "Run independent-gate GLA forward in float32 GPU buffers and materialize
  the ordinary flat double-array result at the public boundary."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode ^longs toks ^doubles P poffs ^long ptotal]
  (with-open [pbuf (gpu/buffer :float (float-array P))]
    (forward-flat-buffer-with-param-buffer
      V di dk dv K dff W dswa bnorm qkmode toks pbuf poffs ptotal)))

(defn forward-flat-collection
  "Run validated token sequences with one packed-parameter upload."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode token-seqs ^doubles P poffs ^long ptotal]
  (with-open [pbuf (gpu/buffer :float (float-array P))]
    (mapv (fn [toks]
            (forward-flat-buffer-with-param-buffer
              V di dk dv K dff W dswa bnorm qkmode toks pbuf poffs ptotal))
          token-seqs)))

(defn- call-with-backward-scratch
  [^long V ^long di ^long dk ^long dv ^long T ^long dff ^long W ^long dswa f]
  (let [ffn-size (* T (max 1 dff))
        swa-width (if (pos? W) dswa 1)]
    (with-open [dlogits-buf (gpu/buffer :float (* T V))
                d-o-buf (gpu/buffer :float (* T dv))
                d-o-gated-buf (gpu/buffer :float (* T dv))
                d-o-pre-buf (gpu/buffer :float (* T dv))
                d-zg-buf (gpu/buffer :float (* T dv))
                dq-buf (gpu/buffer :float (* T dk))
                dk-buf (gpu/buffer :float (* T dk))
                dv-buf (gpu/buffer :float (* T dv))
                dz-buf (gpu/buffer :float (* T dk))
                dr-buf (gpu/buffer :float (* T dv))
                d-e-buf (gpu/buffer :float (float-array (* T di)))
                rinv-buf (gpu/buffer :float T)
                dS0-buf (gpu/buffer :float (float-array (* dk dv)))
                dS1-buf (gpu/buffer :float (float-array (* dk dv)))
                dS-buf (gpu/buffer :float (* dk dv))
                d-ffn-h-buf (gpu/buffer :float ffn-size)
                d-ffn-up-buf (gpu/buffer :float ffn-size)
                d-ffn-gate-buf (gpu/buffer :float ffn-size)
                d-swa-buf (gpu/buffer :float (* T dv))
                d-q-swa-buf (gpu/buffer :float (* T swa-width))
                d-k-swa-buf (gpu/buffer :float (* T swa-width))
                d-v-swa-buf (gpu/buffer :float (* T dv))
                d-swa-scores-buf (gpu/buffer :float (* T (if (pos? W) (+ W 4) 1)))]
      (call-with-forward-scratch
        T dv dff W
        (fn [forward-scratch]
          (f (merge forward-scratch
                    {:dlogits dlogits-buf
                     :d-o d-o-buf
                     :d-o-gated d-o-gated-buf
                     :d-o-pre d-o-pre-buf
                     :d-zg d-zg-buf
                     :dq dq-buf
                     :dk dk-buf
                     :dv dv-buf
                     :dz dz-buf
                     :dr dr-buf
                     :d-e d-e-buf
                     :rinv rinv-buf
                     :dS0 dS0-buf
                     :dS1 dS1-buf
                     :dS dS-buf
                     :d-ffn-h d-ffn-h-buf
                     :d-ffn-up d-ffn-up-buf
                     :d-ffn-gate d-ffn-gate-buf
                     :d-swa d-swa-buf
                     :d-q-swa d-q-swa-buf
                     :d-k-swa d-k-swa-buf
                     :d-v-swa d-v-swa-buf
                     :d-swa-scores d-swa-scores-buf})))))))

(defn- run-backward!
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa ^long T
   ^long bnorm ^long qkmode ^double inv-n
   token-buf target-buf pbuf bbuf gbuf poffs boffs scratch]
  (let [pview (fn [k shape] (view pbuf (long (get poffs k)) shape))
        bview (fn [k shape] (view bbuf (long (get boffs k)) shape))
        gview (fn [k shape] (view gbuf (long (get poffs k)) shape))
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
        dS1 (gpu/reshape (:dS1 scratch) dk dv)
        dS (gpu/reshape (:dS scratch) dk dv)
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
    (when (pos? T)
      (gpu/batch
        (kernels/softmax-backward! probs target-buf dlogits inv-n)
        (backprop/matmul-grad-a! dlogits (gpu/trans Wo) d-o)
        (backprop/matmul-grad-b! o dlogits (gpu/trans gWo))
        (kernels/bias-grad! dlogits gBo)
        (run-ffn-forward! dff Wup bup Wgate bgate Wdown bdown
                          o-gated ffn-up ffn-gate ffn-h ffn-o)
        (when (pos? W)
          (kernels/swa-forward! q-swa k-swa v-swa b-lag sink-k sink-v
                                swa-scores swa-raw W ns)
          (when branch-norm?
            (kernels/rmsnorm! swa-raw norm-swa-g swa-rms swa-norm))
          (kernels/swa-backward-scores! q-swa k-swa b-lag sink-k swa-scores W ns))
        (when branch-norm?
          (dotimes [t T]
            (kernels/linear-readout! (gpu/row q t) (gpu/row S t)
                                     (gpu/row lin-raw t)))
          (kernels/rmsnorm! lin-raw norm-gla-g branch-rms d-o-pre))
        (kernels/rms-reciprocal! rms rinv))
      (backprop/rmsnorm-backward! (if (pos? dff) ffn-o o-gated)
                                  rms-gain d-o rinv d-o-gated gRms)
      (when (pos? dff)
        (gpu/batch
          (kernels/bias-grad! d-o-gated gBdown)
          (backprop/matmul-grad-b! ffn-h d-o-gated (gpu/trans gWdown))
          (backprop/matmul-grad-a! d-o-gated (gpu/trans Wdown) d-ffn-h)
          (kernels/swiglu-backward! ffn-up ffn-gate d-ffn-h d-ffn-up d-ffn-gate)
          (backprop/matmul-grad-b! o-gated d-ffn-up (gpu/trans gWup))
          (backprop/matmul-grad-b! o-gated d-ffn-gate (gpu/trans gWgate))
          (kernels/bias-grad! d-ffn-up gBup)
          (kernels/bias-grad! d-ffn-gate gBgate)
          (matrix/mm! 1.0 d-ffn-up Wup 1.0 d-o-gated)
          (matrix/mm! 1.0 d-ffn-gate Wgate 1.0 d-o-gated)))
      (kernels/silu-backward! o-pre sil zg d-o-gated d-o-pre d-zg)
      (when branch-norm?
        (gpu/batch
          (kernels/rms-reciprocal! branch-rms rinv))
        (backprop/rmsnorm-backward! lin-raw norm-gla-g d-o-pre rinv
                                    d-o-gated gNormGla))
      (when (pos? W)
        (if branch-norm?
          (do
            (gpu/batch
              (kernels/rms-reciprocal! swa-rms rinv))
            (backprop/rmsnorm-backward! swa-raw norm-swa-g d-o-pre rinv
                                        d-swa gNormSwa))
          (kernels/copy! d-o-pre d-swa))
        (gpu/batch
          (kernels/swa-softmax-backward! swa-scores v-swa sink-v d-swa
                                         d-swa-scores W ns))
        (gpu/batch
          (kernels/swa-query-backward! k-swa sink-k d-swa-scores dq-swa W ns)
          (kernels/swa-key-backward! q-swa d-swa-scores dk-swa W)
          (kernels/swa-value-backward! swa-scores d-swa dv-swa W)
          (kernels/swa-lag-grad! d-swa-scores gBLag)
          (when (pos? ns)
            (kernels/swa-sink-key-grad! q-swa d-swa-scores gSinkK W ns)
            (kernels/swa-sink-value-grad! swa-scores d-swa gSinkV W ns)))
        (gpu/batch
          (backprop/matmul-grad-b! e dq-swa (gpu/trans gWqa))
          (backprop/matmul-grad-b! e dk-swa (gpu/trans gWka))
          (backprop/matmul-grad-b! e dv-swa (gpu/trans gWva))
          (matrix/mm! 1.0 dq-swa Wqa 1.0 d-e)
          (matrix/mm! 1.0 dk-swa Wka 1.0 d-e)
          (matrix/mm! 1.0 dv-swa Wva 1.0 d-e)))
      (let [d-lin (if branch-norm? d-o-gated d-o-pre)]
        (loop [t (dec T) carry dS0 next-carry dS1]
          (when (>= t 0)
            (gpu/batch
              (kernels/state-readout-backward!
               (gpu/row q t) (gpu/row S t) (gpu/row d-lin t)
               carry dS (gpu/row dq t))
              (kernels/key-forget-backward!
               (gpu/row k t) (gpu/row v t) (gpu/row g t) (gpu/row rgate t)
               (gpu/row S (max 0 (dec t))) dS (gpu/row d-k t) (gpu/row d-z t)
               next-carry t)
              (kernels/value-read-gate-backward!
               (gpu/row k t) (gpu/row g t) (gpu/row rgate t)
               (gpu/row S (max 0 (dec t))) dS (gpu/row d-v t) (gpu/row d-r t) t))
            (recur (dec t) next-carry carry))))
      (gpu/batch
        (kernels/qk-backward! q k dq d-k qkmode)
        (backprop/matmul-grad-b! e dq (gpu/trans gWq))
        (backprop/matmul-grad-b! e d-k (gpu/trans gWk))
        (backprop/matmul-grad-b! e d-v (gpu/trans gWv))
        (backprop/matmul-grad-b! e d-z (gpu/trans gWg))
        (backprop/matmul-grad-b! e d-zg (gpu/trans gWz))
        (backprop/matmul-grad-b! e d-r (gpu/trans gWr))
        (matrix/mm! 1.0 dq Wq 1.0 d-e)
        (matrix/mm! 1.0 d-k Wk 1.0 d-e)
        (matrix/mm! 1.0 d-v Wv 1.0 d-e)
        (matrix/mm! 1.0 d-z Wg 1.0 d-e)
        (matrix/mm! 1.0 d-zg Wz 1.0 d-e)
        (matrix/mm! 1.0 d-r Wr 1.0 d-e)
        (kernels/bias-grad! d-z gBg)
        (kernels/bias-grad! d-zg gBz)
        (kernels/bias-grad! d-r gBr))
      (gpu/batch
        (kernels/causal-conv-backward! d-e token-buf E conv-k gConvK)
        (kernels/bias-grad! d-e gConvB)
        (kernels/embedding-backward! d-e token-buf conv-k gE)))))

(defn backward-into!
  "Backpropagate independent-gate GLA through the CPU-materialized forward
  buffer, accumulating the packed float32 GPU gradient into the double array G."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode ^long T ^double inv-n
   ^longs toks ^longs tgts ^doubles P ^doubles B ^doubles rms-g ^doubles G]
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
                         token-buf target-buf pbuf bbuf gbuf poffs boffs scratch)
          (let [float-G (gpu/read gbuf)]
            (dotimes [i ptotal]
              (aset G i (+ (aget G i) (double (aget float-G i)))))
            G))))))

(defn- packed-opt [opt state poffs ^long ptotal]
  (layout/pack-params
    poffs ptotal
    (into {} (map (fn [k] [k (get-in opt [k state])]) (keys poffs)))))

(defn- copy-floats! [^floats source ^long offset ^doubles target]
  (dotimes [i (alength target)]
    (aset target i (double (aget source (+ offset i))))))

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
        M (packed-opt opt :m poffs ptotal)
        V-state (packed-opt opt :v poffs ptotal)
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
        decay? (requiring-resolve 'holon.memory.gla/adam-decay?)]
    (dotimes [i T]
      (aset targets i (if (< (inc i) T) (aget toks (inc i)) -1)))
    (with-open [pbuf (gpu/buffer :float (float-array P))
                mbuf (gpu/buffer :float (float-array M))
                vbuf (gpu/buffer :float (float-array V-state))
                token-buf (gpu/buffer :long toks)
                target-buf (gpu/buffer :long targets)
                bbuf (gpu/buffer :float btotal)
                gbuf (gpu/buffer :float (float-array ptotal))
                loss-buf (gpu/buffer :float T)
                stats-buf (gpu/buffer :long T 2)]
      (call-with-backward-scratch
        V di dk dv T dff W dswa
        (fn [scratch]
          (run-forward! V di dk dv K dff W dswa T bnorm qkmode
                        token-buf target-buf pbuf bbuf
                        loss-buf stats-buf poffs boffs scratch)
          (run-backward! V di dk dv K dff W dswa T bnorm qkmode inv-n
                         token-buf target-buf pbuf bbuf gbuf poffs boffs scratch)
          (gpu/batch
            (doseq [k (keys poffs)]
              (let [^doubles p (get params k)
                    n (alength p)
                    offset (long (get poffs k))]
                (kernels/adam! (view pbuf offset [n]) (view gbuf offset [n])
                               (view mbuf offset [n]) (view vbuf offset [n])
                               lr b1 b2 b1t b2t eps wd (decay? k)))))
          (let [new-P (gpu/read pbuf)
                new-M (gpu/read mbuf)
                new-V (gpu/read vbuf)
                {:keys [loss stats]} (read-metrics T loss-buf stats-buf)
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
