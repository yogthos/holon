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

(defn forward-flat-buffer
  "Run base independent-gate GLA forward in float32 GPU buffers and materialize
  the ordinary flat double-array result at the public boundary."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long W ^long dswa
   ^long bnorm ^long qkmode ^longs toks ^doubles P poffs ^long ptotal]
  (let [T (alength toks)
        [boffs btotal] (layout/buf-layout V di dk dv T W dswa)
        targets (long-array T)]
    (dotimes [t T]
      (aset targets t (if (< (inc t) T) (aget toks (inc t)) -1)))
    (with-open [pbuf (gpu/buffer :float (float-array P))
                token-buf (gpu/buffer :long toks)
                target-buf (gpu/buffer :long targets)
                bbuf (gpu/buffer :float btotal)
                loss-buf (gpu/buffer :float T)
                stats-buf (gpu/buffer :long T 2)]
      (let [pview (fn [k shape] (view pbuf (long (get poffs k)) shape))
            bview (fn [k shape] (view bbuf (long (get boffs k)) shape))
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
            probs (bview :probs [T V])]
        (when (pos? T)
          (gpu/batch
            (kernels/embed! token-buf E emb)
            (kernels/causal-conv! token-buf E conv-k conv-b e)
            (matrix/mm! e (gpu/trans Wq) q)
            (matrix/mm! e (gpu/trans Wk) k)
            (matrix/mm! e (gpu/trans Wv) v)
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
                                       (gpu/row o-pre t)))
            (kernels/gate! o-pre sil o-gated)
            (kernels/rmsnorm! o-gated rms-g rms o)
            (matrix/mm! o (gpu/trans Wo) logits)
            (kernels/add-bias! logits bo)
            (kernels/softmax-loss! logits probs target-buf loss-buf stats-buf)))
        (let [float-losses (gpu/read loss-buf)
              stat-values (gpu/read stats-buf)
              float-B (gpu/read bbuf)
              loss (reduce + 0.0 (map double float-losses))
              correct (loop [t 0 acc 0]
                        (if (< t T)
                          (recur (inc t) (+ acc (aget stat-values (* 2 t))))
                          acc))
              n (loop [t 0 acc 0]
                  (if (< t T)
                    (recur (inc t) (+ acc (aget stat-values (inc (* 2 t)))))
                    acc))]
          {:B (double-array-from-floats float-B)
           :toks toks
           :targets targets
           :loss loss
           :stats (long-array [correct n])
           :n-pred (max 0 (dec T))
           :T T
           :boffs boffs
           :poffs poffs
           :ptotal ptotal})))))

(defn backward-into!
  "Backpropagate base independent-gate GLA through the CPU-materialized forward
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
                gbuf (gpu/buffer :float (float-array ptotal))
                dlogits-buf (gpu/buffer :float (* T V))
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
                dS-buf (gpu/buffer :float (* dk dv))]
      (let [pview (fn [k shape] (view pbuf (long (get poffs k)) shape))
            bview (fn [k shape] (view bbuf (long (get boffs k)) shape))
            gview (fn [k shape] (view gbuf (long (get poffs k)) shape))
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
            dlogits (gpu/reshape dlogits-buf T V)
            d-o (gpu/reshape d-o-buf T dv)
            d-o-gated (gpu/reshape d-o-gated-buf T dv)
            d-o-pre (gpu/reshape d-o-pre-buf T dv)
            d-zg (gpu/reshape d-zg-buf T dv)
            dq (gpu/reshape dq-buf T dk)
            d-k (gpu/reshape dk-buf T dk)
            d-v (gpu/reshape dv-buf T dv)
            d-z (gpu/reshape dz-buf T dk)
            d-r (gpu/reshape dr-buf T dv)
            d-e (gpu/reshape d-e-buf T di)
            rinv (gpu/reshape rinv-buf T)
            dS0 (gpu/reshape dS0-buf dk dv)
            dS1 (gpu/reshape dS1-buf dk dv)
            dS (gpu/reshape dS-buf dk dv)]
        (when (pos? T)
          (gpu/batch
            (kernels/softmax-backward! probs target-buf dlogits inv-n)
            (backprop/matmul-grad-a! dlogits (gpu/trans Wo) d-o)
            (backprop/matmul-grad-b! o dlogits (gpu/trans gWo))
            (kernels/bias-grad! dlogits gBo)
            (kernels/rms-reciprocal! rms rinv))
          (backprop/rmsnorm-backward! o-gated rms-gain d-o rinv d-o-gated gRms)
          (kernels/silu-backward! o-pre sil zg d-o-gated d-o-pre d-zg)
          (loop [t (dec T) carry dS0 next-carry dS1]
            (when (>= t 0)
              (gpu/batch
                (kernels/state-readout-backward!
                 (gpu/row q t) (gpu/row S t) (gpu/row d-o-pre t)
                 carry dS (gpu/row dq t))
                (kernels/key-forget-backward!
                 (gpu/row k t) (gpu/row v t) (gpu/row g t) (gpu/row rgate t)
                 (gpu/row S (max 0 (dec t))) dS (gpu/row d-k t) (gpu/row d-z t)
                 next-carry t)
                (kernels/value-read-gate-backward!
                 (gpu/row k t) (gpu/row g t) (gpu/row rgate t)
                 (gpu/row S (max 0 (dec t))) dS (gpu/row d-v t) (gpu/row d-r t) t))
              (recur (dec t) next-carry carry)))
          (gpu/batch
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
            (kernels/embedding-backward! d-e token-buf conv-k gE))))
      (let [float-G (gpu/read gbuf)]
        (dotimes [i ptotal]
          (aset G i (+ (aget G i) (double (aget float-G i)))))
        G))))
