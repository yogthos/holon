(ns holon.memory.gla.gpu
  (:require [holon.memory.gla.gpu.kernels :as kernels]
            [holon.memory.gla.layout :as layout]
            [jolt.gpu :as gpu]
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
