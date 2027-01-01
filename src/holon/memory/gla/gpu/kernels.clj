(ns holon.memory.gla.gpu.kernels
  (:require [jolt.gpu :as gpu]))

(defn causal-conv! [toks E conv-k conv-b emb e]
  (gpu/kernel [^longs toks ^floats [E V di] ^floats [conv-k di K]
               ^floats [conv-b di] ^floats [emb T di] ^floats [e T di]] [t T i di]
    (aset emb t i (aget E (aget toks t) i))
    (aset e t i
          (loop [l 0 acc (aget conv-b i)]
            (if (< l K)
              (let [t2 (- t l)]
                (recur (inc l)
                       (if (>= t2 0)
                         (+ acc (* (aget conv-k i l)
                                   (aget E (aget toks t2) i)))
                         acc)))
              acc)))))

(defn linear-readout! [q S o-pre]
  (gpu/kernel [^floats [q dk] ^floats [S dk dv]
               ^floats [o-pre dv]] [l dv]
    (aset o-pre l
          (loop [j 0 acc 0.0]
            (if (< j dk)
              (recur (inc j) (+ acc (* (aget q j) (aget S j l))))
              acc)))))

(defn recurrent-forward! [k v g rgate S]
  (gpu/kernel [^floats [k T dk] ^floats [v T dv]
               ^floats [g T dk] ^floats [rgate T dv]
               ^floats [S T dk dv]] [j dk l dv]
    (loop [t 0]
      (when (< t T)
        (aset S t j l
              (+ (* (* (aget g t j) (aget rgate t l))
                    (if (> t 0) (aget S (dec t) j l) 0.0))
                 (* (aget k t j) (aget v t l))))
        (recur (inc t))))))

(defn recurrent-readout! [q S o-pre]
  (gpu/kernel [^floats [q T dk] ^floats [S T dk dv]
               ^floats [o-pre T dv]] [t T l dv]
    (aset o-pre t l
          (loop [j 0 acc 0.0]
            (if (< j dk)
              (recur (inc j) (+ acc (* (aget q t j) (aget S t j l))))
              acc)))))

(defn projection-forward! [e Wq Wk Wv Wg Wz Wr bg bz br q k v z g zg sil rgate qkmode]
  (gpu/kernel [^floats [e T di] ^floats [Wq dk di] ^floats [Wk dk di]
               ^floats [Wv dv di] ^floats [Wg dk di] ^floats [Wz dv di]
               ^floats [Wr dv di] ^floats [bg dk] ^floats [bz dv] ^floats [br dv]
               ^floats [q T dk] ^floats [k T dk] ^floats [v T dv]
               ^floats [z T dk] ^floats [g T dk] ^floats [zg T dv]
               ^floats [sil T dv] ^floats [rgate T dv] ^long qkmode] [t T]
    (loop [j 0]
      (when (< j dk)
        (let [aq (loop [i 0 acc 0.0]
                   (if (< i di)
                     (recur (inc i) (+ acc (* (aget e t i) (aget Wq j i))))
                     acc))
              ak (loop [i 0 acc 0.0]
                   (if (< i di)
                     (recur (inc i) (+ acc (* (aget e t i) (aget Wk j i))))
                     acc))
              az (+ (aget bg j)
                    (loop [i 0 acc 0.0]
                      (if (< i di)
                        (recur (inc i) (+ acc (* (aget e t i) (aget Wg j i))))
                        acc)))
              qv (cond (= qkmode 1) (Math/max 0.0 aq)
                       (= qkmode 2) (/ 1.0 (+ 1.0 (Math/exp (- aq))))
                       :else aq)
              kv (cond (= qkmode 1) (Math/max 0.0 ak)
                       (= qkmode 2) (/ 1.0 (+ 1.0 (Math/exp (- ak))))
                       :else ak)]
          (aset q t j qv)
          (aset k t j kv)
          (aset z t j az)
          (aset g t j (/ 1.0 (+ 1.0 (Math/exp (- az))))))
        (recur (inc j))))
    (loop [l 0]
      (when (< l dv)
        (let [av (loop [i 0 acc 0.0]
                   (if (< i di)
                     (recur (inc i) (+ acc (* (aget e t i) (aget Wv l i))))
                     acc))
              zl (+ (aget bz l)
                    (loop [i 0 acc 0.0]
                      (if (< i di)
                        (recur (inc i) (+ acc (* (aget e t i) (aget Wz l i))))
                        acc)))
              rl (+ (aget br l)
                    (loop [i 0 acc 0.0]
                      (if (< i di)
                        (recur (inc i) (+ acc (* (aget e t i) (aget Wr l i))))
                        acc)))
              sg (/ 1.0 (+ 1.0 (Math/exp (- zl))))]
          (aset v t l av)
          (aset zg t l zl)
          (aset sil t l (* zl sg))
          (aset rgate t l (/ 1.0 (+ 1.0 (Math/exp (- rl))))))
        (recur (inc l))))))

(defn swa-projection-forward! [e Wqa Wka Wva q-swa k-swa v-swa]
  (gpu/kernel [^floats [e T di] ^floats [Wqa dswa di] ^floats [Wka dswa di]
               ^floats [Wva dv di] ^floats [q-swa T dswa] ^floats [k-swa T dswa]
               ^floats [v-swa T dv]] [t T]
    (loop [j 0]
      (when (< j dswa)
        (aset q-swa t j
              (loop [i 0 acc 0.0]
                (if (< i di)
                  (recur (inc i) (+ acc (* (aget e t i) (aget Wqa j i))))
                  acc)))
        (aset k-swa t j
              (loop [i 0 acc 0.0]
                (if (< i di)
                  (recur (inc i) (+ acc (* (aget e t i) (aget Wka j i))))
                  acc)))
        (recur (inc j))))
    (loop [l 0]
      (when (< l dv)
        (aset v-swa t l
              (loop [i 0 acc 0.0]
                (if (< i di)
                  (recur (inc i) (+ acc (* (aget e t i) (aget Wva l i))))
                  acc)))
        (recur (inc l))))))

(defn swiglu! [up bup gate bgate h]
  (gpu/kernel [^floats [up T dff] ^floats [bup dff]
               ^floats [gate T dff] ^floats [bgate dff]
               ^floats [h T dff]] [t T i dff]
    (let [u (+ (aget up t i) (aget bup i))
          g (+ (aget gate t i) (aget bgate i))
          sg (/ 1.0 (+ 1.0 (Math/exp (- g))))]
      (aset up t i u)
      (aset gate t i g)
      (aset h t i (* u g sg)))))

(defn ffn-residual-bias! [ffn-o bdown o-gated]
  (gpu/kernel [^floats [ffn-o T dv] ^floats [bdown dv]
               ^floats [o-gated T dv]] [t T i dv]
    (aset ffn-o t i (+ (aget ffn-o t i) (aget bdown i) (aget o-gated t i)))))

(defn residual-add! [x residual]
  (gpu/kernel [^floats [x T dv] ^floats [residual T dv]] [t T i dv]
    (aset x t i (+ (aget x t i) (aget residual t i)))))

(defn residual-gate! [o-pre residual sil o-gated]
  (gpu/kernel [^floats [o-pre T dv] ^floats [residual T dv]
               ^floats [sil T dv] ^floats [o-gated T dv]] [t T l dv]
    (let [x (+ (aget o-pre t l) (aget residual t l))]
      (aset o-pre t l x)
      (aset o-gated t l (* x (aget sil t l))))))

(defn gate! [o-pre sil o-gated]
  (gpu/kernel [^floats [o-pre T dv] ^floats [sil T dv]
               ^floats [o-gated T dv]] [t T l dv]
    (aset o-gated t l (* (aget o-pre t l) (aget sil t l)))))

(defn rmsnorm! [x rms-g rms o]
  (let [dv (second (gpu/shape x))
        inv-dv (/ 1.0 (double dv))]
    (gpu/kernel [^floats [x T dv] ^floats [rms-g dv]
                 ^floats [rms T] ^floats [o T dv]
                 ^float inv-dv] [t T]
      (let [sq (loop [l 0 acc 0.0]
                 (if (< l dv)
                   (let [v (aget x t l)]
                     (recur (inc l) (+ acc (* v v))))
                   acc))
            r (Math/sqrt (+ 1.0e-5 (* sq inv-dv)))]
        (aset rms t r)
        (loop [l 0]
          (when (< l dv)
            (aset o t l (* (aget rms-g l) (/ (aget x t l) r)))
            (recur (inc l))))))))

(defn rmsnorm-inv! [x rms-g rms o rinv]
  (let [dv (second (gpu/shape x))
        inv-dv (/ 1.0 (double dv))]
    (gpu/kernel [^floats [x T dv] ^floats [rms-g dv]
                 ^floats [rms T] ^floats [o T dv] ^floats [rinv T]
                 ^float inv-dv] [t T]
      (let [sq (loop [l 0 acc 0.0]
                 (if (< l dv)
                   (let [v (aget x t l)]
                     (recur (inc l) (+ acc (* v v))))
                   acc))
            r (Math/sqrt (+ 1.0e-5 (* sq inv-dv)))]
        (aset rms t r)
        (aset rinv t (/ 1.0 r))
        (loop [l 0]
          (when (< l dv)
            (aset o t l (* (aget rms-g l) (/ (aget x t l) r)))
            (recur (inc l))))))))

(defn softmax-loss! [logits bo probs targets losses stats]
  (gpu/kernel [^floats [logits T V] ^floats [bo V] ^floats [probs T V]
               ^longs [targets T] ^floats [losses T]
               ^longs [stats T 2]] [t T]
    (loop [c 0]
      (when (< c V)
        (aset logits t c (+ (aget logits t c) (aget bo c)))
        (recur (inc c))))
    (let [mx (loop [i 0 m (aget logits t 0)]
               (if (< i V)
                 (recur (inc i) (Math/max m (aget logits t i)))
                 m))
          total (loop [i 0 s 0.0]
                  (if (< i V)
                    (let [e (Math/exp (- (aget logits t i) mx))]
                      (aset probs t i e)
                      (recur (inc i) (+ s e)))
                    s))
          best (loop [i 0 bi 0 bv -1.0]
                 (if (< i V)
                   (let [p (/ (aget probs t i) total)]
                     (aset probs t i p)
                     (if (> p bv)
                       (recur (inc i) i p)
                       (recur (inc i) bi bv)))
                   bi))
          target (aget targets t)]
      (if (>= target 0)
        (let [p (aget probs t target)
              clamped (Math/max p 1.0e-30)]
          (aset losses t (- 0.0 (Math/log clamped)))
          (aset stats t 0 (if (= best target) 1 0))
          (aset stats t 1 1))
        (do
          (aset losses t 0.0)
          (aset stats t 0 0)
          (aset stats t 1 0))))))

(defn softmax-backward! [probs targets dlogits inv-n]
  (gpu/kernel [^floats [probs T V] ^longs [targets T]
               ^floats [dlogits T V] ^double inv-n] [t T c V]
    (let [target (aget targets t)]
      (aset dlogits t c
            (if (>= target 0)
              (* inv-n (if (= c target)
                         (- (aget probs t c) 1.0)
                         (aget probs t c)))
              0.0)))))

(defn rms-reciprocal! [rms rinv]
  (gpu/kernel [^floats [rms T] ^floats [rinv T]] [t T]
    (aset rinv t (/ 1.0 (aget rms t)))))

(defn silu-backward! [o-pre sil zg d-o-gated d-o-pre d-zg]
  (gpu/kernel [^floats [o-pre T dv] ^floats [sil T dv] ^floats [zg T dv]
               ^floats [d-o-gated T dv] ^floats [d-o-pre T dv]
               ^floats [d-zg T dv]] [t T l dv]
    (let [dy (aget d-o-gated t l)
          z (aget zg t l)
          sg (/ 1.0 (+ 1.0 (Math/exp (- z))))]
      (aset d-o-pre t l (* dy (aget sil t l)))
      (aset d-zg t l (* dy (aget o-pre t l) sg
                        (+ 1.0 (* z (- 1.0 sg))))))))

(defn silu-swa-backward! [o-pre sil zg d-o-gated d-o-pre d-zg d-swa]
  (gpu/kernel [^floats [o-pre T dv] ^floats [sil T dv] ^floats [zg T dv]
               ^floats [d-o-gated T dv] ^floats [d-o-pre T dv]
               ^floats [d-zg T dv] ^floats [d-swa T dv]] [t T l dv]
    (let [dy (aget d-o-gated t l)
          z (aget zg t l)
          sg (/ 1.0 (+ 1.0 (Math/exp (- z))))
          dp (* dy (aget sil t l))]
      (aset d-o-pre t l dp)
      (aset d-swa t l dp)
      (aset d-zg t l (* dy (aget o-pre t l) sg
                        (+ 1.0 (* z (- 1.0 sg))))))))

(defn swiglu-backward! [up gate dh dup dg]
  (gpu/kernel [^floats [up T dff] ^floats [gate T dff] ^floats [dh T dff]
               ^floats [dup T dff] ^floats [dg T dff]] [t T i dff]
    (let [u (aget up t i) g (aget gate t i) dy (aget dh t i)
          sg (/ 1.0 (+ 1.0 (Math/exp (- g))))]
      (aset dup t i (* dy g sg))
      (aset dg t i (* dy u sg (+ 1.0 (* g (- 1.0 sg))))))))

(defn recurrent-backward-partials!
  [q S d-o-pre carry dq-partials dk-partials dz-partials dv-partials dr-partials
   k v g rgate]
  (gpu/kernel [^floats [q T dk] ^floats [S T dk dv] ^floats [d-o-pre T dv]
               ^floats [carry dk dv]
               ^floats [dq-partials T dk dv] ^floats [dk-partials T dk dv]
               ^floats [dz-partials T dk dv] ^floats [dv-partials T dk dv]
               ^floats [dr-partials T dk dv]
               ^floats [k T dk] ^floats [v T dv] ^floats [g T dk]
               ^floats [rgate T dv]] [j dk l dv]
    (loop [t (dec T)]
      (when (>= t 0)
        (let [ds (+ (if (= t (dec T)) 0.0 (aget carry j l))
                    (* (aget q t j) (aget d-o-pre t l)))
              sp (if (> t 0) (aget S (dec t) j l) 0.0)]
          (aset dq-partials t j l (* (aget d-o-pre t l) (aget S t j l)))
          (aset dk-partials t j l (* ds (aget v t l)))
          (aset dz-partials t j l (* ds (aget rgate t l) sp))
          (aset dv-partials t j l (* ds (aget k t j)))
          (aset dr-partials t j l (* ds (aget g t j) sp))
          (aset carry j l (* (aget g t j) (aget rgate t l) ds)))
        (recur (dec t))))))

(defn recurrent-backward-reduce!
  [dq-partials dk-partials dz-partials dv-partials dr-partials
   q k g rgate qkmode dq d-k d-z d-v d-r]
  (gpu/kernel [^floats [dq-partials T dk dv] ^floats [dk-partials T dk dv]
               ^floats [dz-partials T dk dv] ^floats [dv-partials T dk dv]
               ^floats [dr-partials T dk dv] ^floats [q T dk] ^floats [k T dk]
               ^floats [g T dk] ^floats [rgate T dv] ^long qkmode
               ^floats [dq T dk] ^floats [d-k T dk] ^floats [d-z T dk]
               ^floats [d-v T dv] ^floats [d-r T dv]] [t T]
    (loop [j 0]
      (when (< j dk)
        (let [[aq ak az]
              (loop [l 0 aq 0.0 ak 0.0 az 0.0]
                (if (< l dv)
                  (recur (inc l)
                         (+ aq (aget dq-partials t j l))
                         (+ ak (aget dk-partials t j l))
                         (+ az (aget dz-partials t j l)))
                  [aq ak az]))]
          (let [qv (aget q t j)
                kv (aget k t j)]
            (aset dq t j
                  (* aq (cond (= qkmode 1) (if (> qv 0.0) 1.0 0.0)
                              (= qkmode 2) (* qv (- 1.0 qv))
                              :else 1.0)))
            (aset d-k t j
                  (* ak (cond (= qkmode 1) (if (> kv 0.0) 1.0 0.0)
                              (= qkmode 2) (* kv (- 1.0 kv))
                              :else 1.0))))
          (aset d-z t j (* (aget g t j) (- 1.0 (aget g t j)) az)))
        (recur (inc j))))
    (loop [l 0]
      (when (< l dv)
        (let [[av ar]
              (loop [j 0 av 0.0 ar 0.0]
                (if (< j dk)
                  (recur (inc j)
                         (+ av (aget dv-partials t j l))
                         (+ ar (aget dr-partials t j l)))
                  [av ar]))]
          (aset d-v t l av)
          (aset d-r t l (* (aget rgate t l) (- 1.0 (aget rgate t l)) ar)))
        (recur (inc l))))))

(defn projection-input-backward! [Wq Wk Wv Wg Wz Wr dq d-k d-v d-z d-zg d-r d-e accumulate?]
  (gpu/kernel [^floats [Wq dk di] ^floats [Wk dk di] ^floats [Wv dv di]
               ^floats [Wg dk di] ^floats [Wz dv di] ^floats [Wr dv di]
               ^floats [dq T dk] ^floats [d-k T dk] ^floats [d-v T dv]
               ^floats [d-z T dk] ^floats [d-zg T dv] ^floats [d-r T dv]
               ^floats [d-e T di] ^long accumulate?] [t T i di]
    (let [ak (loop [j 0 acc 0.0]
               (if (< j dk)
                 (recur (inc j)
                        (+ acc (* (aget dq t j) (aget Wq j i))
                           (* (aget d-k t j) (aget Wk j i))
                           (* (aget d-z t j) (aget Wg j i))))
                 acc))
          av (loop [l 0 acc 0.0]
               (if (< l dv)
                 (recur (inc l)
                        (+ acc (* (aget d-v t l) (aget Wv l i))
                           (* (aget d-zg t l) (aget Wz l i))
                           (* (aget d-r t l) (aget Wr l i))))
                 acc))]
      (aset d-e t i (if (= 1 accumulate?)
                      (+ (aget d-e t i) ak av)
                      (+ ak av))))))

(defn projection-weight-backward! [e dq d-k d-v d-z d-zg d-r gWq gWk gWv gWg gWz gWr]
  (let [n (max (second (gpu/shape dq)) (second (gpu/shape d-v)))]
    (gpu/kernel [^floats [e T di] ^floats [dq T dk] ^floats [d-k T dk]
                 ^floats [d-v T dv] ^floats [d-z T dk] ^floats [d-zg T dv]
                 ^floats [d-r T dv] ^floats [gWq dk di] ^floats [gWk dk di]
                 ^floats [gWv dv di] ^floats [gWg dk di] ^floats [gWz dv di]
                 ^floats [gWr dv di] ^long n] [j n i di]
      (when (< j dk)
        (aset gWq j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget dq t j))))
                  acc)))
        (aset gWk j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-k t j))))
                  acc)))
        (aset gWg j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-z t j))))
                  acc))))
      (when (< j dv)
        (aset gWv j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-v t j))))
                  acc)))
        (aset gWz j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-zg t j))))
                  acc)))
        (aset gWr j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-r t j))))
                  acc)))))))

(defn swa-input-backward! [Wqa Wka Wva dq-swa dk-swa dv-swa d-e]
  (gpu/kernel [^floats [Wqa dswa di] ^floats [Wka dswa di] ^floats [Wva dv di]
               ^floats [dq-swa T dswa] ^floats [dk-swa T dswa]
               ^floats [dv-swa T dv] ^floats [d-e T di]] [t T i di]
    (let [ak (loop [j 0 acc 0.0]
               (if (< j dswa)
                 (recur (inc j)
                        (+ acc (* (aget dq-swa t j) (aget Wqa j i))
                           (* (aget dk-swa t j) (aget Wka j i))))
                 acc))
          av (loop [l 0 acc 0.0]
               (if (< l dv)
                 (recur (inc l) (+ acc (* (aget dv-swa t l) (aget Wva l i))))
                 acc))]
      (aset d-e t i (+ ak av)))))

(defn swa-weight-backward! [e dq-swa dk-swa dv-swa gWqa gWka gWva]
  (let [n (max (second (gpu/shape dq-swa)) (second (gpu/shape dv-swa)))]
    (gpu/kernel [^floats [e T di] ^floats [dq-swa T dswa] ^floats [dk-swa T dswa]
                 ^floats [dv-swa T dv] ^floats [gWqa dswa di] ^floats [gWka dswa di]
                 ^floats [gWva dv di] ^long n] [j n i di]
      (when (< j dswa)
        (aset gWqa j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget dq-swa t j))))
                  acc)))
        (aset gWka j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget dk-swa t j))))
                  acc))))
      (when (< j dv)
        (aset gWva j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget dv-swa t j))))
                  acc)))))))

(defn swa-base-weight-backward!
  [e dq d-k d-v d-z d-zg d-r dq-swa dk-swa dv-swa
   gWq gWk gWv gWg gWz gWr gWqa gWka gWva]
  (let [n (max (second (gpu/shape dq)) (second (gpu/shape d-v))
               (second (gpu/shape dq-swa)) (second (gpu/shape dv-swa)))]
    (gpu/kernel [^floats [e T di] ^floats [dq T dk] ^floats [d-k T dk]
                 ^floats [d-v T dv] ^floats [d-z T dk] ^floats [d-zg T dv]
                 ^floats [d-r T dv] ^floats [dq-swa T dswa] ^floats [dk-swa T dswa]
                 ^floats [dv-swa T dv] ^floats [gWq dk di] ^floats [gWk dk di]
                 ^floats [gWv dv di] ^floats [gWg dk di] ^floats [gWz dv di]
                 ^floats [gWr dv di] ^floats [gWqa dswa di] ^floats [gWka dswa di]
                 ^floats [gWva dv di] ^long n] [j n i di]
      (when (< j dk)
        (aset gWq j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget dq t j))))
                  acc)))
        (aset gWk j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-k t j))))
                  acc)))
        (aset gWg j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-z t j))))
                  acc))))
      (when (< j dv)
        (aset gWv j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-v t j))))
                  acc)))
        (aset gWz j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-zg t j))))
                  acc)))
        (aset gWr j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget d-r t j))))
                  acc)))
        (aset gWva j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget dv-swa t j))))
                  acc))))
      (when (< j dswa)
        (aset gWqa j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget dq-swa t j))))
                  acc)))
        (aset gWka j i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (* (aget e t i) (aget dk-swa t j))))
                  acc)))))))

(defn swa-base-input-backward!
  [Wq Wk Wv Wg Wz Wr Wqa Wka Wva
   dq d-k d-v d-z d-zg d-r dq-swa dk-swa dv-swa d-e]
  (gpu/kernel [^floats [Wq dk di] ^floats [Wk dk di] ^floats [Wv dv di]
               ^floats [Wg dk di] ^floats [Wz dv di] ^floats [Wr dv di]
               ^floats [Wqa dswa di] ^floats [Wka dswa di] ^floats [Wva dv di]
               ^floats [dq T dk] ^floats [d-k T dk] ^floats [d-v T dv]
               ^floats [d-z T dk] ^floats [d-zg T dv] ^floats [d-r T dv]
               ^floats [dq-swa T dswa] ^floats [dk-swa T dswa]
               ^floats [dv-swa T dv] ^floats [d-e T di]] [t T i di]
    (let [aswa (loop [j 0 acc 0.0]
                 (if (< j dswa)
                   (recur (inc j)
                          (+ acc (* (aget dq-swa t j) (aget Wqa j i))
                             (* (aget dk-swa t j) (aget Wka j i))))
                   acc))
          avswa (loop [l 0 acc 0.0]
                  (if (< l dv)
                    (recur (inc l) (+ acc (* (aget dv-swa t l) (aget Wva l i))))
                    acc))
          ak (loop [j 0 acc 0.0]
               (if (< j dk)
                 (recur (inc j)
                        (+ acc (* (aget dq t j) (aget Wq j i))
                           (* (aget d-k t j) (aget Wk j i))
                           (* (aget d-z t j) (aget Wg j i))))
                 acc))
          av (loop [l 0 acc 0.0]
               (if (< l dv)
                 (recur (inc l)
                        (+ acc (* (aget d-v t l) (aget Wv l i))
                           (* (aget d-zg t l) (aget Wz l i))
                           (* (aget d-r t l) (aget Wr l i))))
                 acc))]
      (aset d-e t i (+ aswa avswa ak av)))))

(defn projection-bias-backward! [d-z d-zg d-r gBg gBz gBr]
  (let [n (max (second (gpu/shape d-z)) (second (gpu/shape d-zg)))]
    (gpu/kernel [^floats [d-z T dk] ^floats [d-zg T dv] ^floats [d-r T dv]
                 ^floats [gBg dk] ^floats [gBz dv] ^floats [gBr dv]
                 ^long n] [j n]
      (when (< j dk)
        (aset gBg j
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (aget d-z t j)))
                  acc))))
      (when (< j dv)
        (aset gBz j
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (aget d-zg t j)))
                  acc)))
        (aset gBr j
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (aget d-r t j)))
                  acc)))))))

(defn ffn-bias-backward! [d-o-gated d-ffn-up d-ffn-gate gBdown gBup gBgate]
  (let [n (max (second (gpu/shape d-o-gated))
               (second (gpu/shape d-ffn-up)))]
    (gpu/kernel [^floats [d-o-gated T dv] ^floats [d-ffn-up T dff]
                 ^floats [d-ffn-gate T dff] ^floats [gBdown dv]
                 ^floats [gBup dff] ^floats [gBgate dff] ^long n] [i n]
      (when (< i dv)
        (aset gBdown i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (aget d-o-gated t i)))
                  acc))))
      (when (< i dff)
        (aset gBup i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (aget d-ffn-up t i)))
                  acc)))
        (aset gBgate i
              (loop [t (dec T) acc 0.0]
                (if (>= t 0)
                  (recur (dec t) (+ acc (aget d-ffn-gate t i)))
                  acc)))))))

(defn bias-grad! [dvalues grad]
  (gpu/kernel [^floats [dvalues T n] ^floats [grad n]] [i n]
    (aset grad i
          (loop [t (dec T) acc 0.0]
            (if (>= t 0)
              (recur (dec t) (+ acc (aget dvalues t i)))
              acc)))))

(defn causal-conv-backward! [d-e toks E conv-k grad-k]
  (gpu/kernel [^floats [d-e T di] ^longs [toks T] ^floats [E V di]
               ^floats [conv-k di K] ^floats [grad-k di K]] [i di l K]
    (aset grad-k i l
          (loop [t (dec T) acc 0.0]
            (if (>= t 0)
              (let [t2 (- t l)]
                (recur (dec t)
                       (if (>= t2 0)
                         (+ acc (* (aget d-e t i)
                                   (aget E (aget toks t2) i)))
                         acc)))
              acc)))))

(defn embedding-backward! [d-e toks conv-k grad-E]
  (gpu/kernel [^floats [d-e T di] ^longs [toks T] ^floats [conv-k di K]
               ^floats [grad-E V di]] [v V i di]
    (aset grad-E v i
          (loop [t (dec T) acc 0.0]
            (if (>= t 0)
              (recur (dec t)
                     (loop [l 0 acc acc]
                       (if (< l K)
                         (let [t2 (- t l)]
                           (recur (inc l)
                                  (if (and (>= t2 0) (= v (aget toks t2)))
                                    (+ acc (* (aget d-e t i) (aget conv-k i l)))
                                    acc)))
                         acc)))
              acc)))))

(defn adam-packed! [p grad m v decay lr beta1 beta2 b1t b2t eps wd]
  (gpu/kernel [^floats [p n] ^floats [grad n] ^floats [m n] ^floats [v n]
               ^longs [decay n]
               ^double lr ^double beta1 ^double beta2 ^double b1t ^double b2t
               ^double eps ^double wd] [i n]
    (let [g (aget grad i)
          mi (+ (* beta1 (aget m i)) (* (- 1.0 beta1) g))
          vi (+ (* beta2 (aget v i)) (* (- 1.0 beta2) g g))
          p1 (- (aget p i) (* lr (/ (/ mi b1t) (+ (Math/sqrt (/ vi b2t)) eps))))]
      (aset m i mi)
      (aset v i vi)
      (aset p i (if (and (= 1 (aget decay i)) (> wd 0.0))
                  (* p1 (- 1.0 (* lr wd)))
                  p1)))))


(defn swa-forward! [q k v b-lag sink-k sink-v scores out W ns]
  (let [inv (/ 1.0 (Math/sqrt (double (second (gpu/shape q)))))]
    (gpu/kernel [^floats [q T dswa] ^floats [k T dswa] ^floats [v T dv]
                 ^floats b-lag ^floats sink-k ^floats sink-v
                 ^floats [scores T S] ^floats [out T dv]
                 ^long W ^long ns ^double inv] [t T]
      (let [nwin (min W (inc t)) ntot (+ nwin ns)]
        (loop [lag 0]
          (when (< lag nwin)
            (let [s (- t lag)
                  dot (loop [j 0 acc 0.0]
                        (if (< j dswa)
                          (recur (inc j) (+ acc (* (aget q t j) (aget k s j))))
                          acc))]
              (aset scores t lag (+ (* inv dot) (aget b-lag lag))))
            (recur (inc lag))))
        (loop [s 0]
          (when (< s ns)
            (let [off (* s dswa)
                  dot (loop [j 0 acc 0.0]
                        (if (< j dswa)
                          (recur (inc j) (+ acc (* (aget q t j) (aget sink-k (+ off j)))))
                          acc))]
              (aset scores t (+ nwin s) (* inv dot)))
            (recur (inc s))))
        (let [mx (loop [i 0 m (aget scores t 0)]
                   (if (< i ntot)
                     (recur (inc i) (Math/max m (aget scores t i)))
                     m))
              total (loop [i 0 sum 0.0]
                      (if (< i ntot)
                        (let [e (Math/exp (- (aget scores t i) mx))]
                          (aset scores t i e)
                          (recur (inc i) (+ sum e)))
                        sum))]
          (loop [i 0]
            (when (< i ntot)
              (aset scores t i (/ (aget scores t i) total))
              (recur (inc i)))))
        (loop [l 0]
          (when (< l dv)
            (let [window (loop [lag 0 acc 0.0]
                           (if (< lag nwin)
                             (recur (inc lag)
                                    (+ acc (* (aget scores t lag) (aget v (- t lag) l))))
                             acc))
                  total (loop [s 0 acc window]
                          (if (< s ns)
                            (recur (inc s)
                                   (+ acc (* (aget scores t (+ nwin s))
                                             (aget sink-v (+ (* s dv) l)))))
                            acc))]
              (aset out t l total))
            (recur (inc l))))))))

(defn swa-backward-scores! [q k b-lag sink-k scores W ns]
  (let [inv (/ 1.0 (Math/sqrt (double (second (gpu/shape q)))))]
    (gpu/kernel [^floats [q T dswa] ^floats [k T dswa]
                 ^floats b-lag ^floats sink-k ^floats [scores T S]
                 ^long W ^long ns ^double inv] [t T]
      (let [nwin (min W (inc t)) ntot (+ nwin ns)]
        (loop [lag 0]
          (when (< lag nwin)
            (let [s (- t lag)
                  dot (loop [j 0 acc 0.0]
                        (if (< j dswa)
                          (recur (inc j) (+ acc (* (aget q t j) (aget k s j))))
                          acc))]
              (aset scores t lag (+ (* inv dot) (aget b-lag lag))))
            (recur (inc lag))))
        (loop [s 0]
          (when (< s ns)
            (let [off (* s dswa)
                  dot (loop [j 0 acc 0.0]
                        (if (< j dswa)
                          (recur (inc j) (+ acc (* (aget q t j) (aget sink-k (+ off j)))))
                          acc))]
              (aset scores t (+ nwin s) (* inv dot)))
            (recur (inc s))))
        (let [mx (loop [i 0 m (aget scores t 0)]
                   (if (< i ntot)
                     (recur (inc i) (Math/max m (aget scores t i)))
                     m))
              total (loop [i 0 sum 0.0]
                      (if (< i ntot)
                        (let [e (Math/exp (- (aget scores t i) mx))]
                          (aset scores t i e)
                          (recur (inc i) (+ sum e)))
                        sum))]
          (loop [i 0]
            (when (< i ntot)
              (aset scores t i (/ (aget scores t i) total))
              (recur (inc i)))))))))

(defn swa-softmax-backward! [scores v sink-v d-swa dscores W ns]
  (gpu/kernel [^floats [scores T S] ^floats [v T dv] ^floats sink-v
               ^floats [d-swa T dv] ^floats [dscores T S]
               ^long W ^long ns] [t T]
    (let [nwin (min W (inc t)) ntot (+ nwin ns)
          sum (loop [i 0 acc 0.0]
                (if (< i ntot)
                  (let [da (if (< i nwin)
                             (loop [l 0 s 0.0]
                               (if (< l dv)
                                 (recur (inc l) (+ s (* (aget d-swa t l) (aget v (- t i) l))))
                                 s))
                             (let [off (* (- i nwin) dv)]
                               (loop [l 0 s 0.0]
                                 (if (< l dv)
                                   (recur (inc l) (+ s (* (aget d-swa t l) (aget sink-v (+ off l)))))
                                   s))))]
                    (aset dscores t i da)
                    (recur (inc i) (+ acc (* (aget scores t i) da))))
                  acc))]
      (loop [i 0]
        (when (< i ntot)
          (aset dscores t i (* (aget scores t i) (- (aget dscores t i) sum)))
          (recur (inc i)))))))

(defn swa-projection-backward!
  [q k sink-k scores dscores d-swa dq-swa dk-swa dv-swa W ns]
  (let [inv (/ 1.0 (Math/sqrt (double (second (gpu/shape q)))))]
    (gpu/kernel [^floats [q T dswa] ^floats [k T dswa] ^floats sink-k
                 ^floats [scores T S] ^floats [dscores T S] ^floats [d-swa T dv]
                 ^floats [dq-swa T dswa] ^floats [dk-swa T dswa]
                 ^floats [dv-swa T dv] ^long W ^long ns ^double inv] [t T]
      (let [nwin (min W (inc t))]
        (loop [j 0]
          (when (< j dswa)
            (let [window (loop [lag 0 acc 0.0]
                           (if (< lag nwin)
                             (recur (inc lag)
                                    (+ acc (* (aget dscores t lag) (aget k (- t lag) j))))
                             acc))
                  sinks (loop [s 0 acc window]
                          (if (< s ns)
                            (recur (inc s)
                                   (+ acc (* (aget dscores t (+ nwin s))
                                             (aget sink-k (+ (* s dswa) j)))))
                            acc))]
              (aset dq-swa t j (* inv sinks)))
            (aset dk-swa t j
                  (* inv
                     (loop [u t acc 0.0]
                       (if (and (< u T) (< (- u t) W))
                         (recur (inc u) (+ acc (* (aget dscores u (- u t)) (aget q u j))))
                         acc))))
            (recur (inc j))))
        (loop [l 0]
          (when (< l dv)
            (aset dv-swa t l
                  (loop [u t acc 0.0]
                    (if (and (< u T) (< (- u t) W))
                      (recur (inc u) (+ acc (* (aget scores u (- u t)) (aget d-swa u l))))
                      acc)))
            (recur (inc l))))))))

(defn swa-lag-grad! [dscores grad]
  (gpu/kernel [^floats [dscores T S] ^floats [grad W]] [lag W]
    (aset grad lag
          (loop [t lag acc 0.0]
            (if (< t T)
              (recur (inc t) (+ acc (aget dscores t lag)))
              acc)))))

(defn swa-sink-key-grad! [q dscores grad W ns]
  (let [inv (/ 1.0 (Math/sqrt (double (second (gpu/shape q)))))]
    (gpu/kernel [^floats [q T dswa] ^floats [dscores T S]
                 ^floats [grad ns dswa] ^long W ^long ns ^double inv] [s ns j dswa]
      (aset grad s j
            (* inv
               (loop [t 0 acc 0.0]
                 (if (< t T)
                   (let [nwin (min W (inc t))]
                     (recur (inc t) (+ acc (* (aget dscores t (+ nwin s)) (aget q t j)))))
                   acc)))))))

(defn swa-sink-value-grad! [scores d-swa grad W ns]
  (gpu/kernel [^floats [scores T S] ^floats [d-swa T dv]
               ^floats [grad ns dv] ^long W ^long ns] [s ns l dv]
    (aset grad s l
          (loop [t 0 acc 0.0]
            (if (< t T)
              (let [nwin (min W (inc t))]
                (recur (inc t) (+ acc (* (aget scores t (+ nwin s)) (aget d-swa t l)))))
              acc)))))

(defn copy! [src dst]
  (gpu/kernel [^floats [src T n] ^floats [dst T n]] [t T i n]
    (aset dst t i (aget src t i))))
