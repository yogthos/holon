(ns holon.memory.gla.gpu.kernels
  (:require [jolt.gpu :as gpu]))

(defn embed! [toks E emb]
  (gpu/kernel [^longs toks ^floats [E V di] ^floats [emb T di]] [t T i di]
    (aset emb t i (aget E (aget toks t) i))))

(defn causal-conv! [toks E conv-k conv-b e]
  (gpu/kernel [^longs toks ^floats [E V di] ^floats [conv-k di K]
               ^floats [conv-b di] ^floats [e T di]] [t T i di]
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

(defn forget-gate! [z bg g]
  (gpu/kernel [^floats [z T dk] ^floats [bg dk] ^floats [g T dk]] [t T j dk]
    (let [zj (+ (aget z t j) (aget bg j))]
      (aset z t j zj)
      (aset g t j (/ 1.0 (+ 1.0 (Math/exp (- zj))))))))

(defn value-gates! [zg bz sil rgate br]
  (gpu/kernel [^floats [zg T dv] ^floats [bz dv] ^floats [sil T dv]
               ^floats [rgate T dv] ^floats [br dv]] [t T l dv]
    (let [zl (+ (aget zg t l) (aget bz l))
          sg (/ 1.0 (+ 1.0 (Math/exp (- zl))))]
      (aset zg t l zl)
      (aset sil t l (* zl sg))
      (aset rgate t l
            (/ 1.0 (+ 1.0 (Math/exp (- (+ (aget rgate t l) (aget br l))))))))))

(defn initial-state! [k v S]
  (gpu/kernel [^floats [k dk] ^floats [v dv]
               ^floats [S dk dv]] [j dk l dv]
    (aset S j l (* (aget k j) (aget v l)))))

(defn state-step! [k v g rgate previous S]
  (gpu/kernel [^floats [k dk] ^floats [v dv] ^floats [g dk]
               ^floats [rgate dv] ^floats [previous dk dv]
               ^floats [S dk dv]] [j dk l dv]
    (aset S j l (+ (* (* (aget g j) (aget rgate l))
                      (aget previous j l))
                   (* (aget k j) (aget v l))))))

(defn linear-readout! [q S o-pre]
  (gpu/kernel [^floats [q dk] ^floats [S dk dv]
               ^floats [o-pre dv]] [l dv]
    (aset o-pre l
          (loop [j 0 acc 0.0]
            (if (< j dk)
              (recur (inc j) (+ acc (* (aget q j) (aget S j l))))
              acc)))))

(defn qk-activation! [q k mode]
  (gpu/kernel [^floats [q T dk] ^floats [k T dk] ^long mode] [t T j dk]
    (let [qv (aget q t j) kv (aget k t j)]
      (aset q t j (cond (= mode 1) (Math/max 0.0 qv)
                        (= mode 2) (/ 1.0 (+ 1.0 (Math/exp (- qv))))
                        :else qv))
      (aset k t j (cond (= mode 1) (Math/max 0.0 kv)
                        (= mode 2) (/ 1.0 (+ 1.0 (Math/exp (- kv))))
                        :else kv)))))

(defn swiglu! [up gate h]
  (gpu/kernel [^floats [up T dff] ^floats [gate T dff]
               ^floats [h T dff]] [t T i dff]
    (let [u (aget up t i) g (aget gate t i)
          sg (/ 1.0 (+ 1.0 (Math/exp (- g))))]
      (aset h t i (* u g sg)))))

(defn residual-add! [x residual]
  (gpu/kernel [^floats [x T dv] ^floats [residual T dv]] [t T i dv]
    (aset x t i (+ (aget x t i) (aget residual t i)))))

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

(defn add-bias! [x b]
  (gpu/kernel [^floats [x T n] ^floats [b n]] [t T i n]
    (aset x t i (+ (aget x t i) (aget b i)))))

(defn softmax-loss! [logits probs targets losses stats]
  (gpu/kernel [^floats [logits T V] ^floats [probs T V]
               ^longs [targets T] ^floats [losses T]
               ^longs [stats T 2]] [t T]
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

(defn qk-backward! [q k dq d-k mode]
  (gpu/kernel [^floats [q T dk] ^floats [k T dk]
               ^floats [dq T dk] ^floats [d-k T dk] ^long mode] [t T j dk]
    (let [qv (aget q t j) kv (aget k t j)]
      (aset dq t j (* (aget dq t j)
                      (cond (= mode 1) (if (> qv 0.0) 1.0 0.0)
                            (= mode 2) (* qv (- 1.0 qv))
                            :else 1.0)))
      (aset d-k t j (* (aget d-k t j)
                       (cond (= mode 1) (if (> kv 0.0) 1.0 0.0)
                             (= mode 2) (* kv (- 1.0 kv))
                             :else 1.0))))))

(defn swiglu-backward! [up gate dh dup dg]
  (gpu/kernel [^floats [up T dff] ^floats [gate T dff] ^floats [dh T dff]
               ^floats [dup T dff] ^floats [dg T dff]] [t T i dff]
    (let [u (aget up t i) g (aget gate t i) dy (aget dh t i)
          sg (/ 1.0 (+ 1.0 (Math/exp (- g))))]
      (aset dup t i (* dy g sg))
      (aset dg t i (* dy u sg (+ 1.0 (* g (- 1.0 sg))))))))

(defn state-readout-backward! [q S d-o-pre carry dS dq]
  (gpu/kernel [^floats [q dk] ^floats [S dk dv] ^floats [d-o-pre dv]
               ^floats [carry dk dv] ^floats [dS dk dv]
               ^floats [dq dk]] [j dk]
    (let [qj (aget q j)]
      (aset dq j
            (loop [l 0 acc 0.0]
              (if (< l dv)
                (let [dp (aget d-o-pre l)]
                  (aset dS j l (+ (aget carry j l) (* qj dp)))
                  (recur (inc l) (+ acc (* dp (aget S j l)))))
                acc))))))

(defn key-forget-backward! [k v g rgate previous dS d-k d-z next-carry t]
  (gpu/kernel [^floats [k dk] ^floats [v dv] ^floats [g dk] ^floats [rgate dv]
               ^floats [previous dk dv] ^floats [dS dk dv]
               ^floats [d-k dk] ^floats [d-z dk] ^floats [next-carry dk dv]
               ^long t] [j dk]
    (let [gj (aget g j)]
      (aset d-k j
            (loop [l 0 acc 0.0]
              (if (< l dv)
                (recur (inc l) (+ acc (* (aget dS j l) (aget v l))))
                acc)))
      (aset d-z j
            (* gj (- 1.0 gj)
               (loop [l 0 acc 0.0]
                 (if (< l dv)
                   (let [sp (if (> t 0) (aget previous j l) 0.0)]
                     (recur (inc l)
                            (+ acc (* (aget dS j l) (aget rgate l) sp))))
                   acc))))
      (loop [l 0]
        (when (< l dv)
          (aset next-carry j l (* gj (aget rgate l) (aget dS j l)))
          (recur (inc l)))))))

(defn value-read-gate-backward! [k g rgate previous dS d-v d-r t]
  (gpu/kernel [^floats [k dk] ^floats [g dk] ^floats [rgate dv]
               ^floats [previous dk dv] ^floats [dS dk dv]
               ^floats [d-v dv] ^floats [d-r dv] ^long t] [l dv]
    (aset d-v l
          (loop [j 0 acc 0.0]
            (if (< j dk)
              (recur (inc j) (+ acc (* (aget dS j l) (aget k j))))
              acc)))
    (let [rl (aget rgate l)]
      (aset d-r l
            (* rl (- 1.0 rl)
               (loop [j 0 acc 0.0]
                 (if (< j dk)
                   (let [sp (if (> t 0) (aget previous j l) 0.0)]
                     (recur (inc j)
                            (+ acc (* (aget dS j l) (aget g j) sp))))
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

(defn adam! [p grad m v lr beta1 beta2 b1t b2t eps wd decay]
  (gpu/kernel [^floats [p n] ^floats [grad n] ^floats [m n] ^floats [v n]
               ^double lr ^double beta1 ^double beta2 ^double b1t ^double b2t
               ^double eps ^double wd ^boolean decay] [i n]
    (let [g (aget grad i)
          mi (+ (* beta1 (aget m i)) (* (- 1.0 beta1) g))
          vi (+ (* beta2 (aget v i)) (* (- 1.0 beta2) g g))
          p1 (- (aget p i) (* lr (/ (/ mi b1t) (+ (Math/sqrt (/ vi b2t)) eps))))]
      (aset m i mi)
      (aset v i vi)
      (aset p i (if (and decay (> wd 0.0))
                  (* p1 (- 1.0 (* lr wd)))
                  p1)))))
