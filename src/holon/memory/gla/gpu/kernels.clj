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
