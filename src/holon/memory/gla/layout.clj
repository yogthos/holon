(ns holon.memory.gla.layout)

(def ^:private base-param-keys
  [:E :conv-k :conv-b :Wq :Wk :Wv :Wg :bg :Wz :bz :Wr :br :rms-g :Wo :bo])

(def ^:private ffn-param-keys
  [:Wup :bup :Wgate :bgate :Wdown :bdown])

(def ^:private swa-param-keys
  [:Wqa :Wka :Wva :b_lag])

(defn param-keys-for [^long dff ^long W bnorm? ^long ns]
  (cond-> base-param-keys
    (pos? dff) (into ffn-param-keys)
    (pos? W) (into swa-param-keys)
    bnorm? (into [:norm-gla-g])
    (and bnorm? (pos? W)) (into [:norm-swa-g])
    (pos? ns) (into [:swa-sink-k :swa-sink-v])))

(def base-buf-keys
  [:emb :e :q :k :v :z :g :zg :sil :S :rgate :o-pre :o-gated :o :rms :logits :probs])

(def ^:private swa-buf-keys
  [:q-swa :k-swa :v-swa])

(def buf-keys
  (into base-buf-keys swa-buf-keys))

(defn param-size ^long
  [k ^long V ^long di ^long dk ^long dv ^long K ^long dff ^long dswa ^long W ^long ns]
  (case k
    :E (* V di)
    :conv-k (* di K)
    :conv-b di
    :Wq (* dk di)
    :Wk (* dk di)
    :Wv (* dv di)
    :Wg (* dk di)
    :bg dk
    :Wz (* dv di)
    :bz dv
    :Wr (* dv di)
    :br dv
    :rms-g dv
    :Wo (* V dv)
    :bo V
    :Wup (* dff dv)
    :bup dff
    :Wgate (* dff dv)
    :bgate dff
    :Wdown (* dv dff)
    :bdown dv
    :Wqa (* dswa di)
    :Wka (* dswa di)
    :Wva (* dv di)
    :b_lag W
    :norm-gla-g dv
    :norm-swa-g dv
    :swa-sink-k (* ns dswa)
    :swa-sink-v (* ns dv)))

(defn param-layout [V di dk dv K dff dswa W bnorm? ns]
  (loop [ks (param-keys-for dff W bnorm? ns) offs {} off 0]
    (if (seq ks)
      (let [k (first ks)
            sz (param-size k V di dk dv K dff dswa W ns)]
        (recur (next ks) (assoc offs k off) (+ off sz)))
      [offs off])))

(defn- buf-size ^long
  [k ^long V ^long di ^long dk ^long dv ^long T ^long W ^long dswa]
  (case k
    :emb (* T di)
    :e (* T di)
    :q (* T dk)
    :k (* T dk)
    :v (* T dv)
    :z (* T dk)
    :g (* T dk)
    :zg (* T dv)
    :sil (* T dv)
    :S (* T dk dv)
    :rgate (* T dv)
    :o-pre (* T dv)
    :o-gated (* T dv)
    :o (* T dv)
    :rms T
    :logits (* T V)
    :probs (* T V)
    :q-swa (* T (if (> W 0) dswa 0))
    :k-swa (* T (if (> W 0) dswa 0))
    :v-swa (* T (if (> W 0) dv 0))))

(defn buf-layout [V di dk dv T W dswa]
  (loop [ks buf-keys offs {} off 0]
    (if (seq ks)
      (let [k (first ks)
            sz (buf-size k V di dk dv T W dswa)]
        (recur (next ks) (assoc offs k off) (+ off sz)))
      [offs off])))

(defn pack-params ^doubles [offsets total params]
  (let [a (double-array total)]
    (doseq [k (keys offsets)]
      (let [^doubles src (get params k)]
        (System/arraycopy src 0 a (long (get offsets k)) (alength src))))
    a))

(defn packed-opt
  "Pack one Adam state (:m or :v) across all parameters in layout order."
  ^doubles [opt state poffs total]
  (pack-params
    poffs total
    (into {} (map (fn [k] [k (get-in opt [k state])]) (keys poffs)))))

(defn packed-params
  "Pack a model's parameter arrays into the flat native layout."
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
           branch-norm swa-sinks params]}]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        ns (long (or swa-sinks 0))
        [poffs ptotal] (param-layout V di dk dv K dff dswa W (boolean branch-norm) ns)]
    [poffs ptotal (pack-params poffs ptotal params)]))
