(ns holon.gla-mutants
  "Finite-difference mutation probe for the GLA FFN/SWA native and GPU kernels.
  Run natively: jolt -A:bench bench/scripts/gla-mutants.clj
  Require a GPU: HOLON_GPU_TEST=1 JOLT_GPU=metal jolt -A:bench bench/scripts/gla-mutants.clj"
  (:require [clojure.string :as str]
            [holon.memory.gla :as gla]))

(def repo-src "src/holon/memory/gla.clj")
(def gpu-src "src/holon/memory/gla/gpu.clj")
(def gpu-kernels-src "src/holon/memory/gla/gpu/kernels.clj")
(def src (slurp repo-src))
(def mut-path (str (System/getProperty "java.io.tmpdir") "/holon-gla-mutant.clj"))
(def gpu-mut-path (str (System/getProperty "java.io.tmpdir") "/holon-gla-gpu-mutant.clj"))
(def gpu? (= "1" (System/getenv "HOLON_GPU_TEST")))

(defn replace-in-fn [src fn-start fn-next from to]
  (let [i (.indexOf ^String src ^String fn-start)]
    (when (neg? i) (throw (ex-info "missing fn start" {:fn fn-start})))
    (let [j (.indexOf ^String src ^String fn-next (int i))]
      (when (neg? j) (throw (ex-info "missing fn next" {:fn fn-next})))
      (let [region (subs src i j)]
        (when-not (.contains ^String region ^String from)
          (throw (ex-info "missing mutation source" {:from from})))
        (str (subs src 0 i)
             (str/replace-first region from to)
             (subs src j))))))

(def mutants
  [{:name "drop_b_lag_backward" :scope :backward
    :from "(+ (* dotv inv) (aget P (+ oBLag lag)))" :to "(* dotv inv)"
    :gpu-file gpu-kernels-src
    :gpu-start "(defn swa-backward-scores!" :gpu-next "(defn swa-softmax-backward!"
    :gpu-from "(+ (* inv dot) (aget b-lag lag))" :gpu-to "(* inv dot)"}
   {:name "flip_qk_dot_backward" :scope :backward
    :from "(+ acc (* (aget B (+ bQswa (+ qbase j)))" :to "(- acc (* (aget B (+ bQswa (+ qbase j)))"
    :gpu-file gpu-kernels-src
    :gpu-start "(defn swa-backward-scores!" :gpu-next "(defn swa-softmax-backward!"
    :gpu-from "(+ acc (* (aget q t j) (aget k s j)))"
    :gpu-to "(- acc (* (aget q t j) (aget k s j)))"}
   {:name "drop_softmax_norm_forward" :scope :swa-softmax
    :from "(aset rctx (+ sbase i) (/ (aget rctx (+ sbase i)) total))"
    :to "(aset rctx (+ sbase i) (aget rctx (+ sbase i)))"
    :gpu-file gpu-kernels-src
    :gpu-start "(defn swa-forward!" :gpu-next "(defn swa-backward-scores!"
    :gpu-from "(aset scores t i (/ (aget scores t i) total))"
    :gpu-to "(aset scores t i (aget scores t i))"}
   {:name "drop_window_cutoff_forward" :scope :swa-window
    :from "(if (>= (+ t 1) W) W (+ t 1))" :to "(if (>= (+ t 1) W) (- W 1) (+ t 1))"
    :gpu-file gpu-kernels-src
    :gpu-start "(defn swa-forward!" :gpu-next "(defn swa-backward-scores!"
    :gpu-from "(min W (inc t))" :gpu-to "(if (>= (inc t) W) (dec W) (inc t))"}
   {:name "drop_swa_de_conv_backward" :scope :backward
    :from "(let [dei (+ (aget d-e i)\n                           (if (> W 0) (aget swa-de (+ eoff i)) 0.0))]"
    :to "(let [dei (aget d-e i)]"
    :gpu-file gpu-src
    :gpu-start "(defn- run-backward!" :gpu-next "(defn backward-into!"
    :gpu-from "(kernels/swa-base-input-backward!\n              Wq Wk Wv Wg Wz Wr Wqa Wka Wva\n              dq d-k d-v d-z d-zg d-r dq-swa dk-swa dv-swa d-e)"
    :gpu-to "nil"}
   {:name "ffn_drop_silu_gate_backward" :scope :backward
    :from "du (* dh (* g sg))" :to "du (* dh g)"
    :gpu-file gpu-kernels-src
    :gpu-start "(defn swiglu-backward!" :gpu-next "(defn recurrent-backward-partials!"
    :gpu-from "(aset dup t i (* dy g sg))" :gpu-to "(aset dup t i (* dy g))"}
   {:name "ffn_drop_residual_backward" :scope :backward
    :from "(aset do l (+ (aget do l) (* (aget P (+ oWup off)) du)))"
    :to "(aset do l (* (aget P (+ oWup off)) du))"
    :gpu-file gpu-src
    :gpu-start "(defn- run-backward!" :gpu-next "(defn backward-into!"
    :gpu-from "(matrix/mm! 1.0 d-ffn-up Wup 1.0 d-o-gated)"
    :gpu-to "(matrix/mm! 1.0 d-ffn-up Wup 0.0 d-o-gated)"}])

(defn mutate-source [m]
  (let [src' (case (:scope m)
               :forward (replace-in-fn src "(defn- forward-region" "(defn- arr-slice"
                                       (:from m) (:to m))
               :backward (replace-in-fn src "(defn- backward-region" "(defn- buf-stride"
                                        (:from m) (:to m))
               :swa-softmax (replace-in-fn src "(defnative native-swa-softmax"
                                           "(defnative native-swa-window-values"
                                           (:from m) (:to m))
               :swa-window (replace-in-fn src "(defnative native-swa-window-score"
                                          "(defnative native-swa-sink-score"
                                          (:from m) (:to m)))]
    (when (= src' src) (throw (ex-info "mutant did not change source" {:name (:name m)})))
    src'))

(defn mutate-gpu-source [m]
  (let [source (slurp (:gpu-file m))
        mutated (replace-in-fn source (:gpu-start m) (:gpu-next m)
                               (:gpu-from m) (:gpu-to m))]
    (when (= source mutated)
      (throw (ex-info "GPU mutant did not change source" {:name (:name m)})))
    mutated))

(def seqs [[0 1 2 3 4 0 1 2 3 4]
           [1 3 0 2 4 1 3 0 2 4]
           [4 2 1 0 3 4 2 1 0 3]])
(def toks [1 2 0 4 3 1])

(defn- loss-of [model tokens]
  (let [f (gla/forward model tokens)]
    (/ (double (:loss f)) (double (max 1 (long (:n-pred f)))))))

(defn- check-entry [model grads eps tokens k i tolerance]
  (let [^doubles p (get (:params model) k)
        ^doubles gr (get grads k)
        orig (aget p i)]
    (aset p i (+ orig eps))
    (let [lp (loss-of model tokens)]
      (aset p i (- orig eps))
      (let [lm (loss-of model tokens)]
        (aset p i orig)
        (let [num (/ (- lp lm) (* 2.0 eps))
              ana (aget gr i)
              tol (tolerance ana)]
          (< (Math/abs (- num ana)) tol))))))

(defn- stats [model tokens]
  (let [grads (gla/backward model (gla/forward model tokens))
        pairs (for [k (keys (:params model))
                    i (range (alength ^doubles (get (:params model) k)))]
                [k i])
        eps (if gpu? 5e-3 1e-5)
        tolerance (if gpu?
                    (fn [ana] (+ 1e-4 (* 5e-3 (Math/abs ana))))
                    (fn [ana] (+ 1e-7 (* 1e-5 (Math/abs ana)))))
        mism (count (remove (fn [[k i]]
                              (check-entry model grads eps tokens k i tolerance))
                            pairs))]
    {:mismatches mism :checked (count pairs)}))

(defn model-spec []
  (cond-> {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :d-ff 4
           :swa-window 4 :d-swa 3 :seed 3 :conv-kernel 4
           :backend (if gpu? :gpu :native)}
    gpu? (assoc :swa-sinks 4 :branch-norm true :qk-activation :sigmoid)))

(defn trained []
  (let [model (gla/init-model (model-spec))]
    (when (and gpu? (not= :gpu (:backend model)))
      (throw (ex-info "GPU mutant probe requires GPU execution"
                      {:backend-info (:backend-info model)})))
    (reduce (fn [m _]
              (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05}))) m seqs))
            model
            (range 20))))

(defn report [name result]
  (println (format "%-28s %s" name (pr-str result)))
  (flush)
  [name result])

(defn- selected-mutants []
  (if-let [name (first *command-line-args*)]
    (filter #(= name (:name %)) mutants)
    mutants))

(defn run-gpu-probe []
  (try
    (do
      (load-file gpu-kernels-src)
      (load-file gpu-src)
      (let [base (report "unmodified" (stats (trained) toks))]
        (cons base
              (doall
                (for [m (selected-mutants)]
                  (do
                    (load-file gpu-kernels-src)
                    (load-file gpu-src)
                    (spit gpu-mut-path (mutate-gpu-source m))
                    (load-file gpu-mut-path)
                    (report (:name m) (stats (trained) toks))))))))
    (finally
      (load-file gpu-kernels-src)
      (load-file gpu-src))))

(defn run-native-probe []
  (try
    (let [base (report "unmodified" (stats (trained) toks))]
      (cons base
            (doall
              (for [m (selected-mutants)]
                (do
                  (spit mut-path (mutate-source m))
                  (load-file mut-path)
                  (report (:name m) (stats (trained) toks)))))))
    (finally
      (load-file repo-src))))

(defn sensitivity-main []
  (let [results (if gpu? (run-gpu-probe) (run-native-probe))
        base (first results)
        escaped (filter (fn [[name {:keys [mismatches]}]]
                          (and (not= "unmodified" name) (zero? mismatches)))
                        results)]
    (when (or (pos? (:mismatches (second base))) (seq escaped))
      (println "Mutation sensitivity failure:"
               (pr-str {:unmodified (second base) :escaped (mapv first escaped)}))
      (System/exit 1))))

(load-file repo-src)
(sensitivity-main)
