(ns holon.memory.gla.gpu.session
  "Explicitly closeable GLA training sessions with resident GPU or isolated
  native state. GPU namespaces load only when a GPU session is opened."
  (:require [holon.memory.gla :as gla]
            [holon.memory.gla.layout :as layout]))

(def ^:private gpu-api
  (delay
    {:buffer (requiring-resolve 'jolt.gpu/buffer)
     :write! (requiring-resolve 'jolt.gpu/write!)
     :read (requiring-resolve 'jolt.gpu/read)
     :buffer-view (requiring-resolve 'holon.memory.gla.gpu/buffer-view)
     :packed-scratch-views (requiring-resolve 'holon.memory.gla.gpu/packed-scratch-views)
     :scratch-size (requiring-resolve 'holon.memory.gla.gpu/scratch-size)
     :forward-scratch-specs (requiring-resolve 'holon.memory.gla.gpu/forward-scratch-specs)
     :backward-scratch-specs (requiring-resolve 'holon.memory.gla.gpu/backward-scratch-specs)
     :forward-buffers! (requiring-resolve 'holon.memory.gla.gpu/forward-buffers!)
     :train-step-buffers! (requiring-resolve 'holon.memory.gla.gpu/train-step-buffers!)}))

(defn- gp [k]
  (get @gpu-api k))

(defn- close-buffers! [buffers]
  (let [errors (atom [])]
    (doseq [buffer buffers]
      (try
        (.close ^java.io.Closeable buffer)
        (catch Throwable error
          (swap! errors conj error))))
    (when-let [error (first @errors)]
      (throw error))))

(defn- close-preserving-error! [error buffers]
  (try
    (close-buffers! buffers)
    (catch Throwable _))
  (throw error))

(defn- close-state! [state]
  (when (compare-and-set! (:closed state) false true)
    (when (= :gpu (:kind state))
      (close-buffers!
        (concat (vals (:persistent state))
                ((juxt :float-owner :long-owner) @(:operations state))))))
  nil)

(defn- fail! [state error]
  (when (= :gpu (:kind state))
    (reset! (:failed state) true))
  error)

(defn- invoke-gpu [state f]
  (try
    (f)
    (catch Throwable error
      (throw (fail! state error)))))

(deftype Session [state]
  java.io.Closeable
  (close [_] (close-state! state)))

(defn- state-of [session]
  (let [state (.-state ^Session session)]
    (when (or @(:closed state) @(:failed state))
      (throw (IllegalStateException. "GLA training session is closed")))
    state))

(defn- copy-doubles ^doubles [^doubles source]
  (let [target (double-array (alength source))]
    (System/arraycopy source 0 target 0 (alength source))
    target))

(defn- copy-model [model]
  (assoc model
         :params (into {} (map (fn [[k a]] [k (copy-doubles a)]) (:params model)))
         :opt (into {}
                    (map (fn [[k states]]
                           [k (into {} (map (fn [[state a]] [state (copy-doubles a)]) states))]))
                    (:opt model))))

(defn- arch-signature [model]
  (let [dv (long (:d-v model))]
    {:vocab (long (:vocab model))
     :d-in (long (:d-in model))
     :d-k (long (:d-k model))
     :d-v dv
     :conv-kernel (long (:conv-kernel model))
     :d-ff (long (or (:d-ff model) 0))
     :swa-window (long (or (:swa-window model) 0))
     :d-swa (long (or (:d-swa model) dv))
     :branch-norm (boolean (:branch-norm model))
     :qk-activation (or (:qk-activation model) :none)
     :swa-sinks (long (or (:swa-sinks model) 0))
     :gate-mode (or (:gate-mode model) :independent)
     :tied-gate-activation (or (:tied-gate-activation model) :sigmoid)}))

(defn- validate-sync-architecture! [expected-model incoming-model]
  (let [expected (arch-signature expected-model)
        actual (arch-signature incoming-model)]
    (when-not (= expected actual)
      (throw (ex-info "sync-in! model architecture differs from session"
                      {:session expected
                       :model actual})))))

(defn- model-config [model]
  (let [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
                branch-norm qk-activation swa-sinks]} model
        V (long vocab)
        di (long d-in)
        dk (long d-k)
        dv (long d-v)
        K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        ns (long (or swa-sinks 0))
        bnorm (+ (if branch-norm 1 0) (* 2 ns))
        qkmode (case (or qk-activation :none)
                 :none 0
                 :relu 1
                 :sigmoid 2)
        [poffs ptotal] (layout/param-layout V di dk dv K dff dswa W
                                             (boolean branch-norm) ns)]
    {:V V :di di :dk dk :dv dv :K K :dff dff :W W :dswa dswa
     :ns ns :bnorm bnorm :qkmode qkmode :poffs poffs :ptotal ptotal}))

(defn- allocate-operations [{:keys [V di dk dv dff W dswa] :as _config} capacity own!]
  (let [[_ btotal] (layout/buf-layout V di dk dv capacity W dswa)
        fspecs ((gp :forward-scratch-specs) capacity dv dff W)
        bspecs ((gp :backward-scratch-specs) V di dk dv capacity dff W dswa)
        float-total (+ (long btotal)
                       (long ((gp :scratch-size) fspecs))
                       (long ((gp :scratch-size) bspecs))
                       (long capacity))
        float-owner (own! ((gp :buffer) :float float-total))
        long-owner (own! ((gp :buffer) :long (* 4 (max 1 capacity))))]
    {:capacity capacity :float-owner float-owner :long-owner long-owner}))

(defn- open-gpu [model capacity]
  (let [config (model-config model)
        {:keys [poffs ptotal]} config
        P (layout/pack-params poffs ptotal (:params model))
        M (layout/packed-opt (:opt model) :m poffs ptotal)
        V-state (layout/packed-opt (:opt model) :v poffs ptotal)
        decay? (requiring-resolve 'holon.memory.gla/adam-decay?)
        decay-mask (long-array ptotal)
        owners (atom [])
        own! (fn [buffer] (swap! owners conj buffer) buffer)]
    (doseq [k (keys poffs)]
      (let [offset (long (get poffs k))
            ^doubles p (get-in model [:params k])
            mask (if (decay? k) 1 0)]
        (dotimes [i (alength p)]
          (aset decay-mask (+ offset i) mask))))
    (try
      (let [persistent {:pbuf (own! ((gp :buffer) :float (float-array P)))
                        :mbuf (own! ((gp :buffer) :float (float-array M)))
                        :vbuf (own! ((gp :buffer) :float (float-array V-state)))
                        :gbuf (own! ((gp :buffer) :float ptotal))
                        :decay-buf (own! ((gp :buffer) :long decay-mask))}
            operations (allocate-operations config capacity own!)]
        (Session. {:kind :gpu
                   :closed (atom false)
                   :failed (atom false)
                   :model (atom (dissoc model :params :opt))
                   :config config
                   :persistent persistent
                   :operations (atom operations)}))
      (catch Throwable error
        (close-preserving-error! error (reverse @owners))))))

(defn- open-native [model capacity]
  (Session. {:kind :native
             :closed (atom false)
             :failed (atom false)
             :model (atom (copy-model model))
             :operations (atom {:capacity capacity})}))

(defn open
  "Open a closeable session with isolated model state and reusable buffers.
  max-seq-len is the initial scratch capacity; larger inputs grow it."
  ([model] (open model {}))
  ([model {:keys [max-seq-len] :or {max-seq-len 0}}]
   (when-not (and (integer? max-seq-len) (<= 0 (long max-seq-len)))
     (throw (IllegalArgumentException. "max-seq-len must be a non-negative integer")))
   (if (= :gpu (:backend model))
     (open-gpu model (long max-seq-len))
     (open-native model (long max-seq-len)))))

(defn close!
  "Release all owned buffers. Safe to call repeatedly."
  [session]
  (close-state! (.-state ^Session session)))

(defn backend-info [session]
  (let [state (state-of session)
        model @(:model state)
        info (merge (:backend-info model)
                    {:requested-backend (or (:requested-backend model)
                                            (:requested-backend (:backend-info model))
                                            (:backend model))
                     :actual-backend (:kind state)})]
    (assoc info :max-seq-len (:capacity @(:operations state)))))

(defn- grow-gpu! [state required]
  (let [operations @(:operations state)]
    (when (> required (:capacity operations))
      (let [owners (atom [])
            own! (fn [buffer] (swap! owners conj buffer) buffer)
            old-owners [(:float-owner operations) (:long-owner operations)]
            persistent-owners (vals (:persistent state))
            grown (try
                    (allocate-operations (:config state) required own!)
                    (catch Throwable error
                      (when (compare-and-set! (:closed state) false true)
                        (close-preserving-error!
                          error
                          (concat persistent-owners old-owners (reverse @owners))))
                      (throw error)))]
        (reset! (:operations state) grown)
        (try
          (close-buffers! old-owners)
          (catch Throwable error
            (when (compare-and-set! (:closed state) false true)
              (close-preserving-error!
                error
                (concat persistent-owners (reverse @owners))))
            (throw error)))))))

(defn- operation-sizes [{:keys [V di dk dv dff W dswa]} capacity]
  (let [[_ btotal] (layout/buf-layout V di dk dv capacity W dswa)
        fspecs ((gp :forward-scratch-specs) capacity dv dff W)
        bspecs ((gp :backward-scratch-specs) V di dk dv capacity dff W dswa)]
    [(long btotal)
     (long ((gp :scratch-size) fspecs))
     (long ((gp :scratch-size) bspecs))]))

(defn- gpu-call-resources [state ^longs toks]
  (let [config (:config state)
        {:keys [V di dk dv dff W dswa poffs]} config
        T (alength toks)
        _ (grow-gpu! state T)
        operations @(:operations state)
        capacity (:capacity operations)
        float-owner (:float-owner operations)
        long-owner (:long-owner operations)
        [capacity-btotal capacity-fsize capacity-bsize] (operation-sizes config capacity)
        [boffs btotal] (layout/buf-layout V di dk dv T W dswa)
        fspecs ((gp :forward-scratch-specs) T dv dff W)
        bspecs ((gp :backward-scratch-specs) V di dk dv T dff W dswa)
        forward ((gp :packed-scratch-views) float-owner capacity-btotal fspecs)
        backward ((gp :packed-scratch-views) float-owner
                  (+ capacity-btotal capacity-fsize) bspecs)
        token-buf ((gp :buffer-view) long-owner 0 [T])
        target-buf ((gp :buffer-view) long-owner capacity [T])
        stats-buf ((gp :buffer-view) long-owner (* 2 capacity) [T 2])
        loss-buf ((gp :buffer-view) float-owner
                  (+ capacity-btotal capacity-fsize capacity-bsize) [T])
        targets (long-array T)]
    (dotimes [i T]
      (aset targets i (if (< (inc i) T) (aget toks (inc i)) -1)))
    ((gp :write!) token-buf toks)
    ((gp :write!) target-buf targets)
    {:config (assoc config :T T)
     :resources {:token-buf token-buf :target-buf target-buf
                 :stats-buf stats-buf :loss-buf loss-buf
                 :boffs boffs :btotal btotal :poffs poffs
                 :scratch (merge forward backward)}}))

(defn- train-config [config model T opts]
  (let [t (inc (long (:step model)))
        {:keys [lr beta1 beta2 eps weight-decay]}
        ((requiring-resolve 'holon.memory.gla/adam-config) opts)
        b1 (double beta1)
        b2 (double beta2)]
    (assoc config
           :T (long T)
           :inv-n (/ 1.0 (double (max 1 (dec (long T)))))
           :lr (double lr)
           :b1 b1
           :b2 b2
           :b1t (- 1.0 (Math/pow b1 t))
           :b2t (- 1.0 (Math/pow b2 t))
           :eps (double eps)
           :wd (double weight-decay))))

(defn- normalized-metrics [{:keys [loss stats]}]
  (let [n (aget ^longs stats 1)
        correct (aget ^longs stats 0)]
    {:loss (if (pos? n) (/ (double loss) (double n)) 0.0)
     :accuracy (if (pos? n) (/ (double correct) (double n)) 0.0)}))

(defn- gpu-train! [session state ^longs toks step-config]
  (let [T (alength toks)
        persistent (:persistent state)
        resources (if (zero? T)
                    (assoc persistent :poffs (:poffs (:config state)))
                    (let [{:keys [resources]} (gpu-call-resources state toks)
                          float-owner (:float-owner @(:operations state))
                          bbuf ((gp :buffer-view) float-owner 0 [(:btotal resources)])]
                      (merge resources persistent {:bbuf bbuf})))
        t (inc (long (:step @(:model state))))
        metrics ((gp :train-step-buffers!) step-config resources)]
    (swap! (:model state) assoc :step t)
    (merge {:session session} (normalized-metrics metrics))))

(defn- gpu-evaluate [state validated-seqs]
  (loop [sequences (seq validated-seqs)
         total-loss 0.0
         total-n 0
         total-correct 0]
    (if-let [^longs toks (first sequences)]
      (if (zero? (alength toks))
        (recur (next sequences) total-loss total-n total-correct)
        (let [{:keys [config resources]} (gpu-call-resources state toks)
              operations @(:operations state)
              pbuf (get-in state [:persistent :pbuf])
              bbuf ((gp :buffer-view) (:float-owner operations) 0 [(:btotal resources)])
              {:keys [loss stats]} ((gp :forward-buffers!)
                                    config
                                    (merge resources {:pbuf pbuf :bbuf bbuf}))
              n (aget ^longs stats 1)
              correct (aget ^longs stats 0)]
          (recur (next sequences)
                 (+ total-loss (double loss))
                 (+ total-n n)
                 (+ total-correct correct))))
      {:loss (if (pos? total-n) (/ total-loss (double total-n)) 0.0)
       :accuracy (if (pos? total-n) (/ (double total-correct) (double total-n)) 0.0)})))

(defn train-step!
  "Train resident state and return {:session session :loss double :accuracy double}."
  ([session tokens] (train-step! session tokens {}))
  ([session tokens opts]
   (let [state (state-of session)]
     (if (= :gpu (:kind state))
       (let [config (:config state)
             toks ((requiring-resolve 'holon.memory.gla/as-tokens) tokens (:V config))
             step-config (train-config config @(:model state) (alength toks) opts)]
         (invoke-gpu state #(gpu-train! session state toks step-config)))
       (let [model @(:model state)
             result (gla/train-step! model tokens opts)
             capacity (max (:capacity @(:operations state)) (count tokens))]
         (reset! (:model state) (:model result))
         (swap! (:operations state) assoc :capacity capacity)
         {:session session :loss (:loss result) :accuracy (:accuracy result)})))))

(defn evaluate [session sequences]
  (let [state (state-of session)]
    (if (= :gpu (:kind state))
      (let [V (:V (:config state))
            as-tokens (requiring-resolve 'holon.memory.gla/as-tokens)
            validated (mapv #(as-tokens % V) sequences)]
        (invoke-gpu state #(gpu-evaluate state validated)))
      (let [result (gla/evaluate @(:model state) sequences)
            capacity (reduce max 0 (map count sequences))]
        (swap! (:operations state) update :capacity max capacity)
        result))))

(defn sync-in!
  "Replace resident state from the model's current CPU arrays."
  [session model]
  (let [state (state-of session)
        current @(:model state)
        backend-keys (select-keys current [:backend :requested-backend :backend-info])]
    (validate-sync-architecture! current model)
    (if (= :native (:kind state))
      (reset! (:model state) (merge (copy-model model) backend-keys))
      (let [{:keys [poffs ptotal]} (:config state)
            P (float-array (layout/pack-params poffs ptotal (:params model)))
            M (float-array (layout/packed-opt (:opt model) :m poffs ptotal))
            V-state (float-array (layout/packed-opt (:opt model) :v poffs ptotal))]
        (invoke-gpu state
          (fn []
            ((gp :write!) (get-in state [:persistent :pbuf]) P)
            ((gp :write!) (get-in state [:persistent :mbuf]) M)
            ((gp :write!) (get-in state [:persistent :vbuf]) V-state)
            (reset! (:model state)
                    (merge (dissoc model :params :opt) backend-keys))))))
    session))

(defn- floats-to-doubles [^floats source offset ^long n]
  (let [target (double-array n)]
    (dotimes [i n]
      (aset target i (double (aget source (+ (long offset) i)))))
    target))

(defn- gpu-materialize [state]
  (let [model @(:model state)
        {:keys [V di dk dv K dff W dswa ns poffs]} (:config state)
        P ((gp :read) (get-in state [:persistent :pbuf]))
        M ((gp :read) (get-in state [:persistent :mbuf]))
        V-state ((gp :read) (get-in state [:persistent :vbuf]))
        params (into {}
                     (map (fn [k]
                            (let [n (layout/param-size k V di dk dv K dff dswa W ns)]
                              [k (floats-to-doubles P (get poffs k) n)])))
                     (keys poffs))
        opt (into {}
                  (map (fn [k]
                         (let [n (layout/param-size k V di dk dv K dff dswa W ns)]
                           [k {:m (floats-to-doubles M (get poffs k) n)
                               :v (floats-to-doubles V-state (get poffs k) n)}])))
                  (keys poffs))]
    (assoc model :params params :opt opt)))

(defn materialize
  "Return an independent CPU model snapshot with double-array params/opt."
  [session]
  (let [state (state-of session)]
    (if (= :gpu (:kind state))
      (invoke-gpu state #(gpu-materialize state))
      (copy-model @(:model state)))))
