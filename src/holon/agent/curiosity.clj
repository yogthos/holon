(ns holon.agent.curiosity
  "Generic default-off deterministic curiosity / intrinsic-motivation module.
  Count/Dirichlet novelty over (state,action) visits (UCB-style max for
  untried, decaying with visits), learning-progress EMA over predictor errors
  (progress rewards decreasing error, not raw noisy-TV surprise), pluggable
  uncertainty hook, and critical-drive survival gating. EDN-safe state;
  integrates with EFE parameter novelty / agenda / credit without side loops."
  (:require [holon.canonical :as canon]
            [holon.numeric :as numeric]))

(set! *unchecked-math* true)
(def schema-version 1)
(def defaults
  {:beta 0.5 :max-bonus 1.0 :min-visits 1 :progress-rate 0.1 :progress-window 4
   :uncertainty-weight 0.0 :min-progress -0.5 :decay 0.99
   :critical-drive 0.75 :max-keys 1024})

(defn make-curiosity
  ([] (make-curiosity {}))
  ([opts]
   (let [cfg (merge defaults opts)]
     (assoc cfg :schema-version schema-version :visits {} :total-visits 0
            :errors {} :progress {} :key-order [] :ema-error 0.0 :step 0))))

(defn- reorder-key [order cur-key]
  (if (some #(= cur-key %) order)
    (conj (vec (remove #{cur-key} order)) cur-key)
    (conj (vec order) cur-key)))

(defn- evict-maps [curiosity keep?]
  (let [trim (fn [m] (into {} (filter (comp keep? key) m)))]
    (assoc curiosity
           :visits (trim (:visits curiosity))
           :errors (trim (:errors curiosity))
           :progress (trim (:progress curiosity)))))

(defn- touch-and-bound
  "Move key to the most-recent end of :key-order and deterministically evict
  oldest keys beyond :max-keys from visits/errors/progress memory. Fast path
  avoids rebuilding the three memory maps while the key count stays within
  :max-keys."
  [curiosity cur-key]
  (let [max-k (max 1 (long (:max-keys curiosity 1024)))
        order (vec (or (:key-order curiosity) []))
        n (count order)
        known? (some #(= cur-key %) order)]
    (cond
      (and known? (<= n max-k))
      (if (= cur-key (peek order))
        curiosity
        (assoc curiosity :key-order (reorder-key order cur-key)))
      (and (not known?) (< n max-k))
      (assoc curiosity :key-order (conj order cur-key))
      :else
      (let [order' (vec (take-last max-k (reorder-key order cur-key)))]
        (evict-maps (assoc curiosity :key-order order') (set order'))))))

(defn count-novelty
  "UCB/count novelty for key: beta*sqrt(log(1+N_total)/(1+N_key)), untried
  keys get max-bonus; decays with visits."
  [curiosity key]
  (let [n (long (get (:visits curiosity) key 0))
        total (long (:total-visits curiosity 0))
        beta (double (:beta curiosity 0.5))
        max-b (double (:max-bonus curiosity 1.0))]
    (if (zero? n)
      max-b
      (min max-b (* beta (Math/sqrt (/ (Math/log (+ 1.0 (double total)))
                                       (+ 1.0 (double n)))))))))

(defn observe-count [curiosity key]
  (-> curiosity
      (assoc-in [:visits key] (inc (long (get (:visits curiosity) key 0))))
      (update :total-visits (fn [v] (inc (long (or v 0)))))
      (update :step inc)
      (touch-and-bound key)))

(defn observe-prediction-error
  "Track EMA error per key and learning progress (negative change in error,
  i.e. improvement). Noise/constant high error yields no positive progress."
  [curiosity key err]
  (let [err (double err)
        _ (when-not (and (number? err) (== err err) (< (Math/abs err) Double/POSITIVE_INFINITY))
            (throw (ex-info "curiosity error must be finite" {:error err})))
        old (double (get (:errors curiosity) key err))
        rate (double (:progress-rate curiosity 0.1))
        new (+ (* (- 1.0 rate) old) (* rate err))
        progress (- old new)
        prev-p (double (get (:progress curiosity) key 0.0))
        p (+ (* (- 1.0 rate) prev-p) (* rate progress))]
    (-> curiosity
        (assoc-in [:errors key] new)
        (assoc-in [:progress key] p)
        (assoc :ema-error new)
        (update :step inc)
        (touch-and-bound key))))

(defn learning-progress-bonus
  "Bounded positive learning-progress bonus; zero when error is flat/rising."
  [curiosity key]
  (let [p (double (get (:progress curiosity) key 0.0))
        cap (double (:max-bonus curiosity 1.0))]
    (max 0.0 (min cap p))))

(defn intrinsic-bonus
  "Count novelty + learning-progress + optional uncertainty hook, clamped to
  max-bonus and gated below critical homeostatic drive (survival wins)."
  [curiosity key {:keys [drive uncertainty]}]
  (let [critical? (>= (double (or drive 0.0))
                      (double (:critical-drive curiosity 0.75)))
        raw (+ (count-novelty curiosity key)
               (learning-progress-bonus curiosity key)
               (* (double (:uncertainty-weight curiosity 0.0))
                  (double (or uncertainty 0.0))))
        capped (min (double (:max-bonus curiosity 1.0)) (max 0.0 raw))]
    (if critical? 0.0 capped)))

(defn observation-key
  "Stable EDN-safe digest key for a canonical sensory observation's block
  SDRs, used as curiosity state/action key fallback when no grounded state ID
  is available."
  [raw]
  (when (seq (:block-order raw))
    (let [material (into {}
                         (for [bid (:block-order raw)]
                           [bid (vec (:sdr (get-in raw [:blocks bid] {})))]))]
      [:observation (canon/sha256 (canon/canonical-edn material))])))

(defn exploration-coverage
  "Nonparametric Good-Turing coverage (1 - f1/N) and bias-corrected Chao1
  unseen-state richness estimate (S_obs + f1*(f1-1)/(2*(f2+1))) computed from
  observed visit counts in `curiosity`. Estimates how much state probability
  mass has been seen and how many unseen keys likely remain."
  [{:keys [visits]}]
  (let [cnts (filter pos? (map long (vals visits)))
        n (long (reduce + 0 cnts))
        s-obs (count cnts)
        f1 (count (filter #(= 1 (long %)) cnts))
        f2 (count (filter #(= 2 (long %)) cnts))
        missing (if (pos? n) (/ (double f1) (double n)) 1.0)
        chao1 (+ (double s-obs) (/ (* (double f1) (double (max 0 (dec f1))))
                                   (* 2.0 (double (inc f2)))))]
    {:observed s-obs
     :total-visits n
     :f1 f1
     :f2 f2
     :good-turing-coverage (max 0.0 (- 1.0 missing))
     :missing-mass missing
     :chao1-richness chao1
     :estimated-unseen (max 0.0 (- chao1 (double s-obs)))}))

(defn snapshot [c] c)
(defn restore [snap] snap)
