(ns holon.agent.features
  "Feature space for the agent learner: named disjoint offset blocks,
  sparse union, and scalar encoding into a single sparse feature space.
  SDRs are sorted long-arrays as in holon.sdr."
  (:require [holon.encoders :as enc]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(defn make-space
  "Build a feature space from `blocks` in order. A block is
  {:id keyword :width n} for raw bits, or
  {:id keyword :kind :scalar :scalar {:min .. :max .. :w .. :buckets ..}}
  for a scalar encoder block. Returns {:n total-width :blocks {id block}}
  where each block carries its :offset and :width (and :encoder for scalar)."
  [blocks]
  (reduce
   (fn [{:keys [offset blocks] :as acc} b]
     (let [id (:id b)
           _ (when (nil? id)
               (throw (ex-info "feature block needs an :id" {:block b})))
           _ (when (contains? blocks id)
               (throw (ex-info "duplicate feature block id" {:id id})))
           kind (or (:kind b) :bits)
           blk (case kind
                 :bits
                 (let [w (long (:width b))]
                   (when-not (pos? w)
                     (throw (ex-info "bit block :width must be positive" {:block b})))
                   {:id id :kind :bits :offset (long offset) :width w})
                 :scalar
                 (let [e (enc/scalar-encoder (or (:scalar b) {}))]
                   {:id id :kind :scalar :offset (long offset)
                    :width (long (:n e)) :encoder e})
                 (throw (ex-info "unknown feature block kind" {:block b :kind kind})))]
       (-> acc
           (update :blocks assoc id (cond-> blk
                                       (:modality b) (assoc :modality (:modality b))
                                       (:change? b) (assoc :change? true)))
           (update :n + (:width blk))
           (update :offset + (:width blk)))))
   {:n 0 :offset 0 :blocks {}} blocks))

(defn lasting
  "Those of `features` that tell what is there, without those that tell what
  just changed. The latter depend on where the agent came from."
  [space features]
  (let [changes (filter :change? (vals (:blocks space)))]
    (if (empty? changes)
      (vec features)
      (vec (remove (fn [f] (some (fn [{:keys [offset width]}] (< -1 (- (long f) (long offset)) (long width)))
                                 changes))
                   features)))))

(defn- block [space id]
  (or (get (:blocks space) id)
      (throw (ex-info "unknown feature block" {:id id}))))

(defn encode-bits
  "Offset `bits` (indices within block `id`) into the space: validated,
  deduplicated, sorted long-array."
  [space id bits]
  (let [{:keys [offset width kind]} (block space id)]
    (when-not (= :bits kind)
      (throw (ex-info "encode-bits needs a bits block" {:id id :kind kind})))
    (when-not (every? #(and (integer? %) (<= 0 (long %) (dec (long width)))) bits)
      (throw (ex-info "bit outside feature block" {:id id :width width :bits (vec bits)})))
    (sdr/sdr (map #(+ (long offset) (long %)) bits))))

(defn encode-scalar
  "Encode scalar `value` through block `id`'s scalar encoder and offset it."
  [space id value]
  (let [{:keys [offset kind encoder]} (block space id)]
    (when-not (= :scalar kind)
      (throw (ex-info "encode-scalar needs a scalar block" {:id id :kind kind})))
    (let [^longs local ((:encode encoder) value)]
      (sdr/sdr (map #(+ (long offset) (long %)) local)))))

(defn union
  "Sorted union of any number of SDRs from this space (or any SDRs)."
  [sdrs]
  (sdr/union-many (vec sdrs)))
