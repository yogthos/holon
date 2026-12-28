(ns holon.region.decision
  "Generic region decision head: C0 inert/online option-value bookkeeping
  container only. EFE planning, decision-head EFE updates and proposal
  combination live in holon.agent.decision."
  (:require [holon.region.schema :as schema]))

(defn head-confidence
  "How sure a choice between `option-values` is after `visits`: lead/(1+lead) *
  visits/(1+visits), the lead being that of the best over the second best. With
  less than two values there is none."
  [option-values visits]
  (let [lead (loop [vs (seq option-values) best Double/NEGATIVE_INFINITY second-best Double/NEGATIVE_INFINITY]
               (cond (nil? vs) (if (> second-best Double/NEGATIVE_INFINITY) (- best second-best) 0.0)
                     (> (double (first vs)) best) (recur (next vs) (double (first vs)) best)
                     :else (recur (next vs) best (Math/max second-best (double (first vs))))))
        visits (double visits)]
    (* (/ lead (+ 1.0 lead)) (/ visits (+ 1.0 visits)))))

(defn make-head
  ([] (make-head {}))
  ([{:keys [option-values visits confidence schema last-event]
     :or {option-values [0.0 0.0] visits 0}}]
   (let [sch (or schema schema/decision-schema)
         conf (if (some? confidence) (double confidence)
                  (head-confidence option-values visits))]
     {:schema-version schema/schema-version
      :schema sch
      :schema-hash (schema/digest sch)
      :option-values (mapv double option-values)
      :visits (long visits)
      :confidence (double conf)
      :last-event (or last-event 0)
      :archived? false})))

(def default-learning-rate 0.1)

(defn observe-values
  "Online EMA update of option values toward `targets` (same length):
  v_i' = (1-lr) v_i + lr target_i. Advances visits and last-event, and
  recomputes confidence from the updated values. Archived heads are returned
  unchanged. Schema and keys are preserved."
  ([head targets t] (observe-values head targets t default-learning-rate))
  ([head targets t lr]
   (when-not (and (number? lr) (<= 0.0 (double lr) 1.0))
     (throw (ex-info "decision learning rate must be in [0,1]" {:lr lr})))
   (let [ov (:option-values head)
         targets (if (vector? targets) targets (vec targets))
         n (count ov)]
     (when-not (= n (count targets))
       (throw (ex-info "decision targets must be finite and match option values"
                       {:option-values ov :targets targets})))
     (if (:archived? head)
       head
       (let [r (double lr)
             omr (- 1.0 r)
             nv (if (== n 2)
                  (let [t0 (nth targets 0) t1 (nth targets 1)]
                    (when-not (and (number? t0) (number? t1)
                                   (== (double t0) (double t0))
                                   (== (double t1) (double t1))
                                   (< (Math/abs (double t0)) Double/POSITIVE_INFINITY)
                                   (< (Math/abs (double t1)) Double/POSITIVE_INFINITY))
                      (throw (ex-info "decision targets must be finite"
                                      {:targets targets})))
                    [(+ (* omr (double (nth ov 0))) (* r (double t0)))
                     (+ (* omr (double (nth ov 1))) (* r (double t1)))])
                  (loop [i 0 out []]
                    (if (< i n)
                      (let [tv (nth targets i)]
                        (when-not (and (number? tv)
                                       (== (double tv) (double tv))
                                       (< (Math/abs (double tv)) Double/POSITIVE_INFINITY))
                          (throw (ex-info "decision targets must be finite"
                                          {:targets targets})))
                        (recur (inc i)
                               (conj out (+ (* omr (double (nth ov i)))
                                            (* r (double tv))))))
                      out)))
             visits (inc (long (:visits head 0)))
             t (long t)
             conf (head-confidence nv visits)]
         (if (= 8 (count head))
           {:schema-version (:schema-version head)
            :schema (:schema head)
            :schema-hash (:schema-hash head)
            :option-values nv
            :visits visits
            :confidence (double conf)
            :last-event t
            :archived? (:archived? head)}
           (assoc head :option-values nv :visits visits
                  :confidence (double conf) :last-event t)))))))

(defn- channel-head-confidence [values visits]
  (head-confidence values visits))

(defn observe-channel-values
  "Update the separate 2-slot channel-surprise evidence vector
  :channel-values without touching per-action :option-values. Advances
  visits/last-event and confidence from the channel-value margin."
  ([head expected t] (observe-channel-values head expected t default-learning-rate))
  ([head expected t lr]
   (when-not (and (number? lr) (<= 0.0 (double lr) 1.0))
     (throw (ex-info "decision learning rate must be in [0,1]" {:lr lr})))
   (if (:archived? head)
     head
     (let [targets [(double expected) (- 1.0 (double expected))]
           old (or (:channel-values head) [0.0 0.0])
           r (double lr)
           omr (- 1.0 r)
           nv (mapv (fn [i]
                      (let [o (double (nth old i 0.0))
                            tv (double (nth targets i 0.0))]
                        (+ (* omr o) (* r tv))))
                    (range 2))
           visits (inc (long (:visits head 0)))
           t (long t)
           conf (channel-head-confidence nv visits)]
       (assoc head
              :channel-values nv
              :visits visits
              :confidence (double conf)
              :last-event t)))))

(defn observe-option-value
  "Per-action option-value update: writes `value` into option slot `option`
  (growing :option-values with zeros when option index >= current length),
  advances visits/last-event and confidence. Unlike channel-surprise evidence,
  action option indices >= 2 are retained. Archived heads unchanged."
  ([head option value t] (observe-option-value head option value t default-learning-rate))
  ([head option value t lr]
   (when-not (and (integer? option) (>= (long option) 0))
     (throw (ex-info "decision option index must be non-negative integer"
                     {:option option})))
   (when-not (and (number? value) (== (double value) (double value))
                  (< (Math/abs (double value)) Double/POSITIVE_INFINITY))
     (throw (ex-info "decision option value must be finite" {:value value})))
   (when-not (and (number? lr) (<= 0.0 (double lr) 1.0))
     (throw (ex-info "decision learning rate must be in [0,1]" {:lr lr})))
   (if (:archived? head)
     head
     (let [opt (int option)
           ov (vec (:option-values head [0.0 0.0]))
           ov (if (< opt (count ov))
                ov
                (into ov (repeat (- (inc opt) (count ov)) 0.0)))
           old (double (nth ov opt 0.0))
           r (double lr)
           nv (assoc ov opt (+ (* (- 1.0 r) old) (* r (double value))))
           visits (inc (long (:visits head 0)))
           t (long t)
           conf (if (>= (count nv) 2)
                  (head-confidence nv visits)
                  (channel-head-confidence nv visits))]
       (assoc head
              :option-values nv
              :visits visits
              :confidence (double conf)
              :last-event t)))))

(defn inert-advance
  "Frozen C0 inert bookkeeping update: visits++, confidence from stored option
  values and visits (arbitrary slot count), last-event; option values
  unchanged."
  [head t]
  (let [ov (:option-values head)
        visits (inc (long (:visits head 0)))
        conf (head-confidence ov visits)
        t (long t)]
    (if (= 8 (count head))
      {:schema-version (:schema-version head)
       :schema (:schema head)
       :schema-hash (:schema-hash head)
       :option-values (:option-values head)
       :visits visits
       :confidence conf
       :last-event t
       :archived? (:archived? head)}
      (assoc head :visits visits :confidence conf :last-event t))))

(defn compatible? [a b]
  (and (= (schema/digest (:schema a)) (schema/digest (:schema b)))
       (schema/full-equal? (:schema a) (:schema b))))

(defn combine-heads
  "Merge two compatible heads by effective-visit-weighted average of option
  values and confidence; visits sum. Returns [head' status]."
  [a b]
  (if-not (compatible? a b)
    [nil :incompatible]
    (let [na (double (:visits a 0)) nb (double (:visits b 0))
          n (+ na nb)
          va (vec (:option-values a))
          vb (vec (:option-values b))
          nslots (max (count va) (count vb))]
      [(if (zero? n)
         a
         (let [v (mapv (fn [i]
                         (/ (+ (* na (double (nth va i 0.0)))
                               (* nb (double (nth vb i 0.0)))) n))
                       (range nslots))
               conf (/ (+ (* na (double (:confidence a 0.0)))
                          (* nb (double (:confidence b 0.0)))) n)]
           (assoc a :option-values v :confidence conf :visits (long n))))
       :combined])))

(defn archive-head [head] (assoc head :archived? true))
(defn checkpoint-value [head] head)
