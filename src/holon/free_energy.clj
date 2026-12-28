(ns holon.free-energy
  "The probability maths that perceiving, learning and deciding share.

  All of it is about one quantity, surprise: the -log p of what was sensed.
  Looking back, the best explanation is the one with which the world was least
  surprising. That is what the frames, the contexts and what is distilled from
  them are chosen by. Looking ahead, the best action is the one with which it
  is expected to be. Friston calls both free energy.

  Everything is in nats. Alternatives are given by their log weights, which
  need not add up to anything: log p, the log of a likelihood, or the negative
  cost of a plan.

  These are the plain versions. Where speed matters there are others on arrays
  (`numeric/softmax-region`, `efe-sweep`, `parts`), that are tested against
  these.")

(set! *unchecked-math* true)

;; ------------------------------------------------- one of several possibilities

(defn log-sum-exp
  "The log weight of one of several alternatives being true, whichever. Its
  negative is their free energy."
  [logs]
  (let [top (reduce max Double/NEGATIVE_INFINITY logs)]
    (if (or (= top Double/NEGATIVE_INFINITY) (= top Double/POSITIVE_INFINITY))
      top
      (+ (double top) (Math/log (reduce + 0.0 (map #(Math/exp (- (double %) (double top))) logs)))))))

(defn belief
  "How likely each of the alternatives is, a softmax."
  [logs]
  (let [top (double (reduce max (map double logs)))
        weights (mapv #(Math/exp (- (double %) top)) logs)
        total (double (reduce + 0.0 weights))]
    (mapv #(/ (double %) total) weights)))

(defn log-belief
  "The log of `belief`, also where that is too small to be told from zero."
  [logs]
  (let [total (double (log-sum-exp logs))] (mapv #(- (double %) total) logs)))

;; ------------------------------------------------------------------ uncertainty

(defn entropy
  "How uncertain a distribution is: the surprise that is to be expected."
  ^double [ps]
  (reduce (fn [acc p] (let [p (double p)] (if (pos? p) (- (double acc) (* p (Math/log p))) acc))) 0.0 ps))

(def impossible "The surprise of what can not happen, a large number for infinity." 1.0e12)

(defn divergence
  "KL(q || p), by how much more surprising things are to who believes `p` if
  they go by `q`. A caller that takes nothing for impossible has to give `p` a
  floor."
  ^double [q p]
  (reduce + 0.0 (map (fn [q p]
                       (let [q (double q) p (double p)]
                         (cond (<= q 0.0) 0.0 (<= p 0.0) impossible :else (* q (Math/log (/ q p))))))
                     q p)))

;; ------------------------------------------------------------------- experience

(defn- log-gamma
  "Stirling's series, right to 1e-9 from 8 on."
  ^double [^double x]
  (let [y (/ 1.0 (* x x))]
    (+ (* (- x 0.5) (Math/log x)) (- x) (/ (- (/ 1.0 12.0) (* y (- (/ 1.0 360.0) (/ y 1260.0)))) x))))

(defn rising
  "log of a (a+1) ... (a+n-1), also for counts that have faded to fractions. Nothing can have come less often than never."
  ^double [^double a ^double n]
  (when (< n -1.0e-6) (throw (ex-info "What came less often than never has no evidence" {:alpha a :count n})))
  (let [whole (long n) part (- n whole) few (min whole 8)
        start (loop [i 0 acc (if (pos? part) (* part (Math/log (+ a whole))) 0.0)]
                (if (< i few) (recur (inc i) (+ acc (Math/log (+ a i)))) acc))]
    (if (< few whole) (+ start (- (log-gamma (+ a whole)) (log-gamma (+ a few)))) start)))

(defn log-evidence
  "Log probability of having seen these `counts`, to who did not know the rates
  but held a Dirichlet prior, `alphas`. Two explanations are compared by the
  difference, and one that is too detailed loses by itself."
  ^double [counts alphas]
  (- (double (reduce + 0.0 (map #(rising (double %1) (double %2)) alphas counts)))
     (rising (double (reduce + 0.0 alphas)) (double (reduce + 0.0 counts)))))

(defn log-evidence-of
  "`log-evidence` of what came `c` of `n` times, to who had seen it come `a`
  times and stay away `b` times."
  ^double [^double c ^double n ^double a ^double b]
  (- (+ (rising a c) (rising b (- n c))) (rising (+ a b) n)))

(defn log-evidence-alike
  "`log-evidence` if all `kinds` of results have the same `alpha`. Those that
  never happened need not be given."
  ^double [counts ^double alpha ^long kinds]
  (- (double (reduce + 0.0 (map #(rising alpha (double %)) counts)))
     (rising (* alpha (double kinds)) (double (reduce + 0.0 counts)))))

(defn- digamma ^double [^double x]
  (loop [v x acc 0.0]
    (if (< v 8.0)
      (recur (+ v 1.0) (- acc (/ 1.0 v)))
      (let [iv (/ 1.0 v)
            iv2 (* iv iv)]
        (+ acc (- (Math/log v) (* 0.5 iv) (* (/ 1.0 12.0) iv2))
           (* (/ 1.0 120.0) iv2 iv2)
           (- (* (/ 1.0 252.0) iv2 iv2 iv2)))))))

(defn to-learn
  "What one more draw is expected to teach of the rates, to who had seen so many of each, prior
  included, and all of them more than none: `groups` of values with the same count, [[count how-many]
  ..]. That is how uncertain the draw is, less how uncertain it would be to who knew the rates. So
  what is left to chance teaches less and less.

  With `before` that is what the one after so many more draws teaches, on average over all that these may
  show. They tell of it as well, and by that much less is left to learn from it."
  (^double [groups]
   (let [total (double (reduce (fn [acc [a n]] (+ (double acc) (* (double a) (double n)))) 0.0 groups))
         psi-total (digamma (+ total 1.0))]
     (max 0.0 (double (reduce (fn [acc [a n]]
                                (let [a (double a) q (/ a total)]
                                  (+ (double acc)
                                     (* (double n) q (- (digamma (+ a 1.0)) psi-total (Math/log q))))))
                              0.0 groups)))))
  (^double [groups before]
   (let [before (long before)
         total (double (reduce (fn [acc [a n]] (+ (double acc) (* (double a) (double n)))) 0.0 groups))
         surprise (fn ^double [^double p] (if (pos? p) (- (* p (Math/log p))) 0.0))
         all (rising total before)
         open (fn ^double [^double a]
                (let [others (- total a)]
                  (if (pos? others)
                    ;; how likely it `came` so often by then, each time by the one before
                    (loop [came 0
                           nats (rising others before)
                           acc 0.0]
                      (let [acc (+ acc (* (Math/exp (- nats all)) (double (surprise (/ (+ a came) (+ total before))))))]
                        (if (= came before)
                          acc
                          (recur (inc came)
                                 (+ nats (Math/log (/ (* (- before came) (+ a came)) (* (inc came) (+ others (- before came 1.0))))))
                                 acc))))
                    0.0)))]
     (max 0.0 (- (to-learn groups)
                 (double (reduce (fn [acc [a n]]
                                   (+ (double acc) (* (double n) (- (double (surprise (/ (double a) total))) (double (open a))))))
                                 0.0 groups)))))))
