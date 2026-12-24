(ns holon.region.calibration
  "Operational calibrators, metrics, cold-start/backoff, interval/PIT helpers,
  CUSUM regimes, and benchmark channel calibration updates."
  (:require [holon.free-energy :as fe]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def eps 1e-15)
(def min-samples 50)
(def cal-window 500)
(def cal-bins 10)
(def tail-min-samples 100)
(def readout-min-samples 100)

;; --- generic metrics --------------------------------------------------------

(defn log-score ^double [p y]
  (let [p (min (- 1.0 eps) (max eps (double p)))]
    (Math/log (if (= 1 (long y)) p (- 1.0 p)))))

(defn brier-score ^double [p y]
  (let [d (- (double p) (double y))] (* d d)))

(defn ece10
  "Equal-count 10-bin ECE: sort by (p, original index), first rem bins get
  base+1; sum (n_b/N)*|mean(y)-mean(p)|."
  [ps ys]
  (let [n (count ps)]
    (if (zero? n)
      0.0
      (let [idx (vec (sort-by (fn [i] [(double (nth ps i)) i]) (range n)))
            base (quot n 10) rem (mod n 10)]
        (loop [b 0 pos 0 ece 0.0]
          (if (< b 10)
            (let [sz (+ base (if (< b rem) 1 0))
                  ids (subvec idx pos (min n (+ pos sz)))
                  pos' (+ pos sz)]
              (if (empty? ids)
                (recur (inc b) pos' ece)
                (let [mp (/ (reduce + 0.0 (map #(double (nth ps %)) ids)) (double sz))
                      my (/ (reduce + 0.0 (map #(double (nth ys %)) ids)) (double sz))
                      ece' (+ ece (* (/ (double sz) (double n)) (Math/abs (- my mp))))]
                  (recur (inc b) pos' ece'))))
            ece))))))

(defn pit-midrank
  "Mid-rank PIT F(y-1)+0.5*p(y) given CDF before y and pmf at y."
  [f-prev p-y]
  (+ (double f-prev) (* 0.5 (double p-y))))

(defn pit-bin [p]
  (min 9 (long (Math/floor (* 10.0 (min 1.0 (max 0.0 (double p))))))))

(defn pit-bin-masses [pits]
  (let [n (count pits)
        bins (vec (repeat 10 0))]
    (if (zero? n)
      (vec (repeat 10 0.0))
      (let [fl (reduce (fn [b p] (update b (pit-bin p) inc)) bins pits)]
        (mapv #(/ (double %) (double n)) fl)))))

(defn percentile-index [p n]
  (long (Math/floor (* (double p) (double (dec n))))))

(defn paired-bootstrap
  "Bootstrap mean of paired differences using holon.rng. Returns
  {:lower :upper :mean :reps} at 95% percentile indices floor(p*(n-1))."
  ([diffs] (paired-bootstrap diffs 20261217 10000))
  ([diffs seed reps]
   (let [diffs (vec (map double diffs))
         n (count diffs)]
     (if (zero? n)
       {:lower 0.0 :upper 0.0 :mean 0.0 :reps (long reps)}
       (let [r (rng/make-rng (long seed))
             means (loop [i 0 acc (transient [])]
                     (if (< i (long reps))
                       (let [sum (loop [j 0 s 0.0]
                                   (if (< j n)
                                     (let [idx (mod (bit-and (rng/next-long! r) 0x7fffffff) n)]
                                       (recur (inc j) (+ s (double (nth diffs idx)))))
                                     s))]
                         (recur (inc i) (conj! acc (/ sum (double n)))))
                       (persistent! acc)))
             sorted (vec (sort means))
             li (percentile-index 0.025 (count sorted))
             ui (percentile-index 0.975 (count sorted))]
         {:lower (double (nth sorted li))
          :upper (double (nth sorted ui))
          :mean (/ (reduce + 0.0 means) (double reps))
          :reps (long reps)})))))

(defn signal
  "Construct a generic CalibratedSignal map with all contract base fields."
  [{:keys [id source-kind channel-id source-id epoch event-index kind value
           distribution mean variance precision precision-norm calibrated?
           n-samples calibration-method calibration-metrics regime provenance]}]
  {:id id :source-kind source-kind :channel-id channel-id :source-id source-id
   :epoch (or epoch 0) :event-index (or event-index 0) :kind kind :value value
   :distribution distribution :mean mean :variance variance :precision precision
   :precision-norm (max 0.0 (min 1.0 (double (or precision-norm 0.0))))
   :calibrated? (boolean calibrated?) :n-samples (long (or n-samples 0))
   :calibration-method calibration-method
   :calibration-metrics (or calibration-metrics {})
   :regime (or regime {:flag :stable :probability 1.0})
   :provenance (or provenance {})})

;; --- generic Beta helper ----------------------------------------------------

(defn beta-predict
  "Posterior mean for Beta(1,1) counts [successes failures], neutral 0.5 until n>=min."
  [[s f] min-n]
  (let [n (+ (long s) (long f))]
    (if (>= n (long (or min-n min-samples)))
      (/ (+ (long s) 1.0) (+ n 2.0))
      0.5)))

(defn beta-update [[s f] y]
  (if (= 1 (long y)) [(inc (long s)) (long f)] [(long s) (inc (long f))]))

(defn beta-calibrated? [[s f] min-n]
  (>= (+ (long s) (long f)) (long (or min-n min-samples))))

;; --- predicted-feature calibrator (raw-score bins, hierarchical Beta) ------

(defn make-predicted-calibrator
  ([] (make-predicted-calibrator {}))
  ([{:keys [bins min-samples channel-id]
     :or {bins 10 min-samples 50 channel-id :default}}]
   {:bins (long bins) :min (long min-samples) :channel-id channel-id
    :ctx {} :channel {} :global {}}))

(defn raw-bin [p bins]
  (min (dec (long bins)) (long (Math/floor (* (double p) (double bins))))))

(defn predicted-predict
  [{:keys [ctx channel global bins min channel-id] :as cal}
   {:keys [context channel-id p-raw]}]
  (let [b (raw-bin p-raw bins)
        ch (or channel-id (:channel-id cal channel-id))
        sc (get ctx [context b])
        n (if sc (+ (long (first sc)) (long (second sc))) 0)]
    (cond
      (>= n (long min))
      {:p (/ (+ (long (first sc)) 1.0) (+ n 2.0)) :calibrated? true :abstain? false
       :scope :context :bin b}
      (let [sc2 (get channel [ch b])
            n2 (if sc2 (+ (long (first sc2)) (long (second sc2))) 0)]
        (>= n2 (long min)))
      (let [sc2 (get channel [ch b])]
        {:p (/ (+ (long (first sc2)) 1.0) (+ (long (first sc2)) (long (second sc2)) 2.0))
         :calibrated? true :abstain? false :scope :channel :bin b})
      (let [sc3 (get global b)
            n3 (if sc3 (+ (long (first sc3)) (long (second sc3))) 0)]
        (>= n3 (long min)))
      (let [sc3 (get global b)]
        {:p (/ (+ (long (first sc3)) 1.0) (+ (long (first sc3)) (long (second sc3)) 2.0))
         :calibrated? true :abstain? false :scope :global :bin b})
      :else {:p 0.5 :calibrated? false :abstain? true :scope :none :bin b})))

(defn predicted-update
  [{:keys [ctx channel global bins channel-id] :as cal}
   {:keys [context channel-id p-raw]} y]
  (let [b (raw-bin p-raw bins)
        ch (or channel-id (:channel-id cal channel-id))
        up (fn [m k] (update m k (fn [v] (beta-update (or v [0 0]) y))))]
    (-> cal
        (update :ctx #(up % [context b]))
        (update :channel #(up % [ch b]))
        (update :global #(up % b)))))

;; --- burst-miss fixed-edge rolling calibrator ------------------------------

(defn quantile-edges
  "Fixed 9 internal edges from sorted first n raw scores; e_i=sv[floor(i*n/10)]."
  [xs]
  (let [sv (vec (sort (map double xs))) n (count sv)]
    (mapv (fn [i] (double (nth sv (quot (* (long i) (long n)) 10)))) (range 1 10))))

(defn bin-with-edges [edges x]
  (let [x (double x)]
    (loop [i 0 c 0]
      (if (< i (count edges))
        (recur (inc i) (if (<= (double (nth edges i)) x) (inc c) c))
        c))))

(defn make-burst-calibrator []
  {:phase :warmup :samples [] :edges nil :ring [] :pos 0
   :counts (vec (repeat 10 [0 0])) :min 50})

(defn burst-edges-of [cal] (:edges cal))

(defn burst-warmup-complete [cal]
  (let [xs (mapv first (:samples cal))
        ys (mapv second (:samples cal))
        edges (quantile-edges xs)
        pairs (mapv (fn [x y] [(bin-with-edges edges x) (long y)]) xs ys)
        counts (reduce (fn [cs [b y]]
                         (update cs b (fn [[s f]] (if (= 1 y) [(inc s) f] [s (inc f)]))))
                       (vec (repeat 10 [0 0])) pairs)]
    (-> cal
        (assoc :phase :active :edges edges :ring pairs :pos 0 :counts counts
               :samples []))))

(defn burst-step
  "Process one event (raw score x, outcome y) in order. Returns
  [cal' {:p p :calibrated? bool :abstain? bool :bin b}]. Predict before update;
  warmup events 1..500 return abstain/neutral and build the fixed edges."
  [cal x y]
  (if (= :warmup (:phase cal))
    (let [samples (conj (:samples cal) [(double x) (long y)])
          cal1 (assoc cal :samples samples)]
      (if (>= (count samples) 500)
        [(burst-warmup-complete cal1)
         {:p 0.5 :calibrated? false :abstain? true :bin nil :phase :warmup}]
        [cal1 {:p 0.5 :calibrated? false :abstain? true :bin nil :phase :warmup}]))
    (let [edges (:edges cal)
          b (bin-with-edges edges x)
          [s f] (nth (:counts cal) b)
          p (/ (+ (long s) 1.0) (+ (long s) (long f) 2.0))
          pos (long (:pos cal))
          old (nth (:ring cal) pos)
          [ob oy] old
          counts1 (update (:counts cal) ob
                         (fn [[ss ff]] (if (= 1 (long oy)) [(dec ss) ff] [ss (dec ff)])))
          counts2 (update counts1 b
                          (fn [[ss ff]] (if (= 1 (long y)) [(inc ss) ff] [ss (inc ff)])))
          ring1 (assoc (:ring cal) pos [b (long y)])
          pos1 (mod (inc pos) 500)]
      [(assoc cal :counts counts2 :ring ring1 :pos pos1)
       {:p p :calibrated? true :abstain? false :bin b :phase :active}])))

;; --- anomaly adaptive rolling tail -----------------------------------------

(defn make-anomaly-calibrator
  ([] (make-anomaly-calibrator {}))
  ([{:keys [min-samples window] :or {min-samples 100 window 500}}]
   {:min (long min-samples) :max-window (long window)
    :recent (double-array 0) :sorted (double-array 0) :history 0}))

(defn- lower-bound-arr ^long [^doubles v ^double x]
  (loop [lo 0 hi (alength v)]
    (if (< lo hi)
      (let [mid (quot (+ lo hi) 2)]
        (if (< (aget v mid) x)
          (recur (inc mid) hi)
          (recur lo mid)))
      lo)))

(defn- find-equal-arr ^long [^doubles v ^double x]
  (let [n (alength v)
        i (lower-bound-arr v x)]
    (if (and (< i n) (= (aget v i) x))
      i
      (loop [k 0]
        (if (< k n)
          (if (= (aget v k) x) k (recur (inc k)))
          -1)))))

(defn anomaly-predict
  [{:keys [max-window sorted history] :as cal} r]
  (let [n (min (long max-window) (long history))
        arr ^doubles sorted]
    (if (< (long history) (long (get cal :min 100)))
      {:calibrated? false :abstain? true :p-tail nil :anomaly-pvalue nil
       :anomaly-log-likelihood nil :anomaly-score nil :n-history history}
      (let [cnt (- (alength arr) (lower-bound-arr arr (double r)))
            p (/ (+ (long cnt) 1.0) (+ (long n) 2.0))
            lp (Math/log p)]
        {:calibrated? true :abstain? false :p-tail p :anomaly-pvalue p
         :anomaly-log-likelihood lp :anomaly-score (- lp) :n-history history}))))

(defn anomaly-observe
  [{:keys [max-window recent sorted history] :as cal} r]
  (let [r (double r)
        mw (long max-window)
        rc ^doubles recent
        sa ^doubles sorted
        rn (alength rc)
        sn (alength sa)
        full? (>= rn mw)
        old (when full? (aget rc 0))
        new-n (if full? mw (inc rn))
        recent1 (double-array new-n)]
    (if full?
      (do (when (> mw 1)
            (System/arraycopy rc 1 recent1 0 (dec mw)))
          (aset recent1 (dec new-n) r))
      (do (when (pos? rn)
            (System/arraycopy rc 0 recent1 0 rn))
          (aset recent1 rn r)))
    (let [sa0 (if full?
                (let [idx (find-equal-arr sa old)
                      idx (if (neg? idx) 0 idx)
                      out (double-array (max 0 (dec sn)))]
                  (when (> idx 0)
                    (System/arraycopy sa 0 out 0 idx))
                  (when (> sn (inc idx))
                    (System/arraycopy sa (inc idx) out idx (- sn idx 1)))
                  out)
                sa)
          sn0 (alength ^doubles sa0)
          ins (lower-bound-arr sa0 r)
          sorted1 (double-array (inc sn0))]
      (when (> ins 0)
        (System/arraycopy ^doubles sa0 0 sorted1 0 ins))
      (aset sorted1 ins r)
      (when (> sn0 ins)
        (System/arraycopy ^doubles sa0 ins sorted1 (inc ins) (- sn0 ins)))
      (assoc cal :recent recent1 :sorted sorted1 :history (inc (long history))))))

(defn anomaly-step [cal r]
  (let [pred (anomaly-predict cal r)]
    [(anomaly-observe cal r) pred]))

;; --- readout Dirichlet + grid temperature ----------------------------------

(def readout-grid
  (vec (for [i (range 51)] (double (+ 0.50 (* 0.05 (double i)))))))

(defn temp-dist [raw T]
  (fe/belief (mapv #(/ (Math/log (max (double %) 1e-300)) (double T)) raw)))

(defn readout-fit-T
  "Fit scalar temperature on history of [raw-vector y] pairs by log-loss;
  grid ascending, strict improvement so ties choose smallest T."
  [history]
  (let [buf (vec history)]
    (if (empty? buf)
      1.0
      (loop [T (first readout-grid) restT (rest readout-grid)
             bestT (first readout-grid)
             bestLoss (reduce (fn [l [raw y]]
                                (- l (Math/log (max (double (nth (temp-dist raw (first readout-grid)) (long y))) 1e-300))))
                              0.0 buf)]
        (if-let [T (first restT)]
          (let [loss (reduce (fn [l [raw y]]
                               (- l (Math/log (max (double (nth (temp-dist raw T) (long y))) 1e-300))))
                             0.0 buf)]
            (if (< loss bestLoss)
              (recur T (rest restT) T loss)
              (recur T (rest restT) bestT bestLoss)))
          bestT)))))

(defn make-readout-calibrator
  ([] (make-readout-calibrator {}))
  ([{:keys [K min-samples channel-id] :or {K 2 min-samples 100 channel-id :ch-readout}}]
   {:K (long K) :min (long min-samples) :channel-id channel-id
    :grid readout-grid :T 1.0
    :ctx {} :channel {:counts (vec (repeat (long K) 0)) :total 0}
    :global {:counts (vec (repeat (long K) 0)) :total 0}
    :history []}))

(defn- add-count [scope y K]
  (-> scope
      (update-in [:counts (long y)] inc)
      (update :total inc)))

(defn- scope-q [scope K]
  (let [cs (:counts scope) n (long (or (:total scope) 0))]
    (mapv #(/ (+ (double %) 1.0) (+ (double n) (double K))) cs)))

(defn readout-predict
  [{:keys [K ctx channel global T min] :as cal} {:keys [context raw]}]
  (let [cscope (get ctx context)
        cn (long (or (:total cscope) 0))]
    (if (and (>= cn (long min)) (>= (long (:total channel 0)) 0))
      (let [q (scope-q cscope K)
            pT (temp-dist raw T)
            pool (mapv * q pT)
            s (reduce + 0.0 pool)
            pc (mapv #(/ (double %) s) pool)]
        {:p-cal pc :p-t pT :q q :T T :calibrated? true :abstain? false :scope :context})
      (if (>= (long (:total channel 0)) (long min))
        (let [q (scope-q channel K)
              pT (temp-dist raw T)
              pool (mapv * q pT)
              s (reduce + 0.0 pool)
              pc (mapv #(/ (double %) s) pool)]
          {:p-cal pc :p-t pT :q q :T T :calibrated? true :abstain? false :scope :channel})
        (if (>= (long (:total global 0)) (long min))
          (let [q (scope-q global K)
                pT (temp-dist raw T)
                pool (mapv * q pT)
                s (reduce + 0.0 pool)
                pc (mapv #(/ (double %) s) pool)]
            {:p-cal pc :p-t pT :q q :T T :calibrated? true :abstain? false :scope :global})
          (let [q (if (pos? (long (:total global 0)))
                    (scope-q global K)
                    (vec (repeat K (/ 1.0 (double K)))))
                pT (temp-dist raw T)]
            {:p-cal q :p-t pT :q q :T T :calibrated? false :abstain? true :scope :none}))))))

(defn readout-observe
  [{:keys [K ctx channel global history] :as cal} {:keys [context raw outcome t]}]
  (let [K (long K)
        ctx1 (update ctx context #(add-count (or % {:counts (vec (repeat K 0)) :total 0}) outcome K))
        channel1 (add-count channel outcome K)
        global1 (add-count global outcome K)
        hist1 (let [h (conj history [raw outcome])]
                (if (> (count h) 500) (subvec h (- (count h) 500)) h))]
    (assoc cal :ctx ctx1 :channel channel1 :global global1 :history hist1)))

(defn readout-step
  "One prequential trial at event t. Refits T before prediction at block starts
  t=501,1001,... using the previous 500 history events. Returns
  [cal' prediction]."
  [cal {:keys [t context raw outcome]}]
  (let [cal0 (if (and (>= (long t) 501) (zero? (mod (- (long t) 501) 500)))
               (assoc cal :T (readout-fit-T (:history cal)))
               cal)
        pred (readout-predict cal0 {:context context :raw raw})
        cal1 (readout-observe cal0 {:context context :raw raw :outcome outcome :t t})]
    [cal1 pred]))

(defn credible-set-members
  "Randomized boundary top-mass credible set for nominal c with uniform u."
  [p c u]
  (let [K (count p)
        order (vec (sort-by (fn [i] [(- (double (nth p i))) i]) (range K)))]
    (loop [j 0 cum 0.0]
      (if (>= j K)
        (set order)
        (let [idx (nth order j)
              q (double (nth p idx))
              cum2 (+ cum q)]
          (if (>= cum2 (- (double c) 1e-15))
            (let [lam (max 0.0 (min 1.0 (/ (- (double c) cum) (max q 1e-300))))
                  base (set (subvec order 0 j))]
              (if (< (double u) lam) (conj base idx) base))
            (recur (inc j) cum2)))))))

;; --- interval / PIT / precision helpers ------------------------------------

(def interval-exposure 50.0)
(def interval-K 16)

(defn nb-pmf ^double [k E]
  (let [q (/ (double E) (+ 1.0 (double E)))]
    (* (/ 1.0 (+ 1.0 (double E))) (Math/pow q (double k)))))

(defn nb-cdf ^double [k E]
  (if (< (long k) 0)
    0.0
    (let [q (/ (double E) (+ 1.0 (double E)))]
      (- 1.0 (Math/pow q (double (inc (long k))))))))

(defn nb-quantile ^long [tail-prob E]
  (if (<= (double tail-prob) 0.0)
    0
    (let [q (/ (double E) (+ 1.0 (double E)))
          k (long (Math/ceil (- (/ (Math/log (- 1.0 (double tail-prob)))
                                   (Math/log q))
                                1.0)))
          k (max 0 k)]
      (loop [k k]
        (if (< (nb-cdf k E) (double tail-prob))
          (recur (inc k))
          k)))))

(defn central-discrete-interval [c E]
  [(nb-quantile (/ (- 1.0 (double c)) 2.0) E)
   (nb-quantile (- 1.0 (/ (- 1.0 (double c)) 2.0)) E)])

(defn pit-midrank-nb [y E]
  (pit-midrank (nb-cdf (dec (long y)) E) (nb-pmf y E)))

(defn precision-norm
  "clamp(1 - H(Q)/ln K, 0, 1); K<=1 -> 1.0."
  [Q K]
  (if (<= (long K) 1)
    1.0
    (let [Q (vec (map double Q))
          H (- (reduce + 0.0 (for [q Q :when (> q 0.0)] (* q (Math/log q)))))]
      (max 0.0 (min 1.0 (- 1.0 (/ H (Math/log (double K)))))))))

(defn count-support-probabilities
  "K=16 declared count bins: 0..14 singleton, 15+ tail."
  [E]
  (let [E (double E)]
    (conj (mapv #(nb-pmf % E) (range 15))
          (- 1.0 (nb-cdf 14 E)))))

;; --- CUSUM regime ----------------------------------------------------------

(def cusum-k 0.5)
(def cusum-h 5.0)

(defn make-cusum [] {:cp 0.0 :cn 0.0 :n 0 :alarms [] :last-alarm nil})

(defn cusum-step
  "Two-sided CUSUM with drift .5 threshold 5; reset alarmed side only.
  Records alarm history and clears last-alarm on non-alarm events."
  [{:keys [cp cn n alarms] :as st} r]
  (let [r (double r)
        cp1 (max 0.0 (+ (double cp) (- r cusum-k)))
        cn1 (max 0.0 (+ (double cn) (- (- r) cusum-k)))
        n1 (inc (long n))
        record-alarm (fn [side]
                       (conj (vec (or alarms []))
                             {:event n1 :side side :kind side}))]
    (cond
      (>= cp1 cusum-h)
      (assoc st :cp 0.0 :cn cn1 :n n1 :last-alarm :positive
             :alarms (record-alarm :positive))
      (>= cn1 cusum-h)
      (assoc st :cp cp1 :cn 0.0 :n n1 :last-alarm :negative
             :alarms (record-alarm :negative))
      :else (assoc st :cp cp1 :cn cn1 :n n1 :last-alarm nil))))

;; --- O(1) benchmark channel calibration update -----------------------------

(defn make-benchmark-channel-cal []
  {:n 0 :mean-ell (- (Math/log 4.0)) :var-ell 1.0
   :cusum-pos 0.0 :cusum-neg 0.0 :last-z 0.0 :regime :stable})

(defn- benchmark-cusum [st z]
  (let [cp (max 0.0 (+ (double (get st :cusum-pos 0.0)) (- (double z) 0.5)))
        cn (max 0.0 (+ (double (get st :cusum-neg 0.0)) (- (- (double z)) 0.5)))
        [cp cn regime]
        (cond
          (>= cp 5.0) [0.0 cn :shock]
          (>= cn 5.0) [cp 0.0 :shock]
          (> cp 1.0) [cp cn :rising]
          (> cn 1.0) [cp cn :falling]
          :else [cp cn :stable])]
    [cp cn regime]))

(defn benchmark-cat-ell-step
  "Categorical calibration update from precomputed outcome log-probability."
  [{:keys [mean-ell var-ell] :as st} ell]
  (let [ell (double ell)
        sd (Math/sqrt (max (double var-ell) 1e-12))
        z (/ (- ell (double mean-ell)) (max sd 1e-6))
        mean2 (+ (* 0.99 (double mean-ell)) (* 0.01 ell))
        d (- ell (double mean-ell))
        d2 (* d d)
        var2 (+ (* 0.99 (double var-ell)) (* 0.01 d2))
        cp0 (max 0.0 (+ (double (get st :cusum-pos 0.0)) (- z 0.5)))
        cn0 (max 0.0 (+ (double (get st :cusum-neg 0.0)) (- (- z) 0.5)))
        [cp cn regime]
        (cond
          (>= cp0 5.0) [0.0 cn0 :shock]
          (>= cn0 5.0) [cp0 0.0 :shock]
          (> cp0 1.0) [cp0 cn0 :rising]
          (> cn0 1.0) [cp0 cn0 :falling]
          :else [cp0 cn0 :stable])
        n (inc (long (:n st 0)))]
    (if (= 7 (count st))
      {:n n :mean-ell mean2 :var-ell var2
       :cusum-pos cp :cusum-neg cn :last-z z :regime regime}
      (assoc st :n n :mean-ell mean2 :var-ell var2
             :last-z z :cusum-pos cp :cusum-neg cn :regime regime))))

(defn benchmark-cat-step
  "Dirichlet predictive q before outcome; cat calibration update per C0 pre-reg."
  [st q outcome]
  (benchmark-cat-ell-step st (Math/log (max (double (nth q outcome)) 1e-300))))

(defn benchmark-count-step
  "Gamma-Poisson predictive mean/variance before outcome; z residual update."
  [{:keys [cusum-pos cusum-neg] :as st} mu variance outcome]
  (let [sd (Math/sqrt (max (double variance) 1e-9))
        z (/ (- (double outcome) (double mu)) (max sd 1e-9))
        cp0 (max 0.0 (+ (double (get st :cusum-pos 0.0)) (- z 0.5)))
        cn0 (max 0.0 (+ (double (get st :cusum-neg 0.0)) (- (- z) 0.5)))
        [cp cn regime]
        (cond
          (>= cp0 5.0) [0.0 cn0 :shock]
          (>= cn0 5.0) [cp0 0.0 :shock]
          (> cp0 1.0) [cp0 cn0 :rising]
          (> cn0 1.0) [cp0 cn0 :falling]
          :else [cp0 cn0 :stable])
        n (inc (long (:n st 0)))]
    (if (= 7 (count st))
      {:n n :mean-ell (:mean-ell st) :var-ell (:var-ell st)
       :cusum-pos cp :cusum-neg cn :last-z z :regime regime}
      (assoc st :n n :last-z z
             :cusum-pos cp :cusum-neg cn :regime regime))))
