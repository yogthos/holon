(ns holon.bench.s1c-c0-calibration
  "Frozen row 11b calibration generators and statistical evaluations."
  (:require [holon.free-energy :as fe]
            [holon.rng :as rng]
            [holon.region.calibration :as cal]))

(set! *unchecked-math* true)

(defn- logit [p] (Math/log (/ (double p) (- 1.0 (double p)))))
(defn- sigmoid [x]
  (if (>= x 0.0) (/ 1.0 (+ 1.0 (Math/exp (- x))))
      (let [e (Math/exp x)] (/ e (+ 1.0 e)))))

(defn- mean [xs] (/ (reduce + 0.0 xs) (double (count xs))))

(defn- flat-ece
  [probs ys]
  (let [ps (vec (mapcat identity probs))
        vs (vec (for [i (range (count probs))
                      j (range (count (nth probs i)))]
                  (if (= j (nth ys i)) 1 0)))]
    (cal/ece10 ps vs)))

(defn- top-ece [probs ys]
  (let [tops (mapv (fn [p] (reduce max p)) probs)
        correct (mapv (fn [p y]
                        (let [idx (first (sort-by (fn [i] [(- (double (nth p i))) i])
                                                  (range (count p))))]
                          (if (= idx y) 1 0)))
                      probs ys)]
    (cal/ece10 tops correct)))

(defn predicted-stream
  "Frozen predicted-feature stream metrics for one seed."
  [seed]
  (let [r (rng/make-rng seed)
        pctx [0.1 0.3 0.5 0.7 0.9]
        ctx-baseline (atom {})
        marg (atom [0 0])
        st (atom (cal/make-predicted-calibrator {:channel-id :default}))
        preds (atom []) ys (atom []) raws (atom [])
        ctxbs (atom []) mgbs (atom [])
        misses (atom 0) abst (atom 0)]
    (doseq [t (range 1 12001)]
      (let [c (mod t 5)
            s (Math/sin (* 2.0 Math/PI (/ (double t) 97.0)))
            ptrue (sigmoid (+ (* 0.7 (logit (nth pctx c))) (* 0.5 s)))
            y (if (< (rng/next-double! r) ptrue) 1 0)
            praw (min 0.99 (max 0.01 (sigmoid (+ (* 1.8 (logit ptrue)) 0.7))))
            avail (not (zero? (mod t 20)))]
        (if-not avail
          (swap! misses inc)
          (let [res (cal/predicted-predict @st {:context c :channel-id :default :p-raw praw})
                cb (or (get @ctx-baseline c) [0 0])
                pc (cal/beta-predict cb 50)
                pm (cal/beta-predict @marg 50)]
            (when (:abstain? res) (swap! abst inc))
            (swap! preds conj (:p res)) (swap! ys conj y) (swap! raws conj praw)
            (swap! ctxbs conj pc) (swap! mgbs conj pm)
            (swap! st cal/predicted-update {:context c :channel-id :default :p-raw praw} y)
            (swap! ctx-baseline update c #(cal/beta-update (or % [0 0]) y))
            (swap! marg #(cal/beta-update % y))))))
    (let [ps @preds ys @ys raws @raws cbs @ctxbs mbs @mgbs
          n (count ps)
          ls (fn [pred] (/ (reduce + (map cal/log-score pred ys)) (double n)))
          br (fn [pred] (/ (reduce + (map cal/brier-score pred ys)) (double n)))
          ece (cal/ece10 ps ys) rece (cal/ece10 raws ys)
          lsp (ls ps) lraw (ls raws) lctx (ls cbs) lm (ls mbs)
          brp (br ps) brraw (br raws) brctx (br cbs) brm (br mbs)
          dlog-raw (- lsp lraw) dlog-ctx (- lsp lctx) dlog-marg (- lsp lm)
          dbr-raw (- brraw brp) dbr-ctx (- brctx brp) dbr-marg (- brm brp)
          boot (fn [f] (cal/paired-bootstrap (mapv f [501 502 503])))]
      ;; bootstrap uses per-seed values in caller; here return per-seed diffs
      {:seed seed :n n :availability-misses @misses :cold-start-abstentions @abst
       :ece ece :raw-ece rece :log-score lsp :log-score-raw lraw
       :log-score-context lctx :log-score-marginal lm
       :brier brp :brier-raw brraw :brier-context brctx :brier-marginal brm
       :dlog-raw dlog-raw :dlog-context dlog-ctx :dlog-marginal dlog-marg
       :dbrier-raw dbr-raw :dbrier-context dbr-ctx :dbrier-marginal dbr-marg})))

(defn predicted-all []
  (let [rows (mapv predicted-stream [501 502 503])
        boot (fn [k] (cal/paired-bootstrap (mapv #(double (get % k)) rows)))]
    {:rows rows
     :bootstrap {:log-raw (boot :dlog-raw) :log-context (boot :dlog-context)
                 :log-marginal (boot :dlog-marginal)
                 :brier-raw (boot :dbrier-raw)
                 :brier-context (boot :dbrier-context)
                 :brier-marginal (boot :dbrier-marginal)}}))

(defn burst-stream [seed]
  (let [r (rng/make-rng seed)
        st (atom (cal/make-burst-calibrator))
        base (atom [0 0])
        preds (atom []) ys (atom []) bases (atom []) abst (atom 0)]
    (doseq [t (range 1 12001)]
      (let [x (- (* 6.0 (/ (double (mod (dec t) 600)) 599.0)) 3.0)
            ptrue (/ 1.0 (+ 1.0 (Math/exp (- (+ (* 1.2 x) 0.2)))))
            y (if (< (rng/next-double! r) ptrue) 1 0)
            [st' res] (cal/burst-step @st x y)
            pb (cal/beta-predict @base 50)]
        (reset! st st')
        (when (>= t 501)
          (swap! preds conj (:p res)) (swap! ys conj y) (swap! bases conj pb)
          (when (:abstain? res) (swap! abst inc)))
        (reset! base (cal/beta-update @base y))))
    (let [ps @preds ys @ys bs @bases n (count ys)
          ls (fn [pred] (/ (reduce + (map cal/log-score pred ys)) (double n)))
          br (fn [pred] (/ (reduce + (map cal/brier-score pred ys)) (double n)))
          ece (cal/ece10 ps ys) lsp (ls ps) lb (ls bs) brp (br ps) brb (br bs)]
      {:seed seed :n n :edges (vec (or (cal/burst-edges-of @st) []))
       :ece ece :log-score lsp :log-score-marginal lb :dlog (- lsp lb)
       :brier brp :brier-marginal brb :dbrier (- brb brp)
       :abstentions @abst})))

(defn burst-all []
  (let [rows (mapv burst-stream [504 505 506])]
    {:rows rows
     :log-bootstrap (cal/paired-bootstrap (mapv :dlog rows))
     :brier-bootstrap (cal/paired-bootstrap (mapv :dbrier rows))}))

(defn- box-muller [r]
  (let [u1 (max (rng/next-double! r) 1e-12)
        u2 (rng/next-double! r)]
    (* (Math/sqrt (* -2.0 (Math/log u1))) (Math/cos (* 2.0 Math/PI u2)))))

(defn anomaly-stream [seed]
  (let [r (rng/make-rng seed)
        nulls (vec (for [_ (range 100000)] (box-muller r)))
        st (atom (cal/make-anomaly-calibrator))
        fps (atom {0.01 0 0.05 0 0.10 0})
        nnull (atom 0)
        abst (atom 0)]
    (doseq [idx (range 100000)]
      (let [rv (nth nulls idx)
            p (cal/anomaly-predict @st rv)]
        (if (:calibrated? p)
          (do (swap! nnull inc)
              (doseq [a [0.01 0.05 0.10]]
                (when (<= (double (:p-tail p)) a) (swap! fps update a inc))))
          (swap! abst inc))
        (reset! st (cal/anomaly-observe @st rv))))
    (let [det (atom 0)
          first-p (volatile! nil)]
      (doseq [_ (range 1000)]
        (let [rv (+ (box-muller r) 3.0)
              pred (cal/anomaly-predict @st rv)]
          (when (nil? @first-p) (vreset! first-p pred))
          (when (and (:calibrated? pred) (<= (double (:p-tail pred)) 0.05))
            (swap! det inc))
          (reset! st (cal/anomaly-observe @st rv))
          (doseq [_ (range 100)]
            (reset! st (cal/anomaly-observe @st (box-muller r))))))
      {:seed seed :n-null @nnull :abstentions @abst
       :fpr (into {} (for [[a c] @fps] [a (/ (double c) (double @nnull))]))
       :detection (/ (double @det) 1000.0)
       :first-fields (select-keys @first-p [:p-tail :anomaly-log-likelihood :anomaly-score])})))

(defn anomaly-all [] {:rows (mapv anomaly-stream [507 508 509])})

(defn readout-stream [seed K]
  (let [r (rng/make-rng seed)
        cov-r (rng/make-rng (+ seed 9000))
        st (atom (cal/make-readout-calibrator {:K K}))
        ps (atom []) ys (atom []) lraw (atom [])
        cs [0.5 0.8 0.9 0.95]
        cov (atom (zipmap cs (repeat 0)))
        abst (atom 0)]
    (doseq [t (range 1 12001)]
      (let [fav (mod t K)
            logits (vec (for [i (range K)] (if (= i fav) 1.0 0.0)))
            ptrue (fe/belief logits)
            u (rng/next-double! r)
            y (loop [i 0 cum 0.0]
                (if (< i K)
                  (let [c2 (+ cum (nth ptrue i))]
                    (if (< u c2) i (recur (inc i) c2)))
                  (dec K)))
            raw (fe/belief (mapv #(* 2.5 %) logits))
            ctx (mod (dec t) 7)
            [st' pred] (cal/readout-step @st {:t t :context ctx :raw raw :outcome y})]
        (reset! st st')
        (when (< t 501) (when (:abstain? pred) (swap! abst inc)))
        (when (>= t 501)
          (swap! ps conj (:p-cal pred)) (swap! ys conj y) (swap! lraw conj raw)
          (doseq [c cs]
            (let [u2 (rng/next-double! cov-r)
                  S (cal/credible-set-members (:p-cal pred) c u2)]
              (when (contains? S y) (swap! cov update c inc)))))))
    (let [pvec @ps ys @ys n (count ys)
          lsp (/ (reduce + 0.0 (map (fn [p y] (Math/log (max (double (nth p y)) 1e-300))) pvec ys)) (double n))
          lraws (/ (reduce + 0.0 (map (fn [rw y] (Math/log (max (double (nth rw y)) 1e-300))) @lraw ys)) (double n))
          log-uni (Math/log (/ 1.0 (double K)))]
      {:seed seed :K K :n n :abstentions @abst
       :ece-flat (flat-ece pvec ys)
       :ece-top (top-ece pvec ys)
       :coverage (into {} (for [c cs] [c (/ (double (get @cov c)) (double n))]))
       :log-score lsp :log-score-uniform log-uni :log-score-raw lraws
       :dlog-uniform (- lsp log-uni) :dlog-raw (- lsp lraws)})))

(defn readout-all []
  (let [rows [(readout-stream 510 3) (readout-stream 511 5) (readout-stream 512 8)]]
    {:rows rows
     :uniform-bootstrap (cal/paired-bootstrap (mapv :dlog-uniform rows))
     :raw-bootstrap (cal/paired-bootstrap (mapv :dlog-raw rows))}))

(defn- poisson [r lam]
  (let [L (Math/exp (- (double lam)))]
    (loop [k 0 p 1.0]
      (let [p2 (* p (rng/next-double! r))]
        (if (<= p2 L) k (recur (inc k) p2))))))

(defn interval-stream [seed]
  (let [r (rng/make-rng seed)
        E 50.0
        pits (atom []) cov (atom {0.5 0 0.8 0 0.9 0 0.95 0})
        qs {0.5 [14 70] 0.8 [5 116] 0.9 [2 151] 0.95 [1 186]}]
    (doseq [_ (range 12000)]
      (let [u (max (rng/next-double! r) 1e-12)
            lam (- (Math/log u))
            y (poisson r (* E lam))]
        (swap! pits conj (cal/pit-midrank-nb y E))
        (doseq [[c [lo hi]] qs]
          (when (and (<= lo y) (<= y hi)) (swap! cov update c inc)))))
    (let [bins (vec (repeat 10 0))]
      {:seed seed :n 12000
       :coverage (into {} (for [[c v] @cov] [c (/ (double v) 12000.0)]))
       :pit-bins (cal/pit-bin-masses @pits)
       :precision-norm (cal/precision-norm (cal/count-support-probabilities E) 16)
       :exact-coverage {0.5 (double 0.5127499127041772) 0.8 (double 0.8071528322713357)
                        0.9 (double 0.9118770703895823) 0.95 (double 0.9557449403288215)}})))

(defn interval-all [] {:rows (mapv interval-stream [513 514 515])})

(defn cusum-stream [seed]
  (let [st (atom (cal/make-cusum))
        first-alarm (volatile! nil)
        false-alarms (atom 0)
        alarm-count (atom 0)]
    (doseq [t (range 1 5001)]
      (let [resid (if (<= t 2500)
                    (if (odd? t) 0.4 -0.4)
                    (if (<= t 2510) 2.0 0.0))
            prev (:last-alarm @st)
            st' (cal/cusum-step @st resid)]
        (when (and (not= prev (:last-alarm st')) (:last-alarm st'))
          (swap! alarm-count inc)
          (when (nil? @first-alarm) (vreset! first-alarm t))
          (when (< t 2500) (swap! false-alarms inc)))
        (reset! st st')))
    {:seed seed :first-alarm @first-alarm :delay (if @first-alarm (- (long @first-alarm) 2500) nil)
     :false-alarms @false-alarms :alarm-count @alarm-count}))

(defn cusum-all [] {:rows (mapv cusum-stream [516 517 518])})

(defn all-calibration []
  {:predicted (predicted-all)
   :burst (burst-all)
   :anomaly (anomaly-all)
   :readout (readout-all)
   :interval (interval-all)
   :cusum (cusum-all)})
