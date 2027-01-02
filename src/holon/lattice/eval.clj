(ns holon.lattice.eval
  "Backtest scoring for holon lattice forecasts: rows per node/channel with persistence/climatology benchmarks, peak-rate
  strata, escalation probability and Brier/AUC/AP/top-k scores, CRPS,
  coverage and PIT, history/climatology updates, and aggregation across
  periods. Forecast samples are period totals per simulation (from
  holon.lattice.model/forecast with :samples? true), widened by the learned
  period spread (see holon.lattice.calibrate) before scoring."
  (:require [augur.calibrate :as pcal]
            [augur.math :as m]
            [augur.score :as sc]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.lattice.calibrate :as cal]))

(def default-options
  "Generic evaluation defaults. Callers supply :channels,
  :escalation-channels, :scored-kinds, :kind-order and
  :outcome-exclude-levels as options (or through a prepared forecast's
  :eval-options); nil means all channels/kinds (or first-seen order)."
  {:escalation-ratio 1.5
   :escalation-floor 0.04
   :escalation-channels nil
   :history-length 6
   :quiet-rate 0.1
   :active-rate 1.0
   :strata [:quiet :low :active]
   :top-k 10
   :scored-kinds nil
   :kind-order nil
   :outcome-exclude-levels #{}})

(defn options
  "Evaluation options from a prepared forecast (or plain options map)."
  [fc]
  (merge default-options (:eval-options fc)))

(defn scored-kind?
  "Whether `level` is a scored kind under `opts` (nil scored-kinds means all)."
  [level opts]
  (let [sk (:scored-kinds opts)]
    (or (nil? sk) (contains? sk level))))

(defn channel-index
  "Index of channel `ch` in `channels`, or nil."
  [channels ch]
  (some (fn [[i c]] (when (= c ch) i)) (map-indexed vector channels)))

(defn escalated?
  ([a b horizon] (escalated? a b horizon {}))
  ([a b horizon opts]
   (let [{:keys [escalation-ratio escalation-floor]} (merge default-options opts)]
     (and (>= (double a) (* (double escalation-ratio) (double b)))
          (>= (- (double a) (double b))
              (* (double escalation-floor) (double horizon)))))))

(defn escalation-p
  "P(escalation) from a forecast sample `xs` of the total, the last total `b`
  and the horizon: the log-normal tail of the sample above the bar."
  ([^doubles xs b horizon] (escalation-p xs b horizon {}))
  ([^doubles xs b horizon opts]
   (let [{:keys [escalation-ratio escalation-floor]} (merge default-options opts)
         n (alength xs)
         bar (Math/log1p (max (* (double escalation-ratio) (double b))
                              (+ (double b) (* (double escalation-floor) (double horizon)))))
         mu (loop [i 0 s 0.0]
              (if (< i n)
                (recur (inc i) (+ s (Math/log1p (aget xs i))))
                (/ s (double n))))
         sd (Math/sqrt (loop [i 0 s 0.0]
                         (if (< i n)
                           (let [d (- (Math/log1p (aget xs i)) mu)]
                             (recur (inc i) (+ s (* d d))))
                           (/ s (double n)))))]
     (if (< sd 1e-9)
       (if (>= mu bar) 1.0 0.0)
       (- 1.0 (m/normal-cdf (/ (- bar mu) sd)))))))

(defn stratum
  ([peak horizon] (stratum peak horizon {}))
  ([peak horizon opts]
   (let [{:keys [quiet-rate active-rate]} (merge default-options opts)
         r (/ (double peak) (double horizon))]
     (cond (< r (double quiet-rate)) :quiet
           (< r (double active-rate)) :low
           :else :active))))

;; --- benchmarks --------------------------------------------------------------------------

(defn climate-rate
  "The rate of escalation seen in `level`, `channel` and `stratum` over the
  periods scored so far, starting from 0.1."
  [clim level channel st]
  (let [[pos n] (get clim [level channel st] [0.0 0.0])]
    (/ (+ (double pos) 0.1) (+ (double n) 1.0))))

(defn learn-climate
  "`clim` updated with a period's scored rows."
  [clim scored]
  (reduce (fn [clim {:keys [level channel stratum escalated]}]
            (let [[pos n] (get clim [level channel stratum] [0.0 0.0])]
              (assoc clim [level channel stratum]
                     [(+ (double pos) (if escalated 1.0 0.0))
                      (+ (double n) 1.0)])))
          clim scored))

(defn history-rate
  "How often `series` (oldest first) escalated from one period to the next,
  with two pseudo-periods at `prior`."
  ([series horizon prior] (history-rate series horizon prior {}))
  ([series horizon prior opts]
   (let [k (count (filter true?
                          (map (fn [b a] (escalated? a b horizon opts))
                               series (rest series))))]
     (/ (+ k (* 2.0 (double prior))) (+ (dec (count series)) 2.0)))))

(def ^:private dcls (Class/forName "[D"))

(defn chan-val ^double [v ^long c]
  (cond (nil? v) 0.0
        (instance? dcls v) (aget ^doubles v c)
        :else (double (nth v c 0.0))))

(defn chan-val-vec ^double [v ^long c]
  (chan-val v c))

(defn add-history
  "`hist` with a period's `actual` totals appended for every node in either,
  zeros for a node with no events, keeping the last :history-length periods."
  ([hist actual] (add-history hist actual 6 {}))
  ([hist actual C] (add-history hist actual C {}))
  ([hist actual C opts]
   (let [hl (long (or (:history-length (merge default-options opts)) 6))
         zero (double-array C)]
     (reduce (fn [h id]
               (let [v (conj (get h id []) (get actual id zero))]
                 (assoc h id (if (> (count v) hl) (subvec v 1) v))))
             hist (distinct (concat (keys hist) (keys actual)))))))

;; --- prepared forecast and rows ----------------------------------------------------------

(defn prepare-forecast
  "Wrap a forecast map (from lat/forecast with :samples? true) plus model
  context for scoring: period, horizon, sims, ids, samples, kinds, channels,
  calibration, spread, spread-mode and eval-options. Channel names come from
  :channels, else the model config's :channel-names, else generated :chN
  names. Options override model node kinds."
  [model fc opts]
  (let [{:keys [period horizon sims ids calibration spread spread-mode channels kinds]} opts
        C (long (or (get-in model [:config :channels]) 1))
        cfg-names (get-in model [:config :channel-names])
        default-names (mapv #(keyword (str "ch" %)) (range C))
        opt-names (:channels (:eval-options opts))
        chs (vec (or channels opt-names
                     (when (and (sequential? cfg-names) (seq cfg-names))
                       (vec (take C (concat cfg-names default-names))))
                     default-names))
        ids (or ids
                (let [model-ids (vec (keep (fn [n]
                                             (let [id (:id n)]
                                               (when (contains? fc id) id)))
                                           (:nodes model)))
                      model-set (set model-ids)
                      extras (vec (remove model-set (keys fc)))]
                  (into model-ids extras)))
        kinds (or kinds
                  (into {} (for [id ids]
                             [id (let [i (get-in model [:index id])
                                       node (when (some? i) (nth (:nodes model) i))]
                                   (or (:kind node)
                                       (when-let [kf (get-in model [:config :kind-fn])]
                                         (kf id))
                                       :default))])))
        samples (into {} (for [id ids]
                           (let [sm (get-in fc [id :samples])]
                             (when-not sm
                               (throw (ex-info "eval forecast requires :samples? true"
                                               {:id id})))
                             [id (if (instance? clojure.lang.PersistentVector sm)
                                   (vec (map #(if (instance? dcls %) % (double-array %)) sm))
                                   (vec sm))])))
        first-c (some-> (first (vals samples)) first alength)
        sims (or sims first-c)
        eval-opts (merge default-options
                         (:eval-options opts)
                         (select-keys opts (keys default-options)))]
    (when-not sims
      (throw (ex-info "eval forecast has no simulations" {:ids ids})))
    {:period period
     :horizon horizon
     :sims (long sims)
     :ids (vec ids)
     :samples samples
     :kinds kinds
     :channels chs
     :eval-options eval-opts
     :calibration (or calibration {})
     :spread (or spread {})
     :spread-mode (or spread-mode :conformal-aci)}))

(defn- log-sorted [xs]
  (let [arr (double-array (map #(Math/log1p (max 0.0 (double %))) xs))]
    (java.util.Arrays/sort arr)
    arr))

(defn- mean [xs] (when (seq xs) (/ (reduce + (map double xs)) (double (count xs)))))

(defn rows
  "One row per forecast node with a history, and channel: what was forecast,
  what happened, and what the persistence/climatology/history benchmarks
  said. `ctx` is {:actual :hist :clim}."
  [fc {:keys [actual hist clim]}]
  (let [h (:horizon fc)
        chs (:channels fc)
        C (count chs)
        opts (options fc)]
    (vec
     (for [id (:ids fc)
           :let [past (get hist id)]
           :when (seq past)
           :let [level (get (:kinds fc) id :default)
                 act (get actual id)
                 samples (get (:samples fc) id)]
           c (range C)
           :let [ch (nth chs c)
                 series (mapv #(chan-val % c) past)
                 b (peek series)
                 st (stratum (reduce max series) h opts)
                 raw (let [a (double-array (map #(double (aget ^doubles (nth samples c) %))
                                                (range (alength ^doubles (nth samples c)))))]
                       (java.util.Arrays/sort a)
                       a)
                 xs (cal/widen-by (:spread-mode fc) (:spread fc) [level ch st] raw)
                 n (alength xs)
                 a (chan-val act c)
                 p (escalation-p xs b h opts)
                 pc (climate-rate clim level ch st)]]
       {:id id :level level :channel ch :stratum st
        :actual a :last b
        :clim3 (mean (take-last 3 series))
        :mean (mean (vec xs))
        :q10 (m/quantile xs 0.1) :q50 (m/quantile xs 0.5) :q90 (m/quantile xs 0.9)
        :crps (sc/crps-sample (log-sorted (vec xs)) (Math/log1p a))
        :pit (let [ys (aclone xs)] (java.util.Arrays/sort ys) (sc/pit-bounds ys a))
        :crps-hist (sc/crps-sample (log-sorted series) (Math/log1p a))
        :p-escalate p
        :sims (long (:sims fc))
        :p-cal (pcal/calibrate (:calibration fc) [ch st] p cal/probability)
        :p-clim pc
        :p-hist (history-rate series h pc opts)
        :escalated (escalated? a b h opts)}))))

(defn- log-err [x a] (Math/abs (- (Math/log1p (max 0.0 (double x))) (Math/log1p (double a)))))

(defn total-scores [rs]
  {:n (count rs)
   :err-model (mean (map #(log-err (:mean %) (:actual %)) rs))
   :err-median (mean (map #(log-err (:q50 %) (:actual %)) rs))
   :err-persist (mean (map #(log-err (:last %) (:actual %)) rs))
   :err-clim (mean (map #(log-err (:clim3 %) (:actual %)) rs))
   :crps-model (mean (map :crps rs))
   :crps-hist (mean (map :crps-hist rs))
   :coverage80 (mean (map #(if (<= (double (:q10 %)) (double (:actual %)) (double (:q90 %))) 1.0 0.0) rs))
   :pit (let [bs (keep :pit rs)] (when (seq bs) (vec (sc/pit-histogram bs 10))))})

(defn escalation-row?
  ([r] (escalation-row? r {}))
  ([r opts]
   (let [ech (:escalation-channels (merge default-options opts))]
     (or (nil? ech) (some #{(:channel r)} ech)))))

(defn outcomes
  "Resolved escalation forecasts for augur.calibrate/learn, keyed by channel
  and stratum."
  ([rs] (outcomes rs {}))
  ([rs opts]
   (let [excl (set (:outcome-exclude-levels (merge default-options opts)))]
     (for [r rs
           :when (and (not (contains? excl (:level r)))
                      (escalation-row? r opts))]
       {:key [(:channel r) (:stratum r)] :p (:p-escalate r) :outcome (:escalated r)}))))

(defn score
  "Scores forecast `fc` in context `ctx` ({:actual :hist :clim}). Returns
  :period :rows :outcomes :scored (scored-kind escalation rows) and :totals
  (sorted map [level channel] -> total-scores)."
  [fc ctx]
  (let [rs (rows fc ctx)
        period (:period fc)
        opts (options fc)]
    {:period period
     :rows rs
     :outcomes (vec (outcomes rs opts))
     :scored (vec (for [r rs
                        :when (and (scored-kind? (:level r) opts)
                                   (escalation-row? r opts))]
                    (-> (select-keys r [:id :level :channel :stratum :last :actual
                                        :p-escalate :sims :p-cal :p-hist :p-clim
                                        :escalated])
                        (assoc :period period))))
     :totals (into (sorted-map)
                   (for [[k g] (group-by (juxt :level :channel) rs)]
                     [k (total-scores g)]))}))

;; --- scored rows on disk -----------------------------------------------------------------

(defn open-scored ^java.io.Writer [path]
  (doto ^java.io.Writer (io/writer path)
    (.write "[\n")))

(defn write-scored! [^java.io.Writer w rows]
  (doseq [r rows] (.write w (pr-str r)) (.write w "\n"))
  (.flush w))

(defn close-scored! [^java.io.Writer w]
  (.write w "]\n")
  (.close w))

(defn read-scored
  "The rows of a scored file, or only those of `level` and `channel`."
  ([path] (read-scored path nil nil))
  ([path level channel]
   (let [want (fn [line]
                (and (str/starts-with? line "{")
                     (or (nil? level)
                         (str/includes? line (str ":level " (pr-str level))))
                     (or (nil? channel)
                         (str/includes? line (str ":channel " (pr-str channel))))))]
     (with-open [r (io/reader path)]
       (into [] (comp (filter want)
                      (map edn/read-string)
                      (filter #(and (or (nil? level) (= level (:level %)))
                                    (or (nil? channel) (= channel (:channel %))))))
             (line-seq r))))))

;; --- pooled escalation scores ------------------------------------------------------------

(defn- brier [ps ys]
  (mean (map (fn [p y] (let [d (- (double p) (if y 1.0 0.0))] (* d d))) ps ys)))

(defn- top
  "Precision and recall among the `k` rows with the highest `f` per period."
  [g f k]
  (let [periods (vals (group-by :period g))
        hits (reduce + (for [rs periods]
                         (count (filter :escalated (take k (sort-by (comp - f) rs))))))
        slots (reduce + (for [rs periods] (min k (count rs))))
        pos (count (filter :escalated g))]
    {:precision (when (pos? slots) (/ hits (double slots)))
     :recall (when (pos? pos) (/ hits (double pos)))}))

(defn escalation-scores
  "Scores of the escalation rows `g`, pooled; :top-k from opts (default 10)."
  ([g] (escalation-scores g {}))
  ([g opts]
   (let [ys (mapv :escalated g)
         k (long (:top-k (merge default-options opts)))]
     {:n (count g)
      :positives (count (filter true? ys))
      :rate (mean (map #(if % 1.0 0.0) ys))
      :brier-model (brier (map :p-escalate g) ys)
      :brier-cal (brier (map :p-cal g) ys)
      :brier-hist (brier (map :p-hist g) ys)
      :brier-clim (brier (map :p-clim g) ys)
      :auc-model (sc/auc (map :p-escalate g) ys)
      :auc-hist (sc/auc (map :p-hist g) ys)
      :ap-model (sc/avg-precision (map :p-escalate g) ys)
      :ap-hist (sc/avg-precision (map :p-hist g) ys)
      :top-model (top g :p-escalate k)
      :top-hist (top g :p-hist k)
      :mc-se (mean (for [r g :when (:sims r)]
                     (Math/sqrt (/ (* (double (:p-escalate r))
                                      (- 1.0 (double (:p-escalate r))))
                                   (double (:sims r))))))
      :brier-mc (mean (for [r g :when (:sims r)]
                        (/ (* (double (:p-escalate r))
                              (- 1.0 (double (:p-escalate r))))
                           (double (:sims r)))))})))

(defn- pooled-escalation
  "Escalation scores of `scored` rows, pooled by level, channel and stratum,
  and over :all strata."
  ([scored] (pooled-escalation scored {}))
  ([scored opts]
   (let [groups (concat (group-by (juxt :level :channel :stratum) scored)
                        (group-by (juxt :level :channel (constantly :all)) scored))]
     (into {} (for [[k g] groups] [k (escalation-scores g opts)])))))

(defn- pooled-totals [results]
  (into (sorted-map)
        (for [key (distinct (mapcat (comp keys :totals) results))
              :let [xs (keep #(get-in % [:totals key]) results)]]
          [key (merge (into {} (for [f [:n :err-model :err-median :err-persist :err-clim
                                       :crps-model :crps-hist :coverage80]
                                    :let [vs (keep f xs)]
                                    :when (seq vs)]
                                [f (mean vs)]))
                      (let [ps (keep :pit xs)]
                        (when (seq ps) {:pit (apply mapv (fn [& v] (mean v)) ps)})))])))

(defn aggregate
  "Scores over several periods' results: totals averaged over periods,
  escalation pooled by level, channel and stratum (and :all strata)."
  ([results]
   {:periods (mapv :period results)
    :totals (pooled-totals results)
    :escalation (pooled-escalation (mapcat :scored results) default-options)})
  ([results scored-path] (aggregate results scored-path {}))
  ([results scored-path opts]
   (let [opts (merge default-options opts)
         rows (read-scored scored-path)
         filtered (filterv (fn [r]
                             (and (scored-kind? (:level r) opts)
                                  (escalation-row? r opts)))
                           rows)
         order (or (:kind-order opts) (distinct (map :level filtered)))
         ordered (sort-by #(.indexOf ^java.util.List (vec order) %) order)
         channels (or (:escalation-channels opts)
                      (distinct (map :channel filtered)))]
     {:periods (mapv :period results)
      :totals (pooled-totals results)
      :escalation (into {}
                        (mapcat (fn [[l ch]]
                                  (pooled-escalation
                                   (filter #(and (= l (:level %)) (= ch (:channel %)))
                                           filtered)
                                   opts)))
                        (for [l ordered
                              ch channels]
                          [l ch]))})))

(defn slim
  "A scored result without its rows, for keeping over a whole run."
  [r]
  (dissoc r :rows :scored :outcomes))
