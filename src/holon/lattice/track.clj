(ns holon.lattice.track
  "Live scoring of holon lattice forecasts over a generic evaluation state
  map:

    {:model <holon lattice model>
     :calibration <augur.calibrate table or {}>
     :spread <period spread calibration map or {}>
     :spread-mode :conformal-aci
     :track {:period :actual :hist :clim :forecasts :record}}

  Calibration/spread/track are evaluation state owned by the caller;
  holon.lattice.model stays generic and carries none of them. Periods are :period-bins bins
  (default 13); a forecast registered at a period's start is scored when the
  period closes, outcomes recalibrate escalation probabilities and period
  spreads, climatology/history learn from the closed period, and the last
  `record-length` periods' scores are pooled by kind and channel."
  (:require [augur.calibrate :as pcal]
            [augur.math :as m]
            [holon.lattice.calibrate :as cal]
            [holon.lattice.eval :as ev]
            [holon.lattice.model :as lat]))

(def default-period-bins 13)

(def record-length
  "How many periods' scores the record keeps."
  12)

(defn- state-model [st] (or (:model st) st))

(defn period-bins ^long [st]
  (let [m (state-model st)]
    (long (get-in m [:config :period-bins] default-period-bins))))

(defn period-of ^long [st ^long b] (quot b (period-bins st)))

(defn period-start ^long [st ^long p] (* p (period-bins st)))

(defn- model-kind [model id]
  (let [i (get-in model [:index id])]
    (if (some? i)
      (let [node (nth (:nodes model) i)]
        (or (:kind node)
            (when-let [kf (get-in model [:config :kind-fn])] (kf id))
            :default))
      (or (when-let [kf (get-in model [:config :kind-fn])] (kf id))
          :default))))

(defn- model-channels [model opts]
  (let [C (long (or (get-in model [:config :channels]) 1))
        cfg-names (get-in model [:config :channel-names])
        default-names (mapv #(keyword (str "ch" %)) (range C))]
    (vec (or (:channels opts)
             (when (and (sequential? cfg-names) (seq cfg-names))
               (vec (take C (concat cfg-names default-names))))
             default-names))))

(defn- eval-opts [state opts]
  (let [base (or (:eval-options state) {})
        top (or (:eval-options opts) {})]
    (merge ev/default-options base top
           (select-keys opts (keys ev/default-options)))))

(defn- level-names-for [state model opts]
  (or (:level-names (:eval-options state))
      (:level-names opts)
      (get-in model [:config :level-names])
      (into {} (for [n (:nodes model)]
                 [(:level n) (or (:kind n) (model-kind model (:id n)) :default)]))))

(defn- default-levels [state model lnames opts]
  (or (:levels opts)
      (:levels (:eval-options state))
      (let [nonleaf (set (for [n (:nodes model)
                               :when (seq (:children n))]
                           (get lnames (:level n) :default)))]
        (if (seq nonleaf) nonleaf (set (vals lnames))))))

;; --- what a node's history says --------------------------------------------------------------

(defn baseline
  "What an escalation of node `id`'s channel `c` over `horizon` bins is
  measured from, and its stratum and benchmarks: {:last :stratum :p-clim
  :p-hist}. With a history, :last is the last period's total; without, the
  node's typical total over the horizon, `typical`."
  ([track id c horizon typical] (baseline track id c horizon typical :default nil {}))
  ([track id c horizon typical kind] (baseline track id c horizon typical kind nil {}))
  ([track id c horizon typical kind ch] (baseline track id c horizon typical kind ch {}))
  ([track id c horizon typical kind ch opts]
   (let [series (mapv #(ev/chan-val % c) (get-in track [:hist id]))
         ch (or ch (keyword (str "ch" c)))
         level kind]
     (if (seq series)
       (let [st (ev/stratum (reduce max series) horizon opts)
             pc (ev/climate-rate (:clim track) level ch st)]
         {:last (peek series) :stratum st :p-clim pc
          :p-hist (ev/history-rate series horizon pc opts)})
       (let [st (ev/stratum typical horizon opts)
             pc (ev/climate-rate (:clim track) level ch st)]
         {:last typical :stratum st :p-clim pc :p-hist pc})))))

;; --- the forecast of a period ---------------------------------------------------------------

(defn register
  "The evaluation state with `rows` (from `outlook`) kept as the forecast of
  the period they cover when they cover exactly one: made after its eve, for
  :period-bins bins. Otherwise the state as it was. Only escalation channels
  are kept."
  [state rows]
  (let [{:keys [bin horizon]} (first rows)
        p (when (some? bin) (period-of state (inc bin)))]
    (if (and (some? p)
             (= horizon (period-bins state))
             (= (inc bin) (period-start state p)))
      (let [opts (eval-opts state {})]
        (assoc-in state [:track :forecasts p]
                  {:rows (into {}
                               (for [[id rs] (group-by :node rows)]
                                 [id (into {}
                                           (for [r rs
                                                 :when (ev/escalation-row? r opts)]
                                             [(:channel r)
                                              (select-keys r [:p-escalate :sims :p-cal :p-hist
                                                              :p-clim :stratum :last :low :median
                                                              :high])]))]))}))
      state)))

(defn registered?
  "Whether the evaluation state holds a forecast for the period starting
  after `bin`."
  [state bin]
  (contains? (get-in state [:track :forecasts]) (period-of state (inc bin))))

(defn period-eve?
  "Whether the model's last learned bin is the eve of a period, when an
  outlook for :period-bins bins covers the next period exactly, and none has
  been registered for it yet."
  [state]
  (let [m (state-model state)
        b (:bin m)]
    (boolean (and (some? b)
                  (not (neg? (long b)))
                  (zero? (mod (inc (long b)) (period-bins state)))
                  (not (registered? state b))))))

(defn outlook
  "A forecast summarized for reading and live scoring from an evaluation
  state (or a bare model): rows {:node :kind :level :channel :recent :last
  :expected :low :median :high :stratum :p-escalate :sims :p-cal :p-clim
  :p-hist :bin :horizon}, using the state's spread and probability
  calibration and its :track history/climate. Options: :horizon (default
  13), :sims (50), :seed (1), :levels (default non-leaf levels derived from
  model nodes or level names), :min-rate (0.5), :channels, :eval-options."
  [state {:keys [horizon sims seed levels min-rate channels]
          :or {horizon 13 sims 50 seed 1 min-rate 0.5}
          :as opts}]
  (let [model (state-model state)
        cal-map (or (:calibration state) {})
        spread (or (:spread state) {})
        mode (or (:spread-mode state) :conformal-aci)
        tr (:track state)
        eopts (eval-opts state opts)
        chs (model-channels model eopts)
        C (count chs)
        lnames (level-names-for state model eopts)
        levels (or levels (default-levels state model lnames eopts))
        fc (lat/forecast model {:horizon horizon :sims sims :seed seed :samples? true
                                :spread spread :channel-names chs})
        nodes (:nodes model)
        row (fn [node c]
              (let [id (:id node)
                    kind (or (:kind node) (model-kind model id))
                    ^doubles yb (:ybar node)
                    samples (get-in fc [id :samples])
                    ch (nth chs c)
                    recent (* (double horizon) (double (aget yb c)))
                    ^doubles raw (let [a (double-array (map #(double (aget ^doubles (nth samples c) %))
                                                           (range (alength ^doubles (nth samples c)))))]
                                   (java.util.Arrays/sort a) a)
                    {:keys [last stratum p-clim p-hist]}
                    (baseline tr id c horizon recent kind ch eopts)
                    ^doubles xs (cal/widen-by mode spread [kind ch stratum] raw)
                    n (alength xs)
                    sm (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget xs i))) s))
                    mean (/ sm (double n))]
                (when (>= (max recent mean) (double min-rate))
                  (let [p (ev/escalation-p xs last horizon eopts)
                        level-name (get lnames (:level node) (:kind node))]
                    {:node id :name id :kind kind :level level-name
                     :channel ch :recent recent :last last :expected mean
                     :low (m/quantile xs 0.1) :median (m/quantile xs 0.5)
                     :high (m/quantile xs 0.9) :stratum stratum
                     :p-escalate p :sims sims
                     :p-cal (pcal/calibrate cal-map [ch stratum] p cal/probability)
                     :p-clim p-clim :p-hist p-hist
                     :bin (:bin model) :horizon horizon}))))]
    (vec
     (for [node nodes
           :when (levels (get lnames (:level node) (:kind node)))
           c (range C)
           :let [r (row node c)]
           :when r]
       r))))

;; --- scoring on close -----------------------------------------------------------------------

(defn- score
  "The forecast's rows scored against `actual`, as holon.lattice.eval/rows
  gives them for a backtest."
  [state {:keys [rows]} actual]
  (let [h (period-bins state)
        model (state-model state)
        opts (eval-opts state {})
        chs (model-channels model opts)]
    (vec (for [[id chs-rows] rows
               [ch {:keys [p-escalate last] :as r}] chs-rows
               :let [ci (or (ev/channel-index chs ch) 0)
                     a (double (or (some-> (get actual id)
                                           (nth (long ci) 0.0))
                                   0.0))]]
           (assoc r :id id :level (model-kind model id) :channel ch :actual a
                  :p-escalate p-escalate
                  :escalated (ev/escalated? a last h opts))))))

(defn- summary [period rows opts]
  {:period period
   :escalation (into (sorted-map)
                     (for [[k g] (group-by (juxt :level :channel) rows)]
                       [k (ev/escalation-scores g opts)]))
   :ranges (into (sorted-map)
                 (for [[k g] (group-by (juxt :level :channel) (filter :high rows))]
                   [k {:n (count g)
                       :below (count (filter #(< (double (:actual %)) (double (:low %))) g))
                       :above (count (filter #(> (double (:actual %)) (double (:high %))) g))}]))})

(defn- close [state]
  (let [{:keys [period actual forecasts hist clim record]} (:track state)
        opts (eval-opts state {})
        rows (when-let [fc (get forecasts period)] (score state fc actual))
        scored (filterv #(and (ev/scored-kind? (:level %) opts)
                              (ev/escalation-row? % opts))
                        rows)
        outcomes (ev/outcomes rows opts)
        ranges (for [r rows :when (:median r)]
                 (assoc r :q10 (:low r) :q50 (:median r) :q90 (:high r)))
        mode (or (:spread-mode state) :conformal-aci)
        cfg (get-in state [:model :config] {})]
    (-> state
        (cond-> (seq outcomes)
          (assoc :calibration (pcal/learn (or (:calibration state) {}) outcomes cal/probability)))
        (cond-> (seq ranges)
          (assoc :spread (cal/learn-by mode
                                       (or (:spread state) {}) ranges
                                       (cal/shock-learning cfg))))
        (assoc :track
               {:hist (ev/add-history (or hist {}) actual
                                (long (or (get-in (:model state) [:config :channels]) 6))
                                opts)
                :clim (cond-> (or clim {})
                        (seq scored) (ev/learn-climate scored))
                :record (cond-> (vec record)
                          (seq rows) (-> (conj (summary period scored opts))
                                         (->> (take-last record-length) vec)))
                :actual {}
                :forecasts (into {} (filter #(> (long (key %)) (long period)) forecasts))}))))

(defn- obs-vec [arr C]
  (if (instance? (Class/forName "[D") arr)
    (vec (for [c (range C)] (double (aget ^doubles arr c))))
    (vec (map double arr))))

(defn observe
  "The evaluation state with bin `b`'s observations, {id double[]}, added to
  its track, closing the period before when `b` starts a new one. Does not
  learn the model itself (call lat/observe! separately)."
  [state b obs]
  (let [m (state-model state)
        C (long (get-in m [:config :channels] 6))
        p (period-of state b)
        state (cond
                (nil? (get-in state [:track :period])) (assoc-in state [:track :period] p)
                (not= p (get-in state [:track :period])) (-> (close state)
                                                             (assoc-in [:track :period] p))
                :else state)
        add-one (fn [acc id arr]
                  (let [vs (obs-vec arr C)]
                    (if (some pos? vs)
                      (let [prev (get acc id)]
                        (assoc acc id
                               (vec (for [c (range C)]
                                      (+ (if prev (double (nth prev c)) 0.0)
                                         (double (nth vs c)))))))
                      acc)))]
    (update-in state [:track :actual]
               (fn [actual]
                 (reduce-kv add-one (or actual {}) obs)))))

;; --- storing and reading the record ---------------------------------------------------------

(defn ->part
  "The track as plain data: arrays as vectors."
  [track]
  (when track
    (update track :hist #(into {} (for [[id v] %] [id (mapv vec v)])))))

(defn <-part
  "The track from its plain data: the history as arrays."
  [part]
  (when part
    (update part :hist #(into {} (for [[id v] %] [id (mapv double-array v)])))))

(defn record
  "How the state's forecasts have scored live, by kind and channel, pooled
  over the periods in the record: escalation scores (mean weighted by each
  period's count) and 80% range coverage/below/above shares."
  [state]
  (let [periods (get-in state [:track :record])]
    (into (sorted-map)
          (for [k (distinct (mapcat (comp keys :escalation) periods))
                :let [xs (keep #(get-in % [:escalation k]) periods)
                      n (reduce + (map :n xs))]
                :when (pos? n)]
            [k (merge
                (into {:n n :periods (count xs)
                       :positives (reduce + (map :positives xs))}
                      (for [f [:brier-model :brier-cal :brier-hist :brier-clim]
                            :let [ws (keep #(when (f %) [(:n %) (f %)]) xs)
                                  wn (reduce + (map first ws))]
                            :when (pos? wn)]
                        [f (/ (reduce + (map #(* (first %) (second %)) ws)) wn)]))
                (let [rs (keep #(get-in % [:ranges k]) periods)
                      rn (reduce + (map :n rs))]
                  (when (pos? rn)
                    (let [below (/ (reduce + (map :below rs)) (double rn))
                          above (/ (reduce + (map :above rs)) (double rn))]
                      {:cover80 (- 1.0 below above) :below below :above above}))))]))))
