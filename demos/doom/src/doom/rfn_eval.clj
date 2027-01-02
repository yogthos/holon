(ns doom.rfn-eval
  "Separate controlled evaluation for the unified Doom sensorimotor runtime
  arm. Commands:
    jolt -M:rfn shard --scenario basic --seed 1 --episodes 60 --out shard.edn
    jolt -M:rfn aggregate --shards-dir results/rfn/shards --out-dir results/rfn
    jolt -M:rfn latency --scenario defend_the_center --seed 1 --decisions 200
  Frozen reference comparisons read committed results/effectiveness-v5 and
  never modify accepted artifacts or defaults."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.scenarios :as sc]
            [doom.sensorimotor :as sm]
            [doom.shared-util :as shared
             :refer [mean sd parse-args paired-bootstrap-diffs
                     threshold-hit? quantile]]
            [holon.sensorimotor.runtime :as rt]
            [holon.telemetry :as telemetry]))

(set! *unchecked-math* true)

(def arm "sensorimotor-runtime")
(def seeds [1 2 3 4 5])
(def scenarios [:basic :health_gathering :defend_the_center])
(def episodes 60)
(def block-size 12)
(def out-dir "results/rfn")
(def frozen-v5 "results/effectiveness-v5/summary.edn")

(defn- sum-map-add [a b]
  (merge-with + a b))

(defn- inc-key [m k]
  (update m k (fnil inc 0)))

(defn empty-step-acc []
  {:steps 0 :total-drive 0.0 :curiosity 0.0 :credit-reward 0.0
   :credit-channels {} :agenda {} :planning-modes {} :joint-actions {}
   :group-actions [] :fallbacks 0 :skill-proposals 0 :shaped-reward 0.0})

(defn- update-group-action-counts [counts action-vector]
  (reduce (fn [v i]
            (let [a (long (nth action-vector i 0))
                  m (or (get v i) {})]
              (assoc v i (update m a (fnil inc 0)))))
          (vec (concat counts (repeat (max 0 (- (count action-vector)
                                                (count counts))) {})))
          (range (count action-vector))))

(defn accumulate-step [acc r]
  (let [tel (:telemetry r)
        dec (:decision r)
        av (get-in r [:decision :action-vector] [])
        sel (:selection dec)
        ja (long (or (:action dec) 0))
        cc (merge {:env-reward 0.0 :feedback 0.0 :drive-reduction 0.0
                   :curiosity 0.0 :prediction-error 0.0}
                  (into {} (for [[k v] (:credit-channels tel)]
                             [k (if (number? v) (double v) 0.0)])))
        modes (or (:planning-modes acc) {})
        pm (or (:planning-mode sel) :none)
        ag (or (:agenda-active tel) :none)]
    (-> acc
        (update :steps inc)
        (update :total-drive + (double (or (:total-drive tel) 0.0)))
        (update :curiosity + (double (or (:curiosity-bonus tel) 0.0)))
        (update :credit-reward + (double (or (:credit-reward tel) 0.0)))
        (update :credit-channels sum-map-add cc)
        (update :agenda inc-key ag)
        (update :planning-modes inc-key pm)
        (update :joint-actions inc-key (str ja))
        (update :group-actions update-group-action-counts av)
        (update :fallbacks + (if (:fallback? tel) 1 0))
        (update :skill-proposals + (if (:skill-proposal tel) 1 0))
        (update :shaped-reward + (double (or (:last-reward tel) 0.0))))))

(defn episode-diagnostics [acc final-r]
  (let [n (max 1 (long (:steps acc)))
        tm-snap (telemetry/temporal-memory-snapshot (:htm final-r))
        sp-snap (telemetry/spatial-pooler-snapshot (:spatial-pooler final-r))
        indicators (telemetry/capacity-indicators
                    {:temporal-memory tm-snap :spatial-pooler sp-snap})]
    {:indicators indicators
     :tm-used-cells (:used-cells tm-snap)
     :tm-unused-cells (:unused-cells tm-snap)
     :tm-live-cells (:live-cells tm-snap)
     :tm-burst-rate (get-in tm-snap [:activity :burst-rate])
     :tm-prediction-accuracy (get-in tm-snap [:activity :prediction-accuracy])
     :sp-used-columns (some->> (get-in sp-snap [:utilization :never-active])
                               (- (get-in sp-snap [:config :columns])))
     :mean-total-drive (/ (double (:total-drive acc)) (double n))
     :mean-curiosity-bonus (/ (double (:curiosity acc)) (double n))
     :mean-credit-reward (/ (double (:credit-reward acc)) (double n))
     :mean-credit-channels (into {} (for [[k v] (:credit-channels acc)]
                                      [k (/ (double v) (double n))]))
     :agenda-active-counts (:agenda acc)
     :planning-mode-counts (:planning-modes acc)
     :joint-action-counts (:joint-actions acc)
     :group-action-counts (:group-actions acc)
     :efe-fallback-rate (/ (double (:fallbacks acc)) (double n))
     :skill-proposal-rate (/ (double (:skill-proposals acc)) (double n))}))

(defn run-episode
  "Run one episode of the unified runtime arm on an existing sidecar
  session. Returns an episode row. The session is reset by the runtime env
  observe callback on the fresh initial env state."
  [scenario session seed episode]
  (let [r0 (sm/make-runtime scenario session {:seed seed})
        max-steps (long (or (:max-steps scenario) 200))
        fs (long (or (:frame-skip scenario) 4))
        outcome (loop [r r0 n 0 acc (empty-step-acc)]
                  (if (or (>= n max-steps) (rt/episode-end? r))
                    {:final r :acc acc :steps n}
                    (let [r' (rt/step r)]
                      (recur r' (inc n) (accumulate-step acc r')))))
        final-r (:final outcome)
        acc (:acc outcome)
        raw (double (get-in final-r [:env :episode-raw-reward] 0.0))
        diag (episode-diagnostics acc final-r)]
    {:scenario (:id scenario)
     :arm arm
     :policy :sensorimotor-runtime
     :seed seed
     :episode episode
     :config-hash (:config-hash scenario)
     :reward raw
     :shaped-reward (double (:shaped-reward acc))
     :steps (long (:steps outcome))
     :frames (* (long (:steps outcome)) fs)
     :done? (boolean (rt/episode-end? final-r))
     :reached? (threshold-hit? scenario raw)
     :block (* (long block-size) (quot (long episode) (long block-size)))
     :diagnostics diag}))

(defn run-shard
  "Run episodes 0..(dec episodes) for one scenario/seed. Returns shard map."
  [scenario-id seed episodes-n]
  (let [scenario (sc/load-scenario scenario-id)
        session (sm/sidecar-session scenario seed)]
    (try
      (let [rows (vec (for [ep (range (long episodes-n))]
                        (run-episode scenario session seed ep)))]
        {:scenario (:id scenario)
         :config-hash (:config-hash scenario)
         :seed seed
         :arm arm
         :episodes (long episodes-n)
         :rows rows})
      (finally ((:close! session))))))

(defn summarize-rows [rows]
  (let [rs (vec rows)
        rewards (mapv :reward rs)
        steps (mapv :steps rs)
        per-seed (into {}
                       (for [[seed es] (group-by :seed rs)]
                         [seed {:n (count es)
                                :mean-reward (mean (map :reward es))
                                :reached (count (filter :reached? es))}]))
        blocks (into {}
                     (for [[b es] (group-by :block rs)]
                       [b (mean (map :reward es))]))]
    {:n (count rs)
     :mean-reward (mean rewards)
     :sd-reward (sd rewards)
     :mean-steps (mean steps)
     :reached (count (filter :reached? rs))
     :per-seed per-seed
     :block-means (into (sorted-map) blocks)}))

(defn- frozen-controls []
  (let [path (io/file frozen-v5)]
    (when (.exists path)
      (edn/read-string (slurp path)))))

(defn compare-frozen [summary scenario-id frozen]
  (let [sc (keyword scenario-id)
        controls (get-in frozen [:controls :default sc])]
    (when (seq controls)
      (into {}
            (for [[policy stats] controls
                  :let [frozen-seed-means (into {}
                                                (for [[sd s] (:per-seed stats)]
                                                  [(long (if (keyword? sd)
                                                           (parse-long (name sd))
                                                           sd))
                                                   (double (:mean-reward s 0.0))]))
                        new-seed-means (into {}
                                             (for [[sd s] (:per-seed summary)]
                                               [(long (if (keyword? sd)
                                                        (parse-long (name sd))
                                                        sd))
                                                (double (:mean-reward s 0.0))]))
                        diffs (vec (for [sd seeds
                                         :when (and (contains? new-seed-means sd)
                                                    (contains? frozen-seed-means sd))]
                                     (- (double (get new-seed-means sd))
                                        (double (get frozen-seed-means sd)))))
                        boot (when (seq diffs)
                               (paired-bootstrap-diffs diffs))]]
              [policy
               {:frozen-n (:n stats)
                :frozen-mean (:mean-reward stats)
                :frozen-reached (:reached stats)
                :frozen-mean-steps (:mean-steps stats)
                :new-mean (:mean-reward summary)
                :new-reached (:reached summary)
                :diff (- (double (:mean-reward summary))
                         (double (:mean-reward stats)))
                :paired-diffs diffs
                :ci-lo (:lo boot)
                :ci-hi (:hi boot)}])))))

(defn aggregate-runtime-diagnostics [rows]
  (let [steps (reduce + 0 (map #(long (or (:steps %)
                                         (get-in % [:diagnostics :steps] 0)))
                               rows))
        total (fn [k] (reduce + 0.0 (map #(get-in % [:diagnostics k] 0.0) rows)))
        sum-map (fn [k]
                  (reduce (fn [m row]
                            (merge-with + m (or (get-in row [:diagnostics k]) {})))
                          {}
                          rows))
        norm-frac (fn [m]
                    (into {} (for [[k v] m]
                               [k (/ (double v) (double (max 1 steps)))])))
        channels (sum-map :mean-credit-channels)
        agenda (sum-map :agenda-active-counts)
        modes (sum-map :planning-mode-counts)
        joint (sum-map :joint-action-counts)
        group-actions (reduce (fn [acc row]
                                (let [ga (get-in row [:diagnostics :group-action-counts] [])]
                                  (reduce (fn [m i]
                                            (update m (str i)
                                                    (fn [old]
                                                      (merge-with + (or old {})
                                                                  (or (nth ga i) {})))))
                                          acc (range (count ga)))))
                              {} rows)]
    {:steps steps
     :mean-total-drive (/ (total :mean-total-drive) (double (max 1 (count rows))))
     :mean-curiosity-bonus (/ (total :mean-curiosity-bonus) (double (max 1 (count rows))))
     :mean-credit-reward (/ (total :mean-credit-reward) (double (max 1 (count rows))))
     :mean-credit-channels (into {} (for [[k v] channels]
                                      [k (/ (double v) (double (max 1 (count rows))))]))
     :agenda-active-fractions (norm-frac agenda)
     :planning-mode-fractions (norm-frac modes)
     :efe-fallback-rate (/ (total :efe-fallback-rate) (double (max 1 (count rows))))
     :skill-proposal-rate (/ (total :skill-proposal-rate) (double (max 1 (count rows))))
     :joint-action-fractions (norm-frac joint)
     :group-action-counts (into {} (for [[gi m] group-actions]
                                     [gi (into {} (for [[a c] m]
                                                    [a (/ (double c) (double (max 1 steps)))]))]))
     :capacity (reduce (fn [m row]
                         (let [ind (get-in row [:diagnostics :indicators])]
                           (merge-with (fn [a b] (or a b)) m
                                       {:tm-under-capacity? (boolean (get-in ind [:temporal-memory :under-capacity?]))
                                        :tm-over-capacity? (boolean (get-in ind [:temporal-memory :over-capacity?]))
                                        :sp-under-capacity? (boolean (get-in ind [:spatial-pooler :under-capacity?]))
                                        :sp-over-capacity? (boolean (get-in ind [:spatial-pooler :over-capacity?]))})))
                       {} rows)}))

(defn- read-shards [dir]
  (shared/read-edn-dir dir))

(defn- write-edn! [path x]
  (io/make-parents path)
  (spit path (str (pr-str x) "\n")))

(defn- report-md [summary diagnostics frozen-dir commit]
  (let [sids (vec (sort-by name (keys (get-in summary [:arms arm]))))
        lines (vec (concat
                    ["# Unified sensorimotor Doom evaluation (rfn)" ""
                     (str "- Arm: `" arm "` (default-off; separate from official v5 and Doom defaults)")
                     (str "- Frozen reference: `" frozen-v5 "` (controls/baselines summarized there)")
                     (str "- Seeds: " (pr-str seeds) ", episodes/seed: " episodes
                          ", block size: " block-size)
                     (str "- Source: " (or commit "unknown"))
                     "" "## Pooled results" ""
                     "| Scenario | n | Mean reward | SD | Mean steps | Reached |"
                     "|---|---:|---:|---:|---:|---:|"]))]
    (concat
     lines
     (for [sid sids
           :let [s (get-in summary [:arms arm sid])]]
       (format "| %s | %d | %.3f | %.3f | %.1f | %d |"
               (name sid) (long (:n s 0)) (double (:mean-reward s 0.0))
               (double (:sd-reward s 0.0)) (double (:mean-steps s 0.0))
               (long (:reached s 0))))
     ["" "## Frozen v5 comparisons (new - frozen, paired seeds)" ""]
     (for [sid sids
           [policy cmp] (get-in summary [:frozen-comparisons sid])]
       (format "- %s vs `%s`: new %.3f vs frozen %.3f (diff %.3f, paired 95%% CI %.3f..%.3f, reached %d vs %s)"
               (name sid) (name policy)
               (double (:new-mean cmp 0.0)) (double (:frozen-mean cmp 0.0))
               (double (:diff cmp 0.0)) (double (or (:ci-lo cmp) 0.0))
               (double (or (:ci-hi cmp) 0.0))
               (long (:new-reached cmp 0)) (str (:frozen-reached cmp))))
     ["" "## Learning and runtime diagnostics" ""]
     (for [sid sids
           :let [d (get diagnostics sid)]]
       (str "- " (name sid) ": progress `"
            (name (get-in d [:learning-diagnostics :progress :status] :unknown))
            "`, capacity `"
            (name (get-in d [:learning-diagnostics :capacity :status] :unknown))
            "`, recommendation `"
            (name (get-in d [:learning-diagnostics :recommendation :action] :none))
            "`; mean drive "
            (format "%.3f" (double (get-in d [:runtime :mean-total-drive] 0.0)))
            ", curiosity " (format "%.4f" (double (get-in d [:runtime :mean-curiosity-bonus] 0.0)))
            ", credit " (format "%.3f" (double (get-in d [:runtime :mean-credit-reward] 0.0)))
            ", efe-fallback " (format "%.3f" (double (get-in d [:runtime :efe-fallback-rate] 0.0)))
            ", skill-proposal " (format "%.3f" (double (get-in d [:runtime :skill-proposal-rate] 0.0)))))
     ["" "No defaults or accepted artifacts were changed; adoption is not automatic." ""])))

(defn normalize-diagnostic-row
  "Lift episode capacity/telemetry diagnostics to top level for
  holon.telemetry/learning-diagnostics while retaining nested diagnostics."
  [row]
  (let [d (:diagnostics row {})]
    (merge (select-keys d [:indicators :tm-used-cells :tm-unused-cells
                           :tm-live-cells :tm-burst-rate
                           :tm-prediction-accuracy :sp-used-columns])
           row)))

(defn aggregate
  [shards-dir out-dir & {:keys [commit shard-commit]}]
  (let [shards (read-shards shards-dir)
        rows (vec (map normalize-diagnostic-row (mapcat :rows shards)))
        frozen (frozen-controls)
        scenarios-present (vec (sort-by name (distinct (map :scenario rows))))
        arms-summary (into {}
                           (for [sid scenarios-present]
                             [sid (summarize-rows (filter #(= sid (:scenario %)) rows))]))
        frozen-cmp (into {}
                         (for [sid scenarios-present]
                           [sid (compare-frozen (get arms-summary sid) sid frozen)]))
        diagnostics (into {}
                          (for [sid scenarios-present
                                :let [srows (filter #(= sid (:scenario %)) rows)]]
                            [sid {:learning-diagnostics
                                  (telemetry/learning-diagnostics
                                   srows {:block-size block-size
                                          :window (* 2 block-size)
                                          :min-episodes block-size
                                          :patience 1
                                          :capacity-window block-size
                                          :min-capacity-observations 2})
                                  :runtime (aggregate-runtime-diagnostics srows)}]))
        summary {:schema-version 1
                 :arm arm
                 :seeds seeds
                 :episodes episodes
                 :block-size block-size
                 :arms {arm arms-summary}
                 :frozen-v5-path frozen-v5
                 :frozen-comparisons frozen-cmp
                 :adoption {:adopted? false :status :evaluation-only
                            :note "Informational controlled run; no default/adoption change."}}
        protocol {:schema-version 1
                  :arm arm
                  :seeds seeds
                  :scenarios scenarios
                  :episodes episodes
                  :block-size block-size
                  :frozen-reference frozen-v5
                  :config
                  {:runtime "holon.sensorimotor.runtime"
                   :sensory-frame "4x4 salience/needs frame + visual adapter grid [2 2] buckets 4 active-bits 2"
                   :feature-space "3 visual blocks x 16 bits (48)"
                   :action-space "scenario groups, 12 bits/action"
                   :spatial-pooler "16 columns, activation 0.25"
                   :temporal-memory "16 columns x 1 cell, action-conditioned"
                   :decision "EFE horizon 2 + habitual Q(lambda) + arbiter + skill proposal, planning threshold 0.35"
                   :credit "w-drive 1.0 w-env 1.0 w-feedback 1.0 w-curiosity 0.25"
                   :curiosity "beta 0.5 max 1.0 critical-drive 0.75"
                   :agenda "max-entries 16, floor 0.01, ttl 500, hysteresis 0.1"
                   :grounding "4 active states, outcome bins + event categories, threshold 0.05"
                   :skill "width 16, actions = joint action count, event horizon 1"}
                  :scenario-hashes (into {} (for [sid scenarios-present]
                                              [sid (:config-hash (first (filter #(= sid (:scenario %)) shards)))]))}
        provenance {:schema-version 1
                    :arm arm
                    :source-commit commit
                    :shard-commit shard-commit
                    :frozen-v5-path frozen-v5
                    :evidence :separate-rfn-evaluation
                    :note "Run in a clean committed working tree; latency/run timings are informational."}]
    (write-edn! (str out-dir "/summary.edn") summary)
    (write-edn! (str out-dir "/diagnostics.edn") diagnostics)
    (write-edn! (str out-dir "/protocol.edn") protocol)
    (write-edn! (str out-dir "/provenance.edn") provenance)
    (io/make-parents (str out-dir "/episodes.jsonl"))
    (spit (str out-dir "/episodes.jsonl")
          (str (str/join "\n" (map json/write-str rows)) "\n"))
    (io/make-parents (str out-dir "/report.md"))
    (spit (str out-dir "/report.md")
          (str (str/join "\n" (report-md
                               {:arms {arm arms-summary} :frozen-comparisons frozen-cmp}
                               diagnostics out-dir commit))
               "\n"))
    {:rows (count rows) :summary summary :diagnostics diagnostics}))

(defn- latency-stats [xs]
  {:decisions (count xs)
   :mean-ms (mean xs)
   :median-ms (quantile xs 0.5)
   :p99-ms (quantile xs 0.99)})

(defn measure-latency
  "Measure runtime step and episode-reset wall times across enough episodes
  of one scenario/seed to collect `decisions` non-reset steps."
  [scenario-id seed decisions]
  (let [scenario (sc/load-scenario scenario-id)
        session (sm/sidecar-session scenario seed)
        target (long decisions)]
    (try
      (loop [ep 0 collected [] resets []]
        (if (>= (count collected) target)
          {:scenario (keyword scenario-id) :seed seed :decisions (count collected)
           :runtime-step (latency-stats collected)
           :episode-reset (latency-stats resets)}
          (let [t-reset0 (System/nanoTime)
                r0 (sm/make-runtime scenario session {:seed seed})
                reset-ms (/ (double (- (System/nanoTime) t-reset0)) 1.0e6)
                max-steps (long (or (:max-steps scenario) 200))
                collected' (loop [r r0 n 0 out collected]
                             (if (or (>= n max-steps) (rt/episode-end? r)
                                     (>= (count out) target))
                               out
                               (let [t0 (System/nanoTime)
                                     r' (rt/step r)
                                     ms (/ (double (- (System/nanoTime) t0)) 1.0e6)]
                                 (recur r' (inc n) (conj out ms)))))]
            (recur (inc ep) collected' (conj resets reset-ms)))))
      (finally ((:close! session))))))

(defn -main [& args]
  (let [cmd (first args)
        opts (parse-args (rest args))]
    (case cmd
      "shard"
      (let [scenario-id (keyword (or (:scenario opts) "basic"))
            seed (long (parse-long (str (or (:seed opts) 1))))
            eps (long (parse-long (str (or (:episodes opts) episodes))))
            out (or (:out opts) (str out-dir "/shards/"
                                    (name scenario-id) "-seed" seed ".edn"))
            shard (run-shard scenario-id seed eps)]
        (write-edn! out shard)
        (println "wrote shard" out "rows" (count (:rows shard))))

      "aggregate"
      (let [dir (or (:shards-dir opts) (str out-dir "/shards"))
            out (or (:out-dir opts) out-dir)
            res (aggregate dir out
                           :commit (or (:commit opts)
                                       (System/getenv "RFN_COMMIT"))
                           :shard-commit (or (:shard-commit opts)
                                             (System/getenv "RFN_SHARD_COMMIT")))]
        (println "aggregated" (:rows res) "rows to" out)
        (doseq [sid scenarios]
          (let [s (get-in res [:summary :arms arm sid])]
            (when s
              (println (format "%-18s mean %.3f reached %d/%d"
                               (name sid) (double (:mean-reward s))
                               (long (:reached s)) (long (:n s))))))))

      "latency"
      (let [scenario-id (or (:scenario opts) "defend_the_center")
            seed (long (parse-long (str (or (:seed opts) 1))))
            n (long (parse-long (str (or (:decisions opts) 200))))
            out (or (:out opts) (str out-dir "/latency.edn"))
            res (measure-latency scenario-id seed n)]
        (write-edn! out res)
        (println "wrote latency" out (pr-str res)))

      (do
        (println "usage: jolt -M:rfn {shard|aggregate|latency} [options]")
        (System/exit 2)))))
