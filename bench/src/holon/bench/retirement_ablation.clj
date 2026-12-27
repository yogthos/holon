(ns holon.bench.retirement-ablation
  "Post-cutover empirical retirement ablations for competing model-free
  proposal/loop surfaces alongside the unified hierarchical active-inference
  runtime. The base has all of these loops. Each arm but the frozen and the
  random control is without one, or has one more. Runs paired held-out seeds on
  deterministic offline Doom-shaped and multi-room stand-ins, records
  per-scenario and aggregate paired contrasts, and writes canonical
  `bench/results/retirement-ablation/summary.edn`.

  Runner: jolt -A:bench -m holon.bench.retirement-ablation [out-dir]."
  (:require [holon.bench.hierarchical-inference :as hi]
            [holon.bench.hierarchical-inference-engine :as engine]))

(set! *unchecked-math* true)

(def seeds [31 32 33 34 35])
(def episodes 20)
(def scenarios [:basic :health_gathering :defend_the_center
                :wide_multiroom :multi_room_sparse])
(def default-out-dir "bench/results/retirement-ablation")

(def arms
  (mapv #(merge {:loops [:arbiter :skill :consolidation]} %)
        [{:arm :hierarchical}
         {:arm :frozen-hierarchical :freeze? true}
         {:arm :random-exploration :random? true}
         {:arm :no-habit-prior
          :hinf {:combine {:log-habitual-weight 0.0 :log-habitual-warmup 0.0}}}
         {:arm :no-arbiter :loops [:skill :consolidation]}
         {:arm :no-skill-influence
          :hinf {:combine {:log-skill-weight 0.0}}}
         {:arm :no-skill-loop :loops [:arbiter :consolidation]}
         {:arm :posterior-distill
          :runtime-config {:habitual-distill-rate 0.5
                           :habitual-distill-min-confidence 0.3
                           :habitual-distill-min-margin 0.0
                           :habitual-distill-max-uncertainty 1.0
                           :habitual-distill-max-delta 0.05}}]))

(defn- matrix-opts [opts]
  (merge {:seeds seeds :episodes episodes
          :arms arms :scenarios scenarios}
         (or opts {})))

(defn- scenario-seed-mean [scens kinds label seed]
  (let [vs (for [kind kinds
                 :let [v (get-in scens [kind :arms label :per-seed seed])]]
             (if (number? v) (double v) 0.0))]
    (/ (reduce + 0.0 vs) (double (max 1 (count kinds))))))

(defn- aggregate-contrast [scens seed-list arm]
  (let [kinds (vec (keys scens))
        a (mapv #(scenario-seed-mean scens kinds :hierarchical %) seed-list)
        b (mapv #(scenario-seed-mean scens kinds arm %) seed-list)]
    (assoc (engine/call :paired-ci a b)
           :arm-a :hierarchical :arm-b arm)))

(defn- contrast-map [run-arms scens seed-list]
  (into {}
        (for [arm (remove #{:hierarchical} (map :arm run-arms))]
          [arm (aggregate-contrast scens seed-list arm)])))

(defn run-all
  ([] (run-all {}))
  ([opts]
   (let [run-arms (vec (or (:arms opts) arms))
         seed-list (vec (or (:seeds opts) seeds))
         run-scenarios (vec (or (:scenarios opts) scenarios))
         matrix (hi/run-matrix
                 (matrix-opts
                  (assoc opts :arms run-arms :seeds seed-list
                         :scenarios run-scenarios)))
         scens (:scenarios matrix)]
     (assoc matrix
            :benchmark :post-cutover-retirement
            :arms (mapv :arm run-arms)
            :scenarios (into {} (map (fn [k] [k (get scens k)]) run-scenarios))
            :aggregate-contrasts
            (contrast-map run-arms scens seed-list)))))

(defn run-and-write!
  ([out-dir] (run-and-write! out-dir (run-all)))
  ([out-dir summary]
   (engine/write-canonical! (str out-dir "/summary.edn") summary)
   summary))

(defn -main [& args]
  (let [dir (or (first args) default-out-dir)
        summary (run-and-write! dir)]
    (println "retirement-ablation summary:" dir)
    (doseq [[arm c] (:aggregate-contrasts summary)]
      (println (name arm) "mean" (:mean c) "lo" (:lo c) "hi" (:hi c)))
    (flush)))
