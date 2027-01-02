(ns holon.agent.hierarchy-portal
  "Build empirical transition rows for top-down portal diffusion, one for each
  action that was tried. Level 1 uses what the action model counted, by the names
  of the states. Higher levels use child-level semi-Markov transition counts."
  (:require [holon.agent.graph :as graph]
            [holon.agent.grounding :as grounding]
            [holon.agent.inference-control :as ctrl]))

(set! *unchecked-math* true)

(defn- state-rows [{:keys [states actions transition-counts]} registry]
  (let [S (long states) names (mapv #(grounding/slot-name registry %) (range S))]
    (ctrl/rows-by-action
     (into {} (for [a (range (long actions)) s (range S)
                    :let [base (* (+ (* (long a) S) (long s)) S)]]
                [[(names s) a]
                 (into {} (for [t (range S)
                                :let [n (double (get transition-counts (+ base (long t)) 0.0))]
                                :when (pos? n)]
                            [(names t) n]))])))))

(defn- pooled-rows
  "Of all actions together, if nobody tells them apart."
  [counts]
  (:rows (graph/transition-graph
          {:states (distinct (concat (keys counts) (mapcat keys (vals counts)))) :counts counts}
          {:min-edge-count 1.0e-12})))

(defn graph-rows [coord level-index ctx]
  (if (= 1 (long level-index))
    (if-let [model (:action-model ctx)]
      (state-rows model (get-in coord [:levels 0 :registry]))
      (pooled-rows (get-in coord [:consolidation :partitioner :counts] {})))
    (ctrl/empirical-rows (get-in coord [:levels (dec (long level-index))]))))

(defn selection-ctx [coord level-index ctx]
  (let [steps (get-in coord [:config :top-down :portal-diffusion-steps] 0)]
    (if (pos? (long steps))
      (assoc ctx :portal-rows (graph-rows coord level-index ctx))
      ctx)))
