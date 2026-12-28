(ns holon.agent.efe-model
  "What there is left to learn of a dense action model, row by row. Apart from
  `efe-math`, so that who plans without such a model does not load one."
  (:require [holon.agent.efe-math :as math]
            [holon.free-energy :as fe]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(defn dirichlet-row-novelty
  "Expected parameter information gain about one outcome Dirichlet row from
  one additional outcome draw (closed-form expected entropy difference)."
  ^double [model action state]
  (math/dirichlet-novelty (belief/outcome-row-alphas model action state)))

(defn transition-dirichlet-row-novelty
  "Expected parameter information gain for one transition Dirichlet row."
  ^double [model action state]
  (fe/to-learn (belief/transition-alphas model action state)))

(defn transition-table
  "Rows and novelty of all transitions, as [action][state]."
  [model]
  (let [table (belief/transition-table model)]
    {:transition-rows (mapv #(mapv :row %) table)
     :transition-novelty (mapv (fn [rows] (mapv #(fe/to-learn (:alphas %)) rows)) table)}))

(defn modality-dirichlet-row-novelty
  "Expected parameter information gain for one modality Dirichlet row."
  ^double [model modality action state]
  (math/dirichlet-novelty
   (belief/modality-row-alphas model modality action state)))

(defn dirichlet-parameter-novelty
  "Public helper: posterior Dirichlet parameter novelty for (action,state)."
  [model action state]
  (dirichlet-row-novelty model action state))
