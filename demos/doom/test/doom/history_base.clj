(ns doom.history-base
  "Select a frozen player without running any of its test games."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [doom.adaptive :as adaptive]
            [doom.exploration-run :as run]
            [doom.retention :as retention]))

(defn player [seed]
  (let [scenario (run/scenario-for :health_gathering :place)
        {:keys [copies train]} (adaptive/train scenario seed :fixed)
        validation (adaptive/evaluate scenario (+ 1000 seed) copies)
        chosen (retention/choose-checkpoint validation)
        saved (get copies chosen)]
    {:seed seed :hash (:config-hash scenario) :chosen chosen
     :train (mapv :score train)
     :validation (mapv #(mapv :score (get validation %)) retention/selection-rounds)
     :policy (mapv vec (:policy-weights saved)) :critic (vec (:critic-weights saved))}))

(defn -main [seed path]
  (io/make-parents path)
  (spit path (json/write-str (player (parse-long seed))))
  (println "selected" seed))
