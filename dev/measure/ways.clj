;; WAYS FILE : how ways between things were counted, and whether going back leads back
(require '[holon.columns.models :as m])
(let [t (read-string (slurp (first *command-line-args*))) {:keys [ways]} ((deref (ns-resolve 'holon.columns.models 'links)) t)]
  (println "WY" (count (:past t)) "visits, begun without an action" (count (remove :came (:past t))) "doubt" (:doubt ways))
  (doseq [[w to] (:came ways)] (println "WY " w "->" (frequencies (mapcat (fn [[k n]] (repeat n (vec (take 2 k)))) to)))))
