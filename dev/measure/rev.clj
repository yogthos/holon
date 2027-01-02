;; REV FILE : goes through a saved state once more
(require '[holon.columns.models :as m])
(let [t (read-string (slurp (first *command-line-args*))) q #(deref (ns-resolve 'holon.columns.models %)) show (fn [w s] (println "REV" w "surprise" (:surprise s) "visits" (sort-by - (map :visits (vals (:models s))))))
      _ (show "saved" t) s (System/nanoTime) a ((q 'again) t)]
  (show "again" a) (println "REV" (quot (- (System/nanoTime) s) 1000000000) "s")
  (doseq [[i md] (:models a)] (println "REV  " i (:frame md) (:visits md) (into (sorted-map) (map (fn [[k v]] [(mapv long k) v]) (:places md))))))
