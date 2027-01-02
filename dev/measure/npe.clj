(require '[holon.bench.objects :as o] '[holon.columns.models :as m])
(let [n (atom 0) last* (atom nil) e (assoc (o/engines "models") :observe (fn [t a s] (reset! last* [t a s]) (swap! n inc) (m/observe t a s)))
      [w s st] *command-line-args*]
  (try (println "NPE none" (:epochs (o/run e (assoc (merge (o/cases w) (o/cases "untold")) :epochs 2 :seed (parse-long s) :steps (parse-long st)))))
       (catch Throwable x
         (let [[t a s] @last*] (println "NPE at" @n (.getMessage x) "action" a "firm" (:firm t) "moves" (:moves t) "models" (update-vals (:models t) #(dissoc % :places :walls :ways :changes)))
           (doseq [f '[mistaken? again follow sorted-out agreed]] (when-let [v (ns-resolve 'holon.columns.models f)] (try (case f follow (do (v t a s) nil) nil) (println "NPE" f "ok") (catch Throwable y (println "NPE" f "fails")))))
           (try (m/expected t a) (println "NPE expected ok") (catch Throwable y (println "NPE expected fails")))
           (doseq [l (take 14 (map str (.getStackTrace x)))] (println "NPE tr" l)))))) 
