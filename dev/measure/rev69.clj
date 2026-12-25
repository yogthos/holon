(require '[holon.columns.models :as m] '[clojure.edn :as edn])
(let [t (edn/read-string (slurp (first *command-line-args*))) q #(deref (ns-resolve 'holon.columns.models %)) firm (:firm t) n (count (:log t))
      sh (fn [k s] (println "REV" k "surprise" (:surprise s) "visits" (count (:past s)) (vec (keep identity (for [[id md] (:models s)] [id (:frame md) (:visits md) (into (sorted-map) (map (fn [[k v]] [(mapv long k) v]) (:places md)))])))))]
  (println "REV n" n "firm" firm "next-fit" (:next-fit t) "jumps" (count (filter :came (:past t))) (frequencies (map (fn [[a b]] [(:id a) (mapv long (:at (peek (:path a)))) (:came b) (:id b) (mapv long (:at (first (:path b))))]) (filter (fn [[_ b]] (:came b)) (partition 2 1 (:past t))))))
  (sh "now" t)
  (let [r ((q 'replayed) (assoc t :firm [n n]) (:moves t))] (sh "replayed" r) (println "REV jumps" (count (filter :came (:past r))))
    (let [s ((q 'sorted-out) r)] (sh "sorted" s) (println "REV jumps" (count (filter :came (:past s))))))
  (let [s ((q 'sorted-out) (assoc t :firm [n n]))] (sh "now sorted" s)))
