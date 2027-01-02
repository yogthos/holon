(require '[holon.bench.objects :as o] '[holon.columns.models :as m])
(let [rec m/recognized n (atom 0) lens (atom {}) t0 (System/nanoTime)]
  (with-redefs [m/recognized (fn [t] (let [r (rec t) h (first (:hypotheses t)) k (count (:path h)) i (swap! n inc)]
                               (when (and (< 5 i 900) (#{4 8 14 25} k) (< (second r) 0.95) (< (get @lens k 0) 5)) (swap! lens update k (fnil inc 0))
                                 (println "OD" k r (map (juxt first (comp :visits second)) (:models t)) (vec (for [h (take 5 (:hypotheses t))] [(if (contains? (:models t) (:id h)) (:id h) [:new (:id h)]) (mapv long (:at h)) (/ (Math/round (* 100.0 (:cost h))) 100.0) (:frame (:model h)) (when (:ended h) [:ended (map (juxt :id (comp count :path)) (:ended h))]) (:came h)])))) r))]
    (let [r (o/asking (assoc (o/cases "similar") :seed (parse-long (first *command-line-args*)) :tries 40))] (println "OD" r))))
