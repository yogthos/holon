;; ORDER FILE which.. : go through the episodes in another order, put the visits back in the order they happened, then sort out
(require '[holon.columns.models :as m] '[holon.rng :as rng] '[clojure.edn :as edn])
(let [[f & which] *command-line-args* t (edn/read-string (slurp f)) q #(deref (ns-resolve 'holon.columns.models %)) log (:log t) n (count log) t (assoc t :firm [n n])
      eps (vec (reduce (fn [es [a :as e]] (if (nil? a) (conj es [e]) (conj (pop es) (conj (peek es) e)))) [] log)) idx (range (count eps))
      shuffled (fn [seed] (let [r (rng/make-rng seed)] (sort-by (fn [_] (rng/next-double! r)) idx)))
      orders {"forward" idx "backward" (reverse idx) "longest" (sort-by #(- (count (eps %))) idx) "r1" (shuffled 1) "r2" (shuffled 2) "r3" (shuffled 3) "r4" (shuffled 4)}
      sh (fn [s] [(/ (Math/round (* 10.0 (:surprise s))) 10.0) (vec (for [[_ md] (:models s)] [(:visits md) (count (:places md)) (count (filter #(< 1 (count %)) (vals (:places md))))]))])]
  (doseq [k which]
    (let [order (vec (orders k)) r ((q 'replayed) (assoc t :log (vec (mapcat eps order))) (:moves t))
          h (first (:hypotheses r)) visits (-> (:past r) (into (:ended h [])) (conj (dissoc h :ended)))
          ;; which visits belong to which episode
          groups (vec (reduce (fn [gs v] (if (nil? (:came v)) (conj gs [v]) (conj (pop gs) (conj (peek gs) v)))) [] visits)) back (vec (mapcat second (sort-by first (map vector order groups))))
          whole (reduce (fn [st v] ((q 'left) (assoc st :hypotheses [v]))) r []) st (reduce (fn [st h] ((q 'left) (assoc st :hypotheses [h]))) r (conj (:ended h []) (dissoc h :ended)))
          past (:past st) gs (vec (reduce (fn [gs v] (if (nil? (:came v)) (conj gs [v]) (conj (pop gs) (conj (peek gs) v)))) [] past)) past (vec (mapcat second (sort-by first (map vector order gs))))
          ;; the last visit goes on: it is taken out of what is known again
          v (peek past) known (get-in st [:models (:id v)]) ready (assoc st :log log :past past :hypotheses [])
          held ((q 'without) ready v) o ((q 'sorted-out) (assoc held :past (pop past) :hypotheses [(assoc v :cost 0.0 :model (or (get-in held [:models (:id v)]) {:places {} :walls {} :visits 0 :frame (:frame known)}) :at (:at (peek (:path v))) :look (:look (peek (:path v))))]))]
      (println "OR" k "gone through" (sh r) "sorted out" (sh o)))))
