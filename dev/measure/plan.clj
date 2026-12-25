;; PLAN FILE ID X Y : what the chart says of a place of a thing in a saved memory
(require '[holon.columns.atlas :as atlas] '[holon.columns.models :as m])
(let [[f id x y] *command-line-args* t (read-string (slurp f)) id (parse-long id) at [(parse-double x) (parse-double y)] model (get-in t [:models id])
      t (assoc t :hypotheses [{:id id :turn (first (:turns t)) :model model :at at :look (key (apply max-key val (get-in model [:places at]))) :cost 0.0 :path [] :last {}}])
      {:keys [here places]} (atlas/chart t) short (fn [k] (if (vector? k) [(first k) (nth k 2) (nth k 3)] k))]
  (println "PL walls" (filter (fn [[[p _] _]] (= p at)) (:walls model)))
  (doseq [k (keys here) :let [e (places k)]] (println "PL" (short k) "next" (update-vals (:next e) short) "perhaps" (update-vals (:perhaps e) (fn [[k p]] [(short k) p])) "untried" (:untried e))))
