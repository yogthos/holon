;; WHY SEED : random signs. What the planner made of each action where the agent stays at a place for the third time
(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.agent.frame-plan :as fp])
(let [seed (parse-long (first *command-line-args*)) world ((get l/seeded-worlds :signpost) seed :mixed? true) p #(deref (ns-resolve 'holon.bench.learning %))
      seen (atom nil) plain fp/outlook r3 #(if (number? %) (/ (Math/round (* 1000.0 (double %))) 1000.0) %)
      _ (alter-var-root #'fp/outlook (fn [f] (fn [state chart model opts index] (let [out (f state chart model opts index)] (reset! seen [state chart model opts index out]) out))))
      ag ((p 'moved-to) (first ((p 'play) (rt/make-runtime (assoc ((p 'agent-opts) world seed {:frames? true}) :env ((p 'env-spec) world seed 0))) 60)) ((p 'env-spec) world seed 1000000))
      show (fn [w {:keys [here actions]}] (println "WHY" w "here" (r3 here) (into (sorted-map) (update-vals actions (fn [{:keys [step ahead]}] {:step (r3 (get-in step [:terms :total-efe])) :ahead (r3 ahead) :sum (r3 (+ (get-in step [:terms :total-efe]) ahead))})))))]
  (loop [r ag n 0 same 0 shown 0]
    (when (and (< n 12) (< shown 2))
      (let [r2 (rt/step r) stuck? (= (:state (:env r)) (:state (:env r2))) same (if stuck? (inc same) 0) [state chart model opts index out] @seen]
        (if (= same 2)
          (let [{:keys [here places]} chart sh (fn [k] (if (vector? k) [(first k) (mapv long (nth k 2)) (nth k 3)] k))]
            (println "WHY episode" n "at" (:state (:env r)) "did" (:prev-action r2) "believes" (map (fn [[k p]] [(sh k) (r3 p)]) here) "index" (into {} (map (fn [a] [a (index a)]) (keys (:next (places (key (first here))))))))
            (doseq [[k _] here] (println "WHY   " (sh k) "next" (update-vals (:next (places k)) sh)))
            (show "as it was" out) (doseq [[k _] here [a to] (:next (places k))] (println "WHY      then" (sh k) a (sh to) "->" (update-vals (:next (places to)) sh) "untried" (:untried (places to)) "perhaps" (update-vals (:perhaps (places to)) (fn [[k p]] [(sh k) (r3 p)]))))
            (doseq [[k _] here] (show (str "only " (sh k)) (plain state (assoc chart :here {k 1.0}) model opts index)))
            (println "WHY opts" (select-keys opts [:horizon :gamma :info-gain-weight :parameter-novelty-weight :intrinsic-weight]))
            (println "WHY policy" (into {} (filter (fn [[k v]] (and (re-find #"efe|policy|prob|value|habit" (str k)) (< (count (pr-str v)) 400))) r2)))
            (recur r2 (if (rt/episode-end? r2) (inc n) n) same (inc shown)))
          (recur r2 (if (rt/episode-end? r2) (inc n) n) (if (rt/episode-end? r2) 0 same) shown))))))
