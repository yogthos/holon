(require '[holon.bench.learning :as l] '[holon.sensorimotor.runtime :as rt] '[holon.columns.models :as m])
(let [seed (parse-long (first *command-line-args*)) world ((get l/seeded-worlds :signpost) seed :mixed? true) p #(deref (ns-resolve 'holon.bench.learning %))
      r3 #(/ (Math/round (* 100.0 (double %))) 100.0)
      steps (atom []) plain m/observe
      cur (atom nil)
      _ (alter-var-root #'m/observe (fn [_] (fn [& args] (let [out (apply plain args)]
           (swap! steps conj {:true @cur :action (second args) :look (peek (peek (:log out))) :next-fit? (not= (:next-fit (first args)) (:next-fit out))
             :hyps (mapv (fn [h] [(:id h) (mapv long (:at h)) (:look h) (r3 (:cost h)) (count (:ended h)) (count (:path h))]) (take 6 (:hypotheses out))) :things (count (:models out))}) out))))
      play1 (fn [r] (reset! cur (:state (:env r))) (rt/step r))
      ag (loop [r (rt/make-runtime (assoc ((p 'agent-opts) world seed {:frames? true}) :env ((p 'env-spec) world seed 0))) n 0]
           (if (= n 60) r (let [r2 (play1 r)] (recur r2 (if (rt/episode-end? r2) (inc n) n)))))
      t (:frame-tracker ag) h (first (:hypotheses t))
      visits (conj (into (:past t) (:ended h [])) h)]
  (println "FI food" (map (fn [room] [room (:food world)]) [0 1]) "steps" (count @steps) "log" (count (:log t)))
  (spit (str "target/measure/filed" seed ".edn") (pr-str {:steps @steps :visits (mapv #(select-keys % [:id :came :turn :path]) visits)}))
  (loop [[v & more] visits i 0 from 0]
    (when v
      (let [n (count (:path v)) mine (subvec @steps (min from (count @steps)) (min (+ from n) (count @steps)))]
        (println "FI visit" i "from" from "len" n "came" (:came v) "filed" (:id v) "true" (frequencies (map (comp first :at :true) mine)) "ats" (map (comp :at :true) (take 9 mine)) "looks" (map :look (take 9 (:path v))))
        (recur more (inc i) (+ from n))))))
