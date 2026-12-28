;; FILE [BUDGET [MOMENTS]] : what real_log.clj wrote, given to the core on frames moment by moment. BUDGET is EDN and handed on
;; to `observe-transition` as it is, {} if not told. One line of EDN: `:seconds` in all and `:longest` for a moment, both of the
;; processor and not by the clock, and `:nats`, the log probability of all that came, each moment before it was learned from
(require '[clojure.edn :as edn] '[holon.columns.frame-api :as frames])
(let [[file budget moments] *command-line-args* {:keys [world seed] :as lived} (edn/read-string (slurp file)) budget (edn/read-string (or budget "{}"))
      log (cond->> (:moments lived) moments (take (parse-long moments)))
      worked #(/ (.getCurrentThreadCpuTime (java.lang.management.ManagementFactory/getThreadMXBean)) 1.0e9) short #(/ (Math/round (* 1000.0 %)) 1000.0)
      [_ seconds nats] (reduce (fn [[state seconds nats] [signal sensed]]
                                 (let [began (worked) {:keys [state log-likelihood]} (frames/observe-transition state {:signal signal :shows {:look sensed}} budget)]
                                   [state (conj seconds (- (worked) began)) (+ nats log-likelihood)]))
                               [frames/nothing [] 0.0] log)]
  (prn {:world world :seed seed :moments (count log) :budget budget
        :seconds (short (reduce + 0.0 seconds)) :longest (short (reduce max 0.0 seconds)) :nats nats}))
