;; JUMP FILE : replays a saved state; at each way learned between things of one frame that the grid contradicts, what else was open
(require '[holon.columns.models :as m])
(let [t (read-string (slurp (first *command-line-args*))) q #(deref (ns-resolve 'holon.columns.models %)) f (q 'follow) moves (:moves t)
      n (count (:log t)) z #(/ (Math/round (* 100.0 (double %))) 100.0) sh (fn [h] [(:id h) (mapv long (:at h)) (:look h) (z (:cost h)) (count (:ended h)) (count (:path h))])]
  (doseq [firm [(:firm t)]]
    (loop [s (assoc t :firm firm :moves moves :turns ((q 'turns-of) moves) :turned {} :models {} :next 0 :frames 0 :hypotheses [] :past [] :steps 0 :surprise 0.0) [[a sensed] & more] (:log t) i 0 shown 0]
      (if (nil? sensed)
        (println "JP end surprise" (z (:surprise s)) "things" (map (fn [[i md]] [i (:frame md) (:visits md)]) (:models s)))
        (let [s2 (f s a sensed) h (first (:hypotheses s2)) prev (first (:hypotheses s)) jump? (and a prev (:came h) (= 1 (count (:path h))))]
          (when (and jump? (< shown 7))
            (println "JP" i "action" a "in map" (get (:turn prev) a) "from" (sh prev) "frame" (get-in s2 [:models (:id prev) :frame] (get-in prev [:model :frame])) "grid" (when-let [mv (moves (get (:turn prev) a))] (mapv (comp long +) (:at prev) mv)))
            (println "JP     now" (map sh (take 6 (:hypotheses s2))) "frames" (map (fn [h] (get-in h [:model :frame])) (take 6 (:hypotheses s2))) "leave" (z (* 100 (((q 'leaving) (update s :past into (:ended prev))) prev a))) "%"))
          (recur s2 more (inc i) (if jump? (inc shown) shown)))))))
