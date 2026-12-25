;; TRUTH FILE SEED mixed|plain : surprise with the true rooms as two rows of one frame, step by step where it is paid
(require '[holon.bench.learning :as l] '[holon.columns.models :as m] '[clojure.edn :as edn])
(let [[f s mixed] *command-line-args* seed (parse-long s) t (edn/read-string (slurp f)) world ((get l/seeded-worlds :signpost) seed :mixed? (= mixed "mixed")) q #(deref (ns-resolve 'holon.columns.models %)) draw @(ns-resolve 'holon.bench.learning 'draw)
      log (:log t) n (count log) episodes (reduce (fn [es [a :as e]] (if (nil? a) (conj es [e]) (conj (pop es) (conj (peek es) e)))) [] log)
      go (fn [f a] (second (:state ((:move world) [0 f] (first a))))) d (fn [f a] (mapv (fn [x y] (double (- x y))) (go f a) f))
      moves (into {} (for [a (distinct (keep first log))] [a (let [v (d [0 0] a)] (if (= [0.0 0.0] v) (d [0 -1] a) v))])) turns ((q 'turns-of) moves)
      truth (loop [k 0 [e & more] episodes st (assoc t :moves moves :turns turns :models {} :past [] :next 0 :frames 1 :turned {} :hypotheses [] :steps 0 :ids {})]
              (let [[room _ :as start] ((:start world) (draw seed k 1024)) ids (:ids st) id (get ids room (count ids)) known? (contains? ids room) st (assoc-in st [:ids room] id)
                    h (loop [[[a sensed look] & steps] e state start h {:id id :turn (first turns) :came nil :cost 0.0 :model (get-in st [:models id] {:places {} :walls {} :visits 0 :frame 0})}]
                        (if-not look h
                          (let [now (if a (:state ((:move world) state (first a))) state) at (mapv double (second now)) was (mapv double (second state))]
                            (recur steps now ((q 'shown) (assoc h :then (cond (nil? a) [at look nil] (not= at was) [at look [[was a] 1] false nil] :else [at look [[was a] 0] false a])))))))]
                (if (seq more) (recur (inc k) more ((q 'left) (-> st (assoc :hypotheses [h]) (update :steps + (count e))))) (assoc st :hypotheses [h] :steps n))))
      sh (fn [k s] (println "TRUTH" k (:surprise s) "jumps" (count (filter :came (:past s))) (for [[id md] (:models s)] [id (:frame md) (:visits md) (into (sorted-map) (map (fn [[k v]] [(mapv long k) v]) (:places md)))])))]
  (doseq [firm [[n n] [n 0] [0 0]]]
    (let [so (q 'sorted-out)] (sh ["true rooms" firm] (so (assoc truth :firm firm))) (sh ["found" firm] (so (assoc t :firm firm))))))
