;; TRUTH4 FILE : the true map of the two-door world (one thing, places from the moves) against what was found
(require '[holon.bench.learning :as l] '[holon.columns.models :as m] '[clojure.edn :as edn])
(let [t (edn/read-string (slurp (first *command-line-args*))) world ((get l/seeded-worlds :two-doors) 203) q #(deref (ns-resolve 'holon.columns.models %))
      log (:log t) n (count log) t (assoc t :firm [n n]) episodes (reduce (fn [es [a :as e]] (if (nil? a) (conj es [e]) (conj (pop es) (conj (peek es) e)))) [] log)
      d (fn [f a] (mapv (fn [x y] (double (- x y))) (:state ((:move world) f (first a))) f))
      moves (into {} (for [a (distinct (keep first log))] [a (first (sort-by #(- (reduce + (map abs %))) (map #(d % a) [[1 1] [4 1]])))])) turns ((q 'turns-of) moves)
      starts (loop [k 0 out []] (if (= k (count episodes)) out (recur (inc k) (conj out ((:start world) k)))))
      truth (loop [[e & more] episodes [s & ss] starts st (assoc t :moves moves :turns turns :models {} :past [] :next 0 :frames 1 :turned {} :hypotheses [] :steps 0)]
              (let [h (loop [[[a _ look] & steps] e state s h {:id 0 :turn (first turns) :came nil :cost 0.0 :model (get-in st [:models 0] {:places {} :walls {} :visits 0 :frame 0})}]
                        (if-not look h (let [now (if a (:state ((:move world) state (first a))) state) at (mapv double now) was (mapv double state)]
                          (recur steps now ((q 'shown) (assoc h :then (cond (nil? a) [at look nil] (not= at was) [at look [[was a] 1] false nil] :else [at look [[was a] 0] false a])))))))]
                (if (seq more) (recur more ss ((q 'left) (-> st (assoc :hypotheses [h] :next 1) (update :steps + (count e))))) (assoc st :hypotheses [h] :steps n :next 1))))
      sh (fn [k s] (println "T4" k (:surprise s) "jumps" (count (filter :came (:past s))) (for [[id md] (:models s)] [id (:frame md) (:visits md) (count (:places md)) (count (filter #(< 1 (count %)) (vals (:places md))))])))]
  (println "T4 episodes" (count episodes) "moves" moves "steps" n "truth places" (into (sorted-map) (:places (get-in truth [:models 0]))))
  (sh "true" ((q 'sorted-out) truth)) (sh "found" ((q 'sorted-out) t))
  (let [r ((q 'replayed) (assoc t :firm [n n]) moves)] (sh "replayed on true moves" r) (sh "and sorted" ((q 'sorted-out) r))))
