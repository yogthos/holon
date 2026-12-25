;; The distances of rayforce.c in plain Jolt, with maps and a sorted set
(defn- near [side]
  (into {} (for [x (range side) y (range side)]
             [(+ (* x side) y)
              (vec (for [[i [dx dy]] (map-indexed vector [[1 0] [-1 0] [0 1] [0 -1]])
                         :let [a (+ x dx) b (+ y dy)]
                         :when (and (< -1 a side) (< -1 b side))]
                     [(+ (* a side) b) (+ 1.0 (/ (mod (+ (* x 7) (* y 13) i) 5) 10.0))]))])))

(defn- distances [near]
  (loop [open (sorted-set [0.0 0]) best {0 0.0} done #{}]
    (if-let [[so-far at :as entry] (first open)]
      (if (done at)
        (recur (disj open entry) best done)
        (let [[open best] (reduce (fn [[open best] [to cost]]
                                    (let [sum (+ so-far cost)]
                                      (if (< sum (get best to ##Inf))
                                        [(conj open [sum to]) (assoc best to sum)]
                                        [open best])))
                                  [(disj open entry) best] (near at))]
          (recur open best (conj done at))))
      best)))

(doseq [side [5 32 100]]
  (let [near (near side) times (if (< side 10) 100 3) rows (count (distances near)) start (System/nanoTime)]
    (dotimes [_ times] (distances near))
    (println (format "jolt     places %6d  distances from one %9.4f ms  rows %d"
                     (* side side) (/ (- (System/nanoTime) start) (* times 1e6)) rows))))
