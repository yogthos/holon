(require '[holon.columns.frame-topology :as topology] '[holon.columns.frame-api :as f] '[holon.rng :as rng] 'holon.columns.frames-test)
(let [t #(deref (ns-resolve 'holon.columns.frames-test %)) walk (t 'walk) times (atom {}) calls (atom {})
      wrap (fn [n] (let [v (or (some #(get (ns-interns (the-ns (symbol (str "holon.columns.frame-" %)))) n) '[memory inference filing generative]) (ns-resolve 'holon.columns.place-rules n)) g @v] (alter-var-root v (fn [_] (fn [& xs] (let [s (System/nanoTime) out (apply g xs)] (swap! times update n (fnil + 0) (- (System/nanoTime) s)) (swap! calls update n (fnil inc 0)) out))))))
      _ (doseq [n '[settled fits guess-cost run-cost weighed noted ended doubted likeliest retold step lived again begun asking standing-cost]] (wrap n))
      r (rng/make-rng 5) pool (vec (repeatedly 20 #(vec (sort (rng/sample-indices r 150 10))))) cells (for [x (range 3) y (range 3)] [x y])
      rooms (vec (repeatedly 5 (fn [] (zipmap cells (repeatedly #(pool (rng/next-int! r 20)))))))]
  (loop [v 0 s f/nothing]
    (when (< v 5)
      (let [room (rooms (mod v 5)) at (nth cells (rng/next-int! r 9)) t0 (System/nanoTime) s (f/observe s nil (room at))
            [s _] (loop [i 0 s s at at] (if (= i 30) [s at] (let [a (nth [:a :b :c :d] (rng/next-int! r 4)) to (mapv + at (walk a)) to (if (room to) to at)] (recur (inc i) (f/observe s a (room to)) to))))]
        (println "V" v (quot (- (System/nanoTime) t0) 1000000) "ms rules" (mapv (comp :back topology/says) (:held s)) "guesses" (count (:guesses s)) "surprise" (:surprise s))
        (recur (inc v) s))))
  (doseq [[n ns] (sort-by (comp - val) @times)] (println "  " n (quot ns 1000000) "ms" (@calls n) "calls")))
