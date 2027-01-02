;; the door test on another seed
(require '[holon.columns.frame-api :as f] '[holon.rng :as rng] 'holon.columns.frames-test)
(let [t #(deref (ns-resolve 'holon.columns.frames-test %)) seed (parse-long (first *command-line-args*)) r (rng/make-rng seed) look #(vec (sort (rng/sample-indices r 150 10))) room (fn [] (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look)))
      one [(look) (look)] a (room) b (room) [once] ((t 'lived) r ((t 'nothing) (vals a) (vals b) one) a [1 1] one [0 0] 300 true) [twice] ((t 'lived) r once b [2 1] one [0 0] 300 true)]
  (println "DOOR" seed (f/outline once) (f/outline twice)))
