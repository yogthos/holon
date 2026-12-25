(require '[holon.bench.learning :as l] '[clojure.edn :as edn])
(let [seed 72 {:keys [steps visits]} (edn/read-string (slurp "target/measure/filed72.edn")) world ((get l/seeded-worlds :signpost) seed :mixed? true) draw @(ns-resolve 'holon.bench.learning 'draw)
      starts (keep-indexed (fn [i s] (when (nil? (:action s)) i)) steps)
      room-at (fn [i] (let [k (dec (count (take-while #(<= % i) starts)))] (first ((:start world) (draw seed k 1024)))))
      filed (vec (mapcat (fn [v] (map (fn [e] [(:id v) (mapv long (:at e)) (:look e)]) (:path v))) visits)) froms (reductions + 0 (map #(count (:path %)) visits))
      wrong (for [i (range (count steps))] [(room-at i) (first (filed i))])
      names (update-vals (group-by first (keep-indexed (fn [i [r f]] (when (#{34 37} (peek (filed i))) [(peek (filed i)) r])) wrong)) (comp frequencies (partial map second)))]
  (println "FA sign look -> true room" names)
  (println "FA steps [true filed]" (frequencies wrong))
  (println "FA food (36) by [true filed place]" (frequencies (keep-indexed (fn [i [r f]] (when (= 36 (peek (filed i))) [r f (second (filed i))])) wrong)))
  (println "FA visits split inside an episode" (count (filter :came visits)) "ways" (frequencies (keep (fn [[a b]] (when (:came b) [(:id a) (:look (peek (:path a))) (:came b) (:id b) (:look (first (:path b)))])) (partition 2 1 visits))))
  (let [first-split (first (keep (fn [[v f]] (when (:came v) f)) (map vector visits froms)))]
    (println "FA first split at step" first-split)
    (doseq [i (range (- first-split 14) (+ first-split 7))] (println "FA" i "true" (room-at i) "a" (:action (steps i)) "look then" (:look (steps i)) "filed now" (filed i) "things" (:things (steps i)) "guesses then" (:hyps (steps i))))))
