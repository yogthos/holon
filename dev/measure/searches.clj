;; WORLD SEED STEPS [VISIT] : every search for a grid, once as it is, and once with each grid gone through to its end. The
;; walk is cut into visits of so many steps, if that is told (worlds.clj).
;;
;; A pass is left once the visits that are over cost more on that grid than it may cost to win. For each that was left:
;; the grid, by how many guesses, after how many steps, what the visits that are over cost by then, and what it might
;; have cost at most. SAME tells whether both chose the same grid at the same price in every search, and end with the
;; same frames, links and price. `tried` counts the searches in which both asked for the same grids
(load-file "dev/measure/worlds.clj")

(defn lived
  "The agent after the walk, and what it did in each search. `whole?` if nothing is left out."
  [walk whole?]
  (let [through (core 'lived) again (core 'again) hind (core 'in-hindsight) now (atom nil) searches (atom []) start (System/nanoTime) named #(into (sorted-map) %)
        state (with-redefs-fn {(ns-resolve 'holon.columns.frames 'lived)
                               (fn [state moves leads? & [most]]
                                 (let [out (through state moves leads? (when-not whole? most))]
                                   (swap! now conj {:grid (named moves) :guesses (:most state) :steps (count (:log out)) :left? (< (count (:log out)) (count (:log state))) :over (:cost (:before out)) :most most}) out))
                               (ns-resolve 'holon.columns.frames 'again)
                               (fn [state] (reset! now []) (let [{:keys [rules] :as out} (again state)] (swap! searches conj {:at (count (:log state)) :chosen (named (:moves rules)) :relations (set (:relations rules)) :nats (round (hind out)) :passes @now}) out))}
                #(reduce (fn [state [signal _ sensed]] (f/observe state signal sensed)) f/nothing walk))]
    {:searches @searches :frames (f/outline state) :links (frequencies (map (fn [[from signal to n]] [(:shows from) signal (:shows to) n]) (f/links state))) :nats (round (hind state)) :grid (:moves state) :took (quot (- (System/nanoTime) start) 1000000000)}))

(let [[world seed steps visit] *command-line-args*]
  (if (= world "all") (println (str/join " " all-worlds) "and slip- before each")
    (let [{:keys [walk relations]} (walk-of world (parse-long seed) (parse-long steps)) walk (cond-> walk visit (in-visits (parse-long visit))) as-it-is (lived walk false) whole (lived walk true)
          chosen (fn [life] (map #(select-keys % [:at :chosen :relations :nats]) (:searches life))) tried (fn [life] (map #(set (map (juxt :grid :guesses) (:passes %))) (:searches life))) end #(select-keys % [:frames :links :nats])
          left (mapcat (fn [{:keys [at passes]}] (keep #(when (:left? %) (assoc % :at at)) passes)) (:searches as-it-is))]
      (doseq [{:keys [at grid guesses steps over most]} left] (println "  left at" at "moments:" grid "by" guesses "guesses after" steps "| over" (round over) "might cost" (round most)))
      (doseq [[a b] (map vector (chosen as-it-is) (chosen whole)) :when (not= a b)] (println "  OTHER CHOICE" a "| whole" b))
      (println "SEARCHES" world seed steps (or visit "-") (if (and (= (chosen as-it-is) (chosen whole)) (= (end as-it-is) (end whole))) "SAME" "DIFFERENT") "| searches" (count (:searches whole)) "tried" (count (filter true? (map = (tried as-it-is) (tried whole))))
               "| passes" (reduce + (map (comp count :passes) (:searches whole))) "left" (count left) "| grid" (if (same-grid? (:grid as-it-is) (true-grid relations)) "true" "other") "| frames" (:frames as-it-is) "links" (reduce + 0 (vals (:links as-it-is))) "nats" (:nats as-it-is)
               "|" (:took as-it-is) "s for" (:took whole)))))
