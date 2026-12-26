;; line|plane|hexagons|cube|stairs|call|fits|clashes SEED STEPS : the true grid against the one `relations/search` finds, by
;; what the new core makes of all that was sensed. Each price is the surprise and what the relations take to name.
;; `lately` is by the second half, which is what the search goes by, `all` by everything, which decides at the end.
;; Then each relation the search tried, and why it was not taken. A link world has two grids that may be true: the
;; fifth signal not on it, or on an axis of its own.
(require '[holon.columns.frames :as f] '[holon.columns.looks :as looks] '[holon.columns.relations :as relations] 'holon.columns.relations-test 'holon.columns.links-test)
(let [[what seed steps] *command-line-args* seed (parse-long seed) steps (parse-long steps) core #(deref (ns-resolve 'holon.columns.frames %)) links #(deref (ns-resolve 'holon.columns.links-test %)) named (deref (ns-resolve 'holon.columns.relations 'named))
      r (fn [x] (if (number? x) (/ (Math/round (* 10.0 (double x))) 10.0) x))
      grids {"line" [{1 [1] 2 [-1]} (for [x (range 6)] [x]) [[1 2]]]
             "plane" [{1 [1 0] 2 [0 1] 3 [-1 0] 4 [0 -1]} (for [x (range 4) y (range 4)] [x y]) [[1 3] [2 4]]]
             "hexagons" [{1 [1 0] 2 [0 1] 3 [-1 1] 4 [-1 0] 5 [0 -1] 6 [1 -1]} (for [x (range 5) y (range 5) :when (<= 2 (+ x y) 6)] [x y]) [[1 4] [2 5] [3 6] [1 3 5]]]
             "cube" [{1 [1 0 0] 2 [0 1 0] 3 [0 0 1] 4 [-1 0 0] 5 [0 -1 0] 6 [0 0 -1]} (for [x (range 3) y (range 3) z (range 3)] [x y z]) [[1 4] [2 5] [3 6]]]}
      [names signals truths] (if-let [[moves cells truth] (grids what)]
                               (let [[names signals] ((deref (ns-resolve 'holon.columns.relations-test 'walk)) moves cells (count cells) steps seed)] [names signals {"true" truth}])
                               (let [log (atom []) {:keys [names]} ((links 'wander) (partial (links (if (#{"fits" "clashes"} what) 'two-ways 'inside)) (keyword what)) seed (dec steps) {:nothing nil :observe (fn [_ s x] (swap! log conj [s x]) nil) :expected (fn [_ _] nil)})
                                     known (reduce (fn [l [_ x]] (first (looks/learn l x))) looks/nothing @log) [a b c d e] (map names [:a :b :c :d :e])]
                                 [(mapv (fn [[_ x]] (second (looks/learn known x))) @log) (mapv first @log) {"fifth not on it" [(vec (sort [a b])) (vec (sort [c d])) [e]] "fifth on its own axis" [(vec (sort [a b])) (vec (sort [c d]))]}]))
      actions (distinct (remove nil? signals)) log (mapv (fn [s n] [s n n]) signals names)
      base (assoc f/nothing :log log :next-fit (* 2 (count log)) :looks {:looks (into {} (map (fn [n] [n [n]])) (distinct names))})
      times (atom 0) priced (memoize (fn [log moves] (swap! times inc) (try (:surprise ((core 'lived) (assoc base :log log) moves true)) (catch Exception e (println "  failed" (ex-message e)) ##Inf))))
      lately #(priced (subvec log (quot (count log) 2)) %) all #(priced log %) names-cost (fn [relations] (reduce + 0.0 (map #(named % actions) relations)))
      tried (atom []) same? (fn [a b] (let [words (concat (map vector actions) (for [x actions y actions] [x y]) (for [x actions y actions z actions] [x y z])) back? (fn [grid word] (every? #(< (abs (double %)) 1e-6) (reduce #(mapv + %1 %2) (repeat (count (val (first grid))) 0.0) (keep grid word))))]
                                        (and (seq a) (seq b) (= (set (keys a)) (set (keys b))) (every? #(= (back? a %) (back? b %)) words))))
      stills? (deref (ns-resolve 'holon.columns.relations 'stills?))
      ;; `taken` as it is, telling what it does
      taken (fn [relations actions surprise]
              (loop [[word & more] relations held [] best (if (seq relations) (double (surprise (relations/grid actions []))) ##Inf) out []]
                (if (nil? word)
                  (do (swap! tried conj {:held held :cost best :tried out}) [best (when (seq held) (relations/grid actions held))])
                  (let [with (conj held word) before (relations/grid actions held) after (relations/grid actions with)]
                    (cond (empty? after) (recur more held best (conj out [word :nothing-moves]))
                          (= before after) (recur more held best (conj out [word :follows]))
                          (stills? word before after) (recur more held best (conj out [word :stills]))
                          :else (let [cost (+ (double (surprise after)) (names-cost with))]
                                  (if (< cost best) (recur more with cost (conj out [word :taken (r (- cost best))])) (recur more held best (conj out [word :dearer (r (- cost best))])))))))))
      ranked (relations/ranked (vec names) signals) t0 (System/nanoTime)
      grids (doall (with-redefs-fn {(ns-resolve 'holon.columns.relations 'taken) taken} (fn [] (doall (relations/search ranked actions lately)))))
      show (fn [name moves relations] (println " " name "relations" relations "axes" (count (val (first moves))) "| lately" (r (lately moves)) "+ naming" (r (names-cost relations)) "=" (r (+ (lately moves) (names-cost relations))) "| all" (r (all moves)) "with naming" (r (+ (all moves) (names-cost relations)))))]
  (println "GRID" what seed steps "looks" (count (distinct names)) "relations ranked" (count ranked))
  (doseq [[name relations] truths] (show name (relations/grid actions relations) relations))
  (show "no relations" (relations/grid actions []) [])
  (doseq [{:keys [held tried]} @tried]
    (show "found" (relations/grid actions held) held)
    (println "    is" (or (seq (for [[name relations] truths :when (same? (relations/grid actions relations) (relations/grid actions held))] name)) "none of the true ones"))
    (println "    tried" tried)
    (doseq [[name relations] truths word relations :when (not (some #(= word (first %)) tried))] (println "    never tried, not ranked:" name word)))
  (println "  best at the end, by all:" (for [[name relations] truths :when (same? (relations/grid actions relations) (apply min-key all (take 2 grids)))] name) "prices asked" @times (quot (- (System/nanoTime) t0) 1000000000) "s"))
