;; fits|clashes SEED STEPS : two ways by one signal from a room into another (`two-ways` in links_test), in the
;; new core's own terms. For the grid of the walking signals and for one with an axis for the fifth as well:
;; - what the core finds: online surprise, links missing, invented and held twice, by what is shown at both ends
;; - what the truth costs: the same steps through the same code, but only the guess that goes the true way is kept.
;;   There are two truths: two frames and four links, or one frame with the rooms as layers, where one way is a step along
;;   the axis and the others are links. The layer can lie by either pair of ways. The core can not say that a way leads to
;;   a place of a known frame that it has not seen yet. The truth may, for one place more to choose from. `unseen` tells when.
;; - how what the core finds parts from the truth: the steps where a place is taken for another one for the first time
;; `end` is the best guess priced once with all that is known at the end, `grid` what `relations` takes to name the grid
(require '[holon.columns.frames :as f] '[holon.columns.looks :as looks] 'holon.columns.links-test)
(let [[what seed steps] *command-line-args* t #(deref (ns-resolve 'holon.columns.links-test %)) core #(deref (ns-resolve 'holon.columns.frames %))
      trail (atom []) log (atom []) round (fn [x] (/ (Math/round (* 10.0 (double x))) 10.0))
      of (fn [r] (let [{:keys [start go] :as w} ((t 'two-ways) (keyword what) r)] (reset! trail [start]) (assoc w :go (fn [at a] (let [to (go at a)] (swap! trail conj to) to)))))
      {:keys [names]} ((t 'wander) of (parse-long seed) (parse-long steps) {:nothing nil :observe (fn [_ s x] (swap! log conj [s x]) nil) :expected (fn [_ _] nil)})
      lived @trail known (reduce (fn [l [_ x]] (first (looks/learn l x))) looks/nothing @log) log (mapv (fn [[s x]] [s x (second (looks/learn known x))]) @log)
      [a b c d e] (map names [:a :b :c :d :e]) flat {a [0.0 1.0] b [0.0 -1.0] c [1.0 0.0] d [-1.0 0.0]} deep (assoc (update-vals flat #(conj % 0.0)) e [0.0 0.0 1.0])
      crossings (filter (fn [[[a b] s]] (not= (first a) (first b))) (map vector (partition 2 1 lived) (rest (map first log))))
      ways (into #{} (map (fn [[[a b] _]] [a b])) crossings) shown (into {} (map (fn [at [_ _ look]] [at look]) lived log)) true-links (into #{} (map (fn [[a b]] [(shown a) (shown b)])) ways)
      into-it (distinct (keep (fn [[[a b] _]] (when (= :out (first a)) [a b])) crossings)) xy (fn [at] (mapv double (rest at)))
      state (assoc f/nothing :looks known :log log)
      ;; the core with what it holds for the way so far kept with each guess, and if there is a `path`, with only the guess on it
      along (fn [path moves]
              (let [i (atom -1) step (core 'step) likeliest (core 'likeliest) elsewhere (core 'elsewhere) lost (atom nil) unseen (atom []) sums (atom []) there #(nth path @i) place (juxt :frame :at)]
                (with-redefs-fn {(ns-resolve 'holon.columns.frames 'step) (fn [s signal look] (if signal (do (swap! i inc) (let [s (step s signal look)] (swap! sums conj (:surprise s)) s)) (do (when (neg? @i) (swap! i inc)) (let [s (step s signal look)] (swap! sums conj (:surprise s)) s))))
                                 (ns-resolve 'holon.columns.frames 'likeliest) (fn [guesses] (let [marked (map #(cond-> % (<= (count (:path %)) @i) (update :path (fnil conj []) (place %))) guesses) ok (if path (filter #(= (there) (place %)) marked) marked)]
                                                                                             (when (and (empty? ok) (nil? @lost)) (reset! lost [@i (there)])) (likeliest (if path (take 1 (sort-by :cost (if (seq ok) ok marked))) ok))))
                                 (ns-resolve 'holon.columns.frames 'elsewhere) (fn [s guess nats signal look most]
                                                                                 (if-not path (elsewhere s guess nats signal look most)
                                                                                         (let [[frame at] (there) new? (and (get (:sizes guess) frame) (not (contains? (get-in guess [:places frame]) at)) (not= signal nil) (not= [frame at] (when-let [m (moves signal)] [(:frame guess) (mapv + (:at guess) m)])))]
                                                                                           (when new? (swap! unseen conj @i))
                                                                                           (elsewhere s (cond-> guess new? (update-in [:places frame] conj at)) nats signal look ##Inf))))}
                  (fn [] (let [s ((core 'lived) state moves true)] {:s s :lost @lost :unseen (distinct @unseen) :sums @sums})))))
      ;; [step true-place believed] where a true place is taken for another place than before, or a believed one stands for another
      partings (fn [s] (let [path (:path (first (:guesses s)))]
                         (first (reduce (fn [[out as is] [i at b]] [(cond-> out (and (as at) (not= b (as at))) (conj [i at 'was (as at) 'now b]) (and (is b) (not= at (is b))) (conj [i b 'was (is b) 'now at])) (assoc as at b) (assoc is b at)])
                                        [[] {} {}] (map vector (range) lived path)))))
      ends (fn [s] (let [g (first ((core 'weighed) s (:guesses s)))]
                     {:end (round (:cost g)) :pieces (count (:pieces g)) :frames (sort (map count (vals (group-by first (keys (:rows g))))))
                      :said (let [firsts (for [[[place row out] p] (:said g) :when (get-in g [:rows place row out])] (- (Math/log p)))] [(count firsts) (round (reduce + 0.0 firsts))]) :g g}))
      parts-of (fn [s g] (let [to (fn [place] (fn [row out] (get-in g [:said [place row out]]))) sum (fn [ps] (round (reduce + 0.0 ps)))
                               every (for [[place rows] (:rows g) [row outs] rows] [place row outs])]
                           {:shown (sum (for [[_ [_ signal :as row] outs] every :when (or (nil? signal) (= :first signal))] ((core 'run-cost) (:world s) nil outs #((core 'anywhere) s row %))))
                            :walked (sum (for [[place [_ signal :as row] outs] every :when (and signal (not= signal :first) (not= signal e))] ((core 'run-cost) (:world s) nil outs #((core 'usually) s (to place) row %))))
                            :ways (sum (for [[place [_ signal :as row] outs] every :when (= signal e)] ((core 'run-cost) (:world s) nil outs #((core 'usually) s (to place) row %))))}))
      grid {flat (* 5 (Math/log 5)) deep (* 4 (Math/log 5))}
      two-frames (let [[_ entry] (first into-it)] (mapv (fn [at] (if (= :out (first at)) [[:new 0] (xy at)] [[:new 1] (mapv - (xy at) (xy entry))])) lived))
      layered (fn [[from to]] (mapv (fn [at] [[:new 0] (if (= :out (first at)) (conj (xy at) 0.0) (conj (mapv + (mapv - (xy at) (xy to)) (xy from)) 1.0))]) lived))
      say (fn [name {:keys [s lost unseen]} moves] (let [{:keys [g] :as end} (ends s)] (println "TWO" what seed steps name "online" (round (:surprise s)) "end" (:end end) "grid" (round (grid moves)) "pieces" (:pieces end) "places" (:frames end) "[links nats-to-say-where]" (:said end) (parts-of s g) (if lost (str "TRUTH LOST at " lost) "") (if (seq unseen) (str "unseen " (vec unseen)) ""))))
      ;; what is filed at the end, against the truth
      check (fn [s] (let [look (fn [pattern] (second (looks/learn known pattern))) held (frequencies (map (fn [[x _ y]] [(look (:shows x)) (look (:shows y))]) (f/links s)))]
                      (println "     filed: frames" (f/outline s) "links" (reduce + 0 (vals held)) "missing" (remove held true-links) "invented" (remove true-links (keys held)) "twice" (keep (fn [[l n]] (when (< 1 n) l)) held))))]
  (println "ways in the order met" into-it "crossings" (count crossings) "true links" true-links)
  (doseq [[n moves truths] [["walking grid" flat [["two frames" two-frames]]] ["extra axis" deep (map (fn [pair] [(str "layers by " pair) (layered pair)]) into-it)]]]
    (let [found (along nil moves)]
      (say (str "found, " n) found moves) (check (:s found)) (println "     parts:" (take 12 (partings (:s found))))
      (doseq [[n path] truths :let [truth (along path moves)]]
        (say (str "truth, " n) truth moves) (check (:s truth))
        (println "     found - truth by step" (for [i (range 24 (count lived) 48)] [i (round (- (nth (:sums found) i) (nth (:sums truth) i)))]))))))
