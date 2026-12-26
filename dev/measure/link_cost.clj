;; stairs|call SEED STEPS : is the truth cheaper (#166, links between frames)? The same steps, told in several ways, each a
;; path [frame place] for every step and how the signals move. One function prices all of them, step by step: what came of
;; the signal at the place, by what came of it there before and else by what usually does, then what the place showed.
;; - truth:  the two parts are frames, and what leads from one to the other is an outcome of the signal
;; - looks:  one frame with one place, all else are its looks
;; - found:  the path of the engine's last best guess, gone through once more with the looks and moves it ended with
(require '[holon.columns.frames :as f] '[holon.columns.models :as m] '[holon.columns.looks :as looks] 'holon.columns.links-test)
(let [[what seed steps] *command-line-args* core #(deref (ns-resolve 'holon.columns.frames %)) t #(deref (ns-resolve 'holon.columns.links-test %))
      trail (atom []) world (fn [r] (let [{:keys [start go] :as w} ((t 'inside) (keyword what) r)] (reset! trail [start]) (assoc w :go (fn [at a] (let [to (go at a)] (swap! trail conj to) to)))))
      state (with-redefs [m/nothing f/nothing m/observe f/observe m/expected f/expected] (:state ((t 'wander) world (parse-long seed) (parse-long steps))))
      log (:log state) lived @trail signals (mapv first log) names (mapv peek log) each (/ 1.0 (count (get-in state [:looks :looks])))
      doubts (core 'doubts) naming (core 'naming) level ((core 'none))
      price
      (fn [path moves]
        (let [usually (fn [usual signal kind] (let [came (get usual signal {})] (/ (+ (double (get came kind 0)) 0.25) (+ (double (reduce + 0 (vals came))) 1.0))))
              ;; one outcome of a row: [nats, the row with it]. How much a first time leaves open is weighed by the row itself
              tell (fn [{:keys [came weights] :or {came {} weights [0.25 0.25 0.25 0.25]}} out base]
                     (let [n (double (reduce + 0 (vals came))) ps (mapv (fn [d] (/ (+ (double (get came out 0)) (* (double d) (double base))) (+ n (double d)))) doubts)
                           p (reduce + (map * weights ps))]
                       [(- (Math/log p)) {:came (update came out (fnil inc 0)) :weights (mapv #(/ (* %1 %2) p) weights ps)}]))
              told (fn [{:keys [rows usual] :as s} place [_ signal :as row] out kind base part]
                     (let [first? (= signal :first) base (if first? base (* (double base) (usually usual signal kind))) [nats now] (tell (get rows [place row]) out base)]
                       (-> s (update :nats + nats) (update-in [:parts part] (fnil + 0.0) nats) (assoc-in [:rows [place row]] now) (cond-> (not first?) (update-in [:usual signal kind] (fnil inc 0))))))
              look-at (fn [s [id _ :as place] look]
                        (let [was (get-in s [:last place])]
                          (-> (told s place (if was [was nil] [nil :first]) look (if (= was look) :same :other) (if (= was look) 1.0 each) :shown)
                              (assoc-in [:last place] look) (update-in [:known id] (fnil conj #{}) (second place)))))
              s0 (-> {:nats 0.0 :rows {} :usual {} :last {} :known {} :visits {(first (first path)) 1}} (look-at (first path) (first names)))]
          (reduce (fn [{:keys [visits known last] :as s} i]
                    (let [[id at :as from] (path (dec i)) [id' _ :as to] (path i) signal (signals i) look (names i) was (last from) row [was signal]]
                      (cond
                        (not= id id') (let [n (reduce + 0 (vals visits)) size (visits id') base (Math/exp (- (+ (double (naming level n size)) (Math/log (double (count (get known id' #{0})))))))]
                                        (-> s (told from row to :link base (if (get-in s [:rows [from row] :came to]) :link-again :link-first)) (assoc :last {}) (update-in [:visits id'] (fnil inc 0)) (look-at to look)))
                        (= from to) (-> s (told from row look (if (= look was) :same :other) (if (= look was) 1.0 each) :stayed) (assoc-in [:last from] look))
                        :else (do (assert (= (second to) (mapv + at (moves signal)))) (-> s (told from row :went :went 1.0 :went) (look-at to look))))))
                  s0 (range 1 (count path)))))
      ;; the actions behind the names, from what they did
      walk (t 'walk) moves-of (fn [part] (into {} (for [[a b s] (map vector lived (rest lived) (rest signals)) :when (and (not= a b) (= part (first a) (first b)))] [s (mapv #(double (- %2 %1)) (rest a) (rest b))])))
      out (moves-of :out) in (moves-of :in) enter (first (for [[a b s] (map vector lived (rest lived) (rest signals)) :when (not= (first a) (first b))] s))
      truth-path (mapv (fn [[w x y]] [w [(double x) (double y)]]) lived)
      ;; a call has a line of steps, on which a signal moves another way than in the room. Its line is laid the way the room has it
      along (if (= what "call") (fn [[w x y]] (if (= w :in) [w (mapv #(* (double x) (double %)) (or (out (key (first (filter #(= [1.0 0.0] (val %)) in)))) [0.0 1.0]))] [w [(double x) (double y)]])) (fn [[w x y]] [w [(double x) (double y)]]))
      truth-path (if (= what "call") (mapv along lived) truth-path)
      say (fn [name path moves] (let [{:keys [nats parts visits known rows]} (price path moves)]
                                  (println "COST" what seed steps name (/ (Math/round (* 10.0 (double nats))) 10.0) "places" (sort (map count (vals known))) "visits" (vals visits) "rows" (count rows) (update-vals parts #(/ (Math/round (* 10.0 (double %))) 10.0)))))]
  (println "engine:" (f/outline state) "moves" (:moves state) "online" (:surprise state) "truth moves: out" out "in" in "across" enter "crossings" (count (filter (fn [[a b]] (not= (first a) (first b))) (map vector lived (rest lived)))))
  (say "truth " truth-path out)
  (say "looks " (mapv (constantly [0 [0.0 0.0]]) lived) {})
  ;; each guess carries where it was all along, so the path is that of one guess and not of whichever was best meanwhile
  (let [i (atom -1) step (core 'step) likeliest (core 'likeliest) place (juxt :frame :at)
        best (with-redefs-fn {(ns-resolve 'holon.columns.frames 'step) (fn [s signal look] (swap! i inc) (step s signal look))
                              (ns-resolve 'holon.columns.frames 'likeliest) (fn [guesses] (likeliest (map #(cond-> % (<= (count (:path %)) @i) (update :path (fnil conj []) (place %))) guesses)))}
               (fn [] (first (:guesses (apply min-key :surprise (mapv (fn [leads?] (reset! i -1) ((core 'lived) state (:moves state) leads?)) [true false]))))))
        path (:path best)]
    (println "  path of the last best guess:" (count path) "steps," (count (distinct path)) "places")
    (say "found " path (:moves state))
    ;; which place of the world is held where
    (doseq [[at worlds] (sort-by key (update-vals (group-by first (map vector (map second path) lived)) #(frequencies (map second %))))] (println "   " at worlds))))
