;; SEED STEPS [WORLD ..] : which rules a walk proposes once it was gone through by links alone, world by world.
;;
;; gain     how many nats the first ones save, less what it takes to say them, and those that go by what is shown alone, as if
;;          nobody had told where the agent was
;; false    how many of the first ones do not hold in the world, `missing`: how many of all that hold do not follow from them.
;;          Both only for the worlds that can be gone through, those of any_topology_test and of ordered
;; left     how much seemed to save something and was not asked for
;;
;; The worlds are those of maps.clj, slip-plane, slip-hexagons and slip-line, those of any_topology_test (any ..) and those
;; where the order of signals matters or some can not be undone, as places and as algebra (ordered ..). A WORLD is a part of
;; its name. Run with -A:test, 5 to 10 seconds for each world with 128 steps
(load-file "dev/measure/worlds.clj")
(require '[holon.columns.any-topology-test :as any-topology-test] '[holon.columns.ordered :as ordered] '[holon.columns.rule-proposals-test :as proposals-test] '[holon.columns.senses :as senses] '[holon.columns.walks :as walks] '[holon.free-energy :as fe])

(def through "The worlds that can be gone through, {name world}."
  (into {} (concat (for [[name world] @#'any-topology-test/worlds] [(str "any " name) world]) (for [[name world] ordered/each] [(str "ordered " name) world]))))
(defn walked [name seed steps] (if-let [world (through name)] (mapv (fn [[signal at]] [signal at (walks/pattern at)]) (walks/wandered world seed steps)) (:walk (walk-of name seed steps))))

(defn by-links "What was gone through by links alone, with all looks known: the walk, [[signal look nats] ..], and where the agent was by the few likeliest guesses." [walk]
  (let [{:keys [log guesses] :as state} ((core 'lived) (reduce (fn [state [signal _ sensed]] (f/observe state signal sensed)) (assoc f/nothing :next-fit 1000000) walk) [ruled/links-only] true) likely (take 4 (sort-by :cost guesses))]
    [(mapv (fn [[signal _ shown _ nats]] [signal (second (senses/as-view state shown)) nats]) log) (mapv (fn [share guess] [share (mapv #((core 'at-moment) state guess %) (range (count log)))]) (fe/belief (map (comp - :cost) likely)) likely)]))

(let [[seed steps & parts] *command-line-args* [seed steps] (map parse-long [seed steps])]
  (doseq [name (concat (remove #{"rooms"} all-worlds) ["slip-plane" "slip-hexagons" "slip-line"] (sort (keys through))) :when (or (empty? parts) (some #(str/includes? name %) parts))]
    (let [[walk guesses] (by-links (walked name seed steps)) n (count (distinct (keep first walk))) started (System/nanoTime) [{:keys [rules gain]} :as all] (proposals/proposed walk n [] guesses) took (quot (- (System/nanoTime) started) 1000000)
          [wrong missing] (when-let [world (through name)] (map count (@#'proposals-test/judged world (or rules (topology/by-rules nil)))))]
      (println "PROPOSED" name seed steps "| gain" (some-> gain round) "by looks" (some-> (first (proposals/proposed walk n [])) :gain round) "| false" wrong "missing" missing "| left" (:left-out (meta all)) "|" took "ms")
      (flush))))
