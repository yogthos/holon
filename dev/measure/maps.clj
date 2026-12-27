;; WORLD SEED STEPS : the whole map that the agent holds after one long walk, against the true one. Nothing is given but
;; what it senses. `all` in place of a world lists them (worlds.clj).
;;
;; places  how many the agent was at, and as how many it holds them. `mixed`: places held as one though they show the
;;         same, `twice`: places held as more than one. If a frame has one place that shows many looks in turn, that is
;;         the same map by links alone, and nothing is mixed as long as each look tells which place it is
;; frames  how many places of each part of the world are in each frame that is held, and whether its rules are those of that
;;         part, whatever its axes are called: `:true`, `:other`, or `:links` if it has none
;; nats    what the walk costs as the agent holds it, and what the truth costs in the same code, had it been known from the
;;         start. Both with what their rules take to say. If the first is less, the agent found something
;;         cheaper than the truth, which more steps may tell
;; foreseen of the last quarter of the walk, the steps by a signal that was tried at that place before, and how many of
;;         them came as the agent said
(load-file "dev/measure/worlds.clj")

(defn lived
  "The agent after the walk, with whether each step came as it had said."
  [walk]
  (reduce (fn [[state said] [signal _ sensed]] [(f/observe state signal sensed) (conj said (and signal (= sensed (f/expected state signal))))]) [f/nothing []] walk))

(defn held
  "What the best guess makes of the true places."
  [state guess places looks]
  (let [ats (mapv #((core 'was-at) state guess %) (range (count places))) more (fn [of which] (count (filter #(< 1 (count (distinct %))) (vals (reduce (fn [m [k v]] (update m k conj v)) {} (map vector of which))))))]
    {:as (count (distinct ats)) :mixed (more (map vector ats looks) places) :twice (more places ats) :named (zipmap places ats)}))

(defn first-times [places] (reduce (fn [m [i at]] (if (m at) m (assoc m at i))) {} (map-indexed vector places)))

(defn priced
  "What the walk costs if each frame may have one of these rules or none, [as it is found then, the truth told from the start]."
  [{:keys [log] :as state} some places]
  (let [some (filterv (comp seq :rules) some) price (proposals/price (map topology/says some) (count (distinct (keep first log)))) out ((core 'lived) state (into [ruled/links-only] some) true)
        [_ truth] ((core 'gone-through) out ((core 'as-told) out {:same (mapv (first-times places) places)} (constantly true)))]
    [(+ ((core 'in-hindsight) out) price) (some-> truth peek (+ price))]))

(defn tried-before "Whether the signal was tried at that place before, for each step." [walk]
  (peek (reduce (fn [[at tried out] [signal to]] [to (conj tried [at signal]) (conj out (contains? tried [at signal]))]) [nil #{} []] walk)))

(let [[world seed steps] *command-line-args*]
  (if (= world "all") (println (str/join " " (remove #{"rooms"} all-worlds)) "and slip- before each")
    (let [{:keys [walk] :as of} (walk-of world (parse-long seed) (parse-long steps)) places (mapv second walk) start (System/nanoTime) [{:keys [guesses] :as state} said] (lived walk) took (quot (- (System/nanoTime) start) 1000000000)
          {:keys [as mixed twice named]} (held state (first guesses) places (map #(nth % 2) (:log state))) known (tried-before walk) late (filter known (range (quot (* 3 (count walk)) 4) (count walk)))
          [_ truth] (priced state (distinct (map #(true-rules of (part world %)) (distinct places))) places) [found] (priced state (:held state) places)
          frames (sort-by str (for [[id held] (group-by (comp first val) named) :let [parts (frequencies (map (comp #(part world %) key) held)) known ((core 'rules-of) state id)]]
                                [(into (sorted-map-by #(compare (str %1) (str %2))) parts) (cond (empty? (:rules known)) :links (every? #(= (:shape known) (:shape (true-rules of %))) (keys parts)) :true :else :other)]))]
      (println "MAP" world seed steps "| places" (count (distinct places)) "as" as "mixed" mixed "twice" twice "| frames" (vec frames) "| rules" (mapv words (:held state))
               "| nats" (round found) "truth" (if truth (round truth) "not to be said") "| foreseen" (count (filter said late)) "of" (count late) "|" took "s"))))
