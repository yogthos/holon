(ns doom.skill-report
  "Exercise the shared outcome learner on health traces and combat games."
  (:require [clojure.data.json :as json]
            [doom.env :as denv]
            [doom.exploration-run :as run]
            [doom.histories :as h]
            [holon.agent.skill :as skill]
            [holon.rng :as rng]))

(def sides {:left 0 :center 1 :right 2})

(defn sector [bearing]
  (when (some? bearing)
    (cond (< bearing -0.15) :left (> bearing 0.15) :right :else :center)))

(defn direction [obs]
  (or (get-in obs [:targets :enemy-sector])
      (when-let [tiles (seq (filter :tile (vals (:items obs))))]
        (let [column (mod (:tile (apply max-key :salience tiles)) 8)]
          (cond (< column 3) :left (> column 4) :right :else :center)))))

(defn cues [side] (if-let [i (sides side)] [i] []))

(defn table [model]
  (into {} (for [[side i] sides]
             [side (skill/recommend model [i])])))

(defn replay-health [folder]
  (let [model (skill/make-skill 3 6 {:horizon 8})]
    (doseq [seed (range 76 96) part (range 4)
            game (:games (h/read-json (str folder "/train-" seed "-" part ".json")))]
      (doseq [[[bearing hp move] [_ next-hp]] (partition 2 1 (:original game))]
        (skill/observe! model (cues (sector bearing)) move (- next-hp hp)))
      (skill/end-episode! model))
    {:moves (table model) :counts (vec (:counts model)) :means (vec (:means model))}))

(defn train [scenario seed model timing]
  (let [observe (fn [_ {:keys [obs actions env-info]}]
                  (let [bits (cues (direction obs))
                        move (h/index actions)
                        hit (if (some #{:hit :kill} (:events env-info)) 1.0 0.0)]
                    (skill/observe! model bits move hit)
                    (when timing (skill/observe! timing bits move hit))))]
    (run/with-trial scenario :control seed
      (fn [a]
        (loop [a (assoc a :observe-decision! observe) i 0]
          (if (= i 12)
            {:saved (run/snapshot a) :moves (table model) :counts (vec (:counts model))}
            (let [[a' _] (run/episode a scenario :control)]
              ;; A terminal hit counts. No further hits can arrive after the end.
              (dotimes [_ 7] (skill/observe! model [] 0 0.0))
              (when timing (skill/end-episode! timing))
              (skill/end-episode! model)
              (recur a' (inc i)))))))))

(defn pool [task start]
  (let [scenario (run/scenario-for task :control)
        event (skill/make-skill 3 6 {:horizon 8})
        timing (skill/make-skill 3 6 {:mode :lags :horizon 8 :minimum 4 :prior 2.0})]
    (doseq [seed (range start (+ start 10))]
      (train scenario seed event timing))
    (let [fixed (skill/calibrate timing)]
      {:task task :start start :delay (:delay fixed) :counts (vec (:counts event))
       :moves {:pooled (table event) :timed (table fixed)}})))

(defn intervention [moves]
  {:choose (fn [_ obs old] (or (moves (direction obs)) old))})

(defn scrambled [moves spawn]
  (let [random (rng/make-rng (+ spawn 50000))]
    {:choose (fn [_ obs old]
               (if (direction obs)
                 (or (moves (nth [:left :center :right] (rng/next-int! random 3))) old)
                 old))}))

(defn trial [task seed pooled]
  (let [scenario (run/scenario-for task :control)
        {:keys [saved moves counts]} (train scenario seed (skill/make-skill 3 6 {}) nil)
        base (denv/sidecar-env (assoc scenario :teacher? false))
        ctx {:scenario scenario :base base :saved saved :resets (atom 0)}
        confirm? (and pooled (> (:start pooled 341) 341))
        mappings (if pooled (:moves pooled) {:skill moves})
        policies (into {} (for [[k m] mappings] [k (intervention m)]))]
    (try
      {:seed seed :task task :moves moves :counts counts
       :games (mapv (fn [i]
                      (let [spawn (+ (cond confirm? 27000 pooled 18000 :else 12000)
                                     seed (* 1000003 i))
                            arms (cond-> policies
                                   confirm? (assoc :scrambled (scrambled (:timed mappings) spawn)))]
                        (dissoc (h/evaluate ctx spawn arms) :layout)))
                    (range 10))}
      (finally (denv/close-env! base)))))

(defn -main [task arg dest & [input]]
  (let [data (case task
               "health" (replay-health arg)
               "pool" (pool (keyword arg) (if input (parse-long input) 341))
               (trial (keyword task) (parse-long arg) (when input (h/read-json input))))]
    (spit dest (json/write-str data))
    (println task arg "complete")))
