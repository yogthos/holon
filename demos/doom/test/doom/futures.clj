(ns doom.futures
  "Run paired endings at a saved decision or evaluate a frozen model."
  (:require [clojure.data.json :as json]
            [doom.cues :as cues]
            [doom.env :as denv]
            [doom.exploration-run :as run]
            [doom.histories :as h]))

(defn sample [moment]
  (let [view (:view moment)]
    [(get-in view [:targets :health-bearing]) (get-in view [:scalars :health])
     (:action moment)]))

(defn continuations [ctx {:keys [spawn at score action]}]
  (let [base (h/play ctx spawn nil)
        moment (nth (:trace base) at)]
    (when-not (and (= action (:action moment)) (== score (get-in base [:row :score])))
      (throw (ex-info "Original history changed" {:spawn spawn})))
    {:spawn spawn :at at :action action :bits (:bits moment)
     :original (mapv sample (:trace base))
     :futures
     (mapv (fn [i]
             (let [stream (+ spawn (* 100000000 i))]
               (mapv (fn [move]
                       (let [retry (h/play ctx spawn {:at at :move move :continuation stream})]
                         (h/verify base retry at)
                         (when-not (= move (:action (nth (:trace retry) at)))
                           (throw (ex-info "Incorrect fork" {:spawn spawn :move move})))
                         (assoc (select-keys (:row retry) [:score :pickups :steps])
                                :path (mapv sample (subvec (:trace retry) at)))))
                     (range 6))))
           (range 1 5))}))

(defn use-skill [table mirrored?]
  (fn [_ obs old]
    (let [side (get-in obs [:targets :health-sector])]
      (get table (if mirrored? (cues/reflect side) side) old))))

(defn measure [ctx spawn table models]
  (let [variants (merge models {:skill {:choose (use-skill table false)}})]
    (h/evaluate ctx spawn variants)))

(defn confirmation [ctx {:keys [spawns table]}]
  (let [normal (mapv #(h/play ctx % {:choose (use-skill table false)}) spawns)
        tapes (mapv #(mapv :action (:trace %)) normal)]
    (mapv
      (fn [i spawn]
        (let [source (mod (inc i) (count spawns))
              tape (nth tapes source)
              skill (nth normal i)
              base (h/play ctx spawn nil)
              mirror (h/play ctx spawn {:choose (use-skill table true)})
              replay (h/play ctx spawn {:choose (fn [n _ _] (nth tape (mod n (count tape))))})]
          (when-not (and (= (:layout skill) (:layout base) (:layout mirror) (:layout replay))
                         (not= (:layout skill) (:layout (nth normal source)))
                         (= (map :action (:trace replay))
                            (take (count (:trace replay)) (cycle tape))))
            (throw (ex-info "Unpaired confirmation game" {:spawn spawn})))
          {:spawn spawn :layout (:layout base) :source (nth spawns source)
           :base (:row base) :variants {:skill (:row skill) :mirror (:row mirror)
                                        :replay (:row replay)}}))
      (range (count spawns)) spawns)))

(defn -main [stage file inputs dest]
  (let [{:keys [seed policy critic hash]} (h/read-json file)
        spec (h/read-json inputs)
        scenario (cond-> (run/scenario-for :health_gathering :place)
                   (= stage "supreme") (assoc :cfg "health_gathering_supreme.cfg"))
        base (denv/sidecar-env (assoc scenario :teacher? false))
        ctx {:base base :scenario scenario :resets (atom 0)
             :saved {:policy-weights (mapv double-array policy) :critic-weights (double-array critic)}}]
    (try
      (when-not (and (= seed (:seed spec)) (= hash (:config-hash scenario)))
        (throw (ex-info "Unmatched base" {:seed seed})))
      (let [games (case stage
                    "train" (mapv #(continuations ctx %) (:games spec))
                    "test" (mapv #(measure ctx % (:table spec) (:models spec)) (:spawns spec))
                    "confirm" (confirmation ctx spec)
                    "supreme" (confirmation ctx spec))]
        (spit dest (json/write-str {:seed seed :games games}))
        (println stage seed (count games)))
      (finally (denv/close-env! base)))))
