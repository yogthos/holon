(ns doom.adaptive
  "Test-only transfer of the non-Doom detector. See ADAPTIVE.md."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [doom.exploration-run :as run]
            [doom.retention :as retention]
            [holon.agent.adaptive-decay :as adaptive]
            [holon.agent.policy :as policy]))

(def arms #{:none :fixed :adaptive})

(defn monitor [arm]
  (let [alarms (atom [])
        reductions (atom [])
        detector (adaptive/detector :fast-adaptive alarms reductions)
        steps (atom 0)]
    {:alarms alarms :reductions reductions :steps steps
     :observe! (fn [pol signal]
                 (let [step (swap! steps inc)]
                   (when-not (= step (:step pol))
                     (throw (ex-info "Non-contiguous policy steps" {:step step})))
                   ;; A shadow detector sees identical feedback but owns no weights.
                   (detector (if (= arm :adaptive) pol {:step step :groups []}) signal)))}))

(defn train [scenario seed arm]
  (when-not (arms arm) (throw (ex-info "Unknown schedule" {:arm arm})))
  (let [{:keys [alarms reductions steps observe!]} (monitor arm)
        update-policy policy/update-with-stats!]
    ;; Scope the hook strictly to training. Each trial runs in its own process.
    (with-redefs [policy/update-with-stats!
                  (fn [pol signal]
                    (let [[next :as result] (update-policy pol signal)]
                      (observe! next signal)
                      result))]
      (run/with-trial scenario :place seed
        (fn [initial]
          (loop [a initial i 0 copies {} rows []]
            (if (= i 60)
              {:copies copies :train rows :alarms @alarms}
              (let [before @steps
                    old-cuts (count @reductions)
                    old-alarms (count @alarms)
                    [next row] (run/episode a scenario :place)
                    cp (inc i)
                    fixed? (and (= arm :fixed) (> cp 12))
                    adjusted (if fixed? (retention/adjust next :decay cp nil) next)
                    suggested (- (count @reductions) old-cuts)]
                (when-not (= (:steps row) (- @steps before))
                  (throw (ex-info "Missing training updates" {:round cp})))
                (recur adjusted cp
                       (if (some #{cp} retention/selection-rounds)
                         (assoc copies cp (run/snapshot adjusted)) copies)
                       (conj rows (assoc (dissoc row :ms) :episode i
                                         :alarms (- (count @alarms) old-alarms)
                                         :suggested suggested
                                         :cuts (cond fixed? 1 (= arm :adaptive) suggested
                                                     :else 0))))))))))))

(defn evaluate [scenario base copies]
  (into {} (for [cp retention/selection-rounds]
             [cp (mapv #(dissoc % :ms) (run/probes scenario base (get copies cp) cp))])))

(defn trial [arm seed]
  (let [scenario (run/scenario-for :health_gathering :place)
        {:keys [copies train alarms]} (train scenario seed arm)
        validation (evaluate scenario (+ seed 1000) copies)
        chosen (retention/choose-checkpoint validation)]
    {:seed seed :arm arm :hash (:config-hash scenario) :train train :alarms alarms
     :validation validation :chosen chosen :test (evaluate scenario seed copies)}))

(defn -main [arm seed path]
  (let [result (trial (keyword arm) (parse-long seed))]
    (io/make-parents path)
    (spit path (json/write-str result))
    (println arm seed "complete")))
