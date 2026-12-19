(ns doom.retention
  "Test policy saturation and continued learning on the Doom health task.
  All changes are local to this experiment. See RETENTION.md."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [doom.exploration-run :as run]
            [doom.shared-util :as shared]
            [holon.agent.policy :as policy]))

(def arms #{:control :place :slow :decay :anchor})
(def checkpoints #{0 3 12 30 60})

(defn blend! [weights target keep]
  (doseq [[i ^doubles w] (map-indexed vector weights)]
    (let [^doubles ref (when target (nth target i))]
      (dotimes [j (alength w)]
        (aset w j (+ (* (double keep) (aget w j))
                     (if ref (* (- 1.0 (double keep)) (aget ref j)) 0.0))))))
  weights)

(defn adjust [a arm completed saved]
  ;; Called between episodes, once traces have been cleared.
  (cond
    (and (= arm :slow) (= completed 12)) (update a :base-eta * 0.1)
    (and (> completed 12) (#{:decay :anchor} arm))
    (do
      (blend! (mapv :weights (get-in a [:policy :groups]))
              (when (= arm :anchor) (:policy-weights saved)) 0.9)
      a)
    :else a))

(defn softened [saved]
  (let [copies (mapv #(aclone ^doubles %) (:policy-weights saved))]
    (assoc saved :policy-weights (blend! copies nil 0.25))))

(defn top [probs]
  (let [p (apply max probs)
        indices (keep-indexed (fn [i x] (when (= x p) i)) probs)]
    [p (when (= 1 (count indices)) (first indices))]))

(defn preference [p phi]
  (let [[turn move] (policy/probabilities p phi)
        [t ti] (top (vec turn))
        [m mi] (top (vec move))]
    {:confidence (* t m)
     :choice (when (and (some? ti) (some? mi)) [ti mi])}))

(defn diagnose [p bank]
  (let [prefs (mapv #(preference p %) bank)
        choices (keep :choice prefs)]
    {:observations (count bank)
     :confidence (shared/mean (map :confidence prefs))
     :untied (count choices)
     :same-choice (when (seq choices)
                    (/ (double (apply max (vals (frequencies choices))))
                       (count choices)))}))

(defn evaluate [scenario seed saved cp bank soft?]
  (let [weights (if soft? (softened saved) saved)
        sample? (zero? cp)
        record! (when sample?
                  (fn [i info]
                    (when (zero? (mod i 8))
                      (swap! bank conj (aclone ^longs (:phi info))))))
        rows (run/probes scenario seed weights cp record!)]
    {:checkpoint cp :softened soft? :episodes rows}))

(defn measure [scenario seed a cp bank]
  (let [saved (run/snapshot a)
        metrics (evaluate scenario seed saved cp bank false)]
    (assoc metrics :policy (diagnose (:policy a) @bank))))

(defn trial [arm seed]
  (when-not (arms arm) (throw (ex-info "Unknown retention arm" {:arm arm})))
  (let [mode (if (= arm :control) :control :place)
        scenario (run/scenario-for :health_gathering mode)
        bank (atom [])]
    (run/with-trial scenario mode seed
      (fn [initial]
        (loop [a initial i 0 saved nil train [] evals []]
          (let [evals (if (checkpoints i)
                        (conj evals (measure scenario seed a i bank)) evals)]
            (if (= 60 i)
              {:arm arm :seed seed :hash (:config-hash scenario) :train train
               :eval (cond-> evals
                       (#{:control :place} arm)
                       (conj (evaluate scenario seed (run/snapshot a) i bank true)))}
              (let [[next row] (run/episode a scenario mode)
                    cp (inc i)
                    saved (if (= cp 12) (run/snapshot next) saved)]
                (recur (adjust next arm cp saved) cp saved
                       (conj train (assoc row :episode i)) evals)))))))))

(def selection-rounds [12 30 60])

(defn choose-checkpoint [validation]
  (apply max-key #(shared/mean (map :score (get validation %))) selection-rounds))

(defn selection-trial [seed]
  (let [scenario (run/scenario-for :health_gathering :place)
        ;; probes adds 1000 to its seed. Validation and test use disjoint starts.
        play (fn [base copies]
               (into {} (for [cp selection-rounds]
                          [cp (run/probes scenario base (get copies cp) cp)])))]
    (run/with-trial scenario :place seed
      (fn [initial]
        (loop [a initial i 0 copies {} train []]
          (if (= i 60)
            (let [validation (play (+ 1000 seed) copies)
                  chosen (choose-checkpoint validation)]
              {:arm :select :seed seed :hash (:config-hash scenario) :train train
               :validation validation :chosen chosen :test (play seed copies)})
            (let [[next row] (run/episode a scenario :place)
                  cp (inc i)
                  adjusted (adjust next :decay cp nil)]
              (recur adjusted cp
                     (if (some #{cp} selection-rounds)
                       (assoc copies cp (run/snapshot adjusted)) copies)
                     (conj train (assoc row :episode i))))))))))

(defn -main [name seed path]
  (let [data (if (= name "select")
               (selection-trial (parse-long seed))
               (trial (keyword name) (parse-long seed)))]
    (io/make-parents path)
    (spit path (json/write-str data))
    (println name seed "complete")))
