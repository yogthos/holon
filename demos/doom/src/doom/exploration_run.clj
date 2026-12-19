(ns doom.exploration-run
  "Headless, paired trials for EXPLORATION.md. Run one arm/scenario/seed
  per process. The sidecar's raw reward is the only evaluation metric."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [doom.agent :as agent]
            [doom.effectiveness-v2 :as v2]
            [doom.env :as denv]
            [doom.exploration :as x]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [doom.shared-util :as shared]
            [holon.agent.loop :as live]))

(defn scenario-for [scenario arm]
  (when-not (contains? (x/arms scenario) arm)
    (throw (ex-info "Unsupported exploration arm" {:scenario scenario :arm arm})))
  (cond-> (sc/load-scenario scenario)
    (= arm :full-health) (assoc-in [:needs 0 :range] [100.0 100.0])))

(defn with-trial [scenario arm seed f]
  (let [base (denv/sidecar-env (assoc scenario :seed seed :teacher? false))]
    (try
      (let [env (x/instrument base arm)
            a (:agent (agent/make-agent env scenario {:seed seed}))]
        (f a))
      (finally (denv/close-env! base)))))

(defn configure [a arm]
  (let [remaining (:remaining @(get-in a [:env :memory]))
        {:keys [tau epsilon]} (x/settings arm remaining)]
    (-> a (assoc :base-tau tau) (assoc-in [:policy :epsilon] epsilon))))

(defn episode [a scenario arm]
  (let [start (System/nanoTime)]
    (loop [a a n 0 score 0.0 counts {}]
      (let [[a' info] (live/step! (configure a arm) false)
            _ (when-let [observe! (:observe-decision! a)] (observe! n (assoc info :obs (:obs a))))
            score (+ score (double (get-in info [:env-info :raw-reward])))
            n (inc n)
            counts (update counts (:actions info) (fnil inc 0))]
        (if (or (:done? info) (>= n (:max-steps scenario)))
          [(if (:done? info) a' (run/reset-agent-episode a' (:env a')))
           (assoc (get-in info [:env-info :exploration])
                  :score score :steps n :hit (shared/threshold-hit? scenario score)
                  :dominant (/ (double (apply max (vals counts))) n)
                  :ms (/ (- (System/nanoTime) start) 1e6))]
          (recur a' n score counts))))))

(defn snapshot [a]
  {:policy-weights (v2/copy-policy-weights (:policy a))
   :critic-weights (v2/copy-critic-weights (:critic a))})

(defn frozen [a saved]
  ;; base-eta, rather than policy eta alone, controls the actual loop update.
  (-> (v2/install-weights! a saved)
      (assoc :base-eta 0.0)
      (assoc-in [:policy :eta] 0.0)
      (assoc-in [:critic :alpha] 0.0)))

(defn weights-equal? [saved a]
  (let [after (snapshot a)]
    (and (= (vec (:critic-weights saved)) (vec (:critic-weights after)))
         (= (mapv vec (:policy-weights saved)) (mapv vec (:policy-weights after))))))

(defn probes
  ([scenario seed saved checkpoint] (probes scenario seed saved checkpoint nil))
  ([scenario seed saved checkpoint observe!]
   (with-trial scenario :control (+ 1000 seed)
     (fn [a]
       (let [initial (assoc (frozen a saved) :observe-decision! observe!)]
         (loop [a initial i 0 rows []]
           (if (= i 10)
             (do
               (when-not (weights-equal? saved a)
                 (throw (ex-info "Frozen probe learned" {:seed seed})))
               rows)
             (let [[next row] (episode a scenario :control)]
               ;; Keep the next spawn and RNG stream. Start each episode with
               ;; fresh attention/credit. The adapter resets TM at episode-start.
               (recur (assoc initial :obs (:obs next) :values (:need-values (:obs next))
                             :policy (:policy next) :critic (:critic next))
                      (inc i) (conj rows (assoc row :checkpoint checkpoint :episode i)))))))))))

(defn trial [scenario-id arm seed]
  (let [scenario (scenario-for scenario-id arm)]
    (with-trial scenario arm seed
      (fn [a]
        (loop [a a i 0 rows [] evaluations []]
          (if (= i 60)
            {:scenario scenario-id :arm arm :seed seed :base-hash (:config-hash scenario)
             :train rows :eval evaluations}
            (let [[a' row] (episode a scenario arm)
                  cp (inc i)
                  evaluations (if (#{12 60} cp)
                                (into evaluations (probes scenario seed (snapshot a') cp))
                                evaluations)]
              (recur a' cp (conj rows (assoc row :episode i)) evaluations))))))))

(defn -main [scenario arm seed path]
  (let [r (trial (keyword scenario) (keyword arm) (parse-long seed))]
    (io/make-parents path)
    (spit path (json/write-str r))
    (println scenario arm seed (count (:train r)) (count (:eval r)))))
