(ns doom.exploration
  "Opt-in exploration and curiosity signals for the Doom experiments.
  Every transition is scored before adding it to memory."
  (:require [holon.agent.env :as env]))

(def common-arms #{:control :fixed :selective :soft :scene :progress})
(defn arms [scenario]
  (cond-> common-arms
    (not= scenario :basic_pixels) (conj :place)
    (= scenario :health_gathering) (conj :combined :full-health)))

(defn place [raw]
  (some (fn [{:keys [name x y]}]
          (when (= name "DoomPlayer")
            [(long (Math/floor (/ (double x) 64.0)))
             (long (Math/floor (/ (double y) 64.0)))]))
        (:objects raw)))

(defn scene [obs]
  ;; Item identities encode class and coarse position, not the game clock.
  (set (keys (:items obs))))

(defn predict-step
  "Predict the next scene for one (scene, action) pair. Only pay for
  positive progress between completed blocks, never raw surprise."
  [model outcome]
  (let [{:keys [n counts sum previous]
         :or {n 0 counts {} sum 0.0}} model
        p (if (zero? n) 0.0 (/ (double (get counts outcome 0)) n))
        total (+ sum p)
        n' (inc n)
        boundary? (zero? (mod n' 4))
        avg (/ total 4.0)
        gain (if (and previous boundary?)
               (* (/ 8.0 n') (max 0.0 (- avg previous))) 0.0)]
    [{:n n' :counts (update counts outcome (fnil inc 0))
      :sum (if boundary? 0.0 total)
      :previous (if boundary? avg previous)}
     gain]))

(defn begin [models obs pos]
  (let [s (scene obs)]
    {:models models :scene s :seen #{s} :places (if pos #{pos} #{})
     :window [] :remaining 0 :alerts 0 :recoveries 0 :pickups 0
     :bonus 0.0 :assisted 0}))

(defn stalled? [window]
  (and (= 16 (count window))
       (>= (apply max (vals (frequencies (map :action window)))) 14)
       (or (<= (count (set (map :scene window))) 2)
           (let [cells (keep :place window)]
             (and (= 16 (count cells)) (<= (count (set cells)) 2))))))

(defn settings [arm remaining]
  (let [escape? (and (pos? remaining) (#{:selective :soft :combined} arm))]
    {:epsilon (cond escape? 0.35 (= arm :fixed) 0.1 :else 0.0)
     :tau (if (and escape? (= arm :soft)) 4.0 1.0)}))

(defn observe
  "An alert opens a 12-decision recovery window, even in control runs.
  A pickup, hit or kill ends it. No overlapping alerts."
  [state arm action obs pos done?]
  (let [{:keys [models seen places window remaining]} state
        s (scene obs)
        events (:events obs)
        pickup? (contains? events :health-pickup)
        success? (or pickup? (some events [:hit :kill]))
        active? (pos? remaining)
        window' (if (or active? success? done?)
                  [] (vec (take-last 16 (conj window {:action action :scene s :place pos}))))
        alert? (stalled? window')
        key [(:scene state) action]
        [models' gain] (if (and (= arm :progress) (not done?))
                         (let [[model gain] (predict-step (get models key) s)]
                           [(assoc models key model) gain])
                         [models 0.0])
        bonus (cond
                done? 0.0
                (and (= arm :scene) (not (contains? seen s))) 2.0
                (and (#{:place :combined} arm) pos (not (contains? places pos))) 2.0
                :else (* 2.0 gain))]
    [(cond-> (assoc state :models models' :scene s
                    :window (if alert? [] window')
                    :remaining (cond (or success? done?) 0 alert? 12
                                     :else (max 0 (dec remaining))))
       (not done?) (update :seen conj s)
       (and pos (not done?)) (update :places conj pos)
       alert? (update :alerts inc)
       (and active? success?) (update :recoveries inc)
       (and active? (#{:selective :soft :combined} arm)) (update :assisted inc)
       pickup? (update :pickups inc)
       (pos? bonus) (update :bonus + bonus))
     bonus]))

(defn stats [state]
  (assoc (select-keys state [:alerts :recoveries :pickups :bonus :assisted])
         :places (count (:places state)) :scenes (count (:seen state))))

(defrecord Instrumented [base arm memory]
  env/Env
  (reset-env [_]
    (let [obs (env/reset-env base)]
      (reset! memory (begin (:models @memory) obs (place @(:latest-raw base))))
      obs))
  (step-env [_ action]
    (let [result (env/step-env base action)
          [state bonus] (observe @memory arm action (:observation result)
                                 (place @(:latest-raw base)) (:done? result))]
      (reset! memory state)
      ;; The loop resets immediately on terminal steps. Capture metrics first.
      (-> result
          (update :reward + bonus)
          (assoc-in [:info :exploration] (stats state))))))

(defn instrument [base arm]
  (->Instrumented base arm (atom {:models {}})))
