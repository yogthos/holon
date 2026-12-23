(ns holon.bench.episodic
  "Bounded spacetime retrieval, return, aliasing, and regime-flip gates."
  (:require [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.agent.working-context :as context]
            [holon.region.calibration :as calibration]
            [holon.spatial :as spatial]
            [holon.store :as store]))

(def cells (spatial/all-cells 1))
(def cell-a (nth cells 0))
(def cell-b (nth cells 1))

(defn- frame [cell regime]
  {:level 2 :cell-id cell :cell-p1 cell :cell-p2 cell
   :layout-epoch 0 :regime-epoch regime :sojourn-scale 2.0})

(defn- episode [id cell tick outcome cues regime]
  {:ep-id id :level 2 :cell-id cell :cell-p1 cell :cell-p2 cell
   :layout-epoch 0 :regime-epoch regime :episode-number 0
   :start-tick (max 0 (dec tick)) :end-tick tick :time-bucket 0
   :state-id :room :action-or-option :safe :outcome outcome
   :need-deltas {} :duration 1.0 :reward 0.0 :damage 0.0
   :surprise 0.0 :salience 2.0 :cue-sdr cues :payload {}})

(defn- request [tick cell regime]
  {:tick tick :frame (frame cell regime) :goal-frames []
   :cue-bits [0] :hot-evidence 0 :regime-epoch regime})

(defn- outcome-log-loss [result outcome]
  (let [overlay (context/rebuild-overlay (:entries result))
        counts (get-in overlay [:overlays :outcomes [:room :safe]] {})
        total (reduce + 0.0 (vals counts))
        p (if (pos? total)
            (/ (double (get counts outcome 0.0)) total)
            0.5)]
    (- (Math/log (max 1.0e-12 p)))))

(defn- append-history! [store-impl cell regime outcome]
  (store/append-episodes!
   store-impl
   (for [i (range 24)]
     (episode (str "ep-" cell "-" regime "-" i) cell i outcome [0 (mod i 4)] regime))))

(defn- return-gate []
  (let [inner (episodic/memory-episodic-store)]
    (append-history! inner cell-a 1 1)
    (append-history! inner cell-b 1 0)
    (let [result (retrieval/retrieve-context inner {} (request 600 cell-a 1))
          wrong (retrieval/retrieve-context inner {} (request 600 cell-b 1))
          loss (outcome-log-loss result 1)
          no-retrieval (Math/log 2.0)
          wrong-loss (outcome-log-loss wrong 1)
          timings (vec (sort (map double
                                  (repeatedly 8
                                              (fn []
                                                (let [t0 (System/nanoTime)]
                                                  (retrieval/retrieve-context
                                                   inner (:state result) (request 601 cell-a 1))
                                                  (/ (- (System/nanoTime) t0) 1.0e6)))))))]
      (assoc result
             :scanned (get-in result [:counters :scanned])
             :loaded (get-in result [:counters :loaded])
             :log-loss loss :no-retrieval-log-loss no-retrieval
             :wrong-cell-log-loss wrong-loss
             :safe-choice (if (< loss wrong-loss) 1 0)
             :p99-ms (nth timings (max 0 (dec (count timings))))))))

(defn- corridor-gate []
  (let [inner (episodic/memory-episodic-store)]
    (append-history! inner cell-a 1 1)
    (append-history! inner cell-b 1 0)
    (let [result (retrieval/retrieve-context inner {} (request 40 cell-a 1))
          global-loss (Math/log 2.0)
          loss (outcome-log-loss result 1)]
      {:loaded (get-in result [:counters :loaded])
       :scanned (get-in result [:counters :scanned])
       :log-loss loss :global-log-loss global-loss
       :wrong-wing-log-loss (outcome-log-loss
                             (retrieval/retrieve-context inner {} (request 40 cell-b 1)) 1)
       :correct-wing? (< loss global-loss)})))

(defn- regime-gate []
  (let [inner (episodic/memory-episodic-store)]
    (append-history! inner cell-a 1 1)
    (let [cold (retrieval/retrieve-context inner {} (request 30 cell-a 1))
          detector (reduce calibration/cusum-step
                           (calibration/make-cusum) (repeat 4 2.0))
          epoch (if (:last-alarm detector) 2 1)
          ask #(retrieval/retrieve-context
                inner (:state cold) (assoc (request 31 cell-a epoch) :force? true))
          before (ask)
          _ (store/append-episodes! inner [(episode "since" cell-a 30 0 [0] epoch)])
          current (ask)
          stale (fn [result] (count (remove #(= epoch (:regime-epoch %)) (:entries result))))
          stale-weight (context/context-weight 100 1.0)]
      {:epoch epoch :alarm (:last-alarm detector)
       :held-until-then (stale before)
       :stale-entries (stale current)
       :evictions (- (stale before) (stale current))
       :stale-weight stale-weight})))

(defn run-all []
  (let [return-result (return-gate)
        corridors (corridor-gate)
        regime (regime-gate)]
    {:schema-version 1 :benchmark :episodic
     :return return-result :corridors corridors :regime regime
     :metrics {:p99-ms (:p99-ms return-result)
               :queries (get-in return-result [:counters :queries])
               :cache-hits (get-in return-result [:counters :cache-hits])
               :rows-scanned (:scanned return-result)
               :evictions (:evictions regime)
               :blend-weight (:stale-weight regime)}
     :checks {:return-after-500
              (and (< (:log-loss return-result)
                      (:no-retrieval-log-loss return-result))
                   (< (:log-loss return-result)
                      (:wrong-cell-log-loss return-result))
                   (= 1 (:safe-choice return-result))
                   (<= (:scanned return-result) 256))
              :wing-disambiguation
              (and (:correct-wing? corridors)
                   (< (:log-loss corridors) (:wrong-wing-log-loss corridors))
                   (<= (:loaded corridors) 32))
              :regime-flip
              (and (= 2 (:epoch regime))
                   (pos? (:held-until-then regime))
                   (zero? (:stale-entries regime))
                   (pos? (:evictions regime))
                   (< (:stale-weight regime) 0.02))}}))

(defn -main [& _]
  (prn (run-all)))
