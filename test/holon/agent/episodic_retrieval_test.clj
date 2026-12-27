(ns holon.agent.episodic-retrieval-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.spatial :as spatial]
            [holon.store :as store]))

(def coarse-cells (spatial/all-cells 1))
(def cell-a (nth coarse-cells 0))
(def cell-b (nth coarse-cells 1))
(def cell-far (first (filter #(> (spatial/hop-distance cell-a %) 2) coarse-cells)))

(defn- frame [cell regime]
  {:level 2 :cell-id cell :cell-p1 cell :cell-p2 cell
   :layout-epoch 0 :regime-epoch regime :sojourn-scale 2.0})

(defn- episode [id cell tick outcome cues]
  {:ep-id id :level 2 :cell-id cell :cell-p1 cell :cell-p2 cell
   :layout-epoch 0 :regime-epoch 1 :episode-number 0
   :start-tick (max 0 (dec tick)) :end-tick tick :time-bucket 0
   :state-id (keyword (str "state-" id)) :action-or-option :move
   :outcome outcome :need-deltas {} :duration 1.0 :reward 0.0 :damage 0.0
   :surprise 0.0 :salience 2.0 :cue-sdr cues :payload {}})

(defn- counting-store [inner calls]
  (reify store/EpisodicStore
    (append-episodes! [_ episodes] (store/append-episodes! inner episodes))
    (query-episodes [_ query]
      (swap! calls inc)
      (store/query-episodes inner query))
    (update-episode-stats! [_ updates] (store/update-episode-stats! inner updates))
    (prune-episodes! [_ opts] (store/prune-episodes! inner opts))))

(defn- request [tick cell]
  {:tick tick :frame (frame cell 1) :goal-frames []
   :cue-bits [0] :hot-evidence 100 :regime-epoch 1})

(deftest base-recency-descriptors-are-present-from-tick-zero
  (let [descriptors (var-get (resolve 'holon.agent.episodic-retrieval/base-descriptors))
        result (descriptors {:tick 0 :frame {:level 2 :cell-id :cell :sojourn-scale 4}})]
    (is (some #(and (= :cell (:cell-id %)) (contains? % :since-tick)) result))
    (is (every? #(= 0 (long (:since-tick % 0)))
                (filter #(contains? % :since-tick) result)))))

(deftest cold-retrieval-is-bounded-and-deterministic
  (let [inner (episodic/memory-episodic-store)
        episodes (for [i (range 300)]
                   (episode (str "ep-" i) cell-a i i [0 (mod i 8)]))]
    (store/append-episodes! inner episodes)
    (let [result (retrieval/retrieve-context inner {} (request 300 cell-a))
          again (retrieval/retrieve-context inner {} (request 300 cell-a))]
      (is (<= (get-in result [:counters :scanned]) 256))
      (is (= 32 (count (:entries result))))
      (is (= 32 (get-in result [:counters :loaded])))
      (is (= (mapv :ep-id (:entries result))
             (mapv :ep-id (:entries again))))
      (is (not (contains? (:state result) :store)))
      (is (not (contains? (:state result) :episodic-store))))))

(deftest scan-accounting-counts-examined-nonmatches-within-budget
  (let [inner (episodic/memory-episodic-store)
        stale (for [i (range 1 101)]
                (episode (str "stale-" i) cell-a i i [0]))
        recent (episode "recent" cell-a 100 1 [0])]
    (store/append-episodes! inner (concat stale [recent]))
    (let [result (retrieval/retrieve-context inner {} (request 100 cell-a))]
      (is (= 32 (count (:entries result))))
      (is (= 32 (get-in result [:counters :loaded])))
      (is (= 43 (get-in result [:counters :scanned]))
          "ten rows within the frame's time scale plus the first stale row, then 32 salient rows")
      (is (<= (get-in result [:counters :scanned]) 256)))))

(deftest warm-cache-and-surprise-cooldown-avoid-redundant-queries
  (let [inner (episodic/memory-episodic-store)
        calls (atom 0)
        counted (counting-store inner calls)]
    (store/append-episodes! inner [(episode "a" cell-a 1 1 [0])])
    (let [cold (retrieval/retrieve-context counted {} (request 0 cell-a))
          after-cold @calls
          warm (retrieval/retrieve-context counted (:state cold) (request 1 cell-a))]
      (is (pos? after-cold))
      (is (= after-cold @calls) "steady ticks do not touch the database")
      (is (= (:entries cold) (:entries warm)))
      (retrieval/retrieve-context
       counted (:state warm) (assoc (request 2 cell-a) :surprise 1.0))
      (is (= after-cold @calls) "surprise inside four ticks stays on cache")
      (retrieval/retrieve-context
       counted (:state warm) (assoc (request 4 cell-a) :surprise 1.0))
      (is (> @calls after-cold) "surprise after four ticks refreshes evidence"))))

(deftest goals-widening-and-cue-fallback-cover-missing-current-evidence
  (let [inner (episodic/memory-episodic-store)]
    (store/append-episodes! inner [(episode "goal" cell-b 2 1 [0])])
    (let [result (retrieval/retrieve-context
                  inner {} (assoc (request 2 cell-a)
                                  :goal-frames [(frame cell-b 1)]))]
      (is (some #(= "goal" (:ep-id %)) (:entries result))))
    (let [inner2 (episodic/memory-episodic-store)]
      (store/append-episodes! inner2 [(episode "cue" cell-far 2 1 [0 9])])
      (let [result (retrieval/retrieve-context
                    inner2 {} (assoc (request 2 cell-a) :cue-bits [9]))]
        (is (some #(= "cue" (:ep-id %)) (:entries result)))
        (is (<= (get-in result [:counters :widenings]) 2))
        (is (true? (get-in result [:counters :fallback?])))))))

(deftest pinning-hysteresis-ttl-and-regime-eviction
  (let [inner (episodic/memory-episodic-store)]
    (store/append-episodes! inner [(episode "a" cell-a 1 1 [0])
                                   (episode "b" cell-a 2 2 [0])])
    (let [cold (retrieval/retrieve-context
                inner {} (assoc (request 1 cell-a) :pinned-ids #{"a"}))
          moved (retrieval/retrieve-context
                 inner (:state cold)
                 (assoc (request 2 cell-b) :force? true :hot-evidence 100))]
      (is (some #(= "a" (:ep-id %)) (:entries moved)))
      (let [expired (retrieval/retrieve-context
                     inner (:state moved)
                     (assoc (request 100 cell-b) :ttl 10 :hot-evidence 100))]
        (is (some #(= "a" (:ep-id %)) (:entries expired))
            "a pinned goal memory survives maneuvers and age")
        (is (not (some #(= "b" (:ep-id %)) (:entries expired)))
            "unpinned expired memory is evicted without a database refresh")
        (let [shocked (assoc (request 101 cell-b) :regime-epoch 2 :force? true)
              stale (retrieval/retrieve-context inner (:state expired) shocked)]
          (is (some #(= "a" (:ep-id %)) (:entries stale))
              "after a shock the old memory still holds")
          (store/append-episodes! inner [(assoc (episode "a2" cell-b 100 0 [0])
                                                :state-id :state-a :regime-epoch 2)])
          (is (= ["a2"] (keep #(#{"a" "a2"} (:ep-id %))
                              (:entries (retrieval/retrieve-context
                                         inner (:state expired) shocked))))
              "until something newer is known, even if it was pinned"))))))

(deftest replacement-hysteresis-preserves-near-equal-incumbents
  (let [inner (episodic/memory-episodic-store)
        row (episode "stable" cell-a 4 1 [0])]
    (store/append-episodes! inner [row])
    (let [cold (retrieval/retrieve-context inner {} (request 4 cell-a))]
      (store/update-episode-stats! inner [{:ep-id "stable" :salience 2.01}])
      (let [near (retrieval/retrieve-context
                  inner (:state cold) (assoc (request 100 cell-a) :force? true))]
        (is (= 2.0 (:salience (first (:entries near))))))
      (store/update-episode-stats! inner [{:ep-id "stable" :salience 8.0}])
      (let [better (retrieval/retrieve-context
                    inner (:state cold) (assoc (request 100 cell-a) :force? true))]
        (is (= 8.0 (:salience (first (:entries better)))))))))


(deftest active-basin-and-option-provide-a-state-fallback
  (let [inner (episodic/memory-episodic-store)]
    (store/append-episodes! inner [(episode "basin" cell-far 2 1 [])])
    (let [result (retrieval/retrieve-context
                  inner {} (assoc (request 2 cell-a)
                                  :cue-bits [] :active-basin :state-basin
                                  :active-option :move))]
      (is (= ["basin"] (mapv :ep-id (:entries result)))))))

(deftest episodes-recorded-under-a-former-name-are-found
  (let [inner (episodic/memory-episodic-store)
        ask (fn [folded]
              (map :ep-id (:entries (retrieval/retrieve-context
                                     inner {} {:tick 10 :goal-frames [] :cue-bits []
                                               :hot-evidence 0 :regime-epoch 1
                                               :state-id :state-new :folded-ids folded}))))]
    (store/append-episodes! inner [(episode "new" cell-a 5 1 [0])
                                   (episode "old" cell-b 4 1 [0])
                                   (episode "other" cell-b 4 2 [0])])
    (is (= ["new"] (ask [])))
    (is (= #{"new" "old"} (set (ask [:state-old]))))))

(deftest of-more-places-than-there-is-room-for-the-likeliest-are-asked-for
  (let [inner (episodic/memory-episodic-store)
        ;; the less likely it is, the later the agent was there
        belief (reverse (for [i (range 40)] {:place [0 i] :weight (/ (- 40 i) 820.0)}))]
    (store/append-episodes! inner (for [i (range 40)]
                                    (assoc (episode (str i) cell-a i 1 [0]) :state-id [0 i])))
    (is (= (set (for [i (range 32)] [0 i]))
           (set (map :state-id (:entries (retrieval/retrieve-context
                                          inner {} {:tick 100 :cue-bits [] :regime-epoch 1
                                                    :belief belief}))))))))
