(ns holon.agent.episodic-retrieval-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.spatial :as spatial]
            [holon.store :as store]
            [holon.store.sqlite :as sqlite]))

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

(deftest one-search-from-a-cell-answers-for-all-rows
  (let [cells (spatial/all-cells 3)
        here (first cells)
        inner (episodic/memory-episodic-store)
        looked (atom 0)
        neighbors spatial/cell-neighbors]
    (store/append-episodes!
     inner (for [i (range 32)]
             (assoc (episode (str "ep-" i) (nth cells (* 29 (inc i))) i 1 [0])
                    :state-id :here :action-or-option i)))
    (with-redefs [spatial/cell-neighbors (fn [cell] (swap! looked inc) (neighbors cell))]
      (is (= 32 (count (:entries (retrieval/retrieve-context
                                  inner {} (assoc (request 40 here) :state-id :here)))))))
    (is (<= @looked (count cells)) "the neighbours of a cell are asked for once at most")))

(deftest the-score-counts-the-hops-to-the-nearest-frame
  (let [cells (into {} (for [L [1 2 3]] [L (spatial/all-cells L)]))
        at (fn [L i] (nth (cells L) (mod (* 37 i) (count (cells L)))))
        frames [(frame (at 3 1) 1) (frame (at 2 9) 1) (frame nil 1)]
        rows (for [i (range 24)]
               (assoc (episode (str "ep-" i) (when (pos? (mod i 8)) (at (inc (mod i 3)) i)) 40 1 [])
                      :state-id :here :action-or-option i))
        coarse (fn [cell L] (if (= L (spatial/cell-resolution cell)) cell (spatial/cell-parent cell L)))
        hops (fn [a b]
               (when (and a b)
                 (let [L (min (spatial/cell-resolution a) (spatial/cell-resolution b))]
                   (spatial/hop-distance (coarse a L) (coarse b L)))))
        inner (episodic/memory-episodic-store)]
    (store/append-episodes! inner rows)
    (is (= (into {} (for [{:keys [ep-id cell-id]} rows]
                      [ep-id (* -1.5 (reduce min (or (seq (keep #(hops cell-id (:cell-id %)) frames)) [0])))]))
           (into {} (map (juxt :ep-id :retrieval-score))
                 (:entries (retrieval/retrieve-context
                            inner {} (assoc (request 40 nil) :frame (first frames) :goal-frames (rest frames)
                                            :state-id :here :cue-bits []))))))))

(deftest what-looked-alike-long-ago-leaves-room-for-what-is-near
  (let [db (sqlite/open ":memory:")
        episodes (concat [(episode "alike" cell-far 1 1 [5 6])]
                         (for [i (range 300)]
                           (episode (str "other-" i) cell-far (+ 2 i) i [7 8]))
                         [(episode "near" cell-a 400 1 [7 8])])]
    (try
      (doseq [[label s] {"in memory" (episodic/memory-episodic-store)
                         "in SQLite" (episodic/sqlite-episodic-store db)}]
        (testing label
          (store/append-episodes! s episodes)
          (let [result (retrieval/retrieve-context
                        s {} (assoc (request 401 cell-a)
                                    :cue-bits [5 6] :earlier-runs? true))]
            (is (= #{"alike" "near"} (set (map :ep-id (:entries result)))))
            (is (< (get-in result [:counters :scanned]) 10)))))
      (finally (sqlite/close db)))))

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
      (let [surprised (retrieval/retrieve-context
                       counted (:state warm) (assoc (request 2 cell-a) :surprise 1.0))
            after-surprise @calls]
        (is (> after-surprise after-cold) "a first surprise asks")
        (retrieval/retrieve-context
         counted (:state surprised) (assoc (request 5 cell-a) :surprise 1.0))
        (is (= after-surprise @calls) "surprise inside four ticks stays on cache")
        (retrieval/retrieve-context
         counted (:state surprised) (assoc (request 6 cell-a) :surprise 1.0))
        (is (> @calls after-surprise) "surprise after four ticks refreshes evidence")))))

(deftest only-a-query-that-surprise-made-starts-its-cooldown
  (let [store (episodic/memory-episodic-store)
        surprised (fn [tick cell] (assoc (request tick cell) :surprise 1.0))
        steps [[(request 0 cell-a) :cold]
               [(surprised 1 cell-a) :surprise]
               [(surprised 2 cell-a) nil]
               [(surprised 3 cell-b) :structure]
               [(surprised 4 cell-b) nil]
               [(surprised 5 cell-b) :surprise]
               [(assoc (request 7 cell-b) :force? true) :forced]
               [(surprised 8 cell-b) nil]
               [(surprised 9 cell-b) :surprise]
               [(assoc (request 20 cell-b) :hot-evidence 0) :evidence]
               [(surprised 21 cell-b) :surprise]]]
    (store/append-episodes! store [(episode "a" cell-a 0 1 [0])])
    (is (= (map second steps)
           (map #(get-in % [:counters :trigger])
                (rest (reductions (fn [{:keys [state]} [request _]]
                                    (retrieval/retrieve-context store state request))
                                  {} steps)))))))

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
