(ns holon.agent.episodic-retrieval-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.agent.spacetime :as spacetime]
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

(defn- of-run
  "A `row` of the run that began at tick `began`."
  [began row]
  (assoc-in row [:payload :named-by] began))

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
        episodes (concat [(of-run 0 (episode "alike" cell-far 1 1 [5 6]))]
                         (for [i (range 300)]
                           (of-run 0 (episode (str "other-" i) cell-far (+ 2 i) i [7 8])))
                         [(of-run 350 (episode "near" cell-a 400 1 [7 8]))])]
    (try
      (doseq [[label s] {"in memory" (episodic/memory-episodic-store)
                         "in SQLite" (episodic/sqlite-episodic-store db)}]
        (testing label
          (store/append-episodes! s episodes)
          (let [result (retrieval/retrieve-context
                        s {} (assoc (request 401 cell-a) :named-by 350
                                    :cue-bits [5 6] :features [5 6]))]
            (is (= #{"alike" "near"} (set (map :ep-id (:entries result)))))
            (is (< (get-in result [:counters :scanned]) 10)))))
      (finally (sqlite/close db)))))

(defn- told
  "The names, states and acts of what is recalled at tick 100 of `rows`, given as
  [name run tick state act more], with either store. The run that began at tick 50
  is in :here now, sees [5 6 7] and keeps [5 6] of that."
  [rows & {:as more}]
  (let [db (sqlite/open ":memory:")
        rows (for [[id run tick state act more] rows]
               (merge (of-run run (episode id cell-far tick id [5 6])) {:state-id state :action-or-option act} more))
        [in-memory in-sqlite]
        (try
          (mapv (fn [s]
                  (store/append-episodes! s rows)
                  (map (juxt :ep-id :state-id :action-or-option)
                       (:entries (retrieval/retrieve-context
                                  s {} (merge (request 100 cell-a)
                                              {:named-by 50 :state-id :here :cue-bits [5 6] :features [5 6 7]}
                                              more)))))
                [(episodic/memory-episodic-store) (episodic/sqlite-episodic-store db)])
          (finally (sqlite/close db)))]
    (is (= in-memory in-sqlite))
    (set in-memory)))

(deftest another-run-is-recalled-by-looks-not-by-name
  (let [own ["own" 50 60 :here 0]
        alike ["alike" 0 10 :there 1]
        same-name ["same name" 0 11 :here 2 {:cue-sdr [5 6 9]}]
        same-cell ["same cell" 0 12 :there 3 {:cell-id cell-a :cue-sdr [5]}]]
    (is (= #{["own" :here 0] ["alike" :here 1]} (told [own alike same-name same-cell])))
    (is (= #{["own" :here 0]} (told [own (assoc alike 4 0)]))
        "own experience counts instead")
    (is (= #{["own" :before 0]} (told [(assoc own 3 :before) (assoc alike 4 0)] :folded-ids [:before]))
        "also under a former name")
    (is (= #{["alike" :here 1]} (told [["later" 80 90 :here 0 {:cue-sdr [9]}] alike]))
        "a later run is another run too")))

(deftest a-look-that-was-several-places-does-not-tell-which-it-is
  (let [this ["this" 0 20 :there 1] that ["that" 0 10 :elsewhere 2]]
    (is (= #{["this" :here 1]} (told [this])))
    (is (= #{} (told [this that])))
    (is (= #{} (told [this that ["one place" 30 40 :there 1]]))
        "no matter how another run saw it")
    (testing "in this run"
      (is (= #{["own" :elsewhere 0]} (told [this ["own" 50 60 :elsewhere 0]])))
      (is (= #{["this" :here 1] ["own" :here 0]} (told [this ["own" 50 60 :here 0]]))))
    (testing "however much it has found here itself since"
      (doseq [n [1 31 40 300]
              :let [;; the last one was found in this cell, so of these only that is recalled
                    found (for [i (range n)]
                            [(str "own " i) 50 (+ 51 i) :here 0 (when (= i (dec n)) {:cell-id cell-a})])
                    own [(str "own " (dec n)) :here 0]]]
        (is (= #{own ["this" :here 1]} (told (cons this found) :tick 400)))
        (is (= #{own} (told (concat [this that] found) :tick 400)))))))

(deftest of-another-run-only-its-latest-regime-holds
  (let [before ["before" 0 10 :there 1 {:regime-epoch 1}]
        since ["since" 0 20 :there 1 {:regime-epoch 2}]
        not-since ["not since" 0 11 :there 2 {:regime-epoch 1}]]
    ;; the present regime has the number of the former one
    (is (= #{["since" :here 1] ["not since" :here 2]} (told [before since not-since])))))

(deftest another-run-does-not-crowd-out-what-is-near
  (let [near (nth (seq (disj (set (spacetime/spatial-ring cell-a)) cell-a)) 0)
        others (for [i (range 40)]
                 [(str "other " i) 0 i :there i {:cell-id cell-a :cue-sdr [9]}])]
    (is (= #{["near" :next 0]}
           (told (cons ["near" 50 98 :next 0 {:cell-id near :cue-sdr [9]}] others))))))

(deftest what-others-told-of-a-place-is-not-kept-elsewhere
  (let [s (episodic/memory-episodic-store)
        ask (fn [state request]
              (retrieval/retrieve-context s state (merge {:named-by 50 :hot-evidence 100 :goal-frames []} request)))
        here {:tick 60 :state-id :here :active-basin 1 :cue-bits [5] :features [5]}
        there {:tick 61 :state-id :there :active-basin 2 :cue-bits [6] :features [6]}
        known #(map (juxt :ep-id :state-id) (:entries %))]
    (store/append-episodes! s [(of-run 0 (episode "five" cell-a 1 1 [5])) (of-run 0 (episode "six" cell-a 2 2 [6]))])
    (let [first-look (ask {} here) again (ask (:state first-look) (assoc here :tick 61))
          moved (ask (:state again) there)]
      (is (= [["five" :here]] (known first-look) (known again)))
      (is (= [["six" :there]] (known moved)))
      (is (= [["five" :here]] (known (ask (:state moved) (assoc here :tick 62))))))))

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

(defn- recalled-of
  "Of how many episodes at each place is told if the agent may be at those of a belief, in a
  store with the rows."
  [rows belief]
  (let [inner (episodic/memory-episodic-store)]
    (store/append-episodes! inner rows)
    (->> (assoc (request 100 cell-a) :belief belief)
         (retrieval/retrieve-context inner {})
         :entries
         (map :state-id)
         frequencies)))

(deftest of-more-places-than-there-is-room-for-the-likeliest-are-asked-for
  (doseq [[domain place] {"rooms" (fn [i] [(quot i 8) (mod i 8)]) "algebra" (fn [i] [i])}]
    (testing domain
      (is (= (zipmap (map place (range 8 40)) (repeat 1))
             (recalled-of (for [i (range 40) act (range 20)]
                            ;; the likelier it is, the longer ago the agent was there
                            (assoc (episode (str i " " act) cell-far (- 40 i) 1 [0])
                                   :state-id (place i) :action-or-option act))
                          (for [i (range 40)]
                            {:place (place i) :weight (/ (inc i) 820.0)})))
          "each of them, however much there is of the others"))))

(deftest where-the-agent-may-be-comes-before-what-is-only-near
  (doseq [[domain [one other near]] {"rooms" [[0 0] [2 1] [1 0]] "algebra" [[2] [4] [3]]}]
    (testing domain
      (let [at (fn [place cell n since]
                 (for [i (range n)]
                   (assoc (episode (str place i) cell (+ since i) 1 [0])
                          :state-id place :action-or-option i)))]
        (is (= {one 3 other 3 near 26}
               (recalled-of (concat (at one cell-far 3 0) (at other cell-far 3 3)
                                    (at near cell-a 40 50))
                            [{:place one :weight 0.9} {:place other :weight 0.1}])))))))

(deftest what-is-pinned-is-kept-wherever-the-agent-may-be
  (doseq [[domain [one other goal]] {"rooms" [[0 0] [2 1] [1 2]] "algebra" [[2] [4] [6]]}]
    (testing domain
      (let [inner (episodic/memory-episodic-store)
            ask (fn [state places]
                  (retrieval/retrieve-context
                   inner state (assoc (request 100 cell-a) :pinned-ids #{"goal"}
                                      :belief (for [place places] {:place place :weight 0.5}))))]
        (store/append-episodes!
         inner (cons (assoc (episode "goal" cell-far 0 1 [0]) :state-id goal)
                     (for [place [one other] act (range 40)]
                       (assoc (episode (str place act) cell-far (+ 10 act) 1 [0])
                              :state-id place :action-or-option act))))
        (is (= {goal 1 one 16 other 15}
               (->> (ask (:state (ask {} [goal])) [one other])
                    :entries
                    (map :state-id)
                    frequencies)))))))

(deftest what-is-pinned-but-not-found-is-no-episode
  (doseq [[domain place] {"rooms" [0 0] "algebra" [2]}]
    (testing domain
      (let [inner (episodic/memory-episodic-store)
            ask (fn [state tick]
                  (retrieval/retrieve-context
                   inner state (assoc (request tick cell-a) :pinned-ids #{"found" "gone"} :ttl 1)))]
        (store/append-episodes! inner [(assoc (episode "found" cell-a 0 1 [0]) :state-id place)])
        (let [{:keys [state entries]} (ask {} 1)]
          (is (= [["found" place]] (map (juxt :ep-id :state-id) entries)))
          (is (= [["found" place]] (map (juxt :ep-id :state-id) (:entries (ask state 50))))
              "and what was found stays, however long ago it was"))))))
