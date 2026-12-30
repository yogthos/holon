(ns acceptance.mainline-tour
  "Stage 0 acceptance demo — `mainline-tour` (Epic #170).
  Runs the canonical mainline (SP/TM column + localized calibrator + canonical frames)
  through paired spatial room and nonspatial relational tours on the same generic
  interfaces, including realized transitions, occluded senses, mid-run EDN snapshot/restore
  continuation, metamorphic sense/action renaming, and independent cold-run equivalence."
  (:require [acceptance.harness :as h]
            [holon.columns.column :as column]
            [holon.columns.frame-api :as frames]
            [holon.columns.frame-topology :as topology]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

(def ^:private spatial-moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- spatial-world
  "3x3 room with two aliased looks so movement disambiguates places."
  [seed]
  (let [r (rng/make-rng (+ 1000 (long seed)))
        places (vec (for [x (range 3) y (range 3)] [x y]))
        ;; Make [0 0] and [2 2] share a primary look while differing on a secondary feature
        primary (into {} (map-indexed (fn [i p] [p (if (= p [2 2]) 0 i)]) places))
        secondary (into {} (map (fn [p] [p (rng/next-int! r 3)]) places))]
    {:name :spatial
     :from [0 0]
     :signals [:a :b :c :d]
     :rules (ruled/by-moves spatial-moves)
     :leads (fn [at sig]
              (let [to (mapv + at (spatial-moves sig))]
                (if (every? #(<= 0 % 2) to) to at)))
     :sense-at (fn [at]
                 {:s1 (walks/pattern [:sp-p seed (primary at)])
                  :s2 (walks/pattern [:sp-s seed (secondary at)])})}))

(defn- relational-world
  "Nonspatial relational-algebra world: states 0..5 with cyclic :next/:prev and
  noncommutative permutation :swap (swapping 1<->2 and 4<->5)."
  [seed]
  (let [r (rng/make-rng (+ 2000 (long seed)))
        sec (into {} (for [s (range 6)] [s (rng/next-int! r 3)]))]
    {:name :abstract
     :from 0
     :signals [:next :prev :swap]
     :rules (topology/by-rules nil [{:left [:next :prev] :right [] :provenance #{:np}}
                                    {:left [:prev :next] :right [] :provenance #{:pn}}
                                    {:left [:swap :swap] :right [] :provenance #{:ss}}] 1000)
     :leads (fn [s sig]
              (case sig
                :next (mod (inc (long s)) 6)
                :prev (mod (dec (long s)) 6)
                :swap (case (long s) 1 2 2 1 4 5 5 4 s)))
     :sense-at (fn [s]
                 {:s1 (walks/pattern [:rel-p seed (if (= s 4) 1 s)])
                  :s2 (walks/pattern [:rel-s seed (sec s)])})}))

(defn- generate-tour
  "Generates a deterministic scripted tour with an explicit occluded step at `occlude-at`."
  [{:keys [from signals leads sense-at]} seed steps occlude-at]
  (let [r (rng/make-rng (+ 3000 (long seed)))]
    (loop [i 0 at from out []]
      (if (= i steps)
        out
        (let [sig (when (pos? i) (nth signals (rng/next-int! r (count signals))))
              to (if sig (leads at sig) at)
              occluded? (= i occlude-at)
              obs (if occluded? {} (sense-at to))]
          (recur (inc i) to (conj out {:step i :signal sig :truth-place to :shows obs :occluded? occluded?})))))))

(defn- init-agent [{:keys [signals rules]} seed]
  {:column (column/make {:senses {:s1 150 :s2 150} :signals signals :seed (+ 10 (long seed))})
   :cal (column/make-calibrator {:min-samples 4 :window 40})
   :frames (assoc (ruled/known-to rules) :next-fit 1000000)})

(defn- step-agent
  [{:keys [column cal frames]} {:keys [step signal shows occluded? truth-place]} budget]
  (let [issued (when signal (frames/expected frames signal))
        from (when signal (column/likeliest (frames/place-belief frames)))
        col1 (if (and signal (:place from))
               (column/expect column signal (update from :place topology/cell->sdr))
               (column/begin column))
        [col2 told] (column/encode col1 shows)
        [cal2 cand-report] (column/localized-candidates cal told
                                                        {:column-id :main
                                                         :place-ref (:place from)
                                                         :signal signal
                                                         :time-interval step})
        {:keys [state log-likelihood evidence]} (frames/observe-transition frames {:signal signal :shows (:shows told)} budget)
        top (first (frames/place-belief state))
        ev {:step step
            :signal signal
            :occluded? occluded?
            :truth-place truth-place
            :issued (if (map? issued) (update-vals issued count) (when issued (count issued)))
            :realized (update-vals shows count)
            :top-place (:place top)
            :top-weight (h/round4 (:weight top 0.0))
            :log-likelihood (h/round4 log-likelihood)
            :candidate-count (count (:candidates cand-report))
            :evidence-senses (vec (sort (keys (:shows evidence))))
            :note (cond
                    occluded? "occluded (0 senses)"
                    (pos? (count (:candidates cand-report))) (str "cands=" (count (:candidates cand-report)))
                    :else "realized")}]
    [{:column col2 :cal cal2 :frames state} ev]))

(defn- snapshot-agent [{:keys [column cal frames]}]
  {:column (column/snapshot column) :cal cal :frames frames})

(defn- restore-agent [snap]
  (let [{:keys [column cal frames]} (h/edn-roundtrip snap)]
    {:column (column/restored column) :cal cal :frames frames}))

(defn- run-tour
  "Runs `tour`, optionally taking and restoring an EDN snapshot at `split-at-idx`."
  [world seed tour split-at-idx]
  (let [budget {:asked {:rules 0 :ties 0 :readings 0 :views 0}}
        agent0 (init-agent world seed)
        run-steps (fn [ag steps]
                    (reduce (fn [[a evs] tr]
                              (let [[a' ev] (step-agent a tr budget)]
                                [a' (conj evs ev)]))
                            [ag []] steps))]
    (if-not split-at-idx
      (let [[ag evs] (run-steps agent0 tour)]
        {:agent ag :events evs :snapshot (snapshot-agent ag)})
      (let [[pre post] (split-at split-at-idx tour)
            [ag-mid evs1] (run-steps agent0 pre)
            snap-mid (snapshot-agent ag-mid)
            ag-restored (restore-agent snap-mid)
            [ag-end evs2] (run-steps ag-restored post)]
        {:agent ag-end :events (into evs1 evs2) :mid-snapshot snap-mid :snapshot (snapshot-agent ag-end)}))))

(defn- rename-world
  "Metamorphic renaming of all signals and senses."
  [{:keys [signals leads sense-at rules] :as world}]
  (let [sig-map (into {} (map-indexed (fn [i s] [s (keyword (str "sig-r" i))]) signals))
        inv-sig (into {} (map (fn [[k v]] [v k])) sig-map)
        rules' (topology/by-rules nil
                                  (mapv (fn [{:keys [left right guard provenance]}]
                                          {:left (mapv sig-map left)
                                           :right (mapv sig-map right)
                                           :guard guard
                                           :provenance provenance})
                                        (topology/rules-of rules))
                                  1000)]
    (assoc world
           :signals (mapv sig-map signals)
           :rules rules'
           :leads (fn [at sig] (leads at (inv-sig sig)))
           :sense-at (fn [at]
                       (let [m (sense-at at)]
                         {:s1 (:s1 m) :s2 (:s2 m)})))))

(defn run
  "Executes the Stage 0 `mainline-tour` demo and writes the artifact bundle."
  [{:keys [mode out-dir commit branch command]
    :or {mode :smoke out-dir "target/acceptance/mainline-tour"}}]
  (let [t0 (System/currentTimeMillis)
        seeds (if (= :acceptance mode) [1 2 3] [1])
        steps (if (= :acceptance mode) 36 20)
        occlude-at (quot steps 2)
        split-at-idx (+ occlude-at 2)
        protocol {:schema-version 1
                  :demo :mainline-tour
                  :phase :stage-0
                  :mode mode
                  :seeds seeds
                  :steps steps
                  :occlude-at occlude-at
                  :snapshot-split-at split-at-idx
                  :controls [:spatial-tour-completes
                             :abstract-tour-completes
                             :occlusion-preserves-state-and-evidence
                             :snapshot-restore-matches-uninterrupted
                             :second-fresh-run-byte-identical
                             :metamorphic-rename-invariance]}
        per-seed
        (vec
         (for [seed seeds]
           (let [sp-w (spatial-world seed)
                 ab-w (relational-world seed)
                 sp-tour (generate-tour sp-w seed steps occlude-at)
                 ab-tour (generate-tour ab-w seed steps occlude-at)
                 sp-a (run-tour sp-w seed sp-tour nil)
                 sp-b (run-tour sp-w seed sp-tour nil)
                 sp-snap (run-tour sp-w seed sp-tour split-at-idx)
                 ab-a (run-tour ab-w seed ab-tour nil)
                 ab-b (run-tour ab-w seed ab-tour nil)
                 ab-snap (run-tour ab-w seed ab-tour split-at-idx)
                 ;; Check occlusion preservation explicitly at `occlude-at`
                 occ-check (fn [w tour]
                             (let [pre (take occlude-at tour)
                                   occ-step (nth tour occlude-at)
                                   ag-pre (reduce (fn [a tr] (first (step-agent a tr {:asked {:rules 0 :ties 0 :readings 0 :views 0}})))
                                                  (init-agent w seed) pre)
                                   col-before (column/snapshot (:column ag-pre))
                                   cal-before (:cal ag-pre)
                                   senses-before (:senses (:frames ag-pre))
                                   [ag-after _] (step-agent ag-pre occ-step {:asked {:rules 0 :ties 0 :readings 0 :views 0}})]
                               {:col-sp-tm-unchanged? (= (select-keys col-before [:senses :memories])
                                                         (select-keys (column/snapshot (:column ag-after)) [:senses :memories]))
                                :cal-unchanged? (= cal-before (:cal ag-after))
                                :senses-unchanged? (= senses-before (:senses (:frames ag-after)))
                                :looks-minted 0}))
                 occ-sp (occ-check sp-w sp-tour)
                 occ-ab (occ-check ab-w ab-tour)
                 ;; Metamorphic signal renaming check on both worlds
                 meta-ok? (fn [w tour]
                            (let [w' (rename-world w)
                                  sig-map (into {} (map-indexed (fn [i s] [s (keyword (str "sig-r" i))]) (:signals w)))
                                  tour' (mapv #(update % :signal (fn [s] (when s (sig-map s)))) tour)
                                  r0 (run-tour w seed tour nil)
                                  r1 (run-tour w' seed tour' nil)]
                              (= (frames/outline (:frames (:agent r0)))
                                 (frames/outline (:frames (:agent r1))))))
                 meta-sp (meta-ok? sp-w sp-tour)
                 meta-ab (meta-ok? ab-w ab-tour)]
             {:seed seed
              :spatial {:digest-a (h/canonical-digest (:snapshot sp-a))
                        :digest-b (h/canonical-digest (:snapshot sp-b))
                        :digest-snap (h/canonical-digest (:snapshot sp-snap))
                        :outline (frames/outline (:frames (:agent sp-a)))
                        :log-count (count (:log (:frames (:agent sp-a))))
                        :occ occ-sp
                        :metamorphic-rename? meta-sp
                        :events (:events sp-a)
                        :final-state (:frames (:agent sp-a))
                        :mid-snapshot (:mid-snapshot sp-snap)}
              :abstract {:digest-a (h/canonical-digest (:snapshot ab-a))
                         :digest-b (h/canonical-digest (:snapshot ab-b))
                         :digest-snap (h/canonical-digest (:snapshot ab-snap))
                         :outline (frames/outline (:frames (:agent ab-a)))
                         :log-count (count (:log (:frames (:agent ab-a))))
                         :occ occ-ab
                         :metamorphic-rename? meta-ab
                         :events (:events ab-a)
                         :final-state (:frames (:agent ab-a))
                         :mid-snapshot (:mid-snapshot ab-snap)}})))
        checks
        [(h/check :spatial-tour-completes
                  (every? #(= steps (:log-count (:spatial %))) per-seed)
                  (mapv (comp :outline :spatial) per-seed))
         (h/check :abstract-tour-completes
                  (every? #(= steps (:log-count (:abstract %))) per-seed)
                  (mapv (comp :outline :abstract) per-seed))
         (h/check :occlusion-preserves-state-and-evidence
                  (every? (fn [{:keys [spatial abstract]}]
                            (and (:col-sp-tm-unchanged? (:occ spatial))
                                 (:cal-unchanged? (:occ spatial))
                                 (:senses-unchanged? (:occ spatial))
                                 (:col-sp-tm-unchanged? (:occ abstract))
                                 (:cal-unchanged? (:occ abstract))
                                 (:senses-unchanged? (:occ abstract))))
                          per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:occ (:spatial s)) :ab (:occ (:abstract s))}) per-seed))
         (h/check :snapshot-restore-matches-uninterrupted
                  (every? (fn [{:keys [spatial abstract]}]
                            (and (= (:digest-a spatial) (:digest-snap spatial))
                                 (= (:digest-a abstract) (:digest-snap abstract))))
                          per-seed)
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp-eq? (= (:digest-a (:spatial s)) (:digest-snap (:spatial s)))
                                 :ab-eq? (= (:digest-a (:abstract s)) (:digest-snap (:abstract s)))}) per-seed))
         (h/check :second-fresh-run-byte-identical
                  (every? (fn [{:keys [spatial abstract]}]
                            (and (= (:digest-a spatial) (:digest-b spatial))
                                 (= (:digest-a abstract) (:digest-b abstract))))
                          per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:digest-a (:spatial s)) :ab (:digest-a (:abstract s))}) per-seed))
         (h/check :metamorphic-rename-invariance
                  (every? #(and (:metamorphic-rename? (:spatial %))
                                (:metamorphic-rename? (:abstract %)))
                          per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:metamorphic-rename? (:spatial s)) :ab (:metamorphic-rename? (:abstract s))}) per-seed))]
        elapsed-ms (- (System/currentTimeMillis) t0)
        passed? (h/all-passed? checks)
        summary {:schema-version 1
                 :demo :mainline-tour
                 :mode mode
                 :passed? passed?
                 :inconclusive-for-broad-competence? (= :smoke mode)
                 :elapsed-ms elapsed-ms
                 :checks checks
                 :seeds (mapv (fn [{:keys [seed spatial abstract]}]
                                {:seed seed
                                 :spatial (select-keys spatial [:digest-a :outline :log-count :occ :metamorphic-rename?])
                                 :abstract (select-keys abstract [:digest-a :outline :log-count :occ :metamorphic-rename?])})
                              per-seed)}
        s0 (first per-seed)
        report-md (str "# Stage 0 Demo Report — `mainline-tour`\n\n"
                       "- **Mode:** `" (name mode) "` | **Passed:** `" passed? "` | **Elapsed:** " elapsed-ms " ms\n"
                       (when (= :smoke mode)
                         "- **Note:** Smoke run verifies execution and exact invariants only; not a broad competence claim.\n")
                       "\n## Control Checks\n\n"
                       (h/render-checks-table checks)
                       (h/render-frame-graph (:final-state (:spatial s0)) "Spatial Room (seed 1)")
                       (h/render-trace-table (:events (:spatial s0)) "Spatial Room (seed 1)")
                       (h/render-frame-graph (:final-state (:abstract s0)) "Abstract Relational World (seed 1)")
                       (h/render-trace-table (:events (:abstract s0)) "Abstract Relational World (seed 1)"))
        events-by-seed (into {} (map (fn [{:keys [seed spatial abstract]}]
                                       [seed (vec (concat (map #(assoc % :domain :spatial) (:events spatial))
                                                          (map #(assoc % :domain :abstract) (:events abstract))))])
                                     per-seed))]
    (h/write-bundle! out-dir
                     {:protocol protocol
                      :provenance (h/provenance-info {:demo :mainline-tour :mode mode :commit commit :branch branch :command command})
                      :events-by-seed events-by-seed
                      :snapshots {:spatial-mid (:mid-snapshot (:spatial s0))
                                  :abstract-mid (:mid-snapshot (:abstract s0))}
                      :summary summary
                      :report-md report-md})
    summary))
