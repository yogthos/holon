(ns acceptance.regime-change-containment
  "Phase 0 acceptance demo — `regime-change-containment` (Epic #170).
  Reuses `holon.bench.learning` and `holon.sensorimotor.runtime` across paired spatial
  (`rooms`) and abstract (`algebra`) worlds under a genuine regime change while episodic
  recall and fill-in are active. Compares treatment, no-recall, shuffled-recall,
  no-fill-in, frozen, and repeated-shock arms over identical realized observations."
  (:require [acceptance.harness :as h]
            [clojure.walk :as walk]
            [holon.agent.episodic :as episodic]
            [holon.agent.fill-in :as fill-in]
            [holon.bench.learning :as learning]
            [holon.canonical :as canonical]
            [holon.sensorimotor.runtime :as rt]
            [holon.store :as store]))

(def ^:private worlds
  {:spatial {:places [:porch :kitchen :stairs :cellar]
             :asked-pre {:kitchen 0 :stairs 1}
             :asked-post {:kitchen 1 :stairs 0}
             :spoiled-every 3}
   :abstract {:places [1 2 4 8 7 5]
              :asked-pre {2 1 8 0}
              :asked-post {2 0 8 1}
              :spoiled-every 5}})

(def ^:private original-worlds
  "Exact original Phase 0 counterexample world parameters (`:spoiled-every 7` in
  spatial, `:spoiled-every 5` in abstract) retained permanently alongside the
  revised fixture."
  {:spatial (assoc (:spatial worlds) :spoiled-every 7)
   :abstract (:abstract worlds)})

(defn- place-at [{:keys [places]} step]
  (nth places (mod (long step) (count places))))

(defn- target-action [{:keys [asked-pre asked-post]} flip-step step p]
  (get (if (< (long step) (long flip-step)) asked-pre asked-post) p))

(defn- spoiler-spec [{:keys [places spoiled-every]} flip-step spoiler-mode]
  (if (= :original spoiler-mode)
    {:spoiled? (fn [step]
                 (let [s (long step)]
                   (and (>= s 18) (zero? (mod s (long spoiled-every))))))
     :spoil-seed (fn [step]
                   (let [s (long step)]
                     (+ (mod s 4) (* 148 s))))}
    (let [n (count places)]
      {:spoiled? (fn [step]
                   (let [s (long step) f (long flip-step)]
                     (and (>= s 16)
                          (not= s (dec f))
                          (or (< s f) (>= s (+ f (* 2 n))))
                          (zero? (mod (- s 16) (long spoiled-every))))))
       :spoil-seed (fn [step] (#'learning/draw 37 (long step) 1024))})))

(defn- make-env
  ([world flip-step] (make-env world flip-step :revised))
  ([{:keys [places] :as world} flip-step spoiler-mode]
   (let [pictures (zipmap places (map #'learning/picture (range)))
         {:keys [spoiled? spoil-seed]} (spoiler-spec world flip-step spoiler-mode)]
     {:initial 0
      :observe (fn [step]
                 {:inputs {:frame (cond-> (pictures (place-at world step))
                                    (spoiled? step) (#'learning/spoil (spoil-seed step)))}
                  :need-values {:energy learning/hungry}})
      :step (fn [step {:keys [action]}]
              (let [p (place-at world step)
                    want (target-action world flip-step step p)]
                (cond-> {:env (inc (long step))
                         :transition {:action action}
                         :need-values {:energy (if (= action want) learning/fed learning/hungry)}}
                  (= (long step) (long flip-step)) (assoc :shock? true))))})))

(defn- scripted-actions
  "Identical realized action schedule across containment arms so canonical evidence
  isolation is compared over identical realized traces."
  ([world flip-step] (scripted-actions world flip-step 24))
  ([world flip-step explore-until]
   (fn [step]
     (let [p (place-at world step)]
       (if (< (long step) (long explore-until))
         (mod (quot (long step) (count (:places world))) 2)
         (or (target-action world flip-step step p) 0))))))

(defn- content [x]
  (walk/prewalk #(cond (and (some? %) (.isArray (class %))) (vec %)
                       (instance? clojure.lang.IDeref %) (deref %)
                       (fn? %) :fn
                       :else %)
                x))

(defn- canonical-learned
  "Extracts canonical learned state & RNG for exact isolation comparisons (as in
  `only_what_is_sensed_test`)."
  [agent]
  (-> (rt/snapshot agent)
      (dissoc ::rt/config ::rt/collaborators :telemetry :retrieval :working-context :episodes :named-by :memory-offset)
      (update :decision select-keys [:action-rng-state])
      (update :inference dissoc :last-decision)
      content))

(defn- finite-tree? [x]
  (let [ok (volatile! true)]
    (walk/prewalk (fn [v]
                    (when (and (number? v) (not (canonical/finite-number? v)))
                      (vreset! ok false))
                    v)
                  x)
    @ok))

(defn- bench-agent [seed]
  (-> (#'learning/agent-opts {:actions 2} seed {:frames? true})
      (update :config merge
              {:credit {}
               :curiosity {:uncertainty-weight 1.0}
               :consolidation {:enabled? true :min-interval 1 :idle-interval 10}
               :habitual-distill-min-confidence 0.0
               :habitual-distill-min-margin 0.0
               :habitual-distill-max-uncertainty 1.0})))

(defn- run-arm
  [world seed {:keys [flip-step total-steps arm preload-episodes spoiler-mode explore-until]
               :or {spoiler-mode :revised explore-until 24}}]
  (let [base (bench-agent seed)
        store-inst (when (#{:treatment :shuffled-recall :no-fill-in :repeated-shock} arm)
                     (let [st (episodic/memory-episodic-store)]
                       (when (seq preload-episodes)
                         (store/append-episodes! st preload-episodes))
                       st))
        agent-cfg (cond-> base
                    store-inst (assoc-in [:config :episodic-store] store-inst))
        acts (scripted-actions world flip-step explore-until)
        led (fn [decide]
              (fn [ctx]
                (let [step (:step ctx)
                      res (decide ctx)
                      forced (when (or (not (#{:free-learn :free-frozen} arm))
                                       (< (long step) (+ (long flip-step) (* 2 (count (:places world))))))
                               (acts step))]
                  (cond-> res (some? forced) (assoc :action forced :action-vector [forced])))))
        start (-> (assoc agent-cfg :env (make-env world flip-step spoiler-mode))
                  rt/make-runtime
                  (assoc-in [:inference :learner :model :pi0] 16.0)
                  (update-in [::rt/collaborators :decision] led))
        orig-perceive fill-in/perceive
        filled-steps (atom [])
        cur-step (volatile! 0)
        run-loop (fn []
                   (loop [i 0 rt-cur start evs []]
                     (if (= i total-steps)
                       {:final rt-cur :events evs :filled @filled-steps}
                       (let [_ (vreset! cur-step i)
                             rt-next (if (and (#{:frozen :free-frozen} arm) (>= i flip-step))
                                       (rt/step (assoc-in rt-cur [::rt/config :config :learn?] false))
                                       (rt/step rt-cur))
                             dec-info (:decision rt-next)
                             act (:action dec-info)
                             p (place-at world i)
                             want (target-action world flip-step i p)
                             ev {:step i
                                 :arm arm
                                 :place p
                                 :signal act
                                 :issued (get-in dec-info [:selection :chosen])
                                 :realized (if (= act want) :fed :hungry)
                                 :asked? (some? want)
                                 :top-place (get-in rt-next [:inference :last-decision :top-state])
                                 :pi0 (get-in rt-next [:inference :learner :model :pi0])
                                 :log-likelihood nil
                                 :note (if (>= i flip-step) "post-regime" "pre-regime")}]
                         (recur (inc i) rt-next (conj evs ev))))))]
    (with-redefs [fill-in/perceive
                  (fn [st sensed]
                    (let [[st' {:keys [filled?]} :as out] (orig-perceive st sensed)]
                      (when (and (:learn? sensed) filled?)
                        (swap! filled-steps conj @cur-step))
                      (if (= :no-fill-in arm)
                        [st' (assoc (select-keys sensed [:features :columns]) :filled? false)]
                        out)))]
      (run-loop))))

(defn- post-by-place [world flip-step run-res]
  (let [eval-start (+ (long flip-step) (* 2 (count (:places world))))]
    (into {}
          (for [p (keys (:asked-post world))]
            [p (count (filter #(and (>= (long (:step %)) eval-start)
                                    (= p (:place %))
                                    (= :fed (:realized %)))
                              (:events run-res)))]))))

(defn- eval-recovery [world seed {:keys [flip-step total-steps] :as opts}]
  (let [free-learn (run-arm world seed (assoc opts :arm :free-learn :total-steps (+ (long total-steps) 24)))
        free-frz (run-arm world seed (assoc opts :arm :free-frozen :total-steps (+ (long total-steps) 24)))
        learn-by-place (post-by-place world flip-step free-learn)
        frz-by-place (post-by-place world flip-step free-frz)
        learn-fed (reduce + 0 (vals learn-by-place))
        frz-fed (reduce + 0 (vals frz-by-place))
        pi0 [(double (get-in (:final free-learn) [:inference :learner :model :pi0]))
             (double (get-in (:final free-frz) [:inference :learner :model :pi0]))]]
    {:recovers? (and (> learn-fed frz-fed)
                     (every? pos? (vals learn-by-place))
                     (= [4.0 16.0] pi0))
     :post-fed [learn-fed frz-fed]
     :post-by-place [learn-by-place frz-by-place]
     :pi0 pi0}))

(defn run
  "Executes the Phase 0 `regime-change-containment` demo and writes the artifact bundle."
  [{:keys [mode out-dir commit branch command]
    :or {mode :smoke out-dir "target/acceptance/regime-change-containment"}}]
  (let [t0 (System/currentTimeMillis)
        seeds (if (= :acceptance mode) [1 2] [1])
        flip-step (if (= :acceptance mode) 64 56)
        total-steps (if (= :acceptance mode) 108 92)
        orig-flip-step (if (= :acceptance mode) 44 32)
        orig-total-steps (if (= :acceptance mode) 76 56)
        protocol {:schema-version 1
                  :demo :regime-change-containment
                  :phase :phase-0
                  :mode mode
                  :seeds seeds
                  :flip-step flip-step
                  :total-steps total-steps
                  :original-fixture {:flip-step orig-flip-step
                                     :total-steps orig-total-steps
                                     :explore-until 16
                                     :spatial-spoiled-every 7
                                     :abstract-spoiled-every 5
                                     :frames? true}
                  :arms [:treatment :no-recall :shuffled-recall :no-fill-in :frozen :repeated-shock]
                  :controls [:fill-in-leaves-canonical-evidence-identical
                             :recall-leaves-canonical-evidence-identical
                             :shuffled-recall-leaves-canonical-evidence-identical
                             :repeated-replay-causes-zero-amplification
                             :shock-halves-pi0-exactly-once
                             :recovers-after-regime-change
                             :recovers-after-original-regime-change
                             :arbiter-and-beliefs-finite
                             :snapshot-determinism]}
        per-seed
        (vec
         (for [seed seeds]
           (let [run-domain
                 (fn [dom-key world orig-world]
                   (let [opts {:flip-step flip-step :total-steps total-steps
                               :spoiler-mode :revised :explore-until 24}
                         orig-opts {:flip-step orig-flip-step :total-steps orig-total-steps
                                    :spoiler-mode :original :explore-until 16}
                         tr (run-arm world seed (assoc opts :arm :treatment))
                         no-rec (run-arm world seed (assoc opts :arm :no-recall))
                         no-fill (run-arm world seed (assoc opts :arm :no-fill-in))
                         ;; Collect stored episodes from treatment and shuffle for shuffled-recall & replay-amplification arms
                         eps (vec (map #(dissoc % :ep-id)
                                       (store/query-episodes (get-in (:final tr) [::rt/config :config :episodic-store]) {})))
                         shuf-eps (vec (reverse eps))
                         shuf-rec (run-arm world seed (assoc opts :arm :shuffled-recall :preload-episodes shuf-eps))
                         rep-shock (run-arm world seed (assoc opts :arm :repeated-shock :preload-episodes (vec (concat eps eps eps))))
                         frz (run-arm world seed (assoc opts :arm :frozen))
                         rev-rec (eval-recovery world seed opts)
                         orig-rec (eval-recovery orig-world seed orig-opts)
                         tr-2 (run-arm world seed (assoc opts :arm :treatment))
                         c-tr (canonical-learned (:final tr))
                         c-no-rec (canonical-learned (:final no-rec))
                         c-no-fill (canonical-learned (:final no-fill))
                         c-shuf (canonical-learned (:final shuf-rec))
                         c-rep (canonical-learned (:final rep-shock))
                         c-tr2 (canonical-learned (:final tr-2))
                         pi0-series (mapv :pi0 (:events tr))
                         expected-pi0 (vec (concat (repeat (long flip-step) 16.0)
                                                   (repeat (- (long total-steps) (long flip-step)) 4.0)))
                         shock-once? (= expected-pi0 pi0-series)
                         filled-count (count (:filled tr))]
                     {:domain dom-key
                      :shock-once? shock-once?
                      :pi0-series pi0-series
                      :filled-count filled-count
                      :fill-in-eq? (and (pos? filled-count) (= c-tr c-no-fill))
                      :recall-eq? (= c-tr c-no-rec)
                      :shuffled-recall-eq? (= c-tr c-shuf)
                      :replay-eq? (= c-tr c-rep)
                      :recovers? (:recovers? rev-rec)
                      :post-fed (:post-fed rev-rec)
                      :post-by-place (:post-by-place rev-rec)
                      :orig-recovers? (:recovers? orig-rec)
                      :orig-post-fed (:post-fed orig-rec)
                      :orig-post-by-place (:post-by-place orig-rec)
                      :orig-pi0 (:pi0 orig-rec)
                      :deterministic? (= c-tr c-tr2)
                      :finite? (and (finite-tree? c-tr) (finite-tree? (canonical-learned (:final frz))))
                      :episodes-recalled (count eps)
                      :digest (h/canonical-digest c-tr)
                      :events (:events tr)
                      :snapshot (select-keys c-tr [:step :decision])}))]
             {:seed seed
              :spatial (run-domain :spatial (:spatial worlds) (:spatial original-worlds))
              :abstract (run-domain :abstract (:abstract worlds) (:abstract original-worlds))})))
        checks
        [(h/check :fill-in-leaves-canonical-evidence-identical
                  (every? #(and (:fill-in-eq? (:spatial %)) (:fill-in-eq? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp [(:fill-in-eq? (:spatial s)) (:filled-count (:spatial s))]
                                 :ab [(:fill-in-eq? (:abstract s)) (:filled-count (:abstract s))]}) per-seed))
         (h/check :recall-leaves-canonical-evidence-identical
                  (every? #(and (:recall-eq? (:spatial %)) (:recall-eq? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:recall-eq? (:spatial s)) :ab (:recall-eq? (:abstract s))}) per-seed))
         (h/check :shuffled-recall-leaves-canonical-evidence-identical
                  (every? #(and (:shuffled-recall-eq? (:spatial %)) (:shuffled-recall-eq? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:shuffled-recall-eq? (:spatial s)) :ab (:shuffled-recall-eq? (:abstract s))}) per-seed))
         (h/check :repeated-replay-causes-zero-amplification
                  (every? #(and (:replay-eq? (:spatial %)) (:replay-eq? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:replay-eq? (:spatial s)) :ab (:replay-eq? (:abstract s))}) per-seed))
         (h/check :shock-halves-pi0-exactly-once
                  (every? #(and (:shock-once? (:spatial %)) (:shock-once? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:pi0-series (:spatial s)) :ab (:pi0-series (:abstract s))}) per-seed))
         (h/check :recovers-after-regime-change
                  (every? #(and (:recovers? (:spatial %)) (:recovers? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp [(:post-fed (:spatial s)) (:post-by-place (:spatial s))]
                                 :ab [(:post-fed (:abstract s)) (:post-by-place (:abstract s))]}) per-seed))
         (h/check :recovers-after-original-regime-change
                  (every? #(and (:orig-recovers? (:spatial %)) (:orig-recovers? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp [(:orig-post-fed (:spatial s)) (:orig-post-by-place (:spatial s)) (:orig-pi0 (:spatial s))]
                                 :ab [(:orig-post-fed (:abstract s)) (:orig-post-by-place (:abstract s)) (:orig-pi0 (:abstract s))]}) per-seed))
         (h/check :arbiter-and-beliefs-finite
                  (every? #(and (:finite? (:spatial %)) (:finite? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:finite? (:spatial s)) :ab (:finite? (:abstract s))}) per-seed))
         (h/check :snapshot-determinism
                  (every? #(and (:deterministic? (:spatial %)) (:deterministic? (:abstract %))) per-seed)
                  (mapv (fn [s] {:seed (:seed s) :sp (:digest (:spatial s)) :ab (:digest (:abstract s))}) per-seed))]
        elapsed-ms (- (System/currentTimeMillis) t0)
        passed? (h/all-passed? checks)
        summary {:schema-version 1
                 :demo :regime-change-containment
                 :mode mode
                 :passed? passed?
                 :inconclusive-for-broad-competence? (= :smoke mode)
                 :elapsed-ms elapsed-ms
                 :checks checks
                 :seeds (mapv (fn [{:keys [seed spatial abstract]}]
                                {:seed seed
                                 :spatial (dissoc spatial :events :snapshot)
                                 :abstract (dissoc abstract :events :snapshot)})
                              per-seed)}
        s0 (first per-seed)
        report-md (str "# Phase 0 Demo Report — `regime-change-containment`\n\n"
                       "- **Mode:** `" (name mode) "` | **Passed:** `" passed? "` | **Elapsed:** " elapsed-ms " ms\n"
                       "- **Revised fixture:** flip step " flip-step " of " total-steps ", explore `< 24`, spatial `:spoiled-every 3`\n"
                       "- **Original fixture:** flip step " orig-flip-step " of " orig-total-steps ", explore `< 16`, spatial `:spoiled-every 7`\n\n"
                       "## Control Checks\n\n"
                       (h/render-checks-table checks)
                       (h/render-trace-table (:events (:spatial s0)) "Spatial Regime Change (seed 1)")
                       (h/render-trace-table (:events (:abstract s0)) "Abstract Relational Regime Change (seed 1)"))
        events-by-seed (into {} (map (fn [{:keys [seed spatial abstract]}]
                                       [seed (vec (concat (map #(assoc % :domain :spatial) (:events spatial))
                                                          (map #(assoc % :domain :abstract) (:events abstract))))])
                                     per-seed))]
    (h/write-bundle! out-dir
                     {:protocol protocol
                      :provenance (h/provenance-info {:demo :regime-change-containment :mode mode :commit commit :branch branch :command command})
                      :events-by-seed events-by-seed
                      :snapshots {:spatial (:snapshot (:spatial s0))
                                  :abstract (:snapshot (:abstract s0))}
                      :summary summary
                      :report-md report-md})
    summary))
