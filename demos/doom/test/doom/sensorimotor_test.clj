(ns doom.sensorimotor-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.rfn-eval :as rfn]
            [doom.scenarios :as sc]
            [doom.sensorimotor :as sm]
            [holon.sensorimotor :as sens]
            [holon.sensorimotor.runtime :as rt]))

(defn- toy-obs [{:keys [health ammo threat aim phase events]}]
  {:items (cond-> {}
            (pos? (long threat))
            (assoc :enemy-center-near
                   {:code (long-array [0 2 4 6]) :category :enemy
                    :sector :center :distance :near :salience 1.0})
            (= phase :retreat)
            (assoc :health-center-far
                   {:code (long-array [8 10 88 90]) :category :health
                    :sector :center :distance :far :salience 0.6}))
   :scalars {:health health :ammo ammo :ammo-frac (/ ammo 50.0)
             :threat threat :enemy-prox (if (pos? (long threat)) 0.8 0.0)
             :aim-error aim :hits 0.0 :kills 0.0 :damage 0.0}
   :need-values {:health health :ammo (/ ammo 50.0)
                 :threat threat :aim aim}
   :phase phase
   :targets {:enemy-bearing (when (pos? (long threat)) 0.1)
             :enemy-sector (when (pos? (long threat)) :center)
             :enemy-distance (when (pos? (long threat)) :near)
             :enemy-count threat}
   :events events :tics 0 :raw-vars {:health health :ammo2 ammo}
   :done-reason nil})

(defn- toy-session [scenario]
  (let [step (atom 0)
        obs-at (fn [i]
                 (toy-obs {:health (max 60.0 (- 100.0 (* 3.0 i)))
                           :ammo (max 0.0 (- 50.0 (* 2.0 i)))
                           :threat (if (>= i 3) 0 1)
                           :aim (if (>= i 3) 0.0 0.12)
                           :phase (if (>= i 3) :explore :combat)
                           :events (if (= i 1) #{:hit} #{})}))]
    {:scenario scenario :seed 1
     :reset! (fn [] (reset! step 0) (obs-at 0))
     :step! (fn [action-vector]
              (let [i (swap! step inc)
                    obs (obs-at i)]
                {:observation obs
                 :reward (if (= i 1) 1.0 0.0)
                 :raw-reward (if (= i 1) 1.0 -1.0)
                 :done? false :feedback 0.0 :events (:events obs)
                 :info {:raw-reward (if (= i 1) 1.0 -1.0)}}))
     :close! (fn [] nil)}))

(deftest doom-frame-descriptor-and-action-space-adapter
  (let [scenario (sc/load-scenario :basic)
        obs (toy-obs {:health 40.0 :ammo 25.0 :threat 1 :aim 0.25
                      :phase :combat :events #{:hit}})
        frame (sm/frame-for obs)
        as (sm/action-space scenario)
        desc (sm/descriptor (:needs scenario))
        groups (sm/action-groups scenario)]
    (is (= 16 (count frame)))
    (is (every? #(and (<= 0.0 (double %)) (<= (double %) 1.0)) frame))
    (is (= 0.4 (double (nth frame 3))) "health normalized into extra column")
    (is (= 0.3333333333333333 (/ 25.0 50.0 1.5) (double (nth frame 7))))
    (is (pos? (double (nth frame 1))) "center-near entity salience in grid")
    (is (= [3 2] (mapv :actions groups)))
    (is (= 6 (long (sens/joint-action-count as))))
    (is (contains? (:blocks desc) :drive-threat-normalized))
    (is (= 2 (count (:needs (sm/outcome-schema (:needs scenario))))))
    (testing "frame changes reflect observation changes"
      (is (not= frame (sm/frame-for (assoc obs :scalars
                                            (assoc-in (:scalars obs) [:health] 100.0))))))))

(deftest runtime-closed-loop-wiring-over-toy-doom-session
  (let [scenario (assoc (sc/load-scenario :basic) :max-steps 4)
        session (toy-session scenario)
        r0 (sm/make-runtime scenario session {:seed 1})
        r1 (rt/step r0)
        r2 (rt/step r1)
        snap (rt/snapshot r2)
        r3 (rt/step (rt/restore snap))
        reset1 (rt/step (rt/reset r3))
        st (dissoc r3 :holon.sensorimotor.runtime/config
                   :holon.sensorimotor.runtime/collaborators)]
    (is (= 0 (:step r0)))
    (is (sens/validate-state (dissoc r0 :holon.sensorimotor.runtime/config
                                     :holon.sensorimotor.runtime/collaborators)))
    (is (= 1 (:step r1)))
    (is (= 2 (count (get-in r1 [:decision :action-vector]))))
    (is (= 6 (count (get-in r1 [:decision :selection :scores]))))
    (is (= :factored (get-in r1 [:grounding :outcome-schema :mode])))
    (is (map? (get-in r2 [:grounding :last-grounded :outcome])))
    (is (= 2 (count (:needs (:outcome-schema (:grounding r1))))))
    (is (= 6 (long (get-in r1 [:regions :action-model :actions]))))
    (is (= 4 (long (get-in r1 [:regions :action-model :states]))))
    (is (map? (get-in r1 [:regions :action-model :modality-counts])))
    (is (= 1.0 (double (get-in r1 [:env :episode-raw-reward]))))
    (is (some? (get-in r1 [:observation :drive-features])))
    (is (some? (:agenda r1)))
    (is (nil? (:curiosity r1)))
    (is (nil? (:skill r1)))
    (is (nil? (:credit r1)))
    (is (nil? (:arbiter r1)))
    (is (= #{:efe :habitual}
           (set (keys (get-in r1 [:decision :selection :proposal-scores])))))
    (is (sens/validate-state st))
    (testing "restore continues deterministically from the restored snapshot"
      (is (= 3 (:step r3)))
      (is (= 0 (:step (rt/reset r3))))
      (is (= 1 (:step reset1)))
      (is (= 1 (:step (:env reset1))))
      (is (= 1.0 (double (get-in reset1 [:env :episode-raw-reward])))))))


(deftest model-profile-sizing-and-defaults
  (let [scenario (sc/load-scenario :basic)
        needs (:needs scenario)
        profile {:grid [1 1] :buckets 4 :active-bits 2 :columns 32
                 :cells-per-column 2 :sp-activation-level 0.4
                 :efe-opts {:horizon 3 :beam-width 6
                            :planning-temperature 0.8}
                 :habitual-opts {:alpha 0.1 :epsilon 0.1}
                 :habitual-trace-cut :keep
                 :habitual-trace-cut-decay 0.25}
        default-space (sm/space)
        small-space (sm/space profile)
        large-space (sm/space {:grid [4 4]})
        session (toy-session scenario)
        default-ro (sm/runtime-opts scenario session {:seed 1})
        ro (sm/runtime-opts scenario session {:seed 1 :model profile})]
    (is (= 16 (get-in (sm/descriptor needs) [:blocks :htm :width])))
    (is (= 64 (get-in (sm/descriptor needs profile) [:blocks :htm :width])))
    (is (< (:n small-space) (:n default-space)))
    (is (< (:n default-space) (:n large-space)))
    (is (= 16 (get-in default-ro [:initial :htm :params :column-count])))
    (is (= 16 (get-in default-ro [:initial :spatial-pooler :n-columns])))
    (is (= 0.25 (get-in default-ro [:initial :spatial-pooler :params
                                    :activation-level])))
    (is (= 0.2 (get-in default-ro [:initial :habitual :alpha])))
    (is (nil? (get-in default-ro [:initial :habitual :epsilon])))
    (is (= 2 (get-in default-ro [:config :efe-opts :horizon])))
    (is (= 32 (get-in ro [:initial :htm :params :column-count])))
    (is (= 2 (get-in ro [:initial :htm :params :cells-per-column])))
    (is (= 32 (get-in ro [:initial :spatial-pooler :n-columns])))
    (is (= (:n small-space) (get-in ro [:initial :spatial-pooler :n-inputs])))
    (is (= 0.4 (get-in ro [:initial :spatial-pooler :params
                           :activation-level])))
    (is (= 64 (get-in ro [:descriptor :blocks :htm :width])))
    (is (= (:n (:descriptor ro))
           (get-in ro [:initial :habitual :n-inputs])))
    (is (nil? (get-in ro [:initial :arbiter])))
    (is (= 0.1 (get-in ro [:initial :habitual :alpha])))
    (is (nil? (get-in ro [:initial :habitual :epsilon])))
    (is (= 3 (get-in ro [:config :efe-opts :horizon])))
    (is (= 6 (get-in ro [:config :efe-opts :beam-width])))
    (is (== 0.8 (get-in ro [:config :efe-opts :planning-temperature])))
    (is (= :keep (get-in ro [:config :habitual-trace-cut])))
    (is (== 0.25 (double (get-in ro [:config :habitual-trace-cut-decay]))))
    (is (nil? (get-in default-ro [:config :habitual-trace-cut])))))

(deftest an-episode-reports-how-many-columns-it-used
  (let [scenario (sc/load-scenario :basic)
        r0 (sm/make-runtime scenario (toy-session scenario) {:seed 1})
        steps (vec (take 5 (rest (iterate rt/step r0))))
        used (into #{} (mapcat #(get-in % [:stage-info :spatial-pooler :active-columns])) steps)
        report (rfn/episode-diagnostics (reduce rfn/accumulate-step (rfn/empty-step-acc) steps)
                                        (peek steps))]
    (is (< 4 (count used) 16) "more than in a single step, and not all")
    (is (= (count used) (:sp-used-columns report)))))

(deftest rfn-summary-and-frozen-comparison
  (let [rows [{:scenario :basic :seed 1 :episode 0 :reward 10.0 :steps 5
               :reached? true :block 0 :diagnostics {:steps 5 :mean-total-drive 1.0}}
              {:scenario :basic :seed 2 :episode 0 :reward 2.0 :steps 7
               :reached? false :block 0 :diagnostics {:steps 7 :mean-total-drive 0.5}}]
        summary (rfn/summarize-rows rows)
        frozen {:controls {:default {:basic
                                     {:agent {:n 120 :mean-reward 1.0
                                              :mean-steps 6.0 :reached 1
                                              :per-seed {1 {:mean-reward 0.0}
                                                         2 {:mean-reward 2.0}}}}}}}
        cmp (rfn/compare-frozen summary :basic frozen)]
    (is (= 2 (:n summary)))
    (is (= 6.0 (double (:mean-reward summary))))
    (is (= 1 (long (:reached summary))))
    (is (= {1 10.0 2 2.0} (into {} (for [[k v] (:per-seed summary)]
                                      [k (double (:mean-reward v))]))))
    (is (= 5.0 (double (get-in cmp [:agent :diff]))))
    (is (= 120 (get-in cmp [:agent :frozen-n])))))

(deftest utility-preferences-assign-event-and-in-range-need-values
  (let [scenario (sc/load-scenario :basic)
        schema (sm/outcome-schema (:needs scenario))
        f (sm/utility-preferences-fn
           {:event-utilities {:kill 5.0 :hit 1.0 :damage-taken -0.5
                              :death -5.0 :enemy-sighted 0.1}
            :need-shaping 0.25 :beta 1.0})
        prefs (f {:outcome-schema schema
                  :need-values {:threat 0.0 :aim 0.0}
                  :config {:needs (:needs scenario)}})
        p (fn [mid i] (nth (get prefs mid) i))]
    (is (map? prefs))
    (is (= (set (map :id (:modalities schema))) (set (keys prefs))))
    (doseq [v (vals prefs)]
      (is (< (Math/abs (- 1.0 (reduce + (map #(Math/exp (double %)) v))))
             1.0e-6)))
    (is (> (p :event/kill 1) (p :event/hit 1)
           (p :event/damage-taken 1) (p :event/death 1)))
    (is (> (p :event/hit 1) (p :event/enemy-sighted 1)))
    (is (> (p :need/threat 0) (p :need/threat 2))
        "decreasing threat is preferred over increasing threat")
    (is (> (p :need/aim 0) (p :need/aim 2))
        "decreasing aim error is preferred over increasing aim error"))
  (let [scenario (sc/load-scenario :health_gathering)
        schema (sm/outcome-schema (:needs scenario))
        f (sm/utility-preferences-fn
           {:event-utilities {:health-pickup 1.0 :damage-taken -0.5
                              :death -5.0}
            :need-shaping 0.25 :beta 1.0})
        prefs (f {:outcome-schema schema
                  :need-values {:health 100.0}
                  :config {:needs (:needs scenario)}})
        p (fn [mid i] (nth (get prefs mid) i))]
    (is (> (p :need/health 2) (p :need/health 0))
        "in-range health gain is preferred over loss")
    (is (> (p :event/health-pickup 1) (p :event/death 1)))))

(deftest model-profile-tunes-arbiter-and-utility-preferences
  (let [scenario (sc/load-scenario :basic)
        session (toy-session scenario)
        profile {:arbiter-opts {:prior-var 0.005 :sigma2 0.05 :tau 0.25}
                 :combine {:proposal-temperature {:habitual 0.25
                                                  :arbiter 0.5}}
                 :preferences {:event-utilities {:kill 5.0 :death -5.0}
                               :need-shaping 0.25 :beta 1.0}}
        default-ro (sm/runtime-opts scenario session {:seed 1})
        ro (sm/runtime-opts scenario session {:seed 1 :model profile})
        prefs ((get-in ro [:config :preferences-fn])
               {:outcome-schema (sm/outcome-schema (:needs scenario))
                :need-values {:threat 0.0 :aim 0.0}
                :config {:needs (:needs scenario)}})]
    (is (nil? (get-in default-ro [:initial :arbiter])))
    (is (nil? (get-in ro [:initial :arbiter])))
    (is (== 0.25 (double (get-in ro [:config :combine
                                     :proposal-temperature :habitual]))))
    (is (nil? (get-in default-ro [:config :preferences-fn])))
    (is (fn? (get-in ro [:config :preferences-fn])))
    (is (map? prefs))
    (is (contains? prefs :event/kill))
    (is (= (set (map :id (:modalities (sm/outcome-schema (:needs scenario)))))
           (set (keys prefs))))))


(deftest doom-grounding-uses-spatiotemporal-context-not-phase-ids
  (let [scenario (sc/load-scenario :basic)
        env (sm/env-spec scenario (toy-session scenario))
        initial (:initial env)
        observation ((:observe env) initial)
        transition ((:step env) initial {:action [0 0] :action-vector [0 0]})
        grounding (:grounding (sm/runtime-config scenario (sm/action-space scenario)
                                                (:needs scenario)))]
    (is (not (contains? grounding :state-fn)))
    (is (not (contains? grounding :next-state-fn)))
    (is (not (contains? observation :state-id)))
    (is (not (contains? observation :decision-state)))
    (is (not (contains? (:transition transition) :state-id)))
    (is (not (contains? (:transition transition) :next-state-id)))))
