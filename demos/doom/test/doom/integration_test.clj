(ns doom.integration-test
  "Sidecar-dependent checks (seeded pairing, async realtime smoke, end-to-end
  latency budget). Only run by doom.test-runner when DOOM_PYTHON is set."
  (:require [clojure.test :refer [deftest is testing]]
            [doom.actions]
            [doom.baselines :as baselines]
            [doom.env :as denv]
            [doom.exploration-run :as exploration]
            [doom.futures :as futures]
            [doom.histories :as histories]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [holon.agent.env :as env]))


(deftest replay-matches-a-fresh-player-and-changes-only-the-chosen-decision
  (let [scenario (exploration/scenario-for :health_gathering :place)
        spawn 7937
        [saved row] (exploration/with-trial scenario :control spawn
                      (fn [a]
                        (let [saved (exploration/snapshot a)]
                          [saved (second (exploration/episode
                                          (exploration/frozen a saved) scenario :control))])))
        base (denv/sidecar-env scenario)
        ctx {:scenario scenario :base base :resets (atom 0) :saved saved}]
    (try
      (let [a (histories/play ctx spawn nil)
            move (mod (inc (get-in a [:trace 12 :action])) 6)
            b (histories/play ctx spawn {:at 12 :move move})]
        (is (= (dissoc row :ms) (:row a)))
        (is (nil? (histories/verify a b 12)))
        (is (= move (get-in b [:trace 12 :action])))
        (is (= a (histories/play ctx spawn nil)))
        (let [play #(histories/play ctx spawn {:at 12 :move move :continuation %})
              c (play 12345)
              d (play 67890)]
          (is (= c (play 12345)))
          (is (= (take 13 (:trace b)) (take 13 (:trace c)) (take 13 (:trace d))))
          (is (not= (map :action (:trace c)) (map :action (:trace d)))))
        (let [table {:left 5 :center 0 :right 2}
              normal (histories/play ctx spawn {:choose (futures/use-skill table false)})
              mirror (histories/play ctx spawn {:choose (futures/use-skill table true)})]
          (doseq [[g expected] [[normal table] [mirror {:left 2 :center 0 :right 5}]]]
            (is (some #(get-in % [:view :targets :health-sector]) (:trace g)))
            (is (every? (fn [moment]
                          (let [side (get-in moment [:view :targets :health-sector])]
                            (or (nil? side) (= (expected side) (:action moment)))))
                        (:trace g))))
          (is (= 4 ((futures/use-skill table false) 0 {:targets {}} 4)))))
      (finally (denv/close-env! base)))))

(deftest sidecar-seeding-paired-across-envs
  (let [scenario (sc/load-scenario :basic)
        cfg (assoc scenario :seed 2)
        e1 (denv/sidecar-env cfg)
        e2 (denv/sidecar-env cfg)]
    (try
      (let [o1a (env/reset-env e1)
            o2a (env/reset-env e2)
            o1b (env/reset-env e1)
            o2b (env/reset-env e2)]
        (testing "episode 0 starts identically for two fresh sidecars"
          (is (= (set (keys (:items o1a))) (set (keys (:items o2a)))))
          (is (= (:scalars o1a) (:scalars o2a)))
          (is (= (:targets o1a) (:targets o2a))))
        (testing "episode 1 starts identically across sidecars too"
          (is (= (set (keys (:items o1b))) (set (keys (:items o2b)))))
          (is (= (:targets o1b) (:targets o2b)))))
      (finally (denv/close-env! e1) (denv/close-env! e2)))))

(deftest sidecar-wandering-step-carries-zero-env-reward-and-negative-raw
  (let [scenario (sc/load-scenario :basic)
        e (denv/sidecar-env (assoc scenario :seed 1))]
    (try
      (env/reset-env e)
      (let [still-off [1 0] ; turn still, fire off
            res (env/step-env e still-off)]
        (is (= 0.0 (double (:reward res)))
            "shaped-only wandering step carries zero internal learning reward")
        (is (< (double (get-in res [:info :raw-reward])) 0.0)
            "raw living cost remains present in :info/:raw-reward")
        (is (= 0.0 (double (get-in res [:info :shaping] 0.0))))
        (is (= (double (:reward res))
               (denv/reward-for scenario
                                (double (get-in res [:info :raw-reward]))
                                (get-in res [:info :events] #{})))))
      (finally (denv/close-env! e)))))

(deftest sidecar-kill-step-carries-event-shaping-only
  (let [scenario (sc/load-scenario :basic)
        groups (doom.actions/make-groups (:action-groups scenario))
        e (denv/sidecar-env (assoc scenario :seed 1))]
    (try
      (let [pol (baselines/scripted-policy scenario groups)
            kill-step
            (loop [obs (env/reset-env e) i 0]
              (when (< i 30)
                (let [res (env/step-env e (pol obs))
                      events (get-in res [:info :events] #{})]
                  (if (contains? events :kill)
                    res
                    (recur (:observation res) (inc i))))))]
        (is (some? kill-step) "scripted basic should reach a kill")
        (when kill-step
          (let [events (get-in kill-step [:info :events] #{})
                raw (double (get-in kill-step [:info :raw-reward]))]
            (is (= 6.0 (double (:reward kill-step)))
                "kill step learning reward is event shaping only")
            (is (= (denv/reward-for scenario raw events)
                   (double (:reward kill-step))))
            (is (> raw 0.0)))))
      (finally (denv/close-env! e)))))

(deftest sidecar-teacher-feedback-on-kill-transition
  (let [scenario (assoc (sc/load-scenario :basic) :seed 1 :teacher? true)
        groups (doom.actions/make-groups (:action-groups scenario))
        e (denv/sidecar-env scenario)]
    (try
      (let [pol (baselines/scripted-policy scenario groups)]
        (loop [obs (env/reset-env e) i 0 feedback 0.0 done? false]
          (if (or (>= i 30) done?)
            (do (is done?)
                (is (= 1.0 feedback)
                    "kill transition carries teacher feedback"))
            (let [res (env/step-env e (pol obs))]
              (recur (:observation res) (inc i)
                     (double (:feedback res 0.0))
                     (boolean (:done? res)))))))
      (finally (denv/close-env! e)))))

(deftest sidecar-scripted-basic-learns-turn-and-shoot
  (let [scenario (sc/load-scenario :basic)
        r (run/run-baseline scenario :scripted {:seed 1 :episodes 1 :max-steps 75})]
    (is (= 1 (count (:episodes r))))
    (is (:reached? (first (:episodes r))))
    (is (>= (double (:reward (first (:episodes r)))) 0.0))))

(deftest async-realtime-smoke-no-skipped-tics
  (let [scenario (sc/load-scenario :basic)
        res (denv/async-smoke! scenario {:steps 20 :seed 1})]
    (is (= 20 (:actions_sent res)))
    (is (= 0 (:skipped_tics res)))
    (is (= 20 (count (:play_log res))) (str res))
    (is (every? #(>= (long (:delta %)) 4) (:play_log res))
        "no measured decision advances fewer than frame_skip tics")
    (is (<= (long (:overrun_tics res)) 3)
        "at most scheduling-jitter tics over frame_skip")
    (is (> (double (:tics_per_sec res)) 20.0))
    (is (true? (:last_state res)))))

(deftest end-to-end-latency-budget
  (let [scenario (sc/load-scenario :defend_the_center)
        r (run/measure-latency scenario {:steps 1000 :seed 1 :frame-skip 4})]
    (is (= 627 (:feature-width r)))
    (println (format "end-to-end latency median %.3f ms p99 %.3f ms"
                     (double (get-in r [:e2e :median]))
                     (double (get-in r [:e2e :p99]))))
    ;; wall-clock budgets are load-sensitive; keep the measurement visible and
    ;; gate hard assertions under HOLON_PERF_ASSERT=1.
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (<= (double (get-in r [:e2e :median])) 2.0)
          (str "end-to-end median " (get-in r [:e2e :median]) " ms"))
      (is (<= (double (get-in r [:e2e :p99])) 5.0)
          (str "end-to-end p99 " (get-in r [:e2e :p99]) " ms")))))


(deftest phase8-conv-latency-budget-at-full-width
  (let [scenario (sc/load-scenario :basic_pixels_conv)
        r (run/measure-latency scenario {:steps 1000 :seed 1 :frame-skip 4})]
    (is (= 627 (:feature-width r)))
    (is (pos? (long (:decisions r))))
    (is (number? (get-in r [:sidecar :median]))
        "sidecar JSON+decode reported separately")
    ;; Phase 8 pre-registered gate 3 (median <= 2 ms, p99 <= 5 ms) fails on the
    ;; committed E2 conv implementation (~4 ms median; conv classify ~2 ms);
    ;; E2 was not adopted and D4 stays on tiles. This test records the
    ;; observed gate-3 failure rather than hiding it (see
    ;; docs/PHASE8-RESULTS.md and results/phase8-pixel-encoder/latency.txt).
    (is (or (> (double (get-in r [:e2e :median])) 2.0)
            (> (double (get-in r [:e2e :p99])) 5.0))
        (str "documented Phase 8 gate-3 failure expected: median "
             (get-in r [:e2e :median]) " ms p99 " (get-in r [:e2e :p99]) " ms"))))


(deftest sidecar-pixels-grid-payload
  (let [scenario (assoc (sc/load-scenario :basic_pixels_conv) :seed 1)
        e (denv/sidecar-env scenario)]
    (try
      (let [o0 (env/reset-env e)
            res (env/step-env e [1 0])
            o1 (:observation res)]
        (is (= 1200 (count (:grid o0))))
        (is (= 1200 (count (:grid o1))))
        (is (= 48 (count (:tiles o0))))
        (is (= 48 (count (:tiles o1))))
        (is (every? #(<= 0 (long %) 255) (:grid o1)))
        (is (some? (:targets o1))))
      (finally (denv/close-env! e)))))
