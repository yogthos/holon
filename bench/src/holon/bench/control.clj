(ns holon.bench.control
  "Control-channel benchmark for Stage 2 active inference: 6-step sticky trap,
  wide multi-room chain with basin diameter beyond EFE horizon, and delayed-cue
  navigation. Compares new inference control (diffused goal V, control
  precision, soft inferred q0, unified log-linear policy posterior) with
  legacy EFE, current hierarchy-style EFE and placebos (shuffled goal G,
  clamped Pi, deterministic random exploration) using paired-seed bootstrap.
  Runner: jolt -A:bench -m holon.bench.control [out-dir]."
  (:require [clojure.java.io :as io]
            [holon.agent.decision :as decision]
            [holon.agent.efe :as efe]
            [holon.agent.inference-control :as ctrl]
            [holon.bench.spatial-eval :as ev]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(def arms
  [:new-inference :legacy-efe :current-hierarchy
   :shuffled-G :clamped-Pi :random-exploration])
(def seeds (vec (range 1 11)))
(def default-out-dir "bench/results/control")
(def prefs [0.0 4.0])

(defn- scenario-configs []
  {:sticky-trap
   {:states 7 :target 6 :sticky 2 :sticky-p 0.7
    :horizon 2 :diffusion-steps 6 :max-steps 40}
   :wide-navigation
   {:states 10 :target 9 :horizon 2 :diffusion-steps 9 :max-steps 40}
   :delayed-cue
   {:states 5 :targets [3 4] :horizon 2 :diffusion-steps 4 :max-steps 30}})

(defn- trial-target [cfg seed]
  (if-let [ts (:targets cfg)]
    (nth ts (mod (long seed) (count ts)))
    (:target cfg)))

(defn- transition-cell [cfg {:keys [target a s sp]}]
  (cond
    (= a 0) (if (= s sp) 1000.0 0.0)
    (>= s target) (if (= s sp) 1000.0 0.0)
    (and (some? (:sticky cfg)) (= s (:sticky cfg)))
    (cond
      (= sp s) (* 1000.0 (double (:sticky-p cfg)))
      (= sp (inc s)) (* 1000.0 (- 1.0 (double (:sticky-p cfg))))
      :else 0.0)
    (= sp (inc s)) 1000.0
    :else 0.0))

(defn- outcome-cell [target a s o]
  (cond
    (and (= s target) (= o 1)) 1000.0
    (and (not= s target) (= o 0)) 1000.0
    :else 0.0))

(defn- chain-model [cfg target]
  (let [S (long (:states cfg))
        m0 (belief/make-action-model
            {:actions 2 :states S :outcomes 2 :prior 1.0 :forget 1.0})]
    (assoc m0
           :transition-counts
           (vec (for [a (range 2) s (range S) sp (range S)]
                  (transition-cell cfg {:target target :a a :s s :sp sp})))
           :outcome-counts
           (vec (for [a (range 2) s (range S) o (range 2)]
                  (outcome-cell target a s o)))
           :observations (* 1000 2 S))))

(defn- progress-rows [cfg target]
  (into {}
        (for [s (range (long (:states cfg)))]
          [s (cond
               (>= s target) {s 1.0}
               (and (some? (:sticky cfg)) (= s (:sticky cfg)))
               {s (double (:sticky-p cfg))
                (inc s) (- 1.0 (double (:sticky-p cfg)))}
               :else {(inc s) 1.0})])))

(defn- goal-potential [cfg target arm]
  (let [v0 (if (= arm :shuffled-G) {0 1.0} {target 1.0})]
    (ctrl/diffuse-subgoal v0 (progress-rows cfg target)
                          {:steps (:diffusion-steps cfg) :decay 0.85})))

(defn- control-pi [arm]
  (let [pi (if (= arm :clamped-Pi) 0.0 1.0)]
    (:precision
     (ctrl/control-precision
      {:pi pi :u-plan 0.0
       :drive-features {:needs {} :total-drive 0.0}
       :uncertainty 0.0 :floor-proximity 0.0 :recovery-velocity 0.0}))))

(defn- soft-belief [S state]
  (let [ws (mapv (fn [s]
                   (let [d (Math/abs (- (long s) (long state)))]
                     (cond (zero? d) 0.8 (= 1 d) 0.1 :else 0.0)))
                 (range (long S)))
        total (reduce + 0.0 ws)]
    (mapv #(/ (double %) total) ws)))

(defn- goal-efe-opts [cfg target arm]
  (let [V (goal-potential cfg target arm)
        pi (control-pi arm)]
    (ctrl/efe-goal-opts V pi {})))

(defn- efe-opts [cfg target arm state]
  (let [base {:preferences prefs :horizon (:horizon cfg)
              :gamma 0.9 :costs [0.0 0.0]}]
    (case arm
      (:legacy-efe :current-hierarchy)
      (assoc base :state (long state) :open-loop? true)
      (merge base
             {:state-belief (soft-belief (:states cfg) state)
              :open-loop? (not= arm :new-inference)
              :transition-novelty-weight (if (= arm :new-inference) 1.0 0.0)
              :anti-dwell-weight 1.0 :anti-dwell-scale 0.2
              :anti-dwell-drive 0.0}
             (goal-efe-opts cfg target arm)))))

(defn- policy-action [model {:keys [cfg target arm state]}]
  (let [res (decision/decide
             {:action-model model
              :efe-opts (efe-opts cfg target arm state)
              :combine {:log-habitual-weight 0.0
                        :log-efe-precision 2.0
                        :log-efe-temperature 1.0
                        :log-arbiter-precision 0.0
                        :log-skill-weight 0.0
                        :log-prob-floor 1.0e-12
                        :selection-mode :argmax}})]
    (long (:action res))))

(defn- rand-action [seed step]
  (let [v (mod (+ (* 7919 (long seed)) (* 104729 (long step)) 12345)
               1000003)]
    (if (< (double v) 500001.5) 0 1)))

(defn- sticky-draw [seed step]
  (let [v (mod (+ (* 15485863 (long seed)) (* 32452843 (long step)) 97)
               1000003)]
    (/ (double v) 1000003.0)))

(defn- next-state [{:keys [cfg target state action seed step]}]
  (if (or (zero? (long action)) (>= state target))
    state
    (if (and (some? (:sticky cfg)) (= state (:sticky cfg))
             (< (sticky-draw seed step) (double (:sticky-p cfg))))
      state
      (min target (inc state)))))

(defn- simulate-trial [model {:keys [cfg target arm seed]}]
  (let [max-steps (long (:max-steps cfg))]
    (loop [state 0 step 0]
      (cond
        (= state target)
        {:seed seed :target target :reached? true :steps step
         :score (max 0.0 (/ (double (- max-steps step)) (double max-steps)))}
        (>= step max-steps)
        {:seed seed :target target :reached? false :steps step :score 0.0}
        :else
        (let [action (if (= arm :random-exploration)
                       (rand-action seed step)
                       (policy-action model {:cfg cfg :target target
                                             :arm arm :state state}))
              nxt (next-state {:cfg cfg :target target :state state
                               :action action :seed seed :step step})]
          (recur nxt (inc step)))))))

(defn- arm-trial [cfg arm seed]
  (let [target (trial-target cfg seed)
        model (chain-model cfg target)]
    (simulate-trial model {:cfg cfg :target target :arm arm :seed seed})))

(defn- mean-of [xs]
  (/ (reduce + 0.0 (map double xs)) (double (max 1 (count xs)))))

(defn- arm-summary [results]
  {:mean-score (mean-of (map :score results))
   :success-rate (mean-of (map #(if (:reached? %) 1.0 0.0) results))
   :mean-steps (mean-of (map :steps results))
   :per-seed (mapv #(select-keys % [:seed :target :reached? :steps :score])
                   results)})

(defn- contrast [per-arm a b]
  (ev/paired-ci (mapv :score (get-in per-arm [a :per-seed]))
                (mapv :score (get-in per-arm [b :per-seed]))))

(defn- scenario-result [cfg]
  (let [per-arm (into {}
                      (for [arm arms]
                        [arm (arm-summary
                              (mapv #(arm-trial cfg arm %) seeds))]))
        contrasts (into {}
                        (for [arm (remove #{:new-inference} arms)]
                          [arm (assoc (contrast per-arm :new-inference arm)
                                      :arm-a :new-inference :arm-b arm)]))]
    {:config cfg :arms per-arm :contrasts contrasts}))

(defn run-all
  "Run all control scenarios over all arms/seeds; returns summary map."
  []
  {:schema-version 1 :benchmark :control-channel :seeds seeds
   :scenarios (into {}
                    (for [[kind cfg] (scenario-configs)]
                      [kind (scenario-result cfg)]))})

(defn run-and-write!
  "Write canonical summary.edn under out-dir and return it."
  ([out-dir] (run-and-write! out-dir (run-all)))
  ([out-dir summary]
   (io/make-parents (str out-dir "/summary.edn"))
   (spit (str out-dir "/summary.edn")
         (str (canon/canonical-edn summary) "\n"))
   summary))

(defn -main [& args]
  (let [out-dir (or (first args) default-out-dir)
        summary (run-and-write! out-dir)]
    (println "Control benchmark written" (str out-dir "/summary.edn"))
    (doseq [[kind {:keys [arms contrasts]}] (:scenarios summary)]
      (println (name kind)
               (into {} (for [[arm m] arms]
                          [arm {:score (double (:mean-score m))
                                :success (double (:success-rate m))
                                :steps (double (:mean-steps m))}])))
      (println "contrasts" (into {} (for [[arm c] contrasts]
                                     [arm [(:mean c) (:lo c) (:hi c)]]))))
    (flush)))
