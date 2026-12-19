(ns doom.cues
  "Frozen, paired tests of health-pack cues. See CUES.md."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [doom.agent :as agent]
            [doom.classify :as classify]
            [doom.exploration-run :as run]
            [doom.retention :as retention]
            [holon.agent.env :as env]
            [holon.agent.loop :as live]
            [holon.agent.policy :as policy]))

(defn reflect [sector]
  (case sector :left :right :right :left sector))

(defn view [mode obs]
  (case mode
    :hidden
    (-> obs
        (update :items #(into {} (remove (fn [[_ it]] (= :health (:category it))) %)))
        (update :targets assoc :health-bearing nil :health-sector nil))
    :mirror
    (let [items (into {}
                      (for [[id {:keys [category sector distance] :as item}] (:items obs)]
                        (if (= category :health)
                          (let [side (reflect sector)]
                            [(keyword (str "health-" (name side) "-" (name distance)))
                             (assoc item :sector side :code (classify/item-code category side distance))])
                          [id item])))]
      (-> obs
          (assoc :items items)
          (update-in [:targets :health-sector] reflect)
          (update-in [:targets :health-bearing] #(when (some? %) (- (double %))))))
    obs))

;; Transform the player's input only. The original instrumented environment
;; continues to measure true pickups and coverage in every condition.
(defrecord Filtered [base memory mode]
  env/Env
  (reset-env [_] (view mode (env/reset-env base)))
  (step-env [_ action] (update (env/step-env base action) :observation #(view mode %))))

(defn layout [a]
  (let [raw @(get-in a [:env :base :latest-raw])]
    (vec (sort (for [{:keys [name x y]} (:objects raw) :when (= name "Medikit")] [x y])))))

(defn train [scenario seed cp]
  (run/with-trial scenario :place seed
    (fn [initial]
      (loop [a initial i 0]
        (if (= i cp)
          (run/snapshot a)
          (let [[next _] (run/episode a scenario :place)]
            (recur (retention/adjust next :decay (inc i) nil) (inc i))))))))

(defn observer [p tape]
  (let [shadow {:policy p :feature-fn (agent/make-feature-fn (agent/make-space) true)}
        sums (atom {:visible 0 :offside 0 :toward 0.0 :reflected 0.0})]
    [sums
     (fn [_ {:keys [obs actions probs]}]
       (swap! tape conj actions)
       (let [phi (live/encode-phi shadow (view :mirror obs) nil)
             side (get-in obs [:targets :health-sector])]
         (when side
           (swap! sums update :visible inc)
           (when (and (= 1 (count (:items obs))) (#{:left :right} side))
             (let [idx (if (= side :left) 0 2)
                   normal (aget ^doubles (first probs) idx)
                   mirrored (aget ^doubles (first (policy/probabilities p phi)) idx)]
               (swap! sums #(-> % (update :offside inc)
                                 (update :toward + normal)
                                 (update :reflected + mirrored))))))))]))

(defn play [scenario seed saved mode]
  (run/with-trial scenario :control seed
    (fn [a]
      (let [e (:env a)
            initial (-> (run/frozen a saved)
                        (assoc :env (->Filtered e (:memory e) mode))
                        (update :obs #(view mode %)))]
        (loop [player initial i 0 rows []]
          (if (= i 20)
            (do (when-not (run/weights-equal? saved player)
                  (throw (ex-info "Frozen player changed" {:mode mode})))
                rows)
            (let [start (layout a)
                  tape (atom [])
                  [sums observe!] (when (= mode :normal) (observer (:policy player) tape))
                  [next row] (run/episode (assoc player :observe-decision! observe!) scenario :control)
                  sample (merge (select-keys row [:score :pickups :places :steps])
                                {:layout start :episode i}
                                (when sums (assoc @sums :actions @tape)))]
              (recur (assoc initial :obs (:obs next) :values (:need-values (:obs next))
                            :policy (:policy next) :critic (:critic next))
                     (inc i) (conj rows sample)))))))))

(defn rule [side n]
  [(case side :left 0 :right 2 :center 1 (if (< (mod n 12) 3) 0 1)) 1])

(defn scripted [scenario seed mode normal]
  (run/with-trial scenario :control seed
    (fn [a]
      (let [e (:env a)]
        (loop [obs (:obs a) i 0 n 0 score 0.0 rows []]
          (if (= i (count normal))
            rows
            (let [expected (:layout (nth normal i))
                  _ (when (and (zero? n) (not= expected (layout a)))
                      (throw (ex-info "Unpaired layout" {:mode mode :episode i})))
                  side (get-in obs [:targets :health-sector])
                  action (case mode
                           :replay (let [tape (:actions (nth normal (mod (inc i) (count normal))))]
                                     (nth tape (mod n (count tape))))
                           :rule (rule side n)
                           :reversed-rule (rule (reflect side) n))
                  result (env/step-env e action)
                  total (+ score (get-in result [:info :raw-reward]))
                  steps (inc n)]
              (if (or (:done? result) (= steps (:max-steps scenario)))
                (recur (env/reset-env e) (inc i) 0 0.0
                       (conj rows (merge {:episode i :score total :steps steps}
                                         (select-keys (get-in result [:info :exploration])
                                                      [:pickups :places]))))
                (recur (:observation result) i steps total rows)))))))))

(defn trial [seed cp]
  (let [scenario (run/scenario-for :health_gathering :place)
        saved (train scenario seed cp)
        old (run/probes scenario seed saved cp)
        base (+ 3000 seed)
        normal (play scenario base saved :normal)
        masked (fn [mode] (let [rows (play scenario base saved mode)]
                            (when-not (= (mapv :layout rows) (mapv :layout normal))
                              (throw (ex-info "Layout mismatch" {:mode mode})))
                            (mapv #(dissoc % :layout) rows)))]
    {:seed seed :checkpoint cp :original (mapv :score old)
     :layouts (mapv :layout normal)
     :games {:normal (mapv #(dissoc % :layout :actions) normal)
             :hidden (masked :hidden) :mirror (masked :mirror)
             :replay (scripted scenario base :replay normal)
             :rule (scripted scenario base :rule normal)
             :reversed-rule (scripted scenario base :reversed-rule normal)}}))

(defn -main [seed cp path]
  (let [result (trial (parse-long seed) (parse-long cp))]
    (io/make-parents path)
    (spit path (json/write-str result))
    (println seed cp "complete")))
