(ns holon.agent.adaptive-decay
  "Standalone comparison of feedback-triggered and fixed decay.
  The policy hooks are scoped to a single test process."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [holon.agent.decay-report :as fixed]
            [holon.agent.policy :as policy]
            [holon.agent.round2-toys-report :as gates]))

(def variants [:none :one :ten :fast-fixed :adaptive :fast-adaptive])
(def followup [:none :ten :fast-adaptive :strict])
(def block-size 50)
(def max-cuts 8)

(defn reference [history]
  {:loss (/ (reduce + (map :loss history)) 4.0)
   :scale (max 1e-6 (/ (reduce + (map :scale history)) 4.0))})

(defn elevated? [ref block margin]
  (> (:loss block) (+ (:loss ref) (* margin (:scale ref)))))

(defn advance
  "Return [next-state alarm? shrink?]. No access to trial metadata."
  ([state block stride] (advance state block stride 0.25))
  ([{:keys [ref history skip cuts] :or {history []}} block stride margin]
   (if ref
     (cond
       (not (elevated? ref block 0.10)) [{} false false]
       (pos? skip) [{:ref ref :cuts cuts :skip (dec skip)} false false]
       :else [(if (= max-cuts (inc cuts))
                {}
                {:ref ref :cuts (inc cuts) :skip (dec stride)}) false true])
     (let [recent (conj history block)
           baseline (when (= 6 (count recent)) (reference (take 4 recent)))]
       (if (and baseline
                (every? #(and (>= (:negative %) 5) (elevated? baseline % margin))
                        (drop 4 recent)))
         [{:ref baseline :cuts 1 :skip (dec stride)} true true]
         [{:history (vec (take-last 5 recent))} false false])))))

(defn detector [method alarms reductions]
  (let [state (atom {})
        sums (double-array 3)
        count-in-run (atom 0)
        previous (atom 0)]
    (fn [pol signal]
      (let [step (:step pol)]
        ;; The acceptance report creates multiple fresh policies in one run.
        (when (<= step @previous)
          (reset! count-in-run 0)
          (reset! state {}))
        (reset! previous step)
        (let [n (swap! count-in-run inc)
              v (double signal)]
          (when (= 1 (mod n block-size))
            (dotimes [i 3] (aset sums i 0.0)))
          (aset sums 0 (+ (aget sums 0) (max 0.0 (- v))))
          (aset sums 1 (+ (aget sums 1) (Math/abs v)))
          (when (neg? v) (aset sums 2 (inc (aget sums 2))))
          (when (zero? (mod n block-size))
            (let [block {:loss (/ (aget sums 0) block-size)
                         :scale (/ (aget sums 1) block-size)
                         :negative (aget sums 2)}
                  [next alarm? cut?] (if (= method :fast-fixed)
                                       [{} false (> n 100)]
                                       (advance @state block (if (= method :adaptive) 2 1)
                                                (if (= method :strict) 0.40 0.25)))
                  severe? (and alarm? (= method :strict)
                               (elevated? (:ref next) block 0.75)
                               (elevated? (:ref next) (peek (:history @state)) 0.75))]
              (reset! state next)
              (when alarm? (swap! alarms conj step))
              (when cut?
                (fixed/shrink! pol (if severe? 50 10))
                (swap! reductions conj (if severe? 50 10))))))))))

(defn measured [method f]
  (if-let [pct ({:none 0 :one 1 :ten 10} method)]
    (let [row (fixed/measured pct 100 f)]
      (assoc (dissoc row :blocks) :cuts (if (pos? pct) (:blocks row) 0) :alarms []))
    (let [update-policy policy/update-with-stats!
          alarms (atom [])
          reductions (atom [])
          observe! (detector method alarms reductions)]
      (with-redefs [policy/update-with-stats!
                    (fn [pol signal]
                      (let [[next :as result] (update-policy pol signal)]
                        (observe! next signal)
                        result))]
        (let [result (f)]
          (cond-> (assoc result :cuts (count @reductions) :alarms @alarms)
            (= method :strict) (assoc :halvings (count (filter #{50} @reductions)))))))))

(defn run-trial [method seed task budget]
  (let [row (measured method #(if (= task :priorities)
                                (fixed/priority-run seed)
                                (fixed/behavior task seed budget)))]
    (assoc row :task task :budget budget :seed seed :method method)))

(defn -main [mode seed path]
  (let [s (parse-long seed)
        offset (cond (>= s 161) 23 (>= s 141) 37 :else 0)
        schedules (if (>= s 161) followup variants)
        data (case mode
               "timing" (vec (for [shift (range block-size)
                                   method followup]
                               (run-trial method s :t4 (+ 4000 shift))))
               "gates" (mapv (fn [method]
                               (assoc (measured method #(gates/toy-metrics {}))
                                      :method method)) schedules)
               "toys" (vec (for [method schedules
                                 [task budget] (concat fixed/budgets
                                                       [[:t4 (+ offset 400)]
                                                        [:t4 (+ offset 4000)]])]
                             (run-trial method s task budget)))
               "priorities" (mapv #(run-trial % s :priorities 120) schedules))]
    (io/make-parents path)
    (spit path (json/write-str data))
    (println mode s "complete")))
