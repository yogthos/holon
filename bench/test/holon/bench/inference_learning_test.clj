(ns holon.bench.inference-learning-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.inference-learning :as bench]
            [holon.canonical :as canon]))

(defn- strip-latency [x]
  (cond
    (map? x) (into {}
                   (for [[k v] x
                         :when (not (contains? #{:latency-ms :per-step-us} k))]
                     [k (strip-latency v)]))
    (sequential? x) (mapv strip-latency x)
    :else x))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(deftest learning-benchmark-deterministic-fields-roundtrip
  (let [s1 (bench/run-all)
        s2 (bench/run-all)]
    (is (= (strip-latency s1) (strip-latency s2))
        "all benchmark outputs except wall-clock latency are deterministic")
    (is (= 1 (:schema-version s1)))
    (is (= :inference-learning (:benchmark s1)))
    (is (= #{:nonstationary-recovery :long-run :transfer :shock :growth}
           (set (keys (dissoc s1 :schema-version :benchmark)))))
    (is (= s1 (edn/read-string (canon/canonical-edn s1))))))

(defn- same? [a b]
  (cond
    (and (number? a) (number? b)) (approx? a b 1e-9)
    (and (map? a) (map? b)) (and (= (set (keys a)) (set (keys b)))
                                 (every? #(same? (get a %) (get b %)) (keys a)))
    (and (sequential? a) (sequential? b)) (and (= (count a) (count b))
                                               (every? true? (map same? a b)))
    :else (= a b)))

(deftest recorded-results-are-what-the-benchmark-gives
  (let [recorded (strip-latency
                  (edn/read-string
                   (slurp "bench/results/inference-learning/summary.edn")))
        now (strip-latency (bench/run-all))]
    (is (= (set (keys recorded)) (set (keys now))))
    (doseq [[part values] recorded
            [k v] (if (map? values) values {nil values})
            :let [v' (if k (get-in now [part k]) (get now part))]]
      (is (same? v v') (str part " " k " recorded " v " now " v')))))

(deftest learning-recovery-bounds-transfer-shock-and-growth
  (let [s (bench/run-all)
        rec (:nonstationary-recovery s)
        lr (:long-run s)
        tr (:transfer s)
        sh (:shock s)
        gr (:growth s)]
    (testing "nonstationary context remapping recovery"
      (is (true? (:recovered? rec)))
      (is (< (long (:recovery-step rec)) 160))
      (is (> (double (:final-free-energy-gap rec))
             (double (:initial-free-energy-gap rec))))
      (is (not= (:final-log-G rec) (:phase-a-log-G rec)))
      (is (pos? (double (:latency-ms rec))))
      (is (map? (:calibration rec))))
    (testing "10k-step bound and latency"
      (is (= 10000 (long (:steps lr))))
      (is (= 10000 (long (:final-timestep lr))))
      (is (true? (:stable? lr)))
      (is (zero? (long (:bound-violations lr))))
      (is (<= 0.05 (double (:min-precision lr))
              (double (:max-precision lr)) 5.0))
      (is (pos? (double (:latency-ms lr))))
      (is (pos? (double (:per-step-us lr)))))
    (testing "split/merge coupling transfer preserves mass"
      (is (approx? 0.0 (double (:mass-error tr)) 1e-10))
      (is (= 3 (long (:split-parent-count tr))))
      (is (= 1 (long (:merge-parent-count tr))))
      (is (pos? (count (:transfer-map tr)))))
    (testing "shock/damage/CUSUM control precision drop"
      (is (approx? 1.0 (double (:base-pi-control sh)) 1e-10))
      (is (true? (:damage-shock? sh)))
      (is (true? (:region-shock? sh)))
      (is (true? (:cusum-shock? sh)))
      (is (< (double (:damage-pi-control sh))
             (* 0.2 (double (:base-pi-control sh)))))
      (is (< (double (:region-pi-control sh))
             (* 0.2 (double (:base-pi-control sh)))))
      (is (< (double (:cusum-pi-control sh))
             (* 0.2 (double (:base-pi-control sh)))))
      (is (approx? 0.0 (double (:shock-ratio sh)) 1e-9)))
    (testing "tree free energy drives hierarchy spawn"
      (is (true? (:spawned? gr)))
      (is (= :spawned (:fuel-status gr)))
      (is (= 3 (long (:fuel-levels gr))))
      (is (= :rejected (:no-fuel-status gr)))
      (is (= 2 (long (:no-fuel-levels gr))))
      (is (every? #(pos? (double %))
                  (:evidence-window gr))
          "unexpected free energy above the calm baseline fills the window")
      (is (approx? 1.0 (double (first (:evidence-window gr))) 1e-12))
      (is (> (double (peek (:evidence-window gr))) 0.9))
      (is (= :spawned (:repeat-status gr))))))
