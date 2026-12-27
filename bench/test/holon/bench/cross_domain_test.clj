(ns holon.bench.cross-domain-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.cross-domain :as bench]))

(deftest code-graph-and-market-adapters-pass
  (let [result (bench/run-all)]
    (doseq [gate [:code-dependency-geometry :market-regime-retrieval]]
      (is (true? (get-in result [:checks gate])) (str gate)))
    (testing "adapter inputs remain generic cells, events and outcomes"
      (is (every? integer? (get-in result [:code :cells])))
      (is (= :spectral (get-in result [:code :addressing])))
      (is (some #{:temporal} (get-in result [:code :active-sources])))
      (is (pos? (get-in result [:code :propagated-events])))
      (is (<= (get-in result [:code :scanned]) 256))
      (is (<= (get-in result [:market :scanned]) 256))
      (is (< (get-in result [:code :log-loss])
             (get-in result [:code :wrong-subsystem-log-loss])))
      (is (< (get-in result [:market :log-loss])
             (get-in result [:market :wrong-regime-log-loss]))))
    (testing "the market placebo changes both epoch and observed regime payload"
      (is (not= (get-in result [:market :regime-epoch])
                (get-in result [:market :placebo-regime-epoch])))
      (is (= [:bear] (get-in result [:market :placebo-payload-regimes]))))
    (testing "each adapter exercises inference and quiet consolidation in the shared runtime"
      (doseq [domain [:code :market]]
        (is (= 12 (get-in result [domain :runtime :steps])))
        (is (= 12 (get-in result [domain :runtime :emission-observations])))
        (is (pos? (get-in result [domain :runtime :consolidations] 0)))))))

(deftest cross-domain-report-is-deterministic
  (is (= (bench/run-all) (bench/run-all))))

(deftest a-goal-is-shown-by-the-look-that-ends-the-episode
  (doseq [domain [:code :market]]
    (testing domain
      (let [{:keys [initial observe step]} (#'bench/domain-env domain)
            end (->> {:env initial} (iterate #(step (:env %) {:action 2}))
                     (drop-while (complement :terminal?)) first)]
        (is (= {:state-id 3 :channels {:reward 1.0 :seen 1}}
               (select-keys (:final-observation end) [:state-id :channels])))
        (is (= (observe initial) (observe (:env end)))
            "the next one starts as the first one did")))))
