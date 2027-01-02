(ns holon.bench.test-runner
  (:require [clojure.test :as t]
            [holon.bench.learning-test]
            [holon.bench.gla-gpu-test]
            [holon.bench.lm-test]
            [holon.bench.spatial-eval-test]
            [holon.bench.spatial-e6-test]
            [holon.bench.arbiter-a1-test]
            [holon.bench.control-test]
            [holon.bench.inference-learning-test]
            [holon.bench.hierarchical-inference-test]
            [holon.bench.beyond-horizon-test]
            [holon.bench.capability-test]
            [holon.bench.episodic-test]
            [holon.bench.consolidation-test]
            [holon.bench.cross-domain-test]
            [holon.bench.inference-promotion-test]
            [holon.bench.retirement-ablation-test]
            [holon.bench.perception-test]
            [holon.bench.s1c-c0-test]
            [holon.bench.size-sweep-test]
            [holon.bench.sensory-test]))

(def test-namespaces
  '[holon.bench.learning-test
    holon.bench.gla-gpu-test
    holon.bench.lm-test
    holon.bench.spatial-eval-test
    holon.bench.spatial-e6-test
    holon.bench.arbiter-a1-test
    holon.bench.control-test
    holon.bench.inference-learning-test
    holon.bench.hierarchical-inference-test
    holon.bench.beyond-horizon-test
    holon.bench.capability-test
    holon.bench.episodic-test
    holon.bench.consolidation-test
    holon.bench.cross-domain-test
    holon.bench.inference-promotion-test
    holon.bench.retirement-ablation-test
    holon.bench.perception-test
    holon.bench.s1c-c0-test
    holon.bench.size-sweep-test
    holon.bench.sensory-test])

(defn -main [& _]
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
