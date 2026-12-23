(ns doom.test-runner
  "Run the Doom adapter unit tests; sidecar integration tests run only when
  DOOM_PYTHON is set (or a local demos/doom/.venv exists)."
  (:require [clojure.java.io :as io]
            [clojure.test :as t]
            [doom.actions-test]
            [doom.agent-test]
            [doom.spatial-tracker-test]
            [doom.spatial-e4-test]
            [doom.attention-eval-test]
            [doom.baselines-test]
            [doom.classify-test]
            [doom.pixels-test]
            [doom.conv-test]
            [doom.scenarios-test]
            [doom.effectiveness-v2-test]
            [doom.effectiveness-v3-test]
            [doom.effectiveness-v4-test]
            [doom.modular-test]
            [doom.effectiveness-v5-test]
            [doom.senses-test]
            [doom.sensorimotor-test]
            [doom.hierarchy-test]
            [doom.hierarchy-eval-test]
            [doom.learning-eval-test]
            [doom.model-sweep-test]
            [doom.telemetry-test]))

(def unit-namespaces
  '[doom.classify-test
    doom.actions-test
    doom.pixels-test
    doom.conv-test
    doom.scenarios-test
    doom.baselines-test
    doom.attention-eval-test
    doom.agent-test
    doom.spatial-tracker-test
    doom.spatial-e4-test
    doom.effectiveness-v2-test
    doom.effectiveness-v3-test
    doom.effectiveness-v4-test
    doom.modular-test
    doom.effectiveness-v5-test
    doom.senses-test
    doom.sensorimotor-test
    doom.hierarchy-test
    doom.hierarchy-eval-test
    doom.learning-eval-test
    doom.model-sweep-test
    doom.telemetry-test])

(defn sidecar-configured? []
  (or (seq (System/getenv "DOOM_PYTHON"))
      (.exists (io/file ".venv/bin/python"))
      (.exists (io/file "demos/doom/.venv/bin/python"))))

(defn -main [& _]
  (let [with-sidecar? (sidecar-configured?)
        _ (when with-sidecar? (require 'doom.integration-test))
        namespaces (cond-> (vec unit-namespaces)
                     with-sidecar? (conj 'doom.integration-test))
        summary (apply t/run-tests namespaces)]
    (println (if with-sidecar?
               "ran sidecar integration tests (DOOM_PYTHON configured)"
               "skipped sidecar integration tests (DOOM_PYTHON not set)"))
    (println (pr-str (select-keys summary [:test :pass :fail :error])))
    (System/exit (if (zero? (+ (:fail summary 0) (:error summary 0))) 0 1))))
