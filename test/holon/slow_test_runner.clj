(ns holon.slow-test-runner
  (:require [clojure.test :as t]))

;; Loaded only when they run. The fast runner needs their names, and they take
;; most of a gigabyte.
(def test-namespaces
  '[holon.memory.gla-test
    holon.memory.gla-csr1-test
    holon.memory.gla-csr2-test
    holon.memory.gla-csr3-test])

(defn -main [& _]
  (apply require test-namespaces)
  (let [{:keys [fail error]} (apply t/run-tests test-namespaces)]
    (System/exit (if (zero? (+ fail error)) 0 1))))
