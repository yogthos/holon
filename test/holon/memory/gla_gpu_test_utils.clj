(ns holon.memory.gla-gpu-test-utils
  (:require [clojure.test :refer [is]]
            [holon.memory.gla :as gla]))

(defn require-gpu!
  "Whether GPU tests were requested; unexpected native fallback is a failure."
  []
  (= "1" (System/getenv "HOLON_GPU_TEST")))

(defn native-gpu-models [spec]
  (let [native (gla/init-model (assoc spec :backend :native))
        gpu (gla/init-model (assoc spec :backend :gpu))]
    (is (= :gpu (:backend gpu))
        (str "GPU execution required, got fallback: "
             (pr-str (:backend-info gpu))))
    [native gpu]))

(defn assert-close [label actual expected abs rel]
  (let [a (double actual)
        e (double expected)
        tolerance (+ (double abs) (* (double rel) (Math/abs e)))]
    (is (<= (Math/abs (- a e)) tolerance)
        (str label ": expected " e ", got " a
             ", tolerance " tolerance))))
