(require 'holon.columns.frames-test '[holon.columns.frame-topology :as topology] '[holon.columns.frame-api :as f])
(let [s (parse-long (first *command-line-args*)) t (System/nanoTime) end (atom nil)
      _ (alter-var-root #'f/outline (fn [g] (fn [st] (reset! end st) (g st)))) out (@(ns-resolve 'holon.columns.frames-test 'five-rooms) s)]
  (println "FIVE" s out "rules" (mapv (comp :back topology/says) (:held @end)) "looks" (count (get-in @end [:looks :looks])) "surprise" (Math/round (double (:surprise @end))) (quot (- (System/nanoTime) t) 1000000000) "s"))
