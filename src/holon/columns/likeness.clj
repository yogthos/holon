(ns holon.columns.likeness
  "How alike two sensations are, judged by what tells them apart.

  An input that is active in everything sensed says nothing about where the
  agent is, however many such inputs there are. So each input counts by how
  much it tells: minus the log of how often it is active.")

(defn weights
  "What each input tells, from how often each sensation was met,
  as {sensation count}."
  [seen]
  (let [total (double (reduce + 0 (vals seen)))
        active (reduce-kv (fn [m sensed n] (reduce #(update %1 %2 (fnil + 0) n) m sensed)) {} seen)]
    ;; one that is new is worth as much as one met half a time
    {:new (Math/log (+ 1.0 (* 2.0 total)))
     :known (update-vals active #(Math/log (/ total (double %))))}))

(defn share
  "The part of what `sensed` tells that `expected` also has, 0 to 1. Plain
  counting while no input tells anything."
  ^double [{:keys [new known]} expected sensed]
  (let [expected (set expected)
        [all shared] (reduce (fn [[all shared] input]
                               (let [w (double (get known input new))]
                                 [(+ (double all) w) (if (expected input) (+ (double shared) w) shared)]))
                             [0.0 0.0] sensed)]
    (cond (< 1.0e-9 (double all)) (/ (double shared) (double all))
          (empty? sensed) (if (empty? expected) 1.0 0.0)
          :else (/ (count (filter expected sensed)) (double (count sensed))))))
