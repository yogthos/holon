(ns holon.agent.distill
  "What holds in general, and what is worth remembering beyond that.

  The same is counted for many things: what followed an action in each of
  several states, for example. `general` tells what to expect of a new one.
  Every thing counts once, however often it was met, since twenty looks at one
  cup say little about other cups. How alike things are is learned as well: if
  they all behave the same, a new one is expected to do so too, and if they
  differ, little is expected of it.

  `surprise` compares two models of the counts of one thing, in nats: that it
  follows the general rule, and that it is a case of its own. This is Bayesian
  model reduction (Friston, Parr, Zeidman 2018). What the rule predicts need
  not be remembered."
  (:require [holon.free-energy :as fe]))

(def ^:private strengths
  "How many observations the general rule may be worth."
  [0.25 0.5 1.0 2.0 4.0 8.0])

(defn- share-each [counts]
  (let [total (double (reduce + 0.0 counts))]
    (when (pos? total) [(mapv #(/ (double %) total) counts) (min 1.0 total)])))

(defn general
  "Dirichlet parameters for a new thing, given the counts of several. Nil if
  nothing was counted."
  [rows]
  (let [rows (filterv #(pos? (double (reduce + 0.0 %))) rows)]
    (when (seq rows)
      (let [k (count (first rows))
            each (map share-each rows)
            sums (reduce (fn [acc [share weight]] (mapv #(+ %1 (* (double weight) (double %2))) acc share))
                         (vec (repeat k (/ 1.0 k))) each)
            total (double (reduce + 0.0 sums))
            mean (mapv #(/ (double %) total) sums)
            fits (mapv (fn [c] (reduce + 0.0 (map #(fe/log-evidence % (mapv (partial * c) mean)) rows))) strengths)
            best (double (reduce max fits))
            weights (mapv #(Math/exp (- (double %) best)) fits)
            strength (Math/exp (/ (double (reduce + 0.0 (map #(* (double %1) (Math/log (double %2))) weights strengths)))
                                  (double (reduce + 0.0 weights))))]
        (mapv #(* strength (double %)) mean)))))

(defn surprise
  "By how many nats the counts of one thing speak against the general rule
  `alphas`. Zero or less if the rule tells them as well."
  ^double [counts alphas]
  (- (fe/log-evidence counts (vec (repeat (count counts) (/ 1.0 (count counts)))))
     (fe/log-evidence counts alphas)))

(defn apart
  "By how many nats two things are better explained as two than as one, given
  the counts of each as {what happened count}, of `kinds` things that may
  happen. Below zero they are better taken for the same."
  ^double [x y ^long kinds]
  (let [alpha (/ 1.0 (max 1 kinds))
        evidence (fn [counts] (fe/log-evidence-alike (vals counts) alpha (max 1 kinds)))]
    (- (+ (double (evidence x)) (double (evidence y)))
       (double (evidence (merge-with + x y))))))
