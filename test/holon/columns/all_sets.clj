(ns holon.columns.all-sets
  "What places show if some frames may lie there together, as it is defined: the sum
  over all sets of them, with nothing left out. For n of them that takes 5^n steps, so it is
  only to test what tells it faster (`composition`), and it shares nothing with that.")

(def shares "How much may hold of what one of them tells, each as likely as the others." [0.5 0.9 0.99 0.999])

(defn- choices "What each of n may hold." [n] (nth (iterate (fn [all] (for [some all share shares] (conj some share))) [[]]) n))
(defn- told
  "How likely a place is by those that have it, against that anything might be there: as one of
  them has it, whichever, or something else is there. Of those that lie there for sure it is
  known how many they are and what they tell in sum, `so-far` [how-many sum]."
  [some held at [n sum]]
  (let [each (keep identity (map (fn [{:keys [more]} share] (when-let [m (get more at)] (+ (- 1.0 share) (* share m)))) some held))] (/ (+ (or sum 0.0) (reduce + 0.0 each)) (+ (or n 0) (count each)))))

(defn weight
  "How likely it is that just these lie there, times how likely what is shown is then.
  Each is {:prior how likely it lies there, against that it does not, :more {place how
  much likelier it makes what is shown there than if anything might be}}. If others lie there
  for sure that is against what they make of it, `so-far` {place [how-many sum]}."
  [some & [so-far]]
  (let [places (distinct (mapcat (comp keys :more) some)) all (choices (count some)) by (fn [held at] (let [[n sum :as others] (get so-far at)] (/ (told some held at others) (if n (/ sum n) 1.0))))]
    (* (reduce * 1.0 (map :prior some)) (/ (reduce + 0.0 (map (fn [held] (reduce * 1.0 (map #(by held %) places))) all)) (count all)))))

(defn sets [these] (reduce (fn [all one] (into all (map #(conj % one) all))) [[]] these))
(defn total "All that is likely with some of these, or with none." [these & [so-far]] (reduce + 0.0 (map #(weight % so-far) (sets these))))
(defn explained "How much less surprising what is shown is if any of these may lie there, in nats." [these] (Math/log (total these)))
(defn saved "How much less surprising some places are, after all others." [these places] (- (explained these) (explained (map (fn [one] (update one :more #(apply dissoc % places))) these))))
