(ns holon.columns.relations
  "How actions relate, from which of them together lead back. If nothing were
  known, each action would go its own way, in a dimension of its own. Each
  relation, as a + b = 0 for two that undo each other, or a + b + c = 0 on a
  hexagonal grid, takes one dimension away. What is left is the grid."
  (:require [holon.free-energy :as fe]))

(defn- words
  "Short runs of actions without order, as sorted vectors, with whether what
  was sensed after them was as before: {word [came back, tried]}. If the first
  one changed nothing it may have been blocked, so what follows tells nothing
  about it. If it did, what undoes it brings back what was there each time."
  [names actions most]
  (let [n (count names)]
    (reduce (fn [tally i]
              (loop [k 1 word [] tally tally]
                (let [action (when (< (+ i k) n) (actions (+ i k)))]
                  (if (or (nil? action) (< most k))
                    tally
                    (let [word (conj word action) back (if (= (names i) (names (+ i k))) 1 0)]
                      (recur (if (and (= k 1) (= 1 back)) (inc (long most)) (inc k)) word (update tally (vec (sort word)) (fn [[b t]] [(+ back (long (or b 0))) (inc (long (or t 0)))]))))))))
            {} (range n))))

(defn- named
  "What it takes to say which relation is meant: one of the actions for each
  part of it."
  ^double [word actions]
  (* (double (count word)) (Math/log (double (count actions)))))

(defn ranked
  "The relations that may hold, the best first: words that led back more often
  than words as long as they did, less what it takes to name them. That is no
  proof, where many places look the same it hardly shows. It only tells what to
  try first. So all that is said about one action or two is on the list, last
  what did not lead back more often: there are few of them, and what is left
  out here is never found. `actions` are those that led to each name, nil where
  nothing is known about how the agent got there. [[word how much more it
  explains than it takes to name it], ..]."
  [names actions]
  (let [tally (words names actions 3) all (vec (sort (distinct (remove nil? actions))))
        base (reduce (fn [base [word [back tried]]] (update base (count word) (fn [[b t]] [(+ (long back) (long (or b 0))) (+ (long tried) (long (or t 0)))]))) {} tally)
        few (concat (map vector all) (for [i (range (count all)) j (range (inc (long i)) (count all))] [(all i) (all j)]))]
    (->> (merge (zipmap few (repeat [0 0])) tally)
         (keep (fn [[word [back tried]]]
                 (let [[b t] (get base (count word) [0 0]) usual (/ (+ 0.5 (double b)) (+ 1.0 (double t))) back (double back) tried (double tried)
                       ;; came back at a rate of its own, against at the usual one
                       gain (- (double (fe/log-evidence-of back tried 0.5 0.5)) (+ (* back (Math/log usual)) (* (- tried back) (Math/log (- 1.0 usual)))))
                       more? (< (* usual tried) back)]
                   (when (or more? (<= (count word) 2)) [word (- (if more? gain (- (Math/abs gain))) (named word all))]))))
         (sort-by (fn [[word gain]] [(- (double gain)) word])) vec)))

(defn grid
  "How each action moves if these relations hold: {action coordinates}, without
  those that do not move at all. Actions no relation ties to others are the
  axes."
  [actions relations]
  (let [actions (vec (sort actions)) n (count actions)
        rows (mapv (fn [word] (let [times (frequencies word)] (mapv #(double (get times % 0)) actions))) relations)
        zero? #(< (Math/abs (double %)) 1.0e-9)
        ;; solved for the last actions first, so the first ones are the axes
        [solved pivots] (reduce (fn [[rows pivots] col]
                                  (if-let [i (first (filter #(and (<= (count pivots) %) (not (zero? ((rows %) col)))) (range (count rows))))]
                                    (let [k (count pivots) row (rows i) row (mapv #(/ (double %) (double (row col))) row)
                                          rows (assoc rows i (rows k) k row)]
                                      [(vec (map-indexed (fn [j other] (if (= j k) other (let [f (double (other col))] (mapv #(- (double %1) (* f (double %2))) other row)))) rows)) (conj pivots col)])
                                    [rows pivots]))
                                [rows []] (reverse (range n)))
        axes (vec (remove (set pivots) (range n))) row-of (zipmap pivots (range))]
    (into (sorted-map)
          (keep (fn [i] (let [v (if-let [k (row-of i)] (mapv #(+ 0.0 (- (double ((solved k) %)))) axes) (mapv #(if (= i %) 1.0 0.0) axes))]
                          (when-not (every? zero? v) [(actions i) v]))))
          (range n))))

(defn- alone?
  "Whether a relation is about one action alone. It says that this moves
  nothing: what leads back when it is done again did not lead on."
  [word]
  (apply = word))

(defn- stills?
  "Whether a relation would leave an action nowhere to go that moved so far,
  without saying just that."
  [word before after]
  (and (not (alone? word)) (< (count after) (count before))))

(defn- taken
  "Takes one relation after the other and keeps it if that helps by more than
  it takes to name it: [cost moves]."
  [relations actions surprise]
  (loop [[word & more] relations held [] best (if (seq relations) (double (surprise (grid actions []))) ##Inf)]
    (if (nil? word)
      [best (when (seq held) (grid actions held))]
      (let [with (conj held word) before (grid actions held) after (grid actions with)]
        (if (or (empty? after) (= before after) (stills? word before after))
          (recur more held best)
          (let [cost (reduce + (double (surprise after)) (map #(named % actions) with))]
            (if (< cost (double best)) (recur more with cost) (recur more held best))))))))

(defn search
  "The grids that make what happened least surprising, the best one first.
  `surprise` tells how surprising all is on a grid. A relation that would leave
  an action nowhere to go is not taken, unless it says just that.

  Once it is said that an action moves nothing, that keeps out what ties it to
  others, and the other way round. So it is tried before what ties two as well
  as after it. What ties three comes last: it can say in a roundabout way what
  is not so, as that a door is half a step."
  [ranked actions surprise]
  (let [relations (map first ranked) order (fn [alone] #(if (alone? %) alone (count %)))]
    (distinct (keep second (sort-by first (map #(taken (sort-by (order %) relations) actions surprise) [1 2.5]))))))
