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

;; ------------------------------------------- rules that have to pay for themselves

(defn- says
  "What it takes to say the rules of a grid, in nats. A relation says that a word
  leads back, and for each two axes it is said that their order does not matter,
  [a b] = [b a]. Each time that there is one more, how long both sides are and
  which signals are in them."
  ^double [relations axes signals]
  (let [each (Math/log (double (count signals))) rule (fn [left right] (+ (* (+ 3.0 (double left) (double right)) (Math/log 2.0)) (* each (+ (double left) (double right)))))]
    (+ (double (reduce + 0.0 (map #(rule (count %) 0) relations))) (* 0.5 (double axes) (dec (double axes)) (double (rule 2 2))))))

(def ^:private near "How much too dear one may look by a rough price, in nats." 5.0)

(defn- axes [moves] (count (some-> (first moves) val)))

(defn- shortest
  "The rules of a grid in as few and as short words as can be: each that leads back
  on it, unless that follows from those before. Which rules led to the grid does not
  matter then, it always takes as much to say."
  [words on moves]
  (reduce (fn [held word]
            (cond (= (axes (grid on held)) (axes moves)) (reduced held)
                  (and (every? moves word) (every? #(< (Math/abs (double %)) 1.0e-9) (apply mapv + (map moves word)))
                       (< (long (axes (grid on (conj held word)))) (long (axes (grid on held))))) (conj held word)
                  :else held))
          [] (sort-by count words)))

(defn cheapest
  "The grid that makes all that was sensed least surprising, together with what it
  takes to say it: {:on the signals on it, :relations, :moves}. If nothing is said
  no signal is on a grid, each leads on by itself. That is asked too, and so is
  the grid that is `held` by now.

  A signal is on the grid if a rule names it, so one alone never is. On the way
  there each one has an axis of its own at first, as if all orders were the same,
  and one relation after the other is taken if that helps. Those that led back more
  often than by chance come first: any other may do as well for a while, and keep
  out the one that is true. Then each signal is
  tried off the grid again. That takes many tries, so for them it is enough to
  know `roughly` how surprising all is. Then they have to win by `surprise`, those
  first that look cheapest, until the next one looks too dear for that.

  Where many places look the same a rough price can be far too dear. So the grid of
  all that leads back more often than it would by chance is asked in any case.

  Both are told how much all may cost at most on a grid if that is to win. If it is
  more, they need only tell about how much. This is no price then, it helps to
  choose what to try next. What wins is known exactly."
  [ranked signals roughly surprise held]
  (let [made (fn [{:keys [on relations]}] (let [moves (if (or (seq relations) (next on)) (grid on relations) {})] {:on on :relations (shortest (concat (map first ranked) relations) on moves) :moves moves}))
        by (fn [surprise] (fn [{:keys [relations moves]} most] (let [said (says relations (axes moves) signals)] (+ said (double (surprise moves (- (double most) said)))))))
        exactly (by surprise) cheaper (fn [a b] (if (< (double (peek b)) (double (peek a))) b a))
        own (fn [signals] (made {:on (vec signals) :relations []})) links (own []) ranked (remove #(apply = (first %)) ranked)
        ;; if a signal has nowhere to go any more, the relations do not go together
        and-that (fn [held word] (let [with (made (update held :relations conj word))] (when-not (or (= (:moves with) (:moves held)) (< (count (:moves with)) (count (:moves held)))) with)))
        shown (map first (filter #(pos? (double (second %))) ranked)) shows (reduce #(or (and-that %1 %2) %1) (own (sort (distinct (apply concat shown)))) shown)
        ;; roughly, these may look far too dear. What is held most likely wins, so it is asked first
        [_ least :as found] (reduce cheaper (rseq (reduce (fn [asked with] (conj asked [with (exactly with (reduce min ##Inf (map peek asked)))])) [] (if held [held shows links] [shows links]))))
        rough (let [ask (by roughly)] (memoize #(ask % (+ (double least) near)))) tried (fn [[best all] with] [(if (< (double (rough with)) (double (rough best))) with best) (conj all with)])
        tied (reduce (fn [[held :as so-far] word] (if-let [with (and-that held word)] (tried so-far with) so-far)) [(own signals) [(own signals)]] (map first (sort-by (fn [[word gain]] [(if (pos? (+ (double gain) (named word signals))) 0 1) (count word)]) ranked)))
        ;; each signal has to be worth all that is said of it, or it is better off by itself
        [_ all] (reduce (fn [[held :as so-far] signal] (if (some #{signal} (:on held)) (tried so-far (made {:on (vec (remove #{signal} (:on held))) :relations (vec (remove #(some #{signal} %) (:relations held)))})) so-far)) tied signals)]
    (first (reduce (fn [[_ least :as found] with] (if (< (+ (double least) near) (double (rough with))) (reduced found) (cheaper found [with (exactly with least)]))) found (sort-by rough all)))))
