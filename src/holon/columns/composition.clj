(ns holon.columns.composition
  "What places show is told by all the frames that lie there together.

  Several may lie at one place, a handle on a door in a wall or a tray half on a
  table, and each of them does or does not, whatever the others do. So it is summed
  over all sets of those that may lie there: how likely it is that just these do,
  times how likely it is then what the places show. A place that several of them
  have is as one of them has it, whichever, or something else is there. So a second
  one that tells the same of a place saves nothing there, but each saves what it
  alone explains.

  One that may lie there is {:prior how likely it begins there, against that it does
  not, :more {place how much likelier it makes what is shown there than if that might
  be anything}}. How much of it holds, the share, each tells for itself.

  For n of them there are 5^n sums, so they are not gone through. What all sets make
  together lies between two bounds, and it is looked closer where these are furthest
  apart, until that is no matter, `:rounding`, or until it was looked too often,
  `:most`. The lower one is told, so it is never too much, and with it how much may
  be left out. All of that is in nats."
  (:require [holon.free-energy :as fe]))

(def shares "How much may hold of what is alike." [0.5 0.9 0.99 0.999])

(def ^:private close-enough
  "How much may be left out without looking closer, and how often it is asked at most, for those
  that have places in common, what one of them makes of what is shown: for a price, which is asked
  all the time, and for how likely one lies there. Whoever asks may say otherwise."
  {:price {:rounding 0.01 :most 100} :likely {:rounding 0.001 :most 2000}})

(defn- or-none "One that may be or not, as the log of its odds: what both make together." ^double [^double odds] (if (pos? odds) (+ odds (Math/log1p (Math/exp (- odds)))) (Math/log1p (Math/exp odds))))
(defn- less "The log of a difference, by the logs of both." ^double [a b]
  (let [a (double a) b (double b)] (if (<= a b) ##-Inf (+ a (Math/log (- (Math/expm1 (- b a))))))))

(defn- weighed
  "What one more makes of what is shown if it lies there, `:alone` and `:by-share`, as
  logs. `told` has what those tell that lie there for sure, {place [how-many sum]}. More
  of them may, up to so many `among` them at a place, and what one tells badly another
  one may tell well. So `:most` takes a bad one for one of many: all that lie there make
  no more of it than the product of what each makes at `:most`."
  [told among {:keys [prior more] :as one}]
  (let [each (- (Math/log (double prior)) (Math/log (double (count shares))))
        places (mapv (fn [[at m]] (let [[n sum] (get told at [0.0 1.0]) n (double n)] [(double m) n (/ (double sum) (Math/max 1.0 n)) (+ n (double (among at)))])) more)
        by-share (mapv (fn [share]
                         (let [share (double share)]
                           (reduce (fn [[alone most] [m n so-far all]]
                                     (let [x (/ (+ (- 1.0 share) (* share (double m))) (double so-far)) by-it (Math/log (/ (+ (double n) x) (+ (double n) 1.0)))]
                                       [(+ (double alone) by-it) (+ (double most) (if (< x 1.0) (Math/log (- 1.0 (/ (- 1.0 x) (double all)))) by-it))]))
                                   [each each] places)))
                       shares)]
    {:one one :by-share (mapv first by-share) :alone (fe/log-sum-exp (map first by-share)) :most (fe/log-sum-exp (map peek by-share))}))

(defn- with "What is told if one more lies there for sure and so much of it holds." [told {:keys [more]} share]
  (let [share (double share)] (reduce-kv (fn [told at m] (let [[n sum] (get told at [0.0 0.0])] (assoc told at [(+ 1.0 (double n)) (+ (double sum) (- 1.0 share) (* share (double m)))]))) told more)))

(defn- at-any? "Whether it is `so?` at any place that both have, by what each has there." [so? a b]
  (let [[few many] (if (< (count a) (count b)) [a b] [b a])] (reduce-kv (fn [_ at here] (if (and (contains? many at) (so? here (many at))) (reduced true) false)) false few)))

(defn- meet? "Whether two of them have a place in common." [a b] (at-any? (constantly true) (:more a) (:more b)))
(defn- denies? "Whether two of them say otherwise of a place, be it shown or not." [a b] (at-any? not= (:says a) (:says b)))

(defn- apart "They in groups that have no place in common, so each can be asked for itself." [these]
  (loop [[one & left] these groups []]
    (if (nil? one) groups
        (let [[group left] (loop [group [one] edge [one] left left]
                             (if (empty? edge) [group left]
                                 (let [{near true far false} (group-by (fn [other] (boolean (some #(meet? % other) edge))) left)] (recur (into group near) near far))))]
          (recur left (conj groups group))))))

(defn- between
  "What is shown if some lie there for sure, which takes `so` much and tells what is
  `told`, and of the `others` any may, each as `weighed`: the sum over all sets of
  those is no less than `:lo` and no more than `:hi`. All that have no place in
  common, the strongest first, are as likely together as each for itself. `:ones` is
  what none and each alone make of it."
  [so told others]
  (let [so (double so) others (vec (sort-by (comp - :alone) others)) sum fe/log-sum-exp ones (double (sum (cons 0.0 (map :alone others)))) any (fn [logs] (double (reduce (fn [nats odds] (+ (double nats) (or-none (double odds)))) 0.0 logs)))]
    (if (nil? (next others)) {:lo (+ so ones) :hi (+ so ones)}
        (let [[free met] (reduce (fn [[free met] {:keys [one] :as other}] (if (some #(meet? one (:one %)) free) [free (conj met other)] [(conj free other) met])) [[] []] others)
              most (map :most others) lo (double (sum (cons (any (map :alone free)) (map :alone met))))]
          {:so so :told told :others others :ones ones :lo (+ so lo) :hi (+ so (Math/max lo (double (sum [ones (less (any most) (sum (cons 0.0 most)))]))))}))))

(defn- at-most
  "What pairs of some and all larger sets of them make at most: [pairs larger], as logs.
  Each has how much it counts for in a pair and among many. If that is beyond all numbers
  nothing is known."
  [counts]
  (loop [counts (seq counts) one 0.0 pairs 0.0 one' 0.0 pairs' 0.0 larger 0.0]
    (if (nil? counts) [(Math/log pairs) (Math/log larger)]
        (let [[two many] (first counts) two (double two) many (Math/max 1.0e-300 (double many))]
          (if (< 1.0e130 (Math/max two many)) [##Inf ##Inf]
              (recur (next counts) (+ one two) (+ pairs (* one two)) (+ one' many) (+ pairs' (* one' many)) (+ larger (* many (+ pairs' larger)))))))))

(defn- tighter
  "The same with an upper bound that asks more. In a pair either one tells half of a place
  that both have, so to tell it badly takes more there than among many. And what several
  explain is explained once: a place is no likelier than if all of them told it as the best
  one does. That is asked of none, of those that are told badly so far, and of all."
  [{:keys [so told others ones lo hi] :as this}]
  (let [among (frequencies (mapcat (comp keys :more :one) others)) told-by (fn [at] (get told at [0.0 1.0]))
        ;; each of the others by how much of it holds: what it counts for in a pair and among many without the places that it tells well, and those
        rows (mapv (fn [{{:keys [prior more]} :one}]
                     (let [each (- (Math/log (double prior)) (Math/log (double (count shares))))]
                       (mapv (fn [share]
                               (reduce-kv (fn [[two many gains] at m]
                                            (let [[n sum] (told-by at) n (double n) share (double share) x (/ (+ (- 1.0 share) (* share (double m))) (/ (double sum) (Math/max 1.0 n)))]
                                              (if (< x 1.0) [(+ (double two) (Math/log (- 1.0 (/ (- 1.0 x) (+ n 2.0))))) (+ (double many) (Math/log (- 1.0 (/ (- 1.0 x) (+ n (double (among at))))))) gains]
                                                  [two many (assoc gains at [n x])])))
                                          [each each {}] more))
                             shares)))
                   others)
        best (fn [row] (merge-with (fn [[n x] [_ y]] [n (Math/max (double x) (double y))]) (peek (first row)) (peek (peek row)))) ; that is by the least share or by the greatest
        shared (into {} (filter (fn [[_ [k]]] (< 1 (long k))))
                     (reduce (partial reduce-kv (fn [m at [n x]] (let [[k _ y] (get m at [0 n x])] (assoc m at [(inc (long k)) n (Math/max (double x) (double y))])))) {} (map best rows)))
        badly (into {} (filter (fn [[at _]] (let [[n sum] (told-by at)] (< (double sum) (double n))))) shared)
        by (fn [once]
             (let [paid (double (reduce (fn [nats [k n x]] (let [k (double k) n (double n)] (+ (double nats) (Math/log (/ (+ n (* k (double x))) (+ n k)))))) 0.0 (vals once)))
                   gained (fn [gains] (double (reduce-kv (fn [nats at [n x]] (if (contains? once at) nats (let [n (double n)] (+ (double nats) (Math/log (/ (+ n (double x)) (+ n 1.0))))))) 0.0 gains)))
                   count-for (fn [[two many] [two' many' gains]] (let [g (double (gained gains))] [(+ (double two) (Math/exp (+ g (double two')))) (+ (double many) (Math/exp (+ g (double many'))))]))]
               (mapv #(+ paid (double %)) (at-most (mapv #(reduce count-for [0.0 0.0] %) rows)))))]
    (assoc this :tight? true :hi (max (double lo) (min (double hi) (+ (double so) (double (fe/log-sum-exp (cons ones (apply map min (map by (distinct [{} badly shared]))))))))))))

(defn- closer
  "The same looked at closer: without the strongest of the others, and with it, by how
  much of it holds."
  [among {:keys [so told others]}]
  (let [[{:keys [one by-share]} & left] others]
    (cons (between so told left)
          (map (fn [nats share] (let [told (with told one share)] (between (+ (double so) (double nats)) told (mapv #(if (meet? one (:one %)) (weighed told among (:one %)) %) left))))
               by-share shares))))

(defn- summed "All `cases` together, that exclude each other: [nats left-out]." [among cases {:keys [rounding most]}]
  (loop [cases (vec cases) lo ##-Inf hi ##Inf left (long most)]
    (let [lo (max (double lo) (fe/log-sum-exp (map :lo cases))) hi (max lo (min (double hi) (fe/log-sum-exp (map :hi cases))))]
      (if (or (<= (- hi lo) (double rounding)) (<= left 0)) [lo (- hi lo)]
          (let [{:keys [others tight?] :as widest} (apply max-key (fn [{:keys [lo hi]}] (less hi lo)) cases)]
            (recur (into (filterv #(not (identical? widest %)) cases) (if tight? (closer among widest) [(tighter widest)])) lo hi (- left (* (if tight? (count shares) 1) (max 1 (count others))))))))))

(defn- of-group
  "A group that has places in common: [nats left-out]. If it is for `sure` that the
  first one lies there, only the sets with it count."
  [[one & others :as group] sure? budget]
  (let [among (frequencies (mapcat (comp keys :more) group)) each (map #(weighed {} among %) group)]
    (summed among (if sure? (rest (closer among {:so 0.0 :told {} :others each})) [(between 0.0 {} each)]) budget)))

(defn- together "What some make of it that have nothing to do with each other: [nats left-out]." [sums] [(reduce + 0.0 (map first sums)) (reduce + 0.0 (map second sums))])

(defn explained
  "How much less surprising it is what is shown if any of these may lie there: [nats
  left-out], see above."
  ([these] (explained these (:price close-enough)))
  ([these budget] (let [groups (apart these) budget (update budget :rounding / (max 1 (count groups)))] (together (map #(of-group % false budget) groups)))))

(defn saved
  "How much less surprising the places `now` are, that are shown after all others, if
  any of these may lie there: [nats left-out]. Those that have none of them make no
  difference, nor does what those do that have nothing in common with one that has."
  ([these now] (saved these now (:price close-enough)))
  ([these now budget]
   (let [now (set now) these (into [] (comp (filter (partial some #(some now (keys (:more %))))) cat) (apart these))
         [all out] (explained these budget) [before out'] (explained (map (fn [one] (update one :more #(apply dissoc % now))) these) budget)]
     [(- (double all) (double before)) (+ (double out) (double out'))])))

(defn tells
  "How much of what the place `at` shows next is told by each of `these` that has it, if any of them may
  lie there by what all other places show: [so-much ..]. The rest is told by none of them. Of several
  that lie there each tells it as often as the others."
  ([these at] (tells these at {:rounding 1.0e-4 :most 2000}))
  ([these at budget]
   (let [these (vec these) has (filterv #(contains? (:more (these %)) at) (range (count these)))
         ;; how likely it is that the place is told by one of `some`, or by none
         by (fn [some] (Math/exp (double (first (saved (reduce (fn [these i] (assoc-in these [i :more at] (if (some i) 1.0 0.0))) these has) [at] budget)))))
         none (double (by #{})) each (mapv (fn [i] (max 0.0 (- (double (by #{i})) none))) has) all (double (reduce + none each))]
     (reduce (fn [told [i so-much]] (assoc told i (/ (double so-much) all))) (vec (repeat (count these) 0.0)) (map vector has each)))))

(defn alone
  "How likely one lies there against that it does not if there are no others, which is
  told up to e^690, and how much of it holds then: [odds share]."
  [one]
  (let [{:keys [by-share alone]} (weighed {} (constantly 1) one)]
    [(Math/exp (min 690.0 (double alone))) (reduce + 0.0 (map #(* (Math/exp (- (double %1) (double alone))) (double %2)) by-share shares))]))

(defn- of-all
  "How much of `all`, [nats left-out], it is what some make of it: [at-least told at-most].
  `ask` tells how much they make of it by a budget. What is little of it, or only counts
  for so much, `part`, need not be known as close, so it is asked roughly first."
  [[all open] part ask {:keys [rounding] :as budget}]
  (loop [rough 1.0]
    (let [[nats left-out] (ask (assoc budget :rounding rough))
          [_ told :as out] (mapv #(Math/exp (- (double %) (double all))) [(- (double nats) (double open)) nats (+ (double nats) (double left-out))])
          close (/ (double rounding) (max (double rounding) (min 1.0 (* (double part) (double told)))))]
      (if (and (<= (double left-out) rough) (< (* 3.0 close) rough)) (recur close) out))))

(defn likelihoods
  "How likely each of `these` lies there: [[likely left-out] ..], the second telling by
  how much it may be off. Only what says otherwise excludes, so each tells what it
  `:says` of all its places, {place look}. If none lies there that denies one, that is
  as likely as if there were no others: that they explain the same takes nothing from
  it. If one does, it is asked how likely both are by all that is shown."
  ([these] (likelihoods these (:likely close-enough)))
  ([these budget]
   (let [groups (apart these) whole (memoize #(of-group % false (update budget :rounding / (count groups))))]
     (mapv (fn [one]
             (let [[odds] (alone one) own (/ (double odds) (+ 1.0 (double odds))) mine? (partial some #(identical? one %)) mine (first (filter mine? groups)) but-it (partial remove #(identical? one %))
                   concerned (filterv #(or (mine? %) (some (partial denies? one) %)) groups) others (vec (but-it (into [] cat concerned))) free (filterv #(not (denies? one %)) others)]
               (if (= others free) [own 0.0]
                   (let [all (together (map whole concerned)) there (fn [others] (let [[[_ & met] & groups] (apart (cons one others))] (fn [budget] (together (cons (of-group (cons one met) true budget) (map #(of-group % false budget) groups))))))
                         ;; none that denies it, it, and it alone of these
                         [none none' none''] (of-all all own (partial explained (cons one free)) budget) [it it' it''] (of-all (whole mine) 1.0 (there (but-it mine)) budget) [alone alone' alone''] (of-all all 1.0 (there free) budget)
                         in (fn [none it alone] (min 1.0 (max 0.0 (+ (* own (double none)) (- (double it) (double alone))))))]
                     [(in none' it' alone') (- (in none'' it'' alone) (in none it alone''))]))))
           these))))
