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
  (:require [holon.free-energy :as fe]
            [jolt.native :refer [defnative native]]))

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

(defn- lse-anchor
  "Computes `[base sum]` where `base = max(xs)` and `sum = sum(exp(x - base))`."
  [open k]
  (let [base (double (reduce (fn [^double mx [_ _ c]] (max mx (double (k c)))) ##-Inf open))]
    (if (= base ##-Inf)
      [##-Inf 0.0]
      [base (double (reduce (fn [^double s [_ _ c]] (+ s (Math/exp (- (double (k c)) base)))) 0.0 open))])))

(defn- step-open-bounds
  "Replaces `top` (`widest`) with `added` in `open`, incrementally updating `[blo slo bhi shi]`."
  [open next-id gap-of widest added blo slo bhi shi]
  (let [w-lo (double (:lo widest))
        w-hi (double (:hi widest))
        rl-init (or (= blo ##-Inf) (> (- w-lo (double blo)) -2.0))
        rh-init (or (= bhi ##-Inf) (> (- w-hi (double bhi)) -2.0))
        [open2 next-id2 slo2 shi2 re-lo? re-hi?]
        (reduce (fn [[s id ^double sl ^double sh rl? rh?] c]
                  (let [cl (double (:lo c))
                        ch (double (:hi c))
                        rl? (or rl? (> cl (double blo)))
                        rh? (or rh? (> ch (double bhi)))
                        sl' (if rl? sl (+ sl (Math/exp (- cl (double blo)))))
                        sh' (if rh? sh (+ sh (Math/exp (- ch (double bhi)))))]
                    [(conj s [(- (gap-of c)) (- (long id)) c]) (inc (long id)) sl' sh' rl? rh?]))
                [open next-id
                 (if rl-init 0.0 (- (double slo) (Math/exp (- w-lo (double blo)))))
                 (if rh-init 0.0 (- (double shi) (Math/exp (- w-hi (double bhi)))))
                 rl-init rh-init]
                added)
        [blo' slo'] (if (or re-lo? (< (double slo2) 0.25)) (lse-anchor open2 :lo) [blo slo2])
        [bhi' shi'] (if (or re-hi? (< (double shi2) 0.25)) (lse-anchor open2 :hi) [bhi shi2])]
    [open2 (long next-id2) (double blo') (double slo') (double bhi') (double shi')]))

(defn- summed "All `cases` together, that exclude each other: [nats left-out]." [among cases {:keys [rounding most]}]
  (let [rounding (double rounding)
        gap-of (fn [c] (less (:hi c) (:lo c)))
        [open next-id] (reduce (fn [[s id] c] [(conj s [(- (gap-of c)) (- (long id)) c]) (inc (long id))])
                               [(sorted-set) 0] cases)
        [blo slo] (lse-anchor open :lo)
        [bhi shi] (lse-anchor open :hi)]
    (loop [open open next-id (long next-id)
           blo (double blo) slo (double slo)
           bhi (double bhi) shi (double shi)
           lo ##-Inf hi ##Inf left (long most)]
      (let [lo (max (double lo) (if (= blo ##-Inf) ##-Inf (+ blo (Math/log slo))))
            hi (max lo (min (double hi) (if (= bhi ##-Inf) ##-Inf (+ bhi (Math/log shi)))))]
        (if (or (<= (- hi lo) rounding) (<= left 0))
          [lo (- hi lo)]
          (let [[_ _ {:keys [others tight?] :as widest} :as top] (first open)]
            (if (<= (count others) 1)
              (let [[blo' slo'] (lse-anchor open :lo)
                    [bhi' shi'] (lse-anchor open :hi)
                    lo' (max lo (if (= blo' ##-Inf) ##-Inf (+ (double blo') (Math/log (double slo')))))
                    hi' (max lo' (min hi (if (= bhi' ##-Inf) ##-Inf (+ (double bhi') (Math/log (double shi'))))))]
                [lo' (- hi' lo')])
              (let [added (if tight? (closer among widest) [(tighter widest)])
                    [open2 next-id2 blo' slo' bhi' shi']
                    (step-open-bounds (disj open top) next-id gap-of widest added blo slo bhi shi)]
                (recur open2 next-id2 blo' slo' bhi' shi'
                       lo hi (- left (* (if tight? (count shares) 1) (max 1 (count others)))))))))))))

(def ^:private ^doubles shares-arr (double-array shares))
(def ^:private ^doubles one-minus-shares-arr (double-array (mapv #(- 1.0 (double %)) shares)))
(def ^:private ^double log-n-shares (Math/log (double (count shares))))

(defnative ^double dmax [a b] (if (> a b) a b))
(defnative ^double dmin [a b] (if (< a b) a b))
(defnative ^long lmax [a b] (if (> a b) a b))
(defnative ^boolean btest [mask bit] (not (zero? (bit-and mask (bit-shift-left 1 bit)))))
(defnative ^long bset [mask bit] (bit-or mask (bit-shift-left 1 bit)))

(defnative ^double less-nat [a b neg-inf]
  (if (<= a b)
    neg-inf
    (let [d (- b a)
          em (if (> d -1.0e-4)
               (- (* d (+ 1.0 (* d (+ 0.5 (* d (+ 0.16666666666666666 (* d (+ 0.041666666666666664 (* d 0.008333333333333333))))))))))
               (- 1.0 (Math/exp d)))]
      (+ a (Math/log em)))))

(defnative ^double share-val [si]
  (if (== si 0) 0.5 (if (== si 1) 0.9 (if (== si 2) 0.99 0.999))))

(defnative ^double omsh-val [si]
  (if (== si 0) 0.5 (if (== si 1) 0.1 (if (== si 2) 0.01 0.001))))

(defnative ^double bound-val [b s neg-inf pos-inf]
  (if (== b neg-inf) neg-inf (if (== b pos-inf) pos-inf (+ b (Math/log s)))))

(defnative ^boolean heap-better? [g1 s1 g2 s2]
  (or (> g1 g2) (and (== g1 g2) (> s1 s2))))

(defnative ^long heap-push! [ws-l ws-d id gap seq-id]
  (let [hsize (aget ws-l 0)
        ohid (aget ws-l 8)
        ohseq (aget ws-l 9)
        ohgap (aget ws-l 14)]
    (loop [i hsize]
      (if (zero? i)
        (do (aset ws-l ohid id)
            (aset ws-d ohgap gap)
            (aset ws-l ohseq seq-id)
            (aset ws-l 0 (inc hsize))
            0)
        (let [p (quot (dec i) 2)
              pg (aget ws-d (+ ohgap p))
              ps (aget ws-l (+ ohseq p))]
          (if (heap-better? gap seq-id pg ps)
            (do (aset ws-l (+ ohid i) (aget ws-l (+ ohid p)))
                (aset ws-d (+ ohgap i) pg)
                (aset ws-l (+ ohseq i) ps)
                (recur p))
            (do (aset ws-l (+ ohid i) id)
                (aset ws-d (+ ohgap i) gap)
                (aset ws-l (+ ohseq i) seq-id)
                (aset ws-l 0 (inc hsize))
                0)))))))

(defnative ^long heap-pop! [ws-l ws-d]
  (let [nsize (dec (aget ws-l 0))
        ohid (aget ws-l 8)
        ohseq (aget ws-l 9)
        ohgap (aget ws-l 14)]
    (aset ws-l 0 nsize)
    (if (zero? nsize)
      0
      (let [lid (aget ws-l (+ ohid nsize))
            lg (aget ws-d (+ ohgap nsize))
            ls (aget ws-l (+ ohseq nsize))]
        (loop [i 0]
          (let [l (+ (* 2 i) 1)]
            (if (>= l nsize)
              (do (aset ws-l (+ ohid i) lid)
                  (aset ws-d (+ ohgap i) lg)
                  (aset ws-l (+ ohseq i) ls)
                  0)
              (let [r (+ l 1)
                    best (if (and (< r nsize)
                                  (heap-better? (aget ws-d (+ ohgap r)) (aget ws-l (+ ohseq r))
                                                (aget ws-d (+ ohgap l)) (aget ws-l (+ ohseq l))))
                           r l)
                    bg (aget ws-d (+ ohgap best))
                    bs (aget ws-l (+ ohseq best))]
                (if (heap-better? bg bs lg ls)
                  (do (aset ws-l (+ ohid i) (aget ws-l (+ ohid best)))
                      (aset ws-d (+ ohgap i) bg)
                      (aset ws-l (+ ohseq i) bs)
                      (recur best))
                  (do (aset ws-l (+ ohid i) lid)
                      (aset ws-d (+ ohgap i) lg)
                      (aset ws-l (+ ohseq i) ls)
                      0))))))))))

(defnative ^long lse-anchor-nat [grp-d ws-l ws-d field]
  (let [hsize (aget ws-l 0)
        ohid (aget ws-l 8)
        ometa (aget ws-l 11)
        neg-inf (aget grp-d 1)
        pos-inf (aget grp-d 2)
        base (loop [i 0 mx neg-inf]
               (if (== i hsize)
                 mx
                 (recur (inc i) (dmax mx (aget ws-d (+ ometa (* (aget ws-l (+ ohid i)) 4) field))))))]
    (if (== base neg-inf)
      (do (aset ws-d 6 neg-inf) (aset ws-d 7 0.0) 0)
      (if (== base pos-inf)
        (do (aset ws-d 6 pos-inf) (aset ws-d 7 1.0) 0)
        (let [s (loop [i 0 acc 0.0]
                  (if (== i hsize)
                    acc
                    (recur (inc i) (+ acc (Math/exp (- (aget ws-d (+ ometa (* (aget ws-l (+ ohid i)) 4) field)) base))))))]
          (aset ws-d 6 base)
          (aset ws-d 7 s)
          0)))))

(defnative ^long copy-score-slot! [ws-l ws-d src dst]
  (let [ooth (aget ws-l 7)
        osc (aget ws-l 13)
        sb (+ osc (* src 6))
        db (+ osc (* dst 6))]
    (aset ws-l (+ ooth dst) (aget ws-l (+ ooth src)))
    (aset ws-d db (aget ws-d sb))
    (aset ws-d (+ db 1) (aget ws-d (+ sb 1)))
    (aset ws-d (+ db 2) (aget ws-d (+ sb 2)))
    (aset ws-d (+ db 3) (aget ws-d (+ sb 3)))
    (aset ws-d (+ db 4) (aget ws-d (+ sb 4)))
    (aset ws-d (+ db 5) (aget ws-d (+ sb 5)))
    0))

(defnative ^long init-ws-layout! [grp-l ws-l]
  (let [n (aget grp-l 0)
        P (aget grp-l 1)
        cap (aget grp-l 4)
        total-k (aget grp-l 5)
        o-among 18
        o-masks (+ o-among P)
        o-flags (+ o-masks n)
        o-oth (+ o-flags (* cap 3))
        o-hid (+ o-oth (* cap n))
        o-hseq (+ o-hid cap)
        o-tints (+ o-hseq cap)
        o-meta 12
        o-nt (+ o-meta (* cap 4))
        o-scores (+ o-nt (* cap P 2))
        o-hgap (+ o-scores (* cap n 6))
        o-trows (+ o-hgap cap)
        o-tgain (+ o-trows (* n 8))
        o-tshx (+ o-tgain (* 4 total-k))]
    (aset ws-l 4 o-among)
    (aset ws-l 5 o-masks)
    (aset ws-l 6 o-flags)
    (aset ws-l 7 o-oth)
    (aset ws-l 8 o-hid)
    (aset ws-l 9 o-hseq)
    (aset ws-l 10 o-tints)
    (aset ws-l 11 o-meta)
    (aset ws-l 12 o-nt)
    (aset ws-l 13 o-scores)
    (aset ws-l 14 o-hgap)
    (aset ws-l 15 o-trows)
    (aset ws-l 16 o-tgain)
    (aset ws-l 17 o-tshx)
    0))

(defnative ^long init-group-masks! [grp-l ws-l]
  (let [n (aget grp-l 0)
        o-len (+ 6 n)
        o-pidx (+ 6 (* 2 n))
        o-among (aget ws-l 4)
        o-masks (aget ws-l 5)]
    (dotimes [i n]
      (let [off (aget grp-l (+ 6 i))
            k (aget grp-l (+ o-len i))
            mk (loop [j 0 m 0]
                 (if (== j k)
                   m
                   (let [p (aget grp-l (+ o-pidx off j))]
                     (aset ws-l (+ o-among p) (inc (aget ws-l (+ o-among p))))
                     (recur (inc j) (bset m p)))))]
        (aset ws-l (+ o-masks i) mk)))
    0))

(defnative ^long weigh-item! [grp-l grp-d ws-l ws-d nid slot]
  (let [n (aget grp-l 0)
        P (aget grp-l 1)
        o-pidx (+ 6 (* 2 n))
        o-mval (+ 3 n)
        o-among (aget ws-l 4)
        o-oth (aget ws-l 7)
        o-nt (aget ws-l 12)
        o-sc (aget ws-l 13)
        item (aget ws-l (+ o-oth (* nid n) slot))
        e-each (aget grp-d (+ 3 item))
        off (aget grp-l (+ 6 item))
        k (aget grp-l (+ 6 n item))
        tn-base (+ o-nt (* nid P 2))
        ts-base (+ tn-base P)
        sc-base (+ o-sc (* (+ (* nid n) slot) 6))
        bs (double-array 4)
        ms (double-array 4)
        ov (long-array 1)]
    (dotimes [si 4]
      (let [sh (share-val si)
            omsh (omsh-val si)]
        (loop [j 0 p-al 1.0 p-mo 1.0]
          (if (== j k)
            (do (aset bs si p-al) (aset ms si p-mo))
            (let [p (aget grp-l (+ o-pidx off j))
                  m (aget grp-d (+ o-mval off j))
                  tv (aget ws-d (+ tn-base p))
                  so-far (if (zero? tv) 1.0 (/ (aget ws-d (+ ts-base p)) tv))
                  x (/ (+ omsh (* sh m)) so-far)
                  f-al (/ (+ tv x) (+ tv 1.0))
                  f-mo (if (< x 1.0)
                         (- 1.0 (/ (- 1.0 x) (+ tv (double (aget ws-l (+ o-among p))))))
                         f-al)
                  p-al' (* p-al f-al)
                  p-mo' (* p-mo f-mo)]
              (if (or (> p-al' 1.0e150) (> p-mo' 1.0e150))
                (do (aset ov 0 1) (aset bs si 0.0) (aset ms si 0.0))
                (recur (inc j) p-al' p-mo')))))))
    (if (not (zero? (aget ov 0)))
      1
      (let [b0 (* e-each (aget bs 0))
            b1 (* e-each (aget bs 1))
            b2 (* e-each (aget bs 2))
            b3 (* e-each (aget bs 3))
            ea (+ b0 b1 b2 b3)
            em (* e-each (+ (aget ms 0) (aget ms 1) (aget ms 2) (aget ms 3)))]
        (if (or (> ea 1.0e150) (> em 1.0e150)
                (and (pos? e-each) (or (< ea 1.0e-200) (< em 1.0e-200))))
          1
          (do (aset ws-d (+ sc-base 0) ea)
              (aset ws-d (+ sc-base 1) em)
              (aset ws-d (+ sc-base 2) b0)
              (aset ws-d (+ sc-base 3) b1)
              (aset ws-d (+ sc-base 4) b2)
              (aset ws-d (+ sc-base 5) b3)
              0))))))

(defnative ^long sort-node-slots! [ws-l ws-d nid n]
  (let [o-fl (aget ws-l 6)
        o-oth (aget ws-l 7)
        o-sc (aget ws-l 13)
        no (aget ws-l (+ o-fl (* nid 3) 1))
        base (* nid n)]
    (loop [i 1]
      (when (< i no)
        (let [oi (aget ws-l (+ o-oth base i))
              si (+ o-sc (* (+ base i) 6))
              al (aget ws-d (+ si 0))
              mo (aget ws-d (+ si 1))
              b0 (aget ws-d (+ si 2))
              b1 (aget ws-d (+ si 3))
              b2 (aget ws-d (+ si 4))
              b3 (aget ws-d (+ si 5))]
          (loop [j (dec i)]
            (if (and (>= j 0) (< (aget ws-d (+ o-sc (* (+ base j) 6))) al))
              (do (copy-score-slot! ws-l ws-d (+ base j) (+ base j 1))
                  (recur (dec j)))
              (let [dst (+ base j 1)
                    sd (+ o-sc (* dst 6))]
                (aset ws-l (+ o-oth dst) oi)
                (aset ws-d (+ sd 0) al)
                (aset ws-d (+ sd 1) mo)
                (aset ws-d (+ sd 2) b0)
                (aset ws-d (+ sd 3) b1)
                (aset ws-d (+ sd 4) b2)
                (aset ws-d (+ sd 5) b3)))))
        (recur (inc i))))
    0))

(defnative ^long finalize-between! [grp-l ws-l ws-d nid]
  (let [n (aget grp-l 0)
        o-masks (aget ws-l 5)
        o-fl (aget ws-l 6)
        o-oth (aget ws-l 7)
        o-meta (aget ws-l 11)
        o-sc (aget ws-l 13)
        mb (+ o-meta (* nid 4))
        fb (+ o-fl (* nid 3))
        no (aget ws-l (+ fb 1))
        base (* nid n)
        so (aget ws-d mb)
        _ (sort-node-slots! ws-l ws-d nid n)
        ones-lin (loop [i 0 s 1.0]
                   (if (>= i no) s (recur (inc i) (+ s (aget ws-d (+ o-sc (* (+ base i) 6)))))))]
    (if (> ones-lin 1.0e200)
      1
      (let [ones (Math/log ones-lin)]
        (aset ws-d (+ mb 3) ones)
        (aset ws-l fb 0)
        (if (<= no 1)
          (do (aset ws-d (+ mb 1) (+ so ones))
              (aset ws-d (+ mb 2) (+ so ones))
              0)
          (let [ov1 (loop [i 0 fmask 0 fl 1.0 ms 0.0]
                      (if (== i no)
                        (do (aset ws-d 10 fl) (aset ws-d 11 ms) 0)
                        (let [ea (aget ws-d (+ o-sc (* (+ base i) 6)))
                              im (aget ws-l (+ o-masks (aget ws-l (+ o-oth base i))))]
                          (if (zero? (bit-and fmask im))
                            (let [fl' (* fl (+ 1.0 ea))]
                              (if (> fl' 1.0e200) 1 (recur (inc i) (bit-or fmask im) fl' ms)))
                            (recur (inc i) fmask fl (+ ms ea))))))]
            (if (not (zero? ov1))
              1
              (let [lo-lin (+ (aget ws-d 10) (aget ws-d 11))
                    ov2 (loop [i 0 mp 1.0 ms 1.0]
                          (if (== i no)
                            (do (aset ws-d 10 mp) (aset ws-d 11 ms) 0)
                            (let [em (aget ws-d (+ o-sc (* (+ base i) 6) 1))
                                  mp' (* mp (+ 1.0 em))]
                              (if (> mp' 1.0e200) 1 (recur (inc i) mp' (+ ms em))))))]
                (if (not (zero? ov2))
                  1
                  (let [rem-lin (- (aget ws-d 10) (aget ws-d 11))
                        hi-lin (+ ones-lin (if (pos? rem-lin) rem-lin 0.0))]
                    (aset ws-d (+ mb 1) (+ so (Math/log lo-lin)))
                    (aset ws-d (+ mb 2) (+ so (Math/log (dmax lo-lin hi-lin))))
                    0))))))))))

(defnative ^double eval-tight-paid [grp-l ws-l ws-d nid mask]
  (if (zero? mask)
    0.0
    (let [P (aget grp-l 1)
          o-tints (aget ws-l 10)
          tn-base (+ (aget ws-l 12) (* nid P 2))
          o-tshx (aget ws-l 17)]
      (loop [p 0 acc 0.0 prod 1.0]
        (if (== p P)
          (+ acc (Math/log prod))
          (if (btest mask p)
            (let [k (double (aget ws-l (+ o-tints P p)))
                  tv (aget ws-d (+ tn-base p))
                  x (aget ws-d (+ o-tshx p))
                  prod' (* prod (/ (+ tv (* k x)) (+ tv k)))]
              (if (> prod' 1.0e100)
                (recur (inc p) (+ acc (Math/log prod')) 1.0)
                (recur (inc p) acc prod')))
            (recur (inc p) acc prod)))))))

(defnative ^long eval-tight-item! [grp-l ws-l ws-d item oi mask]
  (let [n (aget grp-l 0)
        total-k (aget grp-l 5)
        o-pidx (+ 6 (* 2 n))
        off (aget grp-l (+ 6 item))
        k (aget grp-l (+ 6 n item))
        o-trows (aget ws-l 15)
        o-tgain (aget ws-l 16)
        zero-m? (zero? mask)]
    (loop [si 0 t-sum 0.0 m-sum 0.0]
      (if (== si 4)
        (do (aset ws-d 10 t-sum) (aset ws-d 11 m-sum) 0)
        (let [goff (+ o-tgain (* si total-k) off)
              gp (if zero-m?
                   (loop [j 0 p 1.0]
                     (if (== j k) p (recur (inc j) (* p (aget ws-d (+ goff j))))))
                   (loop [j 0 p 1.0]
                     (if (== j k)
                       p
                       (if (btest mask (aget grp-l (+ o-pidx off j)))
                         (recur (inc j) p)
                         (recur (inc j) (* p (aget ws-d (+ goff j))))))))
              rb (+ o-trows (* (+ (* oi 4) si) 2))]
          (recur (inc si)
                 (+ t-sum (* gp (aget ws-d rb)))
                 (+ m-sum (* gp (aget ws-d (+ rb 1))))))))))

(defnative ^long eval-tight-mask! [grp-l grp-d ws-l ws-d nid mask]
  (let [n (aget grp-l 0)
        o-fl (aget ws-l 6)
        o-oth (aget ws-l 7)
        no (aget ws-l (+ o-fl (* nid 3) 1))
        oth-base (+ o-oth (* nid n))
        neg-inf (aget grp-d 1)
        pos-inf (aget grp-d 2)
        paid (eval-tight-paid grp-l ws-l ws-d nid mask)]
    (loop [oi 0 one 0.0 pairs 0.0 one' 0.0 pairs' 0.0 larger 0.0]
      (if (== oi no)
        (do (aset ws-d 8 (if (zero? pairs) neg-inf (+ paid (Math/log pairs))))
            (aset ws-d 9 (if (zero? larger) neg-inf (+ paid (Math/log larger))))
            0)
        (let [_ (eval-tight-item! grp-l ws-l ws-d (aget ws-l (+ oth-base oi)) oi mask)
              two (aget ws-d 10)
              many (dmax 1.0e-300 (aget ws-d 11))]
          (if (< 1.0e130 (dmax two many))
            (do (aset ws-d 8 pos-inf) (aset ws-d 9 pos-inf) 0)
            (recur (inc oi) (+ one two) (+ pairs (* one two))
                   (+ one' many) (+ pairs' (* one' many))
                   (+ larger (* many (+ pairs' larger))))))))))

(defnative ^long build-tight-tables! [grp-l grp-d ws-l ws-d nid]
  (let [n (aget grp-l 0)
        P (aget grp-l 1)
        total-k (aget grp-l 5)
        o-pidx (+ 6 (* 2 n))
        o-mval (+ 3 n)
        no (aget ws-l (+ (aget ws-l 6) (* nid 3) 1))
        oth-base (+ (aget ws-l 7) (* nid n))
        o-tints (aget ws-l 10)
        tn-base (+ (aget ws-l 12) (* nid P 2))
        ts-base (+ tn-base P)
        o-trows (aget ws-l 15)
        o-tgain (aget ws-l 16)
        o-tshx (aget ws-l 17)
        cur-x (double-array 64)]
    (dotimes [p P]
      (aset ws-l (+ o-tints p) 0)
      (aset ws-l (+ o-tints P p) 0)
      (aset ws-d (+ o-tshx p) 0.0))
    (dotimes [oi no]
      (let [item (aget ws-l (+ oth-base oi))
            off (aget grp-l (+ 6 item))
            k (aget grp-l (+ 6 n item))]
        (dotimes [j k]
          (let [p (aget grp-l (+ o-pidx off j))]
            (aset ws-l (+ o-tints p) (inc (aget ws-l (+ o-tints p))))))))
    (dotimes [oi no]
      (let [item (aget ws-l (+ oth-base oi))
            e-each (aget grp-d (+ 3 item))
            off (aget grp-l (+ 6 item))
            k (aget grp-l (+ 6 n item))]
        (dotimes [si 4]
          (let [sh (share-val si)
                omsh (omsh-val si)
                goff (+ o-tgain (* si total-k) off)
                rb (+ o-trows (* (+ (* oi 4) si) 2))]
            (loop [j 0 two e-each many e-each]
              (if (== j k)
                (do (aset ws-d rb two) (aset ws-d (+ rb 1) many))
                (let [p (aget grp-l (+ o-pidx off j))
                      m (aget grp-d (+ o-mval off j))
                      tv (aget ws-d (+ tn-base p))
                      so-far (if (zero? tv) 1.0 (/ (aget ws-d (+ ts-base p)) tv))
                      x (/ (+ omsh (* sh m)) so-far)]
                  (if (< x 1.0)
                    (do (aset ws-d (+ goff j) 1.0)
                        (when (== si 0) (aset cur-x j -1.0))
                        (when (== si 3)
                          (let [x0 (aget cur-x j)]
                            (when (>= x0 0.0)
                              (aset ws-l (+ o-tints P p) (inc (aget ws-l (+ o-tints P p))))
                              (when (> x0 (aget ws-d (+ o-tshx p))) (aset ws-d (+ o-tshx p) x0)))))
                        (recur (inc j)
                               (* two (- 1.0 (/ (- 1.0 x) (+ tv 2.0))))
                               (* many (- 1.0 (/ (- 1.0 x) (+ tv (double (aget ws-l (+ o-tints p)))))))))
                    (do (aset ws-d (+ goff j) (/ (+ tv x) (+ tv 1.0)))
                        (when (== si 0) (aset cur-x j x))
                        (when (== si 3)
                          (let [bx (dmax (aget cur-x j) x)]
                            (aset ws-l (+ o-tints P p) (inc (aget ws-l (+ o-tints P p))))
                            (when (> bx (aget ws-d (+ o-tshx p))) (aset ws-d (+ o-tshx p) bx))))
                        (recur (inc j) two many))))))))))
    0))

(defnative ^long tighten-node! [grp-l grp-d ws-l ws-d nid]
  (let [P (aget grp-l 1)
        neg-inf (aget grp-d 1)
        pos-inf (aget grp-d 2)
        fb (+ (aget ws-l 6) (* nid 3))
        o-tints (aget ws-l 10)
        mb (+ (aget ws-l 11) (* nid 4))
        tn-base (+ (aget ws-l 12) (* nid P 2))
        ts-base (+ tn-base P)
        _ (build-tight-tables! grp-l grp-d ws-l ws-d nid)
        masks2 (long-array 2)
        _ (loop [p 0 sm 0 bm 0]
            (if (== p P)
              (do (aset masks2 0 sm) (aset masks2 1 bm) 0)
              (if (> (aget ws-l (+ o-tints P p)) 1)
                (let [sm' (bset sm p)
                      tv (aget ws-d (+ tn-base p))
                      bm' (if (and (pos? tv) (< (aget ws-d (+ ts-base p)) tv)) (bset bm p) bm)]
                  (recur (inc p) sm' bm'))
                (recur (inc p) sm bm))))
        shared-mask (aget masks2 0)
        badly-mask (aget masks2 1)
        _ (eval-tight-mask! grp-l grp-d ws-l ws-d nid 0)
        p0 (aget ws-d 8)
        l0 (aget ws-d 9)
        _ (if (zero? badly-mask) 0 (eval-tight-mask! grp-l grp-d ws-l ws-d nid badly-mask))
        pb (if (zero? badly-mask) p0 (aget ws-d 8))
        lb (if (zero? badly-mask) l0 (aget ws-d 9))
        _ (if (or (zero? shared-mask) (== shared-mask badly-mask))
            0
            (eval-tight-mask! grp-l grp-d ws-l ws-d nid shared-mask))
        ps (if (zero? shared-mask) p0 (if (== shared-mask badly-mask) pb (aget ws-d 8)))
        ls (if (zero? shared-mask) l0 (if (== shared-mask badly-mask) lb (aget ws-d 9)))
        mp (dmin p0 (dmin pb ps))
        ml (dmin l0 (dmin lb ls))
        ones (aget ws-d (+ mb 3))
        mx (dmax ones (dmax mp ml))
        bound (if (== mx pos-inf)
                pos-inf
                (+ mx (Math/log (+ (Math/exp (- ones mx))
                                   (if (== mp neg-inf) 0.0 (Math/exp (- mp mx)))
                                   (if (== ml neg-inf) 0.0 (Math/exp (- ml mx)))))))]
    (aset ws-l fb 1)
    (aset ws-d (+ mb 2) (dmax (aget ws-d (+ mb 1)) (dmin (aget ws-d (+ mb 2)) (+ (aget ws-d mb) bound))))
    0))

(defnative ^long populate-child-node! [grp-l grp-d ws-l ws-d wid cid]
  (let [n (aget grp-l 0)
        P (aget grp-l 1)
        o-pidx (+ 6 (* 2 n))
        o-mval (+ 3 n)
        neg-inf (aget grp-d 1)
        si (- cid (aget ws-l 1))
        o-masks (aget ws-l 5)
        o-fl (aget ws-l 6)
        o-oth (aget ws-l 7)
        o-meta (aget ws-l 11)
        o-nt (aget ws-l 12)
        o-sc (aget ws-l 13)
        w-no (aget ws-l (+ o-fl (* wid 3) 1))
        w-so (aget ws-d (+ o-meta (* wid 4)))
        w-tn (+ o-nt (* wid P 2))
        w-oth (* wid n)
        first-item (aget ws-l (+ o-oth w-oth))
        im (aget ws-l (+ o-masks first-item))
        f-off (aget grp-l (+ 6 first-item))
        f-k (aget grp-l (+ 6 n first-item))
        lin-b (aget ws-d (+ o-sc (* w-oth 6) 2 si))
        nats (if (zero? lin-b) neg-inf (Math/log lin-b))
        c-tn (+ o-nt (* cid P 2))
        c-ts (+ c-tn P)
        c-oth (* cid n)
        cm (+ o-meta (* cid 4))
        cf (+ o-fl (* cid 3))
        sh (share-val si)
        omsh (omsh-val si)
        p2 (* P 2)]
    (dotimes [q p2]
      (aset ws-d (+ c-tn q) (aget ws-d (+ w-tn q))))
    (dotimes [j f-k]
      (let [p (aget grp-l (+ o-pidx f-off j))
            m (aget grp-d (+ o-mval f-off j))]
        (aset ws-d (+ c-tn p) (+ 1.0 (aget ws-d (+ c-tn p))))
        (aset ws-d (+ c-ts p) (+ (aget ws-d (+ c-ts p)) omsh (* sh m)))))
    (aset ws-d cm (+ w-so nats))
    (aset ws-l (+ cf 1) (dec w-no))
    (loop [j 1]
      (when (< j w-no)
        (let [oi (aget ws-l (+ o-oth w-oth j))
              dst-slot (dec j)]
          (if (zero? (bit-and im (aget ws-l (+ o-masks oi))))
            (copy-score-slot! ws-l ws-d (+ w-oth j) (+ c-oth dst-slot))
            (do (aset ws-l (+ o-oth c-oth dst-slot) oi)
                (when (not (zero? (weigh-item! grp-l grp-d ws-l ws-d cid dst-slot)))
                  (aset ws-l 3 1)))))
        (recur (inc j))))
    (when (not (zero? (finalize-between! grp-l ws-l ws-d cid)))
      (aset ws-l 3 1))
    0))

(defnative ^long refresh-anchor! [grp-d ws-l ws-d field need?]
  (when need?
    (let [_ (lse-anchor-nat grp-d ws-l ws-d field)
          idx (if (== field 1) 0 2)]
      (aset ws-d idx (aget ws-d 6))
      (aset ws-d (+ idx 1) (aget ws-d 7))))
  0)

(defnative ^long init-root-heap! [grp-l grp-d ws-l ws-d]
  (let [n (aget grp-l 0)
        sure? (not (zero? (aget grp-l 2)))
        neg-inf (aget grp-d 1)
        o-fl (aget ws-l 6)
        o-oth (aget ws-l 7)
        o-meta (aget ws-l 11)]
    (aset ws-d o-meta 0.0)
    (aset ws-l (+ o-fl 1) n)
    (dotimes [i n]
      (aset ws-l (+ o-oth i) i)
      (when (not (zero? (weigh-item! grp-l grp-d ws-l ws-d 0 i)))
        (aset ws-l 3 1)))
    (if (not (zero? (aget ws-l 3)))
      -1
      (do
        (if sure?
          (do (aset ws-l 1 1)
              (dotimes [si 4]
                (let [cid (+ 1 si)
                      cm (+ o-meta (* cid 4))
                      cf (+ o-fl (* cid 3))
                      _ (populate-child-node! grp-l grp-d ws-l ws-d 0 cid)
                      g (less-nat (aget ws-d (+ cm 2)) (aget ws-d (+ cm 1)) neg-inf)]
                  (aset ws-l (+ cf 2) si)
                  (heap-push! ws-l ws-d cid g si)))
              (aset ws-l 1 5)
              (aset ws-l 2 4))
          (do (when (not (zero? (finalize-between! grp-l ws-l ws-d 0)))
                (aset ws-l 3 1))
              (aset ws-l (+ o-fl 2) 0)
              (let [g (less-nat (aget ws-d (+ o-meta 2)) (aget ws-d (+ o-meta 1)) neg-inf)]
                (heap-push! ws-l ws-d 0 g 0))
              (aset ws-l 1 1)
              (aset ws-l 2 1)))
        (if (not (zero? (aget ws-l 3)))
          -1
          (do (refresh-anchor! grp-d ws-l ws-d 1 true)
              (refresh-anchor! grp-d ws-l ws-d 2 true)
              0))))))

(defnative ^long tighten-step! [grp-l grp-d ws-l ws-d wid]
  (let [neg-inf (aget grp-d 1)
        pos-inf (aget grp-d 2)
        nseq (aget ws-l 2)
        wf (+ (aget ws-l 6) (* wid 3))
        wm (+ (aget ws-l 11) (* wid 4))
        w-lo (aget ws-d (+ wm 1))
        w-hi (aget ws-d (+ wm 2))
        blo (aget ws-d 0)
        slo (aget ws-d 1)
        bhi (aget ws-d 2)
        shi (aget ws-d 3)
        _ (heap-pop! ws-l ws-d)
        _ (tighten-node! grp-l grp-d ws-l ws-d wid)
        cl (aget ws-d (+ wm 1))
        ch (aget ws-d (+ wm 2))
        g (less-nat ch cl neg-inf)
        _ (aset ws-l (+ wf 2) nseq)
        _ (aset ws-l 2 (inc nseq))
        _ (heap-push! ws-l ws-d wid g nseq)
        rl? (or (== blo neg-inf) (== blo pos-inf) (> cl blo) (> (- w-lo blo) -2.0))
        rh? (or (== bhi neg-inf) (== bhi pos-inf) (> ch bhi) (> (- w-hi bhi) -2.0))
        slo1 (if rl? 0.0 (+ (- slo (Math/exp (- w-lo blo))) (Math/exp (- cl blo))))
        shi1 (if rh? 0.0 (+ (- shi (Math/exp (- w-hi bhi))) (Math/exp (- ch bhi))))]
    (aset ws-d 1 slo1)
    (aset ws-d 3 shi1)
    (refresh-anchor! grp-d ws-l ws-d 1 (or rl? (< slo1 0.25)))
    (refresh-anchor! grp-d ws-l ws-d 2 (or rh? (< shi1 0.25)))
    0))

(defnative ^long shift-parent-node! [grp-l ws-l ws-d wid]
  (let [n (aget grp-l 0)
        wf (+ (aget ws-l 6) (* wid 3))
        w-no (aget ws-l (+ wf 1))
        w-oth (* wid n)]
    (loop [j 1]
      (when (< j w-no)
        (copy-score-slot! ws-l ws-d (+ w-oth j) (+ w-oth (dec j)))
        (recur (inc j))))
    (aset ws-l (+ wf 1) (dec w-no))
    (when (not (zero? (finalize-between! grp-l ws-l ws-d wid)))
      (aset ws-l 3 1))
    0))

(defnative ^long push-branch-children! [grp-d ws-l ws-d wid]
  (let [neg-inf (aget grp-d 1)
        pos-inf (aget grp-d 2)
        nslot (aget ws-l 1)
        nseq (aget ws-l 2)
        o-fl (aget ws-l 6)
        o-meta (aget ws-l 11)
        w-lo (aget ws-d 10)
        w-hi (aget ws-d 11)
        blo (aget ws-d 0)
        slo (aget ws-d 1)
        bhi (aget ws-d 2)
        shi (aget ws-d 3)
        c-acc (double-array 2)
        c-flg (long-array 2)
        rl0 (if (or (== blo neg-inf) (== blo pos-inf) (> (- w-lo blo) -2.0)) 1 0)
        rh0 (if (or (== bhi neg-inf) (== bhi pos-inf) (> (- w-hi bhi) -2.0)) 1 0)]
    (aset c-acc 0 (if (zero? rl0) (- slo (Math/exp (- w-lo blo))) 0.0))
    (aset c-acc 1 (if (zero? rh0) (- shi (Math/exp (- w-hi bhi))) 0.0))
    (aset c-flg 0 rl0)
    (aset c-flg 1 rh0)
    (dotimes [ci 5]
      (let [cid (if (zero? ci) wid (+ nslot (dec ci)))
            cm (+ o-meta (* cid 4))
            cf (+ o-fl (* cid 3))
            sid (+ nseq ci)
            cl (aget ws-d (+ cm 1))
            ch (aget ws-d (+ cm 2))
            g (less-nat ch cl neg-inf)]
        (aset ws-l (+ cf 2) sid)
        (when (zero? (aget c-flg 0))
          (if (> cl blo)
            (do (aset c-flg 0 1) 0)
            (do (aset c-acc 0 (+ (aget c-acc 0) (Math/exp (- cl blo)))) 0)))
        (when (zero? (aget c-flg 1))
          (if (> ch bhi)
            (do (aset c-flg 1 1) 0)
            (do (aset c-acc 1 (+ (aget c-acc 1) (Math/exp (- ch bhi)))) 0)))
        (heap-push! ws-l ws-d cid g sid)))
    (aset ws-l 1 (+ nslot 4))
    (aset ws-l 2 (+ nseq 5))
    (let [slo1 (aget c-acc 0)
          shi1 (aget c-acc 1)]
      (aset ws-d 1 slo1)
      (aset ws-d 3 shi1)
      (refresh-anchor! grp-d ws-l ws-d 1 (or (not (zero? (aget c-flg 0))) (< slo1 0.25)))
      (refresh-anchor! grp-d ws-l ws-d 2 (or (not (zero? (aget c-flg 1))) (< shi1 0.25)))
      1)))

(defnative ^long branch-step! [grp-l grp-d ws-l ws-d wid]
  (let [cap (aget grp-l 4)
        nslot (aget ws-l 1)]
    (if (> (+ nslot 4) cap)
      0
      (let [wm (+ (aget ws-l 11) (* wid 4))
            w-lo (aget ws-d (+ wm 1))
            w-hi (aget ws-d (+ wm 2))]
        (heap-pop! ws-l ws-d)
        (dotimes [si 4]
          (populate-child-node! grp-l grp-d ws-l ws-d wid (+ nslot si)))
        (shift-parent-node! grp-l ws-l ws-d wid)
        (if (not (zero? (aget ws-l 3)))
          -1
          (do (aset ws-d 10 w-lo)
              (aset ws-d 11 w-hi)
              (push-branch-children! grp-d ws-l ws-d wid)))))))

(defn- of-group-native
  "Native-compiled linear-space branch-and-bound solver for `of-group` (`1 <= n <= 64`, `1 <= P <= 60`).
  Returns 1 on success (result in `out[0..1]`), 0 if `cap` was too small, -1 on linear range overflow."
  ^long [^longs grp-l ^doubles grp-d ^doubles out]
  (native [^longs grp-l ^doubles grp-d ^doubles out]
    (let [n (aget grp-l 0)
          P (aget grp-l 1)
          most (aget grp-l 3)
          cap (aget grp-l 4)
          total-k (aget grp-l 5)
          rounding (aget grp-d 0)
          neg-inf (aget grp-d 1)
          pos-inf (aget grp-d 2)
          ws-l (long-array (+ 18 (* 3 P) n (* cap (+ n 5))))
          ws-d (double-array (+ 12 (* cap (+ 5 (* 2 P) (* 6 n))) (* n 8) (* 4 total-k) P))
          _ (init-ws-layout! grp-l ws-l)
          _ (init-group-masks! grp-l ws-l)]
      (if (not (zero? (init-root-heap! grp-l grp-d ws-l ws-d)))
        -1
        (let [o-fl (aget ws-l 6)
              o-hid (aget ws-l 8)]
          (loop [lo neg-inf hi pos-inf left most]
            (let [lo (dmax lo (bound-val (aget ws-d 0) (aget ws-d 1) neg-inf pos-inf))
                  hi (dmax lo (dmin hi (bound-val (aget ws-d 2) (aget ws-d 3) neg-inf pos-inf)))]
              (if (or (<= (- hi lo) rounding) (<= left 0) (zero? (aget ws-l 0)))
                (do (aset out 0 lo) (aset out 1 (- hi lo)) 1)
                (let [wid (aget ws-l o-hid)
                      wf (+ o-fl (* wid 3))
                      w-no (aget ws-l (+ wf 1))]
                  (if (<= w-no 1)
                    (do (refresh-anchor! grp-d ws-l ws-d 1 true)
                        (refresh-anchor! grp-d ws-l ws-d 2 true)
                        (let [lo' (dmax lo (bound-val (aget ws-d 0) (aget ws-d 1) neg-inf pos-inf))
                              hi' (dmax lo' (dmin hi (bound-val (aget ws-d 2) (aget ws-d 3) neg-inf pos-inf)))]
                          (aset out 0 lo') (aset out 1 (- hi' lo')) 1))
                    (if (zero? (aget ws-l wf))
                      (do (tighten-step! grp-l grp-d ws-l ws-d wid)
                          (recur lo hi (- left (lmax 1 w-no))))
                      (let [rc (branch-step! grp-l grp-d ws-l ws-d wid)]
                        (if (== rc 1)
                          (recur lo hi (- left (* 4 (lmax 1 w-no))))
                          rc)))))))))))))

(defn- run-group-native
  "Runs `of-group-native` starting with a compact pool and growing only if needed. Returns `[lo err]` or `nil` on overflow."
  [^longs grp-l ^doubles grp-d ^doubles out ^long init-cap]
  (let [most (aget grp-l 3)
        max-cap (+ 10 (* 4 (+ 1 (quot (max 0 most) 4))))]
    (loop [cap (min max-cap (if (pos? init-cap) init-cap 64))]
      (aset grp-l 4 cap)
      (let [rc (of-group-native grp-l grp-d out)]
        (cond
          (== rc 1) (do (aset out 2 (double cap)) [(aget out 0) (aget out 1)])
          (== rc 0) (when (< cap max-cap) (recur (min max-cap (* cap 4))))
          :else nil)))))

(defn- pack-group
  "Packs a group of `{:prior :more}` into flat `[grp-l grp-d]` primitive arrays for `of-group-native`."
  [group p->i sure? ^double rounding ^long most]
  (let [n (count group)
        P (count p->i)
        total-k (long (reduce (fn [^long tot one] (+ tot (count (:more one)))) 0 group))
        grp-l (long-array (+ 6 (* 2 n) total-k))
        grp-d (double-array (+ 3 n total-k))
        o-len (+ 6 n)
        o-pidx (+ 6 (* 2 n))
        o-mval (+ 3 n)]
    (aset grp-l 0 n)
    (aset grp-l 1 P)
    (aset grp-l 2 (if sure? 1 0))
    (aset grp-l 3 most)
    (aset grp-l 5 total-k)
    (aset grp-d 0 rounding)
    (aset grp-d 1 ##-Inf)
    (aset grp-d 2 ##Inf)
    (loop [i 0 tot 0]
      (when (< i n)
        (let [{:keys [prior more]} (nth group i)
              k (count more)]
          (aset grp-l (+ 6 i) tot)
          (aset grp-l (+ o-len i) k)
          (aset grp-d (+ 3 i) (* (double prior) 0.25))
          (reduce-kv (fn [j at mv]
                       (aset grp-l (+ o-pidx tot (long j)) (long (get p->i at)))
                       (aset grp-d (+ o-mval tot (long j)) (double mv))
                       (inc (long j)))
                     0 more)
          (recur (inc i) (+ tot k)))))
    [grp-l grp-d]))

(defn- share-log-sums
  "Per-share log weights `[b0 b1 b2 b3]` for one candidate `{:prior :more}`."
  [{:keys [prior more]}]
  (let [each (- (Math/log (double prior)) log-n-shares)
        s0 (aget shares-arr 0) o0 (aget one-minus-shares-arr 0)
        s1 (aget shares-arr 1) o1 (aget one-minus-shares-arr 1)
        s2 (aget shares-arr 2) o2 (aget one-minus-shares-arr 2)
        s3 (aget shares-arr 3) o3 (aget one-minus-shares-arr 3)]
    (reduce-kv (fn [[^double a0 ^double a1 ^double a2 ^double a3] _ mv]
                 (let [m (double mv)]
                   [(+ a0 (Math/log (+ o0 (* s0 m))))
                    (+ a1 (Math/log (+ o1 (* s1 m))))
                    (+ a2 (Math/log (+ o2 (* s2 m))))
                    (+ a3 (Math/log (+ o3 (* s3 m))))]))
               [each each each each] more)))

(defn- single-alone-log ^double [one]
  (let [[^double b0 ^double b1 ^double b2 ^double b3] (share-log-sums one)
        mx (max b0 b1 b2 b3)]
    (if (= mx ##-Inf)
      ##-Inf
      (+ mx (Math/log (+ (Math/exp (- b0 mx)) (Math/exp (- b1 mx)) (Math/exp (- b2 mx)) (Math/exp (- b3 mx))))))))

(defn- single-saved-diff
  "Exact `(- (or-none (single-alone-log one)) (or-none (single-alone-log (update one :more dissoc-now))))`
  in a single pass over `(:more one)` with zero map allocation."
  ^double [{:keys [prior more]} now]
  (let [each (- (Math/log (double prior)) log-n-shares)
        s0 (aget shares-arr 0) o0 (aget one-minus-shares-arr 0)
        s1 (aget shares-arr 1) o1 (aget one-minus-shares-arr 1)
        s2 (aget shares-arr 2) o2 (aget one-minus-shares-arr 2)
        s3 (aget shares-arr 3) o3 (aget one-minus-shares-arr 3)
        [^double a0 ^double a1 ^double a2 ^double a3
         ^double b0 ^double b1 ^double b2 ^double b3]
        (reduce-kv (fn [[^double a0 ^double a1 ^double a2 ^double a3
                         ^double b0 ^double b1 ^double b2 ^double b3] k mv]
                     (let [m (double mv)
                           d0 (Math/log (+ o0 (* s0 m)))
                           d1 (Math/log (+ o1 (* s1 m)))
                           d2 (Math/log (+ o2 (* s2 m)))
                           d3 (Math/log (+ o3 (* s3 m)))]
                       (if (contains? now k)
                         [(+ a0 d0) (+ a1 d1) (+ a2 d2) (+ a3 d3) b0 b1 b2 b3]
                         [(+ a0 d0) (+ a1 d1) (+ a2 d2) (+ a3 d3)
                          (+ b0 d0) (+ b1 d1) (+ b2 d2) (+ b3 d3)])))
                   [each each each each each each each each] more)
        mx-a (max a0 a1 a2 a3)
        al-a (if (= mx-a ##-Inf)
               ##-Inf
               (+ mx-a (Math/log (+ (Math/exp (- a0 mx-a)) (Math/exp (- a1 mx-a)) (Math/exp (- a2 mx-a)) (Math/exp (- a3 mx-a))))))
        mx-b (max b0 b1 b2 b3)
        al-b (if (= mx-b ##-Inf)
               ##-Inf
               (+ mx-b (Math/log (+ (Math/exp (- b0 mx-b)) (Math/exp (- b1 mx-b)) (Math/exp (- b2 mx-b)) (Math/exp (- b3 mx-b))))))]
    (- (or-none al-a) (or-none al-b))))

(defonce ^:private of-group-cache (atom {}))
(defonce ^:private saved-cache (atom {}))
(defonce ^:private tells-cache (atom {}))

(defn- of-group-fallback [group sure? budget]
  (let [among (frequencies (mapcat (comp keys :more) group))
        each (map #(weighed {} among %) group)]
    (summed among (if sure? (rest (closer among {:so 0.0 :told {} :others each})) [(between 0.0 {} each)]) budget)))

(defn- of-group
  "A group that has places in common: [nats left-out]. If it is for `sure` that the
  first one lies there, only the sets with it count."
  [group sure? {:keys [rounding most] :as budget}]
  (let [group (if (vector? group) group (vec group))
        n (count group)]
    (if (= n 1)
      (let [al (single-alone-log (nth group 0))]
        [(if sure? al (or-none al)) 0.0])
      (let [gk [group (boolean sure?) budget]]
        (if-let [hit (get @of-group-cache gk)]
          hit
          (let [p->i (reduce (fn [m {:keys [more]}]
                               (reduce-kv (fn [m at _] (if (contains? m at) m (assoc m at (count m)))) m more))
                             {} group)
                P (count p->i)
                res (if (or (zero? P) (> P 60) (> n 64))
                      (of-group-fallback group sure? budget)
                      (let [[grp-l grp-d] (pack-group group p->i (boolean sure?) (double rounding) (long most))
                            out (double-array 3)]
                        (or (run-group-native grp-l grp-d out 0)
                            (of-group-fallback group sure? budget))))]
            (swap! of-group-cache (fn [m] (assoc (if (> (count m) 4096) {} m) gk res)))
            res))))))

(defn- together "What some make of it that have nothing to do with each other: [nats left-out]." [sums] [(reduce + 0.0 (map first sums)) (reduce + 0.0 (map second sums))])

(defn explained
  "How much less surprising it is what is shown if any of these may lie there: [nats
  left-out], see above."
  ([these] (explained these (:price close-enough)))
  ([these budget] (let [groups (apart these) budget (update budget :rounding / (max 1 (count groups)))] (together (map #(of-group % false budget) groups)))))

(declare connected-to)

(defn- more-hits-now? [m now]
  (if (< (count now) (count m))
    (reduce (fn [_ k] (if (contains? m k) (reduced true) false)) false now)
    (reduce-kv (fn [_ k _] (if (contains? now k) (reduced true) false)) false m)))

(defn- saved-multi [tv now budget]
  (let [n (count tv)
        ck-full [tv now budget]]
    (if-let [hit (get @saved-cache ck-full)]
      hit
      (let [seed-idxs (loop [i 0 acc (transient [])]
                        (if (== i n)
                          (persistent! acc)
                          (recur (inc i) (if (more-hits-now? (:more (nth tv i)) now) (conj! acc i) acc))))]
        (if (empty? seed-idxs)
          [0.0 0.0]
          (let [all-seeds? (== (count seed-idxs) n)
                conn-idxs (if all-seeds? nil (connected-to tv seed-idxs))]
            (if (and (not all-seeds?) (== 1 (count conn-idxs)))
              [(single-saved-diff (nth tv (nth conn-idxs 0)) now) 0.0]
              (let [sub (if (or all-seeds? (== (count conn-idxs) n)) tv (mapv #(nth tv %) conn-idxs))
                    same-sub? (identical? sub tv)
                    ck-sub (if same-sub? ck-full [sub now budget])
                    res (or (when-not same-sub? (get @saved-cache ck-sub))
                            (let [[all out] (explained sub budget)
                                  [before out'] (explained (mapv (fn [one] (update one :more #(reduce dissoc % now))) sub) budget)]
                              [(- (double all) (double before)) (+ (double out) (double out'))]))]
                (swap! saved-cache (fn [m]
                                     (let [m (if (> (count m) 4096) {} m)]
                                       (if same-sub? (assoc m ck-full res) (assoc m ck-full res ck-sub res)))))
                res))))))))

(defn saved
  "How much less surprising the places `now` are, that are shown after all others, if
  any of these may lie there: [nats left-out]. Those that have none of them make no
  difference, nor does what those do that have nothing in common with one that has."
  ([these now] (saved these now (:price close-enough)))
  ([these now budget]
   (let [tv (if (vector? these) these (vec these))
         n (count tv)]
     (if (or (zero? n) (empty? now))
       [0.0 0.0]
       (let [now (if (set? now) now (set now))]
         (if (== n 1)
           (let [one (nth tv 0)]
             (if (more-hits-now? (:more one) now) [(single-saved-diff one now) 0.0] [0.0 0.0]))
           (saved-multi tv now budget)))))))

(defn- connected-to
  "Indices in `these` belonging to the connected component containing `seed-idxs` (by shared `:more` keys)."
  [these seed-idxs]
  (let [n (count these)
        by-place (loop [i 0 m {}]
                   (if (= i n)
                     m
                     (recur (inc i)
                            (reduce-kv (fn [acc at _] (update acc at (fnil conj []) i))
                                       m (:more (nth these i))))))]
    (loop [queue seed-idxs seen (set seed-idxs) visited-p #{}]
      (if (empty? queue)
        (vec (sort seen))
        (let [idx (peek queue)
              q' (pop queue)
              [q2 s2 vp2] (reduce-kv (fn [[q s vp] at _]
                                       (if (contains? vp at)
                                         [q s vp]
                                         (let [vp' (conj vp at)]
                                           (reduce (fn [[q s vp] nb]
                                                     (if (contains? s nb)
                                                       [q s vp]
                                                       [(conj q nb) (conj s nb) vp]))
                                                   [q s vp'] (get by-place at)))))
                                     [q' seen visited-p] (:more (nth these idx)))]
          (recur q2 s2 vp2))))))

(defn- tells-fallback [conn at local-has budget]
  (let [conn-none (reduce (fn [g j] (assoc-in g [j :more at] 0.0)) conn local-has)
        a0 (double (first (of-group conn-none false budget)))
        seen-d (volatile! {})
        diffs (mapv (fn [j]
                      (let [item (nth conn j)]
                        (or (get @seen-d item)
                            (let [ai (double (first (of-group (assoc-in conn-none [j :more at] 1.0) false budget)))
                                  d (max 0.0 (Math/expm1 (- ai a0)))]
                              (vswap! seen-d assoc item d)
                              d))))
                    local-has)
        all (+ 1.0 (double (reduce + 0.0 diffs)))]
    (mapv #(/ (double %) all) diffs)))

(defn- tells-native [conn p->i at local-has {:keys [rounding most]}]
  (let [nc (count conn)
        at-p (long (get p->i at))
        [grp-l grp-d] (pack-group conn p->i false (double rounding) (long most))
        o-pidx (+ 6 (* 2 nc))
        o-mval (+ 3 nc)
        at-slots (mapv (fn [j]
                         (let [off (aget grp-l (+ 6 (long j)))
                               pos (loop [t 0]
                                     (if (== (aget grp-l (+ o-pidx off t)) at-p)
                                       (+ off t)
                                       (recur (inc t))))]
                           (aset grp-d (+ o-mval pos) 0.0)
                           pos))
                       local-has)
        out (double-array 3)]
    (when-let [r0 (run-group-native grp-l grp-d out 0)]
      (let [a0 (double (first r0))
            used-cap (long (aget out 2))
            seen-d (volatile! {})
            diffs (mapv (fn [j pos]
                          (let [item (nth conn j)]
                            (if-let [d (get @seen-d item)]
                              d
                              (do
                                (aset grp-d (+ o-mval (long pos)) 1.0)
                                (let [ri (run-group-native grp-l grp-d out used-cap)]
                                  (aset grp-d (+ o-mval (long pos)) 0.0)
                                  (if ri
                                    (let [d (max 0.0 (Math/expm1 (- (double (first ri)) a0)))]
                                      (vswap! seen-d assoc item d)
                                      d)
                                    ::overflow))))))
                        local-has at-slots)]
        (when-not (some #(= ::overflow %) diffs)
          (let [all (+ 1.0 (double (reduce + 0.0 diffs)))]
            (mapv #(/ (double %) all) diffs)))))))

(defn- tells-ratios [conn at local-has budget]
  (let [ck [conn at local-has budget]]
    (or (get @tells-cache ck)
        (let [p->i (reduce (fn [m {:keys [more]}]
                             (reduce-kv (fn [m p _] (if (contains? m p) m (assoc m p (count m)))) m more))
                           {} conn)
              P (count p->i)
              rs (if (or (zero? P) (> P 60) (> (count conn) 64))
                   (tells-fallback conn at local-has budget)
                   (or (tells-native conn p->i at local-has budget)
                       (tells-fallback conn at local-has budget)))]
          (swap! tells-cache (fn [m] (assoc (if (> (count m) 4096) {} m) ck rs)))
          rs))))

(defn tells
  "How much of what the place `at` shows next is told by each of `these` that has it, if any of them may
  lie there by what all other places show: [so-much ..]. The rest is told by none of them. Of several
  that lie there each tells it as often as the others."
  ([these at] (tells these at {:rounding 1.0e-4 :most 2000}))
  ([these at budget]
   (let [these (if (vector? these) these (vec these))
         n (count these)
         has (filterv #(contains? (:more (nth these %)) at) (range n))]
     (if (empty? has)
       (vec (repeat n 0.0))
       (let [conn-idxs (connected-to these has)]
         (if (== 1 (count conn-idxs))
           (let [idx (nth has 0)
                 item (nth these idx)
                 a0 (or-none (single-alone-log (assoc-in item [:more at] 0.0)))
                 a1 (or-none (single-alone-log (assoc-in item [:more at] 1.0)))
                 d (max 0.0 (Math/expm1 (- a1 a0)))]
             (assoc (vec (repeat n 0.0)) idx (/ d (+ 1.0 d))))
           (let [conn (mapv #(nth these %) conn-idxs)
                 idx->local (into {} (map-indexed (fn [li oi] [oi li]) conn-idxs))
                 ratios (tells-ratios conn at (mapv idx->local has) budget)]
             (reduce (fn [told [i r]] (assoc told i r))
                     (vec (repeat n 0.0))
                     (map vector has ratios)))))))))

(defn alone
  "How likely one lies there against that it does not if there are no others, which is
  told up to e^690, and how much of it holds then: [odds share]."
  [one]
  (let [[^double b0 ^double b1 ^double b2 ^double b3] (share-log-sums one)
        mx (max b0 b1 b2 b3)
        e0 (Math/exp (- b0 mx))
        e1 (Math/exp (- b1 mx))
        e2 (Math/exp (- b2 mx))
        e3 (Math/exp (- b3 mx))
        sum (+ e0 e1 e2 e3)
        sh (/ (+ (* e0 (aget shares-arr 0)) (* e1 (aget shares-arr 1))
                 (* e2 (aget shares-arr 2)) (* e3 (aget shares-arr 3)))
              sum)]
    [(Math/exp (min 690.0 (+ mx (Math/log sum)))) sh]))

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
