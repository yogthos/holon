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
      (let [cur-lo (if (= blo ##-Inf) ##-Inf (+ blo (Math/log slo)))
            cur-hi (if (= bhi ##-Inf) ##-Inf (+ bhi (Math/log shi)))
            lo (max (double lo) cur-lo)
            hi (max lo (min (double hi) cur-hi))]
        (if (or (<= (- hi lo) rounding) (<= left 0))
          [lo (- hi lo)]
          (let [[_ _ {:keys [others tight?] :as widest} :as top] (first open)]
            (if (<= (count others) 1)
              (let [[blo' slo'] (lse-anchor open :lo)
                    [bhi' shi'] (lse-anchor open :hi)
                    lo' (max lo (if (= blo' ##-Inf) ##-Inf (+ (double blo') (Math/log (double slo')))))
                    hi' (max lo' (min hi (if (= bhi' ##-Inf) ##-Inf (+ (double bhi') (Math/log (double shi'))))))]
                [lo' (- hi' lo')])
              (let [open' (disj open top)
                    added (if tight? (closer among widest) [(tighter widest)])
                    w-lo (double (:lo widest))
                    w-hi (double (:hi widest))
                    rl-init (or (= blo ##-Inf) (> (- w-lo blo) -2.0))
                    rh-init (or (= bhi ##-Inf) (> (- w-hi bhi) -2.0))
                    [open2 next-id2 slo2 shi2 re-lo? re-hi?]
                    (reduce (fn [[s id ^double sl ^double sh rl? rh?] c]
                              (let [cl (double (:lo c))
                                    ch (double (:hi c))
                                    rl? (or rl? (> cl blo))
                                    rh? (or rh? (> ch bhi))
                                    sl' (if rl? sl (+ sl (Math/exp (- cl blo))))
                                    sh' (if rh? sh (+ sh (Math/exp (- ch bhi))))]
                                [(conj s [(- (gap-of c)) (- (long id)) c]) (inc (long id)) sl' sh' rl? rh?]))
                            [open' next-id
                             (if rl-init 0.0 (- slo (Math/exp (- w-lo blo))))
                             (if rh-init 0.0 (- shi (Math/exp (- w-hi bhi))))
                             rl-init rh-init]
                            added)
                    [blo' slo'] (if (or re-lo? (< (double slo2) 0.25))
                                  (lse-anchor open2 :lo)
                                  [blo slo2])
                    [bhi' shi'] (if (or re-hi? (< (double shi2) 0.25))
                                  (lse-anchor open2 :hi)
                                  [bhi shi2])]
                (recur open2 (long next-id2) (double blo') (double slo') (double bhi') (double shi')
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

(defnative ^boolean heap-better? [g1 s1 g2 s2]
  (or (> g1 g2) (and (== g1 g2) (> s1 s2))))

(defnative ^long heap-push! [hsize id gap seq-id heap-id heap-gap heap-seq]
  (loop [i hsize]
    (if (zero? i)
      (do (aset heap-id 0 id)
          (aset heap-gap 0 gap)
          (aset heap-seq 0 seq-id)
          (inc hsize))
      (let [p (quot (dec i) 2)
            pg (aget heap-gap p)
            ps (aget heap-seq p)]
        (if (heap-better? gap seq-id pg ps)
          (do (aset heap-id i (aget heap-id p))
              (aset heap-gap i pg)
              (aset heap-seq i ps)
              (recur p))
          (do (aset heap-id i id)
              (aset heap-gap i gap)
              (aset heap-seq i seq-id)
              (inc hsize)))))))

(defnative ^long heap-pop! [hsize heap-id heap-gap heap-seq]
  (let [nsize (dec hsize)]
    (if (zero? nsize)
      0
      (let [lid (aget heap-id nsize)
            lg (aget heap-gap nsize)
            ls (aget heap-seq nsize)]
        (loop [i 0]
          (let [l (+ (* 2 i) 1)]
            (if (>= l nsize)
              (do (aset heap-id i lid)
                  (aset heap-gap i lg)
                  (aset heap-seq i ls)
                  nsize)
              (let [r (+ l 1)
                    best (if (and (< r nsize)
                                  (heap-better? (aget heap-gap r) (aget heap-seq r)
                                                (aget heap-gap l) (aget heap-seq l)))
                           r l)
                    bg (aget heap-gap best)
                    bs (aget heap-seq best)]
                (if (heap-better? bg bs lg ls)
                  (do (aset heap-id i (aget heap-id best))
                      (aset heap-gap i bg)
                      (aset heap-seq i bs)
                      (recur best))
                  (do (aset heap-id i lid)
                      (aset heap-gap i lg)
                      (aset heap-seq i ls)
                      nsize))))))))))

(defnative ^double share-val [si]
  (if (== si 0) 0.5 (if (== si 1) 0.9 (if (== si 2) 0.99 0.999))))

(defnative ^double omsh-val [si]
  (if (== si 0) 0.5 (if (== si 1) 0.1 (if (== si 2) 0.01 0.001))))

(defnative ^long lse-anchor-nat [hsize heap-id n-meta field neg-inf pos-inf anc]
  (let [base (loop [i 0 mx neg-inf]
               (if (== i hsize)
                 mx
                 (recur (inc i) (dmax mx (aget n-meta (+ (* (aget heap-id i) 4) field))))))]
    (if (== base neg-inf)
      (do (aset anc 0 neg-inf)
          (aset anc 1 0.0)
          0)
      (if (== base pos-inf)
        (do (aset anc 0 pos-inf)
            (aset anc 1 1.0)
            0)
        (let [s (loop [i 0 acc 0.0]
                  (if (== i hsize)
                    acc
                    (recur (inc i) (+ acc (Math/exp (- (aget n-meta (+ (* (aget heap-id i) 4) field)) base))))))]
          (aset anc 0 base)
          (aset anc 1 s)
          0)))))

(defnative ^long weigh-item!
  [nid slot item n P e-each-arr off-arr len-arr pidxs-flat mvals-flat among
   n-t n-oth n-scores]
  (let [e-each (aget e-each-arr item)
        off (aget off-arr item)
        k (aget len-arr item)
        tn-base (* nid P 2)
        ts-base (+ tn-base P)
        sc-base (* (+ (* nid n) slot) 6)
        bs (double-array 4)
        ms (double-array 4)
        ov (long-array 1)]
    (dotimes [si 4]
      (let [sh (share-val si)
            omsh (omsh-val si)]
        (loop [j 0 p-al 1.0 p-mo 1.0]
          (if (== j k)
            (do (aset bs si p-al)
                (aset ms si p-mo))
            (let [p (aget pidxs-flat (+ off j))
                  m (aget mvals-flat (+ off j))
                  tv (aget n-t (+ tn-base p))
                  so-far (if (zero? tv) 1.0 (/ (aget n-t (+ ts-base p)) tv))
                  x (/ (+ omsh (* sh m)) so-far)
                  f-al (/ (+ tv x) (+ tv 1.0))
                  f-mo (if (< x 1.0)
                         (- 1.0 (/ (- 1.0 x) (+ tv (double (aget among p)))))
                         f-al)
                  p-al' (* p-al f-al)
                  p-mo' (* p-mo f-mo)]
              (if (or (> p-al' 1.0e150) (> p-mo' 1.0e150))
                (do (aset ov 0 1)
                    (aset bs si 0.0)
                    (aset ms si 0.0))
                (recur (inc j) p-al' p-mo')))))))
    (if (not (zero? (aget ov 0)))
      1
      (let [b0 (* e-each (aget bs 0))
            b1 (* e-each (aget bs 1))
            b2 (* e-each (aget bs 2))
            b3 (* e-each (aget bs 3))
            ea (+ (+ b0 b1) (+ b2 b3))
            em (* e-each (+ (+ (aget ms 0) (aget ms 1)) (+ (aget ms 2) (aget ms 3))))]
        (if (or (> ea 1.0e150) (> em 1.0e150)
                (and (pos? e-each) (or (< ea 1.0e-200) (< em 1.0e-200))))
          1
          (do (aset n-oth (+ (* nid n) slot) item)
              (aset n-scores (+ sc-base 0) ea)
              (aset n-scores (+ sc-base 1) em)
              (aset n-scores (+ sc-base 2) b0)
              (aset n-scores (+ sc-base 3) b1)
              (aset n-scores (+ sc-base 4) b2)
              (aset n-scores (+ sc-base 5) b3)
              0))))))

(defnative ^long finalize-between!
  [nid n masks n-meta n-flags n-oth n-scores]
  (let [mb (* nid 4)
        fb (* nid 3)
        no (aget n-flags (+ fb 1))
        base (* nid n)
        so (aget n-meta (+ mb 0))]
    ;; Insertion sort slots 0..no-1 by linear ea descending (stable)
    (loop [i 1]
      (when (< i no)
        (let [oi (aget n-oth (+ base i))
              si (* (+ base i) 6)
              al (aget n-scores (+ si 0))
              mo (aget n-scores (+ si 1))
              b0 (aget n-scores (+ si 2))
              b1 (aget n-scores (+ si 3))
              b2 (aget n-scores (+ si 4))
              b3 (aget n-scores (+ si 5))]
          (loop [j (dec i)]
            (if (and (>= j 0) (< (aget n-scores (* (+ base j) 6)) al))
              (let [sj (* (+ base j) 6)
                    sj1 (+ sj 6)]
                (aset n-oth (+ base j 1) (aget n-oth (+ base j)))
                (aset n-scores (+ sj1 0) (aget n-scores (+ sj 0)))
                (aset n-scores (+ sj1 1) (aget n-scores (+ sj 1)))
                (aset n-scores (+ sj1 2) (aget n-scores (+ sj 2)))
                (aset n-scores (+ sj1 3) (aget n-scores (+ sj 3)))
                (aset n-scores (+ sj1 4) (aget n-scores (+ sj 4)))
                (aset n-scores (+ sj1 5) (aget n-scores (+ sj 5)))
                (recur (dec j)))
              (let [dst (+ base j 1)
                    sd (* dst 6)]
                (aset n-oth dst oi)
                (aset n-scores (+ sd 0) al)
                (aset n-scores (+ sd 1) mo)
                (aset n-scores (+ sd 2) b0)
                (aset n-scores (+ sd 3) b1)
                (aset n-scores (+ sd 4) b2)
                (aset n-scores (+ sd 5) b3)))))
        (recur (inc i))))
    (let [ones-lin (loop [i 0 s 1.0]
                     (if (>= i no) s (recur (inc i) (+ s (aget n-scores (* (+ base i) 6))))))]
      (if (> ones-lin 1.0e200)
        1
        (let [ones (Math/log ones-lin)]
          (aset n-meta (+ mb 3) ones)
          (aset n-flags (+ fb 0) 0)
          (if (<= no 1)
            (do (aset n-meta (+ mb 1) (+ so ones))
                (aset n-meta (+ mb 2) (+ so ones))
                0)
            (let [lm (double-array 2)
                  ov1 (loop [i 0 fmask 0 fl 1.0 ms 0.0]
                        (if (== i no)
                          (do (aset lm 0 fl) (aset lm 1 ms) 0)
                          (let [ea (aget n-scores (* (+ base i) 6))
                                im (aget masks (aget n-oth (+ base i)))]
                            (if (zero? (bit-and fmask im))
                              (let [fl' (* fl (+ 1.0 ea))]
                                (if (> fl' 1.0e200)
                                  1
                                  (recur (inc i) (bit-or fmask im) fl' ms)))
                              (recur (inc i) fmask fl (+ ms ea))))))]
              (if (not (zero? ov1))
                1
                (let [lo-lin (+ (aget lm 0) (aget lm 1))
                      mm (double-array 2)
                      ov2 (loop [i 0 mp 1.0 ms 1.0]
                            (if (== i no)
                              (do (aset mm 0 mp) (aset mm 1 ms) 0)
                              (let [em (aget n-scores (+ (* (+ base i) 6) 1))
                                    mp' (* mp (+ 1.0 em))]
                                (if (> mp' 1.0e200)
                                  1
                                  (recur (inc i) mp' (+ ms em))))))]
                  (if (not (zero? ov2))
                    1
                    (let [rem-lin (- (aget mm 0) (aget mm 1))
                          hi-lin (+ ones-lin (if (pos? rem-lin) rem-lin 0.0))
                          lo (Math/log lo-lin)
                          hi (Math/log (dmax lo-lin hi-lin))]
                      (aset n-meta (+ mb 1) (+ so lo))
                      (aset n-meta (+ mb 2) (+ so hi))
                      0)))))))))))

(defnative ^long eval-tight-mask!
  [mask nid n P no total-k off-arr len-arr pidxs-flat n-t n-oth t-rows t-gain-f t-ints t-sh-x neg-inf pos-inf res2]
  (let [tn-base (* nid P 2)
        oth-base (* nid n)
        paid (if (zero? mask)
               0.0
               (loop [p 0 acc 0.0 prod 1.0]
                 (if (== p P)
                   (+ acc (Math/log prod))
                   (if (btest mask p)
                     (let [k (double (aget t-ints (+ P p)))
                           tv (aget n-t (+ tn-base p))
                           x (aget t-sh-x p)
                           prod' (* prod (/ (+ tv (* k x)) (+ tv k)))]
                       (if (> prod' 1.0e100)
                         (recur (inc p) (+ acc (Math/log prod')) 1.0)
                         (recur (inc p) acc prod')))
                     (recur (inc p) acc prod)))))]
    (loop [oi 0 one 0.0 pairs 0.0 one' 0.0 pairs' 0.0 larger 0.0]
      (if (== oi no)
        (do (aset res2 0 (if (zero? pairs) neg-inf (+ paid (Math/log pairs))))
            (aset res2 1 (if (zero? larger) neg-inf (+ paid (Math/log larger))))
            0)
        (let [item (aget n-oth (+ oth-base oi))
              off (aget off-arr item)
              k (aget len-arr item)
              tm (double-array 2)
              _ (if (zero? mask)
                  (loop [si 0 t-sum 0.0 m-sum 0.0]
                    (if (== si 4)
                      (do (aset tm 0 t-sum)
                          (aset tm 1 m-sum)
                          0)
                      (let [goff (+ (* si total-k) off)
                            gp (loop [j 0 p 1.0]
                                 (if (== j k)
                                   p
                                   (recur (inc j) (* p (aget t-gain-f (+ goff j))))))
                            rb (* (+ (* oi 4) si) 2)]
                        (recur (inc si)
                               (+ t-sum (* gp (aget t-rows rb)))
                               (+ m-sum (* gp (aget t-rows (+ rb 1))))))))
                  (loop [si 0 t-sum 0.0 m-sum 0.0]
                    (if (== si 4)
                      (do (aset tm 0 t-sum)
                          (aset tm 1 m-sum)
                          0)
                      (let [goff (+ (* si total-k) off)
                            gp (loop [j 0 p 1.0]
                                 (if (== j k)
                                   p
                                   (if (btest mask (aget pidxs-flat (+ off j)))
                                     (recur (inc j) p)
                                     (recur (inc j) (* p (aget t-gain-f (+ goff j)))))))
                            rb (* (+ (* oi 4) si) 2)]
                        (recur (inc si)
                               (+ t-sum (* gp (aget t-rows rb)))
                               (+ m-sum (* gp (aget t-rows (+ rb 1)))))))))
              two (aget tm 0)
              many (dmax 1.0e-300 (aget tm 1))]
          (if (< 1.0e130 (dmax two many))
            (do (aset res2 0 pos-inf)
                (aset res2 1 pos-inf)
                0)
            (recur (inc oi) (+ one two) (+ pairs (* one two))
                   (+ one' many) (+ pairs' (* one' many))
                   (+ larger (* many (+ pairs' larger))))))))))

(defnative ^long tighten-node!
  [nid n P total-k e-each-arr off-arr len-arr pidxs-flat mvals-flat
   n-meta n-flags n-t n-oth t-rows t-gain-f t-ints t-sh-x neg-inf pos-inf]
  (let [mb (* nid 4)
        fb (* nid 3)
        no (aget n-flags (+ fb 1))
        tn-base (* nid P 2)
        ts-base (+ tn-base P)
        oth-base (* nid n)
        cur-x (double-array 64)]
    ;; t-ints[0..P-1] = among, t-ints[P..2P-1] = sh-cnt
    (dotimes [p P]
      (aset t-ints p 0)
      (aset t-ints (+ P p) 0)
      (aset t-sh-x p 0.0))
    (dotimes [oi no]
      (let [item (aget n-oth (+ oth-base oi))
            off (aget off-arr item)
            k (aget len-arr item)]
        (dotimes [j k]
          (let [p (aget pidxs-flat (+ off j))]
            (aset t-ints p (inc (aget t-ints p)))))))
    (dotimes [oi no]
      (let [item (aget n-oth (+ oth-base oi))
            e-each (aget e-each-arr item)
            off (aget off-arr item)
            k (aget len-arr item)]
        (dotimes [si 4]
          (let [sh (share-val si)
                omsh (omsh-val si)
                goff (+ (* si total-k) off)
                rb (* (+ (* oi 4) si) 2)]
            (loop [j 0 two e-each many e-each]
              (if (== j k)
                (do (aset t-rows rb two)
                    (aset t-rows (+ rb 1) many))
                (let [p (aget pidxs-flat (+ off j))
                      m (aget mvals-flat (+ off j))
                      tv (aget n-t (+ tn-base p))
                      so-far (if (zero? tv) 1.0 (/ (aget n-t (+ ts-base p)) tv))
                      x (/ (+ omsh (* sh m)) so-far)]
                  (if (< x 1.0)
                    (do (aset t-gain-f (+ goff j) 1.0)
                        (when (== si 0) (aset cur-x j -1.0))
                        (when (== si 3)
                          (let [x0 (aget cur-x j)]
                            (when (>= x0 0.0)
                              (aset t-ints (+ P p) (inc (aget t-ints (+ P p))))
                              (when (> x0 (aget t-sh-x p)) (aset t-sh-x p x0)))))
                        (recur (inc j)
                               (* two (- 1.0 (/ (- 1.0 x) (+ tv 2.0))))
                               (* many (- 1.0 (/ (- 1.0 x) (+ tv (double (aget t-ints p))))))))
                    (do (aset t-gain-f (+ goff j) (/ (+ tv x) (+ tv 1.0)))
                        (when (== si 0) (aset cur-x j x))
                        (when (== si 3)
                          (let [bx (dmax (aget cur-x j) x)]
                            (aset t-ints (+ P p) (inc (aget t-ints (+ P p))))
                            (when (> bx (aget t-sh-x p)) (aset t-sh-x p bx))))
                        (recur (inc j) two many))))))))))
    (let [masks2 (long-array 2)
          _ (loop [p 0 sm 0 bm 0]
              (if (== p P)
                (do (aset masks2 0 sm)
                    (aset masks2 1 bm)
                    0)
                (if (> (aget t-ints (+ P p)) 1)
                  (let [sm' (bset sm p)
                        tv (aget n-t (+ tn-base p))
                        bm' (if (and (pos? tv) (< (aget n-t (+ ts-base p)) tv)) (bset bm p) bm)]
                    (recur (inc p) sm' bm'))
                  (recur (inc p) sm bm))))
          shared-mask (aget masks2 0)
          badly-mask (aget masks2 1)
          r0 (double-array 2)
          rb (double-array 2)
          rs (double-array 2)
          _ (eval-tight-mask! 0 nid n P no total-k off-arr len-arr pidxs-flat n-t n-oth t-rows t-gain-f t-ints t-sh-x neg-inf pos-inf r0)
          p0 (aget r0 0)
          l0 (aget r0 1)
          _ (if (zero? badly-mask)
              (do (aset rb 0 p0) (aset rb 1 l0) 0)
              (eval-tight-mask! badly-mask nid n P no total-k off-arr len-arr pidxs-flat n-t n-oth t-rows t-gain-f t-ints t-sh-x neg-inf pos-inf rb))
          pb (aget rb 0)
          lb (aget rb 1)
          _ (if (zero? shared-mask)
              (do (aset rs 0 p0) (aset rs 1 l0) 0)
              (if (== shared-mask badly-mask)
                (do (aset rs 0 pb) (aset rs 1 lb) 0)
                (eval-tight-mask! shared-mask nid n P no total-k off-arr len-arr pidxs-flat n-t n-oth t-rows t-gain-f t-ints t-sh-x neg-inf pos-inf rs)))
          ps (aget rs 0)
          ls (aget rs 1)
          mp (dmin p0 (dmin pb ps))
          ml (dmin l0 (dmin lb ls))
          ones (aget n-meta (+ mb 3))
          mx (dmax ones (dmax mp ml))
          bound (if (== mx pos-inf)
                  pos-inf
                  (+ mx (Math/log (+ (Math/exp (- ones mx))
                                     (if (== mp neg-inf) 0.0 (Math/exp (- mp mx)))
                                     (if (== ml neg-inf) 0.0 (Math/exp (- ml mx)))))))]
      (aset n-flags (+ fb 0) 1)
      (aset n-meta (+ mb 2) (dmax (aget n-meta (+ mb 1)) (dmin (aget n-meta (+ mb 2)) (+ (aget n-meta (+ mb 0)) bound))))
      0)))

(defn- of-group-native
  "Native-compiled linear-space branch-and-bound solver for `of-group` (`1 <= n <= 64`, `1 <= P <= 60`).
  Returns 1 on success (result in `out[0..1]`), 0 if `cap` was too small, -1 on linear range overflow."
  ^long [^long n ^long P ^doubles e-each-arr ^longs off-arr ^longs len-arr ^longs pidxs-flat ^doubles mvals-flat
         ^boolean sure? ^double rounding ^long most ^long cap ^double neg-inf ^double pos-inf ^doubles out]
  (native [^long n ^long P ^doubles e-each-arr ^longs off-arr ^longs len-arr ^longs pidxs-flat ^doubles mvals-flat
           ^boolean sure? ^double rounding ^long most ^long cap ^double neg-inf ^double pos-inf ^doubles out]
    (let [total-k (alength pidxs-flat)
          among (long-array P)
          masks (long-array n)
          n-meta (double-array (* cap 4))
          n-flags (long-array (* cap 3))
          n-t (double-array (* cap P 2))
          n-oth (long-array (* cap n))
          ;; n-scores[(nid*n + slot)*6 + 0..5] = linear [ea em b0 b1 b2 b3]
          n-scores (double-array (* cap n 6))
          heap-id (long-array cap)
          heap-gap (double-array cap)
          heap-seq (long-array cap)
          t-rows (double-array (* n 8))
          t-gain-f (double-array (* 4 total-k))
          t-ints (long-array (* 2 P))
          t-sh-x (double-array P)
          anc (double-array 2)
          ov-flag (long-array 1)]
      (dotimes [i n]
        (let [off (aget off-arr i)
              k (aget len-arr i)
              mk (loop [j 0 m 0]
                   (if (== j k)
                     m
                     (let [p (aget pidxs-flat (+ off j))]
                       (aset among p (inc (aget among p)))
                       (recur (inc j) (bset m p)))))]
          (aset masks i mk)))
      ;; Build root slot 0
      (aset n-meta 0 0.0)
      (aset n-flags 1 n)
      (dotimes [i n]
        (when (not (zero? (weigh-item! 0 i i n P e-each-arr off-arr len-arr pidxs-flat mvals-flat among
                                       n-t n-oth n-scores)))
          (aset ov-flag 0 1)))
      (if (not (zero? (aget ov-flag 0)))
        -1
        (let [init-st (long-array 3)]
          (if sure?
            (let [im (aget masks 0)
                  off0 (aget off-arr 0)
                  k0 (aget len-arr 0)
                  hs (loop [si 0 hs 0]
                       (if (== si 4)
                         hs
                         (let [cid (+ 1 si)
                               sh (share-val si)
                               omsh (omsh-val si)
                               c-tn (* cid P 2)
                               c-ts (+ c-tn P)
                               c-oth (* cid n)
                               cm (* cid 4)
                               cf (* cid 3)
                               lin-b (aget n-scores (+ 2 si))]
                           (dotimes [j k0]
                             (let [p (aget pidxs-flat (+ off0 j))
                                   m (aget mvals-flat (+ off0 j))]
                               (aset n-t (+ c-tn p) 1.0)
                               (aset n-t (+ c-ts p) (+ omsh (* sh m)))))
                           (aset n-meta cm (if (zero? lin-b) neg-inf (Math/log lin-b)))
                           (aset n-flags (+ cf 1) (dec n))
                           (aset n-flags (+ cf 2) si)
                           (loop [j 1]
                             (when (< j n)
                               (let [oi (aget n-oth j)
                                     dst-slot (dec j)]
                                 (if (zero? (bit-and im (aget masks oi)))
                                   (let [dst (+ c-oth dst-slot)
                                         sb (* j 6)
                                         db (* dst 6)]
                                     (aset n-oth dst oi)
                                     (aset n-scores (+ db 0) (aget n-scores (+ sb 0)))
                                     (aset n-scores (+ db 1) (aget n-scores (+ sb 1)))
                                     (aset n-scores (+ db 2) (aget n-scores (+ sb 2)))
                                     (aset n-scores (+ db 3) (aget n-scores (+ sb 3)))
                                     (aset n-scores (+ db 4) (aget n-scores (+ sb 4)))
                                     (aset n-scores (+ db 5) (aget n-scores (+ sb 5)))
                                     0)
                                   (if (zero? (weigh-item! cid dst-slot oi n P e-each-arr off-arr len-arr pidxs-flat mvals-flat among
                                                           n-t n-oth n-scores))
                                     0
                                     (do (aset ov-flag 0 1) 0))))
                               (recur (inc j))))
                           (when (not (zero? (finalize-between! cid n masks n-meta n-flags n-oth n-scores)))
                             (aset ov-flag 0 1))
                           (let [g (less-nat (aget n-meta (+ cm 2)) (aget n-meta (+ cm 1)) neg-inf)]
                             (recur (inc si) (heap-push! hs cid g si heap-id heap-gap heap-seq))))))]
              (aset init-st 0 hs)
              (aset init-st 1 5)
              (aset init-st 2 4))
            (do
              (when (not (zero? (finalize-between! 0 n masks n-meta n-flags n-oth n-scores)))
                (aset ov-flag 0 1))
              (aset n-flags 2 0)
              (let [g (less-nat (aget n-meta 2) (aget n-meta 1) neg-inf)
                    hs (heap-push! 0 0 g 0 heap-id heap-gap heap-seq)]
                (aset init-st 0 hs)
                (aset init-st 1 1)
                (aset init-st 2 1))))
          (if (not (zero? (aget ov-flag 0)))
            -1
            (let [hsize0 (aget init-st 0)
                  nslot0 (aget init-st 1)
                  nseq0 (aget init-st 2)
                  _ (lse-anchor-nat hsize0 heap-id n-meta 1 neg-inf pos-inf anc)
                  blo0 (aget anc 0)
                  slo0 (aget anc 1)
                  _ (lse-anchor-nat hsize0 heap-id n-meta 2 neg-inf pos-inf anc)
                  bhi0 (aget anc 0)
                  shi0 (aget anc 1)]
              (loop [hsize hsize0 nslot nslot0 nseq nseq0
                     blo blo0 slo slo0 bhi bhi0 shi shi0
                     lo neg-inf hi pos-inf left most]
                (let [cur-lo (if (== blo neg-inf) neg-inf (if (== blo pos-inf) pos-inf (+ blo (Math/log slo))))
                      cur-hi (if (== bhi neg-inf) neg-inf (if (== bhi pos-inf) pos-inf (+ bhi (Math/log shi))))
                      lo (dmax lo cur-lo)
                      hi (dmax lo (dmin hi cur-hi))]
                  (if (or (<= (- hi lo) rounding) (<= left 0) (zero? hsize))
                    (do (aset out 0 lo)
                        (aset out 1 (- hi lo))
                        1)
                    (let [wid (aget heap-id 0)
                          wm (* wid 4)
                          wf (* wid 3)
                          w-tight (aget n-flags (+ wf 0))
                          w-no (aget n-flags (+ wf 1))
                          w-lo (aget n-meta (+ wm 1))
                          w-hi (aget n-meta (+ wm 2))]
                      (if (<= w-no 1)
                        (let [_ (lse-anchor-nat hsize heap-id n-meta 1 neg-inf pos-inf anc)
                              blo' (aget anc 0)
                              slo' (aget anc 1)
                              _ (lse-anchor-nat hsize heap-id n-meta 2 neg-inf pos-inf anc)
                              bhi' (aget anc 0)
                              shi' (aget anc 1)
                              lo' (dmax lo (if (== blo' neg-inf) neg-inf (if (== blo' pos-inf) pos-inf (+ blo' (Math/log slo')))))
                              hi' (dmax lo' (dmin hi (if (== bhi' neg-inf) neg-inf (if (== bhi' pos-inf) pos-inf (+ bhi' (Math/log shi'))))))]
                          (aset out 0 lo')
                          (aset out 1 (- hi' lo'))
                          1)
                        (if (zero? w-tight)
                          (let [hsize1 (heap-pop! hsize heap-id heap-gap heap-seq)
                                _ (tighten-node! wid n P total-k e-each-arr off-arr len-arr pidxs-flat mvals-flat
                                                 n-meta n-flags n-t n-oth t-rows t-gain-f t-ints t-sh-x neg-inf pos-inf)
                                cl (aget n-meta (+ wm 1))
                                ch (aget n-meta (+ wm 2))
                                g (less-nat ch cl neg-inf)
                                _ (aset n-flags (+ wf 2) nseq)
                                hsize2 (heap-push! hsize1 wid g nseq heap-id heap-gap heap-seq)
                                rl? (or (== blo neg-inf) (== blo pos-inf) (> cl blo) (> (- w-lo blo) -2.0))
                                rh? (or (== bhi neg-inf) (== bhi pos-inf) (> ch bhi) (> (- w-hi bhi) -2.0))
                                slo1 (if rl? 0.0 (+ (- slo (Math/exp (- w-lo blo))) (Math/exp (- cl blo))))
                                shi1 (if rh? 0.0 (+ (- shi (Math/exp (- w-hi bhi))) (Math/exp (- ch bhi))))
                                need-lo? (or rl? (< slo1 0.25))
                                need-hi? (or rh? (< shi1 0.25))
                                _ (if need-lo? (lse-anchor-nat hsize2 heap-id n-meta 1 neg-inf pos-inf anc) 0)
                                blo' (if need-lo? (aget anc 0) blo)
                                slo' (if need-lo? (aget anc 1) slo1)
                                _ (if need-hi? (lse-anchor-nat hsize2 heap-id n-meta 2 neg-inf pos-inf anc) 0)
                                bhi' (if need-hi? (aget anc 0) bhi)
                                shi' (if need-hi? (aget anc 1) shi1)]
                            (recur hsize2 nslot (inc nseq) blo' slo' bhi' shi' lo hi (- left (lmax 1 w-no))))
                          (if (> (+ nslot 4) cap)
                            0
                            (let [hsize1 (heap-pop! hsize heap-id heap-gap heap-seq)
                                  w-so (aget n-meta wm)
                                  w-tn (* wid P 2)
                                  w-oth (* wid n)
                                  first-item (aget n-oth w-oth)
                                  im (aget masks first-item)
                                  f-off (aget off-arr first-item)
                                  f-k (aget len-arr first-item)
                                  f-sc (* w-oth 6)
                                  fb0 (aget n-scores (+ f-sc 2))
                                  fb1 (aget n-scores (+ f-sc 3))
                                  fb2 (aget n-scores (+ f-sc 4))
                                  fb3 (aget n-scores (+ f-sc 5))
                                  new-no (dec w-no)
                                  p2 (* P 2)
                                  _ (do (dotimes [si 4]
                                          (let [cid (+ nslot si)
                                                c-tn (* cid P 2)
                                                c-ts (+ c-tn P)
                                                c-oth (* cid n)
                                                cm (* cid 4)
                                                cf (* cid 3)
                                                sh (share-val si)
                                                omsh (omsh-val si)
                                                lin-b (if (== si 0) fb0 (if (== si 1) fb1 (if (== si 2) fb2 fb3)))
                                                nats (if (zero? lin-b) neg-inf (Math/log lin-b))]
                                            (dotimes [q p2]
                                              (aset n-t (+ c-tn q) (aget n-t (+ w-tn q))))
                                            (dotimes [j f-k]
                                              (let [p (aget pidxs-flat (+ f-off j))
                                                    m (aget mvals-flat (+ f-off j))]
                                                (aset n-t (+ c-tn p) (+ 1.0 (aget n-t (+ c-tn p))))
                                                (aset n-t (+ c-ts p) (+ (aget n-t (+ c-ts p)) (+ omsh (* sh m))))))
                                            (aset n-meta cm (+ w-so nats))
                                            (aset n-flags (+ cf 1) new-no)
                                            (loop [j 1]
                                              (when (< j w-no)
                                                (let [oi (aget n-oth (+ w-oth j))
                                                      dst-slot (dec j)]
                                                  (if (zero? (bit-and im (aget masks oi)))
                                                    (let [src (+ w-oth j)
                                                          dst (+ c-oth dst-slot)
                                                          sb (* src 6)
                                                          db (* dst 6)]
                                                      (aset n-oth dst oi)
                                                      (aset n-scores (+ db 0) (aget n-scores (+ sb 0)))
                                                      (aset n-scores (+ db 1) (aget n-scores (+ sb 1)))
                                                      (aset n-scores (+ db 2) (aget n-scores (+ sb 2)))
                                                      (aset n-scores (+ db 3) (aget n-scores (+ sb 3)))
                                                      (aset n-scores (+ db 4) (aget n-scores (+ sb 4)))
                                                      (aset n-scores (+ db 5) (aget n-scores (+ sb 5)))
                                                      0)
                                                    (if (zero? (weigh-item! cid dst-slot oi n P e-each-arr off-arr len-arr pidxs-flat mvals-flat among
                                                                            n-t n-oth n-scores))
                                                      0
                                                      (do (aset ov-flag 0 1) 0))))
                                                (recur (inc j))))
                                            (when (not (zero? (finalize-between! cid n masks n-meta n-flags n-oth n-scores)))
                                              (aset ov-flag 0 1))))
                                        0)
                                  _ (do (loop [j 1]
                                          (when (< j w-no)
                                            (let [src (+ w-oth j)
                                                  dst (+ w-oth (dec j))
                                                  sb (* src 6)
                                                  db (* dst 6)]
                                              (aset n-oth dst (aget n-oth src))
                                              (aset n-scores (+ db 0) (aget n-scores (+ sb 0)))
                                              (aset n-scores (+ db 1) (aget n-scores (+ sb 1)))
                                              (aset n-scores (+ db 2) (aget n-scores (+ sb 2)))
                                              (aset n-scores (+ db 3) (aget n-scores (+ sb 3)))
                                              (aset n-scores (+ db 4) (aget n-scores (+ sb 4)))
                                              (aset n-scores (+ db 5) (aget n-scores (+ sb 5))))
                                            (recur (inc j))))
                                        (aset n-flags (+ wf 1) new-no)
                                        (when (not (zero? (finalize-between! wid n masks n-meta n-flags n-oth n-scores)))
                                          (aset ov-flag 0 1))
                                        0)]
                              (if (not (zero? (aget ov-flag 0)))
                                -1
                                (let [c-acc (double-array 2)
                                      c-flg (long-array 2)
                                      rl0 (if (or (== blo neg-inf) (== blo pos-inf) (> (- w-lo blo) -2.0)) 1 0)
                                      rh0 (if (or (== bhi neg-inf) (== bhi pos-inf) (> (- w-hi bhi) -2.0)) 1 0)
                                      _ (aset c-acc 0 (if (zero? rl0) (- slo (Math/exp (- w-lo blo))) 0.0))
                                      _ (aset c-acc 1 (if (zero? rh0) (- shi (Math/exp (- w-hi bhi))) 0.0))
                                      _ (aset c-flg 0 rl0)
                                      _ (aset c-flg 1 rh0)
                                      hsize2 (loop [ci 0 hs hsize1]
                                               (if (== ci 5)
                                                 hs
                                                 (let [cid (if (zero? ci) wid (+ nslot (dec ci)))
                                                       cm (* cid 4)
                                                       cf (* cid 3)
                                                       sid (+ nseq ci)
                                                       cl (aget n-meta (+ cm 1))
                                                       ch (aget n-meta (+ cm 2))
                                                       g (less-nat ch cl neg-inf)]
                                                   (aset n-flags (+ cf 2) sid)
                                                   (when (zero? (aget c-flg 0))
                                                     (if (> cl blo)
                                                       (do (aset c-flg 0 1) 0)
                                                       (do (aset c-acc 0 (+ (aget c-acc 0) (Math/exp (- cl blo)))) 0)))
                                                   (when (zero? (aget c-flg 1))
                                                     (if (> ch bhi)
                                                       (do (aset c-flg 1 1) 0)
                                                       (do (aset c-acc 1 (+ (aget c-acc 1) (Math/exp (- ch bhi)))) 0)))
                                                   (recur (inc ci) (heap-push! hs cid g sid heap-id heap-gap heap-seq)))))
                                      slo1 (aget c-acc 0)
                                      shi1 (aget c-acc 1)
                                      need-lo? (or (not (zero? (aget c-flg 0))) (< slo1 0.25))
                                      need-hi? (or (not (zero? (aget c-flg 1))) (< shi1 0.25))
                                      _ (if need-lo? (lse-anchor-nat hsize2 heap-id n-meta 1 neg-inf pos-inf anc) 0)
                                      blo' (if need-lo? (aget anc 0) blo)
                                      slo' (if need-lo? (aget anc 1) slo1)
                                      _ (if need-hi? (lse-anchor-nat hsize2 heap-id n-meta 2 neg-inf pos-inf anc) 0)
                                      bhi' (if need-hi? (aget anc 0) bhi)
                                      shi' (if need-hi? (aget anc 1) shi1)]
                                  (recur hsize2 (+ nslot 4) (+ nseq 5) blo' slo' bhi' shi' lo hi (- left (* 4 (lmax 1 w-no)))))))))))))))))))))

(defn- run-group-native
  "Runs `of-group-native` starting with a compact pool and growing only if needed. Returns `[lo err]` or `nil` on overflow."
  [^long n ^long P ^doubles e-each-arr ^longs off-arr ^longs len-arr ^longs pidxs-flat ^doubles mvals-flat
   ^boolean sure? ^double rounding ^long most ^doubles out ^long init-cap]
  (let [max-cap (+ 10 (* 4 (+ 1 (quot (max 0 most) 4))))]
    (loop [cap (min max-cap (if (pos? init-cap) init-cap 64))]
      (let [rc (of-group-native n P e-each-arr off-arr len-arr pidxs-flat mvals-flat sure? rounding most cap ##-Inf ##Inf out)]
        (cond
          (== rc 1) (do (aset out 2 (double cap)) [(aget out 0) (aget out 1)])
          (== rc 0) (when (< cap max-cap) (recur (min max-cap (* cap 4))))
          :else nil)))))

(defn- pack-group
  "Packs a group of `{:prior :more}` into flat primitive arrays for `of-group-native`."
  [group p->i]
  (let [n (count group)
        e-each-arr (double-array n)
        off-arr (long-array n)
        len-arr (long-array n)
        total-k (loop [i 0 tot 0]
                  (if (= i n)
                    tot
                    (let [k (count (:more (nth group i)))]
                      (aset off-arr i tot)
                      (aset len-arr i k)
                      (recur (inc i) (+ tot k)))))
        pidxs-flat (long-array total-k)
        mvals-flat (double-array total-k)]
    (loop [i 0]
      (when (< i n)
        (let [{:keys [prior more]} (nth group i)
              off (aget off-arr i)]
          (aset e-each-arr i (* (double prior) 0.25))
          (reduce-kv (fn [j at mv]
                       (aset pidxs-flat (+ off (long j)) (long (get p->i at)))
                       (aset mvals-flat (+ off (long j)) (double mv))
                       (inc (long j)))
                     0 more)
          (recur (inc i)))))
    [e-each-arr off-arr len-arr pidxs-flat mvals-flat]))

(defn- single-alone-log ^double [{:keys [prior more]}]
  (let [each (- (Math/log (double prior)) log-n-shares)
        s0 (aget shares-arr 0) o0 (aget one-minus-shares-arr 0)
        s1 (aget shares-arr 1) o1 (aget one-minus-shares-arr 1)
        s2 (aget shares-arr 2) o2 (aget one-minus-shares-arr 2)
        s3 (aget shares-arr 3) o3 (aget one-minus-shares-arr 3)
        [^double b0 ^double b1 ^double b2 ^double b3]
        (reduce-kv (fn [[^double a0 ^double a1 ^double a2 ^double a3] _ mv]
                     (let [m (double mv)]
                       [(+ a0 (Math/log (+ o0 (* s0 m))))
                        (+ a1 (Math/log (+ o1 (* s1 m))))
                        (+ a2 (Math/log (+ o2 (* s2 m))))
                        (+ a3 (Math/log (+ o3 (* s3 m))))]))
                   [each each each each] more)
        mx (max (max b0 b1) (max b2 b3))]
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
        mx-a (max (max a0 a1) (max a2 a3))
        al-a (if (= mx-a ##-Inf)
               ##-Inf
               (+ mx-a (Math/log (+ (Math/exp (- a0 mx-a)) (Math/exp (- a1 mx-a)) (Math/exp (- a2 mx-a)) (Math/exp (- a3 mx-a))))))
        mx-b (max (max b0 b1) (max b2 b3))
        al-b (if (= mx-b ##-Inf)
               ##-Inf
               (+ mx-b (Math/log (+ (Math/exp (- b0 mx-b)) (Math/exp (- b1 mx-b)) (Math/exp (- b2 mx-b)) (Math/exp (- b3 mx-b))))))]
    (- (or-none al-a) (or-none al-b))))

(defonce ^:private of-group-cache (atom {}))
(defonce ^:private saved-cache (atom {}))
(defonce ^:private tells-cache (atom {}))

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
                      (let [among (frequencies (mapcat (comp keys :more) group)) each (map #(weighed {} among %) group)]
                        (summed among (if sure? (rest (closer among {:so 0.0 :told {} :others each})) [(between 0.0 {} each)]) budget))
                      (let [[e-each-arr off-arr len-arr pidxs-flat mvals-flat] (pack-group group p->i)
                            out (double-array 3)]
                        (or (run-group-native n P e-each-arr off-arr len-arr pidxs-flat mvals-flat
                                              (boolean sure?) (double rounding) (long most) out 0)
                            (let [among (frequencies (mapcat (comp keys :more) group)) each (map #(weighed {} among %) group)]
                              (summed among (if sure? (rest (closer among {:so 0.0 :told {} :others each})) [(between 0.0 {} each)]) budget)))))]
            (swap! of-group-cache (fn [m] (assoc (if (> (count m) 4096) {} m) gk res)))
            res))))))

(defn- together "What some make of it that have nothing to do with each other: [nats left-out]." [sums] [(reduce + 0.0 (map first sums)) (reduce + 0.0 (map second sums))])

(defn explained
  "How much less surprising it is what is shown if any of these may lie there: [nats
  left-out], see above."
  ([these] (explained these (:price close-enough)))
  ([these budget] (let [groups (apart these) budget (update budget :rounding / (max 1 (count groups)))] (together (map #(of-group % false budget) groups)))))

(declare connected-to)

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
           (let [one (nth tv 0)
                 m (:more one)
                 hit? (if (< (count now) (count m))
                        (reduce (fn [_ k] (if (contains? m k) (reduced true) false)) false now)
                        (reduce-kv (fn [_ k _] (if (contains? now k) (reduced true) false)) false m))]
             (if hit? [(single-saved-diff one now) 0.0] [0.0 0.0]))
           (let [ck-full [tv now budget]]
             (if-let [hit (get @saved-cache ck-full)]
               hit
               (let [seed-idxs (loop [i 0 acc (transient [])]
                                 (if (== i n)
                                   (persistent! acc)
                                   (let [m (:more (nth tv i))
                                         hit? (if (< (count now) (count m))
                                                (reduce (fn [_ k] (if (contains? m k) (reduced true) false)) false now)
                                                (reduce-kv (fn [_ k _] (if (contains? now k) (reduced true) false)) false m))]
                                     (recur (inc i) (if hit? (conj! acc i) acc)))))]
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
                                                (if same-sub?
                                                  (assoc m ck-full res)
                                                  (assoc m ck-full res ck-sub res)))))
                         res)))))))))))))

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

(defn tells
  "How much of what the place `at` shows next is told by each of `these` that has it, if any of them may
  lie there by what all other places show: [so-much ..]. The rest is told by none of them. Of several
  that lie there each tells it as often as the others."
  ([these at] (tells these at {:rounding 1.0e-4 :most 2000}))
  ([these at {:keys [rounding most] :as budget}]
   (let [these (if (vector? these) these (vec these))
         n (count these)
         has (filterv #(contains? (:more (nth these %)) at) (range n))]
     (if (empty? has)
       (vec (repeat n 0.0))
       (let [conn-idxs (connected-to these has)
             nc (count conn-idxs)]
         (if (== nc 1)
           (let [idx (nth has 0)
                 item (nth these idx)
                 a0 (or-none (single-alone-log (assoc-in item [:more at] 0.0)))
                 a1 (or-none (single-alone-log (assoc-in item [:more at] 1.0)))
                 d (max 0.0 (Math/expm1 (- a1 a0)))]
             (assoc (vec (repeat n 0.0)) idx (/ d (+ 1.0 d))))
           (let [conn (mapv #(nth these %) conn-idxs)
                 idx->local (into {} (map-indexed (fn [li oi] [oi li]) conn-idxs))
                 local-has (mapv idx->local has)
                 ck [conn at local-has budget]
                 ratios
                 (or (get @tells-cache ck)
                     (let [p->i (reduce (fn [m {:keys [more]}]
                                          (reduce-kv (fn [m p _] (if (contains? m p) m (assoc m p (count m)))) m more))
                                        {} conn)
                           P (count p->i)
                           fallback (fn []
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
                           rs (if (or (zero? P) (> P 60) (> nc 64))
                                (fallback)
                                (let [at-p (long (get p->i at))
                                      [e-each-arr off-arr len-arr pidxs-flat mvals-flat] (pack-group conn p->i)
                                      at-slots (mapv (fn [j]
                                                       (let [off (aget off-arr (long j))
                                                             pos (loop [t 0]
                                                                   (if (== (aget pidxs-flat (+ off t)) at-p)
                                                                     (+ off t)
                                                                     (recur (inc t))))]
                                                         (aset mvals-flat pos 0.0)
                                                         pos))
                                                     local-has)
                                      out (double-array 3)
                                      r0 (run-group-native nc P e-each-arr off-arr len-arr pidxs-flat mvals-flat
                                                           false (double rounding) (long most) out 0)]
                                  (if-not r0
                                    (fallback)
                                    (let [a0 (double (first r0))
                                          used-cap (long (aget out 2))
                                          seen-d (volatile! {})
                                          diffs (mapv (fn [j pos]
                                                        (let [item (nth conn j)]
                                                          (if-let [d (get @seen-d item)]
                                                            d
                                                            (do
                                                              (aset mvals-flat (long pos) 1.0)
                                                              (let [ri (run-group-native nc P e-each-arr off-arr len-arr pidxs-flat mvals-flat
                                                                                         false (double rounding) (long most) out used-cap)]
                                                                (aset mvals-flat (long pos) 0.0)
                                                                (if ri
                                                                  (let [d (max 0.0 (Math/expm1 (- (double (first ri)) a0)))]
                                                                    (vswap! seen-d assoc item d)
                                                                    d)
                                                                  ::overflow))))))
                                                      local-has at-slots)]
                                      (if (some #(= ::overflow %) diffs)
                                        (fallback)
                                        (let [all (+ 1.0 (double (reduce + 0.0 diffs)))]
                                          (mapv #(/ (double %) all) diffs)))))))]
                       (swap! tells-cache (fn [m] (assoc (if (> (count m) 4096) {} m) ck rs)))
                       rs))]
             (reduce (fn [told [i r]] (assoc told i r))
                     (vec (repeat n 0.0))
                     (map vector has ratios)))))))))

(defn alone
  "How likely one lies there against that it does not if there are no others, which is
  told up to e^690, and how much of it holds then: [odds share]."
  [{:keys [prior more]}]
  (let [each (- (Math/log (double prior)) log-n-shares)
        s0 (aget shares-arr 0) o0 (aget one-minus-shares-arr 0)
        s1 (aget shares-arr 1) o1 (aget one-minus-shares-arr 1)
        s2 (aget shares-arr 2) o2 (aget one-minus-shares-arr 2)
        s3 (aget shares-arr 3) o3 (aget one-minus-shares-arr 3)
        [^double b0 ^double b1 ^double b2 ^double b3]
        (reduce-kv (fn [[^double a0 ^double a1 ^double a2 ^double a3] _ mv]
                     (let [m (double mv)]
                       [(+ a0 (Math/log (+ o0 (* s0 m))))
                        (+ a1 (Math/log (+ o1 (* s1 m))))
                        (+ a2 (Math/log (+ o2 (* s2 m))))
                        (+ a3 (Math/log (+ o3 (* s3 m))))]))
                   [each each each each] more)
        mx (max (max b0 b1) (max b2 b3))
        e0 (Math/exp (- b0 mx))
        e1 (Math/exp (- b1 mx))
        e2 (Math/exp (- b2 mx))
        e3 (Math/exp (- b3 mx))
        sum (+ e0 e1 e2 e3)
        al (+ mx (Math/log sum))
        sh (/ (+ (* e0 s0) (* e1 s1) (* e2 s2) (* e3 s3)) sum)]
    [(Math/exp (min 690.0 al)) sh]))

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
