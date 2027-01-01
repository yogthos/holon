(ns holon.columns.senses
  "Several senses at once. What comes by each is known again by looks of its own (`looks`).

  Some of it tells of the place where the agent is, and some of the agent itself, which takes
  it along wherever it goes: what it holds, or the mode it is in. Nobody says which. So each
  way to take it is a hypothesis for all there is to know, a view: which senses are the
  agent's, `:its-own`. What a place shows is told by all others. If they are several, a look of a
  place is what each of them told, {sense look}, but for those that told nothing then. How likely it
  is goes by each sense for itself, and by what those before it told (`place-rules`), so to tell
  the same again counts for nothing, and no sense has to wait for another one.

  There are so many ways to take several senses that not all can be asked at once. What was not is
  not known to be wrong, so how likely that is stays open (`never-asked`), and each is asked at
  last (`views`)."
  (:require [holon.columns.looks :as looks]))

(defn in-order [senses]
  (let [xs (if (vector? senses) senses (vec senses))
        n (count xs)]
    (case n
      0 ()
      1 xs
      2 (let [a (nth xs 0) b (nth xs 1)]
          (if (neg? (compare (str a) (str b))) xs [b a]))
      (sort-by str xs))))

(defn learn
  "Learns what is `sensed` by some of the `senses` as the look it is, [senses {sense look}]. One that
  tells that there is nothing, [], tells something. Of one that tells nothing nothing is learned."
  [senses sensed]
  (reduce (fn [[senses seen] sense] (let [[known look] (looks/learn (get senses sense looks/nothing) (sensed sense))] [(assoc senses sense known) (assoc seen sense look)]))
          [senses {}] (in-order (keys sensed))))

(defn learn-soft
  "As `learn`, and also returns soft emission candidates `{sense {look weight}}` for any sense whose
  sensation may be more than one look within `margin`, nil if all are unambiguous: [senses seen soft]."
  [senses sensed margin]
  (let [[senses seen soft]
        (reduce (fn [[senses seen soft] sense]
                  (let [[known look cands] (looks/learn-soft (get senses sense looks/nothing) (sensed sense) margin)]
                    [(assoc senses sense known) (assoc seen sense look) (cond-> soft cands (assoc sense cands))]))
                [senses {} nil] (in-order (keys sensed)))]
    [senses seen soft]))

(defn reconsider
  "Goes through all that was `sensed` again, [{sense sensation} ..], which was `seen` as those
  looks, [{sense look} ..]: [senses seen], as `looks/reconsider` has it for each of them, by all
  that it told."
  [senses sensed seen]
  (reduce (fn [[senses seen] sense]
            (let [told (filterv #(contains? (seen %) sense) (range (count seen))) [known names] (looks/reconsider (senses sense) (mapv #(get-in sensed [% sense]) told) (mapv #(get-in seen [% sense]) told))]
              [(assoc senses sense known) (reduce (fn [seen [at look]] (assoc-in seen [at sense] look)) seen (map vector told names))]))
          [senses seen] (in-order (keys senses))))

;; --------------------------------------------------------- whose what is sensed is

(defn ways-to-take "In how many ways so many senses may be taken for the agent's own. One has to tell the places apart." [n] (dec (long (reduce *' (repeat n 2)))))

(defn believed
  "What it takes to say that those senses are the agent's `own`, to who has sensed nothing yet.
  `hints` has how likely each sense tells of the agent."
  ^double [hints own]
  (reduce-kv (fn [nats sense p] (- (double nats) (Math/log (if (own sense) (double p) (- 1.0 (double p)))))) (Math/log (- 1.0 (double (reduce * 1.0 (vals hints))))) hints))

(defn- explained "How much dearer than by the best way what was sensed is by some that were `asked`, {own nats}, but for what it takes to say each." [hints asked]
  (into {} (map (fn [[own [nats]]] [own (- (double nats) (believed hints own))])) asked))

(defn never-asked
  "How likely it is that the agent's own senses are none of those that were `asked`, {own [nats
  moment]}: how much dearer that is than what the best one is told by, and how likely each sense
  tells of the agent then, [nats {sense p}]. nil if all were asked.

  Nobody knows how well one that never was explains what was sensed. It is taken to do that as well
  as the best one, and the more were asked the more as those do on average."
  [hints asked]
  (when (< (count asked) (long (ways-to-take (count hints))))
    (let [none (double (reduce * 1.0 (vals hints))) shares (map (fn [own] [own (Math/exp (- (believed hints own)))]) (keys asked))
          without (fn [p shares] (- (double p) (double (reduce + 0.0 (map second shares))))) left (double (without 1.0 shares)) known (explained hints asked) best (double (reduce min ##Inf (vals known)))
          as-well (/ (+ 1.0 (double (reduce + 0.0 (map #(Math/exp (- best (double %))) (vals known))))) (+ 1.0 (count known)))]
      (when (pos? left)
        [(- (if (seq known) best 0.0) (Math/log (* left as-well)))
         (into {} (map (fn [[sense p]] [sense (max 0.0 (min 1.0 (/ (double (without (/ (- (double p) none) (- 1.0 none)) (filter #((first %) sense) shares))) left)))])) hints)]))))

(defn- cheapest
  "All sets that can be made of what costs so much each, {what nats}, and what each costs, the
  cheapest first, one at a time: [[nats set] ..]. Each comes from one other: that with the next one
  as well, or with the next one instead of its last."
  [costs]
  (let [all (vec (sort-by (juxt val (comp str key)) costs)) cost (fn [i] (double (val (all i))))
        after (fn [[nats picked]] (let [i (long (peek picked)) j (inc i)] (when (< j (count all)) [[(+ (double nats) (double (cost j))) (conj picked j)] [(+ (- (double nats) (double (cost i))) (double (cost j))) (conj (pop picked) j)]])))
        more (fn more [open] (lazy-seq (when-let [[nats picked :as now] (first open)] (cons [nats (into #{} (map (comp key all)) picked)] (more (into (disj open now) (after now)))))))]
    (cons [0.0 #{}] (more (into (sorted-set) (when (seq all) [[(cost 0) [0]]]))))))

(defn- turned "The agent's `own` senses with one of all taken in the other way." [own sense] (if (own sense) (disj own sense) (conj own sense)))

(defn- to-turn
  "What it takes to take each sense in the other way than the `best` one of those that were `asked`
  does, {sense nats}: to say so, and how much dearer that made what was sensed at least, whenever two
  were asked that only differ in that."
  [hints asked best]
  (let [by (explained hints asked)]
    (into {} (map (fn [[sense p]]
                    (let [p (double (if (best sense) p (- 1.0 (double p)))) dearer (for [[own nats] by :let [other (by (turned own sense))] :when (and other (= (contains? own sense) (contains? best sense)))] (- (double other) (double nats)))]
                      [sense (max 0.0 (+ (Math/log (/ p (- 1.0 p))) (if (seq dearer) (max 0.0 (double (reduce min dearer))) 0.0)))])))
          hints)))

(defn views
  "The ways to take what the senses tell for the agent's own that are to be asked now, and what it
  takes to say each: [[nats own] ..], the best so far first. Those are all that are `followed`,
  #{own ..}, and so many `more`, or `:all`.

  Of those that were `asked` it is known how much dearer each was than the best one, and at which
  moment: {own [nats moment]}. One that never was is taken to explain all as well as the best one,
  but for what it takes to say it, and for what it cost at least, whenever that was asked, to take
  one of the senses in another way. The least dear by that are asked. But a quarter are those that
  were asked the longest ago, if ever, as much may have shown since. So each is asked again and
  again, however dear it seems."
  [hints asked followed more]
  (let [senses (in-order (keys hints)) n (long (ways-to-take (count senses))) more (long (if (= :all more) n more)) by-name (comp str vec in-order) valid? #(< (count %) (count senses)) hinted (into #{} (filter #(< 0.5 (double (hints %)))) senses)
        known (sort-by pop (for [[own [nats moment]] asked] [nats moment (by-name own) own])) best (cond (seq known) (peek (first known)) (valid? hinted) hinted :else (disj hinted (apply min-key hints senses)))
        first-ones (conj followed best) never (when (< (count asked) n) (take (inc more) (for [[nats turns] (cheapest (to-turn hints asked best)) :let [own (reduce turned best turns)] :when (and (valid? own) (not (contains? asked own)))] [nats -1 (by-name own) own])))
        others (sort-by pop (remove (comp first-ones peek) (concat never known))) late (quot (+ more 3) 4)
        near (into #{} (map peek) (take (- more late) others)) late (take late (map peek (sort-by (juxt second first) (remove (comp near peek) others))))]
    (mapv (juxt (partial believed hints) identity) (sort-by (juxt #(not= best %) (partial believed hints) by-name) (concat first-ones near late)))))

;; ----------------------------------------------------------- what places show then

(defn place-order
  "Orders place senses using learned `:sense-order` in `(:memory state)` when present,
  falling back to alphabetical `in-order`."
  [state senses]
  (let [ord (get-in state [:memory :sense-order])]
    (if (empty? ord)
      (in-order senses)
      (let [s-set (if (set? senses) senses (set senses))
            matched (filterv #(contains? s-set %) ord)]
        (if (= (count matched) (count s-set))
          matched
          (let [m-set (set matched)]
            (into matched (in-order (remove m-set s-set)))))))))

(defn place-order-of-map
  "Orders keys of map `m` using precomputed `:place-order-all` when valid, falling back to `place-order`."
  [state m]
  (let [po (:place-order-all state)
        n (count m)]
    (if (and po
             (identical? (:senses state) (:place-order-senses state))
             (identical? (:its-own state) (:place-order-own state))
             (identical? (get-in state [:memory :sense-order]) (:place-order-src state)))
      (let [pn (count po)]
        (if (= n pn)
          (loop [i 0]
            (if (= i pn)
              po
              (if (contains? m (nth po i))
                (recur (inc i))
                (place-order state (keys m)))))
          (loop [i 0 acc (transient [])]
            (if (= i pn)
              (let [res (persistent! acc)]
                (if (= (count res) n)
                  res
                  (place-order state (keys m))))
              (let [k (nth po i)]
                (recur (inc i) (if (contains? m k) (conj! acc k) acc)))))))
      (place-order state (keys m)))))

(defn of-place "The senses that tell what a place shows, in order." [{:keys [senses its-own] :as state}]
  (let [po (:place-order-all state)]
    (if (and po
             (identical? senses (:place-order-senses state))
             (identical? its-own (:place-order-own state))
             (identical? (get-in state [:memory :sense-order]) (:place-order-src state)))
      po
      (place-order state (remove (or its-own #{}) (keys senses))))))

(defn of-agent "The senses that tell what the agent shows, in order." [{:keys [its-own] :as state}]
  (let [ao (:agent-order-all state)]
    (if (and ao (identical? its-own (:place-order-own state)))
      ao
      (in-order its-own))))
(defn several? "Whether it takes several senses to tell what a place shows." [{:keys [senses its-own]}]
  (let [n (count senses)]
    (cond (<= n 1) false
          (empty? its-own) true
          :else (loop [ks (keys senses) seen 0]
                  (if (empty? ks)
                    false
                    (if (contains? its-own (first ks))
                      (recur (rest ks) seen)
                      (if (= seen 1) true (recur (rest ks) 1))))))))
(defn several-own? "Whether it takes several senses to tell what the agent shows." [{:keys [its-own]}] (some? (next its-own)))

(defn as-view
  "What came at a moment to who takes the senses of the state that are `:its-own` for the agent's:
  [state look had], the look that the place shows and {sense look} of the agent. The `:looks` of
  the state are those that places are known to show. If several senses tell of places a look is {sense look},
  of all that told something, and only those that all of them told count as known. If none
  of them told anything there is no look, nobody saw what the place shows then."
  [{:keys [senses its-own] :as state} seen]
  (let [shown (reduce dissoc seen its-own) had (not-empty (select-keys seen its-own)) all (of-place state)]
    (cond
      (empty? shown) [state nil had]
      (nil? (next all)) (let [[sense look] (first shown)] [(assoc state :looks (senses sense)) look had])
      :else [(let [{:keys [together] :as known} (if (get-in state [:looks :together]) (:looks state) {:together true :looks {}})]
               (assoc state :looks (if (or (not together) (< (count shown) (count all)) (get-in known [:looks shown])) known (assoc-in known [:looks shown] shown))))
             shown had])))

(defn numbered
  "What a signal brought, {what value}, with a number for each value that something had: [outcomes
  {what number}]. The `outcomes` have all that came so far, {what {:numbers {value number} :values
  [value ..]}}. No value is like another one."
  [outcomes brought]
  (reduce-kv (fn [[outcomes seen] what value]
               (let [{:keys [numbers values] :or {numbers {} values []}} (get outcomes what)]
                 (if-let [n (numbers value)] [outcomes (assoc seen what n)] [(assoc outcomes what {:numbers (assoc numbers value (count values)) :values (conj values value)}) (assoc seen what (count values))])))
             [(or outcomes {}) {}] brought))

(defn just-learned
  "The state whose `senses` and `outcomes` have what came just now (`learn`, `numbered`). Nobody knew
  that when it came, so as long as it is asked how likely it was only that counts that was known until
  then, `:known-looks`: how many looks of each sense, and of places by nil, and how many values of
  all that signals bring, by [::brought what]."
  [{was :senses :keys [looks] :as state} senses outcomes]
  (assoc state :senses senses :outcomes outcomes :known-looks (into (assoc (update-vals was (comp count :looks)) nil (count (:looks looks))) (map (fn [[what {:keys [values]}]] [[::brought what] (count values)])) (:outcomes state))))

(defn how-many
  "How many looks there are of places, or of what the agent shows by a `sense`. What comes next may
  be any of these, or one that is not known yet."
  [{:keys [senses looks known-looks]} & [sense]] (if known-looks (get known-looks sense 0) (count (:looks (if sense (get senses sense) looks)))))

(defn outcome-of "What was brought, {what value}, by the numbers that `numbered` gave it." [{:keys [outcomes]} brought] (into {} (map (fn [[what n]] [what (get-in outcomes [what :values n])])) brought))

(defn values-known "How many values something had that signals bring. It may have another one next." [{:keys [outcomes known-looks]} what] (if known-looks (get known-looks [::brought what] 0) (count (get-in outcomes [what :values]))))

(defn pattern
  "What is usually sensed of a place that shows the look: by its sense, or {sense sensation} if
  it takes several to tell."
  [{:keys [senses looks]} look]
  (if (map? look) (into {} (map (fn [[sense look]] [sense (looks/pattern (senses sense) look)])) look) (looks/pattern looks look)))

;; A sense may tell what is not so. How often each does, and what it tells then, goes by how often that was, `usual`: by
;; [::wrong sense] {whether times}, and by [::instead sense] {look times}. When several senses tell at once, whether a
;; later sense in fixed order fails (and what it tells then) may also go by whether an earlier sense failed:
;; [::wrong-by sense earlier failed?] {whether times}, [::instead-by sense earlier earlier-look] {look times},
;; and additive prequential log-evidence [::wrong-ev sense e] over `:self` and earlier senses.

(def ^:private default-at-times [0.0001 0.001 0.01 0.1])
(def ^:private at-times "How often a sense may tell what is not so. Each is as likely to begin with." default-at-times)
(def ^:private co-times "How often a sense may tell what is not so when an earlier sense does as well." [0.001 0.01 0.1 0.5 0.9])
(def ^:private co-prior "Prior weights on `co-times`: co-failures are rare until observed." [0.45 0.35 0.15 0.03 0.02])

(def ^:private ^doubles at-r (double-array default-at-times))
(def ^:private ^doubles at-lr (double-array (map #(Math/log (double %)) default-at-times)))
(def ^:private ^doubles at-l1r (double-array (map #(Math/log (- 1.0 (double %))) default-at-times)))
(def ^:private ^doubles at-lp (double-array (repeat (count default-at-times) 0.0)))

(def ^:private ^doubles co-r (double-array co-times))
(def ^:private ^doubles co-lr (double-array (map #(Math/log (double %)) co-times)))
(def ^:private ^doubles co-l1r (double-array (map #(Math/log (- 1.0 (double %))) co-times)))
(def ^:private ^doubles co-lp (double-array (map #(Math/log (double %)) co-prior)))

(defn- wrong-from-arrays
  "Expected failure rate given `{true fails, false holds}` counts over precomputed grid arrays."
  ^double [counts ^doubles rs ^doubles lrs ^doubles l1rs ^doubles lps]
  (let [fails (double (long (get counts true 0)))
        holds (double (long (get counts false 0)))
        n (alength rs)]
    (if (== n 4)
      (let [l0 (+ (aget lps 0) (* fails (aget lrs 0)) (* holds (aget l1rs 0)))
            l1 (+ (aget lps 1) (* fails (aget lrs 1)) (* holds (aget l1rs 1)))
            l2 (+ (aget lps 2) (* fails (aget lrs 2)) (* holds (aget l1rs 2)))
            l3 (+ (aget lps 3) (* fails (aget lrs 3)) (* holds (aget l1rs 3)))
            mx (max (max l0 l1) (max l2 l3))
            w0 (Math/exp (- l0 mx))
            w1 (Math/exp (- l1 mx))
            w2 (Math/exp (- l2 mx))
            w3 (Math/exp (- l3 mx))]
        (/ (+ (* w0 (aget rs 0)) (* w1 (aget rs 1)) (* w2 (aget rs 2)) (* w3 (aget rs 3)))
           (+ w0 w1 w2 w3)))
      (let [mx (loop [i 0 mx ##-Inf]
                 (if (= i n)
                   mx
                   (let [l (+ (aget lps i) (* fails (aget lrs i)) (* holds (aget l1rs i)))]
                     (recur (inc i) (if (> l mx) l mx)))))]
        (loop [i 0 sum-w 0.0 sum-wr 0.0]
          (if (= i n)
            (/ sum-wr sum-w)
            (let [l (+ (aget lps i) (* fails (aget lrs i)) (* holds (aget l1rs i)))
                  w (Math/exp (- l mx))]
              (recur (inc i) (+ sum-w w) (+ sum-wr (* w (aget rs i)))))))))))

(defn- wrong-from-at
  "Expected failure rate over `at-times`, honoring dynamic `with-redefs` on `at-times`."
  ^double [counts]
  (if (identical? at-times default-at-times)
    (wrong-from-arrays counts at-r at-lr at-l1r at-lp)
    (let [fails (double (long (get counts true 0)))
          holds (double (long (get counts false 0)))
          n (count at-times)
          rs (double-array n)
          ls (double-array n)]
      (loop [i 0 mx ##-Inf]
        (if (= i n)
          (loop [i 0 sum-w 0.0 sum-wr 0.0]
            (if (= i n)
              (/ sum-wr sum-w)
              (let [w (Math/exp (- (aget ls i) mx))]
                (recur (inc i) (+ sum-w w) (+ sum-wr (* w (aget rs i)))))))
          (let [r (double (nth at-times i))
                l (+ (* fails (Math/log r)) (* holds (Math/log (- 1.0 r))))]
            (aset rs i r)
            (aset ls i l)
            (recur (inc i) (if (> l mx) l mx))))))))

(defn- wrong "How likely a sense tells what is not so on its own." ^double [usual sense]
  (wrong-from-at (get usual [::wrong sense])))

(defn- wrong-co "How likely a sense fails given earlier sense failure status `fj`." ^double [counts fj]
  (if fj
    (if (identical? at-times default-at-times)
      (wrong-from-arrays counts co-r co-lr co-l1r co-lp)
      (wrong-from-at counts))
    (wrong-from-at counts)))

(defn- instead "How likely a sense tells this look if it tells what is not so: what it told then before, or any look, or one that is not known." ^double [state usual sense look]
  (let [came (get usual [::instead sense]) known (count (:looks (get-in state [:senses sense]))) known (long (or (get-in state [:known-looks sense]) known))]
    (/ (+ (double (get came look 0)) (/ 1.0 (inc known))) (+ (double (reduce + 0 (vals came))) 1.0))))

(defn- instead-by
  "How likely `sense` tells `look` when it fails together with earlier `other` that told `other-look`."
  ^double [state usual sense other other-look look]
  (let [came (get usual [::instead-by sense other other-look])
        base (instead state usual sense look)]
    (if (empty? came)
      base
      (/ (+ (double (get came look 0)) base) (+ (double (reduce + 0 (vals came))) 1.0)))))

(defn- wrong-weights-arr
  "Normalized mixture weights `double-array` of length `(inc m)` for `[:self, prev_0, ..., prev_{m-1}]`."
  ^doubles [usual sense prevs]
  (let [m (count prevs)
        n (inc m)
        ls (double-array n)
        lp-self (Math/log 0.92)
        lp-prev (Math/log (/ 0.08 (double m)))
        l0 (+ lp-self (double (get usual [::wrong-ev sense :self] 0.0)))]
    (aset ls 0 l0)
    (let [mx (loop [i 0 mx l0]
               (if (= i m)
                 mx
                 (let [l (+ lp-prev (double (get usual [::wrong-ev sense (nth prevs i)] 0.0)))]
                   (aset ls (inc i) l)
                   (recur (inc i) (if (> l mx) l mx)))))
          ws (double-array n)
          tot (loop [i 0 tot 0.0]
                (if (= i n)
                  tot
                  (let [w (Math/exp (- (aget ls i) mx))]
                    (aset ws i w)
                    (recur (inc i) (+ tot w)))))]
      (dotimes [i n] (aset ws i (/ (aget ws i) tot)))
      ws)))

(defn- sense-fail-step
  "Probability `[p-ok p-fail]` (and optional `ok-arr`/`fl-arr` when `track?` is true) for `sense`
  showing `look` given earlier `prevs` in `told` and which of them are in `wrongly`."
  [state usual sense look prevs told wrongly track?]
  (let [p-self (wrong usual sense)
        i-self (instead state usual sense look)
        ok0 (- 1.0 p-self)
        fl0 (* p-self i-self)]
    (if (empty? prevs)
      [ok0 fl0 nil nil]
      (let [m (count prevs)
            ^doubles ws (wrong-weights-arr usual sense prevs)
            w0 (aget ws 0)
            ^doubles oks (when track? (double-array (inc m)))
            ^doubles fls (when track? (double-array (inc m)))]
        (when track?
          (aset oks 0 ok0)
          (aset fls 0 fl0))
        (loop [i 0 sok (* w0 ok0) sf (* w0 fl0)]
          (if (= i m)
            [sok sf oks fls]
            (let [j (nth prevs i)
                  fj (contains? wrongly j)
                  pj (wrong-co (get usual [::wrong-by sense j fj]) fj)
                  ij (if fj (instead-by state usual sense j (get told j) look) i-self)
                  okj (- 1.0 pj)
                  flj (* pj ij)
                  w (aget ws (inc i))]
              (when track?
                (aset oks (inc i) okj)
                (aset fls (inc i) flj))
              (recur (inc i) (+ sok (* w okj)) (+ sf (* w flj))))))))))

(defn believed-of
  "What it takes that of what is `told` of a place, {sense look}, this is so but for what those senses tell that are `wrongly`
  in it, and what is `usual` then: [nats usual]."
  [state usual told wrongly]
  (if (= 1 (count told))
    (let [[sense look] (first told)
          fails? (contains? wrongly sense)
          p-self (wrong usual sense)
          prob (max 1.0e-300 (if fails? (* p-self (instead state usual sense look)) (- 1.0 p-self)))
          now (cond-> (update-in usual [[::wrong sense] fails?] (fnil inc 0))
                fails? (update-in [[::instead sense] look] (fnil inc 0)))]
      [(- (Math/log prob)) now])
    (let [ordered (vec (in-order (keys told)))
          n (count ordered)
          more (fn [now by out] (update-in now [by out] (fnil inc 0)))]
      (loop [i 0 prevs [] nats 0.0 now usual]
        (if (= i n)
          [nats now]
          (let [sense (nth ordered i)
                look (get told sense)
                fails? (contains? wrongly sense)
                [^double p-ok ^double p-fail ^doubles oks ^doubles fls] (sense-fail-step state usual sense look prevs told wrongly true)
                prob (max 1.0e-300 (if fails? p-fail p-ok))
                now (-> now
                        (more [::wrong sense] fails?)
                        (cond-> fails? (more [::instead sense] look)))
                now (if (empty? prevs)
                      now
                      (let [m (count prevs)
                            now (update now [::wrong-ev sense :self] (fnil + 0.0)
                                        (Math/log (max 1.0e-300 (if fails? (aget fls 0) (aget oks 0)))))]
                        (loop [k 0 u now]
                          (if (= k m)
                            u
                            (let [j (nth prevs k)
                                  fj (contains? wrongly j)
                                  u (cond-> (more u [::wrong-by sense j fj] fails?)
                                      (and fails? fj) (more [::instead-by sense j (get told j)] look))
                                  u (update u [::wrong-ev sense j] (fnil + 0.0)
                                            (Math/log (max 1.0e-300 (if fails? (aget fls (inc k)) (aget oks (inc k))))))]
                              (recur (inc k) u))))))]
            (recur (inc i) (conj prevs sense) (- nats (Math/log prob)) now)))))))

(defn believed-of-delta
  "As `believed-of`, returning `[nats delta]` where `delta` holds only the updated bad-look
  tracking entries so `(merge usual delta)` equals `(second (believed-of state usual told wrongly))`."
  [state usual told wrongly]
  (if (= 1 (count told))
    (let [[sense look] (first told)
          fails? (contains? wrongly sense)
          p-self (wrong usual sense)
          prob (max 1.0e-300 (if fails? (* p-self (instead state usual sense look)) (- 1.0 p-self)))
          k1 [::wrong sense]
          c1 (get usual k1 {})
          d1 {k1 (assoc c1 fails? (inc (long (get c1 fails? 0))))}
          delta (if fails?
                  (let [k2 [::instead sense]
                        c2 (get usual k2 {})]
                    (assoc d1 k2 (assoc c2 look (inc (long (get c2 look 0))))))
                  d1)]
      [(- (Math/log prob)) delta])
    (let [ordered (vec (in-order (keys told)))
          n (count ordered)
          more (fn [delta by out]
                 (let [cur (if (contains? delta by) (get delta by) (get usual by {}))]
                   (assoc delta by (assoc cur out (inc (long (get cur out 0)))))))]
      (loop [i 0 prevs [] nats 0.0 delta {}]
        (if (= i n)
          [nats delta]
          (let [sense (nth ordered i)
                look (get told sense)
                fails? (contains? wrongly sense)
                [^double p-ok ^double p-fail ^doubles oks ^doubles fls] (sense-fail-step state usual sense look prevs told wrongly true)
                prob (max 1.0e-300 (if fails? p-fail p-ok))
                delta (-> delta
                          (more [::wrong sense] fails?)
                          (cond-> fails? (more [::instead sense] look)))
                delta (if (empty? prevs)
                        delta
                        (let [m (count prevs)
                              k0 [::wrong-ev sense :self]
                              v0 (+ (double (if (contains? delta k0) (get delta k0) (get usual k0 0.0)))
                                    (Math/log (max 1.0e-300 (if fails? (aget fls 0) (aget oks 0)))))
                              delta (assoc delta k0 v0)]
                          (loop [k 0 d delta]
                            (if (= k m)
                              d
                              (let [j (nth prevs k)
                                    fj (contains? wrongly j)
                                    d (cond-> (more d [::wrong-by sense j fj] fails?)
                                        (and fails? fj) (more [::instead-by sense j (get told j)] look))
                                    kj [::wrong-ev sense j]
                                    vj (+ (double (if (contains? d kj) (get d kj) (get usual kj 0.0)))
                                          (Math/log (max 1.0e-300 (if fails? (aget fls (inc k)) (aget oks (inc k))))))]
                                (recur (inc k) (assoc d kj vj)))))))]
            (recur (inc i) (conj prevs sense) (- nats (Math/log prob)) delta)))))))

(def ^:private wrong-tag? #{::wrong ::instead ::wrong-by ::instead-by ::wrong-ev})

(defn wrong-key?
  "Whether `k` is a bad-look tracking key inside `:usual`."
  [k]
  (and (vector? k) (contains? wrong-tag? (nth k 0 nil))))

(defn wrong-usual
  "Only the bad-look tracking entries of `usual`."
  [usual]
  (reduce-kv (fn [m k v] (if (wrong-key? k) (assoc m k v) m)) {} usual))

(defn prep-told
  "Precomputes per-sense failure tables for `(state, usual, told)` so repeated `wrongly` subsets
  (in `may-be-wrong` and `believed-of-nats`) need zero map lookups or `Math/exp` evaluations."
  [state usual told]
  (let [ordered (vec (in-order (keys told)))
        m (count ordered)
        ok0 (double-array m)
        fl0 (double-array m)
        w0 (double-array m)
        mm (* m m)
        wok0 (when (> m 1) (double-array mm))
        wfl0 (when (> m 1) (double-array mm))
        wok1 (when (> m 1) (double-array mm))
        wfl1 (when (> m 1) (double-array mm))]
    (dotimes [i m]
      (let [sense (nth ordered i)
            look (get told sense)
            p-self (wrong usual sense)
            i-self (instead state usual sense look)]
        (aset ok0 i (- 1.0 p-self))
        (aset fl0 i (* p-self i-self))
        (when (pos? i)
          (let [prevs (subvec ordered 0 i)
                ^doubles ws (wrong-weights-arr usual sense prevs)
                off (* i m)]
            (aset w0 i (aget ws 0))
            (dotimes [k i]
              (let [j (nth prevs k)
                    w (aget ws (inc k))
                    p0 (wrong-co (get usual [::wrong-by sense j false]) false)
                    p1 (wrong-co (get usual [::wrong-by sense j true]) true)
                    i1 (instead-by state usual sense j (get told j) look)
                    idx (+ off k)]
                (aset ^doubles wok0 idx (* w (- 1.0 p0)))
                (aset ^doubles wfl0 idx (* w (* p0 i-self)))
                (aset ^doubles wok1 idx (* w (- 1.0 p1)))
                (aset ^doubles wfl1 idx (* w (* p1 i1)))))))))
    {:state state :usual usual :told told :ordered ordered :m m
     :ok0 ok0 :fl0 fl0 :w0 w0 :wok0 wok0 :wfl0 wfl0 :wok1 wok1 :wfl1 wfl1}))

(defn believed-of-nats-prepped
  "Exact `^double` cost `(first (believed-of state usual told wrongly))` using precomputed `prep-told`,
  without allocating any updated `usual` or `delta` map."
  ^double [{:keys [state usual told ordered ^long m ^doubles ok0 ^doubles fl0 ^doubles w0
                   ^doubles wok0 ^doubles wfl0 ^doubles wok1 ^doubles wfl1]} wrongly]
  (cond
    (zero? m) 0.0
    (== m 1)
    (- (Math/log (max 1.0e-300 (if (contains? wrongly (nth ordered 0)) (aget fl0 0) (aget ok0 0)))))
    (> m 60)
    (double (first (believed-of-delta state usual told wrongly)))
    :else
    (let [wmask (loop [i 0 wm 0]
                  (if (= i m)
                    wm
                    (recur (inc i) (if (contains? wrongly (nth ordered i)) (bit-set wm i) wm))))]
      (loop [i 0 nats 0.0]
        (if (= i m)
          nats
          (let [fails? (bit-test wmask i)
                prob (if (zero? i)
                       (if fails? (aget fl0 0) (aget ok0 0))
                       (let [off (* i m)]
                         (if fails?
                           (loop [k 0 s (* (aget w0 i) (aget fl0 i))]
                             (if (= k i)
                               s
                               (recur (inc k) (+ s (if (bit-test wmask k)
                                                     (aget wfl1 (+ off k))
                                                     (aget wfl0 (+ off k)))))))
                           (loop [k 0 s (* (aget w0 i) (aget ok0 i))]
                             (if (= k i)
                               s
                               (recur (inc k) (+ s (if (bit-test wmask k)
                                                     (aget wok1 (+ off k))
                                                     (aget wok0 (+ off k))))))))))]
            (recur (inc i) (- nats (Math/log (max 1.0e-300 prob))))))))))

(defn may-be-wrong
  "Which senses may tell what is not so of what is `told`, and what that takes, [[nats #{sense ..}] ..], the likeliest first, but for those that take more than `most`."
  ([state usual told most]
   (may-be-wrong state usual told most nil))
  ([state usual told most prep]
   (let [m (count told)
         most (double most)]
     (cond
       (zero? m) ()
       (= 1 m)
       (let [[sense look] (first told)
             nats (if prep
                    (- (Math/log (max 1.0e-300 (aget ^doubles (:fl0 prep) 0))))
                    (- (Math/log (max 1.0e-300 (* (wrong usual sense) (instead state usual sense look))))))]
         (if (<= nats most) (list [nats #{sense}]) ()))
       (<= m 60)
       (let [{:keys [ordered ^doubles ok0 ^doubles fl0 ^doubles w0
                     ^doubles wok0 ^doubles wfl0 ^doubles wok1 ^doubles wfl1]} (or prep (prep-told state usual told))
             lb (double-array m)
             _ (dotimes [i m]
                 (if (zero? i)
                   (aset lb 0 (min (- (Math/log (max 1.0e-300 (aget ok0 0))))
                                   (- (Math/log (max 1.0e-300 (aget fl0 0))))))
                   (let [off (* i m)
                         w0i (aget w0 i)]
                     (loop [k 0 sok (* w0i (aget ok0 i)) sfl (* w0i (aget fl0 i))]
                       (if (= k i)
                         (aset lb i (min (- (Math/log (max 1.0e-300 sok)))
                                         (- (Math/log (max 1.0e-300 sfl)))))
                         (let [idx (+ off k)
                               ok-a (aget wok0 idx) ok-b (aget wok1 idx)
                               fl-a (aget wfl0 idx) fl-b (aget wfl1 idx)]
                           (recur (inc k)
                                  (+ sok (if (>= ok-a ok-b) ok-a ok-b))
                                  (+ sfl (if (>= fl-a fl-b) fl-a fl-b)))))))))
             suffix-lb (double-array (inc m))
             _ (loop [i (dec m) acc 0.0]
                 (when (>= i 0)
                   (let [acc (+ acc (aget lb i))]
                     (aset suffix-lb i acc)
                     (recur (dec i) acc))))
             max-expansions 512
             lim (+ most 1.0e-12)]
         (loop [open (sorted-set [(aget suffix-lb 0) 0.0 0 0])
                out []
                expanded 0]
           (if (or (empty? open) (>= expanded max-expansions))
             out
             (let [[^double f ^double g ^long i ^long wmask :as cur] (first open)
                   open (disj open cur)]
               (if (> f lim)
                 out
                 (if (= i m)
                   (recur open
                          (if (pos? wmask)
                            (let [ws (loop [k 0 s (transient #{})]
                                       (if (= k m)
                                         (persistent! s)
                                         (recur (inc k) (if (bit-test wmask k) (conj! s (nth ordered k)) s))))]
                              (conj out [g ws]))
                            out)
                          expanded)
                   (let [[p-ok p-fl]
                         (if (zero? i)
                           [(aget ok0 0) (aget fl0 0)]
                           (let [off (* i m)
                                 w0i (aget w0 i)]
                             (loop [k 0 sok (* w0i (aget ok0 i)) sfl (* w0i (aget fl0 i))]
                               (if (= k i)
                                 [sok sfl]
                                 (let [idx (+ off k)]
                                   (if (bit-test wmask k)
                                     (recur (inc k) (+ sok (aget wok1 idx)) (+ sfl (aget wfl1 idx)))
                                     (recur (inc k) (+ sok (aget wok0 idx)) (+ sfl (aget wfl0 idx)))))))))
                         c-ok (- (Math/log (max 1.0e-300 (double p-ok))))
                         c-fl (- (Math/log (max 1.0e-300 (double p-fl))))
                         rem-lb (aget suffix-lb (inc i))
                         g-ok (+ g c-ok) f-ok (+ g-ok rem-lb)
                         g-fl (+ g c-fl) f-fl (+ g-fl rem-lb)
                         open (cond-> open
                                (<= f-ok lim) (conj [f-ok g-ok (inc i) wmask])
                                (<= f-fl lim) (conj [f-fl g-fl (inc i) (bit-set wmask i)]))]
                     (recur open out (inc expanded)))))))))
       :else
       (let [ordered (vec (in-order (keys told)))
             lb (double-array m)
             _ (dotimes [i m]
                 (let [sense (nth ordered i)
                       look (get told sense)
                       p-self (wrong usual sense)
                       i-self (instead state usual sense look)]
                   (if (zero? i)
                     (aset lb i (min (- (Math/log (max 1.0e-300 (- 1.0 p-self))))
                                     (- (Math/log (max 1.0e-300 (* p-self i-self))))))
                     (let [prevs (subvec ordered 0 i)
                           ^doubles ws (wrong-weights-arr usual sense prevs)
                           w0 (aget ws 0)
                           [max-ok max-fl]
                           (loop [k 0 sok (* w0 (- 1.0 p-self)) sfl (* w0 (* p-self i-self))]
                             (if (= k i)
                               [sok sfl]
                               (let [j (nth prevs k)
                                     w (aget ws (inc k))
                                     p0 (wrong-co (get usual [::wrong-by sense j false]) false)
                                     p1 (wrong-co (get usual [::wrong-by sense j true]) true)
                                     i1 (instead-by state usual sense j (get told j) look)]
                                 (recur (inc k)
                                        (+ sok (* w (- 1.0 (min p0 p1))))
                                        (+ sfl (* w (max (* p0 i-self) (* p1 i1))))))))]
                       (aset lb i (min (- (Math/log (max 1.0e-300 (double max-ok))))
                                       (- (Math/log (max 1.0e-300 (double max-fl))))))))))
             suffix-lb (double-array (inc m))
             _ (loop [i (dec m) acc 0.0]
                 (when (>= i 0)
                   (let [acc (+ acc (aget lb i))]
                     (aset suffix-lb i acc)
                     (recur (dec i) acc))))
             max-expansions 512]
         (loop [open (sorted-set [(aget suffix-lb 0) 0.0 0 []])
                out []
                expanded 0]
           (if (or (empty? open) (>= expanded max-expansions))
             out
             (let [[^double f ^double g ^long i widxs :as cur] (first open)
                   open (disj open cur)]
               (if (> f (+ most 1.0e-12))
                 out
                 (if (= i m)
                   (recur open (if (seq widxs) (conj out [g (into #{} (map #(nth ordered %)) widxs)]) out) expanded)
                   (let [sense (nth ordered i)
                         look (get told sense)
                         prevs (subvec ordered 0 i)
                         wset (into #{} (map #(nth ordered %)) widxs)
                         [^double p-ok ^double p-fl] (sense-fail-step state usual sense look prevs told wset false)
                         c-ok (- (Math/log (max 1.0e-300 p-ok)))
                         c-fl (- (Math/log (max 1.0e-300 p-fl)))
                         rem-lb (aget suffix-lb (inc i))
                         g-ok (+ g c-ok) f-ok (+ g-ok rem-lb)
                         g-fl (+ g c-fl) f-fl (+ g-fl rem-lb)
                         open (cond-> open
                                (<= f-ok (+ most 1.0e-12)) (conj [f-ok g-ok (inc i) widxs])
                                (<= f-fl (+ most 1.0e-12)) (conj [f-fl g-fl (inc i) (conj widxs i)]))]
                     (recur open out (inc expanded)))))))))))))

;; What a place shows, by sense and back. What was never met is `:other`.

(defn shown "What a place shows as this look, {sense look}, as far as anything told it." [state look]
  (if (or (map? look) (several? state))
    (or look {})
    (let [ps (of-place state)]
      (if (seq ps) {(first ps) look} {}))))

(defn look-of "The look of a place that shows this, {sense look}." [state shown] (if (several? state) shown (val (first shown))))

(defn unmet? "Whether this is no look that is known, but `:other`, one that was never met there. Of several senses that may be so for any." [look] (or (= :other look) (and (map? look) (some #{:other} (vals look)) true)))

(defn keys-of "The keys by which a look is indexed: [sense look] for each sense if several tell it, else [look]." [look]
  (if (map? look) (mapv vec look) [look]))

(defn agree? "Whether two looks may be the same: no sense tells one thing in one of them and another in the other, and some sense tells of both." [a b]
  (if (and (map? a) (map? b)) (and (some #(contains? b %) (keys a)) (every? (fn [[sense look]] (= look (get b sense look))) a)) (= a b)))
(defn found-by "All that is kept `by-look`, {key #{..}}, for any sense of a look." [by-look look]
  (if (map? look) (into #{} (mapcat #(get by-look %)) (keys-of look)) (get by-look look)))

(defn one-of? "Whether one of some looks that are asked for is this one, as far as it asks." [looks look]
  (if (map? look) (boolean (some (fn [asked] (every? (fn [[sense is]] (= is (get look sense))) asked)) looks)) (contains? looks look)))

(defn as-asked
  "Which of the looks that some rules are said of a place may show, by all that it `shows`, #{look ..}. If too
  few senses told anything to say that is not known, nil."
  [asked shows]
  (if-not (and (some map? shows) (some map? asked)) shows
          (reduce (fn [all look] (let [is (filter (fn [of] (and (map? of) (every? (fn [[sense is]] (= is (get look sense))) of))) asked)]
                                   (cond (seq is) (into all is) (some (partial agree? look) asked) (reduced nil) :else (conj all look)))) #{} shows)))

(defn to-compare
  "The looks of some moments as they can be compared: each by those senses that told something at most of them,
  and nil if one of these told nothing then."
  [looks]
  (if-not (some map? looks) looks
          (let [told (filter some? looks) often (frequencies (mapcat keys told)) by (or (seq (for [[sense n] often :when (<= (count told) (* 2 (long n)))] sense)) (keys often))]
            (mapv (fn [look] (when (every? #(contains? look %) by) (select-keys look by))) looks))))

(defn same-as "Marker that a sense stayed equal to its hidden `:other` look, which was `look`." [look] (list ::same look))
(defn same? "Whether `look` is a `same-as` marker." [look] (and (seq? look) (= ::same (first look))))
(defn real-look "The actual look value, unwrapping any `same-as` marker." [look] (if (same? look) (second look) look))

(defn all-along-ways
  "All ways a supposed `was` (with `:other` on some senses) may have been `look` all along on a subset
  of those senses, [[along as-if p] ..] with probabilities summing to 1. nil if none."
  [state was look met]
  (if (map? was)
    (let [by (fn [sense] (into #{} (keep #(get % sense)) met))
          those (filterv (fn [sense]
                           (let [now (get look sense)]
                             (and (= :other (was sense)) now (not= :other now) (not (contains? (by sense) now)))))
                         (keys was))]
      (when (seq those)
        (reduce (fn [ways sense]
                  (let [p (/ 1.0 (max 1.0 (double (- (inc (long (how-many state sense))) (count (disj (by sense) :other))))))
                        q (- 1.0 p)
                        v (get look sense)]
                    (into [] (mapcat (fn [[along as-if prob]]
                                       (cond-> []
                                         (pos? p) (conj [(assoc along sense v) (assoc as-if sense (same-as v)) (* (double prob) p)])
                                         (pos? q) (conj [along as-if (* (double prob) q)]))))
                          ways)))
                [[was look 1.0]] those)))
    (when (and (= :other was) (not (contains? met look)))
      (let [p (/ 1.0 (double (- (inc (long (how-many state))) (count met)))) q (- 1.0 p)]
        (cond-> [[look was p]] (pos? q) (conj [was look q]))))))

(defn all-along
  "What a place may have shown all along, if by what is supposed it `was` one that was never `met` there, and now tells
  this look: [look as-if how-likely], `as-if` being that it still shows what was never met. nil if it tells nothing of that."
  [state was look met]
  (first (all-along-ways state was look met)))

(defn features "How likely each sense tells what of a place, {sense {look p}}, by how likely the place has each look, {look p}." [state likely]
  (if (empty? likely)
    {}
    (if (not (several? state))
      (let [ps (of-place state)]
        (if (seq ps)
          (let [s0 (first ps)]
            (if (reduce-kv (fn [_ k v] (if (or (map? k) (not (float? v))) (reduced false) true)) true likely)
              {s0 likely}
              (reduce-kv (fn [all look p] (reduce-kv (fn [all sense look] (update-in all [sense look] (fnil + 0.0) p)) all (shown state look))) {} likely)))
          {}))
      (reduce-kv (fn [all look p] (reduce-kv (fn [all sense look] (update-in all [sense look] (fnil + 0.0) p)) all (shown state look))) {} likely))))

(defn looks-of
  "How likely a place has each look, {look p}, by what is told of it, {sense {look p}}, each sense for itself."
  [{:keys [its-own] :as state} features]
  (let [told (if (empty? its-own) features (reduce dissoc features its-own))]
    (if (several? state)
      (reduce-kv (fn [likely sense looks] (into {} (for [[shown p] likely [look q] looks :when (pos? (double q))] [(assoc shown sense look) (* (double p) (double q))]))) {{} 1.0} told)
      (val (first told)))))
