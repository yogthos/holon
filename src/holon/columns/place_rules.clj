(ns holon.columns.place-rules
  "What signals do at a place, and what a place shows: how likely each outcome is, by
  what is known of the place, of what stands there, and of the signal anywhere.

  All that is known of a place are its rows, {[look signal] {outcome times}}: what came
  of a signal while the place showed a look. An outcome is

  - a look: the agent stayed, and this is what the place showed then;
  - `:step`: it went where the rules of the frame lead (`frame-topology`);
  - `[:to frame place]`: it went anywhere else;
  - `:out`: it was gone, and nobody told where to.

  `[nil ::first]` tells what the place showed when the agent came for the first time in
  a visit, `[look nil]` what it showed when the agent came back to it, and `[nil ::left]`,
  as long as that is not known yet, how the agent left it. A signal that was given
  somewhere else may do something here as well. That is told by a row of its own once the agent
  comes back and sees it, `[look [::from moment]]`, a moment telling which one it is and where
  it was given (`reached`). If several came since then nobody saw which of them did what. The row
  has them all, `[look [::from moment ..]]`, and only tells what came of them together (`several?`).

  The agent shows something itself (`senses`), and what a signal does may depend on it. So
  a row also has what the agent showed when the signal came, [look signal had]. What the
  signal did to that is told by a row of its own, [[look sense was] signal others], with what
  the agent showed after it by one sense as the outcome. What a signal brings besides, like
  something to eat, is told by a row for each such thing, [[look what] signal had]. That may be by
  chance where all else is not, so how sure it is, is learned for each. Which of what it `had` made the
  difference, if any, is asked of all rows of a place that are of the same look and signal
  (`guarded-cost`). It may as well depend on what another place shows. If it does is asked in
  the same way, and that is in what it `had` as `[::there moment]`, a moment telling which one.

  If several senses tell what a place shows a look is {sense look}, of all that told something, and the
  rows are asked for in parts (`parted`), one for each sense: [[::at sense was] signal others], as those of the
  agent, and [[:stay] signal others] for whether it stayed at all. What another sense told before is
  one of the others by `[::at sense]`, and what one that comes before it in order tells now by `[::now sense]`. So a
  sense that told nothing is not in it, and all others count. How much a sense goes by what another one tells now,
  wherever it is, is learned, `:goes-by`: then it tells that once more, and nothing of the place.

  A row is not a rule that holds or does not. How sure it is what comes of a signal is
  told by how often it came. What a place does not tell yet, the frame that stands there
  does, and what that does not tell, what the signal does anywhere (`anywhere`). Nothing
  is kept here: who files what was sensed has the rows (`frames`)."
  (:require [holon.columns.frame-topology :as topology]
            [holon.columns.senses :as senses]
            [holon.free-energy :as fe]))

;; --------------------------------------------------------------- rows and outcomes

(defn plus
  "The table with what `rows` tell, or without it if `sign` is -1."
  [table rows sign]
  (reduce-kv (fn [table row outs]
               (let [now (reduce-kv (fn [o out n] (let [c (+ (long (get o out 0)) (* (long sign) (long n)))] (if (zero? c) (dissoc o out) (assoc o out c)))) (get table row {}) outs)]
                 (if (empty? now) (dissoc table row) (assoc table row now))))
             table rows))

(defn row "The row of a place for a signal that came while it showed the look and the agent `had` that." [look signal had] (if (empty? had) [look signal] [look signal had]))
(defn bare "A row without what the agent showed, by which those go together that only differ in that." [row] (if (= 3 (count row)) (subvec row 0 2) row))
(defn- of-agent? "Whether a row tells what became of the agent, and not of the place." [[look]] (and (vector? look) (= 3 (count look)) (not= ::at (first look))))
(defn- of-place? "Whether a row tells what one of several senses tells of the place (`in-parts`)." [[look]] (and (vector? look) (= ::at (first look))))
(defn brings? "Whether a row tells what a signal brought." [[look]] (and (vector? look) (= 2 (count look))))
(defn by-had "The rows that go together, with what came by what the agent showed: {[look signal] {had outs}}." [rows] (reduce-kv (fn [m row outs] (assoc-in m [(bare row) (nth row 2 nil)] outs)) {} rows))
(defn alone? "Whether what a signal does is only told by what the place shows, that by one sense, and rows have nothing else." [{:keys [its-own ties] :as state}] (and (empty? its-own) (not (senses/several? state)) (not-any? #(= :asks (first %)) ties)))
(defn- of-other? "Whether something that the agent `had` is what another place shows, and nothing of its own." [sense] (vector? sense))
(defn- here "Which sense of the same place it is that something the agent `had` tells of, if it does." [sense] (when (and (vector? sense) (contains? #{::at ::now} (first sense))) (peek sense)))
(defn- looks-known "How many looks there are of something that the agent `had`." [state sense] (senses/how-many state (or (here sense) (when-not (of-other? sense) sense))))
(defn- now? "Whether that is what another sense of the place tells now." [sense] (and (vector? sense) (= ::now (first sense))))
(defn- asked-by "By what it may differ what comes of a signal: by all senses of the agent, by what other ones told of the place before, and by other places." [{:keys [its-own]} hads] (into (set its-own) (comp (mapcat keys) (filter of-other?) (remove now?)) hads))
(defn- before-now "What came of a row, {had outs}, without what other senses tell now." [by-had] (reduce-kv (fn [m had outs] (update m (not-empty (into {} (remove (comp now? key)) had)) (partial merge-with +) outs)) {} by-had))
(defn led-by "The row that tells where a signal leads from a place (`in-parts`)." [[look signal :as row]] (if (map? look) [[:stay] signal] (bare row)))
(defn from? "Whether a signal was given somewhere else than where it did something." [signal] (and (vector? signal) (= ::from (first signal))))
(defn several? "Whether a row tells what came of several such signals together. That is asked by what each of them does." [[_ signal]] (and (from? signal) (< 2 (count signal))))
(defn unseen? "Whether a row tells what a place shows once a signal was given there in the dark." [[_ signal]] (and (from? signal) (some #{::unseen} signal)))
(defn- one-by-one "The rows without those that tell what came of several signals together." [rows] (reduce-kv (fn [m row _] (if (several? row) (dissoc m row) m)) rows rows))

(defn- as-had "What is told of a place, {sense look}, as something that the agent `had`." [as shown had] (reduce-kv (fn [had sense look] (assoc had [as sense] look)) (or had {}) shown))
(defn in-parts
  "What came once of a row of a place that several senses tell of, for each of these, and whether the agent stayed: [[row out] ..].
  What a sense tells that told nothing before is as what it tells first. Of one that tells nothing now nothing is told."
  [[look signal had] out]
  (if (vector? look) [[(row (into [nil] (rest look)) signal (as-had ::at (when (map? (first look)) (first look)) had)) out]] ; of the agent, or what a signal brought
      (let [stays? (map? out) of-first? (nil? look)]
        (into (if (or (nil? signal) (= ::first signal) (from? signal)) [] [[(row [:stay] signal (as-had ::at look had)) (if stays? :stay out)]])
              (when stays?
                (loop [[sense & more] (sort-by str (keys out)) now {} parts []]
                  (if (nil? sense) parts
                      (recur more (assoc now sense (out sense))
                             (conj parts [(row [::at sense (get look sense)] (if (or of-first? (contains? look sense)) signal ::first) (as-had ::now now (as-had ::at (dissoc look sense) had))) (out sense)])))))))))

(defn parted "The rows of a place in parts, if several senses tell of it (`in-parts`)." [state rows]
  (if-not (and rows (senses/several? state)) rows
          (reduce-kv (fn [m [look signal :as row] outs]
                       (cond (= ::left signal) m
                             (and (vector? look) (not (map? (first look)))) (assoc m row outs) ; they are already
                             :else (reduce-kv (fn [m out n] (reduce (fn [m [row out]] (update-in m [row out] (fnil + 0) n)) m (in-parts row out))) m outs)))
                     {} rows)))
(defn together "The rows of a place as their costs are asked for: those that go together as one, if something is told besides what the place shows." [{:keys [ties priced] :as state} rows]
  (let [as-asked (fn [] (let [rows (if (empty? ties) rows (one-by-one rows))] (if (and rows (not (alone? state))) (by-had (parted state rows)) rows)))]
    ;; to take rows apart is asked for the same ones again and again
    (if-not (and priced rows (senses/several? state)) (as-asked)
            (let [asked [::together rows]] (or (get @priced asked) (let [rows (as-asked)] (vswap! priced assoc asked rows) rows))))))
(defn came
  "All that came of a signal while a place showed the look, whatever the agent showed."
  [rows row]
  (if (= 2 (count row)) (get rows row) (let [row (bare row)] (reduce-kv (fn [sum other outs] (if (= row (bare other)) (merge-with + sum outs) sum)) nil rows))))

(defn- total ^double [outs] (double (reduce-kv (fn [sum _ n] (+ (long sum) (long n))) 0 (or outs {}))))

(defn gone? "Whether the agent was at another place then." [out] (or (= out :step) (= out :out) (vector? out)))

(defn kind
  "What an outcome is, whatever the look. If several senses told it, it is the same if all that told of both have it so."
  [[look _ :as row] out]
  (cond (brings? row) out (and (map? look) (map? out)) (if (every? (fn [[sense now]] (= now (get look sense now))) out) :same :other) (= out (if (vector? look) (peek look) look)) :same (vector? out) :link (gone? out) out :else :other))

(defn shown
  "All looks in the rows of a place: the places of the frame that stands there."
  [table]
  (reduce-kv (fn [s [look _] outs] (if (vector? look) s (into (if look (conj s look) s) (remove gone?) (keys outs)))) #{} table))

(defn left "What a place shows at the end of a piece, by its rows there." [rows] (key (first (get rows [nil ::left]))))

(defn since "The signals that came to a place since the agent left it, one after the other." [was] (when (map? was) (let [since (:since was)] (when (vector? since) since)))) ; else it is a look
(defn reached
  "How a place was left, once a signal came there that was given at another place: {:was look
  :since [signal ..]}. What they did is not known until the agent comes there."
  [was signal] (update (if (since was) was {:was was :since []}) :since conj signal))
(defn coming
  "The row that tells what a place shows when the agent comes there, by how it was left. If it was not there yet
  that is what it shows at first, unless signals did something there from elsewhere."
  [was]
  (let [since (since was) was (if since (:was was) was)]
    (if (and (nil? was) (every? #(= ::unseen (peek %)) since)) [nil ::first] [was (when since (into [::from] (mapcat rest) since))])))

(defn never-seen? "Whether a row tells what a place shows that something was done to before the agent came there in a visit." [[was signal]] (and (nil? was) (from? signal)))

(defn after
  "The rows of a place in a piece as they count if an earlier piece of the visit
  left it showing `was`, nil if there is none. What it shows when the agent comes
  is told by that then, and not as for the first time."
  [rows was]
  (let [found (when was (get rows [nil ::first])) rows (dissoc rows [nil ::left])] (if found (plus (dissoc rows [nil ::first]) {(coming was) found} 1) rows)))

(defn plain "The rows as what stands there tells them: the agent was gone, wherever it went." [rows] (update-vals (one-by-one rows) (fn [outs] (if (some gone? (keys outs)) (reduce-kv (fn [m out n] (update m (if (gone? out) :out out) (fnil + 0) n)) {} outs) outs))))

(defn found "What a place shows when the agent comes for the first time, mostly." [rows] (when-let [outs (get rows [nil ::first])] (key (apply max-key val outs))))
(defn all-found "What each place shows then, {place look}." [table] (reduce-kv (fn [m at rows] (if-let [look (found rows)] (assoc m at look) m)) {} table))

;; -------------------------------------------- how likely, if nothing is known there

(defn as-usual
  "By what the usual outcomes of a signal are known. Those where the rules name it are
  others than those where it is a link."
  [rules signal] (if (or (contains? #{nil ::first} signal) (topology/names? rules signal)) signal [signal]))

(defn- by-others "What a sense may go by of what others tell now, [[::by sense other look] ..], if a row is of one." [[look _ had :as row]]
  (when (of-place? row) (for [[as told] had :when (and (vector? as) (= ::now (first as)))] [::by (nth look 1) (peek as) told])))

(defn usual-of
  "What usually comes of the signals of some rows, by all that is `usual`."
  [state usual rules rows]
  (select-keys usual (mapcat (fn [[look signal :as row]]
                               (cond (= ::first signal) (by-others row)
                                     (of-place? row) (into [[(nth look 1) signal] (as-usual rules signal)] (by-others row))
                                     (of-agent? row) [[(nth look 1) signal] [(nth look 1) (nth look 2) signal]]
                                     (brings? row) [[::brings (peek look)] [::brings (peek look) signal]]
                                     :else [(as-usual rules signal)])) (keys (parted state rows)))))

(defn noted
  "What is `usual` once this came of a row. What the agent shows itself is known by what it
  was, wherever it is, and if it never was that by whether a signal changes it. What signals bring
  is known by the signal, and if that never came by what any of them does."
  [usual rules [look signal :as row] out]
  (let [[_ of was] (when (vector? look) look) more (fn [usual by out] (update-in usual [by out] (fnil inc 0)))]
    (cond (of-agent? row) (-> usual (more [of was signal] out) (more [of signal] (kind row out)))
          (brings? row) (-> usual (more [::brings of signal] out) (more [::brings of] out))
          :else (more usual (as-usual rules signal) (kind row out)))))

(defn noted-in-parts
  "The same for what several senses told of a place: what became of it as a whole, unless that is `known?`, and by each for itself
  whether a signal changes it, but for those parts of it that are. What a sense told is noted by what others told then as well."
  [usual rules row out known?]
  (reduce (fn [usual [[[_ of was] signal :as row] out]]
            (if (or (not (of-place? row)) (known? row out)) usual
                (reduce (fn [usual by] (update-in usual [by out] (fnil inc 0))) (if (= ::first signal) usual (update-in usual [[of signal] (if (= was out) :same :other)] (fnil inc 0))) (by-others row))))
          (if (known? row out) usual (noted usual rules row out)) (in-parts row out)))

(defn found-with
  "What it takes that the agent shows this when it finds itself somewhere, `gets` {sense
  look}, and what is `usual` then: [nats usual]. It may be what it was at other times, or any look."
  [{:keys [usual] :as state} gets]
  (reduce-kv (fn [[nats usual] sense look]
               (let [came (get usual [sense ::first] {})]
                 [(- (double nats) (Math/log (/ (+ (double (get came look 0)) (/ 1.0 (inc (double (senses/how-many state sense))))) (+ (total came) 1.0)))) (update-in usual [[sense ::first] look] (fnil inc 0))]))
             [0.0 usual] gets))

(defn- of-agent
  "How likely the agent shows something after a signal, wherever it is."
  ^double [{:keys [usual] :as state} [[_ sense was] signal :as row] out]
  (let [came (get usual [sense was signal] {}) kinds (get usual [sense signal] {}) k (kind row out)
        p (/ (+ (double (get kinds k 0)) 0.5) (+ (total kinds) 1.0))]
    (/ (+ (double (get came out 0)) (if (= k :same) p (/ p (max 1.0 (double (senses/how-many state sense)))))) (+ (total came) 1.0))))

(defn- of-place
  "How likely one of several senses tells something of a place after a signal, wherever that is: any look when it tells something for
  the first time. Then it is changed as often as the signal changes that sense, and if that is not known as often as it changes a place at all."
  ^double [{:keys [usual rules] :as state} [[_ sense was] signal] out]
  (let [looks (double (senses/how-many state sense))]
    (if (or (nil? was) (= ::first signal)) (/ 1.0 (inc looks))
        (let [{:keys [same other] :or {same 0 other 0}} (get usual (as-usual rules signal)) open (if (or (nil? signal) (from? signal)) 0.5 (/ 1.0 3.0)) any (/ (+ (double other) open) (+ (double same) (double other) (* 2.0 open)))
              kinds (get usual [sense signal] {}) changed (/ (+ (double (get kinds :other 0)) any) (+ (total kinds) 1.0))]
          (if (= was out) (- 1.0 changed) (/ changed (max 1.0 looks)))))))

(defn- of-signal
  "How likely a signal brings something, wherever it is given."
  ^double [{:keys [usual] :as state} [[_ what] signal] out]
  (let [came (get usual [::brings what signal] {}) any (get usual [::brings what] {}) p (/ (+ (double (get any out 0)) (/ 1.0 (inc (double (senses/values-known state what))))) (+ (total any) 1.0))]
    (/ (+ (double (get came out 0)) p) (+ (total came) 1.0))))

(defn anywhere
  "How likely an outcome is as far as nothing is known but what usually comes of
  the signal in a frame with those `:rules`. Where the agent went if it is gone, is
  another question (`how`)."
  ^double [{:keys [usual rules] :as state} [look signal :as row] out]
  (let [known (double (senses/how-many state))]
    (cond
      (map? out) (reduce (fn [p [row out]] (* (double p) (anywhere state row out))) 1.0 (in-parts row out))
      (of-agent? row) (of-agent state row out)
      (of-place? row) (of-place state row out)
      (brings? row) (of-signal state row out)
      (= signal ::first) (/ 1.0 (inc known)) ; as any look, or one never met
      :else
      (let [came (get usual (as-usual rules signal) {}) kinds (if (or (nil? signal) (from? signal)) 2.0 3.0) k (kind row out)
            stay? (= [:stay] look) n (cond (gone? out) (+ (long (get came :step 0)) (long (get came :link 0))) stay? (+ (long (get came :same 0)) (long (get came :other 0))) :else (long (get came k 0)))
            p (/ (+ (double n) (/ (if (and stay? (= :stay out)) 2.0 1.0) kinds)) (+ (total came) 1.0))]
        (if (= k :other) (/ p (max 1.0 known)) p))))) ; as any but the one it was, or one never met

(defn- how
  "How likely it was a step by the rules, or a way to somewhere else, given that
  the agent was gone."
  ^double [{:keys [usual rules]} signal out]
  (let [link? (vector? out) {:keys [step link] :or {step 0 link 0}} (get usual signal)]
    (cond (not (topology/names? rules signal)) (if link? 1.0 0.0)
          :else (/ (+ (double (if link? link step)) 0.5) (+ (double step) (double link) 1.0)))))

(defn- way
  "How likely it is that the agent went like that, once it is gone. `to` tells
  how likely a place is."
  ^double [state to [_ signal :as row] out]
  (if (vector? out) (* (how state signal out) (double (to row out))) (how state signal out)))

(defn usually
  "How likely an outcome is at a place if nothing is known."
  ^double [state to row out]
  (if (gone? out) (* (anywhere state row out) (way state to row out)) (anywhere state row out)))

;; ----------------------------------------------- how likely, by what came of it before

(def ^:private doubts "How much a first time may leave open. How likely each is, is learned." [0.001 0.01 0.1 1.0])
(def unsure "How likely each of the doubts is to begin with." (mapv (constantly (/ 1.0 (count doubts))) doubts))
(def ^:private of-chance "The same for what signals bring. That may be by chance wherever it is, and then no place tells much of itself." (into doubts [10.0 100.0]))
(def ^:private rather-sure "How likely each of these is to begin with. Mostly it is the place that makes a difference." (into (mapv #(* 0.9 (double %)) unsure) [0.05 0.05]))

(defn as-sure
  "The level with how much doubt is due where such a row is asked. What signals bring may be by chance,
  and that is no reason to doubt all else."
  [{:keys [by-chance goes-by] :as level} [look :as row]]
  (cond (brings? row) (assoc level :doubts (get by-chance (peek look) rather-sure))
        (of-place? row) (assoc level :of-sense [(nth look 1) (get goes-by (nth look 1))])
        :else level))

(defn rising
  "log of x (x + 1) .. for so many."
  ^double [x times]
  (let [times (long times) x (double x)] (loop [i 0 p 1.0 sum 0.0] (if (= i times) (+ sum (Math/log p)) (if (< p 1.0e200) (recur (inc i) (* p (+ x i)) sum) (recur i 1.0 (+ sum (Math/log p))))))))

(defn- runs-of
  "How likely the outcomes of a row are, one after the other, if `known` came of
  it before, for each of the `doubts`, as logarithms: a long run is less likely than any number can tell."
  [doubts known outs base]
  (let [n (total known) parts (reduce-kv (fn [parts out times] (conj parts [(double (get known out 0)) (double (base out)) (long times)])) [] outs)]
    (mapv (fn [doubt]
            (let [doubt (double doubt)]
              (loop [i 0 n n sum 0.0]
                (if (= i (count parts)) sum
                    (let [[had open times] (nth parts i)] (recur (inc i) (+ n (double times)) (+ sum (- (rising (+ (double had) (* doubt (double open))) times) (rising (+ n doubt) times)))))))))
          doubts)))

(defn- once-cost "The `run-cost` of a single outcome, which is most of what is asked." ^double [ws doubts known out base]
  (let [n (total known) had (double (get known out 0)) open (double (base out))]
    (loop [i 0 sum 0.0] (if (= i (count ws)) (- (Math/log sum)) (let [doubt (double (nth doubts i))] (recur (inc i) (+ sum (* (double (nth ws i)) (/ (+ had (* doubt open)) (+ n doubt))))))))))

(defn run-cost
  "How surprising the outcomes of a row are after `known`, in a level. `base`
  tells how likely one is if nothing is known. The level has as many `:doubts` as are due
  for such a row (`as-sure`)."
  ^double [level known outs base]
  (let [ws (:doubts level) doubts (if (= (count ws) (count doubts)) doubts of-chance) [out times] (when (= 1 (count outs)) (first outs))]
    (if (= 1 times) (once-cost ws doubts known out base)
        (let [runs (runs-of doubts known outs base) top (double (reduce max runs))]
          (loop [i 0 sum 0.0] (if (= i (count runs)) (- (+ top (Math/log sum))) (recur (inc i) (+ sum (* (double (nth ws i)) (Math/exp (- (double (nth runs i)) top)))))))))))

;; --------------------------------------------- whether what the agent showed matters

(def ^:private guards "How often what comes of a signal may depend on what the agent shows. How likely each is, is learned." [0.01 0.03 0.1 0.3])

(defn guards-at-most
  "On how many senses together it may depend what comes of a signal, of so many: as many as are `:asked` for, `:guards`, `:all`
  being no limit, and two if nothing is said. Each one more takes as many times longer as there are senses."
  [{:keys [asked]} n] (let [most (get asked :guards 2)] (if (= :all most) n (min (long n) (long most)))))

(defn- set-apart
  "The ways in which it may make a difference what the agent had `by` one of its senses, for some
  `hads`: [[how-likely sense [hads ..]] ..]. Either each look is told apart, or one from all
  others. If that is one that none of these had, it makes no difference between them."
  [state {:keys [guarded]} by hads]
  (for [sense by :let [by-look (group-by #(get % sense) hads) n (count by-look) all (double (max n (looks-known state sense)))]
        [p parts] (case n 1 [[1.0 [hads]]] 2 [[(+ 0.5 (/ 1.0 all)) (vals by-look)] [(- 0.5 (/ 1.0 all)) [hads]]]
                        (concat [[0.5 (vals by-look)] [(* 0.5 (- 1.0 (/ (double n) all))) [hads]]] (for [[look with] by-look] [(/ 0.5 all) [with (remove #(= look (get % sense)) hads)]])))
        :when (pos? (double p))]
    [(/ (* (double guarded) (double p)) (double (count by))) sense parts]))

(declare depending)

(defn- each-way
  "The ways in which what came may depend on what the agent had, for some `hads`, [[nats sense
  [hads ..]] ..]: on nothing, which names no sense, or on one of them and then, within each part
  that it makes, on one more, `left` of them in all. `nats` tells how surprising all that came
  is by that way, and `cost` how surprising what came with some hads is if there was no
  difference between them."
  [state {:keys [guarded] :as level} cost by left hads]
  (cons [(- (double (cost hads)) (Math/log (- 1.0 (double guarded)))) nil [hads]]
        (for [[p sense parts] (set-apart state level by hads)] [(- (double (reduce + (map #(depending state level cost (disj by sense) (dec (long left)) %) parts))) (Math/log (double p))) sense parts])))

(defn- alike? "Whether there is nothing to ask of what the agent `hads`." [by left hads] (or (nil? (next hads)) (empty? by) (zero? (long left))))

(defn- depending
  "How surprising what came is in whichever way it depends on what the agent `hads`. What is
  not known yet makes no way likelier, so it does not matter in which order all came."
  ^double [state level cost by left hads]
  (if (alike? by left hads) (double (cost hads)) (- (double (fe/log-sum-exp (map (comp - first) (each-way state level cost by left hads)))))))

(defn- in-one [by-had hads] (reduce (fn [sum had] (merge-with + sum (get by-had had))) {} hads))

(defn- once-each
  "What a function gives for some of what the agent `hads`, worked out once for each. There are many
  ways to tell them apart, and most come to the same parts."
  [hads f]
  (let [number (into {} (map-indexed (fn [i had] [had i])) hads) found (volatile! {})]
    (fn [part] (let [those (mapv number part)] (or (get @found those) (let [nats (f part)] (vswap! found assoc those nats) nats))))))

(defn- in-part "How surprising it is that `known` came of a signal and then `outs`, both {had outs}, by what the agent `hads`, if that makes no difference." [level known outs base hads]
  (let [base (memoize base)] (once-each hads (fn [hads] (let [before (in-one known hads)] (+ (run-cost level nil before base) (run-cost level before (in-one outs hads) base)))))))

(defn- all-cost "The same in whichever way it depends on what the agent `hads`." ^double [state level known outs base hads]
  (let [by (asked-by state hads)] (depending state level (in-part level known outs base hads) by (guards-at-most state (count by)) hads)))

(defn- as-told-by
  "How surprising all that came of a row is, {had outs}, if a sense only tells again what each of the `others` does, {other nats}."
  [{:keys [usual] :as state} sense others by-had]
  (let [n (inc (double (senses/how-many state sense)))]
    (into {} (for [other others]
               [other (- (double (reduce-kv (fn [sum had outs]
                                              (let [came (if-let [told (get had [::now other])] (get usual [::by sense other told] {}) {}) all (inc (total came))]
                                                (reduce-kv (fn [sum out times] (+ (double sum) (* (long times) (Math/log (/ (+ (double (get came out 0)) (/ 1.0 n)) all))))) sum outs)))
                                            0.0 by-had)))]))))
(defn- told-now "Which other senses told something with what came of a row, {had outs}." [by-had] (into (sorted-set-by #(compare (str %1) (str %2))) (comp (mapcat keys) (filter now?) (map peek)) (keys by-had)))
(defn- shares-of "How much a sense goes by the place, nil, and by each of the others that told something with it, {other p}." [goes-by others]
  (let [known (or goes-by {}) n (count others)] (if (zero? n) {nil 1.0} (let [each (into {nil (get known nil 0.5)} (map (fn [other] [other (get known other (/ 0.5 n))])) others) all (double (reduce + (vals each)))] (update-vals each #(/ (double %) all))))))

(defn- in-either-way "How surprising all that came of a row of a sense is, if it goes by the place for so many nats, or by another sense." ^double [state [sense goes-by] of-place by-had]
  (let [others (told-now by-had)]
    (if (empty? others) (double of-place)
        (let [shares (shares-of goes-by others)] (- (double (fe/log-sum-exp (cons (- (Math/log (double (shares nil))) (double of-place)) (map (fn [[other nats]] (- (Math/log (double (shares other))) (double nats))) (as-told-by state sense others by-had))))))))))

(defn- once-told
  "How surprising a single outcome of a row of a sense is if nothing is known of that row: most of what is asked (`in-either-way`)."
  ^double [{:keys [usual] :as state} [sense goes-by] had out base]
  (let [others (into [] (comp (filter now?) (map peek)) (keys had)) p (double (base out))]
    (if (empty? others) (- (Math/log p))
        (let [known (or goes-by {}) n (count others) new (/ 0.5 n) look (/ 1.0 (inc (double (senses/how-many state sense)))) here (double (get known nil 0.5))]
          (loop [i 0 all here sum (* here p)]
            (if (= i n) (- (Math/log (/ sum all)))
                (let [other (nth others i) share (double (get known other new)) came (get usual [::by sense other (get had [::now other])] {})]
                  (recur (inc i) (+ all share) (+ sum (* share (/ (+ (double (get came out 0)) look) (inc (total came)))))))))))))

(defn guarded-cost
  "How surprising the outcomes of rows that go together are after `known`, both {had outs}.
  What the agent had may make a difference, and how likely that is by now is told by what is
  known. If it always had the same there is nothing to ask, and it is the `run-cost`. Else that
  is much to ask, and most is asked again and again, so the state may have what was asked: `:priced`."
  ^double [{:keys [priced] :as state} {:keys [guarded doubts of-sense] :as level} known outs base]
  (let [[had came] (when (and of-sense (empty? known) (= 1 (count outs))) (first outs)) once (when (and (= 1 (count came)) (= 1 (val (first came)))) (key (first came)))]
   (if (some? once) (once-told state of-sense had once base)
    (let [hads (distinct (concat (keys known) (keys outs)))]
   (if (and of-sense (seq (told-now (merge known outs))))
    (let [level (dissoc level :of-sense) open (into {} (map (juxt identity base)) (into #{} (mapcat keys) (concat (vals known) (vals outs)))) sense (first of-sense)
          asked [known outs of-sense guarded doubts open (into {} (for [had hads as (keys had) :when (now? as) :let [by [::by sense (peek as) (get had as)]]] [by (get (:usual state) by)])) (senses/how-many state sense) (guards-at-most state 2)]]
      (or (when priced (get @priced asked))
          (let [cost (fn [came] (if (empty? came) 0.0 (in-either-way state of-sense (guarded-cost state level nil (before-now came) open) came))) nats (- (double (cost (merge-with (partial merge-with +) known outs))) (double (cost known)))]
            (when priced (vswap! priced assoc asked nats)) nats)))
    (if (nil? (next hads)) (run-cost level (get known (first hads)) (get outs (first hads)) base)
        (let [by (asked-by state hads) open (into {} (map (juxt identity base)) (into #{} (mapcat keys) (concat (vals known) (vals outs)))) asked [known outs open guarded doubts (guards-at-most state (count by)) (into {} (map (juxt identity (partial looks-known state))) by)]]
          (or (when priced (get @priced asked))
              (let [nats (- (all-cost state level known outs open hads) (all-cost state level known nil open hads))] (when priced (vswap! priced assoc asked nats)) nats)))))))))

(defn going-by
  "The memory with how much each sense of a place goes by what others tell, `:goes-by` {sense {other p, nil p}}, by the rows
  of places as `guarding` has them. nil is by the place itself. All rows of a sense say that together."
  [{:keys [usual] :as state} level groups]
  (let [;; a table that has all that it is asked for foretells it better than it did, by so much for each time that it learned something
        too-well (reduce-kv (fn [sums by came] (if-not (and (vector? by) (= ::by (first by))) sums
                                                 (let [[_ sense other] by p (/ 1.0 (inc (double (senses/how-many state sense)))) all (total came)
                                                       more (reduce-kv (fn [sum _ times] (- (double sum) (- (rising p times) (* (long times) (Math/log (/ (+ (long times) p) (inc all))))))) (rising 1.0 (long all)) came)]
                                                   (update sums [sense other] #(mapv + (or % [0.0 0.0]) [more all]))))) {} usual)
        rows (for [[rules to rows] groups :let [state (assoc state :rules rules)] [[look :as row] came] (together state rows) :when (of-place? row) :let [others (told-now came)] :when (seq others)]
               [(nth look 1) (assoc (into {} (map (fn [[other nats]] (let [[more all] (get too-well [(nth look 1) other] [0.0 1.0])] [other (+ (double nats) (* (count (into #{} (mapcat (fn [[had outs]] (map (partial vector (get had [::now other])) (keys outs)))) came)) (/ (double more) (double all))))]))) (as-told-by state (nth look 1) others came)) nil (guarded-cost state level nil came #(usually state to row %)))])]
    (assoc level :goes-by
           (update-vals (group-by first rows)
                        (fn [rows]
                          (let [nats (mapv peek rows) begin (shares-of nil (disj (into #{} (mapcat keys) nats) nil))
                                on (fn [shares] (let [each (map (fn [nats] (let [ways (keys nats)] (zipmap ways (fe/belief (map #(- (Math/log (double (shares %))) (double (nats %))) ways))))) nats)]
                                                  (update-vals (apply merge-with + begin each) #(/ (double %) (inc (double (count nats)))))))]
                            (nth (iterate on begin) 20)))))))

(defn- by-place-itself "How much of what came of a row is told by the place, and not by another sense, by what is learned of that." [state {:keys [goes-by]} [look :as row] came of-place]
  (let [others (when (of-place? row) (told-now came))]
    (if (empty? others) 1.0 (let [sense (nth look 1) shares (shares-of (get goes-by sense) others) of-place (double (of-place))]
                              (Math/exp (- (double (in-either-way state [sense (get goes-by sense)] of-place came)) (- (double of-place) (Math/log (double (shares nil))))))))))

(defn guarding
  "The memory with how often it makes a difference what the agent shows, by the rows of
  places, [[rules to rows] ..], `to` telling how likely a way leads to a place of a frame with
  those rules."
  [state level groups]
  (let [groups (for [[rules to rows] groups :let [state (assoc state :rules rules)] [row by-had] (by-had (parted state rows)) :when (next by-had) :let [base #(usually state to row %)]] [row by-had base (by-place-itself state level row by-had #(all-cost state (as-sure level row) nil by-had base (keys by-had)))])
        tells (mapv (fn [guarded] (- (double (reduce (fn [sum [row by-had base much]] (+ (double sum) (* (double much) (all-cost state (assoc (as-sure level row) :guarded guarded) nil by-had base (keys by-had))))) 0.0 groups)))) guards)]
    (assoc level :guarded (reduce + (map * guards (fe/belief tells))))))

(defn told-apart
  "What was `known` to come of a signal and what came of it since, `outs`, both {had outs}, by
  each way in which it may depend on what the agent had, [[how-likely guard known outs] ..]. A
  guard is {sense #{look ..}}: each of these senses had one of these looks. Of those that hold
  for what the agent had one is right. Of what it never had when the signal came no guard tells."
  [state level known outs base]
  (letfn [(apart [cost by left hads]
            (if (alike? by left hads) [[1.0 {} hads]]
                (let [ways (each-way state level cost by left hads)]
                  (for [[odds [_ sense parts]] (map vector (fe/belief (map (comp - first) ways)) ways) part parts [p guard within] (if sense (apart cost (disj by sense) (dec (long left)) part) [[1.0 {} part]])]
                    [(* (double odds) (double p)) (if (= (count part) (count hads)) guard (assoc guard sense (into #{} (map #(get % sense)) part))) within]))))]
    ;; the same may be told apart in more than one order
    (for [hads [(distinct (concat (keys known) (keys outs)))] [[guard hads] ways] (group-by (fn [[_ guard hads]] [guard (set hads)]) (apart (in-part level known outs base hads) (asked-by state hads) (guards-at-most state (count (asked-by state hads))) hads))]
      [(double (reduce + (map first ways))) guard (in-one known hads) (in-one outs hads)])))

(defn- foretelling
  "What comes of a signal next, in parts that add up to that: [[guard out how-likely] ..], each
  that what came before comes again, if it depends on what this guard tells and that holds. What
  is missing to one is what never came. How likely a part is, is a delay."
  [state level known outs base]
  (for [[p guard known outs] (told-apart state level known outs base) :let [so-far (delay (run-cost level known outs base))] out (into (set (keys known)) (keys outs))]
    [guard out (delay (* (double p) (Math/exp (- (double @so-far) (run-cost level known (update outs out (fnil inc 0)) base)))))]))

(defn as-rule
  "That an outcome comes of a row, if what the agent had is as the guard asks, {sense #{look ..}},
  read as a rule: which signal it is, and that it changes something, {:signal :guard :effects},
  opens a way, with `:to`, the outcome, instead of effects, or brings something, with `:brings`, {what
  value}. Its `:guard` tells what has to be shown
  when the signal comes, {:shows {sense #{look ..}} :agent {sense #{look ..}}}, any of the looks by
  all of the senses, and `:there` what other places show. An effect takes what its `:target` shows
  from `:before` to `:after`, and what no effect tells of stays. nil if nothing changes."
  [state [look signal :as row] guard out]
  (when-not (= :same (kind row out))
    (let [[at sense was] (cond (of-agent? row) look (brings? row) [(first look)] :else [look]) before (senses/shown state at) {others true mine false} (update-vals (group-by (comp of-other? key) guard) (partial into {}))]
      (merge {:signal signal :guard (cond-> {:shows (update-vals before hash-set)} sense (assoc :agent {sense #{was}}) mine (update :agent merge mine) others (assoc :there others))}
             (cond (brings? row) {:brings {(peek look) (get-in state [:outcomes (peek look) :values out])}}
                   (gone? out) {:to out}
                   sense {:effects [{:target :agent :before #{[sense was]} :after #{[sense out]}}]}
                   :else (let [after (senses/shown state out) changed (filter #(not= (get before %) (get after %)) (keys before)) those (fn [shown] (into #{} (map #(vector % (get shown %))) changed))]
                           {:effects [{:target :current-place :before (those before) :after (those after)}]}))))))

(defn holds?
  "Whether a guard holds where a place and the agent show this, {sense look}, and other places
  what is `there`, {place {sense look}} or a function. `:unknown` if it asks for what is not told,
  unless what is told is against it already. If nil is one of the looks that it asks for it holds as well where
  that sense is known to have told nothing."
  [guard {:keys [at shows agent there]}]
  (let [all (concat (when (:at guard) [(if at (contains? (:at guard) at) :unknown)])
                    (for [[asked told] (list* [(:shows guard) shows] [(:agent guard) agent] (map (fn [[place asked]] [asked (when there (or (there place) {}))]) (:there guard))) [sense looks] asked :let [look (get told sense)]] (if (or look (and told (contains? looks nil))) (contains? looks look) :unknown)))]
    (cond (some false? all) false (some #{:unknown} all) :unknown :else true)))

(defn- by-doubt
  "How likely all that came of a row is, {had outs}, for each of the `doubts`, as logarithms. What the
  agent had may have made a difference or not."
  [state level doubts by-had base]
  (if (next by-had)
    (mapv (fn [k] (- (all-cost state (assoc level :doubts (assoc (vec (repeat (count doubts) 0.0)) k 1.0)) nil by-had base (keys by-had)))) (range (count doubts)))
    (runs-of doubts nil (val (first by-had)) base)))

(defn doubting
  "The memory with how likely each doubt is by all that came of rows, [[state row {had outs} base]
  ..], and for each thing that signals bring by what they brought of it, `:by-chance`. The state is asked
  for the senses of the agent."
  [level rows]
  (let [tell (reduce (fn [tell [state row by-had base]]
                       (if (< 1.0 (double (reduce + (map total (vals by-had)))))
                         (let [[what doubts] (if (brings? row) [(peek (first row)) of-chance] [nil doubts]) by (by-doubt state level doubts by-had base) much (double (by-place-itself state level row by-had #(all-cost state (as-sure level row) nil by-had base (keys by-had))))]
                           (update tell what (fn [sums] (mapv + (or sums (repeat 0.0)) (if (= 1.0 much) by (map #(* much (double %)) by))))))
                         tell)) ; once tells nothing
                     {nil (mapv (constantly 0.0) doubts)} rows)]
    (assoc level :doubts (fe/belief (tell nil)) :by-chance (update-vals (dissoc tell nil) (fn [sums] (fe/belief (mapv (fn [sum p] (+ (double sum) (Math/log (double p)))) sums rather-sure)))))))

(defn tried
  "How often a row of a place was tried by who has what the agent has now, [[how-likely times] ..], by the
  rows `known` of the place and those since, `outs`. If what comes depends on something that the agent shows
  only those tries count that had it (`told-apart`), and else all do."
  [state level known outs row]
  (if (alone? state) [[1.0 (+ (total (get known row)) (total (get outs row)))]]
      (let [row (if (senses/several? state) (ffirst (in-parts row nil)) row) of-row (fn [rows] (get (by-had (parted state rows)) (bare row))) had (nth row 2 nil) holds? (partial every? (fn [[sense looks]] (contains? looks (get had sense))))]
        (for [[p guard known outs] (told-apart state (as-sure level row) (of-row known) (update (of-row outs) had #(or % {})) #(anywhere state (bare row) %)) :when (holds? guard)]
          [p (+ (total known) (total outs))]))))

(defn to-learn
  "What it would teach to see once more what comes of a row of a place, in nats, if that came
  `tried` times so far and is foretold as `groups` tell, [[p how-many] ..] for so many outcomes that
  are as likely as each other. If it was never tried there that is all that is uncertain about it.
  Once it was, what the place does by itself is known, or it is by chance, and more tries tell how
  likely that is, but not what will come. With `before` it is the one after so many more that are
  only thought of, on average over all that may come of those."
  (^double [level row tried groups] (to-learn level row tried groups 0))
  (^double [level row tried groups before]
   (let [groups (filter (fn [[p]] (pos? (double p))) groups)]
     (double (reduce + 0.0 (map (fn [weight doubt] (let [all (+ (double tried) (double doubt)) counts (map (fn [[p many]] [(* all (double p)) many]) groups)]
                                                     (* (double weight) (if (zero? (long before)) (fe/to-learn counts) (fe/to-learn counts before)))))
                                (:doubts (as-sure level row)) of-chance))))))

(defn first-look "How likely a place of a frame shows the look when the agent comes for the first time." ^double [state level rows look]
  (if (senses/several? state)
    (let [known (by-had (parted state (select-keys rows [[nil ::first]])))]
      (Math/exp (- (double (reduce-kv (fn [sum row outs] (+ (double sum) (guarded-cost state (as-sure level row) (get known row) outs #(anywhere state row %)))) 0.0 (by-had (parted state {[nil ::first] {look 1}})))))))
    (Math/exp (- (run-cost level (get rows [nil ::first]) {look 1} #(anywhere state [nil ::first] %))))))

;; ------------------------------------------------------------ what a place costs

(defn either
  "A part of a frame is as the frame has it, as often as `alike` says, or
  something else is there. Both are given in nats."
  ^double [alike as-told other]
  (let [a (- (double as-told) (Math/log (double alike))) b (- (double other) (Math/log (- 1.0 (double alike)))) best (min a b)]
    (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

(defn costs "What tells how surprising outcomes are after what is `known`, in a level, of rows that go `together`." [state] (if (alone? state) run-cost (partial guarded-cost state)))

(defn row-costs
  "How surprising the outcomes of a row of a place are, as functions of the row and
  what came of it: by what the frame has `known` there, and where the ways among
  them lead if something else stands there. `to` tells how likely a way leads to a
  place. All rows are those that go `together`."
  [state level to known]
  (let [ways (fn [outs] (into {} (filter (comp gone? key)) outs))]
    (if (alone? state)
      [(fn [row outs] (run-cost (as-sure level row) (get known row) outs #(usually state to row %)))
       (fn [row outs] (let [ways (ways outs)] (if (empty? ways) 0.0 (run-cost level nil ways #(way state to row %)))))]
      [(fn [row by-had] (guarded-cost state (as-sure level row) (get known row) by-had #(usually state to row %)))
       (fn [row by-had] (let [by-had (into {} (remove (comp empty? val)) (update-vals by-had ways))] (if (empty? by-had) 0.0 (guarded-cost state level nil by-had #(way state to row %)))))])))

(defn of-all ^double [cost rows] (reduce-kv (fn [sum row outs] (+ (double sum) (double (cost row outs)))) 0.0 rows))

(defn- goes-along
  "How much of what comes of a signal goes along with what stands at a place, wherever that stands. Where
  signals lead tells more of the place, so for those that the rules name that is learned apart. What they
  bring, or do to the agent, is as all else."
  ^double [{:keys [rules]} {:keys [along]} [look signal]] (double (get along (and (not (vector? look)) (topology/names? rules signal)))))

(defn- of-any "How surprising something is that may be so in some ways, by how surprising it is with each." ^double [nats] (if (next nats) (- (double (fe/log-sum-exp (map - nats)))) (double (first nats))))

(defn by-place
  "What came of each row at each of some places, {row [outs ..]}, `all` being the rows of each as they go `together`."
  [all] (reduce (fn [m rows] (reduce-kv (fn [m row outs] (update m row (fnil conj []) outs)) m rows)) {} all))

(def ^:private at-once "What came of a row at some places, taken as one." (partial reduce (partial merge-with +)))
(defn- mostly "What came of a row most often at a place, #{out ..}." [outs] (let [most (reduce max (vals outs))] (into #{} (keep (fn [[out n]] (when (= most n) out))) outs)))

(defn- wherever
  "What is known of a row wherever the same stands, by what came of it at `each` place where that
  stands: [[nats known] ..]. Any of them is as the others, or something else comes of it there, and then
  it tells nothing of any other, however often it was tried. So it is as at all of them, or as at those where
  mostly the same came of it, or as at those where mostly one of two things did. How much of it goes `along`,
  what came is {had outs} if it is `by-had?` and else outs, and `cost` tells how surprising it is."
  [level along cost by-had? each base]
  (let [plain (if by-had? (mapv (comp at-once vals) each) each) at-once (if by-had? (partial reduce (partial merge-with (partial merge-with +))) at-once)]
    (if (or (nil? (next each)) (nil? (next (distinct (mapcat keys plain))))) [[0.0 (at-once each)]]
        (let [joins (- (Math/log (double along))) apart (- (Math/log (- 1.0 (double along)))) places (range (count each)) usual (mapv #(+ apart (double (cost level nil % base))) each)
              most (mapv mostly plain) kinds (for [out (distinct (mapcat seq most))] (into #{} (filter #(contains? (most %) out)) places)) sets (distinct (cons (set places) (for [one kinds other kinds] (into one other))))
              ways (for [those sets :let [known (at-once (map each (sort those)))]] [(+ (* joins (count those)) (double (cost level nil known base)) (double (reduce + 0.0 (map usual (remove those places))))) known])
              all (of-any (map first ways))]
          (mapv (fn [[nats known]] [(- (double nats) all) known]) ways)))))

(defn as-stands
  "How surprising the outcomes of a row are where a frame stands, if this came of it at `each` other
  place where that stands, by those that go `together`: they are as there (`wherever`), or something else comes
  of it, that is what is usual."
  ^double [state level row each outs]
  (let [level (as-sure level row) cost (costs state) base #(anywhere state row %) along (goes-along state level row) other (cost level nil outs base)]
    (if (or (empty? each) (= ::first (second row)) (zero? along)) other
        (either along (of-any (map (fn [[nats known]] (+ (double nats) (double (cost level known outs base)))) (wherever level along cost (not (alone? state)) each base))) other))))

(defn untried "The rows of a place that nothing is `known` of there, by those that go `together`." [known rows] (into {} (remove (fn [[row]] (contains? known (bare row)))) rows))

(defn once-came
  "What may stand at a place, `alike` [[nats all ..] ..] with how surprising each is by all that is
  known of the place, once these `rows` came there as well, that nothing was known of. `all` has the
  rows of each other place where that stands."
  [state level alike rows]
  (let [by-row (together state rows)]
    (mapv (fn [[nats all :as one]] (let [each (by-place (map #(together state %) all))] (assoc one 0 (+ (double nats) (of-all #(as-stands state level %1 (get each %1) %2) by-row))))) alike)))

(defn as-others
  "How surprising the rows of a place are that nothing was known of there, by what other places do where
  the same may stand, `alike` (`once-came`). nil if none of those tells anything of these rows."
  [state level alike rows]
  (let [all (fn [alike] (fe/log-sum-exp (map (comp - first) alike))) kinds (into #{} (map bare) (keys (parted state rows)))]
    (when (some (fn [[_ of-each]] (some #(some (comp kinds bare) (keys (parted state %))) of-each)) alike) (- (double (all alike)) (double (all (once-came state level alike rows)))))))

(defn as-it-is
  "How surprising the rows of a place are if it is as it is `known` to be, by rows that go
  `together`, as a function of them. What was never tried there is told by what others do that may
  be the same, `alike` giving the nats of such rows, or nil if that tells nothing."
  [state level to alike known]
  (let [[as-known led] (row-costs state level to known)]
    (fn [rows]
      (let [by-row (together state rows) new (when alike (not-empty (untried known (parted state rows)))) nats (when new (alike (plain new)))]
        (if-not nats (of-all as-known by-row)
                (let [new (together state new)] (+ (of-all as-known (reduce-kv (fn [m row _] (dissoc m row)) by-row new)) (double nats) (of-all led new))))))))

(defn place-cost
  "How surprising the rows of a place are if the frame has `known` there, by those that go
  `together` (`as-it-is`). Else something else stands there, that is a frame as any other. `other` gives
  the nats of that."
  ^double [state level to other known rows & [alike]]
  (let [[_ led] (row-costs state level to known) else (+ (double (other (plain rows))) (of-all led (together state rows)))]
    (if known (either (:alike level) ((as-it-is state level to alike known) rows) else) else)))

(defn- share "How much of what is told by `either` is told as it is known." ^double [^double alike as-told other] (/ 1.0 (inc (* (/ (- 1.0 alike) alike) (Math/exp (- (double as-told) (double other)))))))
(defn- both "What holds if two guards do, nil if they never do together." [a b] (let [guard (merge-with #(into #{} (filter %1) %2) a b)] (when (every? seq (vals guard)) guard)))

(defn- as-known-here
  "How much of what is told of a place is told as it is `known` of it, and not by what stands there (`place-cost`)."
  [state level to {:keys [other known alike]} rows]
  (if-not known 0.0
          (let [known (together state known) [_ led] (row-costs state level to known)]
            (share (:alike level) ((as-it-is state level to alike known) rows) (+ (double (other (plain rows))) (of-all led (together state rows)))))))

(defn- by-what-stands
  "What may stand at a place and tell what comes of a signal there, [[how-much of known] ..]: the
  frames that know of it, and nil for something new that knows nothing. `all`, a delay, is what they
  tell together, and `outs` came of it so far."
  [state level all standing row outs base]
  (let [cost (fn [known] (guarded-cost state level known outs base)) other (delay (cost nil)) along (goes-along state level row)
        by-it (for [[odds id rows] standing :let [each (get rows row)] :when each
                    :let [ways (wherever level along (partial guarded-cost state) true each base) nats (mapv (fn [[nats known]] (delay (+ (double nats) (double (cost known))))) ways) any (delay (of-any (map deref nats)))] [nats [_ known]] (map vector nats ways)]
                [(delay (* (double @all) (double @odds) (share along @any @other) (Math/exp (- (double @any) (double @nats))))) id known])]
    (conj by-it [(delay (- (double @all) (double (reduce + 0.0 (map (comp deref first) by-it))))) nil nil])))

(defn- led-on
  "The parts of what comes of a signal that let the agent go, with where the ways lead. What
  stands there does not tell that, the place does, by what came of them so far."
  [state level to row outs parts]
  (let [ways (into {} (remove (comp empty? val)) (update-vals outs (fn [outs] (into {} (filter (comp gone? key)) outs))))]
    (for [[_ guard out p] parts :when (= :out out) [guard' out q] (foretelling state level nil ways #(way state to row %)) :let [guard (both guard guard')] :when guard]
      [nil guard out (delay (* (double @p) (double @q)))])))

(defn- if-it-shows "What some guards ask besides what the place shows, a look of several senses, nil if that is against it." [look guard]
  (reduce-kv (fn [left sense looks] (cond (not= ::at (when (vector? sense) (first sense))) (assoc left sense looks) (contains? looks (get look (peek sense))) left :else (reduced nil))) {} guard))

(defn- as-by-others "What a sense tells by what others tell `now`, by what is `usual`: [[{} out how-likely] ..]." [{:keys [usual]} sense shares now]
  (for [[other p] shares :when other :let [came (get usual [::by sense other (get now other)] {})] [out n] came] [{} out (delay (* (double p) (/ (double n) (inc (total came)))))]))

(defn- all-senses
  "What comes of a signal where several senses `told` the look, in ways that exclude each other, [[of guard out how-likely] ..]. `tell` gives
  that for each row that it is told in, whether the agent stays and what each sense shows then."
  [state {:keys [goes-by]} [look signal :as row] tell]
  (let [asked (fn [ways] (keep (fn [[of guard out p]] (when-let [guard (if-it-shows look guard)] [of guard out p])) ways)) one (fn [a b] (when (= a b) a))]
    (if (vector? look) (let [look (first look)] (keep (fn [[of guard out p]] (when-let [guard (if-it-shows look guard)] [of guard out p])) (tell (ffirst (in-parts row nil)))))
        (let [stays (asked (tell [[:stay] signal]))]
          (concat (filter (fn [[_ _ out]] (gone? out)) stays)
                  (reduce (fn [ways [sense was]]
                            (let [ways-of-it (asked (tell [[::at sense was] signal]))]
                              (for [[of guard now p] ways
                                    :let [others (set (keys now)) shares (shares-of (get goes-by sense) others)]
                                    [of' guard' out q] (concat (map (fn [[of guard out q]] [of guard out (delay (* (double (shares nil)) (double @q)))]) ways-of-it) (map (partial cons of) (as-by-others state sense shares now)))
                                    :let [guard (both guard guard')] :when guard]
                                [(one of of') guard (assoc now sense out) (delay (* (double @p) (double @q)))])))
                          (for [[of guard out p] stays :when (= :stay out)] [of guard {} p]) (sort-by (comp str key) look)))))))

(defn place-rules
  "What the rows of a place foretell of each signal that is `asked?` for, read as rules, [{:signal
  :guard :effects|:to :weight :of} ..]. As in `place-cost` it is as `:known` of the place, or by
  what stands there, that is one of the frames that may, `:standing` [[odds id all] ..] with the rows of each place where that stands, or
  something new, `:other` telling the nats of that. What was never tried at a place that is known is told
  by the frames that may stand there by all that is known of it, `:likes` as `:standing`, `:alike`
  telling the nats (`as-it-is`). `:of` is the frame that tells it, nil for what is known by this place alone. The `:weight`, a delay, is how much of all that may come if the
  guard holds is told by the rule. No two tell of the same, so together it is one at most, and the
  rest is what never came."
  [state level {:keys [to standing likes known] :as may-be} rows asked?]
  (let [by-row (comp by-had (partial parted state)) known-here (by-row known) now (by-row rows) plain-now (by-row (plain rows)) with-had (partial map (fn [[odds id all]] [odds id (by-place (map by-row all))])) standing-raw standing likes-raw likes standing (with-had standing) likes (with-had likes) here (delay (as-known-here state level to may-be rows)) else (delay (- 1.0 (double @here)))
        part (fn [level [how-much of known] outs base] (for [[guard out p] (foretelling state level known outs base)] [of guard out (delay (* (double @how-much) (double @p)))]))
        parts (fn [row]
                (let [level (as-sure level row) outs (get now row) plain-outs (get plain-now row) base #(anywhere state row %) new? (and known (not (contains? known-here row)))
                      whatever-stands (mapcat #(part level % plain-outs base) (concat (by-what-stands state level else standing row plain-outs base) (when new? (by-what-stands state level here likes row plain-outs base))))]
                  (concat (when (and known (not new?)) (part level [here nil (get known-here row)] outs #(usually state to row %))) (remove (fn [[_ _ out]] (= :out out)) whatever-stands) (led-on state level to row outs whatever-stands))))
        ;; one by one what may be so of the place as a whole, as what several senses tell then goes together
        by-each (fn [row] (all-senses state level row (memoize parts)))
        parts (if (senses/several? state) by-each parts) raw (if (senses/several? state) (fn [rows] (map bare (keys rows))) nil)]
    (for [[look signal :as row] (distinct (if raw (mapcat raw (list* known rows (mapcat peek (concat standing-raw likes-raw)))) (mapcat keys (list* known-here now (map peek (concat standing likes)))))) :when (and look (not (contains? #{nil ::first ::left} signal)) (asked? signal))
          [of guard out p] (parts row) :let [rule (as-rule state row guard out)] :when rule]
      (assoc rule :weight p :of of))))
