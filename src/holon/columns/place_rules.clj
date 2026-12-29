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
(defn- as-place-outs "Outcomes for the place model: any `senses/same?` marker counts as `:other`." [outs]
  (if (some senses/same? (keys outs))
    (reduce-kv (fn [m out n] (update m (if (senses/same? out) :other out) (fnil + 0) n)) {} outs)
    outs))
(defn- before-now "What came of a row, {had outs}, without what other senses tell now." [by-had] (reduce-kv (fn [m had outs] (update m (not-empty (into {} (remove (comp now? key)) had)) (partial merge-with +) (as-place-outs outs))) {} by-had))
(defn led-by "The row that tells where a signal leads from a place (`in-parts`)." [[look signal :as row]] (if (map? look) [[:stay] signal] (bare row)))
(defn from? "Whether a signal was given somewhere else than where it did something." [signal] (and (vector? signal) (= ::from (first signal))))
(defn several? "Whether a row tells what came of several such signals together. That is asked by what each of them does." [[_ signal]] (and (from? signal) (< 2 (count signal))))
(defn unseen? "Whether a row tells what a place shows once a signal was given there in the dark." [[_ signal]] (and (from? signal) (some #{::unseen} signal)))
(defn- one-by-one "The rows without those that tell what came of several signals together." [rows] (reduce-kv (fn [m row _] (if (several? row) (dissoc m row) m)) rows rows))

(defn- as-had "What is told of a place, {sense look}, as something that the agent `had`." [as shown had] (reduce-kv (fn [had sense look] (assoc had [as sense] look)) (or had {}) shown))
(defn in-parts
  "What came once of a row of a place that several senses tell of, for each of these, and whether the agent stayed: [[row out] ..].
  What a sense tells that told nothing before is as what it tells first. Of one that tells nothing now nothing is told."
  ([row out] (in-parts nil row out))
  ([state [look signal had] out]
   (if (vector? look) [[(row (into [nil] (rest look)) signal (as-had ::at (when (map? (first look)) (first look)) had)) out]] ; of the agent, or what a signal brought
       (let [stays? (map? out) of-first? (nil? look)]
         (into (if (or (nil? signal) (= ::first signal) (from? signal)) [] [[(row [:stay] signal (as-had ::at look had)) (if stays? :stay out)]])
               (when stays?
                 (loop [[sense & more] (senses/place-order state (keys out)) now {} parts []]
                   (if (nil? sense) parts
                       (let [v (out sense)]
                         (recur more (assoc now sense (senses/real-look v))
                                (conj parts [(row [::at sense (get look sense)] (if (or of-first? (contains? look sense)) signal ::first) (as-had ::now now (as-had ::at (dissoc look sense) had))) v])))))))))))

(defn parted "The rows of a place in parts, if several senses tell of it (`in-parts`)." [{:keys [priced] :as state} rows]
  (if-not (and rows (senses/several? state)) rows
          (let [ord (get-in state [:memory :sense-order])
                work (fn []
                       (reduce-kv (fn [m [look signal :as row] outs]
                                    (cond (= ::left signal) m
                                          (and (vector? look) (not (map? (first look)))) (assoc m row outs) ; they are already
                                          (not (or (map? look) (and (nil? look) (some map? (keys outs))) (and (vector? look) (map? (first look))))) (assoc m row outs)
                                          :else (reduce-kv (fn [m out n] (reduce (fn [m [row out]] (update-in m [row out] (fnil + 0) n)) m (in-parts state row out))) m outs)))
                                  {} rows))]
            (if-not priced (work)
                    (let [asked [::parted ord rows]] (or (get @priced asked) (let [res (work)] (vswap! priced assoc asked res) res)))))))
(defn together "The rows of a place as their costs are asked for: those that go together as one, if something is told besides what the place shows." [{:keys [ties priced] :as state} rows]
  (let [as-asked (fn [] (let [rows (if (empty? ties) rows (one-by-one rows))] (if (and rows (not (alone? state))) (by-had (parted state rows)) rows)))]
    ;; to take rows apart is asked for the same ones again and again
    (if-not (and priced rows (senses/several? state)) (as-asked)
            (let [asked [::together (get-in state [:memory :sense-order]) rows]] (or (get @priced asked) (let [rows (as-asked)] (vswap! priced assoc asked rows) rows))))))
(defn came
  "All that came of a signal while a place showed the look, whatever the agent showed."
  [rows row]
  (if (= 2 (count row)) (get rows row) (let [row (bare row)] (reduce-kv (fn [sum other outs] (if (= row (bare other)) (merge-with + sum outs) sum)) nil rows))))

(defn came-of
  "All that came of `row` in `rows`, ignoring which place senses were shown when several senses tell of places."
  [state rows [look signal :as row]]
  (if-not (and rows (senses/several? state))
    (came rows row)
    (cond
      (map? look)
      (reduce-kv (fn [sum [l s] outs]
                   (if (and (map? l) (= s signal)) (merge-with + sum outs) sum))
                 nil rows)

      (and (vector? look) (map? (first look)))
      (let [tail (rest look)]
        (reduce-kv (fn [sum [l s] outs]
                     (if (and (vector? l) (= s signal) (= tail (rest l))) (merge-with + sum outs) sum))
                   nil rows))

      :else (came rows row))))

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
  others than those where it is a link. It may be both, if the rules tell of places that show some looks only."
  [rules signal look] (if (or (contains? #{nil ::first} signal) (topology/names? rules signal look)) signal [signal]))

(defn- by-others "What a sense may go by of what others tell now, [[::by sense other look] ..], if a row is of one." [[look _ had :as row]]
  (when (or (of-place? row) (of-agent? row))
    (for [[as told] had :when (and (vector? as) (= ::now (first as)))] [::by (nth look 1) (peek as) told])))

(defn- row-look
  "The place look of a row for `topology/names?` (reconstructed from `[::at sense]` in `had` for factored rows, nil if unavailable)."
  [[look _ had]]
  (cond (not (vector? look)) look
        (= [:stay] look) (not-empty (into {} (keep (fn [[k v]] (when (and (vector? k) (= ::at (first k))) [(peek k) v]))) had))
        (= ::at (first look)) (let [base (into {} (keep (fn [[k v]] (when (and (vector? k) (= ::at (first k))) [(peek k) v]))) had)]
                                (not-empty (if (= 3 (count look)) (assoc base (nth look 1) (nth look 2)) base)))
        :else look))

(defn- usual-keys-of [rules [look signal :as row]]
  (let [l (row-look row)]
    (cond (= ::first signal) (cons [::any (nth look 1)] (by-others row))
          (of-place? row) (into [[::any (nth look 1)] [(nth look 1) signal] (as-usual rules signal l)] (by-others row))
          (of-agent? row) (into [[(nth look 1) signal] [(nth look 1) (nth look 2) signal] [::any (nth look 1)]] (by-others row))
          (brings? row) [[::brings (peek look)] [::brings (peek look) signal]]
          :else [(as-usual rules signal l)])))

(defn usual-of-parts
  "What usually comes of some `parts` (from `in-parts`), by all that is `usual`."
  [usual rules parts]
  (select-keys usual (mapcat #(usual-keys-of rules (first %)) parts)))

(defn usual-of
  "What usually comes of the signals of some rows, by all that is `usual`."
  ([usual rules rows]
   (select-keys usual (mapcat #(usual-keys-of rules %) (keys rows))))
  ([state usual rules rows]
   (select-keys usual (mapcat #(usual-keys-of rules %) (keys (parted state rows))))))

(defn noted
  "What is `usual` once this came of a row. What the agent shows itself is known by what it
  was, wherever it is, and if it never was that by whether a signal changes it. What signals bring
  is known by the signal, and if that never came by what any of them does."
  [usual rules [look signal :as row] out]
  (let [[_ of was] (when (vector? look) look) more (fn [usual by out] (update-in usual [by out] (fnil inc 0)))]
    (cond (of-agent? row) (let [usual (-> usual (more [of was signal] out) (more [of signal] (kind row out)) (more [::any of] out))]
                            (reduce (fn [u by] (more u by out)) usual (by-others row)))
          (brings? row) (-> usual (more [::brings of signal] out) (more [::brings of] out))
          :else (more usual (as-usual rules signal look) (kind row out)))))

(defn noted-in-parts
  "The same for what several senses told of a place: what became of it as a whole, unless that is `known?`, and by each for itself
  whether a signal changes it, but for those parts of it that are. What a sense told is noted anywhere and by every other sense
  shown at the same moment so any sense ordering has complete conditional counts."
  ([usual rules row out known?] (noted-in-parts nil usual rules row out known?))
  ([state usual rules [look :as row] out known?]
   (reduce (fn [usual [[[_ of was] signal :as prow] pv]]
             (if (or (not (of-place? prow)) (known? prow pv)) usual
                 (let [usual (update-in usual [[::any of] pv] (fnil inc 0))
                       usual (if (= ::first signal) usual (update-in usual [[of signal] (if (= was pv) :same :other)] (fnil inc 0)))]
                   (if (map? out)
                     (reduce-kv (fn [u other ov]
                                  (if (= other of) u
                                      (update-in u [[::by of other (senses/real-look ov)] pv] (fnil inc 0))))
                                usual out)
                     (reduce (fn [usual by] (update-in usual [by pv] (fnil inc 0))) usual (by-others prow))))))
           (if (or (nil? look) (known? row out)) usual (noted usual rules row out)) (in-parts state row out))))

(declare place-share indep-prob)

(defn found-with
  "What it takes that the agent shows this when it finds itself somewhere, `gets` {sense
  look}, and what is `usual` then: [nats usual]. It may be what it was at other times, or any look.
  When several senses tell of the agent, later senses in order may go by earlier ones."
  [{:keys [usual memory] :as state} gets]
  (let [sev? (senses/several-own? state)
        goes-by (:goes-by memory)
        by-sharp (:by-sharp memory)]
    (loop [[sense & more] (senses/in-order (keys gets)) now {} nats 0.0 usual usual]
      (if (nil? sense)
        [nats usual]
        (let [look (get gets sense)
              n (inc (double (senses/how-many state sense)))
              came (get usual [sense ::first] {})
              p-self (/ (+ (double (get came look 0)) (/ 1.0 n)) (+ (total came) 1.0))
              p (if (and sev? (seq now))
                  (let [of-sense [sense (get goes-by sense) by-sharp]
                        w-place (place-share (get goes-by sense) true)]
                    (+ (* w-place p-self) (* (- 1.0 w-place) (indep-prob usual of-sense n now look))))
                  p-self)
              usual (-> usual
                        (update-in [[sense ::first] look] (fnil inc 0))
                        (cond-> sev? (update-in [[::any sense] look] (fnil inc 0))))
              usual (if (and sev? (seq now))
                      (reduce-kv (fn [u as told] (update-in u [[::by sense (peek as) told] look] (fnil inc 0))) usual now)
                      usual)]
          (recur more (if sev? (assoc now [::now sense] look) now) (- nats (Math/log p)) usual))))))

(defn- of-agent
  "How likely the agent shows something after a signal, wherever it is."
  ^double [{:keys [usual] :as state} [[_ sense was] signal :as row] out]
  (let [came (get usual [sense was signal] {}) kinds (get usual [sense signal] {}) k (kind row out)
        p (/ (+ (double (get kinds k 0)) 0.5) (+ (total kinds) 1.0))]
    (/ (+ (double (get came out 0)) (if (= k :same) p (/ p (max 1.0 (double (senses/how-many state sense)))))) (+ (total came) 1.0))))

(defn- of-place
  "How likely one of several senses tells something of a place after a signal, wherever that is: any look when it tells something for
  the first time. Then it is changed as often as the signal changes that sense, and if that is not known as often as it changes a place at all."
  ^double [{:keys [usual rules] :as state} [[_ sense was] signal :as row] out]
  (let [looks (double (senses/how-many state sense))]
    (if (or (nil? was) (= ::first signal)) (/ 1.0 (inc looks))
        (let [{:keys [same other] :or {same 0 other 0}} (get usual (as-usual rules signal (row-look row))) open (if (or (nil? signal) (from? signal)) 0.5 (/ 1.0 3.0)) any (/ (+ (double other) open) (+ (double same) (double other) (* 2.0 open)))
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
      (map? out) (reduce (fn [p [row out]] (* (double p) (anywhere state row out))) 1.0 (in-parts state row out))
      (of-agent? row) (of-agent state row out)
      (of-place? row) (of-place state row out)
      (brings? row) (of-signal state row out)
      (= signal ::first) (/ 1.0 (inc known)) ; as any look, or one never met
      :else
      (let [came (get usual (as-usual rules signal (row-look row)) {}) kinds (if (or (nil? signal) (from? signal)) 2.0 3.0) k (kind row out)
            stay? (= [:stay] look) n (cond (gone? out) (+ (long (get came :step 0)) (long (get came :link 0))) stay? (+ (long (get came :same 0)) (long (get came :other 0))) :else (long (get came k 0)))
            p (/ (+ (double n) (/ (if (and stay? (= :stay out)) 2.0 1.0) kinds)) (+ (total came) 1.0))]
        (if (= k :other) (/ p (max 1.0 known)) p))))) ; as any but the one it was, or one never met

(defn- how
  "How likely it was a step by the rules, or a way to somewhere else, given that
  the agent was gone."
  ^double [{:keys [usual rules]} [look signal :as row] out]
  (let [link? (vector? out) {:keys [step link] :or {step 0 link 0}} (get usual signal)
        look (if (= [:stay] look) (row-look row) look)]
    (cond (not (topology/names? rules signal look)) (if link? 1.0 0.0)
          :else (/ (+ (double (if link? link step)) 0.5) (+ (double step) (double link) 1.0)))))

(defn- way
  "How likely it is that the agent went like that, once it is gone. `to` tells
  how likely a place is."
  ^double [state to row out]
  (if (vector? out) (* (how state row out) (double (to row out))) (how state row out)))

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
  "The level with how much doubt is due where such a row is asked. What signals bring may be by
  chance, and that is no reason to doubt all else. Marks `[[:stay] signal]` rows so `plain-guarded-cost`
  only lifts the external-guard prior when two distinct non-nil looks of the same place are present."
  [{:keys [by-chance goes-by by-sharp] :as level} [look :as row]]
  (cond (brings? row) (assoc level :doubts (get by-chance (peek look) rather-sure))
        (of-place? row) (let [sense (nth look 1)]
                          (assoc level :of-sense [sense (get goes-by sense) by-sharp]))
        (and (of-agent? row) (contains? goes-by (nth look 1)))
        (let [sense (nth look 1)]
          (assoc level :of-sense [sense (get goes-by sense) by-sharp]))
        (= [:stay] look) (assoc level :stay-row? true)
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

(defn- all-cost
  "The same in whichever way it depends on what the agent `hads`."
  ^double [state {:keys [guarded] :as level} known outs base hads]
  (let [hads (vec hads)
        m (count hads)
        by (vec (asked-by state hads))
        left0 (long (guards-at-most state (count by)))]
    (if (or (<= m 1) (empty? by) (zero? left0) (> m 30) (> (count by) 25))
      (depending state level (in-part level known outs base hads) (set by) left0 hads)
      (let [full-mask (dec (bit-shift-left 1 m))
            base (memoize base)
            has-known? (boolean (seq known))
            has-outs? (boolean (seq outs))
            known-v (when has-known? (mapv #(get known %) hads))
            outs-v (when has-outs? (mapv #(get outs %) hads))
            u-keys (vec (into #{} (mapcat keys) (concat (when has-known? (remove nil? known-v))
                                                        (when has-outs? (remove nil? outs-v)))))
            u (count u-keys)
            u-idx (zipmap u-keys (range u))
            base-arr (double-array (mapv #(double (base %)) u-keys))
            k-arr (when has-known?
                    (let [arr (long-array (* m u))]
                      (dotimes [i m]
                        (when-let [km (nth known-v i)]
                          (reduce-kv (fn [_ k cnt] (aset arr (+ (* i u) (long (u-idx k))) (long cnt))) nil km)))
                      arr))
            o-arr (when has-outs?
                    (let [arr (long-array (* m u))]
                      (dotimes [i m]
                        (when-let [om (nth outs-v i)]
                          (reduce-kv (fn [_ k cnt] (aset arr (+ (* i u) (long (u-idx k))) (long cnt))) nil om)))
                      arr))
            ws (:doubts level)
            d-cnt (count ws)
            ws-arr (double-array (mapv double ws))
            ds-arr (double-array (mapv double (if (= d-cnt (count doubts)) doubts of-chance)))
            b-buf (long-array u)
            a-buf (long-array u)
            r-buf (double-array d-cnt)
            rc-flat (fn ^double [^longs kbuf ^long ktot ^longs obuf ^long otot]
                      (if (zero? otot)
                        0.0
                        (if (= 1 otot)
                          (let [j (loop [j 0] (if (pos? (aget obuf j)) j (recur (inc j))))
                                had (double (if kbuf (aget kbuf j) 0))
                                open (aget base-arr j)
                                n (double ktot)]
                            (loop [di 0 sum 0.0]
                              (if (= di d-cnt)
                                (- (Math/log sum))
                                (let [d (aget ds-arr di)]
                                  (recur (inc di) (+ sum (* (aget ws-arr di) (/ (+ had (* d open)) (+ n d)))))))))
                          (do
                            (dotimes [di d-cnt]
                              (let [d (aget ds-arr di)]
                                (aset r-buf di
                                      (loop [j 0 n (double ktot) s 0.0]
                                        (if (= j u)
                                          s
                                          (let [cnt (aget obuf j)]
                                            (if (zero? cnt)
                                              (recur (inc j) n s)
                                              (let [had (double (if kbuf (aget kbuf j) 0))
                                                    open (aget base-arr j)]
                                                (recur (inc j) (+ n (double cnt))
                                                       (+ s (- (rising (+ had (* d open)) cnt)
                                                               (rising (+ n d) cnt))))))))))))
                            (let [top (loop [di 1 mx (aget r-buf 0)]
                                        (if (= di d-cnt) mx (recur (inc di) (max mx (aget r-buf di)))))]
                              (loop [di 0 sum 0.0]
                                (if (= di d-cnt)
                                  (- (+ top (Math/log sum)))
                                  (recur (inc di) (+ sum (* (aget ws-arr di) (Math/exp (- (aget r-buf di) top))))))))))))
            cost-cache (volatile! {})
            cost-mask (fn ^double [^long mask]
                        (if-let [c (get @cost-cache mask)]
                          (double c)
                          (let [c (if (zero? u)
                                    0.0
                                    (do
                                      (when has-known? (dotimes [j u] (aset b-buf j 0)))
                                      (when has-outs? (dotimes [j u] (aset a-buf j 0)))
                                      (let [ktot (if has-known?
                                                   (loop [i 0 tot 0]
                                                     (if (= i m)
                                                       tot
                                                       (if (bit-test mask i)
                                                         (let [off (* i u)]
                                                           (recur (inc i)
                                                                  (loop [j 0 t tot]
                                                                    (if (= j u) t
                                                                        (let [v (aget ^longs k-arr (+ off j))]
                                                                          (if (zero? v)
                                                                            (recur (inc j) t)
                                                                            (do (aset b-buf j (+ (aget b-buf j) v))
                                                                                (recur (inc j) (+ t v)))))))))
                                                         (recur (inc i) tot))))
                                                   0)
                                            otot (if has-outs?
                                                   (loop [i 0 tot 0]
                                                     (if (= i m)
                                                       tot
                                                       (if (bit-test mask i)
                                                         (let [off (* i u)]
                                                           (recur (inc i)
                                                                  (loop [j 0 t tot]
                                                                    (if (= j u) t
                                                                        (let [v (aget ^longs o-arr (+ off j))]
                                                                          (if (zero? v)
                                                                            (recur (inc j) t)
                                                                            (do (aset a-buf j (+ (aget a-buf j) v))
                                                                                (recur (inc j) (+ t v)))))))))
                                                         (recur (inc i) tot))))
                                                   0)]
                                        (cond
                                          (and has-known? has-outs?)
                                          (+ (rc-flat nil 0 b-buf ktot) (rc-flat b-buf ktot a-buf otot))
                                          has-known?
                                          (rc-flat nil 0 b-buf ktot)
                                          :else
                                          (rc-flat nil 0 a-buf otot)))))]
                            (vswap! cost-cache assoc mask c)
                            c)))
            senses-info (mapv (fn [sense]
                                (let [by-look (reduce-kv (fn [acc i had]
                                                           (let [v (get had sense)]
                                                             (assoc acc v (bit-set (long (get acc v 0)) i))))
                                                         {} hads)
                                      groups (vec (vals by-look))
                                      lk (long (looks-known state sense))]
                                  [groups lk]))
                              by)
            k-senses (count by)
            all-by-mask (dec (bit-shift-left 1 k-senses))
            log-1-g (Math/log (- 1.0 (double guarded)))
            guarded-d (double guarded)
            dep-cache (volatile! {})
            dep (fn dep ^double [^long by-mask ^long left ^long mask]
                  (if (or (zero? left) (zero? by-mask) (zero? (bit-and mask (dec mask))))
                    (cost-mask mask)
                    (let [ck (+ mask (bit-shift-left (+ left (bit-shift-left by-mask 3)) 30))]
                      (if-let [c (get @dep-cache ck)]
                        (double c)
                        (let [n-by (long (Long/bitCount by-mask))
                              g-div (/ guarded-d (double n-by))
                              c-self (cost-mask mask)
                              l' (dec left)
                              leaf? (zero? l')
                              terms (loop [si 0 ts [(- log-1-g c-self)]]
                                      (if (= si k-senses)
                                        ts
                                        (if-not (bit-test by-mask si)
                                          (recur (inc si) ts)
                                          (let [[groups lk] (nth senses-info si)
                                                parts (loop [gi 0 acc []]
                                                        (if (= gi (count groups))
                                                          acc
                                                          (let [g (bit-and mask (long (nth groups gi)))]
                                                            (recur (inc gi) (if (zero? g) acc (conj acc g))))))
                                                n (count parts)
                                                all (double (max n (long lk)))
                                                by' (bit-clear by-mask si)
                                                sub (fn ^double [^long pm] (if leaf? (cost-mask pm) (dep by' l' pm)))
                                                add-term (fn [ts ^double p ^double sub-cost]
                                                           (if (pos? p)
                                                             (conj ts (- (Math/log (* g-div p)) sub-cost))
                                                             ts))]
                                            (recur (inc si)
                                                   (case n
                                                     1 (add-term ts 1.0 (if leaf? c-self (dep by' l' mask)))
                                                     2 (let [c-split (+ (sub (long (nth parts 0))) (sub (long (nth parts 1))))
                                                             p2 (- 0.5 (/ 1.0 all))]
                                                         (-> ts
                                                             (add-term (+ 0.5 (/ 1.0 all)) c-split)
                                                             (cond-> (pos? p2) (add-term p2 (if leaf? c-self (dep by' l' mask))))))
                                                     (let [c-all (loop [pi 0 s 0.0]
                                                                   (if (= pi n) s (recur (inc pi) (+ s (sub (long (nth parts pi)))))))
                                                           p-same (* 0.5 (- 1.0 (/ (double n) all)))
                                                           ts (-> ts
                                                                  (add-term 0.5 c-all)
                                                                  (cond-> (pos? p-same) (add-term p-same (if leaf? c-self (dep by' l' mask)))))
                                                           p-one (/ 0.5 all)]
                                                       (loop [pi 0 ts ts]
                                                         (if (= pi n)
                                                           ts
                                                           (let [g (long (nth parts pi))
                                                                 rest-m (bit-xor mask g)
                                                                 c-pair (+ (sub g) (sub rest-m))]
                                                             (recur (inc pi) (add-term ts p-one c-pair))))))))))))
                              res (- (double (fe/log-sum-exp terms)))]
                          (vswap! dep-cache assoc ck res)
                          res)))))]
        (dep all-by-mask left0 full-mask)))))

(defn- preds-of "The senses of a place (or of the agent) that come before this one in fixed order." [{:keys [its-own] :as state} sense]
  (vec (take-while #(not= % sense) (if (contains? its-own sense) (senses/of-agent state) (senses/of-place state)))))

(defn- place-share
  "How much a sense goes by the place itself (vs by chance or by earlier senses)."
  ^double [goes-by has-preds?]
  (max 1.0e-6 (min (- 1.0 1.0e-6) (double (get goes-by nil (if has-preds? 0.5 0.85))))))

(defn- any-prob
  "How likely a sense shows `out` anywhere, independent of place."
  ^double [usual sense ^double n out]
  (let [came (get usual [::any sense] {})]
    (/ (+ (double (get came out 0)) (/ 1.0 n)) (inc (total came)))))

(defn- by-prob
  "How likely `sense` shows `out` given earlier `other` showed `told`, using learned sharpness."
  ^double [usual by-sharp sense other told ^double n out]
  (let [came (get usual [::by sense other told] {})
        ws (get by-sharp [sense other] unsure)
        tot (total came)
        had (double (get came out 0))
        u (/ 1.0 n)]
    (loop [i 0 sum 0.0]
      (if (= i (count ws)) sum
          (let [d (double (nth doubts i))]
            (recur (inc i) (+ sum (* (double (nth ws i)) (/ (+ had (* d u)) (+ tot d))))))))))

(defn- indep-prob
  "How likely `sense` shows `out` when place-independent (mixture of `:any` and present earlier senses in `had`)."
  ^double [usual [sense goes-by by-sharp] ^double n had out]
  (let [known (or goes-by {})
        avail (into [] (comp (filter now?) (map peek)) (keys had))
        k (count avail)
        w-any (double (get known :any (if (zero? k) 1.0 0.1)))
        p-any (any-prob usual sense n out)]
    (if (zero? k) p-any
        (let [def-other (/ 0.4 k)]
          (loop [i 0 all w-any sum (* w-any p-any)]
            (if (= i k) (/ sum all)
                (let [other (nth avail i)
                      w (double (get known other def-other))
                      p (by-prob usual by-sharp sense other (get had [::now other]) n out)]
                  (recur (inc i) (+ all w) (+ sum (* w p))))))))))

(defn- indep-cost
  "How surprising all that came of a sense row is, {had outs}, if place-independent (`indep-prob`)."
  ^double [{:keys [usual] :as state} [sense :as of-sense] by-had]
  (let [n (inc (double (senses/how-many state sense)))]
    (- (double (reduce-kv (fn [sum had outs]
                            (reduce-kv (fn [sum out times]
                                         (+ (double sum) (* (long times) (Math/log (indep-prob usual of-sense n had (senses/real-look out))))))
                                       sum outs))
                          0.0 by-had)))))

(defn- in-either-way
  "How surprising all that came of a row of a sense is: either by the place (`of-place`) or place-independent (`indep-cost`)."
  ^double [state [sense goes-by :as of-sense] of-place by-had]
  (let [w-place (place-share goes-by (boolean (seq (preds-of state sense))))
        w-indep (- 1.0 w-place)]
    (- (double (fe/log-sum-exp [(- (Math/log w-place) (double of-place))
                                (- (Math/log w-indep) (indep-cost state of-sense by-had))])))))

(defn- once-told
  "How surprising a single outcome of a row of a sense is if nothing is known of that row (`in-either-way`)."
  ^double [{:keys [usual] :as state} [sense goes-by :as of-sense] had out base]
  (let [w-place (place-share goes-by (boolean (seq (preds-of state sense))))
        p-place (double (base (if (senses/same? out) :other out)))
        n (inc (double (senses/how-many state sense)))
        p-indep (indep-prob usual of-sense n had (senses/real-look out))]
    (- (Math/log (+ (* w-place p-place) (* (- 1.0 w-place) p-indep))))))

(defn- plain-guarded-cost
  "How surprising `outs` are after `known` for a row without sense-level `of-sense` mixture."
  ^double [{:keys [priced] :as state} {:keys [guarded doubts stay-row?] :as level} known outs base]
  (let [hads (distinct (concat (keys known) (keys outs)))]
    (if (nil? (next hads)) (run-cost level (get known (first hads)) (get outs (first hads)) base)
        (let [by (asked-by state hads)
              guarded (if (and stay-row?
                               (some (fn [s] (and (vector? s) (= ::at (first s))
                                                  (next (into #{} (keep #(get % s)) hads))))
                                     by))
                        (max 0.5 (double guarded))
                        guarded)
              level (assoc level :guarded guarded)
              gmax (guards-at-most state (count by))
              lk (into {} (map (juxt identity (partial looks-known state))) by)
              open-known (when (seq known) (into {} (map (juxt identity base)) (into #{} (mapcat keys) (vals known))))
              open (into (or open-known {}) (map (juxt identity base)) (into #{} (mapcat keys) (vals outs)))
              asked [known outs open guarded doubts gmax lk]]
          (or (when priced (get @priced asked))
              (let [nats (if (empty? known)
                           (all-cost state level nil outs open hads)
                           (let [k-key [::all-known known hads open-known guarded doubts gmax lk]
                                 c-known (or (when priced (get @priced k-key))
                                             (let [c (all-cost state level known nil open-known hads)]
                                               (when priced (vswap! priced assoc k-key c))
                                               c))]
                             (- (all-cost state level known outs open hads) (double c-known))))]
                (when priced (vswap! priced assoc asked nats)) nats))))))

(defn guarded-cost
  "How surprising the outcomes of rows that go together are after `known`, both {had outs}.
  What the agent had may make a difference, and how likely that is by now is told by what is
  known. If it always had the same there is nothing to ask, and it is the `run-cost`. Else that
  is much to ask, and most is asked again and again, so the state may have what was asked: `:priced`."
  ^double [{:keys [priced] :as state} {:keys [guarded doubts of-sense] :as level} known outs base]
  (if-not of-sense
    (plain-guarded-cost state level known outs base)
    (let [[had came] (when (and (empty? known) (= 1 (count outs))) (first outs))
          once (when (and (= 1 (count came)) (= 1 (val (first came)))) (key (first came)))]
      (if (some? once)
        (once-told state of-sense had once base)
        (let [level' (dissoc level :of-sense)
              hads (distinct (concat (keys known) (keys outs)))
              place-known (when (seq known) (before-now known))
              place-outs (before-now outs)
              open-known (when (seq place-known) (into {} (map (juxt identity base)) (into #{} (mapcat keys) (vals place-known))))
              open (into (or open-known {}) (map (juxt identity base)) (into #{} (mapcat keys) (vals place-outs)))
              sense (first of-sense)
              usual (:usual state)
              by-ctx (into {[::any sense] (get usual [::any sense])}
                           (for [had hads as (keys had) :when (now? as) :let [by [::by sense (peek as) (get had as)]]]
                             [by (get usual by)]))
              asked [::sense-cost known outs of-sense guarded doubts open by-ctx (senses/how-many state sense) (guards-at-most state 2)]]
          (or (when priced (get @priced asked))
              (let [nats (if (empty? known)
                           (if (empty? outs) 0.0 (in-either-way state of-sense (plain-guarded-cost state level' nil place-outs open) outs))
                           (let [all-came (merge-with (partial merge-with +) known outs)
                                 place-all (merge-with (partial merge-with +) place-known place-outs)
                                 c-known (in-either-way state of-sense (plain-guarded-cost state level' nil place-known open-known) known)]
                             (- (in-either-way state of-sense (plain-guarded-cost state level' nil place-all open) all-came) c-known)))]
                (when priced (vswap! priced assoc asked nats)) nats)))))))

(defn- minus-counts [table sub]
  (reduce-kv (fn [t k n] (let [left (- (long (get t k 0)) (long n))] (if (pos? left) (assoc t k left) (dissoc t k)))) table sub))

(defn- sense-mi
  "Normalized smoothed mutual information I_0.5(sense; place/row) / H_0.5(sense) across `groups`
  for a place sense `s`. Clean deterministic senses (even coarse binary ones) score near 1.0;
  noisy or chance senses score near 0.0."
  ^double [groups s]
  (let [[tot marg by-ctx]
        (loop [idx 0 gs groups tot 0 marg {} by-ctx {}]
          (if (empty? gs)
            [tot marg by-ctx]
            (let [[_ _ rows] (first gs)
                  [tot marg by-ctx]
                  (reduce-kv
                    (fn [acc [look signal] outs]
                      (if (= ::left signal)
                        acc
                        (reduce-kv
                          (fn [[tot marg by-ctx :as a] out n]
                            (if (and (map? out) (contains? out s))
                              (let [v (senses/real-look (get out s))
                                    n (long n)
                                    ctx [idx (if (or (nil? signal) (= ::first signal)) :at [(when (map? look) (get look s)) signal])]]
                                [(+ (long tot) n)
                                 (update marg v (fnil + 0) n)
                                 (update-in by-ctx [ctx v] (fnil + 0) n)])
                              a))
                          acc outs)))
                    [tot marg by-ctx] rows)]
              (recur (inc idx) (rest gs) tot marg by-ctx))))]
    (if (<= (long tot) 1)
      0.0
      (let [tot (double tot)
            k (double (max 1 (count marg)))
            alpha 0.5
            ak (* alpha k)
            ll-marg (reduce-kv (fn [^double sum _ c]
                                 (let [cd (double c)]
                                   (+ sum (* cd (Math/log (/ (+ cd alpha) (+ tot ak)))))))
                               0.0 marg)
            ll-cond (reduce-kv (fn [^double sum _ vc]
                                 (let [ctot (double (reduce + 0 (vals vc)))]
                                   (reduce-kv (fn [^double s2 _ c]
                                                (let [cd (double c)]
                                                  (+ s2 (* cd (Math/log (/ (+ cd alpha) (+ ctot ak)))))))
                                              sum vc)))
                               0.0 by-ctx)
            h-marg (max 0.0 (/ (- ll-marg) tot))
            mi (max 0.0 (/ (- ll-cond ll-marg) tot))]
        (if (> h-marg 1.0e-6) (/ mi h-marg) 0.0)))))

(defn- learn-sharpness
  "Posterior over `doubts` sharpness for each active `[sense other]` conditional table in `usual`."
  [state usual]
  (let [by-pair (reduce-kv (fn [m k came]
                             (if (and (vector? k) (= ::by (first k))
                                      (some #{(nth k 2)} (preds-of state (nth k 1))))
                               (update m [(nth k 1) (nth k 2)] (fnil conj []) came)
                               m))
                           {} usual)]
    (into {} (for [[[sense other] tables] by-pair
                   :let [u (/ 1.0 (inc (double (senses/how-many state sense))))
                         base (constantly u)
                         evs (reduce (fn [acc came] (mapv + acc (runs-of doubts nil came base))) (vec (repeat (count doubts) 0.0)) tables)]]
               [[sense other] (fe/belief evs)]))))

(defn- order-place-senses
  "Canonical order of place senses: starts alphabetical and promotes `a` before `b` only when
  `a` is place-informative while `b` is noisy (by normalized `sense-mi`), or `a` strictly and
  deterministically refines `b` with zero collisions and sufficient repeated evidence."
  [state groups]
  (let [senses (vec (sort-by str (remove (or (:its-own state) #{}) (keys (:senses state)))))]
    (if (<= (count senses) 1)
      []
      (let [[vals-of pair-map pair-cnt]
            (reduce (fn [acc [_ _ rows]]
                      (reduce-kv
                        (fn [acc [_ signal] outs]
                          (if (= ::left signal)
                            acc
                            (reduce-kv
                              (fn [[vo pm pc :as a] out n]
                                (if-not (map? out)
                                  a
                                  (let [present (filterv #(contains? out %) senses)
                                        n (long n)
                                        vo (reduce (fn [m s] (update m s (fnil conj #{}) (senses/real-look (get out s)))) vo present)
                                        pm (reduce (fn [m s1]
                                                     (let [v1 (senses/real-look (get out s1))]
                                                       (reduce (fn [m s2]
                                                                 (if (= s1 s2)
                                                                   m
                                                                   (update-in m [s1 s2 v1 (senses/real-look (get out s2))] (fnil + 0) n)))
                                                               m present)))
                                                   pm present)
                                        pc (reduce (fn [m s1]
                                                     (reduce (fn [m s2]
                                                               (if (= s1 s2) m (update-in m [s1 s2] (fnil + 0) n)))
                                                             m present))
                                                   pc present)]
                                    [vo pm pc])))
                              acc outs)))
                        acc rows))
                    [{} {} {}] groups)
            mi (into {} (map (fn [s] [s (sense-mi groups s)])) senses)
            max-mi (double (reduce max 0.0 (vals mi)))
            refines? (fn [a b]
                       (let [ca (count (get vals-of a))
                             cb (count (get vals-of b))
                             mab (get-in pair-map [a b])
                             cnt (long (get-in pair-cnt [a b] 0))]
                         (and (> ca cb) (seq mab)
                              (every? #(= 1 (count %)) (vals mab))
                              (or (>= ca 6)
                                  (and (>= ca 4)
                                       (>= cnt (* 7 ca))
                                       (every? #(>= (long (val (first %))) 5) (vals mab)))))))
            cleaner? (fn [a b]
                       (and (> max-mi 0.35)
                            (>= (double (mi a)) (* 0.5 max-mi))
                            (< (double (mi b)) (* 0.5 max-mi))))
            before? (fn [a b]
                      (or (cleaner? a b)
                          (and (not (cleaner? b a)) (refines? a b) (not (refines? b a)))))]
        (loop [rem senses out []]
          (if (empty? rem)
            out
            (let [ready (first (filter (fn [b] (not-any? #(before? % b) rem)) rem))
                  pick (or ready (first rem))]
              (recur (filterv #(not= % pick) rem) (conj out pick)))))))))

(defn going-by
  "The memory with how much each sense of a place goes by the place (`nil`), by chance (`:any`),
  or by earlier senses (`other`), `:goes-by` {sense {way p}}, `:by-sharp` {[sense other] ws},
  and `:sense-order` ordering refining or cleaner place senses before coarser or noisier ones.
  Uses true leave-one-place-out counts so unique looks never overfit."
  [{:keys [usual] :as state} level groups]
  (let [place-ord (if (senses/several? state) (order-place-senses state groups) [])
        state (assoc-in state [:memory :sense-order] place-ord)
        by-sharp (learn-sharpness state usual)
        level (assoc level :sense-order place-ord :by-sharp by-sharp)
        rows (for [[rules to rows] groups
                   :let [st (assoc state :rules rules)
                         by-sense (group-by #(nth (ffirst %) 1)
                                            (filter (fn [[row]] (or (of-place? row) (and (of-agent? row) (seq (preds-of state (nth (first row) 1))))))
                                                    (together st rows)))]
                   [sense place-rows] by-sense
                   :let [preds (preds-of state sense)
                         n (inc (double (senses/how-many state sense)))
                         usual-loo (reduce (fn [u [row came]]
                                             (let [s (second row)
                                                   all? (or (nil? s) (= ::first s))
                                                   sub-of (fn [outs] (if all? outs (update-vals outs (constantly 1))))
                                                   all-outs (sub-of (in-one came (keys came)))
                                                   by-sub (reduce-kv (fn [m had outs]
                                                                       (reduce-kv (fn [m as told]
                                                                                    (if (now? as)
                                                                                      (update m [::by sense (peek as) told] #(merge-with + (or % {}) outs))
                                                                                      m))
                                                                                  m had))
                                                                     {} came)
                                                   u (reduce-kv (fn [u k outs] (update u k #(minus-counts (or % {}) (sub-of outs))))
                                                                (update u [::any sense] #(minus-counts (or % {}) all-outs))
                                                                by-sub)]
                                               (if (of-agent? row)
                                                 (let [was (nth (first row) 2)
                                                       ks (reduce-kv (fn [m out n] (update m (if (= was out) :same :other) (fnil + 0) n)) {} all-outs)]
                                                   (-> u
                                                       (update [sense was s] #(minus-counts (or % {}) all-outs))
                                                       (update [sense s] #(minus-counts (or % {}) ks))))
                                                 u)))
                                           usual place-rows)
                         ordered (sort-by (fn [[row]] (cond (= ::first (second row)) 0 (nil? (second row)) 1 :else 2)) place-rows)
                         [c-place obs]
                         (let [[cp obs _]
                               (reduce
                                 (fn [[cp obs u-place] [row came]]
                                   (let [level-k (dissoc (as-sure level row) :of-sense)
                                         st-p (if (of-agent? row) (assoc st :usual u-place) st)
                                         c-row (plain-guarded-cost st-p level-k nil (before-now came) #(usually st-p to row %))
                                         s (second row)
                                         all? (or (nil? s) (= ::first s))
                                         [row-obs _]
                                         (reduce-kv
                                           (fn [acc had outs]
                                             (let [avail (into [] (comp (filter now?) (map peek)) (keys had))]
                                               (reduce-kv
                                                 (fn [[o u] out times]
                                                   (loop [t (long times) o o u u]
                                                     (if (zero? t)
                                                       [o u]
                                                       (let [p-any (any-prob u sense n out)
                                                             p-others (into {} (map (fn [other] [other (by-prob u by-sharp sense other (get had [::now other]) n out)])) avail)
                                                             u' (reduce (fn [u other] (update-in u [[::by sense other (get had [::now other])] out] (fnil inc 0)))
                                                                        (update-in u [[::any sense] out] (fnil inc 0))
                                                                        avail)]
                                                         (recur (dec t) (conj o [p-any p-others 1]) u')))))
                                                 acc outs)))
                                           [obs u-place] came)
                                         u-next (reduce-kv
                                                  (fn [u had outs]
                                                    (let [avail (into [] (comp (filter now?) (map peek)) (keys had))]
                                                      (reduce-kv
                                                        (fn [u out times]
                                                          (let [add (if all? (long times) 1)
                                                                u (reduce (fn [u other] (update-in u [[::by sense other (get had [::now other])] out] (fnil + 0) add))
                                                                          (update-in u [[::any sense] out] (fnil + 0) add)
                                                                          avail)]
                                                            (if (of-agent? row)
                                                              (let [was (nth (first row) 2)]
                                                                (-> u
                                                                    (update-in [[sense was s] out] (fnil + 0) add)
                                                                    (update-in [[sense s] (if (= was out) :same :other)] (fnil + 0) add)))
                                                              u)))
                                                        u outs)))
                                                  u-place came)]
                                     [(+ (double cp) (double c-row)) row-obs u-next]))
                                 [0.0 [] usual-loo] ordered)]
                           [cp obs])]]
               [sense preds c-place obs])]
    (assoc level :goes-by
           (into {} (for [[sense items] (group-by first rows)
                          :let [preds (second (first items))
                                w-nil0 (if (empty? preds) 0.85 0.5)
                                w-any0 (if (empty? preds) 1.0 0.2)
                                w-p0 (if (empty? preds) 0.0 (/ 0.8 (count preds)))
                                begin (into {:any w-any0} (map (fn [p] [p w-p0])) preds)
                                prior (update-vals begin #(* 0.1 (double %)))
                                all-obs (into [] (mapcat #(nth % 3)) items)
                                em-step (fn [w]
                                          (let [acc (reduce (fn [ia [p-any p-others times]]
                                                              (let [s-ind (+ (double (w :any)) (double (reduce-kv (fn [s o _] (+ (double s) (double (w o)))) 0.0 p-others)))
                                                                    num-any (* (double (w :any)) (double p-any))
                                                                    p-obs (/ (+ num-any (double (reduce-kv (fn [s o po] (+ (double s) (* (double (w o)) (double po)))) 0.0 p-others))) s-ind)
                                                                    ia (update ia :any (fnil + 0.0) (* (double times) (/ num-any (* s-ind p-obs))))]
                                                                (reduce-kv (fn [ia o po] (update ia o (fnil + 0.0) (* (double times) (/ (* (double (w o)) (double po)) (* s-ind p-obs))))) ia p-others)))
                                                            prior all-obs)
                                                tot (double (reduce + 0.0 (vals acc)))]
                                            (update-vals acc #(/ (double %) tot))))
                                w-ind (if (empty? preds) {:any 1.0} (nth (iterate em-step begin) 20))
                                c-place-all (double (reduce + 0.0 (map #(nth % 2) items)))
                                c-indep-all (double (reduce (fn [ci [p-any p-others times]]
                                                              (let [s-ind (+ (double (w-ind :any)) (double (reduce-kv (fn [s o _] (+ (double s) (double (w-ind o)))) 0.0 p-others)))
                                                                    p-obs (/ (+ (* (double (w-ind :any)) (double p-any))
                                                                                (double (reduce-kv (fn [s o po] (+ (double s) (* (double (w-ind o)) (double po)))) 0.0 p-others)))
                                                                             s-ind)]
                                                                (- (double ci) (* (double times) (Math/log (max 1.0e-300 p-obs))))))
                                                            0.0 all-obs))
                                [w-place w-indep] (fe/belief [(- (Math/log w-nil0) c-place-all) (- (Math/log (- 1.0 w-nil0)) c-indep-all)])]]
                      [sense (assoc (update-vals w-ind #(* (double w-indep) (double %))) nil w-place)])))))

(defn- by-place-itself
  "How much of what came of a row is told by the place, and not by another sense or by chance, by what is learned of that."
  [state {:keys [goes-by by-sharp]} [look :as row] came of-place]
  (if-not (or (of-place? row) (and (of-agent? row) (contains? goes-by (nth look 1)))) 1.0
          (let [sense (nth look 1)
                of-sense [sense (get goes-by sense) by-sharp]
                w-place (place-share (get goes-by sense) (boolean (seq (preds-of state sense))))
                c-place (double (of-place))
                c-both (double (in-either-way state of-sense c-place came))]
            (Math/exp (- c-both (- c-place (Math/log w-place)))))))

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
  ..], and for each thing that signals bring or each sense of a place, `:by-chance`. The state is asked
  for the senses of the agent."
  [level rows]
  (let [tell (reduce (fn [tell [state row by-had base]]
                       (if (< 1.0 (double (reduce + (map total (vals by-had)))))
                         (let [[what ds] (if (brings? row) [(peek (first row)) of-chance] [nil doubts])
                               by-plain (before-now by-had)
                               by (by-doubt state level ds by-plain base)
                               much (double (by-place-itself state level row by-had #(all-cost state (dissoc (as-sure level row) :of-sense) nil by-plain base (keys by-plain))))]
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
      (let [parted? (and (senses/several? state) (or (map? (first row)) (and (vector? (first row)) (map? (ffirst row)))))
            row (if parted? (ffirst (in-parts state row nil)) row)
            of-row (fn [rows] (get (by-had (parted state rows)) (bare row)))
            had (nth row 2 nil)
            holds? (partial every? (fn [[sense looks]] (contains? looks (get had sense))))]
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

(defn first-only-cost
  "Exact cost of seeing `look` for the first time at a new place (`rows` empty, `table` nil), when several senses tell of places."
  ^double [state level look]
  (reduce (fn [sum [row out]]
            (+ (double sum)
               (let [level' (as-sure level row)
                     of-sense (:of-sense level')]
                 (if of-sense
                   (once-told state of-sense (nth row 2 nil) out #(anywhere state (bare row) %))
                   (guarded-cost state level' nil {(nth row 2 nil) {out 1}} #(anywhere state (bare row) %))))))
          0.0 (in-parts state [nil ::first] look)))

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
  ^double [{:keys [rules]} {:keys [along]} [look signal]] (double (get along (and (not (vector? look)) (topology/names? rules signal look)))))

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
  ^double [{:keys [priced] :as state} level row each outs]
  (let [level (as-sure level row) cost (costs state) base #(anywhere state row %) along (goes-along state level row) other (cost level nil outs base)]
    (if (or (empty? each) (= ::first (second row)) (zero? along)) other
        (let [by-had? (not (alone? state))
              ways (if (and priced (next each))
                     (let [open (into {} (map (juxt identity base)) (into #{} (mapcat keys) (if by-had? (mapcat vals each) each)))
                           hads (when by-had? (distinct (mapcat keys each)))
                           by (when by-had? (asked-by state hads))
                           of-sense (:of-sense level)
                           by-ctx (when of-sense
                                    (let [sense (first of-sense) usual (:usual state)]
                                      (into {[::any sense] (get usual [::any sense])}
                                            (for [had hads as (keys had) :when (now? as) :let [k [::by sense (peek as) (get had as)]]]
                                              [k (get usual k)]))))
                           wkey [::wherever each along (:guarded level) (:doubts level) of-sense open by-ctx
                                 (when by-had? (guards-at-most state (count by)))
                                 (when by-had? (into {} (map (juxt identity (partial looks-known state))) by))]]
                       (or (get @priced wkey)
                           (let [res (wherever level along cost by-had? each open)]
                             (vswap! priced assoc wkey res)
                             res)))
                     (wherever level along cost by-had? each base))]
          (either along (of-any (map (fn [[nats known]] (+ (double nats) (double (cost level known outs base)))) ways)) other)))))

(defn untried "The rows of a place that nothing is `known` of there, by those that go `together`." [known rows] (into {} (remove (fn [[row]] (contains? known (bare row)))) rows))

(defn- each-of [{:keys [priced] :as state} all]
  (if-not priced
    (by-place (map #(together state %) all))
    (let [k [::by-place all]]
      (or (get @priced k)
          (let [res (by-place (map #(together state %) all))]
            (vswap! priced assoc k res)
            res)))))

(defn once-came
  "What may stand at a place, `alike` [[nats all ..] ..] with how surprising each is by all that is
  known of the place, once these `rows` came there as well, that nothing was known of. `all` has the
  rows of each other place where that stands."
  [state level alike rows]
  (let [by-row (together state rows)]
    (mapv (fn [[nats all :as one]] (let [each (each-of state all)] (assoc one 0 (+ (double nats) (of-all #(as-stands state level %1 (get each %1) %2) by-row))))) alike)))

(defn as-others
  "How surprising the rows of a place are that nothing was known of there, by what other places do where
  the same may stand, `alike` (`once-came`). nil if none of those tells anything of these rows."
  [state level alike rows]
  (let [all (fn [alike] (fe/log-sum-exp (map (comp - first) alike))) kinds (into #{} (map bare) (keys (parted state rows)))]
    (when (some (fn [[_ of-each]] (let [each (each-of state of-each)] (some #(contains? each %) kinds))) alike) (- (double (all alike)) (double (all (once-came state level alike rows)))))))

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

(defn- as-by-others
  "What a sense tells when place-independent (`:any` and earlier senses in `now`), by what is `usual`: [[{} out how-likely] ..]."
  [{:keys [usual] :as state} [sense goes-by by-sharp] now]
  (let [n (inc (double (senses/how-many state sense)))
        w-indep (- 1.0 (place-share goes-by (boolean (seq (preds-of state sense)))))
        known (or goes-by {})
        avail (vec (keys now))
        k (count avail)
        w-any (double (get known :any (if (zero? k) 1.0 0.1)))
        def-other (if (zero? k) 0.0 (/ 0.4 k))
        all (+ w-any (double (reduce (fn [s o] (+ (double s) (double (get known o def-other)))) 0.0 avail)))
        cands (into (set (keys (get usual [::any sense])))
                    (mapcat #(keys (get usual [::by sense % (get now %)]))) avail)]
    (for [out cands]
      [{} out (delay (* w-indep (/ (+ (* w-any (any-prob usual sense n out))
                                      (double (reduce (fn [s o] (+ (double s) (* (double (get known o def-other))
                                                                                 (by-prob usual by-sharp sense o (get now o) n out))))
                                                      0.0 avail)))
                                   all)))])))

(defn- collapse-ways
  "Merges `[of guard out p]` entries with identical `[of guard out]` by lazily summing their weights."
  [ways]
  (let [grouped (reduce (fn [m [of guard out p]]
                          (let [k [of guard out]]
                            (assoc! m k (conj (get m k []) p))))
                        (transient {}) ways)]
    (reduce-kv (fn [acc [of guard out] ps]
                 (conj acc [of guard out (if (next ps)
                                           (delay (reduce + 0.0 (map deref ps)))
                                           (first ps))]))
               [] (persistent! grouped))))

(defn- all-senses
  "What comes of a signal where several senses `told` the look, in ways that exclude each other, [[of guard out how-likely] ..]. `tell` gives
  that for each row that it is told in, whether the agent stays and what each sense shows then."
  [state {:keys [goes-by by-sharp]} [look signal :as row] tell]
  (let [asked (fn [ways] (collapse-ways (keep (fn [[of guard out p]] (when-let [guard (if-it-shows look guard)] [of guard out p])) ways)))
        one (fn [a b] (when (= a b) a))]
    (if (vector? look) (let [look (first look)] (collapse-ways (keep (fn [[of guard out p]] (when-let [guard (if-it-shows look guard)] [of guard out p])) (tell (ffirst (in-parts state row nil))))))
        (let [stays (asked (tell [[:stay] signal]))]
          (concat (filter (fn [[_ _ out]] (gone? out)) stays)
                  (reduce (fn [ways [sense was]]
                            (let [ways-of-it (asked (tell [[::at sense was] signal]))
                                  w-place (place-share (get goes-by sense) (boolean (seq (preds-of state sense))))
                                  of-sense [sense (get goes-by sense) by-sharp]
                                  placed (mapv (fn [[of guard out q]] [of guard out (delay (* w-place (double @q)))]) ways-of-it)]
                              (collapse-ways
                                (for [[of guard now p] ways
                                      [of' guard' out q] (concat placed (map (partial cons of) (as-by-others state of-sense now)))
                                      :let [guard (both guard guard')] :when guard]
                                  [(one of of') guard (assoc now sense out) (delay (* (double @p) (double @q)))]))))
                          (for [[of guard out p] stays :when (= :stay out)] [of guard {} p]) (map (fn [s] [s (get look s)]) (senses/place-order state (keys look)))))))))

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
  (let [by-row (comp by-had (partial parted state)) known-here (by-row known) now (by-row rows) plain-now (by-row (plain rows))
        stand-each (when-not (alone? state) (:standing-each (:before-mem state)))
        with-had (partial map (fn [[odds id all]] [odds id (if (and stand-each (not= :new id)) (stand-each id) (by-place (map by-row all)))]))
        standing-raw standing likes-raw likes standing (with-had standing) likes (with-had likes) here (delay (as-known-here state level to may-be rows)) else (delay (- 1.0 (double @here)))
        part (fn [level [how-much of known] outs base] (for [[guard out p] (foretelling state level known outs base)] [of guard out (delay (* (double @how-much) (double @p)))]))
        parts (fn [row]
                (let [level (as-sure level row) outs (get now row) plain-outs (get plain-now row) base #(anywhere state row %) new? (and known (not (contains? known-here row)))
                      whatever-stands (mapcat #(part level % plain-outs base) (concat (by-what-stands state level else standing row plain-outs base) (when new? (by-what-stands state level here likes row plain-outs base))))]
                  (concat (when (and known (not new?)) (part level [here nil (get known-here row)] outs #(usually state to row %))) (remove (fn [[_ _ out]] (= :out out)) whatever-stands) (led-on state level to row outs whatever-stands))))
        ;; one by one what may be so of the place as a whole, as what several senses tell then goes together
        memo-parts (memoize parts)
        by-each (fn [row] (all-senses state level row memo-parts))
        parts (if (senses/several? state) by-each parts) raw (if (senses/several? state) (fn [rows] (map bare (keys rows))) nil)]
    (for [[look signal :as row] (distinct (if raw (mapcat raw (list* known rows (mapcat peek (concat standing-raw likes-raw)))) (mapcat keys (list* known-here now (map peek (concat standing likes)))))) :when (and look (not (contains? #{nil ::first ::left} signal)) (asked? signal))
          [of guard out p] (parts row) :let [rule (as-rule state row guard out)] :when rule]
      (assoc rule :weight p :of of))))
