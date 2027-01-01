(ns holon.columns.frame-memory
  "What is known of the world as frames (`holon.columns.frame-api`), and what it takes to say so: the frames
  with what is at their places, how they lie, where ways lead, and what is filed as what. Nothing here
  asks where the agent is."
  (:require [holon.columns.composition :as composition]
            [holon.columns.frame-topology :as topology]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.senses :as senses]
            [holon.free-energy :as fe]))

(def ^:private shares "How much may hold of what is alike." composition/shares)
(def ^:private along
  "How much of what comes of a signal may go along with what stands at a place wherever that stands, [[share p] ..],
  and how likely that is to begin with, by whether the rules name the signal. Nothing does if all is of the
  place itself. Where the rules lead somewhere it is rather that, and for all else it rather goes along."
  (let [each (fn [none] (into [[0.0 none]] (map #(vector % (/ (- 1.0 (double none)) (count shares)))) shares))] {true (each 0.9) false (each 0.1)}))
(defn- on-average "Which of some shares, [[share p] ..], is to be expected, if `told` has the logarithm of how likely each makes what came."
  [shares told] (reduce + 0.0 (map (fn [[share] p] (* (double share) (double p))) shares (fe/belief (map (fn [[_ p] nats] (+ (Math/log (double p)) (double nats))) shares told)))))

(def news "How often something new may come, against one that came once." [0.1 1.0 10.0 100.0])
(defn- so-often "How likely each of the `news` is if this is `told` of them, how likely each makes what came as a logarithm. The fewer frames the better, until that tells otherwise."
  [told] (fe/belief (map (fn [sum new] (- (double sum) (Math/log (double new)))) told news)))
(defn none [] {:frames {} :with {} :where {} :next 0 :size {} :alike 0.85 :along (update-vals along #(on-average % (repeat 0.0))) :doubts place/unsure :by-chance {} :goes-by {} :by-sharp {} :sense-order [] :guarded 0.1 :news (let [rarely (so-often (repeat 0.0))] {:met rarely :stands rarely})})
(defn odds "What is known of how much is alike, new, in doubt and depends on what the agent shows." [memory] (select-keys memory [:alike :along :doubts :by-chance :guarded :news]))

(def links-only "The rules of a frame of which no rules are known. It has one place, and all that leads on is a link." (topology/by-rules nil))

(def nothing
  {:senses {} ; what is known of what comes by each of them
   :looks looks/nothing ; which of that places show
   :outcomes {} ; what signals brought so far, {what {:numbers {value number} :values [value ..]}}
   :its-own #{} ; the senses that tell of the agent and not of the place
   :others [] ; all as it is by other ways to explain what was sensed (`way`), as long as they are likely enough
   :given-up {} ; which senses are the agent's own and which places have to do with each other by those that are not followed any more: how much dearer that was than the best one when it was asked last, and at which moment
   :hints {} ; how likely each does, before anything was sensed
   :told 0.0 ; what it takes to say so, and which rules there are
   :rulesets [links-only] ; the rules that a new frame may begin with. A signal that they do not name is a link
   :held [] ; those of them that some frame has, which is what was paid for
   :ties [] ; which places have to do with each other, [[kind given there] ..]: the signal after the one moment `:does` something where the agent was at the other, or `:asks` for what is there
   :shares [] ; what each visit that is over may have been: [[what-it-is-taken-for {[[frame place] ..] nats}] ..], where the agent was at each moment of it, both told by the first moment there, and how surprising that is among all
   :filed {} ; what some of them are taken for whatever is likeliest, {visit [[frame place] ..]}
   :against {} ; what others take some of them for, and how surprising that was, {visit {[[frame place] ..] nats}}
   :gone {} ; what some of them are not, as what came later spoke against it, and when that was found: {visit {[[frame place] ..] moment}}
   :apart 0.0 ; what it takes to take them for that, next to the `:others` that take them for something else
   :ways 3 ; how many more ways to take them are followed than the best one of each kind
   :memory (none) ; all frames there are
   :usual {} ; {signal {kind times}}
   :before {:memory (none) :usual {} :cost 0.0} ; all when the visit began: what was filed since is no proof
   :guesses [] :visit 0
   :most 64 ; as many guesses are kept, if as many are likely enough
   :enough 4 ; and as many do to ask roughly, as that was found out the last time (`roughly`)
   :asked {:rules 3 :ties 3 :readings 1 :views 7} ; as many rules are asked for at a time that may hold as well, as many ties, as many other readings of visits, and as many other ways to take what the senses tell for the agent's own. If none are, what is held is left as it is
   :left-out {} ; how many of each were not when all was gone through again, as they seemed to save less
   :trail [] ; what was sensed in this visit, and what each signal brought, [[signal look brought had] ..], without a look if nobody saw what the place shows then
   :surprise 0.0 ; of all steps, one after the other
   :hindsight 0.0 ; how much less it would have been with what was only found out later
   :log [] ; all that was sensed, what the signals brought, and what it costs by what is known now, [[signal sensed looks brought nats] ..]
   :moments [] ; where that was, for all visits that are over: [[piece place-in-it] ..], nil if nobody saw it
   :cells topology/no-cells ; what places are called
   :kept nil ; all as it was before a visit that is not learned from, and is to be again once that is over
   :next-fit 16})

(defn- naming
  "What it takes to say which frame of a level it is, of `size` pieces, or a new
  one. `n` pieces are in frames that it may be. If there are none it is new, and
  nothing has to be said. How often one is new is another question for those that the
  agent meets than for those that stand at places, so it is asked by the `role`."
  ^double [level role n size]
  (if (zero? (long n)) 0.0
      (- (Math/log (double (reduce + 0.0 (map (fn [w new] (* (double w) (/ (double (or size new)) (+ (double n) (double new))))) (get-in level [:news role]) news)))))))

;; ------------------------------------------------------------- one way to file

(defn row-there "A row of what lies in a frame, with the signal as it is called there." [[look signal :as row] shift] (if (nil? look) row (assoc row 1 (topology/called shift signal))))
(defn as-there "The rows of what lies in a frame, as `row-there`." [rows shift] (if (topology/renames? shift) (update-keys rows #(row-there % shift)) rows))
(defn- moved "A piece as it lies in a frame. Places of it that are one there tell what both do." [rules piece shift]
  (if shift (reduce-kv (fn [m at rows] (let [to (topology/on rules at shift) rows (as-there rows shift)] (assoc m to (if-let [was (get m to)] (place/plus was rows 1) rows)))) {} piece) piece))
(defn there "What a piece that lies in a frame tells of a place there." [rules piece at shift]
  (some-> (if-let [own (topology/off rules at shift)] (get piece own) (some (fn [[own rows]] (when (= at (topology/on rules own shift)) rows)) piece)) (as-there shift)))
(def spot "Where all is in the frame that stands at a place: that has no other." [])

(defn rules-of
  "The rules of a frame. One that is new to a guess is called by which of all it has."
  [{:keys [memory rulesets]} id] (if (vector? id) (nth rulesets (peek id)) (get-in memory [:frames id :rules])))

(defn within "The state with the rules of a frame." [state id] (assoc state :rules (rules-of state id)))

(defn which-rules
  "What it takes to say which rules a new frame has: those that many have are likely.
  `had` tells how many have each."
  ^double [{:keys [rulesets]} had {:keys [shape]}]
  (- (Math/log (/ (+ (double (get had shape 0)) (/ 1.0 (count rulesets))) (+ (double (reduce + 0 (vals had))) 1.0)))))

(defn rules-had "How many frames the agent has been in have which rules." [{:keys [frames]}] (frequencies (keep (fn [[_ {:keys [size rules]}]] (when (:met size) (:shape rules))) frames)))
(defn role
  "Where a piece is, by its key: `:met` on the way of the agent, [visit piece],
  or it `:stands` at a place of a frame, [frame place]. That makes no two kinds
  of frames: what the agent met has places where others stand, and lies in others
  itself (`lying`). But what a piece tells is filed once. What a frame knows is
  asked from everywhere, by the same prices, and never told it a second time."
  [key] (if (vector? (peek key)) :stands :met))
(defn- with [frame piece sign] (reduce-kv (fn [f at rows] (let [t (place/plus (get f at {}) rows sign)] (if (empty? t) (dissoc f at) (assoc f at t)))) frame piece))

;; ------------------------------------------------------------- where ways lead

(defn- has-vec-out? [rows]
  (boolean (and rows
                (reduce-kv (fn [_ _ outs]
                             (if (reduce-kv (fn [_ o _] (if (vector? o) (reduced true) false)) false outs)
                               (reduced true)
                               false))
                           false rows))))

(defn counts-as [rows as]
  (if-not (has-vec-out? rows)
    rows
    (update-vals rows (fn [outs]
                        (if (reduce-kv (fn [_ o _] (if (vector? o) (reduced true) false)) false outs)
                          (reduce-kv (fn [m out n] (if-let [out (if (vector? out) (as out) out)] (update m out (fnil + 0) n) m)) {} outs)
                          outs)))))

(defn resolved
  "The rows with where ways lead by what is filed now, `[:to frame place]`. A way
  into a piece that is not filed tells nothing."
  [level rows]
  (let [{:keys [where frames]} (get level :whole level)]
    (counts-as rows (fn [[_ key at]] (when-let [[id shift] (get where key)] [:to id (topology/on (get-in frames [id :rules]) at shift)])))))

(defn dest
  "How likely a way leads to a certain place of a frame, if nothing is known of
  it: by how many of all `n` pieces the frame has, `size`, and to any of the
  places that are `known` of it or to one more, if it can have more."
  ^double [rules level n size known]
  (/ (Math/exp (- (naming level :met n size))) (max 1.0 (+ (double known) (if (topology/more? rules known) 1.0 0.0)))))

(defn into-filed
  "How likely a way leads to a certain place of a frame, as all is filed now. The
  piece it comes from is one more than there are."
  ^double [level id]
  (let [{:keys [table size rules]} (get-in level [:frames id])] (dest rules level (inc (long (get-in level [:size :met] 0))) (:met size) (count table))))

(defn- inactive-senses
  "Set of senses learned not to go by the place (`goes-by[s][nil] < 0.5`), nil if none."
  [goes-by]
  (when (seq goes-by)
    (reduce-kv (fn [s k m]
                 (if (< (double (get m nil 1.0)) 0.5)
                   (conj (or s #{}) k)
                   s))
               nil goes-by)))

(defn- active-look-with
  "Projects a map look excluding `inactive` senses (keeping `look` if all would be dropped)."
  [inactive look]
  (if (and inactive (map? look))
    (let [active (reduce-kv (fn [m s v] (if (contains? inactive s) m (assoc m s v))) {} look)]
      (if (seq active) active look))
    look))

(defn- active-look
  "Projects a map look to senses that go by the place (`goes-by[s][nil] >= 0.5`)."
  [goes-by look]
  (active-look-with (inactive-senses goes-by) look))

(defn- maximal-looks-with
  "Projects looks using precomputed `inactive` senses and drops partial looks strictly subsumed by fuller looks."
  [inactive looks]
  (if (empty? looks)
    []
    (if (nil? (next looks))
      [(active-look-with inactive (first looks))]
      (let [proj (distinct (map #(active-look-with inactive %) looks))]
        (if-not (and (next proj) (some map? proj))
          (vec proj)
          (filterv (fn [a]
                     (not (and (map? a)
                               (some (fn [b]
                                       (and (map? b) (< (count a) (count b))
                                            (every? (fn [[k v]] (= v (get b k))) a)))
                                     proj))))
                   proj))))))

(defn- maximal-looks
  "Projects looks to active place senses and drops partial looks strictly subsumed by fuller looks."
  [goes-by looks]
  (maximal-looks-with (inactive-senses goes-by) looks))

(defn- place-keys-of
  "Keys of a look for frame matching, ignoring senses learned not to go by the place (`goes-by[s][nil] < 0.5`)."
  [goes-by look]
  (senses/keys-of (active-look goes-by look)))

(defonce ^:private agreeing-of-cache (atom []))

(defn- agreeing-of-index
  "Caches `[proj-of at-look ks-of]` for multi-sense `looks-of` and `inactive` senses by identity."
  [looks-of inactive]
  (let [ring @agreeing-of-cache
        n (count ring)]
    (or (loop [i (dec n)]
          (when (>= i 0)
            (let [e (nth ring i)]
              (if (and (identical? looks-of (nth e 0)) (= inactive (nth e 1)))
                (nth e 2)
                (recur (dec i))))))
        (let [proj-of (reduce-kv (fn [m at ls] (assoc m at (maximal-looks-with inactive ls))) {} looks-of)
              at-look (reduce-kv (fn [m at some-looks]
                                   (reduce (fn [m2 l]
                                             (reduce (fn [m3 k] (update m3 k (fnil conj #{}) at))
                                                     m2 (senses/keys-of l)))
                                           m some-looks))
                                 {} proj-of)
              ks-of (keys looks-of)
              res [proj-of at-look ks-of]]
          (swap! agreeing-of-cache (fn [v] (let [v (conj v [looks-of inactive res])] (if (> (count v) 32) (subvec v 1) v))))
          res))))

(defn- agreeing
  "At how many places something that shows `looks`, {place looks}, is like a frame
  with the same `rules` for each way to lay it there, {shift places}."
  ([rules looks-of looks] (agreeing rules looks-of looks nil))
  ([rules looks-of looks goes-by]
   (if-not (or (some map? (mapcat val looks-of)) (some map? (mapcat val looks)))
     (let [at-look (reduce-kv (fn [m at some-looks] (reduce (fn [m look] (update m look (fnil conj #{}) at)) m some-looks)) {} looks-of)
           by-at (topology/single-origins-by-at rules)]
       (if by-at
         (persistent!
           (reduce-kv (fn [counts at some-looks]
                        (if-let [to-sh (by-at at)]
                          (reduce (fn [c look]
                                    (if-let [tos (get at-look look)]
                                      (reduce (fn [c2 to]
                                                (let [sh (to-sh to)]
                                                  (assoc! c2 sh (inc (long (get c2 sh 0))))))
                                              c tos)
                                      c))
                                  counts some-looks)
                          (let [ks (keys looks-of)]
                            (reduce (fn [c look]
                                      (reduce (fn [c2 to]
                                                (reduce (fn [c3 sh] (assoc! c3 sh (inc (long (get c3 sh 0)))))
                                                        c2 (topology/origins rules at to ks)))
                                              c (get at-look look)))
                                    counts some-looks))))
                      (transient {}) looks))
         (frequencies (for [[at some-looks] looks look some-looks to (get at-look look) shift (topology/origins rules at to (keys looks-of))] shift))))
     (let [inactive (inactive-senses goes-by)
           [proj-of at-look ks-of] (agreeing-of-index looks-of inactive)
           by-at (topology/single-origins-by-at rules)]
       (if by-at
         (persistent!
           (reduce-kv (fn [counts at some-looks]
                        (let [here (maximal-looks-with inactive some-looks)
                              cands (reduce (fn [s l]
                                              (reduce (fn [s2 k]
                                                        (if-let [ats (get at-look k)] (into s2 ats) s2))
                                                      s (senses/keys-of l)))
                                            #{} here)]
                          (if (empty? cands)
                            counts
                            (let [to-sh (by-at at)]
                              (reduce (fn [c to]
                                        (let [there (get proj-of to)]
                                          (if (some (fn [a] (some #(senses/agree? a %) there)) here)
                                            (if to-sh
                                              (let [sh (to-sh to)]
                                                (assoc! c sh (inc (long (get c sh 0)))))
                                              (reduce (fn [c2 sh] (assoc! c2 sh (inc (long (get c2 sh 0)))))
                                                      c (topology/origins rules at to ks-of)))
                                            c)))
                                      counts cands)))))
                      (transient {}) looks))
         (frequencies (for [[at some-looks] looks
                            :let [here (maximal-looks-with inactive some-looks)
                                  cands (into #{} (comp (mapcat senses/keys-of) (mapcat #(get at-look %))) here)]
                            to cands
                            :let [there (get proj-of to)]
                            :when (some (fn [a] (some #(senses/agree? a %) there)) here)
                            shift (topology/origins rules at to ks-of)]
                        shift)))))))

(defn lays
  "The ways to lay a piece on a frame, those that agree in most places first. A
  frame holds together, so they have to have a place in common."
  ([rules looks-of piece] (lays rules looks-of piece nil))
  ([rules looks-of piece goes-by]
   (->> (agreeing rules looks-of (update-vals piece place/shown) goes-by) (sort-by (comp - val)) (take 4) (mapv key))))

(def ^:private ^double log-n-shares (Math/log (double (count composition/shares))))

(defn- alone-base
  "Prior-independent `[base-al share]` for `composition/alone` on `more`, so `odds = exp(min(690, log(prior) + base-al))`."
  [more]
  (let [[^double a0 ^double a1 ^double a2 ^double a3]
        (reduce-kv (fn [[^double s0 ^double s1 ^double s2 ^double s3] _ mv]
                     (let [m (double mv)]
                       [(+ s0 (Math/log (+ 0.5 (* 0.5 m))))
                        (+ s1 (Math/log (+ 0.1 (* 0.9 m))))
                        (+ s2 (Math/log (+ 0.01 (* 0.99 m))))
                        (+ s3 (Math/log (+ 0.001 (* 0.999 m))))]))
                   [0.0 0.0 0.0 0.0] more)
        mx (max (max a0 a1) (max a2 a3))
        e0 (Math/exp (- a0 mx))
        e1 (Math/exp (- a1 mx))
        e2 (Math/exp (- a2 mx))
        e3 (Math/exp (- a3 mx))
        sum (+ e0 e1 e2 e3)
        base-al (- (+ mx (Math/log sum)) log-n-shares)
        sh (/ (+ (* e0 0.5) (* e1 0.9) (* e2 0.99) (* e3 0.999)) sum)]
    [base-al sh]))

(defonce ^:private known-first-cache (atom []))

(defn- known-first-map
  "Per-`(table, sense-order, its-own, senses-keys)` lazy map of `there -> (by-had (parted state {[nil ::first] first-rows}))`."
  [state level table]
  (let [ord (:sense-order level)
        own (:its-own state)
        sk (set (keys (:senses state)))
        ring @known-first-cache
        n (count ring)]
    (or (loop [i (dec n)]
          (when (>= i 0)
            (let [e (nth ring i)]
              (if (and (identical? table (nth e 0)) (= ord (nth e 1)) (= own (nth e 2)) (= sk (nth e 3)))
                (nth e 4)
                (recur (dec i))))))
        (let [box (atom {})]
          (swap! known-first-cache (fn [v] (let [v (conj v [table ord own sk box])] (if (> (count v) 16) (subvec v 1) v))))
          box))))

(defn- lying-of-other
  "All shifts of a single `frame` that explain at least one place in `looks`: [[shift places more base-al share] ..]."
  ([state level rules frame q-looks looks' single? base-nil]
   (lying-of-other state level rules frame q-looks looks' single? base-nil nil nil))
  ([state level rules {:keys [table looks] :as _frame} q-looks looks' single? base-nil denom-of parts-of]
   (let [goes-by (:goes-by level)
         shifts (keys (agreeing rules looks looks' goes-by))]
     (if (empty? shifts)
       []
       (let [q-keys (vec (keys q-looks))
             by-shift (topology/shift-places rules shifts q-keys table)
             ws (:doubts level)
             fast-single? (and single? (== 4 (count ws)))
             w0 (if fast-single? (double (nth ws 0)) 0.0)
             w1 (if fast-single? (double (nth ws 1)) 0.0)
             w2 (if fast-single? (double (nth ws 2)) 0.0)
             w3 (if fast-single? (double (nth ws 3)) 0.0)
             bn (double base-nil)
             kf-box (when-not single? (known-first-map state level table))
             flp-cache (when-not single? (volatile! {}))
             ratio-cache (when-not single? (volatile! {}))]
         (into []
               (keep (fn [shift]
                       (let [places (get by-shift shift)
                             more (if fast-single?
                                    (reduce-kv
                                      (fn [m at there]
                                        (let [lk (get q-looks at)
                                              known (get (get table there) [nil ::place/first])
                                              ratio (if (empty? known)
                                                      1.0
                                                      (let [tot (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 known))
                                                            had (double (get known lk 0))
                                                            p (+ (* w0 (/ (+ had (* 0.001 bn)) (+ tot 0.001)))
                                                                 (* w1 (/ (+ had (* 0.01 bn)) (+ tot 0.01)))
                                                                 (* w2 (/ (+ had (* 0.1 bn)) (+ tot 0.1)))
                                                                 (* w3 (/ (+ had bn) (+ tot 1.0))))]
                                                        (/ p bn)))]
                                          (assoc m at ratio)))
                                      {} places)
                                    (reduce-kv
                                      (fn [m at there]
                                        (let [lk (get q-looks at)
                                              rk [there lk]
                                              ratio (if-let [c (when ratio-cache (get @ratio-cache rk))]
                                                      (double c)
                                                      (let [r (if single?
                                                                (/ (double (place/first-look state level (get table there) lk)) bn)
                                                                (let [t-first (get (get table there) [nil ::place/first])]
                                                                  (if (empty? t-first)
                                                                    1.0
                                                                    (let [denom (double (if denom-of
                                                                                          (get denom-of lk)
                                                                                          (place/first-look state level nil lk)))
                                                                          num (if (map? lk)
                                                                                (let [flp (or (get @flp-cache there)
                                                                                              (let [kn (or (get @kf-box there)
                                                                                                           (let [k0 (place/by-had (place/parted state {[nil ::place/first] t-first}))]
                                                                                                             (swap! kf-box assoc there k0)
                                                                                                             k0))
                                                                                                    f (place/prep-first-look-parts state level kn)]
                                                                                                (vswap! flp-cache assoc there f)
                                                                                                f))
                                                                                      parts (if parts-of (get parts-of lk) (place/in-parts state [nil ::place/first] lk))]
                                                                                  (double (flp parts)))
                                                                                (place/first-look state level (get table there) lk))]
                                                                      (/ (double num) denom)))))]
                                                        (when ratio-cache (vswap! ratio-cache assoc rk r))
                                                        r))]
                                          (assoc m at ratio)))
                                      {} places))]
                         (when (some #(> (double %) 1.0) (vals more))
                           (let [[base-al sh] (alone-base more)]
                             [shift places more base-al sh])))))
               shifts))))))

(defn lying
  "Which other frames may lie in one that shows `looks` at its places, {place
  look}, and how: [[odds share id shift places one] ..], best first, each against that
  it does not lie there and as if there were no others. One look in common is enough,
  and each way to lay it that explains one is told for itself. What has a single place
  does not lie there, it stands there (`standing`). It has to be said that
  one begins there, which is as rare as such frames are among all places that are known, which
  one, and at which of its places. Then each place that both have is as the other
  one has it, or something else is there, and how much of it holds is the `share`.
  The `places` that correspond are {place place-there}, and of `one` the `composition`
  tells what it makes of it with others. Both have the same `:rules`. `:but` is a frame
  of the level that is left out."
  [{:keys [rules] :as state} {:keys [frames size but with goes-by] :as level} id looks]
  (let [others (filterv (fn [[other frame]] (and (next (:looks frame)) (topology/same? rules (:rules frame)) (not= other id) (not= other but))) frames)]
    (if (empty? others)
      ()
      (let [single? (not (senses/several? state))
            base-nil (if single? (/ 1.0 (inc (double (senses/how-many state)))) 0.0)
            alike (into #{} (mapcat (fn [look] (mapcat #(get with %) (place-keys-of goes-by look)))) (vals looks))
            all (reduce + 0 (map (comp :met :size val) others))
            begins (- (Math/log (/ (+ (double (count others)) 0.5) (+ (double (get size :stands 0)) 1.0))))
            looks' (update-vals looks vector)]
        (sort-by (comp - first)
                 (for [[other {:keys [table size] :as frame}] others
                       :when (alike other)
                       :let [log-prior (- (- (+ begins (naming level :met all (:met size)))) (Math/log (double (count table))))
                             prior (Math/exp log-prior)]
                       [shift places more base-al share] (lying-of-other state level rules frame looks looks' single? base-nil)
                       :let [one {:prior prior :more more}
                             odds (Math/exp (min 690.0 (+ log-prior (double base-al))))]]
                   [odds share other shift places one]))))))

(defonce ^:private lying-pair-cache (atom {}))
(defonce ^:private lying-res-cache (atom {}))
(defonce ^:private table-firsts-cache (atom []))

(defn- same-or-eq? [a b] (or (identical? a b) (= a b)))

(defn- firsts-of-table
  "Compact `{at first-row}` map for `table`, cached by pointer identity in a 64-slot ring."
  [table]
  (let [ring @table-firsts-cache
        n (count ring)]
    (or (loop [i (dec n)]
          (when (>= i 0)
            (let [e (nth ring i)]
              (if (identical? table (nth e 0))
                (nth e 1)
                (recur (dec i))))))
        (let [fs (reduce-kv (fn [m at rows]
                              (if-let [fr (get rows [nil ::place/first])]
                                (assoc m at fr)
                                m))
                            {} table)]
          (swap! table-firsts-cache (fn [v] (let [v (conj v [table fs])] (if (> (count v) 32) (subvec v 1) v))))
          fs))))

(defn- lying-cached-entry
  "Exact `lying` cache lookup returning `{:res ... :ones ... :arr-cache ...}` or nil when no other frames exist."
  [state rules {:keys [frames size but with goes-by doubts by-chance by-sharp sense-order news] :as level} id looks single? base-nil pair-cache res-cache others-cache]
  (let [shape (:shape rules)
        rkey (place/rules-key rules)
        build-others (fn []
                       (let [os (persistent!
                                  (reduce-kv (fn [acc other frame]
                                               (if (and (next (:looks frame)) (not= other id) (not= other but) (topology/same? rules (:rules frame)))
                                                 (conj! acc [other frame])
                                                 acc))
                                             (transient []) frames))
                             n (count os)
                             oids (mapv first os)
                             fvec (mapv second os)
                             all-met (loop [i 0 s 0]
                                       (if (== i n)
                                         s
                                         (recur (inc i) (+ s (long (get (:size (nth fvec i)) :met 0))))))]
                         [os oids all-met fvec]))
        [others other-ids all-met fvec]
        (if others-cache
          (let [oc @others-cache
                ok [shape rkey id but]]
            (if (and oc (identical? frames (nth oc 0)))
              (if-let [e (find (nth oc 1) ok)]
                (val e)
                (let [v (build-others)]
                  (vreset! others-cache [frames (assoc (nth oc 1) ok v)])
                  v))
              (let [v (build-others)]
                (vreset! others-cache [frames {ok v}])
                v)))
          (build-others))]
    (when (seq others)
      (let [n-stands (long (get size :stands 0))
            ms-key (when-not single?
                     [(:usual state)
                      (:its-own state)
                      sense-order
                      (or (:known-looks state)
                          (update-vals (:senses state) (comp count :looks)))])
            rk [single? shape rkey looks n-stands news other-ids]
            cached-res (get @res-cache rk)]
        (if (and cached-res
                 (== (double base-nil) (double (:base-nil cached-res)))
                 (same-or-eq? with (:with cached-res))
                 (same-or-eq? ms-key (:ms-key cached-res))
                 (same-or-eq? doubts (:doubts cached-res))
                 (same-or-eq? by-chance (:by-chance cached-res))
                 (same-or-eq? goes-by (:goes-by cached-res))
                 (same-or-eq? by-sharp (:by-sharp cached-res))
                 (let [fv (:frames-vec cached-res)
                       n (count fvec)]
                   (loop [i 0]
                     (if (= i n)
                       true
                       (if (identical? (nth fvec i) (nth fv i))
                         (recur (inc i))
                         false)))))
          cached-res
          (let [st (assoc state :rules rules)
                alike (if single?
                        (persistent!
                          (reduce-kv (fn [s _ look]
                                       (if-let [ids (get with look)]
                                         (reduce conj! s ids)
                                         s))
                                     (transient #{}) looks))
                        (persistent!
                          (reduce-kv (fn [s _ look]
                                       (reduce (fn [s2 k]
                                                 (if-let [ids (get with k)]
                                                   (reduce conj! s2 ids)
                                                   s2))
                                               s (place-keys-of goes-by look)))
                                     (transient #{}) looks)))
                begins (- (Math/log (/ (+ (double (count others)) 0.5) (+ (double n-stands) 1.0))))
                looks' (delay (update-vals looks vector))
                ms-prep (when-not single?
                          (delay
                            (let [uniq (distinct (vals looks))
                                  denom-of (reduce (fn [m lk] (assoc m lk (place/first-look st level nil lk))) {} uniq)
                                  parts-of (reduce (fn [m lk] (if (map? lk) (assoc m lk (place/in-parts st [nil ::place/first] lk)) m)) {} uniq)]
                              [denom-of parts-of])))
                raw-res (persistent!
                          (reduce (fn [acc [other {:keys [table size] :as frame}]]
                                    (if-not (contains? alike other)
                                      acc
                                      (let [log-prior (- (- (+ begins (naming level :met all-met (:met size)))) (Math/log (double (count table))))
                                            prior (Math/exp log-prior)
                                            pk [single? shape rkey (:looks frame) looks]
                                            pe (get @pair-cache pk)
                                            entries (if (and pe
                                                             (== (double base-nil) (double (:base-nil pe)))
                                                             (same-or-eq? ms-key (:ms-key pe))
                                                             (or (identical? table (:table pe))
                                                                 (= (firsts-of-table table) @(:firsts pe)))
                                                             (same-or-eq? doubts (:doubts pe))
                                                             (same-or-eq? by-chance (:by-chance pe))
                                                             (same-or-eq? goes-by (:goes-by pe))
                                                             (same-or-eq? by-sharp (:by-sharp pe)))
                                                      (:entries pe)
                                                      (let [[denom-of parts-of] (when ms-prep @ms-prep)
                                                            es (lying-of-other st level rules frame looks @looks' single? base-nil denom-of parts-of)
                                                            fs (delay (firsts-of-table table))]
                                                        (swap! pair-cache (fn [m]
                                                                            (assoc (if (> (count m) 4096) {} m)
                                                                                   pk {:base-nil base-nil :ms-key ms-key :table table :firsts fs :doubts doubts :by-chance by-chance
                                                                                       :goes-by goes-by :by-sharp by-sharp :entries es})))
                                                        es))]
                                        (reduce (fn [a [shift places more base-al share]]
                                                  (let [one {:prior prior :more more}
                                                        odds (Math/exp (min 690.0 (+ log-prior (double base-al))))]
                                                    (conj! a [odds share other shift places one])))
                                                acc entries))))
                                  (transient []) others))
                res (if (> (count raw-res) 1) (sort-by (comp - first) raw-res) raw-res)
                entry {:base-nil base-nil :with with :ms-key ms-key :doubts doubts :by-chance by-chance :goes-by goes-by :by-sharp by-sharp
                       :frames-vec fvec :res res :ones (delay (mapv peek res)) :arr-cache (volatile! {})}]
            (swap! res-cache (fn [m] (assoc (if (> (count m) 4096) {} m) rk entry)))
            entry))))))

(defn- lying-cached
  "Exact `lying` with bounded per-`other` shift/more caching and full-result caching keyed only by
  relevant multi-place same-shape frames (avoiding hashing full `:frames` or `:rules` maps)."
  [state rules level id looks single? base-nil pair-cache res-cache others-cache]
  (if-let [entry (lying-cached-entry state rules level id looks single? base-nil pair-cache res-cache others-cache)]
    (:res entry)
    ()))

(defn remembering
  "The state with `:lying` as a function that asks only once what may lie in a
  frame of a level, and `:saved` as one that asks only once what that saves."
  [state]
  (let [single? (not (senses/several? state))
        others-cache (volatile! nil)
        saved-cache (volatile! {})]
    (assoc state
           :saved composition/saved
           :tells composition/tells
           :lying (with-meta
                    (fn [{:keys [rules] :as st} level id looks]
                      (let [base-nil (if single? (/ 1.0 (inc (double (senses/how-many st)))) 0.0)]
                        (lying-cached st rules level id looks single? base-nil lying-pair-cache lying-res-cache others-cache)))
                    {::fast-lying (fn [{:keys [rules] :as st} level id looks]
                                    (let [base-nil (if single? (/ 1.0 (inc (double (senses/how-many st)))) 0.0)]
                                      (lying-cached-entry st rules level id looks single? base-nil lying-pair-cache lying-res-cache others-cache)))
                     ::saved-cache saved-cache}))))

(defn- arranged
  "How much less surprising the places are that a frame shows for the first time,
  `now` {place look}, as other frames may lie there, by what it showed before. All
  that lie there tell it together (`composition`)."
  ^double [{:keys [lying saved] :as state} level id before now]
  (if (empty? now)
    0.0
    (if-let [fast-fn (when (identical? saved composition/saved) (::fast-lying (meta lying)))]
      (if-let [entry (fast-fn state level id (merge before now))]
        (let [res (:res entry)]
          (if (empty? res)
            0.0
            (let [ac (:arr-cache entry)
                  now-keys (set (keys now))]
              (if-let [c (get @ac now-keys)]
                (double c)
                (let [ones @(:ones entry)
                      sc (::saved-cache (meta lying))
                      sk (when sc [ones now-keys])
                      c (double (or (when sk (get @sc sk))
                                    (let [v (double (first (saved ones now-keys)))]
                                      (when sc
                                        (vswap! sc (fn [m] (assoc (if (> (count m) 4096) {} m) sk v))))
                                      v)))]
                  (vswap! ac (fn [m] (assoc (if (> (count m) 512) {} m) now-keys c)))
                  c)))))
        0.0)
      (let [ls (lying state level id (merge before now))]
        (if (empty? ls)
          0.0
          (double (first (saved (map peek ls) (set (keys now))))))))))

(defn- first-looks-of
  "Active looks a place showed first (enriched by any missing sense present in row input looks, never row outcomes)."
  [goes-by rows]
  (let [firsts (keys (get rows [nil ::place/first]))]
    (if-not (some map? firsts)
      firsts
      (let [seen (into #{} (mapcat keys) firsts)
            extra (into {}
                        (for [[row] rows
                              :when (not= ::place/first (second row))
                              :let [l (first row)]
                              :when (map? l)
                              [s v] l
                              :when (and (not (contains? seen s))
                                         (<= 0.5 (double (get-in goes-by [s nil] 1.0))))]
                          [s v]))]
        (maximal-looks goes-by (if (seq extra) (map #(if (map? %) (merge extra %) %) firsts) firsts))))))

(defn alikes
  "The frames that a piece may belong to by what its places showed first, {id how
  many pieces of it are where this one is}. What came of signals there tells how
  well it fits. Did it name more frames as well, it would count twice."
  [{:keys [frames with goes-by]} role piece]
  (if (and (== 1 (count piece))
           (let [firsts (get (val (first piece)) [nil ::place/first])]
             (and (seq firsts)
                  (== 1 (count firsts))
                  (let [lk (key (first firsts))]
                    (not (map? lk))))))
    (let [lk (key (first (get (val (first piece)) [nil ::place/first])))
          cands (get with lk)]
      (if (empty? cands)
        {}
        (reduce (fn [m id]
                  (if-let [size (get-in frames [id :size role])]
                    (assoc m id size)
                    m))
                {} cands)))
    (let [looks (into [] (mapcat (fn [[_ rows]] (first-looks-of goes-by rows))) piece)
          maps? (some map? looks)
          cands (into #{} (comp (mapcat senses/keys-of) (mapcat #(get with %))) looks)]
      (into {}
            (keep (fn [id]
                    (when-let [size (get-in frames [id :size role])]
                      (when (or (not maps?)
                                (let [there (mapcat (partial maximal-looks goes-by) (vals (get-in frames [id :looks])))]
                                  (some (fn [a] (some #(senses/agree? a %) there)) looks)))
                        [id size]))))
            cands))))

(defn- fits
  "The frames a piece may belong to, and how it lies there: [[nats id shift] ..],
  with `:new` for a new one. They have the `rules` of the piece. `cost` tells how
  surprising the piece is in a frame, `laid` how it counts there, `said` what it
  takes to say that it is there, if a way led to it, and `ruled` which rules a new
  one has. How it `lies` by now is one of the ways."
  [{:keys [frames] :as level} rules cost role piece & [{:keys [said laid ruled lies lays-cache]}]]
  (let [some-of (alikes level role piece) all (reduce + 0 (vals some-of)) laid (or laid (constantly piece))
        gb (:goes-by level)]
    (into [[(+ (double (cost level :new (laid :new nil) nil)) (double (if said (said :new nil) (naming level role all nil))) (double (or ruled 0.0))) :new nil]]
          (for [[id size] some-of :let [{:keys [table looks] :as frame} (frames id)]
                shift (if (= :stands role)
                        [nil]
                        (distinct (concat (when (= id (first lies)) [(second lies)])
                                          (when (topology/same? rules (:rules frame))
                                            (if lays-cache
                                              (let [lk [(:shape rules) (:rules rules) looks piece gb]]
                                                (or (get @lays-cache lk)
                                                    (let [v (lays rules looks piece gb)]
                                                      (when (> (count @lays-cache) 4096) (vreset! lays-cache {}))
                                                      (vswap! lays-cache assoc lk v)
                                                      v)))
                                              (lays rules looks piece gb))))))]
            [(+ (double (cost level id (laid id shift) shift)) (double (if said (said id shift) (+ (naming level role all size) (Math/log (count table)))))) id shift]))))

(declare in-frame taken-out)

(defn at-each "What came of signals at each place where a frame stands, the rows of each." [{:keys [where frames]} id] (map #(get-in where [% 3 spot]) (get-in frames [id :at])))

(defn standing
  "What may stand at a place that tells these rows if nothing is known but the frames there
  are, [[nats id] ..], and `:new` for what is none of them. `key` is what it was filed as
  itself, which is no proof."
  [state level key rows]
  (let [taken-id (when (and key (contains? (:where level) key)) (first (get-in level [:where key])))
        same-m0? (and (:l1-priced state) (identical? level (:l1-m0 state)))
        level (taken-out level key)
        state (if (and same-m0? (not (identical? level (:l1-m0 state))))
                (assoc state :l1-m0 level)
                state)
        uid-cache (:usual-id-cache state)
        state (if (and uid-cache (not (identical? (:usual state) (:usual-uid-for state))))
                (let [u (:usual state)]
                  (assoc state :usual-uid (place/usual-uid uid-cache u) :usual-uid-for u))
                state)
        some-of (alikes level :stands {spot rows})
        all (reduce + 0 (vals some-of))
        by-row (place/together state rows)
        new-per-row (reduce-kv (fn [m row outs]
                                 (assoc m row (double (place/as-stands state level row nil outs))))
                               {} by-row)
        new-total (double (reduce-kv (fn [^double s _ ^double c] (+ s c)) 0.0 new-per-row))
        by-id (:standing-each level)
        frames (:frames level)
        n-rows (count by-row)]
    (into [[(+ new-total (naming level :stands all nil)) :new nil]]
          (for [[id size] some-of
                :let [each (or (when by-id (by-id id))
                               (place/by-place (map #(place/together state %) (at-each level id))))
                      eid (when (not= id taken-id) id)
                      delta (if (empty? each)
                              0.0
                              (if (< (count each) n-rows)
                                (reduce-kv
                                  (fn [^double d row ek]
                                    (if (or (= ::place/first (second row)) (empty? ek))
                                      d
                                      (if-let [e (find by-row row)]
                                        (let [base-c (double (get new-per-row row))
                                              c (double (place/as-stands state level row ek (val e) base-c eid))]
                                          (+ d (- c base-c)))
                                        d)))
                                  0.0 each)
                                (reduce-kv
                                  (fn [^double d row outs]
                                    (if (= ::place/first (second row))
                                      d
                                      (let [ek (get each row)]
                                        (if (empty? ek)
                                          d
                                          (let [base-c (double (get new-per-row row))
                                                c (double (place/as-stands state level row ek outs base-c eid))]
                                            (+ d (- c base-c)))))))
                                  0.0 by-row)))]]
            [(+ new-total delta (naming level :stands all size) (Math/log (count (get-in frames [id :table])))) id nil]))))

(defn standing-cost "How surprising that is, whichever it is." ^double [state level key rows]
  (cond (empty? rows) 0.0
        (every? #(= ::place/first (second %)) (keys rows))
        (let [outs (when (= 1 (count rows)) (get rows [nil ::place/first]))
              [once times] (when (and outs (= 1 (count outs))) (first outs))]
          (if (and (= 1 times) (map? once) (senses/several? state))
            (place/first-only-cost state level once)
            (double ((in-frame state nil) level :new {spot rows} nil))))
        :else
        (let [costs (map first (standing state level key rows)) best (double (reduce min costs))]
          (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) costs))))))))

(defn in-frame
  "How surprising a piece is in a frame. Each part of it is as the frame has it,
  or something else is there. The parts of what was met on a way are its places,
  and `other` tells how surprising it is if any frame may stand there, by which
  signals the rules name, the place and its rows. Those of
  what stands at a place are what came of a signal while a look was shown, and
  something else is what is usual. What is shown first calls up the frames that
  have it, so it is told before it is asked which one it is. `shift` tells how the
  piece lies in the frame, `id`, and what other frames may lie at places that are
  new to it (`arranged`). That saves no more than what these places show, as if it
  might have been any look. If it is dearer than `most` even so, that is enough.
  A frame that is yet to begin, of the `:whole` level, has its rules already."
  [state other]
  (let [alike-cache (volatile! {})
        stands-cache (volatile! nil)
        se-cache (:se-cache state)
        met-cache (:met-place-cache state)
        else-cache (when (and other met-cache) (volatile! {}))]
    (fn [{:keys [whole] :as level} id piece shift & [most]]
      (if-not other
        (let [sc @stands-cache
              sc-hit? (and sc se-cache
                           (identical? (:frames level) (:frames sc))
                           (= id (:id sc))
                           (identical? piece (:piece sc))
                           (= shift (:shift sc))
                           (= (:doubts level) (:doubts sc))
                           (= (:by-chance level) (:by-chance sc))
                           (= (:goes-by level) (:goes-by sc))
                           (= (:by-sharp level) (:by-sharp sc))
                           (= (:guarded level) (:guarded sc)))]
          (if sc-hit?
            (let [along-map (:along level)
                  eval-rows (fn [^double s ^double a-val rows-v]
                              (reduce (fn [^double acc [rkey at-set row outs ek other-c]]
                                        (let [ak [::as-row rkey a-val at-set row outs]
                                              c (if-let [cv (get @se-cache ak)]
                                                  (double cv)
                                                  (let [cv (double (place/as-stands state level row ek outs other-c))]
                                                    (vswap! se-cache assoc ak cv)
                                                    cv))]
                                          (+ acc c)))
                                      s rows-v))
                  s0 (double (:base-sum sc))
                  s1 (if (seq (:true-rows sc)) (eval-rows s0 (double (get along-map true)) (:true-rows sc)) s0)]
              (if (seq (:false-rows sc)) (eval-rows s1 (double (get along-map false)) (:false-rows sc)) s1))
            (let [at-set (when (and se-cache (not= :new id)) (get-in level [:frames id :at]))
                  by-id (:standing-each level)
                  each (or (when by-id (by-id id))
                           (when (and se-cache at-set)
                             (or (get @se-cache [::se at-set])
                                 (let [e (place/by-place (map #(place/together state %) (at-each level id)))]
                                   (vswap! se-cache assoc [::se at-set] e)
                                   e)))
                           (place/by-place (map #(place/together state %) (at-each level id))))
                  rkey (when se-cache (place/rules-key (:rules state)))
                  along-map (:along level)
                  rules-st (:rules state)
                  base-sum (volatile! 0.0)
                  true-rows (when se-cache (volatile! []))
                  false-rows (when se-cache (volatile! []))
                  total
                  (double
                    (reduce-kv
                      (fn [^double sum _ rows]
                        (let [tog (if se-cache
                                    (let [tk [::tog-st shift rows]]
                                      (or (get @se-cache tk)
                                          (let [t (place/together state (as-there rows shift))]
                                            (vswap! se-cache assoc tk t)
                                            t)))
                                    (place/together state (as-there rows shift)))]
                          (+ sum
                             (if se-cache
                               (double
                                 (reduce-kv
                                   (fn [^double s row outs]
                                     (let [ek (get each row)
                                           nil-k [::as-nil rkey row outs]
                                           other-c (double
                                                     (or (get @se-cache nil-k)
                                                         (let [c (double (place/as-stands state level row nil outs))]
                                                           (vswap! se-cache assoc nil-k c)
                                                           c)))]
                                       (+ s
                                          (if (or (empty? ek) (= ::place/first (second row)))
                                            (do (vreset! base-sum (+ (double @base-sum) other-c))
                                                other-c)
                                            (let [named? (and (not (vector? (first row)))
                                                              (topology/names? rules-st (second row) (first row)))
                                                  a-val (double (get along-map named?))
                                                  ak [::as-row rkey a-val at-set row outs]
                                                  _ (if named?
                                                      (vswap! true-rows conj [rkey at-set row outs ek other-c])
                                                      (vswap! false-rows conj [rkey at-set row outs ek other-c]))]
                                              (if-let [c (get @se-cache ak)]
                                                (double c)
                                                (let [c (double (place/as-stands state level row ek outs other-c))]
                                                  (vswap! se-cache assoc ak c)
                                                  c)))))))
                                   0.0 tog))
                               (place/of-all #(place/as-stands state level %1 (get each %1) %2 nil id) tog)))))
                      0.0 piece))]
              (when se-cache
                (vreset! stands-cache {:frames (:frames level) :id id :piece piece :shift shift
                                       :doubts (:doubts level) :by-chance (:by-chance level)
                                       :goes-by (:goes-by level) :by-sharp (:by-sharp level) :guarded (:guarded level)
                                       :base-sum @base-sum :true-rows @true-rows :false-rows @false-rows}))
              total)))
        (let [rules (some #(get-in % [:frames id :rules]) [level whole])
              ak [id shift (:but level)]
              cached (get @alike-cache ak)
              hit? (and cached
                        (identical? (:frames level) (:frames cached))
                        (identical? (:where level) (:where cached))
                        (identical? (:size level) (:size cached))
                        (identical? (:with level) (:with cached))
                        (identical? piece (:piece cached))
                        (same-or-eq? rules (:rules cached))
                        (or (not (:has-links? cached))
                            (and (= (:news level) (:news cached))
                                 (identical? (:frames whole) (:whole-frames cached))
                                 (identical? (:where whole) (:whole-where cached))))
                        (= (:doubts level) (:doubts cached))
                        (= (:by-chance level) (:by-chance cached))
                        (= (:goes-by level) (:goes-by cached))
                        (= (:by-sharp level) (:by-sharp cached))
                        (= (:guarded level) (:guarded cached)))]
          (if hit?
            (let [alike (double (:alike level))
                  told (double (reduce (fn [^double s [known-c else-c]]
                                         (+ s (if (some? known-c) (place/either alike (double known-c) (double else-c)) (double else-c))))
                                       0.0 (:parts cached)))
                  arr (if (= (:news level) (:news cached))
                        (double (:arr cached))
                        (let [new-m (:new cached)]
                          (if (empty? new-m)
                            0.0
                            (let [st-r (if rules (assoc state :rules rules) state)]
                              (arranged st-r level id (:af-before cached) new-m)))))]
              (- told arr))
            (let [table (get-in level [:frames id :table]) state (if rules (assoc state :rules rules) state) to (memoize (fn [_ [_ id]] (into-filed level id)))
                  alike (double (:alike level))
                  rkey (when met-cache (place/rules-key (:rules state)))
                  [told parts has-links?]
                  (reduce-kv (fn [[^double sum ps hl?] at rows]
                               (let [known (get table (topology/on rules at shift))
                                     rows (as-there rows shift)
                                     row-hl? (or (has-vec-out? rows) (has-vec-out? known))
                                     res-rows (if row-hl? (resolved level rows) rows)
                                     res-known (when known (if row-hl? (resolved level known) known))]
                                 (if (and met-cache (not row-hl?))
                                   (let [ek [rkey at res-rows]
                                         else-c (double
                                                  (or (get @else-cache ek)
                                                      (let [[_ led] (place/row-costs state level to nil)
                                                            c (+ (double (other (topology/naming (:rules state)) at (place/plain res-rows)))
                                                                 (place/of-all led (place/together state res-rows)))]
                                                        (vswap! else-cache assoc ek c)
                                                        c)))
                                         known-c (when res-known
                                                   (let [kk [::known rkey res-known res-rows]]
                                                     (or (get @met-cache kk)
                                                         (let [c (double ((place/as-it-is state level to nil (place/together state res-known)) res-rows))]
                                                           (vswap! met-cache assoc kk c)
                                                           c))))]
                                     [(+ sum (if known-c (place/either alike (double known-c) else-c) else-c))
                                      (conj! ps [known-c else-c])
                                      hl?])
                                   (let [known-t (some->> res-known (place/together state))
                                         [_ led] (place/row-costs state level to known-t)
                                         else-c (+ (double (other (topology/naming (:rules state)) at (place/plain res-rows)))
                                                   (place/of-all led (place/together state res-rows)))
                                         known-c (when known-t (double ((place/as-it-is state level to nil known-t) res-rows)))]
                                     [(+ sum (if known-c (place/either alike known-c else-c) else-c))
                                      (conj! ps [known-c else-c])
                                      (or hl? row-hl?)]))))
                             [0.0 (transient []) false] piece)
                  told (double told)
                  new (place/all-found (reduce-kv (fn [m at rows] (let [at (topology/on rules at shift)] (if (contains? table at) m (assoc m at rows)))) {} piece))
                  put-ac! (fn [arr af-b new-m]
                            (let [cm @alike-cache]
                              (vreset! alike-cache
                                       (assoc (if (>= (count cm) 64) {} cm)
                                              ak {:frames (:frames level) :where (:where level) :size (:size level) :with (:with level)
                                                  :whole-frames (:frames whole) :whole-where (:where whole)
                                                  :piece piece :rules rules :news (:news level) :has-links? has-links?
                                                  :doubts (:doubts level) :by-chance (:by-chance level) :goes-by (:goes-by level)
                                                  :by-sharp (:by-sharp level) :guarded (:guarded level)
                                                  :parts (persistent! parts) :arr arr :af-before af-b :new new-m}))))]
              (cond
                (empty? new)
                (do (put-ac! 0.0 nil {}) told)

                (and most (<= (double most) (- told (* (count new) (if (senses/several? state)
                                                                     (reduce + 0.0 (map #(Math/log (inc (double (senses/how-many state %)))) (senses/of-place state)))
                                                                     (Math/log (inc (double (senses/how-many state)))))))))
                told

                :else
                (let [af-before (if (and met-cache table)
                                  (let [e (get @met-cache [::af id])]
                                    (if (and e (identical? table (nth e 0)))
                                      (nth e 1)
                                      (let [af (place/all-found table)]
                                        (vswap! met-cache assoc [::af id] [table af])
                                        af)))
                                  (place/all-found table))
                      arr (arranged state level id af-before new)]
                  (put-ac! arr af-before new)
                  (- told arr))))))))))

(defn- indexed
  "The memory with which frames have a look, `:with` {key #{id}}."
  [level id was now]
  (update level :with (fn [with]
                        (let [was (into #{} (comp (mapcat val) (mapcat senses/keys-of)) was)
                              now (into #{} (comp (mapcat val) (mapcat senses/keys-of)) now)]
                          (as-> with w
                            (reduce (fn [w k] (let [ids (disj (get w k) id)] (if (empty? ids) (dissoc w k) (assoc w k ids)))) w (remove now was))
                            (reduce (fn [w k] (update w k (fnil conj #{}) id)) w (remove was now)))))))

(defn- indexed-add
  "Adds look keys of `added-looks` (from `changed` with `sign == 1`) to `:with` for frame `id`."
  [level id added-looks]
  (update level :with
          (fn [with]
            (reduce (fn [w look]
                      (reduce (fn [w2 k]
                                (let [ids (get w2 k)]
                                  (if (and ids (contains? ids id))
                                    w2
                                    (assoc w2 k (conj (or ids #{}) id)))))
                              w (senses/keys-of look)))
                    with added-looks))))

(defn- changed [level id piece sign]
  (let [{:keys [table looks size rules]} (get-in level [:frames id])
        now (with (or table {}) piece sign)]
    (if (= 1 (long sign))
      (let [[looks' added]
            (reduce-kv (fn [[m add] at _]
                         (if-let [t (get now at)]
                           (let [sh (place/shown t)
                                 prev (get m at)]
                             [(assoc m at sh)
                              (if prev
                                (reduce (fn [a l] (if (contains? prev l) a (conj a l))) add sh)
                                (into add sh))])
                           [(dissoc m at) add]))
                       [(or looks {}) []] piece)]
        (-> level
            (update-in [:frames id] merge {:table now :size size :looks looks' :rules rules})
            (cond-> (seq added) (indexed-add id added))))
      (let [looks' (reduce (fn [m at] (if-let [t (get now at)] (assoc m at (place/shown t)) (dissoc m at))) (or looks {}) (keys piece))]
        (-> level (update-in [:frames id] merge {:table now :size size :looks looks' :rules rules}) (indexed id looks looks'))))))

(defn- stands-at "The level with the places where a frame stands, `:at`, once it is or is no more at one, if that is what the `key` is of." [level id key change]
  (if-not (= :stands (role key)) level
          (update-in level [:frames id] (fn [{:keys [at] :as frame}] (let [at (change at key)] (if (empty? at) (dissoc frame :at) (assoc frame :at at)))))))

(defn- as-left
  "What a place of a frame showed when the agent left it last in the visit,
  before this piece, nil if it was not there."
  [{:keys [where frames]} [visit k] id at]
  (loop [k (dec (long k))]
    (when-not (neg? k)
      (let [[of shift piece] (get where [visit k])] (if-let [rows (when (= of id) (there (get-in frames [id :rules]) piece at shift))] (place/left rows) (recur (dec k)))))))

(defn- counted
  "The piece as it counts where it is laid."
  [level key id shift piece]
  (cond
    (= :stands (role key)) piece
    (and (= :new id) (not-any? #(contains? (val %) [nil ::place/left]) piece)) piece
    :else
    (reduce-kv (fn [m at rows] (assoc m at (place/after rows (when-not (= :new id) (as-left level key id (topology/on (get-in level [:frames id :rules]) at shift)))))) {} piece)))

(defn taken-out [{:keys [where] :as level} key]
  (if-let [[id shift _ piece] (get where key)]
    (let [level (if-let [se (:standing-each level)]
                  (assoc level :standing-each (fn [other-id] (when (not= other-id id) (se other-id))))
                  level)
          less (fn [size] (if (= 1 (long (size (role key)))) (dissoc size (role key)) (update size (role key) dec))) level (-> level (update :where dissoc key) (update :size less)) left (less (get-in level [:frames id :size]))]
      (if (empty? left)
        (-> level (indexed id (get-in level [:frames id :looks]) {}) (update :frames dissoc id))
        (-> level (changed id (moved (get-in level [:frames id :rules]) piece shift) -1) (assoc-in [:frames id :size] left) (stands-at id key disj))))
    level))

(defn put-in "The level with a piece in a frame. If that is new it begins with these rules, and goes its own way from then on." [level key id shift piece rules]
  (let [id' (if (= id :new) (:next level) id) level (update-in level [:frames id' :rules] #(or % (topology/for-frame rules id'))) now (counted level key id shift piece)]
    (-> level (assoc-in [:where key] [id' shift piece now]) (update-in [:size (role key)] (fnil inc 0)) (cond-> (= id :new) (update :next inc))
        (changed id' (moved (get-in level [:frames id' :rules]) now shift) 1) (update-in [:frames id' :size (role key)] (fnil inc 0)) (stands-at id' key (fnil conj #{})))))

(defn entries
  "From where a way led into pieces: {piece [piece place row place-in-it]}."
  [where]
  (into {} (for [[from [_ _ piece]] where [at rows] piece [row outs] rows out (keys outs) :when (vector? out) :let [[_ key to] out]] [key [from at row to]])))

(defn- way-in
  "The row of the place a way led from into a piece, and all rows of that place, as they are
  filed now: [row rows]."
  [level [from at row]]
  (let [[id shift] (get-in level [:where from])] [(row-there row shift) (resolved level (get-in level [:frames id :table (topology/on (get-in level [:frames id :rules]) at shift)]))]))

(defn- said
  "What it takes to say where a piece is that a way led into: that this is where
  the way leads."
  [{:keys [state entry]} level key]
  (when-let [[_ _ row to :as from] (get entry key)]
    (let [[row' rows] (way-in level from) came (fn [rows] (get (place/together state rows) (place/led-by row'))) known (came rows) cost (place/costs state)]
      (fn [id shift] (cost level known (came {row' {[:to id (topology/on (get-in level [:frames id :rules]) to shift)] 1}}) #(place/usually state (fn [_ [_ id]] (into-filed level id)) row %))))))

(defn- ruled "What it takes to say which rules a piece has that is in a new frame. What stands at a place has none." ^double [{:keys [state rules]} level key] (if (= :stands (role key)) 0.0 (which-rules state (rules-had level) (rules key))))

(defn filed
  "Files a piece in the frame that is least surprised by it, or in a new one.
  `asks` has the `:cost` for each piece, the `:rules` by which its own places are
  called, and the `:entry` of those that a way led into."
  [{:keys [cost rules lays-cache] :as asks} level key piece]
  (let [orig level
        lies (get-in level [:where key])
        level (taken-out level key)
        own (rules key)
        [_ id shift] (apply min-key first (fits level own (cost key) (role key) piece {:said (said asks level key) :laid (fn [id shift] (counted level key id shift piece)) :ruled (ruled asks level key) :lies lies :lays-cache lays-cache}))]
    (if (and lies (= id (nth lies 0)) (= shift (nth lies 1))
             (identical? piece (nth lies 2))
             (some? (get (:frames level) id))
             (= (counted level key id shift piece) (nth lies 3)))
      orig
      (put-in level key id shift piece own))))

(defn- together
  "How much less surprising all is with two frames as one, the second laid on
  the first. `alone` is how surprising the second is by itself. `came` tells how
  many pieces of a frame no way led into, and `often` how often one like them is new."
  ^double [cost level often came alone [i a] [j b] shift]
  (let [ways (fn [^long n] (reduce + 0.0 (map #(Math/log (double %)) (range 1 n)))) n (long (came i)) m (long (came j))
        ;; one that is new after those of the first, against one that is as another that came once
        after (map (fn [p new] (/ (double p) (+ n (double new)))) often news) rate (/ (double (reduce + (map * after news))) (double (reduce + after)))
        most (- (+ (double alone) (double (ways (+ n m)))) (+ (double (ways n)) (double (ways m)) (Math/log (count (:table a))) (Math/log rate)))]
    (- most (double (cost (assoc level :but j) i (:table b) shift most)))))

(defn- in-order "Filed pieces, those met on the way as they came." [filed]
  (let [{:keys [met stands]} (group-by (comp role key) filed)] (concat (sort-by key met) (sort-by (comp str key) stands))))

(defn- one-by-one-skel
  "Structural skeleton of `one-by-one` independent of odds (`:alike`, `:along`, `:news`, `:doubts`, `:by-chance`, `:guarded`).
  Reuses prefix `put-in` states via `:obo-prefix` when present."
  [{:keys [entry mine? obo-prefix]} {:keys [where frames goes-by] :as level}]
  (if-not obo-prefix
    (loop [[[key [id shift piece]] & more] (in-order (filter (comp mine? key) where))
           cur (assoc (none) :goes-by goes-by :whole level)
           out []]
      (if (nil? key) out
          (let [size (get-in cur [:frames id :size (role key)])
                rules (get-in frames [id :rules])
                [_ _ _ to :as from] (get entry key)
                n (cond (nil? from) (reduce + 0 (vals (cond-> (alikes cur (role key) piece) size (assoc id size))))
                        (< 1 (long (get (let [[row rows] (way-in cur from)] (if (map? (first row)) (reduce-kv (fn [m [l s] outs] (if (and (map? l) (= s (second row))) (merge-with + m outs) m)) {} rows) (place/came rows row))) [:to id (topology/on rules to shift)] 0))) 0
                        :else (get-in cur [:size (role key)] 0))]
            (recur more (put-in cur key id shift piece rules) (conj out [key cur id (counted cur key id shift piece) shift n size])))))
    (let [base-cur (assoc (none) :goes-by goes-by)]
      (loop [items (seq (in-order (filter (comp mine? key) where)))
             cur base-cur
             cid 0
             out (transient [])]
        (if (nil? items)
          (persistent! out)
          (let [[key [id shift piece]] (first items)
                rules (get-in frames [id :rules])
                [_ _ _ to :as from] (get entry key)
                pm @obo-prefix
                sk [cid key id shift]
                hit (get (:steps pm) sk)
                hit-ok? (and hit
                             (identical? piece (nth hit 3))
                             (same-or-eq? rules (nth hit 4)))]
            (if (and hit-ok? (nil? from))
              (recur (next items) (nth hit 0) (long (nth hit 1)) (conj! out (nth hit 2)))
              (let [size (get-in cur [:frames id :size (role key)])
                    n (cond (nil? from) (reduce + 0 (vals (cond-> (alikes cur (role key) piece) size (assoc id size))))
                            (< 1 (long (get (let [[row rows] (way-in (assoc cur :whole level) from)] (if (map? (first row)) (reduce-kv (fn [m [l s] outs] (if (and (map? l) (= s (second row))) (merge-with + m outs) m)) {} rows) (place/came rows row))) [:to id (topology/on rules to shift)] 0))) 0
                            :else (get-in cur [:size (role key)] 0))]
                (if hit-ok?
                  (let [e0 (nth hit 2)
                        step-entry [key cur id (nth e0 3) shift n size]]
                    (recur (next items) (nth hit 0) (long (nth hit 1)) (conj! out step-entry)))
                  (let [step-entry [key cur id (counted cur key id shift piece) shift n size]
                        next-cur (put-in cur key id shift piece rules)
                        nid (long (:next-id pm))
                        steps' (if (>= (count (:steps pm)) 4096) {} (:steps pm))]
                    (vreset! obo-prefix {:next-id (inc nid) :steps (assoc steps' sk [next-cur nid step-entry piece rules])})
                    (recur (next items) next-cur nid (conj! out step-entry))))))))))))

(defn- one-by-one
  "What each piece found when it was filed where it is, one after the other as
  they came: [key, level by then, the frame, the piece as it counts, how
  it lies there, pieces in frames it might have been, those in its own]. If a way
  was known to lead there, nothing was left to say."
  [{:keys [obo-cache mine-tag] :as asks} {:keys [where frames goes-by] :as level}]
  (let [skel (if (and obo-cache mine-tag)
               (let [ring (get @obo-cache mine-tag [])
                     n (count ring)
                     hit (loop [i (dec n)]
                           (when (>= i 0)
                             (let [e (nth ring i)]
                               (if (and (identical? where (nth e 0))
                                        (identical? frames (nth e 1))
                                        (= goes-by (nth e 2)))
                                 (nth e 3)
                                 (recur (dec i))))))]
                 (or hit
                     (let [s (one-by-one-skel asks level)
                           ring' (conj (if (>= n 16) (subvec ring 1) ring) [where frames goes-by s])]
                       (vswap! obo-cache assoc mine-tag ring')
                       s)))
               (one-by-one-skel asks level))
        alike (:alike level)
        along-m (:along level)
        doubts (:doubts level)
        by-chance (:by-chance level)
        guarded (:guarded level)
        news-m (:news level)
        by-sharp (:by-sharp level)
        sense-order (:sense-order level)]
    (mapv (fn [[key base-cur id cnt-piece shift n size]]
            [key
             (assoc base-cur
                    :alike alike :along along-m :doubts doubts :by-chance by-chance
                    :guarded guarded :news news-m :by-sharp by-sharp :sense-order sense-order
                    :whole level)
             id cnt-piece shift n size])
          skel)))

(defn- all-surprise
  "How surprising all pieces are where they are filed, one after the other."
  ^double [{:keys [cost entry] :as asks} level]
  (reduce (fn [sum [key by-then id piece shift n size]] (+ (double sum) (double ((cost key) by-then id piece shift)) (if (entry key) 0.0 (+ (naming level (role key) n size) (Math/log (max 1 (count (get-in by-then [:frames id :table])))))) (if size 0.0 (ruled asks by-then key)))) 0.0 (one-by-one asks level)))

(defn- telling
  "What some pieces tell of how much holds of what is alike, and of how often
  there was a new frame where it might have been a known one, on the way and at a
  place: the logarithm of how likely they are, for each of the `shares` and of the `news`."
  [{:keys [cost] :as asks} level]
  (let [found (one-by-one asks level) {stands true met false} (group-by (comp boolean #(= :stands %) role first) found)
        by-share (fn [found with shares] (mapv (fn [share] (- (double (reduce (fn [sum [key by-then id piece shift]] (+ (double sum) (double ((cost key) (with by-then share) id piece shift)))) 0.0 found)))) shares))
        goes (fn [named?] (by-share stands #(assoc-in %1 [:along named?] %2) (map first (along named?))))
        new-ones (fn [found] (mapv (fn [new] (reduce (fn [sum [_ _ _ _ _ n size]] (if (zero? (long n)) sum (+ (double sum) (Math/log (/ (if size 1.0 (double new)) (+ (double n) (double new))))))) 0.0 found)) news))]
    [(by-share met #(assoc %1 :alike %2) shares) (goes true) (goes false) (new-ones met) (new-ones stands)]))

(defn- learned
  "The level with the odds that all pieces tell."
  [level tells]
  (let [[alike on by met stands] (apply map #(apply mapv + %&) tells)]
    (assoc level :alike (reduce + (map * shares (fe/belief alike))) :along {true (on-average (along true) on) false (on-average (along false) by)} :news {:met (so-often met) :stands (so-often stands)})))

(defn- told-again
  "The level with some pieces as they count one after the other. Where a piece is
  filed says how it left its places, and so what later ones found there."
  [{:keys [mine?]} {:keys [frames where] :as level}]
  (let [mine (in-order (filter (comp mine? key) where))]
    (if (every? (fn [[key [id shift piece now]]]
                  (or (= :stands (role key))
                      (zero? (long (second key)))
                      (= now (counted level key id shift piece))))
                mine)
      level
      (reduce (fn [level [key [id shift piece]]] (put-in level key id shift piece (get-in frames [id :rules]))) (reduce taken-out level (map first mine)) mine))))

(defn- joined
  "Frames that are one after all are made one, as long as that helps. They have the
  same rules."
  [{:keys [cost entry mine? lays-cache] :as asks} level]
  (let [lays-cache (or lays-cache (volatile! {}))]
    (loop [level level]
      (let [mine (filter (comp mine? key) (:where level)) one-of (into {} (map (fn [[key [id shift]]] [id [key shift]])) mine) frames (select-keys (:frames level) (keys one-of)) size (fn [frame] (long (reduce + 0 (vals (:size frame)))))
            came (frequencies (map (comp first val) (remove (comp entry key) mine))) came #(get came % 0)
            gb (:goes-by level)
            lays-of (fn [ra la tb]
                      (let [k [(:shape ra) (:rules ra) la tb gb]]
                        (or (get @lays-cache k)
                            (let [v (lays ra la tb gb)]
                              (when (> (count @lays-cache) 4096) (vreset! lays-cache {}))
                              (vswap! lays-cache assoc k v)
                              v))))
            ways (for [[j b] frames :let [[key own] (one-of j) cost (cost key own (:rules b)) alone (delay (cost (assoc level :but j) :new (:table b) nil))]
                       [i a] frames :when (and (not= i j) (topology/same? (:rules a) (:rules b)) (<= (long (size b)) (long (size a))))
                       shift (lays-of (:rules a) (:looks a) (:table b))
                       :let [gain (together cost level (get-in level [:news (role key)]) came @alone [i a] [j b] shift)] :when (< 1.0e-9 (double gain))]
                   [gain i j shift])
            all (delay (- (all-surprise asks level) 1.0e-9))
            now (first (for [[_ i j shift] (sort-by (comp - first) ways)
                             :let [now (told-again asks (reduce (fn [level [key [_ own piece]]] (put-in (taken-out level key) key i (topology/then (get-in frames [i :rules]) own shift) piece nil)) level (filter #(= j (first (val %))) (:where level))))] :when (< (all-surprise asks now) (double @all))]
                         now))]
        (if now (recur now) level)))))

(defn- affected-component
  "Exact provenance-reachable connected component `[active-keys active-ids]` of `mine?` pieces
  from `dirty` (`{:keys #{...} :ids #{...} :looks #{...}}`), closed under frame membership,
  `:with` look overlap, and bidirectional `entry` link edges. Unrelated clean frames stay
  untouched and bitwise `identical?` through `settled`."
  [{:keys [where frames with]} entry mine? dirty]
  (let [all-mine (into #{} (filter mine?) (keys where))
        by-frame (reduce (fn [m k] (update m (first (get where k)) (fnil conj #{}) k)) {} all-mine)
        out-links (reduce-kv (fn [m to-k [from-k]]
                               (if (and (all-mine from-k) (all-mine to-k))
                                 (update m from-k (fnil conj #{}) to-k)
                                 m))
                             {} entry)
        seed-keys (into #{} (filter all-mine) (:keys dirty))
        seed-ids (-> (into #{} (filter #(contains? by-frame %)) (:ids dirty))
                     (into (map #(first (get where %))) seed-keys)
                     (into (for [lk (:looks dirty) id (get with lk) :when (contains? by-frame id)] id)))]
    (if (and (empty? seed-keys) (empty? seed-ids))
      [#{} #{}]
      (loop [ak seed-keys ai seed-ids seen-looks #{}]
        (let [ak1 (reduce (fn [s id] (into s (get by-frame id))) ak ai)
              ak2 (reduce (fn [s k]
                            (let [s (if-let [[from-k] (get entry k)]
                                      (if (all-mine from-k) (conj s from-k) s)
                                      s)]
                              (into s (get out-links k))))
                          ak1 ak1)
              ai1 (reduce (fn [s k] (conj s (first (get where k)))) ai ak2)
              new-looks (into #{}
                              (remove seen-looks)
                              (concat
                                (for [id ai1
                                      looks-at (vals (get-in frames [id :looks]))
                                      l looks-at
                                      lk (senses/keys-of l)]
                                  lk)
                                (for [k ak2
                                      :let [[_ _ piece] (get where k)]
                                      rows (vals piece)
                                      l (place/shown rows)
                                      lk (senses/keys-of l)]
                                  lk)))
              ai2 (reduce (fn [s lk]
                            (reduce (fn [s2 id] (if (contains? by-frame id) (conj s2 id) s2))
                                    s (get with lk)))
                          ai1 new-looks)]
          (if (and (= (count ak2) (count ak)) (= (count ai2) (count ai)))
            [ak2 ai2]
            (recur ak2 ai2 (into seen-looks new-looks))))))))

(defn settled
  "Asks for each of some pieces, those that are `:mine?`, where it belongs, as if
  it had not been filed, for their frames whether they are one, and how much what
  is alike is alike, which all others tell too. All is filed from nothing as well,
  and from each in a frame of its own: what was mixed up does not come apart one
  by one. What `stays?` is not asked where it belongs. It counts as all others do. If all of
  that is dearer, all stays where it was. How much holds is told by where all is then, every time.
  When `:dirty` is provided, restricts re-filing and merging strictly to the provenance-reachable
  connected component so unrelated frames stay bitwise `identical?`."
  [{:keys [mine? stays? rules entry dirty] :or {stays? #{}} :as asks} level]
  (let [obo-cache (volatile! {})
        lays-cache (volatile! {})
        obo-prefix (volatile! {:next-id 1 :steps {}})
        asks (-> asks (update :cost memoize) (assoc :obo-cache obo-cache :lays-cache lays-cache :obo-prefix obo-prefix :mine-tag :all))
        all-mine-cnt (if dirty (count (filter mine? (keys (:where level)))) 0)
        [active-keys _active-ids] (when dirty (affected-component level entry mine? dirty))]
    (cond
      (and dirty (empty? active-keys))
      (if (and (empty? (:ids dirty)) (empty? (:looks dirty)) (not (:relearn? dirty)))
        level
        (let [others (telling (assoc asks :mine? (complement mine?) :mine-tag :other) level)]
          (learned level [others (telling asks level)])))

      (and dirty (< (count active-keys) all-mine-cnt))
      (let [active-mine? (fn [k] (and (mine? k) (contains? active-keys k)))
            clean-mine? (fn [k] (and (mine? k) (not (contains? active-keys k))))
            active-asks (assoc asks :mine? active-mine? :mine-tag :active)
            others (telling (assoc asks :mine? (complement mine?) :mine-tag :other) level)
            clean-tells (telling (assoc asks :mine? clean-mine? :mine-tag :clean) level)
            learn-odds (fn [lvl] (learned lvl [others clean-tells (telling active-asks lvl)]))
            pieces (map (fn [[key [_ _ piece]]] [key piece])
                        (in-order (filter (fn [[key]] (and (active-mine? key) (not (stays? key)))) (:where level))))
            as-it-is (learn-odds level)]
        (if (empty? pieces)
          as-it-is
          (let [pass (fn [lvl] (joined active-asks (told-again active-asks (reduce (fn [lvl [key piece]] (filed active-asks lvl key piece)) lvl pieces))))
                same (fn [lvl] (into #{} (map set) (vals (group-by #(first (get-in lvl [:where %])) (map first pieces)))))
                from (fn [lvl] (loop [lvl lvl n 0] (let [now (learn-odds (pass lvl))] (if (or (= n 5) (= (same now) (same lvl))) now (recur now (inc n))))))
                empty-lvl (reduce taken-out level (map first pieces))
                apart (joined active-asks (learn-odds (reduce (fn [lvl [key piece]] (put-in lvl key :new nil piece (rules key))) empty-lvl pieces)))
                starts (let [s1 as-it-is
                             s2 (learn-odds empty-lvl)
                             s3 (learn-odds apart)
                             k-of (fn [l] [(:where l) (:alike l) (:along l) (:news l)])]
                         (reduce (fn [[seen acc] l]
                                   (let [k (k-of l)]
                                     (if (contains? seen k) [seen acc] [(conj seen k) (conj acc l)])))
                                 [#{} []] [s1 s2 s3]))
                cands (mapv from (second starts))
                base-active (double (all-surprise active-asks as-it-is))
                better-cands (filterv (fn [cand]
                                        (and (not= (:where cand) (:where as-it-is))
                                             (< (double (all-surprise active-asks cand)) (- base-active 1.0e-9))))
                                      cands)]
            (if (empty? better-cands)
              as-it-is
              (second (reduce (fn [[best _ :as a] cand]
                                (let [cost (double (all-surprise asks cand))]
                                  (if (< cost (- (double best) 1.0e-9)) [cost cand] a)))
                              [(all-surprise asks as-it-is) as-it-is]
                              better-cands))))))

      :else
      (let [others (telling (assoc asks :mine? (complement mine?) :mine-tag :other) level)
            learn-odds (fn [lvl] (learned lvl [others (telling asks lvl)]))
            pieces (map (fn [[key [_ _ piece]]] [key piece]) (in-order (filter (fn [[key]] (and (mine? key) (not (stays? key)))) (:where level))))
            pass (fn [lvl] (joined asks (told-again asks (reduce (fn [lvl [key piece]] (filed asks lvl key piece)) lvl pieces))))
            same (fn [lvl] (into #{} (map set) (vals (group-by #(first (get-in lvl [:where %])) (map first pieces)))))
            from (fn [lvl] (loop [lvl lvl n 0] (let [now (learn-odds (pass lvl))] (if (or (= n 5) (= (same now) (same lvl))) now (recur now (inc n))))))
            as-it-is (learn-odds level)
            empty-lvl (reduce taken-out level (map first pieces))
            apart (joined asks (learn-odds (reduce (fn [lvl [key piece]] (put-in lvl key :new nil piece (rules key))) empty-lvl pieces)))
            starts (let [s1 as-it-is
                         s2 (learn-odds empty-lvl)
                         s3 (learn-odds apart)
                         k-of (fn [l] [(:where l) (:alike l) (:along l) (:news l)])]
                     (second (reduce (fn [[seen acc] l]
                                       (let [k (k-of l)]
                                         (if (contains? seen k) [seen acc] [(conj seen k) (conj acc l)])))
                                     [#{} []] [s1 s2 s3])))]
        (second (reduce (fn [[best _ :as a] lvl]
                          (if (= (:where lvl) (:where as-it-is))
                            a
                            (let [cost (double (all-surprise asks lvl))]
                              (if (< cost (- (double best) 1.0e-9)) [cost lvl] a))))
                        [(all-surprise asks as-it-is) as-it-is]
                        (map from starts)))))))
