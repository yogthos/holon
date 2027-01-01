(ns holon.columns.frame-filing
  "What was gone through becomes what is known: how a visit is filed, what is read again by what
  followed, and which rules, ties and senses of the agent's own explain all that was sensed at the least cost.
  `observe-transition` is all that learns."
  (:require [holon.columns.frame-inference :refer [as-of-now as-shown asking asking-cells at-moment both dearer elsewhere elsewhere-costs evidence far few first-moments found-at-costs found-at-prepared from-the-dark goes-on
                      had-by in-the-dark? known-at led-to lies likeliest met name-of numbers once-gone-on onward onward-costs paid piece-at place-of prepare-found-at prepare-step
                      reaching shows-now told was-at weighed what-counts]]
            [holon.columns.frame-memory :refer [at-each counts-as entries filed in-frame links-only none nothing odds put-in remembering resolved role row-there
                      rules-had rules-of settled spot standing-cost taken-out within]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.readings :as readings]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.senses :as senses]
            [holon.free-energy :as fe]))

;; ----------------------------------------------------------------------- steps

(defn- retold-with-dirty
  "Files again what stands at places that tell something else now, returning `[state dirty]`,
  where `dirty` tracks changed/added keys and any removed keys' old frame ids and look keys."
  [{:keys [memory priced] :as state} places]
  (if (empty? places)
    [state {:keys #{} :ids #{} :looks #{}}]
    (let [st (assoc (if priced state (assoc state :priced (volatile! {}))) :se-cache (volatile! {}))
          asks {:cost (fn [[id]] (in-frame (within st id) nil)) :rules (constantly links-only) :entry {}}
          [mem dirty]
          (reduce (fn [[memory {:keys [keys ids looks] :as dirty}] [key rows]]
                    (let [rows (place/plain rows)
                          was-entry (get-in memory [:where key])]
                      (cond (= rows (get (peek was-entry) spot)) [memory dirty]
                            (empty? rows)
                            (let [[old-id _ old-piece] was-entry
                                  old-looks (when old-piece
                                              (into #{} (comp (mapcat place/shown) (mapcat senses/keys-of)) (vals old-piece)))]
                              [(taken-out memory key)
                               {:keys keys
                                :ids (cond-> ids old-id (conj old-id))
                                :looks (into looks old-looks)}])
                            :else [(filed asks memory key {spot rows})
                                   (update dirty :keys conj key)])))
                  [memory {:keys #{} :ids #{} :looks #{}}] places)]
      [(assoc state :memory mem) dirty])))

(defn- retold
  "Files again what stands at places that tell something else now."
  [state places]
  (first (retold-with-dirty state places)))

(defn- noted
  "Files again what the places on the way tell by the best guess, and takes from it
  what usually comes of signals."
  [{:keys [guesses best] :as state}]
  (let [now (first guesses) before (:rows best) after (:rows now)
        places (filter #(not= (get before %) (get after %)) (distinct (concat (keys before) (keys after))))
        state (assoc state :usual (:usual now))]
    (assoc (retold state (map (fn [place] [place (place/plus (or (known-at state place) {}) (get after place {}) 1)]) places)) :best now)))

(defn- kept
  "The memory with the pieces of a guess filed."
  [{:keys [memory visit] :as state} {:keys [pieces]}]
  (first (reduce (fn [[memory ids :as so-far] [k [frame piece shift]]]
                   (if (empty? piece) so-far ; the agent was there, but nobody saw anything
                   (let [id (get ids frame (if (vector? frame) :new frame)) piece (update-vals piece (fn [rows] (counts-as rows (fn [[_ k at]] [:to [visit k] at]))))]
                     [(put-in memory [visit k] id shift piece (rules-of state frame)) (assoc ids frame (if (= id :new) (:next memory) id))])))
                 [memory {}] (map-indexed vector pieces))))

(defn- by-itself
  "The guess with what came of a signal, where it is, of something that a row of its own tells of:
  that has `of` while the place shows its look. It may depend on `all` that the agent had, and is told
  by what was `seen` of that, unless nobody `saw?` when the signal was given what this is a row of."
  [state {:keys [frame at] :as guess} of signal all seen out saw?]
  (let [place [frame at] own-row (fn [had] (place/row (into [(shows-now guess place)] of) signal had)) there #(row-there (own-row %) (lies guess)) nats (fn [had] (double ((dearer state guess place (there had)) out nil))) by-all (nats all)]
    (if-not saw? (paid guess by-all) (cond-> (told state guess (there seen) out [(own-row seen) out] by-all) (not= all seen) (update :prior + (- by-all (double (nats seen))))))))

(defn- on-the-agent
  "The guess with what the signal did to what the agent `had`, by where it was: what it
  `gets` is what it shows since. What a sense shows that told nothing yet in this visit is as when one begins."
  [{:keys [had gets] [look so-much] :seen :as state} {:keys [usual] :as guess} signal all seen]
  (let [new (reduce dissoc gets (keys had))
        sev? (senses/several-own? state)
        [guess _] (reduce (fn [[guess now-own] sense]
                            (let [was (get had sense)]
                              (if-let [now (get gets sense)]
                                [(by-itself state guess [sense was] signal
                                            (merge (dissoc all sense) now-own)
                                            (merge (dissoc seen sense) now-own)
                                            now (and look (contains? so-much sense)))
                                 (if sev? (assoc now-own [::place/now sense] now) now-own)]
                                [guess now-own])))
                          [guess {}] (senses/in-order (keys had)))]
    (if (empty? new) guess (let [[nats usual] (place/found-with (assoc state :usual usual) new)] (assoc (paid guess nats) :usual usual)))))

(defn- on-with
  "The same if some of what the agent had tells nothing now, or did not when the signal came: [guess ways], as it `goes-on`.
  The rows only have what was `seen`. All that came takes as much as it does by all that is supposed."
  [{:keys [had gets brought] [look so-much] :seen :as state} {:keys [cost] :as guess} signal seen]
  (let [ways (goes-on state guess signal) nats (- (Math/log (double (reduce + 0.0 (map #(nth % 2) ways)))))
        sev? (senses/several-own? state)
        filed (if-not look guess
                      (as-> guess guess
                        (first (reduce (fn [[guess now-own] sense]
                                         (let [was (get had sense)]
                                           (if-let [now (get gets sense)]
                                             [(by-itself state guess [sense was] signal
                                                         (merge (dissoc seen sense) now-own)
                                                         (merge (dissoc seen sense) now-own)
                                                         now true)
                                              (if sev? (assoc now-own [::place/now sense] now) now-own)]
                                             [guess now-own])))
                                       [guess {}] (senses/in-order (keys (select-keys had (keys so-much))))))
                        (reduce-kv (fn [guess what value] (by-itself state guess [what] signal seen seen value true)) guess brought)))
        filed (paid filed (- nats (- (double (:cost filed)) (double cost)))) new (reduce dissoc gets (keys had))]
    [(if (empty? new) filed (let [[nats usual] (place/found-with (assoc state :usual (:usual filed)) new)] (assoc (paid filed nats) :usual usual))) ways]))

(defn- bringing "The guess with what the signal `brought`, by where it was given, {what number}." [{:keys [brought] [look] :seen :as state} guess signal all seen]
  (reduce-kv (fn [guess what value] (by-itself state guess [what] signal all seen value (some? look))) guess brought))

(defn told-last "What the agent shows by what each of its senses told last, {sense look}." [{:keys [its-own]} trail]
  (let [had (peek (peek trail))] (if (= (count had) (count its-own)) had (not-empty (reduce #(merge %1 (peek %2)) {} trail)))))

(defn- as-it-came
  "The state with what is told of a step, the last of a `trail` going on as `entry`: what was `:seen` when the signal came,
  [look had], what the agent `:had`, as far as anything told of that, what it `:gets`, and what the signal `:brought`."
  [state trail [_ _ brought gets]]
  (let [[_ look _ had] (peek trail)] (assoc state :seen [look had] :had (told-last state trail) :gets gets :brought brought)))

(defn- prepare-asked
  "Prepares guesses and per-guess `dearer` transitions and look-independent step invariants for
  `followed`, reusable across `look`, `nil` (in the dark), and partial `misled` looks."
  [{:keys [had gets] [was] :seen :as state} guesses signal saw-look?]
  (let [state (assoc state :given signal)
        simple? (and (empty? had) (empty? gets) (empty? (:brought state)) (empty? (:ties state)))
        seen-val (if (:seen state) (peek (:seen state)) had)]
    (if (and simple? was)
      (let [st-base (assoc state :saw? (boolean saw-look?) :had seen-val)
            out (transient [])]
        (reduce
          (fn [_ guess]
            (if (and (not (in-the-dark? guess)) (nil? (:mine guess)))
              (let [{:keys [frame at]} guess
                    here [frame at]
                    shows-here (shows-now guess here)
                    lie (lies guess)
                    seen-own (place/row shows-here signal seen-val)
                    seen-row (row-there seen-own lie)
                    nats (dearer st-base guess here seen-row)
                    prep (prepare-step st-base guess nats signal seen-own seen-row)]
                (conj! out [st-base guess nats prep]))
              (let [saw? (not (in-the-dark? guess))
                    st0 (cond-> (assoc state :saw? (and saw? saw-look?)) (not saw?) (assoc-in [:seen 0] nil))]
                (doseq [guess (if saw? [guess] (from-the-dark st0 guess))
                        :let [[on ways] (when (:mine guess) (on-with st0 guess signal seen-val))
                              {:keys [frame at] :as guess} (if ways on guess)
                              here [frame at]
                              shows-here (shows-now guess here)
                              lie (lies guess)
                              seen-own (place/row shows-here signal seen-val)
                              seen-row (row-there seen-own lie)
                              by (fn [h] (if (identical? h seen-val)
                                           (dearer st0 guess here seen-row)
                                           (dearer st0 guess here (row-there (place/row shows-here signal h) lie))))
                              by-seen (when (or ways (not= had seen-val)) (dearer st0 guess here seen-row))
                              [nats may-have] (if ways (once-gone-on ways by nil) [(by had)])
                              st (cond-> (assoc st0 :had seen-val) by-seen (assoc :by-seen by-seen) ways (assoc :may-have may-have))
                              prep (prepare-step st guess nats signal seen-own seen-row)]]
                  (conj! out [st guess nats prep]))))
            nil)
          nil guesses)
        (persistent! out))
      (vec (for [guess guesses :let [saw? (and was (not (in-the-dark? guess))) state (cond-> (assoc state :saw? (and saw? saw-look?)) (not saw?) (assoc-in [:seen 0] nil))]
                 guess (if saw? [guess] (from-the-dark state guess)) guess (as-of-now state guess signal)
                 :let [[all seen] (had-by state guess signal) missing? (some #(not (contains? gets %)) (keys had)) [on ways] (when (or missing? (:mine guess)) (on-with state guess signal seen))
                       {:keys [frame at] :as guess} (reaching state (if ways on (bringing state (on-the-agent state guess signal all seen) signal all seen)) signal)
                       here [frame at]
                       shows-here (shows-now guess here)
                       lie (lies guess)
                       seen-own (place/row shows-here signal seen)
                       seen-row (row-there seen-own lie)
                       by (fn [h] (if (identical? h seen)
                                    (dearer state guess here seen-row)
                                    (dearer state guess here (row-there (place/row shows-here signal h) lie))))
                       by-seen (when (or ways (not= all seen)) (dearer state guess here seen-row))
                       [nats may-have] (if ways (once-gone-on ways by missing?) [(by all)])
                       st (cond-> (assoc state :had seen) by-seen (assoc :by-seen by-seen) ways (assoc :may-have may-have))
                       prep (prepare-step st guess nats signal seen-own seen-row)]]
             [st guess nats prep])))))

(defn- any-place [_ _] true)

(defn- cache-slot-get [v may?]
  (let [pair @v
        mk (if (identical? may? any-place) :any (or (:may-key (meta may?)) may?))]
    (if (= :any mk)
      (nth pair 0)
      (get (nth pair 1) mk {}))))

(defn- cache-slot-put! [v may? m']
  (let [pair @v
        mk (if (identical? may? any-place) :any (or (:may-key (meta may?)) may?))]
    (if (= :any mk)
      (vreset! v [m' (nth pair 1)])
      (let [by-m (nth pair 1)
            by-m' (assoc (if (and (>= (count by-m) 6) (not (contains? by-m mk))) {} by-m) mk m')]
        (vreset! v [(nth pair 0) by-m'])))))

(defn- cache-get-or!
  ([v may? k f] (cache-get-or! v may? k 1024 f))
  ([v may? k ^long cap f]
   (let [m (cache-slot-get v may?)]
     (if-let [e (find m k)]
       (val e)
       (let [r (f)]
         (cache-slot-put! v may? (assoc (if (>= (count m) cap) {} m) k r))
         r)))))

(defn- cache-el-get-or!
  ([v may? look ^double most-lim cost-of f] (cache-el-get-or! v may? look most-lim cost-of 1024 f))
  ([v may? look ^double most-lim cost-of ^long cap f]
   (let [m (cache-slot-get v may?)
         e (get m look)]
     (if (and e (<= most-lim (double (nth e 0))))
       (filterv #(<= (double (cost-of %)) most-lim) (nth e 1))
       (let [r (f)]
         (cache-slot-put! v may? (assoc (if (>= (count m) cap) {} m) look [most-lim r]))
         r)))))

(defn- follow-prepared
  ([state asked signal look may?]
   (follow-prepared state asked signal look may? nil))
  ([{:keys [most]} asked signal look may? cost-cap]
   (let [map-look? (map? look)
         cache-full? (and look (or (not map-look?) (not (identical? may? any-place))))
         cap (if map-look? 32 48)
         on (into [] (mapcat (fn [[state guess nats prep]]
                               (if-let [oc (when (and cache-full? prep) (:on-cache prep))]
                                 (cache-get-or! oc may? look cap #(onward state guess nats signal look may? prep))
                                 (onward state guess nats signal look may? prep))))
                  asked)
         costs (sort (map :cost on))
         most (+ 1.0e-9 (min (+ (double far) (double (or (first costs) ##Inf)))
                             (double (nth costs most ##Inf))
                             (double (or cost-cap ##Inf))))
         all (into on (mapcat (fn [[state guess nats prep]]
                                (if-let [ec (when (and cache-full? prep) (:el-cache prep))]
                                  (cache-el-get-or! ec may? look most :cost cap #(elsewhere state guess nats signal look may? most prep))
                                  (elsewhere state guess nats signal look may? most prep))))
                   asked)]
     (if look all (let [left-out (- (evidence (map second asked)) (evidence all))] (mapv #(update (paid % left-out) :way conj nil) all))))))

(defn- cost-evidence
  "Exact `evidence` from a non-empty collection of double costs."
  ^double [costs]
  (let [best (double (reduce min costs))]
    (- best (Math/log (double (reduce (fn [^double s c] (+ s (Math/exp (- best (double c))))) 0.0 costs))))))

(defn- follow-ev-costs
  "Exact flat vector of `(+ (:cost g) (aget parent-adds i))` doubles for `(follow-prepared state asked signal look may? cost-cap)`
  with non-nil `look`, without materializing child guesses. Returns nil when empty."
  [{:keys [most]} asked signal look may? cost-cap ^doubles parent-adds]
  (let [n (count asked)
        [raw-on ev-costs]
        (loop [i 0 raw-on (transient []) ev-costs (transient [])]
          (if (= i n)
            [raw-on ev-costs]
            (let [[st guess nats prep] (nth asked i)
                  add (aget parent-adds i)
                  cs (if-let [oc (when prep (:on-costs-cache prep))]
                       (cache-get-or! oc may? look
                                      #(if-let [om (when-let [ov (:on-cache prep)] (cache-slot-get ov may?))]
                                         (if-let [e (find om look)]
                                           (mapv :cost (val e))
                                           (onward-costs st guess nats signal look may? prep))
                                         (onward-costs st guess nats signal look may? prep)))
                       (onward-costs st guess nats signal look may? prep))
                  [raw-on ev-costs] (reduce (fn [[r e] c]
                                              (let [cd (double c)]
                                                [(conj! r cd) (conj! e (+ cd add))]))
                                            [raw-on ev-costs] cs)]
              (recur (inc i) raw-on ev-costs))))
        costs (sort (persistent! raw-on))
        most-lim (+ 1.0e-9 (min (+ (double far) (double (or (first costs) ##Inf)))
                                (double (nth costs most ##Inf))
                                (double (or cost-cap ##Inf))))
        ev-costs
        (loop [i 0 ev-costs ev-costs]
          (if (= i n)
            ev-costs
            (let [[st guess nats prep] (nth asked i)
                  add (aget parent-adds i)
                  cs (if-let [ec (when prep (:el-costs-cache prep))]
                       (cache-el-get-or! ec may? look most-lim identity
                                         #(if-let [em (when-let [ev (:el-cache prep)] (cache-slot-get ev may?))]
                                            (let [e (get em look)]
                                              (if (and e (<= most-lim (double (nth e 0))))
                                                (into [] (comp (map :cost) (filter #(<= (double %) most-lim))) (nth e 1))
                                                (elsewhere-costs st guess nats signal look may? most-lim prep)))
                                            (elsewhere-costs st guess nats signal look may? most-lim prep)))
                       (elsewhere-costs st guess nats signal look may? most-lim prep))
                  ev-costs (reduce (fn [e c] (conj! e (+ (double c) add))) ev-costs cs)]
              (recur (inc i) ev-costs))))
        all-ev (persistent! ev-costs)]
    (when (seq all-ev) all-ev)))

(defn- follow-evidence
  "Exact `(evidence (but-for state (follow-prepared state asked signal look may? cost-cap) told wrong))`
  for non-nil `look` without materializing child guesses, using per-parent `add-nats` from `parent-adds`."
  [state asked signal look may? cost-cap ^doubles parent-adds]
  (when-let [all-ev (follow-ev-costs state asked signal look may? cost-cap parent-adds)]
    (cost-evidence all-ev)))

(defn- follow-prepared-but-for
  "Exact `(but-for state (follow-prepared state asked signal look may? cost-cap) told wrong)`
  for non-nil `look`, applying precomputed per-parent `parent-adds` and `parent-deltas` without
  recomputing `wrong-usual` or `believed-of`."
  [{:keys [most]} asked signal look may? cost-cap ^doubles parent-adds parent-deltas]
  (let [n (count asked)
        [on-raw on-bf]
        (loop [i 0 on-raw (transient []) on-bf (transient [])]
          (if (= i n)
            [on-raw on-bf]
            (let [[st guess nats prep] (nth asked i)
                  add (aget parent-adds i)
                  delta (nth parent-deltas i)
                  gs (if-let [oc (when prep (:on-cache prep))]
                       (cache-get-or! oc may? look 512 #(onward st guess nats signal look may? prep))
                       (onward st guess nats signal look may? prep))
                  [on-raw on-bf] (reduce (fn [[r b] g]
                                           [(conj! r (double (:cost g)))
                                            (conj! b (assoc (paid g add) :usual (merge (:usual g) delta)))])
                                         [on-raw on-bf] gs)]
              (recur (inc i) on-raw on-bf))))
        costs (sort (persistent! on-raw))
        most-lim (+ 1.0e-9 (min (+ (double far) (double (or (first costs) ##Inf)))
                                (double (nth costs most ##Inf))
                                (double (or cost-cap ##Inf))))
        all-bf
        (loop [i 0 on-bf on-bf]
          (if (= i n)
            on-bf
            (let [[st guess nats prep] (nth asked i)
                  add (aget parent-adds i)
                  delta (nth parent-deltas i)
                  gs (if-let [ec (when prep (:el-cache prep))]
                       (cache-el-get-or! ec may? look most-lim :cost 512 #(elsewhere st guess nats signal look may? most-lim prep))
                       (elsewhere st guess nats signal look may? most-lim prep))
                  on-bf (reduce (fn [b g] (conj! b (assoc (paid g add) :usual (merge (:usual g) delta))))
                                on-bf gs)]
              (recur (inc i) on-bf))))]
    (persistent! all-bf)))

(defn- followed
  "What the guesses may become if the signal was followed by the look, if that is so, with the
  agent where it `may?` be. What is far less likely than the best is left out. Without a look
  the agent is in the dark. It may have been led anywhere then, and as nobody saw that it is no surprise.
  What came of the signal besides is, and tells where that was given."
  [state guesses signal look may?]
  (follow-prepared state (prepare-asked state guesses signal (boolean look)) signal look may?))

(def ^:private hardly "How far behind it may be that a sense told what is not so, in nats, to be followed: less than one in 100." 5.0)

(defn- but-for
  "The guesses if of what was `told` of the place all is so but for what these senses tell, which were `wrong`."
  [state guesses told wrong]
  (if (not (next guesses))
    (mapv (fn [guess] (let [[nats usual] (senses/believed-of state (:usual guess) told wrong)] (assoc (paid guess nats) :usual usual))) guesses)
    (let [cache (volatile! {})
          last-u (volatile! nil)
          last-res (volatile! nil)]
      (mapv (fn [guess]
              (let [u (:usual guess)
                    [nats delta]
                    (if (identical? u @last-u)
                      @last-res
                      (let [wu (senses/wrong-usual u)
                            res (or (get @cache wu)
                                    (let [r (senses/believed-of-delta state wu told wrong)]
                                      (vswap! cache assoc wu r)
                                      r))]
                        (vreset! last-u u)
                        (vreset! last-res res)
                        res))]
                (assoc (paid guess nats) :usual (merge u delta))))
            guesses))))

(defn- together-as "The guesses as likely together as so many `nats`." [guesses nats]
  (let [more (- (double nats) (evidence guesses))] (if (zero? more) guesses (mapv #(paid % more) guesses))))

(defn- misled
  "What it takes that these senses were `wrong` in what was `told`, `rough` so many nats by that alone, and the guesses then, if
  that is near enough to be followed: [nats guesses], nil if it cannot be. If nothing else was told it is the guesses before that tell, `unseen`."
  [state told unseen on on-fast near? all [rough wrong] prev-ev wu wu-ev prep-for]
  (let [part (not-empty (reduce dissoc told wrong))
        nats-cache (volatile! {})
        nats-for (fn ^double [w]
                   (if-let [c (get @nats-cache w)]
                     (double c)
                     (let [c (senses/believed-of-nats-prepped (prep-for w) wrong)]
                       (vswap! nats-cache assoc w c)
                       c)))
        bf-cache (volatile! {})
        bf-for (fn [w]
                 (or (get @bf-cache w)
                     (let [r (senses/believed-of-delta state w told wrong)]
                       (vswap! bf-cache assoc w r)
                       r)))
        lb (when unseen
             (cond
               prev-ev (+ (double prev-ev) (double rough))
               wu-ev (cost-evidence (mapv (fn [[w ev]] (+ (double ev) (nats-for w))) wu-ev))
               :else (evidence (but-for state unseen told wrong))))]
    (cond
      (and lb (nil? part) (not (near? lb))) [lb nil]
      (and lb part (<= (+ (double all) 9.0) (double lb))) nil
      :else
      (let [nats (when (nil? part) lb)
            min-add (cond
                      prev-ev (double rough)
                      wu-ev (double (reduce (fn [^double mn [w]] (min mn (nats-for w))) ##Inf wu-ev))
                      :else nil)
            cap (when (and min-add part) (+ (double all) 18.0 (- (double min-add))))]
        (if (and on-fast part)
          (on-fast part cap near? nats-for bf-for)
          (let [raw (on part cap)]
            (cond
              (empty? raw) (when nats [nats nil])
              prev-ev
              (let [add-nats (nats-for wu)
                    ev (or nats (+ (evidence raw) add-nats))]
                (if (and (nil? nats) (not (near? ev)))
                  [ev nil]
                  (let [[_ delta] (bf-for wu)
                        guesses (mapv #(assoc (paid % add-nats) :usual (merge (:usual %) delta)) raw)]
                    (if nats [nats (together-as guesses nats)] [ev guesses]))))
              :else
              (let [guesses (but-for state raw told wrong)]
                (if nats
                  [nats (together-as guesses nats)]
                  (let [nats (evidence guesses)] [nats (when (near? nats) guesses)]))))))))))

(defn- soft-alts
  "Candidate `{sense look}` maps from `shown` and `soft` (`{sense {look p}}`), pruned to `limit` nats:
  `[[emit-nats alt-shown] ..]`, cheapest first."
  [shown soft limit]
  (let [limit (double limit)]
    (sort-by first
             (reduce (fn [ways sense]
                       (if-let [cands (get soft sense)]
                         (let [top (take 4 (sort-by (comp - val) cands))]
                           (into [] (for [[nats m] ways [v p] top
                                          :let [c (+ (double nats) (- (Math/log (max 1.0e-300 (double p)))))]
                                          :when (<= c limit)]
                                      [c (assoc m sense v)])))
                         ways))
                     [[0.0 shown]]
                     (senses/in-order (keys shown))))))

(defn- mark-as
  "Records soft look choices on `guess` at `moment` only where `alt` differs from `orig`."
  [guess moment orig alt]
  (let [diffs (reduce-kv (fn [m s v] (if (= v (get orig s)) m (assoc m [moment s] v))) {} alt)]
    (if (empty? diffs) guess (update guess :as merge diffs))))

(defn- so-or-not-one
  "Single candidate look with bad-look branches (`may-be-wrong`)."
  [state look usual unseen on on-fast]
  (let [told (when look (senses/shown state look)) so (cond-> (on look nil) (seq told) (as-> guesses (but-for state guesses told #{})))]
    (if (or (empty? told) (empty? so)) so
        (let [unseen (if (delay? unseen) @unseen unseen)
              all (evidence so) near? (fn [nats] (< (- (double nats) all) (double hardly)))
              wu (when (seq unseen) (senses/wrong-usual usual))
              wu-groups (when (seq unseen)
                          (let [by-wu (reduce (fn [m g]
                                                (let [u (:usual g)
                                                      w (if (identical? u usual) wu (senses/wrong-usual u))]
                                                  (update m w (fnil conj []) (double (:cost g)))))
                                              {} unseen)]
                            (mapv (fn [[w cs]] [w (cost-evidence cs)]) by-wu)))
              same-u? (and wu-groups (= 1 (count wu-groups)) (= wu (ffirst wu-groups)))
              prev-ev (when same-u? (second (first wu-groups)))
              prep-cache (volatile! {})
              prep-for (fn [w]
                         (or (get @prep-cache w)
                             (let [p (senses/prep-told state w told)]
                               (vswap! prep-cache assoc w p)
                               p)))
              main-prep (prep-for (or wu usual))
              raw-ways (if prev-ev
                         (let [lim-all (+ all (double far))
                               most-part (min lim-all (+ (- all (double prev-ev)) 9.0))
                               rw (senses/may-be-wrong state usual told most-part main-prep)
                               all-wrong (set (keys told))]
                           (if (some #(= all-wrong (second %)) rw)
                             rw
                             (let [rough-all (senses/believed-of-nats-prepped main-prep all-wrong)]
                               (if (<= rough-all lim-all)
                                 (conj (vec rw) [rough-all all-wrong])
                                 rw))))
                         (senses/may-be-wrong state usual told (+ all (double far)) main-prep))
              ways (keep #(misled state told unseen on on-fast near? all % prev-ev wu wu-groups prep-for) raw-ways)]
          (into (together-as so (reduce both all (for [[nats guesses] ways :when (nil? guesses)] nats))) (mapcat second) ways)))))

(defn- so-or-not
  "What the guesses may be once something was told of the place where the agent is, a look. That may be so,
  or another soft emission candidate in `:now-soft`, or some senses may have told what is not so there.
  Then nothing is known by them, as if they told nothing, and nothing is learned from that.
  What is `hardly` likely is not followed, but counts with the rest: it may have come like that as well.
  `on` tells what the guesses are by a look, and `usual` is what was usual before. If it is no surprise that nothing
  is told of the place, the guesses before that are `unseen`, and tell how likely that is without asking on."
  ([state look usual unseen on] (so-or-not state look usual unseen on nil))
  ([{:keys [now-soft now-moment] :as state} look usual unseen on on-fast]
   (let [told (when look (senses/shown state look))
         place-soft (when (and (seq told) (seq now-soft)) (not-empty (select-keys now-soft (keys told))))]
     (if-not place-soft
       (so-or-not-one state look usual unseen on on-fast)
       (into [] (mapcat (fn [[emit-nats alt-shown]]
                          (let [alt-look (senses/look-of state alt-shown)]
                            (map #(-> % (paid emit-nats) (mark-as now-moment told alt-shown))
                                 (so-or-not-one state alt-look usual unseen on on-fast)))))
             (soft-alts told place-soft far))))))

(defn- led-on
  "What the guesses may become by a signal (`followed`), if this look was told of what is there (`so-or-not`)."
  [{:keys [had gets brought ties now-soft prep-asked-cache memory l1-m0 seen] :as state} guesses signal look may?]
  (let [can-cache? (and prep-asked-cache (identical? memory l1-m0)
                        (first seen) (empty? ties) (empty? now-soft))
        cached (when can-cache?
                 (let [entries @prep-asked-cache
                       n (count entries)]
                   (loop [i (dec n)]
                     (when (>= i 0)
                       (let [c (nth entries i)]
                         (if (and (identical? guesses (nth c 0))
                                  (= signal (nth c 1))
                                  (= seen (nth c 2))
                                  (= had (nth c 3))
                                  (= gets (nth c 4))
                                  (= brought (nth c 5)))
                           (nth c 6)
                           (recur (dec i))))))))
        asked-seen (if cached
                     (nth cached 0)
                     (delay (let [v (prepare-asked state guesses signal true)]
                              (when can-cache?
                                (let [wus (mapv (fn [[_ g]] (senses/wrong-usual (:usual g))) v)
                                      entry [guesses signal seen had gets brought [(delay v) (delay wus)]]
                                      entries @prep-asked-cache
                                      cap (long (or (:prep-asked-cap state) 8))
                                      entries' (conj (if (>= (count entries) cap) (subvec entries 1) entries) entry)]
                                  (vreset! prep-asked-cache entries')))
                              v)))
        asked-wus (if cached
                    (nth cached 1)
                    (delay (mapv (fn [[_ g]] (senses/wrong-usual (:usual g))) @asked-seen)))
        unseen (when (and (empty? gets) (empty? brought)) guesses)]
    (so-or-not state look (:usual (first guesses)) unseen
               (fn [look cost-cap]
                 (if look
                   (follow-prepared state @asked-seen signal look may? cost-cap)
                   (if (realized? asked-seen)
                     (follow-prepared state (mapv (fn [[st g n prep]] [(assoc st :saw? false) g n prep]) @asked-seen) signal nil may? nil)
                     (followed state guesses signal nil may?))))
               (fn [part cap near? nats-for bf-for]
                 (let [asked @asked-seen
                       wus @asked-wus
                       n (count asked)
                       add-arr (double-array n)
                       _ (dotimes [i n]
                           (aset add-arr i (double (nats-for (nth wus i)))))]
                   (when-let [ev (follow-evidence state asked signal part may? cap add-arr)]
                     (if-not (near? ev)
                       [ev nil]
                       (let [delta-vec (loop [i 0 dv (transient [])]
                                         (if (= i n)
                                           (persistent! dv)
                                           (recur (inc i) (conj! dv (second (bf-for (nth wus i)))))))]
                         [ev (follow-prepared-but-for state asked signal part may? cap add-arr delta-vec)]))))))))

(defn- begun-with [state look so-long]
  (let [prep (delay (prepare-found-at state so-long))
        wu (delay (let [p @prep] (when (seq p) (senses/wrong-usual (:usual (first (nth p 0)))))))
        unseen (delay (mapv (fn [[g]] (update g :way conj nil)) @prep))]
    (so-or-not state look (:usual state) unseen
               (fn [look _] (found-at-prepared state @prep look))
               (fn [part _ near? nats-for bf-for]
                 (let [p @prep]
                   (when (seq p)
                     (let [w @wu
                           add-nats (double (nats-for w))
                           raw-cs (found-at-costs state p part)
                           ev (+ (cost-evidence raw-cs) add-nats)]
                       (if-not (near? ev)
                         [ev nil]
                         (let [[_ delta] (bf-for w)]
                           [ev (mapv (fn [g] (assoc (paid g add-nats) :usual (merge (:usual g) delta)))
                                     (found-at-prepared state p part))])))))))))

(defn- begun "The guesses when the agent finds itself somewhere (`found-at`), and some of what it is told there may not be so (`so-or-not`)." [{:keys [usual begun-cache memory l1-m0 gets now-soft now-moment] :as state} look so-long]
  (if (and begun-cache (identical? memory l1-m0))
    (let [k [usual gets now-soft now-moment look so-long]
          m @begun-cache]
      (if-let [e (find m k)]
        (val e)
        (let [r (begun-with state look so-long)]
          (vreset! begun-cache (assoc (if (>= (count m) 32) {} m) k r))
          r)))
    (begun-with state look so-long)))

(defn- as-told
  "Whether a guess may have the agent at a place at a moment by a reading of the
  visit, as far as that tells (`readings/places`): at the `:same` place as before,
  or not at that of others, `apart?`, told by when the agent was there first."
  [state {:keys [same]} apart?]
  (let [firsts (vec (distinct (remove nil? same))) others (mapv (fn [now] (filterv #(and (< % now) (apart? % now)) firsts)) (range (count same)))]
    (with-meta
      (fn [guess now place]
        (let [was (same now)]
          (cond (nil? was) true
                (< was now) (= place (was-at state guess was))
                :else (not-any? #(= place (was-at state guess %)) (others now)))))
      {:only-at (fn [now]
                  (let [was (same now)]
                    (when (and was (< was now))
                      (fn [guess] (was-at state guess was)))))
       :may-key-at (fn [now]
                     (let [was (same now)]
                       (cond (nil? was) :any
                             (< was now) [:same was]
                             :else [:apart (others now)])))})))

(defn- in-hindsight "How surprising all was, by what is known of it now." ^double [{:keys [surprise hindsight]}] (- (double surprise) (double hindsight)))

(defn- told? "Whether anything was told at a moment, as the trail has it, of the place or of the agent." [[_ look _ had]] (or (some? look) (some? had)))

(defn- led-on-final-cost
  "Exact final-step hindsight cost for `gone-through` when only `:cost` is needed (no child guesses
  materialized), returning a double or `::fallback` when full materialization is required."
  [{:keys [had gets brought ties now-soft prep-asked-cache memory l1-m0 seen] :as state} guesses signal look may? ^double prev-off step-1?]
  (if-not (and (some? look)
               (some? (first seen))
               (empty? ties)
               (empty? (:its-own state))
               (empty? brought)
               (empty? gets)
               (empty? had)
               (empty? now-soft)
               (let [n (count guesses)]
                 (and (pos? n)
                      (loop [i 0 n-open 0]
                        (if (== i n)
                          (or (not step-1?) (<= n-open 1))
                          (let [g (nth guesses i)]
                            (if (or (in-the-dark? g) (some? (:mine g)) (seq (:supposed g)))
                              false
                              (recur (inc i) (if (seq (:open g)) (inc n-open) n-open)))))))))
    ::fallback
    (let [told (senses/shown state look)]
      (if (empty? told)
        ::fallback
        (let [can-cache? (and prep-asked-cache (identical? memory l1-m0))
              cached (when can-cache?
                       (let [entries @prep-asked-cache
                             n (count entries)]
                         (loop [i (dec n)]
                           (when (>= i 0)
                             (let [c (nth entries i)]
                               (if (and (identical? guesses (nth c 0))
                                        (= signal (nth c 1))
                                        (= seen (nth c 2))
                                        (= had (nth c 3))
                                        (= gets (nth c 4))
                                        (= brought (nth c 5)))
                                 (nth c 6)
                                 (recur (dec i))))))))
              asked (if cached
                      @(nth cached 0)
                      (let [v (prepare-asked state guesses signal true)]
                        (when can-cache?
                          (let [wus (mapv (fn [[_ g]] (senses/wrong-usual (:usual g))) v)
                                entry [guesses signal seen had gets brought [(delay v) (delay wus)]]
                                entries @prep-asked-cache
                                cap (long (or (:prep-asked-cap state) 8))
                                entries' (conj (if (>= (count entries) cap) (subvec entries 1) entries) entry)]
                            (vreset! prep-asked-cache entries')))
                        v))
              wus (if cached
                    @(nth cached 1)
                    (mapv (fn [[_ g]] (senses/wrong-usual (:usual g))) asked))
              n (count asked)
              usual (:usual (first guesses))
              wu (senses/wrong-usual usual)
              wu-groups (let [by-wu (reduce (fn [m g]
                                              (let [u (:usual g)
                                                    w (if (identical? u usual) wu (senses/wrong-usual u))]
                                                (update m w (fnil conj []) (double (:cost g)))))
                                            {} guesses)]
                          (mapv (fn [[w cs]] [w (cost-evidence cs)]) by-wu))
              same-u? (and (= 1 (count wu-groups)) (= wu (ffirst wu-groups)))
              prev-ev (when same-u? (second (first wu-groups)))
              prep-cache (volatile! {})
              prep-for (fn [w]
                         (or (get @prep-cache w)
                             (let [p (senses/prep-told state w told)]
                               (vswap! prep-cache assoc w p)
                               p)))
              main-prep (prep-for wu)
              zero-adds (double-array n)
              _ (dotimes [i n]
                  (aset zero-adds i (senses/believed-of-nats-prepped (prep-for (nth wus i)) #{})))
              so-costs (follow-ev-costs state asked signal look may? nil zero-adds)]
          (if (empty? so-costs)
            ::fallback
            (let [all (cost-evidence so-costs)
                  near? (fn [nats] (< (- (double nats) all) (double hardly)))
                  raw-ways (if prev-ev
                             (let [lim-all (+ all (double far))
                                   most-part (min lim-all (+ (- all (double prev-ev)) 9.0))
                                   rw (senses/may-be-wrong state usual told most-part main-prep)
                                   all-wrong (set (keys told))]
                               (if (some #(= all-wrong (second %)) rw)
                                 rw
                                 (let [rough-all (senses/believed-of-nats-prepped main-prep all-wrong)]
                                   (if (<= rough-all lim-all)
                                     (conj (vec rw) [rough-all all-wrong])
                                     rw))))
                             (senses/may-be-wrong state usual told (+ all (double far)) main-prep))
                  part-adds (double-array n)
                  res (loop [ws (seq raw-ways) unfollowed [] followed []]
                        (if (nil? ws)
                          [unfollowed followed]
                          (let [[rough wrong] (first ws)
                                part (not-empty (reduce dissoc told wrong))
                                nats-cache (volatile! {})
                                nats-for (fn ^double [w]
                                           (if-let [c (get @nats-cache w)]
                                             (double c)
                                             (let [c (senses/believed-of-nats-prepped (prep-for w) wrong)]
                                               (vswap! nats-cache assoc w c)
                                               c)))
                                lb (if prev-ev
                                     (+ (double prev-ev) (double rough))
                                     (cost-evidence (mapv (fn [[w ev]] (+ (double ev) (nats-for w))) wu-groups)))]
                            (cond
                              (nil? part)
                              (if (not (near? lb))
                                (recur (next ws) (conj unfollowed lb) followed)
                                ::fallback)

                              (<= (+ all 9.0) (double lb))
                              (recur (next ws) unfollowed followed)

                              :else
                              (let [min-add (if prev-ev
                                              (double rough)
                                              (double (reduce (fn [^double mn [w]] (min mn (nats-for w))) ##Inf wu-groups)))
                                    cap (+ all 18.0 (- min-add))
                                    _ (dotimes [i n]
                                        (aset part-adds i (nats-for (nth wus i))))
                                    pcs (follow-ev-costs state asked signal part may? cap part-adds)]
                                (if (empty? pcs)
                                  (recur (next ws) unfollowed followed)
                                  (let [ev (cost-evidence pcs)]
                                    (if (near? ev)
                                      (recur (next ws) unfollowed (into followed pcs))
                                      (recur (next ws) (conj unfollowed ev) followed)))))))))]
              (if (= ::fallback res)
                ::fallback
                (let [[unfollowed followed] res
                      target-all (reduce both all unfollowed)
                      shift (- (double target-all) all)
                      all-costs (if (and (zero? shift) (empty? followed))
                                  so-costs
                                  (let [v (transient [])
                                        v (reduce (fn [acc c] (conj! acc (+ (double c) shift))) v so-costs)
                                        v (reduce (fn [acc c] (conj! acc (double c))) v followed)]
                                    (persistent! v)))]
                  (if (or step-1? (<= (count all-costs) (long few)))
                    (let [best (double (reduce (fn [^double mn c] (let [cd (double c)] (if (< cd mn) cd mn))) ##Inf all-costs))]
                      (if-not (== 0.0 (- best best))
                        ::fallback
                        (let [kept (filterv #(< (- (double %) best) (double far)) all-costs)
                              top (if (<= (count kept) (long few))
                                    kept
                                    (take few (sort kept)))]
                          (+ prev-off (cost-evidence top)))))
                    ::fallback))))))))))

(defn- gone-through
  "The guesses that are left of the visit if they have the agent only where it
  `may?` be at each moment, and how surprising all was for them by each: [guesses
  [nats ..]]. They come about by the same steps, for the same prices.
  When `only-costs?` is true, the final step may skip child guess materialization."
  ([state may?] (gone-through state may? nil false))
  ([state may? shared-start] (gone-through state may? shared-start false))
  ([{:keys [before trail moments soft] :as state} may? shared-start only-costs?]
   (let [so-long (count (take-while #(not (told? (trail %))) (range (count trail))))
         last-idx (dec (count trail))
         base-m (count moments)
         state (if (:known state) state (asking (assoc state :usual (:usual before) :most few)))
         with-soft (fn [st now] (let [m (+ base-m (long now)) ns (get soft m)] (cond-> st (seq ns) (assoc :now-soft ns :now-moment m))))
         from (fn [off costs on] (let [guesses (likeliest on few) off (+ (double off) (double (reduce min (map :cost on))))] [guesses off (conj costs (+ off (evidence guesses)))]))
         init (if shared-start
                @shared-start
                (let [[_ look _ gets] (trail so-long)]
                  (from 0.0 [] (begun (with-soft (assoc state :gets gets) so-long) look so-long))))
         only-at (:only-at (meta may?))
         may-key-at (:may-key-at (meta may?))
         [guesses _off costs] (reduce (fn [[guesses off costs] now]
                                       (let [[signal look :as entry] (trail now)
                                             only-fn (when only-at (only-at now))
                                             mk (when may-key-at (may-key-at now))
                                             step-may? (cond-> (fn [guess place] (may? guess now place))
                                                         (or only-fn mk) (with-meta (cond-> {}
                                                                                      only-fn (assoc :only-place only-fn)
                                                                                      mk (assoc :may-key mk))))
                                             st-now (with-soft (as-it-came state (subvec trail 0 now) entry) now)
                                             fc (when (and only-costs? (== (long now) last-idx))
                                                  (led-on-final-cost st-now guesses signal look step-may? (double off) (== (long now) (inc so-long))))]
                                         (if (and fc (not= ::fallback fc))
                                           [true off (conj costs fc)]
                                           (let [on (led-on st-now guesses signal look step-may?)]
                                             (if (seq on) (from off costs on) (reduced nil))))))
                                     init
                                     (range (inc so-long) (count trail)))]
     (when guesses [guesses costs]))))

(defn- read-again
  "Guesses for the visit by what followed, which was not known when the agent went
  there: the right one may be gone since. What shows something else is taken for
  another place as well. If the best guess has it like that there are no others,
  nor if it only takes some for one that changes and no two look the same: then
  what followed tells nothing new. With how surprising all is by each moment if it is
  known from the start, by these or by the best one, whichever is less: [guesses
  [nats ..]]."
  ([state] (read-again state nil))
  ([{:keys [before trail best moments soft] :as state} pre-ask]
   (let [{:keys [apart] :as reading} (readings/places (map (fn [[signal look] had] [(if (and signal had) [signal had] signal) look]) trail (cons nil (map peek trail)))) looks (mapv second trail) ats (mapv #(was-at state best %) (range (count trail)))
         told (fn [others?] (as-told state reading (fn [was now] (or (contains? apart [was now]) (and others? (not= (looks was) (looks now))))))) has? (fn [may?] (every? #(may? best % (ats %)) (range (count trail))))
         shared-st (if pre-ask
                     (assoc pre-ask :usual (:usual before) :most few :prep-asked-cap 32)
                     (asking (assoc state :usual (:usual before) :most few)))
         shared-start (delay (let [so-long (count (take-while #(not (told? (trail %))) (range (count trail))))
                                   [_ look _ gets] (trail so-long)
                                   m (+ (count moments) (long so-long))
                                   ns (get soft m)
                                   bc (:begun-cache shared-st)
                                   sk (when (and bc (identical? (:memory shared-st) (:l1-m0 shared-st)))
                                        [::start (:usual before) gets ns m look so-long])]
                               (or (when sk (get @bc sk))
                                   (let [st0 (cond-> (assoc shared-st :gets gets) (seq ns) (assoc :now-soft ns :now-moment m))
                                         on (begun st0 look so-long)
                                         guesses (likeliest on few)
                                         off (double (reduce min (map :cost on)))
                                         res [guesses off [(+ off (evidence guesses))]]]
                                     (when sk
                                       (let [cm @bc]
                                         (vreset! bc (assoc (if (>= (count cm) 32) {} cm) sk res))))
                                     res))))
         followed (when-not (has? (told (boolean (seq apart)))) (gone-through shared-st (told true) shared-start false))
         known (gone-through shared-st (as-told state {:same (mapv (reduce-kv (fn [m now at] (if (or (nil? at) (m at)) m (assoc m at now))) {} ats) ats)} (constantly true)) shared-start true)]
     [(first followed) (when-let [costs (seq (keep peek [followed known]))] (apply min-key peek costs))])))

(defn- cheaper
  "The state with the visit as it is known now, `costs` being how surprising all of it
  was by each moment, if that is less than it was. What it cost to find that out is
  held against nothing."
  [{:keys [log before] :as state} costs]
  (let [less (- (in-hindsight state) (double (:cost before)) (double (peek costs))) over (- (count log) (count costs))]
    (if (pos? less)
      (-> state (update :hindsight + less) (assoc :log (into (subvec log 0 over) (map (fn [moment from to] (assoc moment 4 (- (double to) (double from)))) (subvec log over) (cons 0.0 costs) costs))))
      state)))

(defonce ^:private doubted-filed-cache (atom []))

(defn- met-sig-of [{:keys [frames where size]}]
  (let [mf (reduce-kv (fn [v id f] (if (get-in f [:size :met]) (conj v [id f]) v)) [] frames)
        mw (reduce-kv (fn [v k e] (if (= :met (role k)) (conj v [k e]) v)) [] where)]
    [(get size :met 0) mf mw]))

(defn- met-sig-hit? [e memory]
  (and (= (:met-size e) (get-in memory [:size :met] 0))
       (let [frames (:frames memory)]
         (and (= (count (:met-frames e))
                 (reduce-kv (fn [^long c _ f] (if (get-in f [:size :met]) (inc c) c)) 0 frames))
              (every? (fn [[id f]] (identical? f (get frames id))) (:met-frames e))))
       (let [where (:where memory)]
         (and (= (count (:met-where e))
                 (reduce-kv (fn [^long c k _] (if (= :met (role k)) (inc c) c)) 0 where))
              (every? (fn [[k v]] (identical? v (get where k))) (:met-where e))))))

(defn- doubted
  "The state with how much doubt is due by now. The guesses are weighed again by
  that, and so is what the visit looks like by what followed (`cheaper`)."
  [{:keys [best memory most priced] :as state}]
  (if-not best state ; nothing was sensed yet
    (let [;; the rows of all places, [rules to rows], as they were filed and as they went on in this visit. What stands at several of them has what came at all as one, and if one does something else that is not by chance.
          ;; Nor is it if something else stands at a place when the agent comes again. How often that is so is learned for itself (`learned`), so what is shown then tells nothing here
          st (assoc (if priced state (assoc state :priced (volatile! {}))) :tog-refs (volatile! []))
          fc-entry (or (some (fn [e] (when (met-sig-hit? e memory) e))
                             @doubted-filed-cache)
                       (let [[ms mf mw] (met-sig-of memory)
                             f (into {} (for [[id {:keys [table]}] mf [at rows] table] [[id at] (resolved memory rows)]))
                             e {:met-size ms :met-frames mf :met-where mw :filed f :filed-tog (atom {}) :ord-cache (atom {}) :gb-bs (atom {}) :ac (atom {}) :mem-cache (atom {})}]
                         (swap! doubted-filed-cache (fn [v] (let [v (conj v e)] (if (> (count v) 8) (subvec v 1) v))))
                         e))
          filed (:filed fc-entry)
          filed-tog-atom (:filed-tog fc-entry)
          ord-cache-atom (:ord-cache fc-entry)
          gb-bs-atom (:gb-bs fc-entry)
          ac-atom (:ac fc-entry)
          mem-atom (:mem-cache fc-entry)
          st-priced (:priced st)
          best-rows (:rows best)
          no-ties? (empty? (:ties st))
          has-ties? (not no-ties?)
          sev? (senses/several? st)
          sev-own? (senses/several-own? st)
          not-alone? (not (place/alone? st))
          u-raw (:usual st)
          u-clean (let [wks (reduce-kv (fn [v k _] (if (senses/wrong-key? k) (conj (or v []) k) v)) nil u-raw)]
                    (if wks (reduce dissoc u-raw wks) u-raw))
          lc-key (or (:known-looks st)
                     [(update-vals (:senses st) (comp count :looks))
                      (count (:looks (:looks st)))
                      (update-vals (:outcomes st) (comp count :values))])
          mk [sev? sev-own? has-ties? (:its-own st) (:rulesets st) (:said best) best-rows u-clean
              (select-keys memory [:alike :along :doubts :by-chance :guarded :news :goes-by :by-sharp :sense-order])
              lc-key]
          mem-hit (get @mem-atom mk)
          memory (if mem-hit
                   (merge memory mem-hit)
                   (do
                     (when (and st-priced not-alone?)
                       (let [acm @ac-atom
                             pm @st-priced
                             pm (if (and (empty? pm) (seq acm)) acm (if (seq acm) (merge acm pm) pm))]
                         (when-not (identical? @st-priced pm) (vreset! st-priced pm))))
                     (let [all-entries (vec (for [[[id :as place] rows] (reduce-kv (fn [all place rows] (update all place #(place/plus (or % {}) rows 1))) filed best-rows)]
                                              [place (rules-of st id) (led-to st (:said best) place) rows (not (contains? best-rows place))]))
                           all (mapv (fn [[_ rules to rows]] [rules to rows]) all-entries)
                           tog-out (volatile! nil)
                           memory (if (or sev? sev-own?)
                                    (place/going-by st memory all [all-entries filed-tog-atom ord-cache-atom filed tog-out gb-bs-atom])
                                    memory)
                           st-dg (assoc st :memory memory :l1-m0 memory :indep-cache (volatile! {})
                                        :usual-id-cache (volatile! {:last-in nil :last-id nil :refs [] :by-u {} :next-id 0}))
                           all-togs (when (and no-ties? not-alone?)
                                      (or @tog-out
                                          (let [ord (when sev? (:sense-order memory))
                                                tk [sev? ord false]
                                                ft-map (or (get @filed-tog-atom tk)
                                                           (let [m (reduce-kv (fn [acc place rows]
                                                                                (assoc acc place (place/together st-dg rows)))
                                                                              {} filed)]
                                                             (swap! filed-tog-atom (fn [cm] (assoc (if (>= (count cm) 4) {} cm) tk m)))
                                                             m))]
                                            (mapv (fn [[place _ _ rows unch?]]
                                                    (if unch? (get ft-map place) (place/together st-dg rows)))
                                                  all-entries))))
                           runs (for [[idx [rules to rows]] (map-indexed vector all)
                                      :let [st (assoc st-dg :rules rules)
                                            bh (if all-togs (nth all-togs idx) (place/by-had (place/parted st rows)))]
                                      [row came] bh
                                      :when (not (or (place/several? row) (= ::place/first (second row))))]
                                  [st row came #(place/usually st to row %)])
                           memory (cond-> (place/doubting memory runs)
                                    not-alone? (as-> m (place/guarding st-dg m all all-togs)))
                           odds-only (select-keys memory [:doubts :by-chance :goes-by :by-sharp :sense-order :guarded :news])]
                       (when (and st-priced not-alone? (seq filed))
                         (let [pm @st-priced
                               acm @ac-atom]
                           (when (< (count acm) 2048)
                             (let [added (reduce-kv (fn [m k v]
                                                      (if (and (vector? k)
                                                               (let [t (nth k 0 nil)]
                                                                 (or (= ::place/ac t) (= ::place/pgc t) (= ::place/all-known t) (= ::place/ls t) (= ::place/gb-pl t) (= ::place/gb-cr t) (= ::place/db-runs t)))
                                                               (not (contains? acm k)))
                                                        (assoc m k v)
                                                        m))
                                                    nil pm)]
                               (when added
                                 (swap! ac-atom (fn [m] (if (> (+ (count m) (count added)) 2048) m (merge m added)))))))))
                       (swap! mem-atom (fn [m] (assoc (if (>= (count m) 64) {} m) mk odds-only)))
                       memory)))
          new-odds (select-keys memory [:doubts :by-chance :goes-by :by-sharp :sense-order :guarded :news])
          bm (:memory (:before st))
          same-bm? (and (some? bm)
                        (= (select-keys bm [:doubts :by-chance :goes-by :by-sharp :sense-order :guarded :news]) new-odds))
          st (cond-> (assoc st :memory memory)
               (not same-bm?) (update-in [:before :memory] merge new-odds))
          st-ask (asking (assoc st :ephemeral-ask? true))
          [others costs] (read-again st st-ask)
          gc-cache (or (:guess-cost-cache st-ask) (volatile! {}))
          guesses (weighed st-ask (:guesses st) gc-cache)
          more (weighed st-ask others gc-cache)
          ;; one that was there already is none more
          all (vals (reduce (fn [all guess] (update all (what-counts guess) (fn [is] (if (and is (<= (double (:cost is)) (double (:cost guess)))) is guess)))) (into {} (map (juxt what-counts identity)) guesses) more))
          out (noted (cond-> (assoc st :guesses (likeliest all most) :again (* 2 (count (:trail st))))
                       costs (cheaper costs)))]
      (cond-> (dissoc out :tog-refs) (not priced) (dissoc :priced)))))

(defn- reconsidered
  "The state, doubted again if twice as much is known of the visit as last time."
  [{:keys [trail again] :as state}]
  (if (< (count trail) (long again)) state (doubted state)))

(defn- as-filed
  "The state with the visit that is over taken for what it is told to have been, `:filed`, or for
  what the best guess makes of it. What else it may have been is kept, with how surprising each is
  among all, its `:shares`. If no guess has it any more like it is told it is the best one."
  [{:keys [guesses visit filed] :as state}]
  (let [first-at (first-moments state) all (evidence guesses)
        read (fn [k guess] (let [first-at (first-at k)] (mapv (fn [i] (when-let [place (was-at state guess i)] [(first-at (subvec place 0 1)) (first-at place)])) (range (count (:way guess))))))
        by (group-by first (map-indexed (fn [k guess] [(read k guess) guess]) guesses)) best (read 0 (first guesses)) told (get filed visit best) lost? (not (contains? by told)) is (if lost? best told)]
    (cond-> (assoc-in state [:shares visit] [is (update-vals by #(- (evidence (map peek %)) all))])
      lost? (update :filed dissoc visit)
      (not= is best) (-> (assoc :guesses [(peek (first (by is)))]) noted))))

(defn- disputed
  "The moments of a visit that others take for something else than a state does, and what they are
  by each: [[[moment is other] ..] ..], for each of the others."
  [{:keys [shares against]} visit]
  (let [begin (long (reduce + 0 (map (comp count first) (take visit shares)))) [is] (get shares visit)]
    (for [other (when is (keys (against visit)))] (remove (fn [[_ is other]] (= is other)) (map vector (iterate inc begin) is other)))))

(defn- likeliest?
  "Whether what a state takes a visit for is likelier than what others take it for." [{:keys [shares against]} visit]
  (let [[is may-be] (shares visit)] (every? (fn [[other nats]] (neg? (compare [(may-be is) is] [nats other]))) (against visit))))

(defn- as-said?
  "Whether by what is filed the visits are what the state says that they were. Only what others take for something
  else is asked, and what they do not agree on tells: is it in the frame, and at the place, that is said, both
  told by a moment there, or where the agent never was before? The likeliest reading of a visit stands for all
  that nobody follows, so there it may turn out to be anything but what others take it for."
  [{:keys [against] :as state}]
  (let [first-at (delay ((first-moments state) nil)) at (memoize #(at-moment state nil %))
        there? (fn [moment [frame place :as told]] ; without a place nobody saw what there was
                 (let [[id :as is] (at moment)] (if (nil? told) (nil? is) (and is (= id (first (at frame))) (= is (at place)) (or (not= moment frame) (= moment (@first-at [id]))) (or (not= moment place) (= moment (@first-at is)))))))]
    (every? (fn [visit] (every? (fn [apart] (or (every? (fn [[moment is]] (there? moment is)) apart) (and (likeliest? state visit) (not-every? (fn [[moment _ other]] (there? moment other)) apart)))) (disputed state visit))) (keys against))))

(defn- put-away
  "Files a visit that is over, and asks again about all others: first where
  each piece belongs that was met on a way, and then what is at each place. But what a visit is
  taken for by others is left to them (`as-said?`)."
  [{:keys [visit shares against moments priced] :as state}]
  (let [state (if priced state (assoc state :priced (volatile! {})))
        {:keys [pieces way] :as best} (:best state) known (:memory state) filed-as (kept state best) where (:where filed-as)
        ;; what each place was filed as, which is no proof for the visit it comes from
        key-of (fn [[v k] at] (if (= v visit) (let [[frame _ shift] (pieces k)] [frame (topology/on (rules-of state frame) at shift)]) (let [[id shift] (where [v k])] [id (topology/on (get-in filed-as [:frames id :rules]) at shift)])))
        ipc (volatile! {})
        pgc-cache (volatile! {})
        l1-priced (volatile! {})
        l1-odds-cache (volatile! {})
        indep-cache (volatile! {})
        uid-cache (volatile! {:last-in nil :last-id nil :refs [] :by-u {} :next-id 0})
        order-fields {:place-order-all (vec (senses/of-place state))
                      :agent-order-all (vec (senses/of-agent state))
                      :place-order-senses (:senses state)
                      :place-order-own (:its-own state)
                      :place-order-src (get known :sense-order)
                      :in-parts-cache ipc}
        st-tog (merge state order-fields)
        known-stand (assoc known :standing-each (memoize (fn [id] (place/by-place (map #(place/together st-tog %) (at-each known id))))))
        stand-st (assoc st-tog :l1-m0 known-stand :l1-priced l1-priced :l1-odds-cache l1-odds-cache
                        :pgc-cache pgc-cache :indep-cache indep-cache :usual-id-cache uid-cache)
        nats (memoize (fn [names key rows] (standing-cost (assoc stand-st :rules names) known-stand key rows)))
        stands? #(= :stands (role %))
        asked (assoc (merge (remembering state) order-fields)
                     :se-cache (volatile! {}) :met-place-cache (volatile! {})
                     :l1-priced l1-priced :l1-odds-cache l1-odds-cache
                     :pgc-cache pgc-cache :indep-cache indep-cache :usual-id-cache uid-cache)
        moments (into moments (map (fn [at] (when-let [[k own] at] [[visit k] own]))) way)
        asks (fn [memory]
               (let [around (fn [key] (get-in memory [:frames (first (if (stands? key) key (get-in memory [:where key]))) :rules])) ; of the frame it is in, or that it stands in
                     own-rules (fn [key] (topology/rules-in (around key) (second (get-in memory [:where key]))))]
                 {:state state :entry (entries where) :rules #(if (stands? %) links-only (own-rules %))
                  ;; of a whole frame it is asked by one of its pieces, and how that lies in it by the rules of the frame
                  :cost (fn [key & [own rules]] (if (stands? key) (in-frame (assoc asked :rules (around key)) nil)
                                                    (in-frame (assoc asked :rules (or rules (own-rules key))) (fn [names at rows] (nats names (key-of key (if rules (topology/off rules at own) at)) rows)))))}))
        new-met-keys (into #{} (for [k (range (count pieces)) :when (contains? where [visit k])] [visit k]))
        settle (fn [stays] (let [now (settled (assoc (asks filed-as) :mine? (complement stands?) :stays? stays :dirty {:keys new-met-keys}) filed-as)] (when (as-said? (assoc state :memory now :moments moments)) now)))
        open (filter #(contains? shares %) (keys against)) stay (fn [visits] (into #{} (for [visit visits apart (disputed state visit) [moment] apart :let [[key] (moments moment)] :when key] key)))
        settled-met (some settle (distinct [(stay (remove #(likeliest? state %) open)) (stay open)]))
        memory (or settled-met filed-as)
        places (into {} (for [[id {:keys [table size]}] (:frames memory) :when (:met size) [at rows] table] [[id at] rows]))
        state (assoc state :memory memory :visit (inc (long visit)) :best nil :guesses [] :trail [] :moments moments :here (if (seq (second (peek pieces))) [[visit (dec (count pieces))] (:own best)] (peek (filterv some? moments))))
        [state dirty-stands] (retold-with-dirty state (into places (map #(vector % {})) (remove #(or (contains? places %) (not (stands? %))) (keys (:where memory)))))
        dirty-stands (cond-> dirty-stands (or (nil? settled-met) (not= (:where memory) (:where filed-as))) (assoc :relearn? true))
        memory (settled (assoc (asks memory) :mine? stands? :dirty dirty-stands) (:memory state))
        out (assoc state :memory memory :before {:memory memory :usual (:usual state) :cost (in-hindsight state)})]
    (if priced out (dissoc out :priced))))

(defonce ^:private ended-cache (atom []))

(defn- state-same?
  "Fast O(keys) equivalence check for pure `ended` caching: pointer identity on heavy collections,
  value equality on small scalars and `:known-looks`/`:its-own`/`:ties`."
  [a b]
  (or (identical? a b)
      (and (== (count a) (count b))
           (reduce-kv (fn [_ k v]
                        (if (contains? b k)
                          (let [v2 (get b k)]
                            (if (or (identical? v v2)
                                    (and (or (= :known-looks k) (= :its-own k) (= :ties k) (= :asked k) (= :ways k)
                                             (and (not (map? v)) (not (vector? v)) (not (set? v))))
                                         (= v v2)))
                              true
                              (reduced false)))
                          (reduced false)))
                      true a))))

(defn ended
  "The state with the visit filed, that is over. There is nothing to file of one that was in the dark
  from beginning to end, and of what is not learned from only what was before (`gone-back`)."
  [{:keys [best trail visit kept priced] :as state}]
  (cond kept (recur kept)
        best (if priced
               (put-away (as-filed (doubted state)))
               (if-let [hit (some (fn [[in out]] (when (state-same? state in) out)) @ended-cache)]
                 hit
                 (let [out (put-away (as-filed (doubted state)))]
                   (swap! ended-cache (fn [v] (let [v (conj v [state out])] (if (> (count v) 8) (subvec v 1) v))))
                   out)))
        (seq trail) (let [none (mapv (constantly nil) trail)] (-> state (update :moments into none) (assoc-in [:shares visit] [none {none 0.0}]) (assoc :visit (inc (long visit)) :trail [])))
        :else state))

(defn- step
  "`signal` led to a place that shows the look, and the agent shows its `own`. It `brought` something.
  Without a look nobody saw where it led. As long as nothing was seen in a visit there is nothing to tell of."
  [{:keys [most] :as state} signal look brought own]
  (let [{:keys [guesses trail] :as state} (if signal state (ended state)) entry [signal look brought own] on? (seq guesses) state (cond-> state (not on?) (assoc :again (+ 2 (count trail))))]
    (if-not (or on? (told? entry)) (update state :trail conj entry)
            (let [moment (count (:log state))
                  now-soft (get-in state [:soft moment])
                  own-soft (when (and (seq own) (seq now-soft)) (not-empty (select-keys now-soft (keys own))))
                  run-with (fn [st]
                             (let [asked (asking st)]
                               (if on? (led-on asked guesses signal look any-place) (begun asked look (count trail)))))
                  now (if-not own-soft
                        (run-with (cond-> (as-it-came state trail entry) (seq now-soft) (assoc :now-soft now-soft :now-moment moment)))
                        (into [] (mapcat (fn [[emit-nats alt-own]]
                                           (let [alt-entry [signal look brought alt-own]]
                                             (map #(-> % (paid emit-nats) (mark-as moment own alt-own))
                                                  (run-with (assoc (as-it-came state trail alt-entry) :now-soft now-soft :now-moment moment))))))
                              (soft-alts own own-soft far)))]
              (-> state (update :surprise + (- (evidence now) (if on? (evidence guesses) 0.0))) (assoc :guesses (likeliest now most)) (update :trail conj entry) noted)))))

(defn- unsensed? "Whether nothing was sensed at a moment, as the log has it." [[_ sensed]] (empty? sensed))

(defn- logged
  "The state after a step, [signal sensed seen brought ..]: with what was `sensed`, what was `seen` in
  that, both by sense, what the signal `brought`, and how surprising all that was."
  [state [signal sensed seen brought]]
  (let [now (let [[state look own] (senses/as-view state seen)] (step state signal look brought own))]
    (-> now (dissoc :known-looks) (update :log conj [signal sensed seen brought (- (double (:surprise now)) (double (:surprise state)))]))))

(defn- in-use
  "The shapes of the rules that some frame has where the agent has been: of those
  that are filed, and of those in this visit by the best guess. If its doubts are
  weighed that is the same once the visit is filed, as a piece is only put to
  others with its own rules."
  [{:keys [memory best] :as state}]
  (into (set (keys (rules-had memory))) (map (fn [[id]] (:shape (rules-of state id)))) (:pieces best)))

(def ^:private transient-keys
  "Ephemeral revision keys never persisted in returned states, `:others`, or `:before`."
  [:replay-cache :changed-moments :incumbents :priced])

(defn- strip-one [state]
  (let [s (apply dissoc state transient-keys)]
    (if (:before s) (update s :before #(apply dissoc % transient-keys)) s)))

(defn- strip-transient
  "Removes all ephemeral revision caches from `state` and its `:others`."
  [state]
  (let [s (strip-one state)]
    (if (seq (:others s)) (update s :others #(mapv strip-one %)) s)))

(defn- log-visit-spans
  "Splits `log` into `[[visit start end] ..]` visit index spans."
  [log]
  (let [n (count log)]
    (if (zero? n)
      []
      (loop [i 1 start 0 v 0 out []]
        (if (= i n)
          (conj out [v start n])
          (if (nil? (first (nth log i)))
            (recur (inc i) i (inc v) (conj out [v start i]))
            (recur (inc i) start v out)))))))

(defn- log-look-keys
  "All look keys appearing in `log` slice `[start end)` under `state`'s place senses."
  [state log start end]
  (let [own (or (:its-own state) #{})]
    (into #{}
          (for [i (range start end)
                :let [seen (nth (nth log i) 2)]
                [s v] seen
                :when (not (contains? own s))
                lk (if (senses/several? state) [[s v]] [v])]
            lk))))

(defn- lived-sparse
  "Sparse provenance-dependent multi-visit replay. When closed visits in a matching `base`
  incumbent are strictly provenance-disjoint from all changed moments, retracted/added rules,
  disputed readings, ties, links, look keys, and signals of dirty visits, carries those clean
  frames bitwise `identical?` and replays only the dirty visits. Returns nil when full/checkpointed
  replay is required."
  [{:keys [log incumbents changed-moments] :as state} rulesets leads? most]
  (when (and leads?
             (empty? (:ties state))
             (seq incumbents))
    (when-let [base (get incumbents [[(:its-own state) (:ties state)] (:filed state) (:against state)])]
      (when (and (= (:its-own base) (:its-own state))
                 (= (set (keys (:senses base))) (set (keys (:senses state))))
                 (empty? (:ties base))
                 (= (count (:log base)) (count log))
                 (pos? (long (:visit base))))
        (let [spans (log-visit-spans log)
              closed-n (long (:visit base))
              base-mem (:memory base)
              base-where (:where base-mem)
              base-frames (:frames base-mem)
              base-entry (entries base-where)
              has-open? (< closed-n (count spans))
              open-start (if has-open? (long (second (nth spans closed-n))) (count log))]
          (when (and (<= closed-n (count spans))
                     (= closed-n (count (:shares base)))
                     (= open-start (count (:moments base))))
            (let [r-shapes (into #{} (map :shape) rulesets)
                  changed (or changed-moments #{})
                  ;; Per-closed-visit metadata
                  v-info
                  (vec (for [v (range closed-n)
                             :let [[_ start end] (nth spans v)
                                   ks (into #{} (filter #(and (= :met (role %)) (= v (first %)))) (keys base-where))
                                   fids (into #{} (map #(first (get base-where %))) ks)
                                   sigs (into #{} (keep first) (subvec log start end))
                                   frame-lks (into #{} (for [id fids
                                                             ls (vals (get-in base-frames [id :looks]))
                                                             l ls
                                                             lk (senses/keys-of l)]
                                                         lk))
                                   lks (into frame-lks (log-look-keys state log start end))
                                   disputed? (or (contains? (:filed state) v)
                                                 (contains? (:against state) v)
                                                 (contains? (:filed base) v)
                                                 (contains? (:against base) v)
                                                 (contains? (:gone base) v))
                                   dirty0? (or disputed?
                                               (some #(contains? changed %) (range start end))
                                               (some (fn [id]
                                                       (let [r (:rules (get base-frames id))
                                                             sh (:shape r)]
                                                         (or (not (contains? r-shapes sh))
                                                             (some (fn [cand-r]
                                                                     (and (not= (:shape cand-r) sh)
                                                                          (some (:names cand-r) sigs)))
                                                                   rulesets))))
                                                     fids))]]
                         {:v v :start start :end end :keys ks :fids fids :sigs sigs :lks lks :dirty0? (boolean dirty0?)}))
                  ;; Seed dirty visits from initial dirty closed visits + open visit
                  open-sigs (if has-open? (into #{} (keep first) (subvec log open-start (count log))) #{})
                  open-lks (if has-open? (log-look-keys state log open-start (count log)) #{})
                  ;; Link adjacency between closed visits
                  v-links (reduce-kv (fn [m to-k [from-k]]
                                       (if (and (= :met (role to-k)) (= :met (role from-k)) (not= (first to-k) (first from-k)))
                                         (-> m
                                             (update (first to-k) (fnil conj #{}) (first from-k))
                                             (update (first from-k) (fnil conj #{}) (first to-k)))
                                         m))
                                     {} base-entry)
                  ;; Expand dirty closed visits by shared frame, link, look-key, or signal
                  dirty-vs
                  (loop [dvs (into #{} (keep #(when (:dirty0? %) (:v %))) v-info)
                         dfids (into #{} (mapcat :fids) (filter :dirty0? v-info))
                         dsigs (into open-sigs (mapcat :sigs) (filter :dirty0? v-info))
                         dlks (into open-lks (mapcat :lks) (filter :dirty0? v-info))]
                    (let [added (filterv (fn [{:keys [v fids sigs lks]}]
                                           (and (not (contains? dvs v))
                                                (or (some dfids fids)
                                                    (some dvs (get v-links v))
                                                    (some dsigs sigs)
                                                    (some dlks lks))))
                                         v-info)]
                      (if (empty? added)
                        dvs
                        (recur (into dvs (map :v) added)
                               (into dfids (mapcat :fids) added)
                               (into dsigs (mapcat :sigs) added)
                               (into dlks (mapcat :lks) added)))))
                  ;; Also check any :stands frame shared between a clean frame and a dirty/non-clean frame
                  clean-vs-0 (into #{} (remove dirty-vs) (range closed-n))
                  clean-met-fids (into #{} (mapcat :fids) (filter #(contains? clean-vs-0 (:v %)) v-info))
                  clean-stands-fids (into #{}
                                          (keep (fn [[k [sid]]]
                                                  (when (and (= :stands (role k)) (contains? clean-met-fids (first k)))
                                                    sid)))
                                          base-where)
                  leaky-clean-fids (into #{}
                                         (for [[k [sid]] base-where
                                               :when (and (= :stands (role k))
                                                          (contains? clean-stands-fids sid)
                                                          (not (contains? clean-met-fids (first k))))
                                               [k2 [sid2]] base-where
                                               :when (and (= :stands (role k2)) (= sid2 sid) (contains? clean-met-fids (first k2)))]
                                           (first k2)))
                  clean-vs (if (empty? leaky-clean-fids)
                             clean-vs-0
                             (into #{} (remove (fn [v] (some leaky-clean-fids (:fids (nth v-info v))))) clean-vs-0))]
              (when (and (seq clean-vs) (or (seq dirty-vs) has-open?))
                (let [clean-met-fids (into #{} (mapcat :fids) (filter #(contains? clean-vs (:v %)) v-info))
                      clean-stands-fids (into #{}
                                              (keep (fn [[k [sid]]]
                                                      (when (and (= :stands (role k)) (contains? clean-met-fids (first k)))
                                                        sid)))
                                              base-where)
                      clean-all-fids (into clean-met-fids clean-stands-fids)
                      clean-next (inc (long (reduce max -1 clean-all-fids)))
                      ;; Precompute per-clean-visit chronological splices so earlier dirty visits
                      ;; never see future clean frames or piece counts in :memory/:size/:usual.
                      [_ _ splices]
                      (reduce
                        (fn [[seen seen-lks acc] v]
                          (let [{:keys [fids sigs lks]} (nth v-info v)
                                v-stands (into #{}
                                               (keep (fn [[k [sid]]]
                                                       (when (and (= :stands (role k)) (contains? fids (first k)))
                                                         sid)))
                                               base-where)
                                new-fids (into #{} (remove seen) (into fids v-stands))
                                new-lks (into #{} (remove seen-lks) lks)
                                v-frames (select-keys base-frames new-fids)
                                v-where (into {}
                                              (filter (fn [[k [id]]]
                                                        (or (and (= :met (role k)) (= v (first k)) (contains? fids id))
                                                            (and (= :stands (role k)) (contains? new-fids (first k))))))
                                              base-where)
                                v-with (into {}
                                             (keep (fn [[lk ids]]
                                                     (let [ids' (into #{} (filter new-fids) ids)]
                                                       (when (seq ids') [lk ids']))))
                                             (:with base-mem))
                                v-size (frequencies (map (comp role key) v-where))
                                nil-usual (reduce-kv
                                            (fn [u k [_ _ piece]]
                                              (if-not (= :met (role k))
                                                u
                                                (reduce-kv
                                                  (fn [u _ rows]
                                                    (reduce-kv
                                                      (fn [u [look sig] outs]
                                                        (if (or (some? sig) (nil? look))
                                                          u
                                                          (reduce-kv
                                                            (fn [u out cnt]
                                                              (let [cnt (long cnt)
                                                                    u (update-in u [nil (if (= look out) :same :other)] (fnil + 0) cnt)]
                                                                (if (and (map? look) (map? out))
                                                                  (reduce-kv (fn [u2 s pv]
                                                                               (if (contains? look s)
                                                                                 (update-in u2 [[s nil] (if (= (get look s) pv) :same :other)] (fnil + 0) cnt)
                                                                                 u2))
                                                                             u out)
                                                                  u)))
                                                            u outs)))
                                                      u rows))
                                                  u piece)))
                                            {} v-where)
                                v-usual (merge-with (partial merge-with +)
                                          nil-usual
                                          (reduce-kv
                                            (fn [m k val]
                                              (cond
                                                (contains? sigs k) (assoc m k val)
                                                (and (vector? k)
                                                     (or (and (= 2 (count k)) (contains? sigs (second k)))
                                                         (and (= 3 (count k)) (contains? sigs (nth k 2)))))
                                                (assoc m k val)
                                                (and (vector? k) (= 2 (count k)) (= ::place/any (nth k 0)))
                                                (let [sense (nth k 1)
                                                      sub (reduce-kv (fn [sm lv cnt]
                                                                       (if (contains? new-lks [sense lv])
                                                                         (assoc sm lv cnt)
                                                                         sm))
                                                                     {} val)]
                                                  (if (seq sub) (assoc m k sub) m))
                                                (and (vector? k) (= 4 (count k)) (= ::place/by (nth k 0)))
                                                (if (contains? new-lks [(nth k 2) (nth k 3)])
                                                  (assoc m k val)
                                                  m)
                                                :else m))
                                            {}
                                            (:usual base)))]
                            [(into seen new-fids)
                             (into seen-lks new-lks)
                             (assoc acc v {:frames v-frames :where v-where :with v-with :size v-size :usual v-usual})]))
                        [#{} #{} {}]
                        (sort clean-vs))
                      init-mem (assoc (merge (none) (odds (:memory state)) (select-keys (:memory state) [:sense-order])) :next clean-next)
                      init-usual (if leads? (zipmap (mapcat :names rulesets) (repeat {:step 1 :same 1})) {})
                      init (merge nothing
                                  (select-keys state [:senses :looks :outcomes :its-own :given-up :hints :told :ties :next-fit :most :enough :asked :left-out :ways :filed :against :gone :soft])
                                  {:rulesets rulesets
                                   :usual init-usual
                                   :memory init-mem
                                   :before {:memory init-mem :usual init-usual :cost 0.0}
                                   :priced (volatile! {})})
                      res (loop [idx 0 cur init]
                            (if (= idx (count spans))
                              cur
                              (let [[v start end] (nth spans idx)
                                    closed? (< v closed-n)]
                                (cond
                                  (and closed? (contains? clean-vs v))
                                  (let [{:keys [frames where with size usual]} (get splices v)
                                        cur-mem (:memory cur)
                                        mem' (-> cur-mem
                                                 (update :frames merge frames)
                                                 (update :where merge where)
                                                 (update :with (fn [wm]
                                                                 (reduce-kv (fn [m lk ids] (update m lk (fnil into #{}) ids))
                                                                            wm with)))
                                                 (update :size (partial merge-with +) size))
                                        usual' (reduce-kv (fn [u k val]
                                                            (if (or (nil? k)
                                                                    (and (vector? k)
                                                                         (or (= ::place/any (nth k 0 nil))
                                                                             (and (= 2 (count k)) (nil? (nth k 1))))))
                                                              (update u k (fn [m] (merge-with + (or m {}) val)))
                                                              (assoc u k val)))
                                                          (:usual cur) usual)
                                        log-slice (subvec (:log base) start end)
                                        v-cost (double (reduce + 0.0 (map peek log-slice)))
                                        mom-slice (subvec (:moments base) start end)
                                        sh (nth (:shares base) v)
                                        cur' (-> cur
                                                 (assoc :memory mem' :usual usual')
                                                 (update :log into log-slice)
                                                 (update :moments into mom-slice)
                                                 (assoc-in [:shares v] sh)
                                                 (assoc :visit (inc v)
                                                        :here (:here base))
                                                 (update :surprise + v-cost)
                                                 (assoc-in [:before :cost] (+ (double (:cost (:before cur))) v-cost))
                                                 (assoc-in [:before :memory] mem')
                                                 (assoc-in [:before :usual] usual'))]
                                    (if (and most (< (double most) (double (:cost (:before cur')))))
                                      cur'
                                      (recur (inc idx) cur')))

                                  closed?
                                  (let [cur0 (assoc cur :visit v :trail [] :guesses [] :best nil)
                                        cur1 (reduce logged cur0 (subvec log start end))
                                        cur2 (ended cur1)]
                                    (if (and most (< (double most) (double (:cost (:before cur2)))))
                                      cur2
                                      (recur (inc idx) cur2)))

                                  :else
                                  (let [cur0 (assoc cur :visit v :trail [] :guesses [] :best nil)
                                        cur1 (reduce logged cur0 (subvec log start end))]
                                    (recur (inc idx) cur1))))))]
                  (dissoc (if (< (count (:log res)) (count log)) res (doubted res)) :priced))))))))))

(defn- lived-key
  "Exact cache signature for a `lived` replay on `state` with `rulesets` and `leads?`."
  [state rulesets leads?]
  [(:its-own state) rulesets (boolean leads?) (:most state)
   (select-keys (:memory state) [:alike :along :doubts :by-chance :guarded :news])
   (get-in state [:memory :sense-order])
   (get-in state [:asked :guards]) (:ties state) (:filed state) (:against state)
   (:senses state) (:looks state) (:soft state) (count (:log state))])

(defn- lived-cp-key
  "Prefix-checkpoint cache key at moment index `idx` (having closed visits `< visit-n`)."
  [state rulesets leads? idx visit-n]
  (let [ties (:ties state)]
    [(:its-own state) rulesets (boolean leads?) (:most state)
     (select-keys (:memory state) [:alike :along :doubts :by-chance :guarded :news])
     (get-in state [:memory :sense-order])
     (get-in state [:asked :guards])
     (boolean (some #(= :asks (first %)) ties))
     (filterv (fn [[_ a b]] (< (min (long a) (long b)) (long idx))) ties)
     (select-keys (:filed state) (range visit-n))
     (select-keys (:against state) (range visit-n))
     (:senses state) (:looks state) (:soft state) (long idx)]))

(defn- with-pass-through
  "Restores metadata pass-through keys from `state` onto a cached `lived` result `res`."
  [res state]
  (merge res (select-keys state [:given-up :hints :told :next-fit :enough :asked :left-out :ways :gone :replay-cache :changed-moments :incumbents])))

(defn- lived
  "All that was sensed gone through again, had new frames begun with these rulesets
  from the start. Which looks there are, and how much is alike, new and in doubt, is known by now. As long as
  nothing came back, that a signal led on and that all changed on the spot say
  the same. `leads?` is the belief to begin with that it led on. A visit that is
  over never costs less later. So once those cost more than `most` the rest is
  left out, and `:log` is what was gone through. That is no reading of the visit it
  breaks off in, so nothing is asked again of it.
  When `:replay-cache` is present, reuses exact memos and visit-boundary prefix checkpoints;
  when clean provenance-disjoint visits exist, reuses them via `lived-sparse`."
  [{:keys [log replay-cache] :as state} rulesets leads? & [most]]
  (let [passthrough (select-keys state [:replay-cache :changed-moments :incumbents])
        exact-k (when replay-cache (lived-key state rulesets leads?))
        cached (when exact-k (get-in @replay-cache [:exact exact-k]))]
    (cond
      ;; 1. Exact full cache hit (either unlimited or cost-limit does not cut off any visit)
      (and cached (:full? cached)
           (or (nil? most) (<= (double (:cost (:before (:result cached)))) (double most))))
      (with-pass-through (:result cached) state)

      ;; 2. Exact cached break-off at a looser or equal limit (or check saved cutoffs on full hit)
      (and cached most (seq (:cutoffs cached))
           (some (fn [[c]] (< (double most) (double c))) (:cutoffs cached)))
      (let [[_ broken] (first (filter (fn [[c]] (< (double most) (double c))) (:cutoffs cached)))]
        (with-pass-through broken state))

      :else
      (or (when-let [sparse (lived-sparse state rulesets leads? most)]
            (let [out (merge sparse passthrough)
                  full? (= (count (:log sparse)) (count log))]
              (when exact-k
                (vswap! replay-cache assoc-in [:exact exact-k]
                        (if full?
                          {:full? true :result (strip-one sparse) :cutoffs []}
                          {:full? false :cutoffs [[(double (:cost (:before sparse))) (strip-one sparse)]]})))
              out))
          (let [memory (merge (none) (odds (:memory state)) (select-keys (:memory state) [:sense-order]))
                usual (if leads? (zipmap (mapcat :names rulesets) (repeat {:step 1 :same 1})) {})
                n (count log)
                ;; Look for deepest valid visit-boundary prefix checkpoint
                [start-idx start-state cutoffs0]
                (if-not replay-cache
                  [0 (merge nothing
                            (select-keys state [:senses :looks :outcomes :its-own :given-up :hints :told :ties :next-fit :most :enough :asked :left-out :ways :filed :against :gone :soft])
                            {:rulesets rulesets :usual usual :memory memory :before {:memory memory :usual usual :cost 0.0} :priced (volatile! {})})
                   []]
                  (let [cps (:cp @replay-cache)
                        boundaries (loop [i 1 v 1 acc []]
                                     (if (= i n)
                                       acc
                                       (if (nil? (first (nth log i)))
                                         (recur (inc i) (inc v) (conj acc [(inc i) v]))
                                         (recur (inc i) v acc))))
                        hit (loop [bs (rseq boundaries)]
                              (when (seq bs)
                                (let [[next-i vn] (first bs)
                                      ck (lived-cp-key state rulesets leads? next-i vn)
                                      cp (get cps ck)]
                                  (if (and cp (or (nil? most) (<= (double (:cost (:before cp))) (double most))))
                                    [next-i cp]
                                    (recur (rest bs))))))]
                    (if hit
                      [(first hit) (assoc (merge (with-pass-through (second hit) state)
                                                 (select-keys state [:filed :against :ties :gone]))
                                          :priced (volatile! {})) []]
                      [0 (merge nothing
                                (select-keys state [:senses :looks :outcomes :its-own :given-up :hints :told :ties :next-fit :most :enough :asked :left-out :ways :filed :against :gone :soft])
                                {:rulesets rulesets :usual usual :memory memory :before {:memory memory :usual usual :cost 0.0} :priced (volatile! {})})
                       []])))
                [now cutoffs]
                (loop [i (long start-idx) cur start-state cutoffs cutoffs0]
                  (if (= i n)
                    [cur cutoffs]
                    (let [[signal :as entry] (nth log i)
                          nxt (logged cur entry)
                          boundary? (and (pos? i) (nil? signal))
                          b-cost (when boundary? (double (:cost (:before nxt))))
                          cutoffs (if boundary?
                                    (let [broken (strip-one (update nxt :log pop))]
                                      (when replay-cache
                                        (let [ck (lived-cp-key state rulesets leads? (inc i) (long (:visit nxt)))]
                                          (vswap! replay-cache assoc-in [:cp ck] (strip-one nxt))))
                                      (conj cutoffs [b-cost broken]))
                                    cutoffs)]
                      (if (and most boundary? (< (double most) (double b-cost)))
                        [(update nxt :log pop) cutoffs]
                        (recur (inc i) nxt cutoffs)))))
                done (dissoc (if (< (count (:log now)) n) now (doubted now)) :priced)
                full? (= (count (:log done)) n)]
            (when exact-k
              (vswap! replay-cache update-in [:exact exact-k]
                      (fn [prev]
                        (let [all-cuts (vec (distinct (concat (:cutoffs prev) cutoffs)))]
                          (if full?
                            {:full? true :result (strip-one done) :cutoffs all-cuts}
                            {:full? false :cutoffs (if (seq all-cuts) all-cuts [[(double (:cost (:before done))) (strip-one done)]])})))))
            (merge done passthrough))))))

(defn- to-say "What it takes to say some rules, if the signals are those that came, and the looks those that places are known to show." ^double [{:keys [log] :as state} rulesets]
  (double (proposals/price (map topology/says rulesets) (count (distinct (keep first log))) (senses/how-many state))))

(defn- tie-price "What it takes to say which places have to do with each other, by how many are told apart." ^double [{:keys [ties log best] :as state}]
  (if (empty? ties) 0.0 (double (proposals/price-of-ties (count ties) (count (distinct (keep first log))) (count (into #{} (keep #(at-moment state best %)) (range (count log))))))))

(defn- says "What a state says of all that was sensed, and has not from that." [state] (select-keys state [:ties :filed :against :gone]))
(defn- all-of "What was gone through if that is all that was sensed (`lived`), else nil." [{:keys [log]} now] (when (= (count (:log now)) (count log)) now))

(defn- at-this-rate
  "How surprising all was if the rest is as what was gone through, `now`, until that was too dear." ^double [{:keys [log]} {gone :log :as now}]
  (let [all (count log) through (count gone)] (if (= all through) (in-hindsight now) (* (double (:cost (:before now))) (/ (double all) (max 1.0 (double through)))))))

(defn like "What a state says of the senses and of the places that have to do with each other." [{:keys [its-own ties]}] [its-own ties])
(defn way "How a state explains what was sensed: [its-own ties filed]." [{:keys [its-own ties filed]}] [its-own ties filed])
(defn- taken "What a state takes the visits for that are over." [{:keys [shares]}] (mapv first shares))

(defn- parted
  "The first visit that two states take for something else, nil if they take all for the same, or
  do not say the same of the senses and of the ties."
  [a b]
  (when (= (like a) (like b)) (some (fn [[visit is other]] (when (not= is other) visit)) (map vector (range) (taken a) (taken b)))))

(defn- stands-for
  "What it takes to take a visit for what a state does, and how much else it may have been that nobody asked for."
  [{:keys [shares against gone] :as state} visit]
  (let [[is may-be] (shares visit) others (dissoc (merge (gone visit) (against visit)) is) share (fn [readings] (reduce + 0.0 (map #(Math/exp (- (double (get may-be % ##Inf)))) readings)))]
    (cond (not (likeliest? state visit)) [(may-be is) 0]
          (empty? others) [0.0 (dec (count may-be))]
          :else [(- (Math/log (max (double (share [is])) (- 1.0 (double (share (keys others))))))) (count (remove others (keys (dissoc may-be is))))])))

(defn- collect-beside!
  "Populates `out` (volatile vector of `{visit {reading min-nats}}`) for all `states` in `idxs` sharing
  the same `(like state)` and the same readings on visits `< visit`, in O(|idxs| * V)."
  [states out idxs ^long visit]
  (when (next idxs)
    (let [by-r (reduce (fn [m idx]
                         (let [sh (:shares (nth states idx))]
                           (if (> (count sh) visit)
                             (let [r (first (nth sh visit))]
                               (assoc m r (conj (get m r []) idx)))
                             m)))
                       {} idxs)]
      (when (seq by-r)
        (when (next by-r)
          (let [min-by-r (reduce-kv
                           (fn [m r group]
                             (assoc m r (double (reduce (fn [^double mn idx]
                                                          (let [v (double (get (second (nth (:shares (nth states idx)) visit)) r))]
                                                            (if (< v mn) v mn)))
                                                        ##Inf group))))
                           {} by-r)]
            (reduce-kv
              (fn [_ r group]
                (let [others-r (dissoc min-by-r r)]
                  (vswap! out (fn [v] (reduce (fn [v idx] (assoc v idx (assoc (nth v idx) visit others-r))) v group))))
                nil)
              nil by-r)))
        (reduce-kv
          (fn [_ _ group]
            (when (next group) (collect-beside! states out group (inc visit)))
            nil)
          nil by-r)))))

(defn- told-apart
  "Some states that explain what was sensed in other ways, each with what it takes to take the visits
  for what it does, `:apart`, and how much else they may have been that nobody asked for, `:unread`.
  Those that take all the same until some visit share what that may have been: each has its own
  share, and the one with the largest has the share of all that nobody follows as well. What came
  later spoke against what is `:gone`, that is nobody's. So one alone pays nothing, and if all are
  followed they are as likely together as all was. What they take that visit for is told from then on,
  and that it is `:against` what the others do."
  [states]
  (let [sv (vec states)
        n (count sv)]
    (if (<= n 1)
      (mapv (fn [{:keys [shares] :as state}]
              (let [state (assoc state :against {})
                    each (map #(stands-for state %) (range (count shares)))]
                (assoc state :apart (reduce + 0.0 (map first each)) :unread (reduce + 0 (map second each)))))
            sv)
      (let [out (volatile! (vec (repeat n {})))
            by-like (loop [i 0 m {}]
                      (if (= i n)
                        m
                        (let [lk (like (nth sv i))]
                          (recur (inc i) (assoc m lk (conj (get m lk []) i))))))]
        (reduce-kv (fn [_ _ idxs] (collect-beside! sv out idxs 0) nil) nil by-like)
        (let [out-v @out]
          (loop [i 0 res (transient [])]
            (if (= i n)
              (persistent! res)
              (let [{:keys [shares] :as state} (nth sv i)
                    others (nth out-v i)
                    state (reduce (fn [st visit] (assoc-in st [:filed visit] (get-in shares [visit 0])))
                                  (assoc state :against others)
                                  (keys others))
                    each (map #(stands-for state %) (range (count shares)))]
                (recur (inc i)
                       (conj! res (assoc state
                                         :apart (reduce + 0.0 (map first each))
                                         :unread (reduce + 0 (map second each)))))))))))))

(defn in-all
  "How surprising all was by a way to explain it, with what it takes to say which senses are the
  agent's own, which rules there are, which places have to do with each other, what the visits were that are
  over, and what places show."
  ^double [{:keys [told looks apart] :as state}] (+ (in-hindsight state) (double told) (double apart) (double (:cost looks 0.0))))

(defn- each-once "Some states that explain what was sensed, the likeliest first, those that say the same but once." [states]
  (sort-by (juxt in-all (comp count :ties) :ties (comp vec sort :filed)) (told-apart (map (partial apply min-key in-all) (vals (group-by (juxt like taken) states))))))

(defn- spoken-against
  "The states with what they do not take a visit for any more as what came later spoke against it:
  that is what those did that are `dead`, [[like taken] ..], unless another one still does."
  [states dead moment]
  (reduce (fn [states [[its-own ties] taken]]
            (let [dead {:its-own its-own :ties ties :shares (mapv vector taken)} visits (map #(parted % dead) states)
                  still? (fn [visit] (some (fn [[state apart]] (and (= (like state) (like dead)) (or (nil? apart) (< (long visit) (long apart))))) (map vector states visits)))]
              (map (fn [state visit] (if (or (nil? visit) (still? visit)) state (assoc-in state [:gone visit (taken visit)] moment))) states visits)))
          states dead))

(defn- relived
  "Goes through all once more with what is known of how signals lead on and what they do
  elsewhere, and by the `rivals` that say something else of that, [[says as] ..]. Those dearer than `most` tell how `:dear` they are."
  [{:keys [held rulesets told] :as state} most rivals]
  (let [price (to-say state held)]
    (map (fn [[said]] (let [now (assoc (lived (merge state said) rulesets true (when most (- (double most) price))) :held held)] (if (all-of state now) (assoc now :told (+ (double told) price (tie-price now))) (assoc now :dear (+ price (at-this-rate state now)))))) (cons [(says state)] rivals))))

(defn- as-read
  "What the best guess makes of each moment, as `proposals/tied` asks for it. A signal that
  leads the agent to a place should have led it where a step does, if that is known and it does not
  stay where it was. Nobody saw what those did that led it into the dark, or that were given there."
  [{:keys [log best] :as state}]
  (let [at (mapv #(at-moment state best %) (range (count log))) known (set at)]
    (mapv (fn [moment [signal _ seen] place]
            (let [signal (when (and signal place (at (dec (long moment)))) signal) before (when signal (dec (long moment))) signal (when signal (topology/called (peek (piece-at state best before)) signal)) [id own :as was] (when before (at before))
                  to (when signal [id (topology/leads (as-shown (assoc state :known (partial known-at state)) best id {own (some-> (second (senses/as-view state (nth (log before) 2))) hash-set)}) own signal)])]
              (cond-> (zipmap [:signal :at :shows :had] (list* signal place (rest (senses/as-view state seen)))) (and signal (known to) (not= place was) (not= place to)) (assoc :due to))))
          (range) log at)))

(defn- so-many-guesses "How many guesses a way to explain it gets that is so many nats dearer than the best one: as many as it is likely, and at least those that are `:enough`. If all `:ways` are followed each gets all." [{:keys [most enough ways]} behind]
  (let [most (double most)] (long (if (= :all ways) most (max (min most (double enough)) (Math/ceil (* most (min 1.0 (Math/exp (- (double behind)))))))))))

(defn- by-saying
  "All gone through again with the same rules, by so many `guesses`, if this is `said` of it (`says`).
  It begins with what was known in the `memory`. None if it is dearer than `limit`."
  [{:keys [told held rulesets] :as state} memory said guesses & [limit]]
  (some-> (all-of state (lived (merge state said {:memory memory :most guesses}) rulesets true limit)) (as-> now (assoc now :held held :told (+ (- (double told) (tie-price state)) (tie-price now))))))

(defn- roughly
  "The same with no more guesses than are `:enough`. With too few of them the right one is lost early, and
  then all that was sensed seems to be dear, whatever explains it. So it is asked with twice as many as
  long as that is more than a nat dearer than it is."
  [{:keys [most enough] :as state} memory]
  (loop [guesses (min (long most) (max few (long (or enough few))))]
    (let [now (by-saying state memory (says state) guesses)] (if (or (= guesses (long most)) (< (- (in-all now) (in-all state)) 1.0)) (assoc now :enough guesses) (recur (min (* 2 guesses) (long most)))))))

(def ^:private as "What a state says of the senses and the ties, and what it takes the visits for: no two that say the same are asked." (juxt like taken))

(defn- with-found
  "The states found by more guesses, and those found before by fewer that say something else, but what is
  `dead` by more, [[like taken] ..]. A visit may turn out to be something else by more of them, and if that is
  dearer it is no reason to forget what it was."
  [states before & [dead]] (into (vec states) (remove (comp (into (set dead) (map as) states) as)) before))

(defn- at-most "The first of some, all if that is `:all`, and the others." [n some] (if (= :all n) [some []] (split-at n some)))

(defn- sight "How much dearer than the best one another way to explain it may be, if so many are followed." ^double [ways] (if (= :all ways) ##Inf (double far)))

(defn- next-to
  "What is asked for next to a way to explain it, [[says as] ..], but what was `asked?`, and how many
  more there are. Those are the few ties that seem to save most (`proposals/tied`), next to what
  is held, and instead of any of it, as that may only be what goes along with it, and what is held
  without any of it, as it may not pay any more. And it is what else a visit may have been: first
  what is likely and was not asked yet, and then what was found not to be the longest ago."
  [{:keys [its-own ties shares gone asked] :as state} asked?]
  (let [n (:ties asked) [some others] (at-most n (proposals/tied (as-read state) ties)) without (when (not= 0 n) (map (fn [tie] (filterv #(not= tie %) ties)) ties)) said (says state) taken (taken state)
        else (for [[_ _ visit reading] (sort (for [[visit [is may-be]] (map vector (range) shares) [reading nats] (dissoc may-be is)] [(get-in gone [visit reading] -1) nats visit reading])) :let [[is may-be] (shares visit)]] [(-> said (assoc-in [:filed visit] reading) (assoc-in [:against visit] (select-keys may-be [is])) (update-in [:gone visit] dissoc reading)) [[its-own ties] (assoc taken visit reading)]])
        new (partial remove (comp asked? peek))]
    [(concat (new (for [ties (concat without (for [tie some ties (cons ties without)] (vec (sort (conj ties tie)))))] [(assoc said :ties ties) [[its-own ties] taken]])) (first (at-most (:readings asked) (new else)))) {:ties (count others)}]))

(defn- tied
  "The state by each way to say which places have to do with each other, and what the visits were
  that are over, that was asked, the likeliest first. That is what is `next-to` it, and the
  `rivals`, which were followed until now. It goes on from the best one as long as there is a
  better one, and how many were not asked for is told. Each is asked `roughly` to begin with, and then
  by as many guesses as it is likely. All begin with what was known in the `memory` that the state
  itself began with, so none is cheaper only for what was learned since."
  [{:keys [log ways] :as state} memory rivals]
  (let [[more others] (next-to state #{(as state)})]
    (if (and (empty? rivals) (empty? more)) [(update state :left-out merge others)]
        (let [{:keys [enough] :as rough} (roughly state memory) behind (sight ways)
              try-out (fn [[[best :as found] asked dead :as all] [said is]]
                        (if (contains? asked is) all
                            (if-let [now (by-saying state memory said enough (+ (in-hindsight best) (tie-price best) behind))] [(each-once (cons now found)) (conj asked is (as now)) dead] [found (conj asked is) (conj dead is)])))
              [[best :as found] dead others] (loop [[[best] :as all] (reduce try-out [[rough] #{(as rough)} []] rivals) more more others others]
                                               (let [[[now :as found] asked dead :as all] (reduce try-out all more)]
                                                 (if (= (as best) (as now)) [found dead others] (let [[more others] (next-to now asked)] (recur all more others)))))
              ;; roughly asked they are compared with each other
              for-good (fn [rough] (let [guesses (long (so-many-guesses (assoc state :enough enough) (- (in-all rough) (in-all best))))] (cond (= (as rough) (as state)) [state] (<= guesses (long enough)) [rough] :else (with-found [(by-saying state memory (says rough) guesses)] [rough]))))
              ;; two whose ties turn out to say the same are one, unless they read a visit in another way
              once (mapcat (fn [same] (let [{:keys [ties]} (first (sort-by in-all same))] (filter #(= ties (:ties %)) same))) (vals (group-by #(proposals/named (as-read %) (:ties %)) (mapcat for-good found))))]
          (map #(-> % (assoc :enough enough) (update :left-out merge others)) (spoken-against (each-once once) dead (dec (count log))))))))

(defn- valid-incumbent
  "Returns the pre-`again` incumbent for `state` when no moment changed and it already explains
  the full log on the same `lived` scoring scale under the exact same rulesets, sense view,
  ties, readings, and guess cap."
  [{:keys [log incumbents changed-moments] :as state} some now]
  (when (and (seq incumbents) (empty? changed-moments) (seq log))
    (when-let [prev (get incumbents [(like state) (:filed state) (:against state)])]
      (let [rs (into [links-only] some)]
        (when (and (contains? (:left-out prev) :rules)
                   (= (count (:log prev)) (count log))
                   (= (:its-own prev) (:its-own state))
                   (= (set (keys (:senses prev))) (set (keys (:senses state))))
                   (= (mapv :shape (:rulesets prev)) (mapv :shape rs))
                   (= (mapv :shape (:held prev)) (mapv :shape some))
                   (= (long (:most prev)) (long (:most state)))
                   (< (Math/abs (- (double (peek (first (:log prev))))
                                   (double (peek (first (:log now))))))
                      1.0e-4)
                   (let [prev-log (:log prev)
                         now-log (:log now)
                         n (count prev-log)]
                     (loop [i 0 sum-prev 0.0 sum-now 0.0]
                       (if (= i n)
                         (< (Math/abs (- sum-prev sum-now)) 0.05)
                         (let [a (double (peek (nth prev-log i)))
                               b (double (peek (nth now-log i)))]
                           (if (< (Math/abs (- a b)) 0.05)
                             (recur (inc i) (+ sum-prev a) (+ sum-now b))
                             false))))))
          prev)))))

(defn- with-rules
  "What is held so far, [nats state], or all gone through with `some` rules if that costs less.
  What it takes to say one that is `new` is paid by all that was sensed. Those that no frame has
  are not paid for, so all is gone through without them, unless that is what is held. As long as
  all is too dear, [nats nil gone], it is the least dear of that, and how `:dear`.
  Preserves a valid pre-`again` incumbent whenever it is cheaper than or tied with a fresh replay."
  [{:keys [log told] :as state} [most {was :held :as found} gone :as best] some new]
  (let [now (lived state (into [links-only] some) true (when most (- (double most) (to-say state (if new [new] []))))) some-have (filterv (comp (in-use now) :shape) some) shapes (partial map :shape)
        too-dear (fn [nats] (if (or found (<= (double (:dear gone ##Inf)) (double nats))) best [most nil (assoc now :held some :dear nats)]))]
    (cond (< (count (:log now)) (count log)) (too-dear (+ (to-say state some) (at-this-rate state now)))
          (= (shapes some) (shapes some-have))
          (let [say (+ (double (to-say state some-have)) (tie-price now))
                nats (+ (in-hindsight now) say)
                inc (valid-incumbent state some-have now)
                [chosen chosen-nats chosen-say]
                (if inc
                  (let [inc-say (+ (double (to-say state some-have)) (tie-price inc))
                        inc-nats (+ (in-hindsight inc) inc-say)]
                    (if (<= inc-nats (+ nats 1.0e-7))
                      [(merge inc (select-keys state [:senses :looks :soft :next-fit :asked :ways :left-out :replay-cache :changed-moments :incumbents])) inc-nats inc-say]
                      [now nats say]))
                  [now nats say])]
            (if (or (nil? most) (< (double chosen-nats) (- (double most) 1.0e-9)))
              [chosen-nats (assoc chosen :held some-have :told (+ (double told) (double chosen-say)))]
              (too-dear chosen-nats)))
          (and was (= (shapes was) (shapes some-have))) best
          :else (recur state best some-have nil))))

(defn- in-the-light "What was seen, [[signal look nats] ..], without what was not. A signal that was given in the dark led from nowhere that is known." [log]
  (first (reduce (fn [[seen dark?] [signal look nats]] (if look [(conj seen [(when-not dark? signal) look nats]) false] [seen true])) [[] false] log)))

(defn- looks-then "The look that the place showed at each moment as they can be compared (`senses/to-compare`), nil where too little was told." [{:keys [log] :as state}] (senses/to-compare (mapv #(second (senses/as-view state (nth % 2))) log)))

(defn- as-walked
  "What was gone through as `proposals/proposed` asks for it, [walk guesses]: each signal that led somewhere, [signal
  look nats] (`in-the-light`), and where the agent was then by the few likeliest guesses, as far as each is likely, [[share [place ..]] ..]."
  [{:keys [log guesses] :as state}]
  (let [all (mapv (fn [[signal _ _ _ nats] look] [signal look nats]) log (looks-then state))
        moments (filterv #(second (all %)) (range (count all)))
        likely (take few (sort-by :cost guesses))
        by-guess (if (seq likely)
                   (mapv (fn [share guess] [share (mapv #(at-moment state guess %) moments)])
                         (fe/belief (map (comp - :cost) likely)) likely)
                   [[1.0 (mapv #(at-moment state nil %) moments)]])]
    [(in-the-light all) by-guess]))

(defn- searched
  "Goes through all once more, with rules that may hold known from the start, and each
  frame has them or not. What they take to say is paid once, so all that was sensed has
  to make up for it. One set comes after the other, as long as that helps, and what does not
  pay any more is dropped. With these it is asked which places have to do with each other, by
  the `rivals` as well (`tied`). What is dearer than `most` by the rules that were known may have
  others, as what those were known by is another way to explain it. If all that is too dear
  the least of it is told, and how `:dear`."
  [{:keys [log held asked] :as state} most rivals]
  (let [all (count log) n (count (distinct (keep first log))) better (partial with-rules state)
        ;; a frame has them as well if they save less there than was paid for them. So may one thing that is said of them, and the others pay
        as-held? (zero? (long (:rules asked)))
        less (fn [best] (reduce (fn [[_ {:keys [held]} :as best] [shape instead]] (better best (into (filterv #(not= shape (:shape %)) held) instead) nil)) best
                                (for [{:keys [shape] :as known} (when-not as-held? (:held (second best))) instead (cons [] (map vector (proposals/with-less known)))] [shape instead])))
        needed (fn [best] (let [now (less best)] (if (identical? now best) best (recur now))))
        [_ now :as start] (better (when most [most]) held nil)]
    (loop [[_ now gone :as best] (needed (if (or now as-held? (empty? held)) start (better start [] nil)))]
      (let [{:keys [held log dear] :as seen} (or now gone) enough? (fn [{:keys [gain]}] (or now (< (- (double dear) (* (double gain) (/ (double all) (count log)))) (double most))))
            may-hold (when (seq log) (let [[walk guesses] (as-walked seen)] (proposals/proposed walk n held guesses (senses/how-many seen)))) [found others] (split-at (:rules asked) may-hold)
            ;; they may be the rules of one more frame, or what a frame has and more
            [_ better-one least :as next] (reduce (fn [best [others new]] (better best (conj others new) new)) best (for [new (map :rules (filter enough? found)) others (distinct [(filterv #(not (topology/may-replace? new %)) held) held])] [others new]))]
        (cond (nil? better-one) [least]
              (identical? next best) (tied (assoc-in now [:left-out :rules] (+ (count others) (long (:left-out (meta may-hold) 0)))) (:memory state) rivals)
              :else (recur (needed next)))))))

;; ------------------------------------------------------ the ways to explain it all

;; What was sensed may be explained in more than one way. They differ in which senses tell of the
;; agent itself, in which places have to do with each other, and in what a visit was that is over. Nobody
;; says which is right, so each goes on for itself, and counts all that is sensed once.

(defn by-each "The state by each way to explain what was sensed." [{:keys [others] :as state}] (cons (assoc state :others []) others))
(defn- in-each "The state with something that is the same by each way to explain it." [state known] (let [with #(merge % known)] (update (with state) :others (partial mapv with))))

(defn- among
  "The likeliest of some states that explain what was sensed in other ways. The `:others` that are
  not far less likely are kept: the best one of each kind, and those many more `:ways` to take the
  visits that are over. What is known of the rest is what they were `:given-up` for, and what a visit
  was not, `:gone`. So it is of what was `broken-off`, [[like taken] ..]. The share of what there is no
  room for has the likeliest one that parted from it."
  [states & [broken-off]]
  (let [[{:keys [given-up log ways] :as best} :as states] (each-once states) moment (dec (count log)) behind (fn [state] (- (in-all state) (in-all best)))
        [near dead] (split-with #(< (double (behind %)) (sight ways)) states) best-of (fn [states] (update-vals (group-by like states) first)) firsts (best-of near) first? #(= (as %) (as (firsts (like %)))) more (into #{} (map as) (first (at-most ways (remove first? near))))
        kept (filter #(or (first? %) (contains? more (as %))) near) [best & others] (sort-by in-all (told-apart (spoken-against kept (concat (map as dead) broken-off) moment)))]
    (in-each (assoc best :others (mapv #(assoc % :others []) others)) {:given-up (into (reduce dissoc given-up (keys firsts)) (map (fn [[like state]] [like [(behind state) moment]])) (reduce dissoc (best-of dead) (keys firsts)))})))

(defn ways-asked
  "What is known of each way to explain what was sensed that was asked: how much dearer it was than
  the best one, and at which moment, {way [nats moment]}. Of those that are not followed any more
  only which senses are the agent's own and which ties there are is told (`like`)."
  [{:keys [given-up log] :as state}]
  (let [ways (by-each state) nats (map in-all ways) least (double (reduce min nats)) moment (dec (count log))] (into given-up (map (fn [state nats] [(way state) [(- (double nats) least) moment]]) ways nats))))

(defn- views-asked
  "What is known of each way to take the senses for the agent's own, by all ways to explain what was
  sensed that were `asked` (`ways-asked`) and take them so: {own [nats moment]}."
  [asked]
  (update-vals (group-by ffirst asked) (fn [all] (let [all (map val all)] [(- (double (fe/log-sum-exp (map (comp - first) all)))) (reduce max (map second all))]))))

(defn- as-own
  "The state to who takes the senses of a view for the agent's own (`senses/views`): what each
  moment shows then, and nothing gone through yet."
  [{:keys [log its-own] :as state} [told own]]
  (let [state (cond-> (assoc state :its-own own :told told :looks nil)
                (not= own its-own) (-> (update :memory assoc :goes-by {} :by-sharp {} :sense-order [])
                                       (update-in [:before :memory] assoc :goes-by {} :by-sharp {} :sense-order [])))]
    (reduce (fn [state [_ _ seen]] (first (senses/as-view state seen))) state (remove unsensed? log))))

(defn- seen-as
  "The log with what else was seen each time that something was sensed, [{sense look} ..], and
  nothing told of what it cost."
  [log seen]
  (first (reduce (fn [[log [looks & more :as seen]] [signal sensed was brought :as entry]] (if (unsensed? entry) [(conj log [signal {} {} brought]) seen] [(conj log [signal sensed (merge was looks) brought]) more])) [[] seen] log)))

(defn- said-of "The state with its rules that hold with some looks only said of others, that `f` makes out of these." [{:keys [held rulesets] :as state} f]
  (if-not (some topology/guarded? (concat held rulesets)) state
          (let [say (partial mapv #(proposals/with-looks % f))] (assoc state :held (say held) :rulesets (say rulesets)))))

(defn- by-moments
  "The state with its rules said of when it was shown what they ask for, #{moment ..}, and not of which looks that is. Another view of the
  senses has other looks, and so they are called otherwise once all is reconsidered."
  [state]
  (let [then (delay (looks-then state))] (said-of state (fn [looks] (into #{} (filter #(senses/one-of? looks (@then %))) (range (count @then)))))))

(defn- by-looks "The state with such rules said of those looks again that were mostly shown at these moments (`by-moments`)." [state]
  (let [when-shown (delay (dissoc (group-by (looks-then state) (range (count (:log state)))) nil))]
    (said-of state (fn [moments] (into #{} (keep (fn [[look all]] (when (< (count all) (* 2 (count (filter moments all)))) look))) @when-shown)))))

(defn- by-ways
  "Goes through all once more by each way to explain what was sensed, also by some that take
  something else for the agent's own and were given up, or were never asked for (`senses/views`).
  `through` does that for a state and its `rivals`, that only differ in which places have to do with
  each other, and gives those that are not dearer than so much, or how `:dear` they are. Of a view that
  has none that is not, only that is known from then on. What is taken for the agent's own
  by now is gone through for good. All else is asked `roughly` to begin with, and then by as many
  guesses as it is likely. How many views were not asked is told. What rules the state and the `:others`
  hold is said `by-moments`."
  [{:keys [its-own hints memory ways asked log] :as state} through]
  (let [views (senses/views hints (views-asked (ways-asked state)) (into #{} (map :its-own) (by-each state)) (:views asked)) [view & others] (sort-by #(not= its-own (second %)) views) best-of (fn [states] (first (sort-by in-all states)))
        ;; what is followed, told by the first moments that are known now
        followed (group-by first (for [{:keys [its-own ties most] :as state} (sort-by in-all (by-each state)) :let [ties (proposals/named (as-read state) ties)]] [its-own [(assoc (says state) :ties ties) [[its-own ties] (taken state)]] (select-keys state [:held :rulesets]) most]))
        by (fn [state [_ own :as view] some limit]
             (let [now (followed own) known (into {} (map (fn [[_ [_ is] by]] [is by])) (reverse now)) as-likely (into {} (map (fn [[_ [_ is] _ most]] [is most])) now) {:keys [told looks asked enough most] :as state} (as-own state view)
                   all (or (seq (distinct (concat some (map second now)))) [[(says state) (as state)]]) best-ones (set (map first (vals (group-by (comp first peek) all))))
                   limit (when limit (- (double limit) (double told) (double (:cost looks 0.0))))
                   on (fn [state [[said is] & rivals] limit] (through (by-looks (merge state (known is) said)) limit rivals))
                   found (on state (filter best-ones all) limit) best (when-let [found (seq (remove :dear found))] (reduce min (map in-all found)))
                   ;; those that read a visit in another way look for rules of their own, by as many guesses as they are likely by now
                   found (into (vec found) (mapcat (fn [[_ is :as one]] (on (assoc state :most (min (long most) (long (as-likely is enough))) :asked (assoc asked :ties 0 :readings 0)) [one] (or limit (when best (- (+ (double best) (sight ways)) (double told) (double (:cost looks 0.0)))))))) (remove best-ones all)) {states false dear true} (group-by (comp some? :dear) found)]
               [states (when (empty? states) (into {} (map (fn [state] [(like state) [(+ (sight ways) (max 0.0 (- (double (:dear state)) (double limit)))) (dec (count log))]])) dear)) (map as dear)]))
        [found _ off] (by state view nil nil)
        [found given-up off] (if (empty? others) [found {} off]
                                 (let [{:keys [enough] :as rough} (roughly (best-of found) memory)
                                       held-by (comp :held by-moments)
                                       [best tried given-up off] (reduce (fn [[best tried given-up off] view]
                                                                           (let [[states dear more] (by (merge state (says best) {:most enough :enough enough :held (held-by best)}) view nil (+ (in-all best) (sight ways)))]
                                                                             [(best-of (cons best states)) (conj tried [view states]) (into given-up dear) (into off more)]))
                                                                         [rough [] {} (vec off)] others)
                                       for-good (map (fn [[view states]]
                                                       (let [likely (best-of states) guesses (when likely (so-many-guesses (assoc state :enough enough) (- (in-all likely) (in-all best))))]
                                                         (if (< (long enough) (long (or guesses 0))) (let [[found given-up off] (by (assoc state :most guesses :held (held-by likely)) view (map (juxt says as) (sort-by in-all states)) nil)] [(with-found found states off) given-up off]) [states]))) tried)]
                                   [(into found (mapcat first) for-good) given-up (into off (mapcat #(nth % 2 nil)) for-good)]))
        now (among found off) told #(assoc-in % [:left-out :views] (- (long (senses/ways-to-take (count hints))) (count views)))]
    (-> now (in-each {:given-up (into (:given-up now) given-up)}) told (update :others (partial mapv told)))))

(defn- soft-for-log
  "Recomputes sparse `:soft` candidates for a reconsidered `log` against `senses`, nil when none."
  [senses log]
  (not-empty
    (reduce-kv (fn [m idx [_ sensed seen]]
                 (if (empty? sensed)
                   m
                   (let [per-s (reduce-kv (fn [sm s pat]
                                            (if-let [cands (looks/candidates (get senses s) pat (get seen s) far)]
                                              (assoc sm s cands)
                                              sm))
                                          nil sensed)]
                     (cond-> m (seq per-s) (assoc idx per-s)))))
               {} log)))

(defn- again
  "Goes through all once more when there is twice as much: what was taken for one look may be
  two, and what leads back may show by now (`searched`). So may what is the agent's own."
  [{:keys [senses log soft] :as state}]
  (let [incumbents (into {} (map (fn [s] [[(like s) (:filed s) (:against s)] (strip-one s)])) (by-each state))
        state (update (by-moments state) :others (partial mapv by-moments))
        those (filterv (complement unsensed?) log)
        [senses seen] (senses/reconsider senses (mapv second those) (mapv #(nth % 2) those))
        new-log (seen-as log seen)
        new-soft (when (seq soft) (soft-for-log senses new-log))
        changed-moments (into #{}
                              (keep (fn [i]
                                      (when (or (not= (nth (nth log i) 2) (nth (nth new-log i) 2))
                                                (not= (get soft i) (get new-soft i)))
                                        i)))
                              (range (count log)))
        state (-> state
                  (assoc :senses senses :log new-log :next-fit (* 2 (count log))
                         :replay-cache (volatile! {:exact {} :cp {}})
                         :changed-moments changed-moments
                         :incumbents incumbents)
                  (dissoc :soft)
                  (cond-> new-soft (assoc :soft new-soft)))]
    (strip-transient (cond-> state (seq those) (by-ways searched))))) ; nothing to go through if nobody ever sensed anything

(defn- with-senses
  "The state with what comes by some senses for the first time. Those that `shows` tells are
  likely to tell of the place, and those of the `agent` of it, but that is only what is
  believed to begin with. Nothing came by them until now, and by that all is gone through once
  more. It is no reason to look for other rules."
  [{:keys [hints log asked] :as state} shows agent]
  (let [new (remove hints (concat (keys shows) (keys agent))) hints (into hints (map (fn [sense] [sense (if (contains? agent sense) 0.9 0.1)])) new)]
    (cond (empty? new) state
          (every? unsensed? log) (let [views (senses/views hints {} #{} (:views asked)) left-out {:views (- (long (senses/ways-to-take (count hints))) (count views))} [mine & others] (map (fn [[told own]] (assoc state :hints hints :its-own own :told told :left-out left-out)) views)] (assoc mine :others (vec others)))
          :else (let [none (zipmap new (repeat [])) [senses seen] (reduce (fn [[senses seen] _] (let [[senses look] (senses/learn (merge (zipmap new (repeat looks/nothing)) senses) none)] [senses (conj seen look)])) [{} []] (remove unsensed? log))]
                  (strip-transient (by-ways (-> (by-moments state) (update :others (partial mapv by-moments)) (assoc :hints hints :replay-cache (volatile! {:exact {} :cp {}})) (update :senses merge senses) (update :log seen-as seen)) relived))))))

(defn how-likely
  "How likely each way to explain what was sensed is, {way p}. One that is not followed any more is
  as likely as it was when it was asked last. If some ways to take the senses for the agent's own
  never were (`senses/never-asked`) nil has how likely it is any of them."
  [{:keys [hints] :as state}]
  (let [asked (ways-asked state) [open] (senses/never-asked hints (views-asked asked)) nats (cond-> (update-vals asked first) open (assoc nil open))] (zipmap (keys nats) (fe/belief (map - (vals nats))))))

(defn if-never-asked "How likely each sense tells of the agent itself, if that is in a way that was never asked for, {sense p}." [{:keys [hints] :as state}] (second (senses/never-asked hints (views-asked (ways-asked state)))))

;; ------------------------------------------------------------- names for places

(defn- as-reached
  "What all is called (`numbers`), and the way to where the agent is in the dark, if that has no number: from one that has.
  What goes by a look is told by what it did there, as that place may show something else later on."
  [{:keys [guesses trail] :as state} first-at]
  (memoize (fn [k]
             (let [known (first-at k) {:keys [frame at] :as guess} (when k (nth guesses k)) rules (when guess (as-shown state guess frame))]
               (if (or (nil? guess) (known [frame at]) (not (known [frame]))) known
                   (let [on (fn [ways [signal]] (merge (into {} (for [[at [moment way]] ways :let [signal (topology/called (lies guess) signal) to (topology/leads rules at signal)] :when (vector? to)] [to [moment (into way (or (when (topology/guarded? rules) (topology/way-from rules at to)) [signal]))]])) ways))
                         ways (reduce on (into {} (for [at (met state guess frame) :let [moment (known [frame at])] :when moment] [at [moment []]])) (take-last (count (take-while nil? (rseq (:way guess)))) trail))]
                     (assoc known [frame at] (peek (name-of state guess known [frame at] (ways at))))))))))

(defn- uncalled
  "The numbers there are and those that are missing for where a guess has the agent now, or for all places where it
  has it at any time, of a state that is told as `asking`."
  [{:keys [guesses moments log] :as state} k all? cells nums-for & [missing-moments]]
  (let [now (dec (count log))
        {:keys [frame at] :as guess} (when k (nth guesses k))
        dark? (and guess (in-the-dark? guess))
        place [frame at]]
    (cond
      all? (let [ms (if (some? missing-moments) missing-moments (range (inc now)))
                 cells (if (or (empty? ms) (nil? guess) (not-any? #(some? (at-moment state guess %)) ms))
                         cells
                         (let [called0 ((nums-for cells) k)]
                           (first (reduce (fn [[cells called :as so-far] moment]
                                            (let [place (at-moment state guess moment)]
                                              (if (or (nil? place) (called place))
                                                so-far
                                                [(topology/new-cell cells moment) (assoc called place moment)])))
                                          [cells called0] ms))))]
             (if dark? (recur state k false cells nums-for nil) cells))
      (or (nil? guess) (and (not dark?) (some #{now} (topology/all-ids cells)))) cells
      ;; what is filed has its numbers, and what was there before in this visit
      :else
      (let [state (assoc state :cells cells)
            been? (fn [place] (some #(= place (at-moment state guess %)) (range (count moments) now)))]
        (cond
          (or (known-at state place) (been? place) (some #(= place (place-of state guess %)) (keys (:ways cells)))) cells
          dark? (let [way (get ((as-reached state (nums-for cells)) k) place)] (cond-> cells (vector? way) (topology/new-cell nil way)))
          :else (topology/new-cell cells now))))))

(defn- guess-at "A guess of a state by its number, nil if there is none." [{:keys [guesses]} k] (when k (nth guesses k)))

(defn- likely-each
  "How likely each guess of each of the `states` is, for `each`, [[si k] ..], nil where there is no guess."
  [states each]
  (let [state-ps (mapv (fn [{:keys [guesses]}] (when (seq guesses) (fe/belief (map (comp - :cost) guesses)))) states)
        of-each (zipmap (map way states) (fe/belief (map (comp - in-all) states)))
        way-ps (mapv #(double (of-each (way %))) states)]
    (mapv (fn [[si k]] (when k (* (double (nth way-ps si)) (double (nth (nth state-ps si) k))))) each)))

(defn- found-again
  "The numbers as they are once the agent sees where it is, `seen` being [[state guess place how-likely] ..]: where it only was in the
  dark is found by this `moment` from then on, if it is more likely than not that it is there. What is learned now is learned by
  that name, so it means this place whatever is found out later of the way there."
  [cells seen moment]
  (let [in-the-dark (for [[id [_ way]] (:ways cells) :when (seq way)] id)]
    (if (empty? in-the-dark)
      cells
      (let [seen (if (delay? seen) @seen seen)]
        (if (empty? seen)
          cells
          (let [there? (fn [cells id] (< 0.5 (double (reduce + 0.0 (for [[state guess place p] seen :when (= place (place-of (assoc state :cells cells) guess id))] p)))))]
            (reduce (fn [cells id] (cond-> cells (there? cells id) (assoc-in [:ways id] [moment []]))) cells in-the-dark)))))))

(defn- numbered
  "The numbers with one for wherever the agent may be by `each` way to explain it, [[si k] ..], or for all places of the states
  that are `anew-vec`. Those are loose at first."
  [cells states each anew-vec moment]
  (let [given (count (:ids cells))
        nums-cache (volatile! {:cells nil :by-si {}})
        nums-fn (fn [si state c]
                  (let [nc @nums-cache]
                    (if (identical? c (:cells nc))
                      (or (get (:by-si nc) si)
                          (let [nf (numbers (assoc state :cells c))]
                            (vswap! nums-cache assoc-in [:by-si si] nf)
                            nf))
                      (let [nf (numbers (assoc state :cells c))]
                        (vreset! nums-cache {:cells c :by-si {si nf}})
                        nf))))
        id-set0 (set (topology/all-ids cells))
        missing0 (filterv #(not (contains? id-set0 %)) (range (inc (long moment))))
        [cells]
        (reduce (fn [[cells has-now? missing :as acc] [si k]]
                  (let [state (nth states si)
                        all? (nth anew-vec si)
                        g (when k (nth (:guesses state) k))
                        dark? (and g (in-the-dark? g))]
                    (cond
                      (and (not dark?) (or (nil? g) (if all? (empty? missing) has-now?)))
                      acc

                      :else
                      (let [cells' (uncalled state k all? cells #(nums-fn si state %) (when all? missing))]
                        (if (identical? cells' cells)
                          acc
                          (let [ids' (set (topology/all-ids cells'))
                                missing' (if (empty? missing) missing (filterv #(not (contains? ids' %)) missing))]
                            [cells' (or has-now? (contains? ids' moment)) missing']))))))
                [cells (contains? id-set0 moment) missing0]
                each)]
    (-> cells (update :loose into (subvec (:ids cells) given)) (update :ids subvec 0 given))))

(defn- likeliest-names
  "What the place is called where the agent is most likely, by all guesses that call it so, if `each` of them is so likely (`likely-each`)
  and calls the places as `called` says. There are several if they are as likely."
  [states each likely called]
  (let [told (reduce (fn [told [[si k] p called]]
                       (let [{:keys [frame at] :as guess} (guess-at (nth states si) k) name (when guess (called [frame at]))] (cond-> told name (update name (fnil + 0.0) p))))
                     {} (map vector each likely called))
        most (reduce max 0.0 (vals told))]
    (for [[name p] told :when (<= (- (double most) 1.0e-9) (double p))] name)))

(defn- called-for-good
  "The numbers with those `names` settled that were loose. No place that was `seen` is told by a way that something else made up, so
  that is called by this `moment`."
  [cells names seen moment]
  (reduce (fn [cells id]
            (cond (not (some #{id} (:loose cells))) cells
                  (and (neg? (long id)) (seq (if (delay? seen) @seen seen)) (not (some #{moment} (topology/all-ids cells)))) (topology/new-cell cells moment)
                  :else (topology/settled-cell cells id)))
          cells (sort names)))

(defn- with-cells
  "The state with a number for each place where the agent may be, by any way to explain it, those first that have it that the
  agent saw something. If something was filed since it `was` so far, or a visit gone through again, all places are asked, as what
  was one may be two now. What the place is called where the agent is most likely may be learned by, so that number stays.
  Others go once none needs them."
  [was now]
  (let [moment (dec (count (:log now)))
        before-by-way (reduce (fn [m st] (update m (way st) (fnil conj []) st)) {} (by-each was))
        states (mapv asking-cells (by-each now))
        anew-vec (mapv (fn [{:keys [before again visit] :as st}]
                         (not-any? #(and (identical? before (:before %))
                                         (= again (:again %))
                                         (= visit (:visit %)))
                                   (get before-by-way (way st))))
                       states)
        dark? (fn [[si k]] (boolean (some-> (guess-at (nth states si) k) in-the-dark?)))
        each (sort-by dark? (for [si (range (count states))
                                  :let [state (nth states si)]
                                  k (if (seq (:guesses state)) (range (count (:guesses state))) [nil])]
                              [si k]))
        likely (delay (likely-each states each))
        seen (delay (vec (for [[[si k] p] (map vector each @likely)
                               :let [state (nth states si)
                                     guess (guess-at state k)
                                     place (at-moment state guess moment)]
                               :when place]
                           [state guess place p])))
        cells (-> (:cells was) (found-again seen moment) (numbered states each anew-vec moment))]
    (if (empty? (:loose cells)) (in-each now {:cells cells})
        (let [nc (volatile! {})
              nums-of (fn [si]
                        (or (get @nc si)
                            (let [nf (numbers (assoc (nth states si) :cells cells))]
                              (vswap! nc assoc si nf)
                              nf)))
              called (mapv (fn [[si k]] ((nums-of si) k)) each)
              cells (called-for-good cells (likeliest-names states each @likely called) seen moment)]
          (in-each now {:cells (cond-> cells (some true? anew-vec) (topology/without-cells (remove (into #{} (mapcat vals) called) (:loose cells))))})))))

(defn carried
  "How likely each of the senses tells of the agent itself and not of the place where it is. That
  also has what was never asked for (`explanations`)."
  [{:keys [senses] :as state}]
  (let [likely (how-likely state) else (if-never-asked state)]
    (into {} (map (fn [sense] [sense (reduce-kv (fn [sum [own :as way] p] (+ (double sum) (* (double p) (double (cond (nil? way) (else sense) (own sense) 1.0 :else 0.0))))) 0.0 likely)])) (keys senses))))

(defonce ^:private amhb-cache (atom []))

(defn- states-same? [xs ys]
  (and (== (count xs) (count ys))
       (loop [i 0 n (count xs)]
         (if (== i n)
           true
           (if (state-same? (nth xs i) (nth ys i))
             (recur (inc i) n)
             false)))))

(defn- as-may-have-been
  "Each of some ways to explain it once the visit is over, filed, and as many more as are followed by
  what else that may have been, the likeliest first: [[way filed] ..]."
  [[{:keys [ways visit]} :as states]]
  (or (some (fn [[in out]] (when (states-same? states in) out)) @amhb-cache)
      (let [least (double (reduce min (map in-all states))) over (mapv doubted states) filed (mapv as-filed over) may-be #(get-in filed [% :shares visit 1])
            else (for [[k state] (map vector (range) states) [reading nats] (dissoc (may-be k) (get-in filed [k :shares visit 0])) :let [nats (+ (in-all state) (double nats))] :when (< (- nats least) (sight ways))] [nats k reading])
            more (group-by second (first (at-most ways (sort-by first else))))
            res (vec (for [[k state] (map vector (range) states) :let [others (map peek (more k)) is (get-in filed [k :shares visit 0]) all (cons is others)] reading all
                           :let [now (if (= reading is) (filed k) (as-filed (assoc-in (over k) [:filed visit] reading)))]]
                       [state (put-away (cond-> now (seq others) (assoc-in [:against visit] (select-keys (may-be k) (remove #{reading} all)))))]))]
        (swap! amhb-cache (fn [v] (let [v (conj v [states res])] (if (> (count v) 8) (subvec v 1) v))))
        res)))

(defn- gone-back
  "What a step goes on from, and all as it is to be again once the visit is over if nothing is learned
  from that, nil if it is: [state kept]. A visit that was not learned from its beginning is not learned to its
  end either, as nobody could tell how it came to be there."
  [{:keys [kept] :as state} signal learn?]
  (let [state (if signal state (or kept state)) kept (when (or (not learn?) (and signal kept)) (or (:kept state) state))] [(assoc state :kept nil) kept]))

(defn- refused "Why something can not be learned from, nil if it can." [{:keys [signal shows agent outcome] :as transition}]
  (cond (some seq (vals (dissoc transition :signal :shows :agent :outcome))) "Only {:signal s :shows {sense sensed} :agent {sense sensed} :outcome {what value}} can be learned from"
        (some (set (keys shows)) (keys agent)) "A sense tells of the agent or of the place, and not of both at once"
        (and (nil? signal) (seq outcome)) "What came of a signal needs that signal"))

(defn- guards-left-out "On how many more senses together it may depend what comes of a signal than are asked for, those of the agent and other places." [{:keys [its-own ties] :as state}]
  (let [n (+ (count its-own) (count (filter #(= :asks (first %)) ties)))] (- n (long (place/guards-at-most state n)))))

(defn observe-transition
  "Learns from what was sensed after a signal, {:signal s :shows {sense sensed} :agent {sense
  sensed} :outcome {what value}}. Without a signal the agent finds itself somewhere. What is told of
  the `:agent` is what comes by senses that are likely to tell of it. Whether they do is learned
  (`carried`). The `:outcome` is all that the signal brought besides, for each such thing any value.
  That is learned where the signal was given, and if there is nothing to tell of something nothing
  is told by that.

  A sense that tells nothing, that is nil or not named, is missing, and nothing is learned of it. That
  there is nothing is something else, []. If all that tell of places are missing the agent is in the dark:
  it goes on as signals lead there, and that surprises nobody. No row tells of what it did unseen. A visit
  may end like that, and begin like that as well, and as long as nothing was seen of it nothing is known.

  Nothing else learns. Gives the next `:state`, the `:log-likelihood` of what came, by all that
  was known until then, and what is kept of it as `:evidence`: at which `:moment` which looks
  it had. What else comes with it is not left out silently.

  A `budget` may say how many `:guesses` are kept, and by how many more `:ways` than the best one of
  each kind it is followed what the visits were that are over. How many are `:asked` for at a time whenever
  all is gone through again is said for each: of the `:rules` that may hold, of the `:ties` between places that
  may have to do with each other, of other `:readings` of visits that are over, and of the `:views`, which
  senses are the agent's own. On how many senses together what comes of a signal may depend is asked as `:guards`, and that
  is for the state to say, as all is told by it. `:all` is no limit, and if all `:ways` are followed none is ever given up. How many of each were `:left-out` is told, and if
  there were none all were asked, `:all-asked?`. That only tells of what seemed to save something. It
  does not say that nothing else can explain what was sensed.

  If the budget says not to `:learn?` the visit is only followed. It is known as well as ever where the
  agent is and what comes next, but nothing is looked for, there is no `:evidence`, and once the visit is over
  all is as it was before it. What moments of it are the names of is nothing then."
  [{:keys [most asked ways] :as state} {:keys [signal shows agent outcome] :as transition} budget]
  (when-let [why (refused transition)] (throw (ex-info why {:transition transition})))
  (let [[state kept] (gone-back state signal (:learn? budget true)) told (fn [sensed] (into {} (filter (comp some? val)) sensed)) shows (told shows) agent (told agent) sensed (merge shows agent) state (with-senses (in-each (dissoc state :thought) {:asked (merge asked (:asked budget)) :ways (:ways budget ways)}) shows agent)
        [senses seen soft] (if (empty? sensed) [(:senses state) {} nil] (senses/learn-soft (:senses state) sensed far)) [outcomes brought] (senses/numbered (:outcomes state) outcome)
        moment (count (:log state))
        state (if (seq soft) (in-each state {:soft (assoc (or (:soft state) {}) moment soft)}) state)
        ;; a way to explain it has as many guesses as it is likely
        before (let [best (in-all state)] (mapv (fn [state] (assoc state :most (so-many-guesses (assoc state :most (:guesses budget most)) (- (in-all state) best)))) (by-each state)))
        on (if (or signal (nil? (:best state))) (mapv #(vector % %) before) (as-may-have-been before))
        after (told-apart (mapv (fn [[_ state]] (logged (senses/just-learned state senses outcomes) [signal sensed seen brought])) on))
        nats (mapv (fn [[was] {:keys [log looks apart]}] (+ (double (peek (peek log))) (- (double (:cost looks 0.0)) (double (:cost (:looks was) 0.0))) (- (double apart) (double (:apart was))))) on after)
        now (among (if (or kept (< (count (:log (first after))) (long (:next-fit state)))) (map reconsidered after) (by-each (again (assoc (among after) :most (:guesses budget most))))))
        left-out (assoc (:left-out now) :readings (reduce + (map :unread (by-each now)))) deeper (reduce max 0 (map guards-left-out (by-each now))) left-out (cond-> (dissoc left-out :guards) (pos? (long deeper)) (assoc :guards deeper)) now (in-each now {:most most :asked asked :ways ways}) of (fn [some] (not-empty (select-keys seen (keys some))))]
    {:state (assoc (with-cells state now) :kept kept) :left-out left-out :all-asked? (every? zero? (vals left-out))
     :log-likelihood (if (next nats) (let [all (double (fe/log-sum-exp (map (comp - in-all) before))) likely (zipmap (map way before) (map #(- (- (double (in-all %))) all) before))] (double (fe/log-sum-exp (map (fn [[was] nats] (- (double (likely (way was))) (double nats))) on nats)))) (- (double (first nats))))
     :evidence (when-not kept (cond-> {:moment (dec (count (:log now))) :signal signal :shows (or (of shows) {})} (of agent) (assoc :agent (of agent)) (seq outcome) (assoc :outcome outcome)))}))

(defn observe
  "`signal` led to `sensed`. Without a signal the agent finds itself somewhere."
  [state signal sensed]
  (:state (observe-transition state {:signal signal :shows {:look sensed}} {})))
