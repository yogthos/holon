(ns holon.columns.frame-inference
  "Where the agent is, by many guesses at once, and how likely each is. A guess is a way through frames, and
  what it takes for that. How places are called by a guess is told here as well."
  (:require [holon.columns.composition :as composition]
            [holon.columns.frame-memory :as memory :refer [alikes as-there at-each counts-as dest into-filed lays links-only news remembering resolved role row-there rules-of spot
                      standing standing-cost taken-out there which-rules within]]
            [holon.columns.frame-topology :as topology]
            [holon.columns.place-rules :as place]
            [holon.columns.senses :as senses]
            [holon.free-energy :as fe]))

;; -------------------------------------------------------------------- guesses

;; A guess is a way through frames: at which place of which `:frame` the agent is,
;; what each place told in this visit, `:rows` {[frame place] rows}, and the
;; `:pieces` it is cut into, a new one wherever a way led elsewhere: [frame rows
;; shift], with the places as the piece has them, and how it lies in the frame. Where
;; the agent is in the last one is its `:own`. A frame that is new to it is [:new k] after
;; the first piece in it, until it is filed. Its `:way` has the piece and the place of each
;; moment.
;; What usually comes of a signal, `:usual`, is counted by each for itself. Were it
;; told by the best one, that would make itself more likely than the others.

(defn known-at
  "What is filed of a place."
  [{:keys [memory]} [id at]]
  (some->> (get-in memory [:frames id :table at]) (resolved memory)))

(declare numbers met-there)

(defn may-stand
  "What may stand at a place that is known, by all that was known of it before the visit: [[nats rows id] ..] with
  what each does at other places. `names` tells which signals the rules name there (`topology/naming`)."
  [{:keys [before] :as state} names place]
  (let [level (taken-out (:memory before) place)]
    (mapv (fn [[nats id]] [nats (at-each level id) id]) (standing (assoc state :usual (:usual before) :rules names) level nil (place/plain (known-at state place))))))

(defonce ^:private ask-cache (atom []))
(defonce ^:private struct-cache (atom []))

(defn met-signature [{:keys [frames where size]}]
  (let [mf (reduce-kv (fn [v id f] (if (get-in f [:size :met]) (conj v [id f]) v)) [] frames)
        mw (reduce-kv (fn [v k e] (if (= :met (role k)) (conj v [k e]) v)) [] where)]
    [(get size :met 0) mf mw]))

(defn- same-val? [a b] (or (identical? a b) (= a b)))

(defn- mem-odds [memory] (select-keys memory [:alike :along :doubts :by-chance :guarded :news]))

(defn- look-counts
  "Effective look and outcome counts read by `senses/how-many`, `senses/values-known`, `senses/of-place`,
  `senses/several?`, and `place-rules` during `asking`."
  [{:keys [senses looks known-looks outcomes]}]
  [(set (keys senses))
   (if known-looks
     known-looks
     (into (assoc (update-vals senses (comp count :looks)) nil (count (:looks looks)))
           (map (fn [[what {:keys [values]}]] [[::senses/brought what] (count values)]))
           outcomes))])

(defn- same-before? [a b]
  (or (identical? a b)
      (and (some? a) (some? b)
           (= (:usual a) (:usual b))
           (let [ma (:memory a) mb (:memory b)]
             (or (identical? ma mb)
                 (and (identical? (:frames ma) (:frames mb))
                      (identical? (:where ma) (:where mb))
                      (= (mem-odds ma) (mem-odds mb))
                      (= (select-keys ma [:goes-by :by-sharp :sense-order])
                         (select-keys mb [:goes-by :by-sharp :sense-order]))))))))

(defn- ask-hit? [entry state memory lc]
  (and (same-before? (:before state) (:before entry))
       (= (:met-size entry) (get-in memory [:size :met] 0))
       (same-val? (:its-own state) (:its-own entry))
       (= (:look-counts entry) lc)
       (same-val? (:ties state) (:ties entry))
       (same-val? (:asked state) (:asked entry))
       (same-val? (:rulesets state) (:rulesets entry))
       (same-val? (:odds entry) (mem-odds memory))
       (same-val? (:sense-odds entry) (select-keys memory [:goes-by :by-sharp :sense-order]))
       (let [frames (:frames memory)]
         (and (= (count (:met-frames entry))
                 (reduce-kv (fn [^long c _ f] (if (get-in f [:size :met]) (inc c) c)) 0 frames))
              (every? (fn [[id f]] (identical? f (get frames id))) (:met-frames entry))))
       (let [where (:where memory)]
         (and (= (count (:met-where entry))
                 (reduce-kv (fn [^long c k _] (if (= :met (role k)) (inc c) c)) 0 where))
              (every? (fn [[k v]] (identical? v (get where k))) (:met-where entry))))))

(defn- trim-cache! [v ^long cap]
  (when (> (count @v) cap) (vreset! v {})))

(defn- trim-uid-cache!
  "Evicts lookup maps in `usual-id-cache` on overflow while keeping `:next-id` and
  `:ab-next-id` strictly monotonic so previously assigned IDs never collide."
  [v ^long cap]
  (let [c @v]
    (when (or (> (count (:by-u c)) cap)
              (> (count (or (:by-ab c) {})) cap))
      (vreset! v {:last-in nil :last-id nil :refs [] :by-u {} :next-id (long (:next-id c))
                  :ab-last-in nil :ab-last-id nil :ab-refs [] :by-ab {} :ab-next-id (long (or (:ab-next-id c) 0))}))))

(defn- memo-cap
  "Bounded memoization of `f` up to `cap` entries, clearing on overflow to keep heap small."
  [^long cap f]
  (let [c (volatile! {})]
    (fn [& args]
      (let [m @c]
        (if-let [e (find m args)]
          (val e)
          (let [r (apply f args)]
            (vreset! c (assoc (if (>= (count m) cap) {} m) args r))
            r))))))

(defn- trim-ask-caches! [fields]
  (trim-cache! (:l1-priced fields) 4096)
  (trim-cache! (:pgc-cache fields) 4096)
  (trim-cache! (:indep-cache fields) 256)
  (trim-cache! (:dearer-cache fields) 2048)
  (trim-cache! (:in-parts-cache fields) 1024)
  (trim-cache! (:by-news-cache fields) 512)
  (trim-cache! (:shows-cache fields) 512)
  (trim-cache! (:lying-cache fields) 1024)
  (trim-cache! (:lying-there-cache fields) 1024)
  (trim-cache! (:rules-cache fields) 512)
  (trim-cache! (:along-cache fields) 1024)
  (trim-cache! (:way-from-cache fields) 1024)
  (trim-cache! (:to-learn-cache fields) 1024)
  (trim-cache! (:guess-cost-cache fields) 2048)
  (trim-uid-cache! (:usual-id-cache fields) 2048))

(defn- struct-hit? [se state memory bm lc [met-size met-frames met-where]]
  (and (= (:met-size se) met-size)
       (= (:sense-order se) (get memory :sense-order))
       (identical? (:bm-frames se) (:frames bm))
       (identical? (:bm-where se) (:where bm))
       (= (:bm-sense-order se) (get bm :sense-order))
       (= (:its-own se) (:its-own state))
       (= (:ties se) (:ties state))
       (= (:senses-keys se) (first lc))
       (let [frames (:frames memory)]
         (and (= (count (:met-frames se)) (count met-frames))
              (every? (fn [[id f]] (identical? f (get frames id))) (:met-frames se))))
       (let [where (:where memory)]
         (and (= (count (:met-where se)) (count met-where))
              (every? (fn [[k v]] (identical? v (get where k))) (:met-where se))))))

(defn- find-or-build-struct [state memory bm lc [met-size met-frames met-where :as met-sig] [place-order-all agent-order-all]]
  (if-let [s-hit (some #(when (struct-hit? % state memory bm lc met-sig) %) @struct-cache)]
    (let [sf (:sf s-hit)]
      (trim-cache! (:in-parts-cache sf) 1024)
      (trim-cache! (:along-cache sf) 1024)
      (trim-cache! (:way-from-cache sf) 1024)
      sf)
    (let [ipc (volatile! {}) alc (volatile! {}) wfc (volatile! {})
          st0 {:memory memory :senses (:senses state) :its-own (:its-own state) :ties (:ties state)
               :place-order-all place-order-all :agent-order-all agent-order-all
               :place-order-senses (:senses state) :place-order-own (:its-own state)
               :place-order-src (get memory :sense-order) :in-parts-cache ipc}
          kn (memo-cap 512 #(known-at st0 %))
          sr (when (place/alone? st0)
               (into #{} (for [[_ {:keys [size table]}] (:frames bm) :when (:stands size)
                               row (keys (get table spot)) :when (not= ::place/first (second row))] row)))
          sf {:known kn :together (memo-cap 512 #(place/together st0 (kn %)))
              :standing-each (memo-cap 512 (fn [id] (place/by-place (map #(place/together st0 %) (at-each bm id)))))
              :stands-rows sr
              :been (into [] (comp (filter (comp :met :size val)) (map key)) (:frames memory))
              :frame-ats (reduce-kv (fn [m id {:keys [table size]}] (if (:met size) (assoc m id (set (keys table))) m)) {} (:frames memory))
              :in-parts-cache ipc :along-cache alc :way-from-cache wfc}
          sentry {:met-size met-size :met-frames met-frames :met-where met-where
                  :sense-order (get memory :sense-order) :bm-frames (:frames bm) :bm-where (:where bm)
                  :bm-sense-order (get bm :sense-order) :its-own (:its-own state) :ties (:ties state)
                  :senses-keys (first lc) :sf sf}]
      (swap! struct-cache (fn [v] (let [v (conj v sentry)] (if (> (count v) 12) (subvec v 1) v))))
      sf)))

(defn- make-ask-alike [l1-st before-mem ms-fn ps-fn]
  (memo-cap 512 (fn [names usual place rows]
                  (let [st (assoc l1-st :usual usual :rules names)
                        kinds (into #{} (comp (map place/bare) (remove #(= ::place/first (second %)))) (keys (place/parted st rows)))]
                    (when (and (seq kinds)
                               (some (fn [id] (let [each ((:standing-each before-mem) id)] (some #(contains? each %) kinds))) (ps-fn place)))
                      (place/as-others st before-mem (ms-fn names place) rows))))))

(defn- make-ask-nats [l1-st before-mem stand]
  (memo-cap 512 (fn [names usual rows]
                  (cond (empty? rows) 0.0
                        (every? #(= ::place/first (second %)) (keys rows))
                        (standing-cost (assoc l1-st :usual usual :rules names) before-mem nil rows)
                        :else
                        (let [cs (stand names usual rows)
                              best (double (reduce (fn [^double mn e] (min mn (double (first e)))) ##Inf cs))]
                          (- best (Math/log (double (reduce (fn [^double s e] (+ s (Math/exp (- best (double (first e)))))) 0.0 cs)))))))))

(defn- build-ask-fields [state memory bm sf {:keys [priced tog-refs place-order-all agent-order-all]}]
  (let [{:keys [known together standing-each stands-rows been frame-ats in-parts-cache along-cache way-from-cache]} sf
        l1-priced (volatile! {}) pgc-cache (volatile! {}) indep-cache (volatile! {})
        usual-id-cache (volatile! {:last-in nil :last-id nil :refs [] :by-u {} :next-id 0
                                   :ab-last-in nil :ab-last-id nil :ab-refs [] :by-ab {} :ab-next-id 0})
        order-fields {:place-order-all place-order-all :agent-order-all agent-order-all
                      :place-order-senses (:senses state) :place-order-own (:its-own state)
                      :place-order-src (get memory :sense-order) :in-parts-cache in-parts-cache}
        st (merge (assoc state :priced priced :tog-refs tog-refs) order-fields)
        rem (select-keys (remembering st) [:lying :saved :tells])
        before-mem (assoc bm :standing-each standing-each)
        l1-st (assoc (dissoc st :others :guesses :best :moments :log :trail :shares :against :filed :visits :soft)
                     :l1-m0 memory :l1-m1 before-mem :l1-priced l1-priced :pgc-cache pgc-cache
                     :indep-cache indep-cache :usual-id-cache usual-id-cache)
        stand (memo-cap 512 (fn [names usual rows] (standing (assoc l1-st :usual usual :rules names) before-mem nil rows)))
        ms-fn (memo-cap 256 (partial may-stand l1-st))
        ps-fn (memo-cap 256 (fn [place] (keys (alikes before-mem :stands {spot (place/plain (known place))}))))]
    (merge rem order-fields
           {:priced priced :tog-refs tog-refs :before-mem before-mem :stands-rows stands-rows
            :l1-m0 memory :l1-m1 before-mem :l1-priced l1-priced :pgc-cache pgc-cache :indep-cache indep-cache
            :base-to (fn [_ [_ id]] (into-filed memory id)) :stand stand :may-stand ms-fn
            :alike (make-ask-alike l1-st before-mem ms-fn ps-fn) :been been :frame-ats frame-ats
            :known known :together together :has-lying? (boolean (some #(next (:looks %)) (vals (:frames memory))))
            :dearer-cache (volatile! {}) :usual-id-cache usual-id-cache :by-news-cache (volatile! {})
            :shows-cache (volatile! {}) :lying-cache (volatile! {}) :lying-there-cache (volatile! {})
            :lying-shown-cache (volatile! []) :rules-cache (volatile! {}) :along-cache along-cache
            :way-from-cache way-from-cache :prep-asked-cache (volatile! []) :begun-cache (volatile! {})
            :to-learn-cache (volatile! {}) :up-to-now-cache (volatile! nil) :foretold-cache (volatile! nil)
            :guess-cost-cache (volatile! {}) :nats (make-ask-nats l1-st before-mem stand)})))

(defn asking
  "The state for as long as nothing is learned. What is filed of a place is asked
  once, and so is what may stand at places that tell the same, in which frames
  the agent has been, `:been`: it may be led there again, and what all places
  are called, `:first-at`. What was never tried at a known place is told by what stands `:alike` places. What rows cost may be known from the steps before, `:priced`, if
  all is gone through again (`lived`)."
  [{:keys [before memory known priced ephemeral-ask?] :as state}]
  (if known (if ephemeral-ask? (dissoc state :ephemeral-ask?) state)
      (let [state (if ephemeral-ask? (dissoc state :ephemeral-ask?) state)
            lc (look-counts state)]
        (if-let [entry (some #(when (ask-hit? % state memory lc) %) @ask-cache)]
          (let [fields (:fields entry)
                _ (trim-ask-caches! fields)
                st (assoc state :priced (or priced (:priced fields)))]
            (merge st fields {:l1-m0 memory :place-order-senses (:senses state) :place-order-own (:its-own state)
                              :place-order-src (get memory :sense-order)
                              :first-at (numbers (assoc st :known (:known fields)))}))
          (let [[met-size met-frames met-where :as met-sig] (met-signature memory)
                bm (:memory before)
                place-order-all (vec (senses/of-place state))
                agent-order-all (vec (senses/of-agent state))
                sf (find-or-build-struct state memory bm lc met-sig [place-order-all agent-order-all])
                fields (build-ask-fields state memory bm sf
                                         {:priced (or priced (volatile! {}))
                                          :tog-refs (or (:tog-refs state) (volatile! []))
                                          :place-order-all place-order-all :agent-order-all agent-order-all})]
            (when-not ephemeral-ask?
              (let [entry {:before before :met-size met-size :met-frames met-frames :met-where met-where
                           :look-counts lc :its-own (:its-own state) :ties (:ties state) :asked (:asked state)
                           :rulesets (:rulesets state) :odds (mem-odds memory)
                           :sense-odds (select-keys memory [:goes-by :by-sharp :sense-order]) :fields fields}]
                (swap! ask-cache (fn [v] (let [v (conj v entry)] (if (> (count v) 16) (subvec v 1) v))))))
            (merge state fields {:first-at (numbers (assoc state :known (:known fields)))}))))))

(defn asking-cells
  "Minimal `asking` for `with-cells` (`:known`, `:frame-ats`, `:first-at` only), reusing
  `struct-cache` without populating `ask-cache` or allocating step/cost caches."
  [{:keys [memory known] :as state}]
  (if known
    state
    (let [frames (:frames memory)
          where (:where memory)
          met-size (get-in memory [:size :met] 0)
          s-hit (some (fn [se]
                        (when (and (= (:met-size se) met-size)
                                   (= (count (:met-frames se))
                                      (reduce-kv (fn [^long c _ f] (if (get-in f [:size :met]) (inc c) c)) 0 frames))
                                   (every? (fn [[id f]] (identical? f (get frames id))) (:met-frames se))
                                   (= (count (:met-where se))
                                      (reduce-kv (fn [^long c k _] (if (= :met (role k)) (inc c) c)) 0 where))
                                   (every? (fn [[k v]] (identical? v (get where k))) (:met-where se)))
                          se))
                      @struct-cache)
          [kn fa] (if s-hit
                    (let [sf (:sf s-hit)] [(:known sf) (:frame-ats sf)])
                    (let [st0 {:memory memory}]
                      [(memo-cap 512 #(known-at st0 %))
                       (reduce-kv (fn [m id {:keys [table size]}]
                                    (if (:met size) (assoc m id (set (keys table))) m))
                                  {} frames)]))
          st (assoc state :known kn :frame-ats fa)]
      (assoc st :first-at (numbers st)))))

(defn led-to
  "How likely a way leads to a place, by what was `said` when it was taken. If a guess did not
  take it, that is what it takes to say it now."
  [{:keys [memory base-to]} said place]
  (if (and base-to (or (empty? said) (not-any? #(= place (first %)) (keys said))))
    base-to
    (fn [row [_ id :as out]] (or (get said [place (place/led-by row) out]) (into-filed memory id)))))

(defn- guess-cost
  "How surprising it is what a guess has of a place, by what was known before
  the visit. What was filed since is taken from the best guess, which would
  prove itself right. What another frame lying there foretold of a place that is
  new to its frame, `:foretold`, is taken off."
  ^double [{:keys [memory nats alike together guess-cost-cache usual-id-cache base-to] :as state} {:keys [said usual foretold]} [id :as place] rows]
  (let [as-filed (together place)
        no-said? (or (empty? said) (not-any? #(= place (first %)) (keys said)))
        base-c (if (and guess-cost-cache base-to no-said?)
                 (let [uid (if usual-id-cache (place/usual-uid usual-id-cache usual) usual)
                       k [place rows uid]]
                   (if-let [c (get @guess-cost-cache k)]
                     (double c)
                     (let [rules (rules-of state id)
                           counts (place/usual-of state usual rules rows)
                           ck (if as-filed
                                [::gc-c place rows counts]
                                [::gc-nil (place/rules-key rules) rows counts])]
                       (if-let [c2 (get @guess-cost-cache ck)]
                         (do (vswap! guess-cost-cache assoc k c2)
                             (double c2))
                         (let [names (topology/naming rules)
                               c (double (place/place-cost (assoc state :usual usual :rules rules) memory base-to #(nats names counts %) as-filed rows #(alike names counts place %)))]
                           (when (> (count @guess-cost-cache) 4096) (vreset! guess-cost-cache {}))
                           (vswap! guess-cost-cache assoc k c ck c)
                           c)))))
                 (let [rules (rules-of state id) names (topology/naming rules) counts (place/usual-of state usual rules rows)]
                   (double (place/place-cost (assoc state :usual usual :rules rules) memory (led-to state said place) #(nats names counts %) as-filed rows #(alike names counts place %)))))]
    (- base-c (if as-filed 0.0 (double (get foretold place 0.0))))))

(defn- so-far
  "How surprising it is what the guess has of a place, by what is known now. More
  may be known than when it came, and that is no news."
  ^double [state guess place]
  (if-let [rows (get-in guess [:rows place])] (double (guess-cost state guess place rows)) 0.0))

(def few "How many guesses do if it is told where the agent was, or if all is only asked roughly." 4)

(defn- has-out-by-had? [by-had out]
  (boolean (and by-had (reduce-kv (fn [_ _ outs] (if (contains? outs out) (reduced true) false)) false by-had))))

(defn- delta-parts
  "Difference in sum of `cost-fn` over `base-by-row` when adding `parts` (from `in-parts`).
  Every part from `in-parts` has a strictly distinct `(place/bare prow)`."
  (^double [base-by-row cost-fn parts]
   (delta-parts base-by-row cost-fn cost-fn nil parts))
  (^double [base-by-row cost-fn was-cost-fn out-check parts]
   (reduce (fn [^double sum [prow pout]]
             (let [k (place/bare prow)
                   h (nth prow 2 nil)
                   was (get base-by-row k)
                   old-outs (when was (get was h))
                   now (assoc (or was {}) h (assoc (or old-outs {}) pout (inc (long (get old-outs pout 0)))))
                   c-was (if was
                           (double ((if (and out-check (out-check k was)) cost-fn was-cost-fn) k was))
                           0.0)]
               (+ sum (- (double (cost-fn k now)) c-was))))
           0.0 parts)))

(defn- row-enriches-first-looks?
  "True when adding non-`::first` `row` to `rows` could change `frame-memory/first-looks-of`
  (and therefore `alikes`), which happens only when `(first row)` is a map containing a sense
  missing from `rows`'s `[nil ::place/first]` map looks."
  [rows row]
  (let [l (first row)]
    (boolean
      (and (map? l)
           (when-let [firsts (keys (get rows [nil ::place/first]))]
             (when (some map? firsts)
               (reduce-kv (fn [_ s _]
                            (if (some #(and (map? %) (contains? % s)) firsts)
                              false
                              (reduced true)))
                          false l)))))))

(defn- dbs-first-sinfo-fn [{:keys [memory] :as state} table to mem-itbl]
  (let [mem-gb (:goes-by memory)
        sense-info (volatile! {})]
    (fn [s]
      (or (get @sense-info s)
          (let [k [[::place/at s nil] ::place/first]
                known-k (get table k)
                gb (get mem-gb s)
                n (inc (double (senses/how-many state s)))
                w-place (max 1.0e-6 (min (- 1.0 1.0e-6)
                                         (double (get gb nil (if (seq (take-while #(not= % s) (senses/of-place state))) 0.5 0.85)))))
                sp (when known-k (place/sense-part-prep-direct state memory k known-k nil #(place/usually state to k %)))
                info [k known-k gb w-place n sp (place/indep-sense-entry mem-itbl s)]]
            (vswap! sense-info assoc s info)
            info)))))

(defn- dearer-bs-filed-first [{:keys [memory nats usual rules] :as state} {:keys [said]} place row [table bmem foc-of]]
  (let [to (led-to state said place)
        as-known-base (delay (first (place/row-costs state memory to table)))
        alike (:alike memory)
        names (delay (topology/naming rules))
        had-r (nth row 2 nil)
        direct? (not (place/has-now-key? had-r))
        h-plain-0 (not-empty had-r)
        mem-bs (:by-sharp memory)
        same-indep? (and (identical? (:goes-by memory) (:goes-by bmem)) (identical? mem-bs (:by-sharp bmem)))
        get-sinfo (dbs-first-sinfo-fn state table to (place/indep-tbl-for state usual mem-bs))
        out-cache (volatile! {})]
    (fn [out _]
      (if (and (map? out) direct?)
        (if-let [c (get @out-cache out)]
          (double c)
          (let [ord (senses/place-order-of-map state out)
                ord (if (vector? ord) ord (vec ord))
                m (count ord)
                [^double known-c ^double else-acc]
                (loop [i 0 kc 0.0 ec 0.0 prev-v []]
                  (if (== i m)
                    [kc ec]
                    (let [s (nth ord i) v (get out s) v-real (senses/real-look v)
                          [_ _ gb ^double w-place ^double n sp ie] (get-sinfo s)
                          p-indep (place/indep-prob-prevs-entry [ie usual s gb mem-bs n] ord prev-v i v-real)
                          d-else (- (Math/log (+ (* w-place (/ 1.0 n)) (* (- 1.0 w-place) p-indep))))
                          d-known (if sp (double (sp h-plain-0 v p-indep)) d-else)]
                      (recur (inc i) (+ kc d-known) (+ ec d-else) (conj prev-v v-real)))))
                res (place/either alike known-c (if same-indep? else-acc (double (foc-of out))))]
            (vswap! out-cache assoc out res)
            res))
        (let [parts (place/in-parts state row out)
              more {row {out 1}}
              else (if (map? out) (double (foc-of out)) (double (nats @names (place/usual-of state usual rules more) (place/plain more))))]
          (place/either alike (delta-parts {} @as-known-base parts) else))))))

(defn- dbs-unfiled-rel-rows [state rows [look-r sig-r]]
  (cond
    (empty? rows) rows
    (vector? look-r)
    (let [tail (rest look-r)]
      (reduce-kv (fn [m [l s :as r] os] (if (and (vector? l) (= s sig-r) (= (rest l) tail)) (assoc m r os) m)) {} rows))
    (and (map? look-r) (not= ::place/first sig-r)
         (identical? (:senses state) (:place-order-senses state))
         (identical? (:its-own state) (:place-order-own state))
         (== (count look-r) (count (:place-order-all state))))
    (reduce-kv (fn [m [l s :as r] os]
                 (if (and (= s sig-r) (or (not (vector? l)) (= [:stay] l) (= ::place/at (first l)))) (assoc m r os) m))
               {} rows)
    :else rows))

(defn- dbs-unfiled-part-delta [state bmem plain-by-row]
  (let [was-c-cache (volatile! {}) sense-prep-cache (volatile! {}) part-d-cache (volatile! {})]
    (fn ^double [prow pout]
      (let [k (place/bare prow) h (nth prow 2 nil) ck [k h pout]]
        (if-let [d (get @part-d-cache ck)]
          (double d)
          (let [was (get plain-by-row k)
                d (cond
                    (nil? was) (place/part-once-cost state bmem k h pout)
                    (let [lk (first k)] (and (vector? lk) (= ::place/at (first lk))))
                    (let [sp (or (get @sense-prep-cache k)
                                 (let [f (place/sense-part-prep state bmem k was)] (vswap! sense-prep-cache assoc k f) f))]
                      (double (sp h pout)))
                    :else
                    (let [lvl (place/as-sure bmem k)
                          c-was (or (get @was-c-cache k)
                                    (let [c (double (place/guarded-cost state lvl nil was #(place/anywhere state k %)))]
                                      (vswap! was-c-cache assoc k c) c))
                          old-outs (get was h)
                          now (assoc was h (assoc (or old-outs {}) pout (inc (long (get old-outs pout 0)))))]
                      (- (double (place/guarded-cost state lvl nil now #(place/anywhere state k %))) (double c-was))))]
            (vswap! part-d-cache assoc ck d)
            d))))))

(defn- dbs-unfiled-dir-sinfo-fn [state bmem plain-by-row [look-r sig-r had-r] base-at]
  (let [of-first? (nil? look-r)
        bmem-gb (:goes-by bmem)
        bmem-itbl (place/indep-tbl-for state (:usual state) (:by-sharp bmem))
        dir-sinfo (volatile! {})]
    (fn [s]
      (or (get @dir-sinfo s)
          (let [has-s? (and (some? look-r) (contains? look-r s))
                k [[::place/at s (when has-s? (get look-r s))] (if (or of-first? has-s?) sig-r ::place/first)]
                was (get plain-by-row k)
                h-plain (not-empty
                          (if has-s?
                            (let [ak [::place/at s]]
                              (if (and had-r (contains? had-r ak)) (assoc base-at ak (get had-r ak)) (dissoc base-at ak)))
                            base-at))
                gb (get bmem-gb s)
                n (inc (double (senses/how-many state s)))
                w-place (max 1.0e-6 (min (- 1.0 1.0e-6)
                                         (double (get gb nil (if (seq (take-while #(not= % s) (senses/of-place state))) 0.5 0.85)))))
                sp (when was (place/sense-part-prep-direct state bmem k nil was))
                info [k was h-plain gb w-place n sp (place/indep-sense-entry bmem-itbl s)]]
            (vswap! dir-sinfo assoc s info)
            info)))))

(defn- dbs-unfiled-direct-map ^double [state bmem-bs get-dir-sinfo dir-pp-cache ^double s0 plain-out]
  (let [usual (:usual state)
        ord (senses/place-order-of-map state plain-out)
        ord (if (vector? ord) ord (vec ord))
        m (count ord)]
    (loop [i 0 acc s0 prev-v []]
      (if (== i m)
        acc
        (let [s (nth ord i) v (get plain-out s) v-real (senses/real-look v)
              [k _ h-plain gb ^double w-place ^double n sp ie] (get-dir-sinfo s)
              p-indep (place/indep-prob-prevs-entry [ie usual s gb bmem-bs n] ord prev-v i v-real)
              d (if sp
                  (double (sp h-plain v p-indep))
                  (let [pp-k [s v]
                        p-place (double (or (get @dir-pp-cache pp-k)
                                            (let [pp (place/place-once-prob state k v)] (vswap! dir-pp-cache assoc pp-k pp) pp)))]
                    (- (Math/log (+ (* w-place p-place) (* (- 1.0 w-place) p-indep))))))]
          (recur (inc i) (+ acc d) (conj prev-v v-real)))))))

(defn- dbs-unfiled-plain-delta [state bmem plain-by-row [look-r sig-r had-r :as row] part-delta]
  (let [direct-map? (and (not (vector? look-r)) (not (place/has-now-key? had-r)))
        has-stay? (and direct-map? (not (or (nil? sig-r) (= ::place/first sig-r) (place/from? sig-r))))
        base-at (when direct-map?
                  (if (seq look-r) (reduce-kv (fn [m s v] (assoc m [::place/at s] v)) (or had-r {}) look-r) (or had-r {})))
        stay-delta (when has-stay? (delay (part-delta (place/row [:stay] sig-r base-at) :stay)))
        bmem-bs (:by-sharp bmem)
        get-dir-sinfo (when direct-map? (dbs-unfiled-dir-sinfo-fn state bmem plain-by-row row base-at))
        dir-pp-cache (when direct-map? (volatile! {}))
        out-cache (volatile! {})]
    (fn ^double [plain-out]
      (if-let [c (get @out-cache plain-out)]
        (double c)
        (let [res (if (and direct-map? (map? plain-out))
                    (dbs-unfiled-direct-map state bmem-bs get-dir-sinfo dir-pp-cache (if has-stay? (double @stay-delta) 0.0) plain-out)
                    (reduce (fn [^double s [prow pout]] (+ s (double (part-delta prow pout)))) 0.0 (place/in-parts state row plain-out)))]
          (vswap! out-cache assoc plain-out res)
          res)))))

(defn- dearer-bs-unfiled [{:keys [memory] :as state} {:keys [said]} place row rows bmem]
  (let [rel-rows (dbs-unfiled-rel-rows state rows row)
        plain-rows (if (empty? rel-rows) rel-rows (place/plain rel-rows))
        plain-by-row (if (empty? plain-rows) {} (place/together state plain-rows))
        raw-by-row (if (= plain-rows rel-rows) plain-by-row (place/together state rel-rows))
        to (led-to state said place)
        gone-base (delay (memoize (second (place/row-costs state memory to nil))))
        plain-delta (dbs-unfiled-plain-delta state bmem plain-by-row row (dbs-unfiled-part-delta state bmem plain-by-row))]
    (fn [out p]
      (if (place/gone? out)
        (let [parts (place/in-parts state row out)
              state-to (if p (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out))) to)
              gone (if p (second (place/row-costs state memory state-to nil)) @gone-base)]
          (+ (double (plain-delta :out))
             (if p
               (delta-parts raw-by-row gone @gone-base (fn [_ was] (has-out-by-had? was out)) parts)
               (delta-parts raw-by-row gone parts))))
        (double (plain-delta out))))))

(defn- dbs-base-info [state place rows base-usual {:keys [table as-known-base gone-base no-said?]}]
  (let [dc (:dearer-cache state)]
    (cond
      (empty? rows) [{} (when table 0.0) 0.0 nil]
      (and dc no-said?)
      (let [bk [::dbs-base (first place) (when table place) rows base-usual]]
        (or (get @dc bk)
            (let [br (place/together state rows)
                  bp (when table (place/parted state rows))
                  v [br (when table (place/of-all as-known-base br))
                     (if (empty? br) 0.0 (place/of-all gone-base br))
                     (when table (not-empty (place/untried table bp)))]]
              (vswap! dc assoc bk v)
              v)))
      :else
      (let [br (place/together state rows) bp (when table (place/parted state rows))]
        [br (when table (place/of-all as-known-base br))
         (if (empty? br) 0.0 (place/of-all gone-base br))
         (when table (not-empty (place/untried table bp)))]))))

(defn- dbs-ek-keys-for [names by-row each skip-first?]
  (reduce-kv (fn [ks k _]
               (if (and skip-first? (= ::place/first (second k)))
                 ks
                 (if-let [ek (get each k)]
                   (if (place/of-place? k)
                     (let [sense (nth (first k) 1) sig (second k)
                           ak (place/as-usual names sig (when (:with-looks names) (place/row-look k)))]
                       (reduce (fn [ks2 bh]
                                 (reduce-kv (fn [ks3 had _]
                                              (reduce-kv (fn [ks4 as v] (if (place/now? as) (conj ks4 [::place/by sense (peek as) v]) ks4)) ks3 had))
                                            ks2 bh))
                               (conj ks [::place/any sense] [sense sig] ak) ek))
                     (conj ks (place/as-usual names (second k) nil)))
                   ks)))
             #{} by-row))

(defn- dbs-op-usual-diff [names k diff-u]
  (let [sense (nth (first k) 1) sig (second k)
        ak (when (and (some? (nth (first k) 2 nil)) (not= ::place/first sig))
             (place/as-usual names sig (when (:with-looks names) (place/row-look k))))]
    (reduce-kv (fn [m eu-k eu-v]
                 (if (or (= eu-k [::place/any sense]) (= eu-k [sense sig]) (= eu-k ak)
                         (and (vector? eu-k) (= ::place/by (first eu-k)) (= sense (nth eu-k 1))))
                   (assoc m eu-k eu-v) m))
               nil diff-u)))

(defn- dbs-build-part-info [{:keys [bmem names no-wl? same-u? diff-u more-usual st-base st-out caches]} base-by parts]
  (let [{:keys [part-cache new-prep was-cache]} caches]
    (mapv
      (fn [[prow pout]]
        (let [k (place/bare prow) h (nth prow 2 nil) op? (place/of-place? k)
              stay-u (when (and (not same-u?) no-wl? (= [:stay] (first k))) (get more-usual (place/as-usual names (second k) nil)))
              op-u (when (and (not same-u?) op?) (dbs-op-usual-diff names k diff-u))
              ck (cond same-u? [k h pout]
                       (and no-wl? (= [:stay] (first k))) [::stay k h pout stay-u]
                       op? (if (nil? op-u) [k h pout] [::op k h pout op-u]))]
          (or (when ck (get @part-cache ck))
              (let [was (get base-by k)
                    info (cond
                           (and (nil? was) op?)
                           (let [c-now (place/part-once-cost st-out bmem k h pout)]
                             [k nil nil 0.0 c-now c-now h pout true op-u])
                           (and (some? was) op? (or same-u? no-wl?))
                           (let [[^double c-was ev-fn]
                                 (or (get @new-prep k)
                                     (let [p (place/sense-part-prep-total @st-base bmem k nil was #(place/anywhere @st-base k %))]
                                       (vswap! new-prep assoc k p) p))
                                 c-now (double (ev-fn more-usual h pout))]
                             [k was nil c-was c-now (- c-now c-was) h pout true op-u])
                           :else
                           (let [c-was (if was
                                         (or (get @was-cache [:new k])
                                             (let [c (double (place/as-stands @st-base bmem k nil was))] (vswap! was-cache assoc [:new k] c) c))
                                         0.0)
                                 old-outs (when was (get was h))
                                 now (assoc (or was {}) h (assoc (or old-outs {}) pout (inc (long (get old-outs pout 0)))))
                                 c-now (double (place/as-stands st-out bmem k nil now))]
                             [k was now c-was c-now (- c-now (double c-was)) h pout false op-u]))]
                (when ck (vswap! part-cache assoc ck info))
                info))))
      parts)))

(defn- dbs-cand-part-delta [{:keys [bmem names no-wl? same-u? more-usual st-base st-out caches]} id each-id each part-info]
  (let [{:keys [part-cache was-cache as-prep]} caches]
    (reduce (fn [^double s [k was now c-new-was c-new-now d-new h pout op? op-u]]
              (let [ek (get each k)]
                (if (or (empty? ek) (= ::place/first (second k)))
                  (+ s (double d-new))
                  (let [dk (cond same-u? [id k h pout]
                                 (and no-wl? (= [:stay] (first k))) [::stay id k h pout (get more-usual (place/as-usual names (second k) nil))]
                                 op? (if (nil? op-u) [id k h pout] [::op id k h pout op-u]))]
                    (if-let [cached-d (when dk (get @part-cache dk))]
                      (+ s (double cached-d))
                      (let [cw (if was
                                 (double (or (get @was-cache [id k])
                                             (let [c (double (place/as-stands @st-base bmem k ek was c-new-was each-id))]
                                               (vswap! was-cache assoc [id k] c) c)))
                                 0.0)
                            dd (if op?
                                 (let [ap0 (or (get @as-prep [id k])
                                               (let [p (place/as-stands-prep st-out bmem {:row k :each ek :was was :c-new-was (double c-new-was) :each-id each-id :cw-override cw})]
                                                 (vswap! as-prep assoc [id k] p) p))
                                       ap (if (or (= :other-only ap0) (identical? more-usual (:u-prep ap0))
                                                  (every? #(= (get more-usual %) (get (:u-prep ap0) %)) (:ek-keys ap0)))
                                            ap0
                                            (let [pk [id k (select-keys more-usual (:ek-keys ap0))]]
                                              (or (get @as-prep pk)
                                                  (let [p (place/as-stands-prep st-out bmem {:row k :each ek :was was :c-new-was (double c-new-was) :each-id each-id :cw-override cw})]
                                                    (vswap! as-prep assoc pk p) p))))]
                                   (if (= :other-only ap) (double d-new) (double ((:eval ap) more-usual h pout (double c-new-now)))))
                                 (- (double (place/as-stands st-out bmem k ek now c-new-now each-id)) cw))]
                        (when dk (vswap! part-cache assoc dk dd))
                        (+ s dd)))))))
            0.0 part-info)))

(defn- dbs-st-for-usual [state names uid-cache more-usual]
  (let [st (assoc state :usual more-usual :rules names)]
    (if uid-cache (assoc st :usual-uid (place/usual-uid uid-cache more-usual) :usual-uid-for more-usual) st)))

(defn- dbs-make-standing-of [state rows row names bmem {:keys [base-usual inc-standing? base-plain-by-row base-cands base-ek-keys st-base]}]
  (let [usual (:usual state) rules (:rules state) nats (:nats state) uid-cache (:usual-id-cache state)
        no-wl? (not (:with-looks names))
        standing-cache (volatile! {})
        caches {:part-cache (volatile! {}) :new-prep (volatile! {}) :was-cache (volatile! {}) :as-prep (volatile! {})}]
    (fn ^double [plain-out plain-parts]
      (if-let [c (get @standing-cache plain-out)]
        (double c)
        (let [extra-u (place/usual-of-parts usual rules plain-parts)
              diff-u (reduce-kv (fn [m k v] (if (= v (get base-usual k)) m (assoc (or m {}) k v))) nil extra-u)
              same-u? (nil? diff-u)
              more-usual (if same-u? base-usual (merge base-usual diff-u))
              res (if-not (and inc-standing?
                               (or same-u? (let [bek @base-ek-keys] (or (empty? bek) (not-any? #(contains? bek %) (keys diff-u))))))
                    (double (nats names more-usual (place/plain (update-in rows [row plain-out] (fnil inc 0)))))
                    (let [st-out (if same-u? @st-base (dbs-st-for-usual state names uid-cache more-usual))
                          pctx {:bmem bmem :names names :no-wl? no-wl? :same-u? same-u? :diff-u diff-u
                                :more-usual more-usual :st-base st-base :st-out st-out :caches caches}
                          part-info (dbs-build-part-info pctx @base-plain-by-row plain-parts)
                          new-delta (double (reduce (fn [^double s info] (+ s (double (nth info 5)))) 0.0 part-info))
                          cands @base-cands by-id (:standing-each bmem)]
                      (if (and (== 1 (count cands)) (= :new (second (nth cands 0))))
                        (+ (double (first (nth cands 0))) new-delta)
                        (let [costs (mapv (fn [[base-c id]]
                                            (if (= :new id)
                                              (+ (double base-c) new-delta)
                                              (let [each (if by-id (by-id id) (place/by-place (map #(place/together state %) (at-each bmem id))))]
                                                (+ (double base-c) (dbs-cand-part-delta pctx id id each part-info)))))
                                          cands)
                              best (double (reduce min costs))]
                          (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) costs)))))))))]
          (vswap! standing-cache assoc plain-out res)
          res)))))

(defn- dbs-make-ak-part-delta [state memory to table base-by-row as-known-base]
  (let [ak-part-cache (volatile! {}) ak-prep-cache (volatile! {})]
    (fn ^double [prow pout]
      (let [k (place/bare prow) h (nth prow 2 nil) ck [k h pout]]
        (if-let [d (get @ak-part-cache ck)]
          (double d)
          (let [was (get base-by-row k) known-k (get table k)
                d (cond
                    (and (nil? known-k) (nil? was) (place/of-place? k)) (place/part-once-cost state memory k h pout)
                    (place/of-place? k)
                    (let [sp (or (get @ak-prep-cache k)
                                 (let [f (place/sense-part-prep state memory k known-k was #(place/usually state to k %))]
                                   (vswap! ak-prep-cache assoc k f) f))]
                      (double (sp h pout)))
                    :else
                    (let [old-outs (when was (get was h))
                          now (assoc (or was {}) h (assoc (or old-outs {}) pout (inc (long (get old-outs pout 0)))))]
                      (- (double (as-known-base k now)) (if was (double (as-known-base k was)) 0.0))))]
            (vswap! ak-part-cache assoc ck d)
            d))))))

(defn- dbs-make-ms-info [state names place bmem base-untried st-base]
  (delay
    (let [ms ((:may-stand state) names place)
          base-lse (double (fe/log-sum-exp (map (comp - first) ms)))
          bu-plain (when (seq base-untried) (place/plain base-untried))
          bu-by (if (seq bu-plain) (place/by-had bu-plain) {})
          entries (mapv (fn [[nats0 all id]]
                          (let [each (if (empty? all) {} (place/by-place (map #(place/together state %) all)))
                                bc (+ (double nats0)
                                      (if (empty? bu-by) 0.0 (place/of-all #(place/as-stands @st-base bmem %1 (get each %1) %2) bu-by)))]
                            [id each bc]))
                        ms)
          bu-ek-keys (if (empty? bu-by) #{}
                         (reduce (fn [ks [_ each]] (into ks (dbs-ek-keys-for names bu-by each false))) #{} entries))]
      {:base-lse base-lse :bu-by bu-by :entries entries :bu-ek-keys bu-ek-keys
       :caches {:part-cache (volatile! {}) :new-prep (volatile! {}) :was-cache (volatile! {}) :as-prep (volatile! {})}})))

(defn- dbs-untried-nats [{:keys [state names place bmem table base-usual st-base ms-info]} parts new-untried gone? p]
  (let [ask (:alike state)
        extra-u (place/usual-of-parts (:usual state) (:rules state) parts)
        diff-u (reduce-kv (fn [m k v] (if (= v (get base-usual k)) m (assoc (or m {}) k v))) nil extra-u)
        same-u? (nil? diff-u)
        more-usual (if same-u? base-usual (merge base-usual diff-u))]
    (if-not (and (nil? p) (not gone?) ms-info)
      (ask names more-usual place (place/plain new-untried))
      (let [{:keys [base-lse bu-by entries bu-ek-keys caches]} @ms-info]
        (if-not (or same-u? (empty? bu-ek-keys) (not-any? #(contains? bu-ek-keys %) (keys diff-u)))
          (ask names more-usual place (place/plain new-untried))
          (let [new-u-parts (filterv #(not (contains? table (place/bare (first %)))) parts)
                any-match? (some (fn [[_ each]]
                                   (or (some #(contains? each %) (keys bu-by))
                                       (some #(contains? each (place/bare (first %))) new-u-parts)))
                                 entries)]
            (when any-match?
              (let [st-out (if same-u? @st-base (dbs-st-for-usual state names (:usual-id-cache state) more-usual))
                    pctx {:bmem bmem :names names :no-wl? (not (:with-looks names)) :same-u? same-u? :diff-u diff-u
                          :more-usual more-usual :st-base st-base :st-out st-out :caches caches}
                    u-part-info (dbs-build-part-info pctx bu-by new-u-parts)
                    u-new-delta (double (reduce (fn [^double s info] (+ s (double (nth info 5)))) 0.0 u-part-info))
                    costs (mapv (fn [[id each base-c]]
                                  (if (empty? each)
                                    (+ (double base-c) u-new-delta)
                                    (+ (double base-c) (dbs-cand-part-delta pctx id nil each u-part-info))))
                                entries)
                    best (double (reduce min costs))
                    now-lse (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) costs)))))]
                (- (double base-lse) (- now-lse))))))))))

(defn- dbs-known-cost [{:keys [table base-by-row base-known-total base-known-tried base-gone-untried stand-kinds ak-part-delta as-known-base] :as ctx}
                       [as-known gone] [parts new-untried out gone? p]]
  (or (when (and (seq new-untried)
                 (let [sk @stand-kinds]
                   (and (seq sk)
                        (reduce-kv (fn [_ prow _]
                                     (if (and (not= ::place/first (second prow)) (contains? sk (place/bare prow)))
                                       (reduced true) false))
                                   false new-untried))))
        (when-let [u-nats (dbs-untried-nats ctx parts new-untried gone? p)]
          (if (and (nil? p) (not gone?))
            (+ (double @base-known-tried)
               (reduce (fn [^double s [prow pout]] (if (contains? table (place/bare prow)) (+ s (double (ak-part-delta prow pout))) s)) 0.0 parts)
               (double u-nats) (double @base-gone-untried))
            (let [more-by (reduce (fn [m [prow pout]]
                                    (let [k (place/bare prow) h (nth prow 2 nil) was (get m k) old-o (when was (get was h))]
                                      (assoc m k (assoc (or was {}) h (assoc (or old-o {}) pout (inc (long (get old-o pout 0))))))))
                                  base-by-row parts)
                  new-by (place/by-had new-untried)]
              (+ (place/of-all as-known (reduce-kv (fn [m r _] (dissoc m r)) more-by new-by))
                 (double u-nats) (place/of-all gone new-by))))))
      (+ (double base-known-total)
         (if p
           (delta-parts base-by-row as-known as-known-base
                        (fn [k was] (or (has-out-by-had? was out) (has-out-by-had? (get table k) out))) parts)
           (reduce (fn [^double s [prow pout]] (+ s (double (ak-part-delta prow pout)))) 0.0 parts)))))

(defn- dbs-general-standing-ctx [state rows row names bmem base-usual]
  (let [nats (:nats state)
        base-plain (delay (place/plain rows))
        base-plain-by-row (delay (place/together state @base-plain))
        base-cands (delay (if-let [st-fn (:stand state)]
                            (st-fn names base-usual @base-plain)
                            (standing (assoc state :usual base-usual :rules names) bmem nil @base-plain)))
        base-ek-keys (delay (if (every? #(= ::place/first (second %)) (keys rows)) #{}
                                (let [bpr @base-plain-by-row by-id (:standing-each bmem)]
                                  (reduce (fn [ks [_ id]]
                                            (if (= :new id) ks
                                                (into ks (dbs-ek-keys-for names bpr (if by-id (by-id id) (place/by-place (map #(place/together state %) (at-each bmem id)))) true))))
                                          #{} @base-cands))))
        base-standing-cost (delay (cond (empty? rows) 0.0
                                        (every? #(= ::place/first (second %)) (keys @base-plain)) (double (nats names base-usual @base-plain))
                                        :else (let [cs (mapv first @base-cands) best (double (reduce min cs))]
                                                (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) cs))))))))
        st-base (delay (dbs-st-for-usual state names (:usual-id-cache state) base-usual))
        inc-standing? (and (seq rows) (not= ::place/first (second row)) (not (place/several? row)) (not (row-enriches-first-looks? rows row)))]
    {:st-base st-base :base-standing-cost base-standing-cost
     :standing-of (dbs-make-standing-of state rows row names bmem
                                        {:base-usual base-usual :inc-standing? inc-standing? :base-plain-by-row base-plain-by-row
                                         :base-cands base-cands :base-ek-keys base-ek-keys :st-base st-base})}))

(defn- dearer-bs-general [{:keys [memory usual rules] ask :alike :as state} {:keys [said]} place row [rows table bmem]]
  (let [names (topology/naming rules) to (led-to state said place)
        no-said? (or (empty? said) (not-any? #(= place (first %)) (keys said)))
        [as-known-base gone-base] (mapv memoize (place/row-costs state memory to table))
        base-usual (if (empty? rows) {} (place/usual-of state usual rules rows))
        [base-by-row base-known-total base-gone-total base-untried]
        (dbs-base-info state place rows base-usual {:table table :as-known-base as-known-base :gone-base gone-base :no-said? no-said?})
        {:keys [st-base base-standing-cost standing-of]} (dbs-general-standing-ctx state rows row names bmem base-usual)
        standing-out (delay (standing-of :out (place/in-parts state row :out)))
        kctx {:state state :names names :place place :bmem bmem :table table :base-usual base-usual :st-base st-base
              :base-by-row base-by-row :base-known-total base-known-total :as-known-base as-known-base
              :ak-part-delta (dbs-make-ak-part-delta state memory to table base-by-row as-known-base)
              :base-known-tried (when table (delay (place/of-all as-known-base (reduce-kv (fn [m r v] (if (contains? table r) (assoc m r v) m)) {} base-by-row))))
              :base-gone-untried (when table (delay (if (empty? base-untried) 0.0 (place/of-all gone-base (place/by-had base-untried)))))
              :stand-kinds (when table (delay (let [by-id (:standing-each bmem) kn ((:known state) place)]
                                                (reduce (fn [s id] (into s (keys (if by-id (by-id id) (place/by-place (map #(place/together state %) (at-each bmem id)))))))
                                                        #{} (keys (alikes bmem :stands {spot (place/plain kn)}))))))
              :ms-info (when (and table (:may-stand state) (not (place/several? row)))
                         (dbs-make-ms-info state names place bmem base-untried st-base))}
        without (delay (let [else (+ (double @base-standing-cost) (double base-gone-total))]
                         (if (nil? table) else
                             (let [u-nats (when (seq base-untried) (ask names base-usual place (place/plain base-untried)))
                                   known-c (if u-nats
                                             (let [new-by (place/by-had base-untried)]
                                               (+ (place/of-all as-known-base (reduce-kv (fn [m r _] (dissoc m r)) base-by-row new-by))
                                                  (double u-nats) (place/of-all gone-base new-by)))
                                             (double base-known-total))]
                               (place/either (:alike memory) (double known-c) else)))))]
    (fn [out p]
      (let [parts (place/in-parts state row out) gone? (place/gone? out)
            state-to (if p (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out))) to)
            [as-known gone] (if p (place/row-costs state memory state-to table) [as-known-base gone-base])
            gone-total (if-not gone? base-gone-total
                               (+ (double base-gone-total)
                                  (if p (delta-parts base-by-row gone gone-base (fn [_ was] (has-out-by-had? was out)) parts)
                                      (delta-parts base-by-row gone-base parts))))
            else (+ (if gone? (double @standing-out) (double (standing-of out parts))) (double gone-total))
            with (if (nil? table) else
                     (let [new-untried (reduce (fn [u [prow pout]] (if (contains? table (place/bare prow)) u (update-in (or u {}) [prow pout] (fnil inc 0))))
                                               base-untried parts)]
                       (place/either (:alike memory) (double (dbs-known-cost kctx [as-known gone] [parts new-untried out gone? p])) else)))]
        (- (double with) (double @without))))))

(defn- dearer-by-senses
  "The same (`dearer`) if several senses tell what the place shows. What comes is told in parts then, and which these are is told by it."
  [{:keys [before nats together usual rules] :as state} guess place row]
  (let [rows (get-in guess [:rows place] {}) table (together place)
        before-mem (:memory before) bmem (or (:before-mem state) before-mem)
        dc (:dearer-cache state) uid-cache (:usual-id-cache state)
        foc-uid (when (and dc uid-cache (identical? bmem (:l1-m1 state))) (place/any-by-uid uid-cache (:usual state)))
        foc-of (fn ^double [out]
                 (if (some? foc-uid)
                   (let [fk [::foc foc-uid out]]
                     (if-let [c (get @dc fk)] (double c)
                         (let [c (place/first-only-cost state bmem out)] (vswap! dc assoc fk c) c)))
                   (place/first-only-cost state bmem out)))]
    (cond
      (and (nil? table) (empty? rows) (= ::place/first (second row)))
      (fn [out _]
        (if (map? out) (foc-of out)
            (let [more {row {out 1}}] (double (nats (topology/naming rules) (place/usual-of state usual rules more) (place/plain more))))))

      (and table (empty? rows) (= ::place/first (second row)))
      (dearer-bs-filed-first state guess place row [table bmem foc-of])

      (and (nil? table)
           (or (empty? (:frames before-mem))
               (and (not= ::place/first (second row))
                    (not (row-enriches-first-looks? rows row))
                    (empty? (alikes before-mem :stands {spot (place/plain rows)})))))
      (dearer-bs-unfiled state guess place row rows bmem)

      :else
      (dearer-bs-general state guess place row [rows table bmem]))))

(defn- ds-to-plain [os]
  (if (place/some-gone? os)
    (reduce-kv (fn [m o n] (update m (if (place/gone? o) :out o) (fnil + 0) n)) {} os)
    os))

(defn- dearer-single-unfiled [{:keys [memory] :as state} {:keys [said]} place row [names before-mem usual-base rows outs]]
  (let [uid-cache (:usual-id-cache state)
        st-u (if (empty? (:goes-by before-mem)) (assoc state :rules names)
                 (dbs-st-for-usual state names uid-cache usual-base))
        kind (place/bare row) alone? (place/alone? state) hkey (nth row 2 nil)
        to (led-to state said place)
        [_ gone-base] (place/row-costs state memory to nil)
        alike (if alone? (get rows kind) (place/together-for state rows kind))
        all-raw (if alone? identity #(cond-> (or alike {}) (seq %) (assoc hkey %)))
        plain-outs (ds-to-plain outs)
        plain-alike (when (and (not alone?) alike) (update-vals alike ds-to-plain))
        single-had? (and (or alone? (empty? plain-alike) (and (== 1 (count plain-alike)) (contains? plain-alike hkey)))
                         (or (empty? (:goes-by before-mem)) (not (place/of-agent? row))))
        plain-delta-fn
        (if single-had?
          (let [plain-post (delay (place/posterior-doubts (place/as-sure before-mem kind) plain-outs #(place/anywhere st-u kind %)))]
            (fn ^double [po]
              (if (empty? plain-outs) (- (Math/log (place/anywhere st-u kind po)))
                  (place/once-cost-posterior @plain-post (double (get plain-outs po 0)) (place/anywhere st-u kind po)))))
          (let [all-plain #(cond-> (or plain-alike {}) (seq %) (assoc hkey %))
                plain-cost (fn ^double [po] (let [bh (all-plain po)] (if (empty? bh) 0.0 (double (place/as-stands st-u before-mem kind nil bh)))))
                base-plain-c (plain-cost plain-outs)]
            (fn ^double [po] (- (plain-cost (update plain-outs po (fnil inc 0))) base-plain-c))))
        base-gone-c (double (gone-base kind (all-raw outs)))
        plain-out-d (delay (double (plain-delta-fn :out)))]
    (fn [out p]
      (let [gone? (place/gone? out)
            pd (if gone? (double @plain-out-d) (double (plain-delta-fn out)))
            gd (if-not gone? 0.0
                       (let [gone (if p (second (place/row-costs state memory (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out))) nil)) gone-base)]
                         (- (double (gone kind (all-raw (update outs out (fnil inc 0))))) base-gone-c)))]
        (+ pd gd)))))

(defn- dearer-single-filed-first [{:keys [memory dearer-cache] :as state} {:keys [said]} place row [names before-mem usual-base rows table]]
  (let [f-outs (get rows [nil ::place/first]) f-look (key (first f-outs))
        n-looks (senses/how-many state) open (/ 1.0 (inc (double n-looks)))
        base-standing-cost (- (Math/log open)) alike (:alike memory)
        known-first (get table [nil ::place/first])
        told (if dearer-cache
               (let [ak [::ff-told place f-look n-looks]]
                 (if-let [c (get @dearer-cache ak)] (double c)
                     (let [c (place/run-cost memory known-first f-outs (constantly open))] (vswap! dearer-cache assoc ak c) c)))
               (place/run-cost memory known-first f-outs (constantly open)))
        without (place/either alike told base-standing-cost)
        st-u (if (empty? (:goes-by before-mem)) (assoc state :rules names) (assoc state :usual usual-base :rules names))
        to (led-to state said place) kind (place/bare row) known-k (get table kind)
        ak-post (when known-k (delay (place/posterior-doubts (place/as-sure memory kind) known-k nil #(place/usually state to kind %))))
        d-new-out (delay (- (Math/log (place/anywhere st-u kind :out))))]
    (fn [out p]
      (let [gone? (place/gone? out)
            d-new (if gone? (double @d-new-out) (- (Math/log (place/anywhere st-u kind out))))
            wp (when gone? (place/way-with state kind out (if (vector? out) (double (or p (to kind out))) 1.0)))
            else (+ base-standing-cost d-new (if gone? (- (Math/log (double wp))) 0.0))
            akc (cond
                  (nil? known-k) (- (Math/log (if gone? (* (place/anywhere state kind out) (double wp)) (place/anywhere state kind out))))
                  (or (nil? p) (not gone?) (not (contains? known-k out)))
                  (let [u-p (if gone? (* (place/anywhere state kind out) (double wp)) (place/anywhere state kind out))]
                    (place/once-cost-posterior @ak-post (double (get known-k out 0)) u-p))
                  :else
                  (let [to' (fn [r to-out] (if (= out to-out) p (to r to-out)))]
                    (place/run-cost (place/as-sure memory kind) known-k {out 1} #(place/usually state to' kind %))))]
        (- (place/either alike (+ told akc) else) without)))))

(defn- ds-standing-cands-cost ^double [state st-u before-mem kind {:keys [was-plain-bh was-c-new was-c-by-id base-cands]} [now-plain-bh ^double d-new ^double c-new-now]]
  (let [by-id (:standing-each before-mem)
        costs (mapv (fn [[base-c id]]
                      (if (= :new id)
                        (+ (double base-c) d-new)
                        (let [each (if by-id (by-id id) (place/by-place (map #(place/together state %) (at-each before-mem id))))
                              ek (get each kind)]
                          (if (empty? ek)
                            (+ (double base-c) d-new)
                            (let [cw (if (empty? was-plain-bh) 0.0
                                         (or (get @was-c-by-id id)
                                             (let [c (double (place/as-stands st-u before-mem kind ek was-plain-bh @was-c-new id))]
                                               (vswap! was-c-by-id assoc id c) c)))
                                  cn (double (place/as-stands st-u before-mem kind ek now-plain-bh c-new-now id))]
                              (+ (double base-c) (- cn (double cw))))))))
                    @base-cands)
        best (double (reduce min costs))]
    (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) costs)))))))

(defn- ds-make-standing-for [state names before-mem {:keys [row rows others outs kind alone? hkey alike usual-base table]}]
  (let [inc-standing? (and (not= ::place/first (second row)) (not (place/several? row)))
        kind-in-stands? (and (or (nil? (:stands-rows state)) (contains? (:stands-rows state) kind))
                             (or (not (and (nil? table) inc-standing? alone?))
                                 (let [by-id (:standing-each before-mem)]
                                   (if-not by-id true
                                           (boolean (some (fn [id] (seq (get (by-id id) kind))) (keys (alikes before-mem :stands {spot rows}))))))))
        base-plain (delay (place/plain rows))
        base-cands (delay (if-let [st-fn (:stand state)]
                            (st-fn names usual-base @base-plain)
                            (standing (assoc state :usual usual-base :rules names) before-mem nil @base-plain)))
        base-standing-cost (delay (cond (and (nil? table) inc-standing? (not kind-in-stands?)) 0.0
                                        (not inc-standing?) (double ((:nats state) names usual-base @base-plain))
                                        (empty? rows) 0.0
                                        (every? #(= ::place/first (second %)) (keys @base-plain)) (double ((:nats state) names usual-base @base-plain))
                                        :else (let [cs (mapv first @base-cands) best (double (reduce min cs))]
                                                (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double %))) cs))))))))
        st-u (if (empty? (:goes-by before-mem)) (assoc state :rules names) (dbs-st-for-usual state names (:usual-id-cache state) usual-base))
        plain-outs (when inc-standing? (ds-to-plain outs))
        plain-alike (when (and inc-standing? (not alone?) alike) (update-vals alike ds-to-plain))
        all-plain (if alone? identity #(cond-> (or plain-alike {}) (seq %) (assoc hkey %)))
        was-plain-bh (when inc-standing? (all-plain plain-outs))
        was-c-new (delay (if (empty? was-plain-bh) 0.0 (double (place/as-stands st-u before-mem kind nil was-plain-bh))))
        fast-d-new? (and inc-standing? alone? (empty? (:goes-by before-mem)))
        plain-post (when fast-d-new? (delay (when (seq plain-outs) (place/posterior-doubts (place/as-sure before-mem kind) plain-outs #(place/anywhere st-u kind %)))))
        cands-ctx {:was-plain-bh was-plain-bh :was-c-new was-c-new :was-c-by-id (volatile! {}) :base-cands base-cands}
        calc (fn ^double [plain-out]
               (if-not inc-standing?
                 (double ((:nats state) names usual-base (place/plain (assoc others row (update outs plain-out (fnil inc 0))))))
                 (let [d-new (if fast-d-new?
                               (if (empty? plain-outs) (- (Math/log (place/anywhere st-u kind plain-out)))
                                   (place/once-cost-posterior @plain-post (double (get plain-outs plain-out 0)) (place/anywhere st-u kind plain-out)))
                               (- (double (place/as-stands st-u before-mem kind nil (all-plain (update plain-outs plain-out (fnil inc 0))))) (double @was-c-new)))]
                   (if-not kind-in-stands?
                     (+ (double @base-standing-cost) d-new)
                     (let [now-bh (all-plain (update plain-outs plain-out (fnil inc 0)))]
                       (ds-standing-cands-cost state st-u before-mem kind cands-ctx [now-bh d-new (+ (double @was-c-new) d-new)]))))))
        sf-out (volatile! nil) sf-map (volatile! nil)]
    [base-standing-cost
     (fn ^double [plain-out]
       (if (identical? :out plain-out)
         (if-let [c @sf-out] (double c) (let [c (calc :out)] (vreset! sf-out c) c))
         (let [m @sf-map]
           (if-let [e (when m (find m plain-out))] (double (val e))
               (let [c (calc plain-out)] (vreset! sf-map (assoc (or m {}) plain-out c)) c)))))]))

(defn- ds-eval-known [{:keys [state memory table names usual-base place row others outs kind alone? all to by as-known-base
                              untried? row-u-possible? base-u-nats u-nats-for kept-untried told-eff base-ak-row-c known-k ak-post]}
                      [out p gone? said-p to' ^double gc ^double else]]
  (let [un (when (and untried? row-u-possible?) (u-nats-for (if gone? :out out)))]
    (cond
      (and p (vector? out) (some? (nth out 2 nil))
           (or (some? un) (and untried? (not row-u-possible?) (some? base-u-nats))))
      (let [rows' (assoc others row (update outs out (fnil inc 0)))]
        (place/either (:alike memory) ((place/as-it-is state memory to' #((:alike state) names usual-base place %) table) rows') else))

      (some? un)
      (let [[kt kl] @kept-untried]
        (place/either (:alike memory) (+ (double kt) (double un) (double kl) gc) else))

      :else
      (let [akc (if (and alone? (or (nil? p) (not gone?) (some? said-p)
                                    (and (not (contains? known-k out)) (not (contains? outs out)))))
                  (let [u-p (if gone?
                              (* (place/anywhere state kind out)
                                 (if (vector? out)
                                   (place/way-with state kind out (double (or said-p (if p p (to kind out)))))
                                   (place/way-with state kind out 1.0)))
                              (place/anywhere state kind out))]
                    (+ (double base-ak-row-c) (place/once-cost-posterior @ak-post (+ (double (get known-k out 0)) (double (get outs out 0))) u-p)))
                  (double ((if p (first (by to')) as-known-base) kind (all (update outs out (fnil inc 0))))))]
        (place/either (:alike memory) (+ (double told-eff) akc) else)))))

(defn- ds-general-untried-ctx [{ask :alike :as state} place [names before-mem usual-base table] [row rows others outs kind] [by-row as-known-base gone-base told]]
  (let [row-untried? (and table (not (contains? table kind)))
        new-base (when table (not-empty (place/untried table (place/parted state rows))))
        no-stands-k? (or (empty? (:frames before-mem)) (and (some? (:stands-rows state)) (not (contains? (:stands-rows state) kind))))
        row-u-possible? (and row-untried? (or (seq new-base) (not no-stands-k?)))
        untried? (boolean (and table (or row-u-possible? new-base)))
        new-base-others (when (and untried? row-u-possible?) (place/untried table (place/parted state others)))
        base-u-nats (when (seq new-base) (ask names usual-base place (place/plain new-base)))
        told-eff (if (and untried? (not row-u-possible?) base-u-nats)
                   (let [new-by (place/together state new-base)]
                     (+ (double (place/of-all as-known-base (reduce-kv (fn [m r _] (dissoc m r)) (dissoc by-row kind) new-by)))
                        (double base-u-nats) (double (place/of-all gone-base new-by))))
                   told)
        u-nats-cache (when (and untried? row-u-possible?) (volatile! {}))]
    {:untried? untried? :row-u-possible? row-u-possible? :base-u-nats base-u-nats :told-eff told-eff
     :u-nats-for (when u-nats-cache
                   (fn [plain-out]
                     (if-let [e (find @u-nats-cache plain-out)] (val e)
                         (let [v (ask names usual-base place (place/plain (assoc new-base-others row (update outs plain-out (fnil inc 0)))))]
                           (vswap! u-nats-cache assoc plain-out v) v))))
     :kept-untried (when u-nats-cache
                     (delay (let [new-by-o (place/together state new-base-others)]
                              [(double (place/of-all as-known-base (reduce-kv (fn [m r _] (dissoc m r)) (dissoc by-row kind) new-by-o)))
                               (double (place/of-all gone-base (dissoc new-by-o kind)))])))}))

(defn- dearer-single-general [{:keys [memory dearer-cache] :as state} {:keys [said usual]} [id :as place] row [names before-mem usual-base rows others outs table no-said?]]
  (let [kind (place/bare row) alone? (place/alone? state) hkey (nth row 2 nil)
        by (fn [to] (place/row-costs state memory to table)) to (led-to state said place)
        [as-known-base gone-base] (by to)
        base-info (when (and dearer-cache no-said?)
                    (let [bk [::ds-base id (when table place) rows (when table (if (contains? rows row) usual-base (place/usual-of (assoc state :usual usual :rules names) usual names rows)))]]
                      (or (get @dearer-cache bk)
                          (let [br (place/together state rows)
                                v [br (when table (place/of-all as-known-base br)) (when table (place/of-all gone-base br))]]
                            (vswap! dearer-cache assoc bk v) v))))
        by-row (if base-info (nth base-info 0) (place/together state rows))
        alike (get by-row kind) all (if alone? identity #(cond-> (or alike {}) (seq %) (assoc hkey %)))
        base-gone-row-c (double (gone-base kind (all outs)))
        base-ak-row-c (when table (double (as-known-base kind (all outs))))
        told (cond (nil? table) 0.0 (and base-info (not (contains? by-row kind))) (double (nth base-info 1)) :else (double (place/of-all as-known-base (dissoc by-row kind))))
        led (cond (nil? table) 0.0 (and base-info (not (contains? by-row kind))) (double (nth base-info 2)) :else (double (place/of-all gone-base (dissoc by-row kind))))
        {:keys [untried? row-u-possible? base-u-nats told-eff kept-untried] :as uctx}
        (ds-general-untried-ctx state place [names before-mem usual-base table] [row rows others outs kind] [by-row as-known-base gone-base told])
        [base-standing-cost standing-for]
        (ds-make-standing-for state names before-mem {:row row :rows rows :others others :outs outs :kind kind :alone? alone? :hkey hkey :alike alike :usual-base usual-base :table table})
        gone-outs (when alone? (reduce-kv (fn [m o n] (if (place/gone? o) (assoc m o n) m)) {} outs))
        gone-post (when alone? (delay (place/posterior-doubts memory gone-outs #(place/way state to kind %))))
        known-k (when (and alone? table) (get table kind))
        without (let [else0 (+ (double @base-standing-cost) (double led) base-gone-row-c)]
                  (cond (nil? table) else0
                        (and untried? row-u-possible? base-u-nats)
                        (let [[kt kl] @kept-untried] (place/either (:alike memory) (+ (double kt) (double base-u-nats) (double kl) base-gone-row-c) else0))
                        :else (place/either (:alike memory) (+ (double told-eff) (double base-ak-row-c)) else0)))
        kctx (merge uctx {:state state :memory memory :table table :names names :usual-base usual-base :place place :row row :others others
                          :outs outs :kind kind :alone? alone? :all all :to to :by by :as-known-base as-known-base
                          :base-ak-row-c base-ak-row-c :known-k known-k
                          :ak-post (when (and alone? table) (delay (place/posterior-doubts (place/as-sure memory kind) known-k outs #(place/usually state to kind %))))})]
    (fn [out p]
      (let [gone? (place/gone? out) sc (double (standing-for (if gone? :out out)))
            said-p (when (and alone? p (vector? out)) (get said [place kind out]))
            to' (if p (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out))) to)
            gc (cond (not gone?) base-gone-row-c
                     (and alone? (or (nil? p) (some? said-p) (not (contains? gone-outs out))))
                     (let [wp (if (vector? out) (place/way-with state kind out (double (or said-p (if p p (to kind out))))) (place/way-with state kind out 1.0))]
                       (+ base-gone-row-c (place/once-cost-posterior @gone-post (double (get gone-outs out 0)) wp)))
                     :else (double ((if p (second (by to')) gone-base) kind (all (update outs out (fnil inc 0))))))
            else (+ sc (double led) gc)]
        (- (if (nil? table) else (ds-eval-known kctx [out p gone? said-p to' gc else])) without)))))

(defn- dearer-single
  ([state guess place row]
   (dearer-single state guess place row nil))
  ([{:keys [before together] :as state} {:keys [said usual] :as guess} [id :as place] row pre-usual]
   (let [rules (rules-of state id) names (topology/naming rules) state (assoc state :usual usual :rules rules)
         rows (get-in guess [:rows place] {}) outs (get rows row {}) others (dissoc rows row)
         table (together place)
         usual-base (or pre-usual (place/usual-of state usual rules (if (contains? rows row) rows (assoc others row {}))))
         before-mem (or (:before-mem state) (:memory before))]
     (if (and (nil? table) (empty? (:frames before-mem)) (not (place/several? row)))
       (dearer-single-unfiled state guess place row [names before-mem usual-base rows outs])
       (let [no-said? (or (empty? said) (not-any? #(= place (first %)) (keys said)))
             kind (place/bare row)
             fast-filed-first?
             (and (place/alone? state) table no-said? (empty? outs) (== 1 (count rows))
                  (contains? rows [nil ::place/first]) (contains? table [nil ::place/first])
                  (not= ::place/first (second row)) (not (place/several? row))
                  (let [f-outs (get rows [nil ::place/first])] (and (== 1 (count f-outs)) (== 1 (long (val (first f-outs))))))
                  (or (empty? (:frames before-mem)) (and (some? (:stands-rows state)) (not (contains? (:stands-rows state) kind)))))]
         (if fast-filed-first?
           (dearer-single-filed-first state guess place row [names before-mem usual-base rows table])
           (dearer-single-general state guess place row [names before-mem usual-base rows others outs table no-said?])))))))

(defn- some-vec-key? [m]
  (boolean (and m (reduce-kv (fn [_ k _] (if (vector? k) (reduced true) false)) false m))))

(defn- daf-plain-priors [state rules usual look0 sig]
  (let [n-looks (double (senses/how-many state))
        first-sig? (= sig ::place/first)
        names-sig? (if first-sig? false (topology/names? rules sig (when (:with-looks rules) look0)))
        came (when-not first-sig? (get usual (if (or (nil? sig) names-sig?) sig [sig])))
        inv-k (/ 1.0 (if (or (nil? sig) (place/from? sig)) 2.0 3.0))
        denom (if first-sig? 1.0 (+ (if came (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 came)) 0.0) 1.0))
        p-same (if first-sig? (/ 1.0 (inc n-looks)) (/ (+ (double (long (if came (get came :same 0) 0))) inv-k) denom))
        p-other (if first-sig? p-same (/ (/ (+ (double (long (if came (get came :other 0) 0))) inv-k) denom) (max 1.0 n-looks)))
        p-out (if first-sig? p-same
                  (/ (+ (double (+ (long (if came (get came :step 0) 0)) (long (if came (get came :link 0) 0)))) inv-k) denom))
        sc (when names-sig? (get usual sig))
        step-n (double (long (if sc (get sc :step 0) 0)))
        link-n (double (long (if sc (get sc :link 0) 0)))]
    {:came came :p-same p-same :p-other p-other :p-out p-out
     :how-step (if names-sig? (/ (+ step-n 0.5) (+ step-n link-n 1.0)) 0.0)
     :how-link (if names-sig? (/ (+ link-n 0.5) (+ step-n link-n 1.0)) 1.0)}))

(defn- daf-cached-gone-post [state memory row rkey usual gone-outs to way-fn]
  (let [dc (:dearer-cache state)]
    (if dc
      (let [vec-ps (when (some-vec-key? gone-outs) (reduce-kv (fn [m k _] (if (vector? k) (assoc m k (to row k)) m)) {} gone-outs))
            gk [::gone-post rkey row gone-outs (get usual (second row)) vec-ps]]
        (or (get @dc gk) (let [p (place/posterior-doubts memory gone-outs way-fn)] (vswap! dc assoc gk p) p)))
      (place/posterior-doubts memory gone-outs way-fn))))

(defn- daf-plain-nonempty [{:keys [before memory dearer-cache] :as state} {:keys [said usual]} place [look0 _ :as row] [rules outs
                           {:keys [came ^double p-same ^double p-other ^double p-out ^double how-step ^double how-link]}]]
  (let [before-mem (or (:before-mem state) (:memory before))
        has-gone? (place/some-gone? outs) plain-outs (if has-gone? (ds-to-plain outs) outs)
        rkey (when dearer-cache (place/rules-key rules))
        any-fn (fn ^double [o] (cond (or (= o :step) (= o :out) (vector? o)) p-out (= o look0) p-same :else p-other))
        pp-hit (when dearer-cache (get @dearer-cache [::plain-post rkey row plain-outs came]))
        pp-box (when-not pp-hit (volatile! nil))
        get-plain-post (fn []
                         (or pp-hit @pp-box
                             (let [p (place/posterior-doubts (place/as-sure before-mem row) plain-outs any-fn)]
                               (when dearer-cache (vswap! dearer-cache assoc [::plain-post rkey row plain-outs came] p))
                               (vreset! pp-box p) p)))
        gone-box (volatile! nil)
        get-gone-info (fn []
                        (or @gone-box
                            (let [to (led-to state said place)
                                  gone-outs (if has-gone? (reduce-kv (fn [m o n] (if (place/gone? o) (assoc m o n) m)) {} outs) {})
                                  way-fn (fn ^double [o] (if (vector? o) (* how-link (double (to row o))) how-step))
                                  v [(place/once-cost-posterior (get-plain-post) (double (get plain-outs :out 0)) p-out)
                                     to gone-outs (daf-cached-gone-post state memory row rkey usual gone-outs to way-fn)]]
                              (vreset! gone-box v) v)))]
    (fn [out p]
      (if (place/gone? out)
        (let [[^double pc to gone-outs gone-post] (get-gone-info)
              vec? (vector? out) said-p (when (and p vec?) (get said [place row out]))
              gc (if (and p (nil? said-p) (contains? gone-outs out))
                   (let [to' (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out)))
                         gp (place/posterior-doubts memory gone-outs (fn ^double [o] (if (vector? o) (* how-link (double (to' row o))) how-step)))]
                     (place/once-cost-posterior gp (double (get gone-outs out 0)) (* how-link (double (to' row out)))))
                   (place/once-cost-posterior gone-post (double (get gone-outs out 0))
                                              (if vec? (* how-link (double (or said-p (if p p (to row out))))) how-step)))]
          (+ pc gc))
        (place/once-cost-posterior (get-plain-post) (double (get plain-outs out 0)) (if (= out look0) p-same p-other))))))

(defn- dearer-alone-fresh-plain [state {:keys [said usual] :as guess} place [look0 sig :as row] rules outs]
  (let [{:keys [^double p-same ^double p-other ^double p-out ^double how-step ^double how-link] :as priors}
        (daf-plain-priors state rules usual look0 sig)]
    (if (empty? outs)
      (let [c-same (- (Math/log p-same)) c-other (- (Math/log p-other))
            log-p-out (Math/log p-out) c-step (- (+ log-p-out (Math/log how-step)))]
        (fn [out p]
          (cond (= out :step) c-step
                (vector? out) (- (+ log-p-out (Math/log (* how-link (double (if p (get said [place row out] p) ((led-to state said place) row out)))))))
                (= out :out) c-step (= out look0) c-same :else c-other)))
      (daf-plain-nonempty state guess place row [rules outs priors]))))

(defn- daf-vec-nonempty [{:keys [before memory dearer-cache] :as state} {:keys [said usual]} place row [rules outs st]]
  (let [before-mem (or (:before-mem state) (:memory before))
        has-gone? (place/some-gone? outs) plain-outs (if has-gone? (ds-to-plain outs) outs)
        rkey (when dearer-cache (place/rules-key rules))
        plain-post (delay (if dearer-cache
                            (let [sig (second row)
                                  u-any (when (not= ::place/first sig) (get usual (place/as-usual rules sig (when (:with-looks rules) (first row)))))
                                  pk [::plain-post rkey row plain-outs u-any]]
                              (or (get @dearer-cache pk)
                                  (let [p (place/posterior-doubts (place/as-sure before-mem row) plain-outs #(place/anywhere st row %))]
                                    (vswap! dearer-cache assoc pk p) p)))
                            (place/posterior-doubts (place/as-sure before-mem row) plain-outs #(place/anywhere st row %))))
        plain-out-c (delay (place/once-cost-posterior @plain-post (double (get plain-outs :out 0)) (place/anywhere st row :out)))
        gone-info (delay (let [to (led-to state said place)
                               gone-outs (if has-gone? (reduce-kv (fn [m o n] (if (place/gone? o) (assoc m o n) m)) {} outs) {})]
                           [to gone-outs (daf-cached-gone-post state memory row rkey usual gone-outs to #(place/way st to row %))]))]
    (fn [out p]
      (if (place/gone? out)
        (let [[to gone-outs gone-post] @gone-info
              vec? (vector? out) said-p (when (and p vec?) (get said [place row out]))
              gc (if (and p (nil? said-p) (contains? gone-outs out))
                   (let [to' (fn [r to-out] (if (= out to-out) (get said [place r to-out] p) (to r to-out)))
                         gp (place/posterior-doubts memory gone-outs #(place/way st to' row %))]
                     (place/once-cost-posterior gp (double (get gone-outs out 0)) (place/way st to' row out)))
                   (place/once-cost-posterior gone-post (double (get gone-outs out 0))
                                              (place/way-with st row out (if vec? (double (or said-p (if p p (to row out)))) 1.0))))]
          (+ (double @plain-out-c) gc))
        (place/once-cost-posterior @plain-post (double (get plain-outs out 0)) (place/anywhere st row out))))))

(defn- dearer-alone-fresh-vec [state {:keys [said usual] :as guess} place row rules outs]
  (let [st (assoc state :usual usual :rules rules)]
    (if (empty? outs)
      (fn [out p]
        (if (place/gone? out)
          (let [wp (if (vector? out)
                     (place/way-with st row out (double (if p (get said [place row out] p) ((led-to state said place) row out))))
                     (place/way-with st row out 1.0))]
            (- (+ (Math/log (place/anywhere st row :out)) (Math/log wp))))
          (- (Math/log (place/anywhere st row out)))))
      (daf-vec-nonempty state guess place row [rules outs st]))))

(defn- dearer-alone-fresh
  "Exact O(1) predictive `dearer` for single-sense, `alone?`, unfiled places when `before` has no
  filed frames. Uses exact Bayesian posterior weights over `doubts` cached in `@dearer-cache` so
  each query is 4 multiply-adds and a `Math/log` instead of recomputing `runs-of`."
  [state guess [id :as place] row]
  (let [rules (rules-of state id)
        outs (get-in guess [:rows place row])]
    (if-not (vector? (first row))
      (dearer-alone-fresh-plain state guess place row rules outs)
      (dearer-alone-fresh-vec state guess place row rules outs))))

(defn- memo-dearer-fn [f]
  (let [m (volatile! {})]
    (fn [out p]
      (if p (f out p)
          (if-let [e (find @m out)] (val e)
              (let [v (f out nil)] (vswap! m assoc out v) v))))))

(defn- dearer-several [{:keys [together dearer-cache usual-id-cache] :as state} {:keys [said usual] :as guess} [id :as place] row]
  (let [st (assoc state :usual usual :rules (rules-of state id))]
    (if (or (nil? dearer-cache) (and (seq said) (some #(= place (first %)) (keys said))))
      (dearer-by-senses st guess place row)
      (let [t (together place) rows (get-in guess [:rows place] {})
            k (if (and (empty? rows) (= ::place/first (second row)))
                [::bs-first id (when t place) row (if usual-id-cache (place/any-by-uid usual-id-cache usual) usual)]
                [::by-senses id (when t place) rows
                 (if usual-id-cache (place/usual-uid usual-id-cache usual)
                     (reduce-kv (fn [m k v] (if (senses/wrong-key? k) m (assoc m k v))) {} usual)) row])]
        (or (get @dearer-cache k)
            (let [mf (memo-dearer-fn (dearer-by-senses st guess place row))]
              (vswap! dearer-cache assoc k mf) mf))))))

(defn- dearer-one [{:keys [before together dearer-cache] :as state} {:keys [said usual] :as guess} [id :as place] row]
  (let [t (together place) rows (get-in guess [:rows place] {})]
    (cond
      (and (nil? t) (empty? rows) (= [nil ::place/first] row))
      (let [c (Math/log (inc (double (senses/how-many state))))]
        (fn [out p] (if (place/gone? out) ((dearer-single state guess place row) out p) c)))

      (and (nil? t) (place/alone? state) (not (place/several? row))
           (or (empty? (:frames (:memory before)))
               (and (not= ::place/first (second row)) (some? (:stands-rows state)) (not (contains? (:stands-rows state) (place/bare row))))))
      (dearer-alone-fresh state guess place row)

      (or (nil? dearer-cache) (and (seq said) (some #(= place (first %)) (keys said))))
      (dearer-single state guess place row)

      :else
      (let [rules (rules-of state id) has-row? (contains? rows row)
            u (if (and (or (empty? rows) (and has-row? (== 1 (count rows))))
                       (not (vector? (first row))) (not= ::place/first (second row)))
                (let [uk (place/as-usual rules (second row) (when (:with-looks rules) (first row)))]
                  (if-let [e (find usual uk)] {uk (val e)} {}))
                (place/usual-of (assoc state :usual usual :rules rules) usual rules (if has-row? rows (assoc rows row {}))))
            k [id (when t place) rows u row]]
        (or (get @dearer-cache k)
            (let [mf (memo-dearer-fn (dearer-single state guess place row u))]
              (vswap! dearer-cache assoc k mf) mf))))))

(defn dearer
  "How much more surprising a place of a guess is with one more outcome of a row,
  as a function of that outcome and of how likely a way leads there. It is the
  `guess-cost` with it less that without it, both by what is known now. What the
  other rows cost stays the same and is asked once."
  [state guess place row]
  (if (senses/several? state)
    (dearer-several state guess place row)
    (dearer-one state guess place row)))

(defn- inc-in-rows [rows place row out]
  (let [pm (get rows place)
        rm (get pm row)
        c (inc (long (get rm out 0)))]
    (assoc rows place (assoc (or pm {}) row (assoc (or rm {}) out c)))))

(defn- inc-in-piece [pieces own own-row as]
  (let [k (dec (count pieces))
        entry (nth pieces k)
        pm (nth entry 1)
        om (get pm own)
        rm (get om own-row)
        c (inc (long (get rm as 0)))]
    (assoc pieces k (assoc entry 1 (assoc pm own (assoc (or om {}) own-row (assoc (or rm {}) as c)))))))

(defn- has-in-by? [by-m prow pv]
  (when-let [by-h (when by-m (get by-m (place/bare prow)))]
    (if (= 2 (count prow))
      (some? (get (get by-h nil) pv))
      (reduce-kv (fn [_ _ outs] (if (contains? outs pv) (reduced true) false)) false by-h))))

(defn- once-more-several-scalar [{:keys [known] :as state} guess [id :as place] [look signal :as row] out g-rows]
  (let [note? (and (some? look)
                   (or (nil? signal) (= ::place/first signal)
                       (if (vector? look)
                         (or (map? (first look))
                             (let [by-k (if-let [tog (:together state)] (tog place) (place/together state (known place)))]
                               (not (or (has-in-by? (when (seq g-rows) (place/together state g-rows)) row out) (has-in-by? by-k row out)))))
                         (not (or (some? (get (place/came g-rows row) out))
                                  (when-let [k-rows (known place)] (some? (get (place/came k-rows row) out))))))))
        g' (assoc guess :rows (inc-in-rows (:rows guess) place row out))]
    (if note? (assoc g' :usual (place/noted (:usual guess) (rules-of state id) row out)) g')))

(defn- in-g-rows-of-place? [state g-rows [was sig :as prow] pv no-ties?]
  (let [sense (nth was 1) wval (nth was 2 nil) two? (= 2 (count prow)) b-prow (place/bare prow)]
    (reduce-kv
      (fn [_ [l2 s2 :as r2] outs2]
        (if-not (and (= s2 sig) (or no-ties? (not (place/several? r2))))
          false
          (cond
            two?
            (if (reduce-kv (fn [_ o2 _]
                             (if (and (map? o2) (= pv (get o2 sense ::missing))
                                      (some (fn [[p2 po2]] (and (= 2 (count p2)) (= po2 pv) (= (place/bare p2) b-prow)))
                                            (place/in-parts state r2 o2)))
                               (reduced true) false))
                           false outs2)
              (reduced true) false)
            (or (and (map? l2) (contains? l2 sense) (= wval (get l2 sense))) (and (nil? l2) (nil? wval)))
            (if (reduce-kv (fn [_ o2 _] (if (and (map? o2) (= pv (get o2 sense ::missing))) (reduced true) false)) false outs2)
              (reduced true) false)
            (and (vector? l2) (= ::place/at (first l2)) (= sense (nth l2 1)) (= wval (nth l2 2 nil)))
            (if (contains? outs2 pv) (reduced true) false)
            :else false)))
      false g-rows)))

(defn- in-g-rows? [state g-rows [was sig :as prow] pv no-ties?]
  (when (seq g-rows)
    (cond
      (place/of-place? prow) (in-g-rows-of-place? state g-rows prow pv no-ties?)
      (map? (first was)) nil
      (and (= [:stay] was) (= 3 (count prow)))
      (reduce-kv (fn [_ [l2 s2 :as r2] outs2]
                   (if (and (map? l2) (= s2 sig) (or no-ties? (not (place/several? r2)))
                            (if (= pv :stay) (reduce-kv (fn [_ o2 _] (if (map? o2) (reduced true) false)) false outs2) (contains? outs2 pv)))
                     (reduced true) false))
                 false g-rows)
      :else (has-in-by? (place/together state g-rows) prow pv))))

(defn- once-more-several-map [{:keys [known] :as state} guess [id :as place] [_ signal :as row] out g-rows]
  (if (or (nil? signal) (= ::place/first signal) (and (empty? g-rows) (nil? (known place))))
    (-> (assoc guess :rows (inc-in-rows (:rows guess) place row out))
        (update :usual #(place/noted-in-parts state % (rules-of state id) row out nil)))
    (let [no-ties? (empty? (:ties state))
          by-k (delay (if-let [tog (:together state)] (tog place) (place/together state (known place))))
          known? (fn [[was sig :as r] o]
                   (and (some? sig) (not= ::place/first sig)
                        (if (vector? was)
                          (and (not (map? (first was)))
                               (or (in-g-rows? state g-rows r o no-ties?) (has-in-by? @by-k r o)))
                          (or (some? (get (place/came g-rows r) o))
                              (when-let [k-rows (known place)] (some? (get (place/came k-rows r) o)))))))]
      (-> (assoc guess :rows (inc-in-rows (:rows guess) place row out))
          (update :usual #(place/noted-in-parts state % (rules-of state id) row out known?))))))

(defn- once-more-single [{:keys [known] :as state} guess [id :as place] [look signal :as row] out]
  (let [rows (:rows guess)
        note? (and look (not (place/several? row))
                   (or (nil? signal)
                       (let [two? (= 2 (count row)) p-rows (get rows place)]
                         (not (or (get (if two? (get p-rows row) (place/came p-rows row)) out)
                                  (when-let [k-rows (known place)] (get (if two? (get k-rows row) (place/came k-rows row)) out)))))))
        g' (assoc guess :rows (inc-in-rows rows place row out))]
    (if note? (assoc g' :usual (place/noted (:usual guess) (rules-of state id) row out)) g')))

(defn- once-more
  "The guess with one more outcome of a row of a place. That a signal does what it did there
  before says nothing of other places, so what is usual counts it once. When the agent comes back
  something may have changed each time. What several signals did together is not what is usual for
  any of them."
  [state guess place [look signal :as row] out]
  (if (and (senses/several? state) (or look (= ::place/first signal)) (not (place/several? row)))
    (let [g-rows (get-in guess [:rows place])]
      (if (map? out)
        (once-more-several-map state guess place row out g-rows)
        (once-more-several-scalar state guess place row out g-rows)))
    (once-more-single state guess place row out)))

(defn- inc-in-piece-left [pieces own own-row as look]
  (let [k (dec (count pieces))
        entry (nth pieces k)
        pm (nth entry 1)
        om (get pm own)
        rm (get om own-row)
        c (inc (long (get rm as 0)))
        om' (-> (or om {})
                (assoc own-row (assoc (or rm {}) as c))
                (assoc [nil ::place/left] {look 1}))]
    (assoc pieces k (assoc entry 1 (assoc pm own om')))))

(defn- told-showing
  "Fused `told` + `showing` (and optional `:places` update when `add-place?` is true) for
  single-sense steps, avoiding double `pieces` traversal and repeated `guess` map copies."
  [{:keys [known] :as state} {:keys [frame at own pieces rows usual cost last way places] :as guess}
   [rlook signal :as row] out own-row as look nats add-place?]
  (let [place [frame at]
        p-rows (get rows place)
        rm (get p-rows row)
        note? (and rlook (not (place/several? row))
                   (or (nil? signal)
                       (let [two? (= 2 (count row))]
                         (not (or (get (if two? rm (place/came p-rows row)) out)
                                  (let [k-rows (known place)]
                                    (when k-rows (get (if two? (get k-rows row) (place/came k-rows row)) out))))))))
        rows' (assoc rows place (assoc (or p-rows {}) row (assoc (or rm {}) out (inc (long (get rm out 0))))))
        usual' (if note? (place/noted usual (rules-of state frame) row out) usual)
        pieces' (inc-in-piece-left pieces own own-row as look)
        k (dec (count pieces))
        way' (conj way [k own])
        last' (assoc last place look)
        cost' (+ (double cost) (double nats))]
    (if add-place?
      (assoc guess :rows rows' :usual usual' :cost cost' :pieces pieces' :last last' :way way'
             :places (assoc places frame (conj (or (get places frame) #{}) at)))
      (assoc guess :rows rows' :usual usual' :cost cost' :pieces pieces' :last last' :way way'))))

(defn told "The guess once this outcome came of a row where it is, for so many nats. `own-row` and `as` are how its last piece has both."
  [{:keys [known] :as state} {:keys [frame at own pieces] :as guess} [rlook signal :as row] out [own-row as] nats]
  (if (and (senses/several? state) (or rlook (= ::place/first signal)) (not (place/several? row)))
    (let [g (once-more state guess [frame at] row out)]
      (assoc g :cost (+ (double (:cost g)) (double nats))
               :pieces (inc-in-piece pieces own own-row as)))
    (let [place [frame at]
          rows (:rows guess)
          p-rows (get rows place)
          rm (get p-rows row)
          note? (and rlook (not (place/several? row))
                     (or (nil? signal)
                         (let [two? (= 2 (count row))]
                           (not (or (get (if two? rm (place/came p-rows row)) out)
                                    (let [k-rows (known place)]
                                      (when k-rows (get (if two? (get k-rows row) (place/came k-rows row)) out))))))))
          rows' (assoc rows place (assoc (or p-rows {}) row (assoc (or rm {}) out (inc (long (get rm out 0))))))
          cost' (+ (double (:cost guess)) (double nats))
          pieces' (inc-in-piece pieces own own-row as)]
      (if note?
        (assoc guess :rows rows' :usual (place/noted (:usual guess) (rules-of state frame) row out) :cost cost' :pieces pieces')
        (assoc guess :rows rows' :cost cost' :pieces pieces')))))

(defn paid "The guess for so many nats more that no row tells of." [guess nats] (-> guess (update :cost + nats) (update :prior + nats)))

;; A sense of the agent may be missing. What signals did to what it told last nobody saw then, so a
;; guess has how likely each is that the agent may have by now, `:mine` [[{sense look} how-likely
;; {sense #{look ..}}] ..], the last telling which looks an `:other` one is none of. It is nil if all
;; that ever told something in this visit tell it now.

(defn- likely-in-all [ways] (double (reduce + 0.0 (map second ways))))
(defn- most-of "The few most likely of such ways, as likely as they are among each other."
  [ways]
  (let [ways (sort-by (fn [[_ p]] (- (Math/round (* 1.0e9 (Math/log (double p)))))) (filter #(pos? (double (second %))) ways)) ways (take few ways) all (likely-in-all ways)] (mapv #(update % 1 (fn [p] (/ (double p) all))) ways)))
(defn- as-one-way "Such ways with those as one that have the same." [ways]
  (map (fn [[[has not-these] p]] [has p not-these]) (reduce (fn [m [has p not-these]] (update m [has not-these] (fnil + 0.0) p)) {} ways)))

(defn- has-now "The guess with what the agent may have, once this came of a signal where it was." [{:keys [may-have]} guess out & [p]]
  (if may-have (let [mine (may-have out p)] (if mine (assoc guess :mine mine) (dissoc guess :mine))) guess))

(defn- gave
  "The guess once this came of the signal that was given where it is, for so many nats by all that
  it depends on. If some of that is only supposed the row does not have it. What came takes
  as much as it does then, `:by-seen`, by itself, and only the rest was foretold by what is supposed.
  If nobody `saw?` what the place showed, or what came of it, no row has it."
  [{:keys [by-seen saw?] :as state} guess row out as-own nats & [p]]
  (let [guess (has-now state guess out p)]
    (if-not saw? (paid guess nats) (cond-> (told state guess row out as-own nats) by-seen (update :prior + (- (double nats) (double (by-seen out p))))))))

(defn- showing
  "The guess with what its place shows now, which is seen."
  [{:keys [frame at own pieces last way] :as guess} look]
  (let [k (dec (count pieces))
        entry (nth pieces k)
        pm (nth entry 1)
        om (get pm own)]
    (assoc guess
           :last (assoc last [frame at] look)
           :pieces (assoc pieces k (assoc entry 1 (assoc pm own (assoc (or om {}) [nil ::place/left] {look 1}))))
           :way (conj way [k own]))))

(defn that-may-stand
  "What is known of each frame that may stand at a place by what it showed first, in this visit or before: its rows."
  [{:keys [before known]} guess place]
  (let [{:keys [frames] :as mem} (:memory before)
        ids (distinct (mapcat #(keys (alikes mem :stands {spot %})) (remove nil? [(get-in guess [:rows place]) (known place)])))]
    (map #(get-in frames [% :table spot]) ids)))

(defn told-of
  "The looks that something tells of for a row of a place: what came of it there, in
  this visit and before, and wherever that stands which may stand there by what it showed first. All others
  are as likely as each other. If it shows one never met it is none of those that were."
  [{:keys [known before stands-rows] :as state} guess place row]
  (let [rows (get-in guess [:rows place]) was (first row)
        k-rows (known place)
        no-stands? (or (empty? (get-in before [:memory :frames]))
                       (and (not= ::place/first (second row))
                            (some? stands-rows)
                            (not (contains? stands-rows (place/bare row)))))
        add-came (fn [s tbl]
                   (if-let [came (when tbl (place/came tbl row))]
                     (reduce-kv (fn [acc k _] (if (place/gone? k) acc (conj acc k))) s came)
                     s))]
    (if (and (nil? k-rows) no-stands?)
      (let [base (cond (or (senses/unmet? was) (map? was)) (conj (place/shown rows) was) was #{was} :else #{})]
        (add-came base rows))
      (let [base (cond (or (senses/unmet? was) (map? was)) (conj (met-there state guess place) was) was #{was} :else #{})
            s (-> base (add-came rows) (add-came k-rows))]
        (if no-stands?
          s
          (reduce add-came s (that-may-stand state guess place)))))))

(defn spread
  "How likely which of `n` looks comes, or one never met, by what each takes. Those that nothing
  is `told` of are as likely as each other, together they are the `:other`. Where it shows one
  that was never met that is `:other` as well, and told."
  [n told nats]
  (let [others (- (inc (long n)) (count told))
        p-other (* (double others) (Math/exp (- (double (nats ::other)))))]
    (persistent!
      (reduce (fn [m look]
                (let [pl (Math/exp (- (double (nats look))))]
                  (assoc! m look (if (= :other look) (+ (double (get m :other 0.0)) pl) pl))))
              (transient {:other p-other})
              told))))

(defn likely-looks
  "How likely which look of a place comes, {look p}, as `spread` has it. If several senses tell it that is asked for one
  after the other: each tells what something is `told` of, or an `:other` one, whatever that takes together. If those are too
  many what is least likely is one of the `:other`."
  [state told nats]
  (if-not (senses/several? state) (spread (senses/how-many state) told nats)
          (let [p-of (fn ^double [shown] (Math/exp (- (double (nats shown)))))
                base-p (p-of {})
                cutoff (* base-p 1.0e-4)]
            (reduce (fn [ways sense]
                      (let [looks (disj (into #{} (keep #(get % sense)) told) :other)
                            as-other (fn [ways shown ^double q]
                                       (if (pos? q)
                                         (let [k (assoc shown sense :other)]
                                           (assoc ways k (+ (double (get ways k 0.0)) q)))
                                         ways))]
                        (if (empty? looks)
                          (reduce-kv (fn [w shown q] (as-other w shown (double q))) {} ways)
                          (let [[some-ways others] (if (<= (count ways) 64)
                                                     [ways nil]
                                                     (split-at 64 (sort-by (comp - val) ways)))
                                init (if others
                                       (reduce (fn [w [shown q]] (as-other w shown (double q))) {} others)
                                       {})]
                            (reduce (fn [w [shown q]]
                                      (let [q (double q)]
                                        (if (<= q cutoff)
                                          (as-other w shown q)
                                          (let [so (p-of shown)
                                                [w' ^double sum-p]
                                                (reduce (fn [[acc ^double sp] look]
                                                          (let [now (assoc shown sense look)
                                                                pv (* q (/ (p-of now) so))]
                                                            (if (< cutoff pv)
                                                              [(assoc acc now pv) (+ sp pv)]
                                                              [acc sp])))
                                                        [w 0.0] looks)]
                                            (as-other w' shown (- q sum-p))))))
                                    init some-ways)))))
                    {{} base-p} (senses/of-place state)))))

(defn in-groups "What may be shown, {look p}, as looks that are as likely as each other, [[p how-many] ..], if `n` are known." [n looks]
  (let [others (max 1 (- (inc (long n)) (count (dissoc looks :other))))] (map (fn [[look p]] (if (= :other look) [(/ (double p) others) others] [p 1])) looks)))

(defn to-learn
  "What it would teach once more what comes of a row of a place by a guess, that being foretold in
  `groups`, and what to do so again and again, for as many `tries` as are asked for (`place/to-learn`)."
  [{:keys [known memory tries to-learn-cache] :as state} {:keys [rows usual]} [id :as place] row groups]
  (let [tries (long tries)]
    (if (zero? tries)
      []
      (let [ways (place/tried (assoc state :usual usual :rules (rules-of state id)) memory (known place) (get rows place) row)
            ds (:doubts (place/as-sure memory row))
            gs (vec groups)
            k (when to-learn-cache [ds ways gs tries])]
        (or (when k (get @to-learn-cache k))
            (let [res (if (= 1 (count ways))
                        (let [[p times] (nth ways 0)
                              vs (place/to-learn-tries memory row times gs tries)]
                          (if (== 1.0 (double p)) vs (mapv #(* (double p) (double %)) vs)))
                        (let [acc (double-array tries)]
                          (doseq [[p times] ways
                                  :let [pd (double p)
                                        vs (place/to-learn-tries memory row times gs tries)]]
                            (dotimes [i tries]
                              (aset acc i (+ (aget acc i) (* pd (double (nth vs i)))))))
                          (vec (for [i (range tries)] (aget acc i)))))]
              (when k (vswap! to-learn-cache assoc k res))
              res))))))

(defn lies "How the piece where the agent is lies in its frame, by a guess." [{:keys [pieces]}] (peek (peek pieces)))
(defn was-at "Where the agent was at a moment, as the pieces of the guess lie now, nil if nobody saw it." [state {:keys [pieces way]} moment]
  (when-let [[k at] (way moment)] (let [[frame _ shift] (pieces k)] [frame (topology/on (rules-of state frame) at shift)])))

(defn piece-at
  "Of which frame the piece is where the agent was at any moment, where in it that was, and how
  it lies, [frame own shift]: as all is filed now, or by a guess if that was in this visit."
  [{:keys [moments memory]} {:keys [pieces way]} moment]
  (if-let [[key own] (get moments moment)]
    (let [[id shift] (get-in memory [:where key])] [id own shift])
    (when-let [[k own] (get way (- (long moment) (count moments)))] (let [[frame _ shift] (pieces k)] [frame own shift]))))

(defn at-moment "Where the agent was at any moment." [state guess moment]
  (when-let [[id own shift] (piece-at state guess moment)] [id (topology/on (rules-of state id) own shift)]))

(defn first-moments
  "When the agent was for the first time in each frame and at each place, {[frame] moment
  [frame place] moment}, as a function of which guess that is by, nil for none."
  [{:keys [moments guesses] :as state}]
  (let [on (fn [known from places] (reduce-kv (fn [known i place] (reduce (fn [known of] (if (contains? known of) known (assoc known of (+ (long from) (long i))))) known (when place [(subvec place 0 1) place]))) known places))
        filed (delay (on {} 0 (mapv #(at-moment state nil %) (range (count moments)))))]
    (memoize (fn [k] (if k (let [guess (nth guesses k)] (on @filed (count moments) (mapv #(was-at state guess %) (range (count (:way guess)))))) @filed)))))

(defn- by-pieces
  "What a place tells by the pieces of a guess that were there, one after the
  other, and what it shows at last: [rows look]."
  [state pieces id at]
  (let [rules (rules-of state id) [rows look] (reduce (fn [[rows was :as so-far] [frame piece shift]] (if-let [own (when (= frame id) (there rules piece at shift))] [(place/plus rows (place/after own was) 1) (place/left own)] so-far)) [{} nil] pieces)]
    [(counts-as rows (fn [[_ k to]] (let [[frame _ shift] (nth pieces k)] [:to frame (topology/on (rules-of state frame) to shift)]))) look]))

(defn- weighed-1-row
  "Exact `place-cost` for a single-observation `prows = {row {out 1}}` with no `said` at `place`,
  reusing `dearer` and its `@dearer-cache` populated during `begun` / `led-on`."
  ^double [state sev? open-first as-filed place usual row out]
  (if (and (not sev?) (nil? as-filed) (= [nil ::place/first] row) (not (place/gone? out)))
    (double open-first)
    (double ((dearer state {:rows {} :said {} :usual usual} place row) out nil))))

(defn- weighed-fast-first [{:keys [state sev? ^double open-first uid-cache gc-cache]} as-filed place usual prows]
  (if-not (== 1 (count prows))
    ::miss
    (let [re (first prows) row (key re) outs (val re)]
      (if-not (and (= ::place/first (second row)) (== 1 (count outs)))
        ::miss
        (let [oe (first outs)]
          (if-not (== 1 (long (val oe)))
            ::miss
            (let [out (key oe)]
              (if (and (not sev?) (nil? as-filed) (= [nil ::place/first] row) (not (place/gone? out)))
                open-first
                (let [fk (if sev?
                           [::gc-f1 (when as-filed place) row out (if uid-cache (place/any-by-uid uid-cache usual) usual)]
                           [::gc-f1 (when as-filed place) row out])]
                  (if-let [fc (get @gc-cache fk)]
                    (double fc)
                    (let [fc (weighed-1-row state sev? open-first as-filed place usual row out)]
                      (vswap! gc-cache assoc fk fc)
                      fc)))))))))))

(defn- weighed-place-cost [{:keys [state together gc-cache] :as wctx} {:keys [said usual foretold] :as g} place prows uid no-said?]
  (if-not (or no-said? (not-any? #(= place (first %)) (keys said)))
    (guess-cost state g place prows)
    (let [as-filed (together place)
          k [place prows uid]
          base-c (if-let [c (get @gc-cache k)]
                   (double c)
                   (let [fast-c (weighed-fast-first wctx as-filed place usual prows)]
                     (if-not (= ::miss fast-c)
                       (do (when (> (count @gc-cache) 4096) (vreset! gc-cache {}))
                           (vswap! gc-cache assoc k fast-c) (double fast-c))
                       (let [[id] place rules (rules-of state id)
                             counts (place/usual-of state usual rules prows)
                             ck (if as-filed [::gc-c place prows counts] [::gc-nil (place/rules-key rules) prows counts])]
                         (if-let [c2 (get @gc-cache ck)]
                           (do (vswap! gc-cache assoc k c2) (double c2))
                           (let [names (topology/naming rules)
                                 c (double (place/place-cost (assoc state :usual usual :rules rules) (:memory state) (:base-to state)
                                                             #((:nats state) names counts %) as-filed prows #((:alike state) names counts place %)))]
                             (when (> (count @gc-cache) 4096) (vreset! gc-cache {}))
                             (vswap! gc-cache assoc k c ck c) c))))))]
      (- base-c (if as-filed 0.0 (double (get foretold place 0.0)))))))

(defn weighed
  "The guesses by all that is known now: each is a piece as any other. What was
  thought of a step when it was taken counts no more."
  ([state guesses] (weighed state guesses nil))
  ([state guesses gc-cache]
   (if (empty? guesses)
     []
     (let [state (asking state)
           sev? (senses/several? state)
           wctx {:state state :together (:together state) :uid-cache (:usual-id-cache state) :sev? sev?
                 :open-first (if sev? 0.0 (Math/log (inc (double (senses/how-many state)))))
                 :gc-cache (or gc-cache (:guess-cost-cache state) (volatile! {}))}]
       (mapv (fn [{:keys [rows prior said usual] :as g}]
               (let [no-said? (empty? said)
                     uid (if-let [uc (:uid-cache wctx)] (place/usual-uid uc usual) usual)]
                 (assoc g :cost (reduce-kv (fn [^double sum place prows] (+ sum (double (weighed-place-cost wctx g place prows uid no-said?))))
                                           (double prior) rows))))
             guesses)))))

(defn- last-senses-at
  "For `missing` senses not in the last look at `place`, finds what each last showed at `place` earlier
  in this visit, skipping the most recent visit (whose accepted senses are already in `:last`) and
  ignoring any value not accepted into `guess`'s rows at `place` (such as a rejected bad look)."
  [{:keys [trail moments] :as state} {:keys [way rows] as-map :as :as guess} place missing]
  (when (and state (seq trail) (seq way))
    (let [n (min (count trail) (count way))
          base-m (count moments)
          accepted (place/shown (get rows place))]
      (when (seq accepted)
        (let [accepted-by (reduce (fn [m l]
                                    (if (map? l)
                                      (reduce-kv (fn [m s v] (update m s (fnil conj #{}) v)) m l)
                                      m))
                                  {} accepted)]
          (loop [i (dec n) skipped-last? false left (set missing) found {}]
            (if (or (neg? i) (empty? left))
              found
              (if (= place (was-at state guess i))
                (if-not skipped-last?
                  (recur (dec i) true left found)
                  (let [shown-i (second (nth trail i))]
                    (if (map? shown-i)
                      (let [hit (reduce (fn [m s]
                                          (let [v (or (when as-map (get as-map [(+ base-m i) s])) (get shown-i s))]
                                            (if (and (some? v) (contains? (get accepted-by s) v))
                                              (assoc m s v)
                                              m)))
                                        {} left)]
                        (recur (dec i) true (reduce disj left (keys hit)) (merge found hit)))
                      (recur (dec i) true left found))))
                (recur (dec i) skipped-last? left found)))))))))

(defn coming
  "The row of a place that tells what is shown when the agent comes there. When `state` and `senses`
  (either a map or collection of senses) are given and some were missing on the last visit to `place`,
  restores their last-seen values at `place` in this visit without introducing absent senses."
  ([{:keys [last]} place] (place/coming (get last place)))
  ([state {:keys [last] :as guess} place senses]
   (let [was (get last place)
         base (if (place/since was) (:was was) was)]
     (if-not (and (map? base) (seq senses))
       (place/coming was)
       (let [missing (if (map? senses)
                       (reduce-kv (fn [acc s _] (if (contains? base s) acc (conj acc s))) [] senses)
                       (reduce (fn [acc s] (if (contains? base s) acc (conj acc s))) [] senses))]
         (if (empty? missing)
           (place/coming was)
           (let [sl (last-senses-at state guess place missing)]
             (if (empty? sl)
               (place/coming was)
               (place/coming (if (place/since was) (update was :was #(merge sl %)) (merge sl was)))))))))))

(defn- arriving-first-single ^double [{:keys [memory dearer-cache] :as state} place t alone? look]
  (let [n (senses/how-many state) open (/ 1.0 (inc (double n))) else-c (- (Math/log open))
        known-first (when t (let [kf (get t [nil ::place/first])] (if alone? kf (when kf (get kf nil)))))]
    (if-not (seq known-first)
      else-c
      (if dearer-cache
        (let [k [::arr place look n]]
          (if-let [c (get @dearer-cache k)] (double c)
              (let [c (place/either (:alike memory) (place/run-cost memory known-first {look 1} (constantly open)) else-c)]
                (vswap! dearer-cache assoc k c) c)))
        (place/either (:alike memory) (place/run-cost memory known-first {look 1} (constantly open)) else-c)))))

(defn- arriving-fresh-post [state before-mem rules usual row outs prior-fn]
  (let [dc (:dearer-cache state)
        sig (second row)]
    (if dc
      (let [uk (when (not= ::place/first sig) (get usual (place/as-usual rules sig (when (:with-looks rules) (first row)))))
            k [::fresh-post row outs uk]]
        (or (get @dc k)
            (let [p (place/posterior-doubts (place/as-sure before-mem row) outs prior-fn)] (vswap! dc assoc k p) p)))
      (place/posterior-doubts (place/as-sure before-mem row) outs prior-fn))))

(defn- arriving-alone-fresh ^double [{:keys [before dearer-cache] :as state} {:keys [usual] :as guess} [id :as place] row look]
  (let [rules (rules-of state id) outs (get-in guess [:rows place row])
        look0 (first row) sig (second row) n-looks (double (senses/how-many state))
        before-mem (or (:before-mem state) (:memory before))]
    (if (vector? look0)
      (let [st (assoc state :usual usual :rules rules)]
        (cond (empty? outs) (- (Math/log (place/anywhere st row look)))
              (place/some-gone? outs) (double ((dearer-alone-fresh state guess place row) look nil))
              :else (place/once-cost-posterior (arriving-fresh-post state before-mem rules usual row outs #(place/anywhere st row %))
                                               (double (get outs look 0)) (place/anywhere st row look))))
      (let [p-look (place/anywhere-plain usual rules n-looks look0 sig look)]
        (cond
          (empty? outs) (- (Math/log p-look))
          (and (nil? sig) (== 1 (count outs)) (contains? outs look0))
          (let [came (get usual nil)
                tot (if came (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 came)) 0.0)
                sc (if came (long (get came :same 0)) 0) oc (if came (long (get came :other 0)) 0)
                k-cnt (long (get outs look0))
                calc #(place/arr-1-costs before-mem k-cnt (/ (+ (double sc) 0.5) (+ tot 1.0)) (/ (/ (+ (double oc) 0.5) (+ tot 1.0)) (max 1.0 n-looks)))
                [^double cs ^double co] (if dearer-cache
                                          (let [ck [::arr-1 sc oc tot n-looks k-cnt]]
                                            (or (get @dearer-cache ck) (let [v (calc)] (vswap! dearer-cache assoc ck v) v)))
                                          (calc))]
            (if (= look look0) cs co))
          (place/some-gone? outs) (double ((dearer-alone-fresh state guess place row) look nil))
          :else (place/once-cost-posterior (arriving-fresh-post state before-mem rules usual row outs #(place/anywhere-plain usual rules n-looks look0 sig %))
                                           (double (get outs look 0)) p-look))))))

(defn- arriving-single ^double [{:keys [before together] :as state} {:keys [usual] :as guess} place look]
  (let [was (get (:last guess) place) t (together place) alone? (place/alone? state)]
    (cond
      (and (nil? was) (empty? (get-in guess [:rows place])))
      (arriving-first-single state place t alone? look)

      (and alone? (nil? t) (some? was) (not (map? was)) (not (vector? was))
           (or (empty? (:frames (:memory before))) (and (some? (:stands-rows state)) (not (contains? (:stands-rows state) [was nil]))))
           (empty? (get-in guess [:rows place [was nil]])))
      (let [came (get usual nil) same? (= look was)
            tot (if came (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 came) 0)
            cnt (if came (long (get came (if same? :same :other) 0)) 0)
            p (/ (+ (double cnt) 0.5) (+ (double tot) 1.0))]
        (- (Math/log (if same? p (/ p (max 1.0 (double (senses/how-many state))))))))

      alone?
      (let [row (place/coming was)
            no-stands? (or (empty? (:frames (:memory before)))
                           (and (not= ::place/first (second row)) (some? (:stands-rows state)) (not (contains? (:stands-rows state) row))))]
        (if (and (nil? t) no-stands? (not (place/several? row)))
          (arriving-alone-fresh state guess place row look)
          (double ((dearer state guess place row) look nil))))

      :else
      (double ((dearer state guess place (place/coming was)) look nil)))))

(defn- arriving "How much it takes that a place shows the look when the agent comes there, by the row that tells it. What came of several signals together takes nothing by itself, that is all paid for by `found-now`." ^double [state guess place look]
  (if (and (not (senses/several? state)) (not (place/gone? look)))
    (arriving-single state guess place look)
    (let [row (if (map? look) (coming state guess place (keys look)) (coming guess place))]
      (double ((dearer state guess place row) look nil)))))

(defn- last-there "Which piece of a guess the agent was in when it was at a place last, and where in that: [k own]." [state {:keys [pieces frame at own]} [id p-at]]
  (let [n (count pieces)]
    (if (and (pos? n) (= id frame) (= p-at at)
             (let [last-p (nth pieces (dec n))]
               (and (= id (nth last-p 0)) (contains? (nth last-p 1) own))))
      [(dec n) own]
      (first (for [k (range (dec n) -1 -1) :let [[p-frame piece shift] (nth pieces k)] :when (= p-frame id) p-own (keys piece) :when (= p-at (topology/on (rules-of state id) p-own shift))] [k p-own])))))

(defn- left-as "The guess with how a place was left, as that is told by now." [state guess place was]
  (let [[k own] (last-there state guess place)] (cond-> (assoc-in guess [:last place] was) k (assoc-in [:pieces k 1 own [nil ::place/left]] {was 1}))))

(defn tied-by
  "What the `:ties` say by a guess: [[kind place signal there by] ..]. A signal that is given at a
  place `:does` something where another one is, `there`, and in the rows of that it is called `by`.
  Or it `:asks` what is there, and that is what the agent had `by` then. The signal that is learned
  from now, `:given`, is not in the log yet."
  [{:keys [ties log given] :as state} guess]
  (for [[kind then there] ties :let [[id own shift] (piece-at state guess then) done (if (= then (dec (count log))) given (first (get log (inc (long then))))) to (at-moment state guess there)] :when (and id done to)
        :let [place [id (topology/on (rules-of state id) own shift)]] :when (not= place to)]
    [kind place (topology/called shift done) to (if (= :does kind) [::place/from then] [::place/there there])]))

(defn reaches "Which other places have to do with a signal that is given where a guess has the agent, in this kind of way, {place by}." [state {:keys [frame at] :as guess} kind signal]
  (into {} (for [[as place done there by] (tied-by state guess) :when (and (= kind as) (= place [frame at]) (= done (topology/called (lies guess) signal)))] [there by])))

(defn- met-there "All looks that a guess knows of a place." [{:keys [known]} guess place] (into (place/shown (get-in guess [:rows place])) (place/shown (known place))))

(defn unseen? "Whether nobody saw what a place shows now: a signal did something there since the agent left it, or it was not there in this visit." [{:keys [last]} place]
  (let [was (get last place)] (or (nil? was) (some? (place/since was)))))

(defn- seen-at
  "What a guess knows a place to show now, #{look}: what the agent saw there last, or what is `:supposed`. If it was not there in
  this visit, or something was done there since, that may be all that it ever saw there. nil if it only shows what was never met there."
  [state {:keys [last supposed] :as guess} place]
  (cond (contains? supposed place) (let [look (first (supposed place))] (when-not (or (senses/unmet? look) (and (map? look) (not (senses/several? state)))) #{look})) (unseen? guess place) (met-there state guess place) :else #{(get last place)}))

(defn showing-by "The rules of a frame as they hold if `looks-at` tells which looks a place may have (`topology/showing`). Too few senses may have told of it to say that (`senses/as-asked`)." [rules looks-at]
  (if-not (topology/guarded? rules) rules
          (let [asked (topology/asked-guards rules)]
            (if (some map? asked)
              (topology/showing rules (fn [at] (some->> (looks-at at) (senses/as-asked asked))))
              (topology/showing rules looks-at)))))

(defn as-shown
  "The rules of a frame as they hold by what a guess knows its places to show (`topology/showing`), or by what is said of some `besides`, {place #{look}}."
  [state guess id & [besides]]
  (showing-by (rules-of state id) #(if (contains? besides %) (besides %) (seen-at state guess [id %]))))

(defn step-to
  "Where a signal leads by the rules from where a guess has the agent, [place own], as the frame calls it and as its last piece
  does. The place is nil or `:unknown` as `topology/leads` has it. If rules hold with some looks only, and go by what was shown
  before the piece began, it can not tell where that is, and then that is `:unknown`."
  [state {:keys [frame at own] :as guess} signal]
  (let [rules (rules-of state frame)]
    (if (empty? (:names rules))
      [nil nil]
      (let [by (lies guess)
            to (if (nil? by)
                 (if-not (topology/guarded? rules)
                   (topology/leads rules at signal)
                   (let [asked (topology/asked-guards rules)]
                     (if (some map? asked)
                       (topology/leads-showing rules at signal #(some->> (seen-at state guess [frame %]) (senses/as-asked asked)))
                       (topology/leads-showing rules at signal #(seen-at state guess [frame %])))))
                 (topology/leads (as-shown state guess frame) at (topology/called by signal)))]
        (if (or (nil? by) (not (vector? to))) [to to]
            (let [own (topology/leads (showing-by (topology/rules-in rules by) #(seen-at state guess [frame (topology/on rules % by)])) own signal)]
              (if (and (vector? own) (or (not (topology/guarded? rules)) (= to (topology/on rules own by)))) [to own] [:unknown nil])))))))

(defn- supposing "The guess as if this had come of a row of a place, which nobody saw: what the place shows then, after how many signals, and all that was supposed for that." [state guess place [_ signal :as row] look]
  (-> (once-more state guess place row look) (update-in [:supposed place] (fn [[_ n so-far]] [look (if (= ::place/first signal) 0 (inc (long (or n 0)))) (conj (or so-far []) [row look])]))))

(defn shows-now "What a place shows by a guess now, which may only be supposed." [{:keys [last supposed] :as guess} place] (if (unseen? guess place) (first (get supposed place)) (get last place)))

(defn likelier "The ways [guess how-likely] from which it is asked on: a few." [ways] (take few (sort-by (comp - peek) ways)))

(defn by-now
  "What a place that is `unseen?` may show by now, [[guess how-likely] ..], each guess with that
  `:supposed`: by how it was left and by what each signal did that came there since, one after the
  other, or by what it showed when the agent came there at other times. It may be one that it never
  showed, `:other`. What a signal did there once it may do again, so each guess has all that it
  supposes as if it had been seen. Nothing of that is ever filed. If these signals came there together
  before, that tells more. If it turns out to show the `look`, that is one of those that are asked,
  whether it ever did or not."
  [{:keys [memory known] :as state} guess place & [look]]
  (let [met (met-there state guess place) looks (cond-> met look (conj look)) was (get-in guess [:last place]) row (coming guess place) [from asked so-far :as before] (get-in guess [:supposed place])
        shows (fn [[guess]] (first (get-in guess [:supposed place])))
        after (fn [[guess p] [was :as row]] (let [nats (dearer state guess place row)] (for [[look q] (likely-looks state (cond-> looks (senses/unmet? was) (conj was)) #(nats % nil)) :when (pos? (double q))] [(supposing state guess place row look) (* (double p) (double q))])))
        along-ways (when (and before look) (senses/all-along-ways state from look met))
        begin (reduce (fn [guess [row look]] (once-more state guess place row look)) guess so-far)
        ways (reduce (fn [ways signal] (into [] (mapcat (fn [way] (after way [(shows way) signal]))) (likelier ways)))
                     (cond along-ways (mapv (fn [[along _ p]] [(assoc-in begin [:supposed place 0] along) p]) along-ways)
                           before [[begin 1.0]]
                           (nil? (:was was)) (after [begin 1.0] [nil ::place/first])
                           :else [[(assoc-in begin [:supposed place] [(:was was) 0 []]) 1.0]])
                     (drop (or asked 0) (place/since was)))
        came (when (and (place/several? row) (not before)) (merge-with + (get-in guess [:rows place row]) (get (known place) row)))]
    (if (empty? came) ways
        (let [odds (reduce (fn [odds [_ p :as way]] (update odds (shows way) (fnil + 0.0) p)) {} ways) again (memoize (fn [look] (/ (Math/exp (- (place/run-cost memory came {look 1} odds))) (double (odds look)))))]
          (mapv (fn [[guess p :as way]] [guess (* (double p) (double (again (shows way))))]) ways)))))

(defn as-of-now
  "What a guess may be if it is asked what those places show by now that a signal `:asks` for. Where
  nobody saw that each way that it may be is `:supposed`. What the signal does then tells which
  of them is right, but that is no evidence of what is there."
  [state guess signal]
  (reduce (fn [guesses there]
            (into [] (mapcat (fn [guess] (for [[as-if p] (likelier (by-now state guess there))] (-> guess (paid (- (Math/log (double p)))) (assoc-in [:supposed there] (get-in as-if [:supposed there])))))) guesses))
          [guess] (filter #(unseen? guess %) (keys (reaches state guess :asks signal)))))

(defn had-by
  "What the agent `had` when a signal comes, and what those places show that this `:asks` for: all
  of it, and so much as was seen."
  [{:keys [had seen] :as state} guess signal]
  (reduce-kv (fn [[all so-much] there by] (let [look (shows-now guess there)] [(assoc all by look) (if (unseen? guess there) so-much (assoc so-much by look))])) [had (if seen (peek seen) had)] (reaches state guess :asks signal)))

(defn reaching
  "The guess with what a signal does at other places. Nobody sees that, so it is only told that
  it came there. If the agent was not there in this visit it is what the place showed when a visit came
  there first that is changed. Of a place that nobody knows there is nothing to tell."
  [state guess signal]
  (reduce-kv (fn [{:keys [last supposed] :as guess} place signal] (let [was (get last place)] (if (or was (get supposed place) (known-at state place)) (left-as state guess place (place/reached was signal)) guess)))
             guess (reaches state guess :does signal)))

(defn- found-now
  "The guess when the agent comes to a place and sees what it shows, if nobody knew that
  (`by-now`). It pays for all that it might have been, and that may be more or less than what is
  told then takes by itself (`arriving`)."
  [state guess place look]
  (if-not (or (place/since (get-in guess [:last place])) (get-in guess [:supposed place])) guess
          (let [likely (fn [[guess p]] (- (Math/log (double p)) (double ((dearer state guess place [(first (get-in guess [:supposed place])) nil]) look nil))))
                more (- (+ (double (fe/log-sum-exp (mapv likely (by-now state guess place look)))) (arriving state guess place look)))]
            (-> guess (paid more) (update :supposed dissoc place)))))

(defn- arrived
  "The guess once it sees what its place shows, for so many nats. That something was done there in the dark
  tells nothing of what a signal does, so no row has it."
  [state {:keys [frame at own pieces] :as guess} look nats]
  (let [row (if (map? look) (coming state guess [frame at] look) (coming guess [frame at]))
        own-row (if (or (get-in (peek pieces) [1 own]) (place/never-seen? row)) row [nil ::place/first])]
    (if (and (not (place/unseen? row)) (not (senses/several? state)))
      (told-showing state guess row look own-row look look nats true)
      (-> (if (place/unseen? row) (paid guess nats) (told state guess row look [own-row look] nats)) (showing look) (update-in [:places frame] (fnil conj #{}) at)))))

(defn met
  "The places a guess knows of a frame."
  [{:keys [memory frame-ats]} {:keys [places]} id]
  (let [ps (get places id)]
    (if (vector? id)
      (or ps #{})
      (let [fs (if frame-ats (get frame-ats id) (when-let [t (get-in memory [:frames id :table])] (set (keys t))))]
        (cond (empty? ps) (or fs #{})
              (empty? fs) ps
              :else (into fs ps))))))

(defn- met-has? [{:keys [memory frame-ats]} {:keys [places]} id at]
  (or (contains? (get places id) at)
      (and (not (vector? id))
           (if frame-ats
             (contains? (get frame-ats id) at)
             (contains? (get-in memory [:frames id :table]) at)))))

(defn- met-empty? [{:keys [memory frame-ats]} {:keys [places]} id]
  (and (empty? (get places id))
       (or (vector? id)
           (if frame-ats
             (empty? (get frame-ats id))
             (empty? (get-in memory [:frames id :table]))))))

(defn- valid-shifts
  "The shifts by which `frame` and `other` can merge at `at` without colliding any earlier place of `frame` with `other`."
  [state guess frame other at inverted?]
  (let [rules (rules-of state frame) ats (met state guess other) earlier (disj (met state guess frame) at)]
    (vec (distinct (for [to ats
                         shift (topology/origins rules at to ats)
                         :let [back (when inverted? (topology/inverse rules shift))]
                         :when (and (or (not inverted?) back)
                                    (not-any? #(contains? ats (topology/on rules % shift)) earlier))]
                     (if inverted? back shift))))))

(defn unmet
  "The guess at a place that is new to its frame. A new frame may be a part of
  another one that was not seen yet, `:open` tells how likely of which. This might
  have been any place that is known of that one, or one more if that one can have more."
  [state {:keys [frame at open] :as guess}]
  (if-not (senses/several? state)
    (reduce-kv (fn [guess part odds]
                 (let [other (fn [id] (cond (nil? id) nil (= part frame) id (= id frame) part))
                       left (into {} (map (fn [[id p]] [id (if-let [o (other id)] (let [n (count (met state guess o))] (if (topology/more? (rules-of state o) n) (/ (double p) (inc n)) 0.0)) p)])) odds)
                       all (double (reduce + 0.0 (vals left))) nats (- (Math/log all))]
                   (-> guess (assoc-in [:open part] (update-vals left #(/ (double %) all))) (paid nats))))
               guess open)
    (reduce-kv (fn [guess part odds]
                 (if-not (or (= part frame) (contains? odds frame))
                   guess
                   (let [left (into {} (map (fn [[id p]]
                                              [id (if (and id (or (= part frame) (= id frame)))
                                                    (let [other (if (= part frame) id part)
                                                          k (count (valid-shifts state guess frame other at (= id frame)))
                                                          more? (topology/more? (rules-of state other) (count (met state guess other)))]
                                                      (if more? (/ (double p) (inc k)) 0.0))
                                                    p)]))
                                    odds)
                         all (double (reduce + 0.0 (vals left))) nats (- (Math/log all))]
                     (-> guess (assoc-in [:open part] (update-vals left #(/ (double %) all))) (paid nats)))))
               guess open)))

(defn- laid-remap-rows [rows from over as-over led both]
  (let [remap-outs (fn [outs]
                     (if (reduce-kv (fn [_ o _] (if (and (vector? o) (= from (nth o 1))) (reduced true) false)) false outs)
                       (reduce-kv (fn [o out n] (update o (led out) (fnil + 0) n)) {} outs)
                       outs))
        remap-place (fn [place r]
                      (let [r0 (as-over place r)]
                        (reduce-kv (fn [m row outs]
                                     (let [outs' (remap-outs outs)]
                                       (if (identical? outs outs') m (assoc m row outs'))))
                                   r0 r0)))
        base-rows (reduce-kv (fn [m place r]
                               (let [r' (remap-place place r)]
                                 (if (= from (first place))
                                   (-> m (dissoc place) (assoc (over place) r'))
                                   (if (identical? r r') m (assoc m place r')))))
                             rows rows)]
    (if (empty? both) base-rows (reduce-kv (fn [m p [r]] (assoc m p r)) base-rows both))))

(defn- laid-remap-supposed [supposed last' from? over rows]
  (if (empty? supposed)
    supposed
    (into {} (remove (fn [[p [_ n]]]
                       (let [l (get last' p) s (place/since l)]
                         (or (and l (not s)) (< (count s) (long n))))))
          (merge (reduce dissoc (into {} (remove (comp from? key)) supposed) (map over (filter from? (keys rows))))
                 (update-keys (into {} (filter (comp from? key)) supposed) over)))))

(defn- laid-remap-said [said from shift over led]
  (if (empty? said)
    said
    (let [changed? (reduce-kv (fn [_ [[id] _ out] _]
                                (if (or (= id from) (and (vector? out) (= from (nth out 1)))) (reduced true) false))
                              false said)]
      (if-not changed?
        said
        (into {} (map (fn [[[[id :as place] row out] p]] [[(over place) (if (= id from) (row-there row shift) row) (led out)] p])) said)))))

(defn- laid-extra-cost ^double [state {:keys [last rows supposed] :as guess} from over pre-usual]
  (let [g (if pre-usual (assoc guess :usual pre-usual) guess)
        check (fn ^double [p came-rows]
                (if-let [came (when (or (place/since (get last p)) (get supposed p)) (place/found came-rows))]
                  (let [likely (fn [[g w]] (- (Math/log (double w)) (double ((dearer state g p [(first (get-in g [:supposed p])) nil]) came nil))))]
                    (- (+ (double (fe/log-sum-exp (mapv likely (by-now state g p came)))) (arriving state g p came))))
                  0.0))]
    (double (reduce (fn [^double acc [place there]] (+ acc (check there (rows place)) (check place (rows there))))
                    0.0 (for [[id :as place] (keys rows) :when (= id from) :let [there (over place)] :when (rows there)] [place there])))))

(defn- laid
  "The guess with one of its frames laid on another, for as much as it takes to
  say so. The pieces stay what they are, so what leads to them does too, and what
  was said stays said. What is known there, or was found by both, is weighed
  again."
  [{:keys [together] :as state} {:keys [frame at pieces last rows said sizes places open supposed] :as guess} from to shift nats & [pre-usual]]
  (let [rules (rules-of state to) same-rules? (= (place/rules-key (rules-of state from)) (place/rules-key rules))
        from? (comp #{from} first)
        over (fn [[id at :as place]] (if (= id from) [to (topology/on rules at shift)] place))
        as-over (fn [[id] rs] (if (= id from) (as-there rs shift) rs))
        led (fn [out] (if (vector? out) (into [:to] (over (subvec out 1))) out))
        pieces' (mapv (fn [[id piece own :as all]] (if (= id from) [to piece (topology/then rules own shift)] all)) pieces)
        both (into {} (for [[id :as place] (keys rows) :when (= id from) :let [there (over place)] :when (rows there)] [there (apply by-pieces state pieces' there)]))
        rows' (laid-remap-rows rows from over as-over led both)
        last' (let [base-last (reduce-kv (fn [m place l] (if (= from (first place)) (-> m (dissoc place) (assoc (over place) l)) m)) last last)]
                (if (empty? both) base-last (reduce-kv (fn [m p [_ l]] (assoc m p l)) base-last both)))
        said' (laid-remap-said said from shift over led)
        said-places (when (seq said) (into #{} (map ffirst) (keys said)))
        said'-places (when (seq said') (into #{} (map ffirst) (keys said')))
        foretold' (let [ft (:foretold guess)]
                    (if (empty? ft) ft (into {} (comp (map (fn [[place n]] [(over place) n])) (remove #(known-at state (first %)))) ft)))
        new (merge guess {:rows rows' :last last' :supposed (laid-remap-supposed supposed last' from? over rows)
                          :said said' :pieces pieces' :foretold foretold'
                          :sizes (-> (dissoc sizes from) (update to (fnil + 0) (sizes from)))
                          :places (-> (dissoc places from) (update to (fnil into #{}) (map #(topology/on rules % shift)) (places from)))
                          :open (update-vals (dissoc open from) (fn [odds] (if-let [p (get odds from)] (-> (dissoc odds from) (update to (fnil + 0.0) p)) odds)))
                          :frame (first (over [frame at])) :at (peek (over [frame at]))})
        unchanged-rename? (fn [p]
                            (let [p' (over p)]
                              (and same-rules? (not= p p') (not (contains? rows p')) (nil? (together p)) (nil? (together p'))
                                   (or (identical? (rows p) (rows' p')) (= (rows p) (rows' p')))
                                   (= (double (get (:foretold guess) p 0.0)) (double (get (:foretold new) p' 0.0)))
                                   (not (and said-places (contains? said-places p))) (not (and said'-places (contains? said'-places p'))))))
        other (filterv #(and (not (and (= % (over %)) (or (identical? (rows %) (rows' %)) (= (rows %) (rows' %))))) (not (unchanged-rename? %))) (keys rows))
        sum (fn [g ps] (let [g (if pre-usual (assoc g :usual pre-usual) g)] (double (reduce + 0.0 (map #(so-far state g %) ps)))))
        nats (+ (double nats) (laid-extra-cost state guess from over pre-usual))]
    (-> new (update :prior + nats) (update :cost + nats (- (sum new (distinct (map over other))) (sum guess other))))))

(defn- known-again
  "What a guess may become at a place that is new to its frame: that a new frame
  is a part of another one, as this place is known of that. Only the first place
  that is known of both tells, later ones were possible then as well.
  `before` is the guess prior to `unmet` so exact merge priors hold on factored senses."
  [{:keys [memory] :as state} before {:keys [frame at last rows open] :as there}]
  (if-not (senses/several? state)
    (let [look (get last [frame at]) with (get-in memory [:with look] #{}) rules (rules-of state frame)]
      (for [[part odds] open [id p] odds :when (and id (or (= part frame) (= id frame)))
            :let [other (if (= part frame) id part) own (get-in there [:places other])] :when (or own (with other))
            :let [there-looks (reduce (fn [m p] (update m p (fnil into #{}) (place/shown (get rows [other p])))) (get-in memory [:frames other :looks] {}) own)]
            shift (lays rules there-looks {at {[nil ::place/first] {look 1}}}) :let [back (topology/inverse rules shift)]
            :when (and (or back (= part frame)) (let [ats (met state there other)] (not-any? #(and (not= at %) (contains? ats (topology/on rules % shift))) (met state there frame))))]
        (if (= part frame) (laid state there frame id shift (- (Math/log (double p)))) (laid state there part frame back (- (Math/log (double p)))))))
    (for [[part odds] (:open before)
          :when (or (= part frame) (contains? odds frame))
          :let [shifts-for (memoize (fn [other inv?] (valid-shifts state before frame other at inv?)))
                all (double (reduce-kv (fn [s id p]
                                         (+ (double s)
                                            (if (and id (or (= part frame) (= id frame)))
                                              (let [other (if (= part frame) id part)
                                                    k (count (shifts-for other (= id frame)))
                                                    more? (topology/more? (rules-of state other) (count (met state before other)))]
                                                (if more? (/ (double p) (inc k)) 0.0))
                                              (double p))))
                                       0.0 odds))]
          [id p] odds
          :when (and id (or (= part frame) (= id frame)) (pos? (double p)))
          :let [other (if (= part frame) id part)
                inverted? (= id frame)
                shifts (shifts-for other inverted?)
                k (count shifts)]
          :when (pos? k)
          :let [more? (topology/more? (rules-of state other) (count (met state before other)))
                denom (double (if more? (inc k) k))
                nats (- (Math/log all) (Math/log (/ (double p) denom)))]
          shift shifts]
      (if (= part frame)
        (laid state there frame id shift nats (:usual before))
        (laid state there part frame shift nats (:usual before))))))

(defn- lying-there "The frames that may lie at a place that is new to its frame, with how much each tells of what is there and the rows it has there: [[so-much rows] ..]. What the places showed first tells which." [{:keys [memory lying tells has-lying? lying-cache lying-there-cache lying-shown-cache usual-id-cache] :as state} {:keys [rows]} known [id at]]
  (when-not (false? has-lying?)
    (let [rules (rules-of state id)
          shown (or (when lying-shown-cache
                      (let [ring @lying-shown-cache
                            rn (count ring)]
                        (loop [i 0]
                          (when (< i rn)
                            (let [e (nth ring i)]
                              (if (and (= id (nth e 0)) (identical? rows (nth e 1)) (identical? known (nth e 2)))
                                (nth e 3)
                                (recur (inc i))))))))
                    (let [tbl (get-in memory [:frames id :table])
                          sh (reduce (fn [m q]
                                       (if-let [look (or (when rows (place/found (get rows [id q])))
                                                         (when tbl (place/found (get tbl q))))]
                                         (assoc m q look)
                                         m))
                                     {} known)]
                      (when lying-shown-cache
                        (let [r (conj @lying-shown-cache [id rows known sh])]
                          (vreset! lying-shown-cache (if (> (count r) 16) (subvec r 1) r))))
                      sh))
          n-stands (long (get-in memory [:size :stands] 0))
          eff-id (if (vector? id) [:new (peek id)] id)
          u-key (when (senses/several? state)
                  (if usual-id-cache (place/usual-uid usual-id-cache (:usual state)) (:usual state)))
          ltk (when lying-there-cache [eff-id n-stands shown at u-key])]
      (if-let [e (when ltk (find @lying-there-cache ltk))]
        (val e)
        (let [laid-list (if lying-cache
                          (let [lk [eff-id n-stands shown u-key]]
                            (if-let [e (find @lying-cache lk)]
                              (val e)
                              (let [lf (or lying memory/lying)
                                    v (lf (assoc state :rules rules) memory id shown)]
                                (vswap! lying-cache assoc lk v)
                                v)))
                          (lying (within state id) memory id shown))
              these (for [[_ _ other shift _ one] laid-list]
                      [one (get-in memory [:frames other :table (topology/on rules at shift)])])
              res (when (some peek these)
                    (mapv vector ((or tells composition/tells) (mapv (fn [[one rows]] (cond-> one rows (assoc-in [:more at] 1.0))) these) at) (map peek these)))]
          (when ltk (vswap! lying-there-cache assoc ltk res))
          res)))))

(defn- foreseen
  "What a place shows that is new to its frame, as far as other frames that may
  lie there tell, {look how likely}. All that lie there tell it together (`composition`), by what the places
  showed first: what became of one since hides nothing."
  [{:keys [memory] :as state} guess known place]
  (reduce (fn [m [so-much rows]] (reduce (fn [m look] (update m look (fnil + 0.0) (* (double so-much) (double (place/first-look state memory rows look))))) m (keys (get rows [nil ::place/first])))) {}
          (lying-there state guess known place)))

(defn- told-ahead "The same if several senses tell of a place: [left tells looks], how much no other frame tells, how likely a look is by all that do, and which looks these know." [{:keys [memory] :as state} guess known place]
  (let [those (filterv peek (lying-there state guess known place))
        prepped (mapv (fn [[so-much rows]]
                        (let [first-rows (get rows [nil ::place/first])]
                          [(double so-much) rows
                           (when (seq first-rows)
                             (delay (place/prep-first-look-parts state memory (place/by-had (place/parted state {[nil ::place/first] first-rows})))))]))
                      those)]
    [(- 1.0 (double (reduce (fn [^double s [sm]] (+ s (double sm))) 0.0 prepped)))
     (fn [look]
       (if (map? look)
         (let [parts (delay (place/in-parts state [nil ::place/first] look))]
           (reduce (fn [^double p [^double sm _ flp]]
                     (+ p (* sm (if flp
                                  (double (@flp @parts))
                                  (Math/exp (- (place/first-only-cost state memory look)))))))
                   0.0 prepped))
         (reduce (fn [^double p [^double sm rows _]]
                   (+ p (* sm (double (place/first-look state memory rows look)))))
                 0.0 prepped)))
     (into #{} (mapcat #(keys (get (peek %) [nil ::place/first]))) those)]))

(defn arrival
  "What it takes that a place shows a look when the agent comes there, `:nats` as a
  function of the look, and which looks something is `:told` of there. If the place is
  new to its frame, other frames that may lie there tell what it shows, `:gain` is
  what that saves."
  [state guess [id at :as place]]
  (let [row (if (senses/several? state) (coming state guess place (senses/of-place state)) (coming guess place))
        nats (dearer state guess place row)]
    (if (met-has? state guess id at)
      {:nats #(nats % nil) :gain (constantly 0.0) :told (delay (told-of state guess place row))}
     (let [known (met state guess id)]
      (if (senses/several? state)
       (let [[left tells looks] (told-ahead state guess known place)
             gain (if (empty? looks) (constantly 0.0)
                      (fn [look] (let [base (Math/exp (- (double (nats look nil))))]
                                   (Math/log (+ (double left) (/ (double (tells look)) base))))))]
         {:nats #(- (double (nats % nil)) (double (gain %))) :gain gain :told (delay looks)})
       (let [others (foreseen state guess known place) left (- 1.0 (double (reduce + 0.0 (vals others))))
             gain (fn [look] (if (empty? others) 0.0 (Math/log (+ left (/ (double (get others look 0.0)) (place/anywhere state [nil ::place/first] look))))))]
         {:nats #(- (double (nats % nil)) (double (gain %))) :gain gain :told (delay (set (keys others)))}))))))

(defn shows-there "How likely a place shows each look when the agent comes there, {look p}."
  [{:keys [together shows-cache has-lying? usual-id-cache] :as state} {:keys [said usual last] :as guess} [id at :as place]]
  (if (or (nil? shows-cache)
          (and (seq said) (some #(= place (first %)) (keys said)))
          (and has-lying? (not (met-has? state guess id at))))
    (let [{:keys [nats told]} (arrival state guess place)] (likely-looks state @told nats))
    (if (senses/several? state)
      (let [t (together place)
            rows (get-in guess [:rows place] {})
            row (coming state guess place (senses/of-place state))
            uid (if usual-id-cache
                  (if (and (empty? rows) (= [nil ::place/first] row))
                    [::ab (place/any-by-uid usual-id-cache usual)]
                    (place/usual-uid usual-id-cache usual))
                  usual)
            k [::ms id (when t place) rows uid row]]
        (if-let [e (find @shows-cache k)]
          (val e)
          (let [{:keys [nats told]} (arrival state guess place)
                v (likely-looks state @told nats)]
            (vswap! shows-cache assoc k v)
            v)))
      (let [t (together place) rows (get-in guess [:rows place] {}) last-v (get last place)
            k (if (and (nil? t) (empty? rows) (nil? last-v) (not has-lying?))
                [:empty id]
                (let [row (coming guess place) rules (rules-of state id)
                      u (place/usual-of (assoc state :usual usual :rules rules) usual rules (assoc (dissoc rows row) row {}))]
                  [id (when t place) rows u last-v]))]
        (if-let [e (find @shows-cache k)]
          (val e)
          (let [{:keys [nats told]} (arrival state guess place)
                v (likely-looks state @told nats)]
            (vswap! shows-cache assoc k v)
            v))))))

(defn- sense-since
  "If `sense` was seen at `place` earlier in this visit, returns [was-v signals] where `signals` are the
  signals given while staying at `place` since that moment (or `[nil]` if the agent left and came back).
  nil if `sense` was never seen at `place` in this visit."
  [{:keys [trail] :as state} {:keys [way] :as guess} place sense]
  (let [n (min (count trail) (count way))]
    (loop [i (- n 2) sigs [] left? false]
      (when (>= i 0)
        (let [at-i (was-at state guess i)]
          (if (= at-i place)
            (let [shown-i (second (nth trail i))]
              (if (and (map? shown-i) (contains? shown-i sense))
                [(get shown-i sense) (if left? [nil] (vec (rseq sigs)))]
                (recur (dec i) (if left? sigs (conj sigs (first (nth trail (inc i))))) left?)))
            (recur (dec i) sigs true)))))))

(defn- evolve-sense
  "Distribution {v p} for a missing `sense` that was `was-v` at `place` before `signals`."
  [state guess place sense was-v signals]
  (let [met-v (disj (into #{was-v} (keep #(get % sense)) (met-there state guess place)) :other)
        others (max 1 (- (inc (long (senses/how-many state sense))) (count met-v)))
        step-dist (fn [dist sig]
                    (let [acc (reduce-kv
                                (fn [m cur p]
                                  (let [row (row-there (place/row {sense cur} sig nil) (lies guess))
                                        nats (dearer state guess place row)
                                        cands (conj met-v :other)
                                        raw (mapv (fn [v] [v (* (double p) (if (= :other v) others 1.0) (Math/exp (- (double (nats {sense v} nil)))))]) cands)
                                        tot (double (reduce + 0.0 (map second raw)))]
                                    (if (pos? tot)
                                      (reduce (fn [m [v w]] (update m v (fnil + 0.0) (* (double p) (/ (double w) tot)))) m raw)
                                      (update m cur (fnil + 0.0) p))))
                                {} dist)]
                      acc))]
    (reduce step-dist {was-v 1.0} signals)))

(defn filled-in
  "How likely what is there shows each look now that the guess has the agent at a place, {look p}. If some senses told
  nothing of it that is as they tell of it since they were last seen there in this visit, or at other times, and as what the others tell now goes with it."
  [state {:keys [last] :as guess} place]
  (let [look (get last place) missing (when (map? look) (remove (partial contains? look) (senses/of-place state)))]
    (if (empty? missing) {look 1.0}
        (let [row [nil ::place/first] told (delay (told-of state guess place row)) nats (memoize (let [nats (dearer state guess place row)] #(nats % nil)))]
          (reduce (fn [ways sense]
                    (if-let [[was-v sigs] (sense-since state guess place sense)]
                      (let [dist (evolve-sense state guess place sense was-v sigs)
                            all (for [[shown p] ways [v q] dist :when (pos? (double q))] [(assoc shown sense v) (* (double p) (double q))])
                            whole (double (reduce + 0.0 (map second all)))]
                        (into {} (map (fn [[l p]] [l (/ (double p) whole)])) (take 64 (sort-by (comp - second) all))))
                      (let [looks (disj (into #{} (keep #(get % sense)) @told) :other) others (max 1 (- (inc (long (senses/how-many state sense))) (count looks)))
                            all (for [[shown p] ways look (conj looks :other) :let [now (assoc shown sense look)]] [now (* (double p) (if (= :other look) others 1.0) (Math/exp (- (double (nats shown)) (double (nats now)))))])
                            whole (double (reduce + 0.0 (map second all)))]
                        (into {} (map (fn [[look p]] [look (/ (double p) whole)])) (take 64 (sort-by (comp - second) all))))))
                  {look 1.0} missing)))))

;; In the dark a guess goes on where a signal leads as it does in thought. What the place shows
;; where the agent is then is only asked once another signal is given there, or if somebody wants
;; to know: that is `:supposed`, and paid for. No row ever tells of it.

(defn may-show
  "The looks that a sense of the agent may tell after a signal by a guess, for what it `was`, {look p}, by
  a `row` of that as the frame calls it, `nats` telling what each takes."
  [{:keys [known] :as state} {:keys [frame at usual] :as guess} sense was [_ as-called :as row] nats]
  (let [place [frame at]] ; what anything tells that it may be, and all others as one
    (spread (senses/how-many state sense) (into #{was} (mapcat keys) (list* (place/came-of state (get-in guess [:rows place]) row) (place/came-of state (known place) row) (get usual [sense was as-called]) (map #(place/came-of state % row) (that-may-stand state guess place))))
            #(nats % nil))))

(defn- so-likely
  "How likely it is that a sense of the agent tells a look after a signal that it was not known to be
  able to, if it told an `:other` one before: none of `these`. That may be it, and then it stayed."
  [state sense look these nats]
  (let [by #(Math/exp (- (double (nats % nil)))) is (if (contains? these look) 0.0 (/ 1.0 (max 1.0 (- (inc (double (senses/how-many state sense))) (count these)))))]
    (+ (* is (by :other)) (* (- 1.0 is) (by look)))))

(defn goes-on
  "What the agent may have after a signal and what it had then, by a guess that supposes what it `has`,
  if not all that it ever had is told: [[all {sense look} how-likely {sense #{look ..}}] ..], `all` being
  all that this signal may go by. How likely each is counts in what it `:gets` and what is `:brought`."
  [{:keys [had gets brought] :as state} {:keys [frame at mine] :as guess} signal]
  (let [place [frame at] shows (shows-now guess place) sev? (senses/several-own? state)
        row-of (fn [of had] (row-there (place/row (into [shows] of) signal had) (lies guess)))]
    (for [[has p these] (or mine [[had 1.0 {}]]) :let [[all] (had-by (assoc state :had has) guess signal)
                                                      ordered (vec (senses/in-order (keys has)))
                                                      by-chance (reduce-kv (fn [p what value] (* (double p) (Math/exp (- (double ((dearer state guess place (row-of [what] all)) value nil)))))) p brought)]
          [now p these] (reduce (fn [ways sense]
                                  (let [was (get has sense) now (get gets sense)]
                                    (if-not sev?
                                      (let [row (row-of [sense was] (dissoc all sense)) nats (dearer state guess place row)]
                                        (if now (let [q (if (= :other was) (so-likely state sense now (get these sense #{}) nats) (Math/exp (- (double (nats now nil)))))] (map (fn [[has p these]] [(assoc has sense now) (* (double p) (double q)) (dissoc these sense)]) ways))
                                            (let [shows (may-show state guess sense was row nats) told (disj (set (keys shows)) :other)]
                                              (for [[has p these] ways [look q] shows]
                                                [(assoc has sense look) (* (double p) (double q)) (cond (not= :other look) (dissoc these sense) (= :other was) these :else (assoc these sense told))]))))
                                      (let [prevs (vec (take-while #(not= % sense) ordered))]
                                        (mapcat (fn [[has-after p these]]
                                                  (let [now-own (reduce (fn [m prev] (let [v (get has-after prev)] (if (and (some? v) (not= :other v)) (assoc m [::place/now prev] v) m))) {} prevs)
                                                        row (row-of [sense was] (merge (dissoc all sense) now-own))
                                                        nats (dearer state guess place row)]
                                                    (if now
                                                      (let [q (if (= :other was) (so-likely state sense now (get these sense #{}) nats) (Math/exp (- (double (nats now nil)))))]
                                                        [[(assoc has-after sense now) (* (double p) (double q)) (dissoc these sense)]])
                                                      (let [shows (may-show state guess sense was row nats) told (disj (set (keys shows)) :other)]
                                                        (for [[look q] shows]
                                                          [(assoc has-after sense look) (* (double p) (double q)) (cond (not= :other look) (dissoc these sense) (= :other was) these :else (assoc these sense told))])))))
                                                ways)))))
                                [[(reduce dissoc gets (keys has)) by-chance these]] ordered)]
      [all now p these])))

(defn once-gone-on
  "How surprising an outcome of the signal is where it was given, and what the agent may have then, as
  functions of the outcome, by the ways in which it `goes-on` and what `by` tells for each that the
  signal may go by. If nothing is `missing?` any more nothing is supposed."
  [ways by missing?]
  (let [whole (double (reduce + 0.0 (map #(nth % 2) ways))) by (into {} (map (fn [all] [all (by all)])) (distinct (map first ways)))
        with (fn [out p] (let [so (update-vals by (fn [nats] (Math/exp (- (double (nats out p))))))] (map (fn [[all has q these]] [has (* (/ (double q) whole) (double (so all))) these]) ways)))]
    [(if (next by) (fn [out p] (- (Math/log (likely-in-all (with out p))))) (val (first by)))
     (fn [out p] (when missing? (most-of (as-one-way (with out p)))))]))

(defn in-the-dark? "Whether a guess has it that nobody saw what the place shows where the agent is: nothing told of that, or only some senses, or what they told is not so." [{:keys [way]}] (nil? (peek way)))

(def unseen-too "What the row is called by that tells what a place shows once a signal was given there in the dark." [::place/from ::place/unseen])

(defn- as-if
  "The guess as if the place where it is shows this look now, which is so likely. A signal is given there, and nobody sees what for."
  [state {:keys [frame at last] :as guess} look p]
  (let [here [frame at] was (get last here) {:keys [last] :as now} (if (= unseen-too (peek (place/since was))) guess (left-as state guess here (place/reached was unseen-too)))]
    (-> now (paid (- (Math/log (double p)))) (assoc-in [:supposed here] [look (count (place/since (get last here))) []]))))

(defn from-the-dark "What a guess may be once a signal is given where it is in the dark." [state {:keys [frame at supposed] :as guess}]
  (let [here [frame at]] (mapv (fn [[look p]] (as-if state guess look p)) (if-let [[look] (get supposed here)] {look 1.0} (likelier (shows-there state guess here))))))

(defn- into-the-dark
  "What a guess may be once it came to a place in the dark. That is one, unless something may have changed
  there before that nobody saw."
  [state {:keys [frame at last supposed] :as guess}]
  (let [here [frame at]]
    (if-not (or (place/since (get last here)) (get supposed here)) [guess]
            (for [[was p] (likelier (by-now state guess here)) :let [[look n] (get-in was [:supposed here]) row [look nil] nats (dearer state was here row)]
                  [look q] (likelier (likely-looks state (told-of state was here row) #(nats % nil)))]
              (-> guess (paid (- (Math/log (* (double p) (double q))))) (assoc-in [:supposed here] [look n []]))))))

(defn- apply-pre-merge
  "Materializes a `known-again` merge from a precomputed `base-laid` entry when `gain` is 0 and `fast?`."
  [{:keys [base-laid target row-k df]} there look]
  (let [cost (+ (double (:cost base-laid)) (double (df look nil)))
        pieces (:pieces base-laid)
        k (dec (count pieces))
        own (:own base-laid)
        entry (nth pieces k)
        pm (nth entry 1)
        om (get pm own)
        rm (get om [nil ::place/first])
        om' (-> (or om {})
                (assoc [nil ::place/first] (assoc (or rm {}) look (inc (long (get rm look 0)))))
                (assoc [nil ::place/left] {look 1}))
        pieces' (assoc pieces k (assoc entry 1 (assoc pm own om')))]
    (assoc base-laid
           :cost cost
           :usual (:usual there)
           :rows (inc-in-rows (:rows base-laid) target row-k look)
           :last (assoc (:last base-laid) target look)
           :pieces pieces'
           :way (conj (:way base-laid) [k own])
           :places (update-in (:places base-laid) [(:frame base-laid)] (fnil conj #{}) (:at base-laid)))))

(defn- may-after-merge?
  "Fast O(1) pre-check of `may?` after merging `from` into `to` at `shift` landing at `target`,
  returning true, false, or `:unknown` if `may?` has no structured `:may-key`."
  [state unm may? from to shift target]
  (let [mk (:may-key (meta may?))]
    (cond
      (= :any mk) true
      (nil? mk) :unknown
      (= :same (first mk))
      (let [w (was-at state unm (second mk))]
        (if (nil? w)
          (nil? target)
          (let [w' (if (= from (first w)) [to (topology/on (rules-of state to) (second w) shift)] w)]
            (= target w'))))
      (= :apart (first mk))
      (let [to-rules (rules-of state to)]
        (not-any? (fn [m]
                    (when-let [w (was-at state unm m)]
                      (let [w' (if (= from (first w)) [to (topology/on to-rules (second w) shift)] w)]
                        (= target w'))))
                  (second mk)))
      :else :unknown)))

(defn- finding-known [state guess here look may? [nats went-ac as-told]]
  (when (may? guess here)
    (let [guess' (if nats guess (found-now state guess here look))
          told (if (and went-ac (identical? guess' guess) (senses/several? state))
                 (let [row (if (map? look) (coming state guess here look) (coming guess here))
                       df (or (get @went-ac row) (let [f (dearer state guess here row)] (vswap! went-ac assoc row f) f))]
                   (double (df look nil)))
                 (arriving state guess' here look))]
      [(as-told guess' told)])))

(defn- finding-new-laid [state [guess there unm] look may? merges]
  (if merges
    (keep (fn [{:keys [from to shift nats pre-u target mat]}]
            (let [ok (may-after-merge? state unm may? from to shift target)]
              (when-not (false? ok)
                (let [{:keys [fast? base-laid] :as m} @mat]
                  (when (or (true? ok) (may? base-laid target))
                    (if fast? (apply-pre-merge m there look) (laid state there from to shift nats pre-u)))))))
          merges)
    (filter (fn [{:keys [frame at] :as laid}] (may? laid [frame at])) (known-again state guess there))))

(defn- finding
  "What a guess may become once it sees what the place shows where it is. How much that takes is told
  by when it was there last. But it may be what a signal did that was given there in the dark, for so many `nats`."
  [state {:keys [frame at] :as guess} look may? & [nats pre-new went-ac]]
  (let [here [frame at]
        as-told (fn [g told] (cond-> (arrived state g look told) nats (paid (- (double nats) (double told))) (get-in g [:supposed here]) (update :supposed dissoc here)))]
    (cond
      (or (met-has? state guess frame at) (met-empty? state guess frame))
      (finding-known state guess here look may? [nats went-ac as-told])

      (and (nil? pre-new) (false? (:has-lying? state)) (not (senses/several? state)))
      (let [there (as-told (unmet state guess) (arriving state guess here look))]
        (if (empty? (:open there))
          (if (may? guess here) [there] [])
          (concat (when (may? guess here) [there]) (filter (fn [{:keys [frame at] :as laid}] (may? laid [frame at])) (known-again state guess there)))))

      :else
      (let [{told :nats :keys [gain]} (or (:arrival pre-new) (arrival state guess here))
            gain (double (gain look))
            unm (or (:unmet pre-new) (unmet state guess))
            there (cond-> (as-told unm (told look)) (not (zero? gain)) (assoc-in [:foretold here] gain))
            merges (when (and (nil? nats) (zero? gain) (:merges pre-new)) @(:merges pre-new))]
        (concat (when (may? guess here) [there]) (finding-new-laid state [guess there unm] look may? merges))))))

(defn- still-the-other
  "What it takes that a place shows the look after a signal of a row, `nats` telling what an outcome takes. If only
  that it is some look that was never met there was `:supposed`, it may have been this one all along on any subset of senses."
  [state guess place [was] look nats]
  (let [ways (when (senses/unmet? was) (senses/all-along-ways state was look (met-there state guess place)))]
    (if-not (seq ways) (double (nats look nil))
            (- (double (fe/log-sum-exp (mapv (fn [[_ as-if p]] (- (Math/log (double p)) (double (nats as-if nil)))) ways)))))))

(defn- staying
  "What a guess may become if the signal let the agent stay, and it shows the look, or any if nobody
  sees that. `row` tells what came of the signal, `own-row` as its last piece has that, and `nats` what an outcome takes."
  [{:keys [saw? by-seen may-have] :as state} {:keys [frame at] :as guess} [row own-row] nats look may?]
  (cond saw? (when (may? guess [frame at])
               (if (and (nil? by-seen) (nil? may-have) (not (senses/several? state)))
                 [(told-showing state guess row look own-row look look (nats look nil) false)]
                 [(-> (gave state guess row look [own-row look] (nats look nil)) (showing look))]))
        look (finding state (has-now state guess look) look may? (still-the-other state guess [frame at] row look nats))
        :else (let [here [frame at]
                    ways (likelier (likely-looks state (told-of state guess here row) #(nats % nil)))]
                (if (:may-have state)
                  (map (fn [[look p]] (as-if state (has-now state guess look) look p)) ways)
                  (let [was (get (:last guess) here)
                        now (if (= unseen-too (peek (place/since was)))
                              guess
                              (left-as state guess here (place/reached was unseen-too)))
                        n-since (count (place/since (get (:last now) here)))]
                    (mapv (fn [[look p]]
                            (-> now (paid (- (Math/log (double p)))) (assoc-in [:supposed here] [look n-since []])))
                          ways))))))

(defn- prep-step-res [state guess signal prep]
  (if-let [s (when prep (:s prep))]
    (or (nth @s 0)
        (let [r (step-to state guess signal)]
          (vswap! s assoc 0 r)
          r))
    (if (and prep (contains? prep :step-res))
      (let [x (:step-res prep)] (if (delay? x) @x x))
      (step-to state guess signal))))

(defn- prep-went [state guess nats signal own-row row saw? prep]
  (if-let [s (when prep (:s prep))]
    (let [idx (if saw? 1 2)
          v (nth @s idx)]
      (if (some? v)
        (when-not (identical? ::none v) v)
        (let [[to own] (prep-step-res state guess signal prep)
              g (when (vector? to)
                  (assoc (gave (if saw? state (assoc state :saw? false)) guess row :step [own-row :step] (nats :step nil)) :at to :own own))]
          (vswap! s assoc idx (if (some? g) g ::none))
          g)))
    (if (and prep (:went prep))
      (if saw? @(:went prep) @(:went-unseen prep))
      (let [[to own] (prep-step-res state guess signal prep)]
        (when (vector? to)
          (assoc (gave state guess row :step [own-row :step] (nats :step nil)) :at to :own own))))))

(defn- prep-went-new [state went prep]
  (if-let [s (when prep (:s prep))]
    (let [v (nth @s 3)]
      (if (some? v)
        (when-not (identical? ::none v) v)
        (let [here [(:frame went) (:at went)]
              wn (when-not (or (met-has? state went (:frame went) (:at went)) (met-empty? state went (:frame went)))
                   {:unmet (unmet state went) :arrival (arrival state went here) :merges nil})]
          (vswap! s assoc 3 (if (some? wn) wn ::none))
          wn)))
    (when (and prep (:went-new prep)) @(:went-new prep))))

(defn- skip-went-step? [state {:keys [frame] :as guess} signal may? prep]
  (when-let [only-fn (:only-place (meta may?))]
    (let [only-target (only-fn guess)
          to (first (prep-step-res state guess signal prep))]
      (or (not (vector? to))
          (and (not= [frame to] only-target)
               (or (empty? (:open guess))
                   (met-has? state guess frame to)
                   (met-empty? state guess frame)))))))

(defn onward
  "What a guess may become if `signal` was followed by the look within the frame.
  `nats` tells what an outcome takes, and `may?` whether a guess may have the
  agent at a place now. Without a look nobody saw where it is."
  ([state guess nats signal look may?]
   (onward state guess nats signal look may? nil))
  ([{:keys [had saw? by-seen may-have] :as state} {:keys [at frame] :as guess} nats signal look may? prep]
   (let [own-row (if (and prep (:own-row prep)) (:own-row prep) (place/row (shows-now guess [frame at]) signal had))
         row (if (and prep (:row prep)) (:row prep) (row-there own-row (lies guess)))
         went (when-not (and look (skip-went-step? state guess signal may? prep))
                (prep-went state guess nats signal own-row row saw? prep))
         out (transient [])]
     (if saw?
       (when (may? guess [frame at])
         (conj! out (cond
                      (and (nil? by-seen) (nil? may-have) (not (senses/several? state)))
                      (told-showing state guess row look own-row look look (nats look nil) false)

                      (and (nil? by-seen) (nil? may-have))
                      (let [g (once-more state guess [frame at] row look)
                            pieces (:pieces guess) k (dec (count pieces)) own (:own guess)]
                        (assoc g :cost (+ (double (:cost g)) (double (nats look nil)))
                               :pieces (inc-in-piece-left pieces own own-row look look)
                               :last (assoc (:last guess) [frame at] look) :way (conj (:way guess) [k own])))

                      :else
                      (-> (gave state guess row look [own-row look] (nats look nil)) (showing look)))))
       (doseq [g (staying state guess [row own-row] nats look may?)] (conj! out g)))
     (when went
       (if look
         (doseq [g (finding state went look may? nil (when (and prep saw?) (prep-went-new state went prep)) (when (and prep saw?) (:went-arrive-cache prep)))]
           (conj! out g))
         (doseq [g (into-the-dark state went)] (conj! out g))))
     (persistent! out))))

(defn- onward-went-known-costs! [out state went here look may? went-ac]
  (when (may? went here)
    (if (or (place/since (get-in went [:last here])) (get-in went [:supposed here]))
      (doseq [g (finding state went look may? nil nil went-ac)] (conj! out (double (:cost g))))
      (let [told (if (and went-ac (senses/several? state))
                   (let [r (if (map? look) (coming state went here look) (coming went here))
                         df (or (get @went-ac r) (let [f (dearer state went here r)] (vswap! went-ac assoc r f) f))]
                     (double (df look nil)))
                   (arriving state went here look))]
        (conj! out (+ (double (:cost went)) told))))))

(defn- onward-went-new-costs! [out state went here look may? prep]
  (let [pre-new (when prep (prep-went-new state went prep))
        went-ac (when prep (:went-arrive-cache prep))]
    (if (empty? (:open went))
      (when (may? went here)
        (let [told (if (and (nil? pre-new) (false? (:has-lying? state)) (not (senses/several? state)))
                     (arriving state went here look)
                     (double ((:nats (or (:arrival pre-new) (arrival state went here))) look)))]
          (conj! out (+ (double (:cost went)) told))))
      (let [merges (when (:merges pre-new) @(:merges pre-new))
            gain (when merges (double ((:gain (:arrival pre-new)) look)))]
        (if (and merges (zero? gain))
          (let [unm (:unmet pre-new)
                told-fn (:nats (:arrival pre-new))
                there-lazy (delay (arrived state unm look (double (told-fn look))))]
            (when (may? went here) (conj! out (+ (double (:cost unm)) (double (told-fn look)))))
            (doseq [{:keys [from to shift nats pre-u target mat]} merges
                    :let [ok (may-after-merge? state unm may? from to shift target)]
                    :when (not (false? ok))]
              (let [{:keys [fast? base-laid df]} @mat]
                (when (or (true? ok) (may? base-laid target))
                  (if fast?
                    (conj! out (+ (double (:cost base-laid)) (double (df look nil))))
                    (conj! out (double (:cost (laid state @there-lazy from to shift nats pre-u)))))))))
          (doseq [g (finding state went look may? nil pre-new went-ac)]
            (conj! out (double (:cost g)))))))))

(defn onward-costs
  "Exact raw `:cost` vector of `(onward state guess nats signal look may? prep)` for non-nil `look`
  without allocating child guesses or running `once-more` / `noted-in-parts` when not needed."
  [{:keys [saw?] :as state} {:keys [at frame cost] :as guess} nats signal look may? prep]
  (if-not saw?
    (mapv :cost (onward state guess nats signal look may? prep))
    (let [out (transient [])
          _ (when (may? guess [frame at]) (conj! out (+ (double cost) (double (nats look nil)))))
          went (when-not (skip-went-step? state guess signal may? prep)
                 (let [own-row (if (and prep (:own-row prep)) (:own-row prep) (place/row (shows-now guess [frame at]) signal (:had state)))
                       row (if (and prep (:row prep)) (:row prep) (row-there own-row (lies guess)))]
                   (prep-went state guess nats signal own-row row true prep)))]
      (when went
        (let [w-frame (:frame went) w-at (:at went) here [w-frame w-at]]
          (if (or (met-has? state went w-frame w-at) (met-empty? state went w-frame))
            (onward-went-known-costs! out state went here look may? (when prep (:went-arrive-cache prep)))
            (onward-went-new-costs! out state went here look may? prep))))
      (persistent! out))))

(defn- begins
  "The guess with the next piece, at a place. `open` tells what a new frame may
  be a part of."
  [guess frame at open]
  (cond-> (-> guess (assoc :frame frame :at at :own at) (update :pieces conj [frame {} nil]) (update-in [:sizes frame] (fnil inc 0)))
    open (assoc-in [:open frame] open)))

(defn- by-news
  "The memory with how often something new comes as a guess tells it by now: so
  many of its pieces are in frames that were new."
  ([memory guess] (by-news nil memory guess))
  ([cache {:keys [size] :as memory} {:keys [sizes pieces]}]
   (let [times (count pieces)
         fresh (reduce-kv (fn [^long c k _] (if (vector? k) (inc c) c)) 0 sizes)]
     (if cache
       (let [k [times fresh]]
         (or (get @cache k)
             (let [n (double (get size :met 0))
                   m (update-in memory [:news :met] (fn [odds] (fe/belief (mapv (fn [p new] (- (+ (Math/log (double p)) (* fresh (Math/log (double new)))) (place/rising (+ n (double new)) times))) odds news))))]
               (vswap! cache assoc k m)
               m)))
       (let [n (double (get size :met 0))]
         (update-in memory [:news :met] (fn [odds] (fe/belief (mapv (fn [p new] (- (+ (Math/log (double p)) (* fresh (Math/log (double new)))) (place/rising (+ n (double new)) times))) odds news)))))))))

(defn- choices-single [{:keys [memory rulesets by-news-cache] :as state} {:keys [sizes] :as guess} times]
  (let [e0 (first sizes) id0 (key e0) sz0 (long (val e0)) ats0 (met state guess id0)
        ck [::ch1 times (if (vector? id0) 1 0) id0 sz0 (count ats0)]]
    (if-let [[p0 new-vec] (get @by-news-cache ck)]
      {:each {id0 [ats0 p0]} :new new-vec}
      (let [memory (by-news by-news-cache memory guess)
            n (+ (long (get-in memory [:size :met] 0)) (long times))
            r0 (rules-of state id0)
            p0 (dest r0 memory n (+ (long (get-in memory [:frames id0 :size :met] 0)) sz0) (count ats0))
            had {(:shape r0) 1}
            new-vec (mapv (fn [{:keys [names] :as rules}]
                            (let [p-nil (* (dest links-only memory n nil 0) (Math/exp (- (which-rules state had rules))))
                                  same? (and (seq names) (topology/same? rules r0))
                                  new (if same? (+ p-nil (double p0)) p-nil)]
                              {:likely new :open (when same? {nil (/ p-nil new) id0 (/ (double p0) new)})}))
                          rulesets)]
        (vswap! by-news-cache assoc ck [p0 new-vec])
        {:each {id0 [ats0 p0]} :new new-vec}))))

(defn- choices-build-new [{:keys [rulesets] :as state} memory n ids ps]
  (let [had (frequencies (map #(:shape (rules-of state %)) ids))]
    (mapv (fn [{:keys [names] :as rules}]
            (let [parts (into {nil (* (dest links-only memory n nil 0) (Math/exp (- (which-rules state had rules))))}
                              (when (seq names) (keep (fn [[id p]] (when (topology/same? rules (rules-of state id)) [id p])) ps)))
                  new (double (reduce + 0.0 (vals parts)))]
              {:likely new :open (when (next parts) (update-vals parts #(/ (double %) new)))}))
          rulesets)))

(defn- choices-multi [{:keys [memory been by-news-cache] :as state} {:keys [sizes] :as guess} times]
  (let [full-k (when by-news-cache [::ch-full times sizes (:places guess)])]
    (or (when full-k (get @by-news-cache full-k))
        (let [fresh-n (reduce-kv (fn [^long c k _] (if (vector? k) (inc c) c)) 0 sizes)
              ids (let [s (keys sizes)] (if (empty? been) (vec s) (into (vec s) (remove #(contains? sizes %)) been)))
              ats-map (reduce (fn [m id] (assoc m id (met state guess id))) {} ids)
              ck (when by-news-cache [::choices times fresh-n (mapv (fn [id] [id (long (get sizes id 0)) (count (get ats-map id))]) ids)])
              res (if-let [[ps new-vec] (when ck (get @by-news-cache ck))]
                    {:each (reduce-kv (fn [m id ats] (assoc m id [ats (get ps id)])) {} ats-map) :new new-vec}
                    (let [memory (by-news by-news-cache memory guess)
                          n (+ (long (get-in memory [:size :met] 0)) (long times))
                          ps (reduce (fn [m id]
                                       (assoc m id (dest (rules-of state id) memory n
                                                         (+ (long (get-in memory [:frames id :size :met] 0)) (long (get sizes id 0)))
                                                         (count (get ats-map id)))))
                                     {} ids)
                          new-vec (choices-build-new state memory n ids ps)]
                      (when ck (vswap! by-news-cache assoc ck [ps new-vec]))
                      {:each (reduce-kv (fn [m id ats] (assoc m id [ats (get ps id)])) {} ats-map) :new new-vec}))]
          (when full-k (vswap! by-news-cache assoc full-k res))
          res))))

(defn- choices
  "Where a way may lead that nothing is known of: `:each` {frame [places, how
  likely each]}, and `:new` how likely to none that is known, for each of the rules
  it may have. That is a frame of its own for now, `:open` tells how likely it is a
  part of which one, nil for none."
  [{:keys [been by-news-cache] :as state} {:keys [sizes pieces] :as guess}]
  (let [times (count pieces)]
    (if (and by-news-cache (empty? been) (= 1 (count sizes)))
      (choices-single state guess times)
      (choices-multi state guess times))))

(defn- fresh
  "The frames that are new to a guess, one for all rules it may have: [[frame origin
  how-likely open] ..]."
  [{:keys [rulesets]} {:keys [pieces]} {:keys [new]}]
  (map-indexed (fn [i {:keys [likely open]}] [[:new (count pieces) i] (topology/origin (nth rulesets i)) likely open]) new))

(defn ways-on
  "Where a signal may lead if no step does, which leads `to` that place: the `choices`, with what came of the `row`
  so far, `:known`, and how much is `:left` for each place that no way was said to lead to.
  What leads back `here` did not lead on, and where a step leads it was the step, so these
  are `:none`. What was said of ways from here stays said, the others share the rest."
  ([state guess row to]
   (ways-on state guess row to nil))
  ([state {:keys [at frame said] :as guess} row to gone-known]
   (let [here [frame at]
         [gone known-here] (if gone-known
                             gone-known
                             (let [k-rows ((:known state) here)]
                               [(place/came-of state (get-in guess [:rows here]) row)
                                (when k-rows (place/came-of state k-rows row))]))
         none (cond-> #{here} (vector? to) (conj [frame to]))
         {:keys [each] :as may-be} (choices state guess)
         known (cond (nil? known-here) (or gone {}) (nil? gone) known-here :else (merge known-here gone))
         now (fn ^double [[id to]] (let [[ats p] (each id)] (if (contains? ats to) (double p) 0.0)))]
     (if-not (some-vec-key? gone)
       (let [sub (+ (now here) (if (and (vector? to) (not= to at)) (now [frame to]) 0.0))]
         (assoc may-be :known known :none none :left (/ 1.0 (- 1.0 sub))))
       (let [before (filter vector? (keys gone))]
         (assoc may-be :known known :none none
                :left (/ (- 1.0 (double (reduce + 0.0 (map #(get said [here (place/led-by row) %] 0.0) before))))
                         (- 1.0 (double (reduce + 0.0 (map now (into none (map #(subvec % 1)) before))))))))))))

(defn- elsewhere-min-so [state {:keys [cost] :as guess} nats here row prep]
  (let [s-arr (when prep (:s prep))]
    (cond
      s-arr (or (nth @s-arr 4)
                (let [gone-here (place/came-of state (get-in guess [:rows here]) row)
                      k-rows ((:known state) here)
                      known-here (when k-rows (place/came-of state k-rows row))
                      v [(if (or (some-vec-key? gone-here) (some-vec-key? known-here)) (double cost) (+ (double cost) (double (nats [:to ::none nil] 1.0))))
                         [gone-here known-here]]]
                  (vswap! s-arr assoc 4 v) v))
      (and prep (:min-link-so prep)) [(double @(:min-link-so prep)) nil]
      :else (let [gone-here (place/came-of state (get-in guess [:rows here]) row)
                  k-rows ((:known state) here)
                  known-here (when k-rows (place/came-of state k-rows row))]
              [(if (or (some-vec-key? gone-here) (some-vec-key? known-here)) (double cost) (+ (double cost) (double (nats [:to ::none nil] 1.0))))
               [gone-here known-here]]))))

(defn- elsewhere-ways-fresh [state guess [signal row step-to-at gone-known] [only-fn prep]]
  (let [s-arr (when prep (:s prep))]
    (cond
      s-arr (let [wf (or (nth @s-arr 5)
                         (let [st-at (or step-to-at (first (prep-step-res state guess signal prep)))
                               w (ways-on state guess row st-at gone-known)
                               pair [w (vec (fresh state guess w))]]
                           (vswap! s-arr assoc 5 pair) pair))]
              [(nth wf 0) (when-not only-fn (nth wf 1))])
      (and prep (:ways prep)) [@(:ways prep) (when-not only-fn @(:fresh prep))]
      :else (let [st-at (or step-to-at (first (prep-step-res state guess signal prep)))
                  w (ways-on state guess row st-at gone-known)]
              [w (when-not only-fn (fresh state guess w))]))))

(defn- make-el-nats-to [nats prep]
  (let [s-arr (when prep (:s prep))
        el-nc (cond s-arr (or (nth @s-arr 6) (let [v (volatile! {})] (vswap! s-arr assoc 6 v) v))
                    prep (:el-nats-cache prep)
                    :else nil)
        any-cache (when (nil? el-nc) (volatile! {}))]
    (fn ^double [id to p]
      (if el-nc
        (let [k [id to p]]
          (if-let [c (get @el-nc k)] (double c) (let [c (double (nats [:to id to] p))] (vswap! el-nc assoc k c) c)))
        (if (nil? to)
          (if-let [c (get @any-cache p)] (double c) (let [c (double (nats [:to id nil] p))] (vswap! any-cache assoc p c) c))
          (double (nats [:to id to] p)))))))

(defn- elsewhere-init [{:keys [had] :as state} {:keys [at frame cost] :as guess} nats signal may? [^double most prep]]
  (when (< (double cost) most)
    (let [here [frame at]
          only-fn (:only-place (meta may?))
          only-target (when only-fn (only-fn guess))]
      (when-not (and only-fn (or (nil? only-target) (= only-target here)))
        (let [own-row (if (and prep (:own-row prep)) (:own-row prep) (place/row (shows-now guess here) signal had))
              row (if (and prep (:row prep)) (:row prep) (row-there own-row (lies guess)))
              step-to-at (when only-fn (first (prep-step-res state guess signal prep)))]
          (when-not (and only-fn (vector? step-to-at) (= only-target [frame step-to-at]))
            (let [[min-so gone-known] (elsewhere-min-so state guess nats here row prep)]
              (when (<= (double min-so) most)
                (let [[ways fresh-frames] (elsewhere-ways-fresh state guess [signal row step-to-at gone-known] [only-fn prep])]
                  {:here here :only-fn only-fn :only-target only-target :own-row own-row :row row
                   :ways ways :fresh-frames fresh-frames :nats-to (make-el-nats-to nats prep)
                   :cost (double cost) :most most :prep prep})))))))))

(defn- elsewhere-emit-dark-fn [{:keys [saw?] :as state} {:keys [pieces cost prior sizes open] :as guess} out {:keys [here own-row row ways ^double most]} may?]
  (let [none (:none ways)
        unseen-fast? (and (not saw?) (nil? (:may-have state)))
        g-last (:last guess) g-supp (:supposed guess)
        f-cost (double cost) f-prior (double prior)]
    (fn [id to p op out-k ^double by-it ^double so]
      (let [place [id to]]
        (when (and (not (contains? none place)) (may? guess place) (<= so most) (< so ##Inf))
          (if (and unseen-fast? (not (place/since (get g-last place))) (nil? (get g-supp place)))
            (let [base (assoc guess :frame id :at to :own to :pieces (conj pieces [id {} nil])
                              :sizes (assoc sizes id (inc (long (get sizes id 0))))
                              :cost (+ f-cost by-it) :prior (+ f-prior by-it))]
              (conj! out (if op (assoc base :open (assoc open id op)) base)))
            (let [out-k (or out-k [:to id to])
                  there (begins (gave state (cond-> guess saw? (update-in [:said [here (place/led-by row) out-k]] #(or % p))) row out-k [own-row [:to (count pieces) to]] by-it p) id to op)]
              (doseq [g (into-the-dark state there)] (conj! out g)))))))))

(defn- make-fresh-seen-map [state guess look]
  (let [bmem (or (:before-mem state) (:memory (:before state)))
        dc (:dearer-cache state) uid-cache (:usual-id-cache state)]
    (delay
      (let [u (:usual guess)]
        (if (and dc uid-cache (identical? bmem (:l1-m1 state)))
          (let [fk [::foc (place/any-by-uid uid-cache u) look]]
            (if-let [c (get @dc fk)] (double c)
                (let [c (place/first-only-cost (assoc state :usual u) bmem look)] (vswap! dc assoc fk c) c)))
          (place/first-only-cost (assoc state :usual u) bmem look))))))

(defn- make-arr-nil-getter [state guess n-single]
  (let [arr-nil-info (volatile! nil)]
    (fn []
      (or @arr-nil-info
          (let [eb? (empty? (:frames (:memory (:before state))))
                sr (when-not eb? (:stands-rows state))
                came (or (get (:usual guess) nil) {})
                tot-d (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 came))
                sc (long (get came :same 0)) oc (long (get came :other 0)) n-d (double n-single)
                ps (/ (+ (double sc) 0.5) (+ tot-d 1.0)) po (/ (/ (+ (double oc) 0.5) (+ tot-d 1.0)) (max 1.0 n-d))
                bmem-s (or (:before-mem state) (:memory (:before state)))
                info [eb? sr (- (Math/log ps)) (- (Math/log po)) bmem-s sc oc tot-d n-d ps po]]
            (vreset! arr-nil-info info) info)))))

(defn- elsewhere-make-seen-ctx [state guess look prep]
  (let [sev? (senses/several? state)
        single-look? (and (not sev?) (not (place/gone? look)))
        map-look? (and sev? (map? look))
        n-single (when single-look? (senses/how-many state))
        open-single (when single-look? (/ 1.0 (inc (double n-single))))
        alone-single? (when single-look? (place/alone? state))
        arr-nil-ok? (and single-look? alone-single?
                         (or (empty? (:frames (:memory (:before state)))) (some? (:stands-rows state))))]
    {:ac (when prep (:arrive-cache prep)) :sev? sev? :single-look? single-look? :map-look? map-look?
     :n-single n-single :open-single open-single
     :fresh-seen-single (when single-look? (- (Math/log (double open-single))))
     :dc-single (when single-look? (:dearer-cache state)) :alone-single? alone-single?
     :mem-single (when single-look? (:memory state))
     :fresh-seen-map (when map-look? (make-fresh-seen-map state guess look))
     :g-last (:last guess) :g-supp (:supposed guess) :g-rows (:rows guess) :tog-fn (:together state)
     :arr-nil-ok? arr-nil-ok? :get-arr-nil (when arr-nil-ok? (make-arr-nil-getter state guess n-single))}))

(defn- elsewhere-seen-cost ^double [{:keys [ac single-look? map-look? n-single open-single fresh-seen-single dc-single alone-single? mem-single
                                            fresh-seen-map g-rows tog-fn arr-nil-ok? get-arr-nil]}
                                    state guess went [place lp sp] look]
  (cond
    (and single-look? (nil? lp) (nil? sp) (empty? (get g-rows place)))
    (if-let [t (tog-fn place)]
      (let [kf (get t [nil ::place/first]) kf (if alone-single? kf (when kf (get kf nil)))]
        (if-not (seq kf)
          (double fresh-seen-single)
          (if dc-single
            (let [k [::arr place look n-single]]
              (if-let [c (get @dc-single k)] (double c)
                  (let [c (place/either (:alike mem-single) (place/run-cost mem-single kf {look 1} (constantly open-single)) (double fresh-seen-single))]
                    (vswap! dc-single assoc k c) c)))
            (place/either (:alike mem-single) (place/run-cost mem-single kf {look 1} (constantly open-single)) (double fresh-seen-single)))))
      (double fresh-seen-single))

    (and arr-nil-ok? (some? lp) (not (map? lp)) (not (vector? lp)) (nil? sp) (nil? (tog-fn place)))
    (let [[eb? sr ^double same-c ^double other-c bmem-s ^long sc ^long oc ^double tot-d ^double n-d ^double ps ^double po] (get-arr-nil)]
      (if-not (or eb? (not (contains? sr [lp nil])))
        (arriving state went place look)
        (let [p-outs (get (get g-rows place) [lp nil])]
          (cond
            (empty? p-outs) (if (= look lp) same-c other-c)
            (and (== 1 (count p-outs)) (contains? p-outs lp))
            (let [k-cnt (long (get p-outs lp))
                  [^double cs ^double co]
                  (if dc-single
                    (let [ck [::arr-1 sc oc tot-d n-d k-cnt]]
                      (or (get @dc-single ck) (let [v (place/arr-1-costs bmem-s k-cnt ps po)] (vswap! dc-single assoc ck v) v)))
                    (place/arr-1-costs bmem-s k-cnt ps po))]
              (if (= look lp) cs co))
            :else (arriving state went place look)))))

    (and map-look? (nil? lp) (nil? sp) (empty? (get g-rows place)) (nil? (tog-fn place)))
    (double @fresh-seen-map)

    (and ac (identical? went guess))
    (let [row-k (if (map? look) (coming state guess place look) (coming guess place))
          df (or (get @ac [place row-k]) (let [f (dearer state guess place row-k)] (vswap! ac assoc [place row-k] f) f))]
      (double (df look nil)))

    :else (arriving state went place look)))

(defn- elsewhere-make-fuse-ctx [{:keys [saw?] :as state} {:keys [frame pieces cost] :as guess} {:keys [single-look? map-look?]} here [own-row row look]]
  (let [no-extra? (and (nil? (:by-seen state)) (nil? (:may-have state)))
        fuse-single? (and single-look? saw? no-extra?)
        fuse-unseen-single? (and single-look? (not saw?) no-extra?)
        fuse-multi? (and map-look? saw? no-extra?)
        fuse-any? (or fuse-single? fuse-multi?)
        f-here-rows (when fuse-any? (get (:rows guess) here))
        f-n-pieces (when (or fuse-any? fuse-unseen-single?) (count pieces))
        f-last-idx (when fuse-any? (dec (long f-n-pieces)))
        f-last-p (when fuse-any? (nth pieces f-last-idx))
        f-last-pm (when fuse-any? (nth f-last-p 1))
        f-own (when fuse-any? (:own guess))
        f-last-om (when fuse-any? (get f-last-pm f-own))
        f-usual (when (or fuse-any? fuse-unseen-single?) (:usual guess))
        f-here-rules (when fuse-any? (rules-of state frame))
        fm-usual-link (when fuse-multi? (delay (place/noted f-usual f-here-rules row [:to ::any ::any])))]
    {:state state :guess guess :here here :own-row own-row :row row :look look
     :fuse-single? fuse-single? :fuse-unseen-single? fuse-unseen-single? :fuse-multi? fuse-multi? :fuse-any? fuse-any?
     :f-led-row (when fuse-any? (place/led-by row)) :f-row-sev? (when fuse-any? (place/several? row))
     :f-row-two? (when fuse-any? (= 2 (count row))) :f-row-look (when fuse-any? (first row)) :f-row-sig (when fuse-any? (second row))
     :f-here-rows f-here-rows :f-here-rm (when fuse-any? (get f-here-rows row)) :f-here-k-rows (when fuse-any? ((:known state) here))
     :f-here-rules f-here-rules :f-n-pieces f-n-pieces :f-last-idx f-last-idx :f-last-p f-last-p :f-last-pm f-last-pm
     :f-own f-own :f-last-om f-last-om :f-last-rm (when fuse-any? (get f-last-om own-row))
     :f-usual f-usual :f-said (when fuse-any? (:said guess)) :f-sizes (when (or fuse-any? fuse-unseen-single?) (:sizes guess))
     :f-places (when (or fuse-any? fuse-unseen-single?) (:places guess)) :f-way (when (or fuse-any? fuse-unseen-single?) (:way guess))
     :f-open (when (or fuse-any? fuse-unseen-single?) (:open guess)) :f-cost (double cost)
     :f-prior (when fuse-unseen-single? (double (:prior guess)))
     :g-rows (:rows guess) :g-last (:last guess) :pieces pieces
     :fm-usual-link fm-usual-link
     :fm-usual-new-first (when fuse-multi? (delay (place/noted-in-parts state @fm-usual-link nil [nil ::place/first] look nil)))
     :fm-usual-known-first (when fuse-multi? (delay (place/noted-in-parts state f-usual nil [nil ::place/first] look nil)))}))

(defn- elsewhere-emit-fused-seen [{:keys [state guess here own-row row look fuse-single? fuse-multi? f-led-row f-row-sev? f-row-two? f-row-look f-row-sig
                                          f-here-rows f-here-rm f-here-k-rows f-here-rules f-n-pieces f-last-idx f-last-p f-last-pm f-own f-last-om f-last-rm
                                          f-usual f-said f-sizes f-places f-way f-open ^double f-cost g-rows g-last pieces
                                          fm-usual-link fm-usual-new-first fm-usual-known-first]}
                                  [id to p op out-k] [^double by-it ^double seen place lp]]
  (let [out-k (or out-k [:to id to])
        sk [here f-led-row out-k]
        said' (if (get f-said sk) f-said (assoc f-said sk p))
        note? (and f-row-look (not f-row-sev?)
                   (or (nil? f-row-sig)
                       (not (or (get (if f-row-two? f-here-rm (place/came f-here-rows row)) out-k)
                                (when f-here-k-rows (get (if f-row-two? (get f-here-k-rows row) (place/came f-here-k-rows row)) out-k))))))
        t-row (if fuse-multi? (if (nil? lp) [nil ::place/first] (coming state guess place (keys look)))
                  (if (nil? lp) [nil ::place/first] [lp nil]))
        usual'' (if fuse-single?
                  (let [u' (if note? (place/noted f-usual f-here-rules row out-k) f-usual)]
                    (if (nil? lp) u' (place/noted u' (rules-of state id) t-row look)))
                  (if (nil? lp)
                    (if note? @fm-usual-new-first @fm-usual-known-first)
                    (place/noted-in-parts state (if note? @fm-usual-link f-usual) (rules-of state id) t-row look nil)))
        here-rows' (assoc (or f-here-rows {}) row (assoc (or f-here-rm {}) out-k (inc (long (get f-here-rm out-k 0)))))
        p-rows (get g-rows place) t-rm (get p-rows t-row)
        rows' (assoc (assoc g-rows here here-rows') place (assoc (or p-rows {}) t-row (assoc (or t-rm {}) look (inc (long (get t-rm look 0))))))
        as-k [:to f-n-pieces to]
        last-p' (assoc f-last-p 1 (assoc f-last-pm f-own (assoc (or f-last-om {}) own-row (assoc (or f-last-rm {}) as-k (inc (long (get f-last-rm as-k 0)))))))
        pieces' (conj (assoc pieces f-last-idx last-p') [id {to {[nil ::place/first] {look 1} [nil ::place/left] {look 1}}} nil])
        base (assoc guess :frame id :at to :own to :said said' :rows rows' :usual usual'' :pieces pieces'
                    :sizes (assoc f-sizes id (inc (long (get f-sizes id 0))))
                    :last (assoc g-last place look) :way (conj f-way [f-n-pieces to])
                    :places (assoc f-places id (conj (or (get f-places id) #{}) to))
                    :cost (+ f-cost by-it seen))]
    (if op (assoc base :open (assoc f-open id op)) base)))

(defn- elsewhere-emit-fused-unseen [{:keys [state guess look f-n-pieces f-usual f-sizes f-places f-way f-open ^double f-cost ^double f-prior g-rows g-last pieces]}
                                    [id to op ^double by-it ^double seen place lp]]
  (let [t-row (if (nil? lp) [nil ::place/first] [lp nil])
        usual' (if (nil? lp) f-usual (place/noted f-usual (rules-of state id) t-row look))
        p-rows (get g-rows place) t-rm (get p-rows t-row)
        rows' (assoc g-rows place (assoc (or p-rows {}) t-row (assoc (or t-rm {}) look (inc (long (get t-rm look 0))))))
        base (assoc guess :frame id :at to :own to :rows rows' :usual usual'
                    :pieces (conj pieces [id {to {[nil ::place/first] {look 1} [nil ::place/left] {look 1}}} nil])
                    :sizes (assoc f-sizes id (inc (long (get f-sizes id 0))))
                    :last (assoc g-last place look) :way (conj f-way [f-n-pieces to])
                    :places (assoc f-places id (conj (or (get f-places id) #{}) to))
                    :cost (+ f-cost by-it seen) :prior (+ f-prior by-it))]
    (if op (assoc base :open (assoc f-open id op)) base)))

(defn- elsewhere-emit-seen-fn [{:keys [saw?] :as state} {:keys [pieces cost] :as guess} out {:keys [here own-row row ways ^double most prep]} [look may?]]
  (let [none (:none ways)
        sctx (elsewhere-make-seen-ctx state guess look prep)
        fctx (elsewhere-make-fuse-ctx state guess sctx here [own-row row look])
        g-last (:last guess) g-supp (:supposed guess)
        fuse-any? (:fuse-any? fctx) fuse-unseen? (:fuse-unseen-single? fctx)]
    (fn [id to p op out-k ^double by-it ^double so]
      (let [place [id to]]
        (when (and (not (contains? none place)) (may? guess place) (<= so most) (< so ##Inf))
          (let [lp (get g-last place) sp (get g-supp place)
                went (if (or (place/since lp) sp) (found-now state guess place look) guess)
                seen (elsewhere-seen-cost sctx state guess went [place lp sp] look)
                tot (+ (- so (double cost)) (double (:cost went)) seen)]
            (when (and (<= tot most) (< tot ##Inf))
              (cond
                (and fuse-any? (not (place/since lp)) (nil? sp))
                (conj! out (elsewhere-emit-fused-seen fctx [id to p op out-k] [by-it seen place lp]))

                (and fuse-unseen? (not (place/since lp)) (nil? sp))
                (conj! out (elsewhere-emit-fused-unseen fctx [id to op by-it seen place lp]))

                :else
                (let [out-k (or out-k [:to id to])
                      there (begins (gave state (cond-> went saw? (update-in [:said [here (place/led-by row) out-k]] #(or % p))) row out-k [own-row [:to (count pieces) to]] by-it p) id to op)]
                  (conj! out (arrived state there look seen)))))))))))

(defn- elsewhere-dispatch! [{:keys [only-fn only-target ways fresh-frames nats-to ^double cost ^double most prep]} emit!]
  (let [{:keys [each known left]} ways
        left (double left)
        has-known? (boolean (seq known))
        add-ends! (fn [id ats p op]
                    (let [p (* (double p) left)
                          any (double (nats-to id nil p))
                          any-so (+ cost any)
                          targets (if (and (<= any-so most) (< any-so ##Inf))
                                    ats
                                    (when has-known?
                                      (reduce-kv (fn [acc k _] (if (and (vector? k) (= id (nth k 1)) (contains? ats (nth k 2))) (conj acc (nth k 2)) acc)) [] known)))]
                      (when (seq targets)
                        (if-not has-known?
                          (reduce (fn [_ to] (emit! id to p op nil any any-so) nil) nil targets)
                          (reduce (fn [_ to]
                                    (let [out-k [:to id to] by-it (if (contains? known out-k) (double (nats-to id to p)) any)]
                                      (emit! id to p op out-k by-it (+ cost by-it)))
                                    nil)
                                  nil targets)))))]
    (cond
      only-fn
      (let [[oid oto] only-target]
        (when-let [[ats p] (get each oid)]
          (when (contains? ats oto) (add-ends! oid #{oto} p nil))))

      (and prep (:el-groups prep))
      (doseq [[id ats p op ^double any ^double any-so known-map] @(:el-groups prep)]
        (if (and (<= any-so most) (< any-so ##Inf))
          (reduce (fn [_ to]
                    (if-let [ke (when known-map (get known-map to))]
                      (emit! id to p op (nth ke 0) (double (nth ke 1)) (double (nth ke 2)))
                      (emit! id to p op [:to id to] any any-so))
                    nil)
                  nil ats)
          (when known-map
            (reduce-kv (fn [_ to ke] (emit! id to p op (nth ke 0) (double (nth ke 1)) (double (nth ke 2))) nil) nil known-map))))

      :else
      (do (doseq [[id at likely op] fresh-frames] (add-ends! id [at] likely op))
          (reduce-kv (fn [_ id [ats p]] (add-ends! id ats p nil) nil) nil each)))))

(defn elsewhere
  "What a guess may become if the signal led to a place no step leads to, in this
  or another frame or in a new one. Those that cost more than `most` are left
  out. Without a look nobody saw where it is."
  ([state guess nats signal look may? most]
   (elsewhere state guess nats signal look may? most nil))
  ([state guess nats signal look may? most prep]
   (when-let [ctx (elsewhere-init state guess nats signal may? [(double most) prep])]
     (let [out (transient [])
           emit! (if (nil? look)
                   (elsewhere-emit-dark-fn state guess out ctx may?)
                   (elsewhere-emit-seen-fn state guess out ctx [look may?]))]
       (elsewhere-dispatch! ctx emit!)
       (persistent! out)))))

(defn- elsewhere-cost-emit-fn [state {:keys [cost] :as guess} out {:keys [ways ^double most prep]} [look may?]]
  (let [none (:none ways)
        ac (when prep (:arrive-cache prep))
        map-look? (and (senses/several? state) (map? look))
        tog-fn (:together state)
        fresh-seen (when map-look? (make-fresh-seen-map state guess look))
        g-last (:last guess) g-supp (:supposed guess) g-rows (:rows guess)]
    (fn [id to _ _ _ _ ^double so]
      (let [place [id to]]
        (when (and (not (contains? none place)) (may? guess place) (<= so most) (< so ##Inf))
          (let [lp (get g-last place) sp (get g-supp place)]
            (if (and map-look? (nil? lp) (nil? sp) (empty? (get g-rows place)) (nil? (tog-fn place)))
              (let [tot (+ so (double @fresh-seen))]
                (when (and (<= tot most) (< tot ##Inf)) (conj! out tot)))
              (let [went (if (or (place/since lp) sp) (found-now state guess place look) guess)
                    seen (if (and ac (identical? went guess))
                           (let [row-k (if map-look? (coming state guess place look) (coming guess place))
                                 df (or (get @ac [place row-k]) (let [f (dearer state guess place row-k)] (vswap! ac assoc [place row-k] f) f))]
                             (double (df look nil)))
                           (arriving state went place look))
                    tot (+ (- so (double cost)) (double (:cost went)) seen)]
                (when (and (<= tot most) (< tot ##Inf)) (conj! out tot))))))))))

(defn elsewhere-costs
  "Exact raw `:cost` vector of `(elsewhere state guess nats signal look may? most prep)` for non-nil `look`
  without calling `begins`, `gave`, `once-more`, or `arrived`."
  [state guess nats signal look may? most prep]
  (if-let [ctx (elsewhere-init state guess nats signal may? [(double most) prep])]
    (let [out (transient [])]
      (elsewhere-dispatch! ctx (elsewhere-cost-emit-fn state guess out ctx [look may?]))
      (persistent! out))
    []))

(defn- prepare-went-merges [state g unm]
  (let [frame (:frame g) at (:at g) pre-u (:usual g)]
    (vec (for [[part odds] (:open g)
               :when (or (= part frame) (contains? odds frame))
               :let [shifts-for (memoize (fn [other inv?] (valid-shifts state g frame other at inv?)))
                     all (double (reduce-kv (fn [s id p]
                                              (+ (double s)
                                                 (if (and id (or (= part frame) (= id frame)))
                                                   (let [other (if (= part frame) id part)
                                                         k (count (shifts-for other (= id frame)))
                                                         more? (topology/more? (rules-of state other) (count (met state g other)))]
                                                     (if more? (/ (double p) (inc k)) 0.0))
                                                   (double p))))
                                            0.0 odds))]
               [id p] odds
               :when (and id (or (= part frame) (= id frame)) (pos? (double p)))
               :let [other (if (= part frame) id part) shifts (shifts-for other (= id frame)) k (count shifts)]
               :when (pos? k)
               :let [more? (topology/more? (rules-of state other) (count (met state g other)))
                     nats (- (Math/log all) (Math/log (/ (double p) (double (if more? (inc k) k)))))]
               shift shifts
               :let [from (if (= part frame) frame part) to (if (= part frame) id frame)
                     target (if (= from frame) [to (topology/on (rules-of state to) at shift)] [frame at])
                     mat (delay
                           (let [base-laid (laid state unm from to shift nats pre-u)
                                 was-at (get (:last base-laid) target)
                                 fast? (and (not (place/since was-at)) (not (get-in base-laid [:supposed target])) (not (get-in unm [:supposed [frame at]])))
                                 row-k (when fast? (place/coming was-at))]
                             {:base-laid base-laid :target target :fast? fast? :row-k row-k
                              :df (when fast? (dearer state (assoc base-laid :usual pre-u) target row-k))}))]]
           {:from from :to to :shift shift :nats nats :pre-u pre-u :target target :mat mat}))))

(defn- prepare-el-groups [nats ^double cost ways fresh-frames el-nc]
  (let [{:keys [each known left]} ways
        left (double left)
        nats-to (fn ^double [id to p]
                  (let [k [id to p]]
                    (if-let [c (get @el-nc k)] (double c) (let [c (double (nats [:to id to] p))] (vswap! el-nc assoc k c) c))))
        known-by-id (when (seq known)
                      (reduce-kv (fn [m k _] (if (vector? k) (let [id (nth k 1)] (assoc m id (conj (get m id []) (nth k 2)))) m)) {} known))
        mk-group (fn [id ats p open]
                   (let [p' (* (double p) left) any (nats-to id nil p') any-so (+ cost any)
                         ks (when known-by-id (get known-by-id id))
                         kmap (when ks
                                (reduce (fn [m to]
                                          (if (contains? ats to)
                                            (let [by-it (nats-to id to p')] (assoc m to [[:to id to] by-it (+ cost by-it)]))
                                            m))
                                        nil ks))]
                     [id ats p' open any any-so kmap]))
        out (reduce (fn [o [id at likely open]] (conj! o (mk-group id [at] likely open))) (transient []) fresh-frames)]
    (persistent! (reduce-kv (fn [o id [ats p]] (conj! o (mk-group id ats p nil))) out each))))

(defn prepare-step
  "Precomputes per-guess look-independent transition invariants (`own-row`, `row`, `step-to`,
  step-onward `went`, unmet/arrival data, and `ways-on`/`fresh`) reusable across `look` and
  all `misled` partial looks."
  ([state guess nats signal]
   (prepare-step state guess nats signal nil nil))
  ([{:keys [had] :as state} {:keys [at frame cost] :as guess} nats signal pre-own pre-row]
   (let [here [frame at]
         own-row (or pre-own (place/row (shows-now guess here) signal had))
         row (or pre-row (row-there own-row (lies guess)))]
     (if-not (senses/several? state)
       {:own-row own-row :row row :s (volatile! [nil nil nil nil nil nil nil])}
       (let [step-res (delay (step-to state guess signal))
             mk-went (fn [st] (let [[to own] @step-res]
                                (when (vector? to) (assoc (gave st guess row :step [own-row :step] (nats :step nil)) :at to :own own))))
             went (delay (mk-went state))
             went-unseen (delay (mk-went (assoc state :saw? false)))
             went-new (delay (when-let [g @went]
                               (when-not (or (met-has? state g (:frame g) (:at g)) (met-empty? state g (:frame g)))
                                 (let [unm (unmet state g)]
                                   {:unmet unm :arrival (arrival state g [(:frame g) (:at g)])
                                    :merges (when (seq (:open g)) (delay (prepare-went-merges state g unm)))}))))
             gone-known (delay [(place/came-of state (get-in guess [:rows here]) row)
                                (when-let [k-rows ((:known state) here)] (place/came-of state k-rows row))])
             min-link-so (delay (let [[gh kh] @gone-known]
                                  (if (or (some-vec-key? gh) (some-vec-key? kh)) (double cost) (+ (double cost) (double (nats [:to ::none nil] 1.0))))))
             ways (delay (ways-on state guess row (first @step-res) @gone-known))
             fresh-frames (delay (fresh state guess @ways))
             el-nc (volatile! {})]
         {:own-row own-row :row row :step-res step-res :went went :went-unseen went-unseen :went-new went-new
          :went-arrive-cache (volatile! {}) :min-link-so min-link-so :ways ways :fresh fresh-frames
          :arrive-cache (volatile! {}) :el-nats-cache el-nc
          :el-groups (delay (prepare-el-groups nats (double cost) @ways @fresh-frames el-nc))
          :on-costs-cache (volatile! [{} {}]) :el-costs-cache (volatile! [{} {}])
          :on-cache (volatile! [{} {}]) :el-cache (volatile! [{} {}])})))))

(defn evidence
  "How surprising all guesses together are."
  ^double [guesses]
  (let [best (double (reduce min (map :cost guesses)))] (- best (Math/log (double (reduce + 0.0 (map #(Math/exp (- best (double (:cost %)))) guesses)))))))

(defn both
  "What two that exclude each other cost together, in nats."
  ^double [a b]
  (let [a (double a) b (double b) best (min a b)] (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

(defn what-counts "All of a guess that later prices are made of. Most have nothing `:supposed` or `:as`." [{:keys [rows pieces sizes places last frame at own said open foretold supposed] as-map :as}]
  (let [v [frame at own sizes places last rows pieces said open foretold]]
    (cond-> v
      (seq supposed) (conj supposed)
      (seq as-map) (conj as-map))))

(defn- same-bucket-guess?
  "Equality on `what-counts` within a `[frame at (count pieces) (count rows)]` bucket,
  checking cheap fields first so large `:rows` and `:pieces` maps are never hashed."
  [a b]
  (and (= (:own a) (:own b))
       (= (:sizes a) (:sizes b))
       (= (:places a) (:places b))
       (= (:last a) (:last b))
       (= (:said a) (:said b))
       (= (:open a) (:open b))
       (= (:foretold a) (:foretold b))
       (= (:supposed a) (:supposed b))
       (= (:as a) (:as b))
       (= (:rows a) (:rows b))
       (= (:pieces a) (:pieces b))))

(defn- cheap-bucket-key [{:keys [own sizes places last said open foretold supposed] as-map :as}]
  (let [v [own sizes places last said open foretold]]
    (cond-> v
      (seq supposed) (conj supposed)
      (seq as-map) (conj as-map))))

(defn- merged
  "The guesses with those as one that are the same in all that later prices are
  made of. They came about in different ways, so each counts: together they are
  as likely as all of them."
  [guesses]
  (let [has (fn [{:keys [mine cost]} least] (map (fn [way] (update way 1 #(* (double %) (Math/exp (- (double least) (double cost)))))) mine))
        one (fn [guesses]
              (let [n (count guesses)
                    g0 (nth guesses 0)
                    c0 (double (:cost g0))
                    p0 (double (:prior g0))
                    [best ^double c ^double p]
                    (loop [i 1 best g0 ^double bc c0 ^double c c0 ^double p p0]
                      (if (== i n)
                        [best c p]
                        (let [g (nth guesses i)
                              gc (double (:cost g))
                              gp (double (:prior g))
                              c' (both c gc)
                              p' (both p gp)]
                          (if (< gc bc)
                            (recur (inc i) g gc c' p')
                            (recur (inc i) best bc c' p')))))]
                (cond-> (assoc best :cost c :prior p)
                  (:mine best) (assoc :mine (most-of (as-one-way (mapcat #(has % (double (:cost best))) guesses)))))))
        merge-rp! (fn [out sub]
                    (let [ns (count sub)]
                      (cond
                        (== 1 ns) (conj! out (nth sub 0))
                        (== 2 ns) (let [a (nth sub 0) b (nth sub 1)]
                                    (if (and (= (:rows a) (:rows b)) (= (:pieces a) (:pieces b)))
                                      (conj! out (one sub))
                                      (-> out (conj! a) (conj! b))))
                        :else
                        (reduce-kv (fn [o _ gs] (conj! o (if (== 1 (count gs)) (nth gs 0) (one gs))))
                                   out
                                   (persistent!
                                     (reduce (fn [m g]
                                               (let [k [(:rows g) (:pieces g)]
                                                     v (get m k)]
                                                 (assoc! m k (if v (conj v g) [g]))))
                                             (transient {}) sub))))))
        by-b (persistent!
               (reduce (fn [m g]
                         (let [k [(:frame g) (:at g) (count (:pieces g)) (count (:rows g))]
                               v (get m k)]
                           (assoc! m k (if v (conj v g) [g]))))
                       (transient {}) guesses))]
    ;; few are at the same place after as many pieces, so few are looked at closely
    (persistent!
      (reduce-kv (fn [out _ some]
                   (let [n (count some)]
                     (cond
                       (== 1 n) (conj! out (nth some 0))
                       (== 2 n) (let [a (nth some 0) b (nth some 1)]
                                  (if (same-bucket-guess? a b)
                                    (conj! out (one some))
                                    (-> out (conj! a) (conj! b))))
                       :else
                       (reduce-kv (fn [o _ sub] (merge-rp! o sub))
                                  out
                                  (persistent!
                                    (reduce (fn [m g]
                                              (let [k (cheap-bucket-key g)
                                                    v (get m k)]
                                                (assoc! m k (if v (conj v g) [g]))))
                                            (transient {}) some))))))
                 (transient []) by-b))))

(def far "How far behind the best one a guess may be, in nats: one in 20 000." 10.0)

(defn likeliest [guesses most]
  (let [n (count guesses)]
    (cond
      (zero? n) []
      (== 1 n) (let [g (first guesses) c (double (:cost g))]
                 (if (== 0.0 (- c c)) [(assoc g :cost 0.0)] []))
      :else
      (let [raw-best (double (reduce (fn [^double mn g] (let [c (double (:cost g))] (if (< c mn) c mn))) ##Inf guesses))]
        (if-not (== 0.0 (- raw-best raw-best))
          []
          (let [pre-lim (+ raw-best (double far) (Math/log (double n)) 1.0e-9)
                cand (filterv #(<= (double (:cost %)) pre-lim) guesses)
                guesses (merged cand)
                best (double (reduce min (map :cost guesses)))]
            (->> guesses (filter #(< (- (double (:cost %)) best) (double far))) (sort-by #(Math/round (* 1.0e9 (double (:cost %))))) ; rounding is not to tell which of two alike is kept
                 (take most) (mapv #(update % :cost - best)))))))))

(defn prepare-found-at
  "Precomputes look-independent initial guesses and per-place arrival `dearer` cache for `found-at`,
  reusable across `look` and all `misled` partial looks in `begun`."
  [state so-long]
  (let [[took usual] (place/found-with state (:gets state))
        none {:rows {} :last {} :pieces [] :way (vec (repeat so-long nil)) :sizes {} :places {} :said {} :usual usual}
        {:keys [each] :as may-be} (choices state none)
        mk (fn [id at p open]
             (let [nats (- (double took) (Math/log (double p)))
                   guess (begins (assoc none :cost nats :prior nats) id at open)]
               [guess [id at] (volatile! {})]))]
    (into (mapv (fn [[id to likely open]] (mk id to likely open)) (fresh state none may-be))
          (for [[id [ats p]] each to ats] (mk id to p nil)))))

(defn found-at-prepared
  "Completes `prepare-found-at` for a specific `look` (or nil when in the dark)."
  [state prepared look]
  (if-not look
    (mapv (fn [[guess]] (update guess :way conj nil)) prepared)
    (if (empty? prepared)
      []
      (let [sev? (senses/several? state)
            map-look? (and sev? (map? look))
            single-look? (and (not sev?) (not (place/gone? look)))
            tog-fn (:together state)
            u0 (:usual (first (nth prepared 0)))
            usual-first (if map-look?
                          (place/noted-in-parts state u0 nil [nil ::place/first] look nil)
                          u0)
            bmem (when map-look? (or (:before-mem state) (:memory (:before state))))
            dc (when map-look? (:dearer-cache state))
            uid-cache (when map-look? (:usual-id-cache state))
            fresh-c (cond
                      map-look?
                      (delay
                        (if (and dc uid-cache (identical? bmem (:l1-m1 state)))
                          (let [fk [::foc (place/any-by-uid uid-cache u0) look]]
                            (if-let [c (get @dc fk)]
                              (double c)
                              (let [c (place/first-only-cost (assoc state :usual u0) bmem look)]
                                (vswap! dc assoc fk c)
                                c)))
                          (place/first-only-cost (assoc state :usual u0) bmem look)))

                      single-look?
                      (delay (- (Math/log (/ 1.0 (inc (double (senses/how-many state)))))))

                      :else nil)
            row0 [nil ::place/first]
            row-map {row0 {look 1}}
            piece-row-map {row0 {look 1} [nil ::place/left] {look 1}}]
        (mapv (fn [[guess place ac]]
                (let [d (if (and fresh-c (nil? (tog-fn place)))
                          (double @fresh-c)
                          (let [df (or (get @ac row0)
                                       (let [f (dearer state guess place row0)]
                                         (vswap! ac assoc row0 f)
                                         f))]
                            (double (df look nil))))
                      id (:frame guess)
                      at (:at guess)]
                  (assoc guess
                         :rows {place row-map}
                         :usual usual-first
                         :cost (+ (double (:cost guess)) d)
                         :pieces [[id {at piece-row-map} nil]]
                         :last {place look}
                         :way (conj (:way guess) [0 at])
                         :places {id #{at}})))
              prepared)))))

(defn found-at-costs
  "Exact raw `:cost` vector of `(found-at-prepared state prepared look)` for non-nil `look`,
  without running `arrived`, `once-more`, or `noted-in-parts`."
  [state prepared look]
  (let [map-look? (map? look)
        tog-fn (:together state)
        bmem (when map-look? (or (:before-mem state) (:memory (:before state))))
        dc (when map-look? (:dearer-cache state))
        uid-cache (when map-look? (:usual-id-cache state))
        fresh-c (when (and map-look? (seq prepared))
                  (delay
                    (let [u (:usual (first (nth prepared 0)))]
                      (if (and dc uid-cache (identical? bmem (:l1-m1 state)))
                        (let [fk [::foc (place/any-by-uid uid-cache u) look]]
                          (if-let [c (get @dc fk)]
                            (double c)
                            (let [c (place/first-only-cost (assoc state :usual u) bmem look)]
                              (vswap! dc assoc fk c)
                              c)))
                        (place/first-only-cost (assoc state :usual u) bmem look)))))]
    (mapv (fn [[guess place ac]]
            (let [d (if (and map-look? (nil? (tog-fn place)))
                      (double @fresh-c)
                      (let [row-k (if map-look? (coming state guess place look) (coming guess place))
                            df (or (get @ac row-k)
                                   (let [f (dearer state guess place row-k)]
                                     (vswap! ac assoc row-k f)
                                     f))]
                        (double (df look nil))))]
              (+ (double (:cost guess)) d)))
          prepared)))

(defn found-at
  "The guesses when the agent finds itself somewhere, if what is told is so: at any place of any frame,
  or in a new one. It may have been in the dark for `so-long` before that, and still is if only the agent shows something."
  [state look so-long]
  (found-at-prepared state (prepare-found-at state so-long) look))

;; ------------------------------------------------------------ what places are called

;; A place is called by its frame and a number that it keeps (`topology/no-cells`), and a frame by
;; the oldest number in it. Which place a number is of is read off what is filed and goes with all
;; that is found out later: what turns out to be one place has the older of two names, and by the
;; other one, or by any moment there, it is found as well. Where the agent never was, a place is
;; called by a number and the way from there, [number signals]. That is no name, only what is asked for.

(defn- led-by "Where signals lead from a place by what a guess knows places to show, nil if the rules do not lead there any more."
  [{:keys [along-cache] :as state} guess [frame at] way]
  (when frame
    (let [rules (rules-of state frame)
          to (if (or (nil? along-cache) (topology/guarded? rules))
               (topology/along (as-shown state guess frame) at way)
               (let [k [(:shape rules) (:rules rules) at way]]
                 (if-let [e (find @along-cache k)]
                   (val e)
                   (let [v (topology/along rules at way)]
                     (vswap! along-cache assoc k v)
                     v))))]
      (when to [frame to]))))

(defn place-of "The place that a number is of by a guess, nil if it is not known any more." [{:keys [cells] :as state} guess id]
  (if-let [[from way] (get-in cells [:ways id])] (led-by state guess (place-of state guess from) way) (at-moment state guess id)))

(defn numbers
  "What all frames and places are called, {[frame] number [frame place] number}, as a function of which guess
  that is by, nil for none."
  [{:keys [cells guesses moments] :as state}]
  (let [n-filed (long (count moments))
        ways (:ways cells)
        ids (vec (topology/all-ids cells))
        n-ids (count ids)
        split-idx (loop [i 0]
                    (if (== i n-ids)
                      i
                      (let [id (nth ids i)]
                        (if (and (not (contains? ways id)) (< (long id) n-filed))
                          (recur (inc i))
                          i))))
        add-id (fn [called id place]
                 (if place
                   (let [called (if (contains? called place) called (assoc called place id))
                         frame (subvec place 0 1)]
                     (if (contains? called frame) called (assoc called frame id)))
                   called))
        base-called (delay
                      (loop [i 0 called {}]
                        (if (== i split-idx)
                          called
                          (let [id (nth ids i)]
                            (recur (inc i) (add-id called id (at-moment state nil id)))))))
        filed-at (delay (mapv #(at-moment state nil %) (range n-filed)))]
    (memoize (fn [k]
               (let [guess (when k (nth guesses k))]
                 (loop [i split-idx called @base-called]
                   (if (== i n-ids)
                     called
                     (let [id (nth ids i)
                           place (if (contains? ways id)
                                   (place-of state guess id)
                                   (if (< (long id) n-filed)
                                     (nth @filed-at id)
                                     (at-moment state guess id)))]
                       (recur (inc i) (add-id called id place))))))))))

(defn name-of
  "What a place is called, `first-at` telling all numbers there are. `reached` is a
  way there, if the rules tell of none from where the frame began."
  [{:keys [way-from-cache] :as state} guess first-at [frame at :as place] reached]
  (let [began (first-at [frame])]
    [began (or (first-at place)
               (if-let [way (when began
                              (let [rules (rules-of state frame)
                                    from-at (peek (place-of state guess began))]
                                (if (or (nil? way-from-cache) (topology/guarded? rules))
                                  (topology/way-from rules from-at at)
                                  (let [k [(:shape rules) (:rules rules) from-at at]]
                                    (if-let [e (find @way-from-cache k)]
                                      (val e)
                                      (let [v (topology/way-from rules from-at at)]
                                        (vswap! way-from-cache assoc k v)
                                        v))))))]
                 [began way]
                 reached))]))

(defn named "The place that has a name, as a moment or as `name-of` gives it, nil if it is not known any more." [state guess name]
  (let [cell (if (vector? name) (peek name) name)]
    (cond (vector? cell) (let [[from way] cell] (led-by state guess (place-of state guess from) way))
          (vector? name) (place-of state guess cell)
          :else (at-moment state guess name))))

(defn name-now "What a place that has a name (`named`) is called by a guess, `first-at` telling all numbers there are." [state guess first-at name]
  (when-let [place (named state guess name)] (name-of state guess first-at place (when (vector? name) (peek name)))))
