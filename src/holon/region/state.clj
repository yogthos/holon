(ns holon.region.state
  "Atomic C0 region state commit engine: deterministic make-state fixtures,
  shared observation/stream counter, due-event processing, bounded affinity
  updates, lifecycle precedence death>birth>merge>split>placement, transfers,
  codespace slots/remap ledger, checkpoints/rollback, inert decisions."
  (:require [clojure.set :as set]
            [holon.region.ids :as ids]
            [holon.region.input :as input]
            [holon.region.schema :as schema]
            [holon.region.affinity :as aff]
            [holon.region.lifecycle :as life]
            [holon.region.codespace :as cs]
            [holon.region.belief :as belief]
            [holon.region.decision :as decision]
            [holon.region.calibration :as cal]
            [holon.region.provenance :as prov]
            [holon.region.bridge :as bridge]))

(set! *unchecked-math* true)

(defn- sort-keys [ks] (ids/sorted-ids ks))
(defn- sort-ids [xs] (ids/sorted-ids xs))
(defn- sort-id-vectors [vs] (ids/sort-id-vectors vs))
(defn- region-pair [a b] (ids/sorted-ids [a b]))

(defn- atom-sort-key [a]
  (let [s (if (keyword? a) (name a) (str a))
        m (re-matches #"(.*?)(\d+)" s)]
    (if m
      [(nth m 1) (long (or (parse-long (nth m 2)) 0)) s]
      [s -1 s])))

(defn- sort-atoms [xs]
  (sort-by atom-sort-key xs))

(defn- phase-rank [kind]
  (case kind
    :death 0 :death-column 0 :death-region 0
    :birth 1 :birth-column 1 :birth-region 1
    :merge 2
    :split 3
    :placement 4
    :slot-alloc 5 :slot-retire 5
    :code-space-expand 7
    9))

(defn- ledger-key [e]
  (let [f (:from e) t (:to e)
        pr (long (or (:phase-rank e) (phase-rank (:kind e))))
        rid (or (:region-id f) (:region-id t))
        cid (or (:channel-id f) (:channel-id t))
        slot (or (:slot f) (:slot t) -1)
        blk (or (:block-index f) (:block-index t) 0)]
    [pr (pr-str (:kind e)) (pr-str rid) (pr-str cid)
     (long slot) (long blk)]))

(def ^:private log-decay (Math/log 0.999))

(defn- crossing-time-below
  "Earliest event t >= last-t where a*0.999^(t-last-t) < threshold."
  [a last-t threshold]
  (let [a (double a) threshold (double threshold) last-t (long last-t)]
    (cond
      (< a threshold) last-t
      (<= a 0.0) Long/MAX_VALUE
      :else
      (let [ratio (/ (Math/log (/ threshold a)) log-decay)
            dt0 (long (+ (Math/floor ratio) 1.0))
            ok? (fn [dt] (< (* a (aff/effective-pow (long dt))) threshold))
            dt1 (loop [dt dt0] (if (ok? dt) dt (recur (inc dt))))
            dt2 (loop [dt dt1] (if (and (> dt 0) (ok? (dec dt))) (recur (dec dt)) dt))]
        (+ last-t dt2)))))

(defn- split-compute
  "Return [partition expiry] for the region membership at t, using direct
  canonical-pair edge lookups over sorted members and a union-find only when
  needed."
  [members columns affgraph t]
  (let [members (vec (sort-ids members))
        n (count members)]
    (if (< n (* 2 life/min-region-cols))
      [nil Long/MAX_VALUE]
      (let [edges (:edges affgraph)
            total (quot (* n (dec n)) 2)
            parent (long-array n)
            _ (dotimes [i n] (aset ^longs parent i (long i)))
            [qual-count qual-list qual-set expiry]
            (loop [i 0 j 1
                   qual-count 0
                   qual-list (transient [])
                   qual-set (transient #{})
                   prev-a nil
                   prev-last nil
                   prev-eff 0.0
                   prev-tc Long/MAX_VALUE
                   expiry Long/MAX_VALUE]
              (cond
                (>= i n) [qual-count (persistent! qual-list) (persistent! qual-set) expiry]
                (>= j n) (recur (inc i) (+ i 2) qual-count qual-list qual-set
                                prev-a prev-last prev-eff prev-tc expiry)
                :else
                (let [ai (nth members i) aj (nth members j)
                      pair [ai aj]
                      edge (get edges pair)]
                  (if-not edge
                    (recur i (inc j) qual-count qual-list qual-set
                           prev-a prev-last prev-eff prev-tc expiry)
                    (let [ea (double (:a edge))
                          el (long (:last edge))
                          eff (if (and (some? prev-a) (= ea prev-a) (= el prev-last))
                                prev-eff
                                (double (aff/effective-a edge t)))]
                      (if (>= eff life/split-cut)
                        (let [tc (if (and (some? prev-a) (= ea prev-a) (= el prev-last))
                                   prev-tc
                                   (crossing-time-below ea el life/split-cut))]
                          (recur i (inc j) (inc qual-count)
                                 (conj! qual-list (+ (* i n) j)) (conj! qual-set pair)
                                 ea el eff tc (min expiry tc)))
                        (recur i (inc j) qual-count qual-list qual-set
                               ea el eff prev-tc expiry)))))))]
        (cond
          (zero? qual-count) [nil Long/MAX_VALUE #{}]
          (= qual-count total) [nil expiry qual-set]
          :else
          (let [find-root (fn [^long x]
                            (loop [x (long x)]
                              (let [px (aget ^longs parent x)]
                                (if (= px x)
                                  x
                                  (let [gx (aget ^longs parent px)]
                                    (if (= gx px)
                                      (let [_ (aset ^longs parent x px)] px)
                                      (let [_ (aset ^longs parent x gx)] (recur gx))))))))
                _ (loop [k 0]
                    (if (< k (count qual-list))
                      (let [enc (long (nth qual-list k))
                            i (quot enc n)
                            j (rem enc n)
                            ri (find-root i) rj (find-root j)]
                        (when (not= ri rj)
                          (aset ^longs parent (long rj) (long ri)))
                        (recur (inc k)))
                      nil))
                groups (reduce (fn [m i]
                                 (let [root (find-root i)]
                                   (update m root (fnil conj []) (nth members i))))
                               {} (range n))
                comps (sort-by (fn [c] (mapv pr-str c)) (vals groups))
                part (when (and (>= (count comps) 2)
                                (every? #(>= (count %) life/min-region-cols) comps))
                       (vec comps))]
            [part expiry qual-set]))))))

(defn- split-partition
  "Components after removing edges with raw effective affinity < split_cut;
  eligible iff k>=2 and every component size >= min-region-cols."
  [members cols affgraph t]
  (first (split-compute members cols affgraph t)))

(defn- placement-cache-valid? [cache members columns rid touched-rids geom-version]
  (and cache
       (= (long (:geom-version cache 0)) (long geom-version))
       (identical? members (:members cache))
       (not (and (:dispersed? cache) (contains? touched-rids rid)))))

(defn- placement-cache-entry [members columns info geom-version]
  {:members members
   :geom-version (long geom-version)
   :dispersed? (boolean (:dispersed? info))
   :candidate (:candidate info)})

(defn- split-settled-meta
  "Return {:min-expiry :max-expiry} when every region has a valid split cache
  with no persistent partition and all member pairs qualified; nil otherwise.
  Derived metadata only (ignored by state equality and checkpoints)."
  [regions t]
  (let [entries (mapv (fn [[_ r]]
                        (let [cache (::split-cache (meta r))
                              members (:members r)
                              n (count members)
                              total (quot (* n (dec n)) 2)]
                          (when (and cache
                                     (identical? members (:members cache))
                                     (< (long t) (long (:expiry cache)))
                                     (nil? (:part cache))
                                     (= (count (:qual-set cache)) total))
                            (long (:expiry cache)))))
                      regions)]
    (when (every? some? entries)
      (if (empty? entries)
        {:min-expiry Long/MAX_VALUE :max-expiry Long/MIN_VALUE}
        {:min-expiry (long (reduce min entries))
         :max-expiry (long (reduce max entries))}))))

(defn- build-structure-cache [state]
  (let [regions (:regions state)
        roc (into {} (for [[rid r] regions cid (:members r)] [cid rid]))
        ungrouped (set (for [[cid c] (:columns state)
                             :when (nil? (:region-id c))] cid))
        edges (:edges (:affinity state))
        cross (reduce (fn [cm [pair _]]
                        (let [[a b] pair
                              ra (get roc a) rb (get roc b)]
                          (if (and ra rb (not= ra rb))
                            (update cm (region-pair ra rb) (fnil conj #{}) pair)
                            cm)))
                      {} edges)]
    {:roc roc :cross cross :ungrouped ungrouped}))

(defn- update-structure-cross [cache aff touched-pairs]
  (let [roc (:roc cache) cm (:cross cache) edges (:edges aff)]
    (if (empty? touched-pairs)
      cache
      (assoc cache :cross
             (reduce (fn [m pair]
                       (let [[a b] pair
                             ra (get roc a) rb (get roc b)]
                         (if (and ra rb (not= ra rb))
                           (let [rp (region-pair ra rb)]
                             (if (get edges pair)
                               (update m rp (fnil conj #{}) pair)
                               (let [s (disj (get m rp #{}) pair)]
                                 (if (seq s) (assoc m rp s) (dissoc m rp)))))
                           m)))
                     cm touched-pairs)))))

(defn- col-death-due [c]
  (if (some? (:last-active-event c))
    (+ (long (:last-active-event c)) life/col-death-patience)
    (max 1 (- life/col-death-patience (long (:inactivity-count c 0))))))

(defn- region-death-due [r]
  (if (some? (:last-active-event r))
    (+ (long (:last-active-event r)) life/region-death-patience)
    (max 1 (- life/region-death-patience (long (:inactivity-count r 0))))))

(defn- rebuild-inactivity-meta [state]
  (let [t0 (long (:last-event-index state 0))
        cols (:columns state)
        regs (:regions state)
        col-deaths (reduce (fn [m [cid c]]
                             (update m (col-death-due c) (fnil conj []) cid))
                           {} cols)
        region-deaths (reduce (fn [m [rid r]]
                                (let [due (if (empty? (:members r)) 1 (region-death-due r))]
                                  (update m due (fnil conj []) rid)))
                              {} regs)
        prev-cols (if (pos? t0)
                    (set (keep (fn [[cid c]] (when (:active? c) cid)) cols))
                    #{})
        prev-regs (if (pos? t0)
                    (set (keep (fn [[rid r]]
                                 (when (= t0 (long (or (:last-active-event r) -1))) rid))
                               regs))
                    #{})]
    {:col-deaths col-deaths :region-deaths region-deaths
     :prev-active-cols prev-cols :prev-active-regions prev-regs}))

(defn- reserve-slot [cs-map slot key]
  (let [slot (long slot)]
    (when (or (contains? (:slots cs-map) slot)
              (contains? (:owners cs-map) key))
      (throw (ex-info "duplicate/conflicting slot reservation"
                      {:error :slot-conflict :slot slot :key key})))
    (-> cs-map
        (assoc-in [:slots slot]
                  {:slot slot :key key :version (long (:version cs-map))})
        (assoc-in [:owners key] slot)
        (cs/register-slot-index slot key))))

(defn- make-node [cid spec]
  (if (:schema spec)
    spec
    (let [node (belief/make-channel-node (assoc spec :channel-id (or (:channel-id spec) cid)))]
      (merge node (select-keys spec [:sum-counts :exposure :successes :failures :counts
                                     :source-weights :regime :forecast-ledger-id])))))

(defn- placement-option
  [rm cols affmap]
  (if (contains? rm :placement)
    (let [p (:placement rm)]
      (if (nil? p)
        {:placement-valid? false :placement-raw-cell nil :placement-cell nil
         :placement-candidate-cell nil :placement-stable-counter 0 :placement-pending? true}
        (merge {:placement-valid? true :placement-stable-counter 0 :placement-pending? false} p)))
    (let [mems (get rm :members [])
          cand (if (seq mems) (life/placement-candidate mems cols affmap) 0)]
      {:placement-valid? true :placement-raw-cell cand :placement-cell cand
       :placement-candidate-cell cand :placement-stable-counter 0 :placement-pending? false})))

(defn make-state
  ([] (make-state {}))
  ([{:keys [seed region-code-slots initial-columns initial-regions initial-edges
            initial-channels initial-birth-counters initial-merge-counters
            initial-split-counters initial-slots position-schedule
            initial-scope-mappings belief-forget belief-shock-discount
            action-model]
      :or {seed 1 region-code-slots 4096}}]
   (let [seed (long seed)
         am (when (some? action-model)
              (if (= :action-model (:type action-model))
                (belief/validate-action-model action-model)
                (belief/make-action-model action-model)))
         bf (double (if (some? belief-forget) belief-forget belief/default-forget))
         bsd (double (if (some? belief-shock-discount)
                       belief-shock-discount belief/default-shock-discount))
         _ (when-not (and (<= 0.0 bf 1.0) (== bf bf))
             (throw (ex-info "belief-forget must be in [0,1]"
                             {:error :invalid-input :belief-forget belief-forget})))
         _ (when-not (and (<= 0.0 bsd 1.0) (== bsd bsd))
             (throw (ex-info "belief-shock-discount must be in [0,1]"
                             {:error :invalid-input :belief-shock-discount belief-shock-discount})))
         reg0 (ids/make-registry)
         ;; columns
         [reg1 cols atom->col]
         (reduce (fn [[r cols amap] c]
                   (let [id (:id c)
                         _ (when-not id (throw (ex-info "initial column requires :id" {:error :invalid-input})))
                         atom (or (:atom c) id)
                         n (or (:n (ids/parse-id id)) -1)
                         r (assoc r :next-col (max (long (:next-col r)) (inc (long n))))
                         col {:id id :atom atom
                              :slice (vec (or (:slice c) (:features c) [0]))
                              :position (life/normalize3 (:position c [1.0 0.0 0.0]))
                              :visit-weight (double (or (:visit-weight c) 1.0))
                              :birth-event (long (or (:birth-event c) 0))
                              :inactivity-count (long (or (:inactivity-count c) 0))
                              :region-id (:region-id c)
                              :last-active-event (:last-active-event c)
                              :active? (boolean (:active? c))}]
                     [(assoc-in r [:tombstones :columns] (disj (get-in r [:tombstones :columns] #{}) id))
                      (assoc cols id col)
                      (assoc amap atom id)]))
                 [reg0 {} {}] (or initial-columns []))
         ;; regions ids
         [reg2 regions-raw]
         (reduce (fn [[r out] rm]
                   (if-let [id (:id rm)]
                     (let [n (or (:n (ids/parse-id id)) -1)]
                       [(assoc r :next-region (max (long (:next-region r)) (inc (long n))))
                        (conj out (assoc rm :id id))])
                     (let [[id r2] (ids/allocate-region r)]
                       [r2 (conj out (assoc rm :id id))])))
                 [reg1 []] (or initial-regions []))
         col->region (reduce (fn [m rm]
                               (reduce (fn [m cid] (assoc m cid (:id rm))) m (:members rm)))
                             {} regions-raw)
         cols (into {} (for [[cid c] cols]
                         [cid (assoc c :region-id (or (get col->region cid) (:region-id c)))]))
         cs0 (cs/make-codespace {:capacity region-code-slots})
         global-schemas (or initial-channels {})
         region-meta
         (mapv (fn [rm]
                 (let [rid (:id rm)
                       members (sort-ids (or (:members rm) []))
                       chans0 (or (:channels rm) {})
                       chans (into {} (for [[cid spec] chans0]
                                        (let [sc (or (:schema spec) (get global-schemas cid))
                                              spec2 (if (:schema spec) spec
                                                        (assoc spec :schema (or sc (:schema spec))))]
                                          [cid (make-node cid spec2)])))
                       head (if-let [h (:decision-head rm)]
                              (if (:schema h) h (decision/make-head h))
                              (decision/make-head))
                       prov-cols (into {} (for [[cid cs] (or (:channel-provenance rm) {})]
                                            [cid (if (set? cs) cs (set cs))]))]
                   {:rm rm :rid rid :members members :channels chans :head head :prov-cols prov-cols}))
                 regions-raw)
         ;; reserve explicit slots
         cs1 (reduce
              (fn [csm {:keys [rid rm]}]
                (if-let [sp (get initial-slots rid)]
                  (let [csm (if-let [ms (:meta sp)]
                              (reserve-slot csm (long ms) (cs/request-key :meta rid nil 0))
                              csm)]
                    (reduce (fn [csm [cid slots]]
                              (reduce (fn [csm [b slot]]
                                        (reserve-slot csm (long slot)
                                                      (cs/request-key :channel rid cid b)))
                                      csm (map-indexed vector slots)))
                            csm (:channels sp)))
                  csm))
              cs0 region-meta)
         missing-meta
         (for [{:keys [rid]} region-meta
               :when (nil? (get-in initial-slots [rid :meta]))]
           {:kind :meta :region-id rid})
         missing-chans
         (for [{:keys [rid channels]} region-meta
               cid (sort-keys (keys channels))
               :let [blocks (cs/block-count (:K (get channels cid)))
                     explicit (get-in initial-slots [rid :channels cid])]
               b (range blocks)
               :when (nil? explicit)]
           {:kind :channel :region-id rid :channel-id cid :block-index b})
         missing-reqs (vec (sort-by (fn [{:keys [kind region-id channel-id block-index]}]
                                      [(if (= kind :meta) 0 1) (pr-str region-id)
                                       (pr-str (or channel-id :meta)) (long (or block-index 0))])
                                    (concat missing-meta missing-chans)))
         [cs2 allocs] (if (seq missing-reqs)
                        (cs/allocate-requests cs1 missing-reqs)
                        [cs1 []])
         alloc-key (into {} (for [a allocs] [(:key a) (:slot a)]))
         ;; build region maps (without placement resolution yet)
         regions0
         (into {}
               (for [{:keys [rm rid members channels head prov-cols]} region-meta]
                 (let [meta-slot (or (get-in initial-slots [rid :meta])
                                     (get alloc-key (cs/request-key :meta rid nil 0)))
                       ch-slots
                       (into {}
                             (for [[cid node] channels
                                   :let [blocks (cs/block-count (:K node))
                                         explicit (get-in initial-slots [rid :channels cid])
                                         slots (if explicit
                                                 (mapv long explicit)
                                                 (mapv #(get alloc-key
                                                             (cs/request-key :channel rid cid %))
                                                       (range blocks)))]]
                               [cid slots]))
                       schema-map (or (:schema-hashes rm)
                                      {:lattice (schema/lattice-schema-hash channels)
                                       :decision (schema/digest (:schema head))})]
                   [rid {:id rid :members (ids/sorted-ids members)
                         :birth-event (long (or (:birth-event rm) 0))
                         :inactivity-count (long (or (:inactivity-count rm) 0))
                         :channels channels
                         :channel-slots ch-slots
                         :meta-slot meta-slot
                         :decision-head head
                         :channel-provenance (into {} (for [[cid cols] prov-cols]
                                                        [cid (set cols)]))
                         :placement (placement-option (assoc rm :members members) cols nil)
                         :schema-hashes schema-map
                         :archived? false :parent-region-id nil}])))
         affgraph (aff/init-graph (or initial-edges []))
         affmap (into {} (for [[pair e] (:edges affgraph)] [pair e]))
         ;; resolve initial placements using actual affinity map
         region-spec-by-id (into {} (for [rm regions-raw] [(:id rm) rm]))
         regions-1
         (into {}
               (for [rid (sort-ids (keys regions0))]
                 (let [r (get regions0 rid)
                       rm (get region-spec-by-id rid)
                       p (placement-option (assoc rm :members (:members r)) cols affmap)]
                   [rid (assoc r :placement p)])))
         regions
         (loop [rids (sort-ids (keys regions-1)) occ #{} out regions-1]
           (if-let [rid (first rids)]
             (let [p (get-in out [rid :placement])]
               (if-not (:placement-valid? p)
                 (recur (rest rids) occ out)
                 (let [raw (long (:placement-raw-cell p))
                       assigned (if (contains? occ raw) (life/nearest-free-cell raw occ) raw)
                       p2 (cond-> (assoc p :placement-raw-cell raw :placement-cell assigned)
                            (nil? (:placement-candidate-cell p))
                            (assoc :placement-candidate-cell raw))]
                   (recur (rest rids) (conj occ assigned)
                          (assoc-in out [rid :placement] p2)))))
             out))
         ;; Precompute placement/split cache metadata for initial regions
         ;; (invisible to state equality/canonical EDN; avoids recompute on
         ;; first commit and supports repeated commits from immutable templates).
         placement-aff-fn
         (let [edges (:edges affgraph)]
           (fn [a b]
             (let [p (aff/canonical-pair a b)]
               (if-let [e (get edges p)]
                 (double (get e :a 0.0))
                 0.0))))
         regions
         (into {}
               (for [[rid r] regions]
                 (let [members (:members r)
                       info (if (seq members)
                              (life/placement-candidate-info members cols placement-aff-fn)
                              {:candidate 0 :dispersed? false})
                       [part expiry qual-set] (split-compute members cols affgraph 1)]
                   [rid (with-meta r
                          (assoc (or (meta r) {})
                                 ::placement-cache (placement-cache-entry members cols info 0)
                                 ::split-cache {:members members :part part :expiry expiry
                                                :qual-set qual-set}
                                 ::cal-keys (into {}
                                                  (for [cid (keys (:channels r))]
                                                    [cid [rid cid]]))))])))
         channel-schemas (merge global-schemas
                                (into {} (for [[rid r] regions
                                               [cid node] (:channels r)]
                                           [cid (:schema node)])))
         birth-counters
         (into {} (for [{:keys [columns counter]} (or initial-birth-counters [])]
                    [(ids/sorted-ids (vec columns)) (long (or counter 0))]))
         merge-counters
         (into {} (for [[[a b] n] (or initial-merge-counters {})]
                    [(region-pair a b) (long n)]))
         split-counters
         (into {}
               (for [[rid counter] (or initial-split-counters {})]
                 (let [r (get regions rid)
                       p (and r (split-partition (:members r) cols affgraph 1))]
                   (when p [rid [p (long counter)]]))))
         split-counters (into {} (remove (comp nil? val) split-counters))
         initial-scope (or initial-scope-mappings {})
         state
         {:seed seed
          :observation-epoch 0 :stream-event-index 0
          :region-map-epoch 0 :output-epoch 0
          :ids reg2
          :columns cols
          :atom->col atom->col
          :active-columns #{}
          :regions regions
          :archived-regions {}
          :archived-channels {}
          :archived-snapshots []
          :affinity affgraph
          :codespace cs2
          :pending {}
          :birth-counters birth-counters
          :merge-counters merge-counters
          :split-counters split-counters
          :scope-mappings (or (:scope-mappings initial-scope)
                              (ids/make-scope-table))
          :provenance (prov/make-provenance)
          :ledger []
          :remap-ledger []
          :candidates {}
          :channel-schemas channel-schemas
          :channel-calibration {}
          :consumer-remap {}
          :bridge (bridge/make-bridge {:enabled? false})
          :position-schedule (vec (or position-schedule []))
          :rng-registry {:sampling {:seed seed :state seed}
                         :birth-jitter {:seed (+ 1 seed) :state (+ 1 seed)}
                         :slot-allocation {:seed (+ 2 seed) :state (+ 2 seed)}
                         :arbiter {:seed seed :state seed}
                         :calibration {:seed (+ 3 seed) :state (+ 3 seed)}
                         :bootstrap {:seed 20261217 :state 20261217}}
          :last-event-index 0
          :initialized? true}
         state (cond-> state
                 (some? belief-forget) (assoc :belief-forget bf)
                 (some? belief-shock-discount) (assoc :belief-shock-discount bsd)
                 (some? am) (assoc :action-model am
                                   :region-last-transitions {}))]
     (with-meta state {::structure-cache (build-structure-cache state)
                       ::inactivity (rebuild-inactivity-meta state)
                       ::geometry-version 0
                       ::split-settled (split-settled-meta regions 0)}))))

;; --- slot / transfer helpers ------------------------------------------------

(defn- alloc-slots-for-channel!
  [state rid cid node]
  (let [blocks (cs/block-count (:K node))
        reqs (vec (for [b (range blocks)]
                    {:kind :channel :region-id rid :channel-id cid :block-index b}))
        [cs' allocs] (cs/allocate-requests (:codespace state) reqs)
        slots (mapv :slot (sort-by :block-index allocs))]
    [(assoc state :codespace cs')
     slots
     (vec (for [a (sort-by :block-index allocs)]
            {:kind :slot-alloc :from {}
             :to {:region-id rid :channel-id cid :slot (:slot a)
                  :block-index (:block-index a)}
             :schema-hashes {} :state-transfer {:mode :fresh}}))]))


(defn- tombstone-region-slots
  "Tombstone meta and channel slots for a retired region. Returns [state entries out-epoch-change]."
  ([state rid] (tombstone-region-slots state rid (get-in state [:regions rid])))
  ([state rid r]
   (let [reg (or r (get-in state [:regions rid]))
         cs0 (:codespace state)
         entries (volatile! [])
         out-changed (volatile! false)
         schema-hashes
         (fn [cs-map]
           {:lattice (get-in reg [:schema-hashes :lattice] "")
            :decision (get-in reg [:schema-hashes :decision] "")
            :output (schema/output-schema-hash (:version cs-map) (:capacity cs-map)
                                               (:slot-width cs-map))})
         tomb (fn [cs key from-map]
                (if-let [slot (get-in cs [:owners key])]
                  (let [sh (schema-hashes cs)
                        from (assoc from-map :slot slot)
                        cs' (cs/tombstone-slot cs slot :kind :slot-retire
                                               :from from
                                               :to {}
                                               :schema-hashes sh
                                               :state-transfer {:mode :archive
                                                                :summary {:region-id rid}})]
                    (vreset! out-changed true)
                    (vswap! entries conj
                            {:kind :slot-retire :from from :to {}
                             :schema-hashes sh
                             :state-transfer {:mode :archive
                                              :summary {:region-id rid}}})
                    cs')
                  cs))
         cs1 (if reg
               (let [cs1 (tomb cs0 (cs/request-key :meta rid nil 0) {:region-id rid})]
                 (reduce (fn [cs cid]
                           (let [slots (get-in reg [:channel-slots cid])]
                             (reduce (fn [cs [b _slot]]
                                       (tomb cs (cs/request-key :channel rid cid b)
                                             {:region-id rid :channel-id cid
                                              :block-index b}))
                                     cs (map-indexed vector slots))))
                         cs1 (sort-keys (keys (:channel-slots reg)))))
               cs0)]
     [(assoc state :codespace cs1) (vec @entries) @out-changed])))

(defn- remove-col-edges [affg col]
  (reduce (fn [a nb]
            (aff/remove-edge-public a (aff/canonical-pair col nb)))
          affg (get-in affg [:adj col])))

(defn- merge-regions
  "Merge retired region into survivor. Returns [state entries output? incompat?]."
  [state survivor-id retired-id t]
  (let [s (get-in state [:regions survivor-id])
        d (get-in state [:regions retired-id])
        members (ids/sorted-ids (concat (:members s) (:members d)))
        entries (volatile! [])
        incompat (volatile! [])
        merged-prov
        (reduce (fn [m [cid cols]]
                  (update m cid (fnil into #{}) (set cols)))
                (into {} (for [[cid cols] (or (:channel-provenance s) {})]
                           [cid (set cols)]))
                (or (:channel-provenance d) {}))
        regs1 (assoc (dissoc (:regions state) retired-id)
                     survivor-id
                     (assoc s :members members
                            :channel-provenance merged-prov))
        state1 (assoc state :regions regs1)
        state2 (update state1 :columns
                       (fn [cols]
                         (into cols (for [m (:members d)
                                          :when (contains? cols m)]
                                      [m (assoc (get cols m) :region-id survivor-id)]))))
        state3 (update state2 :ids ids/retire-region retired-id)
        state4 (assoc-in state3 [:archived-regions retired-id]
                         (assoc d :archived? true :retired-epoch t))
        n-eff (+ (count (:members s)) (count (:members d)))
        out-hash (fn [st]
                   (let [csm (:codespace st)]
                     (schema/output-schema-hash (:version csm) (:capacity csm)
                                                (:slot-width csm))))
        ;; merge channels lexicographically for deterministic transfers/ledger
        state5
        (reduce
         (fn [st cid]
           (let [dnode (get-in d [:channels cid])
                 snode (get-in st [:regions survivor-id :channels cid])]
             (if snode
               (let [[combined status] (belief/combine-nodes snode dnode)
                     sh {:lattice (schema/digest (:schema snode))
                         :decision (get-in s [:schema-hashes :decision] "")
                         :output (out-hash st)}]
                 (if (= status :combined)
                   (do
                     (vswap! entries conj
                             {:kind :merge
                              :from {:region-id retired-id :channel-id cid}
                              :to {:region-id survivor-id :channel-id cid}
                              :schema-hashes sh
                              :state-transfer {:mode :combine
                                               :summary {:n-eff n-eff}}})
                     (-> st
                         (assoc-in [:regions survivor-id :channels cid] combined)
                         (assoc-in [:archived-channels [retired-id cid]]
                                   (belief/archive-node dnode))))
                   (do
                     (vswap! incompat conj
                             {:channel-id cid :reason :schema-incompatible
                              :survivor-schema-digest (schema/digest (:schema snode))
                              :retired-schema-digest (schema/digest (:schema dnode))})
                     (vswap! entries conj
                             {:kind :merge
                              :from {:region-id retired-id :channel-id cid}
                              :to {:region-id survivor-id :channel-id cid}
                              :schema-hashes sh
                              :state-transfer {:mode :archive
                                               :summary {:incompatible_state_retained true}}})
                     (assoc-in st [:archived-channels [retired-id cid]]
                               (belief/archive-node dnode)))))
               (let [[st' slots alloc-entries]
                     (alloc-slots-for-channel! st survivor-id cid dnode)
                     st'' (-> st'
                              (assoc-in [:regions survivor-id :channels cid] dnode)
                              (assoc-in [:regions survivor-id :channel-slots cid] slots))]
                 (vswap! entries conj
                         {:kind :merge
                          :from {:region-id retired-id :channel-id cid}
                          :to {:region-id survivor-id :channel-id cid}
                          :schema-hashes {:lattice (schema/digest (:schema dnode))
                                          :decision ""
                                          :output (out-hash st)}
                          :state-transfer {:mode :copy :summary {:moved true}}})
                 (doseq [e alloc-entries] (vswap! entries conj e))
                 (assoc-in st'' [:archived-channels [retired-id cid]]
                           (belief/archive-node dnode))))))
         state4 (sort-keys (keys (:channels d))))
        ;; decision head combine
        [head' head-status] (decision/combine-heads (:decision-head s) (:decision-head d))
        state6 (if (= head-status :combined)
                 (assoc-in state5 [:regions survivor-id :decision-head] head')
                 state5)
        _ (if (= head-status :combined)
            (vswap! entries conj
                    {:kind :merge
                     :from {:region-id retired-id :channel-id :decision-head}
                     :to {:region-id survivor-id :channel-id :decision-head}
                     :schema-hashes {:decision (schema/digest (:schema (:decision-head s)))
                                     :lattice "" :output ""}
                     :state-transfer {:mode :combine
                                      :summary {:n-a (:visits (:decision-head s))
                                                :n-b (:visits (:decision-head d))}}})
            (do
              (vswap! incompat conj
                      {:channel-id :decision-head :reason :schema-incompatible
                       :survivor-schema-digest (schema/digest (:schema (:decision-head s)))
                       :retired-schema-digest (schema/digest (:schema (:decision-head d)))})
              (vswap! entries conj
                      {:kind :merge
                       :from {:region-id retired-id :channel-id :decision-head}
                       :to {:region-id survivor-id :channel-id :decision-head}
                       :schema-hashes {:decision (schema/digest (:schema (:decision-head s)))
                                       :lattice "" :output ""}
                       :state-transfer {:mode :archive
                                        :summary {:incompatible_state_retained true}}})))
        ;; tombstone retired slots (meta + channels)
        [state7 tomb-entries out-changed] (tombstone-region-slots state6 retired-id d)
        _ (doseq [e tomb-entries] (vswap! entries conj e))
        ;; archive retired decision head
        state8 (assoc state7 :archived-regions
                      (assoc-in (:archived-regions state7) [retired-id :decision-head]
                                (decision/archive-head (:decision-head d))))
        state9 (update state8 :consumer-remap assoc retired-id survivor-id)
        state10 (assoc-in state9 [:regions survivor-id :schema-hashes]
                          {:lattice (schema/lattice-schema-hash
                                     (get-in state9 [:regions survivor-id :channels]))
                           :decision (schema/digest
                                      (:schema (get-in state9 [:regions survivor-id :decision-head])))})
        _ (when (seq @incompat)
            (vswap! entries conj
                    {:kind :merge
                     :from {:region-id retired-id}
                     :to {:region-id survivor-id}
                     :schema-hashes {}
                     :state-transfer {:mode :archive
                                      :summary {:incompatible_state_retained true
                                                :records @incompat}}}))]
    [state10 (vec @entries)
     (boolean (or out-changed (seq @entries))) (seq @incompat)]))

;; --- commit -----------------------------------------------------------------

(defn- next-event-index [state] (inc (long (:observation-epoch state 0))))

(defn- calibrate-and-update-node-legacy
  "Validate/update belief node first, then compute benchmark calibration from
  pre-update predictive statistics. Returns [node' cal']."
  [node ckal outcome]
  (case (:type node)
    :count
    (let [o outcome]
      (when-not (and (number? o) (>= (double o) 0.0))
        (throw (ex-info "count outcome must be non-negative"
                        {:error :invalid-outcome :outcome o})))
      (let [old-sum (double (get node :sum-counts 0.0))
            old-exp (double (get node :exposure 0.0))
            c (double o)
            sc (+ old-sum c)
            ex (+ old-exp 1.0)
            node' (if (= 10 (count node))
                    {:schema (:schema node) :type :count :channel-id (:channel-id node)
                     :K (:K node) :prior (:prior node)
                     :sum-counts sc :exposure ex
                     :source-weights (:source-weights node)
                     :forecast-ledger-id (:forecast-ledger-id node)
                     :archived? (:archived? node)}
                    (assoc node :sum-counts sc :exposure ex))
            a (+ old-sum (double (get-in node [:prior :alpha] 1.0)))
            b (+ old-exp (double (get-in node [:prior :beta] 1.0)))
            mean (/ a b)
            var (+ mean (/ mean (max b 1e-12)))
            sd (Math/sqrt (max (double var) 1e-9))
            z (/ (- (double outcome) (double mean)) (max sd 1e-9))
            cp0 (max 0.0 (+ (double (get ckal :cusum-pos 0.0)) (- z 0.5)))
            cn0 (max 0.0 (+ (double (get ckal :cusum-neg 0.0)) (- (- z) 0.5)))
            [cp cn regime]
            (cond
              (>= cp0 5.0) [0.0 cn0 :shock]
              (>= cn0 5.0) [cp0 0.0 :shock]
              (> cp0 1.0) [cp0 cn0 :rising]
              (> cn0 1.0) [cp0 cn0 :falling]
              :else [cp0 cn0 :stable])
            n (inc (long (:n ckal 0)))
            ckal' (if (= 7 (count ckal))
                    {:n n :mean-ell (:mean-ell ckal) :var-ell (:var-ell ckal)
                     :cusum-pos cp :cusum-neg cn :last-z z :regime regime}
                    (assoc ckal :n n :last-z z
                           :cusum-pos cp :cusum-neg cn :regime regime))]
        [node' ckal']))
    :binary
    (let [node' (belief/update-node node outcome)
          a (+ (long (:successes node 0))
               (double (get-in node [:prior :alpha] 1.0)))
          b (+ (long (:failures node 0))
               (double (get-in node [:prior :beta] 1.0)))
          p (/ a (+ a b))
          q [(- 1.0 p) p]
          idx (if (or (= outcome true) (= outcome 1) (= outcome 1.0)) 1 0)]
      [node' (cal/benchmark-cat-step ckal q idx)])
    (:categorical :binned)
    (let [k (long outcome)
          K (long (:K node))]
      (when-not (and (>= k 0) (< k K))
        (throw (ex-info "outcome outside declared support"
                        {:error :invalid-outcome :outcome outcome :K K})))
      (let [counts (:counts node)
            prior (:prior node)
            new-counts (assoc counts k (inc (long (get counts k 0))))
            node' (if (= 9 (count node))
                    {:schema (:schema node) :type (:type node)
                     :channel-id (:channel-id node) :K (:K node)
                     :prior (:prior node) :counts new-counts
                     :source-weights (:source-weights node)
                     :forecast-ledger-id (:forecast-ledger-id node)
                     :archived? (:archived? node)}
                    (assoc node :counts new-counts))
            cs-k (+ (double (get counts k 0))
                    (double (get prior k 1.0)))
            tot (loop [i 0 acc 0.0]
                  (if (< i K)
                    (let [cs-i (+ (double (nth counts i 0))
                                  (double (nth prior i 1.0)))]
                      (recur (inc i) (+ acc cs-i)))
                    acc))
            q-k (/ cs-k tot)
            ell (Math/log (max q-k 1e-300))
            mean-ell (:mean-ell ckal)
            var-ell (:var-ell ckal)
            sd (Math/sqrt (max (double var-ell) 1e-12))
            z (/ (- ell (double mean-ell)) (max sd 1e-6))
            mean2 (+ (* 0.99 (double mean-ell)) (* 0.01 ell))
            d (- ell (double mean-ell))
            d2 (* d d)
            var2 (+ (* 0.99 (double var-ell)) (* 0.01 d2))
            cp0 (max 0.0 (+ (double (get ckal :cusum-pos 0.0)) (- z 0.5)))
            cn0 (max 0.0 (+ (double (get ckal :cusum-neg 0.0)) (- (- z) 0.5)))
            [cp cn regime]
            (cond
              (>= cp0 5.0) [0.0 cn0 :shock]
              (>= cn0 5.0) [cp0 0.0 :shock]
              (> cp0 1.0) [cp0 cn0 :rising]
              (> cn0 1.0) [cp0 cn0 :falling]
              :else [cp0 cn0 :stable])
            n (inc (long (:n ckal 0)))
            ckal' (if (= 7 (count ckal))
                    {:n n :mean-ell mean2 :var-ell var2
                     :cusum-pos cp :cusum-neg cn :last-z z :regime regime}
                    (assoc ckal :n n :mean-ell mean2 :var-ell var2
                           :last-z z :cusum-pos cp :cusum-neg cn :regime regime))]
        [node' ckal']))
    (let [node' (belief/update-node node outcome)]
      [node' ckal])))

(declare calibrate-and-update-node-decayed)

(defn- calibrate-and-update-node
  "Validate/update belief node and compute benchmark calibration from
  pre-update predictive statistics. The additive legacy path is used when
  :belief-forget and :belief-shock-discount are both 1.0; otherwise applies
  exponential forgetting and CUSUM shock discounting. Returns [node' cal']."
  ([node ckal outcome]
   (calibrate-and-update-node-legacy node ckal outcome))
  ([node ckal outcome forget shock-discount]
   (let [f (double forget)
         sd (double shock-discount)]
     (if (and (== f 1.0) (== sd 1.0))
       (calibrate-and-update-node-legacy node ckal outcome)
       (calibrate-and-update-node-decayed node ckal outcome f sd)))))

(defn- calibrate-and-update-node-decayed
  "Forgetting/shock-discounting calibration update path (opt-in). Returns [node' cal']."
  [node ckal outcome forget shock-discount]
   (let [[node0 ckal']
         (case (:type node)
           :count
           (let [o outcome
                 _ (when-not (and (number? o) (>= (double o) 0.0))
                     (throw (ex-info "count outcome must be non-negative"
                                     {:error :invalid-outcome :outcome o})))
                 old-sum (double (get node :sum-counts 0.0))
                 old-exp (double (get node :exposure 0.0))
                 sum-d (if (zero? old-sum) old-sum (* forget old-sum))
                 exp-d (if (zero? old-exp) old-exp (* forget old-exp))
                 sc (double (+ (double sum-d) (double o)))
                 ex (+ (double exp-d) 1.0)
                 node0 (if (= 10 (count node))
                         {:schema (:schema node) :type :count
                          :channel-id (:channel-id node) :K (:K node)
                          :prior (:prior node) :sum-counts sc :exposure ex
                          :source-weights (:source-weights node)
                          :forecast-ledger-id (:forecast-ledger-id node)
                          :archived? (:archived? node)}
                         (assoc node :sum-counts sc :exposure ex))
                 a (+ old-sum (double (get-in node [:prior :alpha] 1.0)))
                 b (+ old-exp (double (get-in node [:prior :beta] 1.0)))
                 mean (/ a b)
                 var (+ mean (/ mean (max b 1e-12)))
                 sd (Math/sqrt (max (double var) 1e-9))
                 z (/ (- (double outcome) (double mean)) (max sd 1e-9))
                 cp0 (max 0.0 (+ (double (get ckal :cusum-pos 0.0)) (- z 0.5)))
                 cn0 (max 0.0 (+ (double (get ckal :cusum-neg 0.0)) (- (- z) 0.5)))
                 [cp cn regime]
                 (cond
                   (>= cp0 5.0) [0.0 cn0 :shock]
                   (>= cn0 5.0) [cp0 0.0 :shock]
                   (> cp0 1.0) [cp0 cn0 :rising]
                   (> cn0 1.0) [cp0 cn0 :falling]
                   :else [cp0 cn0 :stable])
                 n (inc (long (:n ckal 0)))
                 ckal' (if (= 7 (count ckal))
                         {:n n :mean-ell (:mean-ell ckal) :var-ell (:var-ell ckal)
                          :cusum-pos cp :cusum-neg cn :last-z z :regime regime}
                         (assoc ckal :n n :last-z z
                                :cusum-pos cp :cusum-neg cn :regime regime))]
             [node0 ckal'])
           :binary
           (let [old-s (get node :successes 0)
                 old-f (get node :failures 0)
                 b (cond
                     (or (= outcome true) (= outcome 1) (= outcome 1.0)) 1
                     (or (= outcome false) (= outcome 0) (= outcome 0.0)) 0
                     :else (throw (ex-info "binary outcome must be 0/1"
                                           {:error :invalid-outcome :outcome outcome})))
                 s-d (if (or (== forget 1.0) (zero? (double old-s)))
                       old-s (* forget (double old-s)))
                 f-d (if (or (== forget 1.0) (zero? (double old-f)))
                       old-f (* forget (double old-f)))
                 node0 (if (= b 1)
                         (assoc node :successes (inc s-d) :failures f-d)
                         (assoc node :failures (inc f-d) :successes s-d))
                 a (+ (double old-s) (double (get-in node [:prior :alpha] 1.0)))
                 b0 (+ (double old-f) (double (get-in node [:prior :beta] 1.0)))
                 p (/ a (+ a b0))
                 q [(- 1.0 p) p]
                 idx (if (= b 1) 1 0)]
             [node0 (cal/benchmark-cat-step ckal q idx)])
           (:categorical :binned)
           (let [K (long (:K node))
                 k (long outcome)
                 _ (when-not (and (>= k 0) (< k K))
                     (throw (ex-info "outcome outside declared support"
                                     {:error :invalid-outcome :outcome outcome :K K})))
                 counts (:counts node)
                 new-counts
                 (if (== forget 1.0)
                   (assoc counts k (inc (get counts k 0)))
                   (let [n (count counts)]
                     (loop [i 0 out (transient counts)]
                       (if (< i n)
                         (let [v (nth counts i)]
                           (recur (inc i)
                                  (if (zero? (double v))
                                    out
                                    (assoc! out i (* forget (double v))))))
                         (let [out (persistent! out)]
                           (assoc out k (inc (get out k 0))))))))
                 node0 (if (= 9 (count node))
                         {:schema (:schema node) :type (:type node)
                          :channel-id (:channel-id node) :K (:K node)
                          :prior (:prior node) :counts new-counts
                          :source-weights (:source-weights node)
                          :forecast-ledger-id (:forecast-ledger-id node)
                          :archived? (:archived? node)}
                         (assoc node :counts new-counts))
                 prior (:prior node)
                 cs-k (+ (double (get counts k 0))
                         (double (get prior k 1.0)))
                 tot (loop [i 0 acc 0.0]
                       (if (< i K)
                         (let [cs-i (+ (double (nth counts i 0))
                                       (double (nth prior i 1.0)))]
                           (recur (inc i) (+ acc cs-i)))
                         acc))
                 q-k (/ cs-k tot)
                 ell (Math/log (max q-k 1e-300))
                 mean-ell (:mean-ell ckal)
                 var-ell (:var-ell ckal)
                 sd (Math/sqrt (max (double var-ell) 1e-12))
                 z (/ (- ell (double mean-ell)) (max sd 1e-6))
                 mean2 (+ (* 0.99 (double mean-ell)) (* 0.01 ell))
                 d (- ell (double mean-ell))
                 d2 (* d d)
                 var2 (+ (* 0.99 (double var-ell)) (* 0.01 d2))
                 cp0 (max 0.0 (+ (double (get ckal :cusum-pos 0.0)) (- z 0.5)))
                 cn0 (max 0.0 (+ (double (get ckal :cusum-neg 0.0)) (- (- z) 0.5)))
                 [cp cn regime]
                 (cond
                   (>= cp0 5.0) [0.0 cn0 :shock]
                   (>= cn0 5.0) [cp0 0.0 :shock]
                   (> cp0 1.0) [cp0 cn0 :rising]
                   (> cn0 1.0) [cp0 cn0 :falling]
                   :else [cp0 cn0 :stable])
                 n (inc (long (:n ckal 0)))
                 ckal' (if (= 7 (count ckal))
                         {:n n :mean-ell mean2 :var-ell var2
                          :cusum-pos cp :cusum-neg cn :last-z z :regime regime}
                         (assoc ckal :n n :mean-ell mean2 :var-ell var2
                                :last-z z :cusum-pos cp :cusum-neg cn :regime regime))]
             [node0 ckal'])
           (throw (ex-info "cannot update non-channel node" {:error :invalid-node})))
         sd (double shock-discount)
         node' (if (and (not (== sd 1.0)) (= :shock (:regime ckal')))
                 (belief/shock-discount node0 sd)
                 node0)]
     [node' ckal']))

(defn- update-channel!
  "Update one region channel and return [state' pre/current last-z]."
  [state rid cid outcome]
  (let [ck-key [rid cid]
        node (get-in state [:regions rid :channels cid])
        ckal (or (get-in state [:channel-calibration ck-key])
                 (cal/make-benchmark-channel-cal))
        forget (double (or (:belief-forget state) belief/default-forget))
        shock-discount (double (or (:belief-shock-discount state)
                                   belief/default-shock-discount))
        [node' ckal'] (calibrate-and-update-node node ckal outcome
                                                 forget shock-discount)]
    [(-> state
         (assoc-in [:regions rid :channels cid] node')
         (assoc-in [:channel-calibration ck-key] ckal'))
     (:last-z ckal')]))

(defn phase-prepare
  "Prepare one committed event: validate input, process observations/pending,
  due scheduler skipping co-observed evictions, bounded touch-pairs, lazy
  activity field updates, and death due scheduling. Returns [state ctx]."
  [state event]
  (let [t (next-event-index state)
        ev (input/validate-event-at event t)
        cache0 (or (::structure-cache (meta state))
                   (build-structure-cache state))
        inh0 (or (::inactivity (meta state))
                 (rebuild-inactivity-meta state))
        prev-active-cols (:prev-active-cols inh0)
        prev-active-regions (:prev-active-regions inh0)
;; Step 3b: process observations, pending atoms, active columns
        ;; (computed before due processing so current co-observation can
        ;; supersede a due eviction at the same event t)
        obs (:observations ev)
        pending0 (if (empty? (:pending state))
                   {}
                   (reduce (fn [m [atom evs]]
                             (let [evs2 (vec (filter #(>= (long %) (- t life/col-birth-window -1)) evs))]
                               (if (seq evs2) (assoc m atom evs2) (dissoc m atom))))
                           (:pending state) (:pending state)))
        cols-map (:columns state)
        atom-col (:atom->col state)
        roc0 (:roc cache0)
        [obs-by-ident active-cols active-region-ids new-pending]
        (loop [xs (seq obs) om nil ac #{} ar #{} pend pending0]
          (if-let [o (first xs)]
            (let [ident (:entity-id o)]
              (if (get cols-map ident)
                (recur (rest xs) om
                       (conj ac ident)
                       (if-let [rid (get roc0 ident)] (conj ar rid) ar)
                       pend)
                (if-let [cid (get atom-col ident)]
                  (recur (rest xs) om
                         (conj ac cid)
                         (if-let [rid (get roc0 cid)] (conj ar rid) ar)
                         pend)
                  (if (and om (contains? om ident))
                    (recur (rest xs) (assoc om ident o) ac ar pend)
                    (let [evs (conj (vec (get pend ident [])) t)]
                      (recur (rest xs) (assoc (or om {}) ident o) ac ar
                             (assoc pend ident evs)))))))
            [om ac ar pend]))
        ;; Step 3a: due scheduler (skip eviction entries due at t for pairs
        ;; touched by current event evidence; touch-pairs evaluates hysteresis
        ;; on the post-evidence affinity for event t)
        due-due-at? (some #(<= (long %) (long t))
                          (keys (:due (:affinity state))))
        [aff1 _touched-count]
        (if due-due-at?
          (let [pre-cp (aff/candidate-pairs (:affinity state) active-cols
                                            (:hints ev))
                aff-due (aff/process-due-at (:affinity state) t
                                            (set (:pairs pre-cp)))]
            (aff/touch-pairs aff-due active-cols (:hints ev) t pre-cp))
          (aff/touch-pairs (:affinity state) active-cols (:hints ev) t))
        touched-pairs (get (meta aff1) :holon.region.affinity/last-touched-pairs)
        same-region-active? (<= (count active-region-ids) 1)
        cache1 (if (and (empty? (:cross cache0))
                        (empty? (:hints ev))
                        same-region-active?)
                 cache0
                 (update-structure-cross cache0 aff1 touched-pairs))
        ;; Lazy activity: only active/deactivated columns and regions need
        ;; eager field updates; death times are derived from timestamps/due map.
        cols-base (:columns state)
        ;; Update active columns while capturing their old due keys so stale
        ;; due entries are replaced in place instead of accumulating.
        [cols-updated col-rem-key col-rem-tv col-rem-map]
        (loop [xs (seq active-cols) cols cols-base rk nil rtv nil rmap nil]
          (if-let [cid (first xs)]
            (if-let [c (get cols-base cid)]
              (let [l (:last-active-event c)
                    dk (if (some? l)
                         (+ (long l) life/col-death-patience)
                         (max 1 (- life/col-death-patience
                                   (long (:inactivity-count c 0)))))
                    cols2 (assoc cols cid
                                 (assoc c :inactivity-count 0
                                          :last-active-event t :active? true))]
                (if (< (long dk) (long t))
                  (recur (rest xs) cols2 rk rtv rmap)
                  (cond
                    rmap
                    (if-let [tv (get rmap dk)]
                      (do (conj! tv cid)
                          (recur (rest xs) cols2 rk rtv rmap))
                      (recur (rest xs) cols2 rk rtv
                             (assoc rmap dk (conj! (transient []) cid))))
                    (nil? rk)
                    (recur (rest xs) cols2 dk
                           (conj! (transient []) cid) nil)
                    (= dk rk)
                    (do (conj! rtv cid)
                        (recur (rest xs) cols2 rk rtv nil))
                    :else
                    (recur (rest xs) cols2 rk rtv
                           (assoc {rk rtv} dk
                                  (conj! (transient []) cid))))))
              (recur (rest xs) cols rk rtv rmap))
            [cols rk rtv rmap]))
        cols-updated
        (loop [xs (seq prev-active-cols) cols cols-updated]
          (if-let [cid (first xs)]
            (let [c (get cols-base cid)]
              (if (and c (not (contains? active-cols cid)))
                (let [l (:last-active-event c)
                      c' (if (some? l)
                           (assoc c :active? false
                                    :inactivity-count (- t (long l)))
                           (assoc c :active? false))]
                  (recur (rest xs) (assoc cols cid c')))
                (recur (rest xs) cols)))
            cols))
        ;; region inactivity counters (before deaths) based on active members
        regs0 (:regions state)
        [regs1 reg-due-removals]
        (loop [xs (seq active-region-ids) regs regs0 rem {}]
          (if-let [rid (first xs)]
            (if-let [r (get regs0 rid)]
              (let [dk (if (empty? (:members r)) 1 (region-death-due r))
                    rem (if (< (long dk) (long t))
                          rem
                          (if-let [tv (get rem dk)]
                            (do (conj! tv rid) rem)
                            (assoc rem dk (conj! (transient []) rid))))
                    r' (assoc r :inactivity-count 0 :last-active-event t)]
                (recur (rest xs) (assoc regs rid r') rem))
              (recur (rest xs) regs rem))
            [regs rem]))
        regs1 (loop [xs (seq prev-active-regions) regs regs1]
                (if-let [rid (first xs)]
                  (let [r (get regs0 rid)]
                    (if (and r (not (contains? active-region-ids rid)))
                      (if (some? (:last-active-event r))
                        (recur (rest xs)
                               (assoc regs rid
                                      (assoc r :inactivity-count
                                             (- t (long (:last-active-event r))))))
                        (recur (rest xs) regs))
                      (recur (rest xs) regs)))
                  regs))
        st2 (assoc state
                   :affinity aff1
                   :pending new-pending
                   :columns cols-updated
                   :active-columns active-cols
                   :regions regs1)
        ;; schedule deaths for active columns/regions; old due entries for the
        ;; same entities are removed before inserting the new due key.
        col-due (when (seq active-cols) (+ t life/col-death-patience))
        col-deaths0 (:col-deaths inh0)
        remove-due
        (fn [d dk ids]
          (if-let [v (get d dk)]
            (let [id-set (set ids)]
              (if (and (= (count v) (count ids))
                       (every? #(contains? id-set %) v))
                (dissoc d dk)
                (let [kept (vec (remove #(contains? id-set %) v))]
                  (if (seq kept) (assoc d dk kept) (dissoc d dk)))))
            d))
        col-deaths-rem
        (if col-rem-map
          (reduce (fn [d [dk tv]]
                    (remove-due d dk (persistent! tv)))
                  col-deaths0 col-rem-map)
          (if col-rem-key
            (remove-due col-deaths0 col-rem-key
                            (persistent! col-rem-tv))
            col-deaths0))
        col-deaths1 (if col-due
                      (let [existing (get col-deaths-rem col-due)]
                        (assoc col-deaths-rem col-due
                               (if (seq existing)
                                 (into existing active-cols)
                                 (vec active-cols))))
                      col-deaths-rem)
        reg-due (when (seq active-region-ids) (+ t life/region-death-patience))
        region-deaths0 (:region-deaths inh0)
        region-deaths-rem
        (reduce (fn [d [dk tv]]
                  (remove-due d dk (persistent! tv)))
                region-deaths0 reg-due-removals)
        region-deaths1 (if reg-due
                         (let [existing (get region-deaths-rem reg-due)]
                           (assoc region-deaths-rem reg-due
                                  (if (seq existing)
                                    (into existing active-region-ids)
                                    (vec active-region-ids))))
                         region-deaths-rem)
        ctx {:t t :ev ev
             :obs-by-ident obs-by-ident :active-cols active-cols
             :cache1 cache1
             :active-region-ids active-region-ids
             :geometry-version (long (::geometry-version (meta state) 0))
             :placement-settled (::placement-settled (meta state))
             :col-deaths col-deaths1 :region-deaths region-deaths1}]
    [st2 ctx]))

(defn- phase-death-slow
  "PHASE 1: column and region deaths with exact death>birth precedence."
  [state ctx]
  (let [t (:t ctx)
        ledger (volatile! (:ledger ctx []))
        region-map-change (volatile! (:region-map-change? ctx false))
        output-change (volatile! (:output-change? ctx false))
        touched-regions (volatile! (:touched-regions ctx #{}))
        touch-region! (fn [rid] (vswap! touched-regions conj rid))
        add-entry! (fn [e] (vswap! ledger conj e))
        st2 state
        cols-updated (:columns state)
        col-deaths1 (:col-deaths ctx {})
        region-deaths1 (:region-deaths ctx {})
;; --- PHASE 1: DEATH ------------------------------------------------
        col-due-keys (vec (for [dk (keys col-deaths1)
                                :when (<= (long dk) (long t))]
                            (long dk)))
        reg-due-keys (vec (for [dk (keys region-deaths1)
                                :when (<= (long dk) (long t))]
                            (long dk)))]
    (if (and (empty? col-due-keys) (empty? reg-due-keys))
      [state ctx]
      (let [dead-cols
        (sort-ids
         (distinct
          (for [dk col-due-keys
                cid (get col-deaths1 dk)
                :let [c (get cols-updated cid)]
                :when (and c (= (long (col-death-due c)) (long dk)))]
            cid)))
        col-deaths2 (if (seq col-due-keys)
                      (apply dissoc col-deaths1 col-due-keys)
                      col-deaths1)
        ;; kill columns
        dead-col-rids (volatile! #{})
        [st3 _]
        (reduce (fn [[st _] cid]
                  (let [c (get-in st [:columns cid])
                        rid (:region-id c)
                        l (:last-active-event c)
                        archived-count (if (some? l)
                                         (- t (long l))
                                         (+ (long (:inactivity-count c 0)) t))
                        _ (when rid (vswap! dead-col-rids conj rid))
                        st (-> st
                               (update :columns dissoc cid)
                               (update :atom->col dissoc (:atom c))
                               (update :ids ids/retire-col cid)
                               (update :affinity remove-col-edges cid)
                               (assoc-in [:archived-regions [:column cid]]
                                         (assoc c :archived? true :retired-epoch t
                                                :inactivity-count archived-count)))
                        st2 (if rid
                              (do
                                (touch-region! rid)
                                (vswap! region-map-change (constantly true))
                                (if (contains? (:regions st) rid)
                                  (let [members (vec (remove #(= cid %) (get-in st [:regions rid :members])))]
                                    (assoc-in st [:regions rid :members] members))
                                  st))
                              st)]
                    (add-entry! {:kind :death :from {:column-id cid :region-id rid}
                                 :to {} :phase-rank 0
                                 :state-transfer {:mode :archive :summary {:column-id cid}}})
                    [st2 true]))
                [st2 false] dead-cols)
        ;; region deaths: due map (stale-checked) or emptied by column deaths
        due-dead-regions
        (for [dk reg-due-keys
              rid (get region-deaths1 dk)
              :let [r (get-in st3 [:regions rid])]
              :when (and r (or (empty? (:members r))
                               (= (long (region-death-due r)) (long dk))))]
          rid)
        emptied-regions
        (for [rid @dead-col-rids
              :let [r (get-in st3 [:regions rid])]
              :when (and r (empty? (:members r)))]
          rid)
        dead-regions (sort-ids (distinct (concat due-dead-regions emptied-regions)))
        region-deaths2 (if (seq reg-due-keys)
                         (apply dissoc region-deaths1 reg-due-keys)
                         region-deaths1)
        [st4 _]
        (reduce (fn [[st _] rid]
                  (let [r (get-in st [:regions rid])
                        [st tomb-entries out?] (tombstone-region-slots st rid)
                        st (update st :regions dissoc rid)
                        st (update st :ids ids/retire-region rid)
                        l (:last-active-event r)
                        archived-count (if (some? l)
                                         (- t (long l))
                                         (+ (long (:inactivity-count r 0)) t))
                        st (assoc-in st [:archived-regions rid]
                                     (-> r
                                         (assoc :archived? true :retired-epoch t
                                                :inactivity-count archived-count
                                                :decision-head
                                                (decision/archive-head (:decision-head r)))))
                        st (reduce (fn [st [cid node]]
                                     (assoc-in st [:archived-channels [rid cid]]
                                               (belief/archive-node node)))
                                   st (:channels r))]
                    (vswap! region-map-change (constantly true))
                    (when out? (vreset! output-change true))
                    (add-entry! {:kind :death :from {:region-id rid} :to {}
                                 :phase-rank 0
                                 :state-hashes {} :state-transfer {:mode :archive
                                                                   :summary {:region-id rid}}})
                    (doseq [e tomb-entries] (add-entry! (assoc e :phase-rank 0)))
                    (let [st (update st :columns
                                     (fn [cols]
                                       (reduce (fn [cs cid]
                                                 (if (contains? cs cid)
                                                   (assoc-in cs [cid :region-id] nil)
                                                   cs))
                                               cols (:members r))))]
                      [st true])))
                [st3 false] dead-regions)]
        [st4 (assoc ctx
                    :ledger @ledger
                    :region-map-change? @region-map-change
                    :output-change? @output-change
                    :touched-regions @touched-regions
                    :structure-changed? (or (:structure-changed? ctx false)
                                            (boolean (seq dead-cols))
                                            (boolean (seq dead-regions)))
                    :dead-cols dead-cols :dead-regions dead-regions
                    :col-deaths col-deaths2 :region-deaths region-deaths2)]))))

(defn phase-death
  "PHASE 1: column and region deaths with exact death>birth precedence."
  [state ctx]
  (let [t (:t ctx)
        cd (:col-deaths ctx {})
        rd (:region-deaths ctx {})]
    (if (or (some #(<= (long %) (long t)) (keys cd))
            (some #(<= (long %) (long t)) (keys rd)))
      (phase-death-slow state ctx)
      [state ctx])))

(defn phase-birth
  "PHASE 2: column births from pending window and region births from active
  ungrouped components."
  [state ctx]
  (let [t (:t ctx)
        st4 state
        ungrouped-cache (:ungrouped (:cache1 ctx))
        no-birth-work? (and (empty? (:pending st4))
                            (empty? (:dead-cols ctx))
                            (empty? (:dead-regions ctx))
                            (some? ungrouped-cache)
                            (empty? ungrouped-cache))]
    (if no-birth-work?
      [(if (empty? (:birth-counters st4)) st4 (assoc st4 :birth-counters {}))
       ctx]
      (let [obs-by-ident (:obs-by-ident ctx {})
        ledger (volatile! (:ledger ctx []))
        region-map-change (volatile! (:region-map-change? ctx false))
        output-change (volatile! (:output-change? ctx false))
        add-entry! (fn [e] (vswap! ledger conj e))
        col-deaths2 (:col-deaths ctx {})
        region-deaths2 (:region-deaths ctx {})
;; --- PHASE 2: BIRTH ------------------------------------------------
        ;; column births from pending >=2, excluding atoms now owned
        ready-atoms (vec (sort-atoms (for [[atom evs] (:pending st4)
                                           :when (and (>= (count evs) life/col-birth-min-obs)
                                                      (not (get (:atom->col st4) atom)))]
                                       atom)))
        [st5 new-cols]
        (reduce (fn [[st allocated] atom]
                  (let [evs (get-in st [:pending atom])
                        sl (get-in st [:columns (get (:atom->col st) atom) :slice] [0])
                        [cid st] (ids/alloc-col st)
                        obs0 (get obs-by-ident atom)
                        slice (vec (or (:features obs0) (:slice obs0) sl))
                        pos (life/normalize3 (or (:position obs0) [1.0 0.0 0.0]))
                        col {:id cid :atom atom :slice slice :position pos
                             :visit-weight 1.0 :birth-event t :inactivity-count 0
                             :region-id nil :active? true :last-active-event t}
                        st (-> st
                               (assoc-in [:columns cid] col)
                               (assoc-in [:atom->col atom] cid)
                               (update :pending dissoc atom))]
                    (vswap! region-map-change (constantly true))
                    (add-entry! {:kind :birth :from {} :to {:column-id cid}
                                 :phase-rank 1
                                 :state-transfer {:mode :fresh :summary {:atom atom}}})
                    [(assoc-in st [:columns cid] col) (conj allocated cid)]))
                [st4 []] ready-atoms)
        col-deaths3 (if (seq new-cols)
                      (update col-deaths2 (+ t life/col-death-patience)
                              (fnil into []) (sort-ids new-cols))
                      col-deaths2)
        ;; region births: ungrouped columns active-edge connected components
        ungrouped (if (and (empty? (:dead-cols ctx))
                           (empty? (:dead-regions ctx))
                           (empty? new-cols)
                           (contains? (:cache1 ctx) :ungrouped))
                    (sort-ids (:ungrouped (:cache1 ctx)))
                    (sort-ids (for [[cid c] (:columns st5)
                                    :when (nil? (:region-id c))] cid)))
        comps (aff/active-edge-components (:affinity st5) ungrouped)
        qualifying (vec (for [comp comps
                              :when (and (>= (count comp) life/min-region-cols)
                                         (>= (aff/mean-active-affinity (:affinity st5) comp t)
                                             life/region-enter))]
                          comp))
        qset (set (map (fn [c] (sort-ids c)) qualifying))
        old-bc (:birth-counters st5)
        new-bc (into {}
                     (for [[k v] old-bc
                           :let [kk (sort-ids k)]
                           :when (contains? qset kk)]
                       [kk (inc (long v))]))
        new-bc (reduce (fn [m c] (assoc m c (max 1 (long (get m c 0))))) new-bc qset)
        birth-eligible (sort-id-vectors (for [[k v] new-bc :when (>= (long v) life/birth-patience)] k))
        new-bc (apply dissoc new-bc birth-eligible)
        st5 (assoc st5 :birth-counters new-bc)
        [st6 born-regions]
        (reduce (fn [[st born] members]
                  (let [[rid st] (ids/alloc-region st)
                        meta-req [{:kind :meta :region-id rid}]
                        [cs' allocs] (cs/allocate-requests (:codespace st) meta-req)
                        meta-slot (:slot (first allocs))
                        r {:id rid :members (ids/sorted-ids members)
                           :birth-event t :inactivity-count 0 :last-active-event t :channels {}
                           :channel-slots {} :meta-slot meta-slot
                           :decision-head (decision/make-head)
                           :channel-provenance {}
                           :placement {:placement-valid? false :placement-raw-cell nil
                                       :placement-cell nil :placement-candidate-cell nil
                                       :placement-stable-counter 0 :placement-pending? true}
                           :schema-hashes {:lattice (schema/lattice-schema-hash {})
                                           :decision (schema/decision-schema-hash)}
                           :archived? false :parent-region-id nil}
                        st (-> st
                               (assoc-in [:regions rid] r)
                               (assoc :codespace cs')
                               (update :columns
                                       (fn [cols] (into cols (for [cid members]
                                                               [cid (assoc (get cols cid) :region-id rid)])))))
                        _ (vswap! region-map-change (constantly true))
                        _ (vreset! output-change true)
                        _ (add-entry! {:kind :birth :from {} :to {:region-id rid :slot meta-slot}
                                       :phase-rank 1
                                       :state-transfer {:mode :fresh :summary {:members members}}})
                        _ (add-entry! {:kind :slot-alloc :from {}
                                       :to {:region-id rid :slot meta-slot :block-index 0}
                                       :phase-rank 1
                                       :state-transfer {:mode :fresh}})]
                    [st (conj born rid)]))
                [st5 []] birth-eligible)
        region-deaths3 (if (seq born-regions)
                         (update region-deaths2 (+ t life/region-death-patience)
                                 (fnil into []) (sort-ids born-regions))
                         region-deaths2)]
    [st6 (assoc ctx
                :ledger @ledger
                :region-map-change? @region-map-change
                :output-change? @output-change
                :new-cols new-cols :born-regions born-regions
                :structure-changed? (or (:structure-changed? ctx false)
                                        (boolean (seq new-cols))
                                        (boolean (seq born-regions)))
                :col-deaths col-deaths3 :region-deaths region-deaths3
                :new-region-ids (into (:new-region-ids ctx #{}) born-regions))]))))

(defn- phase-merge-slow
  "PHASE 3: inter-region merge eligible pairs, transitive same-event inheritance."
  [state ctx]
  (let [t (:t ctx)
        st6 state
        dead-cols (:dead-cols ctx [])
        dead-regions (:dead-regions ctx [])
        new-cols (:new-cols ctx [])
        born-regions (:born-regions ctx [])
        cache1 (:cache1 ctx)
        ledger (volatile! (:ledger ctx []))
        region-map-change (volatile! (:region-map-change? ctx false))
        output-change (volatile! (:output-change? ctx false))
        touched-regions (volatile! (:touched-regions ctx #{}))
        touch-region! (fn [rid] (vswap! touched-regions conj rid))
        add-entry! (fn [e] (vswap! ledger conj e))
;; --- PHASE 3: MERGE ------------------------------------------------
        pre-merge-struct? (or (seq dead-cols) (seq dead-regions)
                              (seq new-cols) (seq born-regions))
        cache2 (if pre-merge-struct?
                 (build-structure-cache st6)
                 cache1)
        merge-happened? (volatile! false)
        st8
        (if (empty? (:cross cache2))
          (if (empty? (:merge-counters st6)) st6 (assoc st6 :merge-counters {}))
          (let [cross-pairs (keys (:cross cache2))
                [st7 merge-candidates]
                (let [oldmc (:merge-counters st6)
                      candidates (for [pair (sort-by pr-str (distinct cross-pairs))
                                       :let [[ra rb] pair
                                             inter (aff/inter-region-affinity (:affinity st6)
                                                                               (get-in st6 [:regions ra :members])
                                                                               (get-in st6 [:regions rb :members]) t)]
                                       :when (>= inter life/merge-link)]
                                   [pair inter])
                      counters'
                      (reduce (fn [m [pair inter]]
                                (let [[ra rb] pair
                                      touched? (or (contains? @touched-regions ra)
                                                   (contains? @touched-regions rb))]
                                  (if touched?
                                    (if-let [old (get oldmc pair)]
                                      (assoc m pair (long old))
                                      m)
                                    (assoc m pair (inc (long (get oldmc pair 0)))))))
                              {} candidates)
                      eligible-raw (for [[pair inter] candidates
                                         :let [[ra rb] pair
                                               touched? (or (contains? @touched-regions ra)
                                                            (contains? @touched-regions rb))
                                               cnt (long (get counters' pair 0))]
                                         :when (and (not touched?) (>= cnt life/merge-patience))]
                                     {:pair pair :inter inter :counter cnt})]
                  [(assoc st6 :merge-counters counters') eligible-raw])
                st7 (assoc st7 :merge-counters
                           (into {} (for [[pair cnt] (:merge-counters st7)]
                                      [pair cnt])))
                st8-loop
                (loop [st st7 elig (vec (sort-by (fn [{:keys [pair inter]}]
                                                   [(- (double inter)) (mapv pr-str pair)])
                                                 merge-candidates))]
                  (if-let [{:keys [pair inter]} (first elig)]
                    (let [[ra rb] pair]
                      (if-not (and (contains? (:regions st) ra) (contains? (:regions st) rb))
                        (recur st (rest elig))
                        (let [inter-now (aff/inter-region-affinity (:affinity st)
                                                                   (get-in st [:regions ra :members])
                                                                   (get-in st [:regions rb :members]) t)]
                          (if (< inter-now life/merge-link)
                            (recur st (rest elig))
                            (let [ra-r (get-in st [:regions ra]) rb-r (get-in st [:regions rb])
                                  [surv ret] (let [ca (count (:members ra-r)) cb (count (:members rb-r))]
                                               (cond (> ca cb) [ra rb]
                                                     (> cb ca) [rb ra]
                                                     :else (if (<= (compare (pr-str ra) (pr-str rb)) 0)
                                                             [ra rb] [rb ra])))
                                  oldmc (:merge-counters st)
                                  [st1 entries out? incompat?] (merge-regions st surv ret t)]
                              ;; surviving region activity determined pre-merge old members;
                              ;; retired region removed from next active set
                              (vswap! region-map-change (constantly true))
                              (when out? (vreset! output-change true))
                              (doseq [e entries] (add-entry! (assoc e :phase-rank 2)))
                              (touch-region! surv)
                              (let [counters (reduce dissoc oldmc
                                                     (filter (fn [pair]
                                                               (or (some #(= surv %) pair) (some #(= ret %) pair)))
                                                             (keys oldmc)))
                                    other-rids (remove #(= surv %) (keys (:regions st1)))
                                    counters2
                                    (reduce (fn [cm cr]
                                              (let [i1 (get oldmc (region-pair surv cr) 0)
                                                    i2 (get oldmc (region-pair ret cr) 0)
                                                    inherited (max (long i1) (long i2))]
                                                (if (pos? (long inherited))
                                                  (let [inter2 (aff/inter-region-affinity (:affinity st1)
                                                                                          (get-in st1 [:regions surv :members])
                                                                                          (get-in st1 [:regions cr :members]) t)]
                                                    (if (>= inter2 life/merge-link)
                                                      (assoc cm (region-pair surv cr) inherited)
                                                      cm))
                                                  cm)))
                                            counters other-rids)
                                    new-elig (for [[pair cnt] counters2
                                                   :let [[a b] pair
                                                         ia (aff/inter-region-affinity (:affinity st1)
                                                                                       (get-in st1 [:regions a :members])
                                                                                       (get-in st1 [:regions b :members]) t)]
                                                   :when (and (not= a b)
                                                              (contains? (:regions st1) a)
                                                              (contains? (:regions st1) b)
                                                              (>= ia life/merge-link)
                                                              (>= cnt life/merge-patience)
                                                              (not= pair [ra rb]))]
                                               {:pair pair :inter ia :counter cnt})]
                                (recur (assoc st1 :merge-counters counters2)
                                       (vec (sort-by (fn [{:keys [pair inter]}]
                                                       [(- (double inter)) (mapv pr-str pair)])
                                                     (concat (remove #(= (:pair %) pair) elig)
                                                             new-elig))))))))))
                    st))]
            (when (not= (count (:regions st8-loop)) (count (:regions st6)))
              (vreset! merge-happened? true))
            st8-loop))]
    [st8 (assoc ctx
                :ledger @ledger
                :region-map-change? @region-map-change
                :output-change? @output-change
                :touched-regions @touched-regions
                :cache2 cache2
                :structure-changed? (or (:structure-changed? ctx false)
                                        @merge-happened?)
                :merge-happened? @merge-happened?)]))

(defn phase-merge
  "PHASE 3: inter-region merge eligible pairs, transitive same-event inheritance."
  [state ctx]
  (let [cache1 (:cache1 ctx)
        pre-struct? (or (seq (:dead-cols ctx)) (seq (:dead-regions ctx))
                        (seq (:new-cols ctx)) (seq (:born-regions ctx)))
        cache2 (if pre-struct? (build-structure-cache state) cache1)]
    (if (empty? (:cross cache2))
      [(if (empty? (:merge-counters state)) state (assoc state :merge-counters {}))
       (if pre-struct?
         (assoc ctx
                :cache2 cache2
                :merge-happened? false
                :structure-changed? (:structure-changed? ctx false))
         ctx)]
      (phase-merge-slow state ctx))))

(defn phase-split
  "PHASE 4: partition persistence and split transfers/remaps."
  [state ctx]
  (let [t (:t ctx)
        st8 state
        cache2 (or (:cache2 ctx) (:cache1 ctx))
        merge-happened? (:merge-happened? ctx false)
        region-deaths3 (:region-deaths ctx {})
        touched-regions (volatile! (:touched-regions ctx #{}))
        ledger (volatile! (:ledger ctx []))
        region-map-change (volatile! (:region-map-change? ctx false))
        output-change (volatile! (:output-change? ctx false))
;; --- PHASE 4: SPLIT ------------------------------------------------
        edges8 (:edges (:affinity st8))
        aff-meta (meta (:affinity st8))
        uniform-edge (when (not (:structure-changed? ctx false))
                       (get aff-meta :holon.region.affinity/uniform-edge))
        split-settled0 (::split-settled (meta st8))
        split-fast?
        (and split-settled0
             (not (:structure-changed? ctx false))
             (empty? (:split-counters st8))
             (empty? @touched-regions)
             (< (long t) (long (:min-expiry split-settled0)))
             (if uniform-edge
               (and (>= (double (first uniform-edge)) (double life/split-cut))
                    (let [a (double (first uniform-edge))
                          el (long (second uniform-edge))
                          max-exp (long (:max-expiry split-settled0))
                          dt (- max-exp el)]
                      (or (<= dt 0)
                          (>= (* a (aff/effective-pow (long (dec dt))))
                              (double life/split-cut)))))
               (empty? (get aff-meta :holon.region.affinity/last-touched-pairs))))]
    (if split-fast?
      [st8 ctx]
      (let [touched-by-rid8
            (let [tp (get aff-meta :holon.region.affinity/last-touched-pairs)
                  roc (:roc cache2)]
              (if (empty? tp)
                {}
                (let [grouped
                      (reduce (fn [m pair]
                                (let [ra (get roc (first pair))
                                      rb (get roc (second pair))]
                                  (if (and ra (= ra rb))
                                    (if-let [tv (get m ra)]
                                      (do (conj! tv pair) m)
                                      (assoc m ra (conj! (transient []) pair)))
                                    m)))
                              {} tp)]
                  (into {} (for [[rid tv] grouped] [rid (persistent! tv)])))))
            active-rids4 (keys (:regions st8))
            [split-info split-cache-updates]
        (reduce (fn [[info updates] rid]
                  (let [r (get-in st8 [:regions rid])
                        members (:members r)
                        cache (::split-cache (meta r))
                        base-valid? (and cache
                                         (identical? members (:members cache))
                                         (< (long t) (long (:expiry cache))))
                        touched-here (get touched-by-rid8 rid [])
                        n-members (count members)
                        total-pairs (quot (* n-members (dec n-members)) 2)
                        oldqual0 (:qual-set cache)
                        all-old-qual? (and base-valid?
                                           (= (count oldqual0) total-pairs))
                        [reuse? exp2]
                        (if-not base-valid?
                          [false Long/MAX_VALUE]
                          (if (empty? touched-here)
                            [true (long (:expiry cache))]
                            (if (and uniform-edge all-old-qual?)
                              (let [a (double (first uniform-edge))
                                    el (long (second uniform-edge))]
                                (if (>= a (double life/split-cut))
                                  (let [tc (long (crossing-time-below
                                                  a el life/split-cut))]
                                    [true (min (long (:expiry cache)) tc)])
                                  [false (long (:expiry cache))]))
                              (let [oldqual oldqual0
                                  exp0 (long (:expiry cache))]
                              (loop [pts touched-here
                                     ok? true
                                     exp exp0
                                     pe-a nil pe-l nil pe-eff 0.0
                                     pa nil pl nil ptc Long/MAX_VALUE]
                                (if-let [pair (first pts)]
                                  (let [edge (get edges8 pair)
                                        ea (when edge (double (get edge :a 0.0)))
                                        el (when edge (long (:last edge)))
                                        eff (if (and edge
                                                     (some? pe-a)
                                                     (= ea pe-a) (= el pe-l))
                                              pe-eff
                                              (when edge
                                                (double (aff/effective-a edge t))))
                                        nq? (and edge (>= eff life/split-cut))
                                        oq? (contains? oldqual pair)]
                                    (if (not= nq? oq?)
                                      [false exp]
                                      (if nq?
                                        (let [tc (if (and (some? pa) (= ea pa) (= el pl))
                                                   ptc
                                                   (long (crossing-time-below
                                                          ea el life/split-cut)))]
                                          (recur (rest pts) true
                                                 (min (long exp) tc)
                                                 ea el eff
                                                 ea el tc))
                                        (recur (rest pts) true exp
                                               (if edge ea pe-a)
                                               (if edge el pe-l)
                                               (if edge eff pe-eff)
                                               pa pl ptc))))
                                  [ok? exp]))))))
                        [part expiry qual-set]
                        (if reuse?
                          [(:part cache) exp2 (:qual-set cache)]
                          (split-compute members (:columns st8) (:affinity st8) t))
                        cache' (when (or reuse? (not= expiry (:expiry cache)))
                                 {:members members :part part :expiry expiry
                                  :qual-set qual-set})
                        r' (if (and reuse? (= exp2 (long (:expiry cache))))
                             r
                             (with-meta r (assoc (or (meta r) {})
                                                 ::split-cache cache')))
                        old (get (:split-counters st8) rid)]
                    [(conj info [rid part old])
                     (if (and reuse? (= exp2 (long (:expiry cache))))
                       updates
                       (conj updates [rid r']))]))
                  [[] []] active-rids4)
        st8c (if (seq split-cache-updates)
               (reduce (fn [st [rid r]] (assoc-in st [:regions rid] r)) st8 split-cache-updates)
               st8)
        ;; update split counters first
        split-counters-new
        (reduce (fn [m [rid part [old-part old-cnt]]]
                  (if-not part
                    m
                    (let [same? (and old-part (= part old-part))
                          cnt (if same? (inc (long old-cnt)) 1)]
                      (assoc m rid [part cnt]))))
                {} split-info)
        split-eligible (sort-by (fn [[rid _]] (pr-str rid))
                                (for [[rid part old] split-info
                                      :let [cnt (long (get-in split-counters-new [rid 1] 0))]
                                      :when (and part (not (contains? @touched-regions rid))
                                                 (>= cnt life/split-patience))]
                                  [rid part]))
        split-sib-ids (volatile! [])
        region-deaths4 (volatile! region-deaths3)
        st9
        (reduce
         (fn [st [rid partition]]
           (let [r (get-in st [:regions rid])
                 comps (vec partition)
                 survivor (first (sort-by (fn [c] [(- (count c)) (mapv pr-str c)]) comps))
                 siblings (vec (remove #(= survivor %) (sort-by #(mapv pr-str %) comps)))
                 survset (set survivor)
                 members-set (set (:members r))
                 prov-cols (into {}
                                 (for [[cid v] (or (:channel-provenance r)
                                                  (into {} (for [cid (keys (:channels r))]
                                                             [cid members-set])))]
                                   [cid (if (set? v) v (set v))]))
                 r-channels (:channels r)
                 sib-data
                 (vec (for [comp siblings]
                        (let [child-cols (set comp)
                              [copied fresh]
                              (loop [es (seq r-channels)
                                     copied (transient [])
                                     fresh (transient [])]
                                (if-let [[cid node] (first es)]
                                  (let [pv (get prov-cols cid #{})
                                        in-child? (fn [] (some #(contains? child-cols %) pv))]
                                    (cond
                                      (and (seq pv)
                                           (every? #(contains? child-cols %) pv))
                                      (recur (rest es) (conj! copied [cid node]) fresh)
                                      (and (in-child?)
                                           (some #(contains? survset %) pv))
                                      (recur (rest es) copied (conj! fresh cid))
                                      :else
                                      (recur (rest es) copied fresh)))
                                  [(persistent! copied) (persistent! fresh)]))]
                          {:comp comp :child-cols child-cols
                           :copied copied :fresh fresh})))
                 [st sib-ids]
                 (reduce (fn [[st ids] _]
                           (let [[nid st] (ids/alloc-region st)]
                             [st (conj ids nid)]))
                         [st []] sib-data)
                 _ (when (seq sib-ids)
                     (vswap! split-sib-ids into sib-ids)
                     (vswap! region-deaths4 update (+ t life/region-death-patience)
                             (fnil into []) (sort-ids sib-ids)))
                 sib-chans (mapv (fn [sd]
                                   (merge (into {} (:copied sd))
                                          (into {} (for [cid (:fresh sd)]
                                                     [cid (get-in r [:channels cid])]))))
                                 sib-data)
                 req-list (vec (concat
                                (for [sid sib-ids]
                                  {:kind :meta :region-id sid})
                                (for [[sid chans] (map vector sib-ids sib-chans)
                                      cid (sort-by pr-str (keys chans))
                                      :let [node (get chans cid)]
                                      b (range (cs/block-count (:K node)))]
                                  {:kind :channel :region-id sid :channel-id cid
                                   :block-index b})))
                 [cs' allocs] (if (seq req-list)
                                (cs/allocate-requests (:codespace st) req-list)
                                [(:codespace st) []])
                 alloc-map (into {} (for [a allocs] [(:key a) (:slot a)]))
                 out-schema-hash (schema/output-schema-hash
                                  (:version cs') (:capacity cs') (:slot-width cs'))
                 sib-exclusive (set (mapcat (fn [sd] (map first (:copied sd))) sib-data))
                 surv-exclusive? (fn [cid]
                                   (some #(contains? survset %) (get prov-cols cid #{})))
                 drop-cids (vec (for [cid (keys (:channels r))
                                      :when (and (contains? sib-exclusive cid)
                                                 (not (surv-exclusive? cid)))]
                                  cid))
                 old-slots-to-drop (select-keys (:channel-slots r) drop-cids)
                 st (assoc-in st [:regions rid]
                              (assoc r
                                     :members (ids/sorted-ids survivor)
                                     :channels (apply dissoc (:channels r) drop-cids)
                                     :channel-slots (apply dissoc (:channel-slots r) drop-cids)))
                 st (update st :columns
                            (fn [cols] (into cols (for [cid survivor]
                                                    [cid (assoc (get cols cid) :region-id rid)]))))
                 st (assoc st :codespace cs')
                 st (reduce
                     (fn [st [sid sd]]
                       (let [meta-slot (get alloc-map (cs/request-key :meta sid nil 0))
                             copied (into {}
                                          (for [[cid node] (:copied sd)]
                                            [cid node]))
                             fresh (into {}
                                         (for [cid (:fresh sd)
                                               :let [node (get-in r [:channels cid])
                                                     schema (or (:schema node)
                                                                (get (:channel-schemas st) cid))]]
                                           [cid (assoc (belief/make-channel-node schema)
                                                       :partial-channel-split true
                                                       :partial_channel_split true)]))
                             channels (merge copied fresh)
                             ch-slots (into {}
                                            (for [[cid node] channels
                                                  :let [blocks (cs/block-count (:K node))]]
                                              [cid (mapv #(get alloc-map
                                                               (cs/request-key :channel sid cid %))
                                                         (range blocks))]))
                             sr {:id sid :members (ids/sorted-ids (:comp sd))
                                 :birth-event t :inactivity-count 0 :last-active-event t
                                 :channels channels :channel-slots ch-slots
                                 :meta-slot meta-slot
                                 :decision-head (decision/make-head)
                                 :channel-provenance
                                 (into {} (for [[cid cols] prov-cols]
                                            [cid (into #{} (filter (:child-cols sd)) cols)]))
                                 :placement {:placement-valid? false :placement-raw-cell nil
                                             :placement-cell nil :placement-candidate-cell nil
                                             :placement-stable-counter 0 :placement-pending? true}
                                 :schema-hashes
                                 {:lattice (schema/lattice-schema-hash channels)
                                  :decision (schema/decision-schema-hash)}
                                 :archived? false :parent-region-id rid}]
                         (vswap! region-map-change (constantly true))
                         (vreset! output-change true)
                         (vswap! ledger conj {:kind :split
                                              :from {:region-id rid :slot (:meta-slot r)}
                                              :to {:region-id sid :slot meta-slot}
                                              :phase-rank 3
                                              :state-transfer {:mode :fresh
                                                               :summary {:component (:comp sd)}}})
                         (when meta-slot
                           (vswap! ledger conj {:kind :slot-alloc :from {}
                                                :to {:region-id sid :slot meta-slot :block-index 0}
                                                :phase-rank 3
                                                :state-transfer {:mode :fresh}}))
                         (doseq [cid (sort-keys (keys channels))
                                 :let [node (get channels cid)
                                       slots (get ch-slots cid)
                                       lattice-dig (schema/digest (:schema node))]]
                           (doseq [[b slot] (map-indexed vector slots)]
                             (vswap! ledger conj
                                     {:kind :slot-alloc :from {}
                                      :to {:region-id sid :channel-id cid
                                           :slot slot :block-index b}
                                      :schema-hashes
                                      {:lattice lattice-dig
                                       :decision (get-in sr [:schema-hashes :decision])
                                       :output out-schema-hash}
                                      :phase-rank 3
                                      :state-transfer
                                      {:mode (if (contains? copied cid) :copy :fresh)
                                       :summary {:partial-channel-split
                                                 (contains? fresh cid)}}})))
                         (-> st
                             (assoc-in [:regions sid] sr)
                             (update :columns
                                     (fn [cols]
                                       (into cols (for [cid (:comp sd)]
                                                    [cid (assoc (get cols cid)
                                                                :region-id sid)])))))))
                     st (map vector sib-ids sib-data))
                 [st drop-entries]
                 (reduce (fn [[st es] [cid slots]]
                           (reduce (fn [[st es] [b slot]]
                                     (let [from {:region-id rid :channel-id cid
                                                 :slot slot :block-index b}
                                           sh {:lattice (schema/digest
                                                         (:schema (get-in r [:channels cid])))
                                               :decision (get-in r [:schema-hashes :decision] "")
                                               :output out-schema-hash}
                                           st (update st :codespace cs/tombstone-slot slot
                                                      :kind :slot-retire
                                                      :from from :to {}
                                                      :schema-hashes sh)]
                                       [st (conj es {:kind :slot-retire
                                                     :from from
                                                     :to {} :schema-hashes sh
                                                     :phase-rank 3
                                                     :state-transfer {:mode :archive}})]))
                                   [st es] (map-indexed vector slots)))
                         [st []] old-slots-to-drop)
                 _ (when (seq drop-entries)
                     (vreset! output-change true)
                     (doseq [e drop-entries] (vswap! ledger conj e)))
                 st (-> st
                        (update :archived-snapshots conj
                                {:kind :split :region-id rid :epoch t :snapshot r})
                        (assoc-in [:regions rid :schema-hashes]
                                  {:lattice (schema/lattice-schema-hash
                                             (get-in st [:regions rid :channels]))
                                   :decision (schema/digest
                                              (:schema (get-in st [:regions rid :decision-head])))}))]
             (vswap! region-map-change (constantly true))
             st))
         st8c split-eligible)
        ;; reset split counters for split/merged modified regions
        split-counters-out (reduce (fn [m [rid _]]
                                     (dissoc m rid))
                                   split-counters-new split-eligible)
        st9 (assoc st9 :split-counters split-counters-out)
        split-happened? (not= (count (:regions st9)) (count (:regions st8c)))
        cache-final (if (or merge-happened? split-happened?) nil cache2)
        split-settled-final (when (empty? split-counters-new)
                              (split-settled-meta (:regions st9) t))]
    [st9 (assoc ctx
                :ledger @ledger
                :region-map-change? @region-map-change
                :output-change? @output-change
                :cache-final cache-final
                :structure-changed? (or (:structure-changed? ctx false) split-happened?)
                :region-deaths @region-deaths4
                :new-region-ids (into (:new-region-ids ctx #{}) @split-sib-ids)
                :split-settled split-settled-final)]))))

(defn- phase-placement-run
  [state ctx]
  (let [st9 state
        ledger (volatile! (:ledger ctx []))
        region-map-change (volatile! (:region-map-change? ctx false))
        output-change (volatile! (:output-change? ctx false))
        add-entry! (fn [e] (vswap! ledger conj e))
        geom-version (long (:geometry-version ctx 0))
        rids (keys (:regions st9))
        need-touched9? (boolean
                        (some (fn [[_ r]]
                                (let [c (::placement-cache (meta r))]
                                  (and c (:dispersed? c))))
                              (:regions st9)))
        touched-rids9
        (if need-touched9?
          (let [tp (get (meta (:affinity st9))
                        :holon.region.affinity/last-touched-pairs)
                cols9 (:columns st9)]
            (set (keep (fn [[a b]]
                         (let [ra (get-in cols9 [a :region-id])]
                           (when (and ra (= ra (get-in cols9 [b :region-id]))) ra)))
                       tp)))
          #{})
        edges9 (:edges (:affinity st9))
        aff-fn (fn [a b]
                 (let [p (aff/canonical-pair a b)]
                   (if-let [e (get edges9 p)]
                     (double (get e :a 0.0))
                     0.0)))
        [upd cache-updates]
        (reduce
         (fn [[upd updates] rid]
           (let [r (get-in st9 [:regions rid])
                 members (:members r)
                 cache (::placement-cache (meta r))
                 placement (:placement r)]
             (if (placement-cache-valid? cache members (:columns st9) rid
                                         touched-rids9 geom-version)
               (let [cand (:candidate cache)
                     already? (and (:placement-valid? placement false)
                                   (= cand (:placement-raw-cell placement))
                                   (nil? (:placement-candidate-cell placement))
                                   (zero? (long (:placement-stable-counter placement 0)))
                                   (false? (:placement-pending? placement)))
                     [p status] (if already?
                                  [placement :unchanged]
                                  (life/update-placement-state placement cand))]
                 [(conj upd {:rid rid :p p :status status
                             :raw (:placement-raw-cell p)
                             :changed? (not= p placement)})
                  updates])
               (let [info (if (seq members)
                            (life/placement-candidate-info members (:columns st9) aff-fn)
                            {:candidate 0 :dispersed? false})
                     cand (:candidate info)
                     r' (with-meta r (assoc (or (meta r) {})
                                            ::placement-cache
                                            (placement-cache-entry members (:columns st9)
                                                                   info geom-version)))
                     [p status] (life/update-placement-state (:placement r) cand)]
                 [(conj upd {:rid rid :p p :status status
                             :raw (:placement-raw-cell p)
                             :changed? (not= p placement)})
                  (conj updates [rid r'])]))))
         [[] []] rids)
        st9p (if (seq cache-updates)
               (reduce (fn [st [rid r]] (assoc-in st [:regions rid] r)) st9 cache-updates)
               st9)
        committers (vec (sort-by (comp pr-str :rid)
                                 (filter #(contains? #{:immediate :commit} (:status %)) upd)))
        p-changes (filter #(and (:changed? %) (not (contains? #{:immediate :commit} (:status %)))) upd)
        st10
        (if (empty? committers)
          (if (empty? p-changes)
            st9p
            (reduce (fn [st {:keys [rid p]}] (assoc-in st [:regions rid :placement] p))
                    st9p p-changes))
          (let [committer-set (set (map :rid committers))
                st (reduce (fn [st {:keys [rid p]}] (assoc-in st [:regions rid :placement] p))
                           st9p p-changes)
                occ0 (set (keep (fn [[rid r]]
                                  (when-not (contains? committer-set rid)
                                    (let [p (:placement r)]
                                      (when (:placement-valid? p) (:placement-cell p)))))
                                (:regions st)))
                [st _]
                (reduce (fn [[st occ] {:keys [rid raw status]}]
                          (let [raw (long raw)
                                assigned (if (contains? occ raw)
                                           (life/nearest-free-cell raw occ)
                                           raw)
                                displaced? (not= assigned raw)
                                p (life/apply-placement-address
                                   (get-in st [:regions rid :placement]) raw assigned displaced?)
                                _ (vswap! region-map-change (constantly true))
                                _ (add-entry! {:kind :placement
                                               :from {:region-id rid}
                                               :to {:region-id rid :cell assigned}
                                               :phase-rank 4
                                               :state-transfer {:mode :copy
                                                                :summary {:raw-cell raw
                                                                          :cell assigned
                                                                          :displaced displaced?}}})]
                            [(assoc-in st [:regions rid :placement] p)
                             (conj occ assigned)]))
                        [st occ0] committers)]
            st))
        dispersed? (boolean
                    (some (fn [[_ r]]
                            (:dispersed? (::placement-cache (meta r))))
                          (:regions st10)))
        settled (when (and (not dispersed?)
                           (empty? committers)
                           (empty? p-changes)
                           (every? #(= :unchanged (:status %)) upd))
                  {:geom geom-version :dispersed? false})]
    [st10 (assoc ctx
                 :ledger @ledger
                 :region-map-change? @region-map-change
                 :output-change? @output-change
                 :placement-settled settled)]))

(defn phase-placement
  "PHASE 5: placement candidate cache, patience, unique cell assignment."
  [state ctx]
  (let [geom-version (long (:geometry-version ctx 0))
        settled (:placement-settled ctx)]
    (if (and settled
             (not (:structure-changed? ctx false))
             (false? (:dispersed? settled))
             (= (long (:geom settled -1)) geom-version))
      [state ctx]
      (phase-placement-run state ctx))))

(defn- record-decision-evidence!
  [evidence rid z]
  (let [az (Math/abs (double (or z 0.0)))]
    (vswap! evidence update rid
             (fn [[s n]]
               (if n [(+ (double s) az) (inc (long n))]
                   [az 1])))))

(defn- record-scalar-decision-evidence!
  [evidence ctx rid z]
  (let [active (:active-region-ids ctx #{})]
    (when (or (empty? active) (contains? active rid))
      (record-decision-evidence! evidence rid z))))

(defn- phase-channels-slow
  "Channel-event lazy attach/update and scalar channel outcome updates.
  Accumulates per-region predictive residual evidence for decision heads."
  [state ctx]
  (let [t (:t ctx)
        ev (:ev ctx)
        st10 state
        forget (double (or (:belief-forget state) belief/default-forget))
        shock-discount (double (or (:belief-shock-discount state)
                                   belief/default-shock-discount))
        evidence (volatile! {})
        shock-rids (volatile! #{})
        ledger (volatile! (:ledger ctx []))
        region-map-change (volatile! (:region-map-change? ctx false))
        output-change (volatile! (:output-change? ctx false))
;; --- channel observations / lazy attach / decision updates ---------
        st11
        (reduce (fn [st ce]
                  (let [rid (:region-id ce) cid (:channel-id ce) outcome (:outcome ce)
                        r (get-in st [:regions rid])]
                    (if-not r
                      st
                      (let [[st' z]
                            (if (get-in st [:regions rid :channels cid])
                              (update-channel! st rid cid outcome)
                              (let [schema-map (or (:schema ce)
                                                   (get (:channel-schemas st) cid)
                                                   (get-in st [:regions rid :channels cid :schema]))]
                                (if-not schema-map
                                  (throw (ex-info "lazy channel attach missing schema"
                                                  {:error :missing-channel-schema :channel-id cid}))
                                  (let [schema-map (cond-> schema-map
                                                     (nil? (:channel-id schema-map))
                                                     (assoc :channel-id cid))
                                        node (belief/make-channel-node schema-map)
                                        blocks (cs/block-count (:K node))
                                        reqs (vec (for [b (range blocks)]
                                                    {:kind :channel :region-id rid
                                                     :channel-id cid :block-index b}))
                                        [cs' allocs] (cs/allocate-requests (:codespace st) reqs)
                                        allocs (vec (sort-by :block-index allocs))
                                        slots (mapv :slot allocs)
                                        st (-> st
                                               (assoc :codespace cs')
                                               (assoc-in [:regions rid :channels cid] node)
                                               (assoc-in [:regions rid :channel-slots cid] slots)
                                               (assoc-in [:channel-schemas cid] (:schema node))
                                               (assoc-in [:regions rid :schema-hashes :lattice]
                                                         (schema/lattice-schema-hash
                                                          (assoc (get-in st [:regions rid :channels]) cid node))))
                                        _ (vreset! output-change true)
                                        _ (vswap! region-map-change (constantly true))]
                                    (doseq [a allocs]
                                      (vswap! ledger conj
                                              {:kind :slot-alloc :from {}
                                               :to {:region-id rid :channel-id cid
                                                    :slot (:slot a)
                                                    :block-index (long (:block-index a))}
                                               :schema-hashes
                                               {:lattice (schema/lattice-schema-hash
                                                          (assoc (get-in st [:regions rid :channels]) cid node))
                                                :decision (schema/digest
                                                           (:schema (get-in st [:regions rid :decision-head])))
                                                :output (schema/output-schema-hash
                                                         (:version cs') (:capacity cs') (:slot-width cs'))}
                                               :state-transfer {:mode :fresh}}))
                                    (update-channel! st rid cid outcome)))))]
                        (when (= :shock (get-in st' [:channel-calibration [rid cid] :regime]))
                          (vswap! shock-rids conj rid))
                        (record-decision-evidence! evidence rid z)
                        st'))))
                st10 (:channel-events ev))
        ;; scalar channels map update existing region channels (batched)
        st12
        (if (empty? (:channels ev))
          st11
          (let [ev-channels (:channels ev)
                regions0 (:regions st11)
                ckals0 (:channel-calibration st11)
                [regs-out ckals-out]
                (reduce
                 (fn [[regs ckals] [rid r]]
                   (let [chans (:channels r)
                         [chans' ckals changed?]
                         (reduce
                          (fn [[cm cks changed?] [cid node]]
                            (if-let [ce (find ev-channels cid)]
                              (let [ck-key [rid cid]
                                    ckal (or (get ckals0 ck-key)
                                             (cal/make-benchmark-channel-cal))
                                    [node' ckal'] (calibrate-and-update-node
                                                   node ckal (val ce) forget shock-discount)]
                                (when (= :shock (:regime ckal'))
                                  (vswap! shock-rids conj rid))
                                (record-scalar-decision-evidence!
                                 evidence ctx rid (:last-z ckal'))
                                [(assoc cm cid node')
                                 (assoc cks ck-key ckal')
                                 true])
                              [cm cks changed?]))
                          [chans ckals false] chans)]
                     (if changed?
                       [(assoc regs rid (assoc r :channels chans')) ckals]
                       [regs ckals])))
                 [regions0 ckals0] regions0)]
            (if (identical? regs-out regions0)
              st11
              (assoc st11 :regions regs-out
                     :channel-calibration ckals-out))))]
    [st12 (cond-> (assoc ctx
                         :ledger @ledger
                         :region-map-change? @region-map-change
                         :output-change? @output-change
                         :decision-evidence @evidence)
            (seq @shock-rids) (assoc :action-model-shock-regions @shock-rids))]))

(defn phase-channels
  "Channel-event lazy attach/update and scalar channel outcome updates."
  [state ctx]
  (let [ev (:ev ctx)
        ev-channels (:channels ev)]
    (if (or (seq (:channel-events ev)) (empty? ev-channels))
      (if (and (empty? ev-channels) (empty? (:channel-events ev)))
        [state ctx]
        (phase-channels-slow state ctx))
      (let [regions0 (:regions state)
            ckals0 (:channel-calibration state)
            forget (double (or (:belief-forget state) belief/default-forget))
            shock-discount (double (or (:belief-shock-discount state)
                                       belief/default-shock-discount))
            active-regions (:active-region-ids ctx #{})
            active-empty? (empty? active-regions)
            evidence (volatile! {})
            shock-rids (volatile! #{})
            [regs-out ckals-out]
            (loop [rs (seq regions0) regs regions0 ckals ckals0]
              (if-let [[rid r] (first rs)]
                (let [chans (:channels r)
                      cal-keys (::cal-keys (meta r))]
                  (if (empty? chans)
                    (recur (rest rs) regs ckals)
                    (let [ev? (or active-empty? (contains? active-regions rid))
                          [cm cks changed? zsum zn]
                          (loop [es (seq chans)
                                 cm chans
                                 cks ckals
                                 changed? false
                                 zsum 0.0
                                 zn 0]
                            (if-let [[cid node] (first es)]
                              (if-let [ce (find ev-channels cid)]
                                (let [ck-key (or (get cal-keys cid) [rid cid])
                                      ckal (or (get ckals0 ck-key)
                                               (cal/make-benchmark-channel-cal))
                                      [node' ckal'] (calibrate-and-update-node
                                                     node ckal (val ce)
                                                     forget shock-discount)
                                      _ (when (= :shock (:regime ckal'))
                                          (vswap! shock-rids conj rid))
                                      zsum (if ev?
                                             (+ zsum (Math/abs (double (or (:last-z ckal') 0.0))))
                                             zsum)
                                      zn (if ev? (inc zn) zn)]
                                  (recur (rest es)
                                         (assoc cm cid node')
                                         (assoc cks ck-key ckal')
                                         true zsum zn))
                                (recur (rest es) cm cks changed? zsum zn))
                              [cm cks changed? zsum zn]))]
                      (when (pos? (long zn))
                        (vswap! evidence assoc rid [zsum zn]))
                      (recur (rest rs)
                             (if changed?
                               (assoc regs rid (assoc r :channels cm))
                               regs)
                             cks))))
                [regs ckals]))]
        (if (identical? regs-out regions0)
          [state ctx]
          [(assoc state :regions regs-out
                  :channel-calibration ckals-out)
           (cond-> (assoc ctx :decision-evidence @evidence)
             (seq @shock-rids) (assoc :action-model-shock-regions @shock-rids))])))))

(defn- action-decision-evidence [ctx state]
  (let [ev (:ev ctx)
        actions (:actions ev)
        outcome (:outcome ev)
        reward (cond
                 (number? (get actions :reward)) (get actions :reward)
                 (number? (get actions :outcome)) (get actions :outcome)
                 (number? outcome) outcome
                 :else nil)
        option (cond
                 (and (map? actions) (integer? (:option actions))) (long (:option actions))
                 (and (map? actions) (integer? (:action actions))) (long (:action actions))
                 :else nil)]
    (when (and (map? actions) reward option
               (== (double reward) (double reward))
               (< (Math/abs (double reward)) Double/POSITIVE_INFINITY))
      (let [rid (:region-id actions)
            active (:active-region-ids ctx #{})
            rids (cond
                   (and rid (contains? (:regions state) rid)) [rid]
                   (seq active) (vec (sort-by pr-str (filter #(contains? (:regions state) %)
                                                             active)))
                   :else (vec (sort-by pr-str (keys (:regions state)))))]
        {:option option :reward (double reward) :regions rids}))))

(defn phase-decisions
  "Per-region decision-head updates from region belief evidence and explicit
  action/outcome records, legacy candidate bookkeeping, and scheduled
  position updates."
  [state ctx]
  (let [t (:t ctx)
        st12 state
        cands' (reduce (fn [m [cid head]]
                         (assoc m cid (if (:archived? head)
                                        head
                                        (decision/inert-advance head t))))
                       {} (:candidates st12))
        st12 (assoc st12 :candidates cands')
        st12
        (let [evidence (:decision-evidence ctx)]
          (if (empty? evidence)
            st12
            (loop [es (seq evidence) st st12]
              (if es
                (let [[rid [sum n]] (first es)
                      r (get-in st [:regions rid])
                      head (when r (:decision-head r))]
                  (if (or (nil? head) (:archived? head))
                    (recur (next es) st)
                    (let [z-avg (/ (double sum) (double (max 1 (long n))))
                          expected (max 0.0 (min 1.0 (Math/exp (- z-avg))))
                          head' (decision/observe-channel-values head expected t)]
                      (recur (next es)
                             (assoc-in st [:regions rid :decision-head] head')))))
                st))))
        ev (:ev ctx)
        acts (:actions ev)
        action-ev-present? (or (number? (:outcome ev))
                               (and (map? acts)
                                    (or (number? (:reward acts))
                                        (number? (:outcome acts)))))
        st12
        (if-let [{:keys [option reward regions]}
                 (when action-ev-present?
                   (action-decision-evidence ctx st12))]
          (reduce (fn [st rid]
                    (if-let [r (get-in st [:regions rid])]
                      (let [head (:decision-head r)]
                        (if (or (nil? head) (:archived? head))
                          st
                          (let [head' (decision/observe-option-value head option reward t)]
                            (assoc-in st [:regions rid :decision-head] head'))))
                      st))
                  st12 regions)
          st12)
        s12b (if-let [am (:action-model st12)]
               (let [tr (:action-transition (:ev ctx))
                     valid-tr? (and (map? tr)
                                    (some? (or (:action tr) (:option tr)))
                                    (some? (:state tr)))
                     tr-row (when valid-tr?
                              {:action (long (or (:action tr) (:option tr)))
                               :state (long (:state tr))})
                     last-map (:region-last-transitions st12 {})
                     shock-regions (:action-model-shock-regions ctx #{})
                     shock-rows (vec (distinct
                                      (concat
                                       (for [rid shock-regions
                                             :let [row (get last-map rid)]
                                             :when row]
                                         row)
                                       (when (and (seq shock-regions)
                                                  (empty? (keep #(get last-map %) shock-regions))
                                                  tr-row)
                                         [tr-row]))))
                     factor (double (or (:belief-shock-discount st12)
                                        belief/default-shock-discount))
                     am (if (seq shock-rows)
                          (reduce (fn [m {:keys [action state]}]
                                    (belief/shock-discount-action-model-row
                                     m factor action state))
                                  am shock-rows)
                          am)
                     am (if (some? tr)
                          (let [_ (when-not (map? tr)
                                    (throw (ex-info ":action-transition must be a map"
                                                    {:error :invalid-input
                                                     :action-transition tr})))
                                a (or (:action tr) (:option tr))
                                s (:state tr)
                                sp (:next-state tr)
                                o (:outcome tr)]
                            (when (some nil? [a s sp o])
                              (throw (ex-info ":action-transition requires :action/:option, :state, :next-state and :outcome"
                                              {:error :invalid-input
                                               :action-transition tr})))
                            (belief/action-model-update am a s sp o))
                          am)
                     [am last-map']
                     (if (some? tr)
                       (let [rid (or (:region-id tr)
                                     (when (= 1 (count (:regions st12)))
                                       (ffirst (:regions st12)))
                                     ::default)
                             a (long (or (:action tr) (:option tr)))
                             s (long (:state tr))]
                         [am (assoc last-map rid {:action a :state s})])
                       [am last-map])]
                 (cond-> (assoc st12 :action-model am)
                   (seq last-map') (assoc :region-last-transitions last-map')))
               st12)
        st13 s12b]
    (if (empty? (:position-schedule st13))
      [st13 ctx]
      (let [updates (filter #(= t (long (:at % 0))) (:position-schedule st13))
            st14 (if (empty? updates)
                   st13
                   (reduce (fn [st up]
                             (reduce (fn [st [cid pos]]
                                       (if (contains? (:columns st) cid)
                                         (assoc-in st [:columns cid :position]
                                                   (life/normalize3 pos))
                                         st))
                                     st (:positions up)))
                           st13 updates))
            ctx' (if (empty? updates)
                   ctx
                   (assoc ctx :geometry-version
                          (inc (long (:geometry-version ctx 0)))))]
        [st14 ctx']))))

(defn phase-finalize
  "Emit epochs, ledger/remap entries, event counters and derived cache metadata."
  [state ctx]
  (let [st14 state
        t (:t ctx)
        ledger (:ledger ctx [])
        region-map-change (:region-map-change? ctx false)
        output-change (:output-change? ctx false)
        cache-final (if (contains? ctx :cache-final)
                      (:cache-final ctx)
                      (:cache1 ctx))
        active-cols (:active-cols ctx #{})
        new-cols (:new-cols ctx [])
        active-region-ids (:active-region-ids ctx #{})
        new-region-ids (:new-region-ids ctx #{})
        rm-inc (if region-map-change 1 0)
        out-inc (if output-change 1 0)
        new-rm (+ (long (:region-map-epoch st14)) rm-inc)
        new-out (+ (long (:output-epoch st14)) out-inc)
        raw-entries ledger
        entries (if (empty? raw-entries)
                  []
                  (let [es (vec (sort-by ledger-key raw-entries))]
                    (mapv (fn [e]
                            (merge {:ledger-version 1
                                    :tx-id t
                                    :region-map-epoch new-rm
                                    :output-epoch new-out
                                    :kind (:kind e)
                                    :from (:from e)
                                    :to (:to e)
                                    :schema-hashes (or (:schema-hashes e) {})
                                    :state-transfer (or (:state-transfer e) {:mode :keep :summary {}})
                                    :code-space-version (:version (:codespace st14))}
                                   (dissoc e :phase-rank)))
                          es)))
        entries? (seq entries)
        st15 (if entries?
               (let [ledger' (into (:ledger st14) entries)
                     remap' (into (:remap-ledger st14) entries)]
                 (assoc st14
                        :observation-epoch (inc (long (:observation-epoch st14 0)))
                        :stream-event-index (inc (long (:stream-event-index st14 0)))
                        :region-map-epoch new-rm :output-epoch new-out
                        :ledger ledger' :remap-ledger remap'
                        :last-event-index t
                        :last-merged-ledger-count (count entries)))
               (assoc st14
                      :observation-epoch (inc (long (:observation-epoch st14 0)))
                      :stream-event-index (inc (long (:stream-event-index st14 0)))
                      :region-map-epoch new-rm :output-epoch new-out
                      :last-event-index t
                      :last-merged-ledger-count 0))
        prev-cols-next (if (empty? new-cols)
                         active-cols
                         (into active-cols new-cols))
        prev-regs-next (if (and (empty? new-region-ids)
                                (every? #(contains? (:regions st15) %)
                                        active-region-ids))
                         active-region-ids
                         (loop [xs (seq (concat active-region-ids new-region-ids))
                                out (transient #{})]
                           (if-let [rid (first xs)]
                             (recur (rest xs)
                                    (if (contains? (:regions st15) rid)
                                      (conj! out rid)
                                      out))
                             (persistent! out))))
        inh1 {:col-deaths (:col-deaths ctx {})
              :region-deaths (:region-deaths ctx {})
              :prev-active-cols prev-cols-next
              :prev-active-regions prev-regs-next}]
    (with-meta st15 (assoc (or (meta st15) {})
                           ::structure-cache cache-final
                           ::inactivity inh1
                           ::placement-settled (:placement-settled ctx)
                           ::geometry-version (:geometry-version ctx 0)
                           ::split-settled (if (contains? ctx :split-settled)
                                             (:split-settled ctx)
                                             (::split-settled (meta st14)))))))

(defn commit
  "Commit one event batch atomically. Returns new state; throws deterministic
  errors leaving the input state unchanged. Phases are pure [state ctx]
  functions threaded in frozen precedence order."
  [state event]
  (let [[state ctx] (phase-prepare state event)
        [state ctx] (phase-death state ctx)
        [state ctx] (phase-birth state ctx)
        [state ctx] (phase-merge state ctx)
        [state ctx] (phase-split state ctx)
        [state ctx] (phase-placement state ctx)
        [state ctx] (phase-channels state ctx)
        [state ctx] (phase-decisions state ctx)]
    (phase-finalize state ctx)))

(defn expand-codespace
  "Explicit versioned code-space expansion amendment on a state. Tombstones old
  slots, allocates requested new-version slots, records code-space-expand remap
  entries, and bumps the output epoch. Request opts same as
  holon.region.codespace/expand-codespace."
  ([state opts] (expand-codespace state opts (:tx-id opts 0)))
  ([state opts tx-id]
   (let [cs0 (:codespace state)
         old-version (long (:version cs0))
         [cs' allocs] (cs/expand-codespace cs0 opts)
         new-version (long (:version cs'))
         out-epoch (inc (long (:output-epoch state 0)))
         entry {:ledger-version 1
                :tx-id (long tx-id)
                :region-map-epoch (long (:region-map-epoch state 0))
                :output-epoch out-epoch
                :kind :code-space-expand
                :from {:code-space-version old-version}
                :to {:code-space-version new-version}
                :schema-hashes {:output (schema/output-schema-hash
                                         (:version cs') (:capacity cs') (:slot-width cs'))}
                :state-transfer {:mode :copy :summary {:expanded true}}
                :code-space-version new-version}
         slot-entries (vec (for [a allocs]
                             {:ledger-version 1
                              :tx-id (long tx-id)
                              :region-map-epoch (long (:region-map-epoch state 0))
                              :output-epoch out-epoch
                              :kind :slot-alloc
                              :from {}
                              :to {:region-id (:region-id a)
                                   :channel-id (:channel-id a)
                                   :slot (:slot a)
                                   :block-index (:block-index a)}
                              :schema-hashes {}
                              :state-transfer {:mode :fresh}
                              :code-space-version new-version}))
         entries (vec (concat [entry] slot-entries))
         ;; Expansion tombstones every old-version active slot. Rebuild region
         ;; slot pointers strictly from the new allocs so no region references
         ;; a tombstoned slot; unrequested pointers are cleared (nil/absent).
         meta-allocs (into {}
                           (for [a allocs :when (= :meta (:kind a))]
                             [(:region-id a) (:slot a)]))
         chan-allocs (reduce (fn [m a]
                               (if (= :channel (:kind a))
                                 (assoc-in m [(:region-id a) (:channel-id a)
                                              (long (:block-index a))]
                                           (:slot a))
                                 m))
                             {} allocs)
         live-new? (fn [slot]
                     (when (some? slot)
                       (let [rec (get-in cs' [:slots (long slot)])]
                         (and rec (not (:tombstoned? rec))))))
         regions'
         (into {}
               (for [[rid r] (:regions state)]
                 (let [old-meta (:meta-slot r)
                       new-meta (get meta-allocs rid)
                       meta-slot (if (some? new-meta)
                                   (long new-meta)
                                   (when (live-new? old-meta) (long old-meta)))
                       c-allocs (get chan-allocs rid {})
                       ch-slots
                       (into {}
                             (for [[cid node] (:channels r)
                                   :let [blocks (cs/block-count (:K node))
                                         slots (mapv #(get-in c-allocs [cid %]) (range blocks))]
                                   :when (and (seq slots) (every? some? slots))]
                               [cid slots]))
                       lattice-hash (schema/lattice-schema-hash (:channels r))
                       decision-hash (schema/digest (:schema (:decision-head r)))]
                   [rid (assoc r
                               :meta-slot meta-slot
                               :channel-slots ch-slots
                               :schema-hashes (assoc (:schema-hashes r)
                                                     :lattice lattice-hash
                                                     :decision decision-hash))])))]
     (-> state
         (assoc :codespace cs' :output-epoch out-epoch :regions regions')
         (update :ledger into entries)
         (update :remap-ledger into entries)))))

(defn step [state event] (commit state event))
