(ns holon.columns.checkpoint
  "Saving and restoring a temporal memory through a ModelStore row.

  A TM value is mostly primitive arrays (segments, synapses, activity) plus
  small EDN scalars. This namespace packs long arrays as doubles (cell/segment
  ids are well below 2^53), keeps double arrays as doubles, and stores the
  whole thing as one row: :links carries the EDN metadata, :data the packed
  arrays from holon.store/encode-arrays-mixed. Restoring produces fresh arrays, bit
  for bit, so a restored model continues exactly where the saved one stopped."
  (:require [holon.columns.connections :as conn]
            [holon.columns.temporal-memory :as tm]
            [holon.store :as store]))

(set! *unchecked-math* true)

(def tm-long-keys
  [:active-cells :winner-cells :predicted-cells :predicted-active-cells
   :active-basal-segments :active-apical-segments
   :matching-basal-segments :matching-apical-segments
   :basal-potential-overlaps :basal-action-overlaps :apical-potential-overlaps
   :prev-predicted-cells :prev-action-input :prev-apical-input
   :prev-apical-growth-candidates :zombie-permutation])

(def checkpoint-version 1)

(def conn-long-keys
  [:seg-cell :seg-head :seg-syn-count :seg-last-used
   :seg-free-head :cell-seg-head :seg-cell-prev :seg-cell-next
   :syn-pre :syn-next :syn-seg :syn-pre-next :pre-head :cell-seg-count
   :mask :stamp :syn-free-head])

(def conn-double-keys [:syn-perm])

(def conn-scalar-keys
  [:num-cells :input-size :seg-cap :seg-count :syn-cap :syn-count])

(defn- conn-array-key [side k] (keyword (str (name side) "-" (name k))))

(def ^:private long-array-class (Class/forName "[J"))
(def ^:private double-array-class (Class/forName "[D"))

(def ^:private decode-long-keys
  (into (set (map #(keyword (str "tm-" (name %))) tm-long-keys))
        (for [side [:basal :apical] k conn-long-keys]
          (conn-array-key side k))))

(defn encode-tm
  "A TM as {:meta <EDN map> :data <bytes>}. One that was learned on since is
  refused: its arrays are what came of it."
  [tm]
  (tm/check-gen! tm)
  (let [tm-arrays (into {}
                        (keep (fn [k]
                                (when-let [a (get tm k)]
                                  [(keyword (str "tm-" (name k))) a]))
                              tm-long-keys))
        conn-arrays (into {}
                          (for [side [:basal :apical]
                                k (concat conn-long-keys conn-double-keys)
                                :let [conn (get tm side)
                                      a (get conn k)]
                                :when a]
                            [(conn-array-key side k) a]))
        arrays (merge tm-arrays conn-arrays)
        meta {:params (:params tm)
              :lru-step (long (:lru-step tm 0))
              :dead (vec (:dead tm))
              :version checkpoint-version
              :rng (vec (:rng tm))
              :conn-meta (into {}
                               (for [side [:basal :apical]]
                                 [side (select-keys (get tm side) conn-scalar-keys)]))}]
    {:meta meta :data (store/encode-arrays-mixed arrays)}))

(defn- bad! [msg data]
  (throw (ex-info msg data)))

(defn- integral? [x]
  (and (number? x) (== (double x) (Math/floor (double x)))))

(defn- validate-meta
  "Validate the checkpoint meta map and return normalized connection scalars
  per side. Throws on missing or inconsistent fields instead of inventing
  zero capacities (which used to make capacity growth loop forever)."
  [meta]
  (when-not (map? meta)
    (bad! "checkpoint meta must be a map" {:type (some-> meta type)}))
  (when-not (= checkpoint-version (:version meta))
    (bad! "unsupported or missing holon TM checkpoint version"
          {:version (:version meta) :supported checkpoint-version}))
  (let [params (:params meta)]
    (when-not (map? params)
      (bad! "checkpoint meta missing :params" {}))
    (when (and (some? (:lru-step meta)) (not (integral? (:lru-step meta))))
      (bad! "checkpoint :lru-step must be an integer" {:lru-step (:lru-step meta)}))
    (doseq [k [:column-count :cells-per-column :basal-input-size :apical-input-size]]
      (let [v (get params k)]
        (when-not (integral? v)
          (bad! "checkpoint param must be an integer" {:key k :value v}))))
    (doseq [k [:action-input-size :sensory-basal-input-size :lru-step
               :action-min-threshold :apical-activation-threshold
               :apical-min-threshold]]
      (let [v (or (get params k) (get meta k))]
        (when (and (some? v) (not (integral? v)))
          (bad! "checkpoint param must be an integer" {:key k :value v})))
      (when (neg? (long (or (get params k) (get meta k) 0)))
        (bad! "checkpoint param must be non-negative" {:key k})))
    (let [cc (long (:column-count params))
          cpc (long (:cells-per-column params))
          mode (:mode params)]
      (when-not (and (pos? cc) (pos? cpc))
        (bad! "checkpoint column/cell counts must be positive" {:column-count cc :cells-per-column cpc}))
      (when-not (contains? #{:pair :sequence} mode)
        (bad! "checkpoint :mode must be :pair or :sequence" {:mode mode}))
      (when-not (map? (:conn-meta meta))
        (bad! "checkpoint meta missing :conn-meta" {}))
      (let [num-cells (* cc cpc)
            rng (:rng meta)]
        (when-not (and (sequential? rng) (= 1 (count rng)) (number? (first rng)))
          (bad! "checkpoint :rng must be a one-element state vector" {:rng rng}))
        (when-not (sequential? (:dead meta))
          (bad! "checkpoint :dead must be a sequence" {:dead (:dead meta)}))
        (let [dead (mapv long (:dead meta))]
          (when (or (some neg? dead) (some #(>= % num-cells) dead))
            (bad! "checkpoint :dead contains invalid cell ids" {:dead dead :num-cells num-cells})))
        (into {}
              (for [side [:basal :apical]]
                (let [cm (get-in meta [:conn-meta side])]
                  (when-not (map? cm)
                    (bad! "checkpoint :conn-meta missing side" {:side side :conn-meta cm}))
                  (doseq [k conn-scalar-keys]
                    (when-not (integral? (get cm k))
                      (bad! "checkpoint connection scalar missing or non-integer"
                            {:side side :key k :value (get cm k)})))
                  (let [ncell (long (:num-cells cm))
                        inp (long (:input-size cm))
                        seg-cap (long (:seg-cap cm))
                        seg-count (long (:seg-count cm))
                        syn-cap (long (:syn-cap cm))
                        syn-count (long (:syn-count cm))
                        expected-input (long (if (= side :basal)
                                               (:basal-input-size params)
                                               (:apical-input-size params)))]
                    (when (or (neg? ncell) (neg? inp) (neg? seg-count) (neg? syn-count))
                      (bad! "checkpoint connection scalar is negative" {:side side :conn-meta cm}))
                    (when-not (and (pos? seg-cap) (pos? syn-cap))
                      (bad! "checkpoint capacities must be positive" {:side side :seg-cap seg-cap :syn-cap syn-cap}))
                    (when (or (> seg-count seg-cap) (> syn-count syn-cap))
                      (bad! "checkpoint counts exceed capacities"
                            {:side side :seg-count seg-count :seg-cap seg-cap
                             :syn-count syn-count :syn-cap syn-cap}))
                    (when-not (= ncell num-cells)
                      (bad! "checkpoint cell count disagrees with params"
                            {:side side :num-cells ncell :expected num-cells}))
                    (when-not (= inp expected-input)
                      (bad! "checkpoint input size disagrees with params"
                            {:side side :input-size inp :expected expected-input}))
                    [side {:num-cells ncell :input-size inp :seg-cap seg-cap
                           :seg-count seg-count :syn-cap syn-cap :syn-count syn-count}]))))))))

(defn- expected-conn-length ^long [k scalar]
  (case k
    (:seg-cell :seg-head :seg-syn-count :seg-last-used
     :seg-cell-prev :seg-cell-next) (long (:seg-cap scalar))
    (:syn-pre :syn-next :syn-seg :syn-pre-next :syn-perm) (long (:syn-cap scalar))
    (:pre-head :mask) (max 1 (long (:input-size scalar)))
    (:cell-seg-count :cell-seg-head) (long (:num-cells scalar))
    (:stamp :syn-free-head :seg-free-head) 1
    (bad! "unknown connection array key" {:key k})))

(def ^:private legacy-optional-conn-keys
  #{:seg-last-used :seg-free-head :cell-seg-head :seg-cell-prev :seg-cell-next})

(defn- validate-arrays!
  "Check every packed array exists and has the exact length its scalar
  metadata implies, before building mutable connections. Legacy optional
  arrays may be absent and are rebuilt/defaulted on decode."
  [arrays params scalars]
  (doseq [side [:basal :apical]
          k (concat conn-long-keys conn-double-keys)]
    (let [ak (conn-array-key side k)
          d (get arrays ak)
          expect (expected-conn-length k (get scalars side))]
      (when-not (and (nil? d) (contains? legacy-optional-conn-keys k))
        (let [want-double? (contains? (set conn-double-keys) k)
              ok? (if want-double?
                    (instance? double-array-class d)
                    (instance? long-array-class d))]
          (when-not ok?
            (bad! "checkpoint missing connection array" {:key ak}))
          (when-not (= (alength d) expect)
            (bad! "checkpoint connection array has wrong length"
                  {:key ak :length (alength d) :expected expect}))))))
  (let [cc (long (:column-count params))
        cpc (long (:cells-per-column params))
        num-cells (* cc cpc)
        basal-segs (long (get-in scalars [:basal :seg-count]))
        apical-segs (long (get-in scalars [:apical :seg-count]))
        apical-in (long (:apical-input-size params))
        required [:active-cells :winner-cells :predicted-cells :predicted-active-cells
                  :active-basal-segments :active-apical-segments
                  :matching-basal-segments :matching-apical-segments
                  :basal-potential-overlaps :apical-potential-overlaps]]
    (doseq [k required]
      (let [d (get arrays (keyword (str "tm-" (name k))))]
        (when-not (instance? long-array-class d)
          (bad! "checkpoint missing TM array" {:key k}))))
    (doseq [k [:active-cells :winner-cells :predicted-cells :predicted-active-cells
               :prev-predicted-cells]
            :let [d (get arrays (keyword (str "tm-" (name k))))]
            :when d]
      (when (> (alength d) num-cells)
        (bad! "checkpoint cell array too long"
              {:key k :length (alength d) :max num-cells})))
    (doseq [k [:active-basal-segments :matching-basal-segments]
            :let [d (get arrays (keyword (str "tm-" (name k))))]
            :when d]
      (when (> (alength d) basal-segs)
        (bad! "checkpoint basal segment array too long"
              {:key k :length (alength d) :max basal-segs})))
    (doseq [k [:active-apical-segments :matching-apical-segments]
            :let [d (get arrays (keyword (str "tm-" (name k))))]
            :when d]
      (when (> (alength d) apical-segs)
        (bad! "checkpoint apical segment array too long"
              {:key k :length (alength d) :max apical-segs})))
    (when-let [d (get arrays :tm-basal-potential-overlaps)]
      (when (> (alength d) basal-segs)
        (bad! "checkpoint basal overlap array too long"
              {:length (alength d) :max basal-segs})))
    (when-let [d (get arrays :tm-basal-action-overlaps)]
      (when (> (alength d) basal-segs)
        (bad! "checkpoint basal action overlap array too long"
              {:length (alength d) :max basal-segs})))
    (when-let [d (get arrays :tm-apical-potential-overlaps)]
      (when (> (alength d) apical-segs)
        (bad! "checkpoint apical overlap array too long"
              {:length (alength d) :max apical-segs})))
    (doseq [k [:prev-apical-input :prev-apical-growth-candidates]
            :let [d (get arrays (keyword (str "tm-" (name k))))]
            :when d]
      (when (> (alength d) apical-in)
        (bad! "checkpoint apical input/growth array too long"
              {:key k :length (alength d) :max apical-in})))
    (when-let [d (get arrays :tm-zombie-permutation)]
      (when-not (= (alength d) num-cells)
        (bad! "checkpoint zombie permutation length mismatch"
              {:length (alength d) :expected num-cells})))
    (when-let [d (get arrays :tm-prev-action-input)]
      (let [action-in (long (or (:action-input-size params) 0))]
        (when (> (alength d) action-in)
          (bad! "checkpoint prev-action-input too long"
                {:length (alength d) :max action-in})))))
  arrays)

(defn- ensure-decoded-links [conn]
  (if (some #(nil? (get conn %))
            [:seg-free-head :cell-seg-head :seg-cell-prev :seg-cell-next])
    (conn/rebuild-segment-links conn)
    conn))

(defn- decode-side-conn [side scalars arrays]
  (let [base (get scalars side)
        with-longs (into base
                         (keep (fn [k]
                                 (when-let [d (get arrays (conn-array-key side k))]
                                   [k d]))
                               conn-long-keys))
        with-longs (if (contains? with-longs :seg-last-used)
                     with-longs
                     (assoc with-longs :seg-last-used
                            (long-array (long (:seg-cap with-longs)))))
        with-doubles (into with-longs
                           (keep (fn [k]
                                   (when-let [d (get arrays (conn-array-key side k))]
                                     [k d]))
                                 conn-double-keys))
        conn (assoc with-doubles :gen-cell (long-array [1]))]
    (ensure-decoded-links conn)))

(defn decode-tm
  "Rebuild a TM from `meta` and packed `data` produced by `encode-tm`.
  Validates the checkpoint version, connection metadata and array lengths."
  [meta ^bytes data]
  (let [scalars (validate-meta meta)
        arrays (store/decode-arrays-typed data decode-long-keys)
        params (:params meta)
        _ (validate-arrays! arrays params scalars)
        tm (into {}
                 (keep (fn [k]
                         (when-let [d (get arrays (keyword (str "tm-" (name k))))]
                           [k d]))
                       tm-long-keys))
        conns (into {}
                    (for [side [:basal :apical]]
                      [side (decode-side-conn side scalars arrays)]))
        rng (let [st (long-array (count (:rng meta)))]
              (dotimes [i (count (:rng meta))] (aset st i (long (nth (:rng meta) i))))
              st)
        dead (set (:dead meta))
        dead-sorted (let [a (long-array (count dead))]
                      (loop [xs (sort dead) i 0]
                        (when (seq xs)
                          (aset a i (long (first xs)))
                          (recur (next xs) (inc i))))
                      (java.util.Arrays/sort a)
                      a)]
    (assoc tm
           :params params
           :rng rng
           :basal (:basal conns)
           :apical (:apical conns)
           :dead dead
           :dead-sorted dead-sorted
           :lru-step (long (:lru-step meta 0))
           :prev-action-input (or (get arrays :tm-prev-action-input) (long-array 0))
           :zombie-permutation (get arrays :tm-zombie-permutation)
           :gen-cell (long-array [1]))))

(defn save-tm!
  "Save `tm` as row `id` in `store` (a holon.store/ModelStore)."
  [store id tm]
  (let [{:keys [meta data]} (encode-tm tm)]
    (store/write! store {} [{:id id :level 0 :links (pr-str {:holon/tm meta}) :data data}] [])
    tm))

(defn load-tm
  "The TM saved under `id`, or nil."
  [store id]
  (when-let [row (first (store/read-nodes store [id]))]
    (let [links (store/<-text (:links row))]
      (when-let [meta (:holon/tm links)]
        (decode-tm meta (:data row))))))
