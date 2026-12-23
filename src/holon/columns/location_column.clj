(ns holon.columns.location-column
  "Features and locations in one reference frame, each predicting the other.

  A direct port of PIUNCorticalColumn from htmresearch
  (htmresearch/frameworks/location/path_integration_union_narrowing.py,
  Numenta, AGPL-3.0). A feature layer and a set of grid cell modules are
  connected both ways. A sensed feature activates every location it was
  learned at. A move shifts all those locations, and each shifted location
  predicts its feature, so the next sensation keeps only the locations that
  predicted it. After a few moves one is left, which tells what is being
  sensed and where on it.

  A location is specific to its thing: each starts at a random position in
  every module, so the same spot in two frames has different cells.

  Limit: a feature found at too many places activates most cells of every
  module, and then nothing can be told apart. With 100 cells per module that
  starts at around 20 places per feature; larger modules raise it.

  Learning changes connection arrays in place: use the returned column."
  (:require [holon.columns.location-module :as lm]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(defn module-params-from-cell-count
  "computeRatModuleParametersFromCellCount: the bump keeps its size in cells,
  so a module with more cells covers its scale more precisely."
  ([cells-per-axis] (module-params-from-cell-count cells-per-axis 6))
  ([cells-per-axis baseline-cells-per-axis]
   (let [sigma (* lm/rat-bump-sigma (/ (double baseline-cells-per-axis)
                                       (double cells-per-axis)))]
     {:cells-per-axis cells-per-axis :bump-sigma sigma
      :active-firing-rate (lm/reliable-active-firing-rate cells-per-axis sigma)})))

(defn grid-configs
  "Modules of one scale with evenly spread orientations. A hexagonal pattern
  repeats every 60 degrees, so they share that range."
  [{:keys [modules cells-per-axis scale]}]
  (let [step (/ 60.0 (double modules))]
    (mapv #(merge (module-params-from-cell-count cells-per-axis)
                  {:scale scale
                   :orientation (Math/toRadians (+ (* step (double %)) (/ step 2.0)))})
          (range modules))))

(def module-defaults
  {:activation-threshold 8 :learning-threshold 8 :sample-size 10
   :initial-permanence 1.0 :connected-permanence 0.5
   :permanence-increment 0.1 :permanence-decrement 0.0})

(defn recalled-by
  "Module settings for sensations of `size` active minicolumns, so that a small
  one can be recalled too."
  [^long size]
  (let [threshold (max 1 (min (long (:activation-threshold module-defaults)) (long (Math/ceil (* 0.8 size)))))]
    {:activation-threshold threshold :learning-threshold threshold}))

(defn make-column
  "`:modules` holds a config per grid module (see `grid-configs`).
  `:feature-params` overrides the feature layer, a pair memory whose basal
  input is the location. `:location-share` is the share of modules that must
  agree on a location before it predicts a feature. `:thing-cells` is the size
  of the layer that names things, if places are to be learned per thing."
  [{:keys [modules feature-params location-share thing-cells seed]
    :or {location-share 0.8 thing-cells 0 seed 42}}]
  (when (empty? modules)
    (throw (ex-info "a location column needs grid modules" {})))
  (let [n (count modules)
        threshold (long (Math/ceil (* (double location-share) n)))
        params (merge {:column-count 150 :cells-per-column 16
                       :initial-permanence 1.0
                       :activation-threshold threshold
                       :reduced-basal-threshold threshold
                       :min-threshold n :sample-size n
                       :seed seed}
                      feature-params)
        r (rng/make-rng seed)
        modules (mapv #(lm/make-module
                        (merge module-defaults
                               {:anchor-input-size (* (long (:column-count params))
                                                      (long (:cells-per-column params)))
                                :context-input-size thing-cells
                                :seed (bit-and (rng/next-long! r) 0x7fffffff)}
                               %))
                      modules)]
    {:modules modules
     :quorum threshold
     :features (tm/pair-memory
                (assoc params :basal-input-size
                       (reduce + (map lm/number-of-cells modules))))}))

(defn reset
  "Forget what is sensed and where; what was learned stays."
  [column]
  (-> column (update :features tm/reset) (update :modules #(mapv lm/reset %))))

(defn start-frame
  "Pick a random location, as the first position in a new frame."
  [column]
  (update (reset column) :modules #(mapv lm/activate-random-location %)))

(defn- plane
  "The plane in which module `i` sees a frame of `k` dimensions, as two
  directions at right angles. Each module gets its own, so together they tell
  places apart that one of them confuses."
  [i k]
  (let [r (rng/make-rng (+ 7919 (* 104729 (long i)) (long k)))
        direction (fn [] (vec (repeatedly k #(- (rng/next-double! r) 0.5))))
        dot (fn [a b] (reduce + 0.0 (map * a b)))
        scaled (fn [v f] (mapv #(* (double f) (double %)) v))
        a (direction) a (scaled a (/ 1.0 (Math/sqrt (dot a a))))
        b (direction) b (mapv - b (scaled a (dot a b)))
        b (scaled b (/ 1.0 (Math/sqrt (dot b b))))
        ;; keeps the average length of a move
        size (Math/sqrt (/ (double k) 2.0))]
    [(scaled a size) (scaled b size)]))

(defn- in-module [displacement i]
  (case (count displacement)
    2 displacement
    1 [(first displacement) 0.0]
    (mapv (fn [axis] (reduce + 0.0 (map * axis displacement)))
          (plane i (count displacement)))))

(defn move
  "Shift every possible location by a displacement, in a frame of any number
  of dimensions."
  [column displacement]
  (update column :modules
          (fn [ms] (into [] (map-indexed (fn [i m] (lm/movement-compute m (in-module displacement i))))
                         ms))))

(defn phases
  "The exact position in every module, to come back to with `at-phases`."
  [column] (mapv :bump-phases (:modules column)))

(defn at-phases
  "Be at `displacement` from where the column had these `phases`. Sensing
  rounds a position to whole cells, so a position that is only ever moved and
  sensed drifts. This one does not."
  [column phases displacement]
  (move (update column :modules #(mapv (fn [m p] (assoc m :bump-phases p)) % phases))
        displacement))

(defn- all-cells
  "Cells of all modules in one numbering."
  ^longs [column k]
  (loop [ms (seq (:modules column)) offset 0 out []]
    (if ms
      (let [m (first ms)]
        (recur (next ms) (+ offset (lm/number-of-cells m))
               (into out (map #(+ offset (long %))) (get m k))))
      (long-array out))))

(defn location-cells
  "Active cells of all the locations that are still possible."
  ^longs [column] (all-cells column :active-cells))

(defn learning-location-cells
  "The cells that stand for the current location in what is learned about it."
  ^longs [column] (all-cells column :learning-cells))

(defn sensed-location-cells
  "Location cells that the last sensation itself points to."
  ^longs [column] (all-cells column :sensory-associated-cells))

(defn feature-cells
  "Active cells of the feature layer: the feature at the possible locations."
  ^longs [column] (:active-cells (:features column)))

(defn predicted?
  "Whether a possible location predicted the last sensation. A column that
  has no location yet, or was wrong about it, bursts instead."
  [column]
  (pos? (count (:predicted-active-cells (:features column)))))

(defn- anchor [column learn? things]
  (let [{:keys [active-cells winner-cells]} (:features column)]
    (update column :modules
            (fn [ms] (mapv #(lm/sensory-compute % active-cells winner-cells learn? things)
                           ms)))))

(defn- located?
  "Whether enough modules agree that the sensed feature has a known place."
  [column]
  (<= (long (:quorum column))
      (count (filter #(pos? (count (:sensory-associated-cells %))) (:modules column)))))

(defn sense
  "Sense a feature, given as active minicolumns, at the current location.
  `things` are the cells of what this may be. When learning, the place is
  stored as part of it. Otherwise only its places are considered, unless that
  does not fit what is sensed: then any known place will do, and :misfit? is
  set."
  ([column minicolumns learn?] (sense column minicolumns learn? nil))
  ([column minicolumns learn? things]
   (let [lost? (zero? (alength (location-cells column)))
         column (assoc column :features
                       (tm/compute-pair (:features column) (long-array minicolumns)
                                        (location-cells column) (long-array 0)
                                        (all-cells column :learning-cells) nil learn?))
         expected? (or lost? (predicted? column))
         narrowed (when (or learn? (and (seq things) expected?))
                    (anchor column learn? things))]
     (if (and narrowed (or learn? (located? narrowed)))
       (assoc narrowed :misfit? false)
       (assoc (anchor column learn? nil) :misfit? (boolean (seq things)))))))

(defn expected-features
  "Minicolumns of the features known at the possible locations. Empty where
  nothing has been learned."
  [column]
  (let [features (:features column)
        per-column (long (get-in features [:params :cells-per-column]))
        predicted (:predicted-cells
                   (tm/compute-pair features (long-array 0) (location-cells column)
                                    (long-array 0) false))]
    (vec (distinct (map #(quot (long %) per-column) predicted)))))

(defn one-place?
  "Whether the last sensation left a single place, in enough modules."
  [column]
  (<= (long (:quorum column))
      (count (filter #(= 1 (count (:sensory-associated-cells %))) (:modules column)))))
