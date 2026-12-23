(ns holon.sensory.visual
  "Deterministic tiled visual/grid/frame encoder adapter.

  Frames are row-major height x width x channels finite numbers normalized
  from :value-range (default [0 1]). Tiles pool local mean and contrast and a
  per-tile delta/change versus the previous frame (motion-like change
  signal). Arbitrary input channel planes are encoded as separate generic
  feature blocks (`channel-<c>-mean/contrast/change`) plus an optional
  luminance block (`:tile-mean/:tile-contrast/:tile-change`, configurable via
  :luminance? and :luminance-channels); no semantic color transforms are
  assumed. Tile scalars use overlapping sliding-window multi-bit codes of
  :active-bits bits across :buckets positions so nearby values share bits and
  decode returns an approximate scalar.

  Mean and contrast tell nothing about what is inside a tile. :features adds
  blocks that do, see `holon.sensory.image`. They emit bits only where there is
  something, and measure it against the contrast of the whole frame, so that
  they change little with the light:
  - :wavelet  the strongest bright and dark detail per tile and scale
  - :edges    the strongest edge per tile and direction
  - :salient  where the points that stand out most are, on a grid twice as
              fine, by scale and whether bright or dark. The points themselves,
              strongest first, are in the metadata."
  (:require [holon.sdr :as sdr]
            [holon.sensory :as sensory]
            [holon.sensory.image :as image]))

(set! *unchecked-math* true)

(defn- check-frame-dims [{:keys [width height channels]}]
  (when-not (and (sensory/positive-int? width) (sensory/positive-int? height)
                 (sensory/positive-int? channels))
    (sensory/fail! "visual width/height/channels must be positive integers"
                   {:width width :height height :channels channels})))

(defn- check-grid [grid width height]
  (let [[cols rows] grid]
    (when-not (and (sequential? grid) (= 2 (count grid))
                   (sensory/positive-int? cols) (sensory/positive-int? rows)
                   (<= (long cols) (long width)) (<= (long rows) (long height)))
      (sensory/fail! "visual :grid [cols rows] must fit frame"
                     {:grid grid :width width :height height}))))

(defn- valid-visual-range? [r]
  (and (sequential? r) (= 2 (count r)) (every? sensory/finite? r)
       (< (double (first r)) (double (second r)))))

(defn- check-look-numeric [{:keys [buckets pooling event-threshold
                                   change-threshold active-bits]}]
  (when-not (and (sensory/positive-int? buckets) (> (long buckets) 1))
    (sensory/fail! "visual :buckets must be integer > 1" {:buckets buckets}))
  (when-not (and (sensory/positive-int? active-bits)
                 (<= (long active-bits) (dec (long buckets))))
    (sensory/fail! "visual :active-bits must be in [1, buckets-1]"
                   {:active-bits active-bits :buckets buckets}))
  (when-not (contains? #{:mean :max} pooling)
    (sensory/fail! "visual :pooling must be :mean or :max" {:pooling pooling}))
  (doseq [[k v] [[:event-threshold event-threshold]
                 [:change-threshold change-threshold]]]
    (when-not (and (sensory/finite? v) (<= 0.0 (double v) 1.0))
      (sensory/fail! (str "visual :" (name k) " must be in [0,1]")
                     {k v}))))

(defn- check-look [{:keys [value-range id] :as o}]
  (check-look-numeric o)
  (when-not (valid-visual-range? value-range)
    (sensory/fail! "visual :value-range must be [lo hi] with lo < hi"
                   {:value-range value-range}))
  (when-not (keyword? id)
    (sensory/fail! "visual :id must be a keyword" {:id id})))

(def ^:private known-features #{:wavelet :edges :salient})

(defn- default-scales
  "Four, or as many as fit."
  [{:keys [height width]}]
  (min 4 (image/max-scales height width)))

(defn- check-features [{:keys [features scales max-salient width height]}]
  (when-not (and (set? features) (every? known-features features))
    (sensory/fail! "visual :features must be a set of known features"
                   {:features features :known known-features}))
  (when (seq features)
    (let [most (image/max-scales height width)]
      (when-not (and (sensory/positive-int? scales) (<= (long scales) most))
        (sensory/fail! "visual :scales must be positive and fit the frame"
                       {:scales scales :most most})))
    (when-not (sensory/positive-int? max-salient)
      (sensory/fail! "visual :max-salient must be a positive integer"
                     {:max-salient max-salient}))))

(defn- check-colour [{:keys [colour channels luminance-channels]}]
  (when-not (contains? #{nil :rgb} colour)
    (sensory/fail! "visual :colour must be :rgb or absent" {:colour colour}))
  (when (and colour (not (and (= 3 channels) (nil? luminance-channels))))
    (sensory/fail! "visual :colour :rgb needs 3 channels and sets the luminance itself"
                   {:channels channels :luminance-channels luminance-channels})))

(defn- validate-opts [opts]
  (check-frame-dims (merge {:channels 1} opts))
  (let [channels0 (long (:channels opts 1))
        buckets0 (long (:buckets opts 8))
        active-default (min 2 (max 1 (dec (max 2 buckets0))))
        o (merge {:channels 1 :grid [8 6] :buckets 8 :pooling :mean
                  :value-range [0.0 1.0] :event-threshold 0.15
                  :change-threshold 0.01
                  :active-bits active-default :luminance? true
                  :features #{} :max-salient 6
                  :scales (default-scales opts)
                  :id :visual} opts)
        {:keys [width height channels grid buckets pooling value-range
                event-threshold change-threshold id active-bits luminance?
                luminance-channels]} o
        [cols rows] grid [lo hi] value-range
        luma-ch (or luminance-channels (vec (range (long channels))))
        _ (when-not (and (sequential? luma-ch) (seq luma-ch)
                         (every? #(and (integer? %) (<= 0 (long %) (dec (long channels))))
                                 luma-ch))
            (sensory/fail! "visual :luminance-channels must be channel indices"
                           {:luminance-channels luma-ch :channels channels}))]
    (check-grid grid width height)
    (check-look (assoc o :active-bits active-bits))
    (check-colour o)
    (check-features o)
    {:id id :width (long width) :height (long height) :channels (long channels)
     :grid [(long cols) (long rows)] :buckets (long buckets) :pooling pooling
     :value-range [(double lo) (double hi)]
     :active-bits (long active-bits) :luminance? (boolean luminance?)
     :luminance-channels (mapv long luma-ch)
     :event-threshold (double event-threshold)
     :change-threshold (double change-threshold)
     :colour (:colour o) :features (:features o)
     :scales (:scales o) :max-salient (:max-salient o)}))

(defn- normalize-value ^double [x [^double lo ^double hi]]
  (sensory/clamp01 (/ (- (double x) lo) (- hi lo))))

(defn- validate-frame [cfg input data]
  (let [{:keys [width height channels]} cfg
        expected (* (long width) (long height) (long channels))]
    (when (map? input)
      (doseq [k [:width :height :channels]]
        (when (and (contains? input k) (not= (long (get input k)) (long (get cfg k))))
          (sensory/fail! "visual input shape does not match adapter" {:field k :input input}))))
    (when-not (= expected (count data))
      (sensory/fail! "visual frame length mismatch" {:expected expected :actual (count data)}))
    (when-not (every? sensory/finite? data)
      (sensory/fail! "visual frame values must be finite numbers" {}))
    data))

(defn- tile-range [total i count]
  (let [start (quot (* (long i) (long total)) (long count))]
    [start (quot (* (inc (long i)) (long total)) (long count))]))

(defn- pixel-channel [data channels idx c]
  (double (nth data (+ (* (long idx) (long channels)) (long c)))))

(defn- pixel-luma [data channels idx luma-channels]
  (let [base (* (long idx) (long channels))]
    (/ (reduce + 0.0 (for [c luma-channels]
                        (double (nth data (+ base (long c))))))
       (double (count luma-channels)))))

(defn- tile-values* [cfg data value-fn [tx ty pool]]
  (let [{:keys [width height grid value-range]} cfg
        [cols rows] grid
        [x0 x1] (tile-range (long width) tx cols)
        [y0 y1] (tile-range (long height) ty rows)
        vals (for [y (range y0 y1) x (range x0 x1)]
               (normalize-value (value-fn (+ (* y (long width)) x) x y)
                                value-range))]
    (if (empty? vals)
      [0.0 0.0]
      (if (= pool :max)
        (let [mx (reduce max vals)]
          [mx (- mx (reduce min vals))])
        (let [m (/ (reduce + 0.0 vals) (double (count vals)))]
          [m (/ (reduce + 0.0 (map #(Math/abs (- (double %) m)) vals))
                (double (count vals)))])))))

(defn- pool-planes [cfg data value-fn]
  (let [[cols rows] (:grid cfg)]
    (vec (for [ty (range rows) tx (range cols)]
           (tile-values* cfg data value-fn [tx ty (:pooling cfg)])))))

(defn- normalized
  "All values of the frame in [0,1], channels interleaved."
  ^doubles [cfg data]
  (let [range (:value-range cfg)]
    (double-array (map #(normalize-value % range) data))))

(defn- luma-plane
  "Brightness of normalized values `px`: weighted if they are RGB, else the
  plain mean of the luminance channels."
  ^doubles [{:keys [colour channels luminance-channels]} ^doubles px]
  (cond
    colour (image/luma px)
    (= 1 channels) px
    :else (double-array (for [i (range (quot (alength px) (long channels)))]
                          (pixel-luma px channels i luminance-channels)))))

(defn- pool-luma [cfg data luma]
  (let [luma-ch (:luminance-channels cfg)
        channels (:channels cfg)]
    (if (:colour cfg)
      (pool-planes (assoc cfg :value-range [0.0 1.0]) luma (fn [idx _ _] (nth luma idx)))
      (pool-planes cfg data
                   (fn [idx _ _] (pixel-luma data channels idx luma-ch))))))

(defn- pool-channel [cfg data c]
  (let [channels (:channels cfg)]
    (pool-planes cfg data
                 (fn [idx _ _] (pixel-channel data channels idx c)))))

(defn- tile-code-bits [vals tiles {:keys [buckets active-bits threshold]}]
  (let [buckets (long buckets)
        active (long active-bits)
        span (max 0 (- buckets active))]
    (sdr/sdr
     (mapcat
      (fn [i v]
        (let [v (double v)]
          (when (or (nil? threshold) (> v (double threshold)))
            (let [pos (* (sensory/clamp01 v) (double span))
                  start (max 0 (min span (long (Math/floor (+ pos 0.5 1e-9)))))]
              (for [j (range active)]
                (+ (* (long i) buckets) start (long j)))))))
      (range (long tiles)) vals))))

(defn- tile-change [cur prev]
  (if (nil? prev)
    (vec (repeat (count cur) [0.0 0.0]))
    (vec (for [i (range (count cur))]
           (let [[m c] (nth cur i) [pm pc] (nth prev i)]
             [(sensory/clamp01 (* 0.5 (+ (Math/abs (- m pm)) (Math/abs (- c pc)))))
              0.0])))))

(defn- mean-of ^double [xs]
  (if (empty? xs) 0.0 (/ (reduce + 0.0 xs) (double (count xs)))))

(defn- block-id [prefix lane] (keyword (str prefix "-" lane)))

(defn- lane-entries [prefix tiles changes cfg]
  (let [tiles-n (count tiles)
        buckets (:buckets cfg)
        active (:active-bits cfg)
        widths (* (long tiles-n) (long buckets))
        mean-vals (mapv first tiles)
        contrast-vals (mapv second tiles)
        change-vals (mapv first changes)
        cfg-basic {:buckets buckets :active-bits active}
        cfg-change (assoc cfg-basic :threshold (:change-threshold cfg))]
    [[(block-id prefix "mean")
      {:modality :visual :width widths
       :sdr (tile-code-bits mean-vals tiles-n cfg-basic)}]
     [(block-id prefix "contrast")
      {:modality :visual :width widths
       :sdr (tile-code-bits contrast-vals tiles-n cfg-basic)}]
     [(block-id prefix "change")
      {:modality :visual :change? true :width widths
       :sdr (tile-code-bits change-vals tiles-n cfg-change)}]]))

(defn- visual-blocks [cfg luma luma-changes ch-tiles ch-changes]
  (let [channels (long (:channels cfg))
        blocks (into {}
                     (concat
                      (when (or (= 1 channels) (:luminance? cfg))
                        (lane-entries "tile" luma luma-changes cfg))
                      (when (> channels 1)
                        (mapcat (fn [c]
                                  (lane-entries (str "channel-" c)
                                                (nth ch-tiles c)
                                                (nth ch-changes c) cfg))
                                (range channels)))))
        mean-vals (mapv first luma)
        contrast-vals (mapv second luma)
        change-vals (mapv first luma-changes)]
    {:blocks blocks
     :summary {:mean (mean-of mean-vals) :contrast (mean-of contrast-vals)
               :change (mean-of change-vals)
               :max-change (reduce max 0.0 change-vals)}}))

;; --- structure ---------------------------------------------------------------

(def ^:private strength
  "Tiles count as strong from `:floor` plus `:gain` times what is usual in the
  frame. Where much is going on everywhere that would leave none, so it is
  never more than the share `:reach` of the strongest."
  {:floor 0.02 :gain 3.0 :reach 0.8})

(defn- relative-strengths
  "Values of some lanes of tiles that belong together, in [0,1): above a half
  if strong. `usual` is the mean of the planes they are from."
  [lanes usual]
  (let [{:keys [floor gain reach]} strength
        vals (vec (mapcat vec lanes))
        half (max floor (min (+ floor (* gain (double usual)))
                             (* reach (double (reduce max 0.0 vals)))))]
    (mapv (fn [v] (/ (double v) (+ (double v) half))) vals)))

(defn- tile-peaks ^doubles [{:keys [height width grid]} planes from sign]
  (image/tile-peaks planes from height width (first grid) (second grid) sign))

(defn- strength-block [cfg values]
  (let [tiles (count values)]
    {:modality :visual :width (* tiles (long (:buckets cfg)))
     :sdr (tile-code-bits values tiles
                          (assoc (select-keys cfg [:buckets :active-bits])
                                 :threshold 0.5))}))

(defn- frame-size ^long [{:keys [height width]}] (* (long height) (long width)))

(defn- wavelet-block [cfg bands]
  (let [n (frame-size cfg)]
    (strength-block
     cfg (vec (mapcat (fn [s]
                        (let [from (* (long s) n)]
                          (relative-strengths (map #(tile-peaks cfg bands from %) [1.0 -1.0])
                                              (image/mean-size bands from n))))
                      (range (:scales cfg)))))))

(def ^:private directions 4)

(def ^:private rival-share
  "A direction counts in a tile if there is at least this much of it there,
  next to the one there is most of. Else every corner would show as a slope."
  0.5)

(defn- main-directions
  "Tile peaks per direction, 0 for those that do not count."
  [{:keys [height width grid] :as cfg} planes]
  (let [n (frame-size cfg)
        amounts (mapv #(vec (image/tile-means planes (* (long %) n) height width (first grid) (second grid)))
                      (range directions))
        most (apply mapv max amounts)]
    (map-indexed (fn [d amount]
                   (map (fn [peak a top] (if (< (double a) (* rival-share (double top))) 0.0 peak))
                        (tile-peaks cfg planes (* (long d) n) 1.0) amount most))
                 amounts)))

(defn- edges-block [cfg px]
  (let [n (frame-size cfg)
        planes (image/edge-planes px (:height cfg) (:width cfg) (:channels cfg))
        usual (* (double directions) (image/mean-size planes 0 (* (long directions) n)))]
    (strength-block
     cfg (relative-strengths (main-directions cfg planes) usual))))

(defn- salient-cells ^long [{[cols rows] :grid}] (* 4 (long cols) (long rows)))

(defn- salient-block [{:keys [height width grid scales] :as cfg} points]
  (let [cols (* 2 (long (first grid))) rows (* 2 (long (second grid)))
        cells (salient-cells cfg)]
    {:modality :visual :width (* 2 (long scales) cells)
     :sdr (sdr/sdr (map (fn [{:keys [x y scale bright?]}]
                          (+ (* cells (+ (* 2 (long scale)) (if bright? 0 1)))
                             (* cols (quot (* (long y) rows) (long height)))
                             (quot (* (long x) cols) (long width))))
                        points))}))

(defn- structure
  "The blocks asked for with :features, and the salient points if those were."
  [{:keys [features height width scales colour max-salient] :as cfg} px luma]
  (let [bands #(image/wavelet-bands % height width scales)
        detail (when (some features [:wavelet :salient]) (bands luma))
        points (when (:salient features) (image/salient detail height width scales max-salient))]
    {:points points
     :blocks (cond-> {}
               (:wavelet features) (assoc :wavelet (wavelet-block cfg detail))
               (and colour (:wavelet features))
               (assoc :wavelet-blue (wavelet-block cfg (bands (image/chroma px 0)))
                      :wavelet-red (wavelet-block cfg (bands (image/chroma px 1))))
               (:edges features) (assoc :edges (edges-block cfg px))
               (:salient features) (assoc :salient (salient-block cfg points)))}))

(defn- structure-widths [{:keys [features scales colour grid buckets] :as cfg}]
  (let [tiles (* (long (first grid)) (long (second grid)))
        wavelet (* 2 (long scales) tiles (long buckets))]
    (cond-> {}
      (:wavelet features) (assoc :wavelet wavelet)
      (and colour (:wavelet features)) (assoc :wavelet-blue wavelet :wavelet-red wavelet)
      (:edges features) (assoc :edges (* (long directions) tiles (long buckets)))
      (:salient features) (assoc :salient (* 2 (long scales) (salient-cells cfg))))))

(defn- motion-event [cfg changes]
  (let [threshold (:event-threshold cfg)
        ids (vec (for [i (range (count changes))
                       :when (>= (double (first (nth changes i))) threshold)]
                   i))
        mx (reduce max 0.0 (map #(double (first %)) changes))]
    (if (seq ids)
      [{:kind :motion :tiles ids :max-change mx}]
      [])))

(defn- observe-frame [cfg state input]
  (let [data (validate-frame cfg input (sensory/raw-values input [:data :frame] "visual input needs numeric frame data"))
        px (when (or (:colour cfg) (seq (:features cfg))) (normalized cfg data))
        plane (when px (luma-plane cfg px))
        luma (pool-luma cfg data plane)
        structure (when (seq (:features cfg)) (structure cfg px plane))
        ch-tiles (mapv #(pool-channel cfg data %) (range (long (:channels cfg))))
        prev-luma (:prev-luma state)
        prev-ch (:prev-channels state)
        luma-changes (tile-change luma prev-luma)
        ch-changes (mapv (fn [c tiles]
                           (let [prev (when prev-ch
                                        (nth prev-ch c nil))]
                             (tile-change tiles prev)))
                         (range (count ch-tiles)) ch-tiles)
        raw (visual-blocks cfg luma luma-changes ch-tiles ch-changes)
        summary (:summary raw)
        events (motion-event cfg luma-changes)
        frame-idx (inc (long (:frames state 0)))]
    [{:prev-luma luma :prev-channels ch-tiles :frames frame-idx}
     {:blocks (merge (:blocks raw) (:blocks structure))
      :scalars (assoc summary :frame-index frame-idx)
      :events events
      :metadata (cond-> {:width (:width cfg) :height (:height cfg)
                         :channels (:channels cfg) :grid (:grid cfg)
                         :buckets (:buckets cfg) :pooling (:pooling cfg)
                         :active-bits (:active-bits cfg)
                         :luminance? (:luminance? cfg)
                         :luminance-channels (:luminance-channels cfg)
                         :value-range (:value-range cfg)
                         :change-threshold (:change-threshold cfg)
                         :tile-count (count luma)}
                  structure (assoc :scales (:scales cfg))
                  (:points structure) (assoc :salient (:points structure)))}]))

(defn- decode-tile-block [obs block-id tiles buckets active]
  (let [bits (:sdr (get-in obs [:blocks block-id]))
        span (max 1 (- (long buckets) (long active)))]
    (vec (for [i (range (long tiles))]
           (let [prefix (* (long i) (long buckets))
                 size (long buckets)
                 hits (filterv #(<= prefix (long %) (dec (+ prefix size))) bits)]
             (if (empty? hits)
               0.0
               (let [start (- (long (reduce min hits)) prefix)]
                 (sensory/clamp01 (/ (double start) (double span))))))))))

(defn- decode-structure
  "Relative strengths per tile, 0 where nothing was worth a bit."
  [obs tiles buckets active]
  (let [scales (long (get-in obs [:metadata :scales] 0))
        grids (fn [id n]
                (mapv vec (partition tiles (decode-tile-block obs id (* (long n) (long tiles)) buckets active))))
        wavelet (fn [id] (mapv (fn [[bright dark]] {:bright bright :dark dark})
                               (partition 2 (grids id (* 2 scales)))))
        blocks (:blocks obs)]
    (cond-> (into {} (for [id [:wavelet :wavelet-blue :wavelet-red] :when (blocks id)] [id (wavelet id)]))
      (:edges blocks) (assoc :edges (grids :edges directions)))))

(defn- decode-visual [obs]
  (let [meta (:metadata obs)
        grid (:grid meta [1 1])
        tiles (* (long (first grid)) (long (second grid)))
        buckets (long (:buckets meta 8))
        active (long (:active-bits meta 2))
        channels (long (:channels meta 1))
        ch-prefix (fn [c] (if (= 1 channels) "tile" (str "channel-" c)))
        ch-decode (vec (for [c (range channels)]
                         {:mean (decode-tile-block obs (block-id (ch-prefix c) "mean")
                                                   tiles buckets active)
                          :contrast (decode-tile-block obs (block-id (ch-prefix c) "contrast")
                                                       tiles buckets active)
                          :change (decode-tile-block obs (block-id (ch-prefix c) "change")
                                                     tiles buckets active)}))]
    (merge
     {:grid grid
     :mean (decode-tile-block obs :tile-mean tiles buckets active)
     :contrast (decode-tile-block obs :tile-contrast tiles buckets active)
     :change (decode-tile-block obs :tile-change tiles buckets active)
     :channels ch-decode}
     (decode-structure obs tiles buckets active))))

(defn adapter
  "Create a tiled visual adapter spec. Options: :id, :width, :height,
  :channels (default 1), :grid [cols rows] (default [8 6]), :buckets (>1,
  default 8), :active-bits (1..buckets-1, default min(2, buckets-1)),
  :pooling (:mean|:max), :value-range [lo hi], :event-threshold,
  :change-threshold (default 0.01; change blocks emit no bits at/below this),
  :luminance? (default true; emit :tile-* blocks), :luminance-channels
  (channel indices used for luminance, default all channels). Each input
  channel gets its own channel-<c>-mean/contrast/change blocks; no color
  transform or semantic channel rule is applied unless :colour is :rgb. Then
  luminance is weighted as the eye does, and :wavelet also looks at how blue
  and how red things are (:wavelet-blue, :wavelet-red).
  :features, a set of :wavelet, :edges and :salient (default none), adds blocks
  for what is inside the tiles; :scales (default 4, or what fits the frame) and
  :max-salient (default 6) go with it."
  [opts]
  (let [cfg (validate-opts opts)
        tiles (* (first (:grid cfg)) (second (:grid cfg)))
        block-width (* (long tiles) (long (:buckets cfg)))
        lane-ids (fn [prefix] [(block-id prefix "mean")
                               (block-id prefix "contrast")
                               (block-id prefix "change")])
        channels (long (:channels cfg))
        block-ids (concat (when (or (= 1 channels) (:luminance? cfg))
                            (lane-ids "tile"))
                          (when (> channels 1)
                            (mapcat #(lane-ids (str "channel-" %))
                                    (range channels))))
        desc {:width (:width cfg) :height (:height cfg)
              :channels (:channels cfg) :grid (:grid cfg)
              :buckets (:buckets cfg) :active-bits (:active-bits cfg)
              :change-threshold (:change-threshold cfg)
              :pooling (:pooling cfg) :luminance? (:luminance? cfg)
              :luminance-channels (:luminance-channels cfg)
              :colour (:colour cfg) :features (:features cfg)
              :blocks (into (structure-widths cfg)
                            (map (fn [id] [id block-width]) block-ids))}]
    {:id (:id cfg)
     :modalities [:visual]
     :describe desc
     :reset (fn [_] {:prev-luma nil :prev-channels nil :frames 0})
     :observe (fn [state input] (observe-frame cfg state input))
     :encode (fn [state input] (observe-frame cfg state input))
     :decode (fn [obs] (decode-visual obs))}))
