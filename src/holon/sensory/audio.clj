(ns holon.sensory.audio
  "Deterministic audio/sound encoder adapter with framing, hop, spectral band
  energy and onset/delta SDRs. No external dependencies: band power is computed
  with a Goertzel pass over frame DFT bins, normalized to relative band shape
  and amplitude-weighted energy for onset detection."
  (:require [holon.sdr :as sdr]
            [holon.sensory :as sensory]))

(set! *unchecked-math* true)

(defn- check-core-opts [{:keys [id frame-size hop bands buckets]}]
  (when-not (keyword? id)
    (sensory/fail! "audio :id must be a keyword" {:id id}))
  (when-not (sensory/positive-int? frame-size)
    (sensory/fail! "audio :frame-size must be positive" {:frame-size frame-size}))
  (when-not (and (sensory/positive-int? hop) (<= (long hop) (long frame-size)))
    (sensory/fail! "audio :hop must be in [1, frame-size]"
                   {:hop hop :frame-size frame-size}))
  (when-not (sensory/positive-int? bands)
    (sensory/fail! "audio :bands must be positive" {:bands bands}))
  (when-not (and (sensory/positive-int? buckets) (> (long buckets) 1))
    (sensory/fail! "audio :buckets must be integer > 1" {:buckets buckets})))

(defn- check-threshold [k x]
  (when-not (and (sensory/finite? x) (<= 0.0 (double x) 1.0))
    (sensory/fail! (str "audio " k " must be in [0,1]") {k x})))

(defn- check-level-opts [{:keys [sample-rate channels max-amplitude
                                 activity-threshold onset-threshold]}]
  (when-not (and (sensory/finite? sample-rate) (pos? (double sample-rate)))
    (sensory/fail! "audio :sample-rate must be positive" {:sample-rate sample-rate}))
  (when-not (and (sensory/positive-int? channels) (<= (long channels) 8))
    (sensory/fail! "audio :channels must be in [1,8]" {:channels channels}))
  (when-not (and (sensory/finite? max-amplitude) (pos? (double max-amplitude)))
    (sensory/fail! "audio :max-amplitude must be positive"
                   {:max-amplitude max-amplitude}))
  (check-threshold :activity-threshold activity-threshold)
  (check-threshold :onset-threshold onset-threshold))

(defn- validate-opts [opts]
  (let [o (merge {:id :audio :frame-size 64 :hop 32 :bands 8 :buckets 8
                  :sample-rate 16000.0 :channels 1 :max-amplitude 1.0
                  :activity-threshold 0.1 :onset-threshold 0.05} opts)]
    (check-core-opts o)
    (check-level-opts o)
    (assoc o :id (:id o) :frame-size (long (:frame-size o))
           :hop (long (:hop o)) :bands (long (:bands o))
           :buckets (long (:buckets o))
           :sample-rate (double (:sample-rate o))
           :channels (long (:channels o))
           :max-amplitude (double (:max-amplitude o))
           :activity-threshold (double (:activity-threshold o))
           :onset-threshold (double (:onset-threshold o)))))

(defn- validate-input-meta [cfg input]
  (when (map? input)
    (when (and (contains? input :sample-rate)
               (not= (double (:sample-rate input)) (double (:sample-rate cfg))))
      (sensory/fail! "audio input sample-rate does not match adapter"
                     {:input (:sample-rate input) :adapter (:sample-rate cfg)}))
    (when (and (contains? input :channels)
               (not= (long (:channels input)) (long (:channels cfg))))
      (sensory/fail! "audio input channels do not match adapter"
                     {:input (:channels input) :adapter (:channels cfg)}))))

(defn- downmix [raw channels]
  (when-not (zero? (mod (count raw) channels))
    (sensory/fail! "audio sample count not divisible by channels"
                   {:count (count raw)}))
  (vec (for [i (range 0 (count raw) channels)]
         (/ (reduce + 0.0 (map #(double (nth raw (+ i (long %)))) (range channels)))
            (double channels)))))

(defn- mono-samples [cfg input]
  (let [raw (sensory/raw-values input [:samples :data :window]
                                "audio input needs numeric samples")
        ch (long (:channels cfg))]
    (when-not (every? sensory/finite? raw)
      (sensory/fail! "audio samples must be finite numbers" {}))
    (if (= ch 1) raw (downmix raw ch))))

(defn- bin-power ^double [samples ^long n ^long k]
  (let [w (/ (* 2.0 3.141592653589793 (double k)) (double n))
        coeff (* 2.0 (Math/cos w))
        [s1 s2] (reduce (fn [[s1 s2] x]
                          (let [s0 (+ (double x) (* coeff s1) (- s2))]
                            [s0 s1]))
                        [0.0 0.0] samples)]
    (max 0.0 (+ (* s1 s1) (* s2 s2) (- (* coeff s1 s2))))))

(defn- bin-powers [samples n]
  (vec (for [k (range (inc (quot (long n) 2)))]
         (bin-power samples n k))))

(defn- bin-groups [n-bins bands]
  (mapv (fn [b]
          [(quot (* (long b) (long n-bins)) (long bands))
           (quot (* (inc (long b)) (long n-bins)) (long bands))])
        (range bands)))

(defn- band-relative [powers groups]
  (let [totals (mapv (fn [[a b]] (reduce + 0.0 (subvec powers a b))) groups)
        total (reduce + 0.0 totals)
        mx (reduce max 0.0 totals)]
    (if (or (zero? total) (zero? mx))
      (vec (repeat (count groups) 0.0))
      (mapv #(/ (double %) mx) totals))))

(defn- rms ^double [samples]
  (if (empty? samples)
    0.0
    (Math/sqrt (/ (reduce + 0.0
                           (map #(let [x (double %)] (* x x)) samples))
                  (double (count samples))))))

(defn- bands-block [cfg rel]
  (let [buckets (:buckets cfg) threshold (:activity-threshold cfg)]
    {:modality :audio :width (* (long (:bands cfg)) (long buckets))
     :sdr (sdr/sdr (for [i (range (:bands cfg))
                         :let [v (double (nth rel i))]
                         :when (>= v threshold)]
                     (+ (* (long i) (long buckets))
                        (sensory/bucket v buckets))))}))

(defn- onset-info [cfg cur-abs prev-abs]
  (let [threshold (:onset-threshold cfg)
        ids (vec (for [i (range (long (:bands cfg)))
                       :let [delta (- (double (nth cur-abs i))
                                      (double (nth (or prev-abs []) i 0.0)))]
                       :when (>= delta threshold)]
                   i))
        strength (reduce + 0.0
                         (for [i ids]
                           (- (double (nth cur-abs i))
                              (double (nth (or prev-abs []) i 0.0)))))]
    {:ids ids :strength strength}))

(defn- frame-features [cfg frame n]
  (let [raw-rms (rms frame)
        norm (sensory/clamp01 (/ raw-rms (double (:max-amplitude cfg))))
        powers (bin-powers frame n)
        rel (band-relative powers (bin-groups (count powers) (:bands cfg)))]
    {:raw-rms raw-rms :norm norm :rel rel
     :cur-abs (mapv * rel (repeat norm))}))

(defn- frame-blocks [cfg norm rel onset-ids]
  (let [buckets (:buckets cfg)]
    {:energy {:modality :audio :width (long buckets)
              :sdr (sdr/sdr [(sensory/bucket norm buckets)])}
     :bands (bands-block cfg rel)
     :onset {:modality :audio :change? true :width (long (:bands cfg))
             :sdr (sdr/sdr onset-ids)}}))

(defn- frame-scalars [stats state frame-idx buffer-size]
  (let [prev-energy (double (:prev-energy state 0.0))]
    {:rms (:raw-rms stats) :energy (:norm stats)
     :energy-delta (- (:norm stats) prev-energy)
     :onset-strength (:strength stats) :frame-index frame-idx
     :buffer-size buffer-size}))

(defn- frame-observation [cfg ctx stats onset]
  (let [{:keys [state frame-idx rest-samples]} ctx
        events (if (seq (:ids onset))
                 [{:kind :onset :bands (:ids onset) :strength (:strength onset)}]
                 [])]
    {:blocks (frame-blocks cfg (:norm stats) (:rel stats) (:ids onset))
     :scalars (frame-scalars stats state frame-idx (count rest-samples))
     :events events
     :metadata {:sample-rate (:sample-rate cfg) :frame-size (:frame-size cfg)
                :hop (:hop cfg) :bands (:bands cfg) :buckets (:buckets cfg)
                :channels (:channels cfg) :frame-index frame-idx}}))

(defn- process-frame [cfg state pending]
  (let [n (:frame-size cfg)
        frame (subvec pending 0 n)
        rest-samples (subvec pending (min (:hop cfg) (count pending)))
        features (frame-features cfg frame n)
        onset (onset-info cfg (:cur-abs features) (:prev-abs state))
        frame-idx (inc (long (:frames state 0)))
        stats (assoc features :strength (:strength onset))]
    [{:pending rest-samples :prev-abs (:cur-abs features)
      :prev-energy (:norm features) :frames frame-idx}
     (frame-observation cfg {:state state :frame-idx frame-idx
                             :rest-samples rest-samples} stats onset)]))

(defn- empty-blocks [cfg]
  {:energy {:modality :audio :width (long (:buckets cfg)) :sdr (sdr/sdr [])}
   :bands {:modality :audio :width (* (long (:bands cfg)) (long (:buckets cfg)))
           :sdr (sdr/sdr [])}
   :onset {:modality :audio :change? true :width (long (:bands cfg)) :sdr (sdr/sdr [])}})

(defn- buffered-observation [cfg state pending]
  [{:pending pending :prev-abs (:prev-abs state)
    :prev-energy (:prev-energy state 0.0) :frames (:frames state 0)}
   {:blocks (empty-blocks cfg)
    :scalars {:rms 0.0 :energy 0.0
              :energy-delta (- 0.0 (double (:prev-energy state 0.0)))
              :onset-strength 0.0 :frame-index (:frames state 0)
              :buffer-size (count pending)}
    :events []
    :metadata {:sample-rate (:sample-rate cfg) :frame-size (:frame-size cfg)
               :hop (:hop cfg) :bands (:bands cfg) :buckets (:buckets cfg)
               :channels (:channels cfg) :frame-index (:frames state 0)}}])

(defn- process-available [cfg state pending]
  (if (>= (count pending) (long (:frame-size cfg)))
    (let [[state' obs] (process-frame cfg state pending)]
      (if (>= (count (:pending state')) (long (:frame-size cfg)))
        (process-available cfg state' (:pending state'))
        [state' obs]))
    (buffered-observation cfg state pending)))

(defn- observe-audio [cfg state input]
  (validate-input-meta cfg input)
  (let [samples (mono-samples cfg input)
        pending (into (vec (:pending state [])) samples)]
    (process-available cfg state pending)))

(defn- decode-audio [obs]
  (let [meta (:metadata obs)
        buckets (long (:buckets meta 8))
        bands (long (:bands meta 8))
        energy-bits (:sdr (get-in obs [:blocks :energy]))
        band-bits (:sdr (get-in obs [:blocks :bands]))
        onset-bits (:sdr (get-in obs [:blocks :onset]))
        band-buckets (vec (for [b (range bands)]
                            (some #(when (<= (* b buckets) (long %)
                                             (dec (* (inc b) buckets)))
                                     (- (long %) (* b buckets)))
                                  band-bits)))]
    {:energy (if-let [e (first energy-bits)]
               (/ (double e) (double (dec buckets))) 0.0)
     :bands band-buckets
     :onsets (vec onset-bits)}))

(defn adapter
  "Create an audio/sound adapter spec. Options: :id, :frame-size, :hop,
  :bands, :buckets, :sample-rate, :channels, :max-amplitude,
  :activity-threshold, :onset-threshold."
  [opts]
  (let [cfg (validate-opts opts)]
    {:id (:id cfg)
     :modalities [:audio]
     :describe {:frame-size (:frame-size cfg) :hop (:hop cfg)
                :bands (:bands cfg) :buckets (:buckets cfg)
                :sample-rate (:sample-rate cfg) :channels (:channels cfg)
                :blocks {:energy (:buckets cfg)
                         :bands (* (long (:bands cfg)) (long (:buckets cfg)))
                         :onset (:bands cfg)}}
     :reset (fn [_] {:pending [] :prev-abs nil :prev-energy 0.0 :frames 0})
     :observe (fn [state input] (observe-audio cfg state input))
     :encode (fn [state input] (observe-audio cfg state input))
     :decode (fn [obs] (decode-audio obs))}))
