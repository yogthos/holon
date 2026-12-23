(ns holon.sensory.binaural
  "Where a sound comes from, told from two ears on a head that can turn.

  Directions are angles in radians, 0 ahead and growing to the right, so a
  quarter turn is the right ear and half a turn is behind.

  Two cues, as in Rayleigh's duplex theory. A sound reaches the far ear later,
  by up to 0.7 ms. The ears hear that as a shift in phase, which tells the
  direction as long as the wave is longer than the head. And the head throws a
  shadow, so the far ear hears less, above all of high sounds. The head here is
  a sphere with an ear on each side (Brown and Duda 1998,
  doi:10.1109/89.709673).

  Neither cue tells a sound ahead from its mirror image behind: both are as far
  from either ear. That is so for people too, and they resolve it by turning
  the head (Wallach 1940, doi:10.1037/h0054629). A sound ahead then moves
  towards the other side, one behind does not. Here a belief over directions is
  kept in the frame that the head turns in. Every moment of sound supports a
  direction and its mirror image as seen from the head. Turn the head, and the
  true direction stays where it was, but the mirror image goes elsewhere.

  Not modelled: height, and the outer ear, which colors sounds from behind."
  (:require [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(def ^:private pi 3.141592653589793)
(def ^:private full-turn (* 2.0 pi))

(def defaults
  {:head-radius 0.0875      ; meters
   :speed-of-sound 343.0    ; meters per second
   :directions 72           ; how many the belief tells apart
   :phase-limit 1500.0      ; Hz; above, the ears do not follow the phase
   :phase-weight 12.0       ; evidence in one frame that fits in every way
   :level-error 3.0         ; dB that a level difference is usually off
   :trust 0.9               ; share of frames that tell about the source
   :forget 0.02})           ; a source may be elsewhere at any frame

(defn wrap
  "The same angle in [-pi, pi)."
  ^double [^double angle]
  (- angle (* full-turn (Math/floor (/ (+ angle pi) full-turn)))))

;; --- the head ------------------------------------------------------------------

(defn- ear-angle
  "Angle between a direction and the ear on `side`, -1 left or 1 right."
  ^double [^double direction ^double side]
  (Math/abs (wrap (- direction (* side (/ pi 2.0))))))

(defn delay-to
  "Seconds a sound from `direction` takes to an ear, compared with the middle
  of the head. It goes round the head to the far one."
  ^double [{:keys [head-radius speed-of-sound]} ^double direction ^double side]
  (let [angle (ear-angle direction side)
        travel (/ (double head-radius) (double speed-of-sound))]
    (if (< angle (/ pi 2.0))
      (* travel (- (Math/cos angle)))
      (* travel (- angle (/ pi 2.0))))))

(defn time-difference
  "Seconds by which the left ear hears a sound from `direction` later."
  ^double [head ^double direction]
  (- (delay-to head direction -1.0) (delay-to head direction 1.0)))

(defn- openness
  "How much of the highest sounds an ear gets: 2 facing it, 0.1 in the shadow."
  ^double [^double direction ^double side]
  (+ 1.05 (* 0.95 (Math/cos (* 1.2 (ear-angle direction side))))))

(defn- corner
  "The angular frequency about which the shadow sets in."
  ^double [{:keys [head-radius speed-of-sound]}]
  (* 2.0 (/ (double speed-of-sound) (double head-radius))))

(defn- gain
  "How loud an ear hears a frequency (Hz) from `direction`."
  ^double [head ^double direction ^double side ^double frequency]
  (let [w (/ (* full-turn frequency) (corner head)) a (* (openness direction side) w)]
    (Math/sqrt (/ (+ 1.0 (* a a)) (+ 1.0 (* w w))))))

(defn phase-difference
  "Radians by which the left ear is behind at `frequency` from `direction`. The
  shadow delays too, so low sounds are later than the way round the head says."
  ^double [head ^double direction ^double frequency]
  (let [w (/ (* full-turn frequency) (corner head))
        shadow (fn [side] (Math/atan (* w (openness direction side))))]
    (+ (* full-turn frequency (time-difference head direction))
       (- (double (shadow 1.0)) (double (shadow -1.0))))))

(defn level-difference
  "Decibels by which the right ear hears `frequency` from `direction` louder."
  ^double [head ^double direction ^double frequency]
  (* 20.0 (Math/log10 (/ (gain head direction 1.0 frequency) (gain head direction -1.0 frequency)))))

(def ^:private taps 128)

(defn- response
  "What an ear makes of a click from `direction`, in `taps` samples: louder or
  softer and later for each frequency, exactly as `gain`, `delay-to` and the
  shadow say. A quarter of the samples is waiting, for both ears alike."
  ^doubles [head sample-rate direction side]
  (let [n (long taps) rate (double sample-rate) direction (double direction) side (double side)
        wait (+ (/ (double (quot n 4)) rate) (delay-to head direction side))
        parts (for [k (range 1 (quot n 2))
                    :let [f (/ (* rate (double k)) (double n)) w (/ (* full-turn f) (corner head))]]
                [(/ (* full-turn (double k)) (double n))
                 (gain head direction side f)
                 (- (Math/atan (* w (openness direction side))) (Math/atan w) (* full-turn f wait))])]
    (double-array
     (for [i (range n)]
       (/ (+ 1.0 (* 2.0 (double (reduce + 0.0 (map (fn [[turn loud phase]]
                                                    (* (double loud) (Math/cos (+ (* (double turn) (double i)) (double phase)))))
                                                  parts)))))
          (double n))))))

(defn- at-ear
  "`sound` as it is at one ear."
  ^doubles [head ^doubles sound sample-rate direction side]
  (let [click (response head sample-rate direction side)]
    (native [^doubles sound ^doubles click]
      (let [n (alength sound) out (double-array n)]
        (dotimes [i n]
          (aset out i (loop [k 0 sum 0.0]
                        (if (or (= k (alength click)) (> k i))
                          sum
                          (recur (+ k 1) (+ sum (* (aget click k) (aget sound (- i k)))))))))
        out))))

(defn hear
  "What two ears hear of `sound` from `direction`, as seen from the head: left
  and right samples in turn. For simulated worlds and for tests."
  [sound sample-rate direction opts]
  (let [head (merge defaults opts) sound (double-array sound)]
    (vec (mapcat vector
                 (at-ear head sound sample-rate direction -1.0)
                 (at-ear head sound sample-rate direction 1.0)))))

;; --- cues ----------------------------------------------------------------------

(defn- spectrum
  "Real and imaginary part of `bins` frequencies from the first above 0 on, of
  `n` samples that start at `from` and are `stride` apart, faded at both ends."
  ^doubles [^doubles xs ^long from ^long stride ^long n ^long bins]
  (native [^doubles xs ^long from ^long stride ^long n ^long bins]
    (let [out (double-array (* 2 bins)) turn (/ (* 2.0 3.141592653589793) (double n))]
      (dotimes [b bins]
        (let [w (* turn (double (+ b 1)))]
          (loop [i 0 re 0.0 im 0.0]
            (if (= i n)
              (do (aset out (* 2 b) re) (aset out (+ (* 2 b) 1) im))
              (let [x (* (aget xs (+ from (* i stride)))
                         (- 0.5 (* 0.5 (Math/cos (* turn (+ (double i) 0.5))))))
                    a (* w (double i))]
                (recur (+ i 1) (+ re (* x (Math/cos a))) (- im (* x (Math/sin a)))))))))
      out)))

(defn cues
  "What the ears tell of one frame of left and right samples in turn. Per
  frequency its :share of the power, by how many radians the left ear is
  behind (:phase), and by how many decibels the right one is louder (:level)."
  [^doubles stereo sample-rate]
  (let [n (quot (alength stereo) 2) bins (dec (quot n 2))
        l (spectrum stereo 0 2 n bins) r (spectrum stereo 1 2 n bins)
        power (fn [^doubles s b] (let [re (aget s (* 2 (long b))) im (aget s (inc (* 2 (long b))))]
                                   (+ (* re re) (* im im))))
        pl (mapv #(power l %) (range bins)) pr (mapv #(power r %) (range bins))
        total (double (reduce + (concat pl pr)))
        least (* 1e-9 (max total 1e-12))]
    {:frequency (mapv #(/ (* (double sample-rate) (double (inc (long %)))) (double n)) (range bins))
     :share (mapv (fn [a b] (if (pos? total) (/ (+ (double a) (double b)) total) 0.0)) pl pr)
     :phase (mapv (fn [b]
                    (let [i (* 2 (long b)) lr (aget l i) li (aget l (inc i)) rr (aget r i) ri (aget r (inc i))]
                      (Math/atan2 (- (* ri lr) (* rr li)) (+ (* rr lr) (* ri li)))))
                  (range bins))
     :level (mapv (fn [a b] (* 10.0 (Math/log10 (/ (+ (double b) least) (+ (double a) least))))) pl pr)}))

;; --- belief --------------------------------------------------------------------

(defn angles
  "The directions that a belief over `n` of them is about."
  [n]
  (mapv #(wrap (/ (* full-turn (double %)) (double n))) (range n)))

(defn expectations
  "What the cues should be for each direction, for frames of `n` samples."
  [opts sample-rate n]
  (let [head (merge defaults opts)
        frequencies (mapv #(/ (* (double sample-rate) (double (inc (long %)))) (double n))
                          (range (dec (quot (long n) 2))))
        around (angles (:directions head))]
    {:head head :frequencies frequencies
     :phases (double-array (for [d around f frequencies] (phase-difference head d f)))
     :levels (double-array (for [d around f frequencies] (level-difference head d f)))}))

(defn- misfits
  "How badly each direction fits the cues, in nats and at least 0."
  ^doubles [{:keys [^doubles phases ^doubles levels head frequencies]} {:keys [share phase level]}]
  (let [share (double-array share) phase (double-array phase) level (double-array level)
        heard (double-array (map #(if (<= (double %) (double (:phase-limit head))) 1.0 0.0) frequencies))
        error (double (:level-error head)) weight (double (:phase-weight head))
        n (long (:directions head))]
    (native [^doubles phases ^doubles levels ^doubles share ^doubles phase ^doubles level ^doubles heard
             ^double error ^double weight ^long n]
      (let [bins (alength share) out (double-array n)]
        (dotimes [d n]
          (aset out d
                (loop [b 0 sum 0.0]
                  (if (= b bins)
                    sum
                    (let [i (+ (* d bins) b)
                          off (/ (- (aget level b) (aget levels i)) error)
                          turned (- 1.0 (Math/cos (- (aget phase b) (aget phases i))))]
                      (recur (+ b 1)
                             (+ sum (* (aget share b) weight
                                       (+ (* (aget heard b) turned) (* 0.5 off off))))))))))
        out))))

(defn- normalized [xs]
  (let [sum (double (reduce + xs))]
    (mapv #(/ (double %) sum) xs)))

(defn unsure
  "The belief before anything was heard."
  [opts]
  (let [n (long (:directions (merge defaults opts)))]
    (vec (repeat n (/ 1.0 n)))))

(defn update-belief
  "`belief` after a frame with `cues`, heard with the head turned by `yaw`.
  Without cues only time has passed."
  [belief {:keys [head] :as expected} cues yaw]
  (let [n (count belief)
        forget (double (:forget head))
        prior (mapv #(+ (* (- 1.0 forget) (double %)) (/ forget n)) belief)]
    (if (nil? cues)
      prior
      (let [misfit (vec (misfits expected cues))
            best (double (reduce min misfit))
            fit (normalized (mapv #(Math/exp (- best (double %))) misfit))
            trust (double (:trust head))
            ;; a direction in the frame of the belief, as seen from the head
            step (/ full-turn (double n)) shift (/ (double yaw) step)
            whole (long (Math/floor shift)) part (- shift (double whole))
            seen (fn [d] (+ (* (- 1.0 part) (double (nth fit (mod (- (long d) whole) n))))
                            (* part (double (nth fit (mod (- (long d) whole 1) n))))))]
        (normalized (map-indexed (fn [d p] (* (double p) (+ (* trust (double (seen d))) (/ (- 1.0 trust) n))))
                                 prior))))))

(defn seen-from
  "The belief as seen from a head turned by `yaw`."
  [belief yaw]
  (let [n (count belief) shift (/ (* (double yaw) n) full-turn)
        whole (long (Math/floor shift)) part (- shift (double whole))]
    (mapv (fn [d] (+ (* (- 1.0 part) (double (nth belief (mod (+ (long d) whole) n))))
                     (* part (double (nth belief (mod (+ (long d) whole 1) n))))))
          (range n))))

(defn candidates
  "Where the source may be: the peaks of `belief`, likeliest first, as maps of
  :direction and :probability, that of the peak with all around it nearer to
  it than to others. None while the belief is too even to say."
  [belief]
  (let [n (count belief) around (angles n)
        p (fn [i] (double (nth belief (mod (long i) n))))
        top (double (reduce max belief))
        peaks (filterv #(and (> (p %) (/ 3.0 n)) (>= (p %) (* 0.2 top))
                             (> (p %) (p (dec (long %)))) (>= (p %) (p (inc (long %)))))
                       (range n))
        gap (fn [i j] (Math/abs (wrap (- (double (nth around i)) (double (nth around j))))))
        near (fn [i] (when (seq peaks) (apply min-key #(gap i %) peaks)))
        mass (reduce (fn [m i] (update m (near i) (fnil + 0.0) (p i))) {} (range n))]
    (->> peaks
         (map (fn [i]
                ;; between the steps, by its neighbors
                (let [[a b c] (map p [(dec (long i)) i (inc (long i))])
                      bend (+ (- a (* 2.0 b)) c)
                      off (if (neg? bend) (/ (* 0.5 (- a c)) bend) 0.0)]
                  {:direction (wrap (+ (double (nth around i)) (* off (/ full-turn n))))
                   :probability (get mass i)})))
         (sort-by (juxt (comp - :probability) :direction))
         vec)))

;; --- ears ----------------------------------------------------------------------

(defn check-options
  "`opts` with defaults, or an exception."
  [opts]
  (let [known (keys defaults) head (merge defaults opts)
        bad (fn [k] (throw (ex-info (str "binaural " k " is not valid") {k (get head k)})))]
    (when-let [extra (seq (remove (set known) (keys opts)))]
      (throw (ex-info "unknown binaural options" {:unknown (vec extra) :known (vec known)})))
    (doseq [k known :let [v (get head k)]]
      (when-not (and (number? v) (< 0.0 (double v) Double/POSITIVE_INFINITY)) (bad k)))
    (when-not (and (integer? (:directions head)) (<= 8 (long (:directions head)))) (bad :directions))
    (doseq [k [:trust :forget]] (when (<= 1.0 (double (get head k))) (bad k)))
    head))

(defn heard-delay
  "The delay between the ears, from -1 (left first by the most there can be) to
  1, that fits best with the phases of all low sounds together, as in Jeffress'
  delay lines. Nil without low sounds."
  [{:keys [head]} {:keys [frequency share phase]}]
  (let [most (/ (phase-difference head (/ pi 2.0) 1.0) full-turn)
        low (filterv #(<= (double (first %)) (double (:phase-limit head))) (map vector frequency share phase))
        fit (fn [part]
              (reduce + 0.0 (map (fn [[f s p]] (* (double s) (Math/cos (- (double p) (* full-turn (double f) most (double part))))))
                                 low)))]
    (when (< 0.05 (double (reduce + 0.0 (map second low))))
      (apply max-key fit (map #(/ (double %) 20.0) (range -20 21))))))

(defn band-levels
  "Per group [from to) of the frequencies by how many decibels the right ear is
  louder, or nil where there is next to no sound."
  [{:keys [share level]} groups]
  (mapv (fn [[from to]]
          (let [bins (range from (min (long to) (count share)))
                power (double (reduce + 0.0 (map share bins)))]
            (when (< 0.01 power)
              (/ (double (reduce + 0.0 (map #(* (double (share %)) (double (level %))) bins))) power))))
        groups))

(defn start
  "Ears that heard nothing yet."
  [{:keys [head]}]
  {:belief (unsure head) :yaw 0.0 :pending [] :before-turn 0})

(defn listen
  "Take in left and right `samples` in turn, heard with the head turned by
  `yaw`. The belief is updated with every frame of `size` that is complete, and
  goes on every `hop`. A frame that reaches back to before a turn of the head
  is left out, since it was heard from two sides. Returns the ears, with the
  last :cues if there were any."
  [ears expected samples yaw {:keys [size hop sample-rate quiet]}]
  (let [size (long size) hop (long hop) held (quot (count (:pending ears)) 2)]
    (loop [belief (:belief ears) pending (into (:pending ears) samples) heard nil
           before (if (= (double yaw) (double (:yaw ears))) (long (:before-turn ears)) held)]
      (if (< (count pending) (* 2 size))
        {:belief belief :yaw (double yaw) :pending pending :before-turn before :cues heard}
        (let [frame (double-array (subvec pending 0 (* 2 size)))
              loud (Math/sqrt (/ (double (areduce frame i s 0.0 (+ s (* (aget frame i) (aget frame i))))) (* 2.0 size)))
              found (when (and (< (double quiet) loud) (zero? before)) (cues frame sample-rate))]
          (recur (update-belief belief expected found yaw)
                 (subvec pending (* 2 hop)) (or found heard) (max 0 (- before hop))))))))
