(ns holon.sensory.binaural-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.rng :as rng]
            [holon.sensory :as sensory]
            [holon.sensory.audio :as audio]
            [holon.sensory.binaural :as binaural]))

(def ^:private pi Math/PI)
(def ^:private rate 16000)
(defn- degrees [r] (/ (* 180.0 (double r)) pi))
(defn- radians [d] (/ (* pi (double d)) 180.0))
(defn- gap [a b] (Math/abs (degrees (binaural/wrap (- (double a) (double b))))))

(defn- noise [seed n]
  (let [r (rng/make-rng seed)] (vec (repeatedly n #(- (* 0.6 (double (rng/next-double! r))) 0.3)))))

(defn- tone [n f] (vec (for [i (range n)] (* 0.4 (Math/sin (/ (* 2.0 pi f i) rate))))))

(defn- ears [opts]
  (sensory/open (audio/adapter (merge {:id :ears :channels 2 :binaural {} :sample-rate rate
                                       :frame-size 256 :hop 128} opts))))

(defn- listen
  "Hear `sound` from `source`, a direction in the room, with the head turned to
  each of `yaws` (degrees) in turn. Returns the last observation."
  [ears sound source yaws]
  (second (reduce (fn [[ears _] yaw]
                    (sensory/observe ears {:samples (binaural/hear sound rate (radians (- source yaw)) {})
                                           :yaw (radians yaw)}))
                  [ears nil] yaws)))

(defn- sources [obs] (get-in obs [:metadata :sources]))
(defn- best [obs] (degrees (:direction (first (sources obs)))))
(defn- bits [obs id] (vec (sensory/block-sdr obs id)))

(deftest the-head
  (let [head binaural/defaults side (/ pi 2.0)]
    (is (< (Math/abs (double (binaural/time-difference head 0.0))) 1e-12))
    (is (< 6.0e-4 (binaural/time-difference head side) 7.0e-4) "as measured on people")
    (is (< (binaural/time-difference head (- side)) -6.0e-4))
    (testing "the shadow is one for high sounds"
      (is (< (binaural/level-difference head side 200.0) 3.0))
      (is (< 10.0 (binaural/level-difference head side 6000.0))))
    (testing "ahead and behind are the same to a still head"
      (doseq [d [0.2 0.7 1.3]]
        (is (< (Math/abs (- (binaural/time-difference head d) (binaural/time-difference head (- pi d)))) 1e-12))
        (is (< (Math/abs (- (binaural/level-difference head d 3000.0)
                            (binaural/level-difference head (- pi d) 3000.0))) 1e-9))))))

(deftest cues-of-what-is-heard-are-as-expected
  (let [{:keys [frequency phase level share]}
        (binaural/cues (double-array (drop 512 (binaural/hear (tone 1024 500.0) rate (radians 60) {}))) rate)
        b (first (apply max-key second (map-indexed vector share)))
        head binaural/defaults]
    (is (= 500.0 (nth frequency b)))
    (is (< (Math/abs (- (nth phase b) (binaural/phase-difference head (radians 60) 500.0))) 0.05))
    (is (< (Math/abs (- (nth level b) (binaural/level-difference head (radians 60) 500.0))) 0.5))))

(deftest a-still-head-tells-left-from-right-but-not-front-from-back
  (doseq [source [-60 -25 40 150]]
    (let [found (sources (listen (ears {}) (noise 3 2048) source [0]))
          mirror (- 180 source)]
      (is (= 2 (count found)) (str source found))
      (is (every? #(< 0.3 (:probability %) 0.7) found) (str source found))
      (is (some #(< (gap (:direction %) (radians source)) 6.0) found) (str source found))
      (is (some #(< (gap (:direction %) (radians mirror)) 6.0) found) (str source found)))))

(deftest turning-the-head-tells-them-apart
  (doseq [source [-150 -90 -60 0 25 40 110 150 180] turn [-30 30]]
    (let [obs (listen (ears {}) (noise 5 2048) source [0 turn])]
      (is (< (gap (:direction (first (sources obs))) (radians source)) 6.0) (str source " " turn (sources obs)))
      (is (< 0.8 (get-in obs [:scalars :source-certainty])) (str source " " turn (sources obs)))))
  (testing "but only if the turn is known of"
    (let [heard (fn [yaw] (binaural/hear (noise 5 2048) rate (radians (- 40 yaw)) {}))
          [e _] (sensory/observe (ears {}) (heard 0))
          [_ obs] (sensory/observe e (heard 30))]
      (is (> 0.7 (get-in obs [:scalars :source-certainty]))))))

(deftest the-source-stays-and-its-bearing-moves
  (let [obs (listen (ears {}) (noise 7 2048) 50 [0 20 45])]
    (is (< (gap (get-in obs [:scalars :source-direction]) (radians 50)) 6.0))
    (is (< (gap (get-in obs [:scalars :source-bearing]) (radians 5)) 6.0))
    (is (seq (bits obs :direction)))
    (is (not= (bits obs :direction) (bits obs :bearing)))))

(deftest low-and-high-sounds
  (testing "a low tone, by phase alone"
    (is (< (gap (radians (best (listen (ears {}) (tone 2048 500.0) 40 [0 30]))) (radians 40)) 10.0)))
  (testing "a high tone, by the shadow alone"
    (is (< (gap (radians (best (listen (ears {}) (tone 2048 4000.0) 40 [0 30]))) (radians 40)) 15.0))))

(deftest a-source-that-moves-is-followed
  (let [[e _] (reduce (fn [[e _] [source yaw]]
                        (sensory/observe e {:samples (binaural/hear (noise 9 4096) rate (radians (- source yaw)) {})
                                            :yaw (radians yaw)}))
                      [(ears {}) nil] [[-60 0] [-60 25] [70 0] [70 25]])
        [_ obs] (sensory/observe e {:samples (binaural/hear (noise 11 4096) rate (radians 70) {}) :yaw 0.0})]
    (is (< (gap (radians (best obs)) (radians 70)) 6.0) (str (sources obs)))))

(deftest somewhere-else-other-sources
  (let [heard (fn [source yaw] {:samples (binaural/hear (noise 5 2048) rate (radians (- source yaw)) {}) :yaw (radians yaw)})
        [e _] (sensory/observe (ears {}) (heard 40 0))
        [e known] (sensory/observe e (heard 40 30))
        probability (fn [input] (get-in (second (sensory/observe e input)) [:scalars :source-certainty]))]
    (is (< 0.9 (get-in known [:scalars :source-certainty])))
    (is (< 0.9 (probability (heard 40 0))) "still known when the head turns back")
    (is (> 0.6 (probability (assoc (heard 40 0) :elsewhere? true))))))

(deftest silence-tells-nothing
  (let [obs (listen (ears {}) (vec (repeat 1024 0.0)) 40 [0 30])]
    (is (empty? (sources obs)))
    (is (= 0.0 (get-in obs [:scalars :source-certainty])))
    (doseq [id [:direction :bearing :time-difference :level-difference]] (is (empty? (bits obs id)) (str id)))))

(deftest what-was-heard-before-a-turn-is-not-taken-for-what-is-heard-after
  ;; chunks shorter than a frame, so that frames reach over the turn
  (let [sound (noise 13 300)
        obs (listen (ears {}) sound 90 [0 0 0 0 80 80 80 80 0 0 0 0])]
    (is (< (gap (radians (best obs)) (radians 90)) 8.0) (str (sources obs)))))

(deftest ears-that-differ-only-in-loudness
  ;; as in many games: no delay, and all pitches softer by as much
  (doseq [side [-70 -50 -30 30 50 70]
          :let [at (Math/sin (radians side))
                sound (vec (mapcat (fn [x] [(* (double x) (Math/sqrt (* 0.5 (- 1.0 at))))
                                            (* (double x) (Math/sqrt (* 0.5 (+ 1.0 at))))])
                                   (noise 3 1024)))
                heard (get-in (second (sensory/observe (ears {}) {:samples sound :yaw 0.0}))
                              [:scalars :source-direction])]]
    (is (and heard (pos? (* at (Math/sin (double heard))))) (str "the right side for " side))))

(deftest blocks-and-options
  (let [spec (audio/adapter {:channels 2 :binaural {:directions 36} :frame-size 256 :hop 128 :bands 6 :buckets 8})
        widths (get-in spec [:describe :blocks])
        [_ obs] (sensory/observe (sensory/open spec) (binaural/hear (noise 1 1024) rate 1.0 {}))
        [_ waiting] (sensory/observe (sensory/open spec) [0.1 0.1])]
    (is (= widths (update-vals (:blocks obs) :width) (update-vals (:blocks waiting) :width)))
    (is (= 36 (:direction widths) (:bearing widths)))
    (is (seq (bits obs :time-difference)))
    (is (seq (bits obs :level-difference))))
  (testing "off unless asked for, and mono sound as before"
    (let [stereo (binaural/hear (noise 1 1024) rate 1.0 {})
          plain (second (sensory/observe (ears {:binaural nil}) stereo))
          both (second (sensory/observe (ears {}) stereo))]
      (is (= #{:energy :bands :onset} (set (keys (:blocks plain)))))
      (doseq [id [:energy :bands :onset]] (is (= (bits plain id) (bits both id)) (str id)))))
  (is (thrown? Exception (audio/adapter {:channels 1 :binaural {}})))
  (is (thrown? Exception (audio/adapter {:channels 2 :binaural {:directions 2}})))
  (is (thrown? Exception (audio/adapter {:channels 2 :binaural {:head-radius 0}})))
  (is (thrown? Exception (sensory/observe (ears {}) {:samples [0.0 0.0] :yaw Double/NaN}))))
