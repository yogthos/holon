(ns holon.bench.sensory
  "Synthetic performance benchmark for domain-generic sensory adapters:
  tiled visual frames, framed audio windows and network sample/event streams."
  (:require [holon.sensory :as sensory]
            [holon.sensory.audio :as audio]
            [holon.sensory.binaural :as binaural]
            [holon.sensory.network :as network]
            [holon.sensory.visual :as visual]))

(defn- elapsed-ms ^double [t0]
  (/ (double (- (System/nanoTime) (long t0))) 1e6))

(defn- frame-data [width height frames]
  (vec (for [f (range frames) i (range (* width height))]
         (double (/ (mod (+ i (* 7 f)) 17) 16.0)))))

(defn- tone-frame [n f sr]
  (vec (for [i (range n)]
         (* 0.6 (Math/sin (/ (* 2.0 3.141592653589793 (double f) (double i))
                             (double sr)))))))

(defn- bench-visual [frames features]
  (let [w 160 h 120
        spec (visual/adapter {:id :cam :width w :height h :grid [16 12]
                              :buckets 8 :features features})
        inst (sensory/open spec)
        inputs (vec (for [f (range frames)]
                      {:data (frame-data w h 1) :width w :height h}))
        t0 (System/nanoTime)]
    (reduce (fn [i inp] (first (sensory/observe i inp))) inst inputs)
    {:frames frames :pixels-per-frame (* w h)
     :ms (elapsed-ms t0)}))

(defn- bench-audio [frames]
  (let [n 64
        spec (audio/adapter {:id :mic :frame-size n :hop 32 :bands 8})
        inst (sensory/open spec)
        tone (tone-frame n 440.0 16000.0)
        t0 (System/nanoTime)]
    (reduce (fn [i _] (first (sensory/observe i tone))) inst (range frames))
    {:frames frames :samples-per-frame n :ms (elapsed-ms t0)}))

(defn- bench-ears [frames]
  (let [n 256
        spec (audio/adapter {:id :ears :channels 2 :binaural {} :frame-size n :hop n})
        sound (binaural/hear (tone-frame n 440.0 16000.0) 16000 0.7 {})
        inst (sensory/open spec)
        t0 (System/nanoTime)]
    (reduce (fn [i _] (first (sensory/observe i sound))) inst (range frames))
    {:frames frames :samples-per-frame (* 2 n) :ms (elapsed-ms t0)}))

(defn- bench-network [windows]
  (let [signal (sensory/open (network/sample-adapter {:id :sig :buckets 8}))
        events (sensory/open (network/event-adapter {:id :flows :buckets 8
                                                     :classes [:open :close]}))
        t0 (System/nanoTime)]
    (dotimes [i windows]
      (sensory/observe signal [(mod i 10) (mod (* i 3) 10)])
      (sensory/observe events [{:time (double i) :bytes (mod (* i 17) 100)
                                :kind (if (even? i) :open :close)}]))
    {:windows windows :ms (elapsed-ms t0)}))

(defn run
  "Run synthetic sensory benchmarks and return per-modality timing metrics."
  ([] (run {:visual-frames 30 :audio-frames 100 :network-windows 200}))
  ([{:keys [visual-frames audio-frames network-windows]
     :or {visual-frames 30 audio-frames 100 network-windows 200}}]
   {:visual (bench-visual visual-frames #{})
    :visual-structure (bench-visual visual-frames #{:wavelet :edges :salient})
    :audio (bench-audio audio-frames)
    :ears (bench-ears audio-frames)
    :network (bench-network network-windows)}))

(defn -main [& _]
  (prn (run)))
