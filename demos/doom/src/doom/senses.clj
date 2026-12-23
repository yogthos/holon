(ns doom.senses
  "Doom as raw senses for the generic runtime: sight, hearing, touch and the
  state of the body. Nothing here says what is seen or heard, or what to do
  about it. `sidecar/doom_senses.py` has the simulator side.

  - :sight   the picture, as numbers
  - :ears    what the two ears hear, and how far the head is turned by its own
             turning since the episode began. That is felt, not a compass
  - :skin    pain, by how much health was lost in the last step
  Health is a need. Kills and rewards go under :score of the environment, which
  the runtime does not read."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [doom.env :as denv]
            [holon.sensory.audio :as audio]
            [holon.sensory.visual :as visual]))

(def ^:private sidecar
  (let [places ["sidecar/doom_senses.py" "demos/doom/sidecar/doom_senses.py"]]
    (or (first (filter #(.exists (io/file %)) places)) (first places))))

(defn- ask! [{:keys [process]} message]
  (let [{:keys [writer reader]} process]
    (.println ^java.io.PrintWriter writer (json/write-str message))
    (.flush ^java.io.PrintWriter writer)
    (or (some-> (.readLine ^java.io.BufferedReader reader) (json/read-str :key-fn keyword))
        (throw (ex-info "the Doom sidecar stopped" {:message message})))))

(defn open!
  "Start a simulator. `opts`: :scenario, :seed, :skip (tics per step), :grey."
  [{:keys [scenario seed skip grey] :or {skip 4 grey false} :as opts}]
  (let [body {:process (denv/start-process {:sidecar sidecar :python (denv/python-bin opts)})}]
    (merge body (ask! body {:cmd "open" :scenario scenario :seed seed :skip skip :grey grey}))))

(defn close! [body] (ask! body {:cmd "close"}) nil)

(def ^:private shades (mapv #(/ (double %) 255.0) (range 256)))

(defn picture
  "Numbers in [0,1] from two hexadecimal digits each."
  [^String text]
  (let [bytes (.getBytes text "ISO-8859-1") n (quot (.length text) 2)
        digit (fn [i] (let [c (long (aget ^bytes bytes (long i)))] (if (< c 58) (- c 48) (- c 87))))]
    (loop [i 0 out (transient [])]
      (if (< i n)
        (recur (inc i) (conj! out (nth shades (+ (* 16 (long (digit (* 2 i)))) (long (digit (inc (* 2 i))))))))
        (persistent! out)))))

(defn pain
  "0 to 2 for health lost, as a share of all of it."
  [lost]
  (cond (<= (double lost) 0.0) 0 (< (double lost) 0.1) 1 :else 2))

(defn sensed
  "What is felt now, after `before`, which is nil when an episode begins."
  [{:keys [picture sound turned health]} before]
  (let [health (/ (double health) 100.0)
        yaw (+ (double (:yaw before 0.0)) (double turned))]
    {:health health :yaw yaw
     :inputs {:sight (doom.senses/picture picture)
              :skin (pain (if before (- (double (:health before)) health) 0.0))
              :ears {:samples (mapv #(/ (double %) 32768.0) sound) :yaw yaw :elsewhere? (nil? before)}}}))

(defn adapters
  "One adapter per sense in `senses`. `sight` and `ears` are options of the
  visual and the audio adapter."
  [{:keys [width height channels sample-rate]} {:keys [senses sight ears] :or {senses #{:sight :skin :ears}}}]
  (cond-> []
    (:sight senses)
    (conj {:id :sight :adapter (visual/adapter (merge {:width width :height height :channels channels :grid [8 6]
                                                       :buckets 4 :active-bits 2 :event-threshold 1.0} sight))})
    (:skin senses)
    (conj {:id :skin :adapter {:id :skin :modalities [:touch]
                               :observe (fn [_ level]
                                          {:blocks {:pain {:modality :touch :width 4 :bits [level (inc (long level))]}}})}})
    (:ears senses)
    (conj {:id :ears :adapter (audio/adapter (merge {:channels 2 :bands 4 :sample-rate sample-rate
                                                     :frame-size 256 :hop 256} ears))})))

(defn env-spec
  "The environment of a runtime. Episode n starts from seed `first-seed` + n."
  [body {:keys [senses first-seed] :or {senses #{:sight :skin :ears}}}]
  (let [begin (fn [episode]
                {:episode episode :t 0
                 :now (sensed (:senses (ask! body {:cmd "reset" :seed (+ (long first-seed) (long episode))})) nil)})
        look (fn [{:keys [now]}]
               {:inputs (select-keys (:inputs now) senses) :need-values {:health (:health now)}})]
    {:initial (begin 0)
     :observe look
     :step (fn [{:keys [episode t now]} {:keys [action]}]
             (let [{:keys [senses score done dead]} (ask! body {:cmd "step" :action action})
                   after {:episode episode :t (inc (long t)) :now (sensed senses now)}
                   score (assoc score :steps (inc (long t)) :action action)]
               {:env (assoc (if done (begin (inc (long episode))) after) :score score)
                :terminal? (boolean dead) :truncated? (boolean (and done (not dead)))
                :final-observation (when done (look after))
                :need-values {:health (:health (:now after))}
                :transition {:action action}}))}))
