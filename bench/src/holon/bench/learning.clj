(ns holon.bench.learning
  "Does the agent learn anything? Small worlds with no domain knowledge, an
  empty model and no state IDs: the agent gets a picture, one need and some
  actions, and has to work out the rest.

  Each seed is a new world: which picture means what, and which action does
  what, are shuffled. The agent trains on some episodes, is frozen, and is
  scored on episodes it has not seen. It is compared with the same agent
  frozen before training and with random choice.

  - :cue       one picture, one choice. Needs perception and outcomes.
  - :corridor  walk to the food from anywhere. Needs transitions.
  - :memory    the first picture decides which way to turn later, after
               pictures that are always the same. Needs sequence memory.
  - :murky     the same, with one view in four spoiled. Needs what is
               predicted to stand in for what is seen badly.
  - :feel      a small second sense decides, sight means nothing.
  - :things    a small striped thing lies somewhere, and the way its stripes
               run decides. Needs sight of what is inside a tile.
  - :sounds    a sound comes from ahead or behind, on one side. Its place is
               all that counts, and only turning the head tells it.
  - :rooms     food is always at one place in the next room. Most places look
               like others, and the agent is put somewhere without being told
               where. Needs a map (`:frames? true`).
  - :shut-door the same, but the door between the rooms is shut, and one of
               the actions opens it. Needs to know what an action changes.

  Runner: jolt -A:bench -m holon.bench.learning [seeds] [train] [test] [world].
  Prints one EDN map."
  (:require [holon.agent.features :as features]
            [holon.agent.goals :as goals]
            [holon.agent.habitual :as habitual]
            [holon.columns.models :as models]
            [holon.columns.sensory-regions :as regions]
            [holon.columns.spatial-pooler :as sp]
            [holon.columns.temporal-memory :as tm]
            [holon.region.belief :as belief]
            [holon.region.calibration :as calibration]
            [holon.region.decision :as region-decision]
            [holon.region.state :as rst]
            [holon.agent.grounding :as grounding]
            [holon.rng :as rng]
            [holon.scope.runtime :as srt]
            [holon.sensorimotor :as sm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensory :as sensory]
            [holon.sensory.audio :as audio]
            [holon.sensory.binaural :as binaural]
            [holon.sensory.visual :as visual]))

(def needs
  [{:id :energy :setpoint 1.0 :range [0.9 1.0] :weight 1.0 :exponent 2.0}])

(def hungry 0.5)
(def fed 1.0)
(def starved 0.1)
(def model-states 32)
(def columns 1024)
(def active-columns 40)
(def context-threshold
  "Cells that must match for the sequence memory to recognize a context. Close
  to all of them, because similar pictures share most of their columns."
  36)

;; --- worlds ------------------------------------------------------------------

(defn- shuffled [seed n]
  (let [r (rng/make-rng (long seed))]
    (vec (sort-by (fn [_] (rng/next-long! r)) (range n)))))

(defn- draw [seed episode n]
  (let [r (rng/make-rng (+ (* 7919 (long seed)) (long episode)))]
    (dotimes [_ 3] (rng/next-long! r))
    (mod (bit-and (rng/next-long! r) 0x7fffffff) (long n))))

(defn- cue-world [act]
  {:actions 2 :max-steps 1
   :start (fn [n] (mod n 2))
   :picture identity
   :move (fn [cue a]
           {:state cue :ended? true
            :energy (if (= cue (act a)) fed starved)})})

(defn- corridor-world [act]
  {:actions 2 :max-steps 8
   :start (fn [n] (mod n 4))
   :picture identity
   :move (fn [cell a]
           (let [cell (max 0 (min 4 (+ cell (if (zero? (act a)) -1 1))))]
             {:state cell :ended? (= 4 cell)
              :energy (if (= 4 cell) fed hungry)}))})

(defn- memory-world [act]
  {:actions 2 :max-steps 4
   :start (fn [n] {:cue (mod n 2) :at 0})
   :picture (fn [{:keys [cue at]}] (if (zero? at) cue (inc at)))
   :move (fn [{:keys [cue at] :as state} a]
           (if (< at 2)
             {:state (assoc state :at (inc at)) :ended? false :energy hungry}
             {:state state :ended? true
              :energy (if (= cue (act a)) fed starved)}))})

(defn- feel-world
  "Sight shows any picture. Only a small second sense tells what to do."
  [act]
  {:actions 2 :max-steps 1
   :start (fn [n] {:cue (mod n 2) :view (mod (quot n 2) 8)})
   ;; views that no training episode has
   :start-unseen (fn [n] {:cue (mod n 2) :view (+ 8 (mod (quot n 2) 8))})
   :picture :view
   :feel :cue
   :move (fn [{:keys [cue] :as state} a]
           {:state state :ended? true
            :energy (if (= cue (act a)) fed starved)})})

(defn- murky-world
  "The memory world, but a view is often spoiled in some way after the first."
  [act]
  (assoc (memory-world act)
         :spoiled? (fn [{:keys [at]} roll] (and (pos? (long at)) (< (long roll) 64)))))

(defn- both-world
  "Two of the four combinations of picture and touch need the other action, so
  neither sense tells anything alone."
  [act]
  {:actions 2 :max-steps 1
   :start (fn [n] {:cue (mod n 2) :view (mod (quot n 2) 2)})
   :picture :view
   :feel :cue
   :move (fn [{:keys [cue view] :as state} a]
           {:state state :ended? true
            :energy (if (= (bit-xor cue view) (act a)) fed starved)})})

(defn- striped-thing
  "A 24x24 picture of a thing with upright (`way` 0) or lying stripes in one
  of four places. Both ways are equally bright and rich in contrast."
  [{:keys [way place light]}]
  (let [left (+ 2 (* 12 (rem place 2))) top (+ 2 (* 12 (quot place 2)))]
    (vec (for [y (range 24) x (range 24)]
           (let [dx (- x left) dy (- y top)]
             (if (and (< -1 dx 8) (< -1 dy 8))
               (+ light (if (even? (quot (if (zero? way) dx dy) 2)) 0.15 -0.15))
               light))))))

(defn- things-world [act]
  (let [begin (fn [lights] (fn [n] {:way (mod n 2) :place (mod (quot n 2) 4)
                                    :light (nth lights (mod (quot n 8) (count lights)))}))]
    {:actions 2 :max-steps 1
     :start (begin [0.3 0.5 0.7])
     ;; in light that no training episode has
     :start-unseen (begin [0.4 0.6])
     :sight {:width 24 :height 24 :features #{:wavelet :edges}}
     :frame striped-thing
     :probe (fn [i] (striped-thing {:way (mod i 2) :place (mod (quot i 2) 4) :light 0.5}))
     :move (fn [{:keys [way] :as state} a]
             {:state state :ended? true :energy (if (= way (act a)) fed starved)})}))

(defn- with-idle-touch
  "The same world with a second sense that changes at random."
  [make]
  (fn [act] (assoc (make act) :feel (fn [_ roll] (mod roll 3)))))

(def worlds {:cue cue-world :corridor corridor-world :memory memory-world :feel feel-world
             :murky murky-world :both both-world :things things-world
             :touched-corridor (with-idle-touch corridor-world)
             :touched-memory (with-idle-touch memory-world)})

(def ^:private sound-rate 16000)

(def ^:private heard
  "A moment of noise in both ears, from `source` with the head at `yaw`."
  (memoize (fn [source yaw]
             (let [r (rng/make-rng 5)
                   noise (vec (repeatedly 1024 #(- (* 0.6 (double (rng/next-double! r))) 0.3)))]
               {:samples (binaural/hear noise sound-rate (- source yaw) {}) :yaw yaw}))))

(defn- sounds-world
  "Go to the sound, ahead or behind, or turn the head first. Ahead and behind
  mirror each other, so without a turn both sound the same. What is heard after
  it does not tell alone either: the turn brings a sound ahead on the right
  nearer to the middle, but one on the left further from it."
  [act]
  {:actions 3 :max-steps 4
   :start (fn [n] {:behind (mod n 2) :side (nth [1.0 -1.0] (mod (quot n 2) 2))
                   :aside (nth [0.5 0.8 1.1] (mod (quot n 4) 3)) :yaw 0.0 :new? true})
   :picture (constantly 0)
   :hear (fn [{:keys [behind side aside yaw new?]}]
           (assoc (heard (* (double side) (if (zero? behind) aside (- Math/PI (double aside)))) yaw)
                  :elsewhere? (boolean new?)))
   :move (fn [{:keys [behind] :as state} a]
           (let [a (act a)]
             (if (= 2 a)
               {:state (assoc state :yaw 0.5 :new? false) :ended? false :energy hungry}
               {:state state :ended? true :energy (if (= behind a) fed starved)})))})

(def ^:private directions [[0 1] [0 -1] [1 0] [-1 0]])

(defn- rooms-world
  "Two rooms of 3 by 3 joined by doors, given by their row. Only the food looks
  like nothing else. With doors `:shut`, all else stays as it was."
  [doors seed & {:keys [shut]}]
  (let [act (shuffled (+ 17 (long seed)) 4)
        food [6 (mod (long seed) 3)]
        places (into (sorted-set) (for [x (range 7) y (range 3) :when (or (not= x 3) (doors y))] [x y]))
        open? (reduce disj places (map #(vector 3 %) shut))
        near (filterv #(< (long (first %)) 3) places)
        ;; every look is found at two or three places
        looks (assoc (zipmap places (map #(mod (long %) 8) (shuffled (+ 23 (long seed)) (count places)))) food 8)]
    {:actions 4 :max-steps 20
     :start (fn [n] (nth near (mod n (count near))))
     :picture looks
     :food food
     :move (fn [at a]
             (let [to (mapv + at (directions (act a))) to (if (open? to) to at)]
               {:state to :ended? (= food to) :energy (if (= food to) fed hungry)}))}))

(defn- shut-world
  "The two rooms with one door, that is shut when an episode begins. A fifth
  action opens it, and closes it again, from the places on both sides of it.
  Only from there can it be seen whether it is open. With `:nothing?` the food is in
  the room where the agent starts, and the door is of no use."
  [seed & {:keys [nothing?]}]
  (let [act (shuffled (+ 17 (long seed)) 5)
        door [3 1] beside #{[2 1] [4 1]}
        food (if nothing? [0 (mod (long seed) 3)] [6 (mod (long seed) 3)])
        places (into (sorted-set) (for [x (range 7) y (range 3) :when (or (not= x 3) (= y 1))] [x y]))
        near (filterv #(and (< (long (first %)) 3) (not= food %)) places)
        looks (assoc (zipmap places (map #(mod (long %) 8) (shuffled (+ 23 (long seed)) (count places)))) food 8)]
    {:actions 5 :max-steps 24
     :start (fn [n] {:at (nth near (mod n (count near))) :open? false})
     :picture (fn [{:keys [at open?]}] (if (and open? (beside at)) (if (= [2 1] at) 9 10) (looks at)))
     :food food :opens (first (keep-indexed (fn [i a] (when (= 4 a) i)) act))
     :move (fn [{:keys [at open?]} a]
             (let [a (act a)
                   to (if (= 4 a) at (mapv + at (directions a)))
                   to (if (and (places to) (or open? (not= door to))) to at)
                   open? (if (and (= 4 a) (beside at)) (not open?) open?)]
               {:state {:at to :open? open?} :ended? (= food to) :energy (if (= food to) fed hungry)}))}))

(defn- signpost-world
  "Two rooms shaped like a T, met in turn. A step down from the junction is a
  sign that differs between them, all else on the way looks the same. The food
  is at the end of one arm: another one in each room, or with `:same?` the
  same one in both, so that the sign is of no use. With `:mixed?` the rooms come
  in no order, else in turn, which tells as much as the sign."
  [seed & {:keys [same? mixed?]}]
  (let [act (shuffled (+ 17 (long seed)) 4)
        arm 3
        side (if (even? (long seed)) 1 -1)
        food (fn [room] [(* arm side (if (or same? (= 0 room)) 1 -1)) 0])
        room-places (into [[0 -1]] (for [x (range (- arm) (inc arm))] [x 0]))
        look (zipmap (concat [:sign-0 :sign-1 :empty] (remove #(= arm (abs (long (first %)))) (rest room-places)))
                     (shuffled (+ 23 (long seed)) 8))
        starts (for [p room-places room [0 1] :when (not= p (food room))] [room p])
        any (fn [n] (rng/next-int! (rng/make-rng (+ (* 1000003 (inc (long seed))) (long n))) 2))]
    {:actions 4 :max-steps 20
     :start (fn [n] (if mixed?
                      (let [room (any n) of (filter #(= room (first %)) starts)] (nth of (mod (quot n 2) (count of))))
                      (nth starts (mod n (count starts)))))
     :start-unseen (fn [n] [(if mixed? (any n) (mod n 2)) [0 0]])
     :food food
     :picture (fn [[room p]]
                (cond (= p (food room)) 8
                      (= p [0 -1]) (look (if (= 0 room) :sign-0 :sign-1))
                      (= arm (abs (long (first p)))) (look :empty)
                      :else (look p)))
     :move (fn [[room at] a]
             (let [to (mapv + at (directions (act a))) to (if (some #{to} room-places) to at)]
               {:state [room to] :ended? (= to (food room)) :energy (if (= to (food room)) fed hungry)}))}))

(def seeded-worlds
  "Worlds with a layout of their own. They take long, so `run` leaves them out
  unless they are named."
  {:rooms (partial rooms-world #{1})
   :two-doors (partial rooms-world #{0 2})
   :shut-door shut-world
   :signpost signpost-world
   :sounds (fn [seed] (sounds-world (shuffled (+ 17 (long seed)) 3)))})

(defn- make-world [id seed]
  (if-let [make (get seeded-worlds id)]
    (make seed)
    ((get worlds id) (shuffled (+ 17 (long seed)) 2))))

(defn- picture
  "Sixteen distinct 4x4 pictures: each quarter is dark or bright."
  [i]
  (vec (for [y (range 4) x (range 4)]
         (if (bit-test (long i) (+ (* 2 (quot y 2)) (quot x 2))) 0.85 0.15))))

(defn- spoil
  "One of the four quarters shows something else, in shades no picture has."
  [frame roll]
  (let [quarter (mod roll 4)]
    (vec (map-indexed (fn [i v]
                        (if (= quarter (+ (* 2 (quot i 8)) (quot (mod i 4) 2)))
                          (nth [0.35 0.6] (mod (quot roll (+ 4 (* 2 (mod i 2)) (* 4 (mod (quot i 4) 2)))) 2))
                          v))
                      frame))))

(defn- env-spec [world seed first-episode]
  (let [pictures (shuffled (+ 101 (long seed)) 16)
        start (or (when (pos? (long first-episode)) (:start-unseen world)) (:start world))
        feel (when-let [f (:feel world)]
               (if (keyword? f)
                 (fn [{:keys [state]}] (f state))
                 (fn [{:keys [state episode t]}]
                   (f state (draw (+ 41 (long seed)) (+ (* 16 (long episode)) (long t)) 1024)))))
        begin (fn [episode]
                {:episode episode :t 0 :energy hungry
                 :state (start (draw seed episode 1024))})
        view (fn [{:keys [state episode t]}]
               (let [frame (if-let [f (:frame world)]
                             (f state)
                             (picture (nth pictures ((:picture world) state))))
                     roll (draw (+ 31 (long seed)) (+ (* 16 (long episode)) (long t)) 256)]
                 (if (and (:spoiled? world) ((:spoiled? world) state roll))
                   (spoil frame (draw (+ 37 (long seed)) (+ (* 16 (long episode)) (long t)) 1024))
                   frame)))
        look (fn [{:keys [energy] :as env}]
               {:inputs (cond-> {:frame (view env)}
                          (:feel world) (assoc :skin (feel env))
                          (:hear world) (assoc :ears ((:hear world) (:state env))))
                :need-values {:energy energy}})]
    {:initial (begin first-episode)
     :observe look
     :step (fn [{:keys [episode t] :as env} {:keys [action]}]
             (let [{:keys [state energy ended?]} ((:move world) (:state env) action)
                   cut? (and (not ended?) (>= (inc t) (:max-steps world)))
                   success? (= fed energy)]
               {:env (assoc (if (or ended? cut?)
                              (begin (inc episode))
                              (assoc env :state state :energy energy :t (inc t)))
                            :success? success?)
                :terminal? ended? :truncated? cut?
                :final-observation (when (or ended? cut?) (look (assoc env :state state :energy energy :t (inc t))))
                :need-values {:energy energy}
                :transition {:action action}}))}))

;; --- agent -------------------------------------------------------------------

(defn- adapters [world]
  (cond-> [{:id :frame :adapter (visual/adapter (merge {:width 4 :height 4 :grid [2 2] :buckets 4
                                                        :active-bits 2 :event-threshold 1.0}
                                                       (:sight world)))}]
    (:feel world)
    (conj {:id :skin :adapter {:id :skin :modalities [:touch]
                               :observe (fn [_ level]
                                          {:blocks {:pressure {:modality :touch :width 4
                                                               :bits [level (inc level)]}}})}})
    (:hear world)
    (conj {:id :ears :adapter (audio/adapter {:channels 2 :binaural {:directions 24} :bands 4
                                              :sample-rate sound-rate :frame-size 256 :hop 256})})))

(defn- probe-inputs [world i]
  (cond-> {:frame ((:probe world picture) i)}
    (:feel world) (assoc :skin 0)
    (:hear world) (assoc :ears (heard (* 0.4 (double i)) 0.0))))

(defn- agent-opts [world seed {:keys [predictions? regions? frames?] :or {predictions? true regions? true}}]
  (let [threshold (if predictions? context-threshold (inc (* columns 8)))
        actions (long (:actions world))
        aspace (sm/action-space [{:id :act :actions actions}])
        probe (second (sensory/pipeline-observe
                       (sensory/make-pipeline (adapters world)) (probe-inputs world 0)))
        space (features/make-space (sensory/observation->feature-blocks probe))
        bits (fn [i]
               (vec (sensory/observation->features
                     (second (sensory/pipeline-observe
                              (sensory/make-pipeline (adapters world)) (probe-inputs world i)))
                     space)))
        descriptor (sm/feature-space-descriptor
                    (vec (concat [{:id :htm :width columns :modality :htm}
                                  {:id :region :width 8 :modality :region}]
                                 (goals/drive-block-descriptors needs))))
        outcomes (grounding/make-outcome-schema needs [] {:factored? true
                                                          :threshold 0.05})
        binary {:channel-id :seen :type :binary :K 2 :prior {:alpha 1.0 :beta 1.0}
                :support-bins [{:outcome 0} {:outcome 1}]}]
    {:adapters (adapters world)
     :action-space aspace :feature-space space :descriptor descriptor
     :initial
     (cond->
     {:htm (tm/sequence-memory
            {:column-count columns :cells-per-column 8
             :min-threshold threshold :activation-threshold threshold
             :reduced-basal-threshold threshold
             :sample-size active-columns :initial-permanence 0.5 :connected-permanence 0.6
             :permanence-increment 0.1 :permanence-decrement 0.02
             :basal-predicted-segment-decrement 0.05
             :apical-input-size 0 :action-input-size (:n aspace)
             :seed (+ 42 (long seed))})
      :spatial-pooler
      (let [pooler {:ff-potential-radius 1.0 :ff-init-frac 0.5
                    :proximal {:stimulus-threshold (if (:feel world) 1 2) :learn-threshold 2
                               ;; slow, so the sequence memory can rely
                               ;; on the codes from the first episodes
                               :perm-inc 0.004 :perm-dec 0.001}}]
        (if regions?
          (regions/make-regions space {:columns columns :active active-columns :pooler pooler})
          (sp/make-sp (assoc pooler :column-dimensions [columns] :input-size (:n space)
                             :activation-level (/ (double active-columns) columns)))))
      :scope (srt/make-runtime
              {:n (:n space) :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
              {:channels 1 :decays [0.5 0.93] :forget 0.98
               :level-discount 0.95 :prior-weight 1.0
               :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                       :parent-same 0.05 :parent-cross 0.002
                       :neighbor-same 0.08 :neighbor-cross 0.001}
               :scale-split [0.6 0.4] :max-branching 0.95
               :action-count actions :action-forget 0.9 :action-prior-weight 1.0})
      :regions (rst/make-state
                {:seed (+ 101 (long seed))
                 :initial-columns [{:id :col:0 :atom :a :slice (bits 0)}
                                   {:id :col:1 :atom :b :slice (bits 15)}]
                 :initial-regions [{:id :region:0 :members [:col:0 :col:1]
                                    :channels {:seen binary}}]
                 :action-model (belief/make-action-model
                                {:actions actions :states model-states
                                 :outcome-schema outcomes
                                 :prior 1.0 :forget 0.99})})
      :decision {:head (region-decision/make-head
                        {:option-values (vec (repeat actions 0.0))})
                 :selection nil :efe nil :action nil}
      :habitual (habitual/make-habitual
                 {:actions actions :n-inputs (:n descriptor) :alpha 0.2 :eta 0.2
                  :gamma 0.9 :lambda 0.9 :epsilon 0.0})}
       frames? (assoc :frame-tracker models/nothing))
     :config {:context-split? true :learn? true :needs needs
              :grounding {:max-active model-states :threshold 0.05 :beta 1.0}
              :efe-opts {:horizon 3 :gamma 0.95 :beam-width 8
                         :costs (vec (repeat actions 0.0))}
              :combine {:selection-mode :argmax}}}))

(defn- play
  "Run whole episodes. Returns the runtime and whether each one succeeded."
  [runtime episodes]
  (loop [r runtime left (long episodes) wins []]
    (if (zero? left)
      [r wins]
      (let [r' (rt/step r)
            over? (rt/episode-end? r')]
        (recur r' (if over? (dec left) left)
               (if over? (conj wins (boolean (:success? (:env r')))) wins))))))

(defn- moved-to
  "A frozen copy of the agent in the world of `spec`."
  [agent spec]
  (-> (rt/freeze (rt/restore (rt/snapshot agent)))
      (assoc :env (:initial spec))
      ;; the runtime acts through these, not through what the state came from
      (update-in [::rt/config :env] merge spec)))

(defn- score-on [agent spec tests]
  (second (play (moved-to agent spec) tests)))

(defn- random-play [world spec seed tests]
  (let [r (rng/make-rng (+ 5003 (long seed)))]
    (loop [env (:initial spec) left (long tests) wins []]
      (if (zero? left)
        wins
        (let [action (mod (bit-and (rng/next-long! r) 0x7fffffff)
                          (long (:actions world)))
              res ((:step spec) env {:action action})
              over? (or (:terminal? res) (:truncated? res))]
          (recur (:env res) (if over? (dec left) left)
                 (if over? (conj wins (:success? (:env res))) wins)))))))

(defn- rate [wins]
  (/ (double (count (filter true? wins))) (max 1 (count wins))))

(defn run-seed
  "Success rates of the trained, untrained and random agents in one world."
  [id seed {:keys [train test structure? turns-known?]
            :or {structure? true turns-known? true} :as opts}]
  (let [world (cond-> (make-world id seed)
                (not structure?) (update :sight dissoc :features)
                (not turns-known?) (update :hear #(comp (fn [input] (assoc input :yaw 0.0)) %)))
        unseen (env-spec world seed 1000000)
        start (rt/make-runtime (assoc (agent-opts world seed opts)
                                      :env (env-spec world seed 0)))
        untrained (score-on start unseen test)
        [trained history] (play start train)]
    {:world id :seed seed
     :trained (rate (score-on trained unseen test))
     :untrained (rate untrained)
     :random (rate (random-play world unseen seed (* 10 (long test))))
     :late-training (rate (take-last (max 1 (quot (long train) 4)) history))
     :states (count (get-in trained [:grounding :registry :active]))}))

(defn summarize
  "Mean rates and paired 95% bootstrap intervals over seeds. Learning counts
  as shown only when the trained agent beats both controls clearly."
  [rows]
  (let [mean (fn [k] (/ (reduce + 0.0 (map k rows)) (count rows)))
        gain (fn [k] (calibration/paired-bootstrap
                      (map #(- (double (:trained %)) (double (k %))) rows)))
        [over-untrained over-random] (map gain [:untrained :random])]
    {:seeds (count rows)
     :trained (mean :trained) :untrained (mean :untrained) :random (mean :random)
     :over-untrained (select-keys over-untrained [:mean :lower :upper])
     :over-random (select-keys over-random [:mean :lower :upper])
     :learns? (and (pos? (double (:lower over-untrained)))
                   (pos? (double (:lower over-random))))}))

(defn run
  "Results per world for :seeds, with :train and :test episodes each.
  :predictions? false disables the sequence memory, to show what it adds.
  :regions? false pools all senses together. :structure? false leaves sight
  with the mean and contrast of its tiles. :turns-known? false keeps from the
  ears how far the head is turned. :frames? true gives the agent a
  map of where it is."
  [{:keys [seeds train test only] :as opts}]
  (into (sorted-map)
        (for [id (or (seq only) (keys worlds))]
          (let [rows (mapv #(run-seed id % opts) seeds)]
            [id (assoc (summarize rows) :rows rows)]))))

(defn -main [& [seeds train test world]]
  (let [parse #(if %1 (Long/parseLong %1) %2)]
    (prn (run {:seeds (range (parse seeds 10))
               :train (parse train 120) :test (parse test 20)
               :only (when world [(keyword world)])}))))
