(ns holon.sensorimotor.only-what-is-sensed-test
  "What an agent learns is only what it sensed. What it filled in for a bad look, and what
  it recalled, tell it what to do and nothing else."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [holon.agent.episodic :as episodic]
            [holon.agent.features :as features]
            [holon.agent.fill-in :as fill-in]
            [holon.agent.working-context :as working-context]
            [holon.bench.learning :as learning]
            [holon.columns.temporal-memory :as tm]
            [holon.sensorimotor.runtime :as rt]
            [holon.sensory :as sensory]
            [holon.store :as store]))

(def ^:private worlds
  "Places that come one after the other again and again, whatever the agent does. At those
  that are :asked, {place action}, that action feeds it. At the steps in :spoiled it sees
  badly, each time in another way."
  {"rooms" {:places [:porch :kitchen :stairs :cellar] :asked {:kitchen 0 :stairs 1}
            :spoiled (set (range 27 120 7))}
   ;; doubled again and again, where 9 is 0. At 2 and at 8 it is asked whether that is less
   ;; than 5
   "algebra" {:places [1 2 4 8 7 5] :asked {2 1, 8 0} :spoiled (set (range 25 120 5))}})

(defn- place [{:keys [places]} step] (nth places (mod step (count places))))

(defn- env
  "`world` as the environment of a runtime. The agent is hungry again at each place. If
  there is an atom :went, that gets [:looks step] and [:acts step] when it does so."
  [{:keys [places asked spoiled went] :or {went (atom [])} :as world}]
  (let [pictures (zipmap places (map #'learning/picture (range)))]
    {:initial 0
     :observe (fn [step]
                (swap! went conj [:looks step])
                {:inputs {:frame (cond-> (pictures (place world step))
                                   (spoiled step) (#'learning/spoil (+ (mod step 4) (* 148 step))))}
                 :need-values {:energy learning/hungry}})
     :step (fn [step {:keys [action]}]
             (swap! went conj [:acts step])
             {:env (inc step) :transition {:action action}
              :need-values {:energy (if (= action (asked (place world step))) learning/fed learning/hungry)}})}))

(defn- shown-the-way
  "What the agent is told to do: at first the same all the way round, and the other the next
  time, then what is asked."
  [{:keys [places asked] :as world}]
  (fn [step]
    (if (< step 24)
      (mod (quot step (count places)) 2)
      (asked (place world step) 0))))

(defn- bench-agent [options] (#'learning/agent-opts {:actions 2} 3 options))

(defn- lived
  "The `agent` of the bench after each of `n` steps in `world`. It does what `acts` tells
  for the step, if that is anything."
  [agent world acts n]
  (let [led (fn [decide]
              (fn [ctx]
                (let [act (acts (:step ctx))]
                  (cond-> (decide ctx) act (assoc :action act :action-vector [act])))))
        start (-> (assoc agent :env (env world))
                  rt/make-runtime
                  (update-in [::rt/collaborators :decision] led))]
    (vec (take n (rest (iterate rt/step start))))))

(defn- noting
  "What `f` gives if it notes in it, at the end of a vector, at which steps something was
  filled in. If `spared?`, a bad look is noticed all the same, but nothing filled in."
  [spared? f]
  (let [perceive fill-in/perceive steps (atom 0) filled (atom [])]
    (with-redefs [fill-in/perceive
                  (fn [state {:keys [learn?] :as sensed}]
                    (let [[state' {:keys [filled?]} :as out] (perceive state sensed)]
                      (when learn? (when filled? (swap! filled conj @steps)) (swap! steps inc))
                      (if spared? [state' (assoc (select-keys sensed [:features :columns]) :filled? false)] out)))]
      [(f) @filled])))

(defn- content
  "`x` with what is in its arrays and references, so that it can be compared."
  [x]
  (walk/prewalk #(cond (and (some? %) (.isArray (class %))) (vec %)
                       (instance? clojure.lang.IDeref %) (deref %)
                       :else %)
                x))

(defn- known
  "All that the agent knows and is busy with. Of what it decided that is what it keeps of
  the actions, and how far its chance has got."
  [agent]
  (-> (rt/snapshot agent)
      (dissoc ::rt/config ::rt/collaborators :telemetry :retrieval)
      (update :decision select-keys [:head :action-rng-state])
      (update :working-context dissoc :latencies-ms)
      content
      (assoc :episodes (some-> (get-in agent [::rt/config :config :episodic-store]) (store/query-episodes {})))))

(defn- shown
  "What there is to sense in the first `n` steps in `world`, as the map is given it."
  [world n]
  (let [{:keys [adapters feature-space]} (bench-agent {})]
    (for [step (range n)
          :let [{:keys [inputs]} ((:observe (env world)) step)
                [_ seen] (sensory/pipeline-observe (sensory/make-pipeline adapters) inputs)]]
      (vec (features/lasting feature-space (sensory/observation->features seen feature-space))))))

(deftest what-is-filled-in-is-not-learned
  (doseq [[domain world] worlds]
    (testing domain
      (let [;; it can learn in all ways there are, and leaves something to chance
            agent (update (bench-agent {:frames? true}) :config merge
                          {:credit {} :curiosity {} :consolidation {:enabled? true}
                           :combine {:selection-mode :sample}})
            after (fn [spared?]
                    (let [agent (assoc-in agent [:config :episodic-store] (episodic/memory-episodic-store))]
                      (noting spared? #(let [agents (lived agent world (shown-the-way world) 100)]
                                         [(known (peek agents))
                                          (mapv #(content (select-keys (:decision %) [:head :action-rng-state])) agents)]))))
            [[learned decided] filled] (after false)
            [[from-what-was-seen decided-by-that]] (after true)]
        (is (<= 3 (count filled)))
        (is (= [] (for [[step there [_ look]] (map vector (range) (shown world 100) (get-in learned [:frame-tracker :log]))
                        :when (not= there (vec look))]
                    step))
            "what is learned of a bad look is what was seen")
        (is (= [] (remove #(= (decided %) (decided-by-that %)) filled)))
        (is (= #{} (set (remove #(= (learned %) (from-what-was-seen %)) (keys learned)))))))))

(deftest what-is-filled-in-tells-what-to-do
  (doseq [[domain {:keys [asked spoiled] :as world}] worlds]
    (testing domain
      (let [asked-at (comp asked (partial place world))
            went (atom [])
            [agents filled] (noting false
                                    (fn [] (lived (bench-agent {}) (assoc world :went went)
                                                  #(when-not (spoiled %) ((shown-the-way world) %)) 120)))
            ;; when it knows what is right there
            filled (filter #(and (<= 60 %) (asked-at %)) filled)]
        (is (= #{0 1} (set (map asked-at filled))))
        (doseq [told [[:action] [:selection :chosen]]]
          (is (= (map asked-at filled) (map #(get-in (:decision (agents %)) told) filled))))
        ;; it has a look when it is made
        (is (= (for [step (range 120) what [:looks :acts]] [what step]) (rest @went)))))))

(deftest what-is-filled-in-is-decided-by-what-was-known-before-the-look
  (doseq [[domain {:keys [spoiled] :as world}] worlds]
    (testing domain
      (let [seen (atom {})
            step rt/step
            ;; the pooler as a step finds it: that of the agent, and that of its copy
            agent (bench-agent {})
            [_ filled]
            (with-redefs [rt/step (fn [runtime]
                                    (when (<= 50 (:step runtime))
                                      (swap! seen update (:step runtime) (fnil conj []) (content (:spatial-pooler runtime))))
                                    (step runtime))]
              (noting false #(lived agent world (shown-the-way world) 76)))]
        (is (<= 2 (count filled)))
        (is (= [] (remove #(let [[own copy] (@seen %)] (and copy (= own copy))) filled)))))))

(deftest what-was-chosen-but-not-done-is-not-learned
  (doseq [[domain {:keys [spoiled] :as world}] worlds]
    (testing domain
      (let [agent (update (bench-agent {}) :config merge {:consolidation {:enabled? true}})
            ;; only at the bad looks it does what it likes
            [agents filled] (noting false #(lived agent world (fn [step] (when-not (spoiled step) ((shown-the-way world) step))) 120))
            saved (mapcat #(or (:steps %) [%]) (get-in (peek agents) [:consolidation :pending]))
            choices (into {} (for [{:keys [tick action target-probs]} saved :when (seq target-probs)]
                               [tick [(target-probs action) (apply max (vals target-probs))]]))]
        (is (= 120 (count saved)))
        (is (= {} (into {} (remove (fn [[_ [done likeliest]]] (= done likeliest))) choices)))
        (is (= [] (remove choices (remove (set filled) (filter spoiled (range 120))))) "what it did choose is saved")))))

(deftest what-is-recalled-is-not-learned
  (doseq [[domain world] worlds]
    (testing domain
      (let [;; it is curious about what is uncertain, saves often and makes a habit of
            ;; whatever it chose with some success
            agent (update (bench-agent {:frames? true}) :config merge
                          {:credit {} :curiosity {:uncertainty-weight 1.0}
                           :consolidation {:enabled? true :min-interval 1 :idle-interval 10}
                           :habitual-distill-min-confidence 0.0 :habitual-distill-min-margin 0.0
                           :habitual-distill-max-uncertainty 1.0})
            reminded (assoc-in agent [:config :episodic-store] (episodic/memory-episodic-store))
            [reminded alone] (for [agent [reminded agent]] (lived agent world (shown-the-way world) 60))
            believes #(get-in % [:inference :last-decision :state-belief])
            learned #(-> (known (peek %))
                         ;; what it recalls and which run of that memory this is
                         (dissoc :working-context :episodes :named-by :memory-offset)
                         ;; and what it thought of the actions, which nothing reads
                         (update :decision dissoc :head)
                         (update :inference dissoc :last-decision))
            [as-reminded as-alone] (map learned [reminded alone])]
        (is (not= (map believes alone) (map believes reminded)))
        (is (seq (get-in as-alone [:habitual :choice-weights])))
        (is (= #{} (set (remove #(= (as-alone %) (as-reminded %)) (keys as-reminded)))))))))

(deftest what-is-recalled-teaches-the-sequence-memory-nothing
  (doseq [[domain world] worlds]
    (testing domain
      (let [;; its sequence memory is told what it is after, where it is and what it recalls
            agent (-> (bench-agent {})
                      (update-in [:initial :htm] #(tm/sequence-memory (assoc (:params %) :apical-input-size 512)))
                      (update :config merge {:hierarchy {:enabled? true} :consolidation {:enabled? true}}))
            rebuild working-context/rebuild-overlay
            after (fn [bits]
                    (with-redefs [working-context/rebuild-overlay (comp #(update % :recall-bits bits) rebuild)]
                      (peek (lived (assoc-in agent [:config :episodic-store] (episodic/memory-episodic-store))
                                   world (shown-the-way world) 40))))
            [told not-told] (map after [identity (constantly [])])
            [learned expected] (map #(dissoc (known %) :working-context) [told not-told])]
        (is (seq (get-in told [:working-context :recall-bits])))
        (is (= #{} (set (remove #(= (learned %) (expected %)) (keys learned)))))))))

(deftest episodes-of-another-outcome-schema-are-refused
  (doseq [[domain world] worlds]
    (testing domain
      (let [agent (bench-agent {})
            written (episodic/memory-episodic-store)
            living-with (fn [episodes]
                          (let [store (episodic/memory-episodic-store)]
                            (store/append-episodes! store episodes)
                            (lived (assoc-in agent [:config :episodic-store] store) world (shown-the-way world) 20)))
            _ (lived (assoc-in agent [:config :episodic-store] written) world (shown-the-way world) 40)
            episodes (map #(dissoc % :ep-id) (store/query-episodes written {}))]
        ;; written by one that has one more need
        (is (some #(seq (get-in % [:working-context :overlays :outcomes]))
                  (living-with (map #(assoc-in % [:outcome :need/warmth] 1) episodes))))
        ;; and by one that tells more ways apart in which a need changes
        (is (thrown-with-msg? Exception #"another outcome schema"
                              (living-with (map #(assoc-in % [:outcome :need/energy] 3) episodes))))))))
