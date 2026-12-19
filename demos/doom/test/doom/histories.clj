(ns doom.histories
  "Paired one-decision replays. Each process owns one frozen player."
  (:require [clojure.data.json :as json]
            [doom.agent :as agent]
            [doom.cues :as cues]
            [doom.env :as denv]
            [doom.exploration :as exploration]
            [doom.exploration-run :as run]
            [holon.agent.env :as env]
            [holon.agent.policy :as policy]
            [holon.rng :as rng]))

(def actions (vec (for [turn (range 3) move (range 2)] [turn move])))
(def index (zipmap actions (range)))

;; The sidecar adds 1000003 * episode_index even for the reset at game end.
;; Cancel that offset locally to request the same layout on each replay.
(defrecord Pinned [base resets spawn latest-raw]
  env/Env
  (reset-env [_]
    (let [i (dec (swap! resets inc))]
      (env/reset-env (assoc-in base [:config :seed] (- spawn (* 1000003 i))))))
  (step-env [_ action] (env/step-env base action)))

(defn features
  "Sparse inputs available before committing the move. No object labels,
  future observations, game score or outcome lookups added by the selector."
  [phi probs prev step width]
  (into (conj (vec phi) width (+ width 1 prev) (+ width 8 (min 9 (quot step 20))))
        (map-indexed (fn [i p] (+ width 18 (* 5 i) (min 4 (int (* 5.0 p)))))
                     (mapcat vec probs))))

(defn story-key [obs]
  (let [h (get-in obs [:scalars :health])
        items (:items obs)]
    [(if (<= h 28) 0 1)
     (cond (:health-center-near items) 0
           (:health-center-mid items) 1
           (= :center (get-in obs [:targets :health-sector])) 2
           :else 3)
     h]))

(defn predict [weights bits]
  (reduce (fn [acc bit] (mapv + acc (nth weights bit)))
          (vec (repeat (count (first weights)) 0.0)) bits))

(defn preference [model bits original]
  (let [values (predict (:weights model) bits)
        best (apply max-key #(nth values %) (range (count values)))]
    (when (> (- (nth values best) (nth values original)) (:threshold model))
      best)))

(defn play [{:keys [scenario base resets saved]} spawn intervention]
  (let [pinned (->Pinned base resets spawn (:latest-raw base))
        e (exploration/instrument pinned :control)
        player (run/frozen (:agent (agent/make-agent e scenario {:seed spawn})) saved)
        current (atom nil)
        choose (:choose intervention)
        initial (if choose
                  (assoc player :feature-fn
                         (fn [a obs & focus]
                           (reset! current obs)
                           (apply (:feature-fn player) a obs focus)))
                  player)
        layout (if (= "health_gathering_supreme.cfg" (:cfg scenario))
                 (vec (sort (map (juxt :name :x :y) (:objects @(:latest-raw base)))))
                 (cues/layout initial))
        trace (atom [])
        changed (atom nil)
        act policy/act!
        ;; Frozen weights make policy traces inert. Always consume the original
        ;; random draw, including at the changed decision.
        act! (fn [p phi rng]
               (let [n (count @trace)
                     ;; Pair all actions on the same future random stream.
                     ;; Start it only after the decision being compared.
                     _ (when (and (:continuation intervention)
                                  (= n (inc (:at intervention))))
                         (rng/set-state! rng (:continuation intervention)))
                     [p2 out] (act p phi rng)
                     old (index (:actions out))
                     bits (features phi (:probs out) (:action (peek @trace) 6) n (:n-inputs p))
                     alt (cond
                           choose (choose n @current old)
                           @changed nil
                           (:weights intervention) (preference intervention bits old)
                           (= n (:at intervention)) (:move intervention))]
                 (when (and (nil? @changed) alt (or (not= old alt) (:continuation intervention)))
                   (reset! changed {:at n :from old :to alt}))
                 (swap! trace conj {:bits bits :action (or alt old)})
                 [p2 (assoc out :actions (nth actions (or alt old)))]))
        observe (fn [n {:keys [obs]}]
                  (swap! trace update n assoc :story (story-key obs)
                         :view (assoc (select-keys obs [:targets :scalars :events])
                                      :items (set (keys (:items obs))))))
        [last-player row] (with-redefs [policy/act! act!]
                            (run/episode (assoc initial :observe-decision! observe)
                                         scenario :control))]
    (when-not (and (= (:steps row) (count @trace)) (run/weights-equal? saved last-player)
                   (zero? (:bonus row)) (zero? (:assisted row)))
      (throw (ex-info "Invalid frozen game" {:spawn spawn})))
    {:layout layout :trace @trace :row (dissoc row :ms) :change @changed}))

(defn verify [a b at]
  (when-not (and (= (:layout a) (:layout b))
                 (= (take at (:trace a)) (take at (:trace b)))
                 (= (dissoc (nth (:trace a) at) :action)
                    (dissoc (nth (:trace b) at) :action))
                 (= at (get-in b [:change :at])))
    (throw (ex-info "Replay diverged before intervention" {:at at}))))

(defn fork [ctx spawn original at]
  (let [moment (nth (:trace original) at)
        outcome (fn [move]
                  (let [game (if (= move (:action moment))
                               original
                               (let [retry (play ctx spawn {:at at :move move})]
                                 (verify original retry at)
                                 retry))]
                    (select-keys (:row game) [:score :pickups :steps])))]
    (assoc (dissoc moment :view) :at at :outcomes (mapv outcome (range (count actions))))))

(defn review [ctx spawn model]
  (let [original (play ctx spawn nil)
        trace (:trace original)
        n (count trace)
        random (mod (mod (* 48271 spawn) 2147483647) n)
        choices (cond-> {:random random}
                  model (assoc :story (first (sort-by #(:story (nth trace %)) (range n)))
                               :learned (apply max-key #(first (predict (:weights model)
                                                                        (:bits (nth trace %))))
                                               (range n))))
        pivots (vec (distinct (vals choices)))]
    {:spawn spawn :layout (:layout original) :steps n
     :choices choices :branches (mapv #(fork ctx spawn original %) pivots)
     :states (when model (mapv #(select-keys % [:bits :action]) trace))}))

(defn evaluate [ctx spawn models]
  (let [original (play ctx spawn nil)]
    {:spawn spawn :layout (:layout original) :base (:row original)
     :variants (into {}
                     (for [[k model] models]
                       (let [game (play ctx spawn model)
                             change (:change game)]
                         (if change
                           (verify original game (:at change))
                           (when-not (= original game)
                             (throw (ex-info "Unchanged replay drifted" {:spawn spawn}))))
                         [k (assoc (:row game) :change change)])))}))

(defn timing-review [ctx spawn at]
  (let [original (play ctx spawn nil)]
    {:spawn spawn :layout (:layout original) :steps (count (:trace original))
     :choices {:timing at} :branches [(fork ctx spawn original at)]}))

(def stages {"calibrate" [4000 12] "review" [5000 16] "timing" [5000 16] "test" [6000 20]})

(defn read-json [path] (json/read-str (slurp path) :key-fn keyword))

(defn -main [stage file dest & [model-file]]
  (let [{:keys [seed hash policy critic]} (read-json file)
        [offset n] (stages stage)
        model (when model-file (read-json model-file))
        scenario (run/scenario-for :health_gathering :place)
        base (denv/sidecar-env (assoc scenario :teacher? false))
        ctx {:base base :scenario scenario :resets (atom 0)
             :saved {:policy-weights (mapv double-array policy) :critic-weights (double-array critic)}}]
    (try
      (when-not (and n (= hash (:config-hash scenario))
                     (= (some? model) (not= stage "calibrate")))
        (throw (ex-info "Bad stage, player or model" {:stage stage})))
      (let [play-game (case stage "test" evaluate "timing" timing-review review)
            games (mapv #(play-game ctx (+ offset seed (* 1000003 %))
                                    (if (= stage "timing") (nth model %) model)) (range n))]
        (spit dest (json/write-str {:stage stage :seed seed :games games}))
        (println stage seed))
      (finally (denv/close-env! base)))))
