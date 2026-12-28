(ns holon.sensorimotor.frame-runtime-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [holon.agent.place-plan :as plan]
            [holon.columns.elsewhere-test :as elsewhere]
            [holon.columns.frames :as frames]
            [holon.sensorimotor.frame-runtime :as rt]
            [holon.sensorimotor.told-sensor :as sensor]))

;; --- worlds ----------------------------------------------------------------

(def ^:private worlds
  "Nine places with walls around them, and the numbers up to 6 where 7 is 0 again. No sense
  tells all places apart. At each place one signal brings something. An episode has three steps. The
  world ends one and a time limit the next, and two more end like these without a last look."
  {"rooms" {:begin [0 0]
            :to (fn [at [signal]]
                  (let [to (mapv + at (nth [[0 1] [0 -1] [1 0] [-1 0]] signal))] (if (every? #(<= 0 % 2) to) to at)))
            :brings (fn [[x y] [signal]] (if (= signal (rem (+ x y) 4)) 1 0))
            :shows (fn [[x y]] {:eye {:near [x (+ 3 y)] :far [(max x y)]} :ear {:tone [(quot (+ x y) 2)]}})}
   "algebra" {:begin 1
              :to (fn [n [signal]] (mod ((nth [inc dec #(* 2 %) #(* 4 %)] signal) n) 7))
              :brings (fn [n [signal]] (if (= signal (rem n 4)) 1 0))
              :shows (fn [n] {:eye {:near [(mod n 4)] :far [(quot n 3)]} :ear {:tone [(mod n 3)]}})}})

(def ^:private signals [[0] [1] [2] [3]])
(def ^:private quick {:guesses 4 :ways 0 :asked {:rules 0 :ties 0 :readings 0}})
(def ^:private short-sighted {:budget {:nodes 8 :least 8 :beam 2 :steps 2}})

(defn- episode "Where an episode begins." [{:keys [begin]} n] {:at begin :left 3 :episode n})

(defn- led
  "What comes of a signal in a world: what it brings, whether it ends the episode, what can be `:seen`
  then, nil if nothing can, and where the world is afterwards."
  [{:keys [to brings] :as world} {:keys [at left] n :episode} signal]
  (let [there (to at signal) ends (when (= 1 left) (if (even? n) :terminal? :truncated?))]
    {:brings (brings at signal) :ends ends :seen (when-not (and ends (< 1 (rem n 4))) there)
     :then (if ends (episode world (inc n)) {:at there :left (dec left) :episode n})}))

(defn- env
  "A world as the environment of a runtime."
  [{:keys [shows] :as world}]
  (let [look (fn [at] {:inputs (shows at)})]
    {:initial (episode world 0)
     :observe (comp look :at)
     :step (fn [now {:keys [action action-vector]}]
             (assert (= action-vector (nth signals action)))
             (let [{:keys [brings seen ends then]} (led world now action-vector)]
               (cond-> {:env then :food brings} ends (assoc ends true) (and ends seen) (assoc :final-observation (look seen)))))}))

;; What the one sees far away the other sees as well, and what this one hears may tell of itself
(def ^:private patches
  {:seeing {:senses {:eye/near 6 :eye/far 3}}
   :hearing {:senses {:ear/tone 5 :eye/far 3} :own [:ear/tone]}})

(def ^:private anywhere "A policy that takes any signal, whatever comes of it." {:selection-mode :sample :log-efe-precision 0.0})

(defn- made "A runtime for a world." [world & [more]]
  (rt/make-runtime (merge {:env (env world) :sensors [(sensor/told :eye {:near 6 :far 3}) (sensor/told :ear {:tone 5})]
                           :columns patches :signals signals :budget quick :plan short-sighted :seed 6
                           :outcomes (fn [_ {:keys [food]}] {:food food})}
                          more)))

;; --- agents ----------------------------------------------------------------

(defn- run "The states of an agent, as it is and after each of `n` steps. It is a new one if there is none." [runtime n & [state]]
  (vec (take (inc n) (iterate (partial rt/step runtime) (or state (rt/start runtime))))))

(defn- did "What an agent did in each of its steps." [states] (mapv (comp :signal :decision) (rest states)))

(defn- lived
  "What comes of all this in a world, [{:signal :outcome :at} ..], `:at` being nil if nobody saw where
  that was. Without a signal where an episode begins."
  [world did]
  (loop [now (episode world 0) begins? true [signal & more] did lived []]
    (if-not signal lived
            (let [{:keys [brings seen ends then]} (led world now signal)]
              (recur then (some? ends) more
                     (-> lived (cond-> begins? (conj {:at (:at now)})) (conj {:signal signal :outcome {:food brings :over (= :terminal? ends)} :at seen})))))))

(defn- sensed "What there is to be sensed at a place, {sense bits}, by who is not covered." [{:keys [shows]} at]
  (into {} (for [[sensor blocks] (when at (shows at)) [block bits] blocks :when (not= :hidden bits)] [(keyword (name sensor) (name block)) bits])))

(defn- told
  "The maps of the columns if they were told by hand of what was `lived`, and of nothing else. The codes
  are those of columns that are new."
  [world lived]
  (let [{:keys [encode]} rt/a-column fresh (update-vals (:columns (rt/start (made world))) :htm)]
    (into {} (for [[id {:keys [senses own]}] patches]
               [id (reduce (fn [state {:keys [at] :as step}]
                             (let [{here :shows} (peek (encode (fresh id) (select-keys (sensed world at) (keys senses)) {:learn? false})) agent (select-keys here own)]
                               (:state (frames/observe-transition state (cond-> (assoc (select-keys step [:signal :outcome]) :shows (apply dissoc here own)) (seq agent) (assoc :agent agent)) quick))))
                           frames/nothing lived)]))))

(defn- maps [state] (update-vals (:columns state) :map))

(defn- turned-around "A vote for what each column takes for least likely." [{:keys [heard]}]
  {:agreed (update-vals heard (fn [{:keys [belief]}] (mapv (fn [h weight] (assoc h :weight (/ weight (count heard)))) (sort-by :weight belief) (sort > (map :weight belief)))))})

(defn- noting "Functions that note in `log` that they were called, and with what." [log functions]
  (into {} (for [[k f] functions] [k (fn [& args] (swap! log conj (into [k] args)) (apply f args))])))

;; --- what holds of them ----------------------------------------------------

(deftest each-map-is-told-of-its-own-patch-and-of-each-step-once
  (doseq [[domain world] worlds [what vote n] [["each goes by what it believes" rt/each-by-itself 3] ["what is agreed is what nobody believes" turned-around 12]]]
    (testing (str domain ", " what)
      (let [states (run (made world {:vote vote}) n) {:keys [steps episodes] :as state} (peek states)
            by-weight (fn [share beliefs] (update-vals beliefs (partial mapv (juxt :place #(* share (double (:weight %)))))))
            as-believed? (fn [{:keys [agreed] :as state}] (= (by-weight 2.0 agreed) (by-weight 1.0 (update-vals (maps state) frames/place-belief))))]
        (is (= [n (quot n 3)] [steps episodes]))
        (is (= (= rt/each-by-itself vote) (every? as-believed? (rest states))))
        (is (= (told world (lived world (did states))) (maps state)))))))

(deftest a-step-goes-through-its-stages-in-order
  (doseq [[domain world] worlds]
    (testing domain
      (let [log (atom []) htm (noting log (select-keys rt/a-column [:begin :encode :expect]))
            runtime (made world {:htm (merge rt/a-column htm) :env (merge (env world) (noting log (dissoc (env world) :initial)))
                                 :vote (:vote (noting log {:vote rt/each-by-itself})) :preferences (:needs (noting log {:needs (constantly {})}))})
            twice (fn [stage] [stage stage]) states (rest (run runtime 12)) ended (map #(get-in % [:last :ends]) states)]
        (is (= {nil 8 :terminal? 2 :truncated? 2} (frequencies ended)))
        (is (= [2 3 4 2 3 4 2 3 3 2 3 3] (map #(get-in % [:sensors :eye :step]) states)) "a sensor goes on from look to look, and begins anew with each episode")
        ;; no column is stepped while something is decided, and none by a vote
        (is (= (mapcat (fn [before ends]
                         (concat (when before (concat (twice :begin) [:observe] (twice :encode) [:vote]))
                                 [:needs :step] (twice :expect) (when-not ends [:observe]) (twice :encode) [:vote]))
                       (cons :begins ended) ended)
               (map first @log)))))))

(deftest a-column-is-told-what-was-done-and-what-is-agreed
  (doseq [[domain world] worlds]
    (testing domain
      (let [log (atom []) runtime (made world {:vote turned-around :htm (merge rt/a-column (noting log (select-keys rt/a-column [:expect])))})
            likeliest (fn [belief] (let [places (reduce (fn [places {:keys [place weight]}] (update places place (fnil + 0.0) weight)) {} (filter :place belief)) most (reduce max (vals places))]
                                     (into #{} (keep (fn [[place weight]] (when (= most weight) ((:cell->sdr rt/a-column) place)))) places)))
            differs (reduce (fn [[state differs] _]
                              (let [{:keys [columns agreed] :as state} (rt/begin runtime state) _ (reset! log []) after (rt/step runtime state)]
                                (is (= (count columns) (count @log)))
                                [after (into differs (for [[[id column] [_ _ signal above how]] (map vector columns @log)
                                                           :let [own (likeliest (frames/place-belief (:map column))) all (likeliest (agreed id))]]
                                                       (do (is (= [(get-in after [:decision :signal]) {:learn? true} #{:place :weight :reading :agreed}] [signal how (set (keys above))]))
                                                           (is (own (:place above)))
                                                           (is (all (:agreed above)))
                                                           (= own all))))]))
                            [(rt/start runtime) #{}] (range 12))]
        (is (contains? (peek differs) false) "a column was told that all others take it to be elsewhere")))))

(defn- in-guard "The names in a guard." [{:keys [at shows agent there]}] (concat at (mapcat keys [shows agent there]) (mapcat keys (vals there))))
(defn- in-belief "The names in a belief." [belief]
  (mapcat (fn [{:keys [place reading features applied-rules] {:keys [places unseen agent]} :overlay}]
            (concat [place reading] unseen (mapcat keys (into [features places agent] (vals places))) (mapcat (comp in-guard second) applied-rules)))
          belief))
(defn- in-way "The names in a way that is meant, and in what it is meant for." [{:keys [way] goal :for}]
  (mapcat (fn [{:keys [place to shows guard]}] (concat [place to] (keys shows) (in-guard guard))) (conj (vec way) goal)))
(defn- of-column "How often there is each of some names, without the column that it says it is of. If that is another one or none, or there is no name, it is nil." [column names]
  (frequencies (for [name names] (when (and (vector? name) (= column (first name))) (peek name)))))

(deftest the-decision-goes-by-what-is-agreed
  ;; What is done at one place opens the way at another, and done once more it closes that. The
  ;; agent has closed it, and nobody has seen it yet. Something good comes where that way leads
  (doseq [[domain {[_ given] :gives [_ _ goal] :opens :keys [signals] :as world}] @#'elsewhere/worlds]
    (testing domain
      (let [wanted (@#'elsewhere/sensed world {:at goal})
            told (fn [state signal look] (:state (frames/observe-transition state (cond-> {:signal signal :shows {:look look}} signal (assoc :outcome {:good (if (= wanted look) 1 0)})) {})))
            [map {:keys [on]}] (with-redefs [frames/observe told] (@#'elsewhere/ready domain 1 0))
            belief (vec (take 3 (sort-by (comp - :weight) (filter :place (@#'elsewhere/think map (frames/place-belief map) (repeat (- 2 on) given))))))
            wishes {:good [0.0 1.5]} knowing {:gamma 0.95 :parameter-novelty-weight 0.0 :transition-novelty-weight 0.0}
            far (assoc knowing :budget {:nodes 32}) near (assoc knowing :budget {:nodes 512 :least 512 :beam 512 :steps 3})
            alone (fn [plan] (plan/rollout (frames/in-thought map) belief signals (assoc plan :preferences wishes)))
            rollout plan/rollout given (atom nil)
            decided (fn [plan columns]
                      (let [runtime (made (worlds domain) {:preferences wishes :plan plan :signals signals :columns (update-vals columns (constantly {:senses {:look 64}}))})]
                        (with-redefs [plan/rollout (fn [maps belief & more] (reset! given belief) (apply rollout maps belief more))]
                          (:decision (@#'rt/decide runtime {:columns (update-vals columns (constantly {:map map})) :agreed (update-vals columns (fn [share] (mapv #(update % :weight * share) belief))) :random 1})))))]
        (testing "of one column that is what it believes"
          (let [{:keys [focus] :as alone} (alone far) decision (decided far {:only 1.0}) told [:chosen :efes :left-out :stopped]]
            (is (some (comp :unseen :overlay) belief))
            (is (some (comp :there :guard) (:way focus)))
            (is (= (select-keys alone told) (select-keys decision told)))
            (is (= (frequencies (in-belief belief)) (of-column :only (in-belief @given))) "each name says whose it is")
            (is (= (frequencies (in-way focus)) (of-column :only (in-way (:way decision)))))
            (is (= focus (walk/postwalk (fn [x] (if (and (vector? x) (= :only (first x))) (peek x) x)) (:way decision))))))
        (testing "of two that believe the same it is that"
          (let [{:keys [chosen efes]} (alone near) twins (decided near {:one 0.5 :other 0.5})]
            (is (= chosen (:chosen twins)))
            (is (every? (fn [signal] (< (abs (- (efes signal) ((:efes twins) signal))) 1.0e-9)) signals) [efes (:efes twins)])))))))

(deftest what-comes-of-a-signal-is-told-by-who-knows-the-place
  (doseq [[domain world] worlds]
    (testing domain
      (let [runtime (made world) before (rt/begin runtime (peek (run runtime 7))) handed (atom nil) rollout plan/rollout
            _ (with-redefs [plan/rollout (fn [known belief signals {:keys [step] :as options}] (reset! handed [belief #(step known [%1] %2 {:tries 3})]) (rollout known belief signals options))] (rt/step runtime before))
            [belief foretell] @handed rounded @#'elsewhere/rounded beside (fn [{:keys [transition-novelty untold]}] (conj transition-novelty untold))
            numbers (fn [{:keys [hypotheses]}] (map (juxt :weight :outcome-dist :parameter-novelty) hypotheses))]
        (doseq [signal signals]
          (doseq [[column known] (maps before) [own theirs] (map vector (filter :place (frames/place-belief known)) (filter (comp #{column} first :place) belief))
                  :let [own (frames/generative-step known [own] signal {:tries 3}) theirs (foretell theirs signal)]]
            (is (= (rounded ((juxt numbers beside) own)) (rounded ((juxt numbers beside) theirs))))
            (is (= (frequencies (in-belief (:hypotheses own))) (of-column column (in-belief (:hypotheses theirs))))))
          (let [nowhere {:place nil :weight 1.0 :features {} :overlay {}} each (map #(frames/generative-step % [nowhere] signal {:tries 3}) (vals (maps before))) all (foretell nowhere signal)]
            (is (= (rounded (for [[weight & more] (mapcat numbers each)] (cons (* 0.5 (double weight)) more))) (rounded (numbers all))) "by all if nobody does")
            (is (= [4 4] (map (comp count beside) each)) "what each of three tries teaches, and what is not told")
            (is (= (rounded (apply mapv (fn [one other] (* 0.5 (+ one other))) (map beside each))) (rounded (beside all))))))))))

(deftest what-the-next-tries-teach-is-the-mean-of-each
  (doseq [[domain teaches means] [["rooms" {:seeing [0.75 0.5 0.0] :hearing [0.25 0.0 0.0]} [0.5 0.25 0.0]]
                                  ["algebra" {:seeing [1.0] :hearing [0.0] :feeling [0.5]} [0.5]]]]
    (testing domain
      (let [asked (fn [teaches]
                    (with-redefs [frames/generative-step (fn [column _ _ _] {:hypotheses [{:place nil :weight 1.0 :features {} :overlay {}}] :transition-novelty (teaches column) :untold 0.0 :complete? true})]
                      (@#'rt/foretold (zipmap (keys teaches) (keys teaches)) [{:place nil :weight 1.0 :features {} :overlay {}}] (first signals) {:tries (count means)})))]
        (is (= means (:transition-novelty (asked teaches))))
        (doseq [shorter [[] nil (conj means 0.0)]]
          (is (= [:tries] (try (asked (assoc teaches :hearing shorter)) nil (catch Exception e (keys (ex-data e))))) "each has to tell it of as many"))))))

(defn- without-handles [state] (update state :columns update-vals :map))

(deftest copies-go-on-alike-and-an-older-state-does-not
  (doseq [[domain world] worlds]
    (testing domain
      (let [runtime (made world) states (run runtime 5) was (peek states) data (rt/snapshot runtime was)
            [on one other] (mapv #(run runtime 4 %) [was (rt/restored runtime data) (rt/restored runtime data)])]
        (is (= data (edn/read-string (pr-str data))) "it is nothing but data")
        (is (vector? (get-in data [:decision :way :way])) "and nothing in it is still to be looked up")
        (doseq [copy [one other]]
          (is (= (map without-handles on) (map without-handles copy)))
          (is (= (rt/snapshot runtime (peek on)) (rt/snapshot runtime (peek copy)))))
        (testing "what was learned since can not be taken back"
          (doseq [old [was (nth states 3)] f [rt/step rt/snapshot]]
            (is (= {:stale true} (try (f runtime old) nil (catch Exception e (ex-data e)))))
            (is (= [:place :weight] (keys (select-keys (first (frames/place-belief (get-in old [:columns :seeing :map]))) [:place :weight]))) "all else can be read")))
        (testing "of one that learns nothing more"
          (let [frozen (assoc runtime :learn? false) learned (fn [state] (update-vals (:columns (rt/snapshot runtime state)) #(:memories (:htm %))))
                copy (rt/restored runtime data) later (run frozen 4 copy)]
            (is (= (learned copy) (learned (peek later))) "its columns are as they were")
            (is (= (without-handles (nth later 1)) (without-handles (rt/step frozen copy))) "so it can be stepped from anywhere again")))))))

(deftest who-learns-nothing-is-not-curious
  ;; Nothing is preferred, so all that makes a difference is what there is to learn
  (doseq [[domain world] worlds]
    (testing domain
      (let [runtime (made world) now (rt/begin runtime (peek (run runtime 7))) data (rt/snapshot runtime now)
            decided (fn [more] (let [runtime (merge runtime more)] (get-in (rt/step runtime (rt/restored runtime data)) [:decision :efes])))
            without {:parameter-novelty-weight 0.0 :transition-novelty-weight 0.0}]
        (is (= (decided {:plan (merge short-sighted without)}) (decided {:learn? false})))
        (is (not= (decided {}) (decided {:learn? false})))))))

(deftest what-was-followed-for-a-while-is-not-learned-to-its-end
  ;; an episode has three steps. In the second one it learns the first step, only follows the next, and may learn again after that
  (doseq [[domain world] worlds]
    (testing domain
      (let [told (atom []) runtime (made world {:vote (fn [{:keys [learn?] :as heard}] (swap! told conj learn?) (rt/each-by-itself heard))
                                               :htm (update rt/a-column :encode (fn [encode] (fn [column sensed {:keys [learn?] :as how}] (swap! told conj learn?) (encode column sensed how))))})
            learned (fn [state] (update-vals (:columns (rt/snapshot runtime state)) (comp :memories :htm))) logs (fn [state] (update-vals (maps state) (comp count :log (fn [known] (or (:kept known) known)))))
            begun (peek (run runtime 4)) before (learned begun) _ (reset! told [])
            followed (rt/step (assoc runtime :learn? false) begun) ended (rt/step runtime followed) after (learned ended) later (rt/step runtime ended)]
        (is (= [1 2 2] (map :episodes [followed ended later])) "it ends while it might learn")
        (is (= (mapcat (partial repeat 3) [false false true true]) @told) "neither the two columns nor the vote")
        (is (= (logs begun) (logs ended)))
        (is (true? (= before after)) "the memories are as they were")
        (is (false? (= after (learned later))) "from the next one on it learns")))))

(deftest what-is-covered-is-told-to-nobody
  ;; At some places something is in the way of what is far, and at some the other sensor has nothing
  (doseq [[domain world] worlds [hidden? silent?] [(get {"rooms" [(comp #{1} second) (comp #{2} second)] "algebra" [odd? #{4 6}]} domain)]]
    (testing domain
      (let [log (atom [])
            world (update world :shows (fn [shows] (fn [at] (cond-> (shows at) (hidden? at) (assoc-in [:eye :far] :hidden) (silent? at) (assoc :ear nil)))))
            runtime (made world {:policy anywhere :htm (merge rt/a-column (noting log (select-keys rt/a-column [:encode])))})
            states (run runtime 11) lived (lived world (did states))
            patch (fn [id at] (select-keys (sensed world at) (keys (get-in patches [id :senses]))))]
        (is (= [true true] (map #(boolean (some % (map :at lived))) [hidden? silent?])) "both came about")
        (is (= (for [{:keys [at]} lived id (keys patches)] (patch id at)) (map #(nth % 2) @log)))
        (is (= (told world lived) (maps (peek states))))
        (is (= (update-vals patches (fn [{:keys [senses]}] (into #{} (remove (sensed world (:at (peek lived)))) (keys senses))))
               (update-vals (get-in (peek states) [:last :columns]) :covered)))
        (let [deaf (made (update (worlds domain) :shows (partial comp #(dissoc % :ear))))]
          (is (= {:eye {:state {} :step 1} :ear {:state {} :step 0}} (:sensors (rt/begin deaf (rt/start deaf)))) "a sensor that had nothing yet is where it began"))))))

(deftest what-the-agent-needs-and-what-a-step-brought
  (doseq [[domain world] worlds]
    (testing domain
      ;; with two steps left neither the answer of the world nor the look tells of it
      (let [need (fn [told? {:keys [left]}] (when (told? left) {:food (double left)})) asked (atom [])
            {:keys [observe step] :as as-before} (env world)
            runtime (made world {:env (assoc as-before :observe #(assoc (observe %) :need-values (need #{3} %))
                                             :step (fn [now did] (let [{later :env :as answer} (step now did)] (assoc answer :need-values (need #{3 1} later)))))
                                 :outcomes (fn [needs {:keys [need-values]}] {:food (if (< (:food needs) (:food need-values 0.0)) 2 0)})
                                 :preferences (fn [needs] (swap! asked conj needs) {:food [0.0 0.0 (- 3.0 (:food needs))]})
                                 :vote (fn [{:keys [links] :as told}] (assoc (rt/each-by-itself told) :links (conj (or links []) (dissoc told :links :heard))))})
            states (rest (run runtime 12))]
        (is (= (take 12 (cycle [3.0 3.0 1.0])) (map :food @asked)))
        (is (= (take 12 (cycle [0 0 2])) (map #(get-in % [:last :outcome :food]) states)))
        (is (= (repeat 16 {:attention nil :learn? true}) (:links (last states))) "what the vote learned it gets again, once a look")))))

(deftest what-is-not-as-it-was-said-is-an-error
  (let [world (worlds "algebra") without-far (update patches :hearing assoc :senses {:ear/tone 5})
        wrong (fn [make] (try (let [runtime (make)] (rt/step runtime (rt/start runtime)) nil) (catch Exception e (or (ex-data e) (throw e)))))]
    (is (nil? (wrong #(made world))))
    (doseq [[what tells make] [["an option that there is not" :unknown #(made world {:episodic-store {}})]
                               ["one that is missing" :missing #(rt/make-runtime {:signals signals})]
                               ["a column that can not be stored" :missing #(made world {:htm (dissoc rt/a-column :snapshot)})]
                               ["two signals alike" :signals #(made world {:signals [[0] [1] [0]]})]
                               ["a column without a sense" :column #(made world {:columns (assoc patches :third {:senses {}})})]
                               ["a sense of its own that it has not" :own #(made world {:columns (assoc-in patches [:seeing :own] [:ear/tone])})]
                               ["a block in no patch" :senses #(made world {:columns (dissoc patches :seeing)})]
                               ["a block of another width" :senses #(made world {:columns (assoc-in patches [:seeing :senses :eye/far] 4)})]
                               ["a look without inputs" :look #(made world {:env (assoc (env world) :observe (constantly {:need-values {}}))})]
                               ["a world that does not say where it is after a step" :answer #(made world {:env (assoc (env world) :step (constantly {:food 1}))})]
                               ["an outcome that is called what the ending is called" :outcome #(made world {:outcomes (constantly {:over 1})})]
                               ["a vote by which nothing is agreed" :agreed #(made world {:vote (constantly {:links {}})})]
                               ["one that agrees on what no column believes" :agreed #(made world {:vote (constantly {:agreed {:third [{:place [0 0] :weight 1.0}]}})})]
                               ["an input for no sensor" :unknown #(made world {:sensors [(sensor/told :eye {:near 6 :far 3})] :columns (dissoc patches :hearing)})]]]
      (is (contains? (wrong make) tells) what))
    (is (nil? (wrong #(made world {:columns without-far}))) "each block is in one patch at least")))
