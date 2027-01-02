(ns holon.sensorimotor.frame-runtime-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [holon.agent.place-plan :as plan]
            [holon.columns.elsewhere-test :as elsewhere]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing]
            [holon.columns.outcomes-test :as outcomes]
            [holon.columns.senses :as senses]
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

(defn- by-column "What each column calls a place or a reading of one world, [column name]." [name] (if (map? name) (map vec name) [name]))
(defn- in-guard "The names in a guard." [{:keys [at shows agent there]}] (concat (mapcat by-column at) (mapcat keys [shows agent there]) (mapcat keys (vals there))))
(defn- in-belief "The names in a belief." [belief]
  (mapcat (fn [{:keys [place reading features applied-rules] {:keys [places unseen agent]} :overlay}]
            (concat (by-column place) (by-column reading) unseen (mapcat keys (into [features places agent] (vals places))) (mapcat (comp in-guard second) applied-rules)))
          belief))
(defn- in-way "The names in a way that is meant, and in what it is meant for." [{:keys [way] goal :for}]
  (mapcat (fn [{:keys [place to shows guard]}] (concat (by-column place) (by-column to) (keys shows) (in-guard guard))) (conj (vec way) goal)))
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
            (is (= focus (walk/prewalk (fn [x] (cond (and (map? x) (= [:only] (keys x))) (:only x) (and (vector? x) (= :only (first x))) (peek x) :else x)) (:way decision))))))
        (testing "of two that believe the same it is that"
          (let [{:keys [chosen efes]} (alone near) twins (decided near {:one 0.5 :other 0.5})]
            (is (= chosen (:chosen twins)))
            (is (every? (fn [signal] (< (abs (- (efes signal) ((:efes twins) signal))) 1.0e-9)) signals) [efes (:efes twins)])))))))

(defn- doubt "How unsure it is which of some that are so likely it is, in nats." [weights]
  (let [all (reduce + 0.0 weights)] (- (reduce + 0.0 (for [w weights :when (pos? w) :let [p (/ w all)]] (* p (Math/log p)))))))

(defn- by-itself "What a column believes that finds these places so likely, {place p}." [likely]
  (@#'rt/in-looks (for [[place p] likely] {:place place :weight p :reading [0 0] :features {:look {place 1.0}} :overlay {}})))

(defn- named "Pairs of what several columns believe, by the places, {{column place} p}." [pairs]
  (reduce (fn [m [p each]] (update m (update-vals each :place) (fnil + 0.0) p)) {} pairs))

(def ^:private each-half
  "Where an agent may be, each as likely, and what two columns tell of it: rooms around a corner by how far they are to the one
  side and to the other, and numbers by what is left if they are divided. What is true of both together is `:true-doubt`, in nats."
  {"rooms" {:all [[0 0] [0 1] [0 2] [1 0] [2 0]] :halves {:across first :along second} :true-doubt 1.6094379124 :too-low 0.6591673732 :too-high 0.2911031660}
   "algebra" {:all (range 10) :halves {:by-3 #(mod % 3) :by-4 #(mod % 4)} :true-doubt 2.3025850930 :too-low 0.7977968093 :too-high 0.1524737299}})

(deftest two-that-each-tell-half-seem-to-know-more-than-they-do
  ;; How wrong it is to pair the likeliest with the likeliest where no links are known, against all that may be, counted one by
  ;; one. Whoever learns how columns go together has to do better than `:too-low`. To take them for independent errs the other way
  (doseq [[domain {:keys [all halves true-doubt too-low too-high]}] each-half]
    (testing domain
      (let [each (/ 1.0 (count all)) of (fn [f] (reduce (fn [m at] (update m (f at) (fnil + 0.0) each)) {} all)) beliefs (update-vals halves (comp by-itself of)) [one other] (keys halves)
            true-pairs (reduce (fn [m at] (update m (update-vals halves #(% at)) (fnil + 0.0) each)) {} all)
            left (fn [links] (doubt (map first (@#'rt/together links beliefs)))) alone (reduce + (map (comp doubt vals of) (vals halves)))]
        (is (< (abs (- true-doubt (doubt (vals true-pairs)))) 1.0e-9))
        (is (< (abs (- too-low (- true-doubt (left nil)))) 1.0e-9) [(- true-doubt (left nil))])
        (is (< (abs (- too-high (- alone true-doubt))) 1.0e-9) "if they were independent")
        (is (every? #(<= % (+ (left nil) 1.0e-9)) (map (comp doubt vals of) (vals halves))) "but both know no more than one of them does")
        (testing "and with links that tell how it is it is right"
          (let [links (into {} (for [[pair p] true-pairs] [(into #{} (map vec) pair) (* 40 p)])) found (named (@#'rt/together links beliefs))]
            (is (< (abs (- true-doubt (left links))) 1.0e-9) [(left links)])
            (is (every? (fn [[pair p]] (< (abs (- p (found pair 0.0))) 1.0e-9)) true-pairs))))))))

(deftest every-column-believes-in-one-world-what-it-did
  (doseq [[domain places] {"rooms" [[0 0] [0 1] [1 0] [1 1] [2 0]] "algebra" [1 2 4 5 3]}
          [what & likely] [["alike" [0.4 0.3 0.2 0.1] [0.4 0.3 0.2 0.1] [0.4 0.3 0.2 0.1]] ["otherwise" [0.5 0.3 0.2] [0.7 0.1 0.1 0.1] [0.35 0.35 0.3]]
                           ["as likely as each other" [0.25 0.25 0.25 0.25] [0.2 0.2 0.2 0.2 0.2] [0.5 0.5]] ["one is sure" [1.0] [0.6 0.4] [0.25 0.75]]]
          links [nil {#{[:a (first places)] [:b (second places)]} 1.0} {#{[:a (first places)] [:b (first places)]} 0.0 #{[:b (first places)] [:c (second places)]} 0.5 #{[:a (first places)] [:c (first places)]} 0.2}]]
    (testing [domain what links]
      (let [beliefs (into {} (map (fn [column ps] [column (by-itself (map vector places ps))]) [:a :b :c] likely)) pairs (@#'rt/together links beliefs)]
        (doseq [[column belief] beliefs :let [now (reduce (fn [m [p each]] (update m (:place (each column)) (fnil + 0.0) p)) {} pairs)]]
          (is (every? (fn [[p {:keys [place]}]] (< (abs (- p (now place 0.0))) 1.0e-9)) belief) [column now]))
        (when-not links
          (is (<= (count pairs) (- (reduce + (map count (vals beliefs))) 2)))
          (is (every? (fn [belief] (<= (- (doubt (map first belief)) 1.0e-9) (doubt (map first pairs)))) (vals beliefs)))
          (when (= "alike" what) (is (every? (fn [[_ each]] (apply = (map :place (vals each)))) pairs)) (is (= (count pairs) (count (:a beliefs))))))))))

(deftest which-goes-with-which-hangs-on-no-order
  ;; Those that are as likely are taken by what they are called
  (doseq [[domain places] {"rooms" [[0 0] [0 1] [1 0] [1 1]] "algebra" [1 2 4 5]}
          links [nil {#{[:a (first places)] [:b (peek places)]} 0.5 #{[:b (second places)] [:c (first places)]} 0.5}]]
    (testing [domain links]
      (let [of (fn [ps] (vec (mapcat (fn [place p] (for [k [0 1]] {:place place :weight (/ p 2.0) :reading [3 k] :features {:look {place 0.5 :other 0.5}} :overlay {}})) places ps)))
            agreed {:a (of [0.25 0.25 0.25 0.25]) :b (of [0.3 0.3 0.3 0.1]) :c (conj (of [0.2 0.2 0.2 0.2]) {:place nil :weight 0.2 :features {} :overlay {}})}
            told (@#'rt/believed links agreed)]
        (is (< 4 (count (:belief told))))
        (doseq [n (range 6) :let [turned (fn [xs] (let [k (mod n (count xs)) [a b] (split-at k xs)] (vec (if (odd? n) (reverse (concat b a)) (concat b a)))))]]
          (is (= told (@#'rt/believed links (apply array-map (mapcat identity (for [[column belief] (turned (vec agreed))] [column (turned belief)])))))))))))

(deftest columns-that-disagree-are-overruled-by-nobody
  ;; Links say which places are one. A column that takes the agent to be where the other does not goes on doing so, and
  ;; only as much of that is paired against the links as there has to be
  (doseq [[domain [here there]] {"rooms" [[0 0] [0 1]] "algebra" [1 2]}]
    (testing domain
      (let [links {#{[:a here] [:b here]} 1.0 #{[:a there] [:b there]} 1.0} pairs (fn [p q] (named (@#'rt/together links {:a (by-itself {here p there (- 1.0 p)}) :b (by-itself {here q there (- 1.0 q)})})))
            is? (fn [wanted found] (and (= (set (keys wanted)) (set (keys found))) (every? (fn [[k p]] (< (abs (- p (found k))) 1.0e-9)) wanted)))]
        (is (is? {{:a here :b here} 0.4 {:a there :b there} 0.6} (pairs 0.4 0.4)) "as they agree the likeliest do not come first")
        (is (is? {{:a here :b here} 0.1 {:a there :b there} 0.1 {:a here :b there} 0.8} (pairs 0.9 0.1)))
        (is (< (doubt [0.9 0.1]) (doubt (vals (pairs 0.9 0.1)))) "so the agent is less sure where it is")))))

(defn- wholly "All that a plan tells of each signal, and of what is meant." [plan] (select-keys (update plan :candidate-scores update-vals #(dissoc % :trace)) [:chosen :efes :candidate-scores :left-out :left-along :uncounted :stopped :complete? :situations :beliefs]))

(defn- as-decided "What the plan of an agent came to if its columns have these maps and this is agreed, and what the step made of the state."
  [runtime state known agreed & [links]]
  (let [seen (atom nil) rollout plan/rollout columns (into {} (for [[id map] known] [id {:map map}])) state (assoc state :columns columns :agreed agreed :links links :random 1)
        after (with-redefs [plan/rollout (fn [& given] (reset! seen (apply rollout given)))] (@#'rt/decide runtime state))]
    {:plan @seen :before state :after after}))

(def ^:private run-7-snap
  "Memoized snapshot of `(peek (run (made world) 7))` per domain, restored freshly per test."
  (memoize (fn [domain]
             (let [runtime (made (worlds domain))]
               (rt/snapshot runtime (peek (run runtime 7)))))))

(deftest copies-of-a-column-know-no-more-than-it-does
  ;; and one column alone comes to the very numbers of its own map. What nobody else sees counts the same if another is lost
  (doseq [[domain world] worlds learn? [true false]]
    (testing [domain (if learn? "learns" "is frozen")]
      (let [runtime (assoc (made world) :learn? learn?)
            {:keys [columns] :as state} (rt/begin runtime (if learn? (rt/restored runtime (run-7-snap domain)) (peek (run runtime 7))))
            known (:map (:seeing columns)) belief (frames/place-belief known)
            of (fn [names] (as-decided runtime state (zipmap names (repeat known)) (zipmap names (repeat (mapv #(update % :weight / (double (count names))) belief)))))
            options (cond-> (assoc short-sighted :preferences {} :ending {:over #{true}}) (not learn?) (assoc :parameter-novelty-weight 0.0 :transition-novelty-weight 0.0))
            thought (frames/in-thought known) alone (plan/rollout thought belief signals options)
            ;; what is summed up first hangs on the names, so for the last bit they have to say whose they are
            of-only (partial mapv (partial @#'rt/called (partial vector :only)))
            tagged (plan/rollout thought (of-only belief) signals (assoc options :step (fn [_ [h] signal budget] (update (frames/generative-step thought [(@#'rt/called peek h)] signal budget) :hypotheses of-only)) :links (fn [_ place] (@#'rt/links-from {:only thought} place))))
            close? (fn [one other] (every? (fn [signal] (every? (fn [path] (< (abs (- (get-in one path) (get-in other path))) 1.0e-9)) [[:efes signal] [:candidate-scores signal :terms :info-gain]])) signals))]
        (is (= (wholly tagged) (wholly (:plan (of [:only])))) "bit for bit")
        (doseq [names [[:one :other] [:one :other :third]] :let [{:keys [plan]} (of names)]]
          (is (close? alone plan) [names (:efes alone) (:efes plan)])
          (is (= (:chosen alone) (:chosen plan))))
        (let [lost (as-decided runtime state {:knows known :lost known} {:knows (mapv #(update % :weight * 0.5) belief) :lost [{:place nil :weight 0.5 :features {} :overlay {}}]})]
          (is (close? alone (:plan lost)) "who knows nothing neither tells nor takes anything"))))))

(deftest what-is-decided-changes-no-column-and-hangs-on-no-order
  (doseq [[domain world] worlds :let [runtime (made world)]]
    (testing domain
      (let [{:keys [agreed] :as state} (rt/begin runtime (rt/restored runtime (run-7-snap domain))) known (maps state) [[a [p]] [b [q]]] (seq (update-vals agreed (fn [belief] (keep :place belief)))) links {#{[a p] [b q]} 1.0}]
        (doseq [links [nil links]]
          (let [{:keys [plan before after]} (as-decided runtime state known agreed links)
                turned (as-decided runtime state (into (array-map) (reverse (seq known))) (into (array-map) (for [[id belief] (reverse (seq agreed))] [id (vec (reverse belief))])) links)]
            (is (= (dissoc before :decision :random) (dissoc after :decision :random)))
            (is (= (wholly plan) (wholly (:plan turned))))
            (is (= (:decision after) (:decision (:after turned))))))))))

(deftest what-comes-of-a-signal-is-told-by-who-knows-the-place
  ;; Each column goes where its own map says. What the signal brings comes once, by the mean of those that know the place
  (doseq [[domain world] worlds]
    (testing domain
      (let [runtime (made world) before (rt/begin runtime (rt/restored runtime (run-7-snap domain))) handed (atom nil) rollout plan/rollout
            _ (with-redefs [plan/rollout (fn [known belief signals {:keys [step] :as options}] (reset! handed [belief #(step known [%1] %2 {:tries 3})]) (rollout known belief signals options))] (rt/step runtime before))
            [belief foretell] @handed rounded @#'elsewhere/rounded known (maps before) nowhere {:place nil :weight 1.0 :features {} :overlay {}}
            brought (fn [{:keys [hypotheses]}] (reduce (fn [m [path p]] (update m path (fnil + 0.0) p)) {} (for [{:keys [weight outcome-dist parameter-novelty]} hypotheses [kind each] [[:outcome outcome-dist] [:novelty parameter-novelty]] [what told] each [n p] (if (map? told) told (map-indexed vector told))] [[kind what n] (* weight p)])))
            mean (fn [each] (update-vals (apply merge-with + each) #(/ % (count each))))
            alike? (fn [one other] (every? (fn [k] (< (abs (- (get one k 0.0) (get other k 0.0))) 1.0e-9)) (concat (keys one) (keys other))))
            led (fn [hypotheses place-of] (reduce (fn [m [place p]] (update m place (fnil + 0.0) p)) {} (for [{:keys [weight features] :as h} hypotheses [p shown] (if (:place h) (plan/each-look features) [[1.0 {}]])] [(place-of h shown) (* weight p)])))]
        (is (some (comp #{2} count :place) belief) "of some both know where that is")
        (doseq [signal signals {:keys [place] :as here} (conj (vec (filter :place belief)) nowhere)
                :let [theirs (foretell here signal) who (or (keys place) (keys known)) own (into {} (for [column who] [column (frames/generative-step (known column) [(@#'rt/as-column here column)] signal {:tries 3})]))]]
          (doseq [[column {:keys [hypotheses]}] own :let [mine? (comp #{column} first key)]]
            (is (alike? (led hypotheses (fn [{:keys [place]} shown] [place shown]))
                        (led (:hypotheses theirs) (fn [{:keys [place]} shown] [(get place column) (into {} (comp (filter mine?) (map (fn [[[_ sense] look]] [sense look]))) shown)])))))
          (is (alike? (mean (map brought (vals own))) (brought theirs)))
          (is (= (rounded (apply mapv (fn [& tries] (/ (reduce + tries) (count tries))) (map :transition-novelty (vals own)))) (rounded (:transition-novelty theirs))))
          (is (<= (reduce max (map :untold (vals own))) (:untold theirs) 1.0))
          (is (= (every? :complete? (vals own)) (:complete? theirs))))))))

(deftest whose-a-name-is-stands-with-each-of-them
  ;; P2-3. Two columns may call different places the same. That goes for what is recalled as well
  (doseq [[domain [from to signal sense look]] {"rooms" [:hall :kitchen [1 0] :wall 3] "algebra" [4 8 [2] :residue 1]}]
    (testing domain
      (let [plain {:place from :reading [0 1] :weight 1.0 :features {sense {look 1.0}} :overlay {:places {to {sense look}} :unseen #{to} :agent {sense look}}
                   :recalled {:places {to {sense look}} :links {[from {sense look} signal to] 0.75}}}
            mine (fn [name] [:here name]) called (@#'rt/called mine plain)]
        (is (= {:places {(mine to) {(mine sense) look}} :links {[(mine from) {(mine sense) look} signal (mine to)] 0.75}} (:recalled called)))
        (is (= plain (@#'rt/called peek called)) "and is taken off again")
        (doseq [part [:places :links] :let [only (update plain :recalled select-keys [part])]]
          (is (= only (@#'rt/called peek (@#'rt/called mine only)))))))))

(deftest no-ways-are-known-from-where-nothing-is-known
  ;; P2-3. Who asks what a signal wants where the agent is nowhere it knows gets no answer, not an error
  (doseq [[domain world] worlds]
    (testing domain
      (let [columns (maps (peek (run (made world) 3)))]
        (is (seq (mapcat #(@#'rt/links-from columns [% (:place (first (filter :place (frames/place-belief (columns %)))))]) (keys columns))))
        (is (= [] (@#'rt/links-from columns nil)))
        (is (every? #(= [] (@#'rt/links-from columns [% nil])) (keys columns)))))))

(deftest what-the-next-tries-teach-is-the-mean-of-each
  (doseq [[domain teaches means] [["rooms" {:seeing [0.75 0.5 0.0] :hearing [0.25 0.0 0.0]} [0.5 0.25 0.0]]
                                  ["algebra" {:seeing [1.0] :hearing [0.0] :feeling [0.5]} [0.5]]]]
    (testing domain
      (let [asked (fn [teaches]
                    (with-redefs [frames/generative-step (fn [column _ _ _] {:hypotheses [{:place nil :weight 1.0 :features {} :overlay {}}] :transition-novelty (teaches column) :untold 0.0 :complete? true})]
                      ((@#'rt/telling nil (zipmap (keys teaches) (repeat 0.5)) (zipmap (keys teaches) (keys teaches))) nil [{:place nil :weight 1.0 :features {} :overlay {}}] (first signals) {:tries (count means)})))]
        (is (= means (:transition-novelty (asked teaches))))
        (doseq [shorter [[] nil (conj means 0.0)]]
          (is (= [:tries] (try (asked (assoc teaches :hearing shorter)) nil (catch Exception e (keys (ex-data e))))) "each has to tell it of as many"))))))

(deftest what-one-column-did-not-look-for-is-not-told
  ;; the others know where they are then, so nothing else would tell that something is left out
  (doseq [[domain [from to]] {"rooms" [[0 0] [0 1]] "algebra" [1 2]}]
    (testing domain
      (let [so (fn [place p] {:place place :weight p :reading (when place [0 0]) :features {} :overlay {}})
            told (fn [answers] (with-redefs [frames/generative-step (fn [column _ _ _] (merge {:transition-novelty [0.0] :untold 0.0 :complete? true} (answers column)))]
                                 ((@#'rt/telling nil {:one 0.5 :other 0.5} {:one :one :other :other}) nil [{:place {:one from :other from} :weight 1.0 :reading {} :features {} :overlay {}}] (first signals) {:tries 1})))
            sure {:hypotheses [(so to 1.0)]} half {:hypotheses [(so to 0.7) (so nil 0.3)]} close? (fn [x y] (< (abs (- x y)) 1.0e-9))]
        (is (= [0.0 true] ((juxt :untold :complete?) (told {:one sure :other half}))) "nobody knows it, and all that is known is told")
        (let [{:keys [untold complete?]} (told {:one sure :other (assoc half :complete? false)})] (is (close? 0.3 untold)) (is (not complete?)))
        (let [{:keys [untold hypotheses]} (told {:one (assoc half :complete? false) :other (assoc half :complete? false)})]
          (is (= [0.0 2] [untold (count hypotheses)]))
          (is (close? 0.3 (:weight (first (remove :place hypotheses)))) "that is told by the one without a place"))
        (is (close? 0.25 (:untold (told {:one (assoc sure :untold 0.25) :other (assoc sure :untold 0.1)}))))))))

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
      (let [runtime (made world) now (rt/begin runtime (rt/restored runtime (run-7-snap domain))) data (rt/snapshot runtime now)
            decided (fn [more] (let [runtime (merge runtime more)] (get-in (rt/step runtime (rt/restored runtime data)) [:decision :efes])))
            without {:parameter-novelty-weight 0.0 :transition-novelty-weight 0.0}]
        (is (= (decided {:plan (merge short-sighted without)}) (decided {:learn? false})))
        (testing "but wants to know where it is as much as who learns (P2-1)"
          (let [asked (atom []) rollout plan/rollout]
            (with-redefs [plan/rollout (fn [maps belief signals opts] (swap! asked conj opts) (rollout maps belief signals opts))]
              (doseq [more [{} {:learn? false} {:learn? false :plan (assoc short-sighted :info-gain-weight 0.5)}]] (decided more)))
            (is (= [nil nil 0.5] (map :info-gain-weight @asked)) "nobody takes that away")
            (is (= [[nil nil] [0.0 0.0] [0.0 0.0]] (map (juxt :parameter-novelty-weight :transition-novelty-weight) @asked)))))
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

;; How an episode ends is told by the world, never by what is missing. The four ways are in the `worlds`

(defn- noted "What `f` gives, and all that maps were told meanwhile, one after the other." [f]
  (let [told (atom []) observe frames/observe-transition]
    [(with-redefs [frames/observe-transition (fn [state transition budget] (swap! told conj transition) (observe state transition budget))] (f)) @told]))

(defn- endings
  "The steps with which episodes of an agent end: the agent `:before` and `:after` each, how it `:ends`, whether the last look
  was `:seen`, and the `:next` episode begun, with what the maps were `:told` of the step and then of the beginning."
  [world runtime n & [state]]
  (:found (reduce (fn [{:keys [now found]} _]
                    (let [before (rt/begin runtime now) [after of-step] (noted #(rt/step runtime before)) {:keys [ends signal]} (:last after)]
                      (if-not ends {:now after :found found}
                              (let [[next-one of-next] (noted #(rt/begin runtime after))]
                                {:now next-one :found (conj found {:before before :after after :ends ends :seen (:seen (led world (:env before) signal)) :next next-one :told [of-step of-next]})}))))
                  {:now (or state (rt/start runtime)) :found []} (range n))))

(deftest what-ends-an-episode-is-told-once-with-the-step-that-did
  (doseq [[domain world] worlds]
    (testing domain
      (let [log (atom []) runtime (made world {:policy anywhere :env (merge (env world) (noting log (select-keys (env world) [:step]))) :htm (merge rt/a-column (noting log (select-keys rt/a-column [:begin])))})
            found (endings world runtime 12)]
        (is (= [[:terminal? true] [:truncated? true] [:terminal? false] [:truncated? false]] (map (juxt :ends (comp some? :seen)) found)))
        (is (= (concat (repeat 2 :begin) (mapcat (fn [_] [:step :step :step :begin :begin]) (range 4))) (map first @log)) "no signal is given between an end and the next beginning")
        (doseq [{:keys [before after ends seen told] on :next} found :let [signal (get-in after [:decision :signal]) [of-step of-next] told outcome {:food ((:brings world) (get-in before [:env :at]) signal) :over (= :terminal? ends)}]]
          (testing (str ends (if seen " with" " without") " a last look")
            (is (= [[signal outcome] [signal outcome]] (map (juxt :signal :outcome) of-step)) "each map is told once, and that it is over only if the world says that")
            (is (= [(some? seen) (some? seen)] (map #(boolean (or (:shows %) (:agent %))) of-step)))
            (is (= [[nil nil] [nil nil]] (map (juxt :signal :outcome) of-next)) "the next one begins without a signal, and nothing came of that")
            (is (= [true false] (map :begins? [after on])))
            (is (= {:eye 1 :ear 1} (update-vals (:sensors on) :step)) "the sensors begin anew")
            (is (= on (rt/begin runtime on)) "it begins once")))))))

(defn- led-on "How often it is filed that a signal led on from somewhere, wherever that was." [known]
  (reduce + 0 (for [{:keys [table size]} (vals (:frames (:memory known))) :when (:met size) rows (vals table) [[look signal] outs] rows :when (and look (not (vector? look)) signal) n (vals outs)] n)))

(deftest what-nobody-saw-leaves-only-what-the-last-signal-brought
  ;; as long as not all is gone through again. That may find something better at any time, whatever came last. What the signal
  ;; brought may tell which way to explain it all is the likeliest, so each of them is compared with itself
  (doseq [[domain world] worlds]
    (testing domain
      (let [runtime (made world {:policy anywhere}) found (endings world runtime 24 (update (rt/start runtime) :columns update-vals #(assoc-in % [:map :next-fit] 1000000))) unseen (remove :seen found) over (reductions + (map #(if (= :terminal? (:ends %)) 1 0) found))
            times (fn [known] (reduce + 0 (for [[_ _ what value n] (@#'outcomes/rows-of known) :when (and (= :over what) (true? (get-in known [:outcomes :over :values value])))] n)))
            what-is-kept (fn [moments known] (frequencies (for [each (@#'filing/by-each known)] [((juxt :its-own :ties frames/outline frames/rulesets :held led-on) each) (map #(frames/place-ref each %) (range moments))])))]
        (is (= [:terminal? :truncated? :terminal? :truncated?] (map :ends unseen)))
        (doseq [[{on :next} over] (map vector found over) known (vals (maps on))] (is (= over (times known)) "each end counts once, by the signal that brought it"))
        (doseq [{:keys [before after ends] on :next} unseen id (keys (:columns before))
                :let [[known then filed] (map #(get (maps %) id) [before after on]) moment (count (:log known))]]
          (testing (str domain " " ends " " id)
            (is (= [(inc moment) (+ 2 moment)] (map (comp count :log) [then filed])))
            (is (= (what-is-kept moment known) (what-is-kept moment then)) "the maps are what they were")
            (is (= [nil nil] (map #(frames/place-ref % moment) [then filed])) "that is no place")
            (is (= (count (for [[n [signal]] (map-indexed vector (:log filed)) :when (and signal (frames/place-ref filed n))] n)) (led-on filed)) "no signal leads there, nor from there to the next beginning")))))))

(deftest only-the-world-ends-an-episode
  ;; nothing at all is sensed when so many steps are left, also at the last look of the first two episodes
  (doseq [[domain world] worlds dark [#{2} #{1} #{1 2} #{3} #{0} #{0 1 3}]]
    (testing (str domain ", dark with " dark " left")
      (let [log (atom []) as-lit (env world) covered (fn [left look] (cond-> look (and look (dark left)) (assoc :inputs {})))
            in-the-dark (assoc as-lit :observe (fn [{:keys [left] :as now}] (covered left ((:observe as-lit) now)))
                               :step (fn [now did] (cond-> ((:step as-lit) now did) (= 1 (:left now)) (update :final-observation (partial covered 0)))))
            runtime (made world {:policy anywhere :env (merge in-the-dark (noting log (select-keys in-the-dark [:step])))}) [states told] (noted #(run runtime 12))
            of-one (take-nth 2 told) begins? (comp nil? :signal)]
        (is (= (for [episode (range 4) left [3 2 1]] [episode left]) (map (fn [[_ {:keys [episode left]}]] [episode left]) @log)) "each signal goes to the episode that it was meant for")
        (is (= (take 12 (cycle [false false true])) (map :begins? (rest states))) "it goes on after a step in the dark")
        (is (= (take 16 (cycle [true false false false])) (map begins? of-one)))
        (is (= [2 14] [(count (filter (comp true? :over :outcome) of-one)) (count (remove (comp true? :over :outcome) of-one))]))
        (is (= (for [episode (range 4) left [3 2 1 0] :when (or (dark left) (and (= 0 left) (< 1 episode)))] [episode left])
               (keep-indexed (fn [n {:keys [shows agent]}] (when-not (or shows agent) [(quot n 4) (- 3 (rem n 4))])) of-one)))))))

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

(deftest what-a-code-does-not-tell-of-is-told
  ;; What is near always comes with a sixth input. With one bit for the code of a sense all but one of the inputs are cut, which nobody would notice otherwise
  (doseq [[domain world] worlds
          :let [world (update world :shows (fn [shows] (fn [at] (update-in (shows at) [:eye :near] conj 5))))
                cuts (fn [more] (let [make (:make rt/a-column) runtime (made world {:policy anywhere :htm (assoc rt/a-column :make #(make (merge % more)))})]
                                  (map (fn [state] (update-vals (get-in state [:last :columns]) :cut)) (rest (run runtime 3)))))
                near (count (get-in ((:shows world) (:begin world)) [:eye :near]))]]
    (testing domain
      (is (= (repeat 3 {:seeing {:eye/near (dec near)} :hearing nil}) (cuts {:active 1})) "by each step, for the column and the sense that it is of")
      (is (= (repeat 3 {:seeing nil :hearing nil}) (cuts {}))))))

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
