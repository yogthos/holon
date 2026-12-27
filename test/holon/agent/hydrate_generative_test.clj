(ns holon.agent.hydrate-generative-test
  "What is recalled of earlier visits tells where the agent may be, what a place may show and
  where a signal may lead, for the steps that are gone in thought. The agent learned from it
  when it was lived, so none of it is counted again."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.agent.working-context :as wc]
            [holon.columns.frames :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.ruled :as ruled]
            [holon.columns.turned-test :as turned]
            [holon.columns.visits-test :as visits]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]
            [holon.store.sqlite :as sqlite]))

;; ---- two domains ----

(def ^:private worlds
  "In each two places look alike. The gate is only passed while it is open, which the signal
  `:use` changes there. From the lift that signal leads to one of two floors. The door is only
  passed with what is in hand, which is taken and laid down at the hook.

  `:to-gate` is the way from the lift to the gate, `:round` goes away from there and back, and
  `:to-door` takes what hangs at the hook to the door."
  {"rooms"
   {:moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} :use :e
    :places (set (for [x (range 3) y (range 2)] [x y])) :home [0 0] :alike [[0 0] [2 1]]
    :gate [2 0] :past-gate [:c [3 0]] :lift [1 0] :floors [[1 1] [3 0]]
    :hook [0 1] :door [1 1] :past-door [:a [1 2]]
    :to-gate [:c] :round [:d :c] :to-door [:e :c]
    :visits [[{:open false :floor [1 1]} :c :c :c :e :c :d :e :c :a :d :d :b :c :e :c :b]
             [{:open true :floor [3 0]} :a :c :c :b :c :d :d :e :d :e]
             [{:open false :floor [1 1]} :c :e :d :b :c :c :e :c :d]
             [{:open true :floor [3 0]} :c :e :d :d :e :d]]
    :errands [[{} :a :c :a :d :e :c :a :b :d :e :c :a :b]
              [{} :a :e :c :a :b :b :a :a :b :d :e :c :a]]}
   "algebra"
   ;; Numbers. 2 looks like 4, as their squares modulo 6 do. 3 goes on only as it is
   ;; written in one of two ways, 0 is solved for one of two roots, and 5 goes on only
   ;; with a one that is carried
   {:moves {:next [1] :before [-1]} :use :other
    :places (set (for [x (range 6)] [x])) :home [0] :alike [[2] [4]]
    :gate [3] :past-gate [:next [4]] :lift [0] :floors [[3] [5]]
    :hook [5] :door [5] :past-door [:next [6]]
    :to-gate [:next :next :next] :round [:before :next] :to-door [:other]
    :visits [[{:open false :floor [3]} :next :next :next :next :other :next :next :before
              :before :other :next :before :before :before :other :before :before]
             [{:open true :floor [5]} :next :next :next :next :next :before :before :other
              :before :before :before :other :before :before]
             [{:open false :floor [3]} :other :other :next :before :before :before :before
              :other :next]
             [{:open true :floor [5]} :other :before :before :before :before :before :other
              :before]]
    :errands [[{:at [4]} :next :next :other :next :before :before :next :next :before :other
               :next :before]
              [{:at [4]} :next :other :before :next :next :before :other :next :before
               :before]]}})

(def ^:private errands
  "The same, where the agent senses what is in its hand."
  (update-vals worlds #(assoc % :hand? true :visits (:errands %))))

(def ^:private both (merge worlds (update-keys errands #(str % ", errands"))))

(defn- leads
  [{:keys [moves use places gate past-gate lift hook door past-door]}
   {:keys [at open has floor] :as w} signal]
  (let [to (when-let [move (moves signal)] (mapv + at move))
        on (fn [free?] (if free? (assoc w :at to) w))]
    (cond (= [at signal] [gate use]) (assoc w :open (not open))
          (= [at signal] [hook use]) (assoc w :has (not has))
          (= [at signal] [lift use]) (assoc w :at floor)
          (= [at signal] [gate (first past-gate)]) (on open)
          (= [at signal] [door (first past-door)]) (on has)
          :else (on (places to)))))

(defn- sensed
  "What is sensed, {:shows {sense sensed} :agent {sense sensed}}."
  [{:keys [alike gate hand?]} {:keys [at open has]}]
  (let [seen (cond (some #{at} alike) :bare (= gate at) [at open] :else at)]
    (cond-> {:shows {:look (walks/pattern seen)}}
      hand? (assoc :agent {:hand (walks/pattern [:hand has])}))))

(defn- gone
  "The state after a visit that begins at `w`, and its steps. Each that a signal led to has
  the `:row` that is kept of it: where that came and where it led by what is believed then,
  when that was, and what was sensed before and after."
  [{:keys [home] :as world} state w signals]
  (loop [state state steps [] signal nil w (merge {:at home :has false} w) signals signals]
    (let [now (sensed world w)
          {:keys [state evidence]}
          (frames/observe-transition state (assoc now :signal signal) {})
          moment (:moment evidence)
          name (frames/place-ref state moment)
          was (peek steps)
          row (when was
                {:ep-id (str "e" moment) :end-tick moment
                 :state-id (:name was) :action-or-option signal
                 :payload (assoc now :moment moment :before (:sensed was) :to-micro name)})
          steps (conj steps {:from (:w was) :signal signal :w w :sensed now
                             :moment moment :name name :row row})]
      (if (seq signals)
        (recur state steps (first signals) (leads world w (first signals)) (rest signals))
        [state steps]))))

(def ^:private known
  "The state after all visits of a world, and all steps."
  (memoize
   (fn [{:keys [visits moves] :as world}]
     (reduce (fn [[state steps] [w & signals]]
               (let [[state more] (gone world state w signals)] [state (into steps more)]))
             [(ruled/known-to (ruled/by-moves moves)) []] visits))))

(def ^:private visit
  "The state when one more visit has begun at `w` and gone on by some signals, to think ahead
  from."
  (memoize
   (fn [world w & signals]
     (frames/in-thought (first (gone world (first (known world)) w signals))))))

(defn- begun
  "A visit that has begun at a place, with all as it was in the first one."
  [{:keys [floors] :as world} at]
  (visit world {:at at :open false :floor (first floors)}))

(defn- place "What a place is called." [world at]
  (let [[state steps] (known world)]
    (frames/place-ref state (some #(when (= at (:at (:w %))) (:moment %)) steps))))

(defn- looks
  "Which looks are sensed, {sense look}, of those that are known in a state."
  [world w & [state]]
  (let [{:keys [senses]} (or state (first (known world)))
        {:keys [shows agent]} (sensed world w)]
    (into {} (for [[sense s] (merge shows agent)]
               [sense (looks/recognize (senses sense) s)]))))

(defn- rows
  "What was kept of the steps of which `told?` is so, each as if it was so often."
  [world told? & [often]]
  (vec (for [{:keys [row] :as step} (second (known world)) :when (and row (told? step))]
         (assoc row :repeat-count (or often 1)))))

(defn- led "Whether a signal led from one place to another." [from to]
  (fn [step] (= [from to] [(:at (:from step)) (:at (:w step))])))

(defn- came
  "Whether a signal led to the gate from elsewhere, while that was open or shut."
  [{:keys [gate]} open]
  (fn [{:keys [from w]}]
    (and (= gate (:at w)) (not= gate (:at from)) (= open (:open w)))))

;; ---- in thought, by what is recalled ----

(defn- context "A working context of some rows that is trusted so much." [rows trust]
  (let [trust (double (or trust 1.0))
        weights (map #(if (zero? %) -1000.0 (Math/log %)) [(- 1.0 trust) trust])]
    (wc/rebuild-overlay rows {:blend-log-weights weights})))

(defn- recalled "What some rows tell in a state by the likeliest reading." [state rows & [trust]]
  (wc/hydrate-generative state (context rows trust)))

(defn- by-reading "What some rows tell in a state by a reading, as a function of that."
  [state rows & [trust]]
  (let [context (context rows trust)] #(wc/hydrate-generative state % context)))

(defn- believed
  "Where the agent may be, with what is recalled by each reading if that is given."
  [state & [hydrate]]
  (cond-> (frames/place-belief state) hydrate (wc/hydrate-belief hydrate)))

(defn- ahead
  "What is believed after some more signals, none of them given."
  [state belief signals]
  (let [state (frames/in-thought state)]
    (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {})))
            belief signals)))

(defn- weight [belief] (reduce + 0.0 (map :weight belief)))

(defn- best "The likeliest hypothesis, as if it was certain." [belief]
  (assoc (apply max-key :weight belief) :weight 1.0))

(defn- there
  "The hypotheses that have the agent at a place. Each calls that as its reading does. Without
  a place those that have it nowhere."
  [state belief place]
  (let [state (frames/in-thought state)
        called (memoize #(frames/place-ref state % place))]
    (filter #(if (and place (:place %))
               (= (:place %) (called (:reading %)))
               (= place (:place %)))
            belief)))

(defn- at "How likely the agent is at a place." [state belief place]
  (weight (there state belief place)))

(defn- shown "How likely a place shows a look while the agent is there." [state belief place look]
  (/ (reduce + 0.0 (for [{:keys [weight features]} (there state belief place)]
                     (* weight (get-in features [:look look] 0.0))))
     (at state belief place)))

(defn- close? [a b] (< (abs (- (double a) (double b))) 1.0e-9))

(defn- as-it-was
  "Those hypotheses, most of what is believed, by whose reading the agent was at one place at
  some moments, {moment at}, if and only if it really was. By some it was elsewhere, and what
  is recalled tells something else then."
  [state belief at]
  (let [state (frames/in-thought state)
        as? (fn [{:keys [reading]}]
              (let [called #(frames/place-ref state reading %)]
                (apply = (map #(count (distinct (map % (keys at)))) [at called (juxt at called)]))))
        kept (filter #(and (:place %) (as? %)) belief)]
    (is (< 0.5 (weight kept)))
    kept))

(defn- during "At which moments a row tells that the agent was at one place and then at another."
  [{{:keys [moment]} :payload} from to]
  {(dec moment) from moment to})

;; ---- nothing is counted ----

(deftest nothing-recalled-is-counted
  ;; the same steps, once foretold by all that was kept until then, and once not
  (doseq [[name {:keys [visits] :as world}] both]
    (testing name
      (let [[state steps] (known world)
            [_ more] (gone world state (ffirst visits) (rest (first visits)))
            live (fn [recall?]
                   (loop [state state said [] kept (vec (keep :row steps)) told? false
                          [{:keys [signal sensed row] :as step} & steps] more]
                     (if-not step
                       [state said told?]
                       (let [told (when recall? (by-reading state (take-last 32 kept) 0.5))
                             {:keys [hypotheses]}
                             (frames/generative-step state (believed state told) signal {})
                             {:keys [state] :as learned}
                             (frames/observe-transition state (assoc sensed :signal signal) {})]
                         (recur state (conj said (dissoc learned :state))
                                (cond-> kept row (conj row))
                                (or told? (boolean (some :recalled hypotheses)))
                                steps)))))
            [with said told?] (live true)
            [without said-without told-without?] (live false)]
        (is (= [true false] [told? told-without?]) "what is recalled was in it")
        (is (= said-without said)
            "each step was as likely, and what is told of it as evidence is the same")
        (is (= without with) "and the state is, to the last digit")
        (is (= without (first (live true))) "whatever was thought before")))))

;; ---- trust ----

(deftest it-is-trusted-by-its-share-of-the-blend
  (doseq [[name {:keys [alike] :as world}] worlds]
    (testing name
      (let [state (begun world (first alike))
            trust (fn [& weights]
                    (->> (when weights {:blend-log-weights weights})
                         (wc/rebuild-overlay (rows world any?))
                         (wc/hydrate-generative state)
                         :trust))
            four (Math/log 4.0)]
        (is (= 0.5 (trust) (trust 0.0 0.0) (trust -3.0 -3.0))
            "nothing tells yet which foretells better")
        (is (close? 0.2 (trust four 0.0)))
        (is (close? 0.8 (trust 0.0 four)))))))

(deftest without-trust-nothing-is-changed
  (doseq [[name {:keys [alike] :as world}] worlds]
    (testing name
      (let [state (begun world (first alike))
            belief (frames/place-belief state)
            kept (rows world any?)
            {:keys [trust place-priors feature-overlay link-priors]} (recalled state kept 0.0)]
        (is (= 0.0 trust))
        (is (every? seq [place-priors (:places feature-overlay) link-priors])
            "something was recalled")
        (is (identical? belief (wc/hydrate-belief belief (by-reading state kept 0.0))))
        (is (identical? belief (wc/hydrate-belief belief (by-reading state [])))
            "nor is it if nothing is recalled")))))

(deftest what-is-trusted-is-a-part-of-it
  (doseq [[name {:keys [alike] :as world}] worlds trust [0.25 0.5 1.0]]
    (testing (str name " " trust)
      (let [state (begun world (first alike))
            open {:place nil :weight 0.2 :features {} :overlay {}}
            somewhere (mapv #(update % :weight * 0.8) (frames/place-belief state))
            with (wc/hydrate-belief (conj somewhere open)
                                    (by-reading state (rows world any?) trust))
            {recalled true rest false} (group-by (comp some? :recalled) (filter :place with))]
        (is (close? 1.0 (weight with)))
        (is (= [open] (remove :place with))
            "what is left open keeps its share, and nothing is recalled of it")
        (is (close? (* 0.8 trust) (weight recalled)))
        (is (= (if (= 1.0 trust) [] (mapv #(update % :weight * (- 1.0 trust)) somewhere))
               (vec rest))
            "the rest is as it was")
        (is (= (set (map :reading somewhere)) (set (map :reading recalled))))))))

;; ---- where the agent may be ----

(deftest places-that-look-alike-are-told-apart-by-what-is-recalled
  (doseq [[name {:keys [alike] :as world}] worlds]
    (testing name
      (let [state (begun world (first alike))
            [one other] (map (partial place world) alike)
            of (fn [there] (by-reading state (rows world #(= there (:at (:from %))) 3)))
            by (fn [there] (believed state (of there)))]
        (is (< 0.9 (/ (at state (believed state) one) (at state (believed state) other)) 1.1)
            "either is as likely by what is seen")
        (is (< 0.7 (at state (by (first alike)) one)))
        (is (< 0.7 (at state (by (second alike)) other)))))))

;; ---- what a place shows ----

(deftest a-gate-is-in-thought-as-it-was-when-last-seen
  ;; also if what is recalled of it is from when it was the other way
  (doseq [[name {:keys [use lift floors gate past-gate to-gate round] :as world}] worlds
          open [true false]]
    (testing (str name ", open: " open)
      (let [[found other] (for [open [open (not open)]]
                            (:look (looks world {:at gate :open open})))
            [seen [{:keys [moment]}]] (gone world (first (known world))
                                            {:at gate :open open :floor (first floors)} [])
            go (fn [signals]
                 (first (gone world seen {:at lift :open (not open) :floor (first floors)}
                              signals)))
            row (peek (rows world (came world (not open))))
            state (go [])
            here (frames/place-ref state (get-in row [:payload :moment]))
            belief (as-it-was state (believed state (by-reading state [row]))
                              {moment gate (get-in row [:payload :moment]) gate})
            in-thought (fn [signals] (ahead state belief signals))]
        (is (= {:look found} (get-in (recalled state [row]) [:feature-overlay :places here])))
        (is (< 0.3 (shown state (ahead state (believed state) to-gate) here found) 0.7)
            "nothing else tells how it is")
        (is (< 0.95 (shown state (in-thought to-gate) here found)))
        (is ((if open < >) 0.3 (at state (in-thought (conj to-gate (first past-gate)))
                                   (place world (second past-gate))))
            "so a plan may count on it")
        (testing "what is changed in thought is so from then on"
          (is (< 0.9 (shown state (in-thought (into (conj to-gate use) round)) here other))))
        (testing "what is seen in this visit counts instead"
          (doseq [[state signals] [[(go to-gate) round]
                                   [(go (conj to-gate (first round))) (rest round)]]
                  :let [belief (believed state (by-reading state [row]))]]
            (is (< 0.95 (shown state (ahead state belief signals) here other)))))))))

(deftest a-place-shows-what-was-really-seen-there-last
  ;; whichever episode tells of the place. Not each step is kept, and those that are recalled
  ;; are asked for by where they began, so they do not tell what came there later
  (doseq [[name {:keys [lift gate round hand?] :as world}] both
          ;; and however long ago that was, as the agent may have been elsewhere for long
          since (if hand? [0] [0 100])]
    (testing (str name ", and " since " steps since")
      (let [[state steps] (known world)
            [state more] (gone world state {:at gate :open true} (take since (cycle round)))
            [state] (gone world state {:at lift} [])
            called #(frames/place-ref state %)
            last-there (fn [what]
                         (into {} (map (juxt (comp called :moment) what)) (into steps more)))
            told (for [{:keys [ep-id] {:keys [moment]} :payload :as row} (rows world any?)]
                   [ep-id (map called [(dec moment) moment]) (recalled state [row])])
            wrong (fn [truth path]
                    (for [[ep-id there told] told
                          :when (not= (select-keys truth there) (get-in told path))]
                      ep-id))]
        (is (= [] (wrong (last-there #(dissoc (looks world (:w %) state) :hand))
                         [:feature-overlay :places])))
        (is (= [] (wrong (last-there :moment) [:provenance :feature-overlay :places]))
            "and when that was")))))

;; ---- where signals lead ----

(deftest a-signal-leads-where-it-is-recalled-to-have-led
  (doseq [[name {:keys [use lift floors] :as world}] worlds
          floor floors :let [other-floor (first (remove #{floor} floors))]]
    (testing (str name ", to " floor)
      (let [[here one other] (map (partial place world) [lift floor other-floor])
            used (rows world (led lift floor) 3)
            n (reduce + (map :repeat-count used))
            from {:at lift :open true :floor other-floor}
            state (visit world from)
            plain (ahead state (believed state) [use])
            belief (ahead state (believed state (by-reading state used)) [use])]
        (is (= {[here (looks world from) use one] (/ n (+ 1.0 n))}
               (:link-priors (recalled state used)))
            "one more time is left open")
        (is (< 0.25 (/ (at state plain one) (at state plain other)) 4.0)
            "it is known that it leads to both")
        (is (< 5.0 (/ (at state belief one) (at state belief other))))
        (is (close? 1.0 (weight belief)))
        (testing "until it did so in this visit"
          (let [back ({[1 1] [:b] [3 0] [:d :d]
                       [3] [:before :before :before] [5] (repeat 5 :before)} other-floor)
                state (apply visit world from use back)
                was (assoc (during (first used) lift floor) (count (:moments state)) lift)
                [with without]
                (for [hydrate [(by-reading state used) nil]
                      :let [belief (as-it-was state (believed state hydrate) was)]]
                  (at state (ahead state belief [use]) one))]
            (is (= here (:place (best (believed state)))))
            (is (< (abs (- with without)) 0.05))))))))

(deftest a-recalled-link-is-as-likely-as-it-says
  ;; What is missing to one goes by what is known. That is so wherever the link leads, and
  ;; whether it is known to lead there or not
  (doseq [[name {:keys [moves use places floors] :as world}] worlds here places]
    (let [state (visit world {:at here :open true :floor (first floors)})
          {:keys [features] :as from} (best (believed state))
          now (update-vals features (comp key first))
          names (map (partial place world) places)
          wrong (for [signal (conj (vec (keys moves)) use)
                      :let [plain (ahead state [from] [signal])]
                      to names
                      :let [links {[(:place from) now signal to] 0.75}
                            belief (ahead state [(assoc from :recalled {:links links})] [signal])]
                      x (cons nil names)
                      :let [p (+ (if (= x to) 0.75 0.0) (* 0.25 (at state plain x)))]
                      :when (not (close? p (at state belief x)))]
                  [signal to x p (at state belief x)])]
      (is (= [] (take 3 wrong)) (str name " " here)))))

(defn- links-by-reading "Only where the signals led, and not where the agent may be." [state rows]
  (comp #(dissoc % :place-priors) (by-reading state rows)))

(defn- as-if-it-was "What is told, as if all senses had told those looks when it was." [looks]
  (fn [told] (update told :link-priors update-keys #(assoc % 1 looks))))

(deftest what-is-recalled-of-a-signal-counts-only-as-it-was-then
  (testing "it did not lead through the gate while that was shut"
    (doseq [[name {:keys [gate past-gate floors] :as world}] worlds]
      (testing name
        (let [[on beyond] past-gate
              bumped (rows world #(and ((led gate gate) %) (= on (:signal %))) 3)
              state (visit world {:at gate :open true :floor (first floors)})
              links (links-by-reading state (take 1 bumped))
              open (looks world {:at gate :open true})
              was (assoc (during (first bumped) gate gate) (count (:moments state)) gate)
              through (fn [hydrate]
                        (at state (ahead state (as-it-was state (believed state hydrate) was) [on])
                            (place world beyond)))]
          (is (= [0.75] (vals (:link-priors (recalled state (take 1 bumped))))))
          (is (< 0.6 (through nil)) "it is open now")
          (is (close? (through nil) (through links)))
          (is (< (through (comp (as-if-it-was open) links)) 0.25)
              "that is what it would be if it had been open")))))
  (testing "it led through the door with what was in hand"
    (doseq [[name {:keys [hook door past-door to-door] :as world}] errands]
      (testing name
        (let [[on beyond] past-door
              state (visit world {:at door :has false})
              passed (take 1 (rows world (led door beyond) 3))
              links (links-by-reading state passed)
              with-none (looks world {:at door :has false})
              through (fn [state signals hydrate]
                        (at state (ahead state (believed state hydrate) signals)
                            (place world beyond)))]
          (is (= [0.75] (vals (:link-priors (recalled state passed)))))
          (is (< (through state [on] nil) 0.05) "there is nothing in it now")
          (is (close? (through state [on] nil) (through state [on] links)))
          (is (< 0.5 (through state [on] (comp (as-if-it-was with-none) links)))
              "that is what it would be if there had been nothing in it then")
          (testing "and does so again once that is taken in thought"
            (let [state (visit world {:at hook :has false}) way (conj to-door on)]
              (is (< 0.5 (through state way nil)
                     (through state way (links-by-reading state passed)))))))))))

;; ---- what the agent does ----

(deftest what-the-agent-had-is-told-but-not-taken-for-what-it-has
  ;; it senses that itself. Taken over, a way would be open to it that is not
  (doseq [[name {:keys [door past-door] :as world}] errands]
    (testing name
      (let [[on beyond] past-door
            state (visit world {:at door :has false})
            passed (rows world (led door beyond))
            {:keys [feature-overlay provenance]} (recalled state passed)
            had (select-keys (looks world {:at door :has true}) [:hand])
            belief (believed state (by-reading state passed))
            was (assoc (during (peek passed) door beyond) (count (:moments state)) door)
            through (fn [belief]
                      (at state (ahead state (as-it-was state belief was) [on])
                          (place world beyond)))]
        (is (= had (:agent feature-overlay)))
        (is (= #{(:ep-id (peek passed))} (:agent (:feature-overlay provenance))))
        (is (every? #(= [:look] (keys %)) (vals (:places feature-overlay)))
            "and it is not what a place shows")
        (is (every? empty? (map :overlay belief)))
        (is (every? #(= #{:places :links} (set (keys (:recalled %)))) (filter :place belief)))
        (is (< (through belief) 0.05))
        (is (< 0.5 (through (mapv #(assoc-in % [:overlay :agent] had) belief)))
            "that is what it would be")))))

;; ---- which episodes tell it ----

(defn- without-raw-entries "The state with all but the last look gone from what was sensed."
  [state]
  (let [cut #(update % :log (fn [log] (conj (vec (repeat (dec (count log)) nil)) (peek log))))]
    (-> (dissoc state :thought) cut (update :others (partial mapv cut)))))

(deftest what-is-not-known-any-more-is-left-out-and-told
  (doseq [[name {:keys [lift use] :as world}] worlds]
    (testing name
      (let [state (begun world lift)
            kept (take-last 14 (rows world any?))
            ids (fn [rows] (into #{} (map :ep-id) rows))
            also (fn [change] (map #(change (update % :ep-id str " again")) kept))
            unknown (fn [told]
                      (map (:provenance told) [:unknown-places :unknown-looks :unknown-signals]))
            told (recalled state kept)
            open (fn [told] (- 1.0 (reduce + (vals (:place-priors told)))))]
        (is (= [#{} #{} #{}] (unknown told)))
        (is (close? (/ 1.0 15.0) (open told)))
        (testing "a step that the state does not have, or that has no moment"
          (doseq [change [#(update-in % [:payload :moment] + 5000)
                          #(update % :payload dissoc :moment)]
                  :let [others (also change)
                        rows (concat kept others)
                        with (recalled state rows)]]
            (is (= (repeat 3 (ids others)) (unknown with)))
            (is (= (map keys (map told [:place-priors :link-priors]))
                   (map keys (map with [:place-priors :link-priors]))))
            (is (= (:places (:feature-overlay told)) (:places (:feature-overlay with))))
            (is (close? (/ 15.0 29.0) (open with)) "what they had is left open")
            (is (close? 1.0 (weight (ahead state (believed state (by-reading state rows))
                                           [use]))))))
        (testing "what came at a moment of which the raw entry is gone"
          (let [cut (without-raw-entries state)
                {:keys [place-priors link-priors feature-overlay]} (recalled cut kept)]
            (is (= (:place-priors told) place-priors) "it is known where that was")
            (is (= {} link-priors))
            (is (= {} (:places feature-overlay))
                "a place may have shown something else since")
            (is (= [#{} #{} (ids kept)] (unknown (recalled cut kept))))))
        (testing "all of it, if the agent has lived nothing yet"
          (let [kept (take-last 32 (rows world any?))
                belief (frames/place-belief frames/nothing)
                told (recalled frames/nothing kept)]
            (is (= [{} {:places {} :agent {}} {}]
                   (map told [:place-priors :feature-overlay :link-priors])))
            (is (= (repeat 3 (ids kept)) (unknown told)))
            (is (identical? belief (wc/hydrate-belief belief
                                                      (by-reading frames/nothing kept))))))))))

(deftest each-item-tells-which-episodes-it-is-from
  (doseq [[name {:keys [lift floors use] :as world}] worlds]
    (testing name
      (let [state (begun world lift)
            kept (take-last 32 (filter :row (second (known world))))
            {:keys [place-priors feature-overlay link-priors provenance]}
            (recalled state (map :row kept))
            ids (fn [told?] (into #{} (comp (filter told?) (map (comp :ep-id :row))) kept))
            [here one] (map (partial place world) [lift (first floors)])
            used (ids #(and ((led lift (first floors)) %) (= use (:signal %))))
            same (fn [a b] (= (set (keys a)) (set (keys b))))]
        (is (same place-priors (:place-priors provenance)))
        (is (same link-priors (:link-priors provenance)))
        (is (same (:places feature-overlay) (:places (:feature-overlay provenance))))
        (is (= (ids #(= lift (:at (:from %)))) (get-in provenance [:place-priors here])))
        (is (seq used))
        (is (= used (get-in provenance [:link-priors [here (looks world {:at lift}) use one]])))
        (is (= (into {} (map (juxt #(place world (:at (:w %))) :moment)) (second (known world)))
               (:places (:feature-overlay provenance)))
            "what a place showed last is told by when that was")
        (is (= [#{} #{} #{} #{}]
               (map provenance [:unknown-places :unknown-looks :unknown-signals
                                :this-visit])))))))

(deftest the-order-of-the-episodes-does-not-matter
  (doseq [[name {:keys [alike] :as world}] both]
    (testing name
      (let [state (begun world (first alike))
            often (cycle [1 3 2])
            kept (vec (take-last 32 (map #(assoc %1 :repeat-count %2) (rows world any?) often)))
            told (recalled state kept)]
        (is (every? seq (map told [:place-priors :link-priors])) "something was recalled")
        (doseq [seed (range 4)
                :let [r (rng/make-rng seed)
                      at (into {} (for [{:keys [ep-id]} kept] [ep-id (rng/next-int! r 1000000)]))
                      in-another (vec (sort-by (comp at :ep-id) kept))
                      other (recalled state in-another)]]
          (is (not= kept in-another))
          (is (= told other))
          (is (= (believed state (by-reading state kept))
                 (believed state (by-reading state in-another)))))))))

;; ---- what a signal is called ----

(def ^:private met-otherwise
  "The state after three visits to one frame, and the steps of the second. All lay otherwise
  then than at first, so the agent had other signals for the same ways. At last it did
  something that no rule names. In the third visit all lies as at first."
  (memoize
   (fn [[moves names]]
     (let [{:keys [with walk]} (@#'turned/met-again moves names)
           walk (vec (take 31 walk))
           [state steps]
           (reduce (fn [[state steps] [signal at]]
                     (let [now {:shows {:look (walks/pattern at)}}
                           {:keys [state evidence]}
                           (frames/observe-transition state (assoc now :signal signal) {})
                           moment (:moment evidence)
                           {was :at before :now} (peek steps)
                           row {:ep-id (str "e" moment) :end-tick moment :action-or-option signal
                                :payload (assoc now :moment moment :before before)}]
                       [state (conj steps (cond-> {:at at :now now :moment moment}
                                            was (assoc :was was :signal signal :row row)))]))
                   [with []] (conj walk [:other (second (peek walk))]))]
       [(walks/lived state (walks/wandered (@#'turned/world moves [1 1]) 7 10)) steps]))))

(deftest a-signal-is-told-by-what-it-is-called-where-it-was-given
  (doseq [[name [_ names :as domain]] @#'turned/domains]
    (testing name
      (let [[state steps] (met-otherwise domain)
            steps (pop steps)
            called (into {} (map (juxt :at #(frames/place-ref state (:moment %)))) steps)
            led (fn [by] (into #{} (for [{:keys [was signal at]} (rest steps)]
                                     [(called was) (by signal) (called at)])))
            {:keys [link-priors provenance]} (recalled state (keep :row steps))]
        (is (not= (led identity) (led names)) "it did something else then")
        (is (= (led names) (into #{} (map (fn [[from _ signal to]] [from signal to]))
                                 (keys link-priors))))
        (is (= #{} (:unknown-signals provenance)))))))

(deftest an-act-that-has-no-name-there-makes-no-link
  ;; the others are called otherwise where it was given, so it may be called anything there
  (doseq [[name domain] @#'turned/domains]
    (testing name
      (let [[state steps] (met-otherwise domain)
            {:keys [signal moment] {:keys [ep-id] :as row} :row} (peek steps)
            {:keys [place-priors link-priors provenance]} (recalled state [row])]
        (is (= [:other :other] [signal (:action-or-option row)]))
        (is (= {(frames/place-ref state (dec moment)) 0.5} place-priors)
            "it is known where that was")
        (is (= [{} #{ep-id}] [link-priors (:unknown-signals provenance)]))))))

(deftest a-signal-is-unknown-if-its-step-is
  ;; then nothing tells what it is called now, and it makes no link
  (doseq [[name {:keys [lift floors use] :as world}] worlds]
    (testing name
      (let [state (begun world lift)
            [here there] (map (partial place world) [lift (first floors)])
            {:keys [ep-id] :as row} (first (rows world (led lift (first floors))))
            moment (get-in row [:payload :moment])
            of (fn [state row]
                 (let [{:keys [link-priors provenance]} (recalled state [row])]
                   [link-priors (:unknown-signals provenance)]))]
        (is (= [{[here (looks world {:at lift}) use there] 0.5} #{}] (of state row)))
        (doseq [[why state row]
                [["the state does not have that moment" state
                  (assoc-in row [:payload :moment] 5000)]
                 ["it is not told when that was" state (update row :payload dissoc :moment)]
                 ["another one was given then" state (assoc row :action-or-option :another)]
                 ["it took more than that step" state (assoc row :level 1)]
                 ["what came then is gone" (without-raw-entries state) row]]]
          (testing why
            (is (= [{} #{ep-id}] (of state row)))))
        (testing "nor what the engine can not tell"
          (let [steps frames/steps]
            (doseq [untold [{:signal :unknown} {:from nil}]]
              (with-redefs [frames/steps (fn [& of] (map #(merge % untold) (apply steps of)))]
                (is (= [{} #{ep-id}] (of state row)) untold)))))))))

;; ---- further ahead ----

(deftest what-is-recalled-goes-along-and-adds-no-situations
  (doseq [[name {:keys [lift moves use] :as world}] worlds]
    (testing name
      (let [state (begun world lift)
            signals (conj (vec (keys moves)) use)
            steps (filter :row (second (known world)))
            last-led (vals (into {} (map (juxt (comp :at :w) :row)) steps))
            {:keys [reading] :as from} (best (believed state))
            told (some #(when (= reading (:reading %)) (:recalled %))
                       (believed state (by-reading state last-led)))
            after (fn [h]
                    (mapcat #(:hypotheses (frames/generative-step state [(assoc h :weight 1.0)] %
                                                                  {:hypotheses 2}))
                            signals))
            situations (fn [from]
                         (loop [edge [from] seen #{} n 0]
                           (if (= n 3)
                             seen
                             (let [next (into #{} (comp (filter :place)
                                                        (map #(dissoc % :weight :applied-rules)))
                                              (mapcat after edge))]
                               (recur (remove seen next) (into seen next) (inc n))))))
            plain (situations from)
            with (situations (assoc from :recalled told))]
        (is (= (count last-led) (count (:places told))) "it is told of all places")
        (is (every? #(identical? told (:recalled %)) with) "it is handed on as it is")
        (is (not-any? #(contains? % :recalled) plain))
        (is (not-any? #(contains? % :recalled)
                      (remove :place (after (assoc from :recalled told)))))
        (is (<= (count with) (count plain)))))))

;; ---- when it was, and what it was called then ----

(deftest a-step-is-told-by-its-moment-and-not-by-what-was-believed-then
  ;; when the lift is used for the first time the agent takes that for the same place, which
  ;; shows something else
  (doseq [[name {:keys [use lift] :as world}] worlds]
    (testing name
      (let [state (begun world lift)
            here (place world lift)
            used? #(and (= lift (:at (:from %))) (= use (:signal %)))
            {:keys [row w]} (first (filter used? (second (known world))))]
        (is (= [here here] (map #(frames/place-ref state %)
                                [(:state-id row) (get-in row [:payload :to-micro])]))
            "it was said to lead from the lift to the lift")
        (is (= {[here (looks world {:at lift}) use (place world (:at w))] 0.5}
               (:link-priors (recalled state [row])))
            "it led to that floor")))))

(deftest names-alone-tell-nothing
  ;; if they are right they do not tell what the signal is called now, and that they are right
  ;; is told by the moment
  (doseq [[name {:keys [alike] :as world}] both]
    (testing name
      (let [state (begun world (first alike))
            by-name (for [{{:keys [moment]} :payload :as row} (take-last 32 (rows world any?))
                          :let [[from to] (map #(frames/place-ref state %) [(dec moment) moment])]]
                      (-> (assoc row :state-id from)
                          (assoc-in [:payload :to-micro] to)
                          (update :payload dissoc :moment)))
            {:keys [provenance] :as told} (recalled state by-name)]
        (is (every? some? (mapcat (juxt :state-id (comp :to-micro :payload)) by-name)))
        (is (= [{} {:places {} :agent {}} {}]
               (map told [:place-priors :feature-overlay :link-priors])))
        (is (= (into #{} (map :ep-id) by-name) (:unknown-places provenance)))))))

(deftest what-came-in-this-visit-is-not-recalled-as-well
  ;; the belief has all of it. By the name of the best guess it would prove that guess
  (doseq [[name {:keys [alike floors lift use] :as world}] worlds]
    (testing name
      (let [start {:at (first alike) :open false :floor (first floors)}
            [state steps] (gone world (first (known world)) start [use use use])
            own (keep :row steps)
            ids (into #{} (map :ep-id) own)
            belief (frames/place-belief state)
            earlier (take-last 20 (rows world any?))
            of-this-visit (fn [state rows] (:this-visit (:provenance (recalled state rows))))]
        (is (= 3 (count ids)))
        (is (= ids (of-this-visit state own)))
        (is (identical? belief (wc/hydrate-belief belief (by-reading state own))))
        (is (= (recalled state earlier)
               (assoc-in (recalled state (concat own earlier)) [:provenance :this-visit] #{})))
        (is (= #{} (of-this-visit (begun world lift) earlier)))
        (testing "until it is over"
          (let [[state] (gone world state start [])]
            (is (= #{} (of-this-visit state own)))
            (is (seq (:place-priors (recalled state own))))))))))

;; ---- by each way to explain what was lived ----

(defn- by-way "The hypotheses that have a place, by the way to explain what was lived." [belief]
  (group-by #(nth (:reading %) 2) (filter :place belief)))

(def ^:private in-either
  "An agent that knows two frames, which are the same in one part. Three times it was in that
  part of one of them and went on to what it had not found before, and nothing tells in which
  one (`visits-test/story`). Now it is on that way again. `:kept` are the steps of the first
  of these visits, that went on at its `:moments`, and `:on` leads on to what it found."
  (memoize
   (fn [name]
     (let [{:keys [known after]} (@#'visits/story name 0 {})
           {:keys [same on] :as world} (@#'visits/twins name)
           visit (@#'visits/visit world 0 same on)
           [state] (@#'visits/on after {} [(take 2 visit)])
           began (count (:log known))
           shown (fn [look] {:shows {:look look}})]
       {:state (frames/in-thought state)
        :on (rest on)
        :moments (range began (+ began (count visit)))
        :kept (map (fn [moment [_ before] [signal look]]
                     {:ep-id (str "e" moment) :end-tick moment :action-or-option signal
                      :payload (assoc (shown look) :moment moment :before (shown before))})
                   (iterate inc (inc began)) visit (rest visit))}))))

(deftest each-way-recalls-an-episode-where-it-has-it
  ;; by some it was in the one frame and by some in the other, and each place has another name
  (doseq [name (keys @#'visits/twins)]
    (testing name
      (let [{:keys [state moments kept]} (in-either name)
            belief (frames/place-belief state)
            places (fn [reading] (map #(frames/place-ref state reading %) moments))
            frame (memoize (fn [{:keys [reading]}] (first (first (places reading)))))
            hydrate (by-reading state kept)
            hydrate-cut (by-reading (without-raw-entries state) kept)]
        (is (= [true true] (map #(< 0.4 (weight %)) (vals (group-by frame belief))))
            "either frame is as likely")
        (doseq [[{:keys [reading]} :as way] (vals (by-way belief))
                :let [places (places reading)
                      {:keys [place-priors feature-overlay link-priors] :as told} (hydrate reading)
                      cut (hydrate-cut reading)]]
          (is (every? #(= told (hydrate (:reading %))) way) "all its readings tell the same")
          (is (= (zipmap (butlast places) (repeat 0.25)) place-priors (:place-priors cut)))
          (is (= (set places) (set (keys (:places feature-overlay)))))
          (is (= (set (map vector places (rest places)))
                 (set (map (juxt first last) (keys link-priors))))))
        (is (= (hydrate (:reading (best belief))) (recalled state kept))
            "if it is not said by which it is told by the likeliest")))))

(deftest by-each-way-a-place-shows-what-it-did-when-the-agent-was-there-last
  ;; the gate and the hook are not always the same, and by some ways a look was elsewhere
  (doseq [[name {:keys [lift] :as world}] both]
    (testing name
      (let [state (frames/in-thought (begun world lift))
            sensed (into {} (map (juxt :moment #(looks world (:w %) state))) (second (known world)))
            kept (take-last 32 (rows world any?))
            hydrate (by-reading state kept)
            each (for [[{:keys [reading]}] (vals (by-way (frames/place-belief state)))
                       :let [called #(frames/place-ref state reading %)]]
                   [reading (select-keys
                             (into {} (map (juxt called identity)) (sort (keys sensed)))
                             (map called (mapcat #(keys (during % nil nil)) kept)))])]
        (is (< 1 (count (distinct (map second each)))) "not all have the same")
        (doseq [[reading last-there] each
                :let [{:keys [feature-overlay provenance]} (hydrate reading)
                      own (frames/own-senses state reading)]]
          (is (= last-there (:places (:feature-overlay provenance))))
          (is (= (update-vals last-there #(reduce dissoc (sensed %) own))
                 (:places feature-overlay))))))))

(deftest by-each-way-the-agent-is-where-that-has-it
  ;; it is on the same way as then, so by each it is likelier to be in the frame where that was
  (doseq [name (keys @#'visits/twins)]
    (testing name
      (let [{:keys [state moments kept on]} (in-either name)
            likelier (fn [hydrate signals]
                       (let [there (nth moments (inc (count signals)))
                             [with without]
                             (for [hydrate [hydrate nil]]
                               (for [way (vals (by-way (ahead state (believed state hydrate)
                                                              signals)))]
                                 (/ (at state way there) (weight way))))]
                         (map - with without)))]
        (doseq [signals [[] (take 1 on)]]
          (is (every? #(< 0.1 %) (likelier (by-reading state kept) signals)) (vec signals)))
        (is (= #{true false} (set (map pos? (likelier (constantly (recalled state kept)) []))))
            "what is told by one way is not so by another")))))

(deftest each-way-is-asked-once-and-stays-as-likely
  ;; what is recalled does not tell which way is right, as all of them have lived it
  (doseq [name (keys @#'visits/twins) trust [0.0 0.5 1.0]]
    (testing (str name " " trust)
      (let [{:keys [state kept]} (in-either name)
            belief (frames/place-belief state)
            ways (by-way belief)
            hydrate (by-reading state kept trust)
            asked (atom [])
            with (wc/hydrate-belief belief (fn [reading] (swap! asked conj reading)
                                             (hydrate reading)))]
        (is (< 1 (count ways) (count belief)))
        (is (= (count ways) (count (distinct (map #(nth % 2) @asked))) (count @asked)))
        (is (= (keys ways) (keys (by-way with))))
        (is (every? true? (map close? (map weight (vals ways)) (map weight (vals (by-way with))))))
        (is (= (zero? trust) (identical? belief with)))))))

(deftest what-is-the-agents-own-is-told-by-each-way
  ;; by one way what is in the hand is told by the place, and what the others take for the look
  ;; of a place tells of the agent
  (doseq [[name {:keys [lift] :as world}] errands]
    (testing name
      (let [state (begun world lift)
            hydrate (by-reading state (rows world any?))
            readings (map (comp :reading first) (vals (by-way (frames/place-belief state))))
            own #(frames/own-senses state %)]
        (is (= #{#{:hand} #{:look}} (set (map own readings))))
        (doseq [reading readings
                :let [{{:keys [places agent]} :feature-overlay} (hydrate reading)]]
          (is (= (own reading) (set (keys agent))))
          (is (= #{(remove (own reading) [:look :hand])} (set (map keys (vals places))))))))))

;; ---- from the store ----

(defn- asked
  "What the store gives back of some events, from memory or from a file, if it is asked for
  one belief after the other, or a place if that is certain, or more: [entries ..]."
  [kind events beliefs]
  (let [db (when (= :sqlite kind) (sqlite/open ":memory:"))
        store (if db (episodic/sqlite-episodic-store db) (episodic/memory-episodic-store))]
    (try
      (doseq [event events]
        (episodic/append-event! store (merge {:level 0 :first-attempt? true} event)
                                {:named-by 0}))
      (loop [context nil answers [] [now & beliefs] beliefs]
        (if-not now
          answers
          (let [request (cond (map? now) now
                              (:place (first now)) {:state-id (:place (best now)) :belief now}
                              :else {:state-id now})
                {:keys [state entries]}
                (retrieval/retrieve-context store context
                                            (assoc request :tick 2000 :regime-epoch 0))]
            (recur state (conj answers entries) beliefs))))
      (finally (when db (sqlite/close db))))))

(defn- stored "What the store gives back of some events for a place." [kind events place]
  (peek (asked kind events [place])))

(deftest a-step-that-was-stored-tells-the-same
  ;; at the gate, that is opened and shut five times
  (doseq [[name {:keys [gate use floors] :as world}] errands kind [:memory :sqlite]]
    (testing (str name " " kind)
      (let [start {:at gate :open false :floor (first floors)}
            [there steps] (gone world (first (known world)) start (repeat 5 use))
            [state] (gone world there start [])
            here (frames/place-ref state (:moment (first steps)))
            [shut open] (for [open [false true]]
                          (looks world {:at gate :open open :has false} state))
            kept (map #(update % :end-tick + 1000) (keep :row steps))
            entries (stored kind kept here)
            told (recalled state entries)]
        (is (= [1 1 1 1 1] (map :repeat-count entries))
            "when it was is a part of a row, so each tells of one step")
        (is (= {[here shut use here] 0.75 [here open use here] (/ 2.0 3.0)}
               (:link-priors told)))
        (is (= {here (dissoc open :hand)} (:places (:feature-overlay told)))
            "it was opened last")
        (is (= (dissoc (recalled state kept) :provenance)
               (dissoc told :provenance)))))))

(deftest what-another-run-found-is-no-step-of-this-one
  ;; its moments are some here as well, and the same was done then
  (doseq [[name {:keys [lift] :as world}] worlds kind [:memory :sqlite]]
    (testing (str name " " kind)
      (let [state (begun world lift)
            here (place world lift)
            found (for [row (rows world #(= lift (:at (:from %))))]
                    (assoc row :state-id here :cue-sdr [1]))
            asked-by (fn [named-by]
                       (let [request {:state-id here :named-by named-by :cue-bits [1] :features [1]}
                             entries (stored kind found request)]
                         [(into #{} (map :ep-id) entries) (recalled state entries)]))
            [own steps] (asked-by 0)
            [ids {:keys [provenance] :as told}] (asked-by 1000)]
        (is (seq (:link-priors steps)) "if it was this one they are")
        (is (= own ids) "it is recalled, as it looked the same there")
        (is (= [{} {:places {} :agent {}} {}]
               (map told [:place-priors :feature-overlay :link-priors])))
        (is (= [ids ids] (map provenance [:unknown-places :unknown-signals])))))))

(deftest each-place-where-the-agent-may-be-is-recalled
  ;; Two places look the same, and nothing tells yet at which the agent is. If only one was
  ;; asked for, all that is recalled would say that it is there
  (doseq [[name {:keys [alike] :as world}] worlds kind [:memory :sqlite]]
    (testing (str name " " kind)
      (let [state (begun world (first alike))
            belief (frames/place-belief state)
            [one other :as places] (map (partial place world) alike)
            likelier (fn [place]
                       (mapv #(cond-> % (= place (:place %)) (update :weight * 1.1)) belief))
            kept (rows world any?)
            may-be (set (keep :place belief))
            of (fn [rows] (frequencies (filter may-be (map :state-id rows))))
            share (quot 32 (count may-be))
            [entries again] (map #(peek (asked kind kept [(likelier %)])) places)
            {:keys [place-priors feature-overlay]} (recalled state entries)]
        (is (= places (map (comp :place best likelier) places)))
        (is (every? (fn [[place n]] (<= (min share n) (get (of entries) place 0))) (of kept))
            "each has as much of it as there is, up to its share")
        (is (= (min 32 (reduce + (vals (of kept)))) (count entries)) "and no room is left")
        (is (= (set (map :ep-id entries)) (set (map :ep-id again)))
            "whichever is thought to be likelier")
        (is (every? pos? (map #(get place-priors % 0.0) places)))
        (is (every? #(contains? (:places feature-overlay) %) places))))))

(deftest no-place-is-crowded-out-by-another
  ;; the agent was at one much more often, and lately
  (doseq [[name {:keys [alike] :as world}] worlds kind [:memory :sqlite]]
    (testing (str name " " kind)
      (let [[one other] (map (partial place world) alike)
            at (fn [place n since]
                 (for [i (range n)]
                   {:ep-id (str place i) :state-id place :action-or-option i :tick (+ since i)}))
            kept (concat (at other 20 0) (at one 40 1000))
            split [{:place one :weight 0.9} {:place other :weight 0.1}]
            from (fn [rows] (frequencies (map :state-id rows)))
            [certain unsure sure] (map from (asked kind kept [(take 1 split) split one]))]
        (is (= {one 32} certain sure))
        (is (= {one 16 other 16} unsure)
            "also if the working context was full of the other before")
        (testing "and what one place leaves is for the others"
          (is (= {one 29 other 3}
                 (from (peek (asked kind (concat (at other 3 0) (at one 40 1000)) [split])))))
          (is (= {one 3 other 29}
                 (from (peek (asked kind (concat (at one 3 0) (at other 40 1000)) [split]))))))))))

(deftest what-more-than-one-step-did-is-not-taken-for-what-a-signal-did
  ;; an option may be called like a signal, also like the one that was given last in it
  (doseq [[name {:keys [lift floors use] :as world}] worlds kind [:memory :sqlite]]
    (testing (str name " " kind)
      (let [state (begun world lift)
            [here there] (map (partial place world) [lift (first floors)])
            {:keys [moment]} (:payload (first (rows world (led lift (first floors)))))
            option {:tick 1000 :level 1 :kind :option-terminated :option use :duration 4
                    :state-id here :to-micro there}]
        (doseq [event [option (assoc option :payload {:moment moment})]
                :let [[{:keys [ep-id state-id action-or-option]} :as entries]
                      (stored kind [event] here)
                      {:keys [provenance] :as told} (recalled state entries)]]
          (is (= [1 here use] [(count entries) state-id action-or-option]))
          (is (= [{} {:places {} :agent {}} {}]
                 (map told [:place-priors :feature-overlay :link-priors])))
          (is (= [#{ep-id} #{ep-id}]
                 (map provenance [:unknown-places :unknown-signals]))))))))
