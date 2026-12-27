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

(defn- visit
  "The state when one more visit has begun at `w` and gone on by some signals."
  [world w & signals]
  (first (gone world (first (known world)) w signals)))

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

(defn- recalled "What some rows tell in a state, trusted so much." [state rows & [trust]]
  (let [trust (double (or trust 1.0))
        weights [(Math/log (- 2.0 trust)) (if (zero? trust) -1000.0 (Math/log trust))]]
    (wc/hydrate-generative state (wc/rebuild-overlay rows {:blend-log-weights weights}))))

(defn- believed
  "Where the agent may be, with what is recalled if that is given."
  [state & [told]]
  (wc/hydrate-belief (frames/place-belief state) told))

(defn- ahead
  "What is believed after some more signals, none of them given."
  [state belief signals]
  (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {})))
          belief signals))

(defn- weight [belief] (reduce + 0.0 (map :weight belief)))

(defn- best "The likeliest hypothesis, as if it was certain." [belief]
  (assoc (apply max-key :weight belief) :weight 1.0))

(defn- at "How likely the agent is at a place." [belief place]
  (weight (filter #(= place (:place %)) belief)))

(defn- shown "How likely a place shows a look while the agent is there." [belief place look]
  (/ (reduce + 0.0 (for [{:keys [weight features] :as h} belief :when (= place (:place h))]
                     (* weight (get-in features [:look look] 0.0))))
     (at belief place)))

(defn- close? [a b] (< (abs (- (double a) (double b))) 1.0e-9))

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
                       (let [told (when recall? (recalled state (take-last 32 kept) 0.5))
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

(deftest without-trust-nothing-is-changed
  (doseq [[name {:keys [alike] :as world}] worlds]
    (testing name
      (let [state (begun world (first alike))
            belief (frames/place-belief state)
            told (recalled state (rows world any?) 0.0)
            {:keys [trust place-priors feature-overlay link-priors]} told]
        (is (= 0.0 trust))
        (is (every? seq [place-priors (:places feature-overlay) link-priors])
            "something was recalled")
        (is (identical? belief (wc/hydrate-belief belief told)))
        (is (identical? belief (wc/hydrate-belief belief (recalled state [])))
            "nor is it if nothing is recalled")))))

(deftest what-is-trusted-is-a-part-of-it
  (doseq [[name {:keys [alike] :as world}] worlds trust [0.25 0.5 1.0]]
    (testing (str name " " trust)
      (let [state (begun world (first alike))
            open {:place nil :weight 0.2 :features {} :overlay {}}
            somewhere (mapv #(update % :weight * 0.8) (frames/place-belief state))
            told (recalled state (rows world any?) trust)
            with (wc/hydrate-belief (conj somewhere open) told)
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
            of (fn [there] (recalled state (rows world #(= there (:at (:from %))) 3)))
            by (fn [there] (believed state (of there)))]
        (is (< 0.9 (/ (at (believed state) one) (at (believed state) other)) 1.1)
            "either is as likely by what is seen")
        (is (< 0.7 (at (by (first alike)) one)))
        (is (< 0.7 (at (by (second alike)) other)))))))

;; ---- what a place shows ----

(deftest a-gate-is-in-thought-as-it-was-when-last-recalled
  (doseq [[name {:keys [use lift floors gate past-gate to-gate round] :as world}] worlds
          open [true false]]
    (testing (str name ", open: " open)
      (let [[found other] (for [open [open (not open)]]
                            (:look (looks world {:at gate :open open})))
            here (place world gate)
            row (peek (rows world (came world open)))
            start {:at lift :open (not open) :floor (first floors)}
            state (visit world start)
            told (recalled state [row])
            in-thought (fn [signals] (ahead state (believed state told) signals))]
        (is (= {:look found} (get-in told [:feature-overlay :places here])))
        (is (< 0.3 (shown (ahead state (believed state) to-gate) here found) 0.7)
            "nothing else tells how it is")
        (is (< 0.95 (shown (in-thought to-gate) here found)))
        (is ((if open < >) 0.3 (at (in-thought (conj to-gate (first past-gate)))
                                   (place world (second past-gate))))
            "so a plan may count on it")
        (testing "what is changed in thought is so from then on"
          (is (< 0.9 (shown (in-thought (into (conj to-gate use) round)) here other))))
        (testing "what is seen in this visit counts instead"
          (let [there (apply visit world start to-gate)
                away (apply visit world start (conj to-gate (first round)))]
            (doseq [[state signals] [[there round] [away (rest round)]]
                    :let [belief (believed state (recalled state [row]))]]
              (is (< 0.95 (shown (ahead state belief signals) here other))))))))))

(deftest what-is-recalled-of-a-place-is-what-was-sensed-last
  ;; also if that was before a signal: the one that led on tells that the gate was open
  (doseq [[name {:keys [gate past-gate lift] :as world}] worlds]
    (testing name
      (let [state (begun world lift)
            here (place world gate)
            told (fn [rows]
                   (let [{:keys [feature-overlay provenance]} (recalled state rows)]
                     [(get-in feature-overlay [:places here])
                      (get-in provenance [:feature-overlay :places here])]))
            shut (first (rows world (came world false)))
            through (first (rows world (led gate (second past-gate))))
            later (assoc shut :end-tick (inc (:end-tick through)))]
        (is (< (:end-tick shut) (:end-tick through)))
        (is (= [(looks world {:at gate :open true}) #{(:ep-id through)}]
               (told [shut through])))
        (is (= [(looks world {:at gate :open false}) #{(:ep-id shut)}]
               (told [later through])))))))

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
            told (recalled state used)
            plain (ahead state (believed state) [use])
            belief (ahead state (believed state told) [use])]
        (is (= {[here (looks world from) use one] (/ n (+ 1.0 n))} (:link-priors told))
            "one more time is left open")
        (is (< 0.25 (/ (at plain one) (at plain other)) 4.0)
            "it is known that it leads to both")
        (is (< 5.0 (/ (at belief one) (at belief other))))
        (is (close? 1.0 (weight belief)))
        (testing "until it did so in this visit"
          (let [back ({[1 1] [:b] [3 0] [:d :d]
                       [3] [:before :before :before] [5] (repeat 5 :before)} other-floor)
                state (apply visit world from use back)
                [with without] (for [told [(recalled state used) nil]]
                                 (at (ahead state (believed state told) [use]) one))]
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
                      :let [p (+ (if (= x to) 0.75 0.0) (* 0.25 (at plain x)))]
                      :when (not (close? p (at belief x)))]
                  [signal to x p (at belief x)])]
      (is (= [] (take 3 wrong)) (str name " " here)))))

(deftest what-is-recalled-of-a-signal-counts-only-as-it-was-then
  (testing "it did not lead through the gate while that was shut"
    (doseq [[name {:keys [gate past-gate floors] :as world}] worlds]
      (testing name
        (let [[on beyond] past-gate
              bumped (rows world #(and ((led gate gate) %) (= on (:signal %))) 3)
              state (visit world {:at gate :open true :floor (first floors)})
              told (dissoc (recalled state (take 1 bumped)) :place-priors)
              [[from _ signal to] p] (first (:link-priors told))
              if-open {[from (looks world {:at gate :open true}) signal to] p}
              through (fn [told]
                        (at (ahead state (believed state told) [on]) (place world beyond)))]
          (is (= 0.75 p))
          (is (< 0.6 (through nil)) "it is open now")
          (is (close? (through nil) (through told)))
          (is (< (through (assoc told :link-priors if-open)) 0.25)
              "that is what it would be if it had been open")))))
  (testing "it led through the door with what was in hand"
    (doseq [[name {:keys [hook door past-door to-door] :as world}] errands]
      (testing name
        (let [[on beyond] past-door
              state (visit world {:at door :has false})
              told (dissoc (recalled state (take 1 (rows world (led door beyond) 3)))
                           :place-priors)
              [[from _ signal to] p] (first (:link-priors told))
              if-empty {[from (looks world {:at door :has false}) signal to] p}
              through (fn [state signals told]
                        (at (ahead state (believed state told) signals) (place world beyond)))]
          (is (= 0.75 p))
          (is (< (through state [on] nil) 0.05) "there is nothing in it now")
          (is (close? (through state [on] nil) (through state [on] told)))
          (is (< 0.5 (through state [on] (assoc told :link-priors if-empty)))
              "that is what it would be if there had been nothing in it then")
          (testing "and does so again once that is taken in thought"
            (let [state (visit world {:at hook :has false}) way (conj to-door on)]
              (is (< 0.5 (through state way nil) (through state way told))))))))))

;; ---- what the agent does ----

(deftest what-the-agent-had-is-told-but-not-taken-for-what-it-has
  ;; it senses that itself. Taken over, a way would be open to it that is not
  (doseq [[name {:keys [door past-door] :as world}] errands]
    (testing name
      (let [[on beyond] past-door
            state (visit world {:at door :has false})
            passed (rows world (led door beyond))
            {:keys [feature-overlay provenance] :as told} (recalled state passed)
            had (select-keys (looks world {:at door :has true}) [:hand])
            belief (believed state told)
            through (fn [belief] (at (ahead state belief [on]) (place world beyond)))]
        (is (= had (:agent feature-overlay)))
        (is (= #{(:ep-id (peek passed))} (:agent (:feature-overlay provenance))))
        (is (every? #(= [:look] (keys %)) (vals (:places feature-overlay)))
            "and it is not what a place shows")
        (is (every? empty? (map :overlay belief)))
        (is (every? #(= #{:places :links} (set (keys (:recalled %)))) belief))
        (is (< (through belief) 0.05))
        (is (< 0.5 (through (mapv #(assoc-in % [:overlay :agent] had) belief)))
            "that is what it would be")))))

;; ---- which episodes tell it ----

(deftest what-is-not-known-any-more-is-left-out-and-told
  (doseq [[name {:keys [lift use] :as world}] worlds]
    (testing name
      (let [state (begun world lift)
            kept (rows world any?)
            row (update (peek kept) :payload dissoc :moment)
            there (get-in row [:payload :to-micro])
            ids (fn [rows] (into #{} (map :ep-id) rows))]
        (testing "a name, but not one that was not told"
          (let [gone [[0 5000] [5000 5000] [0 [0 [:nowhere]]] [0 [:nowhere]] 7 ["basin" 3]
                      :room nil]
                named (fn [what path]
                        (map-indexed #(assoc-in (assoc row :ep-id (str what %1)) path %2) gone))
                all (concat (take-last 14 kept) (named "from" [:state-id])
                            (named "to" [:payload :to-micro]))
                {:keys [place-priors feature-overlay link-priors provenance] :as told}
                (recalled state all)
                called (fn [name] (try (frames/place-ref state name) (catch Exception _ nil)))]
            (is (= (into {} (map-indexed (fn [i name] [name #{(str "from" i) (str "to" i)}])
                                         (butlast gone)))
                   (:unknown-places provenance)))
            (is (every? #(= % (called %))
                        (concat (keys place-priors) (keys (:places feature-overlay))
                                (mapcat (juxt first peek) (keys link-priors)))))
            (is (close? (/ 22.0 30.0) (reduce + (vals place-priors)))
                "what they had is left open")
            (is (= [(/ 1.0 9.0)]
                   (vals (:link-priors
                          (recalled state (cons row (named "to" [:payload :to-micro]))))))
                "also of a signal: it led to a place that is known once in eight times")
            (is (close? 1.0 (weight (ahead state (believed state told) [use]))))))
        (testing "a moment that the state does not have"
          (let [later (assoc-in (assoc row :ep-id "later") [:payload :moment] 5000)]
            (is (= {(:state-id row) #{"later"} there #{"later"}}
                   (:unknown-places (:provenance (recalled state [later])))))))
        (testing "what looks like nothing that is known"
          (let [new (-> (assoc row :ep-id "new" :end-tick 1000)
                        (assoc-in [:payload :shows :look] (walks/pattern :never-met)))
                before (recalled state (take-last 14 kept))
                after (recalled state (concat (take-last 14 kept) [new]))]
            (is (= #{"new"} (:unknown-looks (:provenance after))))
            (is (contains? (:places (:feature-overlay before)) there))
            (is (not (contains? (:places (:feature-overlay after)) there))
                "what it showed before that is not what it showed last")))
        (testing "all of it, if the agent has lived nothing yet"
          (let [kept (take-last 32 kept)
                {:keys [provenance] :as told} (recalled frames/nothing kept)
                belief (frames/place-belief frames/nothing)]
            (is (= [{} {:places {} :agent {}} {}]
                   (map told [:place-priors :feature-overlay :link-priors])))
            (is (= (ids kept) (:unknown-looks provenance)
                   (reduce into #{} (vals (:unknown-places provenance)))))
            (is (identical? belief (wc/hydrate-belief belief told)))))))))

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
        (is (every? #(= 1 (count %)) (vals (:places (:feature-overlay provenance))))
            "what a place showed last is told by one")
        (is (= [{} #{} #{}]
               (map provenance [:unknown-places :unknown-looks :this-visit])))))))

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
          (is (= (believed state told) (believed state other))))))))

;; ---- further ahead ----

(deftest what-is-recalled-goes-along-and-adds-no-situations
  (doseq [[name {:keys [lift moves use] :as world}] worlds]
    (testing name
      (let [state (begun world lift)
            signals (conj (vec (keys moves)) use)
            steps (filter :row (second (known world)))
            last-led (vals (into {} (map (juxt (comp :at :w) :row)) steps))
            from (best (believed state))
            told (:recalled (first (believed state (recalled state last-led))))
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
            {:keys [row w]} (first (filter used? (second (known world))))
            by-name (update row :payload dissoc :moment)
            links (fn [row] (:link-priors (recalled state [row])))
            link (fn [to] {[here (looks world {:at lift}) use to] 0.5})]
        (is (= [here here] (map #(frames/place-ref state %)
                                [(:state-id row) (get-in row [:payload :to-micro])]))
            "it was said to lead from the lift to the lift")
        (is (= (link (place world (:at w))) (links row)) "it led to that floor")
        (is (= (link here) (links by-name)) "without its moment that would not be known")))))

(deftest names-tell-the-same-as-soon-as-they-are-right
  (doseq [[name {:keys [alike] :as world}] both]
    (testing name
      (let [state (begun world (first alike))
            kept (take-last 32 (rows world any?))
            by-name (for [{{:keys [moment]} :payload :as row} kept
                          :let [[from to] (map #(frames/place-ref state %) [(dec moment) moment])]]
                      (-> (assoc row :state-id from)
                          (assoc-in [:payload :to-micro] to)
                          (update :payload dissoc :moment)))
            told (recalled state kept)]
        (is (every? seq (map told [:place-priors :link-priors])) "something was recalled")
        (is (= told (recalled state by-name)))))))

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
        (is (identical? belief (wc/hydrate-belief belief (recalled state own))))
        (is (= (recalled state earlier)
               (assoc-in (recalled state (concat own earlier)) [:provenance :this-visit] #{})))
        (is (= #{} (of-this-visit (begun world lift) earlier)))
        (testing "until it is over"
          (let [[state] (gone world state start [])]
            (is (= #{} (of-this-visit state own)))
            (is (seq (:place-priors (recalled state own))))))))))

;; ---- from the store ----

(defn- stored
  "What the store gives back of some events for a place, from memory or from a file."
  [kind events place]
  (let [db (when (= :sqlite kind) (sqlite/open ":memory:"))
        store (if db (episodic/sqlite-episodic-store db) (episodic/memory-episodic-store))
        request {:tick 2000 :state-id place :regime-epoch 0}]
    (try
      (doseq [event events]
        (episodic/append-event! store (merge {:level 0 :first-attempt? true} event)
                                {:named-by 0}))
      (vec (:entries (retrieval/retrieve-context store nil request)))
      (finally (when db (sqlite/close db))))))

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
            by-name (map #(update % :payload dissoc :moment) kept)]
        (doseq [[what rows often] [["by moment" kept [1 1 1 1 1]] ["by name" by-name [2 3]]]
                :let [entries (stored kind rows here)
                      told (recalled state entries)]]
          (testing what
            (is (= often (sort (map :repeat-count entries)))
                "what was sensed is a part of a row, so one tells of one change")
            (is (= {[here shut use here] 0.75 [here open use here] (/ 2.0 3.0)}
                   (:link-priors told)))
            (is (= {here (dissoc open :hand)} (:places (:feature-overlay told)))
                "it was opened last")
            (is (= (dissoc (recalled state rows) :provenance)
                   (dissoc told :provenance)))))))))

(deftest what-more-than-one-step-did-is-not-taken-for-what-a-signal-did
  ;; an option is stored with the place where it ended, and may be called like a signal
  (doseq [[name {:keys [gate lift use] :as world}] worlds kind [:memory :sqlite]]
    (testing (str name " " kind)
      (let [state (begun world lift)
            [here from] (map (partial place world) [lift gate])
            option {:tick 1000 :level 1 :kind :option-terminated :option use :duration 4
                    :from-micro from :to-micro here}
            [{:keys [state-id action-or-option]} :as entries] (stored kind [option] here)
            told (recalled state entries)]
        (is (= [1 here use] [(count entries) state-id action-or-option]))
        (is (= [{here 0.5} {:places {} :agent {}} {}]
               (map told [:place-priors :feature-overlay :link-priors])))))))
