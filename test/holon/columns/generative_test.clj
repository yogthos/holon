(ns holon.columns.generative-test
  "What the agent foretells is what it learns by: a look is as likely as the engine
  takes it to be once it comes. And a place is called by a moment when the agent was
  there, whatever was found out about its frame since."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-inference :as inference]
            [holon.columns.frame-topology :as topology]
            [holon.columns.looks :as looks]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

;; ---------------------------------------------------------------- two domains

;; In each some places look the same, one signal leads from one frame into another, and
;; at one place the same signal only changes what is seen there, and changes it back.

(def ^:private house
  "Two rooms with stairs from [1 1] to [0 2], and a lamp at [0 1] of the first. Two of its places are bare."
  (let [rooms [(set (for [x (range 3) y (range 2)] [x y])) (set (for [x (range 2) y (range 3)] [x y]))] moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}]
    {:from {:in 0 :at [0 0] :on 0} :signals [:a :b :c :d :e]
     :see (fn [{:keys [in at on]}] (case [in at] [0 [0 1]] [:lamp on] ([0 [0 0]] [0 [2 1]]) :bare [in at]))
     :leads (fn [{:keys [in at] :as w} signal]
              (if (= :e signal)
                (case [in at] [0 [0 1]] (update w :on #(- 1 %)) [0 [1 1]] (assoc w :in 1 :at [0 2]) [1 [0 2]] (assoc w :in 0 :at [1 1]) w)
                (let [to (mapv + at (moves signal))] (if ((rooms in) to) (assoc w :at to) w))))}))

(def ^:private numbers
  "Numbers from 0 to 4, of which only the square modulo 6 is seen, so that 2 looks like
  4. 3 may be written in two ways. From 1 it goes to the powers of 2, by their exponents:
  there the same signals do something else to what is seen."
  {:from {:in :numbers :at 0 :on 0} :signals [:next :before :other]
   :see (fn [{:keys [in at on]}] (cond (= in :powers) [:power at] (= 3 at) [:three on] :else [:square (mod (* at at) 6)]))
   :leads (fn [{:keys [in at] :as w} signal]
            (case signal
              :next (assoc w :at (min (inc at) (if (= in :powers) 2 4)))
              :before (assoc w :at (max (dec at) 0))
              :other (case [in at] [:numbers 3] (update w :on #(- 1 %)) [:numbers 1] (assoc w :in :powers :at 0) [:powers 0] (assoc w :in :numbers :at 1) w)))})

(def ^:private worlds {"rooms" house "algebra" numbers})

(defn- sensed [{:keys [see]} w] (walks/pattern (see w)))
(defn- at "A place of a world, whatever it shows now." [w] (dissoc w :on))
(defn- lived "The states along a walk, one for each moment." [world state walk]
  (vec (rest (reductions (fn [state [signal w]] (frames/observe state signal (sensed world w))) state walk))))
(defn- close? [a b] (< (abs (- (double a) (double b))) 1.0e-6))

;; ------------------------------------------------------- one mechanic for both

(deftest what-is-foretold-is-what-it-costs-when-it-comes
  (doseq [[name {:keys [signals] :as world}] worlds]
    (testing name
      (let [walk (walks/wandered world 2 90) states (mapv #(assoc % :next-fit 1000000 :again 1000000) (lived world frames/nothing walk)) ; only what the step itself costs is asked
            asked (for [moment (range 5 91 17) signal signals :let [state (states moment) all (keys (:looks (:looks state)))]]
                    (let [{:keys [hypotheses]} (frames/generative-step state (frames/place-belief state) signal {})]
                      [hypotheses (for [look (conj (vec all) :never-met)
                                        :let [comes (Math/exp (:log-likelihood (frames/observe-transition state {:signal signal :shows {:look (if (= :never-met look) (walks/pattern :never-met) (looks/pattern (:looks state) look))}} {}))) [named open] (walks/look-told state hypotheses all look)]]
                                    [moment signal look named comes open])]))]
        (is (every? (fn [[hypotheses]] (close? 1.0 (reduce + (map :weight hypotheses)))) asked) "all that may come together")
        (is (= [] (take 3 (remove (fn [[_ _ _ named comes open]] (<= (- named 1.0e-6) comes (+ named open 1.0e-6))) (mapcat second asked)))) "[moment signal look foretold costs left-open]")
        (is (every? (fn [[_ looks]] (let [open (peek (first looks)) all (reduce + (map #(nth % 4) looks))] (<= (- 1.0 open 1.0e-6) all (+ 1.0 1.0e-6)))) asked) "and so may all that comes")
        (is (< (reduce max (map (comp peek first second) (take-last (count signals) asked))) 0.05) "in the end next to nothing is left open")))))

(deftest what-the-agent-finds-first-adds-up-to-one
  ;; also when it finds itself somewhere, and by each sense: any look that it knows, or one that it never met.
  ;; Each way to explain what was sensed has guesses enough, so that hardly anything is missing as it was left out
  (doseq [[name {:keys [from signals leads] :as world}] worlds of [[:look] [:look :sign] [:look :hand]]]
    (testing (str name " " of)
      (let [tell (fn [signal look sign] (let [[_ more] of] {:signal signal :shows (cond-> {:look look} (= :sign more) (assoc :sign sign)) :agent (if (= :hand more) {:hand sign} {})})) signs (map walks/pattern [:one :other])
            state (reduce (fn [state [[signal w] sign]] (:state (frames/observe-transition state (tell signal (sensed world w) sign) {:asked {:rules 0 :ties 0 :readings 0}}))) (assoc frames/nothing :next-fit 1000000 :enough 64) (map vector (walks/wandered world 2 24) (cycle signs)))
            known (fn [sense] (let [looks (get-in state [:senses sense])] (map #(looks/pattern looks %) (keys (:looks looks)))))]
        (doseq [signal (cons nil signals)]
          (let [all (reduce + (for [look (conj (known :look) (walks/pattern :never-met)) sign (if (next of) (conj (known (peek of)) (walks/pattern :nor-this)) [nil])] (Math/exp (:log-likelihood (frames/observe-transition state (tell signal look sign) {})))))]
            (is (< 0.999 all 1.000001) signal)))))))

(deftest all-that-may-come-adds-up-to-one-in-thought-too
  ;; also where something is shown that was never met
  (doseq [[name {:keys [signals] :as world}] worlds]
    (let [state (peek (lived world frames/nothing (walks/wandered world 2 40))) ahead (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {})))
          new-there (keep (fn [{:keys [place features] :as h}] (when (and place (get-in features [:look :other])) (assoc h :weight 1.0 :features {:look {:other 1.0}}))) (mapcat #(ahead (frames/place-belief state) %) signals))]
      (is (seq new-there))
      (is (= [] (take 3 (for [h new-there signal signals :let [all (reduce + (map :weight (ahead [h] signal)))] :when (not (close? 1.0 all))] [(:place h) signal all]))) name))))

(deftest all-looks-are-known-when-all-is-gone-through-again
  ;; so whatever is asked then, each way to explain it is asked by the same
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world 2 40) state (peek (lived world (assoc frames/nothing :next-fit 1000000) walk)) step @#'filing/step
            asked (fn [f] (let [found (atom [])] (with-redefs [filing/step (fn [state & more] (swap! found conj (senses/how-many state)) (apply step state more))] (f)) @found)) n (count (get-in state [:looks :looks]))]
        (is (= (repeat (count walk) n) (asked #(@#'filing/lived state (:rulesets state) false))))
        (is (= (map #(count (distinct (map (comp (:see world) second) (take % walk)))) (range (count walk))) (asked #(lived world (assoc frames/nothing :next-fit 1000000) walk))) "and on the way those that came before")))))

(deftest what-came-last-is-what-it-foretold
  ;; the same over the whole walk, one after the other: all that was sensed is as likely as all that was foretold
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world 3 60)
            [state sum] (reduce (fn [[state sum] [signal w]] (let [{:keys [state log-likelihood]} (frames/observe-transition state {:signal signal :shows {:look (sensed world w)}} {})] [state (+ sum log-likelihood)]))
                                [(assoc frames/nothing :next-fit 1000000) 0.0] walk)]
        (is (close? (- sum) (:surprise state)))
        (is (= (dissoc (peek (lived world (assoc frames/nothing :next-fit 1000000) walk)) :looks) (dissoc state :looks)) "to observe is to observe a transition")))))

(deftest what-is-not-learned-from-yet-is-not-left-out-silently
  (doseq [[name {:keys [from] :as world}] worlds more [{:shows {:look (sensed world from)} :outcome {:reward 1}} {:shows {:look (sensed world from)} :agent {:look [1]}}]]
    (is (thrown? Exception (frames/observe-transition frames/nothing more {})) (str name " " (pr-str more)))))

(deftest a-budget-of-guesses-holds-for-that-step
  (doseq [[name {:keys [from signals leads] :as world}] worlds of [[:look] [:look :sign]]]
    (testing (str name " " of)
      (let [r (rng/make-rng 5) tell (fn [signal w] {:signal signal :shows (cond-> {:look (sensed world w)} (next of) (assoc :sign (sensed world from)))})
            [state w] (reduce (fn [[state w] _] (let [signal (nth signals (rng/next-int! r (count signals))) w (leads w signal)] [(:state (frames/observe-transition state (tell signal w) {})) w])) [(:state (frames/observe-transition frames/nothing (tell nil from) {})) from] (range 12))
            signal (first signals) step (fn [state budget] (:state (frames/observe-transition state (tell signal (leads w signal)) budget))) all (fn [state] (map (comp count :guesses) (cons state (:others state))))]
        (is (< 2 (apply max (all (step state {})))) "there is something to leave out")
        (is (every? #(<= % 2) (all (step state {:guesses 2}))))
        (is (= (:most state) (:most (step state {:guesses 2}))) "and is given up again after it")))))

;; --------------------------------------------------------- what a place is called

(deftest each-place-has-one-name-and-keeps-it
  ;; walks after which the map is complete, so that it can be compared with the world. In algebra 1 it is held after 128 steps that
  ;; one signal undoes itself, which is so and pays then. By the end it does not pay any more, and that is asked for with 256 steps
  (doseq [[name world] worlds seed ({"rooms" [1 3] "algebra" [1 2]} name)]
    (testing (str name " " seed)
      (let [walk (walks/wandered world seed (if (= ["algebra" 1] [name seed]) 260 220)) states (lived world frames/nothing walk) state (peek states) places (mapv (comp at second) walk) n (count walk)
            names (fn [state] (mapv #(frames/place-ref state %) (range n))) called (names state) by-name (group-by called (range n))]
        (is (= (count (set places)) (count by-name)) "in the end each place has one name")
        (doseq [[[frame at] moments] by-name] (is (= #{(places at)} (set (map places moments))) "that of a moment there") (is (= (:in (places frame)) (:in (places at))) "and of one in its frame"))
        (is (= (count (set (map :in places))) (count (set (map first called)))) "each frame has one as well")
        (testing "whatever was called something once the frames were known"
          (doseq [then (range 150 n 23) :let [moments (range (inc then))]]
            (is (= (map called moments) (map #(frames/place-ref state (frames/place-ref (states then) %)) moments)) then)))
        (testing "nothing but what was sensed goes into a name"
          (is (= called (names (edn/read-string (pr-str state)))) "a state that was written down and read again")
          (is (= called (names (@#'filing/ended state))) "a visit that is over")
          (is (= called (names (peek (lived world (assoc state :visit 0 :moments [] :log [] :guesses [] :best nil :trail [] :memory (:memory frames/nothing) :before (:before frames/nothing)) walk)))) "all of it gone through again, with the rules known"))))))

(def ^:private with-rules
  "Frames whose rules are known, and of which a part was seen: rooms by their grid, and
  letters that are written one after the other and taken off again, last one first, so
  that no coordinates tell where a signal leads."
  {"rooms" {:rules (ruled/by-moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}) :from [0 0] :leads (fn [at signal] (mapv + at ({:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} signal)))
            :seen (take 24 (cycle [:a :c :b :d])) :ways [[:c :c] [:a :c :c :b] [:c :a :c :b]] :there [2 0]}
   "algebra" {:rules (topology/by-rules nil [{:left [:x :off] :right []} {:left [:y :off] :right []}] 1000) :from [] :leads (fn [at signal] (if (= :off signal) (pop at) (conj at signal)))
              :seen (take 24 (cycle [:x :y :off :off :y :off])) :ways [[:x :x] [:x :y :off :x] [:y :off :x :x]] :there [:x :x]}})

(deftest a-place-where-it-never-was-is-called-by-the-way-there
  (doseq [[name {:keys [rules from leads seen ways there]}] with-rules]
    (testing name
      (let [walk (fn [[state at] signals] (reduce (fn [[state at] signal] (let [to (leads at signal)] [(frames/observe state signal (walks/pattern to)) to])) [state at] signals))
            used-to (assoc (ruled/known-to rules) :usual (zipmap (distinct (apply concat ways)) (repeat {:step 100 :same 1}))) ; that signals lead on
            [state at :as now] (walk [(frames/observe used-to nil (walks/pattern from)) from] seen)
            likeliest (fn [state signals] (:place (apply max-key :weight (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (frames/place-belief state) signals)))) names (map (partial likeliest state) ways)]
        (is (every? #(= there (reduce leads at %)) ways))
        (is (= 1 (count (distinct names))) "one name, whichever way it is reached")
        (is (vector? (peek (first names))) "that is a way, as nothing was sensed there yet")
        (doseq [way ways :let [[there] (walk now way) moment (dec (count (:log there)))]]
          (is (= (frames/place-ref there moment) (frames/place-ref there (first names))) "once the agent is there it is that place")
          (is (= [0 moment] (frames/place-ref there moment)) "and is called by that moment"))))))

(deftest unseen-steps-beyond-the-frontier-of-what-was-met-are-left-open
  ;; Stepping one step off what was met gives a named frontier place, while stepping further into
  ;; uncharted coordinates that do not touch any met place is left open (:place nil) so free-product
  ;; rules do not generate an unbounded tree of unvisited places.
  (let [free-rooms {:rules (topology/by-rules nil [{:left [:a :b] :right []} {:left [:b :a] :right []}
                                                   {:left [:c :d] :right []} {:left [:d :c] :right []}] 1000)
                    :from [] :signals [:a :b :c :d] :seen [:a :b] :frontier [:a :c] :beyond :a
                    :leads (fn [at sig]
                             (let [inv {:a :b :b :a :c :d :d :c}]
                               (if (= (peek at) (inv sig)) (pop at) (conj at sig))))}
        free-alg {:rules (topology/by-rules nil [{:left [:x :off] :right []} {:left [:y :off] :right []}] 1000)
                  :from [] :signals [:x :y :off] :seen [:x :off] :frontier [:x :x] :beyond :y
                  :leads (fn [at sig] (if (= :off sig) (if (seq at) (pop at) []) (conj at sig)))}]
    (doseq [[name {:keys [rules from signals leads seen frontier beyond]}] [["free-rooms" free-rooms] ["free-algebra" free-alg]]]
      (testing name
        (let [walk (fn [[state at] sigs] (reduce (fn [[st a] sig] (let [to (leads a sig)] [(frames/observe st sig (walks/pattern to)) to])) [state at] sigs))
              used-to (assoc (ruled/known-to rules) :usual (zipmap signals (repeat {:step 100 :same 1})))
              [state _] (walk [(frames/observe used-to nil (walks/pattern from)) from] seen)
              step-seq (fn [sigs] (reduce (fn [bel sig] (:hypotheses (frames/generative-step state bel sig {}))) (frames/place-belief state) sigs))
              at-frontier (step-seq frontier)
              frontier-h (apply max-key :weight (filter :place at-frontier))
              past (:hypotheses (frames/generative-step state [(assoc frontier-h :weight 1.0)] beyond {}))]
          (is (vector? (peek (:place frontier-h))) "one step beyond met is still named")
          (is (close? 1.0 (reduce + (map :weight past))) "weights still sum to one")
          (is (every? #(or (nil? (:place %)) (= (:place frontier-h) (:place %))) past)
              "stepping deeper beyond the frontier does not invent a depth-2 unvisited place")
          (is (< 0.5 (reduce + (map :weight (remove :place past)))) "onward mass falls into :place nil"))))))

(deftest what-came-at-some-moments-is-told-as-it-is-known-now
  ;; whoever remembers when something came need not remember what the places were called then
  (doseq [[name world] worlds]
    (testing name
      (let [walk (walks/wandered world 2 90) states (lived world frames/nothing walk) state (peek states) belief (frames/place-belief state) {:keys [reading]} (first (sort-by (comp - :weight) belief))
            look (fn [moment] {:look (second (looks/learn (get-in state [:senses :look]) (sensed world (second (walk moment)))))}) moments (range 1 91)]
        (is (= (for [moment moments :let [[from to] (map #(frames/place-ref state %) [(dec moment) moment])]] {:moment moment :from from :shown (look (dec moment)) :given (first (walk moment)) :signal (first (walk moment)) :to to :shows (look moment)})
               (frames/steps state reading moments)))
        (is (= [90 3] (map :moment (frames/steps state reading [90 91 0 3 1000]))) "nothing led to the first, and of others nothing is filed")
        (is (every? #(= [90] (map :moment (frames/steps state (:reading %) [90]))) (filter :reading belief)) "by each reading")
        (is (thrown? Exception (frames/steps (states 50) reading [3])) "a reading is of the moment when it was believed")))))

(deftest a-hypothesis-is-asked-by-what-a-belief-has
  ;; so whoever plans has to keep no more of it than that
  (doseq [[name world] worlds]
    (testing name
      (let [state (peek (lived world frames/nothing (walks/wandered world 3 60))) signals (:signals world) kept (partial map #(select-keys % frames/belief-keys)) step (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {})))]
        (doseq [signal signals :let [now (frames/place-belief state) then (step now signal)] more signals]
          (is (= then (step (kept now) signal)))
          (is (= (step then more) (step (kept then) more)) "also what is only thought"))))))

;; -------------------------------------------------------------- further ahead

(deftest a-way-is-gone-in-thought-as-it-would-be-in-the-world
  ;; many signals ahead, and nothing is sensed on the way. What was changed at a place is still changed when the agent
  ;; comes back there. Only what was done at a place before can be known, so only that is asked
  (doseq [[name {:keys [leads signals] :as world}] worlds]
    (testing name
      (let [walk (walks/wandered world 1 220) state (@#'inference/asking (peek (lived world frames/nothing walk))) r (rng/make-rng 5) places (mapv (comp at second) walk) called (memoize (fn [place] (frames/place-ref state (.indexOf places place))))
            tried (reduce (fn [m [[_ w] [signal]]] (update m (at w) (fnil conj #{}) signal)) {} (partition 2 1 walk)) all (keys (:looks (:looks state))) look (fn [w] (second (looks/learn (:looks state) (sensed world w))))
            asked (apply concat (for [_ (range 16)]
                                  (loop [n 0 w (second (peek walk)) belief (frames/place-belief state) right []]
                                    (if (= n 6) right
                                        (let [can (vec (sort (tried (at w)))) signal (nth can (rng/next-int! r (count can))) w (leads w signal) {:keys [hypotheses]} (frames/generative-step state belief signal {:hypotheses 30})
                                              there (reduce + 0.0 (map :weight (filter #(= (called (at w)) (:place %)) hypotheses))) [seen] (walks/likely hypotheses all (look w))]
                                          (recur (inc n) w hypotheses (conj right {:n n :signal signal :to w :there (< 0.5 there) :shown (< 0.5 seen) :how [there seen]})))))))]
        (is (= [] (take 3 (remove #(and (:there %) (:shown %)) asked))))
        (is (some #(not= (:on (:to %)) (:on (second (peek walk)))) asked) "also while something was changed on the way")))))

(deftest what-is-changed-stays-changed-in-that-branch-only
  (doseq [[name world here change away back] [["rooms" house {:in 0 :at [0 1]} :e :b :a] ["algebra" numbers {:in :numbers :at 3} :other :before :next]]]
    (testing name
      (let [walk (walks/wandered world 1 220) moment (last (keep-indexed (fn [i [_ w]] (when (= here (at w)) i)) walk)) states (lived world frames/nothing (take (inc moment) walk)) state (peek states) w (second (nth walk moment)) look (fn [w] (second (looks/learn (:looks state) (sensed world w))))
            ahead (fn [signals] (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {:hypotheses 30}))) (frames/place-belief state) signals)) shown (fn [signals w] (first (walks/likely (ahead signals) (keys (:looks (:looks state))) (look w))))
            go (fn [w signals] (reduce (:leads world) w signals)) round (if (vector? away) away [away back]) changed (go w [change])]
        (is (= (at w) (at (go w round)) (at changed)) "the way goes round, and the change does not lead away")
        (is (< 0.5 (shown [change] changed)))
        (is (< 0.5 (shown (into [change] round) changed)) "it is as it was left")
        (is (< 0.5 (shown round w)) "where nothing was changed it is as before")
        (is (< 0.5 (shown (into [change change] round) w)) "and so it is if it was changed back")))))

;; ---------------------------------------------------------- what is recalled

(def ^:private back-again
  "Agents that know a world, and have come back to it. When they came to the place `here` it was in one of two ways,
  once the one and once the other, and in this visit they were not there yet. The `way` leads there, and `:past` it."
  (memoize
   (fn [name]
     (let [[world begin here way past] ({"rooms" [house {:in 0 :at [0 0] :on 0} {:in 0 :at [0 1]} [:a] :c] "algebra" [numbers {:in :numbers :at 1 :on 0} {:in :numbers :at 3} [:next :next] :before]} name)
           gone (fn [w signals] (rest (reductions (fn [[_ w] signal] [signal ((:leads world) w signal)]) [nil w] signals)))
           walk (walks/wandered world 1 220) other (assoc begin :on 1) state (peek (lived world frames/nothing (concat walk [[nil other]] (gone other way) [[nil begin]]))) place (frames/place-ref state (.indexOf (mapv (comp at second) walk) here))
           looks (mapv (fn [on] {:look (second (looks/learn (:looks state) (sensed world (assoc here :on on))))}) [0 1])]
       {:world world :state state :here place :looks looks :way way :past past :at (assoc here :on 0) :go (fn [signals] (reduce (:leads world) begin signals))}))))

(defn- in-thought "What is believed after some signals if each hypothesis has what is `recalled`." [state recalled signals]
  (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (map (fn [h] (cond-> h (and recalled (:place h)) (assoc :recalled recalled))) (frames/place-belief state)) signals))

(defn- there "How likely the agent is at a place." [belief place] (reduce + 0.0 (map :weight (filter #(= place (:place %)) belief))))
(defn- showing "How likely that place shows a look then." [belief place {:keys [look]}] (/ (reduce + 0.0 (map #(* (:weight %) (get-in % [:features :look look] 0.0)) (filter #(= place (:place %)) belief))) (there belief place)))

(deftest what-a-place-is-recalled-to-show-counts-until-it-is-seen
  (doseq [name (keys worlds)]
    (testing name
      (let [{:keys [state here looks way past world go]} (back-again name)]
        (is (every? #(< 0.1 (showing (in-thought state nil way) here %) 0.9) looks) "nothing else tells for certain which it is")
        (doseq [look looks :let [recalled {:places {here look}} belief (in-thought state recalled way)]]
          (is (< 0.95 (showing belief here look)))
          (is (every? #(= recalled (:recalled %)) (filter :place belief)) "it goes along")
          (is (close? 1.0 (reduce + (map :weight belief)))))
        (is (not-any? #(contains? % :recalled) (in-thought state nil way)) "and is only there if something is")
        (testing "once the agent was there in this visit that counts"
          (let [[now] (reduce (fn [[state w] signal] (let [w ((:leads world) w signal)] [(frames/observe state signal (sensed world w)) w])) [state (go [])] (conj (vec way) past))
                shown (fn [recalled] (mapv #(showing (in-thought now recalled [({:c :d :before :next} past)]) here %) looks))]
            (is (< 0.95 (apply max (shown nil))))
            (is (every? (fn [look] (every? #(< (abs %) 0.02) (map - (shown nil) (shown {:places {here look}})))) looks) "but for the few cases where it was somewhere else")))))))

(deftest what-is-recalled-takes-nothing-from-what-there-is-to-learn
  ;; that a signal led there once is recalled, where it leads there by what is known as well. It is as little known as before
  (doseq [name (keys worlds)]
    (testing name
      (let [{:keys [state way]} (back-again name) signal (first way) {:keys [place] :as here} (assoc (apply max-key :weight (filter :place (frames/place-belief state))) :weight 1.0) now (update-vals (:features here) (comp key first))
            step (fn [links] (frames/generative-step state [(cond-> here links (assoc :recalled {:links links}))] signal {})) teaches (comp first :transition-novelty step) plain (teaches nil)
            there (:place (apply max-key :weight (:hypotheses (step nil))))]
        (is (< 0.01 plain))
        (doseq [to [there] p [1.0e-9 0.01]] (is (< (* (- 1.0 (* 2.0 p)) (- plain 1.0e-6)) (teaches {[place now signal to] p}))))
        (is (< (* 0.9 plain) (teaches {[place now signal there] 1.0})))))))

(deftest a-signal-leads-where-it-is-recalled-to-have-led-with-that-chance
  ;; what is missing to one goes by what is known, and it counts only while all senses tell what they did then
  (doseq [name (keys worlds)]
    (testing name
      (let [{:keys [state here way world go]} (back-again name) at-best (fn [state] (assoc (apply max-key :weight (filter :place (frames/place-belief state))) :weight 1.0)) {:keys [place features]} (at-best state) now (update-vals features (comp key first)) signal (first way)
            step (fn [state links] (:hypotheses (frames/generative-step state [(cond-> (at-best state) links (assoc :recalled {:links links}))] signal {}))) plain (step state nil) places (distinct (keep :place plain))
            elsewhere (first (remove (set places) (map #(frames/place-ref state %) (range 200))))]
        (doseq [to (cons elsewhere places) :let [belief (step state {[place now signal to] 0.75})] at (cons elsewhere places)]
          (is (close? (+ (if (= at to) 0.75 0.0) (* 0.25 (there plain at))) (there belief at)) [to at]))
        (is (< 1 (count places)))
        (doseq [links [{[place (update-vals now (constantly :another)) signal here] 0.75} {[here now signal place] 0.75} {[place now :another here] 0.75}]]
          (is (= (map #(dissoc % :recalled) (step state links)) plain) "it was said of something else"))
        (let [back ({:a :b :next :before} signal) [later] (reduce (fn [[state w] signal] (let [w ((:leads world) w signal)] [(frames/observe state signal (sensed world w)) w])) [state (go [])] [signal back]) {:keys [place]} (at-best later)]
          (is (= place (frames/place-ref later (dec (count (:log state))))) "it went there and back")
          (is (= (map #(dissoc % :recalled) (step later {[place now signal elsewhere] 0.75})) (step later nil)) "it came there in this visit, and that counts"))))))

(deftest what-is-left-out-is-told
  (doseq [[name {:keys [signals] :as world}] worlds]
    (testing name
      (let [state (peek (lived world frames/nothing (walks/wandered world 2 12))) belief (frames/place-belief state)]
        (doseq [signal signals :let [all (frames/generative-step state belief signal {}) some-of (frames/generative-step state belief signal {:hypotheses 1})]]
          (is (true? (:complete? all)))
          (is (false? (:complete? some-of)))
          (is (= 1 (count (filter :place (:hypotheses some-of)))))
          (is (close? 1.0 (reduce + (map :weight (:hypotheses some-of)))) "and it is what is left open")
          (is (= (:place (apply max-key :weight (filter :place (:hypotheses all)))) (:place (first (:hypotheses some-of))))))))))

(deftest what-may-hold-is-asked-by-what-was-seen-and-where-the-agent-was
  ;; it was in the dark twice, the second time for two steps. What came after that did not come of the signal from any place that was seen
  (doseq [[name {:keys [see] :as world}] worlds]
    (testing name
      (let [walk (vec (walks/wandered world 1 16)) unseen #{4 9 10} asked (atom []) proposed proposals/proposed]
        (with-redefs [proposals/proposed (fn [walk n held & [guesses :as more]] (swap! asked conj [walk guesses]) (apply proposed walk n held more))]
          (reduce (fn [state [moment [signal w]]] (frames/observe state signal (when-not (unseen moment) (sensed world w)))) (assoc frames/nothing :next-fit 16) (map-indexed vector walk)))
        (is (seq @asked))
        (doseq [[asked-by guesses] @asked :let [kept (remove unseen (range 16)) by-look (fn [looks] (map (zipmap (distinct looks) (range)) looks))]]
          (is (= (map #(when-not (unseen (dec %)) (first (walk %))) kept) (map first asked-by)) "what was given in the dark led from nowhere that is known")
          (is (= (by-look (map (comp see second walk) kept)) (by-look (map second asked-by))))
          (is (seq guesses))
          (is (close? 1.0 (reduce + (map first guesses))))
          (is (every? (fn [[_ places]] (and (= (count kept) (count places)) (every? some? places))) guesses) "and each guess tells where it was each time"))
        (let [left (fn [seven] (get-in (with-redefs [proposals/proposed (fn [& more] (vary-meta (apply proposed more) update :left-out + seven))] (peek (lived world (assoc frames/nothing :next-fit 16) walk))) [:left-out :rules]))]
          (is (= 7 (- (left 7) (left 0))) "how much was not asked for there is told as well"))))))
