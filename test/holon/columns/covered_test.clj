(ns holon.columns.covered-test
  "Senses that tell nothing for a while. That is not that there is nothing: of what is missing
  nothing is known, and nothing is learned. If all are the agent goes on in the dark."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frames :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.walks :as walks]))

;; ---------------------------------------------------------------- two domains

;; Both have nine places, and it takes two senses to tell them apart. One signal changes at some of
;; them what one of the senses tells, and back again.

(def ^:private lids
  "Three rows of three places, three of them bare. Two have a lid, that :use opens and shuts."
  (let [moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} ats (set (for [x (range 3) y (range 3)] [x y]))]
    {:from {:at [0 0] :on #{}} :moves moves :use :use :alike #{[1 0] [2 2]} :go (fn [at signal] (let [to (mapv + at (moves signal))] (if (ats to) to at)))
     :senses {:look (fn [{:keys [at on]}] [(if (#{[2 0] [1 1] [0 2]} at) :bare at) (contains? on at)]) :sound (fn [{[x y] :at}] (mod (+ x (* 2 y)) 3))}}))

(def ^:private numbers
  "Products of up to two twos and two threes, of which only the rest by 7 and by 4 is told. :turn writes some of them as one over it, and back."
  (let [moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]}]
    {:from {:at 1 :on #{}} :moves moves :use :turn :alike #{2 36}
     :go (fn [n signal] (let [to (case signal :double (* 2 n) :halve (/ n 2) :triple (* 3 n) :third (/ n 3))] (if (and (integer? to) (zero? (mod 36 to))) to n)))
     :senses {:by-seven (fn [{:keys [at on]}] [(mod at 7) (contains? on at)]) :by-four (fn [{:keys [at]}] (mod at 4))}}))

(defn- world [{:keys [use alike go moves] :as all}]
  (assoc all :signals (into [use] (sort (keys moves)))
         :leads (fn [{:keys [at on] :as w} signal] (cond (not= use signal) (assoc w :at (go at signal)) (alike at) (assoc w :on ((if (on at) disj conj) on at)) :else w))))

(def ^:private worlds {"rooms" (world lids) "algebra" (world numbers)})
(defn- senses-of [{:keys [senses]}] (vec (sort (keys senses))))

(defn- sensed "What the senses tell of a state of the world, but for those that are `missing`." [{:keys [senses]} w missing]
  (into {} (for [[sense what] senses :when (not (contains? missing sense))] [sense (walks/pattern [sense (what w)])])))

(defn- step "What comes of one step, [signal w missing]." [world state [signal w missing] & [budget]]
  (frames/observe-transition state {:signal signal :shows (sensed world w (set missing))} (or budget {})))
(defn- lived "The state after a walk." [world state walk] (reduce (fn [state now] (:state (step world state now))) state walk))

(defn- visit "A walk from where all begin, [[signal w missing] ..]. `missing` tells for some moments which senses are." [world seed steps & [missing]]
  (vec (map-indexed (fn [i [signal w]] [signal w (get missing i)]) (walks/wandered world seed steps))))

(def ^:private seeds "Three visits in which the agent comes to all places, and never tries the signal that changes something at one of those where it does." {"rooms" [1 2 4] "algebra" [1 2 11]})
(def ^:private known
  "What was lived in these visits, and the state then, of one that knows how signals lead on."
  (memoize (fn [name] (let [{:keys [moves] :as world} (worlds name) walk (vec (mapcat #(visit world % 24) (seeds name)))] [walk (lived world (ruled/known-to (ruled/by-moves moves)) walk)]))))

(defn- called "What a place is called by who took all for one frame: by the moments when the agent was there first." [walk at] [0 (first (keep-indexed (fn [i [_ w]] (when (= at (:at w)) i)) walk))])
(defn- close? [a b & [by]] (< (abs (- (double a) (double b))) (double (or by 1.0e-6))))
(defn- by-place "How likely each place is by some hypotheses, {place p}." [hypotheses] (reduce (fn [m {:keys [place weight]}] (update m place (fnil + 0.0) weight)) {} hypotheses))
(defn- at "How likely the agent is at a place." [state place] (get (by-place (frames/place-belief state)) place 0.0))
(defn- thought "What is believed after some signals, in thought." [state signals]
  (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (frames/place-belief state) signals))

(defn- look-of "The look of what a sense tells, {sense look}." [{:keys [senses]} sensed] (into {} (map (fn [[sense pattern]] [sense (second (looks/learn (senses sense) pattern))])) sensed))
(defn- likely
  "How likely it is by some hypotheses that this is sensed, {sense look}, and how much more it may be, if that is something of which nothing is told: [named open]."
  [hypotheses looks]
  (reduce (fn [[named open] {:keys [place weight features]}]
            (let [by (fn [else] (reduce-kv (fn [p sense look] (* p (let [shown (get features sense {})] (get shown look (get shown else 0.0))))) 1.0 looks)) p (by nil)]
              (cond (nil? place) [named (+ open weight)] (pos? p) [(+ named (* weight p)) open] :else [named (+ open (* weight (by :other)))])))
          [0.0 0.0] hypotheses))
(defn- exp-of "How likely what came was." [{:keys [log-likelihood]}] (Math/exp (double log-likelihood)))
(defn- foretold "How likely a signal is to show a state of the world by all senses." [world state signal w] (first (likely (:hypotheses (frames/generative-step state (frames/place-belief state) signal {})) (look-of state (sensed world w #{})))))

(def ^:private dark-at "Both are at some, once for two steps." (fn [world] (let [all (set (senses-of world))] {2 all 5 all 6 all 9 all})))

(def ^:private now-and-then "Of the two senses one is missing at some moments, and later the other." (fn [world] (let [[one other] (senses-of world)] {2 #{one} 4 #{other} 5 #{one} 8 #{other} 9 #{other}})))

;; ----------------------------------------------------------- some tell nothing

(deftest who-never-senses-anything-goes-on
  ;; nor at the moment when all is gone through again. Then the first thing that it senses is the first that it knows
  (doseq [[name signals] {"rooms" [:a :b] "algebra" [:next :before]} brought [nil {:food 1}]]
    (testing [name brought]
      (let [step (fn [state told] (:state (frames/observe-transition state told {}))) dark (reduce (fn [state n] (step state (cond-> {} (pos? n) (assoc :signal (signals (mod n 2))) (and brought (pos? n)) (assoc :outcome brought)))) frames/nothing (range 40)) seen (step dark {:signal (first signals) :shows {:look (walks/pattern [:there])}})]
        (is (= 40 (count (:log dark)))) (is (= [{:place nil :weight 1.0}] (map #(select-keys % [:place :weight]) (frames/place-belief dark))))
        (is (some? (:place (first (frames/place-belief seen)))))))))

(deftest what-is-missing-is-no-look-of-its-own
  ;; next to one that missed nothing on the same way
  (doseq [[name world] worlds [what missing] {"one or the other" now-and-then "both" dark-at} seed [5 6]]
    (testing (str name ", " what " missing, " seed)
      (let [[walk state] (known name) [now full] (map #(lived world state (visit world seed 12 %)) [(missing world) nil]) many (fn [state] (conj (mapv (comp count :looks val) (sort-by key (:senses state))) (senses/how-many state)))]
        (is (every? true? (map <= (many state) (many now) (many full))))
        (is (= (frames/outline full) (frames/outline now)) "nor is there another place")
        (is (= [] (take 3 (mapcat @#'structure-test/strange [now (lived world now [[nil (:from world)]])]))))))))

(deftest who-misses-something-still-knows-where-it-is-and-what-comes
  ;; next to one that missed nothing on the same way. Of a step from where it did not see all it learns nothing, so it knows as much as who only comes there now
  (doseq [[name {:keys [leads signals] :as world}] worlds seed [5 6]]
    (testing (str name " " seed)
      (let [[walk knew] (known name) state knew]
        (reduce (fn [[state full] [i [signal w missing :as now]]]
                  (let [[state full] [(:state (step world state now)) (:state (step world full [signal w]))]]
                    (testing (str "moment " i ", without " missing)
                      (is (< (- (at full (called walk (:at w))) 0.1) (at state (called walk (:at w)))))
                      (is (close? 1.0 (first (likely (frames/place-belief state) (look-of state (sensed world w missing)))) 0.01) "what was told is so")
                      (doseq [signal (rest signals) :let [p (reduce min (map #(foretold world % signal (leads w signal)) [full (lived world knew [[nil w]])]))] :when (< 0.7 p)] (is (< (- p 0.1) (foretold world state signal (leads w signal))) signal)))
                    [state full]))
                [state state] (map-indexed vector (visit world seed 12 (now-and-then world))))))))

(deftest what-is-left-tells-as-much-as-all-that-it-may-have-been
  ;; what a sense tells that is there is as surprising as all looks together that have it, so never more than if both had told
  (doseq [[name {:keys [leads signals] :as world}] worlds]
    (testing name
      (let [[_ state] (known name)]
        (reduce (fn [state [signal w :as now]]
                  (let [{all :log-likelihood next-one :state} (step world state now)]
                    (when signal
                      (let [foretold (:hypotheses (frames/generative-step state (frames/place-belief state) signal {}))]
                        (doseq [sense (senses-of world) :let [p (Math/exp (double (:log-likelihood (step world state [signal w #{sense}])))) [named open] (likely foretold (look-of state (sensed world w #{sense})))]]
                          (is (<= (- named 0.02) p (+ named open 0.02)) (str signal " without " sense))
                          (is (<= (Math/exp (double all)) (+ p 1.0e-3))))))
                    next-one))
                state (visit world 7 8))))))

(deftest all-that-one-sense-may-tell-adds-up-to-one
  ;; the looks of that sense that are known, and one that is not
  (doseq [[name {:keys [leads signals from] :as world}] worlds sense (senses-of world) :let [[missing] (remove #{sense} (senses-of world))]]
    (testing (str name " by " sense)
      (let [[walk known] (known name) state (lived world known [[nil from]]) told (get-in world [:senses sense]) patterns (conj (vec (vals (into {} (for [[_ w] walk] [(told w) w])))) nil)
            p (fn [w signal] (Math/exp (double (:log-likelihood (frames/observe-transition state {:signal signal :shows (if w (sensed world w #{missing}) {sense (walks/pattern [:never sense])})} {})))))]
        (doseq [signal (take 3 signals)] (is (<= 0.97 (reduce + (map #(p % signal) patterns)) 1.001) signal))
        (is (<= 0.97 (reduce + (map #(p % nil) patterns)) 1.001) "nor more if it finds itself anywhere")))))

(deftest it-knows-no-less-than-before-and-no-more-than-who-missed-nothing
  ;; of what shows where a signal leads, if that was seen again with one sense missing, and not if the visit was over before that
  (doseq [[name {:keys [leads signals from] :as world}] worlds sense (senses-of world)]
    (testing (str name " without " sense)
      (let [[_ state] (known name) signal (second signals) to (leads from signal) again [[nil from] [signal to]] sure (fn [state] (foretold world (lived world state [[nil from]]) signal to))
            [before part full] (map sure [(lived world state [[nil from]]) (lived world state [[nil from] [signal to #{sense}]]) (lived world state again)])]
        (is (<= (- before 1.0e-6) part (+ full 1.0e-6)) (pr-str [before part full]))))))

(deftest seen-in-part-and-then-in-full-it-is-one-place
  (doseq [[name {:keys [moves leads signals from] :as world}] worlds sense (senses-of world)]
    (testing (str name " without " sense)
      (let [there (second signals) back (some (fn [signal] (when (= from (leads (leads from there) signal)) signal)) signals) to (leads from there) begins (ruled/known-to (ruled/by-moves moves))
            state (lived world begins (into [[nil from] [there to #{sense}]] (take 11 (cycle [[back from] [there to]]))))]
        ;; going to and fro that may as well be one place that changes, so nothing is said of that
        (is (= 2 (senses/how-many state)) "there is no look more")
        (is (< 0.95 (foretold world state there to)))
        ;; whole walks, in which it comes again to the place that it saw in part when it came there first
        (doseq [[seed at-first] ({"rooms" {2 1 4 2} "algebra" {1 1 11 2}} name) :let [[now full] (map #(lived world begins (visit world seed 24 %)) [{at-first #{sense}} nil])]]
          (is (= (frames/outline full) (frames/outline now)) seed))))))

(deftest what-changed-is-seen-by-the-sense-that-is-left
  (doseq [[name {:keys [use alike leads go from moves] :as world}] worlds :let [[changes stays] (if (= "rooms" name) [:look :sound] [:by-seven :by-four])]]
    (testing name
      (let [[walk state] (known name) tried (some (fn [[[_ {:keys [at]}] [signal]]] (when (and (= use signal) (alike at)) at)) (partition 2 1 walk)) w (assoc from :at tried) open (leads w use) begun (lived world state [[nil w]])
            opened? (fn [state] (first (likely (frames/place-belief state) (look-of state (sensed world open #{stays})))))]
        (is (< 0.99 (opened? (lived world begun [[use open #{stays}]]))) "that it is open is seen")
        (is (< (- (at (lived world begun [[use open]]) (called walk tried)) 0.06) (at (lived world begun [[use open #{stays}]]) (called walk tried))) "nor does it lose its place")
        (is (< 0.99 (opened? (lived world state [[nil w] [use open #{stays}] [use w] [use open #{stays}]]))))
        (is (< (opened? (lived world begun [[use w #{stays}]])) 0.01) "and that it is not")))))

(deftest a-visit-may-begin-with-one-sense-missing
  ;; what is left tells where the agent may be, and on the way it finds out, as who misses nothing does
  (doseq [[name {:keys [leads signals] :as world}] worlds sense (senses-of world) seed [5 6]]
    (testing (str name " without " sense ", " seed)
      (let [[walk state] (known name) steps (visit world seed 10) lost (fn [state] (reduce + 0.0 (map (fn [[place p]] (* p (Math/log p))) (filter (comp pos? val) (by-place (frames/place-belief state))))))
            states (rest (reductions (fn [state now] (:state (step world state now))) state (map #(assoc % 2 #{sense}) steps)))]
        (is (< 0.05 (at (first states) (called walk (:at (second (first steps)))))) "that it is there is not ruled out")
        (is (< (* 1.2 (at (lived world state [(assoc (first steps) 2 (set (senses-of world)))]) (called walk (:at (second (first steps)))))) (at (first states) (called walk (:at (second (first steps)))))) "what is left speaks for it")
        (is (= [] (take 3 (mapcat @#'structure-test/strange states))))
        (is (< (at (first states) (called walk (:at (second (first steps))))) 0.9 (at (lived world (last states) [[(first signals) (leads (second (peek steps)) (first signals))]]) (called walk (:at (leads (second (peek steps)) (first signals)))))) "and once all is seen it knows")))))

(deftest to-be-told-in-two-parts-costs-what-all-at-once-does
  ;; of a look that nobody met before, at a place that stays as it is: what was paid for one part is not paid again with the rest. It may be a little less, as it may have changed in between
  (doseq [[name {:keys [use alike from] :as world}] worlds]
    (let [[walk state] (known name) shown (into {} (map (fn [sense] [sense (walks/pattern [:never sense])])) (senses-of world))
          nats (fn [at-first] (second (reduce (fn [[state nats] [signal shows]] (let [{next-one :state :keys [log-likelihood]} (frames/observe-transition state {:signal signal :shows shows} {})] [next-one (- nats (double log-likelihood))])) [state 0.0] [[nil at-first] [use shown]])))
          at-once (nats shown)]
      (doseq [sense (senses-of world)] (is (< (- at-once 0.06) (nats (select-keys shown [sense])) (+ at-once 0.003)) (str name ", first by " sense))))))

(def ^:private new-to-one
  "A place that stays as it is and is known shows something new to one sense, and nobody knows what to the other: {[world sense] [world state sensed-before]}."
  (delay (into {} (for [[name {:keys [use alike from] :as world}] worlds sense (senses-of world)]
                    (let [[walk state] (known name) both (sensed world (assoc from :at (first (remove alike (map (comp :at second) walk)))) #{})]
                      [[name sense] [world (:state (frames/observe-transition (:state (frames/observe-transition state {:signal nil :shows both} {})) {:signal use :shows {sense (walks/pattern [:never sense])}} {})) both]])))))

(deftest what-was-told-counts-until-something-else-is-seen
  (doseq [[of [{:keys [use]} state both]] @new-to-one]
    (testing (pr-str of)
      (let [sense (second of) new {sense (walks/pattern [:never sense])} [other] (keys (dissoc both sense)) believed (fn [state sensed] (first (likely (frames/place-belief state) (look-of state sensed)))) then (fn [state shows] (frames/observe-transition state {:signal use :shows shows} {}))
            dark (:state (then state {})) back (exp-of (then state both))]
        (is (< 0.4 (/ (believed (:state (then state (select-keys both [other]))) (merge both new)) (believed dark new))) "it still is what the one sense told, when the other tells what it always did")
        (is (< (/ back 2) (first (likely (:hypotheses (frames/generative-step state (frames/place-belief state) use {})) (look-of state both))) (+ back 0.001)) "and it may be again what it was before")))))

(deftest what-may-come-after-a-part-adds-up-to-one
  ;; all that both senses know, and what is new to the one or to both. What only came to one sense and never with a look of the other shares the
  ;; price of what is new to it, and yet counts as much as that alone, which is up to .035 too much, until senses are grouped
  (doseq [[[name sense :as of] [{:keys [use] :as world} state both]] @new-to-one]
    (testing (pr-str of)
      (let [[walk state-before] (known name) all (fn [more] (reduce (fn [all s] (for [so-far all x (concat (distinct (map #(get (sensed world (second %) #{}) s) walk)) [(walks/pattern [:never s])] (when (= more s) [(walks/pattern [:never s 2])]))] (assoc so-far s x))) [{}] (senses-of world)))
            sum (fn [state more] (reduce + (map #(exp-of (frames/observe-transition state {:signal use :shows %} {})) (all more))))]
        (is (< 0.97 (sum state sense) 1.035))
        (is (< 0.97 (sum (:state (frames/observe-transition state-before {:signal nil :shows (select-keys both [sense])} {})) nil) 1.001) "of what is known to have come")))))

(deftest a-place-that-was-seen-in-part-may-still-be-like-that-if-something-was-done-elsewhere
  (doseq [[of [_ state]] @new-to-one]
    (let [{:keys [guesses] :as asked} (@#'frames/asking state) {:keys [frame at] :as guess} (first (filter #(map? (first (get-in % [:supposed [(:frame %) (:at %)]]))) (sort-by :cost guesses))) here [frame at] part (first (get-in guess [:supposed here]))
          left (-> guess (assoc-in [:last here] {:was 0 :since [[[::place/from 1] 1]]}) (assoc-in [:supposed here 1] 0)) ways (@#'frames/by-now asked left here)]
      (is (map? part))
      ;; nobody knows what that signal does, so there is no telling how likely, but it is not ruled out
      (is (< 0.1 (reduce + (for [[guess p] ways :when (= part (first (get-in guess [:supposed here])))] p))) (pr-str of)))))

(deftest who-goes-through-a-visit-again-hears-the-same
  ;; it is as surprising as it was when it was lived, also if only some senses told of the beginning, or that nothing came of a signal.
  ;; That takes a few guesses only, so it is up to .3 nats dearer, and as much if nothing is missing
  (doseq [[name {:keys [use alike leads from] :as world}] worlds sense (senses-of world)]
    (testing (str name " without " sense)
      (let [[walk state] (known name) tried (some (fn [[[_ {:keys [at]}] [signal]]] (when (and (= use signal) (alike at)) at)) (partition 2 1 walk)) w (assoc from :at tried)]
        (doseq [[what steps] {"at first" [[nil w #{sense}]] "and then" [[nil w #{sense}] [use (leads w use)]] "nothing came" [[nil w] [use w #{sense}]]}]
          (testing what
            (let [[after nats] (reduce (fn [[state nats] now] (let [{next-one :state :keys [log-likelihood]} (step world state now)] [next-one (- nats (double log-likelihood))])) [state 0.0] steps)
                  [guesses costs] (@#'frames/gone-through after (constantly true)) best (fn [guesses] ((juxt :frame :at) (apply min-key :cost guesses)))]
              (is (close? nats (peek costs) 0.35))
              (is (= (best (:guesses after)) (best guesses))))))))))

;; ----------------------------------------------------------- none tells anything

(deftest in-the-dark-the-agent-is-where-it-would-be-in-thought
  ;; thought leaves something open that it can not tell where to, `open`. In the dark that is told
  (doseq [[name {:keys [leads signals] :as world}] worlds seed [5 6] steps [1 2 3]]
    (testing (str name " " seed " " steps)
      (let [[walk state] (known name) all (set (senses-of world)) [before after] (split-at 4 (visit world seed 12)) begun (lived world state before) dark (map #(assoc % 2 all) (take steps after)) given (mapv first dark)
            in-the-dark (lived world begun dark) belief (frames/place-belief in-the-dark) [believed foretold'] (map by-place [belief (thought begun given)]) open (get foretold' nil 0.0) as-thought? (fn [p by] (<= (- by 0.02) p (+ by open 0.02)))]
        (doseq [[place p] foretold' :when place] (is (as-thought? (get believed place 0.0) p) (pr-str place)))
        (is (< (get believed nil 0.0) (+ open 0.01)))
        (is (close? 1.0 (reduce + (vals believed))))
        (is (every? (fn [{:keys [features reading]}] (and (= (reduce disj all (frames/own-senses in-the-dark reading)) (set (keys features))) (every? #(close? 1.0 (reduce + (vals %)) 1.0e-3) (vals features)))) (filter :place belief)) "what the place would show is foretold")
        (doseq [signal signals :let [w (leads (second (last dark)) signal) looks (look-of state (sensed world w #{})) [by left] (likely (thought begun (conj given signal)) looks) as-thought? (fn [p] (<= (- by 0.02) p (+ by left 0.02)))]]
          (is (as-thought? (first (likely (:hypotheses (frames/generative-step in-the-dark belief signal {})) looks))) (str "and what comes next of " signal))
          (is (as-thought? (Math/exp (double (:log-likelihood (step world in-the-dark [signal w]))))) (str "which is as surprising as that is unlikely, " signal)))
        (let [[now] (drop steps after) at-now (called walk (:at (second now)))] (is (< (- (at (lived world begun (concat (take steps after) [now])) at-now) 0.05) (at (lived world in-the-dark [now]) at-now)) "once it sees again it knows where"))))))

(deftest nothing-that-is-sensed-surprises-nobody
  (doseq [[name world] worlds seed [5 6]]
    (testing (str name " " seed)
      (let [[_ state] (known name) all (set (senses-of world))]
        (reduce (fn [state now] (is (close? 0.0 (:log-likelihood (step world state (assoc now 2 all))) 1.0e-3) (pr-str (first now))) (:state (step world state now))) state (visit world seed 8))))))

(deftest what-was-done-in-the-dark-is-not-known
  ;; there the agent uses what it never used at that place, and sees what came of that later. It does know what is there now
  (doseq [[name {:keys [use alike leads go from moves] :as world}] worlds]
    (testing name
      (let [[walk state] (known name) all (set (senses-of world)) used (into #{} (keep (fn [[[_ {:keys [at]}] [signal]]] (when (= use signal) at))) (partition 2 1 walk)) never (first (remove used alike)) [there near] (some (fn [signal] (some (fn [at] (when (= never (go at signal)) (when (not= at never) [signal at]))) (map (comp :at second) walk))) (keys moves))
            begins (assoc from :at near) w (leads begins there) open (leads w use) opens? (fn [state] (foretold world (lived world state [[nil w]]) use open)) seen (lived world state [[nil begins] [there w all] [use open]])]
        (is (some? never) "there is one")
        (is (< (opens? state) 0.5))
        (is (close? (opens? state) (opens? seen) 0.05) "nobody saw what it was like before")
        (is (< (+ 0.1 (opens? state)) (opens? (lived world state [[nil begins] [there w] [use open]]))) "else it would be known")
        (is (< (- (at (lived world state [[nil begins] [there w all]]) (called walk never)) 0.05) (at seen (called walk never))) "nor is it less sure where it is")
        (is (< 0.9 (first (likely (frames/place-belief seen) (look-of seen (sensed world open #{}))))))))))

(deftest what-a-signal-brings-in-the-dark-is-learned-where-it-was-given
  ;; if that place was seen
  (doseq [[name {:keys [leads signals from] :as world}] worlds]
    (testing name
      (let [[_ state] (known name) all (set (senses-of world)) signal (second signals) given (fn [missing] (:state (frames/observe-transition (lived world state [[nil from]]) {:signal signal :shows (sensed world (leads from signal) missing) :outcome {:food true}} {})))
            brings (fn [state] (reduce + (map (fn [{:keys [weight outcome-dist]}] (* weight (get-in outcome-dist [:food true] 0.0))) (:hypotheses (let [state (lived world state [[nil from]])] (frames/generative-step state (frames/place-belief state) signal {}))))))]
        (is (< 0.5 (brings (given #{}))))
        (is (close? (brings (given #{})) (brings (given all)) 0.02))))))

(deftest a-visit-may-begin-in-the-dark
  ;; nothing is known until something is seen, and that is then as if the agent had begun there
  (doseq [[name {:keys [leads signals from] :as world}] worlds]
    (testing name
      (let [[walk state] (known name) all (set (senses-of world)) [_ one other] signals w (leads from one) to (leads w other) dark (lived world state [[nil from all]]) later (lived world dark [[one w all]]) [seen begun] [(lived world later [[other to]]) (lived world state [[nil to]])]]
        (doseq [state [dark later]]
          (is (= [[nil 1.0]] (map (juxt :place :weight) (frames/place-belief state))))
          (is (= [] (take 3 (@#'structure-test/strange state)))))
        (is (close? (at begun (called walk (:at to))) (at seen (called walk (:at to))) 0.01))
        (is (= (frames/outline begun) (frames/outline seen)))
        (is (close? (:log-likelihood (step world later [other to])) (:log-likelihood (step world state [nil to])) 0.01) "no signal is known to have led there")))))

(deftest who-sees-nothing-until-the-end-learned-nothing-new
  ;; the visit ends in the dark, and the next one is as if that had been left out
  (doseq [[name world] worlds]
    (testing name
      (let [[_ state] (known name) all (set (senses-of world)) [seen dark] (split-at 6 (visit world 5 9)) after (visit world 9 6) then (fn [state] (map :log-likelihood (rest (reductions (fn [{:keys [state]} now] (step world state now)) {:state state} after))))
            [a b] (map then [(lived world state (concat seen (map #(assoc % 2 all) dark))) (lived world state seen)])]
        (is (every? true? (map #(close? %1 %2 0.02) a b)) (pr-str (map vector a b)))))))

(deftest a-state-that-was-written-down-goes-on-the-same-in-the-dark
  (doseq [[name world] worlds]
    (testing name
      (let [[_ state] (known name) [begun more] (split-at 6 (visit world 5 12 (dark-at world))) state (lived world state begun) copy (binding [*read-eval* false] (read-string (pr-str state)))]
        (is (= (lived world state more) (lived world copy more)))))))

(defn- to-and-fro "A signal that leads away from a place, and one that leads back." [{:keys [go moves]} at]
  (first (for [away (sort (keys moves)) :let [to (go at away)] :when (not= to at) back (sort (keys moves)) :when (= at (go to back))] [away back])))

(deftest what-was-done-in-the-dark-counts-when-it-comes-back
  ;; the agent uses something that nobody sees, goes, and comes back in the dark. What is there is believed as it was foretold
  (doseq [[name {:keys [use alike leads from] :as world}] worlds]
    (testing name
      (let [[walk state] (known name) all (set (senses-of world)) used (into #{} (keep (fn [[[_ {:keys [at]}] [signal]]] (when (= use signal) at))) (partition 2 1 walk)) spot (first (filter used alike))
            [away back] (to-and-fro world spot) w (assoc from :at spot) open (leads w use) gone (leads open away) looks (look-of state (sensed world open #{})) how-likely (fn [hypotheses] (first (likely hypotheses looks)))
            begun (lived world state [[nil w] [use open all] [away gone]]) foretold' (how-likely (:hypotheses (frames/generative-step begun (frames/place-belief begun) back {})))]
        (is (< 0.4 foretold'))
        (is (close? foretold' (how-likely (frames/place-belief (lived world begun [[back open all]]))) 0.005))))))

(deftest where-it-only-passed-in-the-dark-nothing-is-said-to-have-changed
  (doseq [[name {:keys [leads signals from] :as world}] worlds :let [[away back] (to-and-fro world (:at from))]]
    (testing name
      (let [[walk state] (known name) now (lived world state [[nil from] [away (leads from away) (set (senses-of world))] [back from]]) [{:keys [place weight overlay]}] (frames/place-belief now)]
        (is (= (called walk (:at from)) place))
        (is (< 0.7 weight))
        (is (= {} overlay))))))

(deftest what-has-no-name-is-not-told-of
  ;; it may have been led into something new in the dark, and out again. Nobody can say what place that was
  (doseq [[name {:keys [alike use leads from] :as world}] worlds spot alike]
    (testing (str name " " spot)
      (let [[_ state] (known name) [away back] (to-and-fro world spot) w (assoc from :at spot) open (leads w use) now (lived world state [[nil w] [use open (set (senses-of world))] [away (leads open away)]]) belief (frames/place-belief now)]
        (is (every? #(every? some? %) (mapcat (fn [{:keys [place overlay]}] (concat (when place [place]) (keys (:places overlay)) (:unseen overlay))) belief)))
        (is (seq (:hypotheses (frames/generative-step now belief back {}))) "and so it can be asked what comes next")))))

;; ------------------------------------------------ two frames, one signal between them

(def ^:private lines
  "Two rows of four places each, and one signal leads from the third of the one to the second of the other. In algebra these are powers of two and of three."
  (let [go (fn [{:keys [on back over line]} [w x :as at] signal]
             (cond (= on signal) (if (< x 3) [w (inc x)] at) (= back signal) (if (pos? x) [w (dec x)] at) (and (= over signal) (= 2 x)) [(first (remove #{w} line)) 1] :else at))]
    (into {} (map (fn [[name world]] [name (assoc world :go (partial go world))]))
          {"rooms" {:from [:inner 0] :line [:inner :outer] :over :through :on :right :back :left :say identity}
           "algebra" {:from [2 0] :line [2 3] :over :other-base :on :multiply :back :divide :say (fn [[base power :as at]] (if (= [3 0] at) :one (reduce * (repeat power base))))}})))
(defn- told "[state nats] after each [signal place] of a walk, no place if nobody sees it." [{:keys [say]} state walk]
  (reduce (fn [[state sum] [signal at]] (let [{:keys [state log-likelihood]} (frames/observe-transition state {:signal signal :shows (if at {:look (walks/pattern [:is (say at)])} {})} {})] [state (- sum (double log-likelihood))])) [state 0.0] walk))
(defn- along [{:keys [go from]} signals] (map vector (cons nil signals) (reductions go from signals)))
(defn- one-way [{:keys [on back]}] (ruled/known-to (ruled/by-moves {on [1] back [-1]})))

(deftest what-may-come-after-the-dark-adds-up-to-one
  ;; hardly anything is known yet. Whatever a place turns out to show that nobody saw, it may have been that all along. What is missing to one is what
  ;; was too unlikely to be asked for, and that is as much if all is seen
  (doseq [[name {:keys [on back over] :as world}] lines dark [nil over on back] signal [on back over]]
    (testing (str name ", " signal " after " (or dark "all was seen"))
      (let [begun (along world [on]) [state] (told world (assoc (one-way world) :most 1000) (cond-> begun dark (concat [[dark nil]]))) p (fn [at] (Math/exp (- (second (told world state [[signal at]])))))]
        (is (<= 0.975 (reduce + (map p (conj (mapv second begun) [:elsewhere 1]))) 1.000001))))))

(deftest what-it-only-came-to-in-the-dark-is-not-known
  ;; that the way leads there is told, and how often it is something new, only by who saw it
  (doseq [[name {:keys [on back over] :as world}] lines]
    (testing name
      (let [[state] (told world (one-way world) (apply concat (repeat 3 (along world [on on over on on back back back on on over on back])))) visit (along world [on on]) known-of (fn [walk] (let [{:keys [memory]} (@#'frames/ended (first (told world state walk)))] [(:size memory) (update-vals (:frames memory) :size) (set (keys (:where memory)))]))]
        (is (= [3 4] (frames/outline state)))
        (is (= (known-of visit) (known-of (concat visit [[over nil]])) (known-of (concat visit [[over nil] [on nil]]))))))))

(deftest a-place-in-the-dark-is-called-as-in-thought
  ;; the signals only lead one way, and the agent was never where they lead from here, nor does a way lead there from where all began
  (doseq [[name {:keys [begin before moves go]}] {"rooms" {:begin [5 0] :before [4 0] :moves {:on [1 0] :up [0 1]} :go (fn [at signal] (mapv + at ({:on [1 0] :up [0 1]} signal)))}
                                                  "algebra" {:begin 24 :before 12 :moves {:double [1 0] :triple [0 1]} :go (fn [n signal] (* n ({:double 2 :triple 3} signal)))}}]
    (testing name
      (let [[one other] (sort (keys moves)) tell (fn [state [signal at]] (:state (frames/observe-transition state {:signal signal :shows (if at {:look (walks/pattern at)} {})} {}))) way (fn [from] (map vector [nil one one other] (reductions go from [one one other])))
            state (reduce tell (ruled/known-to (ruled/by-moves moves)) (concat (way begin) (way before) [[nil before]])) names (fn [hypotheses] (into #{} (comp (filter #(< 0.1 (:weight %))) (keep :place)) hypotheses))]
        (is (= (names (frames/place-belief (tell state [other nil]))) (names (:hypotheses (frames/generative-step state (frames/place-belief state) other {})))))
        (is (contains? (names (frames/place-belief (tell state [other nil]))) [0 [4 [other]]]))))))
