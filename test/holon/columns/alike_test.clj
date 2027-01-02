(ns holon.columns.alike-test
  "What stands at one place behaves as what stands at others that look the same. So what a
  signal does at a place where it was never tried is known if it was tried at the others, also at
  a place that is known otherwise. One that turns out to be different stays so, and says next
  to nothing of the others."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames] [holon.columns.frame-inference :as inference] [holon.columns.frame-memory :as memory]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.columns.walks :as walks]
            [holon.free-energy :as fe]))

(def ^:private lids
  "A room of 4 x 3 with four lids that all look the same, no two of them side by side. :use opens
  one, and shuts it again."
  (let [moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} ats (set (for [x (range 4) y (range 3)] [x y])) alike #{[1 0] [3 0] [1 2] [3 2]}]
    {:from [0 0] :moves moves :alike alike :use :use :ways {[1 0] [:c] [3 0] [:c :c :c] [1 2] [:a :a :c] [3 2] [:a :a :c :c :c]}
     :look (fn [at on?] (if (alike at) [:lid on?] [:floor at])) :go (fn [at signal] (let [to (mapv + at (moves signal))] (if (ats to) to at)))}))

(def ^:private numbers
  "All products of three twos and two threes, and of fewer. Of those that are twice a square only
  that is seen. :turn writes such a one as one over it, and back again."
  (let [moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]} alike #{2 8 18 72}]
    {:from 1 :moves moves :alike alike :use :turn :ways {2 [:double] 8 [:double :double :double] 18 [:triple :triple :double] 72 [:triple :triple :double :double :double]}
     :look (fn [n on?] (if (alike n) [:twice-a-square on?] [:number n])) :go (fn [n signal] (let [to (case signal :double (* 2 n) :halve (/ n 2) :triple (* 3 n) :third (/ n 3))] (if (and (integer? to) (zero? (mod 72 to))) to n)))}))

(def ^:private worlds {"rooms" lids "algebra" numbers})

(defn- visits
  "Some visits, each a walk at random from the same place, [[signal at on?] ..], where all that
  can be used is as it was in the beginning. `never` is a place where it is never tried, and at those that are
  `stuck` it changes nothing."
  [{:keys [from moves use go alike]} seed never stuck]
  (let [r (java.util.Random. seed) signals (into [use use] (sort (keys moves)))]
    (mapcat (fn [_]
              (loop [at from on #{} walk [[nil from false]] n 0]
                (if (= 20 n) walk
                    (let [signal (nth signals (.nextInt r (count signals)))]
                      (if (and (= use signal) (= never at)) (recur at on walk n)
                          (let [on (cond-> on (and (= use signal) (alike at) (not (contains? stuck at))) ((if (on at) disj conj) at)) at (if (= use signal) at (go at signal))] (recur at on (conj walk [signal at (contains? on at)]) (inc n))))))))
            (range 6))))

(defn- lived
  "The state after a walk. To use what can be used :clicks if that opens it."
  [{:keys [look use alike]} state walk]
  (reduce (fn [state [signal at on?]] (:state (frames/observe-transition state (cond-> {:signal signal :shows {:look (walks/pattern (look at on?))}} (= use signal) (assoc :outcome {:clicks (boolean (and on? (alike at)))})) {}))) state walk))
(defn- knowing [{:keys [moves]}] (ruled/known-to (ruled/by-moves moves)))
(defn- to-there "The way from the beginning to a place, in a new visit." [{:keys [from go ways]} to] (reduce (fn [walk signal] (conj walk [signal (go (second (peek walk)) signal) false])) [[nil from false]] (ways to)))
(defn- tried "How often what can be used was, by where that was." [{:keys [use alike]} walk] (frequencies (for [[[_ at] [signal]] (partition 2 1 walk) :when (and (= use signal) (alike at))] at)))
(defn- number [state sensed] (second (looks/learn (get-in state [:senses :look]) (walks/pattern sensed))))

(defn- after "What is foretold of a signal where the agent is." [state signal] (:hypotheses (frames/generative-step state (frames/place-belief state) signal {})))
(defn- foretold
  "How likely it is that what is at a place shows something else once it is used, and that it does not."
  [{:keys [use look alike]} state]
  (let [by (reduce (fn [all {:keys [weight features]}] (merge-with + all (update-vals (:look features) #(* (double weight) (double %))))) {} (after state use)) at (first alike)]
    (mapv #(get by (number state (look at %)) 0.0) [true false])))
(defn- brought "How likely it is that to use it :clicks." [{:keys [use]} state] (reduce + 0.0 (map (fn [{:keys [weight outcome-dist]}] (* (double weight) (double (get-in outcome-dist [:clicks true] 0.0)))) (after state use))))
(def ^:private known "A world, a walk there and the state after it, by its name, the place where it is never used, the seed and the places where that does nothing."
  (memoize (fn [name never seed stuck] (let [world (worlds name) walk (visits world seed never stuck)] [world (vec walk) (lived world (knowing world) walk)]))))
(defn- by-now "What the agent knows once it came to a place in a new visit." [world state to] (lived world state (to-there world to)))
(defn- goes-on "It goes on by a signal where it is, and that `opens?` it or not." [world state at signal opens?] (lived world state [[signal at opens?]]))

(def ^:private chosen
  "Walks on which it was tried more than twice at two of the others, never at this one, where the agent came in more than one
  visit, and that led to all places."
  {"rooms" {[1 0] 1 [3 2] 2} "algebra" {72 3 8 3}})

(deftest what-it-did-at-one-it-does-at-the-next-one-like-it
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[world walk state] (known name never seed #{}) often (tried world walk) at (fn [to] (foretold world (by-now world state to)))]
        (is (< 1 (count (filter #(< 1 (long (val %))) often))) (pr-str often))
        (is (not (contains? often never)))
        (doseq [[to n] often :when (< 2 (long n))] (is (< 0.8 (double (first (at to)))) (str "where it was used, " to)))
        (is (< 0.7 (double (first (at never)))) (pr-str (at never)))
        (is (< 0.6 (double (brought world (by-now world state never)))) "and it brings the same")))))

(deftest it-is-a-rule-of-all-that-look-like-that
  ;; the rule is not of the place where it was never tried, and tells where it was
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[{:keys [use look alike] :as world} walk state] (known name never seed #{}) now (by-now world state never) [shut open] (map #(number now (look never %)) [false true]) here (dec (count (:log now)))
            all (filter #(and (= use (:signal %)) (= #{shut} (get-in % [:guard :shows :look])) (= {:look open} (into {} (:after (first (:effects %)))))) (frames/feature-rules now here))
            {rules nil of-here true} (group-by #(when (get-in % [:guard :at]) true) all)
            where (into #{} (comp (mapcat (comp vals :readings)) (mapcat :place-refs)) rules) told (reduce + 0.0 (map :weight all))]
        (is (seq rules) "it says so of all that show this")
        (is (< (reduce + 0.0 (map :weight of-here)) 0.05) "and next to nothing of this one alone")
        (is (seq where))
        (is (every? (fn [[_ first-there]] (contains? (disj alike never) (second (nth walk first-there)))) where) "it was seen at the others")
        (is (< (abs (- told (double (first (foretold world now))))) 0.05) (pr-str told (foretold world now)))))))

(deftest what-was-seen-there-before-tells-what-it-is
  ;; it was only seen shut there, and is found open when the agent comes again. What it does then is what those do that were seen shut at first
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[world _ state] (known name never seed #{}) [opens shuts] (foretold world (lived world state (assoc-in (to-there world never) [(count (get-in world [:ways never])) 2] true)))]
        (is (< 0.5 (double shuts)) (pr-str opens shuts))))))

(deftest what-was-found-at-one-may-be-found-at-the-next
  ;; one of them was open once when the agent came. So the next one may be as well, though it was shut each time. That is foretold before the agent is there
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[{:keys [look ways] :as world} walk state] (known name never seed #{}) [other] (first (sort-by (comp - val) (tried world walk))) found (lived world state (assoc-in (to-there world other) [(count (ways other)) 2] true))
            next-to (fn [state] (lived world state (pop (to-there world never)))) likely (fn [state shows] (reduce + 0.0 (map (fn [{:keys [weight features]}] (* (double weight) (double (get (:look features) (number state shows) 0.0)))) (after state (peek (ways never))))))
            [before now] (map #(likely (next-to %) (look never true)) [state found])]
        (is (= 0.0 before) "it was never seen like that by one who came")
        (is (< 0.001 now 0.2) (pr-str now))
        (is (< (* 5.0 now) (likely (next-to found) (look never false))) "it is most likely shut")))))

(deftest how-the-place-itself-was-filed-is-no-proof
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[{:keys [moves] :as world} _ state] (known name never seed #{}) now (by-now world state never) here (dec (count (:log now))) place (@#'inference/at-moment now (first (:guesses now)) here)
            may-stand (fn [state] (@#'inference/may-stand (@#'inference/asking state) (set (keys moves)) place))]
        (is (get-in now [:before :memory :where place]) "it is filed as what stands there")
        (is (< 1 (count (may-stand now))))
        (is (= (may-stand now) (may-stand (update-in now [:before :memory] @#'memory/taken-out place))))))))

(deftest one-that-is-different-stays-so
  ;; at one of them it was tried and does nothing. That is known of this one, the next one is still more likely to be as those are of which there are more
  (doseq [[name [never seed stuck]] {"rooms" [[1 2] 55 [3 0]] "algebra" [72 57 8]}]
    (testing name
      (let [[world walk state] (known name never seed #{stuck}) often (tried world walk) at (fn [to] (foretold world (by-now world state to)))]
        (is (and (< 2 (often stuck 0)) (< 1 (count (filter #(< 2 (long (val %))) (dissoc often stuck))))) (pr-str often))
        (is (not (contains? often never)))
        (is (< 0.8 (double (second (at stuck)))) "nothing comes of it there")
        (doseq [[to n] (dissoc often stuck) :when (< 2 (long n))] (is (< 0.8 (double (first (at to)))) (str "it opens at " to)))
        (let [[opens stays] (at never)]
          (is (< 0.5 (double opens)) "where it was never tried it is most likely to open")
          (is (< (double stays) (+ 0.05 (/ 1.0 (count often)))) "that it does not is hardly more likely than that this is one more like that"))))))

(deftest what-it-does-itself-counts-more-than-what-others-do
  ;; once it was tried and did nothing it is known not to be as the others are, in this visit and after it. Nothing is learned of the others from that
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[{:keys [use alike] :as world} walk state] (known name never seed #{}) now (by-now world state never) once (goes-on world now never use false) twice (goes-on world once never use false) opens (fn [state] (double (first (foretold world state))))
            [other] (first (sort-by (comp - val) (tried world walk)))]
        (is (< (opens twice) (opens once) (opens now)))
        (is (< (opens once) 0.5))
        (is (< (opens (by-now world twice never)) 0.4) "it is so in the next visit")
        (is (< (abs (- (opens (by-now world twice other)) (opens (by-now world state other)))) 0.05) (str "at " other " it is as before"))))))

(deftest where-signals-lead-is-of-the-place
  ;; what is there does not say where the agent gets from there. Some of these signals lead nowhere at others that look the same, and were never given at this one
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[{:keys [moves go alike]} walk state :as all] (known name never seed #{}) given (into #{} (map (fn [[[_ at] [signal]]] [at signal])) (partition 2 1 walk)) world (first all) now (by-now world state never) moment (into {} (map-indexed (fn [moment [_ at]] [at moment])) walk)]
        (doseq [signal (keys moves) :let [to (go never signal) nowhere (filter #(and (given [% signal]) (= % (go % signal))) (disj alike never))] :when (and (not (given [never signal])) (not= never to) (moment to))]
          (is (< 0.5 (reduce + 0.0 (map :weight (filter #(= (frames/place-ref now (moment to)) (:place %)) (after now signal))))) (pr-str signal "leads nowhere from" nowhere)))))))

(deftest what-a-way-brings-goes-with-what-stands-there
  ;; each signal hums where such a thing stands, those as well by which the agent goes on from there. Where these lead is of the place, and what they bring is as all else
  (doseq [name (keys worlds)]
    (testing name
      (let [cases (for [[never seed] ({"rooms" {[3 2] 15 [1 0] 17} "algebra" {8 1 18 35}} name) :let [[{:keys [look moves alike] :as world} walk] (known name never seed #{}) given (into #{} (map (fn [[[_ at on?] [signal]]] [at signal (boolean on?)])) (partition 2 1 walk))]
                        signal (keys moves) :when (and (not (given [never signal false])) (< 1 (count (filter #(given [% signal false]) alike))))]
                    [never signal world walk])
            humming (fn [{:keys [look alike]} state walk]
                      (reduce (fn [state [[_ from] [signal at on?]]] (:state (frames/observe-transition state (cond-> {:signal signal :shows {:look (walks/pattern (look at on?))}} signal (assoc :outcome {:hums (boolean (alike from))})) {}))) state (map vector (cons nil walk) walk)))]
        (is (< 3 (count cases)) "ways that were never taken there, and were from two of the others")
        (doseq [[never all] (group-by first cases) :let [[_ _ world walk] (first all) now (humming world (humming world (knowing world) walk) (to-there world never))] [_ signal] all
                :let [hums (reduce + 0.0 (map (fn [{:keys [weight outcome-dist]}] (* (double weight) (double (get-in outcome-dist [:hums true] 0.0)))) (after now signal)))]]
          (is (< 0.5 hums) (pr-str never signal hums)))))))

(deftest one-that-does-something-else-makes-no-other-less-sure
  ;; some of these signals lead on from one of them and nowhere from the next one, but at each always the same. So none of that is by chance
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[_ _ {:keys [memory]}] (known name never seed #{})] (is (< (reduce + (map * (:doubts memory) [0.001 0.01 0.1 1.0])) 0.015) (pr-str (:doubts memory)))))))

(deftest how-much-goes-along-is-learned
  ;; all of them open. Where a signal of the rules leads is of the place, and so it goes from one of them where there is no way from the next one
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [along (fn [state named?] (double (get-in state [:memory :along named?]))) state (peek (known name never seed #{}))]
        (is (< (- 1.0 (along state false)) (* 0.25 (- 1.0 (along frames/nothing false)))) "what they do is what the others do")
        (is (< (along state true) (* 0.25 (along frames/nothing true))) "and where they lead is not")))))

(deftest how-often-a-frame-is-new-is-not-told-by-what-stands-there
  ;; the agent was in five that have nothing in common but the lamp where it came in. That lamp is always the same one, so what stands at
  ;; a place is hardly ever new. But where the agent comes in and sees it, it was hardly ever before
  (doseq [[name {:keys [moves go from]}] worlds]
    (testing name
      (let [r (java.util.Random. 3) signals (vec (sort (keys moves))) seen (fn [state signal shows] (:state (frames/observe-transition state {:signal signal :shows {:look (walks/pattern shows)}} {})))
            visit (fn [state k] (let [shows (fn [at] (if (= from at) [:lamp] [:only-in k at]))]
                                  (loop [state (seen state nil (shows from)) at from n 0] (if (= n 40) state (let [signal (nth signals (.nextInt r 4)) to (go at signal)] (recur (seen state signal (shows to)) to (inc n)))))))
            now (seen (reduce visit (ruled/known-to (ruled/by-moves moves)) (range 5)) nil [:lamp]) new (reduce + 0.0 (map :weight (filter #(= (dec (count (:log now))) (first (:place %))) (frames/place-belief now))))
            often (fn [role] (reduce + 0.0 (map * (get-in now [:memory :news role]) @#'memory/news)))]
        (is (= 5 (count (frames/outline now))) "each is a frame of its own")
        (is (< (often :stands) 0.3) "that a new one stands somewhere, against that it is one that is known from one place")
        (is (< 5.0 (often :met)) "that the agent comes to a new one, against that it was there once")
        (is (< 0.25 new 0.5) "so it may well be new, though any of these five foretells the lamp")))))

(deftest how-often-a-way-led-to-something-new-is-told-by-this-visit-too
  ;; each signal leads to what the agent never saw. If each of these is a frame of its own the next one is as likely new as it is that one more in a row is, whichever the rate may be
  (doseq [[name signal] {"rooms" :through "algebra" :squared}]
    (testing name
      (let [in-a-row (fn [n] (reduce + (map (fn [rate] (reduce * (/ 1.0 rate) (map #(/ rate (+ % rate)) (range n)))) [0.1 1.0 10.0 100.0])))]
        (reduce (fn [state n]
                  (let [{:keys [guesses] :as state} (:state (frames/observe-transition state {:signal (when (< 1 n) signal) :shows {:look (walks/pattern [name n])}} {})) guess (some (fn [{:keys [sizes] :as guess}] (when (= n (count (filter vector? (keys sizes)))) guess)) guesses)]
                    (testing (str "after " n)
                      (is (= n (count (:pieces guess))) "one guess has it like that")
                      (is (< (abs (- (/ (in-a-row (inc n)) (in-a-row n)) (reduce + (map :likely (:new (@#'inference/choices state guess)))))) 1.0e-9)))
                    state))
                (assoc frames/nothing :next-fit 1000000) (range 1 7))))))

(deftest what-looks-otherwise-is-something-else
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[{:keys [from]} _ state :as all] (known name never seed #{}) world (first all)]
        (is (< (double (first (foretold world (lived world state [[nil from false]])))) 0.02))))))

(deftest what-is-foretold-there-is-what-it-costs-when-it-comes
  (doseq [name (keys worlds) [never seed] (chosen name)]
    (testing [name never]
      (let [[{:keys [use look moves go] :as world} _ state] (known name never seed #{}) now (by-now world state never)]
        (doseq [[signal at on?] (concat [[use never true] [use never false]] (map (fn [signal] [signal (go never signal) false]) (keys moves)))
                :let [shows (look at on?) [told open] (walks/look-told now (after now signal) (keys (:looks (get-in now [:senses :look]))) (number now shows))
                      comes (Math/exp (:log-likelihood (frames/observe-transition now {:signal signal :shows {:look (walks/pattern shows)}} {})))]]
          (is (<= (- told 1.0e-6) comes (+ told open 0.02)) (pr-str signal at on? told open comes)))))))

(deftest how-often-the-odd-one-was-tried-is-of-that-one
  ;; the stuck one is one more that is like that, also if the agent goes on to try it
  (doseq [[name [never seed stuck]] {"rooms" [[1 2] 55 [3 0]] "algebra" [72 57 8]}]
    (testing name
      (let [[{:keys [use] :as world} _ state] (known name never seed #{stuck}) tries (fn [n] (fn [state] (reduce (fn [state _] (goes-on world state stuck use false)) (by-now world state stuck) (range n))))
            at (fn [state] (foretold world (by-now world state never))) [opens stays] (at state) [opens' stays'] (at ((tries 8) state))]
        (is (< 0.5 (double opens')) (pr-str opens opens'))
        (is (< (abs (- (double stays') (double stays))) 0.05) (pr-str stays stays'))))))

;; ---------------------------------------------- which of them go along with each other

(def ^:private nothing-usual "Nine looks are known, and nothing of what usually comes of a signal." {:usual {} :rules (ruled/by-moves {:a [0 1] :b [0 -1]}) :looks {:looks (zipmap (range 9) (repeat {}))} :its-own #{} :ties []})
(def ^:private use-it "It is used while look 0 is shown." [0 :use])
(defn- as-doubted "What is known in all, if so much goes along and the four doubts are so likely." [along doubts] {:doubts doubts :guarded 0.1 :along {true along false along}})
(defn- told "How likely each outcome is where the same stands as at some places that `each` tell what came of it." [state level each outs] (mapv (fn [out] (Math/exp (- (place/as-stands state level use-it each out)))) outs))
(defn- by-all-sets
  "The same by the sum over all sets of these places that may go along with each other, but for none at all."
  [state {:keys [along] :as level} each outs]
  (let [base #(place/anywhere state use-it %) cost (fn [known outs] (place/run-cost level known outs base)) along (double (along false)) usual (mapv #(cost nil %) each) places (range (count each))
        sets (next (reduce (fn [sets place] (into sets (map #(conj % place)) sets)) [#{}] places))
        ways (for [those sets :let [known (apply merge-with + (map each those))]]
               [(+ (* (count those) (- (Math/log along))) (* (- (count each) (count those)) (- (Math/log (- 1.0 along)))) (double (cost nil known)) (reduce + 0.0 (map usual (remove those places)))) known])
        odds (fe/belief (map (comp - first) ways))]
    (mapv (fn [out] (+ (* along (reduce + 0.0 (map (fn [p [_ known]] (* p (Math/exp (- (cost known out))))) odds ways))) (* (- 1.0 along) (Math/exp (- (cost nil out)))))) outs)))
(def ^:private each-look (mapv #(hash-map % 1) (range 9)))
(defn- places-at-random
  "What came of it at some places, [{look times} ..]. One place mostly does one thing, and most do the same as others."
  [^java.util.Random r]
  (let [pick (fn [some] (nth some (.nextInt r (count some)))) likely (pick [[1 1 1 1 2] [1 1 2 2 3] [1 1 1 1 1 1 1 2] [1 2 3 4]])]
    (vec (repeatedly (+ 1 (.nextInt r 5)) (fn [] (let [own (pick likely)] (frequencies (vec (repeatedly (inc (.nextInt r 4)) #(if (< (.nextDouble r) 0.85) own (pick likely)))))))))))

(deftest what-is-told-is-close-to-what-all-sets-of-them-tell
  (let [r (java.util.Random. 5) one-of (fn [some] (nth some (.nextInt r (count some)))) mean (fn [some] (/ (reduce + some) (count some)))
        gaps (vec (for [along [0.05 0.3 0.6 0.9 0.99] _ (range 60)
                        :let [level (as-doubted along (one-of [[0.25 0.25 0.25 0.25] [1.0 0.0 0.0 0.0] [0.0 0.0 1.0 0.0] [0.0 0.0 0.0 1.0]])) each (places-at-random r)
                              most (fn [by] (reduce max (map (fn [a b] (abs (by a b))) (told nothing-usual level each each-look) (by-all-sets nothing-usual level each each-look))))]]
                    {:along along :off (most -) :nats (most #(Math/log (/ (double %1) (double %2)))) :each each})) worst (apply max-key :off gaps)]
    (is (< (mean (map :off gaps)) 0.004))
    (is (< (:off worst) 0.09) (pr-str worst))
    (is (< (mean (map :nats (filter (comp #{0.3 0.6} :along) gaps))) 0.04) "what it takes that each of them goes along with the others counts as well")))

(deftest what-comes-of-it-is-not-told-by-what-it-is-called
  ;; as many places do each of these things, however many there are
  (let [level (as-doubted 0.9 [0.25 0.25 0.25 0.25])]
    (doseq [n [2 3 4 6] :let [ps (told nothing-usual level (mapv #(hash-map % 2) (range 1 (inc n))) (subvec each-look 1 (inc n)))]] (is (< (abs (- (reduce max ps) (reduce min ps))) 1.0e-9) (pr-str n ps)))
    (testing "nor if one of them did one as often as the other"
      (let [[a b] (told nothing-usual level [{1 3} {2 3} {1 1 2 1}] [{1 1} {2 1}])] (is (< (abs (- a b)) 1.0e-9) (pr-str a b))))))

(deftest all-that-may-come-adds-up-to-one
  (let [r (java.util.Random. 6)]
    (dotimes [_ 40]
      (let [each (places-at-random r) level (as-doubted 0.8 [0.25 0.25 0.25 0.25])]
        (is (< (abs (- 1.0 (reduce + (told nothing-usual level each (conj each-look {:never-met 1} {:out 1}))))) 1.0e-9) (pr-str each))))))

(deftest it-is-the-same-if-the-agent-shows-something-itself
  ;; that it had nothing at any of these places makes no difference
  (let [r (java.util.Random. 7) level (as-doubted 0.8 [0.25 0.25 0.25 0.25]) with-had (partial hash-map nil)]
    (dotimes [_ 20]
      (let [each (places-at-random r)]
        (is (every? #(< (abs (double %)) 1.0e-9) (map - (told nothing-usual level each each-look) (told (assoc nothing-usual :its-own #{:sign}) level (mapv with-had each) (mapv with-had each-look)))) (pr-str each))))))

(deftest what-is-next-to-impossible-is-still-told
  ;; both ways that it may be are less likely than any number can tell
  (with-redefs [inference/met-there (fn [& _] #{}) senses/unmet? (constantly true) senses/all-along-ways (fn [& _] [[:a :a 0.5] [:b :b 0.5]])]
    (is (< (abs (- 800.0 (@#'inference/still-the-other {} {} [0 []] [:some] :look (fn [_ _] 800.0)))) 1.0e-9)))
  (with-redefs [inference/by-now (fn [_ guess & _] [[guess 0.5] [guess 0.5]]) inference/dearer (fn [& _] (fn [_ _] 800.0)) inference/arriving (fn [& _] 3.0)]
    (is (< (abs (- 797.0 (:cost (@#'inference/found-now {} {:cost 0.0 :prior 0.0 :last {[0 []] {:was 1 :since [:a]}}} [0 []] :look)))) 1.0e-9))))
