(ns holon.columns.unlearned-test
  "Following a visit without learning from it. It is known where the agent is and what comes
  next as well as ever, and once the visit is over all is as it was before."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing]
            [holon.columns.looks :as looks]
            [holon.columns.ruled :as ruled]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.walks :as walks]))

(def ^:private lids
  "A room of 3 x 3 with a lid at two of its places. :use opens one, and shuts it again."
  (let [moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} ats (set (for [x (range 3) y (range 3)] [x y]))]
    {:from [0 0] :moves moves :use :use :alike #{[1 0] [2 2]} :go (fn [at signal] (let [to (mapv + at (moves signal))] (if (ats to) to at)))}))

(def ^:private numbers
  "All products of two twos and two threes, and of fewer. :turn writes some of them as one over it, and back again."
  (let [moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]}]
    {:from 1 :moves moves :use :turn :alike #{2 36}
     :go (fn [n signal] (let [to (case signal :double (* 2 n) :halve (/ n 2) :triple (* 3 n) :third (/ n 3))] (if (and (integer? to) (zero? (mod 36 to))) to n)))}))

(def ^:private worlds {"rooms" lids "algebra" numbers})

(defn- visit
  "A walk at random from where all begin, [[signal at on?] ..], with all that can be used as it was in the beginning."
  [{:keys [from moves use alike go]} seed steps]
  (let [r (java.util.Random. seed) signals (into [use] (sort (keys moves)))]
    (loop [at from on #{} walk [[nil from false]]]
      (if (= steps (dec (count walk))) walk
          (let [signal (nth signals (.nextInt r (count signals))) on (cond-> on (and (= use signal) (alike at)) ((if (on at) disj conj) at)) at (if (= use signal) at (go at signal))]
            (recur at on (conj walk [signal at (contains? on at)])))))))

(defn- step "What comes of one step." [state [signal at on?] & [budget]] (frames/observe-transition state {:signal signal :shows {:look (walks/pattern [at on?])}} (or budget {})))
(defn- lived "The state after a walk." [state walk & [budget]] (reduce (fn [state step'] (:state (step state step' budget))) state walk))
(def ^:private only {:learn? false})
(defn- knowing [{:keys [moves]}] (ruled/known-to (ruled/by-moves moves)))
(def ^:private known "The state after three visits, by the name of the world." (memoize (fn [name] (let [world (worlds name)] (reduce #(lived %1 (visit world %2 14)) (knowing world) [1 2 3])))))
(defn- foretold [state signal] (dissoc (frames/generative-step state (frames/place-belief state) signal {}) :state))

(deftest it-knows-as-well-where-it-is-and-what-comes
  (doseq [[name {:keys [moves use] :as world}] worlds]
    (testing name
      (reduce (fn [[learns only-follows] now]
                (let [a (step learns now) b (step only-follows now only) [learns only-follows :as both] (map :state [a b])]
                  (is (= (:log-likelihood a) (:log-likelihood b)))
                  (is (= (frames/place-belief learns) (frames/place-belief only-follows)))
                  (is (= (foretold learns use) (foretold only-follows use)))
                  (is (some? (:evidence a)))
                  (is (nil? (:evidence b)) "nothing is kept of it")
                  both))
              [(known name) (known name)] (visit world 4 14)))))

(deftest once-it-is-over-all-is-as-it-was
  (doseq [[name world] worlds]
    (testing name
      (let [state (known name) [now after] (map #(visit world % 14) [4 7]) followed (reduce #(lived %1 (visit world %2 14) only) state [4 5 6])]
        (is (not= state followed))
        (is (= [] (take 3 (@#'structure-test/strange followed))))
        (is (= (lived state after) (lived followed after)) "who learns goes on as if nothing had been")
        (is (= (lived state now only) (lived followed now only)) "and who does not begins with the same each time")))))

(deftest it-is-kept-once-whichever-way-to-explain-it-is-the-best
  ;; in the midst of the visit another way than the likeliest is made the first one, so they change places at the next step
  (doseq [[name world] worlds]
    (testing name
      (let [state (known name) [begun more] (split-at 2 (visit world 4 4)) {[other & others] :others :keys [kept] :as now} (lived state begun only)
            turned (assoc other :kept kept :others (into [(assoc now :kept nil :others [])] others)) followed (lived turned more only)]
        (is (= (@#'filing/way (lived now more only)) (@#'filing/way followed)) "the likeliest is the first one again")
        (is (= [] (take 3 (@#'structure-test/strange followed))))
        (is (= state kept (:kept followed)))))))

(deftest what-happens-is-known-as-long-as-it-lasts
  ;; what was used once is open, also when the agent comes back to it. In the next visit it is shut
  (doseq [[name {:keys [from moves use go] :as world}] worlds :let [at ({"rooms" [1 0] "algebra" 2} name) [there back] ({"rooms" [:c :d] "algebra" [:double :halve]} name)]]
    (testing name
      (let [state (known name)
            shows (fn [state on?] (let [sense (get-in state [:senses :look]) all (keys (:looks sense)) look (second (looks/learn sense (walks/pattern [at on?])))] (first (walks/likely (:hypotheses (foretold state there)) all look))))
            begun (lived state [[nil from false]] only) used (lived begun [[there at false] [use at true] [back from false]] only) next-one (lived used [[nil from false]] only)]
        (is (< 0.8 (shows used true)))
        (is (< (shows used false) 0.05))
        (is (= (map #(shows begun %) [true false]) (map #(shows next-one %) [true false])))
        (is (< (shows next-one true) 0.2) "in the next one it may be shut")))))

(deftest a-visit-that-was-not-learned-is-not-learned-to-its-end
  (doseq [[name world] worlds]
    (testing name
      (let [state (known name) [now after] (map #(visit world % 14) [4 7]) [begun more] (split-at 6 now) part (lived state begun)]
        (is (= (lived state after) (lived (lived (lived state begun only) more) after)) "what follows would have no beginning")
        (is (nil? (:evidence (step (lived state begun only) (first more)))))
        (is (= (lived part after) (lived (lived part more only) after)) "what was learned before that stays")))))

(deftest nothing-is-looked-for-meanwhile
  (doseq [[name world] worlds]
    (testing name
      (let [state (assoc (known name) :next-fit 1) times (atom 0) again (deref #'filing/again)]
        (with-redefs [filing/again (fn [state] (swap! times inc) (again state))]
          (let [followed (lived state (visit world 4 14) only)]
            (is (zero? (long @times)))
            (is (= (select-keys state [:rulesets :held :ties :hints :its-own]) (select-keys followed [:rulesets :held :ties :hints :its-own])))
            (lived followed [[nil (:from world) false]])
            (is (= 1 (long @times)) "that is done when it learns again")))))))

(deftest a-state-that-was-written-down-goes-on-the-same
  (doseq [[name world] worlds]
    (testing name
      (let [[now after] (map #(visit world % 14) [4 7]) [begun more] (split-at 6 now) state (lived (known name) begun only) copy (binding [*read-eval* false] (read-string (pr-str state)))]
        (is (= (map :log-likelihood (reductions (fn [{:keys [state]} now] (step state now only)) {:state state} more)) (map :log-likelihood (reductions (fn [{:keys [state]} now] (step state now only)) {:state copy} more))))
        (is (= (lived state after) (lived copy after)))))))

(deftest nobody-is-told-of-what-was-not-learned
  ;; whoever reads the map in the midst of such a visit finds what was learned, and where the agent is by what is known
  (doseq [[name world] worlds]
    (testing name
      (let [state (known name) readings {:outline frames/outline :shows frames/shows :rulesets frames/rulesets :links frames/links :parts frames/parts :ways (comp :ways frames/ways)}
            [learned more] (split-at 6 (visit world 4 14)) begun (lived state learned)]
        (doseq [[what read] readings]
          (testing what
            (is (= (read state) (read (lived state (concat learned more) only))) "of the whole visit")
            (is (= (read begun) (read (lived begun more only))) "of the rest of it")
            (is (= (read state) (read (lived state [[:a :nowhere false] [nil :elsewhere false]] only))) "of what was never seen")))
        (let [followed (lived state learned only)] (is (= (:here (frames/ways begun)) (:here (frames/ways followed))) "it is known where the agent is"))))))

(deftest how-much-is-in-doubt-does-not-wait-for-the-end-of-a-visit
  ;; what a place did in this visit goes on from what it did before. It is as much in doubt as once the visit is over
  (doseq [[name world] worlds]
    (testing name
      (let [now (lived (known name) (visit world 4 14)) after (lived now [[nil (:from world) false]]) doubts (fn [state] (get-in (@#'filing/doubted state) [:memory :doubts]))]
        (is (= 4 (count (doubts now)) (count (doubts after))))
        (is (every? #(< (abs %) 1.0e-9) (map - (doubts now) (doubts after))))
        (is (not= [0.25 0.25 0.25 0.25] (doubts now)))))))
