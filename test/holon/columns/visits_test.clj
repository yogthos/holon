(ns holon.columns.visits-test
  "What a visit was that is over. When it ends the agent may still not know where it
  was, and what it found there it may only learn once. What came later tells which it was, so
  until then all that it may have been goes on, each as likely as it was, and nothing that
  is taken for granted in one of them is proof of it."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames] [holon.columns.frame-filing :as filing] [holon.columns.frame-memory :as memory]
            [holon.columns.generative-test :as generative-test]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.free-energy :as fe]
            [holon.rng :as rng]))

;; ---------------------------------------------------------------- two domains

;; Two frames that are the same in one part and not in another, where the agent came to know both. Behind the part that is the
;; same are two places that it was not at then, and what they show tells the two apart once it was there in both. It goes `:around`
;; in both from a place that `:tells` which it is, goes `:on` from where they are the `:same`, and `:then` there from where it
;; knows, by so many signals to places that are `:known`.

(defn- written "A number as it is written in a base." [base n] (let [digit (str (nth "0123456789abcdef" (rem n base)))] (if (< n base) digit (str (written base (quot n base)) digit))))
(def ^:private twins
  {"rooms" {:moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}
            :shows (for [own [[:lamp :bed :desk :mirror :rug :plant] [:sink :oven :stool :fridge :scales :clock]]] (into {[0 0] :door [1 0] :table [2 0] :shelf [3 0] :window} (map vector [[0 1] [1 1] [2 1] [0 2] [1 2] [3 1]] own)))
            :tells [0 1] :around [:a :c :b :c :b :d :d :a :a :b :c :b :c :a :d :a :d :b] :same [1 0] :on [:c :c :a] :then [:b :c :c :c :a] :known 3}
   ;; numbers that are twice or three times one another, as they are written in the bases five and sixteen
   "algebra" {:moves {:double [1 0] :halve [-1 0] :triple [0 1] :third [0 -1]}
              :shows (let [numbers {[0 0] 1 [1 0] 2 [2 0] 4 [0 1] 3 [1 1] 6 [2 1] 12 [0 2] 9 [1 2] 18 [3 0] 8 [3 1] 24}] (for [base [5 16]] (update-vals numbers (partial written base))))
              :tells [0 2] :around [:double :third :double :third :halve :halve :triple :triple :third :double :third :double :triple :halve :triple :halve] :same [1 0] :on [:double :double :triple]
              :then [:third :third :double :double :double :triple] :known 4}})

(def ^:private further
  "The same with four more places behind that, which tell more: one visit to them is enough to say what the one before it was."
  (let [more {"rooms" [[{[4 1] :vase [4 0] :piano [5 0] :sofa [5 1] :easel} {[4 1] :bin [4 0] :sieve [5 0] :kettle [5 1] :apron}] [:c :b :c :a]]
              "algebra" [(for [base [5 16]] (update-vals {[4 1] 48 [4 0] 16 [5 0] 32 [5 1] 96} (partial written base))) [:double :third :double :triple]]}]
    (into {} (for [[name world] twins :let [[shows on] (more name)]] [name (-> world (update :shows (partial map merge) shows) (update :on into on) (update :then into on))]))))

(defn- visit "A visit to one of both, [[signal sensed] ..]." [{:keys [moves shows]} one from signals]
  (let [shown (nth shows one)] (first (reduce (fn [[walk at] signal] (let [to (mapv + at (moves signal)) to (if (shown to) to at)] [(conj walk [signal (walks/pattern (shown to))]) to])) [[[nil (walks/pattern (shown from))]] from] signals))))

(defn- on "Goes on with some visits: [state nats left-out all-asked?]." [state budget visits]
  (reduce (fn [[state nats] [signal sensed]] (let [{:keys [state log-likelihood left-out all-asked?]} (frames/observe-transition state {:signal signal :shows {:look sensed}} budget)] [state (- nats log-likelihood) left-out all-asked?])) [state 0.0] (apply concat visits)))

(defn- as-likely "How likely it is that a signal leads to that look." [state budget [signal sensed]] (Math/exp (- (second (on state budget [[[signal sensed]]])))))

(defn- taken-for
  "What the agent takes the place for where it was at a moment: how likely it was in the frame where it
  was at the one or at the other of two moments. If it takes both for the same frame it was in neither."
  [state moment both]
  (let [frame-at (fn [reading moment] (first (:to (first (frames/steps state reading [moment])))))]
    (reduce (fn [sums {:keys [reading weight]}] (let [frames (map #(frame-at reading %) both)] (if (apply = frames) sums (mapv (fn [sum frame] (if (= frame (frame-at reading moment)) (+ sum weight) sum)) sums frames))))
            [0.0 0.0] (filter :place (frames/place-belief state)))))

(def ^:private lived
  "An agent that was in both frames three times, and so is sure that they are two, `:known`. Then three times it is where they are the same and goes to the places behind it,
  in the one that is `:truth`: how it is `:in` the first of these visits, and `:after` all of them. How it `:goes` to a frame
  from where it knows which it is, and what it takes the first of these visits for by now, `:taken-for` [one other]."
  (memoize
   (fn [{:keys [moves tells around same then] :as world} truth budget]
     (let [rules (ruled/by-moves moves) tours (for [_ (range 3) one [0 1]] (visit world one tells around)) again (visit world truth same (:on world))
           [known] (on (assoc (ruled/known-to rules) :held [rules]) budget tours) [in] (on known budget [again]) firsts [1 (inc (count (first tours)))] moment (+ (count (:log known)) (count (:on world)))]
       {:known known :in in :after (first (on in budget [again again])) :goes #(visit world % tells then) :taken-for #(taken-for % moment firsts)}))))

(defn- story [name truth budget] (lived (twins name) truth budget))
(defn- open? [[one other]] (and (< 0.3 one 0.7) (< 0.3 other 0.7) (< 0.95 (+ one other) 1.0001)))
(def ^:private as-it-is "Goes through all once more, and asks for nothing else." {:asked {:rules 0 :ties 0 :readings 0}})
(defn- at-once "Goes through all once more with the next look." [state] (assoc state :next-fit (count (:log state))))

;; -------------------------------------------------------- it is open until it shows

(deftest what-a-visit-was-stays-open-until-it-shows
  (doseq [name (keys twins) truth [0 1]]
    (testing (str name " " truth)
      (let [{:keys [in after goes taken-for]} (story name truth {}) [told] (on after {} [(goes (- 1 truth)) (goes truth)])]
        (is (open? (taken-for in)) "nothing tells as long as the visit goes on")
        (is (open? (taken-for after)) "nor by what is the same in both")
        (is (< 0.9 (nth (taken-for told) truth)) "until it was in both at the places behind it")))))

(deftest a-place-is-called-as-in-the-reading-that-is-asked
  ;; what a visit was says where the agent was then, so another reading may call that place something else
  (doseq [name (keys twins)]
    (testing name
      (let [{:keys [after known]} (story name 0 {}) belief (filter :place (frames/place-belief after)) moments (range (count (:log after))) disputed (+ (count (:log known)) (count (:on (twins name))))
            called (fn [{:keys [reading]}] (mapv #(frames/place-ref after reading %) moments)) names (map called belief)]
        (is (< 1 (count (distinct (map #(nth % disputed) names)))) "it was in one frame or in the other")
        (is (= (first names) (mapv #(frames/place-ref after %) moments)) "without a reading it is the likeliest one")
        (doseq [[{:keys [reading place]} names] (map vector belief names)]
          (is (= place (frames/place-ref after reading place) (peek names)) "it is there by its own name")
          (is (= (keep (fn [{:keys [moment to]}] (when-not (= to (nth names moment)) moment)) (frames/steps after reading (rest moments))) []))
          (is (= names (mapv #(frames/place-ref after reading %) names)) "and a name stays what it is")
          (is (= names (mapv #(frames/place-ref (frames/in-thought after) reading %) moments))))
        (is (thrown? Exception (frames/place-ref (:known (story name 0 {})) (:reading (first belief)) 0)) "a reading is of one moment")))))

(deftest what-was-found-is-expected-in-either-frame
  (doseq [name (keys twins)]
    (testing name
      (let [{:keys [after goes]} (story name 0 {}) {:keys [known]} (twins name) found (nth (goes 0) (inc known))]
        (doseq [one [0 1] :let [[state] (on after {} [(subvec (goes one) 0 (inc known))])]]
          (is (< 0.4 (as-likely state {} found) 0.8) "it was there in one of both, and what is alike leads on alike"))))))

(deftest it-is-still-open-when-all-is-gone-through-again
  (doseq [name (keys twins)]
    (testing name
      (let [{:keys [after goes taken-for]} (story name 0 {}) [again] (on (at-once after) as-it-is [(subvec (goes 0) 0 1)])]
        (is (< (count (:log after)) (:next-fit again)) "it did")
        (is (open? (taken-for again)))))))

(deftest what-had-no-room-comes-back
  (doseq [name (keys twins) truth [0 1]]
    (testing (str name " " truth)
      (let [{:keys [after goes taken-for]} (story name truth {:ways 0}) [seen] (on after {:ways 0} [(goes (- 1 truth))])
            [again] (on (at-once seen) (assoc-in as-it-is [:asked :readings] 3) [(subvec (goes truth) 0 1)]) [told] (on again {} [(subvec (goes truth) 1)])]
        (is (< 0.95 (apply max (taken-for after))) "one that follows the best one alone is sure at once")
        (is (< 0.9 (nth (taken-for told) truth)) "and it finds the other one once it asks for it")))))

;; Few guesses are enough to ask what a visit may have been. Asked again by more of them it may turn out to be
;; something else, and that is no reason to forget what was found
(deftest what-is-found-with-few-guesses-is-not-lost-with-more
  (doseq [name (keys twins) truth [0 1]]
    (testing (str name " " truth)
      (let [{:keys [after goes]} (story name truth {:ways 0}) [seen] (on after {:ways 0} [(goes (- 1 truth))]) says @#'filing/as nats @#'filing/in-all by-saying @#'filing/by-saying found (atom [])
            again (with-redefs [filing/by-saying (fn [& asked] (let [now (apply by-saying asked)] (when now (swap! found conj [(says now) (nats now)])) now))]
                    (first (on (at-once seen) (assoc-in as-it-is [:asked :readings] 3) [(subvec (goes truth) 0 1)])))
            followed (set (map says (@#'filing/by-each again)))]
        (is (< 1 (count (distinct (map second @found)))) "it was asked")
        (is (= [] (remove (fn [[is cost]] (or (followed is) (< (- (nats again) 1.0e-9) cost))) @found)) (str "one that is cheaper is followed: " (nats again)))))))

;; ------------------------------------------------------------ it is as likely as it is

(def ^:private small "Two short visits and one more, in each domain." {"rooms" [@#'generative-test/house [[:c :c] [:d :a] [:c :c]]] "algebra" [@#'generative-test/numbers [[:next :next] [:before :before] [:before :before]]]})
(def ^:private told-later "The same, and something is found out in them that would have made less of what came before." {"rooms" [@#'generative-test/house [[:a :b] [:a :b] [:a :c]]] "algebra" [@#'generative-test/numbers [[:next :before] [:next :before] [:next :other]]]})

(defn- visits "Short visits to a world, each from where the last one ended." [[{:keys [from leads see]} walks]]
  (first (reduce (fn [[visits at] signals] (let [walk (reductions (fn [[_ at] signal] [signal (leads at signal)]) [nil at] signals)] [(conj visits (mapv (fn [[signal at]] [signal (walks/pattern (see at))]) walk)) (second (last walk))])) [[] from] walks)))

(def ^:private in-hindsight "How surprising all was, by what is known of it now." @#'filing/in-hindsight)

(defn- each-alone
  "How surprising visits are if each reading of each of them is all there is, `said` of those that
  are over, and all that is added up."
  [state said [visit & more]]
  (let [before (in-hindsight state) [state] (on (merge state said) {:ways 0} [visit]) nats (- (in-hindsight state) before)]
    (if (empty? more) nats
        (let [over (@#'filing/as-filed (@#'filing/doubted (merge state said))) now (:visit over) may-be (get-in over [:shares now 1])]
          (- nats (fe/log-sum-exp (for [[reading p] may-be] (- (+ p (each-alone state (-> said (assoc-in [:filed now] reading) (assoc-in [:against now] (dissoc may-be reading))) more))))))))))

(deftest all-of-them-are-as-likely-together-as-each-alone
  (doseq [[worlds later?] [[small false] [told-later true]] [name world] worlds]
    (testing (str name (when later? ", and something is found out later"))
      (let [visits (visits world) begin (assoc frames/nothing :next-fit 1000000 :enough 64) [state on-the-way left-out all-asked?] (on begin {:ways :all} visits) ways (@#'filing/by-each state) all (- (fe/log-sum-exp (map (comp - @#'filing/in-all) ways)))]
        (is (= later? (boolean (some (comp pos? :hindsight) ways))))
        (is (< (abs (- all (each-alone begin {} visits))) 1.0e-6))
        (when-not later? (is (< (abs (- all on-the-way)) 1.0e-6) "and so it was on the way"))
        (is (and (= 0 (:readings left-out)) all-asked?))))))

(def ^:private on-small
  (memoize (fn [name ways]
             (on (assoc frames/nothing :next-fit 1000000) {:ways ways} (visits (small name))))))

(deftest what-a-visit-may-have-been-adds-up-to-one
  (doseq [[name _] small ways [0 1 3 :all]]
    (testing (str name " " ways)
      (let [[state] (on-small name ways) followed (@#'filing/by-each state)]
        (is (if (= :all ways) (< 50 (count followed)) (= (inc ways) (count followed))))
        (is (< (abs (- 1.0 (reduce + (map #(Math/exp (- (double (:apart %)))) followed)))) 1.0e-9) "the likeliest one stands for all that nobody follows")))))

(deftest what-was-ruled-out-since-was-as-likely-as-it-was
  ;; What a visit was taken for when it ended may turn out to be wrong. That it was something less likely has its price
  ;; then, and what is left does not get the share of what is not.
  (doseq [name (keys twins)]
    (testing name
      (let [{:keys [in goes]} (lived (further name) 0 {}) followed (mapcat @#'filing/by-each (reductions (fn [state one] (first (on state {} [(goes one)]))) in [0 1])) unlikely (fn [{:keys [shares gone]}] (reduce + (for [[visit readings] gone :let [may-be (peek (shares visit))]] (- (Math/log (- 1.0 (reduce + (map #(Math/exp (- (double (may-be %)))) (keys readings)))))))))]
        (is (some #(<= 0.3 (unlikely %)) followed) "something was that was likely")
        (is (every? #(<= (unlikely %) (+ 1.0e-9 (:apart %))) followed))))))

(defn- gone-through
  "Goes through all once more by all ways that are followed. `lived` does that for one of them, given
  how surprising it may be at most, and what it has made of it."
  [state ways lived]
  (@#'filing/by-ways (assoc state :ways ways :asked {:rules 0 :ties 0 :readings 0 :views 0})
                     (fn [state most rivals] (map (partial lived most) (@#'filing/relived state most rivals)))))

(deftest none-is-broken-off-if-all-are-followed
  (doseq [name (keys twins)]
    (testing name
      (let [{:keys [in]} (story name 0 {}) limits (fn [ways] (let [all (atom [])] (count (@#'filing/by-each (gone-through in ways (fn [most now] (swap! all conj most) now)))) (remove nil? @all)))]
        (is (some #(< % ##Inf) (limits 3)) "one that is far dearer than the best is not gone through to the end")
        (is (seq (limits :all)))
        (is (every? #(= ##Inf %) (limits :all)))))))

(defn- parting "What the other one of two states takes the first visit for that they do not take for the same, [visit reading]." [held rival]
  (first (keep-indexed (fn [visit [is other]] (when (not= is other) [visit other])) (map vector (@#'filing/taken held) (@#'filing/taken rival)))))

(deftest what-was-broken-off-was-as-likely-as-it-was
  ;; what a visit was taken for is too dear by what came later, and it is not gone through to the end. The others do not get its share
  (doseq [name (keys twins)]
    (testing name
      (let [{:keys [after]} (story name 0 {}) taken @#'filing/taken [held rival] (@#'filing/by-each (gone-through after 3 (fn [_ now] now))) [visit reading] (parting held rival) share (Math/exp (- (get-in held [:shares visit 1 reading])))
            now (gone-through after 3 (fn [_ now] (cond-> now (= (taken now) (taken rival)) (assoc :dear 1000.0))))]
        (is (< 0.3 share 0.7) "it was as likely")
        (is (not-any? #(= (taken rival) (taken %)) (@#'filing/by-each now)))
        (is (= {reading (dec (count (:log after)))} (select-keys (get-in now [:gone visit]) [reading])) "that it is not so is known since now")
        (is (<= (- (Math/log (- 1.0 share))) (+ 1.0e-9 (:apart now))) "and that it seemed to be has its price")))))

(def ^:private like @#'filing/like)
(defn- by-view "The ways that are followed by which senses are the agent's own, the likeliest first." [state] (group-by like (sort-by @#'filing/in-all (@#'filing/by-each state))))
(def ^:private in-two-views
  "An agent that has one more sense, which always shows the same, so as likely as not it tells of the agent itself. What
  the visits were is asked by either: the state, and what is found by each that reads them in several ways."
  (memoize (fn [world]
             (let [state (reduce (fn [state [signal sensed]] (:state (frames/observe-transition state {:signal signal :shows {:look sensed :hum []}} {:ways 8}))) (assoc frames/nothing :next-fit 1000000 :hints {:hum 0.5}) (apply concat (visits world)))]
               [state (filter #(< 1 (count (val %))) (by-view (gone-through state 8 (fn [_ now] now))))]))))

(deftest what-was-broken-off-is-known-by-whom-it-was
  ;; what is ruled out by one is not by the other
  (doseq [[name world] small]
    (testing name
      (let [[state several] (in-two-views world)]
        (is (= #{#{} #{:hum}} (set (map ffirst several))))
        ;; those that are not held are asked roughly, and what is likely then once more by more guesses, without a limit. It may take that to rule something out
        (is (= #{true false} (set (for [[view [held rival]] several at-once? [true false]
                                        :let [[visit reading] (parting held rival) once-more? (atom false)
                                              now (gone-through state 8 (fn [limit now]
                                                                          (when (and (= view (like now)) (nil? limit)) (reset! once-more? true))
                                                                          (cond-> now (and (= view (like now)) (= reading (get-in now [:shares visit 0])) (or at-once? @once-more?)) (assoc :dear 1000.0))))]
                                        :when (or at-once? @once-more?)]
                                    (do (is (= (into {} (map (fn [other] [other (if (= view other) #{true} #{false})])) (keys (by-view now)))
                                               (into {} (map (fn [[other ways]]
                                                               [other (set (map #(contains? (get-in % [:gone visit]) reading)
                                                                                (if (= view other)
                                                                                  (filter #(every? (fn [v] (= (get-in % [:shares v 0]) (get-in held [:shares v 0]))) (range visit)) ways)
                                                                                  ways)))]))
                                                     (by-view now)))
                                            (pr-str view at-once?))
                                        (or at-once? (= view (like state))))))))))))

(deftest what-the-other-view-found-is-not-lost-with-more-guesses
  ;; asked once more by more of them it takes the visit for what the likeliest one does, and that is dearer
  (doseq [[name world] small]
    (testing name
      (let [[state several] (in-two-views world) [[view [held rival]]] (remove #(= (like state) (key %)) several) [visit reading] (parting held rival) likeliest (get-in held [:shares visit 0]) once-more? (atom false)
            now (gone-through state 8 (fn [limit now]
                                        (when (and (= view (like now)) (nil? limit)) (reset! once-more? true))
                                        (cond-> now (and @once-more? (= view (like now)) (= reading (get-in now [:shares visit 0]))) (-> (assoc-in [:shares visit 0] likeliest) (update :surprise + 1.0)))))]
        (is @once-more?)
        (is (some #(= reading (get-in % [:shares visit 0])) (get (by-view now) view)) "so what was found before is still followed")))))

;; ------------------------------------------------------------------------- what is told

(deftest what-is-not-followed-is-told
  (doseq [[name world] small]
    (testing name
      (let [vs (visits world)
            readings (fn [ways] (let [[_ _ {:keys [readings]} all-asked?] (on-small name ways)] [(pos? readings) all-asked?]))
            first-only (let [[_ _ {:keys [readings]} all-asked?] (on (assoc frames/nothing :next-fit 1000000) {:ways 0} (take 1 vs))] [(pos? readings) all-asked?])]
        (is (= [false true] first-only) "nothing is over yet")
        (is (= [[true false] [true false] [false true]] (map readings [0 3 :all])))))))

(deftest no-visit-is-counted-twice
  (doseq [name (keys twins)]
    (testing name
      (let [{:keys [after]} (story name 0 {}) over (count (:moments after)) ways (@#'filing/by-each after)]
        (is (= [4 (count (:log after))] [(count ways) (+ over (count (:trail after)))]))
        (doseq [{:keys [memory log moments]} ways]
          (is (= [(map pop (:log after)) over over]
                 [(map pop log) (count moments) (reduce + (for [{:keys [table size]} (vals (:frames memory)) :when (:met size) rows (vals table) outs (vals rows) [out n] outs :when (int? out)] n))])))))))

;; ------------------------------------------------------------------------ what is filed

(defn- wandered "Short visits to a world, where each begins somewhere it has been, [[signal place] ..]." [{:keys [from signals leads]} seed steps]
  (let [r (rng/make-rng seed) pick (fn [all] (nth all (rng/next-int! r (count all))))]
    (loop [walk []] (if (<= steps (count walk)) walk
                        (recur (reduce (fn [walk _] (let [signal (pick signals)] (conj walk [signal (leads (peek (peek walk)) signal)]))) (conj walk [nil (if (empty? walk) from (peek (pick walk)))]) (range (+ 2 (rng/next-int! r 9)))))))))

(deftest to-ask-again-where-it-belongs-never-makes-it-dearer
  ;; whatever is asked, what is not asked and has to stay where it is counts as well. How much holds of what is alike is told by where
  ;; all is, so that is asked of how it was in the same way
  (doseq [[name [world seed]] {"rooms" [@#'generative-test/house 1] "algebra" [@#'generative-test/numbers 5]}]
    (testing name
      (let [settled @#'memory/settled cost @#'memory/all-surprise stands? #(= :stands (@#'memory/role %)) found (atom []) telling @#'memory/telling
            told (fn [asks level] (@#'memory/learned level [(telling (update asks :mine? complement) level) (telling asks level)]))
            watched (fn [asks level] (let [now (settled asks level) met (remove stands? (keys (:where level))) all (assoc asks :mine? (complement stands?))]
                                       (when (some (:mine? asks) met) (swap! found conj [(boolean (some (or (:stays? asks) #{}) met)) (- (double (cost all now)) (double (cost all (told asks level))))])) now))]
        (with-redefs [memory/settled watched]
          (reduce (fn [state [signal at]] (:state (frames/observe-transition state {:signal signal :shows {:look (walks/pattern ((:see world) at))}} {}))) frames/nothing (wandered world seed 60)))
        (is (= [false true] (sort (distinct (map first @found)))) "some had to stay, and some were free to go")
        (is (= [] (take 5 (reverse (sort (filter #(< 1.0e-9 %) (map second @found)))))))))))
