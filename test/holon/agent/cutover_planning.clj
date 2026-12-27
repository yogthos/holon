(ns holon.agent.cutover-planning
  "What a planner over frames has to make of a few small worlds, whatever it is
  built of. All numbers are worked out by hand.

  A case takes the planner as a function

    (plan world belief actions options)
    => {:efes {action expected-free-energy} :chosen action}

  and says what has to hold. `world` is what the agent has learned:

    :places    {place {:sensed inputs :next {action place}}}. An action that is
               not in :next can not be done there, and one that leads to
               :unmapped was never taken there.
    :outcomes  how many there are, as a number or as {modality number}
    :met       [[place outcome times] ..], what came of arriving, by whichever
               action, in the order in which it happened. Outcomes are numbered
               from 0, and with modalities one is {modality number}.

  `belief` is {place probability} and `actions` a vector. `options` are those of
  `efe/rollout`, with everything that is given for each action under the action
  itself.

  An action is scored for going on for ever, as well as possible. A planner that
  stops somewhere has to look so far ahead that the rest makes no difference,
  for which 30 steps are enough here.

  `cases` has all of them. The suite does not run this file, as the planner there
  is now does not meet every one, see the tests at the end."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.frame-plan :as frame-plan]
            [holon.region.belief :as belief]))

(defn- close?
  "Whether every action scores as expected, or `off` by less than that."
  ([expected result] (close? 1.0e-5 expected result))
  ([off expected {:keys [efes]}]
   (and (= (set (keys expected)) (set (keys efes)))
        (every? (fn [[action g]] (< (Math/abs (- (double g) (double (efes action)))) (double off))) expected))))

;; --- Arriving anywhere costs the same ----------------------------------------
;; There are three outcomes, all as welcome, and nothing is known of any place.
;; So arriving costs log 3 = 1.0986122887, and only what is done differs.

(defn- weigh
  "What `plan` makes of going :left or :right from place 0 of `places`."
  [plan places opts]
  (plan {:places places :outcomes 3} {0 1.0} [:left :right]
        (merge {:gamma 0.6 :preferences [0.0 0.0 0.0]} efe-math/no-parameter-learning opts)))

(defn- weigh-unsure
  "The same for an agent on one of two such maps, which it can not tell apart."
  [plan places opts]
  (plan {:outcomes 3
         :places (into {} (for [twin [:a :b] [place entry] places]
                            [[twin place] (update entry :next update-vals #(if (= :unmapped %) % [twin %]))]))}
        {[:a 0] 0.5 [:b 0] 0.5} [:left :right]
        (merge {:gamma 0.6 :preferences [0.0 0.0 0.0]} efe-math/no-parameter-learning opts)))

(def fork
  "To the left all that is left to do is to go right again and again, and the
  other way round."
  {0 {:sensed [0] :next {:left 1 :right 2}}
   1 {:sensed [1] :next {:right 1}}
   2 {:sensed [2] :next {:left 2}}})

(def open-fork
  "Anything can be done anywhere, and all places look the same."
  {0 {:sensed [0] :next {:left 1 :right 2}}
   1 {:sensed [0] :next {:left 1 :right 1}}
   2 {:sensed [0] :next {:left 2 :right 2}}})

(defn an-action-costs-the-same-whenever-it-is-taken [plan]
  (testing "one dear step now is better than one after the other later"
    ;; for ever at 1: (2 + 1.0986122887) / (1 - 0.6) = 7.7465307217, at 2: 1.0986122887 / 0.4 = 2.7465307217
    ;; left  1.0986122887 + 0.6 * 7.7465307217, right 2 + 1.0986122887 + 0.6 * 2.7465307217
    (doseq [opts [{:costs {:right 2.0}} {:costs {:right 4.0} :cost-weight 0.5}]
            :let [result (weigh plan fork opts)]]
      (is (close? {:left 5.7465307217 :right 4.7465307217} result) result)
      (is (= :right (:chosen result)))))
  (testing "what is worth something by itself is so on every step"
    ;; for ever at 1: (1.0986122887 - 0.5) / 0.4 = 1.4965307217
    ;; left  1.0986122887 + 0.6 * 1.4965307217, right 1.0986122887 - 0.5 + 0.6 * 2.7465307217
    (doseq [opts [{:intrinsic-bonus {:right 0.5}} {:intrinsic-bonus {:right 0.25} :intrinsic-weight 2.0}]
            :let [result (weigh plan fork opts)]]
      (is (close? {:left 1.9965307217 :right 2.2465307217} result) result)
      (is (= :left (:chosen result)))))
  (testing "also for an agent that does not know where it is"
    ;; the cheaper one is taken from then on: (1 + 1.0986122887) / 0.4 = 5.2465307217
    ;; left 1 + 1.0986122887 + 0.6 * 5.2465307217, right one more
    (doseq [on [weigh weigh-unsure]
            :let [result (on plan open-fork {:costs {:left 1.0 :right 2.0}})]]
      (is (close? {:left 5.2465307217 :right 6.2465307217} result) result)))
  (testing "and off the map"
    ;; 1 + 1.0986122887 on every step, wherever that is
    (let [result (weigh plan (assoc-in open-fork [0 :next :left] :unmapped) {:costs {:left 1.0 :right 1.0}})]
      (is (close? {:left 5.2465307217 :right 5.2465307217} result) result))))

(defn a-cost-known-only-for-now-is-charged-once [plan]
  ;; as above it is 5.2465307217 to go left for ever, and now 3 more to the left
  ;; and 1 more to the right
  (doseq [on [weigh weigh-unsure]
          :let [result (on plan open-fork {:costs {:left 1.0 :right 2.0} :root-costs {:left 3.0}})]]
    (is (close? {:left 8.2465307217 :right 6.2465307217} result) result)
    (is (= :right (:chosen result)))))

(defn without-a-future-only-the-step-itself-counts [plan]
  (testing "it is what arriving costs, and 2 more to the right"
    (doseq [on [weigh weigh-unsure]
            places [open-fork (assoc-in open-fork [0 :next :left] :unmapped)]
            :let [result (on plan places {:gamma 0.0 :costs {:right 2.0}})]]
      (is (close? {:left 1.0986122887 :right 3.0986122887} result) result)
      (is (= :left (:chosen result)))))
  (testing "with what it tells of where the agent is"
    ;; Only to the right the two maps look different, which tells log 2 =
    ;; 0.6931471806. What outcomes teach is the same everywhere.
    (let [places (into {} (for [[twin sign] {:a [1] :b [2]} [i sensed] {0 [0] 1 sign}]
                            [[twin i] {:sensed sensed :next {:left [twin i] :right [twin 1]}}]))
          at (fn [gamma] (:efes (plan {:places places :outcomes 3} {[:a 0] 0.5 [:b 0] 0.5} [:left :right]
                                      {:gamma gamma :preferences [0.0 0.0 0.0]})))
          {:keys [left right] :as none} (at 0.0)]
      (is (< (Math/abs (- (double left) (double right) 0.6931471806)) 1.0e-5) none)
      (is (close? (at 1.0e-9) {:efes none}) "as with next to no future"))))

(defn the-map-counts-however-long-actions-take [plan]
  (testing "nothing changes if they all take one step"
    (let [opts {:costs {:right 2.0}} plain (weigh plan fork opts)]
      (doseq [durations [1.0 {:left 1.0 :right 1.0}]
              :let [result (weigh plan fork (assoc opts :action-durations durations))]]
        (is (close? (:efes plain) result) [plain result])
        (is (= (:chosen plain) (:chosen result))))))
  (testing "one that takes two costs twice as much, and what follows counts 0.6 * 0.6 = 0.36"
    ;; for ever at 1: (4 + 1.0986122887) / (1 - 0.36) = 7.9665817011, at 2 as before 2.7465307217
    ;; left  1.0986122887 + 0.6 * 7.9665817011, right 4 + 1.0986122887 + 0.36 * 2.7465307217
    (let [result (weigh plan fork {:costs {:right 2.0} :action-durations {:right 2.0}})]
      (is (close? {:left 5.8785613093 :right 6.0873633485} result) result)
      (is (= :left (:chosen result)))))
  (testing "if that is so only now, the steps after it are as they were"
    ;; left 1.0986122887 + 0.6 * 7.7465307217
    (let [result (weigh plan fork {:costs {:right 2.0} :root-action-durations {:right 2.0}})]
      (is (close? {:left 5.7465307217 :right 6.0873633485} result) result)))
  (testing "also for an agent that does not know where it is"
    ;; the longer one is taken from then on: 1.0986122887 / (1 - 0.36) = 1.7165817011
    ;; left 1.0986122887 + 0.6 * 1.7165817011, right 1.0986122887 + 0.36 * 1.7165817011
    (doseq [on [weigh weigh-unsure]
            :let [result (on plan open-fork {:action-durations {:right 2.0}})]]
      (is (close? {:left 2.1285613093 :right 1.7165817011} result) result)
      (is (= :right (:chosen result))))))

;; --- Only what is done costs something ---------------------------------------

(defn a-duration-known-only-for-now-holds-for-now
  "There is one place and one outcome, so arriving costs nothing. Going left
  costs 1 and going right 3, and what follows counts half."
  [plan]
  (let [stay (fn [opts]
               (plan {:places {0 {:sensed [0] :next {:left 0 :right 0}}} :outcomes 1} {0 1.0} [:left :right]
                     (merge {:gamma 0.5 :preferences [0.0] :costs {:left 1.0 :right 3.0}}
                            efe-math/no-parameter-learning opts)))
        scored (fn [expected opts] (let [result (stay opts)] (is (close? expected result) [opts result])))]
    ;; going left for ever comes to 1 / (1 - 0.5) = 2
    (scored {:left 2.0 :right 4.0} {})
    (testing "one that takes 3 steps costs 3 times as much, and what follows counts 0.5 ^ 3"
      ;; 3 + 0.125 * 2, and 3 * 3 + 0.125 * 2 if both take as long
      (scored {:left 3.25 :right 4.0} {:root-action-durations {:left 3.0}})
      (scored {:left 3.25 :right 4.0} {:root-action-durations {:left {:mean 3.0}}})
      (scored {:left 3.25 :right 9.25} {:root-action-durations 3.0})
      ;; 3 on average, for which 0.5 * (1 / 1.5) ^ 2 = 0.2222222222 is to be expected
      (scored {:left 3.4444444444 :right 4.0} {:root-action-durations {:left {:shape 2.0 :rate 1.0}}})
      ;; 1 + 0.125 * 2 if time costs nothing
      (scored {:left 1.25 :right 4.0} {:root-action-durations {:left 3.0} :duration-cost-mode :none}))
    (testing "what is not known for now is as in general"
      ;; if all take 2 steps, left for ever comes to 2 / (1 - 0.25) = 2.6666666667
      ;; left 3 + 0.125 * 2.6666666667, right 2 * 3 + 0.25 * 2.6666666667
      (scored {:left 3.3333333333 :right 6.6666666667}
              {:action-durations {:left 2.0 :right 2.0} :root-action-durations {:left 3.0}})
      ;; left 2 + 0.25 * 2.6666666667
      (scored {:left 2.6666666667 :right 6.6666666667}
              {:action-durations {:left 2.0 :right 2.0} :root-action-durations {}}))))

;; --- What happened at a place that looks almost the same ---------------------

(def look-alikes
  "One can go to a place that is well known, to one that has 99 of 100 inputs in
  common with it, and to one that looks like neither. Then one stays there."
  (let [stay (fn [place] {:left place :right place :back place})]
    {:start {:sensed (vec (range 300 400)) :next {:left :look-alike :right :other :back :known}}
     :known {:sensed (vec (range 0 100)) :next (stay :known)}
     :look-alike {:sensed (vec (range 1 101)) :next (stay :look-alike)}
     :other {:sensed (vec (range 200 300)) :next (stay :other)}}))

(defn as-many-outcomes-as-there-are-count
  "One of 8 things can happen, and 0 is not welcome. It came 500 times of 800 at
  the known place, and 1 all other times. At the other place 0 came 300 times,
  and 2 the rest. At the look-alike 1 came once.

  Is the look-alike something else? Then what came there had a chance of 1/8. If
  it is one more of the known, it had (300 + 1/8) / (800 + 1). By log (801 / 2401)
  = -1.0978 it is one more of the known, and to be left alone. Whoever counts
  only the 2 things that came there gets log (801 / 601) = 0.2873, and goes.

  Not to be welcome is a preference of -4, and the log of (exp (-4) + 7) is
  1.9485232518. Arriving costs that and 4 times the chance of 0. That is
  4.4485232518 at the known place and 3.4485232518 at the other one, and staying
  there twice as much, as what follows counts half. With so many counts what one
  expects beforehand makes less than 0.02."
  [plan]
  (let [expected {:left 8.8970465035 :right 6.8970465035 :back 8.8970465035}
        go (fn [outcomes preferences outcome]
             (plan {:places look-alikes :outcomes outcomes
                    :met [[:known (outcome 0) 500] [:known (outcome 1) 300]
                          [:other (outcome 0) 300] [:other (outcome 2) 500]
                          [:look-alike (outcome 1) 1]]}
                   {:start 1.0} [:left :right :back]
                   (merge {:gamma 0.5 :preferences preferences} efe-math/no-parameter-learning)))
        unwelcome (fn [i] (assoc (vec (repeat 8 0.0)) i -4.0))
        check (fn [expected result]
                (is (close? 0.02 expected result) result)
                (is (= :right (:chosen result))))]
    (check expected (go 8 (unwelcome 0) identity))
    (testing "whichever numbers they have"
      (check expected (go 8 (unwelcome 7) #(- 7 %))))
    (testing "and for every modality"
      ;; There are two sounds, as welcome, and only the first was ever heard.
      ;; That makes log 2 more for each time one arrives, 1.3862943611 in all.
      (doseq [[welcome numbered] [[(unwelcome 0) identity] [(unwelcome 7) #(- 7 %)]]]
        (check (update-vals expected #(+ % 1.3862943611))
               (go {:thing 8 :sound 2} {:thing welcome :sound [0.0 0.0]}
                   (fn [i] {:thing (numbered i) :sound 0})))))))

(def cases
  [an-action-costs-the-same-whenever-it-is-taken
   a-cost-known-only-for-now-is-charged-once
   without-a-future-only-the-step-itself-counts
   a-duration-known-only-for-now-holds-for-now
   the-map-counts-however-long-actions-take
   as-many-outcomes-as-there-are-count])

;; --- The planner there is now ------------------------------------------------
;; It meets the cases on costs, on no future, and without a map on how long the
;; first step takes. It does not meet those on durations with a map, nor the one
;; on the number of outcomes.

(defn- present
  "`efe/rollout` as a planner for the cases, with the map of `frame-plan` or
  without. Without one it only knows a single place."
  [mapped?]
  (fn [{:keys [places outcomes met]} belief actions opts]
    (let [index (zipmap actions (range))
          numbered (fn [opts k] (cond-> opts (map? (k opts)) (update k update-keys index)))
          opts (reduce numbered opts [:costs :root-costs :intrinsic-bonus :action-durations :root-action-durations])
          model (belief/make-action-model
                 (merge {:actions (count actions) :states 1}
                        (if (map? outcomes)
                          {:modalities (mapv (fn [[id k]] {:id id :K k}) outcomes)}
                          {:outcomes outcomes})))
          lived (reduce (fn [state [place outcome times]]
                          (nth (iterate #(frame-plan/observe % (:sensed (places place)) outcome) state) times))
                        (frame-plan/make-outcomes) met)
          outlook (when mapped? (frame-plan/outlook lived {:here belief :places places} model opts index))
          {:keys [efes chosen]} (efe/rollout model (cond-> (assoc opts :state 0 :horizon 30)
                                                     mapped? (assoc :outlook outlook)))]
      {:efes (update-keys efes actions) :chosen (actions chosen)})))

(def on-the-map (present true))
(def without-a-map (present false))

(deftest costs-now (an-action-costs-the-same-whenever-it-is-taken on-the-map))
(deftest cost-of-the-first-step-now (a-cost-known-only-for-now-is-charged-once on-the-map))
(deftest no-future-now (without-a-future-only-the-step-itself-counts on-the-map))
(deftest duration-of-the-first-step-now (a-duration-known-only-for-now-holds-for-now on-the-map))
(deftest duration-of-the-first-step-without-a-map-now (a-duration-known-only-for-now-holds-for-now without-a-map))
(deftest durations-now (the-map-counts-however-long-actions-take on-the-map))
(deftest number-of-outcomes-now (as-many-outcomes-as-there-are-count on-the-map))
